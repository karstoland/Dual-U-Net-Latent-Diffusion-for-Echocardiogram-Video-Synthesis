"""Config, logging, EMA, checkpoint and misc helpers."""
from __future__ import annotations

import contextlib
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch


# ----------------------------------------------------------------- config ---
from .config import (_fill_output_dir, _merge, _parse_value, base_parser, load_config,  # noqa: F401
                     parse, synthetic_path)


# ------------------------------------------------------------------ misc ---
def retry(fn, what: str, attempts: int = 5, wait: float = 10.0, errors=(OSError, RuntimeError)):
    """Call ``fn()``; on a write error, wait and try again (waits double: 10, 20, 40, 80 s).

    Cluster file systems occasionally fail single writes (a storage target goes away and comes
    back); a retry saves the hours a failed checkpoint or result file would cost.
    """
    for i in range(attempts):
        try:
            return fn()
        except errors as e:
            if i == attempts - 1:
                raise
            delay = wait * 2 ** i
            print(f"warning: writing {what} failed ({e}); retrying in {delay:.0f} s", flush=True)
            time.sleep(delay)


def write_json(path, obj) -> None:
    """Write JSON atomically (temporary file, then rename), retrying on write errors."""
    path = Path(path)

    def write():
        tmp = path.with_name(path.name + ".tmp")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(obj, indent=2))
        tmp.replace(path)

    retry(write, path.name)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        # Input sizes never change, so let cuDNN pick the fastest kernels once; TF32 speeds up
        # the float32 matrix products that remain outside bf16 autocast.
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast(device, enabled: bool = True):
    """bf16 autocast on CUDA GPUs that support it; full precision otherwise."""
    device = torch.device(device)
    if enabled and device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def infinite(loader):
    while True:
        yield from loader


def to_device(batch: dict, device) -> dict:
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


def count_params(model, trainable_only=False) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


def save_grid(path, images: np.ndarray, nrow: int = 8) -> None:
    """images: uint8 (N, H, W) -> single PNG grid."""
    n, h, w = images.shape
    nrow = min(nrow, n)
    ncol = (n + nrow - 1) // nrow
    grid = np.zeros((ncol * h, nrow * w), np.uint8)
    for i, img in enumerate(images):
        r, c = divmod(i, nrow)
        grid[r * h:(r + 1) * h, c * w:(c + 1) * w] = img
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), grid)


class Logger:
    def __init__(self, out_dir):
        self.path = Path(out_dir) / "log.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.t0 = time.time()

    def log(self, step: int, **metrics):
        metrics = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in metrics.items()}
        rec = {"step": step, "elapsed_min": round((time.time() - self.t0) / 60, 2), **metrics}
        print(" | ".join(f"{k}={v}" for k, v in rec.items()), flush=True)
        try:                                       # a lost log line must not end a training run
            with open(self.path, "a") as f:
                f.write(json.dumps(rec) + "\n")
        except OSError as e:
            print(f"warning: could not append to {self.path.name} ({e})", flush=True)


# ------------------------------------------------------------------- EMA ---
class EMA:
    """Exponential moving average of the *trainable* parameters."""

    def __init__(self, model, decay: float = 0.9999):
        self.decay = decay
        self.num_updates = 0
        self.shadow = {n: p.detach().clone().float() for n, p in model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def update(self, model):
        self.num_updates += 1
        d = min(self.decay, (1 + self.num_updates) / (10 + self.num_updates))
        for n, p in model.named_parameters():
            if n in self.shadow:
                self.shadow[n].lerp_(p.detach().float(), 1 - d)

    def state_dict(self):
        return {"decay": self.decay, "num_updates": self.num_updates, "shadow": self.shadow}

    def load_state_dict(self, state):
        self.decay, self.num_updates = state["decay"], state["num_updates"]
        self.shadow = {k: v.clone() for k, v in state["shadow"].items()}

    @staticmethod
    @torch.no_grad()
    def apply(model, state) -> None:
        params = dict(model.named_parameters())
        for n, v in state["shadow"].items():
            params[n].data.copy_(v.to(params[n].dtype))

    @contextlib.contextmanager
    def swapped(self, model):
        """Temporarily load EMA weights into ``model`` (e.g. for preview sampling)."""
        params = dict(model.named_parameters())
        backup = {n: params[n].detach().clone() for n in self.shadow}
        self.apply(model, self.state_dict())
        try:
            yield model
        finally:
            with torch.no_grad():
                for n, v in backup.items():
                    params[n].data.copy_(v)


def save_checkpoint(path, **payload) -> None:
    """Atomic save (temporary file, then rename) with retries: a failed attempt never damages the
    previous checkpoint, and a passing file-system error does not end the run."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")

    def write():
        try:
            torch.save(payload, tmp)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
        tmp.replace(path)

    retry(write, path.name)


def load_checkpoint(path, map_location="cpu") -> dict:
    return torch.load(path, map_location=map_location, weights_only=False)
