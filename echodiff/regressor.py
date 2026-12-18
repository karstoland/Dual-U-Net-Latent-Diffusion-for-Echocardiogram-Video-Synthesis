"""EF regression model (R(2+1)D-18, as in EchoNet-Dynamic) and evaluation helpers."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

KINETICS_MEAN = torch.tensor([0.43216, 0.394666, 0.37645]).view(1, 3, 1, 1, 1)
KINETICS_STD = torch.tensor([0.22803, 0.22145, 0.216989]).view(1, 3, 1, 1, 1)


def make_regressor(pretrained: bool = True, init_ef: float = 55.0) -> nn.Module:
    from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18

    model = r2plus1d_18(weights=R2Plus1D_18_Weights.KINETICS400_V1 if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, 1)
    nn.init.constant_(model.fc.bias, init_ef)
    return model


def prepare(video: torch.Tensor) -> torch.Tensor:
    """(B, F, 1, H, W) in [-1, 1] -> (B, 3, F, H, W) Kinetics-normalised."""
    x = ((video.float() + 1) / 2).permute(0, 2, 1, 3, 4).expand(-1, 3, -1, -1, -1)
    return (x - KINETICS_MEAN.to(x.device)) / KINETICS_STD.to(x.device)


@torch.no_grad()
def predict(model, loader, device, amp_ctx=None) -> dict:
    """Average predictions over all clips of each video -> {video_idx: ef}."""
    import contextlib

    model.eval()
    sums, counts = defaultdict(float), defaultdict(int)
    for batch in loader:
        with (amp_ctx() if amp_ctx else contextlib.nullcontext()):
            out = model(prepare(batch["video"].to(device))).squeeze(1).float().cpu()
        for idx, p in zip(batch["video_idx"].tolist(), out.tolist()):
            sums[idx] += p
            counts[idx] += 1
    return {k: sums[k] / counts[k] for k in sums}


def augment(video: torch.Tensor, noise_std: float = 0.0, gain: float = 0.0, blur_prob: float = 0.0) -> torch.Tensor:
    """Random per-clip gain/offset, blur and Gaussian noise on (B, F, 1, H, W) clips in [-1, 1].

    Applied identically to real and synthetic training clips, it hides low-level
    cues (texture smoothness, noise level, compression) that would let the
    regressor tell the two apart. Every parameter 0 = no change.
    """
    b = video.shape[0]
    x = video.float()
    shape = (b, 1, 1, 1, 1)
    if gain > 0:
        g = 1 + (torch.rand(shape, device=x.device) * 2 - 1) * gain
        o = (torch.rand(shape, device=x.device) * 2 - 1) * gain
        x = x * g + o
    if blur_prob > 0:
        k = torch.tensor([1.0, 2.0, 1.0], device=x.device)
        k = (k[:, None] * k[None]) / 16
        blurred = F.conv2d(F.pad(x.flatten(0, 2)[:, None], (1, 1, 1, 1), mode="replicate"), k[None, None])
        blurred = blurred.view_as(x)
        x = torch.where(torch.rand(shape, device=x.device) < blur_prob, blurred, x)
    if noise_std > 0:
        x = x + torch.randn_like(x) * noise_std * torch.rand(shape, device=x.device)
    return x.clamp(-1, 1).to(video.dtype)


def roc_auc(scores, labels) -> float:
    """Area under the ROC curve (probability a positive scores above a negative; ties count half)."""
    s, y = np.asarray(scores, dtype=np.float64), np.asarray(labels).astype(bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if not n_pos or not n_neg:
        return float("nan")
    ranks = pd.Series(s).rank().to_numpy()                  # Mann-Whitney U, ties averaged
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


EF_BINS = (0, 40, 55, 70, 101)


def metrics_by_ef(pred: dict, true_ef, edges=EF_BINS) -> dict:
    """MAE and bias (mean pred - true) per true-EF bin, e.g. {"EF<40": {...}, "40-55": {...}, ...}.

    Synthetic data is meant to help mostly where real data is rare (low EF), so
    an overall gain alone does not show that it works.
    """
    idx = sorted(pred)
    p = np.array([pred[i] for i in idx])
    y = np.asarray(true_ef, dtype=np.float64)[idx]
    out = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (y >= lo) & (y < hi)
        name = f"EF<{hi}" if lo == edges[0] else f"EF>={lo}" if hi == edges[-1] else f"{lo}-{hi}"
        err = p[sel] - y[sel]
        out[name] = {"n": int(sel.sum()),                   # None (JSON null) for an empty bin
                     "mae": float(np.abs(err).mean()) if sel.any() else None,
                     "bias": float(err.mean()) if sel.any() else None}
    return out


def regression_metrics(pred: dict, true_ef) -> dict:
    idx = sorted(pred)
    p = np.array([pred[i] for i in idx])
    y = np.asarray(true_ef, dtype=np.float64)[idx]
    err = p - y
    ss_res, ss_tot = float((err ** 2).sum()), float(((y - y.mean()) ** 2).sum())
    return {
        "n": len(idx),
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt((err ** 2).mean())),
        "r2": 1 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
        "pearson": float(np.corrcoef(p, y)[0, 1]) if len(idx) > 1 else float("nan"),
    }
