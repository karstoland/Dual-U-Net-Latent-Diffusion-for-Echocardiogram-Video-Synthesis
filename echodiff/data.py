"""EchoNet-Dynamic data loading.

Expected dataset layout (the official EchoNet-Dynamic release):

    <root>/FileList.csv          FileName, EF, ESV, EDV, FrameHeight, FrameWidth, FPS, NumberOfFrames, Split
    <root>/VolumeTracings.csv    FileName, X1, Y1, X2, Y2, Frame   (LV tracings at ED and ES only)
    <root>/Videos/<FileName>.avi

Synthetic datasets written by ``scripts/sample.py`` use the same layout, so every
dataset class here works on real and generated data alike.
"""
from __future__ import annotations

import math
import random
import warnings
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

SPLITS = ("TRAIN", "VAL", "TEST")

# Parallelism comes from data-loader worker processes; an OpenCV thread pool in each of them
# would oversubscribe the CPUs (the same problem as BLAS threads in preprocessing).
cv2.setNumThreads(1)


# --------------------------------------------------------------------------- #
# Video I/O
# --------------------------------------------------------------------------- #
def _stem(name) -> str:
    name = str(name)
    return name[:-4] if name.lower().endswith(".avi") else name


def video_path(root, name) -> Path:
    return Path(root) / "Videos" / f"{_stem(name)}.avi"


def load_video(path, cache_dir=None) -> np.ndarray:
    """Return a grayscale uint8 array of shape (F, H, W).

    If ``cache_dir`` holds ``<name>.npy`` (see ``scripts/preprocess.py``) it is
    memory-mapped instead of decoding the AVI, which is much faster.
    """
    path = Path(path)
    if cache_dir is not None:
        npy = Path(cache_dir) / f"{_stem(path.name)}.npy"
        if npy.exists():
            return np.load(npy, mmap_mode="r")
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame.ndim == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frames.append(frame)
    cap.release()
    if not frames:
        raise IOError(f"Could not read any frames from {path}")
    return np.stack(frames)


def save_video(path, frames: np.ndarray, fps: float) -> None:
    """Write a (F, H, W) uint8 array as an MJPG AVI."""
    frames = np.asarray(frames, dtype=np.uint8)
    _, h, w = frames.shape
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), float(fps), (w, h))
    if not writer.isOpened():
        raise IOError(f"Could not open video writer for {path}")
    for fr in frames:
        writer.write(cv2.cvtColor(fr, cv2.COLOR_GRAY2BGR))
    writer.release()


def to_tensor(frames, image_size: int) -> torch.Tensor:
    """uint8 (H, W) or (F, H, W) -> float in [-1, 1] of shape (1, S, S) or (F, 1, S, S)."""
    arr = np.asarray(frames)
    single = arr.ndim == 2
    if single:
        arr = arr[None]
    if arr.shape[-2:] != (image_size, image_size):
        arr = np.stack([cv2.resize(f, (image_size, image_size), interpolation=cv2.INTER_AREA) for f in arr])
    t = torch.from_numpy(arr.astype(np.float32) / 127.5 - 1.0).unsqueeze(1)
    return t[0] if single else t


def to_uint8(x: torch.Tensor) -> np.ndarray:
    """float in [-1, 1] -> uint8 numpy array (same shape)."""
    return ((x.detach().float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).cpu().numpy()


def clip_indices(n_frames: int, fps: float, num_frames: int, clip_seconds: float, start_sec: float) -> np.ndarray:
    """Frame indices for ``num_frames`` evenly spaced samples over ``clip_seconds``.

    Sampling by *time* rather than by a fixed frame stride means clips from videos
    with different frame rates (and synthetic videos) share one temporal scale.
    """
    t = start_sec + np.arange(num_frames) * (clip_seconds / num_frames)
    return np.clip(np.round(t * fps).astype(np.int64), 0, n_frames - 1)


def estimate_fan_mask(root, split: str = "TRAIN", image_size: int = 112, cache_dir=None, n_videos: int = 200,
                      threshold: int = 10, min_fraction: float = 0.5, seed: int = 0) -> np.ndarray:
    """(S, S) float mask of the ultrasound fan: pixels that are non-black in most videos.

    For each of ``n_videos`` random videos, a pixel counts as inside the fan if its
    brightest value over all frames exceeds ``threshold``. Using the maximum over time
    keeps the dark blood pool inside the fan. The mask is the set of pixels inside
    in at least ``min_fraction`` of the videos.
    """
    names = read_file_list(root, split)["FileName"].to_numpy()
    pick = np.random.default_rng(seed).choice(len(names), size=min(n_videos, len(names)), replace=False)
    inside = np.zeros((image_size, image_size), np.float64)
    for i in pick:
        peak = np.asarray(load_video(video_path(root, names[i]), cache_dir)).max(axis=0)
        if peak.shape != (image_size, image_size):
            peak = cv2.resize(peak, (image_size, image_size), interpolation=cv2.INTER_AREA)
        inside += peak > threshold
    return (inside / len(pick) >= min_fraction).astype(np.float32)


# --------------------------------------------------------------------------- #
# Heart-rate estimation (used to enforce / verify ">= 3 heartbeat cycles")
# --------------------------------------------------------------------------- #
def _signal_period(sig: np.ndarray, lo: int, hi: int) -> tuple[float, float]:
    """(period in frames, autocorrelation at that period) of a 1-D signal; (nan, 0) if none.

    Uses the normalised, unbiased autocorrelation. It has to fall below zero
    before a period is accepted, which stops a non-periodic signal from returning
    the shortest allowed lag. Among the peaks after that, the shortest lag whose
    peak is close to the strongest one wins, so a peak at twice the period does
    not halve the rate.
    """
    n = len(sig)
    raw = np.correlate(sig, sig, mode="full")[n - 1:]
    if raw[0] <= 0:
        return float("nan"), 0.0
    ac = (raw / (n - np.arange(n))) / (raw[0] / n)
    below = np.nonzero(ac[1:hi + 1] < 0)[0]
    if not len(below):
        return float("nan"), 0.0
    peaks = [k for k in range(max(lo, below[0] + 2), hi + 1) if ac[k] >= ac[k - 1] and ac[k] >= ac[k + 1]]
    best = max((ac[k] for k in peaks), default=0.0)
    if best <= 0:
        return float("nan"), 0.0
    k = next(k for k in peaks if ac[k] >= 0.8 * best)
    y0, y1, y2 = ac[k - 1], ac[k], ac[k + 1]
    curv = y0 - 2 * y1 + y2
    return k + (0.5 * (y0 - y2) / curv if curv < 0 else 0.0), float(ac[k])   # parabolic sub-frame refinement


def periodicity(frames, fps: float, min_bpm: float = 35.0, max_bpm: float = 200.0,
                components: int = 3) -> tuple[float, float]:
    """(heart rate in bpm, periodicity strength in [-1, 1]) of the most periodic motion in a clip.

    Removes each pixel's linear trend (so slow drift is not mistaken for motion),
    projects the frames onto their first few principal components and keeps the
    component with the clearest period (see ``_signal_period``). The cardiac
    motion is not always the first component: probe or breathing motion often
    is. Only a few components are used because, in temporally smooth noise, the
    k-th component oscillates about k/2 times over the clip and would look like
    a clean rhythm. Returns (nan, 0) when no component is periodic.
    """
    x = np.asarray(frames, dtype=np.float32)
    n = x.shape[0]
    lo = max(1, int(math.floor(fps * 60.0 / max_bpm)))
    # A period must repeat at least twice in the clip: at longer lags too few samples overlap, and
    # temporally smooth noise produces strong spurious peaks there.
    hi = min(int(math.ceil(fps * 60.0 / min_bpm)), n // 2)
    if n < 8 or hi <= lo:
        return float("nan"), 0.0
    if x.shape[1] > 64 or x.shape[2] > 64:
        x = np.stack([cv2.resize(f, (64, 64), interpolation=cv2.INTER_AREA) for f in x])
    x = x.reshape(n, -1).astype(np.float64)
    trend = np.stack([np.ones(n), np.linspace(-1.0, 1.0, n)], 1)
    x = x - trend @ np.linalg.lstsq(trend, x, rcond=None)[0]
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    lag, strength = max((_signal_period(u[:, i] * s[i], lo, hi) for i in range(min(components, len(s)))),
                        key=lambda r: r[1])
    return 60.0 * fps / lag, strength


def estimate_heart_rate(frames, fps: float, min_bpm: float = 35.0, max_bpm: float = 200.0,
                        min_strength: float = 0.5) -> float:
    """Heart rate (bpm) of a clip, or nan if its motion is not clearly periodic.

    A heuristic (see ``periodicity``): good enough to check the ">= 3 heartbeats"
    requirement and to reject frozen or incoherent generated videos, not a
    clinical measurement. ``min_strength`` is the autocorrelation a peak needs.
    At 0.5, about 90% of real EchoNet videos pass (slightly fewer with EF < 35),
    while noise, drifting or frozen frames and shuffled real frames almost never
    pass with >= 3 cycles in 4 s.
    """
    hr, strength = periodicity(frames, fps, min_bpm, max_bpm)
    return hr if strength >= min_strength else float("nan")


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
def read_file_list(root, split: str | None = None, metadata=None) -> pd.DataFrame:
    df = pd.read_csv(Path(root) / "FileList.csv")
    df["FileName"] = df["FileName"].map(_stem)
    if split is not None and split.upper() != "ALL":
        df = df[df["Split"].astype(str).str.upper() == split.upper()]
    if metadata is not None and Path(metadata).exists():
        meta = pd.read_csv(metadata)
        meta["FileName"] = meta["FileName"].map(_stem)
        cols = [c for c in ("FileName", "EstHR", "NumFramesActual") if c in meta.columns]
        df = df.drop(columns=[c for c in cols if c != "FileName" and c in df.columns]).merge(meta[cols], on="FileName", how="left")
    return df.reset_index(drop=True)


MAX_TRACING_ROWS = 21  # one EchoNet tracing: 1 long axis + 20 chords


def read_tracings(root) -> dict:
    """{FileName: {frame_index: (N, 4) array of X1, Y1, X2, Y2}}; empty if the CSV is missing.

    About 100 frames in EchoNet-Dynamic were traced more than once, and their
    rows are interleaved (41-168 rows instead of 21), so they cannot be
    rasterised as one outline. Those frames are skipped.
    """
    path = Path(root) / "VolumeTracings.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    df["FileName"] = df["FileName"].map(_stem)
    out: dict = {}
    skipped = 0
    for (name, frame), g in df.groupby(["FileName", "Frame"], sort=False):
        if len(g) > MAX_TRACING_ROWS:
            skipped += 1
            continue
        out.setdefault(name, {})[int(frame)] = g[["X1", "Y1", "X2", "Y2"]].to_numpy(np.float32)
    if skipped:
        warnings.warn(f"Skipped {skipped} traced frames with duplicate tracings in {path}")
    return out


def tracing_to_mask(lines: np.ndarray, height: int, width: int) -> np.ndarray:
    """Rasterise an EchoNet LV tracing into a binary mask.

    The first row is the long axis; the remaining rows are chords whose left
    (X1, Y1) and right (X2, Y2) endpoints outline the LV (same convention as the
    official EchoNet code).
    """
    x1, y1, x2, y2 = lines.T
    x = np.concatenate([x1[1:], x2[1:][::-1]])
    y = np.concatenate([y1[1:], y2[1:][::-1]])
    pts = np.stack([x, y], 1).round().astype(np.int32)
    mask = np.zeros((height, width), np.uint8)
    cv2.fillPoly(mask, [pts], 1)
    return mask


def _frame_count(row) -> int:
    for col in ("NumFramesActual", "NumberOfFrames"):
        if col in row and not pd.isna(row[col]):
            return int(row[col])
    raise KeyError("FileList needs a NumberOfFrames column (or run preprocess.py)")


def _fps(row, default: float = 50.0) -> float:
    return float(row["FPS"]) if "FPS" in row and not pd.isna(row["FPS"]) and row["FPS"] > 0 else default


# --------------------------------------------------------------------------- #
# Datasets
# --------------------------------------------------------------------------- #
class FrameDataset(Dataset):
    """Single frames for the VAE and the image U-Net.

    With probability ``mask_prob`` (and when the video has tracings) the frame
    is one of the traced ED/ES frames and its LV mask is returned for the Dice
    term; otherwise a random frame is returned with ``has_mask = 0``. With a
    ``seed``, item ``idx`` always returns the same frame (for stable validation).
    """

    def __init__(self, root, split, image_size=112, cache_dir=None, mask_prob=0.0,
                 samples_per_video=16, max_videos=None, seed=None):
        self.root, self.cache_dir, self.image_size = Path(root), cache_dir, image_size
        self.df = read_file_list(root, split)
        if max_videos:
            self.df = self.df.head(int(max_videos))
        self.mask_prob = float(mask_prob)
        self.tracings = read_tracings(root) if self.mask_prob > 0 else {}
        self.samples_per_video = int(samples_per_video)
        self.seed = seed

    def __len__(self):
        return len(self.df) * self.samples_per_video

    def __getitem__(self, idx):
        row = self.df.iloc[idx % len(self.df)]
        name = row["FileName"]
        video = load_video(video_path(self.root, name), self.cache_dir)
        n, h, w = video.shape
        traced = [f for f in self.tracings.get(name, {}) if f < n]
        mask = np.zeros((h, w), np.uint8)
        has_mask = 0.0
        rng = random if self.seed is None else random.Random(self.seed * 1_000_003 + idx)
        if traced and rng.random() < self.mask_prob:
            f = rng.choice(traced)
            mask = tracing_to_mask(self.tracings[name][f], h, w)
            has_mask = 1.0
        else:
            f = rng.randrange(n)
        s = self.image_size
        mask = cv2.resize(mask, (s, s), interpolation=cv2.INTER_NEAREST)
        return {
            "image": to_tensor(video[f], s),
            "mask": torch.from_numpy(mask).float()[None],
            "has_mask": torch.tensor(has_mask),
            "ef": torch.tensor(float(row["EF"]), dtype=torch.float32),
        }


class ClipDataset(Dataset):
    """Fixed-duration clips of ``num_frames`` frames spanning ``clip_seconds``.

    Videos shorter than ``clip_seconds`` are dropped. If ``min_cycles`` is set and
    heart-rate estimates are available (``EstHR`` column, from preprocess.py or a
    synthetic FileList), videos whose clip would contain fewer cycles are dropped
    too, which is how the "at least 3 heartbeats" requirement is enforced.

    Returns ``video`` of shape (F, 1, S, S) in [-1, 1].
    """

    def __init__(self, root, split, num_frames, clip_seconds, image_size=112, cache_dir=None,
                 metadata=None, min_cycles=None, random_start=True, clips_per_video=1,
                 max_videos=None, verbose=True):
        self.root, self.cache_dir, self.image_size = Path(root), cache_dir, image_size
        self.num_frames, self.clip_seconds = int(num_frames), float(clip_seconds)
        self.random_start, self.clips_per_video = random_start, int(clips_per_video)
        df = read_file_list(root, split, metadata)
        total = len(df)
        if total == 0:
            raise ValueError(f"No videos for split {split} in {root}")
        n_frames = df.apply(_frame_count, axis=1).astype(float)
        fps = df.apply(_fps, axis=1).astype(float)
        keep = (n_frames / fps) >= self.clip_seconds
        if min_cycles:
            if "EstHR" in df.columns:
                cycles = self.clip_seconds * df["EstHR"] / 60.0
                keep &= cycles.fillna(0) >= float(min_cycles)
            elif verbose:
                warnings.warn("min_cycles set but no EstHR available; run scripts/preprocess.py "
                              "and set data.metadata. Skipping the cycle filter.")
        self.df = df[keep].reset_index(drop=True)
        if max_videos:
            self.df = self.df.head(int(max_videos))
        if verbose:
            print(f"[ClipDataset] {root} {split}: kept {len(self.df)}/{total} videos "
                  f"(>= {self.clip_seconds}s" + (f", >= {min_cycles} cycles)" if min_cycles else ")"))

    def __len__(self):
        return len(self.df) * self.clips_per_video

    def __getitem__(self, idx):
        vid, k = divmod(idx, self.clips_per_video)
        row = self.df.iloc[vid]
        video = load_video(video_path(self.root, row["FileName"]), self.cache_dir)
        n, fps = video.shape[0], _fps(row)
        max_start = max(0.0, n / fps - self.clip_seconds)
        if self.random_start:
            start = random.uniform(0.0, max_start)
        else:
            start = max_start * (k + 0.5) / self.clips_per_video
        idxs = clip_indices(n, fps, self.num_frames, self.clip_seconds, start)
        return {
            "video": to_tensor(video[idxs], self.image_size),
            "ef": torch.tensor(float(row["EF"]), dtype=torch.float32),
            "video_idx": vid,
            "name": row["FileName"],
        }
