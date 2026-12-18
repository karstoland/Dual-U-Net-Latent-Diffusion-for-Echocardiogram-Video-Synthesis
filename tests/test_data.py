"""Data helpers: tracing parsing, frame sampling."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import pytest
import torch

from echodiff.data import FrameDataset, estimate_fan_mask, read_tracings, tracing_to_mask
from tests.make_fake_echonet import make


def _tracing(name, frame, rows=21, offset=0.0):
    out = [{"FileName": f"{name}.avi", "X1": 56, "Y1": 20, "X2": 56, "Y2": 90, "Frame": frame}]
    for i in range(rows - 1):
        y = 25 + 3 * i + offset
        out.append({"FileName": f"{name}.avi", "X1": 40 + offset, "Y1": y, "X2": 72 + offset, "Y2": y, "Frame": frame})
    return out


def test_read_tracings_skips_duplicated_frames(tmp_path):
    rows = _tracing("A", 10) + _tracing("A", 30, rows=18)            # normal + short single tracing
    dup = _tracing("B", 5) + _tracing("B", 5, offset=1.5)             # frame 5 traced twice (42 rows)
    rows += dup + _tracing("B", 40)
    pd.DataFrame(rows).to_csv(tmp_path / "VolumeTracings.csv", index=False)
    with pytest.warns(UserWarning, match="Skipped 1 traced frames"):
        tr = read_tracings(tmp_path)
    assert sorted(tr["A"]) == [10, 30] and sorted(tr["B"]) == [40]
    assert tr["A"][10].shape == (21, 4)
    assert tracing_to_mask(tr["A"][10], 112, 112).sum() > 0


def test_frame_dataset_seed_gives_stable_samples(tmp_path):
    root = make(tmp_path / "fake", n_videos=6, n_frames=30)
    items = lambda ds: [(ds[i]["image"], ds[i]["has_mask"]) for i in range(len(ds))]  # noqa: E731
    a = items(FrameDataset(root, "VAL", mask_prob=0.5, samples_per_video=4, seed=0))
    b = items(FrameDataset(root, "VAL", mask_prob=0.5, samples_per_video=4, seed=0))
    assert all(torch.equal(x[0], y[0]) and x[1] == y[1] for x, y in zip(a, b))


def test_estimate_fan_mask(tmp_path):
    root = make(tmp_path / "fake", n_videos=6, n_frames=20)
    fan = estimate_fan_mask(root, n_videos=4)
    assert fan.shape == (112, 112) and set(fan.ravel().tolist()) <= {0.0, 1.0} and fan.mean() > 0.5


def test_preprocess_resumes_after_interruption(tmp_path):
    """A re-run after a time-out redoes truncated cache files and only the unfinished videos."""
    import subprocess

    import numpy as np

    root = make(tmp_path / "fake", n_videos=6, n_frames=40)
    cache = tmp_path / "cache"
    cmd = [sys.executable, str(Path(__file__).resolve().parents[1] / "scripts" / "preprocess.py"),
           "--root", str(root), "--cache-dir", str(cache), "--workers", "2"]
    subprocess.run(cmd, check=True, capture_output=True)
    names = sorted(p.stem for p in cache.glob("*.npy"))
    assert len(names) == 6 and len(pd.read_csv(cache / "metadata.csv")) == 6

    # Simulate a job killed mid-way: one truncated .npy, a stray .tmp, two videos missing from the log.
    broken = cache / f"{names[0]}.npy"
    broken.write_bytes(broken.read_bytes()[:500])
    (cache / f"{names[1]}.npy.tmp").write_bytes(b"partial")
    partial = pd.read_csv(cache / "metadata.partial.csv")
    partial[~partial.FileName.isin(names[:2])].to_csv(cache / "metadata.partial.csv", index=False)
    (cache / "metadata.csv").unlink()

    out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    assert "4 videos already done, 2 to process" in out
    meta = pd.read_csv(cache / "metadata.csv")
    assert sorted(meta.FileName) == names and "error" not in meta.columns
    assert np.load(broken).shape[0] == 40                     # the truncated file was rebuilt
