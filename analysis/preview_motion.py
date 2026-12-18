"""Recompute Section S4.3 motion summaries from a private run, one generator at a time.

Use the full-scale video U-Net folder and, optionally, the matched screening sample
folder. No frames, patient IDs or per-recording measurements are written.
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np


def score(frames):
    """Temporal population SD averaged over the active sector, in 8-bit intensity units."""
    frames = np.asarray(frames, dtype=np.float32)
    if frames.shape not in ((8, 112, 112), (7, 112, 112)):
        raise ValueError("Expected eight frames, or seven when excluding the first")
    smooth = np.stack([cv2.GaussianBlur(frame, (0, 0), 1.5) for frame in frames])
    sector = smooth.mean(axis=0) > 12
    if not sector.any():
        raise ValueError("Empty sector")
    return float(smooth.std(axis=0)[sector].mean())


def summarize(folder):
    out = {}
    for ef in (30, 65):
        scores = {}
        for step in range(2000, 100001, 2000):
            path = folder / f"preview_{step:07d}_ef{ef}.png"
            strip = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if strip is None or strip.shape != (112, 16 * 112):
                raise ValueError(f"Missing or malformed 16-frame strip at step {step}, EF {ef}")
            frames = np.stack(np.hsplit(strip, 16)[:8])
            scores[step] = (score(frames), score(frames[1:]))
        out[ef] = {}
        for lo, hi in [(14000, 20000), (82000, 100000)]:
            window = [v for k, v in scores.items() if lo <= k <= hi]
            a, b = np.mean(window, axis=0)
            out[ef][f"{lo}-{hi}"] = {"all": float(a), "without_first": float(b)}
        out[ef]["five_checkpoint_means_by_center_step"] = {
            step: float(np.mean([scores[step + k][0] for k in (-4000, -2000, 0, 2000, 4000)]))
            for step in range(6000, 96001, 2000)
        }
    return out


def screening(root):
    values = []
    with (root / "FileList.csv").open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if not 25 <= float(row["EF"]) <= 35:
                continue
            path = root / "Videos" / (Path(row["FileName"]).stem + ".avi")
            video = cv2.VideoCapture(str(path))
            frames = []
            try:
                if not np.isclose(video.get(cv2.CAP_PROP_FPS), 20):
                    raise ValueError("Expected 20 frames per second")
                for i in range(36):
                    ok, frame = video.read()
                    if not ok:
                        raise ValueError("Incomplete screening clip")
                    if i % 5 == 0:
                        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            finally:
                video.release()
            values.append(score(frames))
    if not values:
        raise ValueError("No screening videos with requested EF in [25, 35]")
    return {"count": len(values), "median": float(np.median(values))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previews", type=Path, help="Directory containing 100 full-scale PNG strips")
    parser.add_argument("--screening", type=Path, help="Matched private screening sample directory")
    args = parser.parse_args()
    if not args.previews and not args.screening:
        parser.error("Pass --previews and/or --screening")
    out = {}
    if args.previews:
        out["preview_motion"] = summarize(args.previews)
    if args.screening:
        out["screening_25_to_35"] = screening(args.screening)
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
