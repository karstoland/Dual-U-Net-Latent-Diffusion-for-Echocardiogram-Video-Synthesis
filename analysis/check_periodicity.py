"""Independent aggregate check of the periodicity heuristic from Sections 2.7 and S1.6.

Use --fixture for moving ellipses or --root for an independently authorized dataset.
The command prints group counts only. No recordings, IDs or per-video results are saved.
"""
import argparse
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from echodiff.data import clip_indices, estimate_heart_rate, load_video, read_file_list, video_path


def measure(root, seed, position):
    rng = np.random.default_rng(seed)
    counts = {name: [0, 0] for name in (
        "periodic_full", "periodic_full_low_ef", "three_cycles_4s", "three_cycles_shuffled_4s"
    )}

    def add(name, passed):
        counts[name][0] += int(passed)
        counts[name][1] += 1

    df = read_file_list(root)
    if df.empty or df.FileName.duplicated().any():
        raise ValueError("Expected one row per video and a nonempty FileList.csv")
    for row in df.itertuples(index=False):
        fps, ef = float(row.FPS), float(row.EF)
        if not math.isfinite(fps) or fps <= 0 or not math.isfinite(ef):
            raise ValueError("Expected a valid frame rate and EF for every video")
        frames = load_video(video_path(root, row.FileName))
        periodic = math.isfinite(estimate_heart_rate(frames, fps))
        add("periodic_full", periodic)
        if ef < 40:
            add("periodic_full_low_ef", periodic)
        duration = len(frames) / fps
        if duration >= 4.0:
            start = (duration - 4.0) / 2 if position == "center" else 0.0
            clip = frames[clip_indices(len(frames), fps, 80, 4.0, start)]
            shuffled = clip[rng.permutation(len(clip))]
            # NaN from a rejected rhythm fails this comparison and stays in the denominator.
            add("three_cycles_4s", estimate_heart_rate(clip, 20.0) * 4 / 60 >= 3)
            add("three_cycles_shuffled_4s", estimate_heart_rate(shuffled, 20.0) * 4 / 60 >= 3)
    return {k: {"passed": n, "total": total, "fraction": n / total if total else None}
            for k, (n, total) in counts.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--root", type=Path, help="Private directory with FileList.csv and Videos/")
    source.add_argument("--fixture", action="store_true", help="Use temporary procedural data")
    parser.add_argument("--position", choices=["center", "first"], default="center")
    parser.add_argument("--seed", type=int, default=0, help="NumPy shuffle seed")
    args = parser.parse_args()
    if args.fixture:
        from tests.make_fake_echonet import make
        with TemporaryDirectory(prefix="echo-rhythm-") as tmp:
            make(tmp, n_videos=6, n_frames=110, fps=25.0)
            stats = measure(tmp, args.seed, args.position)
    else:
        stats = measure(args.root, args.seed, args.position)
    print(json.dumps({"fixture": args.fixture, "position": args.position, "seed": args.seed,
                      "results": stats}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
