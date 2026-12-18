"""Optional but recommended: cache videos as .npy and estimate heart rates.

    python scripts/preprocess.py --root EchoNet-Dynamic --cache-dir /data/echonet_cache

Writes <cache-dir>/<FileName>.npy (uint8, F x H x W) and <cache-dir>/metadata.csv
with FileName, NumFramesActual, FPS, EstHR, EstCyclesFullVideo. Then set
data.cache_dir and data.metadata in the config.

Safe to interrupt and re-run (e.g. after a Slurm time-out): each .npy is written
under a temporary name and renamed when complete, unreadable cache files are
redone, and finished videos are recorded in metadata.partial.csv as they
complete, so a re-run only processes what is left.
"""
import os
import sys
from pathlib import Path

# Parallelism comes from worker processes: one BLAS / OpenMP thread each, or dozens of
# workers each starting many threads oversubscribe the CPUs and slow everything down.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import csv
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from echodiff.data import estimate_heart_rate, load_video, read_file_list, video_path

COLUMNS = ["FileName", "NumFramesActual", "FPS", "EstHR", "EstCyclesFullVideo"]


def _init_worker():
    cv2.setNumThreads(1)


def _valid(path: Path) -> bool:
    """A complete, readable cache file (a killed job can leave a truncated one)."""
    try:
        a = np.load(path, mmap_mode="r")
        return a.ndim == 3 and a.shape[0] > 0
    except Exception:
        return False


def _work(job):
    root, cache_dir, name, fps = job
    try:
        out = Path(cache_dir) / f"{name}.npy"
        if out.exists() and not _valid(out):
            out.unlink()
        if out.exists():
            video = np.load(out, mmap_mode="r")
        else:
            video = load_video(video_path(root, name))
            tmp = out.with_name(out.name + ".tmp")
            with open(tmp, "wb") as f:                      # np.save on a path would append ".npy"
                np.save(f, video)
            os.replace(tmp, out)                            # atomic: readers never see a partial file
        hr = estimate_heart_rate(video, fps)
        return {"FileName": name, "NumFramesActual": int(video.shape[0]), "FPS": fps, "EstHR": hr,
                "EstCyclesFullVideo": hr * video.shape[0] / fps / 60.0}
    except Exception as e:  # keep going; report at the end
        return {"FileName": name, "error": str(e)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True)
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    cache = Path(args.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    partial = cache / "metadata.partial.csv"
    df = read_file_list(args.root)
    fps = df["FPS"] if "FPS" in df else pd.Series(50.0, index=df.index)

    done = set()
    if partial.exists():
        prev = pd.read_csv(partial)
        done = {n for n in prev["FileName"] if _valid(cache / f"{n}.npy")}
    jobs = [(args.root, args.cache_dir, n, float(f) if f > 0 else 50.0)
            for n, f in zip(df["FileName"], fps) if n not in done]
    print(f"{len(done)} videos already done, {len(jobs)} to process", flush=True)

    errors = []
    new_file = not partial.exists()
    with open(partial, "a", newline="") as fh, Pool(args.workers, initializer=_init_worker) as pool:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        if new_file:
            writer.writeheader()
        for row in tqdm(pool.imap_unordered(_work, jobs, chunksize=4), total=len(jobs), mininterval=30):
            if "error" in row:
                errors.append(row)
            else:
                writer.writerow(row)
                fh.flush()                                   # survives a time-out

    meta = pd.read_csv(partial).drop_duplicates("FileName", keep="last")
    meta = meta[meta["FileName"].isin(set(df["FileName"]))]
    if errors:
        meta = pd.concat([meta, pd.DataFrame(errors)], ignore_index=True)
    meta.to_csv(cache / "metadata.csv", index=False)
    print(f"Wrote {len(meta) - len(errors)} entries to {cache.as_posix()}/metadata.csv ({len(errors)} errors)")
    for e in errors[:10]:
        print(f"  {e['FileName']}: {e['error']}")
    if "EstHR" in meta:
        print(meta["EstHR"].describe())


if __name__ == "__main__":
    main()
