"""Pass real videos through the VAE (encode, then decode) and save them as an EchoNet-style dataset.

    python scripts/reconstruct_dataset.py --vae runs/vae/vae.pt --out recon

Training an EF regressor on the result (``train_ef_regressor.py --synthetic recon --no-real``)
shows how much EF information the VAE alone loses: the videos, labels and frame rates are the
real ones, and only the compression differs. Comparing it with a regressor on the same real
videos, and with one on generated videos, splits the gap to real data into what the VAE loses
and what the generator loses.

The encoding uses the latent mean, exactly as the U-Nets' training targets do. Videos keep
their real frame rate and frame count, and the FileList lists them in the real FileList's order,
so ``--synthetic-subset N`` selects the same videos as ``--real-subset N``. Videos are written
under a temporary name and renamed when complete, so an interrupted run resumes where it stopped.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os
import time

import cv2
import numpy as np
import pandas as pd
import torch

from echodiff.data import load_video, read_file_list, save_video, to_tensor, to_uint8, video_path
from echodiff.pipeline import load_vae
from echodiff.utils import autocast, base_parser, get_device, parse, retry, synthetic_path


def frame_count(path: Path) -> int:
    """Frames in a finished video, or 0 if it is missing or unreadable."""
    if not path.exists():
        return 0
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 0
    cap.release()
    return n


@torch.no_grad()
def reconstruct(vae, frames: np.ndarray, image_size: int, device, amp: bool, chunk: int) -> np.ndarray:
    """uint8 (F, H, W) -> uint8 (F, S, S) after encoding to the latent mean and decoding."""
    x = to_tensor(frames, image_size)                     # (F, 1, S, S) in [-1, 1]
    out = []
    for i in range(0, len(x), chunk):
        with autocast(device, amp):
            z = vae.encode_latent(x[i:i + chunk].to(device))
            rec = vae.decode_latent(z)[0]
        out.append(to_uint8(rec.float().clamp(-1, 1)[:, 0]))
    return np.concatenate(out)


def main():
    p = base_parser(__doc__)
    p.add_argument("--vae", required=True, help="VAE checkpoint (vae.pt, with its calibrated latent scale)")
    p.add_argument("--out", required=True, help="dataset name (-> <output_dir>/synthetic/<name>) or folder path")
    p.add_argument("--splits", default="TRAIN", help="comma-separated splits to reconstruct")
    p.add_argument("--chunk", type=int, default=256, help="frames encoded and decoded at once")
    p.add_argument("--max-videos", type=int, default=None, help="only the first N videos (for tests)")
    args, cfg = parse(p)
    dc = cfg["data"]
    device, amp = get_device(), cfg.get("amp", True)
    vae = load_vae(args.vae, device)
    out = synthetic_path(cfg, args.out)
    (out / "Videos").mkdir(parents=True, exist_ok=True)

    df = pd.concat([read_file_list(dc["root"], s.strip()) for s in args.splits.split(",") if s.strip()],
                   ignore_index=True)
    if args.max_videos:
        df = df.head(args.max_videos)
    rows, done, t0 = [], 0, time.time()
    for i, row in enumerate(df.itertuples(index=False)):
        name = str(row.FileName)
        dst = out / "Videos" / f"{name}.avi"
        n = frame_count(dst)
        if n == 0:
            frames = load_video(video_path(dc["root"], name), dc.get("cache_dir"))
            rec = reconstruct(vae, np.asarray(frames), dc["image_size"], device, amp, args.chunk)
            tmp = out / "Videos" / f"{name}.part.avi"

            def write():
                save_video(tmp, rec, float(row.FPS))
                os.replace(tmp, dst)

            retry(write, dst.name)
            n = len(rec)
            done += 1
        # NumberOfFrames and FPS stay as in the real FileList: the clip loader filters videos by them,
        # and identical values keep the same videos (and the same --synthetic-subset draw) as real data.
        rows.append({**row._asdict(), "FrameHeight": dc["image_size"], "FrameWidth": dc["image_size"],
                     "ReconFrames": n})
        if (i + 1) % 250 == 0 or i + 1 == len(df):
            print(f"{i + 1}/{len(df)} videos ({done} reconstructed in this run, "
                  f"{(time.time() - t0) / 60:.1f} min)", flush=True)
    fl = pd.DataFrame(rows)
    retry(lambda: fl.to_csv(out / "FileList.csv", index=False), "FileList.csv")
    print(f"Wrote {len(fl)} reconstructed videos to {out}")


if __name__ == "__main__":
    main()
