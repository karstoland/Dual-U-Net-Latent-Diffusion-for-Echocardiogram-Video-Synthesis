"""Stage 4: generate a synthetic EchoNet-style dataset (Videos/*.avi + FileList.csv).

    python scripts/sample.py --out v1 --n 5000 --ef-dist uniform --ef-min 10 --ef-max 80

EF targets:
  uniform  EF ~ U(ef-min, ef-max). Oversamples rare low/high EF, which is where
           augmentation is most likely to help.
  train    EF drawn from the real TRAIN distribution (needs data.root)
  fixed    every video uses --ef-value

Videos are ``video.sample_seconds`` long (``--seconds`` overrides), generated
chunk by chunk. Every video gets an estimated heart rate, cycle count and
periodicity strength (EstHR, EstCycles, Periodicity). EstHR is NaN when the
motion is not clearly periodic (strength < --min-strength), so --min-cycles also
discards frozen or incoherent videos.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import time

import numpy as np
import pandas as pd
import torch

from echodiff.data import periodicity, read_file_list, save_video, to_uint8
from echodiff.pipeline import EchoPipeline
from echodiff.utils import base_parser, get_device, parse, retry, set_seed, synthetic_path


def main():
    p = base_parser(__doc__)
    p.add_argument("--vae", default=None)
    p.add_argument("--image-unet", default=None)
    p.add_argument("--video-unet", default=None)
    p.add_argument("--out", required=True, help="dataset name (-> <output_dir>/synthetic/<name>) or folder path")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--ef-dist", choices=["uniform", "train", "fixed"], default="uniform")
    p.add_argument("--ef-min", type=float, default=10.0)
    p.add_argument("--ef-max", type=float, default=80.0)
    p.add_argument("--ef-value", type=float, default=55.0)
    p.add_argument("--seconds", type=float, default=None, help="video length (default: video.sample_seconds)")
    p.add_argument("--cond-noise-t", type=int, default=None,
                   help="noise level (diffusion timestep) for the known frames; default: from the checkpoint")
    p.add_argument("--min-cycles", type=float, default=None, help="discard videos with fewer estimated cycles")
    p.add_argument("--min-strength", type=float, default=0.5,
                   help="periodicity a video needs for its heart rate to count (see estimate_heart_rate)")
    p.add_argument("--start-index", type=int, default=0, help="for appending to an existing folder")
    p.add_argument("--no-ema", action="store_true")
    args, cfg = parse(p)
    sc = cfg["sample"]
    set_seed(cfg.get("seed", 0) + args.start_index)
    device = get_device()

    pipe = EchoPipeline.from_checkpoints(
        args.vae or cfg["image_unet"]["vae_ckpt"],
        args.image_unet or cfg["video_unet"]["image_ckpt"],
        args.video_unet or str(Path(cfg["video_unet"]["out"]) / "video_unet.pt"),
        device=device, use_ema=not args.no_ema, amp=cfg.get("amp", True))
    fps = pipe.fps
    seconds = args.seconds or cfg["video"]["sample_seconds"]

    rng = np.random.default_rng(cfg.get("seed", 0) + args.start_index)
    if args.ef_dist == "uniform":
        efs = rng.uniform(args.ef_min, args.ef_max, args.n)
    elif args.ef_dist == "train":
        efs = rng.choice(read_file_list(cfg["data"]["root"], "TRAIN")["EF"].to_numpy(), args.n)
    else:
        efs = np.full(args.n, args.ef_value)

    out = synthetic_path(cfg, args.out)
    (out / "Videos").mkdir(parents=True, exist_ok=True)
    rows, kept = [], 0
    t0 = time.time()
    for s in range(0, args.n, args.batch_size):
        ef_b = torch.tensor(efs[s:s + args.batch_size], dtype=torch.float32)
        res = pipe.generate(ef_b, seconds, steps=sc["steps"], image_guidance=sc["image_guidance"],
                            video_guidance=sc["video_guidance"], eta=sc["eta"],
                            cond_noise_t=args.cond_noise_t)
        frames = to_uint8(res["video"][:, :, 0])                        # (B, F, H, W)
        for j, (ef, vid) in enumerate(zip(ef_b.tolist(), frames)):
            hr, strength = periodicity(vid, fps)
            if strength < args.min_strength:
                hr = float("nan")
            cycles = hr * len(vid) / fps / 60.0
            if args.min_cycles and not (cycles >= args.min_cycles):
                continue
            name = f"synth_{args.start_index + s + j:06d}"
            retry(lambda: save_video(out / "Videos" / f"{name}.avi", vid, fps), f"{name}.avi")
            rows.append({"FileName": name, "EF": round(ef, 2), "ESV": np.nan, "EDV": np.nan,
                         "FrameHeight": vid.shape[1], "FrameWidth": vid.shape[2], "FPS": fps,
                         "NumberOfFrames": vid.shape[0], "Split": "TRAIN", "EstHR": hr, "EstCycles": cycles,
                         "Periodicity": round(strength, 3)})
            kept += 1
        print(f"{min(s + args.batch_size, args.n)}/{args.n} generated, {kept} kept", flush=True)

    # Generation time without start-up (model loading), for cost estimates (ablation calibrate).
    try:
        with open(out / "log.jsonl", "a") as f:
            f.write(json.dumps({"step": args.n, "elapsed_min": round((time.time() - t0) / 60, 4)}) + "\n")
    except OSError as e:
        print(f"warning: could not write log.jsonl ({e})")

    new = pd.DataFrame(rows)
    fl = out / "FileList.csv"
    if fl.exists() and args.start_index > 0:
        new = pd.concat([pd.read_csv(fl), new], ignore_index=True)
    retry(lambda: new.to_csv(fl, index=False), "FileList.csv")
    if len(new):
        target = args.min_cycles or cfg["video"].get("min_cycles") or 3
        print(f"Wrote {len(new)} videos to {out}. Estimated cycles: median {new.EstCycles.median():.2f}, "
              f">={target:g} cycles: {(new.EstCycles >= target).mean():.1%}, "
              f"not periodic: {new.EstHR.isna().mean():.1%}")


if __name__ == "__main__":
    main()
