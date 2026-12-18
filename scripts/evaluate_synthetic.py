"""Check generated videos on their own.

1. EF fidelity: a regressor trained on REAL data predicts EF for each synthetic
   video, and the prediction is compared with the EF the video was conditioned on.
2. Heartbeat count: fraction of videos with >= min_cycles estimated cycles.

    python scripts/evaluate_synthetic.py --synthetic v1

--regressor defaults to <output_dir>/ef_regressor/real_only_seed<seed>/best.pt.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import time

import numpy as np
from torch.utils.data import DataLoader

from echodiff.data import ClipDataset, estimate_heart_rate, load_video, video_path
from echodiff.regressor import make_regressor, metrics_by_ef, predict, regression_metrics
from echodiff.utils import autocast, base_parser, get_device, load_checkpoint, parse, retry, synthetic_path, write_json


def main():
    p = base_parser(__doc__)
    p.add_argument("--regressor", default=None, help="regressor checkpoint trained on REAL data")
    p.add_argument("--synthetic", required=True, help="dataset name (under <output_dir>/synthetic) or folder path")
    p.add_argument("--min-cycles", type=float, default=None)
    args, cfg = parse(p)
    device, amp = get_device(), cfg.get("amp", True)
    syn = synthetic_path(cfg, args.synthetic)
    reg = args.regressor or Path(cfg["regressor"]["out"]) / f"real_only_seed{cfg.get('seed', 0)}" / "best.pt"
    print(f"Regressor: {reg}")
    print(f"Synthetic: {syn}")
    ck = load_checkpoint(reg)
    rc = ck["regressor_cfg"]
    min_cycles = args.min_cycles or cfg["video"].get("min_cycles") or 3

    model = make_regressor(pretrained=False)
    model.load_state_dict(ck["model"])
    model.to(device)
    ds = ClipDataset(syn, "ALL", rc["num_frames"], rc["clip_seconds"], cfg["data"]["image_size"],
                     random_start=False, clips_per_video=rc["test_clips"])
    dl = DataLoader(ds, rc["batch_size"], num_workers=cfg["data"].get("num_workers", 4))
    t0 = time.time()
    pred = predict(model, dl, device, lambda: autocast(device, amp))
    metrics = regression_metrics(pred, ds.df["EF"].to_numpy())
    metrics["by_ef"] = metrics_by_ef(pred, ds.df["EF"].to_numpy())      # bins of the conditioning EF

    df = ds.df.copy()
    df["PredEF"] = [pred.get(i, np.nan) for i in range(len(df))]
    if "EstCycles" not in df.columns:
        cyc = []
        for _, row in df.iterrows():
            v = load_video(video_path(syn, row["FileName"]))
            cyc.append(estimate_heart_rate(v, row["FPS"]) * len(v) / row["FPS"] / 60.0)
        df["EstCycles"] = cyc
    summary = {"ef_fidelity": metrics,
               "cycles": {"median": float(df["EstCycles"].median()),
                          "frac_not_periodic": float(df["EstCycles"].isna().mean()),
                          f"frac_ge_{min_cycles}": float((df["EstCycles"] >= min_cycles).mean())},
               # per-video work without start-up, for cost estimates (ablation calibrate)
               "timing": {"videos": len(df), "seconds": round(time.time() - t0, 2)}}
    out = syn
    retry(lambda: df.to_csv(out / "evaluation.csv", index=False), "evaluation.csv")
    write_json(out / "evaluation.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
