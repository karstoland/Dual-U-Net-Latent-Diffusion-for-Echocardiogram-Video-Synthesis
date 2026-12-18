"""Stage 5: train the EF regressor with and without synthetic data, then test on REAL test videos.

    # baseline: real only
    python scripts/train_ef_regressor.py --run-name real_only
    # augmentation: real + synthetic (30% of every batch synthetic by default)
    python scripts/train_ef_regressor.py --run-name real_plus_syn --synthetic v1
    # synthetic only (does the generator capture EF on its own?)
    python scripts/train_ef_regressor.py --run-name syn_only --synthetic v1 --no-real
    # reference for it: the same number of real videos (a fixed random subset of TRAIN)
    python scripts/train_ef_regressor.py --run-name real_1000 --real-subset 1000
    # targeted augmentation: synthetic videos only below EF 40, 2 of every 16 clips
    python scripts/train_ef_regressor.py --run-name lowef_aug --synthetic v1 --synthetic-ef-max 40 --synthetic-fraction 0.125
    # rare-EF experiment: keep 90 of the real videos below EF 40, then refill that range with synthetic ones
    python scripts/train_ef_regressor.py --run-name depleted_aug --real-thin-below 40 --real-thin-keep 90 \\
        --synthetic v1 --synthetic-ef-max 40 --synthetic-fraction 0.125
    # ... or, as a control, with the 90 remaining real ones repeated (reweighting without new variety)
    python scripts/train_ef_regressor.py --run-name depleted_oversample --real-thin-below 40 --real-thin-keep 90 \\
        --oversample-real-below 40 --synthetic-fraction 0.125
    # the same 1,000 videos after VAE encoding and decoding (scripts/reconstruct_dataset.py)
    python scripts/train_ef_regressor.py --run-name recon_1000 --synthetic recon --no-real --synthetic-subset 1000

Every run trains for the same number of optimizer steps (``regressor.steps``)
with the same batch size and learning-rate schedule, so adding synthetic data
never means more training. When real and synthetic data are mixed, every batch
holds exactly ``round(synthetic_fraction * batch_size)`` synthetic clips, whatever
the number of synthetic videos. With a fixed budget, a mixed run sees fewer real
clips than ``real_only``, so any gain it shows is not from extra training.

``regressor.augment`` (off by default) applies the same random gain, blur and
noise to real and synthetic training clips, to hide low-level differences the
regressor could use to tell them apart (see scripts/real_vs_synthetic.py). Test
metrics are also reported per EF bin, since synthetic data should mostly help
at low EF.

Validation and test always use the REAL EchoNet VAL/TEST splits. The generator
must never have seen them. Run several --seed values per setting; the gains
are usually small compared with seed-to-seed variance.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json

import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader

from echodiff.data import ClipDataset
from echodiff.regressor import augment, make_regressor, metrics_by_ef, predict, prepare, regression_metrics
from echodiff.utils import (Logger, autocast, base_parser, get_device, infinite, parse, save_checkpoint, set_seed,
                            synthetic_path, write_json)


def mixed_batches(loaders):
    """Endless training batches: one batch from each loader, concatenated."""
    for parts in zip(*(infinite(dl) for dl in loaders)):
        yield {"video": torch.cat([b["video"] for b in parts]), "ef": torch.cat([b["ef"] for b in parts])}


def main():
    p = base_parser(__doc__)
    p.add_argument("--synthetic", nargs="*", default=[], help="synthetic datasets from sample.py: names (under <output_dir>/synthetic) or folder paths")
    p.add_argument("--no-real", action="store_true", help="train on synthetic data only")
    p.add_argument("--synthetic-fraction", type=float, default=None,
                   help="share of every batch taken from synthetic data (default: regressor.synthetic_fraction)")
    p.add_argument("--real-subset", type=int, default=None,
                   help="train on this many real TRAIN videos, the same subset for every run")
    p.add_argument("--real-subset-seed", type=int, default=0, help="which subset --real-subset takes")
    p.add_argument("--synthetic-subset", type=int, default=None,
                   help="use this many videos of each synthetic dataset, drawn like --real-subset (same seed)")
    p.add_argument("--synthetic-ef-max", type=float, default=None,
                   help="use only synthetic videos generated for an EF below this (targeted augmentation)")
    p.add_argument("--real-thin-below", type=float, default=None,
                   help="rare-EF experiment: keep only --real-thin-keep of the real TRAIN videos with an EF below this")
    p.add_argument("--real-thin-keep", type=int, default=90, help="real videos kept below --real-thin-below")
    p.add_argument("--oversample-real-below", type=float, default=None,
                   help="instead of synthetic data, take the second batch share from the (remaining) real TRAIN videos "
                        "with an EF below this: the reweighting control for the rare-EF experiment")
    p.add_argument("--run-name", default="run")
    p.add_argument("--seed", type=int, default=None)
    args, cfg = parse(p)
    dc, rc = cfg["data"], cfg["regressor"]
    seed = args.seed if args.seed is not None else cfg.get("seed", 0)
    set_seed(seed)
    device, amp = get_device(), cfg.get("amp", True)
    out = Path(rc["out"]) / f"{args.run_name}_seed{seed}"
    out.mkdir(parents=True, exist_ok=True)

    kw = dict(num_frames=rc["num_frames"], clip_seconds=rc["clip_seconds"], image_size=dc["image_size"])
    real_ds = None if args.no_real else ClipDataset(dc["root"], "TRAIN", cache_dir=dc.get("cache_dir"),
                                                    max_videos=dc.get("max_videos"), **kw)
    if args.real_subset is not None:
        if real_ds is None:
            raise SystemExit("--real-subset needs real data: drop --no-real")
        if not 0 < args.real_subset <= len(real_ds.df):
            raise SystemExit(f"--real-subset {args.real_subset} is outside 1..{len(real_ds.df)} (real TRAIN videos)")
        # A fixed random draw, independent of --seed, so seeds differ in training and not in their videos.
        real_ds.df = real_ds.df.sample(n=args.real_subset, random_state=args.real_subset_seed).reset_index(drop=True)
        print(f"Real TRAIN subset: {len(real_ds.df)} videos (subset seed {args.real_subset_seed})")
    if args.real_thin_below is not None:
        if real_ds is None:
            raise SystemExit("--real-thin-below needs real data: drop --no-real")
        df = real_ds.df
        low = df[df.EF < args.real_thin_below]
        # A fixed draw, independent of --seed, so every run of the experiment keeps the same real videos.
        kept = low.sample(n=min(args.real_thin_keep, len(low)), random_state=args.real_subset_seed)
        real_ds.df = df[(df.EF >= args.real_thin_below) | df.index.isin(kept.index)].reset_index(drop=True)
        print(f"Real TRAIN thinned below EF {args.real_thin_below:g}: kept {len(kept)} of {len(low)} "
              f"({len(real_ds.df)} videos in all)")
    syn_dirs = [synthetic_path(cfg, s) for s in args.synthetic]
    syn_sets = [ClipDataset(s, "ALL", **kw) for s in syn_dirs]
    if args.synthetic_subset is not None:
        # Same draw as --real-subset: on a dataset that lists the real TRAIN videos in their original order
        # (scripts/reconstruct_dataset.py), it selects exactly the videos --real-subset does.
        for d in syn_sets:
            if not 0 < args.synthetic_subset <= len(d.df):
                raise SystemExit(f"--synthetic-subset {args.synthetic_subset} is outside 1..{len(d.df)}")
            d.df = d.df.sample(n=args.synthetic_subset, random_state=args.real_subset_seed).reset_index(drop=True)
        print(f"Synthetic subset: {args.synthetic_subset} videos per dataset (subset seed {args.real_subset_seed})")
    if args.synthetic_ef_max is not None:
        for d in syn_sets:
            d.df = d.df[d.df.EF < args.synthetic_ef_max].reset_index(drop=True)
        print(f"Synthetic videos generated for EF below {args.synthetic_ef_max:g}: {sum(len(d.df) for d in syn_sets)}")
    syn_ds = ConcatDataset(syn_sets) if syn_sets else None
    if args.oversample_real_below is not None:
        if syn_ds is not None or real_ds is None:
            raise SystemExit("--oversample-real-below replaces synthetic data: use it with real data and no --synthetic")
        import copy
        syn_ds = copy.copy(real_ds)                 # same videos and settings, its own (filtered) table
        syn_ds.df = real_ds.df[real_ds.df.EF < args.oversample_real_below].reset_index(drop=True)
        print(f"Second batch share: the {len(syn_ds.df)} real TRAIN videos below EF {args.oversample_real_below:g}")
    if real_ds is None and syn_ds is None:
        raise SystemExit("No training data: pass --synthetic or drop --no-real")

    # Split every batch between the sources at a fixed ratio.
    bs = rc["batch_size"]
    frac = args.synthetic_fraction if args.synthetic_fraction is not None else rc.get("synthetic_fraction", 0.3)
    if real_ds is None:
        n_syn = bs
    elif syn_ds is None:
        n_syn = 0
    else:
        n_syn = int(round(frac * bs))
        if not 0 < n_syn < bs:
            raise SystemExit(f"synthetic_fraction {frac} gives {n_syn}/{bs} synthetic clips per batch; "
                             "choose a value that leaves at least one real and one synthetic clip")
    second = "real_low_ef" if args.oversample_real_below is not None else "synthetic"
    parts = [(name, ds, k) for name, ds, k in (("real", real_ds, bs - n_syn), (second, syn_ds, n_syn)) if k > 0]
    nw = dc.get("num_workers", 4)
    nw_each = nw // len(parts)
    loaders = []
    for name, ds, k in parts:
        if len(ds) < k:
            raise SystemExit(f"{name} training set has {len(ds)} clips, fewer than {k} per batch")
        loaders.append(DataLoader(ds, k, shuffle=True, num_workers=nw_each, drop_last=True,
                                  pin_memory=device.type == "cuda", persistent_workers=nw_each > 0))
    mix = {name: k for name, _, k in parts}
    print(f"Batch of {bs}: " + ", ".join(f"{k} {name}" for name, k in mix.items()) + f"; {rc['steps']} steps")

    eval_kw = dict(cache_dir=dc.get("cache_dir"), random_start=False, clips_per_video=rc["test_clips"],
                   max_videos=dc.get("max_videos"), **kw)
    val_ds = ClipDataset(dc["root"], "VAL", **eval_kw)
    test_ds = ClipDataset(dc["root"], "TEST", **eval_kw)
    val_dl = DataLoader(val_ds, bs, num_workers=nw)
    test_dl = DataLoader(test_ds, bs, num_workers=nw)

    aug = rc.get("augment") or {}
    if aug:
        print(f"Training augmentation (real and synthetic alike): {aug}")
    model = make_regressor(rc.get("pretrained", True)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=rc["lr"], weight_decay=rc["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=rc["steps"])
    amp_ctx = lambda: autocast(device, amp)  # noqa: E731
    logger = Logger(out)
    best, best_step = float("inf"), 0
    tot, n = 0.0, 0

    model.train()
    for step, b in enumerate(mixed_batches(loaders), start=1):
        with amp_ctx():
            pred = model(prepare(augment(b["video"].to(device), **aug))).squeeze(1)
        loss = F.mse_loss(pred.float(), b["ef"].to(device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        tot += loss.item() * len(pred)
        n += len(pred)
        if step % rc["eval_every"] == 0 or step == rc["steps"]:
            val = regression_metrics(predict(model, val_dl, device, amp_ctx), val_ds.df["EF"].to_numpy())
            model.train()
            passes = {f"{name}_passes": round(step * k / len(ds), 2) for name, ds, k in parts}
            logger.log(step, train_mse=tot / max(n, 1), lr=sched.get_last_lr()[0], **passes,
                       **{f"val_{k}": v for k, v in val.items()})
            tot, n = 0.0, 0
            if val["mae"] < best:
                best, best_step = val["mae"], step
                save_checkpoint(out / "best.pt", model=model.state_dict(), regressor_cfg=rc, step=step, val=val)
        if step == rc["steps"]:
            break

    model.load_state_dict(torch.load(out / "best.pt", map_location=device, weights_only=False)["model"])
    test_pred = predict(model, test_dl, device, amp_ctx)
    test = regression_metrics(test_pred, test_ds.df["EF"].to_numpy())
    test["by_ef"] = metrics_by_ef(test_pred, test_ds.df["EF"].to_numpy())
    summary = {"run": args.run_name, "seed": seed, "real": real_ds is not None, "synthetic": [str(s) for s in syn_dirs],
               "n_train_videos": {"real": len(real_ds.df) if real_ds is not None else 0,
                                  "synthetic": sum(len(d.df) for d in syn_sets)},
               "targeting": {"synthetic_ef_max": args.synthetic_ef_max, "real_thin_below": args.real_thin_below,
                             "real_thin_keep": args.real_thin_keep if args.real_thin_below is not None else None,
                             "oversample_real_below": args.oversample_real_below},
               "steps": rc["steps"], "batch_size": bs, "batch_mix": mix, "augment": aug,
               "best_val_mae": best, "best_step": best_step, "test": test}
    write_json(out / "metrics.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
