"""How easily can real and synthetic clips be told apart?

    python scripts/real_vs_synthetic.py --synthetic v1
    python scripts/real_vs_synthetic.py --synthetic v1 --augment     # with regressor.augment applied

Trains the regressor's network (same clips: ``regressor.num_frames`` over
``regressor.clip_seconds``) to classify real TRAIN clips vs a random
(1 - ``separability.holdout``) share of the synthetic videos, with balanced
batches. Then it reports ROC AUC and balanced accuracy on real VAL clips vs the
held-out synthetic videos.

AUC near 0.5 means the two are hard to separate. Near 1.0 means something
(texture, noise, frame rate, chunk joins...) gives synthetic videos away, so a
regressor trained on both can learn a separate "synthetic mode" that does not
help on real patients. Compare with --augment to see whether ``regressor.augment``
hides the cues (it is applied to both training and test clips here, as the
regressor would see them during training).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Subset

from echodiff.data import ClipDataset
from echodiff.regressor import augment, make_regressor, prepare, roc_auc
from echodiff.utils import (Logger, autocast, base_parser, get_device, infinite, parse, set_seed, write_json,
                            synthetic_path)


@torch.no_grad()
def scores(model, ds, batch_size, device, amp, aug, num_workers):
    model.eval()
    out = []
    for b in DataLoader(ds, batch_size, num_workers=num_workers):
        with autocast(device, amp):
            out.append(model(prepare(augment(b["video"].to(device), **aug))).squeeze(1).float().cpu())
    model.train()
    return torch.cat(out).numpy()


def main():
    p = base_parser(__doc__)
    p.add_argument("--synthetic", nargs="+", required=True,
                   help="synthetic datasets: names (under <output_dir>/synthetic) or folder paths")
    p.add_argument("--augment", action="store_true", help="apply regressor.augment to all clips")
    p.add_argument("--seed", type=int, default=None)
    args, cfg = parse(p)
    dc, rc, sc = cfg["data"], cfg["regressor"], cfg["separability"]
    seed = args.seed if args.seed is not None else cfg.get("seed", 0)
    set_seed(seed)
    device, amp = get_device(), cfg.get("amp", True)
    aug = (rc.get("augment") or {}) if args.augment else {}
    if args.augment and not aug:
        raise SystemExit("--augment given but regressor.augment is not set")

    kw = dict(num_frames=rc["num_frames"], clip_seconds=rc["clip_seconds"], image_size=dc["image_size"])
    real_kw = dict(cache_dir=dc.get("cache_dir"), max_videos=dc.get("max_videos"), **kw)
    real_train = ClipDataset(dc["root"], "TRAIN", **real_kw)
    real_test = ClipDataset(dc["root"], "VAL", random_start=False, **real_kw)
    syn_dirs = [synthetic_path(cfg, s) for s in args.synthetic]
    syn = ConcatDataset([ClipDataset(s, "ALL", **kw) for s in syn_dirs])
    perm = np.random.default_rng(seed).permutation(len(syn))
    n_hold = max(1, int(round(sc["holdout"] * len(syn))))
    syn_test, syn_train = Subset(syn, perm[:n_hold].tolist()), Subset(syn, perm[n_hold:].tolist())

    k = rc["batch_size"] // 2
    if k < 1 or len(syn_train) < k:
        raise SystemExit(f"need batch_size >= 2 and >= {k} synthetic training videos (have {len(syn_train)})")
    nw = dc.get("num_workers", 4)
    loaders = [DataLoader(ds, k, shuffle=True, num_workers=nw // 2, drop_last=True, persistent_workers=nw // 2 > 0)
               for ds in (real_train, syn_train)]
    labels = torch.cat([torch.zeros(k), torch.ones(k)]).to(device)

    model = make_regressor(rc.get("pretrained", True), init_ef=0.0).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=rc["lr"], weight_decay=rc["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=sc["steps"])
    name = "+".join(Path(s).name for s in syn_dirs) + ("_aug" if aug else "")
    out = Path(cfg["output_dir"]) / "real_vs_synthetic"
    logger = Logger(out / name)
    print(f"{len(real_train)} real / {len(syn_train)} synthetic training videos; test on {len(real_test)} real VAL "
          f"vs {len(syn_test)} held-out synthetic; {sc['steps']} steps" + (f"; augment {aug}" if aug else ""))

    model.train()
    for step, (r, s) in enumerate(zip(*(infinite(dl) for dl in loaders)), start=1):
        video = torch.cat([r["video"], s["video"]]).to(device)
        with autocast(device, amp):
            logits = model(prepare(augment(video, **aug))).squeeze(1)
        loss = F.binary_cross_entropy_with_logits(logits.float(), labels)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % max(1, sc["steps"] // 20) == 0:
            logger.log(step, bce=loss.item())
        if step == sc["steps"]:
            break

    s_real = scores(model, real_test, rc["batch_size"], device, amp, aug, nw)
    s_syn = scores(model, syn_test, rc["batch_size"], device, amp, aug, nw)
    result = {
        "synthetic": [str(s) for s in syn_dirs], "augment": aug, "seed": seed, "steps": sc["steps"],
        "n_test": {"real": len(s_real), "synthetic": len(s_syn)},
        "auc": roc_auc(np.concatenate([s_real, s_syn]), np.r_[np.zeros(len(s_real)), np.ones(len(s_syn))]),
        "balanced_accuracy": float(((s_real < 0).mean() + (s_syn >= 0).mean()) / 2),
    }
    write_json(out / f"{name}.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
