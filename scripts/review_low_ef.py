"""Compare generated low-EF videos with real ones: do the generated ones lack variety?

Regressors trained on synthetic videos overestimate real low-EF hearts, even though a third of each
synthetic set is labelled below EF 40. One explanation is that the generator makes one typical weak
heart, while real low-EF hearts vary (dilated or not, regional or global weakness, image quality).
This script puts the two side by side and measures the spread of each group:

  grid_<group>.avi      the group's videos playing together (4 x 5 grid, EF on each tile)
  sheet_<group>.png     each video's largest and smallest LV frame, LV outline drawn
  nearest_<group>.png   synthetic groups: each video next to the most similar real training video
  videos.csv            per video: EF, predicted EF, LV area at its largest and smallest, fractional
                        area change, distance to the nearest real training video
  summary.md            the comparison table, and how to read it

LV areas come from the VAE's LV-mask head (one VAE for every group, so all are measured alike).
Predicted EF and the video features come from the real-only EF regressor. Variety is measured as the
average distance between videos of a group, in two ways: regressor features (what the EF model
sees: mostly LV shape and motion) and appearance (each video's average frame: depth, sector,
brightness). Compare synthetic groups with the real group, not with zero.

On DeltaAI, using a finished ablation scale (paths are read from its plan.json):

    srun -A <account> -p <partition> --gpus=1 -t 00:30:00 \\
        python scripts/review_low_ef.py --site deltaai/site.yaml --scale small \\
            --variants baseline,diff_no_min_snr --generator-seeds 0,1

Anywhere else, with explicit paths:

    python scripts/review_low_ef.py --real-root EchoNet-Dynamic --vae vae.pt --regressor best.pt \\
        --synthetic baseline_g0=path/to/sample_dir --out review
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import math

import cv2
import numpy as np
import pandas as pd
import torch

from echodiff.data import load_video, read_file_list, save_video, to_tensor, video_path
from echodiff.pipeline import load_vae
from echodiff.regressor import make_regressor, prepare
from echodiff.utils import autocast, get_device, load_checkpoint, retry, write_json

S = 112                                   # working resolution (the pipeline's)


# --------------------------------------------------------------------------- inputs
def resolve(args):
    """Groups {name: (root, split)} and the VAE, regressor, cache dir and output folder."""
    groups, vae, reg, cache, out = {}, args.vae, args.regressor, args.cache_dir, args.out
    real_root = args.real_root
    if args.site:
        from echodiff.ablation import Site
        site = Site.load(args.site)
        root = Path(site.output_root) / args.scale
        plan = json.loads((root / "plan.json").read_text())
        real_root, cache = real_root or site.data_root, cache or site.cache_dir
        reg = reg or (Path(plan["real"]) / f"run_seed{plan['regressor_seeds'][0]}" / "best.pt").as_posix()
        vae = vae or (Path(plan["variants"]["baseline"]["runs"]["0"]["vae"]) / "vae.pt").as_posix()
        out = out or (root / "checks" / "low_ef_review").as_posix()
        for v in [x.strip() for x in args.variants.split(",") if x.strip()]:
            if v not in plan["variants"]:
                raise SystemExit(f"{v} is not in {root / 'plan.json'}")
            for g in [x.strip() for x in args.generator_seeds.split(",") if x.strip()]:
                dirs = plan["variants"][v]["runs"].get(g)
                smp = Path(dirs["sample"]) if dirs else None
                if smp is None or not (smp / "FileList.csv").exists():
                    print(f"skipping {v} generator {g}: its synthetic videos are not finished")
                    continue
                groups[f"{v}_g{g}"] = smp
    for item in args.synthetic:
        name, _, path = item.partition("=")
        groups[name] = Path(path)
    if not (real_root and vae and reg and out):
        raise SystemExit("give --site, or all of --real-root, --vae, --regressor and --out")
    if not groups:
        raise SystemExit("no synthetic groups: use --variants/--generator-seeds with --site, or --synthetic NAME=DIR")
    return Path(real_root), groups, vae, reg, cache, Path(out)


def pick(df, lo, hi, n, seed, min_seconds):
    df = df[(df.EF >= lo) & (df.EF <= hi)]
    df = df[df.NumberOfFrames / df.FPS >= min_seconds]
    return df.sample(n=min(n, len(df)), random_state=seed).reset_index(drop=True) if len(df) else df


# --------------------------------------------------------------------------- measurements
@torch.no_grad()
def lv_masks(vae, frames, device, amp, chunk=128):
    """uint8 (F, H, W) -> bool LV masks (F, S, S) from the VAE's mask head (latent mean, decoded)."""
    x = to_tensor(frames, S)
    out = []
    for i in range(0, len(x), chunk):
        with autocast(device, amp):
            mu, _ = vae.encode(x[i:i + chunk].to(device))
            _, logits = vae.decode(mu)
        if logits is None:
            raise SystemExit("this VAE has no LV-mask head; pass a VAE trained with Dice (e.g. the baseline's)")
        out.append((logits.float() > 0)[:, 0].cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def regressor_features(model, frames, fps, rc, device, amp):
    """512-d features and predicted EF for one centred clip, as the regressor sees it."""
    n, nf, cs = len(frames), rc["num_frames"], rc["clip_seconds"]
    start = max(0.0, n / fps - cs) / 2
    idx = np.clip(np.round((start + np.arange(nf) * cs / nf) * fps).astype(int), 0, n - 1)
    x = prepare(to_tensor(frames[idx], S)[None].to(device))
    with autocast(device, amp):
        h = model.stem(x)
        for layer in (model.layer1, model.layer2, model.layer3, model.layer4):
            h = layer(h)
        f = model.avgpool(h).flatten(1).float()
        pred = model.fc(f).float()
    return f[0].cpu().numpy(), float(pred[0, 0])


def appearance(frames):
    """Average frame at 56x56, standardised: depth, sector shape and brightness, not motion."""
    m = cv2.resize(np.asarray(frames, np.float32).mean(0), (56, 56), interpolation=cv2.INTER_AREA).ravel()
    return (m - m.mean()) / (m.std() + 1e-6)


def measure(name, root, row, ctx):
    frames = np.asarray(load_video(video_path(root, row.FileName), ctx["cache"] if name == "real" else None))
    fps = float(row.FPS)
    masks = lv_masks(ctx["vae"], frames, ctx["device"], ctx["amp"])
    raw = masks.reshape(len(masks), -1).sum(1).astype(float)
    area = np.convolve(np.pad(raw, 1, mode="edge"), np.ones(3) / 3, mode="valid")     # 3-frame smoothing
    ed_a, es_a = np.percentile(area, 95), np.percentile(area, 5)          # robust over several beats
    feat, pred = regressor_features(ctx["model"], frames, fps, ctx["rc"], ctx["device"], ctx["amp"])
    ed_i, es_i = int(np.argmax(area)), int(np.argmin(area))
    return {"group": name, "FileName": row.FileName, "EF": float(row.EF), "PredEF": pred, "fps": fps,
            "n_frames": len(frames), "ed_area_pct": 100 * ed_a / S ** 2, "es_area_pct": 100 * es_a / S ** 2,
            "fac": (ed_a - es_a) / ed_a if ed_a > 0 else np.nan,
            "_feat": feat, "_app": appearance(frames), "_frames": frames,
            "_ed": (to_tensor(frames[ed_i], S), masks[ed_i]), "_es": (to_tensor(frames[es_i], S), masks[es_i])}


def cos_dist(a, b):
    a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8)
    b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-8)
    return 1 - a @ b.T


def spread(x):
    """Average pairwise cosine distance within a group: higher = more varied."""
    if len(x) < 2:
        return float("nan")
    d = cos_dist(x, x)
    return float(d[np.triu_indices(len(x), 1)].mean())


# --------------------------------------------------------------------------- pictures
def _label(img, text):
    for color, thick in ((0, 3), (255, 1)):
        cv2.putText(img, text, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, thick, cv2.LINE_AA)
    return img


def grid_video(recs, path, seconds, fps_out, zoom, cols=5):
    t = np.arange(int(seconds * fps_out)) / fps_out
    tiles = []
    for r in recs:
        f = r["_frames"]
        idx = np.floor(t * r["fps"]).astype(int) % len(f)                    # loop short videos
        clip = np.stack([cv2.resize(cv2.resize(x, (S, S), interpolation=cv2.INTER_AREA), (S * zoom, S * zoom),
                                    interpolation=cv2.INTER_NEAREST) for x in f[idx]])
        tiles.append(np.stack([_label(x.copy(), f"EF {r['EF']:.0f}") for x in clip]))
    rows = math.ceil(len(tiles) / cols)
    blank = np.zeros_like(tiles[0])
    tiles += [blank] * (rows * cols - len(tiles))
    grid = np.concatenate([np.concatenate(tiles[i * cols:(i + 1) * cols], axis=2) for i in range(rows)], axis=1)
    retry(lambda: save_video(path, grid, fps_out), path.name)


def _frame_bgr(t_and_mask, zoom, color):
    t, mask = t_and_mask
    img = ((t[0].numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
    img = cv2.cvtColor(cv2.resize(img, (S * zoom, S * zoom), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
    m = cv2.resize(mask.astype(np.uint8), (S * zoom, S * zoom), interpolation=cv2.INTER_NEAREST)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, contours, -1, color, 1, cv2.LINE_AA)
    return img


def _caption(width, text):
    bar = np.full((20, width, 3), 255, np.uint8)
    cv2.putText(bar, text, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (40, 40, 40), 1, cv2.LINE_AA)
    return bar


def _tile(cells, cols):
    rows = math.ceil(len(cells) / cols)
    blank = np.full_like(cells[0], 255)
    cells = cells + [blank] * (rows * cols - len(cells))
    pad = lambda c: cv2.copyMakeBorder(c, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255))   # noqa: E731
    return np.concatenate([np.concatenate([pad(c) for c in cells[i * cols:(i + 1) * cols]], axis=1)
                           for i in range(rows)], axis=0)


def ed_es_sheet(recs, path, zoom, cols=3):
    cells = []
    for r in recs:
        pair = np.concatenate([_frame_bgr(r["_ed"], zoom, (60, 200, 60)), _frame_bgr(r["_es"], zoom, (60, 60, 230))], 1)
        text = f"EF {r['EF']:.0f}  pred {r['PredEF']:.0f}  FAC {r['fac']:.2f}  ED area {r['ed_area_pct']:.1f}%"
        cells.append(np.concatenate([pair, _caption(pair.shape[1], text)], 0))
    retry(lambda: cv2.imwrite(str(path), _tile(cells, cols)), path.name)


def nearest_sheet(recs, pool, path, zoom, cols=2, k=10):
    """Each synthetic video's largest-LV frame next to the most similar real training video's."""
    order = sorted(recs, key=lambda r: r["nn_app_dist"])[:k]
    by_name = {p["FileName"]: p for p in pool}
    cells = []
    for r in order:
        p = by_name[r["nn_app_file"]]
        pair = np.concatenate([_frame_bgr(r["_ed"], zoom, (60, 200, 60)), _frame_bgr(p["_ed"], zoom, (60, 200, 60))], 1)
        text = f"syn EF {r['EF']:.0f} | real EF {p['EF']:.0f} ({p['FileName']})  dist {r['nn_app_dist']:.2f}"
        cells.append(np.concatenate([pair, _caption(pair.shape[1], text)], 0))
    retry(lambda: cv2.imwrite(str(path), _tile(cells, cols)), path.name)


# --------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--site", help="site.yaml of a finished ablation (paths come from its plan.json)")
    p.add_argument("--scale", default="small")
    p.add_argument("--variants", default="baseline", help="with --site: comma-separated variants")
    p.add_argument("--generator-seeds", default="0", help="with --site: comma-separated generator seeds")
    p.add_argument("--synthetic", action="append", default=[], metavar="NAME=DIR", help="extra synthetic set")
    p.add_argument("--real-root", help="EchoNet-Dynamic folder (default: the site's data_root)")
    p.add_argument("--cache-dir", help="preprocessed .npy cache for real videos (default: the site's)")
    p.add_argument("--vae", help="VAE with an LV-mask head (default: the baseline's, generator 0)")
    p.add_argument("--regressor", help="real-only EF regressor best.pt (default: the scale's, first seed)")
    p.add_argument("--out", help="output folder (default: <output_root>/<scale>/checks/low_ef_review)")
    p.add_argument("--ef-min", type=float, default=15.0)
    p.add_argument("--ef-max", type=float, default=35.0)
    p.add_argument("--n", type=int, default=20, help="videos per group in the grids and sheets")
    p.add_argument("--pool", type=int, default=300, help="real TRAIN videos searched for nearest neighbours")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--grid-seconds", type=float, default=3.0)
    p.add_argument("--zoom", type=int, default=2)
    args = p.parse_args()

    real_root, groups, vae_path, reg_path, cache, out = resolve(args)
    out.mkdir(parents=True, exist_ok=True)
    device = get_device()
    ck = load_checkpoint(reg_path)
    model = make_regressor(pretrained=False)
    model.load_state_dict(ck["model"])
    ctx = {"vae": load_vae(vae_path, device), "model": model.to(device).eval(), "rc": ck["regressor_cfg"],
           "device": device, "amp": device.type == "cuda", "cache": cache}
    lo, hi, min_s = args.ef_min, args.ef_max, ck["regressor_cfg"]["clip_seconds"]
    print(f"EF {lo:g}-{hi:g}; VAE {vae_path}; regressor {reg_path}; device {device}")

    # Real: the shown group, plus a larger pool for nearest-neighbour search (the shown ones included).
    real_df = read_file_list(real_root, "TRAIN")
    pool_df = pick(real_df, lo, hi, max(args.pool, args.n), args.seed, min_s)      # already in random order
    shown = set(pool_df.FileName[:args.n])
    pool = []
    for row in pool_df.itertuples(index=False):
        r = measure("real", real_root, row, ctx)
        if r["FileName"] not in shown:
            del r["_frames"]                                                       # only shown videos are played
        pool.append(r)
    print(f"real: {len(pool)} TRAIN videos with EF {lo:g}-{hi:g} measured")
    recs = {"real": [r for r in pool if r["FileName"] in shown]}
    for name, root in groups.items():
        df = pick(read_file_list(root), lo, hi, args.n, args.seed, min_s)
        recs[name] = [measure(name, root, row, ctx) for row in df.itertuples(index=False)]
        print(f"{name}: {len(recs[name])} videos with requested EF {lo:g}-{hi:g} measured")

    # Regressor features are all positive (after ReLU), so cosine distances between raw features are tiny and
    # alike; standardise every dimension against the real pool so distances measure differences between videos.
    raw = np.stack([r["_feat"] for r in pool])
    mu, sd = raw.mean(0), raw.std(0) + 1e-6
    for r in {id(x): x for g in [pool, *recs.values()] for x in g}.values():
        r["_feat"] = (r["_feat"] - mu) / sd

    # Nearest real training video, in feature and appearance space (a video never matches itself).
    pool_f, pool_a = np.stack([r["_feat"] for r in pool]), np.stack([r["_app"] for r in pool])
    names = np.array([r["FileName"] for r in pool])
    for group in recs.values():
        for r in group:
            for key, mat in (("feat", pool_f), ("app", pool_a)):
                d = cos_dist(r[f"_{key}"][None], mat)[0]
                d[names == r["FileName"]] = np.inf
                j = int(np.argmin(d))
                r[f"nn_{key}_dist"], r[f"nn_{key}_file"] = float(d[j]), str(names[j])

    rows, table = [], []
    for name, group in recs.items():
        if not group:
            continue
        grid_video(group, out / f"grid_{name}.avi", args.grid_seconds, 20, args.zoom)
        ed_es_sheet(group, out / f"sheet_{name}.png", args.zoom)
        if name != "real":
            nearest_sheet(group, pool, out / f"nearest_{name}.png", args.zoom)
        df = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in group])
        rows.append(df)
        table.append({"group": name, "videos": len(df), "ef": df.EF.mean(), "pred": df.PredEF.mean(),
                      "ed": df.ed_area_pct.mean(), "ed_sd": df.ed_area_pct.std(), "fac": df.fac.mean(),
                      "fac_sd": df.fac.std(), "spread_feat": spread(np.stack([r["_feat"] for r in group])),
                      "spread_app": spread(np.stack([r["_app"] for r in group])),
                      "nn_feat": df.nn_feat_dist.median(), "nn_app": df.nn_app_dist.median()})
    retry(lambda: pd.concat(rows).to_csv(out / "videos.csv", index=False), "videos.csv")
    write_json(out / "summary.json", table)

    real = next(t for t in table if t["group"] == "real")
    md = [f"# Low-EF review: EF {lo:g}-{hi:g}", "",
          "EF is the true EF (real) or the requested EF (synthetic); predicted EF is the real-only regressor's. ED and "
          "ES area are the LV's largest and smallest area (% of the image, VAE mask head); FAC = (ED − ES) / ED. Spread "
          "is the average cosine distance between a group's videos (higher = more varied), in regressor features and "
          "in appearance (average frame). Nearest real is the median distance to the most similar real training video "
          f"(from {len(pool)} with EF {lo:g}-{hi:g}).", "",
          "| Group | Videos | EF | Predicted EF | ED area % (SD) | FAC (SD) | Spread: features | Spread: appearance "
          "| Nearest real: features | Nearest real: appearance |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for t in table:
        rel = "" if t is real else (f" ({t['spread_feat'] / real['spread_feat']:.0%})" if real["spread_feat"] else "")
        rel_a = "" if t is real else (f" ({t['spread_app'] / real['spread_app']:.0%})" if real["spread_app"] else "")
        md.append(f"| {t['group']} | {t['videos']} | {t['ef']:.1f} | {t['pred']:.1f} | {t['ed']:.1f} ({t['ed_sd']:.1f}) | "
                  f"{t['fac']:.2f} ({t['fac_sd']:.2f}) | {t['spread_feat']:.3f}{rel} | {t['spread_app']:.3f}{rel_a} | "
                  f"{t['nn_feat']:.3f} | {t['nn_app']:.3f} |")
    md += ["", "Percentages after a spread are relative to the real group.", "", "## How to read it", "",
           "- **Lack of variety:** synthetic spreads well below the real group's, a smaller SD of ED area and FAC, and "
           "grids where the hearts look alike.",
           "- **Videos healthier than their label:** synthetic FAC clearly above the real group's at similar EF, and "
           "predicted EF above the requested EF.",
           "- **Copying training videos:** nearest-real distances for synthetic videos well below the real group's "
           "(real videos are compared with other real videos, so theirs is the reference); check nearest_*.png.",
           "- **Generator-to-generator differences:** compare the same variant across generator seeds.", "",
           "With about 20 videos per group these are indications, not tests; the grids and sheets are the main evidence."]
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\nWrote {out.as_posix()}")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
