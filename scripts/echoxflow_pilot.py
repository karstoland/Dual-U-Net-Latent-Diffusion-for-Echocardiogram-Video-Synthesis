"""EchoXFlow pilot: is the dataset usable next to EchoNet-Dynamic?

Downloads a few EchoXFlow exams, converts their apical 4-chamber (A4C) B-mode recordings into
EchoNet-style videos (112x112 grayscale AVI + FileList.csv), derives EF from the LV contours where
they can be read, and makes a local review sheet. Keep all outputs private. See guides/access.md.

Runs in its own environment, because the EchoXFlow toolkit needs Python 3.13+:

    py -3.13 -m venv %USERPROFILE%\\venvs\\echoxflow
    %USERPROFILE%\\venvs\\echoxflow\\Scripts\\pip install numpy pandas opencv-python huggingface_hub git+https://github.com/Ahus-AIM/EchoXFlow

Then (all steps are separate so each can be checked):

    python scripts/echoxflow_pilot.py fetch   --data echoxflow_data --exams 5 --revision 6e2d58e5d465578306fd2d52882395705bbdadad
    python scripts/echoxflow_pilot.py inspect --data echoxflow_data               # print one A4C recording's layout
    python scripts/echoxflow_pilot.py convert --data echoxflow_data --out echoxflow_a4c
    python scripts/echoxflow_pilot.py efs     --data echoxflow_data --out echoxflow_a4c/ef_details.csv

`fetch --revision <commit>` downloads one version of the dataset (the pilot's files came from commit
6e2d58e5d465578306fd2d52882395705bbdadad); `convert` and `efs` print the commit the downloaded files
came from, as huggingface_hub records it beside them.

A4C recordings are those where both of the dataset's view classifiers say apical 4-chamber (the
same "consensus" rule as the EchoXFlow toolkit). Only those with B-mode at >= 25 fps for >= 2 s are
converted: recordings with colour or spectral Doppler run B-mode at 9-20 fps.

EF is per exam, as in EchoNet: it comes from the exam's LV strain analysis (separate recordings with
per-frame LV contours in metres for the apical views, no images). The A4C and A2C contours are found by
matching their timestamps to the analysis's A4C/A2C segment curves; EF is the biplane area-length value
(V = 8 A4 A2 / (3 pi L)) from the frames with the largest and smallest LV area, or the single-plane A4C
value when there is no A2C contour. It is an estimate from the scanner's tracking, not a clinical report.
About half of the exams have an LV strain analysis. `inspect` prints a recording's arrays and annotations.
`efs` writes, for every LV strain analysis, the views found, the biplane and single-plane EFs and the
biplane volumes and lengths at end-diastole and end-systole (`convert` writes the same ef_details.csv).
"""
import argparse
import json
import random
import sys
import tarfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

REPO = "Ahus-AIM/EchoXFlow"
VIEW_CSV = "view_classifier_probabilities.csv"
BMODE = "2d_brightness_mode"
S = 112


# --------------------------------------------------------------------------- views and exams
def a4c_table(data: Path) -> pd.DataFrame:
    """Recordings both view classifiers call apical 4-chamber."""
    df = pd.read_csv(data / VIEW_CSV, low_memory=False)
    need = {"exam_id", "recording_id", "echoprime_top1", "echofine_top1"}
    if need - set(df.columns):
        raise SystemExit(f"{VIEW_CSV} lacks {sorted(need - set(df.columns))}; its columns are: {list(df.columns)[:12]} ...")
    if "skip_reason" in df.columns:
        df = df[df.skip_reason.isna() | (df.skip_reason.astype(str).str.strip() == "")]
    a4c = (df.echoprime_top1.astype(str).str.upper() == "A4C") & df.echofine_top1.astype(str).str.lower().str.startswith("a4ch")
    keep = [c for c in ("exam_id", "recording_id", "zarr_path", "five_fold_split", "n_frames", "echoprime_top1_prob",
                        "echofine_top1", "echofine_top1_prob") if c in df.columns]
    return df.loc[a4c, keep].reset_index(drop=True)


def cmd_fetch(args):
    from huggingface_hub import HfApi, hf_hub_download
    data = Path(args.data)
    data.mkdir(parents=True, exist_ok=True)
    if not (data / VIEW_CSV).exists():
        hf_hub_download(REPO, VIEW_CSV, repo_type="dataset", local_dir=data, revision=args.revision)
    a4c = a4c_table(data)
    counts = a4c.groupby("exam_id").size()
    counts = counts[counts >= args.min_a4c]
    print(f"{len(a4c)} A4C recordings in {a4c.exam_id.nunique()} exams; {len(counts)} exams have >= {args.min_a4c}")
    sizes = {Path(f.path).stem: f.size for f in HfApi().get_paths_info(
        REPO, [f"exams/{e}.tar" for e in counts.index], repo_type="dataset", revision=args.revision)
        if getattr(f, "size", None)}
    small = sorted(e for e, s in sizes.items() if s <= args.max_gb * 1e9)
    random.Random(args.seed).shuffle(small)
    chosen = small[:args.exams]
    total = sum(sizes[e] for e in chosen) / 1e9
    print(f"downloading {len(chosen)} exams ({total:.1f} GB; each <= {args.max_gb} GB): {', '.join(chosen)}")
    for e in chosen:
        if (data / "exams" / e).exists():
            print(f"  {e}: already extracted")
            continue
        tar_path = Path(hf_hub_download(REPO, f"exams/{e}.tar", repo_type="dataset", local_dir=data,
                                        revision=args.revision))
        with tarfile.open(tar_path) as tar:
            tar.extractall(data, filter="data")        # "data" filter: no absolute paths, links or devices
        if not args.keep_tar:
            tar_path.unlink()
        print(f"  {e}: {sizes[e] / 1e9:.2f} GB, {int(counts[e])} A4C recordings")


# --------------------------------------------------------------------------- recordings
def find_zarr(data: Path, recording_id: str):
    hits = list((data / "exams").glob(f"*/{recording_id}.zarr"))
    return hits[0] if hits else None


def local_a4c(data: Path) -> pd.DataFrame:
    a4c = a4c_table(data)
    a4c["path"] = [find_zarr(data, r) for r in a4c.recording_id]
    return a4c[a4c.path.notna()].reset_index(drop=True)


def cmd_inspect(args):
    import zarr
    from echoxflow import open_recording
    rows = local_a4c(Path(args.data))
    if rows.empty:
        raise SystemExit("no downloaded A4C recordings; run fetch first")
    row = rows[rows.recording_id == args.recording].iloc[0] if args.recording else rows.iloc[0]
    print(f"recording {row.recording_id} (exam {row.exam_id}): {row.path}\n")
    root = zarr.open_group(str(row.path), mode="r")
    print("root attribute keys:", sorted(root.attrs.asdict()))
    with open_recording(row.path) as store:
        print("\narrays:")
        for p in sorted(store.array_paths):
            print(f"  {p}  shape={store.array_shape(p)}")
        meta = store.stream_metadata(BMODE)
        print(f"\n{BMODE} geometry: {meta.geometry}")
        print("\nannotations:")
        for a in store.list_annotations():
            print(f"  kind={a.kind} name={a.name} path={a.path} shape={a.shape} target={a.target} "
                  f"coordinates={a.coordinate_type}")
        for a in store.list_annotations():
            if "contour" in f"{a.kind} {a.path}".lower():
                arr = np.asarray(store.load_array(a.path))
                print(f"\nfirst contour array {a.path}: shape {arr.shape}, dtype {arr.dtype}, "
                      f"range {np.nanmin(arr):.4g}..{np.nanmax(arr):.4g}")
                print("first values:", np.array2string(arr.reshape(-1)[:12], precision=4))
                break
    docs = json.dumps(root.attrs.asdict(), default=str)
    i = docs.find("contour")
    if i >= 0:
        print("\nroot attributes around the first 'contour':\n" + docs[max(0, i - 600):i + 900])


# --------------------------------------------------------------------------- conversion
def to_echonet_frames(cart: np.ndarray, mask: np.ndarray, size: int = S, depth_fraction: float = 0.8) -> np.ndarray:
    """Cartesian frames [T, H, W] -> EchoNet-like [T, size, size].

    EchoNet-Dynamic videos are a square with the sector apex at the top centre, reaching only part of the
    way down the sector and cutting off its sides, so the heart fills the frame. This takes a square whose
    side is `depth_fraction` of the sector depth, from the apex down, centred on it (zero-padded where the
    square leaves the image), and resizes it."""
    rows, _ = np.where(mask)
    top = rows.min()
    apex_x = int(round(np.where(mask[top])[0].mean()))
    side = max(8, int(round(depth_fraction * (rows.max() - top + 1))))
    t, h, w = cart.shape
    out = np.zeros((t, side, side), np.uint8)
    x0 = apex_x - side // 2
    src = np.clip(cart[:, top:top + side, max(0, x0):min(w, x0 + side)], 0, 255).astype(np.uint8)
    out[:, :src.shape[1], max(0, -x0):max(0, -x0) + src.shape[2]] = src
    return np.stack([cv2.resize(f, (size, size), interpolation=cv2.INTER_AREA) for f in out])


def polygon_area(pts: np.ndarray) -> float:
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def area_length_volume(pts: np.ndarray) -> float:
    """Single-plane area-length volume of an LV contour [P, 2] (Cartesian). An open contour runs from one
    side of the mitral annulus round the apex to the other, so the long axis runs from the midpoint of
    its ends to the farthest point (the apex)."""
    pts = pts[np.isfinite(pts).all(1)]
    if len(pts) < 5:
        return float("nan")
    base = (pts[0] + pts[-1]) / 2
    length = np.linalg.norm(pts - base, axis=1).max()
    return 8 * polygon_area(pts) ** 2 / (3 * np.pi * length) if length > 0 else float("nan")


def ef_from_contours(contours: np.ndarray) -> float:
    """EF (%) from per-frame contours [T, P, 2]: largest against smallest area-length volume."""
    vols = np.array([area_length_volume(c) for c in contours])
    vols = vols[np.isfinite(vols) & (vols > 0)]
    if len(vols) < 2:
        return float("nan")
    return float(100 * (vols.max() - vols.min()) / vols.max())


def endocardium(points: np.ndarray, group_size: int = 5, endo_index: int = 0):
    """LV strain contours [T, rows * group_size, 2] -> endocardial outline [T, rows, 2].

    The scanner's LV speckle tracking stores, for each frame, rows of `group_size` points running
    across the wall (point 0 on the endocardium, the last on the epicardium); the rows follow the
    wall from one side of the mitral annulus round the apex to the other (EchoXFlow's
    LV_GROUP_LAYOUT, echoxflow.scan.contours)."""
    t, n, _ = points.shape
    if n % group_size:
        return None
    return points.reshape(t, n // group_size, group_size, 2)[:, :, endo_index, :]


def area_and_length(pts: np.ndarray) -> tuple[float, float]:
    pts = pts[np.isfinite(pts).all(1)]
    if len(pts) < 5:
        return float("nan"), float("nan")
    return polygon_area(pts), float(np.linalg.norm(pts - (pts[0] + pts[-1]) / 2, axis=1).max())


def ed_es(endo: np.ndarray):
    """(area, long axis) at end-diastole and end-systole: the frames with the largest and smallest area."""
    al = np.array([area_and_length(c) for c in endo])
    ok = np.isfinite(al).all(1)
    if ok.sum() < 2:
        return None
    al = al[ok]
    return al[al[:, 0].argmax()], al[al[:, 0].argmin()]


def biplane_phases(a4c: np.ndarray, a2c: np.ndarray):
    """Biplane area-length volumes V = 8 A4 A2 / (3 pi L), L the shorter of the two long axes, at end-diastole and
    end-systole (each view's frames of largest and smallest area), with the long axes, in the contours' units:
    {"edv", "esv", "a4c_len_ed", "a4c_len_es", "a2c_len_ed", "a2c_len_es"}; None without two usable frames."""
    e4, e2 = ed_es(a4c), ed_es(a2c)
    if e4 is None or e2 is None:
        return None
    vol = lambda p4, p2: 8 * p4[0] * p2[0] / (3 * np.pi * min(p4[1], p2[1]))   # noqa: E731
    return {"edv": float(vol(e4[0], e2[0])), "esv": float(vol(e4[1], e2[1])), "a4c_len_ed": float(e4[0][1]),
            "a4c_len_es": float(e4[1][1]), "a2c_len_ed": float(e2[0][1]), "a2c_len_es": float(e2[1][1])}


def biplane_ef(a4c: np.ndarray, a2c: np.ndarray) -> float:
    """Biplane area-length EF (%) from biplane_phases."""
    b = biplane_phases(a4c, a2c)
    if b is None:
        return float("nan")
    return float(100 * (b["edv"] - b["esv"]) / b["edv"]) if b["edv"] > 0 else float("nan")


def strain_views(store) -> dict:
    """{"a4c"/"a2c"/"a3c": endocardial outlines [T, rows, 2]} from an LV strain recording. A contour's view
    is the one whose segment-curve timestamps (timestamps/aha_<view>_native) match its own; names such as
    "4ch"/"2ch" are the fallback. Contours whose view cannot be told are left out."""
    g, views = store.group, {}
    for path in sorted(p for p in store.array_paths if p.startswith("annotations/") and p.endswith("_contour")):
        name = path.removeprefix("annotations/").removesuffix("_contour")
        ts_path = f"timestamps/{name}_contour"
        ts = np.asarray(g[ts_path][:]) if ts_path in g else None
        match = [v for v in ("a4c", "a2c", "a3c") if ts is not None and f"timestamps/aha_{v}_native" in g
                 and g[f"timestamps/aha_{v}_native"].shape[0] == len(ts)
                 and np.allclose(g[f"timestamps/aha_{v}_native"][:], ts)]
        if not match:
            match = [v for v, key in (("a4c", "4ch"), ("a2c", "2ch"), ("a3c", "3ch")) if key in name.lower()]
        if len(match) != 1 or match[0] in views:
            continue
        arr = np.asarray(store.load_array(path), dtype=float)
        endo = endocardium(arr) if arr.ndim == 3 and arr.shape[-1] == 2 else None
        if endo is not None:
            views[match[0]] = endo
    return views


def strain_analyses(data: Path, exam_ids) -> list[dict]:
    """One row per LV strain analysis of these exams (contours in metres): the views found; the single-plane A4C
    and A2C EFs; when both views are there, the biplane EF with its volumes (mL) and long axes (cm) at end-diastole
    and end-systole; and `method`/`ef`, the analysis's value for its exam's EF (biplane when both views are there,
    single-plane A4C otherwise)."""
    import zarr
    from echoxflow import open_recording
    nan, rows = float("nan"), []
    for exam in exam_ids:
        for z in sorted((data / "exams" / exam).glob("*.zarr")):
            if "2d_left_ventricular_strain" not in (zarr.open_group(str(z), mode="r").attrs.get("content_types") or []):
                continue
            with open_recording(z) as store:
                v = strain_views(store)
            both = "a4c" in v and "a2c" in v
            b = biplane_phases(v["a4c"], v["a2c"]) if both else None
            r = {"exam_id": exam, "analysis": z.stem, "views": "+".join(sorted(v)) or "none",
                 "method": "biplane area-length" if both else "single-plane A4C area-length" if "a4c" in v else "",
                 "biplane_ef": biplane_ef(v["a4c"], v["a2c"]) if both else nan,
                 "a4c_ef": ef_from_contours(v["a4c"]) if "a4c" in v else nan,
                 "a2c_ef": ef_from_contours(v["a2c"]) if "a2c" in v else nan}
            r["ef"] = r["biplane_ef"] if both else r["a4c_ef"]
            r.update({f"{k}_ml": b[k] * 1e6 if b else nan for k in ("edv", "esv")})                     # m^3 -> mL
            r.update({f"{k}_cm": b[k] * 100 if b else nan
                      for k in ("a4c_len_ed", "a4c_len_es", "a2c_len_ed", "a2c_len_es")})               # m -> cm
            rows.append(r)
    return rows


def _preferred(analyses) -> list[dict]:
    """The analyses an exam's EF comes from: its biplane ones, or its single-plane ones when it has none."""
    found = [r for r in analyses if r["method"] and np.isfinite(r["ef"])]
    return [r for r in found if r["method"].startswith("biplane")] or found


def exam_efs_from(analyses) -> dict:
    """{exam_id: (EF, method)} from strain_analyses rows: the median over each exam's preferred analyses."""
    out = {}
    for exam in dict.fromkeys(r["exam_id"] for r in analyses):
        best = _preferred([r for r in analyses if r["exam_id"] == exam])
        if best:
            out[exam] = (float(np.median([r["ef"] for r in best])), f"{best[0]['method']} ({len(best)} analysis)")
    return out


def exam_efs(data: Path, exam_ids) -> dict:
    """{exam_id: (EF, method)} from each exam's LV strain recordings: biplane (A4C + A2C) when both views
    are there, single-plane A4C otherwise; the median when an exam has several analyses."""
    return exam_efs_from(strain_analyses(data, exam_ids))


def ef_table(analyses) -> pd.DataFrame:
    """strain_analyses rows as a table (ef_details.csv), `used` marking those each exam's EF comes from."""
    used = {id(r) for exam in dict.fromkeys(r["exam_id"] for r in analyses)
            for r in _preferred([a for a in analyses if a["exam_id"] == exam])}
    return pd.DataFrame([{**r, "used": id(r) in used} for r in analyses]).round(2)


def downloaded_revisions(data: Path) -> list[str]:
    """Dataset commits the downloaded files came from, as huggingface_hub records them beside a local_dir download
    (first line of each .cache/huggingface/download/**/*.metadata file)."""
    meta = (data / ".cache" / "huggingface" / "download").rglob("*.metadata")
    return sorted({t.splitlines()[0].strip() for t in (m.read_text(errors="replace") for m in meta) if t.strip()})


def grey_map(store):
    """The recording's display grey map as a 256-entry uint8 curve, or None.

    The B-mode data are the scanner's raw 8-bit codes; the image a sonographer sees (and EchoNet stores)
    passes them through a grey map, which darkens low codes so the blood pool turns black. EchoXFlow keeps
    each recording's tables in data/lookup_tables/; the grey map is the near-grey, monotonic 256x3 table
    (a slight colour tint). B-mode sectors do not reference it explicitly, so it is used only when a
    recording has exactly one such table."""
    found = {}
    for path in store.array_paths:
        if not path.startswith("data/lookup_tables/") or store.array_shape(path) != (256, 3):
            continue
        t = np.asarray(store.load_array(path)).astype(float)
        if (t.max(1) - t.min(1)).max() <= 24 and np.all(np.diff(t.mean(1)) >= -1):
            luma = t @ np.array([0.299, 0.587, 0.114])
            found[luma.round().astype(np.uint8).tobytes()] = luma
    if len(found) != 1:
        return None
    return np.clip(np.round(next(iter(found.values()))), 0, 255).astype(np.uint8)


def save_avi(path: Path, frames: np.ndarray, fps: float):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), float(fps), (S, S))
    for f in frames:
        w.write(cv2.cvtColor(f, cv2.COLOR_GRAY2BGR))
    w.release()


def cmd_convert(args):
    from echoxflow import open_recording
    from echoxflow.scan.conversion import sector_stack_to_cartesian_array
    data, out = Path(args.data), Path(args.out)
    (out / "Videos").mkdir(parents=True, exist_ok=True)
    rows, results, skipped = local_a4c(data), [], {}
    analyses = strain_analyses(data, sorted(rows.exam_id.unique()))
    ef_table(analyses).to_csv(out / "ef_details.csv", index=False)          # volumes, lengths and EFs of every analysis
    efs = exam_efs_from(analyses)
    print(f"{len(rows)} downloaded A4C recordings in {rows.exam_id.nunique()} exams; EF from LV strain for "
          f"{len(efs)} exams: " + ", ".join(f"{e} {v[0]:.0f} ({v[1]})" for e, v in efs.items()))
    for row in rows.itertuples(index=False):
        try:
            with open_recording(row.path) as store:
                types = sorted(str(t) for t in (store.group.attrs.get("content_types") or ()))
                ts = np.asarray(store.load_timestamps(BMODE))
                fps = float(1 / np.median(np.diff(ts))) if len(ts) > 1 else 0.0
                if fps < args.min_fps or len(ts) / max(fps, 1e-6) < args.min_seconds:
                    # recordings with colour or spectral Doppler run B-mode at 9-20 fps
                    key = "+".join(t for t in types if t != BMODE) or "B-mode only"
                    skipped[key] = skipped.get(key, 0) + 1
                    continue
                stream = store.load_stream(BMODE)
                frames, geom = np.asarray(stream.data), stream.metadata.geometry
                if geom is None or frames.ndim != 3:
                    raise ValueError(f"no sector geometry or unexpected shape {frames.shape}")
                lut = grey_map(store) if args.grey_map else None
                if lut is not None:
                    frames = lut[frames]
                cart = sector_stack_to_cartesian_array(frames, geom, output_height=args.height)
                video = to_echonet_frames(np.asarray(cart.data), np.asarray(cart.mask), depth_fraction=args.depth_fraction)
        except Exception as e:                                  # one odd recording must not stop the pilot
            print(f"  {row.recording_id}: skipped ({type(e).__name__}: {e})")
            continue
        ef, how = efs.get(row.exam_id, (float("nan"), "no LV strain analysis in this exam"))
        save_avi(out / "Videos" / f"{row.recording_id}.avi", video, fps)
        results.append({"FileName": row.recording_id, "EF": round(ef, 2), "ESV": np.nan, "EDV": np.nan,
                        "FrameHeight": S, "FrameWidth": S, "FPS": round(fps, 3), "NumberOfFrames": len(video),
                        "Split": "PILOT", "ExamId": row.exam_id, "Seconds": round(len(video) / fps, 2),
                        "ContentTypes": "+".join(types), "GreyMap": lut is not None, "EFMethod": how})
        print(f"  {row.recording_id}: {len(video)} frames at {fps:.1f} fps, EF {ef:.1f}")
    if skipped:
        print(f"skipped (below {args.min_fps:g} fps or {args.min_seconds:g} s): "
              + ", ".join(f"{v} with {k}" for k, v in skipped.items()))
    if not results:
        raise SystemExit("nothing converted")
    fl = pd.DataFrame(results)
    fl.to_csv(out / "FileList.csv", index=False)
    make_sheet(out, fl, Path(args.echonet) if args.echonet else None, args.seed)
    ef = fl.EF.dropna()
    lines = [f"{len(fl)} A4C recordings from {fl.ExamId.nunique()} exams converted to {out / 'Videos'}",
             f"frame rate: median {fl.FPS.median():.1f} fps (range {fl.FPS.min():.1f}-{fl.FPS.max():.1f})",
             f"length: median {fl.Seconds.median():.1f} s (range {fl.Seconds.min():.1f}-{fl.Seconds.max():.1f}); "
             f"{(fl.Seconds >= 2).mean():.0%} reach the 2 s the pipeline needs",
             f"EF computed for {len(ef)} of {len(fl)}" + (f": median {ef.median():.0f}, "
                                                          f"{(ef < 40).sum()} below 40, {(ef < 30).sum()} below 30" if len(ef) else ""),
             f"display grey map applied to {int(fl.GreyMap.sum())} of {len(fl)} (the rest stay raw)",
             "EF methods: " + "; ".join(f"{k} ({v})" for k, v in fl.EFMethod.value_counts().items())
             + "; per analysis in ef_details.csv",
             "dataset revision of the downloaded files: " + (", ".join(downloaded_revisions(data)) or "not recorded")]
    (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))


def cmd_efs(args):
    data = Path(args.data)
    rows = local_a4c(data)
    if rows.empty:
        raise SystemExit("no downloaded A4C recordings; run fetch first")
    table = ef_table(strain_analyses(data, sorted(rows.exam_id.unique())))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(table.to_string(index=False))
    print(f"\nWrote {out}; dataset revision of the downloaded files: "
          + (", ".join(downloaded_revisions(data)) or "not recorded"))


def first_frame(path: Path):
    cap = cv2.VideoCapture(str(path))
    ok, f = cap.read()
    cap.release()
    return cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) if ok else None


def make_sheet(out: Path, fl: pd.DataFrame, echonet, seed, n=8, zoom=2):
    """Top row(s): EchoXFlow first frames; bottom: EchoNet-Dynamic first frames, for a look at the domain gap."""
    def tiles(paths_labels):
        t = []
        for p, lab in paths_labels:
            f = first_frame(p)
            if f is None:
                continue
            f = cv2.resize(cv2.resize(f, (S, S)), (S * zoom, S * zoom), interpolation=cv2.INTER_NEAREST)
            cv2.putText(f, lab, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, 255, 1, cv2.LINE_AA)
            t.append(f)
        return t
    pick = fl.sample(n=min(n, len(fl)), random_state=seed)
    rows = [tiles([(out / "Videos" / f"{r.FileName}.avi", "EchoXFlow" + ("" if np.isnan(r.EF) else f" EF {r.EF:.0f}"))
                   for r in pick.itertuples()])]
    if echonet is not None and (echonet / "FileList.csv").exists():
        en = pd.read_csv(echonet / "FileList.csv")
        en = en[en.Split.astype(str).str.upper() == "TRAIN"].sample(n=n, random_state=seed)
        rows.append(tiles([(echonet / "Videos" / f"{str(r.FileName).removesuffix('.avi')}.avi", f"EchoNet EF {r.EF:.0f}")
                           for r in en.itertuples()]))
    width = max(len(r) for r in rows)
    blank = np.zeros((S * zoom, S * zoom), np.uint8)
    sheet = np.concatenate([np.concatenate(r + [blank] * (width - len(r)), axis=1) for r in rows if r], axis=0)
    cv2.imwrite(str(out / "sheet.png"), sheet)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="download the view table and a few exams with A4C recordings")
    f.add_argument("--data", required=True)
    f.add_argument("--exams", type=int, default=5)
    f.add_argument("--min-a4c", type=int, default=2, help="only exams with at least this many A4C recordings")
    f.add_argument("--max-gb", type=float, default=0.8, help="skip exams larger than this")
    f.add_argument("--keep-tar", action="store_true")
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--revision", default=None, help="dataset commit (or branch) to download; default: the latest")
    i = sub.add_parser("inspect", help="print one A4C recording's arrays, geometry and annotations")
    i.add_argument("--data", required=True)
    i.add_argument("--recording")
    c = sub.add_parser("convert", help="EchoNet-style videos, FileList.csv, EF where possible, comparison sheet")
    c.add_argument("--data", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--echonet", help="EchoNet-Dynamic folder, for the comparison sheet")
    c.add_argument("--height", type=int, default=448, help="Cartesian height before cropping and resizing")
    c.add_argument("--depth-fraction", type=float, default=0.8,
                   help="side of the EchoNet-style square crop, as a fraction of the sector depth")
    c.add_argument("--grey-map", action=argparse.BooleanOptionalAction, default=True,
                   help="apply the recording's display grey map to the raw B-mode codes (--no-grey-map: raw)")
    c.add_argument("--min-fps", type=float, default=25.0, help="skip slower B-mode (colour/spectral Doppler recordings)")
    c.add_argument("--min-seconds", type=float, default=2.0, help="the pipeline's clips are 2 s long")
    c.add_argument("--seed", type=int, default=0)
    e = sub.add_parser("efs", help="EF, volumes and lengths of every LV strain analysis (ef_details.csv)")
    e.add_argument("--data", required=True)
    e.add_argument("--out", required=True, help="CSV file to write")
    args = p.parse_args()
    {"fetch": cmd_fetch, "inspect": cmd_inspect, "convert": cmd_convert, "efs": cmd_efs}[args.cmd](args)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
