"""Targeted augmentation: the regressor's thinning/filtering options and scripts/augment_check.py."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from echodiff.ablation import Site, build_plan, load_spec, render_script, select_variants, write_plan
from echodiff.utils import write_json
from tests.make_fake_echonet import make

CONFIG = (ROOT / "configs" / "default.yaml").as_posix()


def _regressor(tmp_path, data, *extra):
    cmd = [sys.executable, str(ROOT / "scripts" / "train_ef_regressor.py"), "--config", str(ROOT / "configs" / "tiny.yaml"),
           *extra, "--set", f"data.root={data}", "data.cache_dir=null", "data.metadata=null", f"output_dir={tmp_path}",
           "regressor.batch_size=4"]
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    assert res.returncode == 0, res.stderr[-3000:]
    return res.stdout


def test_thinning_oversampling_and_synthetic_filter(tmp_path):
    real = make(tmp_path / "real", n_videos=16, n_frames=40, fps=25.0, seed=0)
    syn = make(tmp_path / "syn", n_videos=10, n_frames=40, fps=25.0, seed=5)
    fl = pd.read_csv(real / "FileList.csv")
    train = fl[fl.Split == "TRAIN"]
    cut = float(train.EF.median())                       # half the fake TRAIN videos fall below it
    n_low = int((train.EF < cut).sum())

    out = _regressor(tmp_path, real, "--run-name", "dep", "--real-thin-below", f"{cut}", "--real-thin-keep", "2")
    m = json.loads((tmp_path / "ef_regressor" / "dep_seed0" / "metrics.json").read_text())
    assert m["n_train_videos"]["real"] == len(train) - n_low + 2 and f"kept 2 of {n_low}" in out

    _regressor(tmp_path, real, "--run-name", "over", "--real-thin-below", f"{cut}", "--real-thin-keep", "2",
               "--oversample-real-below", f"{cut}", "--synthetic-fraction", "0.25")
    m = json.loads((tmp_path / "ef_regressor" / "over_seed0" / "metrics.json").read_text())
    assert m["batch_mix"] == {"real": 3, "real_low_ef": 1}

    syn_cut = float(pd.read_csv(syn / "FileList.csv").EF.median())
    out = _regressor(tmp_path, real, "--run-name", "aug", "--synthetic", str(syn), "--synthetic-ef-max", f"{syn_cut}",
                     "--synthetic-fraction", "0.25")
    m = json.loads((tmp_path / "ef_regressor" / "aug_seed0" / "metrics.json").read_text())
    n_syn_low = int((pd.read_csv(syn / "FileList.csv").EF < syn_cut).sum())
    assert m["n_train_videos"]["synthetic"] == n_syn_low and m["batch_mix"] == {"real": 3, "synthetic": 1}
    assert m["targeting"]["synthetic_ef_max"] == syn_cut


def _load_check():
    spec = importlib.util.spec_from_file_location("augment_check", ROOT / "scripts" / "augment_check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _args(**kw):
    base = dict(site=None, scale="small", variants="diff_no_min_snr,nosnr_guid_1.5", generator_seeds="0,1", hours_per_run=0.5,
                studies=(ROOT / "ablation" / "studies.yaml").as_posix(), config=CONFIG, dry_run=True)
    return type("A", (), {**base, **kw})()


def _plan(tmp_path):
    site = Site(output_root=(tmp_path / "out").as_posix(), repo=ROOT.as_posix(), data_root="/d")
    spec = load_spec(ROOT / "ablation" / "studies.yaml")
    plan = build_plan(spec, "small", select_variants(spec, names=["diff_no_min_snr", "nosnr_guid_1.5"]), site, CONFIG,
                      generator_seeds=[0, 1], synthetic_only=True)
    write_plan(plan)
    return site, plan


def test_augment_check_jobs(tmp_path):
    check = _load_check()
    site, plan = _plan(tmp_path)
    checks, _, _ = check.plan_checks(_args(), site)
    assert [c["key"] for c in checks][0] == "shared" and len(checks) == 1 + 2 * 2      # 2 variants x 2 generators
    shared = render_script(checks[0]["job"], site, "small")
    assert shared.count("scripts/train_ef_regressor.py") == 6 and shared.count("--oversample-real-below 40") == 3
    one = render_script(checks[1]["job"], site, "small")
    smp = plan.runs[checks[1]["variant"]]["runs"][checks[1]["gseed"]]["sample"]
    assert one.count(f"--synthetic {Path(smp).as_posix()}") == 6 and one.count("--real-thin-below 40") == 3
    assert one.count("--synthetic-ef-max 40 --synthetic-fraction 0.125") == 6 and "regressor.steps=4500" in one
    assert "#SBATCH --time=3:00:00" in one
    # the guidance variant's synthetic sets differ from diff_no_min_snr's (only sampling changed)
    assert {c["key"] for c in checks if c["variant"] == "nosnr_guid_1.5"}.isdisjoint(
        {c["key"] for c in checks if c["variant"] == "diff_no_min_snr"})


def test_augment_report(tmp_path):
    check = _load_check()
    site, plan = _plan(tmp_path)
    checks, plan_json, _ = check.plan_checks(_args(), site)

    def metrics(d, run, mae, low):
        for r in plan_json["regressor_seeds"]:
            write_json(Path(d) / f"{run}_seed{r}" / "metrics.json",
                       {"test": {"mae": mae + 0.01 * r, "by_ef": {"EF<40": {"mae": low + 0.01 * r, "bias": low - 1}}}})

    metrics(plan_json["real"], "run", 4.26, 7.3)
    metrics(checks[0]["dir"], "depleted", 4.40, 10.0)
    metrics(checks[0]["dir"], "depleted_oversample", 4.35, 9.0)
    for i, c in enumerate(checks[1:]):
        metrics(c["dir"], "lowef_aug", 4.20 + 0.01 * i, 7.0)
        metrics(c["dir"], "depleted_aug", 4.30, 8.0 + 0.1 * i)
    md = check.report_markdown(checks, plan_json)
    assert "| depleted − real (cost of losing 90% of low-EF videos) | +0.14 | +2.70 | +2.70 |" in md
    assert "| depleted_oversample − depleted (reweighting the remaining ones) | -0.05 | -1.00 | -1.00 |" in md
    row = next(l for l in md.splitlines() if l.startswith("| depleted_aug `diff_no_min_snr` − depleted_oversample"))
    assert row.split("|")[3].strip().startswith("-0.95 ± ")          # EF<40: 8.0/8.1 against 9.0, two generators
