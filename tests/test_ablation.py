"""Ablation planning (stage sharing, dependencies, job scripts) and result tables."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import copy
import json

import numpy as np
import pandas as pd
import pytest
import yaml

from echodiff.ablation import (_walltime, BudgetExceeded, Site, all_variants, build_plan, calibrate, collect, compare_scales,
                               estimate, load_spec, report, select_variants, submit, suggested_hours, summarize, t95,
                               to_sets, usage, write_plan)
from echodiff.utils import load_config

ROOT = Path(__file__).resolve().parents[1]
SPEC = load_spec(ROOT / "ablation" / "studies.yaml")
CONFIG = (ROOT / "configs" / "default.yaml").as_posix()


def _site(tmp_path):
    return Site(output_root=(tmp_path / "out").as_posix(), repo=ROOT.as_posix(), data_root="/data/echonet",
                slurm={"account": "test-delta-gpu", "partition": "gpuA40x4"})


def _has_setting(cfg, dotted):
    *parents, last = dotted.split(".")
    d = cfg
    for p in parents:
        if not isinstance(d, dict) or p not in d:
            return False
        d = d[p]
    return isinstance(d, dict) and last in d


def test_every_override_targets_an_existing_setting():
    cfg = load_config(CONFIG, use_local=False)
    for v in all_variants(SPEC).values():
        for key in v.overrides:
            assert _has_setting(cfg, key), f"{v.name}: {key} is not in configs/default.yaml"
    for name, scale in SPEC["scales"].items():
        for key in (scale.get("overrides") or {}):
            assert _has_setting(cfg, key), f"scale {name}: {key}"


def test_to_sets_round_trips_through_load_config(tmp_path):
    overrides = {"a.f": 0.25, "a.n": None, "a.b": True, "a.l": [1, 2], "a.s": "rope", "a.e": 1e-5}
    sets = to_sets(overrides)
    assert sets == ["a.f=0.25", "a.n=null", "a.b=true", "a.l=[1, 2]", "a.s=rope", "a.e=1e-05"]
    (tmp_path / "c.yaml").write_text("a: {}\n")
    assert load_config(tmp_path / "c.yaml", sets, use_local=False)["a"] == {
        "f": 0.25, "n": None, "b": True, "l": [1, 2], "s": "rope", "e": 1e-5}


def test_select_variants():
    names = [v.name for v in select_variants(SPEC, ["blocks"], ["loss_fan"])]
    assert names[0] == "baseline" and "blk_rope" in names and "loss_fan" in names and "loss_no_gdl" not in names
    assert [v.name for v in select_variants(SPEC, names=["baseline"])] == ["baseline"]
    with pytest.raises(KeyError):
        select_variants(SPEC, names=["no_such_variant"])


def test_plan_shares_upstream_stages(tmp_path):
    plan = build_plan(SPEC, "small", select_variants(SPEC, ["blocks"], ["loss_fan", "img_attn_all"]), _site(tmp_path),
                      CONFIG)
    base, rope = plan.runs["baseline"]["runs"]["0"], plan.runs["blk_rope"]["runs"]["0"]
    fan, img = plan.runs["loss_fan"]["runs"]["0"], plan.runs["img_attn_all"]["runs"]["0"]
    assert rope["vae"] == base["vae"] and rope["image"] == base["image"] and rope["video"] != base["video"]
    assert img["vae"] == base["vae"] and img["image"] != base["image"]
    assert fan["vae"] != base["vae"]
    assert sum(j.stage == "vae" for j in plan.jobs.values()) == 2
    assert sum(j.stage == "real" for j in plan.jobs.values()) == 1
    order = list(plan.jobs)
    for job in plan.jobs.values():                       # parents exist and come first
        assert all(d in plan.jobs and order.index(d) < order.index(job.id) for d in job.deps)


def test_combine_and_default_valued_overrides(tmp_path):
    spec = copy.deepcopy(SPEC)
    spec["studies"]["t"] = {"variants": {"same_as_default": {"overrides": {"vae.loss.l1": 1.0}},
                                         "both": {"combine": ["loss_fan", "blk_rope"]}}}
    allv = all_variants(spec)
    assert allv["both"].overrides == {**allv["loss_fan"].overrides, **allv["blk_rope"].overrides}
    plan = build_plan(spec, "small", select_variants(spec, ["t"]), _site(tmp_path), CONFIG)
    assert plan.runs["same_as_default"]["runs"]["0"] == plan.runs["baseline"]["runs"]["0"]


def test_job_scripts_and_submission_order(tmp_path):
    site = _site(tmp_path)
    plan = build_plan(SPEC, "small", select_variants(SPEC, names=["blk_rope"]), site, CONFIG)
    calls = []

    class Result:
        def __init__(self, out):
            self.stdout, self.returncode = out, 0

    def fake_sbatch(cmd, **_):
        calls.append(cmd)
        return Result(f"{1000 + len(calls)};delta\n")

    rows = submit(plan, site, runner=fake_sbatch)
    assert len(calls) == len(plan.jobs) and all(r[2] == "submitted" for r in rows)
    ids = {job.id: r[3] for job, r in zip(plan.jobs.values(), rows)}
    for job, cmd in zip(plan.jobs.values(), calls):
        dep = next((c for c in cmd if c.startswith("--dependency=afterok:")), "")
        assert sorted(dep.split(":")[1:]) == sorted(ids[d] for d in job.deps)
    video = next(j for j in plan.jobs.values() if j.stage == "video" and "blk_rope" in j.variants)
    script = (plan.root / "jobs" / f"video-{video.key}.sbatch").read_text()
    video_h = SPEC["scales"]["small"]["hours"]["video"]                 # time limits live in studies.yaml
    assert "#SBATCH --account=test-delta-gpu" in script
    assert f"#SBATCH --time={_walltime(video_h)}" in script
    assert "video_unet.blocks.temporal_pos=rope" in script and "--resume" in script and 'touch "$OUT/DONE"' in script
    state = json.loads((plan.root / "jobs.json").read_text())
    assert state["current"][video.id] == ids[video.id] and len(state["submitted"]) == len(plan.jobs)
    assert 'T0=$(date +%s); "$PY" scripts/train_video_unet.py' in script and '"$OUT/timing.log"' in script
    assert "blk_rope" in json.loads((plan.root / "plan.json").read_text())["variants"]


def _write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj) if not isinstance(obj, str) else obj)


def test_collect_summary_and_report(tmp_path):
    def metrics(mae, low):
        return {"best_val_mae": mae, "test": {"mae": mae, "rmse": mae + 1, "r2": 0.6, "by_ef": {"EF<40": {"mae": low}}}}

    real = tmp_path / "real"
    plan = {"scale": "small", "generator_seeds": [0], "regressor_seeds": [0, 1], "real": real.as_posix(),
            "variants": {}}
    for r, mae in zip((0, 1), (5.0, 5.4)):
        _write(real / f"run_seed{r}" / "metrics.json", metrics(mae, 9.0))
    for name, maes, lows, fid in (("baseline", (4.8, 5.2), (8.0, 8.4), 6.0), ("v1", (4.6, 5.1), (7.0, 7.6), 5.0)):
        d = {s: (tmp_path / name / s).as_posix() for s in ("vae", "image", "video", "sample", "downstream")}
        plan["variants"][name] = {"study": "blocks" if name == "v1" else "baseline", "description": name,
                                  "runs": {"0": d}}
        for r, mae, low in zip((0, 1), maes, lows):
            _write(Path(d["downstream"]) / f"run_seed{r}" / "metrics.json", metrics(mae, low))
        _write(Path(d["downstream"]) / "evaluation.json",
               {"ef_fidelity": {"mae": fid, "r2": 0.5}, "cycles": {"median": 3.4, "frac_ge_3": 0.8,
                                                                   "frac_not_periodic": 0.1}})
        _write(Path(d["vae"]) / "log.jsonl", '{"step": 5, "loss": 1}\n{"step": 10, "val_l1": 0.05, "val_ssim": 0.8, '
                                              '"val_dice": 0.9}\n')
    _write(tmp_path / "plan.json", plan)
    runs = collect(tmp_path / "plan.json")
    assert len(runs) == 6
    s = summarize(runs).set_index("variant")
    assert s.loc["v1", "d_base_mae"] == pytest.approx(-0.15)
    assert s.loc["v1", "d_base_wins"] == 2 and s.loc["v1", "d_base_eflt40"] == pytest.approx(-0.9)
    assert s.loc["baseline", "d_real_mae"] == pytest.approx(-0.2)
    assert s.loc["v1", "fid_mae"] == 5.0 and s.loc["v1", "vae_ssim"] == 0.8 and s.loc["v1", "frac_ge_cycles"] == 0.8
    md = report(s.reset_index(), plan)
    assert "## Ranking by Δ test MAE vs baseline" in md and "## Study: blocks" in md and "`v1`" in md
    assert md.index("`v1`") < md.index("`baseline`")      # ranked first: lower MAE than baseline


def test_stage_folders_of_finished_runs_do_not_change(tmp_path):
    """The small wave on DeltaAI ran in these folders. If a hash changes, `submit` would train it all again."""
    for options in ({}, {"synthetic_only": True}, {"generator_seeds": [0, 1, 2]}):
        plan = build_plan(SPEC, "small", select_variants(SPEC, names=["blk_rope", "loss_fan"]), _site(tmp_path), CONFIG,
                          **options)
        keys = {name: {s: Path(d).name for s, d in v["runs"]["0"].items() if s != "syn_only"}
                for name, v in plan.runs.items()}
        assert Path(plan.meta["real"]).name == "ed297eaecc"
        assert keys["baseline"] == {"vae": "86041b1928", "image": "9312f59f13", "video": "13e490d964",
                                    "sample": "34fbcba28b", "downstream": "f510aacc2d"}
        assert keys["blk_rope"] == {"vae": "86041b1928", "image": "9312f59f13", "video": "369ab0b3fb",
                                    "sample": "b9da7a2e93", "downstream": "029cf9d306"}
        assert keys["loss_fan"]["vae"] == "de2f6b0ca2" and keys["loss_fan"]["downstream"] == "addd000b1c"


def test_synthetic_only_stages(tmp_path):
    site = _site(tmp_path)
    site.hours_factor = 0.5
    variants = select_variants(SPEC, names=["blk_rope"])
    plain = build_plan(SPEC, "small", variants, site, CONFIG)
    assert not any(j.stage in ("syn_only", "real_subset") for j in plain.jobs.values())
    assert plain.meta["real_subset"] is None
    plan = build_plan(SPEC, "small", variants, site, CONFIG, synthetic_only=True)
    assert set(plan.jobs) - set(plain.jobs) == {j.id for j in plan.jobs.values() if j.stage in ("syn_only", "real_subset")}
    assert sum(j.stage == "syn_only" for j in plan.jobs.values()) == 2
    assert sum(j.stage == "real_subset" for j in plan.jobs.values()) == 1
    rope = plan.runs["blk_rope"]["runs"]["0"]
    job = plan.jobs[rope["syn_only"]]
    assert job.deps == [rope["sample"]]                  # needs only the videos, not the other downstream results
    assert job.hours == plan.jobs[rope["downstream"]].hours       # no `syn_only` entry in the scale: same limit
    submit(plan, site, dry_run=True)
    script = (plan.root / "jobs" / f"syn_only-{job.key}.sbatch").read_text()
    assert "--no-real" in script and f"--synthetic {rope['sample']}" in script
    assert script.count('"$PY" scripts/train_ef_regressor.py') == 3 and f"regressor.out={rope['syn_only']}" in script
    subset = next(j for j in plan.jobs.values() if j.stage == "real_subset")
    text = (plan.root / "jobs" / f"real_subset-{subset.key}.sbatch").read_text()
    assert "--real-subset 1000" in text and "--no-real" not in text and subset.deps == []
    rates = {"reg_fixed": 10.0, "reg_step": 0.1}
    costs = {r[0]: r[4] for r in estimate(plan, rates)}
    assert costs["syn_only"] == pytest.approx(3 * (10 + 0.1 * 4500) / 3600) and costs["real_subset"] == costs["syn_only"]


def test_generator_seeds_add_to_finished_runs(tmp_path):
    site = _site(tmp_path)
    first = build_plan(SPEC, "small", select_variants(SPEC, names=["blk_rope"]), site, CONFIG)
    assert first.meta["generator_seeds"] == [0]
    write_plan(first)
    more = build_plan(SPEC, "small", select_variants(SPEC, names=["baseline"]), site, CONFIG, generator_seeds=[0, 1],
                      synthetic_only=True)
    base0, base1 = more.runs["baseline"]["runs"]["0"], more.runs["baseline"]["runs"]["1"]
    assert base0["vae"] == first.runs["baseline"]["runs"]["0"]["vae"] and base1["vae"] != base0["vae"]
    assert sum(j.stage == "real" for j in more.jobs.values()) == 1     # the real-only reference does not depend on it
    write_plan(more)
    saved = json.loads((more.root / "plan.json").read_text())
    assert saved["generator_seeds"] == [0, 1] and saved["real_subset"] == more.meta["real_subset"]
    assert set(saved["variants"]) == {"baseline", "blk_rope"} and set(saved["variants"]["baseline"]["runs"]) == {"0", "1"}
    write_plan(first)                                    # a later submission without the options loses nothing
    saved = json.loads((more.root / "plan.json").read_text())
    assert set(saved["variants"]["baseline"]["runs"]) == {"0", "1"} and saved["real_subset"] == more.meta["real_subset"]
    assert "syn_only" in saved["variants"]["baseline"]["runs"]["0"] and saved["generator_seeds"] == [0, 1]


def _runs(rows):
    """rows: (variant, gseed, rseed, test_mae); generator-level metrics follow from the generator seed."""
    return pd.DataFrame([{"variant": v, "study": "baseline" if v in ("baseline", "real_only") else "t",
                          "gseed": g, "rseed": r, "test_mae": m, "test_mae_eflt40": m + 3, "test_rmse": m, "test_r2": 0.5,
                          "fid_mae": None if g is None else 5.0 + (v == "v1") + 0.1 * g,
                          "frac_ge_cycles": None if g is None else 0.2, "frac_not_periodic": None, "vae_l1": None,
                          "vae_ssim": None, "vae_dice": None, "fid_r2": None, "auc": None}
                         for v, g, r, m in rows]).astype({"gseed": float})


def test_summary_treats_generator_seeds_as_the_independent_unit():
    rows = [("real_only", None, r, 5.0) for r in (0, 1)]
    for g, offset in ((0, -0.1), (1, -0.3), (2, -0.2)):
        for r, noise in ((0, 0.0), (1, 0.02)):
            rows += [("baseline", g, r, 5.0), ("v1", g, r, 5.0 + offset + noise)]
    s = summarize(_runs(rows)).set_index("variant")
    v = s.loc["v1"]
    assert v.n == 6 and v.n_generators == 3
    assert v.d_base_n == 3 and v.d_base_wins == 3                 # 3 generators, not 6 seed pairs
    assert v.d_base_mae == pytest.approx(-0.19)
    assert v.d_base_ci == pytest.approx(t95(2) * 0.1 / 3 ** 0.5)  # SD of (-0.09, -0.29, -0.19) over sqrt(3)
    assert v.d_real_mae == pytest.approx(-0.19) and v.d_real_ci == pytest.approx(v.d_base_ci)
    assert v.test_mae_sd == pytest.approx(0.1)
    assert v.d_fid_base == pytest.approx(1.0) and v.d_fid_base_ci == pytest.approx(0.0)
    assert v.fid_mae_sd == pytest.approx(0.1) and s.loc["real_only", "n_generators"] == 0
    assert np.isnan(s.loc["baseline", "syn_mae"]) and s.loc["baseline", "syn_n"] == 0


def test_summary_with_one_generator_seed_uses_regressor_seeds():
    rows = [("real_only", None, r, 5.0) for r in (0, 1, 2)]
    for r, d in ((0, -0.1), (1, -0.3), (2, -0.2)):
        rows += [("baseline", 0, r, 5.0), ("v1", 0, r, 5.0 + d)]
    v = summarize(_runs(rows)).set_index("variant").loc["v1"]
    assert v.d_base_n == 3 and v.d_base_mae == pytest.approx(-0.2) and v.test_mae_sd == pytest.approx(0.1)
    assert v.d_base_ci == pytest.approx(t95(2) * 0.1 / 3 ** 0.5)
    assert v.d_fid_base == pytest.approx(1.0) and np.isnan(v.d_fid_base_ci) and np.isnan(v.fid_mae_sd)


def test_collect_and_report_synthetic_only_and_ef_bins(tmp_path):
    def metrics(mae, low, bias=2.0):
        return {"best_val_mae": mae, "test": {"mae": mae, "rmse": mae + 1, "r2": 0.6, "by_ef": {
            "EF<40": {"n": 9, "mae": low, "bias": bias}, "40-55": {"n": 9, "mae": 4.0, "bias": 1.0},
            "55-70": {"n": 9, "mae": 3.0, "bias": 0.0}, "EF>=70": {"n": 0, "mae": None, "bias": None}}}}

    real, subset = tmp_path / "real", tmp_path / "subset"
    plan = {"scale": "small", "generator_seeds": [0], "regressor_seeds": [0, 1], "real": real.as_posix(),
            "real_subset": subset.as_posix(), "sample": {"n": 1000}, "variants": {}}
    for r in (0, 1):
        _write(real / f"run_seed{r}" / "metrics.json", metrics(4.0 + r, 7.0))
        _write(subset / f"run_seed{r}" / "metrics.json", metrics(5.0 + r, 8.0, bias=6.0))
    for name, syn in (("baseline", (7.0, 7.4)), ("v1", (6.0, 6.2))):
        d = {s: (tmp_path / name / s).as_posix() for s in ("vae", "image", "video", "sample", "downstream", "syn_only")}
        plan["variants"][name] = {"study": "baseline" if name == "baseline" else "blocks", "description": name,
                                  "runs": {"0": d}}
        for r in (0, 1):
            _write(Path(d["downstream"]) / f"run_seed{r}" / "metrics.json", metrics(4.5, 7.5))
            _write(Path(d["syn_only"]) / f"run_seed{r}" / "metrics.json", metrics(syn[r], syn[r] + 2, bias=9.0))
        _write(Path(d["downstream"]) / "evaluation.json",
               {"ef_fidelity": {"mae": 5.0, "r2": 0.8, "by_ef": metrics(0, 11.0, bias=-4.0)["test"]["by_ef"]},
                "cycles": {"frac_ge_3": 0.3, "frac_not_periodic": 0.6}})
    _write(tmp_path / "plan.json", plan)
    runs = collect(tmp_path / "plan.json")
    assert len(runs) == 8 and runs[runs.variant == "real_subset"].test_mae.isna().all()
    s = summarize(runs).set_index("variant")
    v1 = s.loc["v1"]
    assert v1.syn_mae == pytest.approx(6.1) and v1.d_syn_base == pytest.approx(-1.1) and v1.d_syn_base_wins == 2
    assert v1.d_syn_subset == pytest.approx(0.6) and v1.syn_bias_eflt40 == 9.0 and v1.syn_n == 2
    assert v1.fid_mae_eflt40 == 11.0 and v1.fid_bias_eflt40 == -4.0 and v1.test_bias_ef40_55 == 1.0
    assert np.isnan(v1.fid_mae_efge70) and s.loc["real_subset", "syn_mae"] == pytest.approx(5.5)
    assert "d_base_mae" in s and np.isnan(s.loc["real_subset", "d_base_mae"])
    md = report(s.reset_index(), plan)
    assert "## Synthetic-only training" in md and "the same regressor on 1000 real TRAIN videos" in md
    section = md[md.index("## Synthetic-only training"):md.index("## EF fidelity and bias by EF bin")]
    assert section.index("`v1`") < section.index("`baseline`") and "`real_subset`" not in md
    assert "real videos (real_only)" in md and "11.00 / -4.00" in md
    assert "one generator seed" in md and "## Generator quality over generator seeds" not in md


def test_report_with_several_generator_seeds():
    rows = [("real_only", None, r, 5.0) for r in (0, 1)]
    for g in (0, 1):
        for r in (0, 1):
            rows += [("baseline", g, r, 5.0), ("v1", g, r, 4.9 + 0.01 * g)]
    s = summarize(_runs(rows))
    plan = {"scale": "small", "generator_seeds": [0, 1], "regressor_seeds": [0, 1], "variants": {"v1": {"description": "x"}}}
    md = report(s, plan)
    assert "Each generator seed counts once" in md and "## Generator quality over generator seeds" in md
    assert "2/2" in md


def test_compare_scales_agreement():
    small = pd.DataFrame({"variant": ["baseline", "a", "b", "c"], "d_base_mae": [0.0, -0.3, 0.1, -0.1],
                          "fid_mae": [5.0, 4.0, 6.0, 5.5]})
    large = pd.DataFrame({"variant": ["baseline", "a", "b", "c", "real_only"], "d_base_mae": [0.0, -0.5, 0.2, -0.2, 0.0],
                          "fid_mae": [4.0, 3.0, 5.0, 4.5, None]})
    md = compare_scales(small, large, ["d_base_mae", "fid_mae"])
    assert md.count("Spearman ρ = 1.00") == 2 and "Same side of baseline: 3/3" in md and "real_only" not in md


def test_t95():
    assert t95(2) == 4.303 and t95(11) == 2.228 and t95(5000) == 1.96


def test_hours_factor_and_budget_guard(tmp_path):
    site = _site(tmp_path)
    site.hours_factor = 0.5
    plan = build_plan(SPEC, "small", select_variants(SPEC, names=["blk_rope"]), site, CONFIG)
    video = next(j for j in plan.jobs.values() if j.stage == "video")
    assert video.hours == SPEC["scales"]["small"]["hours"]["video"] * 0.5 and video.units == {"steps": 20000}
    total = sum(j.hours for j in plan.jobs.values())
    with pytest.raises(BudgetExceeded):
        submit(plan, site, dry_run=True, max_gpu_hours=total - 1)
    assert submit(plan, site, dry_run=True, max_gpu_hours=total)


def _fake_stage(root, stage, key, timing, logs=(), files=None):
    d = root / "stages" / stage / key
    d.mkdir(parents=True)
    (d / "DONE").write_text("")
    (d / "timing.log").write_text("".join(f"{k} {v}\n" for k, v in timing))
    for rel, step, minutes in logs:
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        (d / rel).write_text(json.dumps({"step": step, "elapsed_min": minutes}) + "\n")
    for rel, text in (files or {}).items():
        (d / rel).write_text(text)
    return d


def test_calibrate_estimate_and_suggested_hours(tmp_path):
    pilot = tmp_path / "pilot"
    _fake_stage(pilot, "vae", "a", [("train_vae", 160)], [("log.jsonl", 1000, 2.0)])          # 0.12 s/step, 40 s fixed
    _fake_stage(pilot, "video", "b", [("train_video_unet", 660)], [("log.jsonl", 300, 10.0)])  # 2 s/step, 60 s fixed
    _fake_stage(pilot, "sample", "c", [("sample", 128)], files={"FileList.csv": "FileName\n" + "x\n" * 64})
    _fake_stage(pilot, "real", "d", [("train_ef_regressor", 100)], [("run_seed0/log.jsonl", 300, 1.5)])
    _fake_stage(pilot, "downstream", "e", [("train_ef_regressor", 100), ("evaluate_synthetic", 32)],
                [("run_seed0/log.jsonl", 300, 1.5)], files={"evaluation.csv": "a\n" + "1\n" * 64})
    split = tmp_path / "split"                            # sample/evaluate stages that log their own work time
    _fake_stage(split, "sample", "f", [("sample", 128)], [("log.jsonl", 64, 1.6)])          # 1.5 s/video, 32 s fixed
    _fake_stage(split, "downstream", "g", [("evaluate_synthetic", 40)],
                files={"evaluation.json": json.dumps({"timing": {"videos": 64, "seconds": 16}})})
    split_rates = calibrate(split)
    assert split_rates["sample_video"] == pytest.approx(1.5) and split_rates["sample_fixed"] == pytest.approx(32)
    assert split_rates["eval_video"] == pytest.approx(0.25) and split_rates["eval_fixed"] == pytest.approx(24)
    rates = calibrate(pilot)
    assert rates["vae_step"] == pytest.approx(0.12) and rates["vae_fixed"] == pytest.approx(40)
    assert rates["video_step"] == pytest.approx(2.0) and rates["sample_video"] == pytest.approx(2.0)
    assert rates["reg_step"] == pytest.approx(0.3) and rates["reg_fixed"] == pytest.approx(10)
    assert rates["eval_video"] == pytest.approx(0.5)
    plan = build_plan(SPEC, "small", select_variants(SPEC, names=["baseline"]), _site(tmp_path), CONFIG)
    rows = {r[0]: r for r in estimate(plan, rates)}
    assert rows["video"][4] == pytest.approx((60 + 2.0 * 20000) / 3600)
    assert rows["sample"][4] == pytest.approx(2.0 * 1000 / 3600)
    assert rows["real"][4] == pytest.approx(3 * (10 + 0.3 * 4500) / 3600)
    assert rows["image"][4] is None                       # no image stage in this pilot
    hours = suggested_hours(list(rows.values()))
    assert hours["video"] >= 1.4 * rows["video"][4] and "image" not in hours


def test_usage_sums_sacct(tmp_path):
    root = tmp_path / "small"
    root.mkdir()
    (root / "jobs.json").write_text(json.dumps({"current": {}, "submitted": ["11", "12", "13"]}))

    class R:
        stdout = ("11|3600|billing=1,cpu=32,gres/gpu=1,mem=96G,node=1|COMPLETED\n"
                  "12|1800|billing=1,cpu=32,gres/gpu:h100=1,mem=96G,node=1|TIMEOUT\n"
                  "13|0||PENDING\n")

    hours, n, _ = usage([root], runner=lambda *a, **k: R())
    assert hours == pytest.approx(1.5) and n == 3


def test_site_rejects_template_placeholders(tmp_path):
    for name in ("delta", "deltaai"):
        with pytest.raises(ValueError, match="placeholders"):
            Site.load(ROOT / name / "site.example.yaml")
    filled = (ROOT / "deltaai" / "site.example.yaml").read_text().replace("<code>", "bbxy").replace("<user>", "me")
    (tmp_path / "site.yaml").write_text(filled)
    site = Site.load(tmp_path / "site.yaml")
    assert site.slurm["account"] == "bbxy-dtai-gh" and site.hours_factor == 0.5
