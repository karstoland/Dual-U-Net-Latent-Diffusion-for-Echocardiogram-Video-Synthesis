"""Targeted augmentation: does synthetic data help where real data is scarce?

Mixing synthetic videos into every batch (30%, all EF values) has never changed the regressor's
accuracy. These two tests aim the synthetic videos at low EF instead, using the synthetic sets of a
finished ablation scale (no generator is retrained; every run is one regressor training):

  1. Low-EF augmentation: all real TRAIN videos, plus the synthetic videos generated for EF < 40 as
     2 of every 16 clips (`lowef_aug`, one per synthetic set). Compared with real data alone.
  2. Rare-EF replacement: keep only 90 of the ~900 real TRAIN videos with EF < 40, then
       - train on that alone                                    (`depleted`),
       - repeat the 90 remaining ones as 2 of every 16 clips     (`depleted_oversample`, the control:
         reweighting without new variety),
       - add synthetic EF < 40 videos as 2 of every 16 clips     (`depleted_aug`, one per synthetic set).
     2 of 16 clips (12.5%) restores about the natural share of EF < 40 (12.5% of real TRAIN videos).

Everything is tested on the real TEST videos, by EF range.

    python scripts/augment_check.py submit --site deltaai/site.yaml --variants diff_no_min_snr,nosnr_guid_1.5 --generator-seeds 0,1,2
    python scripts/augment_check.py status --site deltaai/site.yaml --variants diff_no_min_snr,nosnr_guid_1.5 --generator-seeds 0,1,2
    python scripts/augment_check.py report --site deltaai/site.yaml --variants diff_no_min_snr,nosnr_guid_1.5 --generator-seeds 0,1,2

One job runs the shared arms (`depleted`, `depleted_oversample`); one job per synthetic set runs
its two arms. Every arm runs for each of the scale's regressor seeds. Jobs write DONE when finished;
`submit` skips finished jobs and resumes unfinished ones (finished regressor runs are kept).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import subprocess

from echodiff.ablation import (Job, Site, _python, _q, _regressor_row, _slurm_state, _stats, load_spec, render_script,
                               to_sets)

EF_CUT, KEEP, FRAC = 40, 90, 0.125
THIN = ["--real-thin-below", EF_CUT, "--real-thin-keep", KEEP]
SHARED_ARMS = {"depleted": THIN,
               "depleted_oversample": THIN + ["--oversample-real-below", EF_CUT, "--synthetic-fraction", FRAC]}


def syn_arms(sample_dir):
    syn = ["--synthetic", sample_dir, "--synthetic-ef-max", EF_CUT, "--synthetic-fraction", FRAC]
    return {"lowef_aug": syn, "depleted_aug": THIN + syn}


def _csv(s):
    return [x.strip() for x in str(s).split(",") if x.strip()]


def plan_checks(args, site=None):
    """[{"key", "dir", "label", "job", "arms", "variant", "gseed"}] and the scale's plan."""
    site = site or Site.load(args.site)
    spec = load_spec(args.studies)
    root = Path(site.output_root) / args.scale
    plan = json.loads((root / "plan.json").read_text())
    scale = spec["scales"][args.scale] or {}
    rseeds = plan["regressor_seeds"]
    base = root / "checks" / "augment"
    checks = []

    def make(key, label, arms, variant=None, gseed=None):
        d = base / key
        sets = (site.data_sets() + to_sets(scale.get("overrides")) + to_sets(spec.get("baseline_overrides"))
                + ["seed=0", f"output_dir={d.as_posix()}", f"regressor.out={d.as_posix()}"])
        cmds = []
        for arm, extra in arms.items():
            for r in rseeds:
                cmds += [f"if [ ! -f {_q((d / f'{arm}_seed{r}' / 'metrics.json').as_posix())} ]; then",
                         "  " + _python(args.config, "train_ef_regressor.py", ["--run-name", arm, "--seed", r, *extra], sets),
                         "fi"]
        hours = args.hours_per_run * len(arms) * len(rseeds)
        checks.append({"key": key, "dir": d, "label": label, "arms": list(arms), "variant": variant, "gseed": gseed,
                       "job": Job("augment", key, d, [], cmds, hours)})

    make("shared", "shared arms (depleted, depleted_oversample)", SHARED_ARMS)
    for v in _csv(args.variants):
        if v not in plan["variants"]:
            raise SystemExit(f"{v} is not in {(root / 'plan.json').as_posix()}")
        for g in _csv(args.generator_seeds):
            dirs = plan["variants"][v]["runs"].get(g)
            if not dirs:
                raise SystemExit(f"{v} has no generator seed {g} in plan.json")
            smp = Path(dirs["sample"])
            make(f"{smp.name}", f"{v}, generator {g}", syn_arms(smp.as_posix()), v, g)
    return checks, plan, site


def cmd_submit(args, runner=subprocess.run):
    checks, plan, site = plan_checks(args)
    for c in checks:
        d, job = c["dir"], c["job"]
        if (d / "DONE").exists():
            print(f"done        {c['label']}")
            continue
        if c["variant"] and not (Path(plan["variants"][c["variant"]]["runs"][c["gseed"]]["sample"]) / "DONE").exists() \
                and not args.dry_run:
            raise SystemExit(f"{c['label']}: its synthetic videos are not finished")
        id_file = d / "slurm_job_id"
        if id_file.exists() and _slurm_state(id_file.read_text().strip(), runner):
            print(f"queued      {c['label']}: job {id_file.read_text().strip()}")
            continue
        d.mkdir(parents=True, exist_ok=True)
        script = d / "job.sbatch"
        script.write_text(render_script(job, site, args.scale), encoding="utf-8", newline="\n")
        cmd = ["sbatch", "--parsable", script.as_posix()]
        if args.dry_run:
            print(f"would run   {' '.join(cmd)}")
            continue
        job_id = runner(cmd, capture_output=True, text=True, check=True).stdout.strip().split(";")[0]
        id_file.write_text(job_id)
        print(f"submitted   {c['label']}: job {job_id}")


def cmd_status(args, runner=subprocess.run):
    checks, plan, _ = plan_checks(args)
    for c in checks:
        d = c["dir"]
        logs = sorted(d.glob("slurm-*.out"))
        if (d / "DONE").exists():
            state = "DONE"
        elif (d / "slurm_job_id").exists() and (q := _slurm_state((d / "slurm_job_id").read_text().strip(), runner)):
            state = q
        elif logs:
            state = "FAILED or timed out (see log); run submit again to resume"
        else:
            state = "not submitted"
        n = len(list(d.glob("*_seed*/metrics.json")))
        print(f"{c['label']}: {state}; {n}/{len(c['arms']) * len(plan['regressor_seeds'])} regressor runs finished"
              + (f"; log {logs[-1].as_posix()}" if logs else ""))


# --------------------------------------------------------------------------- report
METRICS = (("test_mae", "MAE"), ("test_mae_eflt40", "EF<40 MAE"), ("test_bias_eflt40", "EF<40 bias"))


def _rows(directory, run, seeds):
    return {r: _regressor_row(Path(directory) / f"{run}_seed{r}" / "metrics.json") for r in seeds}


def _mean(rows, m):
    import numpy as np
    v = [x[m] for x in rows.values() if x.get(m) is not None]
    return float(np.mean(v)) if v else float("nan")


def _diff(a, b, m):
    """Per-regressor-seed differences a - b, averaged: one value per comparison."""
    import numpy as np
    d = [a[r][m] - b[r][m] for r in a if r in b and a[r].get(m) is not None and b[r].get(m) is not None]
    return float(np.mean(d)) if d else float("nan")


def _f(v, signed=False):
    import math
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "–"
    return f"{v:+.2f}" if signed else f"{v:.2f}"


def report_markdown(checks, plan):
    import numpy as np
    seeds = plan["regressor_seeds"]
    shared = next(c for c in checks if c["key"] == "shared")
    ref = {"real (all TRAIN videos)": _rows(plan["real"], "run", seeds),
           "depleted": _rows(shared["dir"], "depleted", seeds),
           "depleted_oversample": _rows(shared["dir"], "depleted_oversample", seeds)}
    full, dep, over = ref["real (all TRAIN videos)"], ref["depleted"], ref["depleted_oversample"]
    by_variant = {}
    for c in checks:
        if c["variant"]:
            by_variant.setdefault(c["variant"], []).append(
                (c["gseed"], _rows(c["dir"], "lowef_aug", seeds), _rows(c["dir"], "depleted_aug", seeds)))

    lines = ["# Targeted augmentation", "",
             f"Regressors tested on the real TEST videos. Thinning keeps {KEEP} of the real TRAIN videos with EF < {EF_CUT}; "
             f"`lowef_aug` and `depleted_aug` add synthetic videos generated for EF < {EF_CUT}, and `depleted_oversample` "
             f"repeats the {KEEP} remaining real ones, each as {round(FAC_DISPLAY)} of every 16 clips. Values are means over "
             f"regressor seeds (and generators). Δ is paired by regressor seed, then averaged per generator; ± is the 95% "
             f"interval over generators (– with one). Bias is mean(prediction − EF): positive means low EF is overestimated.",
             "", "## Arms", "", "| Arm | " + " | ".join(name for _, name in METRICS) + " |",
             "|---|" + "---|" * len(METRICS)]
    for name, rows in ref.items():
        lines.append(f"| {name} | " + " | ".join(_f(_mean(rows, m), m.endswith("bias")) for m, _ in METRICS) + " |")
    for v, gens in by_variant.items():
        for arm, idx in (("lowef_aug", 1), ("depleted_aug", 2)):
            vals = [np.nanmean([_mean(g[idx], m) for g in gens]) for m, _ in METRICS]
            lines.append(f"| {arm}, `{v}` ({len(gens)} generators) | "
                         + " | ".join(_f(x, m.endswith("bias")) for x, (m, _) in zip(vals, METRICS)) + " |")

    def cmp_rows(title, pairs):
        out = ["", f"## {title}", "", "| Comparison | " + " | ".join(f"Δ {name}" for _, name in METRICS) + " |",
               "|---|" + "---|" * len(METRICS)]
        for label, values in pairs:
            cells = []
            for m, _ in METRICS:
                x = np.array([vv[m] for vv in values if np.isfinite(vv[m])], dtype=float)
                mean, ci, n = _stats(x)
                cells.append("–" if n == 0 else f"{_f(mean, True)} ± {_f(ci)}" if n > 1 else _f(mean, True))
            out.append(f"| {label} | " + " | ".join(cells) + " |")
        return out

    one = lambda a, b: [{m: _diff(a, b, m) for m, _ in METRICS}]   # noqa: E731
    pairs1 = [(f"lowef_aug `{v}` − real", [{m: _diff(g[1], full, m) for m, _ in METRICS} for g in gens])
              for v, gens in by_variant.items()]
    lines += cmp_rows("Test 1: does low-EF augmentation help with all real data?", pairs1)
    pairs2 = [("depleted − real (cost of losing 90% of low-EF videos)", one(dep, full)),
              ("depleted_oversample − depleted (reweighting the remaining ones)", one(over, dep))]
    for v, gens in by_variant.items():
        pairs2 += [(f"depleted_aug `{v}` − depleted", [{m: _diff(g[2], dep, m) for m, _ in METRICS} for g in gens]),
                   (f"depleted_aug `{v}` − depleted_oversample (beyond reweighting)",
                    [{m: _diff(g[2], over, m) for m, _ in METRICS} for g in gens]),
                   (f"depleted_aug `{v}` − real (how much of the loss is recovered)",
                    [{m: _diff(g[2], full, m) for m, _ in METRICS} for g in gens])]
    lines += cmp_rows("Test 2: can synthetic videos replace missing low-EF patients?", pairs2)
    return "\n".join(lines)


FAC_DISPLAY = FRAC * 16


def cmd_report(args):
    checks, plan, site = plan_checks(args)
    md = report_markdown(checks, plan)
    out = Path(site.output_root) / args.scale / "checks" / "augment" / "report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md + "\n", encoding="utf-8")
    print(md)
    print(f"\nWrote {out.as_posix()}")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["submit", "status", "report"])
    p.add_argument("--site", required=True)
    p.add_argument("--scale", default="small", help="a finished scale whose synthetic sets are used")
    p.add_argument("--variants", default="diff_no_min_snr,nosnr_guid_1.5", help="comma-separated variants")
    p.add_argument("--generator-seeds", default="0,1,2", help="comma-separated generator seeds")
    p.add_argument("--hours-per-run", type=float, default=0.5,
                   help="time limit per regressor run (a small-scale run takes about 10 minutes)")
    p.add_argument("--studies", default="ablation/studies.yaml")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--dry-run", action="store_true", help="submit: write the job scripts, print the sbatch commands")
    args = p.parse_args()
    {"submit": cmd_submit, "status": cmd_status, "report": cmd_report}[args.command](args)


if __name__ == "__main__":
    main()
