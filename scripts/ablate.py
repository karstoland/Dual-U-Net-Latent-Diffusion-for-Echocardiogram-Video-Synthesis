"""Run ablation studies on a Slurm cluster (NCSA Delta) or locally, and tabulate the results.

    # 1. what would run (no files written)
    python scripts/ablate.py plan    --site delta/site.yaml --scale small --study loss,blocks
    # 2. submit to Slurm (writes job scripts, submits with dependencies; safe to repeat)
    python scripts/ablate.py submit  --site delta/site.yaml --scale small --study loss,blocks
    python scripts/ablate.py status  --site delta/site.yaml --scale small --study loss,blocks
    # 3. tables (Markdown + CSV) once jobs have finished
    python scripts/ablate.py collect --site delta/site.yaml --scale small
    # budget: project GPU-hours from a finished pilot, and track what has been charged
    python scripts/ablate.py estimate --site delta/site.yaml --scale small --study loss,blocks --calibrate-from pilot
    python scripts/ablate.py usage    --site delta/site.yaml --budget 500
    # extra tests on a finished scale: synthetic-only regressors; more generator seeds for chosen variants
    python scripts/ablate.py submit   --site delta/site.yaml --scale small --synthetic-only
    python scripts/ablate.py submit   --site delta/site.yaml --scale small --variants a,b --generator-seeds 0,1,2
    # 4. after the large scale: do small-scale differences predict large-scale ones?
    python scripts/ablate.py compare --small <root>/small/results/summary.csv --large <root>/large/results/summary.csv

Select variants with --study (comma-separated study names) and/or --variants (names);
the baseline is always included. Scales and variants live in ablation/studies.yaml;
paths and Slurm settings in the --site file (see delta/site.example.yaml). Run from
the repository root. See guides/cluster.md for the full workflow.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json

from echodiff.ablation import (REFERENCES, BudgetExceeded, Site, build_plan, calibrate, collect, compare_scales,
                               estimate, load_spec, plan_rows, report, run_local, select_variants, status, submit,
                               suggested_hours, summarize, usage)


def _csv(s):
    return [x.strip() for x in s.split(",") if x.strip()] if s else []


def _print_table(header, rows):
    rows = [[str(c) for c in r] for r in rows]
    widths = [max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(header)]
    print("  ".join(h.ljust(w) for h, w in zip(header, widths)))
    print("  ".join("-" * w for w in widths))
    for r in rows:
        print("  ".join(c.ljust(w) for c, w in zip(r, widths)))


def _plan(args):
    spec = load_spec(args.studies)
    site = Site.load(args.site)
    variants = select_variants(spec, _csv(args.study), _csv(args.variants))
    seeds = [int(x) for x in _csv(args.generator_seeds)]
    return build_plan(spec, args.scale, variants, site, args.config, seeds or None, args.synthetic_only), site, variants


def cmd_plan(args):
    plan, site, variants = _plan(args)
    print(f"Scale '{plan.scale}': {len(variants)} variants ({', '.join(v.name for v in variants)}), "
          f"generator seeds {plan.meta['generator_seeds']}")
    print(f"Output root: {plan.root.as_posix()}\n")
    rows = plan_rows(plan)
    _print_table(["stage", "key", "variants", "deps", "hours", "status"], rows)
    todo = [r for r in rows if r[5] != "done"]
    hours = sum(r[4] for r in todo)
    by_stage = {s: sum(1 for r in todo if r[0] == s) for s in dict.fromkeys(r[0] for r in rows)}
    print(f"\n{len(todo)} jobs to run ({', '.join(f'{k} {v}' for k, v in by_stage.items())}).")
    print(f"Requested GPU time (upper bound): {hours:.0f} GPU-hours; "
          f"x charge factor {site.charge_factor} = {hours * site.charge_factor:.0f} charged GPU-hours.")
    shared = sum(1 for r in rows if r[2] > 1)
    print(f"{shared} stages are shared by several variants and run once.")


def cmd_submit(args):
    plan, site, _ = _plan(args)
    try:
        rows = submit(plan, site, dry_run=args.dry_run, max_gpu_hours=args.max_gpu_hours)
    except BudgetExceeded as e:
        raise SystemExit(f"Nothing submitted: {e}")
    _print_table(["stage", "key", "action", "slurm id"], rows)
    if not args.dry_run:
        print(f"\nJob scripts: {(plan.root / 'jobs').as_posix()}\nCheck progress: python scripts/ablate.py status "
              f"--site {args.site} --scale {args.scale}" + (f" --study {args.study}" if args.study else "")
              + (f" --variants {args.variants}" if args.variants else ""))


def cmd_estimate(args):
    plan, site, _ = _plan(args)
    source = Path(args.calibrate_from)
    if not source.is_dir():
        source = Path(site.output_root) / args.calibrate_from
    rates = calibrate(source)
    if not rates:
        raise SystemExit(f"No finished, timed stages under {source.as_posix()}: run the pilot first")
    rows = estimate(plan, rates)
    _print_table(["stage", "key", "variants", "time limit h", "projected h"],
                 [(s, k, n, f"{lim:.2f}", "?" if est is None else f"{est:.2f}") for s, k, n, lim, est in rows])
    known = [r for r in rows if r[4] is not None]
    proj = sum(r[4] for r in known)
    fallback = sum(r[3] for r in rows if r[4] is None)
    print(f"\nCalibrated from {source.as_posix()} ({len(rates)} rates).")
    print(f"Projected: {proj:.1f} GPU-hours for {len(known)} jobs"
          + (f", plus up to {fallback:.1f} (time limits) for {len(rows) - len(known)} jobs without a rate"
             if fallback else "")
          + f"; x charge factor {site.charge_factor} = {(proj + fallback) * site.charge_factor:.1f} charged.")
    print(f"Time limits requested: {sum(r[3] for r in rows):.1f} GPU-hours.")
    hours = suggested_hours(rows)
    if hours:
        print("\nSuggested time limits for this scale in ablation/studies.yaml (slowest projected job x 1.4),"
              " already divided by hours_factor:")
        print("    hours: {" + ", ".join(f"{s}: {h / site.hours_factor:g}" for s, h in hours.items()) + "}")


def cmd_usage(args):
    site = Site.load(args.site)
    scales = _csv(args.scales) or [p.name for p in sorted(Path(site.output_root).glob("*"))
                                   if (p / "jobs.json").exists()]
    hours, n, notes = usage([Path(site.output_root) / s for s in scales])
    for note in notes:
        print(note)
    charged = hours * site.charge_factor
    print(f"Scales: {', '.join(scales) or 'none'}. {n} jobs, {hours:.1f} GPU-hours elapsed, "
          f"{charged:.1f} charged (x{site.charge_factor}).")
    if args.budget:
        print(f"Budget {args.budget:g}: {args.budget - charged:.1f} left ({100 * charged / args.budget:.0f}% used). "
              "The `accounts` command shows the allocation's official balance.")


def cmd_run_local(args):
    plan, site, _ = _plan(args)
    run_local(plan, site)
    print(f"All stages finished. Tables: python scripts/ablate.py collect --site {args.site} --scale {args.scale}")


def cmd_status(args):
    plan, _, _ = _plan(args)
    rows = status(plan)
    _print_table(["stage", "key", "variants", "state", "latest log"], rows)
    done = sum(1 for r in rows if r[3] == "DONE")
    print(f"\n{done}/{len(rows)} stages done.")


def cmd_collect(args):
    site = Site.load(args.site)
    root = Path(site.output_root) / args.scale
    plan_path = root / "plan.json"
    if not plan_path.exists():
        raise SystemExit(f"{plan_path} not found: submit (or run-local) this scale first")
    plan = json.loads(plan_path.read_text())
    runs = collect(plan_path)
    summary = summarize(runs)
    out = Path(args.out) if args.out else root / "results"
    out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out / "runs.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    md = report(summary, plan)
    (out / "results.md").write_text(md, encoding="utf-8")
    variant_rows = runs[~runs.variant.isin(REFERENCES)]
    missing = int(variant_rows.test_mae.isna().sum())
    syn_planned = {n for n, v in plan["variants"].items() if any("syn_only" in d for d in v["runs"].values())}
    syn_missing = int(runs[runs.variant.isin(syn_planned | {"real_subset"})].syn_mae.isna().sum()) if syn_planned else 0
    print(md)
    print(f"\nWrote {(out / 'results.md').as_posix()}, summary.csv and runs.csv"
          + (f" ({missing} regressor runs have no results yet)" if missing else "")
          + (f" ({syn_missing} synthetic-only runs have no results yet)" if syn_missing else ""))


def cmd_compare(args):
    import pandas as pd

    small, large = pd.read_csv(args.small), pd.read_csv(args.large)
    md = compare_scales(small, large, _csv(args.metrics) or ("d_base_mae", "fid_mae", "d_base_eflt40"),
                        args.small_name, args.large_name)
    print(md)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(md, encoding="utf-8")
        print(f"\nWrote {args.out}")


def main():
    if hasattr(sys.stdout, "reconfigure"):              # tables use Δ, ±, ρ; Windows consoles default to cp1252
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def planned(name, fn, help_):
        s = sub.add_parser(name, help=help_)
        s.add_argument("--site", required=True, help="site YAML (paths, Slurm account/partition)")
        s.add_argument("--scale", required=True, help="scale from the studies file (e.g. pilot, small, large)")
        s.add_argument("--study", default="", help="comma-separated studies to include")
        s.add_argument("--variants", default="", help="comma-separated variant names to include")
        s.add_argument("--studies", default="ablation/studies.yaml")
        s.add_argument("--config", default="configs/default.yaml")
        s.add_argument("--generator-seeds", default="",
                       help="comma-separated generator seeds, instead of the scale's list (finished seeds are reused)")
        s.add_argument("--synthetic-only", action="store_true",
                       help="also train a regressor on each variant's synthetic videos alone, plus a reference on "
                            "as many real videos")
        s.set_defaults(fn=fn)
        return s

    planned("plan", cmd_plan, "list the jobs a selection needs (writes nothing)")
    s = planned("submit", cmd_submit, "write job scripts and submit unfinished stages to Slurm")
    s.add_argument("--dry-run", action="store_true", help="print the sbatch commands without submitting")
    s.add_argument("--max-gpu-hours", type=float, default=None,
                   help="submit nothing if the new jobs' time limits add up to more GPU-hours than this")
    e = planned("estimate", cmd_estimate, "project GPU-hours of a selection from a finished (pilot) scale")
    e.add_argument("--calibrate-from", default="pilot", help="scale name under output_root, or a folder")
    planned("run-local", cmd_run_local, "run unfinished stages one by one on this machine")
    planned("status", cmd_status, "show which stages are done, queued, running or failed")

    u = sub.add_parser("usage", help="GPU-hours charged so far by submitted jobs (sacct)")
    u.add_argument("--site", required=True)
    u.add_argument("--scales", default="", help="comma-separated scales (default: all submitted)")
    u.add_argument("--budget", type=float, default=None, help="allocation size, to show what is left")
    u.set_defaults(fn=cmd_usage)

    c = sub.add_parser("collect", help="tabulate finished results into Markdown and CSV")
    c.add_argument("--site", required=True)
    c.add_argument("--scale", required=True)
    c.add_argument("--out", default=None, help="output folder (default <output_root>/<scale>/results)")
    c.set_defaults(fn=cmd_collect)

    k = sub.add_parser("compare", help="compare variant rankings between two scales")
    k.add_argument("--small", required=True, help="summary.csv of the small scale")
    k.add_argument("--large", required=True, help="summary.csv of the large scale")
    k.add_argument("--metrics", default="", help="comma-separated summary columns (default d_base_mae,fid_mae,d_base_eflt40)")
    k.add_argument("--small-name", default="small")
    k.add_argument("--large-name", default="large")
    k.add_argument("--out", default=None, help="write the Markdown here too")
    k.set_defaults(fn=cmd_compare)

    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
