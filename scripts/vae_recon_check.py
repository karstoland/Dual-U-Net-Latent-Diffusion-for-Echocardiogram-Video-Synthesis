"""VAE reconstruction check: how much EF information does the VAE alone lose?

For each chosen variant's VAE (from a finished ablation scale), one job:
  1. passes every real TRAIN video through the VAE (scripts/reconstruct_dataset.py);
  2. trains the scale's EF regressor, for each regressor seed, on the reconstructions only:
     on all of them ("full", compared with the real-only reference) and on the same videos as the
     real-subset reference ("subset", compared with it and with that variant's synthetic-only runs),
     as many as a synthetic set has: the plan's sample size, 1,000 at the small scale and 5,000 at
     the large one.
The report splits the gap between as many real and generated videos into the part the VAE loses
and the part the generator loses.

    python scripts/vae_recon_check.py submit --site deltaai/site.yaml --scale small --variants baseline,loss_fan
    python scripts/vae_recon_check.py status --site deltaai/site.yaml --scale small --variants baseline,loss_fan
    python scripts/vae_recon_check.py report --site deltaai/site.yaml --scale small --variants baseline,loss_fan

Variants sharing a VAE share one job. Jobs write DONE when finished; `submit` skips finished jobs
and resumes unfinished ones (finished reconstructions and regressor seeds are kept).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import subprocess

from echodiff.ablation import (Job, Site, _python, _q, _regressor_row, _slurm_state, _stats, load_spec, render_script,
                               to_sets)


def _csv(s):
    return [x.strip() for x in s.split(",") if x.strip()]


def plan_checks(args, site=None):
    """One check per distinct VAE: {"key", "dir", "vae", "variants", "job", "plan", "n_subset"}."""
    site = site or Site.load(args.site)
    spec = load_spec(args.studies)
    root = Path(site.output_root) / args.scale
    plan = json.loads((root / "plan.json").read_text())
    scale = spec["scales"][args.scale] or {}
    rseeds, n_subset = plan["regressor_seeds"], (plan.get("sample") or {}).get("n", 1000)
    checks = {}
    for name in _csv(args.variants) or ["baseline"]:
        if name not in plan["variants"]:
            raise SystemExit(f"{name} is not in {(root / 'plan.json').as_posix()}")
        vae_dir = Path(plan["variants"][name]["runs"]["0"]["vae"])
        if vae_dir.name in checks:
            checks[vae_dir.name]["variants"].append(name)
            continue
        d = root / "checks" / "vae_recon" / vae_dir.name
        recon = (d / "recon").as_posix()
        sets = (site.data_sets() + to_sets(scale.get("overrides")) + to_sets(spec.get("baseline_overrides"))
                + ["seed=0", f"output_dir={d.as_posix()}", f"regressor.out={d.as_posix()}"])
        cmds = [_python(args.config, "reconstruct_dataset.py", ["--vae", (vae_dir / "vae.pt").as_posix(), "--out", recon],
                        sets)]
        for run, extra in (("full", []), ("subset", ["--synthetic-subset", n_subset])):
            for r in rseeds:
                cmds += [f"if [ ! -f {_q((d / f'{run}_seed{r}' / 'metrics.json').as_posix())} ]; then",
                         "  " + _python(args.config, "train_ef_regressor.py",
                                        ["--run-name", run, "--seed", r, "--synthetic", recon, "--no-real", *extra], sets),
                         "fi"]
        job = Job("vae_recon", vae_dir.name, d, [], cmds, args.hours)
        checks[vae_dir.name] = {"key": vae_dir.name, "dir": d, "vae": vae_dir, "variants": [name], "job": job, "plan": plan,
                                "n_subset": n_subset}
    return checks, site


def cmd_submit(args, runner=subprocess.run):
    checks, site = plan_checks(args)
    for c in checks.values():
        d, job = c["dir"], c["job"]
        label = f"{c['key']} ({', '.join(c['variants'])})"
        if (d / "DONE").exists():
            print(f"done        {label}")
            continue
        if not (c["vae"] / "vae.pt").exists() and not args.dry_run:
            raise SystemExit(f"{(c['vae'] / 'vae.pt').as_posix()} not found: is that VAE stage finished?")
        id_file = d / "slurm_job_id"
        if id_file.exists() and _slurm_state(id_file.read_text().strip(), runner):
            print(f"queued      {label}: job {id_file.read_text().strip()}")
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
        print(f"submitted   {label}: job {job_id}")


def cmd_status(args, runner=subprocess.run):
    checks, _ = plan_checks(args)
    for c in checks.values():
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
        runs = len(list(d.glob("*_seed*/metrics.json")))
        print(f"{c['key']} ({', '.join(c['variants'])}): {state}; {runs} regressor runs finished"
              + (f"; log {logs[-1].as_posix()}" if logs else ""))


def _rows(directory, run, seeds):
    return {r: _regressor_row(Path(directory) / f"{run}_seed{r}" / "metrics.json") for r in seeds}


def _paired(a, b, metric):
    import numpy as np
    return np.array([a[r][metric] - b[r][metric] for r in a
                     if r in b and a[r].get(metric) is not None and b[r].get(metric) is not None], dtype=float)


def _mean(rows, metric):
    import numpy as np
    v = [x[metric] for x in rows.values() if x.get(metric) is not None]
    return float(np.mean(v)) if v else float("nan")


def _f(v, signed=False):
    import math
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "–"
    return f"{v:+.2f}" if signed else f"{v:.2f}"


def cmd_report(args):
    checks, site = plan_checks(args)
    lines = ["# VAE reconstruction check", "",
             "Regressors trained only on VAE-reconstructed real TRAIN videos, tested on real TEST videos. Δ is "
             "paired by regressor seed against the same regressor trained on the same real videos; ± is the 95% "
             "interval half-width. EF<40 bias is mean(prediction − EF) on real low-EF test videos.", ""]
    head = "| VAE (variants) | Trained on | MAE | Δ vs real, same videos | EF<40 MAE | EF<40 bias |"
    lines += [head, "|---|---|---|---|---|---|"]
    n = f"{next(iter(checks.values()))['n_subset']:,}"        # videos per synthetic set in this plan (one per scale)
    split = ["", f"## Where the gap between {n} real and {n} generated videos comes from", "",
             "| Variant | Real → reconstructed (VAE) | Reconstructed → generated (generator) | Total |",
             "|---|---|---|---|"]
    for c in checks.values():
        plan, d = c["plan"], c["dir"]
        seeds = plan["regressor_seeds"]
        real, full = _rows(plan["real"], "run", seeds), _rows(d, "full", seeds)
        who = f"`{c['key']}` ({', '.join(c['variants'])})"

        def row(label, rows, ref):
            m, ci, n = _stats(_paired(rows, ref, "test_mae")) if ref else (float("nan"), float("nan"), 0)
            delta = "–" if not ref else ("–" if n == 0 else f"{_f(m, True)} ± {_f(ci)}")
            return (f"| {who} | {label} | {_f(_mean(rows, 'test_mae'))} | {delta} | "
                    f"{_f(_mean(rows, 'test_mae_eflt40'))} | {_f(_mean(rows, 'test_bias_eflt40'), True)} |")

        lines += [row("real, all TRAIN (reference)", real, None), row("VAE reconstructions, all TRAIN", full, real)]
        if plan.get("real_subset"):
            sub_real, sub = _rows(plan["real_subset"], "run", seeds), _rows(d, "subset", seeds)
            lines += [row(f"real, {n} (reference)", sub_real, None), row(f"VAE reconstructions, same {n}", sub, sub_real)]
            for name in c["variants"]:
                syn_dir = plan["variants"][name]["runs"]["0"].get("syn_only")
                if not syn_dir:
                    continue
                syn = _rows(syn_dir, "run", seeds)
                vae_part, _, _ = _stats(_paired(sub, sub_real, "test_mae"))
                gen_part, _, _ = _stats(_paired(syn, sub, "test_mae"))
                total, _, _ = _stats(_paired(syn, sub_real, "test_mae"))
                split.append(f"| `{name}` | {_f(vae_part, True)} | {_f(gen_part, True)} | {_f(total, True)} |")
    md = "\n".join(lines + (split if len(split) > 5 else []))
    out = Path(site.output_root) / args.scale / "checks" / "vae_recon" / "report.md"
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
    p.add_argument("--scale", default="small", help="a finished scale whose VAEs and references are used")
    p.add_argument("--variants", default="baseline", help="comma-separated variants whose VAEs to check")
    p.add_argument("--hours", type=float, default=6.0,
                   help="Slurm time limit per job (one VAE: 6 regressor runs, twice the real stage)")
    p.add_argument("--studies", default="ablation/studies.yaml")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--dry-run", action="store_true", help="submit: write the job scripts, print the sbatch commands")
    args = p.parse_args()
    {"submit": cmd_submit, "status": cmd_status, "report": lambda a: cmd_report(a)}[args.command](args)


if __name__ == "__main__":
    main()
