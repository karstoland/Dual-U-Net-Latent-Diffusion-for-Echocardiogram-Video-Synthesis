"""Ablation studies: planning, Slurm job scripts, local runs and result tables.

``scripts/ablate.py`` is the command-line front end; ``ablation/studies.yaml``
defines the scales and the variants. The pieces:

* **Variants** are named sets of config overrides (dotted keys, the same as
  ``--set``), grouped into studies. ``combine: [a, b]`` merges other variants'
  overrides. A ``baseline`` variant (no overrides) is always included, and a
  real-data-only regressor run serves as the reference for every variant.
* **Stages.** Each variant runs the pipeline vae → image → video → sample →
  downstream (regressor on real + synthetic, EF fidelity, optional
  real-vs-synthetic test). A stage's output folder is named by a hash of the
  config that affects it and of its upstream stages. Variants that only change
  the video U-Net therefore share the baseline's VAE and image U-Net, and a
  stage is never trained twice.
* **Synthetic-only test** (``synthetic_only=True``). Adds a ``syn_only`` stage per
  variant (regressor trained on that variant's synthetic videos alone, tested on
  real videos) and one shared ``real_subset`` reference (regressor trained on the
  same number of real videos). It needs no generator training and does not change
  any other stage's folder, so it can be added after a scale has finished.
* **Jobs.** Each stage is one Slurm job that waits for its parents
  (``afterok``), resumes from its last checkpoint when re-run, and writes
  ``DONE`` when finished, so ``submit`` can be repeated safely after a time-out
  or failure.
* **Results.** ``collect`` reads every run's metrics into a long table, then
  computes per-variant means and paired differences (same seeds) against the
  baseline and against real-only. With several generator seeds, the regressor
  runs of one generator are not independent, so they are averaged first and the
  intervals are taken over generators. ``compare_scales`` checks whether the small
  scale ranks variants the same way as the large scale.
* **Budget.** Every job times each command it runs (``timing.log``).
  ``calibrate`` turns a finished pilot's timings into per-step costs,
  ``estimate`` projects any selection's GPU-hours from them, and ``usage``
  sums what Slurm has charged so far (``sacct``).
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import shlex
import subprocess
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .config import load_config

STAGES = ("real", "real_subset", "vae", "image", "video", "sample", "downstream", "syn_only")
RESERVED = ("baseline", "real_only", "real_subset")
REFERENCES = ("real_only", "real_subset")       # rows of the result tables that are not generator variants
# Time limit used when a scale's `hours` does not name a stage: these run the same regressors as their fallback.
_HOURS_FALLBACK = {"real_subset": "real", "syn_only": "downstream"}

# Config keys that do not change a stage's result (paths and logging cadence).
_DROP = {
    "vae": {"out", "log_every", "save_every"},
    "image_unet": {"out", "vae_ckpt", "log_every", "save_every", "sample_every"},
    "video_unet": {"out", "vae_ckpt", "image_ckpt", "log_every", "save_every", "sample_every"},
    "regressor": {"out"},
}
SAMPLE_DEFAULTS = {"n": 1000, "batch_size": 8, "ef_dist": "uniform", "ef_min": 10.0, "ef_max": 80.0,
                   "seconds": None, "min_cycles": None}


# --------------------------------------------------------------------------- #
# Studies and variants
# --------------------------------------------------------------------------- #
@dataclass
class Variant:
    name: str
    study: str
    description: str = ""
    overrides: dict = field(default_factory=dict)


def load_spec(path) -> dict:
    with open(path, encoding="utf-8") as f:
        spec = yaml.safe_load(f)
    for key in ("scales", "studies"):
        if not spec.get(key):
            raise ValueError(f"{path}: missing '{key}'")
    return spec


def all_variants(spec: dict) -> dict[str, Variant]:
    """Every variant in every study, with ``combine`` resolved (later entries win)."""
    raw = {}
    for study, body in spec["studies"].items():
        for name, v in ((body or {}).get("variants") or {}).items():
            if name in raw or name in RESERVED:
                raise ValueError(f"variant name {name!r} is reserved or used twice")
            raw[name] = (study, v or {})
    resolved: dict[str, Variant] = {}

    def resolve(name, stack=()):
        if name in resolved:
            return resolved[name]
        if name not in raw:
            raise KeyError(f"unknown variant {name!r} in 'combine' of {stack[-1] if stack else '?'}")
        if name in stack:
            raise ValueError(f"'combine' cycle: {' -> '.join(stack + (name,))}")
        study, v = raw[name]
        overrides = {}
        for part in v.get("combine") or []:
            overrides.update(resolve(part, stack + (name,)).overrides)
        overrides.update(v.get("overrides") or {})
        resolved[name] = Variant(name, study, v.get("description", ""), overrides)
        return resolved[name]

    for name in raw:
        resolve(name)
    return resolved


def select_variants(spec: dict, studies=None, names=None) -> list[Variant]:
    """Baseline plus the variants of the chosen studies and/or names (all when neither is given)."""
    variants = all_variants(spec)
    everything = not studies and not names
    studies, names = list(studies or []), [n for n in (names or []) if n != "baseline"]
    unknown = [s for s in studies if s not in spec["studies"]] + [n for n in names if n not in variants]
    if unknown:
        raise KeyError(f"unknown studies/variants: {unknown}. Known studies: {list(spec['studies'])}")
    chosen = [Variant("baseline", "baseline", spec.get("baseline_description", "default configuration"))]
    for v in variants.values():
        if everything or v.study in studies or v.name in names:
            chosen.append(v)
    return chosen


def to_sets(overrides: dict | None) -> list[str]:
    """{"vae.loss.ssim": 0} -> ["vae.loss.ssim=0"], in the syntax ``--set`` parses (YAML values)."""
    out = []
    for key, v in (overrides or {}).items():
        if v is None:
            s = "null"
        elif isinstance(v, bool):
            s = "true" if v else "false"
        elif isinstance(v, (int, float, str)):
            s = str(v) if not isinstance(v, float) else repr(v)
        else:
            s = yaml.safe_dump(v, default_flow_style=True).strip()
        out.append(f"{key}={s}")
    return out


# --------------------------------------------------------------------------- #
# Site (cluster paths and Slurm settings)
# --------------------------------------------------------------------------- #
@dataclass
class Site:
    output_root: str
    repo: str
    data_root: str
    cache_dir: str | None = None
    metadata: str | None = None
    num_workers: int = 8
    python: str = "python"
    env_script: str | None = None
    bash: str = "bash"
    charge_factor: float = 1.0
    hours_factor: float = 1.0           # scales the time limits in studies.yaml (e.g. faster GPUs)
    slurm: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path) -> "Site":
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        unknown = set(raw) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"{path}: unknown keys {sorted(unknown)}")
        placeholders = [f"{k}: {v}" for k, v in {**raw, **(raw.get("slurm") or {})}.items()
                        if isinstance(v, str) and re.search(r"<[^<>]+>", v)]
        if placeholders:
            raise ValueError(f"{path}: replace the <...> placeholders first: " + "; ".join(placeholders))
        return cls(**raw)

    def data_sets(self) -> list[str]:
        return [f"data.root={self.data_root}", f"data.cache_dir={self.cache_dir or 'null'}",
                f"data.metadata={self.metadata or 'null'}", f"data.num_workers={self.num_workers}"]


# --------------------------------------------------------------------------- #
# Plan
# --------------------------------------------------------------------------- #
@dataclass
class Job:
    stage: str
    key: str
    dir: Path
    deps: list[str]
    commands: list[str]
    hours: float
    variants: set = field(default_factory=set)
    units: dict = field(default_factory=dict)       # amount of work, for cost estimates

    @property
    def id(self) -> str:
        return self.dir.as_posix()

    @property
    def done(self) -> bool:
        return (self.dir / "DONE").exists()


@dataclass
class Plan:
    scale: str
    root: Path
    config: str
    jobs: dict           # Job.id -> Job, parents before children
    runs: dict           # variant -> {"study", "description", "overrides", "runs": {gseed: {stage: dir}}}
    meta: dict


def _strip(d, section) -> dict:
    return {k: v for k, v in (d or {}).items() if k not in _DROP.get(section, set())}


def _key(*parts) -> str:
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:10]


def _q(x) -> str:
    return shlex.quote(str(x))


def _python(config: str, script: str, args: list, sets: list[str], resume_var: bool = False) -> str:
    parts = ['"$PY"', f"scripts/{script}", "--config", _q(config)] + [_q(a) for a in args]
    if resume_var:
        parts.append('${RESUME[@]+"${RESUME[@]}"}')
    return " ".join(parts + ["--set"] + [_q(s) for s in sets])


def _train(config, script, sets, out: Path, ckpt: str) -> list[str]:
    """Training command that resumes from the stage's checkpoint if a previous attempt left one."""
    resume = (out / ckpt).as_posix()
    return ["RESUME=()",
            f"if [ -f {_q(resume)} ]; then RESUME=(--resume {_q(resume)}); echo 'resuming from {ckpt}'; fi",
            _python(config, script, [], sets, resume_var=True)]


def build_plan(spec: dict, scale_name: str, variants: list[Variant], site: Site,
               config: str = "configs/default.yaml", generator_seeds: list[int] | None = None,
               synthetic_only: bool = False) -> Plan:
    """Jobs for these variants. generator_seeds overrides the scale's list; synthetic_only adds the
    syn_only stages and their real_subset reference. Neither changes the folder of any other stage."""
    if scale_name not in spec["scales"]:
        raise KeyError(f"unknown scale {scale_name!r}; known: {list(spec['scales'])}")
    scale = spec["scales"][scale_name] or {}
    root = Path(site.output_root) / scale_name
    gseeds = list(generator_seeds if generator_seeds else scale.get("generator_seeds", [0]))
    rseeds = list(scale.get("regressor_seeds", [0]))
    sample = {**SAMPLE_DEFAULTS, **(scale.get("sample") or {})}
    hours = scale.get("hours") or {}
    separability = bool(scale.get("separability", False))
    base_sets = site.data_sets() + to_sets(scale.get("overrides")) + to_sets(spec.get("baseline_overrides"))
    jobs: dict[str, Job] = {}

    def add(stage, key, deps, commands, variant, units):
        d = root / "stages" / stage / key
        if d.as_posix() not in jobs:
            limit = max(0.25, float(hours.get(stage, hours.get(_HOURS_FALLBACK.get(stage), 4))) * site.hours_factor)
            jobs[d.as_posix()] = Job(stage, key, d, [x for x in deps if x], [], limit, units=units)
            jobs[d.as_posix()].commands = commands(d)
        jobs[d.as_posix()].variants.add(variant)
        return d

    # Real-data-only regressor runs: the reference for every variant (shared by all).
    cfg0 = load_config(config, base_sets + ["seed=0"], use_local=False)
    real_key = _key("real", cfg0["data"]["image_size"], cfg0["data"].get("max_videos"),
                    _strip(cfg0["regressor"], "regressor"), rseeds)

    def real_cmds(d):
        out = []
        for r in rseeds:
            sets = base_sets + ["seed=0", f"regressor.out={d.as_posix()}", f"output_dir={d.as_posix()}"]
            out += [f"if [ ! -f {_q((d / f'run_seed{r}' / 'metrics.json').as_posix())} ]; then",
                    "  " + _python(config, "train_ef_regressor.py", ["--run-name", "run", "--seed", r], sets),
                    "fi"]
        return out

    reg_units = {"reg_steps": cfg0["regressor"]["steps"], "seeds": len(rseeds)}
    real_dir = add("real", real_key, [], real_cmds, "real_only", reg_units)
    subset_dir = None
    if synthetic_only:
        # Reference for the synthetic-only runs: the same regressor on as many real videos as a synthetic set has.
        def subset_cmds(d):
            out = []
            for r in rseeds:
                sets = base_sets + ["seed=0", f"regressor.out={d.as_posix()}", f"output_dir={d.as_posix()}"]
                out += [f"if [ ! -f {_q((d / f'run_seed{r}' / 'metrics.json').as_posix())} ]; then",
                        "  " + _python(config, "train_ef_regressor.py",
                                       ["--run-name", "run", "--seed", r, "--real-subset", sample["n"]], sets),
                        "fi"]
            return out

        subset_dir = add("real_subset", _key("real_subset", real_key, sample["n"]), [], subset_cmds, "real_subset",
                         reg_units)
    runs = {}
    for v in variants:
        runs[v.name] = {"study": v.study, "description": v.description, "overrides": v.overrides, "runs": {}}
        for g in gseeds:
            sets = base_sets + to_sets(v.overrides) + [f"seed={g}"]
            cfg = load_config(config, sets, use_local=False)
            gen = {"seed": cfg.get("seed"), "amp": cfg.get("amp"), "image_size": cfg["data"]["image_size"],
                   "max_videos": cfg["data"].get("max_videos")}
            k_vae = _key("vae", gen, _strip(cfg["vae"], "vae"))
            k_img = _key("image", k_vae, gen, _strip(cfg["image_unet"], "image_unet"))
            k_vid = _key("video", k_img, gen, cfg["video"], _strip(cfg["video_unet"], "video_unet"))
            k_smp = _key("sample", k_vid, cfg.get("seed"), cfg.get("sample"), sample)
            k_dwn = _key("down", k_smp, real_key, _strip(cfg["regressor"], "regressor"), rseeds,
                         cfg.get("separability") if separability else None)
            vae_dir = root / "stages" / "vae" / k_vae
            img_dir = root / "stages" / "image" / k_img
            vid_dir = root / "stages" / "video" / k_vid
            smp_dir = root / "stages" / "sample" / k_smp

            def stage_sets(d, *extra):
                return sets + [f"output_dir={d.as_posix()}", *extra]

            add("vae", k_vae, [], lambda d: _train(config, "train_vae.py", stage_sets(d, f"vae.out={d.as_posix()}"),
                                                   d, "vae_last.pt"), v.name, {"steps": cfg["vae"]["steps"]})
            add("image", k_img, [vae_dir.as_posix()], lambda d: _train(
                config, "train_image_unet.py",
                stage_sets(d, f"image_unet.out={d.as_posix()}", f"image_unet.vae_ckpt={(vae_dir / 'vae.pt').as_posix()}"),
                d, "image_unet.pt"), v.name, {"steps": cfg["image_unet"]["steps"]})
            add("video", k_vid, [img_dir.as_posix()], lambda d: _train(
                config, "train_video_unet.py",
                stage_sets(d, f"video_unet.out={d.as_posix()}", f"video_unet.vae_ckpt={(vae_dir / 'vae.pt').as_posix()}",
                           f"video_unet.image_ckpt={(img_dir / 'image_unet.pt').as_posix()}"),
                d, "video_unet.pt"), v.name, {"steps": cfg["video_unet"]["steps"]})

            def sample_cmds(d):
                args = ["--vae", (vae_dir / "vae.pt").as_posix(), "--image-unet", (img_dir / "image_unet.pt").as_posix(),
                        "--video-unet", (vid_dir / "video_unet.pt").as_posix(), "--out", d.as_posix(),
                        "--n", sample["n"], "--batch-size", sample["batch_size"], "--ef-dist", sample["ef_dist"],
                        "--ef-min", sample["ef_min"], "--ef-max", sample["ef_max"]]
                if sample["seconds"]:
                    args += ["--seconds", sample["seconds"]]
                if sample["min_cycles"]:
                    args += ["--min-cycles", sample["min_cycles"]]
                return [_python(config, "sample.py", args, stage_sets(d))]

            add("sample", k_smp, [vid_dir.as_posix()], sample_cmds, v.name, {"videos": sample["n"]})

            def down_cmds(d):
                syn = smp_dir.as_posix()
                out = []
                for r in rseeds:
                    out += [f"if [ ! -f {_q((d / f'run_seed{r}' / 'metrics.json').as_posix())} ]; then",
                            "  " + _python(config, "train_ef_regressor.py",
                                           ["--run-name", "run", "--seed", r, "--synthetic", syn],
                                           stage_sets(d, f"regressor.out={d.as_posix()}")),
                            "fi"]
                ref = (real_dir / f"run_seed{rseeds[0]}" / "best.pt").as_posix()
                out += [_python(config, "evaluate_synthetic.py", ["--synthetic", syn, "--regressor", ref], stage_sets(d)),
                        f"cp {_q(syn + '/evaluation.json')} {_q((d / 'evaluation.json').as_posix())}"]
                if separability:
                    out.append(_python(config, "real_vs_synthetic.py", ["--synthetic", syn, "--seed", g], stage_sets(d)))
                return out

            dwn_dir = add("downstream", k_dwn, [smp_dir.as_posix(), real_dir.as_posix()], down_cmds, v.name,
                          {"reg_steps": cfg["regressor"]["steps"], "seeds": len(rseeds), "videos": sample["n"],
                           "sep_steps": (cfg.get("separability") or {}).get("steps", 0) if separability else 0})
            runs[v.name]["runs"][str(g)] = {"vae": vae_dir.as_posix(), "image": img_dir.as_posix(),
                                            "video": vid_dir.as_posix(), "sample": smp_dir.as_posix(),
                                            "downstream": dwn_dir.as_posix()}
            if synthetic_only:
                def syn_cmds(d):
                    out = []
                    for r in rseeds:
                        out += [f"if [ ! -f {_q((d / f'run_seed{r}' / 'metrics.json').as_posix())} ]; then",
                                "  " + _python(config, "train_ef_regressor.py",
                                               ["--run-name", "run", "--seed", r, "--synthetic", smp_dir.as_posix(),
                                                "--no-real"], stage_sets(d, f"regressor.out={d.as_posix()}")),
                                "fi"]
                    return out

                k_syn = _key("syn_only", k_smp, _strip(cfg["regressor"], "regressor"), rseeds)
                syn_dir = add("syn_only", k_syn, [smp_dir.as_posix()], syn_cmds, v.name,
                              {"reg_steps": cfg["regressor"]["steps"], "seeds": len(rseeds)})
                runs[v.name]["runs"][str(g)]["syn_only"] = syn_dir.as_posix()
    meta = {"scale": scale_name, "config": config, "generator_seeds": gseeds, "regressor_seeds": rseeds,
            "real": real_dir.as_posix(), "real_subset": subset_dir.as_posix() if subset_dir else None,
            "sample": sample, "separability": separability,
            "min_cycles": sample["min_cycles"] or cfg0["video"].get("min_cycles") or 3}
    return Plan(scale_name, root, config, jobs, runs, meta)


def write_plan(plan: Plan) -> Path:
    """Merge this plan's variants into <root>/plan.json (several submissions accumulate)."""
    path = plan.root / "plan.json"
    plan.root.mkdir(parents=True, exist_ok=True)
    existing = json.loads(path.read_text()) if path.exists() else {}
    # Merge per generator seed and stage, so a later submission with other seeds or options adds to the earlier ones.
    variants = dict(existing.get("variants", {}))
    for name, v in plan.runs.items():
        merged = {**(variants.get(name, {}).get("runs") or {})}
        for g, dirs in v["runs"].items():
            merged[g] = {**merged.get(g, {}), **dirs}
        variants[name] = {**v, "runs": dict(sorted(merged.items(), key=lambda kv: int(kv[0])))}
    meta = {**plan.meta, "generator_seeds": sorted({*existing.get("generator_seeds", []), *plan.meta["generator_seeds"]}),
            "real_subset": plan.meta.get("real_subset") or existing.get("real_subset")}
    # Stage folders are keyed by config, not code: record the commit so mixed code versions are visible.
    commit = _git_commit()
    commits = list(dict.fromkeys(existing.get("git_commits", []) + ([commit] if commit else [])))
    if len(commits) > 1:
        print(f"Note: this scale now has stages planned at {len(commits)} code versions {commits}. Stages that "
              "already finished are not re-run after code changes; use a new output_root for a clean comparison.")
    path.write_text(json.dumps({**meta, "git_commits": commits, "variants": variants}, indent=2))
    return path


def _git_commit() -> str | None:
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True,
                               text=True).stdout.strip()
        return (r.stdout.strip() + ("+dirty" if dirty else "")) if r.returncode == 0 else None
    except FileNotFoundError:
        return None


# --------------------------------------------------------------------------- #
# Job scripts, submission, status, local runs
# --------------------------------------------------------------------------- #
def _walltime(hours: float) -> str:
    minutes = max(1, int(round(hours * 60)))
    return f"{minutes // 60}:{minutes % 60:02d}:00"


def render_script(job: Job, site: Site, scale: str) -> str:
    sl = site.slurm or {}
    lines = ["#!/bin/bash", f"#SBATCH --job-name=echo-{scale}-{job.stage}-{job.key[:6]}"]
    for opt, key in (("account", "account"), ("partition", "partition")):
        if sl.get(key):
            lines.append(f"#SBATCH --{opt}={sl[key]}")
    lines += ["#SBATCH --nodes=1", "#SBATCH --ntasks-per-node=1",
              f"#SBATCH --cpus-per-task={sl.get('cpus_per_task', 16)}", f"#SBATCH --mem={sl.get('mem', '60G')}",
              f"#SBATCH --gpus-per-node={sl.get('gpus_per_node', 1)}"]
    if sl.get("gpu_bind", True):
        lines.append("#SBATCH --gpu-bind=closest")
    lines += [f"#SBATCH --time={_walltime(job.hours)}", f"#SBATCH --output={job.dir.as_posix()}/slurm-%j.out"]
    lines += [f"#SBATCH {x}" for x in sl.get("extra", [])]
    lines += ["", "set -euo pipefail", f"OUT={_q(job.dir.as_posix())}",
              'if [ -f "$OUT/DONE" ]; then echo "already done: $OUT" || true; exit 0; fi', 'mkdir -p "$OUT"']
    if site.env_script:
        lines += ["set +u", f"source {_q(site.env_script)}", "set -u"]
    lines += [f"cd {_q(site.repo)}", f"PY={_q(site.python)}", "export PYTHONUNBUFFERED=1",
              f'echo "[$(date)] {job.stage} {job.key} on $(hostname)" || true', ""]
    lines += [_timed(c) for c in job.commands]
    lines += ["", 'touch "$OUT/DONE"', 'echo "[$(date)] finished" || true', ""]
    return "\n".join(lines)


def _timed(command: str) -> str:
    """Append "<script> <seconds>" to $OUT/timing.log after each successful Python command.

    Best effort: the timing line only feeds cost estimates, so a failed write is ignored rather
    than failing the job (``set -e`` would otherwise stop it after its work is done).
    """
    m = re.search(r'"\$PY" scripts/(\S+)\.py', command)
    if not m:
        return command
    indent = command[:len(command) - len(command.lstrip())]
    return (f"{indent}T0=$(date +%s); {command.strip()}; "
            f'{{ echo "{m.group(1)} $(( $(date +%s) - T0 ))" >> "$OUT/timing.log"; }} 2>/dev/null || true')


def write_scripts(plan: Plan, site: Site) -> dict[str, Path]:
    jobs_dir = plan.root / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for job in plan.jobs.values():
        job.dir.mkdir(parents=True, exist_ok=True)            # Slurm needs the --output folder to exist
        p = jobs_dir / f"{job.stage}-{job.key}.sbatch"
        p.write_text(render_script(job, site, plan.scale), encoding="utf-8", newline="\n")
        paths[job.id] = p
    return paths


def _slurm_state(job_id: str, runner=subprocess.run) -> str | None:
    """Pending/running state of a Slurm job, or None if it is no longer in the queue."""
    try:
        r = runner(["squeue", "-h", "-j", str(job_id), "-o", "%T"], capture_output=True, text=True)
    except FileNotFoundError:
        return None
    state = (r.stdout or "").strip()
    return state or None


def _state_file(plan: Plan) -> Path:
    return plan.root / "jobs.json"


def _load_state(path: Path) -> dict:
    """{"current": {stage dir: latest Slurm id}, "submitted": [every Slurm id ever submitted]}."""
    state = json.loads(path.read_text()) if path.exists() else {}
    state.setdefault("current", {})
    state.setdefault("submitted", [])
    return state


class BudgetExceeded(RuntimeError):
    pass


def submit(plan: Plan, site: Site, dry_run: bool = False, runner=subprocess.run,
           max_gpu_hours: float | None = None) -> list[tuple]:
    """Submit every unfinished stage with afterok dependencies. Returns (stage, key, action, slurm id) rows.

    max_gpu_hours: refuse (submitting nothing) if the time limits of the jobs to submit add up to more.
    """
    scripts = write_scripts(plan, site)
    state_path = _state_file(plan)
    state = _load_state(state_path)
    current = state["current"]
    active = {j.id for j in plan.jobs.values()
              if not j.done and current.get(j.id) and _slurm_state(current[j.id], runner)}
    if max_gpu_hours is not None:
        need = sum(j.hours for j in plan.jobs.values() if not j.done and j.id not in active)
        if need > max_gpu_hours:
            raise BudgetExceeded(f"the jobs to submit request {need:.1f} GPU-hours of time limits, more than "
                                 f"--max-gpu-hours {max_gpu_hours:g}; select fewer variants or lower the limits")
    ids, rows = {}, []
    for job in plan.jobs.values():
        if job.done:
            rows.append((job.stage, job.key, "done", ""))
            continue
        if job.id in active:
            ids[job.id] = current[job.id]
            rows.append((job.stage, job.key, "already queued", current[job.id]))
            continue
        deps = [ids[d] for d in job.deps if d in ids]
        cmd = ["sbatch", "--parsable", "--kill-on-invalid-dep=yes"]
        if deps:
            cmd.append("--dependency=afterok:" + ":".join(deps))
        cmd.append(scripts[job.id].as_posix())
        if dry_run:
            ids[job.id] = f"<{job.stage}:{job.key[:6]}>"
            rows.append((job.stage, job.key, "would submit: " + " ".join(cmd[1:-1]), ""))
            continue
        out = runner(cmd, capture_output=True, text=True, check=True).stdout.strip()
        job_id = out.split(";")[0]
        ids[job.id] = current[job.id] = job_id
        state["submitted"].append(job_id)
        rows.append((job.stage, job.key, "submitted", job_id))
    if not dry_run:
        state_path.write_text(json.dumps(state, indent=2))
        write_plan(plan)
    return rows


def status(plan: Plan, runner=subprocess.run) -> list[tuple]:
    """(stage, key, variants, state, latest log) for every job in the plan."""
    state = _load_state(_state_file(plan))["current"]
    rows = []
    for job in plan.jobs.values():
        logs = sorted(job.dir.glob("slurm-*.out")) + sorted(job.dir.glob("local.log"))
        if job.done:
            s = "DONE"
        elif job.id in state and (q := _slurm_state(state[job.id], runner)):
            s = f"{q} ({state[job.id]})"
        elif logs:
            s = "FAILED or timed out (see log); re-run submit to resume"
        else:
            s = "not submitted"
        rows.append((job.stage, job.key, ",".join(sorted(job.variants)), s, logs[-1].as_posix() if logs else ""))
    return rows


def run_local(plan: Plan, site: Site, runner=subprocess.run) -> None:
    """Run every unfinished stage in order on this machine (for small tests); stops at the first failure."""
    scripts = write_scripts(plan, site)
    write_plan(plan)
    for job in plan.jobs.values():
        if job.done:
            print(f"[done]    {job.stage:10s} {job.key}")
            continue
        print(f"[running] {job.stage:10s} {job.key}", flush=True)
        with open(job.dir / "local.log", "w", encoding="utf-8") as log:
            r = runner([site.bash, scripts[job.id].as_posix()], stdout=log, stderr=subprocess.STDOUT)
        if r.returncode != 0:
            raise RuntimeError(f"{job.stage} {job.key} failed; see {(job.dir / 'local.log').as_posix()}")


def plan_rows(plan: Plan) -> list[tuple]:
    return [(j.stage, j.key, len(j.variants), len(j.deps), j.hours, "done" if j.done else "")
            for j in plan.jobs.values()]


# --------------------------------------------------------------------------- #
# Budget: calibration from a finished pilot, estimates, usage
# --------------------------------------------------------------------------- #
_TRAIN_SCRIPT = {"vae": "train_vae", "image": "train_image_unet", "video": "train_video_unet"}


def _timings(d: Path) -> dict[str, list[float]]:
    out = defaultdict(list)
    try:
        for line in (d / "timing.log").read_text().splitlines():
            name, secs = line.rsplit(" ", 1)
            out[name].append(float(secs))
    except (OSError, ValueError):
        pass
    return out


def _last_step(log: Path) -> tuple[float, float] | None:
    """(step, elapsed seconds) of the last record with a step in a training log.jsonl."""
    best = None
    try:
        for line in log.read_text().splitlines():
            r = json.loads(line)
            if "step" in r and "elapsed_min" in r:
                best = (float(r["step"]), 60.0 * float(r["elapsed_min"]))
    except (OSError, ValueError):
        pass
    return best


def calibrate(scale_root) -> dict[str, float]:
    """Per-unit costs (seconds) measured from a finished scale (normally the pilot).

    Keys: <stage>_step and <stage>_fixed for vae/image/video (training loop per step; the rest of
    the job), sample_video, reg_step and reg_fixed (per regressor run), eval_video
    (evaluate_synthetic per synthetic video), sep_step (real_vs_synthetic per step). Medians over
    the finished stages. The fixed parts include start-up, evaluation and checkpoints, which do not
    grow with the step count, so per-step rates from short pilot runs are slightly conservative.
    """
    import numpy as np
    import pandas as pd
    samples = defaultdict(list)
    for d in sorted(Path(scale_root).glob("stages/*/*")):
        if not (d / "DONE").exists():
            continue
        stage, t = d.parent.name, _timings(d)
        if stage in _TRAIN_SCRIPT and t.get(_TRAIN_SCRIPT[stage]) and (last := _last_step(d / "log.jsonl")):
            steps, elapsed = last
            samples[f"{stage}_step"].append(elapsed / max(steps, 1))
            samples[f"{stage}_fixed"].append(max(0.0, sum(t[_TRAIN_SCRIPT[stage]]) - elapsed))
        if t.get("sample"):
            gen = _last_step(d / "log.jsonl")                # (videos, generation seconds) from sample.py
            if gen:
                samples["sample_video"].append(gen[1] / max(gen[0], 1))
                samples["sample_fixed"].append(max(0.0, sum(t["sample"]) - gen[1]))
            else:
                try:
                    n = len(pd.read_csv(d / "FileList.csv"))
                    samples["sample_video"].append(sum(t["sample"]) / max(n, 1))
                except (OSError, ValueError):
                    pass
        if t.get("train_ef_regressor"):
            runs = [x for x in (_last_step(p) for p in d.glob("run_seed*/log.jsonl")) if x]
            if runs and len(runs) == len(t["train_ef_regressor"]):
                steps, elapsed = sum(r[0] for r in runs), sum(r[1] for r in runs)
                samples["reg_step"].append(elapsed / max(steps, 1))
                samples["reg_fixed"].append(max(0.0, sum(t["train_ef_regressor"]) - elapsed) / len(runs))
        if t.get("evaluate_synthetic"):
            ev = _read_json(d / "evaluation.json") or {}
            timing = ev.get("timing") or {}
            if timing.get("videos"):
                samples["eval_video"].append(timing["seconds"] / timing["videos"])
                samples["eval_fixed"].append(max(0.0, sum(t["evaluate_synthetic"]) - timing["seconds"]))
            else:
                try:
                    n = len(pd.read_csv(d / "evaluation.csv")) if (d / "evaluation.csv").exists() else None
                    n = n or (ev.get("ef_fidelity") or {}).get("n")
                    if n:
                        samples["eval_video"].append(sum(t["evaluate_synthetic"]) / n)
                except (OSError, ValueError):
                    pass
        if t.get("real_vs_synthetic"):
            last = [x for x in (_last_step(p) for p in d.glob("real_vs_synthetic/*/log.jsonl")) if x]
            if last:
                samples["sep_step"].append(sum(t["real_vs_synthetic"]) / max(last[-1][0], 1))
    return {k: float(np.median(v)) for k, v in samples.items()}


def estimate_job_hours(job: Job, rates: dict) -> float | None:
    """Projected GPU-hours for one job from calibrated rates, or None if a needed rate is missing."""
    u, r = job.units, rates
    try:
        if job.stage in _TRAIN_SCRIPT:
            secs = r[f"{job.stage}_fixed"] + r[f"{job.stage}_step"] * u["steps"]
        elif job.stage == "sample":
            secs = r.get("sample_fixed", 0.0) + r["sample_video"] * u["videos"]
        elif job.stage in ("real", "real_subset", "syn_only"):
            secs = u["seeds"] * (r["reg_fixed"] + r["reg_step"] * u["reg_steps"])
        else:
            secs = (u["seeds"] * (r["reg_fixed"] + r["reg_step"] * u["reg_steps"])
                    + r.get("eval_fixed", 0.0) + r["eval_video"] * u["videos"]
                    + (r["sep_step"] * u["sep_steps"] if u["sep_steps"] else 0))
    except KeyError:
        return None
    return secs / 3600.0


def estimate(plan: Plan, rates: dict) -> list[tuple]:
    """(stage, key, variants, time limit, projected hours or None) for every unfinished job."""
    return [(j.stage, j.key, len(j.variants), j.hours, estimate_job_hours(j, rates))
            for j in plan.jobs.values() if not j.done]


def suggested_hours(rows: list[tuple], margin: float = 1.4) -> dict[str, float]:
    """Per-stage time limits covering the slowest projected job with a margin, rounded up to 15 min."""
    worst = defaultdict(float)
    for stage, _, _, _, est in rows:
        if est is not None:
            worst[stage] = max(worst[stage], est)
    return {s: max(0.5, math.ceil(h * margin * 4 + 1) / 4) for s, h in worst.items()}


def usage(scale_roots, runner=subprocess.run) -> tuple[float, int, list[str]]:
    """GPU-hours charged so far by every job ever submitted for these scales (from sacct).

    Returns (gpu_hours, jobs counted, notes). A job is counted with its elapsed time and the
    number of GPUs it was allocated; failed and timed-out jobs count too, as they are charged.
    """
    ids = []
    for root in scale_roots:
        ids += _load_state(Path(root) / "jobs.json")["submitted"]
    if not ids:
        return 0.0, 0, ["no jobs submitted yet"]
    try:
        r = runner(["sacct", "-X", "-n", "-P", "-j", ",".join(ids), "-o", "JobID,ElapsedRaw,AllocTRES,State"],
                   capture_output=True, text=True)
    except FileNotFoundError:
        return float("nan"), 0, ["sacct not available here"]
    hours, counted = 0.0, 0
    for line in (r.stdout or "").splitlines():
        parts = line.split("|")
        if len(parts) < 4 or not parts[1].isdigit():
            continue
        gpus = re.search(r"gres/gpu(?::[^=,]+)?=(\d+)", parts[2])
        hours += int(parts[1]) / 3600.0 * (int(gpus.group(1)) if gpus else 1)
        counted += 1
    return hours, counted, []


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #
_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        12: 2.179, 15: 2.131, 20: 2.086, 30: 2.042, 60: 2.000, 120: 1.980}


def t95(df: int) -> float:
    """Two-sided 95% Student-t critical value (conservative: nearest tabulated df at or below)."""
    if df < 1:
        return float("nan")
    return _T95[max(k for k in _T95 if k <= df)] if df < 1000 else 1.960


def _read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _last_val(log: Path) -> dict:
    """Last validation record (val_l1, val_ssim, val_dice) in a training log.jsonl."""
    rec = {}
    try:
        for line in log.read_text().splitlines():
            r = json.loads(line)
            if "val_ssim" in r:
                rec = r
    except (OSError, ValueError):
        pass
    return rec


_EF_BINS = {"EF<40": "eflt40", "40-55": "ef40_55", "55-70": "ef55_70", "EF>=70": "efge70"}


def _by_ef(prefix: str, by_ef: dict | None) -> dict:
    """{"test_mae_eflt40": ..., "test_bias_eflt40": ..., ...} from a metrics_by_ef dictionary."""
    return {f"{prefix}_{m}_{col}": ((by_ef or {}).get(name) or {}).get(m)
            for name, col in _EF_BINS.items() for m in ("mae", "bias")}


def _regressor_row(path: Path, prefix: str = "test") -> dict:
    m = _read_json(path) or {}
    t = m.get("test") or {}
    row = {f"{prefix}_mae": t.get("mae"), f"{prefix}_rmse": t.get("rmse"), f"{prefix}_r2": t.get("r2"),
           **_by_ef(prefix, t.get("by_ef"))}
    if prefix == "test":
        row["best_val_mae"] = m.get("best_val_mae")
    return row


def collect(plan_path) -> pd.DataFrame:
    """Long table: one row per (variant, generator seed, regressor seed); missing results are NaN."""
    import numpy as np
    import pandas as pd
    plan = json.loads(Path(plan_path).read_text())
    rows = []
    for r in plan["regressor_seeds"]:
        rows.append({"variant": "real_only", "study": "baseline", "gseed": np.nan, "rseed": r,
                     **_regressor_row(Path(plan["real"]) / f"run_seed{r}" / "metrics.json")})
    if plan.get("real_subset"):                 # the synthetic-only reference: its results use the syn_* columns
        for r in plan["regressor_seeds"]:
            rows.append({"variant": "real_subset", "study": "baseline", "gseed": np.nan, "rseed": r,
                         **_regressor_row(Path(plan["real_subset"]) / f"run_seed{r}" / "metrics.json", "syn")})
    for name, v in plan["variants"].items():
        for g, dirs in v["runs"].items():
            down = Path(dirs["downstream"])
            ev = _read_json(down / "evaluation.json") or {}
            fid, cyc = ev.get("ef_fidelity") or {}, ev.get("cycles") or {}
            ge = next((val for k, val in cyc.items() if k.startswith("frac_ge_")), None)
            vae = _last_val(Path(dirs["vae"]) / "log.jsonl")
            auc = next((d.get("auc") for p in sorted(down.glob("real_vs_synthetic/*.json"))
                        if (d := _read_json(p))), None)
            common = {"variant": name, "study": v["study"], "gseed": int(g), "fid_mae": fid.get("mae"),
                      "fid_r2": fid.get("r2"), "frac_ge_cycles": ge, "frac_not_periodic": cyc.get("frac_not_periodic"),
                      "vae_l1": vae.get("val_l1"), "vae_ssim": vae.get("val_ssim"), "vae_dice": vae.get("val_dice"),
                      "auc": auc, **_by_ef("fid", fid.get("by_ef"))}
            for r in plan["regressor_seeds"]:
                rows.append({**common, "rseed": r, **_regressor_row(down / f"run_seed{r}" / "metrics.json")})
                if dirs.get("syn_only"):
                    rows[-1].update(_regressor_row(Path(dirs["syn_only"]) / f"run_seed{r}" / "metrics.json", "syn"))
    df = pd.DataFrame(rows)
    for c in df.columns.drop(["variant", "study"]):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def _paired(runs: pd.DataFrame, variant: str, ref: str, on: list[str], metric: str) -> np.ndarray:
    """Variant minus reference, one value per independent unit: per regressor seed with one generator
    seed. With several, a generator's regressor runs share its synthetic videos and are not independent,
    so they are averaged first and each generator seed counts once."""
    import numpy as np
    if metric not in runs:
        return np.array([])
    a = runs[runs.variant == variant][list(dict.fromkeys(on + ["gseed", metric]))]
    b = runs[runs.variant == ref][on + [metric]]
    m = a.merge(b, on=on, suffixes=("", "_ref")).dropna(subset=[metric, metric + "_ref"])
    d = m[metric] - m[metric + "_ref"]
    if m.gseed.nunique() > 1:
        d = d.groupby(m.gseed).mean()
    return d.to_numpy(dtype=float)


def _per_generator(g: pd.DataFrame, metric: str):
    """A variant's values of a metric with one value per independent unit (see _paired)."""
    v = g[["gseed", metric]].dropna(subset=[metric])
    return v.groupby("gseed")[metric].mean() if v.gseed.nunique() > 1 else v[metric]


def _generator_diff(runs: pd.DataFrame, variant: str, metric: str) -> np.ndarray:
    """Variant minus baseline for a metric measured once per generator seed (fidelity, cycles)."""
    def per_seed(name):
        return runs[runs.variant == name].groupby("gseed")[metric].first()

    both = (per_seed(variant) - per_seed("baseline")).dropna()
    return both.to_numpy(dtype=float)


def _stats(x: np.ndarray) -> tuple:
    import numpy as np
    n = len(x)
    if n == 0:
        return (np.nan, np.nan, 0)
    sd = float(np.std(x, ddof=1)) if n > 1 else np.nan
    ci = t95(n - 1) * sd / math.sqrt(n) if n > 1 else np.nan
    return (float(np.mean(x)), ci, n)


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    """One row per variant: means, and paired differences vs real-only (by regressor seed) and vs
    the baseline variant (by generator and regressor seed). ``*_ci`` are 95% CI half-widths, and ``*_sd``
    the spread over the same independent units: regressor seeds with one generator seed, generator seeds
    with several (see _paired). ``n`` still counts finished regressor runs."""
    import numpy as np
    import pandas as pd

    def mean(g, m):
        return _per_generator(g, m).mean() if m in g else np.nan

    def sd(g, m):
        v = _per_generator(g, m) if m in g else ()
        return v.std(ddof=1) if len(v) > 1 else np.nan

    binned = [c for c in runs.columns if re.fullmatch(r"(test|syn|fid)_(mae|bias)_ef\w+", c) and c != "test_mae_eflt40"]
    out = []
    for variant, g in runs.groupby("variant", sort=False):
        row = {"variant": variant, "study": g.study.iloc[0], "n": int(g.test_mae.notna().sum())}
        for m in ("test_mae", "test_rmse", "test_r2", "test_mae_eflt40", "fid_mae", "fid_r2", "frac_ge_cycles",
                  "frac_not_periodic", "vae_l1", "vae_ssim", "vae_dice", "auc"):
            row[m] = mean(g, m)
        row["test_mae_sd"] = sd(g, "test_mae")
        for m in ("syn_mae", "syn_rmse", "syn_r2", *binned):
            row[m] = mean(g, m)
        row["syn_n"] = int(g.syn_mae.notna().sum()) if "syn_mae" in g else 0
        row["syn_mae_sd"] = sd(g, "syn_mae")
        # Count only generators with results: planned seeds still running have NaN rows.
        done = g[g.test_mae.notna() | g.fid_mae.notna()] if "fid_mae" in g else g[g.test_mae.notna()]
        row["n_generators"] = int(done.gseed.nunique())
        row["fid_mae_sd"] = sd(done.drop_duplicates("gseed"), "fid_mae") if done.gseed.nunique() > 1 else np.nan
        row["frac_ge_cycles_sd"] = (sd(done.drop_duplicates("gseed"), "frac_ge_cycles")
                                    if done.gseed.nunique() > 1 else np.nan)
        if variant not in REFERENCES:
            row["d_real_mae"], row["d_real_ci"], _ = _stats(_paired(runs, variant, "real_only", ["rseed"], "test_mae"))
            d = _paired(runs, variant, "baseline", ["gseed", "rseed"], "test_mae")
            row["d_base_mae"], row["d_base_ci"], row["d_base_n"] = _stats(d)
            row["d_base_wins"] = int((d < 0).sum())
            row["d_base_eflt40"], row["d_base_eflt40_ci"], _ = _stats(
                _paired(runs, variant, "baseline", ["gseed", "rseed"], "test_mae_eflt40"))
            row["d_real_eflt40"], row["d_real_eflt40_ci"], _ = _stats(
                _paired(runs, variant, "real_only", ["rseed"], "test_mae_eflt40"))
            s = _paired(runs, variant, "baseline", ["gseed", "rseed"], "syn_mae")
            row["d_syn_base"], row["d_syn_base_ci"], row["d_syn_base_n"] = _stats(s)
            row["d_syn_base_wins"] = int((s < 0).sum())
            row["d_syn_base_eflt40"], row["d_syn_base_eflt40_ci"], _ = _stats(
                _paired(runs, variant, "baseline", ["gseed", "rseed"], "syn_mae_eflt40"))
            row["d_syn_subset"], row["d_syn_subset_ci"], _ = _stats(_paired(runs, variant, "real_subset", ["rseed"], "syn_mae"))
            row["d_syn_subset_eflt40"], row["d_syn_subset_eflt40_ci"], _ = _stats(
                _paired(runs, variant, "real_subset", ["rseed"], "syn_mae_eflt40"))
            for m, name in (("fid_mae", "d_fid_base"), ("frac_ge_cycles", "d_cycles_base")):
                row[name], row[name + "_ci"], _ = _stats(_generator_diff(runs, variant, m) if m in runs else np.array([]))
        out.append(row)
    return pd.DataFrame(out)


def _fmt(v, digits=2, signed=False, pct=False) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "–"
    if pct:
        return f"{100 * v:.0f}%"
    return f"{v:+.{digits}f}" if signed else f"{v:.{digits}f}"


def _pm(mean, ci, digits=2) -> str:
    if mean is None or not math.isfinite(mean):
        return "–"
    return _fmt(mean, digits, signed=True) + ("" if ci is None or not math.isfinite(ci) else f" ± {ci:.{digits}f}")


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def report(summary: pd.DataFrame, plan: dict) -> str:
    """Markdown tables: overall ranking, then generator quality and EF prediction per study."""
    import pandas as pd
    s = summary.set_index("variant")
    desc = {k: v.get("description", "") for k, v in plan["variants"].items()}
    real = s.loc["real_only"] if "real_only" in s.index else None
    several = len(plan["generator_seeds"]) > 1
    unit = ("Each generator seed counts once: its regressor runs are averaged first, because they share its synthetic "
            "videos. \"Better in\" counts generator seeds. A variant with one finished generator seed falls back to "
            "regressor seeds." if several else "With one generator seed, these intervals cover regressor training "
                                               "randomness only.")
    md = [f"# Ablation results: {plan['scale']}", "",
          f"Generator seeds {plan['generator_seeds']}, regressor seeds {plan['regressor_seeds']}. "
          "EF errors are in percentage points on the real TEST split; lower is better. Δ = variant − reference, "
          "paired by seed; ± is the 95% confidence half-width (t distribution). With few seeds the intervals are "
          f"wide: treat differences whose interval includes 0 as unresolved. {unit}", ""]
    if real is not None:
        md += [f"Real-only reference: test MAE {_fmt(real.test_mae)} ± {_fmt(real.test_mae_sd)} (SD over seeds), "
               f"EF<40 MAE {_fmt(real.test_mae_eflt40)}.", ""]
    ranked = s.drop(index=list(REFERENCES), errors="ignore").sort_values("d_base_mae", na_position="last")
    md += ["## Ranking by Δ test MAE vs baseline", "",
           _table(["Rank", "Variant", "Study", "Δ MAE vs baseline", "Better in", "Δ EF<40 MAE", "Δ MAE vs real-only",
                   "EF fidelity MAE"],
                  [[str(i + 1), f"`{v}`", r.study, _pm(r.d_base_mae, r.d_base_ci),
                    "–" if v == "baseline" else f"{int(r.d_base_wins)}/{int(r.d_base_n)}",
                    _pm(r.d_base_eflt40, r.get("d_base_eflt40_ci")), _pm(r.d_real_mae, r.d_real_ci), _fmt(r.fid_mae)]
                   for i, (v, r) in enumerate(ranked.iterrows())]), ""]
    if "syn_mae" in s and s.syn_mae.notna().any():
        ref = s.loc["real_subset"] if "real_subset" in s.index else None
        n_real = (plan.get("sample") or {}).get("n", "as many")
        syn = ranked[ranked.syn_mae.notna()].sort_values("d_syn_base", na_position="last")
        md += ["## Synthetic-only training", "",
               "The regressor is trained on one variant's synthetic videos alone and tested on real TEST videos, so "
               "its error shows how much usable EF information those videos hold."
               + (f" Reference: the same regressor on {n_real} real TRAIN videos, test MAE {_fmt(ref.syn_mae)} "
                  f"± {_fmt(ref.syn_mae_sd)} (SD), EF<40 MAE {_fmt(ref.get('syn_mae_eflt40'))}, EF<40 bias "
                  f"{_fmt(ref.get('syn_bias_eflt40'), signed=True)}." if ref is not None else ""), "",
               _table(["Variant", "Test MAE", "SD", "Δ vs baseline", "Better in", f"Δ vs {n_real} real", "EF<40 MAE",
                       "Δ EF<40 vs baseline", f"Δ EF<40 vs {n_real} real", "EF<40 bias", "R²"],
                      [[f"`{v}`", _fmt(r.syn_mae), _fmt(r.syn_mae_sd), _pm(r.d_syn_base, r.d_syn_base_ci),
                        "–" if v == "baseline" else f"{int(r.d_syn_base_wins)}/{int(r.d_syn_base_n)}",
                        _pm(r.d_syn_subset, r.d_syn_subset_ci), _fmt(r.get("syn_mae_eflt40")),
                        _pm(r.d_syn_base_eflt40, r.d_syn_base_eflt40_ci),
                        _pm(r.d_syn_subset_eflt40, r.d_syn_subset_eflt40_ci),
                        _fmt(r.get("syn_bias_eflt40"), signed=True), _fmt(r.syn_r2, 3)] for v, r in syn.iterrows()]), ""]
    if several:
        gen = ranked[ranked.fid_mae.notna()].sort_values("fid_mae")
        md += ["## Generator quality over generator seeds", "",
               "SD and ± are over generator seeds; – where a variant has only one finished seed.", "",
               _table(["Variant", "Generators", "EF fidelity MAE", "SD", "Δ vs baseline", "≥ target cycles", "SD",
                       "Δ vs baseline"],
                      [[f"`{v}`", str(int(r.n_generators)), _fmt(r.fid_mae), _fmt(r.fid_mae_sd),
                        _pm(r.d_fid_base, r.d_fid_base_ci), _fmt(r.frac_ge_cycles, pct=True),
                        _fmt(r.frac_ge_cycles_sd, pct=True), _pm(r.d_cycles_base, r.d_cycles_base_ci, 3)]
                       for v, r in gen.iterrows()]), ""]
    bins = [(col, name) for name, col in _EF_BINS.items() if f"fid_mae_{col}" in s and s[f"fid_mae_{col}"].notna().any()]
    if bins:
        md += ["## EF fidelity and bias by EF bin", "",
               "Bias = mean(prediction − EF); bins are of the EF each video was generated for. Fidelity uses a "
               "regressor trained on real videos, which has its own bias at low EF (its error on real test videos "
               "is in the real-only row), so compare variants with each other rather than against zero.", "",
               _table(["Variant"] + [f"{name} MAE / bias" for _, name in bins],
                      [[f"`{v}`" if v != "real_only" else "real videos (real_only)"]
                       + [f"{_fmt(r.get(f'test_mae_{col}') if v == 'real_only' else r.get(f'fid_mae_{col}'))} / "
                          f"{_fmt(r.get(f'test_bias_{col}') if v == 'real_only' else r.get(f'fid_bias_{col}'), signed=True)}"
                          for col, _ in bins]
                       for v, r in pd.concat([s.loc[["real_only"]], ranked]).iterrows()
                       if v == "real_only" or pd.notna(r.get("fid_mae"))]), ""]
    for study in [st for st in dict.fromkeys(s.study) if st != "baseline"]:
        names = ["baseline"] + [v for v in s.index if s.loc[v, "study"] == study]
        sub = s.loc[[n for n in names if n in s.index]]
        md += [f"## Study: {study}", "",
               "\n".join(f"- `{v}`: {desc.get(v, '')}" for v in sub.index), "",
               "**Generator quality** (VAE: last validation; fidelity: real-data regressor on the synthetic videos)", "",
               _table(["Variant", "VAE SSIM", "VAE L1", "VAE Dice", "EF fidelity MAE", "EF fidelity R²",
                       "≥ target cycles", "Not periodic", "Real-vs-syn AUC"],
                      [[f"`{v}`", _fmt(r.vae_ssim, 3), _fmt(r.vae_l1, 3), _fmt(r.vae_dice, 3), _fmt(r.fid_mae),
                        _fmt(r.fid_r2), _fmt(r.frac_ge_cycles, pct=True), _fmt(r.frac_not_periodic, pct=True),
                        _fmt(r.auc, 3)] for v, r in sub.iterrows()]), "",
               "**EF prediction on real test videos** (regressor trained on real + synthetic)", "",
               _table(["Variant", "Test MAE", "SD", "Δ vs real-only", "Δ vs baseline", "Better in", "EF<40 MAE",
                       "Δ EF<40 vs baseline", "R²"],
                      [[f"`{v}`", _fmt(r.test_mae), _fmt(r.test_mae_sd), _pm(r.d_real_mae, r.d_real_ci),
                        _pm(r.d_base_mae, r.d_base_ci),
                        "–" if v == "baseline" else f"{int(r.d_base_wins)}/{int(r.d_base_n)}",
                        _fmt(r.test_mae_eflt40), _pm(r.d_base_eflt40, r.get("d_base_eflt40_ci")), _fmt(r.test_r2, 3)]
                       for v, r in sub.iterrows()]), ""]
    return "\n".join(md)


# --------------------------------------------------------------------------- #
# Small vs large scale
# --------------------------------------------------------------------------- #
def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    import numpy as np
    import pandas as pd
    if len(a) < 3:
        return float("nan")
    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1])


def _kendall(a: np.ndarray, b: np.ndarray) -> float:
    import numpy as np
    n = len(a)
    if n < 3:
        return float("nan")
    s = sum(np.sign(a[i] - a[j]) * np.sign(b[i] - b[j]) for i in range(n) for j in range(i + 1, n))
    ta = sum(1 for i in range(n) for j in range(i + 1, n) if a[i] != a[j])
    tb = sum(1 for i in range(n) for j in range(i + 1, n) if b[i] != b[j])
    return float(s / math.sqrt(ta * tb)) if ta and tb else float("nan")


COMPARE_METRICS = {"d_base_mae": ("Δ test MAE vs baseline", True), "d_base_eflt40": ("Δ EF<40 MAE vs baseline", True),
                   "fid_mae": ("EF fidelity MAE", True), "test_mae": ("Test MAE", True),
                   "vae_ssim": ("VAE SSIM", False), "auc": ("Real-vs-syn AUC", True),
                   "syn_mae": ("Synthetic-only test MAE", True), "d_syn_base": ("Δ synthetic-only MAE vs baseline", True)}


def compare_scales(small: pd.DataFrame, large: pd.DataFrame, metrics=("d_base_mae", "fid_mae", "d_base_eflt40"),
                   small_name="small", large_name="large") -> str:
    """Markdown: does the small scale order the variants the way the large scale does?"""
    import numpy as np
    import pandas as pd
    md = [f"# Scale comparison: {small_name} vs {large_name}", "",
          "Variants present in both summaries. Spearman ρ and Kendall τ measure rank agreement "
          "(1 = same order, 0 = unrelated, −1 = reversed). Sign agreement counts variants that land on the same "
          "side of the baseline at both scales. With few variants these statistics are noisy; read them "
          "alongside the table.", ""]
    for m in metrics:
        label, lower_better = COMPARE_METRICS.get(m, (m, True))
        a = small.set_index("variant")[m] if m in small else pd.Series(dtype=float)
        b = large.set_index("variant")[m] if m in large else pd.Series(dtype=float)
        both = pd.concat([a.rename("s"), b.rename("l")], axis=1, join="inner").drop(index=list(REFERENCES), errors="ignore")
        both = both.dropna()
        if both.empty:
            md += [f"## {label}", "", "No variants with this metric at both scales.", ""]
            continue
        sa, la = both.s.to_numpy(float), both.l.to_numpy(float)
        rank_s = both.s.rank(ascending=lower_better, method="min").astype(int)
        rank_l = both.l.rank(ascending=lower_better, method="min").astype(int)
        signed = m.startswith("d_")
        non_base = both.drop(index="baseline", errors="ignore")
        agree = (np.sign(non_base.s) == np.sign(non_base.l)) if signed else None
        k = min(3, len(both))
        top_s = set(rank_s.nsmallest(k).index)
        top_l = set(rank_l.nsmallest(k).index)
        md += [f"## {label}", "",
               _table(["Variant", small_name, f"rank ({small_name})", large_name, f"rank ({large_name})"]
                      + (["Same side of baseline"] if signed else []),
                      [[f"`{v}`", _fmt(both.loc[v, "s"], 3, signed), str(rank_s[v]), _fmt(both.loc[v, "l"], 3, signed),
                        str(rank_l[v])] + ([("–" if v == "baseline" else ("yes" if agree[v] else "no"))]
                                           if signed else [])
                       for v in both.sort_values("l", ascending=lower_better).index]), "",
               f"- Spearman ρ = {_fmt(_spearman(sa, la))}, Kendall τ = {_fmt(_kendall(sa, la))} (n = {len(both)})",
               f"- Top-{k} overlap: {len(top_s & top_l)}/{k} ({', '.join(sorted(top_s & top_l)) or 'none'})"]
        if signed and len(non_base):
            md.append(f"- Same side of baseline: {int(agree.sum())}/{len(non_base)}")
        md.append("")
    return "\n".join(md)
