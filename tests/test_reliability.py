"""Write-error hardening and the VAE reconstruction check."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import pytest
import torch

import echodiff.utils as utils
from echodiff.ablation import Site, build_plan, load_spec, render_script, select_variants, write_plan
from echodiff.data import ClipDataset
from echodiff.utils import Logger, load_checkpoint, retry, save_checkpoint, write_json

CONFIG = (ROOT / "configs" / "default.yaml").as_posix()


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_retry_recovers_from_passing_write_errors(monkeypatch):
    monkeypatch.setattr(utils.time, "sleep", lambda s: None)
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise OSError("Input/output error")
        return "ok"

    assert retry(flaky, "x") == "ok" and len(calls) == 3
    with pytest.raises(OSError):
        retry(lambda: (_ for _ in ()).throw(OSError("still failing")), "x", attempts=2)
    with pytest.raises(ValueError):                      # other errors are not retried
        retry(lambda: (_ for _ in ()).throw(ValueError("bug")), "x")


def test_save_checkpoint_retries_and_keeps_the_previous_file(tmp_path, monkeypatch):
    monkeypatch.setattr(utils.time, "sleep", lambda s: None)
    path = tmp_path / "model.pt"
    save_checkpoint(path, step=1)
    real_save, fails = torch.save, [2]

    def flaky_save(obj, f):
        if fails[0]:
            fails[0] -= 1
            Path(f).write_bytes(b"partial")               # a half-written temporary file
            raise RuntimeError("unexpected pos 17715264 vs 17715152")
        real_save(obj, f)

    monkeypatch.setattr(utils.torch, "save", flaky_save)
    save_checkpoint(path, step=2)
    assert load_checkpoint(path)["step"] == 2 and not path.with_suffix(".tmp").exists()
    fails[0] = 99
    with pytest.raises(RuntimeError):
        save_checkpoint(path, step=3)
    assert load_checkpoint(path)["step"] == 2 and not path.with_suffix(".tmp").exists()


def test_write_json_is_atomic(tmp_path):
    write_json(tmp_path / "m.json", {"a": 1})
    assert json.loads((tmp_path / "m.json").read_text()) == {"a": 1} and not list(tmp_path.glob("*.tmp"))


def test_logger_survives_a_failed_write(tmp_path, capsys):
    log = Logger(tmp_path)
    log.path = tmp_path / "missing_dir" / "log.jsonl"      # writing there fails
    log.log(5, loss=0.5)
    assert "warning: could not append" in capsys.readouterr().out


def test_job_scripts_do_not_fail_on_log_writes(tmp_path):
    site = Site(output_root=(tmp_path / "out").as_posix(), repo=ROOT.as_posix(), data_root="/d")
    spec = load_spec(ROOT / "ablation" / "studies.yaml")
    plan = build_plan(spec, "small", select_variants(spec, names=["blk_rope"]), site, CONFIG)
    script = render_script(next(iter(plan.jobs.values())), site, "small")
    timed = [line for line in script.splitlines() if "timing.log" in line]
    assert timed and all(line.endswith("|| true") for line in timed)
    assert 'touch "$OUT/DONE"' in script and 'touch "$OUT/DONE" ||' not in script     # DONE must still succeed
    ok = subprocess.run(["bash", "-c", 'set -euo pipefail; OUT=/nonexistent/dir; T0=0; '
                         '{ echo "x 1" >> "$OUT/timing.log"; } 2>/dev/null || true; echo survived'],
                        capture_output=True, text=True)
    assert ok.returncode == 0 and "survived" in ok.stdout


def _small_plan(tmp_path):
    site = Site(output_root=(tmp_path / "out").as_posix(), repo=ROOT.as_posix(), data_root="/d")
    spec = load_spec(ROOT / "ablation" / "studies.yaml")
    plan = build_plan(spec, "small", select_variants(spec, names=["blk_rope", "loss_fan"]), site, CONFIG,
                      synthetic_only=True)
    write_plan(plan)
    return site, plan


def test_vae_recon_check_plans_one_job_per_vae(tmp_path, monkeypatch):
    check = _load_script("vae_recon_check")
    site, plan = _small_plan(tmp_path)
    args = type("A", (), dict(site=None, scale="small", variants="baseline,blk_rope,loss_fan", hours=2.5,
                              studies=(ROOT / "ablation" / "studies.yaml").as_posix(), config=CONFIG))()
    checks, _ = check.plan_checks(args, site)
    assert len(checks) == 2                                   # blk_rope shares the baseline's VAE
    base = next(c for c in checks.values() if "baseline" in c["variants"])
    assert base["variants"] == ["baseline", "blk_rope"]
    script = render_script(base["job"], site, "small")
    assert script.count("scripts/train_ef_regressor.py") == 6 and script.count("--no-real") == 6
    assert script.count("--synthetic-subset 1000") == 3 and "scripts/reconstruct_dataset.py" in script
    assert "regressor.steps=4500" in script and f"{Path(plan.runs['baseline']['runs']['0']['vae']).as_posix()}/vae.pt" in script


def test_vae_recon_report_splits_the_gap(tmp_path, capsys, monkeypatch):
    check = _load_script("vae_recon_check")
    site, plan = _small_plan(tmp_path)

    def metrics(d, run, maes):
        for r, m in enumerate(maes):
            write_json(Path(d) / f"{run}_seed{r}" / "metrics.json",
                       {"test": {"mae": m, "by_ef": {"EF<40": {"mae": m + 5, "bias": 3.0}}}})

    args = type("A", (), dict(site=None, scale="small", variants="baseline", hours=2.5,
                              studies=(ROOT / "ablation" / "studies.yaml").as_posix(), config=CONFIG))()
    checks, _ = check.plan_checks(args, site)
    d = next(iter(checks.values()))["dir"]
    metrics(plan.meta["real"], "run", [4.2, 4.3, 4.25])
    metrics(plan.meta["real_subset"], "run", [5.6, 5.7, 5.65])
    metrics(d, "full", [4.4, 4.5, 4.45])
    metrics(d, "subset", [5.9, 6.0, 5.95])
    metrics(plan.runs["baseline"]["runs"]["0"]["syn_only"], "run", [6.6, 6.7, 6.65])
    monkeypatch.setattr(check.Site, "load", staticmethod(lambda path: site))   # report loads the site itself
    check.cmd_report(args)
    out = capsys.readouterr().out
    assert "| VAE reconstructions, all TRAIN | 4.45 | +0.20 ± 0.00 |" in out
    assert "| `baseline` | +0.30 | +0.70 | +1.00 |" in out
    assert "| real, 1,000 (reference) |" in out and "between 1,000 real and 1,000 generated" in out
    # the subset labels follow the plan's sample size (5000 at the large scale), as the subset itself does
    plan_file = Path(site.output_root) / "small" / "plan.json"
    meta = json.loads(plan_file.read_text())
    meta["sample"]["n"] = 5000
    plan_file.write_text(json.dumps(meta))
    check.cmd_report(args)
    out = capsys.readouterr().out
    assert "| VAE reconstructions, same 5,000 |" in out and "between 5,000 real and 5,000 generated" in out
    assert "1,000" not in out


def test_reconstruct_dataset_end_to_end(tmp_path):
    """Fake EchoNet -> tiny random VAE -> reconstructed dataset; the subset draw matches the real one."""
    from tests.make_fake_echonet import make
    from echodiff.vae import VAE

    data = tmp_path / "data"
    make(data, n_videos=12, n_frames=60, fps=25.0)
    fl = pd.read_csv(data / "FileList.csv")
    fl.loc[[1, 4], "NumberOfFrames"] = 20                  # two videos shorter than a 2 s clip: both loaders drop them
    fl.to_csv(data / "FileList.csv", index=False)
    vae = VAE(in_ch=1, ch=8, ch_mult=(1, 2, 2), num_res=1, z_ch=4)
    save_checkpoint(tmp_path / "vae.pt", config=vae.config, model=vae.state_dict(), step=0)
    out = tmp_path / "recon"
    cmd = [sys.executable, str(ROOT / "scripts" / "reconstruct_dataset.py"), "--vae", str(tmp_path / "vae.pt"),
           "--out", str(out), "--config", str(ROOT / "configs" / "tiny.yaml"),
           "--set", f"data.root={data}", "data.cache_dir=null", "data.metadata=null", f"output_dir={tmp_path}"]
    first = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    assert first.returncode == 0, first.stderr
    rec = pd.read_csv(out / "FileList.csv")
    assert list(rec.FileName) == list(fl[fl.Split == "TRAIN"].FileName)
    assert (rec.ReconFrames == 60).all() and list(rec.NumberOfFrames) == list(fl[fl.Split == "TRAIN"].NumberOfFrames)
    again = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)      # resumes: nothing left to do
    assert again.returncode == 0 and "(0 reconstructed in this run" in again.stdout
    kw = dict(num_frames=8, clip_seconds=2.0, image_size=112, verbose=False)
    real, recon = ClipDataset(data, "TRAIN", **kw), ClipDataset(out, "ALL", **kw)
    assert len(real) == len(recon) == 6
    pick = lambda d: list(d.df.sample(n=4, random_state=0).FileName)       # noqa: E731  (the --*-subset draw)
    assert pick(real) == pick(recon)
