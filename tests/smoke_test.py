"""End-to-end smoke test: every stage runs for a few steps on a fake dataset (CPU is fine).

    python tests/smoke_test.py

Takes a few minutes on CPU. Checks that the pipeline is wired correctly, not
that the models learn anything.
"""
import shutil
import tempfile
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests.make_fake_echonet import make  # noqa: E402

def run(cfg, script, *extra):
    cmd = [sys.executable, str(ROOT / "scripts" / script), "--config", str(cfg), *extra]
    print("\n$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def exercise(work):
    # A private copy prevents project-local YAML overrides and stale checkpoints.
    cfg = work / "tiny.yaml"
    shutil.copyfile(ROOT / "configs" / "tiny.yaml", cfg)
    data = (work / "fake_echonet").as_posix()
    cache = (work / "cache").as_posix()
    settings = [f"data.root={data}", f"data.cache_dir={cache}", f"data.metadata={cache}/metadata.csv",
                f"output_dir={(work / 'runs').as_posix()}"]
    make(data)
    subprocess.run([sys.executable, str(ROOT / "scripts" / "preprocess.py"), "--root", data,
                    "--cache-dir", cache, "--workers", "2"], check=True, cwd=ROOT)
    run(cfg, "train_vae.py", "--set", *settings)
    run(cfg, "train_image_unet.py", "--set", *settings)
    run(cfg, "train_video_unet.py", "--set", *settings)
    run(cfg, "sample.py", "--out", "v1", "--n", "4", "--batch-size", "2", "--set", *settings)
    run(cfg, "train_ef_regressor.py", "--run-name", "real_only", "--set", *settings)
    run(cfg, "train_ef_regressor.py", "--run-name", "real_plus_syn", "--synthetic", "v1",
        "--set", *settings)
    run(cfg, "train_ef_regressor.py", "--run-name", "syn_only", "--synthetic", "v1", "--no-real",
        "--set", *settings)
    run(cfg, "train_ef_regressor.py", "--run-name", "real_subset", "--real-subset", "4", "--set", *settings)
    run(cfg, "evaluate_synthetic.py", "--synthetic", "v1", "--set", *settings)             # default regressor path
    run(cfg, "real_vs_synthetic.py", "--synthetic", "v1", "--set", *settings)
    run(cfg, "real_vs_synthetic.py", "--synthetic", "v1", "--augment", "--set", *settings)
    print("\nSMOKE TEST PASSED")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="echo-test-") as folder:
        exercise(Path(folder))
