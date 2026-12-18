"""scripts/review_low_ef.py end to end on fake data (random tiny VAE and regressor)."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import pandas as pd

from echodiff.regressor import make_regressor
from echodiff.utils import save_checkpoint
from echodiff.vae import VAE
from tests.make_fake_echonet import make


def test_review_low_ef(tmp_path):
    real = make(tmp_path / "real", n_videos=12, n_frames=120, fps=50.0, seed=0)
    syn = make(tmp_path / "syn", n_videos=10, n_frames=80, fps=20.0, seed=1)        # a "generated" set at 20 fps
    vae = VAE(in_ch=1, ch=8, ch_mult=(1, 2, 2), num_res=1, z_ch=4, mask_head=True)
    vae.decoder.mask_head[-1].bias.data.fill_(0.0)          # untrained: make the "LV" cover part of the image
    save_checkpoint(tmp_path / "vae.pt", config=vae.config, model=vae.state_dict(), step=0)
    reg = make_regressor(pretrained=False)
    save_checkpoint(tmp_path / "best.pt", model=reg.state_dict(), step=0,
                    regressor_cfg={"num_frames": 8, "clip_seconds": 2.0})
    out = tmp_path / "review"
    cmd = [sys.executable, str(ROOT / "scripts" / "review_low_ef.py"), "--real-root", str(real), "--vae",
           str(tmp_path / "vae.pt"), "--regressor", str(tmp_path / "best.pt"), "--synthetic", f"fake_g0={syn}",
           "--out", str(out), "--ef-min", "0", "--ef-max", "100", "--n", "5", "--pool", "6", "--grid-seconds", "1"]
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    assert res.returncode == 0, res.stderr[-3000:]
    for name in ("grid_real.avi", "grid_fake_g0.avi", "sheet_real.png", "sheet_fake_g0.png", "nearest_fake_g0.png",
                 "videos.csv", "summary.md", "summary.json"):
        assert (out / name).exists(), name
    df = pd.read_csv(out / "videos.csv")
    assert set(df.group) == {"real", "fake_g0"} and (df.group == "real").sum() == 5
    assert df.fac.between(0, 1).all() and df.nn_feat_dist.notna().all()
    assert not (df[df.group == "real"].FileName == df[df.group == "real"].nn_app_file).any()   # never itself
    cap = cv2.VideoCapture(str(out / "grid_fake_g0.avi"))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 20 and int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == 5 * 224
    cap.release()
    assert [t["group"] for t in json.loads((out / "summary.json").read_text())] == ["real", "fake_g0"]
    assert "| real | 5 |" in (out / "summary.md").read_text(encoding="utf-8")
