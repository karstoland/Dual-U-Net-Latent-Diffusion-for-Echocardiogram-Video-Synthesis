"""Config loading (local.yaml, output_dir) and the regressor evaluation helpers."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import itertools

import numpy as np
import torch

from echodiff.regressor import augment, metrics_by_ef, roc_auc
from echodiff.utils import load_config, synthetic_path


def _write(path, text):
    path.write_text(text, encoding="utf-8")
    return path


def test_config_output_dir_and_local_override(tmp_path):
    cfg_path = _write(tmp_path / "main.yaml", 'output_dir: runs\nvae: {out: "{output_dir}/vae", lr: 1}\n'
                                              'data: {root: data, cache_dir: null}\n')
    cfg = load_config(cfg_path)
    assert cfg["vae"]["out"] == "runs/vae"
    _write(tmp_path / "local.yaml", "output_dir: D:/out\ndata: {cache_dir: D:/cache}\n")
    cfg = load_config(cfg_path)
    assert cfg["vae"]["out"] == "D:/out/vae" and cfg["data"] == {"root": "data", "cache_dir": "D:/cache"}
    cfg = load_config(cfg_path, ["output_dir=/tmp/x", "vae.lr=2e-4"])       # --set beats local.yaml
    assert cfg["vae"]["out"] == "/tmp/x/vae" and cfg["vae"]["lr"] == 2e-4
    assert load_config(cfg_path, use_local=False)["vae"]["out"] == "runs/vae"


def test_synthetic_path():
    cfg = {"output_dir": "/out"}
    assert synthetic_path(cfg, "v1") == Path("/out/synthetic/v1")
    assert synthetic_path(cfg, "data/v1") == Path("data/v1")
    assert synthetic_path(cfg, "/abs/v1") == Path("/abs/v1")


def test_roc_auc_matches_pairwise_definition():
    rng = np.random.default_rng(0)
    s = np.round(rng.normal(size=40), 1)                      # rounding creates ties
    y = rng.random(40) < 0.4
    pairs = [(a > b) + 0.5 * (a == b) for a, b in itertools.product(s[y], s[~y])]
    assert abs(roc_auc(s, y) - np.mean(pairs)) < 1e-12
    assert roc_auc([0.1, 0.9], [0, 1]) == 1.0 and roc_auc([0.9, 0.1], [0, 1]) == 0.0


def test_metrics_by_ef():
    pred = {0: 30.0, 1: 50.0, 2: 60.0, 3: 80.0}
    m = metrics_by_ef(pred, [35.0, 45.0, 60.0, 75.0])
    assert list(m) == ["EF<40", "40-55", "55-70", "EF>=70"]
    assert m["EF<40"] == {"n": 1, "mae": 5.0, "bias": -5.0} and m["EF>=70"]["bias"] == 5.0


def test_augment():
    v = torch.rand(3, 4, 1, 16, 16) * 2 - 1
    assert torch.equal(augment(v), v)                        # all parameters 0 -> unchanged
    a = augment(v, noise_std=0.1, gain=0.2, blur_prob=1.0)
    assert a.shape == v.shape and a.min() >= -1 and a.max() <= 1 and not torch.allclose(a, v)
