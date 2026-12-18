"""Heart-rate / periodicity estimator: real rhythms are recovered, non-periodic videos are rejected."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import math

import numpy as np
import pytest

from echodiff.data import estimate_heart_rate

FPS, N = 20.0, 80          # a 4 s generated video
rng = np.random.default_rng(0)


def _rhythm(bpm, harmonic=0.0, noise=0.3):
    t = np.arange(N) / FPS
    w = 2 * np.pi * bpm / 60
    sig = np.sin(w * t) + harmonic * np.sin(2 * w * t + 1.0)
    return sig[:, None, None] * rng.normal(size=(32, 32)) + noise * rng.normal(size=(N, 32, 32))


@pytest.mark.parametrize("bpm", [50, 72, 90, 120, 150])
@pytest.mark.parametrize("harmonic", [0.0, 0.7])
def test_recovers_rhythm(bpm, harmonic):
    assert estimate_heart_rate(_rhythm(bpm, harmonic), FPS) == pytest.approx(bpm, rel=0.03)


def test_rhythm_on_top_of_drift():
    drift = np.linspace(0, 3, N)[:, None, None] * rng.normal(size=(32, 32))
    assert estimate_heart_rate(_rhythm(72) + drift, FPS) == pytest.approx(72, rel=0.03)


@pytest.mark.parametrize("kind", ["noise", "drift", "frozen"])
def test_rejects_non_periodic(kind):
    """The old estimator returned ~200 bpm for these, i.e. they passed a >= 3 cycle check."""
    passed = 0
    for _ in range(20):
        if kind == "noise":
            v = rng.normal(size=(N, 32, 32))
        elif kind == "drift":
            v = np.linspace(0, 1, N)[:, None, None] * rng.normal(size=(32, 32)) + 0.05 * rng.normal(size=(N, 32, 32))
        else:
            v = rng.normal(size=(32, 32))[None] + 0.02 * rng.normal(size=(N, 32, 32))
        hr = estimate_heart_rate(v, FPS)
        passed += (not math.isnan(hr)) and hr * N / FPS / 60 >= 3
    assert passed <= 1
