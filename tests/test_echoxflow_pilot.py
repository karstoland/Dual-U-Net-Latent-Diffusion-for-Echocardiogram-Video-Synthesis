"""Offline parts of scripts/echoxflow_pilot.py (no EchoXFlow toolkit or download needed)."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("echoxflow_pilot", ROOT / "scripts" / "echoxflow_pilot.py")
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)


def half_ellipse(a, length, n=60):
    th = np.linspace(-np.pi / 2, np.pi / 2, n)              # one side of the annulus, round the apex, to the other
    return np.stack([a * np.sin(th), length * np.cos(th)], 1)


def test_area_length_ef_matches_a_half_ellipsoid():
    # area-length is exact for a prolate half-ellipsoid: V = 2/3 pi a^2 L
    contours = np.stack([half_ellipse(2, 8), half_ellipse(1.7, 7.5), half_ellipse(1.4, 7)])
    assert pilot.ef_from_contours(contours) == pytest.approx(100 * (1 - 1.4 ** 2 * 7 / (2 ** 2 * 8)), abs=0.05)
    assert np.isnan(pilot.ef_from_contours(contours[:1]))


def test_endocardium_is_the_first_point_of_each_row():
    ed, es = half_ellipse(2, 8, 40), half_ellipse(1.4, 7, 40)
    # 5 points per row across the wall, endocardium first: build the wall by scaling outwards
    wall = lambda c: np.stack([c * (1 + 0.05 * k) for k in range(5)], axis=1).reshape(-1, 2)   # noqa: E731
    points = np.stack([wall(ed), wall(es)])                     # [T, rows * 5, 2]
    endo = pilot.endocardium(points)
    assert endo.shape == (2, 40, 2) and np.allclose(endo[0], ed)
    assert pilot.ef_from_contours(endo) == pytest.approx(100 * (1 - 1.4 ** 2 * 7 / (2 ** 2 * 8)), abs=0.1)
    assert pilot.endocardium(points[:, :-1]) is None


def test_biplane_matches_single_plane_for_a_body_of_revolution():
    a4c = np.stack([half_ellipse(2, 8), half_ellipse(1.4, 7), half_ellipse(1.7, 7.5)])
    expected = 100 * (1 - 1.4 ** 2 * 7 / (2 ** 2 * 8))
    assert pilot.biplane_ef(a4c, a4c.copy()) == pytest.approx(expected, abs=0.05)
    assert pilot.biplane_ef(a4c, a4c * np.array([1.2, 1.0])) == pytest.approx(expected, abs=0.05)   # wider A2C
    b = pilot.biplane_phases(a4c, a4c.copy())               # ED: frame 0 (largest area), ES: frame 1 (smallest)
    assert b["edv"] == pytest.approx(2 / 3 * np.pi * 2 ** 2 * 8, rel=0.01)         # half-ellipsoid: 2/3 pi a^2 L
    assert b["esv"] == pytest.approx(2 / 3 * np.pi * 1.4 ** 2 * 7, rel=0.01)
    assert (b["a4c_len_ed"], b["a4c_len_es"]) == pytest.approx((8, 7), rel=1e-3)
    # an exam's EF: the median of its biplane analyses, single-plane ones only when it has no biplane one
    rows = [{"exam_id": "e1", "method": "single-plane A4C area-length", "ef": 50.0},
            {"exam_id": "e1", "method": "biplane area-length", "ef": 60.0},
            {"exam_id": "e1", "method": "biplane area-length", "ef": 64.0},
            {"exam_id": "e2", "method": "single-plane A4C area-length", "ef": 40.0},
            {"exam_id": "e3", "method": "", "ef": float("nan")}]
    assert pilot.exam_efs_from(rows) == {"e1": (62.0, "biplane area-length (2 analysis)"),
                                         "e2": (40.0, "single-plane A4C area-length (1 analysis)")}
    assert list(pilot.ef_table(rows).used) == [False, True, True, True, False]


def test_sector_crop_pad_resize():
    frames = np.random.default_rng(0).integers(1, 255, (3, 200, 300), dtype=np.uint8)
    mask = np.zeros((200, 300), bool)
    mask[20:180, 130:210] = True                               # 160 deep, 80 wide, apex column ~170
    frames[:, ~mask] = 0                                       # outside the sector is black, as after scan conversion
    out = pilot.to_echonet_frames(frames, mask, depth_fraction=1.0)
    assert out.shape == (3, 112, 112) and out.dtype == np.uint8
    assert out[:, :, :20].max() == 0 and out[:, :, -20:].max() == 0      # a 160-px square centred on the apex
    assert pilot.to_echonet_frames(frames, mask, depth_fraction=0.5).min() > 0    # inside the sector only


def test_a4c_needs_both_classifiers(tmp_path):
    pd.DataFrame({"exam_id": ["e1", "e1", "e2", "e3"], "recording_id": ["r1", "r2", "r3", "r4"],
                  "skip_reason": [None, None, "too_short", None], "echoprime_top1": ["A4C", "A4C", "A4C", "PLAX"],
                  "echofine_top1": ["a4ch-full", "a2ch-full", "a4ch-lv", "plax-full"]}).to_csv(tmp_path / pilot.VIEW_CSV,
                                                                                         index=False)
    assert list(pilot.a4c_table(tmp_path).recording_id) == ["r1"]
