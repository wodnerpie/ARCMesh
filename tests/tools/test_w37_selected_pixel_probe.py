"""Analytic tests for the W37 selected-pixel probe pure helpers.

Covers plane table, systematic sampling, patch-straddle flag, the frozen
attribution taxonomy priority, the parity comparator, the probe binary
row/col packing, and the sRGB linear table against the production
formula values.
"""
from __future__ import annotations

import math
import struct
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[2] / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import w37_selected_pixel_probe as w37  # noqa: E402


def test_plane_depths_inclusive_inverse_uniform():
    depths = w37.plane_depths(1.6, 2.4, 11)
    assert depths[0] == pytest.approx(1.6)
    assert depths[-1] == pytest.approx(2.4)
    inv = [1.0 / d for d in depths]
    steps = [inv[i + 1] - inv[i] for i in range(len(inv) - 1)]
    assert all(abs(s - steps[0]) < 1e-15 for s in steps)
    assert depths == sorted(depths)
    # exact plane at z=2 for this table (k=6)
    assert depths[6] == pytest.approx(2.0)


def test_systematic_sample_deterministic_even():
    items = list(range(100))
    sample = w37.systematic_sample(items, 10)
    assert sample == [0, 10, 20, 30, 40, 50, 60, 70, 80, 90]
    assert w37.systematic_sample(items, 200) == items
    assert w37.systematic_sample(items, 100) == items
    assert len(set(w37.systematic_sample(list(range(313)), 160))) == 160


def test_patch_straddle_flag():
    full_smooth = [1.0] * 25
    assert w37.patch_straddle_flag(25, full_smooth, 0.024) is False
    assert w37.patch_straddle_flag(24, [1.0] * 24 + [None], 0.024) is True
    assert w37.patch_straddle_flag(25, [1.0] * 24 + [1.1], 0.024) is True
    assert w37.patch_straddle_flag(25, [1.0] * 24 + [1.01], 0.024) is False
    assert w37.patch_straddle_flag(0, [None] * 25, 0.024) is False


def _cat(**kw):
    base = dict(has_truth=True, truth_z=2.0, zmin=1.6, zmax=2.4, exact_support=2,
                exact_cost=0.5, winner_cost=0.6, nearest_cost=0.7, nearest_support=2,
                patch_straddle=False)
    base.update(kw)
    return w37.attribution_category(**base)


def test_attribution_priority_order():
    assert _cat(has_truth=False, truth_z=None) == "no_truth_on_ray"
    assert _cat(truth_z=9.0) == "truth_outside_search_range"
    assert _cat(truth_z=1.0) == "truth_outside_search_range"
    assert _cat(exact_support=0, exact_cost=None) == "no_support_at_truth_exact"
    assert _cat() == "discretization_exact_wins_nearest_loses"
    # nearest plane zero support also loses when exact wins
    assert _cat(nearest_support=0, nearest_cost=None) == "discretization_exact_wins_nearest_loses"
    assert _cat(exact_cost=0.6) == "exact_tie_with_winner"
    assert _cat(exact_cost=0.7, patch_straddle=True) == "patch_straddle_competing"
    assert _cat(exact_cost=0.7) == "competing_photometric_match"
    # no-truth beats every other flag; outside-range beats no-support
    assert _cat(has_truth=False, truth_z=None, exact_support=0, exact_cost=None) == "no_truth_on_ray"
    assert _cat(truth_z=9.0, exact_support=0, exact_cost=None) == "truth_outside_search_range"


def test_parity_ok_comparator():
    good = dict(probe_status=2, probe_plane=10, probe_support=2, probe_depth=2.9,
                probe_cost=0.1, probe_second=0.2, stored_valid=True, stored_plane=10,
                stored_support=2, stored_depth=2.9, stored_cost=0.1, stored_second=0.2)
    assert w37.parity_ok(**good) is True
    assert w37.parity_ok(**{**good, "probe_plane": 11}) is False
    assert w37.parity_ok(**{**good, "probe_support": 1}) is False
    assert w37.parity_ok(**{**good, "probe_cost": 0.1 + 1e-5}) is False
    assert w37.parity_ok(**{**good, "probe_status": 3}) is False
    invalid = dict(good, stored_valid=False, probe_status=1)
    assert w37.parity_ok(**invalid) is True
    assert w37.parity_ok(**{**invalid, "probe_status": 2}) is False


def test_probe_output_row_col_not_transposed(tmp_path):
    # C++ writes (refId, x=col, y=row, status, ...). Build one status=3
    # record with row=234, col=259 and require the parser to recover them.
    blob = bytearray(b"W37O")
    blob += struct.pack("<I", 1)
    blob += struct.pack("<I", 1)
    blob += struct.pack("<QII", 18, 259, 234)  # view, x=col, y=row
    blob += struct.pack("<B", 3)
    blob += struct.pack("<I", 0xFFFFFFFF)
    blob += struct.pack("<ddd", float("nan"), float("nan"), 0.0)
    blob += struct.pack("<I", 0)
    blob += struct.pack("<dd", 0.25, 0.001)
    blob += struct.pack("<I", 0)  # planeCount
    blob += struct.pack("<I", 0)  # nSrc
    blob += struct.pack("<B", 0)  # hasExact
    path = tmp_path / "out.bin"
    path.write_bytes(bytes(blob))
    (rec,) = w37.parse_probe_output(path)
    assert rec["view"] == 18 and rec["row"] == 234 and rec["col"] == 259
    assert rec["status"] == 3 and rec["planes"] == []


def test_undistort_roundtrip_and_raycast():
    import numpy as np

    params9 = [460.0, 460.0, 255.5, 255.5, 0.01883202779982588, 0.0, 0.0, 0.0, 0.0]
    xd, yd, *_ = w37._distort_eval(params9, 0.31, -0.22)
    und = w37.undistort_normalized(params9, xd, yd)
    assert und is not None
    assert und[0] == pytest.approx(0.31, abs=1e-9)
    assert und[1] == pytest.approx(-0.22, abs=1e-9)
    # identity camera at origin, one fronto triangle at z=2 covering axis
    cam_params = [100.0, 100.0, 50.0, 50.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    tris = np.array([[[-1.0, -1.0, 2.0], [2.0, -1.0, 2.0], [-1.0, 2.0, 2.0]]])
    R = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    t = [0.0, 0.0, 0.0]
    assert w37.raycast_truth_camz(tris, cam_params, R, t, 50, 50) == pytest.approx(2.0)
    assert w37.raycast_truth_camz(tris, cam_params, R, t, 99, 99) is None


def test_srgb_table_matches_production_formula():
    table = w37.srgb8_linear_table()
    assert table[0] == pytest.approx(0.0, abs=1e-12)
    assert table[10] == pytest.approx((10 / 255.0) / 12.92, rel=1e-6)
    v = 128 / 255.0
    assert table[128] == pytest.approx(((v + 0.055) / 1.055) ** 2.4, rel=1e-6)
    assert table[255] == pytest.approx(1.0, rel=1e-6)
    assert math.isfinite(float(table[200]))
