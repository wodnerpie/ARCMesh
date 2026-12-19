"""Analytic tests for the W38 boundary-aware patch probe pure helpers.

Covers the frozen candidate constants, the plane table against the
native inverse-depth formula, nearest-plane/local-step definitions,
systematic sampling, patch truth range/finite counts, the W38O binary
row/col packing, and the preregistered gate arithmetic (majority
recovery, control preservation, invented negatives, out-of-range
exclusion from the recovery denominator).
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

import w38_boundary_sweep_probe as w38  # noqa: E402


def test_frozen_candidate_constants_match_preregistration():
    # Values frozen in PREREGISTRATION.json before any W38 scoring.
    assert w38.TAU_STEP_RGB == 0.30
    assert w38.MIN_COMPONENT_SAMPLES == 5
    assert w38.MIN_COMPONENT_VARIANCE == 1e-4
    assert w38.PATCH_RADIUS == 2
    assert w38.PLANE_COUNT == 48
    assert w38.MIN_DEPTH == 1.55 and w38.MAX_DEPTH == 2.90
    assert w38.EVAL_SEEDS == {"analytic": 38101, "realistic": 38201}
    assert w38.DEV_SEEDS == {"analytic": 3801, "realistic": 3802}
    assert set(w38.STRATA_CAPS) == {
        "straddle_in_range", "straddle_out_of_range", "planar_control",
        "slanted_control", "texture_edge_control", "sphere_interior_control",
        "flat_negative", "no_truth_negative"}


def test_plane_depths_inclusive_inverse_uniform():
    depths = w38.plane_depths(w38.MIN_DEPTH, w38.MAX_DEPTH, w38.PLANE_COUNT)
    assert depths[0] == pytest.approx(w38.MIN_DEPTH)
    assert depths[-1] == pytest.approx(w38.MAX_DEPTH)
    assert depths == sorted(depths)
    inv = [1.0 / d for d in depths]
    steps = [inv[i + 1] - inv[i] for i in range(len(inv) - 1)]
    assert all(abs(s - steps[0]) < 1e-15 for s in steps)
    # exact midpoint depth of the W37-style small table
    small = w38.plane_depths(1.6, 2.4, 11)
    assert small[6] == pytest.approx(2.0)


def test_nearest_plane_and_local_step():
    depths = w38.plane_depths(1.6, 2.4, 11)
    assert w38.nearest_plane_index(depths, 2.0) == 6
    assert w38.nearest_plane_index(depths, 1.6) == 0
    assert w38.nearest_plane_index(depths, 9.9) == 10
    assert w38.local_plane_step(depths, 0) == pytest.approx(depths[1] - depths[0])
    assert w38.local_plane_step(depths, 10) == pytest.approx(depths[10] - depths[9])
    assert w38.local_plane_step(depths, 6) >= abs(depths[6] - depths[5])


def test_systematic_sample_deterministic_even():
    items = list(range(100))
    assert w38.systematic_sample(items, 10) == [0, 10, 20, 30, 40, 50, 60, 70, 80, 90]
    assert w38.systematic_sample(items, 100) == items
    assert len(set(w38.systematic_sample(list(range(313)), 160))) == 160


def test_patch_range_and_finite_counts():
    import numpy as np

    tz = np.full((w38.IMAGE_H, w38.IMAGE_W), 2.0)
    tz[50:60, 50:60] = 2.4
    tz[100, :] = np.nan
    prange, finite = w38.patch_range_and_finite(tz)
    assert prange[20, 20] == pytest.approx(0.0)
    assert finite[20, 20] == 25
    assert prange[55, 55] == pytest.approx(0.0)
    assert prange[50, 55] == pytest.approx(0.4, abs=1e-12)  # straddle edge
    assert finite[100, 100] == 20  # one NaN row inside the 5x5 patch
    assert prange[100, 100] == pytest.approx(0.0)


def test_probe_output_row_col_not_transposed(tmp_path):
    blob = bytearray(b"W38O")
    blob += struct.pack("<I", 1)
    blob += struct.pack("<I", 1)
    blob += struct.pack("<QII", 7, 200, 150)  # refId, x=col, y=row
    blob += struct.pack("<B", 2)
    blob += struct.pack("<IdddI", 3, 0.1, 0.2, 1.8, 2)
    blob += struct.pack("<B", 2)
    blob += struct.pack("<IdddI", 4, 0.15, 0.25, 1.9, 2)
    blob += struct.pack("<dd", 0.5, 0.01)
    blob += struct.pack("<I", 12)
    blob += struct.pack("<B", 0)
    blob += struct.pack("<d", 0.02)
    blob += struct.pack("<I", 1)
    blob += struct.pack("<ddIdI", 1.9, 0.15, 2, 0.15, 2)
    path = tmp_path / "out.bin"
    path.write_bytes(bytes(blob))
    (rec,) = w38.parse_probe_output(path)
    assert rec["row"] == 150 and rec["col"] == 200
    assert rec["base_plane"] == 3 and rec["cand_plane"] == 4
    assert rec["component_size"] == 12 and rec["used_fallback"] is False
    assert rec["planes"][0]["cand_cost"] == pytest.approx(0.15)


def _rec(fixture, stratum, truth, base_plane, cand_plane, depths,
         base_status=2, cand_status=2):
    return {"fixture": fixture, "stratum": stratum, "truth_z": truth,
            "base_status": base_status, "base_plane": base_plane,
            "base_depth": depths[base_plane] if base_status == 2 else 0.0,
            "cand_status": cand_status, "cand_plane": cand_plane,
            "cand_depth": depths[cand_plane] if cand_status == 2 else 0.0,
            "base_support": 2 if base_status == 2 else 0,
            "cand_support": 2 if cand_status == 2 else 0,
            "component_size": 12, "used_fallback": False}


def test_gate_arithmetic_recovery_preservation_and_negatives():
    depths = w38.plane_depths(w38.MIN_DEPTH, w38.MAX_DEPTH, w38.PLANE_COUNT)
    records = []
    # In-range straddle: truth at a known plane; baseline picks a far
    # plane (>1.5 steps away) for all 4; candidate recovers 3 of 4.
    for i in range(4):
        truth = depths[20]
        cand_plane = 20 if i < 3 else 30
        records.append(_rec("analytic-eval", "straddle_in_range", truth, 30, cand_plane, depths))
    # Out-of-range truth (below minDepth): excluded from recovery denominator
    # even though baseline is a "mistake" by the nearest-plane definition.
    records.append(_rec("analytic-eval", "straddle_out_of_range", 1.40, 15, 0, depths))
    # Controls: baseline correct at nearest plane; candidate preserves 19/20.
    for i in range(20):
        cand_plane = 24 if i < 19 else 40
        records.append(_rec("analytic-eval", "planar_control", depths[24], 24, cand_plane, depths))
    # Flat negative: both invalid -> no invention.
    records.append(_rec("analytic-eval", "flat_negative", depths[20], 0, 0, depths,
                        base_status=1, cand_status=1))
    gates = w38.compute_gates(records, depths)["gates"]
    assert gates["G1_per_fixture_straddle_mistakes"] == {"analytic-eval": 4}
    assert gates["G2_recovered"] == 3
    assert gates["G2_recovery_rate_pooled"] == pytest.approx(0.75)
    assert gates["G3_preserved"] == 19 and gates["G3_preservation_rate_pooled"] == pytest.approx(0.95)
    assert gates["new_errors_controls"] == 1
    assert gates["G4_invented_negatives"] == 0
    # Denominators are deliberately below G1 thresholds here.
    assert gates["pass"]["G1_denominators"] is False
    assert gates["verdict_if_G0_passes"] == "INCONCLUSIVE"
    assert math.isfinite(gates["out_of_range"]["cand_median_abs_depth_error"])


def test_gate_counts_invented_negative_as_failure():
    depths = w38.plane_depths(w38.MIN_DEPTH, w38.MAX_DEPTH, w38.PLANE_COUNT)
    records = [_rec("analytic-eval", "no_truth_negative", None, 0, 5, depths,
                    base_status=1, cand_status=2)]
    gates = w38.compute_gates(records, depths)["gates"]
    assert gates["G4_invented_negatives"] == 1
    assert gates["pass"]["G4_no_invented_negatives"] is False


def test_gate_inherited_valid_negative_is_not_a_new_invention():
    # AMENDMENT-v2 G4: candidate valid where baseline was already valid
    # is inherited (reported absolute), not a new candidate invention.
    depths = w38.plane_depths(w38.MIN_DEPTH, w38.MAX_DEPTH, w38.PLANE_COUNT)
    records = [_rec("analytic-eval", "no_truth_negative", None, 3, 3, depths,
                    base_status=2, cand_status=2)]
    gates = w38.compute_gates(records, depths)["gates"]
    assert gates["G4_invented_negatives"] == 0
    assert gates["negatives_cand_valid_absolute"] == 1
    assert gates["pass"]["G4_no_invented_negatives"] is True
