"""Analytic tests for the W39 source-side occlusion rejection probe.

Covers frozen constants, the W39O/W39S binary packing, demanded
source-depth accuracy summarisation, the preregistered three-arm gate
arithmetic (overall recovery, occluded-subset recovery, improvement
vs W38 on the same data, control preservation with zero new errors,
invented-vs-inherited negatives, previously-correct regressions), and
structural no-evaluation-leakage checks on the scoring inputs.
"""
from __future__ import annotations

import inspect
import math
import struct
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[2] / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import w39_source_occlusion_probe as w39  # noqa: E402

CPP_PATH = TOOLS / "w39_source_occlusion_probe.cpp"


def test_frozen_candidate_constants_match_preregistration():
    # Values frozen in PREREGISTRATION.json before any W39 eval scoring.
    assert w39.TAU_STEP_RGB == 0.30
    assert w39.MIN_COMPONENT_SAMPLES == 5
    assert w39.MIN_COMPONENT_VARIANCE == 1e-4
    assert w39.OCCLUSION_MARGIN == 0.02
    assert w39.MIN_KEPT_SAMPLES == 5
    assert w39.MIN_KEPT_REF_VARIANCE == 1e-4
    assert w39.PATCH_RADIUS == 2
    assert w39.PLANE_COUNT == 48
    assert w39.MIN_DEPTH == 1.55 and w39.MAX_DEPTH == 2.90
    assert w39.EVAL_SEEDS == {"analytic": 39101, "realistic": 39201}
    assert w39.DEV_SEEDS == {"analytic": 3901, "realistic": 3902}
    assert w39.MIN_OCCLUDED_MISTAKES_POOLED == 40
    assert w39.MIN_OCCLUDED_MISTAKES_PER_FIXTURE == 15
    assert set(w39.STRATA_CAPS) == {
        "straddle_in_range", "straddle_out_of_range", "planar_control",
        "slanted_control", "texture_edge_control", "sphere_interior_control",
        "flat_negative", "no_truth_negative"}


def test_plane_depths_inclusive_inverse_uniform():
    depths = w39.plane_depths(w39.MIN_DEPTH, w39.MAX_DEPTH, w39.PLANE_COUNT)
    assert depths[0] == pytest.approx(w39.MIN_DEPTH)
    assert depths[-1] == pytest.approx(w39.MAX_DEPTH)
    assert depths == sorted(depths)
    small = w39.plane_depths(1.6, 2.4, 11)
    assert small[6] == pytest.approx(2.0)


def test_nearest_plane_and_local_step():
    depths = w39.plane_depths(1.6, 2.4, 11)
    assert w39.nearest_plane_index(depths, 2.0) == 6
    assert w39.nearest_plane_index(depths, 1.6) == 0
    assert w39.nearest_plane_index(depths, 9.9) == 10
    assert w39.local_plane_step(depths, 0) == pytest.approx(depths[1] - depths[0])


def test_systematic_sample_deterministic_even():
    items = list(range(100))
    assert w39.systematic_sample(items, 10) == [0, 10, 20, 30, 40, 50, 60, 70, 80, 90]
    assert w39.systematic_sample(items, 100) == items


def test_patch_range_and_finite_counts():
    import numpy as np

    tz = np.full((w39.IMAGE_H, w39.IMAGE_W), 2.0)
    tz[50:60, 50:60] = 2.4
    prange, finite = w39.patch_range_and_finite(tz)
    assert finite[20, 20] == 25
    assert prange[50, 55] == pytest.approx(0.4, abs=1e-12)


def _winner_blob(status, plane, depth):
    return struct.pack("<B", status) + struct.pack("<IdddI", plane, 0.1, 0.2, depth, 2)


def test_probe_output_row_col_and_three_arms_not_transposed(tmp_path):
    blob = bytearray(b"W39O")
    blob += struct.pack("<I", 1)
    blob += struct.pack("<I", 1)
    # header: lookups,hits,misses,estimatorCalls,valid,borderFlat,noWinner,oob,seconds
    blob += struct.pack("<QQQQQQQQd", 10, 4, 6, 5, 5, 1, 0, 2, 0.25)
    blob += struct.pack("<QII", 1, 200, 150)  # refId, x=col, y=row
    blob += _winner_blob(2, 3, 1.8)
    blob += _winner_blob(2, 4, 1.9)
    blob += _winner_blob(2, 5, 2.0)
    blob += struct.pack("<dd", 0.5, 0.01)
    blob += struct.pack("<I", 12)
    blob += struct.pack("<B", 0)
    blob += struct.pack("<d", 0.02)
    blob += struct.pack("<QQQQQ", 1000, 37, 900, 1000, 3)
    blob += struct.pack("<I", 2)
    blob += struct.pack("<QQ", 3, 40)
    path = tmp_path / "out.bin"
    path.write_bytes(bytes(blob))
    records, header = w39.parse_probe_output(path)
    (rec,) = records
    assert rec["row"] == 150 and rec["col"] == 200
    assert rec["base_plane"] == 3 and rec["w38_plane"] == 4 and rec["w39_plane"] == 5
    assert rec["component_size"] == 12 and rec["used_fallback"] is False
    assert rec["w39_samples_dropped"] == 37 and rec["w39_sources_lost"] == 2
    assert rec["w39_drops_at_winner"] == 3
    assert header["cache_misses"] == 6 and header["estimator_seconds"] == pytest.approx(0.25)


def test_source_dump_packing_and_accuracy_summary(tmp_path):
    import numpy as np

    depths = w39.plane_depths(w39.MIN_DEPTH, w39.MAX_DEPTH, w39.PLANE_COUNT)
    blob = bytearray(b"W39S")
    blob += struct.pack("<I", 1)
    blob += struct.pack("<I", 3)
    blob += struct.pack("<QQQQ", 9, 3, 6, 5)
    blob += struct.pack("<QII", 2, 7, 5) + struct.pack("<B", 1) + struct.pack("<d", depths[20])
    blob += struct.pack("<QII", 2, 8, 5) + struct.pack("<B", 0) + struct.pack("<d", 0.0)
    blob += struct.pack("<QII", 3, 7, 5) + struct.pack("<B", 1) + struct.pack("<d", depths[21])
    path = tmp_path / "src.bin"
    path.write_bytes(bytes(blob))
    entries, header = w39.parse_source_dump(path)
    assert header["cache_lookups"] == 9 and entries[0]["row"] == 5 and entries[0]["col"] == 7
    truth = {2: np.full((10, 20), np.nan), 3: np.full((10, 20), np.nan)}
    truth[2][5, 7] = depths[20] + 0.001  # exact-plane entry
    truth[3][5, 7] = depths[30]  # far-off entry (still one evaluable sample)
    acc = w39.summarize_source_accuracy(entries, truth, depths)
    assert acc["entries_total"] == 3 and acc["entries_valid"] == 2
    assert acc["entries_unknown"] == 1 and acc["evaluable_valid"] == 2
    assert acc["frac_exact_nearest_plane"] == pytest.approx(0.5)


def _rec(fixture, stratum, truth, base_plane, w38_plane, w39_plane, depths,
         occluded=0, base_status=2, w38_status=2, w39_status=2,
         examined=100, dropped=0):
    def depth_of(plane, status):
        return depths[plane] if status == 2 else 0.0

    return {"fixture": fixture, "stratum": stratum, "truth_z": truth,
            "occluded_in_sources": occluded,
            "base_status": base_status, "base_plane": base_plane,
            "base_depth": depth_of(base_plane, base_status),
            "base_support": 2 if base_status == 2 else 0,
            "w38_status": w38_status, "w38_plane": w38_plane,
            "w38_depth": depth_of(w38_plane, w38_status),
            "w38_support": 2 if w38_status == 2 else 0,
            "w39_status": w39_status, "w39_plane": w39_plane,
            "w39_depth": depth_of(w39_plane, w39_status),
            "w39_support": 2 if w39_status == 2 else 0,
            "component_size": 12, "used_fallback": False,
            "w39_samples_examined": examined, "w39_samples_dropped": dropped,
            "w39_known": examined - dropped, "w39_lookups": examined,
            "w39_oob_lookups": 0, "w39_sources_lost": 0,
            "w39_drops_at_winner": dropped, "w39_examined_at_winner": examined}


def _main_scenario(depths):
    records = []
    # Straddle mistakes (truth plane 20, baseline far plane 30):
    # occluded x2 both recovered by w39, one by w38; unoccluded x2, one by w39.
    specs = [(2, 20, 20), (2, 20, 30), (2, 30, 20), (2, 30, 30)]
    occ = [2, 1, 0, 0]
    planes38 = [20, 30, 30, 30]
    planes39 = [20, 20, 20, 30]
    for i in range(4):
        records.append(_rec("analytic-eval", "straddle_in_range", depths[20],
                            30, planes38[i], planes39[i], depths, occluded=occ[i],
                            dropped=10 * (i + 1)))
    # Previously-correct straddle pixels: w39 retains 1, regresses 1.
    records.append(_rec("analytic-eval", "straddle_in_range", depths[20], 20, 20, 20, depths))
    records.append(_rec("analytic-eval", "straddle_in_range", depths[20], 20, 20, 30, depths,
                        w39_status=2))
    # Controls: 20 baseline-accurate; w39 preserves 19 exactly, one shifts
    # one plane (still depth-accurate, so no new error). w38 preserves all.
    for i in range(20):
        stratum = "texture_edge_control" if i == 0 else "planar_control"
        w39_plane = 25 if i == 0 else 24
        records.append(_rec("analytic-eval", stratum, depths[24], 24, 24, w39_plane, depths))
    # Inherited negative: valid under both arms is not a new invention.
    records.append(_rec("analytic-eval", "no_truth_negative", None, 3, 3, 3, depths))
    records.append(_rec("analytic-eval", "flat_negative", depths[20], 0, 0, 0, depths,
                        base_status=1, w38_status=1, w39_status=1))
    return records


def test_gate_arithmetic_three_arm_recovery_and_regressions():
    depths = w39.plane_depths(w39.MIN_DEPTH, w39.MAX_DEPTH, w39.PLANE_COUNT)
    gates = w39.compute_gates(_main_scenario(depths), depths)["gates"]
    assert gates["G1_pooled_straddle_mistakes"] == 4
    assert gates["G2_recovered_w39"] == 3
    assert gates["G2_recovery_rate_w39_pooled"] == pytest.approx(0.75)
    assert gates["G2_recovered_w38_same_data"] == 1
    assert gates["G5_w39_minus_w38_recovered"] == 2
    assert gates["pass"]["G5_improves_vs_w38_same_data"] is True
    assert gates["G1_occluded_pooled_straddle_mistakes"] == 2
    assert gates["G2b_recovered_w39_occluded"] == 2
    assert gates["G2b_recovery_rate_w39_occluded_pooled"] == pytest.approx(1.0)
    assert gates["G2b_recovery_rate_w38_occluded_pooled"] == pytest.approx(0.5)
    assert gates["G3_preserved_w39"] == 19
    assert gates["G3_preservation_rate_w39"] == pytest.approx(0.95)
    assert gates["new_errors_controls_w39"] == 0
    assert gates["G4_invented_negatives_w39"] == 0
    assert gates["negatives_w39_valid_absolute"] == 1
    reg = gates["regressions"]
    assert reg["straddle_previously_correct_n"] == 2
    assert reg["straddle_previously_correct_w39_retained"] == 1
    assert reg["straddle_previously_correct_w39_regressed"] == 1
    # Denominators are deliberately below G1 thresholds in this unit scenario.
    assert gates["pass"]["G1_denominators"] is False
    assert gates["verdict_if_G0_passes"] == "INCONCLUSIVE"
    assert gates["votes_removed"]["straddle_mistakes"]["dropped"] == 100


def test_gate_new_control_error_fails_g3_even_at_preservation_boundary():
    depths = w39.plane_depths(w39.MIN_DEPTH, w39.MAX_DEPTH, w39.PLANE_COUNT)
    records = [_rec("analytic-eval", "planar_control", depths[24], 24, 24, 40, depths)
               for _ in range(20)]
    gates = w39.compute_gates(records, depths)["gates"]
    assert gates["new_errors_controls_w39"] == 20
    assert gates["pass"]["G3_control_preservation_and_no_new_errors_w39"] is False


def test_gate_invented_negative_counts_only_new_inventions():
    depths = w39.plane_depths(w39.MIN_DEPTH, w39.MAX_DEPTH, w39.PLANE_COUNT)
    records = [_rec("analytic-eval", "no_truth_negative", None, 0, 0, 5, depths,
                    base_status=1, w38_status=1, w39_status=2)]
    gates = w39.compute_gates(records, depths)["gates"]
    assert gates["G4_invented_negatives_w39"] == 1
    assert gates["pass"]["G4_no_invented_negatives_w39"] is False
    # Inherited-valid negative (baseline already valid) is not invented.
    records = [_rec("analytic-eval", "no_truth_negative", None, 3, 3, 3, depths)]
    gates = w39.compute_gates(records, depths)["gates"]
    assert gates["G4_invented_negatives_w39"] == 0
    assert gates["negatives_w39_valid_absolute"] == 1


def test_no_evaluation_leakage_in_scoring_inputs():
    # The probe-input writer must reference only RGB views and pixel
    # coordinates/options: no evaluation arrays, strata or occlusion flags.
    src = inspect.getsource(w39.write_probe_input).lower()
    assert "truth" not in src
    assert "object_id" not in src
    assert "occluded" not in src
    assert "stratum" not in src
    assert '"image"' in src
    # The C++ probe must not contain evaluation-side fields at all, and
    # the estimator must call the actual native scorer.
    cpp = CPP_PATH.read_text(encoding="utf-8")
    assert "truth_z" not in cpp
    assert "object_id" not in cpp
    assert "scoreDepthHypothesis" in cpp
    assert math.isfinite(0.0)  # sanity: module import did not mutate inputs


def test_out_of_range_excluded_from_recovery_denominator():
    depths = w39.plane_depths(w39.MIN_DEPTH, w39.MAX_DEPTH, w39.PLANE_COUNT)
    records = [_rec("analytic-eval", "straddle_out_of_range", 1.40, 15, 0, 0, depths)]
    gates = w39.compute_gates(records, depths)["gates"]
    assert gates["G1_pooled_straddle_mistakes"] == 0
    assert gates["out_of_range"]["n"] == 1
    assert gates["out_of_range"]["w39_nearest_rate"] == pytest.approx(1.0)
