"""Analytic tests for the W40 photometric-corroborated occlusion probe.

Covers frozen constants, the pure photometric model (affine brightness
invariance, candidate exclusion from the fit, anchor gates failing
closed, threshold floor derivation), the preregistered source-view
photometric transform, W40O/W40S binary packing, four-arm gate
arithmetic (overall/occluded recovery, improvement vs W38 and W39 on
the same data, control preservation with zero new errors, invented-vs-
inherited negatives, previously-correct regressions, paired flips,
out-of-range exclusion), and structural no-evaluation-leakage checks.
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

import w40_photometric_occlusion_probe as w40  # noqa: E402
import w39_source_occlusion_probe as w39  # noqa: E402

CPP_PATH = TOOLS / "w40_photometric_occlusion_probe.cpp"


def test_frozen_candidate_constants_match_preregistration():
    assert w40.PHOTO_FLOOR_ABS == 0.04
    assert w40.PHOTO_SIGMA == 4.0
    assert w40.ANCHOR_MAX_RMS_FRACTION == 0.5
    # W38/W39 settings reused unchanged.
    assert w40.TAU_STEP_RGB == w39.TAU_STEP_RGB == 0.30
    assert w40.OCCLUSION_MARGIN == w39.OCCLUSION_MARGIN == 0.02
    assert w40.MIN_KEPT_SAMPLES == w39.MIN_KEPT_SAMPLES == 5
    assert w40.MIN_KEPT_REF_VARIANCE == w39.MIN_KEPT_REF_VARIANCE == 1e-4
    assert w40.PATCH_RADIUS == 2 and w40.PLANE_COUNT == 48
    assert w40.MIN_DEPTH == 1.55 and w40.MAX_DEPTH == 2.90
    assert w40.EVAL_SEEDS == {"analytic": 40101, "realistic": 40201}
    assert w40.DEV_SEEDS == {"analytic": 4001, "realistic": 4002}
    # Fresh seeds disjoint from W38 (38xxx) and W39 (39xxx).
    w38_seeds = {3801, 3802, 38101, 38201}
    w39_seeds = {3901, 3902, 39101, 39201}
    assert not ((set(w40.EVAL_SEEDS.values()) | set(w40.DEV_SEEDS.values()))
                & (w38_seeds | w39_seeds))
    assert w40.MIN_OCCLUDED_MISTAKES_POOLED == 40
    assert w40.MIN_OCCLUDED_MISTAKES_PER_FIXTURE == 15


def test_photo_model_matching_sample_kept_mismatching_dropped():
    anchors_r = [0.1, 0.3, 0.5, 0.7, 0.9, 0.25]
    anchors_s = list(anchors_r)
    model = w40.fit_photo_model(anchors_r, anchors_s)
    assert model["ok"] is True
    assert model["a"] == pytest.approx(1.0) and model["b"] == pytest.approx(0.0)
    assert model["threshold"] == pytest.approx(0.04)
    assert w40.photo_evidence(model, 0.5, 0.5) is False
    assert w40.photo_evidence(model, 0.5, 0.95) is True


def test_photo_model_affine_brightness_invariance():
    refs = [0.1, 0.3, 0.5, 0.7, 0.9, 0.25]
    for gain, offset in [(0.6, 0.2), (1.4, -0.1), (0.85, 0.10), (2.0, 0.0)]:
        srcs = [gain * v + offset for v in refs]
        model = w40.fit_photo_model(refs, srcs)
        assert model["ok"] is True
        assert model["a"] == pytest.approx(1.0 / gain)
        # A candidate that matches after the brightness change is kept;
        # a genuinely mismatching one is still evidence.
        assert w40.photo_evidence(model, 0.5, gain * 0.5 + offset) is False
        assert w40.photo_evidence(model, 0.5, gain * 0.95 + offset) is True


def test_photo_model_candidate_excluded_from_fit():
    # The fit uses anchors only: the candidate's own values cannot move
    # a/b/rms/threshold (leave-candidates-out, stronger than leave-one-out).
    anchors_r = [0.1, 0.3, 0.5, 0.7, 0.9, 0.25]
    anchors_s = list(anchors_r)
    m1 = w40.fit_photo_model(anchors_r, anchors_s)
    _ = w40.photo_evidence(m1, 0.5, 0.99)
    _ = w40.photo_evidence(m1, 0.99, 0.01)
    m2 = w40.fit_photo_model(anchors_r, anchors_s)
    assert m1["a"] == m2["a"] and m1["b"] == m2["b"] and m1["rms"] == m2["rms"]


def test_photo_model_anchor_gates_fail_closed():
    # Too few anchors (wrong-hypothesis wholesale candidates).
    few = w40.fit_photo_model([0.1, 0.5, 0.9], [0.1, 0.5, 0.9])
    assert few["ok"] is False
    assert w40.photo_evidence(few, 0.0, 1.0) is False
    # Uncorrelated anchors: RMS above half the reference std.
    uncorr = w40.fit_photo_model([0.1, 0.9, 0.2, 0.8, 0.3, 0.7],
                                 [0.7, 0.2, 0.9, 0.1, 0.8, 0.3])
    assert uncorr["ok"] is False
    # Negative gain.
    neg = w40.fit_photo_model([0.1, 0.3, 0.5, 0.7, 0.9, 0.25],
                              [0.9, 0.7, 0.5, 0.3, 0.1, 0.75])
    assert neg["ok"] is False
    # Flat anchors (variance below the kept-reference floor).
    flat = w40.fit_photo_model([0.5] * 6, [0.5] * 6)
    assert flat["ok"] is False


def test_photo_threshold_scales_with_anchor_misfit_and_has_floor():
    refs = [0.1, 0.3, 0.5, 0.7, 0.9, 0.25, 0.6]
    srcs = [v + (0.05 if i % 2 else -0.05) for i, v in enumerate(refs)]
    model = w40.fit_photo_model(refs, srcs)
    assert model["rms"] > 0.0
    assert model["threshold"] == pytest.approx(max(4.0 * model["rms"], 0.04))


def test_source_photometric_transform_properties():
    import numpy as np

    img = np.full((4, 8, 3), 0.5, dtype=np.float32)
    out1 = w40.apply_source_photometric(img, 1)
    assert float(out1.min()) == pytest.approx(0.85 * 0.5 + 0.10)
    assert float(out1.max()) == pytest.approx(0.85 * 0.5 + 0.10)  # still flat
    out2 = w40.apply_source_photometric(img, 2)
    # Smooth horizontal gradient: left darker than right before offset/clip.
    assert float(out2[:, 0].mean()) < float(out2[:, -1].mean())
    rng_img = np.linspace(0.0, 1.0, 24).reshape(2, 4, 3).astype(np.float32)
    out3 = w40.apply_source_photometric(rng_img, 1)
    manual = np.clip(0.85 * rng_img.astype(float) + 0.10, 0.0, 1.0)
    assert np.allclose(out3, manual, atol=1e-6)


def _winner_blob(status, plane, depth):
    return struct.pack("<B", status) + struct.pack("<IdddI", plane, 0.1, 0.2, depth, 2)


def test_probe_output_row_col_and_four_arms_not_transposed(tmp_path):
    blob = bytearray(b"W40O")
    blob += struct.pack("<I", 1)
    blob += struct.pack("<I", 1)
    blob += struct.pack("<QQQQQQQQd", 10, 4, 6, 5, 5, 1, 0, 2, 0.25)
    blob += struct.pack("<QII", 1, 200, 150)  # refId, x=col, y=row
    for plane in (3, 4, 5, 6):
        blob += _winner_blob(2, plane, 1.8 + 0.1 * plane)
    blob += struct.pack("<dd", 0.5, 0.01)
    blob += struct.pack("<I", 12)
    blob += struct.pack("<B", 0)
    blob += struct.pack("<d", 0.02)
    # w39: examined, dropped, known, lookups, oob; sourcesLost; at winner
    blob += struct.pack("<QQQQQ", 1000, 37, 900, 1000, 3)
    blob += struct.pack("<I", 2)
    blob += struct.pack("<QQ", 3, 40)
    # w40: examined, cand, dropped, vetoed, photo, noev, known, lookups, oob
    blob += struct.pack("<QQQQQQQQQ", 1000, 100, 20, 80, 90, 10, 900, 1000, 3)
    blob += struct.pack("<I", 1)
    # at w40 / at w38 / at base: dropped, vetoed, candidates, examined
    blob += struct.pack("<QQQQ", 5, 15, 20, 40)
    blob += struct.pack("<QQQQ", 0, 8, 8, 40)
    blob += struct.pack("<QQQQ", 0, 0, 0, 40)
    path = tmp_path / "out.bin"
    path.write_bytes(bytes(blob))
    records, header = w40.parse_probe_output(path)
    (rec,) = records
    assert rec["row"] == 150 and rec["col"] == 200
    assert rec["base_plane"] == 3 and rec["w38_plane"] == 4
    assert rec["w39_plane"] == 5 and rec["w40_plane"] == 6
    assert rec["w39_samples_dropped"] == 37
    assert rec["w40_depth_candidates"] == 100 and rec["w40_samples_dropped"] == 20
    assert rec["w40_vetoed"] == 80 and rec["w40_no_evidence"] == 10
    assert rec["w40_at_w40_dropped"] == 5 and rec["w40_at_w40_vetoed"] == 15
    assert rec["w40_at_base_depth_candidates"] == 0
    assert header["cache_misses"] == 6


def test_source_dump_packing(tmp_path):
    depths = w39.plane_depths(w39.MIN_DEPTH, w39.MAX_DEPTH, w39.PLANE_COUNT)
    blob = bytearray(b"W40S")
    blob += struct.pack("<I", 1)
    blob += struct.pack("<I", 2)
    blob += struct.pack("<QQQQ", 9, 3, 6, 5)
    blob += struct.pack("<QII", 2, 7, 5) + struct.pack("<B", 1) + struct.pack("<d", depths[20])
    blob += struct.pack("<QII", 2, 8, 5) + struct.pack("<B", 0) + struct.pack("<d", 0.0)
    path = tmp_path / "src.bin"
    path.write_bytes(bytes(blob))
    entries, header = w40.parse_source_dump(path)
    assert header["estimator_calls"] == 5
    assert entries[0]["row"] == 5 and entries[0]["col"] == 7 and entries[0]["valid"] is True


def _rec(fixture, stratum, truth, planes, depths, occluded=0,
         statuses=(2, 2, 2, 2), w40_cand=0, w40_dropped=0, w40_vetoed=0):
    def depth_of(plane, status):
        return depths[plane] if status == 2 else 0.0

    rec = {"fixture": fixture, "stratum": stratum, "truth_z": truth,
           "occluded_in_sources": occluded,
           "component_size": 12, "used_fallback": False,
           "w39_samples_examined": 100, "w39_samples_dropped": w40_dropped,
           "w39_known": 100, "w39_lookups": 100, "w39_oob_lookups": 0,
           "w39_sources_lost": 0, "w39_drops_at_winner": w40_dropped,
           "w39_examined_at_winner": 100,
           "w40_samples_examined": 100, "w40_depth_candidates": w40_cand,
           "w40_samples_dropped": w40_dropped, "w40_vetoed": w40_vetoed,
           "w40_photo_tested": w40_cand, "w40_no_evidence": 0,
           "w40_known": 100, "w40_lookups": 100, "w40_oob_lookups": 0,
           "w40_sources_lost": 0}
    for suffix in ("at_w40", "at_w38", "at_base"):
        rec[f"w40_{suffix}_dropped"] = w40_dropped
        rec[f"w40_{suffix}_vetoed"] = w40_vetoed
        rec[f"w40_{suffix}_depth_candidates"] = w40_cand
        rec[f"w40_{suffix}_examined"] = 100
    for arm, plane, status in zip(("base", "w38", "w39", "w40"), planes, statuses):
        rec[f"{arm}_status"] = status
        rec[f"{arm}_plane"] = plane
        rec[f"{arm}_depth"] = depth_of(plane, status)
        rec[f"{arm}_support"] = 2 if status == 2 else 0
    return rec


def _main_scenario(depths):
    records = []
    # Straddle mistakes (truth plane 20, baseline far plane 30):
    # occluded x2 (w40 recovers both, w39 one, w38 none of these two as
    # specified), unoccluded x2 (w40 one). Planes are (base,w38,w39,w40).
    specs = [
        # occluded, w38, w39, w40
        (2, 20, 20, 20),
        (1, 30, 20, 20),
        (0, 30, 30, 20),
        (0, 30, 30, 30),
    ]
    for occ, p38, p39, p40 in specs:
        records.append(_rec("analytic-eval", "straddle_in_range", depths[20],
                            (30, p38, p39, p40), depths, occluded=occ,
                            w40_cand=10, w40_dropped=6, w40_vetoed=4))
    # Previously-correct straddle: w40 retains 1, regresses 1.
    records.append(_rec("analytic-eval", "straddle_in_range", depths[20],
                        (20, 20, 20, 20), depths))
    records.append(_rec("analytic-eval", "straddle_in_range", depths[20],
                        (20, 20, 30, 30), depths))
    # Controls: 20 baseline-accurate; w40 preserves 19 exactly, one shifts
    # one plane (still depth-accurate). w38 preserves all, w39 loses 2.
    for i in range(20):
        p40 = 25 if i == 0 else 24
        p39 = 30 if i < 2 else 24
        records.append(_rec("analytic-eval", "planar_control", depths[24],
                            (24, 24, p39, p40), depths,
                            w40_cand=5, w40_dropped=0, w40_vetoed=5))
    # Inherited-valid negative (valid under all arms: not invented) and flat.
    records.append(_rec("analytic-eval", "no_truth_negative", None, (3, 3, 3, 3), depths))
    records.append(_rec("analytic-eval", "flat_negative", depths[20], (0, 0, 0, 0), depths,
                        statuses=(1, 1, 1, 1)))
    return records


def test_gate_arithmetic_four_arm_recovery_and_regressions():
    depths = w39.plane_depths(w39.MIN_DEPTH, w39.MAX_DEPTH, w39.PLANE_COUNT)
    gates = w40.compute_gates40(_main_scenario(depths), depths)["gates"]
    assert gates["G1_pooled_straddle_mistakes"] == 4
    assert gates["G2_recovered_w40"] == 3
    assert gates["G2_recovery_rate_w40_pooled"] == pytest.approx(0.75)
    assert gates["G2_recovered_w39_same_data"] == 2
    assert gates["G2_recovered_w38_same_data"] == 1
    assert gates["G5_w40_minus_w38_recovered"] == 2
    assert gates["G5_w40_minus_w39_recovered"] == 1
    assert gates["pass"]["G5_improves_vs_w38_same_data"] is True
    assert gates["G1_occluded_pooled_straddle_mistakes"] == 2
    assert gates["G2b_recovered_w40_occluded"] == 2
    assert gates["G2b_recovery_rate_w40_occluded_pooled"] == pytest.approx(1.0)
    assert gates["G2b_recovery_rate_w39_occluded_pooled"] == pytest.approx(1.0)
    assert gates["G2b_recovery_rate_w38_occluded_pooled"] == pytest.approx(0.5)
    assert gates["G3_preserved_w40"] == 19
    assert gates["G3_preservation_rate_w40"] == pytest.approx(0.95)
    assert gates["new_errors_controls_w40"] == 0
    # w39 in this scenario creates 2 new control errors (plane 30 vs 24).
    assert gates["new_errors_controls_w39_same_data"] == 2
    assert gates["G4_invented_negatives_w40"] == 0
    assert gates["negatives_w40_valid_absolute"] == 1
    reg = gates["regressions"]
    assert reg["straddle_previously_correct_n"] == 2
    assert reg["straddle_previously_correct_w40_retained"] == 1
    assert reg["straddle_previously_correct_w40_regressed"] == 1
    flips = gates["paired_flips"]["straddle_mistakes_w39_to_w40"]
    assert flips == {"n": 4, "gained": 1, "lost": 0,
                     "retained_correct": 2, "both_not_correct": 1}
    # Protection block: controls carry veto-only counters at the base plane.
    prot = gates["protection_at_winner_planes"]["at_base_winner_controls"]
    assert prot["vetoed"] == 100 and prot["dropped"] == 0
    assert prot["vetoed_fraction_of_candidates"] == pytest.approx(1.0)
    assert gates["pass"]["G1_denominators"] is False
    assert gates["verdict_if_G0_passes"] == "INCONCLUSIVE"


def test_gate_new_control_error_fails_g3():
    depths = w39.plane_depths(w39.MIN_DEPTH, w39.MAX_DEPTH, w39.PLANE_COUNT)
    records = [_rec("analytic-eval", "planar_control", depths[24],
                    (24, 24, 24, 40), depths) for _ in range(20)]
    gates = w40.compute_gates40(records, depths)["gates"]
    assert gates["new_errors_controls_w40"] == 20
    assert gates["pass"]["G3_control_preservation_and_no_new_errors_w40"] is False


def test_gate_invented_negative_counts_only_new_inventions():
    depths = w39.plane_depths(w39.MIN_DEPTH, w39.MAX_DEPTH, w39.PLANE_COUNT)
    records = [_rec("analytic-eval", "no_truth_negative", None, (0, 0, 0, 5), depths,
                    statuses=(1, 1, 1, 2))]
    gates = w40.compute_gates40(records, depths)["gates"]
    assert gates["G4_invented_negatives_w40"] == 1
    assert gates["pass"]["G4_no_invented_negatives_w40"] is False
    records = [_rec("analytic-eval", "no_truth_negative", None, (3, 3, 3, 3), depths)]
    gates = w40.compute_gates40(records, depths)["gates"]
    assert gates["G4_invented_negatives_w40"] == 0
    assert gates["negatives_w40_valid_absolute"] == 1


def test_no_evaluation_leakage_in_scoring_inputs():
    src = inspect.getsource(w40.write_probe_input).lower()
    assert "truth" not in src
    assert "object_id" not in src
    assert "occluded" not in src
    assert "stratum" not in src
    assert '"image"' in src
    cpp = CPP_PATH.read_text(encoding="utf-8")
    assert "truth_z" not in cpp
    assert "object_id" not in cpp
    assert "scoreDepthHypothesis" in cpp
    assert "fitPhotoModel" in cpp and "photoEvidence" in cpp
    assert math.isfinite(0.0)


def test_out_of_range_excluded_from_recovery_denominator():
    depths = w39.plane_depths(w39.MIN_DEPTH, w39.MAX_DEPTH, w39.PLANE_COUNT)
    records = [_rec("analytic-eval", "straddle_out_of_range", 1.40,
                    (15, 0, 0, 0), depths)]
    gates = w40.compute_gates40(records, depths)["gates"]
    assert gates["G1_pooled_straddle_mistakes"] == 0
    assert gates["out_of_range"]["n"] == 1
    assert gates["out_of_range"]["w40_nearest_rate"] == pytest.approx(1.0)
