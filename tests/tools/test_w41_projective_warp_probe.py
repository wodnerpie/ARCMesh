"""Analytic tests for the W41 projective-warp probe.

Covers frozen constants/seeds, orbit camera geometry (reference identity,
nonparallel sources converged on the object centre), the pure warp mirror
(exact translation identity for parallel equal-intrinsics coplanar
cameras as the negative control; nonzero displacement for the frozen
orbit cameras; agreement with an independent explicit recomputation),
W41O binary packing, three-arm gate arithmetic (overall/occluded
recovery, improvement vs W38 on the same data, control preservation with
zero new errors, invented-vs-inherited negatives, previously-correct
regressions, paired flips, agreement rates, out-of-range exclusion), and
structural no-evaluation-leakage checks.
"""
from __future__ import annotations

import inspect
import math
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[2] / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import w41_projective_warp_probe as w41  # noqa: E402
import w39_source_occlusion_probe as w39  # noqa: E402
import w40_photometric_occlusion_probe as w40  # noqa: E402

CPP_PATH = TOOLS / "w41_projective_warp_probe.cpp"


def test_frozen_constants_and_seeds_disjoint():
    assert w41.TAU_STEP_RGB == w39.TAU_STEP_RGB == 0.30
    assert w41.PATCH_RADIUS == 2 and w41.PLANE_COUNT == 48
    assert w41.MIN_DEPTH == 1.55 and w41.MAX_DEPTH == 2.90
    assert w41.EVAL_SEEDS == {"analytic": 41101, "realistic": 41201}
    assert w41.DEV_SEEDS == {"analytic": 4101, "realistic": 4102}
    prior = {3801, 3802, 38101, 38201, 3901, 3902, 39101, 39201, 4001, 4002, 40101, 40201}
    assert not ((set(w41.EVAL_SEEDS.values()) | set(w41.DEV_SEEDS.values())) & prior)
    assert w41.MIN_OCCLUDED_MISTAKES_POOLED == 40
    assert w41.MIN_OCCLUDED_MISTAKES_PER_FIXTURE == 15
    assert w41.ORBIT_POSES == ((0.0, 0.0), (14.0, 5.0), (-14.0, -4.0))
    assert w41.PHOTO_TRANSFORMS == w40.PHOTO_TRANSFORMS


def test_orbit_cameras_reference_identity_sources_converged_nonparallel():
    cams = w41.orbit_cameras()
    assert len(cams) == 3
    target = np.asarray(w41.ORBIT_TARGET, dtype=float)
    # Reference: exact W38-like fronto view at the origin.
    assert np.allclose(cams[0]["centre"], [0.0, 0.0, 0.0], atol=1e-12)
    assert np.allclose(cams[0]["rotation"], np.eye(3), atol=1e-12)
    for cam in cams:
        rot = cam["rotation"]
        assert np.allclose(rot @ rot.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(rot) == pytest.approx(1.0)
        assert np.linalg.norm(cam["centre"] - target) == pytest.approx(w41.ORBIT_DISTANCE)
        # Converged: the target projects (nearly) onto the principal point.
        u, v, z = w41.project_world(target, cam)
        assert float(z) == pytest.approx(w41.ORBIT_DISTANCE, abs=1e-9)
        assert abs(float(u) - w41.CX) < 1e-6
        assert abs(float(v) - w41.CY) < 1e-6
    # Nonparallel: source optical axes differ from the reference (+Z) by
    # >10 degrees each, and centres are distinct.
    for cam in cams[1:]:
        axis = cam["rotation"][2]
        angle = math.degrees(math.acos(float(axis[2])))
        assert angle > 10.0
    centres = [tuple(c["centre"]) for c in cams]
    assert len(set(centres)) == 3


def _parallel_cam(centre):
    centre = np.asarray(centre, dtype=float)
    return {"centre": centre, "rotation": np.eye(3), "translation": -centre}


def test_warp_parallel_equal_intrinsics_exact_translation_negative_control():
    ref = _parallel_cam([0.0, 0.0, 0.0])
    src = _parallel_cam([0.4, 0.05, 0.0])  # coplanar centre (z equal)
    worst = 0.0
    for depth in (1.7, 2.0, 2.3):
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                du, dv = w41.warp_displacement(ref, src, 128, 96, dx, dy, depth)
                worst = max(worst, abs(du), abs(dv))
    assert worst < 1e-9


def test_warp_nonparallel_orbit_nonzero_centre_zero():
    cams = w41.orbit_cameras()
    disps = []
    for src in cams[1:]:
        for depth in (1.7, 2.0, 2.3):
            # Centre sample warp is exactly the centre projection.
            du0, dv0 = w41.warp_displacement(cams[0], src, 128, 96, 0, 0, depth)
            assert abs(du0) < 1e-9 and abs(dv0) < 1e-9
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    du, dv = w41.warp_displacement(cams[0], src, 128, 96, dx, dy, depth)
                    disps.append(math.hypot(du, dv))
    rms = math.sqrt(sum(d * d for d in disps) / len(disps))
    assert rms > 0.02
    assert max(disps) > 0.10


def test_warp_matches_independent_explicit_computation():
    cams = w41.orbit_cameras()
    ref, src = cams[0], cams[2]
    x, y, dx, dy, depth = 100, 80, 2, -1, 2.05
    # Explicit scalar recomputation (no helper calls beyond camera dicts).
    def explicit(u, v):
        rx = (u - w41.CX) / w41.FX * depth
        ry = (v - w41.CY) / w41.FY * depth
        rz = depth
        # Reference is identity at origin: world == camera point.
        assert np.allclose(ref["rotation"], np.eye(3))
        assert np.allclose(ref["translation"], [0.0, 0.0, 0.0])
        wx, wy, wz = rx, ry, rz
        sx = float(src["rotation"][0] @ np.array([wx, wy, wz]) + src["translation"][0])
        sy = float(src["rotation"][1] @ np.array([wx, wy, wz]) + src["translation"][1])
        sz = float(src["rotation"][2] @ np.array([wx, wy, wz]) + src["translation"][2])
        return (w41.FX * sx / sz + w41.CX, w41.FY * sy / sz + w41.CY)

    cu, cv = explicit(x, y)
    su, sv = explicit(x + dx, y + dy)
    du, dv = w41.warp_displacement(ref, src, x, y, dx, dy, depth)
    assert du == pytest.approx(su - (cu + dx), abs=1e-9)
    assert dv == pytest.approx(sv - (cv + dy), abs=1e-9)
    # And the raw warped UV agrees with the C++-mirrored helper.
    hu, hv = w41.warp_source_uv(ref, src, x + dx, y + dy, depth)
    assert hu == pytest.approx(su, abs=1e-9)
    assert hv == pytest.approx(sv, abs=1e-9)


def test_warp_histogram_bins_and_finiteness():
    hist = w41.warp_histogram([0.0, 0.005, 0.02, 0.07, 0.15, 0.3, 0.7, 2.5,
                               float("nan"), float("inf")])
    assert hist["count"] == 8
    assert hist["bins"] == [2, 1, 1, 1, 1, 1, 1]
    assert sum(hist["bins"]) == hist["count"]


def _winner_blob(status, plane, depth):
    return struct.pack("<B", status) + struct.pack("<IdddI", plane, 0.1, 0.2, depth, 2)


def test_probe_output_row_col_and_three_arms_not_transposed(tmp_path):
    blob = bytearray(b"W41O")
    blob += struct.pack("<I", 1)
    blob += struct.pack("<I", 1)
    # header: warpCount, bins[7], failures, sumAbs, sumSq, maxDisp, 3 seconds
    blob += struct.pack("<Q", 150)
    blob += struct.pack("<7Q", 90, 30, 15, 10, 3, 1, 1)
    blob += struct.pack("<Q", 4)
    blob += struct.pack("<ddd", 12.0, 1.5, 1.2)
    blob += struct.pack("<ddd", 0.10, 0.11, 0.12)
    blob += struct.pack("<QII", 1, 200, 150)  # refId, x=col, y=row
    for plane in (3, 4, 6):
        blob += _winner_blob(2, plane, 1.8 + 0.1 * plane)
    blob += struct.pack("<dd", 0.5, 0.01)
    blob += struct.pack("<I", 12)
    blob += struct.pack("<B", 0)
    blob += struct.pack("<d", 0.02)
    blob += struct.pack("<Qdd", 50, 0.08, 0.3)
    path = tmp_path / "out.bin"
    path.write_bytes(bytes(blob))
    records, header = w41.parse_probe_output(path)
    (rec,) = records
    assert rec["row"] == 150 and rec["col"] == 200
    assert rec["base_plane"] == 3 and rec["w38_plane"] == 4 and rec["w41_plane"] == 6
    assert rec["warp_count_at_winner"] == 50
    assert rec["warp_mean_at_winner"] == pytest.approx(0.08)
    assert rec["warp_max_at_winner"] == pytest.approx(0.3)
    assert header["warp_count"] == 150 and header["warp_bins"][0] == 90
    assert header["warp_failures"] == 4
    assert header["w41_seconds"] == pytest.approx(0.12)
    summary = w41.warp_header_summary(header)
    assert summary["warp_rms_disp_px"] == pytest.approx(math.sqrt(1.5 / 150))


def _rec(fixture, stratum, truth, planes, depths, occluded=0, statuses=(2, 2, 2),
         warp_mean=0.05, warp_max=0.2):
    def depth_of(plane, status):
        return depths[plane] if status == 2 else 0.0

    rec = {"fixture": fixture, "stratum": stratum, "truth_z": truth,
           "occluded_in_sources": occluded,
           "component_size": 12, "used_fallback": False,
           "warp_count_at_winner": 50, "warp_mean_at_winner": warp_mean,
           "warp_max_at_winner": warp_max}
    for arm, plane, status in zip(("base", "w38", "w41"), planes, statuses):
        rec[f"{arm}_status"] = status
        rec[f"{arm}_plane"] = plane
        rec[f"{arm}_depth"] = depth_of(plane, status)
        rec[f"{arm}_support"] = 2 if status == 2 else 0
    return rec


def _main_scenario(depths):
    records = []
    # Straddle mistakes (truth plane 20, baseline far plane 30):
    # occluded x2 (w41 recovers both, w38 one), unoccluded x2 (w41 one).
    # Planes are (base, w38, w41).
    specs = [
        (2, 20, 20),  # occluded, w38 also correct -> not a w41 gain
        (1, 30, 20),  # occluded, w41 gain
        (0, 30, 20),  # unoccluded, w41 gain
        (0, 30, 30),  # unoccluded, neither
    ]
    for occ, p38, p41 in specs:
        records.append(_rec("analytic-eval", "straddle_in_range", depths[20],
                            (30, p38, p41), depths, occluded=occ))
    # Previously-correct straddle: w41 retains 1, regresses 1.
    records.append(_rec("analytic-eval", "straddle_in_range", depths[20],
                        (20, 20, 20), depths))
    records.append(_rec("analytic-eval", "straddle_in_range", depths[20],
                        (20, 20, 30), depths))
    # Controls: 20 baseline-accurate; w41 preserves 19 exactly, one shifts
    # one plane (still depth-accurate). w38 preserves all.
    for i in range(20):
        p41 = 25 if i == 0 else 24
        records.append(_rec("analytic-eval", "planar_control", depths[24],
                            (24, 24, p41), depths))
    # Inherited-valid negative (valid under all arms: not invented) and flat.
    records.append(_rec("analytic-eval", "no_truth_negative", None, (3, 3, 3), depths))
    records.append(_rec("analytic-eval", "flat_negative", depths[20], (0, 0, 0), depths,
                        statuses=(1, 1, 1)))
    return records


def test_gate_arithmetic_three_arm_recovery_and_regressions():
    depths = w39.plane_depths(w39.MIN_DEPTH, w39.MAX_DEPTH, w39.PLANE_COUNT)
    gates = w41.compute_gates41(_main_scenario(depths), depths)["gates"]
    assert gates["G1_pooled_straddle_mistakes"] == 4
    assert gates["G2_recovered_w41"] == 3
    assert gates["G2_recovery_rate_w41_pooled"] == pytest.approx(0.75)
    assert gates["G2_recovered_w38_same_data"] == 1
    assert gates["G5_w41_minus_w38_recovered"] == 2
    assert gates["pass"]["G5_improves_vs_w38_same_data"] is True
    assert gates["G1_occluded_pooled_straddle_mistakes"] == 2
    assert gates["G2b_recovered_w41_occluded"] == 2
    assert gates["G2b_recovery_rate_w41_occluded_pooled"] == pytest.approx(1.0)
    assert gates["G2b_recovery_rate_w38_occluded_pooled"] == pytest.approx(0.5)
    assert gates["G3_preserved_w41"] == 19
    assert gates["G3_preservation_rate_w41"] == pytest.approx(0.95)
    assert gates["new_errors_controls_w41"] == 0
    assert gates["G4_invented_negatives_w41"] == 0
    assert gates["negatives_w41_valid_absolute"] == 1
    reg = gates["regressions"]
    assert reg["straddle_previously_correct_n"] == 2
    assert reg["straddle_previously_correct_w41_retained"] == 1
    assert reg["straddle_previously_correct_w41_regressed"] == 1
    flips = gates["paired_flips"]["straddle_mistakes_w38_to_w41"]
    assert flips == {"n": 4, "gained": 2, "lost": 0,
                     "retained_correct": 1, "both_not_correct": 1}
    agree = gates["agreement"]["pooled_w38_w41"]
    assert agree["same_plane"] < agree["both_valid"]  # arms genuinely differ here
    assert gates["warp_at_w41_winner"]["n_pixels"] > 0
    assert gates["pass"]["G1_denominators"] is False  # tiny unit scenario
    assert gates["verdict_if_G0_passes"] == "INCONCLUSIVE"


def test_gate_new_control_error_fails_g3():
    depths = w39.plane_depths(w39.MIN_DEPTH, w39.MAX_DEPTH, w39.PLANE_COUNT)
    records = [_rec("analytic-eval", "planar_control", depths[24],
                    (24, 24, 40), depths) for _ in range(20)]
    gates = w41.compute_gates41(records, depths)["gates"]
    assert gates["new_errors_controls_w41"] == 20
    assert gates["pass"]["G3_control_preservation_and_no_new_errors_w41"] is False


def test_gate_invented_negative_counts_only_new_inventions():
    depths = w39.plane_depths(w39.MIN_DEPTH, w39.MAX_DEPTH, w39.PLANE_COUNT)
    records = [_rec("analytic-eval", "no_truth_negative", None, (0, 0, 5), depths,
                    statuses=(1, 1, 2))]
    gates = w41.compute_gates41(records, depths)["gates"]
    assert gates["G4_invented_negatives_w41"] == 1
    assert gates["pass"]["G4_no_invented_negatives_w41"] is False
    records = [_rec("analytic-eval", "no_truth_negative", None, (3, 3, 3), depths)]
    gates = w41.compute_gates41(records, depths)["gates"]
    assert gates["G4_invented_negatives_w41"] == 0
    assert gates["negatives_w41_valid_absolute"] == 1


def test_no_evaluation_leakage_in_scoring_inputs():
    src = inspect.getsource(w41.write_probe_input).lower()
    assert "truth" not in src
    assert "object_id" not in src
    assert "occluded" not in src
    assert "stratum" not in src
    assert '"image"' in src
    cpp = CPP_PATH.read_text(encoding="utf-8")
    assert "truth_z" not in cpp
    assert "scoreDepthHypothesis" in cpp
    assert "scorePlaneHypothesis" in cpp  # native projective scorer reused for parity
    assert "scoreProjectiveMasked" in cpp and "warpSourceUV" in cpp
    assert math.isfinite(0.0)


def test_out_of_range_excluded_from_recovery_denominator():
    depths = w39.plane_depths(w39.MIN_DEPTH, w39.MAX_DEPTH, w39.PLANE_COUNT)
    records = [_rec("analytic-eval", "straddle_out_of_range", 1.40,
                    (15, 0, 0), depths)]
    gates = w41.compute_gates41(records, depths)["gates"]
    assert gates["G1_pooled_straddle_mistakes"] == 0
    assert gates["out_of_range"]["n"] == 1
    assert gates["out_of_range"]["w41_nearest_rate"] == pytest.approx(1.0)


def test_render_fixture41_shapes_and_reference_identity():
    fixture = w41.render_fixture41("analytic", 4101)
    assert len(fixture["views"]) == 3
    for view in fixture["views"]:
        assert view["image"].shape == (w41.IMAGE_H, w41.IMAGE_W, 3)
        assert view["truth_z"].shape == (w41.IMAGE_H, w41.IMAGE_W)
        assert np.isfinite(view["image"]).all()
    # Reference rendering must match the frozen W39 parallel renderer
    # (same templates, same noise stream): identical image and labels.
    ref39 = w39.render_fixture("analytic", 4101)
    assert np.array_equal(fixture["views"][0]["image"], ref39["views"][0]["image"])
    assert np.allclose(fixture["views"][0]["truth_z"], ref39["views"][0]["truth_z"],
                       equal_nan=True)
    # Source views differ from the parallel renders (converged cameras).
    assert not np.allclose(fixture["views"][1]["image"], ref39["views"][1]["image"])
