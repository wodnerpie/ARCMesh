"""Analytic tests for the W36 signed-residual audit tool's pure helpers:
signed ray vs camera-z units, RAW spacing, vote classification incl.
occluded/unsupported views, co-visible accurate vs shared erroneous gap
classification, earliest-stage attribution, distribution statistics and
gap connectivity."""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import w36_signed_residual_audit as w36  # noqa: E402


def _cam(R, t, fx=480.0, fy=480.0, cx=255.5, cy=255.5):
    return {"R_wc": np.asarray(R, dtype=float), "t": np.asarray(t, dtype=float),
            "fx": fx, "fy": fy, "cx_imp": cx, "cy_imp": cy,
            "center": -np.asarray(R, dtype=float).T @ np.asarray(t, dtype=float)}


def test_signed_ray_residual_equals_camera_z_difference_times_factor():
    # Reference camera at origin looking +z; other camera offset in x.
    cam_ref = _cam(np.eye(3), [0, 0, 0])
    R_j = np.eye(3)
    C_j = np.array([40.0, 0.0, 0.0])
    t_j = -R_j @ C_j
    cam_j = _cam(R_j, t_j)
    P = np.array([10.0, 5.0, 300.0])
    u, v, cand_z = w36.project_points(cam_j, P[None, :])
    delta = 3.5  # neighbourZ - candidateZ_j in native camera-z units
    neigh_z = float(cand_z[0] + delta)
    Q = w36.backproject_points(cam_j, u, v, np.array([neigh_z]))[0]
    s = w36.signed_residual_native(P, cam_ref["center"], Q)
    factor = w36.ray_conversion_factor(P, cam_ref["center"], C_j, R_j)
    assert abs(s - delta * factor) < 1e-9
    assert s > 0  # neighbour farther along view j ray -> farther along ref ray here
    # sign flips when the neighbour depth is nearer
    Q2 = w36.backproject_points(cam_j, u, v, np.array([neigh_z - 2 * delta]))[0]
    assert w36.signed_residual_native(P, cam_ref["center"], Q2) < 0
    # mm conversion is a single Sim3 scale multiply (native * scale)
    assert abs(s * 122.7 - delta * factor * 122.7) < 1e-6


def test_raw_spacing_and_production_tol():
    sp = w36.raw_spacing_native(300.0, 200.0, 400.0, 64)
    expected = 300.0 * 300.0 * (1 / 200.0 - 1 / 400.0) / 63.0
    assert abs(sp - expected) < 1e-12
    assert w36.raw_spacing_native(-1.0, 200.0, 400.0, 64) is None
    assert w36.raw_spacing_native(300.0, 400.0, 200.0, 64) is None
    # production tolerance is RAW spacing floored at the fallback (2*voxel)
    assert w36.production_agree_tol(300.0, 200.0, 400.0, 64, 10.0) == max(10.0, expected)
    assert w36.production_agree_tol(-5.0, 200.0, 400.0, 64, 10.0) == 10.0


def test_vote_classification_agree_occluded_mismatch():
    assert w36.classify_vote(100.0, 101.0, 2.0) == "agreement"
    assert w36.classify_vote(100.0, 90.0, 2.0) == "occluded"   # neighbour nearer
    assert w36.classify_vote(100.0, 110.0, 2.0) == "mismatch"  # neighbour farther


def test_bilinear_sample_weights_and_invalid_entries():
    depth = np.array([[10.0, 20.0], [30.0, 40.0]])
    valid = np.ones((2, 2), dtype=bool)
    neigh, zmin, zmax, wsum, inside = w36.bilinear_sample(depth, valid,
                                                          np.array([0.5]), np.array([0.5]))
    assert inside[0] and abs(neigh[0] - 25.0) < 1e-12
    assert zmin[0] == 10.0 and zmax[0] == 40.0 and abs(wsum[0] - 1.0) < 1e-12
    # invalid corner excluded and weights renormalised over the rest
    valid2 = valid.copy()
    valid2[0, 0] = False
    neigh2, zmin2, _zmax2, wsum2, _in2 = w36.bilinear_sample(depth, valid2,
                                                            np.array([0.5]), np.array([0.5]))
    assert abs(neigh2[0] - (0.25 * 20 + 0.25 * 30 + 0.25 * 40) / 0.75) < 1e-12
    assert zmin2[0] == 20.0
    # outside the image: unsupported
    _n, _a, _b, _w, inside3 = w36.bilinear_sample(depth, valid,
                                                  np.array([-1.0]), np.array([0.0]))
    assert not inside3[0]


def test_accuracy_labelling_along_ray():
    # off-axis ray: camera-z error 1.0 at dx,dy gives ray distance > 1.0
    assert w36.label_accuracy(1.0, True, 2.0) == "accurate"
    assert w36.label_accuracy(3.0, True, 2.0) == "erroneous"
    assert w36.label_accuracy(0.0, False, 2.0) == "erroneous_no_surface"


def test_gap_classification_correlated_independent_ambiguous():
    # shared erroneous agreement -> correlated, even with a co-visible accurate view
    recs = [
        {"centre_id": 1, "vote": "agreement", "q_label": "erroneous"},
        {"centre_id": 2, "vote": "mismatch", "q_label": "accurate"},
    ]
    doc = w36.classify_gap_candidate_from_views(recs)
    assert doc["category"] == "correlated_shared_erroneous"
    assert doc["mixed_shared_and_covisible"] is True
    # no shared error; co-visible accurate mismatch -> independent protrusion
    recs2 = [
        {"centre_id": 1, "vote": "mismatch", "q_label": "accurate"},
        {"centre_id": 2, "vote": "none", "q_label": "unsupported"},
    ]
    assert w36.classify_gap_candidate_from_views(recs2)["category"] == "independent_protrusion"
    # occluded accurate view is co-visible accurate evidence -> independent
    recs3 = [{"centre_id": 1, "vote": "occluded", "q_label": "accurate"}]
    assert w36.classify_gap_candidate_from_views(recs3)["category"] == "independent_protrusion"
    # accurate agreement contradicts the erroneous label -> ambiguous
    recs4 = [{"centre_id": 1, "vote": "agreement", "q_label": "accurate"}]
    assert w36.classify_gap_candidate_from_views(recs4)["category"] == "ambiguous_accurate_agreement"
    # nothing usable -> ambiguous unsupported
    recs5 = [{"centre_id": 1, "vote": "none", "q_label": "unsupported"}]
    assert w36.classify_gap_candidate_from_views(recs5)["category"] == "ambiguous_unsupported"
    # erroneous but non-agreeing views do not make it correlated
    recs6 = [{"centre_id": 1, "vote": "mismatch", "q_label": "erroneous"}]
    assert w36.classify_gap_candidate_from_views(recs6)["category"] == "ambiguous_unsupported"


def test_gap_classification_dedups_centres_by_priority():
    # two views at one centre: mismatch priority over agreement (production grouping)
    recs = [
        {"centre_id": 7, "vote": "agreement", "q_label": "erroneous"},
        {"centre_id": 7, "vote": "mismatch", "q_label": "accurate"},
    ]
    doc = w36.classify_gap_candidate_from_views(recs)
    assert doc["agree_erroneous_centres"] == 0
    assert doc["covisible_accurate_centres"] == 1
    assert doc["category"] == "independent_protrusion"


def test_earliest_stage_category():
    assert w36.earliest_stage_category(sweep_valid=True, sweep_accurate=False,
                                       sweep_in_gap=True, sweep_erroneous=True) == "sweep_erroneous_in_gap"
    assert w36.earliest_stage_category(sweep_valid=True, sweep_accurate=False,
                                       sweep_in_gap=False, sweep_erroneous=True) == "sweep_erroneous_off_gap"
    assert w36.earliest_stage_category(sweep_valid=True, sweep_accurate=True,
                                       sweep_in_gap=False, sweep_erroneous=False) == "refinement_moved_accurate_sweep"
    assert w36.earliest_stage_category(sweep_valid=False, sweep_accurate=False,
                                       sweep_in_gap=False, sweep_erroneous=False) == "refinement_created_no_sweep"


def test_distribution_stats_known_values():
    stats = w36.distribution_stats([-2.0, -1.0, 0.0, 1.0, 2.0],
                                   spacing_mm=[2.0] * 5, voxel_mm=1.0)
    assert stats["n"] == 5
    assert abs(stats["mean_bias"]) < 1e-12
    assert abs(stats["sigma"] - math.sqrt(10.0 / 4.0)) < 1e-12
    assert stats["median"] == 0.0 and stats["q50"] == 0.0
    assert abs(stats["robust_scale_mad"] - 1.4826 * 1.0) < 1e-12
    assert stats["q05"] == -1.8
    assert abs(stats["abs_ratio_to_voxel"]["q50"] - 1.0) < 1e-12
    assert abs(stats["abs_ratio_to_raw_spacing"]["q50"] - 0.5) < 1e-12
    empty = w36.distribution_stats([])
    assert empty["n"] == 0 and empty["mean_bias"] is None


def test_gap_regions_and_cylinder():
    assert w36.in_gap_cylinder((0.0, 78.0, 0.0), (75.0, 81.0), 10.0)
    assert not w36.in_gap_cylinder((0.0, 74.0, 0.0), (75.0, 81.0), 10.0)
    assert not w36.in_gap_cylinder((20.0, 78.0, 0.0), (75.0, 81.0), 10.0)
    main = (0.0, 0.0, 0.0)
    small = (0.0, 99.0, 0.0)
    assert w36.assign_shell_region((0.0, -75.0, 0.0), main, 75.0, small, 18.0) == "main"
    assert w36.assign_shell_region((0.0, 81.0, 0.0), main, 75.0, small, 18.0) == "small"
    assert "main_pole" in w36.region_groups("main", -70.0)
    assert "main_gap_adjacent" in w36.region_groups("main", 70.0)
    assert "small_gap_adjacent" in w36.region_groups("small", 85.0)


def test_gap_bridge_connectivity_via_w34_metrics():
    # disjoint shells: no bridge; one component touching both shells with a
    # slab-crossing triangle: bridge at both tolerances (W34 frozen helper).
    main_v = [(0.0, 75.0, 0.0), (75.0, 0.0, 0.0), (-75.0, 0.0, 0.0), (0.0, 0.0, -75.0)]
    small_v = [(0.0, 81.0, 0.0), (18.0, 99.0, 0.0), (-18.0, 99.0, 0.0), (0.0, 99.0, 18.0)]
    tris = [(0, 1, 2), (0, 3, 1)]
    verts = main_v + small_v
    all_tris = tris + [(a + 4, b + 4, c + 4) for a, b, c in tris]
    gap = w36.w34.gap_metrics(verts, all_tris, voxel_mm=1.0)
    summary = w36.gap_bridge_summary(gap)
    assert summary["bridge_1x"] is False and summary["bridge_2x"] is False
    bridge_gap = w36.w34.gap_metrics(
        [(0.0, 75.0, 0.0), (0.0, 81.0, 0.0), (75.0, 0.0, 0.0)], [(0, 1, 2)], voxel_mm=1.0)
    summary2 = w36.gap_bridge_summary(bridge_gap)
    assert summary2["bridge_1x"] is True and summary2["bridge_2x"] is True
    assert w36.gap_bridge_summary(None)["bridge_1x"] is None
