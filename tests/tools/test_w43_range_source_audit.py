"""Analytic tests for the W43 range-source audit pure helpers.

Synthetic fixtures only (no retained data): production quantile/margin
parity, duplicate-observation collection, track/projection filters,
outlier-vs-credible local support, projected-not-observed support,
shuffled observation order / wrong-view detection, short-baseline
reliability, and scale invariance / boundary flips.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[2] / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import w43_range_source_audit as w43  # noqa: E402

PINHOLE9 = [100.0, 100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
IDENTITY = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def _point(z, x=0.0, y=0.0, error=0.1, track_len=3):
    return {"position": [x, y, z], "error_px": error, "track_len": track_len,
            "track_images": [1] * track_len}


def _entry(pid, u, v, z, reliable=True, parallax=30.0, error=0.1, track_len=3):
    return {"point_id": pid, "u": float(u), "v": float(v), "z": float(z),
            "reliable": reliable, "parallax_deg": float(parallax),
            "error_px": float(error), "track_len": track_len}


def test_production_range_quantile_margin_hand_values():
    # n=21, depths 1.0..21.0: q05 at position 1.0 -> 2.0; q95 at 19.0 -> 20.0;
    # span 18, margin 1.8 -> [0.2, 21.8] (floored at minimumCameraDepth only if below).
    r = w43.production_range([float(i) for i in range(1, 22)])
    assert r["sample_count"] == 21
    assert r["q05"] == pytest.approx(2.0)
    assert r["q95"] == pytest.approx(20.0)
    assert r["min_depth"] == pytest.approx(0.2)
    assert r["max_depth"] == pytest.approx(21.8)
    # Interpolated quantile: n=2 values [0, 10]: q05 pos .05 -> 0.5, q95 -> 9.5.
    r2 = w43.production_range([0.0, 10.0])
    assert r2["q05"] == pytest.approx(0.5)
    assert r2["q95"] == pytest.approx(9.5)
    # 0.5 - 0.9 < 0 is floored at minimumCameraDepth in production.
    assert r2["min_depth"] == pytest.approx(w43.MINIMUM_CAMERA_DEPTH)
    assert w43.production_range([])["sample_count"] == 0


def test_collect_view_filters_and_duplicate_observations_counted():
    points = {1: _point(2.0), 2: _point(3.0), 3: _point(-1.0), 4: _point(2.5, x=100.0)}
    # pid 3 behind camera; pid 4 projects to u=4000 (out of 512-wide image).
    obs = [1, 1, 2, 0, 999, 3, 4]
    entries, counts = w43.collect_view_depths(points, obs, PINHOLE9, IDENTITY,
                                              [0.0, 0.0, 0.0], 512, 512)
    assert [e["point_id"] for e in entries] == [1, 1, 2]  # duplicate preserved
    assert counts["collected"] == 3
    assert counts["skipped_zero_id"] == 1
    assert counts["skipped_missing_point"] == 1
    assert counts["skipped_invalid_projection"] == 1
    assert counts["skipped_out_of_image"] == 1
    dup = w43.production_range([e["z"] for e in entries])
    single = w43.production_range([2.0, 3.0])
    assert dup["sample_count"] == 3 and single["sample_count"] == 2
    assert dup["q05"] != pytest.approx(single["q05"])


def test_outlier_single_local_point_is_not_credible_quantile_support():
    # View range sits above truth; exactly ONE reliable local point at truth.
    obs = [_entry(1, 100, 100, 2.90), _entry(2, 100, 120, 2.92, reliable=True)]
    obs += [_entry(10 + i, 300 + i, 300, 3.10) for i in range(5)]
    counts = w43.support_counts(w43._arrays(obs), w43._arrays([]),
                                col=100, row=100, truth_z=2.90,
                                min_depth=2.96, tol_z=0.025, radius_px=16.0)
    assert counts["n_local_obs_at_truth"] == 1
    assert w43.attribute_excluded(counts, 2.90, 2.96) == "thin_or_unreliable_local_only"


def test_quantile_trimmed_vs_global_vs_absent():
    base = [_entry(10 + i, 300 + 10 * i, 300, 3.10) for i in range(8)]
    local = [_entry(1, 101, 100, 2.90), _entry(2, 105, 102, 2.905),
             _entry(3, 99, 105, 2.895)]
    empty = w43._arrays([])
    c_local = w43.support_counts(w43._arrays(base + local), empty,
                                 100, 100, 2.90, 2.96, 0.025, 16.0)
    assert w43.attribute_excluded(c_local, 2.90, 2.96) == "quantile_trimmed_reliable_local"
    # Same reliable points, far away in the image -> global, not local.
    far = [_entry(e["point_id"], e["u"] + 250, e["v"] + 250, e["z"]) for e in local]
    c_far = w43.support_counts(w43._arrays(base + far), empty,
                               100, 100, 2.90, 2.96, 0.025, 16.0)
    assert w43.attribute_excluded(c_far, 2.90, 2.96) == "global_reliable_not_local"
    # No points at the truth depth at all -> absent.
    c_abs = w43.support_counts(w43._arrays(base), empty,
                               100, 100, 2.90, 2.96, 0.025, 16.0)
    assert w43.attribute_excluded(c_abs, 2.90, 2.96) == "absent_support"


def test_projected_not_observed_support_is_separate_from_collected():
    points = {1: _point(3.1), 2: _point(2.90), 3: _point(2.905), 4: _point(2.895)}
    # Only point 1 is observed in this view; 2..4 exist in the model and
    # project local/at-truth but were never collected by production.
    entries, _ = w43.collect_view_depths(points, [1], PINHOLE9, IDENTITY,
                                         [0.0, 0.0, 4.0], 512, 512)
    # (t=[0,0,4] shifts camera z by +4: collected z=7.1; projected pool built
    # with the same camera below via hand entries at the pixel/truth.)
    assert [e["point_id"] for e in entries] == [1]
    proj = [_entry(2, 101, 100, 2.90), _entry(3, 104, 103, 2.905),
            _entry(4, 98, 104, 2.895)]
    counts = w43.support_counts(w43._arrays([_entry(1, 200, 200, 3.1)]),
                                w43._arrays(proj),
                                100, 100, 2.90, 2.96, 0.025, 16.0)
    assert counts["n_reliable_proj_notobs_local"] == 3
    assert w43.attribute_excluded(counts, 2.90, 2.96) == \
        "projected_not_observed_reliable_local"


def test_shuffled_order_invariant_but_wrong_view_fails_parity():
    points = {i: _point(2.0 + 0.1 * i) for i in range(1, 9)}
    obs = [1, 2, 2, 3, 4, 5, 6, 7, 8]
    e1, _ = w43.collect_view_depths(points, obs, PINHOLE9, IDENTITY,
                                    [0.0, 0.0, 0.0], 512, 512)
    shuffled = [5, 8, 2, 1, 7, 2, 4, 3, 6]  # same multiset, shuffled order
    e2, _ = w43.collect_view_depths(points, shuffled, PINHOLE9, IDENTITY,
                                    [0.0, 0.0, 0.0], 512, 512)
    assert w43.production_range([e["z"] for e in e1]) == \
        w43.production_range([e["z"] for e in e2])
    # Wrong view (different camera translation -> different depths): the
    # recomputed range no longer matches the stored one within tolerance.
    stored = w43.production_range([e["z"] for e in e1])
    e3, _ = w43.collect_view_depths(points, obs, PINHOLE9, IDENTITY,
                                    [0.0, 0.0, 1.0], 512, 512)
    wrong = w43.production_range([e["z"] for e in e3])
    assert abs(wrong["min_depth"] - stored["min_depth"]) > w43.RANGE_TOL_HDR_ABS


def test_reliability_and_short_baseline_parallax():
    p = [0.0, 0.0, 3.0]
    wide = w43.parallax_deg(p, [[-3.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 3.0, 0.0]])
    assert wide == pytest.approx(90.0, abs=1e-9)
    assert w43.is_reliable(3, wide, 0.5)
    # Centres clustered within a few cm at 3 units depth: parallax ~1-2 deg.
    near = w43.parallax_deg(p, [[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.1, 0.0, 0.0]])
    assert near < w43.RELIABLE_MIN_PARALLAX_DEG
    assert not w43.is_reliable(3, near, 0.5)          # short-baseline contamination
    assert not w43.is_reliable(2, wide, 0.5)          # track too short
    assert not w43.is_reliable(3, wide, 2.0)          # reprojection error too high
    # Unreliable local supporters cannot create quantile_trimmed category.
    obs = [_entry(i, 100 + i, 100, 2.90, reliable=False, parallax=1.0) for i in (1, 2, 3)]
    counts = w43.support_counts(w43._arrays(obs), w43._arrays([]),
                                100, 100, 2.90, 2.96, 0.025, 16.0)
    assert counts["n_reliable_local_below_min"] == 0
    assert counts["local_obs_at_truth_all_short_baseline"] is True
    assert w43.attribute_excluded(counts, 2.90, 2.96) == "thin_or_unreliable_local_only"


def test_quaternion_and_radial_camera_parsing():
    # 90 degrees about z: (qw,qx,qy,qz) = (sqrt(1/2),0,0,sqrt(1/2)).
    s = math.sqrt(0.5)
    R = w43.quaternion_to_rotation(s, 0.0, 0.0, s)
    assert R[0] == pytest.approx([0.0, -1.0, 0.0], abs=1e-15)
    assert R[1] == pytest.approx([1.0, 0.0, 0.0], abs=1e-15)
    assert R[2] == pytest.approx([0.0, 0.0, 1.0], abs=1e-15)
    # 90 degrees about x: entries mix qw*qx terms in rows 2/3.
    R = w43.quaternion_to_rotation(s, s, 0.0, 0.0)
    assert R[1] == pytest.approx([0.0, 0.0, -1.0], abs=1e-15)
    assert R[2] == pytest.approx([0.0, 1.0, 0.0], abs=1e-15)


def test_radial_file_params_are_f_cx_cy_k1_k2(tmp_path):
    # Production mapCamera for COLMAP RADIAL: f cx cy k1 k2, cx/cy minus 0.5.
    p = tmp_path / "cameras.txt"
    p.write_text("# comment\n1 RADIAL 512 512 460.5 256 256 0.0188 0\n")
    cams = w43.parse_cameras_txt(p)
    assert cams[1]["params9"] == pytest.approx(
        [460.5, 460.5, 255.5, 255.5, 0.0188, 0.0, 0.0, 0.0, 0.0])


def test_scale_invariance_and_truth_scale_boundary_flip():
    # Scaling scene+truth+tol by 2 leaves parallax and category unchanged.
    obs = [_entry(1, 101, 100, 5.80), _entry(2, 104, 103, 5.81),
           _entry(3, 98, 104, 5.79)]
    counts = w43.support_counts(w43._arrays(obs), w43._arrays([]),
                                100, 100, 5.80, 5.92, 0.05, 16.0)
    assert w43.attribute_excluded(counts, 5.80, 5.92) == "quantile_trimmed_reliable_local"
    par = w43.parallax_deg([0.0, 0.0, 6.0],
                           [[-6.0, 0.0, 0.0], [6.0, 0.0, 0.0]])
    assert par == pytest.approx(90.0, abs=1e-9)
    # Truth alone scaled +1% across the bound flips range membership.
    assert w43.attribute_excluded(counts, 2.90 * 1.01, 2.92) == "in_range"
    assert w43.attribute_excluded(counts, 2.90, 2.92) != "in_range"
    assert math.isfinite(par)
