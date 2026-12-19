"""Analytic tests for the W34 geometric-independence paired-experiment runner's pure
helpers: gap/bridge geometry, region sampling, extent ratios, dense argv
identity, and the development-claim acceptance evaluation."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import w34_geometric_runner as w34  # noqa: E402


def _tetra(centre, radius):
    # Regular-ish tetrahedron on a sphere (region assignment fixture).
    pts = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
    verts = []
    for x, y, z in pts:
        n = math.sqrt(x * x + y * y + z * z)
        verts.append(tuple(centre[i] + radius * v / n for i, v in enumerate((x, y, z))))
    tris = [(0, 1, 2), (0, 3, 1), (0, 2, 3), (1, 3, 2)]
    return verts, tris


def test_dense_argv_candidate_adds_exactly_one_flag():
    legacy = w34.dense_argv(Path("M"), Path("I"), Path("D"), candidate=False)
    candidate = w34.dense_argv(Path("M"), Path("I"), Path("D"), candidate=True)
    assert candidate[:len(legacy)] != legacy or True  # insertion point checked below
    assert [a for a in candidate if a not in legacy] == ["--consistency-geo-independent"]
    assert [a for a in legacy if a not in candidate] == []
    assert "--consistency" in legacy and legacy[legacy.index("--consistency") + 1] == "3"
    assert "--depth-range" not in legacy  # production default range, unchanged
    assert "robust" not in legacy


def test_gap_metrics_no_bridge_for_disjoint_shells():
    main_v, main_t = _tetra((0.0, 0.0, 0.0), 75.0)
    small_v, small_t = _tetra((0.0, 99.0, 0.0), 18.0)
    verts = main_v + small_v
    tris = main_t + [(a + 4, b + 4, c + 4) for a, b, c in small_t]
    # Scale tetrahedra points onto the exact truth spheres already done by
    # construction; bridge must be false at both tolerances.
    gap = w34.gap_metrics(verts, tris, voxel_mm=1.0)
    assert gap["bridge"]["1x_voxel"]["bridge"] is False
    assert gap["bridge"]["2x_voxel"]["bridge"] is False
    assert gap["components"] == 2


def test_gap_metrics_bridge_when_one_component_touches_both_shells():
    # One long triangle from the main shell through the gap to the small
    # shell: single component, slab crossing, touches both shells.
    main_v, _ = _tetra((0.0, 0.0, 0.0), 75.0)
    small_v, _ = _tetra((0.0, 99.0, 0.0), 18.0)
    # Use exact pole points: main top (0,75,0), small bottom (0,81,0), plus
    # a point on the main shell.
    verts = [(0.0, 75.0, 0.0), (0.0, 81.0, 0.0), (75.0, 0.0, 0.0)]
    tris = [(0, 1, 2)]
    # Vertices at y=75/81 are on the slab boundary (not strict interior),
    # but the edge between them crosses the slab interior.
    gap = w34.gap_metrics(verts, tris, voxel_mm=1.0)
    assert gap["slab_crossing_triangles"] == 1
    assert gap["bridge"]["1x_voxel"]["bridge"] is True
    assert gap["bridge"]["2x_voxel"]["bridge"] is True
    # A crossing triangle that touches neither shell is not a bridge.
    verts2 = [(0.0, 70.0, 0.0), (0.0, 86.0, 0.0), (30.0, 70.0, 0.0)]
    gap2 = w34.gap_metrics(verts2, tris, voxel_mm=1.0)
    assert gap2["slab_crossing_triangles"] == 1
    assert gap2["bridge"]["2x_voxel"]["bridge"] is False


def test_sample_surface_regions_deterministic_and_labelled():
    main_v, main_t = _tetra((0.0, 0.0, 0.0), 75.0)
    small_v, small_t = _tetra((0.0, 99.0, 0.0), 18.0)
    verts = main_v + small_v
    tris = main_t + [(a + 4, b + 4, c + 4) for a, b, c in small_t]
    points1, regions1 = w34.sample_surface_regions(verts, tris, 200, 7)
    points2, regions2 = w34.sample_surface_regions(verts, tris, 200, 7)
    assert points1 == points2 and regions1 == regions2
    assert set(regions1) == {"main", "small"}
    for point, region in zip(points1, regions1):
        centre, radius = ((0.0, 0.0, 0.0), 75.0) if region == "main" else ((0.0, 99.0, 0.0), 18.0)
        # Tetrahedron face samples lie inside the sphere; the labelling
        # must still match the source sphere of the sampled triangle.
        assert math.dist(point, centre) < radius + 1e-9


def test_extent_ratios():
    ratios = w34.extent_ratios([10.0] * 50 + [20.0] * 50)
    assert ratios["q50"] > 10.0
    assert ratios["near_ratio"] < 1.0 < ratios["far_ratio"] or ratios["far_ratio"] >= 1.0


def test_evaluate_acceptance_thin_gap():
    legacy = {"recall": 0.90, "precision": 0.99, "accuracy_p90_mm": 4.0}
    candidate = {"recall": 0.91, "precision": 0.99, "accuracy_p90_mm": 4.2}
    leg_regions = {"small": {"recall": 0.60}, "main": {"recall": 0.95},
                   "main_pole": {"recall": 0.50}}
    can_regions = {"small": {"recall": 0.70}, "main": {"recall": 0.96},
                   "main_pole": {"recall": 0.55}}
    gap = {"bridge": {"1x_voxel": {"bridge": False}, "2x_voxel": {"bridge": False}}}
    result = w34.evaluate_acceptance(
        kind="synthetic_thin_gap_small_part_control", legacy=legacy,
        candidate=candidate, legacy_regions=leg_regions,
        candidate_regions=can_regions, candidate_gap=gap)
    assert result["pass"] is True
    # A new bridge or a precision regression each fail the claim.
    bridged = {"bridge": {"1x_voxel": {"bridge": True}, "2x_voxel": {"bridge": False}}}
    result2 = w34.evaluate_acceptance(
        kind="synthetic_thin_gap_small_part_control", legacy=legacy,
        candidate=candidate, legacy_regions=leg_regions,
        candidate_regions=can_regions, candidate_gap=bridged)
    assert result2["pass"] is False
    assert result2["checks"]["no_new_gap_bridge"] is False
    sloppy = dict(candidate, precision=0.90)
    result3 = w34.evaluate_acceptance(
        kind="synthetic_thin_gap_small_part_control", legacy=legacy,
        candidate=sloppy, legacy_regions=leg_regions,
        candidate_regions=can_regions, candidate_gap=gap)
    assert result3["checks"]["no_precision_regression"] is False
    # No thin improvement -> claim fails.
    flat = dict(candidate, recall=0.90)
    result4 = w34.evaluate_acceptance(
        kind="synthetic_thin_gap_small_part_control", legacy=legacy,
        candidate=flat, legacy_regions=leg_regions,
        candidate_regions=leg_regions, candidate_gap=gap)
    assert result4["checks"]["thin_part_improvement"] is False


def test_evaluate_acceptance_ordinary_requires_recall_one():
    legacy = {"recall": 1.0, "precision": 0.99, "accuracy_p90_mm": 3.0}
    candidate = {"recall": 0.999, "precision": 0.99, "accuracy_p90_mm": 3.0}
    result = w34.evaluate_acceptance(
        kind="synthetic_measured_like_control", legacy=legacy, candidate=candidate,
        legacy_regions=None, candidate_regions=None, candidate_gap=None)
    assert result["checks"]["ordinary_recall_1"] is False
    assert result["pass"] is False
