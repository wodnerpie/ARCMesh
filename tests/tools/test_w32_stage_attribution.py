import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[2] / "tools"
sys.path.insert(0, str(TOOLS))

import w32_stage_attribution as w32  # noqa: E402
import w31_geometry_audit as w31  # noqa: E402
from score_w2_mesh import write_ply  # noqa: E402


# ---------------------------------------------------------------------------
# Frozen analytic fixture A: single view vs distinct usable sources,
# including camera revisits (a revisit is a second view id, not a second
# usable source: zero baseline cannot triangulate depth)
# ---------------------------------------------------------------------------

def _centres(spec):
    return {vid: tuple(c) for vid, c in spec.items()}


def test_source_selection_nearest_centre_ties_by_id():
    centres = _centres({1: (0.0, 0.0, 0.0), 3: (1.0, 0.0, 0.0),
                        2: (-1.0, 0.0, 0.0), 4: (0.0, 5.0, 0.0)})
    # ids 2 and 3 tie at distance 1: id order decides, as in sourcesFor()
    assert w32.recompute_sources(centres, 1, 2) == [2, 3]
    assert w32.recompute_sources(centres, 1, 1) == [2]


def test_revisit_source_is_not_a_distinct_usable_source():
    # view 2 revisits view 1's centre exactly (closed-rig duplicate pose).
    centres = _centres({1: (0.0, 0.0, -2.0), 2: (0.0, 0.0, -2.0),
                        3: (1.0, 0.0, -2.0), 4: (0.0, 1.0, -2.0)})
    visible = {1: True, 2: True, 3: True, 4: False}
    proj = {v: (16.0, 16.0) for v in centres}
    # only the revisit (2) is among the chosen sources: no usable source,
    # even though the point is visible in two view ids and in range.
    res = w32.usable_sources(ref_id=1, source_ids=[2], visible_by_view=visible,
                             proj_by_view=proj, centres_by_id=centres,
                             width=32, height=32, patch_radius=2)
    assert res["zero_baseline_ids"] == [2]
    assert res["n_distinct_centres"] == 0 and res["stereo_usable"] is False
    # adding a distinct-centre source that sees the point: exactly 1 distinct
    res2 = w32.usable_sources(ref_id=1, source_ids=[2, 3], visible_by_view=visible,
                              proj_by_view=proj, centres_by_id=centres,
                              width=32, height=32, patch_radius=2)
    assert res2["usable_ids"] == [3] and res2["n_distinct_centres"] == 1
    assert res2["stereo_usable"] is True


def test_two_usable_sources_at_one_centre_count_once():
    centres = _centres({1: (0.0, 0.0, -2.0), 2: (5.0, 0.0, -2.0),
                        3: (5.0, 0.0, -2.0), 4: (0.0, 5.0, -2.0)})
    visible = {1: True, 2: True, 3: True, 4: True}
    proj = {v: (16.0, 16.0) for v in centres}
    res = w32.usable_sources(ref_id=1, source_ids=[2, 3], visible_by_view=visible,
                             proj_by_view=proj, centres_by_id=centres,
                             width=32, height=32, patch_radius=2)
    assert res["n_usable"] == 2 and res["n_distinct_centres"] == 1


def test_source_patch_must_lie_in_image():
    centres = _centres({1: (0.0, 0.0, -2.0), 2: (1.0, 0.0, -2.0)})
    visible = {1: True, 2: True}
    # projection 1px from the left edge: a radius-2 patch leaves the image,
    # so the sweep scorer rejects this source's support for the hypothesis
    proj = {1: (16.0, 16.0), 2: (1.0, 16.0)}
    res = w32.usable_sources(ref_id=1, source_ids=[2], visible_by_view=visible,
                             proj_by_view=proj, centres_by_id=centres,
                             width=32, height=32, patch_radius=2)
    assert res["stereo_usable"] is False
    proj[2] = (2.0, 16.0)
    res = w32.usable_sources(ref_id=1, source_ids=[2], visible_by_view=visible,
                             proj_by_view=proj, centres_by_id=centres,
                             width=32, height=32, patch_radius=2)
    assert res["stereo_usable"] is True


def test_range_admissible_visible_point_without_usable_source_is_not_stereo():
    # The W31 trap, as a pure counter fixture: visible + in per-view range in
    # the reference view, but neither chosen source sees the point.
    counters = {"n_visible": 5, "n_in_perview": 2, "n_stereo_actual": 0,
                "n_stereo_any": 3, "sweep_acc_stereo": False,
                "sweep_valid_stereo": False, "refined_acc_stereo": False,
                "refined_valid_stereo": False, "consistent_acc_stereo": False,
                "field_class": "field_supported_crossing_in_3x3x3",
                "w31_category": "missed_visible_inside_perview_range"}
    out = w32.attribute_miss(counters)
    assert out["category"] == "actual_sources_not_usable"
    counters["n_stereo_any"] = 0
    counters["n_visible"] = 1
    out = w32.attribute_miss(counters)
    assert out["category"] == "no_distinct_usable_source_anywhere"


# ---------------------------------------------------------------------------
# Frozen analytic fixture B: incorrect / missing retained depth, and the
# transition hierarchy (each stage loses what the previous stage had)
# ---------------------------------------------------------------------------

def test_depth_pixel_accuracy_classification():
    scale, tau, voxel_mm = 100.0, 5.0, 1.0
    ok = w32.classify_depth_pixel(
        {"depth": 1.01, "valid": True, "support": 2}, 1.0, scale, tau, voxel_mm)
    assert ok["valid"] and ok["accurate_tau"] is True and ok["error_mm"] == pytest.approx(1.0)
    assert ok["accurate_2vox"] is True
    wrong = w32.classify_depth_pixel(
        {"depth": 1.20, "valid": True, "support": 1}, 1.0, scale, tau, voxel_mm)
    assert wrong["valid"] and wrong["accurate_tau"] is False  # 20 mm: wrong surface
    missing = w32.classify_depth_pixel(
        {"depth": 0.0, "valid": False, "support": 0}, 1.0, scale, tau, voxel_mm)
    assert missing["valid"] is False and missing["accurate_tau"] is False
    assert missing["error_mm"] is None  # missing is not 'inaccurate by infinity'
    absent = w32.classify_depth_pixel(None, 1.0, scale, tau, voxel_mm)
    assert absent["present"] is False


def test_attribution_hierarchy_precedence():
    base = {"n_visible": 3, "n_in_perview": 2, "n_stereo_actual": 1,
            "n_stereo_any": 1, "sweep_acc_stereo": True, "sweep_valid_stereo": True,
            "refined_acc_stereo": True, "refined_valid_stereo": True,
            "consistent_acc_stereo": True,
            "field_class": "field_supported_crossing_in_3x3x3",
            "w31_category": "missed_visible_inside_perview_range"}
    assert w32.attribute_miss(dict(base, n_visible=0))["category"] == "never_visible"
    assert w32.attribute_miss(dict(base, n_in_perview=0))["category"] == \
        "range_excluded_in_all_visible_views"
    c = dict(base, sweep_acc_stereo=False)
    assert w32.attribute_miss(c)["category"] == "sweep_depth_missing_or_inaccurate"
    assert w32.attribute_miss(c)["subtype"] == "sweep_valid_but_inaccurate_all_stereo_views"
    c = dict(base, sweep_acc_stereo=False, sweep_valid_stereo=False)
    assert w32.attribute_miss(c)["subtype"] == "sweep_missing_all_stereo_views"
    c = dict(base, refined_acc_stereo=False)
    assert w32.attribute_miss(c)["category"] == "refine_lost_accurate_sweep_depth"
    c = dict(base, consistent_acc_stereo=False)
    assert w32.attribute_miss(c)["category"] == "consistency_rejected_accurate_refined_depth"
    c = dict(base, field_class="field_present_but_no_supported_voxel_in_3x3x3")
    assert w32.attribute_miss(c)["category"] == "fusion_extraction_support_lost"
    assert w32.attribute_miss(base)["category"] == \
        "field_crossing_present_but_mesh_miss_unknown"


# ---------------------------------------------------------------------------
# Frozen analytic fixture C: consistency votes (production formula; revisit
# views vote per view id, distinct-centre agreement reported separately)
# ---------------------------------------------------------------------------

def test_consistency_vote_and_local_tol_hand_values():
    assert w32.classify_consistency_vote(10.0, 10.05, 0.1) == "agreement"
    assert w32.classify_consistency_vote(10.0, 9.0, 0.1) == "occluded"
    assert w32.classify_consistency_vote(10.0, 11.0, 0.1) == "mismatch"
    # spacing = z^2 (1/zmin - 1/zmax)/(planes-1); fallback wins when larger
    tol = w32.consistency_local_plane_tol(2.0, 1.0, 2.0, 64, 0.01)
    assert tol == pytest.approx(max(0.01, 4.0 * 0.5 / 63.0))
    assert w32.consistency_local_plane_tol(0.0, 1.0, 2.0, 64, 0.01) == 0.01


class _FakeMap:
    def __init__(self, depth=1.0, valid=True):
        self.header = {"width": 32, "height": 32, "min_depth": 0.5, "max_depth": 2.0}
        self._depth, self._valid = depth, valid

    def read_xy(self, x, y):
        return {"depth": self._depth, "valid": self._valid, "support": 1}


def _native_cam(centre):
    return {"R_wc": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            "t": [-centre[0], -centre[1], -centre[2]],
            "fx": 16.0, "fy": 16.0, "cx_imp": 15.5, "cy_imp": 15.5}


def test_vote_recomputation_counts_revisits_per_view_but_distinct_separately():
    centres = _centres({1: (0.0, 0.0, -2.0), 2: (0.0, 0.0, -2.0),
                        3: (0.0, 0.0, -2.0), 4: (0.5, 0.0, -2.0)})
    cams = {vid: _native_cam(c) for vid, c in centres.items()}
    maps = {vid: _FakeMap(1.0) for vid in centres}
    out = w32.recompute_votes(ref_id=1, x=16, y=16, refined_depth=1.0,
                              native_cams_by_id=cams, refined_maps=maps,
                              tol=0.02, min_agree=3, planes=64,
                              centres_by_id=centres)
    # production counts views 2,3,4 individually (revisit votes twice);
    # distinct-centre agreement is 2 (the shared centre once + view 4)
    assert out["votes"]["agreement"] == 3
    assert out["distinct_centre_agree"] == 2
    assert out["predicted_keep"] is True


# ---------------------------------------------------------------------------
# Frozen analytic fixture D: support lost before extraction (extractor rule)
# ---------------------------------------------------------------------------

def _field_blocks(values, block_size=2):
    arr = np.zeros(block_size ** 3, dtype=w32.TSDF_VOXEL_DT)
    for idx, (tsdf, weight, free) in values.items():
        arr[idx] = (tsdf, weight, free)
    return {(0, 0, 0): arr}


def test_tsdf_support_gate_mirrors_extractor_sample_rule():
    # centre voxel (local index for coord (1,1,1) in a 2-block at origin is
    # z*4+y*2+x = 7): crossing signs exist but weight 0.5 < min_weight 1.1,
    # so the extractor samples nothing there ("unsupported").
    vals = {7: (0.5, 0.5, 0), 6: (-0.5, 0.5, 0), 5: (-0.5, 0.5, 0), 3: (0.5, 0.5, 0)}
    nbhd = w32.field_neighbourhood(_field_blocks(vals), 2, (1, 1, 1), 1.1)
    assert nbhd["centre_supported"] is False
    assert nbhd["supported_crossing_edges_3x3x3"] == 0
    assert w32.classify_field(nbhd) == "field_present_but_no_supported_voxel_in_3x3x3"
    # same signs at weight >= 1.1: supported crossing appears
    vals = {7: (0.5, 2.0, 0), 6: (-0.5, 2.0, 0), 5: (-0.5, 2.0, 0), 3: (0.5, 2.0, 0)}
    nbhd = w32.field_neighbourhood(_field_blocks(vals), 2, (1, 1, 1), 1.1)
    assert nbhd["centre_supported"] is True
    assert nbhd["supported_crossing_edges_3x3x3"] > 0
    assert w32.classify_field(nbhd) == "field_supported_crossing_in_3x3x3"
    # no block at all in the neighbourhood: missing, bounded as such
    nbhd = w32.field_neighbourhood({}, 2, (5, 5, 5), 1.1)
    assert w32.classify_field(nbhd) == "field_missing_no_voxel_in_3x3x3"


# ---------------------------------------------------------------------------
# Frozen analytic fixture E: AMTS / AMDP random-access parsers (roundtrip)
# ---------------------------------------------------------------------------

def _write_amts(path, block_size=2):
    arr = np.zeros(block_size ** 3, dtype=w32.TSDF_VOXEL_DT)
    arr[1] = (0.25, 3.0, 7)   # coord (-1,0,4): key (-1,0,2), local (1,0,0) -> idx 1
    arr[0] = (-0.5, 1.0, 0)
    payload = struct.pack("<qqq", -1, 0, 2) + arr.tobytes()
    header = struct.pack("<IBI", 1, 0, 0)  # unused clarity bytes replaced below
    data = b"AMTS" + struct.pack("<I", 1) + struct.pack("<d", 0.01) \
        + struct.pack("<I", block_size) + struct.pack("<d", 0.03) \
        + struct.pack("<Q", 1) + payload \
        + struct.pack("<Q", w32.fnv1a(payload))
    path.write_bytes(data)
    return data


def test_amts_roundtrip_and_negative_floor_addressing(tmp_path):
    path = tmp_path / "field.tsdf"
    _write_amts(path)
    field = w32.parse_amts(path)
    assert field["voxel_size"] == pytest.approx(0.01)
    assert w32.field_voxel_at(field["blocks"], field["block_size"], (-1, 0, 4)) == (0.25, 3.0, 7)
    assert w32.field_voxel_at(field["blocks"], field["block_size"], (-2, 0, 4)) == (-0.5, 1.0, 0)
    assert w32.field_voxel_at(field["blocks"], field["block_size"], (9, 9, 9)) is None


def _write_amdp(path, width, height, depths):
    records = b""
    for d in depths:
        records += w32.AMDP_RECORD.pack(d, 1.0 / d if d else 0.0, 0.1, 0.2, 3, 2, 1)
    header = b"AMDP" + struct.pack("<I", 1)
    header += struct.pack("<Q", 7) + struct.pack("<Q", 1)
    header += struct.pack("<II", width, height) + struct.pack("<I", 1)
    header += struct.pack("<9d", 16.0, 16.0, 15.5, 15.5, 0, 0, 0, 0, 0)
    header += struct.pack("<9d", 1, 0, 0, 0, 1, 0, 0, 0, 1)
    header += struct.pack("<3d", 0.0, 0.0, 2.0)
    header += struct.pack("<Q", 1) + struct.pack("<d", 1.0)
    header += struct.pack("<d", 0.5) + struct.pack("<d", 2.0)
    header += struct.pack("<B", 0) + struct.pack("<Q", width * height)
    checksum = w32.fnv1a(records)
    path.write_bytes(header + records + struct.pack("<Q", checksum))
    return header, records


def test_amdp_random_access_and_corruption_refusal(tmp_path):
    path = tmp_path / "1.depth"
    _write_amdp(path, 4, 1, [1.0, 1.5, 0.0, 2.0])
    amap = w32.AmdpMap(path)
    assert amap.header["view_id"] == 7 and amap.header["pixel_count"] == 4
    assert amap.read_xy(1, 0)["depth"] == pytest.approx(1.5)
    assert amap.read_xy(1, 0)["support"] == 2
    assert amap.read_xy(2, 0)["valid"] is False  # depth 0 stored: not valid
    assert amap.validate_checksum() is True
    amap.close()
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(w32.AttributionRefusal) as caught:
        w32.parse_amdp_header(path)
    assert caught.value.code == "amdp_invalid"


# ---------------------------------------------------------------------------
# Frozen analytic fixture F: triangle crossings vs a true connected bridge,
# including a bridge with no interior vertex in the gap
# ---------------------------------------------------------------------------

SPHERES = {"main_center": [0.0, 0.0, 0.0], "main_radius": 75.0,
           "small_center": [0.0, 99.0, 0.0], "small_radius": 18.0}


def test_triangle_crossing_without_any_gap_vertex():
    # vertices at y=70,70,86: none inside the slab (75,81), yet the interior
    # passes the axis inside the slab -> vertex counting would miss this.
    tri = [(-20.0, 70.0, 0.0), (20.0, 70.0, 0.0), (0.0, 86.0, 0.0)]
    res = w32.triangle_crosses_gap_slab(tri, 75.0, 81.0, 10.0)
    assert res["has_vertex_in_slab_cylinder"] is False
    assert res["crosses"] is True
    assert res["min_radial_in_slab_mm"] == pytest.approx(0.0)


def test_radial_min_of_projected_triangle():
    assert w32.radial_min_of_triangle_xz(
        [(20.0, 0.0, 0.0), (30.0, 0.0, 0.0), (25.0, 0.0, 5.0)]) == pytest.approx(20.0)
    assert w32.radial_min_of_triangle_xz(
        [(-5.0, 0.0, -5.0), (5.0, 0.0, -5.0), (0.0, 0.0, 5.0)]) == pytest.approx(0.0)


def _bridge_mesh():
    # main shell quad-strip (y=75 edge verts are 2.6mm off the main shell),
    # one long bridge triangle (no vertex in the slab), small shell triangle.
    verts = [(-20.0, 68.0, 0.0), (20.0, 68.0, 0.0), (20.0, 75.0, 0.0),
             (-20.0, 75.0, 0.0), (0.0, 84.0, 0.0), (-10.0, 84.0, 0.0),
             (10.0, 84.0, 0.0)]
    tris = [(0, 1, 2), (0, 2, 3),          # main shell
            (3, 2, 4),                      # bridge: verts y=75,75,84 (none in slab)
            (4, 5, 6)]                      # small shell
    return verts, tris


def test_bridge_with_no_interior_vertex_is_a_true_connected_bridge():
    verts, tris = _bridge_mesh()
    assert not any(75.0 < v[1] < 81.0 for v in verts)  # no interior gap vertex
    out = w32.analyse_gap(verts, tris, verts, tris, SPHERES,
                          voxel_mm=2.0, gap_radial_max=10.0, tau_mm=5.0)
    assert out["vertices_in_gap_radial10"] == 0            # vertex counting sees nothing
    assert out["triangles_crossing_gap_slab_radial10"] >= 1
    assert out["triangles_crossing_without_vertex_in_gap"] >= 1
    assert out["bridge_sensitivities"]["2x_voxel"]["gap_bridge_exists"] is True


def test_floating_gap_triangle_is_not_a_bridge():
    # shells touched exactly at the poles (deviation 0); bridge triangle has
    # no vertex strictly inside the slab; floater sits >2mm off both shells
    verts = [(0.0, 75.0, 0.0), (-20.0, 68.0, 0.0), (20.0, 68.0, 0.0),
             (0.0, 81.0, 0.0), (-10.0, 84.0, 0.0), (10.0, 84.0, 0.0),
             (2.0, 77.0, 0.0), (-2.0, 78.0, 0.0), (0.0, 79.0, 2.0)]
    tris = [(0, 1, 2), (0, 3, 2), (3, 4, 5), (6, 7, 8)]
    out = w32.analyse_gap(verts, tris, verts, tris, SPHERES,
                          voxel_mm=1.0, gap_radial_max=10.0, tau_mm=5.0)
    floating = [c for c in out["largest_components_at_2x_voxel"] if c["triangles"] == 1]
    assert floating and floating[0]["gap_crossing_triangles"] == 1
    assert floating[0]["main_shell"] is False and floating[0]["small_shell"] is False
    # the connected bridge in the same mesh still counts; the floater adds nothing
    assert out["bridge_sensitivities"]["2x_voxel"]["gap_bridge_components"] == [0]


def test_merged_around_the_side_is_not_a_gap_bridge():
    # main and small shells in ONE component, joined only through a side
    # sheet held at z=30 (radial >= 30 wherever it crosses the slab in y):
    # parts merge topologically, but no triangle crosses the gap cylinder
    verts = [(0.0, 72.0, 0.0), (-20.0, 68.0, 0.0), (20.0, 68.0, 0.0),
             (30.0, 70.0, 30.0), (-30.0, 70.0, 30.0),
             (30.0, 88.0, 30.0), (-30.0, 88.0, 30.0),
             (0.0, 83.0, 0.0), (-10.0, 84.0, 0.0), (10.0, 84.0, 0.0)]
    tris = [(0, 1, 2),                 # main shell (max y = 72, below slab)
            (0, 3, 4),                 # connector below the slab
            (3, 4, 5), (4, 6, 5),      # side sheet, z=30 plane
            (5, 7, 8),                 # connector above the slab
            (7, 8, 9)]                 # small shell
    out = w32.analyse_gap(verts, tris, verts, tris, SPHERES,
                          voxel_mm=2.0, gap_radial_max=10.0, tau_mm=5.0)
    sens = out["bridge_sensitivities"]["2x_voxel"]
    assert sens["components_touching_both_shells"] >= 1   # merged
    assert sens["gap_bridge_exists"] is False             # but not through the gap
    assert out["triangles_crossing_gap_slab_radial10"] == 0


# ---------------------------------------------------------------------------
# Integration: tiny retained-shaped run tree (hole attributed to the field
# stage because every upstream map is accurate and the field is empty)
# ---------------------------------------------------------------------------

def _square(z, half=20.0):
    verts = [(-half, -half, z), (half, -half, z), (half, half, z), (-half, half, z)]
    return verts, [(0, 1, 2), (0, 2, 3)]


def _write_colmap_model(directory: Path, entries):
    directory.mkdir(parents=True, exist_ok=True)
    lines = ["# synthetic"]
    for image_id, name, centre in entries:
        lines.append("%d 1 0 0 0 %.17g %.17g %.17g 1 %s"
                     % (image_id, -centre[0], -centre[1], -centre[2], name))
        lines.append("")
    (directory / "images.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (directory / "cameras.txt").write_text(
        "1 PINHOLE 32 32 16 16 16 16\n", encoding="utf-8")
    (directory / "points3D.txt").write_text("# none\n", encoding="utf-8")


def _reference_document(names, centres):
    return {
        "selected_frames": names, "reference_focal_px": 16.0,
        "reference_principal_point_px": [16.0, 16.0],
        "camera_centers_mm": centres,
        "camera_rotation_camera_to_world": [
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] for _ in names],
        "units": "millimetres", "reference_width": 32, "reference_height": 32,
        "schema": "arcmesh-control-reference-frame-v1",
    }


def _integration_tree(tmp_path: Path, corrupt_refined_centre: bool = False):
    names = [f"view-{i:03d}.png" for i in range(1, 5)]
    centres_ref = [[-6.0, 0.0, -100.0], [6.0, 3.0, -90.0],
                   [0.0, -6.0, -110.0], [3.0, 6.0, -95.0]]
    scale = 100.0
    order = [2, 0, 3, 1]
    entries = [(pos + 1, names[idx], [c / scale for c in centres_ref[idx]])
               for pos, idx in enumerate(order)]
    model = tmp_path / "run" / "native" / "align"
    _write_colmap_model(model, entries)
    centres_native_by_id = {pos + 1: tuple(c / scale for c in centres_ref[idx])
                            for pos, idx in enumerate(order)}

    reference_path = tmp_path / "control" / "evaluation" / "reference-cameras.json"
    reference_path.parent.mkdir(parents=True)
    reference_path.write_text(json.dumps(_reference_document(names, centres_ref)), encoding="utf-8")

    truth_verts, truth_tris = _square(0.0)
    truth_path = tmp_path / "control" / "evaluation" / "truth.ply"
    write_ply(str(truth_path), truth_verts, truth_tris)

    recon_verts: list[tuple[float, float, float]] = []
    recon_tris: list[tuple[int, int, int]] = []
    for (x0, x1, y0, y1) in [(-0.20, -0.10, -0.20, 0.20), (0.10, 0.20, -0.20, 0.20),
                             (-0.10, 0.10, -0.20, -0.10), (-0.10, 0.10, 0.10, 0.20)]:
        base = len(recon_verts)
        recon_verts += [(x0, y0, 0.0), (x1, y0, 0.0), (x1, y1, 0.0), (x0, y1, 0.0)]
        recon_tris += [(base, base + 1, base + 2), (base, base + 2, base + 3)]
    mesh_path = tmp_path / "run" / "native" / "dense" / "mesh.ply"
    mesh_path.parent.mkdir(parents=True, exist_ok=True)
    write_ply(str(mesh_path), recon_verts, recon_tris)
    dense = mesh_path.parent

    model_doc = {"views": [{"id": pos + 1, "name": names[idx], "width": 32, "height": 32}
                           for pos, idx in enumerate(order)]}
    (dense / "model.json").write_text(json.dumps(model_doc), encoding="utf-8")

    views_range = []
    for pos in range(4):
        views_range.append({
            "view": pos + 1, "samples": 100, "used": 99, "coverage": 0.99,
            "source": "view-global", "range": [0.85, 1.15],
            "summary": {"min": 0.97, "q05": 0.99, "q25": 1.0, "q50": 1.0,
                        "q75": 1.0, "q95": 1.01, "max": 1.03},
            "rejected": {"non_finite": 0}})
    (dense / "depth-range.json").write_text(json.dumps({
        "policy": "robust-v1",
        "consensus": {"weak": False, "admitted_views": 4, "views_with_samples": 4,
                      "retained_low_views": 4, "retained_high_views": 4,
                      "global": [0.85, 1.15], "global_core": [0.9, 1.1],
                      "fallback": ""},
        "views": views_range}), encoding="utf-8")

    # stage records: sources recorded exactly as the recomputed rule gives
    stages = [{"name": "load-model", "fingerprint": "model:x", "detail": "", "artifacts": []}]
    for vid in range(1, 5):
        src = w32.recompute_sources(centres_native_by_id, vid, 2)
        for kind in ("depth", "refine"):
            stages.append({
                "name": f"{kind}-{vid}",
                "fingerprint": "x;planes=64;patch=2;min_support=1;sources_per_view=2",
                "detail": f"reference {vid}, sources {','.join(map(str, src))}, 100 of 1024 pixels valid",
                "artifacts": []})
    stages.append({"name": "consistency", "fingerprint": "x", "detail": "", "artifacts": []})
    (dense / "manifest.json").write_text(json.dumps({"stages": stages}), encoding="utf-8")
    (dense / "consistency.json").write_text(json.dumps({
        "min_agree": 3, "tolerance": 0.02, "tolerance_mode": "local-planes",
        "voxel": 0.01, "mode": "hard",
        "views": [{"view": i, "valid_before": 1024, "kept": 1024,
                   "rejected_insufficient_agree": 0, "rejected_visible_mismatch": 0,
                   "rejected_unproject_invalid": 0} for i in range(1, 5)],
        "votes": {"agreement": 0, "possible_occlusion": 0, "visible_mismatch": 0,
                  "no_observation": 0},
        "totals": {"valid_before": 4096, "kept": 4096,
                   "rejected_insufficient_agree": 0,
                   "rejected_visible_mismatch": 0, "rejected_unproject_invalid": 0}}),
        encoding="utf-8")
    (dense / "voxel.json").write_text(json.dumps(
        {"requested": 0, "derived": 0.01, "used": 0.01, "blocks": 0,
         "blocks_at_derived": 0, "ceiling": 350000, "coarsened": False,
         "warning": "", "depth_range": {"policy": "robust-v1",
                                        "min": 0.85, "max": 1.15}}), encoding="utf-8")
    (dense / "extract-support.json").write_text(json.dumps({
        "policy": {"least_support_weight": 1.1, "least_depth_views": 2},
        "components_before": 4, "components_after": 4, "removed_components": 0,
        "removed_faces": 0, "removed_vertices": 0, "removed_area": 0,
        "components": []}), encoding="utf-8")
    # empty field (0 blocks): every sample is field-missing by construction
    (dense / "field.tsdf").write_bytes(
        b"AMTS" + struct.pack("<I", 1) + struct.pack("<d", 0.01)
        + struct.pack("<I", 8) + struct.pack("<d", 0.03) + struct.pack("<Q", 0)
        + struct.pack("<Q", w32.fnv1a(b"")))

    # AMDP maps: constant plane depth per view (= -C_z native, identity R)
    for stage in ("depth", "depth-refined", "depth-consistent"):
        for vid in range(1, 5):
            cz = -centres_native_by_id[vid][2]
            path = dense / stage / f"{vid}.depth"
            path.parent.mkdir(parents=True, exist_ok=True)
            depths = [cz] * (32 * 32)
            if corrupt_refined_centre and stage == "depth-refined" and vid == 1:
                depths[16 * 32 + 16] = cz + 0.5  # exact pixel wrong, neighbours right
            records = b"".join(
                w32.AMDP_RECORD.pack(d, 1.0 / d, 0.0, 0.0, 0, 2, 1)
                for d in depths)
            t = [-centres_native_by_id[vid][0], -centres_native_by_id[vid][1],
                 -centres_native_by_id[vid][2]]
            header = b"AMDP" + struct.pack("<I", 1)
            header += struct.pack("<Q", vid) + struct.pack("<Q", 1)
            header += struct.pack("<II", 32, 32) + struct.pack("<I", 1)
            header += struct.pack("<9d", 16.0, 16.0, 15.5, 15.5, 0, 0, 0, 0, 0)
            header += struct.pack("<9d", 1, 0, 0, 0, 1, 0, 0, 0, 1)
            header += struct.pack("<3d", *t)
            header += struct.pack("<Q", 1) + struct.pack("<d", 1.0)
            header += struct.pack("<d", 0.85) + struct.pack("<d", 1.15)
            header += struct.pack("<B", 0) + struct.pack("<Q", 32 * 32)
            path.write_bytes(header + records
                             + struct.pack("<Q", w32.fnv1a(records)))

    control_path = tmp_path / "control" / "control.json"
    control_doc = {"kind": "synthetic_test_control", "expected": "positive",
                   "rig": {"width": 32, "height": 32}}
    control_path.write_text(json.dumps(control_doc), encoding="utf-8")
    return {"control_path": control_path, "control_doc": control_doc,
            "run_root": tmp_path / "run", "reference_path": reference_path,
            "truth_path": truth_path, "model_dir": model, "dense_dir": dense,
            "mesh_path": mesh_path}


def test_integration_tiny_run_tree_field_attribution(tmp_path):
    tree = _integration_tree(tmp_path)
    result = w32.audit_single(
        control_path=tree["control_path"], control_document=tree["control_doc"],
        run_root=tree["run_root"], reference_path=tree["reference_path"],
        truth_path=tree["truth_path"], model_dir=tree["model_dir"],
        dense_dir=tree["dense_dir"], mesh_path=tree["mesh_path"],
        results_path=None, samples=600, seed=12345, tau_mm=5.0)
    assert result["schema"] == w32.SCHEMA
    assert result["samples"]["total"] == 600
    assert result["samples"]["missed_at_tau"] > 0
    # dominant miss path: upstream maps accurate, empty field -> field stage
    # (a couple of samples sit on the truth diagonal edge, where the
    # pixel-centre first-hit rule can deny actual-source visibility)
    assert set(result["w32_missed_categories"]) <= {
        "fusion_extraction_support_lost", "actual_sources_not_usable"}
    assert result["w32_missed_categories"]["fusion_extraction_support_lost"] >= 40
    # vote recomputation validated against the retained consistent maps
    validation = result["vote_recomputation_validation"]
    assert validation["candidates"] > 0
    assert validation["match_fraction"] == pytest.approx(1.0)
    # W31 protocol reproduction inside the integration tree
    cats = result["w31_categories"]
    missed = result["samples"]["missed_at_tau"]
    breakdown_downstream = cats.get("missed_visible_inside_perview_range", 0)
    assert breakdown_downstream == missed  # hole samples are range-admissible in W31 terms
    # source selection: recorded == recomputed for every view (fail-closed check ran)
    assert all(c["recomputed_matches"] for c in result["source_selection"]["checks"])


def test_integration_neighbourhood_rescue_path(tmp_path):
    # Regression: a missed sample whose exact refined pixel is wrong but a
    # 3x3 neighbour is accurate must be counted as a neighbourhood rescue,
    # not crash the trace (stage-name key mapping).
    tree = _integration_tree(tmp_path / "corrupt", corrupt_refined_centre=True)
    result = w32.audit_single(
        control_path=tree["control_path"], control_document=tree["control_doc"],
        run_root=tree["run_root"], reference_path=tree["reference_path"],
        truth_path=tree["truth_path"], model_dir=tree["model_dir"],
        dense_dir=tree["dense_dir"], mesh_path=tree["mesh_path"],
        results_path=None, samples=600, seed=12345, tau_mm=5.0)
    rescues = [r for r in result["miss_records"]
               if r["neighbourhood_rescue_views"]["refined"] >= 1]
    assert rescues, "expected at least one neighbourhood-rescue miss record"
    # (no vote-validation assert here: the fixture's consistent map is not
    # actually recomputed from the corrupted refined map, by construction)
