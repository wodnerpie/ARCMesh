import json
import math
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[2] / "tools"
sys.path.insert(0, str(TOOLS))

import w31_geometry_audit as audit  # noqa: E402
import surface_score  # noqa: E402
from score_w2_mesh import write_ply  # noqa: E402


def _camera(width=100, height=100, fx=100.0, fy=100.0, cx=50.0, cy=50.0,
            center=(0.0, 0.0, 0.0), r_cw=None):
    return {
        "center": list(center),
        "R_cw": r_cw or [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "fx": fx, "fy": fy, "cx": cx, "cy": cy,
        "width": width, "height": height,
    }


def _square(z, half=10.0):
    verts = [(-half, -half, z), (half, -half, z), (half, half, z), (-half, half, z)]
    tris = [(0, 1, 2), (0, 2, 3)]
    return verts, tris


def _two_squares():
    front, ft = _square(10.0)
    back, bt = _square(20.0)
    verts = front + back
    tris = ft + [(a + 4, b + 4, c + 4) for a, b, c in bt]
    return verts, tris


# ---------------------------------------------------------------------------
# Analytic fixture 1: hidden back surface (occlusion population separation)
# ---------------------------------------------------------------------------

def test_hidden_back_surface_excluded_from_visible_but_not_all_vertex():
    # Half-size 4 keeps every vertex in-image for the all-vertex population:
    # front u = 50 +/- 40, back u = 50 +/- 20 (both inside [0,99]).
    front, ft = _square(10.0, half=4.0)
    back, bt = _square(20.0, half=4.0)
    verts = front + back
    tris = ft + [(a + 4, b + 4, c + 4) for a, b, c in bt]
    camera = _camera()
    # Independent expectation: front pixels centres with 10<=u<=90 are
    # columns/rows 10..89 (80x80 = 6400), all at cz=10 exactly; the back
    # square projects strictly inside that footprint and is occluded.
    zbuf, idbuf = audit.rasterize_visible(verts, tris, camera)
    depths = audit.visible_depths(zbuf)
    assert len(depths) == 80 * 80
    assert depths.min() == pytest.approx(10.0, abs=1e-9)
    assert depths.max() == pytest.approx(10.0, abs=1e-9)
    assert set(int(v) for v in idbuf.ravel()) == {0, 1, -1}  # only front triangles

    # All-vertex (W30) population: 4 vertices at 10 and 4 at 20 in this view.
    reference = {
        "focal": 100.0, "principal": [50.0, 50.0],
        "centers": [[0.0, 0.0, 0.0]],
        "rotations_cw": [[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]],
    }
    depths_all, counts = audit.all_vertex_depths(verts, reference, 100, 100)
    assert counts["included"] == 8
    assert sorted(depths_all) == [10.0] * 4 + [20.0] * 4
    stats = audit.depth_stats(depths_all)
    # median of [10x4,20x4] by W30 linear interpolation at position 3.5 is 15
    assert stats["q50"] == pytest.approx(15.0)
    assert stats["min"] == pytest.approx(10.0)
    assert stats["max"] == pytest.approx(20.0)


def test_quantile_linear_interpolation_matches_hand_values():
    values = [0.0, 10.0, 20.0, 30.0]
    assert audit.quantile(values, 0.0) == 0.0
    assert audit.quantile(values, 0.5) == pytest.approx(15.0)
    assert audit.quantile(values, 0.25) == pytest.approx(7.5)
    assert audit.quantile(values, 1.0) == 30.0


# ---------------------------------------------------------------------------
# Analytic fixture 2: genuine near / far clipping
# ---------------------------------------------------------------------------

def test_genuine_near_and_far_clipping_counts_are_exact():
    verts, tris = _square(10.0)
    zbuf, _ = audit.rasterize_visible(verts, tris, _camera())
    depths = audit.visible_depths(zbuf)
    assert audit.classify_depths_against_bounds(depths, 12.0, 18.0) == {
        "total": 10000, "below": 10000, "inside": 0, "above": 0,
        "below_fraction": 1.0, "above_fraction": 0.0, "inside_fraction": 0.0}
    far = audit.classify_depths_against_bounds(depths, 8.0, 9.0)
    assert far["above"] == 10000 and far["above_fraction"] == 1.0
    inside = audit.classify_depths_against_bounds(depths, 9.0, 11.0)
    assert inside["inside"] == 10000 and inside["inside_fraction"] == 1.0


def test_mixed_planes_clipping_fraction_is_half_by_construction():
    # Left half-plane (x<0) at z=10, right half-plane (x>=0) at z=20.
    # The shared edge projects at u=50; pixel centres are at j+0.5, so
    # exactly 50 columns fall on each side.
    left = [(-10.0, -10.0, 10.0), (0.0, -10.0, 10.0), (0.0, 10.0, 10.0), (-10.0, 10.0, 10.0)]
    right = [(0.0, -10.0, 20.0), (10.0, -10.0, 20.0), (10.0, 10.0, 20.0), (0.0, 10.0, 20.0)]
    verts = left + right
    tris = [(0, 1, 2), (0, 2, 3), (4, 5, 6), (4, 6, 7)]
    zbuf, _ = audit.rasterize_visible(verts, tris, _camera())
    depths = audit.visible_depths(zbuf)
    assert len(depths) == 10000
    result = audit.classify_depths_against_bounds(depths, 15.0, 25.0)
    assert result["below"] == 5000 and result["inside"] == 5000 and result["above"] == 0
    assert result["below_fraction"] == pytest.approx(0.5)


def test_triangle_crossing_near_plane_is_clipped_not_dropped_or_negative():
    verts = [(-20.0, -10.0, 10.0), (20.0, -10.0, 10.0), (0.0, 20.0, -5.0)]
    zbuf, _ = audit.rasterize_visible(verts, [(0, 1, 2)], _camera())
    depths = audit.visible_depths(zbuf)
    assert len(depths) > 0
    assert float(depths.min()) > audit.NEAR_EPS


# ---------------------------------------------------------------------------
# Analytic fixture 3: transformed world scale / pose
# ---------------------------------------------------------------------------

def _rot_z(deg):
    a = math.radians(deg)
    return [[math.cos(a), -math.sin(a), 0.0],
            [math.sin(a), math.cos(a), 0.0],
            [0.0, 0.0, 1.0]]


def _mat_vec(m, v):
    return [sum(m[i][j] * v[j] for j in range(3)) for i in range(3)]


def test_sim3_transformed_camera_z_scales_exactly():
    # Known Sim3 native->reference: scale 100, RotZ 90deg, translation t.
    r_sim = _rot_z(90.0)
    scale = 100.0
    trans = [10.0, -20.0, 5.0]
    alignment = {"scale": scale, "rotation": r_sim, "translation": trans}

    c_ref = [0.0, 0.0, -330.0]
    r_cw_ref = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    # Native camera is the exact Sim3 image of the reference camera:
    # C_nat = Sim3^-1(C_ref); R_cw_nat = R_sim^T R_cw_ref, hence
    # X_cam_nat = X_cam_ref / scale for every point (analytic identity).
    r_t = [[r_sim[j][i] for j in range(3)] for i in range(3)]
    c_nat = [v / scale for v in _mat_vec(r_t, [c_ref[i] - trans[i] for i in range(3)])]
    r_cw_nat = [[sum(r_t[i][k] * r_cw_ref[k][j] for k in range(3)) for j in range(3)]
                for i in range(3)]

    points_ref = [[0.0, 0.0, 0.0], [30.0, -10.0, 40.0], [-75.0, 60.0, -20.0]]
    points_nat = audit.invert_sim3(points_ref, alignment)
    # roundtrip
    back = audit.apply_sim3(points_nat, alignment)
    for a, b in zip(back, points_ref):
        assert list(a) == pytest.approx(b, abs=1e-9)

    cam_ref = _camera(center=c_ref, r_cw=r_cw_ref)
    cam_nat = _camera(center=c_nat, r_cw=r_cw_nat)
    _, _, = None, None
    coords_ref, _, _ = audit.project_points(points_ref, cam_ref)
    coords_nat, _, _ = audit.project_points(points_nat, cam_nat)
    for ref_row, nat_row in zip(coords_ref, coords_nat):
        assert nat_row == pytest.approx(ref_row / scale, abs=1e-12)


# ---------------------------------------------------------------------------
# Analytic fixture 4: shuffled view order + name-matched Sim3
# ---------------------------------------------------------------------------

def _write_colmap_model(directory: Path, entries):
    """entries: list of (image_id, name, centre) with identity rotation."""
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


def _reference_document(names, centres, focal=16.0):
    return {
        "selected_frames": names,
        "reference_focal_px": focal,
        "reference_principal_point_px": [16.0, 16.0],
        "camera_centers_mm": centres,
        "camera_rotation_camera_to_world": [
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] for _ in names],
        "units": "millimetres",
        "reference_width": 32, "reference_height": 32,
        "schema": "arcmesh-control-reference-frame-v1",
    }


def test_shuffled_view_order_recovers_sim3_by_name(tmp_path):
    names = [f"view-{i:03d}.png" for i in range(1, 9)]
    centres_ref = [[0.0, 0.0, 0.0], [100.0, 0.0, 40.0], [0.0, 50.0, 80.0],
                   [100.0, 50.0, 20.0], [30.0, 120.0, 60.0], [-40.0, 80.0, -30.0],
                   [150.0, 20.0, -50.0], [60.0, -70.0, 90.0]]
    # shuffle: image_id order differs from both name order and centre order
    order = [3, 0, 7, 1, 6, 2, 5, 4]
    entries = [(pos + 1, names[idx], centres_ref[idx]) for pos, idx in enumerate(order)]
    model = tmp_path / "model"
    _write_colmap_model(model, entries)
    reference_path = tmp_path / "reference-cameras.json"
    reference_path.write_text(
        json.dumps(_reference_document(names, centres_ref)), encoding="utf-8")

    native = audit.load_native_model(model)
    audit.check_exact_name_set(native["by_name"], names)
    # positional assumption would be wrong: id 1 is not names[0]
    assert native["by_name"][names[order[0]]]["image_id"] == 1
    assert names[order[0]] != names[0]

    reference = audit.load_reference(reference_path)
    sim3 = audit.compute_sim3(model, reference_path,
                              native_by_name=native["by_name"], reference=reference)
    assert sim3["alignment"]["scale"] == pytest.approx(1.0, abs=1e-9)
    assert sim3["alignment"]["center_residual_max"] == pytest.approx(0.0, abs=1e-9)
    # every per-view residual is by name, hence ~0 despite the shuffle
    assert all(row["center_residual_mm"] < 1e-9 for row in sim3["per_view_residuals"])


def test_missing_native_name_refuses_exact_set(tmp_path):
    names = [f"view-{i:03d}.png" for i in range(1, 5)]
    centres = [[0.0, 0.0, 0.0]] * 4
    _write_colmap_model(tmp_path / "model",
                        [(i + 1, names[i], centres[i]) for i in range(3)])  # one missing
    native = audit.load_native_model(tmp_path / "model")
    with pytest.raises(audit.AuditRefusal) as caught:
        audit.check_exact_name_set(native["by_name"], names)
    assert caught.value.code == "camera_name_set_mismatch"


def test_dimension_disagreement_refuses():
    with pytest.raises(audit.AuditRefusal) as caught:
        audit.establish_dimensions(
            reference_declared=(512, 512), control_rig=(256, 256),
            native_dims={(512, 512)}, model_json_dims=set(), amdp_dims=set())
    assert caught.value.code == "dimension_mismatch"
    with pytest.raises(audit.AuditRefusal) as caught:
        audit.establish_dimensions(
            reference_declared=None, control_rig=None,
            native_dims={(512, 512)}, model_json_dims=set(), amdp_dims=set())
    assert caught.value.code == "dimensions_unproven"


def test_invalid_depth_range_refuses():
    document = {
        "policy": "robust-v1",
        "consensus": {"weak": False, "views_with_samples": 1,
                      "global": [5.0, 5.0]},
        "views": [{"view": 1, "samples": 10, "used": 9,
                   "summary": {"q50": 5.0}, "range": [5.0, 5.0]}],
    }
    with pytest.raises(audit.AuditRefusal) as caught:
        audit.validate_depth_range(document, 1)
    assert caught.value.code == "depth_range_invalid"


def test_excluded_run_root_refuses(tmp_path):
    with pytest.raises(audit.AuditRefusal) as caught:
        audit._check_run_path_allowed(tmp_path / "positive-x.interrupted-v1")
    assert caught.value.code == "excluded_run_root"


# ---------------------------------------------------------------------------
# Pure classification: occlusion vs range clipping vs downstream hole
# ---------------------------------------------------------------------------

def test_miss_classification_categories():
    assert audit.classify_sample(
        hit=False, n_visible=0, n_inside_perview=0, n_inside_global=0,
        n_below_global=0, n_above_global=0) == "missed_never_visible"
    assert audit.classify_sample(
        hit=False, n_visible=3, n_inside_perview=1, n_inside_global=2,
        n_below_global=1, n_above_global=0) == "missed_visible_inside_perview_range"
    assert audit.classify_sample(
        hit=False, n_visible=2, n_inside_perview=0, n_inside_global=1,
        n_below_global=1, n_above_global=0) == "missed_visible_inside_global_only"
    assert audit.classify_sample(
        hit=False, n_visible=2, n_inside_perview=0, n_inside_global=0,
        n_below_global=2, n_above_global=0) == "missed_range_clipped_below_in_all_visible_views"
    assert audit.classify_sample(
        hit=False, n_visible=2, n_inside_perview=0, n_inside_global=0,
        n_below_global=1, n_above_global=1) == "missed_range_clipped_both_sides"
    assert audit.classify_sample(
        hit=True, n_visible=1, n_inside_perview=0, n_inside_global=0,
        n_below_global=1, n_above_global=0) == "covered_range_clipped_below_in_all_visible_views"


def test_sampler_matches_surface_score_and_returns_source_triangles():
    verts, tris = _two_squares()
    ours, sources = audit.sample_surface_with_triangles(verts, tris, 200, 999)
    theirs = surface_score.sample_surface(verts, tris, 200, 999)
    assert len(ours) == len(theirs) == 200
    for a, b in zip(ours, theirs):
        assert list(a) == pytest.approx(list(b), abs=1e-12)
    assert all(0 <= s < len(tris) for s in sources)
    # each sample lies in its source triangle's plane (z=10 or z=20 here)
    for point, src in zip(ours, sources):
        expected_z = 10.0 if src < 2 else 20.0
        assert point[2] == pytest.approx(expected_z)


def test_region_assignment_for_two_spheres():
    regions = [
        {"name": "small_part", "kind": "sphere", "centre": [0.0, 99.0, 0.0],
         "radius": 18.0, "radius_tolerance_factor": 1.01},
        {"name": "main_part", "kind": "sphere", "centre": [0.0, 0.0, 0.0],
         "radius": 75.0, "radius_tolerance_factor": 1.01},
    ]
    assert audit.assign_region((0.0, 117.0, 0.0), regions) == "small_part"
    assert audit.assign_region((0.0, 81.0, 0.0), regions) == "small_part"
    assert audit.assign_region((75.0, 0.0, 0.0), regions) == "main_part"
    assert audit.assign_region((0.0, 78.0, 0.0), regions) == "other"  # in the air gap


# ---------------------------------------------------------------------------
# Duplicate-pose views: AMDP corroborates, explicit records identify
# ---------------------------------------------------------------------------

def _write_amdp_header(path: Path, view_id: int, width: int, height: int,
                       r_wc, t):
    import struct
    payload = struct.pack("<4sI", b"AMDP", 1)
    payload += struct.pack("<Q", view_id) + struct.pack("<Q", 1)
    payload += struct.pack("<II", width, height) + struct.pack("<I", 1)
    payload += struct.pack("<9d", 16.0, 16.0, 15.5, 15.5, 0, 0, 0, 0, 0)
    payload += struct.pack("<9d", *[float(v) for row in r_wc for v in row])
    payload += struct.pack("<3d", *[float(v) for v in t])
    payload += struct.pack("<Q", 1) + struct.pack("<d", 1.0)
    payload += struct.pack("<d", 0.9) + struct.pack("<d", 1.1)
    payload += struct.pack("<B", 0) + struct.pack("<Q", width * height)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def test_duplicate_pose_views_are_corraborated_not_pose_identified(tmp_path):
    # names a/b share one pose (closed two-turn rig revisits a position);
    # c/d are distinct.  Identity poses: centre C => t=-C.
    entries = [(1, "a.png", [0.0, 0.0, -2.0]), (2, "b.png", [0.0, 0.0, -2.0]),
               (3, "c.png", [1.0, 0.0, -2.0]), (4, "d.png", [0.0, 1.0, -1.0])]
    model = tmp_path / "model"
    _write_colmap_model(model, entries)
    native = audit.load_native_model(model)
    dense = tmp_path / "dense"
    dense.mkdir()
    (dense / "model.json").write_text(json.dumps({
        "views": [{"id": i, "name": n, "width": 32, "height": 32}
                  for i, n, _c in entries]}), encoding="utf-8")
    depth = dense / "depth"
    for image_id, _name, centre in entries:
        _write_amdp_header(depth / f"{image_id}.depth", image_id, 32, 32,
                           [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                           [-centre[0], -centre[1], -centre[2]])
    frames = [n for _i, n, _c in entries]
    mapping = audit.establish_view_name_mapping(
        native_by_name=native["by_name"], frames=frames, dense_dir=dense)
    assert mapping["id_to_name"] == {1: "a.png", 2: "b.png", 3: "c.png", 4: "d.png"}
    assert mapping["amdp_pose_ambiguous_view_ids"] == [1, 2]
    assert mapping["duplicate_pose_groups"] == [["a.png", "b.png"]]
    assert "amdp_headers" not in mapping["sources_present"]

    # AMDP pose that does not match its assigned name must refuse.
    _write_amdp_header(depth / "3.depth", 3, 32, 32,
                       [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                       [0.0, -1.0, 1.0])  # d.png pose under c.png's id
    with pytest.raises(audit.AuditRefusal) as caught:
        audit.establish_view_name_mapping(
            native_by_name=native["by_name"], frames=frames, dense_dir=dense)
    assert caught.value.code == "view_mapping_unproven"


# ---------------------------------------------------------------------------
# Integration: tiny retained-shaped run tree, shuffled ids, scale 100
# ---------------------------------------------------------------------------

def _integration_tree(tmp_path: Path):
    names = [f"view-{i:03d}.png" for i in range(1, 5)]
    centres_ref = [[-6.0, 0.0, -100.0], [6.0, 3.0, -90.0],
                   [0.0, -6.0, -110.0], [3.0, 6.0, -95.0]]
    scale = 100.0  # native->reference; native centres are ref/100, identity rotation
    order = [2, 0, 3, 1]  # shuffled IMAGE_ID assignment
    entries = [(pos + 1, names[idx],
                [c / scale for c in centres_ref[idx]])
               for pos, idx in enumerate(order)]
    model = tmp_path / "run" / "native" / "align"
    _write_colmap_model(model, entries)
    # cameras.txt written by helper is 32x32 f=16, matching reference below

    reference_path = tmp_path / "control" / "evaluation" / "reference-cameras.json"
    reference_path.parent.mkdir(parents=True)
    reference_path.write_text(json.dumps(
        _reference_document(names, centres_ref)), encoding="utf-8")

    # truth: front plane z=0 (visible) with a central hole in the *reconstruction*
    # only, plus a back plane z=50 fully occluded from every camera.
    front, ft = _square(0.0, half=20.0)
    back, bt = _square(50.0, half=20.0)
    truth_verts = front + back
    truth_tris = ft + [(a + 4, b + 4, c + 4) for a, b, c in bt]
    truth_path = tmp_path / "control" / "evaluation" / "truth.ply"
    write_ply(str(truth_path), truth_verts, truth_tris)

    # reconstruction (native frame, scale 1/100): front plane made of 4 strips
    # leaving a central square hole |x|<6, |y|<6 (native units x0.01: centre
    # hole in mm terms |x|<0.06? -- use native coordinates directly below).
    # Build strips in mm then divide by scale.
    def strip(x0, x1, y0, y1):
        return [(-x1, -y1, 0.0), (-x0, -y1, 0.0), (-x0, -y0, 0.0)]  # placeholder replaced below
    # simpler: four rectangles as two triangles each, in native units
    rects = []
    # left strip x in [-0.20,-0.06], y in [-0.20,0.20]
    # right strip x in [0.06,0.20], y in [-0.20,0.20]
    # bottom strip x in [-0.06,0.06], y in [-0.20,-0.06]
    # top strip x in [-0.06,0.06], y in [0.06,0.20]
    for (x0, x1, y0, y1) in [(-0.20, -0.06, -0.20, 0.20), (0.06, 0.20, -0.20, 0.20),
                             (-0.06, 0.06, -0.20, -0.06), (-0.06, 0.06, 0.06, 0.20)]:
        rects.append((x0, x1, y0, y1))
    recon_verts: list[tuple[float, float, float]] = []
    recon_tris: list[tuple[int, int, int]] = []
    for (x0, x1, y0, y1) in rects:
        base = len(recon_verts)
        recon_verts += [(x0, y0, 0.0), (x1, y0, 0.0), (x1, y1, 0.0), (x0, y1, 0.0)]
        recon_tris += [(base, base + 1, base + 2), (base, base + 2, base + 3)]
    mesh_path = tmp_path / "run" / "native" / "dense" / "mesh.ply"
    mesh_path.parent.mkdir(parents=True)
    write_ply(str(mesh_path), recon_verts, recon_tris)

    dense = tmp_path / "run" / "native" / "dense"
    # dense model.json: views in IMAGE_ID order with names (shuffled proof)
    model_doc = {"views": [{"id": pos + 1, "name": names[idx], "width": 32, "height": 32}
                           for pos, idx in enumerate(order)]}
    (dense / "model.json").write_text(json.dumps(model_doc), encoding="utf-8")
    # depth-range: native plane depth is 100mm/100 = 1.0; range admits it
    views = []
    for pos, idx in enumerate(order):
        views.append({
            "view": pos + 1, "samples": 100, "used": 99, "coverage": 0.99,
            "source": "view-global", "range": [0.85, 1.15],
            "summary": {"min": 0.97, "q05": 0.99, "q25": 1.0, "q50": 1.0,
                        "q75": 1.0, "q95": 1.01, "max": 1.03},
            "rejected": {"non_finite": 0},
        })
    (dense / "depth-range.json").write_text(json.dumps({
        "policy": "robust-v1",
        "consensus": {"weak": False, "admitted_views": 4, "views_with_samples": 4,
                      "retained_low_views": 4, "retained_high_views": 4,
                      "global": [0.85, 1.15], "global_core": [0.9, 1.1],
                      "fallback": ""},
        "views": views}), encoding="utf-8")

    control_path = tmp_path / "control" / "control.json"
    control_doc = {"kind": "synthetic_test_control", "expected": "positive",
                   "rig": {"width": 32, "height": 32}}
    control_path.write_text(json.dumps(control_doc), encoding="utf-8")
    return {
        "control_path": control_path, "control_doc": control_doc,
        "run_root": tmp_path / "run", "reference_path": reference_path,
        "truth_path": truth_path, "model_dir": model, "dense_dir": dense,
        "mesh_path": mesh_path, "names": names, "order": order,
    }


def test_integration_tiny_run_tree(tmp_path):
    tree = _integration_tree(tmp_path)
    result = audit.audit_single(
        control_path=tree["control_path"], control_document=tree["control_doc"],
        run_root=tree["run_root"], reference_path=tree["reference_path"],
        truth_path=tree["truth_path"], model_dir=tree["model_dir"],
        dense_dir=tree["dense_dir"], mesh_path=tree["mesh_path"],
        results_path=None, samples=600, seed=12345, tau_mm=5.0)
    assert result["schema"] == audit.SCHEMA_AUDIT
    # mapping is by IMAGE_ID/model.json, not positional reference order
    mapping = result["camera_correspondence"]["view_id_to_name"]
    assert mapping[1] == tree["names"][tree["order"][0]]
    assert mapping[1] != tree["names"][0]
    # Sim3 scale is the known 100 (native->mm)
    assert result["sim3"]["alignment"]["scale"] == pytest.approx(100.0, rel=1e-9)
    # visible native depths are the front plane: ref cz 90..110mm / scale 100
    assert result["populations"]["visible_pixels_pooled_native"]["min"] == pytest.approx(0.90, abs=1e-9)
    assert result["populations"]["visible_pixels_pooled_native"]["max"] == pytest.approx(1.10, abs=1e-9)
    # all-vertex population includes the occluded back plane (max ref cz 160mm)
    assert result["populations"]["all_vertex_pooled_reference_mm"]["max"] == pytest.approx(160.0, abs=1e-9)
    # no visible pixel is clipped by either range
    assert result["clipping_native_frame"]["perview_outside_fraction"] == 0.0
    assert result["clipping_native_frame"]["global_outside_fraction"] == 0.0
    # misses exist (hole + occluded back plane) and are classified, with the
    # hole samples downstream (visible inside range) and back-plane samples
    # never visible; denominators sum exactly.
    cats = result["coverage_and_holes"]["sample_categories"]
    missed = result["coverage_and_holes"]["samples"]["missed_at_tau"]
    breakdown = result["coverage_and_holes"]["missed_breakdown"]
    assert missed > 0
    assert (breakdown["never_visible"] + breakdown["visible_inside_perview_range_at_least_once_downstream"]
            + breakdown["visible_inside_global_only"] + breakdown["range_clipped_in_all_visible_views"]) == missed
    assert breakdown["visible_inside_perview_range_at_least_once_downstream"] > 0
    assert breakdown["never_visible"] > 0
    assert breakdown["range_clipped_in_all_visible_views"] == 0
    assert sum(cats.values()) == 600
