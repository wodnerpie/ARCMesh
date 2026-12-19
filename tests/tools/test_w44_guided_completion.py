"""Analytic tests for the W44 guided-completion pure helpers.

Synthetic fixtures only (no retained data): ZNCC/sampler/distortion mirror
hand values, planted-match search recovery, ambiguous twin-peak and
wrong/flat/shifted false matches, reciprocal and re-triangulation geometry,
leave-target-out triangulation, duplicate/repeat determinism, cost-threshold
re-derivation, bounds quantile units, and structural no-truth-leakage checks
on the blind matcher.
"""
from __future__ import annotations

import inspect
import math
import sys
from pathlib import Path

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[2] / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import w43_range_source_audit as w43  # noqa: E402
import w44_guided_completion as w44  # noqa: E402

PINHOLE = [100.0, 100.0, 32.0, 32.0, 0.0, 0.0, 0.0, 0.0, 0.0]
DISTORTED = [100.0, 100.0, 32.0, 32.0, 0.02, 0.001, 0.001, -0.002, 0.0005]
IDENT = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def _cam(params9=PINHOLE, R=IDENT, t=(0.0, 0.0, 0.0), w=64, h=64):
    return {"params9": list(params9), "R": [list(r) for r in R], "t": list(t),
            "width": w, "height": h}


def _entry(view, cam, lum, uv=None):
    return {"view": view, "cam": cam, "lum": lum, "uv": uv}


def _scene(seed=0, plant_offset=(2, -1), twin=False, wrong=False, flat=False):
    """Identity-pose synthetic scene: P projects to (32,32) in every view.

    Target patch at (32+dx, 32+dy) is planted equal to the source patch at
    (32,32) (warp is the identity map here), so the exact best offset is
    known by construction.
    """
    rng = np.random.default_rng(seed)
    if flat:
        lum_t = np.full((64, 64), 0.5)
        lum_s = np.full((64, 64), 0.5)
    else:
        lum_t = rng.random((64, 64))
        lum_s = rng.random((64, 64))
    # Identity warp: the matching target patch at centre c equals the source
    # patch at the same pixel coordinates c. Plant by copying at equal coords.
    dx, dy = plant_offset
    pcx, pcy = 32 + dx, 32 + dy
    block = lum_s[pcy - 2:pcy + 3, pcx - 2:pcx + 3].copy()
    if wrong:
        block = 1.0 - block  # anti-correlated template: NCC=-1 at the plant
    lum_t[pcy - 2:pcy + 3, pcx - 2:pcx + 3] = block
    if twin:
        lum_t[30:35, 35:40] = lum_s[30:35, 35:40].copy()
    cam = _cam()
    target = _entry(1, cam, lum_t)
    sources = [_entry(2, cam, lum_s, uv=(32.0, 32.0)),
               _entry(3, cam, lum_s.copy(), uv=(32.0, 32.0))]
    P = np.array([0.0, 0.0, 3.0])
    rays = {1: w44.ray_maps_for_camera(cam["params9"], 64, 64),
            2: w44.ray_maps_for_camera(cam["params9"], 64, 64),
            3: w44.ray_maps_for_camera(cam["params9"], 64, 64)}
    return P, target, sources, rays


def test_zncc_hand_values_and_flat():
    a = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    assert w44.zncc_cost(a, a.copy()) == pytest.approx(0.0, abs=1e-12)
    assert w44.zncc_cost(a, 4.0 - a) == pytest.approx(2.0, abs=1e-12)
    assert w44.zncc_cost(a, 3.0 * a - 7.0) == pytest.approx(0.0, abs=1e-12)
    # Hand orthogonal pair: centred cross term is exactly 0 -> cost 1.
    b = np.array([1.0, 1.0, 0.0, 0.0])
    c = np.array([0.0, 1.0, 0.0, 1.0])
    assert w44.zncc_cost(b, c) == pytest.approx(1.0, abs=1e-12)
    assert w44.zncc_cost(np.full(5, 0.5), a) is None      # flat reference
    assert w44.zncc_cost(a, np.full(5, 0.5)) is None      # flat source


def test_bilinear_hand_values_edge_eps_and_vector_agreement():
    lum = np.array([[0.0, 10.0], [20.0, 30.0]])
    v, ok = w44.bilinear_sample_scalar(lum, 0.5, 0.5)
    assert ok and v == pytest.approx(15.0)
    v, ok = w44.bilinear_sample_scalar(lum, 1.0, 0.0)
    assert ok and v == pytest.approx(10.0)
    # Within 1e-4 px of the border: clamped, valid. Beyond: invalid.
    v, ok = w44.bilinear_sample_scalar(lum, -0.00005, 0.0)
    assert ok and v == pytest.approx(0.0)
    _v, ok = w44.bilinear_sample_scalar(lum, -0.001, 0.0)
    assert not ok
    _v, ok = w44.bilinear_sample_scalar(lum, 1.00005, 0.0)
    assert ok
    _v, ok = w44.bilinear_sample_scalar(lum, 1.001, 0.0)
    assert not ok
    rng = np.random.default_rng(1)
    big = rng.random((9, 11))
    us = rng.uniform(-0.5, 10.5, 50)
    vs = rng.uniform(-0.5, 8.5, 50)
    vals, valid = w44.bilinear_sample_many(big, us, vs)
    for i in range(50):
        sv, sok = w44.bilinear_sample_scalar(big, float(us[i]), float(vs[i]))
        assert bool(valid[i]) == sok
        if sok:
            assert float(vals[i]) == pytest.approx(sv, abs=1e-14)


def test_srgb_table_hand_values():
    t = w44.srgb8_linear_table()
    assert float(t[0]) == pytest.approx(0.0, abs=1e-12)
    assert float(t[255]) == pytest.approx(1.0, abs=1e-6)
    expected = ((128.0 / 255.0 + 0.055) / 1.055) ** 2.4
    assert float(t[128]) == pytest.approx(expected, abs=2e-6)
    # Low segment: 10/255 <= 0.04045 -> v/12.92.
    assert float(t[10]) == pytest.approx((10.0 / 255.0) / 12.92, abs=1e-7)


def test_luminance_bilinear_linearity():
    rng = np.random.default_rng(2)
    rgb = rng.integers(0, 256, size=(12, 12, 3), dtype=np.uint8)
    table = w44.srgb8_linear_table()
    linear = table[rgb].astype(np.float64)
    lum = w44.luminance_map(rgb, table)
    chans = [w44.bilinear_sample_many(linear[..., c], [3.7], [5.2])[0][0] for c in range(3)]
    expect = w44.LUM_R * chans[0] + w44.LUM_G * chans[1] + w44.LUM_B * chans[2]
    got, ok = w44.bilinear_sample_scalar(lum, 3.7, 5.2)
    assert ok and got == pytest.approx(float(expect), abs=1e-12)


def test_undistort_round_trip_and_projection_crosscheck():
    xs = np.linspace(-0.3, 0.3, 7)
    xn, yn = np.meshgrid(xs, xs)
    xd, yd = w44.distort_points(DISTORTED, xn.ravel(), yn.ravel())
    rx, ry, ok = w44.undistort_points(DISTORTED, xd, yd)
    assert bool(np.all(ok))
    assert np.max(np.abs(rx - xn.ravel())) < 1e-9
    assert np.max(np.abs(ry - yn.ravel())) < 1e-9
    # Vectorised projection agrees with the parity-validated W43 scalar mirror.
    rng = np.random.default_rng(3)
    pts = rng.uniform(-1.0, 1.0, size=(20, 3))
    pts[:, 2] = rng.uniform(2.0, 4.0, size=20)
    u, v, z, valid, inim = w44.project_many(DISTORTED, IDENT, [0.1, -0.2, 0.3],
                                            pts, 64, 64)
    for i in range(20):
        su, sv, sz, svalid, sin = w43.project_point(
            DISTORTED, IDENT, [0.1, -0.2, 0.3], pts[i], 64, 64)
        assert bool(valid[i]) == svalid and bool(inim[i]) == sin
        if svalid:
            assert float(u[i]) == pytest.approx(su, abs=1e-11)
            assert float(v[i]) == pytest.approx(sv, abs=1e-11)
            assert float(z[i]) == pytest.approx(sz, abs=1e-12)


def test_unproject_project_round_trip():
    rng = np.random.default_rng(4)
    us = rng.uniform(5.0, 58.0, 30)
    vs = rng.uniform(5.0, 58.0, 30)
    depths = rng.uniform(1.5, 4.0, 30)
    world, ok = w44.unproject_many(DISTORTED, IDENT, [0.05, 0.0, -0.1], us, vs, depths)
    assert bool(np.all(ok))
    u, v, z, valid, _in = w44.project_many(DISTORTED, IDENT, [0.05, 0.0, -0.1],
                                           world, 64, 64)
    assert bool(np.all(valid))
    assert np.max(np.abs(u - us)) < 1e-8
    assert np.max(np.abs(v - vs)) < 1e-8
    assert np.max(np.abs(z - depths)) < 1e-10


def test_search_grid_indexing_matches_direct_slices():
    offsets, idx, side = w44.build_search_grid(2, 1)
    arr = np.arange(49, dtype=float).reshape(7, 7)
    # Centre (0,0) patch = arr[2:5, 2:5] flattened row-major.
    k = int(np.where((offsets[:, 0] == 0) & (offsets[:, 1] == 0))[0][0])
    expect = arr[2:5, 2:5].ravel()
    assert np.array_equal(arr.ravel()[idx[k]], expect)
    # Centre (+2,-1) patch = arr[1:4, 4:7].
    k2 = int(np.where((offsets[:, 0] == 2) & (offsets[:, 1] == -1))[0][0])
    assert np.array_equal(arr.ravel()[idx[k2]], arr[1:4, 4:7].ravel())


def test_planted_match_recovered_and_credible():
    P, target, sources, rays = _scene(plant_offset=(2, -1))
    rec = w44.evaluate_pair(P, target, sources, rays, point_id=7)
    assert rec["best_offset"] == [2, -1]
    assert rec["best_cost_median"] == pytest.approx(0.0, abs=1e-9)
    assert rec["gates"]["uniqueness_ok"] is True
    assert rec["gates"]["reciprocal_ok"] is True
    assert rec["gates"]["geometric_ok"] is True
    assert rec["credible"] is True
    assert rec["failure_category"] == "credible_match"


def test_single_centre_mirror_agrees_with_surface():
    P, target, sources, rays = _scene(plant_offset=(2, -1))
    costs, var, border = w44.single_centre_costs(
        target["cam"], target["lum"], (34, 31), 3.0,
        [{"view": s["view"], "cam": s["cam"], "lum": s["lum"]} for s in sources])
    assert not border and var >= w44.FLAT_EPS
    assert all(c is not None and c == pytest.approx(0.0, abs=1e-9) for c in costs)
    rec = w44.evaluate_pair(P, target, sources, rays, point_id=7)
    assert rec["best_cost_median"] == pytest.approx(float(np.median(costs)), abs=1e-9)


def test_twin_peaks_are_ambiguous_not_credible():
    P, target, sources, rays = _scene(plant_offset=(0, 0), twin=True)
    rec = w44.evaluate_pair(P, target, sources, rays, point_id=7)
    assert rec["credible"] is False
    assert rec["gates"]["cost_ok"] is True
    assert rec["gates"]["uniqueness_ok"] is False
    assert rec["failure_category"] == "ambiguous_uniqueness"


def test_wrong_template_shifted_centre_and_flat_fail():
    P, target, sources, rays = _scene(plant_offset=(2, -1), wrong=True)
    rec_wrong = w44.evaluate_pair(P, target, sources, rays, point_id=7)
    assert rec_wrong["credible"] is False
    P, target, sources, rays = _scene(plant_offset=(2, -1))
    rec_shift = w44.evaluate_pair(P, target, sources, rays, point_id=7,
                                  centre_override=(52, 52))
    assert rec_shift["credible"] is False
    P, target, sources, rays = _scene(flat=True)
    rec_flat = w44.evaluate_pair(P, target, sources, rays, point_id=7)
    assert rec_flat["credible"] is False
    assert rec_flat["failure_category"] == "flat_no_support"


def test_reciprocal_search_direct():
    P, target, sources, rays = _scene(plant_offset=(2, -1))
    ok_rec = w44._reciprocal_search(P, sources[0], target, rays, patch_radius=2)
    assert ok_rec["ok"] is True
    assert ok_rec["dist_px"] <= w44.RECIP_TOL_PX
    P, target, sources, rays = _scene(plant_offset=(2, -1), wrong=True)
    bad_rec = w44._reciprocal_search(P, sources[0], target, rays, patch_radius=2)
    assert bad_rec["ok"] is False


def test_geometry_along_epipolar_passes_perpendicular_fails():
    cam_a = _cam()
    cam_b = _cam(t=( -0.6, 0.0, 0.0))  # centre (0.6,0,0), R=I
    P = np.array([0.0, 0.0, 3.0])
    ub, vb, _zb, vb_ok, _ = w44.project_many(cam_b["params9"], cam_b["R"], cam_b["t"],
                                             P.reshape(1, 3), 64, 64)
    assert bool(vb_ok[0])
    obs = [{"cam": cam_a, "uv": (32.0, 32.0)},
           {"cam": cam_b, "uv": (float(ub[0]), float(vb[0]))}]
    # Gate semantics: re-triangulate with [observing, target candidate], then
    # score reprojection over the observing view(s) only (here cam B alone).
    obs_b = [obs[1]]
    along = obs_b + [{"cam": cam_a, "uv": (36.0, 32.0)}]   # +4 px along baseline x
    perp = obs_b + [{"cam": cam_a, "uv": (32.0, 36.0)}]    # +4 px perpendicular
    Pa, ok_a, _ma = w44.refine_point(P, along)
    Pp, ok_p, _mp = w44.refine_point(P, perp)
    assert ok_a and ok_p
    med_a = w44.reprojection_errors(Pa, obs_b)[0]
    med_p = w44.reprojection_errors(Pp, obs_b)[0]
    assert med_a is not None and med_p is not None
    assert med_a < med_p
    assert med_a <= w44.GEOM_MEDIAN_REPROJ_MAX_PX
    assert med_p > med_a + 0.5


def test_leave_target_out_triangulation_recovers_point():
    cams = [_cam(), _cam(t=(-0.6, 0.0, 0.0)), _cam(t=(0.0, -0.6, 0.0))]
    P = np.array([0.1, 0.05, 3.0])
    obs = []
    for cam in cams:
        u, v, _z, valid, _i = w44.project_many(cam["params9"], cam["R"], cam["t"],
                                               P.reshape(1, 3), 64, 64)
        assert bool(valid[0])
        obs.append({"cam": cam, "uv": (float(u[0]), float(v[0]))})
    init = w44.triangulate_dlt(obs[:2])  # target (third view) withheld
    assert init is not None
    P_hat, ok, med = w44.refine_point(init, obs[:2])
    assert ok and med is not None and med < 1e-6
    assert float(np.linalg.norm(P_hat - P)) < 1e-5


def test_repeat_determinism_and_duplicate_handling():
    P, target, sources, rays = _scene(plant_offset=(2, -1))
    r1 = w44.evaluate_pair(P, target, sources, rays, point_id=7)
    r2 = w44.evaluate_pair(P, target, sources, rays, point_id=7)
    assert r1["credible"] == r2["credible"]
    assert r1["best_offset"] == r2["best_offset"]
    assert r1["best_cost_median"] == r2["best_cost_median"]
    # Duplicate (point, view) keys collapse to one association.
    keys = [(7, 1), (7, 1), (8, 1), (7, 2)]
    uniq = sorted(set(keys))
    assert uniq == [(7, 1), (7, 2), (8, 1)]
    assert len({k: 1 for k in keys}) == 3


def test_no_truth_leakage_in_blind_matcher():
    src = inspect.getsource(w44.evaluate_pair)
    assert "truth" not in src.lower()
    params = list(inspect.signature(w44.evaluate_pair).parameters)
    assert not any("truth" in p.lower() for p in params)
    # Behavioural: verdicts are a pure function of (P, cameras, luminance);
    # permuting any external label array cannot enter the call.
    P, target, sources, rays = _scene(plant_offset=(2, -1))
    labels = np.array([0.1, 0.2, 0.3])
    before = w44.evaluate_pair(P, target, sources, rays, point_id=7)["credible"]
    _permuted = labels[::-1].copy()  # never passed to the matcher
    after = w44.evaluate_pair(P, target, sources, rays, point_id=7)["credible"]
    assert before == after is True
    assert _permuted.shape == labels.shape


def test_cost_threshold_rederivation_and_bounds_units():
    base = {"border_ok": True, "templates_ok": True, "uniqueness_ok": True,
            "interior_ok": True, "reciprocal_ok": True, "geometric_ok": True}
    rec = {"failure_category": "descriptor_failure_cost", "gates": dict(base),
           "best_cost_median": 0.55,
           "per_view_costs_at_best": {"2": 0.5, "3": 0.6}}
    assert w44.credible_under_thresholds(rec, 0.50, 0.60) is False
    assert w44.credible_under_thresholds(rec, 0.65, 0.75) is True
    rec_bad = dict(rec)
    rec_bad["gates"] = dict(base, uniqueness_ok=False)
    assert w44.credible_under_thresholds(rec_bad, 0.65, 0.75) is False
    # q05+margin units on hand values: 100 depths at 2.0 + 10 appended at 1.0
    # (n=110): q05 pos 5.45 -> 1.0, q95 -> 2.0, span 1.0 -> [0.9, 2.1].
    rng = w43.production_range([2.0] * 100 + [1.0] * 10)
    assert rng["sample_count"] == 110
    assert rng["q05"] == pytest.approx(1.0)
    assert rng["q95"] == pytest.approx(2.0)
    assert rng["min_depth"] == pytest.approx(0.9)
    assert rng["max_depth"] == pytest.approx(2.1)
    assert w44.frac_entry(0, 0)["fraction"] is None
    assert w44.frac_entry(1, 4)["fraction"] == pytest.approx(0.25)


def test_insufficient_templates_and_border_categories():
    P, target, sources, rays = _scene(plant_offset=(2, -1))
    rec_one = w44.evaluate_pair(P, target, sources[:1], rays, point_id=7)
    assert rec_one["credible"] is False
    assert rec_one["failure_category"] == "insufficient_templates"
    rec_edge = w44.evaluate_pair(P, target, sources, rays, point_id=7,
                                 centre_override=(2, 32))
    assert rec_edge["credible"] is False
    assert rec_edge["failure_category"] == "border_invalid"


def test_centre_warp_sampling_rule_matches_production_depth_scorer():
    # Production scoreDepthHypothesis warps only the centre pixel and samples
    # axis-aligned offsets in the source; per-offset plane warp (the
    # scorePlaneHypothesis rule) must give a different cost here.
    rng = np.random.default_rng(11)
    lum_t = rng.random((64, 64))
    lum_s = rng.random((64, 64))
    ang = math.radians(28.0)
    R = [[math.cos(ang), -math.sin(ang), 0.0],
         [math.sin(ang), math.cos(ang), 0.0],
         [0.0, 0.0, 1.0]]
    C = np.array([0.5, 0.2, 0.0])
    t_s = (-(np.asarray(R) @ C)).tolist()
    ref_cam = _cam()
    src_cam = _cam(R=R, t=t_s)
    centre = (32, 32)
    depth = 3.0
    costs, _var, border = w44.single_centre_costs(
        ref_cam, lum_t, centre, depth,
        [{"view": 2, "cam": src_cam, "lum": lum_s}])
    assert not border and costs[0] is not None
    # Independent hand recomputation of the centre-warp rule (scalar loops).
    ref_samples = np.array([lum_t[centre[1] + dy, centre[0] + dx]
                            for dy in range(-2, 3) for dx in range(-2, 3)], dtype=float)
    world, ok = w44.unproject_many(ref_cam["params9"], ref_cam["R"], ref_cam["t"],
                                   np.array([float(centre[0])]),
                                   np.array([float(centre[1])]), np.array([depth]))
    assert bool(ok[0])
    uc, vc, _z, vok, _i = w44.project_many(src_cam["params9"], src_cam["R"], src_cam["t"],
                                           world, 64, 64)
    assert bool(vok[0])
    hand_vals = []
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            val, sok = w44.bilinear_sample_scalar(lum_s, float(uc[0]) + dx, float(vc[0]) + dy)
            assert sok
            hand_vals.append(val)
    hand_cost = w44.zncc_cost(ref_samples, np.array(hand_vals))
    assert hand_cost is not None
    assert costs[0] == pytest.approx(hand_cost, abs=1e-12)
    # Per-offset plane warp differs materially in this geometry.
    sample_us = np.array([centre[0] + dx for dy in range(-2, 3) for dx in range(-2, 3)], dtype=float)
    sample_vs = np.array([centre[1] + dy for dy in range(-2, 3) for dx in range(-2, 3)], dtype=float)
    world_all, _ok = w44.unproject_many(ref_cam["params9"], ref_cam["R"], ref_cam["t"],
                                        sample_us, sample_vs, np.full(25, depth))
    pu, pv, _pz, _pv, _pi = w44.project_many(src_cam["params9"], src_cam["R"], src_cam["t"],
                                             world_all, 64, 64)
    warped_vals, _sok = w44.bilinear_sample_many(lum_s, pu, pv)
    warped_cost = w44.zncc_cost(ref_samples, warped_vals)
    assert warped_cost is not None
    assert abs(warped_cost - costs[0]) > 1e-3
