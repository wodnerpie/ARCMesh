"""Analytic tests for the W46 viewpoint-warped correspondence diagnostic.

Synthetic fixtures only (no retained data), frozen before any retained
scoring:

  * identity parity: with identical source/target cameras the plane warp
    is exactly the W45 axis-aligned fixed-template comparison (also
    under distortion), for any plane;
  * discrimination: on a rendered textured tilted plane (and a rolled
    target camera) the warped matcher localizes and is credible where
    the unwarped W45 matcher is not; a distorted-camera translation
    scene also localizes;
  * negatives: shuffled wrong templates at the correct projected
    centre, a repeated twin patch (uniqueness) and flat sources are
    rejected;
  * structure: the plane normal comes only from supplied solved-track
    neighbour points (PCA), and the matcher accepts no truth input.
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

import w44_guided_completion as w44  # noqa: E402
import w45_corrected_correspondence as w45  # noqa: E402
import w46_warped_correspondence as w46  # noqa: E402

PIN64 = [100.0, 100.0, 32.0, 32.0, 0.0, 0.0, 0.0, 0.0, 0.0]
DISTORTED64 = [100.0, 100.0, 32.0, 32.0, 0.02, 0.001, 0.001, -0.002, 0.0005]
IDENT = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
P64 = np.array([0.0, 0.0, 3.0])


def _cam64(params=PIN64):
    return {"params9": list(params), "R": [list(r) for r in IDENT],
            "t": [0.0, 0.0, 0.0], "width": 64, "height": 64}


def _entry(vid, cam, lum, uv=None):
    return {"view": vid, "cam": cam, "lum": lum, "uv": uv}


def _cam_at(centre, R=IDENT, params=None, W=96, H=96):
    if params is None:
        params = [180.0, 180.0, W / 2.0, H / 2.0, 0, 0, 0, 0, 0]
    Rm = np.asarray(R, dtype=float)
    C = np.asarray(centre, dtype=float)
    return {"params9": list(params), "R": Rm.tolist(), "t": (-Rm @ C).tolist(),
            "width": W, "height": H}


def _look_at(centre, target):
    C = np.asarray(centre, dtype=float)
    fwd = np.asarray(target, dtype=float) - C
    fwd = fwd / np.linalg.norm(fwd)
    x = np.cross(np.array([0.0, 1.0, 0.0]), fwd)
    x = x / np.linalg.norm(x)
    y = np.cross(fwd, x)
    return np.stack([x, y, fwd], axis=0)


def _proj(cam, P):
    u, v, _z, ok, _i = w44.project_many(cam["params9"], cam["R"], cam["t"],
                                        np.asarray(P, dtype=float).reshape(1, 3),
                                        cam["width"], cam["height"])
    assert bool(ok[0])
    return float(u[0]), float(v[0])


def _texture(seed=0, n=241):
    rng = np.random.default_rng(seed)
    return rng.random((n, n))


def _render_on_plane(cam, origin, e1, e2, normal, tex, lo=-2.5, hi=2.5):
    """Render a textured plane through origin with tangents e1,e2."""
    W, H = cam["width"], cam["height"]
    fx, fy, cx, cy = cam["params9"][:4]
    uu, vv = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
    xn, yn, _ok = w44.undistort_points(cam["params9"], (uu - cx) / fx, (vv - cy) / fy)
    rays = np.stack([xn, yn, np.ones_like(xn)], axis=-1).reshape(-1, 3)
    Rm = np.asarray(cam["R"], dtype=float)
    dirs = rays @ Rm
    C = -Rm.T @ np.asarray(cam["t"], dtype=float)
    nrm = np.asarray(normal, dtype=float)
    O = np.asarray(origin, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = float(nrm @ (O - C)) / (dirs @ nrm)
    X = C[None, :] + lam[:, None] * dirs
    s = (X - O[None, :]) @ np.asarray(e1, dtype=float)
    t = (X - O[None, :]) @ np.asarray(e2, dtype=float)
    nt = tex.shape[0]
    vals, _ok2 = w44.bilinear_sample_many(
        tex, (s - lo) / (hi - lo) * (nt - 1), (t - lo) / (hi - lo) * (nt - 1))
    valid = np.isfinite(lam) & (lam > 0)
    return np.where(valid, vals, 0.0).reshape(H, W)


def _normalise(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def _tilted_scene(seed=7, roll_deg=0.0):
    P = np.array([0.10, 0.05, 3.0])
    n = _normalise([-0.45, 0.18, -0.875])          # points toward cameras
    e1 = _normalise(np.cross([0.0, 1.0, 0.0], n))
    e2 = np.cross(n, e1)
    tex = _texture(seed)
    src_dirs = [_normalise(n + 0.25 * e1 + 0.10 * e2),
                _normalise(n - 0.30 * e1 + 0.20 * e2),
                _normalise(n + 0.05 * e1 - 0.35 * e2)]
    src_cams = []
    for d in src_dirs:
        C = P + 3.0 * d
        src_cams.append(_cam_at(C, R=_look_at(C, P)))
    tgt_dir = _normalise(n + 1.9 * e1 + 0.5 * e2)  # ~63 deg from normal
    Ct = P + 3.0 * tgt_dir
    Rt = _look_at(Ct, P)
    if roll_deg:
        phi = math.radians(roll_deg)
        xr = math.cos(phi) * Rt[0] + math.sin(phi) * Rt[1]
        yr = -math.sin(phi) * Rt[0] + math.cos(phi) * Rt[1]
        Rt = np.stack([xr, yr, Rt[2]], axis=0)
    tgt_cam = _cam_at(Ct, R=Rt)
    # Solved-track neighbours on the same plane (centre point excluded).
    neigh = []
    for a in (-0.30, -0.15, 0.0, 0.15, 0.30):
        for b in (-0.30, -0.15, 0.0, 0.15, 0.30):
            if a == 0.0 and b == 0.0:
                continue
            neigh.append(P + a * e1 + b * e2)
    srcs = [_entry(2 + i, src_cams[i],
                   _render_on_plane(src_cams[i], P, e1, e2, n, tex),
                   uv=_proj(src_cams[i], P)) for i in range(3)]
    tgt = _entry(1, tgt_cam, _render_on_plane(tgt_cam, P, e1, e2, n, tex))
    centres = [w46.camera_centre(c) for c in src_cams]
    normal_est, _diag = w46.plane_normal_pca(np.array(neigh), P, centres)
    return P, tgt, srcs, normal_est, n, e1, e2, neigh


# ---------------------------------------------------------------------------
# Identity parity (pinhole and distorted).
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("params", [PIN64, DISTORTED64])
def test_identity_displacements_equal_offsets(params):
    cam = _cam64(params)
    n = _normalise([0.3, -0.2, -1.0])
    disp, ok, centre = w46.displacements_between(cam, (32.37, 31.62), cam, P64, n)
    assert bool(np.all(ok)) and centre is not None
    offs = w45.patch_offsets(2)
    assert float(np.max(np.abs(disp - offs))) < 1e-3


@pytest.mark.parametrize("params", [PIN64, DISTORTED64])
def test_identity_forward_surface_matches_w45(params):
    rng = np.random.default_rng(11)
    A = rng.random((64, 64)); B = rng.random((64, 64))
    cam = _cam64(params)
    uv = (32.37, 31.62)
    srcs = [_entry(2, cam, A.copy(), uv=uv), _entry(3, cam, A.copy(), uv=uv)]
    tgt = _entry(1, cam, B)
    n = _normalise([0.3, -0.2, -1.0])
    s46 = w46.forward_surface_warped(P64, tgt, srcs, n)
    s45 = w45.forward_surface(P64, tgt, srcs)
    assert s46["status"] == s45["status"] == "ok"
    assert np.allclose(s46["median_surface"], s45["median_surface"],
                       equal_nan=True, atol=1e-6)
    assert np.allclose(s46["per_view_costs"], s45["per_view_costs"],
                       equal_nan=True, atol=1e-6)


def test_identity_evaluation_matches_w45():
    rng = np.random.default_rng(13)
    A = rng.random((64, 64))
    cam = _cam64()
    srcs = [_entry(2, cam, A.copy(), uv=(32.0, 32.0)),
            _entry(3, cam, A.copy(), uv=(32.0, 32.0))]
    tgt = _entry(1, cam, A.copy())
    n = _normalise([0.3, -0.2, -1.0])
    r45 = w45.evaluate_pair_corrected(P64, tgt, srcs, point_id=1)
    r46 = w46.evaluate_pair_warped(P64, tgt, srcs, n, point_id=1)
    assert r45["credible"] is True and r46["credible"] is True
    assert r46["best_centre_subpixel"] == pytest.approx(
        r45["best_centre_subpixel"], abs=1e-6)
    assert r46["failure_category"] == r45["failure_category"] == "credible_match"


# ---------------------------------------------------------------------------
# Plane estimator + neighbour selection.
# ---------------------------------------------------------------------------

def test_plane_pca_recovers_normal_and_nearest_excludes_self():
    pts = []
    for a in (-0.3, -0.1, 0.1, 0.3):
        for b in (-0.2, 0.0, 0.2):
            pts.append([a, b, 3.0 + 0.5 * a - 0.25 * b])  # plane z=3+...
    pts = np.array(pts)
    # true normal of that plane: gradient direction ( -0.5, 0.25, 1 ) -> unit, flip toward centre below
    true_n = _normalise([-0.5, 0.25, 1.0])
    P = np.array([0.0, 0.0, 3.0])
    n_est, diag = w46.plane_normal_pca(pts, P, [np.array([0.0, 0.0, 0.0])])
    assert n_est is not None
    aligned = -true_n if float((-true_n) @ np.array([0.0, 0.0, -3.0])) > 0 else true_n
    # orient toward centre at origin (below plane): expect -true_n sign
    assert float(n_est @ (-true_n)) > 0.999
    assert diag["rms_to_plane"] < 1e-12
    # nearest neighbours: exclude self pid, take closest others
    positions = np.array([[0.0, 0.0, 3.0], [0.01, 0.0, 3.0], [1.0, 0.0, 3.0],
                          [0.02, 0.0, 3.0]])
    ids = [10, 11, 12, 13]
    got_pts, got_ids = w46.nearest_reliable_neighbours(positions, ids, P, 10, k=2)
    assert got_ids == [11, 13]


# ---------------------------------------------------------------------------
# Tilted / rolled discrimination.
# ---------------------------------------------------------------------------

def _cost_at_true_centre(surf, tgt_cam, P):
    ut, vt = _proj(tgt_cam, P)
    cx0, cy0 = surf["centre_x"], surf["centre_y"]
    dx, dy = int(round(ut)) - cx0, int(round(vt)) - cy0
    offs, med = surf["offsets"], surf["median_surface"]
    k = int(np.where((offs[:, 0] == dx) & (offs[:, 1] == dy))[0][0])
    return float(med[k]), (ut, vt)


def test_tilted_plane_warped_localizes_unwarped_does_not():
    P, tgt, srcs, n_est, n_true, _e1, _e2, _neigh = _tilted_scene()
    assert abs(float(n_est @ n_true)) > 0.999
    s46 = w46.forward_surface_warped(P, tgt, srcs, n_est)
    s45 = w45.forward_surface(P, tgt, srcs)
    c46, (ut, vt) = _cost_at_true_centre(s46, tgt["cam"], P)
    c45, _ = _cost_at_true_centre(s45, tgt["cam"], P)
    assert c46 < 0.30
    assert c45 > 0.35 and c45 > c46 + 0.5
    diag = s46["warp_diagnostics"]
    assert diag["warp_dev_max_px"] >= 1.0
    assert diag["angle_median_deg"] >= 20.0
    assert diag["scale_sv_min_median"] < 0.8
    rec46 = w46.evaluate_pair_warped(P, tgt, srcs, n_est, point_id=1)
    d46 = math.hypot(rec46["best_centre_subpixel"][0] - ut,
                     rec46["best_centre_subpixel"][1] - vt)
    assert d46 <= w46.LOC_TOL_PX
    assert rec46["credible"] is True
    rec45 = w45.evaluate_pair_corrected(P, tgt, srcs, point_id=1)
    d45 = (None if rec45.get("best_centre_subpixel") is None else
           math.hypot(rec45["best_centre_subpixel"][0] - ut,
                      rec45["best_centre_subpixel"][1] - vt))
    assert rec45["credible"] is False or (d45 is not None and d45 > w46.LOC_TOL_PX)
    rec46b = w46.evaluate_pair_warped(P, tgt, srcs, n_est, point_id=1)
    assert rec46b["best_centre_subpixel"] == rec46["best_centre_subpixel"]


def test_rolled_target_warped_localizes():
    P, tgt, srcs, n_est, _n, _e1, _e2, _neigh = _tilted_scene(seed=8, roll_deg=35.0)
    ut, vt = _proj(tgt["cam"], P)
    rec = w46.evaluate_pair_warped(P, tgt, srcs, n_est, point_id=1)
    assert rec["best_centre_subpixel"] is not None
    d = math.hypot(rec["best_centre_subpixel"][0] - ut,
                   rec["best_centre_subpixel"][1] - vt)
    assert d <= w46.LOC_TOL_PX
    assert rec["credible"] is True


def test_distorted_translation_scene_warped_localizes():
    tex = _texture(1, n=121)
    params = list(DISTORTED64)
    # 96x96 distorted cams (principal point at centre)
    params96 = [180.0, 180.0, 48.0, 48.0] + list(DISTORTED64[4:])
    ct = _cam_at((0, 0, 0), params=params96)
    centres = [(0.7, 0.25, 0), (-0.6, 0.35, 0)]
    cs = [_cam_at(c, params=params96) for c in centres]
    P = np.array([0.10, 0.05, 3.0])
    origin = P.copy()
    e1 = np.array([1.0, 0.0, 0.0]); e2 = np.array([0.0, 1.0, 0.0])
    nrm = np.array([0.0, 0.0, 1.0])
    tgt = _entry(1, ct, _render_on_plane(ct, origin, e1, e2, nrm, tex, lo=-2.0, hi=2.0))
    srcs = [_entry(2 + i, cs[i],
                   _render_on_plane(cs[i], origin, e1, e2, nrm, tex, lo=-2.0, hi=2.0),
                   uv=_proj(cs[i], P)) for i in range(2)]
    neigh = [P + np.array([a, b, 0.0])
             for a in (-0.3, -0.15, 0.15, 0.3) for b in (-0.3, -0.15, 0.15, 0.3)]
    n_est, _diag = w46.plane_normal_pca(
        np.array(neigh), P, [w46.camera_centre(c) for c in cs])
    assert n_est is not None
    ut, vt = _proj(ct, P)
    rec = w46.evaluate_pair_warped(P, tgt, srcs, n_est, point_id=1)
    assert rec["best_centre_subpixel"] is not None
    d = math.hypot(rec["best_centre_subpixel"][0] - ut,
                   rec["best_centre_subpixel"][1] - vt)
    assert d <= w46.LOC_TOL_PX


# ---------------------------------------------------------------------------
# Negatives: shuffled wrong templates, repeated twin, flat.
# ---------------------------------------------------------------------------

def test_shuffled_wrong_templates_at_correct_centre_rejected():
    P, tgt, srcs, n_est, _n, e1, e2, _neigh = _tilted_scene()
    Q = P + 0.35 * e1 + 0.10 * e2     # another point on the same plane
    wrong_srcs = [_entry(s["view"], s["cam"], s["lum"], uv=_proj(s["cam"], Q))
                  for s in srcs]
    rec = w46.evaluate_pair_warped(P, tgt, wrong_srcs, n_est, point_id=1)
    # search centre is the correct projected centre of P
    ut, vt = _proj(tgt["cam"], P)
    assert rec["centre_x"] == int(round(ut)) and rec["centre_y"] == int(round(vt))
    assert rec["credible"] is False


def test_wrong_template_identity_rejected():
    rng = np.random.default_rng(13)
    A = rng.random((64, 64))
    cam = _cam64()
    srcs = [_entry(2, cam, A.copy(), uv=(32.0, 32.0)),
            _entry(3, cam, A.copy(), uv=(32.0, 32.0))]
    Tw = rng.random((64, 64))
    Tw[30:35, 30:35] = 1.0 - A[30:35, 30:35]
    n = _normalise([0.3, -0.2, -1.0])
    rec = w46.evaluate_pair_warped(P64, _entry(1, cam, Tw), srcs, n, point_id=1)
    assert rec["credible"] is False


def test_repeated_twin_rejected_by_uniqueness():
    rng = np.random.default_rng(13)
    A = rng.random((64, 64))
    cam = _cam64()
    srcs = [_entry(2, cam, A.copy(), uv=(32.0, 32.0)),
            _entry(3, cam, A.copy(), uv=(32.0, 32.0))]
    Tt = rng.random((64, 64))
    Tt[30:35, 30:35] = A[30:35, 30:35]
    Tt[30:35, 36:41] = A[30:35, 30:35]            # repeated twin at +6 px
    n = _normalise([0.3, -0.2, -1.0])
    rec = w46.evaluate_pair_warped(P64, _entry(1, cam, Tt), srcs, n, point_id=1)
    assert rec["credible"] is False
    assert rec["gates"]["uniqueness_ok"] is False


def test_flat_sources_rejected():
    rng = np.random.default_rng(13)
    A = rng.random((64, 64))
    cam = _cam64()
    flat = [_entry(2, cam, np.full((64, 64), 0.5), uv=(32.0, 32.0)),
            _entry(3, cam, np.full((64, 64), 0.5), uv=(32.0, 32.0))]
    n = _normalise([0.3, -0.2, -1.0])
    rec = w46.evaluate_pair_warped(P64, _entry(1, cam, A), flat, n, point_id=1)
    assert rec["credible"] is False
    assert rec["failure_category"] == "insufficient_templates"


def test_strata_table_json_serializable():
    import json as _json
    rows = [
        {"localized": True, "credible": True,
         "warp_diagnostics": {"angle_median_deg": 10.0}},
        {"localized": False, "credible": False,
         "warp_diagnostics": {"angle_median_deg": 75.0}},
        {"localized": False, "credible": False, "warp_diagnostics": None},
    ]
    table = w46._strata_table(rows, "angle_median_deg", w46.ANGLE_BINS)
    _json.dumps(table, allow_nan=False)  # inf bin edge must serialize
    assert table["0"]["denominator"] == 1
    assert table["3"]["denominator"] == 1
    assert table["missing"]["denominator"] == 1
    assert table["3"]["bin"] == [60.0, "inf"]


def test_no_truth_leakage_structure():
    params = list(inspect.signature(w46.evaluate_pair_warped).parameters)
    assert params == ["P_pred", "target_entry", "source_entries", "plane_normal",
                      "plane_diag", "patch_radius", "search_r",
                      "centre_override", "point_id"]
    assert not any("truth" in p.lower() or "held" in p.lower() for p in params)
    fparams = list(inspect.signature(w46.forward_surface_warped).parameters)
    assert not any("truth" in p.lower() or "held" in p.lower() for p in fparams)
    # Behavioural: permuting neighbour order cannot change the plane normal
    # (up to the deterministic orientation sign), i.e. estimator input is
    # the neighbour set alone.
    _P, _tgt, srcs, n_est, _n, _e1, _e2, neigh = _tilted_scene()
    centres = [w46.camera_centre(s["cam"]) for s in srcs]
    shuffled = [neigh[i] for i in (5, 0, 23, 1, 9, 3, 17, 2, 21, 7, 13, 11,
                                   4, 19, 6, 15, 8, 22, 10, 14, 12, 20, 16, 18)]
    n2, _d = w46.plane_normal_pca(np.array(shuffled), _P, centres)
    assert float(np.max(np.abs(n2 - n_est))) < 1e-9
