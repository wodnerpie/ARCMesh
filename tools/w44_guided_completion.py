#!/usr/bin/env python3
"""W44 evaluation-only guided sparse-track completion diagnostic (frozen method).

Question (from W43): the 209 W37 excluded primaries sit where reliable
projected-but-unobserved tracks exist (178/209) but were never observed in
views 5/7/17/18.  Are those tracks independently matchable to the target
views from the retained W36 RGB + solved sparse geometry alone?

Method (frozen before any retained photometric scoring; see
PREREGISTRATION.json in the evidence directory):

  * Blind enumeration first.  Every reliable point (track>=3, parallax>=5deg,
    error<=1px -- the frozen W43 convention) that is NOT observed in an
    affected target view (5/7/17/18) but projects validly/in-image into it
    is an eligible (point ID, target view) pair, deduplicated.  Matching is
    computed over ALL eligible pairs without any truth input; the W43
    subset (supporters of the 209 excluded pixels, recomputed post hoc
    from W37 truth_z) is labelled only afterwards and never influences
    candidate generation, search centres, depths or templates.
  * Photometric evidence is a validated Python mirror of the production
    native scorer (src/geometry/sweep.cpp scoreDepthHypothesis +
    makeReferencePatch, src/geometry/camera.cpp project/unproject,
    src/image/color.cpp sRGB table): 5x5 integer-centre luminance patches
    (Rec.709 weights on linear-light RGB, flatVarianceEpsilon 1e-8),
    fronto-parallel warp at the predicted camera-z depth, bilinear source
    sampling with the production 1e-4 px edge rule, per-source cost
    1-NCC.  Aggregation over independent observing views uses the median
    (production returns the mean; the mean is reported as a sensitivity).
    The mirror has no occlusion maps, so per-source costs at occluded
    sources are scored here where production skipped them; the parity
    gate therefore compares only sources production scored.  Parity gate
    (fail closed): recomputed per-source costs must match the retained
    W37 control winner costs (every 10th control, winner depth, actual
    chosen sources) before any W44 matching is reported.
  * Bounded local search: integer centres within SEARCH_R of the rounded
    projected location at the predicted depth.  A pair is a credible
    match only if ALL frozen gates pass: >=2 independent observing views;
    median cost and per-view agreement; uniqueness margin over the best
    peak outside a 3 px exclusion; interior peak (not on the window
    edge); reciprocal search (closest-view reference, target source)
    best within tolerance of the observed location; and multi-view
    re-triangulation consistency (median observing reprojection after
    re-triangulating with the target candidate).
  * Controls (same gates): observed positives with the target view
    withheld from both templates and the point estimate (leave-target-out
    DLT+Gauss-Newton triangulation; residual init/projection leakage is
    nil by construction and the stored-point leaked variant is reported
    as an upper-bound sensitivity); wrong-point templates; shifted
    centres; occluded (dense-front-surface) pairs from the blind pool;
    exact repeats.  Failure taxonomy cross-tabulates gate failures with
    a dense-depth visibility proxy (front occluder / at surface /
    behind dense / no dense) computed from retained refined maps.
  * Bounds movement (no model writes): credible completion depths are
    added in memory to the unchanged production collection and the
    unchanged 5/95-quantile + 10% margin range is recomputed; coverage
    of the 209 excluded truth depths is counted post hoc.

Decision (frozen): f = credible fraction over the unique W43-subset
(point ID, target view) denominator.
  f >= 0.50 -> supports_follow_on (unless pooled wrong/shifted false-match
               rate >= 0.20, which forces inconclusive_precision_failed)
  f <  0.10 -> weak_evidence_this_matcher_only
  otherwise -> inconclusive
Parity failure -> PARITY_FAIL_CLOSED / unresolved, no decision.

No reconstruction rerun, no rescoring of retained dense maps, no tuning.
Retained inputs are read only; outputs go to the W44 evidence directory.
Truth labels (W37 audit) are read only for (a) the mirror parity gate on
controls, (b) post-hoc W43-subset labelling and bounds coverage, and
(c) nothing in candidate generation or scoring.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import w43_range_source_audit as w43  # noqa: E402

SCHEMA = "arcmesh-w44-guided-completion-v1"
TARGET_VIEWS = (5, 7, 17, 18)
PATCH_RADIUS = 2                    # production default (sweep.h): 5x5 patch
PATCH_RADIUS_SENS = 4               # sensitivity only (9x9)
FLAT_EPS = 1e-8                     # production flatVarianceEpsilon
SEARCH_R = 8                        # bounded local search radius, primary
SEARCH_R_SENS = 16                  # sensitivity only
COST_MEDIAN_MAX = 0.50              # frozen credible photometric gates
COST_PER_VIEW_MAX = 0.60
MIN_VIEWS = 2
MIN_AGREE_VIEWS = 2
UNIQUENESS_MARGIN = 0.05
EXCLUSION_PX = 3.0
RECIP_R = 8
RECIP_TOL_PX = 3.0
RECIP_COST_MAX = 0.60
GEOM_MEDIAN_REPROJ_MAX_PX = 2.0
EDGE_EPS = 1e-4                     # production sample edge epsilon (sweep.cpp)
PARITY_STRIDE = 10                  # every 10th W37 control, frozen subsample
PARITY_COST_TOL = 2e-4              # abs cost agreement vs retained W37 costs
PARITY_MIN_COMPARED = 50
WRONG_POINT_OFFSET = 1000           # deterministic cyclic shift in sorted reliable IDs
SHIFT_DX = 20                       # shifted-centre negative offset (outside SEARCH_R)
SHIFT_DY = 20
REPEAT_N = 50                       # exact-repeat determinism checks (first N subset pairs)
LOCAL_RADIUS_PX = 16.0              # W43 supporter locality (post-hoc labelling only)
COST_SENSITIVITIES = ((0.35, 0.45), (0.65, 0.75))  # (median, per-view) descriptive only

W36_ROOT = Path("D:/ARCMesh/W36-signed-residuals-20261212")
W37_ROOT = Path("D:/ARCMesh/W37-selected-pixel-20261212")
ALIGN_DIR = W36_ROOT / "runs/positive-thin-gap-small-part-32/native/align"
DENSE_LEGACY = W36_ROOT / "runs/positive-thin-gap-small-part-32/legacy/native/dense"
IMAGES_DIR = W36_ROOT / "controls/thin-gap-small-part-32/input/images"
DEFAULT_OUT = Path("D:/ARCMesh/W44-guided-completion-20261212")

AMDP_RECORD_DT = np.dtype([
    ("depth", "<f8"), ("inv_depth", "<f8"), ("cost", "<f8"), ("cost2", "<f8"),
    ("plane", "<u4"), ("support", "<u4"), ("valid", "u1")])
assert AMDP_RECORD_DT.itemsize == 41


class W44Refusal(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Production image mirror: sRGB table (tools/w37_selected_pixel_probe.py,
# src/image/color.cpp) + Rec.709 luminance (src/geometry/sweep.cpp).
# ---------------------------------------------------------------------------

LUM_R, LUM_G, LUM_B = 0.2126, 0.7152, 0.0722


def srgb8_linear_table() -> np.ndarray:
    """Production table: float(byte)/255 in float32 -> sRGB curve -> float32."""
    vals = []
    for i in range(256):
        encoded_f32 = np.float32(i) / np.float32(255.0)
        v = float(encoded_f32)
        lin = v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4
        vals.append(np.float32(lin))
    return np.array(vals, dtype=np.float32)


def luminance_map(rgb_uint8: np.ndarray, table=None) -> np.ndarray:
    """uint8 HxWx3 -> linear-light luminance float64 HxW (production weights)."""
    if table is None:
        table = srgb8_linear_table()
    linear = table[np.asarray(rgb_uint8)]  # float32 HxWx3
    lum = (LUM_R * linear[..., 0].astype(np.float64)
           + LUM_G * linear[..., 1].astype(np.float64)
           + LUM_B * linear[..., 2].astype(np.float64))
    return lum


def bilinear_sample_many(lum: np.ndarray, us, vs):
    """Vectorised mirror of sweep.cpp sampleLuminance (edge eps + clamp).

    Returns (values float64, valid bool). Invalid entries return 0.0.
    """
    us = np.asarray(us, dtype=float).ravel()
    vs = np.asarray(vs, dtype=float).ravel()
    h, w = lum.shape
    max_x, max_y = float(w - 1), float(h - 1)
    valid = (np.isfinite(us) & np.isfinite(vs)
             & (us >= -EDGE_EPS) & (vs >= -EDGE_EPS)
             & (us <= max_x + EDGE_EPS) & (vs <= max_y + EDGE_EPS))
    uc = np.clip(us, 0.0, max_x)
    vc = np.clip(vs, 0.0, max_y)
    x0 = np.floor(uc).astype(np.int64)
    y0 = np.floor(vc).astype(np.int64)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = uc - x0
    fy = vc - y0
    p00 = lum[y0, x0]
    p01 = lum[y0, x1]
    p10 = lum[y1, x0]
    p11 = lum[y1, x1]
    top = p00 * (1.0 - fx) + p01 * fx
    bottom = p10 * (1.0 - fx) + p11 * fx
    vals = top * (1.0 - fy) + bottom * fy
    return np.where(valid, vals, 0.0), valid


def bilinear_sample_scalar(lum: np.ndarray, u: float, v: float):
    vals, valid = bilinear_sample_many(lum, [u], [v])
    return float(vals[0]), bool(valid[0])


# ---------------------------------------------------------------------------
# Camera mirror: distortion / undistortion (camera.cpp evaluateDistortion,
# undistortNormalized), projection (mirror of w43.project_point) and
# unprojection at camera-z depth (camera.cpp unproject).
# params9 = [fx, fy, cx, cy, k1, k2, p1, p2, k3].
# ---------------------------------------------------------------------------

def _distort_values(params9, x, y):
    """Exact mirror of camera.cpp evaluateDistortion (lines 19-49)."""
    _fx, _fy, _cx, _cy, k1, k2, p1, p2, k3 = (float(v) for v in params9)
    r2 = x * x + y * y
    radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    radial_x = 2.0 * x * (k1 + 2.0 * k2 * r2 + 3.0 * k3 * r2 * r2)
    radial_y = 2.0 * y * (k1 + 2.0 * k2 * r2 + 3.0 * k3 * r2 * r2)
    xy = x * y
    xd = x * radial + 2.0 * p1 * xy + p2 * (r2 + 2.0 * x * x)
    yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * xy
    j00 = radial + x * radial_x + 2.0 * p1 * y + 6.0 * p2 * x
    j01 = x * radial_y + 2.0 * p1 * x + 2.0 * p2 * y
    j10 = y * radial_x + 2.0 * p1 * x + 2.0 * p2 * y
    j11 = radial + y * radial_y + 6.0 * p1 * y + 2.0 * p2 * x
    return xd, yd, j00, j01, j10, j11


def undistort_points(params9, xd, yd):
    """Vectorised mirror of camera.cpp undistortNormalized (Newton, 20 iters).

    Returns (x, y, valid) arrays broadcast from xd/yd.
    """
    xd = np.asarray(xd, dtype=float)
    yd = np.asarray(yd, dtype=float)
    x = xd.copy()
    y = yd.copy()
    valid = np.isfinite(xd) & np.isfinite(yd)
    converged = np.zeros(x.shape, dtype=bool)
    for _ in range(20):
        vx, vy, j00, j01, j10, j11 = _distort_values(params9, x, y)
        det = j00 * j11 - j01 * j10
        ok = valid & np.isfinite(det) & (np.abs(det) >= 1e-15)
        rx = vx - xd
        ry = vy - yd
        step_x = np.where(ok, (rx * j11 - ry * j01) / np.where(ok, det, 1.0), 0.0)
        step_y = np.where(ok, (ry * j00 - rx * j10) / np.where(ok, det, 1.0), 0.0)
        x = x - step_x
        y = y - step_y
        newly = ok & (np.abs(step_x) + np.abs(step_y) < 1e-14)
        converged |= newly
        valid = ok & np.isfinite(x) & np.isfinite(y)
        if bool(np.all(converged | ~valid)):
            # Continue only while any active point is unconverged; stopping
            # early when all active converged matches production semantics
            # (production breaks per-point on convergence).
            if bool(np.all(~valid | converged)):
                break
    vx, vy, _j00, _j01, _j10, _j11 = _distort_values(params9, x, y)
    residual_ok = (np.abs(vx - xd) + np.abs(vy - yd) <= 1e-10)
    valid = valid & converged & residual_ok
    return x, y, valid


def distort_points(params9, x, y):
    xd, yd, _a, _b, _c, _d = _distort_values(params9, x, y)
    return xd, yd


def project_many(params9, R, t, points, width: int, height: int):
    """Vectorised mirror of w43.project_point. points: (N,3) -> u,v,z,valid,in_image."""
    fx, fy, cx, cy, k1, k2, p1, p2, k3 = (float(v) for v in params9)
    P = np.asarray(points, dtype=float)
    Rm = np.asarray(R, dtype=float)
    tv = np.asarray(t, dtype=float)
    Xc = P @ Rm.T + tv
    z = Xc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        x = Xc[:, 0] / z
        y = Xc[:, 1] / z
    r2 = x * x + y * y
    radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    u = fx * xd + cx
    v = fy * yd + cy
    valid = (np.all(np.isfinite(Xc), axis=1) & np.isfinite(z)
             & (z > w43.MINIMUM_CAMERA_DEPTH)
             & np.isfinite(u) & np.isfinite(v))
    in_image = valid & (u >= 0.0) & (u <= float(width - 1)) & (v >= 0.0) & (v <= float(height - 1))
    return u, v, z, valid, in_image


def unproject_many(params9, R, t, us, vs, depths):
    """Mirror of camera.cpp unproject: pixel + camera-z depth -> world points."""
    fx, fy, cx, cy = (float(params9[i]) for i in range(4))
    us = np.asarray(us, dtype=float)
    vs = np.asarray(vs, dtype=float)
    depths = np.asarray(depths, dtype=float)
    xd = (us - cx) / fx
    yd = (vs - cy) / fy
    xn, yn, ok = undistort_points(params9, xd, yd)
    ok = ok & np.isfinite(depths) & (depths > w43.MINIMUM_CAMERA_DEPTH)
    Xc = np.stack([xn * depths, yn * depths, depths], axis=-1)
    Rm = np.asarray(R, dtype=float)
    tv = np.asarray(t, dtype=float)
    Xw = (Xc - tv) @ Rm  # R^T (Xc - t) per point: (Xc-t) @ R == R^T(Xc-t) row-wise
    ok = ok & np.all(np.isfinite(Xw), axis=-1)
    return Xw, ok


def ray_maps_for_camera(params9, width: int, height: int):
    """Undistorted normalised coordinates for every integer pixel (cached)."""
    fx, fy, cx, cy = (float(params9[i]) for i in range(4))
    uu, vv = np.meshgrid(np.arange(width, dtype=float), np.arange(height, dtype=float))
    xd = (uu - cx) / fx
    yd = (vv - cy) / fy
    xn, yn, _valid = undistort_points(params9, xd, yd)
    return xn, yn


# ---------------------------------------------------------------------------
# Patch scoring mirror (sweep.cpp makeReferencePatch / scoreDepthHypothesis
# without occlusion maps). Search operates on integer centres.
# ---------------------------------------------------------------------------

def patch_mean_var(samples: np.ndarray):
    s = np.asarray(samples, dtype=float).ravel()
    mean = float(s.mean()) if s.size else 0.0
    var = float(((s - mean) ** 2).mean()) if s.size else 0.0
    return mean, var


def zncc_cost(ref_samples, src_samples, flat_eps: float = FLAT_EPS):
    """1-NCC cost for one patch pair; (None) when either patch is flat."""
    a = np.asarray(ref_samples, dtype=float).ravel()
    b = np.asarray(src_samples, dtype=float).ravel()
    _ma, va = patch_mean_var(a)
    _mb, vb = patch_mean_var(b)
    if va < flat_eps or vb < flat_eps:
        return None
    ac = a - a.mean()
    bc = b - b.mean()
    denom = math.sqrt(float((ac * ac).sum()) * float((bc * bc).sum()))
    if denom <= 0.0 or not math.isfinite(denom):
        return None
    ncc = float((ac * bc).sum()) / denom
    ncc = max(-1.0, min(1.0, ncc))
    return 1.0 - ncc


def build_search_grid(search_r: int, patch_radius: int):
    """Centre offsets + index matrix into the union sample window.

    Union window spans centre0 +/- (search_r+patch_radius). Returns
    (offsets (K,2) int [dx,dy], idx (K,(2r+1)^2) int64, union_side int).
    """
    r = patch_radius
    side = search_r + r
    union_side = 2 * side + 1
    offsets = []
    rows = []
    for dy in range(-search_r, search_r + 1):
        for dx in range(-search_r, search_r + 1):
            offsets.append((dx, dy))
            idx = []
            for ddy in range(-r, r + 1):
                for ddx in range(-r, r + 1):
                    ux = dx + ddx + side
                    uy = dy + ddy + side
                    idx.append(uy * union_side + ux)
            rows.append(idx)
    return (np.array(offsets, dtype=np.int64),
            np.array(rows, dtype=np.int64),
            union_side)


_GRID_CACHE = {}


def search_grid(search_r: int, patch_radius: int):
    key = (search_r, patch_radius)
    if key not in _GRID_CACHE:
        _GRID_CACHE[key] = build_search_grid(search_r, patch_radius)
    return _GRID_CACHE[key]


def single_centre_costs(ref_cam, ref_lum, centre_xy, depth, source_entries,
                        patch_radius: int = PATCH_RADIUS, flat_eps: float = FLAT_EPS):
    """Per-source mirror costs at one reference centre/depth (no occlusion).

    ref_cam/source cam dicts: {params9,R,t,width,height}. source_entries:
    list of {view, cam, lum}. Returns list of cost-or-None aligned with
    source_entries, plus ref patch variance. Mirrors scoreDepthHypothesis.
    """
    cx, cy = int(centre_xy[0]), int(centre_xy[1])
    r = patch_radius
    h, w = ref_lum.shape
    if cx < r or cx >= w - r or cy < r or cy >= h - r:
        return [None] * len(source_entries), 0.0, True
    ref_samples = []
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            ref_samples.append(float(ref_lum[cy + dy, cx + dx]))
    ref_samples = np.array(ref_samples, dtype=float)
    _mean, ref_var = patch_mean_var(ref_samples)
    costs = []
    # Production scoreDepthHypothesis warps only the CENTRE pixel (unproject
    # at depth, project into the source) and samples the source patch at
    # axis-aligned integer offsets around that float centre. (Per-offset
    # plane warp is scorePlaneHypothesis, a different scorer.) Mirror the
    # depth scorer exactly; validated by the W37 parity gate.
    world, ok_world = unproject_many(
        ref_cam["params9"], ref_cam["R"], ref_cam["t"],
        np.array([float(cx)]), np.array([float(cy)]), np.array([float(depth)]))
    offs = np.array([(dx, dy) for dy in range(-r, r + 1) for dx in range(-r, r + 1)],
                    dtype=float)
    for entry in source_entries:
        cam = entry["cam"]
        lum = entry["lum"]
        u, v, _z, valid, in_image = project_many(
            cam["params9"], cam["R"], cam["t"], world, cam["width"], cam["height"])
        if not (bool(valid[0]) and bool(in_image[0]) and bool(ok_world[0])):
            costs.append(None)
            continue
        vals, ok = bilinear_sample_many(lum, u[0] + offs[:, 0], v[0] + offs[:, 1])
        if not bool(np.all(ok)):
            costs.append(None)
            continue
        costs.append(zncc_cost(ref_samples, vals, flat_eps))
    return costs, ref_var, False


# ---------------------------------------------------------------------------
# Triangulation helpers (DLT init + Gauss-Newton refinement on the
# production projection mirror). Used for leave-target-out positives and
# for the geometric consistency gate. No truth input anywhere.
# ---------------------------------------------------------------------------

def triangulate_dlt(obs_entries_with_uv):
    """Linear triangulation from undistorted rays. obs: [{cam, uv}]."""
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for entry in obs_entries_with_uv:
        cam = entry["cam"]
        u, v = entry["uv"]
        fx, fy, cx, cy = (float(cam["params9"][i]) for i in range(4))
        xd = np.array([(u - cx) / fx])
        yd = np.array([(v - cy) / fy])
        xn, yn, ok = undistort_points(cam["params9"], xd, yd)
        if not bool(ok[0]):
            continue
        d_cam = np.array([float(xn[0]), float(yn[0]), 1.0])
        d_cam = d_cam / np.linalg.norm(d_cam)
        Rm = np.asarray(cam["R"], dtype=float)
        tv = np.asarray(cam["t"], dtype=float)
        d_world = Rm.T @ d_cam
        C = -Rm.T @ tv
        M = np.eye(3) - np.outer(d_world, d_world)
        A += M
        b += M @ C
    try:
        X = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(X)):
        return None
    return X


def refine_point(P0, obs_entries_with_uv, max_iter: int = 25):
    """Gauss-Newton on reprojection residuals. Returns (P, ok, median_px).

    median_px is the median total (Euclidean px) reprojection error over
    the supplied observations at the refined point.
    """
    P = np.asarray(P0, dtype=float).copy()
    cams = [e["cam"] for e in obs_entries_with_uv]
    uvs = np.array([e["uv"] for e in obs_entries_with_uv], dtype=float)
    if len(cams) < 2 or not np.all(np.isfinite(P)):
        return P, False, None

    def residuals(point):
        res = []
        for cam, (uo, vo) in zip(cams, uvs):
            u, v, _z, valid, _im = project_many(cam["params9"], cam["R"], cam["t"],
                                                point.reshape(1, 3),
                                                cam["width"], cam["height"])
            if not bool(valid[0]):
                return None
            res.extend([float(u[0]) - uo, float(v[0]) - vo])
        return np.array(res, dtype=float)

    r = residuals(P)
    if r is None:
        return P, False, None
    eps = 1e-6
    for _ in range(max_iter):
        J = np.zeros((len(r), 3))
        ok_jac = True
        for j in range(3):
            Pp = P.copy()
            Pp[j] += eps
            rp = residuals(Pp)
            if rp is None:
                ok_jac = False
                break
            J[:, j] = (rp - r) / eps
        if not ok_jac:
            break
        JTJ = J.T @ J + 1e-12 * np.eye(3)
        try:
            step = np.linalg.solve(JTJ, -(J.T @ r))
        except np.linalg.LinAlgError:
            break
        P_new = P + step
        r_new = residuals(P_new)
        if r_new is None or not np.all(np.isfinite(r_new)):
            break
        P, r = P_new, r_new
        if float(np.linalg.norm(step)) < 1e-12:
            break
    errs = [math.hypot(float(r[2 * i]), float(r[2 * i + 1])) for i in range(len(cams))]
    med = float(np.median(errs)) if errs else None
    ok = bool(np.all(np.isfinite(P)) and med is not None and math.isfinite(med))
    return P, ok, med


def reprojection_errors(P, obs_entries_with_uv):
    """Per-observation Euclidean px errors at P (None entry when invalid)."""
    errs = []
    Pt = np.asarray(P, dtype=float).reshape(1, 3)
    for entry in obs_entries_with_uv:
        cam = entry["cam"]
        uo, vo = entry["uv"]
        u, v, _z, valid, _im = project_many(cam["params9"], cam["R"], cam["t"], Pt,
                                             cam["width"], cam["height"])
        if not bool(valid[0]):
            errs.append(None)
        else:
            errs.append(float(math.hypot(float(u[0]) - uo, float(v[0]) - vo)))
    return errs


def _nanmedian_axis0(C, n_valid):
    """Median over axis 0 ignoring NaN (NaN sorts last); (K,) result."""
    C = np.asarray(C, dtype=float)
    if C.ndim != 2 or C.shape[0] == 0:
        return np.full(C.shape[1] if C.ndim == 2 else 0, np.nan)
    S = np.sort(C, axis=0)
    cols = np.arange(C.shape[1])
    lo = np.maximum((n_valid - 1) // 2, 0)
    hi = n_valid // 2
    return 0.5 * (S[lo, cols] + S[hi, cols])


# ---------------------------------------------------------------------------
# Blind pair evaluation. This function (and everything it calls) takes NO
# truth parameter; candidate centres/depths derive from the solved point
# and cameras only.
# ---------------------------------------------------------------------------

def evaluate_pair(P, target_entry, source_entries, ray_maps,
                  patch_radius: int = PATCH_RADIUS, search_r: int = SEARCH_R,
                  centre_override=None, point_id=None):
    """Score one (point, target view) pair. target_entry/source entries are
    {view, cam, lum, uv?}; source uv is the observed location (float px).
    ray_maps: vid -> (xn, yn) undistorted maps for the reference image.
    Returns a record dict (JSON-ready) with gate booleans and costs.
    """
    t_cam = target_entry["cam"]
    t_lum = target_entry["lum"]
    t_vid = target_entry["view"]
    r = patch_radius
    P = np.asarray(P, dtype=float)
    u0, v0, z0, valid, in_image = project_many(
        t_cam["params9"], t_cam["R"], t_cam["t"], P.reshape(1, 3),
        t_cam["width"], t_cam["height"])
    u0f, v0f, z0f = float(u0[0]), float(v0[0]), float(z0[0])
    def _finite_or_none(x):
        return float(x) if math.isfinite(float(x)) else None
    rec = {
        "point_id": None if point_id is None else int(point_id),
        "target_view": int(t_vid),
        "pred_u": _finite_or_none(u0f), "pred_v": _finite_or_none(v0f),
        "pred_z": _finite_or_none(z0f),
        "n_source_views": int(len(source_entries)),
        "credible": False,
        "failure_category": "border_invalid",
    }
    if not (bool(valid[0]) and bool(in_image[0])):
        rec["gates"] = {"border_ok": False}
        return rec
    if centre_override is None:
        cx0, cy0 = int(round(u0f)), int(round(v0f))
    else:
        cx0, cy0 = int(centre_override[0]), int(centre_override[1])
    rec["centre_x"] = cx0
    rec["centre_y"] = cy0
    h, w = t_lum.shape
    # Full search window + patch must fit (production border rule on every
    # candidate centre); eligible centres are far from the image border in
    # this fixture, so truncation only affects shifted negatives.
    if (cx0 - search_r - r < 0 or cx0 + search_r + r > w - 1
            or cy0 - search_r - r < 0 or cy0 + search_r + r > h - 1):
        rec["gates"] = {"border_ok": False}
        return rec
    rec["gates"] = {"border_ok": True}
    if len(source_entries) < MIN_VIEWS:
        rec["failure_category"] = "insufficient_templates"
        rec["gates"]["templates_ok"] = False
        return rec
    rec["gates"]["templates_ok"] = True

    offsets, idx, union_side = search_grid(search_r, r)
    side = search_r + r
    ux0, uy0 = cx0 - side, cy0 - side
    union_lum = t_lum[uy0:uy0 + union_side, ux0:ux0 + union_side]
    if union_lum.shape != (union_side, union_side):
        rec["gates"]["border_ok"] = False
        return rec
    target_patches = union_lum.ravel()[idx]  # (K, S)
    t_mean = target_patches.mean(axis=1, keepdims=True)
    t_cent = target_patches - t_mean
    t_ss = (t_cent * t_cent).sum(axis=1)     # sum of squares (N * var)
    t_var = t_ss / float(target_patches.shape[1])
    target_ok = t_var >= FLAT_EPS

    # Production depth scorer: warp CENTRE pixels only (fronto at predicted
    # depth), then sample axis-aligned source offsets around each projected
    # centre. World points are therefore per search centre, not per sample.
    xn_map, yn_map = ray_maps[t_vid]
    cxs = cx0 + offsets[:, 0]
    cys = cy0 + offsets[:, 1]
    xn_c = xn_map[cys, cxs]
    yn_c = yn_map[cys, cxs]
    Xc = np.stack([xn_c * z0f, yn_c * z0f, np.full_like(xn_c, z0f)], axis=1)
    Rm = np.asarray(t_cam["R"], dtype=float)
    tv = np.asarray(t_cam["t"], dtype=float)
    world_c = (Xc - tv) @ Rm
    sample_offs = np.array([(ddx, ddy) for ddy in range(-r, r + 1)
                            for ddx in range(-r, r + 1)], dtype=float)

    per_view_costs = []   # list of (K,) arrays with nan for invalid
    for entry in source_entries:
        cam = entry["cam"]
        lum = entry["lum"]
        u_c, v_c, _z, pvalid, pin = project_many(cam["params9"], cam["R"], cam["t"],
                                                 world_c, cam["width"], cam["height"])
        sample_us = (u_c[:, None] + sample_offs[None, :, 0]).ravel()
        sample_vs = (v_c[:, None] + sample_offs[None, :, 1]).ravel()
        vals, sok = bilinear_sample_many(lum, sample_us, sample_vs)
        patches = vals.reshape(len(offsets), -1)          # (K, S)
        sok_all = sok.reshape(len(offsets), -1).all(axis=1)
        s_mean = patches.mean(axis=1, keepdims=True)
        s_cent = patches - s_mean
        s_ss = (s_cent * s_cent).sum(axis=1)
        s_var = s_ss / float(patches.shape[1])
        with np.errstate(divide="ignore", invalid="ignore"):
            ncc = (t_cent * s_cent).sum(axis=1) / np.sqrt(t_ss * s_ss)
        ncc = np.clip(ncc, -1.0, 1.0)
        costs = 1.0 - ncc
        valid_centre = target_ok & (s_var >= FLAT_EPS) & pvalid & pin & sok_all
        costs = np.where(valid_centre, costs, np.nan)
        per_view_costs.append(costs)
    C = np.stack(per_view_costs, axis=0) if per_view_costs else np.zeros((0, len(offsets)))
    n_valid = np.sum(np.isfinite(C), axis=0) if C.size else np.zeros(len(offsets), dtype=int)
    median_surface = np.where(n_valid >= MIN_VIEWS,
                              _nanmedian_axis0(C, n_valid), np.nan)
    finite = np.isfinite(median_surface)
    rec["n_finite_centres"] = int(finite.sum())
    if not bool(finite.any()):
        rec["failure_category"] = "flat_no_support"
        rec["gates"].update({"cost_ok": False, "agree_ok": False})
        return rec
    best_k = int(np.nanargmin(median_surface))
    best_cost = float(median_surface[best_k])
    dx, dy = int(offsets[best_k][0]), int(offsets[best_k][1])
    rec["best_offset"] = [dx, dy]
    rec["best_centre"] = [cx0 + dx, cy0 + dy]
    rec["best_cost_median"] = best_cost
    best_per_view = C[:, best_k]
    finite_pv = best_per_view[np.isfinite(best_per_view)]
    rec["best_cost_mean"] = float(finite_pv.mean()) if finite_pv.size else None
    rec["n_valid_views_at_best"] = int(finite_pv.size)
    rec["per_view_costs_at_best"] = {
        str(int(e["view"])): (None if not math.isfinite(float(c)) else float(c))
        for e, c in zip(source_entries, best_per_view)}
    rec["agree_views"] = int(np.sum(finite_pv <= COST_PER_VIEW_MAX)) if finite_pv.size else 0
    rec["target_var_at_best"] = float(t_var[best_k])
    dists = np.hypot(offsets[:, 0] - dx, offsets[:, 1] - dy)
    far_mask = finite & (dists > EXCLUSION_PX)
    second = float(np.min(median_surface[far_mask])) if bool(far_mask.any()) else None
    rec["second_cost"] = second
    rec["uniqueness_margin"] = (None if second is None else float(second - best_cost))
    interior = bool(abs(dx) < search_r and abs(dy) < search_r)
    rec["interior"] = interior

    cost_ok = bool(best_cost <= COST_MEDIAN_MAX)
    agree_ok = bool(rec["n_valid_views_at_best"] >= MIN_VIEWS
                    and rec["agree_views"] >= MIN_AGREE_VIEWS)
    uniq_ok = bool(second is not None and rec["uniqueness_margin"] is not None
                   and rec["uniqueness_margin"] >= UNIQUENESS_MARGIN)
    rec["gates"].update({"cost_ok": cost_ok, "agree_ok": agree_ok,
                         "uniqueness_ok": uniq_ok, "interior_ok": interior})

    # Reciprocal search from the closest observing view (geometry-only choice).
    Ct = w43.camera_centre(t_cam["R"], t_cam["t"])
    def _angle(entry):
        Co = w43.camera_centre(entry["cam"]["R"], entry["cam"]["t"])
        vt = Ct - P
        vo = Co - P
        nt = float(np.linalg.norm(vt))
        no = float(np.linalg.norm(vo))
        if nt <= 0 or no <= 0:
            return 180.0
        c = float(np.clip((vt @ vo) / (nt * no), -1.0, 1.0))
        return math.degrees(math.acos(c))
    closest = min(source_entries, key=_angle)
    rec["reciprocal_view"] = int(closest["view"])
    rec["reciprocal_separation_deg"] = float(_angle(closest))
    recip = _reciprocal_search(P, closest, target_entry, ray_maps, patch_radius=r)
    rec["reciprocal"] = recip
    recip_ok = bool(recip.get("ok", False))
    rec["gates"]["reciprocal_ok"] = recip_ok

    # Geometric consistency via re-triangulation (only when reciprocal passes;
    # otherwise recorded as not evaluated and the category reflects that).
    if recip_ok:
        obs_gn = [{"cam": e["cam"], "uv": (float(e["uv"][0]), float(e["uv"][1]))}
                  for e in source_entries]
        obs_gn.append({"cam": t_cam, "uv": (float(cx0 + dx), float(cy0 + dy))})
        P_new, ok_gn, _med_all = refine_point(P, obs_gn)
        if ok_gn:
            errs = reprojection_errors(P_new, obs_gn[:-1])
            finite_errs = [e for e in errs if e is not None]
            if finite_errs:
                med_obs = float(np.median(finite_errs))
                max_obs = float(np.max(finite_errs))
            else:
                med_obs, max_obs = None, None
        else:
            med_obs, max_obs = None, None
        rec["geom_median_reproj_obs_px"] = med_obs
        rec["geom_max_reproj_obs_px"] = max_obs
        geom_ok = bool(med_obs is not None and med_obs <= GEOM_MEDIAN_REPROJ_MAX_PX)
    else:
        rec["geom_median_reproj_obs_px"] = None
        rec["geom_max_reproj_obs_px"] = None
        geom_ok = False
    rec["gates"]["geometric_ok"] = geom_ok

    credible = bool(cost_ok and agree_ok and uniq_ok and interior and recip_ok and geom_ok)
    rec["credible"] = credible
    if credible:
        rec["failure_category"] = "credible_match"
    elif not cost_ok or not agree_ok:
        rec["failure_category"] = "descriptor_failure_cost"
    elif not uniq_ok:
        rec["failure_category"] = "ambiguous_uniqueness"
    elif not interior:
        rec["failure_category"] = "window_edge_registration"
    elif not recip_ok:
        rec["failure_category"] = "reciprocal_asymmetric"
    else:
        rec["failure_category"] = "geometric_inconsistent"
    return rec


def _reciprocal_search(P, ref_entry, target_entry, ray_maps, patch_radius):
    """Reverse search: reference=closest observing view at its observed
    location, single source=target view, depth=P depth in the reference.
    Returns {ok, best_offset, best_cost, dist_px, separation handled by caller}.
    """
    ref_cam = ref_entry["cam"]
    ref_lum = ref_entry["lum"]
    obs_u, obs_v = float(ref_entry["uv"][0]), float(ref_entry["uv"][1])
    _u, _v, zr, valid, in_image = project_many(
        ref_cam["params9"], ref_cam["R"], ref_cam["t"],
        np.asarray(P, dtype=float).reshape(1, 3), ref_cam["width"], ref_cam["height"])
    out = {"ok": False, "best_offset": None, "best_cost": None, "dist_px": None,
           "centre": [int(round(obs_u)), int(round(obs_v))]}
    if not (bool(valid[0]) and bool(in_image[0])):
        return out
    # Reuse the forward surface machinery with roles swapped, without
    # reciprocal/geometry recursion (single-source surface only).
    surf = _surface_only(P, ref_entry, [target_entry], ray_maps,
                         patch_radius=patch_radius, search_r=RECIP_R,
                         centre=(int(round(obs_u)), int(round(obs_v))))
    if surf is None:
        return out
    offsets, median_surface = surf
    finite = np.isfinite(median_surface)
    if not bool(finite.any()):
        return out
    k = int(np.nanargmin(median_surface))
    dx, dy = int(offsets[k][0]), int(offsets[k][1])
    bx, by = int(round(obs_u)) + dx, int(round(obs_v)) + dy
    dist = float(math.hypot(bx - obs_u, by - obs_v))
    cost = float(median_surface[k])
    out.update({"best_offset": [dx, dy], "best_cost": cost, "dist_px": dist,
                "best_centre": [bx, by]})
    out["ok"] = bool(dist <= RECIP_TOL_PX and cost <= RECIP_COST_MAX)
    return out


def _surface_only(P, target_entry, source_entries, ray_maps,
                  patch_radius, search_r, centre):
    """Median cost surface without gates/reciprocal (for reciprocal reuse).

    Returns (offsets, median_surface) or None on border failure. With a
    single source, MIN_VIEWS is effectively 1 for that surface.
    """
    t_cam = target_entry["cam"]
    t_lum = target_entry["lum"]
    cx0, cy0 = int(centre[0]), int(centre[1])
    h, w = t_lum.shape
    r = patch_radius
    if (cx0 - search_r - r < 0 or cx0 + search_r + r > w - 1
            or cy0 - search_r - r < 0 or cy0 + search_r + r > h - 1):
        return None
    _u, _v, z0, valid, in_image = project_many(
        t_cam["params9"], t_cam["R"], t_cam["t"],
        np.asarray(P, dtype=float).reshape(1, 3), t_cam["width"], t_cam["height"])
    if not (bool(valid[0]) and bool(in_image[0])):
        return None
    z0f = float(z0[0])
    offsets, idx, union_side = search_grid(search_r, r)
    side = search_r + r
    ux0, uy0 = cx0 - side, cy0 - side
    union_lum = t_lum[uy0:uy0 + union_side, ux0:ux0 + union_side]
    target_patches = union_lum.ravel()[idx]
    t_mean = target_patches.mean(axis=1, keepdims=True)
    t_cent = target_patches - t_mean
    t_ss = (t_cent * t_cent).sum(axis=1)
    t_var = t_ss / float(target_patches.shape[1])
    target_ok = t_var >= FLAT_EPS
    xn_map, yn_map = ray_maps[target_entry["view"]]
    cxs = cx0 + offsets[:, 0]
    cys = cy0 + offsets[:, 1]
    xn_c = xn_map[cys, cxs]
    yn_c = yn_map[cys, cxs]
    Xc = np.stack([xn_c * z0f, yn_c * z0f, np.full_like(xn_c, z0f)], axis=1)
    Rm = np.asarray(t_cam["R"], dtype=float)
    tv = np.asarray(t_cam["t"], dtype=float)
    world_c = (Xc - tv) @ Rm
    sample_offs = np.array([(ddx, ddy) for ddy in range(-r, r + 1)
                            for ddx in range(-r, r + 1)], dtype=float)
    per_view = []
    for entry in source_entries:
        cam = entry["cam"]
        u_c, v_c, _z, pvalid, pin = project_many(cam["params9"], cam["R"], cam["t"],
                                                 world_c, cam["width"], cam["height"])
        sample_us = (u_c[:, None] + sample_offs[None, :, 0]).ravel()
        sample_vs = (v_c[:, None] + sample_offs[None, :, 1]).ravel()
        vals, sok = bilinear_sample_many(entry["lum"], sample_us, sample_vs)
        patches = vals.reshape(len(offsets), -1)
        sok_all = sok.reshape(len(offsets), -1).all(axis=1)
        s_cent = patches - patches.mean(axis=1, keepdims=True)
        s_ss = (s_cent * s_cent).sum(axis=1)
        s_var = s_ss / float(patches.shape[1])
        with np.errstate(divide="ignore", invalid="ignore"):
            ncc = (t_cent * s_cent).sum(axis=1) / np.sqrt(t_ss * s_ss)
        costs = 1.0 - np.clip(ncc, -1.0, 1.0)
        valid_c = target_ok & (s_var >= FLAT_EPS) & pvalid & pin & sok_all
        per_view.append(np.where(valid_c, costs, np.nan))
    C = np.stack(per_view, axis=0)
    need = 1 if len(source_entries) == 1 else MIN_VIEWS
    n_valid = np.sum(np.isfinite(C), axis=0)
    med = np.where(n_valid >= need, _nanmedian_axis0(C, n_valid), np.nan)
    return offsets, med


def credible_under_thresholds(rec, median_max, per_view_max):
    """Re-derive credibility from stored fields (cost-threshold sensitivity).

    Reciprocal/geometric gates were evaluated independently of the cost
    thresholds, so variants are exact re-derivations, not re-searches.
    """
    if rec.get("failure_category") == "credible_match":
        base_ok = True
    else:
        gates = rec.get("gates", {})
        if not gates.get("border_ok") or not gates.get("templates_ok"):
            return False
        base_ok = bool(gates.get("uniqueness_ok") and gates.get("interior_ok")
                       and gates.get("reciprocal_ok") and gates.get("geometric_ok"))
    if not base_ok:
        return False
    med = rec.get("best_cost_median")
    if med is None or med > median_max:
        return False
    costs = [c for c in (rec.get("per_view_costs_at_best") or {}).values() if c is not None]
    if len(costs) < MIN_VIEWS:
        return False
    return int(sum(1 for c in costs if c <= per_view_max)) >= MIN_AGREE_VIEWS


# ---------------------------------------------------------------------------
# Retained-data loading (fail closed on identity mismatch).
# ---------------------------------------------------------------------------

def load_retained_model():
    cameras = w43.parse_cameras_txt(ALIGN_DIR / "cameras.txt")
    images = w43.parse_images_txt(ALIGN_DIR / "images.txt")
    points = w43.parse_points3d_txt(ALIGN_DIR / "points3D.txt")
    centres = {vid: w43.camera_centre(im["R"], im["t"]) for vid, im in images.items()}
    meta = {}
    for pid, pt in points.items():
        ctrs = [centres[v] for v in pt["track_images"] if v in centres]
        par = w43.parallax_deg(pt["position"], ctrs) if len(ctrs) >= 2 else 0.0
        meta[pid] = {"track_len": pt["track_len"], "parallax_deg": par,
                     "error_px": pt["error_px"],
                     "reliable": w43.is_reliable(pt["track_len"], par, pt["error_px"])}
    # Per-view first-occurrence observation lookup + duplicate counts.
    obs_lookup = {}
    dup_counts = {}
    for vid, im in images.items():
        lookup = {}
        dups = 0
        for (x, y, pid) in im["points2d"]:
            if pid != 0 and pid not in lookup:
                lookup[pid] = (x, y)
            elif pid != 0:
                dups += 1
        obs_lookup[vid] = lookup
        dup_counts[vid] = dups
    voxel_native = float(json.loads((DENSE_LEGACY / "voxel.json").read_text())["derived"])
    return {"cameras": cameras, "images": images, "points": points,
            "centres": centres, "meta": meta, "obs_lookup": obs_lookup,
            "dup_counts": dup_counts, "voxel_native": voxel_native,
            "tol_z": 2.0 * voxel_native}


def camdict_for_view(model, vid):
    im = model["images"][vid]
    cam = model["cameras"][im["camera_id"]]
    return {"params9": cam["params9"], "R": im["R"], "t": im["t"],
            "width": cam["width"], "height": cam["height"]}


def load_luminance_images(model):
    """Load all views, verifying SHA-256 against the retained dense model."""
    dense_model = json.loads((DENSE_LEGACY / "model.json").read_text())
    by_id = {int(v["id"]): v for v in dense_model["views"]}
    table = srgb8_linear_table()
    lum_by_vid = {}
    hashes = {}
    from PIL import Image
    for vid, im in sorted(model["images"].items()):
        entry = by_id.get(vid)
        if entry is None or entry["name"] != im["name"]:
            raise W44Refusal(f"dense model name mismatch for view {vid}")
        path = IMAGES_DIR / im["name"]
        digest = sha256_file(path)
        if digest != entry["sha256"]:
            raise W44Refusal(f"image sha mismatch for view {vid} {im['name']}")
        hashes[vid] = digest
        with Image.open(path) as pil:
            arr = np.asarray(pil.convert("RGB"), dtype=np.uint8)
        cam = model["cameras"][im["camera_id"]]
        if arr.shape != (cam["height"], cam["width"], 3):
            raise W44Refusal(f"image shape mismatch view {vid}: {arr.shape}")
        lum_by_vid[vid] = luminance_map(arr, table)
    return lum_by_vid, hashes


def build_entries(model, lum_by_vid, vids_with_uv):
    """vids_with_uv: list of (vid, (u,v) or None). Returns entry dicts."""
    entries = []
    for vid, uv in vids_with_uv:
        entries.append({"view": int(vid), "cam": camdict_for_view(model, vid),
                        "lum": lum_by_vid[vid], "uv": uv})
    return entries


def obs_entries_for_point(model, lum_by_vid, pid, exclude_view=None):
    """Observing entries from the point track (first-occurrence uv per view)."""
    pt = model["points"][pid]
    out = []
    for vid in pt["track_images"]:
        if exclude_view is not None and vid == exclude_view:
            continue
        if vid not in model["images"]:
            continue
        uv = model["obs_lookup"][vid].get(pid)
        if uv is None:
            continue
        out.append({"view": int(vid), "cam": camdict_for_view(model, vid),
                    "lum": lum_by_vid[vid], "uv": uv})
    return out


def load_refined_depths(vid: int):
    """Legacy refined AMDP records (depth/valid maps) for one view."""
    path = DENSE_LEGACY / "depth-refined" / f"{vid}.depth"
    hdr = w43.parse_amdp_header(path)
    count = hdr["width"] * hdr["height"]
    rec = np.memmap(path, dtype=AMDP_RECORD_DT, mode="r",
                    offset=hdr["header_end"], shape=(count,))
    depth = np.array(rec["depth"], dtype=float).reshape(hdr["height"], hdr["width"])
    valid = np.array(rec["valid"], dtype=bool).reshape(hdr["height"], hdr["width"])
    return depth, valid


def visibility_class(pred_u, pred_v, pred_z, depth_map, valid_map, tol_z):
    h, w = depth_map.shape
    x = int(round(float(pred_u)))
    y = int(round(float(pred_v)))
    x = max(0, min(w - 1, x))
    y = max(0, min(h - 1, y))
    if not bool(valid_map[y, x]) or not math.isfinite(float(depth_map[y, x])):
        return "no_dense_valid"
    dz = float(depth_map[y, x]) - float(pred_z)
    if dz < -tol_z:
        return "front_occluder"
    if dz > tol_z:
        return "behind_dense"
    return "at_surface"


# ---------------------------------------------------------------------------
# Mirror parity gate against retained W37 control winner costs.
# ---------------------------------------------------------------------------

def mirror_parity_check(model, lum_by_vid):
    t0 = time.perf_counter()
    w37 = json.loads((W37_ROOT / "audit.json").read_text())
    selected = json.loads((W37_ROOT / "selected_pixels.json").read_text())
    sel_by_key = {}
    for p in selected["pixels"]:
        sel_by_key[(int(p["view"]), int(p["row"]), int(p["col"]))] = p
    controls = [p for p in w37["pixels"] if p["stratum"] == "control"]
    subsample = controls[::PARITY_STRIDE]
    diffs = []
    n_compared = 0
    n_skipped = 0
    hdr_cache = {}

    def amdp_cam(vid):
        if vid not in hdr_cache:
            hdr = w43.parse_amdp_header(DENSE_LEGACY / "depth" / f"{vid}.depth")
            hdr_cache[vid] = {"params9": hdr["params9"], "R": hdr["R"], "t": hdr["t"],
                              "width": hdr["width"], "height": hdr["height"]}
        return hdr_cache[vid]

    for p in subsample:
        vid = int(p["view"])
        row, col = int(p["row"]), int(p["col"])
        sel = sel_by_key.get((vid, row, col))
        if sel is None:
            n_skipped += 1
            continue
        sources = [int(s) for s in sel["sources"]]
        audit_costs = p.get("winner_cost_per_source") or []
        if len(audit_costs) != len(sources):
            n_skipped += 1
            continue
        ref_cam = amdp_cam(vid)
        ref_lum = lum_by_vid[vid]
        src_entries = [{"view": s, "cam": amdp_cam(s), "lum": lum_by_vid[s]}
                       for s in sources]
        costs, _var, border = single_centre_costs(
            ref_cam, ref_lum, (col, row), float(p["winner_depth"]), src_entries)
        if border:
            n_skipped += 1
            continue
        for ours, theirs in zip(costs, audit_costs):
            if theirs is None:
                continue  # production skipped (e.g. occluded): not compared
            n_compared += 1
            if ours is None:
                diffs.append(float("inf"))
            else:
                diffs.append(abs(float(ours) - float(theirs)))
    max_diff = max(diffs) if diffs else None
    if max_diff is not None and not math.isfinite(max_diff):
        max_diff = None  # JSON-safe; ok=False below records the failure
    med_diff = float(np.median(diffs)) if diffs else None
    if med_diff is not None and not math.isfinite(med_diff):
        med_diff = None
    ok = bool(n_compared >= PARITY_MIN_COMPARED and max_diff is not None
              and math.isfinite(max_diff) and max_diff <= PARITY_COST_TOL)
    return {"ok": ok, "n_controls_subsampled": len(subsample),
            "n_compared_sources": int(n_compared), "n_pixels_skipped": int(n_skipped),
            "max_abs_diff": max_diff, "median_abs_diff": med_diff,
            "tol": PARITY_COST_TOL, "stride": PARITY_STRIDE,
            "wall_s": time.perf_counter() - t0}


# ---------------------------------------------------------------------------
# Blind enumeration, W43 post-hoc labelling, bounds movement.
# ---------------------------------------------------------------------------

def enumerate_eligible(model):
    """All reliable projected-not-observed (point, target) pairs, sorted."""
    pairs = []
    for vid in TARGET_VIEWS:
        cam = camdict_for_view(model, vid)
        obs = set(model["images"][vid]["observation_ids"]) - {0}
        for pid in sorted(model["points"]):
            if pid in obs or not model["meta"][pid]["reliable"]:
                continue
            pos = model["points"][pid]["position"]
            if not all(math.isfinite(c) for c in pos):
                continue
            u, v, z, valid, in_image = w43.project_point(
                cam["params9"], cam["R"], cam["t"], pos, cam["width"], cam["height"])
            if valid and in_image:
                pairs.append((int(pid), int(vid)))
    pairs = sorted(set(pairs))
    assert len(pairs) == len(set(pairs))
    return pairs


def label_w43_subset(model):
    """Post-hoc W43 supporter labelling from W37 truth (never feeds matching).

    Returns (subset_set, per_pixel_supporters, parity_info). Recomputes the
    W43 frozen supporter rule (reliable, projected-not-observed, <=16 px,
    |z-truth|<=2*voxel) for each of the 209 excluded primaries.
    """
    w37 = json.loads((W37_ROOT / "audit.json").read_text())
    excluded = [p for p in w37["pixels"] if p.get("category") == "truth_outside_search_range"]
    tol_z = model["tol_z"]
    per_view_proj = {}
    for vid in TARGET_VIEWS:
        cam = camdict_for_view(model, vid)
        obs = set(model["images"][vid]["observation_ids"]) - {0}
        rows = []
        for pid in sorted(model["points"]):
            if pid in obs or not model["meta"][pid]["reliable"]:
                continue
            pos = model["points"][pid]["position"]
            if not all(math.isfinite(c) for c in pos):
                continue
            u, v, z, valid, in_image = w43.project_point(
                cam["params9"], cam["R"], cam["t"], pos, cam["width"], cam["height"])
            if valid and in_image:
                rows.append((int(pid), float(u), float(v), float(z)))
        per_view_proj[vid] = rows
    subset = set()
    per_pixel = []
    n_ge3 = 0
    for p in excluded:
        vid = int(p["view"])
        row, col = int(p["row"]), int(p["col"])
        tz = float(p["truth_z"])
        sup = []
        for (pid, u, v, z) in per_view_proj.get(vid, []):
            if math.hypot(u - col, v - row) <= LOCAL_RADIUS_PX and abs(z - tz) <= tol_z:
                sup.append(int(pid))
                subset.add((int(pid), vid))
        if len(sup) >= 3:
            n_ge3 += 1
        per_pixel.append({"view": vid, "row": row, "col": col, "truth_z": tz,
                          "supporter_ids": sorted(sup)})
    parity = {"n_excluded": len(excluded), "n_pixels_ge3_reliable_supporters": int(n_ge3),
              "expected_ge3": 178, "unique_subset_pairs": len(subset)}
    return subset, per_pixel, parity


def bounds_movement(model, credible_depths_by_view, excluded_pixels):
    """Unchanged q05+margin range with credible depths appended (in memory)."""
    out = {}
    for vid in TARGET_VIEWS:
        cam = camdict_for_view(model, vid)
        im = model["images"][vid]
        entries, _counts = w43.collect_view_depths(
            model["points"], im["observation_ids"], cam["params9"], im["R"], im["t"],
            cam["width"], cam["height"])
        base = [e["z"] for e in entries]
        base_range = w43.production_range(base)
        rows = [p for p in excluded_pixels if int(p["view"]) == vid]
        truths = [float(p["truth_z"]) for p in rows]
        variants = {}
        for label, extra in credible_depths_by_view.items():
            add = [float(z) for z in extra.get(vid, [])]
            rng = w43.production_range(base + add)
            variants[label] = {
                "n_added": int(len(add)),
                "new_min_depth": rng["min_depth"], "new_max_depth": rng["max_depth"],
                "new_q05": rng["q05"], "new_q95": rng["q95"],
                "sample_count": rng["sample_count"],
                "delta_min_depth": float(rng["min_depth"] - base_range["min_depth"]),
                "n_excluded_truths_ge_new_min": int(sum(1 for t in truths if t >= rng["min_depth"])),
                "n_excluded_truths_ge_new_q05": int(sum(1 for t in truths if t >= rng["q05"])),
            }
        out[str(vid)] = {"name": im["name"], "base": base_range,
                         "n_excluded_in_view": len(rows), "variants": variants}
    return out


def frac_entry(num, den):
    return {"n": int(num), "denominator": int(den),
            "fraction": (float(num) / float(den)) if den else None}


# ---------------------------------------------------------------------------
# Audit driver
# ---------------------------------------------------------------------------

def run_audit(out_dir: Path) -> dict:
    t_start = time.perf_counter()
    timings = {}
    out_dir = Path(out_dir)
    model = load_retained_model()
    timings["load_model_s"] = time.perf_counter() - t_start
    lum_by_vid, image_hashes = load_luminance_images(model)
    timings["load_images_s"] = time.perf_counter() - t_start

    parity = mirror_parity_check(model, lum_by_vid)
    timings["mirror_parity_s"] = time.perf_counter() - t_start

    eligible = enumerate_eligible(model)
    eligible_set = set(eligible)
    subset, per_pixel, subset_parity = label_w43_subset(model)
    subset_parity_ok = bool(
        subset_parity["n_excluded"] == 209
        and subset_parity["n_pixels_ge3_reliable_supporters"] == 178
        and subset.issubset(eligible_set))
    timings["enumerate_label_s"] = time.perf_counter() - t_start

    result = {
        "schema": SCHEMA,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "inputs": {"align_dir": str(ALIGN_DIR), "dense_legacy": str(DENSE_LEGACY),
                   "images_dir": str(IMAGES_DIR),
                   "w37_audit": str(W37_ROOT / "audit.json"),
                   "w43_audit": "D:/ARCMesh/W43-range-source-20261212/audit.json"},
        "frozen_constants": {
            "target_views": list(TARGET_VIEWS), "patch_radius": PATCH_RADIUS,
            "flat_epsilon": FLAT_EPS, "search_radius_px": SEARCH_R,
            "cost_median_max": COST_MEDIAN_MAX, "cost_per_view_max": COST_PER_VIEW_MAX,
            "min_views": MIN_VIEWS, "min_agree_views": MIN_AGREE_VIEWS,
            "uniqueness_margin": UNIQUENESS_MARGIN, "exclusion_px": EXCLUSION_PX,
            "reciprocal_radius_px": RECIP_R, "reciprocal_tol_px": RECIP_TOL_PX,
            "reciprocal_cost_max": RECIP_COST_MAX,
            "geom_median_reproj_max_px": GEOM_MEDIAN_REPROJ_MAX_PX,
            "parity_stride": PARITY_STRIDE, "parity_cost_tol": PARITY_COST_TOL,
            "tol_z_native": model["tol_z"], "voxel_native": model["voxel_native"],
            "local_radius_px_posthoc": LOCAL_RADIUS_PX,
        },
        "image_sha256": {str(k): v for k, v in sorted(image_hashes.items())},
        "mirror_parity": parity,
        "subset_parity": {**subset_parity, "ok": bool(subset_parity_ok),
                          "subset_subset_of_eligible": bool(subset.issubset(eligible_set))},
        "n_eligible_pairs": len(eligible),
        "obs_duplicate_rows_by_view": {str(k): int(v) for k, v in sorted(model["dup_counts"].items())},
    }
    if not (parity["ok"] and subset_parity_ok):
        result["verdict"] = "PARITY_FAIL_CLOSED"
        result["decision"] = "unresolved"
        result["note"] = ("Mirror parity vs retained W37 costs and/or W43 subset "
                          "labelling parity failed; matching withheld (fail closed).")
        result["timings_s"] = {**timings, "total_s": time.perf_counter() - t_start}
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "audit.json").write_text(
            json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
        return result

    # Ray maps (undistorted normalised coords) per view, cached on demand.
    ray_maps = {}

    def get_ray_map(vid):
        if vid not in ray_maps:
            cam = camdict_for_view(model, vid)
            ray_maps[vid] = ray_maps_for_camera(cam["params9"], cam["width"], cam["height"])
        return ray_maps[vid]

    def ensure_rays(vid):
        return get_ray_map(vid)

    # Dense visibility proxy maps for affected views only.
    dense_maps = {}
    for vid in TARGET_VIEWS:
        depth_map, valid_map = load_refined_depths(vid)
        dense_maps[vid] = (depth_map, valid_map)
    timings["dense_load_s"] = time.perf_counter() - t_start

    def attach_visibility(rec):
        vid = int(rec["target_view"])
        if vid in dense_maps and rec.get("pred_u") is not None and math.isfinite(rec["pred_u"]):
            dm, vm = dense_maps[vid]
            rec["visibility_dense"] = visibility_class(
                rec["pred_u"], rec["pred_v"], rec["pred_z"], dm, vm, model["tol_z"])
        else:
            rec["visibility_dense"] = "no_dense_valid"
        return rec

    records = []

    # --- Primary blind loop over ALL eligible pairs (no truth access). ---
    t_loop = time.perf_counter()
    target_entries = {}
    for vid in TARGET_VIEWS:
        ensure_rays(vid)
        target_entries[vid] = {"view": vid, "cam": camdict_for_view(model, vid),
                               "lum": lum_by_vid[vid], "uv": None}
    for (pid, vid) in eligible:
        src = obs_entries_for_point(model, lum_by_vid, pid, exclude_view=None)
        for e in src:
            ensure_rays(e["view"])
        rec = evaluate_pair(np.array(model["points"][pid]["position"], dtype=float),
                            target_entries[vid], src, ray_maps, point_id=pid)
        rec["kind"] = "eligible"
        attach_visibility(rec)
        records.append(rec)
    timings["eligible_loop_s"] = time.perf_counter() - t_loop

    by_key = {(int(r["point_id"]), int(r["target_view"])): r
              for r in records if r["point_id"] is not None}

    def subset_records():
        return [by_key[k] for k in sorted(subset) if k in by_key]

    def credible_count(rows, med_max=COST_MEDIAN_MAX, per_view_max=COST_PER_VIEW_MAX):
        if (med_max, per_view_max) == (COST_MEDIAN_MAX, COST_PER_VIEW_MAX):
            return int(sum(1 for r in rows if r.get("credible")))
        return int(sum(1 for r in rows if credible_under_thresholds(r, med_max, per_view_max)))

    # --- Hard negatives on the W43 subset (still blind scoring). ---
    reliable_sorted = sorted(pid for pid, m in model["meta"].items() if m["reliable"])
    index_of = {pid: i for i, pid in enumerate(reliable_sorted)}
    neg_records = []
    t_neg = time.perf_counter()
    for (pid, vid) in sorted(subset):
        P = np.array(model["points"][pid]["position"], dtype=float)
        # Wrong-point templates: cyclically shifted reliable point's track.
        wi = reliable_sorted[(index_of[pid] + WRONG_POINT_OFFSET) % len(reliable_sorted)]
        wrong_src = [e for e in obs_entries_for_point(model, lum_by_vid, wi)
                     if e["view"] != vid]
        for e in wrong_src:
            ensure_rays(e["view"])
        r_wrong = evaluate_pair(P, target_entries[vid], wrong_src, ray_maps, point_id=pid)
        r_wrong["kind"] = "negative_wrong_template"
        r_wrong["wrong_point_id"] = int(wi)
        attach_visibility(r_wrong)
        neg_records.append(r_wrong)
        # Shifted centre with correct templates.
        src = obs_entries_for_point(model, lum_by_vid, pid)
        for e in src:
            ensure_rays(e["view"])
        base_rec = by_key.get((pid, vid))
        override = None
        if base_rec is not None and base_rec.get("centre_x") is not None:
            override = (int(base_rec["centre_x"]) + SHIFT_DX,
                        int(base_rec["centre_y"]) + SHIFT_DY)
        r_shift = evaluate_pair(P, target_entries[vid], src, ray_maps,
                                centre_override=override, point_id=pid)
        r_shift["kind"] = "negative_shifted_centre"
        attach_visibility(r_shift)
        neg_records.append(r_shift)
    timings["negatives_s"] = time.perf_counter() - t_neg
    records.extend(neg_records)

    # Exact repeats (determinism).
    repeat_rows = []
    for (pid, vid) in sorted(subset)[:REPEAT_N]:
        src = obs_entries_for_point(model, lum_by_vid, pid)
        rec = evaluate_pair(np.array(model["points"][pid]["position"], dtype=float),
                            target_entries[vid], src, ray_maps, point_id=pid)
        orig = by_key.get((pid, vid), {})
        same = bool(rec.get("credible") == orig.get("credible")
                    and rec.get("best_offset") == orig.get("best_offset")
                    and rec.get("best_cost_median") == orig.get("best_cost_median"))
        repeat_rows.append({"point_id": int(pid), "target_view": int(vid), "identical": same})
    n_repeat_match = int(sum(1 for r in repeat_rows if r["identical"]))

    # --- Observed positives with target withheld (LOO triangulation). ---
    t_pos = time.perf_counter()
    positive_records = []
    positive_leaked_records = []
    for vid in TARGET_VIEWS:
        obs_ids = sorted({pid for pid in model["images"][vid]["observation_ids"]
                          if pid != 0 and model["meta"].get(pid, {}).get("reliable")})
        for pid in obs_ids:
            src = obs_entries_for_point(model, lum_by_vid, pid, exclude_view=vid)
            for e in src:
                ensure_rays(e["view"])
            base = {"point_id": int(pid), "target_view": int(vid), "kind": "positive_loo",
                    "credible": False, "failure_category": "loo_triangulation_failed"}
            if len(src) < 2:
                base["failure_category"] = "insufficient_templates"
                positive_records.append(base)
                continue
            init = triangulate_dlt(src)
            if init is None:
                positive_records.append(base)
                continue
            P_loo, ok_ref, _med = refine_point(init, src)
            if not ok_ref:
                positive_records.append(base)
                continue
            rec = evaluate_pair(P_loo, target_entries[vid], src, ray_maps, point_id=pid)
            rec["kind"] = "positive_loo"
            attach_visibility(rec)
            positive_records.append(rec)
            # Leaked upper-bound sensitivity: stored point (triangulated
            # WITH the target observation) and same withheld templates.
            rec_leak = evaluate_pair(
                np.array(model["points"][pid]["position"], dtype=float),
                target_entries[vid], src, ray_maps, point_id=pid)
            rec_leak["kind"] = "positive_stored_leaked"
            attach_visibility(rec_leak)
            positive_leaked_records.append(rec_leak)
    timings["positives_s"] = time.perf_counter() - t_pos
    records.extend(positive_records)
    records.extend(positive_leaked_records)

    # --- Sensitivities needing extra searches (subset + positives subsets). ---
    t_sens = time.perf_counter()
    sens_records = []
    # Window 16 on W43 subset.
    for (pid, vid) in sorted(subset):
        src = obs_entries_for_point(model, lum_by_vid, pid)
        rec = evaluate_pair(np.array(model["points"][pid]["position"], dtype=float),
                            target_entries[vid], src, ray_maps,
                            search_r=SEARCH_R_SENS, point_id=pid)
        # Interior gate inside evaluate_pair already uses the larger ring via
        # search_r; credible flag is directly comparable.
        rec["kind"] = "sensitivity_window16_subset"
        attach_visibility(rec)
        sens_records.append(rec)
    # Patch radius 4 on W43 subset (primary search radius).
    for (pid, vid) in sorted(subset):
        src = obs_entries_for_point(model, lum_by_vid, pid)
        rec = evaluate_pair(np.array(model["points"][pid]["position"], dtype=float),
                            target_entries[vid], src, ray_maps,
                            patch_radius=PATCH_RADIUS_SENS, point_id=pid)
        rec["kind"] = "sensitivity_patch4_subset"
        attach_visibility(rec)
        sens_records.append(rec)
    # Window 16 on positives (LOO points recomputed deterministically).
    # To bound runtime this reuses stored pred centres via centre_override
    # is NOT equivalent (LOO point differs); positives window sensitivity is
    # therefore reported from stored best offsets only (see summary note).
    timings["sensitivities_s"] = time.perf_counter() - t_sens
    records.extend(sens_records)

    # --- Aggregation (truth only from here: subset labels already fixed). ---
    sub_rows = subset_records()
    elig_rows = [r for r in records if r.get("kind") == "eligible"]
    f_subset = credible_count(sub_rows)
    n_subset = len(sub_rows)

    def by_view_frac(rows):
        out = {}
        for vid in TARGET_VIEWS:
            vr = [r for r in rows if int(r["target_view"]) == vid]
            out[str(vid)] = frac_entry(int(sum(1 for r in vr if r.get("credible"))), len(vr))
        return out

    def failure_crosstab(rows):
        tab = collections.Counter()
        for r in rows:
            tab[(r.get("failure_category"), r.get("visibility_dense"))] += 1
        return {f"{k[0]}|{k[1]}": int(v) for k, v in sorted(tab.items(), key=lambda kv: str(kv[0]))}

    def visibility_frac(rows):
        out = {}
        for cls in ("front_occluder", "at_surface", "behind_dense", "no_dense_valid"):
            vr = [r for r in rows if r.get("visibility_dense") == cls]
            out[cls] = frac_entry(int(sum(1 for r in vr if r.get("credible"))), len(vr))
        return out

    neg_wrong = [r for r in neg_records if r["kind"] == "negative_wrong_template"]
    neg_shift = [r for r in neg_records if r["kind"] == "negative_shifted_centre"]
    fp_wrong = int(sum(1 for r in neg_wrong if r.get("credible")))
    fp_shift = int(sum(1 for r in neg_shift if r.get("credible")))
    fp_pooled_n = fp_wrong + fp_shift
    fp_pooled_d = len(neg_wrong) + len(neg_shift)
    fp_rate = (fp_pooled_n / fp_pooled_d) if fp_pooled_d else None
    precision_failed = bool(fp_rate is not None and fp_rate >= 0.20)

    pos_ok = [r for r in positive_records if r.get("failure_category") != "loo_triangulation_failed"
              and r.get("failure_category") != "insufficient_templates"]
    pos_cred = int(sum(1 for r in positive_records if r.get("credible")))
    pos_sens = (pos_cred / len(pos_ok)) if pos_ok else None
    leak_cred = int(sum(1 for r in positive_leaked_records if r.get("credible")))

    # Pixel-weighted coverage of the 209 excluded primaries (post hoc).
    cred_keys = {(int(r["point_id"]), int(r["target_view"])) for r in sub_rows if r.get("credible")}
    pix_covered = 0
    pix_total = 0
    for pp in per_pixel:
        pix_total += 1
        if any((pid, pp["view"]) in cred_keys for pid in pp["supporter_ids"]):
            pix_covered += 1

    # Bounds movement (in memory only; no model files written).
    all_cred = {}
    sub_cred = {}
    for vid in TARGET_VIEWS:
        all_cred[vid] = [r["pred_z"] for r in elig_rows
                         if int(r["target_view"]) == vid and r.get("credible")]
        sub_cred[vid] = [r["pred_z"] for r in sub_rows
                         if int(r["target_view"]) == vid and r.get("credible")]
    excluded_pixels = [{"view": pp["view"], "truth_z": pp["truth_z"]} for pp in per_pixel]
    bounds = bounds_movement(model, {"all_eligible_credible": all_cred,
                                     "w43_subset_credible_only": sub_cred},
                             excluded_pixels)

    # Cost-threshold sensitivities (exact re-derivation from stored fields).
    cost_sens = {}
    for (med_max, pv_max) in COST_SENSITIVITIES:
        cost_sens[f"median{med_max}_perview{pv_max}"] = frac_entry(
            credible_count(sub_rows, med_max, pv_max), n_subset)
    cost_sens["primary_median0.5_perview0.6"] = frac_entry(f_subset, n_subset)
    # Mean-aggregation photometric-only variant (descriptive).
    mean_photo = int(sum(1 for r in sub_rows
                         if r.get("best_cost_mean") is not None
                         and r["best_cost_mean"] <= COST_MEDIAN_MAX))
    nogates_photo = int(sum(1 for r in sub_rows
                            if r.get("best_cost_median") is not None
                            and r["best_cost_median"] <= COST_MEDIAN_MAX
                            and r.get("agree_views", 0) >= MIN_AGREE_VIEWS))

    def sens_frac(kind):
        rows = [r for r in sens_records if r["kind"] == kind]
        return frac_entry(int(sum(1 for r in rows if r.get("credible"))), len(rows))

    # Offset distribution (registration diagnostic, primary subset).
    offs = [r.get("best_offset") for r in sub_rows if r.get("best_offset")]
    off_mag = [math.hypot(o[0], o[1]) for o in offs] if offs else []
    offset_stats = {
        "n_with_best": len(off_mag),
        "median_px": float(np.median(off_mag)) if off_mag else None,
        "p90_px": float(np.quantile(off_mag, 0.90)) if off_mag else None,
        "frac_at_edge_ring": (float(np.mean([max(abs(o[0]), abs(o[1])) >= SEARCH_R for o in offs]))
                              if offs else None),
    }

    f_primary = (f_subset / n_subset) if n_subset else None
    if precision_failed:
        decision = "inconclusive_precision_failed"
    elif f_primary is not None and f_primary >= 0.50:
        decision = "supports_follow_on"
    elif f_primary is not None and f_primary < 0.10:
        decision = "weak_evidence_this_matcher_only"
    else:
        decision = "inconclusive"

    summary = {
        "decision": decision,
        "primary_fraction_w43_subset": frac_entry(f_subset, n_subset),
        "w43_subset_unique_pairs": int(n_subset),
        "w43_subset_expected_pairs": int(len(subset)),
        "eligible_all_credible": frac_entry(
            int(sum(1 for r in elig_rows if r.get("credible"))), len(elig_rows)),
        "per_view_w43_subset": by_view_frac(sub_rows),
        "per_view_all_eligible": by_view_frac(elig_rows),
        "pixel_weighted_coverage": frac_entry(pix_covered, pix_total),
        "failure_crosstab_w43_subset": failure_crosstab(sub_rows),
        "failure_crosstab_all_eligible": failure_crosstab(elig_rows),
        "visibility_stratified_w43_subset": visibility_frac(sub_rows),
        "visibility_stratified_all_eligible": visibility_frac(elig_rows),
        "positives_loo": frac_entry(pos_cred, len(pos_ok)),
        "positives_loo_attempted": len(positive_records),
        "positives_loo_failures": int(len(positive_records) - len(pos_ok)),
        "positives_stored_leaked_upper_bound": frac_entry(leak_cred, len(positive_leaked_records)),
        "negatives_wrong_template": frac_entry(fp_wrong, len(neg_wrong)),
        "negatives_shifted_centre": frac_entry(fp_shift, len(neg_shift)),
        "negatives_pooled_false_match": frac_entry(fp_pooled_n, fp_pooled_d),
        "precision_failed_ge_0.20": bool(precision_failed),
        "repeats_identical": frac_entry(n_repeat_match, len(repeat_rows)),
        "cost_threshold_sensitivities_w43_subset": cost_sens,
        "mean_aggregation_photometric_only_w43": frac_entry(mean_photo, n_subset),
        "photometric_only_no_reciprocal_geom_w43": frac_entry(nogates_photo, n_subset),
        "sensitivity_window16_w43": sens_frac("sensitivity_window16_subset"),
        "sensitivity_patch4_w43": sens_frac("sensitivity_patch4_subset"),
        "best_offset_stats_w43": offset_stats,
        "bounds_movement": bounds,
        "decision_inputs": {
            "f_primary": f_primary,
            "false_match_rate_pooled": fp_rate,
            "positives_loo_sensitivity": pos_sens,
        },
    }
    result["summary"] = summary
    result["verdict"] = "ATTRIBUTION_COMPLETE"
    result["decision"] = decision
    result["timings_s"] = {**timings, "total_s": time.perf_counter() - t_start}
    result["records_path"] = "pairs.jsonl"

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "audit.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    with (out_dir / "pairs.jsonl").open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, sort_keys=True, allow_nan=False) + "\n")
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    res = run_audit(args.out)
    wall = time.perf_counter() - t0
    print(json.dumps({
        "verdict": res.get("verdict"), "decision": res.get("decision"),
        "mirror_parity_ok": res.get("mirror_parity", {}).get("ok"),
        "subset_parity_ok": res.get("subset_parity", {}).get("ok"),
        "summary_decision_inputs": res.get("summary", {}).get("decision_inputs"),
        "primary_fraction_w43_subset": res.get("summary", {}).get("primary_fraction_w43_subset"),
        "wall_s": wall,
        "timings_s": res.get("timings_s"),
        "out": str(Path(args.out) / "audit.json"),
    }, indent=2, sort_keys=True))
    return 0 if res.get("verdict") == "ATTRIBUTION_COMPLETE" else 2


if __name__ == "__main__":
    sys.exit(main())
