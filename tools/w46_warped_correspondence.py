#!/usr/bin/env python3
"""W46 evaluation-only viewpoint-warped correspondence diagnostic (frozen).

One mechanism is tested on top of the preserved W45 corrected matcher:
fixed observed subpixel templates are warped for the relative viewpoint
through an explicit local plane.  The plane passes through the predicted
point P_pred and its normal is estimated by PCA from the 16 nearest
reliable solved-track neighbour points (excluding the point itself);
its sign is oriented toward the mean observing-camera centre.  No dense
depth/normal, no truth/held-out coordinate and no target observation of
the point enters the warp.  Distortion is handled exactly with the W44
parity mirrors: distorted source pixels are undistorted (Newton) to
rays, rays are intersected with the plane, and intersections are
projected into the other camera with distortion.

Forward score (per observing view): the candidate target centre is the
only search variable, on the same integer +-8 px grid around the rounded
projection of P_pred as W45.  For each fixed template offset the target
sample position is candidate_centre + (plane-mapped offset position -
plane-mapped centre), i.e. the homography footprint of the source patch
transplanted to the candidate centre.  Cost is 1-NCC against the fixed
template values sampled at the observed subpixel source uv; surface is
the median over valid views, winner parabolically refined -- all W45
conventions and thresholds unchanged.

Reverse cycle: the template is sampled once at the actual selected
subpixel target centre; for each observing view the plane footprint of
that target grid is mapped back into the source image and searched
around the observed uv; a view cycles iff its refined winner is within
3 px of the observed subpixel uv at cost <=0.60 (W45 gates unchanged).
Re-triangulation, the photometric/uniqueness/interior gates and the
geometric gate (median-over-all <=2 px and target <=3 px) are exactly
W45's (tools/w45_corrected_correspondence.py, reused read-only).

Retained protocol (frozen in PREREGISTRATION.json before scoring):
stage-1 controls on the W36 retained synthetic RGB + solved geometry,
using the identical W45 positive/negative sample construction, plus one
additional negative kind: shuffled-template LOO positives (every 4th
positive context, templates cyclically taken from the reliable point
+1000, search centre / plane / P_loo unchanged), which puts wrong
templates at the correct projected centre on the positive distribution.
W45 results are compared paired read-only (controls_pairs.jsonl).
Stage-1 gate: positives localized >=70% within 2 px AND credible-and-
localized >=50% of the same denominator AND every negative kind
credible <=10% AND (credible-and-localized fraction minus shuffled-
template credible fraction >= 0.30).  On failure the verdict is
inconclusive, blind scoring is refused fail-closed and no claimant of
unmatchability is made.  On pass, stage 2 enumerates the same eligible
blind pairs, labels the W43 subset only afterwards, and computes the
unchanged q05+margin bounds movement in memory (no model writes).

No reconstruction, no production edits, no W5/real/reserved inputs, no
GPU/downloads/installs/deletes/commits.  Outputs only under the W46
evidence directory; new repo files only.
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
import w44_guided_completion as w44  # noqa: E402
import w45_corrected_correspondence as w45  # noqa: E402

SCHEMA = "arcmesh-w46-warped-correspondence-v1"
TARGET_VIEWS = w45.TARGET_VIEWS
PATCH_RADIUS = w45.PATCH_RADIUS
SEARCH_R = w45.SEARCH_R
RECIP_R = w45.RECIP_R
FLAT_EPS = w45.FLAT_EPS
COST_MEDIAN_MAX = w45.COST_MEDIAN_MAX
COST_PER_VIEW_MAX = w45.COST_PER_VIEW_MAX
MIN_VIEWS = w45.MIN_VIEWS
MIN_AGREE_VIEWS = w45.MIN_AGREE_VIEWS
UNIQUENESS_MARGIN = w45.UNIQUENESS_MARGIN
EXCLUSION_PX = w45.EXCLUSION_PX
RECIP_TOL_PX = w45.RECIP_TOL_PX
RECIP_COST_MAX = w45.RECIP_COST_MAX
RECIP_MIN_VIEWS = w45.RECIP_MIN_VIEWS
RECIP_MIN_FRACTION = w45.RECIP_MIN_FRACTION
GEOM_MEDIAN_MAX_PX = w45.GEOM_MEDIAN_MAX_PX
GEOM_TARGET_MAX_PX = w45.GEOM_TARGET_MAX_PX
LOC_TOL_PX = w45.LOC_TOL_PX

# W46 frozen additions (method constants frozen before retained scoring).
PLANE_NEIGHBOURS = 16
POSITIVE_MIN_FRACTION = 0.70
CRED_LOC_MIN_FRACTION = 0.50
NEGATIVE_MAX_FRACTION = 0.10
DISCRIMINATION_MIN = 0.30
SHUFFLED_STRIDE = 4
WRONG_POINT_OFFSET = w45.WRONG_POINT_OFFSET
SHIFT_DX = w45.SHIFT_DX
SHIFT_DY = w45.SHIFT_DY
REPEAT_N = w45.REPEAT_N
OCCLUDED_DENSE_N = w45.OCCLUDED_DENSE_N
OCCLUDED_INMEMORY_N = w45.OCCLUDED_INMEMORY_N
REPEATED_N = w45.REPEATED_N
EXPECTED_ELIGIBLE = w45.EXPECTED_ELIGIBLE
EXPECTED_SUBSET_PAIRS = w45.EXPECTED_SUBSET_PAIRS
BLIND_MIN_FRACTION = w45.BLIND_MIN_FRACTION
NEGATIVE_KINDS = ("negative_wrong_template", "negative_shifted_centre",
                  "negative_occluded_dense", "negative_occluded_inmemory",
                  "negative_repeated_pattern", "negative_shuffled_template_loo")
ANGLE_BINS = ((0.0, 20.0), (20.0, 40.0), (40.0, 60.0), (60.0, math.inf))
SCALE_MIN_BINS = ((0.8, math.inf), (0.5, 0.8), (0.0, 0.5))
WARP_DEV_BINS = ((0.0, 0.5), (0.5, 1.5), (1.5, 3.0), (3.0, math.inf))

W36_ROOT = w44.W36_ROOT
W37_ROOT = w44.W37_ROOT
ALIGN_DIR = w44.ALIGN_DIR
IMAGES_DIR = w44.IMAGES_DIR
DENSE_LEGACY = w44.DENSE_LEGACY
DEFAULT_OUT = Path("D:/ARCMesh/W46-warped-correspondence-20261212")
W45_ROOT = Path("D:/ARCMesh/W45-corrected-correspondence-20261212")
W44_ROOT = Path("D:/ARCMesh/W44-guided-completion-20261212")


class W46Refusal(RuntimeError):
    pass


def _f(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def camera_centre(cam):
    R = np.asarray(cam["R"], dtype=float)
    t = np.asarray(cam["t"], dtype=float)
    return -R.T @ t


def _unit_normal(normal):
    n = np.asarray(normal, dtype=float).ravel()
    if n.shape != (3,) or not np.all(np.isfinite(n)):
        return None
    norm = float(np.linalg.norm(n))
    if norm <= 0.0 or not math.isfinite(norm):
        return None
    return n / norm


# ---------------------------------------------------------------------------
# Local plane from solved-track neighbours (PCA). No dense/truth input.
# ---------------------------------------------------------------------------

def plane_normal_pca(neighbour_points, P_pred, orientation_centres=None):
    """Plane normal = smallest-eigenvector direction of neighbour PCA.

    Returns (unit_normal_or_None, diag). The plane itself is understood to
    pass through P_pred; only the normal is taken from the neighbours.
    Sign is oriented toward the mean orientation (observing) centre.
    """
    diag = {"n_neighbours": 0, "eigenvalues": None, "rms_to_plane": None,
            "extent_mid": None, "extent_max": None, "centroid": None}
    pts = np.asarray(neighbour_points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3:
        return None, diag
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    diag["n_neighbours"] = int(len(pts))
    if len(pts) < 4:
        return None, diag
    centroid = pts.mean(axis=0)
    centred = pts - centroid
    cov = centred.T @ centred / float(len(pts))
    try:
        eigvals, eigvecs = np.linalg.eigh(cov)
    except np.linalg.LinAlgError:
        return None, diag
    diag["eigenvalues"] = [_f(v) for v in eigvals]
    diag["rms_to_plane"] = _f(math.sqrt(max(float(eigvals[0]), 0.0)))
    diag["extent_mid"] = _f(math.sqrt(max(float(eigvals[1]), 0.0)))
    diag["extent_max"] = _f(math.sqrt(max(float(eigvals[2]), 0.0)))
    diag["centroid"] = [_f(c) for c in centroid]
    if not np.all(np.isfinite(eigvals)) or float(eigvals[1]) <= 0.0:
        return None, diag
    normal = _unit_normal(eigvecs[:, 0])
    if normal is None:
        return None, diag
    if orientation_centres is not None and len(orientation_centres):
        ref = np.asarray(orientation_centres, dtype=float).mean(axis=0) \
            - np.asarray(P_pred, dtype=float)
        if float(normal @ ref) < 0.0:
            normal = -normal
    return normal, diag


def nearest_reliable_neighbours(positions, reliable_ids, P_query, exclude_pid,
                                k: int = PLANE_NEIGHBOURS):
    """k nearest reliable solved points to P_query, excluding exclude_pid."""
    pos = np.asarray(positions, dtype=float)
    ids = [int(v) for v in reliable_ids]
    if pos.size == 0 or len(ids) == 0:
        return np.zeros((0, 3)), []
    q = np.asarray(P_query, dtype=float)
    d2 = np.sum((pos - q) ** 2, axis=1)
    kth = int(min(len(ids) - 1, k + 2))
    cand = np.argpartition(d2, kth)[:kth + 1]
    cand = cand[np.argsort(d2[cand])]
    chosen_idx, chosen_ids = [], []
    for idx in cand:
        pid = ids[int(idx)]
        if pid == int(exclude_pid):
            continue
        chosen_idx.append(int(idx)); chosen_ids.append(pid)
        if len(chosen_ids) >= k:
            break
    if chosen_idx:
        return pos[chosen_idx], chosen_ids
    return np.zeros((0, 3)), []


# ---------------------------------------------------------------------------
# Plane-induced displacement fields with distortion (W44 mirrors).
# ---------------------------------------------------------------------------

def plane_intersections(cam, pixels_uv, P_pred, normal):
    """Distorted pixels -> world points on the plane through P_pred.

    Returns (X (N,3), valid (N,)). Rays are undistorted first; the ray
    must meet the plane in front of the camera (lambda > 0).
    """
    params = cam["params9"]
    fx, fy, cx, cy = (float(params[i]) for i in range(4))
    pix = np.asarray(pixels_uv, dtype=float)
    xd = (pix[:, 0] - cx) / fx
    yd = (pix[:, 1] - cy) / fy
    xn, yn, ok = w44.undistort_points(params, xd, yd)
    dirs_cam = np.stack([xn, yn, np.ones_like(xn)], axis=1)
    R = np.asarray(cam["R"], dtype=float)
    dirs_world = dirs_cam @ R
    C = camera_centre(cam)
    n = np.asarray(normal, dtype=float)
    denom = dirs_world @ n
    numer = float(n @ (np.asarray(P_pred, dtype=float) - C))
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = np.where(np.abs(denom) > 1e-12, numer / denom, np.nan)
    valid = ok & np.isfinite(denom) & (np.abs(denom) > 1e-12) \
        & np.isfinite(lam) & (lam > 0.0)
    X = C[None, :] + np.where(valid, lam, 0.0)[:, None] * dirs_world
    X = np.where(valid[:, None], X, np.asarray(P_pred, dtype=float)[None, :])
    return X, valid


def displacements_between(entry_cam, entry_uv, other_cam, P_pred, normal,
                          patch_radius: int = PATCH_RADIUS):
    """Other-image displacements of the entry patch footprint on the plane.

    Entry patch pixels are entry_uv + integer offsets. Their plane
    intersections are projected (with distortion) into other_cam.
    Returns (disp (M,2), valid (M,), centre_mapped (2,) or None); disp is
    relative to the mapped centre pixel, so disp[centre] == (0,0).
    """
    offs = w45.patch_offsets(patch_radius)
    uv = np.asarray(entry_uv, dtype=float)
    pix = uv[None, :] + offs
    X, valid = plane_intersections(entry_cam, pix, P_pred, normal)
    u, v, _z, pvalid, _in = w44.project_many(
        other_cam["params9"], other_cam["R"], other_cam["t"], X,
        other_cam["width"], other_cam["height"])
    valid = valid & pvalid & np.isfinite(u) & np.isfinite(v)
    centre_k = int(patch_radius * (2 * patch_radius + 1) + patch_radius)
    centre_mapped = None
    if bool(valid[centre_k]):
        centre_mapped = np.array([float(u[centre_k]), float(v[centre_k])])
        disp = np.stack([u, v], axis=1) - centre_mapped[None, :]
    else:
        disp = np.full((len(offs), 2), np.nan)
    return disp, valid, centre_mapped


def _viewing_angle_deg(P, cam_a, cam_b):
    a = camera_centre(cam_a) - np.asarray(P, dtype=float)
    b = camera_centre(cam_b) - np.asarray(P, dtype=float)
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na <= 0.0 or nb <= 0.0:
        return None
    cosang = float(np.clip((a @ b) / (na * nb), -1.0, 1.0))
    return math.degrees(math.acos(cosang))


def _affine_singular_values(offs, disp):
    try:
        A, *_rest = np.linalg.lstsq(offs, disp, rcond=None)
        sv = np.linalg.svd(A, compute_uv=False)
    except np.linalg.LinAlgError:
        return None
    if sv.shape != (2,) or not np.all(np.isfinite(sv)):
        return None
    return float(sv[0]), float(sv[1])


# ---------------------------------------------------------------------------
# Forward warped surface: fixed templates, target-only search.
# ---------------------------------------------------------------------------

def forward_surface_warped(P_pred, target_entry, source_entries, plane_normal,
                           patch_radius: int = PATCH_RADIUS,
                           search_r: int = SEARCH_R, centre_override=None):
    """Median warped fixed-template cost surface over the target grid.

    Takes NO truth/held-out input. Returns status dict mirroring
    w45.forward_surface plus warp diagnostics.
    """
    t_cam = target_entry["cam"]
    t_lum = target_entry["lum"]
    P = np.asarray(P_pred, dtype=float)
    n = _unit_normal(plane_normal) if plane_normal is not None else None
    u0, v0, z0, valid, in_image = w44.project_many(
        t_cam["params9"], t_cam["R"], t_cam["t"], P.reshape(1, 3),
        t_cam["width"], t_cam["height"])
    out = {"status": "ok", "pred_u": _f(u0[0]), "pred_v": _f(v0[0]),
           "pred_z": _f(z0[0])}
    if not (bool(valid[0]) and bool(in_image[0])):
        out["status"] = "projection_invalid"
        return out
    if n is None:
        out["status"] = "plane_invalid"
        return out
    if centre_override is None:
        cx0, cy0 = int(round(float(u0[0]))), int(round(float(v0[0])))
    else:
        cx0, cy0 = int(centre_override[0]), int(centre_override[1])
    out.update({"centre_x": cx0, "centre_y": cy0})
    win = w45.window_patches(t_lum, (cx0, cy0), search_r, patch_radius)
    if win is None:
        out["status"] = "border_invalid"
        return out
    offsets, _patches = win
    centres = np.stack([cx0 + offsets[:, 0], cy0 + offsets[:, 1]], axis=1).astype(float)
    offs = w45.patch_offsets(patch_radius)
    templates, per_view = [], []
    devs, sv_mins, sv_maxs, mapped_offsets = [], [], [], []
    angles = []
    for entry in source_entries:
        uv = entry.get("uv")
        info = {"view": int(entry["view"]), "valid": False}
        ang = _viewing_angle_deg(P, entry["cam"], t_cam)
        if ang is not None:
            angles.append(ang)
        if uv is None:
            templates.append(info); per_view.append(np.full(len(offsets), np.nan))
            continue
        vals, ok, var = w45.sample_fixed_template(entry["lum"], uv, patch_radius)
        disp, disp_ok, centre_mapped = displacements_between(
            entry["cam"], uv, t_cam, P, n, patch_radius)
        info.update({"ok_sample": bool(ok), "var": _f(var),
                     "disp_ok": bool(np.all(disp_ok))})
        if centre_mapped is not None:
            info["mapped_centre"] = [_f(centre_mapped[0]), _f(centre_mapped[1])]
            mapped_offsets.append(float(math.hypot(
                centre_mapped[0] - float(u0[0]), centre_mapped[1] - float(v0[0]))))
        if ok and var >= FLAT_EPS and bool(np.all(disp_ok)):
            info["valid"] = True
            sample_pos = (centres[:, None, :] + disp[None, :, :]).reshape(-1, 2)
            sampled, sok = w44.bilinear_sample_many(
                t_lum, sample_pos[:, 0], sample_pos[:, 1])
            patches = sampled.reshape(len(offsets), -1)
            row_ok = sok.reshape(len(offsets), -1).all(axis=1)
            costs = w45.zncc_costs_vs_template(patches, vals)
            costs = np.where(row_ok, costs, np.nan)
            dev = disp - offs
            devs.append(dev)
            sv = _affine_singular_values(offs, disp)
            if sv is not None:
                sv_maxs.append(sv[0]); sv_mins.append(sv[1])
        else:
            costs = np.full(len(offsets), np.nan)
        templates.append(info); per_view.append(costs)
    C = np.stack(per_view, axis=0) if per_view else np.zeros((0, len(offsets)))
    n_valid = np.sum(np.isfinite(C), axis=0) if C.size else np.zeros(len(offsets), dtype=int)
    n_templates = int(sum(1 for t in templates if t["valid"]))
    median_surface = (np.where(n_valid >= MIN_VIEWS, w44._nanmedian_axis0(C, n_valid), np.nan)
                      if C.size else np.full(len(offsets), np.nan))
    warp_diag = {
        "angle_median_deg": _f(np.median(angles)) if angles else None,
        "angle_max_deg": _f(max(angles)) if angles else None,
        "warp_dev_max_px": None, "warp_dev_rms_px": None,
        "scale_sv_min_median": _f(np.median(sv_mins)) if sv_mins else None,
        "scale_sv_max_median": _f(np.median(sv_maxs)) if sv_maxs else None,
        "mapped_centre_offset_median_px": _f(np.median(mapped_offsets)) if mapped_offsets else None,
    }
    if devs:
        dev_all = np.concatenate(devs, axis=0)
        warp_diag["warp_dev_max_px"] = _f(np.max(np.linalg.norm(dev_all, axis=1)))
        warp_diag["warp_dev_rms_px"] = _f(np.sqrt(np.mean(np.sum(dev_all ** 2, axis=1))))
    out.update({"status": "ok", "offsets": offsets, "median_surface": median_surface,
                "per_view_costs": C, "templates": templates,
                "n_valid_templates": n_templates, "centre_x": cx0, "centre_y": cy0,
                "warp_diagnostics": warp_diag})
    return out


# ---------------------------------------------------------------------------
# Reverse warped cycle search from the actual selected target patch.
# ---------------------------------------------------------------------------

def reverse_cycle_search_warped(selected_centre_sub, target_entry, source_entries,
                                P_pred, plane_normal,
                                patch_radius: int = PATCH_RADIUS,
                                recip_r: int = RECIP_R):
    """Search each observing view for the actual selected target template
    warped back through the same plane; winner compared with observed uv."""
    n = _unit_normal(plane_normal) if plane_normal is not None else None
    out = {"ok": False, "template_ok": False, "template_var": None,
           "views": {}, "n_evaluated": 0, "n_pass": 0, "pass_fraction": None}
    if n is None:
        return out
    tvals, tok, tvar = w45.sample_fixed_template(
        target_entry["lum"], selected_centre_sub, patch_radius)
    out["template_ok"] = bool(tok and tvar >= FLAT_EPS)
    out["template_var"] = _f(tvar)
    if not out["template_ok"]:
        return out
    P = np.asarray(P_pred, dtype=float)
    for entry in source_entries:
        uv = entry.get("uv")
        rec = {"evaluated": False, "ok": False}
        out["views"][str(int(entry["view"]))] = rec
        if uv is None:
            continue
        c_int = (int(round(float(uv[0]))), int(round(float(uv[1]))))
        win = w45.window_patches(entry["lum"], c_int, recip_r, patch_radius)
        if win is None:
            rec["reason"] = "border_invalid"
            continue
        offsets, _patches = win
        disp, disp_ok, centre_mapped = displacements_between(
            target_entry["cam"], selected_centre_sub, entry["cam"], P, n,
            patch_radius)
        if centre_mapped is None or not bool(np.all(disp_ok)):
            rec["reason"] = "plane_invalid"
            continue
        centres = np.stack([c_int[0] + offsets[:, 0],
                            c_int[1] + offsets[:, 1]], axis=1).astype(float)
        sample_pos = (centres[:, None, :] + disp[None, :, :]).reshape(-1, 2)
        sampled, sok = w44.bilinear_sample_many(
            entry["lum"], sample_pos[:, 0], sample_pos[:, 1])
        patches = sampled.reshape(len(offsets), -1)
        row_ok = sok.reshape(len(offsets), -1).all(axis=1)
        costs = w45.zncc_costs_vs_template(patches, tvals)
        costs = np.where(row_ok, costs, np.nan)
        finite = np.isfinite(costs)
        if not bool(finite.any()):
            rec["reason"] = "flat_no_support"
            continue
        k = int(np.nanargmin(costs))
        sx, sy = w45.refine_winner_subpixel(offsets, costs, k)
        rev_sub = [float(c_int[0] + int(offsets[k][0]) + sx),
                   float(c_int[1] + int(offsets[k][1]) + sy)]
        dist = float(math.hypot(rev_sub[0] - float(uv[0]), rev_sub[1] - float(uv[1])))
        cost = float(costs[k])
        rec.update({"evaluated": True, "best_centre_int": [int(c_int[0] + int(offsets[k][0])),
                                                           int(c_int[1] + int(offsets[k][1]))],
                    "best_centre_sub": rev_sub, "best_cost": _f(cost),
                    "dist_px": _f(dist), "observed_uv": [_f(uv[0]), _f(uv[1])]})
        rec["ok"] = bool(dist <= RECIP_TOL_PX and cost <= RECIP_COST_MAX)
        out["n_evaluated"] += 1
        out["n_pass"] += int(rec["ok"])
    if out["n_evaluated"]:
        out["pass_fraction"] = out["n_pass"] / float(out["n_evaluated"])
    out["ok"] = bool(out["n_pass"] >= RECIP_MIN_VIEWS
                     and out["pass_fraction"] is not None
                     and out["pass_fraction"] >= RECIP_MIN_FRACTION)
    return out


# ---------------------------------------------------------------------------
# Pair evaluation: warped forward + W45 downstream gates verbatim.
# ---------------------------------------------------------------------------

def evaluate_pair_warped(P_pred, target_entry, source_entries, plane_normal,
                         plane_diag=None, patch_radius: int = PATCH_RADIUS,
                         search_r: int = SEARCH_R, centre_override=None,
                         point_id=None):
    """Score one (predicted point, target view) pair. No truth input."""
    n = _unit_normal(plane_normal) if plane_normal is not None else None
    rec = {"point_id": None if point_id is None else int(point_id),
           "target_view": int(target_entry["view"]),
           "n_source_views": int(len(source_entries)),
           "credible": False, "failure_category": "border_invalid",
           "plane": {"normal": None if n is None else [_f(c) for c in n],
                     "diag": plane_diag},
           "gates": {"border_ok": False, "plane_ok": False, "templates_ok": False,
                     "cost_ok": False, "agree_ok": False,
                     "uniqueness_ok": False, "interior_ok": False,
                     "reciprocal_ok": False, "geometric_ok": False}}
    surf = forward_surface_warped(P_pred, target_entry, source_entries, n,
                                  patch_radius=patch_radius, search_r=search_r,
                                  centre_override=centre_override)
    rec["pred_u"], rec["pred_v"], rec["pred_z"] = surf["pred_u"], surf["pred_v"], surf["pred_z"]
    if surf["status"] == "projection_invalid":
        return rec
    if surf["status"] == "plane_invalid":
        rec["failure_category"] = "plane_invalid"
        return rec
    if surf["status"] == "border_invalid":
        rec["centre_x"], rec["centre_y"] = surf.get("centre_x"), surf.get("centre_y")
        return rec
    rec["gates"]["border_ok"] = True
    rec["gates"]["plane_ok"] = True
    rec["warp_diagnostics"] = surf.get("warp_diagnostics")
    rec["centre_x"], rec["centre_y"] = int(surf["centre_x"]), int(surf["centre_y"])
    rec["n_valid_templates"] = int(surf["n_valid_templates"])
    rec["templates"] = surf["templates"]
    if surf["n_valid_templates"] < MIN_VIEWS:
        rec["failure_category"] = "insufficient_templates"
        return rec
    rec["gates"]["templates_ok"] = True
    offsets, surface, C = surf["offsets"], surf["median_surface"], surf["per_view_costs"]
    finite = np.isfinite(surface)
    rec["n_finite_centres"] = int(finite.sum())
    if not bool(finite.any()):
        rec["failure_category"] = "flat_no_support"
        return rec
    best_k = int(np.nanargmin(surface))
    dx, dy = int(offsets[best_k][0]), int(offsets[best_k][1])
    best_cost = float(surface[best_k])
    sx, sy = w45.refine_winner_subpixel(offsets, surface, best_k)
    winner_sub = [float(rec["centre_x"] + dx + sx), float(rec["centre_y"] + dy + sy)]
    rec["best_offset"] = [dx, dy]
    rec["best_centre_int"] = [int(rec["centre_x"] + dx), int(rec["centre_y"] + dy)]
    rec["best_centre_subpixel"] = winner_sub
    rec["best_cost_median"] = _f(best_cost)
    best_per_view = C[:, best_k]
    finite_pv = best_per_view[np.isfinite(best_per_view)]
    rec["best_cost_mean"] = _f(finite_pv.mean()) if finite_pv.size else None
    rec["n_valid_views_at_best"] = int(finite_pv.size)
    rec["per_view_costs_at_best"] = {
        str(int(e["view"])): _f(c) for e, c in zip(source_entries, best_per_view)}
    agree = int(np.sum(finite_pv <= COST_PER_VIEW_MAX)) if finite_pv.size else 0
    rec["agree_views"] = agree
    dists = np.hypot(offsets[:, 0] - dx, offsets[:, 1] - dy)
    far = finite & (dists > EXCLUSION_PX)
    second = _f(np.min(surface[far])) if bool(far.any()) else None
    rec["second_cost"] = second
    rec["uniqueness_margin"] = (None if second is None else _f(second - best_cost))
    interior = bool(abs(dx) < search_r and abs(dy) < search_r)
    rec["interior"] = interior
    cost_ok = bool(best_cost <= COST_MEDIAN_MAX)
    agree_ok = bool(rec["n_valid_views_at_best"] >= MIN_VIEWS and agree >= MIN_AGREE_VIEWS)
    uniq_ok = bool(second is not None and rec["uniqueness_margin"] is not None
                   and rec["uniqueness_margin"] >= UNIQUENESS_MARGIN)
    rec["gates"].update({"cost_ok": cost_ok, "agree_ok": agree_ok,
                         "uniqueness_ok": uniq_ok, "interior_ok": interior})
    if not (cost_ok and agree_ok):
        rec["failure_category"] = "descriptor_failure_cost"
        return rec
    if not uniq_ok:
        rec["failure_category"] = "ambiguous_uniqueness"
        return rec
    if not interior:
        rec["failure_category"] = "window_edge_registration"
        return rec
    recip = reverse_cycle_search_warped(winner_sub, target_entry, source_entries,
                                        P_pred, n, patch_radius=patch_radius)
    rec["reciprocal"] = recip
    if not recip["ok"]:
        rec["failure_category"] = "reciprocal_asymmetric"
        return rec
    rec["gates"]["reciprocal_ok"] = True
    geom = w45.geometric_check(P_pred, source_entries, target_entry, winner_sub)
    rec["geometric"] = geom
    if not geom["ok"]:
        rec["failure_category"] = "geometric_inconsistent"
        return rec
    rec["gates"]["geometric_ok"] = True
    rec["credible"] = True
    rec["failure_category"] = "credible_match"
    return rec


# ---------------------------------------------------------------------------
# Retained controls (stage 1), paired W45 read-only.
# ---------------------------------------------------------------------------

def _target_entries(model, lum_by_vid):
    return {vid: {"view": int(vid), "cam": w44.camdict_for_view(model, vid),
                  "lum": lum_by_vid[vid], "uv": None}
            for vid in TARGET_VIEWS}


def _plane_for(P_query, exclude_pid, positions, reliable_ids, orientation_entries):
    neigh_pts, neigh_ids = nearest_reliable_neighbours(
        positions, reliable_ids, P_query, exclude_pid, PLANE_NEIGHBOURS)
    centres = [camera_centre(e["cam"]) for e in orientation_entries] \
        if orientation_entries else None
    normal, diag = plane_normal_pca(neigh_pts, P_query, centres)
    diag = dict(diag)
    diag["neighbour_ids"] = [int(v) for v in neigh_ids]
    return normal, diag


def _frac_entry(n_cred, denom):
    return {"n_credible": int(n_cred), "denominator": int(denom),
            "fraction": (n_cred / denom if denom else None)}


def _cred_frac(rows):
    return _frac_entry(int(sum(1 for r in rows if r.get("credible"))), len(rows))


def _bin_label(value, bins):
    if value is None:
        return "missing"
    for i, (lo, hi) in enumerate(bins):
        if lo <= value < hi:
            return str(i)
    return str(len(bins) - 1)


def _strata_table(records, field, bins):
    groups = collections.defaultdict(list)
    for r in records:
        diag = r.get("warp_diagnostics") or {}
        groups[_bin_label(diag.get(field), bins)].append(r)
    table = {}
    order = [str(i) for i in range(len(bins))] + ["missing"]
    for label in order:
        rows = groups.get(label, [])
        loc = int(sum(1 for r in rows if r.get("localized")))
        cl = int(sum(1 for r in rows if r.get("credible") and r.get("localized")))
        bin_lo, bin_hi = bins[int(label)] if label != "missing" else (None, None)
        table[label] = {
            "bin": ("missing" if label == "missing"
                    else [bin_lo, "inf" if math.isinf(bin_hi) else bin_hi]),
            "denominator": len(rows),
            "localized": _frac_entry(loc, len(rows)),
            "credible_and_localized": _frac_entry(cl, len(rows)),
            "credible": _cred_frac(rows)}
    return table


def _load_w45_paired():
    pairs_path = W45_ROOT / "controls_pairs.jsonl"
    controls_path = W45_ROOT / "controls.json"
    pos = {}
    neg = {}
    if pairs_path.exists():
        with pairs_path.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("point_id") is None:
                    continue
                key = (int(r["point_id"]), int(r["target_view"]))
                if r.get("kind") == "positive_loo":
                    pos[key] = r
                elif str(r.get("kind", "")).startswith("negative_"):
                    neg[(str(r["kind"]),) + key] = r
    summary = None
    if controls_path.exists():
        summary = json.loads(controls_path.read_text(encoding="utf-8"))
    return pos, neg, summary


def _paired_report(pos_denom_records, neg_records):
    w45_pos, w45_neg, w45_summary = _load_w45_paired()
    loc2 = {"both_localized": 0, "w46_only_localized": 0,
            "w45_only_localized": 0, "neither_localized": 0, "matched": 0}
    cl2 = {"both_credible_and_localized": 0, "w46_only_credible_and_localized": 0,
           "w45_only_credible_and_localized": 0, "neither_credible_and_localized": 0}
    cred2 = {"both_credible": 0, "w46_only_credible": 0,
             "w45_only_credible": 0, "neither_credible": 0}
    for r in pos_denom_records:
        key = (int(r["point_id"]), int(r["target_view"]))
        o = w45_pos.get(key)
        if o is None:
            continue
        loc2["matched"] += 1
        l46, l45 = bool(r.get("localized")), bool(o.get("localized"))
        c46, c45 = bool(r.get("credible")), bool(o.get("credible"))
        cl46, cl45 = bool(l46 and c46), bool(l45 and c45)
        if l46 and l45: loc2["both_localized"] += 1
        elif l46: loc2["w46_only_localized"] += 1
        elif l45: loc2["w45_only_localized"] += 1
        else: loc2["neither_localized"] += 1
        if cl46 and cl45: cl2["both_credible_and_localized"] += 1
        elif cl46: cl2["w46_only_credible_and_localized"] += 1
        elif cl45: cl2["w45_only_credible_and_localized"] += 1
        else: cl2["neither_credible_and_localized"] += 1
        if c46 and c45: cred2["both_credible"] += 1
        elif c46: cred2["w46_only_credible"] += 1
        elif c45: cred2["w45_only_credible"] += 1
        else: cred2["neither_credible"] += 1
    neg_report = {}
    for kind in NEGATIVE_KINDS:
        rows = [r for r in neg_records if r.get("kind") == kind]
        both = only46 = only45 = neither = matched = 0
        for r in rows:
            o = w45_neg.get((kind, int(r["point_id"]), int(r["target_view"])))
            if o is None:
                continue
            matched += 1
            c46, c45 = bool(r.get("credible")), bool(o.get("credible"))
            if c46 and c45: both += 1
            elif c46: only46 += 1
            elif c45: only45 += 1
            else: neither += 1
        neg_report[kind] = {"matched": matched, "both_credible": both,
                            "w46_only_credible": only46, "w45_only_credible": only45,
                            "neither_credible": neither,
                            "signed_net_credible_w46_minus_w45": only46 - only45}
    w45_loc_n = None
    w45_loc_den = None
    if w45_summary is not None:
        try:
            w45_loc_n = int(w45_summary["positives"]["localized_within_tol"]["n"])
            w45_loc_den = int(w45_summary["positives"]["localized_within_tol"]["denominator"])
        except (KeyError, TypeError, ValueError):
            pass
    parity_ok = bool(loc2["matched"] == len(pos_denom_records)
                     and w45_loc_den == len(pos_denom_records)
                     and (loc2["both_localized"] + loc2["w45_only_localized"]) == w45_loc_n)
    return {
        "w45_parity_ok": parity_ok,
        "w45_localized_expected": w45_loc_n,
        "w45_denominator_expected": w45_loc_den,
        "localized_2x2": {**loc2,
                          "signed_net_localized_w46_minus_w45":
                              loc2["w46_only_localized"] - loc2["w45_only_localized"]},
        "credible_and_localized_2x2": {**cl2,
                                       "signed_net_credible_and_localized_w46_minus_w45":
                                           cl2["w46_only_credible_and_localized"]
                                           - cl2["w45_only_credible_and_localized"]},
        "credible_2x2": cred2,
        "negatives_per_kind": neg_report,
    }


def run_controls(out_dir: Path) -> dict:
    t_start = time.perf_counter()
    timings = {}
    out_dir = Path(out_dir)
    model = w44.load_retained_model()
    lum_by_vid, image_hashes = w44.load_luminance_images(model)
    timings["load_s"] = time.perf_counter() - t_start
    target_entries = _target_entries(model, lum_by_vid)
    reliable_sorted = sorted(pid for pid, m in model["meta"].items() if m["reliable"])
    reliable_positions = np.array(
        [model["points"][pid]["position"] for pid in reliable_sorted], dtype=float)
    index_of = {pid: i for i, pid in enumerate(reliable_sorted)}

    # --- Positives: identical construction to W45 (target withheld). ---
    positive_records = []
    pos_denom_records = []
    contexts = []  # (vid, pid, P_loo, src, heldout, normal, plane_diag)
    for vid in TARGET_VIEWS:
        obs_ids = sorted({pid for pid in model["images"][vid]["observation_ids"]
                          if pid != 0 and model["meta"].get(pid, {}).get("reliable")})
        for pid in obs_ids:
            heldout = model["obs_lookup"][vid][pid]
            base = {"point_id": int(pid), "target_view": int(vid),
                    "kind": "positive_loo", "credible": False,
                    "heldout_uv": [_f(heldout[0]), _f(heldout[1])],
                    "loc_dist_px": None, "localized": False}
            src = w44.obs_entries_for_point(model, lum_by_vid, pid, exclude_view=vid)
            if len(src) < MIN_VIEWS:
                base["failure_category"] = "insufficient_templates"
                positive_records.append(base); continue
            init = w44.triangulate_dlt(src)
            if init is None:
                base["failure_category"] = "loo_triangulation_failed"
                positive_records.append(base); continue
            P_loo, ok_ref, _med = w44.refine_point(init, src)
            if not ok_ref:
                base["failure_category"] = "loo_triangulation_failed"
                positive_records.append(base); continue
            normal, plane_diag = _plane_for(P_loo, pid, reliable_positions,
                                            reliable_sorted, src)
            rec = evaluate_pair_warped(P_loo, target_entries[vid], src, normal,
                                       plane_diag=plane_diag, point_id=pid)
            rec["kind"] = "positive_loo"
            rec["heldout_uv"] = base["heldout_uv"]
            if rec.get("pred_u") is not None:
                rec["pred_minus_heldout"] = [_f(rec["pred_u"] - heldout[0]),
                                             _f(rec["pred_v"] - heldout[1])]
            if rec.get("best_centre_subpixel") is not None:
                d = float(math.hypot(rec["best_centre_subpixel"][0] - heldout[0],
                                     rec["best_centre_subpixel"][1] - heldout[1]))
                rec["loc_dist_px"] = _f(d)
                rec["localized"] = bool(d <= LOC_TOL_PX)
            else:
                rec["loc_dist_px"] = None
                rec["localized"] = False
            positive_records.append(rec)
            pos_denom_records.append(rec)
            contexts.append((int(vid), int(pid), P_loo, src, heldout, normal, plane_diag))
    timings["positives_s"] = time.perf_counter() - t_start

    # --- Negatives: identical constructions to W45, plus shuffled LOO. ---
    subset, _per_pixel, subset_parity = w44.label_w43_subset(model)
    neg_records = []
    t_neg = time.perf_counter()
    for (pid, vid) in sorted(subset):
        P = np.array(model["points"][pid]["position"], dtype=float)
        wi = reliable_sorted[(index_of[pid] + WRONG_POINT_OFFSET) % len(reliable_sorted)]
        wrong_src = [e for e in w44.obs_entries_for_point(model, lum_by_vid, wi)
                     if e["view"] != vid]
        n_wrong, d_wrong = _plane_for(P, pid, reliable_positions, reliable_sorted, wrong_src)
        r_wrong = evaluate_pair_warped(P, target_entries[vid], wrong_src, n_wrong,
                                       plane_diag=d_wrong, point_id=pid)
        r_wrong["kind"] = "negative_wrong_template"
        r_wrong["wrong_point_id"] = int(wi)
        neg_records.append(r_wrong)
        src = w44.obs_entries_for_point(model, lum_by_vid, pid)
        n_corr, d_corr = _plane_for(P, pid, reliable_positions, reliable_sorted, src)
        u0, v0, _z, _valid, _im = w44.project_many(
            target_entries[vid]["cam"]["params9"], target_entries[vid]["cam"]["R"],
            target_entries[vid]["cam"]["t"], P.reshape(1, 3),
            target_entries[vid]["cam"]["width"], target_entries[vid]["cam"]["height"])
        override = (int(round(float(u0[0]))) + SHIFT_DX,
                    int(round(float(v0[0]))) + SHIFT_DY)
        r_shift = evaluate_pair_warped(P, target_entries[vid], src, n_corr,
                                       plane_diag=d_corr, centre_override=override,
                                       point_id=pid)
        r_shift["kind"] = "negative_shifted_centre"
        neg_records.append(r_shift)
    dense_maps = {}
    for vid in TARGET_VIEWS:
        dense_maps[vid] = w44.load_refined_depths(vid)
    eligible = w44.enumerate_eligible(model)
    n_occ = 0
    for (pid, vid) in eligible:
        if n_occ >= OCCLUDED_DENSE_N:
            break
        cam = target_entries[vid]["cam"]
        u, v, z, valid, in_image = w43.project_point(
            cam["params9"], cam["R"], cam["t"], model["points"][pid]["position"],
            cam["width"], cam["height"])
        if not (valid and in_image):
            continue
        dm, vm = dense_maps[vid]
        if w44.visibility_class(u, v, z, dm, vm, model["tol_z"]) != "front_occluder":
            continue
        src = w44.obs_entries_for_point(model, lum_by_vid, pid)
        P = np.array(model["points"][pid]["position"], dtype=float)
        normal, plane_diag = _plane_for(P, pid, reliable_positions, reliable_sorted, src)
        rec = evaluate_pair_warped(P, target_entries[vid], src, normal,
                                   plane_diag=plane_diag, point_id=pid)
        rec["kind"] = "negative_occluded_dense"
        rec["visibility_dense"] = "front_occluder"
        neg_records.append(rec)
        n_occ += 1
    for idx, (vid, pid, P_loo, src, heldout, normal, plane_diag) in enumerate(contexts):
        if idx < OCCLUDED_INMEMORY_N:
            lum_copy = lum_by_vid[vid].copy()
            hx, hy = int(round(float(heldout[0]))), int(round(float(heldout[1])))
            h, w = lum_copy.shape
            bx = hx + 120 if hx + 120 + 5 < w else hx - 120
            by = hy + 120 if hy + 120 + 5 < h else hy - 120
            y0d, y1d = max(0, hy - 5), min(h, hy + 6)
            x0d, x1d = max(0, hx - 5), min(w, hx + 6)
            sy0 = by - 5 + (y0d - (hy - 5)); sx0 = bx - 5 + (x0d - (hx - 5))
            lum_copy[y0d:y1d, x0d:x1d] = lum_by_vid[vid][
                sy0:sy0 + (y1d - y0d), sx0:sx0 + (x1d - x0d)].copy()
            t_entry = dict(target_entries[vid]); t_entry["lum"] = lum_copy
            rec = evaluate_pair_warped(P_loo, t_entry, src, normal,
                                       plane_diag=plane_diag, point_id=pid)
            rec["kind"] = "negative_occluded_inmemory"
            neg_records.append(rec)
        if idx < REPEATED_N:
            lum_copy = lum_by_vid[vid].copy()
            hx, hy = int(round(float(heldout[0]))), int(round(float(heldout[1])))
            h, w = lum_copy.shape
            dxp = hx + 6 if hx + 6 + 2 < w else hx - 6
            sy0, sy1 = max(0, hy - 2), min(h, hy + 3)
            sx0, sx1 = max(0, hx - 2), min(w, hx + 3)
            dcx = dxp - 2 + (sx0 - (hx - 2))
            lum_copy[sy0:sy1, dcx:dcx + (sx1 - sx0)] = \
                lum_by_vid[vid][sy0:sy1, sx0:sx1].copy()
            t_entry = dict(target_entries[vid]); t_entry["lum"] = lum_copy
            rec = evaluate_pair_warped(P_loo, t_entry, src, normal,
                                       plane_diag=plane_diag, point_id=pid)
            rec["kind"] = "negative_repeated_pattern"
            neg_records.append(rec)
    # Shuffled-template LOO negatives: every SHUFFLED_STRIDE-th context,
    # templates from reliable point +1000 (target excluded), P_loo / plane /
    # search centre unchanged (wrong templates at the correct centre).
    shuffled_context_order = list(range(0, len(contexts), SHUFFLED_STRIDE))
    for cidx in shuffled_context_order:
        vid, pid, P_loo, _src, heldout, normal, plane_diag = contexts[cidx]
        wi = reliable_sorted[(index_of[pid] + WRONG_POINT_OFFSET) % len(reliable_sorted)]
        wrong_src = [e for e in w44.obs_entries_for_point(model, lum_by_vid, wi)
                     if e["view"] != vid]
        rec = evaluate_pair_warped(P_loo, target_entries[vid], wrong_src, normal,
                                   plane_diag=plane_diag, point_id=pid)
        rec["kind"] = "negative_shuffled_template_loo"
        rec["wrong_point_id"] = int(wi)
        rec["shuffled_context_index"] = int(cidx)
        rec["heldout_uv"] = [_f(heldout[0]), _f(heldout[1])]
        if rec.get("best_centre_subpixel") is not None:
            d = float(math.hypot(rec["best_centre_subpixel"][0] - heldout[0],
                                 rec["best_centre_subpixel"][1] - heldout[1]))
            rec["loc_dist_px"] = _f(d)
            rec["localized_vs_original_heldout"] = bool(d <= LOC_TOL_PX)
        else:
            rec["loc_dist_px"] = None
            rec["localized_vs_original_heldout"] = False
        neg_records.append(rec)
    timings["negatives_s"] = time.perf_counter() - t_neg
    repeat_rows = []
    for (pid, vid) in sorted(subset)[:REPEAT_N]:
        P = np.array(model["points"][pid]["position"], dtype=float)
        src = w44.obs_entries_for_point(model, lum_by_vid, pid)
        normal, plane_diag = _plane_for(P, pid, reliable_positions, reliable_sorted, src)
        rec = evaluate_pair_warped(P, target_entries[vid], src, normal,
                                   plane_diag=plane_diag, point_id=pid)
        rec["kind"] = "repeat_subset"
        repeat_rows.append(rec)
    timings["repeats_s"] = time.perf_counter() - t_start

    denom = len(pos_denom_records)
    localized_n = int(sum(1 for r in pos_denom_records if r.get("localized")))
    cred_loc_n = int(sum(1 for r in pos_denom_records
                         if r.get("credible") and r.get("localized")))
    cred_total_n = int(sum(1 for r in pos_denom_records if r.get("credible")))
    pos_frac = (localized_n / denom) if denom else None
    cred_loc_frac = (cred_loc_n / denom) if denom else None
    neg_kinds = {kind: _cred_frac([r for r in neg_records if r["kind"] == kind])
                 for kind in NEGATIVE_KINDS}
    neg_ok = all(v["fraction"] is not None and v["fraction"] <= NEGATIVE_MAX_FRACTION
                 for v in neg_kinds.values())
    shuffled_frac = neg_kinds["negative_shuffled_template_loo"]["fraction"]
    discrimination = (cred_loc_frac - shuffled_frac
                      if (cred_loc_frac is not None and shuffled_frac is not None) else None)
    paired = _paired_report(pos_denom_records, neg_records)
    loc_dists = [r["loc_dist_px"] for r in pos_denom_records
                 if r.get("loc_dist_px") is not None]
    pred_offs = [math.hypot(r["pred_minus_heldout"][0], r["pred_minus_heldout"][1])
                 for r in pos_denom_records if r.get("pred_minus_heldout")]
    geom_only_loc_n = int(sum(1 for o in pred_offs if o <= LOC_TOL_PX))
    gates = {
        "localized_ge_0.70": bool(pos_frac is not None and pos_frac >= POSITIVE_MIN_FRACTION),
        "credible_and_localized_ge_0.50": bool(
            cred_loc_frac is not None and cred_loc_frac >= CRED_LOC_MIN_FRACTION),
        "negatives_le_0.10_each": bool(neg_ok),
        "discrimination_vs_shuffled_ge_0.30": bool(
            discrimination is not None and discrimination >= DISCRIMINATION_MIN),
        "w45_paired_parity_ok": bool(paired["w45_parity_ok"]),
    }
    controls_pass = bool(all(gates.values()))
    shuffled_rows = [r for r in neg_records if r["kind"] == "negative_shuffled_template_loo"]
    result = {
        "schema": SCHEMA, "stage": "controls",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "inputs": {"align_dir": str(ALIGN_DIR), "images_dir": str(IMAGES_DIR),
                   "dense_legacy": str(DENSE_LEGACY),
                   "w45_pairs_readonly": str(W45_ROOT / "controls_pairs.jsonl"),
                   "w45_controls_readonly": str(W45_ROOT / "controls.json")},
        "image_sha256": {str(k): v for k, v in sorted(image_hashes.items())},
        "frozen_constants": {
            "patch_radius": PATCH_RADIUS, "search_radius_px": SEARCH_R,
            "cost_median_max": COST_MEDIAN_MAX, "cost_per_view_max": COST_PER_VIEW_MAX,
            "min_views": MIN_VIEWS, "min_agree_views": MIN_AGREE_VIEWS,
            "uniqueness_margin": UNIQUENESS_MARGIN, "exclusion_px": EXCLUSION_PX,
            "recip_radius_px": RECIP_R, "recip_tol_px": RECIP_TOL_PX,
            "recip_cost_max": RECIP_COST_MAX, "recip_min_views": RECIP_MIN_VIEWS,
            "recip_min_fraction": RECIP_MIN_FRACTION,
            "geom_median_max_px": GEOM_MEDIAN_MAX_PX,
            "geom_target_max_px": GEOM_TARGET_MAX_PX,
            "loc_tol_px": LOC_TOL_PX,
            "plane_neighbours": PLANE_NEIGHBOURS,
            "positive_min_fraction": POSITIVE_MIN_FRACTION,
            "credible_loc_min_fraction": CRED_LOC_MIN_FRACTION,
            "negative_max_fraction": NEGATIVE_MAX_FRACTION,
            "discrimination_min": DISCRIMINATION_MIN,
            "shuffled_stride": SHUFFLED_STRIDE,
            "occluded_dense_n": OCCLUDED_DENSE_N,
            "occluded_inmemory_n": OCCLUDED_INMEMORY_N,
            "repeated_n": REPEATED_N},
        "subset_parity_for_control_selection": subset_parity,
        "positives": {
            "attempted": len(positive_records),
            "denominator_loo_success_ge2_templates": denom,
            "localized_within_tol": {"n": localized_n, "denominator": denom,
                                     "fraction": pos_frac},
            "geometry_only_predicted_within_tol": {
                "n": geom_only_loc_n, "denominator": len(pred_offs),
                "fraction": (geom_only_loc_n / len(pred_offs)) if pred_offs else None},
            "credible_and_localized": {
                "n": cred_loc_n, "denominator": denom, "fraction": cred_loc_frac,
                "fraction_of_localized": (cred_loc_n / localized_n) if localized_n else None},
            "credible_total": _frac_entry(cred_total_n, denom),
            "accepted_correct_fraction_of_credible": (
                cred_loc_n / cred_total_n if cred_total_n else None),
            "loc_dist_px_median": _f(np.median(loc_dists)) if loc_dists else None,
            "loc_dist_px_p90": _f(np.quantile(loc_dists, 0.90)) if loc_dists else None,
            "pred_minus_heldout_px_median": _f(np.median(pred_offs)) if pred_offs else None,
            "pred_minus_heldout_px_p90": _f(np.quantile(pred_offs, 0.90)) if pred_offs else None,
            "failure_categories": dict(sorted(collections.Counter(
                r.get("failure_category") for r in pos_denom_records).items(),
                key=lambda kv: str(kv[0]))),
            "strata_by_angle_median_deg": _strata_table(
                pos_denom_records, "angle_median_deg", ANGLE_BINS),
            "strata_by_scale_sv_min_median": _strata_table(
                pos_denom_records, "scale_sv_min_median", SCALE_MIN_BINS),
            "strata_by_warp_dev_max_px": _strata_table(
                pos_denom_records, "warp_dev_max_px", WARP_DEV_BINS),
        },
        "negatives": neg_kinds,
        "shuffled_template_detail": {
            "credible_and_localized_vs_original": int(sum(
                1 for r in shuffled_rows
                if r.get("credible") and r.get("localized_vs_original_heldout"))),
            "denominator": len(shuffled_rows)},
        "paired_w45_readonly": paired,
        "gates": gates,
        "discrimination_credible_loc_minus_shuffled_credible": _f(discrimination),
        "repeats_evaluated": len(repeat_rows),
        "controls_pass": controls_pass,
        "verdict": "CONTROLS_PASS" if controls_pass else "CONTROLS_FAIL_INCONCLUSIVE",
        "timings_s": {**timings, "total_s": time.perf_counter() - t_start},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "controls.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    with (out_dir / "controls_pairs.jsonl").open("w", encoding="utf-8") as fh:
        for rec in positive_records + neg_records + repeat_rows:
            fh.write(json.dumps(rec, sort_keys=True, allow_nan=False) + "\n")
    _write_controls_report(result, out_dir)
    return result


def _write_controls_report(result, out_dir: Path):
    p = result["positives"]
    lines = [
        "# W46 warped correspondence — stage-1 controls report (generated)",
        "",
        f"Verdict: **{result['verdict']}** (controls_pass={result['controls_pass']}).",
        "",
        f"- Positives attempted {p['attempted']}, denominator "
        f"{p['denominator_loo_success_ge2_templates']}.",
        f"- Localized within 2 px: {p['localized_within_tol']['n']}/"
        f"{p['localized_within_tol']['denominator']} = "
        f"{p['localized_within_tol']['fraction']}.",
        f"- Geometry-only predicted within 2 px: "
        f"{p['geometry_only_predicted_within_tol']['n']}/"
        f"{p['geometry_only_predicted_within_tol']['denominator']} = "
        f"{p['geometry_only_predicted_within_tol']['fraction']}.",
        f"- Credible-and-localized: {p['credible_and_localized']['n']}/"
        f"{p['credible_and_localized']['denominator']} = "
        f"{p['credible_and_localized']['fraction']} "
        f"(of localized {p['credible_and_localized']['fraction_of_localized']}; "
        f"accepted-correct of credible "
        f"{p['accepted_correct_fraction_of_credible']}).",
        f"- Discrimination vs shuffled templates: "
        f"{result['discrimination_credible_loc_minus_shuffled_credible']}.",
        "",
        "## Negatives (credible fractions)",
    ]
    for kind, v in sorted(result["negatives"].items()):
        lines.append(f"- {kind}: {v['n_credible']}/{v['denominator']} = {v['fraction']}")
    lines += ["", "## Paired vs W45 (read-only)",
              f"- localized 2x2: {result['paired_w45_readonly']['localized_2x2']}",
              f"- credible+localized 2x2: "
              f"{result['paired_w45_readonly']['credible_and_localized_2x2']}",
              f"- W45 parity ok: {result['paired_w45_readonly']['w45_parity_ok']}",
              "", "## Gates", ""]
    for k, v in sorted(result["gates"].items()):
        lines.append(f"- {k}: {v}")
    lines += ["", f"Timings (s): {result['timings_s']}", ""]
    (Path(out_dir) / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Blind stage (only after frozen controls pass; fail closed otherwise).
# ---------------------------------------------------------------------------

def _check_freeze(out_dir: Path):
    prereg_path = Path(out_dir) / "PREREGISTRATION.json"
    if not prereg_path.exists():
        raise W46Refusal("PREREGISTRATION.json missing; blind refused (fail closed)")
    prereg = json.loads(prereg_path.read_text(encoding="utf-8"))
    hashes = prereg["code_sha256"]
    here = Path(__file__).resolve()
    repo = here.parents[1]
    for rel, expected in hashes.items():
        pth = repo / rel
        if not pth.exists() or w44.sha256_file(pth) != expected:
            raise W46Refusal(f"frozen-code hash mismatch for {rel}; blind refused")


def run_blind(out_dir: Path) -> dict:
    t_start = time.perf_counter()
    timings = {}
    out_dir = Path(out_dir)
    controls_path = out_dir / "controls.json"
    if not controls_path.exists():
        raise W46Refusal("controls.json missing; blind refused (fail closed)")
    controls = json.loads(controls_path.read_text(encoding="utf-8"))
    if not controls.get("controls_pass"):
        result = {"schema": SCHEMA, "stage": "blind",
                  "verdict": "CONTROLS_FAIL_INCONCLUSIVE",
                  "decision": "inconclusive",
                  "note": ("Stage-1 controls did not pass the frozen gate; "
                           "blind pairs were not scored and no claim of "
                           "unmatchability is made."),
                  "timings_s": {"total_s": time.perf_counter() - t_start}}
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "audit.json").write_text(
            json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
        return result
    _check_freeze(out_dir)
    model = w44.load_retained_model()
    lum_by_vid, image_hashes = w44.load_luminance_images(model)
    timings["load_s"] = time.perf_counter() - t_start
    target_entries = _target_entries(model, lum_by_vid)
    reliable_sorted = sorted(pid for pid, m in model["meta"].items() if m["reliable"])
    reliable_positions = np.array(
        [model["points"][pid]["position"] for pid in reliable_sorted], dtype=float)
    eligible = w44.enumerate_eligible(model)
    timings["enumerate_s"] = time.perf_counter() - t_start
    t_loop = time.perf_counter()
    records = []
    for (pid, vid) in eligible:
        P = np.array(model["points"][pid]["position"], dtype=float)
        src = w44.obs_entries_for_point(model, lum_by_vid, pid)
        normal, plane_diag = _plane_for(P, pid, reliable_positions,
                                        reliable_sorted, src)
        rec = evaluate_pair_warped(P, target_entries[vid], src, normal,
                                   plane_diag=plane_diag, point_id=pid)
        rec["kind"] = "eligible"
        records.append(rec)
    timings["eligible_loop_s"] = time.perf_counter() - t_loop

    subset, per_pixel, subset_parity = w44.label_w43_subset(model)
    subset_parity_ok = bool(subset_parity["n_excluded"] == 209
                            and subset_parity["n_pixels_ge3_reliable_supporters"] == 178
                            and len(subset) == EXPECTED_SUBSET_PAIRS
                            and len(eligible) == EXPECTED_ELIGIBLE
                            and subset.issubset(set(eligible)))
    by_key = {(int(r["point_id"]), int(r["target_view"])): r for r in records}
    sub_rows = [by_key[k] for k in sorted(subset) if k in by_key]
    f_subset = _cred_frac(sub_rows)
    dense_maps = {vid: w44.load_refined_depths(vid) for vid in TARGET_VIEWS}
    for rec in records:
        vid = int(rec["target_view"])
        dm, vm = dense_maps[vid]
        if rec.get("pred_u") is not None:
            rec["visibility_dense"] = w44.visibility_class(
                rec["pred_u"], rec["pred_v"], rec["pred_z"], dm, vm, model["tol_z"])
        else:
            rec["visibility_dense"] = "no_dense_valid"
    visibility_frac = {}
    for cls in ("front_occluder", "at_surface", "behind_dense", "no_dense_valid"):
        visibility_frac[cls] = _cred_frac(
            [r for r in sub_rows if r.get("visibility_dense") == cls])

    def depths(rows, field):
        out = {}
        for vid in TARGET_VIEWS:
            vals = []
            for r in rows:
                if int(r["target_view"]) != vid or not r.get("credible"):
                    continue
                v = (r.get("geometric") or {}).get("target_z_refined") \
                    if field == "geom" else r.get("pred_z")
                if v is not None:
                    vals.append(float(v))
            out[vid] = vals
        return out

    excluded_pixels = [{"view": pp["view"], "truth_z": pp["truth_z"]} for pp in per_pixel]
    bounds = w44.bounds_movement(model, {
        "all_eligible_credible_geomz": depths(records, "geom"),
        "w43_subset_credible_geomz": depths(sub_rows, "geom"),
        "all_eligible_credible_predz_sens": depths(records, "pred"),
    }, excluded_pixels)
    cred_keys = {(int(r["point_id"]), int(r["target_view"]))
                 for r in sub_rows if r.get("credible")}
    pix_covered = sum(1 for pp in per_pixel
                      if any((pid, pp["view"]) in cred_keys
                             for pid in pp["supporter_ids"]))
    f_primary = f_subset["fraction"]
    if not subset_parity_ok:
        decision, verdict = "unresolved_parity_fail_closed", "PARITY_FAIL_CLOSED"
    elif f_primary is not None and f_primary >= BLIND_MIN_FRACTION:
        decision, verdict = "supports_follow_on", "BLIND_COMPLETE"
    else:
        decision, verdict = "inconclusive", "BLIND_COMPLETE"
    result = {
        "schema": SCHEMA, "stage": "blind",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "inputs": {"align_dir": str(ALIGN_DIR), "images_dir": str(IMAGES_DIR)},
        "image_sha256": {str(k): v for k, v in sorted(image_hashes.items())},
        "controls_pass": True,
        "n_eligible_pairs": len(eligible),
        "subset_parity": {**subset_parity, "ok": bool(subset_parity_ok),
                          "eligible_expected": EXPECTED_ELIGIBLE},
        "summary": {
            "decision": decision,
            "primary_fraction_w43_subset": f_subset,
            "w43_subset_unique_pairs": len(sub_rows),
            "eligible_all_credible": _cred_frac(records),
            "per_view_w43_subset": {str(vid): _cred_frac(
                [r for r in sub_rows if int(r["target_view"]) == vid])
                for vid in TARGET_VIEWS},
            "per_view_all_eligible": {str(vid): _cred_frac(
                [r for r in records if int(r["target_view"]) == vid])
                for vid in TARGET_VIEWS},
            "pixel_weighted_coverage_209": w44.frac_entry(pix_covered, len(per_pixel)),
            "visibility_stratified_w43_subset": visibility_frac,
            "failure_categories_w43_subset": dict(sorted(collections.Counter(
                r.get("failure_category") for r in sub_rows).items(), key=lambda kv: str(kv[0]))),
            "failure_categories_all_eligible": dict(sorted(collections.Counter(
                r.get("failure_category") for r in records).items(), key=lambda kv: str(kv[0]))),
            "bounds_movement": bounds,
            "decision_inputs": {"f_primary": f_primary,
                                "blind_min_fraction": BLIND_MIN_FRACTION},
        },
        "verdict": verdict, "decision": decision,
        "records_path": "pairs.jsonl",
        "timings_s": {**timings, "total_s": time.perf_counter() - t_start},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "audit.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    with (out_dir / "pairs.jsonl").open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, sort_keys=True, allow_nan=False) + "\n")
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("controls", "blind"), required=True)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    if args.mode == "controls":
        res = run_controls(args.out)
        print(json.dumps({"verdict": res.get("verdict"),
                          "controls_pass": res.get("controls_pass"),
                          "positives": res["positives"]["localized_within_tol"],
                          "credible_and_localized": res["positives"]["credible_and_localized"],
                          "negatives": {k: v["fraction"] for k, v in res["negatives"].items()},
                          "gates": res.get("gates"),
                          "wall_s": time.perf_counter() - t0,
                          "timings_s": res.get("timings_s")}, indent=2, sort_keys=True))
        return 0 if res.get("verdict") == "CONTROLS_PASS" else 3
    res = run_blind(args.out)
    print(json.dumps({"verdict": res.get("verdict"), "decision": res.get("decision"),
                      "summary": (res.get("summary") or {}).get("decision_inputs"),
                      "primary": (res.get("summary") or {}).get("primary_fraction_w43_subset"),
                      "wall_s": time.perf_counter() - t0,
                      "timings_s": res.get("timings_s")}, indent=2, sort_keys=True))
    return 0 if res.get("verdict") == "BLIND_COMPLETE" else 2


if __name__ == "__main__":
    sys.exit(main())
