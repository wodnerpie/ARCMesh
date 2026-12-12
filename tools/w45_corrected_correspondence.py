#!/usr/bin/env python3
"""W45 evaluation-only corrected correspondence diagnostic (frozen method).

W44's forward score was not anchored to the observed keypoints: for each
candidate target centre it reprojected that centre's 3D point (at the
predicted depth) into every source view and sampled the source patch
*around the reprojected neighbour*, while the target patch also slid to
the candidate centre.  Both patches therefore slid together to a
neighbouring 3D point, and the observed source locations (entry["uv"])
played no role in the forward cost at all.  W44's reciprocal search
(``_reciprocal_search(P, closest, target, ...)``) never received the
forward winner, so it could not establish a match cycle, and its
geometric gate scored reprojection errors over ``obs_gn[:-1]`` only --
the target candidate itself was excluded from the median it gated on.

This tool is the separate corrected diagnostic.  It changes no W44 code
and preserves the W44 verdict; it only reuses W44's parity-validated
geometry/luminance/loading seams (projection, distortion, sRGB-table
luminance, bilinear sampling, DLT/Gauss-Newton triangulation, retained
model loading, eligible enumeration, W43-subset labelling and the
unchanged q05+margin bounds arithmetic).

Corrected matcher (evaluation only, no truth parameter anywhere):

  * Fixed observed templates.  For every observing view the template is
    the 5x5 patch bilinearly sampled at the *observed subpixel* location
    ``uv`` (points2D, production -0.5 convention) plus integer offsets.
    Template values never move during the search.
  * Target-only search.  The only search variable is the target centre
    on an integer grid within SEARCH_R of the rounded predicted centre
    (projection of the predicted point).  Candidate patches are the
    axis-aligned 5x5 target patches at those centres.  Per-view cost is
    1-NCC(fixed template, candidate patch); the surface is the median
    over views with valid templates.  The integer winner is refined to
    subpixel by 3-point parabolic interpolation of the median surface.
  * Real cycle check.  The template for the reverse direction is sampled
    at the *actual selected* subpixel target centre.  Each observing
    view is then searched independently around its observed location
    (target-only-style search in that view); a view cycles only if its
    reverse winner (parabolically refined) lands within RECIP_TOL_PX of
    the observed subpixel location with reverse cost <= RECIP_COST_MAX.
    Reciprocal passes only with >= RECIP_MIN_VIEWS cycling views and at
    least half of the evaluated views cycling.
  * Re-triangulation including the target.  The predicted point is
    Gauss-Newton refined on observing uv's plus the selected subpixel
    target centre; the gate uses the median residual over *all*
    observations and the target residual specifically
    (median_all <= GEOM_MEDIAN_MAX_PX and target <= GEOM_TARGET_MAX_PX).

Gates for a credible match (all frozen, same numeric photometric
thresholds as W44 -- nothing was widened): >=2 valid fixed templates;
median cost <= 0.50 and >=2 views with cost <= 0.60 at the winner;
uniqueness margin >= 0.05 over the best centre >3 px away; winner not
on the search-window edge; reciprocal cycle as above; geometric gate
as above.

Retained-data protocol (two stages, frozen in PREREGISTRATION.json
before any retained photometric scoring):

  Stage 1 (controls, ``--mode controls``): known observed positives
  with the target view withheld from templates *and* from the point
  estimate (leave-target-out DLT+GN triangulation; the held-out
  observed subpixel coordinate is used only afterwards, by the driver,
  to score localization distance and predicted-vs-observed offsets).
  Negatives: wrong-point templates and shifted centres on the W43
  subset sample (control selection only), a dense-front-occluder
  eligible sample, in-memory occluded positives (target patch replaced
  in a copy), and in-memory repeated-pattern positives (target patch
  duplicated in a copy).  Gate: >=70% of LOO positives localized within
  LOC_TOL_PX of the held-out coordinate AND <=10% credible (false
  acceptance) for every negative kind.  If the gate fails the verdict
  is inconclusive on controls and stage 2 is refused -- no claim of
  unmatchability is made from poor controls.
  Stage 2 (blind, ``--mode blind``): only if stage 1 passes.  Enumerate
  all eligible reliable projected-not-observed pairs (W44/W43 frozen
  convention) and score every pair without truth; label the W43 subset
  only afterwards.  Decision on the subset fraction f: f >= 0.50 ->
  supports_follow_on; otherwise inconclusive (a low f under passing
  controls is reported descriptively, not as physical unmatchability).
  Bounds movement is in-memory only: credible re-triangulated target
  depths appended to the unchanged production collection, unchanged
  5/95-quantile + 10% margin (w44.bounds_movement).

No reconstruction rerun/rescoring, no production edits, no W5/real/
reserved inputs, no GPU/downloads/installs/deletes/commits.  Retained
W36 synthetic RGB + solved geometry are read only; W37/W43 outputs are
post-hoc labelling/comparison only; W44 outputs are post-hoc
comparison only.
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

SCHEMA = "arcmesh-w45-corrected-correspondence-v1"
TARGET_VIEWS = w44.TARGET_VIEWS
PATCH_RADIUS = 2
SEARCH_R = 8
RECIP_R = 8
FLAT_EPS = w44.FLAT_EPS
COST_MEDIAN_MAX = 0.50
COST_PER_VIEW_MAX = 0.60
MIN_VIEWS = 2
MIN_AGREE_VIEWS = 2
UNIQUENESS_MARGIN = 0.05
EXCLUSION_PX = 3.0
RECIP_TOL_PX = 3.0
RECIP_COST_MAX = 0.60
RECIP_MIN_VIEWS = 2
RECIP_MIN_FRACTION = 0.5
GEOM_MEDIAN_MAX_PX = 2.0
GEOM_TARGET_MAX_PX = 3.0
LOC_TOL_PX = 2.0
POSITIVE_MIN_FRACTION = 0.70
NEGATIVE_MAX_FRACTION = 0.10
BLIND_MIN_FRACTION = 0.50
WRONG_POINT_OFFSET = w44.WRONG_POINT_OFFSET
SHIFT_DX = 20
SHIFT_DY = 20
REPEAT_N = 50
OCCLUDED_DENSE_N = 200
OCCLUDED_INMEMORY_N = 50
REPEATED_N = 50
EXPECTED_ELIGIBLE = 14556
EXPECTED_SUBSET_PAIRS = 107

W36_ROOT = w44.W36_ROOT
W37_ROOT = w44.W37_ROOT
ALIGN_DIR = w44.ALIGN_DIR
IMAGES_DIR = w44.IMAGES_DIR
DENSE_LEGACY = w44.DENSE_LEGACY
DEFAULT_OUT = Path("D:/ARCMesh/W45-corrected-correspondence-20261212")
W44_ROOT = Path("D:/ARCMesh/W44-guided-completion-20261212")
W43_AUDIT = Path("D:/ARCMesh/W43-range-source-20261212/audit.json")


class W45Refusal(RuntimeError):
    pass


def _f(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def patch_offsets(patch_r: int):
    return np.array([(dx, dy) for dy in range(-patch_r, patch_r + 1)
                     for dx in range(-patch_r, patch_r + 1)], dtype=float)


def sample_fixed_template(lum, centre_uv, patch_r: int = PATCH_RADIUS):
    """5x5 template bilinearly sampled at a fixed subpixel centre."""
    offs = patch_offsets(patch_r)
    us = float(centre_uv[0]) + offs[:, 0]
    vs = float(centre_uv[1]) + offs[:, 1]
    vals, ok = w44.bilinear_sample_many(lum, us, vs)
    var = float(np.var(vals)) if vals.size else 0.0
    return vals, bool(np.all(ok)), var


def zncc_costs_vs_template(patches, template_values):
    """1-NCC of every row patch against one fixed template (NaN if flat)."""
    patches = np.asarray(patches, dtype=float)
    t = np.asarray(template_values, dtype=float).ravel()
    tc = t - t.mean()
    tss = float((tc * tc).sum())
    pc = patches - patches.mean(axis=1, keepdims=True)
    pss = (pc * pc).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ncc = (pc @ tc) / np.sqrt(pss * tss) if tss > 0 else np.full(len(patches), np.nan)
    costs = 1.0 - np.clip(ncc, -1.0, 1.0)
    tvar = pss / float(patches.shape[1]) if patches.size else np.zeros(0)
    costs = np.where((tvar >= FLAT_EPS) & (tss / float(t.size) >= FLAT_EPS)
                     & np.isfinite(costs), costs, np.nan)
    return costs


def window_patches(lum, centre_int, search_r: int, patch_r: int):
    """Candidate patches on the integer grid around centre_int (or None)."""
    cx0, cy0 = int(centre_int[0]), int(centre_int[1])
    h, w = lum.shape
    side = search_r + patch_r
    if cx0 - side < 0 or cx0 + side > w - 1 or cy0 - side < 0 or cy0 + side > h - 1:
        return None
    offsets, idx, union_side = w44.search_grid(search_r, patch_r)
    union = lum[cy0 - side:cy0 - side + union_side, cx0 - side:cx0 - side + union_side]
    if union.shape != (union_side, union_side):
        return None
    return offsets, union.ravel()[idx]


def parabolic_step(c_minus, c0, c_plus):
    """Subpixel vertex offset in [-1,1] of a 3-point cost parabola."""
    if not (math.isfinite(c_minus) and math.isfinite(c0) and math.isfinite(c_plus)):
        return 0.0
    denom = float(c_minus - 2.0 * c0 + c_plus)
    if denom <= 0.0:
        return 0.0
    step = 0.5 * float(c_minus - c_plus) / denom
    return float(max(-1.0, min(1.0, step)))


def refine_winner_subpixel(offsets, surface, best_k):
    """Parabolic subpixel refinement of the integer winner on a surface."""
    index = {(int(o[0]), int(o[1])): i for i, o in enumerate(offsets)}
    dx, dy = int(offsets[best_k][0]), int(offsets[best_k][1])
    c0 = float(surface[best_k])
    sx = sy = 0.0
    kx = index.get((dx - 1, dy)); kx2 = index.get((dx + 1, dy))
    if kx is not None and kx2 is not None:
        sx = parabolic_step(float(surface[kx]), c0, float(surface[kx2]))
    ky = index.get((dx, dy - 1)); ky2 = index.get((dx, dy + 1))
    if ky is not None and ky2 is not None:
        sy = parabolic_step(float(surface[ky]), c0, float(surface[ky2]))
    return sx, sy


# ---------------------------------------------------------------------------
# Forward corrected surface: fixed observed templates, target-only search.
# Takes NO truth/held-out input of any kind.
# ---------------------------------------------------------------------------

def forward_surface(P_pred, target_entry, source_entries,
                    patch_radius: int = PATCH_RADIUS, search_r: int = SEARCH_R,
                    centre_override=None):
    """Median fixed-template cost surface over the target search grid.

    Returns a dict with status; on success: offsets, median_surface,
    per_view_costs (aligned with source_entries, NaN = invalid template
    or flat candidate), template info, predicted centre/depth.
    """
    t_cam = target_entry["cam"]
    t_lum = target_entry["lum"]
    P = np.asarray(P_pred, dtype=float)
    u0, v0, z0, valid, in_image = w44.project_many(
        t_cam["params9"], t_cam["R"], t_cam["t"], P.reshape(1, 3),
        t_cam["width"], t_cam["height"])
    out = {"status": "ok", "pred_u": _f(u0[0]), "pred_v": _f(v0[0]),
           "pred_z": _f(z0[0])}
    if not (bool(valid[0]) and bool(in_image[0])):
        out["status"] = "projection_invalid"
        return out
    if centre_override is None:
        cx0, cy0 = int(round(float(u0[0]))), int(round(float(v0[0])))
    else:
        cx0, cy0 = int(centre_override[0]), int(centre_override[1])
    out.update({"centre_x": cx0, "centre_y": cy0})
    win = window_patches(t_lum, (cx0, cy0), search_r, patch_radius)
    if win is None:
        out["status"] = "border_invalid"
        return out
    offsets, patches = win
    templates = []
    per_view = []
    for entry in source_entries:
        uv = entry.get("uv")
        info = {"view": int(entry["view"]), "valid": False}
        if uv is None:
            templates.append(info); per_view.append(np.full(len(offsets), np.nan))
            continue
        vals, ok, var = sample_fixed_template(entry["lum"], uv, patch_radius)
        info.update({"ok_sample": bool(ok), "var": _f(var)})
        if ok and var >= FLAT_EPS:
            info["valid"] = True
            costs = zncc_costs_vs_template(patches, vals)
        else:
            costs = np.full(len(offsets), np.nan)
        templates.append(info); per_view.append(costs)
    C = np.stack(per_view, axis=0) if per_view else np.zeros((0, len(offsets)))
    n_valid = np.sum(np.isfinite(C), axis=0) if C.size else np.zeros(len(offsets), dtype=int)
    n_templates = int(sum(1 for t in templates if t["valid"]))
    median_surface = (np.where(n_valid >= MIN_VIEWS, w44._nanmedian_axis0(C, n_valid), np.nan)
                      if C.size else np.full(len(offsets), np.nan))
    out.update({"status": "ok", "offsets": offsets, "median_surface": median_surface,
                "per_view_costs": C, "templates": templates,
                "n_valid_templates": n_templates, "centre_x": cx0, "centre_y": cy0})
    return out


# ---------------------------------------------------------------------------
# Reverse cycle search from the actual selected target patch.
# ---------------------------------------------------------------------------

def reverse_cycle_search(selected_centre_sub, target_entry, source_entries,
                         patch_radius: int = PATCH_RADIUS, recip_r: int = RECIP_R):
    """Search each observing view for the actual selected target template.

    The template values are sampled once, fixed, at the selected subpixel
    target centre.  Each observing view is searched independently around
    its observed location; per-view winners are parabolically refined and
    compared with the observed subpixel uv.
    """
    tvals, tok, tvar = sample_fixed_template(target_entry["lum"],
                                             selected_centre_sub, patch_radius)
    out = {"ok": False, "template_ok": bool(tok and tvar >= FLAT_EPS),
           "template_var": _f(tvar), "views": {}, "n_evaluated": 0,
           "n_pass": 0, "pass_fraction": None}
    if not out["template_ok"]:
        return out
    for entry in source_entries:
        uv = entry.get("uv")
        rec = {"evaluated": False, "ok": False}
        out["views"][str(int(entry["view"]))] = rec
        if uv is None:
            continue
        c_int = (int(round(float(uv[0]))), int(round(float(uv[1]))))
        win = window_patches(entry["lum"], c_int, recip_r, patch_radius)
        if win is None:
            rec["reason"] = "border_invalid"
            continue
        offsets, patches = win
        costs = zncc_costs_vs_template(patches, tvals)
        finite = np.isfinite(costs)
        if not bool(finite.any()):
            rec["reason"] = "flat_no_support"
            continue
        k = int(np.nanargmin(costs))
        sx, sy = refine_winner_subpixel(offsets, costs, k)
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
# Re-triangulation including the target candidate (target residual gated).
# ---------------------------------------------------------------------------

def geometric_check(P_pred, source_entries, target_entry, winner_sub):
    obs = [{"cam": e["cam"], "uv": (float(e["uv"][0]), float(e["uv"][1]))}
           for e in source_entries if e.get("uv") is not None]
    obs_all = obs + [{"cam": target_entry["cam"],
                      "uv": (float(winner_sub[0]), float(winner_sub[1]))}]
    out = {"ok": False, "init": None, "median_all_px": None,
           "target_resid_px": None, "max_all_px": None,
           "target_z_refined": None, "refined_point": None}
    if len(obs_all) < 3:
        return out
    P_ref, ok_ref, _med = w44.refine_point(np.asarray(P_pred, dtype=float), obs_all)
    init_used = "pred"
    if not ok_ref:
        init = w44.triangulate_dlt(obs_all)
        if init is None:
            return out
        P_ref, ok_ref, _med = w44.refine_point(init, obs_all)
        init_used = "dlt"
    if not ok_ref:
        out["init"] = init_used
        return out
    errs = w44.reprojection_errors(P_ref, obs_all)
    if any(e is None for e in errs):
        out["init"] = init_used
        return out
    _u, _v, zt, validt, _im = w44.project_many(
        target_entry["cam"]["params9"], target_entry["cam"]["R"],
        target_entry["cam"]["t"], np.asarray(P_ref, dtype=float).reshape(1, 3),
        target_entry["cam"]["width"], target_entry["cam"]["height"])
    out.update({"ok": bool(float(np.median(errs)) <= GEOM_MEDIAN_MAX_PX
                           and float(errs[-1]) <= GEOM_TARGET_MAX_PX),
                "init": init_used,
                "median_all_px": _f(np.median(errs)),
                "target_resid_px": _f(errs[-1]),
                "max_all_px": _f(max(errs)),
                "source_resid_px": [_f(e) for e in errs[:-1]],
                "target_z_refined": _f(zt[0]) if bool(validt[0]) else None,
                "refined_point": [_f(c) for c in np.asarray(P_ref, dtype=float)]})
    return out


def evaluate_pair_corrected(P_pred, target_entry, source_entries,
                            patch_radius: int = PATCH_RADIUS,
                            search_r: int = SEARCH_R,
                            centre_override=None, point_id=None):
    """Score one (predicted point, target view) pair with fixed templates.

    source_entries: {view, cam, lum, uv} with uv the observed subpixel
    location in that view.  No truth/held-out input is accepted.
    Reverse/geometric stages run only after the forward gates pass.
    """
    rec = {"point_id": None if point_id is None else int(point_id),
           "target_view": int(target_entry["view"]),
           "n_source_views": int(len(source_entries)),
           "credible": False, "failure_category": "border_invalid",
           "gates": {"border_ok": False, "templates_ok": False,
                     "cost_ok": False, "agree_ok": False,
                     "uniqueness_ok": False, "interior_ok": False,
                     "reciprocal_ok": False, "geometric_ok": False}}
    surf = forward_surface(P_pred, target_entry, source_entries,
                           patch_radius=patch_radius, search_r=search_r,
                           centre_override=centre_override)
    rec["pred_u"], rec["pred_v"], rec["pred_z"] = surf["pred_u"], surf["pred_v"], surf["pred_z"]
    if surf["status"] == "projection_invalid":
        return rec
    if surf["status"] == "border_invalid":
        rec["centre_x"], rec["centre_y"] = surf.get("centre_x"), surf.get("centre_y")
        return rec
    rec["gates"]["border_ok"] = True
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
    sx, sy = refine_winner_subpixel(offsets, surface, best_k)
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
    recip = reverse_cycle_search(winner_sub, target_entry, source_entries,
                                 patch_radius=patch_radius)
    rec["reciprocal"] = recip
    if not recip["ok"]:
        rec["failure_category"] = "reciprocal_asymmetric"
        return rec
    rec["gates"]["reciprocal_ok"] = True
    geom = geometric_check(P_pred, source_entries, target_entry, winner_sub)
    rec["geometric"] = geom
    if not geom["ok"]:
        rec["failure_category"] = "geometric_inconsistent"
        return rec
    rec["gates"]["geometric_ok"] = True
    rec["credible"] = True
    rec["failure_category"] = "credible_match"
    return rec


# ---------------------------------------------------------------------------
# Retained controls (stage 1) and blind scoring (stage 2).
# ---------------------------------------------------------------------------

def _target_entries(model, lum_by_vid):
    return {vid: {"view": int(vid), "cam": w44.camdict_for_view(model, vid),
                  "lum": lum_by_vid[vid], "uv": None}
            for vid in TARGET_VIEWS}


def run_controls(out_dir: Path) -> dict:
    t_start = time.perf_counter()
    timings = {}
    out_dir = Path(out_dir)
    model = w44.load_retained_model()
    lum_by_vid, image_hashes = w44.load_luminance_images(model)
    timings["load_s"] = time.perf_counter() - t_start
    target_entries = _target_entries(model, lum_by_vid)

    # --- Positives: target withheld from templates and point estimate. ---
    positive_records = []
    contexts = []  # (vid, pid, P_loo, src_entries, heldout_uv)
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
            rec = evaluate_pair_corrected(P_loo, target_entries[vid], src,
                                          point_id=pid)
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
            contexts.append((int(vid), int(pid), P_loo, src, heldout))
    timings["positives_s"] = time.perf_counter() - t_start

    # --- Negative sample selection (post-hoc labels; controls only). ---
    subset, _per_pixel, subset_parity = w44.label_w43_subset(model)
    reliable_sorted = sorted(pid for pid, m in model["meta"].items() if m["reliable"])
    index_of = {pid: i for i, pid in enumerate(reliable_sorted)}
    neg_records = []
    t_neg = time.perf_counter()
    for (pid, vid) in sorted(subset):
        P = np.array(model["points"][pid]["position"], dtype=float)
        wi = reliable_sorted[(index_of[pid] + WRONG_POINT_OFFSET) % len(reliable_sorted)]
        wrong_src = [e for e in w44.obs_entries_for_point(model, lum_by_vid, wi)
                     if e["view"] != vid]
        r_wrong = evaluate_pair_corrected(P, target_entries[vid], wrong_src,
                                          point_id=pid)
        r_wrong["kind"] = "negative_wrong_template"
        r_wrong["wrong_point_id"] = int(wi)
        neg_records.append(r_wrong)
        src = w44.obs_entries_for_point(model, lum_by_vid, pid)
        u0, v0, _z, _valid, _im = w44.project_many(
            target_entries[vid]["cam"]["params9"], target_entries[vid]["cam"]["R"],
            target_entries[vid]["cam"]["t"], P.reshape(1, 3),
            target_entries[vid]["cam"]["width"], target_entries[vid]["cam"]["height"])
        override = (int(round(float(u0[0]))) + SHIFT_DX,
                    int(round(float(v0[0]))) + SHIFT_DY)
        r_shift = evaluate_pair_corrected(P, target_entries[vid], src,
                                          centre_override=override, point_id=pid)
        r_shift["kind"] = "negative_shifted_centre"
        neg_records.append(r_shift)
    # Occluded (dense front-occluder) eligible sample, deterministic order.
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
        rec = evaluate_pair_corrected(
            np.array(model["points"][pid]["position"], dtype=float),
            target_entries[vid], src, point_id=pid)
        rec["kind"] = "negative_occluded_dense"
        rec["visibility_dense"] = "front_occluder"
        neg_records.append(rec)
        n_occ += 1
    # In-memory occluded / repeated-pattern positives (copies only).
    for idx, (vid, pid, P_loo, src, heldout) in enumerate(contexts):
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
            rec = evaluate_pair_corrected(P_loo, t_entry, src, point_id=pid)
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
            rec = evaluate_pair_corrected(P_loo, t_entry, src, point_id=pid)
            rec["kind"] = "negative_repeated_pattern"
            neg_records.append(rec)
    timings["negatives_s"] = time.perf_counter() - t_neg
    # Exact repeats on the subset sample (determinism).
    repeat_rows = []
    for (pid, vid) in sorted(subset)[:REPEAT_N]:
        src = w44.obs_entries_for_point(model, lum_by_vid, pid)
        rec = evaluate_pair_corrected(
            np.array(model["points"][pid]["position"], dtype=float),
            target_entries[vid], src, point_id=pid)
        rec["kind"] = "repeat_subset"
        repeat_rows.append(rec)
    timings["repeats_s"] = time.perf_counter() - t_start

    def frac(rows):
        n = len(rows); k = int(sum(1 for r in rows if r.get("credible")))
        return {"n_credible": k, "denominator": n,
                "fraction": (k / n if n else None)}

    pos_denom = contexts  # LOO success + >=2 templates (see docstring)
    localized_n = int(sum(1 for r in positive_records
                          if r.get("loc_dist_px") is not None and r.get("localized")))
    cred_loc_n = int(sum(1 for r in positive_records
                         if r.get("credible") and r.get("localized")))
    pos_frac = (localized_n / len(pos_denom)) if pos_denom else None
    neg_kinds = {}
    for kind in ("negative_wrong_template", "negative_shifted_centre",
                 "negative_occluded_dense", "negative_occluded_inmemory",
                 "negative_repeated_pattern"):
        neg_kinds[kind] = frac([r for r in neg_records if r["kind"] == kind])
    neg_ok = all(v["fraction"] is not None and v["fraction"] <= NEGATIVE_MAX_FRACTION
                 for v in neg_kinds.values())
    controls_pass = bool(pos_frac is not None and pos_frac >= POSITIVE_MIN_FRACTION
                         and neg_ok)
    loc_dists = [r["loc_dist_px"] for r in positive_records
                 if r.get("loc_dist_px") is not None]
    pred_offs = [math.hypot(r["pred_minus_heldout"][0], r["pred_minus_heldout"][1])
                 for r in positive_records if r.get("pred_minus_heldout")]
    result = {
        "schema": SCHEMA, "stage": "controls",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "inputs": {"align_dir": str(ALIGN_DIR), "images_dir": str(IMAGES_DIR),
                   "dense_legacy": str(DENSE_LEGACY)},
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
            "positive_min_fraction": POSITIVE_MIN_FRACTION,
            "negative_max_fraction": NEGATIVE_MAX_FRACTION,
            "occluded_dense_n": OCCLUDED_DENSE_N,
            "occluded_inmemory_n": OCCLUDED_INMEMORY_N,
            "repeated_n": REPEATED_N},
        "subset_parity_for_control_selection": subset_parity,
        "positives": {
            "attempted": len(positive_records),
            "denominator_loo_success_ge2_templates": len(pos_denom),
            "localized_within_tol": {"n": localized_n,
                                     "denominator": len(pos_denom),
                                     "fraction": pos_frac},
            "credible_and_localized": frac(
                [r for r in positive_records if r.get("localized")]),
            "credible_total": frac(positive_records),
            "loc_dist_px_median": _f(np.median(loc_dists)) if loc_dists else None,
            "loc_dist_px_p90": _f(np.quantile(loc_dists, 0.90)) if loc_dists else None,
            "pred_minus_heldout_px_median": _f(np.median(pred_offs)) if pred_offs else None,
            "pred_minus_heldout_px_p90": _f(np.quantile(pred_offs, 0.90)) if pred_offs else None,
            "failure_categories": dict(sorted(collections.Counter(
                r.get("failure_category") for r in positive_records).items(),
                key=lambda kv: str(kv[0]))),
        },
        "negatives": neg_kinds,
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
    return result


def _check_freeze(out_dir: Path):
    prereg_path = Path(out_dir) / "PREREGISTRATION.json"
    if not prereg_path.exists():
        raise W45Refusal("PREREGISTRATION.json missing; blind refused (fail closed)")
    prereg = json.loads(prereg_path.read_text(encoding="utf-8"))
    hashes = prereg["code_sha256"]
    here = Path(__file__).resolve()
    repo = here.parents[1]
    for rel, expected in hashes.items():
        p = repo / rel
        if not p.exists() or w44.sha256_file(p) != expected:
            raise W45Refusal(f"frozen-code hash mismatch for {rel}; blind refused")


def run_blind(out_dir: Path) -> dict:
    t_start = time.perf_counter()
    timings = {}
    out_dir = Path(out_dir)
    controls_path = out_dir / "controls.json"
    if not controls_path.exists():
        raise W45Refusal("controls.json missing; blind refused (fail closed)")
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
    eligible = w44.enumerate_eligible(model)
    timings["enumerate_s"] = time.perf_counter() - t_start

    t_loop = time.perf_counter()
    records = []
    for (pid, vid) in eligible:
        src = w44.obs_entries_for_point(model, lum_by_vid, pid)
        rec = evaluate_pair_corrected(
            np.array(model["points"][pid]["position"], dtype=float),
            target_entries[vid], src, point_id=pid)
        rec["kind"] = "eligible"
        records.append(rec)
    timings["eligible_loop_s"] = time.perf_counter() - t_loop

    # Post-hoc labelling only after every blind pair above was scored.
    subset, per_pixel, subset_parity = w44.label_w43_subset(model)
    subset_parity_ok = bool(subset_parity["n_excluded"] == 209
                            and subset_parity["n_pixels_ge3_reliable_supporters"] == 178
                            and len(subset) == EXPECTED_SUBSET_PAIRS
                            and len(eligible) == EXPECTED_ELIGIBLE
                            and subset.issubset(set(eligible)))
    by_key = {(int(r["point_id"]), int(r["target_view"])): r for r in records}
    sub_rows = [by_key[k] for k in sorted(subset) if k in by_key]

    def frac(rows):
        n = len(rows); k = int(sum(1 for r in rows if r.get("credible")))
        return {"n_credible": k, "denominator": n, "fraction": (k / n if n else None)}

    f_subset = frac(sub_rows)
    # Visibility proxy (post hoc, dense refined maps).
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
        visibility_frac[cls] = frac([r for r in sub_rows
                                     if r.get("visibility_dense") == cls])
    # Post-hoc comparison with the preserved W44 records (no W44 edit).
    w44_by_key = {}
    w44_path = W44_ROOT / "pairs.jsonl"
    if w44_path.exists():
        with w44_path.open(encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                if r.get("kind") == "eligible" and r.get("point_id") is not None:
                    w44_by_key[(int(r["point_id"]), int(r["target_view"]))] = r
    agree = {"both_credible": 0, "corrected_only": 0, "w44_only": 0, "neither": 0,
             "w44_records_found": 0}
    for k in sorted(subset):
        r45 = by_key.get(k); r44 = w44_by_key.get(k)
        if r45 is None or r44 is None:
            continue
        agree["w44_records_found"] += 1
        c45, c44 = bool(r45.get("credible")), bool(r44.get("credible"))
        if c45 and c44: agree["both_credible"] += 1
        elif c45: agree["corrected_only"] += 1
        elif c44: agree["w44_only"] += 1
        else: agree["neither"] += 1
    # Bounds movement (in memory; credible re-triangulated depths primary).
    def depths(rows, field):
        out = {}
        for vid in TARGET_VIEWS:
            vals = []
            for r in rows:
                if int(r["target_view"]) != vid or not r.get("credible"):
                    continue
                if field == "geom":
                    v = (r.get("geometric") or {}).get("target_z_refined")
                else:
                    v = r.get("pred_z")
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
    off_mags = []
    for r in sub_rows:
        if r.get("best_centre_subpixel") and r.get("pred_u") is not None:
            off_mags.append(math.hypot(r["best_centre_subpixel"][0] - r["pred_u"],
                                       r["best_centre_subpixel"][1] - r["pred_v"]))
    f_primary = f_subset["fraction"]
    if not subset_parity_ok:
        decision = "unresolved_parity_fail_closed"
        verdict = "PARITY_FAIL_CLOSED"
    elif f_primary is not None and f_primary >= BLIND_MIN_FRACTION:
        decision = "supports_follow_on"
        verdict = "BLIND_COMPLETE"
    else:
        decision = "inconclusive"
        verdict = "BLIND_COMPLETE"
    result = {
        "schema": SCHEMA, "stage": "blind",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "inputs": {"align_dir": str(ALIGN_DIR), "images_dir": str(IMAGES_DIR),
                   "w44_pairs_posthoc": str(w44_path)},
        "image_sha256": {str(k): v for k, v in sorted(image_hashes.items())},
        "controls_pass": True,
        "n_eligible_pairs": len(eligible),
        "subset_parity": {**subset_parity, "ok": bool(subset_parity_ok),
                          "eligible_expected": EXPECTED_ELIGIBLE},
        "summary": {
            "decision": decision,
            "primary_fraction_w43_subset": f_subset,
            "w43_subset_unique_pairs": len(sub_rows),
            "eligible_all_credible": frac(records),
            "per_view_w43_subset": {str(vid): frac(
                [r for r in sub_rows if int(r["target_view"]) == vid])
                for vid in TARGET_VIEWS},
            "per_view_all_eligible": {str(vid): frac(
                [r for r in records if int(r["target_view"]) == vid])
                for vid in TARGET_VIEWS},
            "pixel_weighted_coverage_209": w44.frac_entry(pix_covered, len(per_pixel)),
            "visibility_stratified_w43_subset": visibility_frac,
            "failure_categories_w43_subset": dict(sorted(collections.Counter(
                r.get("failure_category") for r in sub_rows).items(), key=lambda kv: str(kv[0]))),
            "failure_categories_all_eligible": dict(sorted(collections.Counter(
                r.get("failure_category") for r in records).items(), key=lambda kv: str(kv[0]))),
            "posthoc_w44_comparison_subset": agree,
            "winner_minus_predicted_px_w43_median": _f(np.median(off_mags)) if off_mags else None,
            "winner_minus_predicted_px_w43_p90": _f(np.quantile(off_mags, 0.90)) if off_mags else None,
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
                          "negatives": {k: v["fraction"] for k, v in res["negatives"].items()},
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
