#!/usr/bin/env python3
"""W50 evaluation-only diagnostic: paired cost-at-truth decomposition.

Follow-up to W49 Stage A failure (Docs/07_validation/w49_area_filter.md).
W49 logs carry winner/second costs but not cost at the true centre, so
W49 section 7 proposed decomposing each surface change into
delta-cost-at-true-centre vs delta-cost-at-best-competitor.  W50 does
exactly that, on FRESH disjoint synthetic paired controls, plus the
acquisition-model test W49 section 6 flagged: the W49 fixture renderer
point-samples the texture field, while W49's area-filter derivation
assumes pixel-area observations.

Frozen scorers only, unmodified: baseline = w46.evaluate_pair_warped /
w46.forward_surface_warped; candidate = w49.evaluate_pair_area /
w49.forward_surface_area.  No new matcher, no threshold/gate/search
change, no tuning.  Truth (exact subpixel true centre / twin centre)
enters ONLY the diagnostic extraction after both forward surfaces are
computed (cost at nearest true grid cell, best rival outside the frozen
3 px exclusion around truth, cross-scored rivals, winner bins) and the
evaluation-only reverse-at-true diagnostic for unique cases.  It never
enters any sampler, template, search centre or gate.  Native parity:
the diagnostic winner (argmin of the forward surface, same parabolic
refinement) is checked cell-for-cell against the winner recorded by the
native evaluate_pair_* call for the same pixels.

Acquisition pairing: identical continuous texture functions and camera
poses are rendered (a) point-sampled exactly as W47/W49
(w47._render_plane: texture at the pixel-centre ray/plane point) and
(b) pixel-integrated independently of the matcher: each matcher pixel
in a bounded region of interest is the average of the continuous
texture over SxS subpixel ray/plane points inside that pixel square
(S=4, midpoint subcells), block-averaged.  Renderer convergence is
checked pre-freeze in `analytic` mode (S=1,2,3,4,6,8 on full images;
S=1 integrated == point; ROI-integrated == full-integrated on ROI
pixels).  The ROI (halfwidth 24 px around each view's relevant centre)
is a rendering shortcut only: analytic mode measures the largest warp
displacement / footprint halfwidth over the frozen assignments and the
frozen bound SEARCH_R + max_disp + max_halfwidth is far inside 24 px,
so no matcher sample (forward search +-8, reverse search +-8, patch
+-2, displacements and W49 quadrature offsets) can fall outside the
integrated ROI; outside the ROI the integrated image carries the point
rendering, which the matcher provably never samples.  ROI values
themselves are exact S=4 pixel integrals of the continuous field.

Design (frozen in PREREGISTRATION.json before any diagnostic scoring):
20 fresh geometries (seed 50050, disjoint from W47 47047 / W48 48048 /
W49 49049), 10 low angle (level 0, 12 deg) + 10 high (level 2, 62 deg);
texture {unique, periodic} x freq {smooth, fine} x phase {int 0.05,
half 0.50} x renderer {point, integrated} = 320 planned paired cases.
Periodic textures are physically periodic along the plane period
vector (twin at ~6 px), the genuine-repeat negative.

Modes: analytic (pre-freeze renderer/diagnostic checks) | preregister |
diagnostic | report.  Outputs only under D:/ARCMesh/W50-*.
No W49 rerun, no retained/Stage-B/blind scoring, no production edits,
no W5/real/reserved inputs, no GPU/downloads/installs/deletes/commits.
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

import w44_guided_completion as w44  # noqa: E402
import w45_corrected_correspondence as w45  # noqa: E402
import w46_warped_correspondence as w46  # noqa: E402
import w47_repeat_validity as w47  # noqa: E402
import w48_attribution as w48  # noqa: E402
import w49_area_filter as w49  # noqa: E402

SCHEMA = "arcmesh-w50-truecost-decomposition-v1"
REPO = Path(__file__).resolve().parents[1]
DEFAULT_OUT = Path("D:/ARCMesh/W50-truecost-decomposition-20261212")

PATCH_RADIUS = w46.PATCH_RADIUS
SEARCH_R = w46.SEARCH_R
EXCLUSION_PX = w46.EXCLUSION_PX          # 3.0, frozen uniqueness exclusion
LOC_TOL_PX = w46.LOC_TOL_PX              # 2.0, frozen localisation tol
UNIQUENESS_MARGIN = w46.UNIQUENESS_MARGIN  # 0.05
COST_PER_VIEW_MAX = w46.COST_PER_VIEW_MAX

SEED = 50050
N_GEOMS = 20
ANGLE_LEVEL_LOW = 0                      # w47.ANGLE_OFFSETS_DEG[0] = 12 deg
ANGLE_LEVEL_HIGH = 2                     # w47.ANGLE_OFFSETS_DEG[2] = 62 deg
ANGLE_LABEL = {ANGLE_LEVEL_LOW: "low", ANGLE_LEVEL_HIGH: "high"}
TEXTURE_KINDS = ("unique", "periodic")
TEXTURE_FREQS = ("smooth", "fine")
PHASES = w48.PHASES_FRESH                # {"int": 0.05, "half": 0.50}
RENDERERS = ("point", "integrated")
INTEGRATED_S = 4
ROI_HALF_PX = 24
PEAK_NEAR_MAX_PX = 6.0                   # frozen: local <=3, near (3,6], distant >6 (to true int)
MATERIAL_MARGIN = 0.01                   # frozen: material selective-margin effect
SELECTIVE_PROP_MIN = 0.60                # frozen: share with delta_margin_crossB > 0
PRIMARY_POINT_MIN_SUPPORTED = 8
PRIMARY_POOLED_MIN_SUPPORTED = 12

CODE_FILES = ["tools/w50_truecost_decomposition.py",
              "tests/tools/test_w50_truecost_decomposition.py",
              "tools/w49_area_filter.py", "tools/w48_attribution.py",
              "tools/w47_repeat_validity.py", "tools/w46_warped_correspondence.py",
              "tools/w45_corrected_correspondence.py", "tools/w44_guided_completion.py",
              "tools/w43_range_source_audit.py"]


class W50Refusal(RuntimeError):
    pass


def _f(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _sha256(path):
    return w44.sha256_file(Path(path))


def _median(vals):
    v = [float(x) for x in vals if x is not None and math.isfinite(float(x))]
    return _f(float(np.median(v))) if v else None


def _frac(n, d):
    return {"n": int(n), "denominator": int(d), "fraction": _f(n / d) if d else None}


# ---------------------------------------------------------------------------
# Pixel-integrated rendering (independent of the matcher).
# ---------------------------------------------------------------------------

def _texture_at_pixels(cam, case_like, xs_pix, ys_pix, S):
    """Mean continuous-texture value per pixel over the SxS subcells.

    Pixel (x, y) covers [x-0.5, x+0.5] x [y-0.5, y+0.5]; subcell centres
    are x-0.5+(k+0.5)/S.  Each subcell centre is taken through the same
    undistort -> ray -> plane -> texture path as the point renderer.
    Returns array (len(ys_pix), len(xs_pix)).
    """
    geo = case_like["geo"]; P = geo["P"]; n = geo["normal"]
    fx, fy, cx, cy = (float(cam["params9"][i]) for i in range(4))
    sub_off = (np.arange(int(S), dtype=float) + 0.5) / float(S) - 0.5
    xs_flat = (np.asarray(xs_pix, dtype=float)[:, None] + sub_off[None, :]).ravel()
    ys_flat = (np.asarray(ys_pix, dtype=float)[:, None] + sub_off[None, :]).ravel()
    uu, vv = np.meshgrid(xs_flat, ys_flat)
    xn, yn, ok = w44.undistort_points(cam["params9"], (uu - cx) / fx, (vv - cy) / fy)
    rays = np.stack([xn, yn, np.ones_like(xn)], axis=-1).reshape(-1, 3)
    dirs = rays @ np.asarray(cam["R"], dtype=float)
    C = w46.camera_centre(cam)
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = float(n @ (P - C)) / (dirs @ n)
    valid = ok.ravel() & np.isfinite(lam) & (lam > 0)
    X = C[None, :] + np.where(valid, lam, 0.0)[:, None] * dirs
    rel = X - P[None, :]
    vals = np.asarray(case_like["texture_fn"](rel @ geo["d_world"],
                                               rel @ geo["e_perp"]), dtype=float)
    img = np.where(valid, vals, 0.0).reshape(len(ys_flat), len(xs_flat))
    ny, nx = len(ys_pix), len(xs_pix)
    return img.reshape(ny, int(S), nx, int(S)).mean(axis=(1, 3))


def render_plane_point(cam, case_like):
    return w47._render_plane(cam, case_like)


def render_plane_integrated_full(cam, case_like, S=INTEGRATED_S):
    """Pixel-integrated rendering of the full image (analytic checks)."""
    W, H = int(cam["width"]), int(cam["height"])
    return _texture_at_pixels(cam, case_like, np.arange(W, dtype=float),
                              np.arange(H, dtype=float), int(S))


def roi_box(centre_uv, shape, half=ROI_HALF_PX):
    H, W = int(shape[0]), int(shape[1])
    cxr, cyr = int(round(float(centre_uv[0]))), int(round(float(centre_uv[1])))
    return (max(0, cxr - int(half)), min(W, cxr + int(half) + 1),
            max(0, cyr - int(half)), min(H, cyr + int(half) + 1))


def render_plane_integrated(cam, case_like, centre_uv, S=INTEGRATED_S,
                            half=ROI_HALF_PX):
    """Pixel-integrated image: point fill + exact S-subcell ROI.

    Returns (image, roi_rms_diff_vs_point).  The ROI rms diff is the RMS
    between the point-rendered and integrated values over the ROI, a
    per-case measure of how much the acquisition model changes the
    pixels the matcher can actually sample.
    """
    point_img = render_plane_point(cam, case_like)
    x0, x1, y0, y1 = roi_box(centre_uv, point_img.shape, half)
    roi = _texture_at_pixels(cam, case_like,
                             np.arange(x0, x1, dtype=float),
                             np.arange(y0, y1, dtype=float), int(S))
    out = point_img.copy()
    diff = roi - point_img[y0:y1, x0:x1]
    out[y0:y1, x0:x1] = roi
    return out, _f(float(np.sqrt(np.mean(diff ** 2)))) if diff.size else None


# ---------------------------------------------------------------------------
# Surface diagnostics (post-scoring extraction; truth enters only here).
# ---------------------------------------------------------------------------

def _peak_bin(dist_px):
    if dist_px is None:
        return None
    d = float(dist_px)
    if d <= EXCLUSION_PX:
        return "local"
    if d <= PEAK_NEAR_MAX_PX:
        return "near"
    return "distant"


def _offset_index(offsets):
    return {(int(o[0]), int(o[1])): i for i, o in enumerate(np.asarray(offsets))}


def _cost_at_abs(surf, idx_map, centre_xy, abs_xy):
    """(cost_or_None, reason, offset_or_None) at an absolute int centre."""
    if surf.get("status") != "ok":
        return None, f"surface_{surf.get('status')}", None
    off = (int(abs_xy[0]) - int(centre_xy[0]), int(abs_xy[1]) - int(centre_xy[1]))
    k = idx_map.get(off)
    if k is None:
        return None, "outside_search", off
    v = float(np.asarray(surf["median_surface"])[k])
    if not math.isfinite(v):
        return None, "nonfinite_at_cell", off
    return _f(v), "ok", off


def surface_diagnostic(surf, true_uv, twin_uv):
    """True/rival/winner extraction from one frozen forward surface.

    cost_true: median surface at the nearest integer grid cell to the
    exact subpixel truth.  rival: argmin over finite cells whose centre
    is > EXCLUSION_PX from that true integer cell (the frozen exclusion
    geometry, re-centred on truth for diagnosis).  margin_true =
    rival_cost - cost_true.  winner: argmin + the same parabolic
    refinement the native matcher uses (parity-checked separately).
    """
    out = {
        "status": surf.get("status"),
        "centre_x": (int(surf["centre_x"]) if "centre_x" in surf else None),
        "centre_y": (int(surf["centre_y"]) if "centre_y" in surf else None),
        "pred_u": surf.get("pred_u"), "pred_v": surf.get("pred_v"),
        "true_uv": [_f(true_uv[0]), _f(true_uv[1])] if true_uv is not None else None,
        "twin_uv": [_f(twin_uv[0]), _f(twin_uv[1])] if twin_uv is not None else None,
        "n_valid_templates": (int(surf["n_valid_templates"])
                              if surf.get("n_valid_templates") is not None else None),
        "n_finite_cells": None, "cost_true": None, "cost_true_reason": "surface_invalid",
        "true_int": None, "true_offset": None,
        "cost_at_twin": None, "cost_at_twin_reason": "surface_invalid",
        "twin_int": None, "twin_minus_true_cost": None,
        "rival_cost": None, "rival_int": None, "rival_offset": None,
        "rival_dist_to_true_int_px": None, "rival_peak_bin": None, "rival_reason": None,
        "margin_true": None,
        "winner_int": None, "winner_offset": None, "winner_subpixel": None,
        "winner_cost": None, "winner_dist_to_true_sub_px": None,
        "winner_dist_to_twin_sub_px": None, "winner_peak_bin": None,
        "winner_second_cost_native": None, "winner_margin_native": None,
        "n_valid_views_at_true": None, "n_agree_views_at_true": None,
        "n_valid_views_at_rival": None, "n_agree_views_at_rival": None,
        "supported_true": False, "margin_defined": False,
    }
    if surf.get("status") != "ok":
        out["cost_true_reason"] = f"surface_{surf.get('status')}"
        out["rival_reason"] = f"surface_{surf.get('status')}"
        return out
    offsets = np.asarray(surf["offsets"], dtype=float)
    surface = np.asarray(surf["median_surface"], dtype=float)
    C = np.asarray(surf.get("per_view_costs"), dtype=float) \
        if surf.get("per_view_costs") is not None else None
    cx0, cy0 = int(surf["centre_x"]), int(surf["centre_y"])
    idx_map = _offset_index(offsets)
    finite = np.isfinite(surface)
    out["n_finite_cells"] = int(finite.sum())
    true_int = (int(round(float(true_uv[0]))), int(round(float(true_uv[1]))))
    twin_int = None if twin_uv is None else (
        int(round(float(twin_uv[0]))), int(round(float(twin_uv[1]))))
    out["true_int"] = list(true_int)
    out["twin_int"] = list(twin_int) if twin_int is not None else None
    c_true, r_true, off_true = _cost_at_abs(surf, idx_map, (cx0, cy0), true_int)
    out["cost_true"] = c_true; out["cost_true_reason"] = r_true
    out["true_offset"] = list(off_true) if off_true is not None else None
    out["supported_true"] = bool(c_true is not None)
    if twin_int is not None:
        c_twin, r_twin, _off = _cost_at_abs(surf, idx_map, (cx0, cy0), twin_int)
        out["cost_at_twin"] = c_twin; out["cost_at_twin_reason"] = r_twin
    if c_true is not None and out["cost_at_twin"] is not None:
        out["twin_minus_true_cost"] = _f(out["cost_at_twin"] - c_true)
    # Rival: finite cells > EXCLUSION_PX from the true integer cell.
    if off_true is not None:
        d_true = np.hypot(offsets[:, 0] - off_true[0], offsets[:, 1] - off_true[1])
    else:
        d_true = np.hypot(offsets[:, 0] - (true_int[0] - cx0),
                           offsets[:, 1] - (true_int[1] - cy0))
    far = finite & (d_true > EXCLUSION_PX)
    if bool(far.any()):
        rk = int(np.argmin(np.where(far, surface, np.inf)))
        roff = (int(offsets[rk][0]), int(offsets[rk][1]))
        out["rival_cost"] = _f(float(surface[rk]))
        out["rival_offset"] = list(roff)
        out["rival_int"] = [cx0 + roff[0], cy0 + roff[1]]
        rd = float(d_true[rk])
        out["rival_dist_to_true_int_px"] = _f(rd)
        out["rival_peak_bin"] = _peak_bin(rd)
        out["rival_reason"] = "ok"
    else:
        out["rival_reason"] = "no_finite_cell_outside_exclusion"
    if c_true is not None and out["rival_cost"] is not None:
        out["margin_true"] = _f(out["rival_cost"] - c_true)
        out["margin_defined"] = True
    # Winner + native uniqueness geometry (around winner, as evaluate_pair).
    if bool(finite.any()):
        wk = int(np.nanargmin(surface))
        woff = (int(offsets[wk][0]), int(offsets[wk][1]))
        sx, sy = w45.refine_winner_subpixel(offsets, surface, wk)
        wsub = [float(cx0 + woff[0] + sx), float(cy0 + woff[1] + sy)]
        out["winner_offset"] = list(woff)
        out["winner_int"] = [cx0 + woff[0], cy0 + woff[1]]
        out["winner_subpixel"] = [_f(wsub[0]), _f(wsub[1])]
        out["winner_cost"] = _f(float(surface[wk]))
        out["winner_dist_to_true_sub_px"] = _f(math.hypot(
            wsub[0] - float(true_uv[0]), wsub[1] - float(true_uv[1])))
        out["winner_dist_to_twin_sub_px"] = (
            _f(math.hypot(wsub[0] - float(twin_uv[0]), wsub[1] - float(twin_uv[1])))
            if twin_uv is not None else None)
        dw_int = float(math.hypot(woff[0] - (true_int[0] - cx0),
                                   woff[1] - (true_int[1] - cy0)))
        out["winner_peak_bin"] = _peak_bin(dw_int)
        dists_w = np.hypot(offsets[:, 0] - woff[0], offsets[:, 1] - woff[1])
        far_w = finite & (dists_w > EXCLUSION_PX)
        if bool(far_w.any()):
            sec = float(np.min(surface[far_w]))
            out["winner_second_cost_native"] = _f(sec)
            out["winner_margin_native"] = _f(sec - float(surface[wk]))

        def _view_counts(k):
            if C is None or C.ndim != 2 or k >= C.shape[1]:
                return None, None
            col = C[:, k]
            fin = col[np.isfinite(col)]
            return int(fin.size), int(np.sum(fin <= COST_PER_VIEW_MAX))

        if off_true is not None and off_true in idx_map:
            nv, na = _view_counts(idx_map[off_true])
            out["n_valid_views_at_true"], out["n_agree_views_at_true"] = nv, na
        if out["rival_offset"] is not None and tuple(out["rival_offset"]) in idx_map:
            nv, na = _view_counts(idx_map[tuple(out["rival_offset"])])
            out["n_valid_views_at_rival"], out["n_agree_views_at_rival"] = nv, na
    return out


def parity_check(diag, rec):
    """Diagnostic winner vs native evaluate_pair_* winner (same pixels)."""
    out = {"status": "not_applicable", "reason": None, "mismatches": []}
    if diag.get("winner_int") is None or rec.get("best_centre_int") is None:
        out["reason"] = "no_winner_in_diagnostic_or_native"
        return out
    mism = []
    if list(rec["best_centre_int"]) != list(diag["winner_int"]):
        mism.append("winner_int")
    if rec.get("best_centre_subpixel") is not None and diag.get("winner_subpixel") is not None:
        for i in range(2):
            if abs(float(rec["best_centre_subpixel"][i]) - float(diag["winner_subpixel"][i])) > 1e-9:
                mism.append("winner_subpixel")
                break
    if rec.get("best_cost_median") is not None and diag.get("winner_cost") is not None:
        if abs(float(rec["best_cost_median"]) - float(diag["winner_cost"])) > 1e-9:
            mism.append("best_cost")
    if (rec.get("second_cost") is None) != (diag.get("winner_second_cost_native") is None):
        mism.append("second_cost_presence")
    elif rec.get("second_cost") is not None and diag.get("winner_second_cost_native") is not None:
        if abs(float(rec["second_cost"]) - float(diag["winner_second_cost_native"])) > 1e-9:
            mism.append("second_cost")
    if mism:
        out["status"] = "mismatch"; out["mismatches"] = mism
        out["reason"] = "diagnostic_winner_differs_from_native"
    else:
        out["status"] = "match"
    return out


def downstream_record(rec, true_uv, twin_uv):
    winner = rec.get("best_centre_subpixel")
    dt = dw = None
    if winner is not None:
        dt = _f(math.hypot(winner[0] - true_uv[0], winner[1] - true_uv[1]))
        dw = _f(math.hypot(winner[0] - twin_uv[0], winner[1] - twin_uv[1])) \
            if twin_uv is not None else None
    loc = None if dt is None else bool(dt <= LOC_TOL_PX)
    cls = w48.classify_failure(rec, loc)
    recip = rec.get("reciprocal") or {}
    return {
        "category": cls["category"], "credible": bool(cls["credible"]),
        "credible_correct": bool(cls["category"] == "accepted_correct"),
        "accepted_wrong": bool(cls["category"] == "accepted_wrong"),
        "failure_category": cls["failure_category"],
        "winner_localized": loc, "at_twin": bool(
            dw is not None and dw <= LOC_TOL_PX and (dt is None or dt > LOC_TOL_PX)),
        "dist_to_true_px": dt, "dist_to_twin_px": dw,
        "winner_subpixel": ([_f(winner[0]), _f(winner[1])]
                            if winner is not None else None),
        "gates": {k: bool(v) for k, v in (rec.get("gates") or {}).items()},
        "reciprocal_evaluated": bool(cls["reciprocal_evaluated"]),
        "reciprocal_ok": (bool(recip["ok"]) if cls["reciprocal_evaluated"] else None),
        "recip_pass_fraction": recip.get("pass_fraction") if cls["reciprocal_evaluated"] else None,
        "recip_n_pass": recip.get("n_pass") if cls["reciprocal_evaluated"] else None,
        "recip_n_evaluated": recip.get("n_evaluated") if cls["reciprocal_evaluated"] else None,
        "geometric_evaluated": bool(cls["geometric_evaluated"]),
        "best_cost_median": rec.get("best_cost_median"),
        "second_cost": rec.get("second_cost"),
        "uniqueness_margin": rec.get("uniqueness_margin"),
        "n_valid_templates": rec.get("n_valid_templates"),
    }


def _reverse_summary(rev):
    if rev is None:
        return None
    return {"ok": bool(rev.get("ok")), "template_ok": bool(rev.get("template_ok")),
            "template_var": rev.get("template_var"),
            "n_evaluated": rev.get("n_evaluated"), "n_pass": rev.get("n_pass"),
            "pass_fraction": rev.get("pass_fraction")}


def derive_paired(surf_b, diag_b, surf_c, diag_c):
    """Cross-scored baseline/candidate decomposition for one paired case."""
    def cross(surf, diag_other):
        if surf.get("status") != "ok" or diag_other.get("rival_int") is None:
            return None, "rival_unavailable_or_surface_invalid"
        idx_map = _offset_index(np.asarray(surf["offsets"]))
        centre = (int(surf["centre_x"]), int(surf["centre_y"]))
        c, reason, _off = _cost_at_abs(surf, idx_map, centre, diag_other["rival_int"])
        return c, reason

    def sub(a, b):
        return _f(a - b) if (a is not None and b is not None) else None

    ct_b, ct_c = diag_b.get("cost_true"), diag_c.get("cost_true")
    c_at_rival_b, reason_c_at_rb = cross(surf_c, diag_b)
    b_at_rival_c, reason_b_at_rc = cross(surf_b, diag_c)
    delta_true = sub(ct_c, ct_b)
    delta_rival_cross_b = sub(c_at_rival_b, diag_b.get("rival_cost"))
    delta_rival_cross_c = sub(diag_c.get("rival_cost"), b_at_rival_c)
    delta_margin_own = sub(diag_c.get("margin_true"), diag_b.get("margin_true"))
    margin_cross_b_cand = sub(c_at_rival_b, ct_c)
    delta_margin_cross_b = sub(margin_cross_b_cand, diag_b.get("margin_true"))
    margin_cross_c_base = sub(b_at_rival_c, ct_b)
    delta_margin_cross_c = sub(diag_c.get("margin_true"), margin_cross_c_base)
    winner_b, winner_c = diag_b.get("winner_int"), diag_c.get("winner_int")
    rival_b, rival_c = diag_b.get("rival_int"), diag_c.get("rival_int")
    return {
        "delta_true_cost_cand_minus_base": delta_true,
        "rival_b_cost_in_candidate": c_at_rival_b,
        "rival_b_cost_in_candidate_reason": reason_c_at_rb,
        "rival_c_cost_in_baseline": b_at_rival_c,
        "rival_c_cost_in_baseline_reason": reason_b_at_rc,
        "delta_rival_cross_b": delta_rival_cross_b,
        "delta_rival_cross_c": delta_rival_cross_c,
        "delta_margin_own": delta_margin_own,
        "margin_at_rival_b_in_candidate": margin_cross_b_cand,
        "delta_margin_cross_b": delta_margin_cross_b,
        "margin_at_rival_c_in_baseline": margin_cross_c_base,
        "delta_margin_cross_c": delta_margin_cross_c,
        "twin_minus_true_base": diag_b.get("twin_minus_true_cost"),
        "twin_minus_true_cand": diag_c.get("twin_minus_true_cost"),
        "delta_twin_minus_true": sub(diag_c.get("twin_minus_true_cost"),
                                     diag_b.get("twin_minus_true_cost")),
        "winner_churn": bool(winner_b is not None and winner_c is not None
                             and list(winner_b) != list(winner_c)),
        "winner_c_at_rival_b": bool(winner_c is not None and rival_b is not None
                                    and list(winner_c) == list(rival_b)),
        "winner_b_at_rival_c": bool(winner_b is not None and rival_c is not None
                                    and list(winner_b) == list(rival_c)),
        "supported_both": bool(diag_b.get("supported_true") and diag_c.get("supported_true")),
        "margin_defined_both": bool(diag_b.get("margin_defined") and diag_c.get("margin_defined")),
        "cross_defined_both": bool(c_at_rival_b is not None and b_at_rival_c is not None
                                   and delta_true is not None),
    }


# ---------------------------------------------------------------------------
# Fresh assignments / eligibility (geometry only, pre-scoring).
# ---------------------------------------------------------------------------

def fresh_assignments():
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 1]))
    out = []
    for gi in range(N_GEOMS):
        angle_level = ANGLE_LEVEL_LOW if gi < N_GEOMS // 2 else ANGLE_LEVEL_HIGH
        out.append({
            "case_index": gi, "angle_level": int(angle_level),
            "distortion": False, "phase_index": 0,
            "aim_index": int(rng.integers(0, 4)), "direction_index": int(rng.integers(0, 4)),
            "brightness_index": int(gi % 3),
            "normal_tilt": [float(rng.uniform(-0.5, 0.5)), float(rng.uniform(-0.5, 0.5))],
            "target_azimuth_deg": float(rng.uniform(0.0, 360.0)),
            "source_base_azimuth_deg": float(rng.uniform(0.0, 360.0)),
            "source_offsets_deg": [float(rng.uniform(8.0, 18.0)) for _ in range(3)],
            "source_distances": [float(rng.uniform(2.75, 3.25)) for _ in range(3)],
            "target_distance": float(rng.uniform(2.85, 3.15)),
        })
    return out


def _eligible(geo, src_uvs):
    reasons = []
    true_uv, twin_uv = geo["true_uv"], geo["twin_uv"]
    if true_uv is None or twin_uv is None:
        return False, ["true_or_twin_projection_invalid"]
    twin_dist = float(math.hypot(twin_uv[0] - true_uv[0], twin_uv[1] - true_uv[1]))
    if not (4.5 <= twin_dist <= 7.5):
        reasons.append("twin_distance_outside_4.5_7.5px")
    side = SEARCH_R + PATCH_RADIUS + 2
    W = H = w47.W_IMG
    for label, uv in (("true", true_uv), ("twin", twin_uv)):
        if not (side <= uv[0] <= W - 1 - side and side <= uv[1] <= H - 1 - side):
            reasons.append(f"{label}_centre_too_close_to_border")
    if any(u is None for u in src_uvs):
        reasons.append("source_projection_invalid")
    for cam, uv in zip(geo["src_cams"], src_uvs):
        if uv is None:
            continue
        disp, disp_ok, _cm = w46.displacements_between(
            cam, uv, geo["tgt_cam"], geo["P"], geo["normal"], PATCH_RADIUS)
        if not bool(np.all(disp_ok)):
            reasons.append("source_warp_invalid")
            continue
        for base_uv in (true_uv, twin_uv):
            arr = np.asarray(base_uv)[None, :] + disp
            if not (np.all(arr[:, 0] >= 1.0) and np.all(arr[:, 0] <= W - 2.0)
                    and np.all(arr[:, 1] >= 1.0) and np.all(arr[:, 1] <= H - 2.0)):
                reasons.append("footprint_out_of_image")
    return (len(reasons) == 0), reasons


# ---------------------------------------------------------------------------
# Analytic mode (pre-freeze; no diagnostic-cohort scoring).
# ---------------------------------------------------------------------------

def _analytic_renderer_cases():
    assigns = fresh_assignments()
    picks = [assigns[0], assigns[N_GEOMS - 1]]  # low + high geometry
    out = {}
    for tag, assign in (("low", picks[0]), ("high", picks[1])):
        geo = w47._geometry(assign)
        w48.shift_phase([geo["tgt_cam"]] + list(geo["src_cams"]), geo["true_uv"], 0.50)
        geo["true_uv"] = w47._proj(geo["tgt_cam"], geo["P"])
        geo["twin_uv"] = w47._proj(geo["tgt_cam"], geo["P"] + geo["V"])
        for freq in ("fine", "smooth"):
            rng = np.random.default_rng(np.random.SeedSequence([50101, assign["case_index"],
                                                                 7 if freq == "fine" else 3]))
            fn = w48.make_fresh_texture("unique", freq, rng, geo["period"])
            case_like = {"geo": geo, "texture_fn": fn}
            cam = geo["tgt_cam"]
            point = render_plane_point(cam, case_like)
            imgs = {}
            for S in (1, 2, 3, 4, 6, 8):
                imgs[S] = render_plane_integrated_full(cam, case_like, S)
            cxr, cyr = int(round(geo["true_uv"][0])), int(round(geo["true_uv"][1]))
            sl = (slice(max(0, cyr - 15), cyr + 16), slice(max(0, cxr - 15), cxr + 16))

            def rms(a, b, slc=None):
                x = a[slc] if slc else a; y = b[slc] if slc else b
                return _f(float(np.sqrt(np.mean((x - y) ** 2))))

            roi_img, _rd = render_plane_integrated(cam, case_like, geo["true_uv"], S=4)
            x0, x1, y0, y1 = roi_box(geo["true_uv"], point.shape)
            key = f"{tag}_{freq}"
            out[key] = {
                "s1_vs_point_max_abs": _f(float(np.max(np.abs(imgs[1] - point)))),
                "rms_point_vs_s4_full": rms(point, imgs[4]),
                "rms_point_vs_s8_full": rms(point, imgs[8]),
                "rms_s2_vs_s4_full": rms(imgs[2], imgs[4]),
                "rms_s3_vs_s4_full": rms(imgs[3], imgs[4]),
                "rms_s4_vs_s6_full": rms(imgs[4], imgs[6]),
                "rms_s4_vs_s8_full": rms(imgs[4], imgs[8]),
                "rms_s6_vs_s8_full": rms(imgs[6], imgs[8]),
                "rms_point_vs_s4_patch": rms(point, imgs[4], sl),
                "rms_s4_vs_s8_patch": rms(imgs[4], imgs[8], sl),
                "roi_vs_full_s4_max_abs_in_roi": _f(float(np.max(
                    np.abs(roi_img[y0:y1, x0:x1] - imgs[4][y0:y1, x0:x1])))),
                "roi_box": [x0, x1, y0, y1],
            }
    return out


def _analytic_roi_bound():
    max_disp = 0.0; max_half = 0.0
    offs = w45.patch_offsets(PATCH_RADIUS)
    for assign in fresh_assignments():
        geo = w47._geometry(assign)
        for cam in geo["src_cams"]:
            uv = w47._proj(cam, geo["P"])
            if uv is None:
                continue
            disp, ok, _cm = w46.displacements_between(
                cam, uv, geo["tgt_cam"], geo["P"], geo["normal"], PATCH_RADIUS)
            if not bool(np.all(ok)):
                continue
            max_disp = max(max_disp, float(np.max(np.abs(disp))))
            J = w49.fit_jacobian(offs, disp)
            for role in ("sample", "template"):
                q = w49.footprint_quad(J, role)
                # conservative component bound for an SVD-aligned rectangle
                max_half = max(max_half, float(np.max(np.abs(q["offsets"]))))
    bound = SEARCH_R + max_disp + max_half + 1.0  # +1 centre-rounding slack
    return {"max_abs_disp_component_px_all_assignments": _f(max_disp),
            "max_quad_offset_component_px_all_assignments": _f(max_half),
            "conservative_sample_bound_px": _f(bound),
            "roi_half_px": ROI_HALF_PX,
            "bound_inside_roi": bool(bound < ROI_HALF_PX),
            "recip_search_r_px": w46.RECIP_R,
            "note": "reverse search uses the same +-8 radius as forward, so the "
                    "same bound covers reverse candidate samples; reverse template "
                    "samples sit at the winner/true centre (inside the bound)"}


def _fake_surface(centre=(50, 50)):
    offsets = w44.search_grid(SEARCH_R, PATCH_RADIUS)[0]
    surf = np.full(len(offsets), 0.90)
    idx = {(int(o[0]), int(o[1])): i for i, o in enumerate(offsets)}
    def setc(off, v):
        surf[idx[off]] = v
    setc((1, 0), 0.20)    # true cell
    setc((5, 0), 0.25)    # near rival (dist 4 from true)
    setc((-7, 1), 0.30)   # distant
    return {"status": "ok", "centre_x": centre[0], "centre_y": centre[1],
            "pred_u": float(centre[0]), "pred_v": float(centre[1]),
            "offsets": offsets, "median_surface": surf,
            "per_view_costs": np.tile(surf[None, :], (3, 1)),
            "n_valid_templates": 3, "templates": []}


def _analytic_surface_fixture():
    surf_b = _fake_surface()
    true_uv = (51.4, 49.6)   # nearest int (51,50), offset (1,0)
    twin_uv = (57.4, 49.6)   # offset (7,0)
    diag_b = surface_diagnostic(surf_b, true_uv, twin_uv)
    # candidate: true drops more than the cross-scored B-rival
    surf_c = _fake_surface()
    mc = np.asarray(surf_c["median_surface"]).copy()
    idx = {(int(o[0]), int(o[1])): i for i, o in enumerate(np.asarray(surf_c["offsets"]))}
    mc[idx[(1, 0)]] = 0.05; mc[idx[(5, 0)]] = 0.20; mc[idx[(-6, 0)]] = 0.22
    surf_c["median_surface"] = mc
    surf_c["per_view_costs"] = np.tile(mc[None, :], (3, 1))
    diag_c = surface_diagnostic(surf_c, true_uv, twin_uv)
    paired = derive_paired(surf_b, diag_b, surf_c, diag_c)
    far = surface_diagnostic(surf_b, (80.5, 49.6), twin_uv)
    return {"diag_b_cost_true": diag_b["cost_true"], "diag_b_rival_cost": diag_b["rival_cost"],
            "diag_b_rival_offset": diag_b["rival_offset"], "diag_b_margin": diag_b["margin_true"],
            "diag_b_winner_bin": diag_b["winner_peak_bin"], "diag_b_rival_bin": diag_b["rival_peak_bin"],
            "paired_delta_true": paired["delta_true_cost_cand_minus_base"],
            "paired_delta_rival_cross_b": paired["delta_rival_cross_b"],
            "paired_delta_margin_cross_b": paired["delta_margin_cross_b"],
            "paired_rival_b_in_candidate": paired["rival_b_cost_in_candidate"],
            "true_outside_cost_reason": far["cost_true_reason"],
            "true_outside_supported": far["supported_true"]}


def _identity_fixture():
    rng = np.random.default_rng(1234)
    tile = w47._normalise_tile(w47._smooth_edge(rng.random((64, 64)), 3))
    cam = {"params9": [100.0, 100.0, 32.0, 32.0, 0, 0, 0, 0, 0],
           "R": np.eye(3).tolist(), "t": [0.0, 0.0, 0.0], "width": 64, "height": 64}
    P = np.array([0.005, 0.005, 1.0])  # projects to (32.5, 32.5), half phase
    srcs = [{"view": 2 + j, "cam": cam, "lum": tile, "uv": (32.5, 32.5)} for j in range(3)]
    tgt = {"view": 1, "cam": cam, "lum": tile, "uv": None}
    return P, tgt, srcs, (32.5, 32.5)


def _analytic_parity_fixture():
    P, tgt, srcs, true_uv = _identity_fixture()
    out = {}
    for method in ("baseline", "candidate"):
        if method == "baseline":
            surf = w46.forward_surface_warped(P, tgt, srcs, np.array([0.0, 0.0, 1.0]))
            rec = w46.evaluate_pair_warped(P, tgt, srcs, np.array([0.0, 0.0, 1.0]))
        else:
            surf = w49.forward_surface_area(P, tgt, srcs, np.array([0.0, 0.0, 1.0]))
            rec = w49.evaluate_pair_area(P, tgt, srcs, np.array([0.0, 0.0, 1.0]))
        diag = surface_diagnostic(surf, true_uv, (38.5, 32.5))
        par = parity_check(diag, rec)
        down = downstream_record(rec, true_uv, (38.5, 32.5))
        out[method] = {"parity_status": par["status"], "parity_mismatches": par["mismatches"],
                       "credible": bool(rec.get("credible")), "category": down["category"],
                       "cost_true": diag["cost_true"], "margin_true": diag["margin_true"]}
    return out


def run_analytic(out_dir):
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    results = {
        "renderer_convergence": _analytic_renderer_cases(),
        "roi_bound": _analytic_roi_bound(),
        "surface_fixture": _analytic_surface_fixture(),
        "parity_fixture": _analytic_parity_fixture(),
        "integrated_s": INTEGRATED_S, "roi_half_px": ROI_HALF_PX,
    }
    payload = {"schema": SCHEMA, "stage": "analytic_pre_freeze",
               "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "results": results, "timings_s": {"total_s": time.perf_counter() - t0}}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "analytic.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8")
    return payload


# ---------------------------------------------------------------------------
# Preregistration (fail-closed).
# ---------------------------------------------------------------------------

def _code_sha256():
    return {rel: _sha256(REPO / rel) for rel in CODE_FILES}


def _check_hashes(expected):
    for rel, exp in expected.items():
        p = REPO / rel
        if not p.exists() or _sha256(p) != exp:
            raise W50Refusal(f"frozen-code hash mismatch for {rel}; refused fail-closed")


def check_preregistration(out_dir):
    path = Path(out_dir) / "PREREGISTRATION.json"
    if not path.exists():
        raise W50Refusal("PREREGISTRATION.json missing; refused fail-closed")
    prereg = json.loads(path.read_text(encoding="utf-8"))
    _check_hashes(prereg["code_sha256"])
    return prereg


def _planned_counts():
    per_angle_geoms = N_GEOMS // 2
    combos_per_geom_phase = len(TEXTURE_KINDS) * len(TEXTURE_FREQS) * len(RENDERERS)
    planned = N_GEOMS * len(PHASES) * combos_per_geom_phase
    return {
        "geometries": N_GEOMS, "per_angle_geometries": per_angle_geoms,
        "geom_phase_combinations": N_GEOMS * len(PHASES),
        "planned_paired_cases": planned,
        "per_angle": per_angle_geoms * len(PHASES) * combos_per_geom_phase,
        "per_renderer": planned // len(RENDERERS),
        "unique": planned // len(TEXTURE_KINDS),
        "periodic": planned // len(TEXTURE_KINDS),
        "primary_point_unique_fine_half_high": per_angle_geoms,
        "primary_integrated_unique_fine_half_high": per_angle_geoms,
        "primary_pooled_renderer_unique_fine_half_high": 2 * per_angle_geoms,
        "per_cell_angle_kind_freq_phase_renderer": per_angle_geoms,
    }


def prereg_payload():
    return {
        "schema": SCHEMA, "stage": "preregistration",
        "task": ("W50 evaluation-only paired cost-at-truth decomposition of frozen "
                 "W46 baseline vs W49 area candidate on FRESH disjoint synthetic "
                 "controls, plus point-sampled vs pixel-integrated acquisition "
                 "pairing. No new matcher, tuning, retained/Stage-B/blind scoring."),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "frozen_before": ("analytic sign-off excepted (pre-freeze renderer/diagnostic "
                          "checks on separate seeds), any diagnostic-cohort rendering "
                          "or scoring under this seed; signed once, never overwritten"),
        "code_sha256": _code_sha256(),
        "forbidden": ["W49 rerun or any Stage A/B rerun under the W49 freeze",
                      "retained-control rescored", "blind rows (W47 pairs.jsonl) opened",
                      "matcher/search/threshold/gate changes or new matcher variants",
                      "parameter sweeps, tuning, retries after diagnostic scoring",
                      "truth entering any sampler/template/search/gate (diagnostic "
                      "extraction and reverse-at-true only, post-scoring)",
                      "production edits, AGENTS.md edits, W5/real/reserved inputs",
                      "GPU/downloads/installs/deletes/commits/pushes"],
        "seed": SEED,
        "seed_disjoint_from": {"w47": 47047, "w48": 48048, "w49_stage_a": 49049},
        "assignments": ("SeedSequence([50050,1]); per geom: angle_level 0 (12deg) for "
                        "gi<10 else 2 (62deg); brightness gi%3; aim/direction/normal/"
                        "azimuths/distances drawn as in w48.fresh_assignments ranges"),
        "texture_seeds": "SeedSequence([50050, geom_id, tex_code]); tex_code = "
                         "{unique:11,periodic:22}+{smooth:3,fine:7}; identical tile "
                         "function reused for point and integrated renderers",
        "design": {
            "planned_counts": _planned_counts(),
            "angles": {"low": "level0 12deg", "high": "level2 62deg"},
            "texture_kinds": list(TEXTURE_KINDS), "freqs": list(TEXTURE_FREQS),
            "phases": PHASES, "freq_note": "smooth=3 smoothing iters, fine=0 (w48)",
            "renderers": list(RENDERERS),
            "exact_plane": True, "distortion": False,
            "target_brightness": "W47 BRIGHTNESS[gi%3] gain/offset on target only, clipped",
            "periodic_definition": "texture exactly periodic along plane period vector; "
                                   "twin = P+V projects ~6px from true in target",
        },
        "eligibility": ("geometry-only, pre-scoring, per geom-phase, identical for all "
                        "texture/renderer/method combos: true/twin projections valid, "
                        "twin distance in [4.5,7.5]px, true/twin centres >=SEARCH_R+"
                        "PATCH_RADIUS+2 px from border, all source projections valid, "
                        "source warp valid and true+twin footprints inside image by "
                        ">=1px; ineligible geom-phases excluded for every combo and "
                        "counted (planned denominators above; eligible denominators "
                        "reported in summary, never back-filled)"),
        "scorers": {
            "baseline": "w46.forward_surface_warped + w46.evaluate_pair_warped (frozen, imported)",
            "candidate": "w49.forward_surface_area + w49.evaluate_pair_area (frozen, imported)",
            "reverse_at_true_diagnostic": "w46.reverse_cycle_search_warped / "
                "w49.reverse_cycle_search_area called with selected centre = exact "
                "subpixel truth, UNIQUE cases only; post-scoring diagnostic only, "
                "never feeds any gate or acceptance",
            "native_parity": "diagnostic winner (surface argmin + w45 parabolic "
                             "refinement) vs native evaluate_pair winner int/subpixel/"
                             "best_cost/second_cost; mismatch = any field differs >1e-9",
        },
        "diagnostic_definitions": {
            "cost_true": "median surface at nearest integer cell to exact subpixel truth",
            "supported_true": "cost_true finite (surface ok, cell inside +-8 search, finite median)",
            "rival": "argmin finite cell with Euclidean distance > EXCLUSION_PX (3.0) "
                     "from the true integer cell; rival bin local<=3<near<=6<distant (to true int)",
            "margin_true": "rival_cost - cost_true (own-rival, per method)",
            "cross_scores": "baseline rival cell scored in candidate surface and vice "
                            "versa (by absolute integer centre); delta_margin_cross_b = "
                            "(cand cost at B-rival - cand cost_true) - B margin_true",
            "winner_bins": "winner int distance to true int: local <=3, near (3,6], distant >6",
            "twin": "cost_at_twin at twin nearest int; twin_minus_true per method",
            "downstream": "native evaluate_pair outcome via w48.classify_failure taxonomy "
                          "(cost/agree -> uniqueness -> interior -> reciprocal -> geometric; "
                          "non-evaluated downstream gates flagged, never inferred)",
            "renderer_diff": "RMS(point, integrated) over the integrated ROI, per view, "
                             "target reported per case (sources in render timing only)",
        },
        "renderer": {
            "point": "w47._render_plane (continuous texture at pixel-centre ray/plane point)",
            "integrated": f"S={INTEGRATED_S} midpoint subcells per pixel axis over the "
                          "continuous texture field through undistort->ray->plane, "
                          "block-averaged; ROI halfwidth 24px around each view centre, "
                          f"outside ROI = point fill (analytic bound: SEARCH_R + max warp "
                          f"disp + max quad offset + 1 < {ROI_HALF_PX}, recomputed in analytic)",
            "convergence_pre_freeze": "analytic mode: full-image S=1,2,3,4,6,8 RMS "
                                      "successive differences, S=1 vs point identity, "
                                      "ROI vs full S=4 identity on ROI pixels",
        },
        "hypotheses_and_verdict": {
            "selective_criterion": "supported_margin_n>=min_n AND median(delta_margin_cross_b)>=0.01 "
                                   "AND fraction(delta_margin_cross_b>0)>=0.60; min_n=8 per "
                                   "renderer stratum, 12 for pooled-renderer primary",
            "translation_criterion": "candidate accepted_correct n >= baseline n in the stratum "
                                     "(paired discordants reported)",
            "acquisition_dependent": "selective point != selective integrated in primary "
                                     "(unique/fine/half/high) AND |median DiD delta_margin_cross_b "
                                     "(integrated-point, geom-matched)| >= 0.01",
            "headline_precedence": [
                "MEASUREMENT_INVALID_PARITY_MISMATCH if any native parity mismatch",
                "INCONCLUSIVE_SUPPORT if primary pooled supported<12 or either renderer primary supported<8",
                "ACQUISITION_DEPENDENT_SELECTIVE_EFFECT if acquisition_dependent",
                "SELECTIVE_TRUE_COST_RECOVERY if selective pooled-renderer primary",
                "COMMON_MODE_COST_REDUCTION_NO_SELECTIVE_DISCRIMINATION if median delta_true pooled <= -0.01 but not selective",
                "NO_TRUE_COST_RECOVERY otherwise"],
            "subflags": ["translates_to_accepted_correct (pooled primary + unique pooled)",
                         "reverse_limited (margin-improved>=0.05 but not accepted cases whose "
                         "candidate category is reciprocal_rejection_*, share reported)",
                         "periodic_worsened (candidate periodic credible_any > baseline pooled)",
                         "genuine_aliasing_operational (point-integrated baseline cost_true "
                         "excess for unique/fine/half/high >=0.02 and >=2x the smooth/int/high "
                         "excess, with parity valid)"],
            "material_margin": MATERIAL_MARGIN,
            "note": "verdict is a frozen decision rule over the summary statistics; "
                    "all underlying medians/counts are reported regardless of headline",
        },
        "summaries_frozen": [
            "cells: renderer{point,integrated,pooled} x angle{low,high} x kind x freq x phase",
            "pooled unique / periodic; primary strata (unique/fine/half/high per renderer + pooled)",
            "paired category transitions + accepted-correct discordants (primary pooled, unique pooled)",
            "margin-improved-not-accepted downstream breakdown (delta_margin_cross_b>=0.05)",
            "renderer DiD (integrated-point) geom-matched for delta_true/delta_margin per method",
            "baseline point-vs-integrated cost_true/margin contrasts by freq/phase/angle",
            "parity mismatch counts, support rates, winner peak bins, reverse-at-true pass rates"],
        "commands": [
            "python -m pytest tests/tools/test_w50_truecost_decomposition.py -q",
            "python tools/w50_truecost_decomposition.py --mode analytic --out D:/ARCMesh/W50-truecost-decomposition-20261212",
            "python tools/w50_truecost_decomposition.py --mode preregister --out D:/ARCMesh/W50-truecost-decomposition-20261212",
            "python tools/w50_truecost_decomposition.py --mode diagnostic --out D:/ARCMesh/W50-truecost-decomposition-20261212",
            "python tools/w50_truecost_decomposition.py --mode report --out D:/ARCMesh/W50-truecost-decomposition-20261212",
        ],
    }


def write_preregistration(out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "PREREGISTRATION.json"
    if path.exists():
        raise W50Refusal("PREREGISTRATION.json already exists; a freeze is never overwritten")
    payload = prereg_payload()
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8")
    return payload


# ---------------------------------------------------------------------------
# Paired case scoring.
# ---------------------------------------------------------------------------

def _render_case_images(geo, case_like, renderer, src_uvs, true_uv):
    """Returns (src_lums, tgt_lum_raw, target_roi_rms_diff, render_s diag)."""
    if renderer == "point":
        src_lums = [render_plane_point(c, case_like) for c in geo["src_cams"]]
        tgt = render_plane_point(geo["tgt_cam"], case_like)
        return src_lums, tgt, 0.0
    src_lums = []
    for cam, uv in zip(geo["src_cams"], src_uvs):
        img, _d = render_plane_integrated(cam, case_like, uv)
        src_lums.append(img)
    tgt, rms_diff = render_plane_integrated(geo["tgt_cam"], case_like, true_uv)
    return src_lums, tgt, rms_diff


def score_paired_case(meta, geo, case_like, renderer, gain_offset):
    """Score one (geom,phase,kind,freq,renderer) case with both methods.

    Surfaces/evaluations take no truth input.  Truth is used afterwards
    only for surface_diagnostic / downstream labelling /
    reverse-at-true (unique only).
    """
    P = geo["P"]; n_exact = geo["normal"]
    true_uv = geo["true_uv"]; twin_uv = geo["twin_uv"]
    src_uvs = [w47._proj(c, P) for c in geo["src_cams"]]
    tr = time.perf_counter()
    src_lums, tgt_raw, roi_rms = _render_case_images(geo, case_like, renderer,
                                                     src_uvs, true_uv)
    gain, offset = gain_offset
    tgt_lum = np.clip(gain * tgt_raw + offset, 0.0, 1.0)
    render_s = time.perf_counter() - tr
    src_entries = [{"view": 2 + j, "cam": cam, "lum": src_lums[j], "uv": src_uvs[j]}
                   for j, cam in enumerate(geo["src_cams"])]
    tgt = {"view": 1, "cam": geo["tgt_cam"], "lum": tgt_lum, "uv": None}

    def run(method):
        t = time.perf_counter()
        if method == "baseline":
            surf = w46.forward_surface_warped(P, tgt, src_entries, n_exact)
            t_fwd = time.perf_counter() - t
            t = time.perf_counter()
            rec = w46.evaluate_pair_warped(P, tgt, src_entries, n_exact)
            t_eval = time.perf_counter() - t
        else:
            surf = w49.forward_surface_area(P, tgt, src_entries, n_exact)
            t_fwd = time.perf_counter() - t
            t = time.perf_counter()
            rec = w49.evaluate_pair_area(P, tgt, src_entries, n_exact)
            t_eval = time.perf_counter() - t
        diag = surface_diagnostic(surf, true_uv, twin_uv)
        par = parity_check(diag, rec)
        down = downstream_record(rec, true_uv, twin_uv)
        rev_true = None; t_rev = 0.0
        if meta["texture_kind"] == "unique":
            t = time.perf_counter()
            if method == "baseline":
                rev = w46.reverse_cycle_search_warped(true_uv, tgt, src_entries, P, n_exact)
            else:
                rev = w49.reverse_cycle_search_area(true_uv, tgt, src_entries, P, n_exact)
            t_rev = time.perf_counter() - t
            rev_true = _reverse_summary(rev)
        entry = {"diag": diag, "parity": par, "downstream": down,
                 "reverse_at_true": rev_true,
                 "score_time_s": {"forward": _f(t_fwd), "evaluate": _f(t_eval),
                                  "reverse_at_true": _f(t_rev)}}
        return surf, entry

    surf_b, entry_b = run("baseline")
    surf_c, entry_c = run("candidate")
    paired = derive_paired(surf_b, entry_b["diag"], surf_c, entry_c["diag"])
    return {
        **meta, "renderer": renderer,
        "true_uv": [_f(true_uv[0]), _f(true_uv[1])],
        "twin_uv": [_f(twin_uv[0]), _f(twin_uv[1])] if twin_uv is not None else None,
        "renderer_roi_rms_diff_target": roi_rms if renderer == "integrated" else 0.0,
        "render_time_s": _f(render_s),
        "baseline": entry_b, "candidate": entry_c, "paired": paired,
    }


def run_diagnostic(out_dir):
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    check_preregistration(out_dir)
    assignments = fresh_assignments()
    records = []; exclusions = []
    timings = collections.defaultdict(float)
    for assign in assignments:
        gi = int(assign["case_index"])
        gain, offset = w47.BRIGHTNESS[assign["brightness_index"]]
        for phase_name, desired in PHASES.items():
            geo = w47._geometry(assign)
            w48.shift_phase([geo["tgt_cam"]] + list(geo["src_cams"]),
                            geo["true_uv"], desired)
            geo["true_uv"] = w47._proj(geo["tgt_cam"], geo["P"])
            geo["twin_uv"] = w47._proj(geo["tgt_cam"], geo["P"] + geo["V"])
            src_uvs = [w47._proj(c, geo["P"]) for c in geo["src_cams"]]
            ok, reasons = _eligible(geo, src_uvs)
            meta_base = {"geom_id": gi, "angle_level": int(assign["angle_level"]),
                         "angle_label": ANGLE_LABEL[int(assign["angle_level"])],
                         "angle_design_deg": float(w47.ANGLE_OFFSETS_DEG[int(assign["angle_level"])]),
                         "phase": phase_name,
                         "brightness_index": int(assign["brightness_index"]),
                         "brightness_gain": float(gain), "brightness_offset": float(offset)}
            if not ok:
                exclusions.append({**meta_base, "reasons": reasons,
                                   "planned_cases_excluded": len(TEXTURE_KINDS) * len(TEXTURE_FREQS) * len(RENDERERS)})
                continue
            for tex_kind in TEXTURE_KINDS:
                for tex_freq in TEXTURE_FREQS:
                    tex_code = ({"unique": 11, "periodic": 22}[tex_kind]
                                + {"smooth": 3, "fine": 7}[tex_freq])
                    rng = np.random.default_rng(np.random.SeedSequence(
                        [SEED, gi, tex_code]))
                    fn = w48.make_fresh_texture(tex_kind, tex_freq, rng, geo["period"])
                    case_like = {"geo": geo, "texture_fn": fn}
                    meta = {**meta_base, "texture_kind": tex_kind, "texture_freq": tex_freq}
                    for renderer in RENDERERS:
                        rec = score_paired_case(meta, geo, case_like, renderer,
                                                (gain, offset))
                        records.append(rec)
                        timings["render_s"] += float(rec["render_time_s"] or 0.0)
                        for method in ("baseline", "candidate"):
                            st = rec[method]["score_time_s"]
                            timings[f"{method}_forward_s"] += float(st["forward"] or 0.0)
                            timings[f"{method}_evaluate_s"] += float(st["evaluate"] or 0.0)
                            timings[f"{method}_reverse_at_true_s"] += float(st["reverse_at_true"] or 0.0)
    timings["total_s"] = time.perf_counter() - t0
    summary = summarise(records, exclusions)
    result = {"schema": SCHEMA, "stage": "diagnostic_fresh_paired",
              "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "seed": SEED, "n_records": len(records), "n_exclusions": len(exclusions),
              "exclusions": exclusions, "timings_s": dict(timings),
              "summary": summary, "verdict": summary["verdict"]}
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "diagnostic.jsonl").open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, sort_keys=True, allow_nan=False) + "\n")
    (out_dir / "summary.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return result


# ---------------------------------------------------------------------------
# Summary (pure over paired records; unit-tested on fabricated records).
# ---------------------------------------------------------------------------

def _cell_stats(rows):
    def med(path):
        vals = []
        for r in rows:
            v = r
            for k in path:
                if not isinstance(v, dict):
                    v = None; break
                v = v.get(k)
            vals.append(v)
        return _median(vals)

    def cnt(pred):
        return int(sum(1 for r in rows if pred(r)))

    margin_rows = [r for r in rows if r["paired"].get("margin_defined_both")
                   and r["paired"].get("delta_margin_cross_b") is not None]
    dm = [float(r["paired"]["delta_margin_cross_b"]) for r in margin_rows]
    rev_b = [r["baseline"].get("reverse_at_true") for r in rows
             if r["baseline"].get("reverse_at_true") is not None]
    rev_c = [r["candidate"].get("reverse_at_true") for r in rows
             if r["candidate"].get("reverse_at_true") is not None]
    return {
        "eligible_n": len(rows),
        "supported_true_both_n": cnt(lambda r: r["paired"].get("supported_both")),
        "margin_defined_both_n": cnt(lambda r: r["paired"].get("margin_defined_both")),
        "cross_defined_both_n": cnt(lambda r: r["paired"].get("cross_defined_both")),
        "true_cost_median_base": med(("baseline", "diag", "cost_true")),
        "true_cost_median_cand": med(("candidate", "diag", "cost_true")),
        "margin_true_median_base": med(("baseline", "diag", "margin_true")),
        "margin_true_median_cand": med(("candidate", "diag", "margin_true")),
        "delta_true_median": med(("paired", "delta_true_cost_cand_minus_base")),
        "delta_rival_cross_b_median": med(("paired", "delta_rival_cross_b")),
        "delta_rival_cross_c_median": med(("paired", "delta_rival_cross_c")),
        "delta_margin_own_median": med(("paired", "delta_margin_own")),
        "delta_margin_cross_b_median": med(("paired", "delta_margin_cross_b")),
        "delta_margin_cross_c_median": med(("paired", "delta_margin_cross_c")),
        "prop_delta_margin_cross_b_gt0": _frac(
            sum(1 for v in dm if v > 0), len(dm)),
        "prop_delta_margin_cross_b_ge_material": _frac(
            sum(1 for v in dm if v >= MATERIAL_MARGIN), len(dm)),
        "twin_minus_true_median_base": med(("paired", "twin_minus_true_base")),
        "twin_minus_true_median_cand": med(("paired", "twin_minus_true_cand")),
        "accepted_correct_base": _frac(cnt(lambda r: r["baseline"]["downstream"]["credible_correct"]), len(rows)),
        "accepted_correct_cand": _frac(cnt(lambda r: r["candidate"]["downstream"]["credible_correct"]), len(rows)),
        "credible_any_base": _frac(cnt(lambda r: r["baseline"]["downstream"]["credible"]), len(rows)),
        "credible_any_cand": _frac(cnt(lambda r: r["candidate"]["downstream"]["credible"]), len(rows)),
        "accepted_wrong_base": _frac(cnt(lambda r: r["baseline"]["downstream"]["accepted_wrong"]), len(rows)),
        "accepted_wrong_cand": _frac(cnt(lambda r: r["candidate"]["downstream"]["accepted_wrong"]), len(rows)),
        "winner_bins_base": dict(sorted(collections.Counter(
            r["baseline"]["diag"].get("winner_peak_bin") for r in rows).items(), key=lambda kv: str(kv[0]))),
        "winner_bins_cand": dict(sorted(collections.Counter(
            r["candidate"]["diag"].get("winner_peak_bin") for r in rows).items(), key=lambda kv: str(kv[0]))),
        "categories_base": dict(sorted(collections.Counter(
            r["baseline"]["downstream"]["category"] for r in rows).items())),
        "categories_cand": dict(sorted(collections.Counter(
            r["candidate"]["downstream"]["category"] for r in rows).items())),
        "parity_mismatch_base_n": cnt(lambda r: r["baseline"]["parity"]["status"] == "mismatch"),
        "parity_mismatch_cand_n": cnt(lambda r: r["candidate"]["parity"]["status"] == "mismatch"),
        "reverse_at_true_pass_base": _frac(sum(1 for x in rev_b if x.get("ok")), len(rev_b)),
        "reverse_at_true_pass_cand": _frac(sum(1 for x in rev_c if x.get("ok")), len(rev_c)),
    }


def _selective(stats, min_supported):
    if stats is None:
        return False
    med = stats.get("delta_margin_cross_b_median")
    prop = (stats.get("prop_delta_margin_cross_b_gt0") or {}).get("fraction")
    return bool(stats.get("margin_defined_both_n", 0) >= min_supported
                and med is not None and med >= MATERIAL_MARGIN
                and prop is not None and prop >= SELECTIVE_PROP_MIN)


def _transitions(rows):
    both = cand_only = base_only = neither = 0
    gains_from = collections.Counter(); losses_to = collections.Counter()
    matrix = collections.Counter()
    for r in rows:
        b = r["baseline"]["downstream"]; c = r["candidate"]["downstream"]
        matrix[(b["category"], c["category"])] += 1
        a, b_ok = bool(c["credible_correct"]), bool(b["credible_correct"])
        if a and b_ok: both += 1
        elif a: cand_only += 1; gains_from[b["category"]] += 1
        elif b_ok: base_only += 1; losses_to[c["category"]] += 1
        else: neither += 1
    improved_not_accepted = [r for r in rows
                             if r["paired"].get("delta_margin_cross_b") is not None
                             and float(r["paired"]["delta_margin_cross_b"]) >= UNIQUENESS_MARGIN
                             and not r["candidate"]["downstream"]["credible_correct"]]
    recip_share = None
    if improved_not_accepted:
        n_recip = sum(1 for r in improved_not_accepted
                      if str(r["candidate"]["downstream"]["category"]).startswith("reciprocal_rejection"))
        recip_share = _f(n_recip / len(improved_not_accepted))
    return {
        "n": len(rows),
        "both": both, "candidate_only": cand_only, "baseline_only": base_only,
        "neither": neither,
        "candidate_gain_from_baseline_categories": dict(sorted(gains_from.items())),
        "candidate_loss_to_categories": dict(sorted(losses_to.items())),
        "matrix": {f"{b}->{c}": int(v) for (b, c), v in sorted(matrix.items())},
        "margin_improved_ge_gate_not_accepted_cand": {
            "n": len(improved_not_accepted),
            "candidate_categories": dict(sorted(collections.Counter(
                r["candidate"]["downstream"]["category"] for r in improved_not_accepted).items())),
            "baseline_categories": dict(sorted(collections.Counter(
                r["baseline"]["downstream"]["category"] for r in improved_not_accepted).items())),
            "reciprocal_rejection_share_cand": recip_share,
        },
    }


def _renderer_did(records, pred):
    """Geom-matched integrated-minus-point contrasts (same texture/pose)."""
    by_key = {}
    for r in records:
        if not pred(r):
            continue
        key = (r["geom_id"], r["phase"], r["texture_kind"], r["texture_freq"])
        by_key.setdefault(key, {})[r["renderer"]] = r
    dids = []; dt_b = []; dt_c = []; dm_b = []; dm_c = []
    for key in sorted(by_key):
        pair = by_key[key]
        if "point" not in pair or "integrated" not in pair:
            continue
        p, i = pair["point"], pair["integrated"]
        for lst, a, b in (
                (dt_b, i["baseline"]["diag"].get("cost_true"), p["baseline"]["diag"].get("cost_true")),
                (dt_c, i["candidate"]["diag"].get("cost_true"), p["candidate"]["diag"].get("cost_true")),
                (dm_b, i["baseline"]["diag"].get("margin_true"), p["baseline"]["diag"].get("margin_true")),
                (dm_c, i["candidate"]["diag"].get("margin_true"), p["candidate"]["diag"].get("margin_true")),
                (dids, i["paired"].get("delta_margin_cross_b"), p["paired"].get("delta_margin_cross_b"))):
            if a is not None and b is not None:
                lst.append(float(a) - float(b))
    return {"n_matched": len(dids),
            "did_delta_margin_cross_b_median": _median(dids),
            "cost_true_integrated_minus_point_base_median": _median(dt_b),
            "cost_true_integrated_minus_point_cand_median": _median(dt_c),
            "margin_true_integrated_minus_point_base_median": _median(dm_b),
            "margin_true_integrated_minus_point_cand_median": _median(dm_c)}


def summarise(records, exclusions=None):
    exclusions = exclusions or []

    def sel(**kw):
        rows = records
        for k, v in kw.items():
            if v == "pooled":
                continue
            rows = [r for r in rows if r.get(k) == v]
        return rows

    cells = {}
    for renderer in ("point", "integrated", "pooled"):
        for angle in ("low", "high"):
            for kind in TEXTURE_KINDS:
                for freq in TEXTURE_FREQS:
                    for phase in ("int", "half"):
                        rows = sel(renderer=renderer, angle_label=angle,
                                   texture_kind=kind, texture_freq=freq, phase=phase)
                        cells[f"{renderer}:{angle}:{kind}:{freq}:{phase}"] = _cell_stats(rows)
    pooled = {
        "unique_all": _cell_stats(sel(renderer="pooled", texture_kind="unique")),
        "periodic_all": _cell_stats(sel(renderer="pooled", texture_kind="periodic")),
        "unique_fine": _cell_stats(sel(renderer="pooled", texture_kind="unique",
                                       texture_freq="fine")),
        "unique_fine_half": _cell_stats(sel(renderer="pooled", texture_kind="unique",
                                            texture_freq="fine", phase="half")),
        "unique_fine_half_high_point": cells["point:high:unique:fine:half"],
        "unique_fine_half_high_integrated": cells["integrated:high:unique:fine:half"],
        "unique_fine_half_high_pooled": _cell_stats(sel(
            renderer="pooled", angle_label="high", texture_kind="unique",
            texture_freq="fine", phase="half")),
    }
    primary_pred = lambda r: (r["texture_kind"] == "unique" and r["texture_freq"] == "fine"
                              and r["phase"] == "half" and r["angle_label"] == "high")
    renderer_contrasts = {
        "primary_unique_fine_half_high": _renderer_did(records, primary_pred),
        "unique_fine_high": _renderer_did(
            records, lambda r: r["texture_kind"] == "unique" and r["texture_freq"] == "fine"
            and r["angle_label"] == "high"),
        "unique_all": _renderer_did(records, lambda r: r["texture_kind"] == "unique"),
        "periodic_all": _renderer_did(records, lambda r: r["texture_kind"] == "periodic"),
        "smooth_int_high_unique": _renderer_did(
            records, lambda r: r["texture_kind"] == "unique" and r["texture_freq"] == "smooth"
            and r["phase"] == "int" and r["angle_label"] == "high"),
    }
    # Baseline point-vs-integrated excess (genuine-aliasing operational contrast):
    # same geom/texture/phase, baseline cost_true point - integrated.
    def excess(pred):
        return _renderer_did(records, pred)["cost_true_integrated_minus_point_base_median"]
    fine_half_high_excess = excess(primary_pred)  # integrated - point (<=0 if aliasing hurts point)
    smooth_int_high_excess = renderer_contrasts["smooth_int_high_unique"][
        "cost_true_integrated_minus_point_base_median"]
    point_penalty_fine = (None if fine_half_high_excess is None else _f(-fine_half_high_excess))
    point_penalty_smooth = (None if smooth_int_high_excess is None else _f(-smooth_int_high_excess))
    genuine_aliasing = bool(
        point_penalty_fine is not None and point_penalty_fine >= 0.02
        and (point_penalty_smooth is None or point_penalty_smooth <= 0.5 * point_penalty_fine))

    trans_primary = _transitions([r for r in records if primary_pred(r)])
    trans_unique = _transitions([r for r in records if r["texture_kind"] == "unique"])
    parity_mismatches = {
        "baseline_n": int(sum(1 for r in records if r["baseline"]["parity"]["status"] == "mismatch")),
        "candidate_n": int(sum(1 for r in records if r["candidate"]["parity"]["status"] == "mismatch")),
        "n_records": len(records),
    }
    p_point = pooled["unique_fine_half_high_point"]
    p_int = pooled["unique_fine_half_high_integrated"]
    p_pool = pooled["unique_fine_half_high_pooled"]
    sel_point = _selective(p_point, PRIMARY_POINT_MIN_SUPPORTED)
    sel_int = _selective(p_int, PRIMARY_POINT_MIN_SUPPORTED)
    sel_pool = _selective(p_pool, PRIMARY_POOLED_MIN_SUPPORTED)
    did_primary = renderer_contrasts["primary_unique_fine_half_high"]["did_delta_margin_cross_b_median"]
    acquisition_dependent = bool(sel_point != sel_int and did_primary is not None
                                 and abs(float(did_primary)) >= MATERIAL_MARGIN)
    translates_pool = bool(p_pool["accepted_correct_cand"]["n"] >= p_pool["accepted_correct_base"]["n"]
                           and p_pool["eligible_n"] > 0)
    translates_unique = bool(pooled["unique_all"]["accepted_correct_cand"]["n"]
                             >= pooled["unique_all"]["accepted_correct_base"]["n"]
                             and pooled["unique_all"]["eligible_n"] > 0)
    improved_block = trans_primary["margin_improved_ge_gate_not_accepted_cand"]
    reverse_limited = bool(improved_block["n"] >= 3
                           and improved_block.get("reciprocal_rejection_share_cand") is not None
                           and float(improved_block["reciprocal_rejection_share_cand"]) >= 0.50)
    periodic_worsened = bool(pooled["periodic_all"]["credible_any_cand"]["n"]
                             > pooled["periodic_all"]["credible_any_base"]["n"])
    if parity_mismatches["baseline_n"] + parity_mismatches["candidate_n"] > 0:
        headline = "MEASUREMENT_INVALID_PARITY_MISMATCH"
    elif (p_pool.get("margin_defined_both_n", 0) < PRIMARY_POOLED_MIN_SUPPORTED
          or p_point.get("margin_defined_both_n", 0) < PRIMARY_POINT_MIN_SUPPORTED
          or p_int.get("margin_defined_both_n", 0) < PRIMARY_POINT_MIN_SUPPORTED):
        headline = "INCONCLUSIVE_SUPPORT"
    elif acquisition_dependent:
        headline = "ACQUISITION_DEPENDENT_SELECTIVE_EFFECT"
    elif sel_pool:
        headline = "SELECTIVE_TRUE_COST_RECOVERY"
    elif (p_pool.get("delta_true_median") is not None
          and float(p_pool["delta_true_median"]) <= -MATERIAL_MARGIN):
        headline = "COMMON_MODE_COST_REDUCTION_NO_SELECTIVE_DISCRIMINATION"
    else:
        headline = "NO_TRUE_COST_RECOVERY"
    verdict = {
        "headline": headline,
        "selective_point": sel_point, "selective_integrated": sel_int,
        "selective_pooled": sel_pool,
        "acquisition_dependent": acquisition_dependent,
        "translates_to_accepted_correct_primary_pooled": translates_pool,
        "translates_to_accepted_correct_unique_pooled": translates_unique,
        "reverse_limited_primary": reverse_limited,
        "periodic_worsened_candidate_vs_baseline": periodic_worsened,
        "genuine_aliasing_operational": genuine_aliasing,
        "point_penalty_cost_true_base_fine_half_high": point_penalty_fine,
        "point_penalty_cost_true_base_smooth_int_high": point_penalty_smooth,
        "parity_mismatches": parity_mismatches,
        "note": "headline follows the frozen precedence in PREREGISTRATION.json; "
                "subflags carry translation/reverse/periodic/aliasing detail",
    }
    return {
        "planned_counts": _planned_counts(),
        "n_excluded_geom_phases": len(exclusions),
        "excluded_planned_cases": int(sum(int(e.get("planned_cases_excluded", 0))
                                          for e in exclusions)),
        "n_paired_records": len(records),
        "cells": cells, "pooled": pooled,
        "transitions_primary_pooled_renderer": trans_primary,
        "transitions_unique_pooled": trans_unique,
        "renderer_contrasts": renderer_contrasts,
        "verdict": verdict,
    }


# ---------------------------------------------------------------------------
# Report.
# ---------------------------------------------------------------------------

def build_report(out_dir):
    out_dir = Path(out_dir)
    prereg = check_preregistration(out_dir)

    def load(name):
        p = out_dir / name
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    analytic = load("analytic.json"); summary_doc = load("summary.json")
    lines = [
        "# W50 true-cost decomposition — evaluation-only diagnostic report (generated)",
        "",
        "Frozen W46 baseline vs frozen W49 area candidate on fresh disjoint paired "
        "synthetic controls; truth used only post-scoring for cost-at-truth / rival / "
        "cross-score extraction and reverse-at-true (unique). No new matcher, no tuning.",
        "",
        "## Analytic (pre-freeze)",
        "",
    ]
    if analytic:
        r = analytic.get("results") or {}
        for k in sorted((r.get("renderer_convergence") or {}).keys()):
            lines.append(f"- renderer {k}: {r['renderer_convergence'][k]}")
        lines.append(f"- roi_bound: {r.get('roi_bound')}")
        lines.append(f"- surface_fixture: {r.get('surface_fixture')}")
        lines.append(f"- parity_fixture: {r.get('parity_fixture')}")
    else:
        lines.append("- (analytic.json missing)")
    lines += ["", "## Diagnostic (fresh paired, seed 50050)", ""]
    if summary_doc:
        s = summary_doc.get("summary") or {}
        lines.append(f"- verdict: **{(s.get('verdict') or {}).get('headline')}** "
                     f"{s.get('verdict')}")
        lines.append(f"- n paired records: {summary_doc.get('n_records')}; "
                     f"excluded geom-phases: {s.get('n_excluded_geom_phases')} "
                     f"({s.get('excluded_planned_cases')} planned cases)")
        lines.append(f"- timings_s: {summary_doc.get('timings_s')}")
        pooled = s.get("pooled") or {}
        for key in ("unique_fine_half_high_point", "unique_fine_half_high_integrated",
                    "unique_fine_half_high_pooled", "unique_all", "periodic_all"):
            lines.append(f"- pooled {key}: {pooled.get(key)}")
        lines.append(f"- transitions primary: {s.get('transitions_primary_pooled_renderer')}")
        lines.append(f"- renderer contrasts: {s.get('renderer_contrasts')}")
    else:
        lines.append("- (summary.json missing)")
    lines += ["", "## Frozen code hashes (PREREGISTRATION.json)", ""]
    for rel, h in sorted((prereg.get("code_sha256") or {}).items()):
        lines.append(f"- {rel}: {h}")
    lines += ["", "_Generated by `tools/w50_truecost_decomposition.py --mode report`._", ""]
    (out_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    sums = []
    for p in sorted(out_dir.iterdir()):
        if p.is_file() and p.name != "SHA256SUMS.txt":
            sums.append(f"{_sha256(p)}  {p.name}")
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")
    return {"report": str(out_dir / "REPORT.md"),
            "verdict": ((summary_doc or {}).get("verdict") or {}).get("headline")}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", required=True,
                    choices=("analytic", "preregister", "diagnostic", "report"))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args(argv)
    out = Path(args.out)
    if args.mode == "analytic":
        res = run_analytic(out)
        print(json.dumps({"mode": "analytic", "timings_s": res["timings_s"]}, sort_keys=True))
    elif args.mode == "preregister":
        res = write_preregistration(out)
        print(json.dumps({"mode": "preregister", "code_sha256": res["code_sha256"]},
                         sort_keys=True))
    elif args.mode == "diagnostic":
        res = run_diagnostic(out)
        print(json.dumps({"mode": "diagnostic", "n_records": res["n_records"],
                          "verdict": res["verdict"].get("headline"),
                          "timings_s": res["timings_s"]}, sort_keys=True))
    elif args.mode == "report":
        res = build_report(out)
        print(json.dumps({"mode": "report", **res}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
