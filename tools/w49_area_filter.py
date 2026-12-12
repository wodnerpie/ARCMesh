#!/usr/bin/env python3
"""W49 evaluation-only diagnostic: footprint-aware area-filtered sampling.

ONE change relative to the frozen W46 warped matcher: every anchored
warped patch sample (forward candidate patches, reverse candidate
patches, and the fixed templates they are compared against) is sampled
by area filtering instead of single-point bilinear interpolation.  The
W46 matcher logic, search grid, thresholds, gates, plane estimation and
all geometric inputs are reused unchanged (imported read-only; the only
in-process substitution, in stage B, is feeding the W46 controls
construction this module's evaluator).  No truth enters any sampler:
the filter for a view is derived solely from that view's plane-warp
Jacobian, which the baseline matcher already computes.

Derivation of the single quadrature/filter (no parameter sweep).
Let J (2x2, column convention) map template pixel offsets to sampling
image displacements for one view, fitted by least squares to the W46
plane displacements over the 5x5 patch (the same affine fit W46 uses
for its singular-value diagnostics).  Write J = U diag(sigma) V^T.
A template pixel and the sampling pixel it is compared with represent
two different world areas; the comparison is only like-for-like if
both observations are averaged over a COMMON world footprint.  In the
singular-vector bases the two pixel squares have half-widths

  sampling image:  h_samp,i = max( sigma_i/2,
                                   0.5*(|U_0i| + |U_1i|) )
  template image:  h_tmpl,i = max( 0.5*(|V_0i| + |V_1i|),
                                   h_samp_pixel_i / sigma_i )

where 0.5*(|U_0i|+|U_1i|) is the exact support radius of the unit
sampling-pixel square along axis i, sigma_i/2 is the support of the
mapped template pixel, and dividing the sampling-pixel support by
sigma_i expresses that same sampling pixel in template coordinates.
Taking the max is the common-footprint (EWA-style) choice: when the
sampling view is minified along an axis (sigma_i < 1, e.g. cos(62deg)
foreshortening) the coarser sampling pixel governs both sides; when
magnified, the template pixel governs.  The area sample is the average
of the bilinear interpolant over that SVD-aligned rectangle,
approximated by a tensor midpoint rule whose subcells are at most
0.5 sampling pixels wide along each axis (n_i = ceil(2*h_i/0.5);
0.5 px is half the sampling grid spacing, so no bilinear kink can be
skipped unsampled).  Identity J gives the 2x2 midpoint average over
the unit pixel square; constants and ramps are preserved exactly by
symmetry.  A sample is valid iff every quadrature point is in bounds
(the direct extension of W46's all-points-valid rule); views whose
extreme quadrature corners cannot simultaneously lie in the image
(footprint extent exceeding the image diagonal/area) are invalid
without enumeration -- a geometric degeneracy guard, not a tuning
parameter.  The same rule, with J replaced by the reverse warp
Jacobian, is applied in the reverse cycle search; the reverse
template is therefore evaluated per source view (its common footprint
depends on that view's Jacobian), which is the symmetric statement of
the forward construction.

Protocol (frozen in PREREGISTRATION.json before prospective scoring):
analytic sampler/matcher checks first (pre-freeze); then Stage A, a
fresh disjoint (seed 49049) high-angle paired fixture scoring the SAME
rendered pixels with baseline W46 and with the candidate; Stage A must
pass every frozen gate or the diagnostic STOPs.  Only on a Stage A
pass does Stage B run: candidate-only scoring of the retained W46 LOO
controls construction and the W47 synthetic cohort, compared against
the STORED W46 baseline records (no baseline rerun, no blind data).

No blind rows are opened (W47 pairs.jsonl is never read; only the two
allowlisted controls_pairs.jsonl files), no retained pair is rescored
except the preregistered Stage B candidate-only controls, and there
are no matcher/threshold/gate changes, no reconstruction, no
production edits, no W5/real/reserved inputs, no GPU/downloads/
installs/deletes/commits.  Outputs only under the W49 evidence dir.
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

SCHEMA = "arcmesh-w49-area-filter-v1"
REPO = Path(__file__).resolve().parents[1]
DEFAULT_OUT = Path("D:/ARCMesh/W49-area-filter-20261212")

PATCH_RADIUS = w46.PATCH_RADIUS
SEARCH_R = w46.SEARCH_R
RECIP_R = w46.RECIP_R
FLAT_EPS = w46.FLAT_EPS
COST_MEDIAN_MAX = w46.COST_MEDIAN_MAX
COST_PER_VIEW_MAX = w46.COST_PER_VIEW_MAX
MIN_VIEWS = w46.MIN_VIEWS
MIN_AGREE_VIEWS = w46.MIN_AGREE_VIEWS
UNIQUENESS_MARGIN = w46.UNIQUENESS_MARGIN
EXCLUSION_PX = w46.EXCLUSION_PX
RECIP_TOL_PX = w46.RECIP_TOL_PX
RECIP_COST_MAX = w46.RECIP_COST_MAX
RECIP_MIN_VIEWS = w46.RECIP_MIN_VIEWS
RECIP_MIN_FRACTION = w46.RECIP_MIN_FRACTION
LOC_TOL_PX = w46.LOC_TOL_PX

SEED_STAGE_A = 49049
N_GEOMS_STAGE_A = 24
ANGLE_LEVEL_STAGE_A = 2            # w47.ANGLE_OFFSETS_DEG[2] = 62 deg design
TEXTURE_KINDS = ("unique", "periodic")
TEXTURE_FREQS = ("smooth", "fine")
PHASES_FRESH = w48.PHASES_FRESH    # {"int": 0.05, "half": 0.50}
SUBCELL_PX = 0.5                   # quadrature subcell size (sampling px)
POINTS_BUDGET = 1_000_000          # bilinear points per chunk (memory bound)

CODE_FILES = ["tools/w49_area_filter.py", "tests/tools/test_w49_area_filter.py",
              "tools/w48_attribution.py", "tools/w47_repeat_validity.py",
              "tools/w46_warped_correspondence.py",
              "tools/w45_corrected_correspondence.py",
              "tools/w44_guided_completion.py", "tools/w43_range_source_audit.py"]

BASELINE_UNIQUENESS_CORRECT_N = 273   # W48 retained attribution (stored W46)
BASELINE_ACCEPTED_CORRECT_N = 1306
BASELINE_ACCEPTED_WRONG_N = 25


class W49Refusal(RuntimeError):
    pass


def _f(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _sha256(path):
    return w44.sha256_file(Path(path))


# ---------------------------------------------------------------------------
# Footprint quadrature (derived in the module docstring; frozen).
# ---------------------------------------------------------------------------

def fit_jacobian(offs, disp):
    """Column-convention Jacobian J with disp_col ~= J @ off_col."""
    A, *_rest = np.linalg.lstsq(np.asarray(offs, dtype=float),
                                np.asarray(disp, dtype=float), rcond=None)
    return np.asarray(A, dtype=float).T


def footprint_quad(J, role, image_shape=None):
    """Common-footprint midpoint quadrature for one view.

    role "sample": footprint in the sampling image (basis U).
    role "template": footprint in the template image (basis V).
    Returns dict with offsets/extreme_offsets (Nx2), basis (2x2, columns
    are the rectangle axes), halfwidths (2,), ns (tuple), sigma (2,),
    n_points, degenerate (True only when the extreme corners cannot
    simultaneously lie in an image of the given shape, so every sample
    is invalid and offsets are truncated to the extreme corners).
    """
    J = np.asarray(J, dtype=float)
    U, sigma, Vt = np.linalg.svd(J)
    V = Vt.T
    support_samp = 0.5 * (np.abs(U[0, :]) + np.abs(U[1, :]))
    if role == "sample":
        basis = U
        half = np.maximum(0.5 * sigma, support_samp)
    elif role == "template":
        basis = V
        support_tmpl = 0.5 * (np.abs(V[0, :]) + np.abs(V[1, :]))
        mapped = np.where(sigma > 1e-12, support_samp / np.where(sigma > 1e-12, sigma, 1.0),
                          support_tmpl)
        half = np.maximum(support_tmpl, mapped)
    else:
        raise ValueError(role)
    ns = tuple(max(1, int(math.ceil((2.0 * float(h)) / SUBCELL_PX - 1e-12)))
               for h in half)
    extreme_half = np.array([float(half[i]) * (1.0 - 1.0 / ns[i]) for i in range(2)])
    extreme_deltas = np.array([[sx * extreme_half[0], sy * extreme_half[1]]
                               for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)])
    extreme_offsets = extreme_deltas @ basis.T
    degenerate = False
    if image_shape is not None:
        Himg, Wimg = int(image_shape[0]), int(image_shape[1])
        diag = math.hypot(max(Wimg - 1, 0), max(Himg - 1, 0))
        area = float(max(Wimg - 1, 0) * max(Himg - 1, 0))
        if (2.0 * float(extreme_half[0]) > diag or 2.0 * float(extreme_half[1]) > diag
                or 4.0 * float(extreme_half[0] * extreme_half[1]) > area):
            degenerate = True
    if degenerate:
        offsets = extreme_offsets.copy()
    else:
        grids = []
        for i in range(2):
            h = float(half[i]); n = ns[i]
            grids.append(-h + (np.arange(n, dtype=float) + 0.5) * (2.0 * h / n))
        d1, d2 = np.meshgrid(grids[0], grids[1], indexing="ij")
        deltas = np.stack([d1.ravel(), d2.ravel()], axis=1)
        offsets = deltas @ basis.T
    return {"offsets": offsets, "extreme_offsets": extreme_offsets,
            "basis": basis, "halfwidths": np.asarray(half, dtype=float),
            "ns": ns, "sigma": np.asarray(sigma, dtype=float),
            "n_points": int(len(offsets)), "degenerate": bool(degenerate),
            "role": role}


def area_sample_many(lum, base_pos, quad, extreme_offsets=None):
    """Area-filtered samples at base_pos (Nx2) under quadrature `quad`.

    Returns (values (N,), valid (N,), points_evaluated int).  A sample
    is valid iff every quadrature point is in bounds (W46's rule
    extended to the quadrature set).  Extreme-corner pre-checking
    skips the full quadrature for samples that cannot be valid.
    """
    base = np.asarray(base_pos, dtype=float).reshape(-1, 2)
    offsets = np.asarray(quad["offsets"], dtype=float)
    extremes = np.asarray(
        quad["extreme_offsets"] if extreme_offsets is None else extreme_offsets,
        dtype=float)
    n = len(base)
    vals = np.zeros(n, dtype=float)
    valid = np.zeros(n, dtype=bool)
    if n == 0:
        return vals, valid, 0
    q = max(1, len(offsets))
    chunk_n = max(1, POINTS_BUDGET // q)
    points = 0
    for start in range(0, n, chunk_n):
        chunk = base[start:start + chunk_n]
        m = len(chunk)
        ext_pos = (chunk[:, None, :] + extremes[None, :, :]).reshape(-1, 2)
        _ev, eok = w44.bilinear_sample_many(lum, ext_pos[:, 0], ext_pos[:, 1])
        points += int(len(ext_pos))
        emask = eok.reshape(m, len(extremes)).all(axis=1)
        if not bool(emask.any()):
            continue
        sub = chunk[emask]
        pos = (sub[:, None, :] + offsets[None, :, :]).reshape(-1, 2)
        sampled, sok = w44.bilinear_sample_many(lum, pos[:, 0], pos[:, 1])
        points += int(len(pos))
        sok_all = sok.reshape(len(sub), q).all(axis=1)
        means = sampled.reshape(len(sub), q).mean(axis=1)
        idx = np.where(emask)[0]
        out_vals = np.zeros(len(sub), dtype=float)
        out_vals[sok_all] = means[sok_all]
        vals[start + idx] = out_vals
        valid[start + idx] = sok_all
    return vals, valid, int(points)


def sample_template_area(lum, centre_uv, J, patch_radius=PATCH_RADIUS):
    """Fixed template with common-footprint area values (one view)."""
    offs = w45.patch_offsets(patch_radius)
    quad = footprint_quad(J, "template", image_shape=lum.shape)
    base = np.asarray(centre_uv, dtype=float)[None, :] + offs
    vals, valid, points = area_sample_many(lum, base, quad)
    var = float(np.var(vals)) if vals.size else 0.0
    return vals, bool(np.all(valid)), var, quad, points


def _quad_info_json(sample_quad, template_quad):
    return {
        "sigma": [_f(sample_quad["sigma"][0]), _f(sample_quad["sigma"][1])],
        "ns_sample": [int(v) for v in sample_quad["ns"]],
        "ns_template": [int(v) for v in template_quad["ns"]],
        "halfwidths_sample": [_f(v) for v in sample_quad["halfwidths"]],
        "halfwidths_template": [_f(v) for v in template_quad["halfwidths"]],
        "quad_sample_points": int(sample_quad["n_points"]),
        "quad_template_points": int(template_quad["n_points"]),
        "degenerate": bool(sample_quad["degenerate"] or template_quad["degenerate"]),
    }


# ---------------------------------------------------------------------------
# Candidate forward surface / reverse cycle / pair evaluation.
# Mirrors w46.forward_surface_warped / reverse_cycle_search_warped /
# evaluate_pair_warped exactly, with ONLY the sampling operator changed.
# ---------------------------------------------------------------------------

def forward_surface_area(P_pred, target_entry, source_entries, plane_normal,
                         patch_radius=PATCH_RADIUS, search_r=SEARCH_R,
                         centre_override=None):
    t_cam = target_entry["cam"]
    t_lum = target_entry["lum"]
    P = np.asarray(P_pred, dtype=float)
    n = w46._unit_normal(plane_normal) if plane_normal is not None else None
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
    points_evaluated = 0
    baseline_points = 0
    for entry in source_entries:
        uv = entry.get("uv")
        info = {"view": int(entry["view"]), "valid": False}
        ang = w46._viewing_angle_deg(P, entry["cam"], t_cam)
        if ang is not None:
            angles.append(ang)
        if uv is None:
            templates.append(info); per_view.append(np.full(len(offsets), np.nan))
            continue
        disp, disp_ok, centre_mapped = w46.displacements_between(
            entry["cam"], uv, t_cam, P, n, patch_radius)
        info.update({"disp_ok": bool(np.all(disp_ok))})
        if centre_mapped is not None:
            info["mapped_centre"] = [_f(centre_mapped[0]), _f(centre_mapped[1])]
            mapped_offsets.append(float(math.hypot(
                centre_mapped[0] - float(u0[0]), centre_mapped[1] - float(v0[0]))))
        J = fit_jacobian(offs, disp) if bool(np.all(disp_ok)) else np.eye(2)
        vals, ok, var, tquad, tpoints = sample_template_area(
            entry["lum"], uv, J, patch_radius)
        points_evaluated += int(tpoints)
        baseline_points += int(len(offs))
        info.update({"ok_sample": bool(ok), "var": _f(var)})
        if ok and var >= FLAT_EPS and bool(np.all(disp_ok)):
            info["valid"] = True
            squad = footprint_quad(J, "sample", image_shape=t_lum.shape)
            info["filter"] = _quad_info_json(squad, tquad)
            base_pos = (centres[:, None, :] + disp[None, :, :]).reshape(-1, 2)
            sampled, sok, cpoints = area_sample_many(t_lum, base_pos, squad)
            points_evaluated += int(cpoints)
            baseline_points += int(len(base_pos))
            patches = sampled.reshape(len(offsets), -1)
            row_ok = sok.reshape(len(offsets), -1).all(axis=1)
            costs = w45.zncc_costs_vs_template(patches, vals)
            costs = np.where(row_ok, costs, np.nan)
            dev = disp - offs
            devs.append(dev)
            sv = w46._affine_singular_values(offs, disp)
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
                "warp_diagnostics": warp_diag,
                "filter_cost": {"points_evaluated": int(points_evaluated),
                                "baseline_points": int(baseline_points)}})
    return out


def reverse_cycle_search_area(selected_centre_sub, target_entry, source_entries,
                              P_pred, plane_normal,
                              patch_radius=PATCH_RADIUS, recip_r=RECIP_R):
    """W46 reverse cycle with area sampling; template per source view."""
    n = w46._unit_normal(plane_normal) if plane_normal is not None else None
    out = {"ok": False, "template_ok": False, "template_var": None,
           "views": {}, "n_evaluated": 0, "n_pass": 0, "pass_fraction": None,
           "filter_cost": {"points_evaluated": 0, "baseline_points": 0}}
    if n is None:
        return out
    P = np.asarray(P_pred, dtype=float)
    template_vars = []
    any_template_ok = False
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
        disp, disp_ok, centre_mapped = w46.displacements_between(
            target_entry["cam"], selected_centre_sub, entry["cam"], P, n,
            patch_radius)
        if centre_mapped is None or not bool(np.all(disp_ok)):
            rec["reason"] = "plane_invalid"
            continue
        J = fit_jacobian(w45.patch_offsets(patch_radius), disp)
        tvals, tok, tvar, tquad, tpoints = sample_template_area(
            target_entry["lum"], selected_centre_sub, J, patch_radius)
        out["filter_cost"]["points_evaluated"] += int(tpoints)
        out["filter_cost"]["baseline_points"] += int(len(tvals))
        template_vars.append(float(tvar))
        rec["template_ok"] = bool(tok and tvar >= FLAT_EPS)
        rec["template_var"] = _f(tvar)
        if not rec["template_ok"]:
            rec["reason"] = "template_flat_or_invalid"
            continue
        any_template_ok = True
        squad = footprint_quad(J, "sample", image_shape=entry["lum"].shape)
        rec["filter"] = _quad_info_json(squad, tquad)
        centres = np.stack([c_int[0] + offsets[:, 0],
                            c_int[1] + offsets[:, 1]], axis=1).astype(float)
        base_pos = (centres[:, None, :] + disp[None, :, :]).reshape(-1, 2)
        sampled, sok, cpoints = area_sample_many(entry["lum"], base_pos, squad)
        out["filter_cost"]["points_evaluated"] += int(cpoints)
        out["filter_cost"]["baseline_points"] += int(len(base_pos))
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
    out["template_ok"] = bool(any_template_ok)
    if template_vars:
        out["template_var"] = _f(float(np.median(template_vars)))
    if out["n_evaluated"]:
        out["pass_fraction"] = out["n_pass"] / float(out["n_evaluated"])
    out["ok"] = bool(out["n_pass"] >= RECIP_MIN_VIEWS
                     and out["pass_fraction"] is not None
                     and out["pass_fraction"] >= RECIP_MIN_FRACTION)
    return out


def evaluate_pair_area(P_pred, target_entry, source_entries, plane_normal,
                       plane_diag=None, patch_radius=PATCH_RADIUS,
                       search_r=SEARCH_R, centre_override=None, point_id=None):
    """W46 pair evaluation with ONLY the sampling operator changed."""
    n = w46._unit_normal(plane_normal) if plane_normal is not None else None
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
    surf = forward_surface_area(P_pred, target_entry, source_entries, n,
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
    fwd_cost = dict(surf.get("filter_cost") or {"points_evaluated": 0, "baseline_points": 0})
    rec["filter_cost"] = {"forward": fwd_cost,
                          "reverse": {"points_evaluated": 0, "baseline_points": 0},
                          "points_evaluated": int(fwd_cost.get("points_evaluated", 0)),
                          "baseline_points": int(fwd_cost.get("baseline_points", 0))}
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
    recip = reverse_cycle_search_area(winner_sub, target_entry, source_entries,
                                      P_pred, n, patch_radius=patch_radius)
    rec["reciprocal"] = recip
    rev_cost = dict(recip.get("filter_cost") or {"points_evaluated": 0, "baseline_points": 0})
    rec["filter_cost"]["reverse"] = rev_cost
    rec["filter_cost"]["points_evaluated"] = int(
        rec["filter_cost"]["points_evaluated"] + rev_cost.get("points_evaluated", 0))
    rec["filter_cost"]["baseline_points"] = int(
        rec["filter_cost"]["baseline_points"] + rev_cost.get("baseline_points", 0))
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
# Analytic controls (pre-freeze; no preregistration check by design).
# ---------------------------------------------------------------------------

def _sine_field(us, vs, freq):
    return 0.5 + 0.40 * np.sin(2.0 * math.pi * (freq[0] * np.asarray(us, dtype=float)
                                                + freq[1] * np.asarray(vs, dtype=float)) + 0.7)


def sinusoid_phase_case_errors(J, role, freq, delta, positions, size=128):
    """Cross-grid phase disagreement for a continuous sinusoid.

    Image A samples the field on an integer grid; image B samples the
    SAME field on a grid shifted by fractional phase `delta`.  At a
    common continuous position, a matcher comparing the two views sees
    the disagreement between the two grids' samples.  This is the
    matcher-relevant alias property (point/area samples are compared
    between views, never against the continuous field): area filtering
    should shrink the cross-grid disagreement at fractional phase.
    """
    xs = np.arange(size, dtype=float)
    uu, vv = np.meshgrid(xs, xs)  # uu[y,x]=x, vv[y,x]=y
    lum_a = _sine_field(uu, vv, freq)
    lum_b = _sine_field(uu + float(delta[0]), vv + float(delta[1]), freq)
    quad = footprint_quad(J, role, image_shape=lum_a.shape)
    pos = np.asarray(positions, dtype=float)
    pos_b = pos - np.asarray(delta, dtype=float)[None, :]
    pa, _ = w44.bilinear_sample_many(lum_a, pos[:, 0], pos[:, 1])
    pb, _ = w44.bilinear_sample_many(lum_b, pos_b[:, 0], pos_b[:, 1])
    aa, va, _ = area_sample_many(lum_a, pos, quad)
    ab, vb, _ = area_sample_many(lum_b, pos_b, quad)
    both = va & vb
    point_dis = pa - pb
    area_dis = (aa - ab)[both]
    return {
        "role": role, "freq_cycles_per_px": [float(freq[0]), float(freq[1])],
        "phase_delta": [float(delta[0]), float(delta[1])],
        "sigma": [_f(v) for v in quad["sigma"]],
        "halfwidths": [_f(v) for v in quad["halfwidths"]],
        "ns": [int(v) for v in quad["ns"]],
        "n_positions": int(len(pos)),
        "point_rms_disagreement": _f(float(np.sqrt(np.mean(point_dis ** 2)))),
        "area_rms_disagreement": _f(float(np.sqrt(np.mean(area_dis ** 2)))),
        "area_better_rms": bool(np.sqrt(np.mean(area_dis ** 2))
                                < np.sqrt(np.mean(point_dis ** 2))),
    }


def run_analytic(out_dir):
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    results = {}
    # 1) Identity displacement (geometry, as in W48 analytic).
    assign = w48.fresh_assignments()[0]
    geo = w47._geometry(assign)
    offs = w45.patch_offsets(PATCH_RADIUS)
    uv = w47._proj(geo["tgt_cam"], geo["P"])
    disp, ok, cm = w46.displacements_between(geo["tgt_cam"], uv, geo["tgt_cam"],
                                             geo["P"], geo["normal"], PATCH_RADIUS)
    results["identity_displacement_max_err_px"] = _f(
        float(np.max(np.linalg.norm(disp - offs, axis=1)))) if ok.all() and cm is not None else None
    # 2) Constant / ramp exactness of the area sampler.
    size = 64
    yy, xx = np.mgrid[0:size, 0:size].astype(float)
    const_lum = np.full((size, size), 0.37)
    pos = np.array([[20.3, 21.7], [32.5, 32.5], [40.1, 25.9]])
    for tag, J in (("identity", np.eye(2)),
                   ("rotated_minified", _rot(30.0) @ np.diag([1.0, 0.47]))):
        for role in ("sample", "template"):
            quad = footprint_quad(J, role, image_shape=const_lum.shape)
            vals, valid, _p = area_sample_many(const_lum, pos, quad)
            results[f"constant_{tag}_{role}_max_err"] = _f(
                float(np.max(np.abs(vals - 0.37)))) if bool(valid.all()) else None
    ramp_lum = 0.30 + 0.004 * xx - 0.003 * yy
    for tag, J in (("identity", np.eye(2)),
                   ("rotated_minified", _rot(30.0) @ np.diag([1.0, 0.47]))):
        for role in ("sample", "template"):
            quad = footprint_quad(J, role, image_shape=ramp_lum.shape)
            vals, valid, _p = area_sample_many(ramp_lum, pos, quad)
            truth = 0.30 + 0.004 * pos[:, 0] - 0.003 * pos[:, 1]
            results[f"ramp_{tag}_{role}_max_err"] = _f(
                float(np.max(np.abs(vals - truth)))) if bool(valid.all()) else None
    # 3) Sinusoid cross-grid phase disagreement: identity footprint,
    #    fractional (half) phase, rotated minification (sample/template).
    centre = 64.0
    positions = np.array([[centre + dx, centre + dy]
                          for dx in np.linspace(-3.0, 3.0, 13)
                          for dy in np.linspace(-3.0, 3.0, 13)])
    results["sinusoid_phase_identity_sample"] = sinusoid_phase_case_errors(
        np.eye(2), "sample", (0.32, 0.21), (0.5, 0.5), positions)
    Jrot = _rot(30.0) @ np.diag([1.0, 0.47])
    results["sinusoid_phase_rotated_minified_sample"] = sinusoid_phase_case_errors(
        Jrot, "sample", (0.32, 0.21), (0.5, 0.5), positions)
    results["sinusoid_phase_rotated_minified_template"] = sinusoid_phase_case_errors(
        Jrot, "template", (0.32, 0.21), (0.37, 0.68), positions)
    # 4) Matcher cycle / alias / flat / shuffled on one W48 fixture case.
    results["matcher_fixture"] = _analytic_matcher_fixture()
    payload = {"schema": SCHEMA, "stage": "analytic_pre_freeze",
               "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "results": results,
               "timings_s": {"total_s": time.perf_counter() - t0}}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "analytic.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8")
    return payload


def _rot(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def _analytic_matcher_fixture():
    assign = w48.fresh_assignments()[0]
    geo = w47._geometry(assign)
    out = {}
    for tex_kind in ("unique", "periodic"):
        rng = np.random.default_rng(np.random.SeedSequence([w48.SEED, 777]))
        fn = w48.make_fresh_texture(tex_kind, "smooth", rng, geo["period"])
        case_like = {"geo": geo, "texture_fn": fn}
        src_lums = [w47._render_plane(c, case_like) for c in geo["src_cams"]]
        tgt_base = w47._render_plane(geo["tgt_cam"], case_like)
        src_entries = [{"view": 2 + j, "cam": cam, "lum": src_lums[j],
                        "uv": w47._proj(cam, geo["P"])}
                       for j, cam in enumerate(geo["src_cams"])]
        P = geo["P"]; n_exact = geo["normal"]

        def score(tgt_lum, srcs, method):
            tgt = {"view": 1, "cam": geo["tgt_cam"], "lum": tgt_lum, "uv": None}
            if method == "baseline":
                rec = w46.evaluate_pair_warped(P, tgt, srcs, n_exact)
            else:
                rec = evaluate_pair_area(P, tgt, srcs, n_exact)
            loc = w48.winner_localized(rec, geo["true_uv"])
            cls = w48.classify_failure(rec, loc)
            return {"category": cls["category"], "credible": bool(rec.get("credible")),
                    "winner_localized": loc,
                    "dist_to_true_px": _f(math.hypot(rec["best_centre_subpixel"][0] - geo["true_uv"][0],
                                                     rec["best_centre_subpixel"][1] - geo["true_uv"][1]))
                    if rec.get("best_centre_subpixel") else None,
                    "dist_to_twin_px": _f(math.hypot(rec["best_centre_subpixel"][0] - geo["twin_uv"][0],
                                                     rec["best_centre_subpixel"][1] - geo["twin_uv"][1]))
                    if rec.get("best_centre_subpixel") and geo["twin_uv"] else None}

        shifted_srcs = []
        for e in src_entries:
            e2 = dict(e); e2["uv"] = (e["uv"][0] + 30.0, e["uv"][1] + 20.0)
            shifted_srcs.append(e2)
        for method in ("baseline", "candidate"):
            out[f"{tex_kind}_{method}_unique_or_periodic_true"] = score(tgt_base, src_entries, method)
            out[f"{tex_kind}_{method}_flat_target"] = score(
                np.full_like(tgt_base, 0.5), src_entries, method)
            out[f"{tex_kind}_{method}_shuffled_wrong_templates"] = score(
                tgt_base, shifted_srcs, method)
    return out


# ---------------------------------------------------------------------------
# Preregistration (fail-closed).
# ---------------------------------------------------------------------------

def _code_sha256():
    return {rel: _sha256(REPO / rel) for rel in CODE_FILES}


def _check_hashes(expected):
    for rel, exp in expected.items():
        p = REPO / rel
        if not p.exists() or _sha256(p) != exp:
            raise W49Refusal(f"frozen-code hash mismatch for {rel}; refused fail-closed")


def check_preregistration(out_dir):
    path = Path(out_dir) / "PREREGISTRATION.json"
    if not path.exists():
        raise W49Refusal("PREREGISTRATION.json missing; refused fail-closed")
    prereg = json.loads(path.read_text(encoding="utf-8"))
    _check_hashes(prereg["code_sha256"])
    return prereg


def prereg_payload():
    retained_hashes = {}
    for tag, p in w48.RETAINED_PATHS.items():
        pp = w48.assert_retained_path(p)
        retained_hashes[tag] = _sha256(pp)
    return {
        "schema": SCHEMA, "stage": "preregistration",
        "task": ("W49 evaluation-only fast diagnostic of ONE change: footprint-aware "
                 "area-filtered sampling of anchored warped patches (forward and "
                 "reverse, templates included) in the frozen W46 warped matcher. "
                 "Derived from W48 next step; blind data never touched."),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "frozen_before": ("analytic sign-off excepted (pre-freeze sampler checks), "
                          "any Stage A rendering/scoring and any Stage B candidate "
                          "scoring; signed once, never overwritten"),
        "code_sha256": _code_sha256(),
        "retained_controls_sha256": retained_hashes,
        "retained_allowlist": [str(p) for p in w48.RETAINED_PATHS.values()],
        "forbidden": ["opening W47 blind pairs.jsonl or any blind row",
                      "rescoring retained pairs except preregistered Stage B candidate-only controls",
                      "matcher/search/threshold/gate changes beyond the single sampling change",
                      "parameter sweeps or retries after Stage A/B scoring",
                      "W5/real/reserved inputs", "reconstruction/production edits/AGENTS.md edits",
                      "GPU/downloads/installs/deletes/commits/pushes"],
        "method": {
            "change": "area-filtered (common-footprint midpoint quadrature) sampling "
                      "in place of single-point bilinear for: forward fixed templates, "
                      "forward warped candidate patches, reverse fixed template "
                      "(per source view), reverse warped candidate patches",
            "derivation": "J = least-squares plane-warp Jacobian per view (W46 disp fit); "
                          "SVD J=U diag(sigma) V^T; common footprint halfwidths "
                          "h_samp=max(sigma_i/2, pixel support along U_i), "
                          "h_tmpl=max(pixel support along V_i, sampling-pixel support "
                          "along U_i / sigma_i); tensor midpoint rule, subcells "
                          "<=0.5 sampling px (n_i=ceil(2 h_i/0.5)); validity = all "
                          "quadrature points in bounds; geometric degeneracy guard "
                          "only when extreme corners cannot fit the image",
            "unchanged": "W46 forward/reverse logic, +-8px search, +-8px recip search, "
                         "patch radius 2, median surface, parabolic refinement, all "
                         "thresholds/gates (cost 0.50/0.60, uniqueness 0.05 excl 3px, "
                         "recip 3px/0.60/2 views/0.5, geometric 2px/3px), plane "
                         "estimation, geometric inputs; no truth in any sampler",
            "quadrature_parameters": {"subcell_px": SUBCELL_PX,
                                      "note": "0.5 = half sampling spacing; identity J "
                                              "gives 2x2 midpoint over the pixel square"},
        },
        "stage_a": {
            "seed": SEED_STAGE_A,
            "design": "24 fresh geometries, angle_level=2 (62 deg design) only; "
                      "texture {unique, periodic} x freq {smooth, fine} x phase "
                      "{int 0.05, half 0.50}; exact plane; target brightness from "
                      "W47 BRIGHTNESS balanced 8 geometries per level; same rendered "
                      "pixels scored baseline W46 and candidate (paired)",
            "expected_denominators_before_eligibility": {
                "main_per_cell_unique_or_periodic_each": 24,
                "unique_fine_half_primary": 24,
                "unique_pooled": 96, "periodic_pooled": 96,
                "negative_shuffled_fine_half_unique": 24,
                "negative_flat_fine_half_unique": 24},
            "eligibility": "geometry-only, pre-scoring, identical for both methods: "
                           "true/twin projections valid, twin distance in [4.5,7.5]px, "
                           "centres >=12px from border, source projections valid, "
                           "plane footprint (true and twin) inside image by >=1px; "
                           "exclusions counted and reported, never rescored",
            "negatives": "periodic main cases (any credible = false accept, ambiguous "
                         "repeat rule); shuffled wrong-point templates on unique "
                         "fine/half pixels (any credible = false); flat target on "
                         "unique fine/half pixels (any credible = false)",
            "gates": {
                "primary_credible_correct_fraction_ge": 0.50,
                "primary_denominator_ge": 12,
                "primary_strict_improvement_over_baseline": True,
                "no_net_unique_accepted_correct_loss_pooled": True,
                "false_accept_per_negative_type_le": 0.10},
            "cost_reporting": "paired score times baseline vs candidate and candidate "
                              "bilinear points evaluated vs baseline-equivalent points",
            "stop_rule": "any Stage A gate fails -> STOP; Stage B is refused fail-closed",
        },
        "stage_b": {
            "runs_only_if": "Stage A all gates pass (stage_a_summary.json verified)",
            "design": "candidate-only: (i) W46 retained LOO controls construction "
                      "(positives denominator + all negative kinds incl shuffled, "
                      "via w46.run_controls with only the sampler substituted "
                      "in-process) vs stored W46 baseline records (273 correct-"
                      "localised uniqueness losses, 1306 accepted-correct, 25 "
                      "accepted-wrong from W48/W46 stored files); (ii) W47 synthetic "
                      "cohort candidate scoring (all kinds, frozen plan and "
                      "prerequisites), mechanically periodic repeats replace the "
                      "defective W46 axis-aligned plant for the repeat gate",
            "gates": {
                "uniqueness_correct_relative_reduction_ge": 0.20,
                "baseline_273_conversions_to_wrong_winners": 0,
                "baseline_273_conversions_to_other_rejection_gates": 0,
                "net_accepted_correct_improvement_strict": True,
                "accepted_wrong_increase": 0,
                "w46_localized_fraction_ge": 0.70,
                "w46_credible_localized_fraction_ge": 0.50,
                "shuffled_discrimination_ge": 0.30,
                "false_accept_per_kind_le": 0.10,
                "false_accept_kinds": "W46 wrong/shifted/occluded_dense/occluded_"
                                      "inmemory/shuffled (any credible); W47 "
                                      "repeat_exact/repeat_realistic/shuffled_wrong "
                                      "(any credible), distractor_close/unique "
                                      "(credible and not localised at true)"},
            "sensitivity": "W46 repeated_pattern (defective plant) candidate fraction "
                           "reported but excluded from the repeat gate; transition "
                           "matrix, margins of remaining uniqueness losses, strata",
        },
        "commands": [
            "python -m pytest tests/tools/test_w49_area_filter.py -q",
            "python tools/w49_area_filter.py --mode analytic --out D:/ARCMesh/W49-area-filter-20261212",
            "python tools/w49_area_filter.py --mode preregister --out D:/ARCMesh/W49-area-filter-20261212",
            "python tools/w49_area_filter.py --mode stage-a --out D:/ARCMesh/W49-area-filter-20261212",
            "python tools/w49_area_filter.py --mode stage-b --out D:/ARCMesh/W49-area-filter-20261212",
            "python tools/w49_area_filter.py --mode report --out D:/ARCMesh/W49-area-filter-20261212",
        ],
    }


def write_preregistration(out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "PREREGISTRATION.json"
    if path.exists():
        raise W49Refusal("PREREGISTRATION.json already exists; a freeze is never overwritten")
    payload = prereg_payload()
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8")
    return payload


# ---------------------------------------------------------------------------
# Stage A: fresh disjoint paired fixture.
# ---------------------------------------------------------------------------

def stage_a_assignments():
    rng = np.random.default_rng(np.random.SeedSequence([SEED_STAGE_A, 1]))
    out = []
    for gi in range(N_GEOMS_STAGE_A):
        out.append({
            "case_index": gi, "angle_level": int(ANGLE_LEVEL_STAGE_A),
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


def _stage_a_eligible(geo, src_entries):
    reasons = []
    true_uv, twin_uv = geo["true_uv"], geo["twin_uv"]
    if true_uv is None or twin_uv is None:
        return False, ["true_or_twin_projection_invalid"], {}
    twin_dist = float(math.hypot(twin_uv[0] - true_uv[0], twin_uv[1] - true_uv[1]))
    if not (4.5 <= twin_dist <= 7.5):
        reasons.append("twin_distance_outside_4.5_7.5px")
    side = SEARCH_R + PATCH_RADIUS + 2
    W = H = w47.W_IMG
    for label, uv in (("true", true_uv), ("twin", twin_uv)):
        if not (side <= uv[0] <= W - 1 - side and side <= uv[1] <= H - 1 - side):
            reasons.append(f"{label}_centre_too_close_to_border")
    if any(e["uv"] is None for e in src_entries):
        reasons.append("source_projection_invalid")
    for e in src_entries:
        if e["uv"] is None:
            continue
        disp, disp_ok, _cm = w46.displacements_between(
            e["cam"], e["uv"], geo["tgt_cam"], geo["P"], geo["normal"], PATCH_RADIUS)
        if not bool(np.all(disp_ok)):
            reasons.append("source_warp_invalid")
            continue
        for base_uv in (true_uv, twin_uv):
            arr = np.asarray(base_uv)[None, :] + disp
            if not (np.all(arr[:, 0] >= 1.0) and np.all(arr[:, 0] <= W - 2.0)
                    and np.all(arr[:, 1] >= 1.0) and np.all(arr[:, 1] <= H - 2.0)):
                reasons.append("footprint_out_of_image")
    metrics = {"twin_distance_px": _f(twin_dist),
               "true_uv": [_f(true_uv[0]), _f(true_uv[1])],
               "twin_uv": [_f(twin_uv[0]), _f(twin_uv[1])]}
    return (len(reasons) == 0), reasons, metrics


def _stage_a_record(method, case_type, meta, rec, geo, score_time_s):
    winner = rec.get("best_centre_subpixel")
    dt = dw = None
    if winner is not None:
        dt = _f(math.hypot(winner[0] - geo["true_uv"][0], winner[1] - geo["true_uv"][1]))
        dw = _f(math.hypot(winner[0] - geo["twin_uv"][0], winner[1] - geo["twin_uv"][1])) \
            if geo["twin_uv"] is not None else None
    loc = None if dt is None else bool(dt <= LOC_TOL_PX)
    cls = w48.classify_failure(rec, loc)
    recip = rec.get("reciprocal") or {}
    quad_sample_pts, quad_tmpl_pts = [], []
    for t in rec.get("templates") or []:
        filt = t.get("filter") or {}
        if filt.get("quad_sample_points") is not None:
            quad_sample_pts.append(int(filt["quad_sample_points"]))
            quad_tmpl_pts.append(int(filt["quad_template_points"]))
    fc = rec.get("filter_cost") or {}
    return {
        **meta, "case_type": case_type, "method": method,
        "category": cls["category"], "winner_localized": loc,
        "credible": cls["credible"], "credible_correct": bool(cls["category"] == "accepted_correct"),
        "failure_category": cls["failure_category"],
        "dist_to_true_px": dt, "dist_to_twin_px": dw,
        "at_twin": bool(dw is not None and dw <= LOC_TOL_PX and (dt is None or dt > LOC_TOL_PX)),
        "best_cost_median": rec.get("best_cost_median"),
        "second_cost": rec.get("second_cost"),
        "uniqueness_margin": rec.get("uniqueness_margin"),
        "n_valid_templates": rec.get("n_valid_templates"),
        "reciprocal_evaluated": cls["reciprocal_evaluated"],
        "recip_pass_fraction": recip.get("pass_fraction"),
        "recip_n_pass": recip.get("n_pass"),
        "recip_n_evaluated": recip.get("n_evaluated"),
        "geometric_evaluated": cls["geometric_evaluated"],
        "angle_median_deg": (rec.get("warp_diagnostics") or {}).get("angle_median_deg"),
        "scale_sv_min_median": (rec.get("warp_diagnostics") or {}).get("scale_sv_min_median"),
        "scale_sv_max_median": (rec.get("warp_diagnostics") or {}).get("scale_sv_max_median"),
        "quad_sample_points_median_over_views": _f(float(np.median(quad_sample_pts))) if quad_sample_pts else None,
        "quad_template_points_median_over_views": _f(float(np.median(quad_tmpl_pts))) if quad_tmpl_pts else None,
        "filter_points_evaluated": (int(fc.get("points_evaluated", 0))
                                    if method == "candidate" else None),
        "baseline_equivalent_points": (int(fc.get("baseline_points", 0))
                                       if method == "candidate" else None),
        "score_time_s": _f(score_time_s),
    }


def _frac(n, d):
    return {"n": int(n), "denominator": int(d), "fraction": _f(n / d) if d else None}


def _cell_summary(rows):
    return {
        "denominator": len(rows),
        "credible_correct": _frac(sum(1 for r in rows if r["credible_correct"]), len(rows)),
        "localized": _frac(sum(1 for r in rows if r["winner_localized"] is True), len(rows)),
        "credible_any": _frac(sum(1 for r in rows if r["credible"]), len(rows)),
        "accepted_wrong": _frac(sum(1 for r in rows if r["category"] == "accepted_wrong"), len(rows)),
        "categories": dict(sorted(collections.Counter(r["category"] for r in rows).items())),
    }


def summarise_stage_a(records):
    cells = {}
    for method in ("baseline", "candidate"):
        for tk in TEXTURE_KINDS:
            for freq in TEXTURE_FREQS:
                for phase in ("int", "half"):
                    rows = [r for r in records if r["method"] == method
                            and r["case_type"] == "main" and r["texture_kind"] == tk
                            and r["texture_freq"] == freq and r["phase"] == phase]
                    cells[f"{method}:{tk}/{freq}/{phase}"] = _cell_summary(rows)
    def main_rows(method, tk):
        return [r for r in records if r["method"] == method and r["case_type"] == "main"
                and r["texture_kind"] == tk]
    # Paired discordants on the primary cell (same pixels, both methods).
    def paired_map(method, pred):
        return {(r["geom_id"], r["texture_kind"], r["texture_freq"], r["phase"]): r
                for r in records if r["method"] == method and r["case_type"] == "main" and pred(r)}
    primary_pred = lambda r: (r["texture_kind"] == "unique" and r["texture_freq"] == "fine"
                              and r["phase"] == "half")
    pb = paired_map("baseline", primary_pred); pc = paired_map("candidate", primary_pred)
    both = cand_only = base_only = neither = 0
    for k in sorted(set(pb) & set(pc)):
        a, b = bool(pc[k]["credible_correct"]), bool(pb[k]["credible_correct"])
        if a and b: both += 1
        elif a: cand_only += 1
        elif b: base_only += 1
        else: neither += 1
    primary_b = cells["baseline:unique/fine/half"]["credible_correct"]
    primary_c = cells["candidate:unique/fine/half"]["credible_correct"]
    pooled_b = sum(1 for r in main_rows("baseline", "unique") if r["credible_correct"])
    pooled_c = sum(1 for r in main_rows("candidate", "unique") if r["credible_correct"])
    pooled_den = len(main_rows("baseline", "unique"))
    def neg_rows(method, case_type):
        return [r for r in records if r["method"] == method and r["case_type"] == case_type]
    periodic_c = [r for r in records if r["method"] == "candidate" and r["case_type"] == "main"
                  and r["texture_kind"] == "periodic"]
    shuffled_c = neg_rows("candidate", "negative_shuffled")
    flat_c = neg_rows("candidate", "negative_flat")
    gates = {
        "primary_candidate_credible_correct_ge_0.50": bool(
            primary_c["fraction"] is not None and primary_c["fraction"] >= 0.50),
        "primary_denominator_ge_12": bool(primary_c["denominator"] >= 12),
        "primary_strict_improvement_over_baseline": bool(primary_c["n"] > primary_b["n"]),
        "no_net_unique_accepted_correct_loss": bool(pooled_c >= pooled_b),
        "periodic_false_accept_le_0.10": bool(
            len(periodic_c) > 0 and (sum(1 for r in periodic_c if r["credible"]) / len(periodic_c)) <= 0.10),
        "shuffled_false_accept_le_0.10": bool(
            len(shuffled_c) > 0 and (sum(1 for r in shuffled_c if r["credible"]) / len(shuffled_c)) <= 0.10),
        "flat_false_accept_le_0.10": bool(
            len(flat_c) > 0 and (sum(1 for r in flat_c if r["credible"]) / len(flat_c)) <= 0.10),
    }
    # Filtering cost (actual paired timings + candidate point counts).
    cost = {}
    for method in ("baseline", "candidate"):
        rows = [r for r in records if r["method"] == method]
        cost[method] = {
            "score_time_s_total": _f(sum(float(r["score_time_s"] or 0.0) for r in rows)),
            "n_scorings": len(rows),
        }
    cand_rows = [r for r in records if r["method"] == "candidate"]
    pts_eval = sum(int(r["filter_points_evaluated"] or 0) for r in cand_rows)
    pts_base = sum(int(r["baseline_equivalent_points"] or 0) for r in cand_rows)
    cost["candidate_points"] = {
        "points_evaluated": int(pts_eval), "baseline_equivalent_points": int(pts_base),
        "ratio": _f(pts_eval / pts_base) if pts_base else None,
        "quad_sample_points_median": _f(float(np.median(
            [r["quad_sample_points_median_over_views"] for r in cand_rows
             if r["quad_sample_points_median_over_views"] is not None]))),
        "quad_template_points_median": _f(float(np.median(
            [r["quad_template_points_median_over_views"] for r in cand_rows
             if r["quad_template_points_median_over_views"] is not None]))),
    }
    if cost["baseline"]["score_time_s_total"] and cost["candidate"]["score_time_s_total"]:
        cost["score_time_ratio_candidate_over_baseline"] = _f(
            cost["candidate"]["score_time_s_total"] / cost["baseline"]["score_time_s_total"])
    return {
        "cells": cells,
        "primary": {"baseline": primary_b, "candidate": primary_c,
                    "paired_discordants": {"matched": len(set(pb) & set(pc)), "both": both,
                                           "candidate_only": cand_only, "baseline_only": base_only,
                                           "neither": neither}},
        "pooled_unique_credible_correct": {
            "baseline": _frac(pooled_b, pooled_den), "candidate": _frac(pooled_c, pooled_den)},
        "negatives_candidate": {
            "periodic_any_credible": _frac(sum(1 for r in periodic_c if r["credible"]), len(periodic_c)),
            "shuffled_any_credible": _frac(sum(1 for r in shuffled_c if r["credible"]), len(shuffled_c)),
            "flat_any_credible": _frac(sum(1 for r in flat_c if r["credible"]), len(flat_c)),
        },
        "negatives_baseline": {
            "periodic_any_credible": _frac(
                sum(1 for r in records if r["method"] == "baseline" and r["case_type"] == "main"
                    and r["texture_kind"] == "periodic" and r["credible"]),
                len(main_rows("baseline", "periodic"))),
        },
        "filtering_cost": cost,
        "gates": gates,
        "stage_a_pass": bool(all(gates.values())),
    }


def run_stage_a(out_dir):
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    check_preregistration(out_dir)
    assignments = stage_a_assignments()
    records = []
    exclusions = []
    timings = {"render_s": 0.0, "score_baseline_s": 0.0, "score_candidate_s": 0.0}
    for assign in assignments:
        gi = int(assign["case_index"])
        gain, offset = w47.BRIGHTNESS[assign["brightness_index"]]
        for tex_kind in TEXTURE_KINDS:
            for tex_freq in TEXTURE_FREQS:
                for phase_name, desired in PHASES_FRESH.items():
                    geo = w47._geometry(assign)
                    w48.shift_phase([geo["tgt_cam"]] + list(geo["src_cams"]),
                                    geo["true_uv"], desired)
                    geo["true_uv"] = w47._proj(geo["tgt_cam"], geo["P"])
                    geo["twin_uv"] = w47._proj(geo["tgt_cam"], geo["P"] + geo["V"])
                    tex_code = ({"unique": 11, "periodic": 22}[tex_kind]
                                + {"smooth": 3, "fine": 7}[tex_freq])
                    rng = np.random.default_rng(np.random.SeedSequence(
                        [SEED_STAGE_A, gi, tex_code]))
                    fn = w48.make_fresh_texture(tex_kind, tex_freq, rng, geo["period"])
                    case_like = {"geo": geo, "texture_fn": fn}
                    tr = time.perf_counter()
                    src_lums = [w47._render_plane(c, case_like) for c in geo["src_cams"]]
                    tgt_base = np.clip(gain * w47._render_plane(geo["tgt_cam"], case_like)
                                       + offset, 0.0, 1.0)
                    timings["render_s"] += time.perf_counter() - tr
                    src_entries = [{"view": 2 + j, "cam": cam, "lum": src_lums[j],
                                    "uv": w47._proj(cam, geo["P"])}
                                   for j, cam in enumerate(geo["src_cams"])]
                    meta = {"geom_id": gi, "angle_level": int(assign["angle_level"]),
                            "angle_design_deg": w47.ANGLE_OFFSETS_DEG[int(assign["angle_level"])],
                            "texture_kind": tex_kind, "texture_freq": tex_freq,
                            "phase": phase_name, "brightness_index": int(assign["brightness_index"]),
                            "brightness_gain": float(gain), "brightness_offset": float(offset)}
                    ok, reasons, _metrics = _stage_a_eligible(geo, src_entries)
                    if not ok:
                        exclusions.append({**meta, "reasons": reasons})
                        continue
                    P = geo["P"]; n_exact = geo["normal"]
                    tgt = {"view": 1, "cam": geo["tgt_cam"], "lum": tgt_base, "uv": None}
                    ts = time.perf_counter()
                    rec_b = w46.evaluate_pair_warped(P, tgt, src_entries, n_exact, point_id=gi + 1)
                    tb = time.perf_counter() - ts
                    timings["score_baseline_s"] += tb
                    ts = time.perf_counter()
                    rec_c = evaluate_pair_area(P, tgt, src_entries, n_exact, point_id=gi + 1)
                    tc = time.perf_counter() - ts
                    timings["score_candidate_s"] += tc
                    records.append(_stage_a_record("baseline", "main", meta, rec_b, geo, tb))
                    records.append(_stage_a_record("candidate", "main", meta, rec_c, geo, tc))
                    if tex_kind == "unique" and tex_freq == "fine" and phase_name == "half":
                        wrong_P = P + 0.35 * geo["e1"] + 0.10 * geo["e2"]
                        wrong_uvs = [w47._proj(c, wrong_P) for c in geo["src_cams"]]
                        if any(u is None for u in wrong_uvs):
                            exclusions.append({**meta, "case_type": "negative_shuffled",
                                               "reasons": ["wrong_projection_invalid"]})
                        else:
                            wrong_src = [{"view": 2 + j, "cam": cam, "lum": src_lums[j],
                                          "uv": wrong_uvs[j]}
                                         for j, cam in enumerate(geo["src_cams"])]
                            ts = time.perf_counter()
                            rb = w46.evaluate_pair_warped(P, tgt, wrong_src, n_exact, point_id=gi + 1)
                            tb2 = time.perf_counter() - ts
                            timings["score_baseline_s"] += tb2
                            ts = time.perf_counter()
                            rc = evaluate_pair_area(P, tgt, wrong_src, n_exact, point_id=gi + 1)
                            tc2 = time.perf_counter() - ts
                            timings["score_candidate_s"] += tc2
                            records.append(_stage_a_record("baseline", "negative_shuffled", meta, rb, geo, tb2))
                            records.append(_stage_a_record("candidate", "negative_shuffled", meta, rc, geo, tc2))
                        tgt_flat = {"view": 1, "cam": geo["tgt_cam"],
                                    "lum": np.full_like(tgt_base, 0.5), "uv": None}
                        ts = time.perf_counter()
                        rb = w46.evaluate_pair_warped(P, tgt_flat, src_entries, n_exact, point_id=gi + 1)
                        tb3 = time.perf_counter() - ts
                        timings["score_baseline_s"] += tb3
                        ts = time.perf_counter()
                        rc = evaluate_pair_area(P, tgt_flat, src_entries, n_exact, point_id=gi + 1)
                        tc3 = time.perf_counter() - ts
                        timings["score_candidate_s"] += tc3
                        records.append(_stage_a_record("baseline", "negative_flat", meta, rb, geo, tb3))
                        records.append(_stage_a_record("candidate", "negative_flat", meta, rc, geo, tc3))
    timings["total_s"] = time.perf_counter() - t0
    summary = summarise_stage_a(records)
    result = {"schema": SCHEMA, "stage": "stage_a_fresh_disjoint",
              "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "seed": SEED_STAGE_A, "n_records": len(records),
              "n_exclusions": len(exclusions), "exclusions": exclusions,
              "timings_s": timings, "summary": summary,
              "stage_a_pass": summary["stage_a_pass"],
              "verdict": "STAGE_A_PASS" if summary["stage_a_pass"] else "STAGE_A_FAIL_STOP"}
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "stage_a.jsonl").open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, sort_keys=True, allow_nan=False) + "\n")
    (out_dir / "stage_a_summary.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return result


# ---------------------------------------------------------------------------
# Stage B (only on Stage A pass): candidate-only retained controls.
# ---------------------------------------------------------------------------

def transition_analysis(baseline_by_key, candidate_by_key):
    """Pure transition accounting between stored-baseline and candidate
    category maps {key: category}.  Used for the 273-loss slice."""
    keys = sorted(set(baseline_by_key) & set(candidate_by_key), key=str)
    matrix = collections.Counter()
    for k in keys:
        matrix[(baseline_by_key[k], candidate_by_key[k])] += 1
    def cat(key_map, name):
        return {k: v for k, v in key_map.items() if v == name}
    S = [k for k in keys if baseline_by_key[k] == "uniqueness_rejection_correct_localised"]
    s_counts = collections.Counter(candidate_by_key[k] for k in S)
    wrong_cats = {"accepted_wrong", "uniqueness_rejection_wrong_winner",
                  "reciprocal_rejection_wrong_winner", "geometric_rejection_wrong_winner"}
    to_wrong = int(sum(v for c, v in s_counts.items() if c in wrong_cats))
    to_other = int(sum(v for c, v in s_counts.items()
                       if c not in wrong_cats
                       and c not in ("accepted_correct", "uniqueness_rejection_correct_localised")))
    return {
        "matched_keys": len(keys),
        "baseline_n": len(baseline_by_key), "candidate_n": len(candidate_by_key),
        "matrix": {f"{b}->c:{c}": int(v) for (b, c), v in sorted(matrix.items())},
        "baseline_273_slice": {
            "n": len(S),
            "candidate_categories": dict(sorted(s_counts.items())),
            "converted_to_accepted_correct": int(s_counts.get("accepted_correct", 0)),
            "stayed_uniqueness_correct": int(
                s_counts.get("uniqueness_rejection_correct_localised", 0)),
            "converted_to_wrong_winners_or_accepted_wrong": to_wrong,
            "converted_to_other_rejection_gates": to_other,
        },
    }


def _load_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _strata_accepted(flat_rows, field, bins):
    out = {}
    for label, (lo, hi) in enumerate(bins):
        rows = [r for r in flat_rows if r.get(field) is not None and lo <= r[field] < hi]
        out[str(label)] = {
            "bin": [lo, "inf" if math.isinf(hi) else hi],
            "denominator": len(rows),
            "accepted_correct": _frac(sum(1 for r in rows if r["category"] == "accepted_correct"),
                                      len(rows)),
        }
    return out


def run_stage_b(out_dir):
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    check_preregistration(out_dir)
    stage_a_path = out_dir / "stage_a_summary.json"
    if not stage_a_path.exists():
        raise W49Refusal("stage_a_summary.json missing; Stage B refused fail-closed")
    stage_a = json.loads(stage_a_path.read_text(encoding="utf-8"))
    if not stage_a.get("stage_a_pass"):
        raise W49Refusal("Stage A did not pass; Stage B refused fail-closed (STOP)")
    hashes = w48.verify_retained_hashes()
    if not hashes["ok"]:
        raise W49Refusal(f"retained hash verification failed: {hashes['problems']}")
    timings = {}
    # (i) W46 retained controls construction, candidate-only, via the frozen
    # construction with only the sampler substituted in-process.
    sub46 = out_dir / "stage_b_w46"
    sub46.mkdir(parents=True, exist_ok=True)
    t_b = time.perf_counter()
    orig_eval = w46.evaluate_pair_warped
    try:
        w46.evaluate_pair_warped = evaluate_pair_area
        w46_result = w46.run_controls(sub46)
    finally:
        w46.evaluate_pair_warped = orig_eval
    timings["w46_candidate_controls_s"] = time.perf_counter() - t_b
    timings["w46_internal"] = w46_result.get("timings_s")
    # (ii) W47 synthetic cohort, candidate scoring (frozen plan/prerequisites).
    t_c = time.perf_counter()
    plan = [(kind, i) for kind in w47.KINDS for i in range(w47.CASES_PER_KIND)]
    plan += [("shuffled_wrong", i) for i in range(w47.SHUFFLED_CASES)]
    w47_records = []
    w47_failures = []
    for kind, idx in plan:
        case = w47.build_case(idx, kind)
        ok, metrics, reasons = w47.case_prerequisites(case)
        if not ok:
            w47_failures.append({"kind": kind, "case_index": idx, "reasons": reasons})
            continue
        geo = case["geo"]; P = geo["P"]
        gain, offset = w47.BRIGHTNESS[case["assign"]["brightness_index"]]
        srcs = []
        for j, cam in enumerate(geo["src_cams"]):
            uv = w47._proj(cam, P) if kind != "shuffled_wrong" else case["wrong_uvs"][j]
            srcs.append({"view": 2 + j, "cam": cam, "lum": w47._render_plane(cam, case), "uv": uv})
        tgt_lum = np.clip(gain * w47._render_plane(geo["tgt_cam"], case) + offset, 0.0, 1.0)
        tgt = {"view": 1, "cam": geo["tgt_cam"], "lum": tgt_lum, "uv": None}
        centres = [w46.camera_centre(c) for c in geo["src_cams"]]
        n_est, plane_diag = w46.plane_normal_pca(geo["neighbours"], P, centres)
        rec = evaluate_pair_area(P, tgt, srcs, n_est, plane_diag=plane_diag,
                                 point_id=idx + 1)
        cls = w47.classify_record(rec, geo["true_uv"], geo["twin_uv"])
        a = case["assign"]
        w47_records.append({
            "case_index": idx, "kind": kind,
            "params": {"angle_level": a["angle_level"],
                       "target_offset_deg_design": w47.ANGLE_OFFSETS_DEG[a["angle_level"]],
                       "distortion": a["distortion"], "phase_index": a["phase_index"],
                       "brightness_index": a["brightness_index"],
                       "brightness_gain": gain, "brightness_offset": offset},
            "classification": cls, "matcher": rec,
            "warp_diagnostics": rec.get("warp_diagnostics")})
    timings["w47_candidate_scoring_s"] = time.perf_counter() - t_c
    with (out_dir / "stage_b_w47_pairs.jsonl").open("w", encoding="utf-8") as fh:
        for r in w47_records:
            fh.write(json.dumps(r, sort_keys=True, allow_nan=False) + "\n")
    w47_summary = w47.summarise_records(w47_records)
    # Paired transition analysis vs stored W46 baseline (read-only).
    baseline_rows = w48.load_retained("w46")
    b_denom, _b_pre, _b_negs, _b_rep = w48.flatten_w46(baseline_rows)
    cand_rows = _load_jsonl(sub46 / "controls_pairs.jsonl")
    c_denom, _c_pre, _c_negs, _c_rep = w48.flatten_w46(cand_rows)
    b_by_key = {(r["point_id"], r["target_view"]): r["category"] for r in b_denom}
    c_by_key = {(r["point_id"], r["target_view"]): r["category"] for r in c_denom}
    trans = transition_analysis(b_by_key, c_by_key)
    slice273 = trans["baseline_273_slice"]
    n_slice = slice273["n"]
    base_uniq_correct_total = sum(1 for v in b_by_key.values()
                                  if v == "uniqueness_rejection_correct_localised")
    cand_uniq_correct_total = sum(1 for v in c_by_key.values()
                                  if v == "uniqueness_rejection_correct_localised")
    base_acc = sum(1 for v in b_by_key.values() if v == "accepted_correct")
    cand_acc = sum(1 for v in c_by_key.values() if v == "accepted_correct")
    base_wrong = sum(1 for v in b_by_key.values() if v == "accepted_wrong")
    cand_wrong = sum(1 for v in c_by_key.values() if v == "accepted_wrong")
    cand_loc = sum(1 for r in c_denom if r["winner_localized"] is True)
    denom_c = len(c_denom)
    # W46 negative kinds (candidate pairs file).
    neg_kinds_cand = {}
    for kind in sorted({r.get("kind") for r in cand_rows
                        if str(r.get("kind", "")).startswith("negative_")}):
        rows = [r for r in cand_rows if r.get("kind") == kind]
        neg_kinds_cand[kind] = _frac(sum(1 for r in rows if r.get("credible")), len(rows))
    shuffled_frac = (neg_kinds_cand.get("negative_shuffled_template_loo") or {}).get("fraction")
    cred_loc_frac = (cand_acc / denom_c) if denom_c else None
    discrimination = (cred_loc_frac - shuffled_frac
                      if (cred_loc_frac is not None and shuffled_frac is not None) else None)
    # Margins of remaining uniqueness losses (candidate raw records).
    cand_by_key_raw = {(r.get("point_id"), r.get("target_view")): r for r in cand_rows
                       if r.get("kind") == "positive_loo"}
    base_by_key_raw = {(r.get("point_id"), r.get("target_view")): r for r in baseline_rows
                       if r.get("kind") == "positive_loo"}
    def margins(by_key, keys):
        vals = [by_key[k].get("uniqueness_margin") for k in keys
                if k in by_key and by_key[k].get("uniqueness_margin") is not None]
        return _f(float(np.median(vals))) if vals else None
    slice_keys = [k for k in sorted(set(b_by_key) & set(c_by_key), key=str)
                  if b_by_key[k] == "uniqueness_rejection_correct_localised"]
    remaining_keys = [k for k in slice_keys
                      if c_by_key.get(k) == "uniqueness_rejection_correct_localised"]
    repeated_sensitivity = neg_kinds_cand.get("negative_repeated_pattern")
    gates = {
        "uniqueness_correct_reduction_ge_20pct_relative": bool(
            n_slice > 0 and cand_uniq_correct_total <= 0.80 * base_uniq_correct_total
            and slice273["stayed_uniqueness_correct"] <= 0.80 * n_slice),
        "slice273_zero_conversions_to_wrong": bool(
            slice273["converted_to_wrong_winners_or_accepted_wrong"] == 0),
        "slice273_zero_conversions_to_other_gates": bool(
            slice273["converted_to_other_rejection_gates"] == 0),
        "net_accepted_correct_improvement_strict": bool(cand_acc > base_acc),
        "accepted_wrong_no_increase": bool(cand_wrong <= base_wrong),
        "w46_localized_ge_0.70": bool(denom_c and cand_loc / denom_c >= 0.70),
        "w46_credible_localized_ge_0.50": bool(cred_loc_frac is not None and cred_loc_frac >= 0.50),
        "shuffled_discrimination_ge_0.30": bool(discrimination is not None and discrimination >= 0.30),
        "w46_negatives_le_0.10_each_excl_repeated_plant": bool(all(
            (neg_kinds_cand.get(k) or {}).get("fraction") is not None
            and neg_kinds_cand[k]["fraction"] <= 0.10
            for k in ("negative_wrong_template", "negative_shifted_centre",
                      "negative_occluded_dense", "negative_occluded_inmemory",
                      "negative_shuffled_template_loo"))),
        "w47_repeat_exact_any_credible_le_0.10": bool(
            (w47_summary.get("repeat_exact") or {}).get("credible_any", {}).get("fraction") is not None
            and w47_summary["repeat_exact"]["credible_any"]["fraction"] <= 0.10),
        "w47_repeat_realistic_any_credible_le_0.10": bool(
            (w47_summary.get("repeat_realistic") or {}).get("credible_any", {}).get("fraction") is not None
            and w47_summary["repeat_realistic"]["credible_any"]["fraction"] <= 0.10),
        "w47_shuffled_wrong_any_credible_le_0.10": bool(
            (w47_summary.get("shuffled_wrong") or {}).get("credible_any", {}).get("fraction") is not None
            and w47_summary["shuffled_wrong"]["credible_any"]["fraction"] <= 0.10),
        "w47_distractor_false_le_0.10": bool(
            (w47_summary.get("distractor_close") or {}).get("false_accepts", {}).get("fraction") is not None
            and w47_summary["distractor_close"]["false_accepts"]["fraction"] <= 0.10),
        "w47_unique_false_le_0.10": bool(
            (w47_summary.get("unique") or {}).get("false_accepts", {}).get("fraction") is not None
            and w47_summary["unique"]["false_accepts"]["fraction"] <= 0.10),
    }
    sensitivity = {
        "slice273_margin_median_baseline": margins(base_by_key_raw, slice_keys),
        "slice273_margin_median_candidate_stayed": margins(cand_by_key_raw, remaining_keys),
        "w46_repeated_pattern_defective_plant_candidate": repeated_sensitivity,
        "w46_repeated_pattern_gate_if_included": bool(
            repeated_sensitivity and repeated_sensitivity.get("fraction") is not None
            and repeated_sensitivity["fraction"] <= 0.10),
        "accepted_correct_by_angle_baseline": _strata_accepted(
            b_denom, "angle_median_deg", w48.ANGLE_BINS),
        "accepted_correct_by_angle_candidate": _strata_accepted(
            c_denom, "angle_median_deg", w48.ANGLE_BINS),
        "accepted_correct_by_svmin_baseline": _strata_accepted(
            b_denom, "scale_sv_min_median", w48.SV_MIN_BINS),
        "accepted_correct_by_svmin_candidate": _strata_accepted(
            c_denom, "scale_sv_min_median", w48.SV_MIN_BINS),
        "w47_prerequisite_failures": w47_failures,
    }
    result = {
        "schema": SCHEMA, "stage": "stage_b_retained_controls_candidate_only",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hash_verification": hashes,
        "w46": {
            "denominator_baseline": len(b_denom), "denominator_candidate": denom_c,
            "localized_candidate": _frac(cand_loc, denom_c),
            "accepted_correct_baseline_stored": int(base_acc),
            "accepted_correct_candidate": int(cand_acc),
            "accepted_wrong_baseline_stored": int(base_wrong),
            "accepted_wrong_candidate": int(cand_wrong),
            "uniqueness_correct_baseline_stored": int(base_uniq_correct_total),
            "uniqueness_correct_candidate": int(cand_uniq_correct_total),
            "negatives_candidate": neg_kinds_cand,
            "discrimination_credible_loc_minus_shuffled": _f(discrimination),
            "transitions": trans,
        },
        "w47_candidate_summary": w47_summary,
        "sensitivity": sensitivity,
        "gates": gates,
        "stage_b_pass": bool(all(gates.values())),
        "verdict": "STAGE_B_PASS" if all(gates.values()) else "STAGE_B_FAIL",
        "timings_s": {**timings, "total_s": time.perf_counter() - t0},
    }
    (out_dir / "stage_b_summary.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return result


# ---------------------------------------------------------------------------
# Report.
# ---------------------------------------------------------------------------

def build_report(out_dir):
    out_dir = Path(out_dir)
    prereg = check_preregistration(out_dir)
    def load(name):
        p = out_dir / name
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    analytic = load("analytic.json")
    stage_a = load("stage_a_summary.json")
    stage_b = load("stage_b_summary.json")
    lines = [
        "# W49 area-filtered sampling — evaluation-only diagnostic report (generated)",
        "",
        "One change vs frozen W46: common-footprint area-filtered sampling "
        "(forward/reverse patches and templates); matcher logic, search, "
        "thresholds, gates and geometric inputs unchanged. No blind rows opened.",
        "",
        "## Analytic (pre-freeze)",
        "",
    ]
    if analytic:
        r = analytic.get("results") or {}
        lines.append(f"- identity displacement max err px: {r.get('identity_displacement_max_err_px')}")
        for key in sorted(r):
            if key.startswith(("constant_", "ramp_")):
                lines.append(f"- {key}: {r[key]}")
        for key in ("sinusoid_phase_identity_sample", "sinusoid_phase_rotated_minified_sample",
                    "sinusoid_phase_rotated_minified_template"):
            s = r.get(key) or {}
            lines.append(f"- {key}: point RMS disagreement {s.get('point_rms_disagreement')} vs "
                         f"area RMS disagreement {s.get('area_rms_disagreement')} "
                         f"(area_better={s.get('area_better_rms')})")
        mf = r.get("matcher_fixture") or {}
        for key in sorted(mf):
            lines.append(f"- fixture {key}: {mf[key].get('category')}")
    else:
        lines.append("- (analytic.json missing)")
    lines += ["", "## Stage A (fresh disjoint paired fixture, seed 49049)", ""]
    if stage_a:
        s = stage_a.get("summary") or {}
        lines.append(f"- verdict: **{stage_a.get('verdict')}** (pass={stage_a.get('stage_a_pass')})")
        lines.append(f"- primary unique/fine/half: baseline {(s.get('primary') or {}).get('baseline')}, "
                     f"candidate {(s.get('primary') or {}).get('candidate')}")
        lines.append(f"- pooled unique accepted-correct: {s.get('pooled_unique_credible_correct')}")
        lines.append(f"- negatives candidate: {s.get('negatives_candidate')}")
        lines.append(f"- filtering cost: {s.get('filtering_cost')}")
        lines.append(f"- gates: {s.get('gates')}")
        lines.append(f"- timings_s: {stage_a.get('timings_s')}")
    else:
        lines.append("- (stage_a_summary.json missing)")
    lines += ["", "## Stage B (retained controls, candidate-only)", ""]
    if stage_b:
        lines.append(f"- verdict: **{stage_b.get('verdict')}** (pass={stage_b.get('stage_b_pass')})")
        w46s = stage_b.get("w46") or {}
        lines.append(f"- accepted-correct baseline stored {w46s.get('accepted_correct_baseline_stored')} "
                     f"-> candidate {w46s.get('accepted_correct_candidate')}; "
                     f"accepted-wrong {w46s.get('accepted_wrong_baseline_stored')} -> "
                     f"{w46s.get('accepted_wrong_candidate')}")
        lines.append(f"- uniqueness-correct losses baseline {w46s.get('uniqueness_correct_baseline_stored')} "
                     f"-> candidate {w46s.get('uniqueness_correct_candidate')}")
        lines.append(f"- transitions 273-slice: "
                     f"{((w46s.get('transitions') or {}).get('baseline_273_slice'))}")
        lines.append(f"- gates: {stage_b.get('gates')}")
        lines.append(f"- sensitivity: {stage_b.get('sensitivity')}")
    elif stage_a and not stage_a.get("stage_a_pass"):
        lines.append("- NOT RUN: Stage A failed; Stage B refused fail-closed (STOP).")
    else:
        lines.append("- (stage_b_summary.json missing)")
    lines += ["",
              "## Frozen code hashes (PREREGISTRATION.json)",
              ""]
    for rel, h in sorted((prereg.get("code_sha256") or {}).items()):
        lines.append(f"- {rel}: {h}")
    lines += ["",
              "_Generated by `tools/w49_area_filter.py --mode report`; hashes in "
              "SHA256SUMS.txt (LF)._",
              ""]
    report = "\n".join(lines)
    (out_dir / "REPORT.md").write_text(report, encoding="utf-8")
    # Seal top-level evidence files (LF endings for sha256sum -c portability).
    sums = []
    for p in sorted(out_dir.iterdir()):
        if p.is_file() and p.name != "SHA256SUMS.txt":
            sums.append(f"{_sha256(p)}  {p.name}")
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")
    return {"report": str(out_dir / "REPORT.md"), "stage_a_pass": bool(stage_a and stage_a.get("stage_a_pass")),
            "stage_b_ran": stage_b is not None}


# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", required=True,
                    choices=("analytic", "preregister", "stage-a", "stage-b", "report"))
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
    elif args.mode == "stage-a":
        res = run_stage_a(out)
        print(json.dumps({"mode": "stage-a", "verdict": res["verdict"],
                          "stage_a_pass": res["stage_a_pass"],
                          "timings_s": res["timings_s"]}, sort_keys=True))
    elif args.mode == "stage-b":
        res = run_stage_b(out)
        print(json.dumps({"mode": "stage-b", "verdict": res["verdict"],
                          "stage_b_pass": res["stage_b_pass"],
                          "timings_s": res["timings_s"]}, sort_keys=True))
    elif args.mode == "report":
        res = build_report(out)
        print(json.dumps({"mode": "report", **res}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
