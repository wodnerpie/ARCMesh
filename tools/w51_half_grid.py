#!/usr/bin/env python3
"""W51 evaluation-only experiment: W46 warped matcher with a half-pixel
forward search grid (ONE change), on fresh disjoint synthetic controls.

Follow-up to W50 (Docs/07_validation/w50_truecost_decomposition.md). W50
decomposed the W49 area candidate at the *nearest integer* cell and found
the integrated-acquisition margin deficit (~0.2-0.4) far larger than the
area effect, localising the loss to the forward integer search at half
phase (reverse-at-true 8/10 vs forward acceptance 0/10 on the integrated
primary). W36 acquisition provenance (parent-checked): the retained
renderer is tools/w29_thin_gap_control.py `_render` with supersample=2
(2x2 block average before uint8). W51 therefore tests, on W36-like
observations, exactly one mechanism change:

  Baseline (frozen W46, imported unmodified): w46.forward_surface_warped /
  w46.evaluate_pair_warped - fixed warped templates, candidate centre on
  the integer +-8 px grid, frozen gates, frozen warped reverse cycle.

  Candidate (W51, this file only): the SAME fixed warped templates, the
  SAME plane displacements, the SAME +-8 px domain, evaluated at
  half-pixel intervals (33x33 = 1089 centres, including every original
  integer cell in the original scan order), the SAME 3.0 px exclusion in
  pixel units, the SAME interior/cost/agree/uniqueness gates, the SAME
  w46 reverse cycle and w45 geometric gate. The only search change is
  grid density; the only refinement change is the mathematically correct
  one for that density (parabola through neighbours +-0.5 px, vertex
  clamped to +-0.5 px per axis - the step=0.5 instance of the w45
  formula). No W49 area filtering, no narrowing to predicted matches,
  no threshold/gate change, no tuning.

Truth (exact subpixel centre / twin) never enters any scorer. It is used
post hoc only for: localisation/category labelling, nearest-cell and
rival margins, reverse-at-true diagnostic (unique only), and the actual
forward cost at the exact true subpixel centre, computed AFTER both
searches finish (score_centre_exact; never used in search).

Acquisition (W36-like): pixel-integrated rendering with S=2 subcells per
axis (2x2 average, subcell centres +-0.25 px, exactly the w29 supersample
geometry) over the continuous texture field through undistort->ray->
plane (reused w50 ROI renderer, ROI halfwidth 24 px; analytic bound
SEARCH_R + max|disp| + 1 << 24), then uint8 quantization
round(clip(v)*255)/255. Target brightness (W47 gain/offset) is applied
to the integrated target before its quantization. Exact plane, no
distortion (W48/W50 probe geometry).

Design (frozen in PREREGISTRATION.json before any evaluation scoring):
48 fresh geometries (seed 51051, disjoint from W47 47047 / W48 48048 /
W49 49049 / W50 50050), 24 low (12 deg) + 24 high (62 deg).
Unique: freq {fine, smooth} x phase {int 0.05, half 0.50, offgrid
(randomised per-geometry, >=0.12 px from every half-grid line)} = 288.
Periodic (physically periodic along the plane period vector, twin ~6 px):
freq x phase {half, offgrid} = 192. Shuffled-template negatives (wrong
physical point templates at the correct search centre, W47-style),
matched to unique half/offgrid cases = 192 scoring cases (no new
rendering). Eligibility is geometry/texture-only, pre-scoring, per
geom-phase (W50 criteria + W47 footprint transplant error median<=0.35,
max<=0.75 px).

Frozen pass rule (see summarise): >=50% credible-correct AND strict
improvement over the paired baseline in BOTH primary strata
(fine/high/half and fine/high/offgrid, n>=20 each), no pooled-unique
loss, no increase in pooled-unique accepted-wrong, and <=10% credible-any
(false accepts, any credible counts for repeats) per negative kind
(periodic, shuffled) for the candidate.

Modes: analytic (pre-freeze) | preregister | evaluation | report.
Outputs only under D:/ARCMesh/W51-*. No retained/blind scoring, no
reconstruction, no production edits, no W5/real/reserved inputs, no
GPU/downloads/installs/deletes/commits.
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
import w50_truecost_decomposition as w50  # noqa: E402

SCHEMA = "arcmesh-w51-half-grid-v1"
REPO = Path(__file__).resolve().parents[1]
DEFAULT_OUT = Path("D:/ARCMesh/W51-half-grid-20261212")

PATCH_RADIUS = w46.PATCH_RADIUS
SEARCH_R = w46.SEARCH_R              # 8 px
EXCLUSION_PX = w46.EXCLUSION_PX      # 3.0 px, frozen
LOC_TOL_PX = w46.LOC_TOL_PX          # 2.0 px, frozen
UNIQUENESS_MARGIN = w46.UNIQUENESS_MARGIN  # 0.05
COST_PER_VIEW_MAX = w46.COST_PER_VIEW_MAX
MIN_VIEWS = w46.MIN_VIEWS
MIN_AGREE_VIEWS_FROZEN = w46.MIN_AGREE_VIEWS

SEED = 51051
N_GEOMS = 48
ANGLE_LEVEL_LOW = 0
ANGLE_LEVEL_HIGH = 2
ANGLE_LABEL = {ANGLE_LEVEL_LOW: "low", ANGLE_LEVEL_HIGH: "high"}
TEXTURE_KINDS = ("unique", "periodic")
TEXTURE_FREQS = ("smooth", "fine")
PHASE_INT = 0.05
PHASE_HALF = 0.50
UNIQUE_PHASES = ("int", "half", "offgrid")
PERIODIC_PHASES = ("half", "offgrid")
OFFGRID_MIN_DIST_TO_HALF_GRID = 0.12
FOOTPRINT_MEDIAN_MAX_PX = 0.35       # w47 frozen prerequisites
FOOTPRINT_MAX_MAX_PX = 0.75

HALF_STEP_PX = 0.5
INTEGRATED_S = 2                     # W36-like 2x2 (w29 supersample=2)
ROI_HALF_PX = 24

PRIMARY_MIN_N = 20
PRIMARY_MIN_FRACTION = 0.50
NEGATIVE_MAX_FRACTION = 0.10

CODE_FILES = ["tools/w51_half_grid.py",
              "tests/tools/test_w51_half_grid.py",
              "tools/w29_thin_gap_control.py",
              "tools/w50_truecost_decomposition.py",
              "tools/w48_attribution.py",
              "tools/w47_repeat_validity.py",
              "tools/w46_warped_correspondence.py",
              "tools/w45_corrected_correspondence.py",
              "tools/w44_guided_completion.py",
              "tools/w43_range_source_audit.py"]


class W51Refusal(RuntimeError):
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
# Half-grid geometry (pure; unit-tested).
# ---------------------------------------------------------------------------

def half_offsets(search_r: int = SEARCH_R, step: float = HALF_STEP_PX):
    """(K,2) float offsets, dy outer / dx inner ascending, step px spacing.

    For step=1.0 this is exactly the W44 integer search grid order; for
    step=0.5 the integer subsequence preserves that order (tie priority
    among original cells is unchanged; first-minimum scan order is the
    frozen extension).
    """
    count = int(round(2.0 * float(search_r) / float(step))) + 1
    vals = -float(search_r) + float(step) * np.arange(count, dtype=float)
    return np.array([(dx, dy) for dy in vals for dx in vals], dtype=float)


def integer_subgrid_indices(offsets):
    offs = np.asarray(offsets, dtype=float)
    return np.where((np.abs(offs[:, 0] - np.round(offs[:, 0])) < 1e-9)
                    & (np.abs(offs[:, 1] - np.round(offs[:, 1])) < 1e-9))[0]


def integer_subgrid_offsets(offsets):
    return np.asarray(offsets, dtype=float)[integer_subgrid_indices(offsets)]


def parabolic_step_half(c_minus, c0, c_plus, step_px: float = HALF_STEP_PX):
    """Vertex offset (px) of the 3-point parabola through samples spaced
    step_px apart; clamped to +-step_px. step_px=1.0 reproduces
    w45.parabolic_step exactly."""
    if not (math.isfinite(c_minus) and math.isfinite(c0) and math.isfinite(c_plus)):
        return 0.0
    denom = float(c_minus - 2.0 * c0 + c_plus)
    if denom <= 0.0:
        return 0.0
    step = 0.5 * float(step_px) * float(c_minus - c_plus) / denom
    return float(max(-float(step_px), min(float(step_px), step)))


def refine_winner_half(offsets, surface, best_k, step_px: float = HALF_STEP_PX):
    """Parabolic refinement for a uniform grid of spacing step_px.
    Missing neighbour (winner on the grid boundary) -> 0 on that axis,
    mirroring w45.refine_winner_subpixel."""
    offs = np.asarray(offsets, dtype=float)
    surf = np.asarray(surface, dtype=float)
    inv = 1.0 / float(step_px)
    index = {(int(round(o[0] * inv)), int(round(o[1] * inv))): i
             for i, o in enumerate(offs)}
    gx = int(round(float(offs[best_k][0]) * inv))
    gy = int(round(float(offs[best_k][1]) * inv))
    c0 = float(surf[best_k])
    sx = sy = 0.0
    kx, kx2 = index.get((gx - 1, gy)), index.get((gx + 1, gy))
    if kx is not None and kx2 is not None:
        sx = parabolic_step_half(float(surf[kx]), c0, float(surf[kx2]), step_px)
    ky, ky2 = index.get((gx, gy - 1)), index.get((gx, gy + 1))
    if ky is not None and ky2 is not None:
        sy = parabolic_step_half(float(surf[ky]), c0, float(surf[ky2]), step_px)
    return sx, sy


def select_winner(offsets, surface, centre_xy, step_px: float = HALF_STEP_PX,
                  search_r: int = SEARCH_R):
    """First-minimum winner + refinement + uniqueness (pixel units) +
    interior, from a uniform-grid median surface. Shared by the half
    evaluator (step 0.5) and parity checks (step 1.0)."""
    offs = np.asarray(offsets, dtype=float)
    surf = np.asarray(surface, dtype=float)
    out = {"best_k": None, "best_offset_px": None, "winner_subpixel": None,
           "best_cost": None, "second_cost": None, "uniqueness_margin": None,
           "interior": False}
    finite = np.isfinite(surf)
    if not bool(finite.any()):
        return out
    k = int(np.nanargmin(surf))   # first minimum in scan order (tie priority)
    dx, dy = float(offs[k][0]), float(offs[k][1])
    sx, sy = refine_winner_half(offs, surf, k, step_px)
    dists = np.hypot(offs[:, 0] - dx, offs[:, 1] - dy)
    far = finite & (dists > EXCLUSION_PX)
    second = _f(float(np.min(surf[far]))) if bool(far.any()) else None
    best = float(surf[k])
    out.update({
        "best_k": k, "best_offset_px": [dx, dy],
        "winner_subpixel": [float(centre_xy[0]) + dx + sx,
                            float(centre_xy[1]) + dy + sy],
        "best_cost": _f(best), "second_cost": second,
        "uniqueness_margin": (None if second is None else _f(second - best)),
        "interior": bool(abs(dx) < search_r and abs(dy) < search_r),
    })
    return out


# ---------------------------------------------------------------------------
# Forward warped costs at arbitrary centres (shared loop, mirrors w46).
# ---------------------------------------------------------------------------

def _costs_at_centres(P_pred, target_entry, source_entries, plane_normal,
                      centres, patch_radius: int = PATCH_RADIUS):
    """Per-view warped fixed-template costs at explicit target centres,
    plus template/warp diagnostics. Identical operations to
    w46.forward_surface_warped (template sampling, plane displacements,
    bilinear sampling, zncc), differing only in the centre set."""
    t_cam = target_entry["cam"]
    t_lum = target_entry["lum"]
    P = np.asarray(P_pred, dtype=float)
    n = w46._unit_normal(plane_normal) if plane_normal is not None else None
    centres = np.asarray(centres, dtype=float)
    offs = w45.patch_offsets(patch_radius)
    templates, per_view = [], []
    devs, sv_mins, sv_maxs, mapped_offsets = [], [], [], []
    angles = []
    u0v0 = None
    for entry in source_entries:
        uv = entry.get("uv")
        info = {"view": int(entry["view"]), "valid": False}
        ang = w46._viewing_angle_deg(P, entry["cam"], t_cam)
        if ang is not None:
            angles.append(ang)
        if uv is None:
            templates.append(info)
            per_view.append(np.full(len(centres), np.nan))
            continue
        vals, ok, var = w45.sample_fixed_template(entry["lum"], uv, patch_radius)
        disp, disp_ok, centre_mapped = w46.displacements_between(
            entry["cam"], uv, t_cam, P, n, patch_radius)
        info.update({"ok_sample": bool(ok), "var": _f(var),
                     "disp_ok": bool(np.all(disp_ok))})
        if centre_mapped is not None:
            info["mapped_centre"] = [_f(centre_mapped[0]), _f(centre_mapped[1])]
        if ok and var >= w46.FLAT_EPS and bool(np.all(disp_ok)):
            info["valid"] = True
            sample_pos = (centres[:, None, :] + disp[None, :, :]).reshape(-1, 2)
            sampled, sok = w44.bilinear_sample_many(
                t_lum, sample_pos[:, 0], sample_pos[:, 1])
            patches = sampled.reshape(len(centres), -1)
            row_ok = sok.reshape(len(centres), -1).all(axis=1)
            costs = w45.zncc_costs_vs_template(patches, vals)
            costs = np.where(row_ok, costs, np.nan)
            devs.append(disp - offs)
            sv = w46._affine_singular_values(offs, disp)
            if sv is not None:
                sv_maxs.append(sv[0]); sv_mins.append(sv[1])
        else:
            costs = np.full(len(centres), np.nan)
        templates.append(info); per_view.append(costs)
    C = np.stack(per_view, axis=0) if per_view else np.zeros((0, len(centres)))
    n_templates = int(sum(1 for t in templates if t["valid"]))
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
        warp_diag["warp_dev_rms_px"] = _f(
            np.sqrt(np.mean(np.sum(dev_all ** 2, axis=1))))
    # mapped-centre offsets need the projection of P (computed by caller
    # paths in w46); recompute here for diagnostics parity.
    u0, v0, _z, _valid, _im = w44.project_many(
        t_cam["params9"], t_cam["R"], t_cam["t"], P.reshape(1, 3),
        t_cam["width"], t_cam["height"])
    for t in templates:
        if t.get("mapped_centre") is not None:
            mapped_offsets.append(float(math.hypot(
                t["mapped_centre"][0] - float(u0[0]),
                t["mapped_centre"][1] - float(v0[0]))))
    warp_diag["mapped_centre_offset_median_px"] = (
        _f(np.median(mapped_offsets)) if mapped_offsets else None)
    return {"per_view_costs": C, "templates": templates,
            "n_valid_templates": n_templates, "warp_diagnostics": warp_diag}


def forward_surface_warped_half(P_pred, target_entry, source_entries, plane_normal,
                                patch_radius: int = PATCH_RADIUS,
                                search_r: int = SEARCH_R, centre_override=None,
                                step: float = HALF_STEP_PX):
    """Median warped fixed-template cost surface on the half-pixel grid.
    Takes NO truth input. Mirror of w46.forward_surface_warped with the
    centre set densified (same +-search_r domain, same border rule)."""
    t_cam = target_entry["cam"]
    t_lum = target_entry["lum"]
    P = np.asarray(P_pred, dtype=float)
    n = w46._unit_normal(plane_normal) if plane_normal is not None else None
    u0, v0, z0, valid, in_image = w44.project_many(
        t_cam["params9"], t_cam["R"], t_cam["t"], P.reshape(1, 3),
        t_cam["width"], t_cam["height"])
    out = {"status": "ok", "pred_u": _f(u0[0]), "pred_v": _f(v0[0]),
           "pred_z": _f(z0[0]), "grid_step_px": float(step)}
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
    side = int(search_r) + int(patch_radius)
    h, w = t_lum.shape
    if cx0 - side < 0 or cx0 + side > w - 1 or cy0 - side < 0 or cy0 + side > h - 1:
        out["status"] = "border_invalid"
        return out
    offsets = half_offsets(int(search_r), float(step))
    centres = np.stack([cx0 + offsets[:, 0], cy0 + offsets[:, 1]], axis=1)
    got = _costs_at_centres(P, target_entry, source_entries, n, centres, patch_radius)
    C = got["per_view_costs"]
    n_valid = (np.sum(np.isfinite(C), axis=0) if C.size
               else np.zeros(len(offsets), dtype=int))
    median_surface = (np.where(n_valid >= MIN_VIEWS, w44._nanmedian_axis0(C, n_valid), np.nan)
                      if C.size else np.full(len(offsets), np.nan))
    out.update({"status": "ok", "offsets": offsets,
                "median_surface": median_surface, "per_view_costs": C,
                "templates": got["templates"],
                "n_valid_templates": got["n_valid_templates"],
                "centre_x": cx0, "centre_y": cy0,
                "warp_diagnostics": got["warp_diagnostics"]})
    return out


def score_centre_exact(P_pred, target_entry, source_entries, plane_normal,
                       centre_uv, patch_radius: int = PATCH_RADIUS):
    """POST HOC diagnostic only: actual forward warped cost at an exact
    subpixel centre (median over views with >= MIN_VIEWS finite per-view
    costs, else None). Never called by any scorer/search."""
    got = _costs_at_centres(P_pred, target_entry, source_entries, plane_normal,
                            np.array([[float(centre_uv[0]), float(centre_uv[1])]]),
                            patch_radius)
    col = got["per_view_costs"][:, 0] if got["per_view_costs"].size else np.array([])
    fin = col[np.isfinite(col)]
    cost = _f(float(np.median(fin))) if fin.size >= MIN_VIEWS else None
    return {"cost": cost,
            "per_view_costs": [_f(c) for c in col],
            "n_valid": int(fin.size),
            "n_agree": int(np.sum(fin <= COST_PER_VIEW_MAX)) if fin.size else 0}


# ---------------------------------------------------------------------------
# Candidate pair evaluation: w46.evaluate_pair_warped with the half grid.
# ---------------------------------------------------------------------------

def evaluate_pair_half(P_pred, target_entry, source_entries, plane_normal,
                       plane_diag=None, patch_radius: int = PATCH_RADIUS,
                       search_r: int = SEARCH_R, centre_override=None,
                       point_id=None):
    """Score one pair with the half-grid forward search. All gates and
    the reverse/geometric stages are the frozen w46/w45 stages; only the
    forward grid (and its correct parabolic refinement) differs."""
    n = w46._unit_normal(plane_normal) if plane_normal is not None else None
    rec = {"point_id": None if point_id is None else int(point_id),
           "target_view": int(target_entry["view"]),
           "n_source_views": int(len(source_entries)),
           "credible": False, "failure_category": "border_invalid",
           "grid_step_px": HALF_STEP_PX,
           "plane": {"normal": None if n is None else [_f(c) for c in n],
                     "diag": plane_diag},
           "gates": {"border_ok": False, "plane_ok": False, "templates_ok": False,
                     "cost_ok": False, "agree_ok": False,
                     "uniqueness_ok": False, "interior_ok": False,
                     "reciprocal_ok": False, "geometric_ok": False}}
    surf = forward_surface_warped_half(P_pred, target_entry, source_entries, n,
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
    sel = select_winner(offsets, surface, (rec["centre_x"], rec["centre_y"]),
                        HALF_STEP_PX, int(search_r))
    best_k = int(sel["best_k"])
    dx, dy = sel["best_offset_px"]
    best_cost = float(sel["best_cost"])
    winner_sub = sel["winner_subpixel"]
    rec["best_k"] = best_k
    rec["best_offset"] = [float(dx), float(dy)]
    rec["best_grid_offset"] = [float(dx), float(dy)]
    rec["best_centre_grid"] = [float(rec["centre_x"] + dx), float(rec["centre_y"] + dy)]
    rec["best_centre_int"] = [int(round(rec["centre_x"] + dx)),
                              int(round(rec["centre_y"] + dy))]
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
    rec["second_cost"] = sel["second_cost"]
    rec["uniqueness_margin"] = sel["uniqueness_margin"]
    interior = bool(sel["interior"])
    rec["interior"] = interior
    cost_ok = bool(best_cost <= w46.COST_MEDIAN_MAX)
    agree_ok = bool(rec["n_valid_views_at_best"] >= MIN_VIEWS and agree >= MIN_AGREE_VIEWS_FROZEN)
    uniq_ok = bool(sel["second_cost"] is not None and sel["uniqueness_margin"] is not None
                   and sel["uniqueness_margin"] >= UNIQUENESS_MARGIN)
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
    recip = w46.reverse_cycle_search_warped(winner_sub, target_entry, source_entries,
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
# W36-like 2x2 pixel-integrated rendering + quantization.
# ---------------------------------------------------------------------------

def subcell_offsets(S: int = INTEGRATED_S):
    return (np.arange(int(S), dtype=float) + 0.5) / float(S) - 0.5


def quantize255(img):
    return np.clip(np.rint(np.clip(np.asarray(img, dtype=float), 0.0, 1.0) * 255.0),
                   0, 255) / 255.0


def render_plane_w36like(cam, case_like, centre_uv, S: int = INTEGRATED_S):
    """2x2 pixel-integrated image (ROI, w50 renderer) + uint8 quantization.
    Returns (quantized_image, roi_rms_diff_vs_point_pre_quantization)."""
    raw, rms = w50.render_plane_integrated(cam, case_like, centre_uv, S=int(S))
    return quantize255(raw), rms


# ---------------------------------------------------------------------------
# Assignments, phases, eligibility (geometry only).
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


def _half_grid_dist(frac):
    f = float(frac)
    return min(abs(f - 0.0), abs(f - 0.5), abs(f - 1.0))


def offgrid_frac(geom_id: int):
    """Randomised off-grid phase for one geometry: per-axis uniform draws
    (SeedSequence([SEED, geom, 999]), x drawn until valid, then y), each
    >=0.12 px from every half-grid line (0, 0.5, 1)."""
    rng = np.random.default_rng(np.random.SeedSequence([SEED, int(geom_id), 999]))
    out = []
    for _axis in range(2):
        for _try in range(10000):
            f = float(rng.uniform(0.0, 1.0))
            if _half_grid_dist(f) >= OFFGRID_MIN_DIST_TO_HALF_GRID:
                out.append(f)
                break
        else:  # pragma: no cover - deterministic rng cannot exhaust this
            raise W51Refusal("offgrid_frac draw exhausted")
    return out[0], out[1]


def phase_frac_xy(geom_id: int, phase_name: str):
    if phase_name == "int":
        return (PHASE_INT, PHASE_INT)
    if phase_name == "half":
        return (PHASE_HALF, PHASE_HALF)
    if phase_name == "offgrid":
        return offgrid_frac(geom_id)
    raise ValueError(phase_name)


def shift_phase_xy(cams, true_uv, desired_xy):
    """Shift cx/cy of every camera so true centre's fractional parts equal
    desired_xy (per-axis, wrapped deltas; geometry otherwise unchanged).
    Per-axis generalisation of w48.shift_phase."""
    deltas = []
    for axis in range(2):
        fr = float(true_uv[axis]) - math.floor(float(true_uv[axis]))
        d = float(desired_xy[axis]) - fr
        d -= round(d)
        deltas.append(d)
    for cam in cams:
        p = list(cam["params9"])
        p[2] += deltas[0]; p[3] += deltas[1]
        cam["params9"] = p
    return deltas


def build_geometry(assign, phase_name):
    gi = int(assign["case_index"])
    geo = w47._geometry(assign)
    shift_phase_xy([geo["tgt_cam"]] + list(geo["src_cams"]), geo["true_uv"],
                   phase_frac_xy(gi, phase_name))
    geo["true_uv"] = w47._proj(geo["tgt_cam"], geo["P"])
    geo["twin_uv"] = w47._proj(geo["tgt_cam"], geo["P"] + geo["V"])
    return geo


def _eligible(geo, src_uvs):
    """Geometry/texture prerequisites, per geom-phase, identical for every
    texture/renderer/method combo. No matcher cost consulted. Adds the
    w47 footprint-transplant error criteria to the w50 criteria."""
    reasons = []
    metrics = {"period_world": _f(geo["period"])}
    true_uv, twin_uv = geo["true_uv"], geo["twin_uv"]
    if true_uv is None or twin_uv is None:
        return False, ["true_or_twin_projection_invalid"], metrics
    metrics["true_uv"] = [_f(true_uv[0]), _f(true_uv[1])]
    metrics["twin_uv"] = [_f(twin_uv[0]), _f(twin_uv[1])]
    twin_dist = float(math.hypot(twin_uv[0] - true_uv[0], twin_uv[1] - true_uv[1]))
    metrics["twin_distance_px"] = _f(twin_dist)
    if not (4.5 <= twin_dist <= 7.5):
        reasons.append("twin_distance_outside_4.5_7.5px")
    W = H = w47.W_IMG
    side = SEARCH_R + PATCH_RADIUS + 2
    for label, uv in (("true", true_uv), ("twin", twin_uv)):
        if not (side <= uv[0] <= W - 1 - side and side <= uv[1] <= H - 1 - side):
            reasons.append(f"{label}_centre_too_close_to_border")
    if any(u is None for u in src_uvs):
        reasons.append("source_projection_invalid")
    offs = w45.patch_offsets(PATCH_RADIUS)
    errs = []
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
        X, valid = w46.plane_intersections(
            cam, np.asarray(uv)[None, :] + offs, geo["P"], geo["normal"])
        if not bool(np.all(valid)):
            reasons.append("source_patch_points_invalid")
            continue
        uq, vq, _z, qok, qim = w44.project_many(
            geo["tgt_cam"]["params9"], geo["tgt_cam"]["R"], geo["tgt_cam"]["t"],
            X + geo["V"], W, H)
        if not bool(np.all(qok & qim)):
            reasons.append("twin_points_invalid")
            continue
        ideal = np.asarray(twin_uv)[None, :] + disp
        exact = np.stack([uq, vq], axis=1)
        errs.append(np.linalg.norm(ideal - exact, axis=1))
    if errs:
        e = np.concatenate(errs)
        metrics["footprint_err_median_px"] = _f(float(np.median(e)))
        metrics["footprint_err_max_px"] = _f(float(np.max(e)))
        metrics["footprint_err_rms_px"] = _f(float(np.sqrt(np.mean(e ** 2))))
        if float(np.median(e)) > FOOTPRINT_MEDIAN_MAX_PX:
            reasons.append("footprint_median_error_too_large")
        if float(np.max(e)) > FOOTPRINT_MAX_MAX_PX:
            reasons.append("footprint_max_error_too_large")
    else:
        reasons.append("no_valid_footprint")
    return (len(reasons) == 0), reasons, metrics


def _planned_counts():
    per_angle = N_GEOMS // 2
    return {
        "geometries": N_GEOMS, "per_angle_geometries": per_angle,
        "unique_cases": N_GEOMS * len(TEXTURE_FREQS) * len(UNIQUE_PHASES),
        "periodic_cases": N_GEOMS * len(TEXTURE_FREQS) * len(PERIODIC_PHASES),
        "shuffled_cases": N_GEOMS * len(TEXTURE_FREQS) * len(PERIODIC_PHASES),
        "paired_cases_unique_periodic": (N_GEOMS * len(TEXTURE_FREQS)
                                         * (len(UNIQUE_PHASES) + len(PERIODIC_PHASES))),
        "primary_fine_high_half": per_angle,
        "primary_fine_high_offgrid": per_angle,
        "eligible_floor_primary": PRIMARY_MIN_N,
    }


# ---------------------------------------------------------------------------
# Post-hoc surface metrics (truth enters only here).
# ---------------------------------------------------------------------------

def surface_metrics(surf, true_uv, twin_uv, step_px: float):
    out = {"status": surf.get("status"), "grid_step_px": float(step_px),
           "centre_x": surf.get("centre_x"), "centre_y": surf.get("centre_y"),
           "n_finite_cells": None, "cost_nearest": None,
           "nearest_grid_centre": None, "dist_nearest_to_true_px": None,
           "rival_cost_truthcentred": None, "rival_cost_nearestcell": None,
           "rival_centre_truthcentred": None,
           "margin_nearest": None, "margin_nearestcell": None,
           "cost_at_twin_nearest": None, "twin_minus_nearest_cost": None,
           "winner_offset_px": None, "winner_grid_centre": None,
           "winner_subpixel": None, "winner_cost": None,
           "winner_second_cost": None, "winner_margin_native": None,
           "dist_winner_to_true_px": None, "dist_winner_to_twin_px": None}
    if surf.get("status") != "ok":
        return out
    offs = np.asarray(surf["offsets"], dtype=float)
    surface = np.asarray(surf["median_surface"], dtype=float)
    cx0, cy0 = int(surf["centre_x"]), int(surf["centre_y"])
    centres = np.stack([cx0 + offs[:, 0], cy0 + offs[:, 1]], axis=1)
    finite = np.isfinite(surface)
    out["n_finite_cells"] = int(finite.sum())
    true_arr = np.array([float(true_uv[0]), float(true_uv[1])])
    dist_true = np.linalg.norm(centres - true_arr[None, :], axis=1)
    nk = int(np.argmin(dist_true))          # nearest grid cell (first on ties)
    out["nearest_grid_centre"] = [_f(centres[nk][0]), _f(centres[nk][1])]
    out["dist_nearest_to_true_px"] = _f(float(dist_true[nk]))
    cost_nearest = _f(float(surface[nk])) if bool(finite[nk]) else None
    out["cost_nearest"] = cost_nearest
    # Best distinct rivals: >EXCLUSION_PX, truth-centred and nearest-cell-centred.
    far_t = finite & (dist_true > EXCLUSION_PX)
    if bool(far_t.any()):
        rk = int(np.argmin(np.where(far_t, surface, np.inf)))
        out["rival_cost_truthcentred"] = _f(float(surface[rk]))
        out["rival_centre_truthcentred"] = [_f(centres[rk][0]), _f(centres[rk][1])]
    dist_near = np.linalg.norm(centres - centres[nk][None, :], axis=1)
    far_n = finite & (dist_near > EXCLUSION_PX)
    if bool(far_n.any()):
        rk2 = int(np.argmin(np.where(far_n, surface, np.inf)))
        out["rival_cost_nearestcell"] = _f(float(surface[rk2]))
    if cost_nearest is not None and out["rival_cost_truthcentred"] is not None:
        out["margin_nearest"] = _f(out["rival_cost_truthcentred"] - cost_nearest)
    if cost_nearest is not None and out["rival_cost_nearestcell"] is not None:
        out["margin_nearestcell"] = _f(out["rival_cost_nearestcell"] - cost_nearest)
    if twin_uv is not None:
        tarr = np.array([float(twin_uv[0]), float(twin_uv[1])])
        tk = int(np.argmin(np.linalg.norm(centres - tarr[None, :], axis=1)))
        if bool(finite[tk]):
            out["cost_at_twin_nearest"] = _f(float(surface[tk]))
        if cost_nearest is not None and out["cost_at_twin_nearest"] is not None:
            out["twin_minus_nearest_cost"] = _f(
                out["cost_at_twin_nearest"] - cost_nearest)
    sel = select_winner(offs, surface, (cx0, cy0), float(step_px), SEARCH_R)
    if sel["best_k"] is not None:
        out["winner_offset_px"] = sel["best_offset_px"]
        out["winner_grid_centre"] = [_f(cx0 + sel["best_offset_px"][0]),
                                     _f(cy0 + sel["best_offset_px"][1])]
        out["winner_subpixel"] = sel["winner_subpixel"]
        out["winner_cost"] = sel["best_cost"]
        out["winner_second_cost"] = sel["second_cost"]
        out["winner_margin_native"] = sel["uniqueness_margin"]
        ws = sel["winner_subpixel"]
        out["dist_winner_to_true_px"] = _f(math.hypot(ws[0] - true_arr[0],
                                                      ws[1] - true_arr[1]))
        if twin_uv is not None:
            out["dist_winner_to_twin_px"] = _f(math.hypot(
                ws[0] - float(twin_uv[0]), ws[1] - float(twin_uv[1])))
    return out


def integer_parity(surf_b, surf_c):
    """Candidate half surface restricted to integer cells vs baseline."""
    out = {"max_abs_diff": None, "n_compared": 0, "mask_mismatch_n": 0,
           "mismatch": True}
    if surf_b.get("status") != "ok" or surf_c.get("status") != "ok":
        out["reason"] = "surface_not_ok"
        return out
    sub = integer_subgrid_indices(np.asarray(surf_c["offsets"], dtype=float))
    mb = np.asarray(surf_b["median_surface"], dtype=float)
    mh = np.asarray(surf_c["median_surface"], dtype=float)[sub]
    if len(mb) != len(mh):
        out["reason"] = "length_mismatch"
        return out
    fb, fh = np.isfinite(mb), np.isfinite(mh)
    both = fb & fh
    out["n_compared"] = int(both.sum())
    out["mask_mismatch_n"] = int(np.sum(fb != fh))
    mx = float(np.max(np.abs(mb[both] - mh[both]))) if bool(both.any()) else 0.0
    out["max_abs_diff"] = _f(mx)
    out["mismatch"] = bool(out["mask_mismatch_n"] > 0 or mx > 1e-9)
    return out


def _downstream(rec, true_uv, twin_uv):
    winner = rec.get("best_centre_subpixel")
    dt = dw = None
    if winner is not None:
        dt = _f(math.hypot(winner[0] - true_uv[0], winner[1] - true_uv[1]))
        dw = (_f(math.hypot(winner[0] - twin_uv[0], winner[1] - twin_uv[1]))
              if twin_uv is not None else None)
    loc = None if dt is None else bool(dt <= LOC_TOL_PX)
    cls = w48.classify_failure(rec, loc)
    recip = rec.get("reciprocal") or {}
    return {
        "category": cls["category"], "credible": bool(cls["credible"]),
        "credible_correct": bool(cls["category"] == "accepted_correct"),
        "accepted_wrong": bool(cls["category"] == "accepted_wrong"),
        "failure_category": cls["failure_category"],
        "winner_localized": loc,
        "at_twin": bool(dw is not None and dw <= LOC_TOL_PX
                        and (dt is None or dt > LOC_TOL_PX)),
        "dist_to_true_px": dt, "dist_to_twin_px": dw,
        "winner_subpixel": ([_f(winner[0]), _f(winner[1])] if winner is not None else None),
        "winner_grid_centre": rec.get("best_centre_grid"),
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


# ---------------------------------------------------------------------------
# Analytic mode (pre-freeze; no evaluation-cohort matcher scoring).
# ---------------------------------------------------------------------------

def _identity_fixture(true_uv=(32.5, 32.5), wrong_uv=None):
    rng = np.random.default_rng(1234)
    tile = w47._normalise_tile(w47._smooth_edge(rng.random((64, 64)), 3))
    cam = {"params9": [100.0, 100.0, 32.0, 32.0, 0, 0, 0, 0, 0],
           "R": np.eye(3).tolist(), "t": [0.0, 0.0, 0.0], "width": 64, "height": 64}
    P = np.array([(true_uv[0] - 32.0) / 100.0, (true_uv[1] - 32.0) / 100.0, 1.0])
    uv = wrong_uv if wrong_uv is not None else true_uv
    srcs = [{"view": 2 + j, "cam": cam, "lum": tile, "uv": uv} for j in range(3)]
    tgt = {"view": 1, "cam": cam, "lum": tile, "uv": None}
    return P, tgt, srcs


def _analytic_parity_fixture():
    P, tgt, srcs = _identity_fixture()
    n = np.array([0.0, 0.0, 1.0])
    sb = w46.forward_surface_warped(P, tgt, srcs, n)
    sh = forward_surface_warped_half(P, tgt, srcs, n)
    par = integer_parity(sb, sh)
    rec_b = w46.evaluate_pair_warped(P, tgt, srcs, n)
    rec_c = evaluate_pair_half(P, tgt, srcs, n)
    cls_b = w48.classify_failure(rec_b, True)
    loc_c = math.hypot(rec_c["best_centre_subpixel"][0] - 32.5,
                       rec_c["best_centre_subpixel"][1] - 32.5) <= LOC_TOL_PX
    cls_c = w48.classify_failure(rec_c, loc_c)
    # shuffled wrong templates at half phase
    _P2, _t2, srcs_w = _identity_fixture(wrong_uv=(42.5, 38.5))
    rec_w = evaluate_pair_half(P, tgt, srcs_w, n)
    loc_w = False
    if rec_w.get("best_centre_subpixel") is not None:
        loc_w = math.hypot(rec_w["best_centre_subpixel"][0] - 32.5,
                           rec_w["best_centre_subpixel"][1] - 32.5) <= LOC_TOL_PX
    cls_w = w48.classify_failure(rec_w, loc_w)
    return {"integer_parity": par,
            "baseline_credible": bool(rec_b.get("credible")),
            "baseline_category": cls_b["category"],
            "candidate_credible": bool(rec_c.get("credible")),
            "candidate_category": cls_c["category"],
            "candidate_winner_grid_centre": rec_c.get("best_centre_grid"),
            "shuffled_candidate_credible_correct": bool(
                cls_w["category"] == "accepted_correct"),
            "shuffled_candidate_category": cls_w["category"]}


def _analytic_surface_fixtures():
    out = {}
    # off-grid quadratic vertex recovery (interior)
    offs = half_offsets(8)
    surf = 0.2 + 0.3 * ((offs[:, 0] - 0.37) ** 2 + (offs[:, 1] + 0.13) ** 2)
    out["offgrid_vertex_0.37_-0.13"] = select_winner(offs, surf, (50, 50), 0.5)
    # boundary vertex
    surf_b = 0.2 + 0.3 * ((offs[:, 0] - 8.4) ** 2 + offs[:, 1] ** 2)
    out["boundary_vertex_8.4_0"] = select_winner(offs, surf_b, (50, 50), 0.5)
    # twin tie
    surf_t = np.full(len(offs), 0.90)
    idx = {(float(o[0]), float(o[1])): i for i, o in enumerate(offs)}
    surf_t[idx[(0.0, 0.0)]] = 0.20; surf_t[idx[(6.0, 0.0)]] = 0.20
    out["twin_tie_0_6"] = select_winner(offs, surf_t, (50, 50), 0.5)
    # wrong winner
    surf_w = np.full(len(offs), 0.90)
    surf_w[idx[(0.5, 0.5)]] = 0.40; surf_w[idx[(5.0, 0.0)]] = 0.10
    out["wrong_winner"] = select_winner(offs, surf_w, (50, 50), 0.5)
    return out


def _analytic_renderer_cases():
    out = {}
    assigns = fresh_assignments()
    for tag, assign in (("low", assigns[0]), ("high", assigns[-1])):
        geo = w47._geometry(assign)
        shift_phase_xy([geo["tgt_cam"]] + list(geo["src_cams"]), geo["true_uv"], (0.5, 0.5))
        geo["true_uv"] = w47._proj(geo["tgt_cam"], geo["P"])
        geo["twin_uv"] = w47._proj(geo["tgt_cam"], geo["P"] + geo["V"])
        rng = np.random.default_rng(np.random.SeedSequence([51999, assign["case_index"], 7]))
        fn = w48.make_fresh_texture("unique", "fine", rng, geo["period"])
        case_like = {"geo": geo, "texture_fn": fn}
        cam = geo["tgt_cam"]
        point = w50.render_plane_point(cam, case_like)
        imgs = {S: w50.render_plane_integrated_full(cam, case_like, S) for S in (1, 2, 4)}
        cxr, cyr = int(round(geo["true_uv"][0])), int(round(geo["true_uv"][1]))
        sl = (slice(max(0, cyr - 15), cyr + 16), slice(max(0, cxr - 15), cxr + 16))

        def rms(a, b, slc=None):
            x = a[slc] if slc else a; y = b[slc] if slc else b
            return _f(float(np.sqrt(np.mean((x - y) ** 2))))

        roi_img, _rd = w50.render_plane_integrated(cam, case_like, geo["true_uv"], S=2)
        x0, x1, y0, y1 = w50.roi_box(geo["true_uv"], point.shape)
        out[f"{tag}_fine"] = {
            "s1_vs_point_max_abs": _f(float(np.max(np.abs(imgs[1] - point)))),
            "rms_point_vs_s2_patch": rms(point, imgs[2], sl),
            "rms_s2_vs_s4_patch": rms(imgs[2], imgs[4], sl),
            "roi_vs_full_s2_max_abs_in_roi": _f(float(np.max(
                np.abs(roi_img[y0:y1, x0:x1] - imgs[2][y0:y1, x0:x1])))),
            "subcell_offsets_s2": subcell_offsets(2).tolist(),
        }
    return out


def _analytic_roi_bound():
    max_disp = 0.0
    for assign in fresh_assignments():
        geo = w47._geometry(assign)
        for cam in geo["src_cams"]:
            uv = w47._proj(cam, geo["P"])
            if uv is None:
                continue
            disp, ok, _cm = w46.displacements_between(
                cam, uv, geo["tgt_cam"], geo["P"], geo["normal"], PATCH_RADIUS)
            if bool(np.all(ok)):
                max_disp = max(max_disp, float(np.max(np.abs(disp))))
            # reverse direction (target patch back into this source camera)
            tuv = w47._proj(geo["tgt_cam"], geo["P"])
            if tuv is not None:
                disp2, ok2, _cm2 = w46.displacements_between(
                    geo["tgt_cam"], tuv, cam, geo["P"], geo["normal"], PATCH_RADIUS)
                if bool(np.all(ok2)):
                    max_disp = max(max_disp, float(np.max(np.abs(disp2))))
    bound = SEARCH_R + max_disp + 1.0
    return {"max_abs_disp_component_px_all_assignments": _f(max_disp),
            "conservative_sample_bound_px": _f(bound),
            "roi_half_px": ROI_HALF_PX,
            "bound_inside_roi": bool(bound < ROI_HALF_PX)}


def _analytic_eligibility_scan():
    counts = collections.Counter()
    reasons_counter = collections.Counter()
    margins = []
    for assign in fresh_assignments():
        gi = int(assign["case_index"])
        for phase_name in UNIQUE_PHASES:
            geo = build_geometry(assign, phase_name)
            src_uvs = [w47._proj(c, geo["P"]) for c in geo["src_cams"]]
            ok, reasons, metrics = _eligible(geo, src_uvs)
            counts[f"{phase_name}_{'eligible' if ok else 'ineligible'}"] += 1
            reasons_counter.update(reasons)
            if metrics.get("footprint_err_max_px") is not None:
                margins.append(metrics["footprint_err_max_px"])
    return {"counts_by_phase": dict(sorted(counts.items())),
            "ineligibility_reasons": dict(sorted(reasons_counter.items())),
            "footprint_err_max_overall_px": _f(max(margins)) if margins else None,
            "primary_eligible_if_scan_ok": {
                "fine_high_half": counts.get("half_eligible", 0) // 2,
                "note": "high geometries are half of assignments; per-phase "
                        "counts above pool low+high (24 each)"}}


def run_analytic(out_dir):
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    results = {
        "renderer_convergence": _analytic_renderer_cases(),
        "roi_bound": _analytic_roi_bound(),
        "parity_fixture": _analytic_parity_fixture(),
        "surface_fixtures": _analytic_surface_fixtures(),
        "eligibility_scan": _analytic_eligibility_scan(),
        "integrated_s": INTEGRATED_S, "roi_half_px": ROI_HALF_PX,
    }
    payload = {"schema": SCHEMA, "stage": "analytic_pre_freeze",
               "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "results": results,
               "timings_s": {"total_s": time.perf_counter() - t0}}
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
            raise W51Refusal(f"frozen-code hash mismatch for {rel}; refused fail-closed")


def check_preregistration(out_dir):
    path = Path(out_dir) / "PREREGISTRATION.json"
    if not path.exists():
        raise W51Refusal("PREREGISTRATION.json missing; refused fail-closed")
    prereg = json.loads(path.read_text(encoding="utf-8"))
    _check_hashes(prereg["code_sha256"])
    return prereg


def prereg_payload():
    return {
        "schema": SCHEMA, "stage": "preregistration",
        "task": ("W51 evaluation-only: ONE change to the frozen W46 baseline - "
                 "forward search grid densified to 0.5 px spacing over the same "
                 "+-8 px domain (all original cells included, same exclusion "
                 "in px, same tie priority extension, correct 0.5-spacing "
                 "parabolic refinement, all gates/reverse unchanged) - on fresh "
                 "disjoint W36-like 2x2-integrated, uint8-quantized synthetic "
                 "controls. No W49 filtering, no narrowing, no tuning."),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "frozen_before": ("analytic sign-off excepted (pre-freeze renderer/"
                          "parity/eligibility checks on separate seeds), any "
                          "evaluation-cohort rendering or scoring under this seed"),
        "code_sha256": _code_sha256(),
        "forbidden": ["retained-control rescored", "blind rows (W47 pairs.jsonl) opened",
                      "any matcher change beyond the frozen half-grid forward "
                      "search (thresholds/gates/reverse/geometric unchanged)",
                      "W49 area filtering or narrowing to predicted matches",
                      "parameter sweeps, tuning, retries after evaluation scoring",
                      "truth entering any sampler/template/search/gate (post-hoc "
                      "metrics, exact-true score and reverse-at-true only)",
                      "production edits, AGENTS.md edits, reconstruction",
                      "W5/real/reserved inputs, GPU/downloads/installs/deletes/commits/pushes"],
        "seed": SEED,
        "seed_disjoint_from": {"w47": 47047, "w48": 48048, "w49_stage_a": 49049,
                               "w50": 50050},
        "assignments": ("SeedSequence([51051,1]); 48 geoms, gi<24 low (level0 "
                        "12deg) else high (level2 62deg); brightness gi%3; "
                        "aim/direction/normal/azimuths/distances as w48 ranges"),
        "texture_seeds": "SeedSequence([51051, geom_id, tex_code]); tex_code = "
                         "{unique:11,periodic:22}+{smooth:3,fine:7}; identical "
                         "continuous tile function per (geom,kind,freq) across phases",
        "offgrid_phases": "SeedSequence([51051, geom_id, 999]); per-axis uniform "
                          "draws (x until valid, then y), each >=0.12 px from "
                          "every half-grid line (0/.5/1)",
        "design": {
            "planned_counts": _planned_counts(),
            "angles": {"low": "level0 12deg", "high": "level2 62deg"},
            "texture_kinds": list(TEXTURE_KINDS), "freqs": list(TEXTURE_FREQS),
            "unique_phases": list(UNIQUE_PHASES),
            "periodic_phases": list(PERIODIC_PHASES),
            "freq_note": "smooth=3 smoothing iters, fine=0 (w48)",
            "exact_plane": True, "distortion": False,
            "plane_used_by_matcher": "exact plane normal (w50/w48 probe style)",
            "target_brightness": "W47 BRIGHTNESS[gi%3] gain/offset on target "
                                 "integrated values, then clip+quantize",
            "periodic_definition": "texture exactly periodic along plane period "
                                   "vector; twin=P+V projects ~6px from true",
            "shuffled_definition": "unique half/offgrid cases rescored with "
                                    "source templates sampled at wrong point "
                                    "P+0.35*e1+0.10*e2 (w47 style); rendered "
                                    "images, P_pred, plane, search centre unchanged",
        },
        "eligibility": ("geometry-only, pre-scoring, per geom-phase, identical "
                        "for all combos: true/twin valid, twin distance "
                        "[4.5,7.5]px, centres >=SEARCH_R+PATCH_RADIUS+2 from "
                        "border, source projections + warp valid, true/twin "
                        "footprints inside image by >=1px, footprint transplant "
                        "error (ideal twin+disp vs exact X+V projection) median "
                        "<=0.35 and max <=0.75 px; ineligible geom-phases "
                        "excluded for every combo and counted, never back-filled"),
        "scorers": {
            "baseline": "w46.forward_surface_warped + w46.evaluate_pair_warped (frozen, imported)",
            "candidate": "w51.forward_surface_warped_half + w51.evaluate_pair_half "
                         "(this file; identical templates/displacements/gates/"
                         "reverse/geometric, 33x33 half-pixel forward grid)",
            "grid": "offsets dy outer/dx inner ascending, step 0.5 px, "
                    "-8..+8 both axes (1089 centres vs baseline 289); integer "
                    "subsequence == baseline grid order; argmin first minimum",
            "refinement": "parabola through +-0.5 px neighbours, vertex clamped "
                          "+-0.5 px/axis; missing neighbour at grid boundary "
                          "-> 0 on that axis (w45 mirror)",
            "gates": "cost<=0.50 median, >=2 views <=0.60, uniqueness margin "
                     ">=0.05 over >3.0px rivals (px), interior |off|<8px, "
                     "w46 warped reverse cycle, w45 geometric - all frozen",
            "exact_true_posthoc": "score_centre_exact at exact subpixel truth, "
                                  "computed after both searches; never in search",
            "reverse_at_true_diagnostic": "w46.reverse_cycle_search_warped at "
                                          "exact truth, unique cases only, post-hoc",
        },
        "renderer": {
            "integrated": "S=2 midpoint subcells (centres +-0.25px) over the "
                          "continuous texture field through undistort->ray->"
                          "plane, 2x2 block average (w29 supersample=2 "
                          "geometry), ROI halfwidth 24px, outside ROI = point "
                          "fill (analytic bound SEARCH_R+max|disp|+1 < 24)",
            "quantization": "round(clip(v,0,1)*255)/255 on every rendered image; "
                            "target affine applied to integrated values before "
                            "its quantization",
            "convergence_pre_freeze": "analytic: S=1 vs point identity, "
                                      "point-vs-S2 and S2-vs-S4 patch RMS, "
                                      "ROI vs full S=2 identity on ROI pixels",
        },
        "diagnostic_definitions": {
            "credible_correct": "w48.classify_failure category accepted_correct "
                                "(credible and winner within 2px of exact truth)",
            "credible_any": "native credible flag (negatives: any credible "
                            "counts as false accept, incl. at true/twin centre)",
            "cost_nearest": "median surface at nearest grid cell to exact truth "
                             "(per method's own grid)",
            "margin_nearest": "best rival cost (finite cells >3.0px from exact "
                              "truth) minus cost_nearest",
            "margin_nearestcell": "best rival cost (finite cells >3.0px from "
                                  "nearest cell) minus cost_nearest",
            "grid_phase_distance": "Euclidean distance from exact truth to "
                                   "nearest grid cell (by method)",
            "twin": "cost at twin nearest cell minus cost_nearest",
        },
        "pass_rule_and_verdict": {
            "primary_strata": ["unique/fine/high/half", "unique/fine/high/offgrid"],
            "primary_requires": "eligible n>=20 AND candidate credible-correct "
                                "fraction>=0.50 AND candidate credible-correct n "
                                "> paired baseline n (strict), independently "
                                "in each primary stratum",
            "pooled_unique_requires": "candidate credible-correct n >= baseline "
                                      "n AND candidate accepted-wrong n <= "
                                      "baseline n (pooled unique)",
            "negatives_require": "candidate credible-any fraction <=0.10 for "
                                 "periodic and for shuffled (each kind)",
            "headline_precedence": [
                "MEASUREMENT_INVALID_PARITY_MISMATCH if any paired integer-"
                "parity mismatch (mask or >1e-9) in the evaluation records",
                "INCONCLUSIVE_SUPPORT if either primary stratum n<20",
                "PASS_HALF_GRID_RESCUE if all pass-rule items hold",
                "FAIL_HALF_GRID_NO_RESCUE otherwise"],
            "note": "all underlying counts/medians reported regardless of headline",
        },
        "summaries_frozen": [
            "primary strata + pooled unique + cells by angle/freq/phase/kind",
            "paired baseline-vs-candidate credible-correct discordants",
            "negatives per kind (credible-any, credible at true/twin/other)",
            "margins vs grid phase: cost_nearest, cost_exact gap, margin_nearest "
            "and margin_nearestcell medians by phase (int/half/offgrid)",
            "reverse acceptance: native reciprocal pass among evaluated + "
            "reverse-at-true pass (unique)",
            "integer-parity mismatch counts/max diff; overhead timings and "
            "candidate/baseline score-time ratio; category transitions",
        ],
        "commands": [
            "python -m pytest tests/tools/test_w51_half_grid.py -q",
            "python tools/w51_half_grid.py --mode analytic --out D:/ARCMesh/W51-half-grid-20261212",
            "python tools/w51_half_grid.py --mode preregister --out D:/ARCMesh/W51-half-grid-20261212",
            "python tools/w51_half_grid.py --mode evaluation --out D:/ARCMesh/W51-half-grid-20261212",
            "python tools/w51_half_grid.py --mode report --out D:/ARCMesh/W51-half-grid-20261212",
        ],
    }


def write_preregistration(out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "PREREGISTRATION.json"
    if path.exists():
        raise W51Refusal("PREREGISTRATION.json already exists; a freeze is never overwritten")
    payload = prereg_payload()
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8")
    return payload


# ---------------------------------------------------------------------------
# Paired case scoring.
# ---------------------------------------------------------------------------

def _render_case_images(geo, case_like, src_uvs, true_uv, gain_offset):
    """W36-like images: sources quantized integrated; target integrated,
    affine brightness, clip+quantize. Returns (src_entries, tgt_entry,
    target_roi_rms_diff_pre_quantization)."""
    src_entries = []
    for j, cam in enumerate(geo["src_cams"]):
        raw, _rms = w50.render_plane_integrated(cam, case_like, src_uvs[j], S=INTEGRATED_S)
        src_entries.append({"view": 2 + j, "cam": cam,
                            "lum": quantize255(raw), "uv": src_uvs[j]})
    tgt_raw, rms_diff = w50.render_plane_integrated(
        geo["tgt_cam"], case_like, true_uv, S=INTEGRATED_S)
    gain, offset = gain_offset
    tgt_lum = quantize255(np.clip(gain * tgt_raw + offset, 0.0, 1.0))
    tgt = {"view": 1, "cam": geo["tgt_cam"], "lum": tgt_lum, "uv": None}
    return src_entries, tgt, rms_diff


def _score_rendered(meta, geo, src_entries, tgt_entry, render_s, roi_rms):
    """Paired baseline+candidate scoring of one rendered case. Scorers
    take no truth; truth enters only in metrics/labelling afterwards and
    in the post-search exact-true score."""
    P = geo["P"]; n_exact = geo["normal"]
    true_uv = geo["true_uv"]; twin_uv = geo["twin_uv"]
    case_kind = meta["case_kind"]

    def run(method):
        t = time.perf_counter()
        if method == "baseline":
            surf = w46.forward_surface_warped(P, tgt_entry, src_entries, n_exact)
            t_fwd = time.perf_counter() - t
            t = time.perf_counter()
            rec = w46.evaluate_pair_warped(P, tgt_entry, src_entries, n_exact)
            t_eval = time.perf_counter() - t
            step = 1.0
        else:
            surf = forward_surface_warped_half(P, tgt_entry, src_entries, n_exact)
            t_fwd = time.perf_counter() - t
            t = time.perf_counter()
            rec = evaluate_pair_half(P, tgt_entry, src_entries, n_exact)
            t_eval = time.perf_counter() - t
            step = HALF_STEP_PX
        metrics = surface_metrics(surf, true_uv, twin_uv, step)
        down = _downstream(rec, true_uv, twin_uv)
        return surf, {"metrics": metrics, "downstream": down,
                      "score_time_s": {"forward": _f(t_fwd), "evaluate": _f(t_eval)}}

    surf_b, entry_b = run("baseline")
    surf_c, entry_c = run("candidate")
    # Post-hoc only, after both searches: exact-true forward cost + parity.
    exact_true = None
    if case_kind in ("unique", "periodic"):
        ex = score_centre_exact(P, tgt_entry, src_entries, n_exact, true_uv)
        exact_true = {"cost": ex["cost"], "n_valid": ex["n_valid"],
                      "n_agree": ex["n_agree"],
                      "per_view_costs": ex["per_view_costs"]}
    parity = integer_parity(surf_b, surf_c)
    rev_true = None
    t_rev = 0.0
    if case_kind == "unique":
        t = time.perf_counter()
        rev = w46.reverse_cycle_search_warped(true_uv, tgt_entry, src_entries, P, n_exact)
        t_rev = time.perf_counter() - t
        rev_true = _reverse_summary(rev)
    rec_out = {
        **meta,
        "true_uv": [_f(true_uv[0]), _f(true_uv[1])],
        "twin_uv": [_f(twin_uv[0]), _f(twin_uv[1])],
        "renderer_roi_rms_diff_target": roi_rms,
        "render_time_s": _f(render_s),
        "baseline": entry_b, "candidate": entry_c,
        "exact_true": exact_true,
        "paired_parity": parity,
        "reverse_at_true": rev_true,
        "reverse_at_true_time_s": _f(t_rev),
    }
    return rec_out


def run_evaluation(out_dir):
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    check_preregistration(out_dir)
    diag_path = out_dir / "diagnostic.jsonl"
    summ_path = out_dir / "summary.json"
    if diag_path.exists() or summ_path.exists():
        raise W51Refusal("evaluation outputs already exist; no retries (frozen run)")
    out_dir.mkdir(parents=True, exist_ok=True)
    assignments = fresh_assignments()
    exclusions = []
    shuffled_exclusions = []
    records = []
    timings = collections.defaultdict(float)
    fh = diag_path.open("w", encoding="utf-8")
    try:
        for assign in assignments:
            gi = int(assign["case_index"])
            gain, offset = w47.BRIGHTNESS[assign["brightness_index"]]
            # geometry cache per phase-name for this geom
            geom_cache = {}
            for phase_name in UNIQUE_PHASES:
                geo = build_geometry(assign, phase_name)
                src_uvs = [w47._proj(c, geo["P"]) for c in geo["src_cams"]]
                ok, reasons, emetrics = _eligible(geo, src_uvs)
                geom_cache[phase_name] = (geo, src_uvs, ok, reasons, emetrics)
                if not ok:
                    planned = 2 * len(TEXTURE_FREQS)  # unique freqs
                    if phase_name in PERIODIC_PHASES:
                        planned += 2 * len(TEXTURE_FREQS)  # periodic + shuffled scoring
                    exclusions.append({
                        "geom_id": gi, "phase": phase_name,
                        "angle_label": ANGLE_LABEL[int(assign["angle_level"])],
                        "reasons": reasons,
                        "planned_cases_excluded": int(planned)})
            for phase_name in UNIQUE_PHASES:
                geo, src_uvs, ok, _reasons, _em = geom_cache[phase_name]
                if not ok:
                    continue
                fx, fy = phase_frac_xy(gi, phase_name)
                meta_base = {
                    "geom_id": gi, "angle_level": int(assign["angle_level"]),
                    "angle_label": ANGLE_LABEL[int(assign["angle_level"])],
                    "angle_design_deg": float(w47.ANGLE_OFFSETS_DEG[int(assign["angle_level"])]),
                    "phase": phase_name, "phase_frac_xy": [_f(fx), _f(fy)],
                    "brightness_index": int(assign["brightness_index"]),
                    "brightness_gain": float(gain), "brightness_offset": float(offset),
                }
                # unique for all phases; periodic for half/offgrid
                case_specs = [("unique", phase_name)]
                if phase_name in PERIODIC_PHASES:
                    case_specs.append(("periodic", phase_name))
                for tex_kind, _ph in case_specs:
                    for tex_freq in TEXTURE_FREQS:
                        tex_code = ({"unique": 11, "periodic": 22}[tex_kind]
                                    + {"smooth": 3, "fine": 7}[tex_freq])
                        rng = np.random.default_rng(np.random.SeedSequence(
                            [SEED, gi, tex_code]))
                        fn = w48.make_fresh_texture(tex_kind, tex_freq, rng, geo["period"])
                        case_like = {"geo": geo, "texture_fn": fn}
                        tr = time.perf_counter()
                        src_entries, tgt_entry, roi_rms = _render_case_images(
                            geo, case_like, src_uvs, geo["true_uv"], (gain, offset))
                        render_s = time.perf_counter() - tr
                        meta = {**meta_base, "case_kind": tex_kind,
                                "texture_kind": tex_kind, "texture_freq": tex_freq}
                        rec = _score_rendered(meta, geo, src_entries, tgt_entry,
                                              render_s, roi_rms)
                        records.append(rec)
                        fh.write(json.dumps(rec, sort_keys=True, allow_nan=False) + "\n")
                        fh.flush()
                        timings["render_s"] += float(render_s)
                        for method in ("baseline", "candidate"):
                            st = rec[method]["score_time_s"]
                            timings[f"{method}_forward_s"] += float(st["forward"] or 0.0)
                            timings[f"{method}_evaluate_s"] += float(st["evaluate"] or 0.0)
                        timings["reverse_at_true_s"] += float(rec["reverse_at_true_time_s"] or 0.0)
                        # shuffled negative matched to unique half/offgrid
                        if tex_kind == "unique" and phase_name in PERIODIC_PHASES:
                            wrong_P = geo["P"] + 0.35 * geo["e1"] + 0.10 * geo["e2"]
                            wrong_uvs = [w47._proj(c, wrong_P) for c in geo["src_cams"]]
                            if any(u is None for u in wrong_uvs):
                                shuffled_exclusions.append({
                                    "geom_id": gi, "phase": phase_name,
                                    "texture_freq": tex_freq,
                                    "reasons": ["wrong_projection_invalid"]})
                            else:
                                sh_src = [{"view": e["view"], "cam": e["cam"],
                                           "lum": e["lum"], "uv": wrong_uvs[j]}
                                          for j, e in enumerate(src_entries)]
                                meta_sh = {**meta_base, "case_kind": "shuffled",
                                           "texture_kind": "shuffled",
                                           "texture_freq": tex_freq}
                                rec_sh = _score_rendered(meta_sh, geo, sh_src, tgt_entry,
                                                         0.0, roi_rms)
                                records.append(rec_sh)
                                fh.write(json.dumps(rec_sh, sort_keys=True,
                                                    allow_nan=False) + "\n")
                                fh.flush()
                                for method in ("baseline", "candidate"):
                                    st = rec_sh[method]["score_time_s"]
                                    timings[f"{method}_forward_s"] += float(st["forward"] or 0.0)
                                    timings[f"{method}_evaluate_s"] += float(st["evaluate"] or 0.0)
    finally:
        fh.close()
    timings["total_s"] = time.perf_counter() - t0
    summary = summarise(records, exclusions)
    result = {"schema": SCHEMA, "stage": "evaluation_fresh_paired",
              "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "seed": SEED, "n_records": len(records),
              "n_exclusions": len(exclusions), "exclusions": exclusions,
              "shuffled_exclusions": shuffled_exclusions,
              "timings_s": dict(timings),
              "summary": summary, "verdict": summary["verdict"]}
    summ_path.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
                         encoding="utf-8")
    return result


# ---------------------------------------------------------------------------
# Summary (pure over records; unit-tested on fabricated records).
# ---------------------------------------------------------------------------

def _cell(rows):
    def med(method, field):
        return _median([r[method]["metrics"].get(field) for r in rows])

    def gap(method):
        vals = []
        for r in rows:
            ex = (r.get("exact_true") or {}).get("cost")
            cn = r[method]["metrics"].get("cost_nearest")
            if ex is not None and cn is not None:
                vals.append(cn - ex)
        return _median(vals)

    def cnt(method, key):
        return int(sum(1 for r in rows if r[method]["downstream"].get(key)))

    cand_cc = cnt("candidate", "credible_correct")
    base_cc = cnt("baseline", "credible_correct")
    return {
        "n": len(rows),
        "candidate_credible_correct": _frac(cand_cc, len(rows)),
        "baseline_credible_correct": _frac(base_cc, len(rows)),
        "candidate_minus_baseline_credible_correct_n": cand_cc - base_cc,
        "strict_improvement_candidate": bool(cand_cc > base_cc),
        "candidate_accepted_wrong": _frac(cnt("candidate", "accepted_wrong"), len(rows)),
        "baseline_accepted_wrong": _frac(cnt("baseline", "accepted_wrong"), len(rows)),
        "candidate_credible_any": _frac(cnt("candidate", "credible"), len(rows)),
        "baseline_credible_any": _frac(cnt("baseline", "credible"), len(rows)),
        "candidate_localized": _frac(
            sum(1 for r in rows if r["candidate"]["downstream"].get("winner_localized") is True),
            len(rows)),
        "baseline_localized": _frac(
            sum(1 for r in rows if r["baseline"]["downstream"].get("winner_localized") is True),
            len(rows)),
        "cost_nearest_median_candidate": med("candidate", "cost_nearest"),
        "cost_nearest_median_baseline": med("baseline", "cost_nearest"),
        "cost_exact_true_median": _median(
            [(r.get("exact_true") or {}).get("cost") for r in rows]),
        "cost_nearest_minus_exact_median_candidate": gap("candidate"),
        "cost_nearest_minus_exact_median_baseline": gap("baseline"),
        "margin_nearest_median_candidate": med("candidate", "margin_nearest"),
        "margin_nearest_median_baseline": med("baseline", "margin_nearest"),
        "margin_nearestcell_median_candidate": med("candidate", "margin_nearestcell"),
        "margin_nearestcell_median_baseline": med("baseline", "margin_nearestcell"),
        "grid_phase_dist_median_candidate": med("candidate", "dist_nearest_to_true_px"),
        "grid_phase_dist_median_baseline": med("baseline", "dist_nearest_to_true_px"),
        "categories_candidate": dict(sorted(collections.Counter(
            r["candidate"]["downstream"]["category"] for r in rows).items())),
        "categories_baseline": dict(sorted(collections.Counter(
            r["baseline"]["downstream"]["category"] for r in rows).items())),
    }


def _discordants(rows):
    both = cand_only = base_only = neither = 0
    gains_from = collections.Counter(); losses_to = collections.Counter()
    for r in rows:
        c = bool(r["candidate"]["downstream"]["credible_correct"])
        b = bool(r["baseline"]["downstream"]["credible_correct"])
        if c and b:
            both += 1
        elif c:
            cand_only += 1
            gains_from[r["baseline"]["downstream"]["category"]] += 1
        elif b:
            base_only += 1
            losses_to[r["candidate"]["downstream"]["category"]] += 1
        else:
            neither += 1
    return {"both": both, "candidate_only": cand_only, "baseline_only": base_only,
            "neither": neither, "gains_from_baseline_categories": dict(sorted(gains_from.items())),
            "losses_to_candidate_categories": dict(sorted(losses_to.items()))}


def summarise(records, exclusions=None):
    exclusions = exclusions or []
    unique = [r for r in records if r.get("case_kind") == "unique"]
    periodic = [r for r in records if r.get("case_kind") == "periodic"]
    shuffled = [r for r in records if r.get("case_kind") == "shuffled"]

    def is_primary(rows, phase):
        return [r for r in rows if r.get("texture_freq") == "fine"
                and r.get("angle_label") == "high" and r.get("phase") == phase]

    p_half = is_primary(unique, "half")
    p_off = is_primary(unique, "offgrid")
    pooled_unique = _cell(unique)
    cells = {}
    keys = sorted({(r.get("case_kind"), r.get("angle_label"), r.get("texture_freq"),
                    r.get("phase")) for r in records}, key=str)
    for key in keys:
        kc, ka, kf, kp = key
        cells[f"{kc}/{ka}/{kf}/{kp}"] = _cell(
            [r for r in records if r.get("case_kind") == kc
             and r.get("angle_label") == ka and r.get("texture_freq") == kf
             and r.get("phase") == kp])

    def neg_cell(rows):
        cand_any = int(sum(1 for r in rows if r["candidate"]["downstream"].get("credible")))
        base_any = int(sum(1 for r in rows if r["baseline"]["downstream"].get("credible")))
        return {
            "n": len(rows),
            "candidate_credible_any": _frac(cand_any, len(rows)),
            "baseline_credible_any": _frac(base_any, len(rows)),
            "candidate_credible_at_true": int(sum(
                1 for r in rows if r["candidate"]["downstream"].get("credible")
                and r["candidate"]["downstream"].get("winner_localized") is True)),
            "candidate_credible_at_twin": int(sum(
                1 for r in rows if r["candidate"]["downstream"].get("credible")
                and r["candidate"]["downstream"].get("at_twin"))),
            "candidate_credible_other": int(sum(
                1 for r in rows if r["candidate"]["downstream"].get("credible")
                and r["candidate"]["downstream"].get("winner_localized") is not True
                and not r["candidate"]["downstream"].get("at_twin"))),
            "candidate_categories": dict(sorted(collections.Counter(
                r["candidate"]["downstream"]["category"] for r in rows).items())),
            "baseline_categories": dict(sorted(collections.Counter(
                r["baseline"]["downstream"]["category"] for r in rows).items())),
        }

    neg = {"periodic": neg_cell(periodic), "shuffled": neg_cell(shuffled)}

    # parity
    par_rows = [r.get("paired_parity") or {} for r in records]
    parity_mismatch_n = int(sum(1 for p in par_rows if p.get("mismatch")))
    diffs = [float(p["max_abs_diff"]) for p in par_rows
             if p.get("max_abs_diff") is not None]
    parity_max = _f(max(diffs)) if diffs else None

    # reverse acceptance (native, among evaluated) + reverse-at-true (unique)
    def recip_stats(rows, method):
        ev = [r for r in rows if r[method]["downstream"].get("reciprocal_evaluated")]
        ok = int(sum(1 for r in ev if r[method]["downstream"].get("reciprocal_ok")))
        return {"evaluated_n": len(ev), "pass_n": ok,
                "pass_fraction_of_evaluated": _frac(ok, len(ev))["fraction"]}

    rev_true_rows = [r for r in unique if r.get("reverse_at_true") is not None]
    rev_true_pass = int(sum(1 for r in rev_true_rows if r["reverse_at_true"].get("ok")))

    # overhead from per-record score times (fabricated records may lack them)
    def time_totals(method):
        fwd = sum(float((r[method].get("score_time_s") or {}).get("forward") or 0.0)
                  for r in records)
        ev = sum(float((r[method].get("score_time_s") or {}).get("evaluate") or 0.0)
                 for r in records)
        return fwd, ev

    bf, be = time_totals("baseline")
    cf, ce = time_totals("candidate")
    overhead = {
        "cells_baseline": 289, "cells_candidate": 1089, "cell_ratio": _f(1089 / 289),
        "baseline_forward_s_sum": _f(bf), "baseline_evaluate_s_sum": _f(be),
        "candidate_forward_s_sum": _f(cf), "candidate_evaluate_s_sum": _f(ce),
        "candidate_over_baseline_forward_plus_evaluate": (
            _f((cf + ce) / (bf + be)) if (bf + be) > 0 else None),
    }

    c_half, c_off = _cell(p_half), _cell(p_off)
    gates = {
        "measurement_parity_ok": bool(parity_mismatch_n == 0),
        "primary_half_n_ge_20": bool(c_half["n"] >= PRIMARY_MIN_N),
        "primary_half_frac_ge_0.50": bool(
            (c_half["candidate_credible_correct"]["fraction"] or 0) >= PRIMARY_MIN_FRACTION),
        "primary_half_strict_improvement": bool(c_half["strict_improvement_candidate"]),
        "primary_offgrid_n_ge_20": bool(c_off["n"] >= PRIMARY_MIN_N),
        "primary_offgrid_frac_ge_0.50": bool(
            (c_off["candidate_credible_correct"]["fraction"] or 0) >= PRIMARY_MIN_FRACTION),
        "primary_offgrid_strict_improvement": bool(c_off["strict_improvement_candidate"]),
        "pooled_unique_no_loss": bool(
            pooled_unique["candidate_minus_baseline_credible_correct_n"] >= 0),
        "pooled_unique_no_accepted_wrong_increase": bool(
            pooled_unique["candidate_accepted_wrong"]["n"]
            <= pooled_unique["baseline_accepted_wrong"]["n"]),
        "periodic_candidate_credible_any_le_0.10": bool(
            (neg["periodic"]["candidate_credible_any"]["fraction"] or 0)
            <= NEGATIVE_MAX_FRACTION and neg["periodic"]["n"] > 0),
        "shuffled_candidate_credible_any_le_0.10": bool(
            (neg["shuffled"]["candidate_credible_any"]["fraction"] or 0)
            <= NEGATIVE_MAX_FRACTION and neg["shuffled"]["n"] > 0),
    }
    if not gates["measurement_parity_ok"]:
        headline = "MEASUREMENT_INVALID_PARITY_MISMATCH"
    elif not (gates["primary_half_n_ge_20"] and gates["primary_offgrid_n_ge_20"]):
        headline = "INCONCLUSIVE_SUPPORT"
    elif all(gates.values()):
        headline = "PASS_HALF_GRID_RESCUE"
    else:
        headline = "FAIL_HALF_GRID_NO_RESCUE"

    verdict = {"headline": headline, "gates": gates,
               "primary_fine_high_half": c_half,
               "primary_fine_high_offgrid": c_off,
               "pooled_unique": pooled_unique,
               "negatives": neg}
    return {
        "n_records": len(records),
        "n_unique": len(unique), "n_periodic": len(periodic), "n_shuffled": len(shuffled),
        "n_exclusions": len(exclusions),
        "cells": cells,
        "primary_fine_high_half": c_half,
        "primary_fine_high_offgrid": c_off,
        "pooled_unique": pooled_unique,
        "pooled_unique_offgrid": _cell([r for r in unique if r.get("phase") == "offgrid"]),
        "unique_fine_high_by_phase": {
            ph: _cell([r for r in unique if r.get("texture_freq") == "fine"
                       and r.get("angle_label") == "high" and r.get("phase") == ph])
            for ph in UNIQUE_PHASES},
        "negatives": neg,
        "discordants_primary_half": _discordants(p_half),
        "discordants_primary_offgrid": _discordants(p_off),
        "discordants_pooled_unique": _discordants(unique),
        "parity": {"mismatch_n": parity_mismatch_n,
                   "max_abs_diff_overall": parity_max,
                   "n_records_checked": len(par_rows)},
        "reverse": {
            "candidate_native": recip_stats(unique + periodic, "candidate"),
            "baseline_native": recip_stats(unique + periodic, "baseline"),
            "reverse_at_true_unique_pass": _frac(rev_true_pass, len(rev_true_rows)),
        },
        "overhead": overhead,
        "verdict": verdict,
    }


# ---------------------------------------------------------------------------
# Report mode.
# ---------------------------------------------------------------------------

def _write_sums(out_dir, names):
    lines = []
    for name in names:
        p = Path(out_dir) / name
        if p.exists():
            lines.append(f"{_sha256(p)} *{name}")
    (Path(out_dir) / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n",
                                                  encoding="utf-8")


def build_report(out_dir):
    out_dir = Path(out_dir)
    summ_path = out_dir / "summary.json"
    if summ_path.exists():
        result = json.loads(summ_path.read_text(encoding="utf-8"))
        summary = result["summary"]
        timings = result.get("timings_s") or {}
        exclusions = result.get("exclusions") or []
    else:
        records = [json.loads(l) for l in
                   (out_dir / "diagnostic.jsonl").read_text(encoding="utf-8").splitlines()
                   if l.strip()]
        summary = summarise(records, [])
        timings = {}
        exclusions = []
    v = summary["verdict"]
    ph, po = v["primary_fine_high_half"], v["primary_fine_high_offgrid"]
    pu = v["pooled_unique"]
    neg = v["negatives"]
    lines = [
        "# W51 half-grid forward search — evaluation report (generated)",
        "",
        f"Verdict: **{v['headline']}**.",
        "",
        f"- Records: {summary['n_records']} (unique {summary['n_unique']}, "
        f"periodic {summary['n_periodic']}, shuffled {summary['n_shuffled']}); "
        f"geom-phase exclusions {summary['n_exclusions']}.",
        f"- Primary fine/high/half: candidate credible-correct "
        f"{ph['candidate_credible_correct']['n']}/{ph['n']} "
        f"({ph['candidate_credible_correct']['fraction']}) vs baseline "
        f"{ph['baseline_credible_correct']['n']}/{ph['n']}.",
        f"- Primary fine/high/offgrid: candidate "
        f"{po['candidate_credible_correct']['n']}/{po['n']} "
        f"({po['candidate_credible_correct']['fraction']}) vs baseline "
        f"{po['baseline_credible_correct']['n']}/{po['n']}.",
        f"- Pooled unique: candidate {pu['candidate_credible_correct']['n']} vs "
        f"baseline {pu['baseline_credible_correct']['n']}; accepted-wrong "
        f"candidate {pu['candidate_accepted_wrong']['n']} vs baseline "
        f"{pu['baseline_accepted_wrong']['n']}.",
        f"- Periodic candidate credible-any: "
        f"{neg['periodic']['candidate_credible_any']['n']}/{neg['periodic']['n']} "
        f"({neg['periodic']['candidate_credible_any']['fraction']}); shuffled: "
        f"{neg['shuffled']['candidate_credible_any']['n']}/{neg['shuffled']['n']} "
        f"({neg['shuffled']['candidate_credible_any']['fraction']}).",
        f"- Integer parity mismatches: {summary['parity']['mismatch_n']} "
        f"(max diff {summary['parity']['max_abs_diff_overall']}).",
        f"- Overhead candidate/baseline (forward+evaluate): "
        f"{summary['overhead']['candidate_over_baseline_forward_plus_evaluate']}.",
        f"- Timings (s): {timings}",
        "",
        "Frozen gates:",
    ]
    for k, val in v["gates"].items():
        lines.append(f"  - {k}: {val}")
    lines += ["", "See summary.json for full cells, margins vs grid phase, "
              "reverse acceptance and discordants."]
    report = "\n".join(lines) + "\n"
    (out_dir / "REPORT.md").write_text(report, encoding="utf-8")
    _write_sums(out_dir, ["PREREGISTRATION.json", "analytic.json",
                          "diagnostic.jsonl", "summary.json", "REPORT.md"])
    return {"verdict": v["headline"], "report": report}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", required=True,
                    choices=["analytic", "preregister", "evaluation", "report"])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    if args.mode == "analytic":
        res = run_analytic(args.out)
        print(json.dumps({"mode": "analytic", "timings_s": res["timings_s"]}, indent=2))
    elif args.mode == "preregister":
        res = write_preregistration(args.out)
        print(json.dumps({"mode": "preregister", "seed": res["seed"],
                          "planned": res["design"]["planned_counts"]}, indent=2))
    elif args.mode == "evaluation":
        res = run_evaluation(args.out)
        print(json.dumps({"mode": "evaluation", "verdict": res["verdict"],
                          "n_records": res["n_records"],
                          "timings_s": res["timings_s"]}, indent=2))
    elif args.mode == "report":
        res = build_report(args.out)
        print(json.dumps({"mode": "report", "verdict": res["verdict"]}, indent=2))
    print(f"# wall_s={time.perf_counter() - t0:.2f} mode={args.mode}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
