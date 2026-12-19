#!/usr/bin/env python3
"""W48 evaluation-only attribution of warped-correspondence control failures.

Question (from W47): under the frozen W46 warped matcher, blind endpoint
42/107 < 50% with 44 uniqueness and 14 reciprocal failures on the subset.
W48 diagnoses, on RETAINED CONTROLS ONLY, why accepted-correct positives
are lost.  It never opens blind rows, never rescores retained pairs,
never changes the matcher/thresholds/gates, and never reruns W46/W47.

Retained inputs (allowlist, hash-verified read-only):
  D:/ARCMesh/W46-warped-correspondence-20261212/controls_pairs.jsonl
  D:/ARCMesh/W47-repeat-validity-20261212/controls_pairs.jsonl

Fresh deterministic synthetic paired probes (new seed) isolate, at fixed
geometry: image sampling/aliasing (texture frequency x subpixel phase),
plane error (exact vs 4-degree-perturbed normal, images identical), and
photometric change (target affine/gamma/blur, images paired).  Matched
physically-periodic negatives distinguish genuine-repeat rejection from
correct-localised uniqueness rejection.  An analytic mode checks identity
warp, flat/shuffled rejection and the W46 axis-aligned plant seam in a
controlled fixture.  Gate order in w46.evaluate_pair_warped short-circuits:
cost/agree -> uniqueness -> interior -> reciprocal -> geometric.  Records
therefore carry explicit evaluated/not-evaluated flags; no downstream
failure is ever inferred for a record rejected upstream.

Modes: preregister | analyze | analytic | probes | report.
Outputs only under D:/ARCMesh/W48-attribution-20261212/.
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

SCHEMA = "arcmesh-w48-attribution-v1"
REPO = Path(__file__).resolve().parents[1]
DEFAULT_OUT = Path("D:/ARCMesh/W48-attribution-20261212")

W46_ROOT = Path("D:/ARCMesh/W46-warped-correspondence-20261212")
W47_ROOT = Path("D:/ARCMesh/W47-repeat-validity-20261212")
RETAINED_PATHS = {
    "w46": W46_ROOT / "controls_pairs.jsonl",
    "w47": W47_ROOT / "controls_pairs.jsonl",
}

UNIQUENESS_MARGIN = w46.UNIQUENESS_MARGIN
LOC_TOL_PX = w46.LOC_TOL_PX
SEARCH_R = w46.SEARCH_R
PATCH_RADIUS = w46.PATCH_RADIUS

# --------------------------- frozen W48 design ---------------------------
SEED = 48048
N_GEOMS = 24                      # 12 low-angle (12 deg), 12 high (62 deg)
ANGLE_LEVELS = (0, 2)             # indexes into w47.ANGLE_OFFSETS_DEG
TEXTURE_KINDS = ("unique", "periodic")
TEXTURE_FREQS = ("smooth", "fine")          # smoothing iterations 3 vs 0
PHASES_FRESH = {"int": 0.05, "half": 0.50}  # desired frac of true centre
PLANE_PERTURB_DEG = 4.0
PHOTO_UNIQUE = ("identity", "affine", "gamma", "blur")
PHOTO_PERIODIC = ("identity", "blur")
SMOOTH_ITERS = {"smooth": 3, "fine": 0}

ANGLE_BINS = ((0.0, 20.0), (20.0, 40.0), (40.0, 60.0), (60.0, math.inf))
SV_MIN_BINS = ((0.8, math.inf), (0.5, 0.8), (0.0, 0.5))
WARP_DEV_BINS = ((0.0, 0.5), (0.5, 1.5), (1.5, 3.0), (3.0, math.inf))
ANISO_BINS = ((1.0, 1.3), (1.3, 2.0), (2.0, math.inf))
PHASE_ERR_BINS = ((0.0, 0.15), (0.15, 0.35), (0.35, 0.501))
PRED_ERR_BINS = ((0.0, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, math.inf))
NTEMPL_BINS = ((0.0, 3.5), (3.5, 5.5), (5.5, math.inf))
MARGIN_BINS = ((0.0, 0.02), (0.02, 0.05), (0.05, 0.15), (0.15, math.inf))

# Frozen decision-rule thresholds for hypotheses H1..H6 (see preregistration).
RULES = {
    "h1_fine_minus_smooth_high_pp": -15.0,   # supported if <= this at high angle
    "h1_interaction_pp": 10.0,               # and high-low interaction <= -this
    "h2_plane_drop_pp": -15.0,               # supported if credible@true drop <= this
    "h3_affine_abs_pp": 5.0,                 # invariance if |diff| <= this
    "h3_gamma_drop_pp": -15.0,
    "h3_blur_uniq_correct_pp": 10.0,         # supported if uniq@loc share rises >= this
    "h4_correct_localised_share_of_uniq": 0.50,
    "h5_correct_localised_share_of_recip": 0.50,
    "h6_attenuation_fraction": 0.50,
}

CODE_FILES = ["tools/w48_attribution.py", "tools/w47_repeat_validity.py",
              "tools/w46_warped_correspondence.py", "tools/w45_corrected_correspondence.py",
              "tools/w44_guided_completion.py", "tests/tools/test_w48_attribution.py"]


class W48Refusal(RuntimeError):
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
# IO guards: retained allowlist only.  Blind pairs.jsonl is never opened.
# ---------------------------------------------------------------------------

def assert_retained_path(path):
    p = Path(path).resolve()
    allowed = {str(q.resolve()) for q in RETAINED_PATHS.values()}
    if str(p) not in allowed:
        raise W48Refusal(f"refused non-allowlisted retained path: {p}")
    return p


def verify_retained_hashes():
    info = {"sums_ok": {}, "file_sha256": {}, "problems": []}
    for tag, root in (("w46", W46_ROOT), ("w47", W47_ROOT)):
        sums = root / "SHA256SUMS.txt"
        name = "controls_pairs.jsonl"
        expected = None
        if sums.exists():
            for line in sums.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) >= 2 and parts[-1].lstrip("*") == name:
                    expected = parts[0]
        actual = _sha256(assert_retained_path(RETAINED_PATHS[tag]))
        info["file_sha256"][tag] = actual
        ok = bool(expected and actual == expected)
        info["sums_ok"][tag] = ok
        if not ok:
            info["problems"].append(f"{tag} controls_pairs.jsonl hash mismatch vs SHA256SUMS.txt")
    info["ok"] = bool(all(info["sums_ok"].values()))
    return info


def load_retained(tag):
    path = assert_retained_path(RETAINED_PATHS[tag])
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


# ---------------------------------------------------------------------------
# Taxonomy (order-aware; non-evaluated downstream gates flagged, not inferred)
# ---------------------------------------------------------------------------

def winner_localized(record, heldout_uv=None, loc_dist=None):
    """True/False if a winner exists and truth is known, else None."""
    if loc_dist is not None:
        return bool(float(loc_dist) <= LOC_TOL_PX)
    if record.get("localized") is not None and record.get("best_centre_subpixel") is not None:
        return bool(record["localized"])
    w = record.get("best_centre_subpixel")
    if w is not None and heldout_uv is not None:
        return bool(math.hypot(w[0] - heldout_uv[0], w[1] - heldout_uv[1]) <= LOC_TOL_PX)
    return None


def classify_failure(matcher_rec, localized):
    """Mutually exclusive taxonomy from a w46 matcher record.

    Returns dict with base category, winner_localized, and explicit
    evaluated flags for reciprocal/geometric (absent => not evaluated
    because an upstream gate short-circuited; never inferred).
    """
    fc = matcher_rec.get("failure_category")
    gates = matcher_rec.get("gates") or {}
    cred = bool(matcher_rec.get("credible"))
    loc_s = "correct_localised" if localized is True else (
        "wrong_winner" if localized is False else "unknown_winner")
    if cred:
        base = "accepted_correct" if localized is True else (
            "accepted_wrong" if localized is False else "accepted_unknown")
    elif fc == "ambiguous_uniqueness":
        base = f"uniqueness_rejection_{loc_s}"
    elif fc == "reciprocal_asymmetric":
        base = f"reciprocal_rejection_{loc_s}"
    elif fc == "descriptor_failure_cost":
        base = "cost_rejection" if gates.get("cost_ok") is False else "agree_rejection"
    elif fc == "geometric_inconsistent":
        base = f"geometric_rejection_{loc_s}"
    elif fc == "window_edge_registration":
        base = "window_edge_rejection"
    else:
        base = f"other_{fc}"
    return {
        "category": base,
        "winner_localized": localized,
        "credible": cred,
        "failure_category": fc,
        "reciprocal_evaluated": "reciprocal" in matcher_rec,
        "geometric_evaluated": "geometric" in matcher_rec,
        "uniqueness_margin": matcher_rec.get("uniqueness_margin"),
        "best_cost_median": matcher_rec.get("best_cost_median"),
        "second_cost": matcher_rec.get("second_cost"),
    }


def phase_error(uv):
    """Mean per-axis distance of fractional part to nearest integer, [0, .5]."""
    if uv is None:
        return None
    vals = []
    for c in uv:
        fr = float(c) - math.floor(float(c))
        vals.append(min(fr, 1.0 - fr))
    return _f(float(np.mean(vals)))


def wilson_ci(n, denom, z=1.959964):
    if denom == 0:
        return {"n": int(n), "denominator": 0, "fraction": None, "ci95": [None, None]}
    p = n / denom
    den = 1.0 + z * z / denom
    centre = (p + z * z / (2 * denom)) / den
    half = (z * math.sqrt(p * (1 - p) / denom + z * z / (4 * denom * denom))) / den
    return {"n": int(n), "denominator": int(denom), "fraction": _f(p),
            "ci95": [_f(max(0.0, centre - half)), _f(min(1.0, centre + half))]}


def spearman(xs, ys):
    pairs = [(float(x), float(y)) for x, y in zip(xs, ys) if x is not None and y is not None]
    if len(pairs) < 3:
        return None
    def ranks(v):
        order = np.argsort(v, kind="mergesort")
        r = np.empty(len(v), dtype=float)
        i = 0
        sv = np.asarray(v)[order]
        while i < len(v):
            j = i
            while j + 1 < len(v) and sv[j + 1] == sv[i]:
                j += 1
            r[order[i:j + 1]] = 0.5 * (i + j)
            i = j + 1
        return r
    a = ranks([p[0] for p in pairs]); b = ranks([p[1] for p in pairs])
    if a.std() == 0 or b.std() == 0:
        return None
    return _f(float(np.corrcoef(a, b)[0, 1]))


def _bin_label(value, bins):
    if value is None:
        return "missing"
    for i, (lo, hi) in enumerate(bins):
        if lo <= value < hi:
            return str(i)
    return str(len(bins) - 1)


def strata_table(rows, covariate_fn, bins, outcome="accepted_correct"):
    groups = collections.defaultdict(list)
    for r in rows:
        groups[_bin_label(covariate_fn(r), bins)].append(r)
    table = {}
    for label in [str(i) for i in range(len(bins))] + ["missing"]:
        grp = groups.get(label, [])
        loc_n = sum(1 for r in grp if r.get("winner_localized") is True)
        out_n = sum(1 for r in grp if r.get("category") == outcome)
        cats = collections.Counter(r.get("category") for r in grp)
        table[label] = {
            "bin": ([bins[int(label)][0], "inf" if math.isinf(bins[int(label)][1]) else bins[int(label)][1]]
                    if label != "missing" else "missing"),
            "denominator": len(grp),
            "localized": wilson_ci(loc_n, len(grp)),
            outcome: wilson_ci(out_n, len(grp)),
            "categories": dict(sorted(cats.items(), key=lambda kv: str(kv[0]))),
        }
    return table


# ---------------------------------------------------------------------------
# Retained W46 flattening
# ---------------------------------------------------------------------------

def w46_covariates(rec):
    wd = rec.get("warp_diagnostics") or {}
    diag = ((rec.get("plane") or {}).get("diag") or {})
    sv_min = wd.get("scale_sv_min_median"); sv_max = wd.get("scale_sv_max_median")
    pred = rec.get("pred_minus_heldout")
    held = rec.get("heldout_uv")
    recip = rec.get("reciprocal") or {}
    return {
        "angle_median_deg": wd.get("angle_median_deg"),
        "angle_max_deg": wd.get("angle_max_deg"),
        "warp_dev_max_px": wd.get("warp_dev_max_px"),
        "warp_dev_rms_px": wd.get("warp_dev_rms_px"),
        "scale_sv_min_median": sv_min,
        "scale_sv_max_median": sv_max,
        "anisotropy": _f(sv_max / sv_min) if (sv_min and sv_max) else None,
        "mapped_centre_offset_px": wd.get("mapped_centre_offset_median_px"),
        "plane_rms_to_plane": diag.get("rms_to_plane"),
        "plane_extent_mid": diag.get("extent_mid"),
        "plane_extent_max": diag.get("extent_max"),
        "plane_eig_min": (diag.get("eigenvalues") or [None])[0],
        "n_valid_templates": rec.get("n_valid_templates"),
        "n_valid_views_at_best": rec.get("n_valid_views_at_best"),
        "agree_views": rec.get("agree_views"),
        "pred_err_px": _f(math.hypot(pred[0], pred[1])) if pred else None,
        "phase_err": phase_error(held),
        "recip_pass_fraction": recip.get("pass_fraction"),
        "recip_n_pass": recip.get("n_pass"),
        "recip_n_evaluated": recip.get("n_evaluated"),
    }


def flatten_w46(rows):
    """Denominator positives: positive_loo records that reached the matcher
    (warp_diagnostics present; equals the frozen 2004). Pre-matcher
    insufficient/LOO-failure rows are counted separately, never pooled."""
    denom, pre = [], 0
    negs_by_kind = collections.defaultdict(list)
    repeat_subset = []
    for rec in rows:
        kind = rec.get("kind")
        if kind == "positive_loo":
            if "warp_diagnostics" not in rec:
                pre += 1
                continue
            loc = winner_localized(rec, rec.get("heldout_uv"), rec.get("loc_dist_px"))
            flat = {"kind": kind, "point_id": rec.get("point_id"),
                    "target_view": rec.get("target_view"),
                    "localized_field": rec.get("localized")}
            flat.update(classify_failure(rec, loc))
            flat.update(w46_covariates(rec))
            denom.append(flat)
        elif kind == "repeat_subset":
            loc = winner_localized(rec)  # no heldout_uv on these rows
            flat = {"kind": kind, "point_id": rec.get("point_id"),
                    "target_view": rec.get("target_view")}
            flat.update(classify_failure(rec, loc))
            flat.update(w46_covariates(rec))
            repeat_subset.append(flat)
        elif str(kind).startswith("negative_"):
            loc = winner_localized(rec, rec.get("heldout_uv"), rec.get("loc_dist_px"))
            flat = {"kind": kind, "point_id": rec.get("point_id"),
                    "target_view": rec.get("target_view")}
            flat.update(classify_failure(rec, loc))
            flat.update(w46_covariates(rec))
            negs_by_kind[kind].append(flat)
    return denom, pre, dict(negs_by_kind), repeat_subset


def analyse_w46(rows):
    denom, pre, negs, repeat_subset = flatten_w46(rows)
    cats = collections.Counter(r["category"] for r in denom)
    n = len(denom)
    localized_n = sum(1 for r in denom if r["winner_localized"] is True)
    accepted_n = sum(1 for r in denom if r["category"] == "accepted_correct")
    # Among localized winners: where are they lost?
    loc_rows = [r for r in denom if r["winner_localized"] is True]
    loc_cats = collections.Counter(r["category"] for r in loc_rows)
    # Uniqueness rejections: margin distribution + correct-localised share.
    uniq = [r for r in denom if str(r["category"]).startswith("uniqueness_rejection")]
    uniq_loc = [r for r in uniq if r["winner_localized"] is True]
    recip_rej = [r for r in denom if str(r["category"]).startswith("reciprocal_rejection")]
    recip_loc = [r for r in recip_rej if r["winner_localized"] is True]
    # Plane-rms tertile bins (frozen rule: tertiles of the denominator).
    rms_vals = sorted(r["plane_rms_to_plane"] for r in denom if r["plane_rms_to_plane"] is not None)
    tert = []
    if len(rms_vals) >= 3:
        tert = [rms_vals[len(rms_vals) // 3], rms_vals[2 * len(rms_vals) // 3]]
    plane_bins = ((0.0, tert[0]), (tert[0], tert[1]), (tert[1], math.inf)) if len(tert) == 2 else ((0.0, math.inf),)
    cov_fields = ["angle_median_deg", "angle_max_deg", "warp_dev_max_px", "warp_dev_rms_px",
                  "scale_sv_min_median", "anisotropy", "plane_rms_to_plane", "pred_err_px",
                  "phase_err", "n_valid_templates", "mapped_centre_offset_px"]
    corr = {}
    for f in cov_fields:
        corr[f] = {
            "spearman_vs_accepted_correct_among_localized": spearman(
                [r[f] for r in loc_rows], [1.0 if r["category"] == "accepted_correct" else 0.0 for r in loc_rows]),
            "spearman_vs_angle_median": spearman(
                [r[f] for r in denom], [r["angle_median_deg"] for r in denom]),
        }
    # Angle x sv_min cross-stratification (confounding).
    cross = {}
    for sv_label, (lo, hi) in zip(("sv>=0.8", "sv0.5-0.8", "sv<0.5"),
                                  [(0.8, math.inf), (0.5, 0.8), (0.0, 0.5)]):
        sub = [r for r in denom if r["scale_sv_min_median"] is not None and lo <= r["scale_sv_min_median"] < hi]
        cross[sv_label] = strata_table(sub, lambda r: r["angle_median_deg"], ANGLE_BINS)
    neg_summary = {}
    for kind, grp in sorted(negs.items()):
        neg_summary[kind] = {
            "denominator": len(grp),
            "credible": wilson_ci(sum(1 for r in grp if r["credible"]), len(grp)),
            "categories": dict(sorted(collections.Counter(r["category"] for r in grp).items())),
        }
    return {
        "denominator_loo_positive": n,
        "pre_matcher_excluded_positive_rows": pre,
        "localized": wilson_ci(localized_n, n),
        "accepted_correct": wilson_ci(accepted_n, n),
        "accepted_correct_of_localized": wilson_ci(accepted_n, localized_n),
        "categories": dict(sorted(cats.items())),
        "categories_among_localized": dict(sorted(loc_cats.items())),
        "localized_denominator": localized_n,
        "uniqueness_rejections": {
            "n": len(uniq), "n_correct_localised": len(uniq_loc),
            "share_correct_localised": _f(len(uniq_loc) / len(uniq)) if uniq else None,
            "margin_bins": strata_table(uniq_loc, lambda r: r["uniqueness_margin"], MARGIN_BINS,
                                        outcome="uniqueness_rejection_correct_localised"),
            "margin_median_correct_localised": _f(float(np.median(
                [r["uniqueness_margin"] for r in uniq_loc if r["uniqueness_margin"] is not None])))
                if uniq_loc else None,
        },
        "reciprocal_rejections": {
            "n": len(recip_rej), "n_correct_localised": len(recip_loc),
            "share_correct_localised": _f(len(recip_loc) / len(recip_rej)) if recip_rej else None,
            "pass_fraction_median_correct_localised": _f(float(np.median(
                [r["recip_pass_fraction"] for r in recip_loc if r["recip_pass_fraction"] is not None])))
                if recip_loc else None,
            "n_pass_median_correct_localised": _f(float(np.median(
                [r["recip_n_pass"] for r in recip_loc if r["recip_n_pass"] is not None])))
                if recip_loc else None,
        },
        "non_evaluated_counts": {
            "reciprocal_not_evaluated": sum(1 for r in denom if not r["reciprocal_evaluated"]),
            "geometric_not_evaluated": sum(1 for r in denom if not r["geometric_evaluated"]),
            "note": "upstream gate short-circuit; absence of a reciprocal/geometric "
                    "record is never read as a pass or a failure",
        },
        "strata": {
            "by_angle_median": strata_table(denom, lambda r: r["angle_median_deg"], ANGLE_BINS),
            "by_scale_sv_min": strata_table(denom, lambda r: r["scale_sv_min_median"], SV_MIN_BINS),
            "by_warp_dev_max": strata_table(denom, lambda r: r["warp_dev_max_px"], WARP_DEV_BINS),
            "by_anisotropy": strata_table(denom, lambda r: r["anisotropy"], ANISO_BINS),
            "by_plane_rms_tertile": strata_table(denom, lambda r: r["plane_rms_to_plane"], plane_bins),
            "by_pred_err": strata_table(denom, lambda r: r["pred_err_px"], PRED_ERR_BINS),
            "by_phase_err": strata_table(denom, lambda r: r["phase_err"], PHASE_ERR_BINS),
            "by_n_valid_templates": strata_table(denom, lambda r: r["n_valid_templates"], NTEMPL_BINS),
        },
        "plane_rms_tertile_cutoffs": tert,
        "angle_by_svmin_cross": cross,
        "spearman": corr,
        "negatives": neg_summary,
        "repeat_subset_secondary": {
            "n": len(repeat_subset),
            "categories": dict(sorted(collections.Counter(
                r["category"] for r in repeat_subset).items())),
            "note": "solved-P repeat rows retained in the W46 controls file; "
                    "no heldout truth on these rows, so winner localisation is "
                    "unknown and they are excluded from the primary attribution",
        },
    }


# ---------------------------------------------------------------------------
# Retained W47 flattening
# ---------------------------------------------------------------------------

def flatten_w47(rows):
    out = []
    for rec in rows:
        m = rec.get("matcher") or {}
        cls = rec.get("classification") or {}
        params = rec.get("params") or {}
        wd = rec.get("warp_diagnostics") or m.get("warp_diagnostics") or {}
        flat = {
            "kind": rec.get("kind"), "case_index": rec.get("case_index"),
            "angle_level": params.get("angle_level"),
            "target_offset_deg_design": params.get("target_offset_deg_design"),
            "distortion": params.get("distortion"),
            "phase_index": params.get("phase_index"),
            "brightness_index": params.get("brightness_index"),
            "direction_index": params.get("direction_index"),
            "angle_median_deg": wd.get("angle_median_deg"),
            "warp_dev_max_px": wd.get("warp_dev_max_px"),
            "scale_sv_min_median": wd.get("scale_sv_min_median"),
            "scale_sv_max_median": wd.get("scale_sv_max_median"),
            "anisotropy": _f(wd.get("scale_sv_max_median") / wd.get("scale_sv_min_median"))
            if wd.get("scale_sv_min_median") and wd.get("scale_sv_max_median") else None,
            "twin_minus_true_cost": (rec.get("surface_costs") or {}).get("twin_minus_true_cost"),
            "outcome47": cls.get("outcome"),
            "dist_to_true_px": cls.get("dist_to_true_px"),
            "dist_to_twin_px": cls.get("dist_to_twin_px"),
        }
        sv_min, sv_max = wd.get("scale_sv_min_median"), wd.get("scale_sv_max_median")
        flat["anisotropy"] = _f(sv_max / sv_min) if (sv_min and sv_max) else None
        flat.update(classify_failure(m, cls.get("localized_true")))
        out.append(flat)
    return out


def analyse_w47(rows):
    flat = flatten_w47(rows)
    by_kind = {}
    for kind in sorted({r["kind"] for r in flat}):
        grp = [r for r in flat if r["kind"] == kind]
        by_kind[kind] = {
            "denominator": len(grp),
            "categories": dict(sorted(collections.Counter(r["category"] for r in grp).items())),
            "outcome47": dict(sorted(collections.Counter(str(r["outcome47"]) for r in grp).items())),
            "credible": wilson_ci(sum(1 for r in grp if r["credible"]), len(grp)),
            "by_angle_level": {
                str(lv): dict(sorted(collections.Counter(
                    r["category"] for r in grp if r["angle_level"] == lv).items()))
                for lv in sorted({r["angle_level"] for r in grp if r["angle_level"] is not None})},
            "twin_minus_true_cost_median": _f(float(np.median(
                [r["twin_minus_true_cost"] for r in grp if r["twin_minus_true_cost"] is not None])))
                if any(r["twin_minus_true_cost"] is not None for r in grp) else None,
        }
    uniq = [r for r in flat if r["kind"] == "unique"]
    return {
        "by_kind": by_kind,
        "unique_strata": {
            "by_angle_level_design": strata_table(
                uniq, lambda r: float(r["angle_level"]) if r["angle_level"] is not None else None,
                ((0.0, 0.5), (0.5, 1.5), (1.5, 2.5))),
            "by_angle_median": strata_table(uniq, lambda r: r["angle_median_deg"], ANGLE_BINS),
            "by_sv_min": strata_table(uniq, lambda r: r["scale_sv_min_median"], SV_MIN_BINS),
            "by_distortion": strata_table(
                uniq, lambda r: 1.0 if r["distortion"] else 0.0, ((0.0, 0.5), (0.5, 1.5))),
            "by_phase_index": strata_table(
                uniq, lambda r: float(r["phase_index"]) if r["phase_index"] is not None else None,
                ((0.0, 0.5), (0.5, 1.5), (1.5, 2.5), (2.5, 3.5))),
            "by_brightness_index": strata_table(
                uniq, lambda r: float(r["brightness_index"]) if r["brightness_index"] is not None else None,
                ((0.0, 0.5), (0.5, 1.5), (1.5, 2.5))),
        },
        "non_evaluated_counts": {
            "reciprocal_not_evaluated": sum(1 for r in flat if not r["reciprocal_evaluated"]),
            "geometric_not_evaluated": sum(1 for r in flat if not r["geometric_evaluated"]),
        },
    }


def run_analyze(out_dir):
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    check_preregistration(out_dir)
    hashes = verify_retained_hashes()
    if not hashes["ok"]:
        raise W48Refusal(f"retained hash verification failed: {hashes['problems']}")
    t_hash = time.perf_counter() - t0
    w46_rows = load_retained("w46")
    t_load = time.perf_counter() - t0
    res46 = analyse_w46(w46_rows)
    w47_rows = load_retained("w47")
    res47 = analyse_w47(w47_rows)
    result = {
        "schema": SCHEMA, "stage": "retained_controls_attribution",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hash_verification": hashes,
        "matcher_constants_imported": {
            "uniqueness_margin": UNIQUENESS_MARGIN, "loc_tol_px": LOC_TOL_PX,
            "search_radius_px": SEARCH_R, "patch_radius": PATCH_RADIUS,
            "cost_median_max": w46.COST_MEDIAN_MAX, "cost_per_view_max": w46.COST_PER_VIEW_MAX,
            "recip_min_views": w46.RECIP_MIN_VIEWS, "recip_min_fraction": w46.RECIP_MIN_FRACTION,
            "recip_cost_max": w46.RECIP_COST_MAX, "recip_tol_px": w46.RECIP_TOL_PX,
        },
        "w46": res46, "w47": res47,
        "timings_s": {"hash_verify_s": t_hash, "load_w46_s": t_load,
                      "total_s": time.perf_counter() - t0},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "retained.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return result


# ---------------------------------------------------------------------------
# Fresh paired probes
# ---------------------------------------------------------------------------

def fresh_assignments():
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 1]))
    out = []
    for gi in range(N_GEOMS):
        angle_level = ANGLE_LEVELS[0] if gi < N_GEOMS // 2 else ANGLE_LEVELS[1]
        out.append({
            "case_index": gi, "angle_level": int(angle_level),
            "distortion": False, "phase_index": 0,
            "aim_index": int(rng.integers(0, 4)), "direction_index": int(rng.integers(0, 4)),
            "brightness_index": 0,
            "normal_tilt": [float(rng.uniform(-0.5, 0.5)), float(rng.uniform(-0.5, 0.5))],
            "target_azimuth_deg": float(rng.uniform(0.0, 360.0)),
            "source_base_azimuth_deg": float(rng.uniform(0.0, 360.0)),
            "source_offsets_deg": [float(rng.uniform(8.0, 18.0)) for _ in range(3)],
            "source_distances": [float(rng.uniform(2.75, 3.25)) for _ in range(3)],
            "target_distance": float(rng.uniform(2.85, 3.15)),
        })
    return out


def shift_phase(cams, true_uv, desired_frac):
    """Shift cx/cy of every camera by a common per-axis delta so the true
    centre's fractional part equals desired_frac (geometry unchanged)."""
    deltas = []
    for axis in range(2):
        fr = float(true_uv[axis]) - math.floor(float(true_uv[axis]))
        d = desired_frac - fr
        d -= round(d)  # wrap to [-0.5, 0.5]
        deltas.append(d)
    for cam in cams:
        p = list(cam["params9"])
        p[2] += deltas[0]; p[3] += deltas[1]
        cam["params9"] = p
    return deltas


def make_fresh_texture(kind, freq, rng, period):
    iters = SMOOTH_ITERS[freq]
    if kind == "unique":
        tile = w47._normalise_tile(w47._smooth_edge(rng.random((w47.UNIQUE_TILE, w47.UNIQUE_TILE)), iters))
        return lambda p, q, t=tile: w47._sample_clamp(t, p, q)
    wp = int(round(period / w47.TEX_DX))
    if wp % 2:
        wp += 1
    wp = int(min(max(wp, 10), 40))
    tile = w47._normalise_tile(w47._smooth_wrap(rng.random((40, wp)), iters))
    return lambda p, q, t=tile, L=period: w47._sample_wrap(t, p, q, L)


def photo_transform(lum, mode):
    x = np.asarray(lum, dtype=float)
    if mode == "identity":
        return x.copy()
    if mode == "affine":
        return np.clip(1.15 * x + 0.05, 0.0, 1.0)
    if mode == "gamma":
        return np.clip(np.power(np.clip(x, 0.0, 1.0), 1.8), 0.0, 1.0)
    if mode == "blur":
        p = np.pad(x, 1, mode="edge")
        return (p[:-2, :-2] + 2 * p[:-2, 1:-1] + p[:-2, 2:]
                + 2 * p[1:-1, :-2] + 4 * p[1:-1, 1:-1] + 2 * p[1:-1, 2:]
                + p[2:, :-2] + 2 * p[2:, 1:-1] + p[2:, 2:]) / 16.0
    raise ValueError(mode)


def perturbed_normal(normal, d_world, deg=PLANE_PERTURB_DEG):
    a = math.radians(deg)
    n = np.asarray(normal, dtype=float); d = np.asarray(d_world, dtype=float)
    v = math.cos(a) * n + math.sin(a) * d
    return v / np.linalg.norm(v)


def plane_footprint_error(src_entries, tgt_cam, P, n_exact, n_used):
    """RMS px difference between exact-plane and used-plane displacements
    at the true centres (analytic; no matcher outcome consulted)."""
    errs = []
    for e in src_entries:
        d_ex, ok_ex, _ = w46.displacements_between(e["cam"], e["uv"], tgt_cam, P, n_exact, PATCH_RADIUS)
        d_us, ok_us, _ = w46.displacements_between(e["cam"], e["uv"], tgt_cam, P, n_used, PATCH_RADIUS)
        if ok_ex.all() and ok_us.all():
            errs.append(np.linalg.norm(d_ex - d_us, axis=1))
    if not errs:
        return None
    e = np.concatenate(errs)
    return _f(float(np.sqrt(np.mean(e ** 2))))


def score_probe(geom_id, angle_level, tex_kind, tex_freq, phase_name,
                plane_name, photo_name, geo, src_entries, tgt_lum_fn):
    P = geo["P"]; n_exact = geo["normal"]
    n_used = n_exact if plane_name == "exact" else perturbed_normal(n_exact, geo["d_world"])
    tgt = {"view": 1, "cam": geo["tgt_cam"], "lum": tgt_lum_fn(photo_name), "uv": None}
    rec = w46.evaluate_pair_warped(P, tgt, src_entries, n_used, point_id=geom_id + 1)
    surf = w46.forward_surface_warped(P, tgt, src_entries, n_used)
    costs = {"cost_at_true_int": None, "cost_at_twin_int": None, "twin_minus_true_cost": None}
    if surf.get("status") == "ok":
        offs = surf["offsets"]; med = surf["median_surface"]
        cx0, cy0 = int(surf["centre_x"]), int(surf["centre_y"])
        def cost_at(uv):
            dx, dy = int(round(uv[0])) - cx0, int(round(uv[1])) - cy0
            idx = np.where((offs[:, 0] == dx) & (offs[:, 1] == dy))[0]
            return _f(float(med[int(idx[0])])) if len(idx) else None
        costs["cost_at_true_int"] = cost_at(geo["true_uv"])
        costs["cost_at_twin_int"] = cost_at(geo["twin_uv"])
        ct, cw = costs["cost_at_true_int"], costs["cost_at_twin_int"]
        costs["twin_minus_true_cost"] = _f(cw - ct) if (ct is not None and cw is not None) else None
    winner = rec.get("best_centre_subpixel")
    dt = _f(math.hypot(winner[0] - geo["true_uv"][0], winner[1] - geo["true_uv"][1])) if winner else None
    dw = _f(math.hypot(winner[0] - geo["twin_uv"][0], winner[1] - geo["twin_uv"][1])) if winner else None
    loc = None if dt is None else bool(dt <= LOC_TOL_PX)
    cls = classify_failure(rec, loc)
    recip = rec.get("reciprocal") or {}
    return {
        "geom_id": int(geom_id), "angle_level": int(angle_level),
        "angle_design_deg": w47.ANGLE_OFFSETS_DEG[int(angle_level)],
        "texture_kind": tex_kind, "texture_freq": tex_freq, "phase": phase_name,
        "plane": plane_name, "photo": photo_name,
        "category": cls["category"], "winner_localized": loc,
        "credible": cls["credible"], "failure_category": cls["failure_category"],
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
        "footprint_plane_err_rms_px": plane_footprint_error(
            src_entries, geo["tgt_cam"], P, n_exact, n_used),
        "angle_median_deg": (rec.get("warp_diagnostics") or {}).get("angle_median_deg"),
        "scale_sv_min_median": (rec.get("warp_diagnostics") or {}).get("scale_sv_min_median"),
        **{k: v for k, v in costs.items()},
    }


def run_probes(out_dir, only_geom_subset=None):
    t0 = time.perf_counter(); timings = {}
    out_dir = Path(out_dir)
    check_preregistration(out_dir)
    assignments = fresh_assignments()
    if only_geom_subset is not None:
        assignments = [a for a in assignments if a["case_index"] in only_geom_subset]
    records = []
    t_render = 0.0; t_score = 0.0
    for assign in assignments:
        gi = int(assign["case_index"])
        for tex_kind in TEXTURE_KINDS:
            for tex_freq in TEXTURE_FREQS:
                for phase_name, desired in PHASES_FRESH.items():
                    geo = w47._geometry(assign)
                    shift_phase([geo["tgt_cam"]] + list(geo["src_cams"]), geo["true_uv"], desired)
                    geo["true_uv"] = w47._proj(geo["tgt_cam"], geo["P"])
                    geo["twin_uv"] = w47._proj(geo["tgt_cam"], geo["P"] + geo["V"])
                    tex_code = ({"unique": 11, "periodic": 22}[tex_kind]
                                + {"smooth": 3, "fine": 7}[tex_freq])
                    rng = np.random.default_rng(np.random.SeedSequence(
                        [SEED, gi, tex_code]))
                    fn = make_fresh_texture(tex_kind, tex_freq, rng, geo["period"])
                    case_like = {"geo": geo, "texture_fn": fn}
                    tr = time.perf_counter()
                    src_lums = [w47._render_plane(c, case_like) for c in geo["src_cams"]]
                    tgt_base = w47._render_plane(geo["tgt_cam"], case_like)
                    t_render += time.perf_counter() - tr
                    src_entries = []
                    for j, cam in enumerate(geo["src_cams"]):
                        src_entries.append({"view": 2 + j, "cam": cam, "lum": src_lums[j],
                                            "uv": w47._proj(cam, geo["P"])})
                    cache = {}
                    def tgt_fn(mode, base=tgt_base, cache=cache):
                        if mode not in cache:
                            cache[mode] = photo_transform(base, mode)
                        return cache[mode]
                    photos = PHOTO_UNIQUE if tex_kind == "unique" else PHOTO_PERIODIC
                    for plane_name in ("exact", "perturbed"):
                        for photo_name in photos:
                            ts = time.perf_counter()
                            records.append(score_probe(
                                gi, assign["angle_level"], tex_kind, tex_freq, phase_name,
                                plane_name, photo_name, geo, src_entries, tgt_fn))
                            t_score += time.perf_counter() - ts
    timings = {"render_s": t_render, "score_s": t_score, "total_s": time.perf_counter() - t0}
    summary = summarise_probes(records)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "probes.jsonl").open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, sort_keys=True, allow_nan=False) + "\n")
    (out_dir / "probes_summary.json").write_text(
        json.dumps({"schema": SCHEMA, "stage": "fresh_paired_probes",
                    "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "n_records": len(records), "timings_s": timings,
                    "summary": summary}, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8")
    return summary, timings


def _cell(rows):
    n = len(rows)
    return {
        "n": n,
        "credible_true": sum(1 for r in rows if r["category"] == "accepted_correct"),
        "localized": sum(1 for r in rows if r["winner_localized"] is True),
        "uniqueness_rejection_correct": sum(
            1 for r in rows if r["category"] == "uniqueness_rejection_correct_localised"),
        "uniqueness_rejection_wrong": sum(
            1 for r in rows if r["category"] == "uniqueness_rejection_wrong_winner"),
        "reciprocal_rejection_correct": sum(
            1 for r in rows if r["category"] == "reciprocal_rejection_correct_localised"),
        "reciprocal_rejection_wrong": sum(
            1 for r in rows if r["category"] == "reciprocal_rejection_wrong_winner"),
        "accepted_wrong": sum(1 for r in rows if r["category"] == "accepted_wrong"),
        "at_twin_credible": sum(1 for r in rows if r["credible"] and r["at_twin"]),
        "categories": dict(sorted(collections.Counter(r["category"] for r in rows).items())),
    }


def _paired_diff(records, key_fn, base_pred, alt_pred, outcome_fn):
    """Paired pp difference (alt - base) over matched image sets."""
    base = {key_fn(r): r for r in records if base_pred(r)}
    alt = {key_fn(r): r for r in records if alt_pred(r)}
    keys = sorted(set(base) & set(alt), key=str)
    diffs = []
    disc_a_only = disc_b_only = both = neither = 0
    for k in keys:
        a = outcome_fn(alt[k]); b = outcome_fn(base[k])
        diffs.append((1 if a else 0) - (1 if b else 0))
        if a and b: both += 1
        elif a: disc_a_only += 1
        elif b: disc_b_only += 1
        else: neither += 1
    return {
        "n_paired": len(keys),
        "diff_pp_alt_minus_base": _f(100.0 * float(np.mean(diffs))) if diffs else None,
        "both": both, "alt_only": disc_a_only, "base_only": disc_b_only, "neither": neither,
    }


def summarise_probes(records):
    cells = {}
    for ang in ANGLE_LEVELS:
        for tk in TEXTURE_KINDS:
            cells[f"angle{ang}_{tk}"] = _cell(
                [r for r in records if r["angle_level"] == ang and r["texture_kind"] == tk
                 and r["plane"] == "exact" and r["photo"] == "identity"])
    key_geom = lambda r: (r["geom_id"], r["texture_kind"], r["texture_freq"], r["phase"], r["plane"], r["photo"])
    key_tex = lambda r: (r["geom_id"], r["texture_kind"], r["phase"], r["plane"], r["photo"])
    key_phase = lambda r: (r["geom_id"], r["texture_kind"], r["texture_freq"], r["plane"], r["photo"])
    key_plane = lambda r: (r["geom_id"], r["texture_kind"], r["texture_freq"], r["phase"], r["photo"])
    key_photo = lambda r: (r["geom_id"], r["texture_kind"], r["texture_freq"], r["phase"], r["plane"])
    out_cred_true = lambda r: r["category"] == "accepted_correct"
    paired = {}
    for ang in ANGLE_LEVELS:
        paired[f"fine_minus_smooth_angle{ang}"] = _paired_diff(
            records, key_tex,
            lambda r, a=ang: r["angle_level"] == a and r["texture_kind"] == "unique"
                and r["texture_freq"] == "smooth" and r["plane"] == "exact" and r["photo"] == "identity",
            lambda r, a=ang: r["angle_level"] == a and r["texture_kind"] == "unique"
                and r["texture_freq"] == "fine" and r["plane"] == "exact" and r["photo"] == "identity",
            out_cred_true)
    paired["half_minus_int_phase_unique_fine"] = _paired_diff(
        records, key_phase,
        lambda r: r["texture_kind"] == "unique" and r["texture_freq"] == "fine"
            and r["phase"] == "int" and r["plane"] == "exact" and r["photo"] == "identity",
        lambda r: r["texture_kind"] == "unique" and r["texture_freq"] == "fine"
            and r["phase"] == "half" and r["plane"] == "exact" and r["photo"] == "identity",
        out_cred_true)
    paired["perturbed_minus_exact_plane_unique"] = _paired_diff(
        records, key_plane,
        lambda r: r["texture_kind"] == "unique" and r["plane"] == "exact" and r["photo"] == "identity",
        lambda r: r["texture_kind"] == "unique" and r["plane"] == "perturbed" and r["photo"] == "identity",
        out_cred_true)
    paired["perturbed_minus_exact_plane_reciprocal_correct"] = _paired_diff(
        records, key_plane,
        lambda r: r["texture_kind"] == "unique" and r["plane"] == "exact" and r["photo"] == "identity",
        lambda r: r["texture_kind"] == "unique" and r["plane"] == "perturbed" and r["photo"] == "identity",
        lambda r: r["category"] == "reciprocal_rejection_correct_localised")
    for photo in ("affine", "gamma", "blur"):
        paired[f"{photo}_minus_identity_unique"] = _paired_diff(
            records, key_photo,
            lambda r: r["texture_kind"] == "unique" and r["photo"] == "identity" and r["plane"] == "exact",
            lambda r, p=photo: r["texture_kind"] == "unique" and r["photo"] == p and r["plane"] == "exact",
            out_cred_true)
    paired["blur_minus_identity_uniqueness_correct_unique"] = _paired_diff(
        records, key_photo,
        lambda r: r["texture_kind"] == "unique" and r["photo"] == "identity" and r["plane"] == "exact",
        lambda r: r["texture_kind"] == "unique" and r["photo"] == "blur" and r["plane"] == "exact",
        lambda r: r["category"] == "uniqueness_rejection_correct_localised")
    # Periodic matched negatives: baseline cell + plane perturbation effect.
    periodic = [r for r in records if r["texture_kind"] == "periodic"]
    pert = [r for r in periodic if r["plane"] == "perturbed" and r["photo"] == "identity"]
    base = [r for r in periodic if r["plane"] == "exact" and r["photo"] == "identity"]
    return {
        "baseline_cells_exact_identity": cells,
        "paired": paired,
        "periodic_baseline_categories": dict(sorted(collections.Counter(
            r["category"] for r in base).items())),
        "periodic_baseline_at_twin_credible": sum(1 for r in base if r["credible"] and r["at_twin"]),
        "periodic_baseline_n": len(base),
        "periodic_perturbed_categories": dict(sorted(collections.Counter(
            r["category"] for r in pert).items())),
        "periodic_perturbed_at_twin_credible": sum(1 for r in pert if r["credible"] and r["at_twin"]),
        "periodic_perturbed_credible_true": sum(1 for r in pert if r["category"] == "accepted_correct"),
        "unique_perturbed_reciprocal_localised_share": _f(
            sum(1 for r in records if r["texture_kind"] == "unique" and r["plane"] == "perturbed"
                and r["category"] == "reciprocal_rejection_correct_localised")
            / max(1, sum(1 for r in records if r["texture_kind"] == "unique" and r["plane"] == "perturbed"
                         and str(r["category"]).startswith("reciprocal_rejection")))),
        "footprint_err_perturbed_median": _f(float(np.median(
            [r["footprint_plane_err_rms_px"] for r in records
             if r["plane"] == "perturbed" and r["footprint_plane_err_rms_px"] is not None]))),
        "twin_minus_true_cost_median_periodic_baseline": _f(float(np.median(
            [r["twin_minus_true_cost"] for r in base if r["twin_minus_true_cost"] is not None]))),
        "twin_minus_true_cost_median_unique_baseline": _f(float(np.median(
            [r["twin_minus_true_cost"] for r in records if r["texture_kind"] == "unique"
             and r["plane"] == "exact" and r["photo"] == "identity"
             and r["twin_minus_true_cost"] is not None]))),
    }


# ---------------------------------------------------------------------------
# Analytic controls + W46 seam (axis-aligned plant in fresh fixture)
# ---------------------------------------------------------------------------

def run_analytic(out_dir):
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    check_preregistration(out_dir)
    results = {}
    # 1) Identity displacement: same camera in/out must give integer offsets.
    assign = fresh_assignments()[0]
    geo = w47._geometry(assign)
    offs = w45.patch_offsets(PATCH_RADIUS)
    uv = w47._proj(geo["tgt_cam"], geo["P"])
    disp, ok, cm = w46.displacements_between(geo["tgt_cam"], uv, geo["tgt_cam"], geo["P"],
                                             geo["normal"], PATCH_RADIUS)
    results["identity_displacement_max_err_px"] = _f(float(np.max(np.linalg.norm(disp - offs, axis=1)))) \
        if ok.all() and cm is not None else None
    # 2) Fresh-fixture baseline (unique smooth, exact plane) + flat/shuffled/plant.
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 777]))
    fn = make_fresh_texture("unique", "smooth", rng, geo["period"])
    case_like = {"geo": geo, "texture_fn": fn}
    src_lums = [w47._render_plane(c, case_like) for c in geo["src_cams"]]
    tgt_base = w47._render_plane(geo["tgt_cam"], case_like)
    src_entries = [{"view": 2 + j, "cam": cam, "lum": src_lums[j],
                    "uv": w47._proj(cam, geo["P"])} for j, cam in enumerate(geo["src_cams"])]
    n_exact = geo["normal"]; P = geo["P"]

    def score(tgt_lum, srcs=None, normal=None):
        rec = w46.evaluate_pair_warped(
            P, {"view": 1, "cam": geo["tgt_cam"], "lum": tgt_lum, "uv": None},
            srcs or src_entries, normal if normal is not None else n_exact)
        loc = winner_localized(rec, geo["true_uv"])
        return classify_failure(rec, loc) | {"credible": bool(rec.get("credible"))}

    results["baseline_unique"] = score(tgt_base)
    results["flat_target"] = score(np.full_like(tgt_base, 0.5))
    shifted_srcs = []
    for e in src_entries:
        e2 = dict(e)
        tgt_src = src_lums[e["view"] - 2]
        e2["uv"] = (e["uv"][0] + 30.0, e["uv"][1] + 20.0)
        shifted_srcs.append(e2)
    results["shuffled_wrong_templates"] = score(tgt_base, srcs=shifted_srcs)
    # 3) W46 seam: axis-aligned +6px plant vs physically periodic twin,
    #    same geometry/texture family, exact plane, identity photo.
    planted = tgt_base.copy()
    hx, hy = int(round(geo["true_uv"][0])), int(round(geo["true_uv"][1]))
    planted[hy - 2:hy + 3, hx + 4:hx + 9] = tgt_base[hy - 2:hy + 3, hx - 2:hx + 3]
    results["axis_aligned_plant_w46_style"] = score(planted)
    results["axis_aligned_plant_note"] = (
        "plant copies the 5x5 target patch axis-aligned at +6px in x, as W46 did; "
        "under the warped footprint this is not a viewpoint-consistent repeat")
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"schema": SCHEMA, "stage": "analytic_controls",
               "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "results": results, "timings_s": {"total_s": time.perf_counter() - t0}}
    (out_dir / "analytic.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return payload


# ---------------------------------------------------------------------------
# Preregistration (fail-closed hash check before any scoring/aggregation)
# ---------------------------------------------------------------------------

def _code_sha256():
    return {rel: _sha256(REPO / rel) for rel in CODE_FILES}


def _check_hashes(expected):
    for rel, exp in expected.items():
        p = REPO / rel
        if not p.exists() or _sha256(p) != exp:
            raise W48Refusal(f"frozen-code hash mismatch for {rel}; refused fail-closed")


def check_preregistration(out_dir):
    path = Path(out_dir) / "PREREGISTRATION.json"
    if not path.exists():
        raise W48Refusal("PREREGISTRATION.json missing; refused fail-closed")
    prereg = json.loads(path.read_text(encoding="utf-8"))
    _check_hashes(prereg["code_sha256"])
    return prereg


def prereg_payload():
    return {
        "schema": SCHEMA, "stage": "preregistration",
        "task": ("W48 evaluation-only attribution of warped-correspondence control "
                 "failures: why high-angle unique positives lose acceptance under "
                 "the frozen W46 matcher (blind 42/107; 44 uniqueness, 14 reciprocal)"),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "frozen_before": ("any aggregation of retained W46/W47 controls_pairs rows "
                          "by this tool and any fresh-probe scoring; the blind "
                          "pairs.jsonl is never opened"),
        "code_sha256": _code_sha256(),
        "retained_inputs_allowlist": [str(p) for p in RETAINED_PATHS.values()],
        "forbidden": ["opening blind rows", "rescoring eligible/blind pairs",
                      "matcher/threshold/gate changes", "rerunning W46/W47 frozen runs",
                      "tuning on retained outcomes", "W5/real/reserved inputs",
                      "reconstruction/production edits", "GPU/downloads/installs/deletes/commits"],
        "matcher": "identical frozen W46 warped matcher imported read-only (w46.evaluate_pair_warped)",
        "taxonomy": {
            "order": "credible? -> descriptor cost/agree -> uniqueness -> interior -> reciprocal -> geometric (w46 short-circuit order)",
            "categories": ["accepted_correct (credible+localised<=2px)",
                           "accepted_wrong (credible, winner not localised)",
                           "uniqueness_rejection_correct_localised / _wrong_winner",
                           "reciprocal_rejection_correct_localised / _wrong_winner",
                           "cost_rejection (gates.cost_ok is False)",
                           "agree_rejection (cost_ok true, agree_ok false)",
                           "geometric_rejection_*", "window_edge_rejection", "other_<failure_category>"],
            "non_evaluated_rule": "reciprocal/geometric absent from a record means an upstream gate "
                                  "short-circuited; counted explicitly, never inferred pass/fail",
        },
        "hypotheses": {
            "H1_sampling_aliasing": "At fixed exact plane/photo, fine (unsmoothed) texture loses "
                "credible@true vs smooth texture mainly at high angle and half-pixel phase "
                "(foreshortening compresses texture past Nyquist; bilinear image sampling aliases). "
                "Falsified if paired fine-minus-smooth diff at high angle > -15pp or interaction > -10pp.",
            "H2_plane_error": "A 4-degree normal perturbation with images identical reproduces loss: "
                "credible@true drops >=15pp and/or correct-localised reciprocal rejections rise, "
                "tracking footprint RMS error. Falsified if paired drop > -15pp.",
            "H3_photometric": "Per-patch affine gain/offset is ~invariant under 1-NCC (|diff|<=5pp); "
                "gamma+clip drops credible@true >=15pp; target blur mainly raises correct-localised "
                "uniqueness rejections >=10pp (smoothing makes distinct patches alike).",
            "H4_correct_localised_uniqueness": "In retained W46 positives, >=50% of uniqueness "
                "rejections have the winner localised at the truth (correct centre rejected for a "
                "near-tie elsewhere), distinct from genuine-repeat rejection where twin cost ~ true cost.",
            "H5_reciprocal_at_correct_winner": ">=50% of retained reciprocal rejections are at the "
                "correct localised winner (reverse-warp/search failure, not wrong winner), and the "
                "fresh plane perturbation reproduces reciprocal rejection at localised winners.",
            "H6_confounding": "The marginal angle gradient attenuates >=50% within scale_sv_min "
                "strata (angle, sv_min, anisotropy, warp deviation are mechanically collinear); "
                "any residual within-stratum gradient is the sampling/foreshortening signal.",
        },
        "decision_rules": RULES,
        "retained_analysis": {
            "w46_denominator": "positive_loo rows reaching the matcher (warp_diagnostics present), expected 2004; pre-matcher rows counted separately",
            "strata_bins": "W46 ANGLE_BINS/SV_MIN_BINS/WARP_DEV_BINS plus frozen ANISO/PHASE_ERR/PRED_ERR/NTEMPL bins in code; plane_rms tertiles by frozen rule",
            "cross_stratification": "angle x sv_min; Spearman correlations among angle, sv_min, anisotropy, warp dev, plane rms, pred err, phase err, n templates",
            "real_vs_synthetic": "W46 retained rendered positives vs W47 synthetic unique vs W48 fresh probes, high-angle credible@true compared descriptively",
            "w47_groups": "unique strata by design angle/distortion/phase/brightness; repeat kinds by outcome47 + twin-minus-true cost",
        },
        "fresh_probes": {
            "seed": SEED, "n_geoms": N_GEOMS, "angle_levels_w47_index": list(ANGLE_LEVELS),
            "texture": "unique|periodic x smooth(3 smoothing iters)|fine(0 iters), own tiles, w47 renderers/samplers",
            "phase": "common cx/cy shift to true-centre frac 0.05 (int) or 0.50 (half), geometry unchanged",
            "plane": "exact normal vs +4deg perturbation toward d_world; images identical (paired)",
            "photo_unique": list(PHOTO_UNIQUE), "photo_periodic": list(PHOTO_PERIODIC),
            "distortion": "off for all fresh probes (W47 showed no distortion effect; isolates sampling/plane/photo)",
            "paired_stats": "discordant base-only/alt-only counts and pp diffs per frozen pairing",
        },
        "analytic": "identity displacement; flat target; shuffled wrong templates; W46-style axis-aligned plant seam in the fresh fixture",
        "outputs": ["retained.json", "probes.jsonl", "probes_summary.json", "analytic.json",
                    "attribution.json", "REPORT.md", "SHA256SUMS.txt"],
    }


def write_preregistration(out_dir):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "PREREGISTRATION.json"
    if path.exists():
        raise W48Refusal("PREREGISTRATION.json already exists; refusing to overwrite a freeze")
    payload = prereg_payload()
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


# ---------------------------------------------------------------------------
# Report (reads only the summary artefacts produced above, never raw pairs)
# ---------------------------------------------------------------------------

def hypothesis_verdicts(retained, probes_summary, analytic):
    v = {}
    P = probes_summary["summary"]["paired"]
    hi = P["fine_minus_smooth_angle2"]["diff_pp_alt_minus_base"]
    lo = P["fine_minus_smooth_angle0"]["diff_pp_alt_minus_base"]
    v["H1_sampling_aliasing"] = {
        "fine_minus_smooth_high_pp": hi, "fine_minus_smooth_low_pp": lo,
        "half_minus_int_phase_fine_pp": P["half_minus_int_phase_unique_fine"]["diff_pp_alt_minus_base"],
        "verdict": ("supported" if (hi is not None and lo is not None
                                     and hi <= RULES["h1_fine_minus_smooth_high_pp"]
                                     and (hi - lo) <= -RULES["h1_interaction_pp"])
                    else "not_supported_as_stated")}
    v["H2_plane_error"] = {
        "perturbed_minus_exact_pp": P["perturbed_minus_exact_plane_unique"]["diff_pp_alt_minus_base"],
        "reciprocal_correct_rise_pp": P["perturbed_minus_exact_plane_reciprocal_correct"]["diff_pp_alt_minus_base"],
        "footprint_err_perturbed_median_px": probes_summary["summary"]["footprint_err_perturbed_median"],
        "verdict": ("supported" if P["perturbed_minus_exact_plane_unique"]["diff_pp_alt_minus_base"] is not None
                    and P["perturbed_minus_exact_plane_unique"]["diff_pp_alt_minus_base"] <= RULES["h2_plane_drop_pp"]
                    else "not_supported_as_stated")}
    v["H3_photometric"] = {
        "affine_pp": P["affine_minus_identity_unique"]["diff_pp_alt_minus_base"],
        "gamma_pp": P["gamma_minus_identity_unique"]["diff_pp_alt_minus_base"],
        "blur_pp": P["blur_minus_identity_unique"]["diff_pp_alt_minus_base"],
        "blur_uniqueness_correct_rise_pp": P["blur_minus_identity_uniqueness_correct_unique"]["diff_pp_alt_minus_base"],
        "verdict_detail": {
            "affine_invariance": ("supported" if P["affine_minus_identity_unique"]["diff_pp_alt_minus_base"] is not None
                                  and abs(P["affine_minus_identity_unique"]["diff_pp_alt_minus_base"]) <= RULES["h3_affine_abs_pp"]
                                  else "not_supported_as_stated"),
            "gamma_harms": ("supported" if P["gamma_minus_identity_unique"]["diff_pp_alt_minus_base"] is not None
                            and P["gamma_minus_identity_unique"]["diff_pp_alt_minus_base"] <= RULES["h3_gamma_drop_pp"]
                            else "not_supported_as_stated"),
            "blur_ambiguity": ("supported" if P["blur_minus_identity_uniqueness_correct_unique"]["diff_pp_alt_minus_base"] is not None
                               and P["blur_minus_identity_uniqueness_correct_unique"]["diff_pp_alt_minus_base"] >= RULES["h3_blur_uniq_correct_pp"]
                               else "not_supported_as_stated")}}
    uq = retained["w46"]["uniqueness_rejections"]
    v["H4_correct_localised_uniqueness"] = {
        "share": uq["share_correct_localised"], "n": uq["n"],
        "margin_median_correct_localised": uq["margin_median_correct_localised"],
        "verdict": ("supported" if uq["share_correct_localised"] is not None
                    and uq["share_correct_localised"] >= RULES["h4_correct_localised_share_of_uniq"]
                    else "not_supported_as_stated")}
    rc = retained["w46"]["reciprocal_rejections"]
    v["H5_reciprocal_at_correct_winner"] = {
        "share_retained_correct_localised": rc["share_correct_localised"], "n": rc["n"],
        "fresh_perturbed_localised_share": probes_summary["summary"]["unique_perturbed_reciprocal_localised_share"],
        "verdict": ("supported" if rc["share_correct_localised"] is not None
                    and rc["share_correct_localised"] >= RULES["h5_correct_localised_share_of_recip"]
                    else "not_supported_as_stated")}
    # H6: marginal high-vs-low angle gradient (accepted_correct among all denom)
    # vs within-sv>=0.8 stratum gradient.
    def frac(tab, lo_label, hi_label):
        a = tab[lo_label]["accepted_correct"]["fraction"]
        b = tab[hi_label]["accepted_correct"]["fraction"]
        return None if (a is None or b is None) else b - a
    marg = frac(retained["w46"]["strata"]["by_angle_median"], "1", "3")
    within = frac(retained["w46"]["angle_by_svmin_cross"]["sv>=0.8"], "1", "3")
    atten = None
    if marg not in (None, 0) and within is not None:
        atten = _f(1.0 - abs(within) / abs(marg))
    v["H6_confounding"] = {
        "marginal_high_minus_low_angle_pp": _f(100 * marg) if marg is not None else None,
        "within_sv_ge_0.8_pp": _f(100 * within) if within is not None else None,
        "attenuation_fraction": atten,
        "verdict": ("supported" if atten is not None and atten >= RULES["h6_attenuation_fraction"]
                    else "not_supported_as_stated")}
    v["analytic_seam"] = analytic["results"]
    return v


def run_report(out_dir):
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    check_preregistration(out_dir)
    retained = json.loads((out_dir / "retained.json").read_text(encoding="utf-8"))
    probes_summary = json.loads((out_dir / "probes_summary.json").read_text(encoding="utf-8"))
    analytic = json.loads((out_dir / "analytic.json").read_text(encoding="utf-8"))
    verdicts = hypothesis_verdicts(retained, probes_summary, analytic)
    attribution = {
        "schema": SCHEMA, "stage": "attribution_verdicts",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hypotheses": verdicts,
        "decision_rules": RULES,
        "timings_s": {"report_s": time.perf_counter() - t0},
    }
    (out_dir / "attribution.json").write_text(
        json.dumps(attribution, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    (out_dir / "REPORT.md").write_text(build_report(retained, probes_summary, analytic, verdicts),
                                       encoding="utf-8")
    _write_sums(out_dir, ["PREREGISTRATION.json", "retained.json", "probes.jsonl",
                          "probes_summary.json", "analytic.json", "attribution.json", "REPORT.md"])
    return attribution


def _fmt(x, nd=3):
    return "n/a" if x is None else f"{float(x):.{nd}f}"


def build_report(retained, probes_summary, analytic, verdicts):
    w46 = retained["w46"]; w47 = retained["w47"]; S = probes_summary["summary"]
    P = S["paired"]
    lines = [
        "# W48 attribution — why high-angle unique positives lose acceptance (frozen W46 matcher)",
        "",
        "Evaluation-only. Retained controls only (hash-verified W46/W47 "
        "`controls_pairs.jsonl`); blind rows never opened; no retained pair "
        "rescored; matcher/thresholds/gates unchanged. Reciprocal/geometric "
        "absences are upstream short-circuits and are counted as "
        "not-evaluated, never inferred.",
        "",
        "## Retained W46 positives (LOO denominator)",
        "",
        f"- Denominator {w46['denominator_loo_positive']} "
        f"(pre-matcher excluded {w46['pre_matcher_excluded_positive_rows']}); "
        f"localised {w46['localized']['n']} "
        f"({_fmt(w46['localized']['fraction'])}), accepted-correct "
        f"{w46['accepted_correct']['n']} ({_fmt(w46['accepted_correct']['fraction'])}), "
        f"accepted-correct|localised {_fmt(w46['accepted_correct_of_localized']['fraction'])}.",
        f"- Categories: {json.dumps(w46['categories'])}",
        f"- Among localised winners: {json.dumps(w46['categories_among_localized'])}",
        f"- Uniqueness rejections: {w46['uniqueness_rejections']['n']} total, "
        f"{w46['uniqueness_rejections']['n_correct_localised']} correct-localised "
        f"(share {_fmt(w46['uniqueness_rejections']['share_correct_localised'])}), "
        f"median margin (correct-localised) {_fmt(w46['uniqueness_rejections']['margin_median_correct_localised'])} "
        f"vs frozen uniqueness margin {_fmt(UNIQUENESS_MARGIN)}.",
        f"- Reciprocal rejections: {w46['reciprocal_rejections']['n']} total, "
        f"{w46['reciprocal_rejections']['n_correct_localised']} correct-localised "
        f"(share {_fmt(w46['reciprocal_rejections']['share_correct_localised'])}), "
        f"median reverse pass-fraction {_fmt(w46['reciprocal_rejections']['pass_fraction_median_correct_localised'])} "
        f"(frozen gate >=0.5), median n_pass {_fmt(w46['reciprocal_rejections']['n_pass_median_correct_localised'],1)}.",
        f"- Not evaluated (short-circuit): reciprocal {w46['non_evaluated_counts']['reciprocal_not_evaluated']}, "
        f"geometric {w46['non_evaluated_counts']['geometric_not_evaluated']} of {w46['denominator_loo_positive']}.",
        "",
        "## Retained W47 synthetic (genuine repeats vs unique)",
        "",
    ]
    for kind, g in sorted(w47["by_kind"].items()):
        lines.append(f"- `{kind}` n={g['denominator']}: credible "
                     f"{g['credible']['n']} ({_fmt(g['credible']['fraction'])}), "
                     f"categories {json.dumps(g['categories'])}, "
                     f"twin-minus-true median {_fmt(g['twin_minus_true_cost_median'])}.")
    lines += [
        "",
        "## Fresh paired probes (deterministic, seed 48048; images identical within plane/photo pairs)",
        "",
        f"- Records {probes_summary['n_records']}; timings {json.dumps(probes_summary['timings_s'])}.",
        f"- Baseline exact-plane/identity cells: {json.dumps(S['baseline_cells_exact_identity'])}",
        f"- Fine-minus-smooth (unique): low angle {_fmt(P['fine_minus_smooth_angle0']['diff_pp_alt_minus_base'],1)}pp, "
        f"high angle {_fmt(P['fine_minus_smooth_angle2']['diff_pp_alt_minus_base'],1)}pp "
        f"(discordants high: base-only {P['fine_minus_smooth_angle2']['base_only']}, alt-only {P['fine_minus_smooth_angle2']['alt_only']}).",
        f"- Half-minus-integer phase (unique fine): {_fmt(P['half_minus_int_phase_unique_fine']['diff_pp_alt_minus_base'],1)}pp.",
        f"- Perturbed (+4deg) minus exact plane (unique): {_fmt(P['perturbed_minus_exact_plane_unique']['diff_pp_alt_minus_base'],1)}pp credible@true; "
        f"correct-localised reciprocal rejections {_fmt(P['perturbed_minus_exact_plane_reciprocal_correct']['diff_pp_alt_minus_base'],1)}pp; "
        f"footprint RMS median {_fmt(S['footprint_err_perturbed_median'])}px.",
        f"- Photo (unique, exact plane): affine {_fmt(P['affine_minus_identity_unique']['diff_pp_alt_minus_base'],1)}pp, "
        f"gamma {_fmt(P['gamma_minus_identity_unique']['diff_pp_alt_minus_base'],1)}pp, "
        f"blur {_fmt(P['blur_minus_identity_unique']['diff_pp_alt_minus_base'],1)}pp; "
        f"blur correct-localised uniqueness rise {_fmt(P['blur_minus_identity_uniqueness_correct_unique']['diff_pp_alt_minus_base'],1)}pp.",
        f"- Matched periodic negatives (exact/identity): categories {json.dumps(S['periodic_baseline_categories'])}, "
        f"credible@twins {S['periodic_baseline_at_twin_credible']}/{S['periodic_baseline_n']}; "
        f"perturbed plane: {json.dumps(S['periodic_perturbed_categories'])}, "
        f"credible@twin {S['periodic_perturbed_at_twin_credible']}, credible@true {S['periodic_perturbed_credible_true']}.",
        f"- Twin-minus-true cost median: periodic baseline {_fmt(S['twin_minus_true_cost_median_periodic_baseline'])}, "
        f"unique baseline {_fmt(S['twin_minus_true_cost_median_unique_baseline'])}.",
        "",
        "## Analytic controls / W46 seam",
        "",
        f"- Identity displacement max err: {_fmt(analytic['results']['identity_displacement_max_err_px'])}px.",
        f"- Baseline fresh unique: {json.dumps(analytic['results']['baseline_unique'])}",
        f"- Flat target: {json.dumps(analytic['results']['flat_target'])}",
        f"- Shuffled templates: {json.dumps(analytic['results']['shuffled_wrong_templates'])}",
        f"- Axis-aligned +6px plant (W46 seam, fresh fixture): {json.dumps(analytic['results']['axis_aligned_plant_w46_style'])}",
        "",
        "## Hypothesis verdicts (frozen rules in PREREGISTRATION.json)",
        "",
    ]
    for h, val in verdicts.items():
        if h == "analytic_seam":
            continue
        lines.append(f"- **{h}**: {json.dumps(val)}")
    lines += [
        "",
        "## Interpretation and next step",
        "",
        build_interpretation(verdicts, retained, S),
        "",
        "Evidence: `D:/ARCMesh/W48-attribution-20261212/` "
        "(`PREREGISTRATION.json`, `retained.json`, `probes.jsonl`, "
        "`probes_summary.json`, `analytic.json`, `attribution.json`, "
        "`REPORT.md`, `SHA256SUMS.txt`). No blind rows opened, no retained "
        "pair rescored, no matcher/threshold/gate change, no rerun of "
        "W46/W47, no reconstruction/production edits, no GPU/downloads/"
        "installs/deletes/commits.",
        "",
    ]
    return "\n".join(lines) + "\n"


def build_interpretation(verdicts, retained, S):
    sup = [h for h in ("H1_sampling_aliasing", "H2_plane_error", "H4_correct_localised_uniqueness",
                       "H5_reciprocal_at_correct_winner", "H6_confounding")
           if verdicts[h]["verdict"] == "supported"]
    h3 = verdicts["H3_photometric"]["verdict_detail"]
    parts = []
    if sup:
        parts.append("Supported as stated: " + ", ".join(sup) + ".")
    else:
        parts.append("No headline hypothesis is supported as stated; see verdicts above.")
    parts.append("Photometric detail: " + json.dumps(h3) + ".")
    parts.append(
        "One justified falsifiable next step (new preregistration required, identical "
        "matcher hashes/gates/constants, fresh synthetic/LOO controls only — never the "
        "blind pairs): change exactly ONE factor — the mechanism with the largest "
        "isolated paired degradation above — behind the full stage-1 gate set "
        "(genuine-repeat periodic controls included). If that factor is sampling, "
        "the candidate is supersampled/area-filtered template and target sampling "
        "in the forward/reverse warps (images unchanged); if it is plane error, the "
        "candidate is a robust plane fit (neighbour weighting/GNC) with the footprint "
        "RMS reported per pair; if neither isolates, the justified conclusion is that "
        "the retained controls carry no independent exploitable signal beyond the "
        "frozen gates and the endpoint stays inconclusive. Passing every unchanged "
        "gate on fresh controls would license one new blind pass; failing the chosen "
        "factor's paired effect under the new freeze would falsify it.")
    return " ".join(parts)


def _write_sums(out_dir, names):
    lines = []
    for name in names:
        p = Path(out_dir) / name
        if p.exists():
            lines.append(f"{_sha256(p)} *{name}")
    (Path(out_dir) / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description="W48 attribution (evaluation-only)")
    ap.add_argument("--mode", required=True,
                    choices=["preregister", "analyze", "analytic", "probes", "report"])
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args(argv)
    out = Path(args.out)
    if args.mode == "preregister":
        payload = write_preregistration(out)
        print(f"preregistered -> {out / 'PREREGISTRATION.json'}")
        return payload
    if args.mode == "analyze":
        r = run_analyze(out)
        print(f"retained analysis done in {r['timings_s']['total_s']:.1f}s -> {out / 'retained.json'}")
        return r
    if args.mode == "analytic":
        r = run_analytic(out)
        print(f"analytic done in {r['timings_s']['total_s']:.1f}s -> {out / 'analytic.json'}")
        return r
    if args.mode == "probes":
        summary, timings = run_probes(out)
        print(f"probes done: {timings} -> {out / 'probes.jsonl'}")
        return summary
    if args.mode == "report":
        r = run_report(out)
        print(f"report done -> {out / 'REPORT.md'}")
        return r
    raise W48Refusal(args.mode)


if __name__ == "__main__":
    main()
