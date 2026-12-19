#!/usr/bin/env python3
"""W40 evaluation-only photometrically-corroborated occlusion diagnostic.

Four arms on identical selected pixels, all scored inside
tools/w40_photometric_occlusion_probe.cpp, which reuses the frozen
W38/W39 implementation by inclusion:
  base  actual native arcmesh::scoreDepthHypothesis;
  w38   frozen W38 masked ZNCC (centre-connected RGB support v2);
  w39   W38 plus per-sample source rejection on RGB-derived native
        sweep source depths alone (production 2% margin);
  w40   W39 rejection corroborated by independent local photometric
        evidence (the single change under test). A depth candidate is
        dropped iff an affine photometric model fitted ONLY on the
        depth-consistent anchor samples of the same source/hypothesis
        (candidates excluded, so a sample cannot move its own expected
        value) is admissible (>=5 anchors, reference variance >=1e-4,
        source variance >= flat epsilon, positive gain, anchor RMS
        <= 0.5*sqrt(anchor reference variance)) and predicts the sample
        with residual > max(4*anchor RMS, 0.04). Otherwise the sample
        is kept (fail closed, exactly W38 for that source). The floor
        0.04 is derived before eval from the frozen fixture noise
        (sigma 0.008/channel -> ~0.0085 residual sigma; 0.04 ~ 4.7x).
        No constant was swept.
Fixtures are the frozen W39 analytic/realistic templates regenerated
(via the W39 driver module, imported not copied) with fresh disjoint
seeds, with a preregistered per-source photometric transform applied
to the two source views only (affine gain/offset, plus a smooth
horizontal illumination gradient in one source), so brightness
 robustness on correct surfaces is exercised by the eval itself.
Evaluation arrays are used only for generation/selection/scoring
gates, never written to the probe input. Method/gates/seeds are
frozen in D:/ARCMesh/W40-photometric-occlusion-20261212/
PREREGISTRATION.json before any dev/eval fixture scoring.

Modes:
  dev-check   DEV seeds only (4001/4002): fixture adequacy + report.
  evaluate    FRESH eval seeds only (40101/40201): preregistered gates.
No production code is modified and no W19-W39/real inputs are used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w39_source_occlusion_probe as w39  # noqa: E402

# Frozen W38/W39 settings reused unchanged (asserted against w39 module).
TAU_STEP_RGB = w39.TAU_STEP_RGB
MIN_COMPONENT_SAMPLES = w39.MIN_COMPONENT_SAMPLES
MIN_COMPONENT_VARIANCE = w39.MIN_COMPONENT_VARIANCE
OCCLUSION_MARGIN = w39.OCCLUSION_MARGIN
MIN_KEPT_SAMPLES = w39.MIN_KEPT_SAMPLES
MIN_KEPT_REF_VARIANCE = w39.MIN_KEPT_REF_VARIANCE
PATCH_RADIUS = w39.PATCH_RADIUS
PLANE_COUNT = w39.PLANE_COUNT
MIN_DEPTH = w39.MIN_DEPTH
MAX_DEPTH = w39.MAX_DEPTH
MIN_SUPPORT = w39.MIN_SUPPORT
FLAT_EPS = w39.FLAT_EPS
IMAGE_W = w39.IMAGE_W
IMAGE_H = w39.IMAGE_H
STRATA_CAPS = dict(w39.STRATA_CAPS)
CONTROL_STRATA = w39.CONTROL_STRATA
MIN_OCCLUDED_MISTAKES_POOLED = w39.MIN_OCCLUDED_MISTAKES_POOLED
MIN_OCCLUDED_MISTAKES_PER_FIXTURE = w39.MIN_OCCLUDED_MISTAKES_PER_FIXTURE

# Frozen W40 photometric constants (mirror the C++; asserted by tests).
PHOTO_FLOOR_ABS = 0.04
PHOTO_SIGMA = 4.0
ANCHOR_MAX_RMS_FRACTION = 0.5

DEV_SEEDS = {"analytic": 4001, "realistic": 4002}
EVAL_SEEDS = {"analytic": 40101, "realistic": 40201}
EVIDENCE_DEFAULT = Path("D:/ARCMesh/W40-photometric-occlusion-20261212")

# Preregistered source-view photometric transforms (view index -> params).
# Reference view (index 0) is unchanged. Applied after rendering/noise.
PHOTO_TRANSFORMS = {
    1: {"gain": 0.85, "offset": 0.10, "gradient": 0.0},
    2: {"gain": 1.08, "offset": -0.06, "gradient": 0.10},
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8")


# ---------------------------------------------------------------------------
# Photometric model (pure mirror of the C++ rule; used by tests only --
# scoring itself happens in the C++ probe, never here)
# ---------------------------------------------------------------------------

def fit_photo_model(anchor_ref, anchor_src, flat_eps=FLAT_EPS):
    """Affine r = a*s + b over anchors; admissible gates as in the C++."""
    refs = [float(v) for v in anchor_ref]
    srcs = [float(v) for v in anchor_src]
    model = {"ok": False, "a": 0.0, "b": 0.0, "rms": 0.0,
             "threshold": PHOTO_FLOOR_ABS, "anchors": len(refs),
             "var_ref": 0.0, "var_src": 0.0}
    n = len(refs)
    if n != len(srcs) or n < MIN_KEPT_SAMPLES:
        return model
    mean_r = sum(refs) / n
    mean_s = sum(srcs) / n
    var_r = sum((v - mean_r) ** 2 for v in refs) / n
    var_s = sum((v - mean_s) ** 2 for v in srcs) / n
    cov = sum((r - mean_r) * (s - mean_s) for r, s in zip(refs, srcs)) / n
    model["var_ref"] = var_r
    model["var_src"] = var_s
    if var_r < MIN_KEPT_REF_VARIANCE or var_s < flat_eps or not var_s > 0.0:
        return model
    a = cov / var_s
    b = mean_r - a * mean_s
    rms = math.sqrt(sum((r - (a * s + b)) ** 2 for r, s in zip(refs, srcs)) / n)
    model.update({"a": a, "b": b, "rms": rms,
                  "threshold": max(PHOTO_SIGMA * rms, PHOTO_FLOOR_ABS)})
    model["ok"] = bool(a > 0.0 and math.isfinite(a) and math.isfinite(b)
                       and rms <= ANCHOR_MAX_RMS_FRACTION * math.sqrt(var_r))
    return model


def photo_evidence(model, ref_value, src_value):
    if not model["ok"]:
        return False
    return abs(float(ref_value) - (model["a"] * float(src_value) + model["b"])) > model["threshold"]


def apply_source_photometric(image, view_index):
    """Preregistered brightness transform for source views (pure)."""
    params = PHOTO_TRANSFORMS[view_index]
    img = np.asarray(image, dtype=float)
    grad = params["gradient"]
    if grad:
        cols = np.linspace(-0.5, 0.5, img.shape[1])[None, :, None]
        img = img * (1.0 + grad * cols)
    img = img * params["gain"] + params["offset"]
    return np.clip(img, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Four-arm gates (adapted from the frozen W39 gate arithmetic)
# ---------------------------------------------------------------------------

def compute_gates40(records, depths=None):
    """Preregistered four-arm gates from merged per-pixel records.

    Required record fields: fixture, stratum, truth_z (float|None),
    occluded_in_sources, per arm (base/w38/w39/w40) status/plane/depth/
    support, component_size, used_fallback, w39 vote counters and w40
    vote counters (incl. at-base/w38/w40-winner planes). Status 2 =
    winner. Evaluation fields are used only here, never for scoring.
    """
    if depths is None:
        depths = w39.plane_depths(MIN_DEPTH, MAX_DEPTH, PLANE_COUNT)
    arms = ("base", "w38", "w39", "w40")

    def enrich(rec):
        out = dict(rec)
        tz = rec.get("truth_z")
        out["has_truth"] = tz is not None and math.isfinite(tz)
        if out["has_truth"]:
            idx = w39.nearest_plane_index(depths, tz)
            step = w39.local_plane_step(depths, idx)
            out["nearest_plane"] = idx
            out["local_step"] = step
            for arm in arms:
                out[f"{arm}_correct"] = rec[f"{arm}_status"] == 2 and rec[f"{arm}_plane"] == idx
                out[f"{arm}_acc"] = (rec[f"{arm}_status"] == 2 and
                                     abs(rec[f"{arm}_depth"] - tz) <= 1.5 * step)
            out["base_mistake"] = (rec["base_status"] == 2 and rec["base_plane"] != idx and
                                   abs(rec["base_depth"] - tz) > 1.5 * step)
        else:
            out.update({"nearest_plane": None, "base_mistake": False})
            for arm in arms:
                out[f"{arm}_correct"] = False
                out[f"{arm}_acc"] = False
        return out

    recs = [enrich(r) for r in records]
    fixtures = sorted({r["fixture"] for r in recs})

    def stratum_block(sub):
        n = len(sub)
        with_truth = [r for r in sub if r["has_truth"]]
        arm_blocks = {}
        for arm in arms:
            valid = [r for r in sub if r[f"{arm}_status"] == 2]
            valid_truth = [r for r in valid if r["has_truth"]]
            correct = sum(1 for r in with_truth if r[f"{arm}_correct"])
            arm_blocks[arm] = {
                "valid": len(valid),
                "invalid": n - len(valid),
                "correct": correct,
                "depth_accurate": sum(1 for r in with_truth if r[f"{arm}_acc"]),
                "precision_correct_over_valid_truth": (
                    correct / len(valid_truth) if valid_truth else None),
                "median_abs_depth_error_valid_truth": (
                    float(np.median([abs(r[f"{arm}_depth"] - r["truth_z"])
                                     for r in valid_truth]))
                    if valid_truth else None),
                "mean_support_valid": (sum(r[f"{arm}_support"] for r in valid) / len(valid)
                                       if valid else None),
            }
        return {
            "n": n,
            "arms": arm_blocks,
            "base_mistakes": sum(1 for r in with_truth if r["base_mistake"]),
            "fallback_fraction": (sum(1 for r in sub if r.get("used_fallback")) / n if n else 0.0),
            "mean_component_size": (sum(r.get("component_size", 0) for r in sub) / n if n else 0.0),
        }

    per_stratum = {}
    for stratum in sorted({r["stratum"] for r in recs}):
        per_stratum[stratum] = stratum_block([r for r in recs if r["stratum"] == stratum])
    per_fixture = {}
    for fixture in fixtures:
        sub = [r for r in recs if r["fixture"] == fixture]
        per_fixture[fixture] = {
            "per_stratum": {s: stratum_block([r for r in sub if r["stratum"] == s])
                            for s in sorted({r["stratum"] for r in sub})},
        }

    straddle_mistakes = [r for r in recs if r["stratum"] == "straddle_in_range" and r["base_mistake"]]
    occluded_mistakes = [r for r in straddle_mistakes if r.get("occluded_in_sources", 0) >= 1]
    unoccluded_mistakes = [r for r in straddle_mistakes if r.get("occluded_in_sources", 0) < 1]
    controls = [r for r in recs if r["stratum"] in CONTROL_STRATA and r["base_acc"] and r["has_truth"]]
    negatives = [r for r in recs if r["stratum"] in ("flat_negative", "no_truth_negative")]
    out_range = [r for r in recs if r["stratum"] == "straddle_out_of_range" and r["has_truth"]]
    straddle_prev_correct = [r for r in recs
                             if r["stratum"] == "straddle_in_range" and r["base_correct"]]

    def rate(num, den):
        return (num / den) if den else None

    def per_fixture_rate(sub, arm):
        return {f: rate(len([r for r in sub if r["fixture"] == f and r[f"{arm}_correct"]]),
                        sum(1 for r in sub if r["fixture"] == f)) for f in fixtures}

    def recovered(sub, arm):
        return len([r for r in sub if r[f"{arm}_correct"]])

    def preserved(arm):
        return [r for r in controls
                if r[f"{arm}_status"] == 2 and r[f"{arm}_plane"] == r["base_plane"]]

    def new_errors(arm):
        return [r for r in controls if not r[f"{arm}_acc"]]

    def invented(arm):
        return [r for r in negatives if r[f"{arm}_status"] == 2 and r["base_status"] != 2]

    def vote39_block(sub):
        examined = sum(int(r.get("w39_samples_examined", 0)) for r in sub)
        dropped = sum(int(r.get("w39_samples_dropped", 0)) for r in sub)
        return {
            "n_pixels": len(sub),
            "examined": examined,
            "dropped": dropped,
            "dropped_fraction_of_examined": rate(dropped, examined),
            "sources_lost_below_min_kept": sum(int(r.get("w39_sources_lost", 0)) for r in sub),
            "pixels_with_any_drop": sum(1 for r in sub if r.get("w39_samples_dropped", 0)),
            "drops_at_w39_winner_total": sum(int(r.get("w39_drops_at_winner", 0)) for r in sub),
            "examined_at_w39_winner_total": sum(int(r.get("w39_examined_at_winner", 0))
                                                for r in sub),
        }

    def vote40_block(sub, prefix="w40"):
        examined = sum(int(r.get(f"{prefix}_samples_examined", 0)) for r in sub)
        cand = sum(int(r.get(f"{prefix}_depth_candidates", 0)) for r in sub)
        dropped = sum(int(r.get(f"{prefix}_samples_dropped", 0)) for r in sub)
        vetoed = sum(int(r.get(f"{prefix}_vetoed", 0)) for r in sub)
        return {
            "n_pixels": len(sub),
            "examined": examined,
            "depth_candidates": cand,
            "dropped": dropped,
            "vetoed": vetoed,
            "photo_tested": sum(int(r.get(f"{prefix}_photo_tested", 0)) for r in sub),
            "no_evidence_candidates": sum(int(r.get(f"{prefix}_no_evidence", 0)) for r in sub),
            "dropped_fraction_of_examined": rate(dropped, examined),
            "candidate_fraction_of_examined": rate(cand, examined),
            "dropped_fraction_of_candidates": rate(dropped, cand),
            "vetoed_fraction_of_candidates": rate(vetoed, cand),
            "sources_lost_below_min_kept": sum(int(r.get(f"{prefix}_sources_lost", 0)) for r in sub),
            "pixels_with_any_drop": sum(1 for r in sub if r.get(f"{prefix}_samples_dropped", 0)),
            "pixels_with_any_veto": sum(1 for r in sub if r.get(f"{prefix}_vetoed", 0)),
        }

    def at_plane_block(sub, suffix):
        # Protection binding at a named winner plane (probe counters only;
        # the subset is selected with evaluation fields, scoring is not).
        cand = sum(int(r.get(f"w40_{suffix}_depth_candidates", 0)) for r in sub)
        dropped = sum(int(r.get(f"w40_{suffix}_dropped", 0)) for r in sub)
        vetoed = sum(int(r.get(f"w40_{suffix}_vetoed", 0)) for r in sub)
        examined = sum(int(r.get(f"w40_{suffix}_examined", 0)) for r in sub)
        return {
            "n_pixels": len(sub),
            "examined": examined,
            "depth_candidates": cand,
            "dropped": dropped,
            "vetoed": vetoed,
            "dropped_fraction_of_candidates": rate(dropped, cand),
            "vetoed_fraction_of_candidates": rate(vetoed, cand),
            "pixels_with_any_veto": sum(1 for r in sub if r.get(f"w40_{suffix}_vetoed", 0)),
            "pixels_with_any_drop": sum(1 for r in sub if r.get(f"w40_{suffix}_dropped", 0)),
        }

    def flips(sub, from_arm, to_arm):
        gained = [r for r in sub if not r[f"{from_arm}_correct"] and r[f"{to_arm}_correct"]]
        lost = [r for r in sub if r[f"{from_arm}_correct"] and not r[f"{to_arm}_correct"]]
        retained = [r for r in sub if r[f"{from_arm}_correct"] and r[f"{to_arm}_correct"]]
        both_wrong = [r for r in sub if not r[f"{from_arm}_correct"] and not r[f"{to_arm}_correct"]]
        return {"n": len(sub), "gained": len(gained), "lost": len(lost),
                "retained_correct": len(retained), "both_not_correct": len(both_wrong)}

    def median_abs_err(sub, arm):
        vals = [abs(r[f"{arm}_depth"] - r["truth_z"]) for r in sub if r[f"{arm}_status"] == 2]
        return float(np.median(vals)) if vals else None

    denom_by_fixture = {f: sum(1 for r in straddle_mistakes if r["fixture"] == f) for f in fixtures}
    occ_denom_by_fixture = {f: sum(1 for r in occluded_mistakes if r["fixture"] == f)
                            for f in fixtures}
    pres40, pres39 = preserved("w40"), preserved("w39")
    err40, err39 = new_errors("w40"), new_errors("w39")
    inv40, inv39 = invented("w40"), invented("w39")

    gates = {
        "G1_pooled_straddle_mistakes": len(straddle_mistakes),
        "G1_per_fixture_straddle_mistakes": denom_by_fixture,
        "G1_pooled_controls": len(controls),
        "G1_occluded_pooled_straddle_mistakes": len(occluded_mistakes),
        "G1_occluded_per_fixture_straddle_mistakes": occ_denom_by_fixture,
        "G1_unoccluded_pooled_straddle_mistakes": len(unoccluded_mistakes),
        "G2_recovered_w40": recovered(straddle_mistakes, "w40"),
        "G2_recovery_rate_w40_pooled": rate(recovered(straddle_mistakes, "w40"),
                                            len(straddle_mistakes)),
        "G2_recovery_rate_w40_per_fixture": per_fixture_rate(straddle_mistakes, "w40"),
        "G2_recovered_w39_same_data": recovered(straddle_mistakes, "w39"),
        "G2_recovery_rate_w39_pooled": rate(recovered(straddle_mistakes, "w39"),
                                            len(straddle_mistakes)),
        "G2_recovered_w38_same_data": recovered(straddle_mistakes, "w38"),
        "G2_recovery_rate_w38_pooled": rate(recovered(straddle_mistakes, "w38"),
                                            len(straddle_mistakes)),
        "G2b_occluded_denominator": len(occluded_mistakes),
        "G2b_recovered_w40_occluded": recovered(occluded_mistakes, "w40"),
        "G2b_recovery_rate_w40_occluded_pooled": rate(recovered(occluded_mistakes, "w40"),
                                                      len(occluded_mistakes)),
        "G2b_recovery_rate_w40_occluded_per_fixture":
            per_fixture_rate(occluded_mistakes, "w40"),
        "G2b_recovery_rate_w39_occluded_pooled": rate(recovered(occluded_mistakes, "w39"),
                                                      len(occluded_mistakes)),
        "G2b_recovery_rate_w38_occluded_pooled": rate(recovered(occluded_mistakes, "w38"),
                                                      len(occluded_mistakes)),
        "G2_unoccluded_recovery_w40": rate(recovered(unoccluded_mistakes, "w40"),
                                           len(unoccluded_mistakes)),
        "G5_w40_minus_w38_recovered": (recovered(straddle_mistakes, "w40")
                                       - recovered(straddle_mistakes, "w38")),
        "G5_w40_minus_w39_recovered": (recovered(straddle_mistakes, "w40")
                                       - recovered(straddle_mistakes, "w39")),
        "G3_preserved_w40": len(pres40),
        "G3_preservation_rate_w40": rate(len(pres40), len(controls)),
        "new_errors_controls_w40": len(err40),
        "G3_preservation_rate_w39_same_data": rate(len(pres39), len(controls)),
        "new_errors_controls_w39_same_data": len(err39),
        "G3_preservation_rate_w38_same_data": rate(len(preserved("w38")), len(controls)),
        "new_errors_controls_w38_same_data": len(new_errors("w38")),
        "G4_invented_negatives_w40": len(inv40),
        "negatives_w40_valid_absolute": len([r for r in negatives if r["w40_status"] == 2]),
        "G4_invented_negatives_w39_same_data": len(inv39),
        "negatives_w39_valid_absolute": len([r for r in negatives if r["w39_status"] == 2]),
        "G4_invented_negatives_w38_same_data": len(invented("w38")),
        "negatives_w38_valid_absolute": len([r for r in negatives if r["w38_status"] == 2]),
        "negatives_base_valid_absolute": len([r for r in negatives if r["base_status"] == 2]),
        "negatives_n": len(negatives),
        "regressions": {
            "straddle_previously_correct_n": len(straddle_prev_correct),
            **{f"straddle_previously_correct_{arm}_retained": sum(
                1 for r in straddle_prev_correct if r[f"{arm}_correct"])
               for arm in ("w38", "w39", "w40")},
            **{f"straddle_previously_correct_{arm}_regressed": sum(
                1 for r in straddle_prev_correct if not r[f"{arm}_correct"])
               for arm in ("w38", "w39", "w40")},
            "controls_w40_plane_changed": len(controls) - len(pres40),
            "controls_w39_plane_changed": len(controls) - len(pres39),
            "controls_w38_plane_changed": len(controls) - len(preserved("w38")),
        },
        "paired_flips": {
            "straddle_mistakes_w38_to_w40": flips(straddle_mistakes, "w38", "w40"),
            "straddle_mistakes_w39_to_w40": flips(straddle_mistakes, "w39", "w40"),
            "straddle_prev_correct_w38_to_w40": flips(straddle_prev_correct, "w38", "w40"),
            "straddle_prev_correct_w39_to_w40": flips(straddle_prev_correct, "w39", "w40"),
            "controls_w38_to_w40_plane_preserved": {
                "n": len(controls),
                "w38_preserved_w40_preserved": sum(
                    1 for r in controls
                    if r["w38_status"] == 2 and r["w38_plane"] == r["base_plane"]
                    and r["w40_status"] == 2 and r["w40_plane"] == r["base_plane"]),
                "w38_preserved_w40_changed": sum(
                    1 for r in controls
                    if r["w38_status"] == 2 and r["w38_plane"] == r["base_plane"]
                    and not (r["w40_status"] == 2 and r["w40_plane"] == r["base_plane"])),
                "w39_preserved_w40_preserved": sum(
                    1 for r in controls
                    if r["w39_status"] == 2 and r["w39_plane"] == r["base_plane"]
                    and r["w40_status"] == 2 and r["w40_plane"] == r["base_plane"]),
                "w39_preserved_w40_changed": sum(
                    1 for r in controls
                    if r["w39_status"] == 2 and r["w39_plane"] == r["base_plane"]
                    and not (r["w40_status"] == 2 and r["w40_plane"] == r["base_plane"])),
            },
        },
        "votes_removed": {
            "w39_pooled": vote39_block(recs),
            "w39_straddle_mistakes": vote39_block(straddle_mistakes),
            "w39_occluded_mistakes": vote39_block(occluded_mistakes),
            "w39_controls": vote39_block(controls),
            "w40_pooled": vote40_block(recs),
            "w40_straddle_mistakes": vote40_block(straddle_mistakes),
            "w40_occluded_mistakes": vote40_block(occluded_mistakes),
            "w40_controls": vote40_block(controls),
        },
        "protection_at_winner_planes": {
            "at_base_winner_controls": at_plane_block(controls, "at_base"),
            "at_base_winner_straddle_prev_correct": at_plane_block(straddle_prev_correct, "at_base"),
            "at_base_winner_straddle_mistakes": at_plane_block(straddle_mistakes, "at_base"),
            "at_w38_winner_controls": at_plane_block(controls, "at_w38"),
            "at_w38_winner_straddle_mistakes": at_plane_block(straddle_mistakes, "at_w38"),
            "at_w40_winner_pooled": at_plane_block(recs, "at_w40"),
            "at_w40_winner_controls": at_plane_block(controls, "at_w40"),
            "at_w40_winner_straddle_mistakes": at_plane_block(straddle_mistakes, "at_w40"),
            "at_w40_winner_occluded_mistakes": at_plane_block(occluded_mistakes, "at_w40"),
        },
        "out_of_range": {
            "n": len(out_range),
            **{f"{arm}_nearest_rate": rate(
                   sum(1 for r in out_range if r[f"{arm}_correct"]), len(out_range))
               for arm in arms},
            **{f"{arm}_median_abs_depth_error": median_abs_err(out_range, arm)
               for arm in arms},
            **{f"{arm}_valid": sum(1 for r in out_range if r[f"{arm}_status"] == 2)
               for arm in arms},
        },
    }
    g0_ok = True  # filled by caller from the C++ selftest
    g1 = (len(straddle_mistakes) >= 60 and len(controls) >= 200 and len(fixtures) >= 1 and
          all(v >= 25 for v in denom_by_fixture.values()) and
          len(occluded_mistakes) >= MIN_OCCLUDED_MISTAKES_POOLED and
          all(v >= MIN_OCCLUDED_MISTAKES_PER_FIXTURE
              for v in occ_denom_by_fixture.values()))
    g2 = gates["G2_recovery_rate_w40_pooled"] is not None and \
        gates["G2_recovery_rate_w40_pooled"] > 0.50
    g2b = gates["G2b_recovery_rate_w40_occluded_pooled"] is not None and \
        gates["G2b_recovery_rate_w40_occluded_pooled"] > 0.40
    g3 = (gates["G3_preservation_rate_w40"] is not None and
          gates["G3_preservation_rate_w40"] >= 0.95 and len(err40) == 0)
    g4 = len(inv40) == 0
    g5 = gates["G5_w40_minus_w38_recovered"] > 0
    gates["pass"] = {"G0_parity_assumed_from_selftest": g0_ok, "G1_denominators": bool(g1),
                     "G2_recovery_majority_w40": bool(g2),
                     "G2b_occluded_recovery_w40": bool(g2b),
                     "G3_control_preservation_and_no_new_errors_w40": bool(g3),
                     "G4_no_invented_negatives_w40": bool(g4),
                     "G5_improves_vs_w38_same_data": bool(g5)}
    if not g1:
        verdict = "INCONCLUSIVE"
    elif g2 and g2b and g3 and g4 and g5:
        verdict = "PASS_MECHANISM"
    else:
        verdict = "FAIL_MECHANISM"
    gates["verdict_if_G0_passes"] = verdict
    return {"per_stratum_pooled": per_stratum, "per_fixture": per_fixture, "gates": gates}


# ---------------------------------------------------------------------------
# Probe binary IO (W40P/W40O/W40S; layout mirrors W39 v1 plus the w40 arm)
# ---------------------------------------------------------------------------

def write_probe_input(path: Path, fixture, selected):
    blob = bytearray()
    blob += b"W40P"
    blob += struct.pack("<I", 1)
    blob += struct.pack("<I", len(w39.CAMERA_CENTRES))
    for idx, centre in enumerate(w39.CAMERA_CENTRES):
        image = fixture["views"][idx]["image"]
        blob += struct.pack("<QIII", idx + 1, IMAGE_W, IMAGE_H, 0)
        blob += struct.pack("<9d", w39.FX, w39.FY, w39.CX, w39.CY, 0, 0, 0, 0, 0)
        blob += struct.pack("<9d", 1, 0, 0, 0, 1, 0, 0, 0, 1)
        blob += struct.pack("<3d", -centre[0], -centre[1], -centre[2])
        blob += image.astype("<f4").tobytes()
    blob += struct.pack("<I", len(selected))
    for rec in selected:
        blob += struct.pack("<QII", 1, rec["col"], rec["row"])
        blob += struct.pack("<I", 2)
        blob += struct.pack("<QQ", 2, 3)
        blob += struct.pack("<ddIIId", MIN_DEPTH, MAX_DEPTH, PLANE_COUNT,
                            PATCH_RADIUS, MIN_SUPPORT, FLAT_EPS)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(blob))
    return len(blob)


def _take_winner(r):
    status = r.take("<B")
    plane, cost, second, depth, support = r.take("<IdddI")
    return {"status": status, "plane": plane, "cost": cost, "second": second,
            "depth": depth, "support": support}


def parse_probe_output(path: Path):
    """Return (records, header) for a W40O file (four arms per pixel)."""
    data = path.read_bytes()
    r = w39.Reader(data)
    if r.text(4) != b"W40O":
        raise RuntimeError("bad probe output magic")
    if r.take("<I") != 1:
        raise RuntimeError("bad probe output version")
    n = r.take("<I")
    header = {
        "cache_lookups": r.take("<Q"), "cache_hits": r.take("<Q"),
        "cache_misses": r.take("<Q"), "estimator_calls": r.take("<Q"),
        "valid_entries": r.take("<Q"), "invalid_border_flat": r.take("<Q"),
        "invalid_no_winner": r.take("<Q"), "oob_lookups": r.take("<Q"),
        "estimator_seconds": r.take("<d"),
    }
    out = []
    for _ in range(n):
        _view, col, row = r.take("<QII")
        arms = {arm: _take_winner(r) for arm in ("base", "w38", "w39", "w40")}
        patch_mean, patch_var = r.take("<dd")
        comp_size = r.take("<I")
        used_fallback = r.take("<B")
        comp_var = r.take("<d")
        w39_examined, w39_dropped, w39_known, w39_lookups, w39_oob = r.take("<QQQQQ")
        w39_sources_lost = r.take("<I")
        w39_drops_at_winner, w39_examined_at_winner = r.take("<QQ")
        (w40_examined, w40_cand, w40_dropped, w40_vetoed, w40_photo,
         w40_noev, w40_known, w40_lookups, w40_oob) = r.take("<QQQQQQQQQ")
        w40_sources_lost = r.take("<I")

        def take_at():
            d, v, c, e = r.take("<QQQQ")
            return {"dropped": d, "vetoed": v, "depth_candidates": c, "examined": e}

        at_w40, at_w38, at_base = take_at(), take_at(), take_at()
        rec = {"row": row, "col": col,
               "patch_mean": patch_mean, "patch_variance": patch_var,
               "component_size": comp_size, "used_fallback": bool(used_fallback),
               "component_variance": comp_var,
               "w39_samples_examined": w39_examined, "w39_samples_dropped": w39_dropped,
               "w39_known": w39_known, "w39_lookups": w39_lookups,
               "w39_oob_lookups": w39_oob, "w39_sources_lost": w39_sources_lost,
               "w39_drops_at_winner": w39_drops_at_winner,
               "w39_examined_at_winner": w39_examined_at_winner,
               "w40_samples_examined": w40_examined,
               "w40_depth_candidates": w40_cand, "w40_samples_dropped": w40_dropped,
               "w40_vetoed": w40_vetoed, "w40_photo_tested": w40_photo,
               "w40_no_evidence": w40_noev, "w40_known": w40_known,
               "w40_lookups": w40_lookups, "w40_oob_lookups": w40_oob,
               "w40_sources_lost": w40_sources_lost}
        for suffix, block in (("at_w40", at_w40), ("at_w38", at_w38), ("at_base", at_base)):
            for key, val in block.items():
                rec[f"w40_{suffix}_{key}"] = val
        for arm, w in arms.items():
            rec[f"{arm}_status"] = w["status"]
            rec[f"{arm}_plane"] = w["plane"]
            rec[f"{arm}_cost"] = w["cost"]
            rec[f"{arm}_second"] = w["second"]
            rec[f"{arm}_depth"] = w["depth"]
            rec[f"{arm}_support"] = w["support"]
        out.append(rec)
    if r.off != len(data):
        raise RuntimeError(f"probe output trailing bytes {len(data) - r.off}")
    return out, header


def parse_source_dump(path: Path):
    """Return (entries, header) for a W40S estimator-cache dump."""
    data = path.read_bytes()
    r = w39.Reader(data)
    if r.text(4) != b"W40S":
        raise RuntimeError("bad source dump magic")
    if r.take("<I") != 1:
        raise RuntimeError("bad source dump version")
    n = r.take("<I")
    header = {"cache_lookups": r.take("<Q"), "cache_hits": r.take("<Q"),
              "cache_misses": r.take("<Q"), "estimator_calls": r.take("<Q")}
    entries = []
    for _ in range(n):
        view_id, col, row = r.take("<QII")
        valid = r.take("<B")
        depth = r.take("<d")
        entries.append({"view_id": view_id, "row": row, "col": col,
                        "valid": bool(valid), "depth": depth})
    if r.off != len(data):
        raise RuntimeError(f"source dump trailing bytes {len(data) - r.off}")
    return entries, header


# ---------------------------------------------------------------------------
# Driver stages
# ---------------------------------------------------------------------------

def run_fixture(kind, seed, label, evidence: Path, probe_exe: Path):
    started = time.monotonic()
    fixture = w39.render_fixture(kind, seed)
    for view_index in sorted(PHOTO_TRANSFORMS):
        fixture["views"][view_index]["image"] = apply_source_photometric(
            fixture["views"][view_index]["image"], view_index)
    render_s = time.monotonic() - started
    classify = w39.classify_strata(fixture)
    selected, pool_counts = w39.select_pixels(fixture, classify)
    subdir = evidence / f"{kind}-{label}"
    subdir.mkdir(parents=True, exist_ok=True)
    input_path = subdir / "probe_input.bin"
    output_path = subdir / "probe_output.bin"
    source_dump_path = subdir / "source_depths.bin"
    write_probe_input(input_path, fixture, selected)
    t0 = time.monotonic()
    proc = subprocess.run([str(probe_exe), "--trace", str(input_path), str(output_path),
                           str(source_dump_path)],
                          capture_output=True, text=True, timeout=300)
    trace_s = time.monotonic() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"probe failed for {kind}-{label}: {proc.stdout} {proc.stderr}")
    probe_records, probe_header = parse_probe_output(output_path)
    source_entries, source_header = parse_source_dump(source_dump_path)
    truth_by_view = {idx + 1: fixture["views"][idx]["truth_z"]
                     for idx in range(len(w39.CAMERA_CENTRES))}
    source_accuracy = w39.summarize_source_accuracy(source_entries, truth_by_view)
    stdout_numbers = {k: float(v) for k, v in
                      re.findall(r"(\w+)=([0-9eE+\-.]+)", proc.stdout)}
    by_key = {(r["row"], r["col"]): r for r in probe_records}
    if len(by_key) != len(selected):
        raise RuntimeError("probe output pixel count mismatch")
    ref = fixture["views"][0]
    records = []
    for rec in selected:
        y, x = rec["row"], rec["col"]
        pr = by_key[(y, x)]
        tz = float(ref["truth_z"][y, x])
        merged = {
            "fixture": f"{kind}-{label}",
            "kind": kind,
            "seed": seed,
            "stratum": rec["stratum"],
            "row": y,
            "col": x,
            "truth_z": tz if math.isfinite(tz) else None,
            "object_id": int(ref["object_id"][y, x]),
            "patch_truth_range": float(classify["patch_range"][y, x]),
            "patch_truth_finite": int(classify["patch_finite"][y, x]),
            "occluded_in_sources": int(classify["occluded_in_sources"][y, x]),
            "component_size": pr["component_size"],
            "used_fallback": pr["used_fallback"],
            "component_variance": pr["component_variance"],
            "patch_variance": pr["patch_variance"],
        }
        for arm in ("base", "w38", "w39", "w40"):
            merged[f"{arm}_status"] = pr[f"{arm}_status"]
            merged[f"{arm}_plane"] = pr[f"{arm}_plane"]
            merged[f"{arm}_depth"] = pr[f"{arm}_depth"]
            merged[f"{arm}_cost"] = pr[f"{arm}_cost"] if pr[f"{arm}_status"] == 2 else None
            merged[f"{arm}_support"] = pr[f"{arm}_support"]
        for key in ("w39_samples_examined", "w39_samples_dropped", "w39_known",
                    "w39_lookups", "w39_oob_lookups", "w39_sources_lost",
                    "w39_drops_at_winner", "w39_examined_at_winner",
                    "w40_samples_examined", "w40_depth_candidates", "w40_samples_dropped",
                    "w40_vetoed", "w40_photo_tested", "w40_no_evidence", "w40_known",
                    "w40_lookups", "w40_oob_lookups", "w40_sources_lost"):
            merged[key] = pr[key]
        for suffix in ("at_w40", "at_w38", "at_base"):
            for key in ("dropped", "vetoed", "depth_candidates", "examined"):
                merged[f"w40_{suffix}_{key}"] = pr[f"w40_{suffix}_{key}"]
        records.append(merged)
    eff = [25 if r["used_fallback"] else r["component_size"] for r in records]
    summary = {
        "kind": kind, "seed": seed, "label": label,
        "n_selected": len(selected),
        "pool_counts": pool_counts,
        "render_seconds": render_s,
        "trace_seconds": trace_s,
        "trace_pixels_per_second": (len(selected) / trace_s) if trace_s > 0 else None,
        "mean_effective_masked_samples": float(np.mean(eff)) if eff else None,
        "mean_effective_mask_fraction": float(np.mean(eff) / 25.0) if eff else None,
        "input_sha256": sha256_file(input_path),
        "output_sha256": sha256_file(output_path),
        "source_dump_sha256": sha256_file(source_dump_path),
        "probe_header": probe_header,
        "source_dump_header": source_header,
        "estimator_stdout_numbers": stdout_numbers,
        "source_depth_accuracy": source_accuracy,
        "probe_stdout": proc.stdout.strip(),
    }
    write_json(subdir / "selected_pixels.json",
               {"kind": kind, "seed": seed, "pools": pool_counts, "pixels": records})
    merged = dict(summary)
    merged["records"] = records
    merged["source_entries"] = source_entries
    merged["truth_by_view"] = truth_by_view
    return merged


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["dev-check", "evaluate"])
    parser.add_argument("--evidence", type=Path, default=EVIDENCE_DEFAULT)
    parser.add_argument("--probe", type=Path,
                        default=EVIDENCE_DEFAULT / "w40_probe.exe")
    args = parser.parse_args(argv)
    started = time.monotonic()
    seeds = DEV_SEEDS if args.mode == "dev-check" else EVAL_SEEDS
    label = "dev" if args.mode == "dev-check" else "eval"
    results = []
    for kind in ("analytic", "realistic"):
        res = run_fixture(kind, seeds[kind], label, args.evidence, args.probe)
        results.append(res)
        print(f"{kind} seed={seeds[kind]} n={res['n_selected']} "
              f"render={res['render_seconds']:.2f}s trace={res['trace_seconds']:.3f}s")
    all_records = [r for res in results for r in res["records"]]
    gates = compute_gates40(all_records)
    pooled_entries = []
    pooled_truth = {}
    for fi, res in enumerate(results):
        for e in res["source_entries"]:
            pooled_entries.append({**e, "view_id": e["view_id"] + fi * 100})
        for vid, arr in res["truth_by_view"].items():
            pooled_truth[vid + fi * 100] = arr
    gates["gates"]["source_depth_accuracy_pooled"] = w39.summarize_source_accuracy(
        pooled_entries, pooled_truth)
    gates["gates"]["source_depth_accuracy_per_fixture"] = {
        f"{res['kind']}-{label}": res["source_depth_accuracy"] for res in results}
    driver_summary = {
        "mode": args.mode,
        "label": label,
        "seeds": seeds,
        "settings": {"tau_step_rgb": TAU_STEP_RGB,
                     "min_component_samples": MIN_COMPONENT_SAMPLES,
                     "min_component_variance": MIN_COMPONENT_VARIANCE,
                     "occlusion_margin": OCCLUSION_MARGIN,
                     "min_kept_samples": MIN_KEPT_SAMPLES,
                     "min_kept_ref_variance": MIN_KEPT_REF_VARIANCE,
                     "photo_floor_abs": PHOTO_FLOOR_ABS,
                     "photo_sigma": PHOTO_SIGMA,
                     "anchor_max_rms_fraction": ANCHOR_MAX_RMS_FRACTION,
                     "photo_transforms_source_views": PHOTO_TRANSFORMS,
                     "patch_radius": PATCH_RADIUS, "plane_count": PLANE_COUNT,
                     "min_depth": MIN_DEPTH, "max_depth": MAX_DEPTH,
                     "min_support": MIN_SUPPORT, "flat_epsilon": FLAT_EPS},
        "fixtures": [{k: v for k, v in res.items()
                      if k not in ("records", "source_entries", "truth_by_view")}
                     for res in results],
        "total_seconds": time.monotonic() - started,
        "gates": gates["gates"],
    }
    out_name = "audit_dev.json" if label == "dev" else "audit.json"
    write_json(args.evidence / out_name, {"summary": driver_summary, "gates": gates,
                                          "records": all_records})
    print(json.dumps(driver_summary["gates"], indent=2))
    print(f"verdict_if_G0_passes={gates['gates']['verdict_if_G0_passes']} "
          f"audit={args.evidence / out_name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
