#!/usr/bin/env python3
"""W41 evaluation-only projective-warp patch scoring diagnostic.

Three arms on identical selected pixels, all scored inside
tools/w41_projective_warp_probe.cpp:
  base  actual native arcmesh::scoreDepthHypothesis;
  w38   frozen W38 masked ZNCC (centre-connected RGB support, centre-
        anchored v2; fallback to full patch if <5 samples or luminance
        variance <1e-4), patch translated at the projected centre;
  w41   the same W38 mask and ZNCC, but each masked reference sample is
        projected through the hypothesis plane (constant reference
        camera-z = hypothesis depth) into each source before sampling --
        the single change under test. No source-depth estimate and no
        evaluation-side array enters any arm.
With equal intrinsics, parallel optical axes and coplanar centres the
warp is exactly centre-projection-plus-offset (a mathematical no-op,
asserted in the C++ selftest as the negative control). The fixtures
here therefore use NONPARALLEL orbit cameras (reference fronto at the
origin; sources on a 2.20 m orbit ring at azimuth +/-14 deg looking at
the object centre), rendered consistently from the world templates
imported from the frozen W39 driver, with visibility and camera-z
labels computed per view. Templates, strata caps and sweep settings
are the frozen W38/W39 ones; source views additionally carry the
preregistered W40 brightness transforms. Method/gates/seeds are frozen
in D:/ARCMesh/W41-projective-warp-20261212/PREREGISTRATION.json before
any dev/eval fixture scoring.

Modes:
  dev-check   DEV seeds only (4101/4102): fixture adequacy + report.
  evaluate    FRESH eval seeds only (41101/41201): preregistered gates.
No production code is modified and no W19-W40/real inputs are used.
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
import w40_photometric_occlusion_probe as w40  # noqa: E402

# Frozen W38/W39 settings reused unchanged (asserted against w39 module).
TAU_STEP_RGB = w39.TAU_STEP_RGB
MIN_COMPONENT_SAMPLES = w39.MIN_COMPONENT_SAMPLES
MIN_COMPONENT_VARIANCE = w39.MIN_COMPONENT_VARIANCE
PATCH_RADIUS = w39.PATCH_RADIUS
PLANE_COUNT = w39.PLANE_COUNT
MIN_DEPTH = w39.MIN_DEPTH
MAX_DEPTH = w39.MAX_DEPTH
MIN_SUPPORT = w39.MIN_SUPPORT
FLAT_EPS = w39.FLAT_EPS
IMAGE_W = w39.IMAGE_W
IMAGE_H = w39.IMAGE_H
FX = w39.FX
FY = w39.FY
CX = w39.CX
CY = w39.CY
NOISE_SIGMA = w39.NOISE_SIGMA
STRATA_CAPS = dict(w39.STRATA_CAPS)
CONTROL_STRATA = w39.CONTROL_STRATA
MIN_OCCLUDED_MISTAKES_POOLED = w39.MIN_OCCLUDED_MISTAKES_POOLED
MIN_OCCLUDED_MISTAKES_PER_FIXTURE = w39.MIN_OCCLUDED_MISTAKES_PER_FIXTURE
PHOTO_TRANSFORMS = dict(w40.PHOTO_TRANSFORMS)

# Frozen W41 orbit geometry (preregistered; never swept). Reference at
# azimuth/elevation 0 on the ring (centre exactly the origin, identity
# rotation, as in W38/W39); sources converged on the object centre.
ORBIT_TARGET = (0.0, 0.0, 2.20)
ORBIT_DISTANCE = 2.20
ORBIT_POSES = (  # (azimuth_deg, elevation_deg) per view index 0,1,2
    (0.0, 0.0),
    (14.0, 5.0),
    (-14.0, -4.0),
)
# Warp displacement histogram edges (px), mirroring the C++ counters.
WARP_BIN_EDGES = (0.0, 0.01, 0.05, 0.10, 0.25, 0.50, 1.00, math.inf)

DEV_SEEDS = {"analytic": 4101, "realistic": 4102}
EVAL_SEEDS = {"analytic": 41101, "realistic": 41201}
EVIDENCE_DEFAULT = Path("D:/ARCMesh/W41-projective-warp-20261212")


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
# Orbit cameras + projective warp (pure helpers; covered by unit tests)
# ---------------------------------------------------------------------------

def look_at_rotation(centre, target):
    """World-to-camera rotation rows (x right, y down, z forward)."""
    centre = np.asarray(centre, dtype=float)
    target = np.asarray(target, dtype=float)
    fwd = target - centre
    fwd = fwd / np.linalg.norm(fwd)
    x_axis = np.cross(np.array([0.0, 1.0, 0.0]), fwd)
    x_axis = x_axis / np.linalg.norm(x_axis)
    y_axis = np.cross(fwd, x_axis)
    return np.stack([x_axis, y_axis, fwd])


def orbit_cameras():
    """Frozen W41 views: (centre, R, t, azimuth_deg, elevation_deg) each.

    Centre = target + distance * (-sin(az)cos(el), -sin(el),
    -cos(az)cos(el)); view 0 is exactly (0,0,0)/identity.
    """
    target = np.asarray(ORBIT_TARGET, dtype=float)
    cams = []
    for az_deg, el_deg in ORBIT_POSES:
        az = math.radians(az_deg)
        el = math.radians(el_deg)
        direction = np.array([-math.sin(az) * math.cos(el), -math.sin(el),
                              -math.cos(az) * math.cos(el)])
        centre = target + ORBIT_DISTANCE * direction
        rotation = look_at_rotation(centre, target)
        translation = -rotation @ centre
        cams.append({"centre": centre, "rotation": rotation,
                     "translation": translation,
                     "azimuth_deg": az_deg, "elevation_deg": el_deg})
    return cams


def project_world(points, cam):
    """Pinhole projection of world points (...,3) -> (u, v, camera_z)."""
    pts = np.asarray(points, dtype=float)
    with np.errstate(invalid="ignore"):
        rel = pts @ cam["rotation"].T + cam["translation"]
    z = rel[..., 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        u = FX * rel[..., 0] / z + CX
        v = FY * rel[..., 1] / z + CY
    return u, v, z


def warp_source_uv(ref_cam, src_cam, ref_u, ref_v, depth):
    """Projective warp of one reference sample at constant reference-z.

    Reference camera point at camera-z=depth -> world (applyInverse) ->
    source camera projection. Returns (u, v) or (nan, nan) when invalid.
    """
    ref_pt = np.array([(ref_u - CX) / FX * depth, (ref_v - CY) / FY * depth, depth])
    world = ref_cam["rotation"].T @ (ref_pt - ref_cam["translation"])
    src_pt = src_cam["rotation"] @ world + src_cam["translation"]
    if not np.all(np.isfinite(src_pt)) or src_pt[2] <= 0.0:
        return (float("nan"), float("nan"))
    return (float(FX * src_pt[0] / src_pt[2] + CX), float(FY * src_pt[1] / src_pt[2] + CY))


def warp_displacement(ref_cam, src_cam, x, y, dx, dy, depth):
    """Warped UV minus W38 translated UV (centre projection + offset)."""
    cu, cv = warp_source_uv(ref_cam, src_cam, float(x), float(y), depth)
    su, sv = warp_source_uv(ref_cam, src_cam, float(x + dx), float(y + dy), depth)
    return (su - (cu + dx), sv - (cv + dy))


def warp_histogram(displacements):
    """Bin magnitudes (px) into the frozen W41 histogram (pure)."""
    bins = [0] * 7
    total = 0
    for d in displacements:
        m = abs(float(d))
        if not math.isfinite(m):
            continue
        total += 1
        for i in range(7):
            if WARP_BIN_EDGES[i] <= m < WARP_BIN_EDGES[i + 1]:
                bins[i] += 1
                break
    return {"count": total, "bins": bins}


# ---------------------------------------------------------------------------
# Three-arm gates (W40 G1-G5 preserved verbatim, candidate w41)
# ---------------------------------------------------------------------------

def compute_gates41(records, depths=None):
    """Preregistered three-arm gates from merged per-pixel records.

    Required record fields: fixture, stratum, truth_z (float|None),
    occluded_in_sources, per arm (base/w38/w41) status/plane/depth/support,
    component_size, used_fallback. Status 2 = winner. Evaluation fields
    are used only here, never for scoring.
    """
    if depths is None:
        depths = w39.plane_depths(MIN_DEPTH, MAX_DEPTH, PLANE_COUNT)
    arms = ("base", "w38", "w41")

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

    def flips(sub, from_arm, to_arm):
        gained = [r for r in sub if not r[f"{from_arm}_correct"] and r[f"{to_arm}_correct"]]
        lost = [r for r in sub if r[f"{from_arm}_correct"] and not r[f"{to_arm}_correct"]]
        retained = [r for r in sub if r[f"{from_arm}_correct"] and r[f"{to_arm}_correct"]]
        both_wrong = [r for r in sub if not r[f"{from_arm}_correct"] and not r[f"{to_arm}_correct"]]
        return {"n": len(sub), "gained": len(gained), "lost": len(lost),
                "retained_correct": len(retained), "both_not_correct": len(both_wrong)}

    def agreement(sub, arm_a, arm_b):
        both_valid = [r for r in sub if r[f"{arm_a}_status"] == 2 and r[f"{arm_b}_status"] == 2]
        same = [r for r in both_valid if r[f"{arm_a}_plane"] == r[f"{arm_b}_plane"]]
        return {"both_valid": len(both_valid), "same_plane": len(same),
                "same_plane_rate": rate(len(same), len(both_valid))}

    def median_abs_err(sub, arm):
        vals = [abs(r[f"{arm}_depth"] - r["truth_z"]) for r in sub if r[f"{arm}_status"] == 2]
        return float(np.median(vals)) if vals else None

    denom_by_fixture = {f: sum(1 for r in straddle_mistakes if r["fixture"] == f) for f in fixtures}
    occ_denom_by_fixture = {f: sum(1 for r in occluded_mistakes if r["fixture"] == f)
                            for f in fixtures}
    pres41, pres38 = preserved("w41"), preserved("w38")
    err41, err38 = new_errors("w41"), new_errors("w38")
    inv41, inv38 = invented("w41"), invented("w38")

    warp_means = [float(r["warp_mean_at_winner"]) for r in recs
                  if r.get("w41_status") == 2 and r.get("warp_count_at_winner", 0) > 0]
    warp_maxes = [float(r["warp_max_at_winner"]) for r in recs
                  if r.get("w41_status") == 2 and r.get("warp_count_at_winner", 0) > 0]

    def pct(vals, q):
        return float(np.percentile(vals, q)) if vals else None

    gates = {
        "G1_pooled_straddle_mistakes": len(straddle_mistakes),
        "G1_per_fixture_straddle_mistakes": denom_by_fixture,
        "G1_pooled_controls": len(controls),
        "G1_occluded_pooled_straddle_mistakes": len(occluded_mistakes),
        "G1_occluded_per_fixture_straddle_mistakes": occ_denom_by_fixture,
        "G1_unoccluded_pooled_straddle_mistakes": len(unoccluded_mistakes),
        "G2_recovered_w41": recovered(straddle_mistakes, "w41"),
        "G2_recovery_rate_w41_pooled": rate(recovered(straddle_mistakes, "w41"),
                                            len(straddle_mistakes)),
        "G2_recovery_rate_w41_per_fixture": per_fixture_rate(straddle_mistakes, "w41"),
        "G2_recovered_w38_same_data": recovered(straddle_mistakes, "w38"),
        "G2_recovery_rate_w38_pooled": rate(recovered(straddle_mistakes, "w38"),
                                            len(straddle_mistakes)),
        "G2b_occluded_denominator": len(occluded_mistakes),
        "G2b_recovered_w41_occluded": recovered(occluded_mistakes, "w41"),
        "G2b_recovery_rate_w41_occluded_pooled": rate(recovered(occluded_mistakes, "w41"),
                                                      len(occluded_mistakes)),
        "G2b_recovery_rate_w41_occluded_per_fixture":
            per_fixture_rate(occluded_mistakes, "w41"),
        "G2b_recovery_rate_w38_occluded_pooled": rate(recovered(occluded_mistakes, "w38"),
                                                      len(occluded_mistakes)),
        "G2_unoccluded_recovery_w41": rate(recovered(unoccluded_mistakes, "w41"),
                                           len(unoccluded_mistakes)),
        "G2_unoccluded_recovery_w38": rate(recovered(unoccluded_mistakes, "w38"),
                                           len(unoccluded_mistakes)),
        "G5_w41_minus_w38_recovered": (recovered(straddle_mistakes, "w41")
                                       - recovered(straddle_mistakes, "w38")),
        "G3_preserved_w41": len(pres41),
        "G3_preservation_rate_w41": rate(len(pres41), len(controls)),
        "new_errors_controls_w41": len(err41),
        "G3_preservation_rate_w38_same_data": rate(len(pres38), len(controls)),
        "new_errors_controls_w38_same_data": len(err38),
        "G4_invented_negatives_w41": len(inv41),
        "negatives_w41_valid_absolute": len([r for r in negatives if r["w41_status"] == 2]),
        "G4_invented_negatives_w38_same_data": len(inv38),
        "negatives_w38_valid_absolute": len([r for r in negatives if r["w38_status"] == 2]),
        "negatives_base_valid_absolute": len([r for r in negatives if r["base_status"] == 2]),
        "negatives_n": len(negatives),
        "regressions": {
            "straddle_previously_correct_n": len(straddle_prev_correct),
            **{f"straddle_previously_correct_{arm}_retained": sum(
                1 for r in straddle_prev_correct if r[f"{arm}_correct"])
               for arm in ("w38", "w41")},
            **{f"straddle_previously_correct_{arm}_regressed": sum(
                1 for r in straddle_prev_correct if not r[f"{arm}_correct"])
               for arm in ("w38", "w41")},
            "controls_w41_plane_changed": len(controls) - len(pres41),
            "controls_w38_plane_changed": len(controls) - len(pres38),
        },
        "paired_flips": {
            "straddle_mistakes_w38_to_w41": flips(straddle_mistakes, "w38", "w41"),
            "straddle_prev_correct_w38_to_w41": flips(straddle_prev_correct, "w38", "w41"),
            "occluded_mistakes_w38_to_w41": flips(occluded_mistakes, "w38", "w41"),
            "unoccluded_mistakes_w38_to_w41": flips(unoccluded_mistakes, "w38", "w41"),
        },
        "agreement": {
            "pooled_base_w38": agreement(recs, "base", "w38"),
            "pooled_base_w41": agreement(recs, "base", "w41"),
            "pooled_w38_w41": agreement(recs, "w38", "w41"),
            "controls_base_w41": agreement(controls, "base", "w41"),
            "controls_w38_w41": agreement(controls, "w38", "w41"),
            "straddle_mistakes_w38_w41": agreement(straddle_mistakes, "w38", "w41"),
        },
        "warp_at_w41_winner": {
            "n_pixels": len(warp_means),
            "mean_displacement_px_median": pct(warp_means, 50),
            "mean_displacement_px_p90": pct(warp_means, 90),
            "mean_displacement_px_max": (max(warp_means) if warp_means else None),
            "max_displacement_px_median": pct(warp_maxes, 50),
            "max_displacement_px_p90": pct(warp_maxes, 90),
            "max_displacement_px_max": (max(warp_maxes) if warp_maxes else None),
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
    g2 = gates["G2_recovery_rate_w41_pooled"] is not None and \
        gates["G2_recovery_rate_w41_pooled"] > 0.50
    g2b = gates["G2b_recovery_rate_w41_occluded_pooled"] is not None and \
        gates["G2b_recovery_rate_w41_occluded_pooled"] > 0.40
    g3 = (gates["G3_preservation_rate_w41"] is not None and
          gates["G3_preservation_rate_w41"] >= 0.95 and len(err41) == 0)
    g4 = len(inv41) == 0
    g5 = gates["G5_w41_minus_w38_recovered"] > 0
    gates["pass"] = {"G0_parity_assumed_from_selftest": g0_ok, "G1_denominators": bool(g1),
                     "G2_recovery_majority_w41": bool(g2),
                     "G2b_occluded_recovery_w41": bool(g2b),
                     "G3_control_preservation_and_no_new_errors_w41": bool(g3),
                     "G4_no_invented_negatives_w41": bool(g4),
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
# Fixture rendering with orbit cameras (evaluation side only)
# ---------------------------------------------------------------------------

def render_fixture41(kind: str, seed: int):
    """Frozen W39 templates rendered from the frozen W41 orbit cameras.

    Ray dir_world = R^T (xn, yn, 1); intersection parameter s equals the
    camera-z depth because the camera-space ray has z component 1.
    """
    objects, meta = w39.build_objects(kind, seed)
    cams = orbit_cameras()
    cols, rows = np.meshgrid(np.arange(IMAGE_W), np.arange(IMAGE_H))
    xn = (cols - CX) / FX
    yn = (rows - CY) / FY
    dirs_cam = np.stack([xn, yn, np.ones_like(xn)], axis=-1)
    views = []
    for view_idx, cam in enumerate(cams):
        origin = cam["centre"]
        dirs = dirs_cam @ cam["rotation"]  # rows are R^T * dir_cam
        best_s = np.full((IMAGE_H, IMAGE_W), np.inf)
        best_obj = np.full((IMAGE_H, IMAGE_W), -1, dtype=int)
        best_colour = np.zeros((IMAGE_H, IMAGE_W, 3))
        for obj in objects:
            s, valid = w39._intersect(obj, tuple(float(v) for v in origin), dirs)
            px = origin[0] + s * dirs[:, :, 0]
            py = origin[1] + s * dirs[:, :, 1]
            pz = origin[2] + s * dirs[:, :, 2]
            with np.errstate(invalid="ignore"):
                colour = w39._object_colour(obj, px, py, pz)
            upd = valid & (s < best_s)
            best_s = np.where(upd, s, best_s)
            best_obj = np.where(upd, obj["id"], best_obj)
            best_colour = np.where(upd[:, :, None], colour, best_colour)
        rng = np.random.default_rng(seed * 1000 + view_idx)
        noise = rng.normal(0.0, NOISE_SIGMA, size=best_colour.shape)
        if meta["flat_id"] is not None:
            noise = np.where((best_obj == meta["flat_id"])[:, :, None], 0.0, noise)
        noisy = best_colour + noise
        image = np.clip(noisy, 0.0, 1.0)
        image = np.where(best_obj[:, :, None] >= 0, image, 0.0)
        truth_z = np.where(best_obj >= 0, best_s, np.nan)
        views.append({"image": image.astype(np.float32), "truth_z": truth_z,
                      "object_id": best_obj,
                      "points": np.stack([origin[0] + best_s * dirs[:, :, 0],
                                          origin[1] + best_s * dirs[:, :, 1],
                                          origin[2] + best_s * dirs[:, :, 2]], axis=-1),
                      "cam": cam})
    return {"kind": kind, "seed": seed, "objects": [
        {k: (list(v) if isinstance(v, tuple) else (v.tolist() if isinstance(v, np.ndarray) else v))
         for k, v in obj.items()} for obj in objects],
        "meta": meta, "views": views, "cams": cams}


def classify_strata41(fixture):
    """W39 strata with general-projection occlusion flags (eval side)."""
    ref = fixture["views"][0]
    tz = ref["truth_z"]
    obj = ref["object_id"]
    meta = fixture["meta"]
    prange, finite = w39.patch_range_and_finite(tz)
    edge = np.zeros_like(obj, dtype=bool)
    diff_h = np.abs(tz[:, 1:] - tz[:, :-1]) > 0.08
    xor_h = np.isfinite(tz[:, 1:]) != np.isfinite(tz[:, :-1])
    edge[:, 1:] |= diff_h | xor_h
    edge[:, :-1] |= diff_h | xor_h
    diff_v = np.abs(tz[1:, :] - tz[:-1, :]) > 0.08
    xor_v = np.isfinite(tz[1:, :]) != np.isfinite(tz[:-1, :])
    edge[1:, :] |= diff_v | xor_v
    edge[:-1, :] |= diff_v | xor_v
    edge_near4 = w39.dilate_chebyshev(edge, 4)
    has = np.isfinite(tz)
    interior = finite == 25

    checker_near = np.zeros_like(has)
    if meta["checker_id"] is not None:
        px = ref["points"][:, :, 0]
        py = ref["points"][:, :, 1]
        x0, _x1, y0, _y1 = meta["checker_bounds"]
        sq = meta["checker_square"]
        pitch = np.where(has, tz / FX, np.inf)
        with np.errstate(invalid="ignore"):
            frac_x = ((px - x0) / sq) % 1.0
            frac_y = ((py - y0) / sq) % 1.0
        dist_px = np.minimum(np.minimum(frac_x, 1 - frac_x) * sq,
                             np.minimum(frac_y, 1 - frac_y) * sq) / pitch
        checker_near = (obj == meta["checker_id"]) & (dist_px < 2.0)

    occ_count = np.zeros_like(obj, dtype=int)
    points = ref["points"]
    for src_idx in (1, 2):
        u, v, z_src = project_world(points, fixture["cams"][src_idx])
        iu = np.round(np.nan_to_num(u, nan=-9999.0)).astype(int)
        iv = np.round(np.nan_to_num(v, nan=-9999.0)).astype(int)
        in_bounds = has & (iu >= 0) & (iu < IMAGE_W) & (iv >= 0) & (iv < IMAGE_H) & (z_src > 0)
        sampled = np.full_like(tz, np.nan)
        sampled[in_bounds] = fixture["views"][src_idx]["truth_z"][iv[in_bounds], iu[in_bounds]]
        occluded = in_bounds & np.isfinite(sampled) & (sampled < z_src - 0.06)
        occ_count += occluded.astype(int)

    stratum = np.full(obj.shape, "none", dtype=object)

    def assign(mask, name):
        stratum[mask] = name

    planar_mask = interior & (prange <= 0.03) & ~edge_near4 & np.isin(obj, meta["planar_ids"])
    slanted_mask = interior & (prange <= 0.05) & ~edge_near4 & np.isin(obj, meta["slanted_ids"])
    sphere_mask = (interior & (prange <= 0.08) & ~edge_near4 &
                   np.isin(obj, meta["sphere_inrange_ids"]))
    texture_mask = ((obj == meta["checker_id"]) & interior & (prange <= 0.03) &
                    ~edge_near4 & checker_near)
    straddle_in = (has & (tz >= MIN_DEPTH) & (tz <= MAX_DEPTH) &
                   ((finite < 25) | (prange > 0.10)))
    straddle_out = (has & ((tz < MIN_DEPTH) | (tz > MAX_DEPTH)) &
                    ((finite < 25) | (prange > 0.10)))
    flat_mask = (obj == meta["flat_id"]) & interior & (prange <= 0.03) & ~edge_near4
    no_truth_mask = ~has
    for mask, name in ((planar_mask, "planar_control"), (slanted_mask, "slanted_control"),
                       (sphere_mask, "sphere_interior_control"),
                       (texture_mask, "texture_edge_control"),
                       (straddle_in, "straddle_in_range"),
                       (straddle_out, "straddle_out_of_range"),
                       (flat_mask, "flat_negative"), (no_truth_mask, "no_truth_negative")):
        assign(mask, name)
    return {"stratum": stratum, "patch_range": prange, "patch_finite": finite,
            "occluded_in_sources": occ_count, "edge_near4": edge_near4}


# ---------------------------------------------------------------------------
# Probe binary IO (W41P/W41O)
# ---------------------------------------------------------------------------

def write_probe_input(path: Path, fixture, selected):
    cams = fixture["cams"]
    blob = bytearray()
    blob += b"W41P"
    blob += struct.pack("<I", 1)
    blob += struct.pack("<I", len(cams))
    for idx, cam in enumerate(cams):
        image = fixture["views"][idx]["image"]
        blob += struct.pack("<QIII", idx + 1, IMAGE_W, IMAGE_H, 0)
        blob += struct.pack("<9d", FX, FY, CX, CY, 0, 0, 0, 0, 0)
        blob += struct.pack("<9d", *[float(v) for v in cam["rotation"].ravel()])
        blob += struct.pack("<3d", *[float(v) for v in cam["translation"]])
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
    """Return (records, header) for a W41O file (three arms per pixel)."""
    data = path.read_bytes()
    r = w39.Reader(data)
    if r.text(4) != b"W41O":
        raise RuntimeError("bad probe output magic")
    if r.take("<I") != 1:
        raise RuntimeError("bad probe output version")
    n = r.take("<I")
    header = {
        "warp_count": r.take("<Q"),
        "warp_bins": [r.take("<Q") for _ in range(7)],
        "warp_failures": r.take("<Q"),
        "warp_sum_abs": r.take("<d"),
        "warp_sum_sq": r.take("<d"),
        "warp_max_disp": r.take("<d"),
        "base_seconds": r.take("<d"),
        "w38_seconds": r.take("<d"),
        "w41_seconds": r.take("<d"),
    }
    out = []
    for _ in range(n):
        _view, col, row = r.take("<QII")
        arms = {arm: _take_winner(r) for arm in ("base", "w38", "w41")}
        patch_mean, patch_var = r.take("<dd")
        comp_size = r.take("<I")
        used_fallback = r.take("<B")
        comp_var = r.take("<d")
        warp_count_at, warp_mean_at, warp_max_at = r.take("<Qdd")
        rec = {"row": row, "col": col,
               "patch_mean": patch_mean, "patch_variance": patch_var,
               "component_size": comp_size, "used_fallback": bool(used_fallback),
               "component_variance": comp_var,
               "warp_count_at_winner": warp_count_at,
               "warp_mean_at_winner": warp_mean_at,
               "warp_max_at_winner": warp_max_at}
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


def bin_edges_json():
    """Histogram edges for strict JSON (open upper edge as null)."""
    return [e if math.isfinite(e) else None for e in WARP_BIN_EDGES]


def warp_header_summary(header):
    count = header["warp_count"]
    rms = math.sqrt(header["warp_sum_sq"] / count) if count else None
    mean = header["warp_sum_abs"] / count if count else None
    return {
        "warp_count": count,
        "warp_failures": header["warp_failures"],
        "warp_bins_px": header["warp_bins"],
        "warp_bin_edges_px": bin_edges_json(),
        "warp_mean_disp_px": mean,
        "warp_rms_disp_px": rms,
        "warp_max_disp_px": header["warp_max_disp"],
        "base_seconds": header["base_seconds"],
        "w38_seconds": header["w38_seconds"],
        "w41_seconds": header["w41_seconds"],
    }


# ---------------------------------------------------------------------------
# Driver stages
# ---------------------------------------------------------------------------

def run_fixture(kind, seed, label, evidence: Path, probe_exe: Path):
    started = time.monotonic()
    fixture = render_fixture41(kind, seed)
    for view_index in sorted(PHOTO_TRANSFORMS):
        fixture["views"][view_index]["image"] = w40.apply_source_photometric(
            fixture["views"][view_index]["image"], view_index)
    render_s = time.monotonic() - started
    classify = classify_strata41(fixture)
    selected, pool_counts = w39.select_pixels(fixture, classify)
    subdir = evidence / f"{kind}-{label}"
    subdir.mkdir(parents=True, exist_ok=True)
    input_path = subdir / "probe_input.bin"
    output_path = subdir / "probe_output.bin"
    write_probe_input(input_path, fixture, selected)
    t0 = time.monotonic()
    proc = subprocess.run([str(probe_exe), "--trace", str(input_path), str(output_path)],
                          capture_output=True, text=True, timeout=300)
    trace_s = time.monotonic() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"probe failed for {kind}-{label}: {proc.stdout} {proc.stderr}")
    probe_records, probe_header = parse_probe_output(output_path)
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
            "warp_count_at_winner": pr["warp_count_at_winner"],
            "warp_mean_at_winner": pr["warp_mean_at_winner"],
            "warp_max_at_winner": pr["warp_max_at_winner"],
        }
        for arm in ("base", "w38", "w41"):
            merged[f"{arm}_status"] = pr[f"{arm}_status"]
            merged[f"{arm}_plane"] = pr[f"{arm}_plane"]
            merged[f"{arm}_depth"] = pr[f"{arm}_depth"]
            merged[f"{arm}_cost"] = pr[f"{arm}_cost"] if pr[f"{arm}_status"] == 2 else None
            merged[f"{arm}_support"] = pr[f"{arm}_support"]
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
        "probe_header": warp_header_summary(probe_header),
        "probe_stdout": proc.stdout.strip(),
        "orbit_poses_deg": [list(p) for p in ORBIT_POSES],
        "camera_centres": [[float(v) for v in c["centre"]] for c in fixture["cams"]],
    }
    write_json(subdir / "selected_pixels.json",
               {"kind": kind, "seed": seed, "pools": pool_counts, "pixels": records})
    merged = dict(summary)
    merged["records"] = records
    return merged


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["dev-check", "evaluate"])
    parser.add_argument("--evidence", type=Path, default=EVIDENCE_DEFAULT)
    parser.add_argument("--probe", type=Path,
                        default=EVIDENCE_DEFAULT / "w41_probe.exe")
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
    gates = compute_gates41(all_records)
    # Pooled warp header + per-arm scorer seconds (probe counters only).
    pooled_header = {
        "warp_count": sum(r["probe_header"]["warp_count"] for r in results),
        "warp_failures": sum(r["probe_header"]["warp_failures"] for r in results),
        "warp_bins_px": [sum(r["probe_header"]["warp_bins_px"][i] for r in results)
                          for i in range(7)],
        "warp_bin_edges_px": bin_edges_json(),
        "base_seconds": sum(r["probe_header"]["base_seconds"] for r in results),
        "w38_seconds": sum(r["probe_header"]["w38_seconds"] for r in results),
        "w41_seconds": sum(r["probe_header"]["w41_seconds"] for r in results),
    }
    total_warp = pooled_header["warp_count"]
    pooled_header["warp_mean_disp_px"] = (
        sum(r["probe_header"]["warp_mean_disp_px"] * r["probe_header"]["warp_count"]
            for r in results) / total_warp) if total_warp else None
    pooled_header["warp_rms_disp_px"] = math.sqrt(
        sum(r["probe_header"]["warp_rms_disp_px"] ** 2 * r["probe_header"]["warp_count"]
            for r in results) / total_warp) if total_warp else None
    pooled_header["warp_max_disp_px"] = max(
        (r["probe_header"]["warp_max_disp_px"] for r in results), default=None)
    gates["gates"]["warp_header_pooled"] = pooled_header
    gates["gates"]["warp_header_per_fixture"] = {
        f"{res['kind']}-{label}": res["probe_header"] for res in results}
    driver_summary = {
        "mode": args.mode,
        "label": label,
        "seeds": seeds,
        "settings": {"tau_step_rgb": TAU_STEP_RGB,
                     "min_component_samples": MIN_COMPONENT_SAMPLES,
                     "min_component_variance": MIN_COMPONENT_VARIANCE,
                     "patch_radius": PATCH_RADIUS, "plane_count": PLANE_COUNT,
                     "min_depth": MIN_DEPTH, "max_depth": MAX_DEPTH,
                     "min_support": MIN_SUPPORT, "flat_epsilon": FLAT_EPS,
                     "orbit_target": list(ORBIT_TARGET),
                     "orbit_distance": ORBIT_DISTANCE,
                     "orbit_poses_deg": [list(p) for p in ORBIT_POSES],
                     "photo_transforms_source_views": PHOTO_TRANSFORMS},
        "fixtures": [{k: v for k, v in res.items() if k != "records"} for res in results],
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
