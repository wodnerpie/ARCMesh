#!/usr/bin/env python3
"""W39 evaluation-only source-side occlusion rejection diagnostic.

Three arms on identical selected pixels, all scored inside
tools/w39_source_occlusion_probe.cpp:
  base  actual native arcmesh::scoreDepthHypothesis;
  w38   frozen W38 masked ZNCC (centre-connected RGB support, centre-
        anchored v2; fallback to full patch if <5 samples or luminance
        variance <1e-4);
  w39   the same W38 masked scorer plus per-sample source-side
        rejection: a component sample is dropped for a source iff an
        RGB-derived source depth, estimated by the actual native sweep
        at that required rounded source pixel (cached on demand, other
        views as native sources), is known and closer than the
        hypothesis source-z by the production 2% margin. Unknown
        estimates keep the sample; a source votes only with >=5 kept
        samples of kept-reference variance >=1e-4.
Method/gates/seeds are frozen in D:/ARCMesh/W39-source-occlusion-20261212/
PREREGISTRATION.json before any eval-seed scoring. This driver generates
fresh synthetic fixtures (evaluation arrays used only for generation/
evaluation, never written to the probe input), selects pixels by
evaluation-side strata, runs the probe once per fixture, and computes
the preregistered gates including the occluded-in-source subset.

Modes:
  dev-check   DEV seeds only (3901/3902): fixture adequacy + report.
  evaluate    FRESH eval seeds only (39101/39201): preregistered gates.
No production code is modified and no W19-W38/real inputs are used.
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

# Frozen constants (must match PREREGISTRATION.json; asserted by tests).
TAU_STEP_RGB = 0.30
MIN_COMPONENT_SAMPLES = 5
MIN_COMPONENT_VARIANCE = 1e-4
OCCLUSION_MARGIN = 0.02  # production SweepOptions margin (sweep.h/W38 probe)
MIN_KEPT_SAMPLES = 5
MIN_KEPT_REF_VARIANCE = 1e-4
PATCH_RADIUS = 2
PLANE_COUNT = 48
MIN_DEPTH = 1.55
MAX_DEPTH = 2.90
MIN_SUPPORT = 1
FLAT_EPS = 1e-8
IMAGE_W = 256
IMAGE_H = 192
FX = 210.0
FY = 210.0
CX = 127.5
CY = 95.5
CAMERA_CENTRES = [(0.0, 0.0, 0.0), (0.38, 0.04, -0.02), (-0.34, -0.05, 0.03)]
NOISE_SIGMA = 0.008
EVIDENCE_DEFAULT = Path("D:/ARCMesh/W39-source-occlusion-20261212")
# Occluded-subset denominator adequacy (pooled / per fixture), preregistered.
MIN_OCCLUDED_MISTAKES_POOLED = 40
MIN_OCCLUDED_MISTAKES_PER_FIXTURE = 15

STRATA_CAPS = {
    "straddle_in_range": 240,
    "straddle_out_of_range": 90,
    "planar_control": 130,
    "slanted_control": 90,
    "texture_edge_control": 90,
    "sphere_interior_control": 90,
    "flat_negative": 45,
    "no_truth_negative": 45,
}
CONTROL_STRATA = ("planar_control", "slanted_control", "texture_edge_control",
                  "sphere_interior_control")

DEV_SEEDS = {"analytic": 3901, "realistic": 3902}
EVAL_SEEDS = {"analytic": 39101, "realistic": 39201}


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
# Pure helpers (covered by tests/tools/test_w38_boundary_sweep_probe.py)
# ---------------------------------------------------------------------------

def plane_depths(min_depth: float, max_depth: float, plane_count: int) -> list[float]:
    """Same inverse-depth plane table as arcmesh::sweepPlanes."""
    rho_min = 1.0 / max_depth
    rho_max = 1.0 / min_depth
    depths = []
    for k in range(plane_count):
        fraction = k / (plane_count - 1)
        rho = rho_max - (rho_max - rho_min) * fraction
        depths.append(1.0 / rho)
    return depths


def nearest_plane_index(depths, z: float) -> int:
    return min(range(len(depths)), key=lambda i: (abs(depths[i] - z), i))


def local_plane_step(depths, idx: int) -> float:
    gaps = []
    if idx > 0:
        gaps.append(depths[idx] - depths[idx - 1])
    if idx < len(depths) - 1:
        gaps.append(depths[idx + 1] - depths[idx])
    return max(gaps) if gaps else 0.0


def systematic_sample(sorted_items, cap: int):
    n = len(sorted_items)
    if n <= cap:
        return list(sorted_items)
    return [sorted_items[(i * n) // cap] for i in range(cap)]


def compute_gates(records, depths=None):
    """Preregistered three-arm gates from merged per-pixel records (pure).

    Each record needs: fixture, stratum, truth_z (float|None),
    occluded_in_sources, and per arm (base/w38/w39) status/plane/depth/
    support, plus component_size, used_fallback and w39 vote counters.
    Status 2 = winner (native convention). Evaluation-side fields
    (truth, occlusion flag) are used only here, never for scoring.
    """
    if depths is None:
        depths = plane_depths(MIN_DEPTH, MAX_DEPTH, PLANE_COUNT)
    arms = ("base", "w38", "w39")

    def enrich(rec):
        out = dict(rec)
        tz = rec.get("truth_z")
        out["has_truth"] = tz is not None and math.isfinite(tz)
        if out["has_truth"]:
            idx = nearest_plane_index(depths, tz)
            step = local_plane_step(depths, idx)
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

    def recovered_arm(sub, arm):
        return [r for r in sub if r[f"{arm}_correct"]]

    def preserved_arm(arm):
        return [r for r in controls
                if r[f"{arm}_status"] == 2 and r[f"{arm}_plane"] == r["base_plane"]]

    def new_errors_arm(arm):
        return [r for r in controls if not r[f"{arm}_acc"]]

    def invented_arm(arm):
        # Only NEW inventions (arm valid where baseline was invalid) count
        # toward G4 (W38 AMENDMENT-v2); absolute/inherited reported too.
        return [r for r in negatives if r[f"{arm}_status"] == 2 and r["base_status"] != 2]

    denom_by_fixture = {f: sum(1 for r in straddle_mistakes if r["fixture"] == f) for f in fixtures}
    occ_denom_by_fixture = {f: sum(1 for r in occluded_mistakes if r["fixture"] == f)
                            for f in fixtures}
    out_range = [r for r in recs if r["stratum"] == "straddle_out_of_range" and r["has_truth"]]
    straddle_prev_correct = [r for r in recs
                             if r["stratum"] == "straddle_in_range" and r["base_correct"]]

    def rate(num, den):
        return (num / den) if den else None

    def per_fixture_rate(sub, arm):
        return {f: rate(len([r for r in sub if r["fixture"] == f and r[f"{arm}_correct"]]),
                        sum(1 for r in sub if r["fixture"] == f)) for f in fixtures}

    def vote_block(sub):
        examined = sum(int(r.get("w39_samples_examined", 0)) for r in sub)
        dropped = sum(int(r.get("w39_samples_dropped", 0)) for r in sub)
        lookups = sum(int(r.get("w39_lookups", 0)) for r in sub)
        known = sum(int(r.get("w39_known", 0)) for r in sub)
        return {
            "n_pixels": len(sub),
            "examined": examined,
            "dropped": dropped,
            "dropped_fraction_of_examined": rate(dropped, examined),
            "lookups_inbounds": lookups,
            "known_lookups": known,
            "known_rate_of_inbounds_lookups": rate(known, lookups),
            "oob_lookups": sum(int(r.get("w39_oob_lookups", 0)) for r in sub),
            "sources_lost_below_min_kept": sum(int(r.get("w39_sources_lost", 0)) for r in sub),
            "pixels_with_any_drop": sum(1 for r in sub if r.get("w39_samples_dropped", 0)),
            "drops_at_w39_winner_total": sum(int(r.get("w39_drops_at_winner", 0)) for r in sub),
            "examined_at_w39_winner_total": sum(int(r.get("w39_examined_at_winner", 0))
                                                for r in sub),
        }

    def median_abs_err(sub, arm):
        vals = [abs(r[f"{arm}_depth"] - r["truth_z"]) for r in sub if r[f"{arm}_status"] == 2]
        return float(np.median(vals)) if vals else None

    rec39 = recovered_arm(straddle_mistakes, "w39")
    rec38 = recovered_arm(straddle_mistakes, "w38")
    rec39_occ = recovered_arm(occluded_mistakes, "w39")
    rec38_occ = recovered_arm(occluded_mistakes, "w38")
    pres39 = preserved_arm("w39")
    pres38 = preserved_arm("w38")
    err39 = new_errors_arm("w39")
    err38 = new_errors_arm("w38")
    inv39 = invented_arm("w39")
    inv38 = invented_arm("w38")
    abs39 = [r for r in negatives if r["w39_status"] == 2]
    abs38 = [r for r in negatives if r["w38_status"] == 2]

    gates = {
        "G1_pooled_straddle_mistakes": len(straddle_mistakes),
        "G1_per_fixture_straddle_mistakes": denom_by_fixture,
        "G1_pooled_controls": len(controls),
        "G1_occluded_pooled_straddle_mistakes": len(occluded_mistakes),
        "G1_occluded_per_fixture_straddle_mistakes": occ_denom_by_fixture,
        "G1_unoccluded_pooled_straddle_mistakes": len(unoccluded_mistakes),
        "G2_recovered_w39": len(rec39),
        "G2_recovery_rate_w39_pooled": rate(len(rec39), len(straddle_mistakes)),
        "G2_recovery_rate_w39_per_fixture": per_fixture_rate(straddle_mistakes, "w39"),
        "G2_recovered_w38_same_data": len(rec38),
        "G2_recovery_rate_w38_pooled": rate(len(rec38), len(straddle_mistakes)),
        "G2_recovery_rate_w38_per_fixture": per_fixture_rate(straddle_mistakes, "w38"),
        "G2b_occluded_denominator": len(occluded_mistakes),
        "G2b_recovered_w39_occluded": len(rec39_occ),
        "G2b_recovery_rate_w39_occluded_pooled": rate(len(rec39_occ), len(occluded_mistakes)),
        "G2b_recovery_rate_w39_occluded_per_fixture":
            per_fixture_rate(occluded_mistakes, "w39"),
        "G2b_recovery_rate_w38_occluded_pooled": rate(len(rec38_occ), len(occluded_mistakes)),
        "G2_unoccluded_recovery_w39": rate(len(recovered_arm(unoccluded_mistakes, "w39")),
                                           len(unoccluded_mistakes)),
        "G5_w39_minus_w38_recovered": len(rec39) - len(rec38),
        "G3_preserved_w39": len(pres39),
        "G3_preservation_rate_w39": rate(len(pres39), len(controls)),
        "new_errors_controls_w39": len(err39),
        "G3_preservation_rate_w38_same_data": rate(len(pres38), len(controls)),
        "new_errors_controls_w38_same_data": len(err38),
        "G4_invented_negatives_w39": len(inv39),
        "negatives_w39_valid_absolute": len(abs39),
        "G4_invented_negatives_w38_same_data": len(inv38),
        "negatives_w38_valid_absolute": len(abs38),
        "negatives_n": len(negatives),
        "regressions": {
            "straddle_previously_correct_n": len(straddle_prev_correct),
            "straddle_previously_correct_w39_retained": sum(
                1 for r in straddle_prev_correct if r["w39_correct"]),
            "straddle_previously_correct_w39_regressed": sum(
                1 for r in straddle_prev_correct if not r["w39_correct"]),
            "straddle_previously_correct_w38_retained": sum(
                1 for r in straddle_prev_correct if r["w38_correct"]),
            "straddle_previously_correct_w38_regressed": sum(
                1 for r in straddle_prev_correct if not r["w38_correct"]),
            "controls_w39_plane_changed": len(controls) - len(pres39),
            "controls_w38_plane_changed": len(controls) - len(pres38),
        },
        "votes_removed": {
            "pooled": vote_block(recs),
            "straddle_mistakes": vote_block(straddle_mistakes),
            "occluded_mistakes": vote_block(occluded_mistakes),
            "controls": vote_block(controls),
        },
        "out_of_range": {
            "n": len(out_range),
            **{f"{arm}_nearest_rate": rate(
                   sum(1 for r in out_range if r[f"{arm}_correct"]), len(out_range))
               for arm in arms},
            **{f"{arm}_median_abs_depth_error": median_abs_err(out_range, arm)
               for arm in arms},
        },
    }
    g0_ok = True  # filled by caller from the C++ selftest; gates assume parity output
    g1 = (len(straddle_mistakes) >= 60 and len(controls) >= 200 and len(fixtures) >= 1 and
          all(v >= 25 for v in denom_by_fixture.values()) and
          len(occluded_mistakes) >= MIN_OCCLUDED_MISTAKES_POOLED and
          all(v >= MIN_OCCLUDED_MISTAKES_PER_FIXTURE
              for v in occ_denom_by_fixture.values()))
    g2 = gates["G2_recovery_rate_w39_pooled"] is not None and \
        gates["G2_recovery_rate_w39_pooled"] > 0.50
    g2b = gates["G2b_recovery_rate_w39_occluded_pooled"] is not None and \
        gates["G2b_recovery_rate_w39_occluded_pooled"] > 0.40
    g3 = (gates["G3_preservation_rate_w39"] is not None and
          gates["G3_preservation_rate_w39"] >= 0.95 and len(err39) == 0)
    g4 = len(inv39) == 0
    g5 = len(rec39) > len(rec38)
    gates["pass"] = {"G0_parity_assumed_from_selftest": g0_ok, "G1_denominators": bool(g1),
                     "G2_recovery_majority_w39": bool(g2),
                     "G2b_occluded_recovery_w39": bool(g2b),
                     "G3_control_preservation_and_no_new_errors_w39": bool(g3),
                     "G4_no_invented_negatives_w39": bool(g4),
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
# Synthetic scene generation (truth side only)
# ---------------------------------------------------------------------------

def _wallpaper(px, py, pz, phases):
    p = phases
    with np.errstate(invalid="ignore", over="ignore"):
        c0 = 0.5 + 0.5 * np.sin(63.0 * px + 11.0 * pz + p[0]) * np.sin(49.8 * py + p[1])
        c1 = 0.5 + 0.5 * np.sin(56.0 * px + 7.0 * pz + p[2]) * np.cos(46.0 * py + p[3])
        c2 = 0.5 + 0.5 * np.cos(53.0 * px + 13.0 * pz + p[4]) * np.sin(60.0 * py + p[5])
    return np.stack([c0, c1, c2], axis=-1)


def _object_colour(obj, px, py, pz):
    kind = obj["kind"]
    if kind == "flat":
        return np.broadcast_to(np.asarray(obj["tint"], dtype=float), px.shape + (3,)).copy()
    if kind == "checker":
        wall = _wallpaper(px, py, pz, obj["phases"])
        lum = 0.80 + 0.30 * wall[:, :, 0]
        sq = obj["square"]
        parity = (np.floor((px - obj["bounds"][0]) / sq) +
                  np.floor((py - obj["bounds"][2]) / sq)).astype(int) % 2
        col_a = np.asarray([0.85, 0.25, 0.20])
        col_b = np.asarray([0.20, 0.35, 0.90])
        colour = np.where(parity[:, :, None] == 0, col_a, col_b) * lum[:, :, None]
        return np.clip(colour, 0.02, 0.98)
    wall = _wallpaper(px, py, pz, obj["phases"])
    tint = np.asarray(obj["tint"], dtype=float)
    # Coherent albedo (AMENDMENT-v2): object tint times a shared
    # luminance texture factor, as for painted/textured physical objects.
    lum = 0.62 + 0.38 * np.mean(wall, axis=-1)
    return np.clip(tint * lum[:, :, None], 0.02, 0.98)


def _intersect(obj, origin, dirs):
    """Return (s, valid) with point = origin + s*dir, dir=(xn,yn,1)."""
    ox, oy, oz = origin
    dx, dy, dz = dirs[:, :, 0], dirs[:, :, 1], dirs[:, :, 2]
    if obj["kind"] == "sphere":
        cx, cy, cz = obj["centre"]
        r = obj["radius"]
        ocx, ocy, ocz = ox - cx, oy - cy, oz - cz
        a = dx * dx + dy * dy + dz * dz
        b = 2.0 * (dx * ocx + dy * ocy + dz * ocz)
        c = ocx * ocx + ocy * ocy + ocz * ocz - r * r
        with np.errstate(invalid="ignore"):
            disc = b * b - 4.0 * a * c
            root = np.sqrt(np.where(disc >= 0, disc, np.nan))
            s1 = (-b - root) / (2.0 * a)
            s2 = (-b + root) / (2.0 * a)
            s = np.where(s1 > 1e-9, s1, np.where(s2 > 1e-9, s2, np.inf))
        return s, np.isfinite(s)
    n = np.asarray(obj["normal"], dtype=float)
    d = obj["d"]
    denom = n[0] * dx + n[1] * dy + n[2] * dz
    with np.errstate(invalid="ignore", divide="ignore"):
        s = (d - (n[0] * ox + n[1] * oy + n[2] * oz)) / denom
    px = ox + s * dx
    py = oy + s * dy
    x0, x1, y0, y1 = obj["bounds"]
    valid = np.isfinite(s) & (s > 1e-9) & (px >= x0) & (px <= x1) & (py >= y0) & (py <= y1)
    return np.where(valid, s, np.inf), valid


def build_objects(kind: str, seed: int):
    rng = np.random.default_rng(seed)

    def phases():
        return rng.uniform(0.0, 2.0 * math.pi, size=6)

    def jit(lo, hi):
        return float(rng.uniform(lo, hi))

    objects = []
    meta = {"planar_ids": [], "slanted_ids": [], "sphere_inrange_ids": [],
            "checker_id": None, "flat_id": None, "checker_bounds": None, "checker_square": 0.15}
    if kind == "analytic":
        objects.append({"id": 0, "kind": "plane", "normal": (0, 0, 1), "d": 2.45,
                        "bounds": (-1.9, 1.9, -1.6, 1.6), "tint": (0.82, 0.82, 0.80),
                        "phases": phases()})
        meta["planar_ids"].append(0)
        z_fg = 1.95 + jit(-0.05, 0.05)
        objects.append({"id": 1, "kind": "plane", "normal": (0, 0, 1), "d": z_fg,
                        "bounds": (-0.62 + jit(-0.03, 0.03), -0.02 + jit(-0.03, 0.03),
                                   -0.48, 0.42), "tint": (0.72, 0.32, 0.88), "phases": phases()})
        meta["planar_ids"].append(1)
        bar_w = jit(0.025, 0.045)
        bar_x = 0.30 + jit(-0.02, 0.02)
        objects.append({"id": 2, "kind": "plane", "normal": (0, 0, 1), "d": z_fg - 0.03,
                        "bounds": (bar_x, bar_x + bar_w, -0.55, 0.55),
                        "tint": (1.0, 0.62, 0.18), "phases": phases()})
        meta["planar_ids"].append(2)
        objects.append({"id": 3, "kind": "plane", "normal": (0, 0, 1), "d": z_fg + jit(0.05, 0.15),
                        "bounds": (bar_x + bar_w + jit(0.04, 0.07), 0.95, -0.45, 0.40),
                        "tint": (0.25, 0.80, 0.75), "phases": phases()})
        meta["planar_ids"].append(3)
        n = np.array([-0.30, 0.10, 1.0])
        n = n / np.linalg.norm(n)
        # Through a point in front of the backdrop (v1 bug: whole panel
        # lay behind the backdrop and never rendered; AMENDMENT-v2).
        d_slant = float(np.dot(n, np.array([0.9, 0.75, 2.05])))
        objects.append({"id": 4, "kind": "plane", "normal": tuple(float(v) for v in n),
                        "d": d_slant,
                        "bounds": (0.50, 1.35, 0.45, 1.05), "tint": (0.30, 0.85, 0.55),
                        "phases": phases()})
        meta["slanted_ids"].append(4)
        chk_bounds = (-1.30, -0.60, 0.55, 1.05)
        objects.append({"id": 5, "kind": "checker", "normal": (0, 0, 1), "d": 2.20,
                        "bounds": chk_bounds, "square": 0.15, "phases": phases()})
        meta["checker_id"] = 5
        meta["checker_bounds"] = chk_bounds
        objects.append({"id": 6, "kind": "flat", "normal": (0, 0, 1), "d": 2.20,
                        "bounds": (-1.35, -0.95, -1.00, -0.65), "tint": (0.62, 0.30, 0.62),
                        "phases": phases()})
        meta["flat_id"] = 6
    elif kind == "realistic":
        objects.append({"id": 0, "kind": "plane", "normal": (0, 0, 1), "d": 2.65,
                        "bounds": (-1.25, 1.25, -1.20, 1.20), "tint": (0.82, 0.82, 0.80),
                        "phases": phases()})
        meta["planar_ids"].append(0)
        objects.append({"id": 1, "kind": "plane", "normal": (0, 0, 1), "d": 2.32,
                        "bounds": (-1.30, -0.58, -0.85, 0.55), "tint": (1.0, 0.72, 0.35),
                        "phases": phases()})
        meta["planar_ids"].append(1)
        n = np.array([-0.35, 0.10, 1.0])
        n = n / np.linalg.norm(n)
        d_slant = float(np.dot(n, np.array([0.95, -0.40, 2.15])))
        objects.append({"id": 2, "kind": "plane", "normal": tuple(float(v) for v in n),
                        "d": d_slant,
                        "bounds": (0.58, 1.32, -0.80, 0.02), "tint": (0.30, 0.85, 0.80),
                        "phases": phases()})
        meta["slanted_ids"].append(2)
        chk_bounds = (0.58, 1.32, 0.38, 1.02)
        objects.append({"id": 3, "kind": "checker", "normal": (0, 0, 1), "d": 2.28,
                        "bounds": chk_bounds, "square": 0.15, "phases": phases()})
        meta["checker_id"] = 3
        meta["checker_bounds"] = chk_bounds
        objects.append({"id": 4, "kind": "flat", "normal": (0, 0, 1), "d": 2.28,
                        "bounds": (-1.32, -0.92, 0.68, 1.08), "tint": (0.62, 0.30, 0.62),
                        "phases": phases()})
        meta["flat_id"] = 4
        objects.append({"id": 5, "kind": "sphere",
                        "centre": (-0.28 + jit(-0.03, 0.03), -0.12 + jit(-0.03, 0.03),
                                   2.02 + jit(-0.05, 0.05)),
                        "radius": 0.34 + jit(-0.02, 0.02), "tint": (0.92, 0.36, 0.28),
                        "phases": phases()})
        meta["sphere_inrange_ids"].append(5)
        objects.append({"id": 6, "kind": "sphere",
                        "centre": (0.42 + jit(-0.03, 0.03), 0.22 + jit(-0.03, 0.03),
                                   2.32 + jit(-0.05, 0.05)),
                        "radius": 0.29 + jit(-0.02, 0.02), "tint": (0.30, 0.45, 0.95),
                        "phases": phases()})
        meta["sphere_inrange_ids"].append(6)
        objects.append({"id": 7, "kind": "sphere",
                        "centre": (-0.95 + jit(-0.03, 0.03), -0.55 + jit(-0.03, 0.03),
                                   1.48 + jit(-0.04, 0.04)),
                        "radius": 0.21 + jit(-0.02, 0.02), "tint": (0.35, 0.90, 0.40),
                        "phases": phases()})
        pole_w = jit(0.025, 0.04)
        pole_x = 0.05 + jit(-0.015, 0.015)
        objects.append({"id": 8, "kind": "plane", "normal": (0, 0, 1), "d": 1.88,
                        "bounds": (pole_x, pole_x + pole_w, -0.70, 0.35),
                        "tint": (1.0, 0.60, 0.20), "phases": phases()})
        meta["planar_ids"].append(8)
    else:
        raise ValueError(f"unknown fixture kind {kind}")
    return objects, meta


def render_fixture(kind: str, seed: int):
    objects, meta = build_objects(kind, seed)
    cols, rows = np.meshgrid(np.arange(IMAGE_W), np.arange(IMAGE_H))
    xn = (cols - CX) / FX
    yn = (rows - CY) / FY
    dirs = np.stack([xn, yn, np.ones_like(xn)], axis=-1)
    views = []
    for view_idx, centre in enumerate(CAMERA_CENTRES):
        origin = np.asarray(centre, dtype=float)
        best_s = np.full((IMAGE_H, IMAGE_W), np.inf)
        best_obj = np.full((IMAGE_H, IMAGE_W), -1, dtype=int)
        best_colour = np.zeros((IMAGE_H, IMAGE_W, 3))
        for obj in objects:
            s, valid = _intersect(obj, origin, dirs)
            px = origin[0] + s * dirs[:, :, 0]
            py = origin[1] + s * dirs[:, :, 1]
            pz = origin[2] + s * dirs[:, :, 2]
            with np.errstate(invalid="ignore"):
                colour = _object_colour(obj, px, py, pz)
            upd = valid & (s < best_s)
            best_s = np.where(upd, s, best_s)
            best_obj = np.where(upd, obj["id"], best_obj)
            best_colour = np.where(upd[:, :, None], colour, best_colour)
        rng = np.random.default_rng(seed * 1000 + view_idx)
        noise = rng.normal(0.0, NOISE_SIGMA, size=best_colour.shape)
        if meta["flat_id"] is not None:
            # Constant-colour panel stays exactly constant (AMENDMENT-v2
            # fixture fix); otherwise sensor noise alone would defeat
            # the flat-patch epsilon and the panel would not be flat.
            noise = np.where((best_obj == meta["flat_id"])[:, :, None], 0.0, noise)
        noisy = best_colour + noise
        image = np.clip(noisy, 0.0, 1.0)
        image = np.where(best_obj[:, :, None] >= 0, image, 0.0)
        truth_z = np.where(best_obj >= 0, best_s, np.nan)
        views.append({"image": image.astype(np.float32), "truth_z": truth_z,
                      "object_id": best_obj,
                      "points": np.stack([origin[0] + best_s * dirs[:, :, 0],
                                          origin[1] + best_s * dirs[:, :, 1],
                                          origin[2] + best_s * dirs[:, :, 2]], axis=-1)})
    return {"kind": kind, "seed": seed, "objects": [
        {k: (list(v) if isinstance(v, tuple) else (v.tolist() if isinstance(v, np.ndarray) else v))
         for k, v in obj.items()} for obj in objects],
        "meta": meta, "views": views}


def patch_range_and_finite(truth_z):
    pad = np.pad(truth_z, 2, constant_values=np.nan)
    finite = np.zeros_like(truth_z, dtype=int)
    pmin = np.full_like(truth_z, np.inf)
    pmax = np.full_like(truth_z, -np.inf)
    for dy in range(5):
        for dx in range(5):
            window = pad[dy:dy + IMAGE_H, dx:dx + IMAGE_W]
            finite += np.isfinite(window).astype(int)
            with np.errstate(invalid="ignore"):
                pmin = np.fmin(pmin, window)
                pmax = np.fmax(pmax, window)
    with np.errstate(invalid="ignore"):
        prange = np.where(finite >= 2, pmax - pmin, 0.0)
    return prange, finite


def dilate_chebyshev(mask, radius):
    out = mask.copy()
    cur = mask
    padded = np.pad(cur, radius, constant_values=False)
    result = np.zeros_like(mask)
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            result |= padded[dy:dy + IMAGE_H, dx:dx + IMAGE_W]
    return result


def classify_strata(fixture):
    ref = fixture["views"][0]
    tz = ref["truth_z"]
    obj = ref["object_id"]
    meta = fixture["meta"]
    prange, finite = patch_range_and_finite(tz)
    edge = np.zeros_like(obj, dtype=bool)
    diff_h = np.abs(tz[:, 1:] - tz[:, :-1]) > 0.08
    xor_h = np.isfinite(tz[:, 1:]) != np.isfinite(tz[:, :-1])
    edge[:, 1:] |= diff_h | xor_h
    edge[:, :-1] |= diff_h | xor_h
    diff_v = np.abs(tz[1:, :] - tz[:-1, :]) > 0.08
    xor_v = np.isfinite(tz[1:, :]) != np.isfinite(tz[:-1, :])
    edge[1:, :] |= diff_v | xor_v
    edge[:-1, :] |= diff_v | xor_v
    edge_near4 = dilate_chebyshev(edge, 4)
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

    # Occlusion flags (evaluation side): truth point in each source.
    occ_count = np.zeros_like(obj, dtype=int)
    points = ref["points"]
    for src_idx in (1, 2):
        centre = np.asarray(CAMERA_CENTRES[src_idx], dtype=float)
        rel = points - centre
        with np.errstate(invalid="ignore", divide="ignore"):
            u = FX * rel[:, :, 0] / rel[:, :, 2] + CX
            v = FY * rel[:, :, 1] / rel[:, :, 2] + CY
            z_src = rel[:, :, 2]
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


def select_pixels(fixture, classify):
    stratum = classify["stratum"]
    selected = []
    counts = {}
    for name, cap in STRATA_CAPS.items():
        ys, xs = np.nonzero(stratum == name)
        pool = [(int(y), int(x)) for y, x in zip(ys, xs)]
        counts[name] = {"pool": len(pool), "cap": cap}
        for (y, x) in systematic_sample(pool, cap):
            selected.append({"stratum": name, "row": y, "col": x})
    selected.sort(key=lambda r: (r["stratum"], r["row"], r["col"]))
    return selected, counts


# ---------------------------------------------------------------------------
# Probe binary IO
# ---------------------------------------------------------------------------

def write_probe_input(path: Path, fixture, selected):
    blob = bytearray()
    blob += b"W39P"
    blob += struct.pack("<I", 1)
    blob += struct.pack("<I", len(CAMERA_CENTRES))
    for idx, centre in enumerate(CAMERA_CENTRES):
        image = fixture["views"][idx]["image"]
        blob += struct.pack("<QIII", idx + 1, IMAGE_W, IMAGE_H, 0)
        blob += struct.pack("<9d", FX, FY, CX, CY, 0, 0, 0, 0, 0)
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


class Reader:
    def __init__(self, data: bytes):
        self.data = data
        self.off = 0

    def take(self, fmt: str):
        size = struct.calcsize(fmt)
        vals = struct.unpack_from(fmt, self.data, self.off)
        self.off += size
        return vals[0] if len(vals) == 1 else vals

    def text(self, n: int) -> bytes:
        out = self.data[self.off:self.off + n]
        self.off += n
        return out


def _take_winner(r: Reader):
    status = r.take("<B")
    plane, cost, second, depth, support = r.take("<IdddI")
    return {"status": status, "plane": plane, "cost": cost, "second": second,
            "depth": depth, "support": support}


def parse_probe_output(path: Path):
    """Return (records, header) for a W39O file (three arms per pixel)."""
    data = path.read_bytes()
    r = Reader(data)
    if r.text(4) != b"W39O":
        raise RuntimeError("bad probe output magic")
    version = r.take("<I")
    if version != 1:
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
        arms = {arm: _take_winner(r) for arm in ("base", "w38", "w39")}
        patch_mean, patch_var = r.take("<dd")
        comp_size = r.take("<I")
        used_fallback = r.take("<B")
        comp_var = r.take("<d")
        examined, dropped, known, lookups, oob = r.take("<QQQQQ")
        sources_lost = r.take("<I")
        drops_at_winner, examined_at_winner = r.take("<QQ")
        rec = {"row": row, "col": col,
               "patch_mean": patch_mean, "patch_variance": patch_var,
               "component_size": comp_size, "used_fallback": bool(used_fallback),
               "component_variance": comp_var,
               "w39_samples_examined": examined, "w39_samples_dropped": dropped,
               "w39_known": known, "w39_lookups": lookups, "w39_oob_lookups": oob,
               "w39_sources_lost": sources_lost,
               "w39_drops_at_winner": drops_at_winner,
               "w39_examined_at_winner": examined_at_winner}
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
    """Return (entries, header) for a W39S estimator-cache dump."""
    data = path.read_bytes()
    r = Reader(data)
    if r.text(4) != b"W39S":
        raise RuntimeError("bad source dump magic")
    version = r.take("<I")
    if version != 1:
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


def summarize_source_accuracy(entries, truth_by_view, depths=None):
    """Evaluation-side accuracy of demanded estimator entries (pure-ish).

    truth_by_view maps view id -> 2D array of camera-z depths (NaN where
    no surface). Only valid entries at finite-truth pixels enter the
    error statistics; every rate denominator is reported explicitly.
    """
    if depths is None:
        depths = plane_depths(MIN_DEPTH, MAX_DEPTH, PLANE_COUNT)
    errs = []
    within = 0
    exact = 0
    n_valid = 0
    n_no_truth = 0
    for e in entries:
        if not e["valid"]:
            continue
        n_valid += 1
        tz = float(truth_by_view[e["view_id"]][e["row"], e["col"]])
        if not math.isfinite(tz):
            n_no_truth += 1
            continue
        errs.append(abs(e["depth"] - tz))
        idx = nearest_plane_index(depths, tz)
        if abs(e["depth"] - tz) <= 1.5 * local_plane_step(depths, idx):
            within += 1
        if nearest_plane_index(depths, e["depth"]) == idx:
            exact += 1
    n_eval = len(errs)
    return {
        "entries_total": len(entries),
        "entries_valid": n_valid,
        "entries_unknown": len(entries) - n_valid,
        "valid_at_no_truth": n_no_truth,
        "evaluable_valid": n_eval,
        "median_abs_error": float(np.median(errs)) if errs else None,
        "mean_abs_error": float(np.mean(errs)) if errs else None,
        "frac_within_1p5_step": (within / n_eval) if n_eval else None,
        "frac_exact_nearest_plane": (exact / n_eval) if n_eval else None,
    }


# ---------------------------------------------------------------------------
# Driver stages
# ---------------------------------------------------------------------------

def run_fixture(kind, seed, label, evidence: Path, probe_exe: Path):
    started = time.monotonic()
    fixture = render_fixture(kind, seed)
    render_s = time.monotonic() - started
    classify = classify_strata(fixture)
    selected, pool_counts = select_pixels(fixture, classify)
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
                     for idx in range(len(CAMERA_CENTRES))}
    source_accuracy = summarize_source_accuracy(source_entries, truth_by_view)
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
        records.append({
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
            "base_status": pr["base_status"],
            "base_plane": pr["base_plane"],
            "base_depth": pr["base_depth"],
            "base_cost": pr["base_cost"] if pr["base_status"] == 2 else None,
            "base_support": pr["base_support"],
            "w38_status": pr["w38_status"],
            "w38_plane": pr["w38_plane"],
            "w38_depth": pr["w38_depth"],
            "w38_cost": pr["w38_cost"] if pr["w38_status"] == 2 else None,
            "w38_support": pr["w38_support"],
            "w39_status": pr["w39_status"],
            "w39_plane": pr["w39_plane"],
            "w39_depth": pr["w39_depth"],
            "w39_cost": pr["w39_cost"] if pr["w39_status"] == 2 else None,
            "w39_support": pr["w39_support"],
            "component_size": pr["component_size"],
            "used_fallback": pr["used_fallback"],
            "component_variance": pr["component_variance"],
            "patch_variance": pr["patch_variance"],
            "w39_samples_examined": pr["w39_samples_examined"],
            "w39_samples_dropped": pr["w39_samples_dropped"],
            "w39_known": pr["w39_known"],
            "w39_lookups": pr["w39_lookups"],
            "w39_oob_lookups": pr["w39_oob_lookups"],
            "w39_sources_lost": pr["w39_sources_lost"],
            "w39_drops_at_winner": pr["w39_drops_at_winner"],
            "w39_examined_at_winner": pr["w39_examined_at_winner"],
        })
    depths = plane_depths(MIN_DEPTH, MAX_DEPTH, PLANE_COUNT)
    # Effective masked sample fraction (candidate work estimate if integrated).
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
                        default=EVIDENCE_DEFAULT / "w39_probe.exe")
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
    gates = compute_gates(all_records)
    # Pooled demanded-source-depth accuracy (evaluation side only).
    pooled_entries = []
    pooled_truth = {}
    for fi, res in enumerate(results):
        for e in res["source_entries"]:
            pooled_entries.append({**e, "view_id": e["view_id"] + fi * 100})
        for vid, arr in res["truth_by_view"].items():
            pooled_truth[vid + fi * 100] = arr
    gates["gates"]["source_depth_accuracy_pooled"] = summarize_source_accuracy(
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
