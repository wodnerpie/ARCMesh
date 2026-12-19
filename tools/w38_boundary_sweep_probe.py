#!/usr/bin/env python3
"""W38 evaluation-only boundary-aware patch scoring diagnostic.

Candidate (frozen in D:/ARCMesh/W38-boundary-sweep-20261212/
PREREGISTRATION.json v1 as amended by AMENDMENT-v2.md, before any
eval-seed scoring): masked ZNCC over the centre-connected RGB
photometric support of the 5x5 reference patch (4-connected; neighbour
joined iff linear-RGB step <= 0.30 AND distance to centre <= 0.30),
falling back to the full patch when the component has <5 samples or
luminance variance <1e-4. Baseline is the actual native
arcmesh::scoreDepthHypothesis,
called by tools/w38_boundary_sweep_probe.cpp. This driver generates
fresh synthetic fixtures (truth used only for generation/evaluation),
selects pixels by truth-side strata, writes the probe binary input,
runs the probe once per fixture, and computes the preregistered gates.

Modes:
  dev-check   DEV seeds only (3801/3802): fixture adequacy + report.
  evaluate    FRESH eval seeds only (38101/38201): preregistered gates.
No production code is modified and no W19-W37/real inputs are used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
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
EVIDENCE_DEFAULT = Path("D:/ARCMesh/W38-boundary-sweep-20261212")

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

DEV_SEEDS = {"analytic": 3801, "realistic": 3802}
EVAL_SEEDS = {"analytic": 38101, "realistic": 38201}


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
    """Preregistered gates from merged per-pixel records (pure function).

    Each record needs: fixture, stratum, truth_z (float|None), base_status,
    base_plane, base_depth, cand_status, cand_plane, cand_depth,
    base_support, cand_support, component_size, used_fallback.
    Status 2 = winner (native convention).
    """
    if depths is None:
        depths = plane_depths(MIN_DEPTH, MAX_DEPTH, PLANE_COUNT)

    def enrich(rec):
        out = dict(rec)
        tz = rec.get("truth_z")
        out["has_truth"] = tz is not None and math.isfinite(tz)
        if out["has_truth"]:
            idx = nearest_plane_index(depths, tz)
            step = local_plane_step(depths, idx)
            out["nearest_plane"] = idx
            out["local_step"] = step
            out["base_correct"] = rec["base_status"] == 2 and rec["base_plane"] == idx
            out["cand_correct"] = rec["cand_status"] == 2 and rec["cand_plane"] == idx
            out["base_acc"] = (rec["base_status"] == 2 and
                               abs(rec["base_depth"] - tz) <= 1.5 * step)
            out["cand_acc"] = (rec["cand_status"] == 2 and
                               abs(rec["cand_depth"] - tz) <= 1.5 * step)
            out["base_mistake"] = (rec["base_status"] == 2 and rec["base_plane"] != idx and
                                   abs(rec["base_depth"] - tz) > 1.5 * step)
        else:
            out.update({"nearest_plane": None, "base_correct": False, "cand_correct": False,
                        "base_acc": False, "cand_acc": False, "base_mistake": False})
        return out

    recs = [enrich(r) for r in records]
    fixtures = sorted({r["fixture"] for r in recs})

    def stratum_block(sub):
        n = len(sub)
        with_truth = [r for r in sub if r["has_truth"]]
        base_valid = [r for r in sub if r["base_status"] == 2]
        cand_valid = [r for r in sub if r["cand_status"] == 2]
        return {
            "n": n,
            "base_valid": len(base_valid),
            "cand_valid": len(cand_valid),
            "base_invalid": n - len(base_valid),
            "cand_invalid": n - len(cand_valid),
            "base_correct": sum(1 for r in with_truth if r["base_correct"]),
            "cand_correct": sum(1 for r in with_truth if r["cand_correct"]),
            "base_depth_accurate": sum(1 for r in with_truth if r["base_acc"]),
            "cand_depth_accurate": sum(1 for r in with_truth if r["cand_acc"]),
            "precision_base": (sum(1 for r in with_truth if r["base_correct"]) /
                               max(1, sum(1 for r in with_truth if r["base_status"] == 2))),
            "precision_cand": (sum(1 for r in with_truth if r["cand_correct"]) /
                               max(1, sum(1 for r in with_truth if r["cand_status"] == 2))),
            "base_mistakes": sum(1 for r in with_truth if r["base_mistake"]),
            "mean_base_support_valid": (sum(r["base_support"] for r in base_valid) /
                                        max(1, len(base_valid))),
            "mean_cand_support_valid": (sum(r["cand_support"] for r in cand_valid) /
                                        max(1, len(cand_valid))),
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
    recovered = [r for r in straddle_mistakes if r["cand_correct"]]
    controls = [r for r in recs if r["stratum"] in CONTROL_STRATA and r["base_acc"] and r["has_truth"]]
    preserved = [r for r in controls if r["cand_status"] == 2 and r["cand_plane"] == r["base_plane"]]
    new_errors = [r for r in controls if not r["cand_acc"]]
    negatives = [r for r in recs if r["stratum"] in ("flat_negative", "no_truth_negative")]
    # AMENDMENT-v2 G4: only NEW inventions (candidate valid where the
    # baseline was invalid) count; candidate-valid pixels inherited from
    # a baseline-valid winner are reported separately below.
    invented = [r for r in negatives if r["cand_status"] == 2 and r["base_status"] != 2]
    negatives_absolute = [r for r in negatives if r["cand_status"] == 2]

    denom_by_fixture = {f: sum(1 for r in straddle_mistakes if r["fixture"] == f) for f in fixtures}
    rec_by_fixture = {f: sum(1 for r in recovered if r["fixture"] == f) for f in fixtures}
    out_range = [r for r in recs if r["stratum"] == "straddle_out_of_range" and r["has_truth"]]

    def rate(num, den):
        return (num / den) if den else None

    gates = {
        "G1_pooled_straddle_mistakes": len(straddle_mistakes),
        "G1_per_fixture_straddle_mistakes": denom_by_fixture,
        "G1_pooled_controls": len(controls),
        "G2_recovered": len(recovered),
        "G2_recovery_rate_pooled": rate(len(recovered), len(straddle_mistakes)),
        "G2_recovery_rate_per_fixture": {f: rate(rec_by_fixture[f], denom_by_fixture[f])
                                         for f in fixtures},
        "G3_preserved": len(preserved),
        "G3_preservation_rate_pooled": rate(len(preserved), len(controls)),
        "new_errors_controls": len(new_errors),
        "G4_invented_negatives": len(invented),
        "negatives_cand_valid_absolute": len(negatives_absolute),
        "negatives_n": len(negatives),
        "out_of_range": {
            "n": len(out_range),
            "base_nearest_rate": rate(sum(1 for r in out_range if r["base_correct"]), len(out_range)),
            "cand_nearest_rate": rate(sum(1 for r in out_range if r["cand_correct"]), len(out_range)),
            "base_median_abs_depth_error": (
                float(np.median([abs(r["base_depth"] - r["truth_z"]) for r in out_range
                                 if r["base_status"] == 2]))
                if any(r["base_status"] == 2 for r in out_range) else None),
            "cand_median_abs_depth_error": (
                float(np.median([abs(r["cand_depth"] - r["truth_z"]) for r in out_range
                                 if r["cand_status"] == 2]))
                if any(r["cand_status"] == 2 for r in out_range) else None),
        },
    }
    g0_ok = True  # filled by caller from the C++ selftest; gates here assume parity output
    g1 = (len(straddle_mistakes) >= 60 and len(controls) >= 200 and
          all(v >= 25 for v in denom_by_fixture.values()) and len(fixtures) >= 1)
    g2 = gates["G2_recovery_rate_pooled"] is not None and gates["G2_recovery_rate_pooled"] > 0.50
    g3 = gates["G3_preservation_rate_pooled"] is not None and gates["G3_preservation_rate_pooled"] >= 0.95
    g4 = len(invented) == 0
    gates["pass"] = {"G0_parity_assumed_from_selftest": g0_ok, "G1_denominators": bool(g1),
                     "G2_recovery_majority": bool(g2), "G3_control_preservation": bool(g3),
                     "G4_no_invented_negatives": bool(g4)}
    if not g1:
        verdict = "INCONCLUSIVE"
    elif g2 and g3 and g4:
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
    blob += b"W38P"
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


def parse_probe_output(path: Path):
    data = path.read_bytes()
    r = Reader(data)
    if r.text(4) != b"W38O":
        raise RuntimeError("bad probe output magic")
    version = r.take("<I")
    if version != 1:
        raise RuntimeError("bad probe output version")
    n = r.take("<I")
    out = []
    for _ in range(n):
        _view, col, row = r.take("<QII")
        base_status = r.take("<B")
        base_plane, base_cost, base_second, base_depth, base_support = r.take("<IdddI")
        cand_status = r.take("<B")
        cand_plane, cand_cost, cand_second, cand_depth, cand_support = r.take("<IdddI")
        patch_mean, patch_var = r.take("<dd")
        comp_size = r.take("<I")
        used_fallback = r.take("<B")
        comp_var = r.take("<d")
        plane_count = r.take("<I")
        planes = []
        for _k in range(plane_count):
            depth, bcost, bsup, ccost, csup = r.take("<ddIdI")
            planes.append({"depth": depth,
                           "base_cost": bcost if bsup else None, "base_support": bsup,
                           "cand_cost": ccost if csup else None, "cand_support": csup})
        out.append({"row": row, "col": col, "base_status": base_status,
                    "base_plane": base_plane, "base_cost": base_cost,
                    "base_second": base_second, "base_depth": base_depth,
                    "base_support": base_support, "cand_status": cand_status,
                    "cand_plane": cand_plane, "cand_cost": cand_cost,
                    "cand_second": cand_second, "cand_depth": cand_depth,
                    "cand_support": cand_support, "patch_mean": patch_mean,
                    "patch_variance": patch_var, "component_size": comp_size,
                    "used_fallback": bool(used_fallback),
                    "component_variance": comp_var, "planes": planes})
    if r.off != len(data):
        raise RuntimeError(f"probe output trailing bytes {len(data) - r.off}")
    return out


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
    write_probe_input(input_path, fixture, selected)
    t0 = time.monotonic()
    proc = subprocess.run([str(probe_exe), "--trace", str(input_path), str(output_path)],
                          capture_output=True, text=True, timeout=300)
    trace_s = time.monotonic() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"probe failed for {kind}-{label}: {proc.stdout} {proc.stderr}")
    probe_records = parse_probe_output(output_path)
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
            "cand_status": pr["cand_status"],
            "cand_plane": pr["cand_plane"],
            "cand_depth": pr["cand_depth"],
            "cand_cost": pr["cand_cost"] if pr["cand_status"] == 2 else None,
            "cand_support": pr["cand_support"],
            "component_size": pr["component_size"],
            "used_fallback": pr["used_fallback"],
            "component_variance": pr["component_variance"],
            "patch_variance": pr["patch_variance"],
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
        "probe_stdout": proc.stdout.strip(),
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
                        default=EVIDENCE_DEFAULT / "w38_probe.exe")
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
    driver_summary = {
        "mode": args.mode,
        "label": label,
        "seeds": seeds,
        "settings": {"tau_step_rgb": TAU_STEP_RGB,
                     "min_component_samples": MIN_COMPONENT_SAMPLES,
                     "min_component_variance": MIN_COMPONENT_VARIANCE,
                     "patch_radius": PATCH_RADIUS, "plane_count": PLANE_COUNT,
                     "min_depth": MIN_DEPTH, "max_depth": MAX_DEPTH,
                     "min_support": MIN_SUPPORT, "flat_epsilon": FLAT_EPS},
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
