#!/usr/bin/env python3
"""W42 evaluation-only bounded inverse-depth range-extension diagnostic.

Three arms on identical selected pixels, all scored inside
tools/w42_range_extension_probe.cpp:
  base    actual native arcmesh::scoreDepthHypothesis over the original
          48-plane inverse-depth table (1.55..2.90 m), native winner
          selection replicated exactly;
  ext     the SAME fixed native scorer over ONE extended table: the
          original planes preserved bit-identically (values, relative
          order) plus EXT_PER_SIDE added planes on EACH side at the
          original inverse-depth spacing. EXT_PER_SIDE is derived from
          the original table geometry only, ceil(0.25*(48-1)) = 12, so
          the table is 48 -> 72 planes (extMin 1.385344 m, extMax
          3.729303 m) with no scene/truth input to the derivation and
          no per-pixel oracle gating: every pixel, whatever its
          stratum, is scored against the identical extended table;
  w38ext  frozen W38 masked ZNCC over the same extended table
          (paired diagnostic only, never gated).

Tie priority (preregistered in the C++ probe): originals first in
original order, then near-added closest-to-edge first, then far-added
closest-to-edge first; a strictly lower cost wins regardless of class.

Fixtures are FRESH nonparallel orbit renders (frozen W41 orbit cameras
and W40 source brightness transforms; imported, not copied) of new
analytic/realistic world layouts that place textured surfaces on BOTH
sides of the original bounds: near-covered and near-beyond panels, a
far-covered backdrop and far-beyond panel (covered/beyond is relative
to the extended bounds above), in-range planar/slanted/texture/sphere
controls, an in-range straddle stratum, and flat/no-truth negatives.
Reference truth depth <1.55 is near-excluded, >2.90 far-excluded;
interior vs boundary is from the 5x5 reference patch (finite count,
truth range, dilated depth edge), evaluation side only.

Primary gate: >50% of ALL excluded samples (near+far, interior+
boundary) recovered to their true nearest EXTENDED plane, where a
sample whose truth still lies outside the extended bounds counts as a
failure (never as a clipped endpoint success), AND zero changed
winners / zero new errors on baseline-correct (exact-plane) in-range
controls, AND zero invented negatives.

Modes:
  dev-check   DEV seeds only (4201/4202): adequacy + report.
  evaluate    FRESH eval seeds only (42101/42201): preregistered gates.
No production code is modified and no W19-W41/real inputs are used.
Method/gates/seeds are frozen in
D:/ARCMesh/W42-range-extension-20261212/PREREGISTRATION.json before any
dev/eval fixture scoring.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w39_source_occlusion_probe as w39  # noqa: E402
import w40_photometric_occlusion_probe as w40  # noqa: E402
import w41_projective_warp_probe as w41  # noqa: E402

# Frozen W38/W39/W41 settings reused unchanged (asserted against modules).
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
CONTROL_STRATA = w39.CONTROL_STRATA
PHOTO_TRANSFORMS = dict(w40.PHOTO_TRANSFORMS)
ORBIT_POSES = w41.ORBIT_POSES
ORBIT_TARGET = w41.ORBIT_TARGET
ORBIT_DISTANCE = w41.ORBIT_DISTANCE

# Bounded extension budget, derived from the original table geometry
# only (no truth/scene input): ceil(0.25 * (PLANE_COUNT-1)) per side.
EXT_FRACTION = 0.25
EXT_PER_SIDE = (PLANE_COUNT - 1 + 3) // 4  # ceil(47/4) = 12
EXT_COUNT = PLANE_COUNT + 2 * EXT_PER_SIDE

DEV_SEEDS = {"analytic": 4201, "realistic": 4202}
EVAL_SEEDS = {"analytic": 42101, "realistic": 42201}
EVIDENCE_DEFAULT = Path("D:/ARCMesh/W42-range-extension-20261212")

STRATA_CAPS = {
    "near_interior_excluded": 90,
    "near_boundary_excluded": 70,
    "far_interior_excluded": 90,
    "far_boundary_excluded": 70,
    "straddle_in_range": 120,
    "planar_control": 130,
    "slanted_control": 90,
    "texture_edge_control": 90,
    "sphere_interior_control": 90,
    "flat_negative": 45,
    "no_truth_negative": 45,
}
EXCLUDED_STRATA = ("near_interior_excluded", "near_boundary_excluded",
                   "far_interior_excluded", "far_boundary_excluded")
NEGATIVE_STRATA = ("flat_negative", "no_truth_negative")
ARMS = ("base", "ext", "w38ext")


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
# Extended table (pure mirror of the C++ builder; scoring stays in C++)
# ---------------------------------------------------------------------------

def ext_per_side(plane_count: int) -> int:
    """ceil(EXT_FRACTION * (plane_count-1)) added planes per side."""
    return (plane_count - 1 + 3) // 4


def extended_depths(min_depth: float, max_depth: float, plane_count: int):
    """Depth-ascending extended table + original start index (pure).

    Original segment is w39.plane_depths output verbatim (same formula
    as sweepPlanes). Added planes step inverse depth by the original
    step (rhoMax-rhoMin)/(plane_count-1) outward from each edge.
    """
    e = ext_per_side(plane_count)
    originals = w39.plane_depths(min_depth, max_depth, plane_count)
    rho_min = 1.0 / max_depth
    rho_max = 1.0 / min_depth
    step = (rho_max - rho_min) / (plane_count - 1)
    near = [1.0 / (rho_max + j * step) for j in range(e, 0, -1)]
    far = [1.0 / (rho_min - j * step) for j in range(1, e + 1)]
    return near + originals + far, e


def priority_order(plane_count: int, e: int) -> list[int]:
    """Extended indices in winner-selection priority order (pure).

    Originals first (original order), then near-added closest to the
    original edge first (descending depth), then far-added closest
    first (ascending depth). Mirrors the C++ picker; used here only
    for cost-ranking diagnostics, never for scoring.
    """
    order = list(range(e, e + plane_count))
    order += list(range(e - 1, -1, -1))
    order += list(range(e + plane_count, e + plane_count + e))
    return order


# ---------------------------------------------------------------------------
# Fresh analytic/realistic layouts (truth side only)
# ---------------------------------------------------------------------------

def build_objects42(kind: str, seed: int):
    rng = np.random.default_rng(seed)

    def phases():
        return rng.uniform(0.0, 2.0 * math.pi, size=6)

    def jit(lo, hi):
        return float(rng.uniform(lo, hi))

    def plane(oid, d, bounds, tint, normal=(0.0, 0.0, 1.0)):
        return {"id": oid, "kind": "plane", "normal": tuple(float(v) for v in normal),
                "d": float(d), "bounds": tuple(float(v) for v in bounds),
                "tint": tuple(float(v) for v in tint), "phases": phases()}

    def sphere(oid, centre, radius, tint):
        return {"id": oid, "kind": "sphere",
                "centre": tuple(float(v) for v in centre), "radius": float(radius),
                "tint": tuple(float(v) for v in tint), "phases": phases()}

    objects = []
    meta = {"planar_ids": [], "slanted_ids": [], "sphere_inrange_ids": [],
            "checker_id": None, "flat_id": None, "checker_bounds": None,
            "checker_square": 0.15}
    if kind == "analytic":
        # Far-covered backdrop (inside extended bounds, outside original).
        # Bounds stop at x=1.02 so the far-beyond panel (z~4.10, x>=1.05)
        # is not occluded by the nearer backdrop (AMENDMENT-v2).
        objects.append(plane(0, 3.30 + jit(-0.04, 0.04), (-2.4, 1.02, -1.9, 1.9),
                             (0.82, 0.82, 0.80)))
        # Far-beyond panel (outside extended bounds): coverage failures.
        objects.append(plane(1, 4.10 + jit(-0.05, 0.05), (1.05, 2.15, -1.75, -0.95),
                             (0.90, 0.55, 0.30)))
        # Near-covered panel (inside extended, outside original).
        objects.append(plane(2, 1.45 + jit(-0.02, 0.02), (-0.95, -0.30, 0.28, 0.98),
                             (0.35, 0.85, 0.55)))
        # Near-beyond panel (outside extended): coverage failures.
        objects.append(plane(3, 1.28 + jit(-0.02, 0.02), (0.38, 0.98, -1.02, -0.48),
                             (0.95, 0.40, 0.85)))
        # In-range planar control.
        objects.append(plane(4, 2.20, (-1.35, -0.55, -0.95, -0.15), (0.72, 0.32, 0.88)))
        meta["planar_ids"].append(4)
        # In-range checker texture control.
        chk = (-0.20, 0.50, -1.30, -0.72)
        objects.append({"id": 5, "kind": "checker", "normal": (0, 0, 1), "d": 2.28,
                        "bounds": chk, "square": 0.15, "phases": phases()})
        meta["checker_id"] = 5
        meta["checker_bounds"] = chk
        # In-range slanted control through (0.85, 0.68, 2.10).
        n = np.array([-0.32, 0.12, 1.0])
        n = n / np.linalg.norm(n)
        d_sl = float(np.dot(n, np.array([0.85, 0.68, 2.10])))
        objects.append(plane(6, d_sl, (0.50, 1.35, 0.38, 1.08), (0.30, 0.85, 0.80),
                             normal=tuple(float(v) for v in n)))
        meta["slanted_ids"].append(6)
        # In-range flat negative in the central gap.
        objects.append({"id": 7, "kind": "flat", "normal": (0, 0, 1), "d": 2.20,
                        "bounds": (-0.28, 0.08, 0.55, 1.02), "tint": (0.62, 0.30, 0.62),
                        "phases": phases()})
        meta["flat_id"] = 7
        # In-range sphere control.
        objects.append(sphere(8, (0.15 + jit(-0.03, 0.03), -0.35 + jit(-0.03, 0.03), 2.15),
                              0.26, (0.92, 0.36, 0.28)))
        meta["sphere_inrange_ids"].append(8)
        # Thin in-range bar in front of backdrop/sphere (straddle source).
        objects.append(plane(9, 1.90, (-0.02, 0.02, -0.50, 0.40), (1.0, 0.62, 0.18)))
        meta["planar_ids"].append(9)
    elif kind == "realistic":
        objects.append(plane(0, 3.45 + jit(-0.04, 0.04), (-2.4, 1.02, -1.9, 1.9),
                             (0.82, 0.82, 0.80)))
        objects.append(plane(1, 4.25 + jit(-0.05, 0.05), (1.05, 2.20, -1.80, -1.00),
                             (0.90, 0.55, 0.30)))
        objects.append(plane(2, 1.48 + jit(-0.02, 0.02), (-1.00, -0.32, 0.30, 1.00),
                             (0.35, 0.85, 0.55)))
        # Near sphere crossing beyond/covered/in-range bands.
        objects.append(sphere(3, (-0.75 + jit(-0.03, 0.03), -0.65 + jit(-0.03, 0.03),
                                  1.52 + jit(-0.03, 0.03)), 0.24 + jit(-0.01, 0.01),
                            (0.35, 0.90, 0.40)))
        objects.append(plane(4, 2.32, (-1.35, -0.55, -0.95, -0.15), (1.0, 0.72, 0.35)))
        meta["planar_ids"].append(4)
        chk = (-0.15, 0.55, -1.30, -0.70)
        objects.append({"id": 5, "kind": "checker", "normal": (0, 0, 1), "d": 2.35,
                        "bounds": chk, "square": 0.15, "phases": phases()})
        meta["checker_id"] = 5
        meta["checker_bounds"] = chk
        n = np.array([0.28, -0.10, 1.0])
        n = n / np.linalg.norm(n)
        d_sl = float(np.dot(n, np.array([0.88, -0.45, 2.20])))
        objects.append(plane(6, d_sl, (0.55, 1.38, -0.85, -0.05), (0.30, 0.85, 0.80),
                             normal=tuple(float(v) for v in n)))
        meta["slanted_ids"].append(6)
        objects.append({"id": 7, "kind": "flat", "normal": (0, 0, 1), "d": 2.35,
                        "bounds": (-0.30, 0.10, 0.55, 1.05), "tint": (0.62, 0.30, 0.62),
                        "phases": phases()})
        meta["flat_id"] = 7
        objects.append(sphere(8, (0.25 + jit(-0.03, 0.03), 0.45 + jit(-0.03, 0.03), 2.10),
                              0.30, (0.92, 0.36, 0.28)))
        meta["sphere_inrange_ids"].append(8)
        # Far sphere crossing in-range / far-covered bands.
        objects.append(sphere(9, (0.95 + jit(-0.03, 0.03), 0.75 + jit(-0.03, 0.03),
                                  3.10 + jit(-0.04, 0.04)), 0.36, (0.30, 0.45, 0.95)))
        # Thin in-range bar.
        objects.append(plane(10, 1.88, (0.48, 0.52, -0.60, 0.50), (1.0, 0.60, 0.20)))
        meta["planar_ids"].append(10)
    else:
        raise ValueError(f"unknown fixture kind {kind}")
    return objects, meta


def render_fixture42(kind: str, seed: int):
    """W42 templates rendered from the frozen W41 orbit cameras.

    Same intersection parameterisation as W41: ray dir_world =
    R^T (xn, yn, 1), so the intersection parameter s equals camera-z.
    """
    objects, meta = build_objects42(kind, seed)
    cams = w41.orbit_cameras()
    cols, rows = np.meshgrid(np.arange(IMAGE_W), np.arange(IMAGE_H))
    xn = (cols - CX) / FX
    yn = (rows - CY) / FY
    dirs_cam = np.stack([xn, yn, np.ones_like(xn)], axis=-1)
    views = []
    for view_idx, cam in enumerate(cams):
        origin = cam["centre"]
        dirs = dirs_cam @ cam["rotation"]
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


def classify_strata42(fixture):
    """W42 strata on the reference view (evaluation side only).

    Excluded (truth outside the ORIGINAL bounds) pixels are partitioned
    into near/far x interior/boundary; interior means the full 5x5
    patch is finite, has truth range <=0.10 and is not within 4 px of a
    depth edge, boundary is the exact complement. Covered/beyond
    (relative to the EXTENDED bounds) is derived in the gates from the
    truth depth, never used for selection caps beyond the strata above.
    """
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
    interior_patch = (finite == 25) & (prange <= 0.10) & ~edge_near4
    boundary_patch = ~interior_patch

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
        u, v, z_src = w41.project_world(points, fixture["cams"][src_idx])
        iu = np.round(np.nan_to_num(u, nan=-9999.0)).astype(int)
        iv = np.round(np.nan_to_num(v, nan=-9999.0)).astype(int)
        in_bounds = has & (iu >= 0) & (iu < IMAGE_W) & (iv >= 0) & (iv < IMAGE_H) & (z_src > 0)
        sampled = np.full_like(tz, np.nan)
        sampled[in_bounds] = fixture["views"][src_idx]["truth_z"][iv[in_bounds], iu[in_bounds]]
        occluded = in_bounds & np.isfinite(sampled) & (sampled < z_src - 0.06)
        occ_count += occluded.astype(int)

    in_range = has & (tz >= MIN_DEPTH) & (tz <= MAX_DEPTH)
    near_ex = has & (tz < MIN_DEPTH)
    far_ex = has & (tz > MAX_DEPTH)
    stratum = np.full(obj.shape, "none", dtype=object)

    def assign(mask, name):
        stratum[mask] = name

    planar_mask = in_range & (finite == 25) & (prange <= 0.03) & ~edge_near4 & np.isin(obj, meta["planar_ids"])
    slanted_mask = in_range & (finite == 25) & (prange <= 0.05) & ~edge_near4 & np.isin(obj, meta["slanted_ids"])
    sphere_mask = (in_range & (finite == 25) & (prange <= 0.08) & ~edge_near4 &
                   np.isin(obj, meta["sphere_inrange_ids"]))
    texture_mask = (in_range & (obj == meta["checker_id"]) & (finite == 25) &
                    (prange <= 0.03) & ~edge_near4 & checker_near)
    straddle_in = in_range & ((finite < 25) | (prange > 0.10))
    flat_mask = (obj == meta["flat_id"]) & (finite == 25) & (prange <= 0.03) & ~edge_near4
    for mask, name in (
            (planar_mask, "planar_control"),
            (slanted_mask, "slanted_control"),
            (sphere_mask, "sphere_interior_control"),
            (texture_mask, "texture_edge_control"),
            (straddle_in, "straddle_in_range"),
            (near_ex & interior_patch, "near_interior_excluded"),
            (near_ex & boundary_patch, "near_boundary_excluded"),
            (far_ex & interior_patch, "far_interior_excluded"),
            (far_ex & boundary_patch, "far_boundary_excluded"),
            (flat_mask, "flat_negative"),
            (~has, "no_truth_negative")):
        assign(mask, name)
    return {"stratum": stratum, "patch_range": prange, "patch_finite": finite,
            "occluded_in_sources": occ_count, "edge_near4": edge_near4}


def select_pixels42(fixture, classify):
    stratum = classify["stratum"]
    selected = []
    counts = {}
    for name, cap in STRATA_CAPS.items():
        ys, xs = np.nonzero(stratum == name)
        pool = [(int(y), int(x)) for y, x in zip(ys, xs)]
        counts[name] = {"pool": len(pool), "cap": cap}
        for (y, x) in w39.systematic_sample(pool, cap):
            selected.append({"stratum": name, "row": y, "col": x})
    selected.sort(key=lambda r: (r["stratum"], r["row"], r["col"]))
    return selected, counts


# ---------------------------------------------------------------------------
# Probe binary IO (W42P/W42O)
# ---------------------------------------------------------------------------

def write_probe_input(path: Path, fixture, selected):
    cams = fixture["cams"]
    blob = bytearray()
    blob += b"W42P"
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
    """Return (records, header) for a W42O file (three arms + per-plane)."""
    data = path.read_bytes()
    r = w39.Reader(data)
    if r.text(4) != b"W42O":
        raise RuntimeError("bad probe output magic")
    if r.take("<I") != 1:
        raise RuntimeError("bad probe output version")
    n = r.take("<I")
    header = {
        "ext_per_side": r.take("<I"),
        "ext_count": r.take("<I"),
        "base_seconds": r.take("<d"),
        "ext_seconds": r.take("<d"),
        "w38_seconds": r.take("<d"),
    }
    out = []
    for _ in range(n):
        _view, col, row = r.take("<QII")
        arms = {arm: _take_winner(r) for arm in ("base", "ext", "w38ext")}
        patch_mean, patch_var = r.take("<dd")
        comp_size = r.take("<I")
        used_fallback = r.take("<B")
        comp_var = r.take("<d")
        n_base = r.take("<I")
        base_depths, base_costs, base_supports = [], [], []
        for _k in range(n_base):
            d, c, s = r.take("<ddI")
            base_depths.append(d)
            base_costs.append(c if s else None)
            base_supports.append(s)
        n_ext = r.take("<I")
        ext_depths, ext_costs, ext_supports = [], [], []
        w38_costs, w38_supports = [], []
        for _k in range(n_ext):
            d, c, s, wc, ws = r.take("<ddIdI")
            ext_depths.append(d)
            ext_costs.append(c if s else None)
            ext_supports.append(s)
            w38_costs.append(wc if ws else None)
            w38_supports.append(ws)
        rec = {"row": row, "col": col,
               "patch_mean": patch_mean, "patch_variance": patch_var,
               "component_size": comp_size, "used_fallback": bool(used_fallback),
               "component_variance": comp_var,
               "base_plane_depths": base_depths,
               "base_plane_costs": base_costs,
               "base_plane_supports": base_supports,
               "ext_plane_depths": ext_depths,
               "ext_plane_costs": ext_costs,
               "ext_plane_supports": ext_supports,
               "w38ext_plane_costs": w38_costs,
               "w38ext_plane_supports": w38_supports}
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


# ---------------------------------------------------------------------------
# Enrichment + gates (evaluation side only; never used for scoring)
# ---------------------------------------------------------------------------

def enrich_record(rec, ext_depths=None):
    """Derive evaluation fields for one record (pure)."""
    if ext_depths is None:
        ext_depths, _e = extended_depths(MIN_DEPTH, MAX_DEPTH, PLANE_COUNT)
    e = EXT_PER_SIDE
    orig_depths = w39.plane_depths(MIN_DEPTH, MAX_DEPTH, PLANE_COUNT)
    out = dict(rec)
    tz = rec.get("truth_z")
    out["has_truth"] = tz is not None and math.isfinite(tz)
    ext_min, ext_max = ext_depths[0], ext_depths[-1]
    out["ext_min_depth"] = ext_min
    out["ext_max_depth"] = ext_max
    if out["has_truth"]:
        idx_o = w39.nearest_plane_index(orig_depths, tz)
        step_o = w39.local_plane_step(orig_depths, idx_o)
        idx_e = w39.nearest_plane_index(ext_depths, tz)
        step_e = w39.local_plane_step(ext_depths, idx_e)
        out["nearest_orig_plane"] = idx_o
        out["nearest_ext_plane"] = idx_e
        out["covered_by_extension"] = bool(ext_min <= tz <= ext_max)
        out["beyond_extension"] = not out["covered_by_extension"]
        out["side"] = "near" if tz < MIN_DEPTH else ("far" if tz > MAX_DEPTH else "in_range")
        out["base_correct_exact"] = rec["base_status"] == 2 and rec["base_plane"] == idx_o
        out["base_acc"] = (rec["base_status"] == 2 and
                           abs(rec["base_depth"] - tz) <= 1.5 * step_o)
        for arm in ARMS:
            if arm == "base":
                out[f"{arm}_correct_exact"] = out["base_correct_exact"]
                out[f"{arm}_acc"] = out["base_acc"]
            else:
                out[f"{arm}_correct_exact"] = bool(
                    out["covered_by_extension"] and rec[f"{arm}_status"] == 2
                    and rec[f"{arm}_plane"] == idx_e)
                out[f"{arm}_acc"] = (rec[f"{arm}_status"] == 2 and
                                     abs(rec[f"{arm}_depth"] - tz) <= 1.5 * step_e)
        # Cost ranking of the true nearest extended plane (ext arm).
        costs = rec.get("ext_plane_costs") or []
        supports = rec.get("ext_plane_supports") or []
        order = priority_order(PLANE_COUNT, e)
        out["ext_nearest_cost"] = costs[idx_e] if idx_e < len(costs) else None
        out["ext_nearest_support"] = supports[idx_e] if idx_e < len(supports) else 0
        rank = None
        if out["ext_nearest_support"]:
            prio = {plane: pos for pos, plane in enumerate(order)}
            ranked = sorted(
                (i for i in range(len(costs)) if supports[i] and costs[i] is not None),
                key=lambda i: (costs[i], prio.get(i, len(order) + i)))
            rank = ranked.index(idx_e) + 1 if idx_e in ranked else None
        out["ext_nearest_rank"] = rank
        winner_cost = rec.get("ext_cost") if rec.get("ext_status") == 2 else None
        out["ext_winner_cost"] = winner_cost
        out["ext_delta_nearest_minus_winner"] = (
            out["ext_nearest_cost"] - winner_cost
            if out["ext_nearest_cost"] is not None and winner_cost is not None else None)
        # Prior (baseline) winner position: edge plane vs interior.
        if rec.get("base_status") == 2:
            bp = rec["base_plane"]
            out["base_winner_class"] = "edge" if bp in (0, PLANE_COUNT - 1) else "interior"
            out["base_winner_near_edge"] = bp <= 2 or bp >= PLANE_COUNT - 3
        else:
            out["base_winner_class"] = "invalid"
            out["base_winner_near_edge"] = False
        if rec.get("ext_status") == 2:
            ep = rec["ext_plane"]
            out["ext_winner_class"] = "edge" if ep in (0, len(ext_depths) - 1) else "interior"
        else:
            out["ext_winner_class"] = "invalid"
    else:
        out.update({"nearest_orig_plane": None, "nearest_ext_plane": None,
                    "covered_by_extension": False, "beyond_extension": False,
                    "side": "no_truth", "base_correct_exact": False, "base_acc": False,
                    "ext_nearest_cost": None, "ext_nearest_support": 0,
                    "ext_nearest_rank": None, "ext_winner_cost": None,
                    "ext_delta_nearest_minus_winner": None,
                    "base_winner_class": "invalid" if rec.get("base_status") != 2 else "edge",
                    "base_winner_near_edge": False,
                    "ext_winner_class": "invalid" if rec.get("ext_status") != 2 else "edge"})
        for arm in ARMS:
            out[f"{arm}_correct_exact"] = False
            out[f"{arm}_acc"] = False
    # Control-change bookkeeping (plane identity across tables).
    if rec.get("base_status") == 2 and rec.get("ext_status") == 2:
        out["ext_winner_orig_plane"] = rec["ext_plane"] - e if e <= rec["ext_plane"] < e + PLANE_COUNT else None
        out["ext_winner_same_as_base"] = bool(out["ext_winner_orig_plane"] is not None
                                              and out["ext_winner_orig_plane"] == rec["base_plane"])
    else:
        out["ext_winner_orig_plane"] = None
        out["ext_winner_same_as_base"] = False
    return out


def _rate(num, den):
    return (num / den) if den else None


def _pct(vals, q):
    vals = [v for v in vals if v is not None]
    return float(np.percentile(vals, q)) if vals else None


def compute_gates42(records, ext_depths=None):
    """Preregistered W42 gates from merged per-pixel records (pure).

    Required fields per record: fixture, stratum, truth_z, per arm
    (base/ext/w38ext) status/plane/depth/support, plus base/ext
    per-plane depths/costs/supports for ranking and bit-identity.
    """
    if ext_depths is None:
        ext_depths, _e = extended_depths(MIN_DEPTH, MAX_DEPTH, PLANE_COUNT)
    e = EXT_PER_SIDE
    recs = [enrich_record(r, ext_depths) for r in records]
    fixtures = sorted({r["fixture"] for r in recs})

    excluded = [r for r in recs if r["stratum"] in EXCLUDED_STRATA and r["has_truth"]]
    excluded_by_truth = [r for r in recs if r["has_truth"] and r["side"] in ("near", "far")]
    controls_exact = [r for r in recs if r["stratum"] in CONTROL_STRATA and r["base_correct_exact"]]
    controls_acc = [r for r in recs if r["stratum"] in CONTROL_STRATA and r["base_acc"]]
    negatives = [r for r in recs if r["stratum"] in NEGATIVE_STRATA]

    def block(sub, arm):
        recovered = sum(1 for r in sub if r[f"{arm}_correct_exact"]) if arm != "base" else \
            sum(1 for r in sub if r["base_correct_exact"])
        return {
            "n": len(sub),
            "valid": sum(1 for r in sub if r[f"{arm}_status"] == 2),
            "recovered_true_nearest": recovered,
            "recovery_rate": _rate(recovered, len(sub)),
        }

    def recovered_block(sub):
        return {
            "n": len(sub),
            "covered_n": sum(1 for r in sub if r["covered_by_extension"]),
            "beyond_n": sum(1 for r in sub if r["beyond_extension"]),
            "beyond_fraction": _rate(sum(1 for r in sub if r["beyond_extension"]), len(sub)),
            **{f"{arm}_recovered": sum(1 for r in sub if r[f"{arm}_correct_exact"])
               for arm in ("ext", "w38ext")},
            **{f"{arm}_recovery_rate_all": _rate(
                sum(1 for r in sub if r[f"{arm}_correct_exact"]), len(sub))
                for arm in ("ext", "w38ext")},
            **{f"{arm}_recovery_rate_covered_only": _rate(
                sum(1 for r in sub if r[f"{arm}_correct_exact"]),
                sum(1 for r in sub if r["covered_by_extension"]))
                for arm in ("ext", "w38ext")},
            "base_endpoint_or_exact_n": sum(1 for r in sub if r["base_correct_exact"]),
        }

    by_side = {s: recovered_block([r for r in excluded if r["side"] == s])
               for s in ("near", "far")}
    by_stratum_ex = {s: recovered_block([r for r in excluded if r["stratum"] == s])
                     for s in EXCLUDED_STRATA}
    interior_ex = [r for r in excluded if r["stratum"].endswith("interior_excluded")]
    boundary_ex = [r for r in excluded if r["stratum"].endswith("boundary_excluded")]
    by_region = {"interior": recovered_block(interior_ex), "boundary": recovered_block(boundary_ex)}
    by_fixture_ex = {f: recovered_block([r for r in excluded if r["fixture"] == f])
                     for f in fixtures}

    covered_ex = [r for r in excluded if r["covered_by_extension"]]
    beyond_ex = [r for r in excluded if r["beyond_extension"]]

    def photometric_loss(sub):
        cats = {"covered_n": len(sub), "invalid_ext": 0, "nearest_no_support": 0,
                "nearest_rank1_not_recovered": 0, "nearest_rank_gt1": 0}
        for r in sub:
            if r["ext_correct_exact"]:
                continue
            if r["ext_status"] != 2:
                cats["invalid_ext"] += 1
            elif not r["ext_nearest_support"]:
                cats["nearest_no_support"] += 1
            elif r["ext_nearest_rank"] is not None and r["ext_nearest_rank"] > 1:
                cats["nearest_rank_gt1"] += 1
            else:
                cats["nearest_rank1_not_recovered"] += 1
        cats["recovered"] = sum(1 for r in sub if r["ext_correct_exact"])
        cats["not_recovered"] = len(sub) - cats["recovered"]
        return cats

    ranks_covered = [r["ext_nearest_rank"] for r in covered_ex
                     if r["ext_nearest_rank"] is not None]
    deltas_covered = [r["ext_delta_nearest_minus_winner"] for r in covered_ex
                      if r["ext_delta_nearest_minus_winner"] is not None]

    def edge_block(sub, key):
        out = {}
        for cls in ("edge", "interior", "invalid"):
            part = [r for r in sub if r.get(key) == cls]
            out[cls] = {"n": len(part),
                        "ext_recovered": sum(1 for r in part if r["ext_correct_exact"]),
                        "ext_recovery_rate": _rate(
                            sum(1 for r in part if r["ext_correct_exact"]), len(part))}
        return out

    # Bit-identity of the original segment inside the extended trace.
    bit = {"checked_plane_pixels": 0, "depth_mismatches": 0, "cost_mismatches": 0,
           "support_mismatches": 0}
    for r in recs:
        bd = r.get("base_plane_depths") or []
        bc = r.get("base_plane_costs") or []
        bs = r.get("base_plane_supports") or []
        tc = r.get("ext_plane_costs") or []
        ts = r.get("ext_plane_supports") or []
        td = r.get("ext_plane_depths") or []
        for k in range(min(len(bd), len(bc), len(bs), max(0, len(td) - e), max(0, len(tc) - e))):
            bit["checked_plane_pixels"] += 1
            if bd[k] != td[e + k]:
                bit["depth_mismatches"] += 1
            if bs[k] != ts[e + k]:
                bit["support_mismatches"] += 1
            elif bs[k]:
                if bc[k] is None or tc[e + k] is None or bc[k] != tc[e + k]:
                    bit["cost_mismatches"] += 1
    bit["mismatches"] = bit["depth_mismatches"] + bit["cost_mismatches"] + bit["support_mismatches"]

    def changed_controls(sub, arm):
        if arm == "ext":
            return [r for r in sub if not r["ext_winner_same_as_base"]]
        # w38ext diagnostic: same-plane test against the extended index.
        return [r for r in sub if not (r["w38ext_status"] == 2
                                       and r["w38ext_plane"] == e + r["base_plane"])]

    def new_errors(sub, arm):
        return [r for r in sub if not r[f"{arm}_acc"]]

    def invented(sub, arm):
        return [r for r in sub if r[f"{arm}_status"] == 2 and r["base_status"] != 2]

    chg_exact = changed_controls(controls_exact, "ext")
    err_exact = new_errors(controls_exact, "ext")
    inv_ext = invented(negatives, "ext")
    inv_w38 = invented(negatives, "w38ext")

    recovered_all = sum(1 for r in excluded if r["ext_correct_exact"])
    gates = {
        "G1_excluded_n": len(excluded),
        "G1_excluded_by_truth_n": len(excluded_by_truth),
        "G1_excluded_per_fixture": {f: sum(1 for r in excluded if r["fixture"] == f)
                                    for f in fixtures},
        "G1_near_n": by_side["near"]["n"],
        "G1_far_n": by_side["far"]["n"],
        "G1_per_excluded_stratum": {s: by_stratum_ex[s]["n"] for s in EXCLUDED_STRATA},
        "G1_controls_exact_n": len(controls_exact),
        "G1_controls_acc_n": len(controls_acc),
        "G2_recovered_ext_all_excluded": recovered_all,
        "G2_recovery_rate_ext_all_excluded": _rate(recovered_all, len(excluded)),
        "G2_recovery_rate_ext_per_fixture": {
            f: _rate(by_fixture_ex[f]["ext_recovered"], by_fixture_ex[f]["n"]) for f in fixtures},
        "G3_changed_controls_exact": len(chg_exact),
        "G3_new_errors_controls_exact": len(err_exact),
        "G3_changed_controls_exact_by_stratum": {
            s: sum(1 for r in chg_exact if r["stratum"] == s) for s in CONTROL_STRATA},
        "G3_new_errors_controls_exact_by_stratum": {
            s: sum(1 for r in err_exact if r["stratum"] == s) for s in CONTROL_STRATA},
        "G3_preservation_rate_controls_acc_sensitivity": _rate(
            sum(1 for r in controls_acc if r["ext_winner_same_as_base"]), len(controls_acc)),
        "G3_changed_controls_acc_sensitivity": len(changed_controls(controls_acc, "ext")),
        "G4_invented_negatives_ext": len(inv_ext),
        "negatives_n": len(negatives),
        "negatives_valid_absolute": {
            arm: sum(1 for r in negatives if r[f"{arm}_status"] == 2) for arm in ARMS},
        "bit_identical_original_planes": bit,
        "excluded_all": recovered_block(excluded),
        "excluded_by_side": by_side,
        "excluded_by_region": by_region,
        "excluded_by_stratum": by_stratum_ex,
        "excluded_by_fixture": by_fixture_ex,
        "coverage_failure": {
            "beyond_n": len(beyond_ex),
            "beyond_fraction_all_excluded": _rate(len(beyond_ex), len(excluded)),
            "near_beyond_n": by_side["near"]["beyond_n"],
            "far_beyond_n": by_side["far"]["beyond_n"],
            "covered_n": len(covered_ex),
        },
        "photometric_loss_covered": photometric_loss(covered_ex),
        "cost_ranking_covered": {
            "n_with_rank": len(ranks_covered),
            "median_rank": _pct(ranks_covered, 50),
            "p90_rank": _pct(ranks_covered, 90),
            "max_rank": max(ranks_covered) if ranks_covered else None,
            "rank1_fraction": _rate(sum(1 for x in ranks_covered if x == 1), len(ranks_covered)),
            "rank_le_3_fraction": _rate(sum(1 for x in ranks_covered if x and x <= 3),
                                        len(ranks_covered)),
            "median_delta_nearest_minus_winner": _pct(deltas_covered, 50),
            "p90_delta_nearest_minus_winner": _pct(deltas_covered, 90),
        },
        "prior_winner_position_excluded": {
            "by_base_class": edge_block(excluded, "base_winner_class"),
            "base_plane0_n": sum(1 for r in excluded if r["base_status"] == 2 and r["base_plane"] == 0),
            "base_last_plane_n": sum(1 for r in excluded
                                     if r["base_status"] == 2 and r["base_plane"] == PLANE_COUNT - 1),
            "base_near_edge_n": sum(1 for r in excluded if r["base_winner_near_edge"]),
            "ext_winner_class": edge_block(excluded, "ext_winner_class"),
        },
        "w38ext_diagnostic": {
            "excluded": recovered_block(excluded),
            "changed_controls_exact": len(changed_controls(controls_exact, "w38ext")),
            "new_errors_controls_exact": len(new_errors(controls_exact, "w38ext")),
            "invented_negatives": len(inv_w38),
        },
        "arms_excluded": {arm: block(excluded, arm) for arm in ARMS},
        "arms_controls_exact": {arm: block(controls_exact, arm) for arm in ARMS},
    }
    g1 = (len(excluded) >= 240 and len(excluded_by_truth) == len(excluded)
          and all(v >= 100 for v in gates["G1_excluded_per_fixture"].values())
          and by_side["near"]["n"] >= 80 and by_side["far"]["n"] >= 80
          and all(by_stratum_ex[s]["n"] >= 40 for s in EXCLUDED_STRATA)
          and len(controls_exact) >= 200)
    g2 = gates["G2_recovery_rate_ext_all_excluded"] is not None and \
        gates["G2_recovery_rate_ext_all_excluded"] > 0.50
    g3 = len(chg_exact) == 0 and len(err_exact) == 0
    g4 = len(inv_ext) == 0
    g0_bit = bit["mismatches"] == 0 and bit["checked_plane_pixels"] > 0
    gates["pass"] = {
        "G0_bit_identical_original_planes_in_trace": bool(g0_bit),
        "G1_denominators": bool(g1),
        "G2_recovery_majority_all_excluded": bool(g2),
        "G3_zero_changed_or_new_error_controls_exact": bool(g3),
        "G4_no_invented_negatives": bool(g4),
    }
    if not g1:
        verdict = "INCONCLUSIVE"
    elif g2 and g3 and g4 and g0_bit:
        verdict = "PASS_MECHANISM"
    else:
        verdict = "FAIL_MECHANISM"
    gates["verdict_if_G0_selftest_passes"] = verdict
    per_stratum = {}
    for stratum in sorted({r["stratum"] for r in recs}):
        sub = [r for r in recs if r["stratum"] == stratum]
        per_stratum[stratum] = {
            "n": len(sub),
            **{arm: block(sub, arm) for arm in ARMS},
        }
    return {"per_stratum_pooled": per_stratum, "gates": gates}


# ---------------------------------------------------------------------------
# Driver stages
# ---------------------------------------------------------------------------

_PER_PLANE_KEYS = ("base_plane_depths", "base_plane_costs", "base_plane_supports",
                   "ext_plane_depths", "ext_plane_costs", "ext_plane_supports",
                   "w38ext_plane_costs", "w38ext_plane_supports")


def strip_record(rec):
    out = {k: v for k, v in rec.items() if k not in _PER_PLANE_KEYS}
    out["n_base_planes"] = len(rec.get("base_plane_depths") or [])
    out["n_ext_planes"] = len(rec.get("ext_plane_depths") or [])
    return out


def run_fixture(kind, seed, label, evidence: Path, probe_exe: Path):
    started = time.monotonic()
    fixture = render_fixture42(kind, seed)
    for view_index in sorted(PHOTO_TRANSFORMS):
        fixture["views"][view_index]["image"] = w40.apply_source_photometric(
            fixture["views"][view_index]["image"], view_index)
    render_s = time.monotonic() - started
    classify = classify_strata42(fixture)
    selected, pool_counts = select_pixels42(fixture, classify)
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
    if probe_header["ext_per_side"] != EXT_PER_SIDE or probe_header["ext_count"] != EXT_COUNT:
        raise RuntimeError(f"probe header extension mismatch: {probe_header}")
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
        for arm in ARMS:
            merged[f"{arm}_status"] = pr[f"{arm}_status"]
            merged[f"{arm}_plane"] = pr[f"{arm}_plane"] if pr[f"{arm}_status"] == 2 else None
            merged[f"{arm}_depth"] = pr[f"{arm}_depth"]
            merged[f"{arm}_cost"] = pr[f"{arm}_cost"] if pr[f"{arm}_status"] == 2 else None
            merged[f"{arm}_support"] = pr[f"{arm}_support"]
        for key in _PER_PLANE_KEYS:
            merged[key] = pr[key]
        records.append(merged)
    summary = {
        "kind": kind, "seed": seed, "label": label,
        "n_selected": len(selected),
        "pool_counts": pool_counts,
        "render_seconds": render_s,
        "trace_seconds": trace_s,
        "trace_pixels_per_second": (len(selected) / trace_s) if trace_s > 0 else None,
        "input_sha256": sha256_file(input_path),
        "output_sha256": sha256_file(output_path),
        "probe_header": probe_header,
        "probe_stdout": proc.stdout.strip(),
        "orbit_poses_deg": [list(p) for p in ORBIT_POSES],
        "camera_centres": [[float(v) for v in c["centre"]] for c in fixture["cams"]],
    }
    ext_depths, _e = extended_depths(MIN_DEPTH, MAX_DEPTH, PLANE_COUNT)
    enriched = [strip_record(enrich_record(r, ext_depths)) for r in records]
    write_json(subdir / "selected_pixels.json",
               {"kind": kind, "seed": seed, "pools": pool_counts, "pixels": enriched})
    merged = dict(summary)
    merged["records"] = records
    return merged


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["dev-check", "evaluate"])
    parser.add_argument("--evidence", type=Path, default=EVIDENCE_DEFAULT)
    parser.add_argument("--probe", type=Path,
                        default=EVIDENCE_DEFAULT / "w42_probe.exe")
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
    gates = compute_gates42(all_records)
    ext_depths, _e = extended_depths(MIN_DEPTH, MAX_DEPTH, PLANE_COUNT)
    pooled_header = {
        "ext_per_side": EXT_PER_SIDE,
        "ext_count": EXT_COUNT,
        "base_seconds": sum(r["probe_header"]["base_seconds"] for r in results),
        "ext_seconds": sum(r["probe_header"]["ext_seconds"] for r in results),
        "w38_seconds": sum(r["probe_header"]["w38_seconds"] for r in results),
    }
    gates["gates"]["probe_header_pooled"] = pooled_header
    gates["gates"]["runtime"] = {
        "plane_count_base": PLANE_COUNT,
        "plane_count_ext": EXT_COUNT,
        "theoretical_scorer_work_ratio_ext_over_base": EXT_COUNT / PLANE_COUNT,
        "measured_scorer_seconds_ratio_ext_over_base": (
            pooled_header["ext_seconds"] / pooled_header["base_seconds"]
            if pooled_header["base_seconds"] > 0 else None),
        "measured_scorer_seconds_ratio_w38ext_over_base": (
            pooled_header["w38_seconds"] / pooled_header["base_seconds"]
            if pooled_header["base_seconds"] > 0 else None),
        "trace_seconds_total": sum(r["trace_seconds"] for r in results),
    }
    driver_summary = {
        "mode": args.mode,
        "label": label,
        "seeds": seeds,
        "settings": {"patch_radius": PATCH_RADIUS, "plane_count": PLANE_COUNT,
                     "min_depth": MIN_DEPTH, "max_depth": MAX_DEPTH,
                     "ext_per_side": EXT_PER_SIDE, "ext_count": EXT_COUNT,
                     "ext_min_depth": ext_depths[0], "ext_max_depth": ext_depths[-1],
                     "min_support": MIN_SUPPORT, "flat_epsilon": FLAT_EPS,
                     "orbit_target": list(ORBIT_TARGET),
                     "orbit_distance": ORBIT_DISTANCE,
                     "orbit_poses_deg": [list(p) for p in ORBIT_POSES],
                     "photo_transforms_source_views": PHOTO_TRANSFORMS,
                     "strata_caps": STRATA_CAPS},
        "fixtures": [{k: v for k, v in res.items() if k != "records"} for res in results],
        "total_seconds": time.monotonic() - started,
        "gates": gates["gates"],
    }
    out_name = "audit_dev.json" if label == "dev" else "audit.json"
    enriched = [strip_record(enrich_record(r, ext_depths)) for r in all_records]
    write_json(args.evidence / out_name, {"summary": driver_summary, "gates": gates,
                                          "records": enriched})
    print(json.dumps(driver_summary["gates"], indent=2))
    print(f"verdict_if_G0_selftest_passes={gates['gates']['verdict_if_G0_selftest_passes']} "
          f"audit={args.evidence / out_name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
