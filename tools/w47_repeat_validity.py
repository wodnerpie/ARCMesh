#!/usr/bin/env python3
"""W47 evaluation-only repeat-test validity diagnostic (frozen protocol).

Question: was the W46 repeated-pattern negative a genuinely ambiguous
repeat for the *warped* matcher, or did its construction remove the
ambiguity?  W46 is frozen inconclusive and is not rescored or
redefined here.  This tool, preregistered before any W47 scoring:

1. Reuses the hash-verified W46 positive/non-repeat controls read-only
   (no repeated scoring): 1724/2004 localized, 1306/2004
   credible+localized, every non-repeat negative kind <=10% credible.
2. Diagnoses the W46 plant footprint coverage read-only (geometry
   only: LOO points, planes and warped displacements are recomputed;
   the matcher is never run on the plant).  The plant copies a 5x5
   target patch axis-aligned at +6 px; the warped matcher samples
   candidate + displacement, so coverage is measured against the
   planted axis-aligned footprint.
3. Scores ONE new synthetic cohort that renders a physically periodic
   surface texture across views (the same continuous texture function
   sampled by every camera's rays on one plane), plus matched unique
   texture controls, a realistic structured-motif repeat, close
   non-identical distractors and shuffled wrong templates.  Angles,
   distortion, subpixel phases, brightness, aim offset and repeat
   direction vary by a balanced frozen assignment.  Both the true
   centre and the twin centre (one period along the plane) must lie
   inside the search window, outside the 3 px uniqueness exclusion,
   and the warped twin footprint must cover the exact period-shifted
   physical footprint -- all established geometrically, before any
   matcher scoring, for every case.  No case is selected or filtered
   by matcher cost or outcome; a failed prerequisite stops the run.
   Outcomes distinguish credible-at-true-centre, credible-at-twin and
   credible-elsewhere (ambiguous acceptance on a genuine repeat).

Unchanged W46 gates: unique localized >=70%, credible+localized
>=50%, every genuinely ambiguous repeat kind <=10% credible, false
accepts <=10%, shuffled discrimination >=0.30 (credible+localized
fraction minus shuffled credible fraction), applied to the new
cohort and, by hash-verified reuse, to the W46 controls.  Only if
the W46 plant defect is demonstrated AND all controls pass may run
one separately preregistered blind pass run on all eligible W36
pairs with the identical W46 matcher (no truth/subset knowledge
during scoring; the W43 subset is labelled only post hoc), reporting
the >=50% credible endpoint, the unchanged q05+margin bounds
movement and visibility uncertainty.  No gate redefinition, tuning,
retries, reconstruction or production edits.

Modes: audit-fixture (pre-freeze geometry/texture/plant audit only,
no matcher scoring), preregister, controls, blind-preregister,
blind.  Outputs only under D:/ARCMesh/W47-*; new repo files only.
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

SCHEMA = "arcmesh-w47-repeat-validity-v1"
REPO = Path(__file__).resolve().parents[1]
DEFAULT_OUT = Path("D:/ARCMesh/W47-repeat-validity-20261212")
DEV_AUDIT_OUT = Path("D:/ARCMesh/W47-fixture-audit-20261212")
W46_ROOT = Path("D:/ARCMesh/W46-warped-correspondence-20261212")

# Matcher / gate constants: identical to frozen W46 (imported, not copied values).
PATCH_RADIUS = w46.PATCH_RADIUS
SEARCH_R = w46.SEARCH_R
EXCLUSION_PX = w46.EXCLUSION_PX
LOC_TOL_PX = w46.LOC_TOL_PX
POSITIVE_MIN_FRACTION = w46.POSITIVE_MIN_FRACTION
CRED_LOC_MIN_FRACTION = w46.CRED_LOC_MIN_FRACTION
NEGATIVE_MAX_FRACTION = w46.NEGATIVE_MAX_FRACTION
DISCRIMINATION_MIN = w46.DISCRIMINATION_MIN
BLIND_MIN_FRACTION = w46.BLIND_MIN_FRACTION
EXPECTED_ELIGIBLE = w46.EXPECTED_ELIGIBLE
EXPECTED_SUBSET_PAIRS = w46.EXPECTED_SUBSET_PAIRS

# W46 frozen results reused read-only (verified against evidence hashes).
W46_EXPECTED = {
    "positive_denominator": 2004, "localized": 1724, "credible_and_localized": 1306,
    "credible_total": 1331,
    "negatives": {"negative_wrong_template": (107, 0),
                  "negative_shifted_centre": (107, 0),
                  "negative_occluded_dense": (200, 6),
                  "negative_occluded_inmemory": (50, 0),
                  "negative_repeated_pattern": (50, 34),
                  "negative_shuffled_template_loo": (501, 0)},
}

# ------------------------- frozen W47 fixture design -------------------------
SEED = 47047
CASES_PER_KIND = 144
SHUFFLED_CASES = 72
KINDS = ("unique", "repeat_exact", "repeat_realistic", "distractor_close")
TEXTURE_CODE = {"unique": 1, "repeat_exact": 2, "repeat_realistic": 3,
                "distractor_close": 4, "shuffled_wrong": 1}
ALL_KINDS = KINDS + ("shuffled_wrong",)
# Genuinely ambiguous kinds (texture identical at true and twin by construction).
AMBIGUOUS_KINDS = ("repeat_exact", "repeat_realistic")

W_IMG = H_IMG = 144
FOCAL = 190.0
ANGLE_OFFSETS_DEG = (12.0, 36.0, 62.0)          # target direction vs plane normal
DISTORTION_COEFFS = (0.18, -0.03, 0.004, -0.003, 0.01)
PHASES = ((0.08, 0.22), (0.37, 0.68), (0.63, 0.31), (0.86, 0.55))
AIM_OFFSETS_PX = ((-40.0, -26.0), (36.0, -32.0), (-30.0, 38.0), (42.0, 24.0))
DIRECTIONS_E = ((1.0, 0.0), (0.0, 1.0), (math.sqrt(0.5), math.sqrt(0.5)), (-1.0, 0.0))
BRIGHTNESS = ((1.0, 0.0), (0.88, -0.04), (1.12, 0.04))   # (gain, offset) target only
TWIN_TARGET_PX = 6.0
TEX_DX = 0.0085       # world units per texture texel (square)
UNIQUE_TILE = 288     # texels per side, clamped sampling

# Frozen prerequisite thresholds (geometry/texture only, before scoring).
FOOTPRINT_MEDIAN_MAX_PX = 0.35
FOOTPRINT_MAX_MAX_PX = 0.75
TWIN_DIST_MIN_PX = 4.5
TWIN_DIST_MAX_PX = 7.5
FOOTPRINT_MARGIN_PX = 1.0     # ideal sample positions must stay this far inside
TEXTURE_EXACT_MAX_DIFF = 1e-6
TEXTURE_UNIQUE_RMS_MIN = 0.12
DISTRACTOR_RMS_MIN, DISTRACTOR_RMS_MAX = 0.05, 0.25
DISTRACTOR_CORR_MAX = 0.92
TEMPLATE_STD_MIN = 0.04

# Frozen W46-plant defect criterion (footprint RMS error vs planted patch).
PLANT_RMS_MIN_PX = 1.0
PLANT_DEFECT_MIN_RECORDS = 40   # of 50

P_POINT = np.array([0.08, -0.03, 3.0])


class W47Refusal(RuntimeError):
    pass


def _f(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


# ---------------------------------------------------------------------------
# Case assignment (balanced factorial margins, fixed seed) and geometry.
# ---------------------------------------------------------------------------

def _balanced(rng, levels, n=CASES_PER_KIND):
    reps = [lv for lv in levels for _ in range(n // len(levels))]
    return [reps[int(i)] for i in rng.permutation(len(reps))]


def make_assignments():
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 999]))
    angle_idx = _balanced(rng, (0, 1, 2))
    distortion = _balanced(rng, (False, True))
    phase_idx = _balanced(rng, (0, 1, 2, 3))
    aim = _balanced(rng, (0, 1, 2, 3))
    direction = _balanced(rng, (0, 1, 2, 3))
    bright = _balanced(rng, (0, 1, 2))
    out = []
    for i in range(CASES_PER_KIND):
        out.append({
            "case_index": i,
            "angle_level": int(angle_idx[i]),
            "distortion": bool(distortion[i]),
            "phase_index": int(phase_idx[i]),
            "aim_index": int(aim[i]),
            "direction_index": int(direction[i]),
            "brightness_index": int(bright[i]),
            "normal_tilt": [float(rng.uniform(-0.5, 0.5)), float(rng.uniform(-0.5, 0.5))],
            "target_azimuth_deg": float(rng.uniform(0.0, 360.0)),
            "source_base_azimuth_deg": float(rng.uniform(0.0, 360.0)),
            "source_offsets_deg": [float(rng.uniform(8.0, 18.0)) for _ in range(3)],
            "source_distances": [float(rng.uniform(2.75, 3.25)) for _ in range(3)],
            "target_distance": float(rng.uniform(2.85, 3.15)),
        })
    return out


ASSIGNMENTS = make_assignments()


def _normalise(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def _look_at(centre, target):
    C = np.asarray(centre, dtype=float)
    fwd = np.asarray(target, dtype=float) - C
    fwd = fwd / np.linalg.norm(fwd)
    x = np.cross(np.array([0.0, 1.0, 0.0]), fwd)
    x = x / np.linalg.norm(x)
    y = np.cross(fwd, x)
    return np.stack([x, y, fwd], axis=0)


def _cam_at(centre, P, aim_offset_px, phase, distortion):
    """Camera at centre aimed so P projects near centre+aim_offset (phase via cx/cy)."""
    C = np.array(centre, dtype=float)
    R0 = _look_at(C, P)
    dx0, dy0 = aim_offset_px
    fwd_new = _normalise(R0[2] - (dx0 / FOCAL) * R0[0] - (dy0 / FOCAL) * R0[1])
    aim = C + 3.0 * fwd_new
    R = _look_at(C, aim)
    cx = W_IMG / 2.0 + float(phase[0]); cy = H_IMG / 2.0 + float(phase[1])
    coeffs = list(DISTORTION_COEFFS) if distortion else [0.0] * 5
    return {"params9": [FOCAL, FOCAL, cx, cy] + coeffs,
            "R": R.tolist(), "t": (-R @ C).tolist(),
            "width": W_IMG, "height": H_IMG}


def _proj(cam, P):
    u, v, _z, ok, in_im = w44.project_many(cam["params9"], cam["R"], cam["t"],
                                           np.asarray(P, dtype=float).reshape(1, 3),
                                           cam["width"], cam["height"])
    if not (bool(ok[0]) and bool(in_im[0])):
        return None
    return float(u[0]), float(v[0])


def _geometry(assign):
    """Plane, cameras and period vector for one assignment (no texture yet)."""
    P = P_POINT.copy()
    n = _normalise([assign["normal_tilt"][0], assign["normal_tilt"][1], -1.0])
    e1 = _normalise(np.cross([0.0, 1.0, 0.0], n))
    e2 = np.cross(n, e1)
    d_e = DIRECTIONS_E[assign["direction_index"]]
    d_world = _normalise(d_e[0] * e1 + d_e[1] * e2)
    e_perp = np.cross(n, d_world)
    phase = PHASES[assign["phase_index"]]
    aim = AIM_OFFSETS_PX[assign["aim_index"]]
    # Cameras (positions defined before period scaling; scaling is geometric).
    def dir_from(azimuth_deg, offset_deg):
        az = math.radians(azimuth_deg); off = math.radians(offset_deg)
        radial = math.cos(az) * e1 + math.sin(az) * e2
        return _normalise(n + math.tan(off) * radial)
    tgt_dir = dir_from(assign["target_azimuth_deg"],
                       ANGLE_OFFSETS_DEG[assign["angle_level"]])
    tgt_cam = _cam_at(P + assign["target_distance"] * tgt_dir, P, aim, phase,
                      assign["distortion"])
    src_cams = []
    for j in range(3):
        d = dir_from(assign["source_base_azimuth_deg"] + 120.0 * j,
                     assign["source_offsets_deg"][j])
        src_cams.append(_cam_at(P + assign["source_distances"][j] * d, P, aim,
                                phase, assign["distortion"]))
    # Period length: two geometric rescalings so the twin's target
    # projection sits TWIN_TARGET_PX from the true centre.
    true_uv = _proj(tgt_cam, P)
    L = 0.10
    for _ in range(2):
        quv = _proj(tgt_cam, P + L * d_world)
        if true_uv is None or quv is None:
            break
        disp = math.hypot(quv[0] - true_uv[0], quv[1] - true_uv[1])
        if disp <= 0:
            break
        L *= TWIN_TARGET_PX / disp
    V = L * d_world
    twin_uv = _proj(tgt_cam, P + V)
    neighbours = []
    for a in (-0.30, -0.15, 0.0, 0.15, 0.30):
        for b in (-0.30, -0.15, 0.0, 0.15, 0.30):
            if a == 0.0 and b == 0.0:
                continue
            neighbours.append(P + a * e1 + b * e2)
    return {"P": P, "normal": n, "e1": e1, "e2": e2, "d_world": d_world,
            "e_perp": e_perp, "period": float(L), "V": V, "tgt_cam": tgt_cam,
            "src_cams": src_cams, "true_uv": true_uv, "twin_uv": twin_uv,
            "neighbours": np.array(neighbours)}


# ---------------------------------------------------------------------------
# Physical texture functions on the plane (p along period, q across).
# ---------------------------------------------------------------------------

def _smooth_wrap(tile, iterations):
    t = np.asarray(tile, dtype=float)
    for _ in range(iterations):
        t = 0.25 * (np.roll(t, 1, axis=0) + 2.0 * t + np.roll(t, -1, axis=0))
        t = 0.25 * (np.roll(t, 1, axis=1) + 2.0 * t + np.roll(t, -1, axis=1))
    return t


def _smooth_edge(tile, iterations):
    t = np.asarray(tile, dtype=float)
    for _ in range(iterations):
        p = np.pad(t, 1, mode="edge")
        t = 0.25 * (p[:-2, 1:-1] + 2.0 * p[1:-1, 1:-1] + p[2:, 1:-1])
        p = np.pad(t, 1, mode="edge")
        t = 0.25 * (p[1:-1, :-2] + 2.0 * p[1:-1, 1:-1] + p[1:-1, 2:])
    return t


def _normalise_tile(tile, std=0.20):
    t = np.asarray(tile, dtype=float)
    t = (t - t.mean()) / max(float(t.std()), 1e-12) * std + 0.5
    return np.clip(t, 0.03, 0.97)


def _sample_wrap(tile, p, q, period):
    """Bilinear sample of a tile wrapped in p (period) and q; exact p-periodicity."""
    h, w = tile.shape
    u = np.mod(np.asarray(p, dtype=float) / period * w + w / 2.0, float(w))
    v = np.mod(np.asarray(q, dtype=float) / TEX_DX + h / 2.0, float(h))
    x0 = np.floor(u).astype(np.int64); y0 = np.floor(v).astype(np.int64)
    fx = u - x0; fy = v - y0
    x1 = (x0 + 1) % w; y1 = (y0 + 1) % h
    top = tile[y0, x0] * (1 - fx) + tile[y0, x1] * fx
    bot = tile[y1, x0] * (1 - fx) + tile[y1, x1] * fx
    return top * (1 - fy) + bot * fy


def _sample_clamp(tile, p, q):
    h, w = tile.shape
    vals, _ok = w44.bilinear_sample_many(
        tile, np.asarray(p, dtype=float) / TEX_DX + w / 2.0,
        np.asarray(q, dtype=float) / TEX_DX + h / 2.0)
    return vals


def _realistic_tile(rng, wp, hq):
    uu = np.arange(wp, dtype=float)[None, :] * np.ones((hq, 1))
    vv = np.ones((1, wp)) * np.arange(hq, dtype=float)[:, None]
    tile = (0.5
            + 0.34 * np.exp(-(((uu - 0.32 * wp) / (0.16 * wp)) ** 2
                              + ((vv - 0.36 * hq) / (0.14 * hq)) ** 2))
            - 0.30 * np.exp(-(((uu - 0.70 * wp) / (0.13 * wp)) ** 2
                              + ((vv - 0.64 * hq) / (0.12 * hq)) ** 2))
            + 0.22 * np.exp(-(((uu - 0.54 * wp) / (0.10 * wp)) ** 2
                              + ((vv - 0.78 * hq) / (0.10 * hq)) ** 2))
            + 0.10 * np.sin(2 * np.pi * (3 * uu / wp) + 0.7)
            * np.cos(2 * np.pi * (2 * vv / hq) + 0.4)
            + 0.07 * np.sin(2 * np.pi * (2 * uu / wp + vv / hq) + 1.3))
    return _normalise_tile(_smooth_wrap(tile, 1))


def make_texture(tex_kind, rng, period):
    """Returns (texture_fn(p,q)->values, meta). tex_kind in TEXTURE_CODE values."""
    if tex_kind == "unique":
        tile = _normalise_tile(_smooth_edge(rng.random((UNIQUE_TILE, UNIQUE_TILE)), 2))
        return (lambda p, q, t=tile: _sample_clamp(t, p, q)), {"tile": [UNIQUE_TILE, UNIQUE_TILE]}
    wp = int(round(period / TEX_DX))
    if wp % 2:
        wp += 1
    wp = int(min(max(wp, 10), 40))
    hq = 40
    if tex_kind == "repeat_exact":
        tile = _normalise_tile(_smooth_wrap(rng.random((hq, wp)), 2))
        return (lambda p, q, t=tile, L=period: _sample_wrap(t, p, q, L)), {"tile": [hq, wp]}
    if tex_kind == "repeat_realistic":
        tile = _realistic_tile(rng, wp, hq)
        return (lambda p, q, t=tile, L=period: _sample_wrap(t, p, q, L)), {"tile": [hq, wp]}
    if tex_kind == "distractor_close":
        base = _normalise_tile(_smooth_wrap(rng.random((hq, wp)), 2))
        noise = _smooth_wrap(rng.random((hq, wp)), 2)
        noise = (noise - noise.mean()) / max(float(noise.std()), 1e-12) * 0.16
        pert = np.clip(0.78 * base + 0.11 + noise, 0.03, 0.97)

        def fn(p, q, b=base, t=pert, L=period):
            p = np.asarray(p, dtype=float)
            trans = 0.12 * L
            s = np.clip((p - (0.5 * L - trans)) / (2.0 * trans), 0.0, 1.0)
            w = s * s * (3.0 - 2.0 * s)
            return (1.0 - w) * _sample_wrap(b, p, q, L) + w * _sample_wrap(t, p, q, L)
        bf, tf = base.ravel(), pert.ravel()
        return fn, {"tile": [hq, wp],
                    "tile_rms_diff": _f(np.sqrt(np.mean((tf - bf) ** 2))),
                    "tile_corr": _f(np.corrcoef(bf, tf)[0, 1])}
    raise ValueError(tex_kind)


def build_case(index, kind):
    if kind not in ALL_KINDS:
        raise ValueError(kind)
    assign = ASSIGNMENTS[int(index)]
    geo = _geometry(assign)
    tex_kind = {"unique": "unique", "repeat_exact": "repeat_exact",
                "repeat_realistic": "repeat_realistic",
                "distractor_close": "distractor_close",
                "shuffled_wrong": "unique"}[kind]
    rng = np.random.default_rng(
        np.random.SeedSequence([SEED, int(index), TEXTURE_CODE[kind]]))
    fn, tex_meta = make_texture(tex_kind, rng, geo["period"])
    case = {"index": int(index), "kind": kind, "tex_kind": tex_kind,
            "assign": assign, "geo": geo, "texture_fn": fn, "tex_meta": tex_meta}
    if kind == "shuffled_wrong":
        wrong = geo["P"] + 0.35 * geo["e1"] + 0.10 * geo["e2"]
        case["wrong_uvs"] = [_proj(c, wrong) for c in geo["src_cams"]]
    return case


def _patch_points(case):
    """Physical plane points of every source template sample (matcher grid)."""
    geo = case["geo"]; P = geo["P"]; n = geo["normal"]
    offs = w45.patch_offsets(PATCH_RADIUS)
    pts, src_uvs = [], []
    for cam in geo["src_cams"]:
        uv = _proj(cam, P)
        src_uvs.append(uv)
        if uv is None:
            pts.append(np.full((len(offs), 3), np.nan)); continue
        X, valid = w46.plane_intersections(cam, np.array(uv)[None, :] + offs, P, n)
        pts.append(np.where(valid[:, None], X, np.nan))
    return pts, src_uvs


def case_prerequisites(case):
    """Geometric/texture prerequisites. No matcher cost is consulted."""
    geo = case["geo"]; P = geo["P"]; n = geo["normal"]; L = geo["period"]
    reasons = []
    metrics = {"period_world": _f(L)}
    true_uv, twin_uv = geo["true_uv"], geo["twin_uv"]
    if true_uv is None or twin_uv is None:
        return False, metrics, ["true_or_twin_projection_invalid"]
    metrics["true_uv"] = [_f(true_uv[0]), _f(true_uv[1])]
    metrics["twin_uv"] = [_f(twin_uv[0]), _f(twin_uv[1])]
    twin_dist = float(math.hypot(twin_uv[0] - true_uv[0], twin_uv[1] - true_uv[1]))
    metrics["twin_distance_px"] = _f(twin_dist)
    if not (TWIN_DIST_MIN_PX <= twin_dist <= TWIN_DIST_MAX_PX):
        reasons.append("twin_distance_outside_4.5_7.5px")
    centre_int = (int(round(true_uv[0])), int(round(true_uv[1])))
    twin_int = (int(round(twin_uv[0])), int(round(twin_uv[1])))
    metrics["twin_int_offset_from_pred"] = [twin_int[0] - centre_int[0],
                                            twin_int[1] - centre_int[1]]
    if abs(twin_int[0] - centre_int[0]) > SEARCH_R or abs(twin_int[1] - centre_int[1]) > SEARCH_R:
        reasons.append("twin_int_outside_search")
    if math.hypot(twin_uv[0] - true_uv[0], twin_uv[1] - true_uv[1]) <= EXCLUSION_PX:
        reasons.append("twin_inside_uniqueness_exclusion")
    for label, uv in (("true", true_uv), ("twin", twin_uv)):
        side = SEARCH_R + PATCH_RADIUS + 2
        if not (side <= uv[0] <= W_IMG - 1 - side and side <= uv[1] <= H_IMG - 1 - side):
            reasons.append(f"{label}_centre_too_close_to_border")
    pts_list, src_uvs = _patch_points(case)
    if any(uv is None for uv in src_uvs):
        reasons.append("source_projection_invalid")
    offs = w45.patch_offsets(PATCH_RADIUS)
    errs, bounds_ok = [], True
    for si, cam in enumerate(geo["src_cams"]):
        uv = src_uvs[si]
        if uv is None:
            continue
        disp, disp_ok, centre_mapped = w46.displacements_between(
            cam, uv, geo["tgt_cam"], P, n, PATCH_RADIUS)
        if centre_mapped is None or not bool(np.all(disp_ok)):
            reasons.append(f"source{si}_warp_invalid"); continue
        X = pts_list[si]
        if not np.all(np.isfinite(X)):
            reasons.append(f"source{si}_patch_points_invalid"); continue
        uq, vq, _z, qok, qim = w44.project_many(
            geo["tgt_cam"]["params9"], geo["tgt_cam"]["R"], geo["tgt_cam"]["t"],
            X + geo["V"], W_IMG, H_IMG)
        if not bool(np.all(qok & qim)):
            reasons.append(f"source{si}_twin_points_invalid"); continue
        ideal = np.array(twin_uv)[None, :] + disp
        exact = np.stack([uq, vq], axis=1)
        errs.append(np.linalg.norm(ideal - exact, axis=1))
        for arr in (ideal, np.array(true_uv)[None, :] + disp):
            if not (np.all(arr[:, 0] >= FOOTPRINT_MARGIN_PX)
                    and np.all(arr[:, 0] <= W_IMG - 1 - FOOTPRINT_MARGIN_PX)
                    and np.all(arr[:, 1] >= FOOTPRINT_MARGIN_PX)
                    and np.all(arr[:, 1] <= H_IMG - 1 - FOOTPRINT_MARGIN_PX)):
                bounds_ok = False
    if errs:
        e = np.concatenate(errs)
        metrics["footprint_err_median_px"] = _f(np.median(e))
        metrics["footprint_err_max_px"] = _f(np.max(e))
        metrics["footprint_err_rms_px"] = _f(np.sqrt(np.mean(e ** 2)))
        if float(np.median(e)) > FOOTPRINT_MEDIAN_MAX_PX:
            reasons.append("footprint_median_error_too_large")
        if float(np.max(e)) > FOOTPRINT_MAX_MAX_PX:
            reasons.append("footprint_max_error_too_large")
    else:
        reasons.append("no_valid_footprint")
    if not bounds_ok:
        reasons.append("footprint_out_of_image")
    # Texture identity / difference at the physical patch points.
    fn = case["texture_fn"]
    all_p, all_q, all_v0 = [], [], []
    for X in pts_list:
        if not np.all(np.isfinite(X)):
            continue
        rel = X - P[None, :]
        all_p.append(rel @ geo["d_world"]); all_q.append(rel @ geo["e_perp"])
    if all_p:
        p = np.concatenate(all_p); q = np.concatenate(all_q)
        v0 = np.asarray(fn(p, q), dtype=float); v1 = np.asarray(fn(p + L, q), dtype=float)
        diff = v1 - v0
        rms = float(np.sqrt(np.mean(diff ** 2))); mx = float(np.max(np.abs(diff)))
        corr = (float(np.corrcoef(v0, v1)[0, 1]) if v0.std() > 0 and v1.std() > 0 else 0.0)
        metrics["texture_rms_diff"] = _f(rms)
        metrics["texture_max_abs_diff"] = _f(mx)
        metrics["texture_corr_true_twin"] = _f(corr)
        metrics["template_std_min"] = _f(min(float(np.std(v0[i * 25:(i + 1) * 25]))
                                             for i in range(len(all_p))))
        if metrics["template_std_min"] is None or metrics["template_std_min"] < TEMPLATE_STD_MIN:
            reasons.append("template_std_too_small")
        kind = case["kind"]
        if kind in AMBIGUOUS_KINDS:
            if mx > TEXTURE_EXACT_MAX_DIFF:
                reasons.append("repeated_texture_not_exactly_periodic")
        elif kind == "distractor_close":
            if not (DISTRACTOR_RMS_MIN <= rms <= DISTRACTOR_RMS_MAX):
                reasons.append("distractor_local_rms_outside_frozen_band")
            # Similarity of the distractor motif is a property of the full
            # texture tiles (construction), not of 75 correlated patch
            # samples; the local patch RMS above remains a frozen check.
            tile_corr = case["tex_meta"].get("tile_corr")
            tile_rms = case["tex_meta"].get("tile_rms_diff")
            metrics["distractor_tile_corr"] = tile_corr
            metrics["distractor_tile_rms_diff"] = tile_rms
            if tile_corr is None or tile_corr > DISTRACTOR_CORR_MAX:
                reasons.append("distractor_tile_too_similar")
            if tile_rms is None or not (DISTRACTOR_RMS_MIN <= tile_rms <= DISTRACTOR_RMS_MAX):
                reasons.append("distractor_tile_rms_outside_frozen_band")
        else:  # unique / shuffled_wrong (unique texture)
            if rms < TEXTURE_UNIQUE_RMS_MIN:
                reasons.append("unique_texture_too_similar_at_twin")
    else:
        reasons.append("no_patch_points_for_texture_check")
    return (len(reasons) == 0), metrics, reasons


# ---------------------------------------------------------------------------
# Rendering and matcher scoring (frozen cohort only).
# ---------------------------------------------------------------------------

def _render_plane(cam, case):
    geo = case["geo"]; P = geo["P"]; n = geo["normal"]
    W, H = cam["width"], cam["height"]
    fx, fy, cx, cy = cam["params9"][:4]
    uu, vv = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
    xn, yn, ok = w44.undistort_points(cam["params9"], (uu - cx) / fx, (vv - cy) / fy)
    rays = np.stack([xn, yn, np.ones_like(xn)], axis=-1).reshape(-1, 3)
    Rm = np.asarray(cam["R"], dtype=float)
    dirs = rays @ Rm
    C = w46.camera_centre(cam)
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = float(n @ (P - C)) / (dirs @ n)
    valid = ok.ravel() & np.isfinite(lam) & (lam > 0)
    X = C[None, :] + np.where(valid, lam, 0.0)[:, None] * dirs
    rel = X - P[None, :]
    vals = np.asarray(case["texture_fn"](rel @ geo["d_world"], rel @ geo["e_perp"]), dtype=float)
    return np.where(valid, vals, 0.0).reshape(H, W)


def classify_record(matcher_rec, true_uv, twin_uv):
    """Outcome taxonomy from a matcher record; no threshold is altered."""
    winner = matcher_rec.get("best_centre_subpixel")
    credible = bool(matcher_rec.get("credible"))
    out = {"credible": credible, "winner_subpixel": winner,
           "dist_to_true_px": None, "dist_to_twin_px": None,
           "localized_true": False, "at_twin": False}
    if winner is not None and true_uv is not None and twin_uv is not None:
        dt = float(math.hypot(winner[0] - true_uv[0], winner[1] - true_uv[1]))
        dw = float(math.hypot(winner[0] - twin_uv[0], winner[1] - twin_uv[1]))
        out.update({"dist_to_true_px": _f(dt), "dist_to_twin_px": _f(dw),
                    "localized_true": bool(dt <= LOC_TOL_PX),
                    "at_twin": bool(dw <= LOC_TOL_PX and dt > LOC_TOL_PX)})
    if not credible:
        out["outcome"] = "not_credible"
    elif out["localized_true"]:
        out["outcome"] = "credible_true"
    elif out["at_twin"]:
        out["outcome"] = "credible_twin"
    else:
        out["outcome"] = "credible_other"
    out["false_accept"] = bool(credible and not out["localized_true"])
    return out


def score_case(case, prereq_metrics):
    geo = case["geo"]; P = geo["P"]
    gain, offset = BRIGHTNESS[case["assign"]["brightness_index"]]
    srcs = []
    for j, cam in enumerate(geo["src_cams"]):
        uv = _proj(cam, P) if case["kind"] != "shuffled_wrong" else case["wrong_uvs"][j]
        srcs.append({"view": 2 + j, "cam": cam, "lum": _render_plane(cam, case), "uv": uv})
    tgt_lum = np.clip(gain * _render_plane(geo["tgt_cam"], case) + offset, 0.0, 1.0)
    tgt = {"view": 1, "cam": geo["tgt_cam"], "lum": tgt_lum, "uv": None}
    centres = [w46.camera_centre(c) for c in geo["src_cams"]]
    n_est, plane_diag = w46.plane_normal_pca(geo["neighbours"], P, centres)
    if n_est is None:
        raise W47Refusal(f"plane estimation failed case {case['index']}")
    rec = w46.evaluate_pair_warped(P, tgt, srcs, n_est,
                                   plane_diag=plane_diag, point_id=case["index"] + 1)
    surf = w46.forward_surface_warped(P, tgt, srcs, n_est)
    costs = {"status": surf.get("status")}
    if surf.get("status") == "ok":
        offs = surf["offsets"]; med = surf["median_surface"]
        cx0, cy0 = int(surf["centre_x"]), int(surf["centre_y"])
        def cost_at(uv):
            dx, dy = int(round(uv[0])) - cx0, int(round(uv[1])) - cy0
            idx = np.where((offs[:, 0] == dx) & (offs[:, 1] == dy))[0]
            return _f(med[int(idx[0])]) if len(idx) else None
        costs["cost_at_true_int"] = cost_at(geo["true_uv"])
        costs["cost_at_twin_int"] = cost_at(geo["twin_uv"])
        ct, cw = costs["cost_at_true_int"], costs["cost_at_twin_int"]
        costs["twin_minus_true_cost"] = _f(cw - ct) if (ct is not None and cw is not None) else None
    cls = classify_record(rec, geo["true_uv"], geo["twin_uv"])
    a = case["assign"]
    return {"case_index": case["index"], "kind": case["kind"],
            "params": {"angle_level": a["angle_level"],
                       "target_offset_deg_design": ANGLE_OFFSETS_DEG[a["angle_level"]],
                       "distortion": a["distortion"], "phase_index": a["phase_index"],
                       "aim_index": a["aim_index"], "direction_index": a["direction_index"],
                       "brightness_index": a["brightness_index"],
                       "brightness_gain": gain, "brightness_offset": offset,
                       "true_uv": prereq_metrics.get("true_uv"),
                       "twin_uv": prereq_metrics.get("twin_uv")},
            "prereq": prereq_metrics, "texture_meta": case["tex_meta"],
            "matcher": rec, "surface_costs": costs, "classification": cls,
            "warp_diagnostics": rec.get("warp_diagnostics")}


def summarise_records(records):
    out = {}
    for kind in ALL_KINDS:
        rows = [r for r in records if r["kind"] == kind]
        if not rows:
            continue
        cr = [r["classification"] for r in rows]
        den = len(rows)
        def fr(name, sel):
            n = int(sum(1 for c in cr if sel(c)))
            return {"n": n, "denominator": den, "fraction": (n / den if den else None)}
        out[kind] = {
            "denominator_frozen": den,
            "localized_true": fr("loc", lambda c: c.get("localized_true")),
            "credible_any": fr("cred", lambda c: c.get("credible")),
            "credible_true": fr("ct", lambda c: c["outcome"] == "credible_true"),
            "credible_twin": fr("cw", lambda c: c["outcome"] == "credible_twin"),
            "credible_other": fr("co", lambda c: c["outcome"] == "credible_other"),
            "credible_and_localized": fr("cl", lambda c: c["outcome"] == "credible_true"),
            "false_accepts": fr("fa", lambda c: c.get("false_accept")),
            "failure_categories": dict(sorted(collections.Counter(
                r["matcher"].get("failure_category") for r in rows).items(), key=lambda kv: str(kv[0]))),
        }
    return out


def synthetic_gates(summary):
    gates = {}
    u = summary.get("unique")
    if u:
        gates["unique_localized_ge_0.70"] = bool(u["localized_true"]["fraction"] >= POSITIVE_MIN_FRACTION)
        gates["unique_credible_loc_ge_0.50"] = bool(u["credible_and_localized"]["fraction"] >= CRED_LOC_MIN_FRACTION)
        gates["unique_false_accepts_le_0.10"] = bool(u["false_accepts"]["fraction"] <= NEGATIVE_MAX_FRACTION)
    for kind in AMBIGUOUS_KINDS:
        gates[f"{kind}_credible_le_0.10"] = bool(
            kind in summary and summary[kind]["credible_any"]["fraction"] <= NEGATIVE_MAX_FRACTION)
    d = summary.get("distractor_close")
    if d:
        gates["distractor_false_accepts_le_0.10"] = bool(d["false_accepts"]["fraction"] <= NEGATIVE_MAX_FRACTION)
    s = summary.get("shuffled_wrong")
    if s:
        gates["shuffled_wrong_credible_le_0.10"] = bool(s["credible_any"]["fraction"] <= NEGATIVE_MAX_FRACTION)
    if u and s:
        disc = u["credible_and_localized"]["fraction"] - s["credible_any"]["fraction"]
        gates["synthetic_discrimination_ge_0.30"] = bool(disc >= DISCRIMINATION_MIN)
    return gates


# ---------------------------------------------------------------------------
# Hash-verified W46 reuse (read-only, no rescoring).
# ---------------------------------------------------------------------------

def _sha256(path):
    return w44.sha256_file(Path(path))


def verify_reuse():
    info = {"w46_root": str(W46_ROOT), "file_sha256": {}, "sums_ok": False,
            "code_hashes_ok": False, "counts_ok": False, "reuse_ok": False,
            "problems": []}
    sums_path = W46_ROOT / "SHA256SUMS.txt"
    if not sums_path.exists():
        info["problems"].append("W46 SHA256SUMS.txt missing"); return info
    sums_ok = True
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected, name = line.split(" *", 1) if " *" in line else (line.split()[0], line.split()[-1])
        actual = _sha256(W46_ROOT / name) if (W46_ROOT / name).exists() else None
        info["file_sha256"][name] = actual
        if actual != expected:
            sums_ok = False; info["problems"].append(f"sha mismatch {name}")
    info["sums_ok"] = bool(sums_ok)
    prereg = json.loads((W46_ROOT / "PREREGISTRATION.json").read_text(encoding="utf-8"))
    code_ok = True
    for rel, expected in prereg.get("code_sha256", {}).items():
        p = REPO / rel
        if not p.exists() or _sha256(p) != expected:
            code_ok = False; info["problems"].append(f"code hash mismatch {rel}")
    info["code_hashes_ok"] = bool(code_ok)
    controls = json.loads((W46_ROOT / "controls.json").read_text(encoding="utf-8"))
    pairs = [json.loads(l) for l in (W46_ROOT / "controls_pairs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    pos = [r for r in pairs if r.get("kind") == "positive_loo"]
    counts = {"denominator_from_controls": controls["positives"]["denominator_loo_success_ge2_templates"],
              "localized_in_pairs": int(sum(1 for r in pos if r.get("localized"))),
              "credible_and_localized_in_pairs": int(sum(1 for r in pos if r.get("credible") and r.get("localized"))),
              "credible_total_in_pairs": int(sum(1 for r in pos if r.get("credible")))}
    neg_counts = {}
    for kind, (den_exp, cred_exp) in W46_EXPECTED["negatives"].items():
        rows = [r for r in pairs if r.get("kind") == kind]
        neg_counts[kind] = {"n_in_pairs": len(rows),
                            "n_credible_in_pairs": int(sum(1 for r in rows if r.get("credible"))),
                            "expected_denominator": den_exp, "expected_credible": cred_exp}
    info["recomputed_counts"] = {**counts, "negatives": neg_counts}
    counts_ok = (counts["denominator_from_controls"] == W46_EXPECTED["positive_denominator"]
                 and counts["localized_in_pairs"] == W46_EXPECTED["localized"]
                 and counts["credible_and_localized_in_pairs"] == W46_EXPECTED["credible_and_localized"]
                 and counts["credible_total_in_pairs"] == W46_EXPECTED["credible_total"]
                 and all(v["n_in_pairs"] == v["expected_denominator"]
                         and v["n_credible_in_pairs"] == v["expected_credible"]
                         for v in neg_counts.values()))
    info["counts_ok"] = bool(counts_ok)
    if not counts_ok:
        info["problems"].append("W46 recomputed counts differ from frozen expected values")
    loc_frac = W46_EXPECTED["localized"] / W46_EXPECTED["positive_denominator"]
    cl_frac = W46_EXPECTED["credible_and_localized"] / W46_EXPECTED["positive_denominator"]
    info["reused_fractions"] = {
        "localized": loc_frac, "credible_and_localized": cl_frac,
        "discrimination_vs_shuffled": cl_frac - 0.0,
        "nonrepeat_negative_max_fraction": max(
            c / d for k, (d, c) in W46_EXPECTED["negatives"].items()
            if k != "negative_repeated_pattern")}
    info["reuse_ok"] = bool(sums_ok and code_ok and counts_ok)
    return info


def reused_gates(reuse):
    if not reuse.get("reuse_ok"):
        return {"w46_reuse_hash_verified": False}
    fr = reuse["reused_fractions"]
    return {
        "w46_reuse_hash_verified": True,
        "w46_unique_localized_ge_0.70": bool(fr["localized"] >= POSITIVE_MIN_FRACTION),
        "w46_credible_loc_ge_0.50": bool(fr["credible_and_localized"] >= CRED_LOC_MIN_FRACTION),
        "w46_nonrepeat_negatives_le_0.10": bool(fr["nonrepeat_negative_max_fraction"] <= NEGATIVE_MAX_FRACTION),
        "w46_discrimination_ge_0.30": bool(fr["discrimination_vs_shuffled"] >= DISCRIMINATION_MIN),
    }


# ---------------------------------------------------------------------------
# W46 plant footprint diagnosis (read-only geometry; matcher never run).
# ---------------------------------------------------------------------------

def diagnose_w46_plant():
    """Recompute the first 50 W46 repeated contexts' geometry only.

    Mirrors w46.run_controls context construction exactly (target
    order, observed reliable ids, LOO triangulation/refinement, plane
    from 16 neighbours).  For each context the warped footprint at
    the planted integer twin centre is compared with the planted
    axis-aligned 5x5 footprint.  W46 pair outcomes are read only to
    confirm the already-parent-verified winner locations.
    """
    t0 = time.perf_counter()
    model = w44.load_retained_model()
    lum_by_vid, _hashes = w44.load_luminance_images(model)
    targets = w46._target_entries(model, lum_by_vid)
    reliable_sorted = sorted(pid for pid, m in model["meta"].items() if m["reliable"])
    positions = np.array([model["points"][pid]["position"] for pid in reliable_sorted], dtype=float)
    contexts = []
    for vid in w46.TARGET_VIEWS:
        obs_ids = sorted({pid for pid in model["images"][vid]["observation_ids"]
                          if pid != 0 and model["meta"].get(pid, {}).get("reliable")})
        for pid in obs_ids:
            if len(contexts) >= w46.REPEATED_N:
                break
            heldout = model["obs_lookup"][vid][pid]
            src = w44.obs_entries_for_point(model, lum_by_vid, pid, exclude_view=vid)
            if len(src) < w46.MIN_VIEWS:
                continue
            init = w44.triangulate_dlt(src)
            if init is None:
                continue
            P_loo, ok_ref, _med = w44.refine_point(init, src)
            if not ok_ref:
                continue
            contexts.append((int(vid), int(pid), P_loo, src, heldout))
        if len(contexts) >= w46.REPEATED_N:
            break
    pairs = [json.loads(l) for l in (W46_ROOT / "controls_pairs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    repeated_by_key = {(int(r["point_id"]), int(r["target_view"])): r
                       for r in pairs if r.get("kind") == "negative_repeated_pattern"}
    positive_by_key = {(int(r["point_id"]), int(r["target_view"])): r
                       for r in pairs if r.get("kind") == "positive_loo" and r.get("heldout_uv")}
    offs = w45.patch_offsets(PATCH_RADIUS)
    records = []
    matched = 0
    for vid, pid, P_loo, src, heldout in contexts:
        hx, hy = int(round(float(heldout[0]))), int(round(float(heldout[1])))
        h, w = lum_by_vid[vid].shape
        dxp = hx + 6 if hx + 6 + 2 < w else hx - 6
        plant_centre = np.array([float(dxp), float(hy)])
        normal, _diag = w46._plane_for(P_loo, pid, positions, reliable_sorted, src)
        errs, in_footprint = [], 0
        n_valid_views = 0
        if normal is not None:
            for e in src:
                disp, disp_ok, _cm = w46.displacements_between(
                    e["cam"], e["uv"], targets[vid]["cam"], P_loo, normal, PATCH_RADIUS)
                if _cm is None or not bool(np.all(disp_ok)):
                    continue
                n_valid_views += 1
                sample_pos = plant_centre[None, :] + disp
                planted_pos = plant_centre[None, :] + offs
                errs.append(np.linalg.norm(sample_pos - planted_pos, axis=1))
                in_footprint += int(np.sum(
                    (sample_pos[:, 0] >= plant_centre[0] - 2) & (sample_pos[:, 0] <= plant_centre[0] + 2)
                    & (sample_pos[:, 1] >= plant_centre[1] - 2) & (sample_pos[:, 1] <= plant_centre[1] + 2)))
        err = np.concatenate(errs) if errs else np.array([])
        w46rec = repeated_by_key.get((pid, vid))
        pos_rec = positive_by_key.get((pid, vid))
        winner = (w46rec or {}).get("best_centre_subpixel")
        held = (pos_rec or {}).get("heldout_uv") or [float(heldout[0]), float(heldout[1])]
        if w46rec is not None:
            matched += 1
        rec = {"point_id": pid, "target_view": vid, "heldout_uv": [_f(held[0]), _f(held[1])],
               "plant_centre_int": [int(dxp), int(hy)], "n_valid_views": int(n_valid_views),
               "footprint_err_median_px": _f(np.median(err)) if err.size else None,
               "footprint_err_rms_px": _f(np.sqrt(np.mean(err ** 2))) if err.size else None,
               "footprint_err_max_px": _f(np.max(err)) if err.size else None,
               "fraction_samples_in_planted_footprint": _f(in_footprint / err.size) if err.size else None,
               "w46_credible": bool((w46rec or {}).get("credible")),
               "w46_winner": winner,
               "w46_uniqueness_margin": (w46rec or {}).get("uniqueness_margin"),
               "winner_dist_to_true_px": (_f(math.hypot(winner[0] - held[0], winner[1] - held[1]))
                                          if winner else None),
               "winner_dist_to_plant_px": (_f(math.hypot(winner[0] - dxp, winner[1] - hy))
                                           if winner else None)}
        records.append(rec)
    rms_vals = [r["footprint_err_rms_px"] for r in records if r["footprint_err_rms_px"] is not None]
    med_vals = [r["footprint_err_median_px"] for r in records if r["footprint_err_median_px"] is not None]
    cred = [r for r in records if r["w46_credible"]]
    n_rms_gt = int(sum(1 for v in rms_vals if v > PLANT_RMS_MIN_PX))
    median_rms = _f(np.median(rms_vals)) if rms_vals else None
    demonstrated = bool(matched == w46.REPEATED_N and len(records) == w46.REPEATED_N
                        and n_rms_gt >= PLANT_DEFECT_MIN_RECORDS
                        and median_rms is not None and median_rms > PLANT_RMS_MIN_PX)
    return {"schema": SCHEMA, "stage": "w46_plant_diagnosis_readonly",
            "note": ("Geometry only: LOO points/planes recomputed with frozen W46 "
                     "functions; the matcher was not run on the plant. W46 pair "
                     "outcomes are read read-only for winner-location confirmation."),
            "criterion": {"plant_rms_min_px": PLANT_RMS_MIN_PX,
                          "min_records_above": PLANT_DEFECT_MIN_RECORDS,
                          "of": w46.REPEATED_N},
            "n_contexts": len(records), "n_matched_w46_repeated_records": matched,
            "n_records_rms_gt_threshold": n_rms_gt,
            "median_of_per_record_rms_px": median_rms,
            "median_of_per_record_median_err_px": _f(np.median(med_vals)) if med_vals else None,
            "median_fraction_samples_in_planted_footprint": _f(
                np.median([r["fraction_samples_in_planted_footprint"] for r in records
                           if r["fraction_samples_in_planted_footprint"] is not None])) if records else None,
            "w46_repeated_credible_n": len(cred),
            "w46_credible_winner_within2_of_true_n": int(sum(
                1 for r in cred if r["winner_dist_to_true_px"] is not None and r["winner_dist_to_true_px"] <= 2.0)),
            "w46_credible_winner_within2_of_plant_n": int(sum(
                1 for r in cred if r["winner_dist_to_plant_px"] is not None and r["winner_dist_to_plant_px"] <= 2.0)),
            "defect_demonstrated": demonstrated,
            "records": records,
            "timings_s": {"total_s": time.perf_counter() - t0}}


# ---------------------------------------------------------------------------
# Preregistration (fail-closed; hashes checked before any scoring).
# ---------------------------------------------------------------------------

CODE_FILES = ["tools/w47_repeat_validity.py", "tools/w46_warped_correspondence.py",
              "tools/w45_corrected_correspondence.py", "tools/w44_guided_completion.py",
              "tools/w43_range_source_audit.py", "tests/tools/test_w47_repeat_validity.py"]


def _code_sha256():
    return {rel: _sha256(REPO / rel) for rel in CODE_FILES}


def _check_hashes(expected, what):
    for rel, exp in expected.items():
        p = REPO / rel
        if not p.exists() or _sha256(p) != exp:
            raise W47Refusal(f"{what} hash mismatch for {rel}; refused fail-closed")


def _prereg_payload():
    return {
        "schema": SCHEMA, "stage": "preregistration",
        "task": "W47 repeat-test validity: viewpoint-consistent repeated texture vs W46 axis-aligned plant",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "frozen_before": "any W47 matcher scoring of the new cohort or the blind pairs",
        "code_sha256": _code_sha256(),
        "matcher": "identical frozen W46 warped matcher (tools/w46_warped_correspondence.py, untouched)",
        "frozen_constants": {
            "patch_radius": PATCH_RADIUS, "search_radius_px": SEARCH_R,
            "exclusion_px": EXCLUSION_PX, "loc_tol_px": LOC_TOL_PX,
            "positive_min_fraction": POSITIVE_MIN_FRACTION,
            "credible_loc_min_fraction": CRED_LOC_MIN_FRACTION,
            "negative_max_fraction": NEGATIVE_MAX_FRACTION,
            "discrimination_min": DISCRIMINATION_MIN,
            "blind_min_fraction": BLIND_MIN_FRACTION,
            "cases_per_kind": CASES_PER_KIND, "shuffled_wrong_cases": SHUFFLED_CASES,
            "kinds": list(ALL_KINDS), "ambiguous_kinds": list(AMBIGUOUS_KINDS),
            "image_size": [W_IMG, H_IMG], "focal_px": FOCAL,
            "angle_offsets_deg": list(ANGLE_OFFSETS_DEG),
            "distortion_coeffs_when_on": list(DISTORTION_COEFFS),
            "phases": [list(p) for p in PHASES], "aim_offsets_px": [list(a) for a in AIM_OFFSETS_PX],
            "directions_e": [list(d) for d in DIRECTIONS_E],
            "brightness_gain_offset": [list(b) for b in BRIGHTNESS],
            "twin_target_px": TWIN_TARGET_PX, "tex_dx_world": TEX_DX,
            "footprint_median_max_px": FOOTPRINT_MEDIAN_MAX_PX,
            "footprint_max_max_px": FOOTPRINT_MAX_MAX_PX,
            "twin_distance_px_range": [TWIN_DIST_MIN_PX, TWIN_DIST_MAX_PX],
            "texture_exact_max_diff": TEXTURE_EXACT_MAX_DIFF,
            "texture_unique_rms_min": TEXTURE_UNIQUE_RMS_MIN,
            "distractor_rms_range": [DISTRACTOR_RMS_MIN, DISTRACTOR_RMS_MAX],
            "distractor_corr_max": DISTRACTOR_CORR_MAX,
            "template_std_min": TEMPLATE_STD_MIN,
            "plant_rms_min_px": PLANT_RMS_MIN_PX,
            "plant_defect_min_records": PLANT_DEFECT_MIN_RECORDS,
            "seed": SEED,
        },
        "controls_stage1": {
            "reuse": "hash-verified W46 controls read-only (no rescoring)",
            "plant_diagnosis": "geometry-only read-only; defect criterion frozen above",
            "new_cohort": "one frozen scoring run; prerequisite phase for all cases precedes scoring; any prerequisite failure stops the run with no scoring",
            "gates": ("unique localized>=0.70 AND unique credible+localized>=0.50 AND "
                      "each ambiguous repeat kind credible<=0.10 AND distractor false "
                      "accepts<=0.10 AND unique false accepts<=0.10 AND shuffled-wrong "
                      "credible<=0.10 AND synthetic discrimination>=0.30 AND all reused "
                      "W46 gates AND plant defect demonstrated"),
        },
        "blind_stage2": {
            "condition": "only if plant defect demonstrated AND controls pass",
            "separate_preregistration": "BLIND_PREREGISTRATION.json written after controls, before blind scoring",
            "pairs": "all eligible W36 RGB+solved pairs (expected 14556), identical W46 matcher, no truth/subset knowledge during scoring",
            "endpoint": "W43-subset credible fraction >=0.50 (labelled post hoc only)",
            "also_reported": "all-eligible credible fraction, unchanged q05+margin bounds movement, visibility-stratified credible fractions",
        },
        "forbidden": ["matcher/threshold/gate changes", "case selection by cost or outcome",
                      "retries or tuning after the frozen run", "W5/real/reserved inputs",
                      "GPU, downloads, installs, deletes, commits, pushes"],
    }


def write_preregistration(out_dir):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "PREREGISTRATION.json"
    if path.exists():
        raise W47Refusal("PREREGISTRATION.json already exists; refusing to overwrite a freeze")
    payload = _prereg_payload()
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def check_preregistration(out_dir):
    path = Path(out_dir) / "PREREGISTRATION.json"
    if not path.exists():
        raise W47Refusal("PREREGISTRATION.json missing; scoring refused fail-closed")
    prereg = json.loads(path.read_text(encoding="utf-8"))
    _check_hashes(prereg["code_sha256"], "frozen-code")
    return prereg


def _write_sums(out_dir, names):
    lines = []
    for name in names:
        p = Path(out_dir) / name
        if p.exists():
            lines.append(f"{_sha256(p)} *{name}")
    (Path(out_dir) / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Stage 1: controls.
# ---------------------------------------------------------------------------

def run_controls(out_dir):
    t_start = time.perf_counter(); timings = {}
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    check_preregistration(out_dir)
    reuse = verify_reuse(); timings["reuse_verify_s"] = time.perf_counter() - t_start
    gates = dict(reused_gates(reuse))
    (out_dir / "reuse_verification.json").write_text(
        json.dumps(reuse, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    base_result = {"schema": SCHEMA, "stage": "controls",
                   "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   "reused_w46": reuse, "gates": gates}
    if not reuse.get("reuse_ok"):
        result = {**base_result, "controls_pass": False, "blind_eligible": False,
                  "verdict": "PREREQUISITE_FAIL_INCONCLUSIVE",
                  "decision": "inconclusive_reuse_verification_failed",
                  "timings_s": {**timings, "total_s": time.perf_counter() - t_start}}
        (out_dir / "controls.json").write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
        (out_dir / "controls_pairs.jsonl").write_text("", encoding="utf-8")
        _write_controls_report(result, out_dir)
        _write_sums(out_dir, ["PREREGISTRATION.json", "reuse_verification.json", "controls.json",
                              "controls_pairs.jsonl", "plant_diagnosis.json", "REPORT.md"])
        return result
    plant = diagnose_w46_plant(); timings["plant_diagnosis_s"] = time.perf_counter() - t_start
    (out_dir / "plant_diagnosis.json").write_text(
        json.dumps(plant, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    base_result["plant_diagnosis_summary"] = {k: plant[k] for k in
        ("n_contexts", "n_matched_w46_repeated_records", "n_records_rms_gt_threshold",
         "median_of_per_record_rms_px", "median_of_per_record_median_err_px",
         "median_fraction_samples_in_planted_footprint", "w46_repeated_credible_n",
         "w46_credible_winner_within2_of_true_n", "w46_credible_winner_within2_of_plant_n",
         "defect_demonstrated")}
    gates["w46_plant_defect_demonstrated"] = bool(plant["defect_demonstrated"])
    base_result["gates"] = gates
    if not plant["defect_demonstrated"]:
        result = {**base_result, "controls_pass": False, "blind_eligible": False,
                  "verdict": "PREREQUISITE_FAIL_INCONCLUSIVE",
                  "decision": "inconclusive_plant_defect_not_demonstrated",
                  "timings_s": {**timings, "total_s": time.perf_counter() - t_start}}
        (out_dir / "controls.json").write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
        (out_dir / "controls_pairs.jsonl").write_text("", encoding="utf-8")
        _write_controls_report(result, out_dir)
        _write_sums(out_dir, ["PREREGISTRATION.json", "reuse_verification.json", "controls.json",
                              "controls_pairs.jsonl", "plant_diagnosis.json", "REPORT.md"])
        return result
    # Phase A: prerequisites for every frozen case, before any scoring.
    t_a = time.perf_counter()
    failures, prereq_metrics = [], {}
    plan = [(kind, i) for kind in KINDS for i in range(CASES_PER_KIND)]
    plan += [("shuffled_wrong", i) for i in range(SHUFFLED_CASES)]
    for kind, idx in plan:
        ok, metrics, reasons = case_prerequisites(build_case(idx, kind))
        prereq_metrics[f"{kind}:{idx}"] = metrics
        if not ok:
            failures.append({"kind": kind, "case_index": idx, "reasons": reasons})
    timings["prerequisite_phase_s"] = time.perf_counter() - t_a
    if failures:
        result = {**base_result, "controls_pass": False, "blind_eligible": False,
                  "verdict": "PREREQUISITE_FAIL_INCONCLUSIVE",
                  "decision": "inconclusive_fixture_prerequisite_failed",
                  "prerequisite_failures": failures[:50],
                  "n_prerequisite_failures": len(failures),
                  "n_prerequisite_cases": len(plan),
                  "timings_s": {**timings, "total_s": time.perf_counter() - t_start}}
        (out_dir / "controls.json").write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
        (out_dir / "controls_pairs.jsonl").write_text("", encoding="utf-8")
        _write_controls_report(result, out_dir)
        _write_sums(out_dir, ["PREREGISTRATION.json", "reuse_verification.json", "controls.json",
                              "controls_pairs.jsonl", "plant_diagnosis.json", "REPORT.md"])
        return result
    # Phase B: the single frozen scoring run.
    t_b = time.perf_counter()
    records = []
    for n_done, (kind, idx) in enumerate(plan):
        case = build_case(idx, kind)
        rec = score_case(case, prereq_metrics[f"{kind}:{idx}"])
        records.append(rec)
        if (n_done + 1) % 100 == 0:
            print(f"W47 controls scored {n_done + 1}/{len(plan)}", flush=True)
    timings["scoring_s"] = time.perf_counter() - t_b
    summary = summarise_records(records)
    gates.update(synthetic_gates(summary))
    controls_pass = bool(all(gates.values()))
    result = {**base_result, "gates": gates, "synthetic_summary": summary,
              "controls_pass": controls_pass,
              "blind_eligible": controls_pass,
              "verdict": "CONTROLS_PASS" if controls_pass else "CONTROLS_FAIL_INCONCLUSIVE",
              "decision": ("blind_eligible" if controls_pass else "inconclusive"),
              "n_scored": len(records),
              "timings_s": {**timings, "total_s": time.perf_counter() - t_start}}
    (out_dir / "controls.json").write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    with (out_dir / "controls_pairs.jsonl").open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, sort_keys=True, allow_nan=False) + "\n")
    _write_controls_report(result, out_dir)
    _write_sums(out_dir, ["PREREGISTRATION.json", "reuse_verification.json", "controls.json",
                          "controls_pairs.jsonl", "plant_diagnosis.json", "REPORT.md"])
    return result


def _write_controls_report(result, out_dir):
    lines = ["# W47 repeat validity — stage-1 controls report (generated)", "",
             f"Verdict: **{result.get('verdict')}** (controls_pass={result.get('controls_pass')}).", "",
             "## Gates"]
    for k, v in sorted((result.get("gates") or {}).items()):
        lines.append(f"- {k}: {v}")
    summ = result.get("synthetic_summary") or {}
    if summ:
        lines += ["", "## Synthetic cohort"]
        for kind, s in sorted(summ.items()):
            lines.append(f"- {kind}: credible_any {s['credible_any']['n']}/{s['credible_any']['denominator']}"
                         f"={s['credible_any']['fraction']}, credible_true={s['credible_true']['n']},"
                         f" credible_twin={s['credible_twin']['n']}, localized={s['localized_true']['n']}")
    plant = result.get("plant_diagnosis_summary") or {}
    if plant:
        lines += ["", "## W46 plant diagnosis (read-only)", f"- {plant}"]
    lines += ["", f"Timings (s): {result.get('timings_s')}", ""]
    (Path(out_dir) / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Fixture audit (pre-freeze development mode; never scores the matcher).
# ---------------------------------------------------------------------------

def run_fixture_audit(out_dir):
    t0 = time.perf_counter()
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    failures, worst = [], {"footprint_median": 0.0, "footprint_max": 0.0}
    twin_dists, unique_rms, distractor_rms = [], [], []
    plan = [(kind, i) for kind in KINDS for i in range(CASES_PER_KIND)]
    plan += [("shuffled_wrong", i) for i in range(SHUFFLED_CASES)]
    for kind, idx in plan:
        ok, metrics, reasons = case_prerequisites(build_case(idx, kind))
        if metrics.get("footprint_err_median_px") is not None:
            worst["footprint_median"] = max(worst["footprint_median"], metrics["footprint_err_median_px"])
            worst["footprint_max"] = max(worst["footprint_max"], metrics["footprint_err_max_px"])
        twin_dists.append(metrics.get("twin_distance_px"))
        if kind == "unique":
            unique_rms.append(metrics.get("texture_rms_diff"))
        if kind == "distractor_close":
            distractor_rms.append(metrics.get("texture_rms_diff"))
        if not ok:
            failures.append({"kind": kind, "case_index": idx, "reasons": reasons, "metrics": metrics})
    plant = diagnose_w46_plant()
    result = {"schema": SCHEMA, "stage": "fixture_audit_prefix_no_matcher_scoring",
              "n_cases": len(plan), "n_prerequisite_failures": len(failures),
              "failures_sample": failures[:20], "worst_footprint": worst,
              "twin_distance_px_range": [_f(min(v for v in twin_dists if v is not None)),
                                        _f(max(v for v in twin_dists if v is not None))],
              "unique_texture_rms_range": [_f(min(unique_rms)), _f(max(unique_rms))],
              "distractor_texture_rms_range": [_f(min(distractor_rms)), _f(max(distractor_rms))],
              "plant_summary": {k: plant[k] for k in
                  ("n_contexts", "n_records_rms_gt_threshold", "median_of_per_record_rms_px",
                   "median_of_per_record_median_err_px", "median_fraction_samples_in_planted_footprint",
                   "w46_credible_winner_within2_of_true_n", "w46_credible_winner_within2_of_plant_n",
                   "defect_demonstrated")},
              "plant_records": plant["records"],
              "timings_s": {"total_s": time.perf_counter() - t0}}
    (out_dir / "fixture_audit.json").write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return result


# ---------------------------------------------------------------------------
# Stage 2: separately preregistered blind pass (identical W46 matcher).
# ---------------------------------------------------------------------------

def write_blind_preregistration(out_dir):
    out_dir = Path(out_dir)
    check_preregistration(out_dir)
    controls_path = out_dir / "controls.json"
    if not controls_path.exists():
        raise W47Refusal("controls.json missing; blind preregistration refused")
    controls = json.loads(controls_path.read_text(encoding="utf-8"))
    if not controls.get("controls_pass") or not controls.get("blind_eligible"):
        raise W47Refusal("controls did not pass; blind refused fail-closed")
    path = out_dir / "BLIND_PREREGISTRATION.json"
    if path.exists():
        raise W47Refusal("BLIND_PREREGISTRATION.json already exists; refusing overwrite")
    payload = {"schema": SCHEMA, "stage": "blind_preregistration",
               "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "code_sha256": _code_sha256(),
               "controls_json_sha256": _sha256(controls_path),
               "controls_verdict": controls.get("verdict"),
               "endpoint": {"primary": "W43-subset credible fraction (labelled post hoc only)",
                            "threshold": BLIND_MIN_FRACTION},
               "pairs": "all eligible W36 RGB+solved pairs; identical W46 matcher; no truth/subset knowledge during scoring",
               "expected_eligible": EXPECTED_ELIGIBLE,
               "expected_subset_pairs": EXPECTED_SUBSET_PAIRS,
               "bounds": "unchanged q05+margin via w44.bounds_movement, computed in memory"}
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def check_blind_preregistration(out_dir):
    out_dir = Path(out_dir)
    check_preregistration(out_dir)
    path = out_dir / "BLIND_PREREGISTRATION.json"
    if not path.exists():
        raise W47Refusal("BLIND_PREREGISTRATION.json missing; blind refused fail-closed")
    payload = json.loads(path.read_text(encoding="utf-8"))
    _check_hashes(payload["code_sha256"], "blind-frozen-code")
    if _sha256(out_dir / "controls.json") != payload.get("controls_json_sha256"):
        raise W47Refusal("controls.json changed since blind preregistration; blind refused")
    return payload


def run_blind(out_dir):
    t_start = time.perf_counter(); timings = {}
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    check_blind_preregistration(out_dir)
    controls = json.loads((out_dir / "controls.json").read_text(encoding="utf-8"))
    if not controls.get("controls_pass"):
        result = {"schema": SCHEMA, "stage": "blind", "verdict": "CONTROLS_FAIL_INCONCLUSIVE",
                  "decision": "inconclusive",
                  "note": "Controls did not pass; blind pairs were not scored.",
                  "timings_s": {"total_s": time.perf_counter() - t_start}}
        (out_dir / "audit.json").write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
        return result
    model = w44.load_retained_model()
    lum_by_vid, image_hashes = w44.load_luminance_images(model)
    timings["load_s"] = time.perf_counter() - t_start
    target_entries = w46._target_entries(model, lum_by_vid)
    reliable_sorted = sorted(pid for pid, m in model["meta"].items() if m["reliable"])
    reliable_positions = np.array([model["points"][pid]["position"] for pid in reliable_sorted], dtype=float)
    eligible = w44.enumerate_eligible(model)
    timings["enumerate_s"] = time.perf_counter() - t_start
    # Scoring loop: no truth, dense-visibility or W43-subset knowledge here.
    t_loop = time.perf_counter(); records = []
    for n_done, (pid, vid) in enumerate(eligible):
        P = np.array(model["points"][pid]["position"], dtype=float)
        src = w44.obs_entries_for_point(model, lum_by_vid, pid)
        normal, plane_diag = w46._plane_for(P, pid, reliable_positions, reliable_sorted, src)
        rec = w46.evaluate_pair_warped(P, target_entries[vid], src, normal,
                                       plane_diag=plane_diag, point_id=pid)
        rec["kind"] = "eligible"
        records.append(rec)
        if (n_done + 1) % 2000 == 0:
            print(f"W47 blind scored {n_done + 1}/{len(eligible)}", flush=True)
    timings["eligible_loop_s"] = time.perf_counter() - t_loop
    # Post hoc labelling only, after every eligible pair has been scored.
    subset, per_pixel, subset_parity = w44.label_w43_subset(model)
    subset_parity_ok = bool(subset_parity["n_excluded"] == 209
                            and subset_parity["n_pixels_ge3_reliable_supporters"] == 178
                            and len(subset) == EXPECTED_SUBSET_PAIRS
                            and len(eligible) == EXPECTED_ELIGIBLE
                            and subset.issubset(set(eligible)))
    by_key = {(int(r["point_id"]), int(r["target_view"])): r for r in records}
    sub_rows = [by_key[k] for k in sorted(subset) if k in by_key]
    dense_maps = {vid: w44.load_refined_depths(vid) for vid in w46.TARGET_VIEWS}
    for rec in records:
        vid = int(rec["target_view"]); dm, vm = dense_maps[vid]
        rec["visibility_dense"] = (w44.visibility_class(rec["pred_u"], rec["pred_v"], rec["pred_z"], dm, vm, model["tol_z"])
                                   if rec.get("pred_u") is not None else "no_dense_valid")
    def cred_frac(rows):
        n = int(sum(1 for r in rows if r.get("credible")))
        return {"n_credible": n, "denominator": len(rows), "fraction": (n / len(rows) if rows else None)}
    f_subset = cred_frac(sub_rows)
    visibility_frac = {cls: cred_frac([r for r in sub_rows if r.get("visibility_dense") == cls])
                       for cls in ("front_occluder", "at_surface", "behind_dense", "no_dense_valid")}
    def depths(rows, field):
        out = {}
        for vid in w46.TARGET_VIEWS:
            vals = []
            for r in rows:
                if int(r["target_view"]) != vid or not r.get("credible"):
                    continue
                v = (r.get("geometric") or {}).get("target_z_refined") if field == "geom" else r.get("pred_z")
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
    cred_keys = {(int(r["point_id"]), int(r["target_view"])) for r in sub_rows if r.get("credible")}
    pix_covered = sum(1 for pp in per_pixel
                      if any((pid, pp["view"]) in cred_keys for pid in pp["supporter_ids"]))
    f_primary = f_subset["fraction"]
    if not subset_parity_ok:
        decision, verdict = "unresolved_parity_fail_closed", "PARITY_FAIL_CLOSED"
    elif f_primary is not None and f_primary >= BLIND_MIN_FRACTION:
        decision, verdict = "supports_follow_on", "BLIND_COMPLETE"
    else:
        decision, verdict = "inconclusive", "BLIND_COMPLETE"
    result = {"schema": SCHEMA, "stage": "blind",
              "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "inputs": {"align_dir": str(w44.ALIGN_DIR), "images_dir": str(w44.IMAGES_DIR)},
              "image_sha256": {str(k): v for k, v in sorted(image_hashes.items())},
              "controls_pass": True, "n_eligible_pairs": len(eligible),
              "subset_parity": {**subset_parity, "ok": bool(subset_parity_ok),
                                "eligible_expected": EXPECTED_ELIGIBLE},
              "summary": {
                  "decision": decision,
                  "primary_fraction_w43_subset": f_subset,
                  "w43_subset_unique_pairs": len(sub_rows),
                  "eligible_all_credible": cred_frac(records),
                  "per_view_w43_subset": {str(v): cred_frac([r for r in sub_rows if int(r["target_view"]) == v])
                                          for v in w46.TARGET_VIEWS},
                  "per_view_all_eligible": {str(v): cred_frac([r for r in records if int(r["target_view"]) == v])
                                            for v in w46.TARGET_VIEWS},
                  "pixel_weighted_coverage_209": w44.frac_entry(pix_covered, len(per_pixel)),
                  "visibility_stratified_w43_subset": visibility_frac,
                  "visibility_note": ("credible fractions stratified by dense-visibility class; "
                                      "the primary endpoint is unchanged and unstratified"),
                  "failure_categories_w43_subset": dict(sorted(collections.Counter(
                      r.get("failure_category") for r in sub_rows).items(), key=lambda kv: str(kv[0]))),
                  "failure_categories_all_eligible": dict(sorted(collections.Counter(
                      r.get("failure_category") for r in records).items(), key=lambda kv: str(kv[0]))),
                  "bounds_movement": bounds,
                  "decision_inputs": {"f_primary": f_primary, "blind_min_fraction": BLIND_MIN_FRACTION},
              },
              "verdict": verdict, "decision": decision, "records_path": "pairs.jsonl",
              "timings_s": {**timings, "total_s": time.perf_counter() - t_start}}
    (out_dir / "audit.json").write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    with (out_dir / "pairs.jsonl").open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, sort_keys=True, allow_nan=False) + "\n")
    _write_sums(out_dir, ["PREREGISTRATION.json", "BLIND_PREREGISTRATION.json", "reuse_verification.json",
                          "controls.json", "controls_pairs.jsonl", "plant_diagnosis.json",
                          "REPORT.md", "audit.json", "pairs.jsonl"])
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("audit-fixture", "preregister", "controls",
                                       "blind-preregister", "blind"), required=True)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    try:
        if args.mode == "audit-fixture":
            res = run_fixture_audit(args.out)
            print(json.dumps({k: res[k] for k in ("n_cases", "n_prerequisite_failures",
                                                  "worst_footprint", "twin_distance_px_range",
                                                  "unique_texture_rms_range",
                                                  "distractor_texture_rms_range", "plant_summary")},
                             indent=2, sort_keys=True))
            print(f"wall_s={time.perf_counter() - t0:.1f}")
            return 0
        if args.mode == "preregister":
            write_preregistration(args.out)
            print(f"preregistered {args.out}/PREREGISTRATION.json wall_s={time.perf_counter() - t0:.1f}")
            return 0
        if args.mode == "blind-preregister":
            write_blind_preregistration(args.out)
            print(f"blind-preregistered wall_s={time.perf_counter() - t0:.1f}")
            return 0
        if args.mode == "controls":
            res = run_controls(args.out)
            print(json.dumps({"verdict": res.get("verdict"), "controls_pass": res.get("controls_pass"),
                              "gates": res.get("gates"),
                              "synthetic": {k: (v["credible_any"], v["credible_and_localized"])
                                            for k, v in (res.get("synthetic_summary") or {}).items()},
                              "wall_s": time.perf_counter() - t0}, indent=2, sort_keys=True))
            return 0 if res.get("controls_pass") else 3
        res = run_blind(args.out)
        print(json.dumps({"verdict": res.get("verdict"), "decision": res.get("decision"),
                          "primary": (res.get("summary") or {}).get("primary_fraction_w43_subset"),
                          "wall_s": time.perf_counter() - t0}, indent=2, sort_keys=True))
        return 0 if res.get("verdict") == "BLIND_COMPLETE" else 2
    except W47Refusal as exc:
        print(f"W47 REFUSED: {exc} wall_s={time.perf_counter() - t0:.1f}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
