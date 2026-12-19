#!/usr/bin/env python3
"""W43 evaluation-only range-source audit (frozen method, see PREREGISTRATION).

Question: for the W37 traced primaries whose exact truth depth lies outside
the stored per-view AMDP search range (209 pixels, all below minDepth), does
the actual production RGB-derived sparse model contain credible local support
at the missing depth that the range derivation discards, or is that support
absent / merely projected / thin / unreliable?

Method (frozen before any retained per-pixel processing):
  * Production range path for the retained W36 run is the simple
    sparse-quantile path (dense manifest stages say "from sparse-quantiles",
    no robust range_plan fingerprint, no depth-range.json):
    resolveDepthRange -> depthRangeFromPoints(camera, points) with defaults
    low=0.05, high=0.95, margin=0.10 (src/geometry/sweep.cpp/.h,
    src/app/dense_common.h, src/app/surface_stage.cpp).
  * Collection per reference view: iterate that image's points2D in file
    order, skip point3DId==0 (COLMAP -1), skip ids missing from points3D,
    keep the 3D point (duplicates preserved, exactly as production);
    depthRangeFromPoints then keeps finite points whose distorted
    projection is valid (camera z > 1e-6) and in-image
    (0 <= u <= width-1, 0 <= v <= height-1), and stores camera z.
  * Parity gate (fail closed): recomputed [min,max] must match every stored
    AMDP header (legacy and candidate arms), the manifest stage detail and
    the W37 audit ranges, and AMDP R/t/params must match images.txt /
    cameras.txt (with the production cx-0.5 import) for every traced view.
    Any mismatch -> verdict PARITY_FAIL_CLOSED, no attribution reported.
  * Labels (truth_z, exact/winner costs) are evaluation-only, read from the
    retained W37 audit.json post hoc; they never enter the recomputed range.
  * Support features per traced pixel (truth_z in native units):
    at-truth-depth tolerance tol_z = 2 * voxel_native (voxel_native from the
    retained dense voxel.json; the existing frozen agreement scale).
    Local = Euclidean <= 16 px in projected pixels (sensitivity radii 8/32
    also reported descriptively). Reliable sparse point (frozen convention,
    not fitted to retained pixels): track length >= 3 observations,
    max parallax angle at the point >= 5 degrees over its track cameras
    (short-baseline/revisit-only tracks fail this), and points3D error
    <= 1.0 px.
  * Excluded-pixel attribution (priority order):
      quantile_trimmed_reliable_local   (>=3 reliable observed local points
                                          at truth depth with z < minDepth)
      projected_not_observed_reliable_local (>=3 reliable model points
                                          projecting local/at-truth but NOT
                                          observed in this view, hence never
                                          collected by production)
      global_reliable_not_local         (>=3 reliable observed points at
                                          truth depth anywhere in the view)
      thin_or_unreliable_local_only     (>=1 observed local at-truth point)
      thin_or_unreliable_global_only    (>=1 observed global at-truth point)
      absent_support                    (none)
  * Alignment sensitivity: truth_z scaled by 0.995 / 1.005 (and range-status
    flips at 0.99 / 1.01) -- roughly +/-1.7 mm / +/-3.3 mm at the rig depth,
    bracketing the W36 centre RMS (~3.3 mm is the 1% scale).
  * Decision rule (frozen): let Q = fraction of the 209 in
    quantile_trimmed_reliable_local, E = fraction of those where the exact
    truth beats the W37 winner, U = fraction in {projected_not_observed_*,
    thin_or_unreliable_*, absent_support}.
      range_policy     if Q >= 0.50 and E >= 0.50
      upstream_tracking if U >= 0.50
      unresolved       otherwise (incl. >25% category flips at +/-0.5% scale)

No reconstruction rerun, no rescoring, no tuning. Retained inputs are read
only. New files only; outputs go to the W43 storage directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import struct
import sys
import time
from pathlib import Path

import numpy as np

SCHEMA = "arcmesh-w43-range-source-v1"
MINIMUM_CAMERA_DEPTH = 1e-6
LOW_Q = 0.05
HIGH_Q = 0.95
MARGIN = 0.10
LOCAL_RADIUS_PX = 16.0
SENSITIVITY_RADII_PX = (8.0, 32.0)
RELIABLE_MIN_TRACK = 3
RELIABLE_MIN_PARALLAX_DEG = 5.0
RELIABLE_MAX_ERROR_PX = 1.0
RANGE_TOL_HDR_ABS = 2e-6      # recomputed vs AMDP header / W37 audit (doubles)
RANGE_TOL_MANIFEST_ABS = 2e-6  # manifest prints ~9 significant digits
POSE_TOL_ABS = 1e-7
PARAM_TOL_ABS = 1e-9

W36_ROOT = Path("D:/ARCMesh/W36-signed-residuals-20261212")
W37_ROOT = Path("D:/ARCMesh/W37-selected-pixel-20261212")
ALIGN_DIR = W36_ROOT / "runs/positive-thin-gap-small-part-32/native/align"
DENSE_LEGACY = W36_ROOT / "runs/positive-thin-gap-small-part-32/legacy/native/dense"
DENSE_CANDIDATE = W36_ROOT / "runs/positive-thin-gap-small-part-32/candidate/native/dense"
DEFAULT_OUT = Path("D:/ARCMesh/W43-range-source-20261212")


class W43Refusal(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def quantile_linear(sorted_vals: np.ndarray, q: float) -> float:
    """Production quantile (sweep.cpp): position q*(n-1), linear interp."""
    n = len(sorted_vals)
    if n == 0:
        raise ValueError("quantile of empty array")
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    frac = pos - lo
    hi = min(lo + 1, n - 1)
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def production_range(depths) -> dict:
    """Mirror of depthRangeFromPoints defaults (5/95 quantiles + 10% margin)."""
    vals = np.sort(np.asarray([float(d) for d in depths], dtype=float))
    if vals.size == 0:
        return {"min_depth": 0.0, "max_depth": 0.0, "q05": 0.0, "q95": 0.0,
                "sample_count": 0}
    low = quantile_linear(vals, LOW_Q)
    high = quantile_linear(vals, HIGH_Q)
    span = high - low
    return {
        "min_depth": float(max(low - MARGIN * span, MINIMUM_CAMERA_DEPTH)),
        "max_depth": float(high + MARGIN * span),
        "q05": float(low),
        "q95": float(high),
        "sample_count": int(vals.size),
    }


def project_point(params9, R, t, P, width: int, height: int):
    """Mirror of camera.cpp project + inImage. Returns (u, v, z, valid, in_image)."""
    fx, fy, cx, cy, k1, k2, p1, p2, k3 = (float(x) for x in params9)
    Rm = np.asarray(R, dtype=float)
    Xc = Rm @ np.asarray(P, dtype=float) + np.asarray(t, dtype=float)
    if not np.all(np.isfinite(Xc)) or Xc[2] <= MINIMUM_CAMERA_DEPTH:
        return (math.nan, math.nan, float(Xc[2]), False, False)
    x = Xc[0] / Xc[2]
    y = Xc[1] / Xc[2]
    r2 = x * x + y * y
    radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    u = fx * xd + cx
    v = fy * yd + cy
    valid = math.isfinite(u) and math.isfinite(v) and math.isfinite(float(Xc[2]))
    in_image = bool(valid and 0.0 <= u <= (width - 1) and 0.0 <= v <= (height - 1))
    return (float(u), float(v), float(Xc[2]), bool(valid), in_image)


def collect_view_depths(points_by_id: dict, observation_ids, params9, R, t,
                        width: int, height: int):
    """Exact production collection for one reference view.

    observation_ids: points2D point3DId sequence in file order (0 == COLMAP -1).
    Returns (entries, counts). entries preserve duplicates and observation
    order; each entry is a dict with point_id/u/v/z. counts tallies the
    production filters (track-id, missing point, non-finite, behind camera,
    out of image). This mirrors resolveDepthRange + depthRangeFromPoints.
    """
    entries = []
    counts = {"observations": len(observation_ids), "skipped_zero_id": 0,
              "skipped_missing_point": 0, "skipped_nonfinite_point": 0,
              "skipped_invalid_projection": 0, "skipped_out_of_image": 0,
              "collected": 0}
    for pid in observation_ids:
        if pid == 0:
            counts["skipped_zero_id"] += 1
            continue
        pt = points_by_id.get(int(pid))
        if pt is None:
            counts["skipped_missing_point"] += 1
            continue
        pos = pt["position"]
        if not all(math.isfinite(c) for c in pos):
            counts["skipped_nonfinite_point"] += 1
            continue
        u, v, z, valid, in_image = project_point(params9, R, t, pos, width, height)
        if not valid:
            counts["skipped_invalid_projection"] += 1
            continue
        if not in_image:
            counts["skipped_out_of_image"] += 1
            continue
        entries.append({"point_id": int(pid), "u": u, "v": v, "z": z})
        counts["collected"] += 1
    return entries, counts


def is_reliable(track_len: int, parallax_deg: float, error_px: float) -> bool:
    return (track_len >= RELIABLE_MIN_TRACK
            and math.isfinite(parallax_deg) and parallax_deg >= RELIABLE_MIN_PARALLAX_DEG
            and math.isfinite(error_px) and error_px <= RELIABLE_MAX_ERROR_PX)


def parallax_deg(point, centres) -> float:
    """Max angle (deg) subtended at `point` by pairs of track camera centres."""
    p = np.asarray(point, dtype=float)
    vecs = []
    for c in centres:
        vec = np.asarray(c, dtype=float) - p
        n = float(np.linalg.norm(vec))
        if n > 0 and math.isfinite(n):
            vecs.append(vec / n)
    best = 0.0
    for i in range(len(vecs)):
        for j in range(i + 1, len(vecs)):
            cosang = float(np.clip(vecs[i] @ vecs[j], -1.0, 1.0))
            best = max(best, math.degrees(math.acos(cosang)))
    return float(best)


def camera_centre(R, t) -> np.ndarray:
    Rm = np.asarray(R, dtype=float)
    return -Rm.T @ np.asarray(t, dtype=float)


def attribute_excluded(counts: dict, truth_z: float, min_depth: float) -> str:
    """Frozen priority-order attribution for an out-of-range (below) pixel."""
    if truth_z >= min_depth:
        return "in_range"
    if counts["n_reliable_local_below_min"] >= 3:
        return "quantile_trimmed_reliable_local"
    if counts["n_reliable_proj_notobs_local"] >= 3:
        return "projected_not_observed_reliable_local"
    if counts["n_reliable_global_at_truth"] >= 3:
        return "global_reliable_not_local"
    if counts["n_local_obs_at_truth"] >= 1:
        return "thin_or_unreliable_local_only"
    if counts["n_global_obs_at_truth"] >= 1:
        return "thin_or_unreliable_global_only"
    return "absent_support"


def _arrays(entries):
    if not entries:
        return (np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0, bool),
                np.zeros(0), np.zeros(0), np.zeros(0))
    u = np.array([e["u"] for e in entries], dtype=float)
    v = np.array([e["v"] for e in entries], dtype=float)
    z = np.array([e["z"] for e in entries], dtype=float)
    rel = np.array([bool(e["reliable"]) for e in entries], dtype=bool)
    par = np.array([e["parallax_deg"] for e in entries], dtype=float)
    err = np.array([e["error_px"] for e in entries], dtype=float)
    trk = np.array([e["track_len"] for e in entries], dtype=float)
    return u, v, z, rel, par, err, trk


def support_counts(obs_arrays, proj_notobs_arrays, col: float, row: float,
                   truth_z: float, min_depth: float, tol_z: float,
                   radius_px: float) -> dict:
    """Counts of observed / projected-not-observed sparse support at truth."""
    u, v, z, rel, par, _err, _trk = obs_arrays
    at_truth = np.abs(z - truth_z) <= tol_z if z.size else np.zeros(0, bool)
    local = (np.hypot(u - col, v - row) <= radius_px) if z.size else np.zeros(0, bool)
    loc_at = local & at_truth
    out = {
        "n_local_obs_at_truth": int(loc_at.sum()),
        "n_reliable_local_at_truth": int((loc_at & rel).sum()),
        "n_reliable_local_below_min": int((loc_at & rel & (z < min_depth)).sum()),
        "n_global_obs_at_truth": int(at_truth.sum()),
        "n_reliable_global_at_truth": int((at_truth & rel).sum()),
        "local_obs_at_truth_all_short_baseline": bool(
            loc_at.any() and np.all(par[loc_at] < RELIABLE_MIN_PARALLAX_DEG)),
        "nearest_local_at_truth_dist_px": (
            float(np.hypot(u[at_truth] - col, v[at_truth] - row).min())
            if at_truth.any() else None),
        "median_parallax_local_at_truth": (
            float(np.median(par[loc_at])) if loc_at.any() else None),
    }
    pu, pv, pz, prel, _ppar, _perr, _ptrk = proj_notobs_arrays
    if pz.size:
        p_at = np.abs(pz - truth_z) <= tol_z
        p_loc = np.hypot(pu - col, pv - row) <= radius_px
        ploc_at = p_loc & p_at
        out["n_proj_notobs_local_at_truth"] = int(ploc_at.sum())
        out["n_reliable_proj_notobs_local"] = int((ploc_at & prel).sum())
    else:
        out["n_proj_notobs_local_at_truth"] = 0
        out["n_reliable_proj_notobs_local"] = 0
    return out


# ---------------------------------------------------------------------------
# Retained-model parsing (COLMAP text, production conventions)
# ---------------------------------------------------------------------------

def quaternion_to_rotation(qw, qx, qy, qz):
    """Mirror of production quaternionToRotation (src/colmap/model.cpp)."""
    norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    qw, qx, qy, qz = qw / norm, qx / norm, qy / norm, qz / norm
    return [
        [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qw * qz), 2.0 * (qx * qz + qw * qy)],
        [2.0 * (qx * qy + qw * qz), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qw * qx)],
        [2.0 * (qx * qz - qw * qy), 2.0 * (qy * qz + qw * qx), 1.0 - 2.0 * (qx * qx + qy * qy)],
    ]


def parse_cameras_txt(path: Path) -> dict:
    cameras = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        cid = int(parts[0])
        model = parts[1]
        w, h = int(parts[2]), int(parts[3])
        params = [float(x) for x in parts[4:]]
        if model != "RADIAL":
            raise W43Refusal(f"unexpected camera model {model!r} in {path}")
        # COLMAP RADIAL file params: f cx cy k1 k2 (production mapCamera);
        # production imports cx-0.5/cy-0.5 and shares f across fx/fy.
        f, cx, cy, k1, k2 = params[:5]
        params9 = [f, f, cx - 0.5, cy - 0.5, k1, k2, 0.0, 0.0, 0.0]
        cameras[cid] = {"model": model, "width": w, "height": h,
                        "params9_file": params, "params9": params9}
    return cameras


def parse_images_txt(path: Path):
    """Returns {image_id: {name, camera_id, R, t, observation_ids, points2d}}."""
    images = {}
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines()
             if ln.strip() and not ln.strip().startswith("#")]
    if len(lines) % 2 != 0:
        raise W43Refusal(f"images.txt in {path} has odd data-line count {len(lines)}")
    for i in range(0, len(lines), 2):
        head = lines[i].split()
        image_id = int(head[0])
        qw, qx, qy, qz = (float(x) for x in head[1:5])
        tx, ty, tz = (float(x) for x in head[5:8])
        camera_id = int(head[8])
        name = head[9]
        R = quaternion_to_rotation(qw, qx, qy, qz)
        toks = lines[i + 1].split()
        if len(toks) % 3 != 0:
            raise W43Refusal(f"images.txt image {image_id}: POINTS2D tokens {len(toks)} not multiple of 3")
        obs_ids = []
        pts = []
        for k in range(0, len(toks), 3):
            x, y = float(toks[k]), float(toks[k + 1])
            pid = int(toks[k + 2])
            obs_ids.append(0 if pid == -1 else pid)
            pts.append((x - 0.5, y - 0.5, 0 if pid == -1 else pid))
        images[image_id] = {"name": name, "camera_id": camera_id, "R": R,
                            "t": [tx, ty, tz], "observation_ids": obs_ids,
                            "points2d": pts}
    return images


def parse_points3d_txt(path: Path) -> dict:
    points = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        pid = int(parts[0])
        pos = [float(parts[1]), float(parts[2]), float(parts[3])]
        error = float(parts[7])
        track_ids = [int(x) for x in parts[8:]]
        track_images = track_ids[0::2]
        points[pid] = {"position": pos, "error_px": error,
                       "track_images": track_images,
                       "track_len": len(track_images)}
    return points


AMDP_HEADER_SIZE = 8 + 8 + 8 + 4 + 4 + 4 + 72 + 72 + 24 + 8 + 8 + 8 + 8 + 1 + 8


def parse_amdp_header(path: Path) -> dict:
    raw = path.read_bytes()[:AMDP_HEADER_SIZE]
    if len(raw) < AMDP_HEADER_SIZE or raw[:4] != b"AMDP":
        raise W43Refusal(f"{path}: not an AMDP file / short header")
    off = 4
    version = struct.unpack_from("<I", raw, off)[0]; off += 4
    view_id = struct.unpack_from("<Q", raw, off)[0]; off += 8
    cam_id = struct.unpack_from("<Q", raw, off)[0]; off += 8
    width = struct.unpack_from("<I", raw, off)[0]; off += 4
    height = struct.unpack_from("<I", raw, off)[0]; off += 4
    model = struct.unpack_from("<I", raw, off)[0]; off += 4
    params9 = list(struct.unpack_from("<9d", raw, off)); off += 72
    rot = struct.unpack_from("<9d", raw, off); off += 72
    trans = struct.unpack_from("<3d", raw, off); off += 24
    off += 8  # calibration version
    scale = struct.unpack_from("<d", raw, off)[0]; off += 8
    min_d = struct.unpack_from("<d", raw, off)[0]; off += 8
    max_d = struct.unpack_from("<d", raw, off)[0]; off += 8
    range_from_sparse = raw[off]; off += 1
    count = struct.unpack_from("<Q", raw, off)[0]; off += 8
    if version != 1 or count != width * height:
        raise W43Refusal(f"{path}: AMDP version/count mismatch")
    return {"view_id": int(view_id), "camera_id": int(cam_id), "width": int(width),
            "height": int(height), "model": int(model), "params9": params9,
            "R": [[float(rot[0]), float(rot[1]), float(rot[2])],
                  [float(rot[3]), float(rot[4]), float(rot[5])],
                  [float(rot[6]), float(rot[7]), float(rot[8])]],
            "t": [float(x) for x in trans], "scale": float(scale),
            "min_depth": float(min_d), "max_depth": float(max_d),
            "range_from_sparse": int(range_from_sparse),
            "header_end": off, "file_size": path.stat().st_size}


def manifest_stage_ranges(manifest: dict) -> dict:
    """view_id -> [min,max] parsed from 'range [a, b] from sparse-quantiles'."""
    out = {}
    pat = re.compile(r"range \[([0-9.eE+-]+), ([0-9.eE+-]+)\] from sparse-quantiles")
    for stage in manifest.get("stages", []):
        if not str(stage.get("name", "")).startswith("depth-"):
            continue
        m = pat.search(str(stage.get("detail", "")))
        if m:
            out[int(stage["name"].split("-", 1)[1])] = [float(m.group(1)), float(m.group(2))]
    return out


# ---------------------------------------------------------------------------
# Audit driver
# ---------------------------------------------------------------------------

def _close(a: float, b: float, tol: float) -> bool:
    return abs(float(a) - float(b)) <= tol


def run_audit(out_dir: Path, audit_path: Path = W37_ROOT / "audit.json",
              align_dir: Path = ALIGN_DIR, dense_legacy: Path = DENSE_LEGACY,
              dense_candidate: Path = DENSE_CANDIDATE,
              probe_manifest_path: Path = W37_ROOT / "probe_input_manifest.json") -> dict:
    t0 = time.perf_counter()
    timings = {}
    w37 = json.loads(Path(audit_path).read_text(encoding="utf-8"))
    pixels = w37["pixels"]
    traced_views = sorted({int(p["view"]) for p in pixels})
    strata_counts = {}
    for p in pixels:
        strata_counts[(p["stratum"], p.get("category"))] = \
            strata_counts.get((p["stratum"], p.get("category")), 0) + 1

    cameras = parse_cameras_txt(Path(align_dir) / "cameras.txt")
    images = parse_images_txt(Path(align_dir) / "images.txt")
    points = parse_points3d_txt(Path(align_dir) / "points3D.txt")
    timings["parse_model_s"] = time.perf_counter() - t0

    # Per-point reliability metadata for every model point (track parallax).
    centres_by_view = {vid: camera_centre(img["R"], img["t"]) for vid, img in images.items()}
    pt_meta = {}
    for pid, pt in points.items():
        ctrs = [centres_by_view[v] for v in pt["track_images"] if v in centres_by_view]
        par = parallax_deg(pt["position"], ctrs) if len(ctrs) >= 2 else 0.0
        pt_meta[pid] = {"track_len": pt["track_len"], "error_px": pt["error_px"],
                        "parallax_deg": par,
                        "reliable": is_reliable(pt["track_len"], par, pt["error_px"])}
    timings["point_metadata_s"] = time.perf_counter() - t0

    voxel_native = float(json.loads((dense_legacy / "voxel.json").read_text())["derived"])
    tol_z = 2.0 * voxel_native

    manifest_legacy = json.loads((dense_legacy / "manifest.json").read_text())
    manifest_candidate = json.loads((dense_candidate / "manifest.json").read_text())
    stage_ranges = manifest_stage_ranges(manifest_legacy)
    probe_manifest = json.loads(Path(probe_manifest_path).read_text())

    parity_rows = []
    parity_ok_all = True
    view_data = {}
    for vid in traced_views:
        img = images.get(vid)
        if img is None:
            raise W43Refusal(f"traced view {vid} missing from images.txt (fail closed)")
        cam = cameras[img["camera_id"]]
        params9 = cam["params9"]
        W, H = cam["width"], cam["height"]
        entries, counts = collect_view_depths(points, img["observation_ids"],
                                              params9, img["R"], img["t"], W, H)
        rng = production_range([e["z"] for e in entries])
        for e in entries:
            meta = pt_meta[e["point_id"]]
            e.update(meta)
        obs_set = {pid for pid in img["observation_ids"] if pid != 0}

        # Projected-not-observed pool: every model point projecting into this
        # view whose id is not observed in this view (never collected).
        proj_entries = []
        for pid, pt in points.items():
            if pid in obs_set:
                continue
            if not all(math.isfinite(c) for c in pt["position"]):
                continue
            u, v, z, valid, in_image = project_point(params9, img["R"], img["t"],
                                                     pt["position"], W, H)
            if valid and in_image:
                e = {"point_id": pid, "u": u, "v": v, "z": z}
                e.update(pt_meta[pid])
                proj_entries.append(e)

        hdr_legacy = parse_amdp_header(dense_legacy / "depth" / f"{vid}.depth")
        hdr_cand = parse_amdp_header(dense_candidate / "depth" / f"{vid}.depth")
        checks = {}
        checks["amdp_view_id"] = (hdr_legacy["view_id"] == vid == hdr_cand["view_id"])
        checks["amdp_camera_params"] = all(
            _close(a, b, PARAM_TOL_ABS)
            for a, b in zip(hdr_legacy["params9"], params9))
        checks["amdp_pose"] = all(
            _close(hdr_legacy["R"][r][c], img["R"][r][c], POSE_TOL_ABS)
            for r in range(3) for c in range(3)) and all(
            _close(a, b, POSE_TOL_ABS) for a, b in zip(hdr_legacy["t"], img["t"]))
        checks["legacy_vs_candidate_header_range"] = (
            _close(hdr_legacy["min_depth"], hdr_cand["min_depth"], RANGE_TOL_HDR_ABS)
            and _close(hdr_legacy["max_depth"], hdr_cand["max_depth"], RANGE_TOL_HDR_ABS))
        checks["recomputed_vs_amdp"] = (
            _close(rng["min_depth"], hdr_legacy["min_depth"], RANGE_TOL_HDR_ABS)
            and _close(rng["max_depth"], hdr_legacy["max_depth"], RANGE_TOL_HDR_ABS))
        mr = stage_ranges.get(vid)
        checks["manifest_range_present"] = mr is not None
        checks["recomputed_vs_manifest"] = bool(
            mr and _close(rng["min_depth"], mr[0], RANGE_TOL_MANIFEST_ABS)
            and _close(rng["max_depth"], mr[1], RANGE_TOL_MANIFEST_ABS))
        pm = probe_manifest.get("views", {}).get(str(vid))
        checks["recomputed_vs_w37_probe_manifest"] = bool(
            pm and _close(rng["min_depth"], pm["min_depth"], RANGE_TOL_HDR_ABS)
            and _close(rng["max_depth"], pm["max_depth"], RANGE_TOL_HDR_ABS)
            and pm["name"] == img["name"])
        checks["range_from_sparse_flag"] = hdr_legacy["range_from_sparse"] == 1
        ok = all(checks.values())
        parity_ok_all = parity_ok_all and ok
        zs = np.array([e["z"] for e in entries], dtype=float)
        parity_rows.append({
            "view": vid, "name": img["name"], "camera_id_file": img["camera_id"],
            "ok": bool(ok), "checks": {k: bool(v) for k, v in checks.items()},
            "recomputed": rng,
            "amdp_legacy": [hdr_legacy["min_depth"], hdr_legacy["max_depth"]],
            "amdp_candidate": [hdr_cand["min_depth"], hdr_cand["max_depth"]],
            "manifest_range": mr,
            "collection_counts": counts,
            "observed_depth_min": float(zs.min()) if zs.size else None,
            "observed_depth_q05": rng["q05"],
            "n_observed_below_stored_min": int((zs < hdr_legacy["min_depth"]).sum()) if zs.size else 0,
            "n_reliable_observed_below_stored_min": int(sum(
                1 for e in entries if e["z"] < hdr_legacy["min_depth"] and e["reliable"])),
            "n_projected_notobs_in_view": len(proj_entries),
        })
        view_data[vid] = {
            "entries": entries, "proj_notobs": proj_entries, "range": rng,
            "stored_min": hdr_legacy["min_depth"], "stored_max": hdr_legacy["max_depth"],
            "obs_set_size": len(obs_set),
            "obs_arrays": _arrays(entries), "proj_arrays": _arrays(proj_entries),
        }
    timings["view_collection_s"] = time.perf_counter() - t0

    # W37 per-pixel stored ranges must equal the AMDP headers.
    w37_range_ok = True
    for p in pixels:
        vd = view_data[int(p["view"])]
        if not (_close(p["range_min_depth"], vd["stored_min"], RANGE_TOL_HDR_ABS)
                and _close(p["range_max_depth"], vd["stored_max"], RANGE_TOL_HDR_ABS)):
            w37_range_ok = False
    parity_ok_all = parity_ok_all and w37_range_ok

    result = {
        "schema": SCHEMA,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "inputs": {
            "w37_audit": str(audit_path),
            "align_dir": str(align_dir),
            "dense_legacy": str(dense_legacy),
            "dense_candidate": str(dense_candidate),
        },
        "frozen_constants": {
            "low_quantile": LOW_Q, "high_quantile": HIGH_Q, "margin_fraction": MARGIN,
            "local_radius_px_primary": LOCAL_RADIUS_PX,
            "sensitivity_radii_px": list(SENSITIVITY_RADII_PX),
            "reliable_min_track": RELIABLE_MIN_TRACK,
            "reliable_min_parallax_deg": RELIABLE_MIN_PARALLAX_DEG,
            "reliable_max_error_px": RELIABLE_MAX_ERROR_PX,
            "tol_z_native": tol_z, "voxel_native": voxel_native,
            "range_tol_hdr_abs": RANGE_TOL_HDR_ABS,
        },
        "w37_populations": {
            "total_traced": len(pixels),
            "strata": {f"{k[0]}|{k[1]}": v for k, v in sorted(strata_counts.items(), key=lambda kv: str(kv[0]))},
            "parity_ok_pixels_w37": int(sum(1 for p in pixels if p.get("parity_ok"))),
        },
        "parity": {"ok": bool(parity_ok_all), "w37_pixel_ranges_match_amdp": bool(w37_range_ok),
                   "views": parity_rows,
                   "n_views": len(parity_rows)},
        "timings_partial_s": timings,
    }

    if not parity_ok_all:
        result["verdict"] = "PARITY_FAIL_CLOSED"
        result["decision"] = "unresolved"
        result["note"] = ("Recomputed production range / camera identity disagrees "
                          "with stored artifacts; per-pixel attribution withheld.")
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        result["timings_s"] = {"total": time.perf_counter() - t0, **timings}
        (out_dir / "audit.json").write_text(
            json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
        return result

    records = []
    for p in pixels:
        vid = int(p["view"])
        vd = view_data[vid]
        truth_z = float(p["truth_z"]) if p.get("has_truth") else None
        min_d = vd["stored_min"]
        rec = {
            "stratum": p["stratum"], "category_w37": p.get("category"),
            "view": vid, "row": int(p["row"]), "col": int(p["col"]),
            "admission": p["admission"], "region": p["region"],
            "truth_z": truth_z,
            "range_min_depth": float(p["range_min_depth"]),
            "range_max_depth": float(p["range_max_depth"]),
            "below_min_by": (min_d - truth_z) if truth_z is not None else None,
            "exact_cost": p.get("exact_cost"), "winner_cost": p.get("winner_cost"),
            "exact_beats_winner": bool(p["exact_cost"] < p["winner_cost"] - 1e-12)
            if p.get("exact_cost") is not None and p.get("winner_cost") is not None else None,
            "view_q05_raw": vd["range"]["q05"],
            "view_observed_min": (float(min(e["z"] for e in vd["entries"]))
                                  if vd["entries"] else None),
            "ambiguous_boundary_tol": bool(
                truth_z is not None and abs(truth_z - min_d) <= tol_z),
            "patch_straddle": p.get("patch_straddle"),
            "ref_patch_straddle": p.get("ref_patch_straddle"),
        }
        if truth_z is not None:
            counts = support_counts(vd["obs_arrays"], vd["proj_arrays"],
                                    rec["col"], rec["row"], truth_z, min_d,
                                    tol_z, LOCAL_RADIUS_PX)
            rec["support_primary_r16"] = counts
            rec["attribution"] = attribute_excluded(counts, truth_z, min_d)
            rec["has_reliable_local_at_truth"] = counts["n_reliable_local_at_truth"] >= 3
            for radius in SENSITIVITY_RADII_PX:
                c2 = support_counts(vd["obs_arrays"], vd["proj_arrays"],
                                    rec["col"], rec["row"], truth_z, min_d,
                                    tol_z, radius)
                rec[f"attribution_r{int(radius)}"] = attribute_excluded(c2, truth_z, min_d)
            # Alignment sensitivity at +/-0.5% truth scale (excluded only).
            if truth_z < min_d:
                sens = {}
                for label, factor in (("minus_half_pct", 0.995), ("plus_half_pct", 1.005)):
                    tz = truth_z * factor
                    c3 = support_counts(vd["obs_arrays"], vd["proj_arrays"],
                                        rec["col"], rec["row"], tz, min_d,
                                        tol_z, LOCAL_RADIUS_PX)
                    sens[label] = attribute_excluded(c3, tz, min_d)
                rec["attribution_scale_sensitivity"] = sens
        records.append(rec)
    timings["per_pixel_s"] = time.perf_counter() - t0

    def blank():
        return {"n": 0, "exact_beats_winner": 0}

    groups = {}
    excluded = [r for r in records if r["category_w37"] == "truth_outside_search_range"]
    inrange = [r for r in records if r["category_w37"] == "patch_straddle_competing"]
    controls = [r for r in records if r["stratum"] == "control"]
    secondaries = [r for r in records if r["stratum"] == "secondary_gap_sweep_accurate"]
    for r in excluded:
        g = groups.setdefault(r["attribution"], blank())
        g["n"] += 1
        g["exact_beats_winner"] += int(bool(r["exact_beats_winner"]))
    # Cross-tabs
    def crosstab(rows, key_fn):
        tab = {}
        for r in rows:
            k = key_fn(r)
            tab[k] = tab.get(k, 0) + 1
        return dict(sorted(tab.items()))

    per_view = {}
    for row in parity_rows:
        vid = row["view"]
        per_view[str(vid)] = {
            "name": row["name"],
            "n_excluded": sum(1 for r in excluded if r["view"] == vid),
            "n_inrange_primaries": sum(1 for r in inrange if r["view"] == vid),
            "n_controls": sum(1 for r in controls if r["view"] == vid),
            "stored_range": row["amdp_legacy"],
            "q05_raw": row["recomputed"]["q05"],
            "q95_raw": row["recomputed"]["q95"],
            "observed_min": row["observed_depth_min"],
            "sample_count": row["recomputed"]["sample_count"],
            "n_observed_below_stored_min": row["n_observed_below_stored_min"],
            "n_reliable_observed_below_stored_min": row["n_reliable_observed_below_stored_min"],
            "excluded_attribution": crosstab(
                [r for r in excluded if r["view"] == vid], lambda r: r["attribution"]),
            "excluded_exact_beats_by_attribution": crosstab(
                [r for r in excluded if r["view"] == vid and r["exact_beats_winner"]],
                lambda r: r["attribution"]),
        }

    n_excl = len(excluded)
    q_cat = groups.get("quantile_trimmed_reliable_local", blank())
    frac_q = (q_cat["n"] / n_excl) if n_excl else 0.0
    frac_e = (q_cat["exact_beats_winner"] / q_cat["n"]) if q_cat["n"] else 0.0
    upstream_cats = ("projected_not_observed_reliable_local",
                     "thin_or_unreliable_local_only",
                     "thin_or_unreliable_global_only", "absent_support")
    n_upstream = sum(groups.get(c, blank())["n"] for c in upstream_cats)
    frac_u = (n_upstream / n_excl) if n_excl else 0.0
    flip = sum(1 for r in excluded
               if r.get("attribution_scale_sensitivity")
               and any(v != r["attribution"]
                       for v in r["attribution_scale_sensitivity"].values()))
    frac_flip = (flip / n_excl) if n_excl else 0.0
    # Truths are below minDepth; only an upward (+1%) scale can cross into range.
    range_flip_1pct = sum(1 for r in excluded
                          if r["truth_z"] * 1.01 >= r["range_min_depth"])

    # Decision (frozen rule in module docstring).
    if frac_q >= 0.50 and frac_e >= 0.50 and frac_flip <= 0.25:
        decision = "range_policy"
    elif frac_u >= 0.50:
        decision = "upstream_tracking"
    else:
        decision = "unresolved"

    result["records"] = records
    result["summary"] = {
        "n_excluded_primaries": n_excl,
        "n_inrange_primaries": len(inrange),
        "n_controls": len(controls),
        "n_secondaries_descriptive_only": len(secondaries),
        "excluded_attribution": groups,
        "excluded_exact_beats_winner_total": int(sum(1 for r in excluded if r["exact_beats_winner"])),
        "inrange_exact_beats_winner_total": int(sum(1 for r in inrange if r["exact_beats_winner"])),
        "controls_exact_beats_winner_total": int(sum(1 for r in controls if r["exact_beats_winner"])),
        "controls_has_reliable_local_at_truth": int(sum(1 for r in controls if r.get("has_reliable_local_at_truth"))),
        "inrange_has_reliable_local_at_truth": int(sum(1 for r in inrange if r.get("has_reliable_local_at_truth"))),
        "excluded_has_reliable_local_at_truth": int(sum(1 for r in excluded if r.get("has_reliable_local_at_truth"))),
        "excluded_ambiguous_boundary_tol": int(sum(1 for r in excluded if r.get("ambiguous_boundary_tol"))),
        "excluded_attribution_by_admission": {
            adm: crosstab([r for r in excluded if r["admission"] == adm], lambda r: r["attribution"])
            for adm in sorted({r["admission"] for r in excluded})},
        "excluded_attribution_r8": crosstab(excluded, lambda r: r.get("attribution_r8")),
        "excluded_attribution_r32": crosstab(excluded, lambda r: r.get("attribution_r32")),
        "scale_sensitivity": {
            "n_category_flip_half_pct": int(flip),
            "frac_category_flip_half_pct": frac_flip,
            "n_range_status_flip_1pct_scaling": int(range_flip_1pct),
        },
        "per_view": per_view,
        "decision_inputs": {"frac_quantile_trimmed_reliable_local": frac_q,
                            "frac_exact_beats_within_that_category": frac_e,
                            "frac_upstream_categories": frac_u},
        "decision": decision,
    }
    result["verdict"] = "ATTRIBUTION_COMPLETE"
    result["decision"] = decision
    timings["total_s"] = time.perf_counter() - t0
    result["timings_s"] = timings
    reset = {k: v for k, v in timings.items() if k != "total_s"}
    result.pop("timings_partial_s", None)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "audit.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--w37-audit", type=Path, default=W37_ROOT / "audit.json")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    res = run_audit(args.out, audit_path=args.w37_audit)
    wall = time.perf_counter() - t0
    print(json.dumps({
        "verdict": res.get("verdict"), "decision": res.get("decision"),
        "parity_ok": res["parity"]["ok"],
        "summary": res.get("summary", {}).get("decision_inputs"),
        "excluded_attribution": res.get("summary", {}).get("excluded_attribution"),
        "wall_s": wall,
        "timings_s": res.get("timings_s"),
        "out": str(Path(args.out) / "audit.json"),
    }, indent=2, sort_keys=True))
    return 0 if res.get("verdict") == "ATTRIBUTION_COMPLETE" else 2


if __name__ == "__main__":
    sys.exit(main())
