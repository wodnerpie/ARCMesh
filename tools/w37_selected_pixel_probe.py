#!/usr/bin/env python3
"""W37 evaluation-only selected-pixel native CPU sweep diagnostic.

Stages (run in order; selection is frozen in PREREGISTRATION.json before
any probe scoring of W36 pixels):

  select       Read retained W36 artifacts only (legacy+candidate dense
               maps, native align model, truth/reference for evaluation).
               Reproduce the W36 tau5 populations exactly, draw the frozen
               systematic sample of admitted erroneous-gap sweep mistakes
               plus 1:1 matched valid-shell controls, and freeze
               per-pixel evaluation fields (truth depth, patch truth,
               source visibility) into selected_pixels.json.
  build-input  Write the C++ probe binary input: per-view AMDP-header
               cameras (exact production intrinsics/pose/range source),
               linear-light images (production srgbToLinear table), and
               the selected pixels with their actual chosen sources and
               per-view ranges from the retained .depth headers.
  attribute    Parse the native probe output (tools/
               w37_selected_pixel_probe.cpp calling the actual
               arcmesh::scoreDepthHypothesis), gate on parity against the
               stored sweep winners (fail closed), then classify why the
               wrong plane wins under the frozen taxonomy.

No reconstruction is rerun, no production code is modified, and truth is
used only on the evaluation side.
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

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import w31_geometry_audit as w31  # noqa: E402
import w32_stage_attribution as w32  # noqa: E402
import w36_signed_residual_audit as w36  # noqa: E402

SCHEMA = "arcmesh-w37-selected-pixel-v1"
W36_ROOT = Path("D:/ARCMesh/W36-signed-residuals-20261212")
CONTROL_PATH = W36_ROOT / "controls/thin-gap-small-part-32/control.json"
RUN_ROOT = W36_ROOT / "runs/positive-thin-gap-small-part-32"
LEGACY_DENSE = RUN_ROOT / "legacy/native/dense"
CAND_DENSE = RUN_ROOT / "candidate/native/dense"
MODEL_DIR = RUN_ROOT / "native/align"
EVIDENCE = Path("D:/ARCMesh/W37-selected-pixel-20261212")

TAU5_MM = 5.0
VOXEL_MM = 1.1722898686394922  # W36 SUMMARY voxel_mm (retained run)
TAU2VOX_MM = 2.0 * VOXEL_MM
CAP_PRIMARY_PER_ADMISSION = 160
CAP_SECONDARY_PER_ADMISSION = 32
CONTROL_MIN_DIST_PX = 5.0
PARITY_COST_TOL = 1e-6  # amended cross-binary tolerance (AMENDMENT-parity.md)
PARITY_FAIL_FRACTION = 0.02
EXPECTED_TAU5 = {  # W36 audit-tau5 / SUMMARY (frozen check)
    "legacy_admitted_gap_err": 313,
    "extra_admitted_gap_err": 342,
    "legacy_sweep_err": 290,
    "legacy_sweep_acc": 23,
    "extra_sweep_err": 311,
    "extra_sweep_acc": 31,
}


class W37Refusal(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8")


# ---------------------------------------------------------------------------
# Pure helpers (analytic tests cover these)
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


def systematic_sample(sorted_items: list, cap: int) -> list:
    """Deterministic evenly-spaced sample: indices floor(i*n/cap)."""
    n = len(sorted_items)
    if n <= cap:
        return list(sorted_items)
    return [sorted_items[(i * n) // cap] for i in range(cap)]


def patch_straddle_flag(finite_count: int, patch_values: list, range_threshold_native: float) -> bool:
    """True when a 5x5 truth patch mixes surface/no-surface or spans a
    truth-depth range beyond the frozen threshold (native units)."""
    if 1 <= finite_count <= 24:
        return True
    finite = [v for v in patch_values if v is not None and math.isfinite(v)]
    if len(finite) >= 2 and (max(finite) - min(finite)) > range_threshold_native:
        return True
    return False


def attribution_category(*, has_truth: bool, truth_z: float | None, zmin: float, zmax: float,
                         exact_support: int, exact_cost: float | None,
                         winner_cost: float, nearest_cost: float | None,
                         nearest_support: int, patch_straddle: bool) -> str:
    """Frozen W37 taxonomy (priority order in PREREGISTRATION.json).

    nearest_cost is None when the nearest truth plane has zero support:
    such a plane cannot win, so it 'loses' exactly like a higher cost.
    """
    if not has_truth:
        return "no_truth_on_ray"
    assert truth_z is not None
    if truth_z < zmin or truth_z > zmax:
        return "truth_outside_search_range"
    if exact_support == 0 or exact_cost is None or not math.isfinite(exact_cost):
        return "no_support_at_truth_exact"
    if exact_cost < winner_cost - 1e-12 and (nearest_support == 0 or nearest_cost is None
                                             or nearest_cost >= winner_cost - 1e-12):
        return "discretization_exact_wins_nearest_loses"
    if abs(exact_cost - winner_cost) <= 1e-9:
        return "exact_tie_with_winner"
    if patch_straddle:
        return "patch_straddle_competing"
    return "competing_photometric_match"


def parity_ok(*, probe_status: int, probe_plane: int, probe_support: int,
              probe_depth: float, probe_cost: float, probe_second: float,
              stored_valid: bool, stored_plane: int, stored_support: int,
              stored_depth: float, stored_cost: float, stored_second: float) -> bool:
    """Frozen W36 parity comparator (status 2 = probe winner)."""
    if not stored_valid:
        return probe_status != 2
    if probe_status != 2:
        return False
    if probe_plane != stored_plane or probe_support != stored_support:
        return False
    if not (math.isfinite(probe_depth) and math.isfinite(stored_depth)):
        return False
    if abs(probe_depth - stored_depth) > 1e-9 * max(1.0, abs(stored_depth)):
        return False
    if not (math.isfinite(probe_cost) and math.isfinite(probe_second)):
        return False
    return (abs(probe_cost - stored_cost) <= PARITY_COST_TOL
            and abs(probe_second - stored_second) <= PARITY_COST_TOL)


def srgb8_linear_table() -> np.ndarray:
    """Production table (src/image/color.cpp table8): the encoded value is
    float(byte)/255.0f computed in float32, srgbToLinear then widens that
    float to double, applies the sRGB curve, and casts back to float."""
    vals = []
    for i in range(256):
        encoded_f32 = np.float32(i) / np.float32(255.0)
        v = float(encoded_f32)
        lin = v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4
        vals.append(np.float32(lin))
    return np.array(vals, dtype=np.float32)


# ---------------------------------------------------------------------------
# Retained-artifact loading helpers
# ---------------------------------------------------------------------------

def load_sweep_records(path: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """AMDP header + full per-pixel records for a sweep .depth artifact."""
    header = w32.parse_amdp_header(path)
    count = header["pixel_count"]
    payload = np.memmap(path, dtype=w32.AMDP_RECORD_DT, mode="r",
                        offset=header["header_end"], shape=(count,))
    records = {
        "depth": np.array(payload["depth"], dtype=float).reshape(header["height"], header["width"]),
        "cost": np.array(payload["cost"], dtype=float).reshape(header["height"], header["width"]),
        "cost2": np.array(payload["cost2"], dtype=float).reshape(header["height"], header["width"]),
        "plane": np.array(payload["plane"]).reshape(header["height"], header["width"]),
        "support": np.array(payload["support"]).reshape(header["height"], header["width"]),
        "valid": np.array(payload["valid"]).reshape(header["height"], header["width"]).astype(bool),
    }
    records["valid"] &= records["depth"] > 0.0
    # raw intrinsics params9 (fx fy cx cy k1 k2 p1 p2 k3) as written by production
    params9 = struct.unpack_from("<9d", path.read_bytes()[:36 + 72], 36)
    header["params9"] = [float(v) for v in params9]
    return header, records


def parse_manifest_sources(manifest: dict[str, Any]) -> dict[int, list[int]]:
    sources: dict[int, list[int]] = {}
    for stage in manifest.get("stages", []):
        fingerprint = stage.get("fingerprint", "")
        if not fingerprint.startswith("sweep:"):
            continue
        fields = {}
        for part in fingerprint.split(";"):
            if "=" in part:
                k, v = part.split("=", 1)
                fields[k] = v
        ref = int(fields["reference"])
        sources[ref] = [int(s) for s in fields["sources"].split(",") if s]
    return sources


def project_amdp_point(params9, R, t, P) -> tuple[float, float, float]:
    """Production projection (camera.cpp projectCamera) for evaluation-side
    visibility labelling only; scoring stays native."""
    fx, fy, cx, cy, k1, k2, p1, p2, k3 = params9
    Xc = np.asarray(R, dtype=float) @ np.asarray(P, dtype=float) + np.asarray(t, dtype=float)
    z = float(Xc[2])
    if z <= 1e-6:
        return math.nan, math.nan, z
    x, y = Xc[0] / z, Xc[1] / z
    r2 = x * x + y * y
    radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    return fx * xd + cx, fy * yd + cy, z


def truth_at(truth_z: np.ndarray, u: float, v: float) -> float | None:
    H, W = truth_z.shape
    if not (math.isfinite(u) and math.isfinite(v)):
        return None
    iu, iv = int(round(u)), int(round(v))
    if not (0 <= iu < W and 0 <= iv < H):
        return None
    val = float(truth_z[iv, iu])
    return val if math.isfinite(val) else None


def patch_truth_values(truth_z: np.ndarray, row: int, col: int, radius: int = 2) -> list:
    H, W = truth_z.shape
    out = []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            yy, xx = row + dy, col + dx
            if 0 <= yy < H and 0 <= xx < W:
                val = float(truth_z[yy, xx])
                out.append(val if math.isfinite(val) else None)
            else:
                out.append(None)
    return out


def _distort_eval(params9, x: float, y: float):
    """Mirror of production evaluateDistortion (camera.cpp)."""
    _fx, _fy, _cx, _cy, k1, k2, p1, p2, k3 = params9
    r2 = x * x + y * y
    radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    radial_x = 2.0 * x * (k1 + 2.0 * k2 * r2 + 3.0 * k3 * r2 * r2)
    radial_y = 2.0 * y * (k1 + 2.0 * k2 * r2 + 3.0 * k3 * r2 * r2)
    xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    j00 = radial + x * radial_x + 2.0 * p1 * y + 6.0 * p2 * x
    j01 = x * radial_y + 2.0 * p1 * x + 2.0 * p2 * y
    j10 = y * radial_x + 2.0 * p1 * y + 6.0 * p2 * x
    j11 = radial + y * radial_y + 2.0 * p1 * x + 6.0 * p2 * y
    return xd, yd, j00, j01, j10, j11


def undistort_normalized(params9, xd: float, yd: float) -> tuple[float, float] | None:
    """Mirror of production undistortNormalized (Newton, 20 iterations)."""
    x, y = xd, yd
    for _ in range(20):
        vx, vy, j00, j01, j10, j11 = _distort_eval(params9, x, y)
        rx, ry = vx - xd, vy - yd
        det = j00 * j11 - j01 * j10
        if not math.isfinite(det) or abs(det) < 1e-15:
            return None
        step_x = (rx * j11 - ry * j01) / det
        step_y = (ry * j00 - rx * j10) / det
        x -= step_x
        y -= step_y
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        if abs(step_x) + abs(step_y) < 1e-14:
            vx, vy, *_ = _distort_eval(params9, x, y)
            if abs(vx - xd) + abs(vy - yd) > 1e-10:
                return None
            return x, y
    return None


def raycast_truth_camz(tris_verts, cam_params9, R, t, col: int, row: int) -> float | None:
    """First-hit camera-z of the production ray through pixel (col,row)
    against truth triangles in the native frame (evaluation side only).
    Ray parameter s along dir_cam=(xn,yn,1) equals camera-z."""
    fx, fy, cx, cy = cam_params9[0], cam_params9[1], cam_params9[2], cam_params9[3]
    xd = (col - cx) / fx
    yd = (row - cy) / fy
    und = undistort_normalized(cam_params9, xd, yd)
    if und is None:
        return None
    xn, yn = und
    R = np.asarray(R, dtype=float)
    origin = -R.T @ np.asarray(t, dtype=float)
    direction = R.T @ np.array([xn, yn, 1.0])
    v0 = tris_verts[:, 0, :]
    e1 = tris_verts[:, 1, :] - v0
    e2 = tris_verts[:, 2, :] - v0
    pvec = np.cross(direction, e2)
    det = np.einsum("ij,ij->i", e1, pvec)
    ok = np.abs(det) > 1e-14
    if not np.any(ok):
        return None
    inv_det = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    tvec = origin - v0
    u = np.einsum("ij,ij->i", tvec, pvec) * inv_det
    qvec = np.cross(tvec, e1)
    v = np.einsum("j,ij->i", direction, qvec) * inv_det
    s = np.einsum("ij,ij->i", e2, qvec) * inv_det
    hit = ok & (u >= -1e-12) & (v >= -1e-12) & (u + v <= 1.0 + 1e-12) & (s > 1e-9)
    if not np.any(hit):
        return None
    return float(np.min(s[hit]))


# ---------------------------------------------------------------------------
# Stage: select
# ---------------------------------------------------------------------------

def stage_select(evidence: Path) -> dict[str, Any]:
    started = time.monotonic()
    control_doc = load_json(CONTROL_PATH)
    if control_doc.get("kind") != "synthetic_thin_gap_small_part_control":
        raise W37Refusal("control kind mismatch")
    results = load_json(RUN_ROOT / "results.json")
    if not (results.get("native") or {}).get("camera", {}).get("pass"):
        raise W37Refusal("W36 camera gate did not pass")
    shared = ((results.get("dense") or {}).get("candidate") or {}).get("shared_upstream") or {}
    if shared.get("pass") is not True:
        raise W37Refusal("W36 shared upstream did not pass")

    manifest = load_json(LEGACY_DENSE / "manifest.json")
    consistency_doc = load_json(LEGACY_DENSE / "consistency.json")
    extract_doc = load_json(LEGACY_DENSE / "extract-support.json")
    voxel_doc = load_json(LEGACY_DENSE / "voxel.json")
    cfg = w32._parse_run_config(manifest, consistency_doc, extract_doc, voxel_doc)
    voxel_native = float(cfg["voxel_used"])
    planes = int(cfg["planes"])
    if planes != 64 or cfg["consistency_mode"] != "hard":
        raise W37Refusal(f"unexpected retained settings planes={planes} mode={cfg['consistency_mode']}")
    sources_by_view = parse_manifest_sources(manifest)
    if len(sources_by_view) != 32 or any(len(v) != 2 for v in sources_by_view.values()):
        raise W37Refusal("manifest source parse failed")

    obj = control_doc.get("object") or {}
    main_centre = tuple(float(v) for v in obj["main_center_mm"])
    main_radius = float(obj["main_radius_mm"])
    small_centre = tuple(float(v) for v in obj["small_center_mm"])
    small_radius = float(obj["small_radius_mm"])
    gap_y = (main_centre[1] + main_radius, small_centre[1] - small_radius)

    reference = w31.load_reference(
        CONTROL_PATH.parent / "evaluation/reference-cameras.json")
    frames = reference["frames"]
    native = w31.load_native_model(MODEL_DIR)
    native_by_name = native["by_name"]
    w31.check_exact_name_set(native_by_name, frames)
    mapping = w31.establish_view_name_mapping(
        native_by_name=native_by_name, frames=frames, dense_dir=LEGACY_DENSE)
    id_to_name = {int(k): v for k, v in mapping["id_to_name"].items()}
    sim3 = w31.compute_sim3(MODEL_DIR, CONTROL_PATH.parent / "evaluation/reference-cameras.json",
                            native_by_name=native_by_name, reference=reference)
    alignment = sim3["alignment"]
    scale = float(alignment["scale"])
    voxel_mm = voxel_native * scale
    tau2vox_mm = 2.0 * voxel_mm
    if abs(voxel_mm - VOXEL_MM) > 1e-6:
        raise W37Refusal(f"voxel_mm mismatch {voxel_mm} vs W36 {VOXEL_MM}")

    cams: dict[int, dict[str, Any]] = {}
    nat_cameras: dict[str, dict[str, Any]] = {}
    for vid, name in id_to_name.items():
        entry = native_by_name[name]
        cams[vid] = {
            "R_wc": np.asarray(entry["R_wc"], dtype=float),
            "t": np.asarray(entry["t"], dtype=float),
            "fx": float(entry["fx"]), "fy": float(entry["fy"]),
            "cx_imp": float(entry["cx"]) - 0.5, "cy_imp": float(entry["cy"]) - 0.5,
            "center": np.asarray(entry["center"], dtype=float),
        }
        nat_cameras[name] = {
            "center": entry["center"],
            "R_cw": np.asarray(entry["R_wc"], dtype=float).T.tolist(),
            "fx": entry["fx"], "fy": entry["fy"],
            "cx": entry["cx"], "cy": entry["cy"],
            "width": entry["width"], "height": entry["height"],
        }
    view_ids = sorted(id_to_name)

    truth_vertices, truth_triangles, _info = w31.load_mesh_checked(
        CONTROL_PATH.parent / "evaluation/truth.ply", "truth")
    truth_native = [tuple(float(v) for v in row)
                    for row in w31.invert_sim3(np.asarray(truth_vertices, dtype=float), alignment)]
    truth_z: dict[int, np.ndarray] = {}
    for vid in view_ids:
        zbuf, _idbuf = w31.rasterize_visible(truth_native, truth_triangles,
                                             nat_cameras[id_to_name[vid]])
        truth_z[vid] = zbuf

    # Pass 1: populations + candidate pools (coords only).
    primary_pop: dict[str, list[tuple[int, int, int]]] = {"legacy": [], "extra": []}
    secondary_pop: dict[str, list[tuple[int, int, int]]] = {"legacy": [], "extra": []}
    control_pools: dict[tuple[int, str], list[tuple[int, int]]] = {}
    pop_counts: dict[str, int] = {}
    tau2_pop: dict[str, int] = {"legacy_admitted_gap_err_sweep_err": 0,
                                "extra_admitted_gap_err_sweep_err": 0,
                                "legacy_admitted_gap_err": 0, "extra_admitted_gap_err": 0}

    def load_depth_valid(dense_dir: Path, stage: str, vid: int):
        depth, valid, _hdr, ok = w36.load_amdp_arrays(dense_dir / stage / f"{vid}.depth")
        if not ok:
            raise W37Refusal(f"AMDP checksum failed {stage}/{vid}")
        return depth, valid

    for vid in view_ids:
        cam_ref = cams[vid]
        tz = truth_z[vid]
        has_truth = np.isfinite(tz)
        sweep_depth, sweep_valid = load_depth_valid(LEGACY_DENSE, "depth", vid)
        refined_depth, refined_valid = load_depth_valid(LEGACY_DENSE, "depth-refined", vid)
        _ld, leg_valid = load_depth_valid(LEGACY_DENSE, "depth-consistent", vid)
        _cd, cand_valid = load_depth_valid(CAND_DENSE, "depth-consistent", vid)
        height, width = refined_depth.shape
        cols_grid, rows_grid = np.meshgrid(np.arange(width), np.arange(height))
        dx = (cols_grid - cam_ref["cx_imp"]) / cam_ref["fx"]
        dy = (rows_grid - cam_ref["cy_imp"]) / cam_ref["fy"]
        ray_factor = np.sqrt(1.0 + dx * dx + dy * dy)

        def err_labels(depth, valid):
            ray_err = np.abs(depth - tz) * scale * ray_factor
            acc5 = valid & has_truth & (ray_err <= TAU5_MM)
            err5 = valid & (~has_truth | (ray_err > TAU5_MM))
            acc2 = valid & has_truth & (ray_err <= tau2vox_mm)
            err2 = valid & (~has_truth | (ray_err > tau2vox_mm))
            return acc5, err5, acc2, err2

        sw_acc5, sw_err5, sw_acc2, sw_err2 = err_labels(sweep_depth, sweep_valid)
        ref_acc5, ref_err5, _ref_acc2, ref_err2 = err_labels(refined_depth, refined_valid)

        P_all = w36.backproject_points(cam_ref, cols_grid.ravel(), rows_grid.ravel(),
                                       np.where(refined_valid, refined_depth, 0.0).ravel())
        P_truth = w31.apply_sim3(P_all, alignment).reshape(height, width, 3)
        gap_mask = (refined_valid & (P_truth[:, :, 1] > gap_y[0]) & (P_truth[:, :, 1] < gap_y[1])
                    & (np.hypot(P_truth[:, :, 0], P_truth[:, :, 2]) < 10.0))
        gap_err5 = gap_mask & ref_err5
        gap_err2 = gap_mask & ref_err2
        # W36 earliest-stage precedence: sweep point in gap cylinder is
        # classed sweep_erroneous_in_gap before ray-accuracy (see
        # AMENDMENT-selection.md in the evidence dir).
        P_sw_all = w36.backproject_points(cam_ref, cols_grid.ravel(), rows_grid.ravel(),
                                          np.where(sweep_valid, sweep_depth, 0.0).ravel())
        P_sw_truth = w31.apply_sim3(P_sw_all, alignment).reshape(height, width, 3)
        sw_gap_mask = (sweep_valid & (P_sw_truth[:, :, 1] > gap_y[0])
                       & (P_sw_truth[:, :, 1] < gap_y[1])
                       & (np.hypot(P_sw_truth[:, :, 0], P_sw_truth[:, :, 2]) < 10.0))
        admitted_leg = leg_valid
        admitted_extra = cand_valid & ~leg_valid
        for adm_name, adm_mask in (("legacy", admitted_leg), ("extra", admitted_extra)):
            m = gap_err5 & adm_mask
            pop_counts[f"{adm_name}_admitted_gap_err5"] = pop_counts.get(f"{adm_name}_admitted_gap_err5", 0) + int(np.count_nonzero(m))
            prim = m & sweep_valid & (sw_gap_mask | sw_err5)
            sec = m & ~prim
            inv = m & ~sweep_valid
            pop_counts[f"{adm_name}_primary"] = pop_counts.get(f"{adm_name}_primary", 0) + int(np.count_nonzero(prim))
            pop_counts[f"{adm_name}_secondary"] = pop_counts.get(f"{adm_name}_secondary", 0) + int(np.count_nonzero(sec))
            pop_counts[f"{adm_name}_sweep_invalid"] = pop_counts.get(f"{adm_name}_sweep_invalid", 0) + int(np.count_nonzero(inv))
            ys, xs = np.nonzero(prim)
            primary_pop[adm_name].extend((vid, int(y), int(x)) for y, x in zip(ys, xs))
            ys, xs = np.nonzero(sec)
            secondary_pop[adm_name].extend((vid, int(y), int(x)) for y, x in zip(ys, xs))
            m2 = gap_err2 & adm_mask
            tau2_pop[f"{adm_name}_admitted_gap_err"] += int(np.count_nonzero(m2))
            tau2_pop[f"{adm_name}_admitted_gap_err_sweep_err"] += int(
                np.count_nonzero(m2 & sweep_valid & sw_err2))
            ctrl = (ref_acc5 & sw_acc5 & has_truth & adm_mask & ~gap_mask)
            ys, xs = np.nonzero(ctrl)
            control_pools[(vid, adm_name)] = [(int(y), int(x)) for y, x in zip(ys, xs)]

    expected = {
        "legacy_admitted_gap_err5": EXPECTED_TAU5["legacy_admitted_gap_err"],
        "extra_admitted_gap_err5": EXPECTED_TAU5["extra_admitted_gap_err"],
        "legacy_primary": EXPECTED_TAU5["legacy_sweep_err"],
        "legacy_secondary": EXPECTED_TAU5["legacy_sweep_acc"],
        "extra_primary": EXPECTED_TAU5["extra_sweep_err"],
        "extra_secondary": EXPECTED_TAU5["extra_sweep_acc"],
    }
    pop_check = {k: {"expected": v, "actual": pop_counts.get(k, 0),
                     "match": pop_counts.get(k, 0) == v} for k, v in expected.items()}
    if not all(v["match"] for v in pop_check.values()):
        summary = {"status": "FAIL_CLOSED_population_mismatch", "pop_check": pop_check,
                   "pop_counts": pop_counts, "tau2vox_populations": tau2_pop,
                   "seconds": time.monotonic() - started}
        write_json(evidence / "selection_summary.json", summary)
        raise W37Refusal(f"population check failed: {pop_check}")

    # Frozen systematic sampling.
    selected_primary: list[tuple[str, tuple[int, int, int]]] = []
    for adm in ("legacy", "extra"):
        items = sorted(primary_pop[adm])
        for item in systematic_sample(items, CAP_PRIMARY_PER_ADMISSION):
            selected_primary.append((adm, item))
    selected_secondary: list[tuple[str, tuple[int, int, int]]] = []
    for adm in ("legacy", "extra"):
        items = sorted(secondary_pop[adm])
        for item in systematic_sample(items, CAP_SECONDARY_PER_ADMISSION):
            selected_secondary.append((adm, item))

    # 1:1 matched controls (same view + admission, nearest unused, dist>=5px).
    from scipy.spatial import cKDTree
    trees: dict[tuple[int, str], tuple[cKDTree, list[tuple[int, int]]]] = {}
    used_controls: set[tuple[int, int, int, str]] = set()
    matched: list[dict[str, Any]] = []
    unmatched = 0
    for adm, (vid, row, col) in sorted(selected_primary, key=lambda kv: (kv[1], kv[0])):
        key = (vid, adm)
        if key not in trees:
            pool = control_pools.get(key, [])
            trees[key] = (cKDTree(np.array(pool, dtype=float)) if pool else None, pool)
        tree, pool = trees[key]
        chosen = None
        if tree is not None:
            for kk in (64, 512, len(pool)):
                if kk <= 0:
                    break
                kk = min(kk, len(pool))
                dists, idxs = tree.query([row, col], k=kk)
                dists = np.atleast_1d(dists)
                idxs = np.atleast_1d(idxs)
                for dist, idx in zip(dists, idxs):
                    cand = pool[int(idx)]
                    u_key = (vid, cand[0], cand[1], adm)
                    if u_key in used_controls:
                        continue
                    if float(dist) < CONTROL_MIN_DIST_PX:
                        continue
                    chosen = cand
                    break
                if chosen is not None:
                    break
        if chosen is None:
            unmatched += 1
            continue
        used_controls.add((vid, chosen[0], chosen[1], adm))
        matched.append({"admission": adm, "view": vid, "row": int(chosen[0]), "col": int(chosen[1]),
                        "matched_gap": {"view": vid, "row": row, "col": col, "admission": adm},
                        "distance_px": float(math.hypot(chosen[0] - row, chosen[1] - col))})
    if unmatched:
        raise W37Refusal(f"{unmatched} primary pixels without a matched control; refusing partial matching")

    # Pass 2: per-pixel evaluation fields for every selected pixel.
    amdp_cam: dict[int, dict[str, Any]] = {}

    def get_amdp_cam(vid: int) -> dict[str, Any]:
        if vid not in amdp_cam:
            hdr, _rec = load_sweep_records(LEGACY_DENSE / "depth" / f"{vid}.depth")
            amdp_cam[vid] = hdr
        return amdp_cam[vid]

    wanted: dict[int, list[dict[str, Any]]] = {}
    for adm, (vid, row, col) in selected_primary:
        wanted.setdefault(vid, []).append({"stratum": "primary_gap", "admission": adm,
                                           "view": vid, "row": row, "col": col})
    for adm, (vid, row, col) in selected_secondary:
        wanted.setdefault(vid, []).append({"stratum": "secondary_gap_sweep_accurate", "admission": adm,
                                           "view": vid, "row": row, "col": col})
    for mrec in matched:
        wanted.setdefault(mrec["view"], []).append(
            {"stratum": "control", "admission": mrec["admission"], "view": mrec["view"],
             "row": mrec["row"], "col": mrec["col"], "matched_gap": mrec["matched_gap"],
             "match_distance_px": mrec["distance_px"]})

    records_out: list[dict[str, Any]] = []
    voxel_native_f = voxel_native
    for vid in sorted(wanted):
        cam_ref = cams[vid]
        tz = truth_z[vid]
        has_truth_map = np.isfinite(tz)
        _hdr, sweep_rec = load_sweep_records(LEGACY_DENSE / "depth" / f"{vid}.depth")
        refined_depth, refined_valid = load_depth_valid(LEGACY_DENSE, "depth-refined", vid)
        _ld, leg_valid = load_depth_valid(LEGACY_DENSE, "depth-consistent", vid)
        _cd, cand_valid = load_depth_valid(CAND_DENSE, "depth-consistent", vid)
        height, width = refined_depth.shape
        cols_grid, rows_grid = np.meshgrid(np.arange(width), np.arange(height))
        dx = (cols_grid - cam_ref["cx_imp"]) / cam_ref["fx"]
        dy = (rows_grid - cam_ref["cy_imp"]) / cam_ref["fy"]
        ray_factor = np.sqrt(1.0 + dx * dx + dy * dy)
        src_ids = sources_by_view[vid]
        for item in wanted[vid]:
            row, col = item["row"], item["col"]
            sw_depth = float(sweep_rec["depth"][row, col])
            sw_valid = bool(sweep_rec["valid"][row, col])
            ref_depth = float(refined_depth[row, col])
            ref_valid = bool(refined_valid[row, col])
            tz_val = float(tz[row, col]) if has_truth_map[row, col] else None
            rf = float(ray_factor[row, col])

            def label(depth, valid, tau):
                if not valid:
                    return "invalid"
                if tz_val is None:
                    return "erroneous_no_surface"
                err = abs(depth - tz_val) * scale * rf
                return "accurate" if err <= tau else "erroneous"

            admission = item["admission"]
            # region from truth point (truth frame) by nearer analytic shell
            region = "no_surface"
            truth_point_truth_frame = None
            if tz_val is not None:
                T_nat = w36.backproject_points(cam_ref, np.array([float(col)]),
                                               np.array([float(row)]), np.array([tz_val]))[0]
                T_truth = w31.apply_sim3(T_nat.reshape(1, 3), alignment)[0]
                truth_point_truth_frame = [float(v) for v in T_truth]
                dm = abs(math.dist(T_truth, main_centre) - main_radius)
                ds = abs(math.dist(T_truth, small_centre) - small_radius)
                region = "main" if dm <= ds else "small"
            # winner / truth points in native frame
            Pw = w36.backproject_points(cam_ref, np.array([float(col)]), np.array([float(row)]),
                                        np.array([sw_depth if sw_valid else 0.0]))[0] if sw_valid else None
            sw_stage = "refinement_created_no_sweep"
            if sw_valid and Pw is not None:
                Pw_t = w31.apply_sim3(Pw.reshape(1, 3), alignment)[0]
                in_gap_sw = (gap_y[0] < float(Pw_t[1]) < gap_y[1]
                             and math.hypot(float(Pw_t[0]), float(Pw_t[2])) < 10.0)
                sw_label = label(sw_depth, sw_valid, TAU5_MM)
                if in_gap_sw:
                    sw_stage = "sweep_erroneous_in_gap"
                elif sw_label == "erroneous" or sw_label == "erroneous_no_surface":
                    sw_stage = "sweep_erroneous_off_gap"
                elif sw_label == "accurate":
                    sw_stage = "refinement_moved_accurate_sweep"
            Pt = None
            if tz_val is not None:
                Pt = w36.backproject_points(cam_ref, np.array([float(col)]), np.array([float(row)]),
                                            np.array([tz_val]))[0]
            ref_patch_truth = patch_truth_values(tz, row, col, 2)
            finite_ref = [v for v in ref_patch_truth if v is not None]
            src_eval = []
            for sid in src_ids:
                shdr = get_amdp_cam(sid)
                entry: dict[str, Any] = {"source_view": sid}
                for tag, P in (("winner", Pw), ("truth", Pt)):
                    if P is None:
                        entry[tag] = None
                        continue
                    u, v, z_src = project_amdp_point(shdr["params9"], shdr["R"], shdr["t"], P)
                    in_img = (math.isfinite(u) and math.isfinite(v) and z_src > 1e-6
                              and 0.0 <= u <= 511.0 and 0.0 <= v <= 511.0)
                    tz_at = truth_at(truth_z[sid], u, v) if in_img else None
                    if not in_img:
                        vis = "out_of_image"
                    elif tz_at is None:
                        vis = "no_truth_surface_at_projection"
                    elif abs(tz_at - z_src) <= 2.0 * voxel_native_f:
                        vis = "visible"
                    elif tz_at < z_src - 2.0 * voxel_native_f:
                        vis = "occluded_by_nearer_truth"
                    else:
                        vis = "truth_farther_than_point"
                    patch_vals = None
                    if in_img:
                        patch_vals = patch_truth_values(truth_z[sid], int(round(v)), int(round(u)), 2)
                    entry[tag] = {
                        "u": float(u) if math.isfinite(u) else None,
                        "v": float(v) if math.isfinite(v) else None,
                        "z_source_native": float(z_src),
                        "in_image": bool(in_img),
                        "truth_z_at_projection": tz_at,
                        "visibility": vis,
                        "patch_truth_finite_count": (sum(1 for x in patch_vals if x is not None)
                                                     if patch_vals is not None else None),
                        "patch_truth_range_native": (
                            float(max(x for x in patch_vals if x is not None)
                                  - min(x for x in patch_vals if x is not None))
                            if patch_vals is not None and any(x is not None for x in patch_vals) else None),
                    }
                src_eval.append(entry)
            records_out.append({
                "stratum": item["stratum"],
                "admission": admission,
                "view": vid,
                "row": row, "col": col,
                "matched_gap": item.get("matched_gap"),
                "match_distance_px": item.get("match_distance_px"),
                "sources": src_ids,
                "range_min_depth": float(get_amdp_cam(vid)["min_depth"]),
                "range_max_depth": float(get_amdp_cam(vid)["max_depth"]),
                "stored_sweep": {
                    "valid": sw_valid,
                    "depth": sw_depth,
                    "cost": float(sweep_rec["cost"][row, col]),
                    "cost2": float(sweep_rec["cost2"][row, col]),
                    "plane": int(sweep_rec["plane"][row, col]),
                    "support": int(sweep_rec["support"][row, col]),
                },
                "refined_depth": ref_depth,
                "refined_valid": ref_valid,
                "leg_valid": bool(leg_valid[row, col]),
                "cand_valid": bool(cand_valid[row, col]),
                "truth_z_ref_native": tz_val,
                "has_truth": tz_val is not None,
                "region": region,
                "truth_point_truth_frame_mm": truth_point_truth_frame,
                "sweep_earliest_stage_w36": sw_stage,
                "labels": {
                    "sweep_tau5": label(sw_depth, sw_valid, TAU5_MM),
                    "sweep_tau2vox": label(sw_depth, sw_valid, tau2vox_mm),
                    "refined_tau5": label(ref_depth, ref_valid, TAU5_MM),
                    "refined_tau2vox": label(ref_depth, ref_valid, tau2vox_mm),
                },
                "ref_patch_truth_finite_count": len(finite_ref),
                "ref_patch_truth_range_native": (float(max(finite_ref) - min(finite_ref))
                                                 if len(finite_ref) >= 2 else None),
                "sources_eval": src_eval,
            })

    records_out.sort(key=lambda r: (r["stratum"], r["admission"], r["view"], r["row"], r["col"]))
    selection_doc = {
        "schema": SCHEMA,
        "settings": {
            "planes": planes, "patch_radius": 2, "min_support": 1,
            "flat_variance_epsilon": 1e-8, "sources_per_view": 2,
            "voxel_native": voxel_native, "scale_native_to_mm": scale,
            "voxel_mm": voxel_mm, "tau5_mm": TAU5_MM, "tau2vox_mm": tau2vox_mm,
            "gap_y_mm": list(gap_y),
        },
        "populations": pop_counts,
        "tau2vox_populations": tau2_pop,
        "population_check": pop_check,
        "caps": {"primary_per_admission": CAP_PRIMARY_PER_ADMISSION,
                 "secondary_per_admission": CAP_SECONDARY_PER_ADMISSION},
        "selected_counts": {
            "primary_gap": len(selected_primary),
            "secondary_gap_sweep_accurate": len(selected_secondary),
            "control": len(matched),
        },
        "pixels": records_out,
    }
    write_json(evidence / "selected_pixels.json", selection_doc)
    summary = {
        "status": "selected",
        "pop_check": pop_check,
        "populations": pop_counts,
        "tau2vox_populations": tau2_pop,
        "selected_counts": selection_doc["selected_counts"],
        "seconds": time.monotonic() - started,
        "selected_pixels_sha256": sha256_file(evidence / "selected_pixels.json"),
    }
    write_json(evidence / "selection_summary.json", summary)
    print(json.dumps(summary, indent=2))
    return summary


# ---------------------------------------------------------------------------
# Stage: build-input
# ---------------------------------------------------------------------------

def stage_build_input(evidence: Path) -> dict[str, Any]:
    started = time.monotonic()
    selection_doc = load_json(evidence / "selected_pixels.json")
    pixels = selection_doc["pixels"]
    model_json = load_json(LEGACY_DENSE / "model.json")
    id_to_name = {int(v["id"]): v for v in model_json["views"]}
    images_dir = CONTROL_PATH.parent / "input/images"
    table = srgb8_linear_table()

    needed_views = sorted({p["view"] for p in pixels} | {s for p in pixels for s in p["sources"]})
    view_bytes: dict[int, bytes] = {}
    view_meta: dict[int, Any] = {}
    view_cam: dict[int, dict[str, Any]] = {}
    for vid in needed_views:
        hdr, _rec = load_sweep_records(LEGACY_DENSE / "depth" / f"{vid}.depth")
        view_cam[vid] = {"params9": hdr["params9"], "R": hdr["R"], "t": hdr["t"]}
        name = id_to_name[vid]["name"]
        img_path = images_dir / name
        if sha256_file(img_path) != id_to_name[vid]["sha256"]:
            raise W37Refusal(f"image sha mismatch for view {vid} {name}")
        from PIL import Image
        with Image.open(img_path) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
        if arr.shape != (hdr["height"], hdr["width"], 3):
            raise W37Refusal(f"image shape mismatch view {vid}: {arr.shape}")
        linear = table[arr]
        params9 = hdr["params9"]
        head = struct.pack("<QIII", vid, hdr["width"], hdr["height"], int(hdr["model"]))
        head += struct.pack("<9d", *params9)
        Rm = np.asarray(hdr["R"], dtype=float).ravel()
        tv = np.asarray(hdr["t"], dtype=float).ravel()
        head += struct.pack("<9d", *Rm.tolist())
        head += struct.pack("<3d", *tv.tolist())
        view_bytes[vid] = head + linear.astype("<f4").tobytes()
        view_meta[vid] = {"name": name, "sha256": id_to_name[vid]["sha256"],
                          "width": hdr["width"], "height": hdr["height"],
                          "model": int(hdr["model"]), "params9": params9,
                          "min_depth": hdr["min_depth"], "max_depth": hdr["max_depth"]}

    # Production-consistent exact-truth depths by analytic ray casting
    # (AMENDMENT-exact-truth.md): truth mesh in the native frame via the
    # same W31 Sim3 protocol as selection.
    reference = w31.load_reference(CONTROL_PATH.parent / "evaluation/reference-cameras.json")
    native = w31.load_native_model(MODEL_DIR)
    sim3 = w31.compute_sim3(MODEL_DIR, CONTROL_PATH.parent / "evaluation/reference-cameras.json",
                            native_by_name=native["by_name"], reference=reference)
    truth_vertices, truth_triangles, _info = w31.load_mesh_checked(
        CONTROL_PATH.parent / "evaluation/truth.ply", "truth")
    truth_native_arr = w31.invert_sim3(np.asarray(truth_vertices, dtype=float), sim3["alignment"])
    tris_verts = truth_native_arr[np.asarray(truth_triangles, dtype=int)]
    raycast_records = []
    exact_by_key: dict[tuple[int, int, int], float | None] = {}
    for p in pixels:
        cam = view_cam[p["view"]]
        rz = raycast_truth_camz(tris_verts, cam["params9"], cam["R"], cam["t"], p["col"], p["row"])
        exact_by_key[(p["view"], p["row"], p["col"])] = rz
        raycast_records.append({
            "view": p["view"], "row": p["row"], "col": p["col"], "stratum": p["stratum"],
            "raycast_z_native": rz, "raster_z_native": p["truth_z_ref_native"],
            "diff_native": (abs(rz - p["truth_z_ref_native"])
                            if (rz is not None and p["truth_z_ref_native"] is not None) else None),
        })
    write_json(evidence / "exact_truth_raycast.json", {"pixels": raycast_records})

    out_path = evidence / "probe_input.bin"
    blob = bytearray()
    blob += b"W37P"
    blob += struct.pack("<I", 1)
    blob += struct.pack("<I", len(needed_views))
    for vid in needed_views:
        blob += view_bytes[vid]
    blob += struct.pack("<I", len(pixels))
    for p in pixels:
        # C++ reads (refId, x=col, y=row)
        blob += struct.pack("<QII", p["view"], p["col"], p["row"])
        blob += struct.pack("<I", len(p["sources"]))
        for sid in p["sources"]:
            blob += struct.pack("<Q", sid)
        rz_key = exact_by_key[(p["view"], p["row"], p["col"])]
        exact = rz_key if rz_key is not None else float("nan")
        blob += struct.pack("<ddIIIdd", p["range_min_depth"], p["range_max_depth"],
                            64, 2, 1, 1e-8, float(exact))
    out_path.write_bytes(bytes(blob))
    manifest = {"views": {str(k): v for k, v in view_meta.items()},
                "n_pixels": len(pixels), "input_bytes": len(blob),
                "input_sha256": sha256_file(out_path), "seconds": time.monotonic() - started}
    write_json(evidence / "probe_input_manifest.json", manifest)
    print(json.dumps(manifest, indent=2)[:2000])
    return manifest


# ---------------------------------------------------------------------------
# Probe output parsing + Stage: attribute
# ---------------------------------------------------------------------------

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


def parse_probe_output(path: Path) -> list[dict[str, Any]]:
    data = path.read_bytes()
    r = Reader(data)
    if r.text(4) != b"W37O":
        raise W37Refusal("bad probe output magic")
    version = r.take("<I")
    if version != 1:
        raise W37Refusal("bad probe output version")
    n = r.take("<I")
    out = []
    for _ in range(n):
        view, col, row = r.take("<QII")  # C++ writes (refId, x=col, y=row)
        status = r.take("<B")
        winner_plane = r.take("<I")
        winner_cost, winner_second, winner_depth = r.take("<ddd")
        winner_support = r.take("<I")
        patch_mean, patch_var = r.take("<dd")
        plane_count = r.take("<I")
        planes = []
        for _k in range(plane_count):
            depth, cost, support, occluded = r.take("<ddII")
            planes.append({"depth": depth, "cost": cost if support else None,
                           "support": support, "occluded": occluded})
        n_src = r.take("<I")
        per_source = []
        for _s in range(n_src):
            src_planes = []
            for _k in range(plane_count):
                cost, support, occluded = r.take("<dII")
                src_planes.append({"cost": cost if support else None,
                                   "support": support, "occluded": occluded})
            per_source.append(src_planes)
        has_exact = r.take("<B")
        exact = None
        exact_per_source = []
        if has_exact:
            ecost, esup, eocc = r.take("<dII")
            exact = {"cost": ecost if esup else None, "support": esup, "occluded": eocc}
            for _s in range(n_src):
                cost, support, occluded = r.take("<dII")
                exact_per_source.append({"cost": cost if support else None,
                                         "support": support, "occluded": occluded})
        out.append({"view": view, "row": row, "col": col, "status": status,
                    "winner_plane": winner_plane, "winner_cost": winner_cost,
                    "winner_second": winner_second, "winner_depth": winner_depth,
                    "winner_support": winner_support, "patch_mean": patch_mean,
                    "patch_variance": patch_var, "planes": planes,
                    "per_source": per_source, "exact": exact,
                    "exact_per_source": exact_per_source})
    if r.off != len(data):
        raise W37Refusal(f"probe output trailing bytes {len(data) - r.off}")
    return out


def nearest_plane_index(depths: list[float], z: float) -> int:
    return min(range(len(depths)), key=lambda i: (abs(depths[i] - z), i))


def median_of(values: list[float]) -> float | None:
    vals = sorted(v for v in values if v is not None and math.isfinite(v))
    if not vals:
        return None
    m = len(vals) // 2
    return vals[m] if len(vals) % 2 else 0.5 * (vals[m - 1] + vals[m])


def tally_background(records: list[dict[str, Any]], keys: list[str]) -> dict[str, Any]:
    counts: dict[str, int] = {}
    for rec in records:
        k = "|".join(str(rec[k]) for k in keys)
        counts[k] = counts.get(k, 0) + 1
    return dict(sorted(counts.items()))


def stage_attribute(evidence: Path) -> dict[str, Any]:
    started = time.monotonic()
    selection_doc = load_json(evidence / "selected_pixels.json")
    pixels = selection_doc["pixels"]
    voxel_native = float(selection_doc["settings"]["voxel_native"])
    probe_records = parse_probe_output(evidence / "probe_output.bin")
    by_key = {(r["view"], r["row"], r["col"]): r for r in probe_records}
    if len(by_key) != len(pixels):
        raise W37Refusal("probe output pixel count mismatch")
    raycast_path = evidence / "exact_truth_raycast.json"
    raycast_map: dict[tuple[int, int, int], float | None] = {}
    if raycast_path.is_file():
        for rec in load_json(raycast_path)["pixels"]:
            raycast_map[(rec["view"], rec["row"], rec["col"])] = rec["raycast_z_native"]

    enriched: list[dict[str, Any]] = []
    n_parity_mismatch = 0
    mismatch_examples = []
    for p in pixels:
        key = (p["view"], p["row"], p["col"])
        pr = by_key.get(key)
        if pr is None:
            raise W37Refusal(f"missing probe record {key}")
        st = p["stored_sweep"]
        ok = parity_ok(probe_status=pr["status"], probe_plane=pr["winner_plane"],
                       probe_support=pr["winner_support"], probe_depth=pr["winner_depth"],
                       probe_cost=pr["winner_cost"], probe_second=pr["winner_second"],
                       stored_valid=st["valid"], stored_plane=st["plane"],
                       stored_support=st["support"], stored_depth=st["depth"],
                       stored_cost=st["cost"], stored_second=st["cost2"])
        if not ok:
            n_parity_mismatch += 1
            if len(mismatch_examples) < 20:
                mismatch_examples.append({"view": p["view"], "row": p["row"], "col": p["col"],
                                          "stratum": p["stratum"], "probe_status": pr["status"],
                                          "probe_plane": pr["winner_plane"], "stored_plane": st["plane"],
                                          "probe_support": pr["winner_support"],
                                          "stored_support": st["support"],
                                          "probe_depth": pr["winner_depth"], "stored_depth": st["depth"],
                                          "probe_cost": pr["winner_cost"] if pr["status"] == 2 else None,
                                          "stored_cost": st["cost"]})
        depths = [pl["depth"] for pl in pr["planes"]]
        winner_cost = pr["winner_cost"] if pr["status"] == 2 else None
        margin = (pr["winner_second"] - pr["winner_cost"]) if pr["status"] == 2 else None
        has_truth_raster = p["has_truth"]
        tz_raster = p["truth_z_ref_native"]
        # Exact-truth depth for scoring/classification: production-ray
        # raycast when available (AMENDMENT-exact-truth.md), else raster.
        tz = raycast_map.get(key, tz_raster) if key in raycast_map else tz_raster
        has_truth = tz is not None
        nearest_idx = (nearest_plane_index(depths, tz)
                       if (has_truth and tz is not None and depths) else None)
        nearest = pr["planes"][nearest_idx] if nearest_idx is not None else None
        exact = pr.get("exact")
        # patch straddle flag (frozen): ref patch + any chosen-source patch at truth/winner,
        # from the finite-count/range fields frozen at selection time
        ref_straddle = (1 <= p["ref_patch_truth_finite_count"] <= 24) or (
            p["ref_patch_truth_range_native"] is not None
            and p["ref_patch_truth_range_native"] > 2.0 * voxel_native)
        src_straddle = False
        for se in p["sources_eval"]:
            for tag in ("truth", "winner"):
                e = se.get(tag)
                if e and e.get("patch_truth_finite_count") is not None:
                    if 1 <= e["patch_truth_finite_count"] <= 24:
                        src_straddle = True
                    if (e.get("patch_truth_range_native") is not None
                            and e["patch_truth_range_native"] > 2.0 * voxel_native):
                        src_straddle = True
        patch_flag = bool(ref_straddle or src_straddle)
        category = None
        if p["stratum"] == "primary_gap" and ok and has_truth is not None:
            category = attribution_category(
                has_truth=has_truth, truth_z=tz,
                zmin=p["range_min_depth"], zmax=p["range_max_depth"],
                exact_support=(exact["support"] if exact else 0),
                exact_cost=(exact["cost"] if exact else None),
                winner_cost=winner_cost if winner_cost is not None else math.inf,
                nearest_cost=(nearest["cost"] if nearest else None),
                nearest_support=(nearest["support"] if nearest else 0),
                patch_straddle=patch_flag)
        truth_vis = [se["truth"]["visibility"] if se.get("truth") else None for se in p["sources_eval"]]
        winner_vis = [se["winner"]["visibility"] if se.get("winner") else None for se in p["sources_eval"]]
        # per-source support at winner / exact truth
        def src_support_at(plane_idx):
            if plane_idx is None or pr["status"] != 2 and plane_idx is None:
                return None
            return [pr["per_source"][si][plane_idx]["support"] if si < len(pr["per_source"]) else None
                    for si in range(len(p["sources"]))]
        enriched.append({
            "stratum": p["stratum"], "admission": p["admission"], "view": p["view"],
            "row": p["row"], "col": p["col"], "region": p["region"],
            "parity_ok": ok, "category": category,
            "probe_status": pr["status"], "winner_plane": pr["winner_plane"] if pr["status"] == 2 else None,
            "winner_depth": pr["winner_depth"] if pr["status"] == 2 else None,
            "winner_cost": winner_cost, "winner_second": pr["winner_second"] if pr["status"] == 2 else None,
            "margin": margin, "winner_support": pr["winner_support"] if pr["status"] == 2 else None,
            "cost_diff_abs": (abs(pr["winner_cost"] - st["cost"]) if pr["status"] == 2 else None),
            "second_cost_diff_abs": (abs(pr["winner_second"] - st["cost2"]) if pr["status"] == 2 else None),
            "patch_variance": pr["patch_variance"],
            "stored_depth": st["depth"], "stored_plane": st["plane"],
            "truth_z": tz, "has_truth": has_truth,
            "raster_z": tz_raster, "has_truth_raster": has_truth_raster,
            "nearest_plane": nearest_idx,
            "nearest_cost": nearest["cost"] if nearest else None,
            "nearest_support": nearest["support"] if nearest else None,
            "exact_cost": exact["cost"] if exact else None,
            "exact_support": exact["support"] if exact else None,
            "winner_equals_nearest_truth_plane": (pr["winner_plane"] == nearest_idx)
                if (pr["status"] == 2 and nearest_idx is not None) else None,
            "patch_straddle": patch_flag,
            "ref_patch_straddle": bool(ref_straddle),
            "source_patch_straddle": bool(src_straddle),
            "support_at_truth_less_than_winner": (
                (exact["support"] < pr["winner_support"])
                if (exact and pr["status"] == 2) else None),
            "truth_visibility_in_chosen_sources": truth_vis,
            "winner_visibility_in_chosen_sources": winner_vis,
            "truth_occluded_or_out_in_all_chosen_sources": (
                all(v in ("occluded_by_nearer_truth", "out_of_image",
                          "no_truth_surface_at_projection") for v in truth_vis)
                if truth_vis and has_truth else None),
            "winner_support_per_source": src_support_at(pr["winner_plane"] if pr["status"] == 2 else None),
            "exact_support_per_source": [e["support"] for e in pr["exact_per_source"]] if exact else None,
            "winner_cost_per_source": [pr["per_source"][si][pr["winner_plane"]]["cost"]
                                       for si in range(len(pr["per_source"]))]
                if pr["status"] == 2 else None,
            "exact_cost_per_source": [e["cost"] for e in pr["exact_per_source"]] if exact else None,
            "labels": p["labels"],
            "range_min_depth": p["range_min_depth"], "range_max_depth": p["range_max_depth"],
        })

    total_traced = len(enriched)
    mismatch_fraction = n_parity_mismatch / total_traced if total_traced else 1.0
    fail_closed = mismatch_fraction > PARITY_FAIL_FRACTION
    primary_ok = [r for r in enriched if r["stratum"] == "primary_gap" and r["parity_ok"]]
    controls_ok = [r for r in enriched if r["stratum"] == "control" and r["parity_ok"]]
    secondary_ok = [r for r in enriched if r["stratum"] == "secondary_gap_sweep_accurate" and r["parity_ok"]]

    def cost_summary(recs):
        return {
            "n": len(recs),
            "winner_cost_median": median_of([r["winner_cost"] for r in recs if r["winner_cost"] is not None]),
            "exact_cost_median": median_of([r["exact_cost"] for r in recs if r["exact_cost"] is not None]),
            "margin_median": median_of([r["margin"] for r in recs if r["margin"] is not None]),
            "winner_support_counts": tally_background(
                [{"s": r["winner_support"]} for r in recs], ["s"]),
            "exact_beats_winner": sum(1 for r in recs if r["exact_cost"] is not None
                                      and r["winner_cost"] is not None and r["exact_cost"] < r["winner_cost"] - 1e-12),
            "exact_ties_winner": sum(1 for r in recs if r["exact_cost"] is not None
                                     and r["winner_cost"] is not None and abs(r["exact_cost"] - r["winner_cost"]) <= 1e-9),
            "exact_loses_to_winner": sum(1 for r in recs if r["exact_cost"] is not None
                                         and r["winner_cost"] is not None and r["exact_cost"] > r["winner_cost"] + 1e-9),
            "patch_straddle": sum(1 for r in recs if r["patch_straddle"]),
            "support_at_truth_less_than_winner": sum(1 for r in recs if r["support_at_truth_less_than_winner"]),
            "truth_occluded_or_out_in_all_sources": sum(
                1 for r in recs if r["truth_occluded_or_out_in_all_chosen_sources"]),
            "winner_plane_equals_nearest_truth_plane": sum(
                1 for r in recs if r["winner_equals_nearest_truth_plane"]),
        }

    cost_diffs = [r["cost_diff_abs"] for r in enriched if r["cost_diff_abs"] is not None]
    second_diffs = [r["second_cost_diff_abs"] for r in enriched if r["second_cost_diff_abs"] is not None]
    margins_all = [r["margin"] for r in enriched if r["margin"] is not None]
    audit: dict[str, Any] = {
        "schema": SCHEMA,
        "parity": {
            "cost_diff_max": max(cost_diffs) if cost_diffs else None,
            "cost_diff_median": median_of(cost_diffs),
            "second_cost_diff_max": max(second_diffs) if second_diffs else None,
            "cost_tolerance_abs": PARITY_COST_TOL,
            "min_winner_margin": min(margins_all) if margins_all else None,
            "pixels_with_margin_le_1e6": sum(1 for m in margins_all if m <= 1e-6),
            "total_traced": total_traced,
            "primary": sum(1 for r in enriched if r["stratum"] == "primary_gap"),
            "control": sum(1 for r in enriched if r["stratum"] == "control"),
            "secondary": sum(1 for r in enriched if r["stratum"] == "secondary_gap_sweep_accurate"),
            "mismatches": n_parity_mismatch,
            "mismatch_fraction": mismatch_fraction,
            "fail_closed_threshold": PARITY_FAIL_FRACTION,
            "fail_closed": fail_closed,
            "mismatch_examples": mismatch_examples,
            "by_stratum": {
                s: {"n": sum(1 for r in enriched if r["stratum"] == s),
                    "mismatches": sum(1 for r in enriched if r["stratum"] == s and not r["parity_ok"])}
                for s in ("primary_gap", "control", "secondary_gap_sweep_accurate")},
        },
        "seconds": time.monotonic() - started,
    }
    if not fail_closed:
        audit["primary_attribution"] = {
            "n_parity_ok": len(primary_ok),
            "categories": tally_background([{**r, "category": r["category"]} for r in primary_ok], ["category"]),
            "by_admission": {
                adm: tally_background([r for r in primary_ok if r["admission"] == adm], ["category"])
                for adm in ("legacy", "extra")},
            "by_region": {
                reg: tally_background([r for r in primary_ok if r["region"] == reg], ["category"])
                for reg in sorted({r["region"] for r in primary_ok})},
            "by_admission_region": tally_background(primary_ok, ["admission", "region", "category"]),
            "flags": {
                "patch_straddle": sum(1 for r in primary_ok if r["patch_straddle"]),
                "ref_patch_straddle": sum(1 for r in primary_ok if r["ref_patch_straddle"]),
                "source_patch_straddle": sum(1 for r in primary_ok if r["source_patch_straddle"]),
                "support_at_truth_less_than_winner": sum(
                    1 for r in primary_ok if r["support_at_truth_less_than_winner"]),
                "truth_occluded_or_out_in_all_chosen_sources": sum(
                    1 for r in primary_ok if r["truth_occluded_or_out_in_all_chosen_sources"]),
                "has_no_truth_on_ray": sum(1 for r in primary_ok if not r["has_truth"]),
            },
            "cost_summary": cost_summary(primary_ok),
            "winner_support_per_source_patterns": tally_background(
                [{"p": ",".join(str(x) for x in (r["winner_support_per_source"] or []))}
                 for r in primary_ok], ["p"]),
            "exact_support_per_source_patterns": tally_background(
                [{"p": ",".join(str(x) for x in (r["exact_support_per_source"] or []))}
                 for r in primary_ok], ["p"]),
        }
        audit["controls_contrast"] = {
            "n_parity_ok": len(controls_ok),
            "cost_summary": cost_summary(controls_ok),
            "by_admission_region": tally_background(controls_ok, ["admission", "region"]),
            "label_flips_tau2vox": sum(1 for r in controls_ok
                                       if r["labels"]["sweep_tau2vox"] != "accurate"),
        }
        audit["secondary_gap_sweep_accurate"] = {
            "n_parity_ok": len(secondary_ok),
            "cost_summary": cost_summary(secondary_ok),
            "label_flips_tau2vox_sweep_erroneous": sum(
                1 for r in secondary_ok if r["labels"]["sweep_tau2vox"] == "erroneous"),
        }
        audit["label_sensitivity"] = {
            "tau2vox_mm": TAU2VOX_MM,
            "primary_sweep_label_tau2vox": tally_background(primary_ok, ["admission"]) | {},
            "primary_all_erroneous_tau2vox_by_construction": True,
            "controls_sweep_tau2vox": {
                lab: sum(1 for r in enriched if r["stratum"] == "control" and r["labels"]["sweep_tau2vox"] == lab)
                for lab in ("accurate", "erroneous", "erroneous_no_surface", "invalid")},
            "secondary_sweep_tau2vox": {
                lab: sum(1 for r in enriched if r["stratum"] == "secondary_gap_sweep_accurate"
                         and r["labels"]["sweep_tau2vox"] == lab)
                for lab in ("accurate", "erroneous", "erroneous_no_surface", "invalid")},
            "tau2vox_populations_from_selection": selection_doc.get("tau2vox_populations"),
            "raycast_vs_raster": {
                "both_hit": sum(1 for r in enriched if r["has_truth"] and r["has_truth_raster"]),
                "raycast_only": sum(1 for r in enriched if r["has_truth"] and not r["has_truth_raster"]),
                "raster_only": sum(1 for r in enriched if not r["has_truth"] and r["has_truth_raster"]),
                "neither": sum(1 for r in enriched if not r["has_truth"] and not r["has_truth_raster"]),
                "abs_diff_native_median": median_of(
                    [abs(r["truth_z"] - r["raster_z"]) for r in enriched
                     if r["truth_z"] is not None and r["raster_z"] is not None]),
                "abs_diff_native_max": max(
                    [abs(r["truth_z"] - r["raster_z"]) for r in enriched
                     if r["truth_z"] is not None and r["raster_z"] is not None], default=None),
            },
        }
    audit["pixels"] = enriched
    write_json(evidence / "audit.json", audit)
    print(json.dumps({k: v for k, v in audit.items() if k != "pixels"}, indent=2)[:6000])
    if fail_closed:
        print("W37 FAIL CLOSED: parity mismatch fraction above frozen threshold")
        return audit
    return audit


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["select", "build-input", "attribute"])
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    args = parser.parse_args()
    t0 = time.monotonic()
    try:
        if args.stage == "select":
            stage_select(args.evidence)
        elif args.stage == "build-input":
            stage_build_input(args.evidence)
        elif args.stage == "attribute":
            audit = stage_attribute(args.evidence)
            print(f"attribute wall: {time.monotonic() - t0:.3f}s fail_closed={audit['parity']['fail_closed']}")
            return 3 if audit["parity"]["fail_closed"] else 0
    except W37Refusal as exc:
        print(f"W37 refusal: {exc}", file=sys.stderr)
        return 4
    print(f"{args.stage} wall: {time.monotonic() - t0:.3f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
