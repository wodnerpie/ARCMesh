#!/usr/bin/env python3
"""W36 evaluation-only signed-residual audit for one fresh thin-gap fixture.

Reads one retained W34 paired run (legacy + geo-independent candidate arms
sharing byte-identical sweep/refine upstream; one align, unchanged camera
gates already enforced by the W34 runner) and measures, post hoc only:

* the signed along-reference-ray residual ``s_j = (Q_j - P) . u_ref``
  (W35 definition, mm via the single Sim3 scale) and the signed camera-z
  residual ``neighbourZ_j - candidateZ_j`` (mm), pooled over production-
  agreeing views for accurate refined pixels in legacy-kept and
  scarce (W34 extra-admitted) supports, by truth region, normalised by
  the RAW local plane spacing and by the voxel size;
* erroneous refined observations whose backprojected point lies in the
  analytic gap cylinder, classified per admission class (legacy-kept,
  W34 extra, rejected by both) as correlated shared false depths
  (a distinct-centre agreeing view whose bilinear depth is itself
  erroneous against first-hit truth), independent protrusions (no shared
  erroneous agreement, but a co-visible accurate mismatch/occluded view),
  or ambiguous (accurate agreement contradicting the erroneous label, or
  no usable co-visible/shared evidence);
* a production vote mirror (legacy rule from W32/W34) checked against the
  actual retained legacy consistent maps on every refined-valid pixel;
* the earliest retained stage (sweep vs refinement) at which admitted
  erroneous gap depths first appear, and TSDF-field support for them;
* gap bridge presence per arm at 1x/2x voxel (W34 runner metrics on the
  hash-verified meshes).

Labels are frozen: accurate iff the along-ray distance to the first-hit
truth surface on the same native pixel ray is <= 2*voxel_mm (the existing
agreement-tolerance scale); no threshold is fitted to this fixture.
Evaluation geometry/reference poses are read only after the retained run
exists.  No reconstruction is rerun and no production code is touched.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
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
import w34_geometric_runner as w34  # noqa: E402

SCHEMA = "arcmesh-w36-signed-residual-audit-v1"
W34_BINARY = Path("D:/ARCMesh/W34-geometric-independence-20261212/bin/arcmesh.exe")
W34_BINARY_SHA256 = "3507cc27d613f6537c1df982321965c2b3a739713998ae43ddf0d687fcc6fb9e"
LABEL_TOL_VOXELS = 2.0
NEAR_EPS = 1e-9

# vote codes
V_NONE, V_AGREE, V_OCCLUDED, V_MISMATCH = 0, 1, 2, 3


class AuditRefusal(RuntimeError):
    def __init__(self, code: str, reason: str, **details: Any) -> None:
        super().__init__(code, reason)
        self.code = code
        self.reason = reason
        self.details = details


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path, what: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as error:
        raise AuditRefusal("json_invalid", f"cannot read {what}: {error}",
                           path=str(path)) from error


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True,
                               allow_nan=False) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Pure helpers (analytic tests cover these; frozen before the fixture run)
# ---------------------------------------------------------------------------

def raw_spacing_native(z: float, zmin: float, zmax: float, planes: int):
    """RAW local plane spacing z^2(1/zmin-1/zmax)/(planes-1), or None when
    the production formula is invalid (no max() with the fallback here)."""
    if not (z > 0 and math.isfinite(z) and zmin > 0 and zmax > zmin
            and math.isfinite(zmin) and math.isfinite(zmax) and planes >= 2):
        return None
    spacing = z * z * (1.0 / zmin - 1.0 / zmax) / (planes - 1)
    if not math.isfinite(spacing) or spacing <= 0:
        return None
    return spacing


def production_agree_tol(z: float, zmin: float, zmax: float, planes: int,
                         fallback: float) -> float:
    """Production local tolerance: max(fallback, raw spacing) (W32 mirror)."""
    spacing = raw_spacing_native(z, zmin, zmax, planes)
    return fallback if spacing is None else max(fallback, spacing)


def classify_vote(candidate_z: float, neighbour_z: float, tol: float) -> str:
    return w32.classify_consistency_vote(candidate_z, neighbour_z, tol)


def camera_forward_world(cam_R_wc: Any) -> np.ndarray:
    """World forward axis of a camera: third row of R_wc."""
    return np.asarray(cam_R_wc, dtype=float)[2, :]


def ray_conversion_factor(P, C_ref, C_j, cam_R_wc_j) -> float:
    """cos(theta)/(f_j . r_j): converts a camera-z difference in view j to
    the signed difference along the reference ray (W35 METHOD algebra)."""
    P = np.asarray(P, dtype=float)
    u_ref = P - np.asarray(C_ref, dtype=float)
    u_ref = u_ref / np.linalg.norm(u_ref)
    r = P - np.asarray(C_j, dtype=float)
    r = r / np.linalg.norm(r)
    f = camera_forward_world(cam_R_wc_j)
    denom = float(f @ r)
    return float(u_ref @ r) / denom if denom != 0.0 else math.nan


def signed_residual_native(P, C_ref, Q) -> float:
    """s = (Q-P).u_ref in native units (u_ref unit(P-C_ref))."""
    P = np.asarray(P, dtype=float)
    Q = np.asarray(Q, dtype=float)
    u = P - np.asarray(C_ref, dtype=float)
    u = u / np.linalg.norm(u)
    return float((Q - P) @ u)


def label_accuracy(ray_error_mm, has_truth: bool, label_tol_mm: float) -> str:
    if not has_truth:
        return "erroneous_no_surface"
    return "accurate" if ray_error_mm <= label_tol_mm else "erroneous"


def in_gap_cylinder(point_truth, gap_y, radial_max: float) -> bool:
    x, y, z = (float(point_truth[0]), float(point_truth[1]), float(point_truth[2]))
    return gap_y[0] < y < gap_y[1] and math.hypot(x, z) < radial_max


def assign_shell_region(point_truth, main_centre, main_radius,
                        small_centre, small_radius) -> str:
    dm = abs(math.dist(point_truth, main_centre) - main_radius)
    ds = abs(math.dist(point_truth, small_centre) - small_radius)
    return "main" if dm <= ds else "small"


def region_groups(region: str, y_truth: float) -> list[str]:
    """Frozen diagnostic region groups for one accurate truth point."""
    groups = ["all", region]
    if region == "main" and y_truth <= -60.0:
        groups.append("main_pole")
    if region == "main" and y_truth >= 60.0:
        groups.append("main_gap_adjacent")
    if region == "small" and y_truth <= 90.0:
        groups.append("small_gap_adjacent")
    return groups


def dedup_centre_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One record per distinct centre, production centre-vote priority
    mismatch > agreement > occluded > none (W33/W34 grouping)."""
    priority = {"mismatch": 0, "agreement": 1, "occluded": 2, "none": 3}
    best: dict[Any, dict[str, Any]] = {}
    for rec in records:
        key = rec["centre_id"]
        cur = best.get(key)
        if cur is None or priority[str(rec["vote"])] < priority[str(cur["vote"])]:
            best[key] = rec
    return list(best.values())


def classify_gap_candidate_from_views(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Frozen gap classification from per-view records
    {centre_id, vote, q_label in accurate/erroneous/erroneous_no_surface/
    unsupported}.  Distinct centres only."""
    deduped = dedup_centre_records(records)
    agree_err = sum(1 for r in deduped if r["vote"] == "agreement"
                    and r["q_label"] in ("erroneous", "erroneous_no_surface"))
    agree_acc = sum(1 for r in deduped if r["vote"] == "agreement"
                    and r["q_label"] == "accurate")
    covis_acc = sum(1 for r in deduped if r["vote"] in ("mismatch", "occluded")
                    and r["q_label"] == "accurate")
    return classify_gap_candidate(agree_erroneous=agree_err,
                                  agree_accurate=agree_acc,
                                  covisible_accurate=covis_acc)


def classify_gap_candidate(*, agree_erroneous: int, agree_accurate: int,
                           covisible_accurate: int) -> dict[str, Any]:
    mixed = bool(agree_erroneous >= 1 and covisible_accurate >= 1)
    if agree_erroneous >= 1:
        category = "correlated_shared_erroneous"
    elif agree_accurate >= 1:
        category = "ambiguous_accurate_agreement"
    elif covisible_accurate >= 1:
        category = "independent_protrusion"
    else:
        category = "ambiguous_unsupported"
    return {"category": category, "mixed_shared_and_covisible": mixed,
            "agree_erroneous_centres": int(agree_erroneous),
            "agree_accurate_centres": int(agree_accurate),
            "covisible_accurate_centres": int(covisible_accurate)}


def earliest_stage_category(*, sweep_valid: bool, sweep_accurate: bool,
                            sweep_in_gap: bool, sweep_erroneous: bool) -> str:
    """Earliest retained stage where the erroneous depth is present."""
    if not sweep_valid:
        return "refinement_created_no_sweep"
    if sweep_in_gap:
        return "sweep_erroneous_in_gap"
    if sweep_erroneous:
        return "sweep_erroneous_off_gap"
    if sweep_accurate:
        return "refinement_moved_accurate_sweep"
    return "sweep_valid_other"  # unreachable given the flags above


def distribution_stats(values, spacing_mm=None, voxel_mm=None) -> dict[str, Any]:
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    out: dict[str, Any] = {"n": int(vals.size)}
    if vals.size == 0:
        out.update({"mean_bias": None, "sigma": None, "median": None,
                    "robust_scale_mad": None, "q01": None, "q05": None,
                    "q25": None, "q75": None, "q95": None, "q99": None})
        return out
    qs = np.quantile(vals, [0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99])
    median = float(qs[3])
    mad = float(np.median(np.abs(vals - median)))
    out.update({
        "mean_bias": float(np.mean(vals)),
        "sigma": float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0,
        "median": median,
        "robust_scale_mad": 1.4826 * mad,
        "q01": float(qs[0]), "q05": float(qs[1]), "q25": float(qs[2]),
        "q50": median,
        "q75": float(qs[4]), "q95": float(qs[5]), "q99": float(qs[6]),
    })
    if spacing_mm is not None:
        sp = np.asarray(spacing_mm, dtype=float)
        ok = np.isfinite(sp) & (sp > 0) & np.isfinite(np.asarray(values, dtype=float))
        if ok.size == vals.size and int(np.count_nonzero(ok)) > 0:
            ratio = np.abs(vals[ok]) / sp[ok]
            out["abs_ratio_to_raw_spacing"] = {
                "n": int(ratio.size),
                "q50": float(np.quantile(ratio, 0.50)),
                "q90": float(np.quantile(ratio, 0.90)),
                "q95": float(np.quantile(ratio, 0.95)),
            }
        out["n_spacing_valid"] = int(np.count_nonzero(ok)) if ok.size == vals.size else 0
    if voxel_mm is not None and voxel_mm > 0:
        ratio = np.abs(vals) / float(voxel_mm)
        out["abs_ratio_to_voxel"] = {
            "q50": float(np.quantile(ratio, 0.50)),
            "q90": float(np.quantile(ratio, 0.90)),
            "q95": float(np.quantile(ratio, 0.95)),
        }
    return out


def gap_bridge_summary(gap_metrics_doc: dict[str, Any] | None) -> dict[str, Any]:
    if not gap_metrics_doc:
        return {"bridge_1x": None, "bridge_2x": None}
    bridge = gap_metrics_doc.get("bridge") or {}
    return {
        "bridge_1x": bool((bridge.get("1x_voxel") or {}).get("bridge")),
        "bridge_2x": bool((bridge.get("2x_voxel") or {}).get("bridge")),
        "gap_vertices": gap_metrics_doc.get("gap_vertices"),
        "slab_crossing_triangles": gap_metrics_doc.get("slab_crossing_triangles"),
        "voxel_mm": gap_metrics_doc.get("voxel_mm"),
    }


# ---------------------------------------------------------------------------
# Vectorised camera / sampling helpers (native imported PINHOLE frame)
# ---------------------------------------------------------------------------

def project_points(cam: dict[str, Any], P: np.ndarray):
    Xc = P @ cam["R_wc"].T + cam["t"]
    z = Xc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = cam["fx"] * Xc[:, 0] / z + cam["cx_imp"]
        v = cam["fy"] * Xc[:, 1] / z + cam["cy_imp"]
    return u, v, z


def backproject_points(cam: dict[str, Any], u, v, depth) -> np.ndarray:
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    depth = np.asarray(depth, dtype=float)
    cam_point = np.stack([(u - cam["cx_imp"]) / cam["fx"] * depth,
                          (v - cam["cy_imp"]) / cam["fy"] * depth,
                          depth], axis=1)
    return (cam_point - cam["t"]) @ cam["R_wc"]


def bilinear_sample(depth: np.ndarray, valid: np.ndarray, u, v):
    """Production 2x2 bilinear over valid entries (W32 mirror, vectorised).
    Returns neighbourZ, zmin, zmax, wsum, inside."""
    H, W = depth.shape
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    inside = (np.isfinite(u) & np.isfinite(v) & (u >= 0.0) & (u <= W - 1.0)
              & (v >= 0.0) & (v <= H - 1.0))
    x0 = np.clip(np.floor(np.where(inside, u, 0.0)).astype(int), 0, W - 1)
    y0 = np.clip(np.floor(np.where(inside, v, 0.0)).astype(int), 0, H - 1)
    x1 = np.minimum(x0 + 1, W - 1)
    y1 = np.minimum(y0 + 1, H - 1)
    fx = np.where(inside, u, 0.0) - x0
    fy = np.where(inside, v, 0.0) - y0
    total = np.zeros(u.shape, dtype=float)
    wsum = np.zeros(u.shape, dtype=float)
    zmin = np.full(u.shape, np.inf)
    zmax = np.full(u.shape, -np.inf)
    for xx, wx in ((x0, 1.0 - fx), (x1, fx)):
        for yy, wy in ((y0, 1.0 - fy), (y1, fy)):
            wgt = wx * wy
            m = valid[yy, xx]
            if np.any(m):
                dvals = np.where(m, depth[yy, xx], 0.0)
                total = np.where(m, total + wgt * dvals, total)
                wsum = np.where(m, wsum + wgt, wsum)
                zmin = np.where(m, np.minimum(zmin, dvals), zmin)
                zmax = np.where(m, np.maximum(zmax, dvals), zmax)
    with np.errstate(divide="ignore", invalid="ignore"):
        neigh = np.where(wsum > 0, total / np.where(wsum > 0, wsum, 1.0), np.nan)
    zmin = np.where(np.isfinite(zmin), zmin, np.nan)
    zmax = np.where(np.isfinite(zmax), zmax, -np.inf)
    zmax = np.where(np.isfinite(zmax), zmax, np.nan)
    return neigh, zmin, zmax, wsum, inside


def spacing_array(z, zmin: float, zmax: float, planes: int):
    """RAW spacing (native) for an array of candidate z; NaN when invalid."""
    z = np.asarray(z, dtype=float)
    if not (zmin > 0 and zmax > zmin and math.isfinite(zmin)
            and math.isfinite(zmax) and planes >= 2):
        return np.full(z.shape, np.nan)
    sp = z * z * (1.0 / zmin - 1.0 / zmax) / (planes - 1)
    return np.where((z > 0) & np.isfinite(z) & np.isfinite(sp) & (sp > 0), sp, np.nan)


# ---------------------------------------------------------------------------
# Retained artifact loading
# ---------------------------------------------------------------------------

def load_amdp_arrays(path: Path):
    hdr = w32.parse_amdp_header(path)
    count = hdr["pixel_count"]
    payload = np.memmap(path, dtype=w32.AMDP_RECORD_DT, mode="r",
                        offset=hdr["header_end"], shape=(count,))
    depth = np.array(payload["depth"], dtype=float).reshape(hdr["height"], hdr["width"])
    valid = np.array(payload["valid"]).reshape(hdr["height"], hdr["width"]).astype(bool)
    valid &= depth > 0.0
    # payload checksum (numba FNV-1a via W32 when available)
    stored = struct.unpack_from(
        "<Q", np.fromfile(path, dtype=np.uint8,
                          offset=hdr["header_end"] + count * 41, count=8).tobytes(), 0)[0]
    raw = np.memmap(path, dtype=np.uint8, mode="r", offset=hdr["header_end"],
                    shape=(count * 41,))
    checksum_ok = bool(w32.fnv1a(raw) == stored)
    return depth, valid, hdr, checksum_ok


def parse_amts_fast(path: Path) -> dict[str, Any]:
    """AMTS v1 field with a numba-accelerated checksum (W32 layout)."""
    data = path.read_bytes()
    if len(data) < 36 or data[:4] != b"AMTS":
        raise AuditRefusal("field_invalid", f"{path} is not an AMTS file", path=str(path))
    version = struct.unpack_from("<I", data, 4)[0]
    voxel_size = struct.unpack_from("<d", data, 8)[0]
    block_size = struct.unpack_from("<I", data, 16)[0]
    truncation = struct.unpack_from("<d", data, 20)[0]
    block_count = struct.unpack_from("<Q", data, 28)[0]
    if version != 1 or not (math.isfinite(voxel_size) and voxel_size > 0):
        raise AuditRefusal("field_invalid", f"{path}: bad AMTS header", path=str(path))
    voxels_per_block = block_size ** 3
    block_bytes = 24 + voxels_per_block * 12
    payload_len = block_count * block_bytes
    expected = 36 + payload_len + 8
    if len(data) != expected:
        raise AuditRefusal("field_invalid",
                           f"{path}: size {len(data)} != expected {expected}",
                           path=str(path))
    stored = struct.unpack_from("<Q", data, 36 + payload_len)[0]
    checksum_ok = bool(w32.fnv1a(np.frombuffer(data[36:36 + payload_len],
                                               dtype=np.uint8)) == stored)
    if not checksum_ok:
        raise AuditRefusal("field_invalid", f"{path}: payload checksum mismatch",
                           path=str(path))
    blocks: dict[tuple[int, int, int], np.ndarray] = {}
    off = 36
    for _ in range(block_count):
        kx, ky, kz = struct.unpack_from("<qqq", data, off)
        off += 24
        arr = np.frombuffer(data, dtype=w32.TSDF_VOXEL_DT,
                            count=voxels_per_block, offset=off).copy()
        off += voxels_per_block * 12
        blocks[(int(kx), int(ky), int(kz))] = arr
    return {"voxel_size": float(voxel_size), "block_size": int(block_size),
            "truncation": float(truncation), "block_count": int(block_count),
            "blocks": blocks, "path": str(path), "checksum_validated": checksum_ok}


# ---------------------------------------------------------------------------
# Main audit
# ---------------------------------------------------------------------------

def audit(*, control_path: Path, run_root: Path, binary: Path = W34_BINARY,
          binary_sha256: str = W34_BINARY_SHA256,
          label_tol_mm_override: float | None = None) -> dict[str, Any]:
    started = time.monotonic()
    for p in (control_path, run_root):
        lowered = str(p).lower()
        for token in ("interrupted", "reserved", "closed-comparison"):
            if token in lowered:
                raise AuditRefusal("excluded_path", f"path contains {token!r}",
                                   path=str(p))
    if sha256_file(binary) != binary_sha256:
        raise AuditRefusal("binary_changed", "retained W34 binary hash mismatch",
                           path=str(binary), expected=binary_sha256,
                           actual=sha256_file(binary))
    control_doc = _load_json(control_path, "control")
    if control_doc.get("kind") != "synthetic_thin_gap_small_part_control":
        raise AuditRefusal("control_kind", "W36 audit requires the thin-gap control kind",
                           kind=control_doc.get("kind"))
    results_path = run_root / "results.json"
    if not results_path.is_file():
        raise AuditRefusal("run_incomplete", "W34 paired run lacks results.json",
                           path=str(results_path))
    run_results = _load_json(results_path, "W34 run results")
    if not (run_results.get("native") or {}).get("camera", {}).get("pass"):
        raise AuditRefusal("camera_gate", "unchanged W29 camera gate did not pass; "
                           "no dense arms exist to audit")
    shared = ((run_results.get("dense") or {}).get("candidate") or {}).get("shared_upstream") or {}
    if shared.get("pass") is not True:
        raise AuditRefusal("shared_upstream", "candidate arm did not share the "
                           "legacy sweep/refine upstream byte-identically",
                           shared=shared)
    legacy_dense = run_root / "legacy" / "native" / "dense"
    cand_dense = run_root / "candidate" / "native" / "dense"
    model_dir = run_root / "native" / "align"
    evaluation = control_doc.get("evaluation") or {}
    reference_path = Path(evaluation.get("reference") or
                          (control_path.parent / "evaluation" / "reference-cameras.json"))
    truth_path = Path(evaluation.get("truth") or
                      (control_path.parent / "evaluation" / "truth.ply"))
    obj = control_doc.get("object") or {}
    main_centre = tuple(float(v) for v in obj["main_center_mm"])
    main_radius = float(obj["main_radius_mm"])
    small_centre = tuple(float(v) for v in obj["small_center_mm"])
    small_radius = float(obj["small_radius_mm"])
    gap_y = (main_centre[1] + main_radius, small_centre[1] - small_radius)
    if abs(gap_y[0] - w34.GAP_Y[0]) > 1e-9 or abs(gap_y[1] - w34.GAP_Y[1]) > 1e-9:
        raise AuditRefusal("gap_geometry", "control gap does not match frozen W34 gap",
                           gap_y=list(gap_y), frozen=list(w34.GAP_Y))

    # mesh identity vs the W34 runner's scored meshes
    mesh_checks = {}
    for arm, dense_dir in (("legacy", legacy_dense), ("candidate", cand_dense)):
        mesh_path = dense_dir / "mesh.ply"
        recorded = (((run_results.get("dense") or {}).get(arm) or {}).get("mesh_sha256"))
        actual = sha256_file(mesh_path) if mesh_path.is_file() else None
        mesh_checks[arm] = {"mesh": str(mesh_path), "recorded_sha256": recorded,
                            "actual_sha256": actual, "match": recorded == actual}
    if not all(v["match"] for v in mesh_checks.values()):
        raise AuditRefusal("mesh_identity", "retained mesh hashes differ from runner records",
                           checks=mesh_checks)

    # --- run config from the legacy arm (candidate shares sweep/refine) ---
    manifest = _load_json(legacy_dense / "manifest.json", "legacy manifest")
    consistency_doc = _load_json(legacy_dense / "consistency.json", "legacy consistency")
    extract_doc = _load_json(legacy_dense / "extract-support.json", "legacy extract support")
    voxel_doc = _load_json(legacy_dense / "voxel.json", "legacy voxel")
    cfg = w32._parse_run_config(manifest, consistency_doc, extract_doc, voxel_doc)
    if cfg["consistency_mode"] != "hard":
        raise AuditRefusal("consistency_mode", f"legacy arm mode {cfg['consistency_mode']!r} != hard")
    cand_consistency = _load_json(cand_dense / "consistency.json", "candidate consistency")
    cand_mode = cand_consistency.get("consistency_mode")
    if cand_mode != "geo-independent-v1":
        raise AuditRefusal("candidate_mode", f"candidate mode {cand_mode!r} != geo-independent-v1")
    tol_native = cfg["consistency_tolerance"]
    voxel_native = cfg["voxel_used"]
    planes = cfg["planes"]
    min_agree = cfg["consistency_min_agree"]

    # --- cameras, mapping, Sim3 (W31 protocol, evaluation only) ---
    reference = w31.load_reference(reference_path)
    frames = reference["frames"]
    native = w31.load_native_model(model_dir)
    native_by_name = native["by_name"]
    w31.check_exact_name_set(native_by_name, frames)
    mapping = w31.establish_view_name_mapping(native_by_name=native_by_name,
                                              frames=frames, dense_dir=legacy_dense)
    id_to_name = {int(k): v for k, v in mapping["id_to_name"].items()}
    sim3 = w31.compute_sim3(model_dir, reference_path,
                            native_by_name=native_by_name, reference=reference)
    alignment = sim3["alignment"]
    scale = float(alignment["scale"])
    voxel_mm = voxel_native * scale
    if label_tol_mm_override is not None:
        if not (label_tol_mm_override > 0 and math.isfinite(label_tol_mm_override)):
            raise AuditRefusal("label_tol_invalid", "label tolerance must be positive finite")
        label_tol_mm = float(label_tol_mm_override)
        label_definition = ("amended fixed tau (mm) override; see AMENDMENT-label.md")
    else:
        label_tol_mm = LABEL_TOL_VOXELS * voxel_mm
        label_definition = "2*voxel_mm (frozen W36 METHOD)"
    view_ids = sorted(id_to_name)

    cams: dict[int, dict[str, Any]] = {}
    nat_cameras: dict[str, dict[str, Any]] = {}
    centres: dict[int, tuple[float, float, float]] = {}
    for vid, name in id_to_name.items():
        entry = native_by_name[name]
        centres[vid] = tuple(float(v) for v in entry["center"])  # type: ignore[assignment]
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
    dup_groups = [sorted(g) for g in w32.centre_groups(centres).values() if len(g) > 1]
    if dup_groups:
        raise AuditRefusal("duplicate_centres", "rig has duplicate centres; distinct-"
                           "centre counting needs grouping beyond this frozen audit",
                           groups=dup_groups)

    # --- retained maps (full arrays) ---
    def load_stage(dense_dir: Path, stage: str):
        depths, valids, headers, checksums = {}, {}, {}, {}
        for vid in view_ids:
            d, v, hdr, ok = load_amdp_arrays(dense_dir / stage / f"{vid}.depth")
            depths[vid], valids[vid], headers[vid] = d, v, hdr
            checksums[vid] = ok
        return depths, valids, headers, checksums

    refined_depth, refined_valid, refined_hdr, refined_ok = load_stage(legacy_dense, "depth-refined")
    sweep_depth, sweep_valid, _, sweep_ok = load_stage(legacy_dense, "depth")
    leg_depth, leg_valid, _, leg_ok = load_stage(legacy_dense, "depth-consistent")
    cand_depth, cand_valid, _, cand_ok = load_stage(cand_dense, "depth-consistent")
    checksum_status = {
        "depth": all(sweep_ok.values()), "depth-refined": all(refined_ok.values()),
        "legacy-consistent": all(leg_ok.values()),
        "candidate-consistent": all(cand_ok.values()),
    }
    width = refined_hdr[view_ids[0]]["width"]
    height = refined_hdr[view_ids[0]]["height"]

    # anomalies: consistent-valid where refined is invalid
    anomalies = {"legacy_consistent_valid_not_refined": 0,
                 "candidate_consistent_valid_not_refined": 0}
    for vid in view_ids:
        anomalies["legacy_consistent_valid_not_refined"] += int(
            np.count_nonzero(leg_valid[vid] & ~refined_valid[vid]))
        anomalies["candidate_consistent_valid_not_refined"] += int(
            np.count_nonzero(cand_valid[vid] & ~refined_valid[vid]))

    # --- first-hit truth rasters in the native (aligned) camera frames ---
    truth_vertices, truth_triangles, truth_info = w31.load_mesh_checked(truth_path, "truth")
    truth_native = [tuple(float(v) for v in row)
                    for row in w31.invert_sim3(np.asarray(truth_vertices, dtype=float), alignment)]
    truth_z: dict[int, np.ndarray] = {}
    for vid in view_ids:
        zbuf, _idbuf = w31.rasterize_visible(truth_native, truth_triangles,
                                             nat_cameras[id_to_name[vid]])
        truth_z[vid] = zbuf

    # --- accumulators ---
    # residual chunks keyed by (support, group)
    res_chunks: dict[tuple[str, str], dict[str, list[np.ndarray]]] = {}

    def add_residual_chunks(support: str, groups: list[str], mask_n: np.ndarray,
                            s_arr, dz_arr, sp_arr, budget_arr):
        if not np.any(mask_n):
            return
        for group in groups:
            entry = res_chunks.setdefault(
                (support, group),
                {"s": [], "dz": [], "spacing": [], "budget_ratio": []})
            entry["s"].append(s_arr[mask_n].astype(np.float32))
            entry["dz"].append(dz_arr[mask_n].astype(np.float32))
            entry["spacing"].append(sp_arr[mask_n].astype(np.float32))
            entry["budget_ratio"].append(budget_arr[mask_n].astype(np.float32))

    pop_counts: dict[str, int] = {k: 0 for k in (
        "refined_valid", "accurate", "valid_legacy", "valid_scarce_extra",
        "valid_rejected_both", "extra_all", "erroneous_gap",
        "erroneous_gap_legacy", "erroneous_gap_extra", "erroneous_gap_rejected")}
    region_candidate_counts: dict[str, dict[str, int]] = {}
    mirror = {"n": 0, "match": 0, "predicted_keep_actual_reject": 0,
              "predicted_reject_actual_keep": 0, "examples": []}
    band_counts = {"agreement": 0, "mismatch": 0, "occluded": 0, "none": 0}
    gap_records: list[dict[str, Any]] = []          # per erroneous-gap candidate
    gap_accurate_s: dict[str, list[np.ndarray]] = {"legacy": [], "extra": [], "rejected": []}
    gap_sweep_stage: dict[str, dict[str, int]] = {}

    cols_grid, rows_grid = np.meshgrid(np.arange(width), np.arange(height))

    for ref_id in view_ids:
        cam_ref = cams[ref_id]
        depth_ref = refined_depth[ref_id]
        valid_ref = refined_valid[ref_id]
        tz = truth_z[ref_id]
        has_truth = np.isfinite(tz)
        dx = (cols_grid - cam_ref["cx_imp"]) / cam_ref["fx"]
        dy = (rows_grid - cam_ref["cy_imp"]) / cam_ref["fy"]
        ray_factor = np.sqrt(1.0 + dx * dx + dy * dy)
        ray_err_mm = np.abs(depth_ref - tz) * scale * ray_factor
        accurate = valid_ref & has_truth & (ray_err_mm <= label_tol_mm)
        erroneous = valid_ref & (~has_truth | (ray_err_mm > label_tol_mm))
        # backprojected refined points -> truth frame
        P_all = backproject_points(cam_ref, cols_grid.ravel(), rows_grid.ravel(),
                                   np.where(valid_ref, depth_ref, 0.0).ravel())
        P_truth_all = w31.apply_sim3(P_all, alignment).reshape(height, width, 3)
        gap_in = (valid_ref & (P_truth_all[:, :, 1] > gap_y[0])
                  & (P_truth_all[:, :, 1] < gap_y[1])
                  & (np.hypot(P_truth_all[:, :, 0], P_truth_all[:, :, 2]) < w34.GAP_RADIAL_MAX))
        gap_err = gap_in & erroneous
        leg_v = leg_valid[ref_id]
        cand_v = cand_valid[ref_id]
        extra_all = valid_ref & cand_v & ~leg_v
        valid_legacy = accurate & leg_v
        valid_scarce = accurate & cand_v & ~leg_v

        # truth-frame points for accurate pixels (region assignment)
        region_arr = np.full((height, width), "", dtype=object)
        y_truth_arr = np.full((height, width), np.nan)
        if np.any(accurate & has_truth):
            T_nat = backproject_points(cam_ref, cols_grid[accurate], rows_grid[accurate],
                                       tz[accurate])
            T_truth = w31.apply_sim3(T_nat, alignment)
            y_truth_arr[accurate] = T_truth[:, 1]
            dm = np.abs(np.linalg.norm(T_truth - np.asarray(main_centre), axis=1) - main_radius)
            ds = np.abs(np.linalg.norm(T_truth - np.asarray(small_centre), axis=1) - small_radius)
            region_flat = np.where(dm <= ds, "main", "small")
            tmp = np.full((height, width), "", dtype=object)
            tmp[accurate] = region_flat
            region_arr = tmp

        cand_mask = valid_ref
        idx_flat = np.flatnonzero(cand_mask.ravel())
        N = idx_flat.size
        P = P_all[idx_flat]
        rows_c = rows_grid.ravel()[idx_flat]
        cols_c = cols_grid.ravel()[idx_flat]
        u_ref_vec = P - cam_ref["center"]
        u_ref_vec = u_ref_vec / np.linalg.norm(u_ref_vec, axis=1, keepdims=True)
        sub_accurate = accurate.ravel()[idx_flat]
        sub_valid_legacy = valid_legacy.ravel()[idx_flat]
        sub_valid_scarce = valid_scarce.ravel()[idx_flat]
        sub_gap_err = gap_err.ravel()[idx_flat]
        sub_leg = leg_v.ravel()[idx_flat]
        sub_cand = cand_v.ravel()[idx_flat]
        sub_region = region_arr.ravel()[idx_flat]
        sub_y = y_truth_arr.ravel()[idx_flat]
        gap_pos = np.flatnonzero(sub_gap_err)
        gap_admission = np.where(sub_leg[gap_pos], "legacy",
                                 np.where(sub_cand[gap_pos], "extra", "rejected"))

        pop_counts["refined_valid"] += int(N)
        pop_counts["accurate"] += int(np.count_nonzero(sub_accurate))
        pop_counts["valid_legacy"] += int(np.count_nonzero(sub_valid_legacy))
        pop_counts["valid_scarce_extra"] += int(np.count_nonzero(sub_valid_scarce))
        pop_counts["valid_rejected_both"] += int(np.count_nonzero(
            sub_accurate & ~sub_leg & ~sub_cand))
        pop_counts["extra_all"] += int(np.count_nonzero(extra_all))
        pop_counts["erroneous_gap"] += int(gap_pos.size)
        pop_counts["erroneous_gap_legacy"] += int(np.count_nonzero(gap_admission == "legacy"))
        pop_counts["erroneous_gap_extra"] += int(np.count_nonzero(gap_admission == "extra"))
        pop_counts["erroneous_gap_rejected"] += int(np.count_nonzero(gap_admission == "rejected"))
        for support, submask in (("legacy", sub_valid_legacy), ("scarce_extra", sub_valid_scarce)):
            for region_name in ("main", "small"):
                key = region_name
                bucket = region_candidate_counts.setdefault(
                    f"{support}:{key}", {"n_candidates": 0, "plain": 0})
                bucket["n_candidates"] += int(np.count_nonzero(submask & (sub_region == region_name)))

        agree_c = np.zeros(N, dtype=int)
        mismatch_c = np.zeros(N, dtype=int)
        occluded_c = np.zeros(N, dtype=int)
        none_c = np.zeros(N, dtype=int)
        g_agree_err = np.zeros(gap_pos.size, dtype=int)
        g_agree_acc = np.zeros(gap_pos.size, dtype=int)
        g_covis_acc = np.zeros(gap_pos.size, dtype=int)
        g_occluded_acc = np.zeros(gap_pos.size, dtype=int)
        g_none_acc = np.zeros(gap_pos.size, dtype=int)
        g_unsupported = np.zeros(gap_pos.size, dtype=int)

        for other_id in view_ids:
            if other_id == ref_id:
                continue
            cam_j = cams[other_id]
            u, v, cand_z = project_points(cam_j, P)
            neigh, zmin_n, zmax_n, wsum, inside = bilinear_sample(
                refined_depth[other_id], refined_valid[other_id], u, v)
            hdr_j = refined_hdr[other_id]
            sp_native = spacing_array(cand_z, hdr_j["min_depth"], hdr_j["max_depth"], planes)
            tol_j = np.where(np.isfinite(sp_native),
                             np.maximum(tol_native, np.where(np.isfinite(sp_native), sp_native, 0.0)),
                             tol_native)
            valid_vote = (inside & (cand_z > NEAR_EPS) & (wsum > 0)
                          & np.isfinite(neigh) & ((zmax_n - zmin_n) <= tol_native))
            dz_native = neigh - cand_z
            vote = np.full(N, V_NONE, dtype=int)
            vote[valid_vote & (np.abs(dz_native) <= tol_j)] = V_AGREE
            vote[valid_vote & (dz_native < -tol_j)] = V_OCCLUDED
            vote[valid_vote & (dz_native > tol_j)] = V_MISMATCH
            agree_c += vote == V_AGREE
            mismatch_c += vote == V_MISMATCH
            occluded_c += vote == V_OCCLUDED
            none_c += vote == V_NONE
            band_counts["agreement"] += int(np.count_nonzero(vote == V_AGREE))
            band_counts["mismatch"] += int(np.count_nonzero(vote == V_MISMATCH))
            band_counts["occluded"] += int(np.count_nonzero(vote == V_OCCLUDED))
            band_counts["none"] += int(np.count_nonzero(vote == V_NONE))

            # signed residuals for agreeing views (valid supports)
            agree_valid_mask = (vote == V_AGREE) & (sub_valid_legacy | sub_valid_scarce)
            if np.any(agree_valid_mask):
                pos = np.flatnonzero(agree_valid_mask)
                Q = backproject_points(cam_j, u[pos], v[pos], neigh[pos])
                s_native = np.sum((Q - P[pos]) * u_ref_vec[pos], axis=1)
                s_full = np.full(N, np.nan)
                dz_full = np.full(N, np.nan)
                sp_full = np.full(N, np.nan)
                bud_full = np.full(N, np.nan)
                s_full[pos] = s_native * scale
                dz_full[pos] = dz_native[pos] * scale
                sp_full[pos] = sp_native[pos] * scale
                denom = 0.5 * sp_native[pos] + 0.5 * (zmax_n[pos] - zmin_n[pos])
                bud_full[pos] = np.where(denom > 0, np.abs(dz_native[pos]) / np.where(denom > 0, denom, 1.0), np.nan)
                for support, submask in (("legacy", sub_valid_legacy),
                                         ("scarce_extra", sub_valid_scarce)):
                    base_sel = (vote == V_AGREE) & submask
                    if not np.any(base_sel):
                        continue
                    # per-region selection over the agreeing subset
                    region_sel = sub_region.copy()
                    y_sel = sub_y.copy()
                    for region_name in ("main", "small"):
                        sel = base_sel & (region_sel == region_name)
                        add_residual_chunks(support, ["all"], sel, s_full, dz_full, sp_full, bud_full)
                        add_residual_chunks(support, [region_name], sel, s_full, dz_full, sp_full, bud_full)
                    # subregion groups
                    for group_name, cond in (
                        ("main_pole", (region_sel == "main") & (y_sel <= -60.0)),
                        ("main_gap_adjacent", (region_sel == "main") & (y_sel >= 60.0)),
                        ("small_gap_adjacent", (region_sel == "small") & (y_sel <= 90.0)),
                    ):
                        add_residual_chunks(support, [group_name], base_sel & cond,
                                            s_full, dz_full, sp_full, bud_full)

            # gap-candidate co-visible / shared labelling
            if gap_pos.size:
                ug = u[gap_pos]
                vg = v[gap_pos]
                zg_cand = cand_z[gap_pos]
                neigh_g = neigh[gap_pos]
                vote_g = vote[gap_pos]
                wsum_g = wsum[gap_pos]
                inside_g = inside[gap_pos]
                unsupported_g = (~inside_g) | (zg_cand <= NEAR_EPS) | ~(wsum_g > 0)
                g_unsupported += unsupported_g.astype(int)
                sampled = (wsum_g > 0) & np.isfinite(neigh_g)
                if np.any(sampled):
                    tz_j, _tzmin, _tzmax, twsum, _tinside = bilinear_sample(
                        truth_z[other_id], np.isfinite(truth_z[other_id]), ug, vg)
                    dxg = (ug - cam_j["cx_imp"]) / cam_j["fx"]
                    dyg = (vg - cam_j["cy_imp"]) / cam_j["fy"]
                    rayf = np.sqrt(1.0 + dxg * dxg + dyg * dyg)
                    q_err = np.abs(neigh_g - tz_j) * scale * rayf
                    q_acc = sampled & (twsum > 0) & np.isfinite(tz_j) & (q_err <= label_tol_mm)
                    q_erroneous = sampled & ~q_acc
                    g_agree_err += ((vote_g == V_AGREE) & q_erroneous).astype(int)
                    g_agree_acc += ((vote_g == V_AGREE) & q_acc).astype(int)
                    g_covis_acc += (((vote_g == V_MISMATCH) | (vote_g == V_OCCLUDED)) & q_acc).astype(int)
                    g_occluded_acc += ((vote_g == V_OCCLUDED) & q_acc).astype(int)
                    g_none_acc += ((vote_g == V_NONE) & sampled & q_acc).astype(int)
                    # paired comparison: s to co-visible accurate views
                    covis_sel_local = np.flatnonzero(
                        (((vote_g == V_MISMATCH) | (vote_g == V_OCCLUDED)) & q_acc))
                    if covis_sel_local.size:
                        gidx = gap_pos[covis_sel_local]
                        Qg = backproject_points(cam_j, u[gidx], v[gidx], neigh[gidx])
                        sg = np.sum((Qg - P[gidx]) * u_ref_vec[gidx], axis=1) * scale
                        for cls in ("legacy", "extra", "rejected"):
                            m = gap_admission[covis_sel_local] == cls
                            if np.any(m):
                                gap_accurate_s[cls].append(sg[m].astype(np.float32))

        # ---- vote mirror on every refined-valid candidate of this view ----
        predicted_keep = (agree_c >= min_agree) & (agree_c > mismatch_c)
        actual_rel = sub_leg
        match = predicted_keep == actual_rel
        mirror["n"] += int(N)
        mirror["match"] += int(np.count_nonzero(match))
        mirror["predicted_keep_actual_reject"] += int(np.count_nonzero(predicted_keep & ~actual_rel))
        mirror["predicted_reject_actual_keep"] += int(np.count_nonzero(~predicted_keep & actual_rel))
        if len(mirror["examples"]) < 50:
            bad = np.flatnonzero(~match)
            for bi in bad[:max(0, 50 - len(mirror["examples"]))]:
                mirror["examples"].append({
                    "view": int(ref_id), "row": int(rows_c[bi]), "col": int(cols_c[bi]),
                    "predicted_keep": bool(predicted_keep[bi]),
                    "actual_legacy_valid": bool(actual_rel[bi]),
                    "agree": int(agree_c[bi]), "mismatch": int(mismatch_c[bi]),
                    "occluded": int(occluded_c[bi]), "none": int(none_c[bi])})

        # ---- sweep stage for gap candidates ----
        if gap_pos.size:
            grows = rows_c[gap_pos]
            gcols = cols_c[gap_pos]
            sw_valid = sweep_valid[ref_id][grows, gcols]
            sw_depth = sweep_depth[ref_id][grows, gcols]
            tz_g = tz[grows, gcols]
            has_tz = np.isfinite(tz_g)
            sw_ray_err = np.abs(sw_depth - tz_g) * scale * ray_factor[grows, gcols]
            sw_acc = sw_valid & has_tz & (sw_ray_err <= label_tol_mm)
            sw_err = sw_valid & (~has_tz | (sw_ray_err > label_tol_mm))
            sw_in_gap = np.zeros(gap_pos.size, dtype=bool)
            if np.any(sw_valid):
                P_sw = backproject_points(cam_ref, gcols[sw_valid].astype(float),
                                          grows[sw_valid].astype(float),
                                          sw_depth[sw_valid])
                P_sw_truth = w31.apply_sim3(P_sw, alignment)
                sw_in_gap[np.flatnonzero(sw_valid)] = (
                    (P_sw_truth[:, 1] > gap_y[0]) & (P_sw_truth[:, 1] < gap_y[1])
                    & (np.hypot(P_sw_truth[:, 0], P_sw_truth[:, 2]) < w34.GAP_RADIAL_MAX))
            for i in range(gap_pos.size):
                cat = earliest_stage_category(
                    sweep_valid=bool(sw_valid[i]), sweep_accurate=bool(sw_acc[i]),
                    sweep_in_gap=bool(sw_in_gap[i]), sweep_erroneous=bool(sw_err[i]))
                gap_records.append({
                    "view": int(ref_id), "row": int(grows[i]), "col": int(gcols[i]),
                    "admission": str(gap_admission[i]),
                    "agree_erroneous": int(g_agree_err[i]),
                    "agree_accurate": int(g_agree_acc[i]),
                    "covisible_accurate": int(g_covis_acc[i]),
                    "occluded_accurate": int(g_occluded_acc[i]),
                    "none_accurate": int(g_none_acc[i]),
                    "unsupported_views": int(g_unsupported[i]),
                    "agree": int(agree_c[gap_pos[i]]),
                    "mismatch": int(mismatch_c[gap_pos[i]]),
                    "occluded": int(occluded_c[gap_pos[i]]),
                    "none": int(none_c[gap_pos[i]]),
                    "sweep_stage": cat,
                    "sweep_valid": bool(sw_valid[i]),
                    "P_native": [float(x) for x in P[gap_pos[i]]],
                })

    # --- residual distributions ---
    distributions: dict[str, Any] = {}
    for (support, group), chunks in sorted(res_chunks.items()):
        if not chunks["s"]:
            continue
        s_all = np.concatenate(chunks["s"]).astype(float)
        dz_all = np.concatenate(chunks["dz"]).astype(float)
        sp_all = np.concatenate(chunks["spacing"]).astype(float)
        bud_all = np.concatenate(chunks["budget_ratio"]).astype(float)
        denom_key = "legacy" if support == "legacy" else "scarce_extra"
        n_cand = region_candidate_counts.get(f"{denom_key}:main", {}).get("n_candidates", 0) \
            + region_candidate_counts.get(f"{denom_key}:small", {}).get("n_candidates", 0)
        distributions[f"{support}:{group}"] = {
            "n_agreeing_observations": int(s_all.size),
            "support_candidates_all_regions": int(n_cand) if group == "all" else None,
            "s_signed_ray_mm": distribution_stats(s_all, sp_all, voxel_mm),
            "dz_camera_z_mm": distribution_stats(dz_all, sp_all, voxel_mm),
            "w35_budget_ratio_abs_dz_over_half_spacing_plus_half_R": {
                "n": int(np.count_nonzero(np.isfinite(bud_all))),
                "q50": float(np.nanquantile(bud_all, 0.50)) if np.any(np.isfinite(bud_all)) else None,
                "q95": float(np.nanquantile(bud_all, 0.95)) if np.any(np.isfinite(bud_all)) else None,
                "fraction_le_1": float(np.nanmean(bud_all <= 1.0)) if np.any(np.isfinite(bud_all)) else None,
            },
        }
    # candidate counts per region group (denominators for distributions)
    region_denoms: dict[str, Any] = {}
    for support, submask_name in (("legacy", "valid_legacy"), ("scarce_extra", "valid_scarce_extra")):
        region_denoms[support] = {"all": pop_counts[submask_name]}
    # recompute region candidate denominators from stored counts (main/small);
    # subregion denominators were not separately tallied per candidate above,
    # so report main/small from region_candidate_counts and mark subregions
    # via observation counts only.
    for key, val in sorted(region_candidate_counts.items()):
        support, region_name = key.split(":", 1)
        region_denoms.setdefault(support, {})[region_name] = val["n_candidates"]

    # --- gap classification tables ---
    gap_tables: dict[str, Any] = {}
    for cls in ("legacy", "extra", "rejected"):
        recs = [r for r in gap_records if r["admission"] == cls]
        cats: dict[str, int] = {}
        mixed = 0
        stage_cats: dict[str, int] = {}
        occ_acc_total = 0
        for r in recs:
            cls_doc = classify_gap_candidate(
                agree_erroneous=r["agree_erroneous"],
                agree_accurate=r["agree_accurate"],
                covisible_accurate=r["covisible_accurate"])
            cats[cls_doc["category"]] = cats.get(cls_doc["category"], 0) + 1
            mixed += int(cls_doc["mixed_shared_and_covisible"])
            stage_cats[r["sweep_stage"]] = stage_cats.get(r["sweep_stage"], 0) + 1
            occ_acc_total += int(r["occluded_accurate"])
        n = len(recs)
        corr = cats.get("correlated_shared_erroneous", 0)
        indep = cats.get("independent_protrusion", 0)
        classifiable = corr + indep
        gap_tables[cls] = {
            "n_erroneous_gap_candidates": n,
            "categories": cats,
            "mixed_shared_and_covisible": mixed,
            "correlated_fraction_of_all": (corr / n if n else None),
            "independent_fraction_of_all": (indep / n if n else None),
            "correlated_fraction_of_classifiable": (corr / classifiable if classifiable else None),
            "independent_fraction_of_classifiable": (indep / classifiable if classifiable else None),
            "earliest_stage": stage_cats,
            "candidates_with_occluded_accurate_view": sum(
                1 for r in recs if r["occluded_accurate"] >= 1),
            "s_to_covisible_accurate_views_mm": distribution_stats(
                np.concatenate(gap_accurate_s[cls]).astype(float)
                if gap_accurate_s[cls] else np.array([]), voxel_mm=voxel_mm),
        }

    # --- TSDF field support for admitted gap points ---
    field_fields = {}
    for arm, dense_dir in (("legacy", legacy_dense), ("candidate", cand_dense)):
        field = parse_amts_fast(dense_dir / "field.tsdf")
        doc = _load_json(dense_dir / "extract-support.json", f"{arm} extract support")
        min_weight = float((doc.get("policy") or {}).get("least_support_weight"))
        field_fields[arm] = {"field": field, "min_weight": min_weight,
                             "voxel_size": field["voxel_size"]}
    field_trace: dict[str, Any] = {}
    for cls, arm in (("legacy", "legacy"), ("extra", "candidate")):
        recs = [r for r in gap_records if r["admission"] == cls]
        fld = field_fields[arm]["field"]
        cache: dict[tuple[int, int, int], dict[str, Any]] = {}
        n_cross = n_centre_supported = n_present = 0
        sweep_gap_and_cross = 0
        for r in recs:
            coord = w32.world_to_voxel(r["P_native"], voxel_native)
            nbhd = cache.get(coord)
            if nbhd is None:
                nbhd = w32.field_neighbourhood(fld["blocks"], fld["block_size"], coord,
                                               field_fields[arm]["min_weight"])
                cache[coord] = nbhd
            crossing = nbhd["supported_crossing_edges_3x3x3"] > 0
            n_cross += int(crossing)
            n_centre_supported += int(bool(nbhd["centre_supported"]))
            n_present += int(bool(nbhd["centre_present"]))
            if crossing and r["sweep_stage"] == "sweep_erroneous_in_gap":
                sweep_gap_and_cross += 1
        field_trace[cls] = {
            "arm_field": arm,
            "n_admitted_gap_candidates": len(recs),
            "n_unique_voxels": len(cache),
            "fraction_centre_present": (n_present / len(recs) if recs else None),
            "fraction_centre_supported": (n_centre_supported / len(recs) if recs else None),
            "fraction_supported_crossing_3x3x3": (n_cross / len(recs) if recs else None),
            "n_sweep_gap_and_field_crossing": sweep_gap_and_cross,
        }

    # --- bridge (runner metrics on hash-verified meshes) ---
    bridges = {}
    for arm in ("legacy", "candidate"):
        arm_eval = ((run_results.get("evaluation") or {}).get(arm) or {})
        bridges[arm] = gap_bridge_summary(arm_eval.get("gap"))
    bridge_any = bool(bridges["legacy"]["bridge_2x"] or bridges["candidate"]["bridge_2x"]
                      or bridges["legacy"]["bridge_1x"] or bridges["candidate"]["bridge_1x"])

    # --- conclusion logic (frozen reporting rule, not fitted) ---
    def predominance(cls: str):
        tab = gap_tables[cls]
        corr_f = tab["correlated_fraction_of_classifiable"]
        if corr_f is None:
            return "no_classifiable_gap_admissions"
        if corr_f > 0.5:
            return "correlated_shared_erroneous_dominant_among_classifiable"
        if corr_f < 0.5:
            return "independent_protrusion_dominant_among_classifiable"
        return "tied_correlated_independent_among_classifiable"

    conclusion = {
        "extra_admissions": predominance("extra"),
        "legacy_admissions": predominance("legacy"),
        "bridge_present_any_arm": bridge_any,
        "vote_mirror_match_fraction": (mirror["match"] / mirror["n"] if mirror["n"] else None),
    }

    audit_doc = {
        "schema": SCHEMA,
        "decision": "measured (evaluation only; no promotion, no threshold fitted)",
        "inputs": {
            "control_path": str(control_path),
            "control_sha256": control_doc.get("control_sha256"),
            "run_root": str(run_root),
            "results_path": str(results_path),
            "results_sha256": sha256_file(results_path),
            "binary": str(binary),
            "binary_sha256": sha256_file(binary),
            "binary_expected_sha256": binary_sha256,
            "reference_path": str(reference_path),
            "reference_sha256": sha256_file(reference_path),
            "truth_path": str(truth_path),
            "truth_sha256": sha256_file(truth_path),
            "truth_mesh": truth_info,
            "mesh_checks": mesh_checks,
            "shared_upstream_pass": shared.get("pass"),
            "candidate_mode": cand_mode,
            "amdp_checksum_validated": checksum_status,
            "tool_path": str(Path(__file__).resolve()),
            "tool_sha256": sha256_file(Path(__file__).resolve()),
        },
        "run_config": {
            **cfg,
            "scale_sim3_native_to_mm": scale,
            "voxel_mm": voxel_mm,
            "label_tolerance_mm": label_tol_mm,
            "label_tolerance_voxels": LABEL_TOL_VOXELS,
            "label_definition": label_definition,
            "gap_y_mm": list(gap_y),
            "gap_radial_max_mm": w34.GAP_RADIAL_MAX,
            "dimensions": {"width": width, "height": height},
            "duplicate_centre_groups": dup_groups,
            "sim3_per_view_residuals": sim3["per_view_residuals"],
        },
        "population_counts": pop_counts,
        "consistent_valid_not_refined_anomalies": anomalies,
        "region_candidate_denominators": region_denoms,
        "vote_bands_all_refined_valid": band_counts,
        "vote_mirror_vs_actual_legacy_maps": {
            **{k: v for k, v in mirror.items() if k != "examples"},
            "match_fraction": (mirror["match"] / mirror["n"] if mirror["n"] else None),
            "examples": mirror["examples"],
            "note": "predicted legacy keep (agree>=min_agree and agree>mismatch) "
                    "from the vectorised W32 mirror vs actual legacy "
                    "depth-consistent validity, every refined-valid pixel",
        },
        "signed_residual_distributions": distributions,
        "gap_classification": gap_tables,
        "gap_field_trace": field_trace,
        "bridge_by_arm": bridges,
        "conclusion": conclusion,
        "gap_candidate_examples": gap_records[:20],
        "limitations": [
            "Accuracy labelling uses the along-ray distance to the first-hit native raster on the same pixel ray with a single global Sim3 scale; per-view scale error is second-order (reported centre residuals).",
            "Q_j truth labelling bilinearly interpolates the other view's first-hit raster over the same production 2x2 neighbourhood; edge pixels mixing two shells can flip accurate/erroneous (counted in ambiguous categories).",
            "Correlated/shared classification requires a distinct-centre agreeing view whose own depth is erroneous; a shared physical web sampled only at non-agreeing/discarded neighbourhoods falls to ambiguous, so correlated is a lower bound.",
            "Stage attribution identifies the earliest retained artifact containing the erroneous depth; it is proximity evidence in the retained chain (sweep -> refine -> consistency -> field), not a per-triangle causal proof for a mesh bridge.",
            "One fixture, one seed, one rig: fractions describe this run, not a population claim.",
        ],
        "internal_seconds": round(time.monotonic() - started, 3),
    }
    return audit_doc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("audit")
    one.add_argument("--control", type=Path, required=True)
    one.add_argument("--run-root", type=Path, required=True)
    one.add_argument("--out", type=Path, required=True)
    one.add_argument("--label-tol-mm", type=float, default=None,
                     help="amendment override for the accuracy label tolerance")
    args = parser.parse_args(argv)
    try:
        result = audit(control_path=args.control.resolve(),
                       run_root=args.run_root.resolve(),
                       label_tol_mm_override=args.label_tol_mm)
        _write_json(args.out, result)
        print(json.dumps({"decision": result["decision"], "out": str(args.out),
                          "conclusion": result["conclusion"],
                          "vote_mirror": result["vote_mirror_vs_actual_legacy_maps"]["match_fraction"]},
                         indent=2, sort_keys=True))
        return 0
    except AuditRefusal as error:
        print(json.dumps({"decision": "refuse", "code": error.code,
                          "reason": error.reason, "details": error.details},
                         indent=2, sort_keys=True))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
