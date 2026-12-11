#!/usr/bin/env python3
"""W31 evaluation-only geometry audit for retained W30 synthetic positives.

This standalone audit does not rerun reconstruction, does not rescore for
promotion, and does not change any W30 gate.  It reads retained artifacts
only: a control, its reference cameras and truth mesh, one completed native
run (COLMAP align model, dense ``depth-range.json`` / ``model.json`` /
AMDP headers and reconstructed mesh, plus the recorded ``results.json``
when present).

Question answered: W30's frozen range gate failed on every positive with
``near_subject_extent_pruned`` (thin-gap also far), while closed and
ordinary meshes still recalled the surface at 1.0.  Is that a genuine
clipping of visible surface by the robust range, or an artefact of how the
gate's two populations and denominators are constructed?

Method in one paragraph: replicate the W30 all-vertex pooled truth extent
exactly; independently rasterise the truth mesh (z-buffer, first hit per
pixel ray) in both the reference frame and the native frame (truth mapped
by the inverse evaluation-only Sim3, native PINHOLE import cameras) and
measure visible-surface depth quantiles and the fraction of visible pixels
outside the actual per-view and global ranges in their own native units;
compare sparse-track summaries to the visible distribution; decompose the
W30 near/far ratios across population (all vertices vs visible surface vs
sparse tracks), quantile level and denominator (pooled median vs
median-of-per-view-medians); and attribute deterministic truth-surface
samples that the reconstruction misses (> tau) by multi-view visibility:
never visible, visible only outside the range, or visible inside the range
in at least one view (downstream hole despite a range-admissible view).

Conventions (existing camera protocol, reused not reinvented):
  * COLMAP ``images.txt`` qvec/tvec: ``X_cam = R_wc X_world + t`` with
    ``R_wc = quat_to_R(q)``; centre ``C = -R_wc^T t`` (tools/camera_report.py,
    tools/score_dtu_mesh.py).  Camera-to-world rotation is ``R_wc^T``.
  * Reference JSON rotations are camera-to-world; ``X_cam = R_cw^T (X-C)``,
    so camera-z is the third column of ``R_cw`` dotted with ``X-C`` -- the
    same computation as W30 ``_truth_depth_extent``.
  * Image coordinates are file coordinates: ``u = fx Xc/Zc + cx_file``.
    A pixel (row i, col j) is sampled on the ray through its centre
    ``(j+0.5, i+0.5)``, i.e. ``dx = (j+0.5-cx_file)/fx``.  This is the
    integer-pixel convention of score_w2_mesh.depth_analysis with the
    imported principal point ``cx_file-0.5``.
  * The dense stage imports cameras as PINHOLE with principal point
    minus 0.5 and discards radial coefficients (AMDP headers,
    dense/model.json).  Native-frame rasterisation therefore uses that
    imported PINHOLE camera, exactly the frame the ranges were applied in.
    The discarded distortion coefficients are recorded, not applied.
  * Sim3 alignment is the existing evaluation-only protocol:
    surface_score.camera_alignment (Umeyama/Horn fit on camera centres
    matched by image name, positive scale, det(R)=+1), cross-checked
    against camera_report.umeyama on the same name-matched centres.
    It is applied only to evaluation artifacts (truth into the native
    frame for range comparison; reconstruction into the truth frame for
    sample distances), never to inference inputs.

Fail-closed rules: exact camera-by-name set equality; view-id->name
mapping proven by at least two agreeing identifying sources (images.txt
IMAGE_ID, dense/model.json views, and AMDP header poses where poses are
distinct; AMDP always corroborates the assigned pose within 1e-6, and
duplicate-pose views -- the closed two-turn rig revisits one position --
are listed as ambiguous by pose alone, never silently resolved);
dimensions from at least two independent retained sources, all agreeing;
reference units must declare millimetres when present; ranges finite and
ordered; a run path containing ``interrupted``, ``reserved`` or
``closed-comparison`` is refused.  Any violation raises AuditRefusal and
no audit document is written for that run.

The W30 refusal is preserved verbatim in every batch summary: W30 was not
promoted, its gates are not retuned here, and the interrupted-v1 attempt
remains a one-shot caveat (its directory is excluded unread).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

try:  # optional acceleration only; the pure-Python fallback is identical
    from numba import njit
except Exception:  # noqa: BLE001 - numba is an optimisation, never a requirement
    def njit(func=None, **_kwargs):  # type: ignore[no-untyped-def]
        if func is None:
            return lambda f: f
        return func

import camera_report  # noqa: E402
import surface_score  # noqa: E402
from score_w2_mesh import TriBVH, read_ply, tri_area  # noqa: E402

SCHEMA_AUDIT = "arcmesh-w31-geometry-audit-v1"
SCHEMA_SUMMARY = "arcmesh-w31-w30-summary-v1"

# Frozen W30 gate factors, copied for reproduction only (see
# tools/w30_robust_range_runner.py RANGE_GATES and range_gate()).
# W31 never applies them as a promotion decision.
W30_RANGE_GATES = {
    "minimum_overall_coverage": 0.50,
    "subject_near_factor": 1.05,
    "subject_far_factor": 0.95,
    "subject_min_factor": 0.50,
    "subject_max_factor": 2.00,
}
W30_WHOLE_OBJECT_DECLARATION = (
    "W30 was not promoted: the frozen robust range gate failed on all four "
    "positives (near_subject_extent_pruned; thin-gap also "
    "far_subject_extent_pruned) and the reserved comparison, GPU, Preserve "
    "and Blender were withheld. This audit neither retunes nor re-applies "
    "that gate as a promotion decision."
)
INTERRUPTED_CAVEAT = (
    "positive-closed-positive-32.interrupted-v1 is a one-shot caveat: it was "
    "interrupted before completion, is excluded unread, and no conclusion "
    "in this audit depends on it."
)

POSE_MATCH_TOL = 1e-6          # AMDP R/t vs images.txt R/t, absolute
SIM3_CROSS_SCALE_REL_TOL = 1e-6
SIM3_CROSS_R_ENTRY_TOL = 1e-6
SIM3_CROSS_T_TOL_MM = 1e-3
REPRO_REL_TOL = 1e-6           # W30 recorded extent/subject reproduction
EDGE_AMBIGUOUS_REL_TOL = 0.005  # pixel-centre vs sample cz, see METHOD
NEAR_EPS = 1e-9


class AuditRefusal(RuntimeError):
    def __init__(self, code: str, reason: str, **details: Any) -> None:
        super().__init__(reason)
        self.code = code
        self.reason = reason
        self.details = details


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def quantile(sorted_values: list[float] | np.ndarray, q: float) -> float:
    """Linear-interpolation quantile identical to W30 `_truth_depth_extent`."""
    values = [float(v) for v in sorted_values]
    if not values:
        raise AuditRefusal("quantile_empty", "quantile of an empty population")
    if not (0.0 <= q <= 1.0):
        raise AuditRefusal("quantile_invalid", f"q={q} outside [0,1]")
    values.sort()
    position = q * (len(values) - 1)
    lower = int(math.floor(position))
    fraction = position - lower
    upper = min(lower + 1, len(values) - 1)
    return values[lower] * (1.0 - fraction) + values[upper] * fraction


def depth_stats(depths: Any) -> dict[str, Any]:
    values = sorted(float(v) for v in depths)
    if not values:
        return {"n": 0, "min": None, "q02": None, "q50": None,
                "q98": None, "max": None}
    return {
        "n": len(values),
        "min": values[0],
        "q02": quantile(values, 0.02),
        "q50": quantile(values, 0.50),
        "q98": quantile(values, 0.98),
        "max": values[-1],
    }


def _finite_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AuditRefusal("invalid_number", f"{label} must be a number",
                           value=repr(value))
    result = float(value)
    if not math.isfinite(result):
        raise AuditRefusal("invalid_number", f"{label} must be finite")
    return result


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


def _rel_diff(a: float, b: float) -> float:
    denom = max(abs(a), abs(b), 1e-300)
    return abs(a - b) / denom


# --------------------------------------------------------------------------
# mesh / sampling (deterministic; sampler mirrors surface_score exactly)
# --------------------------------------------------------------------------

def load_mesh_checked(path: Path, what: str):
    if not path.is_file():
        raise AuditRefusal("mesh_missing", f"{what} mesh is missing: {path}",
                           path=str(path))
    try:
        vertices, triangles = read_ply(str(path))
    except Exception as error:  # noqa: BLE001 - parser errors are input errors
        raise AuditRefusal("mesh_invalid", f"{what} mesh cannot be parsed: {error}",
                           path=str(path)) from error
    if not vertices or not triangles:
        raise AuditRefusal("mesh_empty", f"{what} mesh has no triangles",
                           path=str(path))
    for index, vertex in enumerate(vertices):
        if len(vertex) != 3 or not all(math.isfinite(float(c)) for c in vertex):
            raise AuditRefusal("mesh_invalid", f"{what} vertex {index} is not finite")
    count = len(vertices)
    degenerate = 0
    for tri in triangles:
        if len(set(tri)) != 3 or any(not (0 <= i < count) for i in tri):
            raise AuditRefusal("mesh_invalid", f"{what} triangle index out of range",
                               triangle=list(tri))
        if tri_area(vertices[tri[0]], vertices[tri[1]], vertices[tri[2]]) <= 0.0:
            degenerate += 1
    if degenerate == len(triangles):
        raise AuditRefusal("mesh_invalid", f"{what} mesh has only degenerate triangles")
    return vertices, triangles, {"vertices": count, "triangles": len(triangles),
                                  "degenerate_triangles": degenerate}


def sample_surface_with_triangles(vertices, triangles, count: int, seed: int):
    """Area-weighted samples reproducing surface_score.sample_surface's RNG
    sequence exactly, additionally returning the source triangle per sample
    (needed for z-buffer first-hit visibility)."""
    if count <= 0:
        raise AuditRefusal("samples_invalid", "sample count must be positive")
    areas = [tri_area(vertices[a], vertices[b], vertices[c]) for a, b, c in triangles]
    prefix: list[float] = []
    total = 0.0
    for area in areas:
        total += area
        prefix.append(total)
    if not total > 0.0:
        raise AuditRefusal("mesh_zero_area", "mesh surface area is zero")
    import bisect
    rng = random.Random(seed)
    points: list[tuple[float, float, float]] = []
    sources: list[int] = []
    for _ in range(count):
        index = min(bisect.bisect_left(prefix, rng.random() * total),
                    len(triangles) - 1)
        a, b, c = triangles[index]
        pa, pb, pc = vertices[a], vertices[b], vertices[c]
        s, t = math.sqrt(rng.random()), rng.random()
        points.append(tuple(
            (1 - s) * pa[i] + s * (1 - t) * pb[i] + s * t * pc[i] for i in range(3)))
        sources.append(index)
    return points, sources


# --------------------------------------------------------------------------
# cameras: strict parsing by name (existing protocol)
# --------------------------------------------------------------------------

def load_reference(path: Path) -> dict[str, Any]:
    """Reference cameras via camera_report.load_reference, plus raw checks
    for units/dimensions that that parser does not surface."""
    try:
        loaded = camera_report.load_reference(path)
    except camera_report.ReportError as error:
        raise AuditRefusal("reference_invalid", str(error), path=str(path)) from error
    raw = _load_json(path, "reference cameras")
    units = raw.get("units")
    if units is not None and str(units).strip().lower() not in (
            "millimetres", "millimeters", "mm"):
        raise AuditRefusal("units_unknown",
                           f"reference units {units!r} are not millimetres",
                           units=units, path=str(path))
    declared: tuple[int, int] | None = None
    width = raw.get("reference_width")
    height = raw.get("reference_height")
    if (width is None) != (height is None):
        raise AuditRefusal("dimensions_invalid",
                           "reference declares only one of width/height")
    if width is not None:
        if (isinstance(width, bool) or isinstance(height, bool)
                or int(width) != width or int(height) != height
                or int(width) <= 0 or int(height) <= 0):
            raise AuditRefusal("dimensions_invalid",
                               "reference dimensions must be positive integers")
        declared = (int(width), int(height))
    return {
        "frames": loaded["frames"],
        "focal": float(loaded["focal"]),
        "principal": [float(loaded["principal"][0]), float(loaded["principal"][1])],
        "centers": [[float(v) for v in row] for row in loaded["centers"]],
        "rotations_cw": [[[float(v) for v in row] for row in mat]
                         for mat in loaded["rotations"]],
        "units": units,
        "declared_dimensions": list(declared) if declared else None,
        "path": str(path),
        "sha256": sha256_file(path),
    }


def load_native_model(model_dir: Path) -> dict[str, Any]:
    if not (model_dir / "cameras.txt").is_file() or not (model_dir / "images.txt").is_file():
        raise AuditRefusal("model_missing", f"COLMAP model missing in {model_dir}",
                           path=str(model_dir))
    try:
        cameras = camera_report.parse_cameras(model_dir / "cameras.txt")
        images = camera_report.parse_images(model_dir / "images.txt")
    except camera_report.ReportError as error:
        raise AuditRefusal("model_invalid", str(error), path=str(model_dir)) from error
    by_name: dict[str, Any] = {}
    for name, image in images.items():
        camera_id = int(image["camera_id"])
        if camera_id not in cameras:
            raise AuditRefusal("model_invalid",
                               f"image {name!r} references unknown CAMERA_ID {camera_id}")
        camera = cameras[camera_id]
        fx, fy, cx, cy = camera_report.camera_values(camera)
        r_wc = [[float(v) for v in row] for row in image["R_wc"]]
        center = [float(v) for v in image["center"]]
        # t such that X_cam = R_wc X_world + t and C = -R_wc^T t
        t = [-(r_wc[i][0] * center[0] + r_wc[i][1] * center[1] + r_wc[i][2] * center[2])
             for i in range(3)]
        # NOTE: -R_wc @ C is not t; t = -R_wc^T? derive: C=-R^T t => t=-R C. (row i of R dot C)
        distortion = {}
        params = camera["params"]
        names = camera_report.CAMERA_MODELS[camera["model"]]
        for key in ("k1", "k2", "p1", "p2"):
            if key in names:
                distortion[key] = float(params[names.index(key)])
        by_name[name] = {
            "image_id": int(image["image_id"]),
            "camera_id": camera_id,
            "center": center,
            "R_wc": r_wc,
            "t": t,
            "camera_model": camera["model"],
            "width": int(camera["width"]),
            "height": int(camera["height"]),
            "fx": float(fx), "fy": float(fy),
            "cx": float(cx), "cy": float(cy),
            "distortion": distortion,
        }
    if not by_name:
        raise AuditRefusal("model_invalid", "native model registers no images")
    ids = [entry["image_id"] for entry in by_name.values()]
    if len(set(ids)) != len(ids):
        raise AuditRefusal("model_invalid", "duplicate IMAGE_ID in native model")
    return {"by_name": by_name, "cameras": cameras, "dir": str(model_dir)}


def check_exact_name_set(native_by_name: dict, frames: list[str]) -> None:
    native_names = set(native_by_name)
    frame_set = set(frames)
    if native_names != frame_set:
        raise AuditRefusal(
            "camera_name_set_mismatch",
            "native registered names do not exactly equal reference frames",
            missing_sorted=sorted(frame_set - native_names),
            extra_sorted=sorted(native_names - frame_set),
            reference_count=len(frames), native_count=len(native_by_name))


def establish_dimensions(*, reference_declared, control_rig,
                         native_dims, model_json_dims, amdp_dims) -> dict[str, Any]:
    sources: dict[str, Any] = {}
    values: set[tuple[int, int]] = set()
    def add(source: str, dims: Any) -> None:
        if dims is None:
            return
        pair = (int(dims[0]), int(dims[1]))
        if pair[0] <= 0 or pair[1] <= 0:
            raise AuditRefusal("dimensions_invalid", f"{source} dimensions not positive",
                               source=source, dimensions=list(pair))
        sources[source] = list(pair)
        values.add(pair)
    add("reference_declared", reference_declared)
    add("control_rig", control_rig)
    add("native_cameras", next(iter(native_dims)) if len(native_dims) == 1 else None)
    if len(native_dims) > 1:
        raise AuditRefusal("dimensions_invalid",
                           "used native cameras disagree on dimensions",
                           native_dimensions=[list(d) for d in sorted(native_dims)])
    add("dense_model_json", next(iter(model_json_dims)) if model_json_dims and len(model_json_dims) == 1 else None)
    if model_json_dims and len(model_json_dims) > 1:
        raise AuditRefusal("dimensions_invalid", "dense model.json views disagree on dimensions")
    add("amdp_headers", next(iter(amdp_dims)) if amdp_dims and len(amdp_dims) == 1 else None)
    if amdp_dims and len(amdp_dims) > 1:
        raise AuditRefusal("dimensions_invalid", "AMDP headers disagree on dimensions")
    if len(values) != 1:
        raise AuditRefusal("dimension_mismatch",
                           "retained dimension sources do not agree on one size",
                           sources=sources)
    if len(sources) < 2:
        raise AuditRefusal("dimensions_unproven",
                           "fewer than two independent dimension sources agree",
                           sources=sources)
    width, height = next(iter(values))
    return {"width": width, "height": height, "sources": sources}


# --------------------------------------------------------------------------
# view-id -> name mapping (proven, never positional)
# --------------------------------------------------------------------------

def read_amdp_header(path: Path) -> dict[str, Any]:
    """Header-only parse of an AMDP depth artifact (layout documented in
    score_w2_mesh.read_depth_artifact).  Payload is never read."""
    try:
        with path.open("rb") as stream:
            magic = stream.read(4)
            if magic != b"AMDP":
                raise AuditRefusal("amdp_invalid", f"{path} is not an AMDP file")
            version = struct.unpack("<I", stream.read(4))[0]
            if version != 1:
                raise AuditRefusal("amdp_invalid", f"{path}: schema version {version}")
            view_id = struct.unpack("<Q", stream.read(8))[0]
            _cam_id = struct.unpack("<Q", stream.read(8))[0]
            width, height = struct.unpack("<II", stream.read(8))
            model = struct.unpack("<I", stream.read(4))[0]
            params = struct.unpack("<4d", stream.read(32)) + struct.unpack("<5d", stream.read(40))
            rot = struct.unpack("<9d", stream.read(72))
            trans = struct.unpack("<3d", stream.read(24))
            _calib = struct.unpack("<Q", stream.read(8))[0]
            scale = struct.unpack("<d", stream.read(8))[0]
            min_d = struct.unpack("<d", stream.read(8))[0]
            max_d = struct.unpack("<d", stream.read(8))[0]
            _range_from_sparse = stream.read(1)
            count = struct.unpack("<Q", stream.read(8))[0]
    except (OSError, struct.error) as error:
        raise AuditRefusal("amdp_invalid", f"cannot read AMDP header {path}: {error}",
                           path=str(path)) from error
    if width <= 0 or height <= 0 or count != width * height:
        raise AuditRefusal("amdp_invalid",
                           f"{path}: {count} pixels for a {width}x{height} camera",
                           path=str(path))
    return {
        "view_id": int(view_id), "width": int(width), "height": int(height),
        "model": int(model),
        "fx": float(params[0]), "fy": float(params[1]),
        "cx": float(params[2]), "cy": float(params[3]),
        "R": [[float(rot[0]), float(rot[1]), float(rot[2])],
              [float(rot[3]), float(rot[4]), float(rot[5])],
              [float(rot[6]), float(rot[7]), float(rot[8])]],
        "t": [float(trans[0]), float(trans[1]), float(trans[2])],
        "scale": float(scale), "min_depth": float(min_d), "max_depth": float(max_d),
        "pixel_count": int(count), "path": str(path),
    }


def establish_view_name_mapping(*, native_by_name, frames, dense_dir: Path):
    frame_set = set(frames)
    sources: dict[str, dict[int, str]] = {}
    # source 1: images.txt IMAGE_ID -> name
    sources["images_txt"] = {int(e["image_id"]): name
                             for name, e in native_by_name.items()}
    dims_model: set[tuple[int, int]] = set()
    model_path = dense_dir / "model.json"
    if model_path.is_file():
        document = _load_json(model_path, "dense model.json")
        views = document.get("views")
        if not isinstance(views, list) or not views:
            raise AuditRefusal("view_mapping_unproven",
                               "dense model.json has no views list", path=str(model_path))
        mapping: dict[int, str] = {}
        for view in views:
            vid = view.get("id")
            name = view.get("name")
            if not isinstance(vid, int) or not isinstance(name, str) or not name:
                raise AuditRefusal("view_mapping_unproven",
                                   "dense model.json view lacks id/name", view=view)
            if vid in mapping:
                raise AuditRefusal("view_mapping_unproven",
                                   f"duplicate view id {vid} in model.json")
            mapping[vid] = name
            if isinstance(view.get("width"), int) and isinstance(view.get("height"), int):
                dims_model.add((int(view["width"]), int(view["height"])))
        sources["dense_model_json"] = mapping
    amdp_dims: set[tuple[int, int]] = set()
    max_pose_diff = 0.0
    amdp_ambiguous: list[int] = []
    depth_dir = dense_dir / "depth"
    amdp_files = sorted(depth_dir.glob("*.depth")) if depth_dir.is_dir() else []
    if amdp_files:
        # AMDP poses corroborate the explicit id->name records.  They only
        # *identify* a view when poses are distinct: the closed-positive
        # two-turn rig revisits one camera position, so two native poses
        # coincide and pose alone cannot separate those views.  In that
        # case AMDP must still match the assigned name (below), and the
        # ambiguous ids are listed rather than silently resolved.
        unique_mapping: dict[int, str] = {}
        all_unique = True
        seen_ids: set[int] = set()
        for path in amdp_files:
            header = read_amdp_header(path)
            vid = header["view_id"]
            if vid in seen_ids:
                raise AuditRefusal("view_mapping_unproven",
                                   f"duplicate AMDP view_id {vid}", path=str(path))
            seen_ids.add(vid)
            matches = []
            for name, entry in native_by_name.items():
                diff_r = max(abs(header["R"][i][j] - entry["R_wc"][i][j])
                             for i in range(3) for j in range(3))
                diff_t = max(abs(header["t"][i] - entry["t"][i]) for i in range(3))
                if max(diff_r, diff_t) <= POSE_MATCH_TOL:
                    matches.append((name, max(diff_r, diff_t)))
            if not matches:
                raise AuditRefusal(
                    "view_mapping_unproven",
                    f"AMDP view {vid} pose matches no native image within {POSE_MATCH_TOL}",
                    view_id=vid, path=str(path))
            assigned = sources["images_txt"].get(vid)
            if assigned is None:
                raise AuditRefusal("view_mapping_unproven",
                                   f"AMDP view {vid} has no images.txt record",
                                   view_id=vid, path=str(path))
            assigned_diff = {n: d for n, d in matches}.get(assigned)
            if assigned_diff is None:
                raise AuditRefusal(
                    "view_mapping_unproven",
                    f"AMDP view {vid} pose does not match its images.txt name {assigned!r}",
                    view_id=vid, assigned=assigned,
                    matched_names=[n for n, _ in matches], path=str(path))
            max_pose_diff = max(max_pose_diff, assigned_diff)
            if len(matches) == 1:
                unique_mapping[vid] = matches[0][0]
            else:
                all_unique = False
                amdp_ambiguous.append(vid)
            amdp_dims.add((header["width"], header["height"]))
        if seen_ids != set(sources["images_txt"]):
            raise AuditRefusal("view_mapping_unproven",
                               "AMDP view ids do not cover exactly the images.txt ids",
                               amdp_view_ids=sorted(seen_ids),
                               images_view_ids=sorted(sources["images_txt"]))
        if all_unique:
            sources["amdp_headers"] = unique_mapping
    if len(sources) < 2:
        raise AuditRefusal("view_mapping_unproven",
                           "view-id->name needs at least two independent sources",
                           sources_present=sorted(sources))
    all_ids: set[int] = set()
    for mapping in sources.values():
        all_ids |= set(mapping)
        if set(mapping.values()) != frame_set:
            raise AuditRefusal("view_mapping_unproven",
                               "a mapping source does not cover exactly the reference frames",
                               source_names=sorted(mapping.values()))
        if len(set(mapping.values())) != len(mapping):
            raise AuditRefusal("view_mapping_unproven",
                               "a mapping source has duplicate names")
    agreed: dict[int, str] = {}
    for vid in sorted(all_ids):
        names = {mapping[vid] for mapping in sources.values() if vid in mapping}
        if len(names) != 1:
            raise AuditRefusal("view_mapping_unproven",
                               f"mapping sources disagree for view id {vid}",
                               view_id=vid, names=sorted(names),
                               by_source={k: v.get(vid) for k, v in sources.items()})
        agreed[vid] = next(iter(names))
    if set(agreed.values()) != frame_set or len(agreed) != len(frames):
        raise AuditRefusal("view_mapping_unproven",
                           "agreed mapping does not cover exactly the reference frames")
    # duplicate native poses (within tolerance): pose alone cannot
    # separate these names; they are listed, never silently merged.
    duplicate_groups: list[list[str]] = []
    names_sorted = sorted(native_by_name)
    grouped: set[str] = set()
    for i, name_i in enumerate(names_sorted):
        if name_i in grouped:
            continue
        group = [name_i]
        entry_i = native_by_name[name_i]
        for name_j in names_sorted[i + 1:]:
            entry_j = native_by_name[name_j]
            diff_r = max(abs(entry_i["R_wc"][x][y] - entry_j["R_wc"][x][y])
                         for x in range(3) for y in range(3))
            diff_c = max(abs(entry_i["center"][k] - entry_j["center"][k])
                         for k in range(3))
            if diff_r <= POSE_MATCH_TOL and diff_c <= POSE_MATCH_TOL:
                group.append(name_j)
        if len(group) > 1:
            duplicate_groups.append(group)
            grouped.update(group)
    return {
        "id_to_name": {int(k): v for k, v in sorted(agreed.items())},
        "sources_present": sorted(sources),
        "source_mappings": {k: {str(i): n for i, n in sorted(v.items())}
                            for k, v in sources.items()},
        "pose_match_tolerance": POSE_MATCH_TOL,
        "amdp_pose_max_diff_to_assigned": max_pose_diff if amdp_files else None,
        "amdp_pose_ambiguous_view_ids": sorted(amdp_ambiguous),
        "duplicate_pose_groups": duplicate_groups,
        "model_json_dimensions": sorted([list(d) for d in dims_model]),
        "amdp_dimensions": sorted([list(d) for d in amdp_dims]),
    }


# --------------------------------------------------------------------------
# depth-range document validation
# --------------------------------------------------------------------------

def validate_depth_range(document: Any, frames_count: int) -> dict[str, Any]:
    if not isinstance(document, dict):
        raise AuditRefusal("depth_range_invalid", "depth-range.json is not an object")
    consensus = document.get("consensus") or {}
    views = document.get("views")
    if not isinstance(views, list) or len(views) != frames_count:
        raise AuditRefusal("depth_range_invalid",
                           "depth-range view count does not equal frame count",
                           views=len(views) if isinstance(views, list) else None,
                           frames=frames_count)
    glob = consensus.get("global")
    if not (isinstance(glob, list) and len(glob) == 2):
        raise AuditRefusal("depth_range_invalid", "consensus global range missing")
    global_min = _finite_float(glob[0], "global min")
    global_max = _finite_float(glob[1], "global max")
    if not (0.0 < global_min < global_max):
        raise AuditRefusal("depth_range_invalid", "global range is not 0 < min < max",
                           global_min=global_min, global_max=global_max)
    seen: set[int] = set()
    parsed_views = []
    for view in views:
        if not isinstance(view, dict):
            raise AuditRefusal("depth_range_invalid", "a depth-range view is not an object")
        vid = view.get("view")
        if isinstance(vid, bool) or not isinstance(vid, int) or vid in seen:
            raise AuditRefusal("depth_range_invalid",
                               f"duplicate/invalid depth-range view id {vid!r}")
        seen.add(vid)
        rng = view.get("range")
        if not (isinstance(rng, list) and len(rng) == 2):
            raise AuditRefusal("depth_range_invalid", f"view {vid} range missing")
        lo = _finite_float(rng[0], f"view {vid} range min")
        hi = _finite_float(rng[1], f"view {vid} range max")
        if not lo < hi:
            raise AuditRefusal("depth_range_invalid", f"view {vid} range unordered")
        if lo < global_min - 1e-9 or hi > global_max + 1e-9:
            raise AuditRefusal("depth_range_invalid",
                               f"view {vid} range outside global bounds",
                               view=vid, range=[lo, hi], global_range=[global_min, global_max])
        summary = view.get("summary") or {}
        parsed = {
            "view": vid,
            "samples": view.get("samples"), "used": view.get("used"),
            "rejected_outside": view.get("rejected_outside"),
            "coverage": view.get("coverage"), "source": view.get("source"),
            "range": [lo, hi],
            "core": view.get("core"),
            "summary": {k: summary.get(k) for k in
                        ("min", "q05", "q25", "q50", "q75", "q95", "max")},
            "rejected": view.get("rejected"),
        }
        for key in ("samples", "used"):
            value = parsed[key]
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise AuditRefusal("depth_range_invalid",
                                   f"view {vid} {key} is not a non-negative integer")
        if parsed["used"] > parsed["samples"]:
            raise AuditRefusal("depth_range_invalid", f"view {vid} used > samples")
        for key, value in parsed["summary"].items():
            if value is not None:
                parsed["summary"][key] = _finite_float(value, f"view {vid} summary {key}")
        parsed_views.append(parsed)
    if seen != set(range(1, frames_count + 1)):
        raise AuditRefusal("depth_range_invalid",
                           "depth-range view ids are not exactly 1..N",
                           view_ids=sorted(seen))
    parsed_views.sort(key=lambda item: item["view"])
    return {
        "policy": document.get("policy"),
        "consensus": {
            "weak": consensus.get("weak"),
            "admitted_views": consensus.get("admitted_views"),
            "views_with_samples": consensus.get("views_with_samples"),
            "retained_low_views": consensus.get("retained_low_views"),
            "retained_high_views": consensus.get("retained_high_views"),
            "global": [global_min, global_max],
            "global_core": consensus.get("global_core"),
            "fallback": consensus.get("fallback"),
        },
        "views": parsed_views,
        "total_samples": sum(v["samples"] for v in parsed_views),
        "total_used": sum(v["used"] for v in parsed_views),
    }


def load_depth_range(dense_dir: Path, frames_count: int) -> dict[str, Any]:
    path = dense_dir / "depth-range.json"
    if not path.is_file():
        raise AuditRefusal("depth_range_missing", f"depth-range.json missing: {path}",
                           path=str(path))
    document = _load_json(path, "depth-range.json")
    parsed = validate_depth_range(document, frames_count)
    parsed["path"] = str(path)
    parsed["sha256"] = sha256_file(path)
    return parsed


# --------------------------------------------------------------------------
# Sim3 (existing protocol, cross-checked)
# --------------------------------------------------------------------------

def compute_sim3(model_dir: Path, reference_path: Path, *, native_by_name,
                 reference) -> dict[str, Any]:
    try:
        alignment = surface_score.camera_alignment(model_dir, reference_path)
    except surface_score.ScoreError as error:
        raise AuditRefusal("sim3_failed", error.reason, scorer_code=error.code,
                           **error.details) from error
    frames = reference["frames"]
    if int(alignment["n_cameras"]) != len(frames):
        raise AuditRefusal("sim3_failed",
                           "Sim3 common-camera count is not the full frame set",
                           n_cameras=alignment["n_cameras"], frames=len(frames))
    scale = _finite_float(alignment["scale"], "Sim3 scale")
    if scale <= 0:
        raise AuditRefusal("sim3_failed", "Sim3 scale is not positive")
    # cross-check with camera_report.umeyama on name-matched centres
    src = np.array([native_by_name[name]["center"] for name in frames], dtype=float)
    dst = np.array(reference["centers"], dtype=float)
    try:
        scale2, r2, t2 = camera_report.umeyama(src, dst)
    except Exception as error:  # noqa: BLE001
        raise AuditRefusal("sim3_failed", f"cross-check Umeyama failed: {error}") from error
    rot1 = np.array(alignment["rotation"], dtype=float)
    t1 = np.array(alignment["translation"], dtype=float)
    scale_rel = _rel_diff(scale, float(scale2))
    r_entry = float(np.max(np.abs(rot1 - np.array(r2, dtype=float)))) if rot1.size else 0.0
    t_diff = float(np.max(np.abs(t1 - np.array(t2, dtype=float)))) if t1.size else 0.0
    if (scale_rel > SIM3_CROSS_SCALE_REL_TOL or r_entry > SIM3_CROSS_R_ENTRY_TOL
            or t_diff > SIM3_CROSS_T_TOL_MM):
        raise AuditRefusal("sim3_protocol_disagreement",
                           "Horn and SVD Sim3 fits disagree beyond tolerance",
                           scale_rel=scale_rel, rotation_entry_diff=r_entry,
                           translation_diff_mm=t_diff)
    per_view = []
    for index, name in enumerate(frames):
        native_center = np.array(native_by_name[name]["center"], dtype=float)
        aligned_center = scale * (rot1 @ native_center) + t1
        center_residual = float(np.linalg.norm(aligned_center - dst[index]))
        native_cw = np.array(native_by_name[name]["R_wc"], dtype=float).T
        ref_cw = np.array(reference["rotations_cw"][index], dtype=float)
        rotation_residual = surface_score.rotation_angle_deg(
            (rot1 @ native_cw).tolist(), ref_cw.tolist())
        per_view.append({
            "name": name,
            "center_residual_mm": center_residual,
            "rotation_residual_deg": float(rotation_residual),
        })
    return {
        "alignment": alignment,
        "cross_check": {
            "method": "camera_report.umeyama (SVD) on the same name-matched centres",
            "scale_rel_diff": scale_rel,
            "rotation_entry_max_diff": r_entry,
            "translation_max_diff_mm": t_diff,
            "tolerances": {"scale_rel": SIM3_CROSS_SCALE_REL_TOL,
                           "rotation_entry": SIM3_CROSS_R_ENTRY_TOL,
                           "translation_mm": SIM3_CROSS_T_TOL_MM},
        },
        "per_view_residuals": per_view,
    }


def apply_sim3(points: Any, alignment: dict[str, Any]) -> np.ndarray:
    arr = np.asarray(points, dtype=float)
    scale = float(alignment["scale"])
    rot = np.asarray(alignment["rotation"], dtype=float)
    trans = np.asarray(alignment["translation"], dtype=float)
    return scale * (arr @ rot.T) + trans


def invert_sim3(points: Any, alignment: dict[str, Any]) -> np.ndarray:
    """Truth-frame points -> native frame: p_nat = R^T (p_ref - t) / s."""
    arr = np.asarray(points, dtype=float)
    scale = float(alignment["scale"])
    rot = np.asarray(alignment["rotation"], dtype=float)
    trans = np.asarray(alignment["translation"], dtype=float)
    if scale <= 0 or not math.isfinite(scale):
        raise AuditRefusal("sim3_failed", "cannot invert a non-positive Sim3 scale")
    return ((arr - trans) @ rot) / scale


# --------------------------------------------------------------------------
# W30 all-vertex replication (verbatim population, W31 dimensions)
# --------------------------------------------------------------------------

def all_vertex_depths(vertices, reference, width: int, height: int):
    """Replicates W30 `_truth_depth_extent`: every truth vertex, reference
    cameras, cz>1e-6, u=f*cx/cz+principal in [0,W-1].  Hidden (back-surface
    and occluded) vertices are included exactly as in W30."""
    verts = np.asarray(vertices, dtype=float)
    focal = float(reference["focal"])
    principal = reference["principal"]
    depths: list[float] = []
    behind = 0
    outside = 0
    for center, rotation in zip(reference["centers"], reference["rotations_cw"]):
        rel = verts - np.asarray(center, dtype=float)
        cam = rel @ np.asarray(rotation, dtype=float)  # columns of R_cw dotted: R^T rel
        # cam[:,k] = rel . column_k(R_cw), matching W30's explicit sums.
        cz_all = cam[:, 2]
        valid = cz_all > 1e-6
        behind += int(np.count_nonzero(~valid))
        cz = cz_all[valid]
        sub = cam[valid]
        u = focal * sub[:, 0] / cz + float(principal[0])
        v = focal * sub[:, 1] / cz + float(principal[1])
        inside = (u >= 0.0) & (u <= width - 1) & (v >= 0.0) & (v <= height - 1)
        outside += int(np.count_nonzero(~inside))
        depths.extend(float(z) for z in cz[inside])
    if not depths:
        raise AuditRefusal("truth_extent_missing", "truth has no in-image depth")
    return depths, {"behind_camera": behind, "out_of_image": outside,
                    "included": len(depths)}


# --------------------------------------------------------------------------
# z-buffer rasterisation (first hit per pixel-centre ray)
# --------------------------------------------------------------------------

def _clip_triangle_near(pts_cam, tris, tri_id, near_eps, out_verts, out_tris, out_src):
    """Clip one camera-space triangle against z >= near_eps (Sutherland).
    Fully-front triangles keep their original vertex indices."""
    tri = tris[tri_id]
    coords = [pts_cam[i] for i in tri]
    if all(float(p[2]) >= near_eps for p in coords):
        out_tris.append(tuple(tri))
        out_src.append(tri_id)
        return
    polygon = [tuple(float(c) for c in p) for p in coords]
    clipped: list[tuple[float, float, float]] = []
    for current, previous in zip(polygon, polygon[-1:] + polygon[:-1]):
        cur_in = current[2] >= near_eps
        prev_in = previous[2] >= near_eps
        if cur_in != prev_in:
            frac = (near_eps - previous[2]) / (current[2] - previous[2])
            clipped.append(tuple(previous[k] + frac * (current[k] - previous[k])
                                 for k in range(3)))
        if cur_in:
            clipped.append(current)
    if len(clipped) < 3:
        return
    base_index = len(out_verts)
    for point in clipped:
        out_verts.append(point)
    for k in range(1, len(clipped) - 1):
        out_tris.append((base_index, base_index + k, base_index + k + 1))
        out_src.append(tri_id)


@njit
def _rasterize_loops(verts_cam, tris, src, fx, fy, cx, cy, width, height,
                     near_eps, zbuf, idbuf):
    for out_idx in range(tris.shape[0]):
        ia = tris[out_idx, 0]
        ib = tris[out_idx, 1]
        ic = tris[out_idx, 2]
        ax = verts_cam[ia, 0]; ay = verts_cam[ia, 1]; az = verts_cam[ia, 2]
        bx = verts_cam[ib, 0]; by = verts_cam[ib, 1]; bz = verts_cam[ib, 2]
        cxv = verts_cam[ic, 0]; cyv = verts_cam[ic, 1]; czv = verts_cam[ic, 2]
        if az <= near_eps or bz <= near_eps or czv <= near_eps:
            continue
        ux0 = bx - ax; uy0 = by - ay; uz0 = bz - az
        ux1 = cxv - ax; uy1 = cyv - ay; uz1 = czv - az
        nx = uy0 * uz1 - uz0 * uy1
        ny = uz0 * ux1 - ux0 * uz1
        nz = ux0 * uy1 - uy0 * ux1
        if nx * nx + ny * ny + nz * nz <= 0.0:
            continue
        ua = fx * ax / az + cx
        va = fy * ay / az + cy
        ub = fx * bx / bz + cx
        vb = fy * by / bz + cy
        uc = fx * cxv / czv + cx
        vc = fy * cyv / czv + cy
        umin = ua
        if ub < umin: umin = ub
        if uc < umin: umin = uc
        umax = ua
        if ub > umax: umax = ub
        if uc > umax: umax = uc
        vmin = va
        if vb < vmin: vmin = vb
        if vc < vmin: vmin = vc
        vmax = va
        if vb > vmax: vmax = vb
        if vc > vmax: vmax = vc
        col0 = int(math.floor(umin - 0.5))
        col1 = int(math.floor(umax - 0.5))
        row0 = int(math.floor(vmin - 0.5))
        row1 = int(math.floor(vmax - 0.5))
        if col0 < 0: col0 = 0
        if row0 < 0: row0 = 0
        if col1 > width - 1: col1 = width - 1
        if row1 > height - 1: row1 = height - 1
        if col1 < col0 or row1 < row0:
            continue
        dot00 = ux0 * ux0 + uy0 * uy0 + uz0 * uz0
        dot01 = ux0 * ux1 + uy0 * uy1 + uz0 * uz1
        dot11 = ux1 * ux1 + uy1 * uy1 + uz1 * uz1
        den = dot00 * dot11 - dot01 * dot01
        if den == 0.0:
            continue
        na = nx * ax + ny * ay + nz * az
        for row in range(row0, row1 + 1):
            dy = (row + 0.5 - cy) / fy
            for col in range(col0, col1 + 1):
                dx = (col + 0.5 - cx) / fx
                denom = nx * dx + ny * dy + nz
                if denom == 0.0:
                    continue
                s = na / denom
                if s <= near_eps or s >= zbuf[row, col]:
                    continue
                px = s * dx - ax
                py = s * dy - ay
                pz = s - az
                d20 = px * ux0 + py * uy0 + pz * uz0
                d21 = px * ux1 + py * uy1 + pz * uz1
                ubar = (d20 * dot11 - d21 * dot01) / den
                vbar = (d21 * dot00 - d20 * dot01) / den
                if ubar >= -1e-9 and vbar >= -1e-9 and ubar + vbar <= 1.0 + 1e-9:
                    zbuf[row, col] = s
                    idbuf[row, col] = src[out_idx]


def rasterize_visible(verts_world, triangles, camera):
    """First-hit camera-z per pixel-centre ray.  `camera` has center,
    R_cw (camera-to-world), fx, fy, cx, cy (file principal point), W, H.
    Returns (zbuf float HxW with inf for miss, idbuf int32 source triangle)."""
    width = int(camera["width"]); height = int(camera["height"])
    if width <= 0 or height <= 0:
        raise AuditRefusal("dimensions_invalid", "raster dimensions must be positive")
    verts = np.asarray(verts_world, dtype=float)
    center = np.asarray(camera["center"], dtype=float)
    rot_cw = np.asarray(camera["R_cw"], dtype=float)
    cam = (verts - center) @ rot_cw
    out_verts: list[tuple[float, float, float]] = [tuple(float(v) for v in row) for row in cam]
    out_tris: list[tuple[int, int, int]] = []
    out_src: list[int] = []
    for tri_id in range(len(triangles)):
        _clip_triangle_near(cam, triangles, tri_id, NEAR_EPS,
                            out_verts, out_tris, out_src)
    zbuf = np.full((height, width), np.inf, dtype=float)
    idbuf = np.full((height, width), -1, dtype=np.int32)
    if out_tris:
        _rasterize_loops(
            np.asarray(out_verts, dtype=float),
            np.asarray(out_tris, dtype=np.int64),
            np.asarray(out_src, dtype=np.int64),
            float(camera["fx"]), float(camera["fy"]),
            float(camera["cx"]), float(camera["cy"]),
            width, height, NEAR_EPS, zbuf, idbuf)
    return zbuf, idbuf


def visible_depths(zbuf) -> np.ndarray:
    finite = zbuf[np.isfinite(zbuf)]
    return finite[finite > NEAR_EPS]


def classify_depths_against_bounds(depths: Any, lo: float, hi: float) -> dict[str, Any]:
    values = [float(v) for v in depths]
    below = sum(1 for v in values if v < lo)
    above = sum(1 for v in values if v > hi)
    inside = len(values) - below - above
    total = len(values)
    return {
        "total": total, "below": below, "inside": inside, "above": above,
        "below_fraction": below / total if total else None,
        "above_fraction": above / total if total else None,
        "inside_fraction": inside / total if total else None,
    }


def project_points(points: Any, camera) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Camera coordinates, u/v (file coordinates) for world points."""
    pts = np.asarray(points, dtype=float)
    center = np.asarray(camera["center"], dtype=float)
    rot_cw = np.asarray(camera["R_cw"], dtype=float)
    cam = (pts - center) @ rot_cw
    cz = cam[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = float(camera["fx"]) * cam[:, 0] / cz + float(camera["cx"])
        v = float(camera["fy"]) * cam[:, 1] / cz + float(camera["cy"])
    return cam, u, v


# --------------------------------------------------------------------------
# regions / miss classification (pure logic, frozen before attribution)
# --------------------------------------------------------------------------

def assign_region(point, regions: list[dict[str, Any]]) -> str:
    for region in regions:
        kind = region.get("kind")
        if kind == "sphere":
            centre = region["centre"]
            radius = float(region["radius"]) * float(region.get("radius_tolerance_factor", 1.01))
            if math.dist(point, centre) <= radius:
                return str(region["name"])
        elif kind == "box":
            bounds = region["bounds"]  # [xmin,xmax,ymin,ymax,zmin,zmax]
            if (bounds[0] <= point[0] <= bounds[1] and bounds[2] <= point[1] <= bounds[3]
                    and bounds[4] <= point[2] <= bounds[5]):
                return str(region["name"])
        else:
            raise AuditRefusal("region_invalid", f"unknown region kind {kind!r}",
                               region=region)
    return "other"


def classify_sample(*, hit: bool, n_visible: int, n_inside_perview: int,
                    n_inside_global: int, n_below_global: int, n_above_global: int) -> str:
    prefix = "covered" if hit else "missed"
    if n_visible <= 0:
        return f"{prefix}_never_visible"
    if n_inside_perview > 0:
        return f"{prefix}_visible_inside_perview_range"
    if n_inside_global > 0:
        return f"{prefix}_visible_inside_global_only"
    if n_below_global > 0 and n_above_global > 0:
        return f"{prefix}_range_clipped_both_sides"
    if n_below_global > 0:
        return f"{prefix}_range_clipped_below_in_all_visible_views"
    if n_above_global > 0:
        return f"{prefix}_range_clipped_above_in_all_visible_views"
    return f"{prefix}_visibility_unclassified"  # unreachable given counters


def _tally(counter: dict[str, int], key: str) -> None:
    counter[key] = counter.get(key, 0) + 1


# --------------------------------------------------------------------------
# core single-run audit
# --------------------------------------------------------------------------

def _check_run_path_allowed(run_root: Path) -> None:
    lowered = str(run_root).lower()
    for token in ("interrupted", "reserved", "closed-comparison"):
        if token in lowered:
            raise AuditRefusal("excluded_run_root",
                               f"run root contains excluded token {token!r}; "
                               "refusing to read it",
                               run_root=str(run_root))


def audit_single(*, control_path: Path | None, control_document: dict[str, Any] | None,
                 run_root: Path, reference_path: Path, truth_path: Path,
                 model_dir: Path, dense_dir: Path, mesh_path: Path,
                 results_path: Path | None = None,
                 samples: int = 3000, seed: int = 12345, tau_mm: float = 5.0,
                 regions: list[dict[str, Any]] | None = None,
                 gap_checks: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    regions = regions or []
    gap_checks = gap_checks or []
    _check_run_path_allowed(run_root)
    _check_run_path_allowed(model_dir)
    _check_run_path_allowed(dense_dir)
    if tau_mm <= 0 or not math.isfinite(tau_mm):
        raise AuditRefusal("tau_invalid", "tau must be positive and finite")
    if control_document is None:
        if control_path is None:
            raise AuditRefusal("control_missing", "audit needs a control document")
        control_document = _load_json(control_path, "control manifest")
    if not isinstance(control_document, dict):
        raise AuditRefusal("control_invalid", "control manifest is not an object")
    kind = control_document.get("kind")

    reference = load_reference(reference_path)
    frames = reference["frames"]
    native = load_native_model(model_dir)
    native_by_name = native["by_name"]
    check_exact_name_set(native_by_name, frames)

    depth_range = load_depth_range(dense_dir, len(frames))
    by_view = {view["view"]: view for view in depth_range["views"]}

    mapping = establish_view_name_mapping(
        native_by_name=native_by_name, frames=frames, dense_dir=dense_dir)
    model_dims = {tuple(d) for d in mapping["model_json_dimensions"]}
    amdp_dims = {tuple(d) for d in mapping["amdp_dimensions"]}
    rig = control_document.get("rig") or {}
    rig_dims = None
    if isinstance(rig.get("width"), int) and isinstance(rig.get("height"), int):
        rig_dims = (int(rig["width"]), int(rig["height"]))
    native_dims = {(e["width"], e["height"]) for e in native_by_name.values()}
    dims = establish_dimensions(
        reference_declared=tuple(reference["declared_dimensions"]) if reference["declared_dimensions"] else None,
        control_rig=rig_dims, native_dims=native_dims,
        model_json_dims=model_dims, amdp_dims=amdp_dims)
    width, height = dims["width"], dims["height"]

    sim3 = compute_sim3(model_dir, reference_path,
                        native_by_name=native_by_name, reference=reference)
    alignment = sim3["alignment"]
    scale = float(alignment["scale"])

    truth_vertices, truth_triangles, truth_info = load_mesh_checked(truth_path, "truth")
    recon_vertices_raw, recon_triangles, recon_info = load_mesh_checked(mesh_path, "reconstructed")
    recon_vertices = [tuple(float(v) for v in row)
                      for row in apply_sim3(recon_vertices_raw, alignment)]

    # --- cameras by name, both frames
    ref_cameras: dict[str, Any] = {}
    for index, name in enumerate(frames):
        ref_cameras[name] = {
            "center": reference["centers"][index],
            "R_cw": reference["rotations_cw"][index],
            "fx": reference["focal"], "fy": reference["focal"],
            "cx": reference["principal"][0], "cy": reference["principal"][1],
            "width": width, "height": height,
        }
    nat_cameras: dict[str, Any] = {}
    for name in frames:
        entry = native_by_name[name]
        r_wc = np.asarray(entry["R_wc"], dtype=float)
        nat_cameras[name] = {
            "center": entry["center"],
            "R_cw": (r_wc.T).tolist(),
            "fx": entry["fx"], "fy": entry["fy"],
            "cx": entry["cx"], "cy": entry["cy"],
            "width": entry["width"], "height": entry["height"],
        }
    cam_by_name_residual = {row["name"]: row for row in sim3["per_view_residuals"]}

    # --- deterministic truth surface samples (completeness seed/tau protocol)
    sample_points, sample_tris = sample_surface_with_triangles(
        truth_vertices, truth_triangles, samples, seed + 1)
    sample_points_np = np.asarray(sample_points, dtype=float)
    sample_regions = [assign_region(point, regions) for point in sample_points]
    recon_bvh = TriBVH(recon_vertices, recon_triangles)
    sample_distances: list[float] = []
    for point in sample_points:
        distance = recon_bvh.nearest(point)
        sample_distances.append(float(distance) if distance is not None else math.inf)
    sample_hit = [d <= tau_mm for d in sample_distances]

    # native-frame truth for range attribution (inverse Sim3, evaluation only)
    truth_native_np = invert_sim3(np.asarray(truth_vertices, dtype=float), alignment)
    truth_native = [tuple(float(v) for v in row) for row in truth_native_np]
    samples_native_np = invert_sim3(sample_points_np, alignment)

    global_min, global_max = depth_range["consensus"]["global"]
    n_samples = len(sample_points)
    vis_count = [0] * n_samples
    vis_count_ref = [0] * n_samples
    inside_perview = [0] * n_samples
    inside_global = [0] * n_samples
    below_global = [0] * n_samples
    above_global = [0] * n_samples
    edge_ambiguous = [0] * n_samples

    per_view: list[dict[str, Any]] = []
    pooled_visible_ref: list[float] = []
    pooled_visible_nat: list[float] = []
    # iterate views in native IMAGE_ID order (= depth-range view id)
    for view_id in sorted(mapping["id_to_name"]):
        name = mapping["id_to_name"][view_id]
        view_range = by_view[view_id]
        lo_v, hi_v = view_range["range"]

        # reference-frame visible raster
        zbuf_ref, idbuf_ref = rasterize_visible(truth_vertices, truth_triangles,
                                                ref_cameras[name])
        depths_ref = visible_depths(zbuf_ref)
        pooled_visible_ref.extend(float(v) for v in depths_ref)
        cam_ref, u_ref, v_ref = project_points(sample_points_np, ref_cameras[name])
        cz_ref = cam_ref[:, 2]
        col_ref = np.floor(u_ref).astype(int)
        row_ref = np.floor(v_ref).astype(int)
        for idx in range(n_samples):
            if cz_ref[idx] <= NEAR_EPS:
                continue
            if not (0 <= col_ref[idx] < width and 0 <= row_ref[idx] < height):
                continue
            if int(idbuf_ref[row_ref[idx], col_ref[idx]]) == sample_tris[idx]:
                vis_count_ref[idx] += 1

        # native-frame visible raster (the frame ranges were applied in)
        zbuf_nat, idbuf_nat = rasterize_visible(truth_native, truth_triangles,
                                                nat_cameras[name])
        depths_nat = visible_depths(zbuf_nat)
        pooled_visible_nat.extend(float(v) for v in depths_nat)
        cam_nat, u_nat, v_nat = project_points(samples_native_np, nat_cameras[name])
        cz_nat = cam_nat[:, 2]
        col_nat = np.floor(u_nat).astype(int)
        row_nat = np.floor(v_nat).astype(int)
        src_arr = sample_tris
        for idx in range(n_samples):
            cz = float(cz_nat[idx])
            if cz <= NEAR_EPS:
                continue
            if not (0 <= col_nat[idx] < width and 0 <= row_nat[idx] < height):
                continue
            hit_id = int(idbuf_nat[row_nat[idx], col_nat[idx]])
            if hit_id == src_arr[idx]:
                vis_count[idx] += 1
                if lo_v <= cz <= hi_v:
                    inside_perview[idx] += 1
                if global_min <= cz <= global_max:
                    inside_global[idx] += 1
                if cz < global_min:
                    below_global[idx] += 1
                if cz > global_max:
                    above_global[idx] += 1
            elif hit_id >= 0:
                hit_cz = float(zbuf_nat[row_nat[idx], col_nat[idx]])
                if math.isfinite(hit_cz) and abs(hit_cz - cz) <= EDGE_AMBIGUOUS_REL_TOL * cz:
                    edge_ambiguous[idx] += 1

        clip_perview = classify_depths_against_bounds(depths_nat, lo_v, hi_v)
        clip_global = classify_depths_against_bounds(depths_nat, global_min, global_max)
        clip_global_mm = classify_depths_against_bounds(
            depths_ref, global_min * scale, global_max * scale)
        sparse = view_range["summary"]
        native_entry = native_by_name[name]
        focal_error_pct = None
        if reference["focal"] > 0:
            focal_error_pct = 100.0 * max(
                abs(native_entry["fx"] - reference["focal"]),
                abs(native_entry["fy"] - reference["focal"])) / reference["focal"]
        per_view.append({
            "view": view_id,
            "name": name,
            "native_image_id": native_by_name[name]["image_id"],
            "sparse": {
                "samples": view_range["samples"], "used": view_range["used"],
                "coverage": view_range["coverage"], "source": view_range["source"],
                "summary": sparse, "range": [lo_v, hi_v],
            },
            "visible_ref_mm": depth_stats(depths_ref),
            "visible_native": depth_stats(depths_nat),
            "visible_native_scaled_to_mm": {
                key: (value * scale if isinstance(value, (int, float)) and key != "n" else value)
                for key, value in depth_stats(depths_nat).items()},
            "clipping_native_perview": clip_perview,
            "clipping_native_global": clip_global,
            "clipping_ref_mm_vs_scaled_global": clip_global_mm,
            "sparse_q05_minus_visible_q02_native":
                (sparse.get("q05") - depth_stats(depths_nat)["q02"])
                if sparse.get("q05") is not None and len(depths_nat) else None,
            "camera": {
                "native_model": native_entry["camera_model"],
                "native_fx": native_entry["fx"], "native_fy": native_entry["fy"],
                "native_cx_file": native_entry["cx"], "native_cy_file": native_entry["cy"],
                "native_distortion_discarded_by_dense_import": native_entry["distortion"],
                "focal_error_pct_vs_reference": focal_error_pct,
                "center_residual_mm": cam_by_name_residual[name]["center_residual_mm"],
                "rotation_residual_deg": cam_by_name_residual[name]["rotation_residual_deg"],
            },
        })

    # --- W30 all-vertex population (replication)
    all_depths, all_counts = all_vertex_depths(truth_vertices, reference, width, height)
    all_stats = depth_stats(all_depths)
    visible_ref_stats = depth_stats(pooled_visible_ref)
    visible_nat_stats = depth_stats(pooled_visible_nat)

    # sparse denominators exactly as W30 range_gate
    sparse_q50s = [float(v["summary"]["q50"]) for v in depth_range["views"]
                   if v["summary"].get("q50") is not None and float(v["summary"]["q50"]) > 0]
    if not sparse_q50s:
        raise AuditRefusal("depth_range_invalid", "no positive sparse q50 for W30 median")
    global_median_sparse = float(statistics.median(sparse_q50s))
    # median-of-per-view-medians for visible populations (native and ref)
    ref_perview_medians = [row["visible_ref_mm"]["q50"] for row in per_view
                           if row["visible_ref_mm"]["q50"] is not None]
    nat_perview_medians = [row["visible_native"]["q50"] for row in per_view
                           if row["visible_native"]["q50"] is not None]
    all_perview = None  # all-vertex per-view medians computed below only if cheap
    # pooled all-vertex median is all_stats q50; per-view all-vertex medians:
    all_medians: list[float] = []
    verts_np = np.asarray(truth_vertices, dtype=float)
    for center, rotation in zip(reference["centers"], reference["rotations_cw"]):
        rel = verts_np - np.asarray(center, dtype=float)
        cam = rel @ np.asarray(rotation, dtype=float)
        cz = cam[:, 2]
        valid = cz > 1e-6
        czv = cz[valid]
        sub = cam[valid]
        u = reference["focal"] * sub[:, 0] / czv + reference["principal"][0]
        v = reference["focal"] * sub[:, 1] / czv + reference["principal"][1]
        inside = (u >= 0.0) & (u <= width - 1) & (v >= 0.0) & (v <= height - 1)
        vals = sorted(float(z) for z in czv[inside])
        if vals:
            all_medians.append(quantile(vals, 0.5))
    all_perview = float(statistics.median(all_medians)) if all_medians else None

    def ratio(num_stats, qnum, denom):
        if denom is None or denom == 0 or num_stats.get(qnum) is None:
            return None
        return float(num_stats[qnum]) / float(denom)

    near_ratio_observed = global_min / global_median_sparse
    far_ratio_observed = global_max / global_median_sparse
    subject = {
        "global_median_sparse_q50": global_median_sparse,
        "near_ratio_global_over_sparse_median": near_ratio_observed,
        "far_ratio_global_over_sparse_median": far_ratio_observed,
        "expected_near_allvertex_q02_over_pooled_median":
            ratio(all_stats, "q02", all_stats["q50"]),
        "expected_far_allvertex_q98_over_pooled_median":
            ratio(all_stats, "q98", all_stats["q50"]),
        "expected_min_allvertex_over_pooled_median":
            ratio(all_stats, "min", all_stats["q50"]),
        "expected_max_allvertex_over_pooled_median":
            ratio(all_stats, "max", all_stats["q50"]),
        "visible_ref_q02_over_pooled_median":
            ratio(visible_ref_stats, "q02", visible_ref_stats["q50"]),
        "visible_ref_q98_over_pooled_median":
            ratio(visible_ref_stats, "q98", visible_ref_stats["q50"]),
        "visible_ref_median_of_perview_medians_mm":
            float(statistics.median(ref_perview_medians)) if ref_perview_medians else None,
        "visible_native_median_of_perview_medians":
            float(statistics.median(nat_perview_medians)) if nat_perview_medians else None,
        "allvertex_median_of_perview_medians_mm": all_perview,
        "w30_gate_near_factor": W30_RANGE_GATES["subject_near_factor"],
        "w30_gate_far_factor": W30_RANGE_GATES["subject_far_factor"],
        "w30_gate_near_pruned_replicated":
            bool(all_stats["q50"] and near_ratio_observed >
                 ratio(all_stats, "q02", all_stats["q50"]) * W30_RANGE_GATES["subject_near_factor"]),
        "w30_gate_far_pruned_replicated":
            bool(all_stats["q50"] and far_ratio_observed <
                 ratio(all_stats, "q98", all_stats["q50"]) * W30_RANGE_GATES["subject_far_factor"]),
    }
    # visible-population counterpart of the same ratio test (diagnostic only)
    if visible_ref_stats["q50"]:
        vis_near = visible_ref_stats["q02"] / visible_ref_stats["q50"]
        vis_far = visible_ref_stats["q98"] / visible_ref_stats["q50"]
        subject["visible_ref_near_ratio"] = vis_near
        subject["visible_ref_far_ratio"] = vis_far
        subject["visible_population_near_pruned_at_w30_factor"] = bool(
            near_ratio_observed > vis_near * W30_RANGE_GATES["subject_near_factor"])
        subject["visible_population_far_pruned_at_w30_factor"] = bool(
            far_ratio_observed < vis_far * W30_RANGE_GATES["subject_far_factor"])
    if visible_nat_stats["q50"]:
        subject["visible_native_near_ratio"] = visible_nat_stats["q02"] / visible_nat_stats["q50"]
        subject["visible_native_far_ratio"] = visible_nat_stats["q98"] / visible_nat_stats["q50"]

    # normalization decomposition (multiplicative steps, near side)
    def _safe_ratio(a, b):
        return (a / b) if (a is not None and b not in (None, 0)) else None
    exp_near_all = subject["expected_near_allvertex_q02_over_pooled_median"]
    vis_near_ref = subject.get("visible_ref_q02_over_pooled_median")
    decomposition = {
        "near": {
            "w30_expected_q02_allvertex_over_pooled_median": exp_near_all,
            "visible_q02_over_pooled_median_ref": vis_near_ref,
            "occlusion_step_visible_over_allvertex": _safe_ratio(vis_near_ref, exp_near_all),
            "observed_global_over_sparse_median": near_ratio_observed,
            "observed_over_w30_expected": _safe_ratio(near_ratio_observed, exp_near_all),
            "observed_over_visible": _safe_ratio(near_ratio_observed, vis_near_ref),
            "gate_near_factor": W30_RANGE_GATES["subject_near_factor"],
            "gate_margin_observed_over_expected": _safe_ratio(
                near_ratio_observed, exp_near_all),
        },
        "far": {
            "w30_expected_q98_allvertex_over_pooled_median":
                subject["expected_far_allvertex_q98_over_pooled_median"],
            "visible_q98_over_pooled_median_ref": subject.get("visible_ref_q98_over_pooled_median"),
            "occlusion_step_visible_over_allvertex": _safe_ratio(
                subject.get("visible_ref_q98_over_pooled_median"),
                subject["expected_far_allvertex_q98_over_pooled_median"]),
            "observed_global_over_sparse_median": far_ratio_observed,
            "observed_over_w30_expected": _safe_ratio(
                far_ratio_observed,
                subject["expected_far_allvertex_q98_over_pooled_median"]),
            "observed_over_visible": _safe_ratio(
                far_ratio_observed, subject.get("visible_ref_q98_over_pooled_median")),
            "gate_far_factor": W30_RANGE_GATES["subject_far_factor"],
        },
        "note": (
            "Steps compare like-quantile ratios across populations. The W30 gate "
            "compares a sparse-derived global bound (from per-view q05/q95 fences) "
            "normalised by the median of per-view sparse q50s against a pooled "
            "all-vertex truth quantile normalised by the pooled all-vertex median. "
            "Each step above isolates one population/denominator change; the "
            "native-frame pixel clipping fractions are the direct genuine-clipping "
            "measurement in the units the ranges were applied in."
        ),
    }

    # pooled clipping (native frame, pixel denominators)
    total_pix_nat = sum(row["clipping_native_perview"]["total"] for row in per_view)
    below_pv = sum(row["clipping_native_perview"]["below"] for row in per_view)
    above_pv = sum(row["clipping_native_perview"]["above"] for row in per_view)
    below_g = sum(row["clipping_native_global"]["below"] for row in per_view)
    above_g = sum(row["clipping_native_global"]["above"] for row in per_view)
    clipping = {
        "native_visible_pixels_total": total_pix_nat,
        "perview_below": below_pv, "perview_above": above_pv,
        "perview_outside_fraction": (below_pv + above_pv) / total_pix_nat if total_pix_nat else None,
        "global_below": below_g, "global_above": above_g,
        "global_outside_fraction": (below_g + above_g) / total_pix_nat if total_pix_nat else None,
        "global_min_native": global_min, "global_max_native": global_max,
        "global_min_mm_equivalent_via_sim3_scale": global_min * scale,
        "global_max_mm_equivalent_via_sim3_scale": global_max * scale,
        "sim3_scale_native_to_mm": scale,
    }
    worst_perview = sorted(
        per_view,
        key=lambda r: ((r["clipping_native_perview"]["below"] + r["clipping_native_perview"]["above"])
                       / r["clipping_native_perview"]["total"]
                       if r["clipping_native_perview"]["total"] else 0.0),
        reverse=True)[:5]
    worst_global = sorted(
        per_view,
        key=lambda r: ((r["clipping_native_global"]["below"] + r["clipping_native_global"]["above"])
                       / r["clipping_native_global"]["total"]
                       if r["clipping_native_global"]["total"] else 0.0),
        reverse=True)[:5]

    # pose/focal effect: ref visible ratios vs native visible ratios
    def _ratio_pair(stats_a, stats_b, key):
        if stats_a.get(key) is None or stats_b.get(key) is None or not stats_b.get("q50"):
            return None
        return (stats_a[key] / stats_a["q50"]) / (stats_b[key] / stats_b["q50"]) if stats_a.get("q50") else None
    pose_focal = {
        "visible_native_q02_ratio_over_visible_ref_q02_ratio":
            _ratio_pair(visible_nat_stats, visible_ref_stats, "q02"),
        "visible_native_q98_ratio_over_visible_ref_q98_ratio":
            _ratio_pair(visible_nat_stats, visible_ref_stats, "q98"),
        "visible_native_min_ratio_over_visible_ref_min_ratio":
            _ratio_pair(visible_nat_stats, visible_ref_stats, "min"),
        "visible_native_max_ratio_over_visible_ref_max_ratio":
            _ratio_pair(visible_nat_stats, visible_ref_stats, "max"),
        "focal_error_pct_max": max(
            (row["camera"]["focal_error_pct_vs_reference"] or 0.0) for row in per_view),
        "principal_point_error_px": max(
            math.hypot(native_by_name[name]["cx"] - reference["principal"][0],
                       native_by_name[name]["cy"] - reference["principal"][1])
            for name in frames),
        "center_residual_median_mm": alignment.get("center_residual_median"),
        "center_residual_max_mm": alignment.get("center_residual_max"),
        "rotation_residual_p90_deg": alignment.get("rotation_residual_p90_deg"),
        "note": (
            "Native visible depths use the truth mapped by the inverse Sim3 into "
            "the native frame and the dense stage's imported PINHOLE cameras. "
            "Ratio differences vs the reference-frame visible ratios therefore "
            "collect pose residuals, focal/import differences and Sim3 residual; "
            "they are not separated further because all three enter the native "
            "camera-z the ranges were computed from."
        ),
    }

    # --- sample miss attribution
    categories: dict[str, int] = {}
    by_region: dict[str, dict[str, Any]] = {}
    miss_distances: list[float] = []
    for idx in range(n_samples):
        hit = sample_hit[idx]
        category = classify_sample(
            hit=hit, n_visible=vis_count[idx],
            n_inside_perview=inside_perview[idx], n_inside_global=inside_global[idx],
            n_below_global=below_global[idx], n_above_global=above_global[idx])
        _tally(categories, category)
        region = sample_regions[idx]
        bucket = by_region.setdefault(region, {
            "total": 0, "covered": 0, "missed": 0, "categories": {},
            "missed_categories": {}})
        bucket["total"] += 1
        bucket["covered" if hit else "missed"] += 1
        _tally(bucket["categories"], category)
        if not hit:
            _tally(bucket["missed_categories"], category)
            miss_distances.append(sample_distances[idx])
    missed_total = sum(1 for h in sample_hit if not h)
    downstream_misses = categories.get("missed_visible_inside_perview_range", 0)
    global_only_misses = categories.get("missed_visible_inside_global_only", 0)
    clipped_misses = sum(v for k, v in categories.items()
                         if k.startswith("missed_range_clipped"))
    never_visible_misses = categories.get("missed_never_visible", 0)
    for bucket in by_region.values():
        bucket["recall_at_tau"] = bucket["covered"] / bucket["total"] if bucket["total"] else None

    gap_results = []
    recon_native_np = np.asarray(recon_vertices_raw, dtype=float)
    recon_aligned_np = np.asarray(recon_vertices, dtype=float)
    for check in gap_checks:
        y_lo, y_hi = check["y_range"]
        radial_max = float(check["radial_max"])
        centre_xz = check.get("centre_xz", [0.0, 0.0])
        count = 0
        for point in recon_aligned_np:
            if y_lo < point[1] < y_hi and (point[0] - centre_xz[0]) ** 2 + (point[2] - centre_xz[1]) ** 2 < radial_max ** 2:
                count += 1
        gap_results.append({"name": check.get("name", "gap"),
                            "definition": check.get("definition", ""),
                            "y_range": [y_lo, y_hi], "radial_max": radial_max,
                            "vertices_in_gap": count,
                            "recon_vertices_total": int(len(recon_aligned_np))})
    _ = recon_native_np

    # recorded W30 reproduction cross-check (when results.json is present)
    recorded = None
    reproduction = None
    if results_path is not None and results_path.is_file():
        results_doc = _load_json(results_path, "recorded run results")
        recorded_range = results_doc.get("range") or {}
        recorded = {
            "decision": results_doc.get("decision"),
            "range_failures": recorded_range.get("failures"),
            "range_pass": recorded_range.get("pass"),
            "truth_extent": recorded_range.get("truth_extent"),
            "subject": recorded_range.get("subject"),
            "surface": {"f5": (results_doc.get("surface") or {}).get("f5"),
                        "recall": (results_doc.get("surface") or {}).get("recall"),
                        "accuracy_p90_mm": (results_doc.get("surface") or {}).get("accuracy_p90_mm")},
            "sha256": sha256_file(results_path),
            "path": str(results_path),
        }
        diffs: dict[str, float] = {}
        if recorded_range.get("truth_extent"):
            rext = recorded_range["truth_extent"]
            for key in ("min", "q02", "q50", "q98", "max"):
                if key in rext and all_stats.get(key) is not None:
                    diffs[f"truth_extent.{key}"] = _rel_diff(float(all_stats[key]), float(rext[key]))
            if "samples" in rext:
                diffs["truth_extent.samples_abs"] = abs(int(all_stats["n"]) - int(rext["samples"]))
        if recorded_range.get("subject"):
            rsubj = recorded_range["subject"]
            if "global_median" in rsubj:
                diffs["subject.global_median"] = _rel_diff(global_median_sparse, float(rsubj["global_median"]))
            if "near_ratio" in rsubj:
                diffs["subject.near_ratio"] = _rel_diff(near_ratio_observed, float(rsubj["near_ratio"]))
            if "far_ratio" in rsubj:
                diffs["subject.far_ratio"] = _rel_diff(far_ratio_observed, float(rsubj["far_ratio"]))
        reproduction = {"max_relative_differences": diffs,
                        "tolerance": REPRO_REL_TOL}
        rel_diffs = [v for k, v in diffs.items() if not k.endswith("samples_abs")]
        sample_abs = [v for k, v in diffs.items() if k.endswith("samples_abs")]
        if (rel_diffs and max(rel_diffs) > REPRO_REL_TOL) or (sample_abs and max(sample_abs) != 0):
            raise AuditRefusal("w30_reproduction_mismatch",
                               "W31 replication does not reproduce the recorded W30 extent",
                               differences=diffs, tolerance=REPRO_REL_TOL)
        # sample-distance recall must reproduce when alignment matches protocol
        recorded_recall = recorded["surface"].get("recall")
        if recorded_recall is not None:
            ours_recall = sum(sample_hit) / len(sample_hit)
            reproduction["our_sample_recall_at_tau"] = ours_recall
            reproduction["recorded_recall"] = recorded_recall

    recall_ours = sum(sample_hit) / len(sample_hit) if sample_hit else None
    audit: dict[str, Any] = {
        "schema": SCHEMA_AUDIT,
        "decision": "audited (evaluation only; no promotion, no gate change)",
        "w30_preserved_refusal": W30_WHOLE_OBJECT_DECLARATION,
        "interrupted_caveat": INTERRUPTED_CAVEAT,
        "kind": kind,
        "inputs": {
            "run_root": str(run_root),
            "control_path": str(control_path) if control_path else None,
            "control_kind": kind,
            "reference_path": reference["path"],
            "reference_sha256": reference["sha256"],
            "truth_path": str(truth_path),
            "truth_sha256": sha256_file(truth_path),
            "truth_mesh": truth_info,
            "recon_mesh_path": str(mesh_path),
            "recon_mesh_sha256": sha256_file(mesh_path),
            "recon_mesh": recon_info,
            "model_dir": str(model_dir),
            "cameras_sha256": sha256_file(model_dir / "cameras.txt"),
            "images_sha256": sha256_file(model_dir / "images.txt"),
            "points3d_sha256": sha256_file(model_dir / "points3d.txt")
            if (model_dir / "points3d.txt").is_file() else None,
            "depth_range_path": depth_range["path"],
            "depth_range_sha256": depth_range["sha256"],
            "registered_results": recorded,
        },
        "dimensions": dims,
        "reference_units": reference["units"],
        "camera_correspondence": {
            "frames_count": len(frames),
            "native_registered_count": len(native_by_name),
            "exact_name_set": True,
            "view_id_to_name": mapping["id_to_name"],
            "mapping_sources": mapping["sources_present"],
            "mapping_source_agreement": mapping["source_mappings"],
            "pose_match_tolerance": mapping["pose_match_tolerance"],
            "amdp_pose_max_diff_to_assigned": mapping["amdp_pose_max_diff_to_assigned"],
            "amdp_pose_ambiguous_view_ids": mapping["amdp_pose_ambiguous_view_ids"],
            "duplicate_pose_groups": mapping["duplicate_pose_groups"],
            "convention": (
                "COLMAP images.txt: X_cam=R_wc X_world+t, C=-R_wc^T t; reference "
                "rotations are camera-to-world; camera-z is the R_cw third-column "
                "dot (X-C). Depth-range view ids are native IMAGE_IDs proven by "
                "agreeing images.txt/model.json records (AMDP headers corroborate "
                "the assigned pose and identify views only where poses are "
                "distinct), never by positional order."
            ),
        },
        "sim3": {
            "alignment": alignment,
            "cross_check": sim3["cross_check"],
            "per_view_residuals": sim3["per_view_residuals"],
        },
        "depth_range": {
            "policy": depth_range["policy"],
            "consensus": depth_range["consensus"],
            "total_sparse_samples": depth_range["total_samples"],
            "total_sparse_used": depth_range["total_used"],
            "overall_sparse_coverage":
                depth_range["total_used"] / depth_range["total_samples"]
                if depth_range["total_samples"] else None,
        },
        "populations": {
            "all_vertex_pooled_reference_mm": {
                **all_stats, "counts": all_counts,
                "median_of_perview_medians_mm": all_perview,
                "definition": "W30 replication: every truth vertex in every reference view with cz>1e-6 and in-image, hidden vertices included",
            },
            "visible_pixels_pooled_reference_mm": visible_ref_stats,
            "visible_pixels_pooled_native": visible_nat_stats,
            "visible_pixels_pooled_native_scaled_mm": {
                k: (v * scale if isinstance(v, (int, float)) and k != "n" else v)
                for k, v in visible_nat_stats.items()},
            "visible_ref_median_of_perview_medians_mm":
                float(statistics.median(ref_perview_medians)) if ref_perview_medians else None,
            "visible_native_median_of_perview_medians":
                float(statistics.median(nat_perview_medians)) if nat_perview_medians else None,
            "sparse_global_median_w30_denominator": global_median_sparse,
        },
        "w30_subject_replication": subject,
        "w30_reproduction": reproduction,
        "normalization_decomposition": decomposition,
        "clipping_native_frame": clipping,
        "pose_and_focal_effects": pose_focal,
        "per_view": per_view,
        "worst_views_by_perview_outside_fraction": [
            {"view": r["view"], "name": r["name"],
             "outside_fraction": ((r["clipping_native_perview"]["below"] + r["clipping_native_perview"]["above"])
                                  / r["clipping_native_perview"]["total"]
                                  if r["clipping_native_perview"]["total"] else None),
             "below": r["clipping_native_perview"]["below"],
             "above": r["clipping_native_perview"]["above"],
             "total_visible_pixels": r["clipping_native_perview"]["total"]}
            for r in worst_perview],
        "worst_views_by_global_outside_fraction": [
            {"view": r["view"], "name": r["name"],
             "outside_fraction": ((r["clipping_native_global"]["below"] + r["clipping_native_global"]["above"])
                                  / r["clipping_native_global"]["total"]
                                  if r["clipping_native_global"]["total"] else None),
             "below": r["clipping_native_global"]["below"],
             "above": r["clipping_native_global"]["above"],
             "total_visible_pixels": r["clipping_native_global"]["total"]}
            for r in worst_global],
        "coverage_and_holes": {
            "method": (
                "Deterministic area-weighted truth surface samples (surface_score "
                "sampler, seed+1, same protocol as scoring). A sample is visible "
                "in a view when its source triangle is the z-buffer first hit at "
                "the sample's pixel in the native frame. Missed = exact distance "
                "to the Sim3-aligned reconstruction > tau."
            ),
            "tau_mm": tau_mm,
            "samples": {"total": n_samples, "seed_for_completeness_sampler": seed + 1,
                        "covered_at_tau": sum(sample_hit), "missed_at_tau": missed_total,
                        "recall_at_tau_ours": recall_ours},
            "sample_categories": categories,
            "missed_breakdown": {
                "total_missed": missed_total,
                "never_visible": never_visible_misses,
                "visible_inside_perview_range_at_least_once_downstream": downstream_misses,
                "visible_inside_global_only": global_only_misses,
                "range_clipped_in_all_visible_views": clipped_misses,
                "downstream_fraction_of_misses":
                    downstream_misses / missed_total if missed_total else None,
                "clipped_fraction_of_misses":
                    clipped_misses / missed_total if missed_total else None,
                "never_visible_fraction_of_misses":
                    never_visible_misses / missed_total if missed_total else None,
            },
            "by_region": by_region,
            "regions_defined": regions,
            "edge_ambiguous_sample_view_pairs": sum(edge_ambiguous),
            "visible_view_counts_ref_sensitivity": {
                "samples_never_visible_ref_frame":
                    sum(1 for c in vis_count_ref if c == 0)},
            "gap_checks": gap_results,
        },
        "denominators_and_missing_data": {
            "frames": len(frames),
            "views_with_visible_pixels_ref":
                sum(1 for r in per_view if r["visible_ref_mm"]["n"] > 0),
            "views_with_visible_pixels_native":
                sum(1 for r in per_view if r["visible_native"]["n"] > 0),
            "sparse_samples_total": depth_range["total_samples"],
            "sparse_used_total": depth_range["total_used"],
            "visible_pixels_pooled_ref": visible_ref_stats["n"],
            "visible_pixels_pooled_native": visible_nat_stats["n"],
            "all_vertex_included": all_stats["n"],
            "all_vertex_behind_camera": all_counts["behind_camera"],
            "all_vertex_out_of_image": all_counts["out_of_image"],
            "truth_degenerate_triangles": truth_info["degenerate_triangles"],
            "recon_degenerate_triangles": recon_info["degenerate_triangles"],
            "missing_note": (
                "No view, pixel or sample is dropped from a denominator. Pixels "
                "with no first hit are not in visible denominators; behind-camera "
                "and out-of-image all-vertex projections are counted above."
            ),
        },
        "limitations": [
            "Z-buffer visibility uses pixel-centre rays at the established image size; sub-pixel occlusion and triangle-edge aliasing are represented by the primary "
            "source-triangle-id rule plus the counted edge-ambiguous pairs (cz within 0.5%).",
            "Visible quantiles are pixel/perspective weighted, not area weighted; the all-vertex and sparse populations have different weights again. The decomposition reports each population separately rather than pretending they share a denominator.",
            "Native-frame rasterisation uses the dense stage's imported PINHOLE cameras (principal point minus 0.5, radial coefficients discarded), which is the frame the ranges were applied in; image-space distortion of the original estimates is recorded per view but not re-applied.",
            "Sim3 is a single global camera-centre fit (existing protocol). Per-view centre/rotation residuals are reported; a single scale converts native depths to mm-equivalents only approximately per view, which is why primary clipping fractions are computed natively without scaling.",
            "Sample-to-reconstruction distances are exact point-to-triangle (TriBVH) after the same Sim3 used by surface scoring; tau and sampler match the scoring protocol, so recall reproduces when the recorded alignment protocol is the same.",
            "Region labels (when supplied) are geometric spheres/boxes in the truth frame; they do not align with reconstructed components.",
        ],
        "w30_gates_preserved": dict(W30_RANGE_GATES),
    }
    return audit


# --------------------------------------------------------------------------
# W30 batch (retained completed positives only)
# --------------------------------------------------------------------------

W30_POSITIVES = [
    ("closed-positive-32", "positive-closed-positive-32",
     "synthetic_closed_path_control"),
    ("ordinary-ring24", "positive-ordinary-ring24",
     "synthetic_measured_like_control"),
    ("depth-extent-24", "positive-depth-extent-24",
     "synthetic_depth_extent_control"),
    ("thin-gap-small-part-32", "positive-thin-gap-small-part-32",
     "synthetic_thin_gap_small_part_control"),
]


def audit_w30_tree(w30_root: Path, out_dir: Path, *, samples: int,
                   seed: int, tau_mm: float) -> dict[str, Any]:
    runs_dir = w30_root / "runs"
    if not runs_dir.is_dir():
        raise AuditRefusal("w30_runs_missing", f"W30 runs directory missing: {runs_dir}")
    entries = sorted(p.name for p in runs_dir.iterdir() if p.is_dir())
    excluded: list[dict[str, Any]] = []
    for name in entries:
        if "interrupted" in name:
            excluded.append({"run": name, "reason": "interrupted-v1 one-shot caveat; excluded unread"})
        elif name.startswith("negative-"):
            excluded.append({"run": name, "reason": "negative control; not a retained completed positive; excluded unread"})
        elif name.startswith("positive-") and name not in {r for _, r, _ in W30_POSITIVES}:
            raise AuditRefusal("w30_unexpected_positive",
                               f"unexpected positive run directory {name!r}; refusing batch",
                               run=name)
    controls_dir = w30_root / "controls"
    if (controls_dir / "closed-comparison-32").exists():
        excluded.append({"run": "controls/closed-comparison-32",
                         "reason": "reserved comparison control; excluded unread, no new attempt"})
    summaries = {}
    for control_name, run_name, expected_kind in W30_POSITIVES:
        run_root = runs_dir / run_name
        if not run_root.is_dir():
            raise AuditRefusal("w30_positive_missing",
                               f"expected completed positive run missing: {run_name}",
                               run=run_name)
        results_path = run_root / "results.json"
        if not results_path.is_file():
            raise AuditRefusal("w30_positive_incomplete",
                               f"completed positive lacks results.json: {run_name}",
                               run=run_name)
        results_doc = _load_json(results_path, "W30 results")
        if results_doc.get("decision") != "fail: robust range gate":
            raise AuditRefusal("w30_positive_incomplete",
                               f"{run_name} recorded decision is not the frozen range failure",
                               run=run_name, decision=results_doc.get("decision"))
        control_rel = (results_doc.get("control") or {}).get("path")
        if not control_rel:
            raise AuditRefusal("w30_positive_incomplete",
                               f"{run_name} results lack a control path", run=run_name)
        control_path = Path(control_rel)
        control_doc = _load_json(control_path, "W30 control")
        if control_doc.get("kind") != expected_kind:
            raise AuditRefusal("w30_positive_incomplete",
                               f"{run_name} control kind mismatch",
                               run=run_name, kind=control_doc.get("kind"),
                               expected_kind=expected_kind)
        evaluation = control_doc.get("evaluation") or {}
        reference_path = Path(evaluation.get("reference") or
                              (control_path.parent / "evaluation" / "reference-cameras.json"))
        truth_path = Path(evaluation.get("truth") or
                          (control_path.parent / "evaluation" / "truth.ply"))
        regions: list[dict[str, Any]] = []
        gap_checks: list[dict[str, Any]] = []
        if control_name == "thin-gap-small-part-32":
            obj = control_doc.get("object") or {}
            try:
                small_centre = [float(v) for v in obj["small_center_mm"]]
                small_radius = float(obj["small_radius_mm"])
                main_centre = [float(v) for v in obj["main_center_mm"]]
                main_radius = float(obj["main_radius_mm"])
            except (KeyError, TypeError, ValueError) as error:
                raise AuditRefusal("w30_positive_incomplete",
                                   "thin-gap control lacks object centres/radii",
                                   run=run_name) from error
            regions = [
                {"name": "small_part", "kind": "sphere", "centre": small_centre,
                 "radius": small_radius, "radius_tolerance_factor": 1.01},
                {"name": "main_part", "kind": "sphere", "centre": main_centre,
                 "radius": main_radius, "radius_tolerance_factor": 1.01},
            ]
            gap_low = main_centre[1] + main_radius
            gap_high = small_centre[1] - small_radius
            gap_checks = [
                {"name": "geometric_air_gap", "y_range": [gap_low, gap_high],
                 "radial_max": 10.0, "centre_xz": [0.0, 0.0],
                 "definition": "truth spheres' near poles: main top to small bottom along +y, radial<10mm"},
                {"name": "w30_runner_band_verbatim", "y_range": [61.0, 65.0],
                 "radial_max": 10.0, "centre_xz": [0.0, 0.0],
                 "definition": "W30 _thin_gap band (61<y<65, x^2+z^2<10^2) reproduced verbatim for comparability"},
            ]
        audit = audit_single(
            control_path=control_path, control_document=control_doc,
            run_root=run_root, reference_path=reference_path, truth_path=truth_path,
            model_dir=run_root / "native" / "align",
            dense_dir=run_root / "native" / "dense",
            mesh_path=run_root / "native" / "dense" / "mesh.ply",
            results_path=results_path,
            samples=samples, seed=seed, tau_mm=tau_mm,
            regions=regions, gap_checks=gap_checks)
        out_path = out_dir / "runs" / control_name / "audit.json"
        _write_json(out_path, audit)
        summaries[control_name] = {
            "control": control_name, "run": run_name, "kind": expected_kind,
            "audit_path": str(out_path), "audit_sha256": sha256_file(out_path),
            "recorded_decision": audit["inputs"]["registered_results"]["decision"]
            if audit["inputs"]["registered_results"] else None,
            "recorded_range_failures":
                audit["inputs"]["registered_results"]["range_failures"]
                if audit["inputs"]["registered_results"] else None,
            "w30_reproduction_max_relative_difference":
                max([v for k, v in (audit["w30_reproduction"] or {}).get(
                    "max_relative_differences", {}).items()
                    if not k.endswith("samples_abs")], default=None),
            "global_range_native": audit["depth_range"]["consensus"]["global"],
            "sparse_global_median": audit["populations"]["sparse_global_median_w30_denominator"],
            "near_ratio_observed": audit["w30_subject_replication"]["near_ratio_global_over_sparse_median"],
            "far_ratio_observed": audit["w30_subject_replication"]["far_ratio_global_over_sparse_median"],
            "expected_near_allvertex": audit["w30_subject_replication"]["expected_near_allvertex_q02_over_pooled_median"],
            "expected_far_allvertex": audit["w30_subject_replication"]["expected_far_allvertex_q98_over_pooled_median"],
            "visible_ref_near_ratio": audit["w30_subject_replication"].get("visible_ref_near_ratio"),
            "visible_ref_far_ratio": audit["w30_subject_replication"].get("visible_ref_far_ratio"),
            "visible_native_near_ratio": audit["w30_subject_replication"].get("visible_native_near_ratio"),
            "visible_native_far_ratio": audit["w30_subject_replication"].get("visible_native_far_ratio"),
            "decomposition_near": audit["normalization_decomposition"]["near"],
            "decomposition_far": audit["normalization_decomposition"]["far"],
            "clipping": audit["clipping_native_frame"],
            "pose_focal": audit["pose_and_focal_effects"],
            "worst_perview": audit["worst_views_by_perview_outside_fraction"][:3],
            "worst_global": audit["worst_views_by_global_outside_fraction"][:3],
            "coverage": {
                "samples": audit["coverage_and_holes"]["samples"],
                "missed_breakdown": audit["coverage_and_holes"]["missed_breakdown"],
                "by_region_recall": {k: v["recall_at_tau"]
                                     for k, v in audit["coverage_and_holes"]["by_region"].items()},
                "by_region_missed": {k: v["missed"] for k, v in audit["coverage_and_holes"]["by_region"].items()},
                "by_region_total": {k: v["total"] for k, v in audit["coverage_and_holes"]["by_region"].items()},
                "gap_checks": audit["coverage_and_holes"]["gap_checks"],
            },
            "recorded_surface": audit["inputs"]["registered_results"]["surface"]
            if audit["inputs"]["registered_results"] else None,
        }
    summary = {
        "schema": SCHEMA_SUMMARY,
        "decision": "audit complete (evaluation only)",
        "w30_preserved_refusal": W30_WHOLE_OBJECT_DECLARATION,
        "interrupted_caveat": INTERRUPTED_CAVEAT,
        "w30_root": str(w30_root),
        "excluded_unread": excluded,
        "runs_discovered": entries,
        "samples_per_control": samples,
        "seed": seed,
        "tau_mm": tau_mm,
        "controls": summaries,
    }
    _write_json(out_dir / "SUMMARY.json", summary)
    return summary


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def _parse_region(text: str) -> dict[str, Any]:
    # sphere: name:cx,cy,cz:radius
    parts = text.split(":")
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(f"region must be name:centre:radius, got {text!r}")
    name, centre_text, radius_text = parts
    centre = [float(v) for v in centre_text.split(",")]
    if len(centre) != 3:
        raise argparse.ArgumentTypeError("region centre must have 3 values")
    return {"name": name, "kind": "sphere", "centre": centre,
            "radius": float(radius_text)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("audit", help="audit one retained run")
    one.add_argument("--control", type=Path)
    one.add_argument("--run-root", type=Path, required=True)
    one.add_argument("--reference", type=Path, required=True)
    one.add_argument("--truth", type=Path, required=True)
    one.add_argument("--model", type=Path, required=True)
    one.add_argument("--dense", type=Path, required=True)
    one.add_argument("--mesh", type=Path, required=True)
    one.add_argument("--results", type=Path)
    one.add_argument("--out", type=Path, required=True)
    one.add_argument("--samples", type=int, default=3000)
    one.add_argument("--seed", type=int, default=12345)
    one.add_argument("--tau-mm", type=float, default=5.0)
    one.add_argument("--region-sphere", action="append", default=[],
                     type=_parse_region, dest="regions")
    batch = sub.add_parser("audit-w30",
                           help="audit the four retained completed W30 positives")
    batch.add_argument("--w30-root", type=Path, required=True)
    batch.add_argument("--out-dir", type=Path, required=True)
    batch.add_argument("--samples", type=int, default=3000)
    batch.add_argument("--seed", type=int, default=12345)
    batch.add_argument("--tau-mm", type=float, default=5.0)
    args = parser.parse_args(argv)
    try:
        if args.command == "audit":
            result = audit_single(
                control_path=args.control, control_document=None,
                run_root=args.run_root.resolve(), reference_path=args.reference.resolve(),
                truth_path=args.truth.resolve(), model_dir=args.model.resolve(),
                dense_dir=args.dense.resolve(), mesh_path=args.mesh.resolve(),
                results_path=args.results.resolve() if args.results else None,
                samples=args.samples, seed=args.seed, tau_mm=args.tau_mm,
                regions=args.regions)
            _write_json(args.out, result)
            print(json.dumps({"decision": result["decision"],
                              "out": str(args.out),
                              "clipping": result["clipping_native_frame"]},
                             indent=2, sort_keys=True))
            return 0
        summary = audit_w30_tree(args.w30_root.resolve(), args.out_dir.resolve(),
                                 samples=args.samples, seed=args.seed,
                                 tau_mm=args.tau_mm)
        print(json.dumps({"decision": summary["decision"],
                          "controls": list(summary["controls"]),
                          "excluded_unread": summary["excluded_unread"]},
                         indent=2, sort_keys=True))
        return 0
    except AuditRefusal as error:
        print(json.dumps({"decision": "refuse", "code": error.code,
                          "reason": error.reason, "details": error.details},
                         indent=2, sort_keys=True))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
