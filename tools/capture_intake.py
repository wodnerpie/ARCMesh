#!/usr/bin/env python3
"""Reusable local measured-capture / intake validator.

The validator checks a staged capture package before any one-shot
qualification: disjoint RGB and evaluation roots, a measured truth surface with
declared uncertainty, cameras and truth in one millimetre frame, ordinary
distinct RGB views, view coverage and baseline, a near-rotation guard flag, and
an optional sealed admission record against the repository registry.

It never runs reconstruction, scoring or a GPU child.  ``--allow-inert`` is the
test-only mode for fixtures; measured admissions use the strict rule.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_TOOLS))
from score_w2_mesh import read_ply  # noqa: E402

SCHEMA_SPEC = "arcmesh-local-capture-spec-v1"
SCHEMA_REPORT = "arcmesh-capture-intake-report-v1"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


class Blocker(Exception):
    def __init__(self, code: str, reason: str, remediation: str) -> None:
        super().__init__(reason)
        self.code = code
        self.reason = reason
        self.remediation = remediation


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path, code: str, what: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except OSError as exc:
        raise Blocker(code, f"cannot read {what}: {exc}", f"provide a readable {what}") from exc
    except json.JSONDecodeError as exc:
        raise Blocker(code, f"{what} is not valid JSON: {exc}", f"fix the {what} JSON") from exc


def finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and \
        math.isfinite(float(value))


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def check_spec(spec: Any, strict: bool) -> None:
    if not isinstance(spec, dict) or spec.get("schema") != SCHEMA_SPEC:
        raise Blocker("spec_schema", f"capture spec must use schema {SCHEMA_SPEC!r}",
                      "write a capture spec with the documented schema")
    for key in ("dataset", "scene", "license", "license_evidence", "provenance"):
        if not isinstance(spec.get(key), str) or not spec[key].strip():
            raise Blocker(f"spec_{key}", f"capture spec is missing {key}",
                          f"add the official {key} and evidence")
    truth = spec.get("truth")
    if not isinstance(truth, dict):
        raise Blocker("spec_truth", "capture spec has no truth block",
                      "declare the measured truth method and accuracy")
    allowed_kind = ("measured",) if strict else ("measured", "synthetic", "fixture")
    if truth.get("kind") not in allowed_kind:
        raise Blocker("truth_not_measured",
                      f"truth kind {truth.get('kind')!r} is not an independent measured surface",
                      "use a laser/structured-light/CT measured truth, not an SfM/MVS mesh")
    if not isinstance(truth.get("method"), str) or not truth["method"].strip():
        raise Blocker("truth_method", "truth method is missing",
                      "state the scanner or CT method")
    if strict and truth.get("not_sfm_mvs") is not True:
        raise Blocker("truth_not_independent",
                      "truth is not declared independent of SfM/MVS",
                      "provide measured truth and set not_sfm_mvs=true")
    accuracy = truth.get("accuracy_mm")
    if not finite(accuracy) or float(accuracy) <= 0.0:
        raise Blocker("truth_accuracy", "truth accuracy_mm must be positive",
                      "declare the measured surface accuracy in mm")
    for block in ("pose", "surface", "frame"):
        entry = spec.get(block)
        if not isinstance(entry, dict) or not finite(entry.get("uncertainty_mm")) or \
                float(entry["uncertainty_mm"]) < 0.0:
            raise Blocker(f"{block}_uncertainty", f"{block}.uncertainty_mm is missing",
                          f"declare a non-negative {block} uncertainty in mm")
    views = spec.get("views")
    if not isinstance(views, dict):
        raise Blocker("views_block", "capture spec has no views block",
                      "declare view count, RGB policy and mask policy")
    if strict and views.get("ordinary_rgb") is not True:
        raise Blocker("views_not_rgb", "views are not declared ordinary RGB",
                      "use real camera RGB photographs, not renders/depth")
    if views.get("masks_in_inference") is not False:
        raise Blocker("masks_in_inference",
                      "masks must be evaluation-only and forbidden in inference",
                      "set masks_in_inference=false")


def check_layout(root: Path, input_dir: Path, evaluation_dir: Path) -> None:
    if not input_dir.is_dir() or not evaluation_dir.is_dir():
        raise Blocker("layout_missing", "input/ and evaluation/ roots must exist",
                      "stage disjoint input/ and evaluation/ directories")
    input_resolved = input_dir.resolve()
    eval_resolved = evaluation_dir.resolve()
    if input_resolved == eval_resolved or input_resolved in eval_resolved.parents or \
            eval_resolved in input_resolved.parents:
        raise Blocker("roots_overlap", "input and evaluation roots overlap",
                      "use two disjoint sibling roots")
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in (".sfm", ".obj", ".ply", ".npy", ".mat"):
            relative = path.relative_to(root)
            if relative.parts and relative.parts[0] == "input":
                raise Blocker("evaluation_leak",
                              f"evaluation-like file inside the inference root: {relative}",
                              "keep cameras, truth, masks and point clouds in evaluation/")


def check_images(images_dir: Path, frames_path: Path, reference: dict,
                 min_views: int) -> dict[str, Any]:
    import cv2
    if not images_dir.is_dir():
        raise Blocker("images_missing", "images directory is missing",
                      "stage the RGB views under input/images")
    images = sorted(path for path in images_dir.iterdir() if path.is_file())
    if len(images) < min_views:
        raise Blocker("too_few_views", f"only {len(images)} views; need at least {min_views}",
                      "add distinct real-camera views")
    for path in images:
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            raise Blocker("image_extension", f"unsupported image {path.name}",
                          "use PNG/JPEG/TIFF/BMP RGB images")
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise Blocker("image_unreadable", f"cannot decode {path.name}",
                          "provide a readable ordinary RGB image")
        if image.ndim != 3 or image.shape[2] != 3:
            raise Blocker("image_not_rgb", f"{path.name} is not a three-channel RGB image",
                          "stage ordinary RGB photographs, not masks or depth")
    hashes = [sha256_file(path) for path in images]
    if len(set(hashes)) != len(hashes):
        raise Blocker("duplicate_images", "two or more views have identical content",
                      "use distinct photographs, not repeated copies")
    frames = load_json(frames_path, "frames_missing", "ordered frames list")
    if not isinstance(frames, list) or not all(isinstance(name, str) and name for name in frames):
        raise Blocker("frames_invalid", "frames.json must be a non-empty string array",
                      "write the ordered view names")
    if len(set(frames)) != len(frames):
        raise Blocker("frames_duplicate", "frames.json contains duplicates",
                      "list each view once")
    if sorted(frames) != sorted(path.name for path in images):
        raise Blocker("frames_mismatch", "frames.json does not match the image names",
                      "make frames.json exactly the ordered image list")
    selected = reference.get("selected_frames")
    if selected != frames:
        raise Blocker("reference_frames_mismatch",
                      "reference.selected_frames does not exactly match frames.json",
                      "rebuild the reference in the same same-photo order")
    return {"images": len(images), "hashes": hashes, "frames": frames,
            "unique_images": len(set(hashes))}


def check_reference(reference: Any, frames: list[str]) -> dict[str, Any]:
    if not isinstance(reference, dict):
        raise Blocker("reference_invalid", "reference-cameras.json must be an object",
                      "write the reference schema")
    centers = reference.get("camera_centers_mm")
    rotations = reference.get("camera_rotation_camera_to_world")
    focal = reference.get("reference_focal_px")
    principal = reference.get("reference_principal_point_px")
    if not isinstance(centers, list) or len(centers) != len(frames):
        raise Blocker("reference_centers", "camera centres do not cover every frame",
                      "write one centre per selected frame")
    if not isinstance(rotations, list) or len(rotations) != len(frames):
        raise Blocker("reference_rotations", "camera rotations do not cover every frame",
                      "write one rotation per selected frame")
    if not finite(focal) or float(focal) <= 0.0:
        raise Blocker("reference_focal", "reference_focal_px must be positive",
                      "declare the pixel focal length")
    if not isinstance(principal, list) or len(principal) != 2 or \
            not all(finite(value) and float(value) >= 0.0 for value in principal):
        raise Blocker("reference_principal", "reference_principal_point_px must be [x, y]",
                      "declare the principal point")
    center_array = np.array(centers, dtype=float)
    if center_array.shape != (len(frames), 3) or not np.all(np.isfinite(center_array)):
        raise Blocker("reference_centers_malformed", "camera centres are not finite 3-vectors",
                      "write finite millimetre centres")
    rotation_array = np.array(rotations, dtype=float)
    if rotation_array.shape != (len(frames), 3, 3) or not np.all(np.isfinite(rotation_array)):
        raise Blocker("reference_rotations_malformed", "camera rotations are not finite 3x3",
                      "write finite camera-to-world rotations")
    for index, matrix in enumerate(rotation_array):
        if not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-6) or \
                abs(np.linalg.det(matrix) - 1.0) > 1e-6:
            raise Blocker("reference_rotation_not_so3",
                          f"camera rotation {index} is not a proper rotation",
                          "write camera-to-world rotations with det=+1")
    return {"centers": center_array, "rotations": rotation_array,
            "focal": float(focal), "principal": [float(value) for value in principal]}


def check_truth(truth_path: Path, spec: dict[str, Any],
                max_surface_uncertainty_mm: float) -> dict[str, Any]:
    if not truth_path.is_file():
        raise Blocker("truth_missing", "truth mesh is missing",
                      "stage the measured truth mesh under evaluation/")
    try:
        vertices, triangles = read_ply(str(truth_path))
    except Exception as exc:  # noqa: BLE001
        raise Blocker("truth_invalid", f"truth mesh cannot be parsed: {exc}",
                      "provide a readable PLY measured mesh") from exc
    if not vertices or not triangles:
        raise Blocker("truth_empty", "truth mesh has no triangles",
                      "provide a non-empty measured surface")
    array = np.array(vertices, dtype=float)
    if array.shape[1] != 3 or not np.all(np.isfinite(array)):
        raise Blocker("truth_vertices", "truth vertices are not finite 3-vectors",
                      "provide a finite metric mesh")
    extent = array.max(axis=0) - array.min(axis=0)
    if float(extent.max()) <= 0.0 or float(extent.max()) > 10000.0:
        raise Blocker("truth_scale", f"truth extent {extent.tolist()} is not millimetre-scale",
                      "provide a measured mesh in millimetres")
    accuracy = float(spec["truth"]["accuracy_mm"])
    if accuracy > max_surface_uncertainty_mm:
        raise Blocker("surface_uncertainty_too_high",
                      f"truth accuracy {accuracy} mm exceeds {max_surface_uncertainty_mm} mm",
                      "use a more accurate measured truth or a larger gate")
    return {"vertices": len(vertices), "triangles": len(triangles),
            "bbox_mm": extent.tolist(), "accuracy_mm": accuracy}


def check_coverage(reference: dict[str, Any], object_center: np.ndarray | None,
                   minimum_views: int, min_azimuth_bins: int, max_azimuth_gap: float,
                   min_triangulation: float, min_adjacent_ratio: float) -> dict[str, Any]:
    centers = reference["centers"]
    rotations = reference["rotations"]
    count = len(centers)
    if count < minimum_views:
        raise Blocker("too_few_views", f"{count} cameras; need {minimum_views}",
                      "add views")
    if object_center is None:
        object_center = centers.mean(axis=0)
    radii = np.linalg.norm(centers - object_center, axis=1)
    directions = (centers - object_center) / radii[:, None]
    axis = directions.mean(axis=0)
    axis = axis / np.linalg.norm(axis)
    deviations = np.degrees(np.arccos(np.clip(directions @ axis, -1.0, 1.0)))
    basis = np.cross(axis, [0.0, 0.0, 1.0])
    if np.linalg.norm(basis) < 1e-6:
        basis = np.cross(axis, [0.0, 1.0, 0.0])
    basis = basis / np.linalg.norm(basis)
    second = np.cross(axis, basis)
    azimuth = np.degrees(np.arctan2(directions @ second, directions @ basis)) % 360.0
    bins = len({int(value // 10) for value in azimuth})
    gap = float(np.max(np.diff(np.sort(azimuth))))
    if bins < min_azimuth_bins:
        raise Blocker("azimuth_coverage", f"only {bins} non-empty 10-degree azimuth bins",
                      "capture views around the full object")
    if gap > max_azimuth_gap:
        raise Blocker("azimuth_gap", f"largest azimuth gap {gap:.1f} degrees",
                      "fill the missing view arc")
    triangulation = []
    baselines = []
    rotations_deg = []
    for first in range(count):
        for second_index in range(first + 1, count):
            baselines.append(float(np.linalg.norm(centers[first] - centers[second_index])))
            trace = float(np.trace(rotations[first].T @ rotations[second_index]))
            rotations_deg.append(math.degrees(math.acos(max(-1.0, min(1.0, (trace - 1.0) / 2.0)))))
            left = centers[first] - object_center
            right = centers[second_index] - object_center
            cosine = float(np.dot(left, right) / (np.linalg.norm(left) * np.linalg.norm(right)))
            triangulation.append(math.degrees(math.acos(max(-1.0, min(1.0, cosine)))))
    median_triangulation = float(np.median(triangulation))
    order = np.argsort(np.arange(count))
    adjacent_baseline = [float(np.linalg.norm(centers[order[index]] - centers[order[index + 1]]))
                         for index in range(count - 1)]
    adjacent_rotation = [
        math.degrees(math.acos(max(-1.0, min(1.0,
            (float(np.trace(rotations[order[index]].T @ rotations[order[index + 1]])) - 1.0) / 2.0))))
        for index in range(count - 1)
    ]
    ratio = float(np.median(np.array(adjacent_baseline) /
                            (float(np.median(radii)) *
                             np.maximum(np.radians(adjacent_rotation), 1e-12))))
    if median_triangulation < min_triangulation or ratio < min_adjacent_ratio:
        raise Blocker("near_rotation",
                      f"median triangulation {median_triangulation:.3f} deg and adjacent "
                      f"baseline/rotation ratio {ratio:.3f} indicate a near-rotation capture",
                      "add baseline/parallax; a near-rotation capture requires the separate "
                      "--camera-qualification guard and is not admitted by the camera report alone")
    return {
        "views": count,
        "object_center_mm": object_center.tolist(),
        "camera_radius_mm": {"min": float(radii.min()), "median": float(np.median(radii)),
                             "max": float(radii.max())},
        "azimuth_bins_10deg": bins,
        "azimuth_max_gap_deg": gap,
        "cap_deviation_deg": {"min": float(deviations.min()),
                              "median": float(np.median(deviations)),
                              "max": float(deviations.max())},
        "pairwise_baseline_mm": {"min": min(baselines), "median": float(np.median(baselines)),
                                 "max": max(baselines)},
        "pairwise_rotation_deg": {"min": min(rotations_deg),
                                  "median": float(np.median(rotations_deg)),
                                  "max": max(rotations_deg)},
        "triangulation_at_object_deg": {"min": min(triangulation),
                                        "median": median_triangulation,
                                        "max": max(triangulation)},
        "adjacent_baseline_rotation_ratio_median": ratio,
        "near_rotation_risk": False,
    }


def check_masks(reference: dict[str, Any], frames: list[str], masks_dir: Path,
                min_containment: float, truth_vertices: np.ndarray,
                sample_limit: int = 20000) -> dict[str, Any]:
    import cv2
    rng = np.random.default_rng(42)
    sample = truth_vertices[rng.choice(len(truth_vertices),
                                       size=min(sample_limit, len(truth_vertices)),
                                       replace=False)]
    total_image = 0
    total_mask = 0
    per_view = []
    for index, name in enumerate(frames):
        mask_path = masks_dir / f"{Path(name).stem}.png"
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise Blocker("mask_missing", f"mask not found for {name}",
                          "provide one evaluation mask per view")
        height, width = mask.shape
        center = reference["centers"][index]
        rotation = reference["rotations"][index]
        camera_points = (sample - center) @ rotation
        z = camera_points[:, 2]
        valid = z > 1e-9
        u = reference["focal"] * camera_points[:, 0] / np.where(valid, z, 1.0) + reference["principal"][0]
        v = reference["focal"] * camera_points[:, 1] / np.where(valid, z, 1.0) + reference["principal"][1]
        inside = valid & (u >= 0) & (u < width) & (v >= 0) & (v < height)
        mask_bool = mask > 127
        ui = np.clip(np.round(u[inside]).astype(int), 0, width - 1)
        vi = np.clip(np.round(v[inside]).astype(int), 0, height - 1)
        hit = mask_bool[vi, ui]
        total_image += int(inside.sum())
        total_mask += int(hit.sum())
        per_view.append(float(hit.mean()) if hit.size else 0.0)
    containment = total_mask / max(total_image, 1)
    if containment < min_containment:
        raise Blocker("frame_mask_mismatch",
                      f"only {containment:.4f} of projected truth points fall inside the masks",
                      "verify the camera/truth frame transform and mask correspondence")
    return {"mask_containment": containment,
            "per_view_median": float(np.median(per_view)),
            "views": len(frames)}


def check_truth_pcd(truth_pcd: Path, visibility: Path | None,
                    truth_vertices: np.ndarray, max_p99: float) -> dict[str, Any]:
    from scipy.spatial import cKDTree
    points = np.load(truth_pcd)
    if points.ndim != 2 or points.shape[1] != 3:
        raise Blocker("truth_pcd_invalid", "truth point cloud must be Nx3",
                      "provide an Nx3 evaluation point cloud")
    tree = cKDTree(points.astype(float))
    distance, _ = tree.query(truth_vertices, k=1)
    result = {
        "points": int(len(points)),
        "mesh_to_pcd_mm": {"median": float(np.median(distance)),
                           "p99": float(np.percentile(distance, 99)),
                           "max": float(distance.max())},
    }
    if result["mesh_to_pcd_mm"]["p99"] > max_p99:
        raise Blocker("truth_pcd_disagreement",
                      f"measured mesh and point cloud disagree at p99 "
                      f"{result['mesh_to_pcd_mm']['p99']:.3f} mm",
                      "use one truth source or declare a larger surface uncertainty")
    if visibility is not None:
        values = np.load(visibility)
        if values.shape != (len(points),):
            raise Blocker("visibility_invalid", "visibility array does not match the point cloud",
                          "provide one visibility count per truth point")
        result["visibility_fraction"] = {
            f">={threshold}": float((values >= threshold).mean())
            for threshold in (1, 3, 6, 12)
        }
    return result


def check_admission(spec: dict[str, Any], root: Path, registry_path: Path | None,
                    admission_path: Path | None, allow_inert: bool) -> dict[str, Any]:
    if allow_inert:
        return {"status": "skipped", "reason": "inert fixture mode"}
    if registry_path is None or admission_path is None:
        raise Blocker("admission_missing", "a measured capture needs a sealed admission record",
                      "run dataset_admission.py check and verify the record before intake")
    import dataset_admission as admission
    try:
        result = admission.verify_record(
            admission_path, registry_path,
            expected_dataset=spec["dataset"], expected_scene=spec["scene"],
            requested_bytes=0)
    except admission.Refusal as exc:
        raise Blocker("admission_refused", f"{exc.code}: {exc.reason}",
                      "admit the canonical dataset/scene against the current registry") from exc
    if result.get("canonical", {}).get("kind") == "synthetic" and spec.get("truth", {}).get("kind") == "measured":
        raise Blocker("admission_kind_mismatch",
                      "a synthetic registry identity cannot satisfy a measured-truth admission",
                      "use an admitted real-measured object")
    return {
        "record": str(admission_path),
        "record_sha256": sha256_file(admission_path),
        "canonical": result.get("canonical"),
        "budget": result.get("budget"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--input", type=Path)
    parser.add_argument("--evaluation", type=Path)
    parser.add_argument("--images", type=Path)
    parser.add_argument("--frames", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--mask-reference", type=Path)
    parser.add_argument("--truth", type=Path)
    parser.add_argument("--masks", type=Path)
    parser.add_argument("--truth-pcd", type=Path)
    parser.add_argument("--visibility", type=Path)
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--registry", type=Path)
    parser.add_argument("--admission", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--min-views", type=int, default=24)
    parser.add_argument("--min-azimuth-bins", type=int, default=12)
    parser.add_argument("--max-azimuth-gap", type=float, default=30.0)
    parser.add_argument("--min-triangulation-deg", type=float, default=1.0)
    parser.add_argument("--min-adjacent-ratio", type=float, default=0.05)
    parser.add_argument("--max-pose-uncertainty-mm", type=float, default=2.5)
    parser.add_argument("--max-surface-uncertainty-mm", type=float, default=1.0)
    parser.add_argument("--max-frame-uncertainty-mm", type=float, default=2.5)
    parser.add_argument("--min-mask-containment", type=float, default=0.95)
    parser.add_argument("--max-truth-pcd-p99-mm", type=float, default=1.0)
    parser.add_argument("--allow-inert", action="store_true")
    parser.add_argument("--allow-unverified-frame", action="store_true")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    input_dir = (args.input or root / "input").resolve()
    evaluation_dir = (args.evaluation or root / "evaluation").resolve()
    images_dir = (args.images or input_dir / "images").resolve()
    frames_path = (args.frames or input_dir / "frames.json").resolve()
    reference_path = (args.reference or evaluation_dir / "reference-cameras.json").resolve()
    mask_reference_path = (args.mask_reference or reference_path).resolve()
    truth_path = (args.truth or evaluation_dir / "truth.ply").resolve()
    spec_path = (args.spec or root / "capture-spec.json").resolve()
    masks_dir = (args.masks or evaluation_dir / "masks_eval_d8").resolve()
    truth_pcd = (args.truth_pcd or evaluation_dir / "gt_pcd.npy").resolve()
    visibility = (args.visibility or evaluation_dir / "attributes" / "visibility_count.npy").resolve()
    registry_path = args.registry or Path(r"E:/AI/ARCMesh/tools/benchmark_registry.json")
    admission_path = args.admission or root / "admission" / "settlement.json"
    checks: list[dict[str, Any]] = []
    blockers: list[dict[str, str]] = []
    metrics: dict[str, Any] = {}

    def attempt(name: str, function):
        try:
            value = function()
            checks.append({"name": name, "status": "pass", "details": json_safe(value)})
            return value
        except Blocker as exc:
            checks.append({"name": name, "status": "fail", "code": exc.code,
                           "reason": exc.reason})
            blockers.append({"code": exc.code, "reason": exc.reason,
                             "remediation": exc.remediation})
            return None

    def validate_spec():
        document = load_json(spec_path, "spec_missing", "capture spec")
        check_spec(document, not args.allow_inert)
        return document

    spec = attempt("spec", validate_spec)
    if spec is not None:
        metrics["dataset"] = spec.get("dataset")
        metrics["scene"] = spec.get("scene")
        for block in ("pose", "surface", "frame"):
            value = float(spec[block]["uncertainty_mm"])
            limit = {"pose": args.max_pose_uncertainty_mm,
                     "surface": args.max_surface_uncertainty_mm,
                     "frame": args.max_frame_uncertainty_mm}[block]
            if value > limit:
                blockers.append({"code": f"{block}_uncertainty_too_high",
                                 "reason": f"{block} uncertainty {value} mm exceeds {limit} mm",
                                 "remediation": "use a more accurate reference or a larger gate"})
                checks.append({"name": f"{block}_uncertainty", "status": "fail",
                               "code": f"{block}_uncertainty_too_high"})
            else:
                checks.append({"name": f"{block}_uncertainty", "status": "pass",
                               "details": {"mm": value, "limit_mm": limit}})
    attempt("layout", lambda: check_layout(root, input_dir, evaluation_dir))
    reference = load_json(reference_path, "reference_missing", "reference cameras") \
        if reference_path.is_file() else None
    frames = []
    images = None
    if reference is not None:
        frames_value = attempt("frames", lambda: load_json(frames_path, "frames_missing",
                                                           "ordered frames"))
        frames = frames_value if isinstance(frames_value, list) else []
        if frames and reference.get("selected_frames") != frames:
            blockers.append({"code": "reference_frames_mismatch",
                             "reason": "reference.selected_frames does not match frames.json",
                             "remediation": "rebuild the reference in the same order"})
            checks.append({"name": "reference_frames", "status": "fail",
                           "code": "reference_frames_mismatch"})
        else:
            checks.append({"name": "reference_frames", "status": "pass"})
        images = attempt("images", lambda: check_images(images_dir, frames_path, reference,
                                                         args.min_views))
        reference_info = attempt("reference", lambda: check_reference(reference, frames))
    else:
        reference_info = None
    truth_info = attempt("truth", lambda: check_truth(truth_path, spec,
                                                      args.max_surface_uncertainty_mm)) \
        if spec is not None else None
    truth_vertices = np.array(read_ply(str(truth_path))[0], dtype=float) \
        if truth_path.is_file() else None
    if reference_info is not None:
        object_center = truth_vertices.mean(axis=0) if truth_vertices is not None else None
        coverage = attempt("coverage", lambda: check_coverage(
            reference_info, object_center, args.min_views, args.min_azimuth_bins,
            args.max_azimuth_gap, args.min_triangulation_deg,
            args.min_adjacent_ratio))
        metrics["coverage"] = coverage
        if masks_dir.is_dir() and truth_vertices is not None:
            if mask_reference_path != reference_path:
                mask_reference = load_json(mask_reference_path, "mask_reference_missing",
                                           "mask reference cameras")
                mask_reference_info = check_reference(mask_reference, frames)
            else:
                mask_reference_info = reference_info
            attempt("frame_masks", lambda: check_masks(
                mask_reference_info, frames, masks_dir, args.min_mask_containment,
                truth_vertices))
        elif not args.allow_unverified_frame:
            blockers.append({"code": "frame_unverified",
                             "reason": "no evaluation masks were provided; the camera/truth "
                                       "frame cannot be independently checked",
                             "remediation": "provide evaluation masks or pass "
                                            "--allow-unverified-frame for a diagnostic intake"})
            checks.append({"name": "frame_masks", "status": "fail",
                           "code": "frame_unverified"})
        else:
            checks.append({"name": "frame_masks", "status": "warn",
                           "reason": "unverified frame allowed by flag"})
    if truth_pcd.is_file() and truth_info is not None:
        attempt("truth_pcd", lambda: check_truth_pcd(
            truth_pcd, visibility if visibility.is_file() else None,
            np.array(read_ply(str(truth_path))[0], dtype=float),
            args.max_truth_pcd_p99_mm))
    admission_info = attempt("admission", lambda: check_admission(
        spec, root, registry_path, admission_path, args.allow_inert)) if spec is not None else None
    metrics["camera_qualification_guard_required"] = True
    metrics["camera_qualification_guard"] = "--camera-qualification-guard"
    metrics["near_rotation_risk"] = bool(
        (metrics.get("coverage") or {}).get("near_rotation_risk", False)
    )
    report = {
        "schema": SCHEMA_REPORT,
        "decision": "pass" if not blockers else "refuse",
        "mode": "inert" if args.allow_inert else "measured",
        "root": str(root),
        "input": str(input_dir),
        "evaluation": str(evaluation_dir),
        "checks": checks,
        "blockers": blockers,
        "metrics": metrics,
        "camera_qualification_guard_required": True,
        "camera_qualification_guard": "--camera-qualification-guard",
        "note": "Validation only. No align, dense, compare, scoring or GPU child ran. "
                "A near-pure-rotation capture must be rejected by the separate existing "
                "RGB-only --camera-qualification guard even if the camera report passes.",
    }
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
                            encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return 0 if report["decision"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
