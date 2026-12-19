#!/usr/bin/env python3
"""Seal a capture-independent <=64 view subset from an admitted measured capture.

This module is deliberately separate from inference.  It performs exactly four
things:

* verify the admitted source package's own hashes (read-only);
* select a deterministic subset using only the ordered frame names;
* after the selection is sealed, measure coverage/visibility with the
  independent evaluation cameras and masks;
* stage a disjoint input/evaluation copy and refuse if the predeclared subset
  lacks evidence.

It never launches a child, never touches the attempt-claim store and never
reads a held-out or closed dataset.  The selection algorithm is fixed before
the assessment: keep three consecutive acquisition-order frames out of every
four and append the terminal frame.  No camera, truth, mask or calibration
value participates in selection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_SOURCE = "arcmesh-real-release-source-integrity-v1"
SCHEMA_SELECTION = "arcmesh-real-release-subset-selection-v1"
SCHEMA_ASSESSMENT = "arcmesh-real-release-subset-assessment-v1"
SCHEMA_STAGING = "arcmesh-real-release-subset-staging-v1"
SCHEMA_W6 = "arcmesh-real-release-w6-pin-identity-v1"

TARGET_FRAMES = 64
SOURCE_FRAMES = 84
ALGORITHM_ID = "ordered-keep-3-of-4-plus-terminal-v1"
ALGORITHM_DESCRIPTION = (
    "From the ordered input/frames.json list only, keep indices i where i % 4 != 3 "
    "and append the terminal frame. This preserves three consecutive acquisition-order "
    "views out of every four and never reads camera, truth, mask or calibration data."
)

# Fixed before the first assessment.  A subset that misses any floor is refused;
# no threshold is adjusted from the measured result.
ASSESSMENT_CRITERIA = {
    "selected_views": TARGET_FRAMES,
    "azimuth_bins_10deg_min": 34,
    "azimuth_max_gap_deg_max": 20.0,
    "median_triangulation_deg_min": 30.0,
    "near_rotation_forbidden": True,
    "mask_containment_min": 0.95,
    "selected_visibility_upper_area_fraction_ge3_min": 0.95,
    "selected_visibility_lower_area_fraction_ge3_min": 0.85,
    "selected_visibility_interval_width_max": 0.12,
    "image_to_gt_mm_max": 1.0,
    "scanner_accuracy_mm_max": 0.1,
    "five_mm_gate_margin_min": 4.0,
}

FULL_TRUTH_GATES = {
    "tau_mm": 5.0,
    "native_fscore_min": "reference_cpu_fscore",
    "native_recall_min": 0.95,
    "native_accuracy_p90_max_mm": 10.0,
    "require_both_arms": True,
    "truth": "full measured truth mesh",
}


class ReleaseError(Exception):
    def __init__(self, code: str, reason: str, **details: Any) -> None:
        super().__init__(reason)
        self.code = code
        self.reason = reason
        self.details = details


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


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
        raise ReleaseError(code, f"cannot read {what}: {exc}", path=str(path)) from exc
    except json.JSONDecodeError as exc:
        raise ReleaseError(code, f"{what} is not valid JSON: {exc}", path=str(path)) from exc


def atomic_write_json(path: Path, value: Any, *, exclusive: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    if exclusive:
        try:
            descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError as exc:
            raise ReleaseError("output_exists", f"refusing to overwrite {path}", path=str(path)) from exc
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        return
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def seal(document: dict[str, Any], field: str) -> dict[str, Any]:
    sealed = dict(document)
    sealed[field] = sha256_bytes(canonical_json(document).encode("utf-8"))
    return sealed


def verify_seal(document: dict[str, Any], field: str, code: str) -> None:
    claimed = document.get(field)
    if not isinstance(claimed, str):
        raise ReleaseError(code, f"{field} is missing")
    payload = {key: value for key, value in document.items() if key != field}
    actual = sha256_bytes(canonical_json(payload).encode("utf-8"))
    if claimed != actual:
        raise ReleaseError(code, f"{field} does not match the document content")


def source_frames(root: Path) -> list[str]:
    frames = load_json(root / "input" / "frames.json", "frames_missing", "ordered frames")
    if not isinstance(frames, list) or not frames or \
            not all(isinstance(item, str) and item for item in frames):
        raise ReleaseError("frames_invalid", "input/frames.json must be a non-empty string array")
    if len(set(frames)) != len(frames):
        raise ReleaseError("frames_invalid", "input/frames.json contains duplicates")
    return frames


def select_frames(frames: list[str]) -> tuple[list[str], list[int]]:
    if len(frames) != SOURCE_FRAMES:
        raise ReleaseError(
            "source_frame_count",
            f"this release preregistration is bound to exactly {SOURCE_FRAMES} source views",
            actual=len(frames),
        )
    indices = [index for index in range(len(frames)) if index % 4 != 3]
    if indices[-1] != len(frames) - 1:
        indices.append(len(frames) - 1)
    if len(indices) != TARGET_FRAMES:
        raise ReleaseError(
            "selection_count",
            "the fixed selection rule did not produce the declared view count",
            expected=TARGET_FRAMES,
            actual=len(indices),
        )
    selected = [frames[index] for index in indices]
    if len(set(selected)) != len(selected):
        raise ReleaseError("selection_duplicate", "the selection contains duplicate frames")
    return selected, indices


def image_hashes(images_dir: Path, names: list[str]) -> list[dict[str, Any]]:
    rows = []
    for name in names:
        path = images_dir / name
        if not path.is_file():
            raise ReleaseError("selected_image_missing", f"selected image is missing: {path}",
                               path=str(path))
        rows.append({"name": name, "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    return rows


def selection_document(source_root: Path) -> dict[str, Any]:
    source_root = source_root.resolve()
    frames = source_frames(source_root)
    selected, indices = select_frames(frames)
    rows = image_hashes(source_root / "input" / "images", selected)
    document = {
        "schema": SCHEMA_SELECTION,
        "source_root": str(source_root),
        "source_view_count": len(frames),
        "source_frames_sha256": sha256_bytes(canonical_json(frames).encode("utf-8")),
        "selected_view_count": len(selected),
        "target_max_views": TARGET_FRAMES,
        "algorithm": {
            "id": ALGORITHM_ID,
            "description": ALGORITHM_DESCRIPTION,
            "input": "input/frames.json order only",
            "excluded_from_selection": ["cameras", "truth", "masks", "calibration", "scores"],
        },
        "selected_indices": indices,
        "selected_frames": selected,
        "selected_frames_sha256": sha256_bytes(canonical_json(selected).encode("utf-8")),
        "selected_images": rows,
        "selected_image_bytes": sum(item["bytes"] for item in rows),
        "assessment_criteria": dict(ASSESSMENT_CRITERIA),
        "full_truth_gates_unchanged": dict(FULL_TRUTH_GATES),
        "created_utc": utc_now(),
    }
    return seal(document, "selection_sha256")


def _check_hash(root: Path, relative: str, expected: str, code: str) -> dict[str, Any]:
    path = root / relative
    if not path.is_file():
        raise ReleaseError(code, f"required file is missing: {path}", path=str(path))
    actual = sha256_file(path)
    if actual != expected:
        raise ReleaseError(code, f"hash mismatch for {relative}", path=str(path),
                           expected=expected, actual=actual)
    return {"path": relative, "bytes": path.stat().st_size, "sha256": actual}


def verify_source_package(root: Path) -> dict[str, Any]:
    root = root.resolve()
    sums_path = root / "SHA256SUMS.txt"
    if not sums_path.is_file():
        raise ReleaseError("manifest_missing", f"SHA256SUMS.txt is missing: {sums_path}")
    entries = []
    for number, line in enumerate(sums_path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split(maxsplit=1)
        if len(parts) != 2 or len(parts[0]) != 64:
            raise ReleaseError("manifest_invalid", f"SHA256SUMS.txt:{number}: malformed line")
        digest, relative = parts[0].lower(), parts[1].strip()
        if relative.startswith(("/", "\\")) or ".." in Path(relative).parts:
            raise ReleaseError("manifest_invalid", f"SHA256SUMS.txt:{number}: unsafe path")
        entries.append(_check_hash(root, relative, digest, "source_hash_mismatch"))
    if len(entries) != 431:
        raise ReleaseError("source_entry_count", "the source package hash count changed",
                           expected=431, actual=len(entries))

    freeze = load_json(root / "FREEZE.json", "freeze_missing", "freeze seal")
    for item in freeze.get("key_artifacts") or []:
        _check_hash(root, str(item["path"]), str(item["sha256"]), "source_hash_mismatch")

    plan_hash_file = root / "plan" / "frozen-plan.sha256"
    if plan_hash_file.is_file():
        expected = plan_hash_file.read_text(encoding="utf-8").split()[0].lower()
        _check_hash(root, "plan/frozen-plan.json", expected, "source_hash_mismatch")
    pre_hash_file = root / "prereg" / "preregistration.sha256"
    if pre_hash_file.is_file():
        expected = pre_hash_file.read_text(encoding="utf-8").split()[0].lower()
        _check_hash(root, "prereg/preregistration.json", expected, "source_hash_mismatch")

    frames = source_frames(root)
    images = sorted(path.name for path in (root / "input" / "images").iterdir()
                    if path.is_file())
    if images != sorted(frames):
        raise ReleaseError("source_frame_mismatch",
                           "the source input images do not match the ordered frame list",
                           missing=sorted(set(frames) - set(images)),
                           extra=sorted(set(images) - set(frames)))
    if len(frames) != SOURCE_FRAMES:
        raise ReleaseError("source_frame_count", "the source view count changed",
                           expected=SOURCE_FRAMES, actual=len(frames))

    capture = load_json(root / "capture-spec.json", "capture_spec_missing", "capture spec")
    truth = capture.get("truth") or {}
    if truth.get("kind") != "measured" or truth.get("not_sfm_mvs") is not True:
        raise ReleaseError("source_truth_invalid", "the source truth is not independent measured data")
    if int((capture.get("views") or {}).get("count", -1)) != SOURCE_FRAMES:
        raise ReleaseError("source_view_count", "the capture spec view count changed")

    settlement = load_json(root / "admission" / "settlement.json",
                           "admission_missing", "settlement record")
    if settlement.get("decision") != "admit":
        raise ReleaseError("admission_refused", "the settlement record is not an admission")

    document = {
        "schema": SCHEMA_SOURCE,
        "root": str(root),
        "sha256sums": {"path": "SHA256SUMS.txt", "sha256": sha256_file(sums_path),
                       "entries": len(entries), "mismatches": []},
        "freeze_sha256": sha256_file(root / "FREEZE.json"),
        "preregistration_sha256": sha256_file(root / "prereg" / "preregistration.json"),
        "frozen_plan_sha256": sha256_file(root / "plan" / "frozen-plan.json"),
        "capture_spec_sha256": sha256_file(root / "capture-spec.json"),
        "frames_sha256": sha256_file(root / "input" / "frames.json"),
        "views": len(frames),
        "settlement_sha256": sha256_file(root / "admission" / "settlement.json"),
        "settlement_record_sha256": settlement.get("record_sha256"),
        "selected_hashes_checked": len(entries),
    }
    return seal(document, "source_check_sha256")


def _profile_hash(profile: dict[str, Any], name: str) -> str | None:
    entry = (profile.get("tools") or {}).get(name) or {}
    return entry.get("sha256")


def _profile_path(profile: dict[str, Any], name: str) -> str | None:
    entry = (profile.get("tools") or {}).get(name) or {}
    return entry.get("path")


def w6_pin_identity(w6_root: Path, profile_path: Path,
                    native_args: str | None = None) -> dict[str, Any]:
    from benchmark_profile import load_profile, validate_supervisor_receipt

    w6_root = w6_root.resolve()
    profile, base = load_profile(profile_path)
    w6_profile = load_json(w6_root / "profile.json", "w6_profile_missing", "W6 profile")
    w6_pre = load_json(w6_root / "predeclaration.json", "w6_predeclaration_missing",
                       "W6 predeclaration")
    w6_results = load_json(w6_root / "qualification-results.json",
                           "w6_results_missing", "W6 qualification results")
    receipt_path = w6_root / "arm-align" / "native-align-monitor.receipt.json"
    receipt = load_json(receipt_path, "w6_receipt_missing", "W6 supervisor receipt")

    pins = {}
    deltas = []
    required_pins = ("supervisor", "supervisor_fixture", "monitor_script", "native_cli",
                     "desktop_probe", "opencv_runtime", "oneapi_sycl", "oneapi_svml",
                     "oneapi_libmmd")
    for name in required_pins:
        current = _profile_hash(profile, name)
        w6 = _profile_hash(w6_profile, name)
        same = bool(current and w6 and current == w6)
        pins[name] = {"current": current, "w6": w6, "sha256_match": same}
        if not same:
            deltas.append({"pin": name, "current": current, "w6": w6})

    current_prefix = list((profile.get("runtime") or {}).get("path_prefix") or [])
    w6_prefix = []
    for name in ("opencv_runtime", "oneapi_sycl"):
        w6_entry = (w6_profile.get("tools") or {}).get(name) or {}
        if w6_entry.get("path"):
            w6_prefix.append(str(Path(w6_entry["path"]).parent))
    prefix_match = bool(current_prefix) and [str(Path(item)) for item in current_prefix] == \
        [str(Path(item)) for item in w6_prefix]
    if not prefix_match:
        deltas.append({"pin": "runtime_path_prefix", "current": current_prefix,
                       "w6": w6_prefix})
    current_lease = (profile.get("supervisor") or {}).get("lease")
    w6_lease = (w6_profile.get("supervisor") or {}).get("lease")
    lease_match = current_lease == w6_lease
    if not lease_match:
        deltas.append({"pin": "lease", "current": current_lease, "w6": w6_lease})
    current_schema = (profile.get("receipt") or {}).get("schema")
    w6_schema = (w6_profile.get("receipt") or {}).get("schema")
    schema_match = current_schema == w6_schema
    if not schema_match:
        deltas.append({"pin": "receipt_schema", "current": current_schema, "w6": w6_schema})
    current_timeout = (profile.get("supervisor") or {}).get("timeout_seconds")
    w6_timeout = (w6_profile.get("supervisor") or {}).get("timeout_seconds")
    timeout_match = current_timeout == w6_timeout
    if not timeout_match:
        deltas.append({"pin": "timeout_seconds", "current": current_timeout, "w6": w6_timeout})

    current_camera = _profile_hash(profile, "camera_report")
    w6_camera = _profile_hash(w6_profile, "camera_report")
    camera_match = bool(current_camera and w6_camera and current_camera == w6_camera)
    if not camera_match:
        deltas.append({"pin": "camera_report", "current": current_camera, "w6": w6_camera})

    w6_args = ((w6_pre.get("commands") or {}).get("native_align_args"))
    exact_argv_match = bool(w6_args and native_args and w6_args == native_args)
    if native_args is not None and not exact_argv_match:
        deltas.append({"pin": "native_align_argv", "current": native_args, "w6": w6_args})

    validated = None
    validation_error = None
    try:
        validated = validate_supervisor_receipt(
            receipt,
            profile=profile,
            mode="monitor",
            expected_workload="Align",
            expected_arguments=w6_args,
            expected_timeout=1800,
            base=base,
        )
    except Exception as exc:  # noqa: BLE001 - report the exact refusal
        validation_error = {"code": getattr(exc, "code", type(exc).__name__),
                            "reason": str(exc)}

    required_pins_match = all(pins[name]["sha256_match"] for name in required_pins)
    reuse = bool(required_pins_match and prefix_match and lease_match and schema_match and
                 timeout_match and validated is not None)
    document = {
        "schema": SCHEMA_W6,
        "w6_root": str(w6_root),
        "profile_path": str(profile_path.resolve()),
        "profile_sha256": sha256_file(profile_path),
        "w6_profile_path": str(w6_results.get("profile", {}).get("source_path", "")),
        "w6_profile_sha256": w6_results.get("profile", {}).get("sha256"),
        "pins": pins,
        "lease": {"current": current_lease, "w6": w6_lease, "match": lease_match},
        "runtime_path_prefix": {"current": current_prefix, "w6": w6_prefix,
                                "match": prefix_match},
        "receipt_schema": {"current": current_schema, "w6": w6_schema, "match": schema_match},
        "timeout_seconds": {"current": current_timeout, "w6": w6_timeout,
                            "match": timeout_match},
        "camera_report": {"current": current_camera, "w6": w6_camera, "match": camera_match,
                          "note": "The W6 camera/surface result is not reused; only the "
                                  "live supervisor mechanics are."},
        "native_align_argv": {
            "w6": w6_args,
            "release": native_args,
            "exact_match": exact_argv_match,
            "note": "W6 exercised the live lease/monitor/Job path with its own exact argv. "
                    "The release argv adds --camera-qualification-guard and --max-images 64; "
                    "that exact-argv delta is explicit and must not be hidden.",
        },
        "receipt": {
            "path": str(receipt_path),
            "sha256": sha256_file(receipt_path),
            "validated_with_current_profile": validated is not None,
            "validation": validated,
            "error": validation_error,
        },
        "deltas": deltas,
        "reuse_live_supervisor_qualification": reuse,
        "exact_release_argv_qualified": bool(reuse and exact_argv_match),
        "note": "Reuse is limited to the live supervisor/lease/monitor ownership path. "
                "The W6 run used a synthetic 24-view control and failed camera admission; "
                "it is not a camera or surface qualification for this release.",
    }
    return seal(document, "w6_check_sha256")


def subset_reference(reference: dict[str, Any], selected: list[str]) -> dict[str, Any]:
    source_frames = reference.get("selected_frames")
    if not isinstance(source_frames, list) or not source_frames:
        raise ReleaseError("reference_invalid", "reference selected_frames is missing")
    index = {name: position for position, name in enumerate(source_frames)}
    missing = [name for name in selected if name not in index]
    if missing:
        raise ReleaseError("reference_missing_frame", "selected frames are absent from the reference",
                           missing=missing)
    rows = [index[name] for name in selected]
    centers = reference.get("camera_centers_mm")
    rotations = reference.get("camera_rotation_camera_to_world")
    if not isinstance(centers, list) or len(centers) != len(source_frames):
        raise ReleaseError("reference_invalid", "reference camera centres do not cover the frame list")
    if not isinstance(rotations, list) or len(rotations) != len(source_frames):
        raise ReleaseError("reference_invalid", "reference rotations do not cover the frame list")
    result = dict(reference)
    result["selected_frames"] = list(selected)
    result["camera_centers_mm"] = [centers[row] for row in rows]
    result["camera_rotation_camera_to_world"] = [rotations[row] for row in rows]
    result["subset"] = {
        "source_selected_frames_sha256": sha256_bytes(canonical_json(source_frames).encode("utf-8")),
        "selected_frames_sha256": sha256_bytes(canonical_json(selected).encode("utf-8")),
        "selected_view_count": len(selected),
        "note": "Evaluation-only subset reference; the inference input root never sees it.",
    }
    return result


def _truth_points(root: Path) -> tuple[Any, Any]:
    import numpy as np
    from score_w2_mesh import read_ply
    vertices, triangles = read_ply(str(root / "evaluation" / "gt.ply"))
    return np.asarray(vertices, dtype=float), np.asarray(triangles, dtype=int)


def _sample_surface(vertices: Any, triangles: Any, count: int, seed: int) -> Any:
    import numpy as np
    a = vertices[triangles[:, 0]]
    b = vertices[triangles[:, 1]]
    c = vertices[triangles[:, 2]]
    areas = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2.0
    total = float(areas.sum())
    if not math.isfinite(total) or total <= 0.0:
        raise ReleaseError("truth_mesh_zero_area", "the truth mesh has zero surface area")
    rng = np.random.default_rng(seed)
    cumulative = np.cumsum(areas) / total
    chosen = np.searchsorted(cumulative, rng.random(count), side="left")
    chosen = np.minimum(chosen, len(triangles) - 1)
    s = np.sqrt(rng.random(count))
    t = rng.random(count)
    return ((1.0 - s)[:, None] * a[chosen] +
            s[:, None] * (1.0 - t)[:, None] * b[chosen] +
            s[:, None] * t[:, None] * c[chosen])


def _mask_inside(points: Any, center: Any, rotation: Any, focal: float,
                 principal: Any, image_size: Any, mask: Any) -> Any:
    import numpy as np
    camera_points = (points - center) @ rotation
    z = camera_points[:, 2]
    valid = z > 1e-9
    width, height = int(image_size[0]), int(image_size[1])
    u = focal * camera_points[:, 0] / np.where(valid, z, 1.0) + principal[0]
    v = focal * camera_points[:, 1] / np.where(valid, z, 1.0) + principal[1]
    inside = valid & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    ui = np.clip(np.round(u).astype(int), 0, width - 1)
    vi = np.clip(np.round(v).astype(int), 0, height - 1)
    return inside & mask[vi, ui]


def coverage_metrics(reference: dict[str, Any], selected: list[str],
                     object_center: Any) -> dict[str, Any]:
    import numpy as np
    source_frames = reference["selected_frames"]
    index = {name: position for position, name in enumerate(source_frames)}
    rows = [index[name] for name in selected]
    centers = np.asarray(reference["camera_centers_mm"], dtype=float)[rows]
    rotations = np.asarray(reference["camera_rotation_camera_to_world"], dtype=float)[rows]
    radii = np.linalg.norm(centers - object_center, axis=1)
    directions = (centers - object_center) / radii[:, None]
    axis = directions.mean(axis=0)
    axis = axis / np.linalg.norm(axis)
    deviations = np.degrees(np.arccos(np.clip(directions @ axis, -1.0, 1.0)))
    a = np.cross(axis, [0.0, 0.0, 1.0])
    if np.linalg.norm(a) < 1e-6:
        a = np.cross(axis, [0.0, 1.0, 0.0])
    a = a / np.linalg.norm(a)
    b = np.cross(axis, a)
    azimuth = np.degrees(np.arctan2(directions @ b, directions @ a)) % 360.0
    bins = len({int(value // 10) for value in azimuth})
    azimuth_gap = float(np.max(np.diff(np.sort(azimuth))))

    baselines: list[float] = []
    rotations_deg: list[float] = []
    triangulation: list[float] = []
    for first in range(len(selected)):
        for second in range(first + 1, len(selected)):
            baselines.append(float(np.linalg.norm(centers[first] - centers[second])))
            trace = float(np.trace(rotations[first].T @ rotations[second]))
            rotations_deg.append(math.degrees(math.acos(max(-1.0, min(1.0, (trace - 1.0) / 2.0)))))
            left = centers[first] - object_center
            right = centers[second] - object_center
            cosine = float(np.dot(left, right) /
                           (np.linalg.norm(left) * np.linalg.norm(right)))
            triangulation.append(math.degrees(math.acos(max(-1.0, min(1.0, cosine)))))
    adjacent_baseline = [float(np.linalg.norm(centers[index] - centers[index + 1]))
                         for index in range(len(centers) - 1)]
    adjacent_rotation = [
        math.degrees(math.acos(max(-1.0, min(1.0,
            (float(np.trace(rotations[index].T @ rotations[index + 1])) - 1.0) / 2.0))))
        for index in range(len(centers) - 1)
    ]
    radius_median = float(np.median(radii))
    ratio = float(np.median(np.asarray(adjacent_baseline) /
                            (radius_median * np.maximum(np.radians(adjacent_rotation), 1e-12))))
    focal = float(reference["reference_focal_px"])
    pixel_footprint = [float(np.linalg.norm(center - object_center) / focal)
                       for center in centers]
    near_rotation = bool(float(np.median(triangulation)) < 1.0 or ratio < 0.05)
    return {
        "views": len(selected),
        "azimuth_bins_10deg": bins,
        "azimuth_max_gap_deg": azimuth_gap,
        "camera_radius_mm": {
            "min": float(radii.min()), "median": radius_median, "max": float(radii.max()),
        },
        "cap_deviation_deg": {
            "min": float(deviations.min()), "median": float(np.median(deviations)),
            "max": float(deviations.max()),
        },
        "pairwise_baseline_mm": {
            "min": min(baselines), "median": float(np.median(baselines)),
            "p90": float(np.percentile(baselines, 90)), "max": max(baselines),
        },
        "pairwise_rotation_deg": {
            "min": min(rotations_deg), "median": float(np.median(rotations_deg)),
            "p90": float(np.percentile(rotations_deg, 90)), "max": max(rotations_deg),
        },
        "triangulation_at_object_deg": {
            "min": min(triangulation), "median": float(np.median(triangulation)),
            "p90": float(np.percentile(triangulation, 90)), "max": max(triangulation),
        },
        "adjacent_view_baseline_mm_median": float(np.median(adjacent_baseline)),
        "adjacent_view_rotation_deg_median": float(np.median(adjacent_rotation)),
        "adjacent_baseline_rotation_ratio_median": ratio,
        "near_rotation_risk": near_rotation,
        "near_rotation_reason": "median triangulation angle < 1 degree or "
                                "adjacent baseline/rotation ratio < 0.05",
        "pixel_footprint_mm_median": float(np.median(pixel_footprint)),
        "pixel_footprint_mm_min": float(np.min(pixel_footprint)),
        "pixel_footprint_mm_max": float(np.max(pixel_footprint)),
    }


def full_descriptive(root: Path, vertices: Any, triangles: Any) -> dict[str, Any]:
    import numpy as np
    from scipy.spatial import cKDTree
    visibility = np.load(root / "evaluation" / "attributes" / "visibility_count.npy").astype(np.int64)
    points = np.load(root / "evaluation" / "gt_pcd.npy").astype(float)
    tree = cKDTree(points)
    _, nearest = tree.query(vertices, k=1)
    vertex_visibility = visibility[nearest]
    a = vertices[triangles[:, 0]]
    b = vertices[triangles[:, 1]]
    c = vertices[triangles[:, 2]]
    areas = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2.0
    total = float(areas.sum())
    triangle_visible = {}
    area_visible = {}
    for threshold in (1, 2, 3, 6, 12):
        mask = np.all(vertex_visibility[triangles] >= threshold, axis=1)
        triangle_visible[f">={threshold}"] = float(mask.mean())
        area_visible[f">={threshold}"] = float(areas[mask].sum() / total)
    point_fraction = {f">={threshold}": float((visibility >= threshold).mean())
                      for threshold in (1, 2, 3, 6, 12, 24, 48)}
    return {
        "views": SOURCE_FRAMES,
        "point_visibility_fraction": point_fraction,
        "visible_triangles_fraction": triangle_visible,
        "visible_triangle_area_fraction": area_visible,
        "prior_triangle_estimate_ge3": triangle_visible[">=3"],
        "prior_triangle_area_estimate_ge3": area_visible[">=3"],
        "status": "descriptive_only",
        "annotation": (
            "The 84-view 0.9711 triangle-count estimate (0.9705 area-weighted) is a "
            "descriptive summary of the published visibility count mapped to mesh vertices. "
            "It is not a hard mathematical recall ceiling: it ignores partial visibility, "
            "the selected 64-view subset, reconstruction sampling and unobserved support "
            "geometry. The full-truth F@5 / recall>=0.95 / p90<=10 mm gates are unchanged."
        ),
    }


def visibility_bounds(root: Path, reference: dict[str, Any], selected: list[str],
                      vertices: Any, triangles: Any) -> dict[str, Any]:
    import cv2
    import numpy as np
    from scipy.spatial import cKDTree

    visibility = np.load(root / "evaluation" / "attributes" / "visibility_count.npy").astype(np.int64)
    points = np.load(root / "evaluation" / "gt_pcd.npy").astype(float)
    samples = _sample_surface(vertices, triangles, 120000, 20261208)
    _, nearest = cKDTree(points).query(samples, k=1)
    counts = visibility[nearest]

    source_frames = reference["selected_frames"]
    selected_rows = {source_frames.index(name) for name in selected}
    focal = float(reference["reference_focal_px"])
    principal = reference["reference_principal_point_px"]
    image_size = reference["image_size"]
    all_inside = np.zeros(len(samples), dtype=np.int64)
    selected_inside = np.zeros(len(samples), dtype=np.int64)
    mask_dir = root / "evaluation" / "masks_eval_d8"
    for row, name in enumerate(source_frames):
        mask = cv2.imread(str(mask_dir / name), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ReleaseError("mask_missing", f"evaluation mask is missing: {mask_dir / name}")
        mask = mask > 127
        hit = _mask_inside(
            samples,
            np.asarray(reference["camera_centers_mm"][row], dtype=float),
            np.asarray(reference["camera_rotation_camera_to_world"][row], dtype=float),
            focal, principal, image_size, mask,
        )
        all_inside += hit
        if row in selected_rows:
            selected_inside += hit

    lower = np.maximum(0, counts - (all_inside - selected_inside))
    upper = np.minimum(counts, selected_inside)
    result: dict[str, Any] = {
        "method": (
            "120000 deterministic area-weighted truth-surface samples; the published "
            "occlusion-aware visibility_count is mapped by nearest gt_pcd point; each "
            "sample is projected into every d8 evaluation mask. For a point with published "
            "count c, all-mask candidate count a and selected-mask candidate count s, the "
            "selected count is bounded by [max(0,c-(a-s)), min(c,s)]."
        ),
        "sample_count": len(samples),
        "seed": 20261208,
        "mask_dir": str(mask_dir),
        "mask_containment": float((all_inside > 0).mean()),
        "selected_mask_projection_fraction": float((selected_inside > 0).mean()),
        "mean_candidate_views_all": float(all_inside.mean()),
        "mean_candidate_views_selected": float(selected_inside.mean()),
        "selected_lower": {
            f"area_fraction_lower_ge{threshold}": float((lower >= threshold).mean())
            for threshold in (1, 3, 6, 12)
        },
        "selected_upper": {
            f"area_fraction_upper_ge{threshold}": float((upper >= threshold).mean())
            for threshold in (1, 3, 6, 12)
        },
        "interval_width_ge3": float((upper >= 3).mean() - (lower >= 3).mean()),
        "midpoint_area_fraction_ge3": float(((upper >= 3).mean() + (lower >= 3).mean()) / 2.0),
        "note": (
            "The lower bound is conservative because it assumes every view where the point "
            "projects inside a mask could be the visible one. The upper bound is a "
            "silhouette/count bound, not a reconstruction guarantee. The full-truth gates "
            "are not changed by this estimate."
        ),
    }
    return result


def _uncertainty(root: Path, reference: dict[str, Any], coverage: dict[str, Any],
                 visibility: dict[str, Any]) -> dict[str, Any]:
    document = load_json(root / "evidence" / "uncertainty.json",
                         "uncertainty_missing", "uncertainty evidence")
    image_to_gt = float(document.get("image_to_gt_mm_estimate", 0.0))
    scanner = float(document.get("publisher_scanner_accuracy_mm", 0.0))
    margin = 5.0 / image_to_gt if image_to_gt > 0 else 0.0
    return {
        "publisher_image_to_gt_alignment_px": document.get("publisher_image_to_gt_alignment_px"),
        "image_to_gt_mm_estimate": image_to_gt,
        "publisher_camera_reprojection_px": document.get("publisher_camera_reprojection_px"),
        "camera_reprojection_mm_estimate": document.get("camera_reprojection_mm_estimate"),
        "publisher_scanner_accuracy_mm": scanner,
        "five_mm_gate_margin_factor": margin,
        "selected_pixel_footprint_mm_median": coverage.get("pixel_footprint_mm_median"),
        "selected_triangulation_deg_median": coverage["triangulation_at_object_deg"]["median"],
        "selected_triangulation_deg_min": coverage["triangulation_at_object_deg"]["min"],
        "selected_visibility_interval_width_ge3": visibility.get("interval_width_ge3"),
        "selected_visibility_half_width_ge3": float(visibility.get("interval_width_ge3", 0.0) / 2.0),
        "note": (
            "Truth-side uncertainty is unchanged by view selection. The selection-specific "
            "uncertainty is the truth-visibility interval plus the reduced 64-view coverage; "
            "it does not alter the 5 mm surface gate."
        ),
    }


def _criteria_result(coverage: dict[str, Any], visibility: dict[str, Any],
                     uncertainty: dict[str, Any], selected_count: int) -> tuple[str, list[str], dict[str, Any]]:
    criteria = ASSESSMENT_CRITERIA
    failed: list[str] = []
    checks = {
        "selected_views": selected_count == criteria["selected_views"],
        "azimuth_bins_10deg": coverage["azimuth_bins_10deg"] >= criteria["azimuth_bins_10deg_min"],
        "azimuth_max_gap_deg": coverage["azimuth_max_gap_deg"] <= criteria["azimuth_max_gap_deg_max"],
        "median_triangulation_deg": coverage["triangulation_at_object_deg"]["median"] >=
        criteria["median_triangulation_deg_min"],
        "near_rotation": (not coverage["near_rotation_risk"]) if criteria["near_rotation_forbidden"]
        else True,
        "mask_containment": visibility["mask_containment"] >= criteria["mask_containment_min"],
        "visibility_upper_ge3": visibility["selected_upper"]["area_fraction_upper_ge3"] >=
        criteria["selected_visibility_upper_area_fraction_ge3_min"],
        "visibility_lower_ge3": visibility["selected_lower"]["area_fraction_lower_ge3"] >=
        criteria["selected_visibility_lower_area_fraction_ge3_min"],
        "visibility_interval_width": visibility["interval_width_ge3"] <=
        criteria["selected_visibility_interval_width_max"],
        "image_to_gt_mm": uncertainty["image_to_gt_mm_estimate"] <= criteria["image_to_gt_mm_max"],
        "scanner_accuracy_mm": uncertainty["publisher_scanner_accuracy_mm"] <=
        criteria["scanner_accuracy_mm_max"],
        "five_mm_gate_margin": uncertainty["five_mm_gate_margin_factor"] >=
        criteria["five_mm_gate_margin_min"],
    }
    for name, ok in checks.items():
        if not ok:
            failed.append(name)
    return ("pass" if not failed else "refuse"), failed, checks


def assess(source_root: Path, selection_path: Path, out_path: Path) -> dict[str, Any]:
    source_root = source_root.resolve()
    selection = load_json(selection_path, "selection_missing", "sealed selection")
    if selection.get("schema") != SCHEMA_SELECTION:
        raise ReleaseError("selection_invalid", f"selection schema must be {SCHEMA_SELECTION!r}")
    verify_seal(selection, "selection_sha256", "selection_tampered")
    frames = source_frames(source_root)
    if selection.get("source_frames_sha256") != sha256_bytes(canonical_json(frames).encode("utf-8")):
        raise ReleaseError("selection_stale", "the source frame list changed after selection")
    selected = selection.get("selected_frames")
    if not isinstance(selected, list) or len(selected) != TARGET_FRAMES:
        raise ReleaseError("selection_invalid", "the sealed selection is not the declared 64 views")
    if list(selected) != select_frames(frames)[0]:
        raise ReleaseError("selection_stale", "the sealed selection does not match the fixed algorithm")

    reference = load_json(source_root / "evaluation" / "reference-cameras.json",
                          "reference_missing", "evaluation reference")
    if reference.get("selected_frames") != frames:
        raise ReleaseError("reference_frame_mismatch",
                           "the source reference does not name the source frame list")
    vertices, triangles = _truth_points(source_root)
    points = __import__("numpy").load(source_root / "evaluation" / "gt_pcd.npy").astype(float)
    object_center = points.mean(axis=0)
    coverage = coverage_metrics(reference, selected, object_center)
    full = full_descriptive(source_root, vertices, triangles)
    visibility = visibility_bounds(source_root, reference, selected, vertices, triangles)
    uncertainty = _uncertainty(source_root, reference, coverage, visibility)
    decision, failed, checks = _criteria_result(coverage, visibility, uncertainty, len(selected))

    document = {
        "schema": SCHEMA_ASSESSMENT,
        "source_root": str(source_root),
        "selection_path": str(selection_path.resolve()),
        "selection_sha256": selection["selection_sha256"],
        "selected_frames": selected,
        "selected_frames_sha256": selection["selected_frames_sha256"],
        "selected_view_count": len(selected),
        "coverage": coverage,
        "full_84_view_descriptive": full,
        "selected_view_visibility": visibility,
        "uncertainty": uncertainty,
        "criteria": dict(ASSESSMENT_CRITERIA),
        "criteria_checks": checks,
        "failed_criteria": failed,
        "decision": decision,
        "full_truth_gates_unchanged": dict(FULL_TRUTH_GATES),
        "observed_truth_reporting_required": True,
        "created_utc": utc_now(),
    }
    document = seal(document, "assessment_sha256")
    atomic_write_json(out_path, document)
    return document


def stage_subset(source_root: Path, selection: dict[str, Any], root: Path) -> dict[str, Any]:
    source_root = source_root.resolve()
    root = root.resolve()
    selected = selection.get("selected_frames")
    if not isinstance(selected, list) or len(selected) != TARGET_FRAMES:
        raise ReleaseError("selection_invalid", "the sealed selection is not the declared 64 views")
    input_root = root / "input"
    images = input_root / "images"
    evaluation = root / "evaluation"
    if root.exists():
        allowed = {"evidence", "subset", "plan", "admission.json", "staging.json"}
        unexpected = sorted(item.name for item in root.iterdir() if item.name not in allowed)
        if unexpected:
            raise ReleaseError("staging_root_not_empty", f"staging root is not empty: {root}",
                               entries=unexpected)
    images.mkdir(parents=True, exist_ok=True)
    evaluation.mkdir(parents=True, exist_ok=True)
    copied = []
    for name in selected:
        source = source_root / "input" / "images" / name
        target = images / name
        shutil.copyfile(source, target)
        copied.append({"name": name, "bytes": target.stat().st_size,
                       "sha256": sha256_file(target)})
    input_frames = input_root / "frames.json"
    input_frames.write_text(json.dumps(selected, indent=2) + "\n", encoding="utf-8")
    align_source = source_root / "input" / "align.json"
    align_target = input_root / "align.json"
    shutil.copyfile(align_source, align_target)
    align = load_json(align_target, "align_invalid", "subset align config")
    if not isinstance(align, dict):
        raise ReleaseError("align_invalid", "subset align config must be an object")
    forbidden_keys = {"reference", "truth", "masks", "calibration", "cameras", "evaluation"}
    if forbidden_keys & set(align):
        raise ReleaseError("calibration_feed", "the subset align config contains evaluation keys",
                           keys=sorted(forbidden_keys & set(align)))

    reference = load_json(source_root / "evaluation" / "reference-cameras.json",
                          "reference_missing", "evaluation reference")
    filtered = subset_reference(reference, selected)
    reference_target = evaluation / "reference-cameras.json"
    atomic_write_json(reference_target, filtered)
    truth_source = source_root / "evaluation" / "truth.ply"
    truth_target = evaluation / "truth.ply"
    shutil.copyfile(truth_source, truth_target)

    from artifact_identity import tree_digest
    input_files = sorted(path.name for path in images.iterdir() if path.is_file())
    if input_files != sorted(selected):
        raise ReleaseError("staging_frame_mismatch",
                           "staged input images do not match the sealed selection",
                           missing=sorted(set(selected) - set(input_files)),
                           extra=sorted(set(input_files) - set(selected)))
    staging = {
        "schema": SCHEMA_STAGING,
        "source_root": str(source_root),
        "selection_sha256": selection["selection_sha256"],
        "selected_frames": selected,
        "selected_frames_sha256": selection["selected_frames_sha256"],
        "input": {
            "root": str(input_root),
            "tree_sha256": tree_digest(input_root),
            "frames_sha256": sha256_file(input_frames),
            "images": copied,
            "image_count": len(copied),
        },
        "evaluation": {
            "root": str(evaluation),
            "tree_sha256": tree_digest(evaluation),
            "reference_sha256": sha256_file(reference_target),
            "truth_sha256": sha256_file(truth_target),
            "truth_source_sha256": sha256_file(truth_source),
        },
        "inference_tree_clean": True,
        "note": "The input root contains only images, frames.json and align.json. "
                "Reference cameras and truth are evaluation-only.",
        "created_utc": utc_now(),
    }
    staging = seal(staging, "staging_sha256")
    atomic_write_json(root / "staging.json", staging)
    return staging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    source = sub.add_parser("source-check", help="verify the admitted source package hashes")
    source.add_argument("--source", type=Path, required=True)
    source.add_argument("--out", type=Path, required=True)
    select = sub.add_parser("select", help="seal the deterministic 64-view subset")
    select.add_argument("--source", type=Path, required=True)
    select.add_argument("--out", type=Path, required=True)
    assess_parser = sub.add_parser("assess", help="measure the sealed subset with evaluation data")
    assess_parser.add_argument("--source", type=Path, required=True)
    assess_parser.add_argument("--selection", type=Path, required=True)
    assess_parser.add_argument("--out", type=Path, required=True)
    stage = sub.add_parser("stage", help="stage a disjoint 64-view input/evaluation copy")
    stage.add_argument("--source", type=Path, required=True)
    stage.add_argument("--selection", type=Path, required=True)
    stage.add_argument("--root", type=Path, required=True)
    w6 = sub.add_parser("w6-check", help="compare the W6 live supervisor qualification pins")
    w6.add_argument("--w6-root", type=Path, required=True)
    w6.add_argument("--profile", type=Path, required=True)
    w6.add_argument("--native-args")
    w6.add_argument("--out", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "source-check":
            result = verify_source_package(args.source)
            atomic_write_json(args.out, result)
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0
        if args.command == "select":
            result = selection_document(args.source)
            atomic_write_json(args.out, result, exclusive=True)
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0
        if args.command == "assess":
            result = assess(args.source, args.selection, args.out)
            print(json.dumps({key: result[key] for key in
                              ("decision", "failed_criteria", "selected_view_count",
                               "assessment_sha256")}, indent=2, sort_keys=True))
            return 0 if result["decision"] == "pass" else 2
        if args.command == "stage":
            selection = load_json(args.selection, "selection_missing", "sealed selection")
            verify_seal(selection, "selection_sha256", "selection_tampered")
            result = stage_subset(args.source, selection, args.root)
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0
        if args.command == "w6-check":
            result = w6_pin_identity(args.w6_root, args.profile, args.native_args)
            atomic_write_json(args.out, result)
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0
    except ReleaseError as exc:
        print(json.dumps({"decision": "refuse", "code": exc.code, "reason": exc.reason,
                          "details": exc.details}, indent=2, sort_keys=True))
        return 2
    parser.error("unknown command")
    return 2


if __name__ == "__main__":
    sys.exit(main())
