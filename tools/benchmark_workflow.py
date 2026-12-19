#!/usr/bin/env python3
"""Fail-closed benchmark workflow: eligibility, freeze, camera admission, one shot.

The workflow is deliberately a thin orchestrator.  It does not contain a
dataset allow list, a camera model, a dense algorithm or a scoring method.  It
composes the pieces that already exist:

* ``dataset_admission`` decides whether a dataset/scene may be used at all;
* a benchmark spec names the inference inputs, the evaluation-only inputs, the
  tools, the two-arm align/dense commands and the comparison command;
* a freeze lock binds the spec, registry, input tree, evaluation tree, tools and
  evaluators by SHA-256;
* this module refuses before any stage unless the lock verifies, then runs the
  arm alignments, evaluates both arms' camera admission, and only if both pass
  runs each dense command once and the comparison once.

The evaluator/inference split is structural: align and dense commands may not
name evaluation placeholders or evaluation paths, camera/comparison commands
may not name inference placeholders or inference paths, and the input and
evaluation roots must be disjoint.  Refusals are written to the run root and
nothing is deleted; a run root is one-shot.  An attempt claim is also created
atomically in an authoritative local store before the first child, so a fresh
--out or a re-freeze cannot retry the same canonical dataset/scene.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dataset_admission import (
    DEFAULT_REGISTRY,
    Refusal as AdmissionRefusal,
    check as admission_check,
    load_registry,
    registry_digest,
    verify_record,
    write_record,
)
from artifact_identity import sha256_file as identity_sha256_file, tree_digest

SCHEMA_SPEC = "arcmesh-benchmark-workflow-spec-v1"
SCHEMA_LOCK = "arcmesh-benchmark-workflow-lock-v1"
SCHEMA_PLAN = "arcmesh-benchmark-workflow-plan-v1"
SCHEMA_STATE = "arcmesh-benchmark-run-state-v1"
SCHEMA_REFUSAL = "arcmesh-benchmark-refusal-v1"
SCHEMA_FAILURE = "arcmesh-benchmark-failure-v1"
SCHEMA_RESULT = "arcmesh-benchmark-result-v1"
SCHEMA_CAMERA = "arcmesh-camera-admission-report-v1"
SCHEMA_COMPARISON_INPUT = "arcmesh-benchmark-comparison-input-v1"
SCHEMA_COMPARISON = "arcmesh-benchmark-comparison-v1"
SCHEMA_CLAIM = "arcmesh-benchmark-attempt-claim-v1"
SCHEMA_DENSE_GATE = "arcmesh-benchmark-dense-gate-v1"
TOOL_NAME = "tools/benchmark_workflow.py"
TOOL_VERSION = "1.0.0"

# One authoritative attempt store on this machine, outside the repo and the
# per-run evidence.  A claim is one JSON file created with O_EXCL, named by the
# canonical dataset/scene key.  A real workflow must not use a temporary or
# per-output store.
DEFAULT_CLAIM_STORE = Path("D:/ARCMesh/W2-reconstruction/benchmark-attempts")
SUPPORTED_MODES = {"synthetic", "real"}
SUPPORTED_DEVICES = {"cpu", "synthetic"}
CPU_DEVICE_VALUES = {"cpu", "synthetic", "openmp", "tbb", "threads"}
GPU_DEVICE_OPTIONS = {"--device", "--backend", "--accelerator", "--compute", "--device-type", "-d"}
GPU_FLAGS = {
    "--gpu", "--cuda", "--use-gpu", "--enable-gpu", "--gpu-only", "--force-gpu",
    "--gpu-index", "--use-cuda", "--cuda-only", "--level-zero", "--levelzero",
}

PLACEHOLDER_RE = re.compile(r"\{([A-Za-z0-9_.:-]+)\}")
ARM_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")

INFERENCE_TOKENS = {
    "align",
    "arm.device",
    "arm.index",
    "arm.name",
    "config",
    "dense",
    "dense_gate_receipt",
    "input",
    "param",
    "python",
    "run",
}
EVALUATOR_TOKENS = {
    "align",
    "arm.device",
    "arm.index",
    "arm.name",
    "camera_report",
    "comparison_input",
    "comparison_output",
    "dense",
    "evaluation",
    "param",
    "python",
    "reference",
    "run",
    "truth",
}


class Refusal(Exception):
    """A fail-closed decision with a persisted code and reason."""

    def __init__(self, code: str, reason: str, phase: str = "preflight", **details: Any) -> None:
        super().__init__(reason)
        self.code = code
        self.reason = reason
        self.phase = phase
        self.details = details


class StageFailure(Exception):
    """A spawned stage failed or timed out.  No retry is attempted."""

    def __init__(self, code: str, reason: str, phase: str, **details: Any) -> None:
        super().__init__(reason)
        self.code = code
        self.reason = reason
        self.phase = phase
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


def hash_file_with_size(path: Path) -> tuple[int, str]:
    """Hash and size from one open, so a concurrently changed file cannot mix them."""
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            size += len(chunk)
            digest.update(chunk)
    return size, digest.hexdigest()


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def load_json(path: Path, code: str, what: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise Refusal(code, f"cannot read {what}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise Refusal(code, f"{what} is not valid JSON: {exc}") from exc


def finite_number(value: Any, code: str, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise Refusal(code, f"{what} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise Refusal(code, f"{what} must be finite")
    return number


def path_within(path: Path | str, root: Path | str) -> bool:
    try:
        Path(path).resolve().relative_to(Path(root).resolve())
        return True
    except (ValueError, OSError):
        return False


def is_link(path: Path) -> bool:
    if path.is_symlink():
        return True
    is_junction = getattr(path, "is_junction", None)
    return bool(is_junction and is_junction())


def display_path(path: Path, spec_dir: Path) -> str:
    try:
        return path.resolve().relative_to(spec_dir.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def resolve_under(base: Path, value: Any, code: str, what: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise Refusal(code, f"{what} must be a non-empty relative path string")
    candidate = Path(value)
    resolved = candidate.resolve() if candidate.is_absolute() else (base / candidate).resolve()
    if not path_within(resolved, base):
        raise Refusal(code, f"{what} resolves outside its declared root", path=str(resolved), root=str(base))
    if not resolved.exists():
        raise Refusal(code, f"{what} is missing: {resolved}", path=str(resolved))
    return resolved


def resolve_file(path: Path, code: str, what: str) -> Path:
    if not path.is_file():
        raise Refusal(code, f"{what} is not a regular file: {path}", path=str(path))
    if is_link(path):
        raise Refusal(code, f"{what} must not be a symlink or junction: {path}", path=str(path))
    return path.resolve()


def resolve_dir(path: Path, code: str, what: str) -> Path:
    if not path.is_dir():
        raise Refusal(code, f"{what} is not a directory: {path}", path=str(path))
    if is_link(path):
        raise Refusal(code, f"{what} must not be a symlink or junction: {path}", path=str(path))
    return path.resolve()


def file_identity(path: Path, spec_dir: Path) -> dict[str, Any]:
    size, digest = hash_file_with_size(path)
    return {
        "path": display_path(path, spec_dir),
        "bytes": size,
        "sha256": digest,
    }


def tree_identity(root: Path, spec_dir: Path) -> dict[str, Any]:
    root = root.resolve()
    files: list[dict[str, Any]] = []
    try:
        paths = sorted(root.rglob("*"), key=lambda item: item.relative_to(root).as_posix())
    except OSError as exc:
        raise Refusal("tree_unreadable", f"cannot walk {root}: {exc}", path=str(root)) from exc
    for path in paths:
        if is_link(path):
            raise Refusal("tree_symlink", f"symlinks/junctions are not allowed in frozen trees: {path}", path=str(path))
        if not path.is_file():
            continue
        size, digest = hash_file_with_size(path)
        files.append(
            {
                "path": path.relative_to(root).as_posix(),
                "bytes": size,
                "sha256": digest,
            }
        )
    if not files:
        raise Refusal("empty_tree", f"frozen tree is empty: {root}", path=str(root))
    return {
        "path": display_path(root, spec_dir),
        "tree_sha256": tree_digest(root),
        "file_count": len(files),
        "total_bytes": sum(item["bytes"] for item in files),
        "files": files,
    }


class ResolvedSpec:
    def __init__(self, spec: dict[str, Any], spec_path: Path, spec_dir: Path) -> None:
        self.spec = spec
        self.spec_path = spec_path
        self.spec_dir = spec_dir
        input_root = spec["input"]["root"]
        evaluation_root = spec["evaluation"]["root"]
        self.input_root = resolve_dir((spec_dir / input_root).resolve(), "input_missing", "input.root")
        self.eval_root = resolve_dir((spec_dir / evaluation_root).resolve(), "evaluation_missing", "evaluation.root")
        images = spec["input"].get("images", "images")
        config = spec["input"].get("config")
        if not isinstance(images, str) or not isinstance(config, str):
            raise Refusal("spec_invalid", "input.images and input.config must be strings")
        self.images_dir = resolve_under(self.input_root, images, "input_missing", "input.images")
        self.images_dir = resolve_dir(self.images_dir, "input_missing", "input.images")
        self.config = resolve_under(self.input_root, config, "input_missing", "input.config")
        self.config = resolve_file(self.config, "input_missing", "input.config")
        reference = spec["evaluation"].get("reference")
        truth = spec["evaluation"].get("truth")
        if not isinstance(reference, str) or not isinstance(truth, str):
            raise Refusal("spec_invalid", "evaluation.reference and evaluation.truth must be strings")
        self.reference = resolve_file(
            resolve_under(self.eval_root, reference, "evaluation_missing", "evaluation.reference"),
            "evaluation_missing",
            "evaluation.reference",
        )
        self.truth = resolve_file(
            resolve_under(self.eval_root, truth, "evaluation_missing", "evaluation.truth"),
            "evaluation_missing",
            "evaluation.truth",
        )
        self.tools: dict[str, Path] = {}
        for entry in spec["tools"]:
            name = entry["name"]
            tool = entry["path"]
            path = (spec_dir / tool).resolve() if not Path(tool).is_absolute() else Path(tool).resolve()
            self.tools[name] = resolve_file(path, "tool_missing", f"tools.{name}")
        evaluator = spec["camera_admission"].get("evaluator")
        self.camera_evaluator = (
            resolve_file((spec_dir / evaluator).resolve() if not Path(evaluator).is_absolute() else Path(evaluator).resolve(),
                         "evaluator_missing", "camera_admission.evaluator")
            if evaluator
            else None
        )
        comparison_evaluator = spec["comparison"].get("evaluator")
        self.comparison_evaluator = (
            resolve_file((spec_dir / comparison_evaluator).resolve()
                         if not Path(comparison_evaluator).is_absolute() else Path(comparison_evaluator).resolve(),
                         "evaluator_missing", "comparison.evaluator")
            if comparison_evaluator
            else None
        )

    def arm(self, name: str) -> dict[str, Any]:
        for arm in self.spec["arms"]:
            if arm["name"] == name:
                return arm
        raise Refusal("spec_invalid", f"unknown arm {name!r}")


def require_mapping(value: Any, code: str, what: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise Refusal(code, f"{what} must be an object")
    return value


def require_list(value: Any, code: str, what: str) -> list[Any]:
    if not isinstance(value, list):
        raise Refusal(code, f"{what} must be an array")
    return value


def require_relative(value: Any, code: str, what: str) -> None:
    if not isinstance(value, str) or not value:
        raise Refusal(code, f"{what} must be a non-empty relative path")
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise Refusal(code, f"{what} must be a relative path without '..'")


def validate_spec(spec: Any) -> None:
    if not isinstance(spec, dict) or spec.get("schema") != SCHEMA_SPEC:
        raise Refusal("spec_invalid", f"spec schema must be {SCHEMA_SPEC!r}")
    for field in ("benchmark_id", "dataset", "scene"):
        if not isinstance(spec.get(field), str) or not spec[field].strip():
            raise Refusal("spec_invalid", f"{field} must be a non-empty string")
    mode = spec.get("mode")
    if mode not in SUPPORTED_MODES:
        raise Refusal("spec_invalid", f"mode must be one of {sorted(SUPPORTED_MODES)}")
    input_block = require_mapping(spec.get("input"), "spec_invalid", "input")
    evaluation = require_mapping(spec.get("evaluation"), "spec_invalid", "evaluation")
    for field in ("root", "images", "config"):
        if not isinstance(input_block.get(field), str) or not input_block[field].strip():
            raise Refusal("spec_invalid", f"input.{field} must be a non-empty string")
    for field in ("root", "reference", "truth"):
        if not isinstance(evaluation.get(field), str) or not evaluation[field].strip():
            raise Refusal("spec_invalid", f"evaluation.{field} must be a non-empty string")

    tools = require_list(spec.get("tools"), "spec_invalid", "tools")
    if not tools:
        raise Refusal("spec_invalid", "tools must name at least one executable")
    tool_names: set[str] = set()
    for entry in tools:
        entry = require_mapping(entry, "spec_invalid", "tools entry")
        name = entry.get("name")
        path = entry.get("path")
        if not isinstance(name, str) or not name or not isinstance(path, str) or not path:
            raise Refusal("spec_invalid", "each tool needs a non-empty name and path")
        if name in tool_names:
            raise Refusal("spec_invalid", f"duplicate tool name {name!r}")
        tool_names.add(name)

    camera = require_mapping(spec.get("camera_admission"), "spec_invalid", "camera_admission")
    count = camera.get("expected_image_count")
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise Refusal("spec_invalid", "camera_admission.expected_image_count must be a positive integer")
    focal = finite_number(camera.get("reference_focal_px"), "spec_invalid", "camera_admission.reference_focal_px")
    if focal <= 0:
        raise Refusal("spec_invalid", "camera_admission.reference_focal_px must be positive")
    gates = require_mapping(camera.get("gates"), "spec_invalid", "camera_admission.gates")
    evaluator = camera.get("evaluator")
    if evaluator is not None and (not isinstance(evaluator, str) or not evaluator):
        raise Refusal("spec_invalid", "camera_admission.evaluator must be a non-empty string")
    minimum = gates.get("registered_images_min")
    if isinstance(minimum, bool) or not isinstance(minimum, int) or minimum < 1:
        raise Refusal("spec_invalid", "registered_images_min must be a positive integer")
    for field in ("focal_error_pct_max", "principal_point_error_px_max", "center_rms_mm_max", "rotation_p90_deg_max"):
        value = finite_number(gates.get(field), "spec_invalid", f"camera_admission.gates.{field}")
        if value <= 0:
            raise Refusal("spec_invalid", f"{field} must be positive")

    arms = require_list(spec.get("arms"), "spec_invalid", "arms")
    if len(arms) < 2:
        raise Refusal("spec_invalid", "a two-arm comparison needs at least two arms")
    names: set[str] = set()
    for arm in arms:
        arm = require_mapping(arm, "spec_invalid", "arm")
        name = arm.get("name")
        if not isinstance(name, str) or not ARM_NAME_RE.match(name):
            raise Refusal("spec_invalid", "arm names must be simple identifiers")
        if name in names:
            raise Refusal("spec_invalid", f"duplicate arm name {name!r}")
        names.add(name)
        if not isinstance(arm.get("device"), str) or not arm["device"]:
            raise Refusal("spec_invalid", f"arm {name!r} needs a device")
        if arm["device"].casefold() not in SUPPORTED_DEVICES:
            raise Refusal(
                "gpu_requires_monitored_supervisor",
                f"arm {name!r} requests {arm['device']!r}; no trusted monitored lease/wrapper is "
                f"bound, so this release refuses GPU work before any claim or child",
                phase="spec",
                arm=name,
                device=arm["device"],
            )
        for field in ("align_command", "dense_command"):
            command = require_list(arm.get(field), "spec_invalid", f"arm {name} {field}")
            if not command or not all(isinstance(item, str) for item in command):
                raise Refusal("spec_invalid", f"arm {name} {field} must be a non-empty string array")
        if arm.get("camera_evaluator_command") is not None:
            command = require_list(arm["camera_evaluator_command"], "spec_invalid",
                                   f"arm {name} camera_evaluator_command")
            if not command or not all(isinstance(item, str) for item in command):
                raise Refusal("spec_invalid", f"arm {name} camera_evaluator_command must be a non-empty string array")
        receipt = arm.get("align_receipt")
        require_relative(receipt, "spec_invalid", f"arm {name} align_receipt")
        artifact = arm.get("dense_artifact")
        require_relative(artifact, "spec_invalid", f"arm {name} dense_artifact")
        params = arm.get("params", {})
        if not isinstance(params, dict):
            raise Refusal("spec_invalid", f"arm {name} params must be an object")
        for key, value in params.items():
            if not isinstance(key, str) or isinstance(value, (dict, list)):
                raise Refusal("spec_invalid", f"arm {name} params must be scalar values")
        if "align_output_must_not_exist" in arm and \
                not isinstance(arm["align_output_must_not_exist"], bool):
            raise Refusal("spec_invalid",
                          f"arm {name} align_output_must_not_exist must be boolean")
        if "dense_gate_receipt" in arm:
            require_relative(arm["dense_gate_receipt"], "spec_invalid",
                             f"arm {name} dense_gate_receipt")
            if not str(arm["dense_gate_receipt"]).casefold().endswith(".json"):
                raise Refusal("spec_invalid",
                              f"arm {name} dense_gate_receipt must end with .json")

    comparison = require_mapping(spec.get("comparison"), "spec_invalid", "comparison")
    command = require_list(comparison.get("command"), "spec_invalid", "comparison.command")
    if not command or not all(isinstance(item, str) for item in command):
        raise Refusal("spec_invalid", "comparison.command must be a non-empty string array")
    require_relative(comparison.get("artifact"), "spec_invalid", "comparison.artifact")
    evaluator = comparison.get("evaluator")
    if evaluator is not None and (not isinstance(evaluator, str) or not evaluator):
        raise Refusal("spec_invalid", "comparison.evaluator must be a non-empty string")
    limits = spec.get("limits", {})
    if not isinstance(limits, dict):
        raise Refusal("spec_invalid", "limits must be an object")
    timeout = limits.get("timeout_seconds", 900)
    if isinstance(timeout, bool) or not isinstance(timeout, int) or not 1 <= timeout <= 86400:
        raise Refusal("spec_invalid", "limits.timeout_seconds must be an integer in [1, 86400]")


def load_spec(spec_path: Path) -> ResolvedSpec:
    spec_path = spec_path.resolve()
    spec = load_json(spec_path, "spec_unavailable", "benchmark spec")
    validate_spec(spec)
    return ResolvedSpec(spec, spec_path, spec_path.parent)


def validate_split(resolved: ResolvedSpec) -> dict[str, Any]:
    if path_within(resolved.eval_root, resolved.input_root) or path_within(resolved.input_root, resolved.eval_root):
        raise Refusal(
            "split_violation",
            "the inference root and the evaluation root must be disjoint",
            inference=str(resolved.input_root),
            evaluation=str(resolved.eval_root),
        )
    for tool_name, tool_path in resolved.tools.items():
        if path_within(tool_path, resolved.eval_root) or path_within(tool_path, resolved.input_root):
            raise Refusal("split_violation", f"tool {tool_name!r} is inside a frozen data root",
                          tool=str(tool_path))
    for evaluator_name, evaluator_path in (
        ("camera", resolved.camera_evaluator),
        ("comparison", resolved.comparison_evaluator),
    ):
        if evaluator_path is not None and (
            path_within(evaluator_path, resolved.eval_root) or
            path_within(evaluator_path, resolved.input_root)
        ):
            raise Refusal("split_violation", f"{evaluator_name} evaluator is inside a frozen data root",
                          evaluator=str(evaluator_path))
    return {
        "inference_root": display_path(resolved.input_root, resolved.spec_dir),
        "evaluation_root": display_path(resolved.eval_root, resolved.spec_dir),
        "disjoint": True,
    }


def load_reference(resolved: ResolvedSpec) -> dict[str, Any]:
    reference = load_json(resolved.reference, "reference_invalid", "evaluation reference")
    if not isinstance(reference, dict):
        raise Refusal("reference_invalid", "evaluation reference must be an object")
    frames = reference.get("selected_frames")
    if not isinstance(frames, list) or not frames or not all(isinstance(item, str) and item for item in frames):
        raise Refusal("reference_invalid", "selected_frames must be a non-empty array of names")
    if len(set(frames)) != len(frames):
        raise Refusal("reference_invalid", "selected_frames contains duplicates")
    expected = resolved.spec["camera_admission"]["expected_image_count"]
    if len(frames) != expected:
        raise Refusal(
            "reference_frame_mismatch",
            "the reference frame count does not match the frozen expectation",
            expected=expected,
            actual=len(frames),
        )
    focal = finite_number(reference.get("reference_focal_px"), "reference_invalid", "reference_focal_px")
    if focal <= 0:
        raise Refusal("reference_invalid", "reference_focal_px must be positive")
    declared_focal = finite_number(resolved.spec["camera_admission"]["reference_focal_px"],
                                   "spec_invalid", "camera_admission.reference_focal_px")
    if abs(focal - declared_focal) > 1e-9:
        raise Refusal(
            "reference_frame_mismatch",
            "the spec focal does not match the evaluation reference",
            spec=declared_focal,
            reference=focal,
        )
    centers = reference.get("camera_centers_mm")
    if not isinstance(centers, list) or len(centers) != len(frames):
        raise Refusal("reference_invalid", "camera_centers_mm must cover every selected frame")
    for index, center in enumerate(centers):
        if not isinstance(center, list) or len(center) != 3:
            raise Refusal("reference_invalid", f"camera_centers_mm[{index}] must have 3 values")
        for value in center:
            finite_number(value, "reference_invalid", f"camera_centers_mm[{index}]")
    rotations = reference.get("camera_rotation_camera_to_world")
    if not isinstance(rotations, list) or len(rotations) != len(frames):
        raise Refusal("reference_invalid", "camera_rotation_camera_to_world must cover every selected frame")
    for index, rotation in enumerate(rotations):
        if not isinstance(rotation, list) or len(rotation) != 3:
            raise Refusal("reference_invalid", f"rotation[{index}] must have 3 rows")
        for row in rotation:
            if not isinstance(row, list) or len(row) != 3:
                raise Refusal("reference_invalid", f"rotation[{index}] must be 3x3")
            for value in row:
                finite_number(value, "reference_invalid", f"rotation[{index}]")
    return {
        "frames": frames,
        "names_sha256": sha256_bytes(canonical_json(frames).encode("utf-8")),
        "reference_sha256": sha256_file(resolved.reference),
        "focal": focal,
        "count": len(frames),
    }


def validate_input_frames(resolved: ResolvedSpec, reference: dict[str, Any]) -> list[str]:
    try:
        entries = sorted(resolved.images_dir.iterdir(), key=lambda item: item.name)
    except OSError as exc:
        raise Refusal("input_unreadable", f"cannot list input images: {exc}", path=str(resolved.images_dir)) from exc
    files = []
    for entry in entries:
        if is_link(entry):
            raise Refusal("input_symlink", f"symlinks/junctions are not allowed in the input frames: {entry}", path=str(entry))
        if entry.is_file():
            files.append(entry.name)
    expected = sorted(reference["frames"])
    if files != expected:
        missing = sorted(set(expected) - set(files))
        extra = sorted(set(files) - set(expected))
        raise Refusal(
            "input_frame_mismatch",
            "the input image names do not match the frozen reference frame",
            missing=missing,
            extra=extra,
        )
    return files


def validate_command_tokens(command: list[str], phase: str, resolved: ResolvedSpec) -> None:
    allowed = INFERENCE_TOKENS if phase in ("align", "dense") else EVALUATOR_TOKENS
    for argument in command:
        for token in PLACEHOLDER_RE.findall(argument):
            if token.startswith("tool."):
                name = token.split(".", 1)[1]
                if name not in resolved.tools:
                    raise Refusal("unknown_placeholder", f"unknown tool placeholder {{{token}}}", phase=phase)
                continue
            if token.startswith("param."):
                if phase in ("align", "dense", "camera"):
                    continue
                raise Refusal("unknown_placeholder", f"placeholder {{{token}}} is not allowed in {phase!r}",
                              phase=phase)
            if token not in allowed:
                if phase in ("align", "dense") and token in {"reference", "evaluation", "truth",
                                                              "comparison_input", "comparison_output"}:
                    raise Refusal(
                        "evaluator_path_in_inference_command",
                        f"inference phase {phase!r} may not use the evaluation placeholder {{{token}}}",
                        phase=phase,
                    )
                if phase in ("camera", "compare") and token in {"input", "config"}:
                    raise Refusal(
                        "inference_path_in_evaluator_command",
                        f"evaluation phase {phase!r} may not use the inference placeholder {{{token}}}",
                        phase=phase,
                    )
                raise Refusal("unknown_placeholder", f"placeholder {{{token}}} is not allowed in {phase!r}",
                              phase=phase)


def resolve_token(context: dict[str, Any], token: str) -> Any:
    value: Any = context
    for part in token.split("."):
        if not isinstance(value, dict) or part not in value:
            raise Refusal("unknown_placeholder", f"placeholder {{{token}}} cannot be resolved")
        value = value[part]
    if isinstance(value, (dict, list)):
        raise Refusal("invalid_placeholder", f"placeholder {{{token}}} does not name a scalar")
    return value


def render_command(command: list[str], context: dict[str, Any], phase: str) -> list[str]:
    rendered = []
    for argument in command:
        def replace(match: re.Match[str]) -> str:
            value = resolve_token(context, match.group(1))
            if isinstance(value, bool):
                return "true" if value else "false"
            return str(value)

        rendered.append(PLACEHOLDER_RE.sub(replace, argument))
    return rendered


def scan_command_paths(rendered: list[str], phase: str, resolved: ResolvedSpec) -> None:
    for argument in rendered:
        candidate = Path(argument)
        path = candidate.resolve() if candidate.is_absolute() else (resolved.spec_dir / candidate).resolve()
        if phase in ("align", "dense") and path_within(path, resolved.eval_root):
            raise Refusal(
                "evaluator_path_in_inference_command",
                f"inference phase {phase!r} names an evaluation path",
                path=str(path),
            )
        if phase in ("camera", "compare") and path_within(path, resolved.input_root):
            raise Refusal(
                "inference_path_in_evaluator_command",
                f"evaluation phase {phase!r} names an inference path",
                path=str(path),
            )
        if phase in ("align", "dense") and str(resolved.eval_root).casefold() in argument.casefold():
            raise Refusal("evaluator_path_in_inference_command",
                          f"inference phase {phase!r} contains the evaluation root",
                          argument=argument)
        if phase in ("camera", "compare") and str(resolved.input_root).casefold() in argument.casefold():
            raise Refusal("inference_path_in_evaluator_command",
                          f"evaluation phase {phase!r} contains the inference root",
                          argument=argument)


def build_contexts(resolved: ResolvedSpec, out: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    base: dict[str, Any] = {
        "python": sys.executable,
        "tool": {name: str(path) for name, path in resolved.tools.items()},
        "run": str(out),
        "input": str(resolved.input_root),
        "config": str(resolved.config),
        "reference": str(resolved.reference),
        "evaluation": str(resolved.eval_root),
        "truth": str(resolved.truth),
        "comparison_input": str(out / "evaluation" / "comparison-input.json"),
        "comparison_output": str(out / "evaluation" / resolved.spec["comparison"]["artifact"]),
    }
    arms: dict[str, dict[str, Any]] = {}
    for index, arm in enumerate(resolved.spec["arms"]):
        context = dict(base)
        context.update(
            {
                "arm": {"name": arm["name"], "device": arm["device"], "index": index},
                "param": arm.get("params", {}),
                "align": str(out / "arms" / arm["name"] / "align"),
                "dense": str(out / "arms" / arm["name"] / "dense"),
                "camera_report": str(out / "arms" / arm["name"] / "camera-report.json"),
            }
        )
        if arm.get("dense_gate_receipt"):
            context["dense_gate_receipt"] = str(out / arm["dense_gate_receipt"])
        arms[arm["name"]] = context
    return base, arms


def assert_cpu_only_argv(command: list[str], phase: str, arm: str) -> None:
    """Policy check of the actual argv, not the arm metadata.

    This is not a sandbox.  It rejects direct and templated GPU declarations
    before a lock is written or a claim/child is created.
    """
    for index, argument in enumerate(command):
        text = str(argument).casefold().replace("_", "-")
        if text in GPU_FLAGS:
            raise Refusal("gpu_argv_refused", f"GPU option {argument!r} in {phase}",
                          phase=phase, arm=arm, argument=str(argument))
        for prefix in ("--device=", "--backend=", "--accelerator=", "--compute=",
                       "--device-type="):
            if text.startswith(prefix):
                value = text[len(prefix):]
                if value not in CPU_DEVICE_VALUES:
                    raise Refusal("gpu_argv_refused",
                                  f"non-CPU {prefix.rstrip('=')} value {value!r} in {phase}",
                                  phase=phase, arm=arm, argument=str(argument))
        if text in GPU_DEVICE_OPTIONS:
            if index + 1 >= len(command):
                raise Refusal("gpu_argv_refused", f"{argument!r} has no CPU value in {phase}",
                              phase=phase, arm=arm, argument=str(argument))
            value = str(command[index + 1]).casefold().replace("_", "-")
            if value not in CPU_DEVICE_VALUES:
                raise Refusal("gpu_argv_refused",
                              f"{argument!r} selects non-CPU value {value!r} in {phase}",
                              phase=phase, arm=arm, argument=str(argument))
        if text in {"gpu", "cuda", "level-zero", "levelzero", "a770", "xpu"} and \
                not any(separator in str(argument) for separator in ("/", "\\")):
            raise Refusal("gpu_argv_refused", f"GPU value {argument!r} in {phase}",
                          phase=phase, arm=arm, argument=str(argument))
        basename = Path(str(argument)).name.casefold()
        if any(marker in basename for marker in ("gpu", "cuda", "level-zero", "levelzero")) and \
                (index == 0 or basename.endswith((".exe", ".bat", ".cmd", ".ps1", ".py"))):
            raise Refusal("gpu_argv_refused",
                          f"GPU-named executable/script {argument!r} in {phase}",
                          phase=phase, arm=arm, argument=str(argument))


def render_all_commands(resolved: ResolvedSpec, out: Path) -> dict[str, Any]:
    base, arms = build_contexts(resolved, out)
    commands: dict[str, Any] = {"arms": {}, "comparison": None}
    for arm in resolved.spec["arms"]:
        name = arm["name"]
        context = arms[name]
        align = render_command(arm["align_command"], context, "align")
        validate_command_tokens(arm["align_command"], "align", resolved)
        scan_command_paths(align, "align", resolved)
        assert_cpu_only_argv(align, "align", name)
        dense = render_command(arm["dense_command"], context, "dense")
        validate_command_tokens(arm["dense_command"], "dense", resolved)
        scan_command_paths(dense, "dense", resolved)
        assert_cpu_only_argv(dense, "dense", name)
        camera = None
        if arm.get("camera_evaluator_command"):
            camera = render_command(arm["camera_evaluator_command"], context, "camera")
            validate_command_tokens(arm["camera_evaluator_command"], "camera", resolved)
            scan_command_paths(camera, "camera", resolved)
            assert_cpu_only_argv(camera, "camera", name)
        if resolved.spec["mode"] == "real":
            if resolved.camera_evaluator is None:
                raise Refusal("real_camera_evaluator_required",
                              "real mode requires an independently frozen camera evaluator",
                              phase="spec")
            if camera is None:
                raise Refusal("real_camera_evaluator_required",
                              f"real mode requires a camera_evaluator_command for arm {name!r}",
                              phase="spec", arm=name)
            evaluator = resolved.camera_evaluator
            used = False
            for argument in camera:
                candidate = Path(argument)
                resolved_arg = candidate.resolve() if candidate.is_absolute() else \
                    (resolved.spec_dir / candidate).resolve()
                if resolved_arg == evaluator:
                    used = True
                    break
            if not used:
                raise Refusal("camera_evaluator_not_frozen",
                              f"arm {name!r} camera command does not invoke the frozen evaluator",
                              phase="spec", arm=name, evaluator=str(evaluator))
        commands["arms"][name] = {"align": align, "camera": camera, "dense": dense}
    comparison = render_command(resolved.spec["comparison"]["command"], base, "compare")
    validate_command_tokens(resolved.spec["comparison"]["command"], "compare", resolved)
    scan_command_paths(comparison, "compare", resolved)
    assert_cpu_only_argv(comparison, "compare", "comparison")
    commands["comparison"] = comparison
    return commands


def validate_commands(resolved: ResolvedSpec) -> None:
    out = resolved.spec_dir / ".benchmark-render-check"
    render_all_commands(resolved, out)


def claim_key(canonical: dict[str, Any]) -> str:
    if not isinstance(canonical, dict) or not canonical.get("dataset") or not canonical.get("scene"):
        raise Refusal("claim_identity_invalid", "canonical dataset/scene is missing")
    return sha256_bytes(
        canonical_json({"dataset": canonical["dataset"], "scene": canonical["scene"]}).encode("utf-8")
    )


def claim_path(store: Path, key: str) -> Path:
    return store / f"claim-{key}.json"


def assert_no_links(path: Path, code: str, what: str) -> Path:
    """Return an absolute raw path, refusing links before any resolution.

    Resolution is deliberately not used: resolving first would follow a
    symlink or junction and hide the fact that the caller supplied one.
    """
    raw = Path(os.fspath(path))
    if ".." in raw.parts:
        raise Refusal(code, f"{what} must not contain '..': {raw}", phase="claim", path=str(raw))
    absolute = Path(os.path.abspath(os.fspath(raw)))
    for prefix in (absolute, *absolute.parents):
        if prefix.exists() and is_link(prefix):
            raise Refusal(
                code,
                f"{what} is a symlink/junction (or is below one): {prefix}",
                phase="claim",
                path=str(prefix),
                supplied=str(raw),
            )
    return absolute


def check_claim_store(store: Path) -> Path:
    store = assert_no_links(store, "claim_store_linked", "claim store")
    if not store.exists() or not store.is_dir():
        raise Refusal(
            "claim_store_unavailable",
            f"the authoritative attempt-claim store is unavailable: {store}",
            phase="claim",
            path=str(store),
        )
    if not os.access(store, os.W_OK):
        raise Refusal(
            "claim_store_unavailable",
            f"the authoritative attempt-claim store is not writable: {store}",
            phase="claim",
            path=str(store),
        )
    return store


def load_claim(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise Refusal("attempt_claim_missing", f"attempt claim is missing: {path}",
                      phase="claim", path=str(path))
    record = load_json(path, "attempt_claim_invalid", "attempt claim")
    if not isinstance(record, dict) or record.get("schema") != SCHEMA_CLAIM:
        raise Refusal("attempt_claim_invalid", f"attempt claim schema must be {SCHEMA_CLAIM!r}",
                      phase="claim", path=str(path))
    verify_seal(record, "claim_sha256", "attempt_claim_tampered")
    return record


def claim_attempt(store: Path, canonical: dict[str, Any], plan_doc: dict[str, Any],
                  out: Path, mode: str) -> tuple[dict[str, Any], Path]:
    """Atomically claim one attempt for a canonical dataset/scene.

    The claim file is created with O_EXCL.  It is created only after all
    preflight checks (eligibility, lock verification, reference validation)
    and immediately before the first child.  A crash or failure leaves it in
    place; a fresh --out or a re-freeze cannot create a second attempt.
    """
    store = check_claim_store(store)
    key = claim_key(canonical)
    path = claim_path(store, key)
    record = {
        "schema": SCHEMA_CLAIM,
        "claim_key": key,
        "attempt_id": uuid.uuid4().hex,
        "created_utc": utc_now(),
        "canonical": {
            "dataset": canonical["dataset"],
            "scene": canonical["scene"],
        },
        "mode": mode,
        "benchmark_id": plan_doc.get("benchmark_id"),
        "spec_sha256": plan_doc.get("spec_sha256"),
        "lock_sha256": plan_doc.get("lock_sha256"),
        "admission_record_sha256": plan_doc.get("admission_record_sha256"),
        "out": str(out),
        "status": "claimed",
    }
    record["claim_sha256"] = sha256_bytes(canonical_json(record).encode("utf-8"))
    data = (json.dumps(record, indent=2, sort_keys=True) + "\n").encode("utf-8")
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        existing = None
        code = "attempt_already_claimed"
        try:
            existing = load_claim(path)
        except Refusal:
            code = "attempt_claim_incomplete"
        raise Refusal(
            code,
            "this canonical dataset/scene already has an attempt claim; a fresh --out or "
            "re-freeze does not reset it",
            phase="claim",
            key=key,
            path=str(path),
            existing=existing,
        ) from None
    except OSError as exc:
        raise Refusal(
            "claim_store_unavailable",
            f"cannot create the attempt claim in {store}: {exc}",
            phase="claim",
            path=str(path),
        ) from exc
    try:
        remaining = memoryview(data)
        while remaining:
            written = os.write(descriptor, remaining)
            if written <= 0:
                raise OSError("short write while creating the attempt claim")
            remaining = remaining[written:]
        os.fsync(descriptor)
    except OSError as exc:
        raise Refusal(
            "claim_write_failed",
            f"the attempt claim exists but could not be made durable: {exc}",
            phase="claim",
            path=str(path),
        ) from exc
    finally:
        os.close(descriptor)
    return record, path


def claim_info(record: dict[str, Any], path: Path) -> dict[str, Any]:
    return {
        "key": record["claim_key"],
        "path": str(path),
        "record_sha256": record["claim_sha256"],
        "file_sha256": sha256_file(path),
        "attempt_id": record["attempt_id"],
        "canonical": record["canonical"],
    }


def effective_mode(canonical: dict[str, Any]) -> str:
    """The registry identity, not the spec label, decides the mode."""
    kind = canonical.get("kind") if isinstance(canonical, dict) else None
    return "synthetic" if kind == "synthetic" else "real"


def assert_identity_mode(spec: dict[str, Any], canonical: dict[str, Any]) -> str:
    mode = effective_mode(canonical)
    if spec.get("mode") != mode:
        raise Refusal(
            "identity_mode_mismatch",
            f"spec mode {spec.get('mode')!r} does not match the registry identity kind "
            f"{canonical.get('kind')!r} (effective mode {mode!r})",
            phase="policy",
            spec_mode=spec.get("mode"),
            identity_kind=canonical.get("kind"),
            effective_mode=mode,
        )
    return mode


def check_real_claim_store(store: Path) -> Path:
    """Real execution is bound to the one authoritative store, without links."""
    store = check_claim_store(store)
    authoritative = Path(os.path.abspath(os.fspath(DEFAULT_CLAIM_STORE)))
    if os.path.normcase(os.fspath(store)) != os.path.normcase(os.fspath(authoritative)):
        raise Refusal(
            "real_requires_authoritative_store",
            "real execution must use the single authoritative attempt store",
            phase="policy",
            supplied=str(store),
            authoritative=str(authoritative),
        )
    return store


def eligibility(resolved: ResolvedSpec, registry: dict[str, Any], registry_path: Path) -> dict[str, Any]:
    result = admission_check(
        {
            "dataset": resolved.spec["dataset"],
            "scene": resolved.spec["scene"],
            "path": "",
            "requested_bytes": 0,
        },
        registry,
        registry_path=str(registry_path),
    )
    if result.get("decision") != "admit":
        raise Refusal(
            result.get("code", "admission_refused"),
            result.get("reason", "dataset admission refused"),
            phase="eligibility",
            canonical=result.get("canonical"),
            details=result.get("details"),
        )
    return result


def build_lock_payload(
    resolved: ResolvedSpec,
    registry: dict[str, Any],
    registry_path: Path,
    created_utc: str,
) -> dict[str, Any]:
    admitted = eligibility(resolved, registry, registry_path)
    assert_identity_mode(resolved.spec, admitted["canonical"])
    split = validate_split(resolved)
    reference = load_reference(resolved)
    validate_input_frames(resolved, reference)
    validate_commands(resolved)
    identities = {
        "config": file_identity(resolved.config, resolved.spec_dir),
        "input_tree": tree_identity(resolved.input_root, resolved.spec_dir),
        "evaluation_tree": tree_identity(resolved.eval_root, resolved.spec_dir),
        "reference": file_identity(resolved.reference, resolved.spec_dir),
        "truth": file_identity(resolved.truth, resolved.spec_dir),
        "tools": {name: file_identity(path, resolved.spec_dir) for name, path in resolved.tools.items()},
        "camera_evaluator": file_identity(resolved.camera_evaluator, resolved.spec_dir)
        if resolved.camera_evaluator is not None
        else None,
        "comparison_evaluator": file_identity(resolved.comparison_evaluator, resolved.spec_dir)
        if resolved.comparison_evaluator is not None
        else None,
    }
    return {
        "schema": SCHEMA_LOCK,
        "benchmark_id": resolved.spec["benchmark_id"],
        "canonical": admitted["canonical"],
        "spec_sha256": sha256_bytes(canonical_json(resolved.spec).encode("utf-8")),
        "registry": {
            "id": registry.get("registry_id"),
            "sha256": registry_digest(registry),
        },
        "split": split,
        "reference_frame": {
            "image_count": reference["count"],
            "names_sha256": reference["names_sha256"],
            "focal_px": reference["focal"],
        },
        "identities": identities,
        "created_utc": created_utc,
    }


def seal_lock(payload: dict[str, Any]) -> dict[str, Any]:
    sealed = dict(payload)
    sealed["lock_sha256"] = sha256_bytes(canonical_json(payload).encode("utf-8"))
    return sealed


def verify_seal(document: dict[str, Any], field: str, code: str) -> None:
    claimed = document.get(field)
    if not isinstance(claimed, str):
        raise Refusal(code, f"{field} is missing")
    payload = {key: value for key, value in document.items() if key != field}
    actual = sha256_bytes(canonical_json(payload).encode("utf-8"))
    if claimed != actual:
        raise Refusal(code, f"{field} does not match the document content")


def freeze(spec_path: Path, lock_path: Path, registry_path: Path) -> dict[str, Any]:
    resolved = load_spec(spec_path)
    registry = load_registry(registry_path)
    if path_within(lock_path, resolved.input_root) or path_within(lock_path, resolved.eval_root):
        raise Refusal("lock_inside_data_root", "the lock must not be written inside a frozen data root",
                      path=str(lock_path))
    if lock_path.exists():
        raise Refusal("lock_exists", f"lock already exists: {lock_path}", path=str(lock_path))
    payload = build_lock_payload(resolved, registry, registry_path, utc_now())
    lock = seal_lock(payload)
    atomic_write_json(lock_path, lock)
    return lock


def verify_lock(spec_path: Path, lock_path: Path, registry_path: Path) -> tuple[ResolvedSpec, dict[str, Any], dict[str, Any]]:
    resolved = load_spec(spec_path)
    registry = load_registry(registry_path)
    lock = load_json(lock_path, "lock_unavailable", "benchmark lock")
    if not isinstance(lock, dict) or lock.get("schema") != SCHEMA_LOCK:
        raise Refusal("lock_invalid", f"lock schema must be {SCHEMA_LOCK!r}")
    verify_seal(lock, "lock_sha256", "lock_tampered")
    current_spec_sha = sha256_bytes(canonical_json(resolved.spec).encode("utf-8"))
    if current_spec_sha != lock.get("spec_sha256"):
        raise Refusal("frozen_spec_changed", "the benchmark spec changed after the lock was frozen",
                      expected=lock.get("spec_sha256"), actual=current_spec_sha)
    current_registry = {"id": registry.get("registry_id"), "sha256": registry_digest(registry)}
    if current_registry != lock.get("registry"):
        raise Refusal("registry_changed", "the admission registry changed after the lock was frozen",
                      expected=lock.get("registry"), actual=current_registry)
    created = lock.get("created_utc")
    if not isinstance(created, str):
        raise Refusal("lock_invalid", "lock.created_utc is missing")
    fresh = build_lock_payload(resolved, registry, registry_path, created)
    stored_identities = lock.get("identities") or {}
    fresh_identities = fresh.get("identities") or {}
    for name in ("config", "input_tree", "evaluation_tree", "reference", "truth", "tools",
                 "camera_evaluator", "comparison_evaluator"):
        if stored_identities.get(name) != fresh_identities.get(name):
            code = "frozen_input_changed" if name in ("config", "input_tree") else "frozen_evaluation_changed"
            if name == "tools":
                code = "frozen_tool_changed"
            if name in ("camera_evaluator", "comparison_evaluator"):
                code = "frozen_evaluator_changed"
            raise Refusal(code, f"the frozen {name} identity changed",
                          expected=stored_identities.get(name), actual=fresh_identities.get(name))
    if fresh.get("split") != lock.get("split"):
        raise Refusal("split_changed", "the inference/evaluation split changed",
                      expected=lock.get("split"), actual=fresh.get("split"))
    if fresh.get("reference_frame") != lock.get("reference_frame"):
        raise Refusal("reference_frame_changed", "the frozen reference frame changed",
                      expected=lock.get("reference_frame"), actual=fresh.get("reference_frame"))
    if fresh.get("canonical") != lock.get("canonical"):
        raise Refusal("admission_changed", "the canonical scene identity changed",
                      expected=lock.get("canonical"), actual=fresh.get("canonical"))
    if seal_lock(fresh) != lock:
        raise Refusal("lock_mismatch", "the lock does not match the current frozen inputs")
    return resolved, registry, lock


def check_output_root(out: Path) -> None:
    if out.exists() and not out.is_dir():
        raise Refusal("output_invalid", f"run root is not a directory: {out}", path=str(out))
    if not out.exists():
        return
    refusal = out / "refusal.json"
    if refusal.exists():
        raise Refusal("output_contains_refusal",
                      "run root already contains a refusal; use a fresh run root",
                      path=str(refusal))
    allowed = {"plan.json", "admission.json", "dry-run.json"}
    for entry in out.iterdir():
        if entry.name not in allowed:
            raise Refusal("output_not_empty", f"run root contains unexpected files: {entry.name}",
                          path=str(entry))


def admission_for_plan(resolved: ResolvedSpec, registry: dict[str, Any], registry_path: Path,
                       out: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    result = eligibility(resolved, registry, registry_path)
    record = write_record(result, out / "admission.json")
    verified = verify_record(
        out / "admission.json",
        registry_path,
        expected_dataset=resolved.spec["dataset"],
        expected_scene=resolved.spec["scene"],
        requested_bytes=0,
    )
    return record, verified


def plan(spec_path: Path, lock_path: Path, out_dir: Path, registry_path: Path,
         claim_store: Path = DEFAULT_CLAIM_STORE) -> dict[str, Any]:
    resolved, registry, lock = verify_lock(spec_path, lock_path, registry_path)
    mode = effective_mode(lock["canonical"])
    if mode == "real":
        check_real_claim_store(claim_store)
    else:
        check_claim_store(claim_store)
    reference = load_reference(resolved)
    validate_input_frames(resolved, reference)
    validate_commands(resolved)
    out = out_dir.resolve()
    if path_within(out, resolved.input_root) or path_within(out, resolved.eval_root):
        raise Refusal("output_inside_data_root", "the run root must not be inside a frozen data root",
                      path=str(out))
    check_output_root(out)
    out.mkdir(parents=True, exist_ok=True)
    existing_plan = out / "plan.json"
    if existing_plan.exists():
        old = load_json(existing_plan, "plan_invalid", "existing plan")
        verify_seal(old, "plan_sha256", "plan_tampered")
        if old.get("spec_sha256") == lock.get("spec_sha256") and old.get("lock_sha256") == lock.get("lock_sha256"):
            verified = verify_record(out / "admission.json", registry_path,
                                     expected_dataset=resolved.spec["dataset"],
                                     expected_scene=resolved.spec["scene"], requested_bytes=0)
            if old.get("admission_record_sha256") != verified["record"]["record_sha256"]:
                raise Refusal("plan_mismatch", "plan admission record changed")
            return old
        raise Refusal("plan_mismatch", "run root already has a plan for different inputs")
    record, verified = admission_for_plan(resolved, registry, registry_path, out)
    commands = render_all_commands(resolved, out)
    phases = [f"align:{arm['name']}" for arm in resolved.spec["arms"]]
    phases += [f"camera:{arm['name']}" for arm in resolved.spec["arms"]]
    phases += [f"dense:{arm['name']}" for arm in resolved.spec["arms"]]
    phases.append("compare")
    plan_doc = {
        "schema": SCHEMA_PLAN,
        "decision": "admit",
        "benchmark_id": resolved.spec["benchmark_id"],
        "canonical": lock["canonical"],
        "spec_sha256": lock["spec_sha256"],
        "lock_sha256": lock["lock_sha256"],
        "admission_record_sha256": record["record_sha256"],
        "registry": lock["registry"],
        "reference": {
            "path": str(resolved.reference),
            "sha256": reference["reference_sha256"],
            "image_count": reference["count"],
            "names_sha256": reference["names_sha256"],
        },
        "gates": resolved.spec["camera_admission"]["gates"],
        "phases": phases,
        "commands": commands,
        "created_utc": utc_now(),
    }
    plan_doc["plan_sha256"] = sha256_bytes(canonical_json(plan_doc).encode("utf-8"))
    atomic_write_json(out / "plan.json", plan_doc)
    return plan_doc


def load_reference_for_run(resolved: ResolvedSpec, lock: dict[str, Any]) -> dict[str, Any]:
    reference = load_reference(resolved)
    if reference["reference_sha256"] != lock["identities"]["reference"]["sha256"]:
        raise Refusal("frozen_reference_changed", "the reference changed after admission")
    validate_input_frames(resolved, reference)
    return reference


def run_command(
    command: list[str],
    resolved: ResolvedSpec,
    log_path: Path,
    timeout: int,
    phase: str,
) -> dict[str, Any]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with log_path.open("w", encoding="utf-8") as log:
        log.write("$ " + " ".join(command) + "\n")
        log.flush()
        try:
            completed = subprocess.run(
                command,
                cwd=str(resolved.spec_dir),
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            elapsed = time.monotonic() - started
            raise StageFailure("stage_timeout", f"{phase} exceeded {timeout} s", phase,
                               seconds=elapsed, log=str(log_path)) from exc
        except OSError as exc:
            elapsed = time.monotonic() - started
            raise StageFailure("stage_unavailable", f"{phase} could not start: {exc}", phase,
                               seconds=elapsed, log=str(log_path)) from exc
    elapsed = time.monotonic() - started
    receipt = {"phase": phase, "command": command, "exit": completed.returncode,
               "seconds": round(elapsed, 6), "log": str(log_path)}
    if completed.returncode != 0:
        raise StageFailure("stage_failed", f"{phase} exited {completed.returncode}", phase,
                           seconds=elapsed, log=str(log_path), exit=completed.returncode)
    return receipt


def _validate_camera_report_impl(
    report_path: Path,
    arm: dict[str, Any],
    align_dir: Path,
    resolved: ResolvedSpec,
    reference: dict[str, Any],
    lock: dict[str, Any],
) -> dict[str, Any]:
    report = load_json(report_path, "camera_report_invalid", "camera admission report")
    if not isinstance(report, dict) or report.get("schema") != SCHEMA_CAMERA:
        raise Refusal("camera_report_invalid", f"camera report schema must be {SCHEMA_CAMERA!r}")
    if report.get("arm") != arm["name"]:
        raise Refusal("camera_report_invalid", "camera report arm does not match", arm=arm["name"],
                      reported=report.get("arm"))
    frame = report.get("frame")
    if not isinstance(frame, dict):
        raise Refusal("camera_report_invalid", "camera report frame is missing")
    if frame.get("reference_sha256") != lock["identities"]["reference"]["sha256"]:
        raise Refusal("camera_frame_mismatch", "camera report names a different reference frame",
                      expected=lock["identities"]["reference"]["sha256"],
                      reported=frame.get("reference_sha256"))
    if frame.get("image_count") != reference["count"]:
        raise Refusal("camera_frame_mismatch", "camera report frame count does not match",
                      expected=reference["count"], reported=frame.get("image_count"))
    if frame.get("image_names_sha256") != reference["names_sha256"]:
        raise Refusal("camera_frame_mismatch", "camera report image names do not match the frozen frame")
    receipt_path = align_dir / arm["align_receipt"]
    if not receipt_path.is_file():
        raise Refusal("camera_report_invalid", f"align receipt is missing: {receipt_path}")
    expected_receipt = sha256_file(receipt_path)
    if report.get("align_receipt_sha256") != expected_receipt:
        raise Refusal("camera_report_stale", "camera report does not belong to this align output",
                      expected=expected_receipt, reported=report.get("align_receipt_sha256"))
    gates = resolved.spec["camera_admission"]["gates"]
    expected_count = reference["count"]
    registered = report.get("registered_images")
    reference_images = report.get("reference_images")
    if isinstance(registered, bool) or not isinstance(registered, int) or registered < 0:
        raise Refusal("camera_report_invalid", "registered_images must be a non-negative integer")
    if isinstance(reference_images, bool) or not isinstance(reference_images, int) or reference_images < 0:
        raise Refusal("camera_report_invalid", "reference_images must be a non-negative integer")
    metrics = {
        "registered_images": registered,
        "reference_images": reference_images,
        "focal_error_pct": finite_number(report.get("focal_error_pct"), "camera_report_invalid",
                                          "focal_error_pct"),
        "principal_point_error_px": finite_number(report.get("principal_point_error_px"),
                                                   "camera_report_invalid", "principal_point_error_px"),
        "center_rms_mm": finite_number(report.get("center_rms_mm"), "camera_report_invalid", "center_rms_mm"),
        "rotation_p90_deg": finite_number(report.get("rotation_p90_deg"), "camera_report_invalid",
                                           "rotation_p90_deg"),
    }
    if metrics["focal_error_pct"] < 0 or metrics["principal_point_error_px"] < 0 or \
       metrics["center_rms_mm"] < 0 or metrics["rotation_p90_deg"] < 0:
        raise Refusal("camera_report_invalid", "camera metrics must be non-negative")
    failed: list[str] = []
    if registered != expected_count or reference_images != expected_count or \
       registered < gates["registered_images_min"]:
        failed.append("registered_images")
    if metrics["focal_error_pct"] > gates["focal_error_pct_max"]:
        failed.append("focal_error_pct")
    if metrics["principal_point_error_px"] > gates["principal_point_error_px_max"]:
        failed.append("principal_point_error_px")
    if metrics["center_rms_mm"] > gates["center_rms_mm_max"]:
        failed.append("center_rms_mm")
    if metrics["rotation_p90_deg"] > gates["rotation_p90_deg_max"]:
        failed.append("rotation_p90_deg")
    if failed:
        raise Refusal(
            "camera_admission_failed",
            f"camera admission failed for arm {arm['name']!r}",
            phase=f"camera:{arm['name']}",
            arm=arm["name"],
            failed_gates=failed,
            metrics=metrics,
            report=str(report_path),
            align_receipt_sha256=expected_receipt,
        )
    return {
        "arm": arm["name"],
        "report": str(report_path),
        "report_sha256": sha256_file(report_path),
        "align_receipt_sha256": expected_receipt,
        "metrics": metrics,
        "gates": gates,
    }


def validate_camera_report(
    report_path: Path,
    arm: dict[str, Any],
    align_dir: Path,
    resolved: ResolvedSpec,
    reference: dict[str, Any],
    lock: dict[str, Any],
) -> dict[str, Any]:
    """Validate a report and make every refusal carry the arm's camera phase."""
    try:
        return _validate_camera_report_impl(report_path, arm, align_dir, resolved, reference, lock)
    except Refusal as exc:
        if exc.phase == "preflight":
            exc.phase = f"camera:{arm['name']}"
        raise


def write_exclusive_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise Refusal("dense_gate_exists", f"dense gate already exists: {path}",
                      phase="dense", path=str(path)) from exc
    try:
        remaining = memoryview(data)
        while remaining:
            written = os.write(descriptor, remaining)
            if written <= 0:
                raise OSError("short write while creating the dense gate")
            remaining = remaining[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _command_profile(command: list[str]) -> dict[str, Any] | None:
    for index, argument in enumerate(command[:-1]):
        if argument == "--profile":
            path = Path(command[index + 1]).resolve()
            if not path.is_file():
                raise Refusal("dense_gate_profile_missing",
                              f"dense command profile is missing: {path}", path=str(path))
            return {"path": str(path), "sha256": identity_sha256_file(path)}
    return None


def dense_gate_document(
    resolved: ResolvedSpec,
    lock: dict[str, Any],
    reference: dict[str, Any],
    plan_doc: dict[str, Any],
    attempt: dict[str, Any],
    arm_results: dict[str, Any],
    arm: dict[str, Any],
    dense_dir: Path,
    dense_command: list[str],
    spec_path: Path,
    lock_path: Path,
    out: Path,
) -> dict[str, Any]:
    """One sealed receipt binding dense dispatch to the qualified attempt.

    It is written only after both camera reports and the pre-dense
    revalidation. The consuming executor rechecks the claim, admission,
    spec/lock, input/reference identity, both align trees and both camera
    reports before it may start a dense child.
    """
    arms = []
    for candidate in resolved.spec["arms"]:
        name = candidate["name"]
        align = arm_results[name]["align"]
        camera = arm_results[name]["camera"]
        arms.append({
            "name": name,
            "align": {
                "path": align["path"],
                "tree_sha256": align["tree_sha256"],
                "receipt": str(Path(align["path"]) / candidate["align_receipt"]),
                "receipt_sha256": align["is_receipt_sha256"],
            },
            "camera": {
                "report": camera["report"],
                "report_sha256": camera["report_sha256"],
                "metrics": camera["metrics"],
            },
        })
    admission_path = out / "admission.json"
    document = {
        "schema": SCHEMA_DENSE_GATE,
        "decision": "pass",
        "benchmark_id": plan_doc["benchmark_id"],
        "spec": {"path": str(spec_path.resolve()),
                 "sha256": identity_sha256_file(spec_path)},
        "lock": {"path": str(lock_path.resolve()),
                 "sha256": identity_sha256_file(lock_path)},
        "admission": {"path": str(admission_path),
                      "sha256": identity_sha256_file(admission_path),
                      "record_sha256": load_json(
                          admission_path, "admission_invalid", "admission record").get(
                              "record_sha256")},
        "claim": {
            "key": attempt["key"],
            "path": attempt["path"],
            "attempt_id": attempt["attempt_id"],
            "record_sha256": attempt["record_sha256"],
            "file_sha256": attempt["file_sha256"],
            "canonical": attempt["canonical"],
        },
        "input": {
            "root": str(resolved.input_root),
            "tree_sha256": lock["identities"]["input_tree"]["tree_sha256"],
            "frames": list(reference["frames"]),
            "frames_count": reference["count"],
            "frames_sha256": reference["names_sha256"],
        },
        "reference": {
            "path": str(resolved.reference),
            "sha256": reference["reference_sha256"],
            "image_count": reference["count"],
            "names_sha256": reference["names_sha256"],
        },
        "arms": arms,
        "target": {
            "arm": arm["name"],
            "dense": str(dense_dir.resolve()),
            "dense_artifact": arm["dense_artifact"],
            "command": dense_command,
            "command_sha256": sha256_bytes(canonical_json(dense_command).encode("utf-8")),
            "profile": _command_profile(dense_command),
        },
        "camera_gates": resolved.spec["camera_admission"]["gates"],
        "created_utc": utc_now(),
    }
    document["gate_sha256"] = sha256_bytes(canonical_json(document).encode("utf-8"))
    return document


def state_document(status: str, phase: str, plan_doc: dict[str, Any], code: str = "",
                   reason: str = "", claim: dict[str, Any] | None = None) -> dict[str, Any]:
    state = {
        "schema": SCHEMA_STATE,
        "status": status,
        "phase": phase,
        "code": code,
        "reason": reason,
        "spec_sha256": plan_doc.get("spec_sha256"),
        "lock_sha256": plan_doc.get("lock_sha256"),
        "admission_record_sha256": plan_doc.get("admission_record_sha256"),
        "updated_utc": utc_now(),
    }
    if claim is not None:
        state["attempt"] = claim
    state["state_sha256"] = sha256_bytes(canonical_json(state).encode("utf-8"))
    return state


def write_state(out: Path, status: str, phase: str, plan_doc: dict[str, Any],
                code: str = "", reason: str = "",
                claim: dict[str, Any] | None = None) -> dict[str, Any]:
    state = state_document(status, phase, plan_doc, code, reason, claim)
    atomic_write_json(out / "run_state.json", state)
    return state


def failure_document(exc: StageFailure, plan_doc: dict[str, Any]) -> dict[str, Any]:
    doc = {
        "schema": SCHEMA_FAILURE,
        "decision": "fail",
        "code": exc.code,
        "reason": exc.reason,
        "phase": exc.phase,
        "details": exc.details,
        "benchmark_id": plan_doc.get("benchmark_id"),
        "spec_sha256": plan_doc.get("spec_sha256"),
        "lock_sha256": plan_doc.get("lock_sha256"),
        "created_utc": utc_now(),
    }
    doc["failure_sha256"] = sha256_bytes(canonical_json(doc).encode("utf-8"))
    return doc


def write_failure(out: Path, exc: StageFailure, plan_doc: dict[str, Any]) -> dict[str, Any]:
    doc = failure_document(exc, plan_doc)
    atomic_write_json(out / "failure.json", doc)
    return doc


def refusal_document(exc: Refusal, plan_doc: dict[str, Any] | None, benchmark_id: str = "") -> dict[str, Any]:
    document = {
        "schema": SCHEMA_REFUSAL,
        "decision": "refuse",
        "code": exc.code,
        "reason": exc.reason,
        "phase": exc.phase,
        "details": exc.details,
        "benchmark_id": benchmark_id or (plan_doc or {}).get("benchmark_id", ""),
        "spec_sha256": (plan_doc or {}).get("spec_sha256"),
        "lock_sha256": (plan_doc or {}).get("lock_sha256"),
        "admission_record_sha256": (plan_doc or {}).get("admission_record_sha256"),
        "created_utc": utc_now(),
    }
    document["refusal_sha256"] = sha256_bytes(canonical_json(document).encode("utf-8"))
    return document


def write_refusal(out: Path, exc: Refusal, plan_doc: dict[str, Any] | None,
                  benchmark_id: str = "") -> Path:
    target = out / "refusal.json"
    if target.exists():
        return target
    document = refusal_document(exc, plan_doc, benchmark_id)
    atomic_write_json(target, document)
    return target


def comparison_input(resolved: ResolvedSpec, out: Path, arm_results: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema": SCHEMA_COMPARISON_INPUT,
        "reference": str(resolved.reference),
        "reference_sha256": sha256_file(resolved.reference),
        "arms": [
            {
                "name": arm["name"],
                "dense": arm_results[arm["name"]]["dense"]["path"],
                "dense_tree_sha256": arm_results[arm["name"]]["dense"]["tree_sha256"],
                "dense_artifact": arm["dense_artifact"],
                "dense_artifact_sha256": arm_results[arm["name"]]["dense"]["artifact_sha256"],
            }
            for arm in resolved.spec["arms"]
        ],
    }


def validate_comparison(path: Path, resolved: ResolvedSpec, reference: dict[str, Any]) -> dict[str, Any]:
    document = load_json(path, "comparison_invalid", "comparison result")
    if not isinstance(document, dict) or document.get("schema") != SCHEMA_COMPARISON:
        raise Refusal("comparison_invalid", f"comparison schema must be {SCHEMA_COMPARISON!r}")
    if document.get("reference_sha256") != reference["reference_sha256"]:
        raise Refusal("comparison_invalid", "comparison does not name the frozen reference")
    reported = document.get("arms")
    if not isinstance(reported, list) or sorted(item.get("name") for item in reported if isinstance(item, dict)) != \
            sorted(arm["name"] for arm in resolved.spec["arms"]):
        raise Refusal("comparison_invalid", "comparison arms do not match the frozen arms")
    gate = document.get("gate")
    if isinstance(gate, dict) and gate.get("decision") == "refuse":
        raise Refusal(
            "surface_gate_failed",
            "the independent physical-truth gate refused the run",
            phase="compare",
            reasons=gate.get("reasons"),
            gate=gate,
        )
    return document


def run(spec_path: Path, lock_path: Path, out_dir: Path, registry_path: Path,
        dry_run: bool = False, claim_store: Path = DEFAULT_CLAIM_STORE) -> dict[str, Any]:
    out = out_dir.resolve()
    if (out / "run_state.json").exists():
        raise Refusal("already_started", "this run root has already been used; one-shot only",
                      phase="replay", state=str(out / "run_state.json"))
    resolved, registry, lock = verify_lock(spec_path, lock_path, registry_path)
    if effective_mode(lock["canonical"]) == "real":
        check_real_claim_store(claim_store)
        raise Refusal(
            "real_execution_plan_only",
            "real execution is plan-only in this release; use the plan command. No real CPU "
            "adapter contract is bound and no dense/compare child is started",
            phase="policy",
        )
    plan_doc = plan(spec_path, lock_path, out_dir, registry_path, claim_store=claim_store)
    if dry_run:
        dry = {
            "schema": "arcmesh-benchmark-dry-run-v1",
            "decision": "dry_run",
            "benchmark_id": plan_doc["benchmark_id"],
            "plan_sha256": plan_doc["plan_sha256"],
            "phases": plan_doc["phases"],
            "commands": plan_doc["commands"],
            "created_utc": utc_now(),
        }
        atomic_write_json(out / "dry-run.json", dry)
        return dry
    for name in ("arms", "logs", "evaluation"):
        candidate = out / name
        if candidate.exists() and any(candidate.iterdir()):
            raise Refusal("unexpected_artifacts", f"run root already contains {name}/; refusing to reuse",
                          path=str(candidate))
    resolved, registry, lock = verify_lock(spec_path, lock_path, registry_path)
    reference = load_reference_for_run(resolved, lock)
    try:
        claim_record, claim_file = claim_attempt(
            claim_store, lock["canonical"], plan_doc, out, resolved.spec["mode"])
    except Refusal as exc:
        write_refusal(out, exc, plan_doc, plan_doc.get("benchmark_id", ""))
        raise
    attempt = claim_info(claim_record, claim_file)
    try:
        atomic_write_json(out / "attempt-claim.json", claim_record)
    except OSError:
        # The authoritative claim is already durable in the store; the run-root
        # copy is only a convenience.
        pass
    write_state(out, "started", "align", plan_doc, claim=attempt)
    commands = render_all_commands(resolved, out)
    arm_results: dict[str, Any] = {}
    timeout = resolved.spec.get("limits", {}).get("timeout_seconds", 900)
    try:
        for arm in resolved.spec["arms"]:
            name = arm["name"]
            context = build_contexts(resolved, out)[1][name]
            align_dir = Path(context["align"])
            if align_dir.exists():
                raise Refusal("preexisting_artifact", f"align output already exists for {name}",
                              phase=f"align:{name}", path=str(align_dir))
            must_create = not arm.get("align_output_must_not_exist", False)
            if must_create:
                align_dir.mkdir(parents=True)
            align_command = commands["arms"][name]["align"]
            align_receipt = run_command(align_command, resolved, out / "logs" / f"align-{name}.log",
                                        timeout, f"align:{name}")
            if not align_dir.is_dir():
                raise StageFailure("align_artifact_missing",
                                   f"align output was not created: {align_dir}", f"align:{name}",
                                   log=align_receipt["log"])
            align_tree = tree_identity(align_dir, resolved.spec_dir)
            receipt_path = align_dir / arm["align_receipt"]
            if not receipt_path.is_file():
                raise StageFailure("align_receipt_missing",
                                   f"align receipt is missing: {receipt_path}", f"align:{name}",
                                   log=align_receipt["log"])
            receipt_sha = sha256_file(receipt_path)
            arm_results[name] = {
                "align": {
                    "receipt": align_receipt,
                    "is_receipt_sha256": receipt_sha,
                    "tree_sha256": align_tree["tree_sha256"],
                    "file_count": align_tree["file_count"],
                    "total_bytes": align_tree["total_bytes"],
                    "path": str(align_dir),
                },
                "device": arm["device"],
            }
        camera_results: dict[str, Any] = {}
        camera_failures: list[tuple[str, Refusal]] = []
        for arm in resolved.spec["arms"]:
            name = arm["name"]
            context = build_contexts(resolved, out)[1][name]
            align_dir = Path(context["align"])
            write_state(out, "started", f"camera:{name}", plan_doc, claim=attempt)
            report_path = Path(context["camera_report"])
            camera_command = commands["arms"][name]["camera"]
            if camera_command is not None:
                camera_receipt = run_command(camera_command, resolved,
                                             out / "logs" / f"camera-{name}.log",
                                             timeout, f"camera:{name}")
                arm_results[name]["camera_command"] = camera_receipt
            elif not report_path.is_file():
                candidate = align_dir / "camera-report.json"
                if candidate.is_file():
                    report_path = candidate
                else:
                    raise StageFailure("camera_report_missing",
                                       f"no camera evaluator ran and no report exists for {name}",
                                       f"camera:{name}")
            try:
                camera = validate_camera_report(report_path, arm, align_dir, resolved, reference, lock)
            except Refusal as exc:
                summary = dict(exc.details)
                summary.pop("camera_results", None)
                summary.pop("failed_arms", None)
                camera_results[name] = {
                    "ok": False,
                    "code": exc.code,
                    "reason": exc.reason,
                    "phase": exc.phase,
                    "details": summary,
                    "report": str(report_path),
                    "report_sha256": sha256_file(report_path) if report_path.is_file() else None,
                }
                camera_failures.append((name, exc))
            else:
                camera_results[name] = {
                    "ok": True,
                    "report": str(report_path),
                    "report_sha256": camera["report_sha256"],
                    "metrics": camera["metrics"],
                    "gates": camera["gates"],
                }
                arm_results[name]["camera"] = camera
        if camera_failures:
            first_name, first_exception = camera_failures[0]
            first_exception.details["failed_arms"] = [name for name, _ in camera_failures]
            first_exception.details["camera_results"] = camera_results
            raise first_exception
        # Independent pre-dense revalidation: the lock and the qualified align
        # trees must be identical to what the camera reports were checked
        # against.  No dense child starts if anything changed after the checks.
        try:
            verify_lock(spec_path, lock_path, registry_path)
        except Refusal as exc:
            if exc.phase == "preflight":
                exc.phase = "camera_pre_dense"
            raise
        except AdmissionRefusal as exc:
            raise Refusal(exc.code, exc.reason, phase="camera_pre_dense",
                          details=exc.details) from exc
        for arm in resolved.spec["arms"]:
            name = arm["name"]
            context = build_contexts(resolved, out)[1][name]
            align_dir = Path(context["align"])
            align_tree = tree_identity(align_dir, resolved.spec_dir)
            if align_tree["tree_sha256"] != arm_results[name]["align"]["tree_sha256"]:
                raise Refusal(
                    "align_changed_after_camera",
                    f"align output changed after camera admission for {name}",
                    phase="camera_pre_dense", arm=name,
                    expected=arm_results[name]["align"]["tree_sha256"],
                    actual=align_tree["tree_sha256"],
                )
            camera = arm_results[name]["camera"]
            report_path = Path(camera["report"])
            if sha256_file(report_path) != camera["report_sha256"]:
                raise Refusal(
                    "camera_report_changed_after_camera",
                    f"camera report changed after camera admission for {name}",
                    phase="camera_pre_dense", arm=name,
                )
            validate_camera_report(report_path, arm, align_dir, resolved, reference, lock)
        for arm in resolved.spec["arms"]:
            name = arm["name"]
            context = build_contexts(resolved, out)[1][name]
            dense_dir = Path(context["dense"])
            if dense_dir.exists():
                raise Refusal("preexisting_artifact", f"dense output already exists for {name}",
                              phase=f"dense:{name}", path=str(dense_dir))
            dense_command = commands["arms"][name]["dense"]
            if arm.get("dense_gate_receipt"):
                gate_path = Path(context["dense_gate_receipt"])
                gate_doc = dense_gate_document(
                    resolved, lock, reference, plan_doc, attempt, arm_results, arm,
                    dense_dir, dense_command, spec_path, lock_path, out)
                write_exclusive_json(gate_path, gate_doc)
                arm_results[name]["dense_gate"] = {
                    "path": str(gate_path),
                    "sha256": sha256_file(gate_path),
                    "gate_sha256": gate_doc["gate_sha256"],
                }
            dense_dir.mkdir(parents=True)
            dense_receipt = run_command(dense_command, resolved, out / "logs" / f"dense-{name}.log",
                                        timeout, f"dense:{name}")
            dense_tree = tree_identity(dense_dir, resolved.spec_dir)
            artifact_path = dense_dir / arm["dense_artifact"]
            if not artifact_path.is_file():
                raise StageFailure("dense_artifact_missing",
                                   f"dense artifact is missing: {artifact_path}", f"dense:{name}",
                                   log=dense_receipt["log"])
            arm_results[name]["dense"] = {
                "receipt": dense_receipt,
                "tree_sha256": dense_tree["tree_sha256"],
                "file_count": dense_tree["file_count"],
                "total_bytes": dense_tree["total_bytes"],
                "artifact_sha256": sha256_file(artifact_path),
                "path": str(dense_dir),
            }
            write_state(out, "started", f"dense:{name}", plan_doc, claim=attempt)
        eval_dir = out / "evaluation"
        eval_dir.mkdir(parents=True)
        comparison_input_path = eval_dir / "comparison-input.json"
        input_doc = comparison_input(resolved, out, arm_results)
        atomic_write_json(comparison_input_path, input_doc)
        comparison_command = commands["comparison"]
        comparison_receipt = run_command(comparison_command, resolved,
                                         out / "logs" / "compare.log", timeout, "compare")
        comparison_path = eval_dir / resolved.spec["comparison"]["artifact"]
        if not comparison_path.is_file():
            raise StageFailure("comparison_missing", f"comparison result is missing: {comparison_path}",
                               "compare", log=comparison_receipt["log"])
        comparison = validate_comparison(comparison_path, resolved, reference)
        try:
            verify_lock(spec_path, lock_path, registry_path)
        except Refusal as exc:
            if exc.phase == "preflight":
                exc.phase = "postcheck"
            raise
        result = {
            "schema": SCHEMA_RESULT,
            "decision": "complete",
            "benchmark_id": plan_doc["benchmark_id"],
            "canonical": plan_doc["canonical"],
            "spec_sha256": plan_doc["spec_sha256"],
            "lock_sha256": plan_doc["lock_sha256"],
            "admission_record_sha256": plan_doc["admission_record_sha256"],
            "reference": plan_doc["reference"],
            "arms": arm_results,
            "comparison": {
                "receipt": comparison_receipt,
                "path": str(comparison_path),
                "sha256": sha256_file(comparison_path),
                "document": comparison,
            },
            "created_utc": utc_now(),
        }
        result["attempt"] = attempt
        atomic_write_json(out / "result.json", result)
        write_state(out, "completed", "complete", plan_doc, claim=attempt)
        return result
    except Refusal as exc:
        exc.details.setdefault("attempt", attempt)
        if arm_results:
            exc.details.setdefault(
                "preserved",
                {
                    name: {
                        "align": arm_results[name]["align"]["path"],
                        "align_tree_sha256": arm_results[name]["align"]["tree_sha256"],
                    }
                    for name in arm_results
                },
            )
        write_refusal(out, exc, plan_doc, plan_doc.get("benchmark_id", ""))
        write_state(out, "refused", exc.phase, plan_doc, exc.code, exc.reason, claim=attempt)
        raise
    except AdmissionRefusal as exc:
        converted = Refusal(exc.code, exc.reason, phase="postcheck", details=exc.details)
        converted.details.setdefault("attempt", attempt)
        write_refusal(out, converted, plan_doc, plan_doc.get("benchmark_id", ""))
        write_state(out, "refused", converted.phase, plan_doc, converted.code, converted.reason, claim=attempt)
        raise converted
    except StageFailure as exc:
        exc.details.setdefault("attempt", attempt)
        write_failure(out, exc, plan_doc)
        write_state(out, "failed", exc.phase, plan_doc, exc.code, exc.reason, claim=attempt)
        raise
    except OSError as exc:
        failure = StageFailure("stage_io", f"I/O failure while running the workflow: {exc}", "run")
        failure.details.setdefault("attempt", attempt)
        write_failure(out, failure, plan_doc)
        write_state(out, "failed", failure.phase, plan_doc, failure.code, failure.reason, claim=attempt)
        raise failure from exc


def verify(spec_path: Path, lock_path: Path, out_dir: Path, registry_path: Path,
           claim_store: Path = DEFAULT_CLAIM_STORE) -> dict[str, Any]:
    resolved, registry, lock = verify_lock(spec_path, lock_path, registry_path)
    out = out_dir.resolve()
    state_path = out / "run_state.json"
    if not state_path.is_file():
        raise Refusal("not_started", "run root has no run_state.json", path=str(out))
    state = load_json(state_path, "state_invalid", "run state")
    if not isinstance(state, dict) or state.get("schema") != SCHEMA_STATE:
        raise Refusal("state_invalid", f"run state schema must be {SCHEMA_STATE!r}")
    verify_seal(state, "state_sha256", "state_tampered")
    if state.get("lock_sha256") != lock.get("lock_sha256") or state.get("spec_sha256") != lock.get("spec_sha256"):
        raise Refusal("state_mismatch", "run state does not belong to this frozen spec")
    attempt = state.get("attempt")
    if not isinstance(attempt, dict) or not isinstance(attempt.get("key"), str):
        raise Refusal("attempt_missing", "run state has no attempt claim")
    store = check_claim_store(claim_store)
    attempt_file = claim_path(store, attempt["key"])
    record = load_claim(attempt_file)
    if record.get("claim_key") != attempt["key"]:
        raise Refusal("attempt_claim_mismatch", "attempt claim key does not match the run state")
    if record.get("claim_sha256") != attempt.get("record_sha256"):
        raise Refusal("attempt_claim_mismatch", "attempt claim record hash changed")
    if sha256_file(attempt_file) != attempt.get("file_sha256"):
        raise Refusal("attempt_claim_mismatch", "attempt claim file hash changed")
    if record.get("spec_sha256") != state.get("spec_sha256") or \
            record.get("lock_sha256") != state.get("lock_sha256"):
        raise Refusal("attempt_claim_mismatch", "attempt claim does not belong to this frozen spec")
    if record.get("out") != str(out):
        raise Refusal("attempt_claim_mismatch", "attempt claim names a different run root")
    canonical = record.get("canonical") or {}
    if canonical.get("dataset") != lock["canonical"]["dataset"] or \
            canonical.get("scene") != lock["canonical"]["scene"]:
        raise Refusal("attempt_claim_mismatch", "attempt claim names a different dataset/scene")
    admission_path = out / "admission.json"
    verified_admission = verify_record(admission_path, registry_path,
                                       expected_dataset=resolved.spec["dataset"],
                                       expected_scene=resolved.spec["scene"], requested_bytes=0)
    if state.get("admission_record_sha256") != verified_admission["record"]["record_sha256"]:
        raise Refusal("admission_changed", "the admission record changed after the run")
    plan_path = out / "plan.json"
    if not plan_path.is_file():
        raise Refusal("plan_missing", "run root has no plan.json")
    plan_doc = load_json(plan_path, "plan_invalid", "run plan")
    verify_seal(plan_doc, "plan_sha256", "plan_tampered")
    if plan_doc.get("lock_sha256") != lock.get("lock_sha256") or \
            plan_doc.get("spec_sha256") != lock.get("spec_sha256"):
        raise Refusal("plan_mismatch", "plan does not belong to this frozen spec")
    if plan_doc.get("admission_record_sha256") != verified_admission["record"]["record_sha256"]:
        raise Refusal("plan_mismatch", "plan admission record changed")
    status = state.get("status")
    if status == "completed":
        result_path = out / "result.json"
        if not result_path.is_file():
            raise Refusal("result_missing", "completed run has no result.json")
        result = load_json(result_path, "result_invalid", "run result")
        if result.get("schema") != SCHEMA_RESULT or result.get("lock_sha256") != lock.get("lock_sha256") or \
                result.get("spec_sha256") != lock.get("spec_sha256"):
            raise Refusal("result_invalid", "result does not belong to this frozen spec")
        reference = load_reference_for_run(resolved, lock)
        for arm in resolved.spec["arms"]:
            name = arm["name"]
            arm_result = (result.get("arms") or {}).get(name)
            if not isinstance(arm_result, dict):
                raise Refusal("artifact_missing", f"result has no arm {name!r}")
            align_dir = out / "arms" / name / "align"
            align_tree = tree_identity(align_dir, resolved.spec_dir)
            if align_tree["tree_sha256"] != arm_result["align"]["tree_sha256"]:
                raise Refusal("artifact_changed", f"align tree changed for {name}",
                              path=str(align_dir))
            receipt = align_dir / arm["align_receipt"]
            if sha256_file(receipt) != arm_result["align"]["is_receipt_sha256"]:
                raise Refusal("artifact_changed", f"align receipt changed for {name}", path=str(receipt))
            report_path = Path(arm_result["camera"]["report"])
            if not path_within(report_path, out):
                raise Refusal("artifact_outside_run", "camera report path escapes the run root",
                              path=str(report_path))
            if sha256_file(report_path) != arm_result["camera"]["report_sha256"]:
                raise Refusal("artifact_changed", f"camera report changed for {name}", path=str(report_path))
            validate_camera_report(report_path, arm, align_dir, resolved, reference, lock)
            dense_dir = out / "arms" / name / "dense"
            dense_tree = tree_identity(dense_dir, resolved.spec_dir)
            if dense_tree["tree_sha256"] != arm_result["dense"]["tree_sha256"]:
                raise Refusal("artifact_changed", f"dense tree changed for {name}", path=str(dense_dir))
            artifact = dense_dir / arm["dense_artifact"]
            if sha256_file(artifact) != arm_result["dense"]["artifact_sha256"]:
                raise Refusal("artifact_changed", f"dense artifact changed for {name}", path=str(artifact))
            gate_info = arm_result.get("dense_gate")
            if gate_info is not None:
                gate_path = Path(gate_info["path"])
                if not path_within(gate_path, out):
                    raise Refusal("artifact_outside_run", "dense gate path escapes the run root",
                                  path=str(gate_path))
                if sha256_file(gate_path) != gate_info["sha256"]:
                    raise Refusal("artifact_changed", f"dense gate changed for {name}",
                                  path=str(gate_path))
                gate_doc = load_json(gate_path, "dense_gate_invalid", "dense gate")
                verify_seal(gate_doc, "gate_sha256", "dense_gate_tampered")
                if gate_doc.get("target", {}).get("arm") != name:
                    raise Refusal("dense_gate_mismatch", "dense gate target arm differs",
                                  arm=name)
        comparison_path = Path(result["comparison"]["path"])
        if not path_within(comparison_path, out):
            raise Refusal("artifact_outside_run", "comparison path escapes the run root",
                          path=str(comparison_path))
        if sha256_file(comparison_path) != result["comparison"]["sha256"]:
            raise Refusal("artifact_changed", "comparison result changed", path=str(comparison_path))
        validate_comparison(comparison_path, resolved, reference)
        return {
            "schema": "arcmesh-benchmark-verify-v1",
            "verified": True,
            "status": "completed",
            "benchmark_id": lock["benchmark_id"],
            "lock_sha256": lock["lock_sha256"],
            "arms_checked": [arm["name"] for arm in resolved.spec["arms"]],
            "artifacts_checked": "align tree, receipt, camera report, dense tree, dense artifact, comparison",
            "created_utc": utc_now(),
        }
    if status == "refused":
        refusal_path = out / "refusal.json"
        if not refusal_path.is_file():
            raise Refusal("refusal_missing", "refused run has no refusal.json")
        refusal = load_json(refusal_path, "refusal_invalid", "refusal record")
        verify_seal(refusal, "refusal_sha256", "refusal_tampered")
        if refusal.get("lock_sha256") != lock.get("lock_sha256"):
            raise Refusal("refusal_invalid", "refusal does not belong to this frozen spec")
        if refusal.get("code") != state.get("code") or refusal.get("phase") != state.get("phase"):
            raise Refusal("refusal_invalid", "refusal and run state disagree")
        for arm in resolved.spec["arms"]:
            dense_dir = out / "arms" / arm["name"] / "dense"
            if dense_dir.exists() and refusal.get("phase") not in (
                    "compare", "postcheck") and not str(refusal.get("phase", "")).startswith("dense:"):
                raise Refusal("refusal_invariant", "a refused run contains a dense output",
                              arm=arm["name"])
        return {
            "schema": "arcmesh-benchmark-verify-v1",
            "verified": True,
            "status": "refused",
            "code": refusal.get("code"),
            "phase": refusal.get("phase"),
            "reason": refusal.get("reason"),
            "created_utc": utc_now(),
        }
    if status == "failed":
        failure_path = out / "failure.json"
        if not failure_path.is_file():
            raise Refusal("failure_missing", "failed run has no failure.json")
        failure = load_json(failure_path, "failure_invalid", "failure record")
        verify_seal(failure, "failure_sha256", "failure_tampered")
        return {
            "schema": "arcmesh-benchmark-verify-v1",
            "verified": True,
            "status": "failed",
            "code": failure.get("code"),
            "phase": failure.get("phase"),
            "reason": failure.get("reason"),
            "created_utc": utc_now(),
        }
    raise Refusal("state_invalid", f"unknown run state {status!r}")


def refusal_payload(exc: Refusal, benchmark_id: str = "") -> dict[str, Any]:
    return refusal_document(exc, None, benchmark_id)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def registry_option(target: argparse.ArgumentParser) -> None:
        target.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY,
                            help="admission registry (defaults to tools/benchmark_registry.json)")

    def claim_option(target: argparse.ArgumentParser) -> None:
        target.add_argument("--claim-store", type=Path, default=DEFAULT_CLAIM_STORE,
                            help="authoritative attempt-claim store (defaults to "
                                 "D:/ARCMesh/W2-reconstruction/benchmark-attempts)")

    freeze_parser = sub.add_parser("freeze", help="seal the frozen spec/input/tool identities")
    freeze_parser.add_argument("--spec", type=Path, required=True)
    freeze_parser.add_argument("--lock", type=Path, required=True)
    registry_option(freeze_parser)
    plan_parser = sub.add_parser("plan", help="validate admission and write a run plan; no stage runs")
    plan_parser.add_argument("--spec", type=Path, required=True)
    plan_parser.add_argument("--lock", type=Path, required=True)
    plan_parser.add_argument("--out", type=Path, required=True)
    registry_option(plan_parser)
    claim_option(plan_parser)
    run_parser = sub.add_parser("run", help="run align, camera admission, dense and comparison once")
    run_parser.add_argument("--spec", type=Path, required=True)
    run_parser.add_argument("--lock", type=Path, required=True)
    run_parser.add_argument("--out", type=Path, required=True)
    run_parser.add_argument("--dry-run", action="store_true")
    registry_option(run_parser)
    claim_option(run_parser)
    verify_parser = sub.add_parser("verify", help="re-verify a completed/refused run and its hashes")
    verify_parser.add_argument("--spec", type=Path, required=True)
    verify_parser.add_argument("--lock", type=Path, required=True)
    verify_parser.add_argument("--out", type=Path, required=True)
    registry_option(verify_parser)
    claim_option(verify_parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    registry = args.registry.resolve()
    claim_store = getattr(args, "claim_store", DEFAULT_CLAIM_STORE)
    out = getattr(args, "out", None)
    try:
        if args.command == "freeze":
            result = freeze(args.spec, args.lock, registry)
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0
        if args.command == "plan":
            result = plan(args.spec, args.lock, args.out, registry, claim_store=claim_store)
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0
        if args.command == "run":
            result = run(args.spec, args.lock, args.out, registry, dry_run=args.dry_run,
                         claim_store=claim_store)
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0
        if args.command == "verify":
            result = verify(args.spec, args.lock, args.out, registry, claim_store=claim_store)
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0
    except Refusal as exc:
        persisted = None
        if out is not None and args.command in ("plan", "run") and \
                exc.code not in ("already_started", "output_contains_refusal", "output_not_empty"):
            try:
                target = write_refusal(out.resolve(), exc, None, "")
                persisted = json.loads(target.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
        print(json.dumps(persisted or refusal_payload(exc), indent=2, sort_keys=True))
        return 2
    except AdmissionRefusal as exc:
        converted = Refusal(exc.code, exc.reason, phase="eligibility", details=exc.details)
        persisted = None
        if out is not None and args.command in ("plan", "run"):
            try:
                target = write_refusal(out.resolve(), converted, None, "")
                persisted = json.loads(target.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
        print(json.dumps(persisted or refusal_payload(converted), indent=2, sort_keys=True))
        return 2
    except StageFailure as exc:
        if out is not None:
            print(json.dumps(failure_document(exc, {}), indent=2, sort_keys=True))
        else:
            print(json.dumps({"decision": "fail", "code": exc.code, "reason": exc.reason}, indent=2))
        return 1
    parser.error("unknown command")
    return 2


if __name__ == "__main__":
    sys.exit(main())
