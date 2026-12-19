#!/usr/bin/env python3
"""Reusable successor path for a future admitted measured capture.

The historical ``real_benchmark_release.py`` path stays as it is: its old
schemas are read-only evidence and must not be reinterpreted.  This module is a
new, separate intake path.  It accepts one sealed intake bundle that declares:

* the registry-eligible canonical dataset/scene identity and admission record;
* an exact, frozen, deterministic RGB frame list with per-image hashes and a
  24..64 view bound;
* immutable profile, runner and parser hashes;
* an inference root containing only the shared RGB frames, frame list and align
  config, and an evaluation-only camera reference plus full-truth mesh;
* the frozen camera gates and the frozen F@5 / recall >= 0.95 / p90 <= 10 mm
  surface gates;
* the pinned supervisor lease, receipt schema and timeout.

Preparation, preflight and dry-run never start a child or create an attempt
claim.  A run needs a separate one-shot enablement bound to the reviewed intake
hash.  The existing verified Windows Job adapter and the existing release
runner are reused; this file adds the intake-bound identity, split and refusal
rules rather than another execution engine.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import uuid
from pathlib import Path
from typing import Any

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import benchmark_profile as profiles  # noqa: E402
import benchmark_workflow as workflow  # noqa: E402
import camera_report as camera_eval  # noqa: E402
import capture_screen as screen  # noqa: E402
import dataset_admission as admission  # noqa: E402
import real_benchmark_release as release  # noqa: E402
import release_subset as subset  # noqa: E402
from artifact_identity import tree_digest  # noqa: E402

SCHEMA_INTAKE = "arcmesh-next-capture-intake-v1"
SCHEMA_PLAN = "arcmesh-next-capture-plan-v1"
SCHEMA_LOCK = "arcmesh-next-capture-lock-v1"
SCHEMA_GATE = "arcmesh-next-capture-gate-v1"
SCHEMA_PREFLIGHT = "arcmesh-next-capture-preflight-v1"
SCHEMA_DRY_RUN = "arcmesh-next-capture-dry-run-v1"
SCHEMA_ENABLEMENT = "arcmesh-next-capture-enablement-v1"
SCHEMA_RESULT = "arcmesh-next-capture-result-v1"
SCHEMA_VERIFY = "arcmesh-next-capture-verify-v1"
SCHEMA_BUNDLE_CHECK = "arcmesh-next-capture-bundle-check-v1"
SCHEMA_SCREEN_POLICY = "arcmesh-capture-screen-policy-v1"
SCHEMA_SCREEN_POLICY_V2 = "arcmesh-capture-screen-policy-v2"
SCHEMA_SCREEN_EVIDENCE = "arcmesh-capture-screen-evidence-v1"
SCREEN_TOOL = TOOLS / "capture_screen.py"
TOOL_VERSION = "1.1.0"

MIN_FRAMES = 24
MAX_FRAMES = 64
FORBIDDEN_CONFIG_KEYS = {"reference", "truth", "masks", "calibration", "cameras",
                         "evaluation"}
FROZEN_CAMERA_GATES = {
    "center_rms_mm_max": 5.0,
    "focal_error_pct_max": 10.0,
    "principal_point_error_px_max": 80.0,
    "rotation_p90_deg_max": 2.0,
}
CANONICAL_LEASE = "Global\\ARCMeshW4MonitoredJobLease"
APPROVED_RECEIPT_SCHEMA = "arcmesh-supervisor-launch-v1"
GPU_WORKER_SECONDS = 1800
MAX_GPU_OUTER_SECONDS = 2160
REQUIRED_RECEIPT_PHASES = ["idle", "load", "recovery"]
REQUIRED_RECEIPT_LANES = ["ui", "graphics"]
CAPTURE_REQUIRED_TOOLS = (
    "supervisor", "monitor_script", "native_cli", "desktop_probe",
    "camera_report", "benchmark_compare", "surface_score", "validate_glb",
    "blender", "opencv_runtime", "oneapi_sycl", "oneapi_svml", "oneapi_libmmd",
)
REHEARSAL_REQUIRED_TOOLS = (
    "supervisor", "monitor_script", "native_cli", "camera_report",
    "benchmark_compare", "surface_score", "validate_glb", "blender",
)
APPROVED_CAPTURE_BASENAMES = {
    "supervisor": "arcmesh_supervisor_launch.exe",
    "monitor_script": "run_desktop_probe.ps1",
    "native_cli": "arcmesh.exe",
    "desktop_probe": "arcmesh_desktop_probe.exe",
}
FORBIDDEN_CPU_CALIBRATION_OPTIONS = {
    "--camera-params",
    "--imagereader.camera-params",
    "--focal",
    "--focal-length",
    "--focal-px",
    "--focal-length-px",
    "--fx",
    "--fy",
    "--principal",
    "--principal-point",
    "--principal-point-px",
    "--cx",
    "--cy",
    "--intrinsics",
    "--intrinsic",
    "--calibration",
    "--calibration-file",
    "--camera-calibration",
    "--default-focal-length",
    "--default-focal-px",
    "--init-focal",
    "--init-focal-length",
    "--prior-focal",
    "--prior-focal-length",
    "--fix-intrinsics",
    "--fix-focal",
    "--fix-principal",
    "--fix-focal-length",
    "--use-calibration",
    "--reference",
    "--truth",
    "--masks",
    "--reference-cameras",
    "--camera-reference",
}
DEFAULT_REGISTRY = workflow.DEFAULT_REGISTRY
DEFAULT_CLAIM_STORE = workflow.DEFAULT_CLAIM_STORE


def _refuse(code: str, reason: str, phase: str = "preflight", **details: Any):
    raise release.ReleaseRefusal(code, reason, phase=phase, **details)


def _sha_text(value: Any) -> str:
    return subset.sha256_bytes(subset.canonical_json(value).encode("utf-8"))


def _load_json(path: Path, code: str, what: str) -> Any:
    return subset.load_json(path, code, what)


def _write_json(path: Path, value: Any, *, exclusive: bool = False) -> None:
    subset.atomic_write_json(path, value, exclusive=exclusive)


def _seal(document: dict[str, Any], field: str) -> dict[str, Any]:
    return subset.seal(document, field)


def _verify_seal(document: dict[str, Any], field: str, code: str) -> None:
    subset.verify_seal(document, field, code)


def _require_file(path: Path, code: str, what: str) -> None:
    if not path.is_file():
        _refuse(code, f"{what} is missing", path=str(path))


def _require_hash(path: Path, expected: Any, code: str, what: str) -> str:
    _require_file(path, code, what)
    actual = subset.sha256_file(path)
    if not isinstance(expected, str) or len(expected) != 64 or actual != expected:
        _refuse(code, f"{what} hash does not match the sealed intake",
                path=str(path), expected=expected, actual=actual)
    return actual


def _relative(root: Path, value: Any, code: str, what: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        _refuse(code, f"{what} must be a non-empty relative path")
    candidate = Path(value)
    if candidate.is_absolute() or ".." in candidate.parts:
        _refuse(code, f"{what} must be a safe relative path", value=value)
    resolved = (root / candidate).resolve()
    root_resolved = root.resolve()
    if resolved != root_resolved and root_resolved not in resolved.parents:
        _refuse(code, f"{what} escapes the intake root", value=value)
    return resolved


def _absolute_or_relative(root: Path, value: Any, code: str, what: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        _refuse(code, f"{what} must be a non-empty path")
    candidate = Path(value)
    return candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()


def _simple_name(value: Any, code: str, what: str) -> str:
    if not isinstance(value, str) or not value or Path(value).name != value or \
            value in (".", ".."):
        _refuse(code, f"{what} must be a single file name", value=value)
    return value


def _frame_name(value: Any, code: str, what: str) -> str:
    if not isinstance(value, str) or not value or Path(value).name != value or \
            value in (".", "..") or "\\" in value or "/" in value:
        _refuse(code, f"{what} must be a single frame name", value=value)
    return value


def _link_check(path: Path, code: str, what: str) -> None:
    if workflow.is_link(path):
        _refuse(code, f"{what} must not be a symlink or junction", path=str(path))


def _same_path(left: Path, right: Path) -> bool:
    return os.path.normcase(str(left.resolve())) == os.path.normcase(str(right.resolve()))


def _command_contains_path(command: list[str], expected: str) -> bool:
    target = Path(expected).resolve()
    for item in command:
        try:
            if Path(item).resolve() == target:
                return True
        except (OSError, ValueError):
            continue
    return False


def _option_name(argument: str) -> str:
    name = str(argument).split("=", 1)[0].casefold().replace("_", "-")
    return name


def _validate_rgb_only_cpu_commands(base_plan: dict[str, Any], input_root: Path,
                                    evaluation_root: Path) -> dict[str, Any]:
    """Reject CPU stage argv that fixes calibration or reads evaluation data.

    Ordinary COLMAP choices such as ``--ImageReader.camera_model OPENCV`` and
    ``--ImageReader.single_camera 1`` are allowed: they select an auto-derived
    model, not fixed focal/principal values.
    """
    stages = {stage["name"]: stage for stage in base_plan.get("stages") or []}
    commands: list[list[str]] = []
    for stage_name in ("cpu_align", "cpu_dense"):
        for command in (stages.get(stage_name) or {}).get("commands") or []:
            commands.append([str(item) for item in command])
    evaluation_text = os.path.normcase(str(evaluation_root.resolve()))
    problems: list[dict[str, Any]] = []
    for command in commands:
        for argument in command:
            name = _option_name(argument)
            if name in FORBIDDEN_CPU_CALIBRATION_OPTIONS:
                problems.append({"reason": "calibration-fixing option",
                                 "argument": argument})
            text = os.path.normcase(str(argument))
            if evaluation_text and evaluation_text in text:
                problems.append({"reason": "evaluation path in CPU argv",
                                 "argument": argument})
    if problems:
        _refuse("rgb_calibration_option",
                "the CPU stage argv fixes calibration or reads evaluation data",
                phase="split", problems=problems)
    payload = {"clean": True, "input_root": str(input_root.resolve()),
               "evaluation_root": str(evaluation_root.resolve()),
               "commands": commands}
    payload["commands_sha256"] = _sha_text(commands)
    return payload


def _profile_launcher(profile: dict[str, Any], base: Path,
                      key: str) -> list[str] | None:
    block = profile.get("post_score") or {}
    if not isinstance(block, dict):
        _refuse("profile_invalid", "post_score must be an object", phase="profile")
    values = block.get(key)
    if values is None:
        return None
    if not isinstance(values, list) or not values or \
            not all(isinstance(item, str) and item for item in values):
        _refuse("profile_invalid", f"post_score.{key} must be a string array",
                phase="profile")
    context = {"python": sys.executable}
    for name in profile.get("tools") or {}:
        context[f"tool.{name}"] = str(profiles.tool_path(profile, base, name))
    try:
        return profiles.render_command(values, context, f"post_score.{key}")
    except profiles.Refusal as exc:
        raise release.ReleaseRefusal(exc.code, exc.reason, phase="profile",
                                     **exc.details) from exc


def _profile_native_args(profile: dict[str, Any], stage: str) -> list[str]:
    block = ((profile.get("stages") or {}).get(stage) or {})
    args = block.get("args")
    if not isinstance(args, list) or not args:
        _refuse("profile_invalid", f"stages.{stage}.args is missing", phase="profile")
    return [str(item) for item in args]


def _frozen_surface_gates(raw: Any, what: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        _refuse("surface_gates_changed", f"{what} surface gates are missing",
                phase="profile")
    frozen = dict(subset.FULL_TRUTH_GATES)
    for key in ("tau_mm", "native_recall_min", "native_accuracy_p90_max_mm"):
        if raw.get(key) != frozen.get(key):
            _refuse("surface_gates_changed",
                    f"{what} surface gate {key} is not the frozen value",
                    phase="profile", expected=frozen.get(key), actual=raw.get(key))
    label = str(raw.get("native_fscore_min") or "").casefold()
    if label not in {"reference_cpu_fscore", "reference f@5", "reference_f@5"}:
        _refuse("surface_gates_changed",
                f"{what} native_fscore_min does not reference the CPU F@5",
                phase="profile", actual=raw.get("native_fscore_min"))
    if raw.get("require_both_arms") is not True:
        _refuse("surface_gates_changed",
                f"{what} must require both arms", phase="profile",
                actual=raw.get("require_both_arms"))
    return frozen


def _surface_gates_from_profile(profile: dict[str, Any]) -> dict[str, Any]:
    raw = (profile.get("physical_scoring") or {}).get("gates")
    if not isinstance(raw, dict):
        _refuse("profile_invalid", "physical_scoring.gates is missing", phase="profile")
    return _frozen_surface_gates(raw, "profile")


def _verify_camera_gate_policy(profile: dict[str, Any], intake: dict[str, Any],
                               frame_count: int) -> dict[str, Any]:
    expected = dict(FROZEN_CAMERA_GATES)
    expected["registered_images_min"] = frame_count
    gates = (profile.get("camera_admission") or {}).get("gates")
    if not isinstance(gates, dict) or gates != expected:
        _refuse("camera_gate_policy_changed",
                "profile camera gates are not the fixed project policy",
                phase="profile", expected=expected, actual=gates)
    intake_gates = intake.get("camera_gates")
    if not isinstance(intake_gates, dict) or intake_gates != expected:
        _refuse("camera_gate_policy_changed",
                "intake camera gates are not the fixed project policy",
                phase="profile", expected=expected, actual=intake_gates)
    return expected


def _verify_supervisor_policy(profile: dict[str, Any], intake: dict[str, Any],
                              base: Path) -> dict[str, Any]:
    purpose = intake.get("purpose")
    tools = profile.get("tools") or {}
    required = CAPTURE_REQUIRED_TOOLS if purpose == "capture" else REHEARSAL_REQUIRED_TOOLS
    missing = [name for name in required if name not in tools]
    if missing:
        _refuse("required_tool_missing",
                "the profile does not pin every required execution tool",
                phase="profile", missing=missing)
    if purpose == "capture":
        for name, basename in APPROVED_CAPTURE_BASENAMES.items():
            path = profiles.tool_path(profile, base, name)
            if path.name.casefold() != basename.casefold():
                _refuse("approved_tool_name_mismatch",
                        f"{name} is not the approved executable/monitor name",
                        phase="profile", expected=basename, actual=path.name)
        native = profiles.tool_path(profile, base, "native_cli")
        desktop = profiles.tool_path(profile, base, "desktop_probe")
        if not _same_path(native.parent, desktop.parent):
            _refuse("approved_runtime_layout_mismatch",
                    "desktop probe is not beside the approved native CLI",
                    phase="profile", native=str(native), desktop=str(desktop))
        prefix = [Path(item).resolve() for item in
                  ((profile.get("runtime") or {}).get("path_prefix") or [])]
        opencv = profiles.tool_path(profile, base, "opencv_runtime")
        if not any(_same_path(opencv.parent, directory) for directory in prefix):
            _refuse("runtime_prefix_binding_mismatch",
                    "opencv_runtime is not under the declared runtime PATH prefix",
                    phase="profile", tool=str(opencv),
                    path_prefix=[str(item) for item in prefix])
        for name in ("oneapi_sycl", "oneapi_svml", "oneapi_libmmd"):
            tool = profiles.tool_path(profile, base, name)
            if "oneapi" not in {part.casefold() for part in tool.parts}:
                _refuse("runtime_prefix_binding_mismatch",
                        f"{name} is not under an approved oneAPI runtime tree",
                        phase="profile", tool=str(tool))
        if not prefix:
            _refuse("profile_runtime_missing",
                    "real capture must declare the runtime PATH prefix",
                    phase="profile")
    declared = intake.get("supervisor") or {}
    supervisor = profile.get("supervisor") or {}
    receipt = profile.get("receipt") or {}
    lease = declared.get("lease")
    if purpose == "capture":
        if lease != CANONICAL_LEASE or supervisor.get("lease") != CANONICAL_LEASE or \
                receipt.get("lease") != CANONICAL_LEASE:
            _refuse("lease_policy_mismatch",
                    "real capture must use the canonical monitored Job lease",
                    phase="profile", expected=CANONICAL_LEASE,
                    declared=lease, supervisor=supervisor.get("lease"),
                    receipt=receipt.get("lease"))
    else:
        if lease == CANONICAL_LEASE or supervisor.get("lease") == CANONICAL_LEASE or \
                receipt.get("lease") == CANONICAL_LEASE:
            _refuse("rehearsal_lease_masquerade",
                    "a rehearsal fixture may not use the canonical real capture lease",
                    phase="profile", lease=lease)
    if declared.get("receipt_schema") != APPROVED_RECEIPT_SCHEMA or \
            supervisor.get("receipt_schema") != APPROVED_RECEIPT_SCHEMA or \
            receipt.get("schema") != APPROVED_RECEIPT_SCHEMA:
        _refuse("supervisor_receipt_changed",
                "the supervisor receipt schema is not the approved schema",
                phase="profile", expected=APPROVED_RECEIPT_SCHEMA)
    if declared.get("timeout_seconds") != GPU_WORKER_SECONDS or \
            supervisor.get("timeout_seconds") != GPU_WORKER_SECONDS or \
            receipt.get("timeout_seconds") != GPU_WORKER_SECONDS:
        _refuse("gpu_timeout_policy_changed",
                "the native worker ceiling must remain 1800 seconds",
                phase="profile", expected=GPU_WORKER_SECONDS)
    timeouts = profile.get("timeouts") or {}
    if timeouts.get("native_worker_seconds") != GPU_WORKER_SECONDS:
        _refuse("gpu_timeout_policy_changed",
                "the sealed timeout hierarchy does not retain the 1800 s worker ceiling",
                phase="profile", expected=GPU_WORKER_SECONDS,
                actual=timeouts.get("native_worker_seconds"))
    outer = timeouts.get("native_outer_seconds")
    if isinstance(outer, bool) or not isinstance(outer, int) or \
            outer < GPU_WORKER_SECONDS or outer > MAX_GPU_OUTER_SECONDS:
        _refuse("gpu_timeout_policy_changed",
                "the native outer envelope is outside the approved ceiling",
                phase="profile", maximum=MAX_GPU_OUTER_SECONDS, actual=outer)
    if receipt.get("max_errors") != 0 or receipt.get("max_timeouts") != 0:
        _refuse("supervisor_health_policy_changed",
                "the receipt health contract must allow zero timeouts and zero errors",
                phase="profile", max_errors=receipt.get("max_errors"),
                max_timeouts=receipt.get("max_timeouts"))
    for field in ("require_assigned_before_resume", "require_owned_zero",
                  "require_benchmark_disabled"):
        if receipt.get(field) is not True:
            _refuse("supervisor_health_policy_changed",
                    f"the receipt contract must require {field}", phase="profile")
    if receipt.get("phases") != REQUIRED_RECEIPT_PHASES:
        _refuse("supervisor_health_policy_changed",
                "the receipt phases are not idle/load/recovery", phase="profile",
                expected=REQUIRED_RECEIPT_PHASES, actual=receipt.get("phases"))
    if receipt.get("lanes") != REQUIRED_RECEIPT_LANES:
        _refuse("supervisor_health_policy_changed",
                "the receipt lanes are not ui/graphics", phase="profile",
                expected=REQUIRED_RECEIPT_LANES, actual=receipt.get("lanes"))
    return {
        "purpose": purpose,
        "lease": lease,
        "receipt_schema": APPROVED_RECEIPT_SCHEMA,
        "timeout_seconds": GPU_WORKER_SECONDS,
        "required_tools": list(required),
    }


def _verify_used_tools(plan: dict[str, Any], profile: dict[str, Any],
                       base: Path) -> dict[str, Any]:
    supervisor = str(profiles.tool_path(profile, base, "supervisor"))
    monitor = str(profiles.tool_path(profile, base, "monitor_script"))
    native_cli = profiles.tool_path(profile, base, "native_cli")
    build_dir = str(native_cli.parent)
    commands = plan.get("commands") or {}
    for phase in ("native_align", "native_dense"):
        command = list(commands.get(phase) or [])
        if not _command_contains_path(command, supervisor):
            _refuse("used_tool_mismatch",
                    f"{phase} does not invoke the pinned supervisor", phase="dispatch",
                    expected=supervisor, command=command)
        if [Path(value).resolve() for value in
                release._option_values(command, "--monitor-script")] != \
                [Path(monitor).resolve()]:
            _refuse("used_tool_mismatch",
                    f"{phase} does not use the pinned monitor script", phase="dispatch",
                    expected=monitor,
                    actual=release._option_values(command, "--monitor-script"))
        if [Path(value).resolve() for value in
                release._option_values(command, "--build-dir")] != \
                [Path(build_dir).resolve()]:
            _refuse("used_tool_mismatch",
                    f"{phase} does not use the pinned native build directory",
                    phase="dispatch", expected=build_dir,
                    actual=release._option_values(command, "--build-dir"))
    cpu_executor = Path(release.CPU_EXECUTOR).resolve()
    profile_path = Path(plan["profile"]["path"]).resolve()
    for phase in ("cpu_align", "cpu_dense"):
        command = list(commands.get(phase) or [])
        if len(command) < 2 or Path(command[1]).resolve() != cpu_executor:
            _refuse("used_tool_mismatch",
                    f"{phase} does not invoke the pinned CPU stage executor",
                    phase="dispatch", expected=str(cpu_executor), command=command)
        if [Path(value).resolve() for value in
                release._option_values(command, "--profile")] != [profile_path]:
            _refuse("used_tool_mismatch",
                    f"{phase} does not read the sealed profile", phase="dispatch",
                    expected=str(profile_path),
                    actual=release._option_values(command, "--profile"))
    handoff = plan.get("post_score_handoff") or {}
    preserve = list(handoff.get("preserve_command") or [])
    tools = profile.get("tools") or {}
    preserve_tool = "native_preserve" if "native_preserve" in tools else "native_cli"
    preserve_path = str(profiles.tool_path(profile, base, preserve_tool))
    if not _command_contains_path(preserve, preserve_path):
        _refuse("used_tool_mismatch",
                "the post-score Preserve command does not use the pinned executable",
                phase="dispatch", expected=preserve_path, command=preserve)
    blender_path = str(profiles.tool_path(profile, base, "blender"))
    blender_command = list(handoff.get("blender_command") or [])
    if not _command_contains_path(blender_command, blender_path):
        _refuse("used_tool_mismatch",
                "the post-score Blender command does not use the pinned executable",
                phase="dispatch", expected=blender_path, command=blender_command)
    screen_policy = plan.get("capture_screen") or {}
    screen_tool = (screen_policy.get("tool") or {}) if isinstance(screen_policy, dict) else {}
    if screen_tool:
        if Path(str(screen_tool.get("path") or "")).resolve() != SCREEN_TOOL.resolve() or \
                screen_tool.get("sha256") != subset.sha256_file(SCREEN_TOOL):
            _refuse("used_tool_mismatch",
                    "the screen policy does not pin the current screen tool",
                    phase="preflight", expected=str(SCREEN_TOOL.resolve()),
                    actual=screen_tool)
    used = {
        "supervisor": supervisor,
        "monitor_script": monitor,
        "native_build_dir": build_dir,
        "cpu_executor": str(cpu_executor),
        "profile_path": str(profile_path),
        "preserve_tool": preserve_path,
        "blender_tool": blender_path,
    }
    if screen_tool:
        used["capture_screen"] = str(SCREEN_TOOL.resolve())
    return used


def capture_screen_policy(root: Path, purpose: str,
                          policy_version: str = "v1") -> dict[str, Any]:
    """Build the sealed refusal-only screen policy for this plan."""
    if policy_version not in ("v1", "v2"):
        _refuse("capture_screen_policy_changed",
                f"unknown screen policy version {policy_version!r}",
                phase="plan", policy_version=policy_version)
    gates = _expected_screen_gates(policy_version)
    bounds = _expected_screen_bounds(policy_version)
    policy = {
        "schema": (SCHEMA_SCREEN_POLICY_V2 if policy_version == "v2"
                   else SCHEMA_SCREEN_POLICY),
        "scope": screen.SCOPE,
        "purpose": purpose,
        "required": True,
        "tool": {
            "path": str(SCREEN_TOOL.resolve()),
            "sha256": subset.sha256_file(SCREEN_TOOL),
        },
        "report_path": "evidence/capture-screen.json",
        "budget_seconds": screen.DEFAULT_BUDGET_SECONDS,
        "margin_band": screen.MARGIN_BAND,
        "bounds": bounds,
        "gates": gates,
        "policy": "refusal_or_abstention_only",
        "no_gate_relaxation": True,
        "claim_accounting": {
            "phase": "preflight_before_claim",
            "claim_created_before_screen": False,
            "claim_created_by_screen": False,
            "in_release_order": False,
            "in_release_timeouts": False,
            "excluded_from_measured_claim_budget": True,
        },
        "note": "The screen runs in preflight before any attempt claim. A matchable "
                "decision adds no relaxation. A refusal or abstention blocks the plan. "
                "Its elapsed time is measured and reported outside the release timeout "
                "hierarchy and is not part of the measured one-shot budget.",
    }
    if policy_version == "v2":
        policy["policy_version"] = screen.POLICY_V2
        policy["note"] = (
            "The source-scale/multiscale v2 screen runs in preflight before any "
            "attempt claim. It uses the full bounded source frame, the frozen v1 "
            "gates plus the strong-edge connectivity and fundamental-support floors, "
            "and a canonical-scale ambiguity floor. A matchable decision adds no "
            "relaxation; a refusal or abstention blocks the plan.")
    return policy


def _expected_screen_bounds(policy_version: str = "v1") -> dict[str, Any]:
    if policy_version == "v2":
        return screen.v2_bounds(
            screen.DEFAULT_BUDGET_SECONDS, screen.MAX_IMAGES,
            screen.V2_MAX_LONG_SIDE, screen.V2_MAX_PIXELS,
            screen.V2_HARD_MAX_FEATURES)
    return {
        "max_images": screen.MAX_IMAGES,
        "max_long_side": screen.MAX_LONG_SIDE,
        "max_features": screen.MAX_FEATURES,
        "max_image_bytes": screen.MAX_IMAGE_BYTES,
        "max_total_bytes": screen.MAX_TOTAL_BYTES,
        "max_pairs": screen.MAX_PAIRS,
        "budget_seconds": screen.DEFAULT_BUDGET_SECONDS,
        "ratio_threshold": screen.RATIO_THRESHOLD,
        "mutual_best": screen.MUTUAL_BEST,
        "ransac_min_matches": screen.RANSAC_MIN_MATCHES,
        "pair_min_inliers": screen.PAIR_MIN_INLIERS,
        "pair_min_inlier_fraction": screen.PAIR_MIN_INLIER_FRACTION,
        "homography_reproj_px": screen.HOMOGRAPHY_REPROJ_PX,
        "fundamental_reproj_px": screen.FUNDAMENTAL_REPROJ_PX,
        "ransac_max_iters": screen.RANSAC_MAX_ITERS,
    }


def _expected_screen_gates(policy_version: str = "v1") -> dict[str, Any]:
    source = screen.V2_GATES if policy_version == "v2" else screen.DEFAULT_GATES
    return {
        name: {
            "metric": gate["metric"],
            "bound": gate["bound"],
            "threshold": gate["threshold"],
            "reason": gate["reason"],
        }
        for name, gate in source.items()
    }


def _screen_policy_problems(plan: dict[str, Any]) -> tuple[dict[str, Any] | None,
                                                           list[dict[str, Any]]]:
    """Validate the sealed screen policy without running the screen."""
    policy = plan.get("capture_screen")
    problems: list[dict[str, Any]] = []
    if not isinstance(policy, dict):
        if plan.get("purpose") == "capture":
            problems.append({"code": "capture_screen_policy_missing",
                             "reason": "a capture plan must declare the CPU RGB-only "
                                       "capture screen policy"})
        return None, problems
    if policy.get("schema") == SCHEMA_SCREEN_POLICY_V2:
        policy_version = "v2"
    elif policy.get("schema") == SCHEMA_SCREEN_POLICY:
        policy_version = "v1"
    else:
        policy_version = "v1"
        problems.append({"code": "capture_screen_policy_changed",
                         "reason": "screen policy schema changed",
                         "expected": [SCHEMA_SCREEN_POLICY,
                                      SCHEMA_SCREEN_POLICY_V2],
                         "actual": policy.get("schema")})
    if policy_version == "v2" and policy.get("policy_version") != screen.POLICY_V2:
        problems.append({"code": "capture_screen_policy_changed",
                         "reason": "the v2 policy version tag changed",
                         "expected": screen.POLICY_V2,
                         "actual": policy.get("policy_version")})
    if policy.get("scope") != screen.SCOPE or policy.get("required") is not True:
        problems.append({"code": "capture_screen_policy_changed",
                         "reason": "the screen policy scope or required flag changed"})
    if policy.get("policy") != "refusal_or_abstention_only" or \
            policy.get("no_gate_relaxation") is not True:
        problems.append({"code": "capture_screen_policy_changed",
                         "reason": "the screen is not declared as refusal-only"})
    expected_bounds = _expected_screen_bounds(policy_version)
    if policy.get("bounds") != expected_bounds:
        problems.append({"code": "capture_screen_policy_changed",
                         "reason": "the screen bounds changed",
                         "expected": expected_bounds,
                         "actual": policy.get("bounds")})
    expected_gates = _expected_screen_gates(policy_version)
    if policy.get("gates") != expected_gates:
        problems.append({"code": "capture_screen_policy_changed",
                         "reason": "the screen gates changed",
                         "expected": expected_gates,
                         "actual": policy.get("gates")})
    if policy.get("budget_seconds") != screen.DEFAULT_BUDGET_SECONDS or \
            policy.get("margin_band") != screen.MARGIN_BAND:
        problems.append({"code": "capture_screen_policy_changed",
                         "reason": "the screen budget or margin band changed"})
    tool = policy.get("tool")
    if not isinstance(tool, dict) or \
            Path(str(tool.get("path") or "")).resolve() != SCREEN_TOOL.resolve() or \
            tool.get("sha256") != subset.sha256_file(SCREEN_TOOL):
        problems.append({"code": "capture_screen_tool_changed",
                         "reason": "the screen tool identity changed",
                         "expected": {"path": str(SCREEN_TOOL.resolve()),
                                      "sha256": subset.sha256_file(SCREEN_TOOL)},
                         "actual": tool})
    report_path = policy.get("report_path")
    if not isinstance(report_path, str) or not report_path or \
            Path(report_path).is_absolute() or ".." in Path(report_path).parts:
        problems.append({"code": "capture_screen_policy_changed",
                         "reason": "the screen report path is not a safe relative path",
                         "actual": report_path})
    accounting = policy.get("claim_accounting")
    expected_accounting = {
        "phase": "preflight_before_claim",
        "claim_created_before_screen": False,
        "claim_created_by_screen": False,
        "in_release_order": False,
        "in_release_timeouts": False,
        "excluded_from_measured_claim_budget": True,
    }
    if accounting != expected_accounting:
        problems.append({"code": "capture_screen_claim_accounting_invalid",
                         "reason": "the screen claim accounting is not the fixed exclusion",
                         "expected": expected_accounting, "actual": accounting})
    order = [item.get("phase") for item in plan.get("release_order", [])]
    if "capture_screen" in order:
        problems.append({"code": "capture_screen_claim_accounting_invalid",
                         "reason": "the screen must not be an executable release phase"})
    timeouts = ((plan.get("timeouts") or {}).get("timeouts") or {})
    if any(isinstance(key, str) and "capture_screen" in key for key in timeouts):
        problems.append({"code": "capture_screen_claim_accounting_invalid",
                         "reason": "the screen must not be inside the release timeout "
                                   "hierarchy"})
    return policy, problems


def _screen_evidence(plan: dict[str, Any], root: Path,
                     policy: dict[str, Any]) -> tuple[dict[str, Any] | None,
                                                       list[dict[str, Any]]]:
    """Reuse or produce the sealed screen evidence exactly once per input."""
    problems: list[dict[str, Any]] = []
    try:
        report_path = _relative(root, policy["report_path"],
                                "capture_screen_policy_changed", "screen report path")
    except release.ReleaseRefusal as exc:
        return None, [{"code": exc.code, "reason": exc.reason,
                       "details": exc.details}]
    frames = plan["input"]["frames"]
    images_root = Path(plan["input"]["root"]) / plan["input"]["images"]
    wrapper: dict[str, Any] | None = None
    if report_path.exists():
        try:
            wrapper = _load_sealed(report_path, "capture_screen_evidence_invalid",
                                   "capture screen evidence", "evidence_sha256")
        except subset.ReleaseError as exc:
            problems.append({"code": exc.code, "reason": exc.reason,
                             "details": exc.details})
            return None, problems
    else:
        v2 = policy.get("schema") == SCHEMA_SCREEN_POLICY_V2
        try:
            if v2:
                report = screen.screen_capture_v2(
                    images_root, frames,
                    budget_seconds=float(policy["budget_seconds"]),
                    max_images=int(policy["bounds"]["max_images"]),
                    max_long_side=int(policy["bounds"]["max_long_side"]),
                    max_pixels=int(policy["bounds"]["max_pixels"]),
                    max_features=int(policy["bounds"]["max_features"]),
                    gates=policy["gates"])
            else:
                report = screen.screen_capture(
                    images_root, frames,
                    budget_seconds=float(policy["budget_seconds"]),
                    max_images=int(policy["bounds"]["max_images"]),
                    max_long_side=int(policy["bounds"]["max_long_side"]),
                    max_features=int(policy["bounds"]["max_features"]),
                    gates=policy["gates"])
        except screen.ScreenBudgetExceeded as exc:
            problems.append({"code": "capture_screen_budget",
                             "reason": exc.reason, "details": exc.details})
            return None, problems
        except screen.ScreenError as exc:
            problems.append({"code": "capture_screen_error",
                             "reason": exc.reason,
                             "details": {"screen_code": exc.code, **exc.details}})
            return None, problems
        wrapper = {
            "schema": SCHEMA_SCREEN_EVIDENCE,
            "decision": report["decision"],
            "reason": report["reason"],
            "confidence": report["confidence"],
            "report": report,
            "plan_sha256": plan["plan_sha256"],
            "intake_sha256": plan["intake"]["intake_sha256"],
            "input_tree_sha256": plan["input"]["tree_sha256"],
            "screen_tool": policy["tool"],
            "policy_sha256": _sha_text(policy),
            "claim_accounting": policy["claim_accounting"],
            "created_utc": release.utc_now(),
        }
        wrapper = _seal(wrapper, "evidence_sha256")
        try:
            _write_json(report_path, wrapper, exclusive=True)
        except subset.ReleaseError as exc:
            if exc.code != "output_exists":
                raise
            wrapper = _load_sealed(report_path, "capture_screen_evidence_invalid",
                                   "capture screen evidence", "evidence_sha256")
    checks = {
        "schema": wrapper.get("schema") == SCHEMA_SCREEN_EVIDENCE,
        "decision_matches_report": wrapper.get("decision") ==
            (wrapper.get("report") or {}).get("decision"),
        "plan": wrapper.get("plan_sha256") == plan["plan_sha256"],
        "intake": wrapper.get("intake_sha256") == plan["intake"]["intake_sha256"],
        "input_tree": wrapper.get("input_tree_sha256") == plan["input"]["tree_sha256"],
        "tool": wrapper.get("screen_tool") == policy["tool"],
        "policy": wrapper.get("policy_sha256") == _sha_text(policy),
        "claim_accounting": wrapper.get("claim_accounting") == policy["claim_accounting"],
    }
    report = wrapper.get("report")
    if not isinstance(report, dict):
        problems.append({"code": "capture_screen_evidence_invalid",
                         "reason": "the screen evidence has no report"})
        return None, problems
    v2 = policy.get("schema") == SCHEMA_SCREEN_POLICY_V2
    checks.update({
        "report_schema": report.get("schema") == (
            screen.SCHEMA_V2 if v2 else screen.SCHEMA),
        "policy_version": (not v2 or report.get("policy_version") == screen.POLICY_V2),
        "scope": report.get("scope") == screen.SCOPE,
        "not_dense_readiness": report.get("not_dense_readiness") is True,
        "camera_solve_none": report.get("camera_solve") == "none",
        "geometry_none": report.get("geometry") == "none",
        "evaluation_inputs_none": report.get("evaluation_inputs") == "none",
        "algorithm_feedback_none": report.get("algorithm_feedback") == "none",
        "frames": report.get("frames") == frames,
        "bounds": report.get("bounds") == policy["bounds"],
        "gates": report.get("gates") and all(
            any(item.get("name") == name and item.get("bound") == gate["bound"] and
                item.get("threshold") == (
                    gate["threshold"] if gate["threshold"] is not None else
                    float(max(4, (len(frames) + 1) // 2)))
                for item in report["gates"])
            for name, gate in policy["gates"].items()),
        "confidence_valid": (
            (report.get("decision") == "matchable" and
             float(report.get("confidence", 0.0)) >= screen.MARGIN_BAND) or
            (report.get("decision") == "refuse" and
             float(report.get("confidence", 0.0)) >= screen.MARGIN_BAND) or
            (report.get("decision") == "abstain" and
             0.0 <= float(report.get("confidence", 0.0)) <= 1.0)),
        "elapsed_within_budget": float(report.get("elapsed_seconds", 1e12)) <=
            float(policy["budget_seconds"]),
        "image_hashes": [item.get("file_sha256") for item in report.get("images", [])] ==
            [subset.sha256_file(images_root / name) for name in frames],
    })
    if not all(checks.values()):
        problems.append({"code": "capture_screen_evidence_invalid",
                         "reason": "the sealed screen evidence does not bind this plan",
                         "checks": checks})
        return None, problems
    return wrapper, problems


def _verify_profile_contract(profile: dict[str, Any], intake: dict[str, Any],
                             frame_count: int, base: Path) -> None:
    if profile.get("kind") != "real" or profile.get("execution") != "plan-only":
        _refuse("profile_invalid", "the intake profile must be a real plan-only profile",
                phase="profile", kind=profile.get("kind"),
                execution=profile.get("execution"))
    input_names = profile.get("input") or {}
    evaluation_names = profile.get("evaluation") or {}
    if input_names.get("images") != intake["input"]["images"] or \
            input_names.get("config") != intake["input"]["config"]:
        _refuse("profile_split_violation",
                "profile input names differ from the sealed intake", phase="profile",
                profile=input_names, intake=intake["input"])
    if evaluation_names.get("reference") != intake["evaluation"]["reference"] or \
            evaluation_names.get("truth") != intake["evaluation"]["truth"]:
        _refuse("profile_split_violation",
                "profile evaluation names differ from the sealed intake", phase="profile",
                profile=evaluation_names, intake=intake["evaluation"])
    runtime_prefix = (profile.get("runtime") or {}).get("path_prefix")
    if not isinstance(runtime_prefix, list) or not runtime_prefix or \
            not all(isinstance(item, str) and Path(item).is_dir() for item in runtime_prefix):
        _refuse("profile_runtime_missing",
                "profile runtime.path_prefix must name existing directories", phase="profile")
    _verify_camera_gate_policy(profile, intake, frame_count)
    _surface_gates_from_profile(profile)
    native_tokens = _profile_native_args(profile, "native_align")
    if "--camera-qualification-guard" not in native_tokens:
        _refuse("profile_native_guard_missing",
                "profile native align args do not require the RGB camera guard",
                phase="profile")
    max_values = release._option_values(native_tokens, "--max-images")
    if max_values != [str(frame_count)]:
        _refuse("profile_native_cap_changed",
                "profile native align --max-images must equal the exact frame count",
                phase="profile", expected=frame_count, actual=max_values)
    dense_tokens = _profile_native_args(profile, "native_dense")
    if "--geometry-only" not in dense_tokens:
        _refuse("profile_dense_not_geometry_only",
                "profile native dense must stop at geometry", phase="profile")
    if "--adopt-geometry" in dense_tokens or "--export-policy" in dense_tokens:
        _refuse("profile_dense_exports_before_score",
                "profile native dense must not adopt or export before the truth score",
                phase="profile")
    if release._option_values(dense_tokens, "--freeze") == []:
        _refuse("profile_dense_freeze_missing",
                "profile native dense must declare its frozen baseline", phase="profile")
    for camera_stage in ("camera_cpu", "camera_native"):
        camera_command = ((profile.get("stages") or {}).get(camera_stage) or {}).get(
            "command") or []
        if release._option_values(list(camera_command), "--reference") != ["{reference}"]:
            _refuse("profile_camera_reference_changed",
                    f"{camera_stage} must read the evaluation-only {{reference}}",
                    phase="profile", stage=camera_stage)
    comparison_command = ((profile.get("stages") or {}).get("comparison") or {}).get(
        "command") or []
    comparison_tokens = [str(item) for item in comparison_command]
    if release._option_values(comparison_tokens, "--truth-mesh") != ["{truth}"]:
        _refuse("profile_truth_path_changed",
                "comparison must score against the full-truth {truth}", phase="profile")
    if release._option_values(comparison_tokens, "--reference-cameras") != ["{reference}"]:
        _refuse("profile_reference_path_changed",
                "comparison must read the evaluation-only {reference}", phase="profile")
    if release._option_values(comparison_tokens, "--tau-mm") != ["5"]:
        _refuse("profile_tau_changed",
                "comparison must use the frozen 5 mm tau", phase="profile")
    _verify_supervisor_policy(profile, intake, base)


def load_intake(path: Path) -> dict[str, Any]:
    intake_path = path.resolve()
    _require_file(intake_path, "intake_missing", "sealed intake")
    intake = _load_json(intake_path, "intake_invalid", "sealed intake")
    if not isinstance(intake, dict) or intake.get("schema") != SCHEMA_INTAKE:
        _refuse("intake_invalid", f"intake schema must be {SCHEMA_INTAKE!r}")
    _verify_seal(intake, "intake_sha256", "intake_tampered")
    if not isinstance(intake.get("intake_id"), str) or not intake["intake_id"]:
        _refuse("intake_invalid", "intake_id is missing")
    if not isinstance(intake.get("release_id"), str) or not intake["release_id"]:
        _refuse("intake_invalid", "release_id is missing")
    if intake["purpose"] not in ("capture", "rehearsal"):
        _refuse("intake_invalid", "purpose must be capture or rehearsal")
    if intake.get("screen_policy", "v1") not in ("v1", "v2"):
        _refuse("intake_invalid", "screen_policy must be v1 or v2",
                actual=intake.get("screen_policy"))
    return intake


def verify_bundle(intake_path: Path, registry_path: Path, *,
                  expected_purpose: str | None = None) -> dict[str, Any]:
    """Verify one sealed intake and every byte it binds; no child, no claim."""
    intake_path = intake_path.resolve()
    intake = load_intake(intake_path)
    if expected_purpose is not None and intake["purpose"] != expected_purpose:
        _refuse("intake_purpose_mismatch",
                "the intake purpose does not match this command",
                expected=expected_purpose, actual=intake["purpose"])
    root = intake_path.parent.resolve()
    identity = intake.get("identity")
    if not isinstance(identity, dict) or not all(
            isinstance(identity.get(key), str) and identity.get(key)
            for key in ("dataset", "scene", "kind", "license")):
        _refuse("intake_identity_invalid", "intake identity is incomplete")

    runner = intake.get("runner")
    parser = intake.get("parser")
    launcher = intake.get("launcher")
    cpu_executor = intake.get("cpu_executor")
    for role, info, current in (
            ("runner", runner, Path(release.__file__)),
            ("parser", parser, Path(__file__)),
            ("launcher", launcher, Path(release.win_job.__file__)),
            ("cpu_executor", cpu_executor, Path(release.CPU_EXECUTOR))):
        if not isinstance(info, dict):
            _refuse(f"{role}_identity_invalid", f"intake {role} identity is missing")
        path = _absolute_or_relative(root, info.get("path"), f"{role}_identity_invalid",
                                     f"intake {role} path")
        if path != current.resolve():
            _refuse(f"{role}_identity_mismatch",
                    f"the intake binds a different {role} file", phase="identity",
                    expected=str(current.resolve()), actual=str(path))
        _require_hash(path, info.get("sha256"), f"{role}_identity_mismatch",
                      f"{role} file")

    profile_info = intake.get("profile")
    if not isinstance(profile_info, dict):
        _refuse("profile_identity_invalid", "intake profile identity is missing")
    profile_path = _absolute_or_relative(root, profile_info.get("path"),
                                         "profile_identity_invalid", "profile path")
    _require_hash(profile_path, profile_info.get("sha256"), "profile_hash_mismatch",
                  "profile")
    try:
        profile, base = profiles.load_profile(profile_path)
    except profiles.Refusal as exc:
        raise release.ReleaseRefusal(exc.code, exc.reason, phase="profile",
                                     **exc.details) from exc
    if profile.get("profile_id") != profile_info.get("profile_id"):
        _refuse("profile_identity_mismatch", "profile_id differs from the sealed intake",
                phase="profile", expected=profile_info.get("profile_id"),
                actual=profile.get("profile_id"))

    admission_info = intake.get("admission")
    if not isinstance(admission_info, dict):
        _refuse("admission_identity_invalid", "intake admission identity is missing")
    admission_path = _relative(root, admission_info.get("path"),
                               "admission_identity_invalid", "admission path")
    _require_hash(admission_path, admission_info.get("sha256"), "admission_hash_mismatch",
                  "admission record")
    record = _load_json(admission_path, "admission_invalid", "admission record")
    if not isinstance(record, dict) or record.get("record_sha256") != \
            admission_info.get("record_sha256"):
        _refuse("admission_identity_mismatch",
                "admission record seal differs from the sealed intake")
    try:
        verified = admission.verify_record(
            admission_path, registry_path, expected_dataset=identity["dataset"],
            expected_scene=identity["scene"], requested_bytes=0)
    except admission.Refusal as exc:
        raise release.ReleaseRefusal(exc.code, exc.reason, phase="eligibility",
                                     **exc.details) from exc
    canonical = verified.get("canonical")
    if not isinstance(canonical, dict):
        _refuse("admission_identity_invalid", "verified admission has no canonical identity")
    for key in ("dataset", "scene", "kind", "license"):
        if canonical.get(key) != identity.get(key):
            _refuse("admission_scope_mismatch",
                    "the verified admission canonical identity differs from the intake",
                    phase="eligibility", field=key, admitted=canonical.get(key),
                    intake=identity.get(key))
    if intake["purpose"] == "capture" and canonical.get("kind") != "real_measured":
        _refuse("intake_kind_mismatch",
                "a capture intake must be a registry-eligible real_measured identity",
                phase="eligibility", kind=canonical.get("kind"))
    if intake["purpose"] == "rehearsal" and canonical.get("kind") == "real_measured":
        _refuse("intake_kind_mismatch",
                "a rehearsal intake must not claim a real_measured identity",
                phase="eligibility", kind=canonical.get("kind"))

    frames_block = intake.get("frames")
    if not isinstance(frames_block, dict):
        _refuse("frames_invalid", "intake frames block is missing")
    entries = frames_block.get("frames")
    if not isinstance(entries, list) or not all(isinstance(item, dict) for item in entries):
        _refuse("frames_invalid", "intake frames must be an object array")
    names: list[str] = []
    for index, entry in enumerate(entries):
        name = _frame_name(entry.get("name"), "frames_invalid", f"frames[{index}].name")
        if name in names:
            _refuse("frames_invalid", "intake frames contain a duplicate name", name=name)
        names.append(name)
    if not (MIN_FRAMES <= len(names) <= MAX_FRAMES):
        _refuse("frame_count_out_of_bounds",
                f"the intake must contain {MIN_FRAMES}..{MAX_FRAMES} frames",
                actual=len(names))
    if frames_block.get("count") != len(names):
        _refuse("frames_invalid", "frames.count differs from the frame list",
                declared=frames_block.get("count"), actual=len(names))
    if frames_block.get("list_sha256") != _sha_text(names):
        _refuse("frames_stale", "the frame list hash differs from the sealed intake")
    frame_count = len(names)

    input_root = _relative(root, (intake.get("input") or {}).get("root"),
                           "input_split_invalid", "input root")
    images_name = _simple_name((intake.get("input") or {}).get("images"),
                               "input_split_invalid", "input images name")
    config_name = _simple_name((intake.get("input") or {}).get("config"),
                               "input_split_invalid", "input config name")
    if images_name == "frames.json" or config_name == "frames.json" or \
            images_name == config_name:
        _refuse("input_split_invalid", "input names collide")
    _require_file(input_root / "frames.json", "input_split_invalid", "input frames.json")
    images_dir = input_root / images_name
    if not images_dir.is_dir():
        _refuse("input_split_invalid", f"input images directory is missing: {images_dir}")
    expected_entries = {"frames.json", images_name, config_name}
    actual_entries = {entry.name for entry in input_root.iterdir()}
    if actual_entries != expected_entries:
        _refuse("input_split_invalid",
                "the inference root contains entries outside the sealed split",
                missing=sorted(expected_entries - actual_entries),
                extra=sorted(actual_entries - expected_entries))
    for entry in input_root.iterdir():
        _link_check(entry, "input_split_invalid", f"inference entry {entry.name}")
    image_names = sorted(entry.name for entry in images_dir.iterdir() if entry.is_file())
    if image_names != sorted(names):
        _refuse("input_frame_mismatch",
                "input image names do not match the frozen frame list",
                missing=sorted(set(names) - set(image_names)),
                extra=sorted(set(image_names) - set(names)))
    if any(entry.is_dir() for entry in images_dir.iterdir()):
        _refuse("input_split_invalid", "the input images directory contains a subdirectory")
    for entry in images_dir.iterdir():
        _link_check(entry, "input_split_invalid", f"input frame {entry.name}")
    for entry, name in zip(entries, names):
        image_path = images_dir / name
        _require_hash(image_path, entry.get("sha256"), "frame_hash_mismatch",
                      f"input frame {name}")
        if image_path.stat().st_size != entry.get("bytes"):
            _refuse("frame_hash_mismatch", f"input frame {name} byte count changed",
                    expected=entry.get("bytes"), actual=image_path.stat().st_size)
    frames_doc = _load_json(input_root / "frames.json", "frames_invalid",
                            "input frames.json")
    if frames_doc != names:
        _refuse("input_frame_mismatch",
                "input/frames.json is not the exact frozen ordered list")
    _require_hash(input_root / "frames.json", (intake.get("input") or {}).get(
        "frames_sha256"), "input_frames_hash_mismatch", "input frames.json")
    config_path = input_root / config_name
    _require_hash(config_path, (intake.get("input") or {}).get("config_sha256"),
                  "input_config_hash_mismatch", "input align config")
    config = _load_json(config_path, "align_invalid", "input align config")
    if not isinstance(config, dict):
        _refuse("align_invalid", "input align config must be an object")
    forbidden = sorted(FORBIDDEN_CONFIG_KEYS & set(config))
    if forbidden:
        _refuse("calibration_feed",
                "the inference align config contains evaluation keys", keys=forbidden)
    if tree_digest(input_root) != (intake.get("input") or {}).get("tree_sha256"):
        _refuse("input_split_stale", "the inference tree changed after the intake was sealed")

    evaluation_root = _relative(root, (intake.get("evaluation") or {}).get("root"),
                                "evaluation_split_invalid", "evaluation root")
    reference_name = _simple_name((intake.get("evaluation") or {}).get("reference"),
                                  "evaluation_split_invalid", "evaluation reference name")
    truth_name = _simple_name((intake.get("evaluation") or {}).get("truth"),
                              "evaluation_split_invalid", "evaluation truth name")
    if reference_name == truth_name:
        _refuse("evaluation_split_invalid", "evaluation reference and truth names collide")
    if not evaluation_root.is_dir():
        _refuse("evaluation_split_invalid",
                f"evaluation root is missing: {evaluation_root}")
    actual_eval = {entry.name for entry in evaluation_root.iterdir()}
    if actual_eval != {reference_name, truth_name}:
        _refuse("evaluation_split_invalid",
                "the evaluation root contains entries outside the sealed split",
                missing=sorted({reference_name, truth_name} - actual_eval),
                extra=sorted(actual_eval - {reference_name, truth_name}))
    for entry in evaluation_root.iterdir():
        _link_check(entry, "evaluation_split_invalid", f"evaluation entry {entry.name}")
    reference_path = evaluation_root / reference_name
    truth_path = evaluation_root / truth_name
    _require_hash(reference_path, (intake.get("evaluation") or {}).get(
        "reference_sha256"), "reference_hash_mismatch", "evaluation reference")
    _require_hash(truth_path, (intake.get("evaluation") or {}).get(
        "truth_sha256"), "truth_hash_mismatch", "evaluation truth")
    if tree_digest(evaluation_root) != (intake.get("evaluation") or {}).get("tree_sha256"):
        _refuse("evaluation_split_stale",
                "the evaluation tree changed after the intake was sealed")
    try:
        reference = camera_eval.load_reference(reference_path)
    except camera_eval.ReportError as exc:
        _refuse("reference_invalid", f"camera evaluator refused the reference: {exc}")
    if reference["frames"] != names:
        _refuse("reference_frame_mismatch",
                "the camera reference selected_frames are not the exact frozen list",
                expected=names, actual=reference["frames"])
    if len(reference["frames"]) != frame_count:
        _refuse("reference_frame_mismatch", "the reference frame count changed")

    if workflow.path_within(input_root, evaluation_root) or \
            workflow.path_within(evaluation_root, input_root):
        _refuse("split_violation",
                "inference and evaluation roots must be disjoint",
                phase="split", input=str(input_root), evaluation=str(evaluation_root))
    intake_surface = _frozen_surface_gates(intake.get("surface_gates"), "intake")
    if intake_surface != subset.FULL_TRUTH_GATES:
        _refuse("surface_gates_changed",
                "the intake does not carry the frozen full-truth surface gates",
                expected=subset.FULL_TRUTH_GATES, actual=intake_surface)

    _verify_profile_contract(profile, intake, frame_count, base)
    document = {
        "schema": SCHEMA_BUNDLE_CHECK,
        "intake_path": str(intake_path),
        "intake_sha256": intake["intake_sha256"],
        "intake_root": str(root),
        "purpose": intake["purpose"],
        "intake_id": intake["intake_id"],
        "release_id": intake["release_id"],
        "canonical": canonical,
        "screen_policy": intake.get("screen_policy", "v1"),
        "frame_count": frame_count,
        "frames": names,
        "frames_sha256": _sha_text(names),
        "input": {
            "root": str(input_root),
            "images": images_name,
            "config": config_name,
            "tree_sha256": tree_digest(input_root),
            "frames_sha256": subset.sha256_file(input_root / "frames.json"),
        },
        "evaluation": {
            "root": str(evaluation_root),
            "reference": reference_name,
            "truth": truth_name,
            "tree_sha256": tree_digest(evaluation_root),
            "reference_sha256": subset.sha256_file(reference_path),
            "truth_sha256": subset.sha256_file(truth_path),
        },
        "profile": {
            "path": str(profile_path),
            "sha256": subset.sha256_file(profile_path),
            "profile_id": profile["profile_id"],
            "camera_gates": dict((profile.get("camera_admission") or {}).get("gates") or {}),
            "surface_gates": _surface_gates_from_profile(profile),
            "supervisor": dict(profile.get("supervisor") or {}),
            "receipt": dict(profile.get("receipt") or {}),
        },
        "admission": {
            "path": str(admission_path),
            "sha256": subset.sha256_file(admission_path),
            "record_sha256": record["record_sha256"],
        },
        "split": {"disjoint": True},
        "created_utc": release.utc_now(),
    }
    return _seal(document, "bundle_check_sha256")


def _validate_same_rgb(base_plan: dict[str, Any], input_root: Path,
                       profile: dict[str, Any]) -> dict[str, Any]:
    """Both arms must read the one sealed RGB image directory for align."""
    images_name = str((profile.get("input") or {}).get("images") or "images")
    expected = (input_root / images_name).resolve()
    stages = {stage["name"]: stage for stage in base_plan.get("stages") or []}
    problems: list[dict[str, Any]] = []
    cpu_commands = (stages.get("cpu_align") or {}).get("commands") or []
    cpu_values: list[str] = []
    for command in cpu_commands:
        cpu_values.extend(release._option_values(list(command), "--image_path"))
        cpu_values.extend(release._option_values(list(command), "--images"))
    if len(cpu_values) < 1:
        problems.append({"arm": "cpu", "reason": "no input image option in cpu_align"})
    for value in cpu_values:
        if Path(value).resolve() != expected:
            problems.append({"arm": "cpu", "reason": "cpu_align reads a different image root",
                             "value": value})
    native_args = str((stages.get("native_align") or {}).get("arguments") or "")
    try:
        native_tokens = release._parsed_native_args(native_args)
    except release.ReleaseRefusal as exc:
        problems.append({"arm": "native", "reason": exc.reason})
        native_tokens = []
    native_values = release._option_values(native_tokens, "--images")
    if len(native_values) != 1:
        problems.append({"arm": "native", "reason": "native_align must name one image root",
                         "values": native_values})
    for value in native_values:
        if Path(value).resolve() != expected:
            problems.append({"arm": "native", "reason": "native_align reads a different image root",
                             "value": value})
    dense_args = str((stages.get("native_dense") or {}).get("arguments") or "")
    try:
        dense_tokens = release._parsed_native_args(dense_args)
    except release.ReleaseRefusal as exc:
        problems.append({"arm": "native_dense", "reason": exc.reason})
        dense_tokens = []
    dense_values = release._option_values(dense_tokens, "--images")
    if dense_values != [str(expected.as_posix())] and \
            [Path(value).resolve() for value in dense_values] != [expected]:
        problems.append({"arm": "native_dense",
                         "reason": "native_dense does not read the sealed RGB root",
                         "values": dense_values})
    if problems:
        _refuse("same_rgb_mismatch",
                "both arms do not read exactly the same sealed RGB frames",
                phase="split", problems=problems)
    return {"same_rgb": True, "input_images": str(expected),
            "cpu_align_values": cpu_values, "native_align_values": native_values,
            "native_dense_values": dense_values}


def prepare(root: Path, intake_path: Path,
            registry_path: Path = DEFAULT_REGISTRY,
            claim_store: Path = DEFAULT_CLAIM_STORE,
            *, rehearsal: bool = False) -> dict[str, Any]:
    """Verify, seal and plan one intake; never start a child or create a claim."""
    root = root.resolve()
    intake_path = intake_path.resolve()
    registry_path = registry_path.resolve()
    claim_store = claim_store.resolve()
    if root.exists():
        if not root.is_dir():
            _refuse("root_not_fresh", "release root is not a directory", phase="prepare")
        allowed = {"evidence", "plan", "admission.json"}
        unexpected = sorted(item.name for item in root.iterdir() if item.name not in allowed)
        if unexpected:
            _refuse("root_not_fresh", "release root contains unexpected entries",
                    phase="prepare", entries=unexpected)
        if (root / "plan" / "release-plan.json").exists():
            _refuse("already_prepared", "the release root already has a plan",
                    phase="prepare")
    bundle = verify_bundle(intake_path, registry_path,
                           expected_purpose="rehearsal" if rehearsal else None)
    if not rehearsal and bundle["purpose"] == "rehearsal":
        _refuse("rehearsal_requires_flag",
                "this intake is a rehearsal and requires --rehearsal", phase="prepare")
    if rehearsal and bundle["purpose"] != "rehearsal":
        _refuse("intake_purpose_mismatch",
                "--rehearsal cannot be used with a capture intake", phase="prepare")
    for data_root in (bundle["input"]["root"], bundle["evaluation"]["root"]):
        if workflow.path_within(root, data_root) or workflow.path_within(data_root, root):
            _refuse("root_overlaps_data",
                    "the release root must not overlap the sealed inference or evaluation tree",
                    phase="prepare", root=str(root), data=str(data_root))
    canonical = bundle["canonical"]
    frame_count = bundle["frame_count"]
    root.mkdir(parents=True, exist_ok=True)
    (root / "evidence").mkdir(exist_ok=True)
    (root / "plan").mkdir(exist_ok=True)

    admission_copy = root / "admission.json"
    source_admission = Path(bundle["admission"]["path"])
    if admission_copy.exists():
        if subset.sha256_file(admission_copy) != subset.sha256_file(source_admission):
            _refuse("admission_copy_changed",
                    "the local admission copy no longer matches the intake",
                    phase="prepare")
    else:
        admission_copy.parent.mkdir(parents=True, exist_ok=True)
        admission_copy.write_bytes(source_admission.read_bytes())
    _verify_seal(_load_json(admission_copy, "admission_invalid", "admission record"),
                 "record_sha256", "admission_tampered")

    identity = release._claim_identity(
        registry_path, admission_copy, claim_store,
        expected_dataset=canonical["dataset"], expected_scene=canonical["scene"],
        require_authoritative_store=bundle["purpose"] == "capture")
    if identity["canonical"] != canonical:
        _refuse("admission_scope_mismatch",
                "the admission canonical identity changed during preparation",
                phase="eligibility", expected=canonical, actual=identity["canonical"])
    if not identity["claim_absent"]:
        _refuse("attempt_already_claimed",
                "the canonical identity already has an attempt claim",
                phase="claim", claim=identity)

    profile_path = Path(bundle["profile"]["path"])
    profile, base = release._profile_and_base(profile_path)
    tool_status = release._check_tools(profile, base)
    seconds = release.validate_timeout_hierarchy(profile)["timeouts"]
    subset_input = Path(bundle["input"]["root"])
    subset_eval = Path(bundle["evaluation"]["root"])
    run_root = root / "run"
    release_id = bundle["release_id"]
    base_plan_path = root / "plan" / "base-plan.json"
    try:
        base_plan = profiles.derive_plan(
            profile, base, canonical["dataset"], canonical["scene"], registry_path,
            run_root, subset_input, subset_eval, subset_input / "frames.json",
            admission_copy, base_plan_path,
        )
    except profiles.Refusal as exc:
        raise release.ReleaseRefusal(exc.code, exc.reason, phase="plan",
                                     **exc.details) from exc
    base_stages = {stage["name"]: stage for stage in base_plan["stages"]}
    native_align = base_stages["native_align"]
    native_dense = base_stages["native_dense"]
    native_args = str(native_align["arguments"])
    native_dense_args = str(native_dense["arguments"])
    native_align_command = list(native_align["commands"][0])
    native_dense_command = list(native_dense["commands"][0])
    native_argv = release.validate_native_argv(
        native_args, subset_input, run_root, native_align_command,
        expected_frames=frame_count)
    native_dense_argv = release.validate_native_dense_argv(
        native_dense_args, subset_input, run_root, native_dense_command)
    same_rgb = _validate_same_rgb(base_plan, subset_input, profile)
    rgb_policy = _validate_rgb_only_cpu_commands(base_plan, subset_input, subset_eval)

    cpu_align_command = [
        sys.executable, str(release.CPU_EXECUTOR), "run", "--profile", str(profile_path),
        "--stage", "cpu_align", "--input-root", str(subset_input),
        "--align", str(run_root / "cpu" / "align"),
        "--dense", str(run_root / "cpu" / "dense"),
        "--frames", str(subset_input / "frames.json"),
        "--receipt-dir", str(run_root / "cpu" / "receipts" / "align"),
        "--timeout-seconds", str(int(seconds["cpu_align_internal_command_seconds"])),
        "--json",
    ]
    cpu_dense_command = [
        sys.executable, str(release.CPU_EXECUTOR), "run", "--profile", str(profile_path),
        "--stage", "cpu_dense", "--input-root", str(subset_input),
        "--align", str(run_root / "cpu" / "align"),
        "--dense", str(run_root / "cpu" / "dense"),
        "--frames", str(subset_input / "frames.json"),
        "--receipt-dir", str(run_root / "cpu" / "receipts" / "dense"),
        "--gate-receipt", str(run_root / "gates" / "cpu-dense-gate.json"),
        "--timeout-seconds", str(int(seconds["cpu_dense_internal_command_seconds"])),
        "--json",
    ]
    commands = {
        "cpu_align": cpu_align_command,
        "native_align": native_align_command,
        "camera_cpu": list(base_stages["camera_cpu"]["commands"][0]),
        "camera_native": list(base_stages["camera_native"]["commands"][0]),
        "cpu_dense": cpu_dense_command,
        "native_dense": native_dense_command,
        "comparison": list(base_stages["comparison"]["commands"][0]),
    }
    calibration = release.validate_no_calibration_feed(commands, subset_eval, subset_input)
    cpu_receipts = release.validate_cpu_receipt_paths(commands, run_root)
    preserve_launcher = _profile_launcher(profile, base, "preserve_launcher")
    blender_launcher = _profile_launcher(profile, base, "blender_launcher")
    post_score = release._render_post_score(
        profile, base, subset_input, run_root, preserve_launcher=preserve_launcher,
        blender_launcher=blender_launcher)
    post_contract = release.validate_post_score_contract(
        native_dense_args, post_score["preserve_command"], run_root)
    release_spec = release._release_spec(
        profile, base, canonical["dataset"], canonical["scene"], subset_input,
        subset_eval, run_root, release_id, commands)
    release_spec_path = root / "plan" / "release-spec.json"
    _write_json(release_spec_path, release_spec)
    resolved = release._resolved_spec(release_spec_path)
    reference = release._workflow_call(workflow.load_reference, resolved)
    release._workflow_call(workflow.validate_input_frames, resolved, reference)

    surface_gates = _surface_gates_from_profile(profile)
    camera_gates = dict((profile.get("camera_admission") or {}).get("gates") or {})
    runtime_prefix = list((profile.get("runtime") or {}).get("path_prefix") or [])
    plan = {
        "schema": SCHEMA_PLAN,
        "tool_version": TOOL_VERSION,
        "release_id": release_id,
        "created_utc": release.utc_now(),
        "purpose": bundle["purpose"],
        "intake": {
            "path": str(intake_path),
            "intake_sha256": bundle["intake_sha256"],
            "intake_id": bundle["intake_id"],
            "bundle_check_sha256": bundle["bundle_check_sha256"],
            "frame_count": frame_count,
            "frames_sha256": bundle["frames_sha256"],
            "input_tree_sha256": bundle["input"]["tree_sha256"],
            "evaluation_tree_sha256": bundle["evaluation"]["tree_sha256"],
            "profile_sha256": bundle["profile"]["sha256"],
            "runner_sha256": _require_hash(
                Path(release.__file__), (load_intake(intake_path).get("runner") or {}).get(
                    "sha256"), "runner_identity_mismatch", "runner file"),
            "parser_sha256": _require_hash(
                Path(__file__), (load_intake(intake_path).get("parser") or {}).get(
                    "sha256"), "parser_identity_mismatch", "parser file"),
            "launcher_sha256": _require_hash(
                Path(release.win_job.__file__),
                (load_intake(intake_path).get("launcher") or {}).get("sha256"),
                "launcher_identity_mismatch", "win_job launcher"),
            "cpu_executor_sha256": _require_hash(
                Path(release.CPU_EXECUTOR),
                (load_intake(intake_path).get("cpu_executor") or {}).get("sha256"),
                "cpu_executor_identity_mismatch", "CPU stage executor"),
            "canonical": canonical,
        },
        "source": {"intake_root": bundle["intake_root"],
                   "intake_sha256": bundle["intake_sha256"]},
        "identity": identity,
        "profile": {
            "path": str(profile_path),
            "sha256": subset.sha256_file(profile_path),
            "profile_id": profile["profile_id"],
            "pins": tool_status,
        },
        "runtime": {
            "path_prefix": runtime_prefix,
            "dependency_identity": {
                "runtime_sha256": _sha_text(tool_status),
                "profile_tools": tool_status,
                "note": "The successor path pins every profile tool; it does not "
                        "reinterpret or claim the historical W6 runtime identity.",
            },
            "native_cli_help": {
                "pass": None,
                "native_cli_help_sha256": None,
                "note": "Not probed by the successor path. The native argv and each "
                        "supervisor receipt are validated directly.",
            },
        },
        "timeouts": release.validate_timeout_hierarchy(profile),
        "cpu_receipts": cpu_receipts,
        "input": {
            "root": str(subset_input),
            "images": bundle["input"]["images"],
            "config": bundle["input"]["config"],
            "frames": reference["frames"],
            "frames_sha256": reference["names_sha256"],
            "tree_sha256": bundle["input"]["tree_sha256"],
            "image_count": frame_count,
        },
        "evaluation": {
            "root": str(subset_eval),
            "reference": str(Path(subset_eval) / bundle["evaluation"]["reference"]),
            "reference_sha256": bundle["evaluation"]["reference_sha256"],
            "truth": str(Path(subset_eval) / bundle["evaluation"]["truth"]),
            "truth_sha256": bundle["evaluation"]["truth_sha256"],
            "tree_sha256": bundle["evaluation"]["tree_sha256"],
        },
        "gates": {
            "camera": camera_gates,
            "registered_images_exact": frame_count,
            "native_argv_guard": "--camera-qualification-guard",
            "surface": surface_gates,
            "supervisor": dict(profile.get("receipt") or {}),
            "dense_requires": [
                f"both camera reports pass with exactly {frame_count}/{frame_count} registered",
                "the actual native argv guard pass and native align qualification pass",
                "the validated align supervisor lease/monitor/owned-zero receipt",
                "the sealed canonical attempt claim and unchanged input/reference trees",
            ],
            "post_score": "CPU Preserve adopt and Blender validation only after the surface "
                          "gate passes and the exact producer artifact identity is re-verified",
        },
        "native_argv": native_argv,
        "native_dense_argv": native_dense_argv,
        "calibration_feed": calibration,
        "same_rgb": same_rgb,
        "rgb_policy": rgb_policy,
        "capture_screen": capture_screen_policy(
            root, bundle["purpose"], bundle.get("screen_policy", "v1")),
        "commands": commands,
        "release_order": [
            {"phase": "cpu_align", "kind": "cpu", "command": commands["cpu_align"]},
            {"phase": "camera_cpu", "kind": "evaluator", "command": commands["camera_cpu"]},
            {"phase": "native_align", "kind": "supervisor", "command": commands["native_align"]},
            {"phase": "camera_native", "kind": "evaluator", "command": commands["camera_native"]},
            {"phase": "dense_gate_cpu", "kind": "gate", "command": None},
            {"phase": "dense_gate_native", "kind": "gate", "command": None},
            {"phase": "cpu_dense", "kind": "cpu", "command": commands["cpu_dense"]},
            {"phase": "native_dense", "kind": "supervisor", "command": commands["native_dense"]},
            {"phase": "comparison", "kind": "evaluator", "command": commands["comparison"]},
            {"phase": "preserve", "kind": "cpu", "command": post_score["preserve_command"],
             "requires": "comparison surface gate pass"},
            {"phase": "blender", "kind": "evaluator", "command": post_score["blender_command"],
             "requires": "preserve complete"},
        ],
        "post_score_handoff": {**post_score, "contract": post_contract},
        "base_plan": {"path": str(base_plan_path),
                      "sha256": subset.sha256_file(base_plan_path)},
        "release_spec": {"path": str(release_spec_path),
                         "sha256": subset.sha256_file(release_spec_path)},
        "execution": {
            "real_execution_enabled": False,
            "default": "disabled",
            "enablement_required": True,
            "reviewed_intake_sha256_required": True,
            "one_shot": True,
            "attempts": 1,
            "retries": 0,
        },
        "blockers": [
            {
                "code": "real_execution_disabled_by_default",
                "status": "open",
                "reason": "No stage starts without a separate one-shot enablement bound to "
                          "the reviewed intake SHA-256 and an explicit "
                          "--enable-real-execution flag.",
            },
            {
                "code": "separate_reviewed_enablement_required",
                "status": "open",
                "reason": "enable requires --reviewed-intake-sha256 equal to this plan's "
                          "sealed intake hash; no claim is created before that review.",
            },
            {
                "code": "live_supervisor_qualification_not_reinterpreted",
                "status": "declared",
                "reason": "The historical W6 qualification is not reused or reinterpreted. "
                          "The successor path validates the pinned profile tools, the exact "
                          "native argv and each live supervisor/lease/owned-zero receipt.",
            },
        ] + ([{
            "code": "rehearsal_fixture_identity",
            "status": "declared",
            "reason": "This intake is a disposable synthetic rehearsal identity. It is not "
                      "a real measured capture and cannot satisfy a real capture gate.",
        }] if bundle["purpose"] == "rehearsal" else []),
        "notes": [
            "No child was launched, no attempt was claimed, and no admitted capture file "
            "was modified during preparation.",
            "The exact frozen frame list and per-image hashes are the only inference input; "
            "camera reference and full truth are evaluation-only.",
            "The full F@5 / recall / p90 surface gate is unchanged from the historical path.",
        ],
    }
    used_tools = _verify_used_tools(plan, profile, base)
    plan["used_tools"] = used_tools
    dispatch_contract = release.validate_dispatch_contract(
        plan, profile, resolved, root=root, run_root=run_root)
    plan = _seal(plan, "plan_sha256")
    _write_json(root / "plan" / "release-plan.json", plan, exclusive=True)
    lock = {
        "schema": SCHEMA_LOCK,
        "release_plan_path": "plan/release-plan.json",
        "release_plan_sha256": plan["plan_sha256"],
        "intake": dict(plan["intake"]),
        "release_spec_sha256": subset.sha256_file(release_spec_path),
        "registry": {"path": str(registry_path), "sha256": subset.sha256_file(registry_path)},
        "admission": {"path": str(admission_copy), "sha256": subset.sha256_file(admission_copy),
                      "record_sha256": identity["admission_record_sha256"]},
        "profile": {"path": str(profile_path), "sha256": subset.sha256_file(profile_path),
                    "profile_id": profile["profile_id"]},
        "tools": tool_status,
        "runtime": {"path_prefix": runtime_prefix,
                    "runtime_sha256": plan["runtime"]["dependency_identity"]["runtime_sha256"]},
        "timeouts": {"timeout_sha256": plan["timeouts"]["timeout_sha256"],
                     "timeouts": plan["timeouts"]["timeouts"]},
        "cpu_receipts": cpu_receipts,
        "post_score_contract": post_contract,
        "claim": {key: identity[key] for key in
                  ("claim_key", "claim_store", "claim_path", "claim_absent")},
        "canonical": identity["canonical"],
        "identities": {
            "config": workflow.file_identity(subset_input / bundle["input"]["config"], root),
            "input_tree": workflow.tree_identity(subset_input, root),
            "evaluation_tree": workflow.tree_identity(subset_eval, root),
            "reference": workflow.file_identity(
                Path(plan["evaluation"]["reference"]), root),
            "truth": workflow.file_identity(Path(plan["evaluation"]["truth"]), root),
            "tools": {name: workflow.file_identity(Path(path), root)
                      for name, path in
                      ((item["name"], item["path"]) for item in tool_status)},
        },
        "created_utc": release.utc_now(),
    }
    lock = _seal(lock, "lock_sha256")
    _write_json(root / "plan" / "release-lock.json", lock, exclusive=True)
    hard_checks = {
        "intake_sealed": True,
        "registry_eligible": True,
        "admission_scope": identity["canonical"] == canonical,
        "frame_manifest": len(reference["frames"]) == frame_count,
        "input_tree": tree_digest(subset_input) == plan["input"]["tree_sha256"],
        "evaluation_tree": tree_digest(subset_eval) == plan["evaluation"]["tree_sha256"],
        "profile_identity": plan["profile"]["sha256"] == bundle["profile"]["sha256"],
        "runner_identity": plan["intake"]["runner_sha256"] ==
        subset.sha256_file(Path(release.__file__)),
        "parser_identity": plan["intake"]["parser_sha256"] ==
        subset.sha256_file(Path(__file__)),
        "launcher_identity": plan["intake"]["launcher_sha256"] ==
        subset.sha256_file(Path(release.win_job.__file__)),
        "cpu_executor_identity": plan["intake"]["cpu_executor_sha256"] ==
        subset.sha256_file(Path(release.CPU_EXECUTOR)),
        "profile_pins": all(item["ok"] for item in tool_status),
        "used_tools": True,
        "camera_gate_policy": camera_gates == {
            **FROZEN_CAMERA_GATES, "registered_images_min": frame_count},
        "surface_gates_frozen": surface_gates == subset.FULL_TRUTH_GATES,
        "same_rgb": same_rgb["same_rgb"],
        "rgb_only_cpu_argv": rgb_policy["clean"],
        "native_argv_guard": native_argv["guard_present"],
        "native_argv_cap": native_argv["max_images"] == frame_count,
        "native_dense_geometry_only": "--geometry-only" in native_dense_args,
        "timeout_hierarchy": plan["timeouts"]["timeout_sha256"] is not None,
        "cpu_receipts_separate": cpu_receipts["distinct"],
        "dispatch_contract": dispatch_contract["decision"] == "pass",
        "no_calibration_feed": calibration["clean"],
        "claim_absent": identity["claim_absent"],
        "post_score_contract": post_contract["post_score_adopts_verified_geometry"],
        "exact_frame_count": len(reference["frames"]) == frame_count,
        "one_shot": plan["execution"]["one_shot"] and plan["execution"]["attempts"] == 1,
    }
    gate = {
        "schema": SCHEMA_GATE,
        "decision": "disabled",
        "enabled": False,
        "reason": "Real execution is disabled by default. A separate parent-owned one-shot "
                  "enablement bound to the reviewed intake hash is required after independent "
                  "review of this plan.",
        "release_plan_sha256": plan["plan_sha256"],
        "release_lock_sha256": lock["lock_sha256"],
        "enablement_ready": all(hard_checks.values()),
        "hard_checks": hard_checks,
        "blockers": plan["blockers"],
        "created_utc": release.utc_now(),
    }
    gate = _seal(gate, "gate_sha256")
    _write_json(root / "plan" / "release-gate.json", gate, exclusive=True)
    return {
        "decision": "prepared_disabled",
        "root": str(root),
        "purpose": bundle["purpose"],
        "intake_sha256": bundle["intake_sha256"],
        "plan_sha256": plan["plan_sha256"],
        "lock_sha256": lock["lock_sha256"],
        "gate_sha256": gate["gate_sha256"],
        "enablement_ready": gate["enablement_ready"],
        "frame_count": frame_count,
        "canonical": canonical,
        "profile_id": profile["profile_id"],
        "surface_gates": surface_gates,
    }


def _load_plan(root: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    return release._load_plan(root, plan_schema=SCHEMA_PLAN, lock_schema=SCHEMA_LOCK,
                              gate_schema=SCHEMA_GATE)


def preflight(root: Path, registry_path: Path | None = None,
              claim_store: Path = DEFAULT_CLAIM_STORE) -> dict[str, Any]:
    root = root.resolve()
    plan, lock, gate = _load_plan(root)
    registry = Path(registry_path) if registry_path is not None else \
        Path(lock["registry"]["path"])
    bundle = verify_bundle(Path(plan["intake"]["path"]), registry,
                           expected_purpose=plan["purpose"])
    checks: list[dict[str, Any]] = []

    def add(name: str, ok: bool, detail: Any = None) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    add("intake_seal", bundle["intake_sha256"] == plan["intake"]["intake_sha256"],
        {"recorded": plan["intake"]["intake_sha256"],
         "fresh": bundle["intake_sha256"]})
    add("intake_frames", bundle["frame_count"] == plan["input"]["image_count"] and
        bundle["frames"] == plan["input"]["frames"])
    add("intake_canonical", bundle["canonical"] == plan["identity"]["canonical"])
    add("launcher_identity", plan["intake"].get("launcher_sha256") ==
        subset.sha256_file(Path(release.win_job.__file__)))
    add("cpu_executor_identity", plan["intake"].get("cpu_executor_sha256") ==
        subset.sha256_file(Path(release.CPU_EXECUTOR)))
    add("input_tree", tree_digest(Path(plan["input"]["root"])) ==
        plan["input"]["tree_sha256"], plan["input"]["tree_sha256"])
    add("evaluation_tree", tree_digest(Path(plan["evaluation"]["root"])) ==
        plan["evaluation"]["tree_sha256"], plan["evaluation"]["tree_sha256"])
    frames_path = Path(plan["input"]["root"]) / "frames.json"
    frames = _load_json(frames_path, "frames_missing", "subset frames")
    images = sorted(path.name for path in
                    (Path(plan["input"]["root"]) / plan["input"]["images"]).iterdir()
                    if path.is_file())
    add("exact_frozen_frames", frames == plan["input"]["frames"] and
        len(frames) == plan["input"]["image_count"] and images == sorted(frames),
        {"frames": len(frames), "images": len(images)})
    screen_policy, screen_problems = _screen_policy_problems(plan)
    add("capture_screen_policy", not screen_problems,
        {"problems": screen_problems, "policy_present": screen_policy is not None})
    screen_wrapper: dict[str, Any] | None = None
    if screen_policy is not None and not screen_problems:
        screen_wrapper, screen_problems = _screen_evidence(plan, root, screen_policy)
    add("capture_screen_evidence", not screen_problems,
        {"problems": screen_problems})
    screen_summary: dict[str, Any]
    if screen_wrapper is None:
        screen_summary = {"decision": "not_run", "preflight_only": True,
                          "claim_accounting": (screen_policy or {}).get(
                              "claim_accounting")}
        add("capture_screen", False, screen_summary)
    else:
        report = screen_wrapper["report"]
        screen_summary = {
            "decision": report["decision"],
            "reason": report["reason"],
            "confidence": report["confidence"],
            "decision_basis": report["decision_basis"],
            "report_path": str((root / screen_policy["report_path"]).resolve()),
            "evidence_sha256": screen_wrapper["evidence_sha256"],
            "report_measurement_sha256": report["measurement_sha256"],
            "elapsed_seconds": report["elapsed_seconds"],
            "budget_seconds": screen_policy["budget_seconds"],
            "claim_accounting": screen_policy["claim_accounting"],
            "preflight_only": True,
        }
        add("capture_screen", report["decision"] == "matchable", screen_summary)
        order = [item.get("phase") for item in plan.get("release_order", [])]
        timeouts = ((plan.get("timeouts") or {}).get("timeouts") or {})
        accounting = screen_policy["claim_accounting"]
        add("capture_screen_claim_accounting",
            accounting.get("phase") == "preflight_before_claim" and
            accounting.get("claim_created_before_screen") is False and
            accounting.get("claim_created_by_screen") is False and
            accounting.get("in_release_order") is False and
            accounting.get("in_release_timeouts") is False and
            accounting.get("excluded_from_measured_claim_budget") is True and
            "capture_screen" not in order and
            not any("capture_screen" in str(key) for key in timeouts),
            {"capture_screen_in_release_order": "capture_screen" in order,
             "capture_screen_in_timeouts": any("capture_screen" in str(key)
                                               for key in timeouts)})
    add("reference_frame", _load_json(Path(plan["evaluation"]["reference"]),
                                      "reference_missing", "reference").get(
        "selected_frames") == plan["input"]["frames"])
    run_root = root / "run"
    add("run_root_fresh", not run_root.exists() or not any(run_root.iterdir()),
        {"path": str(run_root)})

    profile_path = Path(plan["profile"]["path"])
    if profile_path.is_file():
        add("profile_hash", subset.sha256_file(profile_path) == plan["profile"]["sha256"])
        try:
            current_profile, base = release._profile_and_base(profile_path)
            pins = release._check_tools(current_profile, base)
            add("profile_tools", all(item["ok"] for item in pins))
            add("profile_id", current_profile["profile_id"] == plan["profile"]["profile_id"])
            _verify_profile_contract(current_profile, load_intake(Path(
                plan["intake"]["path"])), plan["input"]["image_count"], base)
            add("profile_intake_contract", True)
            used_tools = _verify_used_tools(plan, current_profile, base)
            add("used_tools", True, used_tools)
            seconds = release.validate_timeout_hierarchy(current_profile)
            add("timeout_hierarchy", seconds["timeout_sha256"] ==
                plan["timeouts"]["timeout_sha256"])
            spec_path = Path(plan["release_spec"]["path"])
            spec_ok = spec_path.is_file() and \
                subset.sha256_file(spec_path) == plan["release_spec"]["sha256"]
            add("release_spec_sha256", spec_ok,
                {"path": str(spec_path), "expected": plan["release_spec"]["sha256"]})
            if spec_ok:
                resolved_spec = release._resolved_spec(spec_path)
                release._workflow_call(workflow.load_reference, resolved_spec)
                dispatch = release.validate_dispatch_contract(
                    plan, current_profile, resolved_spec, root=root, run_root=run_root)
                add("dispatch_contract", dispatch["decision"] == "pass",
                    {"dispatch_sha256": dispatch["dispatch_sha256"],
                     "phases": sorted(dispatch["phases"])})
        except release.ReleaseRefusal as exc:
            add("profile_tools", False, {"code": exc.code, "reason": exc.reason,
                                         "details": exc.details})
    else:
        add("profile_hash", False, {"missing": str(profile_path)})

    base_plan_path = Path(plan["base_plan"]["path"])
    base_ok = base_plan_path.is_file() and \
        subset.sha256_file(base_plan_path) == plan["base_plan"]["sha256"]
    add("base_plan_sha256", base_ok, {"path": str(base_plan_path)})
    if base_ok:
        try:
            base_document = _load_json(base_plan_path, "base_plan_invalid",
                                       "base plan")
            fresh_rgb = _validate_rgb_only_cpu_commands(
                base_document, Path(plan["input"]["root"]),
                Path(plan["evaluation"]["root"]))
            add("rgb_only_cpu_argv", fresh_rgb["clean"])
            add("rgb_policy_binding",
                isinstance(plan.get("rgb_policy"), dict) and
                plan["rgb_policy"].get("commands_sha256") ==
                fresh_rgb["commands_sha256"])
        except release.ReleaseRefusal as exc:
            add("rgb_only_cpu_argv", False,
                {"code": exc.code, "reason": exc.reason, "details": exc.details})
    else:
        add("rgb_only_cpu_argv", False, {"missing": str(base_plan_path)})

    try:
        current_identity = release._claim_identity(
            registry, Path(lock["admission"]["path"]), claim_store,
            expected_dataset=plan["identity"]["canonical"]["dataset"],
            expected_scene=plan["identity"]["canonical"]["scene"],
            require_authoritative_store=plan["purpose"] == "capture")
        add("admission_identity", current_identity["canonical"] ==
            plan["identity"]["canonical"] and
            current_identity["admission_record_sha256"] ==
            plan["identity"]["admission_record_sha256"])
        add("claim_absent", current_identity["claim_absent"])
        add("claim_identity", current_identity["claim_key"] ==
            plan["identity"]["claim_key"])
    except release.ReleaseRefusal as exc:
        add("admission_identity", False, {"code": exc.code, "reason": exc.reason,
                                          "details": exc.details})
        add("claim_absent", False)

    native_argv = plan["native_argv"]
    try:
        fresh_argv = release.validate_native_argv(
            native_argv["rendered"], Path(plan["input"]["root"]), root / "run",
            plan["commands"]["native_align"], expected_frames=plan["input"]["image_count"])
        add("native_argv_guard", fresh_argv["guard_present"] and
            fresh_argv["max_images"] == plan["input"]["image_count"])
    except release.ReleaseRefusal as exc:
        add("native_argv_guard", False, {"code": exc.code, "reason": exc.reason})
    try:
        fresh_dense = release.validate_native_dense_argv(
            plan["native_dense_argv"]["rendered"], Path(plan["input"]["root"]),
            root / "run", plan["commands"]["native_dense"])
        add("native_dense_argv", fresh_dense["supervisor_workload_args_match"])
    except release.ReleaseRefusal as exc:
        add("native_dense_argv", False, {"code": exc.code, "reason": exc.reason})
    try:
        fresh_calibration = release.validate_no_calibration_feed(
            plan["commands"], Path(plan["evaluation"]["root"]), Path(plan["input"]["root"]))
        add("no_calibration_feed", fresh_calibration["clean"])
    except release.ReleaseRefusal as exc:
        add("no_calibration_feed", False, {"code": exc.code, "reason": exc.reason})
    try:
        fresh_receipts = release.validate_cpu_receipt_paths(plan["commands"], root / "run")
        add("cpu_receipts_separate", fresh_receipts["distinct"])
    except release.ReleaseRefusal as exc:
        add("cpu_receipts_separate", False, {"code": exc.code, "reason": exc.reason})
    try:
        fresh_post = release.validate_post_score_contract(
            plan["native_dense_argv"]["rendered"],
            plan["post_score_handoff"]["preserve_command"], root / "run")
        add("post_score_contract", fresh_post["post_score_adopts_verified_geometry"])
    except release.ReleaseRefusal as exc:
        add("post_score_contract", False, {"code": exc.code, "reason": exc.reason})
    gates = plan["gates"]
    add("camera_gate_policy", gates["camera"] == {
        **FROZEN_CAMERA_GATES, "registered_images_min": plan["input"]["image_count"]})
    add("surface_gate_frozen", gates["surface"] == subset.FULL_TRUTH_GATES)
    add("gate_disabled", gate.get("decision") == "disabled" and gate.get("enabled") is False)
    add("gate_ready", gate.get("enablement_ready") is True,
        {"hard_checks": gate.get("hard_checks")})
    order = [item.get("phase") for item in plan.get("release_order", [])]
    try:
        order_ok = order.index("comparison") < order.index("preserve") < order.index("blender")
    except ValueError:
        order_ok = False
    add("post_score_after_comparison", order_ok)
    add("post_score_scheduled",
        plan["post_score_handoff"]["status"] == "scheduled_after_surface_gate")
    add("same_rgb", plan.get("same_rgb", {}).get("same_rgb") is True)

    decision = "pass" if all(item["ok"] for item in checks) else "refuse"
    document = {
        "schema": SCHEMA_PREFLIGHT,
        "decision": decision,
        "root": str(root),
        "intake_sha256": plan["intake"]["intake_sha256"],
        "plan_sha256": plan["plan_sha256"],
        "lock_sha256": lock["lock_sha256"],
        "gate_sha256": gate["gate_sha256"],
        "checks": checks,
        "failed": [item["name"] for item in checks if not item["ok"]],
        "capture_screen": screen_summary,
        "real_execution_enabled": False,
        "children_started": 0,
        "claims_created": 0,
        "created_utc": release.utc_now(),
    }
    document = _seal(document, "preflight_sha256")
    target = root / "plan" / "preflight.json"
    if target.exists():
        existing = _load_sealed(target, "preflight_invalid", "preflight",
                                "preflight_sha256")
        if existing.get("plan_sha256") != plan["plan_sha256"] or \
                existing.get("decision") != document["decision"]:
            _refuse("preflight_exists", "a different preflight already exists",
                    phase="preflight")
        return existing
    _write_json(target, document, exclusive=True)
    return document


def dry_run(root: Path, registry_path: Path | None = None,
            claim_store: Path = DEFAULT_CLAIM_STORE) -> dict[str, Any]:
    root = root.resolve()
    plan, lock, gate = _load_plan(root)
    pre = preflight(root, registry_path, claim_store)
    if pre.get("decision") != "pass":
        _refuse("preflight_failed", "preflight did not pass", phase="dry-run",
                failed=pre.get("failed"))
    document = {
        "schema": SCHEMA_DRY_RUN,
        "decision": "dry_run_ready_disabled",
        "root": str(root),
        "intake_sha256": plan["intake"]["intake_sha256"],
        "plan_sha256": plan["plan_sha256"],
        "lock_sha256": lock["lock_sha256"],
        "gate_sha256": gate["gate_sha256"],
        "preflight_sha256": pre["preflight_sha256"],
        "release_order": plan["release_order"],
        "commands": plan["commands"],
        "native_argv": plan["native_argv"],
        "native_dense_argv": plan["native_dense_argv"],
        "calibration_feed": plan["calibration_feed"],
        "same_rgb": plan["same_rgb"],
        "gates": plan["gates"],
        "post_score_handoff": plan["post_score_handoff"],
        "real_execution_enabled": False,
        "children_started": 0,
        "claims_created": 0,
        "created_utc": release.utc_now(),
    }
    document = _seal(document, "dry_run_sha256")
    target = root / "plan" / "dry-run.json"
    if target.exists():
        existing = _load_sealed(target, "dry_run_invalid", "dry run", "dry_run_sha256")
        if existing.get("plan_sha256") != plan["plan_sha256"]:
            _refuse("dry_run_exists", "a different dry run already exists",
                    phase="dry-run")
        return existing
    _write_json(target, document, exclusive=True)
    return document


def enable(root: Path, *, enabled: bool, reviewed_intake_sha256: str,
           registry_path: Path | None = None,
           claim_store: Path = DEFAULT_CLAIM_STORE) -> dict[str, Any]:
    if not enabled:
        _refuse("real_execution_disabled",
                "enable requires the explicit --enable-real-execution flag", phase="enable")
    if not isinstance(reviewed_intake_sha256, str) or \
            not re.fullmatch(r"[0-9a-f]{64}", reviewed_intake_sha256):
        _refuse("reviewed_intake_missing",
                "enable requires --reviewed-intake-sha256 with the reviewed 64-hex intake hash",
                phase="enable")
    root = root.resolve()
    plan, lock, gate = _load_plan(root)
    if reviewed_intake_sha256 != plan["intake"]["intake_sha256"]:
        _refuse("reviewed_intake_mismatch",
                "the reviewed intake hash does not match this sealed plan",
                phase="enable", expected=plan["intake"]["intake_sha256"],
                actual=reviewed_intake_sha256)
    if gate.get("decision") != "disabled":
        _refuse("gate_not_disabled", "the release gate is not in the disabled state",
                phase="enable")
    if gate.get("enablement_ready") is not True:
        _refuse("gate_not_ready",
                "the sealed gate did not pass every pre-enablement hard check",
                phase="enable", hard_checks=gate.get("hard_checks"))
    pre = preflight(root, registry_path, claim_store)
    if pre.get("decision") != "pass":
        _refuse("preflight_failed", "preflight did not pass", phase="enable",
                failed=pre.get("failed"))
    dry = dry_run(root, registry_path, claim_store)
    if dry.get("decision") != "dry_run_ready_disabled":
        _refuse("dry_run_failed", "dry run did not pass", phase="enable")
    target = root / "plan" / "release-enablement.json"
    if target.exists():
        _refuse("already_enabled", "a one-shot enablement already exists",
                phase="enable", path=str(target))
    document = {
        "schema": SCHEMA_ENABLEMENT,
        "decision": "enabled",
        "enabled": True,
        "one_shot": True,
        "purpose": plan["purpose"],
        "nonce": uuid.uuid4().hex,
        "reviewed_intake_sha256": reviewed_intake_sha256,
        "release_plan_sha256": plan["plan_sha256"],
        "release_lock_sha256": lock["lock_sha256"],
        "release_gate_sha256": gate["gate_sha256"],
        "preflight_sha256": pre["preflight_sha256"],
        "dry_run_sha256": dry["dry_run_sha256"],
        "claim_key": plan["identity"]["claim_key"],
        "claim_path": plan["identity"]["claim_path"],
        "authorized_phases": [item["phase"] for item in plan["release_order"]],
        "post_score_handoff": True,
        "created_utc": release.utc_now(),
        "note": "Parent-owned one-shot enablement. It does not create the attempt claim; "
                "the run creates it atomically before the first child.",
    }
    document = _seal(document, "enablement_sha256")
    _write_json(target, document, exclusive=True)
    return document


def run(root: Path, *, enabled: bool, enablement_path: Path,
        claim_store: Path | None = None) -> dict[str, Any]:
    root = root.resolve()
    plan, _, _ = _load_plan(root)
    store = Path(claim_store) if claim_store is not None else Path(plan["identity"]["claim_store"])
    purpose = plan["purpose"]
    runner = release.ReleaseRunner(
        root, claim_store=store,
        plan_schema=SCHEMA_PLAN, lock_schema=SCHEMA_LOCK, gate_schema=SCHEMA_GATE,
        preflight_fn=preflight,
        require_authoritative_store=purpose == "capture",
        result_schema=SCHEMA_RESULT,
        claim_mode=purpose,
        gpu_workloads=2 if purpose == "capture" else 0,
        result_real_execution_enabled=purpose == "capture",
        frame_count=plan["input"]["image_count"] if "image_count" in plan["input"] else None,
    )
    return runner.execute(enabled=enabled, enablement_path=enablement_path)


def _load_sealed(path: Path, code: str, what: str, field: str) -> dict[str, Any]:
    document = _load_json(path, code, what)
    if not isinstance(document, dict):
        _refuse(code, f"{what} must be an object")
    _verify_seal(document, field, f"{code}_tampered")
    return document


def verify(root: Path) -> dict[str, Any]:
    root = root.resolve()
    plan, lock, gate = _load_plan(root)
    run_root = root / "run"
    result_path = run_root / "result.json"
    bundle = verify_bundle(Path(plan["intake"]["path"]), Path(lock["registry"]["path"]),
                           expected_purpose=plan["purpose"])
    if bundle["intake_sha256"] != plan["intake"]["intake_sha256"]:
        _refuse("intake_changed", "the intake changed after the plan was sealed",
                phase="verify")
    if not result_path.is_file():
        pre = _load_sealed(root / "plan" / "preflight.json", "preflight_invalid",
                           "preflight", "preflight_sha256")
        dry = _load_sealed(root / "plan" / "dry-run.json", "dry_run_invalid",
                           "dry run", "dry_run_sha256")
        return {
            "schema": SCHEMA_VERIFY,
            "verified": True,
            "status": "prepared_disabled",
            "intake_sha256": plan["intake"]["intake_sha256"],
            "plan_sha256": plan["plan_sha256"],
            "lock_sha256": lock["lock_sha256"],
            "gate_sha256": gate["gate_sha256"],
            "preflight_sha256": pre["preflight_sha256"],
            "dry_run_sha256": dry["dry_run_sha256"],
            "claims_created": 0,
            "created_utc": release.utc_now(),
        }
    result = _load_sealed(result_path, "result_invalid", "run result", "result_sha256")
    if result.get("schema") != SCHEMA_RESULT:
        _refuse("result_invalid", "the run result has the wrong schema",
                phase="verify", expected=SCHEMA_RESULT, actual=result.get("schema"))
    checks: list[dict[str, Any]] = []

    def add(name: str, ok: bool, detail: Any = None) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    profile_path = Path(plan["profile"]["path"])
    add("profile_hash", profile_path.is_file() and
        subset.sha256_file(profile_path) == plan["profile"]["sha256"])
    try:
        current_profile, profile_base = release._profile_and_base(profile_path)
        pins = release._check_tools(current_profile, profile_base)
        add("profile_tools", all(item["ok"] for item in pins))
        try:
            _verify_profile_contract(current_profile,
                                     load_intake(Path(plan["intake"]["path"])),
                                     plan["input"]["image_count"], profile_base)
            add("profile_policy", True)
            _verify_used_tools(plan, current_profile, profile_base)
            add("used_tools", True)
        except release.ReleaseRefusal as exc:
            add("profile_policy", False,
                {"code": exc.code, "reason": exc.reason, "details": exc.details})
    except release.ReleaseRefusal as exc:
        add("profile_tools", False, {"code": exc.code, "reason": exc.reason})
    add("result_plan", result.get("release_plan_sha256") == plan["plan_sha256"])
    add("result_lock", result.get("release_lock_sha256") == lock["lock_sha256"])
    add("result_purpose", result.get("real_execution_enabled") ==
        (plan["purpose"] == "capture"))
    attempt = result.get("attempt") or {}
    claim_path = Path(str(attempt.get("path", "")))
    add("attempt_file", claim_path.is_file() and
        subset.sha256_file(claim_path) == attempt.get("file_sha256"))
    for name, arm in (result.get("arm_results") or {}).items():
        align = arm.get("align") or {}
        add(f"align_tree:{name}", Path(align.get("path", "")).is_dir() and
            tree_digest(Path(align.get("path"))) == align.get("tree_sha256"))
        if align.get("executor_receipt"):
            add(f"align_executor:{name}", subset.sha256_file(
                Path(align["executor_receipt"])) == align.get("executor_receipt_sha256"))
            add(f"align_receipt_tree:{name}", tree_digest(
                Path(align["executor_receipt"]).parent) ==
                align.get("executor_receipt_tree_sha256"))
        dense = arm.get("dense") or {}
        add(f"dense_tree:{name}", Path(dense.get("path", "")).is_dir() and
            tree_digest(Path(dense.get("path"))) == dense.get("tree_sha256"))
        if dense.get("executor_receipt"):
            add(f"dense_executor:{name}", subset.sha256_file(
                Path(dense["executor_receipt"])) == dense.get("executor_receipt_sha256"))
            add(f"dense_receipt_tree:{name}", tree_digest(
                Path(dense["executor_receipt"]).parent) ==
                dense.get("executor_receipt_tree_sha256"))
        mesh = Path(dense.get("path", "")) / "mesh.ply"
        add(f"dense_mesh:{name}", mesh.is_file() and
            subset.sha256_file(mesh) == dense.get("artifact_sha256"))
        producer = dense.get("producer_identity") or {}
        if producer:
            baseline = producer.get("baseline") or {}
            add(f"producer_baseline:{name}", Path(baseline.get("path", "")).is_file() and
                subset.sha256_file(Path(baseline["path"])) == baseline.get("sha256"))
        camera = arm.get("camera") or {}
        add(f"camera_report:{name}", Path(camera.get("report", "")).is_file() and
            subset.sha256_file(Path(camera["report"])) == camera.get("report_sha256"))
    comparison = result.get("comparison") or {}
    add("comparison", Path(comparison.get("path", "")).is_file() and
        subset.sha256_file(Path(comparison.get("path"))) == comparison.get("sha256"))
    qualified = run_root / "qualified.json"
    add("qualified", qualified.is_file())
    post_score = result.get("post_score") or {}
    if post_score:
        preserve = post_score.get("preserve") or {}
        add("post_score_after_surface_gate",
            post_score.get("executed_after_surface_gate") is True)
        add("preserve_tree", Path(preserve.get("path", "")).is_dir() and
            tree_digest(Path(preserve.get("path"))) == preserve.get("tree_sha256"))
        add("preserve_mesh", Path(preserve.get("path", "")).is_dir() and
            (Path(preserve["path"]) / "mesh.ply").is_file() and
            subset.sha256_file(Path(preserve["path"]) / "mesh.ply") ==
            preserve.get("mesh_sha256"))
        add("preserve_glb", Path(preserve.get("path", "")).is_dir() and
            (Path(preserve["path"]) / "model.glb").is_file() and
            subset.sha256_file(Path(preserve["path"]) / "model.glb") ==
            preserve.get("glb_sha256"))
        blender = post_score.get("blender") or {}
        add("blender_report", Path(blender.get("report_path", "")).is_file() and
            subset.sha256_file(Path(blender["report_path"])) == blender.get("report_sha256"))
    return {
        "schema": SCHEMA_VERIFY,
        "verified": all(item["ok"] for item in checks),
        "status": "completed",
        "intake_sha256": plan["intake"]["intake_sha256"],
        "plan_sha256": plan["plan_sha256"],
        "lock_sha256": lock["lock_sha256"],
        "gate_sha256": gate["gate_sha256"],
        "result_sha256": result["result_sha256"],
        "checks": checks,
        "failed": [item["name"] for item in checks if not item["ok"]],
        "created_utc": release.utc_now(),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(target: argparse.ArgumentParser) -> None:
        target.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
        target.add_argument("--claim-store", type=Path, default=DEFAULT_CLAIM_STORE)

    prep = sub.add_parser("prepare", help="verify, seal and plan one intake; never execute")
    prep.add_argument("--intake", type=Path, required=True)
    prep.add_argument("--root", type=Path, required=True)
    prep.add_argument("--rehearsal", action="store_true",
                      help="accept only a disposable synthetic rehearsal intake")
    common(prep)

    pre = sub.add_parser("preflight", help="re-verify every sealed identity and dispatch input")
    pre.add_argument("--root", type=Path, required=True)
    common(pre)

    dry = sub.add_parser("dry-run", help="render the sealed plan without starting a child")
    dry.add_argument("--root", type=Path, required=True)
    common(dry)

    en = sub.add_parser("enable", help="parent-owned one-shot enablement; no claim")
    en.add_argument("--root", type=Path, required=True)
    en.add_argument("--enable-real-execution", action="store_true")
    en.add_argument("--reviewed-intake-sha256", required=True)
    common(en)

    run_parser = sub.add_parser("run", help="execute the sealed one-shot path")
    run_parser.add_argument("--root", type=Path, required=True)
    run_parser.add_argument("--enable-real-execution", action="store_true")
    run_parser.add_argument("--enablement", type=Path, required=True)
    run_parser.add_argument("--claim-store", type=Path)

    verify_parser = sub.add_parser("verify", help="rehash a prepared or completed intake path")
    verify_parser.add_argument("--root", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            result = prepare(args.root, args.intake, args.registry, args.claim_store,
                             rehearsal=args.rehearsal)
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0
        if args.command == "preflight":
            result = preflight(args.root, args.registry, args.claim_store)
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0 if result.get("decision") == "pass" else 2
        if args.command == "dry-run":
            result = dry_run(args.root, args.registry, args.claim_store)
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0
        if args.command == "enable":
            result = enable(args.root, enabled=args.enable_real_execution,
                            reviewed_intake_sha256=args.reviewed_intake_sha256,
                            registry_path=args.registry, claim_store=args.claim_store)
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0
        if args.command == "run":
            result = run(args.root, enabled=args.enable_real_execution,
                         enablement_path=args.enablement, claim_store=args.claim_store)
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0
        if args.command == "verify":
            result = verify(args.root)
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0 if result.get("verified") else 1
    except (release.ReleaseRefusal, subset.ReleaseError) as exc:
        print(json.dumps({"decision": "refuse", "code": exc.code, "reason": exc.reason,
                          "phase": getattr(exc, "phase", "preflight"),
                          "details": exc.details}, indent=2, sort_keys=True))
        return 2
    except release.StageFailure as exc:
        print(json.dumps({"decision": "fail", "code": exc.code, "reason": exc.reason,
                          "phase": exc.phase, "details": exc.details},
                         indent=2, sort_keys=True))
        return 1
    parser.error("unknown command")
    return 2


if __name__ == "__main__":
    sys.exit(main())
