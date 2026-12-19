#!/usr/bin/env python3
"""One-shot live synthetic qualification of the Windows supervisor and native RGB path.

This entry is deliberately narrow.  It qualifies exactly one native A770 arm on
the frozen W5 synthetic development control (``hull-bandlimited-arc24-v1``): the
exact RGB tree is copied byte-identically, the native ``align`` and ``reconstruct``
stages run only through the pinned ``arcmesh_supervisor_launch`` monitor path,
camera admission is applied against the synthetic analytic reference, and the
native mesh is scored by the frozen truth evaluator.  Only after a passing camera
gate and an independent pre-dense revalidation can the dense stage start.  CPU
Preserve is a separate, CPU-only geometry-to-texture handoff used only when the
frozen truth score justifies it; Blender then imports the resulting GLB.

It never enables benchmark real execution, never reads a real or held-out
capture, never retries a stage, and never deletes an existing path.

Commands:
    python tools/native_qualification.py prepare --root DIR --profile PROFILE
    python tools/native_qualification.py run --root DIR
    python tools/native_qualification.py inspect --root DIR
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import benchmark_profile as profiles  # noqa: E402
from artifact_identity import canonical_json, sha256_file, tree_digest, tree_files  # noqa: E402
from score_w2_mesh import read_ply  # noqa: E402

SCHEMA_PROFILE = "arcmesh-native-qualification-profile-v1"
SCHEMA_PREDECLARATION = "arcmesh-native-qualification-predeclaration-v1"
SCHEMA_RESULTS = "arcmesh-native-qualification-results-v1"
SCHEMA_CAMERA_GATE = "arcmesh-native-camera-gate-v1"
SCHEMA_DENSE_GATE = "arcmesh-native-dense-gate-v1"

W5_ROOT = Path("D:/ARCMesh/W5-benchmark-qualification-20261208T173402Z")
W5_FIXTURE = W5_ROOT / "fixture"
W5_INPUT = W5_FIXTURE / "input"
W5_EVALUATION = W5_FIXTURE / "evaluation"
W5_DEFINITION = W5_FIXTURE / "fixture" / "definition.json"
W5_INPUT_TREE = "1137164223d16c6e20260f318b4af653c57cc0854eb522fa4d2fd2e855d92847"
W5_REFERENCE_SHA = "6ceb8ae11b071c2df08a8ab1e9b5f3fbf31d751f3bbd7fe93a76f64e3a57594a"
W5_TRUTH_SHA = "83012e06b1107a50ae694a1766a037da9021ac81520f9a691aece941c4c18723"
W5_DEFINITION_SHA = "488939cceb091c9bc768dd4661aa78f7616475286c8958798aa60bfb03c38d26"
W5_DEFINITION_SEAL = "cee0ec271913962d2f49066cd95a006827b9d2aeb6a46a7b3a5b777517135faa"
W5_FIXTURE_ID = "hull-bandlimited-arc24-v1"
CANONICAL_LEASE = "Global\\ARCMeshW4MonitoredJobLease"
CAMERA_GATE_FIELDS = (
    ("focal_error_pct", "focal_error_pct_max"),
    ("principal_point_error_px", "principal_point_error_px_max"),
    ("center_rms_mm", "center_rms_mm_max"),
    ("rotation_p90_deg", "rotation_p90_deg_max"),
)
W5_PROVENANCE_FILES = (
    "REPORT.md",
    "predeclaration.json",
    "cpu-capabilities.json",
    "qualification/qualification-results.json",
    "qualification/qualification-gate.json",
    "qualification/camera-report.json",
    "qualification/REPORT.md",
)


class QualificationError(Exception):
    def __init__(self, code: str, reason: str, **details: Any) -> None:
        super().__init__(reason)
        self.code = code
        self.reason = reason
        self.details = details


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def load_json(path: Path, code: str, what: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except OSError as exc:
        raise QualificationError(code, f"cannot read {what}: {exc}", path=str(path)) from exc
    except json.JSONDecodeError as exc:
        raise QualificationError(code, f"{what} is not valid JSON: {exc}", path=str(path)) from exc


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_exclusive_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")
    descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        remaining = memoryview(data)
        while remaining:
            written = os.write(descriptor, remaining)
            if written <= 0:
                raise OSError(f"short write while creating {path}")
            remaining = remaining[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def verify_seal(document: dict, field: str, code: str) -> str:
    payload = {key: value for key, value in document.items() if key != field}
    expected = hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
    if document.get(field) != expected:
        raise QualificationError(code, f"{field} does not match the document content")
    return expected


def file_identity(path: Path) -> dict[str, Any]:
    return {"path": str(path.resolve()), "bytes": path.stat().st_size,
            "sha256": sha256_file(path)}


def require(condition: bool, code: str, reason: str, **details: Any) -> None:
    if not condition:
        raise QualificationError(code, reason, **details)


def process_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return False
    try:
        code = ctypes.c_ulong()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return False
        return code.value == 259  # STILL_ACTIVE
    finally:
        kernel32.CloseHandle(handle)


def runtime_environment() -> dict[str, str]:
    handoff = Path("D:/ARCMesh/dev-handoff-20261208T062202Z")
    runtime = handoff / "runtime"
    oneapi = Path("C:/Program Files (x86)/Intel/oneAPI/2026.1/bin")
    for path in (runtime, oneapi):
        require(path.is_dir(), "runtime_missing", f"required runtime directory is missing: {path}")
    prefix = f"{runtime};{oneapi}"
    env = dict(os.environ)
    current = env.get("PATH") or env.get("Path") or ""
    combined = prefix + ((";" + current) if current else "")
    env["PATH"] = combined
    env["Path"] = combined
    return env


def tool_status(profile: dict, base: Path) -> list[dict[str, Any]]:
    status = profiles.check_tools(profile, base)
    require(all(item["ok"] for item in status), "profile_tool_mismatch",
            "pinned tool hashes do not match", tools=status)
    return status


def build_context(root: Path, profile: dict, base: Path, *, arm_run: Path | None = None,
                  workload: str | None = None) -> dict[str, str]:
    context: dict[str, str] = {
        "python": sys.executable,
        "input": (root / "input").as_posix(),
        "align": (root / "arm-align" / "align").as_posix(),
        "dense": (root / "arm-dense" / "dense").as_posix(),
        "preserve": (root / "preserve" / "run").as_posix(),
        "run": (arm_run or root).as_posix(),
        "lease": profile["supervisor"]["lease"],
    }
    if workload is not None:
        context["workload"] = workload
    for name in profile["tools"]:
        context[f"tool.{name}"] = profiles.tool_path(profile, base, name).as_posix()
    context["build_dir"] = profiles.tool_path(
        profile, base, profile["supervisor"]["build_dir_from"]).parent.as_posix()
    return context


def render_commands(root: Path, profile: dict, base: Path) -> dict[str, Any]:
    align_context = build_context(root, profile, base,
                                  arm_run=root / "arm-align", workload="Align")
    align_context["native_args"] = profiles.native_arg_string(
        profile["stages"]["native_align"], align_context, "native_align")
    align_command = profiles.render_command(
        profile["stages"]["native_align"]["command"], align_context, "native_align command")

    dense_context = build_context(root, profile, base,
                                  arm_run=root / "arm-dense", workload="Reconstruct")
    dense_context["native_args"] = profiles.native_arg_string(
        profile["stages"]["native_dense"], dense_context, "native_dense")
    dense_command = profiles.render_command(
        profile["stages"]["native_dense"]["command"], dense_context, "native_dense command")

    base_context = build_context(root, profile, base)
    preserve_command = profiles.render_command(
        profile["stages"]["cpu_preserve"]["command"], base_context, "cpu_preserve command")
    blender_native = profiles.render_command(
        profile["stages"]["blender_native"]["command"], base_context, "blender_native command")
    blender_preserve = profiles.render_command(
        profile["stages"]["blender_preserve"]["command"], base_context, "blender_preserve command")
    return {
        "native_align_args": align_context["native_args"],
        "native_align_supervisor": align_command,
        "native_dense_args": dense_context["native_args"],
        "native_dense_supervisor": dense_command,
        "cpu_preserve": preserve_command,
        "blender_native": blender_native,
        "blender_preserve": blender_preserve,
    }


def validate_profile(profile: Any, base: Path) -> None:
    require(isinstance(profile, dict) and profile.get("schema") == SCHEMA_PROFILE,
            "profile_invalid", f"profile schema must be {SCHEMA_PROFILE!r}")
    require(profile.get("kind") == "synthetic-native-qualification" and
            profile.get("execution") == "live-synthetic-qualification",
            "profile_invalid", "profile must be the synthetic native live qualification")
    require(profile.get("real_execution_enabled") is False, "profile_enabled",
            "the profile must keep benchmark real execution disabled")
    for block, fields in ((profile.get("input"), ("images", "frames")),
                          (profile.get("evaluation"), ("reference", "truth"))):
        require(isinstance(block, dict), "profile_invalid", "input/evaluation block is missing")
        for field in fields:
            require(isinstance(block.get(field), str) and block[field],
                    "profile_invalid", f"missing {field}")
    gates = (profile.get("camera_admission") or {}).get("gates")
    require(isinstance(gates, dict), "profile_invalid", "camera_admission.gates is missing")
    for field in ("registered_images_min", "focal_error_pct_max",
                  "principal_point_error_px_max", "center_rms_mm_max",
                  "rotation_p90_deg_max"):
        value = gates.get(field)
        require(not isinstance(value, bool) and isinstance(value, (int, float)) and value > 0,
                "profile_invalid", f"camera gate {field} must be positive")
    tools = profile.get("tools")
    require(isinstance(tools, dict) and tools, "profile_invalid", "tools are missing")
    for name, entry in tools.items():
        require(isinstance(entry, dict) and isinstance(entry.get("path"), str) and
                isinstance(entry.get("sha256"), str),
                "profile_invalid", f"tool {name!r} needs path and sha256")
        profiles.tool_path(profile, base, name)  # validates the path shape
    supervisor = profile.get("supervisor")
    require(isinstance(supervisor, dict) and supervisor.get("tool") in tools,
            "profile_invalid", "supervisor.tool is missing")
    require(supervisor.get("lease") == CANONICAL_LEASE, "profile_invalid",
            "supervisor lease must be the one canonical named lease")
    require(supervisor.get("receipt_schema") == "arcmesh-supervisor-launch-v1",
            "profile_invalid", "supervisor receipt schema is wrong")
    require(supervisor.get("monitor_script_tool") in tools and
            supervisor.get("build_dir_from") in tools,
            "profile_invalid", "supervisor monitor/build tools must be pinned")
    timeout = supervisor.get("timeout_seconds")
    require(not isinstance(timeout, bool) and isinstance(timeout, int) and 1 <= timeout <= 7200,
            "profile_invalid", "supervisor.timeout_seconds must be 1..7200")
    receipt = profile.get("receipt")
    require(isinstance(receipt, dict) and
            receipt.get("schema") == "arcmesh-supervisor-launch-v1" and
            receipt.get("lease") == CANONICAL_LEASE and
            receipt.get("timeout_seconds") == timeout and
            receipt.get("phases") == ["idle", "load", "recovery"] and
            receipt.get("lanes") == ["ui", "graphics"] and
            receipt.get("max_timeouts") == 0 and receipt.get("max_errors") == 0,
            "profile_invalid", "receipt rules must bind the monitor contract")
    stages = profile.get("stages")
    require(isinstance(stages, dict), "profile_invalid", "stages are missing")
    for name in ("native_align", "native_dense"):
        stage = stages.get(name)
        require(isinstance(stage, dict) and stage.get("supervised") is True,
                "profile_invalid", f"{name} must be supervised")
        require(isinstance(stage.get("args"), list) and stage["args"],
                "profile_invalid", f"{name} needs fixed args")
        text = " ".join(str(item) for item in stage.get("command") or [])
        require("{workload}" in text and "{native_args}" in text,
                "profile_invalid", f"{name} must bind workload/native_args")
        require(stage.get("workload") in ("Align", "Reconstruct"),
                "profile_invalid", f"{name} workload is wrong")
    align = stages["native_align"]
    dense = stages["native_dense"]
    require("--output" in align["args"] and "{align}" in align["args"],
            "profile_invalid", "native_align must write {align}")
    require(align.get("artifact") == "{align}" and
            align.get("output_must_not_exist") == "{align}",
            "profile_invalid", "native_align output declaration is wrong")
    require("--run" in dense["args"] and "{dense}" in dense["args"] and
            "--model" in dense["args"] and "{align}" in dense["args"],
            "profile_invalid", "native_dense must read {align} and write {dense}")
    require(dense.get("artifact") == "{dense}/mesh.ply" and
            dense.get("output_must_not_exist") == "{dense}",
            "profile_invalid", "native_dense output declaration is wrong")
    require("--budget-seconds" in dense["args"] and "--budget-memory-mib" in dense["args"],
            "profile_invalid", "native_dense must carry explicit time and memory budgets")
    preserve = stages.get("cpu_preserve")
    require(isinstance(preserve, dict) and preserve.get("supervised") is False and
            "--adopt-geometry" in preserve.get("command", []),
            "profile_invalid", "cpu_preserve must be the CPU adopt-geometry handoff")
    for name in ("blender_native", "blender_preserve"):
        stage = stages.get(name)
        require(isinstance(stage, dict) and "--background" in stage.get("command", []),
                "profile_invalid", f"{name} must be a headless Blender stage")
    scoring = profile.get("scoring")
    require(isinstance(scoring, dict) and scoring.get("evaluator") == "surface_score" and
            scoring.get("tau_mm") == 5.0,
            "profile_invalid", "scoring must bind the frozen truth evaluator")
    require(isinstance(profile.get("preserve_justification"), dict) and
            profile["preserve_justification"].get("min_fscore") is not None,
            "profile_invalid", "preserve justification is missing")
    focal = profile.get("comparator_focal_prior")
    require(isinstance(focal, dict) and focal.get("usage", "").startswith("explicit synthetic"),
            "profile_invalid", "the synthetic comparator focal prior must be explicit")


def verify_evaluation_and_definition(root: Path) -> tuple[dict, dict, list[str]]:
    definition = load_json(root / "fixture" / "definition.json", "fixture_invalid",
                           "fixture definition")
    verify_seal(definition, "definition_sha256", "fixture_tampered")
    require(definition.get("schema") == "arcmesh-synthetic-cpu-qualification-fixture-v1",
            "fixture_invalid", "fixture schema is not the frozen synthetic control")
    require(definition.get("fixture_id") == W5_FIXTURE_ID and definition.get("kind") == "synthetic",
            "fixture_invalid", "fixture id/kind is wrong")
    require(definition.get("real_execution_enabled") is False,
            "fixture_invalid", "fixture must not enable real execution")
    require(definition.get("definition_sha256") == W5_DEFINITION_SEAL,
            "fixture_tampered", "fixture seal differs from the frozen W5 seal")
    require(sha256_file(root / "fixture" / "definition.json") == W5_DEFINITION_SHA,
            "fixture_tampered", "fixture definition file hash differs from W5")
    frames = load_json(root / "input" / "frames.json", "input_invalid", "frames list")
    require(isinstance(frames, list) and len(frames) == 24 and all(isinstance(x, str) for x in frames),
            "input_invalid", "frames list must contain the 24 declared images")
    reference = load_json(root / "evaluation" / "reference-cameras.json",
                          "evaluation_invalid", "reference cameras")
    require(reference.get("selected_frames") == frames,
            "evaluation_invalid", "reference frame order differs from the input frames")
    require(sha256_file(root / "evaluation" / "reference-cameras.json") == W5_REFERENCE_SHA,
            "evaluation_changed", "reference cameras differ from W5")
    require(sha256_file(root / "evaluation" / "truth.ply") == W5_TRUTH_SHA,
            "evaluation_changed", "truth mesh differs from W5")
    require(tree_digest(root / "input") == W5_INPUT_TREE,
            "input_changed", "input tree is not the exact W5 RGB control")
    return definition, reference, frames


def camera_gate(report: dict, gates: dict, frames: list[str], reference: dict,
                reference_sha: str, align_receipt_sha: str) -> dict[str, Any]:
    require(isinstance(report, dict) and
            report.get("schema") == "arcmesh-camera-admission-report-v1",
            "camera_report_invalid", "camera report schema is wrong")
    require(report.get("arm") == "native", "camera_report_invalid", "camera report arm is wrong")
    frame = report.get("frame")
    require(isinstance(frame, dict), "camera_report_invalid", "camera report frame is missing")
    require(frame.get("reference_sha256") == reference_sha,
            "camera_frame_mismatch", "camera report names a different reference")
    require(frame.get("image_count") == len(frames),
            "camera_frame_mismatch", "camera report frame count is wrong")
    require(frame.get("image_names_sha256") ==
            hashlib.sha256(canonical_json(frames).encode("utf-8")).hexdigest(),
            "camera_frame_mismatch", "camera report frame names are wrong")
    require(report.get("align_receipt_sha256") == align_receipt_sha,
            "camera_report_stale", "camera report does not belong to this align output")
    registered = report.get("registered_images")
    reference_images = report.get("reference_images")
    require(not isinstance(registered, bool) and isinstance(registered, int) and registered >= 0,
            "camera_report_invalid", "registered_images is malformed")
    require(not isinstance(reference_images, bool) and isinstance(reference_images, int) and
            reference_images >= 0, "camera_report_invalid", "reference_images is malformed")
    metrics: dict[str, float] = {
        "registered_images": registered,
        "reference_images": reference_images,
    }
    for field, _ in CAMERA_GATE_FIELDS:
        value = report.get(field)
        require(not isinstance(value, bool) and isinstance(value, (int, float)) and value >= 0,
                "camera_report_invalid", f"camera metric {field} is malformed")
        metrics[field] = float(value)
    failed: list[str] = []
    if registered != len(frames) or reference_images != len(frames) or \
            registered < gates["registered_images_min"]:
        failed.append("registered_images")
    for field, limit in CAMERA_GATE_FIELDS:
        if metrics[field] > gates[limit]:
            failed.append(field)
    return {
        "schema": SCHEMA_CAMERA_GATE,
        "decision": "pass" if not failed else "fail",
        "metrics": metrics,
        "gates": gates,
        "failed_gates": failed,
        "reference_focal_px": reference.get("reference_focal_px"),
        "reference_principal_point_px": reference.get("reference_principal_point_px"),
        "align_receipt_sha256": align_receipt_sha,
        "reference_sha256": reference_sha,
        "created_utc": utc_now(),
    }


def find_monitor_summary(run_root: Path) -> Path:
    candidates = sorted(run_root.glob("*/summary.json"),
                        key=lambda path: path.stat().st_mtime, reverse=True)
    require(bool(candidates), "monitor_summary_missing",
            f"no monitor summary under {run_root}")
    return candidates[0]


def monitor_facts(summary_path: Path, expected_workload: str,
                  expected_args: str, expected_worker_sha: str | None = None,
                  expected_sampler_sha: str | None = None) -> dict[str, Any]:
    summary = load_json(summary_path, "monitor_summary_invalid", "monitor summary")
    worker = summary.get("worker")
    require(isinstance(worker, dict), "monitor_summary_invalid", "monitor summary has no worker")
    if expected_worker_sha is not None:
        require(worker.get("sha256") == expected_worker_sha, "monitor_worker_identity",
                "monitor worker binary hash does not match the pinned native CLI")
    if expected_sampler_sha is not None:
        require(summary.get("sampler_sha256") == expected_sampler_sha, "monitor_sampler_identity",
                "monitor sampler binary hash does not match the pinned probe")
    require(worker.get("workload") == expected_workload,
            "monitor_workload_mismatch", "monitor worker workload is wrong")
    require(worker.get("arguments") == expected_args,
            "monitor_arguments_mismatch", "monitor worker arguments are not the fixed command")
    require(worker.get("timed_out") is False, "monitor_worker_timed_out",
            "monitor worker timed out")
    require(worker.get("exit_code") == 0, "monitor_worker_failed",
            "monitor worker exited nonzero", exit_code=worker.get("exit_code"))
    require(summary.get("sampler_exit_code") == 0, "monitor_sampler_failed",
            "monitor sampler exited nonzero")
    require(summary.get("sampler_timed_out") is False, "monitor_sampler_timed_out",
            "monitor sampler timed out")
    phases = [phase.get("name") for phase in summary.get("phases") or []]
    require(phases == ["idle", "load", "recovery"], "monitor_phases_failed",
            "monitor phases are not idle/load/recovery", phases=phases)
    lanes = summary.get("stats") or []
    for phase in ("idle", "load", "recovery"):
        for lane in ("ui", "graphics"):
            rows = [row for row in lanes if row.get("phase") == phase and row.get("lane") == lane]
            require(len(rows) == 1, "monitor_lanes_failed",
                    f"monitor lane {phase}/{lane} is missing or duplicated")
            row = rows[0]
            require(row.get("samples", 0) >= 1, "monitor_lanes_failed",
                    f"monitor lane {phase}/{lane} has no samples")
            require(row.get("timeouts", 0) == 0, "monitor_lane_timeout",
                    f"monitor lane {phase}/{lane} recorded a timeout")
            require(row.get("errors", 0) == 0, "monitor_lane_error",
                    f"monitor lane {phase}/{lane} recorded an error")
            require(row.get("sufficient_coverage") is True, "monitor_lane_coverage",
                    f"monitor lane {phase}/{lane} lost coverage")
    return {
        "summary": str(summary_path.resolve()),
        "summary_sha256": sha256_file(summary_path),
        "worker": worker,
        "sampler_exit_code": summary.get("sampler_exit_code"),
        "sampler_timed_out": summary.get("sampler_timed_out"),
        "phases": phases,
        "lane_rows": lanes,
    }


def validate_supervisor(document: dict, profile: dict, base: Path, *, mode: str,
                        workload: str | None, args_string: str | None,
                        timeout: int) -> dict[str, Any]:
    try:
        report = profiles.validate_supervisor_receipt(
            document, profile=profile, mode=mode, expected_workload=workload,
            expected_arguments=args_string, expected_timeout=timeout, base=base)
    except profiles.Refusal as exc:
        raise QualificationError(exc.code, exc.reason, **exc.details) from exc
    require(document.get("lease", {}).get("name") == CANONICAL_LEASE,
            "supervisor_lease_failed", "receipt lease is not the canonical named lease")
    require(document.get("benchmark", {}).get("real_execution_enabled") is False,
            "supervisor_benchmark_enabled", "receipt enabled benchmark real execution")
    return report


def run_command(command: list[str], log_path: Path, timeout: int,
                env: dict[str, str], cwd: Path | None = None) -> subprocess.CompletedProcess:
    require(not log_path.exists(), "log_exists", f"log path already exists: {log_path}")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=timeout,
                                   env=env, cwd=str(cwd) if cwd else None)
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout or ""
        stderr = exc.stderr or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode("utf-8", "replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", "replace")
        log_path.write_text(
            f"COMMAND: {json.dumps(command)}\nTIMEOUT_SECONDS: {timeout}\n"
            f"STDOUT:\n{stdout}\nSTDERR:\n{stderr}\n", encoding="utf-8")
        raise QualificationError("process_timeout", f"process exceeded {timeout}s",
                                 command=command, log=str(log_path)) from exc
    log_path.write_text(
        f"COMMAND: {json.dumps(command)}\nEXIT: {completed.returncode}\n"
        f"STDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}\n", encoding="utf-8")
    return completed


def prepare(args: argparse.Namespace) -> int:
    profile_path = Path(args.profile).resolve()
    base = profile_path.parent
    profile = load_json(profile_path, "profile_unavailable", "qualification profile")
    validate_profile(profile, base)
    root = Path(args.root).resolve()
    require(not root.exists(), "root_exists", f"choose a fresh qualification root: {root}")
    root.mkdir(parents=True)
    require(W5_INPUT.is_dir(), "fixture_missing", f"W5 input tree is missing: {W5_INPUT}")
    require(W5_DEFINITION.is_file() and W5_EVALUATION.is_dir(),
            "fixture_missing", "W5 fixture definition/evaluation is missing")
    shutil.copytree(W5_INPUT, root / "input")
    (root / "evaluation").mkdir()
    shutil.copyfile(W5_EVALUATION / "reference-cameras.json",
                    root / "evaluation" / "reference-cameras.json")
    shutil.copyfile(W5_EVALUATION / "truth.ply", root / "evaluation" / "truth.ply")
    (root / "fixture").mkdir()
    shutil.copyfile(W5_DEFINITION, root / "fixture" / "definition.json")
    shutil.copyfile(profile_path, root / "profile.json")
    (root / "source").mkdir()
    shutil.copyfile(Path(__file__).resolve(), root / "source" / "native_qualification.py")
    provenance = root / "cpu-control-provenance"
    provenance.mkdir()
    provenance_status = []
    for relative in W5_PROVENANCE_FILES:
        source = W5_ROOT / relative
        require(source.is_file(), "w5_control_missing",
                f"W5 CPU control file is missing: {source}")
        target = provenance / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        provenance_status.append({**file_identity(target),
                                  "source": str(source),
                                  "source_sha256": sha256_file(source)})
    definition, reference, frames = verify_evaluation_and_definition(root)
    require(definition.get("camera_gates") == profile["camera_admission"]["gates"],
            "fixture_gate_mismatch", "fixture camera gates differ from the profile")
    focal = profile["comparator_focal_prior"]
    require(reference.get("reference_focal_px") == focal["reference_focal_px"] and
            reference.get("reference_principal_point_px") ==
            focal["reference_principal_point_px"],
            "comparator_prior_mismatch", "profile focal prior differs from the reference")
    status = tool_status(profile, base)
    commands = render_commands(root, profile, base)
    predeclaration = {
        "schema": SCHEMA_PREDECLARATION,
        "created_utc": utc_now(),
        "root": str(root),
        "fixture": {
            "fixture_id": definition["fixture_id"],
            "definition_source": str(W5_DEFINITION),
            "definition_source_sha256": sha256_file(W5_DEFINITION),
            "definition_copy": str(root / "fixture" / "definition.json"),
            "definition_copy_sha256": sha256_file(root / "fixture" / "definition.json"),
            "definition_seal_sha256": definition["definition_sha256"],
            "input_source": str(W5_INPUT),
            "input_source_tree_sha256": W5_INPUT_TREE,
            "input_copy": str(root / "input"),
            "input_tree_sha256": tree_digest(root / "input"),
            "frames_sha256": hashlib.sha256(canonical_json(frames).encode("utf-8")).hexdigest(),
            "image_count": len(frames),
        },
        "evaluation": {
            "reference_source": str(W5_EVALUATION / "reference-cameras.json"),
            "reference_sha256": W5_REFERENCE_SHA,
            "reference_copy": str(root / "evaluation" / "reference-cameras.json"),
            "truth_source": str(W5_EVALUATION / "truth.ply"),
            "truth_sha256": W5_TRUTH_SHA,
            "truth_copy": str(root / "evaluation" / "truth.ply"),
            "usage": "evaluation only; not read by native align/dense or CPU Preserve",
        },
        "cpu_control": {
            "root": str(W5_ROOT),
            "policy": "terminal W5 CPU control: not rerun; camera prior, model, meshes and truth/reference data are excluded from native inference",
            "files": provenance_status,
        },
        "profile": {
            "source_path": str(profile_path),
            "copy_path": str(root / "profile.json"),
            "sha256": sha256_file(profile_path),
        },
        "script": {
            "source_path": str(Path(__file__).resolve()),
            "copy_path": str(root / "source" / "native_qualification.py"),
            "sha256": sha256_file(Path(__file__).resolve()),
        },
        "tools": status,
        "camera_gates": profile["camera_admission"]["gates"],
        "focal_prior": focal,
        "budgets": profile["device_budget"],
        "commands": commands,
        "scoring": profile["scoring"],
        "preserve_justification": profile["preserve_justification"],
        "policy": profile["policy"],
        "real_execution_enabled": False,
    }
    predeclaration["predeclaration_sha256"] = hashlib.sha256(
        canonical_json(predeclaration).encode("utf-8")).hexdigest()
    write_json(root / "predeclaration.json", predeclaration)
    summary = {
        "schema": "arcmesh-native-qualification-prepare-v1",
        "created_utc": utc_now(),
        "root": str(root),
        "predeclaration": str(root / "predeclaration.json"),
        "predeclaration_file_sha256": sha256_file(root / "predeclaration.json"),
        "predeclaration_sha256": predeclaration["predeclaration_sha256"],
        "profile_sha256": predeclaration["profile"]["sha256"],
        "script_sha256": predeclaration["script"]["sha256"],
        "input_tree_sha256": predeclaration["fixture"]["input_tree_sha256"],
        "commands": commands,
    }
    write_json(root / "prepare-summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def run(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    predeclaration_path = root / "predeclaration.json"
    prepare_path = root / "prepare-summary.json"
    require(predeclaration_path.is_file() and prepare_path.is_file(),
            "not_prepared", "predeclaration/prepare summary are missing")
    predeclaration = load_json(predeclaration_path, "predeclaration_invalid",
                               "predeclaration")
    prepare_summary = load_json(prepare_path, "prepare_invalid", "prepare summary")
    verify_seal(predeclaration, "predeclaration_sha256", "predeclaration_tampered")
    require(prepare_summary.get("predeclaration_sha256") ==
            predeclaration["predeclaration_sha256"],
            "predeclaration_tampered", "prepare summary does not match the predeclaration")
    require(prepare_summary.get("predeclaration_file_sha256") ==
            sha256_file(predeclaration_path),
            "predeclaration_tampered", "predeclaration file changed after prepare")
    require(Path(predeclaration["root"]).resolve() == root,
            "predeclaration_tampered", "predeclaration root does not match --root")
    for marker in ("started.json", "qualification-results.json", "REPORT.md",
                   "SHA256SUMS.txt", "prerequisites", "arm-align", "arm-dense", "preserve"):
        require(not (root / marker).exists(), "already_started",
                f"qualification already started or produced evidence: {root / marker}")
    profile_path = root / "profile.json"
    require(sha256_file(profile_path) == predeclaration["profile"]["sha256"],
            "profile_changed", "copied profile differs from the predeclaration")
    require(sha256_file(root / "source" / "native_qualification.py") ==
            predeclaration["script"]["sha256"],
            "script_changed", "copied script differs from the predeclaration")
    profile = load_json(profile_path, "profile_unavailable", "qualification profile")
    base = profile_path.parent
    validate_profile(profile, base)
    definition, reference, frames = verify_evaluation_and_definition(root)
    require(definition["fixture_id"] == predeclaration["fixture"]["fixture_id"] and
            definition["definition_sha256"] == predeclaration["fixture"]["definition_seal_sha256"],
            "fixture_tampered", "fixture identity differs from the predeclaration")
    require(definition["camera_gates"] == predeclaration["camera_gates"],
            "fixture_gate_mismatch", "fixture camera gates differ from the predeclaration")
    focal = predeclaration["focal_prior"]
    require(reference.get("reference_focal_px") == focal["reference_focal_px"] and
            reference.get("reference_principal_point_px") ==
            focal["reference_principal_point_px"],
            "comparator_prior_mismatch", "reference focal prior differs from the predeclaration")
    require(tree_digest(root / "input") == predeclaration["fixture"]["input_tree_sha256"],
            "input_changed", "input tree differs from the predeclaration")
    require(hashlib.sha256(canonical_json(frames).encode("utf-8")).hexdigest() ==
            predeclaration["fixture"]["frames_sha256"],
            "input_changed", "frames list differs from the predeclaration")
    require(sha256_file(root / "evaluation" / "reference-cameras.json") ==
            predeclaration["evaluation"]["reference_sha256"] and
            sha256_file(root / "evaluation" / "truth.ply") ==
            predeclaration["evaluation"]["truth_sha256"],
            "evaluation_changed", "evaluation data differs from the predeclaration")
    status = tool_status(profile, base)
    require([{k: item[k] for k in ("name", "path", "expected_sha256", "actual_sha256", "ok")}
             for item in status] ==
            [{k: item[k] for k in ("name", "path", "expected_sha256", "actual_sha256", "ok")}
             for item in predeclaration["tools"]],
            "profile_tool_mismatch", "tool identities differ from the predeclaration")
    commands = render_commands(root, profile, base)
    require(commands == predeclaration["commands"],
            "command_changed", "rendered commands differ from the predeclaration",
            expected=predeclaration["commands"], actual=commands)
    env = runtime_environment()
    started = {
        "schema": "arcmesh-native-qualification-start-v1",
        "started_utc": utc_now(),
        "root": str(root),
        "predeclaration_sha256": predeclaration["predeclaration_sha256"],
        "profile_sha256": predeclaration["profile"]["sha256"],
        "input_tree_sha256": predeclaration["fixture"]["input_tree_sha256"],
        "policy": "one attempt; no retry; stop on any prerequisite, supervisor, camera, dense or coverage failure",
    }
    write_exclusive_json(root / "started.json", started)
    results: dict[str, Any] = {
        "schema": SCHEMA_RESULTS,
        "created_utc": utc_now(),
        "decision": "started",
        "root": str(root),
        "fixture": predeclaration["fixture"],
        "profile": predeclaration["profile"],
        "predeclaration": {"path": str(predeclaration_path),
                           "sha256": predeclaration["predeclaration_sha256"],
                           "file_sha256": sha256_file(predeclaration_path)},
        "real_execution_enabled": False,
        "prerequisites": None,
        "align": None,
        "camera": None,
        "dense": None,
        "score": None,
        "preserve": None,
        "limitations": [
            "synthetic development control only; not a real or held-out capture",
            "the analytic comparator focal prior is evaluation-only and never enters native inference",
            "benchmark real execution remains disabled; W5 is terminal and was not rerun",
            "one native arm and one quality variant; no tuning or retry",
        ],
    }
    try:
        results["prerequisites"] = run_prerequisites(root, profile, base, predeclaration, env)
        results["align"], align_dir, align_tree = run_align(
            root, profile, base, predeclaration, env)
        camera, gate = run_camera(root, predeclaration, reference, frames,
                                  align_dir, align_tree)
        results["camera"] = camera
        if gate["decision"] != "pass":
            results["decision"] = "failed"
            results["blocker"] = {
                "stage": "camera_admission",
                "code": "camera_admission_failed",
                "reason": "the native camera metrics exceed the frozen admission gates",
                "failed_gates": gate["failed_gates"],
                "metrics": gate["metrics"],
                "gates": gate["gates"],
                "gate": str(root / "arm-align" / "camera-gate.json"),
            }
            write_json(root / "qualification-results.json", results)
            write_report(root, results)
            write_sha256sums(root)
            return 1
        dense_gate = write_dense_gate(root, predeclaration, gate, align_dir, align_tree,
                                      reference)
        results["dense_gate"] = dense_gate
        results["dense"], dense_dir, mesh_stats = run_dense(
            root, profile, base, predeclaration, env, align_dir, align_tree, gate)
        score, score_path = run_score(root, profile, base, predeclaration, env,
                                      align_dir, dense_dir, mesh_stats)
        results["score"] = score
        justification = profile["preserve_justification"]
        finite = all(isinstance(score.get(key), (int, float)) and
                     not isinstance(score.get(key), bool)
                     for key in ("fscore", "precision", "recall"))
        justified = (finite and score.get("fscore", 0.0) >= justification["min_fscore"] and
                     mesh_stats["triangles"] >= justification["min_triangles"])
        if not justified:
            results["preserve"] = {
                "decision": "withheld",
                "reason": "frozen preserve justification not met",
                "justification": justification,
                "score": {key: score.get(key) for key in
                          ("fscore", "precision", "recall", "accuracy", "completeness")},
                "score_path": str(score_path),
            }
            results["decision"] = "pass-native-preserve-withheld"
        else:
            results["preserve"] = run_preserve(
                root, profile, base, predeclaration, env, align_dir, dense_dir,
                mesh_stats)
            results["decision"] = "pass"
        results["created_utc"] = utc_now()
        write_json(root / "qualification-results.json", results)
        write_report(root, results)
        write_sha256sums(root)
        return 0
    except profiles.Refusal as exc:
        results["decision"] = "failed"
        results["blocker"] = {"code": exc.code, "reason": exc.reason,
                              "details": exc.details}
        results["created_utc"] = utc_now()
        write_json(root / "qualification-results.json", results)
        write_report(root, results)
        write_sha256sums(root)
        print(json.dumps({"decision": "refuse", "code": exc.code,
                          "reason": exc.reason, "details": exc.details},
                         indent=2, sort_keys=True))
        return 2
    except QualificationError as exc:
        results["decision"] = "failed"
        results["blocker"] = {"code": exc.code, "reason": exc.reason,
                              "details": exc.details}
        results["created_utc"] = utc_now()
        write_json(root / "qualification-results.json", results)
        write_report(root, results)
        write_sha256sums(root)
        print(json.dumps({"decision": "refuse", "code": exc.code,
                          "reason": exc.reason, "details": exc.details},
                         indent=2, sort_keys=True))
        return 2
    except Exception as exc:  # noqa: BLE001 - preserve evidence for any unexpected fault
        results["decision"] = "failed"
        results["blocker"] = {"code": "unexpected_fault", "reason": str(exc)}
        results["created_utc"] = utc_now()
        write_json(root / "qualification-results.json", results)
        write_report(root, results)
        write_sha256sums(root)
        print(json.dumps({"decision": "refuse", "code": "unexpected_fault",
                          "reason": str(exc)}, indent=2, sort_keys=True))
        return 2


def run_prerequisites(root: Path, profile: dict, base: Path, predeclaration: dict,
                      env: dict[str, str]) -> dict[str, Any]:
    prereq = root / "prerequisites"
    prereq.mkdir()
    summary: dict[str, Any] = {"schema": "arcmesh-native-qualification-prerequisites-v1",
                               "created_utc": utc_now(), "steps": {}}
    native_cli = profiles.tool_path(profile, base, "native_cli")
    supervisor = profiles.tool_path(profile, base, "supervisor")
    fixture = profiles.tool_path(profile, base, "supervisor_fixture")
    monitor = profiles.tool_path(profile, base, "monitor_script")
    surface = profiles.tool_path(profile, base, "surface_score")
    gates = profile["camera_admission"]["gates"]

    doctor_log = prereq / "doctor.json"
    completed = run_command([str(native_cli), "doctor", "--json"], prereq / "doctor.log",
                            300, env, root)
    require(completed.returncode == 0, "doctor_failed", "arcmesh doctor failed",
            exit=completed.returncode, stderr=completed.stderr[-4000:])
    doctor = load_json_str(completed.stdout, "doctor_invalid", "doctor JSON")
    require(doctor.get("status") == "ok", "doctor_failed", "doctor status is not ok")
    devices = doctor.get("devices") or []
    selected_index = doctor.get("selected_device")
    require(isinstance(selected_index, int) and 0 <= selected_index < len(devices),
            "doctor_invalid", "doctor selected device is malformed")
    selected = devices[selected_index]
    require("Arc" in selected.get("name", "") and "A770" in selected.get("name", ""),
            "a770_missing", "doctor did not select the Intel Arc A770", selected=selected)
    memory = doctor.get("memory") or {}
    limit = memory.get("limit_bytes")
    require(isinstance(limit, int) and limit >= profile["device_budget"]["align"]["min_limit_bytes"],
            "device_budget_missing", "A770 runtime memory limit is below the frozen floor",
            limit=limit)
    dense_memory = profile["device_budget"]["dense"]["budget_memory_mib"] * 1024 * 1024
    require(limit >= dense_memory, "device_budget_missing",
            "A770 runtime memory limit is below the dense budget", limit=limit)
    doctor_log.write_text(completed.stdout, encoding="utf-8")
    summary["steps"]["doctor"] = {
        "ok": True, "path": str(doctor_log), "sha256": sha256_file(doctor_log),
        "device": selected.get("name"), "backend": selected.get("backend"),
        "driver": selected.get("driver"), "global_memory_bytes": selected.get("global_memory_bytes"),
        "memory": memory,
    }

    self_path = prereq / "surface-self-check.json"
    completed = run_command([sys.executable, str(surface), "self-check", "--out", str(self_path)],
                            prereq / "surface-self-check.log", 600, env, root)
    require(completed.returncode == 0 and self_path.is_file(),
            "surface_self_check_failed", "independent truth scorer self-check failed",
            exit=completed.returncode)
    self_doc = load_json(self_path, "surface_self_check_invalid", "surface self-check")
    require(self_doc.get("all_checks_pass") is True, "surface_self_check_failed",
            "surface self-check did not pass")
    summary["steps"]["surface_self_check"] = {"ok": True, "path": str(self_path),
                                              "sha256": sha256_file(self_path)}

    health_log = prereq / "monitor-health.log"
    completed = run_command([str(Path("C:/Windows/System32/WindowsPowerShell/v1.0/powershell.exe")),
                             "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                             "-File", str(monitor), "-HealthSelfTest"],
                            health_log, 300, env, root)
    require(completed.returncode == 0 and "health self-test: all cases passed" in completed.stdout,
            "monitor_health_failed", "monitor lane-health self-test did not pass")
    summary["steps"]["monitor_health"] = {"ok": True, "path": str(health_log),
                                          "sha256": sha256_file(health_log)}

    happy = prereq / "fixture-happy"
    happy.mkdir()
    probe = f"--inert-output {happy.as_posix()}/out dir"
    happy_receipt = happy / "receipt.json"
    completed = run_command([
        str(supervisor), "--mode", "fixture", "--fixture-exe", str(fixture),
        "--require-nested",
        "--fixture-arg", "--nested",
        "--fixture-arg", "--probe-arg", "--fixture-arg", probe,
        "--fixture-arg", "--child-sleep-ms", "--fixture-arg", "5",
        "--fixture-evidence", str(happy / "evidence.json"),
        "--timeout-seconds", "60",
        "--receipt", str(happy_receipt), "--log", str(happy / "launch.log"),
    ], happy / "process.log", 180, env, root)
    require(completed.returncode == 0 and happy_receipt.is_file(),
            "fixture_happy_failed", "supervisor fixture ownership pass did not complete")
    document = load_json(happy_receipt, "fixture_receipt_invalid", "fixture receipt")
    report = profiles.validate_supervisor_receipt(
        document, mode="fixture", require_nested=True, expected_arguments=probe)
    require(document.get("lease", {}).get("name") == CANONICAL_LEASE,
            "fixture_happy_failed", "fixture lease is not canonical")
    summary["steps"]["fixture_happy"] = {"ok": True, "receipt": str(happy_receipt),
                                         "receipt_sha256": sha256_file(happy_receipt),
                                         "report": report}

    timeout_dir = prereq / "fixture-timeout"
    timeout_dir.mkdir()
    timeout_receipt = timeout_dir / "receipt.json"
    completed = run_command([
        str(supervisor), "--mode", "fixture", "--fixture-exe", str(fixture),
        "--fixture-arg", "--sleep-ms", "--fixture-arg", "30000",
        "--fixture-evidence", str(timeout_dir / "evidence.json"),
        "--timeout-seconds", "5",
        "--receipt", str(timeout_receipt), "--log", str(timeout_dir / "launch.log"),
    ], timeout_dir / "process.log", 180, env, root)
    require(completed.returncode == 3 and timeout_receipt.is_file(),
            "fixture_timeout_failed", "supervisor timeout fixture did not refuse")
    document = load_json(timeout_receipt, "fixture_receipt_invalid", "timeout receipt")
    require(document.get("decision") == "refuse" and
            document.get("failure_code") == "timeout" and
            document.get("launch", {}).get("timed_out") is True and
            document.get("job", {}).get("owned_zero") is True and
            document.get("job", {}).get("active_processes_after") == 0 and
            document.get("job", {}).get("assigned_before_resume") is True and
            document.get("job", {}).get("is_process_in_job_before_resume") is True and
            document.get("job", {}).get("resume_thread_ok") is True and
            document.get("lease", {}).get("released_after_owned_zero") is True,
            "fixture_timeout_failed", "timeout receipt does not prove active owned termination")
    first = load_json(timeout_dir / "evidence.json.first.json", "fixture_timeout_failed",
                      "timeout first-action evidence")
    require(first.get("in_job") is True, "fixture_timeout_failed",
            "timed-out fixture did not prove its first action was inside the Job")
    summary["steps"]["fixture_timeout"] = {
        "ok": True, "receipt": str(timeout_receipt),
        "receipt_sha256": sha256_file(timeout_receipt),
        "first_action": str(timeout_dir / "evidence.json.first.json"),
        "first_action_sha256": sha256_file(timeout_dir / "evidence.json.first.json"),
        "active_processes_peak": document["job"].get("active_processes_peak"),
        "active_processes_after": document["job"].get("active_processes_after"),
    }

    cancel_dir = prereq / "monitor-cancel"
    cancel_dir.mkdir()
    run_root = cancel_dir / "run"
    align_out = cancel_dir / "align-out"
    cpu_args = subprocess.list2cmdline([
        "align", "--images", (root / "input" / "images").as_posix(),
        "--output", align_out.as_posix(), "--device", "cpu", "--json"])
    completed = run_command([
        str(Path("C:/Windows/System32/WindowsPowerShell/v1.0/powershell.exe")),
        "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
        "-File", str(monitor), "-BuildDir",
        profiles.tool_path(profile, base, "native_cli").parent.as_posix(),
        "-RunRoot", run_root.as_posix(), "-Workload", "Align",
        "-AlignArgs", cpu_args, "-WorkerTimeoutSeconds", "1",
    ], cancel_dir / "process.log", 180, env, root)
    require(completed.returncode != 0, "monitor_cancel_failed",
            "the monitor unexpectedly accepted the cancellation fixture")
    cancel_summary_path = find_monitor_summary(run_root)
    cancel_summary = load_json(cancel_summary_path, "monitor_summary_invalid",
                               "cancel summary")
    worker = cancel_summary.get("worker") or {}
    require(worker.get("timed_out") is True and
            worker.get("stop_reason") == "worker_timeout" and
            isinstance(worker.get("exit_code"), int) and worker.get("exit_code") != 0,
            "monitor_cancel_failed", "the monitor did not actively stop the running worker",
            worker=worker)
    pid = worker.get("pid")
    require(isinstance(pid, int) and not process_alive(pid), "monitor_cancel_failed",
            "the cancelled worker process is still alive", pid=pid)
    shutil.copyfile(cancel_summary_path, cancel_dir / "summary.json")
    summary["steps"]["monitor_cancel"] = {
        "ok": True,
        "summary": str(cancel_dir / "summary.json"),
        "summary_sha256": sha256_file(cancel_dir / "summary.json"),
        "worker": worker,
        "worker_pid_gone": True,
        "cpu_fixture_arguments": cpu_args,
        "note": "CPU-only monitor kill-path verification; not the native arm and not an A770 workload",
    }

    summary["camera_gates"] = gates
    write_json(prereq / "summary.json", summary)
    return summary


def load_json_str(text: str, code: str, what: str) -> Any:
    try:
        return json.loads(text.lstrip("\ufeff"))
    except json.JSONDecodeError as exc:
        raise QualificationError(code, f"{what} is not valid JSON: {exc}") from exc


def run_align(root: Path, profile: dict, base: Path, predeclaration: dict,
              env: dict[str, str]):
    arm = root / "arm-align"
    arm.mkdir()
    align_dir = arm / "align"
    receipt_path = arm / "native-align-monitor.receipt.json"
    run_root = arm / "native-align-monitor"
    command = predeclaration["commands"]["native_align_supervisor"]
    expected_args = predeclaration["commands"]["native_align_args"]
    timeout = profile["supervisor"]["timeout_seconds"]
    completed = run_command(command, arm / "supervisor-process.log", timeout + 180, env, root)
    try:
        require(completed.returncode == 0 and receipt_path.is_file(),
                "align_supervisor_failed", "native align supervisor did not pass",
                exit=completed.returncode, stdout=completed.stdout[-4000:],
                stderr=completed.stderr[-4000:])
        document = load_json(receipt_path, "align_receipt_invalid", "align supervisor receipt")
        report = validate_supervisor(document, profile, base, mode="monitor",
                                     workload="Align", args_string=expected_args, timeout=timeout)
        summary_path = find_monitor_summary(run_root)
        monitor = monitor_facts(summary_path, "Align", expected_args,
                                tool_hash(predeclaration, "native_cli"),
                                tool_hash(predeclaration, "desktop_probe"))
        for name in ("cameras.txt", "images.txt", "points3D.txt"):
            require((align_dir / name).is_file(), "align_output_missing",
                    f"native align output is missing {name}")
        points = align_dir / "points3D.txt"
        require(points.stat().st_size > 0, "align_output_empty",
                "native align points3D.txt is empty")
    except QualificationError as exc:
        exc.details.setdefault("receipt", str(receipt_path))
        exc.details.setdefault("monitor_run_root", str(run_root))
        raise
    align_tree = tree_digest(align_dir)
    record = {
        "decision": "pass",
        "supervisor_receipt": str(receipt_path),
        "supervisor_receipt_sha256": sha256_file(receipt_path),
        "supervisor_process_log": str(arm / "supervisor-process.log"),
        "supervisor_process_log_sha256": sha256_file(arm / "supervisor-process.log"),
        "supervisor_report": report,
        "monitor": monitor,
        "align": {"path": str(align_dir), "tree_sha256": align_tree,
                  "files": tree_files(align_dir)},
        "points3d_sha256": sha256_file(points),
        "created_utc": utc_now(),
    }
    write_json(arm / "summary.json", record)
    return record, align_dir, align_tree


def run_camera(root: Path, predeclaration: dict, reference: dict, frames: list[str],
               align_dir: Path, align_tree: str):
    arm = root / "arm-align"
    report_path = arm / "camera-report.json"
    completed = run_command([
        sys.executable, str(profiles_ref_tool(predeclaration, root, "camera_report")),
        "--model", str(align_dir),
        "--reference", str(root / "evaluation" / "reference-cameras.json"),
        "--out", str(report_path), "--arm", "native",
        "--receipt", str(align_dir / "points3D.txt"),
    ], arm / "camera-report.log", 300, runtime_environment(), root)
    require(completed.returncode == 0 and report_path.is_file(),
            "camera_report_failed", "camera report did not complete",
            exit=completed.returncode)
    report = load_json(report_path, "camera_report_invalid", "camera report")
    gate = camera_gate(report, predeclaration["camera_gates"], frames, reference,
                       predeclaration["evaluation"]["reference_sha256"],
                       sha256_file(align_dir / "points3D.txt"))
    gate["align_tree_sha256"] = align_tree
    gate["camera_report"] = str(report_path)
    gate["camera_report_sha256"] = sha256_file(report_path)
    write_exclusive_json(arm / "camera-gate.json", gate)
    camera = {
        "report": str(report_path),
        "report_sha256": sha256_file(report_path),
        "gate": str(arm / "camera-gate.json"),
        "gate_sha256": sha256_file(arm / "camera-gate.json"),
        "decision": gate["decision"],
        "metrics": gate["metrics"],
        "failed_gates": gate["failed_gates"],
        "gates": gate["gates"],
    }
    return camera, gate


def profiles_ref_tool(predeclaration: dict, root: Path, name: str) -> Path:
    for item in predeclaration["tools"]:
        if item["name"] == name:
            return Path(item["path"])
    raise QualificationError("tool_missing", f"predeclaration has no tool {name!r}")


def tool_hash(predeclaration: dict, name: str) -> str:
    for item in predeclaration["tools"]:
        if item["name"] == name:
            return item["actual_sha256"]
    raise QualificationError("tool_missing", f"predeclaration has no tool {name!r}")


def write_dense_gate(root: Path, predeclaration: dict, camera_gate_document: dict,
                     align_dir: Path, align_tree: str, reference: dict) -> dict[str, Any]:
    arm = root / "arm-dense"
    arm.mkdir()
    require(tree_digest(root / "input") == predeclaration["fixture"]["input_tree_sha256"],
            "input_changed", "input tree changed after camera admission")
    require(tree_digest(align_dir) == align_tree,
            "align_changed_after_camera", "align output changed after camera admission")
    report_hash = camera_gate_document["camera_report_sha256"]
    require(sha256_file(Path(camera_gate_document["camera_report"])) == report_hash,
            "camera_report_changed_after_camera", "camera report changed after admission")
    require(sha256_file(align_dir / "points3D.txt") ==
            camera_gate_document["align_receipt_sha256"],
            "align_changed_after_camera", "align receipt changed after admission")
    require(sha256_file(root / "evaluation" / "reference-cameras.json") ==
            predeclaration["evaluation"]["reference_sha256"] and
            sha256_file(root / "evaluation" / "truth.ply") ==
            predeclaration["evaluation"]["truth_sha256"],
            "evaluation_changed", "evaluation data changed after camera admission")
    gate = {
        "schema": SCHEMA_DENSE_GATE,
        "decision": "pass",
        "predeclaration_sha256": predeclaration["predeclaration_sha256"],
        "profile_sha256": predeclaration["profile"]["sha256"],
        "input_tree_sha256": predeclaration["fixture"]["input_tree_sha256"],
        "align_tree_sha256": align_tree,
        "camera_report_sha256": report_hash,
        "camera_gate_sha256": sha256_file(root / "arm-align" / "camera-gate.json"),
        "reference_sha256": predeclaration["evaluation"]["reference_sha256"],
        "truth_sha256": predeclaration["evaluation"]["truth_sha256"],
        "camera_metrics": camera_gate_document["metrics"],
        "camera_gates": camera_gate_document["gates"],
        "dense_args": predeclaration["commands"]["native_dense_args"],
        "dense_supervisor": predeclaration["commands"]["native_dense_supervisor"],
        "created_utc": utc_now(),
    }
    write_exclusive_json(arm / "dense-gate.json", gate)
    gate["gate_sha256"] = sha256_file(arm / "dense-gate.json")
    return gate


def run_dense(root: Path, profile: dict, base: Path, predeclaration: dict,
              env: dict[str, str], align_dir: Path, align_tree: str,
              camera_gate_document: dict):
    arm = root / "arm-dense"
    dense_dir = arm / "dense"
    receipt_path = arm / "native-dense-monitor.receipt.json"
    run_root = arm / "native-dense-monitor"
    command = predeclaration["commands"]["native_dense_supervisor"]
    expected_args = predeclaration["commands"]["native_dense_args"]
    timeout = profile["supervisor"]["timeout_seconds"]
    completed = run_command(command, arm / "supervisor-process.log", timeout + 180, env, root)
    try:
        require(completed.returncode == 0 and receipt_path.is_file(),
                "dense_supervisor_failed", "native dense supervisor did not pass",
                exit=completed.returncode, stdout=completed.stdout[-4000:],
                stderr=completed.stderr[-4000:])
        document = load_json(receipt_path, "dense_receipt_invalid", "dense supervisor receipt")
        report = validate_supervisor(document, profile, base, mode="monitor",
                                     workload="Reconstruct", args_string=expected_args,
                                     timeout=timeout)
        summary_path = find_monitor_summary(run_root)
        monitor = monitor_facts(summary_path, "Reconstruct", expected_args,
                                tool_hash(predeclaration, "native_cli"),
                                tool_hash(predeclaration, "desktop_probe"))
        mesh = dense_dir / "mesh.ply"
        require(mesh.is_file(), "dense_mesh_missing", "native dense mesh is missing")
        vertices, triangles = read_ply(str(mesh))
        require(bool(vertices and triangles), "dense_mesh_empty", "native dense mesh is empty")
        require(tree_digest(align_dir) == align_tree,
                "align_changed_during_dense", "align model changed during the dense stage")
        manifest = load_json(dense_dir / "manifest.json", "dense_manifest_invalid",
                             "dense manifest")
        manifest_run = manifest.get("run") or {}
        require(manifest_run.get("ok") is True, "dense_manifest_failed",
                "dense manifest does not record a completed run")
        stages = manifest.get("stages") or []
        for stage in stages:
            require(stage.get("status") in ("succeeded", "skipped"),
                    "dense_manifest_failed",
                    f"dense stage {stage.get('name')!r} is {stage.get('status')!r}")
        extract = [stage for stage in stages if stage.get("name") == "extract"]
        audit_stage = [stage for stage in stages if stage.get("name") == "audit"]
        require(len(extract) == 1 and len(audit_stage) == 1,
                "dense_manifest_failed", "dense manifest lacks one extract/audit record")
        require("mesh.ply" in (extract[0].get("artifacts") or []),
                "dense_manifest_failed", "dense extract record does not declare mesh.ply")
        require("audit.json" in (audit_stage[0].get("artifacts") or []),
                "dense_manifest_failed", "dense audit record does not declare audit.json")
        audit = load_json(dense_dir / "audit.json", "dense_audit_invalid", "dense audit")
        require(audit.get("vertices") == len(vertices) and audit.get("triangles") == len(triangles),
                "dense_audit_inconsistent", "dense audit counts do not match mesh.ply",
                audit={"vertices": audit.get("vertices"), "triangles": audit.get("triangles")},
                mesh={"vertices": len(vertices), "triangles": len(triangles)})
        mesh_sha = sha256_file(mesh)
        baseline = load_json(dense_dir / "baseline.json", "dense_baseline_invalid",
                             "dense baseline")
        require(baseline.get("mesh", {}).get("sha256") == mesh_sha and
                baseline.get("mesh", {}).get("bytes") == mesh.stat().st_size,
                "dense_baseline_inconsistent",
                "dense baseline mesh identity does not match mesh.ply")
        require(baseline.get("audit", {}).get("vertices") == len(vertices) and
                baseline.get("audit", {}).get("triangles") == len(triangles),
                "dense_baseline_inconsistent", "dense baseline audit counts do not match")
        for name in ("atlas.json", "export.json", "model.glb"):
            require((dense_dir / name).is_file(), "dense_output_missing",
                    f"native dense output is missing {name}")
    except QualificationError as exc:
        exc.details.setdefault("receipt", str(receipt_path))
        exc.details.setdefault("monitor_run_root", str(run_root))
        raise
    mesh_stats = {"path": str(mesh), "sha256": mesh_sha,
                  "bytes": mesh.stat().st_size, "vertices": len(vertices),
                  "triangles": len(triangles)}
    record = {
        "decision": "pass",
        "supervisor_receipt": str(receipt_path),
        "supervisor_receipt_sha256": sha256_file(receipt_path),
        "supervisor_process_log": str(arm / "supervisor-process.log"),
        "supervisor_process_log_sha256": sha256_file(arm / "supervisor-process.log"),
        "supervisor_report": report,
        "monitor": monitor,
        "dense": {"path": str(dense_dir), "tree_sha256": tree_digest(dense_dir),
                  "mesh": mesh_stats,
                  "manifest_sha256": sha256_file(dense_dir / "manifest.json"),
                  "baseline_sha256": sha256_file(dense_dir / "baseline.json"),
                  "audit_sha256": sha256_file(dense_dir / "audit.json"),
                  "atlas_sha256": sha256_file(dense_dir / "atlas.json"),
                  "export_sha256": sha256_file(dense_dir / "export.json"),
                  "glb_sha256": sha256_file(dense_dir / "model.glb")},
        "camera_report_sha256": camera_gate_document["camera_report_sha256"],
        "created_utc": utc_now(),
    }
    write_json(arm / "summary.json", record)
    return record, dense_dir, mesh_stats


def run_score(root: Path, profile: dict, base: Path, predeclaration: dict,
              env: dict[str, str], align_dir: Path, dense_dir: Path,
              mesh_stats: dict[str, Any]):
    scoring = predeclaration["scoring"]
    output = root / "arm-dense" / "surface-score.json"
    completed = run_command([
        sys.executable, str(profiles_ref_tool(predeclaration, root, "surface_score")),
        "score",
        "--mesh", str(dense_dir / "mesh.ply"),
        "--truth", str(root / "evaluation" / "truth.ply"),
        "--model", str(align_dir),
        "--reference-cameras", str(root / "evaluation" / "reference-cameras.json"),
        "--tau-mm", str(scoring["tau_mm"]),
        "--cap-mm", str(scoring["cap_mm"]),
        "--accuracy-samples", str(scoring["accuracy_samples"]),
        "--completeness-samples", str(scoring["completeness_samples"]),
        "--seed", str(scoring["seed"]),
        "--out", str(output),
    ], root / "arm-dense" / "surface-score.log", 900, env, root)
    require(completed.returncode == 0 and output.is_file(),
            "surface_score_failed", "independent truth scoring failed",
            exit=completed.returncode, stderr=completed.stderr[-4000:])
    score = load_json(output, "surface_score_invalid", "surface score")
    fscore = score.get("fscore") or {}
    accuracy = score.get("accuracy") or {}
    completeness = score.get("completeness") or {}
    f = fscore.get("f")
    precision = fscore.get("precision_all_samples")
    recall = fscore.get("recall_all_samples")
    require(isinstance(f, (int, float)) and not isinstance(f, bool),
            "surface_score_invalid", "surface score lacks a numeric F")
    require(isinstance(precision, (int, float)) and not isinstance(precision, bool) and
            isinstance(recall, (int, float)) and not isinstance(recall, bool),
            "surface_score_invalid", "surface score lacks precision/recall")
    return {
        "path": str(output),
        "sha256": sha256_file(output),
        "evaluation_only": True,
        "tau_mm": scoring["tau_mm"],
        "cap_mm": scoring["cap_mm"],
        "fscore": float(f),
        "precision": float(precision),
        "recall": float(recall),
        "accuracy": accuracy.get("mean"),
        "accuracy_p90": accuracy.get("p90"),
        "completeness": completeness.get("mean"),
        "completeness_p90": completeness.get("p90"),
        "score_document": score,
    }, output


def run_preserve(root: Path, profile: dict, base: Path, predeclaration: dict,
                 env: dict[str, str], align_dir: Path, dense_dir: Path,
                 mesh_stats: dict[str, Any]) -> dict[str, Any]:
    preserve_root = root / "preserve"
    preserve_root.mkdir()
    preserve_dir = preserve_root / "run"
    command = predeclaration["commands"]["cpu_preserve"]
    completed = run_command(command, preserve_root / "preserve.log", 1500, env, root)
    require(completed.returncode == 0, "cpu_preserve_failed",
            "CPU Preserve handoff failed", exit=completed.returncode,
            stderr=completed.stderr[-4000:])
    manifest = load_json(preserve_dir / "manifest.json", "cpu_preserve_invalid",
                         "preserve manifest")
    require(manifest.get("run", {}).get("ok") is True, "cpu_preserve_failed",
            "CPU Preserve manifest does not record a completed run")
    stages = manifest.get("stages") or []
    for stage in stages:
        require(stage.get("status") in ("succeeded", "skipped"), "cpu_preserve_failed",
                f"CPU Preserve stage {stage.get('name')!r} is {stage.get('status')!r}")
    adopt = [stage for stage in stages if stage.get("name") == "adopt-geometry"]
    require(len(adopt) == 1 and adopt[0].get("status") == "succeeded",
            "cpu_preserve_failed", "CPU Preserve did not complete the adopt-geometry stage")
    mesh = preserve_dir / "mesh.ply"
    require(mesh.is_file(), "cpu_preserve_failed", "CPU Preserve mesh is missing")
    require(sha256_file(mesh) == mesh_stats["sha256"],
            "cpu_preserve_geometry_changed",
            "CPU Preserve mesh is not the verified native mesh")
    for name in ("model.glb", "export.json", "atlas.json", "audit.json",
                 "geometry_source.json"):
        require((preserve_dir / name).is_file(), "cpu_preserve_failed",
                f"CPU Preserve output is missing {name}")
    source = load_json(preserve_dir / "geometry_source.json", "cpu_preserve_invalid",
                       "geometry source")
    source_mesh = (source.get("mesh") or {}).get("sha256")
    require(source.get("source_manifest_sha256") ==
            sha256_file(dense_dir / "manifest.json") and
            source_mesh == mesh_stats["sha256"],
            "cpu_preserve_geometry_changed",
            "CPU Preserve geometry source does not bind the native run")
    native_blender = run_blender(root, predeclaration, env, "blender_native",
                                 preserve_root / "blender-native.log")
    preserve_blender = run_blender(root, predeclaration, env, "blender_preserve",
                                   preserve_root / "blender-preserve.log")
    require(native_blender["report"].get("triangles") == mesh_stats["triangles"],
            "blender_validation_failed",
            "Blender native import triangle count does not match mesh.ply")
    vertices, triangles = read_ply(str(preserve_dir / "mesh.ply"))
    require(preserve_blender["report"].get("triangles") == len(triangles),
            "blender_validation_failed",
            "Blender preserve import triangle count does not match the preserved mesh")
    record = {
        "decision": "complete",
        "preserve_path": str(preserve_dir),
        "preserve_tree_sha256": tree_digest(preserve_dir),
        "manifest_sha256": sha256_file(preserve_dir / "manifest.json"),
        "mesh_sha256": sha256_file(preserve_dir / "mesh.ply"),
        "glb_sha256": sha256_file(preserve_dir / "model.glb"),
        "atlas": load_json(preserve_dir / "atlas.json", "cpu_preserve_invalid", "preserve atlas"),
        "geometry_source": source,
        "blender_native": native_blender,
        "blender_preserve": preserve_blender,
        "command": command,
        "created_utc": utc_now(),
    }
    write_json(preserve_root / "summary.json", record)
    return record


def run_blender(root: Path, predeclaration: dict, env: dict[str, str], stage: str,
                log_path: Path) -> dict[str, Any]:
    command = predeclaration["commands"][stage]
    report_path = Path(command[command.index("--json") + 1])
    require(not report_path.exists(), "blender_report_exists",
            f"Blender report already exists: {report_path}")
    completed = run_command(command, log_path, 600, env, root)
    require(completed.returncode == 0 and report_path.is_file(),
            "blender_validation_failed", f"{stage} did not pass",
            exit=completed.returncode, stderr=completed.stderr[-4000:])
    report = load_json(report_path, "blender_report_invalid", f"{stage} report")
    checks = report.get("checks") or {}
    for field in ("imported", "triangle_mesh", "uv_present", "uv_in_unit_square",
                  "has_material", "has_base_color_texture", "texture_srgb"):
        require(checks.get(field) is True, "blender_validation_failed",
                f"{stage} report check {field} is not true", report=report)
    require(report.get("passed") is True, "blender_validation_failed",
            f"{stage} reports failed checks", failed=report.get("failed_checks"))
    require(report.get("vertices", 0) > 0 and report.get("triangles", 0) > 0,
            "blender_validation_failed", f"{stage} imported no geometry")
    require(bool(report.get("materials")), "blender_validation_failed",
            f"{stage} imported no material")
    require(bool(report.get("images")), "blender_validation_failed",
            f"{stage} imported no texture image")
    return {"report": report, "report_path": str(report_path),
            "report_sha256": sha256_file(report_path), "log": str(log_path),
            "log_sha256": sha256_file(log_path)}


def inspect(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    results_path = root / "qualification-results.json"
    require(results_path.is_file(), "results_missing",
            f"no qualification results under {root}")
    results = load_json(results_path, "results_invalid", "qualification results")
    print(json.dumps(results, indent=2, sort_keys=True))
    return 0


def write_report(root: Path, results: dict[str, Any]) -> None:
    lines = [
        "# Native A770 supervisor + RGB-to-asset synthetic qualification",
        "",
        f"Created: {results.get('created_utc')}",
        "",
        f"Decision: **{results.get('decision')}**",
        "",
        "## Scope",
        "",
        "One native A770 arm on the exact frozen W5 synthetic development control",
        "`hull-bandlimited-arc24-v1`, executed only through the pinned Windows",
        "`arcmesh_supervisor_launch` monitor path. This is a synthetic qualification,",
        "not a real or held-out benchmark. Benchmark real execution remains disabled",
        "and W5 is terminal.",
        "",
    ]
    if results.get("blocker"):
        blocker = results["blocker"]
        lines += [
            "## Blocker",
            "",
            f"- code: `{blocker.get('code')}`",
            f"- reason: {blocker.get('reason')}",
        ]
        if blocker.get("failed_gates"):
            lines.append(f"- failed gates: {', '.join(blocker['failed_gates'])}")
        if blocker.get("metrics"):
            lines.append(f"- metrics: `{json.dumps(blocker['metrics'], sort_keys=True)}`")
        if blocker.get("details"):
            lines.append(f"- details: `{json.dumps(blocker['details'], sort_keys=True)}`")
        lines.append("")
    prereq = results.get("prerequisites") or {}
    if prereq.get("steps"):
        lines += ["## Prerequisites", ""]
        for name, step in prereq["steps"].items():
            lines.append(f"- {name}: ok={step.get('ok')} "
                         f"{step.get('sha256', step.get('receipt_sha256', ''))}")
        lines.append("")
    camera = results.get("camera")
    if camera:
        metrics = camera.get("metrics") or {}
        lines += [
            "## Camera admission",
            "",
            f"- decision: {camera.get('decision')}",
            f"- registered: {metrics.get('registered_images')} / "
            f"{metrics.get('reference_images')}",
            f"- focal error: {metrics.get('focal_error_pct')} %",
            f"- principal point error: {metrics.get('principal_point_error_px')} px",
            f"- centre RMS: {metrics.get('center_rms_mm')} mm",
            f"- rotation p90: {metrics.get('rotation_p90_deg')} deg",
            f"- report: `{camera.get('report')}`",
            "",
            "The synthetic comparator focal prior is explicit: reference focal",
            "674.2089409077872 px and principal point (256, 256) at 512 x 512",
            "(factor 1.316814337710522 of the maximum dimension). It is read only",
            "by the camera/truth evaluators; the native align worker received images",
            "only and used its own production RGB-only focal prior/bootstrap.",
            "",
        ]
    dense = results.get("dense")
    if dense:
        mesh = dense.get("dense", {}).get("mesh", {})
        lines += [
            "## Dense receipt",
            "",
            f"- supervisor receipt: `{dense.get('supervisor_receipt')}`",
            f"- mesh: {mesh.get('vertices')} vertices / {mesh.get('triangles')} triangles",
            f"- mesh sha256: `{mesh.get('sha256')}`",
            f"- monitor phases: {', '.join(dense.get('monitor', {}).get('phases', []))}",
            "",
        ]
    score = results.get("score")
    if score:
        lines += [
            "## Independent truth score (evaluation only)",
            "",
            f"- F@5: {score.get('fscore')}",
            f"- precision: {score.get('precision')}",
            f"- recall: {score.get('recall')}",
            f"- accuracy: {score.get('accuracy')}",
            f"- completeness: {score.get('completeness')}",
            f"- report: `{score.get('path')}`",
            "",
        ]
    preserve = results.get("preserve")
    if preserve:
        if preserve.get("decision") == "complete":
            atlas = preserve.get("atlas", {}).get("layout", {})
            lines += [
                "## CPU Preserve and headless Blender",
                "",
                f"- preserve mesh matches native mesh: `{preserve.get('mesh_sha256')}`",
                f"- GLB sha256: `{preserve.get('glb_sha256')}`",
                f"- atlas: {atlas.get('width')} x {atlas.get('height')}, "
                f"{atlas.get('charts')} charts, coverage {atlas.get('coverage')}",
                f"- Blender native import: {preserve['blender_native']['report'].get('vertices')} "
                f"vertices / {preserve['blender_native']['report'].get('triangles')} triangles",
                f"- Blender preserve import: {preserve['blender_preserve']['report'].get('vertices')} "
                f"vertices / {preserve['blender_preserve']['report'].get('triangles')} triangles",
                "",
            ]
        else:
            lines += [
                "## CPU Preserve",
                "",
                f"- decision: {preserve.get('decision')}",
                f"- reason: {preserve.get('reason')}",
                "",
            ]
    lines += [
        "## Bounds",
        "",
        "No real or held-out capture, no download, install, delete, commit, push,",
        "background shell, other agent or user contact. The W5 CPU control was not",
        "rerun; its camera prior, model, meshes and truth/reference data were excluded",
        "from native inference. One native workload ran at a time; the dense stage",
        "started only after the camera gate and the independent pre-dense",
        "revalidation passed.",
        "",
        "## Evidence",
        "",
        f"- root: `{root}`",
        f"- predeclaration: `{root / 'predeclaration.json'}`",
        f"- results: `{root / 'qualification-results.json'}`",
        f"- hashes: `{root / 'SHA256SUMS.txt'}`",
        "",
    ]
    (root / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_sha256sums(root: Path) -> None:
    target = root / "SHA256SUMS.txt"
    if target.exists():
        return
    entries = []
    for path in sorted(root.rglob("*"), key=lambda item: item.relative_to(root).as_posix()):
        if path.is_file() and path != target:
            entries.append(f"{sha256_file(path)}  {path.relative_to(root).as_posix()}")
    target.write_text("\n".join(entries) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare_parser = sub.add_parser("prepare", help="freeze identities, commands and gates")
    prepare_parser.add_argument("--root", type=Path, required=True)
    prepare_parser.add_argument("--profile", type=Path, required=True)
    run_parser = sub.add_parser("run", help="run the one-shot qualification")
    run_parser.add_argument("--root", type=Path, required=True)
    inspect_parser = sub.add_parser("inspect", help="print the qualification results")
    inspect_parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            return prepare(args)
        if args.command == "run":
            return run(args)
        return inspect(args)
    except profiles.Refusal as exc:
        print(json.dumps({"decision": "refuse", "code": exc.code,
                          "reason": exc.reason, "details": exc.details},
                         indent=2, sort_keys=True))
        return 2
    except QualificationError as exc:
        print(json.dumps({"decision": "refuse", "code": exc.code,
                          "reason": exc.reason, "details": exc.details},
                         indent=2, sort_keys=True))
        return 2


if __name__ == "__main__":
    sys.exit(main())
