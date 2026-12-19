#!/usr/bin/env python3
"""Disabled-by-default real benchmark release for the admitted Martine capture.

The real path is deliberately narrow.  Preparation may verify hashes, seal a
64-view subset, measure coverage/visibility and render commands, but it never
starts a child or creates an attempt claim.  Execution requires a separate
sealed one-shot enablement and an explicit ``--enable-real-execution`` flag;
until then every stage refuses before the claim store or a process is touched.

The orchestrator reuses the fixed profile, the closed CPU stage executor, the
frozen camera evaluator, the independent truth scorer/comparison gate and the
``arcmesh_supervisor_launch`` monitor receipt contract.  It does not edit the
admitted capture package and never deletes a receipt.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import benchmark_profile as profiles  # noqa: E402
import benchmark_workflow as workflow  # noqa: E402
import dataset_admission as admission  # noqa: E402
import release_subset as subset  # noqa: E402
import surface_score  # noqa: E402
import win_job  # noqa: E402
from artifact_identity import tree_digest  # noqa: E402

SCHEMA_PLAN = "arcmesh-real-release-plan-v1"
SCHEMA_LOCK = "arcmesh-real-release-lock-v1"
SCHEMA_GATE = "arcmesh-real-release-gate-v1"
SCHEMA_ENABLEMENT = "arcmesh-real-release-enablement-v1"
SCHEMA_PREFLIGHT = "arcmesh-real-release-preflight-v1"
SCHEMA_DRY_RUN = "arcmesh-real-release-dry-run-v1"
SCHEMA_RUN_STATE = "arcmesh-real-release-run-state-v1"
SCHEMA_RESULT = "arcmesh-real-release-result-v1"
SCHEMA_REFUSAL = "arcmesh-real-release-refusal-v1"
SCHEMA_FAILURE = "arcmesh-real-release-failure-v1"
SCHEMA_DENSE_GATE = workflow.SCHEMA_DENSE_GATE
SCHEMA_SUPERVISOR = profiles.SCHEMA_SUPERVISOR_RECEIPT
SCHEMA_TIMEOUT_HIERARCHY = "arcmesh-real-release-timeout-hierarchy-v1"
SCHEMA_DISPATCH = "arcmesh-real-release-dispatch-contract-v1"
TOOL_VERSION = "1.1.1"

DEFAULT_SOURCE = Path("D:/ARCMesh/W7-measured-capture-20261208T195905Z")
DEFAULT_W6 = Path("D:/ARCMesh/W6-native-a770-supervisor-20261208T181800Z")
DEFAULT_PROFILE = ROOT / "tools" / "benchmark_profiles" / \
    "martine-scissors-64-real-release-v2.json"
RUNTIME_TOOL_NAMES = ("desktop_probe", "opencv_runtime", "oneapi_sycl",
                      "oneapi_svml", "oneapi_libmmd")
PHASE_TIMEOUT_KEYS = {
    "cpu_align": "cpu_align_outer_seconds",
    "native_align": "native_outer_seconds",
    "camera_cpu": "camera_outer_seconds",
    "camera_native": "camera_outer_seconds",
    "cpu_dense": "cpu_dense_outer_seconds",
    "native_dense": "native_outer_seconds",
    "comparison": "comparison_outer_seconds",
    "preserve": "post_score_outer_seconds",
    "blender": "blender_outer_seconds",
}
DEFAULT_REGISTRY = workflow.DEFAULT_REGISTRY
DEFAULT_CLAIM_STORE = workflow.DEFAULT_CLAIM_STORE
CPU_EXECUTOR = TOOLS / "cpu_stage_executor.py"


class ReleaseRefusal(subset.ReleaseError):
    def __init__(self, code: str, reason: str, phase: str = "preflight", **details: Any) -> None:
        super().__init__(code, reason, **details)
        self.phase = phase


class StageFailure(Exception):
    def __init__(self, code: str, reason: str, phase: str, **details: Any) -> None:
        super().__init__(reason)
        self.code = code
        self.reason = reason
        self.phase = phase
        self.details = details


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_json(value: Any) -> str:
    return subset.canonical_json(value)


def sha256_file(path: Path) -> str:
    return subset.sha256_file(path)


def sha256_text(value: str) -> str:
    return subset.sha256_bytes(value.encode("utf-8"))


def load_json(path: Path, code: str, what: str) -> Any:
    return subset.load_json(path, code, what)


def write_json(path: Path, value: Any, *, exclusive: bool = False) -> None:
    subset.atomic_write_json(path, value, exclusive=exclusive)


def seal(document: dict[str, Any], field: str) -> dict[str, Any]:
    return subset.seal(document, field)


def verify_seal(document: dict[str, Any], field: str, code: str) -> None:
    subset.verify_seal(document, field, code)


def seal_over(document: dict[str, Any]) -> dict[str, Any]:
    result = dict(document)
    result["document_sha256"] = sha256_text(canonical_json(document))
    return result


def path_text(path: Path) -> str:
    return path.resolve().as_posix()


def command_sha(command: list[str]) -> str:
    return sha256_text(canonical_json(command))


def _load_sealed(path: Path, code: str, what: str, field: str) -> dict[str, Any]:
    document = load_json(path, code, what)
    if not isinstance(document, dict):
        raise ReleaseRefusal(code, f"{what} must be an object")
    verify_seal(document, field, f"{code}_tampered")
    return document


def _profile_and_base(profile_path: Path) -> tuple[dict[str, Any], Path]:
    try:
        return profiles.load_profile(profile_path)
    except profiles.Refusal as exc:
        raise ReleaseRefusal(exc.code, exc.reason, phase="profile", **exc.details) from exc


def _workflow_call(function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except workflow.Refusal as exc:
        raise ReleaseRefusal(exc.code, exc.reason, phase=exc.phase, **exc.details) from exc
    except profiles.Refusal as exc:
        raise ReleaseRefusal(exc.code, exc.reason, phase="profile", **exc.details) from exc
    except admission.Refusal as exc:
        raise ReleaseRefusal(exc.code, exc.reason, phase="eligibility", **exc.details) from exc


def _check_tools(profile: dict[str, Any], base: Path) -> list[dict[str, Any]]:
    status = profiles.check_tools(profile, base)
    bad = [item for item in status if not item["ok"]]
    if bad:
        raise ReleaseRefusal("profile_tool_mismatch", "pinned tool hashes do not match",
                             phase="profile", tools=bad)
    return status


def environment_from_prefix(path_prefix: list[str]) -> dict[str, str]:
    for directory in path_prefix:
        if not Path(directory).is_dir():
            raise ReleaseRefusal("runtime_missing",
                                 f"required runtime directory is missing: {directory}",
                                 phase="runtime")
    env = dict(os.environ)
    current = env.get("PATH") or env.get("Path") or ""
    combined = ";".join(path_prefix) + ((";" + current) if current else "")
    env["PATH"] = combined
    env["Path"] = combined
    return env


def runtime_dependency_identity(profile: dict[str, Any], base: Path) -> dict[str, Any]:
    pins = []
    for name in RUNTIME_TOOL_NAMES:
        entry = (profile.get("tools") or {}).get(name)
        if not isinstance(entry, dict):
            raise ReleaseRefusal("runtime_pin_missing", f"runtime pin {name!r} is missing",
                                 phase="runtime")
        path = profiles.tool_path(profile, base, name)
        actual = sha256_file(path) if path.is_file() else None
        expected = entry.get("sha256")
        pins.append({"name": name, "path": str(path), "expected_sha256": expected,
                     "actual_sha256": actual, "ok": bool(actual and actual == expected)})
    if not all(item["ok"] for item in pins):
        raise ReleaseRefusal("runtime_pin_mismatch",
                             "a W6 runtime dependency does not match its pin",
                             phase="runtime", pins=pins)
    native_cli = profiles.tool_path(profile, base, "native_cli")
    desktop = profiles.tool_path(profile, base, "desktop_probe")
    monitor = profiles.tool_path(profile, base, "monitor_script")
    if desktop.parent.resolve() != native_cli.parent.resolve():
        raise ReleaseRefusal("desktop_probe_path_mismatch",
                             "desktop probe is not beside the pinned native CLI",
                             phase="runtime", native_cli=str(native_cli),
                             desktop_probe=str(desktop))
    if not (native_cli.parent / "arcmesh_desktop_probe.exe").is_file():
        raise ReleaseRefusal("desktop_probe_missing",
                             "arcmesh_desktop_probe.exe is missing from the native build dir",
                             phase="runtime", build_dir=str(native_cli.parent))
    path_prefix = list((profile.get("runtime") or {}).get("path_prefix") or [])
    if len(path_prefix) < 2:
        raise ReleaseRefusal("runtime_prefix_missing",
                             "the runtime PATH prefix is not declared", phase="runtime")
    environment_from_prefix(path_prefix)
    prefix_dirs = [Path(item) for item in path_prefix]
    prefix_binding = []
    for name in ("opencv_runtime", "oneapi_sycl", "oneapi_svml", "oneapi_libmmd"):
        path = profiles.tool_path(profile, base, name)
        bound = False
        matched_prefix = None
        for prefix in prefix_dirs:
            candidate = prefix / path.name
            try:
                if candidate.is_file() and os.path.samefile(candidate, path):
                    bound = True
                    matched_prefix = str(prefix)
                    break
            except OSError:
                continue
        prefix_binding.append({"name": name, "path": str(path),
                               "matched_prefix": matched_prefix,
                               "in_declared_path_prefix": bound})
    if not all(item["in_declared_path_prefix"] for item in prefix_binding):
        raise ReleaseRefusal("runtime_prefix_binding_mismatch",
                             "a runtime dependency is not on the declared PATH prefix",
                             phase="runtime", binding=prefix_binding)
    document = {
        "schema": "arcmesh-real-release-runtime-context-v1",
        "path_prefix": path_prefix,
        "search_order": path_prefix + ["inherited PATH"],
        "pins": pins,
        "prefix_binding": prefix_binding,
        "native_cli": {"path": str(native_cli), "parent": str(native_cli.parent),
                       "argv": [str(native_cli), "--version"]},
        "desktop_probe": {"path": str(desktop), "same_build_dir": True,
                          "argv": [str(desktop), "--self-test"]},
        "monitor_script": {"path": str(monitor), "sha256": sha256_file(monitor)},
        "native_build_listing": sorted(
            path.name for path in native_cli.parent.iterdir() if path.is_file()),
        "w6_context": ("runtime;oneAPI bin PATH prefix, arcmesh.exe and "
                       "arcmesh_desktop_probe.exe resolved from build_dir_from=native_cli"),
        "checks": {
            "runtime_pins": True,
            "path_prefix_dirs": True,
            "prefix_binding": True,
            "desktop_probe_same_build_dir": True,
            "monitor_script_present": monitor.is_file(),
        },
    }
    if not all(document["checks"].values()):
        raise ReleaseRefusal("runtime_context_invalid",
                             "the native invocation context is incomplete",
                             phase="runtime", checks=document["checks"])
    return subset.seal(document, "runtime_sha256")


def probe_native_cli(profile: dict[str, Any], base: Path, root: Path,
                     path_prefix: list[str]) -> dict[str, Any]:
    native_cli = profiles.tool_path(profile, base, "native_cli")
    desktop_probe = profiles.tool_path(profile, base, "desktop_probe")
    env = environment_from_prefix(path_prefix)
    help_dir = root / "evidence" / "native-cli-help"
    help_dir.mkdir(parents=True, exist_ok=True)
    commands = {
        "native_version": ([str(native_cli), "--version"], native_cli.parent,
                           ["ARC Mesh"]),
        "align_help": ([str(native_cli), "align", "--help"], native_cli.parent,
                       ["--camera-qualification-guard", "--max-images"]),
        "reconstruct_usage": ([str(native_cli), "reconstruct"], native_cli.parent,
                              ["--geometry-only", "--adopt-geometry", "--freeze"]),
        "global_help": ([str(native_cli), "--help"], native_cli.parent,
                        ["align", "reconstruct"]),
        "desktop_probe_self_test": ([str(desktop_probe), "--self-test"],
                                    desktop_probe.parent, ["lane,", "control"]),
    }
    results = {}
    for name, (command, cwd, expected) in commands.items():
        log_path = help_dir / f"{name}.log"
        if log_path.exists():
            raise ReleaseRefusal("native_cli_help_exists",
                                 f"native CLI help receipt already exists: {log_path}",
                                 phase="runtime")
        receipt = win_job.run_bounded(
            command, log_path, 60, cwd=cwd, env=env, grace_seconds=10)
        text = log_path.read_text(encoding="utf-8", errors="replace")
        found = [option for option in expected if option in text]
        results[name] = {
            "command": command,
            "cwd": str(cwd),
            "exit": receipt["exit"],
            "timed_out": receipt["timed_out"],
            "owned_zero": receipt.get("owned_zero"),
            "job_assigned": receipt["job_assigned"],
            "job_terminated": receipt["job_terminated"],
            "seconds": receipt["seconds"],
            "log": str(log_path),
            "log_sha256": sha256_file(log_path),
            "expected_options": expected,
            "found_options": found,
            "pass": (not receipt["timed_out"] and receipt.get("owned_zero") is True and
                     found == expected),
        }
    document = {
        "schema": "arcmesh-real-release-runtime-cli-probes-v1",
        "native_cli": str(native_cli),
        "native_cli_sha256": sha256_file(native_cli),
        "desktop_probe": str(desktop_probe),
        "desktop_probe_sha256": sha256_file(desktop_probe),
        "cwd": str(native_cli.parent),
        "path_prefix": path_prefix,
        "results": results,
        "argv_probed": {name: item["command"] for name, item in results.items()},
        "pass": all(item["pass"] for item in results.values()),
        "note": "Harmless version/parse/help and desktop-probe self-test only; no image, "
                "model, GPU workload or reconstruction input.",
        "created_utc": utc_now(),
    }
    document = subset.seal(document, "native_cli_help_sha256")
    write_json(root / "evidence" / "native-cli-help.json", document)
    if not document["pass"]:
        raise ReleaseRefusal("native_cli_option_missing",
                             "a pinned runtime CLI probe did not pass",
                             phase="runtime",
                             results=results)
    return document


def validate_timeout_hierarchy(profile: dict[str, Any]) -> dict[str, Any]:
    timeouts = profile.get("timeouts")
    if not isinstance(timeouts, dict):
        raise ReleaseRefusal("timeout_hierarchy_missing",
                             "the release profile has no timeout hierarchy")
    align_count = len(profile["stages"]["cpu_align"]["commands"])
    dense_count = len(profile["stages"]["cpu_dense"]["commands"])
    checks = {
        "cpu_align_count": timeouts.get("cpu_align_command_count") == align_count,
        "cpu_dense_count": timeouts.get("cpu_dense_command_count") == dense_count,
        "cpu_align_outer": timeouts["cpu_align_outer_seconds"] >=
        align_count * timeouts["cpu_align_internal_command_seconds"] + 600,
        "cpu_dense_outer": timeouts["cpu_dense_outer_seconds"] >=
        dense_count * timeouts["cpu_dense_internal_command_seconds"] + 600,
        "native_worker_matches_profile": timeouts["native_worker_seconds"] ==
        int(profile["supervisor"]["timeout_seconds"]),
        "native_outer_covers_cleanup": timeouts["native_outer_seconds"] >=
        timeouts["native_worker_seconds"] +
        timeouts["native_supervisor_cleanup_headroom_seconds"],
        "native_outer_strictly_above_worker": timeouts["native_outer_seconds"] >
        timeouts["native_worker_seconds"],
        "grace_below_native_headroom": 0 < timeouts["termination_grace_seconds"] <=
        timeouts["native_supervisor_cleanup_headroom_seconds"],
        "camera_positive": timeouts["camera_outer_seconds"] > 0,
        "comparison_positive": timeouts["comparison_outer_seconds"] > 0,
        "post_score_positive": timeouts["post_score_outer_seconds"] > 0,
        "blender_positive": timeouts["blender_outer_seconds"] > 0,
    }
    if not all(checks.values()):
        raise ReleaseRefusal("timeout_hierarchy_invalid",
                             "the timeout hierarchy does not cover every child",
                             checks=checks, timeouts=timeouts)
    document = {
        "schema": SCHEMA_TIMEOUT_HIERARCHY,
        "timeouts": dict(timeouts),
        "derived": {
            "cpu_align_worst_case_seconds": align_count *
            timeouts["cpu_align_internal_command_seconds"],
            "cpu_dense_worst_case_seconds": dense_count *
            timeouts["cpu_dense_internal_command_seconds"],
            "native_worker_seconds": timeouts["native_worker_seconds"],
            "native_outer_seconds": timeouts["native_outer_seconds"],
        },
        "checks": checks,
    }
    return subset.seal(document, "timeout_sha256")


def sealed_timeout_hierarchy(document: Any) -> dict[str, Any]:
    """Return the seconds map from the plan's sealed timeout-hierarchy document.

    The plan stores the complete, sealed hierarchy document (with the seconds
    nested under ``timeouts``), not a flat mapping.  Every dispatch decision
    must read this exact mapping after verifying its seal.
    """
    if not isinstance(document, dict):
        raise ReleaseRefusal("timeout_hierarchy_missing",
                             "the release plan has no sealed timeout hierarchy",
                             phase="timeout")
    if document.get("schema") != SCHEMA_TIMEOUT_HIERARCHY:
        raise ReleaseRefusal("timeout_hierarchy_invalid",
                             "the release plan timeout hierarchy has the wrong schema",
                             phase="timeout", schema=document.get("schema"))
    try:
        verify_seal(document, "timeout_sha256", "timeout_hierarchy_tampered")
    except subset.ReleaseError as exc:
        raise ReleaseRefusal(exc.code, exc.reason, phase="timeout",
                             **exc.details) from exc
    seconds = document.get("timeouts")
    if not isinstance(seconds, dict):
        raise ReleaseRefusal("timeout_hierarchy_invalid",
                             "the release plan timeout hierarchy has no seconds map",
                             phase="timeout")
    return seconds


def _dispatch_positive_int(value: Any, code: str, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ReleaseRefusal(code, f"{what} must be a positive integer",
                             phase="dispatch", value=value)
    return value


def phase_command(plan: dict[str, Any], phase: str) -> list[str]:
    """Resolve one executable phase from the sealed plan, including lazy ones."""
    command = None
    commands = plan.get("commands")
    if isinstance(commands, dict) and phase in commands:
        command = commands[phase]
    elif phase in ("preserve", "blender"):
        handoff = plan.get("post_score_handoff")
        if isinstance(handoff, dict):
            command = handoff.get(f"{phase}_command")
    if not isinstance(command, list) or not command or not all(
            isinstance(item, str) and item for item in command):
        raise ReleaseRefusal("dispatch_command_missing",
                             f"the release plan has no executable dispatch for {phase}",
                             phase=phase)
    return list(command)


def phase_dispatch(plan: dict[str, Any], phase: str,
                   command: list[str] | None = None) -> dict[str, Any]:
    """Build the exact timeout/grace dispatch record used to launch a phase."""
    seconds = sealed_timeout_hierarchy(plan.get("timeouts"))
    key = PHASE_TIMEOUT_KEYS.get(phase)
    if key is None or key not in seconds:
        raise ReleaseRefusal("timeout_hierarchy_missing",
                             f"no outer timeout is declared for {phase}", phase=phase)
    outer = _dispatch_positive_int(seconds[key], "timeout_hierarchy_invalid",
                                   f"the outer timeout for {phase}")
    grace = _dispatch_positive_int(seconds.get("termination_grace_seconds"),
                                   "timeout_hierarchy_invalid",
                                   "the termination grace")
    if command is None:
        command = phase_command(plan, phase)
    else:
        expected = phase_command(plan, phase)
        if list(command) != expected:
            raise ReleaseRefusal(
                "dispatch_command_mismatch",
                f"the {phase} command does not match the sealed plan",
                phase=phase,
            )
    return {
        "phase": phase,
        "command": list(command),
        "timeout_key": key,
        "outer_timeout_seconds": outer,
        "grace_seconds": grace,
    }


def validate_dispatch_contract(plan: dict[str, Any], profile: dict[str, Any],
                               resolved: workflow.ResolvedSpec, *, root: Path,
                               run_root: Path) -> dict[str, Any]:
    """Validate every executable phase and lazy input before the claim.

    This uses the same ``phase_dispatch`` construction as ``_run_command`` and
    the same frozen validators as the rest of the release path.  It performs no
    child launch and writes no file.
    """
    seconds = sealed_timeout_hierarchy(plan.get("timeouts"))
    runtime_prefix = list((plan.get("runtime") or {}).get("path_prefix") or [])
    if not runtime_prefix:
        raise ReleaseRefusal("runtime_prefix_missing",
                             "the release plan has no runtime PATH prefix",
                             phase="runtime")
    env = environment_from_prefix(runtime_prefix)
    runtime_path = env.get("PATH") or env.get("Path") or ""

    order = plan.get("release_order")
    if not isinstance(order, list) or not order:
        raise ReleaseRefusal("dispatch_contract_invalid",
                             "the release plan has no release order",
                             phase="dispatch")
    executable_phases = [
        item.get("phase") for item in order
        if isinstance(item, dict) and item.get("kind") in ("cpu", "supervisor", "evaluator")
    ]
    missing = sorted(set(PHASE_TIMEOUT_KEYS) - set(executable_phases))
    unexpected = sorted(set(executable_phases) - set(PHASE_TIMEOUT_KEYS))
    if missing or unexpected:
        raise ReleaseRefusal("dispatch_phases_invalid",
                             "the executable release order does not match the dispatch phases",
                             phase="dispatch", missing=missing, unexpected=unexpected)

    phases: dict[str, Any] = {}
    executables: dict[str, str] = {}
    for phase in PHASE_TIMEOUT_KEYS:
        dispatch = phase_dispatch(plan, phase)
        executable = dispatch["command"][0]
        candidate = Path(executable)
        if candidate.is_absolute():
            resolved_executable = candidate
            found = candidate.is_file()
        else:
            located = shutil.which(executable, path=runtime_path)
            resolved_executable = Path(located) if located else candidate
            found = bool(located)
        if not found:
            raise ReleaseRefusal("dispatch_executable_missing",
                                 f"the {phase} executable is missing from the runtime",
                                 phase=phase, executable=executable,
                                 path_prefix=runtime_prefix)
        executables[phase] = str(resolved_executable)
        phases[phase] = {**dispatch, "resolved_executable": str(resolved_executable)}

    spec_limits = resolved.spec.get("limits") if isinstance(resolved.spec, dict) else None
    spec_limits = spec_limits if isinstance(spec_limits, dict) else {}
    spec_timeout = _dispatch_positive_int(spec_limits.get("timeout_seconds", 900),
                                          "dispatch_limits_mismatch",
                                          "the release spec limit")
    supervisor_timeout = _dispatch_positive_int(
        ((plan.get("gates") or {}).get("supervisor") or {}).get("timeout_seconds"),
        "dispatch_limits_mismatch", "the sealed supervisor limit")
    native_worker = _dispatch_positive_int(seconds.get("native_worker_seconds"),
                                           "dispatch_limits_mismatch",
                                           "the native worker ceiling")
    profile_timeout = _dispatch_positive_int(
        (profile.get("supervisor") or {}).get("timeout_seconds"),
        "dispatch_limits_mismatch", "the profile supervisor timeout")
    if len({spec_timeout, supervisor_timeout, native_worker, profile_timeout}) != 1:
        raise ReleaseRefusal("dispatch_limits_mismatch",
                             "the spec, plan, profile and hierarchy limits disagree",
                             phase="dispatch", spec=spec_timeout,
                             supervisor=supervisor_timeout,
                             native_worker=native_worker,
                             profile=profile_timeout)

    checks: dict[str, Any] = {
        "spec_limit": spec_timeout == native_worker,
        "supervisor_limit": supervisor_timeout == native_worker,
        "profile_limit": profile_timeout == native_worker,
    }
    for phase, budget_key in (("cpu_align", "cpu_align_internal_command_seconds"),
                              ("cpu_dense", "cpu_dense_internal_command_seconds"),
                              ("native_align", None),
                              ("native_dense", None)):
        budget_text = _single_option(phases[phase]["command"], "--timeout-seconds",
                                     "dispatch_budget_invalid", f"{phase} command")
        try:
            budget = int(budget_text)
        except ValueError as exc:
            raise ReleaseRefusal("dispatch_budget_invalid",
                                 f"{phase} has a non-integer internal budget",
                                 phase=phase, budget=budget_text) from exc
        expected = native_worker if budget_key is None else \
            _dispatch_positive_int(seconds.get(budget_key), "timeout_hierarchy_invalid",
                                   f"the {phase} internal budget")
        checks[f"{phase}_budget"] = (
            budget == expected and budget <= phases[phase]["outer_timeout_seconds"])
    if not all(checks.values()):
        raise ReleaseRefusal("dispatch_budget_invalid",
                             "an internal command budget disagrees with the hierarchy",
                             phase="dispatch", checks=checks)

    run_resolved = run_root.resolve()
    native_receipts = {}
    for phase in ("native_align", "native_dense"):
        value = _single_option(phases[phase]["command"], "--receipt",
                               "dispatch_receipt_missing", f"{phase} command")
        receipt = Path(value).resolve()
        native_receipts[phase] = str(receipt)
        if run_resolved not in receipt.parents:
            raise ReleaseRefusal("dispatch_receipt_outside_run",
                                 f"{phase} writes its receipt outside the run root",
                                 phase=phase, receipt=str(receipt))
    if native_receipts["native_align"] == native_receipts["native_dense"]:
        raise ReleaseRefusal("dispatch_receipt_collision",
                             "native align and dense share one supervisor receipt",
                             phase="dispatch", receipt=native_receipts["native_align"])

    cpu_receipts = validate_cpu_receipt_paths(plan["commands"], run_root)
    calibration = validate_no_calibration_feed(plan["commands"], resolved.eval_root,
                                               resolved.input_root)
    dense_argv = plan.get("native_dense_argv")
    handoff = plan.get("post_score_handoff")
    if not isinstance(dense_argv, dict) or not isinstance(dense_argv.get("rendered"), str) \
            or not isinstance(handoff, dict) or \
            not isinstance(handoff.get("preserve_command"), list):
        raise ReleaseRefusal("dispatch_contract_invalid",
                             "the post-score dispatch fields are missing from the plan",
                             phase="dispatch")
    post_contract = validate_post_score_contract(
        dense_argv["rendered"], handoff["preserve_command"], run_root)
    try:
        workflow.validate_split(resolved)
        workflow.validate_commands(resolved)
    except workflow.Refusal as exc:
        raise ReleaseRefusal(exc.code, exc.reason, phase=exc.phase, **exc.details) from exc

    document = {
        "schema": SCHEMA_DISPATCH,
        "decision": "pass",
        "root": str(root.resolve()),
        "run_root": str(run_resolved),
        "phases": phases,
        "executables": executables,
        "limits": {
            "spec_timeout_seconds": spec_timeout,
            "supervisor_timeout_seconds": supervisor_timeout,
            "native_worker_seconds": native_worker,
            "profile_timeout_seconds": profile_timeout,
        },
        "lazy": {
            "native_receipts": native_receipts,
            "cpu_receipts": cpu_receipts,
            "post_score_contract_checks": post_contract["checks"],
            "calibration_clean": calibration["clean"],
        },
        "checks": checks,
    }
    return subset.seal(document, "dispatch_sha256")


def validate_cpu_receipt_paths(commands: dict[str, list[str]],
                               run_root: Path) -> dict[str, Any]:
    align_dir = Path(_single_option(commands["cpu_align"], "--receipt-dir",
                                    "cpu_receipt_missing", "cpu_align command"))
    dense_dir = Path(_single_option(commands["cpu_dense"], "--receipt-dir",
                                    "cpu_receipt_missing", "cpu_dense command"))
    align_dir = align_dir.resolve()
    dense_dir = dense_dir.resolve()
    expected_root = (run_root / "cpu" / "receipts").resolve()
    checks = {
        "align_under_expected_root": expected_root in align_dir.parents or
        align_dir == expected_root,
        "dense_under_expected_root": expected_root in dense_dir.parents or
        dense_dir == expected_root,
        "distinct_directories": align_dir != dense_dir,
        "neither_directory_contains_the_other": align_dir not in dense_dir.parents and
        dense_dir not in align_dir.parents,
        "align_named_align": align_dir.name == "align",
        "dense_named_dense": dense_dir.name == "dense",
        "distinct_run_receipts": (align_dir / "run.json") != (dense_dir / "run.json"),
    }
    if not all(checks.values()):
        raise ReleaseRefusal("cpu_receipt_collision",
                             "cpu_align and cpu_dense must have separate immutable receipt dirs",
                             checks=checks, align=str(align_dir), dense=str(dense_dir))
    return {
        "align_dir": str(align_dir),
        "dense_dir": str(dense_dir),
        "align_run": str(align_dir / "run.json"),
        "dense_run": str(dense_dir / "run.json"),
        "distinct": True,
    }


def validate_post_score_contract(native_dense_args: str, preserve_command: list[str],
                                 run_root: Path) -> dict[str, Any]:
    tokens = _parsed_native_args(native_dense_args)
    preserve = list(preserve_command)
    dense = (run_root / "native" / "dense").resolve()
    freeze = Path(_single_option(tokens, "--freeze", "post_score_invalid",
                                 "native dense argv")).resolve()
    adopt_geometry = Path(_single_option(preserve, "--adopt-geometry", "post_score_invalid",
                                         "preserve command")).resolve()
    adopt_baseline = Path(_single_option(preserve, "--adopt-baseline", "post_score_invalid",
                                         "preserve command")).resolve()
    budget_text = _single_option(preserve, "--budget-seconds", "post_score_invalid",
                                 "preserve command")
    try:
        budget = int(budget_text)
    except ValueError as exc:
        raise ReleaseRefusal("post_score_invalid",
                             "--budget-seconds is not an integer",
                             preserve_command=preserve) from exc
    checks = {
        "native_dense_geometry_only": "--geometry-only" in tokens,
        "native_dense_no_adopt": "--adopt-geometry" not in tokens,
        "native_dense_no_export": "--export-policy" not in tokens,
        "native_dense_freeze": freeze == (dense / "baseline.json").resolve(),
        "preserve_adopts_geometry": adopt_geometry == dense,
        "preserve_adopts_baseline": adopt_baseline == (dense / "baseline.json").resolve(),
        "preserve_cpu": _single_option(preserve, "--device", "post_score_invalid",
                                       "preserve command").casefold() == "cpu",
        "preserve_exports": _single_option(preserve, "--export-policy",
                                            "post_score_invalid",
                                            "preserve command") == "preserve",
        "preserve_no_geometry_only": "--geometry-only" not in preserve,
        "preserve_budget_positive": budget > 0,
    }
    if not all(checks.values()):
        raise ReleaseRefusal("post_score_contract_invalid",
                             "native dense and the post-score adopt are not ordered correctly",
                             checks=checks)
    return {
        "native_dense_geometry_only": True,
        "post_score_adopts_verified_geometry": True,
        "producer_artifacts_required": ["mesh.ply", "audit.json", "manifest.json",
                                        "baseline.json"],
        "preserve_budget_seconds": budget,
        "checks": checks,
        "note": "Native dense stops after the audited mesh; Preserve/Blender run only "
                "after the full-truth surface gate and adopt the verified geometry.",
    }


def _parsed_native_args(native_args: str) -> list[str]:
    try:
        return shlex.split(native_args, posix=True)
    except ValueError as exc:
        raise ReleaseRefusal("native_argv_invalid", f"cannot parse native argv: {exc}") from exc


def _option_values(command: list[str], option: str) -> list[str]:
    return [command[index + 1] for index, item in enumerate(command[:-1]) if item == option]


def _single_option(command: list[str], option: str, code: str, what: str) -> str:
    values = _option_values(command, option)
    if len(values) != 1:
        raise ReleaseRefusal(code, f"{what} must contain exactly one {option}", option=option,
                             values=values)
    return values[0]


def validate_native_argv(native_args: str, subset_input: Path, run_root: Path,
                         supervisor_command: list[str],
                         expected_frames: int | None = None) -> dict[str, Any]:
    tokens = _parsed_native_args(native_args)
    if not tokens or tokens[0] != "align":
        raise ReleaseRefusal("native_argv_invalid", "native align argv must start with align")
    images = _single_option(tokens, "--images", "native_argv_invalid", "native align argv")
    output = _single_option(tokens, "--output", "native_argv_invalid", "native align argv")
    device = _single_option(tokens, "--device", "native_argv_invalid", "native align argv")
    max_images = _single_option(tokens, "--max-images", "native_argv_guard_missing",
                                "native align argv")
    guard_present = "--camera-qualification-guard" in tokens
    if not guard_present:
        raise ReleaseRefusal(
            "native_argv_guard_missing",
            "the actual native align argv does not contain --camera-qualification-guard",
            phase="native_argv",
        )
    expected_count = subset.TARGET_FRAMES if expected_frames is None else expected_frames
    if max_images != str(expected_count):
        raise ReleaseRefusal("native_argv_cap_missing",
                             "the actual native align argv does not cap at the sealed view count",
                             expected=expected_count, actual=max_images)
    expected_images = (subset_input / "images").resolve().as_posix()
    expected_output = (run_root / "native" / "align").resolve().as_posix()
    if Path(images).resolve().as_posix() != expected_images:
        raise ReleaseRefusal("native_argv_input_mismatch",
                             "native align argv does not read the sealed subset images",
                             expected=expected_images, actual=images)
    if Path(output).resolve().as_posix() != expected_output:
        raise ReleaseRefusal("native_argv_output_mismatch",
                             "native align argv does not write the expected align output",
                             expected=expected_output, actual=output)
    if device.casefold() != "gpu":
        raise ReleaseRefusal("native_argv_device_mismatch", "native align argv is not the GPU arm",
                             actual=device)
    workload_args = _single_option(supervisor_command, "--workload-args",
                                   "native_argv_invalid", "supervisor command")
    workload = _single_option(supervisor_command, "--workload", "native_argv_invalid",
                              "supervisor command")
    if workload.casefold() != "align":
        raise ReleaseRefusal("native_argv_workload_mismatch",
                             "supervisor workload is not Align", actual=workload)
    if workload_args != native_args:
        raise ReleaseRefusal(
            "native_argv_supervisor_mismatch",
            "the supervisor --workload-args value does not exactly equal the native align argv",
            expected=native_args, actual=workload_args,
        )
    return {
        "rendered": native_args,
        "tokens": tokens,
        "guard": "--camera-qualification-guard",
        "guard_present": True,
        "max_images": int(max_images),
        "images": images,
        "output": output,
        "device": device,
        "supervisor_workload": workload,
        "supervisor_workload_args_match": True,
        "evidence_source": "actual rendered native align argv and supervisor --workload-args, "
                           "not plan metadata",
    }


def validate_native_dense_argv(native_dense_args: str, subset_input: Path, run_root: Path,
                              supervisor_command: list[str]) -> dict[str, Any]:
    tokens = _parsed_native_args(native_dense_args)
    if not tokens or tokens[0] != "reconstruct":
        raise ReleaseRefusal("native_dense_argv_invalid",
                             "native dense argv must start with reconstruct")
    model = _single_option(tokens, "--model", "native_dense_argv_invalid",
                           "native dense argv")
    images = _single_option(tokens, "--images", "native_dense_argv_invalid",
                            "native dense argv")
    run = _single_option(tokens, "--run", "native_dense_argv_invalid",
                         "native dense argv")
    device = _single_option(tokens, "--device", "native_dense_argv_invalid",
                            "native dense argv")
    expected_model = (run_root / "native" / "align").resolve().as_posix()
    expected_images = (subset_input / "images").resolve().as_posix()
    expected_run = (run_root / "native" / "dense").resolve().as_posix()
    if Path(model).resolve().as_posix() != expected_model:
        raise ReleaseRefusal("native_dense_argv_model_mismatch",
                             "native dense argv does not read the verified native align model",
                             expected=expected_model, actual=model)
    if Path(images).resolve().as_posix() != expected_images:
        raise ReleaseRefusal("native_dense_argv_input_mismatch",
                             "native dense argv does not read the sealed subset images",
                             expected=expected_images, actual=images)
    if Path(run).resolve().as_posix() != expected_run:
        raise ReleaseRefusal("native_dense_argv_output_mismatch",
                             "native dense argv does not write the expected dense output",
                             expected=expected_run, actual=run)
    if device.casefold() != "gpu":
        raise ReleaseRefusal("native_dense_argv_device_mismatch",
                             "native dense argv is not the GPU arm", actual=device)
    if "--geometry-only" not in tokens:
        raise ReleaseRefusal("native_dense_geometry_only_missing",
                             "native dense must stop after geometry; it must not Preserve "
                             "before scoring")
    if "--adopt-geometry" in tokens:
        raise ReleaseRefusal("native_dense_adopt_geometry_invalid",
                             "native dense and the post-score adopt must be separate runs")
    if "--export-policy" in tokens:
        raise ReleaseRefusal("native_dense_export_before_score",
                             "native dense must not export before the truth score")
    freeze = _single_option(tokens, "--freeze", "native_dense_argv_invalid",
                            "native dense argv")
    expected_freeze = (run_root / "native" / "dense" / "baseline.json").resolve().as_posix()
    if Path(freeze).resolve().as_posix() != expected_freeze:
        raise ReleaseRefusal("native_dense_baseline_mismatch",
                             "native dense baseline is not beside the dense output",
                             expected=expected_freeze, actual=freeze)
    workload = _single_option(supervisor_command, "--workload",
                              "native_dense_argv_invalid", "native dense supervisor")
    workload_args = _single_option(supervisor_command, "--workload-args",
                                   "native_dense_argv_invalid", "native dense supervisor")
    if workload.casefold() != "reconstruct":
        raise ReleaseRefusal("native_dense_argv_workload_mismatch",
                             "native dense supervisor workload is not Reconstruct",
                             actual=workload)
    if workload_args != native_dense_args:
        raise ReleaseRefusal(
            "native_dense_argv_supervisor_mismatch",
            "the dense supervisor --workload-args value does not exactly equal the dense argv",
            expected=native_dense_args, actual=workload_args,
        )
    return {
        "rendered": native_dense_args,
        "model": model,
        "images": images,
        "run": run,
        "device": device,
        "workload": workload,
        "supervisor_workload_args_match": True,
    }


def validate_no_calibration_feed(commands: dict[str, list[str]], evaluation_root: Path,
                                 input_root: Path) -> dict[str, Any]:
    evaluation = evaluation_root.resolve().as_posix().casefold()
    inference_names = ("cpu_align", "native_align", "cpu_dense", "native_dense")
    forbidden_flags = ("--reference", "--truth", "--masks", "--calibration",
                       "--camera-reference", "--reference-cameras")
    problems = []
    for name in inference_names:
        command = commands[name]
        text = " ".join(str(item) for item in command).casefold()
        if evaluation in text:
            problems.append({"command": name, "reason": "evaluation root in inference argv"})
        for flag in forbidden_flags:
            if flag in text:
                problems.append({"command": name, "reason": f"forbidden calibration flag {flag}"})
        if name in ("cpu_align", "cpu_dense"):
            input_value = _single_option(command, "--input-root", "calibration_feed",
                                         f"{name} command")
            if Path(input_value).resolve() != input_root.resolve():
                problems.append({"command": name,
                                 "reason": "CPU comparator does not read the sealed inference root"})
    if problems:
        raise ReleaseRefusal("cpu_calibration_feed", "an inference command can read evaluation "
                                                     "calibration/truth data", phase="preflight",
                             problems=problems)
    return {"clean": True, "inference_commands": list(inference_names),
            "evaluation_root": str(evaluation_root.resolve()),
            "input_root": str(input_root.resolve()),
            "note": "The CPU comparator sees images/config only; truth, reference cameras and "
                    "masks are evaluator-only."}


def _render_post_score(profile: dict[str, Any], base: Path, subset_input: Path,
                       run_root: Path, *, preserve_launcher: list[str] | None = None,
                       blender_launcher: list[str] | None = None) -> dict[str, Any]:
    native_cli = profiles.tool_path(profile, base, "native_cli")
    blender = profiles.tool_path(profile, base, "blender")
    validate_glb = profiles.tool_path(profile, base, "validate_glb")
    preserve = run_root / "preserve"
    dense = run_root / "native" / "dense"
    preserve_prefix = list(preserve_launcher) if preserve_launcher else [str(native_cli)]
    blender_prefix = list(blender_launcher) if blender_launcher else [str(blender)]
    images_name = str((profile.get("input") or {}).get("images") or "images")
    preserve_command = preserve_prefix + [
        "reconstruct",
        "--model", str(run_root / "native" / "align"),
        "--images", str(subset_input / images_name),
        "--run", str(preserve),
        "--device", "cpu",
        "--adopt-geometry", str(dense),
        "--adopt-baseline", str(dense / "baseline.json"),
        "--export-policy", "preserve",
        "--texels-per-unit", "1000000",
        "--atlas", "2048",
        "--gutter", "4",
        "--budget-seconds", "1200",
        "--json",
    ]
    blender_command = blender_prefix + [
        "--background", "--factory-startup",
        "--python", str(validate_glb), "--",
        "--glb", str(preserve / "model.glb"),
        "--json", str(preserve / "blender-report.json"),
        "--expect", "any", "--samples", "16", "--resolution", "640x480",
    ]
    return {
        "status": "scheduled_after_surface_gate",
        "requires": "comparison surface gate pass",
        "geometry": str(dense / "mesh.ply"),
        "dense_dir": str(dense),
        "preserve_dir": str(preserve),
        "preserve_command": preserve_command,
        "blender_command": blender_command,
        "expected_outputs": {
            "preserve_manifest": str(preserve / "manifest.json"),
            "preserve_mesh": str(preserve / "mesh.ply"),
            "geometry_source": str(preserve / "geometry_source.json"),
            "glb": str(preserve / "model.glb"),
            "blender_report": str(preserve / "blender-report.json"),
        },
        "producer_artifacts_required": ["mesh.ply", "audit.json", "manifest.json",
                                        "baseline.json"],
        "note": "Preserve and Blender consume the verified native dense geometry only after "
                "the independent truth score passes. The runner verifies the exact producer "
                "baseline/manifest/mesh/audit identity before and after the CPU adopt.",
    }


def _release_spec(profile: dict[str, Any], base: Path, dataset: str, scene: str,
                  subset_input: Path, subset_eval: Path, run_root: Path,
                  release_id: str, commands: dict[str, list[str]]) -> dict[str, Any]:
    tools = [{"name": name, "path": str(profiles.tool_path(profile, base, name))}
             for name in sorted(profile["tools"])]
    evaluation_names = profile.get("evaluation") or {}
    reference_name = str(evaluation_names.get("reference") or "reference-cameras.json")
    truth_name = str(evaluation_names.get("truth") or "truth.ply")
    reference = load_json(subset_eval / reference_name, "reference_missing",
                          "subset reference")
    arms = [
        {
            "name": "cpu",
            "device": "cpu",
            "align_command": commands["cpu_align"],
            "dense_command": commands["cpu_dense"],
            "camera_evaluator_command": commands["camera_cpu"],
            "align_receipt": "colmap/sparse-txt-1/points3D.txt",
            "dense_artifact": "mesh.ply",
        },
        {
            "name": "native",
            "device": "gpu",
            "align_command": commands["native_align"],
            "dense_command": commands["native_dense"],
            "camera_evaluator_command": commands["camera_native"],
            "align_receipt": "points3D.txt",
            "dense_artifact": "mesh.ply",
            "align_output_must_not_exist": True,
        },
    ]
    return {
        "schema": workflow.SCHEMA_SPEC,
        "benchmark_id": release_id,
        "mode": "real",
        "dataset": dataset,
        "scene": scene,
        "input": {"root": str(subset_input),
                  "images": str((profile.get("input") or {}).get("images") or "images"),
                  "config": str((profile.get("input") or {}).get("config") or "align.json")},
        "evaluation": {"root": str(subset_eval), "reference": reference_name,
                       "truth": truth_name},
        "tools": tools,
        "camera_admission": {
            "expected_image_count": len(reference["selected_frames"]),
            "reference_focal_px": float(reference["reference_focal_px"]),
            "evaluator": str(profiles.tool_path(profile, base, "camera_report")),
            "gates": dict(profile["camera_admission"]["gates"]),
        },
        "arms": arms,
        "comparison": {
            "evaluator": str(profiles.tool_path(profile, base, "benchmark_compare")),
            "command": commands["comparison"],
            "artifact": "comparison.json",
        },
        "limits": {"timeout_seconds": int(profile["supervisor"]["timeout_seconds"])},
    }


def _resolved_spec(spec_path: Path) -> workflow.ResolvedSpec:
    try:
        spec = load_json(spec_path, "release_spec_missing", "release spec")
        return workflow.ResolvedSpec(spec, spec_path, spec_path.parent)
    except subset.ReleaseError as exc:
        raise ReleaseRefusal(exc.code, exc.reason, phase="spec",
                             **exc.details) from exc
    except workflow.Refusal as exc:
        raise ReleaseRefusal(exc.code, exc.reason, phase=exc.phase,
                             **exc.details) from exc


def _claim_identity(registry_path: Path, settlement_path: Path, claim_store: Path,
                    *, expected_dataset: str = "martine",
                    expected_scene: str = "surgery_scissors",
                    require_authoritative_store: bool = True) -> dict[str, Any]:
    verified = _workflow_call(admission.verify_record, settlement_path, registry_path,
                              expected_dataset=expected_dataset,
                              expected_scene=expected_scene, requested_bytes=0)
    canonical = verified["canonical"]
    key = workflow.claim_key(canonical)
    checker = workflow.check_real_claim_store if require_authoritative_store \
        else workflow.check_claim_store
    store = _workflow_call(checker, claim_store)
    path = workflow.claim_path(store, key)
    return {
        "canonical": canonical,
        "claim_key": key,
        "claim_store": str(store),
        "claim_path": str(path),
        "claim_absent": not path.exists(),
        "admission_record_sha256": verified["record"]["record_sha256"],
        "admission_sha256": sha256_file(settlement_path),
    }


def prepare(root: Path, source: Path = DEFAULT_SOURCE, profile_path: Path = DEFAULT_PROFILE,
            w6_root: Path = DEFAULT_W6, registry_path: Path = DEFAULT_REGISTRY,
            claim_store: Path = DEFAULT_CLAIM_STORE) -> dict[str, Any]:
    root = root.resolve()
    source = source.resolve()
    profile_path = profile_path.resolve()
    w6_root = w6_root.resolve()
    registry_path = registry_path.resolve()
    claim_store = claim_store.resolve()
    if root.exists() and any(root.iterdir()):
        allowed = {"evidence", "subset", "input", "evaluation", "plan", "staging.json",
                   "admission.json"}
        unexpected = sorted(item.name for item in root.iterdir() if item.name not in allowed)
        if unexpected:
            raise ReleaseRefusal("root_not_fresh", "release root contains unexpected entries",
                                 phase="prepare", entries=unexpected)
        if (root / "plan" / "release-plan.json").exists():
            raise ReleaseRefusal("already_prepared", "the release root already has a plan",
                                 phase="prepare")
    root.mkdir(parents=True, exist_ok=True)
    (root / "evidence").mkdir(exist_ok=True)
    (root / "subset").mkdir(exist_ok=True)
    (root / "plan").mkdir(exist_ok=True)

    source_path = root / "evidence" / "source-integrity.json"
    if source_path.exists():
        source_check = _load_sealed(source_path, "source_check_invalid", "source integrity",
                                    "source_check_sha256")
        if source_check.get("root") != str(source):
            raise ReleaseRefusal("source_changed", "source integrity record names another root")
        fresh_source = subset.verify_source_package(source)
        if fresh_source["source_check_sha256"] != source_check["source_check_sha256"]:
            raise ReleaseRefusal("source_changed",
                                 "the admitted source package changed after its integrity receipt")
    else:
        source_check = subset.verify_source_package(source)
        write_json(source_path, source_check, exclusive=True)

    selection_path = root / "subset" / "selection.json"
    if selection_path.exists():
        selection = _load_sealed(selection_path, "selection_invalid", "subset selection",
                                 "selection_sha256")
        if selection.get("source_root") != str(source):
            raise ReleaseRefusal("selection_stale", "the sealed selection names another source")
    else:
        selection = subset.selection_document(source)
        write_json(selection_path, selection, exclusive=True)

    assessment_path = root / "subset" / "assessment.json"
    if assessment_path.exists():
        assessment = _load_sealed(assessment_path, "assessment_invalid", "subset assessment",
                                  "assessment_sha256")
        if assessment.get("selection_sha256") != selection["selection_sha256"]:
            raise ReleaseRefusal("assessment_stale", "the assessment does not belong to the selection")
    else:
        assessment = subset.assess(source, selection_path, assessment_path)
    if assessment.get("decision") != "pass":
        raise ReleaseRefusal("subset_lacks_evidence",
                             "the predeclared subset did not meet the evidence floors",
                             phase="assessment",
                             failed=assessment.get("failed_criteria"))

    staging_path = root / "staging.json"
    if not (root / "input").exists() or not (root / "evaluation").exists() or not staging_path.exists():
        staging = subset.stage_subset(source, selection, root)
    else:
        staging = _load_sealed(staging_path, "staging_invalid", "subset staging",
                               "staging_sha256")
        if staging.get("selection_sha256") != selection["selection_sha256"]:
            raise ReleaseRefusal("staging_stale", "the staging record does not belong to the selection")
        from artifact_identity import tree_digest
        if tree_digest(root / "input") != staging["input"]["tree_sha256"]:
            raise ReleaseRefusal("staging_changed", "the staged inference tree changed")
        if tree_digest(root / "evaluation") != staging["evaluation"]["tree_sha256"]:
            raise ReleaseRefusal("staging_changed", "the staged evaluation tree changed")

    settlement_path = source / "admission" / "settlement.json"
    admission_copy = root / "admission.json"
    if admission_copy.exists():
        if sha256_file(admission_copy) != sha256_file(settlement_path):
            raise ReleaseRefusal("admission_copy_changed",
                                 "the local admission copy no longer matches the source settlement")
    else:
        shutil.copyfile(settlement_path, admission_copy)
    admission_identity = _claim_identity(registry_path, admission_copy, claim_store)
    if not admission_identity["claim_absent"]:
        raise ReleaseRefusal("attempt_already_claimed",
                             "the canonical martine/surgery_scissors identity already has an attempt",
                             phase="claim", claim=admission_identity)

    profile, base = _profile_and_base(profile_path)
    tool_status = _check_tools(profile, base)
    runtime_identity = runtime_dependency_identity(profile, base)
    native_help = probe_native_cli(profile, base, root,
                                   runtime_identity["path_prefix"])
    timeouts = validate_timeout_hierarchy(profile)
    subset_input = root / "input"
    subset_eval = root / "evaluation"
    run_root = root / "run"
    release_id = "martine-surgery-scissors-64-release-v2"
    base_plan_path = root / "plan" / "base-plan.json"
    try:
        base_plan = profiles.derive_plan(
            profile, base, "martine", "surgery_scissors", registry_path,
            run_root, subset_input, subset_eval, subset_input / "frames.json",
            admission_copy, base_plan_path,
        )
    except profiles.Refusal as exc:
        raise ReleaseRefusal(exc.code, exc.reason, phase="plan", **exc.details) from exc
    base_stages = {stage["name"]: stage for stage in base_plan["stages"]}
    native_align = base_stages["native_align"]
    native_dense = base_stages["native_dense"]
    native_args = str(native_align["arguments"])
    native_dense_args = str(native_dense["arguments"])
    native_align_command = list(native_align["commands"][0])
    native_dense_command = list(native_dense["commands"][0])
    native_argv = validate_native_argv(native_args, subset_input, run_root, native_align_command)
    native_dense_argv = validate_native_dense_argv(
        native_dense_args, subset_input, run_root, native_dense_command)

    cpu_align_command = [
        sys.executable, str(CPU_EXECUTOR), "run", "--profile", str(profile_path),
        "--stage", "cpu_align", "--input-root", str(subset_input),
        "--align", str(run_root / "cpu" / "align"),
        "--dense", str(run_root / "cpu" / "dense"),
        "--frames", str(subset_input / "frames.json"),
        "--receipt-dir", str(run_root / "cpu" / "receipts" / "align"),
        "--timeout-seconds", "1800", "--json",
    ]
    cpu_dense_command = [
        sys.executable, str(CPU_EXECUTOR), "run", "--profile", str(profile_path),
        "--stage", "cpu_dense", "--input-root", str(subset_input),
        "--align", str(run_root / "cpu" / "align"),
        "--dense", str(run_root / "cpu" / "dense"),
        "--frames", str(subset_input / "frames.json"),
        "--receipt-dir", str(run_root / "cpu" / "receipts" / "dense"),
        "--gate-receipt", str(run_root / "gates" / "cpu-dense-gate.json"),
        "--timeout-seconds", "1800", "--json",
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
    calibration = validate_no_calibration_feed(commands, subset_eval, subset_input)
    cpu_receipts = validate_cpu_receipt_paths(commands, run_root)
    post_score = _render_post_score(profile, base, subset_input, run_root)
    post_contract = validate_post_score_contract(
        native_dense_args, post_score["preserve_command"], run_root)
    release_spec = _release_spec(profile, base, "martine", "surgery_scissors",
                                 subset_input, subset_eval, run_root, release_id, commands)
    release_spec_path = root / "plan" / "release-spec.json"
    write_json(release_spec_path, release_spec)
    resolved = _resolved_spec(release_spec_path)
    reference = _workflow_call(workflow.load_reference, resolved)
    _workflow_call(workflow.validate_input_frames, resolved, reference)

    w6_check_path = root / "evidence" / "w6-pin-identity.json"
    if w6_check_path.exists():
        w6_check = _load_sealed(w6_check_path, "w6_check_invalid", "W6 pin identity",
                                "w6_check_sha256")
    else:
        w6_check = subset.w6_pin_identity(w6_root, profile_path, native_args)
        write_json(w6_check_path, w6_check, exclusive=True)
    if not w6_check.get("reuse_live_supervisor_qualification"):
        raise ReleaseRefusal("w6_supervisor_pins_mismatch",
                             "the W6 live supervisor qualification pins do not match",
                             phase="w6", deltas=w6_check.get("deltas"))

    blockers = [
        {
            "code": "real_execution_disabled_by_default",
            "status": "open",
            "reason": "No stage starts without a separate sealed one-shot enablement and an "
                      "explicit --enable-real-execution flag.",
        },
        {
            "code": "w6_exact_argv_live_qualification_delta",
            "status": "declared",
            "reason": "The W6 live supervisor qualification pins match, but its exact argv did "
                      "not contain --camera-qualification-guard, --max-images 64, "
                      "--geometry-only or the producer --freeze baseline.",
        },
        {
            "code": "camera_report_pin_delta_since_w6",
            "status": "declared",
            "reason": "The current frozen camera evaluator hash differs from W6; only the live "
                      "supervisor mechanics are reused.",
        },
        {
            "code": "selected_view_visibility_interval",
            "status": "declared",
            "reason": "The 64-view full-truth visibility is bounded, not exact: lower/upper "
                      "area fractions and the interval are reported; the full-truth gates are "
                      "unchanged.",
        },
    ]
    plan = {
        "schema": SCHEMA_PLAN,
        "tool_version": TOOL_VERSION,
        "release_id": "martine-surgery-scissors-64-release-v2",
        "created_utc": utc_now(),
        "source": {"root": str(source), "source_check": source_check},
        "subset": {
            "selection": selection,
            "assessment": assessment,
            "staging": staging,
            "selected_frames": selection["selected_frames"],
            "selected_view_count": selection["selected_view_count"],
            "source_view_count": selection["source_view_count"],
            "selection_path": str(selection_path),
            "assessment_path": str(assessment_path),
            "staging_path": str(staging_path),
        },
        "identity": admission_identity,
        "profile": {
            "path": str(profile_path),
            "sha256": sha256_file(profile_path),
            "profile_id": profile["profile_id"],
            "pins": tool_status,
        },
        "runtime": {
            "path_prefix": runtime_identity["path_prefix"],
            "dependency_identity": runtime_identity,
            "native_cli_help": native_help,
        },
        "timeouts": timeouts,
        "cpu_receipts": cpu_receipts,
        "w6": {"root": str(w6_root), "check": w6_check,
               "receipt_sha256": w6_check["receipt"]["sha256"],
               "reuse_live_supervisor_qualification": w6_check[
                   "reuse_live_supervisor_qualification"]},
        "input": {
            "root": str(subset_input),
            "frames": selection["selected_frames"],
            "frames_sha256": sha256_file(subset_input / "frames.json"),
            "tree_sha256": staging["input"]["tree_sha256"],
            "image_count": staging["input"]["image_count"],
        },
        "evaluation": {
            "root": str(subset_eval),
            "reference": str(subset_eval / "reference-cameras.json"),
            "reference_sha256": sha256_file(subset_eval / "reference-cameras.json"),
            "truth": str(subset_eval / "truth.ply"),
            "truth_sha256": sha256_file(subset_eval / "truth.ply"),
            "tree_sha256": staging["evaluation"]["tree_sha256"],
        },
        "gates": {
            "camera": dict(profile["camera_admission"]["gates"]),
            "registered_images_exact": subset.TARGET_FRAMES,
            "native_argv_guard": "--camera-qualification-guard",
            "surface": dict(subset.FULL_TRUTH_GATES),
            "supervisor": dict(profile["receipt"]),
            "dense_requires": [
                "both camera reports pass with exactly 64/64 registered",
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
        "commands": commands,
        "release_order": [
            {"phase": "cpu_align", "kind": "cpu", "command": commands["cpu_align"]},
            {"phase": "native_align", "kind": "supervisor", "command": commands["native_align"]},
            {"phase": "camera_cpu", "kind": "evaluator", "command": commands["camera_cpu"]},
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
        "base_plan": {"path": str(base_plan_path), "sha256": sha256_file(base_plan_path)},
        "release_spec": {"path": str(release_spec_path), "sha256": sha256_file(release_spec_path)},
        "execution": {
            "real_execution_enabled": False,
            "default": "disabled",
            "enablement_required": True,
            "one_shot": True,
            "attempts": 1,
            "retries": 0,
        },
        "blockers": blockers,
        "notes": [
            "No child was launched, no attempt was claimed, no real or synthetic GPU "
            "workload was started, and no admitted package file was modified.",
            "The native argv guard is bound to the actual rendered argv, not only plan metadata.",
            "The full measured truth mesh remains the scoring target; selected-view visibility "
            "is reported as a bounded descriptive/uncertainty quantity.",
        ],
    }
    dispatch_contract = validate_dispatch_contract(
        plan, profile, resolved, root=root, run_root=run_root)
    plan = seal(plan, "plan_sha256")
    write_json(root / "plan" / "release-plan.json", plan, exclusive=True)
    lock = {
        "schema": SCHEMA_LOCK,
        "release_plan_path": "plan/release-plan.json",
        "release_plan_sha256": plan["plan_sha256"],
        "source_check_sha256": source_check["source_check_sha256"],
        "selection_sha256": selection["selection_sha256"],
        "assessment_sha256": assessment["assessment_sha256"],
        "staging_sha256": staging["staging_sha256"],
        "release_spec_sha256": sha256_file(release_spec_path),
        "registry": {"path": str(registry_path), "sha256": sha256_file(registry_path)},
        "admission": {"path": str(admission_copy), "sha256": sha256_file(admission_copy),
                      "record_sha256": admission_identity["admission_record_sha256"]},
        "profile": {"path": str(profile_path), "sha256": sha256_file(profile_path),
                    "profile_id": profile["profile_id"]},
        "tools": tool_status,
        "runtime": {"path_prefix": runtime_identity["path_prefix"],
                    "runtime_sha256": runtime_identity["runtime_sha256"],
                    "native_cli_help_sha256": native_help["native_cli_help_sha256"]},
        "timeouts": {"timeout_sha256": timeouts["timeout_sha256"],
                     "timeouts": timeouts["timeouts"]},
        "cpu_receipts": cpu_receipts,
        "post_score_contract": post_contract,
        "w6": {"root": str(w6_root), "check_sha256": w6_check["w6_check_sha256"],
               "receipt_sha256": w6_check["receipt"]["sha256"],
               "reuse_live_supervisor_qualification":
                   w6_check["reuse_live_supervisor_qualification"]},
        "claim": {key: admission_identity[key] for key in
                  ("claim_key", "claim_store", "claim_path", "claim_absent")},
        "canonical": admission_identity["canonical"],
        "identities": {
            "config": workflow.file_identity(subset_input / "align.json", root),
            "input_tree": workflow.tree_identity(subset_input, root),
            "evaluation_tree": workflow.tree_identity(subset_eval, root),
            "reference": workflow.file_identity(
                subset_eval / "reference-cameras.json", root),
            "truth": workflow.file_identity(subset_eval / "truth.ply", root),
            "tools": {name: workflow.file_identity(Path(path), root)
                      for name, path in
                      ((item["name"], item["path"]) for item in tool_status)},
        },
        "created_utc": utc_now(),
    }
    lock = seal(lock, "lock_sha256")
    write_json(root / "plan" / "release-lock.json", lock, exclusive=True)
    hard_checks = {
        "source_integrity": True,
        "subset_sealed_before_assessment": True,
        "subset_assessment_pass": assessment.get("decision") == "pass",
        "staging_disjoint_and_clean": True,
        "profile_pins": True,
        "w6_supervisor_pins": bool(w6_check.get("reuse_live_supervisor_qualification")),
        "runtime_dependencies": runtime_identity["runtime_sha256"] is not None,
        "native_cli_help": native_help["pass"],
        "timeout_hierarchy": timeouts["timeout_sha256"] is not None,
        "cpu_receipts_separate": cpu_receipts["distinct"],
        "native_argv_guard": native_argv["guard_present"],
        "dispatch_contract": dispatch_contract["decision"] == "pass",
        "native_dense_geometry_only": native_dense_argv["rendered"].find(
            "--geometry-only") >= 0,
        "post_score_contract": post_contract["post_score_adopts_verified_geometry"],
        "no_calibration_feed": calibration["clean"],
        "claim_absent": admission_identity["claim_absent"],
        "exact_64_views": (selection["selected_view_count"] == subset.TARGET_FRAMES and
                           len(plan["input"]["frames"]) == subset.TARGET_FRAMES),
        "surface_gates_frozen": plan["gates"]["surface"]["native_recall_min"] == 0.95 and
                               plan["gates"]["surface"][
                                   "native_accuracy_p90_max_mm"] == 10.0,
    }
    gate = {
        "schema": SCHEMA_GATE,
        "decision": "disabled",
        "enabled": False,
        "reason": "Real execution is disabled by default. A separate parent-owned one-shot "
                  "enablement is required after an independent check of this plan.",
        "release_plan_sha256": plan["plan_sha256"],
        "release_lock_sha256": lock["lock_sha256"],
        "enablement_ready": all(hard_checks.values()),
        "hard_checks": hard_checks,
        "blockers": blockers,
        "created_utc": utc_now(),
    }
    gate = seal(gate, "gate_sha256")
    write_json(root / "plan" / "release-gate.json", gate, exclusive=True)
    return {
        "decision": "prepared_disabled",
        "root": str(root),
        "plan_sha256": plan["plan_sha256"],
        "lock_sha256": lock["lock_sha256"],
        "gate_sha256": gate["gate_sha256"],
        "enablement_ready": gate["enablement_ready"],
        "selected_views": selection["selected_view_count"],
        "assessment": assessment["decision"],
        "w6_reuse": w6_check["reuse_live_supervisor_qualification"],
        "native_argv_guard": native_argv["guard_present"],
    }


def _load_plan(root: Path, *, plan_schema: str = SCHEMA_PLAN,
               lock_schema: str = SCHEMA_LOCK,
               gate_schema: str = SCHEMA_GATE) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    plan = _load_sealed(root / "plan" / "release-plan.json", "plan_invalid", "release plan",
                        "plan_sha256")
    lock = _load_sealed(root / "plan" / "release-lock.json", "lock_invalid", "release lock",
                        "lock_sha256")
    gate = _load_sealed(root / "plan" / "release-gate.json", "gate_invalid", "release gate",
                        "gate_sha256")
    if plan.get("schema") != plan_schema:
        raise ReleaseRefusal("plan_invalid",
                             "the release plan has a schema this reader does not interpret",
                             expected=plan_schema, actual=plan.get("schema"))
    if lock.get("schema") != lock_schema:
        raise ReleaseRefusal("lock_invalid",
                             "the release lock has a schema this reader does not interpret",
                             expected=lock_schema, actual=lock.get("schema"))
    if gate.get("schema") != gate_schema:
        raise ReleaseRefusal("gate_invalid",
                             "the release gate has a schema this reader does not interpret",
                             expected=gate_schema, actual=gate.get("schema"))
    if lock.get("release_plan_sha256") != plan.get("plan_sha256"):
        raise ReleaseRefusal("plan_lock_mismatch", "release lock does not bind the plan")
    if gate.get("release_plan_sha256") != plan.get("plan_sha256") or \
            gate.get("release_lock_sha256") != lock.get("lock_sha256"):
        raise ReleaseRefusal("gate_mismatch", "release gate does not bind plan/lock")
    return plan, lock, gate


def preflight(root: Path, registry_path: Path = DEFAULT_REGISTRY,
              claim_store: Path = DEFAULT_CLAIM_STORE) -> dict[str, Any]:
    root = root.resolve()
    plan, lock, gate = _load_plan(root)
    checks: list[dict[str, Any]] = []

    def add(name: str, ok: bool, detail: Any = None) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    source = plan["source"]["source_check"]
    source_root = Path(plan["source"]["root"])
    if source_root.is_dir():
        fresh = subset.verify_source_package(source_root)
        add("source_integrity", fresh["source_check_sha256"] == source["source_check_sha256"],
            {"recorded": source["source_check_sha256"],
             "fresh": fresh["source_check_sha256"]})
    else:
        add("source_integrity", False, {"missing": str(source_root)})

    selection = plan["subset"]["selection"]
    selection_path = Path(plan["subset"]["selection_path"])
    if selection_path.is_file():
        current = _load_sealed(selection_path, "selection_invalid", "subset selection",
                               "selection_sha256")
        add("selection_seal", current["selection_sha256"] == selection["selection_sha256"])
        add("selection_64", current.get("selected_view_count") == subset.TARGET_FRAMES)
    else:
        add("selection_seal", False, {"missing": str(selection_path)})
    assessment_path = Path(plan["subset"]["assessment_path"])
    if assessment_path.is_file():
        assessment = _load_sealed(assessment_path, "assessment_invalid", "subset assessment",
                                  "assessment_sha256")
        add("assessment_seal", assessment["assessment_sha256"] ==
            plan["subset"]["assessment"]["assessment_sha256"])
        add("assessment_pass", assessment.get("decision") == "pass")
        add("assessment_gates_unchanged", assessment.get("full_truth_gates_unchanged") ==
            subset.FULL_TRUTH_GATES)
    else:
        add("assessment_seal", False, {"missing": str(assessment_path)})
        add("assessment_pass", False)

    from artifact_identity import tree_digest
    add("input_tree", tree_digest(root / "input") == plan["input"]["tree_sha256"],
        plan["input"]["tree_sha256"])
    add("evaluation_tree", tree_digest(root / "evaluation") ==
        plan["evaluation"]["tree_sha256"], plan["evaluation"]["tree_sha256"])
    frames = load_json(root / "input" / "frames.json", "frames_missing", "subset frames")
    reference = load_json(root / "evaluation" / "reference-cameras.json", "reference_missing",
                          "subset reference")
    images = sorted(path.name for path in (root / "input" / "images").iterdir()
                    if path.is_file())
    add("exact_selected_frames", frames == plan["input"]["frames"] and
        reference.get("selected_frames") == frames and images == sorted(frames) and
        len(frames) == subset.TARGET_FRAMES,
        {"frames": len(frames), "images": len(images)})
    run_root = root / "run"
    add("run_root_fresh", not run_root.exists() or not any(run_root.iterdir()),
        {"path": str(run_root)})

    profile = plan["profile"]
    profile_path = Path(profile["path"])
    if profile_path.is_file():
        add("profile_hash", sha256_file(profile_path) == profile["sha256"])
        current_profile, base = _profile_and_base(profile_path)
        try:
            pins = _check_tools(current_profile, base)
            add("profile_tools", all(item["ok"] for item in pins))
            runtime_identity = runtime_dependency_identity(current_profile, base)
            recorded_runtime = (plan.get("runtime") or {}).get("dependency_identity") or {}
            add("runtime_dependencies",
                runtime_identity["runtime_sha256"] == recorded_runtime.get("runtime_sha256"),
                {"recorded": recorded_runtime.get("runtime_sha256"),
                 "fresh": runtime_identity["runtime_sha256"]})
            help_path = root / "evidence" / "native-cli-help.json"
            help_doc = _load_sealed(help_path, "native_cli_help_invalid",
                                    "native CLI help", "native_cli_help_sha256")
            add("native_cli_help",
                help_doc.get("native_cli_help_sha256") ==
                ((plan.get("runtime") or {}).get("native_cli_help") or {}).get(
                    "native_cli_help_sha256") and
                help_doc.get("pass") is True)
            timeouts = validate_timeout_hierarchy(current_profile)
            add("timeout_hierarchy",
                timeouts["timeout_sha256"] ==
                ((plan.get("timeouts") or {}).get("timeout_sha256")))
            spec_path = Path(plan["release_spec"]["path"])
            spec_ok = spec_path.is_file() and \
                sha256_file(spec_path) == plan["release_spec"]["sha256"]
            add("release_spec_sha256", spec_ok,
                {"path": str(spec_path), "expected": plan["release_spec"]["sha256"]})
            if spec_ok:
                try:
                    resolved_spec = _resolved_spec(spec_path)
                    _workflow_call(workflow.load_reference, resolved_spec)
                    dispatch = validate_dispatch_contract(
                        plan, current_profile, resolved_spec, root=root, run_root=run_root)
                    add("dispatch_contract", dispatch["decision"] == "pass",
                        {"dispatch_sha256": dispatch["dispatch_sha256"],
                         "phases": sorted(dispatch["phases"])})
                except ReleaseRefusal as exc:
                    add("dispatch_contract", False,
                        {"code": exc.code, "reason": exc.reason,
                         "details": exc.details})
        except ReleaseRefusal as exc:
            add("profile_tools", False, {"code": exc.code, "details": exc.details})
    else:
        add("profile_hash", False, {"missing": str(profile_path)})
    w6 = plan["w6"]
    w6_path = root / "evidence" / "w6-pin-identity.json"
    if w6_path.is_file():
        current_w6 = _load_sealed(w6_path, "w6_check_invalid", "W6 pin identity",
                                  "w6_check_sha256")
        fresh_w6 = subset.w6_pin_identity(
            Path(w6["root"]), Path(plan["profile"]["path"]),
            plan["native_argv"]["rendered"])
        add("w6_pin_identity",
            current_w6["w6_check_sha256"] == w6["check"]["w6_check_sha256"] and
            fresh_w6["w6_check_sha256"] == current_w6["w6_check_sha256"] and
            current_w6.get("reuse_live_supervisor_qualification") is True,
            {"recorded": current_w6["w6_check_sha256"],
             "fresh": fresh_w6["w6_check_sha256"]})
        add("w6_exact_argv_delta_declared",
            current_w6.get("exact_release_argv_qualified") is False)
    else:
        add("w6_pin_identity", False, {"missing": str(w6_path)})

    identity = plan["identity"]
    try:
        current_identity = _claim_identity(Path(lock["registry"]["path"]),
                                           Path(lock["admission"]["path"]), claim_store)
        add("admission_identity", current_identity["canonical"] == identity["canonical"] and
            current_identity["admission_record_sha256"] ==
            identity["admission_record_sha256"])
        add("claim_absent", current_identity["claim_absent"])
        add("claim_identity", current_identity["claim_key"] == identity["claim_key"])
    except ReleaseRefusal as exc:
        add("admission_identity", False, {"code": exc.code, "details": exc.details})
        add("claim_absent", False)

    commands = plan["commands"]
    native_argv = plan["native_argv"]
    try:
        fresh_argv = validate_native_argv(native_argv["rendered"], root / "input", root / "run",
                                          commands["native_align"])
        add("native_argv_guard", fresh_argv["guard_present"] and
            fresh_argv["max_images"] == subset.TARGET_FRAMES)
    except ReleaseRefusal as exc:
        add("native_argv_guard", False, {"code": exc.code, "details": exc.details})
    try:
        fresh_dense_argv = validate_native_dense_argv(
            plan["native_dense_argv"]["rendered"], root / "input", root / "run",
            commands["native_dense"])
        add("native_dense_argv", fresh_dense_argv["supervisor_workload_args_match"])
    except ReleaseRefusal as exc:
        add("native_dense_argv", False, {"code": exc.code, "details": exc.details})
    try:
        fresh_calibration = validate_no_calibration_feed(commands, root / "evaluation",
                                                         root / "input")
        add("no_calibration_feed", fresh_calibration["clean"])
    except ReleaseRefusal as exc:
        add("no_calibration_feed", False, {"code": exc.code, "details": exc.details})
    try:
        fresh_receipts = validate_cpu_receipt_paths(commands, root / "run")
        add("cpu_receipts_separate", fresh_receipts["distinct"])
    except ReleaseRefusal as exc:
        add("cpu_receipts_separate", False, {"code": exc.code, "details": exc.details})
    try:
        fresh_post = validate_post_score_contract(
            plan["native_dense_argv"]["rendered"],
            plan["post_score_handoff"]["preserve_command"], root / "run")
        add("post_score_contract", fresh_post["post_score_adopts_verified_geometry"])
    except ReleaseRefusal as exc:
        add("post_score_contract", False, {"code": exc.code, "details": exc.details})

    gates = plan["gates"]
    add("camera_gate_64", gates["camera"]["registered_images_min"] == subset.TARGET_FRAMES)
    add("surface_gate_frozen", gates["surface"]["native_recall_min"] == 0.95 and
        gates["surface"]["native_accuracy_p90_max_mm"] == 10.0 and
        gates["surface"]["tau_mm"] == 5.0)
    add("gate_disabled", gate.get("decision") == "disabled" and gate.get("enabled") is False)
    order = [item.get("phase") for item in plan.get("release_order", [])]
    try:
        comparison_index = order.index("comparison")
        preserve_index = order.index("preserve")
        blender_index = order.index("blender")
        order_ok = comparison_index < preserve_index < blender_index
    except ValueError:
        order_ok = False
    add("post_score_after_comparison", order_ok)
    add("post_score_scheduled",
        plan["post_score_handoff"]["status"] == "scheduled_after_surface_gate")

    decision = "pass" if all(item["ok"] for item in checks) else "refuse"
    document = {
        "schema": SCHEMA_PREFLIGHT,
        "decision": decision,
        "root": str(root),
        "plan_sha256": plan["plan_sha256"],
        "lock_sha256": lock["lock_sha256"],
        "gate_sha256": gate["gate_sha256"],
        "checks": checks,
        "failed": [item["name"] for item in checks if not item["ok"]],
        "real_execution_enabled": False,
        "children_started": 0,
        "claims_created": 0,
        "created_utc": utc_now(),
    }
    document = seal(document, "preflight_sha256")
    target = root / "plan" / "preflight.json"
    if target.exists():
        existing = _load_sealed(target, "preflight_invalid", "preflight", "preflight_sha256")
        if existing.get("plan_sha256") != plan["plan_sha256"] or \
                existing.get("decision") != document["decision"]:
            raise ReleaseRefusal("preflight_exists", "a different preflight already exists")
        return existing
    write_json(target, document, exclusive=True)
    return document


def dry_run(root: Path, registry_path: Path = DEFAULT_REGISTRY,
            claim_store: Path = DEFAULT_CLAIM_STORE) -> dict[str, Any]:
    root = root.resolve()
    plan, lock, gate = _load_plan(root)
    pre = preflight(root, registry_path, claim_store)
    if pre.get("decision") != "pass":
        raise ReleaseRefusal("preflight_failed", "preflight did not pass",
                             phase="dry-run", failed=pre.get("failed"))
    document = {
        "schema": SCHEMA_DRY_RUN,
        "decision": "dry_run_ready_disabled",
        "root": str(root),
        "plan_sha256": plan["plan_sha256"],
        "lock_sha256": lock["lock_sha256"],
        "gate_sha256": gate["gate_sha256"],
        "preflight_sha256": pre["preflight_sha256"],
        "release_order": plan["release_order"],
        "commands": plan["commands"],
        "native_argv": plan["native_argv"],
        "calibration_feed": plan["calibration_feed"],
        "gates": plan["gates"],
        "post_score_handoff": plan["post_score_handoff"],
        "real_execution_enabled": False,
        "children_started": 0,
        "claims_created": 0,
        "created_utc": utc_now(),
    }
    document = seal(document, "dry_run_sha256")
    target = root / "plan" / "dry-run.json"
    if target.exists():
        existing = _load_sealed(target, "dry_run_invalid", "dry run", "dry_run_sha256")
        if existing.get("plan_sha256") != plan["plan_sha256"]:
            raise ReleaseRefusal("dry_run_exists", "a different dry run already exists")
        return existing
    write_json(target, document, exclusive=True)
    return document


def enable(root: Path, *, enabled: bool, registry_path: Path = DEFAULT_REGISTRY,
           claim_store: Path = DEFAULT_CLAIM_STORE) -> dict[str, Any]:
    if not enabled:
        raise ReleaseRefusal("real_execution_disabled",
                             "enable requires the explicit --enable-real-execution flag",
                             phase="enable")
    root = root.resolve()
    plan, lock, gate = _load_plan(root)
    if gate.get("decision") != "disabled":
        raise ReleaseRefusal("gate_not_disabled", "the release gate is not in the disabled state")
    pre = preflight(root, registry_path, claim_store)
    if pre.get("decision") != "pass":
        raise ReleaseRefusal("preflight_failed", "preflight did not pass",
                             phase="enable", failed=pre.get("failed"))
    dry = dry_run(root, registry_path, claim_store)
    if dry.get("decision") != "dry_run_ready_disabled":
        raise ReleaseRefusal("dry_run_failed", "dry run did not pass", phase="enable")
    target = root / "plan" / "release-enablement.json"
    if target.exists():
        raise ReleaseRefusal("already_enabled", "a one-shot enablement already exists",
                             phase="enable", path=str(target))
    document = {
        "schema": SCHEMA_ENABLEMENT,
        "decision": "enabled",
        "enabled": True,
        "one_shot": True,
        "nonce": uuid.uuid4().hex,
        "release_plan_sha256": plan["plan_sha256"],
        "release_lock_sha256": lock["lock_sha256"],
        "release_gate_sha256": gate["gate_sha256"],
        "preflight_sha256": pre["preflight_sha256"],
        "dry_run_sha256": dry["dry_run_sha256"],
        "claim_key": plan["identity"]["claim_key"],
        "claim_path": plan["identity"]["claim_path"],
        "authorized_phases": [item["phase"] for item in plan["release_order"]],
        "post_score_handoff": True,
        "created_utc": utc_now(),
        "note": "Parent-owned one-shot enablement. It does not create the attempt claim; the "
                "run creates it atomically before the first child.",
    }
    document = seal(document, "enablement_sha256")
    write_json(target, document, exclusive=True)
    return document


class ReleaseRunner:
    """Execute the sealed real path with an injectable command runner for inert tests."""

    def __init__(self, root: Path, *, claim_store: Path = DEFAULT_CLAIM_STORE,
                 timeout: int | None = None, command_runner=None,
                 plan_schema: str = SCHEMA_PLAN, lock_schema: str = SCHEMA_LOCK,
                 gate_schema: str = SCHEMA_GATE, preflight_fn=None,
                 require_authoritative_store: bool = True,
                 result_schema: str = SCHEMA_RESULT,
                 claim_mode: str = "real",
                 gpu_workloads: int = 2,
                 result_real_execution_enabled: bool = True,
                 frame_count: int | None = None) -> None:
        self.root = root.resolve()
        self.claim_store = claim_store
        self.plan, self.lock, self.gate = _load_plan(
            self.root, plan_schema=plan_schema, lock_schema=lock_schema,
            gate_schema=gate_schema)
        self.timeout = timeout or 1800
        self.command_runner = command_runner
        self.run_root = self.root / "run"
        self.calls: list[str] = []
        self.align_supervisor: dict[str, Any] | None = None
        self.native_align_evidence: dict[str, Any] | None = None
        self.preflight_fn = preflight_fn
        self.require_authoritative_store = require_authoritative_store
        self.frame_count = int(frame_count or
                               (self.plan.get("input") or {}).get("image_count") or
                               len((self.plan.get("input") or {}).get("frames") or []) or
                               subset.TARGET_FRAMES)
        self.surface_gates = dict((self.plan.get("gates") or {}).get("surface") or
                                  subset.FULL_TRUTH_GATES)
        self.result_schema = result_schema
        self.claim_mode = claim_mode
        self.gpu_workloads = gpu_workloads
        self.result_real_execution_enabled = result_real_execution_enabled
        self.input_root = Path(str((self.plan.get("input") or {}).get("root") or
                                   (self.root / "input"))).resolve()

    def _phase_dispatch(self, phase: str,
                        command: list[str] | None = None) -> dict[str, Any]:
        try:
            return phase_dispatch(self.plan, phase, command)
        except ReleaseRefusal as exc:
            raise StageFailure(exc.code, exc.reason, phase, **exc.details) from exc

    def _phase_timeout(self, phase: str) -> int:
        return int(self._phase_dispatch(phase)["outer_timeout_seconds"])

    def _runtime_env(self) -> dict[str, str]:
        env = getattr(self, "runtime_env", None)
        if env is None:
            prefix = (self.plan.get("runtime") or {}).get("path_prefix") or []
            if not prefix:
                raise StageFailure("runtime_prefix_missing",
                                   "the release plan has no runtime PATH prefix", "runtime")
            env = environment_from_prefix(prefix)
            self.runtime_env = env
        return env

    def _run_command(self, command: list[str], log_path: Path, phase: str,
                     *, timeout_seconds: int | None = None,
                     env: dict[str, str] | None = None) -> dict[str, Any]:
        if log_path.exists():
            raise StageFailure("stage_replay", f"{phase} log already exists", phase,
                               log=str(log_path))
        dispatch = self._phase_dispatch(phase, command)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        if self.command_runner is not None:
            result = self.command_runner(command, log_path, phase)
            if result is None:
                result = {"exit": 0, "seconds": round(time.monotonic() - started, 6)}
            self.calls.append(phase)
            if result.get("timed_out"):
                raise StageFailure("stage_timeout", f"{phase} timed out", phase,
                                   **result)
            if result.get("exit") != 0:
                raise StageFailure("stage_failed", f"{phase} exited {result.get('exit')}",
                                   phase, **result)
            return {"phase": phase, "command": command, **result, "log": str(log_path)}
        outer = timeout_seconds or dispatch["outer_timeout_seconds"]
        try:
            command_env = env or self._runtime_env()
        except ReleaseRefusal as exc:
            raise StageFailure(exc.code, exc.reason, phase, **exc.details) from exc
        receipt = win_job.run_bounded(
            command, log_path, outer, cwd=self.root,
            env=command_env,
            grace_seconds=int(dispatch["grace_seconds"]))
        self.calls.append(phase)
        if receipt.get("refused"):
            raise StageFailure(
                str(receipt.get("refusal_code") or "child_launch_refused"),
                f"{phase} refused before owned execution: {receipt.get('error', '')}",
                phase, **receipt)
        if receipt.get("launch_ok") is not True or \
                receipt.get("membership_verified") is not True:
            raise StageFailure(
                "child_ownership_unverified",
                f"{phase} did not prove atomic Job ownership before execution",
                phase, **receipt)
        if receipt.get("timed_out"):
            raise StageFailure(
                "stage_timeout",
                f"{phase} exceeded its outer {outer} s bound; the owned Job tree was terminated",
                phase, outer_timeout_seconds=outer, **receipt)
        if receipt.get("cancelled"):
            raise StageFailure("stage_cancelled", f"{phase} was cancelled", phase, **receipt)
        if receipt.get("exit") != 0:
            raise StageFailure("stage_failed", f"{phase} exited {receipt.get('exit')}",
                               phase, **receipt)
        if receipt.get("owned_zero") is not True or \
                receipt.get("active_processes_after") != 0:
            raise StageFailure("child_tree_not_owned_zero",
                               f"{phase} left an owned descendant or could not prove zero",
                               phase, **receipt)
        receipt["phase"] = phase
        return receipt

    def _read_native_align(self, receipt_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
        if not receipt_path.is_file():
            raise StageFailure("supervisor_receipt_missing",
                               "the native align supervisor receipt is missing", "native_align",
                               path=str(receipt_path))
        document = load_json(receipt_path, "supervisor_receipt_invalid", "supervisor receipt")
        try:
            report = profiles.validate_supervisor_receipt(
                document, profile=self.current_profile, mode="monitor",
                expected_workload="Align",
                expected_arguments=self.plan["native_argv"]["rendered"],
                expected_timeout=int(self.plan["gates"]["supervisor"]["timeout_seconds"]),
                base=self.profile_base,
            )
        except profiles.Refusal as exc:
            raise StageFailure(exc.code, exc.reason, "native_align", **exc.details) from exc
        summary = Path(str(document.get("monitor", {}).get("summary", "")))
        workload_log = summary.parent / "workload.log"
        if not workload_log.is_file():
            raise StageFailure("native_workload_log_missing",
                               "the native align workload log is missing", "native_align",
                               path=str(workload_log))
        workload = load_json(workload_log, "native_workload_invalid", "native align JSON")
        found = workload.get("images_found")
        used = workload.get("images_used")
        registered = workload.get("images_registered")
        if found != self.frame_count or used != self.frame_count:
            raise StageFailure(
                "native_frame_count",
                "the native align worker did not read exactly the sealed frame count",
                "native_align", images_found=found, images_used=used,
                expected=self.frame_count,
            )
        qualification = workload.get("camera_qualification") or {}
        if qualification.get("enabled") is not True or qualification.get("pass") is not True or \
                qualification.get("abstain") is not False:
            raise StageFailure(
                "native_argv_guard_failed",
                "the actual native align guard did not pass",
                "native_align", camera_qualification=qualification,
            )
        return report, {
            "receipt": str(receipt_path),
            "receipt_sha256": sha256_file(receipt_path),
            "workload_log": str(workload_log),
            "workload_log_sha256": sha256_file(workload_log),
            "images_found": found,
            "images_used": used,
            "images_registered": registered,
            "camera_qualification": qualification,
            "supervisor": report,
        }

    def _validate_camera(self, report_path: Path, arm: dict[str, Any],
                         align_dir: Path, resolved: workflow.ResolvedSpec,
                         reference: dict[str, Any]) -> dict[str, Any]:
        try:
            return workflow.validate_camera_report(report_path, arm, align_dir, resolved,
                                                   reference, self.lock)
        except workflow.Refusal as exc:
            raise StageFailure(exc.code, exc.reason, f"camera:{arm['name']}",
                               **exc.details) from exc

    def _validate_cpu_receipt(self, receipt_path: Path, stage: str) -> dict[str, Any]:
        document = load_json(receipt_path, "cpu_receipt_invalid", "CPU stage receipt")
        if document.get("decision") != "complete" or document.get("requested_stage") != stage:
            raise StageFailure("cpu_receipt_invalid", f"the {stage} CPU stage did not complete",
                               stage, receipt=str(receipt_path))
        return document

    def _validate_geometry_only_manifest(self, dense_dir: Path) -> dict[str, Any]:
        manifest_path = dense_dir / "manifest.json"
        if not manifest_path.is_file():
            raise StageFailure("geometry_only_manifest_missing",
                               "the geometry-only dense manifest is missing", "native_dense",
                               path=str(manifest_path))
        try:
            document = load_json(manifest_path, "geometry_only_manifest_invalid",
                                 "geometry-only dense manifest")
        except subset.ReleaseError as exc:
            raise StageFailure(exc.code, exc.reason, "native_dense", **exc.details) from exc
        run = document.get("run") or {}
        configuration = document.get("configuration") or {}
        stages = document.get("stages") or []
        if run.get("ok") is not True:
            raise StageFailure("geometry_only_manifest_failed",
                               "the geometry-only dense run did not complete", "native_dense",
                               run=run)
        if configuration.get("geometry_only") is not True:
            raise StageFailure("geometry_only_manifest_failed",
                               "native dense did not declare a geometry-only run",
                               "native_dense", configuration=configuration)
        by_name = {}
        for stage in stages:
            if isinstance(stage, dict) and isinstance(stage.get("name"), str):
                if stage["name"] in by_name:
                    raise StageFailure("geometry_only_manifest_failed",
                                       f"duplicate {stage['name']} stage record",
                                       "native_dense", stage=stage["name"])
                by_name[stage["name"]] = stage
        forbidden = sorted(set(by_name) & {"atlas", "bake", "export"})
        if forbidden:
            raise StageFailure("geometry_only_manifest_failed",
                               "native dense manifest contains texture/export stages",
                               "native_dense", stages=forbidden)
        for name in ("extract", "audit"):
            stage = by_name.get(name) or {}
            if stage.get("status") != "succeeded":
                raise StageFailure("geometry_only_manifest_failed",
                                   f"the geometry-only {name} stage did not succeed",
                                   "native_dense", stage=name, status=stage.get("status"))
        declared = {}
        for name, expected in (("extract", "mesh.ply"), ("audit", "audit.json")):
            artifacts = (by_name.get(name) or {}).get("artifacts") or []
            names = [item.get("path", "").replace("\\", "/").split("/")[-1]
                     if isinstance(item, dict) else str(item).replace("\\", "/").split("/")[-1]
                     for item in artifacts]
            if expected not in names:
                raise StageFailure("geometry_only_manifest_failed",
                                   f"{name} does not declare {expected}", "native_dense",
                                   artifacts=names)
            declared[name] = names
        for name in ("atlas.json", "texture.amtex", "texture.json", "model.glb",
                     "export.json"):
            if (dense_dir / name).exists():
                raise StageFailure("geometry_only_export_present",
                                   f"native dense wrote {name} before scoring", "native_dense",
                                   path=str(dense_dir / name))
        required = {}
        for name in ("mesh.ply", "audit.json", "baseline.json", "manifest.json"):
            path = dense_dir / name
            if not path.is_file():
                raise StageFailure("geometry_only_artifact_missing",
                                   f"the post-score adopt input is missing: {name}",
                                   "native_dense", path=str(path))
            required[name] = sha256_file(path)
        return {
            "manifest": str(manifest_path),
            "manifest_sha256": required["manifest.json"],
            "geometry_only": True,
            "run_ok": True,
            "producer_artifacts": required,
            "stage_artifacts": declared,
            "stages": {name: by_name.get(name, {}).get("status")
                       for name in ("extract", "audit")},
            "texture_or_export_stages": forbidden,
        }

    def _producer_identity(self, dense_dir: Path, geometry_manifest: dict[str, Any],
                           mesh_vertices: int, mesh_triangles: int) -> dict[str, Any]:
        """Verify the exact native producer baseline/manifest/mesh/audit identity."""
        dense_dir = dense_dir.resolve()
        baseline_path = dense_dir / "baseline.json"
        manifest_path = dense_dir / "manifest.json"
        mesh_path = dense_dir / "mesh.ply"
        audit_path = dense_dir / "audit.json"
        try:
            baseline = load_json(baseline_path, "producer_baseline_invalid",
                                 "producer baseline")
            manifest = load_json(manifest_path, "producer_manifest_invalid",
                                 "producer manifest")
            audit = load_json(audit_path, "producer_audit_invalid", "producer audit")
        except subset.ReleaseError as exc:
            raise StageFailure(exc.code, exc.reason, "native_dense", **exc.details) from exc
        if not isinstance(baseline, dict) or not isinstance(manifest, dict) or \
                not isinstance(audit, dict):
            raise StageFailure("producer_identity_invalid",
                               "the producer evidence is not an object", "native_dense")
        if baseline.get("kind") != "arcmesh_geometry_baseline":
            raise StageFailure("producer_baseline_invalid",
                               "the producer baseline is not a geometry baseline",
                               "native_dense", kind=baseline.get("kind"))
        if baseline.get("schema_version") != 1:
            raise StageFailure("producer_baseline_invalid",
                               "the producer baseline schema_version is not 1",
                               "native_dense", schema_version=baseline.get("schema_version"))
        configuration = baseline.get("configuration") or {}
        comparability = baseline.get("comparability") or {}
        expected_model = (self.run_root / "native" / "align").resolve()
        input_block = self.plan.get("input") or {}
        input_root = Path(str(input_block.get("root") or (self.root / "input"))).resolve()
        images_name = str(input_block.get("images") or "images")
        expected_images = (input_root / images_name).resolve()
        frames = list(self.plan["input"]["frames"])
        checks: dict[str, Any] = {}
        checks["baseline_model"] = Path(str(configuration.get("model", ""))).resolve() == \
            expected_model
        checks["baseline_images"] = Path(str(configuration.get("images", ""))).resolve() == \
            expected_images
        baseline_views = configuration.get("views")
        checks["baseline_config_views"] = isinstance(baseline_views, list) and \
            len(baseline_views) == self.frame_count
        comparison_views = comparability.get("views")
        checks["comparability_views"] = isinstance(comparison_views, list) and \
            len(comparison_views) == self.frame_count
        if checks["comparability_views"]:
            image_root = expected_images
            for index, (name, row) in enumerate(zip(frames, comparison_views)):
                if not isinstance(row, dict) or row.get("id") != index + 1:
                    checks["comparability_views"] = False
                    break
                image_path = image_root / name
                if not image_path.is_file() or row.get("sha256") != sha256_file(image_path):
                    checks["comparability_views"] = False
                    break
        baseline_mesh = baseline.get("mesh") or {}
        baseline_audit = baseline.get("audit") or {}
        actual_mesh_sha = sha256_file(mesh_path)
        actual_mesh_bytes = mesh_path.stat().st_size
        actual_audit_sha = sha256_file(audit_path)
        checks["baseline_mesh_sha"] = baseline_mesh.get("sha256") == actual_mesh_sha
        checks["baseline_mesh_bytes"] = baseline_mesh.get("bytes") == actual_mesh_bytes
        checks["baseline_mesh_vertices"] = baseline_mesh.get("vertices") == mesh_vertices
        checks["baseline_mesh_triangles"] = baseline_mesh.get("triangles") == mesh_triangles
        checks["baseline_audit_vertices"] = baseline_audit.get("vertices") == mesh_vertices
        checks["baseline_audit_triangles"] = baseline_audit.get("triangles") == mesh_triangles
        checks["audit_vertices"] = audit.get("vertices") == mesh_vertices
        checks["audit_triangles"] = audit.get("triangles") == mesh_triangles
        checks["manifest_mesh_declared"] = "mesh.ply" in \
            geometry_manifest.get("stage_artifacts", {}).get("extract", [])
        checks["manifest_audit_declared"] = "audit.json" in \
            geometry_manifest.get("stage_artifacts", {}).get("audit", [])
        producer = geometry_manifest.get("producer_artifacts") or {}
        checks["manifest_sha_recorded"] = producer.get("manifest.json") == sha256_file(
            manifest_path)
        checks["mesh_sha_recorded"] = producer.get("mesh.ply") == actual_mesh_sha
        checks["audit_sha_recorded"] = producer.get("audit.json") == actual_audit_sha
        checks["baseline_sha_recorded"] = producer.get("baseline.json") == sha256_file(
            baseline_path)
        failed = [name for name, ok in checks.items() if not ok]
        if failed:
            raise StageFailure("producer_identity_mismatch",
                               "the native producer artifacts do not match their exact identity",
                               "native_dense", failed=failed, checks=checks)
        return {
            "dense_dir": str(dense_dir),
            "baseline": {"path": str(baseline_path),
                         "sha256": sha256_file(baseline_path),
                         "kind": baseline.get("kind"),
                         "schema_version": baseline.get("schema_version")},
            "manifest": {"path": str(manifest_path),
                         "sha256": sha256_file(manifest_path)},
            "mesh": {"path": str(mesh_path), "sha256": actual_mesh_sha,
                     "bytes": actual_mesh_bytes, "vertices": mesh_vertices,
                     "triangles": mesh_triangles},
            "audit": {"path": str(audit_path), "sha256": actual_audit_sha,
                      "vertices": mesh_vertices, "triangles": mesh_triangles},
            "views": {"count": len(frames), "ids": list(range(1, len(frames) + 1)),
                      "sha256_verified": True},
            "checks": checks,
        }

    def _build_dense_gate(self, name: str, arm: dict[str, Any], dense_dir: Path,
                          dense_command: list[str], arm_results: dict[str, Any],
                          reference: dict[str, Any], resolved: workflow.ResolvedSpec,
                          attempt: dict[str, Any], plan_doc: dict[str, Any]) -> dict[str, Any]:
        document = workflow.dense_gate_document(
            resolved, self.lock, reference, plan_doc, attempt, arm_results, arm,
            dense_dir, dense_command, Path(self.plan["release_spec"]["path"]),
            Path(self.root / "plan" / "release-lock.json"), self.root,
        )
        document["release"] = {
            "release_plan_sha256": self.plan["plan_sha256"],
            "release_lock_sha256": self.lock["lock_sha256"],
            "native_argv": self.plan["native_argv"],
            "surface_gates": self.plan["gates"]["surface"],
        }
        if isinstance(self.plan.get("subset"), dict):
            document["release"]["subset_selection_sha256"] = \
                self.plan["subset"]["selection"]["selection_sha256"]
            document["release"]["subset_assessment_sha256"] = \
                self.plan["subset"]["assessment"]["assessment_sha256"]
        intake = self.plan.get("intake")
        if isinstance(intake, dict):
            document["release"]["intake_sha256"] = intake.get("intake_sha256")
            document["release"]["intake_frame_count"] = intake.get("frame_count")
        document["supervisor"] = {
            "align": self.align_supervisor,
            "native_align": self.native_align_evidence,
            "dense": None,
        }
        document["gate_sha256"] = sha256_text(canonical_json(
            {key: value for key, value in document.items() if key != "gate_sha256"}))
        path = self.run_root / "gates" / f"{name}-dense-gate.json"
        workflow.write_exclusive_json(path, document)
        return document

    def _validate_native_dense_gate(self, path: Path, attempt: dict[str, Any],
                                    arm_results: dict[str, Any]) -> dict[str, Any]:
        document = load_json(path, "dense_gate_invalid", "native dense gate")
        if document.get("schema") != SCHEMA_DENSE_GATE or document.get("decision") != "pass":
            raise StageFailure("native_dense_gate_refused", "native dense gate did not pass",
                               "native_dense")
        verify_seal(document, "gate_sha256", "native_dense_gate_tampered")
        release = document.get("release") or {}
        if release.get("release_plan_sha256") != self.plan["plan_sha256"] or \
                release.get("release_lock_sha256") != self.lock["lock_sha256"]:
            raise StageFailure("native_dense_gate_mismatch",
                               "native dense gate does not bind plan/lock", "native_dense")
        if release.get("native_argv", {}).get("guard_present") is not True:
            raise StageFailure("native_argv_guard_missing",
                               "native dense gate lacks the actual argv guard", "native_dense")
        supervisor = document.get("supervisor") or {}
        align = supervisor.get("align") or {}
        native_align = supervisor.get("native_align") or {}
        qualification = native_align.get("camera_qualification") or {}
        if align.get("owned_zero") is not True or align.get("lease_released") is not True or \
                align.get("assigned_before_resume") is not True:
            raise StageFailure("supervisor_owned_nonzero",
                               "native dense gate lacks a zero/lease-released align receipt",
                               "native_dense", align=align)
        if qualification.get("enabled") is not True or \
                qualification.get("pass") is not True or \
                qualification.get("abstain") is not False:
            raise StageFailure("native_argv_guard_failed",
                               "native dense gate lacks a passing actual-argv camera guard",
                               "native_dense", camera_qualification=qualification)
        target = document.get("target") or {}
        if target.get("arm") != "native" or \
                target.get("dense") != str((self.run_root / "native" / "dense").resolve()):
            raise StageFailure("native_dense_gate_mismatch",
                               "native dense gate targets a different output", "native_dense")
        claim = document.get("claim") or {}
        if claim.get("attempt_id") != attempt.get("attempt_id") or \
                claim.get("record_sha256") != attempt.get("record_sha256"):
            raise StageFailure("native_dense_gate_mismatch",
                               "native dense gate names a different claim", "native_dense")
        arms = document.get("arms") or []
        if len(arms) != 2:
            raise StageFailure("native_dense_gate_mismatch",
                               "native dense gate does not bind both arms", "native_dense")
        for row in arms:
            metrics = (row.get("camera") or {}).get("metrics") or {}
            if metrics.get("registered_images") != self.frame_count or \
                    metrics.get("reference_images") != self.frame_count:
                raise StageFailure("native_dense_gate_camera_failed",
                                   "native dense gate camera metrics are incomplete",
                                   "native_dense", arm=row.get("name"))
        return document

    def _run_post_score(self, attempt: dict[str, Any], geometry_manifest: dict[str, Any],
                        mesh_vertices: int, mesh_triangles: int) -> dict[str, Any]:
        """Run CPU Preserve/Blender only after the surface gate, with exact provenance."""
        handoff = self.plan["post_score_handoff"]
        dense_dir = (self.run_root / "native" / "dense").resolve()
        preserve_dir = (self.run_root / "preserve").resolve()
        if preserve_dir.exists():
            raise StageFailure("post_score_replay",
                               "the post-score Preserve directory already exists",
                               "preserve", path=str(preserve_dir))
        # Re-verify the producer immediately before the CPU adopt, not only after dense.
        producer = self._producer_identity(
            dense_dir, geometry_manifest, mesh_vertices, mesh_triangles)
        producer_again = self._producer_identity(
            dense_dir, geometry_manifest, mesh_vertices, mesh_triangles)
        if producer_again != producer:
            raise StageFailure("producer_identity_changed",
                               "the native producer evidence changed before the CPU adopt",
                               "preserve")
        self._write_state("started", "preserve", attempt)
        preserve = self._run_command(
            list(handoff["preserve_command"]), self.run_root / "logs" / "preserve.log",
            "preserve")
        preserve_manifest_path = preserve_dir / "manifest.json"
        if not preserve_manifest_path.is_file():
            raise StageFailure("cpu_preserve_failed",
                               "CPU Preserve wrote no manifest", "preserve",
                               path=str(preserve_manifest_path))
        try:
            preserve_manifest = load_json(preserve_manifest_path, "cpu_preserve_invalid",
                                          "Preserve manifest")
        except subset.ReleaseError as exc:
            raise StageFailure(exc.code, exc.reason, "preserve", **exc.details) from exc
        stages = preserve_manifest.get("stages") or []
        if preserve_manifest.get("run", {}).get("ok") is not True:
            raise StageFailure("cpu_preserve_failed",
                               "CPU Preserve did not record a completed run", "preserve")
        unfinished = [stage.get("name") for stage in stages
                      if isinstance(stage, dict) and
                      stage.get("status") not in ("succeeded", "skipped")]
        if unfinished:
            raise StageFailure("cpu_preserve_failed",
                               "a CPU Preserve stage did not finish", "preserve",
                               stages=unfinished)
        adopt = [stage for stage in stages
                 if isinstance(stage, dict) and stage.get("name") == "adopt-geometry"]
        if len(adopt) != 1 or adopt[0].get("status") != "succeeded":
            raise StageFailure("cpu_preserve_failed",
                               "CPU Preserve did not complete exactly one adopt-geometry stage",
                               "preserve", adopt=adopt)
        preserve_mesh = preserve_dir / "mesh.ply"
        if not preserve_mesh.is_file() or \
                sha256_file(preserve_mesh) != producer["mesh"]["sha256"]:
            raise StageFailure("cpu_preserve_geometry_changed",
                               "CPU Preserve did not copy the exact verified native mesh",
                               "preserve", path=str(preserve_mesh))
        for name in ("model.glb", "export.json", "atlas.json", "audit.json",
                     "geometry_source.json"):
            if not (preserve_dir / name).is_file():
                raise StageFailure("cpu_preserve_failed",
                                   f"CPU Preserve output is missing {name}", "preserve",
                                   path=str(preserve_dir / name))
        try:
            geometry_source = load_json(preserve_dir / "geometry_source.json",
                                        "cpu_preserve_invalid", "geometry source")
        except subset.ReleaseError as exc:
            raise StageFailure(exc.code, exc.reason, "preserve", **exc.details) from exc
        source_mesh = (geometry_source.get("mesh") or {}) if isinstance(
            geometry_source, dict) else {}
        checks = {
            "source_run": Path(str(geometry_source.get("source_run", ""))).resolve() ==
            dense_dir,
            "baseline": Path(str(geometry_source.get("baseline", ""))).resolve() ==
            Path(producer["baseline"]["path"]).resolve(),
            "baseline_sha256": geometry_source.get("baseline_sha256") ==
            producer["baseline"]["sha256"],
            "source_manifest_sha256": geometry_source.get("source_manifest_sha256") ==
            producer["manifest"]["sha256"],
            "audit_sha256": geometry_source.get("audit_sha256") == producer["audit"]["sha256"],
            "mesh_sha256": source_mesh.get("sha256") == producer["mesh"]["sha256"],
            "mesh_bytes": source_mesh.get("bytes") == producer["mesh"]["bytes"],
            "mesh_vertices": source_mesh.get("vertices") == producer["mesh"]["vertices"],
            "mesh_triangles": source_mesh.get("triangles") == producer["mesh"]["triangles"],
        }
        failed = [name for name, ok in checks.items() if not ok]
        if failed:
            raise StageFailure("cpu_preserve_geometry_changed",
                               "CPU Preserve geometry_source does not bind the exact producer",
                               "preserve", failed=failed, checks=checks)
        # The native producer is read-only; the CPU adopt never changes it.
        producer_after = self._producer_identity(
            dense_dir, geometry_manifest, mesh_vertices, mesh_triangles)
        if producer_after != producer:
            raise StageFailure("producer_identity_changed",
                               "the native producer evidence changed during the CPU adopt",
                               "preserve")
        glb = preserve_dir / "model.glb"
        self._write_state("started", "blender", attempt)
        blender = self._run_command(
            list(handoff["blender_command"]),
            self.run_root / "logs" / "blender.log", "blender")
        report_path = preserve_dir / "blender-report.json"
        if not report_path.is_file():
            raise StageFailure("blender_validation_failed",
                               "Blender wrote no validation report", "blender",
                               path=str(report_path))
        try:
            report = load_json(report_path, "blender_report_invalid", "Blender report")
        except subset.ReleaseError as exc:
            raise StageFailure(exc.code, exc.reason, "blender", **exc.details) from exc
        report_checks = report.get("checks") or {}
        required_checks = ("imported", "triangle_mesh", "uv_present", "uv_in_unit_square",
                           "has_material", "has_base_color_texture", "texture_srgb")
        bad = [name for name in required_checks if report_checks.get(name) is not True]
        if bad or report.get("passed") is not True:
            raise StageFailure("blender_validation_failed",
                               "the Blender GLB validation did not pass", "blender",
                               failed=bad, passed=report.get("passed"))
        if int(report.get("vertices", 0)) <= 0 or \
                int(report.get("triangles", 0)) <= 0:
            raise StageFailure("blender_validation_failed",
                               "Blender imported no geometry", "blender",
                               vertices=report.get("vertices"),
                               triangles=report.get("triangles"))
        if int(report.get("triangles", 0)) != mesh_triangles:
            raise StageFailure("blender_validation_failed",
                               "Blender import triangle count does not match the producer mesh",
                               "blender", expected=mesh_triangles,
                               actual=report.get("triangles"))
        if not report.get("materials") or not report.get("images"):
            raise StageFailure("blender_validation_failed",
                               "Blender imported no material or texture", "blender")
        return {
            "decision": "complete",
            "executed_after_surface_gate": True,
            "producer_identity": producer,
            "preserve": {
                "command": handoff["preserve_command"],
                "run": preserve,
                "path": str(preserve_dir),
                "tree_sha256": tree_digest(preserve_dir),
                "manifest_sha256": sha256_file(preserve_manifest_path),
                "mesh_sha256": sha256_file(preserve_mesh),
                "glb_sha256": sha256_file(glb),
                "geometry_source": geometry_source,
                "geometry_source_sha256": sha256_file(
                    preserve_dir / "geometry_source.json"),
            },
            "blender": {
                "command": handoff["blender_command"],
                "run": blender,
                "report_path": str(report_path),
                "report_sha256": sha256_file(report_path),
                "report": report,
            },
            "producer_unchanged": True,
            "created_utc": utc_now(),
        }

    def _consume_native_gate(self, gate_path: Path) -> None:
        marker = Path(str(gate_path) + ".consumed")
        try:
            descriptor = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError as exc:
            raise StageFailure("dense_gate_replayed",
                               "the native dense gate was already consumed", "native_dense") from exc
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(json.dumps({"consumed_utc": utc_now()}) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def _prepare(self) -> dict[str, Any]:
        """Resolve and validate every lazy dispatch input before the claim."""
        plan = self.plan
        profile_path = Path(plan["profile"]["path"])
        self.profile_path = profile_path
        self.current_profile, self.profile_base = _profile_and_base(profile_path)
        runtime_prefix = (plan.get("runtime") or {}).get("path_prefix") or []
        if not runtime_prefix:
            raise ReleaseRefusal("runtime_prefix_missing",
                                 "the release plan has no runtime PATH prefix",
                                 phase="runtime")
        self.runtime_env = environment_from_prefix(runtime_prefix)
        self.resolved = _resolved_spec(Path(plan["release_spec"]["path"]))
        if sha256_file(self.resolved.spec_path) != plan["release_spec"]["sha256"]:
            raise ReleaseRefusal("release_spec_changed",
                                 "the release spec changed after the plan was sealed",
                                 phase="spec", path=str(self.resolved.spec_path))
        self.reference = _workflow_call(workflow.load_reference, self.resolved)
        _workflow_call(workflow.validate_input_frames, self.resolved, self.reference)
        self.dispatch = validate_dispatch_contract(
            plan, self.current_profile, self.resolved, root=self.root,
            run_root=self.run_root)
        return self.dispatch

    def execute(self, *, enabled: bool, enablement_path: Path) -> dict[str, Any]:
        if not enabled:
            raise ReleaseRefusal("real_execution_disabled",
                                 "execute requires --enable-real-execution", phase="run")
        enablement = _load_sealed(enablement_path, "enablement_invalid", "release enablement",
                                  "enablement_sha256")
        if enablement.get("enabled") is not True or enablement.get("one_shot") is not True:
            raise ReleaseRefusal("enablement_invalid", "the release is not enabled for one shot",
                                 phase="enablement")
        if enablement.get("release_plan_sha256") != self.plan["plan_sha256"] or \
                enablement.get("release_lock_sha256") != self.lock["lock_sha256"] or \
                enablement.get("release_gate_sha256") != self.gate["gate_sha256"]:
            raise ReleaseRefusal("enablement_mismatch",
                                 "the enablement does not bind this plan/lock/gate",
                                 phase="enablement")
        pre = (self.preflight_fn or preflight)(self.root, claim_store=self.claim_store)
        if pre.get("decision") != "pass":
            raise ReleaseRefusal("preflight_failed", "preflight did not pass",
                                 phase="run", failed=pre.get("failed"))
        plan = self.plan
        if self.run_root.exists() and any(self.run_root.iterdir()):
            raise ReleaseRefusal("run_root_not_fresh",
                                 "the release run root is not empty; a real release is one-shot",
                                 phase="run", path=str(self.run_root))
        admission_path = Path(self.lock["admission"]["path"])
        registry_path = Path(self.lock["registry"]["path"])
        canonical = plan["identity"]["canonical"]
        verified = _workflow_call(admission.verify_record, admission_path, registry_path,
                                  expected_dataset=canonical["dataset"],
                                  expected_scene=canonical["scene"], requested_bytes=0)
        if verified["record"]["record_sha256"] != self.lock["admission"]["record_sha256"]:
            raise ReleaseRefusal("admission_changed", "the admission record changed",
                                 phase="claim")
        checker = workflow.check_real_claim_store if self.require_authoritative_store \
            else workflow.check_claim_store
        store = _workflow_call(checker, self.claim_store)
        key = plan["identity"]["claim_key"]
        claim_path = workflow.claim_path(store, key)
        if claim_path.exists():
            raise ReleaseRefusal("attempt_already_claimed",
                                 "this canonical identity already has an attempt claim",
                                 phase="claim", path=str(claim_path))
        # Resolve and validate every executable phase, limit, runtime and lazy
        # dispatch input before creating the authoritative one-shot claim.
        self._prepare()
        plan_doc = {
            "benchmark_id": plan["release_id"],
            "spec_sha256": sha256_file(Path(plan["release_spec"]["path"])),
            "lock_sha256": self.lock["lock_sha256"],
            "admission_record_sha256": self.lock["admission"]["record_sha256"],
        }
        claim_record, claim_file = _workflow_call(
            workflow.claim_attempt, store, self.plan["identity"]["canonical"],
            plan_doc, self.root, self.claim_mode)
        attempt = workflow.claim_info(claim_record, claim_file)
        write_json(self.root / "attempt-claim.json", claim_record)
        self._write_state("started", "cpu_align", attempt)
        self.run_root.mkdir(parents=True, exist_ok=True)

        resolved = self.resolved
        reference = self.reference
        arm_results: dict[str, Any] = {}
        receipts: dict[str, Any] = {}
        try:
            # 1. CPU comparator align; the claim exists but no child has run yet.
            cpu_align = self._run_command(plan["commands"]["cpu_align"],
                                          self.run_root / "logs" / "cpu-align.log",
                                          "cpu_align")
            cpu_align_run_path = Path(plan["cpu_receipts"]["align_run"])
            cpu_dense_run_path = Path(plan["cpu_receipts"]["dense_run"])
            if cpu_align_run_path == cpu_dense_run_path:
                raise StageFailure("cpu_receipt_collision",
                                   "CPU align and dense share one run receipt", "cpu_align")
            cpu_align_receipt = self._validate_cpu_receipt(
                cpu_align_run_path, "cpu_align")
            cpu_align_executor_sha = sha256_file(cpu_align_run_path)
            cpu_align_receipt_tree = tree_digest(cpu_align_run_path.parent)
            cpu_align_dir = self.run_root / "cpu" / "align"
            cpu_receipt_path = cpu_align_dir / "colmap" / "sparse-txt-1" / "points3D.txt"
            if not cpu_receipt_path.is_file():
                raise StageFailure("align_receipt_missing", "CPU align receipt is missing",
                                   "cpu_align", path=str(cpu_receipt_path))
            arm_results["cpu"] = {
                "align": {
                    "path": str(cpu_align_dir.resolve()),
                    "tree_sha256": tree_digest(cpu_align_dir),
                    "is_receipt_sha256": sha256_file(cpu_receipt_path),
                    "command": cpu_align,
                    "executor_receipt": str(cpu_align_run_path.resolve()),
                    "executor_receipt_sha256": cpu_align_executor_sha,
                    "executor_receipt_dir": str(cpu_align_run_path.parent.resolve()),
                    "executor_receipt_tree_sha256": cpu_align_receipt_tree,
                    "executor": cpu_align_receipt,
                },
            }

            # 2. CPU camera admission immediately after CPU align.  A failing CPU
            #    camera is refused before the native supervisor or any dense phase.
            cpu_arm = next(item for item in resolved.spec["arms"] if item["name"] == "cpu")
            self._write_state("started", "camera_cpu", attempt)
            camera_cpu = self._run_command(plan["commands"]["camera_cpu"],
                                           self.run_root / "logs" / "camera-cpu.log",
                                           "camera_cpu")
            cpu_camera = self._validate_camera(
                self.run_root / "camera_cpu-report.json", cpu_arm, cpu_align_dir, resolved,
                reference)
            arm_results["cpu"]["camera"] = cpu_camera
            if cpu_camera["metrics"]["registered_images"] != self.frame_count:
                raise StageFailure(
                    "camera_admission_failed",
                    "the CPU arm did not register exactly the sealed frame count; "
                    "refused before the native workload",
                    "camera_pre_dense", cpu=cpu_camera["metrics"], native=None)

            # 3. Native A770 align through the verified supervisor.
            native_align = self._run_command(plan["commands"]["native_align"],
                                             self.run_root / "logs" / "native-align.log",
                                             "native_align")
            native_receipt = self._native_receipt_path()
            if native_receipt is None:
                raise StageFailure("supervisor_receipt_missing",
                                   "the plan has no native align receipt path", "native_align")
            self.align_supervisor, native_align_evidence = self._read_native_align(native_receipt)
            self.native_align_evidence = native_align_evidence
            native_align_dir = self.run_root / "native" / "align"
            native_receipt_path = native_align_dir / "points3D.txt"
            if not native_receipt_path.is_file():
                raise StageFailure("align_receipt_missing", "native align receipt is missing",
                                   "native_align", path=str(native_receipt_path))
            arm_results["native"] = {
                "align": {
                    "path": str(native_align_dir.resolve()),
                    "tree_sha256": tree_digest(native_align_dir),
                    "is_receipt_sha256": sha256_file(native_receipt_path),
                    "command": native_align,
                    "supervisor": native_align_evidence,
                },
            }

            # 4. Native camera report.  Dense cannot start before it passes.
            self._write_state("started", "camera_native", attempt)
            camera_native = self._run_command(plan["commands"]["camera_native"],
                                              self.run_root / "logs" / "camera-native.log",
                                              "camera_native")
            native_arm = next(item for item in resolved.spec["arms"] if item["name"] == "native")
            native_camera = self._validate_camera(
                self.run_root / "camera_native-report.json", native_arm, native_align_dir,
                resolved, reference)
            arm_results["native"]["camera"] = native_camera
            if native_camera["metrics"]["registered_images"] != self.frame_count:
                raise StageFailure("camera_admission_failed",
                                   "the native arm did not register exactly the sealed "
                                   "frame count",
                                   "camera_pre_dense",
                                   cpu=cpu_camera["metrics"],
                                   native=native_camera["metrics"])

            # 5. Pre-dense revalidation: both cameras, guard, supervisor, claim, trees.
            self._write_state("started", "dense_gate", attempt)
            cpu_gate = self._build_dense_gate(
                "cpu", cpu_arm, self.run_root / "cpu" / "dense",
                plan["commands"]["cpu_dense"], arm_results, reference, resolved, attempt,
                plan_doc)
            native_gate = self._build_dense_gate(
                "native", native_arm, self.run_root / "native" / "dense",
                plan["commands"]["native_dense"], arm_results, reference, resolved, attempt,
                plan_doc)
            self._validate_native_dense_gate(
                self.run_root / "gates" / "native-dense-gate.json", attempt, arm_results)
            try:
                import cpu_stage_executor as cpu_executor
                frames = {"frames": reference["frames"],
                          "frames_sha256": reference["names_sha256"]}
                cpu_executor.validate_dense_gate(
                    self.run_root / "gates" / "cpu-dense-gate.json",
                    self.current_profile, self.profile_path, self.input_root, frames,
                    cpu_align_dir, self.run_root / "cpu" / "dense")
            except Exception as exc:  # noqa: BLE001 - any gate parse/refusal is a stop
                raise StageFailure("dense_gate_invalid", str(exc), "dense_gate") from exc

            # 5. CPU dense consumes its sealed gate.
            self._write_state("started", "cpu_dense", attempt)
            cpu_dense = self._run_command(plan["commands"]["cpu_dense"],
                                          self.run_root / "logs" / "cpu-dense.log",
                                          "cpu_dense")
            cpu_dense_receipt = self._validate_cpu_receipt(
                cpu_dense_run_path, "cpu_dense")
            if sha256_file(cpu_align_run_path) != cpu_align_executor_sha:
                raise StageFailure(
                    "cpu_align_receipt_changed",
                    "the immutable CPU align run receipt changed after dense",
                    "cpu_dense", path=str(cpu_align_run_path),
                    expected=cpu_align_executor_sha,
                    actual=sha256_file(cpu_align_run_path))
            if tree_digest(cpu_align_run_path.parent) != cpu_align_receipt_tree:
                raise StageFailure(
                    "cpu_align_receipt_changed",
                    "the immutable CPU align receipt directory changed after dense",
                    "cpu_dense", path=str(cpu_align_run_path.parent),
                    expected=cpu_align_receipt_tree,
                    actual=tree_digest(cpu_align_run_path.parent))
            cpu_dense_receipt_tree = tree_digest(cpu_dense_run_path.parent)
            if cpu_dense_run_path.parent.resolve() == cpu_align_run_path.parent.resolve():
                raise StageFailure("cpu_receipt_collision",
                                   "CPU align and dense receipts share one directory",
                                   "cpu_dense")
            cpu_mesh = self.run_root / "cpu" / "dense" / "mesh.ply"
            if not cpu_mesh.is_file():
                raise StageFailure("dense_artifact_missing", "CPU dense mesh is missing",
                                   "cpu_dense", path=str(cpu_mesh))
            surface_score.load_mesh(cpu_mesh, "CPU dense")
            arm_results["cpu"]["dense"] = {
                "path": str((self.run_root / "cpu" / "dense").resolve()),
                "tree_sha256": tree_digest(self.run_root / "cpu" / "dense"),
                "artifact_sha256": sha256_file(cpu_mesh),
                "command": cpu_dense,
                "executor": cpu_dense_receipt,
                "executor_receipt": str(cpu_dense_run_path.resolve()),
                "executor_receipt_sha256": sha256_file(cpu_dense_run_path),
                "executor_receipt_dir": str(cpu_dense_run_path.parent.resolve()),
                "executor_receipt_tree_sha256": cpu_dense_receipt_tree,
                "gate": cpu_gate["gate_sha256"],
            }

            # 6. Native dense consumes its sealed gate and the same supervisor contract.
            self._consume_native_gate(self.run_root / "gates" / "native-dense-gate.json")
            self._write_state("started", "native_dense", attempt)
            native_dense = self._run_command(plan["commands"]["native_dense"],
                                             self.run_root / "logs" / "native-dense.log",
                                             "native_dense")
            native_receipt = self._native_dense_receipt_path()
            if native_receipt is None or not native_receipt.is_file():
                raise StageFailure("supervisor_receipt_missing",
                                   "native dense supervisor receipt is missing", "native_dense")
            try:
                dense_report = profiles.validate_supervisor_receipt(
                    load_json(native_receipt, "supervisor_receipt_invalid",
                              "native dense receipt"),
                    profile=self.current_profile, mode="monitor",
                    expected_workload="Reconstruct",
                    expected_arguments=self.plan["native_dense_argv"]["rendered"],
                    expected_timeout=int(self.plan["gates"]["supervisor"]["timeout_seconds"]),
                    base=self.profile_base,
                )
            except profiles.Refusal as exc:
                raise StageFailure(exc.code, exc.reason, "native_dense", **exc.details) from exc
            native_mesh = self.run_root / "native" / "dense" / "mesh.ply"
            if not native_mesh.is_file():
                raise StageFailure("dense_artifact_missing", "native dense mesh is missing",
                                   "native_dense", path=str(native_mesh))
            native_vertices, native_triangles = surface_score.load_mesh(
                native_mesh, "native dense")
            geometry_manifest = self._validate_geometry_only_manifest(
                self.run_root / "native" / "dense")
            producer_identity = self._producer_identity(
                self.run_root / "native" / "dense", geometry_manifest,
                len(native_vertices), len(native_triangles))
            arm_results["native"]["dense"] = {
                "path": str((self.run_root / "native" / "dense").resolve()),
                "tree_sha256": tree_digest(self.run_root / "native" / "dense"),
                "artifact_sha256": sha256_file(native_mesh),
                "artifact_vertices": len(native_vertices),
                "artifact_triangles": len(native_triangles),
                "command": native_dense,
                "supervisor": dense_report,
                "geometry_only_manifest": geometry_manifest,
                "producer_identity": producer_identity,
                "gate": native_gate["gate_sha256"],
            }

            # 7. Independent full-truth comparison; the frozen native gates are re-applied.
            self._write_state("started", "comparison", attempt)
            comparison = self._run_command(plan["commands"]["comparison"],
                                           self.run_root / "logs" / "comparison.log",
                                           "comparison")
            comparison_path = self.run_root / "comparison.json"
            if not comparison_path.is_file():
                raise StageFailure("comparison_missing", "comparison result is missing",
                                   "comparison")
            comparison_document = load_json(comparison_path, "comparison_invalid",
                                            "comparison result")
            _workflow_call(workflow.validate_comparison, comparison_path, resolved, reference)
            arms = {row["name"]: row for row in comparison_document.get("arms", [])
                    if isinstance(row, dict)}
            native_score = (arms.get("native") or {}).get("surface_score")
            cpu_score = (arms.get("cpu") or {}).get("surface_score")
            gate_tau = float(self.surface_gates.get("tau_mm", 5.0))
            gate_result = surface_score.gate(native_score, cpu_score, {"tau_mm": gate_tau})
            if gate_result.get("decision") != "pass":
                raise StageFailure("surface_gate_failed",
                                   "the independent full-truth surface gate refused the run",
                                   "comparison", gate=gate_result)
            native_metrics = {
                "fscore_at_tau": gate_result["native"]["fscore_at_tau"],
                "recall_at_tau": gate_result["native"]["recall_at_tau"],
                "accuracy_p90_mm": gate_result["native"]["accuracy_p90_mm"],
            }
            recall_min = float(self.surface_gates.get("native_recall_min", 0.95))
            p90_max = float(self.surface_gates.get("native_accuracy_p90_max_mm", 10.0))
            if native_metrics["recall_at_tau"] < recall_min or \
                    native_metrics["accuracy_p90_mm"] > p90_max:
                raise StageFailure("surface_gate_failed",
                                   "the frozen native recall/p90 gates did not pass",
                                   "comparison", metrics=native_metrics)
            receipts["comparison"] = {
                "path": str(comparison_path),
                "sha256": sha256_file(comparison_path),
                "document": comparison_document,
                "reapplied_gate": gate_result,
            }

            # 8. CPU Preserve adopt and Blender validation only after the truth gate.
            post_score = self._run_post_score(
                attempt, geometry_manifest, len(native_vertices), len(native_triangles))
            qualified = {
                "schema": "arcmesh-real-release-qualified-geometry-v1",
                "decision": "qualified",
                "native_mesh": str(native_mesh),
                "native_mesh_sha256": sha256_file(native_mesh),
                "cpu_mesh": str(cpu_mesh),
                "cpu_mesh_sha256": sha256_file(cpu_mesh),
                "native_metrics": native_metrics,
                "cpu_fscore": gate_result["reference"]["fscore_at_tau"],
                "preserve_blender_eligible": True,
                "geometry_only_manifest": geometry_manifest,
                "producer_identity": producer_identity,
                "preserve_adopt_inputs": {
                    "producer_run": str((self.run_root / "native" / "dense").resolve()),
                    "producer_artifacts": geometry_manifest["producer_artifacts"],
                    "preserve_command": plan["post_score_handoff"]["preserve_command"],
                },
                "post_score_handoff": plan["post_score_handoff"],
                "post_score": post_score,
                "executed_post_score": True,
                "created_utc": utc_now(),
            }
            qualified = seal(qualified, "qualified_sha256")
            write_json(self.run_root / "qualified.json", qualified)
            result = {
                "schema": self.result_schema,
                "decision": "complete",
                "release_id": plan["release_id"],
                "release_plan_sha256": plan["plan_sha256"],
                "release_lock_sha256": self.lock["lock_sha256"],
                "enablement_sha256": enablement["enablement_sha256"],
                "attempt": attempt,
                "stages": {"cpu_align": cpu_align, "camera_cpu": camera_cpu,
                           "native_align": native_align, "camera_native": camera_native,
                           "cpu_dense": cpu_dense, "native_dense": native_dense,
                           "comparison": comparison, "preserve": post_score["preserve"],
                           "blender": post_score["blender"]},
                "arm_results": arm_results,
                "cpu_receipts": plan["cpu_receipts"],
                "post_score": post_score,
                "runtime": {"path_prefix": plan["runtime"]["path_prefix"],
                            "dependency_sha256": (plan["runtime"].get(
                                "dependency_identity") or {}).get("runtime_sha256"),
                            "native_cli_help_sha256": (plan["runtime"].get(
                                "native_cli_help") or {}).get("native_cli_help_sha256")},
                "timeouts": plan["timeouts"],
                "comparison": receipts["comparison"],
                "qualified": qualified,
                "real_execution_enabled": self.result_real_execution_enabled,
                "gpu_workloads": self.gpu_workloads,
                "created_utc": utc_now(),
            }
            result = seal(result, "result_sha256")
            write_json(self.run_root / "result.json", result)
            self._write_state("completed", "complete", attempt, terminal=True)
            return result
        except ReleaseRefusal as exc:
            self._write_refusal(exc, attempt)
            raise
        except StageFailure as exc:
            self._write_failure(exc, attempt)
            raise
        except KeyboardInterrupt as exc:
            job_result = getattr(exc, "win_job_result", {}) or {}
            failure = StageFailure(
                "stage_interrupted",
                "the release run was interrupted; the owned child tree was cleaned up",
                "run", no_orphan=job_result)
            self._write_failure(failure, attempt)
            raise
        except workflow.Refusal as exc:
            converted = ReleaseRefusal(exc.code, exc.reason, phase=exc.phase, **exc.details)
            self._write_refusal(converted, attempt)
            raise converted from exc
        except Exception as exc:  # noqa: BLE001 - preserve an unexpected failure
            failure = StageFailure("unexpected_failure", str(exc), "run")
            self._write_failure(failure, attempt)
            raise failure from exc

    def _native_receipt_path(self) -> Path | None:
        path = self.plan["commands"]["native_align"]
        for index, item in enumerate(path[:-1]):
            if item == "--receipt":
                return Path(path[index + 1])
        return None

    def _native_dense_receipt_path(self) -> Path | None:
        path = self.plan["commands"]["native_dense"]
        for index, item in enumerate(path[:-1]):
            if item == "--receipt":
                return Path(path[index + 1])
        return None

    def _write_state(self, status: str, phase: str, attempt: dict[str, Any], *,
                     terminal: bool = False,
                     failure: dict[str, Any] | None = None,
                     refusal: dict[str, Any] | None = None) -> None:
        document = {
            "schema": SCHEMA_RUN_STATE,
            "status": status,
            "phase": phase,
            "terminal": bool(terminal),
            "release_plan_sha256": self.plan["plan_sha256"],
            "release_lock_sha256": self.lock["lock_sha256"],
            "attempt": attempt,
            "updated_utc": utc_now(),
        }
        if failure is not None:
            document["failure"] = failure
        if refusal is not None:
            document["refusal"] = refusal
        document = seal(document, "state_sha256")
        write_json(self.run_root / "run_state.json", document)

    def _write_refusal(self, exc: ReleaseRefusal, attempt: dict[str, Any]) -> None:
        document = {
            "schema": SCHEMA_REFUSAL,
            "decision": "refuse",
            "code": exc.code,
            "reason": exc.reason,
            "phase": getattr(exc, "phase", "run"),
            "details": exc.details,
            "release_plan_sha256": self.plan["plan_sha256"],
            "release_lock_sha256": self.lock["lock_sha256"],
            "attempt": attempt,
            "created_utc": utc_now(),
        }
        document = seal(document, "refusal_sha256")
        write_json(self.run_root / "refusal.json", document)
        self._write_state(
            "refused", getattr(exc, "phase", "run"), attempt, terminal=True,
            refusal={"code": exc.code, "reason": exc.reason,
                     "refusal_sha256": document["refusal_sha256"]})

    def _write_failure(self, exc: StageFailure, attempt: dict[str, Any]) -> None:
        document = {
            "schema": SCHEMA_FAILURE,
            "decision": "fail",
            "code": exc.code,
            "reason": exc.reason,
            "phase": exc.phase,
            "details": exc.details,
            "release_plan_sha256": self.plan["plan_sha256"],
            "release_lock_sha256": self.lock["lock_sha256"],
            "attempt": attempt,
            "created_utc": utc_now(),
        }
        document = seal(document, "failure_sha256")
        write_json(self.run_root / "failure.json", document)
        self._write_state(
            "failed", exc.phase, attempt, terminal=True,
            failure={"code": exc.code, "reason": exc.reason,
                     "failure_sha256": document["failure_sha256"]})


def verify(root: Path, claim_store: Path = DEFAULT_CLAIM_STORE) -> dict[str, Any]:
    root = root.resolve()
    plan, lock, gate = _load_plan(root)
    checks: list[dict[str, Any]] = []
    run_root = root / "run"
    result_path = run_root / "result.json"
    if not result_path.is_file():
        pre = _load_sealed(root / "plan" / "preflight.json", "preflight_invalid",
                           "preflight", "preflight_sha256")
        dry = _load_sealed(root / "plan" / "dry-run.json", "dry_run_invalid",
                           "dry run", "dry_run_sha256")
        return {
            "schema": "arcmesh-real-release-verify-v1",
            "verified": True,
            "status": "prepared_disabled",
            "plan_sha256": plan["plan_sha256"],
            "lock_sha256": lock["lock_sha256"],
            "gate_sha256": gate["gate_sha256"],
            "preflight_sha256": pre["preflight_sha256"],
            "dry_run_sha256": dry["dry_run_sha256"],
            "claims_created": 0,
            "created_utc": utc_now(),
        }
    result = _load_sealed(result_path, "result_invalid", "run result", "result_sha256")
    checks.append({"name": "result_plan", "ok": result.get("release_plan_sha256") ==
                   plan["plan_sha256"]})
    checks.append({"name": "result_lock", "ok": result.get("release_lock_sha256") ==
                   lock["lock_sha256"]})
    attempt = result.get("attempt") or {}
    claim_path = Path(attempt.get("path", ""))
    checks.append({"name": "attempt_file", "ok": claim_path.is_file() and
                   sha256_file(claim_path) == attempt.get("file_sha256")})
    for name, arm in (result.get("arm_results") or {}).items():
        align = arm.get("align") or {}
        checks.append({"name": f"align_tree:{name}",
                       "ok": Path(align.get("path", "")).is_dir() and
                       tree_digest(Path(align.get("path"))) == align.get("tree_sha256")})
        if align.get("executor_receipt"):
            checks.append({"name": f"align_executor:{name}",
                           "ok": sha256_file(Path(align["executor_receipt"])) ==
                           align.get("executor_receipt_sha256")})
            checks.append({"name": f"align_receipt_tree:{name}",
                           "ok": tree_digest(Path(align["executor_receipt"]).parent) ==
                           align.get("executor_receipt_tree_sha256")})
        dense = arm.get("dense") or {}
        checks.append({"name": f"dense_tree:{name}",
                       "ok": Path(dense.get("path", "")).is_dir() and
                       tree_digest(Path(dense.get("path"))) == dense.get("tree_sha256")})
        if dense.get("executor_receipt"):
            checks.append({"name": f"dense_executor:{name}",
                           "ok": sha256_file(Path(dense["executor_receipt"])) ==
                           dense.get("executor_receipt_sha256")})
            checks.append({"name": f"dense_receipt_tree:{name}",
                           "ok": tree_digest(Path(dense["executor_receipt"]).parent) ==
                           dense.get("executor_receipt_tree_sha256")})
        mesh = Path(dense.get("path", "")) / "mesh.ply"
        checks.append({"name": f"dense_mesh:{name}", "ok": mesh.is_file() and
                       sha256_file(mesh) == dense.get("artifact_sha256")})
        producer = dense.get("producer_identity") or {}
        if producer:
            baseline = producer.get("baseline") or {}
            checks.append({"name": f"producer_baseline:{name}",
                           "ok": Path(baseline.get("path", "")).is_file() and
                           sha256_file(Path(baseline["path"])) ==
                           baseline.get("sha256")})
        camera = arm.get("camera") or {}
        checks.append({"name": f"camera_report:{name}",
                       "ok": Path(camera.get("report", "")).is_file() and
                       sha256_file(Path(camera.get("report"))) ==
                       camera.get("report_sha256")})
    comparison = result.get("comparison") or {}
    checks.append({"name": "comparison", "ok": Path(comparison.get("path", "")).is_file() and
                   sha256_file(Path(comparison.get("path"))) == comparison.get("sha256")})
    qualified = run_root / "qualified.json"
    checks.append({"name": "qualified", "ok": qualified.is_file()})
    post_score = result.get("post_score") or {}
    if post_score:
        preserve = post_score.get("preserve") or {}
        checks.append({"name": "post_score_after_surface_gate",
                       "ok": post_score.get("executed_after_surface_gate") is True})
        checks.append({"name": "preserve_tree",
                       "ok": Path(preserve.get("path", "")).is_dir() and
                       tree_digest(Path(preserve.get("path"))) ==
                       preserve.get("tree_sha256")})
        checks.append({"name": "preserve_mesh",
                       "ok": Path(preserve.get("path", "")).is_dir() and
                       (Path(preserve["path"]) / "mesh.ply").is_file() and
                       sha256_file(Path(preserve["path"]) / "mesh.ply") ==
                       preserve.get("mesh_sha256")})
        checks.append({"name": "preserve_glb",
                       "ok": Path(preserve.get("path", "")).is_dir() and
                       (Path(preserve["path"]) / "model.glb").is_file() and
                       sha256_file(Path(preserve["path"]) / "model.glb") ==
                       preserve.get("glb_sha256")})
        blender = post_score.get("blender") or {}
        checks.append({"name": "blender_report",
                       "ok": Path(blender.get("report_path", "")).is_file() and
                       sha256_file(Path(blender["report_path"])) ==
                       blender.get("report_sha256")})
    return {
        "schema": "arcmesh-real-release-verify-v1",
        "verified": all(item["ok"] for item in checks),
        "status": "completed",
        "plan_sha256": plan["plan_sha256"],
        "lock_sha256": lock["lock_sha256"],
        "gate_sha256": gate["gate_sha256"],
        "result_sha256": result["result_sha256"],
        "checks": checks,
        "failed": [item["name"] for item in checks if not item["ok"]],
        "created_utc": utc_now(),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(target: argparse.ArgumentParser) -> None:
        target.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
        target.add_argument("--claim-store", type=Path, default=DEFAULT_CLAIM_STORE)

    prep = sub.add_parser("prepare", help="verify, seal, assess, stage and plan; never execute")
    prep.add_argument("--root", type=Path, required=True)
    prep.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    prep.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    prep.add_argument("--w6-root", type=Path, default=DEFAULT_W6)
    common(prep)

    dry = sub.add_parser("dry-run", help="run every non-child preflight check and render argv")
    dry.add_argument("--root", type=Path, required=True)
    common(dry)

    enable_parser = sub.add_parser("enable", help="parent-owned one-shot enablement; no claim")
    enable_parser.add_argument("--root", type=Path, required=True)
    enable_parser.add_argument("--enable-real-execution", action="store_true")
    common(enable_parser)

    run_parser = sub.add_parser("run", help="execute the sealed one-shot real path")
    run_parser.add_argument("--root", type=Path, required=True)
    run_parser.add_argument("--enable-real-execution", action="store_true")
    run_parser.add_argument("--enablement", type=Path, required=True)
    common(run_parser)

    verify_parser = sub.add_parser("verify", help="rehash a prepared or completed release")
    verify_parser.add_argument("--root", type=Path, required=True)
    common(verify_parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            result = prepare(args.root, args.source, args.profile, args.w6_root,
                             args.registry, args.claim_store)
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0
        if args.command == "dry-run":
            result = dry_run(args.root, args.registry, args.claim_store)
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0
        if args.command == "enable":
            result = enable(args.root, enabled=args.enable_real_execution,
                            registry_path=args.registry, claim_store=args.claim_store)
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0
        if args.command == "run":
            runner = ReleaseRunner(args.root, claim_store=args.claim_store)
            result = runner.execute(enabled=args.enable_real_execution,
                                    enablement_path=args.enablement)
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0
        if args.command == "verify":
            result = verify(args.root, args.claim_store)
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0 if result.get("verified") else 1
    except (ReleaseRefusal, subset.ReleaseError) as exc:
        print(json.dumps({"decision": "refuse", "code": exc.code, "reason": exc.reason,
                          "phase": getattr(exc, "phase", "preflight"),
                          "details": exc.details}, indent=2, sort_keys=True))
        return 2
    except StageFailure as exc:
        print(json.dumps({"decision": "fail", "code": exc.code, "reason": exc.reason,
                          "phase": exc.phase, "details": exc.details},
                         indent=2, sort_keys=True))
        return 1
    parser.error("unknown command")
    return 2


if __name__ == "__main__":
    sys.exit(main())
