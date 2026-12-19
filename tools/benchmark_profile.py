#!/usr/bin/env python3
"""Closed fixed-stage profile adapter for the benchmark workflow.

A profile is data: approved pinned tools plus fixed CPU, native-supervised,
camera and comparison commands.  The adapter derives a plan (and, for an inert
synthetic profile, a benchmark_workflow spec) from structured inputs.  It never
executes a real child and never claims an attempt.  A real profile is plan-only;
the current workflow remains CPU/synthetic-only and real execution disabled.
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
from pathlib import Path
from typing import Any

from dataset_admission import (
    DEFAULT_REGISTRY,
    Refusal as AdmissionRefusal,
    check as admission_check,
    verify_record,
)

SCHEMA_PROFILE = "arcmesh-benchmark-fixed-profile-v1"
SCHEMA_PLAN = "arcmesh-benchmark-fixed-plan-v1"
SCHEMA_RECEIPT = "arcmesh-monitored-a770-v1"
SCHEMA_RECEIPT_RECONSTRUCTED = "arcmesh-native-align-receipt-v1"
SCHEMA_SUPERVISOR_RECEIPT = "arcmesh-supervisor-launch-v1"
TOKEN_RE = re.compile(r"\{([A-Za-z0-9_.:-]+)\}")
REQUIRED_STAGES = (
    "cpu_align", "cpu_dense", "native_align", "native_dense",
    "camera_cpu", "camera_native", "comparison",
)
INFERENCE_TOKENS = {
    "python", "input", "config", "align", "dense", "run", "arm.name",
    "admission", "registry", "workload", "native_args", "build_dir", "lease",
}
EVALUATION_TOKENS = {
    "python", "align", "dense", "run", "arm.name", "reference", "truth", "frames",
    "camera_report", "comparison_manifest", "comparison_input", "comparison_output",
    "comparison_out", "cpu_align", "cpu_dense", "native_align", "native_dense",
}
ALL_TOKENS = INFERENCE_TOKENS | EVALUATION_TOKENS


class Refusal(Exception):
    def __init__(self, code: str, reason: str, **details: Any) -> None:
        super().__init__(reason)
        self.code = code
        self.reason = reason
        self.details = details


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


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
        raise Refusal(code, f"cannot read {what}: {exc}", path=str(path)) from exc
    except json.JSONDecodeError as exc:
        raise Refusal(code, f"{what} is not valid JSON: {exc}", path=str(path)) from exc


def resolve_profile_path(base: Path, value: Any, code: str, what: str) -> Path:
    if not isinstance(value, str) or not value:
        raise Refusal(code, f"{what} must be a non-empty path")
    path = Path(value)
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def tool_path(profile: dict[str, Any], base: Path, name: str) -> Path:
    entry = (profile.get("tools") or {}).get(name)
    if not isinstance(entry, dict):
        raise Refusal("profile_invalid", f"tool {name!r} is missing")
    return resolve_profile_path(base, entry.get("path"), "profile_invalid", f"tools.{name}.path")


def check_tools(profile: dict[str, Any], base: Path) -> list[dict[str, Any]]:
    status = []
    for name, entry in sorted((profile.get("tools") or {}).items()):
        if not isinstance(entry, dict):
            raise Refusal("profile_invalid", f"tool {name!r} is not an object")
        path = resolve_profile_path(base, entry.get("path"), "profile_invalid", f"tools.{name}.path")
        expected = entry.get("sha256")
        actual = sha256_file(path) if path.is_file() else None
        status.append({
            "name": name, "path": str(path), "expected_sha256": expected,
            "actual_sha256": actual, "ok": bool(actual and expected == actual),
        })
    return status


def command_tokens(command: list[str]) -> list[str]:
    tokens: list[str] = []
    for argument in command:
        tokens.extend(TOKEN_RE.findall(str(argument)))
    return tokens


def validate_command(command: Any, side: str, profile: dict[str, Any], where: str) -> list[str]:
    if not isinstance(command, list) or not command or not all(isinstance(item, str) for item in command):
        raise Refusal("profile_invalid", f"{where} must be a non-empty string array")
    tools = set((profile.get("tools") or {}).keys())
    for token in command_tokens(command):
        if token.startswith("tool."):
            if token.split(".", 1)[1] not in tools:
                raise Refusal("profile_invalid", f"{where} names unknown tool {{{token}}}")
            continue
        if token not in ALL_TOKENS:
            raise Refusal("profile_invalid", f"{where} has unknown placeholder {{{token}}}")
        if side == "inference" and token in (EVALUATION_TOKENS - INFERENCE_TOKENS):
            raise Refusal("profile_split_violation",
                          f"{where} inference command uses evaluation placeholder {{{token}}}")
        if side == "evaluation" and token in ("input", "config"):
            raise Refusal("profile_split_violation",
                          f"{where} evaluation command uses inference placeholder {{{token}}}")
    return [str(item) for item in command]


def validate_stage_definition(profile: dict[str, Any], name: str, stage: Any) -> None:
    if not isinstance(stage, dict):
        raise Refusal("profile_invalid", f"stage {name!r} is missing")
    side = stage.get("side")
    if side not in ("inference", "evaluation"):
        raise Refusal("profile_invalid", f"stage {name!r} needs a side")
    commands = stage.get("commands")
    if commands is not None:
        if not isinstance(commands, list) or not commands:
            raise Refusal("profile_invalid", f"stage {name!r} commands are empty")
        for index, command in enumerate(commands):
            validate_command(command, side, profile, f"stages.{name}.commands[{index}]")
    else:
        validate_command(stage.get("command"), side, profile, f"stages.{name}.command")
    prepare = stage.get("prepare_dirs")
    if prepare is not None:
        if not isinstance(prepare, list) or not prepare or \
                not all(isinstance(item, str) and item for item in prepare):
            raise Refusal("profile_invalid", f"stages.{name}.prepare_dirs must be strings")
        for index, directory in enumerate(prepare):
            validate_command([directory], side, profile, f"stages.{name}.prepare_dirs[{index}]")
    select = stage.get("select")
    if select is not None:
        if name != "cpu_align":
            raise Refusal("profile_invalid", "a model selection block is only valid on cpu_align")
        if not isinstance(select, dict):
            raise Refusal("profile_invalid", f"stages.{name}.select must be an object")
        after = select.get("after_command")
        if isinstance(after, bool) or not isinstance(after, int) or after < 0:
            raise Refusal("profile_invalid", f"stages.{name}.select.after_command is invalid")
        for field in ("root", "bind", "receipt"):
            value = select.get(field)
            if not isinstance(value, str) or not value:
                raise Refusal("profile_invalid", f"stages.{name}.select.{field} is missing")
            validate_command([value], side, profile, f"stages.{name}.select.{field}")
        if commands is None or after >= len(commands) - 1:
            raise Refusal("profile_invalid",
                          "stages.cpu_align.select must run before a later command")
        later = " ".join(argument for command in commands[after + 1:] for argument in command)
        if select["bind"] not in later:
            raise Refusal("profile_invalid",
                          "stages.cpu_align.select.bind is not used by a later command")
        if not select["receipt"].casefold().endswith(".json"):
            raise Refusal("profile_invalid", "model selection receipt must be JSON")
    if name in ("native_align", "native_dense"):
        if stage.get("supervised") is not True:
            raise Refusal("profile_invalid", f"{name} must be supervised")
        if not isinstance(stage.get("args"), list) or not stage["args"]:
            raise Refusal("profile_invalid", f"{name} needs fixed args")
        validate_command(stage["args"], "inference", profile, f"stages.{name}.args")
        text = " ".join(stage.get("command") or [])
        if "{workload}" not in text or "{native_args}" not in text:
            raise Refusal("profile_invalid", f"{name} command must bind workload/native_args")


def validate_profile(profile: Any, base: Path) -> None:
    if not isinstance(profile, dict) or profile.get("schema") != SCHEMA_PROFILE:
        raise Refusal("profile_invalid", f"profile schema must be {SCHEMA_PROFILE!r}")
    if not isinstance(profile.get("profile_id"), str) or not profile["profile_id"]:
        raise Refusal("profile_invalid", "profile_id is missing")
    kind = profile.get("kind")
    execution = profile.get("execution")
    if kind not in ("real", "synthetic", "qualification"):
        raise Refusal("profile_invalid", "kind must be real, synthetic or qualification")
    expected_execution = {"real": "plan-only", "synthetic": "synthetic",
                          "qualification": "synthetic-qualification"}[kind]
    if execution != expected_execution:
        raise Refusal("profile_invalid", f"{kind} profiles must use execution {expected_execution!r}")
    input_block = profile.get("input")
    evaluation = profile.get("evaluation")
    for block, fields in ((input_block, ("images", "config")), (evaluation, ("reference", "truth"))):
        if not isinstance(block, dict):
            raise Refusal("profile_invalid", "input/evaluation block is missing")
        for field in fields:
            if not isinstance(block.get(field), str) or not block[field]:
                raise Refusal("profile_invalid", f"missing {field}")
    gates = (profile.get("camera_admission") or {}).get("gates")
    if not isinstance(gates, dict):
        raise Refusal("profile_invalid", "camera_admission.gates is missing")
    for field in ("registered_images_min", "focal_error_pct_max", "principal_point_error_px_max",
                  "center_rms_mm_max", "rotation_p90_deg_max"):
        value = gates.get(field)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
            raise Refusal("profile_invalid", f"camera gate {field} must be positive")
    tools = profile.get("tools")
    if not isinstance(tools, dict) or not tools:
        raise Refusal("profile_invalid", "tools are missing")
    for name, entry in tools.items():
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str) or \
                not isinstance(entry.get("sha256"), str):
            raise Refusal("profile_invalid", f"tool {name!r} needs path and sha256")

    if kind == "qualification":
        if profile.get("workflow") is not None or profile.get("supervisor") is not None:
            raise Refusal("profile_invalid",
                          "qualification profiles must not contain a workflow or supervisor")
        stages = profile.get("stages")
        if not isinstance(stages, dict):
            raise Refusal("profile_invalid", "qualification profiles need fixed CPU stages")
        for name in ("cpu_align", "cpu_dense"):
            if not isinstance(stages.get(name), dict):
                raise Refusal("profile_invalid", f"stage {name!r} is missing")
            validate_stage_definition(profile, name, stages[name])
        if not isinstance(profile.get("physical_scoring"), dict):
            raise Refusal("profile_invalid", "qualification physical_scoring is missing")
    elif kind == "real":
        if profile.get("workflow") is not None:
            raise Refusal("profile_invalid", "real profiles must not contain an executable workflow")
        stages = profile.get("stages")
        if not isinstance(stages, dict):
            raise Refusal("profile_invalid", "real profiles need fixed stages")
        for name in REQUIRED_STAGES:
            stage = stages.get(name)
            if not isinstance(stage, dict):
                raise Refusal("profile_invalid", f"stage {name!r} is missing")
            validate_stage_definition(profile, name, stage)
        supervisor = profile.get("supervisor")
        if not isinstance(supervisor, dict) or supervisor.get("tool") not in tools:
            raise Refusal("profile_invalid", "supervisor.tool is missing")
        for field in ("lease", "timeout_seconds"):
            if field not in supervisor:
                raise Refusal("profile_invalid", f"supervisor.{field} is missing")
        def option_values(command: list[str], name: str) -> list[str]:
            return [command[index + 1] for index, item in enumerate(command[:-1])
                    if item == name]

        def single_option(command: list[str], name: str, where: str) -> str:
            values = option_values(command, name)
            if len(values) != 1:
                raise Refusal("profile_invalid",
                              f"{where} must contain exactly one {name} option")
            return values[0]

        def joined(value: Any) -> str:
            return " ".join(str(item) for item in value)

        supervisor_schema = supervisor.get("receipt_schema", SCHEMA_RECEIPT)
        if supervisor_schema == SCHEMA_SUPERVISOR_RECEIPT:
            monitor_tool = supervisor.get("monitor_script_tool")
            build_tool = supervisor.get("build_dir_from")
            if monitor_tool not in tools or build_tool not in tools:
                raise Refusal("profile_invalid",
                              "supervisor.monitor_script_tool/build_dir_from must name pinned tools")
            timeout = supervisor.get("timeout_seconds")
            if isinstance(timeout, bool) or not isinstance(timeout, int) or not 1 <= timeout <= 7200:
                raise Refusal("profile_invalid", "supervisor.timeout_seconds must be 1..7200")
            for name in ("native_align", "native_dense"):
                stage = profile["stages"][name]
                command = list(stage.get("command") or [])
                text = joined(command)
                if "{tool." + str(supervisor["tool"]) + "}" not in text:
                    raise Refusal("native_supervisor_not_bound",
                                  f"{name} must invoke the configured supervisor tool")
                if single_option(command, "--mode", f"{name} command") != "monitor":
                    raise Refusal("profile_invalid", f"{name} supervisor must use monitor mode")
                expected = {
                    "--monitor-script": "{tool." + str(monitor_tool) + "}",
                    "--build-dir": "{build_dir}",
                    "--workload": "{workload}",
                    "--workload-args": "{native_args}",
                    "--timeout-seconds": str(timeout),
                    "--lease-name": "{lease}",
                }
                for option, value in expected.items():
                    if single_option(command, option, f"{name} command") != value:
                        raise Refusal("native_arguments_not_bound",
                                      f"{name} must bind {option} {value}",
                                      option=option)
                run_root = single_option(command, "--run-root", f"{name} command")
                launch_log = single_option(command, "--log", f"{name} command")
                receipt = single_option(command, "--receipt", f"{name} command")
                if any(token in run_root or token in launch_log
                       for token in ("{align}", "{dense}")):
                    raise Refusal("monitor_root_inside_output",
                                  f"{name} run/log roots must be separate from align/dense outputs",
                                  run_root=run_root, log=launch_log)
                if str(stage.get("receipt") or "").replace("\\", "/") != \
                        receipt.replace("\\", "/"):
                    raise Refusal("receipt_path_mismatch",
                                  f"{name} receipt must be the supervisor --receipt",
                                  expected=receipt, actual=stage.get("receipt"))
                if str(stage.get("publication") or "").replace("\\", "/") != \
                        run_root.replace("\\", "/"):
                    raise Refusal("profile_invalid",
                                  f"{name} publication must be the monitor run-root")
                if str(stage.get("launch_log") or "").replace("\\", "/") != \
                        launch_log.replace("\\", "/"):
                    raise Refusal("profile_invalid",
                                  f"{name} launch_log must be the supervisor --log")
                if stage.get("publication_format") != "monitor-run-root":
                    raise Refusal("profile_invalid",
                                  f"{name} publication must be the monitor run-root")
                args = list(stage.get("args") or [])
                if name == "native_align":
                    if single_option(args, "--output", "native_align args") != "{align}":
                        raise Refusal("profile_invalid",
                                      "native_align --output must be the align output")
                    if stage.get("artifact") != "{align}" or \
                            stage.get("output_must_not_exist") != "{align}":
                        raise Refusal("profile_invalid",
                                      "native_align must publish the align output as its artifact "
                                      "and declare it must-not-exist")
                    if stage.get("evaluation_receipt") != "{align}/points3D.txt":
                        raise Refusal("profile_invalid",
                                      "native_align evaluation receipt must be the published model")
                else:
                    if single_option(args, "--run", "native_dense args") != "{dense}":
                        raise Refusal("profile_invalid",
                                      "native_dense --run must be the dense output")
                    if single_option(args, "--model", "native_dense args") != "{align}":
                        raise Refusal("profile_invalid",
                                      "native_dense --model must be the align model")
                    if stage.get("artifact") != "{dense}/mesh.ply" or \
                            stage.get("evaluation_receipt") != "{dense}/mesh.ply":
                        raise Refusal("profile_invalid",
                                      "native_dense must publish the dense mesh and bind its "
                                      "model receipt")
            if (profile.get("receipt") or {}).get("schema") != SCHEMA_SUPERVISOR_RECEIPT:
                raise Refusal("profile_invalid",
                              "receipt.schema must match the bound supervisor receipt")
        else:
            for name in ("native_align", "native_dense"):
                stage = profile["stages"][name]
                command = list(stage.get("command") or [])
                text = joined(command)
                if "{tool." + str(supervisor["tool"]) + "}" not in text:
                    raise Refusal("native_supervisor_not_bound",
                                  f"{name} must invoke the configured supervised tool")
                if single_option(command, "--args", f"{name} command") != "{native_args}" or \
                        single_option(command, "--workload", f"{name} command") != "{workload}":
                    raise Refusal("native_arguments_not_bound",
                                  f"{name} must pass {{{{native_args}}}} to {{{{workload}}}}")
                run_root = single_option(command, "--run-root", f"{name} command")
                log_path = single_option(command, "--log", f"{name} command")
                if any(token in run_root or token in log_path for token in ("{align}", "{dense}")):
                    raise Refusal("monitor_root_inside_output",
                                  f"{name} run/log roots must be separate from align/dense outputs",
                                  run_root=run_root, log=log_path)
                expected_receipt = log_path.replace("\\", "/")
                if not expected_receipt.endswith(".log"):
                    raise Refusal("profile_invalid", f"{name} --log must end with .log")
                expected_receipt = expected_receipt[:-4] + ".receipt.json"
                if str(stage.get("receipt") or "").replace("\\", "/") != expected_receipt:
                    raise Refusal("receipt_path_mismatch",
                                  f"{name} receipt must be the wrapper log suffix",
                                  expected=expected_receipt, actual=stage.get("receipt"))
                if str(stage.get("publication") or "").replace("\\", "/") != \
                        log_path.replace("\\", "/"):
                    raise Refusal("profile_invalid", f"{name} publication must be the wrapper log")
                args = list(stage.get("args") or [])
                if name == "native_align":
                    if single_option(args, "--output", "native_align args") != "{align}":
                        raise Refusal("profile_invalid",
                                      "native_align --output must be the align output")
                    if stage.get("artifact") != "{align}" or \
                            stage.get("output_must_not_exist") != "{align}":
                        raise Refusal("profile_invalid",
                                      "native_align must publish the align output as its artifact "
                                      "and declare it must-not-exist")
                    if stage.get("publication_format") != "align-json-stdout":
                        raise Refusal("profile_invalid",
                                      "native_align publication must be the align JSON stdout log")
                    if stage.get("evaluation_receipt") != "{align}/points3D.txt":
                        raise Refusal("profile_invalid",
                                      "native_align evaluation receipt must be the published model")
                if name == "native_dense":
                    if single_option(args, "--run", "native_dense args") != "{dense}":
                        raise Refusal("profile_invalid",
                                      "native_dense --run must be the dense output")
                    if single_option(args, "--model", "native_dense args") != "{align}":
                        raise Refusal("profile_invalid",
                                      "native_dense --model must be the align model")
                    if stage.get("artifact") != "{dense}/mesh.ply" or \
                            stage.get("evaluation_receipt") != "{dense}/mesh.ply":
                        raise Refusal("profile_invalid",
                                      "native_dense must publish the dense mesh and bind its "
                                      "model receipt")
        camera_stage = profile["stages"]["camera_native"]
        camera_command = list(camera_stage.get("command") or [])
        camera_receipt = profile["stages"]["native_align"]["evaluation_receipt"]
        if single_option(camera_command, "--model", "camera_native command") != "{align}" or \
                single_option(camera_command, "--receipt",
                              "camera_native command") != camera_receipt:
            raise Refusal("profile_invalid",
                          "camera_native must evaluate the published align model and its "
                          "model-based receipt")
        comparison = profile["stages"]["comparison"]
        physical = profile.get("physical_scoring") or {}
        if comparison.get("role") == "independent_truth_gate":
            if comparison.get("truth") != "{truth}" or \
                    comparison.get("scoring") != "surface_f5_recall_p90_v1":
                raise Refusal("profile_invalid",
                              "independent truth gate must read {truth} with the frozen surface "
                              "scoring contract")
            if physical.get("status") != "independent_truth_scorer_bound":
                raise Refusal("profile_invalid",
                              "comparison binds an independent truth gate but physical_scoring "
                              "is not bound")
            if physical.get("scorer_tool") not in tools:
                raise Refusal("profile_invalid", "physical_scoring.scorer_tool must be pinned")
            limits = physical.get("gates") or {}
            for field, expected_type in (("tau_mm", (int, float)),
                                         ("native_recall_min", (int, float)),
                                         ("native_accuracy_p90_max_mm", (int, float))):
                value = limits.get(field)
                if isinstance(value, bool) or not isinstance(value, expected_type) or value <= 0:
                    raise Refusal("profile_invalid", f"physical gate {field} must be positive")
        elif comparison.get("role") != "optional_comparator_agreement" or \
                comparison.get("truth") != "none" or \
                not str(comparison.get("scoring", "")).startswith("blocked"):
            raise Refusal("profile_invalid",
                          "comparison must be an independent truth gate or optional comparator "
                          "agreement with scoring blocked")
        if physical.get("status") not in ("blocked_no_independent_truth_scorer",
                                          "independent_truth_scorer_bound"):
            raise Refusal("profile_invalid", "unknown physical scoring status")
        if not isinstance(profile.get("receipt"), dict):
            raise Refusal("profile_invalid", "receipt rules are missing")
        if not isinstance(profile.get("live_prerequisites"), list):
            raise Refusal("profile_invalid", "live_prerequisites are missing")
    else:
        workflow = profile.get("workflow")
        if not isinstance(workflow, dict):
            raise Refusal("profile_invalid", "synthetic profiles need a workflow")
        arms = workflow.get("arms")
        if not isinstance(arms, dict) or not {"cpu", "native"}.issubset(arms):
            raise Refusal("profile_invalid", "workflow arms cpu/native are missing")
        for name in ("cpu", "native"):
            arm = arms[name]
            if not isinstance(arm, dict) or arm.get("device") not in ("synthetic", "cpu"):
                raise Refusal("profile_invalid", f"workflow arm {name} needs a cpu/synthetic device")
            for field in ("align", "dense", "camera"):
                validate_command(arm.get(field), "inference" if field != "camera" else "evaluation",
                                 profile, f"workflow.arms.{name}.{field}")
            for field in ("align_receipt", "dense_artifact"):
                if not isinstance(arm.get(field), str) or not arm[field]:
                    raise Refusal("profile_invalid", f"workflow.arms.{name}.{field} is missing")
        validate_command(workflow.get("comparison"), "evaluation", profile, "workflow.comparison")
        for field in ("camera_evaluator_tool", "comparison_evaluator_tool"):
            if workflow.get(field) not in tools:
                raise Refusal("profile_invalid", f"workflow.{field} must name a pinned tool")
        stages = profile.get("stages")
        if stages is not None:
            if not isinstance(stages, dict):
                raise Refusal("profile_invalid", "synthetic profile stages must be an object")
            for name, stage in stages.items():
                validate_stage_definition(profile, name, stage)


def load_profile(path: Path) -> tuple[dict[str, Any], Path]:
    profile = load_json(path.resolve(), "profile_unavailable", "fixed profile")
    base = path.resolve().parent
    validate_profile(profile, base)
    return profile, base


def render_command(command: list[str], context: dict[str, str], where: str) -> list[str]:
    rendered = []
    for argument in command:
        def replace(match: re.Match[str]) -> str:
            token = match.group(1)
            if token.startswith("tool."):
                value = context.get(token)
            else:
                value = context.get(token)
            if value is None:
                raise Refusal("profile_placeholder", f"{where} cannot resolve {{{token}}}")
            return str(value)

        rendered.append(TOKEN_RE.sub(replace, str(argument)))
    return rendered


def native_arg_string(stage: dict[str, Any], context: dict[str, str], where: str) -> str:
    args = [str(item) for item in stage["args"]]
    rendered = render_command(args, context, where)
    return subprocess.list2cmdline(rendered)


def load_frames(frames_path: Path, reference_path: Path, input_root: Path,
                profile: dict[str, Any]) -> dict[str, Any]:
    frames = load_json(frames_path, "frames_unavailable", "ordered frames")
    if not isinstance(frames, list) or not frames or not all(isinstance(item, str) and item for item in frames):
        raise Refusal("frames_invalid", "frames must be a non-empty string array")
    if len(set(frames)) != len(frames):
        raise Refusal("frames_invalid", "frames contains duplicates")
    reference = load_json(reference_path, "reference_unavailable", "reference frame")
    selected = reference.get("selected_frames")
    if not isinstance(selected, list) or not selected:
        raise Refusal("reference_invalid", "selected_frames is missing")
    if list(frames) != list(selected):
        raise Refusal("frames_order_mismatch",
                      "ordered frames do not match reference selected_frames (same-photo order)",
                      frames=frames, reference=selected)
    images_name = (profile.get("input") or {}).get("images")
    images_dir = input_root / images_name
    if not images_dir.is_dir():
        raise Refusal("input_missing", f"input images directory is missing: {images_dir}")
    names = sorted(item.name for item in images_dir.iterdir() if item.is_file())
    if names != sorted(frames):
        raise Refusal("input_frame_mismatch",
                      "input image names do not match the ordered frame set",
                      missing=sorted(set(frames) - set(names)), extra=sorted(set(names) - set(frames)))
    return {
        "frames": frames,
        "sha256": hashlib.sha256(canonical_json(frames).encode("utf-8")).hexdigest(),
        "reference": reference,
        "reference_sha256": sha256_file(reference_path),
        "input_images": sorted(frames),
    }


def derive_spec(profile: dict[str, Any], base: Path, dataset: str, scene: str,
                input_root: Path, evaluation_root: Path, frames_path: Path,
                reference_path: Path, truth_path: Path) -> dict[str, Any]:
    if profile.get("kind") != "synthetic":
        raise Refusal("profile_not_executable", "only synthetic profiles can produce an executable spec")
    tool_status = check_tools(profile, base)
    if not all(item["ok"] for item in tool_status):
        raise Refusal("profile_tool_mismatch", "pinned tool hashes/sizes do not match",
                      tools=tool_status)
    frames = load_frames(frames_path, reference_path, input_root, profile)
    if not truth_path.is_file():
        raise Refusal("evaluation_missing", f"truth file is missing: {truth_path}")
    tools = {name: str(tool_path(profile, base, name)) for name in (profile.get("tools") or {})}
    workflow = profile["workflow"]
    arms = []
    for name in ("cpu", "native"):
        source = workflow["arms"][name]
        arms.append({
            "name": name,
            "device": source["device"],
            "align_command": source["align"],
            "camera_evaluator_command": source["camera"],
            "align_receipt": source["align_receipt"],
            "dense_command": source["dense"],
            "dense_artifact": source["dense_artifact"],
            "params": {},
        })
    reference = frames["reference"]
    count = len(frames["frames"])
    return {
        "schema": "arcmesh-benchmark-workflow-spec-v1",
        "benchmark_id": str(profile["profile_id"]),
        "mode": "synthetic",
        "dataset": dataset,
        "scene": scene,
        "input": {"root": str(input_root.resolve()),
                  "images": profile["input"]["images"], "config": profile["input"]["config"]},
        "evaluation": {"root": str(evaluation_root.resolve()),
                       "reference": profile["evaluation"]["reference"],
                       "truth": profile["evaluation"]["truth"]},
        "tools": [{"name": name, "path": path} for name, path in tools.items()],
        "camera_admission": {
            "expected_image_count": count,
            "reference_focal_px": float(reference["reference_focal_px"]),
            "evaluator": tools[workflow["camera_evaluator_tool"]],
            "gates": profile["camera_admission"]["gates"],
        },
        "arms": arms,
        "comparison": {
            "evaluator": tools[workflow["comparison_evaluator_tool"]],
            "command": workflow["comparison"],
            "artifact": "comparison.json",
        },
        "limits": {"timeout_seconds": 900},
        "fixed_profile": {
            "profile_id": profile["profile_id"],
            "frames_sha256": frames["sha256"],
            "frames": frames["frames"],
            "reference_sha256": frames["reference_sha256"],
        },
    }


def current_canonical(dataset: str, scene: str, registry_path: Path) -> dict[str, Any]:
    from dataset_admission import load_registry
    registry = load_registry(registry_path)
    result = admission_check(
        {"dataset": dataset, "scene": scene, "path": "", "requested_bytes": 0},
        registry, registry_path=str(registry_path))
    if result.get("decision") != "admit":
        raise Refusal(result.get("code", "admission_refused"), result.get("reason", "admission refused"),
                      canonical=result.get("canonical"), details=result.get("details"))
    return result["canonical"]


def derive_plan(profile: dict[str, Any], base: Path, dataset: str, scene: str,
                registry_path: Path, run_root: Path, input_root: Path,
                evaluation_root: Path, frames_path: Path | None, admission_path: Path | None,
                plan_path: Path) -> dict[str, Any]:
    if profile.get("kind") != "real":
        raise Refusal("plan_not_available", "use the spec command for a synthetic profile")
    canonical = current_canonical(dataset, scene, registry_path)
    effective = "synthetic" if canonical.get("kind") == "synthetic" else "real"
    if profile["kind"] != effective:
        raise Refusal("profile_identity_mismatch",
                      f"profile kind {profile['kind']!r} does not match registry kind "
                      f"{canonical.get('kind')!r}", canonical=canonical)
    tool_status = check_tools(profile, base)
    missing = list(profile.get("live_prerequisites") or [])
    if not all(item["ok"] for item in tool_status):
        missing.append("pinned tool hashes/sizes are not verified")
    frames = None
    frame_error = None
    if frames_path is not None:
        reference_path = evaluation_root / profile["evaluation"]["reference"]
        try:
            frames = load_frames(frames_path, reference_path, input_root, profile)
        except Refusal as exc:
            frame_error = {"code": exc.code, "reason": exc.reason, "details": exc.details}
            missing.append("ordered frames/reference/input are not valid: " + exc.code)
    if admission_path and admission_path.is_file():
        try:
            verify_record(admission_path, registry_path, expected_dataset=dataset,
                          expected_scene=scene, requested_bytes=0)
        except AdmissionRefusal as exc:
            raise Refusal(exc.code, exc.reason, details=exc.details) from exc

    def path_text(path: Path) -> str:
        return path.resolve().as_posix()

    tools = {name: path_text(tool_path(profile, base, name))
             for name in (profile.get("tools") or {})}
    run_root = run_root.resolve()
    cpu_align = run_root / "cpu" / "align"
    cpu_dense = run_root / "cpu" / "dense"
    native_align = run_root / "native" / "align"
    native_dense = run_root / "native" / "dense"
    comparison_manifest = plan_path.resolve().parent / "comparison-manifest.json"
    comparison_out = run_root / "comparison.json"
    input_value = path_text(input_root)
    reference_value = path_text(evaluation_root / profile["evaluation"]["reference"])
    truth_value = path_text(evaluation_root / profile["evaluation"]["truth"])
    frames_value = path_text(frames_path) if frames_path else "<REQUIRED:frames>"
    admission_value = path_text(admission_path) if admission_path else "<REQUIRED:admission>"
    if frames is not None:
        comparison_manifest.parent.mkdir(parents=True, exist_ok=True)
        comparison_manifest.write_text(json.dumps(
            {"images": [{"file": name} for name in frames["frames"]]}, indent=2) + "\n",
            encoding="utf-8")
    else:
        comparison_manifest = Path("<REQUIRED:frames>")

    context = {
        "python": sys.executable,
        "input": input_value,
        "config": path_text(input_root / profile["input"]["config"]),
        "reference": reference_value,
        "truth": truth_value,
        "frames": frames_value,
        "admission": admission_value,
        "registry": path_text(registry_path),
        "run": path_text(run_root),
        "cpu_align": path_text(cpu_align),
        "cpu_dense": path_text(cpu_dense),
        "native_align": path_text(native_align),
        "native_dense": path_text(native_dense),
        "comparison_manifest": path_text(comparison_manifest),
        "comparison_out": path_text(comparison_out),
    }
    supervisor = profile.get("supervisor") or {}
    if supervisor.get("build_dir_from"):
        context["build_dir"] = path_text(
            tool_path(profile, base, supervisor["build_dir_from"]).parent)
    if supervisor.get("lease"):
        context["lease"] = str(supervisor["lease"])
    for name, path in tools.items():
        context[f"tool.{name}"] = path

    stages = []
    for name in REQUIRED_STAGES:
        stage = profile["stages"][name]
        side = stage["side"]
        if name.startswith("cpu_"):
            context["align"] = path_text(cpu_align)
            context["dense"] = path_text(cpu_dense)
        elif name.startswith("native_"):
            context["align"] = path_text(native_align)
            context["dense"] = path_text(native_dense)
        if name.startswith("camera_"):
            context["align"] = path_text(cpu_align if name == "camera_cpu" else native_align)
            context["camera_report"] = path_text(run_root / f"{name}-report.json")
        if name == "native_align":
            context["workload"] = stage["workload"]
            context["native_args"] = native_arg_string(stage, context, f"stages.{name}.args")
        if name == "native_dense":
            context["workload"] = stage["workload"]
            context["native_args"] = native_arg_string(stage, context, f"stages.{name}.args")
        commands = stage.get("commands")
        if commands is None:
            commands = [stage["command"]]
        rendered = [render_command(command, context, f"stages.{name}.command") for command in commands]
        record = {
            "name": name, "side": side, "commands": rendered,
            "supervised": bool(stage.get("supervised", False)),
            "workload": stage.get("workload"),
            "arguments": native_arg_string(stage, context, f"stages.{name}.args")
            if stage.get("args") else None,
            "artifact": render_command([stage["artifact"]], context, f"stages.{name}.artifact")[0]
            if stage.get("artifact") else None,
            "model": render_command([stage["model"]], context, f"stages.{name}.model")[0]
            if stage.get("model") else None,
            "receipt": render_command([stage["receipt"]], context, f"stages.{name}.receipt")[0]
            if stage.get("receipt") else None,
            "publication": render_command([stage["publication"]], context, f"stages.{name}.publication")[0]
            if stage.get("publication") else None,
            "publication_format": stage.get("publication_format"),
            "launch_log": render_command([stage["launch_log"]], context,
                                         f"stages.{name}.launch_log")[0]
            if stage.get("launch_log") else None,
            "receipt_schema": (profile.get("receipt") or {}).get("schema"),
            "evaluation_receipt": render_command(
                [stage["evaluation_receipt"]], context, f"stages.{name}.evaluation_receipt")[0]
            if stage.get("evaluation_receipt") else None,
            "output_must_not_exist": render_command(
                [stage["output_must_not_exist"]], context,
                f"stages.{name}.output_must_not_exist")[0]
            if stage.get("output_must_not_exist") else None,
            "role": stage.get("role"),
            "truth": stage.get("truth"),
            "scoring": stage.get("scoring"),
        }
        stages.append(record)
    result = {
        "schema": SCHEMA_PLAN,
        "profile_id": profile["profile_id"],
        "kind": profile["kind"],
        "execution": profile["execution"],
        "canonical": canonical,
        "dataset": dataset,
        "scene": scene,
        "frames": frames,
        "frame_error": frame_error,
        "pinned_tools": tool_status,
        "stages": stages,
        "supervisor": profile.get("supervisor"),
        "receipt": profile.get("receipt"),
        "physical_scoring": profile.get("physical_scoring"),
        "camera_qualification": {
            "required": True,
            "guard": "--camera-qualification-guard",
            "tool": "arcmesh_camera_qualify",
            "applies_to": "RGB-only align model, before any camera admission is accepted",
            "baseline_admission": {
                "required": True,
                "statistic": (
                    "median per-track best-pair baseline ratio ||Ci-Cj|| / mean depth "
                    "with the matching per-track parallax angle"
                ),
                "baseline_ratio_floor": 0.02,
                "parallax_floor_deg": 1.0,
                "coverage_floor": 0.5,
                "minimum_tracks": 8,
            },
            "held_out_policy": {
                "grouped_folds": True,
                "near_duplicate_center_separation_rel": 0.005,
                "near_duplicate_direction_separation_deg": 0.5,
                "minimum_scored_groups": 3,
                "minimum_group_coverage": 0.5,
                "pose_refit": "lo-ransac",
                "pose_cost_requires_improvement_px": 0.15,
                "pose_cost_requires_improvement_fraction": 0.10,
                "maximum_ambiguous_pose_fraction": 0.25,
            },
            "reason": (
                "The camera-report centre/rotation gate can falsely pass a near-pure-"
                "rotation capture when the reference is equally degenerate. The separate "
                "existing RGB-only whole-camera qualification guard is the tested "
                "fail-closed control and is mandatory for a future camera gate; it now "
                "also fails a model with no triangulable baseline/parallax."
            ),
        },
        "release_status": (profile.get("physical_scoring") or {}).get(
            "status", "blocked_no_independent_truth_scorer"),
        "live_prerequisites": profile.get("live_prerequisites") or [],
        "missing_live_prerequisites": sorted(set(missing)),
        "notes": [
            "This is a plan. No child was launched, no attempt was claimed, and no real data was read.",
            "Real execution remains disabled in benchmark_workflow.py; native GPU argv is plan-only.",
        ],
    }
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def _option_values(command: Any, name: str) -> list[str]:
    if not isinstance(command, list):
        return []
    return [command[index + 1] for index, item in enumerate(command[:-1])
            if item == name and isinstance(command[index + 1], str)]


def _single_option(command: Any, name: str, code: str, what: str) -> str:
    values = _option_values(command, name)
    if len(values) != 1:
        raise Refusal(code, f"{what} must contain exactly one {name} option",
                      option=name, values=values)
    return values[0]


def validate_supervisor_receipt(
    receipt: dict[str, Any],
    profile: dict[str, Any] | None = None,
    mode: str = "monitor",
    expected_workload: str | None = None,
    expected_arguments: str | None = None,
    expected_timeout: int | None = None,
    require_nested: bool = False,
    base: Path | None = None,
) -> dict[str, Any]:
    """Validate a real ``arcmesh-supervisor-launch-v1`` receipt.

    ``mode="monitor"`` accepts only the live monitored launch contract.
    ``mode="fixture"`` is the inert ownership fixture used by the dress
    rehearsal; it is never a live benchmark qualification.
    """
    if not isinstance(receipt, dict) or receipt.get("schema") != SCHEMA_SUPERVISOR_RECEIPT:
        raise Refusal("supervisor_receipt_invalid",
                      f"supervisor receipt schema must be {SCHEMA_SUPERVISOR_RECEIPT!r}")
    if mode not in ("monitor", "fixture"):
        raise Refusal("supervisor_receipt_invalid", "mode must be monitor or fixture")
    if receipt.get("decision") != "pass":
        raise Refusal("supervisor_refused",
                      "supervisor receipt did not pass",
                      failure_code=receipt.get("failure_code"),
                      failure_reason=receipt.get("failure_reason"))
    if receipt.get("test_seam") is not False:
        raise Refusal("supervisor_test_seam",
                      "supervisor receipt used a test failure seam and is not acceptable")
    benchmark = receipt.get("benchmark")
    if not isinstance(benchmark, dict) or benchmark.get("real_execution_enabled") is not False:
        raise Refusal("supervisor_benchmark_enabled",
                      "supervisor receipt does not prove benchmark real execution disabled")
    lease = receipt.get("lease")
    if not isinstance(lease, dict):
        raise Refusal("supervisor_lease_failed", "supervisor receipt has no lease record")
    rules = (profile or {}).get("receipt") or {}
    supervisor = (profile or {}).get("supervisor") or {}
    expected_lease = rules.get("lease") or supervisor.get("lease")
    if lease.get("acquired") is not True or lease.get("released") is not True or \
            lease.get("released_after_owned_zero") is not True:
        raise Refusal("supervisor_lease_failed",
                      "supervisor receipt does not prove acquire/release after owned zero",
                      lease=lease)
    if expected_lease and lease.get("name") != expected_lease:
        raise Refusal("supervisor_lease_failed",
                      "supervisor receipt lease name does not match",
                      expected=expected_lease, actual=lease.get("name"))
    job = receipt.get("job")
    if not isinstance(job, dict):
        raise Refusal("supervisor_ownership_failed", "supervisor receipt has no Job record")
    for field in ("assigned_before_resume", "is_process_in_job_before_resume",
                  "resume_thread_ok"):
        if job.get(field) is not True:
            raise Refusal("supervisor_ownership_failed",
                          f"supervisor receipt does not prove {field}", job=job)
    if job.get("owned_zero") is not True or job.get("active_processes_after") != 0:
        raise Refusal("supervisor_owned_nonzero",
                      "supervisor receipt does not prove zero owned processes",
                      owned_zero=job.get("owned_zero"),
                      active_processes_after=job.get("active_processes_after"))
    launch = receipt.get("launch")
    if not isinstance(launch, dict):
        raise Refusal("supervisor_launch_failed", "supervisor receipt has no launch record")
    if launch.get("started") is not True:
        raise Refusal("supervisor_launch_failed", "supervisor launch did not start")
    if launch.get("timed_out") is not False:
        raise Refusal("supervisor_launch_failed", "supervisor launch timed out")
    exit_code = launch.get("exit_code")
    if isinstance(exit_code, bool) or not isinstance(exit_code, int) or exit_code != 0:
        raise Refusal("supervisor_launch_failed", "supervisor launch exit code is not zero",
                      exit_code=exit_code)
    args = launch.get("args")
    if not isinstance(args, list) or not args or not all(isinstance(item, str) for item in args):
        raise Refusal("supervisor_arguments_missing",
                      "supervisor receipt has no exact launch argument array")
    arguments_checked = False
    if mode == "monitor":
        monitor = receipt.get("monitor")
        if not isinstance(monitor, dict):
            raise Refusal("supervisor_monitor_failed", "supervisor receipt has no monitor record")
        if monitor.get("present") is not True or monitor.get("parsed") is not True or \
                monitor.get("ok") is not True:
            raise Refusal("supervisor_monitor_failed",
                          "supervisor monitor did not prove a healthy run",
                          reasons=monitor.get("reasons"))
        expected_phases = rules.get("phases") or ["idle", "load", "recovery"]
        if monitor.get("phases") != expected_phases:
            raise Refusal("supervisor_phases_failed",
                          "supervisor monitor phases do not match idle/load/recovery",
                          expected=expected_phases, actual=monitor.get("phases"))
        expected_lanes = rules.get("lanes") or ["ui", "graphics"]
        lanes = monitor.get("lanes")
        if not isinstance(lanes, list) or not lanes:
            raise Refusal("supervisor_lanes_failed", "supervisor monitor has no lane rows")
        seen: dict[str, set[str]] = {phase: set() for phase in expected_phases}
        for row in lanes:
            if not isinstance(row, dict):
                raise Refusal("supervisor_lanes_failed", "monitor lane row is not an object")
            phase = row.get("phase")
            lane = row.get("lane")
            if phase not in seen or lane not in expected_lanes or lane in seen[phase]:
                raise Refusal("supervisor_lanes_failed",
                              "monitor lane row has an unknown or duplicate phase/lane",
                              phase=phase, lane=lane)
            seen[phase].add(lane)
            for field in ("samples", "timeouts", "errors"):
                value = row.get(field)
                if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
                    raise Refusal("supervisor_lanes_failed",
                                  f"monitor lane {phase}/{lane} has a malformed {field}",
                                  phase=phase, lane=lane, field=field)
            if row["samples"] < 1:
                raise Refusal("supervisor_lanes_failed",
                              f"monitor lane {phase}/{lane} has no samples",
                              phase=phase, lane=lane)
            if row["timeouts"] > rules.get("max_timeouts", 0) or \
                    row["errors"] > rules.get("max_errors", 0):
                raise Refusal("supervisor_lanes_failed",
                              f"monitor lane {phase}/{lane} is unhealthy",
                              phase=phase, lane=lane)
            if row.get("sufficient_coverage") is not True:
                raise Refusal("supervisor_lanes_failed",
                              f"monitor lane {phase}/{lane} coverage is insufficient",
                              phase=phase, lane=lane)
        for phase in expected_phases:
            missing = set(expected_lanes) - seen[phase]
            if missing:
                raise Refusal("supervisor_lanes_failed",
                              f"monitor phase {phase} is missing lanes", missing=sorted(missing))
        workload = _single_option(args, "-Workload", "supervisor_arguments_missing",
                                  "supervisor launch")
        if expected_workload is not None and workload.casefold() != expected_workload.casefold():
            raise Refusal("supervisor_workload_mismatch",
                          "supervisor workload does not match the expected native stage",
                          expected=expected_workload, actual=workload)
        workload_args = _single_option(args, "-" + workload + "Args",
                                       "supervisor_arguments_missing", "supervisor launch")
        if expected_arguments is not None:
            if workload_args != expected_arguments:
                raise Refusal("supervisor_arguments_mismatch",
                              "supervisor worker arguments do not exactly match the fixed "
                              "Windows command",
                              expected=expected_arguments, actual=workload_args)
            arguments_checked = True
        timeout = _single_option(args, "-WorkerTimeoutSeconds",
                                 "supervisor_arguments_missing", "supervisor launch")
        expected = expected_timeout or supervisor.get("timeout_seconds")
        if not timeout.isdigit() or (expected is not None and int(timeout) != int(expected)):
            raise Refusal("supervisor_timeout_mismatch",
                          "supervisor worker timeout does not match the fixed profile",
                          expected=expected, actual=timeout)
        if profile is not None and supervisor.get("monitor_script_tool") and base is not None:
            monitor_path = tool_path(profile, base, supervisor["monitor_script_tool"])
            actual = Path(_single_option(args, "-File", "supervisor_arguments_missing",
                                         "supervisor launch"))
            if os.path.normcase(str(actual.resolve())) != os.path.normcase(str(monitor_path)):
                raise Refusal("supervisor_arguments_mismatch",
                              "supervisor monitor script does not match the pinned tool",
                              expected=str(monitor_path), actual=str(actual))
        if profile is not None and supervisor.get("build_dir_from") and base is not None:
            expected_build = tool_path(profile, base, supervisor["build_dir_from"]).parent
            actual = Path(_single_option(args, "-BuildDir", "supervisor_arguments_missing",
                                         "supervisor launch"))
            if os.path.normcase(str(actual.resolve())) != os.path.normcase(str(expected_build)):
                raise Refusal("supervisor_arguments_mismatch",
                              "supervisor build directory does not match the pinned native build",
                              expected=str(expected_build), actual=str(actual))
    else:
        fixture = receipt.get("fixture")
        if not isinstance(fixture, dict):
            raise Refusal("supervisor_fixture_failed", "supervisor receipt has no fixture record")
        for field in ("first_action_present", "first_action_in_job",
                      "full_evidence_present", "args_roundtrip"):
            if fixture.get(field) is not True:
                raise Refusal("supervisor_fixture_failed",
                              f"supervisor fixture did not prove {field}", fixture=fixture)
        if require_nested and (fixture.get("nested_first_action_present") is not True or
                               fixture.get("nested_in_job") is not True):
            raise Refusal("supervisor_fixture_failed",
                          "supervisor fixture nested child was not proven in the Job",
                          fixture=fixture)
        if expected_arguments is not None:
            if expected_arguments not in args:
                raise Refusal("supervisor_arguments_mismatch",
                              "supervisor fixture args do not contain the exact probe argument",
                              expected=expected_arguments)
            arguments_checked = True
    return {
        "valid": True,
        "qualified": mode == "monitor",
        "live_qualification": mode == "monitor",
        "mode": mode,
        "schema": SCHEMA_SUPERVISOR_RECEIPT,
        "lease": lease.get("name"),
        "lease_acquired": True,
        "lease_released": True,
        "released_after_owned_zero": True,
        "assigned_before_resume": True,
        "is_process_in_job_before_resume": True,
        "resume_thread_ok": True,
        "owned_zero": True,
        "arguments_checked": arguments_checked,
        "benchmark_real_execution_enabled": False,
        "test_seam": False,
        "note": "fixture receipts prove the ownership/argument contract only; they are not "
                "a live monitored benchmark qualification" if mode == "fixture" else
                "live monitor receipt validated; no claim of GPU compute qualification",
    }


def normalize_receipt(receipt: dict[str, Any], profile: dict[str, Any]) -> dict[str, Any]:
    schema = receipt.get("schema")
    rules = profile["receipt"]
    if schema == SCHEMA_RECEIPT:
        lease = receipt.get("lease") or {}
        worker = receipt.get("worker") or {}
        phases = [item.get("name") for item in (receipt.get("probe_phases") or []) if isinstance(item, dict)]
        stats = receipt.get("probe_stats") or []
        return {
            "schema": schema,
            "lease_name": lease.get("name"),
            "lease_acquired": lease.get("acquired") is True,
            "lease_released": lease.get("released") is True,
            "owned_zero": receipt.get("owned_zero") is True,
            "monitor_exit": receipt.get("monitor_exit_code"),
            "timed_out": receipt.get("timed_out") is True,
            "worker": worker,
            "arguments": worker.get("arguments") or receipt.get("arguments"),
            "phases": phases,
            "stats": stats,
            "lanes": None,
            "sampler_exit": receipt.get("sampler_exit_code"),
            "sampler_timed_out": receipt.get("sampler_timed_out") is True,
        }
    if schema == SCHEMA_RECEIPT_RECONSTRUCTED:
        lease = receipt.get("lease") or {}
        monitor = receipt.get("monitor") or {}
        return {
            "schema": schema,
            "lease_name": lease.get("name"),
            "lease_acquired": lease.get("acquired_during_run") is True,
            "lease_released": lease.get("released_after_run") is True and lease.get("free_after_run") is True,
            "owned_zero": receipt.get("owned_zero") is True,
            "monitor_exit": None,
            "timed_out": monitor.get("worker_timed_out") is True,
            "worker": {"exit_code": monitor.get("worker_exit_code")},
            "arguments": None,
            "phases": monitor.get("phases") or [],
            "stats": None,
            "lanes": monitor.get("probe_lanes") or {},
            "sampler_exit": None,
            "sampler_timed_out": False,
        }
    raise Refusal("monitor_receipt_invalid", f"unsupported monitor receipt schema {schema!r}")


def validate_monitor_receipt(receipt: dict[str, Any], profile: dict[str, Any],
                             expected_arguments: str | None = None,
                             expected_workload: str | None = None,
                             diagnostic: bool = False,
                             expected_timeout_override: int | None = None) -> dict[str, Any]:
    rules = profile["receipt"]
    schema = receipt.get("schema")
    if schema == SCHEMA_SUPERVISOR_RECEIPT:
        expected_timeout = expected_timeout_override if expected_timeout_override is not None \
            else (profile.get("supervisor") or {}).get("timeout_seconds")
        return validate_supervisor_receipt(
            receipt, profile, mode="monitor", expected_workload=expected_workload,
            expected_arguments=expected_arguments, expected_timeout=expected_timeout)
    if schema == SCHEMA_RECEIPT_RECONSTRUCTED:
        if not diagnostic:
            raise Refusal(
                "monitor_receipt_diagnostic_only",
                "historical reconstructed receipts are diagnostic only and are not live qualification",
                schema=schema)
        normalized = normalize_receipt(receipt, profile)
        return {
            "valid": True,
            "qualified": False,
            "live_qualification": False,
            "diagnostic": True,
            "schema": schema,
            "lease": normalized["lease_name"],
            "phases": normalized["phases"],
            "worker_exit_code": (normalized["worker"] or {}).get("exit_code"),
            "owned_before_execution": "unproven",
            "note": "reconstructed historical receipt; not equivalent to a live monitor qualification",
        }
    if schema != SCHEMA_RECEIPT:
        raise Refusal("monitor_receipt_invalid", f"unsupported monitor receipt schema {schema!r}")
    if receipt.get("decision") != "admit":
        raise Refusal("monitor_receipt_invalid", "monitor receipt did not admit the run")

    lease = receipt.get("lease")
    if not isinstance(lease, dict):
        raise Refusal("monitor_lease_failed", "monitor receipt has no lease record")
    if lease.get("acquired") is not True or lease.get("released") is not True:
        raise Refusal("monitor_lease_failed", "monitor receipt does not prove lease acquire/release",
                      lease=lease.get("name"))
    if rules.get("lease") and lease.get("name") != rules["lease"]:
        raise Refusal("monitor_lease_failed", "monitor receipt lease name does not match",
                      expected=rules["lease"], actual=lease.get("name"))
    if "owned_zero" not in receipt:
        raise Refusal("monitor_owned_missing", "monitor receipt has no owned Job Object result")
    if receipt.get("owned_zero") is not True:
        raise Refusal("monitor_owned_nonzero", "owned Job Object did not reach zero active processes")
    active = receipt.get("owned_job_active_processes_after")
    if isinstance(active, bool) or not isinstance(active, int) or active != 0:
        raise Refusal("monitor_owned_nonzero",
                      "owned Job Object active-process count is missing, malformed or nonzero",
                      active=active)
    timeout = receipt.get("timeout_seconds")
    expected_timeout = (profile.get("supervisor") or {}).get("timeout_seconds")
    if isinstance(timeout, bool) or not isinstance(timeout, int):
        raise Refusal("monitor_timeout_state_missing",
                      "wrapper receipt has no integer timeout_seconds")
    if expected_timeout is not None and timeout != expected_timeout:
        raise Refusal("monitor_timeout_mismatch",
                      "wrapper receipt timeout does not match the fixed supervisor timeout",
                      expected=expected_timeout, actual=timeout)
    if "monitor_exit_code" not in receipt:
        raise Refusal("monitor_exit_missing", "wrapper receipt has no monitor exit code")
    monitor_exit = receipt.get("monitor_exit_code")
    if isinstance(monitor_exit, bool) or not isinstance(monitor_exit, int):
        raise Refusal("monitor_exit_invalid", "monitor exit code is malformed")
    if monitor_exit != 0:
        raise Refusal("monitor_exit_failed", "monitor exit code is not zero", exit_code=monitor_exit)
    if "timed_out" not in receipt:
        raise Refusal("monitor_timeout_state_missing", "wrapper receipt has no timeout state")
    if receipt.get("timed_out") is not False:
        raise Refusal("monitor_timeout", "monitor receipt reports a timeout")
    worker = receipt.get("worker")
    if not isinstance(worker, dict):
        raise Refusal("monitor_worker_missing", "wrapper receipt has no worker record")
    if "exit_code" not in worker:
        raise Refusal("monitor_worker_exit_missing", "worker has no exit code")
    worker_exit = worker.get("exit_code")
    if isinstance(worker_exit, bool) or not isinstance(worker_exit, int):
        raise Refusal("monitor_worker_exit_invalid", "worker exit code is malformed")
    if worker_exit != 0:
        raise Refusal("monitor_worker_failed", "worker exit code is not zero", exit_code=worker_exit)
    if "timed_out" not in worker:
        raise Refusal("monitor_worker_timeout_missing", "worker has no timeout state")
    if worker.get("timed_out") is not False:
        raise Refusal("monitor_worker_timeout", "worker timed out")
    worker_timeout = worker.get("timeout_seconds")
    if worker_timeout is not None:
        if isinstance(worker_timeout, bool) or not isinstance(worker_timeout, int):
            raise Refusal("monitor_worker_timeout_missing",
                          "worker timeout_seconds is malformed")
        if expected_timeout is not None and worker_timeout != expected_timeout:
            raise Refusal("monitor_worker_timeout",
                          "worker timeout does not match the fixed supervisor timeout",
                          expected=expected_timeout, actual=worker_timeout)
    workload = receipt.get("workload")
    worker_workload = worker.get("workload")
    if not isinstance(workload, str) or not workload:
        raise Refusal("monitor_workload_missing", "wrapper receipt has no workload")
    if not isinstance(worker_workload, str) or worker_workload != workload:
        raise Refusal("monitor_workload_mismatch", "worker and monitor workloads disagree")
    if expected_workload is not None and workload.casefold() != expected_workload.casefold():
        raise Refusal("monitor_workload_mismatch", "workload does not match the expected native stage",
                      expected=expected_workload, actual=workload)
    actual_arguments = worker.get("arguments")
    if not isinstance(actual_arguments, str) or not actual_arguments:
        raise Refusal("monitor_arguments_missing", "wrapper receipt has no worker arguments")
    top_arguments = receipt.get("arguments")
    if top_arguments is not None and top_arguments != actual_arguments:
        raise Refusal("monitor_arguments_mismatch",
                      "wrapper receipt top-level and worker arguments disagree")
    arguments_checked = False
    if expected_arguments is not None:
        if actual_arguments != expected_arguments:
            raise Refusal("monitor_arguments_mismatch",
                          "worker arguments do not exactly match the fixed Windows command",
                          expected=expected_arguments, actual=actual_arguments)
        arguments_checked = True

    phases = [item.get("name") for item in (receipt.get("probe_phases") or []) if isinstance(item, dict)]
    if phases != rules["phases"]:
        raise Refusal("monitor_phase_missing",
                      "monitor phases do not show the required idle/load/recovery recurrence",
                      expected=rules["phases"], actual=phases)
    stats = receipt.get("probe_stats")
    if not isinstance(stats, list) or not stats:
        raise Refusal("monitor_lane_missing", "wrapper receipt has no probe lane stats")
    lanes = rules["lanes"]
    seen: dict[str, set[str]] = {phase: set() for phase in phases}
    for stat in stats:
        if not isinstance(stat, dict):
            raise Refusal("monitor_lane_invalid", "probe lane stat is not an object")
        phase = stat.get("phase")
        lane = stat.get("lane")
        if phase not in phases or lane not in lanes:
            raise Refusal("monitor_lane_invalid", "probe lane stat has an unknown phase/lane",
                          phase=phase, lane=lane)
        if lane in seen[phase]:
            raise Refusal("monitor_lane_invalid", "probe lane stat is duplicated",
                          phase=phase, lane=lane)
        seen[phase].add(lane)
        for field in ("timeouts", "errors", "samples"):
            value = stat.get(field)
            if isinstance(value, bool) or not isinstance(value, int):
                raise Refusal("monitor_lane_invalid", f"{phase}/{lane} {field} is missing or malformed",
                              phase=phase, lane=lane, field=field)
        if stat["samples"] < 1:
            raise Refusal("monitor_lane_invalid", f"{phase}/{lane} has no samples", phase=phase, lane=lane)
        if stat["timeouts"] < 0 or stat["errors"] < 0:
            raise Refusal("monitor_lane_invalid", f"{phase}/{lane} has negative counts", phase=phase, lane=lane)
        if stat["timeouts"] > rules.get("max_timeouts", 0):
            raise Refusal("monitor_lane_unhealthy", f"{phase}/{lane} has timeouts", phase=phase, lane=lane)
        if stat["errors"] > rules.get("max_errors", 0):
            raise Refusal("monitor_lane_unhealthy", f"{phase}/{lane} has errors", phase=phase, lane=lane)
        coverage = stat.get("sampled_span_fraction")
        if isinstance(coverage, bool) or not isinstance(coverage, (int, float)) or \
                not math.isfinite(float(coverage)) or not 0.0 <= float(coverage) <= 1.0:
            raise Refusal("monitor_lane_invalid", f"{phase}/{lane} coverage is missing or malformed",
                          phase=phase, lane=lane)
        if stat.get("sufficient_coverage") is not True:
            raise Refusal("monitor_lane_unhealthy", f"{phase}/{lane} coverage is insufficient",
                          phase=phase, lane=lane)
        if float(coverage) < rules.get("min_coverage", 0.0):
            raise Refusal("monitor_lane_unhealthy", f"{phase}/{lane} coverage is low",
                          phase=phase, lane=lane)
    for phase in phases:
        if set(lanes) - seen[phase]:
            raise Refusal("monitor_dual_lane_missing", f"{phase} is missing a probe lane",
                          phase=phase, lanes=sorted(seen[phase]))
    if "sampler_exit_code" in receipt:
        sampler_exit = receipt.get("sampler_exit_code")
        if isinstance(sampler_exit, bool) or not isinstance(sampler_exit, int) or sampler_exit != 0:
            raise Refusal("monitor_sampler_failed", "probe sampler failed")
    if receipt.get("sampler_timed_out") is True:
        raise Refusal("monitor_sampler_failed", "probe sampler timed out")
    return {
        "valid": True,
        "qualified": True,
        "live_qualification": True,
        "diagnostic": False,
        "schema": schema,
        "lease": lease.get("name"),
        "lease_acquired": True,
        "lease_released": True,
        "phases": phases,
        "dual_lanes": list(lanes),
        "owned_zero": True,
        "arguments_checked": arguments_checked,
        "worker_exit_code": worker_exit,
        "owned_before_execution": "unproven",
        "note": "supervisor receipt is valid; owned-before-execution is not proven by this receipt",
    }


def receipt_expected_args(profile: dict[str, Any], base: Path, workload: str,
                          input_root: Path, run_root: Path) -> str:
    name = "native_align" if workload.casefold() == "align" else "native_dense"
    stage = profile["stages"][name]
    context = {
        "python": sys.executable,
        "input": input_root.resolve().as_posix(),
        "align": (run_root / "native" / "align").resolve().as_posix(),
        "dense": (run_root / "native" / "dense").resolve().as_posix(),
    }
    for tool_name in (profile.get("tools") or {}):
        context[f"tool.{tool_name}"] = tool_path(profile, base, tool_name).resolve().as_posix()
    return native_arg_string(stage, context, f"stages.{name}.args")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    validate = sub.add_parser("validate", help="validate a closed fixed profile and its pinned tools")
    validate.add_argument("--profile", type=Path, required=True)
    plan = sub.add_parser("plan", help="derive a plan-only command manifest; never executes")
    plan.add_argument("--profile", type=Path, required=True)
    plan.add_argument("--dataset", required=True)
    plan.add_argument("--scene", required=True)
    plan.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    plan.add_argument("--run-root", type=Path, required=True)
    plan.add_argument("--input-root", type=Path, required=True)
    plan.add_argument("--evaluation-root", type=Path, required=True)
    plan.add_argument("--frames", type=Path)
    plan.add_argument("--admission", type=Path)
    plan.add_argument("--out", type=Path, required=True)
    spec = sub.add_parser("spec", help="derive a runnable synthetic benchmark spec")
    spec.add_argument("--profile", type=Path, required=True)
    spec.add_argument("--dataset", required=True)
    spec.add_argument("--scene", required=True)
    spec.add_argument("--input-root", type=Path, required=True)
    spec.add_argument("--evaluation-root", type=Path, required=True)
    spec.add_argument("--frames", type=Path, required=True)
    spec.add_argument("--reference", type=Path, required=True)
    spec.add_argument("--out", type=Path, required=True)
    check = sub.add_parser("check-receipt", help="validate a recorded monitor receipt")
    check.add_argument("--profile", type=Path, required=True)
    check.add_argument("--receipt", type=Path, required=True)
    check.add_argument("--workload", choices=("align", "reconstruct"))
    check.add_argument("--input-root", type=Path)
    check.add_argument("--run-root", type=Path)
    check.add_argument("--expected-args")
    check.add_argument("--skip-arguments", action="store_true",
                       help="do not derive/compare the fixed worker argument string "
                            "(recorded-receipt audit only)")
    check.add_argument("--expected-timeout", type=int,
                       help="recorded monitor timeout override for audit only")
    check.add_argument("--mode", choices=("monitor", "fixture"), default="monitor",
                       help="monitor is the live contract; fixture is inert rehearsal evidence")
    check.add_argument("--require-nested", action="store_true")
    check.add_argument("--diagnostic", action="store_true",
                       help="accept a historical reconstructed receipt as diagnostic only")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        profile, base = load_profile(args.profile)
        if args.command == "validate":
            tools = check_tools(profile, base)
            result = {"valid": all(item["ok"] for item in tools), "profile_id": profile["profile_id"],
                      "kind": profile["kind"], "execution": profile["execution"], "tools": tools}
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0 if result["valid"] else 2
        if args.command == "plan":
            result = derive_plan(profile, base, args.dataset, args.scene, args.registry.resolve(),
                                 args.run_root, args.input_root, args.evaluation_root,
                                 args.frames, args.admission, args.out)
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0
        if args.command == "spec":
            result = derive_spec(profile, base, args.dataset, args.scene, args.input_root,
                                 args.evaluation_root, args.frames, args.reference,
                                 args.evaluation_root / profile["evaluation"]["truth"])
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0
        if args.command == "check-receipt":
            receipt = load_json(args.receipt, "monitor_receipt_unavailable", "monitor receipt")
            if args.mode == "fixture":
                result = validate_supervisor_receipt(
                    receipt, mode="fixture", require_nested=args.require_nested,
                    expected_arguments=args.expected_args)
                print(json.dumps(result, indent=2, sort_keys=True))
                return 0
            if not args.workload or (not args.skip_arguments and
                                     (args.input_root is None or args.run_root is None)):
                parser.error("monitor receipt check requires --workload and --input-root/--run-root "
                             "unless --skip-arguments is set")
            expected = args.expected_args or (
                None if args.skip_arguments else
                receipt_expected_args(profile, base, args.workload, args.input_root, args.run_root))
            result = validate_monitor_receipt(receipt, profile, expected,
                                              expected_workload=args.workload,
                                              diagnostic=args.diagnostic,
                                              expected_timeout_override=args.expected_timeout)
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0
    except Refusal as exc:
        print(json.dumps({"decision": "refuse", "code": exc.code, "reason": exc.reason,
                          "details": exc.details}, indent=2, sort_keys=True))
        return 2
    except AdmissionRefusal as exc:
        print(json.dumps({"decision": "refuse", "code": exc.code, "reason": exc.reason,
                          "details": exc.details}, indent=2, sort_keys=True))
        return 2
    parser.error("unknown command")
    return 2


if __name__ == "__main__":
    sys.exit(main())
