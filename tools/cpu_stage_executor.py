#!/usr/bin/env python3
"""Closed CPU baseline executor for the fixed COLMAP/OpenMVS stage manifest.

This runner executes exactly one explicitly requested CPU stage of an approved
fixed profile (``stages.cpu_align`` or ``stages.cpu_dense``).  It derives each
argv from the pinned tool entries in the profile, verifies every pinned tool
hash before the first child, verifies the input image identity against an
inference-side frame list, and writes one receipt per stage command.  It stops
at the first nonzero exit or timeout and preserves every prior receipt, log and
output.

There is no implicit combined align+dense path.  ``cpu_dense`` is refused
unless a sealed dense gate produced by the benchmark workflow after **both**
camera gates and the pre-dense revalidation binds this exact attempt, claim,
admission record, input/reference identity, both align trees, both camera
reports, the target dense output and this exact fixed dense command.  The gate
is single-use.  A separate, explicitly synthetic qualification entry in
``cpu_qualification.py`` is the only way to run both stages without the
workflow.

It is not a sandbox and it is not the native supervisor.  It intentionally has
no GPU option, no resume mode and no retry.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from benchmark_profile import (
    Refusal,
    check_tools,
    load_profile,
    render_command,
    sha256_file,
    tool_path,
)
from artifact_identity import tree_digest

SCHEMA_RECEIPT = "arcmesh-cpu-stage-receipt-v1"
SCHEMA_SUMMARY = "arcmesh-cpu-stage-execution-v1"
SCHEMA_FAILURE = "arcmesh-cpu-stage-failure-v1"
SCHEMA_DENSE_GATE = "arcmesh-benchmark-dense-gate-v1"
STAGE_NAMES = ("cpu_align", "cpu_dense")


class StageFailure(Exception):
    def __init__(self, code: str, reason: str, **details: Any) -> None:
        super().__init__(reason)
        self.code = code
        self.reason = reason
        self.details = details


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def load_json(path: Path, code: str, what: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except OSError as exc:
        raise Refusal(code, f"cannot read {what}: {exc}", path=str(path)) from exc
    except json.JSONDecodeError as exc:
        raise Refusal(code, f"{what} is not valid JSON: {exc}", path=str(path)) from exc


def file_count(path: Path) -> int:
    return sum(1 for entry in path.iterdir()) if path.is_dir() else 0


def tree_manifest(root: Path) -> dict[str, Any]:
    root = root.resolve()
    files: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        size = path.stat().st_size
        files.append({
            "path": path.relative_to(root).as_posix(),
            "bytes": size,
            "sha256": sha256_file(path),
        })
    return {
        "root": str(root),
        "file_count": len(files),
        "total_bytes": sum(item["bytes"] for item in files),
        "files": files,
    }


def frame_identity(frames_path: Path, images_dir: Path) -> dict[str, Any]:
    frames = load_json(frames_path, "frames_unavailable", "ordered frames")
    if not isinstance(frames, list) or not frames or \
            not all(isinstance(item, str) and item for item in frames):
        raise Refusal("frames_invalid", "frames must be a non-empty string array",
                      path=str(frames_path))
    if len(set(frames)) != len(frames):
        raise Refusal("frames_invalid", "frames contains duplicates", path=str(frames_path))
    if not images_dir.is_dir():
        raise Refusal("input_missing", f"input images directory is missing: {images_dir}")
    names = sorted(entry.name for entry in images_dir.iterdir() if entry.is_file())
    missing = sorted(set(frames) - set(names))
    extra = sorted(set(names) - set(frames))
    if missing or extra:
        raise Refusal(
            "input_frame_mismatch",
            "input image names do not match the inference-side ordered frame set",
            missing=missing, extra=extra, path=str(images_dir))
    return {
        "frames": frames,
        "count": len(frames),
        "frames_sha256": hashlib.sha256(canonical_json(frames).encode("utf-8")).hexdigest(),
        "images_dir": str(images_dir.resolve()),
    }


def stage_commands(stage: dict[str, Any], context: dict[str, str], where: str) -> list[list[str]]:
    source = stage.get("commands")
    if source is None:
        source = [stage["command"]]
    return [render_command(command, context, where) for command in source]


def command_name(command: list[str]) -> str:
    if len(command) >= 2 and Path(command[0]).name.casefold() in {"python", "python.exe"}:
        return Path(command[1]).stem
    return Path(command[0]).stem


def selection_scan(root: Path) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    if not root.is_dir():
        return candidates
    for entry in sorted(root.iterdir(), key=lambda item: item.name):
        if not entry.is_dir():
            continue
        images = 0
        text_images = entry / "images.txt"
        binary_images = entry / "images.bin"
        if text_images.is_file():
            for line in text_images.read_text(
                    encoding="utf-8", errors="replace").splitlines():
                if not line or line.lstrip().startswith("#"):
                    continue
                parts = line.split()
                if len(parts) >= 10 and parts[-1].casefold().endswith(
                        (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")):
                    images += 1
        elif binary_images.is_file():
            with binary_images.open("rb") as stream:
                header = stream.read(8)
            if len(header) == 8:
                images = int.from_bytes(header, "little")
        else:
            continue
        points = 0
        points_text = entry / "points3D.txt"
        points_binary = entry / "points3D.bin"
        if points_text.is_file():
            points = sum(1 for line in points_text.read_text(
                encoding="utf-8", errors="replace").splitlines()
                if line and not line.lstrip().startswith("#"))
        elif points_binary.is_file():
            with points_binary.open("rb") as stream:
                header = stream.read(8)
            if len(header) == 8:
                points = int.from_bytes(header, "little")
        candidates.append({
            "name": entry.name,
            "path": str(entry.resolve()),
            "images": images,
            "points": points,
            "format": "text" if text_images.is_file() else "binary",
        })
    return candidates


def choose_component(candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not candidates:
        return None
    return sorted(candidates, key=lambda item: (
        -item["images"], -item["points"], item["name"]))[0]


def run_command(
    argv: list[str],
    cwd: Path,
    receipt_dir: Path,
    stage: str,
    index: int,
    timeout: int,
) -> dict[str, Any]:
    name = f"{index:02d}-{command_name(argv)}"
    logs = receipt_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    stdout_path = logs / f"{stage}-{name}.stdout.txt"
    stderr_path = logs / f"{stage}-{name}.stderr.txt"
    started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    started = time.monotonic()
    timed_out = False
    exit_code: int | None = None
    error = ""
    try:
        with stdout_path.open("w", encoding="utf-8") as stdout, \
                stderr_path.open("w", encoding="utf-8") as stderr:
            stdout.write("$ " + subprocess.list2cmdline(argv) + "\n")
            stdout.flush()
            try:
                completed = subprocess.run(
                    argv, cwd=str(cwd), stdout=stdout, stderr=stderr,
                    timeout=timeout, check=False)
                exit_code = completed.returncode
            except subprocess.TimeoutExpired:
                timed_out = True
                exit_code = -9
                error = f"timeout after {timeout}s"
            except OSError as exc:
                exit_code = -2
                error = f"could not start: {exc}"
    except OSError as exc:
        exit_code = -3
        error = f"cannot write stage logs: {exc}"
    seconds = round(time.monotonic() - started, 6)
    receipt = {
        "schema": SCHEMA_RECEIPT,
        "stage": stage,
        "index": index,
        "name": command_name(argv),
        "argv": argv,
        "cwd": str(cwd.resolve()),
        "started_utc": started_utc,
        "seconds": seconds,
        "timed_out": timed_out,
        "exit_code": exit_code,
        "error": error,
        "stdout": str(stdout_path),
        "stderr": str(stderr_path),
        "stdout_sha256": sha256_file(stdout_path) if stdout_path.is_file() else None,
        "stderr_sha256": sha256_file(stderr_path) if stderr_path.is_file() else None,
    }
    receipt_path = receipt_dir / f"{stage}-{name}.receipt.json"
    atomic_write_json(receipt_path, receipt)
    receipt["receipt"] = str(receipt_path)
    if timed_out:
        raise StageFailure("stage_timeout", f"{stage} command {index} timed out",
                           receipt=receipt)
    if exit_code != 0:
        raise StageFailure("stage_failed", f"{stage} command {index} exited {exit_code}",
                           receipt=receipt)
    return receipt


def run_stage(
    profile: dict[str, Any],
    stage_name: str,
    context: dict[str, str],
    receipt_dir: Path,
    timeout: int,
    stage_root: Path,
) -> dict[str, Any]:
    stage = profile["stages"][stage_name]
    for directory in stage.get("prepare_dirs") or []:
        rendered = render_command([directory], context, f"stages.{stage_name}.prepare_dirs")[0]
        Path(rendered).mkdir(parents=True, exist_ok=True)
    if not stage_root.exists():
        stage_root.mkdir(parents=True)
    commands = stage_commands(stage, context, f"stages.{stage_name}.commands")
    select = stage.get("select")
    receipts: list[dict[str, Any]] = []
    selected_component = None
    for index, command in enumerate(commands):
        if select is not None and index == int(select["after_command"]) + 1:
            selection = run_selection(select, context, stage_name, receipt_dir)
            selected_component = selection["selected"]
            bind = render_command([select["bind"]], context, f"stages.{stage_name}.select.bind")[0]
            selected = selected_component["path"]
            for later in commands[index:]:
                for position, argument in enumerate(later):
                    later[position] = argument.replace(bind, selected)
        receipts.append(run_command(command, stage_root, receipt_dir, stage_name, index, timeout))
    if select is not None and selected_component is None:
        raise StageFailure("selection_missing", f"{stage_name} never recorded a model selection",
                           stage=stage_name)
    summary = {
        "schema": SCHEMA_SUMMARY,
        "stage": stage_name,
        "commands": receipts,
        "prepare_dirs": [render_command([item], context, stage_name)[0]
                         for item in stage.get("prepare_dirs") or []],
        "selection": selected_component,
        "tree": tree_manifest(stage_root),
        "tree_sha256": tree_digest(stage_root),
        "artifact": render_command([stage["artifact"]], context, stage_name)[0]
        if stage.get("artifact") else None,
        "artifact_sha256": sha256_file(Path(render_command(
            [stage["artifact"]], context, stage_name)[0]))
        if stage.get("artifact") else None,
    }
    atomic_write_json(receipt_dir / f"{stage_name}-summary.json", summary)
    return summary


def run_selection(
    select: dict[str, Any],
    context: dict[str, str],
    stage_name: str,
    receipt_dir: Path,
) -> dict[str, Any]:
    root = Path(render_command([select["root"]], context, f"stages.{stage_name}.select.root")[0])
    candidates = selection_scan(root)
    chosen = choose_component(candidates)
    if chosen is None:
        raise StageFailure(
            "no_colmap_model",
            f"{stage_name} produced no text model under {root}",
            stage=stage_name, root=str(root), candidates=candidates)
    receipt = {
        "schema": "arcmesh-cpu-model-selection-v1",
        "stage": stage_name,
        "root": str(root),
        "rule": "largest registered component: images desc, points desc, name asc",
        "candidates": candidates,
        "selected": chosen,
    }
    path = receipt_dir / f"{stage_name}-selection.receipt.json"
    atomic_write_json(path, receipt)
    receipt["receipt"] = str(path)
    return receipt


def _gate_seal(document: dict[str, Any]) -> str:
    payload = {key: value for key, value in document.items() if key != "gate_sha256"}
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def _require_file(path: Path, expected_sha256: str, code: str, what: str) -> None:
    if not path.is_file():
        raise Refusal(code, f"{what} is missing: {path}", path=str(path))
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise Refusal(code, f"{what} hash changed", path=str(path),
                      expected=expected_sha256, actual=actual)


def _check_camera_metrics(name: str, metrics: dict[str, Any], gates: dict[str, Any],
                          expected_count: int) -> None:
    if not isinstance(metrics, dict):
        raise Refusal("dense_gate_camera_invalid", f"arm {name} camera metrics are missing")
    registered = metrics.get("registered_images")
    reference = metrics.get("reference_images")
    if registered != expected_count or reference != expected_count or \
            registered < gates["registered_images_min"]:
        raise Refusal("dense_gate_camera_failed",
                      f"arm {name} did not register the full frame set",
                      arm=name, registered=registered, expected=expected_count)
    for field, limit_field in (("focal_error_pct", "focal_error_pct_max"),
                               ("principal_point_error_px", "principal_point_error_px_max"),
                               ("center_rms_mm", "center_rms_mm_max"),
                               ("rotation_p90_deg", "rotation_p90_deg_max")):
        value = metrics.get(field)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            raise Refusal("dense_gate_camera_invalid",
                          f"arm {name} metric {field} is missing or malformed", arm=name)
        if value > gates[limit_field]:
            raise Refusal("dense_gate_camera_failed",
                          f"arm {name} metric {field} exceeds the fixed gate",
                          arm=name, field=field, value=value, limit=gates[limit_field])


def validate_dense_gate(
    gate_path: Path,
    profile: dict[str, Any],
    profile_path: Path,
    input_root: Path,
    frames: dict[str, Any],
    align_root: Path,
    dense_root: Path,
) -> dict[str, Any]:
    """Verify the workflow's sealed both-arm gate before any dense child."""
    document = load_json(gate_path, "dense_gate_unavailable", "dense gate")
    if not isinstance(document, dict) or document.get("schema") != SCHEMA_DENSE_GATE:
        raise Refusal("dense_gate_invalid",
                      f"dense gate schema must be {SCHEMA_DENSE_GATE!r}")
    if document.get("decision") != "pass":
        raise Refusal("dense_gate_refused", "dense gate did not admit the run",
                      reasons=document.get("reasons"))
    claimed = document.get("gate_sha256")
    if not isinstance(claimed, str) or claimed != _gate_seal(document):
        raise Refusal("dense_gate_tampered", "dense gate seal does not match its content")
    target = document.get("target")
    if not isinstance(target, dict):
        raise Refusal("dense_gate_invalid", "dense gate has no target")
    if target.get("dense") != str(dense_root.resolve()):
        raise Refusal("dense_gate_mismatch", "dense gate targets a different dense output",
                      expected=target.get("dense"), actual=str(dense_root.resolve()))
    command = target.get("command")
    if not isinstance(command, list) or not command or \
            not all(isinstance(item, str) for item in command):
        raise Refusal("dense_gate_invalid", "dense gate target command is missing")
    if target.get("command_sha256") != hashlib.sha256(
            canonical_json(command).encode("utf-8")).hexdigest():
        raise Refusal("dense_gate_tampered", "dense gate target command hash differs")
    for option, expected in (("--dense", str(dense_root.resolve())),
                             ("--align", str(align_root.resolve())),
                             ("--input-root", str(input_root.resolve())),
                             ("--stage", "cpu_dense"),
                             ("--profile", str(profile_path.resolve()))):
        values = [command[index + 1] for index, item in enumerate(command[:-1])
                  if item == option]
        if values != [expected]:
            raise Refusal("dense_gate_mismatch",
                          f"dense gate target command does not bind {option}",
                          option=option, expected=expected, actual=values)
    profile_info = target.get("profile")
    if profile_info is not None:
        if profile_info.get("path") != str(profile_path.resolve()) or \
                profile_info.get("sha256") != sha256_file(profile_path):
            raise Refusal("dense_gate_mismatch",
                          "dense gate does not bind this exact fixed profile")
    input_info = document.get("input")
    if not isinstance(input_info, dict):
        raise Refusal("dense_gate_invalid", "dense gate has no input identity")
    if input_info.get("root") != str(input_root.resolve()):
        raise Refusal("dense_gate_mismatch", "dense gate names a different input root")
    if input_info.get("tree_sha256") != tree_digest(input_root):
        raise Refusal("dense_gate_mismatch", "input tree changed after the dense gate")
    if input_info.get("frames") != frames["frames"] or \
            input_info.get("frames_sha256") != frames["frames_sha256"]:
        raise Refusal("dense_gate_mismatch", "dense gate names a different frame identity")
    reference_info = document.get("reference")
    if not isinstance(reference_info, dict):
        raise Refusal("dense_gate_invalid", "dense gate has no reference identity")
    reference_path = Path(reference_info.get("path", ""))
    _require_file(reference_path, reference_info.get("sha256"),
                  "dense_gate_mismatch", "reference cameras")
    reference = load_json(reference_path, "dense_gate_mismatch", "reference cameras")
    selected = reference.get("selected_frames")
    selected_sha = hashlib.sha256(canonical_json(selected).encode("utf-8")).hexdigest()
    if selected != frames["frames"] or selected_sha != frames["frames_sha256"] or \
            reference_info.get("names_sha256") != selected_sha or \
            reference_info.get("image_count") != len(selected):
        raise Refusal("dense_gate_mismatch",
                      "reference frame identity does not match the input frame set")
    expected_count = len(selected)
    for section, required in (("spec", ("path", "sha256")),
                              ("lock", ("path", "sha256")),
                              ("admission", ("path", "sha256", "record_sha256"))):
        info = document.get(section)
        if not isinstance(info, dict) or any(field not in info for field in required):
            raise Refusal("dense_gate_invalid", f"dense gate {section} identity is incomplete")
        _require_file(Path(info["path"]), info["sha256"],
                      "dense_gate_mismatch", section)
    admission = load_json(Path(document["admission"]["path"]), "dense_gate_mismatch",
                          "admission record")
    if admission.get("record_sha256") != document["admission"]["record_sha256"]:
        raise Refusal("dense_gate_mismatch", "admission record seal differs from the gate")
    claim_info = document.get("claim")
    if not isinstance(claim_info, dict):
        raise Refusal("dense_gate_invalid", "dense gate has no claim identity")
    claim_path = Path(claim_info.get("path", ""))
    _require_file(claim_path, claim_info.get("file_sha256"),
                  "dense_gate_mismatch", "attempt claim")
    claim = load_json(claim_path, "dense_gate_mismatch", "attempt claim")
    if claim.get("claim_key") != claim_info.get("key") or \
            claim.get("attempt_id") != claim_info.get("attempt_id") or \
            claim.get("claim_sha256") != claim_info.get("record_sha256") or \
            claim.get("canonical") != claim_info.get("canonical"):
        raise Refusal("dense_gate_mismatch", "attempt claim differs from the gate")
    arms = document.get("arms")
    if not isinstance(arms, list) or len(arms) < 2:
        raise Refusal("dense_gate_invalid", "dense gate must bind both arms")
    seen: set[str] = set()
    gates = document.get("camera_gates")
    if not isinstance(gates, dict):
        raise Refusal("dense_gate_invalid", "dense gate has no camera gates")
    profile_gates = profile.get("camera_admission", {}).get("gates")
    if gates != profile_gates:
        raise Refusal("dense_gate_mismatch",
                      "dense gate camera gates differ from the fixed profile gates")
    for arm in arms:
        if not isinstance(arm, dict) or arm.get("name") in seen:
            raise Refusal("dense_gate_invalid", "dense gate arm rows are invalid or duplicated")
        name = arm["name"]
        seen.add(name)
        align_info = arm.get("align")
        camera_info = arm.get("camera")
        if not isinstance(align_info, dict) or not isinstance(camera_info, dict):
            raise Refusal("dense_gate_invalid", f"dense gate arm {name} is incomplete")
        align_path = Path(align_info.get("path", ""))
        if not align_path.is_dir() or tree_digest(align_path) != align_info.get("tree_sha256"):
            raise Refusal("dense_gate_mismatch", f"align tree changed for arm {name}",
                          arm=name)
        if name == target.get("arm") and align_path.resolve() != align_root.resolve():
            raise Refusal("dense_gate_mismatch", "dense gate target arm align path differs")
        _require_file(Path(align_info.get("receipt", "")),
                      align_info.get("receipt_sha256"),
                      "dense_gate_mismatch", f"align receipt for {name}")
        _require_file(Path(camera_info.get("report", "")),
                      camera_info.get("report_sha256"),
                      "dense_gate_mismatch", f"camera report for {name}")
        _check_camera_metrics(name, camera_info.get("metrics"), gates, expected_count)
    if target.get("arm") not in seen:
        raise Refusal("dense_gate_invalid", "dense gate target arm is not one of the arms")
    marker = Path(str(gate_path) + ".consumed")
    return {
        "path": str(gate_path.resolve()),
        "gate_sha256": claimed,
        "file_sha256": sha256_file(gate_path),
        "claim_key": claim_info["key"],
        "attempt_id": claim_info["attempt_id"],
        "target_command_sha256": target["command_sha256"],
        "consumed_marker": str(marker),
    }


def check_dense_gate_unused(gate: dict[str, Any]) -> None:
    marker = Path(gate["consumed_marker"])
    if marker.exists():
        raise Refusal("dense_gate_replayed",
                      "this dense gate was already consumed by a dense dispatch",
                      path=str(marker))


def consume_dense_gate(gate: dict[str, Any]) -> None:
    marker = Path(gate["consumed_marker"])
    try:
        descriptor = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise Refusal("dense_gate_replayed",
                      "this dense gate was already consumed by a dense dispatch",
                      path=str(marker)) from exc
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(json.dumps({"gate_sha256": gate["gate_sha256"],
                                     "consumed_utc": time.strftime(
                                         "%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
    except OSError as exc:
        raise Refusal("dense_gate_write_failed",
                      f"cannot record dense gate consumption: {exc}", path=str(marker)) from exc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="execute one explicitly requested fixed CPU stage")
    run.add_argument("--profile", type=Path, required=True)
    run.add_argument("--stage", choices=STAGE_NAMES, required=True,
                     help="cpu_align or cpu_dense; there is no implicit combined stage")
    run.add_argument("--input-root", type=Path, required=True)
    run.add_argument("--align", type=Path, required=True)
    run.add_argument("--dense", type=Path, required=True)
    run.add_argument("--frames", type=Path, required=True,
                     help="inference-side ordered frame list")
    run.add_argument("--receipt-dir", type=Path, required=True)
    run.add_argument("--gate-receipt", type=Path,
                     help="required for cpu_dense: the workflow's sealed both-arm gate")
    run.add_argument("--timeout-seconds", type=int, default=1800)
    run.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if args.timeout_seconds < 1 or args.timeout_seconds > 86400:
        parser.error("--timeout-seconds must be 1..86400")
    try:
        profile_path = args.profile.resolve()
        profile, base = load_profile(profile_path)
        if any(name not in (profile.get("stages") or {}) for name in STAGE_NAMES):
            raise Refusal("profile_invalid", "the profile must define cpu_align and cpu_dense stages")
        for name in STAGE_NAMES:
            if profile["stages"][name].get("side") != "inference":
                raise Refusal("profile_invalid", f"{name} must be an inference stage")
        if args.stage != "cpu_dense" and args.gate_receipt is not None:
            raise Refusal("dense_gate_not_applicable",
                          "a dense gate may only be presented to cpu_dense")
        if args.stage == "cpu_dense" and args.gate_receipt is None:
            raise Refusal("dense_gate_required",
                          "cpu_dense requires the workflow's sealed both-arm dense gate")
        tool_status = check_tools(profile, base)
        if not all(item["ok"] for item in tool_status):
            raise Refusal("profile_tool_mismatch", "pinned tool hashes do not match",
                          tools=tool_status)
        images_name = (profile.get("input") or {}).get("images", "images")
        images_dir = args.input_root / images_name
        identity = frame_identity(args.frames.resolve(), images_dir)
        context = {
            "python": sys.executable,
            "input": args.input_root.resolve().as_posix(),
            "align": args.align.resolve().as_posix(),
            "dense": args.dense.resolve().as_posix(),
            "run": args.receipt_dir.resolve().parent.as_posix(),
        }
        for name in (profile.get("tools") or {}):
            context[f"tool.{name}"] = tool_path(profile, base, name).as_posix()
        stage = profile["stages"][args.stage]
        for directory in stage.get("prepare_dirs") or []:
            render_command([directory], context, f"stages.{args.stage}.prepare_dirs")
        commands = stage_commands(stage, context, f"stages.{args.stage}.commands")
        if stage.get("select") is not None:
            render_command([stage["select"]["root"]], context,
                           f"stages.{args.stage}.select.root")
            render_command([stage["select"]["bind"]], context,
                           f"stages.{args.stage}.select.bind")
        stage_root = args.align if args.stage == "cpu_align" else args.dense
        gate = None
        if args.stage == "cpu_dense":
            gate = validate_dense_gate(
                args.gate_receipt.resolve(), profile, profile_path,
                args.input_root.resolve(), identity, args.align.resolve(),
                args.dense.resolve())
            check_dense_gate_unused(gate)
        if stage_root.exists() and any(stage_root.iterdir()):
            raise Refusal("stage_root_not_fresh",
                          f"{args.stage} output root is not empty: {stage_root}",
                          path=str(stage_root))
        if gate is not None:
            consume_dense_gate(gate)
        args.receipt_dir.mkdir(parents=True, exist_ok=True)
        started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        try:
            summary = run_stage(profile, args.stage, context, args.receipt_dir,
                                args.timeout_seconds, stage_root)
        except StageFailure as exc:
            failure = {
                "schema": SCHEMA_FAILURE,
                "decision": "fail",
                "code": exc.code,
                "reason": exc.reason,
                "stage": exc.details.get("stage") or
                         (exc.details.get("receipt") or {}).get("stage"),
                "details": exc.details,
                "profile_id": profile["profile_id"],
                "started_utc": started,
                "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            failure["failure_sha256"] = hashlib.sha256(
                canonical_json(failure).encode("utf-8")).hexdigest()
            atomic_write_json(args.receipt_dir / "failure.json", failure)
            print(json.dumps(failure, indent=2, sort_keys=True))
            return 1
        result = {
            "schema": "arcmesh-cpu-stage-run-v1",
            "decision": "complete",
            "profile_id": profile["profile_id"],
            "requested_stage": args.stage,
            "stages": [summary],
            "input_identity": identity,
            "tool_status": tool_status,
            "gate": gate,
            "started_utc": started,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        atomic_write_json(args.receipt_dir / "run.json", result)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    except Refusal as exc:
        print(json.dumps({"decision": "refuse", "code": exc.code, "reason": exc.reason,
                          "details": exc.details}, indent=2, sort_keys=True))
        return 2


if __name__ == "__main__":
    sys.exit(main())
