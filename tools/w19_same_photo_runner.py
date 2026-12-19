#!/usr/bin/env python3
"""Run the W19 closed-surface same-photo control.

Order is fixed and fail-closed:

1. verify the sealed control, profile, tools, input/evaluation split;
2. run the fixed CPU SIMPLE_PINHOLE align, camera gate, dense and full-truth
   surface score; if CPU fails, stop before any native child;
3. run the fixed native A770 align through the approved supervisor route,
   validate the supervisor receipt and the live whole-camera guard, then the
   native camera gate; if either fails, stop before native dense;
4. run the fixed native dense, then score the full untouched closed truth;
5. only after a geometry pass, run the CPU Preserve handoff and Blender GLB
   validation.

Both inference arms read exactly the same input/images and frames.json.  The
reference cameras and truth mesh live only under evaluation/ and are read only
by the post-inference camera/scoring stages.  This is a synthetic control, not
a real, held-out or release claim.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import benchmark_profile as profiles  # noqa: E402
import cpu_stage_executor as executor  # noqa: E402
import native_qualification as nq  # noqa: E402
from artifact_identity import canonical_json, sha256_file, tree_digest  # noqa: E402
from score_w2_mesh import read_ply  # noqa: E402

SCHEMA_CONTROL = "arcmesh-w19-closed-surface-control-v1"
SCHEMA_RUN = "arcmesh-w19-same-photo-run-v1"
CAMERA_REPORT = TOOLS / "camera_report.py"
SURFACE_SCORE = TOOLS / "surface_score.py"
CAPTURE_SCREEN = TOOLS / "capture_screen.py"
GENERATOR = TOOLS / "w19_closed_surface_control.py"
W18_HELPER = TOOLS / "full_surface_control.py"
RENDERER = TOOLS / "synthetic_cpu_fixture.py"
NATIVE_QUALIFICATION_PROFILE = TOOLS / "benchmark_profiles" / "native-synthetic-a770-qualification-v1.json"
CAMERA_GATES = {
    "registered_images_min": 64,
    "focal_error_pct_max": 10.0,
    "principal_point_error_px_max": 80.0,
    "center_rms_mm_max": 5.0,
    "rotation_p90_deg_max": 2.0,
}
CPU_SURFACE_FLOOR = {"f5_min": 0.85, "accuracy_p90_max_mm": 10.0}
NATIVE_SURFACE_GATES = {"tau_mm": 5.0, "cap_mm": 30.0,
                        "recall_min": 0.95, "accuracy_p90_max_mm": 10.0,
                        "samples": 3000, "seed": 12345}
NATIVE_TIMEOUT_SECONDS = 1800
NATIVE_OUTER_SECONDS = 2160
CANONICAL_LEASE = "Global\\ARCMeshW4MonitoredJobLease"
W18_ROOT = Path("D:/ARCMesh/W18-surface-attribution-20261210T173500Z")


class RunRefusal(RuntimeError):
    def __init__(self, code: str, reason: str, **details: Any) -> None:
        super().__init__(reason)
        self.code = code
        self.reason = reason
        self.details = details


def _load_json(path: Path, what: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as error:
        raise RunRefusal("json_invalid", f"cannot read {what}: {error}",
                         path=str(path)) from error


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")


def _seal(document: dict[str, Any], field: str) -> dict[str, Any]:
    document[field] = hashlib.sha256(
        canonical_json({key: value for key, value in document.items()
                        if key != field}).encode("utf-8")).hexdigest()
    return document


def _verify_seal(document: dict[str, Any], field: str) -> None:
    expected = hashlib.sha256(
        canonical_json({key: value for key, value in document.items()
                        if key != field}).encode("utf-8")).hexdigest()
    if document.get(field) != expected:
        raise RunRefusal("control_tampered", f"{field} does not match the control content")


def load_control(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if path.is_dir():
        path = path / "control.json"
    document = _load_json(path, "control manifest")
    if not isinstance(document, dict) or document.get("schema") != SCHEMA_CONTROL:
        raise RunRefusal("control_invalid", f"control schema must be {SCHEMA_CONTROL!r}")
    _verify_seal(document, "control_sha256")
    if document.get("kind") != "synthetic_closed_surface_control":
        raise RunRefusal("control_invalid", "control kind is not synthetic_closed_surface_control")
    if document.get("expected") != "positive":
        raise RunRefusal("control_invalid", "W19 requires the positive closed-surface control")
    if document.get("generator") != "tools/w19_closed_surface_control.py" or \
            document.get("generator_sha256") != sha256_file(GENERATOR):
        raise RunRefusal("control_generator_mismatch",
                         "control generator identity does not match")
    if document.get("renderer") != "tools/synthetic_cpu_fixture.py" or \
            document.get("renderer_sha256") != sha256_file(RENDERER):
        raise RunRefusal("control_renderer_mismatch",
                         "control renderer identity does not match")
    helper = document.get("w18_helper") or {}
    if helper.get("sha256") != sha256_file(W18_HELPER):
        raise RunRefusal("control_helper_mismatch",
                         "W18 read-only helper identity does not match")
    profile_path = Path(document["profile"]["path"]).resolve()
    if not profile_path.is_file() or \
            sha256_file(profile_path) != document["profile"]["sha256"]:
        raise RunRefusal("control_profile_mismatch",
                         "control profile identity does not match")
    input_info = document["input"]
    input_root = Path(input_info["root"]).resolve()
    if not input_root.is_dir() or tree_digest(input_root) != input_info["tree_sha256"]:
        raise RunRefusal("control_input_changed", "control input tree changed")
    frames = _load_json(input_root / input_info["frames"], "control frames")
    if not isinstance(frames, list) or not frames or \
            hashlib.sha256(canonical_json(frames).encode("utf-8")).hexdigest() != \
            input_info["frames_sha256"]:
        raise RunRefusal("control_input_changed", "control frame list changed")
    if len(frames) != CAMERA_GATES["registered_images_min"]:
        raise RunRefusal("control_invalid",
                         "control frame count differs from the frozen 64-view gate")
    evaluation = document["evaluation"]
    reference = Path(evaluation["reference"]).resolve()
    truth = Path(evaluation["truth"]).resolve()
    if not reference.is_file() or sha256_file(reference) != evaluation["reference_sha256"]:
        raise RunRefusal("control_evaluation_changed", "control reference changed")
    if not truth.is_file() or sha256_file(truth) != evaluation["truth_sha256"]:
        raise RunRefusal("control_evaluation_changed", "control truth changed")
    reference_doc = _load_json(reference, "control reference")
    if reference_doc.get("selected_frames") != frames:
        raise RunRefusal("control_frame_mismatch",
                         "reference selected_frames differ from input frames")
    return {"path": path, "document": document, "profile": profile_path,
            "input_root": input_root, "frames": frames, "reference": reference,
            "truth": truth, "reference_doc": reference_doc}


def camera_gate(report: dict[str, Any], arm: str, expected: int) -> dict[str, Any]:
    if not isinstance(report, dict) or \
            report.get("schema") != "arcmesh-camera-admission-report-v1":
        raise RunRefusal("camera_report_invalid", "camera report schema is wrong")
    if report.get("arm") != arm:
        raise RunRefusal("camera_report_invalid", f"camera report arm must be {arm!r}")
    failed = []
    if report.get("registered_images") != expected or \
            report.get("reference_images") != expected or \
            report.get("registered_images", 0) < CAMERA_GATES["registered_images_min"]:
        failed.append("registered_images")
    for field, limit in (("focal_error_pct", "focal_error_pct_max"),
                         ("principal_point_error_px", "principal_point_error_px_max"),
                         ("center_rms_mm", "center_rms_mm_max"),
                         ("rotation_p90_deg", "rotation_p90_deg_max")):
        value = report.get(field)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or \
                value < 0 or value > CAMERA_GATES[limit]:
            failed.append(field)
    metrics = {key: report.get(key) for key in (
        "registered_images", "reference_images", "focal_error_pct",
        "principal_point_error_px", "center_rms_mm", "rotation_p90_deg",
        "camera_model", "missing_frames", "align_receipt_sha256")}
    return {"decision": "pass" if not failed else "fail",
            "metrics": metrics, "gates": dict(CAMERA_GATES),
            "failed_gates": failed, "report": report}


def _run_command(argv: list[str], cwd: Path, log_stem: Path, timeout: int,
                 env: dict[str, str] | None = None) -> dict[str, Any]:
    log_stem.parent.mkdir(parents=True, exist_ok=True)
    stdout_path = log_stem.with_suffix(".stdout.txt")
    stderr_path = log_stem.with_suffix(".stderr.txt")
    started = time.monotonic()
    with stdout_path.open("w", encoding="utf-8") as stdout, \
            stderr_path.open("w", encoding="utf-8") as stderr:
        completed = subprocess.run(argv, cwd=str(cwd), stdout=stdout,
                                   stderr=stderr, timeout=timeout,
                                   check=False, env=env)
    return {
        "argv": argv,
        "exit": completed.returncode,
        "seconds": round(time.monotonic() - started, 3),
        "stdout": str(stdout_path),
        "stderr": str(stderr_path),
        "stdout_sha256": sha256_file(stdout_path),
        "stderr_sha256": sha256_file(stderr_path),
    }


def _environment() -> dict[str, str]:
    env = nq.runtime_environment()
    return env


def _cpu_environment() -> dict[str, str]:
    env = dict(os.environ)
    prefixes = [
        str(ROOT / ".tools" / "opencv-4.10.0" / "opencv" / "build" / "x64" / "vc16" / "bin"),
        "C:/Program Files (x86)/Intel/oneAPI/2026.1/bin",
    ]
    prefixes = [path for path in prefixes if Path(path).is_dir()]
    if prefixes:
        env["PATH"] = os.pathsep.join(prefixes + [env.get("PATH", "")])
    return env


def _profile_context(profile: dict[str, Any], base: Path, root: Path,
                     control: dict[str, Any]) -> dict[str, str]:
    context = {
        "python": sys.executable,
        "input": control["input_root"].as_posix(),
        "align": (root / "align").as_posix(),
        "dense": (root / "dense").as_posix(),
        "run": root.as_posix(),
        "preserve": (root / "preserve" / "run").as_posix(),
        "reference": control["reference"].as_posix(),
        "truth": control["truth"].as_posix(),
        "comparison_manifest": (root / "comparison-manifest.json").as_posix(),
        "comparison_out": (root / "comparison").as_posix(),
        "camera_report": (root / "camera-report.json").as_posix(),
    }
    for name in profile.get("tools") or {}:
        context[f"tool.{name}"] = profiles.tool_path(profile, base, name).as_posix()
    context["build_dir"] = profiles.tool_path(
        profile, base, (profile.get("supervisor") or {}).get("build_dir_from", "native_cli")).parent.as_posix()
    context["workload"] = ""
    context["lease"] = CANONICAL_LEASE
    return context


def _cpu_commands(profile: dict[str, Any], base: Path, root: Path,
                  control: dict[str, Any]) -> dict[str, Any]:
    context = _profile_context(profile, base, root, control)
    align_context = dict(context, workload="Align")
    dense_context = dict(context, workload="Reconstruct")
    align = executor.stage_commands(profile["stages"]["cpu_align"], align_context,
                                    "stages.cpu_align.commands")
    dense = executor.stage_commands(profile["stages"]["cpu_dense"], dense_context,
                                    "stages.cpu_dense.commands")
    return {"align": align, "dense": dense}


def _native_commands(profile: dict[str, Any], base: Path, root: Path,
                     control: dict[str, Any]) -> dict[str, Any]:
    context = _profile_context(profile, base, root, control)
    native_root = root / "native"
    context.update({
        "align": (native_root / "align").as_posix(),
        "dense": (native_root / "dense").as_posix(),
        "run": native_root.as_posix(),
    })
    align_context = dict(context, workload="Align")
    dense_context = dict(context, workload="Reconstruct")
    align_args = profiles.native_arg_string(profile["stages"]["native_align"],
                                            align_context, "stages.native_align.args")
    dense_args = profiles.native_arg_string(profile["stages"]["native_dense"],
                                            dense_context, "stages.native_dense.args")
    align_context["native_args"] = align_args
    dense_context["native_args"] = dense_args
    align_supervisor = profiles.render_command(
        profile["stages"]["native_align"]["command"], align_context,
        "stages.native_align.command")
    dense_supervisor = profiles.render_command(
        profile["stages"]["native_dense"]["command"], dense_context,
        "stages.native_dense.command")
    return {"align_args": align_args, "dense_args": dense_args,
            "align_supervisor": align_supervisor,
            "dense_supervisor": dense_supervisor}


def _camera_report(root: Path, control: dict[str, Any], model: Path,
                   arm: str, log_stem: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    out = root / f"camera-report-{arm}.json"
    receipt = model / "points3D.txt" if (model / "points3D.txt").is_file() else \
        model / "colmap" / "sparse-txt-1" / "points3D.txt"
    command = [
        sys.executable, str(CAMERA_REPORT),
        "--model", str(model),
        "--reference", str(control["reference"]),
        "--out", str(out), "--arm", arm,
        "--receipt", str(receipt),
    ]
    completed = _run_command(command, ROOT, log_stem, 300)
    if completed["exit"] != 0 or not out.is_file():
        raise RunRefusal("camera_report_failed", "camera report did not complete",
                         receipt=completed)
    report = _load_json(out, "camera report")
    gate = camera_gate(report, arm, len(control["frames"]))
    gate["report_path"] = str(out)
    gate["report_sha256"] = sha256_file(out)
    gate["receipt_path"] = str(receipt)
    gate["receipt_sha256"] = sha256_file(receipt) if receipt.is_file() else None
    gate["receipt"] = completed
    return gate, report


def _score(root: Path, control: dict[str, Any], model: Path, mesh: Path,
           tag: str) -> dict[str, Any]:
    out = root / f"surface-score-{tag}.json"
    command = [
        sys.executable, str(SURFACE_SCORE), "score",
        "--mesh", str(mesh), "--truth", str(control["truth"]),
        "--model", str(model),
        "--reference-cameras", str(control["reference"]),
        "--tau-mm", str(NATIVE_SURFACE_GATES["tau_mm"]),
        "--cap-mm", str(NATIVE_SURFACE_GATES["cap_mm"]),
        "--accuracy-samples", str(NATIVE_SURFACE_GATES["samples"]),
        "--completeness-samples", str(NATIVE_SURFACE_GATES["samples"]),
        "--seed", str(NATIVE_SURFACE_GATES["seed"]),
        "--out", str(out),
    ]
    completed = _run_command(command, ROOT, root / "logs" / f"surface-score-{tag}", 900,
                             _environment())
    if completed["exit"] != 0 or not out.is_file():
        raise RunRefusal("surface_score_failed", "independent truth scoring failed",
                         receipt=completed)
    score = _load_json(out, "surface score")
    f = (score.get("fscore") or {}).get("f")
    precision = (score.get("fscore") or {}).get("precision_all_samples")
    recall = (score.get("fscore") or {}).get("recall_all_samples")
    p90 = (score.get("accuracy") or {}).get("known", {}).get("p90")
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool)
               for v in (f, precision, recall, p90)):
        raise RunRefusal("surface_score_invalid", "surface score lacks numeric metrics")
    return {"path": str(out), "sha256": sha256_file(out),
            "f5": float(f), "precision": float(precision),
            "recall": float(recall), "accuracy_p90_mm": float(p90),
            "score": score, "receipt": completed}


def _validate_native_supervisor(receipt_path: Path, profile: dict[str, Any],
                                base: Path, workload: str, expected_args: str,
                                run_root: Path) -> dict[str, Any]:
    if not receipt_path.is_file():
        raise RunRefusal("native_supervisor_receipt_missing",
                         f"supervisor receipt is missing: {receipt_path}")
    document = _load_json(receipt_path, "supervisor receipt")
    try:
        report = profiles.validate_supervisor_receipt(
            document, profile=profile, mode="monitor", expected_workload=workload,
            expected_arguments=expected_args, expected_timeout=NATIVE_TIMEOUT_SECONDS,
            base=base)
    except profiles.Refusal as error:
        raise RunRefusal(error.code, error.reason, **error.details) from error
    summary_path = nq.find_monitor_summary(run_root)
    monitor = nq.monitor_facts(
        summary_path, workload, expected_args,
        sha256_file(profiles.tool_path(profile, base, "native_cli")),
        sha256_file(profiles.tool_path(profile, base, "desktop_probe")))
    return {"receipt_path": str(receipt_path),
            "receipt_sha256": sha256_file(receipt_path),
            "report": report, "monitor": monitor,
            "summary_path": str(summary_path),
            "summary_sha256": sha256_file(summary_path)}


def _parse_native_align(log_path: Path) -> dict[str, Any]:
    if not log_path.is_file():
        raise RunRefusal("native_align_log_missing",
                         f"native align workload log is missing: {log_path}")
    text = log_path.read_text(encoding="utf-8", errors="replace")
    for line in reversed(text.splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            document = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(document, dict) and "images_registered" in document:
            return document
    raise RunRefusal("native_align_json_missing",
                     "native align JSON report was not found in the workload log",
                     log=str(log_path))


def _guard_gate(align_json: dict[str, Any]) -> dict[str, Any]:
    qualification = align_json.get("camera_qualification") or {}
    failed = []
    if qualification.get("enabled") is not True:
        failed.append("guard_not_enabled")
    if qualification.get("pass") is not True:
        failed.append("guard_not_pass")
    if qualification.get("abstain") is not False:
        failed.append("guard_abstain")
    folds = qualification.get("folds")
    scored = qualification.get("scored_folds")
    coverage = qualification.get("coverage")
    if isinstance(folds, bool) or not isinstance(folds, int) or folds < 3:
        failed.append("guard_folds")
    if isinstance(scored, bool) or not isinstance(scored, int) or \
            (isinstance(folds, int) and scored < max(3, math.ceil(0.5 * folds))):
        failed.append("guard_scored_folds")
    if isinstance(coverage, bool) or not isinstance(coverage, (int, float)) or \
            coverage < 0.5:
        failed.append("guard_coverage")
    if qualification.get("failing_folds") != 0:
        failed.append("guard_failing_folds")
    decision = str(qualification.get("decision") or "")
    if not decision.startswith("pass"):
        failed.append("guard_decision")
    return {"decision": "pass" if not failed else "fail",
            "failed_gates": failed, "camera_qualification": qualification,
            "decision_text": decision}


def _native_align(root: Path, control: dict[str, Any], profile: dict[str, Any],
                  base: Path, commands: dict[str, Any]) -> dict[str, Any]:
    arm = root / "native"
    arm.mkdir(parents=True)
    align_dir = arm / "align"
    run_root = arm / "native-align-monitor"
    receipt_path = arm / "native-align-monitor.receipt.json"
    log_path = arm / "native-align-monitor.log"
    if align_dir.exists() or run_root.exists() or receipt_path.exists() or log_path.exists():
        raise RunRefusal("native_align_not_fresh", "native align paths already exist")
    completed = _run_command(commands["align_supervisor"], ROOT,
                             arm / "supervisor-process.log", NATIVE_OUTER_SECONDS,
                             _environment())
    if completed["exit"] != 0:
        raise RunRefusal("native_align_supervisor_failed",
                         "native align supervisor did not pass",
                         receipt=completed)
    supervisor = _validate_native_supervisor(
        receipt_path, profile, base, "Align", commands["align_args"], run_root)
    summary_path = Path(supervisor["summary_path"])
    workload_log = summary_path.parent / "workload.log"
    align_json = _parse_native_align(workload_log)
    if align_json.get("failure"):
        raise RunRefusal("native_align_failed", "native align reported a failure",
                         failure=align_json.get("failure"))
    guard = _guard_gate(align_json)
    if guard["decision"] != "pass":
        raise RunRefusal("native_guard_failed",
                         "mandatory native whole-camera guard did not pass",
                         guard=guard)
    for name in ("cameras.txt", "images.txt", "points3D.txt"):
        if not (align_dir / name).is_file():
            raise RunRefusal("native_align_output_missing",
                             f"native align output is missing {name}")
    if (align_dir / "points3D.txt").stat().st_size == 0:
        raise RunRefusal("native_align_output_empty", "native points3D.txt is empty")
    record = {
        "decision": "pass",
        "supervisor": supervisor,
        "align": {"path": str(align_dir), "tree_sha256": tree_digest(align_dir),
                  "points3D_sha256": sha256_file(align_dir / "points3D.txt")},
        "align_json": align_json,
        "whole_camera_guard": guard,
        "supervisor_process": completed,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    _write_json(arm / "align-summary.json", record)
    return record


def _native_camera(root: Path, control: dict[str, Any], align_dir: Path) -> dict[str, Any]:
    gate, report = _camera_report(root, control, align_dir, "native",
                                  root / "logs" / "camera-native-report")
    gate["decision"] = "pass" if not gate["failed_gates"] else "fail"
    gate = _seal(dict(gate), "gate_sha256")
    _write_json(root / "camera-native-gate.json", gate)
    if gate["decision"] != "pass":
        raise RunRefusal("native_camera_failed",
                         "native camera metrics exceed the frozen gates",
                         gate=gate)
    return gate


def _native_dense_gate(root: Path, control: dict[str, Any], profile: dict[str, Any],
                       align_record: dict[str, Any], camera_gate_doc: dict[str, Any],
                       commands: dict[str, Any]) -> dict[str, Any]:
    if tree_digest(control["input_root"]) != control["document"]["input"]["tree_sha256"]:
        raise RunRefusal("input_changed_after_camera", "input tree changed after camera admission")
    align_dir = Path(align_record["align"]["path"])
    if tree_digest(align_dir) != align_record["align"]["tree_sha256"]:
        raise RunRefusal("align_changed_after_camera", "native align tree changed")
    if sha256_file(Path(camera_gate_doc["report_path"])) != camera_gate_doc["report_sha256"]:
        raise RunRefusal("camera_report_changed_after_camera", "camera report changed")
    if sha256_file(Path(camera_gate_doc["receipt_path"])) != camera_gate_doc["receipt_sha256"]:
        raise RunRefusal("align_receipt_changed_after_camera", "native align receipt changed")
    if sha256_file(control["reference"]) != control["document"]["evaluation"]["reference_sha256"] or \
            sha256_file(control["truth"]) != control["document"]["evaluation"]["truth_sha256"]:
        raise RunRefusal("evaluation_changed", "evaluation data changed after camera admission")
    gate = {
        "schema": "arcmesh-w19-native-dense-gate-v1",
        "decision": "pass",
        "control_sha256": control["document"]["control_sha256"],
        "profile_sha256": control["document"]["profile"]["sha256"],
        "input_tree_sha256": control["document"]["input"]["tree_sha256"],
        "align_tree_sha256": align_record["align"]["tree_sha256"],
        "camera_report_sha256": camera_gate_doc["report_sha256"],
        "camera_gate_sha256": camera_gate_doc["gate_sha256"],
        "reference_sha256": control["document"]["evaluation"]["reference_sha256"],
        "truth_sha256": control["document"]["evaluation"]["truth_sha256"],
        "camera_metrics": camera_gate_doc["metrics"],
        "camera_gates": camera_gate_doc["gates"],
        "whole_camera_guard": align_record["whole_camera_guard"],
        "native_dense_args": commands["dense_args"],
        "native_dense_supervisor": commands["dense_supervisor"],
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    _write_json(root / "native-dense-gate.json", _seal(gate, "gate_sha256"))
    return gate


def _native_dense(root: Path, control: dict[str, Any], profile: dict[str, Any],
                  base: Path, commands: dict[str, Any],
                  align_record: dict[str, Any]) -> dict[str, Any]:
    arm = root / "native"
    dense_dir = arm / "dense"
    run_root = arm / "native-dense-monitor"
    receipt_path = arm / "native-dense-monitor.receipt.json"
    log_path = arm / "native-dense-monitor.log"
    if dense_dir.exists() or run_root.exists() or receipt_path.exists() or log_path.exists():
        raise RunRefusal("native_dense_not_fresh", "native dense paths already exist")
    completed = _run_command(commands["dense_supervisor"], ROOT,
                             arm / "supervisor-dense-process.log", NATIVE_OUTER_SECONDS,
                             _environment())
    if completed["exit"] != 0:
        raise RunRefusal("native_dense_supervisor_failed",
                         "native dense supervisor did not pass",
                         receipt=completed)
    supervisor = _validate_native_supervisor(
        receipt_path, profile, base, "Reconstruct", commands["dense_args"], run_root)
    mesh = dense_dir / "mesh.ply"
    if not mesh.is_file():
        raise RunRefusal("native_dense_mesh_missing", "native dense mesh is missing")
    vertices, triangles = read_ply(str(mesh))
    if not vertices or not triangles:
        raise RunRefusal("native_dense_mesh_empty", "native dense mesh is empty")
    if tree_digest(Path(align_record["align"]["path"])) != align_record["align"]["tree_sha256"]:
        raise RunRefusal("align_changed_during_dense", "native align model changed during dense")
    artifacts = {name: sha256_file(dense_dir / name)
                 for name in ("manifest.json", "audit.json", "baseline.json")
                 if (dense_dir / name).is_file()}
    manifest = {}
    if (dense_dir / "manifest.json").is_file():
        manifest = _load_json(dense_dir / "manifest.json", "dense manifest")
        if (manifest.get("run") or {}).get("ok") is not True:
            raise RunRefusal("native_dense_manifest_failed",
                             "native dense manifest does not record a completed run")
    baseline = {}
    if (dense_dir / "baseline.json").is_file():
        baseline = _load_json(dense_dir / "baseline.json", "dense baseline")
        mesh_info = baseline.get("mesh") or {}
        if mesh_info.get("sha256") and mesh_info["sha256"] != sha256_file(mesh):
            raise RunRefusal("native_dense_baseline_inconsistent",
                             "native dense baseline mesh hash does not match mesh.ply")
    record = {
        "decision": "pass",
        "supervisor": supervisor,
        "dense": {"path": str(dense_dir), "tree_sha256": tree_digest(dense_dir),
                  "mesh": str(mesh), "mesh_sha256": sha256_file(mesh),
                  "vertices": len(vertices), "triangles": len(triangles),
                  "artifacts": artifacts},
        "manifest": manifest,
        "baseline": baseline,
        "supervisor_process": completed,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    _write_json(arm / "dense-summary.json", record)
    return record


def _preserve_and_blender(root: Path, control: dict[str, Any], native: dict[str, Any],
                          dense_record: dict[str, Any]) -> dict[str, Any]:
    source_profile = _load_json(NATIVE_QUALIFICATION_PROFILE, "native qualification profile")
    source_base = NATIVE_QUALIFICATION_PROFILE.parent
    context = {
        "python": sys.executable,
        "input": control["input_root"].as_posix(),
        "align": (root / "native" / "align").as_posix(),
        "dense": dense_record["dense"]["path"],
        "preserve": (root / "preserve" / "run").as_posix(),
        "run": (root / "preserve").as_posix(),
    }
    for name in source_profile.get("tools") or {}:
        context[f"tool.{name}"] = profiles.tool_path(source_profile, source_base, name).as_posix()
    preserve_command = profiles.render_command(
        source_profile["stages"]["cpu_preserve"]["command"], context,
        "stages.cpu_preserve.command")
    blender_command = profiles.render_command(
        source_profile["stages"]["blender_preserve"]["command"], context,
        "stages.blender_preserve.command")
    preserve_root = root / "preserve"
    preserve_root.mkdir(parents=True, exist_ok=True)
    preserve = _run_command(preserve_command, ROOT, preserve_root / "preserve.log",
                            1500, _environment())
    if preserve["exit"] != 0:
        raise RunRefusal("cpu_preserve_failed", "CPU Preserve handoff failed",
                         receipt=preserve)
    preserve_dir = preserve_root / "run"
    mesh = preserve_dir / "mesh.ply"
    glb = preserve_dir / "model.glb"
    if not mesh.is_file() or not glb.is_file():
        raise RunRefusal("cpu_preserve_output_missing",
                         "CPU Preserve did not publish mesh.ply/model.glb")
    if sha256_file(mesh) != dense_record["dense"]["mesh_sha256"]:
        raise RunRefusal("cpu_preserve_geometry_changed",
                         "CPU Preserve mesh is not the verified native mesh")
    blender_report = preserve_dir / "blender-report.json"
    if blender_report.exists():
        raise RunRefusal("blender_report_exists", "Blender report already exists")
    blender = _run_command(blender_command, ROOT, preserve_root / "blender.log",
                           600, _environment())
    if blender["exit"] != 0 or not blender_report.is_file():
        raise RunRefusal("blender_validation_failed",
                         "Blender GLB validation did not complete",
                         receipt=blender)
    report = _load_json(blender_report, "Blender report")
    reported_glb = report.get("glb")
    if reported_glb is not None and \
            Path(str(reported_glb)).resolve() != glb.resolve():
        raise RunRefusal("blender_validation_failed",
                         "Blender report GLB path differs from preserve/model.glb")
    record = {
        "decision": "complete",
        "preserve_path": str(preserve_dir),
        "preserve_tree_sha256": tree_digest(preserve_dir),
        "mesh_sha256": sha256_file(mesh), "glb_sha256": sha256_file(glb),
        "preserve_manifest_sha256": sha256_file(preserve_dir / "manifest.json")
        if (preserve_dir / "manifest.json").is_file() else None,
        "blender_report": report,
        "blender_report_sha256": sha256_file(blender_report),
        "preserve_receipt": preserve, "blender_receipt": blender,
        "commands": {"cpu_preserve": preserve_command, "blender": blender_command},
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    _write_json(preserve_root / "summary.json", record)
    return record


def dry_run(control_path: Path, root: Path) -> dict[str, Any]:
    control = load_control(control_path)
    profile, base = profiles.load_profile(control["profile"])
    tool_status = profiles.check_tools(profile, base)
    if not all(item["ok"] for item in tool_status):
        raise RunRefusal("profile_tool_mismatch", "pinned tool hashes do not match",
                         tools=[item for item in tool_status if not item["ok"]])
    commands = _cpu_commands(profile, base, root, control)
    native_commands = _native_commands(profile, base, root, control)
    return {
        "schema": SCHEMA_RUN,
        "decision": "dry-run",
        "control": {"path": str(control["path"]),
                    "control_sha256": control["document"]["control_sha256"],
                    "control_id": control["document"]["control_id"]},
        "profile": {"path": str(control["profile"]),
                    "sha256": sha256_file(control["profile"]),
                    "profile_id": profile["profile_id"]},
        "input": {"root": str(control["input_root"]), "frames": control["frames"]},
        "evaluation": {"reference": str(control["reference"]),
                       "truth": str(control["truth"])},
        "camera_gates": dict(CAMERA_GATES),
        "cpu_surface_floor": dict(CPU_SURFACE_FLOOR),
        "native_surface_gates": dict(NATIVE_SURFACE_GATES),
        "commands": {"cpu": commands, "native": native_commands},
        "tool_status": tool_status,
        "supervisor": {"lease": CANONICAL_LEASE,
                       "timeout_seconds": NATIVE_TIMEOUT_SECONDS,
                       "outer_seconds": NATIVE_OUTER_SECONDS},
    }


def run_control(control_path: Path, root: Path) -> dict[str, Any]:
    control = load_control(control_path)
    profile, base = profiles.load_profile(control["profile"])
    tool_status = profiles.check_tools(profile, base)
    if not all(item["ok"] for item in tool_status):
        raise RunRefusal("profile_tool_mismatch", "pinned tool hashes do not match",
                         tools=[item for item in tool_status if not item["ok"]])
    root = root.resolve()
    if root.exists():
        raise RunRefusal("root_exists", f"choose a fresh run root: {root}")
    root.mkdir(parents=True)
    os.environ["PATH"] = _cpu_environment()["PATH"]
    commands = _cpu_commands(profile, base, root, control)
    native_commands = _native_commands(profile, base, root, control)
    result: dict[str, Any] = {
        "schema": SCHEMA_RUN,
        "control": {"path": str(control["path"]),
                    "control_sha256": control["document"]["control_sha256"],
                    "control_id": control["document"]["control_id"],
                    "group": control["document"]["group"],
                    "suite_id": control["document"]["suite_id"]},
        "profile": {"path": str(control["profile"]),
                    "sha256": sha256_file(control["profile"]),
                    "profile_id": profile["profile_id"],
                    "derived_from": profile.get("derived_from")},
        "input": {"root": str(control["input_root"]),
                  "tree_sha256": control["document"]["input"]["tree_sha256"],
                  "frames_sha256": control["document"]["input"]["frames_sha256"],
                  "count": len(control["frames"])},
        "evaluation": {"reference": str(control["reference"]),
                       "truth": str(control["truth"]),
                       "reference_sha256": control["document"]["evaluation"]["reference_sha256"],
                       "truth_sha256": control["document"]["evaluation"]["truth_sha256"]},
        "camera_gates": dict(CAMERA_GATES),
        "cpu_surface_floor": dict(CPU_SURFACE_FLOOR),
        "native_surface_gates": dict(NATIVE_SURFACE_GATES),
        "commands": {"cpu": commands, "native": native_commands},
        "tool_status": tool_status,
        "cpu": None, "native": None, "preserve": None,
        "decision": "started",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    try:
        # CPU first: no native child may start before the camera and surface
        # result is known.
        cpu_align = executor.run_stage(profile, "cpu_align", commands_context(profile, base, root, control),
                                       root / "receipts" / "cpu-align", 1800, root / "align")
        cpu_camera, _ = _camera_report(root, control, root / "align" / "colmap" / "sparse-txt-1",
                                       "cpu", root / "logs" / "camera-cpu-report")
        cpu_camera["decision"] = "pass" if not cpu_camera["failed_gates"] else "fail"
        result["cpu"] = {
            "align": {"tree_sha256": cpu_align["tree_sha256"],
                      "commands": [item["receipt"] for item in cpu_align["commands"]],
                      "selection": cpu_align.get("selection")},
            "camera": cpu_camera,
        }
        _write_json(root / "cpu" / "camera-gate.json", _seal(dict(cpu_camera), "gate_sha256"))
        if cpu_camera["decision"] != "pass":
            result["decision"] = "cpu_camera_failed"
            result["blocker"] = {"stage": "cpu_camera", "failed_gates": cpu_camera["failed_gates"]}
            return finish(root, result)
        cpu_dense = executor.run_stage(profile, "cpu_dense",
                                       commands_context(profile, base, root, control),
                                       root / "receipts" / "cpu-dense", 1800, root / "dense")
        cpu_mesh = root / "dense" / "mesh.ply"
        if not cpu_mesh.is_file():
            raise RunRefusal("cpu_dense_mesh_missing", "CPU dense mesh is missing")
        cpu_vertices, cpu_triangles = read_ply(str(cpu_mesh))
        if not cpu_vertices or not cpu_triangles:
            raise RunRefusal("cpu_dense_mesh_empty", "CPU dense mesh is empty")
        cpu_score = _score(root, control, root / "align" / "colmap" / "sparse-txt-1",
                           cpu_mesh, "cpu")
        result["cpu"]["dense"] = {"tree_sha256": cpu_dense["tree_sha256"],
                                  "mesh": str(cpu_mesh),
                                  "mesh_sha256": sha256_file(cpu_mesh),
                                  "vertices": len(cpu_vertices),
                                  "triangles": len(cpu_triangles),
                                  "commands": [item["receipt"] for item in cpu_dense["commands"]]}
        result["cpu"]["surface"] = cpu_score
        result["cpu"]["acceptance"] = {
            "f5_min": CPU_SURFACE_FLOOR["f5_min"],
            "accuracy_p90_max_mm": CPU_SURFACE_FLOOR["accuracy_p90_max_mm"],
            "f5_pass": cpu_score["f5"] >= CPU_SURFACE_FLOOR["f5_min"],
            "accuracy_pass": cpu_score["accuracy_p90_mm"] <= CPU_SURFACE_FLOOR["accuracy_p90_max_mm"],
        }
        if not (result["cpu"]["acceptance"]["f5_pass"] and
                result["cpu"]["acceptance"]["accuracy_pass"]):
            result["decision"] = "cpu_surface_failed"
            result["blocker"] = {"stage": "cpu_surface",
                                 "f5": cpu_score["f5"],
                                 "accuracy_p90_mm": cpu_score["accuracy_p90_mm"]}
            return finish(root, result)

        # Native align: approved supervisor route, exact frozen args.
        native_align = _native_align(root, control, profile, base, native_commands)
        result["native"] = {"align": native_align}
        native_camera = _native_camera(root, control,
                                       root / "native" / "align")
        native_align["camera"] = native_camera
        dense_gate = _native_dense_gate(root, control, profile, native_align,
                                        native_camera, native_commands)
        native_align["dense_gate"] = dense_gate
        native_dense = _native_dense(root, control, profile, base, native_commands,
                                     native_align)
        result["native"]["dense"] = native_dense
        native_score = _score(root, control, root / "native" / "align",
                              Path(native_dense["dense"]["mesh"]), "native")
        result["native"]["surface"] = native_score
        native_acceptance = {
            "f5_vs_cpu": cpu_score["f5"],
            "f5_pass": native_score["f5"] >= cpu_score["f5"],
            "recall_min": NATIVE_SURFACE_GATES["recall_min"],
            "recall_pass": native_score["recall"] >= NATIVE_SURFACE_GATES["recall_min"],
            "accuracy_p90_max_mm": NATIVE_SURFACE_GATES["accuracy_p90_max_mm"],
            "accuracy_pass": native_score["accuracy_p90_mm"] <=
            NATIVE_SURFACE_GATES["accuracy_p90_max_mm"],
        }
        result["native"]["acceptance"] = native_acceptance
        result["native"]["geometry_pass"] = all(
            native_acceptance[key] for key in ("f5_pass", "recall_pass", "accuracy_pass"))
        if not result["native"]["geometry_pass"]:
            result["decision"] = "native_surface_failed"
            result["blocker"] = {"stage": "native_surface",
                                 "f5": native_score["f5"],
                                 "cpu_f5": cpu_score["f5"],
                                 "recall": native_score["recall"],
                                 "accuracy_p90_mm": native_score["accuracy_p90_mm"]}
            return finish(root, result)
        result["preserve"] = _preserve_and_blender(root, control, result["native"],
                                                   native_dense)
        result["decision"] = "geometry_pass"
        return finish(root, result)
    except RunRefusal as error:
        result["decision"] = "failed"
        result["blocker"] = {"code": error.code, "reason": error.reason,
                             "details": error.details}
        return finish(root, result)
    except executor.StageFailure as error:
        result["decision"] = "failed"
        result["blocker"] = {"code": error.code, "reason": error.reason,
                             "details": error.details}
        return finish(root, result)
    except Exception as error:  # noqa: BLE001 - retain evidence for any fault
        result["decision"] = "failed"
        result["blocker"] = {"code": "unexpected_fault", "reason": str(error)}
        return finish(root, result)


def commands_context(profile: dict[str, Any], base: Path, root: Path,
                     control: dict[str, Any]) -> dict[str, str]:
    context = _profile_context(profile, base, root, control)
    context["workload"] = "CPU"
    return context


def finish(root: Path, result: dict[str, Any]) -> dict[str, Any]:
    result["created_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    _write_json(root / "w19-results.json", result)
    _write_report(root, result)
    return result


def _write_report(root: Path, result: dict[str, Any]) -> None:
    lines = [
        "# W19 closed-surface same-photo control",
        "",
        f"- decision: **{result['decision']}**",
        f"- control: `{result['control']['control_id']}` (`{result['control']['control_sha256']}`)",
        f"- profile: `{result['profile']['profile_id']}` (`{result['profile']['sha256']}`)",
        f"- input: {result['input']['count']} frames, tree `{result['input']['tree_sha256']}`",
        "",
    ]
    cpu = result.get("cpu") or {}
    if cpu.get("camera"):
        metrics = cpu["camera"]["metrics"]
        lines += [
            "## CPU arm (first)",
            "",
            f"- camera gate: {cpu['camera']['decision']} "
            f"({metrics.get('registered_images')}/{metrics.get('reference_images')}, "
            f"focal {metrics.get('focal_error_pct')}%, p90 rot {metrics.get('rotation_p90_deg')} deg)",
            f"- dense: {cpu.get('dense', {}).get('vertices')} vertices / "
            f"{cpu.get('dense', {}).get('triangles')} triangles",
            f"- F@5: {cpu.get('surface', {}).get('f5')}, recall: "
            f"{cpu.get('surface', {}).get('recall')}, p90: "
            f"{cpu.get('surface', {}).get('accuracy_p90_mm')} mm",
            "",
        ]
    native = result.get("native") or {}
    if native.get("align"):
        align = native["align"]
        lines += [
            "## Native arm",
            "",
            f"- supervisor: {align['supervisor']['report'].get('qualified')} "
            f"lease `{align['supervisor']['report'].get('lease')}`",
            f"- whole-camera guard: {align['whole_camera_guard']['decision']} "
            f"({align['whole_camera_guard'].get('decision_text')})",
        ]
        if align.get("camera"):
            metrics = align["camera"]["metrics"]
            lines += [
                f"- camera gate: {align['camera']['decision']} "
                f"({metrics.get('registered_images')}/{metrics.get('reference_images')}, "
                f"focal {metrics.get('focal_error_pct')}%, p90 rot {metrics.get('rotation_p90_deg')} deg)",
            ]
        if native.get("dense"):
            dense = native["dense"]
            lines += [
                f"- dense: {dense['dense']['vertices']} vertices / "
                f"{dense['dense']['triangles']} triangles",
            ]
        if native.get("surface"):
            surface = native["surface"]
            lines += [
                f"- F@5: {surface['f5']} (CPU {result['cpu']['surface']['f5']}), "
                f"recall: {surface['recall']}, p90: {surface['accuracy_p90_mm']} mm",
            ]
        lines.append("")
    if result.get("blocker"):
        lines += ["## Blocker", "", f"- `{result['blocker']}`", ""]
    lines.append("Synthetic closed-surface control; not a real, held-out or release claim.")
    (root / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.dry_run:
            print(json.dumps(dry_run(args.control, args.root), indent=2, sort_keys=True))
            return 0
        result = run_control(args.control, args.root)
    except RunRefusal as error:
        print(json.dumps({"decision": "refuse", "code": error.code,
                          "reason": error.reason, "details": error.details},
                         indent=2, sort_keys=True))
        return 2
    cpu = result.get("cpu") or {}
    native = result.get("native") or {}
    print(json.dumps({"decision": result["decision"],
                      "run": str(args.root.resolve()),
                      "cpu_f5": (cpu.get("surface") or {}).get("f5"),
                      "native_f5": (native.get("surface") or {}).get("f5"),
                      "blocker": result.get("blocker")},
                     indent=2, sort_keys=True))
    return 0 if result["decision"] == "geometry_pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
