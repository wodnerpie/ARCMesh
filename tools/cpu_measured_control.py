#!/usr/bin/env python3
"""Run one sealed synthetic measured-like control through the fixed CPU stages.

This is a controlled-positive/controlled-negative qualification entry, not the
real benchmark workflow and not the synthetic hull qualification.  It accepts
only a sealed ``arcmesh-measured-like-control-v1`` manifest produced by
``tools/measured_like_control.py``, verifies its inference/evaluation split and
pinned identities, runs ``cpu_align``, applies the unchanged camera gates, and
only then runs ``cpu_dense`` and the independent surface scorer for a positive.

A negative control is expected to fail the camera gate or to produce no model;
it is never pushed into dense.  A negative that passes the unchanged camera gate
is reported as a failed negative, not as a qualified success.

No GPU, real capture, network, install or delete is used.  Truth/reference data
are read only after inference and only by the evaluator/scorer.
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

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import benchmark_profile as profiles  # noqa: E402
import cpu_stage_executor as executor  # noqa: E402
from artifact_identity import canonical_json, sha256_file, tree_digest  # noqa: E402
from score_w2_mesh import read_ply  # noqa: E402

SCHEMA_CONTROL = "arcmesh-measured-like-control-v1"
SCHEMA_RUN = "arcmesh-cpu-measured-control-run-v1"
CAMERA_REPORT = TOOLS / "camera_report.py"
SURFACE_SCORE = TOOLS / "surface_score.py"

# The W17 measured-like generator and the W18 full-surface generator are both
# accepted by exact manifest-pinned identity.  The W17 generator hash is not
# changed; a new generator is added rather than replacing it.
CONTROL_GENERATORS = {
    "tools/measured_like_control.py": TOOLS / "measured_like_control.py",
    "tools/full_surface_control.py": TOOLS / "full_surface_control.py",
}

# Fixed project gates.  These are the same values used by the real profile and
# the accepted synthetic qualification; this runner does not negotiate them.
CAMERA_GATES = {
    "registered_images_min": 24,
    "focal_error_pct_max": 10.0,
    "principal_point_error_px_max": 80.0,
    "center_rms_mm_max": 5.0,
    "rotation_p90_deg_max": 2.0,
}
# Predeclared positive surface floor: the release accuracy gate plus an F@5
# floor above the accepted synthetic qualification's 0.833.  It is fixed before
# any evaluation control is generated and is not searched.
SURFACE_MIN_F5 = 0.85
SURFACE_MAX_P90_MM = 10.0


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


def _verify_seal(document: dict[str, Any], field: str) -> None:
    expected = hashlib.sha256(
        canonical_json({key: value for key, value in document.items()
                        if key != field}).encode("utf-8")).hexdigest()
    if document.get(field) != expected:
        raise RunRefusal("control_tampered", f"{field} does not match the control content")


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")


def load_control(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if path.is_dir():
        path = path / "control.json"
    document = _load_json(path, "control manifest")
    if not isinstance(document, dict) or document.get("schema") != SCHEMA_CONTROL:
        raise RunRefusal("control_invalid", f"control schema must be {SCHEMA_CONTROL!r}")
    _verify_seal(document, "control_sha256")
    if document.get("kind") != "synthetic_measured_like_control":
        raise RunRefusal("control_invalid", "control kind is not synthetic_measured_like_control")
    if document.get("expected") not in ("positive", "negative"):
        raise RunRefusal("control_invalid", "control expected class is invalid")
    generator_name = document.get("generator")
    generator = CONTROL_GENERATORS.get(generator_name) if isinstance(generator_name, str) else None
    if generator is None or not generator.is_file() or \
            document.get("generator_sha256") != sha256_file(generator):
        raise RunRefusal("control_generator_mismatch",
                         "control generator identity does not match")
    renderer = TOOLS / "synthetic_cpu_fixture.py"
    if document.get("renderer") != "tools/synthetic_cpu_fixture.py" or \
            document.get("renderer_sha256") != sha256_file(renderer):
        raise RunRefusal("control_renderer_mismatch",
                         "control renderer identity does not match")
    profile_path = Path(document["profile"]["path"]).resolve()
    if not profile_path.is_file() or \
            sha256_file(profile_path) != document["profile"]["sha256"]:
        raise RunRefusal("control_profile_mismatch",
                         "control profile identity does not match")
    input_info = document["input"]
    input_root = Path(input_info["root"]).resolve()
    if not input_root.is_dir() or \
            tree_digest(input_root) != input_info["tree_sha256"]:
        raise RunRefusal("control_input_changed", "control input tree changed")
    frames_path = input_root / input_info["frames"]
    frames = _load_json(frames_path, "control frames")
    if not isinstance(frames, list) or not frames or \
            hashlib.sha256(canonical_json(frames).encode("utf-8")).hexdigest() != \
            input_info["frames_sha256"]:
        raise RunRefusal("control_input_changed", "control frame list changed")
    evaluation = document["evaluation"]
    reference = Path(evaluation["reference"]).resolve()
    truth = Path(evaluation["truth"]).resolve()
    if not reference.is_file() or \
            sha256_file(reference) != evaluation["reference_sha256"]:
        raise RunRefusal("control_evaluation_changed", "control reference changed")
    if not truth.is_file() or sha256_file(truth) != evaluation["truth_sha256"]:
        raise RunRefusal("control_evaluation_changed", "control truth changed")
    return {"path": path, "document": document, "profile": profile_path,
            "input_root": input_root, "frames": frames,
            "reference": reference, "truth": truth}


def camera_gate(report: dict[str, Any], gates: dict[str, Any],
                expected: int) -> list[str]:
    failed = []
    if report.get("registered_images") != expected or \
            report.get("reference_images") != expected or \
            report.get("registered_images", 0) < gates["registered_images_min"]:
        failed.append("registered_images")
    for field, limit in (("focal_error_pct", "focal_error_pct_max"),
                         ("principal_point_error_px", "principal_point_error_px_max"),
                         ("center_rms_mm", "center_rms_mm_max"),
                         ("rotation_p90_deg", "rotation_p90_deg_max")):
        value = report.get(field)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or \
                value < 0 or value > gates[limit]:
            failed.append(field)
    return failed


def _run_command(argv: list[str], cwd: Path, log_stem: Path,
                 timeout: int, env: dict[str, str] | None = None) -> dict[str, Any]:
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
    env = dict(os.environ)
    prefixes = [
        str(ROOT / ".tools" / "opencv-4.10.0" / "opencv" / "build" / "x64" / "vc16" / "bin"),
        "C:/Program Files (x86)/Intel/oneAPI/2026.1/bin",
    ]
    prefixes = [path for path in prefixes if Path(path).is_dir()]
    if prefixes:
        env["PATH"] = os.pathsep.join(prefixes + [env.get("PATH", "")])
    return env


def run_control(control_path: Path, root: Path, *, skip_dense: bool = False,
                dry_run: bool = False, timeout: int = 1800) -> dict[str, Any]:
    loaded = load_control(control_path)
    document = loaded["document"]
    profile_path = loaded["profile"]
    profile, base = profiles.load_profile(profile_path)
    if document["expected"] == "positive" and document.get("group") is None:
        raise RunRefusal("control_invalid", "positive control has no group")
    tool_status = profiles.check_tools(profile, base)
    if not all(item["ok"] for item in tool_status):
        raise RunRefusal("profile_tool_mismatch",
                         "pinned tool hashes do not match",
                         tools=[item for item in tool_status if not item["ok"]])
    root = root.resolve()
    context = {
        "python": sys.executable,
        "input": loaded["input_root"].as_posix(),
        "align": (root / "align").as_posix(),
        "dense": (root / "dense").as_posix(),
        "run": root.as_posix(),
    }
    for name in profile["tools"]:
        context[f"tool.{name}"] = executor.tool_path(profile, base, name).as_posix()
    align_commands = executor.stage_commands(profile["stages"]["cpu_align"],
                                            context, "stages.cpu_align.commands")
    dense_commands = executor.stage_commands(profile["stages"]["cpu_dense"],
                                             context, "stages.cpu_dense.commands")
    if dry_run:
        return {
            "schema": SCHEMA_RUN,
            "decision": "dry-run",
            "control": {"path": str(loaded["path"]),
                        "control_sha256": document["control_sha256"],
                        "control_id": document["control_id"],
                        "expected": document["expected"]},
            "profile": {"path": str(profile_path),
                        "sha256": sha256_file(profile_path),
                        "profile_id": profile["profile_id"]},
            "input": {"root": str(loaded["input_root"]),
                      "frames": loaded["frames"]},
            "evaluation": {"reference": str(loaded["reference"]),
                           "truth": str(loaded["truth"])},
            "camera_gates": CAMERA_GATES,
            "surface_acceptance": {"f5_min": SURFACE_MIN_F5,
                                   "accuracy_p90_max_mm": SURFACE_MAX_P90_MM},
            "commands": {"cpu_align": align_commands,
                         "cpu_dense": dense_commands},
            "tool_status": tool_status,
        }
    if root.exists():
        raise RunRefusal("root_exists", f"choose a fresh control run root: {root}")
    root.mkdir(parents=True)
    os.environ["PATH"] = _environment()["PATH"]
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    result: dict[str, Any] = {
        "schema": SCHEMA_RUN,
        "control": {"path": str(loaded["path"]),
                    "control_sha256": document["control_sha256"],
                    "control_id": document["control_id"],
                    "group": document["group"],
                    "expected": document["expected"],
                    "suite_id": document["suite_id"]},
        "profile": {"path": str(profile_path),
                    "sha256": sha256_file(profile_path),
                    "profile_id": profile["profile_id"]},
        "input": {"root": str(loaded["input_root"]),
                  "tree_sha256": document["input"]["tree_sha256"],
                  "frames_sha256": document["input"]["frames_sha256"],
                  "count": len(loaded["frames"])},
        "evaluation": {"reference": str(loaded["reference"]),
                       "truth": str(loaded["truth"])},
        "camera_gates": dict(CAMERA_GATES),
        "surface_acceptance": {"f5_min": SURFACE_MIN_F5,
                               "accuracy_p90_max_mm": SURFACE_MAX_P90_MM},
        "align": None,
        "camera": None,
        "dense": None,
        "surface": None,
        "decision": "started",
        "created_utc": started,
    }
    try:
        align = executor.run_stage(profile, "cpu_align", context,
                                   root / "receipts" / "align", timeout,
                                   root / "align")
    except executor.StageFailure as error:
        result["decision"] = ("negative_held" if document["expected"] == "negative"
                              else "failed")
        result["align"] = {"ok": False, "code": error.code,
                           "reason": error.reason, "details": error.details}
        result["created_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        _write_json(root / "control-run.json", result)
        _write_report(root, result)
        return result
    result["align"] = {"ok": True, "tree_sha256": align["tree_sha256"],
                       "commands": [item["receipt"] for item in align["commands"]],
                       "selection": align.get("selection")}
    report_path = root / "camera-report.json"
    camera = _run_command([
        sys.executable, str(CAMERA_REPORT),
        "--model", str(root / "align" / "colmap" / "sparse-txt-1"),
        "--reference", str(loaded["reference"]),
        "--out", str(report_path), "--arm", "cpu",
        "--receipt", str(root / "align" / "colmap" / "sparse-txt-1" / "points3D.txt"),
    ], ROOT, root / "logs" / "camera-report", 300)
    if camera["exit"] != 0 or not report_path.is_file():
        failed = ["camera_report"]
        metrics = None
    else:
        metrics = _load_json(report_path, "camera report")
        failed = camera_gate(metrics, CAMERA_GATES, len(loaded["frames"]))
    result["camera"] = {"ok": not failed, "report": str(report_path),
                        "report_sha256": sha256_file(report_path)
                        if report_path.is_file() else None,
                        "metrics": metrics, "failed_gates": failed,
                        "receipt": camera}
    if failed:
        result["decision"] = ("negative_held" if document["expected"] == "negative"
                              else "failed")
        result["created_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        _write_json(root / "control-run.json", result)
        _write_report(root, result)
        return result
    if document["expected"] == "negative":
        result["decision"] = "negative_failed_camera_gate_passed"
        result["created_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        _write_json(root / "control-run.json", result)
        _write_report(root, result)
        return result
    if skip_dense:
        result["decision"] = "positive_camera_only"
        result["created_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        _write_json(root / "control-run.json", result)
        _write_report(root, result)
        return result
    gate_path = root / "control-gate.json"
    gate = {
        "schema": "arcmesh-cpu-measured-control-gate-v1",
        "decision": "pass",
        "control": result["control"],
        "profile": result["profile"],
        "input": result["input"],
        "camera": {"report": str(report_path),
                   "report_sha256": sha256_file(report_path),
                   "metrics": metrics,
                   "gates": dict(CAMERA_GATES)},
        "align": {"path": str(root / "align"),
                  "tree_sha256": align["tree_sha256"],
                  "receipt": str(root / "align" / "colmap" / "sparse-txt-1" / "points3D.txt"),
                  "receipt_sha256": sha256_file(
                      root / "align" / "colmap" / "sparse-txt-1" / "points3D.txt")},
        "dense": {"path": str(root / "dense")},
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    gate["gate_sha256"] = hashlib.sha256(
        canonical_json(gate).encode("utf-8")).hexdigest()
    _write_json(gate_path, gate)
    try:
        dense = executor.run_stage(profile, "cpu_dense", context,
                                   root / "receipts" / "dense", timeout,
                                   root / "dense")
    except executor.StageFailure as error:
        result["decision"] = "failed"
        result["dense"] = {"ok": False, "code": error.code,
                           "reason": error.reason, "details": error.details}
        result["created_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        _write_json(root / "control-run.json", result)
        _write_report(root, result)
        return result
    result["dense"] = {"ok": True, "tree_sha256": dense["tree_sha256"],
                       "commands": [item["receipt"] for item in dense["commands"]]}
    mesh = root / "dense" / "mesh.ply"
    try:
        vertices, triangles = read_ply(str(mesh))
    except Exception as error:  # noqa: BLE001
        result["decision"] = "failed"
        result["dense"]["mesh_error"] = str(error)
        result["created_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        _write_json(root / "control-run.json", result)
        _write_report(root, result)
        return result
    result["dense"]["mesh"] = str(mesh)
    result["dense"]["mesh_sha256"] = sha256_file(mesh)
    result["dense"]["vertices"] = len(vertices)
    result["dense"]["triangles"] = len(triangles)
    if not vertices or not triangles:
        result["decision"] = "failed"
        result["dense"]["nonempty"] = False
        result["created_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        _write_json(root / "control-run.json", result)
        _write_report(root, result)
        return result
    result["dense"]["nonempty"] = True
    score_path = root / "surface-score.json"
    score = _run_command([
        sys.executable, str(SURFACE_SCORE), "score",
        "--mesh", str(mesh), "--truth", str(loaded["truth"]),
        "--model", str(root / "align" / "colmap" / "sparse-txt-1"),
        "--reference-cameras", str(loaded["reference"]),
        "--tau-mm", "5", "--cap-mm", "30",
        "--accuracy-samples", "3000", "--completeness-samples", "3000",
        "--seed", "12345", "--out", str(score_path),
    ], ROOT, root / "logs" / "surface-score", 600, env=_environment())
    result["surface"] = {"receipt": score, "score": None, "ok": False}
    if score["exit"] == 0 and score_path.is_file():
        value = _load_json(score_path, "surface score")
        f5 = value.get("fscore", {}).get("f")
        p90 = value.get("accuracy", {}).get("known", {}).get("p90")
        result["surface"]["score"] = value
        result["surface"]["f5"] = f5
        result["surface"]["accuracy_p90_mm"] = p90
        result["surface"]["ok"] = (
            isinstance(f5, (int, float)) and not isinstance(f5, bool) and
            f5 >= SURFACE_MIN_F5 and
            isinstance(p90, (int, float)) and not isinstance(p90, bool) and
            p90 <= SURFACE_MAX_P90_MM)
    result["decision"] = "complete" if result["surface"]["ok"] else "failed"
    result["created_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    _write_json(root / "control-run.json", result)
    _write_report(root, result)
    return result


def _write_report(root: Path, result: dict[str, Any]) -> None:
    control = result["control"]
    lines = [
        "# CPU measured-like control",
        "",
        f"- control: `{control['control_id']}` ({control['expected']}, group `{control['group']}`)",
        f"- decision: **{result['decision']}**",
        f"- profile: `{result['profile']['profile_id']}`",
        f"- input: {result['input']['count']} frames",
        "",
    ]
    if result.get("camera") and result["camera"].get("metrics"):
        metrics = result["camera"]["metrics"]
        lines += [
            "## Camera",
            "",
            f"- registered: {metrics.get('registered_images')}/{metrics.get('reference_images')}",
            f"- focal error: {metrics.get('focal_error_pct')}%",
            f"- principal point error: {metrics.get('principal_point_error_px')} px",
            f"- centre RMS: {metrics.get('center_rms_mm')} mm",
            f"- rotation p90: {metrics.get('rotation_p90_deg')} deg",
            f"- failed gates: {', '.join(result['camera']['failed_gates']) or 'none'}",
            "",
        ]
    if result.get("dense") and result["dense"].get("ok"):
        lines += [
            "## Dense",
            "",
            f"- mesh: {result['dense'].get('vertices')} vertices / "
            f"{result['dense'].get('triangles')} triangles",
            "",
        ]
    if result.get("surface") and result["surface"].get("score"):
        score = result["surface"]
        lines += [
            "## Independent surface score",
            "",
            f"- F@5: {score.get('f5')}",
            f"- accuracy p90: {score.get('accuracy_p90_mm')} mm",
            f"- acceptance: {'pass' if score.get('ok') else 'fail'}",
            "",
        ]
    lines.append("Synthetic measured-like control; not a real, held-out or release claim.")
    (root / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--skip-dense", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--timeout-seconds", type=int, default=1800)
    args = parser.parse_args(argv)
    if args.timeout_seconds < 1 or args.timeout_seconds > 86400:
        parser.error("--timeout-seconds must be 1..86400")
    try:
        result = run_control(args.control, args.root, skip_dense=args.skip_dense,
                             dry_run=args.dry_run, timeout=args.timeout_seconds)
    except RunRefusal as error:
        print(json.dumps({"decision": "refuse", "code": error.code,
                          "reason": error.reason, "details": error.details},
                         indent=2, sort_keys=True))
        return 2
    if args.dry_run:
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    print(json.dumps({"decision": result["decision"],
                      "control": result["control"]["control_id"],
                      "run": str(args.root.resolve()),
                      "camera": result.get("camera", {}).get("metrics")
                      if result.get("camera") else None,
                      "surface": {"f5": result.get("surface", {}).get("f5"),
                                  "accuracy_p90_mm": result.get("surface", {}).get(
                                      "accuracy_p90_mm")}
                      if result.get("surface") else None},
                     indent=2, sort_keys=True))
    return 0 if result["decision"] in ("complete", "negative_held",
                                       "positive_camera_only") else 1


if __name__ == "__main__":
    raise SystemExit(main())
