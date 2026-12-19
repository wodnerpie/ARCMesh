#!/usr/bin/env python3
"""Narrowly scoped synthetic qualification for the installed CPU executables.

This is the only entry that may run both fixed CPU stages without the benchmark
workflow's real attempt/camera gate.  It accepts only a sealed fixture manifest
whose ``kind`` is ``synthetic``, whose generator and profile are pinned, and
whose camera gates exactly match the qualification profile.  It writes a
qualification gate after the align camera admission and before dense, preserves
all stage receipts, and reports the independent truth score as evaluation-only
evidence.

It never enables the real benchmark path and never accepts a real/held-out
capture as a qualification fixture.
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

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import benchmark_profile as profiles  # noqa: E402
import cpu_stage_executor as executor  # noqa: E402
import surface_score  # noqa: E402
from artifact_identity import canonical_json, sha256_file, tree_digest  # noqa: E402
from score_w2_mesh import read_ply  # noqa: E402

SCHEMA_FIXTURE = "arcmesh-synthetic-cpu-qualification-fixture-v1"
SCHEMA_GATE = "arcmesh-synthetic-cpu-qualification-gate-v1"
SCHEMA_RESULTS = "arcmesh-synthetic-cpu-qualification-v1"
CAMERA_REPORT = TOOLS / "camera_report.py"
SURFACE_SCORE = TOOLS / "surface_score.py"


def load_json(path: Path, code: str, what: str):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except OSError as exc:
        raise profiles.Refusal(code, f"cannot read {what}: {exc}", path=str(path)) from exc
    except json.JSONDecodeError as exc:
        raise profiles.Refusal(code, f"{what} is not valid JSON: {exc}", path=str(path)) from exc


def verify_seal(document: dict, field: str, code: str) -> None:
    payload = {key: value for key, value in document.items() if key != field}
    expected = hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
    if document.get(field) != expected:
        raise profiles.Refusal(code, f"{field} does not match the document content")


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_exclusive_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")
    descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        remaining = memoryview(data)
        while remaining:
            written = os.write(descriptor, remaining)
            if written <= 0:
                raise OSError("short write while creating qualification gate")
            remaining = remaining[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def load_fixture(path: Path):
    document = load_json(path, "fixture_unavailable", "qualification fixture")
    if not isinstance(document, dict) or document.get("schema") != SCHEMA_FIXTURE:
        raise profiles.Refusal("fixture_invalid", f"fixture schema must be {SCHEMA_FIXTURE!r}")
    if document.get("kind") != "synthetic" or document.get("real_execution_enabled") is not False:
        raise profiles.Refusal("fixture_not_synthetic",
                              "only an explicitly synthetic fixture may be qualified")
    verify_seal(document, "definition_sha256", "fixture_tampered")
    if not isinstance(document.get("predeclared_utc"), str):
        raise profiles.Refusal("fixture_invalid", "predeclared_utc is missing")
    if not str(document.get("fixture_id", "")).startswith("hull-"):
        raise profiles.Refusal("fixture_invalid", "fixture_id is not a declared synthetic hull fixture")
    generator = TOOLS / "synthetic_cpu_fixture.py"
    if document.get("generator") != "tools/synthetic_cpu_fixture.py" or \
            document.get("generator_sha256") != sha256_file(generator):
        raise profiles.Refusal("fixture_generator_mismatch",
                              "fixture generator identity does not match")
    profile_path = Path(document["profile"]["path"]).resolve()
    if not profile_path.is_file() or \
            sha256_file(profile_path) != document["profile"]["sha256"]:
        raise profiles.Refusal("fixture_profile_mismatch",
                              "fixture profile identity does not match")
    profile, base = profiles.load_profile(profile_path)
    if profile.get("kind") != "qualification" or \
            profile.get("execution") != "synthetic-qualification":
        raise profiles.Refusal("fixture_profile_mismatch",
                              "fixture profile is not an explicitly synthetic qualification")
    if document.get("stage_template_sha256") != hashlib.sha256(
            canonical_json(profile["stages"]).encode("utf-8")).hexdigest():
        raise profiles.Refusal("fixture_profile_mismatch",
                              "fixture stage construction does not match the profile")
    if document.get("camera_gates") != profile["camera_admission"]["gates"]:
        raise profiles.Refusal("fixture_gate_mismatch",
                              "fixture camera gates differ from the fixed qualification gates")
    input_info = document["input"]
    input_root = Path(input_info["root"]).resolve()
    if not input_root.is_dir() or tree_digest(input_root) != input_info["tree_sha256"]:
        raise profiles.Refusal("fixture_input_changed", "fixture input tree changed")
    frames = load_json(input_root / input_info["frames"], "fixture_input_changed",
                       "fixture frames")
    frames_sha = hashlib.sha256(canonical_json(frames).encode("utf-8")).hexdigest()
    if frames_sha != input_info["frames_sha256"]:
        raise profiles.Refusal("fixture_input_changed", "fixture frame list changed")
    reference_path = Path(document["evaluation"]["reference"]).resolve()
    truth_path = Path(document["evaluation"]["truth"]).resolve()
    if not reference_path.is_file() or \
            sha256_file(reference_path) != document["evaluation"]["reference_sha256"]:
        raise profiles.Refusal("fixture_evaluation_changed", "fixture reference changed")
    if not truth_path.is_file() or sha256_file(truth_path) != document["evaluation"]["truth_sha256"]:
        raise profiles.Refusal("fixture_evaluation_changed", "fixture truth changed")
    reference = load_json(reference_path, "fixture_evaluation_changed", "fixture reference")
    if reference.get("selected_frames") != frames:
        raise profiles.Refusal("fixture_evaluation_changed",
                              "fixture reference frame order differs from the input frames")
    return document, profile, base, input_root, frames, reference_path, truth_path


def camera_gate(report: dict, gates: dict, expected: int) -> None:
    if report.get("registered_images") != expected or \
            report.get("reference_images") != expected or \
            report.get("registered_images") < gates["registered_images_min"]:
        raise profiles.Refusal("camera_gate_failed",
                              "the qualification alignment did not register the full frame set",
                              registered=report.get("registered_images"), expected=expected)
    for field, limit in (("focal_error_pct", "focal_error_pct_max"),
                         ("principal_point_error_px", "principal_point_error_px_max"),
                         ("center_rms_mm", "center_rms_mm_max"),
                         ("rotation_p90_deg", "rotation_p90_deg_max")):
        value = report.get(field)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            raise profiles.Refusal("camera_gate_failed", f"camera metric {field} is malformed")
        if value > gates[limit]:
            raise profiles.Refusal("camera_gate_failed",
                                  f"camera metric {field} exceeds the fixed gate",
                                  field=field, value=value, limit=gates[limit])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run the single declared synthetic CPU qualification")
    run.add_argument("--fixture", type=Path, required=True)
    run.add_argument("--root", type=Path, required=True)
    run.add_argument("--timeout-seconds", type=int, default=1800)
    run.add_argument("--dry-run", action="store_true",
                     help="verify the fixture/profile and print the fixed stage commands")
    args = parser.parse_args(argv)
    if args.timeout_seconds < 1 or args.timeout_seconds > 86400:
        parser.error("--timeout-seconds must be 1..86400")
    root = args.root.resolve()
    try:
        fixture, profile, base, input_root, frames, reference_path, truth_path = \
            load_fixture(args.fixture.resolve())
        tool_status = profiles.check_tools(profile, base)
        if not all(item["ok"] for item in tool_status):
            raise profiles.Refusal("profile_tool_mismatch", "pinned tool hashes do not match",
                                  tools=tool_status)
        if args.dry_run:
            context = {
                "python": sys.executable,
                "input": input_root.as_posix(),
                "align": (root / "align").as_posix(),
                "dense": (root / "dense").as_posix(),
                "run": root.as_posix(),
            }
            for name in profile["tools"]:
                context[f"tool.{name}"] = executor.tool_path(profile, base, name).as_posix()
            print(json.dumps({
                "decision": "dry-run",
                "fixture_id": fixture["fixture_id"],
                "profile_id": profile["profile_id"],
                "stages": {
                    name: executor.stage_commands(profile["stages"][name], context, name)
                    for name in ("cpu_align", "cpu_dense")
                },
                "input_tree_sha256": fixture["input"]["tree_sha256"],
            }, indent=2, sort_keys=True))
            return 0
        if root.exists():
            raise profiles.Refusal("root_exists", f"choose a fresh qualification root: {root}")
        root.mkdir(parents=True)
        context = {
            "python": sys.executable,
            "input": input_root.as_posix(),
            "align": (root / "align").as_posix(),
            "dense": (root / "dense").as_posix(),
            "run": root.as_posix(),
        }
        for name in profile["tools"]:
            context[f"tool.{name}"] = executor.tool_path(profile, base, name).as_posix()
        result = {
            "schema": SCHEMA_RESULTS,
            "fixture": {"path": str(args.fixture.resolve()),
                        "sha256": sha256_file(args.fixture.resolve()),
                        "fixture_id": fixture["fixture_id"],
                        "definition_sha256": fixture["definition_sha256"]},
            "profile": {"id": profile["profile_id"],
                        "path": fixture["profile"]["path"],
                        "sha256": fixture["profile"]["sha256"]},
            "input": {"root": str(input_root),
                      "tree_sha256": fixture["input"]["tree_sha256"],
                      "frames_sha256": fixture["input"]["frames_sha256"],
                      "count": len(frames)},
            "stages": {},
            "camera": None,
            "dense": None,
            "surface": None,
            "decision": "started",
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        try:
            align = executor.run_stage(profile, "cpu_align", context,
                                       root / "receipts" / "align",
                                       args.timeout_seconds, root / "align")
        except executor.StageFailure as exc:
            result["decision"] = "failed"
            result["failure"] = {"stage": "cpu_align", "code": exc.code,
                                 "reason": exc.reason, "details": exc.details}
            write_json(root / "qualification-results.json", result)
            print(json.dumps(result, indent=2, sort_keys=True))
            return 1
        result["stages"]["cpu_align"] = {
            "tree_sha256": align["tree_sha256"],
            "commands": [receipt["receipt"] for receipt in align["commands"]],
        }
        report_path = root / "camera-report.json"
        report_command = [
            sys.executable, str(CAMERA_REPORT),
            "--model", str(root / "align" / "colmap" / "sparse-txt-1"),
            "--reference", str(reference_path), "--out", str(report_path),
            "--arm", "cpu",
            "--receipt", str(root / "align" / "colmap" / "sparse-txt-1" / "points3D.txt"),
        ]
        completed = subprocess.run(report_command, capture_output=True, text=True, timeout=120)
        if completed.returncode != 0 or not report_path.is_file():
            result["decision"] = "failed"
            result["failure"] = {"stage": "camera", "code": "camera_report_failed",
                                 "reason": completed.stderr[-2000:]}
            write_json(root / "qualification-results.json", result)
            print(json.dumps(result, indent=2, sort_keys=True))
            return 1
        report = json.loads(report_path.read_text(encoding="utf-8"))
        try:
            camera_gate(report, fixture["camera_gates"], len(frames))
        except profiles.Refusal as exc:
            result["decision"] = "failed"
            result["camera"] = {"ok": False, "report": str(report_path),
                                "metrics": report, "code": exc.code, "reason": exc.reason}
            write_json(root / "qualification-results.json", result)
            print(json.dumps(result, indent=2, sort_keys=True))
            return 1
        result["camera"] = {"ok": True, "report": str(report_path),
                            "report_sha256": sha256_file(report_path),
                            "metrics": {key: report[key] for key in (
                                "registered_images", "reference_images",
                                "focal_error_pct", "principal_point_error_px",
                                "center_rms_mm", "rotation_p90_deg")},
                            "gates": fixture["camera_gates"]}
        gate_path = root / "qualification-gate.json"
        gate = {
            "schema": SCHEMA_GATE,
            "decision": "pass",
            "fixture": result["fixture"],
            "profile": result["profile"],
            "input": result["input"],
            "align": {
                "path": str(root / "align"),
                "tree_sha256": align["tree_sha256"],
                "receipt": str(root / "align" / "colmap" / "sparse-txt-1" / "points3D.txt"),
                "receipt_sha256": sha256_file(
                    root / "align" / "colmap" / "sparse-txt-1" / "points3D.txt"),
            },
            "camera": result["camera"],
            "reference": {"path": str(reference_path),
                          "sha256": sha256_file(reference_path)},
            "dense": {"path": str(root / "dense")},
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        gate["gate_sha256"] = hashlib.sha256(
            canonical_json(gate).encode("utf-8")).hexdigest()
        write_exclusive_json(gate_path, gate)
        try:
            dense = executor.run_stage(profile, "cpu_dense", context,
                                       root / "receipts" / "dense",
                                       args.timeout_seconds, root / "dense")
        except executor.StageFailure as exc:
            result["decision"] = "failed"
            result["failure"] = {"stage": "cpu_dense", "code": exc.code,
                                 "reason": exc.reason, "details": exc.details}
            write_json(root / "qualification-results.json", result)
            print(json.dumps(result, indent=2, sort_keys=True))
            return 1
        result["stages"]["cpu_dense"] = {
            "tree_sha256": dense["tree_sha256"],
            "commands": [receipt["receipt"] for receipt in dense["commands"]],
        }
        mesh = root / "dense" / "mesh.ply"
        try:
            vertices, triangles = read_ply(str(mesh))
        except Exception as exc:  # noqa: BLE001
            result["decision"] = "failed"
            result["failure"] = {"stage": "dense", "code": "dense_mesh_invalid",
                                 "reason": str(exc)}
            write_json(root / "qualification-results.json", result)
            print(json.dumps(result, indent=2, sort_keys=True))
            return 1
        result["dense"] = {"mesh": str(mesh), "sha256": sha256_file(mesh),
                           "vertices": len(vertices), "triangles": len(triangles),
                           "nonempty": bool(vertices and triangles)}
        if not vertices or not triangles:
            result["decision"] = "failed"
            result["failure"] = {"stage": "dense", "code": "dense_mesh_empty"}
            write_json(root / "qualification-results.json", result)
            print(json.dumps(result, indent=2, sort_keys=True))
            return 1
        score_path = root / "surface-score.json"
        score_command = [
            sys.executable, str(SURFACE_SCORE), "score",
            "--mesh", str(mesh), "--truth", str(truth_path),
            "--model", str(root / "align" / "colmap" / "sparse-txt-1"),
            "--reference-cameras", str(reference_path),
            "--tau-mm", str(fixture["surface"]["tau_mm"]),
            "--cap-mm", str(fixture["surface"]["cap_mm"]),
            "--accuracy-samples", "3000", "--completeness-samples", "3000",
            "--seed", "12345", "--out", str(score_path),
        ]
        completed = subprocess.run(score_command, capture_output=True, text=True, timeout=600)
        if completed.returncode != 0 or not score_path.is_file():
            result["decision"] = "failed"
            result["failure"] = {"stage": "surface", "code": "surface_score_failed",
                                 "reason": completed.stdout[-2000:] + completed.stderr[-2000:]}
        else:
            score = json.loads(score_path.read_text(encoding="utf-8"))
            result["surface"] = {"path": str(score_path), "sha256": sha256_file(score_path),
                                 "fscore": score.get("fscore"),
                                 "accuracy": score.get("accuracy"),
                                 "completeness": score.get("completeness"),
                                 "note": "evaluation-only truth score; no native reference arm"}
            result["decision"] = "complete"
        result["gate"] = {"path": str(gate_path), "sha256": sha256_file(gate_path),
                          "gate_sha256": gate["gate_sha256"]}
        result["created_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        write_json(root / "qualification-results.json", result)
        report_lines = [
            "# Synthetic CPU qualification",
            "",
            f"Decision: **{result['decision']}**",
            "",
            f"- fixture: `{fixture['fixture_id']}` (`{args.fixture.resolve()}`)",
            f"- profile: `{profile['profile_id']}`",
            f"- align commands: {len(align['commands'])}; dense commands: {len(dense['commands'])}",
            f"- camera: {result['camera']['metrics']}",
            f"- dense mesh: {len(vertices)} vertices / {len(triangles)} triangles",
            f"- truth score: {json.dumps(result['surface']['fscore'], sort_keys=True) if result['surface'] else 'unavailable'}",
            "",
            "The truth/reference data were evaluation-only; the stage executor saw only the "
            "fixture input images and frame list. This is a synthetic qualification, not a "
            "real or held-out benchmark result.",
        ]
        (root / "REPORT.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    except profiles.Refusal as exc:
        print(json.dumps({"decision": "refuse", "code": exc.code, "reason": exc.reason,
                          "details": exc.details}, indent=2, sort_keys=True))
        return 2


if __name__ == "__main__":
    sys.exit(main())
