#!/usr/bin/env python3
"""Bounded CPU baseline control run on a fresh generated RGB capture.

Generates a deterministic non-held-out analytic RGB control with
``arcmesh synth-capture``, freezes an inference-side frame list, builds the
evaluation-only reference cameras and truth surface, then executes the installed
CPU COLMAP 4.2.1 + OpenMVS 2.4.0 sequence through the closed stage executor.

The control is in analytic units (sphere radius 1), not a physical-mm claim and
not a held-out benchmark row.  A stage failure is reported with the exact stage,
exit, command receipt and log rather than being hidden.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import cpu_stage_executor  # noqa: E402
import surface_score  # noqa: E402
import benchmark_profile as profiles  # noqa: E402
from score_w2_mesh import write_ply  # noqa: E402

PROFILE = TOOLS / "benchmark_profiles" / "cpu-native-supervisor-v1.json"
ARCMESH = ROOT / "build" / "windows-relwithdebinfo-opt" / "arcmesh.exe"
CAMERA_REPORT = TOOLS / "camera_report.py"
SCHEMA = "arcmesh-cpu-control-run-v1"
ONEAPI_BIN = Path("C:/Program Files (x86)/Intel/oneAPI/2026.1/bin")
OPENCV_BIN = ROOT / ".tools" / "opencv-4.10.0" / "opencv" / "build" / "x64" / "vc16" / "bin"


def environment() -> dict[str, str]:
    env = dict(os.environ)
    prefixes = [str(path) for path in (OPENCV_BIN, ONEAPI_BIN) if path.is_dir()]
    if prefixes:
        env["PATH"] = os.pathsep.join(prefixes + [env.get("PATH", "")])
    return env


ENV = environment()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8")


def read_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def run(command: list[str], cwd: Path, log_stem: Path, timeout: int) -> dict:
    log_stem.parent.mkdir(parents=True, exist_ok=True)
    stdout_path = log_stem.with_suffix(".stdout.txt")
    stderr_path = log_stem.with_suffix(".stderr.txt")
    started = time.monotonic()
    with stdout_path.open("w", encoding="utf-8") as stdout, \
            stderr_path.open("w", encoding="utf-8") as stderr:
        completed = subprocess.run(command, cwd=str(cwd), stdout=stdout, stderr=stderr,
                                   timeout=timeout, check=False, env=ENV)
    return {
        "argv": command,
        "exit": completed.returncode,
        "seconds": round(time.monotonic() - started, 3),
        "stdout": str(stdout_path),
        "stderr": str(stderr_path),
        "stdout_sha256": sha256_file(stdout_path),
        "stderr_sha256": sha256_file(stderr_path),
    }


def parse_model(model: Path) -> tuple[list[dict], dict]:
    images = []
    lines = [line for line in (model / "images.txt").read_text(
        encoding="utf-8", errors="replace").splitlines()
        if not line.lstrip().startswith("#")]
    index = 0
    while index < len(lines):
        line = lines[index]
        index += 1
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) < 10:
            continue
        q = [float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])]
        t = [float(parts[5]), float(parts[6]), float(parts[7])]
        images.append({"q": q, "t": t, "name": parts[9]})
        index += 1  # skip the points2D line, which may be empty
    cameras = {}
    for line in (model / "cameras.txt").read_text(
            encoding="utf-8", errors="replace").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split()
        cameras[int(parts[0])] = {"model": parts[1], "width": int(parts[2]),
                                  "height": int(parts[3]),
                                  "params": [float(item) for item in parts[4:]]}
    return images, cameras


def reference_from_model(model: Path) -> dict:
    images, cameras = parse_model(model)
    first = next(iter(cameras.values()))
    frames = [image["name"] for image in images]
    centers = []
    rotations = []
    for image in images:
        qw, qx, qy, qz = image["q"]
        rotation = surface_score.quat_to_R([qw, qx, qy, qz])
        t = image["t"]
        centers.append([
            -(rotation[0][0] * t[0] + rotation[1][0] * t[1] + rotation[2][0] * t[2]),
            -(rotation[0][1] * t[0] + rotation[1][1] * t[1] + rotation[2][1] * t[2]),
            -(rotation[0][2] * t[0] + rotation[1][2] * t[1] + rotation[2][2] * t[2]),
        ])
        rotations.append([[rotation[j][i] for j in range(3)] for i in range(3)])
    return {
        "schema": "arcmesh-control-reference-frame-v1",
        "selected_frames": frames,
        "reference_focal_px": first["params"][0],
        "reference_principal_point_px": [first["params"][2], first["params"][3]],
        "camera_centers_mm": centers,
        "camera_rotation_camera_to_world": rotations,
        "units_note": "capture analytic units; the field name keeps the benchmark "
                      "reference schema, this is not a physical millimetre claim",
    }


def box_mesh(half: float = 0.8):
    vertices = [
        (-half, -half, -half), (half, -half, -half), (half, half, -half), (-half, half, -half),
        (-half, -half, half), (half, -half, half), (half, half, half), (-half, half, half),
    ]
    triangles = [
        (0, 1, 2), (0, 2, 3), (4, 6, 5), (4, 7, 6),
        (0, 4, 5), (0, 5, 1), (1, 5, 6), (1, 6, 2),
        (2, 6, 7), (2, 7, 3), (3, 7, 4), (3, 4, 0),
    ]
    return vertices, triangles


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--arcmesh", type=Path, default=ARCMESH)
    parser.add_argument("--profile", type=Path, default=PROFILE)
    parser.add_argument("--views", type=int, default=12)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--timeout-seconds", type=int, default=1800)
    parser.add_argument("--texture", choices=("hash", "checker"), default="hash")
    parser.add_argument("--shape", choices=("sphere", "box", "torus"), default="sphere")
    parser.add_argument("--cells-per-unit", type=float, default=16.0)
    parser.add_argument("--skip-dense", action="store_true")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if root.exists():
        print(json.dumps({"decision": "refuse", "code": "root_exists",
                          "reason": f"choose a fresh root: {root}"}))
        return 2
    if not args.arcmesh.is_file():
        print(json.dumps({"decision": "refuse", "code": "tool_missing",
                          "reason": f"arcmesh executable is missing: {args.arcmesh}"}))
        return 2
    root.mkdir(parents=True)
    capture = root / "capture"
    command = [str(args.arcmesh), "synth-capture", "--out", str(capture),
               "--shape", args.shape, "--views", str(args.views),
               "--width", str(args.width), "--height", str(args.height),
               "--resolution", "160", "--block", "8", "--texture", args.texture,
               "--cells-per-unit", str(args.cells_per_unit), "--json"]
    generation = run(command, ROOT, root / "logs" / "synth-capture", 300)
    if generation["exit"] != 0:
        write_json(root / "control-results.json", {
            "schema": SCHEMA, "decision": "failed", "stage": "synth-capture",
            "failure": generation, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                                time.gmtime())})
        print(json.dumps({"decision": "failed", "stage": "synth-capture"}))
        return 1
    images, cameras = parse_model(capture / "model")
    frames = [image["name"] for image in images]
    input_root = root / "input"
    (input_root / "images").mkdir(parents=True)
    for name in frames:
        shutil.copyfile(capture / "images" / name, input_root / "images" / name)
    write_json(input_root / "frames.json", frames)
    write_json(input_root / "align.json", {"schema": "control-align-config-v1"})
    evaluation = root / "evaluation"
    write_json(evaluation / "reference-cameras.json", reference_from_model(capture / "model"))
    if args.shape == "sphere":
        vertices, triangles = surface_score._uv_sphere(1.0, 48, 24)
        truth_note = {"kind": "analytic_sphere", "center": [0, 0, 0], "radius": 1.0}
    elif args.shape == "box":
        vertices, triangles = box_mesh(0.8)
        truth_note = {"kind": "analytic_box", "center": [0, 0, 0],
                      "half_extents": [0.8, 0.8, 0.8],
                      "note": "the synth-capture truth.json analytic_truth field is "
                              "sphere-specific; this control uses the documented analytic "
                              "box half extents 0.8"}
    else:
        parser.error("the control truth surface is implemented for sphere and box only")
    write_ply(str(evaluation / "truth.ply"), vertices, triangles)
    write_json(root / "control.json", {
        "schema": "arcmesh-control-capture-v1",
        "capture": str(capture),
        "input": str(input_root),
        "evaluation": str(evaluation),
        "views": len(frames),
        "image_size": [args.width, args.height],
        "truth": truth_note,
        "frames_sha256": hashlib.sha256(
            json.dumps(frames, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "generation": generation,
    })
    profile, base = profiles.load_profile(args.profile)
    tool_status = profiles.check_tools(profile, base)
    run_root = root / "run"
    executor = TOOLS / "cpu_stage_executor.py"
    stage_results = {}
    failure = None
    for stage, receipt_dir in (("cpu_align", "align"), ("cpu_dense", "dense")):
        if stage == "cpu_dense" and args.skip_dense:
            break
        command = [
            sys.executable, str(executor), "run", "--profile", str(args.profile),
            "--stage", stage, "--input-root", str(input_root),
            "--align", str(run_root / "align"), "--dense", str(run_root / "dense"),
            "--frames", str(input_root / "frames.json"),
            "--receipt-dir", str(run_root / "receipts" / receipt_dir),
            "--timeout-seconds", str(args.timeout_seconds), "--json",
        ]
        completed = run(command, ROOT, root / "logs" / stage, args.timeout_seconds + 60)
        stage_results[stage] = completed
        payload_path = run_root / "receipts" / receipt_dir / "run.json"
        failure_path = run_root / "receipts" / receipt_dir / "failure.json"
        if completed["exit"] != 0:
            failure = {
                "stage": stage,
                "executor_exit": completed["exit"],
                "failure_document": read_json(failure_path) if failure_path.is_file()
                else json.loads(Path(completed["stdout"]).read_text(
                    encoding="utf-8", errors="replace") or "{}"),
                "executor": completed,
            }
            break
        stage_results[stage]["run"] = read_json(payload_path)
    result = {
        "schema": SCHEMA,
        "decision": "complete" if failure is None and not args.skip_dense else
                    ("align-only" if failure is None else "failed"),
        "units": "analytic capture units; the truth sphere has radius 1.0",
        "profile": str(args.profile),
        "tool_status": tool_status,
        "stages": stage_results,
        "failure": failure,
        "camera": None,
        "surface": None,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "note": "Fresh generated non-held-out control. Not a physical-mm, held-out or "
                "release-gate claim.",
    }
    if failure is None and (run_root / "align" / "colmap" / "sparse-txt-1" / "images.txt").is_file():
        camera_log = root / "logs" / "camera-report"
        completed = run([
            sys.executable, str(CAMERA_REPORT),
            "--model", str(run_root / "align" / "colmap" / "sparse-txt-1"),
            "--reference", str(evaluation / "reference-cameras.json"),
            "--out", str(run_root / "camera-report.json"), "--arm", "cpu",
            "--receipt", str(run_root / "align" / "colmap" / "sparse-txt-1" /
                             "points3D.txt"),
        ], ROOT, camera_log, 120)
        if completed["exit"] == 0:
            result["camera"] = {"receipt": completed,
                                "report": read_json(run_root / "camera-report.json")}
    if failure is None and not args.skip_dense and (run_root / "dense" / "mesh.ply").is_file():
        score_path = run_root / "surface-score.json"
        completed = run([
            sys.executable, str(TOOLS / "surface_score.py"), "score",
            "--mesh", str(run_root / "dense" / "mesh.ply"),
            "--truth", str(evaluation / "truth.ply"),
            "--model", str(run_root / "align" / "colmap" / "sparse-txt-1"),
            "--reference-cameras", str(evaluation / "reference-cameras.json"),
            "--tau-mm", "0.05", "--cap-mm", "0.6",
            "--accuracy-samples", "3000", "--completeness-samples", "3000",
            "--seed", "12345", "--out", str(score_path),
        ], ROOT, root / "logs" / "surface-score", 300)
        result["surface"] = {"receipt": completed,
                             "score": read_json(score_path) if score_path.is_file() else None,
                             "units_note": "tau and cap are analytic units; 0.05 = 5% of the "
                                           "unit-radius sphere, not 5 mm"}
    write_json(root / "control-results.json", result)
    lines = [
        "# CPU baseline control run",
        "",
        f"Decision: **{result['decision']}**",
        "",
        "Fresh generated non-held-out analytic RGB control (`arcmesh synth-capture`, "
        f"{len(frames)} views at {args.width}x{args.height}, sphere radius 1 analytic unit). "
        "The CPU sequence is the fixed COLMAP 4.2.1 + OpenMVS 2.4.0 manifest. This is not "
        "a physical-mm, held-out or release-gate claim.",
        "",
        "## Stages",
        "",
    ]
    for stage, receipt in stage_results.items():
        lines.append(f"- `{stage}`: exit {receipt['exit']} in {receipt['seconds']} s "
                     f"(`{receipt['stdout']}`)")
    if failure:
        lines += ["", "## Honest failure", "",
                  f"- stage: `{failure['stage']}`",
                  f"- executor exit: {failure['executor_exit']}",
                  f"- failing receipt: "
                  f"`{failure['failure_document'].get('details', {}).get('receipt', {}).get('receipt')}`"]
    if result["camera"]:
        report = result["camera"]["report"]
        lines += ["", "## Camera", "",
                  f"- registered: {report['registered_images']}/{report['reference_images']}",
                  f"- focal error: {report['focal_error_pct']:.6g}", 
                  f"- centre RMS (analytic units): {report['center_rms_mm']:.6g}",
                  f"- rotation p90: {report['rotation_p90_deg']:.6g} deg"]
    if result["surface"] and result["surface"]["score"]:
        score = result["surface"]["score"]
        lines += ["", "## Surface", "",
                  f"- F@{score['tau_mm']} (analytic units): "
                  f"{score['fscore']['f']:.6g}",
                  f"- recall: {score['fscore']['recall_all_samples']:.6g}",
                  f"- accuracy p90 (analytic units): {score['accuracy']['p90']:.6g}",
                  f"- faces: {score['samples']['accuracy']} accuracy / "
                  f"{score['samples']['completeness']} completeness samples"]
    (root / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"decision": result["decision"],
                      "failure": failure["stage"] if failure else None,
                      "results": str(root / "control-results.json")},
                     indent=2, sort_keys=True))
    return 0 if result["decision"] in ("complete", "align-only") else 1


if __name__ == "__main__":
    sys.exit(main())
