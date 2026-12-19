#!/usr/bin/env python3
"""Frozen W29 topology-support camera and same-photo comparison runner.

The camera policy is the frozen W26/W27 policy: the W25 grouped,
cost-evidenced whole-camera guard plus the existing opt-in ``--island-bridge``.
The only dense-policy change is ``--scale auto``: the candidate dense stage spends
the source resolution up to the 512x512 supported working grid (resolved by
``surface::supportedResolutionScale``) instead of the fixed 0.25 default.  Controls are fresh closed-path, ordinary
ring and planar negative fixtures with view counts of 24 or 32; the camera gate
always requires exact N/N for the given control.

Two explicit modes:

``camera``
    Run the frozen native candidate once on one sealed control, gate the model
    with the frozen reference-camera report, and for a negative require exit
    non-zero with no published model.  No dense stage.

``full``
    Run the approved CPU comparator arm first, then the frozen native candidate,
    require both camera gates before any dense stage, run both dense arms, score
    both meshes against the untouched truth, and apply the frozen comparison
    gate.  The native arm may reuse the exact qualification align tree
    (``--native-align``) so the comparison is not a rerun.

There are no retries, no fallbacks and no threshold overrides.  Every path is
created fresh; an existing root is refused.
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

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
W29_ROOT = Path("D:/ARCMesh/W29-topology-admission-20261211")
W29_BIN = W29_ROOT / "bin"
NATIVE_CLI = W29_BIN / "arcmesh.exe"
CANDIDATE_BINARY_SHA256 = "ac8c4e4d8d0837878954a48467bf5423f553bbd01ba883bc03b85745ee334d2d"
CPU_PROFILE = TOOLS / "benchmark_profiles" / \
    "cpu-rgb-init-staged-24-real-release-smooth0-v1.json"
CAMERA_REPORT = TOOLS / "camera_report.py"
SURFACE_SCORE = TOOLS / "surface_score.py"
VALIDATE_GLB = TOOLS / "validate_glb.py"
BLENDER = Path("C:/Program Files/Blender Foundation/Blender 5.2/blender.exe")
NATIVE_DENSE_SOURCE = TOOLS / "benchmark_profiles" / \
    "native-synthetic-a770-qualification-v1.json"

SCHEMA_RUN = "arcmesh-w29-run-v1"
ALLOWED_CONTROL_SCHEMAS = {
    "arcmesh-w27-closed-path-control-v1",
    "arcmesh-measured-like-control-v1",
    "arcmesh-w20-negative-control-v1",
}
ALLOWED_VIEW_COUNTS = (24, 32)
CAMERA_GATES = {
    "registered_images": "exact N/N",
    "focal_error_pct_max": 10.0,
    "principal_point_error_px_max": 80.0,
    "center_rms_mm_max": 5.0,
    "rotation_p90_deg_max": 2.0,
}
CPU_SURFACE_FLOOR = {
    "f5_min": 0.85,
    "recall_min": 0.95,
    "accuracy_p90_max_mm": 10.0,
}
SURFACE = {"tau_mm": 5.0, "cap_mm": 30.0, "samples": 3000, "seed": 12345}
# W28 reserved comparison's retained native topology.  The successor may not
# regress on the same closed-path failure class: fewer or equal components,
# fewer or equal boundary edges, and at least the same largest-component share.
PREDECESSOR_TOPOLOGY = {
    "components_max": 51,
    "boundary_edges_max": 364,
    "largest_component_face_fraction_min": 0.9948822754450563,
}
ALIGN_TIMEOUT_SECONDS = 3600
DENSE_TIMEOUT_SECONDS = 1800
SCORE_TIMEOUT_SECONDS = 900
PRESERVE_TIMEOUT_SECONDS = 1500
BLENDER_TIMEOUT_SECONDS = 600
NATIVE_ALIGN_FLAGS = [
    "--device", "cpu",
    "--extractor", "opencv",
    "--verifier", "native",
    "--native-pose-refine",
    "--pnp-local",
    "--calibrated-essential-refit",
    "--rank-common",
    "--camera-qualification-guard",
    "--island-bridge",
]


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


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def _tree_digest(root: Path) -> str:
    from artifact_identity import tree_digest
    return tree_digest(root)


def _seal(document: dict[str, Any], field: str) -> dict[str, Any]:
    document[field] = hashlib.sha256(
        _canonical_json({key: value for key, value in document.items()
                         if key != field}).encode("utf-8")).hexdigest()
    return document


def _verify_seal(document: dict[str, Any], field: str) -> None:
    expected = hashlib.sha256(
        _canonical_json({key: value for key, value in document.items()
                         if key != field}).encode("utf-8")).hexdigest()
    if document.get(field) != expected:
        raise RunRefusal("control_tampered", f"{field} does not match the control content")


def _environment() -> dict[str, str]:
    import native_qualification as nq  # local import keeps the tool importable
    env = nq.runtime_environment()
    prefix = os.pathsep.join([str(W29_BIN.resolve()), env.get("PATH", "")])
    env["PATH"] = prefix
    env["Path"] = prefix
    return env


def _run(argv: list[str], cwd: Path, stdout_path: Path, stderr_path: Path,
         timeout: int, env: dict[str, str]) -> dict[str, Any]:
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    stderr_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    timed_out = False
    try:
        with stdout_path.open("w", encoding="utf-8") as stdout, \
                stderr_path.open("w", encoding="utf-8") as stderr:
            stdout.write("$ " + subprocess.list2cmdline(argv) + "\n")
            stdout.flush()
            try:
                completed = subprocess.run(argv, cwd=str(cwd), stdout=stdout,
                                           stderr=stderr, timeout=timeout,
                                           check=False, env=env)
                exit_code = completed.returncode
            except subprocess.TimeoutExpired:
                timed_out = True
                exit_code = -9
            except OSError as error:
                raise RunRefusal("command_not_started",
                                 f"could not start {argv[0]}: {error}",
                                 argv=argv) from error
    except OSError as error:
        raise RunRefusal("log_write_failed", f"cannot write command logs: {error}",
                         path=str(stdout_path)) from error
    seconds = round(time.monotonic() - started, 6)
    receipt = {
        "argv": argv,
        "cwd": str(cwd.resolve()),
        "seconds": seconds,
        "timed_out": timed_out,
        "exit_code": exit_code,
        "stdout": str(stdout_path),
        "stderr": str(stderr_path),
        "stdout_sha256": _sha256(stdout_path),
        "stderr_sha256": _sha256(stderr_path),
    }
    if timed_out:
        raise RunRefusal("command_timeout", f"command timed out after {timeout}s",
                         receipt=receipt)
    return receipt


def _parse_json_stdout(path: Path, what: str) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    for line in reversed([line.strip() for line in text.splitlines() if line.strip()]):
        if line.startswith("{"):
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                return value
    raise RunRefusal("json_stdout_missing", f"{what} did not print a JSON object",
                     path=str(path))


def load_control(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if path.is_dir():
        path = path / "control.json"
    root = path.parent
    document = _load_json(path, "control manifest")
    if not isinstance(document, dict):
        raise RunRefusal("control_invalid", "control manifest is not an object")
    if document.get("schema") not in ALLOWED_CONTROL_SCHEMAS:
        raise RunRefusal("control_invalid",
                         f"unexpected control schema {document.get('schema')!r}")
    _verify_seal(document, "control_sha256")
    expected = document.get("expected")
    if expected not in ("positive", "negative"):
        raise RunRefusal("control_invalid", "control expected must be positive or negative")
    input_block = document.get("input") or {}
    input_root = Path(input_block.get("root") or (root / "input"))
    frames_path = input_root / str(input_block.get("frames", "frames.json"))
    images = input_root / str(input_block.get("images", "images"))
    frames = _load_json(frames_path, "ordered frames")
    if not isinstance(frames, list) or not frames or \
            not all(isinstance(item, str) and item for item in frames):
        raise RunRefusal("frames_invalid", "frames must be a non-empty string array")
    names = sorted(entry.name for entry in images.iterdir() if entry.is_file())
    if sorted(frames) != names:
        raise RunRefusal("input_frame_mismatch",
                         "input images do not match the ordered frames",
                         missing=sorted(set(frames) - set(names)),
                         extra=sorted(set(names) - set(frames)))
    if len(frames) not in ALLOWED_VIEW_COUNTS:
        raise RunRefusal("control_view_count",
                         f"expected one of {ALLOWED_VIEW_COUNTS} views, got {len(frames)}")
    stored_tree = input_block.get("tree_sha256")
    actual_tree = _tree_digest(input_root)
    if stored_tree is not None and stored_tree != actual_tree:
        raise RunRefusal("input_tree_changed", "input tree hash differs from the control",
                         expected=stored_tree, actual=actual_tree)
    evaluation = document.get("evaluation") or {}
    reference = Path(evaluation.get("reference") or
                     (root / "evaluation" / "reference-cameras.json"))
    if not reference.is_file():
        raise RunRefusal("reference_missing", f"reference cameras are missing: {reference}")
    stored_reference = evaluation.get("reference_sha256")
    if stored_reference is not None and stored_reference != _sha256(reference):
        raise RunRefusal("reference_changed", "reference camera hash differs from the control")
    truth = None
    if evaluation.get("truth"):
        truth = Path(evaluation["truth"])
        if not truth.is_file():
            raise RunRefusal("truth_missing", f"truth mesh is missing: {truth}")
        if evaluation.get("truth_sha256") != _sha256(truth):
            raise RunRefusal("truth_changed", "truth mesh hash differs from the control")
    elif (root / "evaluation" / "truth.ply").is_file():
        truth = root / "evaluation" / "truth.ply"
    generator = document.get("generator")
    generator_sha = document.get("generator_sha256")
    if generator and generator_sha:
        generator_path = Path(generator)
        if not generator_path.is_absolute():
            generator_path = ROOT / generator_path
        if generator_path.is_file() and _sha256(generator_path) != generator_sha:
            raise RunRefusal("generator_changed",
                             f"generator hash differs from the control: {generator}")
    return {
        "path": path,
        "root": root,
        "document": document,
        "expected": expected,
        "input_root": input_root,
        "images": images,
        "frames_path": frames_path,
        "frames": frames,
        "reference": reference,
        "truth": truth,
        "input_tree_sha256": actual_tree,
        "control_sha256": document["control_sha256"],
        "control_file_sha256": _sha256(path),
    }


def camera_gate(report: dict[str, Any], expected: int) -> dict[str, Any]:
    failed: list[str] = []
    def number(name: str) -> float:
        value = report.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            failed.append(name)
            return float("nan")
        return float(value)
    registered = report.get("registered_images")
    reference = report.get("reference_images")
    if registered != expected or reference != expected:
        failed.append("registered_images")
    focal = number("focal_error_pct")
    pp = number("principal_point_error_px")
    center = number("center_rms_mm")
    rotation = number("rotation_p90_deg")
    for value, limit, name in (
            (focal, CAMERA_GATES["focal_error_pct_max"], "focal_error_pct"),
            (pp, CAMERA_GATES["principal_point_error_px_max"], "principal_point_error_px"),
            (center, CAMERA_GATES["center_rms_mm_max"], "center_rms_mm"),
            (rotation, CAMERA_GATES["rotation_p90_deg_max"], "rotation_p90_deg")):
        if value != value or value < 0 or value > limit:
            failed.append(name)
    return {
        "pass": not failed,
        "failed_gates": failed,
        "gates": dict(CAMERA_GATES),
        "metrics": {name: report.get(name) for name in (
            "registered_images", "reference_images", "focal_error_pct",
            "principal_point_error_px", "center_rms_mm", "rotation_p90_deg")},
    }


def _camera_report(root: Path, control: dict[str, Any], model: Path,
                   arm: str, env: dict[str, str]) -> dict[str, Any]:
    out = root / f"camera-report-{arm}.json"
    receipt = model / "points3D.txt"
    if not receipt.is_file():
        receipt = model / "colmap" / "sparse-txt-1" / "points3D.txt"
    argv = [
        sys.executable, str(CAMERA_REPORT),
        "--model", str(model),
        "--reference", str(control["reference"]),
        "--out", str(out), "--arm", arm,
        "--receipt", str(receipt),
    ]
    command = _run(argv, ROOT, root / "logs" / f"camera-{arm}.stdout.txt",
                   root / "logs" / f"camera-{arm}.stderr.txt", 300, env)
    if command["exit_code"] != 0 or not out.is_file():
        raise RunRefusal("camera_report_failed",
                         f"{arm} camera report did not complete", receipt=command)
    report = _load_json(out, f"{arm} camera report")
    gate = camera_gate(report, len(control["frames"]))
    gate["report_path"] = str(out)
    gate["report_sha256"] = _sha256(out)
    gate["receipt_path"] = str(receipt)
    gate["receipt_sha256"] = _sha256(receipt) if receipt.is_file() else None
    gate["receipt"] = command
    return gate


def native_align(root: Path, control: dict[str, Any], env: dict[str, str]) -> dict[str, Any]:
    align = root / "native" / "align"
    if align.exists():
        raise RunRefusal("native_align_not_fresh", f"native align output exists: {align}")
    (root / "native").mkdir(parents=True, exist_ok=True)
    argv = [
        str(NATIVE_CLI), "align",
        "--images", str(control["images"]),
        "--output", str(align),
        *NATIVE_ALIGN_FLAGS,
        "--max-images", str(len(control["frames"])),
        "--json",
    ]
    stdout_path = root / "native" / "align.stdout.json"
    stderr_path = root / "native" / "align.stderr.log"
    command = _run(argv, W29_BIN, stdout_path, stderr_path,
                   ALIGN_TIMEOUT_SECONDS, env)
    report = None
    try:
        report = _parse_json_stdout(stdout_path, "native align")
    except RunRefusal:
        report = None
    record = {
        "command": command,
        "align": str(align),
        "align_report": report,
    }
    if command["exit_code"] != 0:
        raise RunRefusal("native_align_failed", "native align exited non-zero",
                         record=record)
    if report is None:
        raise RunRefusal("native_align_json_missing",
                         "native align printed no JSON report", record=record)
    if report.get("images_registered") != len(control["frames"]):
        raise RunRefusal("native_registration_incomplete",
                         f"native registered {report.get('images_registered')} of "
                         f"{len(control['frames'])}", report=report)
    qualification = report.get("camera_qualification") or {}
    baseline = qualification.get("baseline_admission") or {}
    bridge = report.get("island_bridge") or {}
    if report.get("failure"):
        raise RunRefusal("native_failure", f"native align reported: {report['failure']}",
                         report=report)
    if qualification.get("abstain") is True:
        raise RunRefusal("native_guard_abstain",
                         f"native guard abstained: {qualification.get('decision')}",
                         report=report)
    if qualification.get("pass") is not True:
        raise RunRefusal("native_guard_failed",
                         f"native guard did not pass: {qualification.get('decision')}",
                         report=report)
    if baseline.get("pass") is not True:
        raise RunRefusal("native_baseline_failed",
                         f"native baseline admission did not pass: {baseline.get('reason')}",
                         report=report)
    if bridge.get("enabled") is not True:
        raise RunRefusal("native_bridge_disabled",
                         "the prospective --island-bridge addition was not active",
                         report=report)
    record["guard"] = qualification
    record["bridge"] = bridge
    _write_json(root / "native" / "align-summary.json", record)
    return record


def _cpu_profile() -> tuple[dict[str, Any], Path]:
    import benchmark_profile as profiles
    profile, base = profiles.load_profile(CPU_PROFILE)
    status = profiles.check_tools(profile, base)
    if not all(item["ok"] for item in status):
        raise RunRefusal("profile_tool_mismatch", "pinned CPU profile tools do not match",
                         tools=[item for item in status if not item["ok"]])
    return profile, base


def _cpu_context(root: Path, control: dict[str, Any], profile: dict[str, Any],
                 base: Path) -> dict[str, str]:
    import benchmark_profile as profiles
    context = {
        "python": sys.executable,
        "input": control["input_root"].as_posix(),
        "align": (root / "cpu" / "align").as_posix(),
        "dense": (root / "cpu" / "dense").as_posix(),
        "run": (root / "cpu").as_posix(),
    }
    for name in profile.get("tools") or {}:
        context[f"tool.{name}"] = profiles.tool_path(profile, base, name).as_posix()
    return context


def cpu_align(root: Path, control: dict[str, Any], env: dict[str, str]) -> dict[str, Any]:
    import cpu_stage_executor as executor
    profile, base = _cpu_profile()
    os.environ["PATH"] = env["PATH"]
    os.environ["Path"] = env["Path"]
    context = _cpu_context(root, control, profile, base)
    summary = executor.run_stage(profile, "cpu_align", context,
                                 root / "receipts" / "cpu-align",
                                 ALIGN_TIMEOUT_SECONDS, root / "cpu" / "align")
    _write_json(root / "cpu" / "align-summary.json", summary)
    return summary


def cpu_dense(root: Path, control: dict[str, Any], env: dict[str, str]) -> dict[str, Any]:
    import cpu_stage_executor as executor
    profile, base = _cpu_profile()
    os.environ["PATH"] = env["PATH"]
    os.environ["Path"] = env["Path"]
    context = _cpu_context(root, control, profile, base)
    summary = executor.run_stage(profile, "cpu_dense", context,
                                 root / "receipts" / "cpu-dense",
                                 DENSE_TIMEOUT_SECONDS, root / "cpu" / "dense")
    _write_json(root / "cpu" / "dense-summary.json", summary)
    return summary


def native_dense_argv(root: Path, control: dict[str, Any]) -> list[str]:
    """The one frozen dense command: only ``--scale auto`` differs from W27."""
    dense = root / "native" / "dense"
    return [
        str(NATIVE_CLI), "reconstruct",
        "--model", str(root / "native" / "align"),
        "--images", str(control["images"]),
        "--run", str(dense),
        "--device", "cpu",
        "--scale", "auto",
        "--refine", "8",
        "--consistency", "3",
        "--consistency-local-tol",
        "--extract-min-weight", "1.1",
        "--extract-component-support",
        "--freeze", str(dense / "baseline.json"),
        "--geometry-only",
        "--json",
    ]


def native_dense(root: Path, control: dict[str, Any], env: dict[str, str]) -> dict[str, Any]:
    align = root / "native" / "align"
    dense = root / "native" / "dense"
    if dense.exists() and any(dense.iterdir()):
        raise RunRefusal("native_dense_not_fresh", f"native dense output exists: {dense}")
    dense.mkdir(parents=True, exist_ok=True)
    argv = native_dense_argv(root, control)
    command = _run(argv, W29_BIN, root / "logs" / "native-dense.stdout.txt",
                   root / "logs" / "native-dense.stderr.txt",
                   DENSE_TIMEOUT_SECONDS, env)
    mesh = dense / "mesh.ply"
    manifest = _load_json(dense / "manifest.json", "native dense manifest") \
        if (dense / "manifest.json").is_file() else None
    record = {
        "command": command,
        "dense": str(dense),
        "mesh": str(mesh),
        "mesh_sha256": _sha256(mesh) if mesh.is_file() else None,
        "manifest": manifest,
    }
    if command["exit_code"] != 0:
        raise RunRefusal("native_dense_failed", "native dense exited non-zero",
                         record=record)
    if not mesh.is_file() or mesh.stat().st_size == 0:
        raise RunRefusal("native_dense_mesh_missing", "native dense did not publish mesh.ply",
                         record=record)
    if manifest is not None and (manifest.get("run") or {}).get("ok") is not True:
        raise RunRefusal("native_dense_manifest_failed",
                         "native dense manifest did not record a completed run",
                         record=record)
    _write_json(root / "native" / "dense-summary.json", record)
    return record


def _score(root: Path, control: dict[str, Any], model: Path, mesh: Path,
           tag: str, env: dict[str, str]) -> dict[str, Any]:
    if control["truth"] is None:
        raise RunRefusal("truth_missing", "score requested without a truth mesh")
    out = root / f"surface-score-{tag}.json"
    argv = [
        sys.executable, str(SURFACE_SCORE), "score",
        "--mesh", str(mesh),
        "--truth", str(control["truth"]),
        "--model", str(model),
        "--reference-cameras", str(control["reference"]),
        "--tau-mm", str(SURFACE["tau_mm"]),
        "--cap-mm", str(SURFACE["cap_mm"]),
        "--accuracy-samples", str(SURFACE["samples"]),
        "--completeness-samples", str(SURFACE["samples"]),
        "--seed", str(SURFACE["seed"]),
        "--out", str(out),
    ]
    command = _run(argv, ROOT, root / "logs" / f"score-{tag}.stdout.txt",
                   root / "logs" / f"score-{tag}.stderr.txt",
                   SCORE_TIMEOUT_SECONDS, env)
    if command["exit_code"] != 0 or not out.is_file():
        raise RunRefusal("surface_score_failed", f"{tag} surface score failed",
                         receipt=command)
    score = _load_json(out, f"{tag} surface score")
    f5 = (score.get("fscore") or {}).get("f")
    precision = (score.get("fscore") or {}).get("precision_all_samples")
    recall = (score.get("fscore") or {}).get("recall_all_samples")
    p90 = ((score.get("accuracy") or {}).get("known") or {}).get("p90")
    for value in (f5, precision, recall, p90):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise RunRefusal("surface_score_invalid",
                             f"{tag} surface score lacks numeric metrics",
                             score=score)
    return {
        "path": str(out),
        "sha256": _sha256(out),
        "f5": float(f5),
        "precision": float(precision),
        "recall": float(recall),
        "accuracy_p90_mm": float(p90),
        "score": score,
        "receipt": command,
    }


def _mesh_topology(mesh_path: Path) -> dict[str, Any]:
    from score_w2_mesh import read_ply
    vertices, triangles = read_ply(str(mesh_path))
    parent = list(range(len(vertices)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    edge_count: dict[tuple[int, int], int] = {}
    areas: dict[int, float] = {}
    comp_faces: dict[int, int] = {}
    for triangle in triangles:
        a, b, c = triangle
        union(a, b)
        union(b, c)
        for u, v in ((a, b), (b, c), (c, a)):
            key = (min(u, v), max(u, v))
            edge_count[key] = edge_count.get(key, 0) + 1
    for triangle in triangles:
        a, b, c = triangle
        root = find(a)
        comp_faces[root] = comp_faces.get(root, 0) + 1
        pa, pb, pc = vertices[a], vertices[b], vertices[c]
        ux, uy, uz = pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]
        wx, wy, wz = pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]
        cx, cy, cz = uy * wz - uz * wy, uz * wx - ux * wz, ux * wy - uy * wx
        areas[root] = areas.get(root, 0.0) + 0.5 * math.sqrt(cx * cx + cy * cy + cz * cz)
    boundary = sum(1 for count in edge_count.values() if count == 1)
    nonmanifold = sum(1 for count in edge_count.values() if count > 2)
    repeated = sum(1 for triangle in triangles if len(set(triangle)) != 3)
    total_area = sum(areas.values())
    largest_area = max(areas.values(), default=0.0)
    largest_faces = max(comp_faces.values(), default=0)
    return {
        "vertices": len(vertices),
        "faces": len(triangles),
        "components": len(comp_faces),
        "largest_component_faces": largest_faces,
        "largest_component_face_fraction":
            largest_faces / len(triangles) if triangles else 0.0,
        "largest_component_area_fraction": largest_area / total_area if total_area else 0.0,
        "boundary_edges": boundary,
        "non_manifold_edges": nonmanifold,
        "repeated_index_triangles": repeated,
        "area": total_area,
        "component_faces": sorted(comp_faces.values(), reverse=True)[:32],
        "component_areas": sorted(areas.values(), reverse=True)[:32],
    }


def _apply_alignment(vertices, alignment: dict[str, Any]):
    scale = float(alignment["scale"])
    rotation = alignment["rotation"]
    translation = alignment["translation"]
    result = []
    for x, y, z in vertices:
        result.append([
            scale * (rotation[0][0] * x + rotation[0][1] * y + rotation[0][2] * z)
            + translation[0],
            scale * (rotation[1][0] * x + rotation[1][1] * y + rotation[1][2] * z)
            + translation[1],
            scale * (rotation[2][0] * x + rotation[2][1] * y + rotation[2][2] * z)
            + translation[2],
        ])
    return result


def _component_areas_aligned(mesh_path: Path, alignment: dict[str, Any]):
    from score_w2_mesh import read_ply
    vertices, triangles = read_ply(str(mesh_path))
    vertices = _apply_alignment(vertices, alignment)
    parent = list(range(len(vertices)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for a, b, c in triangles:
        union(a, b)
        union(b, c)
    stats: dict[int, dict[str, Any]] = {}
    for a, b, c in triangles:
        pa, pb, pc = vertices[a], vertices[b], vertices[c]
        ux, uy, uz = pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]
        wx, wy, wz = pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]
        cx, cy, cz = uy * wz - uz * wy, uz * wx - ux * wz, ux * wy - uy * wx
        area = 0.5 * math.sqrt(cx * cx + cy * cy + cz * cz)
        root = find(a)
        record = stats.setdefault(root, {"faces": 0, "area": 0.0, "sum": [0.0, 0.0, 0.0]})
        record["faces"] += 1
        record["area"] += area
        for k in range(3):
            record["sum"][k] += area * (pa[k] + pb[k] + pc[k]) / 3.0
    total = sum(record["area"] for record in stats.values())
    for record in stats.values():
        record["area_fraction"] = record["area"] / total if total else 0.0
        if record["area"] > 0:
            record["centroid"] = [value / record["area"] for value in record["sum"]]
        else:
            record["centroid"] = [0.0, 0.0, 0.0]
        del record["sum"]
    return sorted(stats.values(), key=lambda record: record["area"], reverse=True), vertices


def _dense_gate(control: dict[str, Any], root: Path, mesh_path: Path,
                score: dict[str, Any]) -> dict[str, Any]:
    topology = _mesh_topology(mesh_path)
    support_path = mesh_path.parent / "extract-support.json"
    support = _load_json(support_path, "extract support") if support_path.is_file() else None
    thin_control = control["document"].get("kind") == "synthetic_thin_gap_small_part_control"
    failures: list[str] = []
    if score["f5"] < 0.97:
        failures.append("f5_below_0.97")
    if score["recall"] < (0.90 if thin_control else 0.99):
        failures.append("recall_below_floor")
    if score["accuracy_p90_mm"] > 10.0:
        failures.append("accuracy_p90_above_10mm")
    if topology["non_manifold_edges"] != 0:
        failures.append("non_manifold_edges")
    largest_floor = 0.90 if thin_control else 0.99
    if topology["largest_component_face_fraction"] < largest_floor:
        failures.append("largest_component_below_floor")
    if support is None:
        failures.append("extract_support_missing")
    else:
        if support.get("components_after", 0) > support.get("components_before", 0):
            failures.append("component_count_regressed")
        for component in support.get("components", []):
            if component.get("retained") is False:
                if (component.get("median_depth_views", 0) >= 2 or
                        component.get("median_weight", 0.0) >= 1.1):
                    failures.append("removed_component_was_supported")
    thin = None
    if control["document"].get("kind") == "synthetic_thin_gap_small_part_control":
        alignment = score["score"]["alignment"]
        components, vertices = _component_areas_aligned(mesh_path, alignment)
        small = [
            component for component in components
            if component["area_fraction"] >= 0.01
            and component["centroid"][1] >= 55.0
            and math.dist(component["centroid"], (0.0, 84.0, 0.0)) <= 25.0
        ]
        gap_vertices = sum(
            1 for point in vertices
            if 61.0 < point[1] < 65.0 and point[0] ** 2 + point[2] ** 2 < 10.0 ** 2)
        thin = {
            "components": len(components),
            "small_component_area_fraction":
                small[0]["area_fraction"] if small else 0.0,
            "small_component_centroid": small[0]["centroid"] if small else None,
            "gap_vertices": gap_vertices,
            "components_detail": components[:8],
        }
        if len(components) < 2:
            failures.append("thin_gap_small_part_missing")
        if not small:
            failures.append("small_part_not_retained")
        elif small[0]["area_fraction"] < float(
                (control["document"].get("preregistered_expectation") or {}).get(
                    "small_component_area_fraction_min", 0.01)):
            failures.append("small_part_area_below_floor")
        if gap_vertices > 0:
            failures.append("gap_bridged")
        if score["recall"] < 0.90:
            failures.append("thin_recall_below_0.90")
    return {
        "pass": not failures,
        "failures": failures,
        "topology": topology,
        "support": support,
        "thin_gap": thin,
    }


def _predecessor_topology_gate(topology: dict[str, Any]) -> dict[str, Any]:
    failures: list[str] = []
    if topology["components"] > PREDECESSOR_TOPOLOGY["components_max"]:
        failures.append("components_above_predecessor")
    if topology["boundary_edges"] > PREDECESSOR_TOPOLOGY["boundary_edges_max"]:
        failures.append("boundary_edges_above_predecessor")
    if topology["largest_component_face_fraction"] < \
            PREDECESSOR_TOPOLOGY["largest_component_face_fraction_min"]:
        failures.append("largest_component_below_predecessor")
    return {"pass": not failures, "failures": failures,
            "thresholds": dict(PREDECESSOR_TOPOLOGY)}


def comparison_gate(root: Path, cpu: dict[str, Any], native: dict[str, Any],
                    env: dict[str, str]) -> dict[str, Any]:
    out = root / "comparison-gate.json"
    argv = [
        sys.executable, str(SURFACE_SCORE), "gate",
        "--native", str(native["path"]),
        "--reference", str(cpu["path"]),
        "--tau-mm", str(SURFACE["tau_mm"]),
        "--out", str(out),
    ]
    command = _run(argv, ROOT, root / "logs" / "comparison-gate.stdout.txt",
                   root / "logs" / "comparison-gate.stderr.txt", 300, env)
    if command["exit_code"] not in (0, 2) or not out.is_file():
        raise RunRefusal("comparison_gate_failed", "frozen comparison gate did not run",
                         receipt=command)
    gate = _load_json(out, "comparison gate")
    cpu_failures = []
    if cpu["f5"] < CPU_SURFACE_FLOOR["f5_min"]:
        cpu_failures.append("cpu_f5_below_floor")
    if cpu["recall"] < CPU_SURFACE_FLOOR["recall_min"]:
        cpu_failures.append("cpu_recall_below_floor")
    if cpu["accuracy_p90_mm"] > CPU_SURFACE_FLOOR["accuracy_p90_max_mm"]:
        cpu_failures.append("cpu_p90_above_floor")
    return {
        "gate": gate,
        "path": str(out),
        "sha256": _sha256(out),
        "receipt": command,
        "cpu_floor": dict(CPU_SURFACE_FLOOR, pass_=not cpu_failures,
                          failures=cpu_failures),
        "pass": gate.get("decision") == "pass" and not cpu_failures,
    }


def preserve(root: Path, control: dict[str, Any], dense: dict[str, Any],
             env: dict[str, str]) -> dict[str, Any]:
    run = root / "preserve" / "run"
    if run.exists():
        raise RunRefusal("preserve_not_fresh", f"preserve output exists: {run}")
    argv = [
        str(NATIVE_CLI), "reconstruct",
        "--model", str(root / "native" / "align"),
        "--images", str(control["images"]),
        "--run", str(run),
        "--device", "cpu",
        "--adopt-geometry", str(root / "native" / "dense"),
        "--export-policy", "preserve",
        "--texels-per-unit", "1000000",
        "--atlas", "2048",
        "--gutter", "4",
        "--budget-seconds", "1200",
        "--json",
    ]
    command = _run(argv, W29_BIN, root / "logs" / "preserve.stdout.txt",
                   root / "logs" / "preserve.stderr.txt",
                   PRESERVE_TIMEOUT_SECONDS, env)
    mesh = run / "mesh.ply"
    glb = run / "model.glb"
    if command["exit_code"] != 0 or not mesh.is_file() or not glb.is_file():
        raise RunRefusal("preserve_failed", "CPU Preserve did not publish mesh/GLB",
                         receipt=command)
    if dense["mesh_sha256"] != _sha256(mesh):
        raise RunRefusal("preserve_geometry_changed",
                         "Preserve mesh does not match the verified native mesh")
    blender_report = run / "blender-report.json"
    if blender_report.exists():
        raise RunRefusal("blender_report_exists", "Blender report already exists")
    blender_argv = [
        str(BLENDER), "--background", "--factory-startup",
        "--python", str(VALIDATE_GLB), "--",
        "--glb", str(glb),
        "--json", str(blender_report),
        "--expect", "any",
        "--samples", "16",
        "--resolution", "640x480",
    ]
    blender = _run(blender_argv, ROOT, root / "logs" / "blender.stdout.txt",
                   root / "logs" / "blender.stderr.txt",
                   BLENDER_TIMEOUT_SECONDS, env)
    if blender["exit_code"] != 0 or not blender_report.is_file():
        raise RunRefusal("blender_failed", "Blender GLB validation did not complete",
                         receipt=blender)
    report = _load_json(blender_report, "Blender report")
    return {
        "preserve": str(run),
        "mesh_sha256": _sha256(mesh),
        "glb_sha256": _sha256(glb),
        "preserve_receipt": command,
        "blender_receipt": blender,
        "blender_report": report,
        "blender_report_sha256": _sha256(blender_report),
    }


def run_camera(control: dict[str, Any], root: Path, env: dict[str, str]) -> dict[str, Any]:
    result = {
        "schema": SCHEMA_RUN,
        "mode": "camera",
        "control": {
            "path": str(control["path"]),
            "control_sha256": control["control_sha256"],
            "control_file_sha256": control["control_file_sha256"],
            "expected": control["expected"],
            "input_tree_sha256": control["input_tree_sha256"],
            "frames_sha256": hashlib.sha256(
                _canonical_json(control["frames"]).encode("utf-8")).hexdigest(),
            "views": len(control["frames"]),
        },
        "policy": {
            "native_flags": NATIVE_ALIGN_FLAGS,
            "addition": "--island-bridge (existing opt-in; frozen W26-PRIMARY-CANDIDATE policy); dense --scale auto plus --extract-component-support (support-aware topology change)",
            "binary": str(NATIVE_CLI),
            "binary_sha256": _sha256(NATIVE_CLI),
        },
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if control["expected"] == "negative":
        align = None
        refusal_codes = {
            "native_align_failed", "native_guard_failed", "native_guard_abstain",
            "native_baseline_failed", "native_registration_incomplete",
            "native_failure",
        }
        try:
            align = native_align(root, control, env)
        except RunRefusal as error:
            if error.code not in refusal_codes:
                raise
            result["align_failure"] = {
                "code": error.code,
                "reason": error.reason,
                "details": error.details,
            }
        model_dir = root / "native" / "align"
        model_files = [model_dir / name for name in
                       ("cameras.txt", "images.txt", "points3D.txt")]
        published = [str(path) for path in model_files if path.is_file()]
        result["negative"] = {
            "model_directory_exists": model_dir.exists(),
            "published_model_files": published,
            "pass": not published,
        }
        if published:
            raise RunRefusal("negative_published_model",
                             "negative published a model", published=published)
        result["decision"] = "pass: negative refused with no model"
        _write_json(root / "results.json", result)
        return result
    align = native_align(root, control, env)
    gate = _camera_report(root, control, Path(align["align"]), "native", env)
    result["native"] = {"align": align, "camera": gate}
    if not gate["pass"]:
        result["decision"] = "fail: native camera gate"
        _write_json(root / "results.json", result)
        raise RunRefusal("native_camera_failed", "native camera gate failed",
                         gate=gate)
    result["decision"] = "pass"
    _write_json(root / "results.json", result)
    return result


def run_positive(control: dict[str, Any], root: Path, env: dict[str, str]) -> dict[str, Any]:
    if control["expected"] != "positive":
        raise RunRefusal("positive_requires_positive", "positive mode requires a positive control")
    if control["truth"] is None:
        raise RunRefusal("positive_requires_truth", "positive mode requires a truth mesh")
    result = {
        "schema": SCHEMA_RUN,
        "mode": "positive",
        "control": {
            "path": str(control["path"]),
            "control_sha256": control["control_sha256"],
            "control_file_sha256": control["control_file_sha256"],
            "input_tree_sha256": control["input_tree_sha256"],
            "frames_sha256": hashlib.sha256(
                _canonical_json(control["frames"]).encode("utf-8")).hexdigest(),
            "views": len(control["frames"]),
            "kind": control["document"].get("kind"),
        },
        "policy": {
            "native_flags": NATIVE_ALIGN_FLAGS,
            "binary": str(NATIVE_CLI),
            "binary_sha256": _sha256(NATIVE_CLI),
            "dense_addition": "--scale auto plus --extract-component-support",
        },
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    align = native_align(root, control, env)
    gate = _camera_report(root, control, Path(align["align"]), "native", env)
    result["native"] = {"align": align, "camera": gate}
    if not gate["pass"]:
        result["decision"] = "fail: native camera gate"
        _write_json(root / "results.json", result)
        raise RunRefusal("native_camera_failed", "native camera gate failed", gate=gate)
    dense = native_dense(root, control, env)
    score = _score(root, control, Path(align["align"]), Path(dense["mesh"]), "native", env)
    dense_gate = _dense_gate(control, root, Path(dense["mesh"]), score)
    result["dense"] = dense
    result["surface"] = score
    result["dense_gate"] = dense_gate
    if not dense_gate["pass"]:
        result["decision"] = "fail: dense/topology gate"
        _write_json(root / "results.json", result)
        raise RunRefusal("dense_gate_failed", "dense/topology gate refused",
                         gate=dense_gate)
    result["decision"] = "pass: camera, dense and support-aware topology gates"
    _write_json(root / "results.json", result)
    return result


def run_full(control: dict[str, Any], root: Path, env: dict[str, str],
             native_align_dir: Path | None) -> dict[str, Any]:
    if control["expected"] != "positive":
        raise RunRefusal("full_requires_positive", "full mode requires a positive control")
    if control["truth"] is None:
        raise RunRefusal("full_requires_truth", "full mode requires a truth mesh")
    result = {
        "schema": SCHEMA_RUN,
        "mode": "full",
        "control": {
            "path": str(control["path"]),
            "control_sha256": control["control_sha256"],
            "control_file_sha256": control["control_file_sha256"],
            "input_tree_sha256": control["input_tree_sha256"],
            "frames_sha256": hashlib.sha256(
                _canonical_json(control["frames"]).encode("utf-8")).hexdigest(),
            "views": len(control["frames"]),
        },
        "policy": {
            "native_flags": NATIVE_ALIGN_FLAGS,
            "addition": "--island-bridge (existing opt-in; frozen W26-PRIMARY-CANDIDATE policy); dense --scale auto plus --extract-component-support (support-aware topology change)",
            "binary": str(NATIVE_CLI),
            "binary_sha256": _sha256(NATIVE_CLI),
            "cpu_profile": str(CPU_PROFILE),
            "cpu_profile_sha256": _sha256(CPU_PROFILE),
        },
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    # CPU arm first; no dense until both camera gates pass.
    cpu_summary = cpu_align(root, control, env)
    cpu_gate = _camera_report(root, control, root / "cpu" / "align" / "colmap" / "sparse-txt-1",
                              "cpu", env)
    result["cpu"] = {"align": cpu_summary, "camera": cpu_gate}
    if not cpu_gate["pass"]:
        result["decision"] = "fail: CPU camera gate"
        _write_json(root / "results.json", result)
        raise RunRefusal("cpu_camera_failed", "CPU camera gate failed", gate=cpu_gate)
    # Native arm: reuse the qualified align tree when supplied; otherwise run once.
    if native_align_dir is not None:
        native_dir = native_align_dir.resolve()
        if not (native_dir / "points3D.txt").is_file():
            raise RunRefusal("native_align_reuse_missing",
                             f"reused native align has no points3D.txt: {native_dir}")
        native_record = {
            "align": str(native_dir),
            "reused": True,
            "align_report": None,
        }
        native_json = native_dir.parent / "align.stdout.json"
        if native_json.is_file():
            native_record["align_report"] = _parse_json_stdout(native_json, "native align")
    else:
        native_record = native_align(root, control, env)
    native_gate = _camera_report(root, control, Path(native_record["align"]),
                                 "native", env)
    result["native"] = {"align": native_record, "camera": native_gate}
    if not native_gate["pass"]:
        result["decision"] = "fail: native camera gate"
        _write_json(root / "results.json", result)
        raise RunRefusal("native_camera_failed", "native camera gate failed",
                         gate=native_gate)
    align_report = native_record.get("align_report") or {}
    qualification = align_report.get("camera_qualification") or {}
    baseline = qualification.get("baseline_admission") or {}
    if native_record.get("reused"):
        if qualification.get("pass") is not True or baseline.get("pass") is not True:
            raise RunRefusal("native_reuse_not_qualified",
                             "reused native align does not carry a passed guard/admission")
    # Both camera gates passed: only now run dense.
    cpu_dense_summary = cpu_dense(root, control, env)
    native_dense_record = native_dense(root, control, env)
    cpu_score = _score(root, control,
                       root / "cpu" / "align" / "colmap" / "sparse-txt-1",
                       Path(cpu_dense_summary["artifact"]), "cpu", env)
    native_score = _score(root, control, Path(native_record["align"]),
                          Path(native_dense_record["mesh"]), "native", env)
    gate = comparison_gate(root, cpu_score, native_score, env)
    dense_gate = _dense_gate(control, root, Path(native_dense_record["mesh"]),
                             native_score)
    predecessor = _predecessor_topology_gate(dense_gate["topology"])
    result.update({
        "dense": {"cpu": cpu_dense_summary, "native": native_dense_record},
        "surface": {"cpu": cpu_score, "native": native_score},
        "comparison": gate,
        "dense_gate": dense_gate,
        "predecessor_topology": predecessor,
    })
    if not dense_gate["pass"]:
        result["decision"] = "fail: dense/topology gate"
        _write_json(root / "results.json", result)
        raise RunRefusal("dense_gate_failed", "dense/topology gate refused",
                         gate=dense_gate)
    if not predecessor["pass"]:
        result["decision"] = "fail: predecessor topology nonregression"
        _write_json(root / "results.json", result)
        raise RunRefusal("predecessor_topology_failed",
                         "reserved topology regressed against W28 predecessor",
                         gate=predecessor)
    if not gate["pass"]:
        result["decision"] = "fail: frozen surface comparison gate"
        _write_json(root / "results.json", result)
        raise RunRefusal("surface_comparison_failed",
                         "frozen surface comparison gate refused",
                         gate=gate)
    result["preserve"] = preserve(root, control, native_dense_record, env)
    result["decision"] = "pass: camera qualification and same-photo comparison"
    _write_json(root / "results.json", result)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--control", type=Path, required=True)
    run.add_argument("--root", type=Path, required=True)
    run.add_argument("--mode", choices=("camera", "positive", "full"), required=True)
    run.add_argument("--native-align", type=Path,
                     help="full mode: reuse this qualified native align tree")
    run.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        control = load_control(args.control)
        env = _environment()
        binary_sha256 = _sha256(NATIVE_CLI)
        if binary_sha256 != CANDIDATE_BINARY_SHA256:
            raise RunRefusal(
                "candidate_binary_changed",
                "the frozen W29 candidate binary hash does not match the preregistration",
                expected=CANDIDATE_BINARY_SHA256, actual=binary_sha256,
                path=str(NATIVE_CLI))
        if args.dry_run:
            print(json.dumps({
                "decision": "dry-run",
                "control": str(control["path"]),
                "control_sha256": control["control_sha256"],
                "input_tree_sha256": control["input_tree_sha256"],
                "views": len(control["frames"]),
                "expected": control["expected"],
                "mode": args.mode,
                "native_binary": str(NATIVE_CLI),
                "native_binary_sha256": _sha256(NATIVE_CLI),
                "native_flags": NATIVE_ALIGN_FLAGS,
                "cpu_profile": str(CPU_PROFILE),
                "cpu_profile_sha256": _sha256(CPU_PROFILE),
                "root": str(args.root),
            }, indent=2, sort_keys=True))
            return 0
        root = args.root.resolve()
        if root.exists():
            raise RunRefusal("root_exists", f"choose a fresh run root: {root}")
        root.mkdir(parents=True)
        if args.mode == "camera":
            run_camera(control, root, env)
        elif args.mode == "positive":
            run_positive(control, root, env)
        else:
            run_full(control, root, env, args.native_align)
        return 0
    except RunRefusal as error:
        print(json.dumps({"decision": "refuse", "code": error.code,
                          "reason": error.reason, "details": error.details},
                         indent=2, sort_keys=True))
        return 2
    except Exception as error:  # noqa: BLE001
        print(json.dumps({"decision": "error", "reason": str(error)},
                         indent=2, sort_keys=True))
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
