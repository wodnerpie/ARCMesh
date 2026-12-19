#!/usr/bin/env python3
"""Frozen W30 robust sparse-depth-range runner.

W30 keeps the W26/W27 camera policy and the W28 ``--scale auto`` supported
resolution, adds exactly one dense-policy change (``--depth-range robust``)
and evaluates it on fresh, independent synthetic controls.  The historical
``--depth-range sparse-quantile`` remains the production default.

Modes:

``camera``
    One native align + the unchanged camera gate.  No dense stage.

``negative``
    One native align; the control must refuse or publish no model files.

``positive``
    Camera gate first, then dense, range evidence, surface score and topology.
    ``--repeat`` runs the identical dense command a second time from a copied
    align tree and requires a byte-identical mesh.

``full``
    CPU arm first, both camera gates before any dense stage, then both dense
    arms, CPU-first scoring, the frozen W29 same-photo comparison gate, the
    W30 range/surface checks and the W29 dense/topology status reported
    separately (never silently relaxed).

No retries, no fallbacks, no threshold overrides, no truth or reference data
in inference.  Every run root is created fresh; an existing root is refused.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import statistics
import sys
import time
from pathlib import Path
from typing import Any

TOOLS = Path(__file__).resolve().parent
ROOT_REPO = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import w29_topology_support_runner as base  # noqa: E402

W30_ROOT = Path("D:/ARCMesh/W30-robust-depth-range-20261211")
W30_BIN = W30_ROOT / "bin"
NATIVE_CLI = W30_BIN / "arcmesh.exe"
PREREGISTRATION = W30_ROOT / "PREREGISTRATION.json"
CPU_PROFILE = TOOLS / "benchmark_profiles" / \
    "cpu-rgb-init-staged-24-real-release-smooth0-v1.json"
CAMERA_REPORT = TOOLS / "camera_report.py"
SURFACE_SCORE = TOOLS / "surface_score.py"
SKIP_NEEDLE = "--depth-range"

SCHEMA_RUN = "arcmesh-w30-run-v1"
RANGE_POLICY = "robust-v1"
ALLOWED_VIEW_COUNTS = (24, 32)
CAMERA_GATES = dict(base.CAMERA_GATES)
SURFACE = dict(base.SURFACE)
SURFACE_FLOOR = {
    "f5_min_closed": 0.97,
    "f5_min_ordinary": 0.95,
    "recall_min": 0.99,
    "accuracy_p90_max_mm": 10.0,
}
RANGE_GATES = {
    "minimum_overall_coverage": 0.50,
    "subject_near_factor": 1.05,
    "subject_far_factor": 0.95,
    "subject_min_factor": 0.50,
    "subject_max_factor": 2.00,
}
ALIGN_TIMEOUT_SECONDS = 3600
DENSE_TIMEOUT_SECONDS = 1800
SCORE_TIMEOUT_SECONDS = 900
REPEAT_TIMEOUT_SECONDS = 1800

# The W29 runner module is imported read-only.  Its path globals are patched
# only inside main(), so importing this module never changes W29 test policy.
_BASE_NATIVE_DENSE_ARGV = base.native_dense_argv


def configure() -> str:
    expected = ""
    if PREREGISTRATION.is_file():
        prereg = json.loads(PREREGISTRATION.read_text(encoding="utf-8"))
        expected = (prereg.get("candidate") or {}).get("binary_sha256") or ""
    if not expected:
        expected = os.environ.get("W30_CANDIDATE_SHA256", "")
    base.CANDIDATE_BINARY_SHA256 = expected
    return expected


def _patch_base() -> None:
    base.W29_ROOT = W30_ROOT
    base.W29_BIN = W30_BIN
    base.NATIVE_CLI = NATIVE_CLI
    base.native_dense_argv = native_dense_argv


def native_dense_argv(root: Path, control: dict[str, Any]) -> list[str]:
    """The one frozen dense command: W29 flags plus --depth-range robust."""
    argv = _BASE_NATIVE_DENSE_ARGV(root, control)
    if SKIP_NEEDLE in argv:
        raise base.RunRefusal("dense_argv_conflict",
                              "the base dense argv already names --depth-range")
    index = argv.index("--scale")
    argv[index:index] = ["--depth-range", "robust"]
    return argv


def _truth_depth_extent(control: dict[str, Any]) -> dict[str, Any]:
    """Evaluation-only truth depth extent from the truth mesh and reference cameras."""
    from score_w2_mesh import read_ply
    reference = json.loads(Path(control["reference"]).read_text(encoding="utf-8"))
    vertices, _ = read_ply(str(control["truth"]))
    width = int(reference.get("reference_width") or 512)
    height = int(reference.get("reference_height") or 512)
    focal = float(reference["reference_focal_px"])
    principal = reference["reference_principal_point_px"]
    rotations = reference["camera_rotation_camera_to_world"]
    centers = reference["camera_centers_mm"]
    depths: list[float] = []
    for center, rotation in zip(centers, rotations):
        # rotation is camera-to-world; world-to-camera is its transpose.
        r = rotation
        for p in vertices:
            x = p[0] - center[0]
            y = p[1] - center[1]
            z = p[2] - center[2]
            cx = r[0][0] * x + r[1][0] * y + r[2][0] * z
            cy = r[0][1] * x + r[1][1] * y + r[2][1] * z
            cz = r[0][2] * x + r[1][2] * y + r[2][2] * z
            if cz <= 1e-6:
                continue
            u = focal * cx / cz + float(principal[0])
            v = focal * cy / cz + float(principal[1])
            if 0.0 <= u <= width - 1 and 0.0 <= v <= height - 1:
                depths.append(cz)
    depths.sort()
    if not depths:
        raise base.RunRefusal("truth_extent_missing", "truth has no in-image depth")
    def quantile(q: float) -> float:
        position = q * (len(depths) - 1)
        lower = int(math.floor(position))
        fraction = position - lower
        upper = min(lower + 1, len(depths) - 1)
        return depths[lower] * (1.0 - fraction) + depths[upper] * fraction
    return {"samples": len(depths), "min": depths[0], "max": depths[-1],
            "q02": quantile(0.02), "q50": quantile(0.50),
            "q98": quantile(0.98)}


def range_gate(control: dict[str, Any], dense_dir: Path) -> dict[str, Any]:
    failures: list[str] = []
    path = dense_dir / "depth-range.json"
    if not path.is_file():
        return {"pass": False, "failures": ["depth_range_missing"], "path": str(path)}
    document = json.loads(path.read_text(encoding="utf-8"))
    consensus = document.get("consensus") or {}
    views = document.get("views") or []
    frames = control["frames"]
    if document.get("policy") != RANGE_POLICY:
        failures.append("policy_not_robust_v1")
    if consensus.get("weak") is not False:
        failures.append("weak_consensus")
    if consensus.get("views_with_samples") != len(frames):
        failures.append("views_without_samples")
    if len(views) != len(frames):
        failures.append("view_range_count_mismatch")
    global_min = float(consensus.get("global", [0.0, 0.0])[0])
    global_max = float(consensus.get("global", [0.0, 0.0])[1])
    if not (math.isfinite(global_min) and math.isfinite(global_max) and
            global_max > global_min and global_min > 0):
        failures.append("global_range_invalid")
    total_samples = 0
    total_used = 0
    for view in views:
        sample_count = int(view.get("samples", 0))
        used = int(view.get("used", 0))
        total_samples += sample_count
        total_used += used
        minimum, maximum = (float(value) for value in view.get("range", [0.0, 0.0]))
        if sample_count <= 0:
            failures.append(f"view_{view.get('view')}_no_samples")
        if not (math.isfinite(minimum) and math.isfinite(maximum) and maximum > minimum):
            failures.append(f"view_{view.get('view')}_range_invalid")
        if minimum < global_min - 1e-9 or maximum > global_max + 1e-9:
            failures.append(f"view_{view.get('view')}_outside_global")
        if view.get("source") == "global-fallback-no-samples":
            failures.append(f"view_{view.get('view')}_no_sample_fallback")
    overall_coverage = total_used / total_samples if total_samples else 0.0
    if overall_coverage < RANGE_GATES["minimum_overall_coverage"]:
        failures.append("overall_coverage_below_floor")

    extent = None
    kind = control["document"].get("kind")
    range_expectation = control["document"].get("range_expectation") or {}
    if range_expectation.get("truth_depth_extent"):
        extent = range_expectation["truth_depth_extent"]
    elif control["truth"] is not None:
        extent = _truth_depth_extent(control)
    subject = None
    if extent is not None:
        # The truth is in millimetres and the model in arbitrary units. Compare
        # scale-free ratios to the median model depth instead of mixing units.
        medians = [float((view.get("summary") or {}).get("q50", 0.0))
                   for view in views
                   if float((view.get("summary") or {}).get("q50", 0.0)) > 0]
        global_median = statistics.median(medians) if medians else 0.0
        if global_median <= 0 or not math.isfinite(global_median):
            failures.append("global_median_missing")
        else:
            truth_median = float(extent["q50"])
            if truth_median <= 0:
                failures.append("truth_median_invalid")
            else:
                near_ratio = global_min / global_median
                far_ratio = global_max / global_median
                expected_near = float(extent["q02"]) / truth_median
                expected_far = float(extent["q98"]) / truth_median
                minimum_ratio = float(extent["min"]) / truth_median
                maximum_ratio = float(extent["max"]) / truth_median
                subject = {
                    "global_median": global_median,
                    "near_ratio": near_ratio,
                    "far_ratio": far_ratio,
                    "expected_near_ratio": expected_near,
                    "expected_far_ratio": expected_far,
                    "expected_min_ratio": minimum_ratio,
                    "expected_max_ratio": maximum_ratio,
                }
                if near_ratio > expected_near * RANGE_GATES["subject_near_factor"]:
                    failures.append("near_subject_extent_pruned")
                if far_ratio < expected_far * RANGE_GATES["subject_far_factor"]:
                    failures.append("far_subject_extent_pruned")
                if near_ratio < minimum_ratio * RANGE_GATES["subject_min_factor"]:
                    failures.append("range_too_wide_near")
                if far_ratio > maximum_ratio * RANGE_GATES["subject_max_factor"]:
                    failures.append("range_too_wide_far")
                subject_min = expected_near * global_median
                subject_max = expected_far * global_median
                for view in views:
                    minimum, maximum = (float(value) for value in
                                        view.get("range", [0.0, 0.0]))
                    if maximum < subject_min or minimum > subject_max:
                        failures.append(f"view_{view.get('view')}_misses_subject")
    return {
        "pass": not failures,
        "failures": failures,
        "path": str(path),
        "sha256": base._sha256(path),
        "policy": document.get("policy"),
        "consensus": consensus,
        "overall_coverage": overall_coverage,
        "total_samples": total_samples,
        "total_used": total_used,
        "truth_extent": extent,
        "subject": subject,
        "gates": dict(RANGE_GATES),
    }


def topology(mesh_path: Path) -> dict[str, Any]:
    return base._mesh_topology(mesh_path)


def surface_gate(control: dict[str, Any], score: dict[str, Any],
                 topo: dict[str, Any]) -> dict[str, Any]:
    failures: list[str] = []
    kind = control["document"].get("kind")
    closed = kind == "synthetic_closed_path_control"
    f5_floor = SURFACE_FLOOR["f5_min_closed"] if closed else \
        SURFACE_FLOOR["f5_min_ordinary"]
    if kind == "synthetic_thin_gap_small_part_control":
        f5_floor = 0.90
    if score["f5"] < f5_floor:
        failures.append("f5_below_floor")
    if score["recall"] < SURFACE_FLOOR["recall_min"]:
        failures.append("recall_below_floor")
    if score["accuracy_p90_mm"] > SURFACE_FLOOR["accuracy_p90_max_mm"]:
        failures.append("accuracy_p90_above_10mm")
    if topo["vertices"] <= 0 or topo["faces"] <= 0:
        failures.append("mesh_empty")
    if topo["repeated_index_triangles"] != 0:
        failures.append("repeated_index_triangles")
    return {"pass": not failures, "failures": failures,
            "f5_floor": f5_floor, "gates": dict(SURFACE_FLOOR)}


def _thin_gap(control: dict[str, Any], root: Path, mesh_path: Path,
              score: dict[str, Any]) -> dict[str, Any]:
    alignment = score["score"]["alignment"]
    components, vertices = base._component_areas_aligned(mesh_path, alignment)
    small = [
        component for component in components
        if component["area_fraction"] >= 0.01
        and component["centroid"][1] >= 55.0
        and math.dist(component["centroid"], (0.0, 84.0, 0.0)) <= 25.0
    ]
    gap_vertices = sum(
        1 for point in vertices
        if 61.0 < point[1] < 65.0 and point[0] ** 2 + point[2] ** 2 < 10.0 ** 2)
    detail = {
        "components": len(components),
        "small_component_area_fraction":
            small[0]["area_fraction"] if small else 0.0,
        "small_component_centroid": small[0]["centroid"] if small else None,
        "gap_vertices": gap_vertices,
        "components_detail": components[:8],
    }
    failures: list[str] = []
    if len(components) < 2:
        failures.append("thin_gap_small_part_missing")
    if not small:
        failures.append("small_part_not_retained")
    elif small[0]["area_fraction"] < 0.01:
        failures.append("small_part_area_below_floor")
    if gap_vertices > 0:
        failures.append("gap_bridged")
    if score["recall"] < 0.90:
        failures.append("thin_recall_below_0.90")
    return {"pass": not failures, "failures": failures, "detail": detail}


def _dense_once(root: Path, control: dict[str, Any], env: dict[str, str],
                tag: str = "native") -> dict[str, Any]:
    dense = base.native_dense(root, control, env)
    score = base._score(root, control, root / "native" / "align",
                        Path(dense["mesh"]), tag, env)
    topo = topology(Path(dense["mesh"]))
    range_report = range_gate(control, root / "native" / "dense")
    surface = surface_gate(control, score, topo)
    result: dict[str, Any] = {
        "dense": dense,
        "surface": score,
        "topology": topo,
        "range": range_report,
        "surface_gate": surface,
    }
    if control["document"].get("kind") == "synthetic_thin_gap_small_part_control":
        result["thin_gap"] = _thin_gap(control, root, Path(dense["mesh"]), score)
    return result


def repeat_dense(root: Path, control: dict[str, Any], env: dict[str, str],
                 first_mesh_sha: str) -> dict[str, Any]:
    repeat_root = root / "repeat"
    if repeat_root.exists():
        raise base.RunRefusal("repeat_root_exists", f"repeat root exists: {repeat_root}")
    align = repeat_root / "native" / "align"
    align.mkdir(parents=True)
    for name in ("cameras.txt", "images.txt", "points3D.txt"):
        shutil.copy2(root / "native" / "align" / name, align / name)
    record = base.native_dense(repeat_root, control, env)
    mesh_sha = record["mesh_sha256"]
    base._write_json(repeat_root / "dense-repeat.json", record)
    return {
        "pass": mesh_sha == first_mesh_sha,
        "first_mesh_sha256": first_mesh_sha,
        "repeat_mesh_sha256": mesh_sha,
        "repeat_root": str(repeat_root),
        "record": record,
    }


def positive(control: dict[str, Any], root: Path, env: dict[str, str],
             repeat: bool) -> dict[str, Any]:
    align = base.native_align(root, control, env)
    gate = base._camera_report(root, control, Path(align["align"]), "native", env)
    result: dict[str, Any] = {
        "schema": SCHEMA_RUN,
        "mode": "positive",
        "control": {
            "path": str(control["path"]),
            "control_sha256": control["control_sha256"],
            "control_file_sha256": control["control_file_sha256"],
            "input_tree_sha256": control["input_tree_sha256"],
            "frames_sha256": hashlib.sha256(
                base._canonical_json(control["frames"]).encode("utf-8")).hexdigest(),
            "views": len(control["frames"]),
            "kind": control["document"].get("kind"),
        },
        "policy": {
            "native_flags": base.NATIVE_ALIGN_FLAGS,
            "dense_addition": "--scale auto plus --depth-range robust",
            "binary": str(NATIVE_CLI),
            "binary_sha256": base._sha256(NATIVE_CLI),
            "cpu_profile": str(CPU_PROFILE),
            "cpu_profile_sha256": base._sha256(CPU_PROFILE),
        },
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "native": {"align": align, "camera": gate},
    }
    if not gate["pass"]:
        result["decision"] = "fail: native camera gate"
        base._write_json(root / "results.json", result)
        raise base.RunRefusal("native_camera_failed", "native camera gate failed", gate=gate)
    dense = _dense_once(root, control, env)
    result.update(dense)
    if not dense["range"]["pass"]:
        result["decision"] = "fail: robust range gate"
        base._write_json(root / "results.json", result)
        raise base.RunRefusal("range_gate_failed", "robust range gate refused",
                              gate=dense["range"])
    if not dense["surface_gate"]["pass"]:
        result["decision"] = "fail: surface gate"
        base._write_json(root / "results.json", result)
        raise base.RunRefusal("surface_gate_failed", "surface gate refused",
                              gate=dense["surface_gate"])
    if "thin_gap" in dense and not dense["thin_gap"]["pass"]:
        result["decision"] = "fail: thin-gap topology gate"
        base._write_json(root / "results.json", result)
        raise base.RunRefusal("thin_gap_failed", "thin-gap topology gate refused",
                              gate=dense["thin_gap"])
    if repeat:
        result["repeat"] = repeat_dense(root, control, env,
                                        dense["dense"]["mesh_sha256"])
        if not result["repeat"]["pass"]:
            result["decision"] = "fail: deterministic repeat"
            base._write_json(root / "results.json", result)
            raise base.RunRefusal("repeat_failed", "the dense repeat was not byte-identical")
    result["decision"] = "pass: camera, robust range, surface and topology reported"
    base._write_json(root / "results.json", result)
    return result


def negative(control: dict[str, Any], root: Path, env: dict[str, str]) -> dict[str, Any]:
    result: dict[str, Any] = {
        "schema": SCHEMA_RUN,
        "mode": "negative",
        "control": {
            "path": str(control["path"]),
            "control_sha256": control["control_sha256"],
            "control_file_sha256": control["control_file_sha256"],
            "input_tree_sha256": control["input_tree_sha256"],
            "views": len(control["frames"]),
            "kind": control["document"].get("kind"),
        },
        "policy": {
            "native_flags": base.NATIVE_ALIGN_FLAGS,
            "binary": str(NATIVE_CLI),
            "binary_sha256": base._sha256(NATIVE_CLI),
        },
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    refusal_codes = {
        "native_align_failed", "native_guard_failed", "native_guard_abstain",
        "native_baseline_failed", "native_registration_incomplete",
        "native_failure",
    }
    try:
        result["native"] = base.native_align(root, control, env)
    except base.RunRefusal as error:
        if error.code not in refusal_codes:
            raise
        result["align_failure"] = {"code": error.code, "reason": error.reason,
                                   "details": error.details}
    model_dir = root / "native" / "align"
    published = [str(path) for path in
                 (model_dir / "cameras.txt", model_dir / "images.txt",
                  model_dir / "points3D.txt") if path.is_file()]
    result["negative"] = {
        "model_directory_exists": model_dir.exists(),
        "published_model_files": published,
        "pass": not published,
    }
    if published:
        result["decision"] = "fail: negative published a model"
        base._write_json(root / "results.json", result)
        raise base.RunRefusal("negative_published_model",
                              "negative published a model", published=published)
    result["decision"] = "pass: negative refused with no published model"
    base._write_json(root / "results.json", result)
    return result


def full(control: dict[str, Any], root: Path, env: dict[str, str]) -> dict[str, Any]:
    cpu_summary = base.cpu_align(root, control, env)
    cpu_gate = base._camera_report(
        root, control, root / "cpu" / "align" / "colmap" / "sparse-txt-1",
        "cpu", env)
    result: dict[str, Any] = {
        "schema": SCHEMA_RUN,
        "mode": "full",
        "control": {
            "path": str(control["path"]),
            "control_sha256": control["control_sha256"],
            "control_file_sha256": control["control_file_sha256"],
            "input_tree_sha256": control["input_tree_sha256"],
            "frames_sha256": hashlib.sha256(
                base._canonical_json(control["frames"]).encode("utf-8")).hexdigest(),
            "views": len(control["frames"]),
        },
        "policy": {
            "native_flags": base.NATIVE_ALIGN_FLAGS,
            "dense_addition": "--scale auto plus --depth-range robust",
            "binary": str(NATIVE_CLI),
            "binary_sha256": base._sha256(NATIVE_CLI),
            "cpu_profile": str(CPU_PROFILE),
            "cpu_profile_sha256": base._sha256(CPU_PROFILE),
        },
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cpu": {"align": cpu_summary, "camera": cpu_gate},
    }
    if not cpu_gate["pass"]:
        result["decision"] = "fail: CPU camera gate"
        base._write_json(root / "results.json", result)
        raise base.RunRefusal("cpu_camera_failed", "CPU camera gate failed", gate=cpu_gate)
    native_align = base.native_align(root, control, env)
    native_gate = base._camera_report(root, control, Path(native_align["align"]),
                                      "native", env)
    result["native"] = {"align": native_align, "camera": native_gate}
    if not native_gate["pass"]:
        result["decision"] = "fail: native camera gate"
        base._write_json(root / "results.json", result)
        raise base.RunRefusal("native_camera_failed", "native camera gate failed",
                              gate=native_gate)
    cpu_dense_summary = base.cpu_dense(root, control, env)
    native_dense_record = base.native_dense(root, control, env)
    cpu_score = base._score(
        root, control, root / "cpu" / "align" / "colmap" / "sparse-txt-1",
        Path(cpu_dense_summary["artifact"]), "cpu", env)
    native_score = base._score(root, control, Path(native_align["align"]),
                               Path(native_dense_record["mesh"]), "native", env)
    comparison = base.comparison_gate(root, cpu_score, native_score, env)
    topo = topology(Path(native_dense_record["mesh"]))
    rng = range_gate(control, root / "native" / "dense")
    w29_dense = base._dense_gate(control, root, Path(native_dense_record["mesh"]),
                                 native_score)
    result.update({
        "dense": {"cpu": cpu_dense_summary, "native": native_dense_record},
        "surface": {"cpu": cpu_score, "native": native_score},
        "comparison": comparison,
        "topology": topo,
        "range": rng,
        "w29_dense_gate": w29_dense,
    })
    failures: list[str] = []
    if not rng["pass"]:
        failures.append("range_gate")
    if not comparison["pass"]:
        failures.append("same_photo_comparison")
    if native_score["recall"] < 0.95:
        failures.append("recall_below_0.95")
    if native_score["accuracy_p90_mm"] > 10.0:
        failures.append("accuracy_p90_above_10mm")
    result["surface_failures"] = failures
    if failures:
        result["decision"] = "fail: frozen surface/range gate"
        base._write_json(root / "results.json", result)
        raise base.RunRefusal("surface_comparison_failed",
                              "frozen surface/range gate refused",
                              failures=failures)
    # Surface and range pass.  Topology is reported separately, never silently
    # relaxed: promotion (and Preserve/Blender) requires the W29 dense gate too.
    if not w29_dense["pass"]:
        result["decision"] = "surface pass; W29 topology gate fails; promotion withheld"
        base._write_json(root / "results.json", result)
        return result
    result["preserve"] = base.preserve(root, control, native_dense_record, env)
    result["decision"] = "pass: camera, range, surface, topology and same-photo comparison"
    base._write_json(root / "results.json", result)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--control", type=Path, required=True)
    run.add_argument("--root", type=Path, required=True)
    run.add_argument("--mode", choices=("camera", "positive", "negative",
                                       "full"), required=True)
    run.add_argument("--repeat", action="store_true")
    args = parser.parse_args(argv)
    try:
        _patch_base()
        configure()
        control = base.load_control(args.control)
        if len(control["frames"]) not in ALLOWED_VIEW_COUNTS:
            raise base.RunRefusal("view_count", "unexpected control view count")
        env = base._environment()
        if base.CANDIDATE_BINARY_SHA256 and \
                base._sha256(NATIVE_CLI) != base.CANDIDATE_BINARY_SHA256:
            raise base.RunRefusal(
                "candidate_binary_changed",
                "the frozen W30 candidate binary hash does not match",
                expected=base.CANDIDATE_BINARY_SHA256,
                actual=base._sha256(NATIVE_CLI))
        root = args.root.resolve()
        if root.exists():
            raise base.RunRefusal("root_exists", f"choose a fresh run root: {root}")
        root.mkdir(parents=True)
        if args.mode == "camera":
            base.run_camera(control, root, env)
        elif args.mode == "negative":
            negative(control, root, env)
        elif args.mode == "positive":
            positive(control, root, env, args.repeat)
        else:
            full(control, root, env)
        return 0
    except base.RunRefusal as error:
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
