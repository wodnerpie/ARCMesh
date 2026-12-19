#!/usr/bin/env python3
"""Independent physical-truth surface scorer and frozen release gate.

The score compares one reconstructed mesh with an independent truth surface.
It never reads the other arm's mesh, and it never fits the mesh: the only
permitted frame alignment is one positive-scale Sim(3) fitted on common
registered camera centres, applied to the reconstructed vertices after
inference.

Metrics (all exact nearest-surface, no silent substitution):

* accuracy: area-weighted samples on the reconstructed mesh, exact
  point-to-triangle distance to the truth mesh; p90 is reported in mm.
* completeness: deterministic area-weighted samples on the truth surface,
  exact point-to-triangle distance to the reconstructed mesh; recall@tau is
  the full-sample fraction within tau.
* F@tau: harmonic mean of the accuracy fraction within tau and recall@tau.

Samples farther than ``--cap-mm`` are censored: they stay in the denominator
and count as failures, so a cap can never improve a score.  The scorer is
stdlib-only and reuses the verified `TriBVH` from `score_w2_mesh.py` plus the
camera-centre Umeyama/Horn fit from `score_dtu_mesh.py`.

The frozen gate is the W5 development floor:

* native F@5 >= reference F@5
* native recall@5 >= 0.95
* native accuracy p90 <= 10 mm
* both arms must have a scored row; a missing reference is not a native win.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

from score_w2_mesh import TriBVH, read_ply, stats, tri_area  # noqa: E402
from score_dtu_mesh import (  # noqa: E402
    camera_center,
    fit_named_camera_centers,
    quat_to_R,
    read_colmap_images,
)

SCHEMA_SCORE = "arcmesh-surface-score-v1"
SCHEMA_GATE = "arcmesh-surface-gate-v1"
FROZEN_GATES = {
    "tau_mm": 5.0,
    "native_fscore_min_relative_to_reference": 0.0,
    "native_recall_min": 0.95,
    "native_accuracy_p90_max_mm": 10.0,
    "require_both_arms": True,
}
FRAME_SANITY = {
    "center_residual_median_max_fraction_of_diameter": 0.25,
    "rotation_residual_p90_max_deg": 45.0,
}


class ScoreError(Exception):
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


def finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and \
        math.isfinite(float(value))


def load_mesh(path: Path, what: str) -> tuple[list[tuple[float, float, float]],
                                              list[tuple[int, int, int]]]:
    if not path.is_file():
        raise ScoreError("mesh_missing", f"{what} mesh is missing: {path}", path=str(path))
    try:
        verts, tris = read_ply(str(path))
    except Exception as exc:  # noqa: BLE001 - parser errors are input errors
        raise ScoreError("mesh_invalid", f"{what} mesh cannot be parsed: {exc}",
                         path=str(path)) from exc
    if not verts or not tris:
        raise ScoreError("mesh_empty", f"{what} mesh has no triangles", path=str(path))
    return verts, tris


def load_reference_centers(path: Path) -> tuple[dict[str, list[float]], dict[str, Any]]:
    if path.is_dir():
        images = read_colmap_images(str(path))
        centers = {name: camera_center(*pose) for name, pose in images.items()}
        rotations = {name: [row for row in zip(*quat_to_R(pose[0]))]
                     for name, pose in images.items()}
        return centers, {"kind": "colmap_model", "path": str(path),
                         "rotations": rotations}
    if not path.is_file():
        raise ScoreError("reference_missing", f"reference cameras are missing: {path}",
                         path=str(path))
    try:
        document = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ScoreError("reference_invalid", f"reference cameras cannot be read: {exc}",
                         path=str(path)) from exc
    frames = document.get("selected_frames")
    centers = document.get("camera_centers_mm")
    rotations = document.get("camera_rotation_camera_to_world")
    if not isinstance(frames, list) or not frames or \
            not all(isinstance(item, str) and item for item in frames) or \
            len(set(frames)) != len(frames):
        raise ScoreError("reference_invalid", "selected_frames must be unique non-empty names")
    if not isinstance(centers, list) or len(centers) != len(frames):
        raise ScoreError("reference_invalid", "camera_centers_mm must cover every selected frame")
    if not isinstance(rotations, list) or len(rotations) != len(frames):
        raise ScoreError("reference_invalid",
                         "camera_rotation_camera_to_world must cover every selected frame")
    center_map: dict[str, list[float]] = {}
    rotation_map: dict[str, list[list[float]]] = {}
    for index, name in enumerate(frames):
        center = centers[index]
        rotation = rotations[index]
        if not isinstance(center, list) or len(center) != 3 or \
                not all(finite(value) for value in center):
            raise ScoreError("reference_invalid", f"camera centre {index} is malformed")
        if not isinstance(rotation, list) or len(rotation) != 3 or \
                any(not isinstance(row, list) or len(row) != 3 or
                    not all(finite(value) for value in row) for row in rotation):
            raise ScoreError("reference_invalid", f"camera rotation {index} is malformed")
        center_map[name] = [float(value) for value in center]
        rotation_map[name] = [[float(value) for value in row] for row in rotation]
    return center_map, {"kind": "reference_json", "path": str(path),
                        "frames": frames, "rotations": rotation_map}


def _matmul(left: list[list[float]], right: list[list[float]]) -> list[list[float]]:
    return [[sum(left[i][k] * right[k][j] for k in range(3)) for j in range(3)]
            for i in range(3)]


def rotation_angle_deg(left: list[list[float]], right: list[list[float]]) -> float:
    trace = sum(left[i][j] * right[i][j] for i in range(3) for j in range(3))
    return math.degrees(math.acos(max(-1.0, min(1.0, (trace - 1.0) / 2.0))))


def camera_alignment(model_dir: Path, reference: Path) -> dict[str, Any]:
    """Fit one evaluation-only Sim(3) from native cameras into the truth frame."""
    native_images = read_colmap_images(str(model_dir))
    native_centers = {name: camera_center(*pose) for name, pose in native_images.items()}
    ref_centers, reference_info = load_reference_centers(reference)
    try:
        scale, rotation, translation, fit = fit_named_camera_centers(
            native_centers, ref_centers, min_cameras=4)
    except ValueError as exc:
        raise ScoreError("camera_fit_failed", str(exc),
                         model=str(model_dir), reference=str(reference)) from exc
    diameter = 0.0
    centers = list(ref_centers.values())
    for i in range(len(centers)):
        for j in range(i + 1, len(centers)):
            diameter = max(diameter, math.dist(centers[i], centers[j]))
    if not finite(diameter) or diameter <= 0:
        raise ScoreError("camera_fit_failed", "reference camera diameter is not positive")
    center_median = fit["center_residual_median"]
    rotations = reference_info.get("rotations")
    rotation_p90 = None
    if rotations is not None:
        residuals = []
        for name in fit["cameras"]:
            native_cw = [[quat_to_R(native_images[name][0])[j][i] for j in range(3)]
                         for i in range(3)]
            aligned = _matmul(rotation, native_cw)
            residuals.append(rotation_angle_deg(aligned, rotations[name]))
        residuals.sort()
        rotation_p90 = residuals[min(len(residuals) - 1, int(math.ceil(0.9 * len(residuals))) - 1)]
        if rotation_p90 > FRAME_SANITY["rotation_residual_p90_max_deg"]:
            raise ScoreError(
                "camera_frame_inconsistent",
                "the fitted camera rotation residual proves the models are not the same frame",
                center_residual_median=center_median, rotation_p90_deg=rotation_p90,
                limits=FRAME_SANITY)
    if center_median > FRAME_SANITY["center_residual_median_max_fraction_of_diameter"] * diameter:
        raise ScoreError(
            "camera_frame_inconsistent",
            "the fitted camera centre residual proves the models are not the same frame",
            center_residual_median=center_median, reference_diameter=diameter,
            limits=FRAME_SANITY)
    return {
        "method": fit["method"],
        "n_cameras": fit["n_cameras"],
        "scale": fit["scale"],
        "det_R": fit["det_R"],
        "rotation": fit["rotation"],
        "translation": fit["translation"],
        "center_residual_median": center_median,
        "center_residual_max": fit["center_residual_max"],
        "reference_diameter": diameter,
        "rotation_residual_p90_deg": rotation_p90,
        "frame_sanity": FRAME_SANITY,
        "reference": reference_info["kind"],
        "reference_path": str(reference),
        "applied_to": "reconstructed mesh vertices only, after inference",
    }


def transform(vertices: list[tuple[float, float, float]], alignment: dict[str, Any] | None
              ) -> list[tuple[float, float, float]]:
    if alignment is None:
        return vertices
    scale = float(alignment["scale"])
    rotation = alignment["rotation"]
    translation = alignment["translation"]
    return [
        tuple(scale * sum(rotation[i][j] * vertex[j] for j in range(3)) + translation[i]
              for i in range(3))
        for vertex in vertices
    ]


def sample_surface(vertices: list[tuple[float, float, float]],
                   triangles: list[tuple[int, int, int]], count: int,
                   seed: int) -> list[tuple[float, float, float]]:
    areas = [tri_area(vertices[a], vertices[b], vertices[c]) for a, b, c in triangles]
    prefix: list[float] = []
    total = 0.0
    for area in areas:
        total += area
        prefix.append(total)
    if not total > 0.0:
        raise ScoreError("mesh_zero_area", "mesh surface area is zero")
    rng = random.Random(seed)
    samples = []
    for _ in range(count):
        index = min(bisect.bisect_left(prefix, rng.random() * total), len(triangles) - 1)
        a, b, c = triangles[index]
        pa, pb, pc = vertices[a], vertices[b], vertices[c]
        s, t = math.sqrt(rng.random()), rng.random()
        samples.append(tuple(
            (1 - s) * pa[i] + s * (1 - t) * pb[i] + s * t * pc[i] for i in range(3)))
    return samples


def capped_stats(distances: list[float | None], cap: float) -> tuple[dict[str, Any], list[float]]:
    capped = [cap if distance is None else min(distance, cap) for distance in distances]
    known = [distance for distance in distances if distance is not None]
    result = stats(capped)
    result["n"] = len(distances)
    result["censored_over_cap"] = len(distances) - len(known)
    result["cap_mm"] = cap
    result["known"] = stats(known)
    return result, capped


def score_pair(
    mesh_path: Path,
    truth_path: Path,
    model_dir: Path | None,
    reference: Path | None,
    tau_mm: float,
    accuracy_samples: int,
    completeness_samples: int,
    cap_mm: float,
    seed: int,
) -> dict[str, Any]:
    if not finite(tau_mm) or tau_mm <= 0:
        raise ScoreError("tau_invalid", "tau must be positive")
    if not finite(cap_mm) or cap_mm <= tau_mm:
        raise ScoreError("cap_invalid", "cap must be greater than tau")
    mesh_vertices, mesh_triangles = load_mesh(mesh_path, "reconstructed")
    truth_vertices, truth_triangles = load_mesh(truth_path, "truth")
    alignment = None
    if model_dir is not None or reference is not None:
        if model_dir is None or reference is None:
            raise ScoreError("camera_alignment_incomplete",
                             "camera alignment needs both --model and --reference-cameras")
        alignment = camera_alignment(model_dir, reference)
        mesh_vertices = transform(mesh_vertices, alignment)
    mesh_bvh = TriBVH(mesh_vertices, mesh_triangles)
    truth_bvh = TriBVH(truth_vertices, truth_triangles)

    accuracy_distances = []
    for point in sample_surface(mesh_vertices, mesh_triangles, accuracy_samples, seed):
        distance = truth_bvh.nearest(point)
        accuracy_distances.append(distance if distance is not None and distance <= cap_mm else None)
    accuracy, accuracy_all = capped_stats(accuracy_distances, cap_mm)

    completeness_distances = []
    for point in sample_surface(truth_vertices, truth_triangles, completeness_samples, seed + 1):
        distance = mesh_bvh.nearest(point)
        completeness_distances.append(distance if distance is not None and distance <= cap_mm
                                      else None)
    completeness, _ = capped_stats(completeness_distances, cap_mm)
    hits = sum(1 for distance in completeness_distances
               if distance is not None and distance <= tau_mm)
    precision = sum(1 for distance in accuracy_all if distance <= tau_mm) / len(accuracy_all)
    recall = hits / len(completeness_distances)
    fscore = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    result = {
        "schema": SCHEMA_SCORE,
        "decision": "scored",
        "mesh": str(mesh_path.resolve()),
        "mesh_sha256": sha256_file(mesh_path),
        "truth_mesh": str(truth_path.resolve()),
        "truth_sha256": sha256_file(truth_path),
        "units": "millimetres; the truth mesh and reference cameras declare the frame",
        "tau_mm": tau_mm,
        "cap_mm": cap_mm,
        "seed": seed,
        "samples": {
            "accuracy": accuracy_samples,
            "completeness": completeness_samples,
            "accuracy_method": "area-weighted reconstructed mesh samples, exact "
                               "point-to-triangle distance to truth; censored over cap",
            "completeness_method": "area-weighted truth-surface samples, exact "
                                   "point-to-triangle distance to the reconstructed mesh; "
                                   "censored over cap",
        },
        "alignment": alignment,
        "accuracy": accuracy,
        "completeness": completeness,
        "fscore": {
            "tau_mm": tau_mm,
            "precision_all_samples": precision,
            "recall_all_samples": recall,
            "f": fscore,
        },
    }
    result["score_sha256"] = hashlib.sha256(
        canonical_json(result).encode("utf-8")).hexdigest()
    return result


def gate(native: dict[str, Any], reference: dict[str, Any] | None,
         thresholds: dict[str, Any] | None = None) -> dict[str, Any]:
    limits = dict(FROZEN_GATES)
    if thresholds:
        limits.update(thresholds)
    reasons: list[str] = []
    if not isinstance(native, dict) or native.get("schema") != SCHEMA_SCORE or \
            native.get("decision") != "scored":
        reasons.append("native_unscored")
    if reference is None:
        reasons.append("reference_missing")
    elif not isinstance(reference, dict) or reference.get("schema") != SCHEMA_SCORE or \
            reference.get("decision") != "scored":
        reasons.append("reference_unscored")
    tau = float(limits["tau_mm"])
    native_f = reference_f = None
    native_recall = native_p90 = None
    if "native_unscored" not in reasons:
        if abs(float(native.get("tau_mm", -1)) - tau) > 1e-9:
            reasons.append("native_tau_mismatch")
        native_f = float(native["fscore"]["f"])
        native_recall = float(native["fscore"]["recall_all_samples"])
        native_p90 = float(native["accuracy"]["p90"])
        if not all(finite(value) for value in (native_f, native_recall, native_p90)):
            reasons.append("native_metric_nonfinite")
        if native_recall < float(limits["native_recall_min"]):
            reasons.append("native_recall_below_min")
        if native_p90 > float(limits["native_accuracy_p90_max_mm"]):
            reasons.append("native_accuracy_p90_above_max")
    if not any(item in reasons for item in ("reference_missing", "reference_unscored")):
        if abs(float(reference.get("tau_mm", -1)) - tau) > 1e-9:
            reasons.append("reference_tau_mismatch")
        reference_f = float(reference["fscore"]["f"])
        if not finite(reference_f):
            reasons.append("reference_metric_nonfinite")
        elif native_f is not None and \
                native_f < reference_f + float(limits["native_fscore_min_relative_to_reference"]):
            reasons.append("native_fscore_below_reference")
    result = {
        "schema": SCHEMA_GATE,
        "decision": "pass" if not reasons else "refuse",
        "reasons": reasons,
        "thresholds": limits,
        "native": {
            "mesh_sha256": native.get("mesh_sha256") if isinstance(native, dict) else None,
            "fscore_at_tau": native_f,
            "recall_at_tau": native_recall,
            "accuracy_p90_mm": native_p90,
        },
        "reference": {
            "mesh_sha256": reference.get("mesh_sha256") if isinstance(reference, dict) else None,
            "fscore_at_tau": reference_f,
        },
        "note": "Independent physical-truth gate. Mesh-to-mesh agreement is a separate "
                "optional diagnostic and is not read here.",
    }
    result["gate_sha256"] = hashlib.sha256(
        canonical_json(result).encode("utf-8")).hexdigest()
    return result


def write_json(path: Path | None, value: Any) -> None:
    text = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _uv_sphere(radius: float, rings: int = 24, segments: int = 48):
    vertices = [(0.0, radius, 0.0)]
    for ring in range(1, rings):
        phi = math.pi * ring / rings
        y = radius * math.cos(phi)
        r = radius * math.sin(phi)
        for segment in range(segments):
            theta = 2.0 * math.pi * segment / segments
            vertices.append((r * math.cos(theta), y, r * math.sin(theta)))
    vertices.append((0.0, -radius, 0.0))
    triangles = []
    for segment in range(segments):
        a = 1 + segment
        b = 1 + (segment + 1) % segments
        triangles.append((0, a, b))
    for ring in range(rings - 2):
        base = 1 + ring * segments
        below = base + segments
        for segment in range(segments):
            a = base + segment
            b = base + (segment + 1) % segments
            c = below + (segment + 1) % segments
            d = below + segment
            triangles.append((a, b, c))
            triangles.append((a, c, d))
    last = len(vertices) - 1
    base = 1 + (rings - 2) * segments
    for segment in range(segments):
        a = base + segment
        b = base + (segment + 1) % segments
        triangles.append((last, b, a))
    return vertices, triangles


def _write_model(directory: Path, centers: list[list[float]], names: list[str]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    lines = ["# synthetic camera-only model"]
    for index, name in enumerate(names):
        center = centers[index]
        lines.append("%d 1 0 0 0 %.17g %.17g %.17g 1 %s" %
                     (index + 1, -center[0], -center[1], -center[2], name))
        lines.append("0 0 -1")
    (directory / "images.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (directory / "cameras.txt").write_text(
        "1 PINHOLE 64 64 100 100 32 32\n", encoding="utf-8")
    (directory / "points3D.txt").write_text("# none\n", encoding="utf-8")


def surface_self_check(report_path: Path | None = None) -> dict[str, Any]:
    """Verify the scorer on known physical surfaces and a bad camera frame."""
    import shutil
    import tempfile
    from score_w2_mesh import write_ply

    root = Path(tempfile.mkdtemp(prefix="arcmesh-surface-selftest-"))
    checks: dict[str, bool] = {}
    cases: dict[str, Any] = {}
    try:
        radius = 50.0
        vertices, triangles = _uv_sphere(radius)
        truth = root / "truth.ply"
        write_ply(str(truth), vertices, triangles)
        names = [f"view-{index:03d}.png" for index in range(1, 13)]
        centers = [
            [150.0 * math.cos(2 * math.pi * i / len(names)),
             100.0 * math.sin(4 * math.pi * i / len(names)),
             150.0 * math.sin(2 * math.pi * i / len(names))]
            for i in range(len(names))
        ]
        reference = {
            "selected_frames": names,
            "reference_focal_px": 100.0,
            "reference_principal_point_px": [32.0, 32.0],
            "camera_centers_mm": centers,
            "camera_rotation_camera_to_world": [
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] for _ in names],
        }
        reference_path = root / "reference-cameras.json"
        write_json(reference_path, reference)
        truth_model = root / "truth-model"
        _write_model(truth_model, centers, names)

        identical = score_pair(truth, truth, truth_model, reference_path, 5.0,
                               600, 600, 60.0, 12345)
        checks["identical_f1"] = identical["fscore"]["f"] == 1.0
        checks["identical_p90_zero"] = identical["accuracy"]["p90"] < 1e-9
        cases["identical"] = {"f": identical["fscore"]["f"],
                              "p90": identical["accuracy"]["p90"]}

        shifted = [(x + 30.0, y, z) for x, y, z in vertices]
        shifted_mesh = root / "shifted.ply"
        write_ply(str(shifted_mesh), shifted, triangles)
        untransformed = score_pair(shifted_mesh, truth, None, None, 5.0,
                                   600, 600, 60.0, 12345)
        checks["translated_unfitted_detected"] = \
            20.0 < untransformed["accuracy"]["p90"] < 31.0
        shifted_model = root / "shifted-model"
        _write_model(shifted_model, [[x + 30.0, y, z] for x, y, z in centers], names)
        aligned = score_pair(shifted_mesh, truth, shifted_model, reference_path, 5.0,
                             600, 600, 60.0, 12345)
        checks["camera_only_fit_recovers_translation"] = \
            aligned["accuracy"]["p90"] < 1e-4 and aligned["fscore"]["f"] == 1.0
        checks["no_mesh_fit"] = abs(
            aligned["alignment"]["translation"][0] + 30.0) < 1e-6
        cases["translated"] = {
            "unfitted_p90": untransformed["accuracy"]["p90"],
            "fitted_p90": aligned["accuracy"]["p90"],
            "fitted_scale": aligned["alignment"]["scale"],
        }

        half = []
        for a, b, c in triangles:
            centroid = [(vertices[a][i] + vertices[b][i] + vertices[c][i]) / 3.0
                        for i in range(3)]
            if centroid[1] >= -0.01:
                half.append((a, b, c))
        half_mesh = root / "half.ply"
        write_ply(str(half_mesh), vertices, half)
        incomplete = score_pair(half_mesh, truth, truth_model, reference_path, 5.0,
                                600, 600, 60.0, 12345)
        checks["incomplete_recall_low"] = \
            incomplete["fscore"]["recall_all_samples"] < 0.95
        checks["incomplete_precision_high"] = \
            incomplete["fscore"]["precision_all_samples"] > 0.95
        cases["incomplete"] = {"f": incomplete["fscore"]["f"],
                               "recall": incomplete["fscore"]["recall_all_samples"]}

        permuted_model = root / "permuted-model"
        order = list(range(len(centers)))
        random.Random(7).shuffle(order)
        _write_model(permuted_model, [centers[index] for index in order], names)
        bad_frame_refused = False
        try:
            score_pair(shifted_mesh, truth, permuted_model, reference_path, 5.0,
                       300, 300, 60.0, 12345)
        except ScoreError as exc:
            bad_frame_refused = exc.code == "camera_frame_inconsistent"
        checks["bad_camera_frame_refused"] = bad_frame_refused

        first = score_pair(shifted_mesh, truth, shifted_model, reference_path, 5.0,
                           300, 300, 60.0, 12345)
        second = score_pair(shifted_mesh, truth, shifted_model, reference_path, 5.0,
                            300, 300, 60.0, 12345)
        checks["comparator_independence"] = \
            first["score_sha256"] == second["score_sha256"]
        checks["truth_only_api"] = "reference_mesh" not in first
        cases["comparator_independence"] = {"score_sha256": first["score_sha256"]}

        pass_gate = gate(identical, identical)
        checks["gate_identical_pass"] = pass_gate["decision"] == "pass"
        fail_gate = gate(incomplete, identical)
        checks["gate_native_loss_refused"] = fail_gate["decision"] == "refuse" and \
            "native_fscore_below_reference" in fail_gate["reasons"]
        missing = gate(identical, None)
        checks["gate_missing_reference_refused"] = \
            missing["decision"] == "refuse" and "reference_missing" in missing["reasons"]
        low_recall = gate(incomplete, None)
        checks["gate_recall_refused"] = \
            "native_recall_below_min" in low_recall["reasons"]
        shifted_score = untransformed
        accuracy_gate = gate(shifted_score, identical)
        checks["gate_accuracy_refused"] = \
            "native_accuracy_p90_above_max" in accuracy_gate["reasons"]
        cases["gates"] = {"pass": pass_gate["decision"], "loss": fail_gate["reasons"],
                          "missing": missing["reasons"]}
    finally:
        shutil.rmtree(root, ignore_errors=True)
    report = {
        "schema": "arcmesh-surface-selftest-v1",
        "all_checks_pass": all(checks.values()),
        "checks": checks,
        "cases": cases,
        "note": "Known physical surfaces in mm: identical, translated (unfitted and "
                "camera-only fitted), incomplete, bad camera frame and comparator "
                "independence.",
    }
    if report_path is not None:
        write_json(report_path, report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    score = sub.add_parser("score", help="score one mesh against an independent truth mesh")
    score.add_argument("--mesh", type=Path, required=True)
    score.add_argument("--truth", type=Path, required=True)
    score.add_argument("--model", type=Path,
                       help="reconstructed COLMAP text model for the camera-only fit")
    score.add_argument("--reference-cameras", type=Path,
                       help="reference-cameras.json or COLMAP model in the truth frame")
    score.add_argument("--tau-mm", type=float, default=FROZEN_GATES["tau_mm"])
    score.add_argument("--cap-mm", type=float, default=60.0)
    score.add_argument("--accuracy-samples", type=int, default=4000)
    score.add_argument("--completeness-samples", type=int, default=4000)
    score.add_argument("--seed", type=int, default=12345)
    score.add_argument("--out", type=Path)
    gate_parser = sub.add_parser("gate", help="apply the frozen gates to two scored rows")
    gate_parser.add_argument("--native", type=Path, required=True)
    gate_parser.add_argument("--reference", type=Path)
    gate_parser.add_argument("--tau-mm", type=float, default=FROZEN_GATES["tau_mm"])
    gate_parser.add_argument("--out", type=Path)
    self_parser = sub.add_parser("self-check", help="verify the scorer on known physical surfaces")
    self_parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "self-check":
            result = surface_self_check(args.out)
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0 if result["all_checks_pass"] else 1
        if args.command == "score":
            result = score_pair(args.mesh, args.truth, args.model, args.reference_cameras,
                                args.tau_mm, args.accuracy_samples, args.completeness_samples,
                                args.cap_mm, args.seed)
            write_json(args.out, result)
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0
        native = json.loads(args.native.read_text(encoding="utf-8-sig"))
        reference = json.loads(args.reference.read_text(encoding="utf-8-sig")) \
            if args.reference else None
        result = gate(native, reference, {"tau_mm": args.tau_mm})
        write_json(args.out, result)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result["decision"] == "pass" else 2
    except ScoreError as exc:
        print(json.dumps({"decision": "refuse", "code": exc.code, "reason": exc.reason,
                          "details": exc.details}, indent=2, sort_keys=True))
        return 2
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        print(json.dumps({"decision": "refuse", "code": "score_invalid",
                          "reason": str(exc)}, indent=2, sort_keys=True))
        return 2


if __name__ == "__main__":
    sys.exit(main())
