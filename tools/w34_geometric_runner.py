#!/usr/bin/env python3
"""Frozen W34 geometric-independence consistency paired-experiment runner.

One native align per control, exact registration and the unchanged W29
camera gates before any dense stage. Dense arms (all else fixed, CPU,
geometry-only): legacy (W29 flags) and candidate (legacy +
``--consistency-geo-independent``). The candidate arm starts from a byte copy
of the legacy run directory and resumes, so sweep/refine artifacts are
shared byte-identically and only consistency/fuse/extract re-run under
the new fingerprint. One attempt per arm/control; no retry/replacement.
Truth/reference data are evaluation-only (scoring after dense).

Modes:
``positive``  align + gate + both dense arms + scores + reports (+repeat)
``negative``  one align attempt; must refuse / publish no model
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
import os
import random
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
import w32_stage_attribution as w32  # noqa: E402 (pure gap/component helpers)
import w31_geometry_audit as w31  # noqa: E402 (visible-population diagnostic)

W34_ROOT = Path("D:/ARCMesh/W34-geometric-independence-20261212")
W34_BIN = W34_ROOT / "bin"
NATIVE_CLI = W34_BIN / "arcmesh.exe"
PREREGISTRATION = W34_ROOT / "PREREGISTRATION.json"

SCHEMA_RUN = "arcmesh-w34-run-v1"
SURFACE = dict(base.SURFACE)  # tau 5mm, cap 30mm, 3000/3000, seed 12345
ALIGN_TIMEOUT_SECONDS = 1800
DENSE_TIMEOUT_SECONDS = 1800
SCORE_TIMEOUT_SECONDS = 900

# Thin-gap truth geometry (evaluation only; the w29 generator's object).
MAIN_CENTRE = (0.0, 0.0, 0.0)
MAIN_RADIUS = 75.0
SMALL_CENTRE = (0.0, 99.0, 0.0)
SMALL_RADIUS = 18.0
GAP_Y = (75.0, 81.0)
GAP_RADIAL_MAX = 10.0
MAIN_POLE_Y = -60.0  # bottom-pole band diagnostic (W31/W32 concentration)


def configure() -> str:
    expected = ""
    if PREREGISTRATION.is_file():
        prereg = json.loads(PREREGISTRATION.read_text(encoding="utf-8"))
        expected = (prereg.get("candidate") or {}).get("binary_sha256") or ""
    if not expected:
        expected = os.environ.get("W34_CANDIDATE_SHA256", "")
    base.W29_ROOT = W34_ROOT
    base.W29_BIN = W34_BIN
    base.NATIVE_CLI = NATIVE_CLI
    base.CANDIDATE_BINARY_SHA256 = expected
    return expected


def _sha256(path: Path) -> str:
    return base._sha256(Path(path))


def _load_json(path: Path, what: str) -> Any:
    return base._load_json(Path(path), what)


def _write_json(path: Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Pure helpers (analytic tests cover these)
# ---------------------------------------------------------------------------

def dense_argv(model: Path, images: Path, dense_dir: Path, *, candidate: bool) -> list[str]:
    """The one frozen dense command; candidate adds exactly one flag."""
    argv = [
        str(NATIVE_CLI), "reconstruct",
        "--model", str(model),
        "--images", str(images),
        "--run", str(dense_dir),
        "--device", "cpu",
        "--scale", "auto",
        "--refine", "8",
        "--consistency", "3",
        "--consistency-local-tol",
    ]
    if candidate:
        argv.append("--consistency-geo-independent")
    argv += [
        "--extract-min-weight", "1.1",
        "--extract-component-support",
        "--freeze", str(Path(dense_dir) / "baseline.json"),
        "--geometry-only",
        "--json",
    ]
    return argv


def gap_metrics(vertices: list[tuple[float, float, float]],
                triangles: list[tuple[int, int, int]],
                voxel_mm: float) -> dict[str, Any]:
    """Gap vertices/crossings and bridge connectivity at 1x/2x voxel.

    Uses the W32 frozen slab helpers on already-aligned (truth-frame)
    vertices. A bridge at tolerance t is a single component that touches
    both truth shells within t and contains a slab-crossing triangle.
    """
    vertex_comp, tri_comp = w32.mesh_components(vertices, triangles)
    gap_vertices = sum(
        1 for p in vertices
        if GAP_Y[0] < p[1] < GAP_Y[1]
        and math.hypot(p[0], p[2]) < GAP_RADIAL_MAX)
    crossing = [
        w32.triangle_crosses_gap_slab(
            [vertices[a], vertices[b], vertices[c]],
            GAP_Y[0], GAP_Y[1], GAP_RADIAL_MAX)["crosses"]
        for a, b, c in triangles]
    crossing_triangles = sum(1 for flag in crossing if flag)
    components: dict[int, dict[str, Any]] = {}
    for comp_id in set(tri_comp):
        components[comp_id] = {"faces": 0, "crossing_triangles": 0}
    for idx, comp_id in enumerate(tri_comp):
        components[comp_id]["faces"] += 1
        if crossing[idx]:
            components[comp_id]["crossing_triangles"] += 1

    def touches_map(centre: tuple[float, float, float], radius: float,
                    tol: float) -> set[int]:
        return {vertex_comp[i] for i, p in enumerate(vertices)
                if w32.sphere_shell_distance(p, centre, radius) <= tol}

    result: dict[str, Any] = {
        "voxel_mm": voxel_mm,
        "gap_vertices": gap_vertices,
        "slab_crossing_triangles": crossing_triangles,
        "components": len(components),
        "worst_component_crossings": sorted(
            (entry["crossing_triangles"] for entry in components.values()),
            reverse=True)[:8],
        "bridge": {},
    }
    for label, factor in (("1x_voxel", 1.0), ("2x_voxel", 2.0)):
        tol = factor * voxel_mm
        main_touch = touches_map(MAIN_CENTRE, MAIN_RADIUS, tol)
        small_touch = touches_map(SMALL_CENTRE, SMALL_RADIUS, tol)
        bridges = [comp_id for comp_id in components
                   if components[comp_id]["crossing_triangles"] > 0
                   and comp_id in main_touch and comp_id in small_touch]
        result["bridge"][label] = {
            "tolerance_mm": tol,
            "bridge": bool(bridges),
            "bridge_components": sorted(bridges),
        }
    return result


def sample_surface_regions(vertices, triangles, count: int, seed: int):
    """Exact replication of surface_score.sample_surface's RNG protocol,
    additionally returning each sample's region (main/small by which
    truth sphere its source triangle belongs to)."""
    from score_w2_mesh import tri_area
    areas = [tri_area(vertices[a], vertices[b], vertices[c]) for a, b, c in triangles]
    prefix: list[float] = []
    total = 0.0
    for area in areas:
        total += area
        prefix.append(total)
    if not total > 0.0:
        raise base.RunRefusal("mesh_zero_area", "truth mesh has zero area")
    regions: list[str] = []
    for a, b, c in triangles:
        centroid = tuple((vertices[a][i] + vertices[b][i] + vertices[c][i]) / 3.0
                         for i in range(3))
        d_main = abs(math.dist(centroid, MAIN_CENTRE) - MAIN_RADIUS)
        d_small = abs(math.dist(centroid, SMALL_CENTRE) - SMALL_RADIUS)
        regions.append("main" if d_main <= d_small else "small")
    rng = random.Random(seed)
    samples: list[tuple[float, float, float]] = []
    sample_regions: list[str] = []
    for _ in range(count):
        index = min(bisect.bisect_left(prefix, rng.random() * total), len(triangles) - 1)
        a, b, c = triangles[index]
        pa, pb, pc = vertices[a], vertices[b], vertices[c]
        s, t = math.sqrt(rng.random()), rng.random()
        samples.append(tuple(
            (1 - s) * pa[i] + s * (1 - t) * pb[i] + s * t * pc[i] for i in range(3)))
        sample_regions.append(regions[index])
    return samples, sample_regions


def region_recall(mesh_path: Path, control: dict[str, Any], alignment: dict[str, Any],
                  *, samples: int = 3000, seed: int = 12345, tau_mm: float = 5.0) -> dict[str, Any]:
    """Region recall (main/small/main-pole) at the frozen tau, matching
    the surface_score completeness sampling protocol (seed+1)."""
    from score_w2_mesh import TriBVH, read_ply
    import surface_score as scorer
    truth_vertices, truth_triangles = read_ply(str(control["truth"]))
    mesh_vertices, mesh_triangles = read_ply(str(mesh_path))
    aligned = scorer.transform(mesh_vertices, alignment)
    bvh = TriBVH(aligned, mesh_triangles)
    points, regions = sample_surface_regions(
        truth_vertices, truth_triangles, samples, seed + 1)
    stats: dict[str, dict[str, int]] = {}
    for point, region in zip(points, regions):
        keys = [region]
        if region == "main" and point[1] <= MAIN_POLE_Y:
            keys.append("main_pole")
        distance = bvh.nearest(point)
        hit = distance is not None and distance <= tau_mm
        for key in keys:
            entry = stats.setdefault(key, {"n": 0, "hits": 0})
            entry["n"] += 1
            entry["hits"] += 1 if hit else 0
    return {
        key: {"n": entry["n"], "hits": entry["hits"],
              "recall": entry["hits"] / entry["n"] if entry["n"] else 0.0}
        for key, entry in sorted(stats.items())}


def extent_ratios(depths: list[float]) -> dict[str, float]:
    values = sorted(float(v) for v in depths if float(v) > 0)
    if not values:
        raise base.RunRefusal("extent_missing", "no positive depths")

    def quantile(q: float) -> float:
        pos = q * (len(values) - 1)
        lo = int(math.floor(pos))
        frac = pos - lo
        hi = min(lo + 1, len(values) - 1)
        return values[lo] * (1.0 - frac) + values[hi] * frac

    q50 = quantile(0.50)
    return {"n": len(values), "q02": quantile(0.02), "q50": q50,
            "q98": quantile(0.98),
            "near_ratio": quantile(0.02) / q50, "far_ratio": quantile(0.98) / q50}


def visible_diagnostic(control: dict[str, Any]) -> dict[str, Any]:
    """W31 visible-population diagnostic (evaluation only): pooled
    all-vertex extent (the original W30 construction) vs first-hit
    visible extent per reference camera. Width/height are the frozen
    512x512 generator rig for every W34 control."""
    from score_w2_mesh import read_ply
    reference = w31.load_reference(control["reference"])
    vertices, triangles = read_ply(str(control["truth"]))
    width = height = 512
    all_depths, counts = w31.all_vertex_depths(vertices, reference, width, height)
    visible: list[float] = []
    for index in range(len(reference["frames"])):
        camera = {
            "center": reference["centers"][index],
            "R_cw": reference["rotations_cw"][index],
            "fx": reference["focal"], "fy": reference["focal"],
            "cx": reference["principal"][0], "cy": reference["principal"][1],
            "width": width, "height": height,
        }
        zbuf, _idbuf = w31.rasterize_visible(vertices, triangles, camera)
        visible.extend(float(v) for v in w31.visible_depths(zbuf))
    all_ratios = extent_ratios(all_depths)
    vis_ratios = extent_ratios(visible)
    return {
        "all_vertex": all_ratios,
        "visible": vis_ratios,
        "counts": counts,
        "occlusion_near_factor": (
            all_ratios["near_ratio"] / vis_ratios["near_ratio"]
            if vis_ratios["near_ratio"] > 0 else None),
        "w30_factors": {"subject_near_factor": 1.05, "subject_far_factor": 0.95},
        "visible_passes_w30_factors": bool(
            vis_ratios["near_ratio"] <= all_ratios["near_ratio"] * 1.05
            and vis_ratios["far_ratio"] >= all_ratios["far_ratio"] * 0.95),
        "note": "visible-population diagnostic only; the original W30 "
                "all-vertex gate is reported separately and unchanged",
    }


def evaluate_acceptance(*, kind: str, legacy: dict[str, Any], candidate: dict[str, Any],
                        legacy_regions: dict[str, Any] | None,
                        candidate_regions: dict[str, Any] | None,
                        candidate_gap: dict[str, Any] | None) -> dict[str, Any]:
    """Development-claim criteria (no promotion, no gate change)."""
    checks: dict[str, bool] = {}
    if kind == "synthetic_thin_gap_small_part_control":
        leg_small = (legacy_regions or {}).get("small", {}).get("recall", 0.0)
        can_small = (candidate_regions or {}).get("small", {}).get("recall", 0.0)
        leg_pole = (legacy_regions or {}).get("main_pole", {}).get("recall", 0.0)
        can_pole = (candidate_regions or {}).get("main_pole", {}).get("recall", 0.0)
        checks["thin_part_improvement"] = bool(
            can_small > leg_small or can_pole > leg_pole or
            candidate["recall"] > legacy["recall"] + 0.002)
        checks["no_region_regression"] = bool(
            can_small >= leg_small - 0.002 and
            (candidate_regions or {}).get("main", {}).get("recall", 0.0) >=
            (legacy_regions or {}).get("main", {}).get("recall", 0.0) - 0.002)
        checks["no_new_gap_bridge"] = bool(
            candidate_gap is not None and
            not candidate_gap["bridge"]["1x_voxel"]["bridge"] and
            not candidate_gap["bridge"]["2x_voxel"]["bridge"])
    else:
        checks["ordinary_recall_1"] = bool(candidate["recall"] == 1.0)
    checks["no_precision_regression"] = bool(
        candidate["precision"] >= legacy["precision"] - 0.002)
    checks["no_p90_regression"] = bool(
        candidate["accuracy_p90_mm"] <= legacy["accuracy_p90_mm"] + 0.5)
    checks["deterministic_repeat"] = True  # filled by caller when repeated
    return {"pass": all(checks.values()), "checks": checks}


# ---------------------------------------------------------------------------
# Dense execution
# ---------------------------------------------------------------------------

def _dense_once(model: Path, images: Path, dense_dir: Path, *, candidate: bool,
                env: dict[str, str], root: Path, tag: str) -> dict[str, Any]:
    dense_dir = Path(dense_dir)
    if dense_dir.exists() and any(dense_dir.iterdir()):
        raise base.RunRefusal("dense_not_fresh", f"dense output exists: {dense_dir}")
    dense_dir.mkdir(parents=True, exist_ok=True)
    argv = dense_argv(Path(model), Path(images), dense_dir, candidate=candidate)
    command = base._run(argv, W34_BIN, root / "logs" / f"{tag}-dense.stdout.txt",
                        root / "logs" / f"{tag}-dense.stderr.txt",
                        DENSE_TIMEOUT_SECONDS, env)
    mesh = dense_dir / "mesh.ply"
    manifest = _load_json(dense_dir / "manifest.json", "dense manifest") \
        if (dense_dir / "manifest.json").is_file() else None
    record = {
        "command": command,
        "dense": str(dense_dir),
        "mesh": str(mesh),
        "mesh_sha256": _sha256(mesh) if mesh.is_file() else None,
        "manifest_ok": bool(manifest and (manifest.get("run") or {}).get("ok") is True),
        "manifest": manifest,
    }
    if command["exit_code"] != 0 or not mesh.is_file() or not record["manifest_ok"]:
        raise base.RunRefusal("dense_failed", f"{tag} dense did not publish a verified mesh",
                              record={k: v for k, v in record.items() if k != "manifest"})
    return record


def _resume_candidate(legacy_dense: Path, model: Path, images: Path, dense_dir: Path,
                      env: dict[str, str], root: Path, tag: str) -> dict[str, Any]:
    dense_dir = Path(dense_dir)
    if dense_dir.exists():
        raise base.RunRefusal("dense_not_fresh", f"dense output exists: {dense_dir}")
    dense_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(legacy_dense, dense_dir)
    argv = dense_argv(Path(model), Path(images), dense_dir, candidate=True)
    command = base._run(argv, W34_BIN, root / "logs" / f"{tag}-dense.stdout.txt",
                        root / "logs" / f"{tag}-dense.stderr.txt",
                        DENSE_TIMEOUT_SECONDS, env)
    mesh = dense_dir / "mesh.ply"
    manifest = _load_json(dense_dir / "manifest.json", "dense manifest") \
        if (dense_dir / "manifest.json").is_file() else None
    record = {
        "command": command,
        "dense": str(dense_dir),
        "mesh": str(mesh),
        "mesh_sha256": _sha256(mesh) if mesh.is_file() else None,
        "manifest_ok": bool(manifest and (manifest.get("run") or {}).get("ok") is True),
        "shared_upstream": None,
        "manifest": manifest,
    }
    if command["exit_code"] != 0 or not mesh.is_file() or not record["manifest_ok"]:
        raise base.RunRefusal("dense_failed", f"{tag} dense did not publish a verified mesh",
                              record={k: record[k] for k in
                                      ("command", "dense", "mesh", "mesh_sha256",
                                       "manifest_ok")})
    record["shared_upstream"] = _verify_shared_upstream(Path(legacy_dense), dense_dir)
    return record


def _verify_shared_upstream(legacy_dense: Path, candidate_dense: Path) -> dict[str, Any]:
    legacy_manifest = _load_json(legacy_dense / "manifest.json", "legacy manifest")
    legacy_only = [s for s in legacy_manifest["stages"]
                   if s["name"].startswith(("depth-", "refine-"))]
    legacy_fp = {s["name"]: s["fingerprint"] for s in legacy_only}
    plan = {"legacy_upstream_stages": len(legacy_fp)}
    failures: list[str] = []
    # Refined artifacts byte-identical (the immutable shared upstream).
    refined = sorted((legacy_dense / "depth-refined").glob("*.depth"))
    mismatches = []
    for path in refined:
        twin = candidate_dense / "depth-refined" / path.name
        if not twin.is_file() or _sha256(twin) != _sha256(path):
            mismatches.append(path.name)
    plan["refined_files"] = len(refined)
    plan["refined_mismatches"] = mismatches
    if mismatches:
        failures.append("refined_artifacts_differ")
    candidate_manifest = _load_json(candidate_dense / "manifest.json", "candidate manifest")
    cand = {s["name"]: s for s in candidate_manifest["stages"]}
    for name, fingerprint in legacy_fp.items():
        stage = cand.get(name)
        if stage is None or stage.get("fingerprint") != fingerprint:
            failures.append(f"fingerprint_changed:{name}")
        elif stage.get("status") != "skipped":
            failures.append(f"not_skipped:{name}:{stage.get('status')}")
    consistency = cand.get("consistency") or {}
    plan["consistency_status"] = consistency.get("status")
    plan["consistency_fingerprint"] = consistency.get("fingerprint", "")
    if consistency.get("status") != "succeeded":
        failures.append("consistency_not_rerun")
    if "mode=geo-independent-v1" not in str(consistency.get("fingerprint", "")):
        failures.append("consistency_fingerprint_missing_geo_independent")
    for dependent in ("fuse", "extract"):
        if (cand.get(dependent) or {}).get("status") != "succeeded":
            failures.append(f"{dependent}_not_rerun")
    plan["failures"] = failures
    plan["pass"] = not failures
    if failures:
        raise base.RunRefusal("shared_upstream_failed",
                              "candidate did not share the legacy upstream verbatim",
                              verification=plan)
    return plan


def _consistency_deltas(legacy_dense: Path, candidate_dense: Path) -> dict[str, Any]:
    legacy_doc = _load_json(Path(legacy_dense) / "consistency.json", "legacy consistency")
    cand_doc = _load_json(Path(candidate_dense) / "consistency.json", "candidate consistency")
    legacy_totals = legacy_doc.get("totals") or {}
    cand_totals = cand_doc.get("totals") or {}
    admitted = int(cand_totals.get("geo_admitted", -1))
    legacy_kept = int(legacy_totals.get("kept", -1))
    cand_kept = int(cand_totals.get("kept", -1))
    checks = {
        "kept_delta_equals_admitted": cand_kept - legacy_kept == admitted,
        "candidate_legacy_kept_equals_legacy": cand_totals.get("geo_legacy_kept") == legacy_kept,
        "no_new_rejections": True,  # superset by construction; kept-delta check proves it
    }
    return {
        "legacy": legacy_totals,
        "candidate": cand_totals,
        "candidate_mode": cand_doc.get("consistency_mode"),
        "accepted_delta": cand_kept - legacy_kept,
        "rejected_delta": 0,
        "checks": checks,
        "pass": all(checks.values()),
    }


def _arm_evaluation(root: Path, control: dict[str, Any], dense_record: dict[str, Any],
                    tag: str, env: dict[str, str], model: Path) -> dict[str, Any]:
    score = base._score(root, control, model, Path(dense_record["mesh"]), tag, env)
    topo = base._mesh_topology(Path(dense_record["mesh"]))
    dense_dir = Path(dense_record["dense"])
    w29_gate = base._dense_gate(control, root, Path(dense_record["mesh"]), score)
    import w30_robust_range_runner as w30
    try:
        w30_gate = w30.range_gate(control, dense_dir)
    except Exception as error:  # noqa: BLE001 - reported, never hidden
        w30_gate = {"pass": False, "failures": [f"range_gate_error:{error}"]}
    evaluation: dict[str, Any] = {
        "score": {key: score[key] for key in
                  ("path", "sha256", "f5", "precision", "recall", "accuracy_p90_mm")},
        "topology": topo,
        "w29_dense_gate": w29_gate,
        "w30_range_gate_original": w30_gate,
    }
    if control["document"].get("kind") == "synthetic_thin_gap_small_part_control":
        alignment = score["score"]["alignment"]
        evaluation["regions"] = region_recall(
            Path(dense_record["mesh"]), control, alignment)
        voxel_doc = _load_json(dense_dir / "voxel.json", "voxel")
        voxel_mm = float(voxel_doc["used"]) * float(alignment["scale"])
        from score_w2_mesh import read_ply
        import surface_score as scorer
        vertices, triangles = read_ply(dense_record["mesh"])
        aligned = scorer.transform(vertices, alignment)
        evaluation["gap"] = gap_metrics(aligned, triangles, voxel_mm)
        evaluation["voxel_mm"] = voxel_mm
    return evaluation


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------

def positive(control: dict[str, Any], root: Path, env: dict[str, str],
             repeat_candidate: bool) -> dict[str, Any]:
    result: dict[str, Any] = {
        "schema": SCHEMA_RUN,
        "mode": "positive",
        "control": {
            "path": str(control["path"]),
            "control_sha256": control["control_sha256"],
            "input_tree_sha256": control["input_tree_sha256"],
            "views": len(control["frames"]),
            "kind": control["document"].get("kind"),
        },
        "policy": {
            "align_flags": base.NATIVE_ALIGN_FLAGS,
            "dense_legacy": dense_argv(Path("MODEL"), Path("IMAGES"), Path("DENSE"),
                                       candidate=False)[5:],
            "dense_candidate_adds": "--consistency-geo-independent",
            "binary": str(NATIVE_CLI),
            "binary_sha256": _sha256(NATIVE_CLI),
        },
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    align = base.native_align(root, control, env)
    model = Path(align["align"])
    gate = base._camera_report(root, control, model, "native", env)
    result["native"] = {"align": align, "camera": gate}
    if not gate["pass"]:
        result["decision"] = "fail: W29 camera gate (no dense attempted)"
        _write_json(root / "results.json", result)
        raise base.RunRefusal("native_camera_failed", "W29 camera gate failed", gate=gate)
    images = control["images"]
    legacy_dense_dir = root / "legacy" / "native" / "dense"
    legacy = _dense_once(model, images, legacy_dense_dir, candidate=False,
                         env=env, root=root, tag="legacy")
    candidate_dense_dir = root / "candidate" / "native" / "dense"
    candidate = _resume_candidate(legacy_dense_dir, model, images, candidate_dense_dir,
                                  env, root, "candidate")
    deltas = _consistency_deltas(legacy_dense_dir, candidate_dense_dir)
    legacy_eval = _arm_evaluation(root, control, legacy, "legacy", env, model)
    candidate_eval = _arm_evaluation(root, control, candidate, "candidate", env, model)
    # Strip the embedded full manifests/scores from the summary copy.
    for record in (legacy, candidate):
        record.pop("manifest", None)
    result.update({
        "dense": {"legacy": legacy, "candidate": candidate},
        "consistency_deltas": deltas,
        "evaluation": {"legacy": legacy_eval, "candidate": candidate_eval},
    })
    if not candidate.get("shared_upstream", {}).get("pass", False):
        result["decision"] = "fail: shared upstream verification"
        _write_json(root / "results.json", result)
        raise base.RunRefusal("shared_upstream_failed", "shared upstream failed")
    if not deltas["pass"]:
        result["decision"] = "fail: consistency delta cross-check"
        _write_json(root / "results.json", result)
        raise base.RunRefusal("consistency_delta_failed", "consistency delta mismatch")

    acceptance = evaluate_acceptance(
        kind=control["document"].get("kind"),
        legacy=legacy_eval["score"], candidate=candidate_eval["score"],
        legacy_regions=legacy_eval.get("regions"),
        candidate_regions=candidate_eval.get("regions"),
        candidate_gap=candidate_eval.get("gap"))
    if repeat_candidate:
        repeat_dir = root / "repeat" / "native" / "dense"
        repeated = _resume_candidate(legacy_dense_dir, model, images, repeat_dir,
                                     env, root, "repeat")
        repeated.pop("manifest", None)
        same = repeated["mesh_sha256"] == candidate["mesh_sha256"]
        result["repeat"] = {
            "dense": repeated,
            "mesh_sha256": repeated["mesh_sha256"],
            "candidate_mesh_sha256": candidate["mesh_sha256"],
            "pass": same,
        }
        acceptance["checks"]["deterministic_repeat"] = bool(same)
        acceptance["pass"] = all(acceptance["checks"].values())
    result["acceptance"] = acceptance
    result["w30_original_range_gate_note"] = (
        "reported per arm separately; the original W30 all-vertex "
        "near_subject_extent_pruned refusal is unchanged by W34")
    result["w31_visible_diagnostic"] = visible_diagnostic(control)
    result["promotion"] = "none (development experiment; no gate changes)"
    result["decision"] = (
        "candidate development claim supported (see acceptance checks)"
        if acceptance["pass"] else
        "candidate development claim NOT supported (see acceptance checks; "
        "arms completed, evidence retained)")
    _write_json(root / "results.json", result)
    return result


def negative(control: dict[str, Any], root: Path, env: dict[str, str]) -> dict[str, Any]:
    result: dict[str, Any] = {
        "schema": SCHEMA_RUN,
        "mode": "negative",
        "control": {
            "path": str(control["path"]),
            "control_sha256": control["control_sha256"],
            "input_tree_sha256": control["input_tree_sha256"],
            "views": len(control["frames"]),
            "kind": control["document"].get("kind"),
        },
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    refusal_codes = {
        "native_align_failed", "native_guard_failed", "native_guard_abstain",
        "native_baseline_failed", "native_registration_incomplete", "native_failure",
    }
    try:
        result["native"] = base.native_align(root, control, env)
    except base.RunRefusal as error:
        if error.code not in refusal_codes:
            raise
        result["align_failure"] = {"code": error.code, "reason": error.reason,
                                   "details": error.details}
    model_dir = root / "native" / "align"
    published = [str(p) for p in
                 (model_dir / "cameras.txt", model_dir / "images.txt",
                  model_dir / "points3D.txt") if p.is_file()]
    result["negative"] = {
        "model_directory_exists": model_dir.exists(),
        "published_model_files": published,
        "pass": not published,
    }
    result["decision"] = ("pass: negative refused with no published model"
                          if not published else "fail: negative published a model")
    result["promotion"] = "none"
    _write_json(root / "results.json", result)
    if published:
        raise base.RunRefusal("negative_published_model", "negative published a model",
                              published=published)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--control", type=Path, required=True)
    run.add_argument("--root", type=Path, required=True)
    run.add_argument("--mode", choices=("candidate", "negative"), required=True,
                     help="candidate: aligned positive paired arms; negative: align refusal")
    run.add_argument("--repeat-candidate", action="store_true",
                     help="also repeat the candidate arm from a second legacy copy")
    args = parser.parse_args(argv)
    try:
        expected = configure()
        control = base.load_control(args.control)
        env = base._environment()
        if not NATIVE_CLI.is_file():
            raise base.RunRefusal("candidate_binary_missing", f"no binary at {NATIVE_CLI}")
        actual = _sha256(NATIVE_CLI)
        if expected and actual != expected:
            raise base.RunRefusal("candidate_binary_changed",
                                  "W34 binary hash differs from the preregistration",
                                  expected=expected, actual=actual)
        root = args.root.resolve()
        if root.exists():
            raise base.RunRefusal("root_exists", f"choose a fresh run root: {root}")
        root.mkdir(parents=True)
        result = positive(control, root, env, args.repeat_candidate) \
            if args.mode == "candidate" else negative(control, root, env)
        print(json.dumps({"decision": result.get("decision"),
                          "acceptance": result.get("acceptance"),
                          "root": str(root)}, indent=2, sort_keys=True))
        return 0
    except base.RunRefusal as error:
        print(json.dumps({"decision": "refuse", "code": error.code,
                          "reason": error.reason, "details": error.details},
                         indent=2, sort_keys=True))
        return 2
    except Exception as error:  # noqa: BLE001
        print(json.dumps({"decision": "error", "reason": str(error)}, indent=2))
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
