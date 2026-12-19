#!/usr/bin/env python3
"""Generate the W19 closed-surface same-photo control.

The object is a closed, watertight, asymmetric synthetic hull with an
intrinsic 3D bandlimited albedo.  The acquisition is one continuous,
overlapping two-turn elevation spiral (64 views, -60 to +60 degrees) rather
than disjoint elevation rings.  Surface visibility and path/bridge
observability are measured analytically from the true cameras and truth before
any image is rendered.  The inference root contains only images, frames.json
and align.json; reference cameras and the full closed truth mesh live under
evaluation/ and are never read by either inference arm.

This tool is new for W19 and deliberately does not modify the W18 generator or
its pinned control hashes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import full_surface_control as w18  # noqa: E402
import synthetic_cpu_fixture as renderer  # noqa: E402
from artifact_identity import canonical_json, sha256_file, tree_digest  # noqa: E402

SCHEMA_CONTROL = "arcmesh-w19-closed-surface-control-v1"
RIG = "closed-helix-64x2-60"
WIDTH = 512
HEIGHT = 512
VIEWS = 64
TURNS = 2.0
ELEVATION_MIN_DEG = -60.0
ELEVATION_MAX_DEG = 60.0
DISTANCE_MM = 330.0
FOCAL_PX = 480.0
RADIUS_MM = 75.0
HULL_POINTS = 18
OBJECT_SEED = 20270116
TEXTURE_SEED = OBJECT_SEED + 104729
TEXTURE_MODE = "fine"

OBSERVATION_SAMPLES = 3000
OBSERVATION_SEED = 12347
STRICT_INCIDENCE_DEG = 60.0
STRICT_MIN_VIEWS = 3
STRICT_MIN_PARALLAX_DEG = 15.0
POSITIVE_MIN_STRICT_FRACTION = 0.95
BRIDGE_MIN_CONSECUTIVE_SHARED = 0.15
BRIDGE_MIN_CONSECUTIVE_PAIRS = 61
BRIDGE_MIN_BAND_EDGES = 8
BRIDGE_BAND_SHARED = 0.15


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")


def _seal(document: dict[str, Any], field: str) -> dict[str, Any]:
    document[field] = hashlib.sha256(
        canonical_json({key: value for key, value in document.items()
                        if key != field}).encode("utf-8")).hexdigest()
    return document


def rig_views() -> list[dict[str, float]]:
    views = []
    for index in range(VIEWS):
        azimuth = TURNS * 360.0 * index / (VIEWS - 1)
        elevation = ELEVATION_MIN_DEG + (
            ELEVATION_MAX_DEG - ELEVATION_MIN_DEG) * index / (VIEWS - 1)
        views.append({
            "index": index,
            "path_azimuth_deg": azimuth,
            "azimuth_deg": azimuth % 360.0,
            "elevation_deg": elevation,
        })
    return views


def camera_path() -> list[tuple[np.ndarray, np.ndarray]]:
    path = []
    for view in rig_views():
        elevation = math.radians(float(view["elevation_deg"]))
        azimuth = math.radians(float(view["path_azimuth_deg"]))
        eye = np.array([
            DISTANCE_MM * math.cos(elevation) * math.cos(azimuth),
            DISTANCE_MM * math.sin(elevation),
            DISTANCE_MM * math.cos(elevation) * math.sin(azimuth),
        ])
        rotation, _ = renderer.look_at(eye, np.zeros(3))
        path.append((eye, rotation))
    return path


def _hull(seed: int):
    vertices, triangles, normals, offsets = w18._hull(seed, RADIUS_MM)
    return (np.asarray(vertices, dtype=np.float64),
            np.asarray(triangles, dtype=np.int64),
            np.asarray(normals, dtype=np.float64),
            np.asarray(offsets, dtype=np.float64))


def _visibility_matrix(vertices, triangles, normals, cameras, samples, seed):
    points, faces, total_area = w18._sample_surface(vertices, triangles, samples, seed)
    visible = np.zeros((len(points), len(cameras)), dtype=bool)
    incidence = np.full((len(points), len(cameras)), 180.0)
    for i, point in enumerate(points):
        normal = normals[faces[i]]
        for j, camera in enumerate(cameras):
            direction = camera - point
            length = np.linalg.norm(direction)
            if length <= 0:
                continue
            direction /= length
            cosang = float(np.dot(normal, direction))
            incidence[i, j] = math.degrees(math.acos(max(-1.0, min(1.0, cosang))))
            if cosang <= 1e-9:
                continue
            if not w18._ray_blocked(point, camera, vertices, triangles):
                visible[i, j] = True
    good = visible & (incidence <= STRICT_INCIDENCE_DEG)
    good_count = good.sum(axis=1)
    max_parallax = np.zeros(len(points))
    for i in range(len(points)):
        idx = np.where(good[i])[0]
        if idx.size < 2:
            continue
        rays = []
        for j in idx:
            ray = cameras[j] - points[i]
            rays.append(ray / np.linalg.norm(ray))
        best = 0.0
        for a in range(len(rays)):
            for b in range(a + 1, len(rays)):
                best = max(best, math.degrees(math.acos(
                    max(-1.0, min(1.0, float(np.dot(rays[a], rays[b])))))))
        max_parallax[i] = best
    strict = (good_count >= STRICT_MIN_VIEWS) & \
        (max_parallax >= STRICT_MIN_PARALLAX_DEG)
    return points, faces, total_area, visible, good_count, max_parallax, strict


def _pair_shared(visible, i, j):
    return float((visible[:, i] & visible[:, j]).mean())


def _graph_connected(visible, threshold):
    n = visible.shape[1]
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    edges = 0
    for i in range(n):
        for j in range(i + 1, n):
            if _pair_shared(visible, i, j) >= threshold:
                union(i, j)
                edges += 1
    roots = {find(i) for i in range(n)}
    return len(roots) == 1, len(roots), edges


def measure_design(vertices, triangles, normals, centers, views):
    points, faces, total_area, visible, good_count, max_parallax, strict = \
        _visibility_matrix(vertices, triangles, normals, centers,
                           OBSERVATION_SAMPLES, OBSERVATION_SEED)
    consecutive = [_pair_shared(visible, i, i + 1) for i in range(len(centers) - 1)]
    bands = [(-60.0, -40.0), (-40.0, -20.0), (-20.0, 0.0),
             (0.0, 20.0), (20.0, 40.0), (40.0, 60.0001)]
    band_edges = []
    for a in range(len(bands) - 1):
        lo = [i for i, view in enumerate(views)
              if bands[a][0] <= view["elevation_deg"] < bands[a][1]]
        hi = [i for i, view in enumerate(views)
              if bands[a + 1][0] <= view["elevation_deg"] < bands[a + 1][1]]
        values = [_pair_shared(visible, i, j) for i in lo for j in hi]
        band_edges.append({
            "lower_band_deg": list(bands[a]),
            "upper_band_deg": list(bands[a + 1]),
            "view_counts": [len(lo), len(hi)],
            "max_shared_fraction": float(max(values)) if values else 0.0,
            "edges_ge_0_15": int(sum(1 for value in values if value >= BRIDGE_BAND_SHARED)),
            "edges_ge_0_25": int(sum(1 for value in values if value >= 0.25)),
        })
    connected_015 = _graph_connected(visible, 0.15)
    connected_025 = _graph_connected(visible, 0.25)
    adjacent = []
    for i in range(len(centers) - 1):
        a = centers[i] / np.linalg.norm(centers[i])
        b = centers[i + 1] / np.linalg.norm(centers[i + 1])
        cosine = float(np.clip(np.dot(a, b), -1.0, 1.0))
        adjacent.append(math.degrees(math.acos(cosine)))
    return {
        "samples": int(len(points)),
        "truth_area_mm2": float(total_area),
        "surface_visibility": {
            "strict_full_surface_fraction": float(strict.mean()),
            "visible_any_fraction": float(visible.any(axis=1).mean()),
            "mean_good_views": float(good_count.mean()),
            "min_good_views": int(good_count.min()),
            "mean_max_parallax_deg": float(max_parallax.mean()),
            "strict_incidence_deg": STRICT_INCIDENCE_DEG,
            "strict_min_views": STRICT_MIN_VIEWS,
            "strict_min_parallax_deg": STRICT_MIN_PARALLAX_DEG,
        },
        "bridge_observability": {
            "consecutive_path_pairs": len(consecutive),
            "consecutive_shared_fraction": {
                "min": float(min(consecutive)),
                "p10": float(np.percentile(consecutive, 10)),
                "median": float(np.median(consecutive)),
                "max": float(max(consecutive)),
                "count_ge_0_15": int(sum(1 for value in consecutive
                                         if value >= BRIDGE_MIN_CONSECUTIVE_SHARED)),
                "count_ge_0_25": int(sum(1 for value in consecutive if value >= 0.25)),
            },
            "elevation_band_edges": band_edges,
            "visible_graph_connected_at_0_15": connected_015[0],
            "visible_graph_components_at_0_15": connected_015[1],
            "visible_graph_edges_at_0_15": connected_015[2],
            "visible_graph_connected_at_0_25": connected_025[0],
            "visible_graph_components_at_0_25": connected_025[1],
            "visible_graph_edges_at_0_25": connected_025[2],
            "adjacent_3d_angle_deg": {
                "min": float(min(adjacent)),
                "median": float(np.median(adjacent)),
                "max": float(max(adjacent)),
            },
        },
    }


def generate_control(out: Path, spec: dict[str, Any], *, profile: Path) -> dict[str, Any]:
    out = out.resolve()
    if out.exists():
        raise RuntimeError(f"control root exists: {out}")
    object_seed = int(spec["object_seed"])
    texture_seed = int(spec.get("texture_seed", object_seed + 104729))
    vertices, triangles, normals, offsets = _hull(object_seed)
    if spec.get("expected") != "positive":
        raise ValueError("W19 control is a positive closed-surface control")
    field = renderer.BandlimitedField(texture_seed, waves=48,
                                      frequency_range=(8.0, 20.0))
    second = renderer.BandlimitedField(texture_seed + 7919, waves=48,
                                       frequency_range=(8.0, 20.0))
    path = camera_path()
    centers = np.asarray([eye for eye, _ in path], dtype=np.float64)
    views = rig_views()
    design = measure_design(vertices, triangles, normals, centers, views)
    strict_fraction = design["surface_visibility"]["strict_full_surface_fraction"]
    if strict_fraction < POSITIVE_MIN_STRICT_FRACTION:
        raise RuntimeError(
            "rig does not meet the preregistered closed-surface observation floor: "
            f"{strict_fraction:.4f} < {POSITIVE_MIN_STRICT_FRACTION}")
    bridge = design["bridge_observability"]
    consecutive = bridge["consecutive_shared_fraction"]
    if consecutive["count_ge_0_15"] < BRIDGE_MIN_CONSECUTIVE_PAIRS:
        raise RuntimeError(
            "continuous path does not meet the preregistered consecutive bridge floor: "
            f"{consecutive['count_ge_0_15']} < {BRIDGE_MIN_CONSECUTIVE_PAIRS}")
    if not bridge["visible_graph_connected_at_0_15"]:
        raise RuntimeError("analytic visible view graph is not connected at 0.15")
    for band in bridge["elevation_band_edges"]:
        if band["edges_ge_0_15"] < BRIDGE_MIN_BAND_EDGES:
            raise RuntimeError(
                "elevation transition lacks preregistered bridge edges: "
                f"{band['lower_band_deg']} -> {band['upper_band_deg']} "
                f"has {band['edges_ge_0_15']} < {BRIDGE_MIN_BAND_EDGES}")

    input_root = out / "input"
    images = input_root / "images"
    images.mkdir(parents=True)
    frames = []
    rotations = []
    for index, (eye, rotation) in enumerate(path):
        image = renderer.render_hull_view(
            vertices, normals, offsets, field, second, eye,
            WIDTH, HEIGHT, FOCAL_PX)
        name = f"view-{index + 1:03d}.png"
        Image.fromarray(image).save(images / name)
        frames.append(name)
        rotations.append([[float(rotation[j, i]) for j in range(3)]
                          for i in range(3)])
    _write_json(input_root / "frames.json", frames)
    _write_json(input_root / "align.json", {
        "schema": "arcmesh-w19-align-v1",
        "control_id": spec["control_id"],
        "units": "millimetres; inference root contains no poses, focal or truth",
        "note": "images, ordered frames and config only; evaluation is disjoint",
    })

    evaluation = out / "evaluation"
    reference = {
        "schema": "arcmesh-control-reference-frame-v1",
        "selected_frames": frames,
        "reference_focal_px": FOCAL_PX,
        "reference_principal_point_px": [WIDTH / 2.0, HEIGHT / 2.0],
        "camera_centers_mm": [[float(value) for value in eye] for eye in centers],
        "camera_rotation_camera_to_world": rotations,
        "units": "millimetres",
        "note": "evaluation-only; neither inference arm reads this file",
    }
    _write_json(evaluation / "reference-cameras.json", reference)
    renderer.write_ply(evaluation / "truth.ply", vertices, triangles)

    definition = {
        "schema": SCHEMA_CONTROL,
        "kind": "synthetic_closed_surface_control",
        "control_id": spec["control_id"],
        "control_role": "closed_surface_same_photo_positive",
        "expected": "positive",
        "group": spec["group"],
        "suite_id": spec.get("suite_id", "w19-closed-surface-same-photo-v1"),
        "generator": "tools/w19_closed_surface_control.py",
        "generator_sha256": sha256_file(Path(__file__).resolve()),
        "renderer": "tools/synthetic_cpu_fixture.py",
        "renderer_sha256": sha256_file(TOOLS / "synthetic_cpu_fixture.py"),
        "w18_helper": {
            "path": "tools/full_surface_control.py",
            "sha256": sha256_file(TOOLS / "full_surface_control.py"),
            "usage": "read-only helpers: hull construction, surface sampling, ray/mesh visibility, PLY writing",
        },
        "profile": {"path": str(profile.resolve()),
                    "sha256": sha256_file(profile.resolve())},
        "input": {
            "root": str(input_root),
            "images": "images",
            "frames": "frames.json",
            "frames_sha256": hashlib.sha256(
                canonical_json(frames).encode("utf-8")).hexdigest(),
            "tree_sha256": tree_digest(input_root),
        },
        "evaluation": {
            "root": str(evaluation),
            "reference": str(evaluation / "reference-cameras.json"),
            "reference_sha256": sha256_file(evaluation / "reference-cameras.json"),
            "truth": str(evaluation / "truth.ply"),
            "truth_sha256": sha256_file(evaluation / "truth.ply"),
            "truth_mode": "full_closed",
        },
        "rig": {
            "name": RIG,
            "kind": "continuous_overlapping_elevation_spiral",
            "turns": TURNS,
            "views": views,
            "views_count": VIEWS,
            "distance_mm": DISTANCE_MM,
            "elevation_min_deg": ELEVATION_MIN_DEG,
            "elevation_max_deg": ELEVATION_MAX_DEG,
            "width": WIDTH,
            "height": HEIGHT,
            "path_note": "frame order is the continuous acquisition order; every consecutive pair differs by one small azimuth/elevation step",
        },
        "object": {
            "seed": object_seed,
            "texture_seed": texture_seed,
            "texture_mode": TEXTURE_MODE,
            "radius_mm": RADIUS_MM,
            "hull_points": HULL_POINTS,
            "physical_interpretation": "closed watertight asymmetric convex artifact proxy, intrinsically textured by a world-fixed 3D albedo, suspended free of support or occluders",
        },
        "support": "none",
        "focal_px": FOCAL_PX,
        "design": design,
        "preregistered_expectation": {
            "strict_full_surface_fraction_min": POSITIVE_MIN_STRICT_FRACTION,
            "consecutive_bridge_shared_fraction_min": BRIDGE_MIN_CONSECUTIVE_SHARED,
            "consecutive_bridge_pairs_min": BRIDGE_MIN_CONSECUTIVE_PAIRS,
            "elevation_band_edges_min": BRIDGE_MIN_BAND_EDGES,
            "elevation_band_shared_fraction_min": BRIDGE_BAND_SHARED,
            "note": "measured analytically before any image is rendered; the control is sealed only when every floor is met",
        },
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "note": "Synthetic closed-surface same-photo control; not a real, held-out or release claim.",
    }
    definition = _seal(definition, "control_sha256")
    _write_json(out / "control.json", definition)
    return definition


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    generate = sub.add_parser("generate")
    generate.add_argument("--root", type=Path, required=True)
    generate.add_argument("--profile", type=Path, required=True)
    generate.add_argument("--control-id", required=True)
    generate.add_argument("--group", required=True)
    generate.add_argument("--suite-id", default="w19-closed-surface-same-photo-v1")
    generate.add_argument("--object-seed", type=int, default=OBJECT_SEED)
    generate.add_argument("--texture-seed", type=int)
    args = parser.parse_args(argv)
    spec = {
        "control_id": args.control_id,
        "group": args.group,
        "suite_id": args.suite_id,
        "object_seed": args.object_seed,
        "texture_seed": args.texture_seed or args.object_seed + 104729,
        "expected": "positive",
    }
    try:
        document = generate_control(args.root, spec, profile=args.profile)
    except Exception as error:  # noqa: BLE001
        print(json.dumps({"decision": "refuse", "reason": str(error)},
                         indent=2, sort_keys=True))
        return 2
    print(json.dumps({
        "decision": "generated",
        "root": str(args.root.resolve()),
        "control_sha256": document["control_sha256"],
        "control_id": document["control_id"],
        "strict_full_surface_fraction":
            document["design"]["surface_visibility"]["strict_full_surface_fraction"],
        "consecutive_bridge": document["design"]["bridge_observability"][
            "consecutive_shared_fraction"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
