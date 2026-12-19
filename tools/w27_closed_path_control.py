#!/usr/bin/env python3
"""Generate the W27 closed continuous mixed-elevation control.

W26's positive was an OPEN 1.5-turn spiral.  Its first frame had exactly one
consecutive neighbour, became a one-view verified island, and the existing
island bridge (kMinimumIslandViews=3) never attempted it.  W27 therefore uses
a CLOSED path: two azimuth turns while elevation follows one full -60 -> +60 ->
-60 cosine cycle.  The terminal frame is adjacent to the first frame, so every
view has two path neighbours (previous and next, wrapping) and no terminal
singleton can exist.

Surface visibility, cyclic consecutive-path continuity, terminal/first
adjacency and cross-elevation bridge observability are measured analytically
from the declared hull and cameras before any image is rendered.  The control
is sealed only when every frozen design floor is met.  The inference root
contains only images, frames.json and align.json; reference cameras and the
closed truth mesh live under evaluation/ and are never read by either
inference arm.

This tool is new for W27 and does not modify any W19-W26 control or result.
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

SCHEMA_CONTROL = "arcmesh-w27-closed-path-control-v1"
RIG = "closed-helix-32x2-60"
WIDTH = 512
HEIGHT = 512
VIEWS = 32
TURNS = 2.0
ELEVATION_MIN_DEG = -60.0
ELEVATION_MAX_DEG = 60.0
DISTANCE_MM = 330.0
FOCAL_PX = 480.0
RADIUS_MM = 75.0
HULL_POINTS = 18
OBJECT_SEED = 20270901
TEXTURE_SEED = 20500901
TEXTURE_MODE = "fine"

OBSERVATION_SAMPLES = 3000
OBSERVATION_SEED = 12345
STRICT_INCIDENCE_DEG = 60.0
STRICT_MIN_VIEWS = 3
STRICT_MIN_PARALLAX_DEG = 15.0
POSITIVE_MIN_STRICT_FRACTION = 0.95
CONSECUTIVE_MIN_SHARED_FRACTION = 0.15
CONSECUTIVE_MAX_ANGLE_DEG = 30.0
BAND_MIN_EDGES_GE_0_15 = 4
BAND_EDGES = ((-60.0, -40.0), (-40.0, -20.0), (-20.0, 0.0),
              (0.0, 20.0), (20.0, 40.0), (40.0, 60.0001))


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
        azimuth = TURNS * 360.0 * index / VIEWS
        elevation = -ELEVATION_MAX_DEG * math.cos(
            2.0 * math.pi * index / VIEWS)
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


def _graph(visible, threshold):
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
    largest = 0
    for root in roots:
        largest = max(largest, sum(1 for i in range(n) if find(i) == root))
    return len(roots), largest, edges


def measure_design(vertices, triangles, normals, centers, views):
    points, faces, total_area, visible, good_count, max_parallax, strict = \
        _visibility_matrix(vertices, triangles, normals, centers,
                           OBSERVATION_SAMPLES, OBSERVATION_SEED)
    n = len(centers)
    consecutive = [_pair_shared(visible, i, (i + 1) % n) for i in range(n)]
    adjacent = []
    for i in range(n):
        a = centers[i] / np.linalg.norm(centers[i])
        b = centers[(i + 1) % n] / np.linalg.norm(centers[(i + 1) % n])
        adjacent.append(math.degrees(math.acos(
            float(np.clip(np.dot(a, b), -1.0, 1.0)))))
    band_edges = []
    for a in range(len(BAND_EDGES) - 1):
        lo = [i for i, view in enumerate(views)
              if BAND_EDGES[a][0] <= view["elevation_deg"] < BAND_EDGES[a][1]]
        hi = [i for i, view in enumerate(views)
              if BAND_EDGES[a + 1][0] <= view["elevation_deg"] < BAND_EDGES[a + 1][1]]
        values = [_pair_shared(visible, i, j) for i in lo for j in hi]
        band_edges.append({
            "lower_band_deg": list(BAND_EDGES[a]),
            "upper_band_deg": list(BAND_EDGES[a + 1]),
            "view_counts": [len(lo), len(hi)],
            "max_shared_fraction": float(max(values)) if values else 0.0,
            "edges_ge_0_15": int(sum(1 for value in values if value >= 0.15)),
            "edges_ge_0_25": int(sum(1 for value in values if value >= 0.25)),
        })
    connected_015 = _graph(visible, 0.15)
    connected_025 = _graph(visible, 0.25)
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
        "path_closure": {
            "closed": True,
            "terminal_frame": views[-1]["index"],
            "first_frame": views[0]["index"],
            "terminal_to_first_shared_fraction": float(consecutive[-1]),
            "terminal_to_first_angle_deg": float(adjacent[-1]),
            "terminal_to_first_azimuth_step_deg": float(
                views[-1]["path_azimuth_deg"] - views[-2]["path_azimuth_deg"]),
            "terminal_to_first_elevation_step_deg": float(
                views[0]["elevation_deg"] - views[-1]["elevation_deg"]),
            "path_neighbours_per_view": 2,
            "note": "the cyclic pair (view-032 -> view-001) is a real small "
                    "consecutive step; every view has previous and next path "
                    "neighbours",
        },
        "bridge_observability": {
            "consecutive_path_pairs": n,
            "consecutive_shared_fraction": {
                "min": float(min(consecutive)),
                "p10": float(np.percentile(consecutive, 10)),
                "median": float(np.median(consecutive)),
                "max": float(max(consecutive)),
                "count_ge_0_15": int(sum(1 for value in consecutive
                                         if value >= CONSECUTIVE_MIN_SHARED_FRACTION)),
                "count_ge_0_25": int(sum(1 for value in consecutive if value >= 0.25)),
            },
            "consecutive_angle_deg": {
                "min": float(min(adjacent)),
                "median": float(np.median(adjacent)),
                "max": float(max(adjacent)),
            },
            "elevation_band_edges": band_edges,
            "visible_graph_connected_at_0_15": connected_015[0] == 1,
            "visible_graph_components_at_0_15": connected_015[0],
            "visible_graph_edges_at_0_15": connected_015[2],
            "visible_graph_connected_at_0_25": connected_025[0] == 1,
            "visible_graph_components_at_0_25": connected_025[0],
            "visible_graph_edges_at_0_25": connected_025[2],
        },
    }


def _check_design(design: dict[str, Any]) -> None:
    surface = design["surface_visibility"]
    if surface["strict_full_surface_fraction"] < POSITIVE_MIN_STRICT_FRACTION:
        raise RuntimeError(
            "closed path does not meet the preregistered full-surface observation "
            f"floor: {surface['strict_full_surface_fraction']:.4f} < "
            f"{POSITIVE_MIN_STRICT_FRACTION}")
    closure = design["path_closure"]
    if not closure["closed"]:
        raise RuntimeError("path is not closed")
    if closure["path_neighbours_per_view"] < 2:
        raise RuntimeError("a view has fewer than two path neighbours")
    if closure["terminal_to_first_shared_fraction"] < \
            CONSECUTIVE_MIN_SHARED_FRACTION:
        raise RuntimeError(
            "terminal/first pair does not meet the consecutive overlap floor: "
            f"{closure['terminal_to_first_shared_fraction']:.4f} < "
            f"{CONSECUTIVE_MIN_SHARED_FRACTION}")
    bridge = design["bridge_observability"]
    consecutive = bridge["consecutive_shared_fraction"]
    if consecutive["count_ge_0_15"] != bridge["consecutive_path_pairs"]:
        raise RuntimeError(
            "closed acquisition path has a shared-surface gap: "
            f"{consecutive['count_ge_0_15']} of "
            f"{bridge['consecutive_path_pairs']} cyclic pairs >= "
            f"{CONSECUTIVE_MIN_SHARED_FRACTION}")
    if bridge["consecutive_angle_deg"]["max"] > CONSECUTIVE_MAX_ANGLE_DEG:
        raise RuntimeError(
            "consecutive acquisition step is too large: "
            f"{bridge['consecutive_angle_deg']['max']:.2f} deg > "
            f"{CONSECUTIVE_MAX_ANGLE_DEG}")
    if not bridge["visible_graph_connected_at_0_15"]:
        raise RuntimeError("analytic visible view graph is not connected at 0.15")
    if not bridge["visible_graph_connected_at_0_25"]:
        raise RuntimeError("analytic visible view graph is not connected at 0.25")
    for band in bridge["elevation_band_edges"]:
        if band["edges_ge_0_15"] < BAND_MIN_EDGES_GE_0_15:
            raise RuntimeError(
                "elevation transition lacks preregistered bridge edges: "
                f"{band['lower_band_deg']} -> {band['upper_band_deg']} "
                f"has {band['edges_ge_0_15']} < {BAND_MIN_EDGES_GE_0_15}")


def generate_control(out: Path, spec: dict[str, Any], *, profile: Path) -> dict[str, Any]:
    out = out.resolve()
    if out.exists():
        raise RuntimeError(f"control root exists: {out}")
    object_seed = int(spec["object_seed"])
    texture_seed = int(spec.get("texture_seed", TEXTURE_SEED))
    vertices, triangles, normals, offsets = w18._hull(object_seed, RADIUS_MM)
    field = renderer.BandlimitedField(texture_seed, waves=48,
                                      frequency_range=(8.0, 20.0))
    second = renderer.BandlimitedField(texture_seed + 7919, waves=48,
                                       frequency_range=(8.0, 20.0))
    path = camera_path()
    centers = np.asarray([eye for eye, _ in path], dtype=np.float64)
    views = rig_views()
    design = measure_design(vertices, triangles, normals, centers, views)
    _check_design(design)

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
        "schema": "arcmesh-w27-align-v1",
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
        "kind": "synthetic_closed_path_control",
        "control_id": spec["control_id"],
        "control_role": "closed_path_positive",
        "expected": "positive",
        "group": spec["group"],
        "suite_id": spec.get("suite_id", "w27-closed-path-v1"),
        "generator": "tools/w27_closed_path_control.py",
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
            "kind": "closed_continuous_elevation_helix",
            "turns": TURNS,
            "views": views,
            "views_count": VIEWS,
            "distance_mm": DISTANCE_MM,
            "elevation_min_deg": ELEVATION_MIN_DEG,
            "elevation_max_deg": ELEVATION_MAX_DEG,
            "width": WIDTH,
            "height": HEIGHT,
            "path_note": "two azimuth turns with one full elevation cosine cycle; "
                         "frame order is the acquisition order and the terminal "
                         "frame is adjacent to the first",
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
            "consecutive_shared_fraction_min": CONSECUTIVE_MIN_SHARED_FRACTION,
            "consecutive_angle_deg_max": CONSECUTIVE_MAX_ANGLE_DEG,
            "visible_graph_connected_at_0_15": True,
            "visible_graph_connected_at_0_25": True,
            "elevation_band_edges_min": BAND_MIN_EDGES_GE_0_15,
            "closed_path": True,
            "path_neighbours_per_view_min": 2,
            "note": "measured analytically before any image is rendered; the control is sealed only when every floor is met",
        },
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "note": "Synthetic closed continuous-path same-photo control; not a real, held-out or release claim.",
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
    generate.add_argument("--suite-id", default="w27-closed-path-v1")
    generate.add_argument("--object-seed", type=int, default=OBJECT_SEED)
    generate.add_argument("--texture-seed", type=int, default=TEXTURE_SEED)
    args = parser.parse_args(argv)
    if args.command == "generate":
        spec = {
            "control_id": args.control_id,
            "group": args.group,
            "suite_id": args.suite_id,
            "object_seed": args.object_seed,
            "texture_seed": args.texture_seed,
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
            "design": document["design"],
        }, indent=2, sort_keys=True))
        return 0
    parser.error("unknown command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
