#!/usr/bin/env python3
"""Generate a deterministic positive control with near-duplicate view clusters.

The existing ring and mixed controls have well-separated view directions, so a
leave-one-camera-out fold is normally independent.  This control deliberately
puts four views inside a 0.4 degree azimuth span at each of six base azimuths.
A plain leave-one-camera-out guard must abstain on every view because a
near-duplicate remains in training; the grouped guard must hold out the whole
cluster and remove the correlation buffer before it can score the fold.

Only images, the ordered frame list and a pose-free align config are written to
the inference root.  Reference cameras and truth are written under evaluation/
and are never read by the inference arm.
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

import full_surface_control as hull  # noqa: E402
import synthetic_cpu_fixture as renderer  # noqa: E402
from artifact_identity import canonical_json, sha256_file, tree_digest  # noqa: E402

SCHEMA = "arcmesh-measured-like-control-v1"
WIDTH = 512
HEIGHT = 512
FOCAL = 420.0
DISTANCE_MM = 330.0
RADIUS_MM = 75.0
ELEVATION_DEG = 40.0
def _cluster_offsets(members: int) -> list[float]:
    if members == 2:
        return [-0.20, 0.20]
    if members == 3:
        return [-0.20, 0.0, 0.20]
    if members == 4:
        return [-0.20, -0.067, 0.067, 0.20]
    raise ValueError("cluster members must be 2, 3 or 4")


def _base_azimuths(clusters: int) -> list[float]:
    return [360.0 * index / clusters for index in range(clusters)]


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")


def _seal(document: dict[str, Any], field: str) -> dict[str, Any]:
    document[field] = hashlib.sha256(
        canonical_json({key: value for key, value in document.items()
                        if key != field}).encode("utf-8")).hexdigest()
    return document


def _rotations(rotation) -> list[list[float]]:
    return [[float(rotation[j, i]) for j in range(3)] for i in range(3)]


def _camera(azimuth_deg: float) -> tuple[np.ndarray, np.ndarray]:
    elevation = math.radians(ELEVATION_DEG)
    azimuth = math.radians(azimuth_deg)
    eye = np.array([
        DISTANCE_MM * math.cos(elevation) * math.cos(azimuth),
        DISTANCE_MM * math.sin(elevation),
        DISTANCE_MM * math.cos(elevation) * math.sin(azimuth),
    ])
    rotation, _ = renderer.look_at(eye, np.zeros(3))
    return eye, rotation


def generate(root: Path, profile: Path, control_id: str, object_seed: int,
             texture_seed: int, clusters: int = 6,
             members: int = 4) -> dict[str, Any]:
    base_azimuths = _base_azimuths(clusters)
    cluster_offsets = _cluster_offsets(members)
    if clusters < 3 or members < 2 or clusters * members > 64:
        raise ValueError("clusters must be >= 3, members >= 2 and total <= 64")
    root = root.resolve()
    if root.exists():
        raise RuntimeError(f"control root exists: {root}")
    root.mkdir(parents=True)

    vertices, triangles, normals, offsets = hull._hull(object_seed, RADIUS_MM)
    field = renderer.BandlimitedField(texture_seed, waves=48,
                                      frequency_range=(8.0, 20.0))
    second = renderer.BandlimitedField(texture_seed + 7919, waves=48,
                                       frequency_range=(8.0, 20.0))
    images = root / "input" / "images"
    images.mkdir(parents=True)
    frames: list[str] = []
    centers: list[list[float]] = []
    rotations: list[list[list[float]]] = []
    views: list[dict[str, Any]] = []
    cluster_records: list[dict[str, Any]] = []
    for cluster_index, base_azimuth in enumerate(base_azimuths):
        member_indices: list[int] = []
        for offset in cluster_offsets:
            azimuth = base_azimuth + offset
            eye, rotation = _camera(azimuth)
            image = renderer.render_hull_view(vertices, normals, offsets, field,
                                              second, eye, WIDTH, HEIGHT, FOCAL)
            name = f"view-{len(frames) + 1:03d}.png"
            Image.fromarray(image).save(images / name)
            member_indices.append(len(frames))
            frames.append(name)
            centers.append([float(value) for value in eye])
            rotations.append(_rotations(rotation))
            views.append({
                "azimuth_deg": float(azimuth),
                "elevation_deg": float(ELEVATION_DEG),
                "cluster": cluster_index,
                "cluster_offset_deg": float(offset),
            })
        cluster_records.append({
            "cluster_index": cluster_index,
            "base_azimuth_deg": float(base_azimuth),
            "member_indices": member_indices,
            "member_frames": [frames[index] for index in member_indices],
            "span_deg": float(max(cluster_offsets) - min(cluster_offsets)),
            "max_within_pair_separation_deg": float(
                max(cluster_offsets) - min(cluster_offsets)),
        })

    _write_json(root / "input" / "frames.json", frames)
    _write_json(root / "input" / "align.json", {
        "schema": "arcmesh-full-surface-control-align-v1",
        "control_id": control_id,
        "units": "millimetres; inference root contains no poses, focal or truth",
        "note": "clustered near-duplicate positive; grouped folds must remove the "
                "correlation buffer before scoring",
    })

    evaluation = root / "evaluation"
    _write_json(evaluation / "reference-cameras.json", {
        "schema": "arcmesh-control-reference-frame-v1",
        "selected_frames": frames,
        "reference_focal_px": FOCAL,
        "reference_principal_point_px": [WIDTH / 2.0, HEIGHT / 2.0],
        "camera_centers_mm": centers,
        "camera_rotation_camera_to_world": rotations,
        "units": "millimetres",
        "note": "evaluation-only; clustered near-duplicate positive",
    })
    renderer.write_ply(evaluation / "truth.ply", vertices, triangles)

    truth_vertices, truth_triangles, truth_info = hull._truth_for_mode(
        vertices, triangles, support_plane_y=None, truth_mode="measured_surface",
        cameras=np.asarray(centers))
    observation = hull.measure_observation(truth_vertices, truth_triangles,
                                           np.asarray(centers),
                                           support_plane_y=None)

    definition = {
        "schema": SCHEMA,
        "kind": "synthetic_clustered_near_duplicate_positive",
        "control_id": control_id,
        "control_role": "clustered_near_duplicate_positive",
        "expected": "positive",
        "group": "w25-dev",
        "suite_id": "w25-camera-guard-groups-v1",
        "generator": "tools/w25_grouped_fold_control.py",
        "generator_sha256": sha256_file(Path(__file__).resolve()),
        "renderer": "tools/synthetic_cpu_fixture.py",
        "renderer_sha256": sha256_file(TOOLS / "synthetic_cpu_fixture.py"),
        "helper": "tools/full_surface_control.py",
        "helper_sha256": sha256_file(TOOLS / "full_surface_control.py"),
        "profile": {"path": str(profile.resolve()),
                    "sha256": sha256_file(profile.resolve())},
        "input": {
            "root": str(root / "input"),
            "images": "images",
            "frames": "frames.json",
            "frames_sha256": hashlib.sha256(
                canonical_json(frames).encode("utf-8")).hexdigest(),
            "tree_sha256": tree_digest(root / "input"),
        },
        "evaluation": {
            "root": str(evaluation),
            "reference": str(evaluation / "reference-cameras.json"),
            "reference_sha256": sha256_file(evaluation / "reference-cameras.json"),
            "truth": str(evaluation / "truth.ply"),
            "truth_sha256": sha256_file(evaluation / "truth.ply"),
        },
        "rig": {
            "name": f"ring-{clusters}x{members}-clustered-40",
            "clusters_count": clusters,
            "cluster_members": members,
            "views": views,
            "clusters": cluster_records,
            "distance_mm": DISTANCE_MM,
            "elevation_deg": ELEVATION_DEG,
            "width": WIDTH,
            "height": HEIGHT,
            "views_count": len(frames),
        },
        "object": {
            "seed": object_seed,
            "texture_seed": texture_seed,
            "texture_mode": "fine",
            "radius_mm": RADIUS_MM,
            "hull_points": 18,
        },
        "truth": truth_info,
        "observation": observation,
        "focal_px": FOCAL,
        "note": ("Synthetic clustered near-duplicate positive; not a real, "
                 "held-out or release claim."),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    return _seal(definition, "control_sha256")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--control-id", required=True)
    parser.add_argument("--object-seed", type=int, required=True)
    parser.add_argument("--texture-seed", required=True, type=int)
    parser.add_argument("--clusters", type=int, default=6)
    parser.add_argument("--members", type=int, default=4)
    args = parser.parse_args(argv)
    try:
        document = generate(args.root, args.profile, args.control_id,
                            args.object_seed, args.texture_seed,
                            clusters=args.clusters, members=args.members)
        _write_json(args.root.resolve() / "control.json", document)
    except Exception as error:  # noqa: BLE001
        print(json.dumps({"decision": "refuse", "reason": str(error)},
                         indent=2, sort_keys=True))
        return 2
    print(json.dumps({
        "decision": "generated",
        "root": str(args.root.resolve()),
        "control_sha256": document["control_sha256"],
        "control_id": document["control_id"],
        "observation": document["observation"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
