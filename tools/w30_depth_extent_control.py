#!/usr/bin/env python3
"""Generate a fresh W30 legitimate depth-extent control.

The W29 reserved failure came from sparse track-2 points triangulated at
100-1000x the object depth. A robust range must reject those tails without
also pruning genuine near/far surface. This control makes the genuine
near/far support explicit: the same sealed convex hull is stretched 2.5x
along one horizontal axis, so views along that axis see a real 3-7 model-unit
depth extent while perpendicular views see the ordinary 6-8 shell. A range
that collapses to the median (or to a narrow band around it) erases the near
or far end of the object; the W30 range gate measures that against the
evaluation-only truth.

The inference root contains only images, frames.json and align.json. The
reference cameras and truth mesh live under evaluation/ and are never read by
inference. The generator is deterministic and refuses an existing root.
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

SCHEMA = "arcmesh-measured-like-control-v1"
KIND = "synthetic_depth_extent_control"
WIDTH = 512
HEIGHT = 512
FOCAL = 480.0
DISTANCE = 420.0
RADIUS = 75.0
DEPTH_STRETCH = 2.5
VIEWS = 24
OBJECT_SEED = 20271202
TEXTURE_SEED = 20501202
RIG = "ring-24x40"


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")


def _seal(document: dict[str, Any], field: str) -> dict[str, Any]:
    document[field] = hashlib.sha256(
        canonical_json({key: value for key, value in document.items()
                        if key != field}).encode("utf-8")).hexdigest()
    return document


def _stretched_hull(seed: int):
    vertices, triangles, normals, offsets = w18._hull(seed, RADIUS)
    scale = np.asarray([1.0, 1.0, DEPTH_STRETCH], dtype=np.float64)
    vertices = vertices * scale[None, :]
    inverse = 1.0 / scale
    transformed = normals * inverse[None, :]
    lengths = np.linalg.norm(transformed, axis=1)
    normals = transformed / lengths[:, None]
    offsets = offsets / lengths
    return vertices, triangles, normals, offsets


def _truth_depth_extent(vertices, reference):
    rotation_world = np.asarray(reference["camera_rotation_camera_to_world"],
                               dtype=np.float64)
    centers = np.asarray(reference["camera_centers_mm"], dtype=np.float64)
    focal = float(reference["reference_focal_px"])
    principal = np.asarray(reference["reference_principal_point_px"],
                          dtype=np.float64)
    depths = []
    for center, rotation in zip(centers, rotation_world):
        world_to_camera = rotation.T
        camera = (np.asarray(vertices) - center[None, :]) @ world_to_camera.T
        z = camera[:, 2]
        x = focal * camera[:, 0] / z + principal[0]
        y = focal * camera[:, 1] / z + principal[1]
        inside = (z > 1e-6) & (x >= 0) & (x <= WIDTH - 1) & \
            (y >= 0) & (y <= HEIGHT - 1)
        depths.extend(float(value) for value in z[inside])
    depths.sort()
    if not depths:
        raise RuntimeError("truth has no in-image depth sample")
    def quantile(q: float) -> float:
        position = q * (len(depths) - 1)
        lower = int(math.floor(position))
        fraction = position - lower
        upper = min(lower + 1, len(depths) - 1)
        return depths[lower] * (1.0 - fraction) + depths[upper] * fraction
    return {
        "samples": len(depths),
        "min": depths[0],
        "max": depths[-1],
        "q02": quantile(0.02),
        "q50": quantile(0.50),
        "q98": quantile(0.98),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--control-id", required=True)
    parser.add_argument("--object-seed", type=int, default=OBJECT_SEED)
    parser.add_argument("--texture-seed", type=int, default=TEXTURE_SEED)
    args = parser.parse_args()
    root = args.root.resolve()
    if root.exists():
        parser.error(f"refusing to overwrite an existing control root: {root}")
    root.mkdir(parents=True)
    vertices, triangles, normals, offsets = _stretched_hull(args.object_seed)
    field = renderer.BandlimitedField(args.texture_seed, waves=48,
                                      frequency_range=(8.0, 20.0))
    second = renderer.BandlimitedField(args.texture_seed + 7919, waves=48,
                                       frequency_range=(8.0, 20.0))
    path = w18._camera_path(RIG, DISTANCE)
    centers = [eye for eye, _ in path]
    frames: list[str] = []
    rotations: list[list[list[float]]] = []
    images = root / "input" / "images"
    images.mkdir(parents=True)
    for index, (eye, rotation) in enumerate(path):
        image = renderer.render_hull_view(
            vertices, normals, offsets, field, second, eye,
            WIDTH, HEIGHT, FOCAL)
        name = f"view-{index + 1:03d}.png"
        Image.fromarray(image).save(images / name)
        frames.append(name)
        rotations.append([[float(rotation[j, i]) for j in range(3)]
                          for i in range(3)])
    _write_json(root / "input" / "frames.json", frames)
    _write_json(root / "input" / "align.json", {
        "schema": "arcmesh-w30-depth-extent-align-v1",
        "control_id": args.control_id,
        "units": "millimetres; inference root contains no poses, focal or truth",
    })

    truth_vertices, truth_triangles, truth_info = w18._truth_for_mode(
        vertices, triangles, support_plane_y=None,
        truth_mode="measured_surface", cameras=np.asarray(centers))
    observation = w18.measure_observation(
        truth_vertices, truth_triangles, np.asarray(centers))
    if observation["strict_full_surface_fraction"] < 0.90:
        raise RuntimeError(
            "depth-extent control does not meet the 0.90 measured-surface "
            f"observation floor: {observation['strict_full_surface_fraction']:.4f}")
    evaluation = root / "evaluation"
    evaluation.mkdir(parents=True)
    reference = {
        "schema": "arcmesh-control-reference-frame-v1",
        "selected_frames": frames,
        "reference_focal_px": FOCAL,
        "reference_principal_point_px": [WIDTH / 2.0, HEIGHT / 2.0],
        "camera_centers_mm": [[float(value) for value in eye] for eye in centers],
        "camera_rotation_camera_to_world": rotations,
        "units": "millimetres",
        "note": "evaluation-only; neither inference arm reads this file",
    }
    _write_json(evaluation / "reference-cameras.json", reference)
    renderer.write_ply(evaluation / "truth.ply", truth_vertices, truth_triangles)
    extent = _truth_depth_extent(truth_vertices, reference)
    definition = {
        "schema": SCHEMA,
        "kind": KIND,
        "control_id": args.control_id,
        "control_role": "legitimate near/far depth-extent positive",
        "expected": "positive",
        "group": "w30-eval",
        "suite_id": "w30-robust-range-v1",
        "generator": "tools/w30_depth_extent_control.py",
        "generator_sha256": sha256_file(Path(__file__).resolve()),
        "renderer": "tools/synthetic_cpu_fixture.py",
        "renderer_sha256": sha256_file(TOOLS / "synthetic_cpu_fixture.py"),
        "w18_helper": {
            "path": "tools/full_surface_control.py",
            "sha256": sha256_file(TOOLS / "full_surface_control.py"),
            "usage": "read-only hull, rig, truth-mode, sampling and PLY helpers",
        },
        "profile": {"path": str(args.profile.resolve()),
                    "sha256": sha256_file(args.profile.resolve())},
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
            "truth_mode": "measured_surface",
        },
        "rig": {
            "name": RIG,
            "views": w18._rig_views(RIG),
            "views_count": VIEWS,
            "distance_mm": DISTANCE,
            "width": WIDTH,
            "height": HEIGHT,
        },
        "object": {
            "object_seed": args.object_seed,
            "texture_seed": args.texture_seed,
            "radius_mm": RADIUS,
            "depth_stretch": DEPTH_STRETCH,
            "stretch_axis": [0.0, 0.0, 1.0],
            "physical_interpretation": "convex hull stretched along one "
                                        "horizontal axis; the near and far ends "
                                        "are genuine supported surface",
        },
        "focal_px": FOCAL,
        "observation": observation,
        "range_expectation": {
            "mode": "extent",
            "truth_depth_extent": extent,
            "note": "evaluation-only measurement of the genuine near/far extent; "
                    "inference never reads it",
        },
        "preregistered_expectation": {
            "measured_surface_observation_min": 0.90,
            "expected": "positive",
        },
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "note": "Synthetic legitimate depth-extent control; no real/release claim.",
    }
    definition = _seal(definition, "control_sha256")
    _write_json(root / "control.json", definition)
    print(json.dumps({"decision": "generated", "root": str(root),
                      "control_sha256": definition["control_sha256"],
                      "truth_depth_extent": extent,
                      "observation": observation}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
