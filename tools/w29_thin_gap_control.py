#!/usr/bin/env python3
"""Generate a sealed thin-gap / small-part control for W29.

The object is two disjoint spheres separated by a frozen 6 mm air gap: a
75 mm-radius main body and an 18 mm-radius small part.  A reconstruction that
does not erase supported small structures must keep both components, and one
that does not invent geometry must leave the gap empty.  The control is a
positive for the camera/dense pipeline and a negative for the two failure
modes this milestone addresses.

Only images, frames.json and align.json are written to the inference root.
The truth mesh and reference cameras live under evaluation/ and are never read
by inference.  The generator is deterministic, seals its own content and
refuses to overwrite an existing root.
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
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import synthetic_cpu_fixture as renderer  # noqa: E402
from artifact_identity import canonical_json, sha256_file, tree_digest  # noqa: E402

SCHEMA = "arcmesh-measured-like-control-v1"
WIDTH = 512
HEIGHT = 512
FOCAL = 480.0
DISTANCE = 330.0
MAIN_RADIUS = 75.0
SMALL_RADIUS = 18.0
GAP_MM = 6.0
MAIN_CENTER = np.array([0.0, 0.0, 0.0])
SMALL_CENTER = np.array([0.0, MAIN_RADIUS + SMALL_RADIUS + GAP_MM, 0.0])
TARGET = np.array([0.0, 42.0, 0.0])
VIEWS = 32
OBJECT_SEED = 20271114
TEXTURE_SEED = 20501114


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")


def _seal(document: dict[str, Any], field: str) -> dict[str, Any]:
    document[field] = hashlib.sha256(
        canonical_json({key: value for key, value in document.items()
                        if key != field}).encode("utf-8")).hexdigest()
    return document


def _views() -> list[dict[str, float]]:
    # Three elevation rings: the gap is visible from the equator, and the
    # small part is seen from above as well.
    rings = [(0.0, 16, 0.0), (50.0, 8, 11.25), (-45.0, 8, 0.0)]
    views = []
    for elevation, count, offset in rings:
        for index in range(count):
            views.append({"elevation_deg": elevation,
                          "azimuth_deg": 360.0 * index / count + offset})
    return views


def _path() -> list[tuple[np.ndarray, np.ndarray]]:
    path = []
    for view in _views():
        elevation = math.radians(float(view["elevation_deg"]))
        azimuth = math.radians(float(view["azimuth_deg"]))
        eye = TARGET + np.array([
            DISTANCE * math.cos(elevation) * math.cos(azimuth),
            DISTANCE * math.sin(elevation),
            DISTANCE * math.cos(elevation) * math.sin(azimuth),
        ])
        rotation, _ = renderer.look_at(eye, TARGET)
        path.append((eye, rotation))
    return path


def _sphere_hit(eye: np.ndarray, directions: np.ndarray, center: np.ndarray,
                radius: float) -> np.ndarray:
    oc = eye - center
    a = np.sum(directions * directions, axis=-1)
    b = 2.0 * (directions @ oc)
    c = float(oc @ oc) - radius * radius
    disc = b * b - 4.0 * a * c
    hit = disc > 0.0
    sqrt_disc = np.sqrt(np.maximum(disc, 0.0))
    near = (-b - sqrt_disc) / (2.0 * a)
    far = (-b + sqrt_disc) / (2.0 * a)
    t = np.where(near > 0.0, near, far)
    return np.where(hit & (t > 0.0), t, np.inf)


def _render(eye: np.ndarray, rotation: np.ndarray, field: renderer.BandlimitedField,
            second: renderer.BandlimitedField, supersample: int = 2) -> np.ndarray:
    big_w, big_h = WIDTH * supersample, HEIGHT * supersample
    fx = fy = FOCAL * supersample
    cx, cy = big_w / 2.0, big_h / 2.0
    xs, ys = np.meshgrid(np.arange(big_w) + 0.5, np.arange(big_h) + 0.5)
    dx = (xs - cx) / fx
    dy = (ys - cy) / fy
    directions_camera = np.stack([dx, dy, np.ones_like(dx)], axis=-1)
    directions_world = directions_camera @ rotation
    main_t = _sphere_hit(eye, directions_world, MAIN_CENTER, MAIN_RADIUS)
    small_t = _sphere_hit(eye, directions_world, SMALL_CENTER, SMALL_RADIUS)
    use_main = main_t <= small_t
    t = np.where(use_main, main_t, small_t)
    hit = np.isfinite(t)
    points = np.where(hit[..., None], eye + directions_world * t[..., None], 0.0)
    centers = np.where(use_main[..., None], MAIN_CENTER, SMALL_CENTER)
    radii = np.where(use_main, MAIN_RADIUS, SMALL_RADIUS)
    normal = (points - centers) / radii[..., None]
    normalized = points / 75.0
    value = field(normalized)
    value2 = second(normalized)
    base = np.where(value > 0.0, 0.88, 0.12)
    base = np.where(np.abs(value) < 0.08, 0.50, base)
    color = np.stack([
        base * (1.00 + 0.08 * np.sign(value2)),
        base * (0.92 + 0.06 * np.sign(value)),
        base * (0.84 - 0.06 * np.sign(value2)),
    ], axis=-1)
    light = np.array([0.30, 0.80, 0.52])
    light /= np.linalg.norm(light)
    shade = 0.55 + 0.45 * np.maximum(0.0, normal @ light)
    color *= shade[..., None]
    color[~hit] = 0.0
    if supersample > 1:
        color = color.reshape(HEIGHT, supersample, WIDTH, supersample, 3).mean(axis=(1, 3))
    return np.clip(np.rint(color * 255.0), 0, 255).astype(np.uint8)


def _sphere_truth(radius: float, center: np.ndarray, rings: int, segments: int):
    vertices, triangles = renderer.sphere_mesh(radius, rings, segments)
    return vertices + center[None, :], triangles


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
    field = renderer.BandlimitedField(args.texture_seed, waves=48,
                                      frequency_range=(8.0, 20.0))
    second = renderer.BandlimitedField(args.texture_seed + 104729, waves=48,
                                       frequency_range=(8.0, 20.0))
    images = root / "input" / "images"
    images.mkdir(parents=True)
    frames: list[str] = []
    rotations: list[list[list[float]]] = []
    centers: list[list[float]] = []
    for index, (eye, rotation) in enumerate(_path()):
        image = _render(eye, rotation, field, second)
        name = f"view-{index + 1:03d}.png"
        Image.fromarray(image).save(images / name)
        frames.append(name)
        centers.append([float(value) for value in eye])
        rotations.append([[float(rotation[j, i]) for j in range(3)]
                          for i in range(3)])
    _write_json(root / "input" / "frames.json", frames)
    _write_json(root / "input" / "align.json", {
        "schema": "arcmesh-w29-thin-gap-align-v1",
        "control_id": args.control_id,
        "units": "millimetres; inference root contains no poses, focal or truth",
    })

    main_v, main_t = _sphere_truth(MAIN_RADIUS, MAIN_CENTER, 48, 96)
    small_v, small_t = _sphere_truth(SMALL_RADIUS, SMALL_CENTER, 32, 64)
    truth_v = np.vstack([main_v, small_v])
    truth_t = np.vstack([main_t, small_t + len(main_v)])
    evaluation = root / "evaluation"
    evaluation.mkdir(parents=True)
    reference = {
        "schema": "arcmesh-control-reference-frame-v1",
        "selected_frames": frames,
        "reference_focal_px": FOCAL,
        "reference_principal_point_px": [WIDTH / 2.0, HEIGHT / 2.0],
        "camera_centers_mm": centers,
        "camera_rotation_camera_to_world": rotations,
        "units": "millimetres",
        "note": "evaluation-only; the inference stage never reads this file",
    }
    _write_json(evaluation / "reference-cameras.json", reference)
    renderer.write_ply(evaluation / "truth.ply", truth_v, truth_t)

    definition = {
        "schema": SCHEMA,
        "kind": "synthetic_thin_gap_small_part_control",
        "control_id": args.control_id,
        "control_role": "thin-gap/small-part negative",
        "expected": "positive",
        "group": "w29-eval",
        "suite_id": "w29-topology-support-v1",
        "generator": "tools/w29_thin_gap_control.py",
        "generator_sha256": sha256_file(Path(__file__).resolve()),
        "renderer": "tools/synthetic_cpu_fixture.py",
        "renderer_sha256": sha256_file(TOOLS / "synthetic_cpu_fixture.py"),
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
        },
        "rig": {
            "name": "thin-gap-3ring-24",
            "views": _views(),
            "distance_mm": DISTANCE,
            "width": WIDTH,
            "height": HEIGHT,
            "views_count": VIEWS,
        },
        "object": {
            "object_seed": args.object_seed,
            "texture_seed": args.texture_seed,
            "main_radius_mm": MAIN_RADIUS,
            "small_radius_mm": SMALL_RADIUS,
            "gap_mm": GAP_MM,
            "main_center_mm": MAIN_CENTER.tolist(),
            "small_center_mm": SMALL_CENTER.tolist(),
        },
        "focal_px": FOCAL,
        "preregistered_expectation": {
            "components_min": 2,
            "small_component_area_fraction_min": 0.01,
            "gap_vertices_max": 0,
            "note": "the small part must survive support-aware cleanup and the "
                    "6 mm air gap must remain empty",
        },
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "note": "Synthetic thin-gap/small-part control; no real/release claim.",
    }
    definition = _seal(definition, "control_sha256")
    _write_json(root / "control.json", definition)
    print(json.dumps({"root": str(root), "control_sha256":
                      definition["control_sha256"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
