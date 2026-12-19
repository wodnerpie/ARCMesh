#!/usr/bin/env python3
"""Deterministic measured-like RGB controls for the CPU camera-initialisation audit.

The controls are *synthetic*, never held-out or real-capture data.  They are
built to exercise the same coupled mechanisms as a texture-rich, mixed-elevation
small-object capture:

* a rigid asymmetric convex hull with a world-fixed bandlimited albedo field;
* either a rich textured support plane or no support;
* a 24-view wide orbit with a small deterministic elevation variation, or the
  ordinary accepted 160-degree single-elevation nonregression arc;
* true intrinsics are recorded only under ``evaluation/`` and are never given
  to COLMAP; the inference root contains only images, frames and align config.

Each pair in a suite keeps the same camera geometry and hull and changes only
the texture/support condition, so an observed difference is attributable to the
coupled texture/support factor rather than to a different rig.

The generator writes one sealed control manifest per control and a sealed suite
manifest.  It never runs COLMAP, reads truth/reference from an inference stage,
or modifies an existing root.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import synthetic_cpu_fixture as renderer  # noqa: E402
from artifact_identity import canonical_json, sha256_file, tree_digest  # noqa: E402

SCHEMA_CONTROL = "arcmesh-measured-like-control-v1"
SCHEMA_SUITE = "arcmesh-measured-like-suite-v1"
WIDTH = 512
HEIGHT = 512
VIEWS = 24
DEFAULT_FOCAL_FACTOR = 1.2

# The evaluation seed set is declared here before any evaluation control is
# generated.  Development seeds were used only to audit the mechanism.  Pair
# members share the same geometry seed by construction.
SEED_SETS: dict[str, dict[str, Any]] = {
    "development": {
        "suite_id": "rgb-init-staged-dev-v1",
        "measured": 20261226,
        "ordinary": 20261217,
    },
    "evaluation": {
        "suite_id": "rgb-init-staged-eval-v1",
        "measured": 20270104,
        "ordinary": 20270105,
    },
}


class PeriodicField:
    """A smooth repetition field; used for the genuinely ambiguous negative."""

    def __init__(self, frequency: float = 4.0, phase: float = 0.0) -> None:
        self.frequency = float(frequency)
        self.phase = float(phase)

    def __call__(self, points: np.ndarray) -> np.ndarray:
        return (
            np.sin(2.0 * math.pi * self.frequency * points[..., 0] + self.phase)
            * np.sin(2.0 * math.pi * self.frequency * points[..., 1])
            * np.sin(2.0 * math.pi * self.frequency * points[..., 2])
        )


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")


def _seal(document: dict[str, Any], field: str) -> dict[str, Any]:
    document[field] = hashlib.sha256(
        canonical_json({key: value for key, value in document.items()
                        if key != field}).encode("utf-8")).hexdigest()
    return document


def _field(texture: str, seed: int) -> tuple[Callable, Callable]:
    if texture == "rich":
        return (renderer.BandlimitedField(seed),
                renderer.BandlimitedField(seed + 7919))
    if texture == "smooth":
        return (renderer.BandlimitedField(seed, waves=6,
                                          frequency_range=(0.5, 1.5)),
                renderer.BandlimitedField(seed + 7919, waves=6,
                                         frequency_range=(0.5, 1.5)))
    if texture == "periodic":
        return PeriodicField(4.0), PeriodicField(4.0, phase=0.7)
    raise ValueError(f"unknown texture {texture!r}")


def _support_field(kind: str, seed: int) -> tuple[Callable, bool]:
    if kind == "rich":
        return renderer.BandlimitedField(seed + 12345, waves=24,
                                         frequency_range=(2.0, 6.0)), False
    if kind == "smooth":
        return renderer.BandlimitedField(seed + 54321, waves=8,
                                         frequency_range=(0.35, 1.0)), True
    if kind == "periodic":
        return PeriodicField(1.0 / 16.0, phase=0.3), False
    raise ValueError(f"unknown support {kind!r}")


def _render_plane(eye: np.ndarray, rotation: np.ndarray, plane_y: float,
                  field: Callable, width: int, height: int, focal: float,
                  smooth: bool, scale: float) -> np.ndarray:
    xs, ys = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    dx = (xs - width / 2.0) / focal
    dy = (ys - height / 2.0) / focal
    directions_camera = np.stack([dx, dy, np.ones_like(dx)], axis=-1)
    directions_world = directions_camera @ rotation
    denom = directions_world[..., 1]
    t = np.where(np.abs(denom) > 1e-12,
                 (plane_y - eye[1]) / denom, -1.0)
    hit = (t > 0.0) & (denom < -1e-9)
    points = eye[None, None, :] + t[..., None] * directions_world
    value = field(points / scale)
    if smooth:
        base = 0.55 + 0.06 * value
    else:
        base = np.where(value > 0.0, 0.80, 0.22)
        base = np.where(np.abs(value) < 0.10, 0.50, base)
    color = np.stack([base * 0.92, base * 0.86, base * 0.78], axis=-1)
    color[~hit] = 0.0
    return np.clip(np.rint(color * 255.0), 0, 255).astype(np.uint8)


def _camera_path(geometry: dict[str, Any]) -> list[tuple[np.ndarray, np.ndarray]]:
    views = int(geometry["views"])
    elevations = [float(value) for value in geometry["elevations_deg"]]
    arc = math.radians(float(geometry["arc_degrees"]))
    distance = float(geometry["distance_mm"])
    jitter = float(geometry.get("elevation_jitter_deg", 0.0))
    per_ring = math.ceil(views / len(elevations))
    path = []
    for index in range(views):
        ring = index % len(elevations)
        local = index // len(elevations)
        azimuth = -0.5 * arc + arc * local / max(1, per_ring - 1)
        elevation = math.radians(
            elevations[ring] + jitter * math.sin(
                2.0 * math.pi * 2.0 * index / max(1, views)))
        eye = np.array([
            distance * math.cos(elevation) * math.cos(azimuth),
            distance * math.sin(elevation),
            distance * math.cos(elevation) * math.sin(azimuth),
        ])
        rotation, _ = renderer.look_at(eye, np.zeros(3))
        path.append((eye, rotation))
    return path


def _camera_identity(path: list[tuple[np.ndarray, np.ndarray]]) -> str:
    rows = [[[float(value) for value in eye],
             [[float(rotation[j, i]) for j in range(3)] for i in range(3)]]
            for eye, rotation in path]
    return hashlib.sha256(canonical_json(rows).encode("utf-8")).hexdigest()


def _control_specs(seed_set: str) -> list[dict[str, Any]]:
    seeds = SEED_SETS[seed_set]
    measured_geometry = {
        "views": VIEWS, "arc_degrees": 360.0, "elevations_deg": [10.0],
        "elevation_jitter_deg": 5.0, "distance_mm": 330.0,
        "radius_mm": 75.0, "hull_points": 18,
        "yscale": 1.0, "xzscale": 1.0,
    }
    ordinary_geometry = {
        "views": VIEWS, "arc_degrees": 160.0, "elevations_deg": [0.0],
        "elevation_jitter_deg": 0.0, "distance_mm": 300.0,
        "radius_mm": 75.0, "hull_points": 18,
        "yscale": 1.0, "xzscale": 1.0,
    }
    measured_focal = 420.0
    ordinary_focal = 0.68 * 0.5 * min(WIDTH, HEIGHT) * math.sqrt(4.0 ** 2 - 1.0)
    return [
        {"control_id": "measured-clear", "group": "measured", "expected": "positive",
         "geometry": dict(measured_geometry, seed=seeds["measured"]),
         "texture": "rich", "support": "none", "focal_px": measured_focal},
        {"control_id": "measured-ambiguous", "group": "measured",
         "expected": "negative",
         "geometry": dict(measured_geometry, seed=seeds["measured"]),
         "texture": "periodic", "support": "smooth", "focal_px": measured_focal},
        {"control_id": "ordinary-rich", "group": "ordinary", "expected": "positive",
         "geometry": dict(ordinary_geometry, seed=seeds["ordinary"]),
         "texture": "rich", "support": "none", "focal_px": ordinary_focal},
    ]


def _scaled_hull(geometry: dict[str, Any]) -> tuple[np.ndarray, np.ndarray,
                                                    np.ndarray, np.ndarray]:
    vertices, triangles, _, _ = renderer.random_hull(
        int(geometry["seed"]), float(geometry["radius_mm"]),
        int(geometry.get("hull_points", 18)))
    vertices = vertices.copy()
    vertices[:, 0] *= float(geometry.get("xzscale", 1.0))
    vertices[:, 1] *= float(geometry.get("yscale", 1.0))
    vertices[:, 2] *= float(geometry.get("xzscale", 1.0))
    normals = np.zeros((len(triangles), 3), dtype=np.float64)
    offsets = np.zeros(len(triangles), dtype=np.float64)
    for index, tri in enumerate(triangles):
        normal = np.cross(vertices[tri[1]] - vertices[tri[0]],
                          vertices[tri[2]] - vertices[tri[0]])
        normal /= np.linalg.norm(normal)
        centroid = (vertices[tri[0]] + vertices[tri[1]] + vertices[tri[2]]) / 3.0
        if float(np.dot(normal, centroid)) < 0.0:
            normal = -normal
            triangles[index] = (tri[0], tri[2], tri[1])
        normals[index] = normal
        offsets[index] = float(np.dot(normal, vertices[tri[0]]))
    return vertices, triangles, normals, offsets


def generate_control(out: Path, control: dict[str, Any], *,
                     profile: Path, seed_set: str) -> dict[str, Any]:
    out = out.resolve()
    if out.exists():
        raise RuntimeError(f"control root exists: {out}")
    geometry = control["geometry"]
    vertices, triangles, normals, offsets = _scaled_hull(geometry)
    field, second = _field(control["texture"], int(geometry["seed"]))
    if control["support"] == "none":
        support_field, support_smooth = None, False
    else:
        support_field, support_smooth = _support_field(
            control["support"], int(geometry["seed"]))
    plane_y = float(vertices[:, 1].min()) - 1.0
    scale = float(geometry["radius_mm"])
    path = _camera_path(geometry)
    camera_identity = _camera_identity(path)
    input_root = out / "input"
    images = input_root / "images"
    images.mkdir(parents=True)
    frames: list[str] = []
    centers: list[list[float]] = []
    rotations: list[list[list[float]]] = []
    for index, (eye, rotation) in enumerate(path):
        image = renderer.render_hull_view(
            vertices, normals, offsets, field, second, eye,
            WIDTH, HEIGHT, float(control["focal_px"]))
        if control["support"] != "none":
            plane = _render_plane(
                eye, rotation, plane_y, support_field, WIDTH, HEIGHT,
                float(control["focal_px"]), support_smooth, scale)
            mask = image.sum(axis=2) > 0
            image = image.copy()
            image[~mask] = plane[~mask]
        name = f"view-{index + 1:03d}.png"
        Image.fromarray(image).save(images / name)
        frames.append(name)
        centers.append([float(value) for value in eye])
        rotations.append([[float(rotation[j, i]) for j in range(3)]
                          for i in range(3)])
    _write_json(input_root / "frames.json", frames)
    _write_json(input_root / "align.json", {
        "schema": "arcmesh-measured-like-control-align-v1",
        "control_id": control["control_id"],
        "units": "millimetres; inference root contains no poses or truth",
    })
    evaluation = out / "evaluation"
    reference = {
        "schema": "arcmesh-control-reference-frame-v1",
        "selected_frames": frames,
        "reference_focal_px": float(control["focal_px"]),
        "reference_principal_point_px": [WIDTH / 2.0, HEIGHT / 2.0],
        "camera_centers_mm": centers,
        "camera_rotation_camera_to_world": rotations,
        "units": "millimetres",
        "note": "evaluation-only; the inference stage never reads this file",
    }
    _write_json(evaluation / "reference-cameras.json", reference)
    renderer.write_ply(evaluation / "truth.ply", vertices, triangles)
    definition = {
        "schema": SCHEMA_CONTROL,
        "kind": "synthetic_measured_like_control",
        "suite_id": SEED_SETS[seed_set]["suite_id"],
        "seed_set": seed_set,
        "control_id": control["control_id"],
        "group": control["group"],
        "expected": control["expected"],
        "generator": "tools/measured_like_control.py",
        "generator_sha256": sha256_file(Path(__file__).resolve()),
        "renderer": "tools/synthetic_cpu_fixture.py",
        "renderer_sha256": sha256_file(TOOLS / "synthetic_cpu_fixture.py"),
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
        },
        "geometry": geometry,
        "texture": control["texture"],
        "support": control["support"],
        "focal_px": float(control["focal_px"]),
        "default_focal_px": DEFAULT_FOCAL_FACTOR * max(WIDTH, HEIGHT),
        "camera_identity_sha256": camera_identity,
        "units": "millimetres",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "note": "Synthetic measured-like control; not a real, held-out or release claim.",
    }
    definition = _seal(definition, "control_sha256")
    _write_json(out / "control.json", definition)
    return definition


def generate_suite(root: Path, *, seed_set: str, profile: Path) -> dict[str, Any]:
    root = root.resolve()
    if root.exists():
        raise RuntimeError(f"suite root exists: {root}")
    if seed_set not in SEED_SETS:
        raise ValueError(f"seed set must be one of {sorted(SEED_SETS)}")
    profile = profile.resolve()
    root.mkdir(parents=True)
    controls = []
    by_group: dict[str, dict[str, Any]] = {}
    for control in _control_specs(seed_set):
        directory = root / control["control_id"]
        manifest = generate_control(directory, control, profile=profile,
                                    seed_set=seed_set)
        controls.append({
            "control_id": control["control_id"],
            "group": control["group"],
            "expected": control["expected"],
            "path": str(directory),
            "control_sha256": manifest["control_sha256"],
            "input_tree_sha256": manifest["input"]["tree_sha256"],
            "reference_sha256": manifest["evaluation"]["reference_sha256"],
            "truth_sha256": manifest["evaluation"]["truth_sha256"],
            "camera_identity_sha256": manifest["camera_identity_sha256"],
        })
        by_group.setdefault(control["group"], {})[control["expected"]] = \
            manifest["camera_identity_sha256"]
    for group, members in by_group.items():
        if len(set(members.values())) != 1:
            raise RuntimeError(
                f"group {group!r} pair does not share one camera geometry: {members}")
    suite = {
        "schema": SCHEMA_SUITE,
        "suite_id": SEED_SETS[seed_set]["suite_id"],
        "seed_set": seed_set,
        "seeds": SEED_SETS[seed_set],
        "generator": "tools/measured_like_control.py",
        "generator_sha256": sha256_file(Path(__file__).resolve()),
        "renderer_sha256": sha256_file(TOOLS / "synthetic_cpu_fixture.py"),
        "profile": {"path": str(profile), "sha256": sha256_file(profile)},
        "width": WIDTH,
        "height": HEIGHT,
        "views": VIEWS,
        "default_focal_px": DEFAULT_FOCAL_FACTOR * max(WIDTH, HEIGHT),
        "controls": controls,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "note": "Synthetic measured-like control suite; not a real or held-out claim.",
    }
    suite = _seal(suite, "suite_sha256")
    _write_json(root / "suite.json", suite)
    _write_json(root / "seeds.json", SEED_SETS[seed_set])
    return suite


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    generate = sub.add_parser("generate", help="generate one seeded control suite")
    generate.add_argument("--root", type=Path, required=True)
    generate.add_argument("--seed-set", choices=tuple(SEED_SETS), required=True)
    generate.add_argument("--profile", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        suite = generate_suite(args.root, seed_set=args.seed_set,
                               profile=args.profile)
    except Exception as error:  # noqa: BLE001
        print(json.dumps({"decision": "refuse", "reason": str(error)},
                         indent=2, sort_keys=True))
        return 2
    print(json.dumps({"decision": "generated", "root": str(args.root.resolve()),
                      "suite_id": suite["suite_id"],
                      "suite_sha256": suite["suite_sha256"],
                      "controls": [item["control_id"] for item in suite["controls"]]},
                     indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
