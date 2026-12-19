#!/usr/bin/env python3
"""Generate one fresh W23 low-baseline-but-legitimate synthetic positive.

The camera path is a short arc around a textured closed hull.  The arc is small
enough that the model's best-pair baseline/depth ratio sits just above the
already-frozen 0.02 per-pair floor, so it exercises the model-level baseline
admission near its boundary without being a pure-rotation negative.  Images and
the ordered frame list are the only inference inputs.  Reference cameras and
truth are written separately under evaluation/ and are never read by align.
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
from artifact_identity import canonical_json, sha256_file  # noqa: E402

SCHEMA = "arcmesh-w23-low-baseline-control-v1"
WIDTH = 512
HEIGHT = 512
FOCAL = 480.0
DISTANCE_MM = 330.0
RADIUS_MM = 75.0
VIEWS = 24
ARC_DEGREES = 2.0


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")


def _seal(document: dict[str, Any]) -> dict[str, Any]:
    body = {key: value for key, value in document.items() if key != "control_sha256"}
    document["control_sha256"] = hashlib.sha256(
        canonical_json(body).encode("utf-8")).hexdigest()
    return document


def _rotations(rotation) -> list[list[float]]:
    return [[float(rotation[j, i]) for j in range(3)] for i in range(3)]


def generate(root: Path, profile: Path, control_id: str, object_seed: int,
             texture_seed: int, arc_degrees: float = ARC_DEGREES) -> dict[str, Any]:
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
    views: list[dict[str, float]] = []
    for index in range(VIEWS):
        fraction = (float(index) / float(VIEWS - 1)) if VIEWS > 1 else 0.5
        azimuth = math.radians((fraction - 0.5) * arc_degrees)
        eye = np.array([
            DISTANCE_MM * math.cos(azimuth),
            0.0,
            DISTANCE_MM * math.sin(azimuth),
        ])
        rotation, _ = renderer.look_at(eye, np.zeros(3))
        image = renderer.render_hull_view(vertices, normals, offsets, field, second,
                                          eye, WIDTH, HEIGHT, FOCAL)
        name = f"view-{index + 1:03d}.png"
        Image.fromarray(image).save(images / name)
        frames.append(name)
        centers.append([float(value) for value in eye])
        rotations.append(_rotations(rotation))
        views.append({"azimuth_deg": float((fraction - 0.5) * arc_degrees),
                      "elevation_deg": 0.0})
    _write_json(root / "input" / "frames.json", frames)
    _write_json(root / "input" / "align.json", {
        "schema": "arcmesh-w23-align-v1",
        "control_id": control_id,
        "note": "low-baseline legitimate positive; no poses or truth are supplied to inference",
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
        "note": "evaluation-only; short-arc legitimate positive",
    })
    renderer.write_ply(evaluation / "truth.ply", vertices, triangles)
    analytic_ratio = 2.0 * math.sin(math.radians(arc_degrees) / 2.0)
    document: dict[str, Any] = {
        "schema": SCHEMA,
        "kind": "low_baseline_legitimate_positive",
        "control_id": control_id,
        "control_role": "low_baseline_positive_near_frozen_floor",
        "expected": "positive",
        "rig": f"arc-{VIEWS}x{arc_degrees:g}deg",
        "arc_degrees": arc_degrees,
        "input": {"images": "images", "frames": "frames.json",
                  "root": str(root / "input")},
        "evaluation": {
            "root": str(evaluation),
            "reference": str(evaluation / "reference-cameras.json"),
            "reference_sha256": sha256_file(evaluation / "reference-cameras.json"),
            "truth": str(evaluation / "truth.ply"),
            "truth_sha256": sha256_file(evaluation / "truth.ply"),
            "truth_mode": "full_closed",
        },
        "width": WIDTH,
        "height": HEIGHT,
        "focal_px": FOCAL,
        "distance_mm": DISTANCE_MM,
        "radius_mm": RADIUS_MM,
        "views": VIEWS,
        "views_definition": views,
        "object": {"seed": object_seed, "texture_seed": texture_seed,
                   "radius_mm": RADIUS_MM, "hull_points": 18,
                   "texture_mode": "fine"},
        "analytic_best_pair_baseline_ratio": analytic_ratio,
        "note": ("Synthetic low-baseline positive near the frozen 0.02 per-pair floor; "
                 "not a real, held-out or release claim."),
        "profile": {"path": str(profile.resolve()), "sha256": sha256_file(profile)},
        "renderer": "tools/synthetic_cpu_fixture.py",
        "renderer_sha256": sha256_file(TOOLS / "synthetic_cpu_fixture.py"),
        "helper": "tools/full_surface_control.py",
        "helper_sha256": sha256_file(TOOLS / "full_surface_control.py"),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    return _seal(document)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--control-id", required=True)
    parser.add_argument("--object-seed", type=int, required=True)
    parser.add_argument("--texture-seed", type=int, required=True)
    parser.add_argument("--arc-degrees", type=float, default=ARC_DEGREES)
    args = parser.parse_args(argv)
    try:
        document = generate(args.root, args.profile, args.control_id,
                            args.object_seed, args.texture_seed, args.arc_degrees)
        _write_json(args.root.resolve() / "control.json", document)
    except Exception as error:  # noqa: BLE001
        print(json.dumps({"decision": "refuse", "reason": str(error)},
                         indent=2, sort_keys=True))
        return 2
    print(json.dumps({
        "decision": "generated",
        "root": str(args.root.resolve()),
        "control_sha256": document["control_sha256"],
        "analytic_best_pair_baseline_ratio":
            document["analytic_best_pair_baseline_ratio"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
