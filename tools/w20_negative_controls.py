#!/usr/bin/env python3
"""Generate fresh W20 wide-orbit negative controls.

Two deterministic negatives are produced with the same renderer as the W19
closed-surface positive:

  planar-no-baseline
      A textured plane viewed from one fixed camera centre under pure rotation.
      Every pair is explained by a homography; there is no triangulable
      baseline, so a mapper must not publish a 64/64 metric model.

  ordinary-sparse
      A textured closed hull on three elevation rings with 45-degree azimuth
      spacing.  Adjacent views share little surface, so the capture is an
      ordinary insufficient-overlap negative rather than a hidden positive.

Only images and the ordered frame list are written to the inference root.  The
evaluation reference/truth are written separately and are never read by the
align worker.  No profile/tool/threshold is changed here.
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

SCHEMA = "arcmesh-w20-negative-control-v1"
WIDTH = 512
HEIGHT = 512
FOCAL = 480.0
DISTANCE = 330.0
RADIUS = 75.0
VIEWS = 24
PLANAR_VIEWS = 24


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


def _planar(root: Path, profile: Path, spec: dict[str, Any]) -> dict[str, Any]:
    field = renderer.BandlimitedField(int(spec["texture_seed"]), waves=48,
                                      frequency_range=(8.0, 20.0))
    eye = np.array([0.0, 300.0, 0.0])
    images = root / "input" / "images"
    images.mkdir(parents=True)
    frames = []
    centers = []
    rotations = []
    for index in range(PLANAR_VIEWS):
        angle = 2.0 * math.pi * index / PLANAR_VIEWS
        target = np.array([90.0 * math.cos(angle), 0.0, 90.0 * math.sin(angle)])
        rotation, _ = renderer.look_at(eye, target)
        image = hull._render_plane(eye, rotation, 0.0, field, WIDTH, HEIGHT,
                                   FOCAL, scale=90.0)
        name = f"view-{index + 1:03d}.png"
        Image.fromarray(image).save(images / name)
        frames.append(name)
        centers.append(eye.tolist())
        rotations.append(_rotations(rotation))
    _write_json(root / "input" / "frames.json", frames)
    _write_json(root / "input" / "align.json", {
        "schema": "arcmesh-w20-align-v1",
        "control_id": spec["control_id"],
        "note": "planar pure-rotation negative; no triangulable baseline",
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
        "note": "evaluation-only; pure-rotation negative",
    })
    return {
        "schema": SCHEMA,
        "kind": "planar_no_baseline_negative",
        "control_id": spec["control_id"],
        "expected": "negative",
        "rig": "planar-pure-rotation-24",
        "input": {"images": "images", "frames": "frames.json"},
        "width": WIDTH,
        "height": HEIGHT,
        "focal_px": FOCAL,
        "profile": {"path": str(profile.resolve()), "sha256": sha256_file(profile)},
        "note": "A correct mapper must refuse or abstain; no metric model is valid.",
    }


def _ordinary(root: Path, profile: Path, spec: dict[str, Any]) -> dict[str, Any]:
    object_seed = int(spec["object_seed"])
    texture_seed = int(spec.get("texture_seed", object_seed + 104729))
    vertices, triangles, normals, offsets = hull._hull(object_seed, RADIUS)
    field = renderer.BandlimitedField(texture_seed, waves=48,
                                      frequency_range=(8.0, 20.0))
    second = renderer.BandlimitedField(texture_seed + 7919, waves=48,
                                       frequency_range=(8.0, 20.0))
    elevations = (-40.0, 0.0, 40.0)
    azimuths = (0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0)
    images = root / "input" / "images"
    images.mkdir(parents=True)
    frames = []
    centers = []
    rotations = []
    for elevation in elevations:
        for azimuth_deg in azimuths:
            elevation_rad = math.radians(elevation)
            azimuth_rad = math.radians(azimuth_deg)
            eye = np.array([
                DISTANCE * math.cos(elevation_rad) * math.cos(azimuth_rad),
                DISTANCE * math.sin(elevation_rad),
                DISTANCE * math.cos(elevation_rad) * math.sin(azimuth_rad),
            ])
            image = renderer.render_hull_view(
                vertices, normals, offsets, field, second, eye, WIDTH, HEIGHT, FOCAL)
            name = f"view-{len(frames) + 1:03d}.png"
            Image.fromarray(image).save(images / name)
            frames.append(name)
            centers.append(eye.tolist())
            rotation, _ = renderer.look_at(eye, np.zeros(3))
            rotations.append(_rotations(rotation))
    _write_json(root / "input" / "frames.json", frames)
    _write_json(root / "input" / "align.json", {
        "schema": "arcmesh-w20-align-v1",
        "control_id": spec["control_id"],
        "note": "ordinary insufficient-overlap negative; 45-degree azimuth spacing",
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
        "note": "evaluation-only",
    })
    renderer.write_ply(evaluation / "truth.ply", vertices, triangles)
    return {
        "schema": SCHEMA,
        "kind": "ordinary_sparse_negative",
        "control_id": spec["control_id"],
        "expected": "negative",
        "rig": "full-sphere-3ring-8x45-sparse",
        "object": {"seed": object_seed, "texture_seed": texture_seed,
                   "radius_mm": RADIUS},
        "input": {"images": "images", "frames": "frames.json"},
        "width": WIDTH,
        "height": HEIGHT,
        "focal_px": FOCAL,
        "profile": {"path": str(profile.resolve()), "sha256": sha256_file(profile)},
        "note": "A correct mapper must refuse or abstain on insufficient overlap.",
    }


def generate(root: Path, kind: str, profile: Path, control_id: str,
             object_seed: int) -> dict[str, Any]:
    root = root.resolve()
    if root.exists():
        raise RuntimeError(f"negative root exists: {root}")
    root.mkdir(parents=True)
    spec = {"control_id": control_id, "object_seed": object_seed,
            "texture_seed": object_seed + 104729}
    if kind == "planar-no-baseline":
        document = _planar(root, profile, spec)
    elif kind == "ordinary-sparse":
        document = _ordinary(root, profile, spec)
    else:
        raise ValueError(kind)
    document["generator"] = "tools/w20_negative_controls.py"
    document["generator_sha256"] = sha256_file(Path(__file__).resolve())
    document["created_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return _seal(document)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--kind", choices=("planar-no-baseline", "ordinary-sparse"),
                        required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--control-id", required=True)
    parser.add_argument("--object-seed", type=int, default=20270119)
    args = parser.parse_args(argv)
    try:
        document = generate(args.root, args.kind, args.profile,
                            args.control_id, args.object_seed)
        _write_json(args.root / "control.json", document)
    except Exception as error:  # noqa: BLE001
        print(json.dumps({"decision": "refuse", "reason": str(error)}, indent=2,
                         sort_keys=True))
        return 2
    print(json.dumps({"decision": "generated", "root": str(args.root.resolve()),
                      "control_sha256": document["control_sha256"],
                      "kind": document["kind"]}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
