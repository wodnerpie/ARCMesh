#!/usr/bin/env python3
"""Deterministic physically projected RGB controls for the screen v2 policy.

The v1 fixture module (``capture_screen_fixtures.py``) renders a 480x360 sphere
with a fixed focal.  The v2 policy is about source scale, so these controls keep
the same physical scene and camera geometry while changing the render resolution
and the object occupancy.  Every image is an ordinary PNG; the screen never reads
this module or its manifest.

Kinds
-----
``clean``
    A large textured sphere that fills the frame.
``small`` / ``tiny``
    The same sphere at a fixed smaller physical radius (about 42% / 21% of the
    frame height), rendered at the same field of view.
``appearance_poor``
    A large nearly uniform albedo sphere.
``repetitive``
    A large sphere with a regular grid of identical squares.
``background_takeover``
    A small, low-contrast object in front of a textured, view-consistent dome.
``disjoint_overlap``
    The small object viewed in two dense clusters on opposite sides; the two
    clusters share no visible surface.
``upscaled``
    The 480x360 clean render, bicubically enlarged to the requested resolution,
    used as an empty-magnification negative.

Usage::

    python tools/capture_screen_source_fixtures.py --out DIR --kind small \
        --resolution 960
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

SCHEMA = "arcmesh-capture-screen-source-fixture-v1"
KINDS = ("clean", "small", "tiny", "appearance_poor", "repetitive",
         "background_takeover", "disjoint_overlap", "upscaled")
BASE_WIDTH = 480
BASE_HEIGHT = 360
BASE_FOCAL = 600.0
BASE_DISTANCE = 2.2
TEXTURE_WIDTH = 2048
TEXTURE_HEIGHT = 1024


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def _random_texture(seed: int) -> np.ndarray:
    rng = _rng(seed)
    coarse = rng.normal(128.0, 48.0,
                        (TEXTURE_HEIGHT // 4, TEXTURE_WIDTH // 4)).astype(np.float32)
    texture = cv2.resize(coarse, (TEXTURE_WIDTH, TEXTURE_HEIGHT),
                         interpolation=cv2.INTER_CUBIC)
    medium = rng.normal(0.0, 18.0,
                        (TEXTURE_HEIGHT // 8, TEXTURE_WIDTH // 8)).astype(np.float32)
    texture += cv2.resize(medium, (TEXTURE_WIDTH, TEXTURE_HEIGHT),
                          interpolation=cv2.INTER_CUBIC)
    texture += rng.normal(0.0, 6.0, texture.shape).astype(np.float32)
    return np.clip(texture, 0.0, 255.0)


def _poor_texture(seed: int) -> np.ndarray:
    rng = _rng(seed)
    y = np.linspace(0.0, 1.0, TEXTURE_HEIGHT, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, TEXTURE_WIDTH, dtype=np.float32)[None, :]
    texture = 132.0 + 6.0 * np.sin(2.0 * math.pi * x) * \
        np.cos(2.0 * math.pi * y)
    texture = np.broadcast_to(texture, (TEXTURE_HEIGHT, TEXTURE_WIDTH)).copy()
    texture += rng.normal(0.0, 1.0, texture.shape).astype(np.float32)
    return texture


def _periodic_texture(seed: int) -> np.ndarray:
    rng = _rng(seed)
    spacing, size = 32, 9
    canvas = np.full((TEXTURE_HEIGHT, TEXTURE_WIDTH), 200, dtype=np.uint8)
    for y in range(spacing // 2, TEXTURE_HEIGHT, spacing):
        for x in range(spacing // 2, TEXTURE_WIDTH, spacing):
            cv2.rectangle(canvas, (x - size // 2, y - size // 2),
                          (x + size // 2, y + size // 2), 30, -1)
    texture = canvas.astype(np.float32)
    texture += rng.normal(0.0, 1.5, texture.shape).astype(np.float32)
    return np.clip(texture, 0.0, 255.0)


def _camera_basis(center: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    forward = -center / np.linalg.norm(center)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(forward, world_up)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    down /= np.linalg.norm(down)
    return right, down, forward


def _sample_equirect(texture: np.ndarray, directions: np.ndarray) -> np.ndarray:
    longitude = np.arctan2(directions[..., 1], directions[..., 0])
    latitude = np.arcsin(np.clip(directions[..., 2], -1.0, 1.0))
    height, width = texture.shape[:2]
    map_x = (((longitude + math.pi) / (2.0 * math.pi) * width) % width).astype(np.float32)
    map_y = np.clip((math.pi / 2.0 - latitude) / math.pi * height,
                    0.0, height - 1.0).astype(np.float32)
    return cv2.remap(texture.astype(np.float32), map_x, map_y,
                     interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def _render_view(center: np.ndarray, texture: np.ndarray,
                 background: np.ndarray | None, radius: float,
                 width: int, height: int, focal: float, seed: int) -> np.ndarray:
    rng = _rng(seed)
    xs, ys = np.meshgrid(np.arange(width, dtype=np.float64),
                         np.arange(height, dtype=np.float64))
    camera_x = (xs + 0.5 - width / 2.0) / focal
    camera_y = (ys + 0.5 - height / 2.0) / focal
    camera_z = np.ones_like(camera_x)
    directions = np.stack([camera_x, camera_y, camera_z], axis=-1)
    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
    right, down, forward = _camera_basis(center)
    world = (directions[..., 0:1] * right + directions[..., 1:2] * down +
             directions[..., 2:3] * forward)
    origin = center
    b = 2.0 * np.sum(world * origin, axis=-1)
    c = float(np.dot(origin, origin)) - radius ** 2
    discriminant = b * b - 4.0 * c
    hit = discriminant > 0.0
    distance = np.where(hit, (-b - np.sqrt(np.maximum(discriminant, 0.0))) / 2.0,
                        np.nan)
    points = origin[None, None, :] + distance[..., None] * world
    normals = points / radius
    light = np.array([0.25, -0.35, 0.90], dtype=np.float64)
    light /= np.linalg.norm(light)
    diffuse = np.clip(np.sum(normals * light, axis=-1), 0.0, 1.0)
    albedo = _sample_equirect(texture, normals)
    shaded = albedo * (0.62 + 0.38 * diffuse)
    if background is not None:
        dome = _sample_equirect(background, world)
        shaded = np.where(hit, shaded, dome)
    else:
        shaded = np.where(hit, shaded, 255.0)
    shaded = shaded + rng.normal(0.0, 1.2, shaded.shape)
    return np.clip(shaded, 0.0, 255.0).astype(np.uint8)


def _azimuths(kind: str, views: int) -> list[float]:
    if kind != "disjoint_overlap":
        return [360.0 * index / views for index in range(views)]
    first = (views + 1) // 2
    second = views - first
    angles = [5.0 * index for index in range(first)]
    angles += [180.0 + 5.0 * index for index in range(second)]
    return angles


def _settings(kind: str, resolution: int) -> tuple[int, int, float, float, str, str]:
    if resolution == 480:
        width, height, focal = 480, 360, 600.0
    elif resolution == 960:
        width, height, focal = 960, 720, 1200.0
    elif resolution == 1920:
        width, height, focal = 1920, 1440, 2400.0
    else:
        width = resolution
        height = int(round(resolution * 0.75))
        focal = 1.25 * width
    radius = {"clean": 1.0, "appearance_poor": 1.0, "repetitive": 1.0,
              "small": 0.28, "tiny": 0.14,
              "background_takeover": 0.28, "disjoint_overlap": 0.28,
              "upscaled": 1.0}[kind]
    object_kind = {"appearance_poor": "poor", "repetitive": "periodic",
                   "background_takeover": "poor"}.get(kind, "random")
    background_kind = "textured" if kind == "background_takeover" else "none"
    return width, height, focal, radius, object_kind, background_kind


def generate(root: Path, kind: str, *, views: int = 24, resolution: int = 480,
             seed: int = 20261210) -> dict[str, Any]:
    """Write one control set under ``root`` and return its manifest."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    root = Path(root).resolve()
    if root.exists() and any(root.iterdir()):
        raise RuntimeError(f"fixture root is not fresh: {root}")
    images = root / "images"
    images.mkdir(parents=True, exist_ok=True)
    width, height, focal, radius, object_kind, background_kind = \
        _settings(kind, resolution)
    render_width, render_height, render_focal = width, height, focal
    if kind == "upscaled":
        render_width, render_height, render_focal = 480, 360, 600.0
    if object_kind == "random":
        texture = _random_texture(seed)
    elif object_kind == "poor":
        texture = _poor_texture(seed)
    else:
        texture = _periodic_texture(seed)
    background = _random_texture(seed + 99) \
        if background_kind == "textured" else None
    azimuths = _azimuths(kind, views)
    frames = [f"{kind}-{index:03d}.png" for index in range(views)]
    for index, name in enumerate(frames):
        angle = math.radians(azimuths[index])
        center = np.array([BASE_DISTANCE * math.cos(angle),
                           BASE_DISTANCE * math.sin(angle), 0.0])
        image = _render_view(center, texture, background, radius,
                             render_width, render_height, render_focal,
                             seed + 3000 + index)
        if kind == "upscaled" and (width, height) != (render_width, render_height):
            image = cv2.resize(image, (width, height),
                               interpolation=cv2.INTER_CUBIC)
        if not cv2.imwrite(str(images / name), image,
                           [int(cv2.IMWRITE_PNG_COMPRESSION), 6]):
            raise RuntimeError(f"cannot write {images / name}")
    manifest = {
        "schema": SCHEMA,
        "kind": kind,
        "views": views,
        "frames": frames,
        "width": width,
        "height": height,
        "focal_px": focal,
        "render_width": render_width,
        "render_height": render_height,
        "render_focal_px": render_focal,
        "sphere_radius": radius,
        "camera_distance": BASE_DISTANCE,
        "camera_azimuth_deg": azimuths,
        "seed": seed,
        "object_height_fraction": float(
            2.0 * radius / (2.0 * BASE_DISTANCE *
                            math.tan(math.atan(0.5 * height / focal)))),
        "note": "Synthetic physically projected RGB control. The screen never "
                "reads this manifest.",
    }
    (root / "frames.json").write_text(json.dumps(frames, indent=2) + "\n",
                                      encoding="utf-8")
    (root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--kind", choices=KINDS, required=True)
    parser.add_argument("--views", type=int, default=24)
    parser.add_argument("--resolution", type=int, default=480)
    parser.add_argument("--seed", type=int, default=20261210)
    args = parser.parse_args(argv)
    manifest = generate(args.out, args.kind, views=args.views,
                        resolution=args.resolution, seed=args.seed)
    print(json.dumps({"root": str(args.out.resolve()), "kind": manifest["kind"],
                      "views": manifest["views"], "frames": manifest["frames"],
                      "width": manifest["width"], "height": manifest["height"]},
                     indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
