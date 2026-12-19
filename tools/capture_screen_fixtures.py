#!/usr/bin/env python3
"""Deterministic disposable photo sets for the CPU capture matchability screen.

The fixtures are synthetic RGB only.  They are rendered on the CPU by a tiny
Lambertian sphere ray caster and are written as ordinary PNG files, so the
screen consumes them exactly like a real photo set and never reads a camera,
mask, depth map, truth mesh or classification hint.

Fixture classes:

``positive``
    Close-up views evenly spaced around a textured sphere.  Adjacent views
    share most of their visible surface; the set is clearly matchable.

``appearance_poor``
    The same view geometry and smooth shading, but a nearly uniform albedo.
    The images have almost no stable keypoints.

``repetitive``
    The same view geometry with a regular grid of identical filled squares.
    Local structure is plentiful but globally ambiguous: a second consistent
    pair model explains a material fraction of the matches.

``coverage_without_overlap``
    Views evenly spaced around the object (complete angular coverage), but each
    view receives an independent screen-locked texture.  Coverage looks
    sufficient; visual connectivity does not exist.

``borderline``
    A deliberately weak, low-contrast textured set used to demonstrate that
    the screen abstains instead of guessing when a metric sits in the margin
    band around a gate.

Usage::

    python tools/capture_screen_fixtures.py --out DIR --kind positive

The manifest is for tests and humans only.  ``capture_screen.py`` never reads
it and has no option that accepts it.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

SCHEMA = "arcmesh-capture-screen-fixture-v1"
KINDS = ("positive", "appearance_poor", "repetitive",
         "coverage_without_overlap", "borderline")

WIDTH = 480
HEIGHT = 360
FOCAL = 600.0
SPHERE_RADIUS = 1.0
CAMERA_DISTANCE = 2.2 * SPHERE_RADIUS
TEXTURE_WIDTH = 2048
TEXTURE_HEIGHT = 1024


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def _random_texture(seed: int) -> np.ndarray:
    """A broadband, non-periodic equirectangular texture with many corners."""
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


def _periodic_texture(seed: int) -> np.ndarray:
    """A regular grid of identical filled squares: repeated local appearance."""
    rng = _rng(seed)
    spacing = 32
    size = 9
    canvas = np.full((TEXTURE_HEIGHT, TEXTURE_WIDTH), 200, dtype=np.uint8)
    for y in range(spacing // 2, TEXTURE_HEIGHT, spacing):
        for x in range(spacing // 2, TEXTURE_WIDTH, spacing):
            cv2.rectangle(canvas, (x - size // 2, y - size // 2),
                          (x + size // 2, y + size // 2), 30, -1)
    texture = canvas.astype(np.float32)
    texture += rng.normal(0.0, 1.5, texture.shape).astype(np.float32)
    return np.clip(texture, 0.0, 255.0)


def _view_locked_texture(seed: int) -> np.ndarray:
    """A screen-locked random texture: rich locally, unrelated across views."""
    rng = _rng(seed)
    coarse = rng.normal(128.0, 48.0,
                        (HEIGHT // 4, WIDTH // 4)).astype(np.float32)
    texture = cv2.resize(coarse, (WIDTH, HEIGHT),
                         interpolation=cv2.INTER_CUBIC)
    texture += rng.normal(0.0, 6.0, texture.shape).astype(np.float32)
    return np.clip(texture, 0.0, 255.0)


def _poor_texture(seed: int) -> np.ndarray:
    """Nearly uniform albedo with a very gentle low-frequency modulation."""
    rng = _rng(seed)
    height, width = TEXTURE_HEIGHT, TEXTURE_WIDTH
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    texture = 132.0 + 6.0 * np.sin(2.0 * math.pi * x) * \
        np.cos(2.0 * math.pi * y)
    texture = np.broadcast_to(texture, (height, width)).copy()
    texture += rng.normal(0.0, 1.0, texture.shape).astype(np.float32)
    return texture


def _camera_basis(center: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    forward = -center / np.linalg.norm(center)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(forward, world_up)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    down /= np.linalg.norm(down)
    return right, down, forward


def _sample_equirect(texture: np.ndarray, normals: np.ndarray) -> np.ndarray:
    longitude = np.arctan2(normals[..., 1], normals[..., 0])
    latitude = np.arcsin(np.clip(normals[..., 2], -1.0, 1.0))
    height, width = texture.shape[:2]
    map_x = ((longitude + math.pi) / (2.0 * math.pi) * width % width)
    map_y = ((math.pi / 2.0 - latitude) / math.pi * height)
    map_x = map_x.astype(np.float32)
    map_y = np.clip(map_y, 0.0, height - 1.0).astype(np.float32)
    return cv2.remap(texture.astype(np.float32), map_x, map_y,
                     interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_WRAP)


def _render_view(center: np.ndarray, texture: np.ndarray | None,
                 screen_texture: np.ndarray | None, seed: int,
                 ) -> np.ndarray:
    """Ray cast the sphere.  Returns a uint8 grayscale image."""
    rng = _rng(seed)
    xs, ys = np.meshgrid(np.arange(WIDTH, dtype=np.float64),
                         np.arange(HEIGHT, dtype=np.float64))
    camera_x = (xs + 0.5 - WIDTH / 2.0) / FOCAL
    camera_y = (ys + 0.5 - HEIGHT / 2.0) / FOCAL
    camera_z = np.ones_like(camera_x)
    directions = np.stack([camera_x, camera_y, camera_z], axis=-1)
    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
    right, down, forward = _camera_basis(center)
    world = (directions[..., 0:1] * right[None, None, :] +
             directions[..., 1:2] * down[None, None, :] +
             directions[..., 2:3] * forward[None, None, :])
    origin = center[None, None, :]
    b = 2.0 * np.sum(world * origin, axis=-1)
    c = float(np.dot(center, center)) - SPHERE_RADIUS ** 2
    discriminant = b * b - 4.0 * c
    if np.any(discriminant <= 0.0):
        raise ValueError("the fixture camera does not overfill the sphere")
    distance = (-b - np.sqrt(discriminant)) / 2.0
    points = origin + distance[..., None] * world
    normals = points / SPHERE_RADIUS
    if screen_texture is not None:
        albedo = screen_texture.astype(np.float32)
    else:
        if texture is None:
            raise ValueError("a view needs one texture")
        albedo = _sample_equirect(texture, normals)
    light = np.array([0.25, -0.35, 0.90], dtype=np.float64)
    light /= np.linalg.norm(light)
    diffuse = np.clip(np.sum(normals * light[None, None, :], axis=-1), 0.0, 1.0)
    shaded = albedo * (0.62 + 0.38 * diffuse)
    shaded = shaded + rng.normal(0.0, 1.2, shaded.shape)
    return np.clip(shaded, 0.0, 255.0).astype(np.uint8)


def _centers(views: int) -> list[list[float]]:
    return [
        [CAMERA_DISTANCE * math.cos(2.0 * math.pi * index / views),
         CAMERA_DISTANCE * math.sin(2.0 * math.pi * index / views),
         0.0]
        for index in range(views)
    ]


def render_set(images_dir: Path, kind: str, frames: list[str], *,
               seed: int = 20261210) -> None:
    """Render one fixture class under exact caller-supplied frame names."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    if not frames:
        raise ValueError("the frame list must not be empty")
    images_dir = Path(images_dir)
    images_dir.mkdir(parents=True, exist_ok=True)
    centers = _centers(len(frames))
    if kind == "positive":
        texture = _random_texture(seed)
        screen = None
    elif kind == "appearance_poor":
        texture = _poor_texture(seed)
        screen = None
    elif kind == "repetitive":
        texture = _periodic_texture(seed)
        screen = None
    elif kind == "coverage_without_overlap":
        texture = None
        screen = None
    else:
        base = _random_texture(seed + 1)
        texture = 128.0 + 0.32 * (base - 128.0)
        screen = None
    for index, name in enumerate(frames):
        if kind == "coverage_without_overlap":
            view_texture = _view_locked_texture(seed + 1000 + index)
            image = _render_view(np.asarray(centers[index], dtype=np.float64),
                                 None, view_texture, seed + 2000 + index)
        else:
            image = _render_view(np.asarray(centers[index], dtype=np.float64),
                                 texture, screen, seed + 3000 + index)
        if not cv2.imwrite(str(images_dir / name), image,
                           [int(cv2.IMWRITE_PNG_COMPRESSION), 6]):
            raise RuntimeError(f"cannot write {images_dir / name}")


def generate(root: Path, kind: str, *, views: int = 12,
             seed: int = 20261210) -> dict[str, Any]:
    """Write one fixture set under ``root`` and return its manifest."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    root = Path(root).resolve()
    if root.exists() and any(root.iterdir()):
        raise RuntimeError(f"fixture root is not fresh: {root}")
    images = root / "images"
    frames = [f"{kind}-{index:03d}.png" for index in range(views)]
    render_set(images, kind, frames, seed=seed)
    centers = _centers(views)
    manifest = {
        "schema": SCHEMA,
        "kind": kind,
        "views": views,
        "frames": frames,
        "image_size": [WIDTH, HEIGHT],
        "focal_px": FOCAL,
        "sphere_radius": SPHERE_RADIUS,
        "camera_distance": CAMERA_DISTANCE,
        "camera_centers_world": centers,
        "camera_azimuth_deg": [360.0 * index / views for index in range(views)],
        "angular_step_deg": 360.0 / views,
        "note": "Synthetic RGB-only fixture. The screen never reads this manifest.",
    }
    (root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--kind", choices=KINDS, required=True)
    parser.add_argument("--views", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261210)
    args = parser.parse_args(argv)
    manifest = generate(args.out, args.kind, views=args.views, seed=args.seed)
    print(json.dumps({"root": str(args.out.resolve()), "kind": manifest["kind"],
                      "views": manifest["views"], "frames": manifest["frames"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
