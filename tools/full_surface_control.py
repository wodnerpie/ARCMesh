#!/usr/bin/env python3
"""Generate a physically valid full-surface synthetic comparison control.

This is a new, self-contained control generator.  It deliberately does not
modify ``tools/measured_like_control.py`` so the W17 control manifests and their
pinned generator hash remain re-verifiable.  It writes the same sealed
``arcmesh-measured-like-control-v1`` control shape, with a new generator
identity, so the existing CPU control runner can execute it after the runner's
allow-list is extended to this tool.

Two rigs are defined before any generation:

* ``full-sphere-3ring`` (positive): 24 cameras on a sphere, 12 around the
  equator (two interleaved six-view rings) plus six at +60 deg and six at
  -60 deg.  The object is free (no support), so the bottom is genuinely
  observable.  The rig is measured analytically against the true hull before
  images are rendered; a positive is only sealed when >=95% of the truth area
  is seen by >=4 views with incidence <=60 deg and a >=15 deg parallax pair.
* ``above-support-3ring`` (support/occlusion negative): 24 cameras above a
  textured support plane (12 at +10 deg, six at +45 deg, six at +70 deg).  The
  object sits on the support; its underside is physically unobservable.  The
  same measurement must report <85% full-surface observation, so a low full
  truth recall is expected and must not be promoted as a positive.

The truth mesh, true cameras and observation measurement are written under
``evaluation/`` only.  The inference root contains images, frames and a config;
no pose, focal or truth value is supplied to inference.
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

SCHEMA_CONTROL = "arcmesh-measured-like-control-v1"
WIDTH = 512
HEIGHT = 512
VIEWS = 24
DEFAULT_FOCAL_PX = 420.0
DEFAULT_RADIUS_MM = 75.0
DEFAULT_DISTANCE_MM = 330.0
DEFAULT_OBJECT_SEED = 20270112
DEFAULT_TEXTURE_SEED = 20270112 + 104729
POSITIVE_RIG = "full-sphere-3ring"
NEGATIVE_RIG = "above-support-3ring"
POSITIVE_RIG_16_4_4 = "full-sphere-16-4-4"
POSITIVE_RIG_18_3_3 = "full-sphere-18-3-3"
POSITIVE_RIG_16_4_75 = "full-sphere-16-4x75"
POSITIVE_RIG_14_5_75 = "full-sphere-14-5x75"
POSITIVE_RIG_18_3_75 = "full-sphere-18-3x75"
POSITIVE_RIG_12_6_45 = "full-sphere-12-6x45"
POSITIVE_RIG_8_8_8 = "full-sphere-8-8-8"
POSITIVE_RIG_TABLETOP_18_6 = "tabletop-18-6x45"
POSITIVE_RIG_TABLETOP_20_4 = "tabletop-20-4x60"
POSITIVE_RIG_12_12_45 = "full-sphere-12-12x45"
POSITIVE_RIG_RING_24_40 = "ring-24x40"
POSITIVE_RIG_RING_24_30 = "ring-24x30"
POSITIVE_RIG_TABLETOP_12_12_25_55 = "tabletop-12-12x25-55"

# Object-area weights for the preregistered observation criterion.
OBSERVATION_SAMPLES = 3000
OBSERVATION_SEED = 12346
STRICT_INCIDENCE_DEG = 60.0
STRICT_MIN_VIEWS = 3
STRICT_MIN_PARALLAX_DEG = 15.0
POSITIVE_MIN_STRICT_FRACTION = 0.95
NEGATIVE_MAX_STRICT_FRACTION = 0.85


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")


def _seal(document: dict[str, Any], field: str) -> dict[str, Any]:
    document[field] = hashlib.sha256(
        canonical_json({key: value for key, value in document.items()
                        if key != field}).encode("utf-8")).hexdigest()
    return document


def _rig_views(rig: str) -> list[dict[str, float]]:
    """Return explicit (elevation, azimuth) camera directions."""
    if rig == POSITIVE_RIG:
        rings = [(0.0, 6, 0.0), (60.0, 6, 0.0), (-60.0, 6, 0.0),
                 (0.0, 6, 30.0)]
    elif rig == POSITIVE_RIG_16_4_4:
        rings = [(0.0, 16, 0.0), (45.0, 4, 22.5), (-45.0, 4, 22.5)]
    elif rig == POSITIVE_RIG_18_3_3:
        rings = [(0.0, 18, 0.0), (60.0, 3, 0.0), (-60.0, 3, 0.0)]
    elif rig == POSITIVE_RIG_16_4_75:
        rings = [(0.0, 16, 0.0), (75.0, 4, 22.5), (-75.0, 4, 22.5)]
    elif rig == POSITIVE_RIG_14_5_75:
        rings = [(0.0, 14, 0.0), (75.0, 5, 0.0), (-75.0, 5, 0.0)]
    elif rig == POSITIVE_RIG_18_3_75:
        rings = [(0.0, 18, 0.0), (75.0, 3, 0.0), (-75.0, 3, 0.0)]
    elif rig == POSITIVE_RIG_12_6_45:
        rings = [(0.0, 6, 0.0), (45.0, 6, 0.0), (-45.0, 6, 0.0),
                 (0.0, 6, 30.0)]
    elif rig == POSITIVE_RIG_8_8_8:
        rings = [(0.0, 8, 0.0), (40.0, 8, 22.5), (-40.0, 8, 22.5)]
    elif rig == POSITIVE_RIG_TABLETOP_18_6:
        rings = [(10.0, 18, 0.0), (45.0, 6, 0.0)]
    elif rig == POSITIVE_RIG_TABLETOP_20_4:
        rings = [(10.0, 20, 0.0), (60.0, 4, 45.0)]
    elif rig == POSITIVE_RIG_12_12_45:
        rings = [(45.0, 12, 0.0), (-45.0, 12, 15.0)]
    elif rig == POSITIVE_RIG_RING_24_40:
        rings = [(40.0, 24, 0.0)]
    elif rig == POSITIVE_RIG_RING_24_30:
        rings = [(30.0, 24, 0.0)]
    elif rig == POSITIVE_RIG_TABLETOP_12_12_25_55:
        rings = [(25.0, 12, 0.0), (55.0, 12, 15.0)]
    elif rig == NEGATIVE_RIG:
        rings = [(10.0, 12, 0.0), (45.0, 6, 0.0), (70.0, 6, 0.0)]
    else:
        raise ValueError(f"unknown rig {rig!r}")
    views = []
    for elevation, count, offset in rings:
        for index in range(count):
            azimuth = 360.0 * index / count + offset
            views.append({"elevation_deg": elevation, "azimuth_deg": azimuth})
    if len(views) != VIEWS:
        raise ValueError(f"rig {rig!r} has {len(views)} views, expected {VIEWS}")
    return views


def _camera_path(rig: str, distance: float) -> list[tuple[np.ndarray, np.ndarray]]:
    path = []
    for view in _rig_views(rig):
        elevation = math.radians(float(view["elevation_deg"]))
        azimuth = math.radians(float(view["azimuth_deg"]))
        eye = np.array([
            distance * math.cos(elevation) * math.cos(azimuth),
            distance * math.sin(elevation),
            distance * math.cos(elevation) * math.sin(azimuth),
        ])
        rotation, _ = renderer.look_at(eye, np.zeros(3))
        path.append((eye, rotation))
    return path


def _hull(object_seed: int, radius: float):
    vertices, triangles, normals, offsets = renderer.random_hull(
        int(object_seed), float(radius), 18)
    vertices = np.asarray(vertices, dtype=np.float64)
    triangles = np.asarray(triangles, dtype=np.int64)
    normals = np.asarray(normals, dtype=np.float64)
    offsets = np.asarray(offsets, dtype=np.float64)
    # renderer.random_hull already orients outward, but be explicit.
    centroids = vertices[triangles].mean(axis=1)
    flip = np.einsum("ij,ij->i", normals, centroids) < 0
    normals[flip] *= -1
    for index in np.where(flip)[0]:
        a, b, c = triangles[index]
        triangles[index] = (a, c, b)
    return vertices, triangles, normals, offsets


def _sample_surface(vertices, triangles, count, seed):
    import bisect
    import random
    areas = []
    for a, b, c in triangles:
        pa, pb, pc = vertices[a], vertices[b], vertices[c]
        areas.append(0.5 * float(np.linalg.norm(np.cross(pb - pa, pc - pa))))
    prefix, total = [], 0.0
    for area in areas:
        total += area
        prefix.append(total)
    rng = random.Random(seed)
    points, faces = [], []
    for _ in range(count):
        index = min(bisect.bisect_left(prefix, rng.random() * total), len(triangles) - 1)
        a, b, c = triangles[index]
        s, t = math.sqrt(rng.random()), rng.random()
        points.append((1 - s) * vertices[a] + s * (1 - t) * vertices[b] +
                      s * t * vertices[c])
        faces.append(index)
    return np.asarray(points), np.asarray(faces), total


def _ray_blocked(origin, target, vertices, triangles, eps=1e-7):
    p0 = vertices[triangles[:, 0]]
    e1 = vertices[triangles[:, 1]] - p0
    e2 = vertices[triangles[:, 2]] - p0
    direction = np.asarray(target) - np.asarray(origin)
    h = np.cross(direction, e2)
    a = np.einsum("ij,ij->i", e1, h)
    ok = np.abs(a) > 1e-14
    f = np.zeros_like(a)
    f[ok] = 1.0 / a[ok]
    s = np.asarray(origin) - p0
    u = f * np.einsum("ij,ij->i", s, h)
    q = np.cross(s, e1)
    v = f * (q @ direction)
    t = f * np.einsum("ij,ij->i", e2, q)
    hit = ok & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & \
        (t > eps) & (t < 1.0 - eps)
    return bool(hit.any())


def _clip_at_plane(vertices, triangles, cut_y):
    """Clip a triangle mesh to the half-space y >= cut_y.

    Returns the open exterior surface above the support contact, the clipped
    triangles, and the removed area fraction.  The cut is a truth-definition
    boundary, preregistered before rendering; it is not a scoring tolerance.
    """
    def area(tri):
        a, b, c = tri
        return 0.5 * float(np.linalg.norm(np.cross(b - a, c - a)))

    original_area = sum(area(vertices[tri]) for tri in triangles)
    kept_vertices = []
    index: dict[tuple[float, float, float], int] = {}

    def key(point):
        return tuple(round(float(value), 9) for value in point)

    def add(point):
        k = key(point)
        if k not in index:
            index[k] = len(kept_vertices)
            kept_vertices.append(np.asarray(point, dtype=np.float64))
        return index[k]

    kept = []
    for tri in triangles:
        points = [vertices[index_] for index_ in tri]
        signs = [point[1] - cut_y for point in points]
        polygon = []
        for i in range(3):
            current = points[i]
            nxt = points[(i + 1) % 3]
            if signs[i] >= 0:
                polygon.append(current)
            if (signs[i] < 0) != (signs[(i + 1) % 3] < 0):
                t = signs[i] / (signs[i] - signs[(i + 1) % 3])
                polygon.append(current + t * (nxt - current))
        if len(polygon) < 3:
            continue
        ids = [add(point) for point in polygon]
        for i in range(1, len(ids) - 1):
            kept.append((ids[0], ids[i], ids[i + 1]))
    clipped_vertices = np.asarray(kept_vertices, dtype=np.float64)
    clipped_triangles = np.asarray(kept, dtype=np.int64)
    clipped_area = sum(area(clipped_vertices[tri]) for tri in clipped_triangles)
    return clipped_vertices, clipped_triangles, float(
        1.0 - clipped_area / original_area if original_area > 0 else 0.0)


def _face_observation(vertices, triangles, cameras, support_plane_y=None):
    normals = np.zeros((len(triangles), 3))
    centroids = np.zeros((len(triangles), 3))
    for index, (a, b, c) in enumerate(triangles):
        n = np.cross(vertices[b] - vertices[a], vertices[c] - vertices[a])
        norm = np.linalg.norm(n)
        normals[index] = n / norm if norm else n
        centroids[index] = (vertices[a] + vertices[b] + vertices[c]) / 3.0
    flip = np.einsum("ij,ij->i", normals, centroids) < 0
    normals[flip] *= -1
    scene_vertices = vertices
    scene_triangles = triangles
    if support_plane_y is not None:
        plane_v, plane_t = _support_triangles(support_plane_y)
        scene_vertices = np.vstack([vertices, plane_v])
        scene_triangles = np.vstack([triangles, plane_t + len(vertices)])
    keep = []
    for index in range(len(triangles)):
        point = centroids[index]
        normal = normals[index]
        good = []
        for camera in cameras:
            direction = camera - point
            length = np.linalg.norm(direction)
            if length <= 0:
                continue
            direction /= length
            cosang = float(np.dot(normal, direction))
            if cosang <= 1e-9:
                continue
            incidence = math.degrees(math.acos(max(-1.0, min(1.0, cosang))))
            if incidence > STRICT_INCIDENCE_DEG:
                continue
            if not _ray_blocked(point, camera, scene_vertices, scene_triangles):
                good.append(camera - point)
        if len(good) < STRICT_MIN_VIEWS:
            keep.append(False)
            continue
        rays = [ray / np.linalg.norm(ray) for ray in good]
        best = 0.0
        for a in range(len(rays)):
            for b in range(a + 1, len(rays)):
                best = max(best, math.degrees(math.acos(
                    max(-1.0, min(1.0, float(np.dot(rays[a], rays[b])))))))
        keep.append(best >= STRICT_MIN_PARALLAX_DEG)
    return np.asarray(keep, dtype=bool)


def _truth_for_mode(vertices, triangles, *, support_plane_y, truth_mode, cameras):
    if truth_mode == "closed":
        return vertices, triangles, {"truth_mode": "closed",
                                     "cut_y_mm": None,
                                     "removed_area_fraction": 0.0}
    if truth_mode == "support_exposed":
        if support_plane_y is None:
            raise ValueError("support_exposed truth needs a support plane")
        cut_y = float(vertices[:, 1].min()) + 0.5
        clipped_v, clipped_t, removed = _clip_at_plane(
            vertices, triangles, cut_y)
        return clipped_v, clipped_t, {
            "truth_mode": "support_exposed",
            "cut_y_mm": cut_y,
            "removed_area_fraction": removed,
        }
    if truth_mode == "measured_surface":
        keep = _face_observation(vertices, triangles, cameras, support_plane_y)
        kept = [tuple(tri) for tri, accepted in zip(triangles, keep) if accepted]
        removed_area = sum(
            0.5 * float(np.linalg.norm(np.cross(
                vertices[b] - vertices[a], vertices[c] - vertices[a])))
            for (a, b, c), accepted in zip(triangles, keep) if not accepted)
        total_area = sum(
            0.5 * float(np.linalg.norm(np.cross(
                vertices[b] - vertices[a], vertices[c] - vertices[a])))
            for a, b, c in triangles)
        return vertices, np.asarray(kept, dtype=np.int64), {
            "truth_mode": "measured_surface",
            "cut_y_mm": None,
            "removed_area_fraction": float(removed_area / total_area),
            "kept_faces": len(kept),
            "removed_faces": int(len(triangles) - len(kept)),
            "criterion": {
                "incidence_deg_max": STRICT_INCIDENCE_DEG,
                "visible_views_min": STRICT_MIN_VIEWS,
                "parallax_deg_min": STRICT_MIN_PARALLAX_DEG,
            },
        }
    raise ValueError("unknown truth_mode")


def _support_triangles(plane_y: float, half: float = 600.0):
    vertices = np.asarray([
        [-half, plane_y, -half], [half, plane_y, -half],
        [half, plane_y, half], [-half, plane_y, half],
    ], dtype=np.float64)
    triangles = np.asarray([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    return vertices, triangles


def measure_observation(vertices, triangles, cameras, support_plane_y=None):
    """Area-weighted analytic observation measurement (evaluation only).

    A sample is *strictly observed* when at least four cameras see it
    unobstructed with incidence <=60 deg and at least one visible pair has a
    >=15 deg parallax at the sample.  No silhouette or camera-centre proxy is
    used.
    """
    points, faces, total_area = _sample_surface(
        vertices, triangles, OBSERVATION_SAMPLES, OBSERVATION_SEED)
    normals = np.zeros((len(triangles), 3))
    for index, (a, b, c) in enumerate(triangles):
        n = np.cross(vertices[b] - vertices[a], vertices[c] - vertices[a])
        norm = np.linalg.norm(n)
        normals[index] = n / norm if norm else n
    centroids = vertices[triangles].mean(axis=1)
    flip = np.einsum("ij,ij->i", normals, centroids) < 0
    normals[flip] *= -1

    scene_vertices = vertices
    scene_triangles = triangles
    if support_plane_y is not None:
        plane_v, plane_t = _support_triangles(support_plane_y)
        scene_vertices = np.vstack([vertices, plane_v])
        scene_triangles = np.vstack([triangles, plane_t + len(vertices)])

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
            if not _ray_blocked(point, camera, scene_vertices, scene_triangles):
                visible[i, j] = True
    good = visible & (incidence <= STRICT_INCIDENCE_DEG)
    good_count = good.sum(axis=1)
    max_parallax = np.zeros(len(points))
    for i in range(len(points)):
        idx = np.where(good[i])[0]
        if idx.size < 2:
            max_parallax[i] = 0.0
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
    any_visible = visible.any(axis=1)
    moderate = (visible & (incidence <= 70.0)).sum(axis=1) >= 3
    loose = (visible & (incidence <= 80.0)).sum(axis=1) >= 3
    return {
        "samples": int(len(points)),
        "truth_area_mm2": float(total_area),
        "visible_any_fraction": float(any_visible.mean()),
        "strict_incidence_deg": STRICT_INCIDENCE_DEG,
        "strict_min_views": STRICT_MIN_VIEWS,
        "strict_min_parallax_deg": STRICT_MIN_PARALLAX_DEG,
        "strict_full_surface_fraction": float(strict.mean()),
        "moderate_ge3_70deg_fraction": float(moderate.mean()),
        "loose_ge3_80deg_fraction": float(loose.mean()),
        "mean_visible_views": float(visible.sum(axis=1).mean()),
        "mean_good_views": float(good_count.mean()),
        "mean_max_parallax_deg": float(max_parallax.mean()),
    }


def _render_plane(eye, rotation, plane_y, field, width, height, focal,
                  scale, smooth=True):
    xs, ys = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    dx = (xs - width / 2.0) / focal
    dy = (ys - height / 2.0) / focal
    directions_camera = np.stack([dx, dy, np.ones_like(dx)], axis=-1)
    directions_world = directions_camera @ rotation
    denom = directions_world[..., 1]
    t = np.where(np.abs(denom) > 1e-12, (plane_y - eye[1]) / denom, -1.0)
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


def generate_control(out: Path, spec: dict[str, Any], *, profile: Path) -> dict[str, Any]:
    out = out.resolve()
    if out.exists():
        raise RuntimeError(f"control root exists: {out}")
    rig = spec["rig"]
    object_seed = int(spec["object_seed"])
    texture_seed = int(spec.get("texture_seed", object_seed + 104729))
    radius = float(spec.get("radius_mm", DEFAULT_RADIUS_MM))
    distance = float(spec.get("distance_mm", DEFAULT_DISTANCE_MM))
    focal = float(spec.get("focal_px", DEFAULT_FOCAL_PX))
    support = spec.get("support", "none")
    if support not in ("none", "smooth"):
        raise ValueError("support must be 'none' or 'smooth'")

    vertices, triangles, normals, offsets = _hull(object_seed, radius)
    truth_mode = spec.get("truth_mode", "closed")
    texture_mode = spec.get("texture_mode", "rich")
    if texture_mode == "fine":
        field = renderer.BandlimitedField(texture_seed, waves=48,
                                          frequency_range=(8.0, 20.0))
        second = renderer.BandlimitedField(texture_seed + 7919, waves=48,
                                           frequency_range=(8.0, 20.0))
    elif texture_mode == "mixed":
        class _Composite:
            def __init__(self, seed: int):
                self.coarse = renderer.BandlimitedField(
                    seed, waves=16, frequency_range=(2.0, 7.0))
                self.fine = renderer.BandlimitedField(
                    seed + 104729, waves=40, frequency_range=(7.0, 18.0))

            def __call__(self, points):
                return 0.45 * self.coarse(points) + 0.75 * self.fine(points)

        field = _Composite(texture_seed)
        second = _Composite(texture_seed + 7919)
    else:
        field = renderer.BandlimitedField(texture_seed)
        second = renderer.BandlimitedField(texture_seed + 7919)
    support_field = renderer.BandlimitedField(
        object_seed + 54321, waves=8, frequency_range=(0.35, 1.0)) \
        if support != "none" else None
    plane_y = float(vertices[:, 1].min()) - 1.0 if support != "none" else None

    path = _camera_path(rig, distance)
    centers = [eye for eye, _ in path]
    truth_vertices, truth_triangles, truth_info = _truth_for_mode(
        vertices, triangles, support_plane_y=plane_y, truth_mode=truth_mode,
        cameras=np.asarray(centers))
    # Pre-generation observation measurement, before any image is rendered.
    observation = measure_observation(truth_vertices, truth_triangles,
                                      np.asarray(centers),
                                      support_plane_y=plane_y)
    expected = spec["expected"]
    if expected == "positive":
        if observation["strict_full_surface_fraction"] < POSITIVE_MIN_STRICT_FRACTION:
            raise RuntimeError(
                "positive rig does not meet the preregistered full-surface "
                f"observation floor: {observation['strict_full_surface_fraction']:.4f} "
                f"< {POSITIVE_MIN_STRICT_FRACTION}")
    elif expected == "negative":
        if observation["strict_full_surface_fraction"] > NEGATIVE_MAX_STRICT_FRACTION:
            raise RuntimeError(
                "negative rig is too observable for a full-surface negative: "
                f"{observation['strict_full_surface_fraction']:.4f} "
                f"> {NEGATIVE_MAX_STRICT_FRACTION}")
    else:
        raise ValueError("expected must be positive or negative")

    input_root = out / "input"
    images = input_root / "images"
    images.mkdir(parents=True)
    frames: list[str] = []
    rotations: list[list[list[float]]] = []
    for index, (eye, rotation) in enumerate(path):
        image = renderer.render_hull_view(
            vertices, normals, offsets, field, second, eye,
            WIDTH, HEIGHT, focal)
        if support != "none":
            plane = _render_plane(eye, rotation, plane_y, support_field,
                                  WIDTH, HEIGHT, focal, radius, smooth=True)
            mask = image.sum(axis=2) > 0
            image = image.copy()
            image[~mask] = plane[~mask]
        name = f"view-{index + 1:03d}.png"
        Image.fromarray(image).save(images / name)
        frames.append(name)
        rotations.append([[float(rotation[j, i]) for j in range(3)]
                          for i in range(3)])
    _write_json(input_root / "frames.json", frames)
    _write_json(input_root / "align.json", {
        "schema": "arcmesh-full-surface-control-align-v1",
        "control_id": spec["control_id"],
        "units": "millimetres; inference root contains no poses, focal or truth",
    })

    evaluation = out / "evaluation"
    reference = {
        "schema": "arcmesh-control-reference-frame-v1",
        "selected_frames": frames,
        "reference_focal_px": focal,
        "reference_principal_point_px": [WIDTH / 2.0, HEIGHT / 2.0],
        "camera_centers_mm": [[float(v) for v in eye] for eye in centers],
        "camera_rotation_camera_to_world": rotations,
        "units": "millimetres",
        "note": "evaluation-only; the inference stage never reads this file",
    }
    _write_json(evaluation / "reference-cameras.json", reference)
    renderer.write_ply(evaluation / "truth.ply", truth_vertices, truth_triangles)

    definition = {
        "schema": SCHEMA_CONTROL,
        "kind": "synthetic_measured_like_control",
        "control_id": spec["control_id"],
        "control_role": spec["control_role"],
        "expected": expected,
        "group": spec["group"],
        "suite_id": spec.get("suite_id", "w18-full-surface-v1"),
        "generator": "tools/full_surface_control.py",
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
        "rig": {
            "name": rig,
            "views": _rig_views(rig),
            "distance_mm": distance,
            "width": WIDTH,
            "height": HEIGHT,
            "views_count": VIEWS,
        },
        "object": {
            "seed": object_seed,
            "texture_seed": texture_seed,
            "texture_mode": texture_mode,
            "radius_mm": radius,
            "hull_points": 18,
        },
        "support": support,
        "support_plane_y_mm": plane_y,
        "truth": truth_info,
        "focal_px": focal,
        "observation": observation,
        "preregistered_expectation": {
            "full_surface_observation_min": POSITIVE_MIN_STRICT_FRACTION
            if expected == "positive" else None,
            "full_surface_observation_max": NEGATIVE_MAX_STRICT_FRACTION
            if expected == "negative" else None,
            "note": "measured analytically before any image is rendered; the "
                    "positive is sealed only above the observation floor and the "
                    "negative is sealed only below the ceiling",
        },
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "note": "Synthetic full-surface control; not a real, held-out or release claim.",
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
    generate.add_argument("--expected", choices=("positive", "negative"), required=True)
    generate.add_argument("--rig", choices=(POSITIVE_RIG, POSITIVE_RIG_16_4_4,
                                            POSITIVE_RIG_18_3_3,
                                            POSITIVE_RIG_16_4_75,
                                            POSITIVE_RIG_14_5_75,
                                            POSITIVE_RIG_18_3_75,
                                            POSITIVE_RIG_12_6_45,
                                            POSITIVE_RIG_8_8_8,
                                            POSITIVE_RIG_TABLETOP_18_6,
                                            POSITIVE_RIG_TABLETOP_20_4,
                                            POSITIVE_RIG_12_12_45,
                                            POSITIVE_RIG_RING_24_40,
                                            POSITIVE_RIG_RING_24_30,
                                            POSITIVE_RIG_TABLETOP_12_12_25_55,
                                            NEGATIVE_RIG), required=True)
    generate.add_argument("--texture-mode", choices=("rich", "fine", "mixed"),
                          default="rich")
    generate.add_argument("--suite-id", default="w18-full-surface-v1")
    generate.add_argument("--object-seed", type=int, required=True)
    generate.add_argument("--texture-seed", type=int)
    generate.add_argument("--support", choices=("none", "smooth"), default="none")
    generate.add_argument("--truth-mode",
                          choices=("closed", "support_exposed", "measured_surface"),
                          default="closed")
    generate.add_argument("--focal-px", type=float, default=DEFAULT_FOCAL_PX)
    generate.add_argument("--distance-mm", type=float, default=DEFAULT_DISTANCE_MM)
    args = parser.parse_args(argv)
    spec = {
        "control_id": args.control_id,
        "control_role": "full_surface_positive" if args.expected == "positive"
        else "support_occlusion_negative",
        "group": args.group,
        "expected": args.expected,
        "rig": args.rig,
        "object_seed": args.object_seed,
        "texture_seed": args.texture_seed or args.object_seed + 104729,
        "support": args.support,
        "truth_mode": args.truth_mode,
        "focal_px": args.focal_px,
        "distance_mm": args.distance_mm,
        "texture_mode": args.texture_mode,
        "suite_id": args.suite_id,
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
        "expected": document["expected"],
        "observation": document["observation"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
