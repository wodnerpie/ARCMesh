#!/usr/bin/env python3
"""Generate one fresh synthetic CPU-qualification RGB fixture.

The fixture is a rigid analytic sphere carrying a continuous bandlimited 3D
albedo field.  It is rendered by exact camera-ray/sphere intersection with a
fixed world-space light from 24 cameras at overlapping baselines.  The same
world-space albedo point is projected into every view, so local image patterns
are stable and non-repeating across the whole surface.  This avoids the
periodic/ambiguous checker or view-hash textures that starve SIFT matching.

The inference root contains only images and an ordered frame list.  Camera
poses and the analytic truth mesh are written separately under ``evaluation/``
and are never given to the CPU stage executor.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

from artifact_identity import canonical_json, sha256_file, tree_digest  # noqa: E402

SCHEMA_DEFINITION = "arcmesh-synthetic-cpu-qualification-fixture-v1"


def sphere_mesh(radius: float, rings: int = 48, segments: int = 96):
    vertices = [(0.0, radius, 0.0)]
    for ring in range(1, rings):
        phi = math.pi * ring / rings
        y = radius * math.cos(phi)
        r = radius * math.sin(phi)
        for segment in range(segments):
            theta = 2.0 * math.pi * segment / segments
            vertices.append((r * math.cos(theta), y, r * math.sin(theta)))
    vertices.append((0.0, -radius, 0.0))
    triangles = []
    for segment in range(segments):
        a = 1 + segment
        b = 1 + (segment + 1) % segments
        triangles.append((0, a, b))
    for ring in range(rings - 2):
        base = 1 + ring * segments
        below = base + segments
        for segment in range(segments):
            a = base + segment
            b = base + (segment + 1) % segments
            c = below + (segment + 1) % segments
            d = below + segment
            triangles.append((a, b, c))
            triangles.append((a, c, d))
    last = len(vertices) - 1
    base = 1 + (rings - 2) * segments
    for segment in range(segments):
        a = base + segment
        b = base + (segment + 1) % segments
        triangles.append((last, b, a))
    return np.array(vertices, dtype=np.float64), np.array(triangles, dtype=np.int64)


class BandlimitedField:
    """A deterministic sum of 3D plane waves, normalized on the sphere."""

    def __init__(self, seed: int, waves: int = 24, frequency_range=(4.0, 12.0)):
        rng = np.random.default_rng(seed)
        directions = rng.normal(size=(waves, 3))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        self.wave_numbers = directions * rng.uniform(*frequency_range, size=(waves, 1))
        self.phases = rng.uniform(0.0, 2.0 * math.pi, size=waves)
        self.amplitudes = rng.uniform(0.08, 0.20, size=waves)
        probe = rng.normal(size=(4096, 3))
        probe /= np.linalg.norm(probe, axis=1, keepdims=True)
        values = self(probe)
        scale = float(np.std(values))
        self.amplitudes /= scale if scale > 0 else 1.0

    def __call__(self, points: np.ndarray) -> np.ndarray:
        phases = 2.0 * math.pi * (points @ self.wave_numbers.T) + self.phases
        return np.sin(phases) @ self.amplitudes


def look_at(eye: np.ndarray, target: np.ndarray):
    forward = target - eye
    forward /= np.linalg.norm(forward)
    up = np.array([0.0, 1.0, 0.0])
    if abs(float(np.dot(forward, up))) > 0.99:
        up = np.array([1.0, 0.0, 0.0])
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    rotation = np.vstack([right, down, forward])
    translation = -rotation @ eye
    return rotation, translation


def render_view(radius: float, field: BandlimitedField, second: BandlimitedField,
                eye: np.ndarray, width: int, height: int, focal: float,
                supersample: int = 2) -> np.ndarray:
    big_w, big_h = width * supersample, height * supersample
    fx = fy = focal * supersample
    cx, cy = big_w / 2.0, big_h / 2.0
    rotation, _ = look_at(eye, np.zeros(3))
    xs, ys = np.meshgrid(np.arange(big_w) + 0.5, np.arange(big_h) + 0.5)
    dx = (xs - cx) / fx
    dy = (ys - cy) / fy
    directions_camera = np.stack([dx, dy, np.ones_like(dx)], axis=-1)
    directions_world = directions_camera @ rotation
    a = np.sum(directions_world * directions_world, axis=-1)
    b = 2.0 * (directions_world @ eye)
    c = float(np.dot(eye, eye)) - radius * radius
    discriminant = b * b - 4.0 * a * c
    hit = discriminant > 0.0
    t = np.full_like(a, np.inf)
    sqrt_disc = np.sqrt(np.maximum(discriminant, 0.0))
    near = (-b - sqrt_disc) / (2.0 * a)
    far = (-b + sqrt_disc) / (2.0 * a)
    t = np.where(near > 0.0, near, far)
    hit &= t > 0.0
    points = eye + directions_world * t[..., None]
    normalized = points / radius
    value = field(normalized)
    value2 = second(normalized)
    # High-contrast thresholded bands give SIFT many stable corners and
    # regions; the underlying fields remain bandlimited and world-fixed.
    base = np.where(value > 0.0, 0.88, 0.12)
    base = np.where(np.abs(value) < 0.08, 0.50, base)
    color = np.stack([
        base * (1.00 + 0.08 * np.sign(value2)),
        base * (0.92 + 0.06 * np.sign(value)),
        base * (0.84 - 0.06 * np.sign(value2)),
    ], axis=-1)
    normal = normalized
    light = np.array([0.30, 0.80, 0.52])
    light /= np.linalg.norm(light)
    shade = 0.55 + 0.45 * np.maximum(0.0, normal @ light)
    color *= shade[..., None]
    color[~hit] = 0.0
    if supersample > 1:
        color = color.reshape(height, supersample, width, supersample, 3).mean(axis=(1, 3))
    return np.clip(np.rint(color * 255.0), 0, 255).astype(np.uint8)



def box_mesh(half_extents):
    hx, hy, hz = half_extents
    vertices = np.array([
        [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
        [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz],
    ], dtype=np.float64)
    triangles = np.array([
        [0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6],
        [0, 4, 5], [0, 5, 1], [1, 5, 6], [1, 6, 2],
        [2, 6, 7], [2, 7, 3], [3, 7, 4], [3, 4, 0],
    ], dtype=np.int64)
    return vertices, triangles


def render_box_view(half_extents, field, second, eye, width, height, focal,
                    supersample=2):
    big_w, big_h = width * supersample, height * supersample
    fx = fy = focal * supersample
    cx, cy = big_w / 2.0, big_h / 2.0
    rotation, _ = look_at(eye, np.zeros(3))
    xs, ys = np.meshgrid(np.arange(big_w) + 0.5, np.arange(big_h) + 0.5)
    dx = (xs - cx) / fx
    dy = (ys - cy) / fy
    directions_camera = np.stack([dx, dy, np.ones_like(dx)], axis=-1)
    directions_world = directions_camera @ rotation
    half = np.asarray(half_extents, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        t0 = (-half - eye) / directions_world
        t1 = (half - eye) / directions_world
    tmin = np.max(np.minimum(t0, t1), axis=-1)
    tmax = np.min(np.maximum(t0, t1), axis=-1)
    hit = (tmax >= np.maximum(tmin, 0.0)) & (tmin > 0.0)
    t = tmin
    points = eye + directions_world * t[..., None]
    normalized = points / np.max(half)
    value = field(normalized)
    value2 = second(normalized)
    # High-contrast thresholded bands give SIFT many stable corners and
    # regions; the underlying fields remain bandlimited and world-fixed.
    base = np.where(value > 0.0, 0.88, 0.12)
    base = np.where(np.abs(value) < 0.08, 0.50, base)
    color = np.stack([
        base * (1.00 + 0.08 * np.sign(value2)),
        base * (0.92 + 0.06 * np.sign(value)),
        base * (0.84 - 0.06 * np.sign(value2)),
    ], axis=-1)
    # Normal from the dominant slab.
    scaled = points / half
    axis = np.argmax(np.abs(scaled), axis=-1)
    normal = np.zeros_like(points)
    for index in range(3):
        mask = axis == index
        normal[..., index] = np.where(mask, np.sign(points[..., index]), 0.0)
    light = np.array([0.30, 0.80, 0.52])
    light /= np.linalg.norm(light)
    shade = 0.55 + 0.45 * np.maximum(0.0, normal @ light)
    color *= shade[..., None]
    color[~hit] = 0.0
    if supersample > 1:
        color = color.reshape(height, supersample, width, supersample, 3).mean(axis=(1, 3))
    return np.clip(np.rint(color * 255.0), 0, 255).astype(np.uint8)



def random_hull(seed: int, radius: float, count: int = 16):
    from scipy.spatial import ConvexHull
    rng = np.random.default_rng(seed + 424242)
    points = rng.normal(size=(count, 3))
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    points *= rng.uniform(0.55, 1.0, size=(count, 1))
    points *= np.array([1.0, 0.85, 0.65])
    points *= radius / np.max(np.linalg.norm(points, axis=1))
    hull = ConvexHull(points)
    vertices = points[hull.vertices]
    remap = {int(old): int(new) for new, old in enumerate(hull.vertices)}
    triangles = []
    normals = []
    offsets = []
    for simplex in hull.simplices:
        a, b, c = (int(index) for index in simplex)
        tri = (remap[a], remap[b], remap[c])
        normal = np.cross(vertices[tri[1]] - vertices[tri[0]],
                          vertices[tri[2]] - vertices[tri[0]])
        normal /= np.linalg.norm(normal)
        centroid = (vertices[tri[0]] + vertices[tri[1]] + vertices[tri[2]]) / 3.0
        if np.dot(normal, centroid) < 0:
            normal = -normal
            tri = (tri[0], tri[2], tri[1])
        triangles.append(tri)
        normals.append(normal)
        offsets.append(float(np.dot(normal, vertices[tri[0]])))
    return vertices, np.array(triangles, dtype=np.int64), np.array(normals), np.array(offsets)


def render_hull_view(vertices, normals, offsets, field, second, eye, width, height,
                     focal, supersample=2):
    big_w, big_h = width * supersample, height * supersample
    fx = fy = focal * supersample
    cx, cy = big_w / 2.0, big_h / 2.0
    rotation, _ = look_at(eye, np.zeros(3))
    xs, ys = np.meshgrid(np.arange(big_w) + 0.5, np.arange(big_h) + 0.5)
    dx = (xs - cx) / fx
    dy = (ys - cy) / fy
    directions_camera = np.stack([dx, dy, np.ones_like(dx)], axis=-1)
    directions_world = directions_camera @ rotation
    # Convex half-space entry: n.x <= offset, normals outward.
    denom = directions_world @ normals.T
    numer = offsets[None, None, :] - (eye @ normals.T)[None, None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        t_planes = numer / denom
    entering = denom < -1e-12
    t_enter = np.max(np.where(entering, t_planes, -np.inf), axis=-1)
    hit = np.isfinite(t_enter) & (t_enter > 0.0)
    points = eye + directions_world * t_enter[..., None]
    inside = np.all(points @ normals.T <= offsets[None, None, :] + 1e-6, axis=-1)
    hit &= inside
    face = np.argmax(np.where(entering, t_planes, -np.inf), axis=-1)
    normal = normals[face]
    normalized = points / float(np.max(np.linalg.norm(vertices, axis=1)))
    value = field(normalized)
    value2 = second(normalized)
    # High-contrast thresholded bands give SIFT many stable corners and
    # regions; the underlying fields remain bandlimited and world-fixed.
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
        color = color.reshape(height, supersample, width, supersample, 3).mean(axis=(1, 3))
    return np.clip(np.rint(color * 255.0), 0, 255).astype(np.uint8)


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_ply(path: Path, vertices, triangles) -> None:
    from score_w2_mesh import write_ply as score_write_ply
    score_write_ply(str(path), [tuple(float(value) for value in row) for row in vertices],
                    [tuple(int(value) for value in face) for face in triangles])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("generate", nargs="?")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--fixture-id", default="hull-bandlimited-arc24-v1")
    parser.add_argument("--views", type=int, default=24)
    parser.add_argument("--elevation-rings", type=int, default=1)
    parser.add_argument("--arc-degrees", type=float, default=160.0)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--radius-mm", type=float, default=75.0,
                        help="bounding radius of the asymmetric hull")
    parser.add_argument("--hull-points", type=int, default=16)
    parser.add_argument("--distance-factor", type=float, default=4.0)
    parser.add_argument("--rings", type=int, default=48)
    parser.add_argument("--segments", type=int, default=96)
    parser.add_argument("--seed", type=int, default=20261208)
    args = parser.parse_args(argv)
    out = args.out.resolve()
    if out.exists():
        parser.error(f"refusing to overwrite an existing fixture root: {out}")
    if args.views < 6 or args.width < 128 or args.height < 128:
        parser.error("views must be >= 6 and images at least 128x128")
    out.mkdir(parents=True)
    vertices, triangles, normals, offsets = random_hull(
        args.seed, args.radius_mm, args.hull_points)
    bounding_radius = float(np.max(np.linalg.norm(vertices, axis=1)))
    field = BandlimitedField(args.seed)
    second = BandlimitedField(args.seed + 7919)
    input_root = out / "input"
    images = input_root / "images"
    images.mkdir(parents=True)
    distance = args.distance_factor * bounding_radius
    coverage = 0.68
    focal = coverage * 0.5 * min(args.width, args.height) * math.sqrt(
        args.distance_factor ** 2 - 1.0)
    centers = []
    rotations = []
    frames = []
    rings = max(1, args.elevation_rings)
    per_ring = args.views // rings
    elevations = [0.0, 28.0] if rings == 2 else [
        28.0 * index / max(1, rings - 1) for index in range(rings)]
    for index in range(args.views):
        ring = min(rings - 1, index // per_ring) if per_ring else 0
        local = index % max(1, per_ring)
        arc = math.radians(args.arc_degrees)
        if abs(args.arc_degrees - 360.0) < 1e-9:
            azimuth = arc * local / max(1, per_ring) + 0.17
        else:
            azimuth = -0.5 * arc + arc * local / max(1, per_ring - 1) + 0.17
        elevation = math.radians(elevations[ring] + 3.0 * math.sin(
            2.0 * math.pi * 2.0 * (index % max(1, per_ring)) / max(1, per_ring)))
        eye = np.array([
            distance * math.cos(elevation) * math.cos(azimuth),
            distance * math.sin(elevation),
            distance * math.cos(elevation) * math.sin(azimuth),
        ])
        rotation, _ = look_at(eye, np.zeros(3))
        image = render_hull_view(vertices, normals, offsets, field, second, eye,
                                 args.width, args.height, focal)
        name = f"view-{index + 1:03d}.png"
        Image.fromarray(image).save(images / name)
        frames.append(name)
        centers.append([float(value) for value in eye])
        rotations.append([[float(rotation[j, i]) for j in range(3)] for i in range(3)])
    write_json(input_root / "frames.json", frames)
    write_json(input_root / "align.json", {
        "schema": "cpu-qualification-align-v1",
        "fixture_id": args.fixture_id,
        "units": "millimetres; no poses or truth are supplied to inference",
    })
    evaluation = out / "evaluation"
    reference = {
        "schema": "arcmesh-control-reference-frame-v1",
        "selected_frames": frames,
        "reference_focal_px": focal,
        "reference_principal_point_px": [args.width / 2.0, args.height / 2.0],
        "camera_centers_mm": centers,
        "camera_rotation_camera_to_world": rotations,
        "units": "millimetres",
    }
    write_json(evaluation / "reference-cameras.json", reference)
    truth = evaluation / "truth.ply"
    write_ply(truth, vertices, triangles)
    from benchmark_profile import load_profile
    profile, _ = load_profile(args.profile.resolve())
    definition = {
        "schema": SCHEMA_DEFINITION,
        "kind": "synthetic",
        "real_execution_enabled": False,
        "fixture_id": args.fixture_id,
        "predeclared_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "generator": "tools/synthetic_cpu_fixture.py",
        "generator_sha256": sha256_file(Path(__file__).resolve()),
        "profile": {"path": str(args.profile.resolve()),
                    "sha256": sha256_file(args.profile.resolve())},
        "stage_template_sha256": hashlib.sha256(
            canonical_json(profile["stages"]).encode("utf-8")).hexdigest(),
        "camera_gates": profile["camera_admission"]["gates"],
        "surface": {"tau_mm": 5.0, "cap_mm": 30.0,
                    "truth": "analytic asymmetric convex hull; evaluation only"},
        "input": {"root": str(input_root), "images": "images", "frames": "frames.json",
                  "frames_sha256": hashlib.sha256(
                      canonical_json(frames).encode("utf-8")).hexdigest(),
                  "tree_sha256": tree_digest(input_root)},
        "evaluation": {"reference": str(evaluation / "reference-cameras.json"),
                       "reference_sha256": sha256_file(evaluation / "reference-cameras.json"),
                       "truth": str(truth), "truth_sha256": sha256_file(truth)},
        "geometry": {"shape": "analytic_asymmetric_convex_hull",
                     "bounding_radius_mm": bounding_radius,
                     "hull_points": args.hull_points,
                     "truth_vertices": int(len(vertices)),
                     "truth_triangles": int(len(triangles)),
                     "texture": "continuous bandlimited 3D albedo (24 plane waves), "
                                "physically projected, fixed world light"},
        "rig": {"views": args.views, "width": args.width, "height": args.height,
                "focal_px": focal, "distance_mm": distance,
                "elevation_rings_deg": elevations,
                "arc_degrees": args.arc_degrees,
                "azimuth_step_deg": args.arc_degrees / max(1, per_ring)},
        "seed": args.seed,
    }
    definition["definition_sha256"] = hashlib.sha256(
        canonical_json(definition).encode("utf-8")).hexdigest()
    write_json(out / "fixture" / "definition.json", definition)
    print(json.dumps({"decision": "generated", "fixture": str(out),
                      "definition": str(out / "fixture" / "definition.json"),
                      "input_tree_sha256": definition["input"]["tree_sha256"],
                      "views": args.views}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
