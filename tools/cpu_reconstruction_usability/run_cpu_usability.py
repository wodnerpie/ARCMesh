#!/usr/bin/env python3
"""CPU reconstruction usability harness (see
Docs/07_validation/cpu-reconstruction-usability/PLAN.md).

Drives the shipped `arcmesh` binary (CPU only, `--device cpu`) on
hash-frozen synthetic captures whose analytic ground truth is known,
then independently re-derives mesh and depth quality in Python.
Ground truth is used for evaluation only; it never enters a
reconstruction argv (depth bounds come from each capture's declared
rig bounds, exactly as the acceptance harness supplied them, except
the labelled B5 diagnostic arm).

Exit codes: 0 = every selected scene ran and was audited (usable
gates are recorded in the output, not exit-determining here),
1 = a binary run or audit failed, 2 = precondition failure.

Usage:
  python tools/cpu_reconstruction_usability/run_cpu_usability.py \
      --exe <arcmesh.exe> --out <fresh-run-root> \
      [--scenes <captures-root>] [--only A1,A2] [--skip-box]
"""

import argparse
import collections
import hashlib
import json
import math
import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ONEAPI_BIN_DEFAULT = r"C:\Program Files (x86)\Intel\oneAPI\2026.1\bin"

# Pre-registered usable gate (PLAN.md; fixed before decisive runs).
USABLE = {
    "mean_max": 0.05,
    "p95_max": 0.10,
    "largest_face_fraction_min": 0.90,
    "components_max": 20,
    "volume_rel_max": 0.07,
}

SPHERE_VOLUME = 4.0 / 3.0 * math.pi
BOX_HALF = 0.8
BOX_VOLUME = 8.0 * BOX_HALF ** 3


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# Independent PLY audit (same semantics as src/geometry/mesh_audit.cpp)
# ---------------------------------------------------------------------------

def read_ply(path: Path):
    data = path.read_bytes()
    end = data.index(b"end_header\n") + len(b"end_header\n")
    head = data[:end].decode("ascii")
    nv = nf = None
    for line in head.splitlines():
        if line.startswith("element vertex"):
            nv = int(line.split()[-1])
        if line.startswith("element face"):
            nf = int(line.split()[-1])
    if nv is None or nf is None or "format binary_little_endian 1.0" not in head:
        raise ValueError(f"{path}: unexpected PLY header")
    verts = np.frombuffer(data, dtype="<f4", count=nv * 7, offset=end)
    verts = verts.reshape(nv, 7).astype(np.float64)
    face_bytes = data[end + nv * 28:]
    fdt = np.dtype([("count", "u1"), ("idx", "<u4", (3,))], align=False)
    if len(face_bytes) != nf * fdt.itemsize:
        raise ValueError(f"{path}: face payload size mismatch")
    faces_raw = np.frombuffer(face_bytes, dtype=fdt)
    if not np.all(faces_raw["count"] == 3):
        raise ValueError(f"{path}: non-triangle face present")
    faces = faces_raw["idx"].astype(np.int64)
    return verts, faces


def ply_audit(verts, faces):
    nv = len(verts)
    parent = list(range(nv))

    def find(x):
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    edges = {}
    used = np.zeros(nv, dtype=bool)
    repeated = 0
    for a, b, c in faces.tolist():
        if a == b or b == c or a == c:
            repeated += 1
            continue
        for x, y in ((a, b), (b, c), (c, a)):
            key = (x, y) if x < y else (y, x)
            fwd, bwd = edges.get(key, (0, 0))
            if x < y:
                fwd += 1
            else:
                bwd += 1
            edges[key] = (fwd, bwd)
            used[x] = used[y] = True
            ra, rb = find(x), find(y)
            if ra != rb:
                parent[rb] = ra
    boundary = nonmanifold = misoriented = 0
    for fwd, bwd in edges.values():
        total = fwd + bwd
        if total == 1:
            boundary += 1
        elif total == 2:
            if fwd == 2 or bwd == 2:
                misoriented += 1
        else:
            nonmanifold += 1
    comp_faces = collections.Counter()
    for a, b, c in faces.tolist():
        if a == b or b == c or a == c:
            continue
        comp_faces[find(a)] += 1
    largest = max(comp_faces.values()) if comp_faces else 0
    used_count = int(used.sum())
    return {
        "vertices": nv,
        "triangles": int(len(faces)),
        "edges": len(edges),
        "boundary_edges": boundary,
        "non_manifold_edges": nonmanifold,
        "misoriented_edges": misoriented,
        "repeated_index_triangles": repeated,
        "euler_characteristic": used_count - len(edges) + (len(faces) - repeated),
        "components": len(comp_faces),
        "largest_component_faces": largest,
        "largest_component_face_fraction": (largest / len(faces)) if len(faces) else 0.0,
        "components_le_8_faces": sum(1 for v in comp_faces.values() if v <= 8),
        "bounds_min": [float(v) for v in verts[:, :3].min(axis=0)] if nv else [],
        "bounds_max": [float(v) for v in verts[:, :3].max(axis=0)] if nv else [],
    }


def signed_volume(verts, faces):
    if len(faces) == 0:
        return 0.0
    a = verts[faces[:, 0], :3]
    b = verts[faces[:, 1], :3]
    c = verts[faces[:, 2], :3]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def surface_errors(shape, verts):
    p = verts[:, :3]
    if shape == "sphere":
        err = np.abs(np.linalg.norm(p, axis=1) - 1.0)
    elif shape == "box":
        q = np.abs(p) - BOX_HALF
        outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
        inside = np.minimum(q.max(axis=1), 0.0)
        err = np.abs(outside + inside)
    else:
        raise ValueError(shape)
    return err


def quantile(values, q):
    return float(np.quantile(values, q)) if len(values) else None


# ---------------------------------------------------------------------------
# Depth artifact parser (stage_artifacts.h; header variant auto-detected
# and validated against the payload length, since retained artifacts
# predate a header change).
# ---------------------------------------------------------------------------

def read_depth_artifact(path: Path):
    data = path.read_bytes()
    if data[:4] != b"AMDP":
        raise ValueError(f"{path}: bad depth magic")
    w, h = struct.unpack_from("<II", data, 24)
    count_expected = w * h
    chosen = None
    for n_pre in (8, 9):
        off = 36 + 8 * n_pre
        R = np.array(struct.unpack_from("<9d", data, off)).reshape(3, 3)
        off += 72
        t = np.array(struct.unpack_from("<3d", data, off))
        off += 24
        off += 8  # calibrationVersion
        scale, dmin, dmax = struct.unpack_from("<3d", data, off)
        off += 24
        off += 1  # rangeFromSparse
        count, = struct.unpack_from("<Q", data, off)
        off += 8
        if count != count_expected:
            continue
        if off + count * 41 + 8 != len(data):
            continue
        if not (0.0 < scale <= 1.0 and 0.0 < dmin < dmax):
            continue
        # Rotation rows must be (near-)unit for the right variant.
        if np.max(np.abs(np.linalg.norm(R, axis=1) - 1.0)) > 1e-6:
            continue
        fx, fy, cx, cy = struct.unpack_from("<4d", data, 36)
        payload = data[off:-8]
        dt = np.dtype([("depth", "<f8"), ("inv", "<f8"), ("cost", "<f8"),
                       ("second", "<f8"), ("plane", "<u4"), ("support", "<u4"),
                       ("valid", "u1")], align=False)
        arr = np.frombuffer(payload, dtype=dt)
        chosen = {
            "width": w, "height": h, "fx": fx, "fy": fy, "cx": cx, "cy": cy,
            "R": R, "t": t, "scale": scale, "arr": arr,
            "header_doubles_before_rotation": n_pre,
        }
        break
    if chosen is None:
        raise ValueError(f"{path}: no depth header variant validates")
    return chosen


def true_depths(shape, cam, w, h):
    """Camera-z depth of the first analytic hit per pixel (NaN if none)."""
    R, t = cam["R"], cam["t"]
    centre = -R.T @ t
    uu, vv = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    dirs = np.stack([(uu - cam["cx"]) / cam["fx"], (vv - cam["cy"]) / cam["fy"],
                     np.ones_like(uu)], axis=-1).reshape(-1, 3) @ R
    if shape == "sphere":
        oc = np.tile(centre, (len(dirs), 1))
        a = np.einsum("ij,ij->i", dirs, dirs)
        bq = 2.0 * np.einsum("ij,ij->i", dirs, oc)
        c = np.einsum("ij,ij->i", oc, oc) - 1.0
        disc = bq * bq - 4.0 * a * c
        hit = disc >= 0
        s = np.full(len(dirs), np.nan)
        s[hit] = (-bq[hit] - np.sqrt(disc[hit])) / (2.0 * a[hit])
        s[~(s > 0)] = np.nan
        return s
    if shape == "box":
        half = np.full(3, BOX_HALF)
        tmin = np.full(len(dirs), -np.inf)
        tmax = np.full(len(dirs), np.inf)
        for ax in range(3):
            d = dirs[:, ax]
            o = centre[ax]
            with np.errstate(divide="ignore", invalid="ignore"):
                t1 = (-half[ax] - o) / d
                t2 = (half[ax] - o) / d
            lo = np.minimum(t1, t2)
            hi = np.maximum(t1, t2)
            parallel = d == 0.0
            lo = np.where(parallel & ((o < -half[ax]) | (o > half[ax])), np.inf, lo)
            hi = np.where(parallel & ((o < -half[ax]) | (o > half[ax])), -np.inf, hi)
            tmin = np.maximum(tmin, lo)
            tmax = np.minimum(tmax, hi)
        hit = (tmax >= tmin) & (tmax > 0)
        s = np.where(hit, np.maximum(tmin, 0.0), np.nan)
        s[~(s > 0)] = np.nan
        return s
    raise ValueError(shape)


def depth_diagnostics(run_dir: Path, shape: str, voxel: float):
    """Aggregate depth error over the maps fusion consumed.

    Refined maps (depth-refined/) are used when present, else the raw
    sweep maps (depth/), matching the reconstruct stage graph.
    """
    refined2 = sorted((run_dir / "depth-refined2").glob("*.depth")) \
        if (run_dir / "depth-refined2").is_dir() else []
    refined = sorted((run_dir / "depth-refined").glob("*.depth")) \
        if (run_dir / "depth-refined").is_dir() else []
    raw = sorted((run_dir / "depth").glob("*.depth")) \
        if (run_dir / "depth").is_dir() else []
    files = refined2 if refined2 else refined if refined else raw
    if not files:
        return {"maps": 0, "source": "none"}
    inside_total = inside_valid = bg_valid = 0
    errs = []
    costs = []
    for path in files:
        cam = read_depth_artifact(path)
        arr, w, h = cam["arr"], cam["width"], cam["height"]
        true = true_depths(shape, cam, w, h)
        inside = np.isfinite(true)
        valid = arr["valid"].astype(bool)
        inside_total += int(inside.sum())
        inside_valid += int((valid & inside).sum())
        bg_valid += int((valid & ~inside).sum())
        sel = valid & inside
        if sel.any():
            errs.append(arr["depth"][sel] - true[sel])
            costs.append(arr["cost"][sel])
    if not errs:
        return {"maps": len(files), "source": "refined" if refined else "raw",
                "inside_total": inside_total, "inside_valid": 0, "bg_valid": bg_valid}
    err = np.concatenate(errs)
    aerr = np.abs(err)
    return {
        "maps": len(files),
        "source": "refined2" if refined2 else "refined" if refined else "raw",
        "inside_total": inside_total,
        "inside_valid": inside_valid,
        "inside_coverage": inside_valid / inside_total if inside_total else 0.0,
        "bg_valid": bg_valid,
        "err_mean_abs": float(aerr.mean()),
        "err_median_abs": float(np.median(aerr)),
        "err_p90_abs": float(np.quantile(aerr, 0.9)),
        "err_signed_mean": float(err.mean()),
        "frac_le_0.05": float(np.mean(aerr <= 0.05)),
        "frac_le_0.10": float(np.mean(aerr <= 0.10)),
        "frac_le_voxel": float(np.mean(aerr <= voxel)) if voxel > 0 else None,
        "frac_le_3voxel": float(np.mean(aerr <= 3.0 * voxel)) if voxel > 0 else None,
        "cost_mean_inside": float(np.concatenate(costs).mean()),
    }


# ---------------------------------------------------------------------------
# Harness driver
# ---------------------------------------------------------------------------

class Harness:
    def __init__(self, exe: Path, out: Path, scenes: Path, oneapi_bin: str):
        self.exe = exe
        self.out = out
        self.scenes = scenes
        self.env = dict(os.environ)
        self.env["PATH"] = oneapi_bin + os.pathsep + self.env.get("PATH", "")
        self.logs = out / "logs"
        self.counter = 0

    def run(self, case, args, timeout=1800):
        self.counter += 1
        self.logs.mkdir(parents=True, exist_ok=True)
        log = self.logs / f"{self.counter:03d}-{case}.txt"
        argv = [str(self.exe)] + [str(a) for a in args]
        try:
            proc = subprocess.run(argv, capture_output=True, text=True,
                                  env=self.env, timeout=timeout)
            rc, so, se = proc.returncode, proc.stdout, proc.stderr
        except subprocess.TimeoutExpired as exc:
            rc, so, se = -999, exc.stdout or "", (exc.stderr or "") + "\nTIMEOUT"
        log.write_text(f"argv: {' '.join(argv)}\nrc: {rc}\n--- stdout ---\n{so}\n"
                       f"--- stderr ---\n{se}\n", encoding="utf-8")
        return rc, so, se

    @staticmethod
    def json_of(stdout):
        text = stdout.strip()
        start = text.find("{")
        if start < 0:
            raise ValueError("no JSON object in stdout")
        return json.loads(text[start:])

    # ---- captures ------------------------------------------------------
    def scene_manifest(self, name: str, cap: Path):
        files = {}
        for p in sorted(cap.rglob("*")):
            if p.is_file():
                files[str(p.relative_to(cap))] = sha256_file(p)
        manifest = {"scene": name, "files": files}
        (self.scenes / f"{name}.manifest.json").write_text(
            json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        return manifest

    def verify_scene(self, name: str, cap: Path):
        mpath = self.scenes / f"{name}.manifest.json"
        if not mpath.is_file():
            return False
        manifest = json.loads(mpath.read_text())
        for rel, want in manifest["files"].items():
            p = cap / rel
            if not p.is_file() or sha256_file(p) != want:
                return False
        return True

    def sphere_capture(self, name, texture, cells, views):
        cap = self.scenes / name
        if cap.is_dir():
            if not self.verify_scene(name, cap):
                raise RuntimeError(f"existing capture {name} fails its manifest")
            return cap, json.loads((cap / "truth.json").read_text())
        rc, so, se = self.run(f"synth-{name}",
                              ["synth-capture", "--out", str(cap), "--shape", "sphere",
                               "--views", str(views), "--width", "256", "--height", "256",
                               "--resolution", "64", "--block", "8",
                               "--cells-per-unit", repr(float(cells)),
                               "--texture", texture, "--json"])
        if rc != 0:
            raise RuntimeError(f"synth-capture {name} rc={rc}: {se[:400]}")
        truth = json.loads((cap / "truth.json").read_text())
        self.scene_manifest(name, cap)
        return cap, truth

    def box_capture(self, name, texture, views=16, cells=8):
        cap = self.scenes / name
        if cap.is_dir():
            if not self.verify_scene(name, cap):
                raise RuntimeError(f"existing capture {name} fails its manifest")
            return cap, json.loads((cap / "truth.json").read_text())
        cap.mkdir(parents=True)
        (cap / "images").mkdir()
        (cap / "model").mkdir()
        truth = render_box_capture(cap, texture, views, cells)
        self.scene_manifest(name, cap)
        return cap, truth


# ---------------------------------------------------------------------------
# Python box rig: same Fibonacci/coverage formulas as
# arcmesh::syntheticCameras (src/geometry/raster.cpp), exact analytic
# ray-box rendering. Disclosed fixture (see PLAN.md).
# ---------------------------------------------------------------------------

def quat_from_rotation(R):
    trace = R[0, 0] + R[1, 1] + R[2, 2]
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2.0
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s,
             (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s,
             (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s,
             (R[1, 2] + R[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s,
             (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    n = math.sqrt(sum(v * v for v in q))
    return [v / n for v in q]


def splitmix64(x):
    """Vectorised splitmix64 finaliser over uint64 (numpy overflow defined)."""
    x = x + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def linear_to_srgb8(v):
    v = np.clip(v, 0.0, 1.0)
    srgb = np.where(v <= 0.0031308, 12.92 * v, 1.055 * np.power(v, 1.0 / 2.4) - 0.055)
    return np.round(srgb * 255.0).astype(np.uint8)


def render_box_capture(cap: Path, texture: str, views: int, cells: float):
    width = height = 256
    radius = math.sqrt(3.0) * BOX_HALF
    distance = 3.0 * radius
    coverage = 0.7
    focal = coverage * 0.5 * min(width, height) * math.sqrt(
        distance * distance / (radius * radius) - 1.0)
    golden = 2.39996322972865332
    centre = np.zeros(3)
    images_lines = []
    for view in range(views):
        fraction = (view + 0.5) / views
        cos_theta = 1.0 - 2.0 * fraction
        sin_theta = math.sqrt(max(0.0, 1.0 - cos_theta * cos_theta))
        phi = view * golden
        direction = np.array([sin_theta * math.cos(phi), cos_theta,
                              sin_theta * math.sin(phi)])
        eye = centre + direction * distance
        forward = centre - eye
        forward /= np.linalg.norm(forward)
        up = np.array([0.0, 1.0, 0.0])
        right = np.cross(forward, up)
        if np.linalg.norm(right) < 1e-6:
            right = np.cross(forward, np.array([1.0, 0.0, 0.0]))
        right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        R = np.stack([right, down, forward])
        t = -(R @ eye)
        cam = {"R": R, "t": t, "fx": focal, "fy": focal,
               "cx": 0.5 * width, "cy": 0.5 * height}
        depth = true_depths("box", cam, width, height).reshape(height, width)
        uu, vv = np.meshgrid(np.arange(width, dtype=np.float64),
                             np.arange(height, dtype=np.float64))
        rays_cam = np.stack([(uu - 0.5 * width) / focal,
                             (vv - 0.5 * height) / focal, np.ones_like(uu)], axis=-1)
        rays = rays_cam @ R
        hit = np.isfinite(depth)
        points = eye[None, None, :] + rays * np.where(hit, depth, 0.0)[:, :, None]
        albedo = np.zeros((height, width))
        s = float(cells)
        if texture == "checker":
            parity = (np.floor(points[:, :, 0] * s) + np.floor(points[:, :, 1] * s))
            dark = np.mod(parity, 2.0) != 0
            value = np.where(dark, 0.1, 0.9)
            modulation = 0.05 * np.sin(2.0 * math.pi * 2.0 *
                                       (points[:, :, 0] + points[:, :, 1]))
            albedo = np.clip(value + modulation, 0.0, 1.0)
        elif texture == "hash":
            cell = np.floor(points * s).astype(np.int64)
            hval = np.zeros(cell.shape[:2], dtype=np.uint64)
            for ax in range(3):
                hval = splitmix64(hval ^ splitmix64(
                    cell[:, :, ax].astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)))
            albedo = 0.1 + 0.8 * (hval >> np.uint64(11)).astype(np.float64) \
                * (1.0 / 9007199254740992.0)
        else:
            raise ValueError(texture)
        albedo = np.where(hit, albedo, 0.0)
        img8 = linear_to_srgb8(albedo)
        rgb = np.stack([img8, img8, img8], axis=-1)
        name = f"view-{view + 1:03d}.png"
        Image.fromarray(rgb).save(cap / "images" / name)
        q = quat_from_rotation(R)
        images_lines.append(
            f"{view + 1} {q[0]:.17g} {q[1]:.17g} {q[2]:.17g} {q[3]:.17g} "
            f"{t[0]:.17g} {t[1]:.17g} {t[2]:.17g} 1 {name}\n\n")
    (cap / "model" / "cameras.txt").write_text(
        "# Camera list with one line of data per camera:\n"
        "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n"
        "# Number of cameras: 1\n"
        f"1 PINHOLE {width} {height} {focal:.17g} {focal:.17g} "
        f"{0.5 * width:.17g} {0.5 * height:.17g}\n", encoding="utf-8")
    (cap / "model" / "images.txt").write_text(
        "# Image list with two lines of data per image:\n"
        f"#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n"
        f"#   POINTS2D[] as (X, Y, POINT3D_ID)\n"
        f"# Number of images: {views}, mean observations per image: 0\n"
        + "".join(images_lines), encoding="utf-8")
    (cap / "model" / "points3D.txt").write_text(
        "# 3D point list with one line of data per point:\n"
        "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n"
        "# Number of points: 0\n", encoding="utf-8")
    margin = 0.25 * radius + 0.1
    truth = {
        "schema_version": 1, "kind": "arcmesh_synth_truth", "shape": "box",
        "parameters": "half extents 0.8 0.8 0.8 (python ray-box fixture)",
        "analytic_truth": {"kind": "box", "centre": [0, 0, 0],
                           "half_extents": [BOX_HALF] * 3},
        "declared_depth_bounds": {
            "min": distance - radius - margin, "max": distance + radius + margin,
            "derived_from": "capture rig: camera distance minus/plus bounding "
                            "radius plus margin (synth.cpp formula)"},
        "views": views, "image": {"width": width, "height": height},
        "cells_per_unit": cells, "texture": texture,
        "model": "model/ (cameras.txt PINHOLE, images.txt poses, "
                 "points3D.txt empty)",
        "images": "images/",
    }
    (cap / "truth.json").write_text(json.dumps(truth) + "\n", encoding="utf-8")
    return truth


# ---------------------------------------------------------------------------
# Scene matrix (frozen in PLAN.md)
# ---------------------------------------------------------------------------

def base_recon_args(cap, truth, run_dir, extra=(), geometry_only=True, freeze=False):
    b = truth["declared_depth_bounds"]
    argv = ["reconstruct", "--model", str(cap / "model"), "--images",
            str(cap / "images"), "--run", str(run_dir), "--device", "cpu",
            "--planes", "64", "--patch", "2", "--min-support", "1",
            "--sources-per-view", "2", "--scale", "0.25",
            "--depth-min", repr(float(b["min"])), "--depth-max",
            repr(float(b["max"])), "--json"]
    if geometry_only:
        argv.insert(1, "--geometry-only")
    if freeze:
        argv += ["--freeze", str(run_dir.parent / "baseline.json"), "--atlas", "1024"]
    return argv + list(extra)


SCENES = [
    # id, kind, capture kwargs, recon extra, geometry_only, freeze
    ("A1", "sphere", dict(name="sphere-checker8-v8", texture="checker", cells=8, views=8),
     (), False, True),
    ("A2", "sphere", dict(name="sphere-hash8-v8", texture="hash", cells=8, views=8),
     (), True, False),
    ("A3", "sphere", dict(name="sphere-checker8-v32", texture="checker", cells=8, views=32),
     (), True, False),
    ("A4", "sphere", dict(name="sphere-hash8-v32", texture="hash", cells=8, views=32),
     (), True, False),
    ("B1", "sphere", dict(name="sphere-checker8-v8", texture="checker", cells=8, views=8),
     ("--scale", "1.0"), True, False),
    ("B2", "sphere", dict(name="sphere-checker8-v8", texture="checker", cells=8, views=8),
     ("--planes", "256"), True, False),
    ("B3", "sphere", dict(name="sphere-checker8-v8", texture="checker", cells=8, views=8),
     ("--patch", "4"), True, False),
    ("B4", "sphere", dict(name="sphere-checker8-v8", texture="checker", cells=8, views=8),
     ("--sources-per-view", "7"), True, False),
    ("B5", "sphere", dict(name="sphere-checker8-v8", texture="checker", cells=8, views=8),
     ("--depth-min", "2.0", "--depth-max", "4.0"), True, False),
    ("B6", "sphere", dict(name="sphere-checker2-v8", texture="checker", cells=2, views=8),
     (), True, False),
    ("B7", "sphere", dict(name="sphere-checker8-v8", texture="checker", cells=8, views=8),
     ("--refine", "4"), True, False),
    ("B8", "sphere", dict(name="sphere-checker8-v8", texture="checker", cells=8, views=8),
     ("--sources-per-view", "7", "--min-support", "2"), True, False),
    ("C1", "box", dict(name="box-checker8-v16", texture="checker", views=16, cells=8),
     (), True, False),
    ("C2", "box", dict(name="box-hash8-v16", texture="hash", views=16, cells=8),
     (), True, False),
]


def override(argv, additions):
    """Apply `--flag value` additions by replacing earlier occurrences."""
    out = list(argv)
    skip = set()
    add_flags = set()
    it = iter(range(0, len(additions), 2))
    for i in it:
        add_flags.add(additions[i])
    result = []
    i = 0
    while i < len(out):
        if out[i] in add_flags:
            i += 2  # skip flag + its value
            continue
        result.append(out[i])
        i += 1
    return result + list(additions)


def usable_gate(metrics):
    checks = {
        "mean": metrics["err_mean"] <= USABLE["mean_max"],
        "p95": metrics["err_p95"] <= USABLE["p95_max"],
        "largest": metrics["largest_component_face_fraction"]
        >= USABLE["largest_face_fraction_min"],
        "components": metrics["components"] <= USABLE["components_max"],
        "volume": abs(metrics["volume_rel_err"]) <= USABLE["volume_rel_max"],
    }
    return all(checks.values()), checks


def audit_scene(h: Harness, scene_id, shape, cap, truth, extra, geometry_only,
                freeze, out_root: Path):
    run_dir = out_root / scene_id / "run"
    if run_dir.exists():
        raise RuntimeError(f"run dir already exists (refusing to reuse): {run_dir}")
    argv = base_recon_args(cap, truth, run_dir, geometry_only=geometry_only,
                           freeze=freeze)
    if extra:
        argv = override(argv, extra)
    # --geometry-only must not combine with --freeze handling above.
    rc, so, se = h.run(f"recon-{scene_id}", argv, timeout=1800)
    entry = {"scene": scene_id, "shape": shape, "argv": argv, "rc": rc,
             "capture": str(cap)}
    if rc != 0:
        entry["error"] = se[:2000] or so[:2000]
        try:
            entry["report"] = h.json_of(so)
        except Exception:
            pass
        return entry
    try:
        report = h.json_of(so)
    except Exception as exc:
        entry["error"] = f"report JSON parse: {exc}"
        return entry
    entry["report_ok"] = report.get("ok")
    entry["stages"] = {s["name"]: s["status"] for s in report.get("stages", [])}
    mesh_path = run_dir / "mesh.ply"
    if not mesh_path.is_file():
        entry["error"] = "no mesh.ply"
        return entry
    verts, faces = read_ply(mesh_path)
    audit = ply_audit(verts, faces)
    vol = signed_volume(verts, faces)
    analytic_vol = SPHERE_VOLUME if shape == "sphere" else BOX_VOLUME
    err = surface_errors(shape, verts)
    metrics = {
        "vertices": audit["vertices"], "triangles": audit["triangles"],
        "components": audit["components"],
        "largest_component_face_fraction": audit["largest_component_face_fraction"],
        "boundary_edges": audit["boundary_edges"],
        "non_manifold_edges": audit["non_manifold_edges"],
        "signed_volume": vol,
        "volume_rel_err": (vol - analytic_vol) / analytic_vol,
        "err_mean": float(err.mean()), "err_median": float(np.median(err)),
        "err_p90": float(np.quantile(err, 0.9)),
        "err_p95": float(np.quantile(err, 0.95)),
        "err_max": float(err.max()),
        "frac_le_0.05": float(np.mean(err <= 0.05)),
        "frac_le_0.10": float(np.mean(err <= 0.10)),
        "bounds_min": audit["bounds_min"], "bounds_max": audit["bounds_max"],
        "mesh_sha256": sha256_file(mesh_path),
    }
    ok_gate, checks = usable_gate(metrics)
    metrics["usable"] = ok_gate
    metrics["usable_checks"] = checks
    entry["metrics"] = metrics
    voxel = 0.0
    vpath = run_dir / "voxel.json"
    if vpath.is_file():
        try:
            voxel = float(json.loads(vpath.read_text()).get("used", 0.0))
        except Exception:
            voxel = 0.0
    entry["voxel_used"] = voxel
    try:
        entry["depth"] = depth_diagnostics(run_dir, shape, voxel)
    except Exception as exc:
        entry["depth_error"] = str(exc)
    tex_path = run_dir / "texture.json"
    if tex_path.is_file():
        try:
            tex = json.loads(tex_path.read_text())
            m = tex.get("metrics", {})
            entry["texture_metrics"] = {
                "coverage": m.get("triangle_coverage_fraction"),
                "seam_mean": m.get("seam_error_mean"),
                "sharpness": m.get("sharpness_ratio"),
            }
        except Exception:
            pass
    entry["audit_json"] = audit
    return entry


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scenes", default=None)
    ap.add_argument("--oneapi-bin", default=ONEAPI_BIN_DEFAULT)
    ap.add_argument("--only", default=None)
    ap.add_argument("--skip-box", action="store_true")
    args = ap.parse_args()

    exe = Path(args.exe)
    out = Path(args.out)
    scenes = Path(args.scenes) if args.scenes else out.parent / "scenes"
    if not exe.is_file():
        print(f"PREFLIGHT-FAIL executable missing: {exe}")
        return 2
    if out.exists() and any(out.iterdir()):
        print(f"PREFLIGHT-FAIL output root already exists and is not empty: {out}")
        return 2
    out.mkdir(parents=True, exist_ok=True)
    scenes.mkdir(parents=True, exist_ok=True)
    h = Harness(exe, out, scenes, args.oneapi_bin)

    only = None
    if args.only:
        only = {s.strip() for s in args.only.split(",") if s.strip()}
    selected = [s for s in SCENES
                if (only is None or s[0] in only)
                and not (args.skip_box and s[1] == "box")]

    results = {
        "exe": str(exe), "exe_sha256": sha256_file(exe),
        "scenes": {}, "usable_gate": USABLE,
    }
    for scene_id, shape, cap_kwargs, extra, geometry_only, freeze in selected:
        print(f"=== {scene_id} ({shape}) ===", flush=True)
        if shape == "sphere":
            cap, truth = h.sphere_capture(**cap_kwargs)
        else:
            cap, truth = h.box_capture(**cap_kwargs)
        entry = audit_scene(h, scene_id, shape, cap, truth, extra,
                             geometry_only, freeze, out)
        results["scenes"][scene_id] = entry
        if "metrics" in entry:
            m = entry["metrics"]
            d = entry.get("depth", {})
            print(f"  usable={m['usable']} mean={m['err_mean']:.4f} "
                  f"p95={m['err_p95']:.4f} max={m['err_max']:.4f} "
                  f"comp={m['components']} largest={m['largest_component_face_fraction']:.3f} "
                  f"volrel={m['volume_rel_err']:.4f} voxel={entry.get('voxel_used')}")
            if d:
                print(f"  depth: in_cov={d.get('inside_coverage')} "
                      f"med={d.get('err_median_abs')} "
                      f"frac<=0.1={d.get('frac_le_0.10')} bg={d.get('bg_valid')}")
        else:
            print(f"  FAILED rc={entry.get('rc')} err={str(entry.get('error'))[:300]}")
        results_path = out / "results.json"
        results_path.write_text(json.dumps(results, indent=1, sort_keys=True) + "\n",
                                encoding="utf-8")

    # Summary table (markdown) regenerated at the end of every run.
    lines = ["# CPU reconstruction usability — scene summary", "",
             f"Binary: `{exe}` sha256 `{results['exe_sha256']}`", "",
             "| scene | usable | mean | p95 | max | comp | largest | vol rel | depth med | depth ≤0.1 | bg valid |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for scene_id in [s[0] for s in selected]:
        e = results["scenes"][scene_id]
        m = e.get("metrics")
        d = e.get("depth", {})
        if m:
            lines.append(
                f"| {scene_id} | {m['usable']} | {m['err_mean']:.4f} | "
                f"{m['err_p95']:.4f} | {m['err_max']:.4f} | {m['components']} | "
                f"{m['largest_component_face_fraction']:.3f} | "
                f"{m['volume_rel_err']:.4f} | {d.get('err_median_abs')} | "
                f"{d.get('frac_le_0.10')} | {d.get('bg_valid')} |")
        else:
            lines.append(f"| {scene_id} | RUN-FAILED | | | | | | | | | |")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    failed = [sid for sid, e in results["scenes"].items() if "metrics" not in e]
    print(f"done: {len(results['scenes']) - len(failed)}/{len(results['scenes'])} scenes audited")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
