"""W72 fresh synthetic DEV fixture generator (evaluation only).

Builds a two-component synthetic mesh (main sphere + separated small sphere),
a COLMAP text model (one RADIAL camera, 12 views with permuted ids), and
original RGB PNGs rendered from those cameras with the production distortion
convention (xd = x*(1+k1*r^2), pixel-centre coordinates). Everything is
generated from scratch under the caller's fresh W72 root; no retained input
is read. Used ONLY to develop/test the W72 harness before the freeze.

Usage: python tools/w72_make_fixture.py --out D:/ARCMesh/W72-diag-20261212/fixture1
"""

import argparse
import json
import math
import os
import struct

import numpy as np
from PIL import Image


def icosphere(radius, center, subdiv):
    t = (1.0 + math.sqrt(5.0)) / 2.0
    verts = [
        (-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0),
        (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
        (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1),
    ]
    faces = [
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ]
    verts = [np.array(v, dtype=np.float64) for v in verts]
    verts = [v / np.linalg.norm(v) * radius + np.array(center) for v in verts]
    for _ in range(subdiv):
        cache = {}
        new_faces = []

        def midpoint(a, b):
            key = (min(a, b), max(a, b))
            if key in cache:
                return cache[key]
            m = (verts[a] + verts[b]) * 0.5
            m = (m - np.array(center))
            m = m / np.linalg.norm(m) * radius + np.array(center)
            verts.append(m)
            cache[key] = len(verts) - 1
            return cache[key]

        for a, b, c in faces:
            ab = midpoint(a, b)
            bc = midpoint(b, c)
            ca = midpoint(c, a)
            new_faces += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = new_faces
    return verts, faces


def rot_to_quat(R):
    tr = R[0][0] + R[1][1] + R[2][2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (R[2][1] - R[1][2]) / s
        qy = (R[0][2] - R[2][0]) / s
        qz = (R[1][0] - R[0][1]) / s
    elif R[0][0] > R[1][1] and R[0][0] > R[2][2]:
        s = math.sqrt(1.0 + R[0][0] - R[1][1] - R[2][2]) * 2.0
        qw = (R[2][1] - R[1][2]) / s
        qx = 0.25 * s
        qy = (R[0][1] + R[1][0]) / s
        qz = (R[0][2] + R[2][0]) / s
    elif R[1][1] > R[2][2]:
        s = math.sqrt(1.0 + R[1][1] - R[0][0] - R[2][2]) * 2.0
        qw = (R[0][2] - R[2][0]) / s
        qx = (R[0][1] + R[1][0]) / s
        qy = 0.25 * s
        qz = (R[1][2] + R[2][1]) / s
    else:
        s = math.sqrt(1.0 + R[2][2] - R[0][0] - R[1][1]) * 2.0
        qw = (R[1][0] - R[0][1]) / s
        qx = (R[0][2] + R[2][0]) / s
        qy = (R[1][2] + R[2][1]) / s
        qz = 0.25 * s
    n = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    return qw / n, qx / n, qy / n, qz / n


def look_at(eye, centre):
    fwd = np.array(centre) - np.array(eye)
    fwd = fwd / np.linalg.norm(fwd)
    down = np.array([0.0, -1.0, 0.0])
    xc = np.cross(down, fwd)
    if np.linalg.norm(xc) < 1e-9:
        down = np.array([1.0, 0.0, 0.0])
        xc = np.cross(down, fwd)
    xc = xc / np.linalg.norm(xc)
    yc = np.cross(fwd, xc)
    R = np.stack([xc, yc, fwd])  # worldToCamera rows
    t = -R @ np.array(eye)
    return R, t


def albedo_srgb(world):
    """Smooth world-space albedo in sRGB [0.12, 0.92], pure function of position."""
    x, y, z = world[..., 0], world[..., 1], world[..., 2]
    r = 0.55 + 0.30 * np.sin(2.1 * x + 1.3) * np.cos(1.7 * z - 0.4)
    g = 0.50 + 0.32 * np.sin(1.9 * y - 0.7) * np.cos(2.3 * x + 0.9)
    b = 0.52 + 0.30 * np.sin(1.5 * z + 2.0) * np.cos(2.0 * y + 0.2)
    return np.clip(np.stack([r, g, b], axis=-1), 0.12, 0.92)


def render(verts, faces, R, t, fx, cx, cy, k1, size):
    """Per-pixel ray casting, the exact inverse of the production bake
    sampling: pixel centres are integer coordinates, the distorted pixel
    ray is undistorted (fixed-point, production radial model), and the
    albedo is evaluated at the Moller-Trumbore hit point."""
    V = np.array(verts)
    eye = -R.T @ t
    gx, gy = np.meshgrid(np.arange(size, dtype=np.float64),
                         np.arange(size, dtype=np.float64))
    xd = (gx - cx) / fx
    yd = (gy - cy) / fx
    xn, yn = xd.copy(), yd.copy()
    for _ in range(8):
        r2 = xn * xn + yn * yn
        f = 1.0 + k1 * r2
        xn = xd / f
        yn = yd / f
    dirs_cam = np.stack([xn, yn, np.ones_like(xn)], axis=-1)
    dirs = dirs_cam @ R  # world dir = R^T @ cam dir, row-vector form
    dirs = dirs / np.linalg.norm(dirs, axis=-1, keepdims=True)
    img = np.zeros((size, size, 3), dtype=np.float64)
    best = np.full((size, size), np.inf)
    C = (V @ R.T) + t
    xn_v = C[:, 0] / C[:, 2]
    yn_v = C[:, 1] / C[:, 2]
    factor = 1.0 + k1 * (xn_v * xn_v + yn_v * yn_v)
    u = fx * xn_v * factor + cx
    v = fx * yn_v * factor + cy
    for a, b, c in faces:
        if C[a][2] <= 0 or C[b][2] <= 0 or C[c][2] <= 0:
            continue
        pts = np.array([[u[a], v[a]], [u[b], v[b]], [u[c], v[c]]])
        x0 = max(0, int(math.floor(pts[:, 0].min())))
        x1 = min(size - 1, int(math.ceil(pts[:, 0].max())))
        y0 = max(0, int(math.floor(pts[:, 1].min())))
        y1 = min(size - 1, int(math.ceil(pts[:, 1].max())))
        if x1 < x0 or y1 < y0:
            continue
        A, B, Cc = V[a], V[b], V[c]
        e1 = B - A
        e2 = Cc - A
        rays = dirs[y0:y1 + 1, x0:x1 + 1].reshape(-1, 3)
        pvec = np.cross(rays, e2)
        det = np.einsum("ij,j->i", pvec, e1)
        ok = np.abs(det) > 1e-12
        if not ok.any():
            continue
        inv = np.zeros_like(det)
        inv[ok] = 1.0 / det[ok]
        tvec = eye - A
        uu = np.einsum("ij,j->i", pvec, tvec) * inv
        qvec = np.cross(tvec, e1)
        vv = np.einsum("ij,ij->i", rays, np.broadcast_to(qvec, rays.shape)) * inv
        tt = float(e2 @ qvec) * inv
        hit = ok & (uu >= -1e-9) & (vv >= -1e-9) & (uu + vv <= 1.0 + 1e-9) & (tt > 0)
        if not hit.any():
            continue
        sub_best = best[y0:y1 + 1, x0:x1 + 1].ravel()
        upd = hit & (tt < sub_best)
        if not upd.any():
            continue
        world = eye + rays[upd] * tt[upd][:, None]
        cols = albedo_srgb(world)
        sub_best[upd] = tt[upd]
        best[y0:y1 + 1, x0:x1 + 1] = sub_best.reshape(y1 - y0 + 1, x1 - x0 + 1)
        sub_img = img[y0:y1 + 1, x0:x1 + 1].reshape(-1, 3)
        sub_img[upd] = cols
        img[y0:y1 + 1, x0:x1 + 1] = sub_img.reshape(y1 - y0 + 1, x1 - x0 + 1, 3)
    return np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = args.out
    os.makedirs(os.path.join(out, "images"), exist_ok=True)
    os.makedirs(os.path.join(out, "model"), exist_ok=True)

    v1, f1 = icosphere(1.0, (0.0, 0.0, 0.0), 3)
    v2, f2 = icosphere(0.34, (1.55, 0.15, 0.10), 2)
    verts = list(v1) + list(v2)
    faces = list(f1) + [(a + len(v1), b + len(v1), c + len(v1)) for a, b, c in f2]
    normals = []
    for i, v in enumerate(verts):
        centre = np.array((0.0, 0.0, 0.0)) if i < len(v1) else np.array((1.55, 0.15, 0.10))
        n = v - centre
        normals.append(n / np.linalg.norm(n))

    ply_path = os.path.join(out, "mesh.ply")
    with open(ply_path, "wb") as fh:
        header = (
            "ply\nformat binary_little_endian 1.0\n"
            "comment ARC Mesh T021 streamed Marching Cubes\n"
            f"element vertex {len(verts)}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property float nx\nproperty float ny\nproperty float nz\n"
            "property float confidence\n"
            f"element face {len(faces)}\n"
            "property list uchar uint vertex_indices\nend_header\n"
        )
        fh.write(header.encode())
        for v, n in zip(verts, normals):
            fh.write(struct.pack("<7f", v[0], v[1], v[2], n[0], n[1], n[2], 1.0))
        for a, b, c in faces:
            fh.write(struct.pack("<B3I", 3, a, b, c))

    size = 256
    fx, cx, cy, k1 = 300.0, 128.0, 128.0, 0.02
    centre = np.array([0.35, 0.05, 0.03])
    views = []
    for i in range(12):
        az = math.radians(i * 30.0)
        el = math.radians(20.0 if i % 2 == 0 else -12.0)
        eye = centre + 4.2 * np.array([
            math.cos(el) * math.cos(az), math.sin(el), math.cos(el) * math.sin(az)])
        R, t = look_at(eye, centre)
        views.append((R, t, eye))
    # permuted ids: image_id -> view index (0-based name number)
    perm = [2, 6, 0, 9, 4, 11, 1, 8, 3, 10, 5, 7]
    names = []
    with open(os.path.join(out, "model", "cameras.txt"), "w", newline="\n") as fh:
        fh.write("# Camera list with one line of data per camera:\n"
                 "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n"
                 "# Number of cameras: 1\n"
                 f"1 RADIAL {size} {size} {fx} {cx} {cy} {k1} 0\n")
    with open(os.path.join(out, "model", "images.txt"), "w", newline="\n") as fh:
        fh.write("# Image list with two lines of data per image:\n"
                 "#   IMAGE_ID, QW QX QY QZ TX TY TZ, CAMERA_ID, NAME\n"
                 "#   POINTS2D[] as (X, Y, POINT3D_ID)\n")
        for image_id, vi in enumerate(perm, start=1):
            R, t, _eye = views[vi]
            qw, qx, qy, qz = rot_to_quat(R)
            name = f"view-{vi + 1:03d}.png"
            names.append(name)
            fh.write(f"{image_id} {float(qw)!r} {float(qx)!r} {float(qy)!r} {float(qz)!r} "
                     f"{float(t[0])!r} {float(t[1])!r} {float(t[2])!r} 1 {name}\n\n")
    with open(os.path.join(out, "model", "points3D.txt"), "w", newline="\n") as fh:
        fh.write("# 3D point list with one line of data per point:\n"
                 "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[]\n"
                 "# Number of points: 0\n")
    for i, (R, t, _eye) in enumerate(views):
        img = render(verts, faces, R, t, fx, cx, cy, k1, size)
        Image.fromarray(img, mode="RGB").save(
            os.path.join(out, "images", f"view-{i + 1:03d}.png"))
    frames = [f"view-{i + 1:03d}.png" for i in range(12)]
    with open(os.path.join(out, "frames.json"), "w", newline="\n") as fh:
        json.dump(frames, fh, indent=1)
        fh.write("\n")
    manifest = {
        "fixture": "w72d1",
        "vertices": len(verts),
        "triangles": len(faces),
        "components": [
            {"faces": len(f1), "kind": "main"},
            {"faces": len(f2), "kind": "separated_small_part"},
        ],
        "views": len(views),
        "image_size": size,
        "camera": {"model": "RADIAL", "fx": fx, "cx": cx, "cy": cy, "k1": k1, "k2": 0.0},
        "id_permutation_imageid_to_view0based": perm,
    }
    with open(os.path.join(out, "fixture.json"), "w", newline="\n") as fh:
        json.dump(manifest, fh, indent=1, sort_keys=True)
        fh.write("\n")
    print(f"fixture -> {out}: {len(verts)}V {len(faces)}F views={len(views)}")


if __name__ == "__main__":
    main()
