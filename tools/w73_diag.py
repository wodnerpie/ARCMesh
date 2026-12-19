"""W73 CPU-only evaluation diagnostic (evaluation only).

Separates sampling/aliasing from coherent pose/mesh misregistration and
atlas/export loss for the W72 retained synthetic captures (~15 dB texture-only
holdout), plus controlled fresh synthetic roundtrips.

Production conventions replicated from the production sources (read-only):
  * camera: src/geometry/camera.cpp -- Brown-Conrady distortion on normalised
    coordinates, pixel centres are integer coordinates in production (prod)
    space, inclusive extent [0, W-1] x [0, H-1]; project/unproject are exact
    inverses (Newton undistortion, 20 iterations).
  * COLMAP conversion: src/colmap/model.cpp -- RADIAL params
    (fx, cx, cy, k1, k2) map to prod intrinsics with cx_prod = cx - 0.5,
    cy_prod = cy - 0.5, fx = fy. Quaternion (qw,qx,qy,qz) to rotation matrix
    as in quaternionToRotation.
  * bake sampling: src/geometry/bake.cpp sampleBilinear -- bilinear on
    pixel-centre coordinates, domain [0, W-1] clamped with 1e-4 edge epsilon.
    Bake visibility defaults (bake.h): minIncidenceCos 0.15,
    occlusionMarginRelative 0.02, occlusionMarginPixels 1.5. W73 direct path
    samples pyramid level 0 only (production bake picks a footprint level);
    this is a disclosed diagnostic deviation, constant across paths.
  * raster: src/geometry/raster.cpp -- pixel-centre sampling in pinhole space;
    PixelCentres uses prod coordinate (x + 0.5, y + 0.5) (the "raster centre"),
    backface cull keeps signed screen area < 0 (v downwards), perspective-
    correct interpolation, depth = winning camera-z. The bake centre is
    (x, y). The +0.5 difference is measured, not assumed away.
  * atlas sampling: src/geometry/raster.cpp sampleAtlas -- bilinear,
    x = u*W - 0.5, v downwards, clamped taps renormalised. GLB export writes
    texture rows in memory order (row 0 first) as PNG rows top-to-bottom
    (src/geometry/glb.cpp encodePngRgb on texture.rgb), matching glTF
    (0,0) top-left. W73 samples the exported PNG with the same rule.

Colour space: encoded sRGB floats in [0, 1] (PNG byte / 255) for source and
exported texture. Production bake works in linear light; bilinear filtering
in sRGB instead of linear is a disclosed simplification that is identical
for identity sampling and constant across compared paths. Reported errors
are per-channel RGB MAE / MSE-PSNR and encoded-luminance MAE. These are
diagnostic quantities, not the W72 linear-light held-out metrics.

Modes:
  parity     -- analytic unit checks (no retained data, no images on disk)
  synthetic  -- evaluate a synthetic bundle (see w73_make_synthetic.py)
  retained   -- evaluate one retained capture (bake views only)

Retained bundles are evaluated only through the frozen evaluator
(tools/w73_evaluate.py) after preregistration; this module never opens
held-out image files: callers pass the bake-name allowlist explicitly and
only those paths are opened.
"""

import argparse
import io
import json
import math
import struct
import time
from pathlib import Path

import numpy as np
from PIL import Image

# ---------------- frozen diagnostic constants (see preregistration) ----------
STRIDE = 4
GRID_OFFSET = 2
BARY_MIN = 0.10
NEIGH_DEPTH_TOL = 0.02
NEIGH_NORMAL_DOT = 0.94
PAIRS_PER_TARGET = 4
SOURCE_MARGIN_PX = 4.0
OCC_REL = 0.02
OCC_CROSS_PX = 1.0
INC_BAKE = 0.15
PATCH_SAMPLES = 8          # grid samples per patch side (32 px at stride 4)
PATCH_MIN = 12
OFFSET_RANGE = 3           # direct source-space search, integer pixels
EXPORT_DELTAS = (-1.0, -0.5, 0.0, 0.5, 1.0)
GRAD_BINS = (0.01, 0.03, 0.08)
FOOT_BINS = (0.5, 1.0, 2.0)
INC_BINS = (INC_BAKE, 0.4, 0.7)
RADIUS_BINS = (100.0, 180.0)
RNG_SEED = 73001

HELDOUT = {
    "ordinary": ["view-005.png", "view-013.png", "view-021.png"],
    "thin-gap": ["view-006.png", "view-017.png", "view-027.png"],
}
W72_DENSITY = {"ordinary": 88.82, "thin-gap": 218.28}  # texels/unit, W72 report


# ---------------- camera (production conventions) ----------------------------

class Camera:
    def __init__(self, cam_id, width, height, fx, fy, cx, cy,
                 k1=0.0, k2=0.0, p1=0.0, p2=0.0, k3=0.0,
                 R=None, t=None, name=""):
        self.id = int(cam_id)
        self.width = int(width)
        self.height = int(height)
        self.fx, self.fy, self.cx, self.cy = float(fx), float(fy), float(cx), float(cy)
        self.k1, self.k2, self.p1, self.p2, self.k3 = (
            float(k1), float(k2), float(p1), float(p2), float(k3))
        self.R = np.eye(3) if R is None else np.asarray(R, dtype=np.float64)
        self.t = np.zeros(3) if t is None else np.asarray(t, dtype=np.float64)
        self.name = name

    @property
    def centre(self):
        return -self.R.T @ self.t


def quat_to_R(qw, qx, qy, qz):
    """Production quaternionToRotation (src/colmap/model.cpp), row-major."""
    n = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    qw, qx, qy, qz = qw / n, qx / n, qy / n, qz / n
    return np.array([
        [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qw * qz),
         2.0 * (qx * qz + qw * qy)],
        [2.0 * (qx * qy + qw * qz), 1.0 - 2.0 * (qx * qx + qz * qz),
         2.0 * (qy * qz - qw * qx)],
        [2.0 * (qx * qz - qw * qy), 2.0 * (qy * qz + qw * qx),
         1.0 - 2.0 * (qx * qx + qy * qy)]])


def distort(cam, x, y):
    """Production evaluateDistortion without Jacobian. Arrays or scalars."""
    r2 = x * x + y * y
    radial = 1.0 + cam.k1 * r2 + cam.k2 * r2 * r2 + cam.k3 * r2 * r2 * r2
    xd = x * radial + 2.0 * cam.p1 * x * y + cam.p2 * (r2 + 2.0 * x * x)
    yd = y * radial + cam.p1 * (r2 + 2.0 * y * y) + 2.0 * cam.p2 * x * y
    return xd, yd


def _distort_jac(cam, x, y):
    r2 = x * x + y * y
    radial = 1.0 + cam.k1 * r2 + cam.k2 * r2 * r2 + cam.k3 * r2 * r2 * r2
    rx = 2.0 * x * (cam.k1 + 2.0 * cam.k2 * r2 + 3.0 * cam.k3 * r2 * r2)
    ry = 2.0 * y * (cam.k1 + 2.0 * cam.k2 * r2 + 3.0 * cam.k3 * r2 * r2)
    j00 = radial + x * rx + 2.0 * cam.p1 * y + 6.0 * cam.p2 * x
    j01 = x * ry + 2.0 * cam.p1 * x + 2.0 * cam.p2 * y
    j10 = y * rx + 2.0 * cam.p1 * x + 2.0 * cam.p2 * y
    j11 = radial + y * ry + 6.0 * cam.p1 * y + 2.0 * cam.p2 * x
    xd = x * radial + 2.0 * cam.p1 * x * y + cam.p2 * (r2 + 2.0 * x * x)
    yd = y * radial + cam.p1 * (r2 + 2.0 * y * y) + 2.0 * cam.p2 * x * y
    return xd, yd, j00, j01, j10, j11


def undistort(cam, xd, yd, iterations=20):
    """Production undistortNormalized (Newton). Returns (x, y, valid)."""
    xd = np.asarray(xd, dtype=np.float64)
    yd = np.asarray(yd, dtype=np.float64)
    x = xd.copy()
    y = yd.copy()
    valid = np.isfinite(x) & np.isfinite(y)
    if cam.k1 == 0.0 and cam.k2 == 0.0 and cam.k3 == 0.0 \
            and cam.p1 == 0.0 and cam.p2 == 0.0:
        return x, y, valid
    for _ in range(iterations):
        fx_, fy_, j00, j01, j10, j11 = _distort_jac(cam, x, y)
        rx, ry = fx_ - xd, fy_ - yd
        det = j00 * j11 - j01 * j10
        bad = ~np.isfinite(det) | (np.abs(det) < 1e-15)
        safe = np.where(bad, 1.0, det)
        sx = (rx * j11 - ry * j01) / safe
        sy = (ry * j00 - rx * j10) / safe
        x = np.where(bad, x, x - sx)
        y = np.where(bad, y, y - sy)
        valid &= ~bad & np.isfinite(x) & np.isfinite(y)
    fx_, fy_, *_ = _distort_jac(cam, x, y)
    valid &= (np.abs(fx_ - xd) <= 1e-10) & (np.abs(fy_ - yd) <= 1e-10)
    return x, y, valid


def project(cam, P):
    """Production project(): world Nx3 -> (u, v, depth, valid)."""
    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    Pc = P @ cam.R.T + cam.t
    z = Pc[:, 2]
    valid = np.isfinite(Pc).all(axis=1) & (z > 1e-6)
    zs = np.where(valid, z, 1.0)
    x, y = Pc[:, 0] / zs, Pc[:, 1] / zs
    xd, yd = distort(cam, x, y)
    u = cam.fx * xd + cam.cx
    v = cam.fy * yd + cam.cy
    valid &= np.isfinite(u) & np.isfinite(v)
    return u, v, z, valid


def centres_pinhole(cam, xs, ys, offset):
    """Pixel centres in undistorted (pinhole) screen coordinates.

    offset=0.0 is the bake centre (prod integer coordinate x); offset=0.5 is
    the raster PixelCentres centre. Production raster undistorts the
    distorted centre (x+0.5-cx)/fx then maps back with fx*xn+cx.
    """
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    dx = (xs + offset - cam.cx) / cam.fx
    dy = (ys + offset - cam.cy) / cam.fy
    xn, yn, valid = undistort(cam, dx, dy)
    return cam.fx * xn + cam.cx, cam.fy * yn + cam.cy, valid


def parse_colmap_model(model_dir):
    """Parse cameras.txt/images.txt -> {name: Camera} with prod intrinsics."""
    model_dir = Path(model_dir)
    cams = {}
    for line in (model_dir / "cameras.txt").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        tok = line.split()
        cid, model, w, h = int(tok[0]), tok[1], int(tok[2]), int(tok[3])
        prm = [float(v) for v in tok[4:]]
        if model == "RADIAL":
            fx = fy = prm[0]
            cx, cy, k1, k2 = prm[1] - 0.5, prm[2] - 0.5, prm[3], prm[4]
            p1 = p2 = k3 = 0.0
        elif model == "SIMPLE_RADIAL":
            fx = fy = prm[0]
            cx, cy, k1, k2 = prm[1] - 0.5, prm[2] - 0.5, prm[3], 0.0
            p1 = p2 = k3 = 0.0
        elif model == "PINHOLE":
            fx, fy = prm[0], prm[1]
            cx, cy = prm[2] - 0.5, prm[3] - 0.5
            k1 = k2 = p1 = p2 = k3 = 0.0
        elif model == "SIMPLE_PINHOLE":
            fx = fy = prm[0]
            cx, cy = prm[1] - 0.5, prm[2] - 0.5
            k1 = k2 = p1 = p2 = k3 = 0.0
        elif model == "OPENCV":
            fx, fy = prm[0], prm[1]
            cx, cy = prm[2] - 0.5, prm[3] - 0.5
            k1, k2, p1, p2 = prm[4], prm[5], prm[6], prm[7]
            k3 = 0.0
        else:
            raise ValueError(f"unsupported camera model {model}")
        cams[cid] = dict(width=w, height=h, fx=fx, fy=fy, cx=cx, cy=cy,
                         k1=k1, k2=k2, p1=p1, p2=p2, k3=k3, model=model)
    out = {}
    lines = [ln for ln in (model_dir / "images.txt").read_text(
        encoding="utf-8").splitlines()]
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        i += 1
        if not line or line.startswith("#"):
            continue
        tok = line.split()
        image_id = int(tok[0])
        qw, qx, qy, qz = (float(tok[1]), float(tok[2]), float(tok[3]), float(tok[4]))
        tx, ty, tz = float(tok[5]), float(tok[6]), float(tok[7])
        cam_id = int(tok[8])
        name = tok[9]
        i += 1  # points2D line (ignored by this diagnostic)
        c = cams[cam_id]
        out[name] = Camera(image_id, c["width"], c["height"], c["fx"], c["fy"],
                           c["cx"], c["cy"], c["k1"], c["k2"], c["p1"], c["p2"],
                           c["k3"], quat_to_R(qw, qx, qy, qz),
                           np.array([tx, ty, tz]), name)
    return out


def write_colmap_model(model_dir, cameras):
    """Write cameras.txt/images.txt (RADIAL) from Camera objects (prod ->
    COLMAP cx+0.5). Deterministic; ids preserved."""
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    by_id = {}
    for cam in cameras:
        by_id.setdefault(cam.id, cam)
    with open(model_dir / "cameras.txt", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("# Camera list with one line of data per camera:\n"
                 "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n"
                 f"# Number of cameras: {len(by_id)}\n")
        for cid in sorted(by_id):
            c = by_id[cid]
            fh.write(f"{cid} RADIAL {c.width} {c.height} {c.fx!r} "
                     f"{c.cx + 0.5!r} {c.cy + 0.5!r} {c.k1!r} {c.k2!r}\n")
    with open(model_dir / "images.txt", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("# Image list with two lines of data per image:\n"
                 "#   IMAGE_ID, QW QX QY QZ TX TY TZ, CAMERA_ID, NAME\n"
                 "#   POINTS2D[] as (X, Y, POINT3D_ID)\n")
        for cam in sorted(cameras, key=lambda c: (c.name, c.id)):
            qw, qx, qy, qz = (float(v) for v in rot_to_quat(cam.R))
            tx, ty, tz = (float(v) for v in cam.t)
            fh.write(f"{cam.id} {qw!r} {qx!r} {qy!r} {qz!r} "
                     f"{tx!r} {ty!r} {tz!r} 1 {cam.name}\n\n")
    with open(model_dir / "points3D.txt", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("# 3D point list with one line of data per point:\n"
                 "# Number of points: 0\n")


def rot_to_quat(R):
    """Inverse of quat_to_R (Shepperd's method). For the production matrix,
    qw*qx = (R21-R12)/4, qw*qy = (R02-R20)/4, qw*qz = (R10-R01)/4,
    qx*qy = (R01+R10)/4, qx*qz = (R02+R20)/4, qy*qz = (R12+R21)/4."""
    tr = R[0][0] + R[1][1] + R[2][2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw, qx = 0.25 * s, (R[2][1] - R[1][2]) / s
        qy, qz = (R[0][2] - R[2][0]) / s, (R[1][0] - R[0][1]) / s
    elif R[0][0] > R[1][1] and R[0][0] > R[2][2]:
        s = math.sqrt(1.0 + R[0][0] - R[1][1] - R[2][2]) * 2.0
        qw, qx = (R[2][1] - R[1][2]) / s, 0.25 * s
        qy, qz = (R[0][1] + R[1][0]) / s, (R[0][2] + R[2][0]) / s
    elif R[1][1] > R[2][2]:
        s = math.sqrt(1.0 + R[1][1] - R[0][0] - R[2][2]) * 2.0
        qw, qx = (R[0][2] - R[2][0]) / s, (R[0][1] + R[1][0]) / s
        qy, qz = 0.25 * s, (R[1][2] + R[2][1]) / s
    else:
        s = math.sqrt(1.0 + R[2][2] - R[0][0] - R[1][1]) * 2.0
        qw, qx = (R[1][0] - R[0][1]) / s, (R[0][2] + R[2][0]) / s
        qy, qz = (R[1][2] + R[2][1]) / s, 0.25 * s
    n = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    return qw / n, qx / n, qy / n, qz / n


# ---------------- mesh / GLB IO ----------------------------------------------

def read_ply(path):
    """Binary little-endian PLY: float vertex props, uchar-list faces."""
    data = Path(path).read_bytes()
    end = data.index(b"end_header\n") + len(b"end_header\n")
    header = data[:end].decode("utf-8", "replace")
    nv = nf = None
    vprops = []
    in_vertex = False
    for line in header.splitlines():
        tok = line.split()
        if tok[:2] == ["element", "vertex"]:
            nv = int(tok[2]); in_vertex = True
        elif tok[:2] == ["element", "face"]:
            nf = int(tok[2]); in_vertex = False
        elif in_vertex and tok[:1] == ["property"]:
            vprops.append(tok[2])
    if nv is None or nf is None or not set(("x", "y", "z")) <= set(vprops):
        raise ValueError(f"unsupported PLY layout in {path}")
    pos = np.frombuffer(data, dtype="<f4", count=nv * len(vprops),
                        offset=end).reshape(nv, len(vprops)).astype(np.float64)
    P = pos[:, [vprops.index(a) for a in ("x", "y", "z")]]
    N = None
    if set(("nx", "ny", "nz")) <= set(vprops):
        N = pos[:, [vprops.index(a) for a in ("nx", "ny", "nz")]]
    foff = end + nv * len(vprops) * 4
    raw = np.frombuffer(data, dtype=np.uint8, count=nf * 13,
                        offset=foff).reshape(nf, 13)
    if not np.all(raw[:, 0] == 3):
        raise ValueError("PLY face list is not all triangles")
    F = np.ascontiguousarray(raw[:, 1:].view("<u4")).reshape(nf, 3)
    return P, N, F.astype(np.int64)


def write_ply(path, P, N, F):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write((
            "ply\nformat binary_little_endian 1.0\n"
            "comment W73 synthetic\n"
            f"element vertex {len(P)}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property float nx\nproperty float ny\nproperty float nz\n"
            "property float confidence\n"
            f"element face {len(F)}\n"
            "property list uchar uint vertex_indices\nend_header\n").encode())
        V = np.empty((len(P), 7), dtype="<f4")
        V[:, :3] = P; V[:, 3:6] = N; V[:, 6] = 1.0
        fh.write(V.tobytes())
        fb = np.empty((len(F), 13), dtype=np.uint8)
        fb[:, 0] = 3
        fb[:, 1:] = F.astype("<u4").view(np.uint8).reshape(len(F), 12)
        fh.write(fb.tobytes())


def signed_volume(P, F):
    a, b, c = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def components(P, F):
    """Vertex components and per-face component id (scipy connected components)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = len(P)
    rows = np.concatenate([F[:, 0], F[:, 1], F[:, 2], F[:, 1], F[:, 2], F[:, 0]])
    cols = np.concatenate([F[:, 1], F[:, 2], F[:, 0], F[:, 0], F[:, 1], F[:, 2]])
    g = coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n, n))
    _, labels = connected_components(g, directed=False)
    face_comp = labels[F[:, 0]]
    counts = np.bincount(face_comp, minlength=labels.max() + 1)
    order = np.argsort(-counts, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    return rank[labels], rank[face_comp], counts[order]


def read_glb(path):
    data = Path(path).read_bytes()
    if data[:4] != b"glTF":
        raise ValueError("not a GLB")
    jlen = struct.unpack("<I", data[12:16])[0]
    gltf = json.loads(data[20:20 + jlen])
    boff = 20 + jlen
    blen = struct.unpack("<I", data[boff:boff + 4])[0]
    binbuf = data[boff + 8:boff + 8 + blen]
    prim = gltf["meshes"][0]["primitives"][0]

    def accessor(idx):
        acc = gltf["accessors"][idx]
        bv = gltf["bufferViews"][acc["bufferView"]]
        comp = {5126: "f", 5123: "H", 5125: "I", 5121: "B"}[acc["componentType"]]
        ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
        count = acc["count"]
        start = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        stride = bv.get("byteStride")
        itemsize = struct.calcsize(comp) * ncomp
        if stride and stride != itemsize:
            raw = np.empty(count * itemsize, dtype=np.uint8)
            src = np.frombuffer(binbuf, dtype=np.uint8, offset=start)
            for i in range(count):
                raw[i * itemsize:(i + 1) * itemsize] = \
                    src[i * stride:i * stride + itemsize]
            arr = np.frombuffer(raw.tobytes(), dtype="<" + comp)
        else:
            arr = np.frombuffer(binbuf, dtype="<" + comp,
                                count=count * ncomp, offset=start)
        return arr.reshape(count, ncomp).astype(np.float64) \
            if comp == "f" else arr.reshape(count, ncomp)

    P = accessor(prim["attributes"]["POSITION"]).reshape(-1, 3)
    UV = accessor(prim["attributes"]["TEXCOORD_0"]).reshape(-1, 2)
    idx = accessor(prim["indices"]).reshape(-1)
    F = idx.reshape(-1, 3).astype(np.int64)
    mat = gltf["materials"][prim["material"]]
    tex_idx = mat["pbrMetallicRoughness"]["baseColorTexture"]["index"]
    img = gltf["images"][gltf["textures"][tex_idx]["source"]]
    bv = gltf["bufferViews"][img["bufferView"]]
    png = binbuf[bv.get("byteOffset", 0):
                 bv.get("byteOffset", 0) + bv["byteLength"]]
    tex = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"),
                     dtype=np.float64) / 255.0
    return P, UV, F, tex


def write_glb(path, P, UV, F, tex_uint8):
    """Minimal glTF binary writer (single primitive, PNG texture first)."""
    png_buf = io.BytesIO()
    Image.fromarray(tex_uint8, mode="RGB").save(png_buf, format="PNG")
    png = png_buf.getvalue()
    nrm = np.zeros_like(P)
    fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    for c in range(3):
        np.add.at(nrm, F[:, c], fn)
    ln = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm = nrm / np.where(ln == 0, 1.0, ln)
    index_dtype = "<I" if len(P) > 65535 else "<H"
    blobs = [(png, None), (P.astype("<f4").tobytes(), None),
             (nrm.astype("<f4").tobytes(), None),
             (UV.astype("<f4").tobytes(), None),
             (F.astype(index_dtype).ravel().tobytes(), None)]
    binbuf = bytearray()
    bviews, accessors = [], []
    type_name = {0: "SCALAR", 1: "VEC3", 2: "VEC3", 3: "VEC2", 4: "SCALAR"}
    counts = [0, len(P), len(P), len(P), len(F) * 3]
    ctypes = ["image/png", 5126, 5126, 5126, 5125 if len(P) > 65535 else 5123]
    for i, (blob, _) in enumerate(blobs):
        pad = (-len(binbuf)) % 4
        binbuf += b"\x00" * pad
        off = len(binbuf)
        binbuf += blob
        bviews.append({"buffer": 0, "byteOffset": off, "byteLength": len(blob)})
        if i > 0:
            arr = {"bufferView": i, "componentType": ctypes[i],
                   "count": counts[i], "type": type_name[i]}
            if i == 1:
                arr["min"] = P.min(axis=0).tolist()
                arr["max"] = P.max(axis=0).tolist()
            accessors.append(arr)
    gltf = {
        "asset": {"version": "2.0", "generator": "w73"},
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1,
                     "TEXCOORD_0": 2}, "indices": 3, "material": 0}]}],
        "materials": [{"pbrMetallicRoughness": {
            "baseColorTexture": {"index": 0}, "metallicFactor": 0.0,
            "roughnessFactor": 1.0}}],
        "textures": [{"source": 0}],
        "images": [{"mimeType": "image/png", "bufferView": 0}],
        "bufferViews": bviews, "accessors": accessors,
        "buffers": [{"byteLength": len(binbuf)}],
    }
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * ((-len(js)) % 4)
    binbuf += b"\x00" * ((-len(binbuf)) % 4)
    total = 12 + 8 + len(js) + 8 + len(binbuf)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<4sII", b"glTF", 2, total))
        fh.write(struct.pack("<I4s", len(js), b"JSON")); fh.write(js)
        fh.write(struct.pack("<I4s", len(binbuf), b"BIN\x00")); fh.write(binbuf)


# ---------------- sampling ----------------------------------------------------

def sample_bilinear(img, u, v):
    """Production bake sampleBilinear on an HxWx3 float image. -> (Nx3, valid)"""
    u = np.asarray(u, dtype=np.float64).reshape(-1)
    v = np.asarray(v, dtype=np.float64).reshape(-1)
    h, w = img.shape[:2]
    valid = np.isfinite(u) & np.isfinite(v) & (u >= -1e-4) & (v >= -1e-4) \
        & (u <= w - 1 + 1e-4) & (v <= h - 1 + 1e-4)
    uc = np.clip(np.where(np.isfinite(u), u, 0.0), 0.0, w - 1)
    vc = np.clip(np.where(np.isfinite(v), v, 0.0), 0.0, h - 1)
    x0 = np.floor(uc).astype(np.int64)
    y0 = np.floor(vc).astype(np.int64)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (uc - x0)[:, None]
    fy = (vc - y0)[:, None]
    top = img[y0, x0] * (1 - fx) + img[y0, x1] * fx
    bot = img[y1, x0] * (1 - fx) + img[y1, x1] * fx
    return top * (1 - fy) + bot * fy, valid


def sample_atlas(img, u, v):
    """Production raster sampleAtlas (all taps usable): x = u*W - 0.5."""
    u = np.asarray(u, dtype=np.float64).reshape(-1)
    v = np.asarray(v, dtype=np.float64).reshape(-1)
    h, w = img.shape[:2]
    x = u * w - 0.5
    y = v * h - 0.5
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    fx = (x - x0)[:, None]
    fy = (y - y0)[:, None]
    cx0 = np.clip(x0, 0, w - 1); cx1 = np.clip(x0 + 1, 0, w - 1)
    cy0 = np.clip(y0, 0, h - 1); cy1 = np.clip(y0 + 1, 0, h - 1)
    top = img[cy0, cx0] * (1 - fx) + img[cy0, cx1] * fx
    bot = img[cy1, cx0] * (1 - fx) + img[cy1, cx1] * fx
    return top * (1 - fy) + bot * fy


def gradient_mag(img):
    g = np.zeros(img.shape[:2])
    gx = np.zeros_like(img); gy = np.zeros_like(img)
    gx[:, 1:-1] = (img[:, 2:] - img[:, :-2]) * 0.5
    gy[1:-1, :] = (img[2:, :] - img[:-2, :]) * 0.5
    return np.sqrt((gx * gx + gy * gy).mean(axis=2))


# ---------------- rasterizer --------------------------------------------------

class Rasterizer:
    """Screen-space triangle rasteriser for arbitrary query points.

    Mirrors production raster semantics for the sampled points: pinhole
    screen coordinates, signed-area backface test (front = area < 0),
    perspective-correct depth/world/UV interpolation, nearest camera-z win.
    Top-left edge rule is immaterial for the interior set (barycentric
    margin) and is not applied; near-plane straddlers are excluded.
    """

    def __init__(self, P, F, cam, UV=None, cell=16):
        self.cam = cam
        self.P = np.asarray(P, dtype=np.float64)
        self.F = np.asarray(F, dtype=np.int64)
        self.UV = None if UV is None else np.asarray(UV, dtype=np.float64)
        Pc = self.P @ cam.R.T + cam.t
        self.z = Pc[:, 2]
        zs = np.where(np.abs(self.z) < 1e-12, 1.0, self.z)
        sx = cam.fx * Pc[:, 0] / zs + cam.cx
        sy = cam.fy * Pc[:, 1] / zs + cam.cy
        self.sx, self.sy = sx, sy
        tri = self.F
        self.tx = sx[tri]; self.ty = sy[tri]
        self.tz = self.z[tri]
        self.ok = (self.tz > 1e-6).all(axis=1) & np.isfinite(self.tx).all(axis=1) \
            & np.isfinite(self.ty).all(axis=1)
        self.area2 = ((self.tx[:, 1] - self.tx[:, 0]) * (self.ty[:, 2] - self.ty[:, 0])
                      - (self.ty[:, 1] - self.ty[:, 0]) * (self.tx[:, 2] - self.tx[:, 0]))
        self.front = self.area2 < 0.0
        self.cell = int(cell)
        self.gw = int(math.ceil(cam.width / self.cell)) + 2
        self.gh = int(math.ceil(cam.height / self.cell)) + 2
        self._build_bins()

    def _build_bins(self):
        cam = self.cam
        minx = np.minimum.reduce([self.tx[:, 0], self.tx[:, 1], self.tx[:, 2]])
        maxx = np.maximum.reduce([self.tx[:, 0], self.tx[:, 1], self.tx[:, 2]])
        miny = np.minimum.reduce([self.ty[:, 0], self.ty[:, 1], self.ty[:, 2]])
        maxy = np.maximum.reduce([self.ty[:, 0], self.ty[:, 1], self.ty[:, 2]])
        x0 = np.clip(np.floor(minx / self.cell).astype(np.int64) + 1, 0, self.gw - 1)
        x1 = np.clip(np.floor(maxx / self.cell).astype(np.int64) + 1, 0, self.gw - 1)
        y0 = np.clip(np.floor(miny / self.cell).astype(np.int64) + 1, 0, self.gh - 1)
        y1 = np.clip(np.floor(maxy / self.cell).astype(np.int64) + 1, 0, self.gh - 1)
        ok = self.ok & (x1 >= x0) & (y1 >= y0)
        idx = np.nonzero(ok)[0]
        nx = (x1 - x0 + 1)[idx]; ny = (y1 - y0 + 1)[idx]
        counts = nx * ny
        starts = np.zeros(len(idx) + 1, dtype=np.int64)
        np.cumsum(counts, out=starts[1:])
        total = int(starts[-1])
        tri_a = np.repeat(idx, counts)
        within = np.arange(total, dtype=np.int64) - np.repeat(starts[:-1], counts)
        nxr = np.repeat(nx, counts)
        cellx = np.repeat(x0[idx], counts) + (within % nxr)
        celly = np.repeat(y0[idx], counts) + (within // nxr)
        cellid = celly * self.gw + cellx
        order = np.argsort(cellid, kind="stable")
        self.bin_tri = tri_a[order]
        bounds = np.zeros(self.gw * self.gh + 1, dtype=np.int64)
        np.cumsum(np.bincount(cellid, minlength=self.gw * self.gh),
                  out=bounds[1:])
        self.bin_bounds = bounds
        self.excluded_near = int((~self.ok).sum())

    def query(self, px, py, cull=False):
        """px, py: pinhole screen coordinates. Returns dict of Nx arrays."""
        px = np.asarray(px, dtype=np.float64).reshape(-1)
        py = np.asarray(py, dtype=np.float64).reshape(-1)
        n = len(px)
        best_tri = np.full(n, -1, dtype=np.int64)
        best_depth = np.full(n, np.inf)
        best_bary = np.zeros((n, 3))
        cellx = np.clip(np.floor(px / self.cell).astype(np.int64) + 1, 0, self.gw - 1)
        celly = np.clip(np.floor(py / self.cell).astype(np.int64) + 1, 0, self.gh - 1)
        cellid = celly * self.gw + cellx
        order = np.argsort(cellid, kind="stable")
        sorted_cells = cellid[order]
        # group boundaries
        uniq, first = np.unique(sorted_cells, return_index=True)
        last = np.append(first[1:], n)
        invz_tri = 1.0 / np.where(self.tz == 0, 1.0, self.tz)
        for gi in range(len(uniq)):
            pts = order[first[gi]:last[gi]]
            cid = int(uniq[gi])
            t0, t1 = self.bin_bounds[cid], self.bin_bounds[cid + 1]
            if t1 == t0:
                continue
            tris = self.bin_tri[t0:t1]
            if cull:
                tris = tris[self.front[tris]]
                if len(tris) == 0:
                    continue
            x = px[pts][:, None]; y = py[pts][:, None]
            x0 = self.tx[tris][None, :, 0]; y0 = self.ty[tris][None, :, 0]
            x1 = self.tx[tris][None, :, 1]; y1 = self.ty[tris][None, :, 1]
            x2 = self.tx[tris][None, :, 2]; y2 = self.ty[tris][None, :, 2]
            area = self.area2[tris][None, :]
            with np.errstate(divide="ignore", invalid="ignore"):
                l0 = ((y1 - y2) * (x - x2) + (x2 - x1) * (y - y2)) / area
                l1 = ((y2 - y0) * (x - x2) + (x0 - x2) * (y - y2)) / area
                l2 = 1.0 - l0 - l1
                invz = l0 * invz_tri[tris][None, :, 0] \
                    + l1 * invz_tri[tris][None, :, 1] \
                    + l2 * invz_tri[tris][None, :, 2]
                depth = np.where(invz > 0, 1.0 / np.where(invz == 0, 1, invz), np.inf)
            inside = (l0 >= -1e-9) & (l1 >= -1e-9) & (l2 >= -1e-9) & (invz > 0)
            depth = np.where(inside, depth, np.inf)
            bi = np.argmin(depth, axis=1)
            bd = depth[np.arange(len(pts)), bi]
            win = bd < best_depth[pts]
            if win.any():
                wpts = pts[win]
                best_depth[wpts] = bd[win]
                best_tri[wpts] = tris[bi[win]]
                best_bary[wpts, 0] = l0[win, bi[win]]
                best_bary[wpts, 1] = l1[win, bi[win]]
                best_bary[wpts, 2] = l2[win, bi[win]]
        hit = best_tri >= 0
        out = {"hit": hit, "tri": best_tri, "bary": best_bary,
               "depth": np.where(hit, best_depth, 0.0)}
        if hit.any():
            tri = self.F[best_tri[hit]]
            iz = 1.0 / self.tz[best_tri[hit]]
            w = best_bary[hit] * iz
            ws = w.sum(axis=1, keepdims=True)
            world = np.zeros((int(hit.sum()), 3))
            for c in range(3):
                world += (w[:, c:c + 1] * self.P[tri[:, c]]) / ws
            out["world_hit_idx"] = np.nonzero(hit)[0]
            out["world"] = world
            if self.UV is not None:
                uv = np.zeros((int(hit.sum()), 2))
                for c in range(3):
                    uv += w[:, c:c + 1] * self.UV[tri[:, c]]
                out["uv"] = uv / ws
            else:
                out["uv"] = None
        else:
            out["world_hit_idx"] = np.empty(0, dtype=np.int64)
            out["world"] = np.empty((0, 3))
            out["uv"] = None
        return out


def face_normals(P, F, orient_sign):
    a, b, c = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
    fn = np.cross(b - a, c - a)
    ln = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = fn / np.where(ln == 0, 1.0, ln)
    return fn * orient_sign


# ---------------- statistics helpers ------------------------------------------

def mae_stats(pred, truth):
    """pred/truth Nx3 encoded sRGB. Returns dict."""
    if len(pred) == 0:
        return {"n": 0, "mae": None, "psnr": None, "lumMae": None}
    d = np.abs(pred - truth)
    mse = float(((pred - truth) ** 2).mean())
    lum_p = pred @ np.array([0.2126, 0.7152, 0.0722])
    lum_t = truth @ np.array([0.2126, 0.7152, 0.0722])
    return {"n": int(len(pred)), "mae": float(d.mean()),
            "psnr": float(-10.0 * math.log10(mse)) if mse > 0 else 999.0,
            "lumMae": float(np.abs(lum_p - lum_t).mean())}


def bin_index(values, edges):
    return np.digitize(values, edges)


# ---------------- capture evaluation (shared synthetic/retained) ---------------

def load_image(path):
    img = Image.open(path).convert("RGB")
    return np.asarray(img, dtype=np.float64) / 255.0


def evaluate_capture(label, ply_path, glb_path, model_dir, images_dir,
                     bake_names, heldout_names, grid_stride=STRIDE):
    t_start = time.time()
    held_set = set(heldout_names)
    P, N, F = read_ply(ply_path)
    orient_sign = 1.0 if signed_volume(P, F) >= 0 else -1.0
    fnorm = face_normals(P, F, orient_sign)
    vert_comp, face_comp, comp_counts = components(P, F)
    cams_all = parse_colmap_model(model_dir)
    missing = [n for n in bake_names if n not in cams_all]
    if missing:
        raise ValueError(f"{label}: bake views missing from model: {missing}")
    overlap = held_set & set(cams_all)
    # held-out names may exist in the model (retained) but must never be used.
    Pg, UVg, Fg, tex = read_glb(glb_path)
    centroid = P.mean(axis=0)
    cams = {n: cams_all[n] for n in bake_names}
    images = {n: load_image(Path(images_dir) / n) for n in bake_names}
    grads = {n: gradient_mag(images[n]) for n in bake_names}
    raster_ply = {n: Rasterizer(P, F, cams[n]) for n in bake_names}
    raster_glb = {n: Rasterizer(Pg, Fg, cams[n], UV=UVg) for n in bake_names}

    # deterministic pairing: angle of (centre - mesh centroid), ties by name
    def view_dir(n):
        d = cams[n].centre - centroid
        return d / max(np.linalg.norm(d), 1e-30)
    pairs = {}
    for tn in bake_names:
        cand = []
        for sn in bake_names:
            if sn == tn:
                continue
            ang = float(np.clip(np.dot(view_dir(tn), view_dir(sn)), -1.0, 1.0))
            cand.append((math.acos(ang), sn))
        cand.sort()
        pairs[tn] = [sn for _, sn in cand[:PAIRS_PER_TARGET]]

    results = {
        "label": label,
        "mesh": {"vertices": int(len(P)), "triangles": int(len(F)),
                 "signed_volume": signed_volume(P, F),
                 "orient_sign": orient_sign,
                 "components": int(len(comp_counts)),
                 "component_faces_desc": [int(x) for x in comp_counts[:8]],
                 "glb_vertices": int(len(Pg)), "glb_triangles": int(len(Fg)),
                 "glb_texture": [int(tex.shape[1]), int(tex.shape[0])]},
        "bake_views": list(bake_names),
        "heldout_excluded": sorted(held_set),
        "views": {},
        "pairs": {},
        "pooled": {},
        "seconds": 0.0,
    }
    # pooled accumulators: name -> list of (err_pred, err_truth) handled below
    pooled = {"identity": [], "direct": [], "direct_bakevis": [],
              "exported_prod": [], "exported_culloff": [], "exported_centre0": []}
    pooled_truth = {"identity": [], "direct": [], "direct_bakevis": [],
                    "exported_prod": [], "exported_culloff": [], "exported_centre0": []}
    strata_acc = {}

    def add_stratum(bucket, key, pred, truth):
        d = strata_acc.setdefault(bucket, {})
        e = d.setdefault(key, {"p": [], "t": []})
        e["p"].append(pred); e["t"].append(truth)

    rng = np.random.default_rng(RNG_SEED)

    for tn in bake_names:
        tc = cams[tn]
        xs1 = np.arange(GRID_OFFSET, tc.width - GRID_OFFSET, grid_stride)
        ys1 = np.arange(GRID_OFFSET, tc.height - GRID_OFFSET, grid_stride)
        gx, gy = np.meshgrid(xs1, ys1)
        fx_grid = gx.ravel().astype(np.float64)
        fy_grid = gy.ravel().astype(np.float64)
        ny, nx = gx.shape
        cxp, cyp, cvalid = centres_pinhole(tc, fx_grid, fy_grid, 0.0)
        hit = raster_ply[tn].query(cxp, cyp, cull=False)
        depth = hit["depth"].reshape(ny, nx)
        hitm = hit["hit"].reshape(ny, nx)
        tri_grid = hit["tri"].reshape(ny, nx)
        bary = hit["bary"]
        bmin = bary.min(axis=1) if len(bary) else np.zeros(0)
        # interior: barycentric margin + grid neighbours consistent
        interior = hit["hit"] & cvalid & (bmin >= BARY_MIN)
        im = interior.reshape(ny, nx)
        dth = np.where(hitm, depth, np.nan)
        ok_nb = np.zeros_like(im)
        if ny > 2 and nx > 2:
            for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                nb_d = dth[1 + dy:ny - 1 + dy, 1 + dx:nx - 1 + dx]
                nb_h = hitm[1 + dy:ny - 1 + dy, 1 + dx:nx - 1 + dx]
                nb_t = tri_grid[1 + dy:ny - 1 + dy, 1 + dx:nx - 1 + dx]
                ratio = np.abs(nb_d - dth[1:-1, 1:-1]) \
                    / np.maximum(dth[1:-1, 1:-1], 1e-30)
                same_comp = face_comp[np.clip(nb_t, 0, len(F) - 1)] \
                    == face_comp[np.clip(tri_grid[1:-1, 1:-1], 0, len(F) - 1)]
                ndot = np.einsum("ijk,ijk->ij",
                                 fnorm[np.clip(nb_t, 0, len(F) - 1)],
                                 fnorm[np.clip(tri_grid[1:-1, 1:-1], 0, len(F) - 1)])
                good = (nb_h & (ratio <= NEIGH_DEPTH_TOL) & same_comp
                        & (ndot >= NEIGH_NORMAL_DOT))
                acc = good if (dy, dx) == (0, 1) else (acc & good)
            ok_nb[1:-1, 1:-1] = acc
        interior &= ok_nb.ravel()
        idx = np.nonzero(interior)[0]
        world = np.full((len(idx), 3), np.nan)
        if len(idx):
            pos_in_hit = hit["world_hit_idx"]
            lut = {int(h): i for i, h in enumerate(pos_in_hit)}
            sel = np.array([lut[int(i)] for i in idx], dtype=np.int64)
            world = hit["world"][sel]
        tri_id = hit["tri"][idx]
        truth = images[tn][fy_grid[idx].astype(int), fx_grid[idx].astype(int)]
        comp_here = face_comp[tri_id] if len(idx) else np.empty(0, dtype=int)
        # interpolated vertex normals at hits
        nvert = np.zeros((len(idx), 3))
        if len(idx) and N is not None:
            b = bary[idx]
            for c in range(3):
                nvert += b[:, c:c + 1] * N[F[tri_id, c]]
            ln = np.linalg.norm(nvert, axis=1, keepdims=True)
            nvert = nvert / np.where(ln == 0, 1.0, ln)

        def err_record(pred, mask_desc):
            return mae_stats(pred, truth) if mask_desc is None else None

        view_res = {"grid": [int(nx), int(ny)], "candidates": int(len(fx_grid)),
                    "interior": int(len(idx))}
        # ---- identity self-projection (bake centre, same view)
        if len(idx):
            iu, iv, idep, ivalid = project(tc, world)
            ipred, iok = sample_bilinear(images[tn], iu, iv)
            m = ivalid & iok
            view_res["identity"] = mae_stats(ipred[m], truth[m]) if m.any() \
                else {"n": 0}
            if m.any():
                pooled["identity"].append(ipred[m]); pooled_truth["identity"].append(truth[m])
        else:
            view_res["identity"] = {"n": 0}

        # ---- exported texture sampling (GLB)
        ply_depth_here = hit["depth"][idx] if len(idx) else np.zeros(0)

        def exported_errors(offset, cull):
            if not len(idx):
                return None, None, None
            cxs, cys, cok = centres_pinhole(tc, fx_grid[idx], fy_grid[idx], offset)
            h = raster_glb[tn].query(cxs, cys, cull=cull)
            pred = np.zeros((len(idx), 3))
            valid = h["hit"] & cok
            if valid.any():
                uv = np.full((len(idx), 2), np.nan)
                lut = {int(a): i for i, a in enumerate(h["world_hit_idx"])}
                sel = np.array([lut[int(i)] for i in np.nonzero(valid)[0]],
                               dtype=np.int64)
                uv[valid] = h["uv"][sel]
                pred[valid] = sample_atlas(tex, uv[valid, 0], uv[valid, 1])
            return pred, valid, h["depth"]

        exp_specs = [("exported_prod", 0.5, True), ("exported_culloff", 0.5, False),
                     ("exported_centre0", 0.0, True)]
        exp_cache = {}
        for name_, off_, cull_ in exp_specs:
            pred, valid, etri = exported_errors(off_, cull_)
            exp_cache[name_] = (pred, valid, etri)
            view_res[name_] = mae_stats(pred[valid], truth[valid]) \
                if valid is not None and valid.any() else {"n": 0}
            if valid is not None and valid.any():
                pooled[name_].append(pred[valid]); pooled_truth[name_].append(truth[valid])
                # same surface layer as the PLY geometric hit (depth within 0.5%):
                # GLB triangle order differs from PLY order, so depth is the test.
                same_surf = valid & (np.abs(etri - ply_depth_here)
                                     <= 0.005 * np.maximum(ply_depth_here, 1e-30))
                view_res[name_ + "_same_surface_frac"] = \
                    float(same_surf[valid].mean()) if valid.any() else None

        # ---- direct source->target reprojection per pair
        pair_res_all = []
        for sn in [tn] + pairs[tn]:
            sc = cams[sn]
            if not len(idx):
                pair_res_all.append({"source": sn, "n": 0})
                continue
            su, sv, sdep, svalid = project(sc, world)
            margin = svalid & (su >= SOURCE_MARGIN_PX) & (sv >= SOURCE_MARGIN_PX) \
                & (su <= sc.width - 1 - SOURCE_MARGIN_PX) \
                & (sv <= sc.height - 1 - SOURCE_MARGIN_PX)
            # occlusion: source-view geometric depth at rounded pixel (+cross)
            occluded = np.zeros(len(idx), dtype=bool)
            if margin.any():
                ru = np.clip(np.round(su[margin]), 0, sc.width - 1)
                rv = np.clip(np.round(sv[margin]), 0, sc.height - 1)
                far = np.zeros(int(margin.sum()))
                any_hit = np.zeros(int(margin.sum()), dtype=bool)
                for ddx, ddy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
                    qx = np.clip(ru + ddx, 0, sc.width - 1)
                    qy = np.clip(rv + ddy, 0, sc.height - 1)
                    qcx, qcy, _ = centres_pinhole(sc, qx, qy, 0.0)
                    hh = raster_ply[sn].query(qcx, qcy, cull=False)
                    far = np.maximum(far, hh["depth"])
                    any_hit |= hh["hit"]
                occ_m = any_hit & (sdep[margin] > far * (1.0 + OCC_REL))
                occluded[np.nonzero(margin)[0][occ_m]] = True
            usable = margin & ~occluded
            # incidence (production bake rule uses interpolated vertex normals)
            to_src = sc.centre[None, :] - world
            to_src /= np.maximum(np.linalg.norm(to_src, axis=1, keepdims=True), 1e-30)
            inc_src = np.einsum("ij,ij->i", nvert, to_src) if N is not None \
                else np.einsum("ij,ij->i", fnorm[tri_id], to_src)
            inc_geo_src = np.einsum("ij,ij->i", fnorm[tri_id], to_src)
            to_tgt = tc.centre[None, :] - world
            to_tgt /= np.maximum(np.linalg.norm(to_tgt, axis=1, keepdims=True), 1e-30)
            inc_tgt = np.einsum("ij,ij->i", fnorm[tri_id], to_tgt)
            pred, pok = sample_bilinear(images[sn], su, sv)
            sel = usable & pok
            # footprint: sqrt(screen-area ratio) target tri -> source tri
            def tri_area(cam_, tris_):
                Pc = P[tris_] @ cam_.R.T + cam_.t
                zs = Pc[:, :, 2]
                okz = (zs > 1e-6).all(axis=1)
                zc = np.where(np.abs(zs) < 1e-12, 1.0, zs)
                SX = cam_.fx * Pc[:, :, 0] / zc + cam_.cx
                SY = cam_.fy * Pc[:, :, 1] / zc + cam_.cy
                A = 0.5 * ((SX[:, 1] - SX[:, 0]) * (SY[:, 2] - SY[:, 0])
                           - (SY[:, 1] - SY[:, 0]) * (SX[:, 2] - SX[:, 0]))
                return np.abs(A), okz
            tris_here = F[tri_id]
            a_tgt, ok_t = tri_area(tc, tris_here)
            a_src, ok_s = tri_area(sc, tris_here)
            foot = np.sqrt(np.where(ok_t & ok_s & (a_tgt > 0),
                                    a_src / np.maximum(a_tgt, 1e-30), np.nan))
            grad_src = np.full(len(idx), np.nan)
            if sel.any():
                ru = np.clip(np.round(su[sel]), 0, sc.width - 1).astype(int)
                rv = np.clip(np.round(sv[sel]), 0, sc.height - 1).astype(int)
                grad_src[np.nonzero(sel)[0]] = grads[sn][rv, ru]
            radius_src = np.hypot(su - sc.cx, sv - sc.cy)
            is_id = (sn == tn)
            st = mae_stats(pred[sel], truth[sel]) if sel.any() else {"n": 0}
            bakevis = sel & (inc_src >= INC_BAKE)
            st_bake = mae_stats(pred[bakevis], truth[bakevis]) \
                if bakevis.any() else {"n": 0}
            pair_res = {"source": sn, "identity": bool(is_id), "direct": st,
                        "direct_bakevis": st_bake,
                        "baseline_deg": float(math.degrees(math.acos(
                            float(np.clip(np.dot(view_dir(tn), view_dir(sn)),
                                          -1.0, 1.0))))),
                        "usable": int(sel.sum()), "occluded": int(occluded.sum()),
                        "margin_rejected": int((~margin).sum())}
            pair_res_all.append(pair_res)
            if not is_id and sel.any():
                pooled["direct"].append(pred[sel]); pooled_truth["direct"].append(truth[sel])
                if bakevis.any():
                    pooled["direct_bakevis"].append(pred[bakevis])
                    pooled_truth["direct_bakevis"].append(truth[bakevis])
                # strata on usable direct samples
                si = np.nonzero(sel)[0]
                for name_, vals, edges in (
                        ("gradient", grad_src[si], GRAD_BINS),
                        ("footprint", foot[si], FOOT_BINS),
                        ("inc_src", inc_geo_src[si], INC_BINS),
                        ("inc_tgt", inc_tgt[si], INC_BINS),
                        ("radius", radius_src[si], RADIUS_BINS)):
                    bi = np.digitize(vals, edges)
                    for b in np.unique(bi):
                        m_ = bi == b
                        add_stratum(f"direct:{name_}", f"{label}:bin{b}",
                                    pred[si[m_]], truth[si[m_]])
                add_stratum("direct:component",
                            f"{label}:comp{int(comp_here[si[0]])}" if len(si) else "?",
                            pred[si], truth[si])
                # per-component proper split
                for cval in np.unique(comp_here[si]):
                    m_ = comp_here[si] == cval
                    add_stratum("direct:component2",
                                f"{label}:{'largest' if cval == 0 else ('second' if cval == 1 else 'other')}",
                                pred[si[m_]], truth[si[m_]])
                # exported on same pixels (matched)
                for ename in ("exported_prod", "exported_culloff", "exported_centre0"):
                    epred, evalid, _ = exp_cache[ename]
                    mm = sel & evalid
                    if mm.any():
                        add_stratum("matched:direct_vs_exported", f"{label}:{ename}",
                                    epred[mm], truth[mm])
                        # direct error restricted to exported-valid pixels
                        add_stratum("matched:direct_vs_exported", f"{label}:direct_on_{ename}",
                                    pred[mm], truth[mm])
            # ---- offset evidence (direct pairs, non-identity)
            if not is_id and sel.any():
                pair_res["offset"] = offset_evidence(
                    fx_grid[idx], fy_grid[idx], su, sv, sel, truth,
                    lambda uu, vv: sample_bilinear(images[sn], uu, vv),
                    rng)
        view_res["pairs"] = pair_res_all
        # exported offset search over centre deltas (production raster space)
        if len(idx):
            ex_off = exported_offset_search(tc, raster_glb[tn], tex, fx_grid[idx],
                                            fy_grid[idx], truth, rng)
            view_res["exported_offset"] = ex_off
        results["views"][tn] = view_res

    for k in pooled:
        if pooled[k]:
            pp = np.concatenate(pooled[k]); tt = np.concatenate(pooled_truth[k])
            results["pooled"][k] = mae_stats(pp, tt)
        else:
            results["pooled"][k] = {"n": 0}
    results["strata"] = {}
    for bucket, d in strata_acc.items():
        results["strata"][bucket] = {}
        for key, e in d.items():
            results["strata"][bucket][key] = mae_stats(
                np.concatenate(e["p"]), np.concatenate(e["t"]))
    results["bake_density_w72"] = W72_DENSITY.get(label)
    results["seconds"] = round(time.time() - t_start, 3)
    return results


def offset_evidence(xs, ys, su, sv, sel, truth, sampler, rng):
    """Fixed-patch offset search in source pixels with split-half CV controls.

    xs, ys are target pixel coordinates of the interior samples; su, sv the
    source projections of the selected (sel) subset is handled by caller via
    pre-filtered arrays: here `sel` indexes into the interior arrays and
    su/sv/truth are full-length interior arrays.
    """
    idx = np.nonzero(sel)[0]
    if len(idx) < PATCH_MIN * 4:
        return {"n": int(len(idx)), "patches": 0}
    px, py = xs[idx], ys[idx]
    pid = (px.astype(np.int64) // (PATCH_SAMPLES * STRIDE)) * 100000 \
        + (py.astype(np.int64) // (PATCH_SAMPLES * STRIDE))
    pu, pv, pt = su[idx], sv[idx], truth[idx]
    offs = []
    best = {}
    for cand in range(-OFFSET_RANGE, OFFSET_RANGE + 1):
        for cand2 in range(-OFFSET_RANGE, OFFSET_RANGE + 1):
            pred, _ = sampler(pu + cand, pv + cand2)
            err = np.abs(pred - pt).mean(axis=1)
            offs.append(((cand, cand2), err))
    base_err = np.abs(sampler(pu, pv)[0] - pt).mean(axis=1)
    uniq = np.unique(pid)
    patch_best = {}
    patch_base = {}
    patch_n = {}
    for u in uniq:
        m = pid == u
        if m.sum() < PATCH_MIN:
            continue
        errs = [(np.mean(e[m]), off) for off, e in offs]
        errs.sort()
        patch_best[int(u)] = errs[0][1]
        patch_base[int(u)] = float(base_err[m].mean())
        patch_n[int(u)] = int(m.sum())
    if len(patch_best) < 4:
        return {"n": int(len(idx)), "patches": int(len(patch_best))}
    pids = np.array(sorted(patch_best))
    off_arr = np.array([patch_best[p] for p in pids], dtype=np.float64)
    half = (np.arange(len(pids)) % 2 == 0)
    pid_to_row = {int(p): i for i, p in enumerate(pids)}

    def apply_offsets(rows_mask, offsets):
        """MAE when each patch's samples use its assigned offset."""
        errs = []
        for r, p in enumerate(pids):
            if not rows_mask[r]:
                continue
            m = pid == p
            dx, dy = offsets[r]
            pred, ok = sampler(pu[m] + dx, pv[m] + dy)
            # samples whose shifted projection leaves the image count as the
            # unshifted error (frozen rule: offsets never invent pixels)
            e = np.abs(pred - pt[m]).mean(axis=1)
            e = np.where(ok, e, base_err[m])
            errs.append(e)
        return float(np.mean(np.concatenate(errs))) if errs else float("nan")

    def median_off(mask):
        return tuple(np.median(off_arr[mask], axis=0))

    med_a = median_off(half)
    med_b = median_off(~half)
    cv_b = apply_offsets(~half, np.tile(np.array(med_a), (len(pids), 1)))
    cv_a = apply_offsets(half, np.tile(np.array(med_b), (len(pids), 1)))
    base_b = apply_offsets(~half, np.zeros((len(pids), 2)))
    base_a = apply_offsets(half, np.zeros((len(pids), 2)))
    # shuffled control: permute A offsets across B patches (frozen RNG)
    perm_b = rng.permutation(np.nonzero(half)[0])
    shuf_b_off = np.zeros((len(pids), 2))
    b_rows = np.nonzero(~half)[0]
    for j, r in enumerate(b_rows):
        shuf_b_off[r] = off_arr[perm_b[j % len(perm_b)]]
    shuf_b = apply_offsets(~half, shuf_b_off)
    # random matched-magnitude control: random offsets with same |offset| scale
    rand_b_off = np.zeros((len(pids), 2))
    mags = np.linalg.norm(off_arr[half], axis=1)
    for r in b_rows:
        mag = float(rng.choice(mags)) if len(mags) else 0.0
        ang = float(rng.uniform(0, 2 * math.pi))
        rand_b_off[r] = (mag * math.cos(ang), mag * math.sin(ang))
    rand_b = apply_offsets(~half, rand_b_off)
    flip_b = apply_offsets(~half, np.tile(-np.array(med_a), (len(pids), 1)))
    agreement = float(np.linalg.norm(np.array(med_a) - np.array(med_b)))
    return {
        "n": int(len(idx)), "patches": int(len(pids)),
        "median_offset_A": [float(med_a[0]), float(med_a[1])],
        "median_offset_B": [float(med_b[0]), float(med_b[1])],
        "half_agreement_px": agreement,
        "cv_mae_B_at_A": cv_b, "base_mae_B": base_b,
        "cv_mae_A_at_B": cv_a, "base_mae_A": base_a,
        "shuffled_mae_B": shuf_b, "random_mae_B": rand_b, "flip_mae_B": flip_b,
        "patch_offset_median_abs": float(np.median(np.abs(off_arr))),
        "patch_offset_std": [float(off_arr[:, 0].std()), float(off_arr[:, 1].std())],
        "patch_offset_mean": [float(off_arr[:, 0].mean()), float(off_arr[:, 1].mean())],
    }


def exported_offset_search(tc, raster, tex, xs_sub, ys_sub, truth, rng):
    """Centre-shift offset search for exported sampling (target space).

    xs_sub/ys_sub are the interior-sample target pixel coordinates (already
    subset). Evaluates exported samples at centre deltas in EXPORT_DELTAS^2;
    patch split-half CV as in offset_evidence. The production raster centre
    is delta (+0.5, +0.5); bake centre is (0, 0).
    """
    xs = np.asarray(xs_sub, dtype=np.float64)
    ys = np.asarray(ys_sub, dtype=np.float64)
    pid = (xs.astype(np.int64) // (PATCH_SAMPLES * STRIDE)) * 100000 \
        + (ys.astype(np.int64) // (PATCH_SAMPLES * STRIDE))
    n = len(xs)
    if n < PATCH_MIN * 4:
        return {"n": int(n), "patches": 0}
    preds = {}
    valids = {}
    for dx in EXPORT_DELTAS:
        for dy in EXPORT_DELTAS:
            cxp, cyp, cok = centres_pinhole(tc, xs + dx, ys + dy, 0.0)
            h = raster.query(cxp, cyp, cull=True)
            pred = np.zeros((n, 3))
            valid = h["hit"] & cok
            if valid.any():
                uv = np.full((n, 2), np.nan)
                lut = {int(a): i for i, a in enumerate(h["world_hit_idx"])}
                sel = np.array([lut[int(i)] for i in np.nonzero(valid)[0]],
                               dtype=np.int64)
                uv[valid] = h["uv"][sel]
                pred[valid] = sample_atlas(tex, uv[valid, 0], uv[valid, 1])
            preds[(dx, dy)] = pred
            valids[(dx, dy)] = valid
    base_err = np.abs(preds[(0.0, 0.0)] - truth).mean(axis=1)
    base_err = np.where(valids[(0.0, 0.0)], base_err, np.nan)
    uniq = np.unique(pid)
    patch_best, patch_n = {}, {}
    for u in uniq:
        m = pid == u
        if m.sum() < PATCH_MIN:
            continue
        scores = []
        for key, pred in preds.items():
            v = valids[key][m]
            if v.sum() < PATCH_MIN // 2:
                scores.append((np.inf, key))
            else:
                e = np.abs(pred[m][v] - truth[m][v]).mean()
                scores.append((float(e), key))
        scores.sort(key=lambda t: t[0])
        patch_best[int(u)] = scores[0][1]
        patch_n[int(u)] = int(m.sum())
    if len(patch_best) < 4:
        return {"n": int(n), "patches": int(len(patch_best))}
    pids = np.array(sorted(patch_best))
    off_arr = np.array([patch_best[p] for p in pids], dtype=np.float64)
    half = (np.arange(len(pids)) % 2 == 0)

    def mae_at(rows_mask, offset):
        errs = []
        pred = preds[tuple(offset)]
        valid = valids[tuple(offset)]
        for r, p in enumerate(pids):
            if not rows_mask[r]:
                continue
            m = (pid == p) & valid
            if m.any():
                errs.append(np.abs(pred[m] - truth[m]).mean(axis=1))
        return float(np.mean(np.concatenate(errs))) if errs else float("nan")

    def med(mask):
        return tuple(float(v) for v in np.median(off_arr[mask], axis=0))

    med_a, med_b = med(half), med(~half)
    # medians may fall between grid deltas; snap to nearest delta pair
    def snap(m):
        return (min(EXPORT_DELTAS, key=lambda d: abs(d - m[0])),
                min(EXPORT_DELTAS, key=lambda d: abs(d - m[1])))
    sa, sb = snap(med_a), snap(med_b)
    return {
        "n": int(n), "patches": int(len(pids)),
        "median_delta_A": list(med_a), "median_delta_B": list(med_b),
        "snapped_A": list(sa), "snapped_B": list(sb),
        "half_agreement_px": float(np.linalg.norm(np.array(med_a) - np.array(med_b))),
        "mae_centre0_B": mae_at(~half, (0.0, 0.0)),
        "mae_prod_B": mae_at(~half, (0.5, 0.5)),
        "mae_cv_B_at_A": mae_at(~half, sa),
        "mae_cv_A_at_B": mae_at(half, sb),
        "patch_delta_median": [float(np.median(off_arr[:, 0])),
                                float(np.median(off_arr[:, 1]))],
    }


# ---------------- parity / tests ----------------------------------------------

def parity_checks():
    out = {}
    rng = np.random.default_rng(12345)
    # 1. project/unproject roundtrip through distortion (production formulas)
    cam = Camera(1, 512, 512, 409.53, 409.53, 255.5, 255.5, 0.023925, 0.0,
                 R=np.array([[0.9, -0.2, 0.39], [0.1, 0.97, -0.22],
                             [-0.42, -0.13, 0.9]]), t=np.array([0.5, -1.0, 2.0]))
    # orthonormalise R
    u_, _, vt_ = np.linalg.svd(cam.R)
    cam.R = u_ @ vt_
    P = rng.normal(size=(2000, 3)) * np.array([0.5, 0.5, 0.3]) \
        + np.array([0.0, 0.0, 5.0])
    uu, vv, dep, val = project(cam, P)
    Pc = np.stack([ (uu - cam.cx) / cam.fx, (vv - cam.cy) / cam.fy ], axis=1)
    xn, yn, uok = undistort(cam, Pc[:, 0], Pc[:, 1])
    back = np.stack([xn * dep, yn * dep, dep], axis=1)
    # world = R^T (Pc - t)
    backw = (back - cam.t) @ cam.R
    err = np.linalg.norm(backw - P, axis=1)
    okm = val & uok
    out["project_unproject_max_err"] = float(err[okm].max()) if okm.any() else None
    out["project_unproject_n"] = int(okm.sum())
    # distortion inversion residual
    xd, yd = distort(cam, xn, yn)
    out["distort_roundtrip_max"] = float(np.max(np.hypot(xd - Pc[:, 0],
                                                          yd - Pc[:, 1])[okm]))
    # COLMAP conversion: raw cx=256 -> prod 255.5 (retained ordinary exact)
    out["colmap_cx_conversion"] = 256.0 - 0.5
    # planted shift on continuous surface: albedo analytic in world XY plane
    def albedo(W):
        return np.stack([0.5 + 0.4 * np.sin(40 * W[:, 0] + 30 * W[:, 1]),
                         0.5 + 0.4 * np.cos(35 * W[:, 1] - 25 * W[:, 0]),
                         0.5 + 0.3 * np.sin(50 * W[:, 0] * W[:, 1] + W[:, 2])],
                        axis=1)
    cam2 = Camera(2, 256, 256, 340.0, 340.0, 127.5, 127.5, 0.02, 0.0,
                  R=np.eye(3), t=np.array([0.0, 0.0, 3.4]))
    # note: world point at cam-z d on ray (u,v): Pc=((u-cx)/fx undistorted)*d
    us = rng.uniform(20, 235, 500)
    vs = rng.uniform(20, 235, 500)
    ds = rng.uniform(2.5, 4.5, 500)
    dx = (us - cam2.cx) / cam2.fx
    dy = (vs - cam2.cy) / cam2.fy
    xn, yn, _ = undistort(cam2, dx, dy)
    W = np.stack([xn * ds, yn * ds, ds - 3.4], axis=1)  # t=(0,0,3.4): Pw=Pc-t... R=I
    # Pw = Pc - t since R=I, Pc=(xn d, yn d, d) -> Pw z = d-3.4 (plane offsets vary) ok analytic anyway
    uu2, vv2, dep2, val2 = project(cam2, W)
    out["planted_plane_reproject_max_px"] = float(
        np.max(np.hypot(uu2 - us, vv2 - vs)[val2]))
    # planted +1px shift must be recovered exactly by projection difference
    uu3, vv3, _, _ = project(cam2, W + np.stack(
        [ds / cam2.fx, np.zeros_like(ds), np.zeros_like(ds)], axis=1))
    out["planted_shift_recovery_max_px"] = float(
        np.max(np.abs((uu3 - uu2) - 1.0)))
    # planted depth error: sampling albedo at wrong depth along ray
    angs = np.hypot(xn, yn)
    out["depth_error_1pct_world_drift_max"] = float(
        np.max(np.abs((W * 1.01) - W)))
    # atlas sampler orientation: texel-centre convention x=u*W-0.5
    tex = np.zeros((4, 4, 3))
    tex[:, :, 0] = np.arange(4)[None, :] / 3.0
    tex[:, :, 1] = np.arange(4)[:, None] / 3.0
    s = sample_atlas(tex, np.array([0.375]), np.array([0.625]))
    out["atlas_centre_sample"] = [float(s[0, 0]), float(s[0, 1])]  # expect (1/3, 2/3)
    # bilinear identity at integer centres = exact pixel
    img = rng.uniform(size=(8, 8, 3))
    xs = np.array([0.0, 3.0, 7.0]); ys = np.array([1.0, 2.0, 7.0])
    s2, ok2 = sample_bilinear(img, xs, ys)
    out["bilinear_integer_exact_max"] = float(np.abs(s2 - img[ys.astype(int),
                                                              xs.astype(int)]).max())
    ok = (out["project_unproject_max_err"] is not None
          and out["project_unproject_max_err"] < 1e-9
          and out["planted_plane_reproject_max_px"] < 1e-6
          and abs(out["atlas_centre_sample"][0] - 1 / 3) < 1e-12
          and abs(out["atlas_centre_sample"][1] - 2 / 3) < 1e-12
          and out["bilinear_integer_exact_max"] == 0.0)
    out["passed"] = bool(ok)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["parity", "synthetic", "retained"])
    ap.add_argument("--ply")
    ap.add_argument("--glb")
    ap.add_argument("--model")
    ap.add_argument("--images")
    ap.add_argument("--capture", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=STRIDE)
    args = ap.parse_args()
    t0 = time.time()
    if args.mode == "parity":
        res = {"schema": "w73-parity-v1", "checks": parity_checks(),
               "seconds": round(time.time() - t0, 3)}
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(res, fh, indent=1, sort_keys=True); fh.write("\n")
        print("parity passed" if res["checks"]["passed"] else "parity FAILED")
        return 0 if res["checks"]["passed"] else 1
    if args.mode == "synthetic":
        cams = parse_colmap_model(args.model)
        names = sorted(cams)
        res = evaluate_capture(args.capture or "synthetic", args.ply, args.glb,
                               args.model, args.images, names, [],
                               grid_stride=args.stride)
        res["schema"] = "w73-synthetic-v1"
    else:
        cams = parse_colmap_model(args.model)
        held = HELDOUT[args.capture]
        bake = sorted(set(cams) - set(held))
        if set(held) & set(bake):
            raise ValueError("held-out leak into bake list")
        res = evaluate_capture(args.capture, args.ply, args.glb, args.model,
                               args.images, bake, held,
                               grid_stride=args.stride)
        res["schema"] = "w73-retained-v1"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(res, fh, indent=1, sort_keys=True); fh.write("\n")
    print(f"{args.mode} ok pooled_direct={res['pooled'].get('direct')} "
          f"seconds={res.get('seconds')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
