#!/usr/bin/env python3
"""score_w2_mesh.py: replayable analytic-geometry scorer for W2 meshes (offline, stdlib only).

Scores a reconstructed PLY against an exact analytic truth (sphere, centre origin, radius R)
with FIXED deterministic sample sequences:

  accuracy     area-proportional triangle samples (fixed seed); the distance of a sampled
               mesh point to the true sphere is the analytic radial distance | |p| - R |
               (all samples counted).
  completeness ALL fibonacci sphere samples (fixed sequence); EXACT point-to-triangle
               distance via an AABB BVH with branch-and-bound and NO search cap. Only an
               empty mesh produces censored samples; every sample of a non-empty mesh gets
               an exact distance, and the denominator is always the full sample count
               (recall = hits / total samples, never hits / found).
  F-score      precision/recall/F at explicit taus, reported with the tau values.

Depth analysis (--depth-dir + --model): each AMDP artifact carries its own camera
(id, width/height, intrinsics, world-to-camera rotation/translation, scale) and a
checksum; the header is parsed and validated, never inferred from file size. The
truth ray test runs in CAMERA space: with p_cam = R*p_world + t the world origin sits at
t, the pixel ray is d = (dx, dy, 1) with INTEGER pixel coordinates dx = (x-cx)/fx,
dy = (y-cy)/fy — the AMDP intrinsics already use integer pixel centers because the
COLMAP text import subtracts 0.5 from the file principal point (src/colmap/model.cpp),
so this is exactly equivalent to (x+0.5 - file_cx)/fx with the original COLMAP/render
intrinsics (render samples x+0.5, src/geometry/raster.cpp). The quadratic
|s*d - t|^2 = R^2 has a = 1+dx^2+dy^2, b = -2*(d.t), c = |t|^2 - R^2; the positive root
divided by 2a is the camera-z of the visible sphere surface. Depth error is scored ONLY
over valid truth hits; predicted-on-background and missed-foreground are counted
separately, and valid_hits + missed_foreground must equal the foreground count.
The artifact pose/intrinsics are cross-validated against the COLMAP model (PINHOLE only;
intrinsics must equal the pixel-center resize scaledIntrinsics() of the imported camera,
camera.cpp).

Self-tests (--self-test, in an owned temp directory): empty mesh (all censored), octahedron
(exact expected distances), missing-side plane, the long-triangle BVH regression, BVH vs
brute-force equality on a random mesh, analytic ray checks (centre z = 2 at distance 3,
off-axis independent formula, foreground count, rotation equivalence camera vs world
space), and an AMDP write/read roundtrip with checksum rejection and count consistency.

Exit code 0 on success, 1 on invalid input. No network, no ML, no third-party packages.
"""
import argparse
import bisect
import json
import math
import os
import random
import struct
import sys
import tempfile


def read_ply(path):
    with open(path, 'rb') as f:
        assert f.readline().strip() == b'ply', 'not a ply'
        elements = []
        fmt = None
        while True:
            line = f.readline()
            if not line:
                raise RuntimeError('no end_header')
            tok = line.split()
            if not tok:
                continue
            if tok[0] == b'format':
                fmt = tok[1].decode()
            elif tok[0] == b'element':
                elements.append([tok[1].decode(), int(tok[2]), []])
            elif tok[0] == b'property':
                if tok[1] == b'list':
                    elements[-1][2].append(('list', tok[2].decode(), tok[3].decode()))
                else:
                    elements[-1][2].append((tok[1].decode(), tok[2].decode()))
            elif tok[0] == b'end_header':
                break
        assert fmt == 'binary_little_endian', fmt
        verts, tris = [], []
        for name, count, props in elements:
            if name == 'vertex':
                scalar_formats = {
                    'char': 'b', 'int8': 'b', 'uchar': 'B', 'uint8': 'B',
                    'short': 'h', 'int16': 'h', 'ushort': 'H', 'uint16': 'H',
                    'int': 'i', 'int32': 'i', 'uint': 'I', 'uint32': 'I',
                    'float': 'f', 'float32': 'f', 'double': 'd', 'float64': 'd',
                }
                vfmt = '<' + ''.join(scalar_formats[t] for t, *_ in props)
                vsize = struct.calcsize(vfmt)
                raw = f.read(vsize * count)
                for i in range(count):
                    rec = struct.unpack_from(vfmt, raw, i * vsize)
                    verts.append((rec[0], rec[1], rec[2]))
            elif name == 'face':
                cnt_t, idx_t = props[0][1], props[0][2]
                csize = {'uchar': 1, 'uint8': 1, 'ushort': 2, 'uint16': 2}.get(cnt_t, 4)
                isize = {'uchar': 1, 'uint8': 1, 'ushort': 2, 'uint16': 2, 'int': 4,
                         'uint': 4, 'uint32': 4, 'int32': 4}.get(idx_t, 4)
                ccode = '<B' if csize == 1 else ('<H' if csize == 2 else '<I')
                icode = '<B' if isize == 1 else ('<H' if isize == 2 else '<I')
                data = f.read()
                off = 0
                for _ in range(count):
                    c = struct.unpack_from(ccode, data, off)[0]
                    off += csize
                    idx = struct.unpack_from(icode[0] + icode[1] * c, data, off)
                    off += isize * c
                    tris.append(tuple(idx[:3]))
    return verts, tris


def write_ply(path, verts, tris):
    with open(path, 'wb') as f:
        f.write(b'ply\nformat binary_little_endian 1.0\n')
        f.write(('element vertex %d\n' % len(verts)).encode())
        f.write(b'property float x\nproperty float y\nproperty float z\n')
        f.write(('element face %d\n' % len(tris)).encode())
        f.write(b'property list uchar uint vertex_indices\nend_header\n')
        for v in verts:
            f.write(struct.pack('<fff', *v))
        for t in tris:
            f.write(struct.pack('<BIII', 3, *t))


def tri_area(pa, pb, pc):
    u = [pb[i] - pa[i] for i in range(3)]
    v = [pc[i] - pa[i] for i in range(3)]
    c = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
    return 0.5 * math.sqrt(c[0] ** 2 + c[1] ** 2 + c[2] ** 2)


def closest_point_triangle(p, a, b, c):
    # Ericson, Real-Time Collision Detection 5.1.5
    ab = [b[i] - a[i] for i in range(3)]
    ac = [c[i] - a[i] for i in range(3)]
    ap = [p[i] - a[i] for i in range(3)]
    d1 = sum(ab[i] * ap[i] for i in range(3))
    d2 = sum(ac[i] * ap[i] for i in range(3))
    if d1 <= 0 and d2 <= 0:
        return a
    bp = [p[i] - b[i] for i in range(3)]
    d3 = sum(ab[i] * bp[i] for i in range(3))
    d4 = sum(ac[i] * bp[i] for i in range(3))
    if d3 >= 0 and d4 <= d3:
        return b
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        v = d1 / (d1 - d3) if d1 != d3 else 0.0
        return tuple(a[i] + v * ab[i] for i in range(3))
    cp = [p[i] - c[i] for i in range(3)]
    d5 = sum(ab[i] * cp[i] for i in range(3))
    d6 = sum(ac[i] * cp[i] for i in range(3))
    if d6 >= 0 and d5 <= d6:
        return c
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        w = d2 / (d2 - d6) if d2 != d6 else 0.0
        return tuple(a[i] + w * ac[i] for i in range(3))
    va = d3 * d6 - d5 * d4
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0:
        denom = (d4 - d3) + (d5 - d6)
        w = (d4 - d3) / denom if denom else 0.0
        return tuple(b[i] + w * (c[i] - b[i]) for i in range(3))
    denom = 1.0 / (va + vb + vc) if (va + vb + vc) else 0.0
    v = vb * denom
    w = vc * denom
    return tuple(a[i] + ab[i] * v + ac[i] * w for i in range(3))


class TriBVH:
    """Exact nearest-triangle structure: AABB BVH + branch and bound, NO search cap.

    nearest(p) returns the exact minimum point-to-triangle distance over ALL triangles,
    or None only for an empty mesh. The old centroid-grid early exit (cell distance used
    as a triangle bound) was invalid for long triangles; the AABB bound used here is a
    true lower bound for every triangle below a node.
    """

    def __init__(self, verts, tris):
        self.verts = verts
        self.tris = tris
        n = len(tris)
        self.cent = []
        self.tlo = []
        self.thi = []
        for (a, b, c) in tris:
            pa, pb, pc = verts[a], verts[b], verts[c]
            self.cent.append(tuple((pa[i] + pb[i] + pc[i]) / 3.0 for i in range(3)))
            self.tlo.append(tuple(min(pa[i], pb[i], pc[i]) for i in range(3)))
            self.thi.append(tuple(max(pa[i], pb[i], pc[i]) for i in range(3)))
        self.order = list(range(n))
        self.nlo = []
        self.nhi = []
        self.nleft = []
        self.nright = []
        self.ntris = []
        if n:
            self._build(0, n)

    def _build(self, start, end):
        idx = len(self.nlo)
        lo = [math.inf] * 3
        hi = [-math.inf] * 3
        for t in range(start, end):
            ti = self.order[t]
            for i in range(3):
                if self.tlo[ti][i] < lo[i]:
                    lo[i] = self.tlo[ti][i]
                if self.thi[ti][i] > hi[i]:
                    hi[i] = self.thi[ti][i]
        self.nlo.append(tuple(lo))
        self.nhi.append(tuple(hi))
        self.nleft.append(-1)
        self.nright.append(-1)
        self.ntris.append(None)
        if end - start <= 8:
            self.ntris[idx] = self.order[start:end]
            return idx
        axis = max(range(3), key=lambda i: hi[i] - lo[i])
        seg = sorted(self.order[start:end], key=lambda t: self.cent[t][axis])
        self.order[start:end] = seg
        mid = (start + end) // 2
        self.nleft[idx] = self._build(start, mid)
        self.nright[idx] = self._build(mid, end)
        return idx

    def nearest(self, p):
        if not self.tris:
            return None
        best = math.inf
        stack = [0]
        while stack:
            ni = stack.pop()
            lo = self.nlo[ni]
            hi = self.nhi[ni]
            d2 = 0.0
            for i in range(3):
                if p[i] < lo[i]:
                    d2 += (lo[i] - p[i]) ** 2
                elif p[i] > hi[i]:
                    d2 += (p[i] - hi[i]) ** 2
            if d2 >= best * best:
                continue
            tris = self.ntris[ni]
            if tris is not None:
                for t in tris:
                    a, b, c = self.tris[t]
                    q = closest_point_triangle(p, self.verts[a], self.verts[b], self.verts[c])
                    d = math.dist(p, q)
                    if d < best:
                        best = d
            else:
                stack.append(self.nleft[ni])
                stack.append(self.nright[ni])
        return best


def brute_nearest(verts, tris, p):
    if not tris:
        return None
    best = math.inf
    for (a, b, c) in tris:
        q = closest_point_triangle(p, verts[a], verts[b], verts[c])
        d = math.dist(p, q)
        if d < best:
            best = d
    return best


def fibonacci_sphere(n, r):
    ga = math.pi * (3 - math.sqrt(5.0))
    pts = []
    for i in range(n):
        y = 1 - (i / float(n - 1)) * 2 if n > 1 else 0.0
        rad = math.sqrt(max(0.0, 1 - y * y))
        th = ga * i
        pts.append((r * math.cos(th) * rad, r * y, r * math.sin(th) * rad))
    return pts


def quantile(v, p):
    if not v:
        return None
    v = sorted(v)
    pos = p * (len(v) - 1)
    lo = int(math.floor(pos))
    f = pos - lo
    hi = min(lo + 1, len(v) - 1)
    return v[lo] * (1 - f) + v[hi] * f


def stats(v):
    if not v:
        return {'n': 0}
    s = sorted(v)
    return {'n': len(s), 'mean': sum(s) / len(s), 'median': quantile(s, 0.5),
            'p90': quantile(s, 0.9), 'p95': quantile(s, 0.95), 'max': s[-1]}


def score_mesh(mesh_path, radius, n_acc, n_comp, seed, taus):
    verts, tris = read_ply(mesh_path)
    # accuracy: area-proportional triangle sampling, fixed seed; distance to the true
    # sphere is the analytic radial distance | |p| - R |
    areas = [tri_area(verts[a], verts[b], verts[c]) for a, b, c in tris]
    prefix = []
    run = 0.0
    for a in areas:
        run += a
        prefix.append(run)
    rng = random.Random(seed)
    acc = []
    total = run
    for _ in range(n_acc):
        if total <= 0:
            break
        t = bisect.bisect_left(prefix, rng.random() * total)
        a, b, c = tris[t]
        pa, pb, pc = verts[a], verts[b], verts[c]
        s, t2 = math.sqrt(rng.random()), rng.random()
        p = tuple((1 - s) * pa[i] + s * (1 - t2) * pb[i] + s * t2 * pc[i] for i in range(3))
        acc.append(abs(math.dist(p, (0, 0, 0)) - radius))
    # completeness: ALL fibonacci samples, EXACT point-to-triangle (BVH, no cap)
    bvh = TriBVH(verts, tris) if tris else None
    comp = []
    censored = 0
    for p in fibonacci_sphere(n_comp, radius):
        d = bvh.nearest(p) if bvh else None
        if d is None:
            censored += 1
            comp.append(None)
        else:
            comp.append(d)
    out = {
        'mesh': mesh_path, 'vertices': len(verts), 'triangles': len(tris),
        'truth': {'kind': 'sphere', 'centre': [0, 0, 0], 'radius': radius},
        'samples': {'accuracy_n': n_acc, 'completeness_n': n_comp, 'seed': seed,
                    'completeness_method': 'exact point-to-triangle, AABB BVH branch-and-bound, '
                                           'no cap; censored only for an empty mesh'},
        'accuracy_all_samples': stats(acc),
        'completeness_all_samples': stats([d for d in comp if d is not None]),
        'completeness_censored_misses': censored,
        'completeness_total': n_comp,
        'fscore': {},
    }
    for tau in taus:
        prec = (sum(1 for d in acc if d <= tau) / len(acc)) if acc else 0.0
        rec = (sum(1 for d in comp if d is not None and d <= tau) / n_comp) if n_comp else 0.0
        f = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
        out['fscore'][str(tau)] = {'tau': tau, 'precision': prec,
                                   'recall_all_samples': rec, 'f': f}
    return out


# ---------------- AMDP depth artifacts + analytic ray truth ----------------

_FNV_OFFSET = 0xcbf29ce484222325
_FNV_PRIME = 0x100000001b3
_MASK64 = (1 << 64) - 1


def fnv1a(data):
    h = _FNV_OFFSET
    for b in data:
        h ^= b
        h = (h * _FNV_PRIME) & _MASK64
    return h


def read_depth_artifact(path):
    """Parse the native AMDP depth artifact (src/app/stage_artifacts.h writeDepth):
    magic+version, header (viewId, full camera, scale, depth range, pixel count),
    payload of 41-byte records, trailing FNV-1a checksum. Nothing is inferred from
    file size; sizes, count and checksum are all validated."""
    data = open(path, 'rb').read()
    if len(data) < 20 or data[:4] != b'AMDP':
        raise ValueError('%s is not an AMDP file' % path)
    version = struct.unpack_from('<I', data, 4)[0]
    if version != 1:
        raise ValueError('%s: schema version %d, this scorer reads version 1' % (path, version))
    off = 8
    view_id = struct.unpack_from('<Q', data, off)[0]; off += 8
    cam_id = struct.unpack_from('<Q', data, off)[0]; off += 8
    w = struct.unpack_from('<I', data, off)[0]; off += 4
    h = struct.unpack_from('<I', data, off)[0]; off += 4
    model = struct.unpack_from('<I', data, off)[0]; off += 4
    params = struct.unpack_from('<9d', data, off); off += 72
    rot = struct.unpack_from('<9d', data, off); off += 72
    trans = struct.unpack_from('<3d', data, off); off += 24
    off += 8  # calibrationVersion
    scale = struct.unpack_from('<d', data, off)[0]; off += 8
    min_d = struct.unpack_from('<d', data, off)[0]; off += 8
    max_d = struct.unpack_from('<d', data, off)[0]; off += 8
    off += 1  # rangeFromSparse
    count = struct.unpack_from('<Q', data, off)[0]; off += 8
    header_end = off
    payload_len = count * 41
    if count == 0 or count != w * h:
        raise ValueError('%s: %d pixels for a %dx%d camera' % (path, count, w, h))
    if len(data) != header_end + payload_len + 8:
        raise ValueError('%s: file size %d does not match header+payload+checksum' %
                         (path, len(data)))
    payload = data[header_end:header_end + payload_len]
    checksum = struct.unpack_from('<Q', data, header_end + payload_len)[0]
    if fnv1a(payload) != checksum:
        raise ValueError('%s: payload checksum mismatch' % path)
    rec = struct.Struct('<ddddIIB')
    px = []
    for i in range(count):
        d, idp, cost, cost2, plane, sup, val = rec.unpack_from(payload, i * 41)
        px.append((d, val))
    return {'view_id': view_id, 'camera_id': cam_id, 'width': w, 'height': h,
            'model': model, 'fx': params[0], 'fy': params[1], 'cx': params[2], 'cy': params[3],
            'R': [list(rot[0:3]), list(rot[3:6]), list(rot[6:9])], 't': list(trans),
            'scale': scale, 'min_depth': min_d, 'max_depth': max_d, 'pixels': px}


def quat_R(qw, qx, qy, qz):
    n = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    qw, qx, qy, qz = qw / n, qx / n, qy / n, qz / n
    return [[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy)],
            [2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx)],
            [2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)]]


def load_model(model_dir):
    cams = {}
    for l in open(os.path.join(model_dir, 'cameras.txt')):
        if l.startswith('#') or not l.strip():
            continue
        p = l.split()
        cams[int(p[0])] = dict(model=p[1], w=int(p[2]), h=int(p[3]),
                               params=list(map(float, p[4:])))
    lines = [l.rstrip('\n') for l in open(os.path.join(model_dir, 'images.txt'))
             if not l.startswith('#')]
    views = {}
    i = 0
    while i < len(lines):
        p = lines[i].split()
        i += 2  # each image is a header line plus a (possibly empty) POINTS2D line
        views[int(p[0])] = dict(q=list(map(float, p[1:5])), t=list(map(float, p[5:8])),
                                cam=int(p[8]), name=p[9])
    return cams, views


def ray_sphere_z(dx, dy, t, r):
    """Camera-space ray/sphere test. Ray d = (dx, dy, 1) from the camera origin, sphere
    centre t (the world origin in camera space), radius r. Returns the camera-z of the
    visible (near) intersection, or None. a is d.d (d is deliberately unnormalized, so
    the ray parameter IS camera-z)."""
    a = 1.0 + dx * dx + dy * dy
    b = -2.0 * (dx * t[0] + dy * t[1] + t[2])
    c = t[0] * t[0] + t[1] * t[1] + t[2] * t[2] - r * r
    disc = b * b - 4.0 * a * c
    if disc <= 0:
        return None
    s = math.sqrt(disc)
    s1 = (-b - s) / (2.0 * a)
    if s1 > 0:
        return s1
    s2 = (-b + s) / (2.0 * a)
    return s2 if s2 > 0 else None  # camera inside the sphere: exit surface


def depth_analysis(depth_dir, model_dir, radius, view_ids):
    cams, views = load_model(model_dir)
    out = {}
    for vid in view_ids:
        art = read_depth_artifact(os.path.join(depth_dir, '%d.depth' % vid))
        if art['model'] != 0:
            raise ValueError('view %d: only PINHOLE (model 0) is supported, got %d'
                             % (vid, art['model']))
        # cross-validate the artifact camera against the COLMAP model: pose must match
        # images.txt exactly, and the intrinsics must be the pixel-center resize
        # scaledIntrinsics() (src/geometry/camera.cpp) of the IMPORTED model camera at
        # the artifact's scale. The text import subtracts 0.5 from the principal point
        # (src/colmap/model.cpp:136), so imported cx = file cx - 0.5 and the artifact
        # stores s*file_cx - 0.5; the ray loop below uses INTEGER pixel indices with
        # these post-import intrinsics, which is exactly (x+0.5 - file_cx)/fx with the
        # original COLMAP/render intrinsics.
        view = views[vid]
        cam = cams[view['cam']]
        if cam['model'] != 'PINHOLE':
            raise ValueError('view %d: model camera is %s, only PINHOLE supported'
                             % (vid, cam['model']))
        R = quat_R(*view['q'])
        t = view['t']
        for i in range(3):
            for j in range(3):
                if abs(art['R'][i][j] - R[i][j]) > 1e-9:
                    raise ValueError('view %d: artifact rotation != images.txt' % vid)
            if abs(art['t'][i] - t[i]) > 1e-9:
                raise ValueError('view %d: artifact translation != images.txt' % vid)
        s = art['scale']
        exp = [cam['params'][0] * s, cam['params'][1] * s,
               s * cam['params'][2] - 0.5, s * cam['params'][3] - 0.5]
        got = [art['fx'], art['fy'], art['cx'], art['cy']]
        for e, g in zip(exp, got):
            if abs(e - g) > 1e-9:
                raise ValueError('view %d: artifact intrinsics %s != pixel-center resize %s'
                                 % (vid, got, exp))
        if abs(art['width'] - cam['w'] * s) > 1.0 or abs(art['height'] - cam['h'] * s) > 1.0:
            raise ValueError('view %d: artifact %dx%d != model %dx%d at scale %g'
                             % (vid, art['width'], art['height'], cam['w'], cam['h'], s))
        w, h = art['width'], art['height']
        fx, fy, cx, cy = art['fx'], art['fy'], art['cx'], art['cy']
        tcam = art['t']
        px = art['pixels']
        fg = 0
        hits = 0
        on_bg = 0
        missed = 0
        errs = []
        for y in range(h):
            dy = (y - cy) / fy  # integer pixel index; AMDP intrinsics are post-import
            base = y * w
            for x in range(w):
                dx = (x - cx) / fx
                d, val = px[base + x]
                z = ray_sphere_z(dx, dy, tcam, radius)  # shared camera-space formula
                if z is None:
                    if val:
                        on_bg += 1
                    continue
                fg += 1
                if val:
                    hits += 1
                    errs.append(abs(d - z))
                else:
                    missed += 1
        out[vid] = {'truth_foreground_pixels': fg, 'valid_hits': hits,
                    'depth_error_over_valid_hits': stats(errs),
                    'predicted_on_background': on_bg, 'missed_foreground': missed,
                    'consistency_ok': hits + missed == fg,
                    'scale': s, 'declared_depth_range': [art['min_depth'], art['max_depth']]}
    return out


# ---------------- self tests ----------------

def write_depth_artifact(path, view_id, w, h, fx, fy, cx, cy, R, t, scale, pixels,
                         min_d=0.0, max_d=0.0):
    header = struct.pack('<4sI', b'AMDP', 1)
    header += struct.pack('<Q', view_id)
    header += struct.pack('<Q', 1)  # camera id
    header += struct.pack('<II', w, h)
    header += struct.pack('<I', 0)  # PINHOLE
    header += struct.pack('<9d', fx, fy, cx, cy, 0, 0, 0, 0, 0)
    header += struct.pack('<9d', *[v for row in R for v in row])
    header += struct.pack('<3d', *t)
    header += struct.pack('<Q', 1)  # calibrationVersion
    header += struct.pack('<d', scale)
    header += struct.pack('<d', min_d)
    header += struct.pack('<d', max_d)
    header += struct.pack('<B', 0)
    header += struct.pack('<Q', len(pixels))
    payload = b''.join(struct.pack('<ddddIIB', d, 1.0 / d if d > 0 else 0.0, 0.0, 0.0, 0, 1,
                                   1 if val else 0) for d, val in pixels)
    with open(path, 'wb') as f:
        f.write(header)
        f.write(payload)
        f.write(struct.pack('<Q', fnv1a(payload)))


def self_test():
    import shutil
    tmpdir = tempfile.mkdtemp(prefix='score_w2_mesh_selftest_')
    ok = True
    try:
        # 1. empty mesh: everything censored
        write_ply(os.path.join(tmpdir, 'empty.ply'), [], [])
        r = score_mesh(os.path.join(tmpdir, 'empty.ply'), 1.0, 100, 1000, 1, [0.02])
        good = r['completeness_censored_misses'] == 1000 and \
            r['fscore']['0.02']['recall_all_samples'] == 0.0
        ok &= good
        print('empty mesh: censored=%d recall=%s ok=%s' % (
            r['completeness_censored_misses'], r['fscore']['0.02']['recall_all_samples'], good))

        # 2. octahedron inscribed in the unit sphere
        ov = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
        ot = [(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4), (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5)]
        write_ply(os.path.join(tmpdir, 'octa.ply'), ov, ot)
        r = score_mesh(os.path.join(tmpdir, 'octa.ply'), 1.0, 2000, 5000, 7, [0.02, 0.5, 0.6])
        c = r['completeness_all_samples']
        print('octahedron: completeness median %.4f max %.4f (expected max = 1-1/sqrt(3) = '
              '0.4226), recall@0.5=%.3f' % (c['median'], c['max'],
                                            r['fscore']['0.5']['recall_all_samples']))
        good = 0.0 < c['median'] <= 0.42265 + 1e-4 and c['max'] <= 0.42265 + 1e-4 \
            and r['fscore']['0.5']['recall_all_samples'] == 1.0
        ok &= good

        # 3. missing-side plane: +y sphere samples (y > 0.5) must fail tau=0.5
        write_ply(os.path.join(tmpdir, 'plane.ply'), [(1, 0, 0), (-1, 0, 0), (0, 0, 1)], [(0, 1, 2)])
        r = score_mesh(os.path.join(tmpdir, 'plane.ply'), 1.0, 100, 5000, 7, [0.5])
        pts = fibonacci_sphere(5000, 1.0)
        v, t = read_ply(os.path.join(tmpdir, 'plane.ply'))
        bvh = TriBVH(v, t)
        far = sum(1 for p in pts if p[1] > 0.5 and (bvh.nearest(p) or 9) > 0.5)
        near = sum(1 for p in pts if p[1] > 0.5)
        print('missing-side: +y samples failing tau=0.5: %d/%d' % (far, near))
        good = far == near
        ok &= good

        # 4. long-triangle regression: the old centroid-grid early exit returned 0.15 here;
        # exact answer is |(0.01,-0.01,-0.01)| = 0.01*sqrt(3) = 0.017320508...
        lv = [(0.15, 0, 0), (0.15, 0.02, 0), (0.15, 0, 0),
              (0.01, -0.01, -0.01), (3, -0.01, -0.01), (3, 1, 0)]
        lt = [(0, 1, 2), (3, 4, 5)]
        write_ply(os.path.join(tmpdir, 'long.ply'), lv, lt)
        v, t = read_ply(os.path.join(tmpdir, 'long.ply'))
        bvh = TriBVH(v, t)
        got = bvh.nearest((0.0, 0.0, 0.0))
        exp = brute_nearest(v, t, (0.0, 0.0, 0.0))
        print('long-triangle: bvh=%.12f brute=%.12f expected=0.017320508076' % (got, exp))
        # verts are float32 in the PLY, so allow float32 rounding vs the double constant
        good = abs(got - 0.017320508075688775) < 1e-6 and abs(got - exp) < 1e-12 and got < 0.15
        ok &= good

        # 5. BVH == brute force on a random mesh, random queries
        rng = random.Random(99)
        rv = [tuple(rng.uniform(-1, 1) for _ in range(3)) for _ in range(120)]
        rt = [tuple(rng.randrange(120) for _ in range(3)) for _ in range(300)]
        write_ply(os.path.join(tmpdir, 'rand.ply'), rv, rt)
        v, t = read_ply(os.path.join(tmpdir, 'rand.ply'))
        bvh = TriBVH(v, t)
        maxdiff = 0.0
        for _ in range(200):
            p = tuple(rng.uniform(-1.5, 1.5) for _ in range(3))
            maxdiff = max(maxdiff, abs(bvh.nearest(p) - brute_nearest(v, t, p)))
        print('bvh vs brute on random mesh: max |diff| = %.3g' % maxdiff)
        good = maxdiff < 1e-12
        ok &= good

        # 6. analytic ray checks in camera space
        z = ray_sphere_z(0.0, 0.0, (0.0, 0.0, 3.0), 1.0)
        good = abs(z - 2.0) < 1e-12
        print('centre ray z = %.15f (expect 2)' % z)
        ok &= good
        # off-axis: independent normalized-direction formula (miss when perp2 > r^2)
        for dx, dy in [(0.25, 0.0), (0.1, -0.2), (0.2, 0.1), (-0.2, 0.25), (0.3, 0.2)]:
            t = (0.0, 0.0, 3.0)
            d = (dx, dy, 1.0)
            nd = math.sqrt(d[0] * d[0] + d[1] * d[1] + 1.0)
            u = (d[0] / nd, d[1] / nd, d[2] / nd)
            ut = u[0] * t[0] + u[1] * t[1] + u[2] * t[2]
            perp2 = 9.0 - ut * ut
            exp = (ut - math.sqrt(1.0 - perp2)) / nd if perp2 <= 1.0 else None
            got = ray_sphere_z(dx, dy, t, 1.0)
            good = (got is None and exp is None) or \
                (got is not None and exp is not None and abs(got - exp) < 1e-12)
            ok &= good
            if not good:
                print('off-axis MISMATCH dx=%g dy=%g got=%r exp=%r' % (dx, dy, got, exp))
        print('off-axis rays match independent formula (incl. miss case): ok=%s' % good)
        # foreground count at the synth rig intrinsics, 512x512: 100900 (independent count)
        f = 506.85414075451729
        fg = 0
        zmin = 9.0
        zmax = 0.0
        for y in range(512):
            dy = (y + 0.5 - 256.0) / f
            for x in range(512):
                dx = (x + 0.5 - 256.0) / f
                z = ray_sphere_z(dx, dy, (0.0, 0.0, 3.0), 1.0)
                if z is not None:
                    fg += 1
                    zmin = min(zmin, z)
                    zmax = max(zmax, z)
        print('rig fg count = %d (expect 100900), z in [%.9f, %.9f] (centre 2, silhouette 8/3)'
              % (fg, zmin, zmax))
        good = fg == 100900 and 2.0 <= zmin < 2.001 and zmax <= 8.0 / 3.0 + 1e-9
        ok &= good
        # rotation equivalence: world-space computation with C = -R^T t must give the same
        # fg count and z as the camera-space computation with centre t
        def rot_y(deg):
            a = math.radians(deg)
            return [[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]]
        for deg in (30.0, 90.0, 137.0):
            R = rot_y(deg)
            t = (0.0, 0.0, 3.0)  # camera looks at the world origin from distance 3
            C = [-sum(R[j][i] * t[j] for j in range(3)) for i in range(3)]  # -R^T t
            fg_w = 0
            zs = []
            for y in range(64):
                dy = (y + 0.5 - 32.0) / f
                for x in range(64):
                    dx = (x + 0.5 - 32.0) / f
                    dirw = [R[0][i] * dx + R[1][i] * dy + R[2][i] for i in range(3)]  # R^T d
                    a = sum(v * v for v in dirw)
                    b = 2.0 * sum(C[i] * dirw[i] for i in range(3))
                    c0 = sum(v * v for v in C) - 1.0
                    disc = b * b - 4 * a * c0
                    if disc > 0:
                        s1 = (-b - math.sqrt(disc)) / (2 * a)
                        if s1 > 0:
                            fg_w += 1
                            zs.append(s1)
            fg_c = 0
            zc = []
            for y in range(64):
                dy = (y + 0.5 - 32.0) / f
                for x in range(64):
                    dx = (x + 0.5 - 32.0) / f
                    z = ray_sphere_z(dx, dy, t, 1.0)
                    if z is not None:
                        fg_c += 1
                        zc.append(z)
            same = fg_w == fg_c and all(abs(a - b) < 1e-12 for a, b in zip(zs, zc))
            print('rotation %g deg: world fg=%d camera fg=%d equal=%s' % (deg, fg_w, fg_c, same))
            ok &= same

        # 7. AMDP roundtrip + depth_analysis consistency on a synthetic artifact
        mdir = os.path.join(tmpdir, 'model')
        os.makedirs(mdir)
        with open(os.path.join(mdir, 'cameras.txt'), 'w') as fh:
            fh.write('# test\n1 PINHOLE 8 6 4.0 4.0 4.0 3.0\n')
        with open(os.path.join(mdir, 'images.txt'), 'w') as fh:
            fh.write('# test\n1 1 0 0 0 0 0 3 1 v.png\n\n')
        ddir = os.path.join(tmpdir, 'depth')
        os.makedirs(ddir)
        w, h = 8, 6
        # model file says cx=4, cy=3; the import subtracts 0.5, so the artifact (scale 1)
        # stores cx=3.5, cy=2.5
        acx, acy = 3.5, 2.5  # post-import principal point (file cx=4, cy=3 minus 0.5)
        px = []
        for y in range(h):
            for x in range(w):
                dx = (x - acx) / 4.0  # integer pixel index with post-import intrinsics
                dy = (y - acy) / 4.0
                z = ray_sphere_z(dx, dy, (0, 0, 3), 1.0)
                if z is not None and (x + y) % 2 == 0:
                    px.append((z + 0.01, True))   # valid hit, known +0.01 error
                elif z is None and x == 0:
                    px.append((5.0, True))         # predicted on background
                else:
                    px.append((0.0, False))
        write_depth_artifact(os.path.join(ddir, '1.depth'), 1, w, h, 4.0, 4.0, acx, acy,
                             [[1, 0, 0], [0, 1, 0], [0, 0, 1]], [0, 0, 3], 1.0, px,
                             min_d=1.65, max_d=4.35)
        res = depth_analysis(ddir, mdir, 1.0, [1])
        r1 = res[1]
        fg_exp = sum(1 for y in range(h) for x in range(w)
                     if ray_sphere_z((x - acx) / 4.0, (y - acy) / 4.0, (0, 0, 3), 1.0)
                     is not None)
        good = (r1['consistency_ok'] and r1['truth_foreground_pixels'] == fg_exp
                and r1['valid_hits'] + r1['missed_foreground'] == r1['truth_foreground_pixels']
                and abs(r1['depth_error_over_valid_hits']['mean'] - 0.01) < 1e-12
                and r1['depth_error_over_valid_hits']['n'] == r1['valid_hits'])
        print('amdp roundtrip: fg=%d hits=%d missed=%d onbg=%d consistency_ok=%s ok=%s'
              % (r1['truth_foreground_pixels'], r1['valid_hits'], r1['missed_foreground'],
                 r1['predicted_on_background'], r1['consistency_ok'], good))
        ok &= good
        # 8. regression through the REAL depth_analysis path at the synth rig
        # intrinsics: 512x512, fx=fy=506.85414075451729, file cx=cy=256 -> stored
        # cx=cy=255.5 after the COLMAP import; integer pixel indices must give exactly
        # 100900 foreground pixels (independent direct camera-space count).
        rdir = os.path.join(tmpdir, 'rig')
        os.makedirs(os.path.join(rdir, 'model'))
        os.makedirs(os.path.join(rdir, 'depth'))
        with open(os.path.join(rdir, 'model', 'cameras.txt'), 'w') as fh:
            fh.write('# test\n1 PINHOLE 512 512 506.85414075451729 506.85414075451729 256 256\n')
        with open(os.path.join(rdir, 'model', 'images.txt'), 'w') as fh:
            fh.write('# test\n1 1 0 0 0 0 0 3 1 v.png\n\n')
        rig_px = [(0.0, False)] * (512 * 512)  # all invalid: hits=0, missed=fg
        write_depth_artifact(os.path.join(rdir, 'depth', '1.depth'), 1, 512, 512,
                             506.85414075451729, 506.85414075451729, 255.5, 255.5,
                             [[1, 0, 0], [0, 1, 0], [0, 0, 1]], [0, 0, 3], 1.0, rig_px)
        rres = depth_analysis(os.path.join(rdir, 'depth'), os.path.join(rdir, 'model'), 1.0, [1])
        rr = rres[1]
        print('rig depth_analysis: fg=%d hits=%d missed=%d consistency_ok=%s (expect fg=100900)'
              % (rr['truth_foreground_pixels'], rr['valid_hits'], rr['missed_foreground'],
                 rr['consistency_ok']))
        good = rr['truth_foreground_pixels'] == 100900 and rr['valid_hits'] == 0 \
            and rr['missed_foreground'] == 100900 and rr['consistency_ok']
        ok &= good
        # checksum rejection
        bad = os.path.join(ddir, 'bad.depth')
        data = bytearray(open(os.path.join(ddir, '1.depth'), 'rb').read())
        data[-1] ^= 0xFF
        open(bad, 'wb').write(bytes(data))
        try:
            read_depth_artifact(bad)
            good = False
            print('checksum rejection: FAILED (corrupt file accepted)')
        except ValueError as e:
            print('checksum rejection: ok (%s)' % e)
        ok &= good
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    print('self-test', 'PASS' if ok else 'FAIL')
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mesh')
    ap.add_argument('--radius', type=float, default=1.0)
    ap.add_argument('--accuracy-samples', type=int, default=60000)
    ap.add_argument('--completeness-samples', type=int, default=50000)
    ap.add_argument('--seed', type=int, default=12345)
    ap.add_argument('--taus', default='0.02,0.04,0.1')
    ap.add_argument('--out')
    ap.add_argument('--depth-dir')
    ap.add_argument('--model')
    ap.add_argument('--views', default='')
    ap.add_argument('--self-test', action='store_true')
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if not args.mesh:
        ap.error('--mesh required')
    taus = [float(t) for t in args.taus.split(',')]
    result = score_mesh(args.mesh, args.radius, args.accuracy_samples, args.completeness_samples,
                        args.seed, taus)
    if args.depth_dir and args.model:
        vids = [int(v) for v in args.views.split(',') if v]
        result['depth_analysis'] = depth_analysis(args.depth_dir, args.model, args.radius, vids)
    text = json.dumps(result, indent=2)
    if args.out:
        with open(args.out, 'w') as f:
            f.write(text + '\n')
    print(text)
    return 0


if __name__ == '__main__':
    sys.exit(main())
