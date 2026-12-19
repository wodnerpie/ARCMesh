#!/usr/bin/env python3
"""score_dtu_mesh.py: replayable offline scorer of a W2 reconstruction against the DTU
scan1 structured-light truth (stdlib only, no ML, no network).

Predeclared NON-OFFICIAL dev proxy (official protocol = PointCompareMain/ComputeStat_web
with the 3D ObsMask; NOT applied here, no claim of official equivalence):
  completeness: N deterministic stl points ABOVE the ground plane (Plane1.mat P,
                P'*[Q;1] > 0 - the official completeness convention), exact
                point-to-triangle distance to the mesh via the exact AABB BVH imported
                from tools/score_w2_mesh.py (no search cap). Distances > --cap-mm are
                CENSORED: counted in the denominator and fail every tau <= cap.
  accuracy:     M area-weighted mesh samples (fixed seed), distance to the nearest stl
                POINT via a uniform grid with expanding rings. Not-found beyond the ring
                cap is CENSORED the same way (never silently substituted).
  F-score at explicit --taus-mm (default 1,2,5,20 mm), units mm, alignment identity
  (poses exported in the stl/left-camera frame). Asymmetric measures are reported
  separately; the sampled mesh area and the mask omission are stated in the output.

Usage:
  python tools/score_dtu_mesh.py --mesh runs/<run>/mesh.ply \
      --truth data/dtu-mvs-scan1-rect-w2dev/truth --out benchmarks/w2/x.json \
      [--completeness-samples 3000] [--accuracy-samples 3000] [--seed 12345] \
      [--taus-mm 1,2,5,20] [--cap-mm 60]
      [--align-cameras NATIVE_MODEL_DIR REF_MODEL_DIR]
  python tools/score_dtu_mesh.py --self-test
Default sample counts are small enough to finish inside a 300 s shell; raise them for
tighter evidence (runtime scales roughly linearly).

--align-cameras applies ONE global positive-scale, orientation-preserving Sim(3)
fitted on the common registered camera CENTERS (COLMAP text models; matched by image
name; Umeyama scale + Horn quaternion rotation, the identical fit used by the W1
scorer tools/sfm_score.cpp) from the native model frame into the reference (truth)
frame, and transforms ONLY the mesh vertices after inference. No mesh ICP, no per-arm
truth cropping, no dropped cameras, no relabelled native scale. Reference poses are
offline evaluation only. Without the flag the score is the identity alignment used by
the calibrated runs (unchanged default).
"""
import argparse
import bisect
import json
import math
import os
import random
import struct
import sys
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_w2_mesh import TriBVH, read_ply, stats, tri_area  # noqa: E402


def _mat_elem(buf, p):
    tag = struct.unpack_from("<I", buf, p)[0]
    if tag >> 16:  # small data element format
        return tag & 0xFFFF, tag >> 16, buf[p + 4: p + 4 + (tag >> 16)], p + 8
    dtype, size = struct.unpack_from("<II", buf, p)
    return dtype, size, buf[p + 8: p + 8 + size], p + 8 + size


def _mat_parse_matrix(payload, out):
    p = 0
    _, _, aflags, p = _mat_elem(payload, p)
    cls = struct.unpack_from("<I", aflags, 0)[0] & 0xFF
    _, _, dims_raw, p = _mat_elem(payload, p)
    dims = struct.unpack_from("<%dI" % (len(dims_raw) // 4), dims_raw)
    _, _, name_raw, p = _mat_elem(payload, p)
    _, _, dpayload, p = _mat_elem(payload, p)
    out[name_raw.decode()] = (cls, dims, dpayload)


def mat_v5_variables(path):
    data = open(path, "rb").read()
    assert data[:6] == b"MATLAB"
    off = 128
    out = {}
    while off + 8 <= len(data):
        dtype, size = struct.unpack_from("<II", data, off)
        payload = data[off + 8: off + 8 + size]
        if dtype == 15:  # miCOMPRESSED
            buf = zlib.decompress(payload)
            p0 = 0
            while p0 + 8 <= len(buf):
                dt2, sz2 = struct.unpack_from("<II", buf, p0)
                assert dt2 == 14
                _mat_parse_matrix(buf[p0 + 8: p0 + 8 + sz2], out)
                p0 += 8 + sz2
        else:
            assert dtype == 14
            _mat_parse_matrix(payload, out)
        off += 8 + size
    return out


def mat_doubles(var):
    cls, dims, raw = var
    n = 1
    for d in dims:
        n *= d
    return list(struct.unpack("<%dd" % n, raw[:8 * n])), dims


# --- camera-center Sim(3) alignment seam (evaluation only) ---------------------
# The fit replicates tools/sfm_score.cpp exactly: centers C = -R^T t from COLMAP
# images.txt, matched by image name; Umeyama scale with the Horn quaternion rotation
# built from the same 4x4 Jacobi eigenproblem. Positive scale, det(R) = +1 by
# construction (unit quaternion), so the transform is orientation-preserving.


def read_colmap_images(model_dir):
    """name -> (qvec [qw,qx,qy,qz], tvec [tx,ty,tz]) from images.txt."""
    path = os.path.join(model_dir, "images.txt")
    out = {}
    with open(path, "r", encoding="utf-8") as f:
        # COLMAP images.txt: two lines per image (record, then the possibly-empty
        # points2D line); only comment lines are skipped, blank points lines are kept
        # so the pairing stays intact.
        lines = [l.rstrip("\r\n") for l in f if not l.startswith("#")]
    for i in range(0, len(lines) - 1, 2):
        parts = lines[i].split()
        qvec = [float(x) for x in parts[1:5]]
        tvec = [float(x) for x in parts[5:8]]
        out[parts[9]] = (qvec, tvec)
    return out


def quat_to_R(q):
    qw, qx, qy, qz = q
    n = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if not (n > 0.0) or not math.isfinite(n):
        raise ValueError("degenerate quaternion")
    qw, qx, qy, qz = qw / n, qx / n, qy / n, qz / n
    return [
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ]


def camera_center(qvec, tvec):
    R = quat_to_R(qvec)
    return [-(R[0][0] * tvec[0] + R[1][0] * tvec[1] + R[2][0] * tvec[2]),
            -(R[0][1] * tvec[0] + R[1][1] * tvec[1] + R[2][1] * tvec[2]),
            -(R[0][2] * tvec[0] + R[1][2] * tvec[1] + R[2][2] * tvec[2])]


def _mat3_mul_vec(R, v):
    return [sum(R[i][j] * v[j] for j in range(3)) for i in range(3)]


def _det3(R):
    return (R[0][0] * (R[1][1] * R[2][2] - R[1][2] * R[2][1])
            - R[0][1] * (R[1][0] * R[2][2] - R[1][2] * R[2][0])
            + R[0][2] * (R[1][0] * R[2][1] - R[1][1] * R[2][0]))


def horn_rotation(p, q):
    """Horn 1987 quaternion rotation maximizing sum (q_i . R p_i); same 4x4 matrix and
    Jacobi eigeniteration as tools/sfm_score.cpp::hornRotation."""
    s = [[0.0] * 3 for _ in range(3)]
    for pi, qi in zip(p, q):
        for i in range(3):
            for j in range(3):
                s[i][j] += pi[i] * qi[j]
    sxx, sxy, sxz = s[0]
    syx, syy, syz = s[1]
    szx, szy, szz = s[2]
    n = [
        [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
        [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
        [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
        [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
    ]
    a = [row[:] for row in n]
    v = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
    for _ in range(100):
        off = sum(a[i][j] * a[i][j] for i in range(4) for j in range(i + 1, 4))
        if off < 1e-30:
            break
        for i in range(4):
            for j in range(i + 1, 4):
                if abs(a[i][j]) < 1e-300:
                    continue
                theta = (a[j][j] - a[i][i]) / (2.0 * a[i][j])
                t = (1.0 if theta >= 0.0 else -1.0) / (abs(theta) + math.sqrt(theta * theta + 1.0))
                c = 1.0 / math.sqrt(t * t + 1.0)
                s_ = t * c
                for k in range(4):
                    aik, ajk = a[i][k], a[j][k]
                    a[i][k] = c * aik - s_ * ajk
                    a[j][k] = s_ * aik + c * ajk
                for k in range(4):
                    aki, akj = a[k][i], a[k][j]
                    a[k][i] = c * aki - s_ * akj
                    a[k][j] = s_ * aki + c * akj
                for k in range(4):
                    vik, vjk = v[k][i], v[k][j]
                    v[k][i] = c * vik - s_ * vjk
                    v[k][j] = s_ * vik + c * vjk
    best = max(range(4), key=lambda i: a[i][i])
    qw, qx, qy, qz = v[0][best], v[1][best], v[2][best], v[3][best]
    return quat_to_R([qw, qx, qy, qz])


def fit_sim3_camera_centers(native_dir, ref_dir, min_cameras=4):
    """One Sim(3) native->reference from common camera centers. Returns
    (scale, R, t, report). Raises ValueError on invalid/ill-conditioned input."""
    ours = read_colmap_images(native_dir)
    ref = read_colmap_images(ref_dir)
    scale, rotation, translation, report = fit_named_camera_centers(
        {name: camera_center(*pose) for name, pose in ours.items()},
        {name: camera_center(*pose) for name, pose in ref.items()},
        min_cameras,
    )
    report["native_model"] = native_dir
    report["reference_model"] = ref_dir
    return scale, rotation, translation, report


def fit_named_camera_centers(ours, ref, min_cameras=4):
    """Fit the same evaluation-only Sim(3) from camera centers keyed by image name."""
    common = sorted(name for name in ours if name in ref)
    if len(common) < min_cameras:
        raise ValueError("only %d common registered images (need >= %d): %s"
                         % (len(common), min_cameras, common))
    co = [ours[name] for name in common]
    cr = [ref[name] for name in common]
    for c in co + cr:
        if len(c) != 3 or not all(math.isfinite(x) for x in c):
            raise ValueError("invalid camera center")
    n = len(common)
    mo = [sum(c[i] for c in co) / n for i in range(3)]
    mr = [sum(c[i] for c in cr) / n for i in range(3)]
    p = [[c[i] - mo[i] for i in range(3)] for c in co]
    q = [[c[i] - mr[i] for i in range(3)] for c in cr]
    varp = sum(sum(x * x for x in pi) for pi in p) / n
    if not (varp > 0.0) or not math.isfinite(varp):
        raise ValueError("degenerate native centers (zero variance)")
    # ill-conditioned: centered centers must span 3D (smallest covariance eigenvalue)
    cov = [[sum(pi[i] * pi[j] for pi in p) / n for j in range(3)] for i in range(3)]
    eig = sorted(_jacobi_eigenvalues(cov))
    if eig[0] <= 1e-12 * max(eig[2], 1e-300):
        raise ValueError("ill-conditioned camera-center geometry (near-collinear centers)")
    R = horn_rotation(p, q)
    det = _det3(R)
    if det < 0.999:
        raise ValueError("fitted rotation is not orientation-preserving (det=%.6f)" % det)
    scale = sum(sum(q[i][j] * _mat3_mul_vec(R, p[i])[j] for j in range(3)) for i in range(n))
    scale /= varp * n
    if not (scale > 0.0) or not math.isfinite(scale):
        raise ValueError("non-positive or non-finite fitted scale")
    t = [mr[i] - scale * _mat3_mul_vec(R, mo)[i] for i in range(3)]
    residuals = []
    for i in range(n):
        tc = [scale * x + t[k] for k, x in enumerate(_mat3_mul_vec(R, co[i]))]
        residuals.append(math.dist(tc, cr[i]))
    report = {
        "method": "Umeyama scale + Horn quaternion on common registered camera centers "
                  "(identical fit to tools/sfm_score.cpp); positive scale, det(R)=+1",
        "n_cameras": n, "cameras": common,
        "scale": scale, "det_R": det,
        "rotation": R, "translation": t,
        "center_residuals": residuals,
        "center_residual_median": sorted(residuals)[n // 2],
        "center_residual_max": max(residuals),
    }
    return scale, R, t, report


def _jacobi_eigenvalues(m):
    a = [row[:] for row in m]
    for _ in range(50):
        off = sum(a[i][j] ** 2 for i in range(3) for j in range(i + 1, 3))
        if off < 1e-30:
            break
        for i in range(3):
            for j in range(i + 1, 3):
                if abs(a[i][j]) < 1e-300:
                    continue
                theta = (a[j][j] - a[i][i]) / (2.0 * a[i][j])
                t = (1.0 if theta >= 0.0 else -1.0) / (abs(theta) + math.sqrt(theta * theta + 1.0))
                c = 1.0 / math.sqrt(t * t + 1.0)
                s_ = t * c
                for k in range(3):
                    aik, ajk = a[i][k], a[j][k]
                    a[i][k] = c * aik - s_ * ajk
                    a[j][k] = s_ * aik + c * ajk
                for k in range(3):
                    aki, akj = a[k][i], a[k][j]
                    a[k][i] = c * aki - s_ * akj
                    a[k][j] = s_ * aki + c * akj
    return [a[0][0], a[1][1], a[2][2]]


def _write_synthetic_model(dirpath, centers, names):
    os.makedirs(dirpath, exist_ok=True)
    lines = ["# synthetic", "# n"]
    for i, name in enumerate(names):
        c = centers[i]
        # identity rotation, t = -C so the camera center is C
        lines.append("%d 1 0 0 0 %r %r %r 1 %s" % (i + 1, -c[0], -c[1], -c[2], name))
        lines.append("")
    with open(os.path.join(dirpath, "images.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


def self_test():
    import tempfile
    # Centers at the origin and the three unit axes have this covariance.
    # The coupled off-diagonal entries must not create a spurious negative eigenvalue.
    covariance = [[0.1875 if i == j else -0.0625 for j in range(3)] for i in range(3)]
    assert all(abs(actual - expected) < 1e-12 for actual, expected in
               zip(sorted(_jacobi_eigenvalues(covariance)), (0.0625, 0.25, 0.25)))
    with tempfile.TemporaryDirectory() as tmp:
        rng = random.Random(20261130)
        names = ["view-%03d.png" % (i * 4 + 1) for i in range(12)]
        centers = [[rng.uniform(-2, 2), rng.uniform(-2, 2), rng.uniform(4, 8)] for _ in names]
        # known nonidentity Sim(3): scale 2.5, a real rotation, translation
        true_R = quat_to_R([math.cos(0.3), 0.0, math.sin(0.3), 0.0])  # 0.6 rad about y
        true_s, true_t = 2.5, [0.4, -1.2, 7.0]
        moved = [[true_s * x + true_t[i] for i, x in enumerate(_mat3_mul_vec(true_R, c))]
                 for c in centers]
        d_ours = os.path.join(tmp, "native")
        d_ref = os.path.join(tmp, "ref")
        # shuffle the id order in the native model to prove name matching
        order = list(range(12))
        rng.shuffle(order)
        _write_synthetic_model(d_ours, [centers[i] for i in order], [names[i] for i in order])
        _write_synthetic_model(d_ref, moved, names)
        s, R, t, rep = fit_sim3_camera_centers(d_ours, d_ref)
        assert abs(s - true_s) < 1e-9, (s, true_s)
        for i in range(3):
            assert abs(t[i] - true_t[i]) < 1e-9
            for j in range(3):
                assert abs(R[i][j] - true_R[i][j]) < 1e-9
        assert abs(_det3(R) - 1.0) < 1e-12
        assert rep["n_cameras"] == 12 and rep["center_residual_max"] < 1e-9
        # collinear centers must be rejected
        d_col = os.path.join(tmp, "col")
        col = [[float(i), 0.0, 5.0] for i in range(6)]
        _write_synthetic_model(d_col, col, ["c%d.png" % i for i in range(6)])
        _write_synthetic_model(os.path.join(tmp, "colref"), [[3.0 * c[0], 0.0, 5.0] for c in col],
                               ["c%d.png" % i for i in range(6)])
        try:
            fit_sim3_camera_centers(d_col, os.path.join(tmp, "colref"))
            raise AssertionError("collinear centers accepted")
        except ValueError:
            pass
        # too few common cameras rejected
        _write_synthetic_model(os.path.join(tmp, "few"), centers[:2], names[:2])
        try:
            fit_sim3_camera_centers(os.path.join(tmp, "few"), d_ref)
            raise AssertionError("fewer than min cameras accepted")
        except ValueError:
            pass
        # mismatched names rejected
        try:
            fit_sim3_camera_centers(d_ours, os.path.join(tmp, "noref")) if False else None
            _write_synthetic_model(os.path.join(tmp, "other"), moved, ["x%d.png" % i for i in range(12)])
            fit_sim3_camera_centers(d_ours, os.path.join(tmp, "other"))
            raise AssertionError("zero common names accepted")
        except ValueError:
            pass
    print("score_dtu_mesh self-test PASS (Sim(3): known nonidentity transform recovered, "
          "name matching, collinear/too-few/no-common rejection, det(R)=+1)")
    return 0


def load_stl(path):
    with open(path, "rb") as f:
        head = f.read(65536)
        end = head.index(b"end_header\r\n") + len(b"end_header\r\n")
        nv = int([l for l in head[:end].decode().splitlines()
                  if l.startswith("element vertex")][0].split()[2])
        f.seek(end)
        raw = f.read(nv * 27)
    return [(r[0], r[1], r[2]) for r in struct.iter_unpack("<ffffffBBB", raw)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", required=not ("--self-test" in sys.argv))
    ap.add_argument("--truth", required=not ("--self-test" in sys.argv),
                    help="dir with the stl PLY + Plane .mat")
    ap.add_argument("--stl", default="stl001_total.ply", help="stl PLY file name inside --truth")
    ap.add_argument("--plane", default="Plane1.mat", help="plane .mat file name inside --truth")
    ap.add_argument("--out")
    ap.add_argument("--completeness-samples", type=int, default=3000)
    ap.add_argument("--accuracy-samples", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--taus-mm", default="1,2,5,20")
    ap.add_argument("--cap-mm", type=float, default=60.0)
    ap.add_argument("--grid-cell-mm", type=float, default=8.0)
    ap.add_argument("--align-cameras", nargs=2, metavar=("NATIVE_MODEL_DIR", "REF_MODEL_DIR"),
                    help="fit one positive-scale Sim(3) on common camera centers and "
                         "transform the mesh into the reference (truth) frame before scoring")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()

    stl = load_stl(os.path.join(args.truth, args.stl))
    plane = mat_v5_variables(os.path.join(args.truth, args.plane))
    P, _ = mat_doubles(plane["P"])
    above = [p for p in stl if P[0] * p[0] + P[1] * p[1] + P[2] * p[2] + P[3] > 0]
    print("stl points: %d, above ground plane: %d" % (len(stl), len(above)), flush=True)

    verts, tris = read_ply(args.mesh)
    alignment = "identity (stl/left-camera frame)"
    sim3_report = None
    if args.align_cameras:
        s, R, t, sim3_report = fit_sim3_camera_centers(args.align_cameras[0],
                                                        args.align_cameras[1])
        verts = [[s * x + t[i] for i, x in enumerate(_mat3_mul_vec(R, v))] for v in verts]
        alignment = ("sim3 camera-center fit native->reference (Umeyama/Horn, positive "
                     "scale, det(R)=+1), mesh vertices transformed after inference only")
    total_area = sum(tri_area(verts[a], verts[b], verts[c]) for a, b, c in tris)
    print("mesh: %d V %d T area %.1f mm^2" % (len(verts), len(tris), total_area), flush=True)
    bvh = TriBVH(verts, tris)

    rng = random.Random(args.seed)
    n_comp = min(args.completeness_samples, len(above))
    idx = sorted(rng.sample(range(len(above)), n_comp))
    comp = []
    cens_c = 0
    for i in idx:
        d = bvh.nearest(above[i])
        if d is None or d > args.cap_mm:
            cens_c += 1
            comp.append(None)
        else:
            comp.append(d)
    comp_stats = stats([d for d in comp if d is not None])
    comp_stats["censored_over_cap"] = cens_c
    comp_stats["total"] = n_comp
    print("completeness done", flush=True)

    areas = [tri_area(verts[a], verts[b], verts[c]) for a, b, c in tris]
    prefix = []
    run = 0.0
    for a in areas:
        run += a
        prefix.append(run)
    cell = args.grid_cell_mm
    grid = {}
    for pi, p in enumerate(stl):
        grid.setdefault((int(p[0] // cell), int(p[1] // cell), int(p[2] // cell)), []).append(pi)

    def nearest_point(p, max_rings=64):
        k = (int(p[0] // cell), int(p[1] // cell), int(p[2] // cell))
        best = None
        for ring in range(max_rings + 1):
            lb = (ring - 1) * cell if ring > 0 else 0.0
            if best is not None and lb >= best:
                return best
            for dx in range(-ring, ring + 1):
                for dy in range(-ring, ring + 1):
                    for dz in range(-ring, ring + 1):
                        if max(abs(dx), abs(dy), abs(dz)) != ring:
                            continue
                        for pi in grid.get((k[0] + dx, k[1] + dy, k[2] + dz), ()):
                            d = math.dist(p, stl[pi])
                            if best is None or d < best:
                                best = d
        return best

    n_acc = args.accuracy_samples
    acc = []
    cens_a = 0
    for _ in range(n_acc):
        t = bisect.bisect_left(prefix, rng.random() * run)
        a, b, c = tris[t]
        pa, pb, pc = verts[a], verts[b], verts[c]
        s, t2 = math.sqrt(rng.random()), rng.random()
        p = tuple((1 - s) * pa[i] + s * (1 - t2) * pb[i] + s * t2 * pc[i] for i in range(3))
        d = nearest_point(p)
        if d is None:
            cens_a += 1
            acc.append(None)
        else:
            acc.append(d)
    acc_stats = stats([d for d in acc if d is not None])
    acc_stats["censored_over_cap"] = cens_a
    acc_stats["total"] = n_acc
    print("accuracy done", flush=True)

    taus = [float(t) for t in args.taus_mm.split(",")]
    fscore = {}
    for tau in taus:
        prec = sum(1 for d in acc if d is not None and d <= tau) / n_acc if n_acc else 0.0
        rec = sum(1 for d in comp if d is not None and d <= tau) / n_comp if n_comp else 0.0
        f = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
        fscore[str(tau)] = {"tau_mm": tau, "precision": prec, "recall_all_samples": rec, "f": f}

    out = {
        "mesh": args.mesh, "truth": args.truth,
        "units": "mm", "alignment": alignment,
        **({"sim3_alignment": sim3_report} if sim3_report else {}),
        "proxy": "predeclared NON-OFFICIAL dev proxy; ObsMask 3D mask NOT applied (official "
                 "accuracy requires it); ground-plane filter applied for completeness per "
                 "official convention; no fit to GT",
        "mesh_sampled_area_mm2": total_area,
        "completeness": {"n": n_comp, "source": "stl points above Plane1 ground plane, "
                        "exact point-to-triangle (BVH, no cap), censored > cap-mm",
                        "cap_mm": args.cap_mm, **comp_stats},
        "accuracy": {"n": n_acc, "source": "area-weighted mesh samples to nearest stl "
                      "point (grid + expanding rings), censored if beyond ring cap",
                     **acc_stats},
        "fscore_mm": fscore,
        "seed": args.seed,
    }
    if args.out:
        json.dump(out, open(args.out, "w"), indent=2)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
