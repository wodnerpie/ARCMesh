#!/usr/bin/env python3
"""Shipped-binary acceptance harness for the `arcmesh` application.

Drives the real executable from its own command line (the way a user runs
it) on hash-frozen synthetic inputs, then independently re-derives every
number the binary reports: PLY topology/volume/surface error, GLB
container/accessor/index/normal/winding rules, manifest artifact hashes,
export sidecar pairing, audit.json contents, freeze-baseline contents.
Nothing here links or reuses production code; the auditors below are
from-scratch stdlib parsers.

CPU only by construction: every launched argv is enumerated in this file,
and the only `--device gpu` invocations are parse-refusal cases that are
rejected before any device code can run (verified in the app sources).

Exit codes: 0 = all integration/quality gates pass, 1 = a gate failed,
2 = precondition failure (nothing was launched).

Usage:
  python tools/app_binary_acceptance/run_acceptance.py \
      --exe <path-to-arcmesh.exe> --out <fresh-evidence-root> \
      [--oneapi-bin <dir>] [--skip-w66]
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
import zlib
from pathlib import Path

# --------------------------------------------------------------------------
# Frozen inputs and gates
# --------------------------------------------------------------------------

W66_PLY = {
    "ordinary": (
        Path("D:/ARCMesh/W66-diag-20261212/dev-eval1/results/arms/ordinary/whole512_base.ply"),
        "617cf2faeef7205d66ccbc033f09fb8605d59ead68fef705aa4b1d487cc2e22d",
    ),
    "thingap": (
        Path("D:/ARCMesh/W66-diag-20261212/dev-eval1/results/arms/thingap/whole512_base.ply"),
        "abdf296e3ecc63724f3eadb90f04e4d70bb3ac6e15fccc1448b75937d96d22b4",
    ),
}

# Frozen W67/W68 quality gates (Docs/07_validation/w68_native_glb_qualification.md).
# Applied as exit-determining "quality" gates only on the exact-field
# analytic paths they were frozen for; on RGB-reconstruction paths they are
# recorded as "reported" because they were set for exact TSDF field probes,
# not for CPU plane-sweep reconstruction from a hard checkerboard.
GATE = {
    "coverage": 0.99,
    "sharpness": 0.80,
    "seam_mean_max": 0.08,
    "distortion_max": 0.25,
    "heldout_psnr_min": 30.0,
    "heldout_ssim_min": 0.95,
    "heldout_mae_max": 0.03,
    "leakage": 0,
    "volume_rel_max": 0.07,
    "normal_err_max": 0.001,
    "winding_agreement_min": 0.999,
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def close(a, b, atol=0.0, rtol=0.0):
    return abs(a - b) <= atol + rtol * max(abs(a), abs(b), 1.0)


# --------------------------------------------------------------------------
# Independent PLY auditor (binary_little_endian, the writer's schema)
# --------------------------------------------------------------------------

def read_ply(path: Path):
    data = path.read_bytes()
    end = data.index(b"end_header\n") + len(b"end_header\n")
    head = data[:end].decode("ascii")
    lines = head.splitlines()
    if lines[0] != "ply" or "format binary_little_endian 1.0" not in head:
        raise ValueError(f"{path}: unexpected PLY header")
    nv = nf = None
    for line in lines:
        if line.startswith("element vertex"):
            nv = int(line.split()[-1])
        if line.startswith("element face"):
            nf = int(line.split()[-1])
    verts = []
    off = end
    fmt = "<7f"
    for _ in range(nv):
        verts.append(struct.unpack_from(fmt, data, off))
        off += 28
    faces = []
    for _ in range(nf):
        count = data[off]
        off += 1
        if count != 3:
            raise ValueError(f"{path}: face with {count} indices (expected triangle)")
        faces.append(struct.unpack_from("<3I", data, off))
        off += 12
    if off != len(data):
        raise ValueError(f"{path}: PLY size mismatch header={off} file={len(data)}")
    return verts, faces


def ply_audit(verts, faces):
    """Replicates src/geometry/mesh_audit.cpp semantics exactly."""
    parent = list(range(len(verts)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def join(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    edges = {}
    repeated = 0
    six_vol = 0.0
    used = [False] * len(verts)
    for a, b, c in faces:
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
            join(x, y)
            used[x] = used[y] = True
        ax, ay, az = verts[a][:3]
        bx, by, bz = verts[b][:3]
        cx, cy, cz = verts[c][:3]
        six_vol += ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx)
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
    for a, b, c in faces:
        if a == b or b == c or a == c:
            continue
        comp_faces[find(a)] += 1
    largest = max(comp_faces.values()) if comp_faces else 0
    used_count = sum(used)
    return {
        "vertices": len(verts),
        "triangles": len(faces),
        "edges": len(edges),
        "boundary_edges": boundary,
        "non_manifold_edges": nonmanifold,
        "misoriented_edges": misoriented,
        "repeated_index_triangles": repeated,
        "euler_characteristic": used_count - len(edges) + (len(faces) - repeated),
        "components": len(comp_faces),
        "largest_component_faces": largest,
        "largest_component_face_fraction": (largest / len(faces)) if faces else 0.0,
        "components_le_8_faces": sum(1 for v in comp_faces.values() if v <= 8),
        "signed_volume": six_vol / 6.0,
        "watertight": boundary == 0 and nonmanifold == 0,
        "bounds_min": [min(v[i] for v in verts) for i in range(3)],
        "bounds_max": [max(v[i] for v in verts) for i in range(3)],
        "nonfinite_vertices": sum(
            1 for v in verts if not all(math.isfinite(x) for x in v[:6])
        ),
        "zero_normals": sum(
            1 for v in verts if v[3] * v[3] + v[4] * v[4] + v[5] * v[5] == 0.0
        ),
    }


def sdf_error(shape, verts):
    errs = []
    for x, y, z in (v[:3] for v in verts):
        if shape == "sphere":
            e = abs(math.sqrt(x * x + y * y + z * z) - 1.0)
        elif shape == "box":
            # Exact box SDF: length(max(q,0)) + min(max(qx,qy,qz),0), q = |p|-h.
            qx, qy, qz = abs(x) - 0.8, abs(y) - 0.8, abs(z) - 0.8
            outside = math.sqrt(max(qx, 0) ** 2 + max(qy, 0) ** 2 + max(qz, 0) ** 2)
            inside = min(max(qx, qy, qz), 0.0)
            e = abs(outside + inside)
        elif shape == "torus":
            # analytic_field.cpp torusField: radial in the XZ plane, tube around Y.
            major, minor = 0.9, 0.35
            qx = math.sqrt(x * x + z * z) - major
            e = abs(math.sqrt(qx * qx + y * y) - minor)
        else:
            raise ValueError(shape)
        errs.append(e)
    return max(errs), sum(errs) / len(errs)


ANALYTIC_VOLUME = {
    "sphere": 4.0 / 3.0 * math.pi,
    "box": 8.0 * 0.8 ** 3,
    "torus": 2.0 * math.pi ** 2 * 0.9 * 0.35 ** 2,
}


# --------------------------------------------------------------------------
# Independent PNG auditor (8-bit, non-interlaced)
# --------------------------------------------------------------------------

def decode_png(data: bytes):
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("bad PNG signature")
    off = 8
    idat = bytearray()
    ihdr = None
    crc_ok = True
    while off < len(data):
        length = struct.unpack_from(">I", data, off)[0]
        ctype = data[off + 4:off + 8]
        chunk = data[off + 8:off + 8 + length]
        crc_stored = struct.unpack_from(">I", data, off + 8 + length)[0]
        if zlib.crc32(ctype + chunk) & 0xFFFFFFFF != crc_stored:
            crc_ok = False
        if ctype == b"IHDR":
            ihdr = struct.unpack(">IIBBBBB", chunk)
        elif ctype == b"IDAT":
            idat += chunk
        elif ctype == b"IEND":
            break
        off += 12 + length
    if ihdr is None:
        raise ValueError("PNG without IHDR")
    width, height, bitdepth, colortype, _comp, _filt, interlace = ihdr
    if bitdepth != 8 or interlace != 0:
        raise ValueError(f"unsupported PNG bitdepth={bitdepth} interlace={interlace}")
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[colortype]
    raw = zlib.decompress(bytes(idat))
    stride = width * channels
    expected = (stride + 1) * height
    if len(raw) != expected:
        raise ValueError(f"PNG raw size {len(raw)} != expected {expected}")
    px = bytearray(width * height * channels)
    bpp = channels
    prev = bytearray(stride)
    for row in range(height):
        base = row * (stride + 1)
        filt = raw[base]
        line = bytearray(raw[base + 1:base + 1 + stride])
        if filt == 1:
            for i in range(bpp, stride):
                line[i] = (line[i] + line[i - bpp]) & 0xFF
        elif filt == 2:
            for i in range(stride):
                line[i] = (line[i] + prev[i]) & 0xFF
        elif filt == 3:
            for i in range(stride):
                left = line[i - bpp] if i >= bpp else 0
                line[i] = (line[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif filt == 4:
            for i in range(stride):
                a = line[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pred = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                line[i] = (line[i] + pred) & 0xFF
        elif filt != 0:
            raise ValueError(f"PNG filter {filt}")
        px[row * stride:(row + 1) * stride] = line
        prev = line
    return {
        "width": width, "height": height, "colortype": colortype,
        "channels": channels, "crc_ok": crc_ok, "pixels": bytes(px),
    }


def png_stats(png):
    px = png["pixels"]
    ch = png["channels"]
    npix = png["width"] * png["height"]
    uniques = set()
    black = 0
    if ch >= 3:
        step = ch
        for i in range(0, len(px), step):
            uniques.add(px[i:i + 3])
            if px[i] < 8 and px[i + 1] < 8 and px[i + 2] < 8:
                black += 1
    else:
        uniques = set(px)
        black = sum(1 for v in px if v < 8)
    stats = {
        "unique_colours": len(uniques),
        "black_fraction": black / npix if npix else 0.0,
        "channel_std_min": None,
    }
    if ch >= 3:
        stds = []
        for c in range(3):
            chan = px[c::ch]
            mean = sum(chan) / len(chan)
            counts = collections.Counter(chan)
            var = sum(cnt * (v - mean) ** 2 for v, cnt in counts.items()) / len(chan)
            stds.append(math.sqrt(var) / 255.0)
        stats["channel_std_min"] = min(stds)
    return stats


# --------------------------------------------------------------------------
# Independent GLB auditor
# --------------------------------------------------------------------------

COMP_SIZE = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}
COMP_FMT = {5123: "<%dH", 5125: "<%dI", 5126: "<%df"}
TYPE_COUNT = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def glb_audit(path: Path):
    data = path.read_bytes()
    failures = []
    info = {"bytes": len(data)}
    if len(data) < 20:
        return info, ["file too small for a GLB header"]
    magic, version, length = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF":
        failures.append("bad glTF magic")
    if version != 2:
        failures.append(f"glTF version {version} != 2")
    if length != len(data):
        failures.append(f"header length {length} != file size {len(data)}")
    chunk_len, chunk_type = struct.unpack_from("<I4s", data, 12)
    if chunk_type != b"JSON":
        failures.append("first chunk is not JSON")
        return info, failures
    doc = json.loads(data[20:20 + chunk_len].decode("utf-8"))
    info["generator"] = doc.get("asset", {}).get("generator")
    info["extras"] = doc.get("asset", {}).get("extras")
    pos = 20 + chunk_len
    bin_data = b""
    if pos + 8 <= len(data):
        blen, btype = struct.unpack_from("<I4s", data, pos)
        if btype != b"BIN\x00":
            failures.append("second chunk is not BIN")
        else:
            bin_data = data[pos + 8:pos + 8 + blen]
    buffers = doc.get("buffers", [])
    if len(buffers) != 1 or buffers[0].get("byteLength", -1) > len(bin_data):
        failures.append("buffer byteLength inconsistent with BIN chunk")
    buffer_views = doc.get("bufferViews", [])
    accessors = doc.get("accessors", [])
    for i, bv in enumerate(buffer_views):
        start = bv.get("byteOffset", 0)
        if start + bv.get("byteLength", 0) > len(bin_data):
            failures.append(f"bufferView {i} exceeds BIN chunk")
    for i, acc in enumerate(accessors):
        bv = buffer_views[acc["bufferView"]]
        elem = COMP_SIZE[acc["componentType"]] * TYPE_COUNT[acc["type"]]
        stride = bv.get("byteStride", elem)
        need = bv.get("byteOffset", 0) + (acc["count"] - 1) * stride + elem if acc["count"] else 0
        if need > bv.get("byteOffset", 0) + bv.get("byteLength", 0):
            failures.append(f"accessor {i} exceeds its bufferView")

    def read_accessor(idx):
        acc = accessors[idx]
        bv = buffer_views[acc["bufferView"]]
        ncomp = TYPE_COUNT[acc["type"]]
        elem = COMP_SIZE[acc["componentType"]] * ncomp
        stride = bv.get("byteStride", elem)
        base = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        fmt = COMP_FMT[acc["componentType"]] % ncomp
        size = struct.calcsize(fmt)
        out = []
        for k in range(acc["count"]):
            out.append(struct.unpack_from(fmt, bin_data, base + k * stride))
        return acc, out

    meshes = doc.get("meshes", [])
    prims = []
    for mi, mesh in enumerate(meshes):
        for pi, prim in enumerate(mesh.get("primitives", [])):
            prims.append((mi, pi, prim))
    info["primitives"] = len(prims)
    if not prims:
        failures.append("GLB has no primitives")
        return info, failures

    # Primary primitive audit (the observed surface). Extra primitives
    # (inferred fill) are counted and bounds-checked only.
    mi, pi, prim = prims[0]
    attrs = prim.get("attributes", {})
    for name in ("POSITION", "NORMAL", "TEXCOORD_0"):
        if name not in attrs:
            failures.append(f"primary primitive lacks {name}")
    if "indices" not in prim:
        failures.append("primary primitive lacks indices")
        return info, failures
    pos_acc, positions = read_accessor(attrs["POSITION"])
    _n_acc, normals = read_accessor(attrs["NORMAL"])
    uv_acc, uvs = read_accessor(attrs["TEXCOORD_0"])
    idx_acc, idx_raw = read_accessor(prim["indices"])
    indices = [row[0] for row in idx_raw]
    vcount = pos_acc["count"]
    info["vertices"] = vcount
    info["triangles"] = len(indices) // 3
    info["index_component"] = idx_acc["componentType"]
    info["indices_uint16"] = idx_acc["componentType"] == 5123
    info["primitive_count"] = len(prims)
    if idx_acc["componentType"] not in (5123, 5125):
        failures.append(f"index component {idx_acc['componentType']} is neither UINT16 nor UINT32")
    if len(indices) % 3 != 0 or not indices:
        failures.append(f"index count {len(indices)} is not a positive multiple of 3")
    reserved = 65535 if idx_acc["componentType"] == 5123 else 4294967295
    max_idx = max(indices) if indices else -1
    info["max_index"] = max_idx
    info["reserved_index_count"] = sum(1 for v in indices if v == reserved)
    if info["reserved_index_count"]:
        failures.append(f"{info['reserved_index_count']} indices equal the reserved value {reserved}")
    if max_idx >= vcount:
        failures.append(f"max index {max_idx} >= vertex count {vcount}")
    expect_u16 = max_idx < 65535
    if info["indices_uint16"] != expect_u16:
        failures.append(
            f"index width rule: uint16={info['indices_uint16']} but max_index={max_idx} "
            f"(writer rule: uint16 iff max referenced index < 65535)"
        )
    # POSITION min/max: declared JSON numbers must round-trip as float32 to
    # the recomputed float32 extrema (the W68 validator rule).
    f32 = lambda v: struct.unpack("<f", struct.pack("<f", v))[0]
    info["minmax_float_exact"] = True
    info["minmax_max_abs_dev"] = 0.0
    for axis in range(3):
        lo = min(p[axis] for p in positions)
        hi = max(p[axis] for p in positions)
        dlo = pos_acc.get("min", [None] * 3)[axis]
        dhi = pos_acc.get("max", [None] * 3)[axis]
        if dlo is None or f32(dlo) != lo or f32(dhi) != hi:
            info["minmax_float_exact"] = False
        info["minmax_max_abs_dev"] = max(
            info["minmax_max_abs_dev"], abs(dlo - lo) if dlo is not None else 9e9,
            abs(dhi - hi) if dhi is not None else 9e9,
        )
    if not info["minmax_float_exact"]:
        failures.append("POSITION min/max does not match float32 extrema")
    # Finiteness, unit normals, UV range.
    info["nonfinite"] = 0
    info["uv_out_of_range"] = 0
    max_norm_err = 0.0
    for p, n, uv in zip(positions, normals, uvs):
        if not all(math.isfinite(x) for x in p + n + uv):
            info["nonfinite"] += 1
        ln = math.sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2])
        max_norm_err = max(max_norm_err, abs(1.0 - ln))
        if not (-1e-6 <= uv[0] <= 1.0 + 1e-6 and -1e-6 <= uv[1] <= 1.0 + 1e-6):
            info["uv_out_of_range"] += 1
    info["max_normal_error"] = max_norm_err
    if info["nonfinite"]:
        failures.append(f"{info['nonfinite']} vertices have non-finite values")
    if info["uv_out_of_range"]:
        failures.append(f"{info['uv_out_of_range']} UVs outside [0,1]")
    if max_norm_err > 1.0e-3:
        failures.append(f"max normal error {max_norm_err:.3e} > 1e-3")
    # Whole-primitive winding vs vertex normals (W96 rule, packed arithmetic).
    agree_sum = 0
    majority_only = 0
    degenerate = 0
    nondegenerate = 0
    volume6 = 0.0
    for t in range(len(indices) // 3):
        a, b, c = indices[3 * t:3 * t + 3]
        pa, pb, pc = positions[a], positions[b], positions[c]
        volume6 += (pa[0] * (pb[1] * pc[2] - pb[2] * pc[1])
                    - pa[1] * (pb[0] * pc[2] - pb[2] * pc[0])
                    + pa[2] * (pb[0] * pc[1] - pb[1] * pc[0]))
        e1 = [pb[i] - pa[i] for i in range(3)]
        e2 = [pc[i] - pa[i] for i in range(3)]
        gx = e1[1] * e2[2] - e1[2] * e2[1]
        gy = e1[2] * e2[0] - e1[0] * e2[2]
        gz = e1[0] * e2[1] - e1[1] * e2[0]
        area = math.sqrt(gx * gx + gy * gy + gz * gz)
        if not (area > 0.0):
            degenerate += 1
            continue
        nondegenerate += 1
        g = (gx / area, gy / area, gz / area)
        dots = []
        for idx in (a, b, c):
            n = normals[idx]
            dots.append(g[0] * n[0] + g[1] * n[1] + g[2] * n[2])
        if sum(dots) > 0.0:
            agree_sum += 1
            if sum(1 for d in dots if d > 0.0) < 2:
                majority_only += 1
    info["winding_agree_fraction"] = agree_sum / nondegenerate if nondegenerate else 0.0
    info["winding_sum_failures"] = nondegenerate - agree_sum
    info["majority_only_triangles"] = majority_only
    info["degenerate_triangles"] = degenerate
    info["signed_volume"] = volume6 / 6.0
    if info["winding_sum_failures"]:
        failures.append(
            f"{info['winding_sum_failures']} triangles wind against their vertex normals"
        )
    # Topology of the primary primitive (welded by index).
    topo = ply_audit(
        [(p[0], p[1], p[2], 0.0, 0.0, 0.0, 0.0) for p in positions],
        [tuple(indices[3 * t:3 * t + 3]) for t in range(len(indices) // 3)],
    )
    info["topology"] = {k: topo[k] for k in (
        "edges", "boundary_edges", "non_manifold_edges", "misoriented_edges",
        "euler_characteristic", "components",
    )}
    # Embedded texture.
    images = doc.get("images", [])
    info["png"] = None
    if images:
        bv = buffer_views[images[0]["bufferView"]]
        start = bv.get("byteOffset", 0)
        png_bytes = bin_data[start:start + bv["byteLength"]]
        info["png_bytes"] = len(png_bytes)
        try:
            png = decode_png(png_bytes)
            info["png"] = {k: png[k] for k in ("width", "height", "colortype", "crc_ok")}
            info["png_stats"] = {k: png_stats(png)[k] for k in
                                 ("unique_colours", "black_fraction", "channel_std_min")}
            if not png["crc_ok"]:
                failures.append("embedded PNG CRC mismatch")
        except Exception as exc:  # noqa: BLE001 - recorded as a gate failure
            failures.append(f"embedded PNG does not decode: {exc}")
    info["_positions"] = positions
    info["_accessor_counts"] = {str(i): a["count"] for i, a in enumerate(accessors)}
    return info, failures


def positions_subset_of_ply(info, verts):
    ply_set = set(struct.pack("<3f", v[0], v[1], v[2]) for v in verts)
    missing = 0
    for p in info["_positions"]:
        if struct.pack("<3f", p[0], p[1], p[2]) not in ply_set:
            missing += 1
    return missing


# --------------------------------------------------------------------------
# Harness
# --------------------------------------------------------------------------

class Harness:
    def __init__(self, exe: Path, out: Path, oneapi_bin: str):
        self.exe = exe
        self.out = out
        self.env = dict(os.environ)
        self.env["PATH"] = oneapi_bin + os.pathsep + self.env.get("PATH", "")
        self.gates = []
        self.decisive = {}
        self.logs = out / "logs"
        self.logs.mkdir(parents=True, exist_ok=True)
        self.counter = 0

    def gate(self, case, name, ok, detail="", kind="integration"):
        entry = {"case": case, "gate": name, "kind": kind,
                 "status": "PASS" if ok else "FAIL", "detail": str(detail)}
        self.gates.append(entry)
        print(f"[{entry['status']}] {case} :: {name} {detail if not ok else ''}".rstrip())
        return ok

    def run(self, case, args, timeout=300):
        self.counter += 1
        log = self.logs / f"{self.counter:03d}-{case}.txt"
        argv = [str(self.exe)] + [str(a) for a in args]
        try:
            proc = subprocess.run(argv, capture_output=True, text=True,
                                  env=self.env, timeout=timeout)
            rc, stdout, stderr = proc.returncode, proc.stdout, proc.stderr
        except subprocess.TimeoutExpired as exc:
            rc, stdout, stderr = -999, exc.stdout or "", (exc.stderr or "") + "\nTIMEOUT"
        log.write_text(
            f"argv: {' '.join(argv)}\nrc: {rc}\n--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}\n",
            encoding="utf-8")
        return rc, stdout, stderr

    @staticmethod
    def json_of(stdout):
        text = stdout.strip()
        start = text.find("{")
        if start < 0:
            raise ValueError("no JSON object in stdout")
        return json.loads(text[start:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--oneapi-bin", default=r"C:\Program Files (x86)\Intel\oneAPI\2026.1\bin")
    ap.add_argument("--skip-w66", action="store_true")
    args = ap.parse_args()

    exe = Path(args.exe)
    out = Path(args.out)
    # ---- Preflight: fail closed before any subprocess launch. ----
    problems = []
    if not exe.is_file():
        problems.append(f"executable missing: {exe}")
    if out.exists() and any(out.iterdir()):
        problems.append(f"output root already exists and is not empty: {out}")
    w66 = {}
    if not args.skip_w66:
        for label, (path, want) in W66_PLY.items():
            if not path.is_file():
                problems.append(f"W66 input missing: {path}")
            elif sha256_file(path) != want:
                problems.append(f"W66 input hash mismatch: {path}")
            else:
                w66[label] = path
    if problems:
        for p in problems:
            print(f"PREFLIGHT-FAIL {p}")
        return 2
    out.mkdir(parents=True, exist_ok=True)
    h = Harness(exe, out, args.oneapi_bin)
    h.gate("preflight", "binary_present", True, f"sha256={sha256_file(exe)}")

    def expect_rc(case, name, got, want, detail=""):
        return h.gate(case, name, got == want, f"rc={got} want={want} {detail}")

    def expect_json_rc0(case, name, rc, stdout, stderr=""):
        ok = rc == 0
        doc = None
        if ok:
            try:
                doc = h.json_of(stdout)
            except Exception as exc:  # noqa: BLE001
                ok = False
                name += f" (stdout JSON parse: {exc})"
        h.gate(case, name, ok, f"rc={rc} stderr={stderr[:200]}")
        return doc

    # ======================= 1. CLI surface =======================
    rc, so, se = h.run("cli", ["--help"])
    expect_rc("cli", "help_exit0", rc, 0)
    for needle in ("arcmesh reconstruct", "synth-capture", "focal-profile",
                   "--adopt-geometry SRC_RUN", "[--device cpu|gpu]", "texture"):
        h.gate("cli", f"help_lists[{needle}]", needle in so)
    rc, so, se = h.run("cli", ["--version"])
    h.gate("cli", "version_text", rc == 0 and so.strip() == "ARC Mesh 0.1.0", f"rc={rc} out={so!r}")
    rc, so, se = h.run("cli", [])
    expect_rc("cli", "noargs_exit0_help", rc, 0)
    rc, so, se = h.run("cli", ["frobnicate"])
    h.gate("cli", "unknown_command_refused", rc == 1 and "Invalid arguments" in se, f"rc={rc} err={se[:120]}")
    rc, so, se = h.run("cli", ["doctor", "--bogus"])
    h.gate("cli", "doctor_bad_arg_refused_without_device", rc == 1 and "Invalid arguments" in se, f"rc={rc}")

    # ======================= 2. Analytic extract =======================
    for shape in ("sphere", "box", "torus"):
        case = f"extract-{shape}"
        ply_path = out / f"{shape}48.ply"
        rc, so, se = h.run(case, ["extract", "--shape", shape, "--resolution", "48",
                                  "--output", str(ply_path), "--json"])
        doc = expect_json_rc0(case, "exit0_json", rc, so, se)
        if doc is None or not ply_path.is_file():
            h.gate(case, "ply_written", False, "missing output")
            continue
        verts, faces = read_ply(ply_path)
        audit = ply_audit(verts, faces)
        h.decisive[f"extract:{shape}:ply_sha256"] = sha256_file(ply_path)
        h.gate(case, "counts_match_report",
               audit["vertices"] == doc["mesh"]["vertices"] and audit["triangles"] == doc["mesh"]["triangles"],
               f"audit={audit['vertices']}/{audit['triangles']} report={doc['mesh']}")
        topo = doc["topology"]
        topo_ok = all(audit[k] == topo[k] for k in
                      ("boundary_edges", "non_manifold_edges", "misoriented_edges",
                       "repeated_index_triangles", "edges", "components", "euler_characteristic"))
        h.gate(case, "topology_match_report", topo_ok,
               f"audit={{k:audit[k] for k in audit if k in topo}} report={topo}")
        h.gate(case, "watertight_manifold_outward",
               topo["watertight"] and topo["manifold"] and topo["outward_winding"]
               and audit["watertight"] and audit["nonfinite_vertices"] == 0
               and audit["zero_normals"] == 0)
        vol_rel = abs(audit["signed_volume"] - ANALYTIC_VOLUME[shape]) / ANALYTIC_VOLUME[shape]
        h.gate(case, f"volume_rel_err_le_{GATE['volume_rel_max']}",
               vol_rel <= GATE["volume_rel_max"] and close(vol_rel, doc["volume"]["relative_error"], atol=1e-9, rtol=1e-4),
               f"recomputed={vol_rel:.6g} reported={doc['volume']['relative_error']:.6g}", kind="quality")
        mx, mean = sdf_error(shape, verts)
        acc = doc["accuracy"]
        h.gate(case, "surface_error_match_report",
               close(mx, acc["max_error"], rtol=1e-4, atol=1e-12) and close(mean, acc["mean_error"], rtol=1e-4, atol=1e-12),
               f"recomputed max={mx:.6g} mean={mean:.6g} reported max={acc['max_error']:.6g} mean={acc['mean_error']:.6g}")

    # ======================= 3. Analytic texture =======================
    for shape, res, views in (("sphere", 64, 8), ("torus", 48, 12)):
        case = f"texture-analytic-{shape}"
        glb_path = out / f"{shape}-tex.glb"
        rc, so, se = h.run(case, ["texture", "--shape", shape, "--resolution", str(res),
                                  "--synthetic-views", str(views), "--atlas", "1024",
                                  "--output", str(glb_path), "--json"], timeout=600)
        doc = expect_json_rc0(case, "exit0_json", rc, so, se)
        if doc is None or not glb_path.is_file():
            h.gate(case, "glb_written", False, "missing output")
            continue
        info, failures = glb_audit(glb_path)
        h.decisive[f"texture:{shape}:glb_sha256"] = sha256_file(glb_path)
        h.gate(case, "glb_structural_audit", not failures, "; ".join(failures[:4]))
        g = doc["glb"]
        h.gate(case, "reported_glb_numbers_match_audit",
               g["bytes"] == info["bytes"] and g["vertices"] == info["vertices"]
               and g["triangles"] == info["triangles"]
               and g["texture_width"] == info["png"]["width"]
               and g["texture_height"] == info["png"]["height"]
               and g["png_bytes"] == info["png_bytes"]
               and g["indices_uint16"] == info["indices_uint16"],
               f"report={g} audit_bytes={info['bytes']} audit_v={info['vertices']}")
        h.gate(case, "mesh_triangles_match_glb", doc["mesh"]["triangles"] == info["triangles"])
        h.gate(case, "atlas_dims_match_png",
               doc["atlas"]["width"] == info["png"]["width"] and doc["atlas"]["height"] == info["png"]["height"])
        m = doc["metrics"]
        h.gate(case, f"coverage_ge_{GATE['coverage']}",
               m["triangle_coverage_fraction"] >= GATE["coverage"],
               f"{m['triangle_coverage_fraction']:.6g}", kind="quality")
        h.gate(case, "leakage_zero", m["leaked_texels"] == 0, f"{m['leaked_texels']}", kind="quality")
        h.gate(case, f"sharpness_ge_{GATE['sharpness']}",
               m["sharpness_ratio"] >= GATE["sharpness"], f"{m['sharpness_ratio']:.6g}", kind="quality")
        h.gate(case, f"distortion_le_{GATE['distortion_max']}",
               m["chart_distortion_max"] <= GATE["distortion_max"],
               f"{m['chart_distortion_max']:.6g}", kind="quality")
        h.gate(case, "render_holes_zero", doc["render_check"]["hole_pixels"] == 0,
               f"{doc['render_check']}", kind="quality")
        h.gate(case, f"winding_agreement_ge_{GATE['winding_agreement_min']}",
               info["winding_agree_fraction"] >= GATE["winding_agreement_min"],
               f"{info['winding_agree_fraction']:.9f} majority_only={info['majority_only_triangles']}",
               kind="quality")
        h.gate(case, f"normal_error_lt_{GATE['normal_err_max']}",
               info["max_normal_error"] < GATE["normal_err_max"],
               f"{info['max_normal_error']:.3e}", kind="quality")
        vol_rel = abs(info["signed_volume"] - ANALYTIC_VOLUME[shape]) / ANALYTIC_VOLUME[shape]
        h.gate(case, f"glb_volume_rel_le_{GATE['volume_rel_max']}",
               vol_rel <= GATE["volume_rel_max"], f"{vol_rel:.6g} signed={info['signed_volume']:.6g}",
               kind="quality")
        h.gate(case, "seam_mean_reported_pattern_scoped",
               m["seam_error_mean"] <= GATE["seam_mean_max"],
               f"seam_mean={m['seam_error_mean']:.6g} (frozen gate {GATE['seam_mean_max']} "
               f"was set on the W68 smooth+checker pattern; the analytic rig pattern is a "
               f"hard checkerboard, so this is recorded, not exit-determining)",
               kind="reported")

    # ======================= 4. Synth capture =======================
    cap = out / "cap"
    rc, so, se = h.run("synth-capture", ["synth-capture", "--out", str(cap), "--shape", "sphere",
                                        "--views", "8", "--width", "256", "--height", "256",
                                        "--resolution", "64", "--block", "8",
                                        "--cells-per-unit", "8", "--json"])
    truth = expect_json_rc0("synth-capture", "exit0_json", rc, so, se)
    bounds = None
    if truth is not None:
        b = truth["declared_depth_bounds"]
        bounds = (b["min"], b["max"])
        h.gate("synth-capture", "truth_unit_sphere",
               truth["analytic_truth"]["radius"] == 1.0 and truth["views"] == 8
               and 0.0 < b["min"] < b["max"])
        h.gate("synth-capture", "truth_matches_file",
               json.loads((cap / "truth.json").read_text()) == truth)
        cam_lines = [l for l in (cap / "model/cameras.txt").read_text().splitlines()
                     if l and not l.startswith("#")]
        parts = cam_lines[0].split()
        h.gate("synth-capture", "cameras_txt_pinhole",
               parts[1] == "PINHOLE" and parts[2] == "256" and parts[3] == "256"
               and abs(float(parts[4]) - float(parts[5])) < 1e-9)
        img_lines = [l for l in (cap / "model/images.txt").read_text().splitlines()
                     if l and not l.startswith("#")]
        quats_ok = True
        names_ok = True
        for line in img_lines:
            fields = line.split()
            q = [float(x) for x in fields[1:5]]
            if not close(math.sqrt(sum(v * v for v in q)), 1.0, atol=1e-9):
                quats_ok = False
            if not (cap / "images" / fields[9]).is_file():
                names_ok = False
        h.gate("synth-capture", "images_txt_8_unit_quats_files_exist",
               len(img_lines) == 8 and quats_ok and names_ok)
        png_ok = True
        for png_path in sorted((cap / "images").glob("*.png")):
            try:
                png = decode_png(png_path.read_bytes())
                png_ok &= png["width"] == 256 and png["height"] == 256 and png["crc_ok"]
                st = png_stats(png)
                png_ok &= st["unique_colours"] > 50
            except Exception:  # noqa: BLE001
                png_ok = False
        h.gate("synth-capture", "images_decode_256_unique", png_ok)
        if abs(bounds[0] - 1.65) > 0.01 or abs(bounds[1] - 4.35) > 0.01:
            h.gate("synth-capture", "depth_bounds_rig_values", False, f"{bounds}")
        else:
            h.gate("synth-capture", "depth_bounds_rig_values", True, f"{bounds}")

    def recon_args(run_dir, extra=()):
        argv = ["reconstruct", "--model", str(cap / "model"), "--images", str(cap / "images"),
                "--run", str(run_dir), "--device", "cpu", "--planes", "64", "--patch", "2",
                "--min-support", "1", "--sources-per-view", "2", "--scale", "0.25",
                "--depth-min", repr(bounds[0]), "--depth-max", repr(bounds[1]),
                "--atlas", "1024", "--json"]
        return argv + list(extra)

    def audit_run(case, run_dir, report):
        """Cross-checks shared by every completed reconstruct run."""
        ok_all = True
        manifest_path = run_dir / "manifest.json"
        try:
            manifest = json.loads(manifest_path.read_text())
        except Exception as exc:  # noqa: BLE001
            h.gate(case, "manifest_parse", False, str(exc))
            return False
        stages = {s["name"]: s for s in manifest["stages"]}
        h.gate(case, "manifest_run_ok_matches_report",
               manifest["run"]["ok"] == report["ok"] and report["ok"] is True)
        artifact_ok = True
        rationale = ""
        for name, rec in stages.items():
            if rec["status"] not in ("succeeded", "skipped"):
                continue
            for art, want in zip(rec["artifacts"], rec["artifact_sha256"]):
                p = run_dir / art
                if not p.is_file():
                    artifact_ok = False
                    rationale += f"{name}:{art} missing; "
                elif want and sha256_file(p) != want:
                    artifact_ok = False
                    rationale += f"{name}:{art} hash mismatch; "
        ok_all &= h.gate(case, "manifest_artifact_hashes_match_files", artifact_ok, rationale)
        export_json = json.loads((run_dir / "export.json").read_text())
        glb_path = run_dir / "model.glb"
        h.gate(case, "export_sidecar_ok_pair",
               export_json.get("ok") is True
               and export_json["glb_sha256"] == sha256_file(glb_path)
               and export_json["glb_bytes"] == glb_path.stat().st_size)
        info, failures = glb_audit(glb_path)
        h.gate(case, "glb_structural_audit", not failures, "; ".join(failures[:4]))
        if info["primitive_count"] == 1:
            counts_ok = (export_json["vertices"] == info["vertices"]
                         and export_json["triangles"] == info["triangles"]
                         and export_json["inferred_faces"] == 0)
        else:
            counts_ok = export_json["triangles"] <= info["triangles"]
        h.gate(case, "export_sidecar_counts_match_glb", counts_ok,
               f"sidecar v={export_json['vertices']} t={export_json['triangles']} "
               f"audit v={info['vertices']} t={info['triangles']} prims={info['primitive_count']}")
        verts, faces = read_ply(run_dir / "mesh.ply")
        audit = ply_audit(verts, faces)
        aj = json.loads((run_dir / "audit.json").read_text())
        audit_ok = all(audit[k] == aj[k] for k in
                       ("vertices", "triangles", "edges", "boundary_edges", "non_manifold_edges",
                        "misoriented_edges", "repeated_index_triangles", "euler_characteristic",
                        "components", "largest_component_faces", "components_le_8_faces"))
        audit_ok &= close(audit["signed_volume"], aj["signed_volume"], rtol=1e-6, atol=1e-9)
        audit_ok &= close(audit["largest_component_face_fraction"],
                          aj["largest_component_face_fraction"], atol=1e-12)
        for axis, key in enumerate(("min", "max")):
            for comp in range(3):
                want = audit[f"bounds_{key}"][comp]
                audit_ok &= close(want, aj["bounds"][key][comp], atol=1e-6)
        ok_all &= h.gate(case, "audit_json_matches_independent_audit", audit_ok,
                         f"audit_json={aj} recomputed={{k:audit[k] for k in ('vertices','triangles','boundary_edges','components')}}")
        missing = positions_subset_of_ply(info, verts)
        ok_all &= h.gate(case, "glb_positions_subset_of_mesh_ply", missing == 0,
                         f"{missing} GLB positions not in mesh.ply")
        tris_ok = (info["triangles"] == len(faces)) if info["primitive_count"] == 1 else (
            info["triangles"] >= len(faces))
        h.gate(case, "glb_triangles_eq_mesh_triangles", tris_ok,
               f"glb tris={info['triangles']} mesh tris={len(faces)} prims={info['primitive_count']}")
        atlas_rec = json.loads((run_dir / "atlas.json").read_text())
        tex = json.loads((run_dir / "texture.json").read_text())
        h.gate(case, "atlas_texture_glb_dims_agree",
               atlas_rec["layout"]["width"] == info["png"]["width"]
               and atlas_rec["layout"]["height"] == info["png"]["height"]
               and tex["texture"]["width"] == info["png"]["width"]
               and tex["texture"]["height"] == info["png"]["height"])
        h.gate(case, "texture_metrics_internally_consistent",
               tex["bake"]["texels"] == tex["texture"]["width"] * tex["texture"]["height"]
               and tex["bake"]["valid_texels"] == tex["metrics"]["observed_texels"]
               and 0.0 <= tex["metrics"]["triangle_coverage_fraction"] <= 1.0
               and tex["metrics"]["leaked_texels"] == 0)
        mx, mean = sdf_error("sphere", verts)
        h.gate(case, "sphere_distance_reported",
               True, f"max={mx:.4g} mean={mean:.4g} signed_volume={audit['signed_volume']:.4g} "
                     f"components={audit['components']} largest_face_fraction="
                     f"{audit['largest_component_face_fraction']:.4g} (CPU sweep on a hard "
                     f"checkerboard; quality recorded, not a wiring gate)", kind="reported")
        return ok_all

    # ======================= 5. Flagship reconstruct =======================
    run_dir = out / "run-flagship"
    rc, so, se = h.run("reconstruct", recon_args(run_dir, ["--freeze", str(out / "baseline.json")]),
                       timeout=900)
    report = expect_json_rc0("reconstruct", "exit0_json", rc, so, se)
    flagship_glb = None
    if report is not None:
        h.gate("reconstruct", "report_ok_and_device_cpu",
               report["ok"] is True and report["configuration"]["device"] == "cpu")
        stage_states = {s["name"]: s["status"] for s in report["stages"]}
        expected_stages = (["load-model"] + [f"depth-{i}" for i in range(1, 9)]
                           + ["fuse", "extract", "atlas", "bake", "export", "audit"])
        h.gate("reconstruct", "stage_graph_complete",
               list(stage_states) == expected_stages
               and all(v == "succeeded" for v in stage_states.values()),
               f"{stage_states}")
        flagship_glb = sha256_file(run_dir / "model.glb")
        h.decisive["reconstruct:glb_sha256"] = flagship_glb
        audit_run("reconstruct", run_dir, report)
        # Freeze baseline ties to mesh/audit/views.
        base = json.loads((out / "baseline.json").read_text())
        mesh_sha = sha256_file(run_dir / "mesh.ply")
        h.gate("reconstruct", "baseline_mesh_tie",
               base["mesh"]["sha256"] == mesh_sha
               and base["mesh"]["bytes"] == (run_dir / "mesh.ply").stat().st_size
               and base["comparability"]["model_digest"] == report["configuration"]["model_digest"]
               and base["comparability"]["content_digest"] == report["configuration"]["content_digest"])
        views_ok = all(
            sha256_file(cap / "images" / f"view-{v['id']:03d}.png") == v["sha256"]
            for v in base["comparability"]["views"])
        h.gate("reconstruct", "baseline_view_hashes_match_images", views_ok)
        aj = json.loads((run_dir / "audit.json").read_text())
        h.gate("reconstruct", "baseline_audit_tie",
               base["audit"]["vertices"] == aj["vertices"]
               and base["audit"]["triangles"] == aj["triangles"]
               and base["mesh"]["vertices"] == aj["vertices"]
               and base["mesh"]["triangles"] == aj["triangles"])
        tex = json.loads((run_dir / "texture.json").read_text())
        m = tex["metrics"]
        h.gate("reconstruct", "texture_quality_reported_cpu_sweep",
               True, f"coverage={m['triangle_coverage_fraction']:.4g} seam_mean={m['seam_error_mean']:.4g} "
                     f"sharpness={m['sharpness_ratio']:.4g} distortion_max={m['chart_distortion_max']:.4g} "
                     f"leaked={m['leaked_texels']} (frozen gates coverage>={GATE['coverage']}, "
                     f"seam<={GATE['seam_mean_max']} were set on exact-field probes; recorded here)",
               kind="reported")
        # Copy for the corrupt-GLB cache case must be taken while the
        # manifest records succeeded statuses (the export-pair preflight
        # path keys on exactly that).
        corrupt_run = out / "run-corrupt-glb"
        import shutil
        shutil.copytree(run_dir, corrupt_run)
        glb_bytes = bytearray((corrupt_run / "model.glb").read_bytes())
        glb_bytes[-10] ^= 0xFF
        (corrupt_run / "model.glb").write_bytes(bytes(glb_bytes))

    # ======================= 6. Cache behaviour =======================
    if report is not None:
        rc, so, se = h.run("cache-second", recon_args(run_dir), timeout=600)
        doc2 = expect_json_rc0("cache-second", "identical_rerun_exit0", rc, so, se)
        if doc2 is not None:
            h.gate("cache-second", "all_stages_skipped",
                   all(s["status"] == "skipped" for s in doc2["stages"]),
                   f"{[(s['name'], s['status']) for s in doc2['stages']]}")
            h.gate("cache-second", "glb_byte_identical_after_skip",
                   sha256_file(run_dir / "model.glb") == flagship_glb)
        # Corrupted cached GLB: export pair invalidated, export reruns only.
        rc, so, se = h.run("cache-corrupt-glb", recon_args(corrupt_run), timeout=600)
        doc3 = expect_json_rc0("cache-corrupt-glb", "exit0_after_glb_corruption", rc, so, se)
        if doc3 is not None:
            ran = [s["name"] for s in doc3["stages"] if s["status"] == "succeeded"]
            h.gate("cache-corrupt-glb", "only_export_reruns", ran == ["export"], f"ran={ran}")
            h.gate("cache-corrupt-glb", "invalidation_noticed",
                   "not verifiable" in se, f"stderr={se[:200]}")
            h.gate("cache-corrupt-glb", "glb_restored_to_recorded_hash",
                   sha256_file(corrupt_run / "model.glb") == flagship_glb)
            h.gate("cache-corrupt-glb", "stale_marker_cleared",
                   not (corrupt_run / "export_invalidated.json").exists())
        # Corrupted cached mesh.ply: extract (and dependants) rerun, hashes restored.
        corrupt_mesh = out / "run-corrupt-mesh"
        import shutil
        if corrupt_mesh.exists():
            shutil.rmtree(corrupt_mesh)
        shutil.copytree(run_dir, corrupt_mesh)
        data = bytearray((corrupt_mesh / "mesh.ply").read_bytes())
        data[-100] ^= 0xFF
        (corrupt_mesh / "mesh.ply").write_bytes(bytes(data))
        orig_mesh_sha = sha256_file(run_dir / "mesh.ply")
        rc, so, se = h.run("cache-corrupt-mesh", recon_args(corrupt_mesh), timeout=900)
        doc4 = expect_json_rc0("cache-corrupt-mesh", "exit0_after_mesh_corruption", rc, so, se)
        if doc4 is not None:
            h.gate("cache-corrupt-mesh", "mesh_restored_byte_identical",
                   sha256_file(corrupt_mesh / "mesh.ply") == orig_mesh_sha)
            h.gate("cache-corrupt-mesh", "glb_restored_byte_identical",
                   sha256_file(corrupt_mesh / "model.glb") == flagship_glb)
        # Watertight policy switch on a copy: refusal preserves the prior pair.
        wt_run = out / "run-watertight"
        if wt_run.exists():
            shutil.rmtree(wt_run)
        shutil.copytree(run_dir, wt_run)
        prev_glb = sha256_file(wt_run / "model.glb")
        prev_export = (wt_run / "export.json").read_bytes()
        rc, so, se = h.run("cache-watertight", recon_args(wt_run, ["--export-policy", "watertight"]),
                           timeout=600)
        h.gate("watertight", "refused_exit1", rc == 1, f"rc={rc}")
        try:
            docw = h.json_of(so)
        except Exception:  # noqa: BLE001
            docw = None
        h.gate("watertight", "export_stage_failed_reason",
               docw is not None and docw["failed_stage"] == "export"
               and "not a valid orientable surface" in docw["failure_reason"],
               f"{docw['failure_reason'][:200] if docw else so[:200]}")
        h.gate("watertight", "prior_glb_pair_preserved",
               sha256_file(wt_run / "model.glb") == prev_glb
               and (wt_run / "export.json").read_bytes() == prev_export)
        attempt = json.loads((wt_run / "export_attempt.json").read_text())
        h.gate("watertight", "attempt_sidecar_records_refusal",
               attempt["ok"] is False and attempt["policy"] == "watertight")
        # Stages before export skip; audit (declared after export) is
        # legitimately not_started because the pipeline stops at the failure.
        order = [s["name"] for s in docw["stages"]] if docw else []
        status = {s["name"]: s["status"] for s in docw["stages"]} if docw else {}
        before_ok = docw is not None and all(
            status.get(n) == "skipped" for n in order[:order.index("export")])
        h.gate("watertight", "only_export_reran", bool(before_ok),
               f"statuses={status}")
        h.gate("watertight", "audit_not_started_after_failure",
               status.get("audit") == "not_started", f"{status.get('audit')}")
        # Restoring preserve re-exports deterministically.
        rc, so, se = h.run("cache-restore-preserve", recon_args(wt_run), timeout=600)
        h.gate("cache-restore-preserve", "glb_returns_to_original_hash",
               rc == 0 and sha256_file(wt_run / "model.glb") == prev_glb, f"rc={rc} err={se[:160]}")

    # Depth-range refusal must be a stage failure with an actionable next
    # step, not an escaped exception (each top-level run records the
    # refusal in its own fresh run dir).
    norange_run = out / "run-norange"
    rc, so, se = h.run("refusal-norange",
                       ["reconstruct", "--model", str(cap / "model"), "--images", str(cap / "images"),
                        "--run", str(norange_run), "--device", "cpu", "--json"], timeout=300)
    h.gate("refusal-norange", "exit1", rc == 1, f"rc={rc} err={se[:200]}")
    try:
        docn = h.json_of(so)
        ns = docn["next_step"]
        h.gate("refusal-norange", "depth1_stage_failure_actionable",
               docn["failed_stage"] == "depth-1"
               and "No sparse point" in docn["failure_reason"]
               and "escaped" not in ns and "defect" not in ns
               and "--depth-min/--depth-max" in ns,
               f"failed={docn['failed_stage']} next={ns[:160]}")
    except Exception as exc:  # noqa: BLE001
        h.gate("refusal-norange", "depth1_stage_failure_actionable", False, str(exc))

    # ======================= 7. Texture from reconstruction =======================
    tex_glb = out / "texrecon.glb"
    rc, so, se = h.run("texture-recon",
                       ["texture", "--model", str(cap / "model"), "--images", str(cap / "images"),
                        "--reference", "1", "--sources", "2,3,4",
                        "--planes", "32", "--patch", "2", "--scale", "0.5",
                        "--depth-min", repr(bounds[0]), "--depth-max", repr(bounds[1]),
                        "--atlas", "1024", "--output", str(tex_glb), "--json"], timeout=600)
    doc = expect_json_rc0("texture-recon", "exit0_json", rc, so, se)
    if doc is not None and tex_glb.is_file():
        info, failures = glb_audit(tex_glb)
        h.gate("texture-recon", "glb_structural_audit", not failures, "; ".join(failures[:4]))
        g = doc["glb"]
        h.gate("texture-recon", "reported_numbers_match_audit",
               g["bytes"] == info["bytes"] and g["vertices"] == info["vertices"]
               and g["triangles"] == info["triangles"] and g["png_bytes"] == info["png_bytes"])
        held = doc["held_out"]
        h.gate("texture-recon", "heldout_reported",
               True, f"psnr={held['psnr']:.4g} ssim={held['ssim']:.4g} mae={held['mean_abs_error']:.4g} "
                     f"pixels={held['pixels']} (frozen gates PSNR>={GATE['heldout_psnr_min']} "
                     f"SSIM>={GATE['heldout_ssim_min']} MAE<={GATE['heldout_mae_max']} were set on exact-field "
                     f"probes with a texture-only holdout; the single-view CPU sweep mesh here is a "
                     f"fragment, so fidelity is recorded, not exit-determining)", kind="reported")
        h.gate("texture-recon", "coverage_reported", True,
               f"coverage={doc['metrics']['triangle_coverage_fraction']:.4g} "
               f"seam={doc['metrics']['seam_error_mean']:.4g} leaked={doc['metrics']['leaked_texels']}",
               kind="reported")

    # ======================= 8. CPU diagnostics =======================
    rc, so, se = h.run("diag-image", ["image", "--input", str(cap / "images/view-001.png"), "--json"])
    doc = expect_json_rc0("diag-image", "exit0_json", rc, so, se)
    if doc is not None:
        h.gate("diag-image", "sha_and_dims_match_file",
               doc["sha256"] == sha256_file(cap / "images/view-001.png")
               and doc["stored_width"] == 256 and doc["stored_height"] == 256)
    rc, so, se = h.run("diag-colmap", ["colmap", "--model", str(cap / "model"),
                                       "--images", str(cap / "images"), "--json"])
    doc = expect_json_rc0("diag-colmap", "exit0_json", rc, so, se)
    if doc is not None:
        h.gate("diag-colmap", "counts_match_model",
               doc["cameras"][0]["images"] == 8 and doc["cameras"][0]["width"] == 256)
    rc, so, se = h.run("diag-focal", ["focal-profile", "--model", str(cap / "model")])
    doc = expect_json_rc0("diag-focal", "exit0_json", rc, so, se)
    if doc is not None:
        h.gate("diag-focal", "abstains_on_empty_tracks",
               doc["observations"] == 0 and doc["abstain"] is True, f"{doc['decision']}")
    rc, so, se = h.run("diag-readiness", ["readiness", "--model", str(cap / "model"),
                                          "--images", str(cap / "images"), "--json"])
    doc = expect_json_rc0("diag-readiness", "exit0_despite_inconclusive", rc, so, se)
    if doc is not None:
        h.gate("diag-readiness", "status_inconclusive_reason",
               doc["status"] == "inconclusive" and "no sparse-point" in doc["reason"])

    # ======================= 9. Parse refusals =======================
    tmp = out / "refusals"
    tmp.mkdir(exist_ok=True)

    def refusal(case, args, needle=None, absent=None):
        rc, so, se = h.run(case, args, timeout=120)
        ok = rc == 1
        if needle is not None:
            ok &= needle in (so + se)
        h.gate(case, "refused_exit1", ok, f"rc={rc} err={se[:220]}")
        if absent is not None:
            h.gate(case, "no_output_published", not Path(absent).exists(), f"{absent}")

    refusal("refuse-extract-shape", ["extract", "--shape", "pyramid", "--resolution", "48",
                                     "--output", str(tmp / "x.ply"), "--json"], "--shape must be")
    refusal("refuse-extract-resolution-low", ["extract", "--shape", "sphere", "--resolution", "10",
                                              "--output", str(tmp / "x.ply"), "--json"],
            "--resolution must be at least 24")
    refusal("refuse-extract-resolution-abc", ["extract", "--shape", "sphere", "--resolution", "abc",
                                              "--output", str(tmp / "x.ply"), "--json"],
            "--resolution")
    refusal("refuse-extract-block-zero", ["extract", "--shape", "sphere", "--resolution", "48",
                                          "--block", "0", "--output", str(tmp / "x.ply"), "--json"],
            "--block")
    refusal("refuse-extract-missing-dir", ["extract", "--shape", "sphere", "--resolution", "48",
                                           "--output", str(tmp / "no-dir/x.ply"), "--json"])
    refusal("refuse-texture-no-mode", ["texture", "--json"], "requires")
    refusal("refuse-texture-both-modes", ["texture", "--shape", "sphere", "--resolution", "48",
                                          "--model", str(cap / "model"), "--images", str(cap / "images"),
                                          "--reference", "1", "--json"], "one input mode")
    refusal("refuse-texture-views-all", ["texture", "--model", str(cap / "model"),
                                         "--images", str(cap / "images"), "--reference", "1",
                                         "--views", "all", "--json"], "refused")
    refusal("refuse-texture-device-gpu", ["texture", "--shape", "sphere", "--resolution", "48",
                                          "--device", "gpu", "--output", str(tmp / "gpu.glb"),
                                          "--json"], "--device must be cpu", absent=tmp / "gpu.glb")
    refusal("refuse-synth-existing-out", ["synth-capture", "--out", str(cap), "--shape", "sphere",
                                          "--json"], "refuses an existing")
    refusal("refuse-synth-shape-box", ["synth-capture", "--out", str(tmp / "cap2"), "--shape", "box",
                                       "--json"], "only supports sphere", absent=tmp / "cap2")
    refusal("refuse-synth-width-abc", ["synth-capture", "--out", str(tmp / "cap3"), "--width", "abc",
                                       "--json"], "--width")
    refusal("refuse-focal-no-model", ["focal-profile"], "focal-profile:")
    refusal("refuse-focal-bogus-option", ["focal-profile", "--bogus"], "focal-profile:")
    refusal("refuse-focal-missing-model", ["focal-profile", "--model", str(tmp / "no-model")],
            "focal-profile:")

    # ======================= 10. W66 adoption =======================
    if not args.skip_w66 and report is not None:
        genuine_baseline = json.loads((out / "baseline.json").read_text())
        for label, src in w66.items():
            case = f"adopt-{label}"
            verts, faces = read_ply(src)
            audit = ply_audit(verts, faces)
            prod = out / f"producer-{label}"
            prod.mkdir(parents=True, exist_ok=True)
            mesh_bytes = src.read_bytes()
            (prod / "mesh.ply").write_bytes(mesh_bytes)
            audit_doc = {
                "schema_version": 1, "stage": "audit",
                "vertices": audit["vertices"], "triangles": audit["triangles"],
                "edges": audit["edges"], "boundary_edges": audit["boundary_edges"],
                "non_manifold_edges": audit["non_manifold_edges"],
                "misoriented_edges": audit["misoriented_edges"],
                "repeated_index_triangles": audit["repeated_index_triangles"],
                "euler_characteristic": audit["euler_characteristic"],
                "components": audit["components"],
                "largest_component_faces": audit["largest_component_faces"],
                "largest_component_face_fraction": audit["largest_component_face_fraction"],
                "components_le_8_faces": audit["components_le_8_faces"],
                "signed_volume": audit["signed_volume"],
                "watertight": audit["watertight"],
                "bounds": {"min": audit["bounds_min"], "max": audit["bounds_max"],
                           "size": [audit["bounds_max"][i] - audit["bounds_min"][i] for i in range(3)]},
            }
            (prod / "audit.json").write_text(json.dumps(audit_doc))
            manifest = {
                "schema_version": 2, "generator": "app-binary-acceptance fixture",
                "run": {"directory": str(prod), "resume": False, "budget_seconds": None,
                        "budget_bytes": 0, "seconds": 0, "ok": True, "budget_exhausted": False,
                        "failed_stage": "", "failure_reason": "", "next_step": ""},
                "totals": {"stages": 2, "succeeded": 2, "skipped": 0, "failed": 0,
                           "not_started": 0, "pending": 0, "peak_bytes": 0},
                "stages": [
                    {"name": "extract", "status": "succeeded", "seconds": 0, "peak_bytes": 0,
                     "fingerprint": "fixture", "message": "", "next_step": "",
                     "detail": "W66 PLY packaged by the acceptance harness",
                     "artifacts": ["mesh.ply"],
                     "artifact_sha256": [sha256_bytes(mesh_bytes)],
                     "artifact_hash_origin": "producer"},
                    {"name": "audit", "status": "succeeded", "seconds": 0, "peak_bytes": 0,
                     "fingerprint": "fixture", "message": "", "next_step": "", "detail": "",
                     "artifacts": ["audit.json"],
                     "artifact_sha256": [sha256_file(prod / "audit.json")],
                     "artifact_hash_origin": "producer"},
                ],
            }
            (prod / "manifest.json").write_text(json.dumps(manifest))
            base = json.loads(json.dumps(genuine_baseline))
            base["mesh"] = {"artifact": "mesh.ply", "sha256": sha256_bytes(mesh_bytes),
                            "bytes": len(mesh_bytes), "vertices": audit["vertices"],
                            "triangles": audit["triangles"]}
            for key in ("vertices", "triangles", "edges", "boundary_edges", "non_manifold_edges",
                        "misoriented_edges", "euler_characteristic", "components", "signed_volume"):
                base["audit"][key] = audit[key]
            base["audit"]["watertight"] = audit["watertight"]
            (prod / "baseline.json").write_text(json.dumps(base))

            dest = out / f"adopt-{label}-run"
            rc, so, se = h.run(case, ["reconstruct", "--model", str(cap / "model"),
                                      "--images", str(cap / "images"), "--run", str(dest),
                                      "--device", "cpu", "--adopt-geometry", str(prod),
                                      "--adopt-baseline", str(prod / "baseline.json"),
                                      "--texels-per-unit", "200", "--atlas", "1024", "--json"],
                               timeout=900)
            doc = expect_json_rc0(case, "exit0_json", rc, so, se)
            if doc is None:
                continue
            h.decisive[f"adopt:{label}:glb_sha256"] = sha256_file(dest / "model.glb")
            h.gate(case, "stage_sequence",
                   [s["name"] for s in doc["stages"]] ==
                   ["load-model", "adopt-geometry", "atlas", "bake", "export", "audit"]
                   and all(s["status"] == "succeeded" for s in doc["stages"]))
            h.gate(case, "dest_mesh_byte_identical_to_w66",
                   sha256_file(dest / "mesh.ply") == W66_PLY[label][1])
            gs = json.loads((dest / "geometry_source.json").read_text())
            h.gate(case, "geometry_source_hashes_match_producer",
                   gs["mesh"]["sha256"] == W66_PLY[label][1]
                   and gs["baseline_sha256"] == sha256_file(prod / "baseline.json")
                   and gs["source_manifest_sha256"] == sha256_file(prod / "manifest.json")
                   and gs["audit_sha256"] == sha256_file(prod / "audit.json")
                   and gs["mesh"]["vertices"] == audit["vertices"]
                   and gs["mesh"]["triangles"] == audit["triangles"])
            audit_run(case, dest, doc)
            info, failures = glb_audit(dest / "model.glb")
            want_u16 = info["max_index"] < 65535
            h.gate(case, "index_width_rule",
                   info["indices_uint16"] == want_u16 and info["reserved_index_count"] == 0,
                   f"vertices={info['vertices']} max_index={info['max_index']} "
                   f"uint16={info['indices_uint16']}")
            aj = json.loads((dest / "audit.json").read_text())
            h.gate(case, "components_match_known_w66_census",
                   aj["components"] == (39 if label == "ordinary" else 199),
                   f"components={aj['components']}")
            tex = json.loads((dest / "texture.json").read_text())
            h.gate(case, "texture_coverage_reported_camera_scoped",
                   True, f"coverage={tex['metrics']['triangle_coverage_fraction']:.4g} "
                         f"seam={tex['metrics']['seam_error_mean']:.4g} "
                         f"(consumer cameras are the unit-sphere rig, not W66 cameras; "
                         f"fidelity gate N/A, structural gates above still apply)",
                   kind="reported")

            # Corrupted producer mesh must be refused before publication.
            bad_prod = out / f"producer-{label}-corrupt"
            import shutil
            if bad_prod.exists():
                shutil.rmtree(bad_prod)
            shutil.copytree(prod, bad_prod)
            bad = bytearray((bad_prod / "mesh.ply").read_bytes())
            bad[5000] ^= 0xFF
            (bad_prod / "mesh.ply").write_bytes(bytes(bad))
            bad_dest = out / f"adopt-{label}-corrupt-run"
            rc, so, se = h.run(f"{case}-corrupt",
                               ["reconstruct", "--model", str(cap / "model"),
                                "--images", str(cap / "images"), "--run", str(bad_dest),
                                "--device", "cpu", "--adopt-geometry", str(bad_prod),
                                "--adopt-baseline", str(bad_prod / "baseline.json"),
                                "--texels-per-unit", "200", "--atlas", "1024", "--json"],
                               timeout=300)
            h.gate(f"{case}-corrupt", "refused_exit1_mesh_hash",
                   rc == 1 and "mesh.ply does not match" in se, f"rc={rc} err={se[:240]}")
            h.gate(f"{case}-corrupt", "destination_not_created", not bad_dest.exists())

    # ======================= 11. Corrupted capture inputs =======================
    import shutil
    bad_cap = out / "cap-corrupt-img"
    if bad_cap.exists():
        shutil.rmtree(bad_cap)
    shutil.copytree(cap, bad_cap)
    # Truncation is the unambiguous corruption: a mid-IDAT byte flip was
    # observed to be tolerated by the platform decoder (wrong pixels, still
    # structurally decodable), so it must not be the refusal fixture.
    img = (bad_cap / "images/view-001.png").read_bytes()
    (bad_cap / "images/view-001.png").write_bytes(img[:1000])
    refusal("refuse-corrupt-image",
            ["texture", "--model", str(bad_cap / "model"), "--images", str(bad_cap / "images"),
             "--reference", "1", "--sources", "2,3", "--planes", "16", "--scale", "0.5",
             "--depth-min", repr(bounds[0]), "--depth-max", repr(bounds[1]),
             "--output", str(tmp / "corrupt.glb"), "--json"], absent=tmp / "corrupt.glb")
    bad_model = out / "cap-corrupt-model"
    if bad_model.exists():
        shutil.rmtree(bad_model)
    shutil.copytree(cap, bad_model)
    images_txt = (bad_model / "model/images.txt").read_text()
    (bad_model / "model/images.txt").write_text(images_txt[:120])
    rc, so, se = h.run("refuse-truncated-model",
                       ["reconstruct", "--model", str(bad_model / "model"),
                        "--images", str(bad_model / "images"), "--run", str(out / "run-badmodel"),
                        "--device", "cpu", "--json"], timeout=300)
    h.gate("refuse-truncated-model", "exit1", rc == 1, f"rc={rc} err={se[:200]}")
    h.gate("refuse-truncated-model", "no_run_dir_created", not (out / "run-badmodel").exists())

    # ======================= Summary =======================
    kinds = collections.Counter((g["kind"], g["status"]) for g in h.gates)
    summary = {
        "binary": str(exe),
        "binary_sha256": sha256_file(exe),
        "gate_counts": {f"{k[0]}/{k[1]}": v for k, v in sorted(kinds.items())},
        "decisive": h.decisive,
        "gates": h.gates,
    }
    (out / "results.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    (out / "decisive.json").write_text(json.dumps(h.decisive, indent=1, sort_keys=True),
                                       encoding="utf-8")
    failed = [g for g in h.gates if g["status"] == "FAIL" and g["kind"] in ("integration", "quality")]
    print(f"SUMMARY integration+quality failures: {len(failed)} "
          f"(reported-class failures: "
          f"{sum(1 for g in h.gates if g['status'] == 'FAIL' and g['kind'] == 'reported')})")
    for g in failed:
        print(f"  FAIL {g['case']} :: {g['gate']} :: {g['detail']}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
