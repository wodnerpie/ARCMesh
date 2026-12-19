#!/usr/bin/env python3
"""W76 evaluator (evaluation only): fail-closed staged paired GLB check.

Arms: base = preserved pre-fix W75 raster.cpp, prod = production raster.cpp.
Everything else (mesh, atlas, RGB views, bake, export) is identical native
CPU code. Stages, each refusing to rerun (single prospective run):

  preflight | build-probes | run-probes | external | finalize

`external` decodes both GLBs with a self-contained parser + PNG decoder,
ray-casts them with one shared NumPy implementation (integer pixel
centres, independent Newton undistortion) and scores them against the
analytic field on a matched denominator. Two verdicts are reported
separately: directional attribution (score-only / visibility / fine
persistence) and the applicable W72 absolute gates. No promotion claim.

Usage:
  python tools/w76_evaluate.py --root D:/ARCMesh/W76-pairedglb-20261212 --stage preflight
Exit: 0 stage completed, 2 abort (preflight mismatch / failure / rerun).
"""
import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent

PRESERVED_RASTER = Path("D:/ARCMesh/W75-pixelcentre-20261212/preserved/src/geometry/raster.cpp")
PRESERVED_RASTER_SHA256 = "f4670cc8d62aa0e64b8550393ae9aae94ec216594a8bc62ee014ffadd24fc041"

W76_TOOLS = ["tools/w76_probe.cpp", "tools/w76_evaluate.py", "tools/w76_freeze.py"]
PREREG = "Docs/07_validation/w76_preregistration.md"

GEO_SOURCES = [
    "src/geometry/camera.cpp", "src/geometry/se3.cpp", "src/geometry/synthetic.cpp",
    "src/geometry/sweep.cpp", "src/geometry/stereo_prior.cpp", "src/geometry/patchmatch.cpp",
    "src/geometry/fusion.cpp", "src/geometry/marching_cubes.cpp", "src/geometry/surface_refine.cpp",
    "src/geometry/surface_placement.cpp", "src/geometry/depth_consensus.cpp",
    "src/geometry/mesh_audit.cpp", "src/geometry/component_support.cpp",
    "src/geometry/mesh_orient.cpp", "src/geometry/ply.cpp", "src/geometry/analytic_field.cpp",
    "src/geometry/texture.cpp", "src/geometry/bvh.cpp", "src/geometry/atlas.cpp",
    "src/geometry/bake.cpp", "src/geometry/glb.cpp", "src/geometry/raster.cpp",
    "src/geometry/metrics.cpp",
]
IMAGE_SOURCES = [
    "src/image/color.cpp", "src/image/decode.cpp", "src/image/orientation.cpp",
    "src/image/pyramid.cpp", "src/image/tile_cache.cpp", "src/image/encode.cpp",
]
EXTRA_SOURCES = ["src/app/surface_export.cpp"]

CL_FLAGS = "/nologo /std:c++20 /EHsc /O2 /MD /fp:precise"
CL_LIBS = "windowscodecs.lib ole32.lib bcrypt.lib"
VCVARS = r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"

# W72 absolute gates (Docs/07_validation/w72_real_pipeline_handoff.md), retained
# verbatim and reported separately from the W76 directional attribution.
W72_ABSOLUTE = {
    "coverage_of_triangle_texels_min": 0.99,
    "leaked_texels_max": 0,
    "sharpness_min": 0.80,
    "seam_mean_max": 0.08,
    "distortion_max": 0.25,
    "heldout_psnr_min_db": 30.0,
    "heldout_ssim_min": 0.95,
    "heldout_mae_max": 0.03,
    "heldout_holes_max": 0,
    "winding_agreement_min": 0.999,
}

# Directional hypothesis gates (frozen before the prospective run; see the
# preregistration for the rationale of each).
DIRECTIONAL = {
    "smooth_native_fixed_gain_min_db": 1.0,
    "fine_native_fixed_gain_min_db": -0.05,
    "fine_external_gap_below_smooth_min_db": 5.0,
    "prod_own_vs_analytic_valid_diff_max": 0,
    "prod_own_vs_analytic_rgb_exact_diff_max": 0,
    "field_formula_max_abs": 1e-6,
    "prod_depth_max_rel_max": 1e-5,
}

DENOMINATORS = {
    "prospective": {  # held-out views only; bake views are never scored
        "held0_pixels": 128 * 96, "held1_pixels": 124 * 92, "held2_pixels": 136 * 98,
        "bake_views": 6, "held_views": 3,
    },
    "dev": {
        "held0_pixels": 108 * 82, "held1_pixels": 104 * 80, "held2_pixels": 114 * 84,
        "bake_views": 6, "held_views": 3,
    },
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def prod_source_files():
    files = list(GEO_SOURCES) + list(IMAGE_SOURCES) + list(EXTRA_SOURCES)
    for sub in ("src/geometry", "src/image"):
        for header in sorted((REPO / sub).glob("*.h")):
            files.append(header.relative_to(REPO).as_posix())
    files.append("src/app/surface_export.h")
    files.append("src/geometry/raster.h")
    return sorted(set(files))


def required_files():
    files = {}
    for rel in W76_TOOLS + prod_source_files() + [PREREG]:
        files[Path(rel).as_posix()] = REPO / rel
    return files


def expected_config(root, probe_config):
    return {
        "root": Path(root).as_posix(),
        "probe_config": probe_config,
        "arms": {
            "base": "preserved pre-fix src/geometry/raster.cpp (W75 preserved, hash-bound)",
            "prod": "production src/geometry/raster.cpp (integer pixel centres)",
        },
        "compiler": "MSVC cl via VS2022 vcvars64, " + CL_FLAGS,
        "w72_absolute": dict(W72_ABSOLUTE),
        "directional": dict(DIRECTIONAL),
        "denominators": DENOMINATORS[probe_config],
        "preserved_raster": PRESERVED_RASTER.as_posix(),
        "preserved_raster_sha256": PRESERVED_RASTER_SHA256,
        "stages": ["preflight", "build-probes", "run-probes", "external", "finalize"],
    }


def read_stages(root, results):
    p = Path(results) / "STAGES.jsonl"
    if not p.is_file():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_stage(root, results, stage, launches, extra=None):
    rec = {"stage": stage, "launches": launches, "extra": extra or {},
           "wallSeconds": round(sum(e["seconds"] for e in launches), 3)}
    rec["slowestLaunch"] = max(launches, key=lambda e: e["seconds"]) if launches else None
    Path(results).mkdir(parents=True, exist_ok=True)
    with open(Path(results) / "STAGES.jsonl", "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(rec, sort_keys=True) + "\n")
    slow = rec["slowestLaunch"]
    print(f"[stage {stage}] launches={len(launches)} wall={rec['wallSeconds']}s slowest={slow}", flush=True)
    return rec


def require_stage(root, results, stage):
    done = [r["stage"] for r in read_stages(root, results)]
    if stage not in done:
        print(f"ABORT stage {stage} has not completed (done={done})")
        raise SystemExit(2)
    if done.count(stage) > 1:
        print(f"ABORT duplicate stage receipt {stage}")
        raise SystemExit(2)


def refuse_if_done(root, results, stage):
    if stage in [r["stage"] for r in read_stages(root, results)]:
        print(f"ABORT stage {stage} already completed; single run, no retry")
        raise SystemExit(2)


def run_launch(root, results, label, argv, cwd, tmp_root, save_stdout=None):
    env = dict(os.environ)
    Path(tmp_root).mkdir(parents=True, exist_ok=True)
    env["TEMP"] = Path(tmp_root).resolve().as_posix()
    env["TMP"] = Path(tmp_root).resolve().as_posix()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    t0 = time.time()
    proc = subprocess.run([str(a) for a in argv], capture_output=True, text=True, env=env, cwd=str(cwd))
    el = time.time() - t0
    entry = {"label": label, "argv": [str(a) for a in argv], "rc": proc.returncode,
             "seconds": round(el, 3)}
    print(f"[{label}] rc={proc.returncode} {el:.3f}s", flush=True)
    if save_stdout:
        p = Path(save_stdout)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(proc.stdout + "\nSTDERR\n" + proc.stderr, encoding="utf-8", newline="\n")
    entry["stdoutTail"] = (proc.stdout or "")[-500:]
    entry["stderrTail"] = (proc.stderr or "")[-500:]
    return entry


def preflight(root, results, probe_config):
    problems, details = [], {}
    prereg_path = Path(root) / "PREREGISTRATION.json"
    if not prereg_path.is_file():
        return ["prereg_missing"], {}
    prereg = json.loads(prereg_path.read_text(encoding="utf-8"))
    if prereg.get("config") != expected_config(root, probe_config):
        problems.append("config_mismatch")
        details["config"] = prereg.get("config")
    required = required_files()
    hashes = prereg.get("hashes", {})
    if set(hashes) != set(required):
        problems.append("hash_coverage_mismatch")
        details["omitted"] = sorted(set(required) - set(hashes))[:20]
        details["extra"] = sorted(set(hashes) - set(required))[:20]
    checked = 0
    for key in sorted(set(required) & set(hashes)):
        p = required[key]
        if not p.is_file():
            problems.append("bound_file_missing")
            details.setdefault("missing", []).append(key)
            continue
        if sha256_file(p) != hashes[key]:
            problems.append("hash_mismatch")
            details.setdefault("mismatched", []).append(key)
        checked += 1
    if not PRESERVED_RASTER.is_file() or sha256_file(PRESERVED_RASTER) != PRESERVED_RASTER_SHA256:
        problems.append("preserved_raster_mismatch")
    prod_raster = REPO / "src/geometry/raster.cpp"
    if prod_raster.is_file() and sha256_file(prod_raster) == PRESERVED_RASTER_SHA256:
        problems.append("prod_raster_equals_preserved")
    details["checkedFiles"] = checked
    details["expectedFiles"] = len(required)
    return sorted(set(problems)), details


def build_probe(root, results, arm, tmp_root):
    name = f"w76_probe_{arm}"
    build_dir = Path(root) / "build-probes"
    obj_dir = build_dir / "obj" / name
    obj_dir.mkdir(parents=True, exist_ok=True)
    exe = build_dir / f"{name}.exe"
    sources = [str(REPO / "tools/w76_probe.cpp")]
    for rel in GEO_SOURCES:
        if rel == "src/geometry/raster.cpp" and arm == "base":
            sources.append(str(PRESERVED_RASTER))
        else:
            sources.append(str(REPO / rel))
    sources += [str(REPO / s) for s in IMAGE_SOURCES + EXTRA_SOURCES]
    rsp_lines = [CL_FLAGS, f"/I{REPO.as_posix()}/src",
                 "/Fo" + obj_dir.as_posix() + "\\", "/Fe" + exe.as_posix()]
    rsp_lines += sources
    rsp_lines.append(CL_LIBS)
    rsp = build_dir / f"{name}.rsp"
    rsp.write_text("\n".join(rsp_lines) + "\n", encoding="utf-8", newline="\n")
    bat = build_dir / f"{name}.bat"
    bat.write_text(f'@echo off\ncall "{VCVARS}" >nul\ncl @{rsp.name}\n', encoding="utf-8", newline="\n")
    return run_launch(root, results, f"build:{arm}:{name}", ["cmd", "/c", str(bat)],
                      cwd=build_dir, tmp_root=tmp_root, save_stdout=build_dir / f"{name}.build.log")


# ---------------------------------------------------------------------------
# External GLB decoding / rendering (one shared implementation for both arms)
# ---------------------------------------------------------------------------

def parse_glb(path):
    data = Path(path).read_bytes()
    magic, version, length = struct.unpack_from("<III", data, 0)
    if magic != 0x46546C67 or version != 2 or length != len(data):
        raise ValueError(f"bad GLB header {path}")
    off = 12
    json_doc, bin_data = None, None
    while off < len(data):
        clen, ctype = struct.unpack_from("<II", data, off)
        payload = data[off + 8:off + 8 + clen]
        if ctype == 0x4E4F534A:
            json_doc = json.loads(payload.decode("utf-8"))
        elif ctype == 0x004E4942:
            bin_data = payload
        off += 8 + clen
    if json_doc is None or bin_data is None:
        raise ValueError(f"missing GLB chunks {path}")
    return data, json_doc, bin_data


def accessor_array(doc, bin_data, index):
    acc = doc["accessors"][index]
    view = doc["bufferViews"][acc["bufferView"]]
    comp = acc["componentType"]
    dtype = {5126: np.float32, 5123: np.uint16, 5125: np.uint32, 5121: np.uint8}[comp]
    ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
    start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
    count = acc["count"] * ncomp
    stride = view.get("byteStride")
    if stride and stride != np.dtype(dtype).itemsize * ncomp:
        raw = np.frombuffer(bin_data, dtype=np.uint8, count=stride * acc["count"], offset=start)
        raw = raw.reshape(acc["count"], stride)[:, :np.dtype(dtype).itemsize * ncomp]
        arr = np.ascontiguousarray(raw).view(dtype).reshape(acc["count"], ncomp)
    else:
        arr = np.frombuffer(bin_data, dtype=dtype, count=count, offset=start).reshape(acc["count"], ncomp)
    return np.array(arr, copy=True)


def decode_png(png):
    if png[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("bad PNG signature")
    off, idat, ihdr = 8, b"", None
    plte = None
    while off < len(png):
        clen, ctype = struct.unpack_from(">I4s", png, off)
        payload = png[off + 8:off + 8 + clen]
        if ctype == b"IHDR":
            ihdr = struct.unpack(">IIBBBBB", payload)
        elif ctype == b"IDAT":
            idat += payload
        elif ctype == b"PLTE":
            plte = payload
        off += 12 + clen
    width, height, bitdepth, colortype, _comp, _filt, interlace = ihdr
    if bitdepth != 8 or interlace != 0:
        raise ValueError(f"unsupported PNG depth/interlace {bitdepth}/{interlace}")
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[colortype]
    raw = zlib.decompress(idat)
    stride = width * channels
    out = np.zeros((height, stride), dtype=np.uint8)
    prev = np.zeros(stride, dtype=np.int32)
    pos = 0
    for y in range(height):
        ftype = raw[pos]
        pos += 1
        row = np.frombuffer(raw, dtype=np.uint8, count=stride, offset=pos).astype(np.int32)
        pos += stride
        recon = row.copy()
        if ftype == 1:
            for i in range(channels, stride):
                recon[i] = (recon[i] + recon[i - channels]) & 0xFF
        elif ftype == 2:
            recon = (recon + prev) & 0xFF
        elif ftype == 3:
            for i in range(stride):
                left = recon[i - channels] if i >= channels else 0
                recon[i] = (recon[i] + (left + prev[i]) // 2) & 0xFF
        elif ftype == 4:
            for i in range(stride):
                a = recon[i - channels] if i >= channels else 0
                b = prev[i]
                c = prev[i - channels] if i >= channels else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pred = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                recon[i] = (recon[i] + pred) & 0xFF
        elif ftype != 0:
            raise ValueError(f"bad PNG filter {ftype}")
        out[y] = (recon & 0xFF).astype(np.uint8)
        prev = (recon & 0xFF).astype(np.int32)
    img = out.reshape(height, width, channels)
    if colortype == 3:
        palette = np.frombuffer(plte, dtype=np.uint8).reshape(-1, 3)
        img = palette[img[:, :, 0]]
    elif channels == 1:
        img = np.repeat(img, 3, axis=2)
    return img[:, :, :3]


def glb_geometry(path):
    data, doc, bin_data = parse_glb(path)
    prim = doc["meshes"][0]["primitives"][0]
    attrs = prim["attributes"]
    positions = accessor_array(doc, bin_data, attrs["POSITION"]).astype(np.float64)
    normals = accessor_array(doc, bin_data, attrs["NORMAL"]).astype(np.float64) if "NORMAL" in attrs else None
    uvs = accessor_array(doc, bin_data, attrs["TEXCOORD_0"]).astype(np.float64)
    indices = accessor_array(doc, bin_data, prim["indices"]).reshape(-1).astype(np.int64)
    tris = indices.reshape(-1, 3)
    image_info = doc["images"][0]
    view = doc["bufferViews"][image_info["bufferView"]]
    start = view.get("byteOffset", 0)
    png = bin_data[start:start + view["byteLength"]]
    material = doc["materials"][0] if doc.get("materials") else {}
    return {
        "bytes": data, "sha256": hashlib.sha256(data).hexdigest(), "doc": doc,
        "positions": positions, "normals": normals, "uvs": uvs, "tris": tris,
        "png": png, "png_sha256": hashlib.sha256(png).hexdigest(),
        "png_img": decode_png(png), "material": material,
        "primitive": prim,
    }


def weld_map(positions):
    """Exact float32-tuple welding. Returns (welded ids per vertex, count)."""
    keys = {}
    ids = np.empty(len(positions), dtype=np.int64)
    for i, p in enumerate(positions):
        key = struct.pack("<fff", np.float32(p[0]), np.float32(p[1]), np.float32(p[2]))
        if key not in keys:
            keys[key] = len(keys)
        ids[i] = keys[key]
    return ids, len(keys)


def distort_np(n, k1, k2, p1, p2):
    x, y = n[..., 0], n[..., 1]
    r2 = x * x + y * y
    radial = 1.0 + k1 * r2 + k2 * r2 * r2
    xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return np.stack([xd, yd], axis=-1)


def undistort_np(distorted, k1, k2, p1, p2):
    n = distorted.copy()
    eps = 1e-6
    for _ in range(60):
        f = distort_np(n, k1, k2, p1, p2)
        ex = n.copy(); ex[..., 0] += eps
        ey = n.copy(); ey[..., 1] += eps
        fx = distort_np(ex, k1, k2, p1, p2)
        fy = distort_np(ey, k1, k2, p1, p2)
        j00 = (fx[..., 0] - f[..., 0]) / eps
        j10 = (fx[..., 1] - f[..., 1]) / eps
        j01 = (fy[..., 0] - f[..., 0]) / eps
        j11 = (fy[..., 1] - f[..., 1]) / eps
        det = j00 * j11 - j01 * j10
        rx = f[..., 0] - distorted[..., 0]
        ry = f[..., 1] - distorted[..., 1]
        stepx = (rx * j11 - ry * j01) / det
        stepy = (ry * j00 - rx * j10) / det
        n[..., 0] -= stepx
        n[..., 1] -= stepy
        if np.max(np.abs(stepx) + np.abs(stepy)) < 1e-13:
            break
    return n


def raycast_view(cam, positions, tris):
    """Integer-centre rays; returns hit tri, barycentric (u_b, v_c), world, camDepth."""
    w, h = int(cam["width"]), int(cam["height"])
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    distorted = np.stack([(xs - cam["cx"]) / cam["fx"], (ys - cam["cy"]) / cam["fy"]], axis=-1)
    if int(cam["model"]) == 1 and (cam["k1"] or cam["k2"] or cam["p1"] or cam["p2"]):
        nd = undistort_np(distorted, cam["k1"], cam["k2"], cam["p1"], cam["p2"])
    else:
        nd = distorted
    dirs_cam = np.stack([nd[..., 0], nd[..., 1], np.ones_like(nd[..., 0])], axis=-1).reshape(-1, 3)
    rotation = np.array(cam["rotation"], dtype=np.float64).reshape(3, 3)
    origin = np.array(cam["center"], dtype=np.float64)
    dirs = dirs_cam @ rotation  # R^T * d == d^T R rows: (R^T d)^T = d^T R
    v0 = positions[tris[:, 0]]
    v1 = positions[tris[:, 1]]
    v2 = positions[tris[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0
    npix = w * h
    hit_tri = np.full(npix, -1, dtype=np.int64)
    hit_u = np.zeros(npix)
    hit_v = np.zeros(npix)
    hit_s = np.full(npix, np.inf)
    chunk = 512
    for start in range(0, npix, chunk):
        d = dirs[start:start + chunk]                     # (P,3)
        pvec = np.cross(d[:, None, :], e2[None, :, :])    # (P,T,3)
        det = np.einsum("ij,pij->pi", e1, pvec)
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = np.where(np.abs(det) > 1e-14, 1.0 / np.where(det == 0, 1.0, det), 0.0)
        tvec = origin[None, None, :] - v0[None, :, :]
        u = np.einsum("pij,pij->pi", tvec, pvec) * inv
        qvec = np.cross(tvec, e1[None, :, :])
        v = np.einsum("pj,pij->pi", d, qvec) * inv
        s = np.einsum("ij,pij->pi", e2, qvec) * inv
        valid = (np.abs(det) > 1e-14) & (u >= -1e-12) & (u <= 1.0 + 1e-12) & (v >= -1e-12) & \
                (u + v <= 1.0 + 1e-12) & (s > 1e-9)
        s_valid = np.where(valid, s, np.inf)
        best = np.argmin(s_valid, axis=1)
        best_s = s_valid[np.arange(len(d)), best]
        ok = np.isfinite(best_s)
        idx = np.arange(start, start + len(d))[ok]
        hit_tri[idx] = best[ok]
        hit_u[idx] = u[ok, best[ok]]
        hit_v[idx] = v[ok, best[ok]]
        hit_s[idx] = best_s[ok]
    world = np.zeros((npix, 3))
    ok = hit_tri >= 0
    if np.any(ok):
        a = v0[hit_tri[ok]]
        world[ok] = a + e1[hit_tri[ok]] * hit_u[ok][:, None] + e2[hit_tri[ok]] * hit_v[ok][:, None]
    return {"tri": hit_tri.reshape(h, w), "u": hit_u.reshape(h, w), "v": hit_v.reshape(h, w),
            "s": hit_s.reshape(h, w), "world": world.reshape(h, w, 3)}


def splitmix_np(x):
    with np.errstate(over="ignore"):
        x = x + np.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return x ^ (x >> np.uint64(31))


def field_rgb_np(world, component, pattern, params):
    x, y, z = world[..., 0], world[..., 1], world[..., 2]
    if pattern == "smooth":
        s = params["smoothFreqScale"]
        r = np.clip(0.52 + 0.30 * np.sin(s * (2.1 * x + 0.8 * y + 0.7 * z) + 0.4) *
                    np.cos(s * (1.7 * y - 1.0 * x) + 0.3) +
                    0.10 * np.sin(s * (3.7 * (x - y) + 0.5 * z)), 0.05, 0.95)
        g = np.clip(0.50 + 0.30 * np.sin(s * (1.9 * y - 1.3 * z) + 1.1) *
                    np.cos(s * (2.3 * x + 0.6 * y) - 0.2) +
                    0.10 * np.sin(s * (4.1 * (y + 0.5 * x))), 0.05, 0.95)
        b = np.clip(0.48 + 0.30 * np.sin(s * (2.6 * z + 1.2 * x) - 0.7) *
                    np.cos(s * (1.5 * x + 2.0 * y) + 0.9) +
                    0.10 * np.cos(s * (3.3 * (x + 0.7 * z))), 0.05, 0.95)
        out = np.stack([r, g, b], axis=-1)
    else:
        fx_, fy_ = params["fineX"], params["fineY"]
        chans = []
        for channel in range(3):
            off = 0.37 * channel - (0.29 if channel == 1 else 0.0)
            cellx = np.floor((x + 3.0 + off) * fx_).astype(np.int64).astype(np.uint64)
            celly = np.floor((y + 3.0 - off) * fy_).astype(np.int64).astype(np.uint64)
            cellz = np.floor((z + 3.0 + 0.13 * channel) * fx_ * 0.7).astype(np.int64).astype(np.uint64)
            hh = splitmix_np(cellx * np.uint64(0x9E3779B97F4A7C15) ^
                             celly * np.uint64(0xC2B2AE3D27D4EB4F) ^
                             cellz * np.uint64(0x165667B19E3779F9) ^
                             np.uint64(channel + 1) * np.uint64(0x27D4EB2F165667C5))
            chans.append(0.08 + 0.84 * (hh >> np.uint64(11)).astype(np.float64) / 9007199254740992.0)
        out = np.stack(chans, axis=-1)
    inv = (component == 1)
    if np.any(inv):
        out = np.where(inv[..., None], 1.0 - out, out)
    return out


def linear_to_srgb_np(v):
    v = np.clip(v, 0.0, None)
    return np.where(v <= 0.0031308, 12.92 * v, 1.055 * np.power(v, 1.0 / 2.4) - 0.055)


def sample_png_bilinear(img_f, u, v):
    """img_f: (H,W,3) float sRGB in [0,1]. Returns sampled (...,3) and hole mask."""
    height, width = img_f.shape[:2]
    fx = np.clip(u * width - 0.5, 0.0, width - 1.0)
    fy = np.clip(v * height - 0.5, 0.0, height - 1.0)
    x0 = np.floor(fx).astype(np.int64)
    y0 = np.floor(fy).astype(np.int64)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    tx = (fx - x0)[..., None]
    ty = (fy - y0)[..., None]
    top = img_f[y0, x0] * (1 - tx) + img_f[y0, x1] * tx
    bot = img_f[y1, x0] * (1 - tx) + img_f[y1, x1] * tx
    sampled = top * (1 - ty) + bot * ty
    nx = np.clip(np.floor(fx + 0.5).astype(np.int64), 0, width - 1)
    ny = np.clip(np.floor(fy + 0.5).astype(np.int64), 0, height - 1)
    hole = np.all(img_f[ny, nx] == 0.0, axis=-1)
    return sampled, hole


def pooled_global_ssim(lum_a_list, lum_b_list):
    a = np.concatenate([v.ravel() for v in lum_a_list]) if lum_a_list else np.zeros(0)
    b = np.concatenate([v.ravel() for v in lum_b_list]) if lum_b_list else np.zeros(0)
    if a.size == 0:
        return 0.0
    ma, mb = a.mean(), b.mean()
    va = a.var()
    vb = b.var()
    cov = ((a - ma) * (b - mb)).mean()
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return float(((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2)))


def mask_metrics(sampled_srgb, truth_srgb, mask):
    if not np.any(mask):
        return {"count": 0, "psnr": 0.0, "mae": 0.0, "se": 0.0, "ae_sum": 0.0}
    lum_a = sampled_srgb[..., 0] * 0.2126 + sampled_srgb[..., 1] * 0.7152 + sampled_srgb[..., 2] * 0.0722
    lum_b = truth_srgb[..., 0] * 0.2126 + truth_srgb[..., 1] * 0.7152 + truth_srgb[..., 2] * 0.0722
    d = (lum_a - lum_b)[mask]
    se = float(np.sum(d * d))
    ae = float(np.sum(np.abs(sampled_srgb - truth_srgb)[mask]))
    n = int(np.count_nonzero(mask))
    mse = se / n
    return {"count": n, "psnr": float(-10.0 * np.log10(mse)) if mse > 0 else 100.0,
            "mae": ae / (3.0 * n), "se": se, "ae_sum": ae}


def external_stage(root, results, probe_config):
    t0 = time.time()
    probe = {}
    glbs = {}
    for arm in ("base", "prod"):
        p = Path(results) / f"probe-{arm}" / f"probe-{arm}.json"
        if not p.is_file():
            print(f"ABORT missing probe output {p}")
            return 2, {}
        probe[arm] = json.loads(p.read_text(encoding="utf-8"))
        glbs[arm] = {}
        for pattern in ("smooth", "fine"):
            glb_path = Path(results) / "glb" / arm / f"w76_{pattern}_{arm}.glb"
            if not glb_path.is_file():
                print(f"ABORT missing GLB {glb_path}")
                return 2, {}
            glbs[arm][pattern] = glb_geometry(glb_path)
            glbs[arm][pattern]["path"] = glb_path.as_posix()

    checks, reasons = {}, []

    def check(label, ok, detail):
        checks[label] = {"ok": bool(ok), "detail": detail}
        if not ok:
            reasons.append(label)

    # --- sanity: arm probes agree on scene/atlas; bake/held disjoint ----------
    check("atlas_hash_equal", probe["base"]["atlas"]["hash"] == probe["prod"]["atlas"]["hash"],
          {"base": probe["base"]["atlas"]["hash"], "prod": probe["prod"]["atlas"]["hash"]})
    check("mesh_counts_equal",
          probe["base"]["mesh"]["vertices"] == probe["prod"]["mesh"]["vertices"] and
          probe["base"]["mesh"]["triangles"] == probe["prod"]["mesh"]["triangles"],
          {"base": [probe["base"]["mesh"]["vertices"], probe["base"]["mesh"]["triangles"]],
           "prod": [probe["prod"]["mesh"]["vertices"], probe["prod"]["mesh"]["triangles"]]})
    bake_ids = {int(c["id"]) for c in probe["prod"]["bakeCameras"]}
    held_ids = {int(c["id"]) for c in probe["prod"]["heldCameras"]}
    check("bake_held_disjoint", bake_ids.isdisjoint(held_ids),
          {"bake_ids": sorted(bake_ids), "held_ids": sorted(held_ids)})
    check("atlas_validate_ok", probe["base"]["atlas"]["validateOk"] and probe["prod"]["atlas"]["validateOk"], "")
    for arm in ("base", "prod"):
        dd = probe[arm]["depthDiag"]
        pooled_max_rel = max(d["maxRelBothCovered"] for d in dd)
        detail = {"pooledMaxRelBothCovered": pooled_max_rel,
                  "coverageDiffTotal": sum(d["coverageDiff"] for d in dd),
                  "bandPixels": sum(d["bandPixels"] for d in dd),
                  "bandCoverageDiff": sum(d["bandCoverageDiff"] for d in dd)}
        if arm == "prod":
            check("prod_depth_exact_vs_analytic",
                  pooled_max_rel <= DIRECTIONAL["prod_depth_max_rel_max"], detail)
        else:
            check("base_depth_discrimination", pooled_max_rel > 100 * DIRECTIONAL["prod_depth_max_rel_max"], detail)

    # --- truth field formula cross-check against probe samples ----------------
    params = probe["prod"]["params"]
    field_max = 0.0
    for sample in probe["prod"].get("truthSamples", []):
        world = np.array(sample["world"], dtype=np.float64).reshape(1, 3)
        got = field_rgb_np(world, np.array([sample["component"]]), "smooth", params)[0]
        field_max = max(field_max, float(np.max(np.abs(got - np.array(sample["rgb"])))))
    check("field_formula_matches_probe",
          field_max <= DIRECTIONAL["field_formula_max_abs"], {"maxAbs": field_max})

    # --- probe mesh welded topology (component mapping source) ----------------
    probe_pos = np.array(probe["prod"]["mesh"]["positions"], dtype=np.float64)
    probe_tris = np.array(probe["prod"]["mesh"]["triangleIndices"], dtype=np.int64)
    probe_weld, probe_weld_count = weld_map(probe_pos)
    probe_welded = probe_weld[probe_tris]
    # Welded-triangle tuple -> (probe directed tuple, component)
    comp_of_tri = {}
    for comp in probe["prod"]["mesh"]["components"]:
        for t in range(comp["triFirst"], comp["triFirst"] + comp["triCount"]):
            comp_of_tri[t] = int(comp["name"] == "thin_occluder") * 1 + \
                (2 if comp["name"] == "separated_small" else 0)
    tuple_to_comp = {}
    directed_probe = []
    for t, tri in enumerate(probe_welded):
        key = tuple(int(v) for v in tri)
        directed_probe.append(key)
        tuple_to_comp[key] = comp_of_tri[t]
        tuple_to_comp[tuple(sorted(key))] = comp_of_tri[t]

    atlas_w, atlas_h = probe["prod"]["atlas"]["width"], probe["prod"]["atlas"]["height"]

    per_pattern = {}
    external_by_arm_pattern = {}
    for pattern in ("smooth", "fine"):
        info = {}
        # Geometry/topology/material/PNG verification per arm (same code both).
        welded_info = {}
        for arm in ("base", "prod"):
            g = glbs[arm][pattern]
            weld, weld_count = weld_map(g["positions"])
            welded = weld[g["tris"]]
            welded_sorted = sorted(tuple(sorted(int(v) for v in tri)) for tri in welded)
            directed = [tuple(int(v) for v in tri) for tri in welded]
            probe_sorted = sorted(tuple(sorted(k)) for k in directed_probe)
            directed_set = set(directed)
            probe_set = set(directed_probe)
            # Winding agreement: fraction of GLB directed triangles whose
            # directed welded tuple exists in the probe directed set.
            agree = sum(1 for d in directed if d in probe_set) / max(1, len(directed))
            doc = g["doc"]
            prim = g["primitive"]
            material = g["material"]
            pbr = material.get("pbrMetallicRoughness", {})
            mat_ok = (prim.get("material") == 0 and "baseColorTexture" in pbr and
                      pbr["baseColorTexture"].get("index") == 0)
            tex = g["png_img"]
            uv_min = float(g["uvs"].min()) if g["uvs"].size else 0.0
            uv_max = float(g["uvs"].max()) if g["uvs"].size else 0.0
            welded_info[arm] = {
                "path": g["path"], "sha256": g["sha256"], "bytes": len(g["bytes"]),
                "png_sha256": g["png_sha256"], "png_bytes": len(g["png"]),
                "vertices": int(len(g["positions"])), "triangles": int(len(g["tris"])),
                "welded_vertices": int(weld_count), "winding_agreement": agree,
                "topology_equal_probe": welded_sorted == probe_sorted,
                "uv_range": [uv_min, uv_max], "uv_in_range": uv_min >= 0.0 and uv_max <= 1.0,
                "png_dims": [int(tex.shape[1]), int(tex.shape[0])],
                "png_dims_equal_atlas": [int(tex.shape[1]), int(tex.shape[0])] == [atlas_w, atlas_h],
                "material_ok": bool(mat_ok),
                "metallic": pbr.get("metallicFactor"), "roughness": pbr.get("roughnessFactor"),
                "basecolor_factor": pbr.get("baseColorFactor"),
                "normals_unit_max_err": float(np.max(np.abs(np.linalg.norm(g["normals"], axis=1) - 1.0))) if g["normals"] is not None else None,
                "has_texcoord": "TEXCOORD_0" in prim.get("attributes", {}),
                "index_count": int(len(g["tris"]) * 3),
                "_weld": weld, "_welded": welded,
            }
            winfo = welded_info[arm]
            check(f"glb_{pattern}_{arm}_topology_equal_probe", winfo["topology_equal_probe"], winfo["welded_vertices"])
            check(f"glb_{pattern}_{arm}_validate_ok", probe[arm]["patterns"][pattern]["glb"]["validate"]["ok"],
                  probe[arm]["patterns"][pattern]["glb"]["validate"]["errors"])
            check(f"glb_{pattern}_{arm}_material", winfo["material_ok"] and winfo["has_texcoord"],
                  {"material": material})
            check(f"glb_{pattern}_{arm}_png_dims", winfo["png_dims_equal_atlas"], winfo["png_dims"])
            check(f"glb_{pattern}_{arm}_uv_range", winfo["uv_in_range"], winfo["uv_range"])
        geo_equal = (welded_info["base"]["_welded"].tolist() == welded_info["prod"]["_welded"].tolist() or
                     sorted(tuple(sorted(int(v) for v in t)) for t in welded_info["base"]["_welded"]) ==
                     sorted(tuple(sorted(int(v) for v in t)) for t in welded_info["prod"]["_welded"]))
        tex_equal = welded_info["base"]["png_sha256"] == welded_info["prod"]["png_sha256"]
        glb_equal = welded_info["base"]["sha256"] == welded_info["prod"]["sha256"]
        info["byte_parity"] = {
            "glb_sha256": {"base": welded_info["base"]["sha256"], "prod": welded_info["prod"]["sha256"]},
            "glb_bytes_equal": welded_info["base"]["bytes"] == welded_info["prod"]["bytes"],
            "glb_identical": glb_equal, "png_identical": tex_equal,
            "geometry_topology_equal_arms": bool(geo_equal),
        }
        check(f"glb_{pattern}_geometry_equal_arms", bool(geo_equal), "")
        info["arms"] = {arm: {k: v for k, v in welded_info[arm].items() if not k.startswith("_")}
                        for arm in ("base", "prod")}

        # --- external ray-cast render on held views (same impl both arms) -----
        # Canonical ray cast per arm from its own GLB geometry.
        renders = {}
        for arm in ("base", "prod"):
            g = glbs[arm][pattern]
            per_view = []
            for cam in probe["prod"]["heldCameras"]:
                hit = raycast_view(cam, g["positions"], g["tris"])
                tri_idx = hit["tri"]
                # Component per pixel via welded tuple of the hit GLB triangle.
                comp = np.full(tri_idx.shape, -1, dtype=np.int64)
                weld = welded_info[arm]["_weld"]
                welded_all = welded_info[arm]["_welded"]
                flat_tri = tri_idx.ravel()
                flat_comp = comp.ravel()
                for pi in range(flat_tri.size):
                    t = int(flat_tri[pi])
                    if t < 0:
                        continue
                    key = tuple(int(v) for v in welded_all[t])
                    flat_comp[pi] = tuple_to_comp.get(key, tuple_to_comp.get(tuple(sorted(key)), -1))
                comp = flat_comp.reshape(tri_idx.shape)
                wgt_a = 1.0 - hit["u"] - hit["v"]
                corner_uv = g["uvs"][g["tris"][np.clip(tri_idx, 0, len(g["tris"]) - 1)]]
                uv = (corner_uv[..., 0, :] * wgt_a[..., None] +
                      corner_uv[..., 1, :] * hit["u"][..., None] +
                      corner_uv[..., 2, :] * hit["v"][..., None])
                img_f = g["png_img"].astype(np.float64) / 255.0
                sampled, hole = sample_png_bilinear(img_f, uv[..., 0], uv[..., 1])
                per_view.append({"hit": hit, "comp": comp, "uv": uv,
                                 "sampled": sampled, "hole": hole})
            renders[arm] = per_view

        # Matched denominator: pixels hit in BOTH arm ray casts with the same
        # component. Truth colour from the base-arm hit world (geometries are
        # verified equal; the world is a property of the shared mesh).
        view_results = []
        pooled = {}
        for arm in ("base", "prod"):
            pooled[arm] = {"interior": [], "all": [], "band": [],
                           "comp": {0: [], 1: [], 2: []},
                           "holes_interior": 0, "interior_pixels": 0}
        for vi, cam in enumerate(probe["prod"]["heldCameras"]):
            hb = renders["base"][vi]["hit"]
            hp = renders["prod"][vi]["hit"]
            both = (hb["tri"] >= 0) & (hp["tri"] >= 0) & \
                   (renders["base"][vi]["comp"] == renders["prod"][vi]["comp"]) & \
                   (renders["base"][vi]["comp"] >= 0)
            comp = renders["base"][vi]["comp"]
            depth = hb["s"]
            world = hb["world"]
            truth_lin = field_rgb_np(world, comp, pattern, params)
            truth_srgb = linear_to_srgb_np(truth_lin)
            h_, w_ = both.shape
            interior = both.copy()
            band = np.zeros_like(both)
            # Neighbour tests (edge pixels count as band, never interior).
            def shift(mask, dy, dx):
                out = np.zeros_like(mask)
                ys = slice(max(0, dy), h_ + min(0, dy))
                xs = slice(max(0, dx), w_ + min(0, dx))
                ysrc = slice(max(0, -dy), h_ + min(0, -dy))
                xsrc = slice(max(0, -dx), w_ + min(0, -dx))
                out[ys, xs] = mask[ysrc, xsrc]
                return out
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nb_both = shift(both, dy, dx)
                nb_comp = shift(comp, dy, dx)
                nb_depth = shift(depth, dy, dx)
                same_comp = nb_comp == comp
                with np.errstate(invalid="ignore", divide="ignore"):
                    rel = np.abs(nb_depth - depth) / np.maximum(depth, 1e-12)
                bad = ~(nb_both & same_comp) | (rel > 0.05)
                band |= both & bad
                interior &= nb_both & same_comp
            interior &= both
            band &= both
            entry = {"view": vi, "both_pixels": int(np.count_nonzero(both)),
                     "interior_pixels": int(np.count_nonzero(interior)),
                     "band_pixels": int(np.count_nonzero(band)), "arms": {}}
            for arm in ("base", "prod"):
                sampled = renders[arm][vi]["sampled"]
                hole = renders[arm][vi]["hole"]
                m_int = mask_metrics(sampled, truth_srgb, interior)
                m_all = mask_metrics(sampled, truth_srgb, both)
                m_band = mask_metrics(sampled, truth_srgb, band)
                comp_m = {}
                for c in (0, 1, 2):
                    cmask = both & (comp == c)
                    comp_m[str(c)] = mask_metrics(sampled, truth_srgb, cmask)
                    pooled[arm]["comp"][c].append(comp_m[str(c)])
                holes_int = int(np.count_nonzero(hole & interior))
                pooled[arm]["interior"].append(m_int)
                pooled[arm]["all"].append(m_all)
                pooled[arm]["band"].append(m_band)
                pooled[arm]["holes_interior"] += holes_int
                pooled[arm]["interior_pixels"] += int(np.count_nonzero(interior))
                lum_s = sampled[..., 0] * 0.2126 + sampled[..., 1] * 0.7152 + sampled[..., 2] * 0.0722
                lum_t = truth_srgb[..., 0] * 0.2126 + truth_srgb[..., 1] * 0.7152 + truth_srgb[..., 2] * 0.0722
                entry["arms"][arm] = {
                    "interior": {k: m_int[k] for k in ("count", "psnr", "mae")},
                    "all": {k: m_all[k] for k in ("count", "psnr", "mae")},
                    "band": {k: m_band[k] for k in ("count", "psnr", "mae")},
                    "comp": {k: {kk: v[kk] for kk in ("count", "psnr", "mae")} for k, v in comp_m.items()},
                    "holes_interior": holes_int,
                    "_lum_s_interior": lum_s[interior], "_lum_t_interior": lum_t[interior],
                }
            view_results.append(entry)
        # Pooled external metrics per arm.
        ext = {}
        for arm in ("base", "prod"):
            def pool(metrics_list):
                se = sum(m["se"] for m in metrics_list)
                ae = sum(m["ae_sum"] for m in metrics_list)
                n = sum(m["count"] for m in metrics_list)
                if n == 0:
                    return {"count": 0, "psnr": 0.0, "mae": 0.0}
                mse = se / n
                return {"count": n, "psnr": float(-10.0 * np.log10(mse)) if mse > 0 else 100.0,
                        "mae": ae / (3.0 * n)}
            lum_s = [view_results[v]["arms"][arm]["_lum_s_interior"] for v in range(len(view_results))]
            lum_t = [view_results[v]["arms"][arm]["_lum_t_interior"] for v in range(len(view_results))]
            ext[arm] = {
                "interior": pool(pooled[arm]["interior"]),
                "all": pool(pooled[arm]["all"]),
                "band": pool(pooled[arm]["band"]),
                "comp": {str(c): pool(pooled[arm]["comp"][c]) for c in (0, 1, 2)},
                "holes_interior": pooled[arm]["holes_interior"],
                "interior_pixels": pooled[arm]["interior_pixels"],
                "ssim_interior_pooled": pooled_global_ssim(lum_s, lum_t),
            }
        for entry in view_results:
            for arm in ("base", "prod"):
                entry["arms"][arm].pop("_lum_s_interior")
                entry["arms"][arm].pop("_lum_t_interior")
        info["views"] = view_results
        info["external"] = ext
        external_by_arm_pattern[pattern] = ext

        # H1 conditional: identical PNG => identical external scores (exact).
        if tex_equal:
            for key in ("interior", "all", "band"):
                check(f"h1_{pattern}_external_equal_when_png_identical_{key}",
                      ext["base"][key]["psnr"] == ext["prod"][key]["psnr"] and
                      ext["base"][key]["mae"] == ext["prod"][key]["mae"],
                      {key: [ext["base"][key], ext["prod"][key]]})
            check(f"h1_{pattern}_holes_equal_when_png_identical",
                  ext["base"]["holes_interior"] == ext["prod"]["holes_interior"],
                  {"base": ext["base"]["holes_interior"], "prod": ext["prod"]["holes_interior"]})
        per_pattern[pattern] = info

    # --- native fixed-texture cross-evaluation gains (from probe JSONs) -------
    def pooled_native_psnr(arm, pattern, key="nativeFixed"):
        views = probe[arm]["patterns"][pattern][key]
        se = 0.0
        n = 0
        for v in views:
            cnt = v["interiorMatched"]
            if cnt <= 0:
                continue
            mse = 10.0 ** (-v["psnrInterior"] / 10.0) if v["psnrInterior"] < 100.0 else 0.0
            se += cnt * mse
            n += cnt
        if n == 0:
            return 0.0, 0
        mse = se / n
        return (float(-10.0 * np.log10(mse)) if mse > 0 else 100.0), n

    native_gains = {}
    for pattern in ("smooth", "fine"):
        pb, nb = pooled_native_psnr("base", pattern)
        pp, npp = pooled_native_psnr("prod", pattern)
        native_gains[pattern] = {"base_psnr": pb, "prod_psnr": pp, "delta_db": pp - pb,
                                 "base_matched": nb, "prod_matched": npp}
    check("h1_smooth_native_fixed_gain",
          native_gains["smooth"]["delta_db"] >= DIRECTIONAL["smooth_native_fixed_gain_min_db"],
          native_gains["smooth"])
    check("h1_fine_native_fixed_gain",
          native_gains["fine"]["delta_db"] >= DIRECTIONAL["fine_native_fixed_gain_min_db"],
          native_gains["fine"])

    # --- H2 visibility: own raster-depth bake vs analytic-depth bake ----------
    h2 = {}
    for arm in ("base", "prod"):
        h2[arm] = {}
        for pattern in ("smooth", "fine"):
            ov = probe[arm]["patterns"][pattern]["ownVsAnalytic"]
            h2[arm][pattern] = ov
    for pattern in ("smooth", "fine"):
        check(f"h2_{pattern}_prod_equals_analytic",
              h2["prod"][pattern]["validDiffTexels"] <= DIRECTIONAL["prod_own_vs_analytic_valid_diff_max"] and
              h2["prod"][pattern]["rgbExactDiffChannels"] <= DIRECTIONAL["prod_own_vs_analytic_rgb_exact_diff_max"],
              h2["prod"][pattern])
        check(f"h2_{pattern}_prod_not_worse_than_base",
              h2["prod"][pattern]["validDiffTexels"] <= h2["base"][pattern]["validDiffTexels"] and
              h2["prod"][pattern]["rgbExactDiffChannels"] <= h2["base"][pattern]["rgbExactDiffChannels"],
              {"base": h2["base"][pattern], "prod": h2["prod"][pattern]})
        # External occlusion-band error must not be worse for prod.
        check(f"h2_{pattern}_external_band_prod_not_worse",
              external_by_arm_pattern[pattern]["prod"]["band"]["mae"] <=
              external_by_arm_pattern[pattern]["base"]["band"]["mae"] + 1e-12,
              {"base_band_mae": external_by_arm_pattern[pattern]["base"]["band"]["mae"],
               "prod_band_mae": external_by_arm_pattern[pattern]["prod"]["band"]["mae"],
               "base_band_count": external_by_arm_pattern[pattern]["base"]["band"]["count"],
               "prod_band_count": external_by_arm_pattern[pattern]["prod"]["band"]["count"]})

    # --- H3 fine-frequency persistence -----------------------------------------
    smooth_ext = external_by_arm_pattern["smooth"]["prod"]["interior"]["psnr"]
    fine_ext = external_by_arm_pattern["fine"]["prod"]["interior"]["psnr"]
    check("h3_fine_external_gap_below_smooth",
          fine_ext <= smooth_ext - DIRECTIONAL["fine_external_gap_below_smooth_min_db"],
          {"smooth_prod_psnr": smooth_ext, "fine_prod_psnr": fine_ext,
           "gap_db": smooth_ext - fine_ext})
    check("h3_fine_native_fixed_gap_below_smooth",
          native_gains["fine"]["prod_psnr"] <=
          native_gains["smooth"]["prod_psnr"] - DIRECTIONAL["fine_external_gap_below_smooth_min_db"],
          native_gains)

    # --- W72 absolute gates (prod arm, reported separately) ---------------------
    abs_checks, abs_reasons = {}, []

    def acheck(label, ok, detail):
        abs_checks[label] = {"ok": bool(ok), "detail": detail}
        if not ok:
            abs_reasons.append(label)

    mprod = {p: probe["prod"]["patterns"][p]["metrics"] for p in ("smooth", "fine")}
    for pattern in ("smooth", "fine"):
        mm = mprod[pattern]
        ext = external_by_arm_pattern[pattern]["prod"]
        acheck(f"w72_{pattern}_coverage",
               mm["coverageOfTriangleTexels"] >= W72_ABSOLUTE["coverage_of_triangle_texels_min"],
               mm["coverageOfTriangleTexels"])
        acheck(f"w72_{pattern}_leakage_zero",
               mm["leakedTexels"] <= W72_ABSOLUTE["leaked_texels_max"], mm["leakedTexels"])
        acheck(f"w72_{pattern}_sharpness",
               mm["sharpnessRatio"] >= W72_ABSOLUTE["sharpness_min"], mm["sharpnessRatio"])
        acheck(f"w72_{pattern}_seam",
               mm["seamErrorMean"] <= W72_ABSOLUTE["seam_mean_max"], mm["seamErrorMean"])
        acheck(f"w72_{pattern}_distortion",
               max(mm["distortionMax"], probe["prod"]["atlas"]["maxDistortion"]) <= W72_ABSOLUTE["distortion_max"],
               {"metrics": mm["distortionMax"], "atlas": probe["prod"]["atlas"]["maxDistortion"]})
        acheck(f"w72_{pattern}_psnr",
               ext["interior"]["psnr"] >= W72_ABSOLUTE["heldout_psnr_min_db"], ext["interior"]["psnr"])
        acheck(f"w72_{pattern}_ssim",
               ext["ssim_interior_pooled"] >= W72_ABSOLUTE["heldout_ssim_min"], ext["ssim_interior_pooled"])
        acheck(f"w72_{pattern}_mae",
               ext["interior"]["mae"] <= W72_ABSOLUTE["heldout_mae_max"], ext["interior"]["mae"])
        acheck(f"w72_{pattern}_holes_zero",
               ext["holes_interior"] <= W72_ABSOLUTE["heldout_holes_max"], ext["holes_interior"])
    for pattern in ("smooth", "fine"):
        acheck(f"w72_{pattern}_winding",
               per_pattern[pattern]["arms"]["prod"]["winding_agreement"] >= W72_ABSOLUTE["winding_agreement_min"],
               per_pattern[pattern]["arms"]["prod"]["winding_agreement"])

    directional_ok = len(reasons) == 0
    summary = {
        "config": probe_config,
        "verdictDirectional": "PASS" if directional_ok else "FAIL",
        "directionalReasons": reasons,
        "directionalChecks": checks,
        "verdictW72Absolute": "PASS" if not abs_reasons else "FAIL",
        "w72AbsoluteReasons": abs_reasons,
        "w72AbsoluteChecks": abs_checks,
        "nativeFixedGains": native_gains,
        "h2OwnVsAnalytic": h2,
        "visibilityDiag": {arm: probe[arm]["visibilityDiag"] for arm in ("base", "prod")},
        "depthDiag": {arm: probe[arm]["depthDiag"] for arm in ("base", "prod")},
        "bakeStats": {arm: {p: {"mesh": probe[arm]["patterns"][p]["meshBake"]["stats"],
                                "analytic": probe[arm]["patterns"][p]["analyticBake"]["stats"]}
                            for p in ("smooth", "fine")} for arm in ("base", "prod")},
        "metrics": {arm: {p: probe[arm]["patterns"][p]["metrics"] for p in ("smooth", "fine")}
                    for arm in ("base", "prod")},
        "nativeFixed": {arm: {p: probe[arm]["patterns"][p]["nativeFixed"] for p in ("smooth", "fine")}
                        for arm in ("base", "prod")},
        "nativeOwn": {arm: {p: probe[arm]["patterns"][p]["nativeOwn"] for p in ("smooth", "fine")}
                      for arm in ("base", "prod")},
        "patterns": per_pattern,
        "externalSeconds": round(time.time() - t0, 3),
    }
    out_path = Path(results) / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"[external] directional={summary['verdictDirectional']} reasons={reasons} "
          f"w72absolute={summary['verdictW72Absolute']} reasons={abs_reasons} "
          f"seconds={summary['externalSeconds']}", flush=True)
    return 0, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--results", default=None)
    ap.add_argument("--stage", required=True)
    ap.add_argument("--probe-config", default="prospective", choices=["prospective", "dev"])
    args = ap.parse_args()
    root = Path(args.root)
    results = Path(args.results) if args.results else root / "results"
    stage = args.stage
    tmp_root = root / "work" / "tmp"

    if stage == "preflight":
        refuse_if_done(root, results, stage)
        problems, details = preflight(root, results, args.probe_config)
        if problems:
            print("PREFLIGHT-FAIL " + ",".join(sorted(set(problems))), flush=True)
            print(json.dumps({"problems": sorted(set(problems)), **details}, indent=1, sort_keys=True))
            details["problems"] = sorted(set(problems))
            append_stage(root, results, stage, [], extra={"preflight": details, "passed": False})
            return 2
        print(f"PREFLIGHT-PASS checked={details.get('checkedFiles')} expected={details.get('expectedFiles')}")
        append_stage(root, results, stage, [], extra={"preflight": details, "passed": True})
        return 0

    require_stage(root, results, "preflight")
    pre = [r for r in read_stages(root, results) if r["stage"] == "preflight"][-1]
    if not pre["extra"].get("passed"):
        print("ABORT preflight failed; fail closed (zero launches)")
        return 2
    refuse_if_done(root, results, stage)
    launches = []

    if stage == "build-probes":
        for arm in ("base", "prod"):
            launches.append(build_probe(root, results, arm, tmp_root / f"build-{arm}"))
        ok = all(x["rc"] == 0 for x in launches)
        append_stage(root, results, stage, launches, extra={"passed": ok})
        return 0 if ok else 2

    require_stage(root, results, "build-probes")

    if stage == "run-probes":
        for arm in ("base", "prod"):
            exe = root / "build-probes" / f"w76_probe_{arm}.exe"
            run_dir = results / f"probe-{arm}"
            run_dir.mkdir(parents=True, exist_ok=True)
            glb_dir = results / "glb" / arm
            glb_dir.mkdir(parents=True, exist_ok=True)
            e = run_launch(root, results, f"probe:{arm}",
                           [str(exe), "--config", args.probe_config, "--arm", arm,
                            "--outdir", glb_dir.as_posix()],
                           cwd=run_dir, tmp_root=run_dir / "tmp",
                           save_stdout=run_dir / "stdout.txt")
            launches.append(e)
            out_file = run_dir / "stdout.txt"
            first = out_file.read_text(encoding="utf-8", newline="").splitlines()[0] if out_file.is_file() and out_file.read_text(encoding="utf-8", newline="").splitlines() else ""
            (run_dir / f"probe-{arm}.json").write_text(first + "\n", encoding="utf-8", newline="\n")
        ok = all(x["rc"] == 0 for x in launches)
        append_stage(root, results, stage, launches, extra={"passed": ok})
        return 0 if ok else 2

    require_stage(root, results, "run-probes")

    if stage == "external":
        t0 = time.time()
        rc, summary = external_stage(root, results, args.probe_config)
        el = time.time() - t0
        entry = {"label": "external:glb-decode-render", "argv": ["<internal>"],
                 "rc": rc, "seconds": round(el, 3)}
        launches.append(entry)
        ok = rc == 0
        append_stage(root, results, stage, launches,
                     extra={"passed": ok,
                            "verdictDirectional": summary.get("verdictDirectional") if summary else None,
                            "verdictW72Absolute": summary.get("verdictW72Absolute") if summary else None})
        return 0 if ok else 2

    require_stage(root, results, "external")

    if stage == "finalize":
        summary = json.loads((results / "summary.json").read_text(encoding="utf-8"))
        all_launches = []
        for rec in read_stages(root, results):
            all_launches.extend(rec.get("launches", []))
        total = round(sum(e["seconds"] for e in all_launches), 3)
        slowest = max(all_launches, key=lambda e: e["seconds"]) if all_launches else None
        summary["timing"] = {"launchCount": len(all_launches), "totalSeconds": total,
                             "slowestLaunch": slowest}
        (results / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        append_stage(root, results, stage, launches,
                     extra={"passed": True, "verdictDirectional": summary["verdictDirectional"],
                            "verdictW72Absolute": summary["verdictW72Absolute"]})
        entries = []
        for path in sorted(results.rglob("*")):
            if path.is_file() and path.name != "SHA256SUMS":
                entries.append((path.relative_to(results).as_posix(), sha256_file(path)))
        sums = "".join(f"{h}  {rel}\n" for rel, h in entries)
        (results / "SHA256SUMS").write_bytes(sums.encode("utf-8"))
        verified = sum(1 for rel, h in entries if sha256_file(results / rel) == h)
        print(f"[finalize] SHA256SUMS entries={len(entries)} verified={verified} "
              f"directional={summary['verdictDirectional']} w72={summary['verdictW72Absolute']}")
        return 0

    print(f"ABORT unknown stage {stage}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
