#!/usr/bin/env python3
"""W77 evaluator (evaluation only): fail-closed staged fine-loss diagnostic.

One production probe run (mesh/atlas/cameras shared) produces crossed
sine/fine x point/integrated-source production bakes plus evaluation-only
ideal/best intermediate textures, all exported through the actual preserve
exporter. Stages, each refusing to rerun (single prospective run):

  preflight | build-probe | run-probe | external | finalize

`build-probe-raw` is pre-freeze tooling only: it builds the probe used for
the geometry-only canonical GLB from which matched-mask hashes are frozen
into PREREGISTRATION.json (see w77_freeze.py). It performs no bake/scoring
and records no stage receipt.

`external` decodes every GLB with a self-contained parser + PNG decoder,
ray-casts the canonical GLB once (integer pixel centres, independent Newton
undistortion), samples every variant at identical UVs on frozen matched
masks, and decomposes the production error into matched stage increments
with their covariance (cancellation), plus quantization, texel-footprint,
source-integration, pyramid and blend isolations at held pixels and texels.
Verdicts are reported separately: sanity, diagnostic localisation, and the
retained W72 absolute gates. No promotion claim.

Usage:
  python tools/w77_evaluate.py --root D:/ARCMesh/W77-fineloss-20261212 --stage preflight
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

W77_TOOLS = ["tools/w77_probe.cpp", "tools/w77_evaluate.py", "tools/w77_freeze.py"]
PREREG = "Docs/07_validation/w77_preregistration.md"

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
# verbatim and reported separately from the W77 diagnostic localisation.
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

# Diagnostic gates (frozen before the prospective run; see the preregistration
# for the rationale and dev-rehearsal margins of each).
DIAGNOSTIC = {
    "field_formula_max_abs": 1e-6,
    "prod_depth_max_rel_max": 1e-5,
    "replication_max_abs": 1e-6,
    "sine_nyquist_factor": 0.75,
    "quant_mse_fraction_max": 0.01,
    "sine_ideal_amp_min": 0.95,
    "sine_ideal_psnr_min_db": 40.0,
    "sine_source_amp_drop_min": 0.03,
    "dominant_over_second_min": 1.5,
    "fine_source_over_repr_min": 1.5,
    "pyramid_mse_fraction_max": 0.01,
    "pyramid_level1_fraction_max": 0.05,
    "texint_sine_amp_drop_max": 0.02,
    "fine_prod_vs_ideal_gap_min_db": 3.0,
    "sine_prod_vs_ideal_gap_min_db": 3.0,
    "blend_texel_mse_ratio_max": 1.25,
    "int_fine_contrast_drop_min": 0.02,
    "int_sine_amp_gain_max": 0.01,
}

DENOMINATORS = {
    "prospective": {  # held-out views only; bake views are never scored
        "held0_pixels": 130 * 98, "held1_pixels": 126 * 94, "held2_pixels": 138 * 100,
        "bake_views": 6, "held_views": 3,
    },
    "dev": {
        "held0_pixels": 110 * 84, "held1_pixels": 106 * 82, "held2_pixels": 116 * 86,
        "bake_views": 6, "held_views": 3,
    },
}

PATTERNS = ("sine", "fine")
SOURCES = ("point", "int")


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
    for rel in W77_TOOLS + prod_source_files() + [PREREG]:
        files[Path(rel).as_posix()] = REPO / rel
    return files


def expected_config(root, probe_config):
    return {
        "root": Path(root).as_posix(),
        "probe_config": probe_config,
        "raster": "production src/geometry/raster.cpp (integer pixel centres)",
        "compiler": "MSVC cl via VS2022 vcvars64, " + CL_FLAGS,
        "w72_absolute": dict(W72_ABSOLUTE),
        "diagnostic": dict(DIAGNOSTIC),
        "denominators": DENOMINATORS[probe_config],
        "patterns": list(PATTERNS),
        "sources": list(SOURCES),
        "stages": ["preflight", "build-probe", "run-probe", "external", "finalize"],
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
    # Geometry inputs frozen by w77_freeze: canonical GLB + geometry.json
    # (matched masks are recomputed here from those hash-bound files; this
    # is in-process Python only, no subprocess launch).
    geo = prereg.get("geometry", {})
    canon = Path(root) / "geometry" / "canonical.glb"
    geom_json_path = Path(root) / "geometry" / "geometry.json"
    if not canon.is_file() or not geom_json_path.is_file():
        problems.append("geometry_missing")
    else:
        if sha256_file(canon) != geo.get("canonicalGlbSha256"):
            problems.append("canonical_glb_hash_mismatch")
        if sha256_file(geom_json_path) != geo.get("geometryJsonSha256"):
            problems.append("geometry_json_hash_mismatch")
        probe_src = REPO / "tools/w77_probe.cpp"
        if not probe_src.is_file() or sha256_file(probe_src) != geo.get("probeSourceSha256"):
            problems.append("probe_source_not_geometry_source")
        try:
            geom = json.loads(geom_json_path.read_text(encoding="utf-8"))
            masks = compute_masks(canon, geom)
            frozen = prereg.get("masks", {})
            details["maskHash"] = masks["hash"]
            details["maskCounts"] = masks["counts"]
            if masks["hash"] != frozen.get("hash") or masks["counts"] != frozen.get("counts"):
                problems.append("mask_mismatch_frozen")
        except Exception as exc:  # fail closed with the reason recorded
            problems.append("mask_recompute_failed")
            details["maskError"] = repr(exc)
    details["checkedFiles"] = checked
    details["expectedFiles"] = len(required)
    return sorted(set(problems)), details


def build_probe(root, results, tmp_root, build_dir_name="build-probe"):
    name = "w77_probe"
    build_dir = Path(root) / build_dir_name
    obj_dir = build_dir / "obj" / name
    obj_dir.mkdir(parents=True, exist_ok=True)
    exe = build_dir / f"{name}.exe"
    sources = [str(REPO / "tools/w77_probe.cpp")]
    sources += [str(REPO / rel) for rel in GEO_SOURCES]
    sources += [str(REPO / s) for s in IMAGE_SOURCES + EXTRA_SOURCES]
    rsp_lines = [CL_FLAGS, f"/I{REPO.as_posix()}/src",
                 "/Fo" + obj_dir.as_posix() + "\\", "/Fe" + exe.as_posix()]
    rsp_lines += sources
    rsp_lines.append(CL_LIBS)
    rsp = build_dir / f"{name}.rsp"
    rsp.write_text("\n".join(rsp_lines) + "\n", encoding="utf-8", newline="\n")
    bat = build_dir / f"{name}.bat"
    bat.write_text(f'@echo off\ncall "{VCVARS}" >nul\ncl @{rsp.name}\n', encoding="utf-8", newline="\n")
    return run_launch(root, results, f"build:{name}", ["cmd", "/c", str(bat)],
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
    if pattern == "sine":
        chans = []
        for c in range(3):
            phase = 2.0 * np.pi * (params["sineFx"][c] * x + params["sineFy"][c] * y) \
                + params["sinePhase"][c]
            chans.append(0.5 + params["sineAmp"] * np.sin(phase))
        out = np.stack(chans, axis=-1)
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
    if pattern == "fine":
        inv = (component == 1)
        if np.any(inv):
            out = np.where(inv[..., None], 1.0 - out, out)
    return out


def linear_to_srgb_np(v):
    v = np.clip(v, 0.0, None)
    return np.where(v <= 0.0031308, 12.92 * v, 1.055 * np.power(v, 1.0 / 2.4) - 0.055)


def srgb_to_linear_np(v):
    v = np.clip(v, 0.0, 1.0)
    return np.where(v <= 0.04045, v / 12.92, np.power((v + 0.055) / 1.055, 2.4))


def predicted_png_byte(linear):
    """Production export rounding: lround(255 * linearToSrgb(clamp01(x)))."""
    s = linear_to_srgb_np(np.clip(linear, 0.0, 1.0))
    return np.clip(np.floor(s * 255.0 + 0.5), 0, 255).astype(np.int64)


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


def component_map_from_geometry(geom):
    """Welded GLB triangle tuple -> component index (probe mesh order)."""
    probe_pos = np.array(geom["mesh"]["positions"], dtype=np.float64)
    probe_tris = np.array(geom["mesh"]["triangleIndices"], dtype=np.int64)
    probe_weld, _ = weld_map(probe_pos)
    probe_welded = probe_weld[probe_tris]
    comp_of_tri = {}
    for comp in geom["mesh"]["components"]:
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
    return tuple_to_comp, directed_probe


def compute_masks(canonical_path, geom):
    """Frozen matched masks from the canonical GLB, one raycast per held view.

    Deterministic in (canonical GLB bytes, geometry.json): freeze.py embeds
    the hash/counts, preflight recomputes them before any launch, and the
    external stage recomputes and checks them again before scoring.
    """
    g = glb_geometry(canonical_path)
    tuple_to_comp, _ = component_map_from_geometry(geom)
    weld, _ = weld_map(g["positions"])
    welded_all = weld[g["tris"]]
    views, counts = [], []
    digest = hashlib.sha256()
    for cam in geom["heldCameras"]:
        hit = raycast_view(cam, g["positions"], g["tris"])
        tri_idx = hit["tri"]
        comp = np.full(tri_idx.shape, -1, dtype=np.int64)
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
        both = (tri_idx >= 0) & (comp >= 0)
        depth = hit["s"]
        h_, w_ = both.shape

        def shift(mask, dy, dx):
            out = np.zeros_like(mask)
            ys = slice(max(0, dy), h_ + min(0, dy))
            xs = slice(max(0, dx), w_ + min(0, dx))
            ysrc = slice(max(0, -dy), h_ + min(0, -dy))
            xsrc = slice(max(0, -dx), w_ + min(0, -dx))
            out[ys, xs] = mask[ysrc, xsrc]
            return out

        interior = both.copy()
        band = np.zeros_like(both)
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
        for arr in (both.astype(np.uint8), comp.astype(np.int8),
                    interior.astype(np.uint8), band.astype(np.uint8)):
            digest.update(np.ascontiguousarray(arr).tobytes())
        counts.append({
            "hit": int(np.count_nonzero(both)),
            "interior": int(np.count_nonzero(interior)),
            "band": int(np.count_nonzero(band)),
            "comp0": int(np.count_nonzero(both & (comp == 0))),
            "comp1": int(np.count_nonzero(both & (comp == 1))),
            "comp2": int(np.count_nonzero(both & (comp == 2))),
            "width": int(w_), "height": int(h_),
        })
        views.append({"cam": cam, "hit": hit, "comp": comp, "uv": uv,
                      "both": both, "interior": interior, "band": band})
    return {"hash": digest.hexdigest(), "counts": counts, "views": views, "canonical": g}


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


# ---------------------------------------------------------------------------
# Transfer / chain helpers
# ---------------------------------------------------------------------------

def lum_of(img):
    return img[..., 0] * 0.2126 + img[..., 1] * 0.7152 + img[..., 2] * 0.0722


def psnr_of_mse(mse):
    return float(-10.0 * np.log10(mse)) if mse > 0 else 100.0


def wrap_angle(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def sine_regression(sampled_lin, world, mask, params, channel):
    """Fit one channel against sin/cos of its known tone (pooled interior)."""
    x = world[..., 0][mask]
    y = world[..., 1][mask]
    v = sampled_lin[..., channel][mask]
    theta = 2.0 * np.pi * (params["sineFx"][channel] * x + params["sineFy"][channel] * y)
    basis = np.stack([np.sin(theta), np.cos(theta), np.ones_like(theta)], axis=1)
    coef, *_ = np.linalg.lstsq(basis, v, rcond=None)
    amp = float(np.hypot(coef[0], coef[1]))
    phase = float(np.arctan2(coef[1], coef[0]))
    return {
        "ampRatio": amp / float(params["sineAmp"]),
        "ampAbs": amp,
        "phaseErr": float(wrap_angle(phase - params["sinePhase"][channel])),
        "offset": float(coef[2]),
        "count": int(v.size),
    }


def contrast_ratios(sampled_lin, truth_lin, mask):
    out = []
    for c in range(3):
        s = float(np.std(sampled_lin[..., c][mask]))
        t = float(np.std(truth_lin[..., c][mask]))
        out.append(s / t if t > 0 else 0.0)
    return out


def gradient_energy_ratios(sampled_lin, truth_lin, interior, comp):
    """Image-space neighbour-difference energy ratio on interior pairs."""
    num = np.zeros(3)
    den = np.zeros(3)
    cnt = 0
    for dy, dx in ((0, 1), (1, 0)):
        if dy:
            m = interior[:-1, :] & interior[1:, :] & (comp[:-1, :] == comp[1:, :])
            a_s, b_s = sampled_lin[:-1], sampled_lin[1:]
            a_t, b_t = truth_lin[:-1], truth_lin[1:]
        else:
            m = interior[:, :-1] & interior[:, 1:] & (comp[:, :-1] == comp[:, 1:])
            a_s, b_s = sampled_lin[:, :-1], sampled_lin[:, 1:]
            a_t, b_t = truth_lin[:, :-1], truth_lin[:, 1:]
        mm = m[:, :, None]
        num += np.sum(np.where(mm, (a_s - b_s) ** 2, 0.0), axis=(0, 1))
        den += np.sum(np.where(mm, (a_t - b_t) ** 2, 0.0), axis=(0, 1))
        cnt += int(np.count_nonzero(m))
    ratios = [float(num[c] / den[c]) if den[c] > 0 else 0.0 for c in range(3)]
    return {"perChannel": ratios, "mean": float(np.mean(ratios)), "pairs": cnt}


def pool_metrics(metrics_list):
    se = sum(m["se"] for m in metrics_list)
    ae = sum(m["ae_sum"] for m in metrics_list)
    n = sum(m["count"] for m in metrics_list)
    if n == 0:
        return {"count": 0, "psnr": 0.0, "mae": 0.0, "mse": 0.0}
    mse = se / n
    return {"count": n, "psnr": psnr_of_mse(mse), "mae": ae / (3.0 * n), "mse": float(mse)}


def texel_metrics(variant_lin, analytic_lin, mask):
    """Linear-RGB texel error plus sRGB-luminance PSNR on a texel subset."""
    if not np.any(mask):
        return {"count": 0, "mseRgbLin": 0.0, "maeRgbLin": 0.0, "psnrSrgbLum": 0.0}
    d = variant_lin[mask] - analytic_lin[mask]
    mse_rgb = float(np.mean(d * d))
    mae_rgb = float(np.mean(np.abs(d)))
    lv = lum_of(linear_to_srgb_np(np.clip(variant_lin, 0.0, 1.0)))[mask]
    lt = lum_of(linear_to_srgb_np(np.clip(analytic_lin, 0.0, 1.0)))[mask]
    dd = lv - lt
    return {"count": int(np.count_nonzero(mask)), "mseRgbLin": mse_rgb,
            "maeRgbLin": mae_rgb, "psnrSrgbLum": psnr_of_mse(float(np.mean(dd * dd)))}


def read_bin(path, dtype, shape):
    arr = np.fromfile(path, dtype=dtype)
    expected = int(np.prod(shape)) if shape else arr.size
    if arr.size != expected:
        raise ValueError(f"binary {path} has {arr.size} elements, expected {expected}")
    return arr.reshape(shape)
def external_stage(root, results, probe_config):
    t0 = time.time()
    root = Path(root)
    results = Path(results)
    probe_path = results / "probe.json"
    prereg_path = root / "PREREGISTRATION.json"
    canon_path = root / "geometry" / "canonical.glb"
    geom_path = root / "geometry" / "geometry.json"
    for needed in (probe_path, prereg_path, canon_path, geom_path):
        if not needed.is_file():
            print(f"ABORT missing {needed}")
            return 2, {}
    probe = json.loads(probe_path.read_text(encoding="utf-8"))
    prereg = json.loads(prereg_path.read_text(encoding="utf-8"))
    geom = json.loads(geom_path.read_text(encoding="utf-8"))
    params = probe["params"]
    sanity, diagnostic = {}, {}

    def chk(store, label, ok, detail):
        store[label] = {"ok": bool(ok), "status": "pass" if ok else "fail", "detail": detail}
        return bool(ok)

    # --- frozen masks (recomputed from the canonical GLB, checked vs freeze) --
    masks = compute_masks(canon_path, geom)
    frozen_masks = prereg.get("masks", {})
    chk(sanity, "mask_hash_matches_frozen", masks["hash"] == frozen_masks.get("hash"),
        {"computed": masks["hash"], "frozen": frozen_masks.get("hash")})
    chk(sanity, "mask_counts_match_frozen", masks["counts"] == frozen_masks.get("counts"),
        {"computed": masks["counts"], "frozen": frozen_masks.get("counts")})
    for vi, cnt in enumerate(masks["counts"]):
        chk(sanity, f"denominator_view{vi}_positive", cnt["interior"] > 1000 and cnt["hit"] > 0, cnt)
    chk(sanity, "probe_mesh_equals_geometry_mesh",
        probe["mesh"] == geom["mesh"], "exact JSON equality of mesh blocks")
    chk(sanity, "atlas_hash_probe_equals_geometry",
        probe["atlas"]["hash"] == geom["atlas"]["hash"],
        {"probe": probe["atlas"]["hash"], "geometry": geom["atlas"]["hash"]})
    bake_ids = {int(c["id"]) for c in probe["bakeCameras"]}
    held_ids = {int(c["id"]) for c in probe["heldCameras"]}
    chk(sanity, "bake_held_disjoint", bake_ids.isdisjoint(held_ids),
        {"bake_ids": sorted(bake_ids), "held_ids": sorted(held_ids)})
    pooled_depth = max(d["maxRelBothCovered"] for d in probe["depthDiag"])
    chk(sanity, "prod_depth_exact_vs_analytic",
        pooled_depth <= DIAGNOSTIC["prod_depth_max_rel_max"],
        {"pooledMaxRelBothCovered": pooled_depth,
         "coverageDiffTotal": sum(d["coverageDiff"] for d in probe["depthDiag"])})
    # Field formula cross-checks against probe truth samples, per pattern.
    for pat in PATTERNS:
        fmax = 0.0
        n = 0
        for sample in probe.get("truthSamples", []):
            if sample.get("pattern") != pat:
                continue
            n += 1
            world = np.array(sample["world"], dtype=np.float64).reshape(1, 3)
            got = field_rgb_np(world, np.array([sample["component"]]), pat, params)[0]
            fmax = max(fmax, float(np.max(np.abs(got - np.array(sample["rgb"])))))
        chk(sanity, f"field_formula_{pat}", n > 0 and fmax <= DIAGNOSTIC["field_formula_max_abs"],
            {"maxAbs": fmax, "samples": n})
    # Sine below source/atlas Nyquist (probe-reported sampling densities).
    nyq = probe["nyquist"]
    nyq_src = nyq["minSourcePxPerUnit"] / 2.0
    nyq_atlas = nyq["atlasTexelsPerUnitMin"] / 2.0
    for c in range(3):
        fmag = float(np.hypot(params["sineFx"][c], params["sineFy"][c]))
        bound = DIAGNOSTIC["sine_nyquist_factor"] * min(nyq_src, nyq_atlas)
        chk(sanity, f"sine_below_nyquist_ch{c}", fmag < bound,
            {"freqMag": fmag, "bound": bound, "nyquistSource": nyq_src,
             "nyquistAtlas": nyq_atlas})
    # Replication validation (probe-reported against actual bakeTexture).
    for pat in PATTERNS:
        for src in SOURCES:
            rep = probe["patterns"][pat]["sources"][src]["replication"]
            chk(sanity, f"replication_blend_{pat}_{src}",
                rep["blendValidDiffTexels"] == 0 and
                rep["blendMaxAbsDiff"] <= DIAGNOSTIC["replication_max_abs"],
                {"validDiff": rep["blendValidDiffTexels"], "maxAbsDiff": rep["blendMaxAbsDiff"],
                 "validCount": rep["blendValidCount"]})
            chk(sanity, f"replication_single_{pat}_{src}",
                rep["singleViewValidDiffTexels"] == 0 and
                rep["singleViewMaxAbsDiff"] <= DIAGNOSTIC["replication_max_abs"],
                {"validDiff": rep["singleViewValidDiffTexels"],
                 "maxAbsDiff": rep["singleViewMaxAbsDiff"],
                 "checked": rep["singleViewCheckedTexels"]})

    # --- GLB registry: load, verify geometry/material/PNG per variant --------
    canon_g = masks["canonical"]
    _, directed_probe = component_map_from_geometry(probe)
    directed_probe_set = set(directed_probe)

    def glb_path_of(info):
        return results / "glb" / Path(info["path"]).name

    def load_glb_variant(key, info):
        path = glb_path_of(info)
        if not path.is_file():
            raise FileNotFoundError(f"missing GLB for {key}: {path}")
        g = glb_geometry(path)
        g["path"] = path.as_posix()
        g["probeInfo"] = info
        return g

    glbs = {}  # (pattern, variant) -> decoded GLB dict
    variant_defs = []
    for pat in PATTERNS:
        variant_defs.append((pat, "idealPNG", probe["patterns"][pat]["idealPointGlb"]))
        variant_defs.append((pat, "texintPNG", probe["patterns"][pat]["idealTexintGlb"]))
        for src in SOURCES:
            variant_defs.append((pat, f"bestPNG_{src}",
                                 probe["patterns"][pat]["sources"][src]["bestGlb"]))
            variant_defs.append((pat, f"prodPNG_{src}",
                                 probe["patterns"][pat]["sources"][src]["prodGlb"]))
    winding_by_variant = {}
    for pat, vname, info in variant_defs:
        key = (pat, vname)
        g = load_glb_variant(f"{pat}/{vname}", info)
        glbs[key] = g
        weld, weld_count = weld_map(g["positions"])
        welded = weld[g["tris"]]
        directed = [tuple(int(v) for v in tri) for tri in welded]
        agree = sum(1 for d in directed if d in directed_probe_set) / max(1, len(directed))
        winding_by_variant[key] = agree
        doc, prim = g["doc"], g["primitive"]
        pbr = g["material"].get("pbrMetallicRoughness", {}) if g["material"] else {}
        mat_ok = (prim.get("material") == 0 and "baseColorTexture" in pbr and
                  pbr["baseColorTexture"].get("index") == 0)
        tex = g["png_img"]
        atlas_w, atlas_h = probe["atlas"]["width"], probe["atlas"]["height"]
        geo_equal = (np.array_equal(g["positions"], canon_g["positions"]) and
                     np.array_equal(g["tris"], canon_g["tris"]) and
                     np.array_equal(g["uvs"], canon_g["uvs"]))
        png_ok = [int(tex.shape[1]), int(tex.shape[0])] == [atlas_w, atlas_h]
        uv_ok = bool(g["uvs"].size and g["uvs"].min() >= 0.0 and g["uvs"].max() <= 1.0)
        chk(sanity, f"glb_{pat}_{vname}_geometry_material_png",
            bool(geo_equal and mat_ok and png_ok and uv_ok and
                 "TEXCOORD_0" in prim.get("attributes", {})),
            {"geometryEqualCanonical": bool(geo_equal), "materialOk": bool(mat_ok),
             "pngDimsOk": bool(png_ok), "uvInRange": uv_ok,
             "windingAgreement": agree, "weldedVertices": int(weld_count)})
        chk(sanity, f"glb_{pat}_{vname}_validate_ok",
            bool(info["validate"]["ok"]) and not info["validate"]["errors"],
            {"errors": info["validate"]["errors"], "bytes": info["bytes"]})

    # --- texel binaries --------------------------------------------------------
    atlas_w, atlas_h = probe["atlas"]["width"], probe["atlas"]["height"]
    ntex = atlas_w * atlas_h
    tex_dir = results / "glb" / "texbin"

    def texbin_rgb(name):
        return read_bin(tex_dir / name, np.float32, (ntex, 3)).astype(np.float64)

    def texbin_u8(name):
        return read_bin(tex_dir / name, np.uint8, (ntex,))

    texel_world = read_bin(tex_dir / "texel_world.f32", np.float32, (ntex, 3)).astype(np.float64)
    texel_covered = texbin_u8("texel_covered.u8") != 0
    texel_comp = read_bin(tex_dir / "texel_component.i8", np.int8, (ntex,)).astype(np.int64)
    texel_edge = texbin_u8("texel_edge.u8") != 0
    # Quantization prediction gate: ideal GLB PNG bytes vs predicted rounding.
    for pat in PATTERNS:
        ideal_lin = texbin_rgb(f"{pat}_ideal_point.f32")
        valid = texbin_u8(f"{pat}_ideal_point_valid.u8") != 0
        gutter = texbin_u8(f"{pat}_ideal_point_gutter.u8") != 0
        png = glbs[(pat, "idealPNG")]["png_img"].reshape(-1, 3).astype(np.int64)
        pred = predicted_png_byte(ideal_lin)
        mask = valid | gutter
        diff_ch = int(np.count_nonzero(png[mask] != pred[mask]))
        chk(sanity, f"quant_prediction_{pat}", diff_ch == 0,
            {"diffChannels": diff_ch, "checkedTexels": int(np.count_nonzero(mask))})

    # --- held-pixel variant sampling on frozen masks --------------------------
    views = masks["views"]
    # Continuous reference (linear and sRGB) per pattern per view.
    cont_lin, cont_srgb = {}, {}
    for pat in PATTERNS:
        cont_lin[pat], cont_srgb[pat] = [], []
        for v in views:
            lin = field_rgb_np(v["hit"]["world"], v["comp"], pat, params)
            cont_lin[pat].append(lin)
            cont_srgb[pat].append(linear_to_srgb_np(lin))

    def float_atlas_srgb(lin_flat):
        img = np.clip(lin_flat.reshape(atlas_h, atlas_w, 3), 0.0, 1.0)
        return linear_to_srgb_np(img)

    sampled = {}  # (pat, variant) -> list per view (h,w,3) sRGB float
    holes = {}    # (pat, variant) -> interior hole count
    for pat in PATTERNS:
        def add_variant(vname, per_view_imgs):
            sampled[(pat, vname)] = []
            holes[(pat, vname)] = 0
            for vi, v in enumerate(views):
                s, hole = sample_png_bilinear(per_view_imgs[vi], v["uv"][..., 0], v["uv"][..., 1])
                sampled[(pat, vname)].append(s)
                holes[(pat, vname)] += int(np.count_nonzero(hole & v["interior"]))

        png_imgs = {}
        for vname in ("idealPNG", "texintPNG", "bestPNG_point", "bestPNG_int",
                      "prodPNG_point", "prodPNG_int"):
            png_imgs[vname] = glbs[(pat, vname)]["png_img"].astype(np.float64) / 255.0
        float_defs = {
            "idealF": float_atlas_srgb(texbin_rgb(f"{pat}_ideal_point.f32")),
            "texintF": float_atlas_srgb(texbin_rgb(f"{pat}_ideal_texint.f32")),
            "bestF_point": float_atlas_srgb(texbin_rgb(f"{pat}_point_best.f32")),
            "bestF_int": float_atlas_srgb(texbin_rgb(f"{pat}_int_best.f32")),
            "l0bestF_point": float_atlas_srgb(texbin_rgb(f"{pat}_point_l0best.f32")),
            "l0bestF_int": float_atlas_srgb(texbin_rgb(f"{pat}_int_l0best.f32")),
            "prodF_point": float_atlas_srgb(texbin_rgb(f"{pat}_point_prod.f32")),
            "prodF_int": float_atlas_srgb(texbin_rgb(f"{pat}_int_prod.f32")),
            "replblendF_point": float_atlas_srgb(texbin_rgb(f"{pat}_point_replblend.f32")),
        }
        for vname, img in png_imgs.items():
            add_variant(vname, [img] * len(views))
        for vname, img in float_defs.items():
            add_variant(vname, [img] * len(views))
        sampled[(pat, "cont")] = cont_srgb[pat]
        holes[(pat, "cont")] = 0

    # --- per-variant held metrics, transfers, chains ---------------------------
    pattern_results = {}
    for pat in PATTERNS:
        vnames = [k[1] for k in sampled if k[0] == pat]
        vmetrics = {}
        for vname in vnames:
            entry = {"holesInterior": holes[(pat, vname)]}
            for mask_name in ("interior", "all", "band"):
                per_view = []
                for vi, v in enumerate(views):
                    m = v["both"] if mask_name == "all" else v[mask_name]
                    per_view.append(mask_metrics(sampled[(pat, vname)][vi],
                                                 cont_srgb[pat][vi], m))
                entry[mask_name] = pool_metrics(per_view)
            vmetrics[vname] = entry
        # Sine transfer / fine contrast+gradient per variant (linear space).
        transfers = {}
        for vname in vnames:
            if vname == "cont":
                continue
            regs, contrasts, grads = {}, [], []
            for vi, v in enumerate(views):
                pass
            # pooled interior arrays
            s_lin_list, t_lin_list, w_list, m_list = [], [], [], []
            grad = None
            for vi, v in enumerate(views):
                s_lin = srgb_to_linear_np(np.clip(sampled[(pat, vname)][vi], 0.0, 1.0))
                s_lin_list.append(s_lin)
                t_lin_list.append(cont_lin[pat][vi])
                w_list.append(v["hit"]["world"])
                m_list.append(v["interior"])
                g = gradient_energy_ratios(s_lin, cont_lin[pat][vi],
                                           v["interior"], v["comp"])
                grad = g if grad is None else {
                    "perChannel": [grad["perChannel"][c] + g["perChannel"][c] for c in range(3)],
                    "pairs": grad["pairs"] + g["pairs"]}
            # pooled regression needs concatenated samples: loop channels with
            # per-view lstsq accumulation via normal equations on the fly.
            chan_res = []
            for c in range(3):
                # accumulate basis Gram matrix and rhs over views
                G = np.zeros((3, 3))
                rhs = np.zeros(3)
                s_all, t_all = [], []
                for vi, v in enumerate(views):
                    mask = v["interior"]
                    xw = v["hit"]["world"][..., 0][mask]
                    yw = v["hit"]["world"][..., 1][mask]
                    theta = 2.0 * np.pi * (params["sineFx"][c] * xw +
                                           params["sineFy"][c] * yw)
                    basis = np.stack([np.sin(theta), np.cos(theta),
                                      np.ones_like(theta)], axis=1)
                    vals = s_lin_list[vi][..., c][mask]
                    G += basis.T @ basis
                    rhs += basis.T @ vals
                    s_all.append(vals)
                    t_all.append(t_lin_list[vi][..., c][mask])
                coef = np.linalg.solve(G, rhs)
                amp = float(np.hypot(coef[0], coef[1]))
                phase = float(np.arctan2(coef[1], coef[0]))
                s_cat = np.concatenate(s_all)
                t_cat = np.concatenate(t_all)
                chan_res.append({
                    "ampRatio": amp / float(params["sineAmp"]),
                    "phaseErr": float(wrap_angle(phase - params["sinePhase"][c])),
                    "contrastRatio": float(np.std(s_cat) / np.std(t_cat))
                    if np.std(t_cat) > 0 else 0.0,
                })
            transfers[vname] = {"channels": chan_res,
                                "gradientPairs": grad["pairs"] if grad else 0}
        pattern_results[pat] = {"variants": vmetrics, "transfers": transfers}

    # Matched stage chains (point branch, float; luminance sRGB interior).
    chains = {}
    for pat in PATTERNS:
        def lum_cat(vname):
            parts = []
            for vi, v in enumerate(views):
                parts.append(lum_of(sampled[(pat, vname)][vi])[v["interior"]])
            return np.concatenate(parts)

        c0 = lum_cat("cont")
        c1 = lum_cat("idealF")
        c2 = lum_cat("bestF_point")
        c3 = lum_cat("prodF_point")
        incs = [c1 - c0, c2 - c1, c3 - c2]
        mses = [float(np.mean(i * i)) for i in incs]
        cov = [[float(np.mean(incs[i] * incs[j])) for j in range(3)] for i in range(3)]
        total_mse = float(np.mean((c3 - c0) ** 2))
        reconstructed = sum(mses) + 2.0 * (cov[0][1] + cov[0][2] + cov[1][2])
        identity_resid = abs(total_mse - reconstructed)
        order = np.argsort(mses)[::-1]
        top_ratio = mses[order[0]] / mses[order[1]] if mses[order[1]] > 0 else float("inf")
        names = ["representation", "source", "blend"]
        def lum_mse_diff(a, b):
            da, db = lum_cat(a), lum_cat(b)
            return float(np.mean((da - db) ** 2))

        chains[pat] = {
            "incrementMse": {names[i]: mses[i] for i in range(3)},
            "covariance": cov,
            "totalMseProdFloat": total_mse,
            "identityResidual": float(identity_resid),
            "dominant": names[int(order[0])],
            "dominantOverSecond": float(top_ratio),
            "quantMseIdeal": lum_mse_diff("idealPNG", "idealF"),
            "quantMseBestPoint": lum_mse_diff("bestPNG_point", "bestF_point"),
            "quantMseProdPoint": lum_mse_diff("prodPNG_point", "prodF_point"),
            "texintMse": lum_mse_diff("texintF", "idealF"),
            "intSourceMseProd": lum_mse_diff("prodF_int", "prodF_point"),
            "intSourceMseBest": lum_mse_diff("bestF_int", "bestF_point"),
            "count": int(c0.size),
        }
        chk(sanity, f"chain_identity_{pat}",
            identity_resid <= 1e-12 + 1e-9 * max(1.0, total_mse),
            {"residual": float(identity_resid), "totalMse": total_mse})
        pattern_results[pat]["chain"] = chains[pat]
    # Continuous-reference sine self-check.
    self_ok = True
    self_detail = {}
    for c in range(3):
        # cont sampled equals truth by construction; regression must recover 1.
        s_lin = cont_lin["sine"]
        # Pooled Gram accumulation identical to the transfers loop:
        G = np.zeros((3, 3)); rhs = np.zeros(3)
        for vi, v in enumerate(views):
            mask = v["interior"]
            xw = v["hit"]["world"][..., 0][mask]; yw = v["hit"]["world"][..., 1][mask]
            theta = 2.0 * np.pi * (params["sineFx"][c] * xw + params["sineFy"][c] * yw)
            basis = np.stack([np.sin(theta), np.cos(theta), np.ones_like(theta)], axis=1)
            vals = s_lin[vi][..., c][mask]
            G += basis.T @ basis; rhs += basis.T @ vals
        coef = np.linalg.solve(G, rhs)
        ratio = float(np.hypot(coef[0], coef[1]) / params["sineAmp"])
        self_detail[f"ch{c}"] = ratio
        self_ok = self_ok and abs(ratio - 1.0) <= 0.01
    chk(sanity, "cont_sine_amplitude_sane", self_ok, self_detail)

    # --- texel-level stage analysis -------------------------------------------
    texel_results = {}
    for pat in PATTERNS:
        analytic = field_rgb_np(texel_world, texel_comp, pat, params)
        ideal = texbin_rgb(f"{pat}_ideal_point.f32")
        texint = texbin_rgb(f"{pat}_ideal_texint.f32")
        ideal_valid = texbin_u8(f"{pat}_ideal_point_valid.u8") != 0
        # ideal vs analytic over covered texels (float identity by construction)
        ideal_diff = float(np.max(np.abs(ideal[texel_covered] - analytic[texel_covered]))) \
            if np.any(texel_covered) else 0.0
        # dequantized ideal PNG texels
        png = glbs[(pat, "idealPNG")]["png_img"].reshape(-1, 3).astype(np.float64) / 255.0
        ideal_png_lin = srgb_to_linear_np(png)
        entry = {
            "coveredTexels": int(np.count_nonzero(texel_covered)),
            "edgeTexels": int(np.count_nonzero(texel_covered & texel_edge)),
            "idealVsAnalyticMaxAbs": ideal_diff,
            "variants": {},
            "pyramid": {},
            "blendMatched": {},
            "coverage": {},
        }
        variant_bins = {
            "idealF": (ideal, texel_covered),
            "idealPNG": (ideal_png_lin, texel_covered),
            "texintF": (texint, texel_covered),
        }
        for src in SOURCES:
            variant_bins[f"prod_{src}"] = (
                texbin_rgb(f"{pat}_{src}_prod.f32"),
                texbin_u8(f"{pat}_{src}_prod_valid.u8") != 0)
            variant_bins[f"best_{src}"] = (
                texbin_rgb(f"{pat}_{src}_best.f32"),
                texbin_u8(f"{pat}_{src}_best_valid.u8") != 0)
            variant_bins[f"l0best_{src}"] = (
                texbin_rgb(f"{pat}_{src}_l0best.f32"),
                texbin_u8(f"{pat}_{src}_l0best_valid.u8") != 0)
            variant_bins[f"replblend_{src}"] = (
                texbin_rgb(f"{pat}_{src}_replblend.f32"),
                texbin_u8(f"{pat}_{src}_replblend_valid.u8") != 0)
            prod_valid = variant_bins[f"prod_{src}"][1]
            entry["coverage"][src] = {
                "prodValidTexels": int(np.count_nonzero(prod_valid)),
                "coveredNoViewTexels": int(np.count_nonzero(texel_covered & ~prod_valid)),
                "coverageOfCovered": float(np.count_nonzero(texel_covered & prod_valid) /
                                           max(1, np.count_nonzero(texel_covered))),
            }
        for vname, (arr, valid) in variant_bins.items():
            entry["variants"][vname] = texel_metrics(arr, analytic, texel_covered & valid)
        # Stratified prod_point / best_point residuals.
        for vname in ("prod_point", "best_point"):
            arr, valid = variant_bins[vname]
            base_mask = texel_covered & valid
            strat = {}
            for c in range(3):
                strat[f"comp{c}"] = texel_metrics(arr, analytic, base_mask & (texel_comp == c))
            strat["edge"] = texel_metrics(arr, analytic, base_mask & texel_edge)
            strat["interior"] = texel_metrics(arr, analytic, base_mask & ~texel_edge)
            entry["variants"][vname]["stratified"] = strat
        # Footprint bins for prod_point (best-candidate footprint map).
        fp_point = read_bin(tex_dir / f"{pat}_point_footprint_best.f32",
                            np.float32, (ntex,)).astype(np.float64)
        lvl_point = read_bin(tex_dir / f"{pat}_point_level_best.u8",
                             np.uint8, (ntex,)).astype(np.int64)
        prod_pt, prod_pt_valid = variant_bins["prod_point"]
        best_pt, best_pt_valid = variant_bins["best_point"]
        bins = {"lt0.5": (fp_point < 0.5), "0.5-1": (fp_point >= 0.5) & (fp_point < 1.0),
                "1-2": (fp_point >= 1.0) & (fp_point < 2.0), "gt2": (fp_point >= 2.0)}
        entry["footprintBinsProdPoint"] = {
            bname: texel_metrics(prod_pt, analytic, texel_covered & prod_pt_valid & bm)
            for bname, bm in bins.items()}
        entry["levelBinsProdPoint"] = {
            "level0": texel_metrics(prod_pt, analytic,
                                    texel_covered & prod_pt_valid & (lvl_point == 0)),
            "levelGe1": texel_metrics(prod_pt, analytic,
                                      texel_covered & prod_pt_valid & (lvl_point >= 1)),
        }
        # Pyramid isolation (point): chosen-level best vs level-0 best, matched.
        l0_pt, l0_pt_valid = variant_bins["l0best_point"]
        both_valid = texel_covered & best_pt_valid & l0_pt_valid
        if np.any(both_valid):
            d_chosen = best_pt[both_valid] - analytic[both_valid]
            d_l0 = l0_pt[both_valid] - analytic[both_valid]
            d_diff = best_pt[both_valid] - l0_pt[both_valid]
            entry["pyramid"]["point"] = {
                "matchedTexels": int(np.count_nonzero(both_valid)),
                "mseChosenVsAnalytic": float(np.mean(d_chosen ** 2)),
                "mseL0VsAnalytic": float(np.mean(d_l0 ** 2)),
                "mseChosenVsL0": float(np.mean(d_diff ** 2)),
                "levelGe1Fraction": float(np.mean(lvl_point[both_valid] >= 1)),
            }
        # Blend matched triple (point): prod vs best vs replblend.
        repl_pt, repl_pt_valid = variant_bins["replblend_point"]
        matched = texel_covered & prod_pt_valid & best_pt_valid & repl_pt_valid
        if np.any(matched):
            entry["blendMatched"]["point"] = {
                "matchedTexels": int(np.count_nonzero(matched)),
                "prod": texel_metrics(prod_pt, analytic, matched),
                "best": texel_metrics(best_pt, analytic, matched),
                "replblend": texel_metrics(repl_pt, analytic, matched),
            }
        # Sine texel transfer per variant (linear texels, covered+valid).
        if pat == "sine":
            tx = {}
            for vname, (arr, valid) in variant_bins.items():
                mask = texel_covered & valid
                if np.count_nonzero(mask) < 100:
                    continue
                chans = []
                for c in range(3):
                    theta = 2.0 * np.pi * (params["sineFx"][c] * texel_world[mask, 0] +
                                           params["sineFy"][c] * texel_world[mask, 1])
                    basis = np.stack([np.sin(theta), np.cos(theta),
                                      np.ones_like(theta)], axis=1)
                    coef, *_ = np.linalg.lstsq(basis, arr[mask, c], rcond=None)
                    amp = float(np.hypot(coef[0], coef[1]))
                    chans.append({"ampRatio": amp / float(params["sineAmp"]),
                                  "phaseErr": float(wrap_angle(
                                      np.arctan2(coef[1], coef[0]) -
                                      params["sinePhase"][c]))})
                tx[vname] = chans
            entry["sineTexelTransfer"] = tx
        texel_results[pat] = entry
    chk(sanity, "texel_ideal_matches_analytic",
        all(texel_results[p]["idealVsAnalyticMaxAbs"] <= 1e-6 for p in PATTERNS),
        {p: texel_results[p]["idealVsAnalyticMaxAbs"] for p in PATTERNS})

    # --- diagnostic hypothesis checks -----------------------------------------
    def min_amp(pat, vname):
        return min(ch["ampRatio"] for ch in pattern_results[pat]["transfers"][vname]["channels"])

    def contrast_lum(pat, vname):
        return float(np.mean([ch["contrastRatio"] for ch in
                              pattern_results[pat]["transfers"][vname]["channels"]]))

    for pat in PATTERNS:
        total_mse = pattern_results[pat]["variants"]["prodPNG_point"]["interior"]["mse"]
        quant = max(chains[pat]["quantMseIdeal"], chains[pat]["quantMseProdPoint"])
        chk(diagnostic, f"quant_negligible_{pat}",
            total_mse <= 0 or quant <= DIAGNOSTIC["quant_mse_fraction_max"] * total_mse,
            {"quantMse": quant, "totalMse": total_mse,
             "fraction": (quant / total_mse if total_mse > 0 else 0.0)})
        chk(diagnostic, f"dominant_decidable_{pat}",
            chains[pat]["dominantOverSecond"] >= DIAGNOSTIC["dominant_over_second_min"],
            {"dominant": chains[pat]["dominant"],
             "overSecond": chains[pat]["dominantOverSecond"],
             "increments": chains[pat]["incrementMse"]})
        pyr = texel_results[pat].get("pyramid", {}).get("point", {})
        if pyr:
            frac = (pyr["mseChosenVsL0"] / pyr["mseL0VsAnalytic"]
                    if pyr["mseL0VsAnalytic"] > 0 else 0.0)
            chk(diagnostic, f"pyramid_negligible_{pat}",
                frac <= DIAGNOSTIC["pyramid_mse_fraction_max"] and
                pyr["levelGe1Fraction"] <= DIAGNOSTIC["pyramid_level1_fraction_max"],
                {"mseFraction": frac, "levelGe1Fraction": pyr["levelGe1Fraction"],
                 "matched": pyr["matchedTexels"]})
        bm = texel_results[pat].get("blendMatched", {}).get("point", {})
        if bm:
            ratio = (bm["prod"]["mseRgbLin"] / bm["best"]["mseRgbLin"]
                     if bm["best"]["mseRgbLin"] > 0 else 0.0)
            chk(diagnostic, f"blend_texel_effect_{pat}",
                ratio <= DIAGNOSTIC["blend_texel_mse_ratio_max"],
                {"prodOverBestMseRatio": ratio,
                 "prodMse": bm["prod"]["mseRgbLin"], "bestMse": bm["best"]["mseRgbLin"]})
        gap = (pattern_results[pat]["variants"]["idealPNG"]["interior"]["psnr"] -
               pattern_results[pat]["variants"]["prodPNG_point"]["interior"]["psnr"])
        key = "fine_prod_vs_ideal_gap_min_db" if pat == "fine" else \
            "sine_prod_vs_ideal_gap_min_db"
        chk(diagnostic, f"prod_below_ideal_gap_{pat}", gap >= DIAGNOSTIC[key],
            {"gapDb": gap})
    # Sine-specific hypotheses.
    chk(diagnostic, "sine_ideal_representation_ok",
        min_amp("sine", "idealF") >= DIAGNOSTIC["sine_ideal_amp_min"] and
        pattern_results["sine"]["variants"]["idealF"]["interior"]["psnr"] >=
        DIAGNOSTIC["sine_ideal_psnr_min_db"],
        {"minAmpRatio": min_amp("sine", "idealF"),
         "idealFPsnr": pattern_results["sine"]["variants"]["idealF"]["interior"]["psnr"]})
    chk(diagnostic, "sine_source_attenuates",
        min_amp("sine", "bestF_point") <=
        min_amp("sine", "idealF") - DIAGNOSTIC["sine_source_amp_drop_min"],
        {"idealMinAmp": min_amp("sine", "idealF"),
         "bestMinAmp": min_amp("sine", "bestF_point")})
    chk(diagnostic, "texint_sine_negligible",
        min_amp("sine", "texintF") >=
        min_amp("sine", "idealF") - DIAGNOSTIC["texint_sine_amp_drop_max"],
        {"idealMinAmp": min_amp("sine", "idealF"),
         "texintMinAmp": min_amp("sine", "texintF")})
    chk(diagnostic, "int_sine_no_gain",
        min_amp("sine", "prodF_int") <=
        min_amp("sine", "prodF_point") + DIAGNOSTIC["int_sine_amp_gain_max"],
        {"pointMinAmp": min_amp("sine", "prodF_point"),
         "intMinAmp": min_amp("sine", "prodF_int")})
    # Fine-specific hypotheses.
    chk(diagnostic, "fine_source_dominates_repr",
        chains["fine"]["incrementMse"]["source"] >=
        DIAGNOSTIC["fine_source_over_repr_min"] *
        chains["fine"]["incrementMse"]["representation"],
        {"increments": chains["fine"]["incrementMse"]})
    chk(diagnostic, "int_fine_contrast_attenuates",
        contrast_lum("fine", "prodPNG_int") <=
        contrast_lum("fine", "prodPNG_point") - DIAGNOSTIC["int_fine_contrast_drop_min"],
        {"pointContrast": contrast_lum("fine", "prodPNG_point"),
         "intContrast": contrast_lum("fine", "prodPNG_int")})

    # --- W72 absolute gates (prod point branch; seam vacuous-aware) -------------
    abs_checks = {}

    def acheck(label, ok, detail, seam_samples=None):
        if seam_samples is not None and seam_samples == 0:
            abs_checks[label] = {"ok": None, "status": "vacuous", "detail": detail}
        else:
            abs_checks[label] = {"ok": bool(ok),
                                 "status": "pass" if ok else "fail", "detail": detail}

    ssim_by_pattern = {}
    for pat in PATTERNS:
        lum_s, lum_t = [], []
        for vi, v in enumerate(views):
            lum_s.append(lum_of(sampled[(pat, "prodPNG_point")][vi])[v["interior"]])
            lum_t.append(lum_of(cont_srgb[pat][vi])[v["interior"]])
        ssim_by_pattern[pat] = pooled_global_ssim(lum_s, lum_t)
    for pat in PATTERNS:
        mm = probe["patterns"][pat]["sources"]["point"]["metrics"]
        ext = pattern_results[pat]["variants"]["prodPNG_point"]
        acheck(f"w72_{pat}_coverage",
               mm["coverageOfTriangleTexels"] >= W72_ABSOLUTE["coverage_of_triangle_texels_min"],
               mm["coverageOfTriangleTexels"])
        acheck(f"w72_{pat}_leakage_zero",
               mm["leakedTexels"] <= W72_ABSOLUTE["leaked_texels_max"], mm["leakedTexels"])
        acheck(f"w72_{pat}_sharpness",
               mm["sharpnessRatio"] >= W72_ABSOLUTE["sharpness_min"], mm["sharpnessRatio"])
        if mm["seamSamples"] == 0:
            acheck(f"w72_{pat}_seam", False,
                   {"seamErrorMean": mm["seamErrorMean"], "seamSamples": mm["seamSamples"],
                    "note": "vacuous: zero seam pairs in this atlas"},
                   seam_samples=mm["seamSamples"])
        else:
            acheck(f"w72_{pat}_seam",
                   mm["seamErrorMean"] <= W72_ABSOLUTE["seam_mean_max"],
                   {"seamErrorMean": mm["seamErrorMean"], "seamSamples": mm["seamSamples"]})
        acheck(f"w72_{pat}_distortion",
               max(mm["distortionMax"], probe["atlas"]["maxDistortion"]) <=
               W72_ABSOLUTE["distortion_max"],
               {"metrics": mm["distortionMax"], "atlas": probe["atlas"]["maxDistortion"]})
        acheck(f"w72_{pat}_psnr",
               ext["interior"]["psnr"] >= W72_ABSOLUTE["heldout_psnr_min_db"],
               ext["interior"]["psnr"])
        acheck(f"w72_{pat}_ssim",
               ssim_by_pattern[pat] >= W72_ABSOLUTE["heldout_ssim_min"],
               ssim_by_pattern[pat])
        acheck(f"w72_{pat}_mae",
               ext["interior"]["mae"] <= W72_ABSOLUTE["heldout_mae_max"],
               ext["interior"]["mae"])
        acheck(f"w72_{pat}_holes_zero",
               ext["holesInterior"] <= W72_ABSOLUTE["heldout_holes_max"],
               ext["holesInterior"])
        acheck(f"w72_{pat}_winding",
               winding_by_variant[(pat, "prodPNG_point")] >=
               W72_ABSOLUTE["winding_agreement_min"],
               winding_by_variant[(pat, "prodPNG_point")])
    pattern_results["sine"]["ssimProdPoint"] = ssim_by_pattern["sine"]
    pattern_results["fine"]["ssimProdPoint"] = ssim_by_pattern["fine"]

    def count_checks(store):
        total = len(store)
        passed = sum(1 for c in store.values() if c["ok"] is True)
        vacuous = [k for k, c in store.items() if c["status"] == "vacuous"]
        return {"pass": passed, "total": total,
                "assessable": total - len(vacuous), "vacuous": vacuous}

    sanity_ok = all(c["ok"] for c in sanity.values())
    diagnostic_ok = all(c["ok"] for c in diagnostic.values())
    abs_assessable = [c for c in abs_checks.values() if c["status"] != "vacuous"]
    abs_ok = all(c["ok"] for c in abs_assessable)
    summary = {
        "config": probe_config,
        "verdictSanity": "PASS" if sanity_ok else "FAIL",
        "verdictDiagnostic": "PASS" if (sanity_ok and diagnostic_ok) else "FAIL",
        "verdictW72Absolute": "PASS" if abs_ok else "FAIL",
        "counts": {"sanity": count_checks(sanity),
                   "diagnostic": count_checks(diagnostic),
                   "w72Absolute": count_checks(abs_checks)},
        "sanityChecks": sanity,
        "diagnosticChecks": diagnostic,
        "w72AbsoluteChecks": abs_checks,
        "masks": {"hash": masks["hash"], "counts": masks["counts"],
                  "frozenHash": frozen_masks.get("hash")},
        "nyquist": nyq,
        "depthDiag": probe["depthDiag"],
        "patterns": pattern_results,
        "texel": texel_results,
        "chains": chains,
        "replication": {pat: {src: probe["patterns"][pat]["sources"][src]["replication"]
                              for src in SOURCES} for pat in PATTERNS},
        "seamEffect": {pat: {src: probe["patterns"][pat]["sources"][src]["seamEffect"]
                             for src in SOURCES} for pat in PATTERNS},
        "bakeStats": {pat: {src: {"prod": probe["patterns"][pat]["sources"][src]["prodBakeStats"],
                                  "noSeam": probe["patterns"][pat]["sources"][src]["noSeamBakeStats"]}
                            for src in SOURCES} for pat in PATTERNS},
        "metrics": {pat: {src: probe["patterns"][pat]["sources"][src]["metrics"]
                          for src in SOURCES} for pat in PATTERNS},
        "glb": {f"{pat}/{vname}": {"sha256": glbs[(pat, vname)]["sha256"],
                                   "bytes": len(glbs[(pat, vname)]["bytes"]),
                                   "pngSha256": glbs[(pat, vname)]["png_sha256"],
                                   "path": glbs[(pat, vname)]["path"]}
                for pat, vname, _info in variant_defs},
        "externalSeconds": round(time.time() - t0, 3),
    }
    out_path = results / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8", newline="\n")
    print(f"[external] sanity={summary['verdictSanity']} diagnostic={summary['verdictDiagnostic']} "
          f"w72={summary['verdictW72Absolute']} seconds={summary['externalSeconds']}", flush=True)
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

    if stage == "build-probe-raw":
        # Pre-freeze geometry tooling only: no preregistration, no stage
        # receipt, no bake/scoring. Used to build the binary that produces
        # the canonical GLB whose matched masks are then frozen.
        entry = build_probe(root, results, tmp_root / "raw", build_dir_name="build-probe-raw")
        print(f"[build-probe-raw] rc={entry['rc']} seconds={entry['seconds']}")
        return 0 if entry["rc"] == 0 else 2

    if stage == "preflight":
        refuse_if_done(root, results, stage)
        t0 = time.time()
        problems, details = preflight(root, results, args.probe_config)
        el = round(time.time() - t0, 3)
        if problems:
            print("PREFLIGHT-FAIL " + ",".join(sorted(set(problems))), flush=True)
            print(json.dumps({"problems": sorted(set(problems)), **details}, indent=1,
                             sort_keys=True))
            details["problems"] = sorted(set(problems))
            append_stage(root, results, stage, [], extra={"preflight": details,
                                                          "passed": False, "seconds": el})
            return 2
        print(f"PREFLIGHT-PASS checked={details.get('checkedFiles')} "
              f"expected={details.get('expectedFiles')} masks={details.get('maskHash')}")
        append_stage(root, results, stage, [], extra={"preflight": details,
                                                      "passed": True, "seconds": el})
        return 0

    require_stage(root, results, "preflight")
    pre = [r for r in read_stages(root, results) if r["stage"] == "preflight"][-1]
    if not pre["extra"].get("passed"):
        print("ABORT preflight failed; fail closed (zero launches)")
        return 2
    refuse_if_done(root, results, stage)
    launches = []

    if stage == "build-probe":
        launches.append(build_probe(root, results, tmp_root / "build"))
        ok = all(x["rc"] == 0 for x in launches)
        append_stage(root, results, stage, launches, extra={"passed": ok})
        return 0 if ok else 2

    require_stage(root, results, "build-probe")

    if stage == "run-probe":
        exe = root / "build-probe" / "w77_probe.exe"
        run_dir = results / "probe-run"
        run_dir.mkdir(parents=True, exist_ok=True)
        glb_dir = results / "glb"
        glb_dir.mkdir(parents=True, exist_ok=True)
        e = run_launch(root, results, "probe:w77",
                       [str(exe), "--config", args.probe_config,
                        "--outdir", glb_dir.as_posix()],
                       cwd=run_dir, tmp_root=run_dir / "tmp",
                       save_stdout=run_dir / "stdout.txt")
        launches.append(e)
        out_file = run_dir / "stdout.txt"
        first = ""
        if out_file.is_file():
            lines = out_file.read_text(encoding="utf-8", newline="").splitlines()
            first = lines[0] if lines else ""
        (results / "probe.json").write_text(first + "\n", encoding="utf-8", newline="\n")
        ok = all(x["rc"] == 0 for x in launches)
        append_stage(root, results, stage, launches, extra={"passed": ok})
        return 0 if ok else 2

    require_stage(root, results, "run-probe")

    if stage == "external":
        t0 = time.time()
        try:
            rc, summary = external_stage(root, results, args.probe_config)
        except Exception as exc:
            print(f"ABORT external raised {exc!r}")
            raise
        el = time.time() - t0
        entry = {"label": "external:glb-decode-render", "argv": ["<internal>"],
                 "rc": rc, "seconds": round(el, 3)}
        launches.append(entry)
        ok = rc == 0
        append_stage(root, results, stage, launches,
                     extra={"passed": ok,
                            "verdictSanity": summary.get("verdictSanity") if summary else None,
                            "verdictDiagnostic": summary.get("verdictDiagnostic")
                            if summary else None,
                            "verdictW72Absolute": summary.get("verdictW72Absolute")
                            if summary else None})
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
                     extra={"passed": True, "verdictDiagnostic": summary["verdictDiagnostic"],
                            "verdictW72Absolute": summary["verdictW72Absolute"]})
        entries = []
        for path in sorted(results.rglob("*")):
            if path.is_file() and path.name != "SHA256SUMS":
                entries.append((path.relative_to(results).as_posix(), sha256_file(path)))
        sums = "".join(f"{h}  {rel}\n" for rel, h in entries)
        (results / "SHA256SUMS").write_bytes(sums.encode("utf-8"))
        verified = sum(1 for rel, h in entries if sha256_file(results / rel) == h)
        print(f"[finalize] SHA256SUMS entries={len(entries)} verified={verified} "
              f"diagnostic={summary['verdictDiagnostic']} w72={summary['verdictW72Absolute']}")
        return 0

    print(f"ABORT unknown stage {stage}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
