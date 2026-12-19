#!/usr/bin/env python3
"""W81 evaluator (evaluation only): fail-closed staged paired source-kernel
experiment. The same probe is built three times (production bilinear
bake.cpp; the hash-verified unchanged W79 relative-depth guard overlay from
tools/w79_gen_overlay.py as control; and the W81 plane-consistency overlay
from tools/w81_gen_overlay.py as the single candidate) and run on identical
inputs; `external` compares all three on frozen matched masks with decoded
GLBs, per-kernel source/final MSE, amplitude/contrast transfer, pre-clip
overshoot, seams, leakage, holes and coverage, plus the retained W72
absolute gates reported per kernel. The W81 candidate verdict hinges on the
PLANE kernel passing the W80 diagnostic gates (per-view/component/band
strata, sine attribution, overshoot, timing) plus the W81 plane gates
(near-pair crossing cleanliness, steep-slope acceptance, same-surface
ringing isolation); the W79 guard is reported as a control, not gated.
Harness precision is fixed relative to W77: texel worlds are float64 and the
PNG byte oracle replicates the production float32 linearToSrgb rounding
exactly (with scalar/Decimal independent controls and a one-byte mutation
proof).

Stages, each refusing to rerun (single prospective run):
  preflight | build-probe | run-probe | run-timing | external | finalize

`build-probe-raw` is pre-freeze tooling only (bilinear probe, geometry-only
canonical GLB for freezing matched-mask hashes; see w81_freeze.py).

Usage:
  python tools/w81_evaluate.py --root D:/ARCMesh/W81-... --stage preflight
Exit: 0 stage completed, 2 abort (preflight mismatch / failure / rerun).
"""
import argparse
import hashlib
import json
import math
import os
import struct
import subprocess
import sys
import time
import zlib
from decimal import Decimal, ROUND_FLOOR, getcontext
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent

W81_TOOLS = ["tools/w81_probe.cpp", "tools/w81_evaluate.py", "tools/w81_freeze.py",
             "tools/w81_gen_overlay.py", "tools/w79_gen_overlay.py"]
PREREG = "Docs/07_validation/w81_preregistration.md"
KERNELS = ("bil", "guard", "plane")
KERNEL_NAMES = {"bil": "bilinear-prod",
                "guard": "guarded-catmullrom-overlay",
                "plane": "planeguarded-catmullrom-overlay"}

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
CL_LIBS = "windowscodecs.lib ole32.lib bcrypt.lib psapi.lib"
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
# for the rationale and dev-rehearsal margins of each). Kernel-attribution
# gates compare the Catmull-Rom overlay (cr) against production bilinear
# (bil) on identical inputs; nonregression gates bound CR losses per pattern.
DIAGNOSTIC = {
    "field_formula_max_abs": 1e-6,
    "prod_depth_max_rel_max": 1e-5,
    "replication_max_abs": 1e-6,
    "sine_nyquist_factor": 0.75,
    "quant_mse_fraction_max": 0.01,
    "quant_mse_abs_max": 1e-6,
    "sine_ideal_amp_min": 0.95,
    "sine_ideal_psnr_min_db": 40.0,
    "sine_guard_amp_gain_min": 0.02,
    "sine_guard_amp_floor_min": 0.93,
    "sine_guard_psnr_gain_min_db": 1.0,
    "sine_guard_l0_mse_ratio_max": 0.60,
    "guard_margin_relative": 0.02,
    # W81 plane candidate (identical bound values repointed at the plane
    # kernel; the W79 guard is a reported control only).
    "sine_plane_amp_gain_min": 0.02,
    "sine_plane_amp_floor_min": 0.93,
    "sine_plane_psnr_gain_min_db": 1.0,
    "sine_plane_l0_mse_ratio_max": 0.60,
    # Fixed plane tolerance: 2^-12 = 4096 float32 rounding units (derivation
    # in tools/w81_gen_overlay.py / preregistration; NOT a fixture distance).
    "plane_tol_rel": 1.0 / 4096.0,
    "plane_min_sin_triangle": 1e-3,
    "plane_min_ray_cos": 0.02,
    # Useful-acceptance floors for the plane kernel (no all-bilinear pass):
    # pooled acceptance and steep-plane acceptance, per pattern/source.
    "plane_pooled_accept_min": 0.05,
    "plane_steep_accept_min": 0.50,
    "nonreg_psnr_loss_max_db": 0.50,
    "nonreg_psnr_abs_mse_max": 2e-5,
    "nonreg_psnr_perfect_min_db": 40.0,
    "nonreg_band_psnr_loss_max_db": 0.50,
    "nonreg_mae_factor": 1.25,
    "nonreg_mae_abs_max": 0.002,
    "nonreg_seam_abs_max": 0.02,
    "fine_cr_contrast_drop_max": 0.05,
    "edge_cr_edgepsnr_loss_max_db": 0.50,
    "overshoot_outside01_fraction_max": 0.05,
    "overshoot_max_outside01_max": 0.30,
    "overshoot_max_neigh_max": 0.30,
    # W80 per-stratum gates (identical bounds to the pooled W79 gates,
    # applied independently per view/component/zone; see preregistration).
    "strata_band_psnr_loss_max_db": 0.50,
    "strata_interior_psnr_loss_max_db": 0.50,
    "strata_mae_factor": 1.25,
    "strata_mae_abs_max": 0.002,
    # Accepted-tap surface crossing outside the near-coplanar pair.
    "cross_accepted_fraction_max_other": 0.02,
    # W81 plane: the near pair is NOT exempt -- a ~1% step is ~40x the plane
    # tolerance, so accepted taps on components 4/5 must also be clean.
    "cross_accepted_fraction_max_plane": 0.02,
    # Same-surface ringing isolation (edge pattern, edge-band interior pixels
    # on the continuous main / steep-plane components): minimum pooled
    # subset size per component (fixture sanity) and the -0.50 dB bound are
    # the retained strata bounds above.
    "ringing_subset_min": 50,
    # Near-coplanar pair camera-z step must sit inside the 2% guard margin
    # at every bake/held distance (depths are >= ~4 units in W80 fixtures).
    "near_pair_dz_abs_min": 0.02,
    "near_pair_dz_abs_max": 0.08,
    # Paired native bake timing/memory (uninstrumented bakeTexture path).
    "timing_warmup_reps": 1,
    "timing_reps": 7,
    "timing_median_ratio_max": 2.0,
    "timing_min_ratio_max": 2.0,
    "timing_peak_ws_fraction_max": 0.25,
    "timing_peak_ws_abs_bytes_max": 33554432,
}

DENOMINATORS = {
    "prospective": {  # held-out views only; bake views are never scored
        "held0_pixels": 152 * 118, "held1_pixels": 146 * 110, "held2_pixels": 158 * 118,
        "bake_views": 7, "held_views": 3,
    },
    "dev": {
        "held0_pixels": 134 * 104, "held1_pixels": 130 * 98, "held2_pixels": 140 * 102,
        "bake_views": 7, "held_views": 3,
    },
}

PATTERNS = ("sine", "fine", "smooth", "edge", "flat")
SOURCES = ("point", "int")

# W80 components (probe build order): 0 main_bent, 1 thin_occluder,
# 2 stress_misaligned (large, translated in the image mesh only),
# 3 paired_aligned (matched size, aligned control), 4 near_bg_pair,
# 5 near_fg_pair (within-2%-margin step in front of 4), 6 steep_ramp.
COMPONENT_NAMES = ["main_bent", "thin_occluder", "stress_misaligned", "paired_aligned",
                   "near_bg_pair", "near_fg_pair", "steep_ramp"]
# Preregistered per-held-view minimum matched-mask counts per component/zone.
# A stratum below its minimum is a sanity failure (no vacuous pass) and the
# freeze aborts before the prospective suite if any stratum is underfilled.
STRATA_MINIMA = {
    0: {"interior": 600, "band": 120},
    1: {"interior": 80, "band": 100},
    2: {"interior": 150, "band": 60},
    3: {"interior": 150, "band": 60},
    4: {"interior": 80, "band": 100},
    5: {"interior": 120, "band": 50},
    6: {"interior": 120, "band": 60},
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
    for rel in W81_TOOLS + prod_source_files() + [PREREG]:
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
        "kernels": list(KERNELS),
        "kernel_names": dict(KERNEL_NAMES),
        "overlay": "overlay/bake_guard.cpp (generated by tools/w79_gen_overlay.py; hash-verified unchanged vs W79) + overlay/bake_plane.cpp (generated by tools/w81_gen_overlay.py; hash-bound at freeze)",
        "stages": ["preflight", "build-probe", "run-probe", "run-timing", "external", "finalize"],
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
        probe_src = REPO / "tools/w81_probe.cpp"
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
    # Overlay binding: both generated bakes + diffs must match freeze, and
    # the production bake.cpp hash must match the one at generation.
    ov = prereg.get("overlay", {})
    overlay_specs = [
        ("guard", "overlay/bake_guard.cpp", "overlay/bake_guard.diff",
         ov.get("overlayGuardSha256"), ov.get("overlayGuardDiffSha256"),
         ("sampleGuardedCatmullRom", "occlusionMarginRelative", "depthMap", "levelIndex == 0")),
        ("plane", "overlay/bake_plane.cpp", "overlay/bake_plane.diff",
         ov.get("overlayPlaneSha256"), ov.get("overlayPlaneDiffSha256"),
         ("samplePlaneGuardedCatmullRom", "planePredictedDepth", "kPlaneTolRel",
          "depthMap", "levelIndex == 0", "position0")),
    ]
    for tag, rel_overlay, rel_diff, want_ov, want_diff, symbols in overlay_specs:
        overlay_path = Path(root) / rel_overlay
        diff_path = Path(root) / rel_diff
        if not overlay_path.is_file() or not diff_path.is_file():
            problems.append(f"overlay_{tag}_missing")
            continue
        if sha256_file(overlay_path) != want_ov:
            problems.append(f"overlay_{tag}_hash_mismatch")
        if sha256_file(diff_path) != want_diff:
            problems.append(f"overlay_{tag}_diff_hash_mismatch")
        text = overlay_path.read_text(encoding="utf-8")
        if any(sym not in text for sym in symbols):
            problems.append(f"overlay_{tag}_symbols_missing")
    if sha256_file(REPO / "src/geometry/bake.cpp") != ov.get("prodBakeSha256"):
        problems.append("prod_bake_changed_since_overlay")
    details["checkedFiles"] = checked
    details["expectedFiles"] = len(required)
    return sorted(set(problems)), details


def build_probe(root, results, tmp_root, build_dir_name="build-probe", kernel="bil"):
    name = f"w81_probe_{kernel}"
    build_dir = Path(root) / build_dir_name
    obj_dir = build_dir / "obj" / name
    obj_dir.mkdir(parents=True, exist_ok=True)
    exe = build_dir / f"{name}.exe"
    sources = [str(REPO / "tools/w81_probe.cpp")]
    geo = list(GEO_SOURCES)
    overlay_rel = {"guard": "overlay/bake_guard.cpp",
                   "plane": "overlay/bake_plane.cpp"}.get(kernel)
    if overlay_rel is not None:
        overlay = Path(root) / overlay_rel
        if not overlay.is_file():
            print(f"ABORT {kernel} overlay missing: {overlay} (run overlay generators)")
            raise SystemExit(2)
        geo = [(overlay_rel if rel == "src/geometry/bake.cpp" else rel) for rel in geo]
        sources += [str(overlay if rel == overlay_rel else REPO / rel) for rel in geo]
    else:
        sources += [str(REPO / rel) for rel in geo]
    sources += [str(REPO / s) for s in IMAGE_SOURCES + EXTRA_SOURCES]
    kernel_id = {"bil": 0, "guard": 1, "plane": 2}[kernel]
    flags = CL_FLAGS + f" /D W81_KERNEL={kernel_id}"
    rsp_lines = [flags, f"/I{REPO.as_posix()}/src",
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
    elif pattern == "smooth":
        chans = []
        for c in range(3):
            phase = 2.0 * np.pi * (params["smoothFx"][c] * x + params["smoothFy"][c] * y) \
                + params["smoothPhase"][c]
            chans.append(0.5 + params["smoothAmp"] * np.sin(phase))
        out = np.stack(chans, axis=-1)
    elif pattern == "edge":
        d1 = x + params["edgeTilt"] * y - params["edgeOffset"]
        d2 = y - 0.30 * x + 0.10
        out = np.stack([
            np.where(d1 > 0.0, 0.92, 0.08),
            np.where(d1 > 0.0, 0.08, 0.92),
            np.where(d2 > 0.0, 0.85, 0.15),
        ], axis=-1)
    elif pattern == "flat":
        flat_table = np.array([
            [0.72, 0.28, 0.45], [0.15, 0.85, 0.30], [0.30, 0.40, 0.90],
            [0.85, 0.75, 0.20], [0.90, 0.20, 0.25], [0.10, 0.85, 0.70],
            [0.45, 0.35, 0.80],
        ])
        comp_idx = np.clip(np.asarray(component).astype(np.int64), 0, 6)
        out = flat_table[comp_idx]
        out = np.where((np.asarray(component) < 0)[..., None], 0.5, out)
        return np.array(out, dtype=np.float64)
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
    if pattern in ("fine", "edge"):
        inv = (component == 1) | (component == 5)
        if np.any(inv):
            out = np.where(inv[..., None], 1.0 - out, out)
    return out


def linear_to_srgb_np(v):
    v = np.clip(v, 0.0, None)
    return np.where(v <= 0.0031308, 12.92 * v, 1.055 * np.power(v, 1.0 / 2.4) - 0.055)


def srgb_to_linear_np(v):
    v = np.clip(v, 0.0, 1.0)
    return np.where(v <= 0.04045, v / 12.92, np.power((v + 0.055) / 1.055, 2.4))


def f32(value):
    """Round a Python/numpy float to the nearest float32 (returns float64)."""
    return float(np.float32(value))


def predicted_png_byte(linear):
    """Exact writer-equivalent oracle for production linearToSrgb8(float):
    clamp01 in double on the float32 input, sRGB transfer in double,
    cast to float32 (production linearToSrgb returns float), then
    lround(255 * that) in double (half away from zero; argument >= 0).
    Inputs are float32 texel values read from the probe binaries."""
    v = np.clip(np.asarray(linear, dtype=np.float32).astype(np.float64), 0.0, 1.0)
    s = np.where(v <= 0.0031308, 12.92 * v,
                 1.055 * np.power(v, 1.0 / 2.4) - 0.055)
    s32 = s.astype(np.float32).astype(np.float64)
    return np.clip(np.floor(s32 * 255.0 + 0.5), 0, 255).astype(np.int64)


def oracle_byte_scalar(linear_f32_value):
    """Independent scalar oracle: struct float32 round-trips + libm pow."""
    v = struct.unpack("<f", struct.pack("<f", float(linear_f32_value)))[0]
    v = min(max(v, 0.0), 1.0)
    s = v * 12.92 if v <= 0.0031308 else 1.055 * math.pow(v, 1.0 / 2.4) - 0.055
    s32 = struct.unpack("<f", struct.pack("<f", s))[0]
    return max(0, min(255, int(math.floor(s32 * 255.0 + 0.5))))


def oracle_byte_decimal(linear_f32_value):
    """Truly independent oracle: 50-digit Decimal transfer, then the same
    production float32 cast and lround. pow via ln/exp at high precision."""
    getcontext().prec = 50
    v = Decimal(struct.unpack("<f", struct.pack("<f", float(linear_f32_value)))[0])
    v = max(Decimal(0), min(Decimal(1), v))
    if v <= Decimal("0.0031308"):
        s = v * Decimal("12.92")
    else:
        s = Decimal("1.055") * (v.ln() / Decimal("2.4")).exp() - Decimal("0.055")
    s32 = Decimal(struct.unpack("<f", struct.pack("<f", float(s)))[0])
    x = s32 * 255 + Decimal("0.5")  # lround for x >= 0 is floor(x + 0.5)
    return max(0, min(255, int(x.to_integral_value(rounding=ROUND_FLOOR))))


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


def _pos_key(positions_row):
    return struct.pack("<fff", np.float32(positions_row[0]),
                       np.float32(positions_row[1]), np.float32(positions_row[2]))


def component_map_from_geometry(geom):
    """GLB triangle -> component index, keyed by exact float32 corner
    POSITION tuples (not welded vertex ids: the atlas exporter emits
    vertices chart-by-chart, so weld-id assignment order differs from the
    probe mesh order whenever a surface is split into multiple charts â€”
    W80's bent main plate exposed that; W77's single-chart main hid it)."""
    probe_pos = np.array(geom["mesh"]["positions"], dtype=np.float64)
    probe_tris = np.array(geom["mesh"]["triangleIndices"], dtype=np.int64)
    comp_of_tri = {}
    for ci, comp in enumerate(geom["mesh"]["components"]):
        for t in range(comp["triFirst"], comp["triFirst"] + comp["triCount"]):
            comp_of_tri[t] = ci
    tuple_to_comp = {}
    directed_probe = []
    for t, tri in enumerate(probe_tris):
        key = tuple(_pos_key(probe_pos[v]) for v in tri)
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
    # Per-GLB-triangle component via exact float32 position keys (directed,
    # then sorted as winding fallback). Position-keyed, not weld-id-keyed:
    # exporter vertex order is chart-by-chart (see component_map_from_geometry).
    tri_comp = np.full(len(g["tris"]), -1, dtype=np.int64)
    for t, tri in enumerate(g["tris"]):
        key = tuple(_pos_key(g["positions"][v]) for v in tri)
        tri_comp[t] = tuple_to_comp.get(key, tuple_to_comp.get(tuple(sorted(key)), -1))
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
            flat_comp[pi] = tri_comp[t]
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
        comp_counts = {}
        for c in range(len(geom["mesh"]["components"])):
            comp_counts[f"comp{c}"] = int(np.count_nonzero(both & (comp == c)))
            comp_counts[f"comp{c}Interior"] = int(np.count_nonzero(interior & (comp == c)))
            comp_counts[f"comp{c}Band"] = int(np.count_nonzero(band & (comp == c)))
        counts.append({
            "hit": int(np.count_nonzero(both)),
            "interior": int(np.count_nonzero(interior)),
            "band": int(np.count_nonzero(band)),
            **comp_counts,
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
    prereg_path = root / "PREREGISTRATION.json"
    canon_path = root / "geometry" / "canonical.glb"
    geom_path = root / "geometry" / "geometry.json"
    for needed in (prereg_path, canon_path, geom_path):
        if not needed.is_file():
            print(f"ABORT missing {needed}")
            return 2, {}
    prereg = json.loads(prereg_path.read_text(encoding="utf-8"))
    geom = json.loads(geom_path.read_text(encoding="utf-8"))
    runs = {}
    for kern in KERNELS:
        run_dir = results / f"run-{kern}"
        probe_file = results / f"probe-{kern}.json"
        if not probe_file.is_file():
            print(f"ABORT missing {probe_file}")
            return 2, {}
        probe = json.loads(probe_file.read_text(encoding="utf-8"))
        runs[kern] = {"dir": run_dir, "texbin": run_dir / "texbin", "probe": probe}
    bil_probe = runs["bil"]["probe"]
    guard_probe = runs["guard"]["probe"]
    plane_probe = runs["plane"]["probe"]
    params = bil_probe["params"]
    sanity, diagnostic = {}, {}

    def chk(store, label, ok, detail):
        store[label] = {"ok": bool(ok), "status": "pass" if ok else "fail", "detail": detail}
        return bool(ok)

    for kern in KERNELS:
        chk(sanity, f"kernel_field_{kern}",
            runs[kern]["probe"].get("kernel") == KERNEL_NAMES[kern],
            {"kernel": runs[kern]["probe"].get("kernel")})
    # --- frozen masks ---------------------------------------------------------
    masks = compute_masks(canon_path, geom)
    frozen_masks = prereg.get("masks", {})
    chk(sanity, "mask_hash_matches_frozen", masks["hash"] == frozen_masks.get("hash"),
        {"computed": masks["hash"], "frozen": frozen_masks.get("hash")})
    chk(sanity, "mask_counts_match_frozen", masks["counts"] == frozen_masks.get("counts"),
        {"computed": masks["counts"], "frozen": frozen_masks.get("counts")})
    for vi, cnt in enumerate(masks["counts"]):
        chk(sanity, f"denominator_view{vi}_positive", cnt["interior"] > 1000 and cnt["hit"] > 0, cnt)
    # --- equal inputs across kernels -------------------------------------------
    chk(sanity, "input_hash_equal",
        bil_probe.get("inputHash") == guard_probe.get("inputHash") ==
        plane_probe.get("inputHash"),
        {"bil": bil_probe.get("inputHash"), "guard": guard_probe.get("inputHash"),
         "plane": plane_probe.get("inputHash")})
    for kern in KERNELS:
        chk(sanity, f"mesh_equal_geometry_{kern}",
            runs[kern]["probe"]["mesh"] == geom["mesh"], "exact JSON equality")
    chk(sanity, "atlas_hash_equal_all",
        bil_probe["atlas"]["hash"] == guard_probe["atlas"]["hash"] ==
        plane_probe["atlas"]["hash"] == geom["atlas"]["hash"],
        {"bil": bil_probe["atlas"]["hash"],
         "guard": guard_probe["atlas"]["hash"], "plane": plane_probe["atlas"]["hash"],
         "geometry": geom["atlas"]["hash"]})
    chk(sanity, "cameras_equal_all",
        bil_probe["bakeCameras"] == guard_probe["bakeCameras"] ==
        plane_probe["bakeCameras"] == geom["bakeCameras"] and
        bil_probe["heldCameras"] == guard_probe["heldCameras"] ==
        plane_probe["heldCameras"] == geom["heldCameras"],
        "exact JSON equality of camera blocks")
    chk(sanity, "params_equal",
        bil_probe["params"] == guard_probe["params"] == plane_probe["params"],
        "exact JSON equality")
    bake_ids = {int(c["id"]) for c in bil_probe["bakeCameras"]}
    held_ids = {int(c["id"]) for c in bil_probe["heldCameras"]}
    chk(sanity, "bake_held_disjoint", bake_ids.isdisjoint(held_ids),
        {"bake_ids": sorted(bake_ids), "held_ids": sorted(held_ids)})
    for kern in KERNELS:
        probe = runs[kern]["probe"]
        src_hash_ok = all(
            bil_probe["patterns"][pat]["sources"][src]["sourceViewHashes"] ==
            runs[kern]["probe"]["patterns"][pat]["sources"][src]["sourceViewHashes"]
            for pat in PATTERNS for src in SOURCES)
        chk(sanity, f"source_hashes_equal_{kern}", src_hash_ok,
            "per-view source image FNV hashes identical across kernels (checked once, bil label)" if kern == "bil" else "see bil")
        pooled_depth = max(d["maxRelBothCovered"] for d in probe["depthDiag"])
        chk(sanity, f"prod_depth_exact_vs_analytic_{kern}",
            pooled_depth <= DIAGNOSTIC["prod_depth_max_rel_max"],
            {"pooledMaxRelBothCovered": pooled_depth,
             "coverageDiffTotal": sum(d["coverageDiff"] for d in probe["depthDiag"])})
    # Field formula cross-checks against probe truth samples, per pattern.
    for pat in PATTERNS:
        for kern in KERNELS:
            fmax, n = 0.0, 0
            for sample in runs[kern]["probe"].get("truthSamples", []):
                if sample.get("pattern") != pat:
                    continue
                n += 1
                world = np.array(sample["world"], dtype=np.float64).reshape(1, 3)
                got = field_rgb_np(world, np.array([sample["component"]]), pat, params)[0]
                fmax = max(fmax, float(np.max(np.abs(got - np.array(sample["rgb"])))))
            chk(sanity, f"field_formula_{kern}_{pat}",
                n > 0 and fmax <= DIAGNOSTIC["field_formula_max_abs"],
                {"maxAbs": fmax, "samples": n})
    # Sine below source/atlas Nyquist (probe-reported sampling densities).
    nyq = bil_probe["nyquist"]
    nyq_src = nyq["minSourcePxPerUnit"] / 2.0
    nyq_atlas = nyq["atlasTexelsPerUnitMin"] / 2.0
    for c in range(3):
        fmag = float(np.hypot(params["sineFx"][c], params["sineFy"][c]))
        bound = DIAGNOSTIC["sine_nyquist_factor"] * min(nyq_src, nyq_atlas)
        chk(sanity, f"sine_below_nyquist_ch{c}", fmag < bound,
            {"freqMag": fmag, "bound": bound, "nyquistSource": nyq_src,
             "nyquistAtlas": nyq_atlas})
    # Replication validation (probe-reported against actual bakeTexture), per kernel.
    for kern in KERNELS:
        for pat in PATTERNS:
            for src in SOURCES:
                rep = runs[kern]["probe"]["patterns"][pat]["sources"][src]["replication"]
                chk(sanity, f"replication_blend_{kern}_{pat}_{src}",
                    rep["blendValidDiffTexels"] == 0 and
                    rep["blendMaxAbsDiff"] <= DIAGNOSTIC["replication_max_abs"],
                    {"validDiff": rep["blendValidDiffTexels"], "maxAbsDiff": rep["blendMaxAbsDiff"],
                     "validCount": rep["blendValidCount"]})
                chk(sanity, f"replication_single_{kern}_{pat}_{src}",
                    rep["singleViewValidDiffTexels"] == 0 and
                    rep["singleViewMaxAbsDiff"] <= DIAGNOSTIC["replication_max_abs"],
                    {"validDiff": rep["singleViewValidDiffTexels"],
                     "maxAbsDiff": rep["singleViewMaxAbsDiff"],
                     "checked": rep["singleViewCheckedTexels"]})

    # --- GLB registry: load, verify per kernel ---------------------------------
    def glb_path_of(kern, info):
        return runs[kern]["dir"] / Path(info["path"]).name

    def load_glb_variant(kern, key, info):
        path = glb_path_of(kern, info)
        if not path.is_file():
            raise FileNotFoundError(f"missing GLB for {kern}/{key}: {path}")
        g = glb_geometry(path)
        g["path"] = path.as_posix()
        g["probeInfo"] = info
        return g

    glbs = {}  # (kernel, pattern, variant) -> decoded
    variant_defs = []  # (kernel, pattern, variant, info)
    for pat in PATTERNS:
        variant_defs.append(("bil", pat, "idealPNG", bil_probe["patterns"][pat]["idealPointGlb"]))
        variant_defs.append(("bil", pat, "texintPNG", bil_probe["patterns"][pat]["idealTexintGlb"]))
        variant_defs.append(("guard", pat, "idealPNG", guard_probe["patterns"][pat]["idealPointGlb"]))
        variant_defs.append(("plane", pat, "idealPNG", plane_probe["patterns"][pat]["idealPointGlb"]))
        for src in SOURCES:
            for kern in KERNELS:
                prb = runs[kern]["probe"]
                variant_defs.append((kern, pat, f"bestPNG_{src}",
                                     prb["patterns"][pat]["sources"][src]["bestGlb"]))
                variant_defs.append((kern, pat, f"prodPNG_{src}",
                                     prb["patterns"][pat]["sources"][src]["prodGlb"]))
    # Cross-kernel geometry equality is checked against the bilinear variant
    # of the same name (and canonical for bil), since the exporter preserves
    # geometry identically for every variant.
    canon_g = masks["canonical"]
    _, directed_probe = component_map_from_geometry(bil_probe)
    directed_probe_set = set(directed_probe)
    winding_by_variant = {}
    for kern, pat, vname, info in variant_defs:
        key = (kern, pat, vname)
        g = load_glb_variant(kern, f"{pat}/{vname}", info)
        glbs[key] = g
        weld, weld_count = weld_map(g["positions"])
        directed = [tuple(_pos_key(g["positions"][v]) for v in tri) for tri in g["tris"]]
        agree = sum(1 for d in directed if d in directed_probe_set) / max(1, len(directed))
        winding_by_variant[key] = agree
        doc, prim = g["doc"], g["primitive"]
        pbr = g["material"].get("pbrMetallicRoughness", {}) if g["material"] else {}
        mat_ok = (prim.get("material") == 0 and "baseColorTexture" in pbr and
                  pbr["baseColorTexture"].get("index") == 0)
        tex = g["png_img"]
        atlas_w, atlas_h = bil_probe["atlas"]["width"], bil_probe["atlas"]["height"]
        geo_equal = (np.array_equal(g["positions"], canon_g["positions"]) and
                     np.array_equal(g["tris"], canon_g["tris"]) and
                     np.array_equal(g["uvs"], canon_g["uvs"]))
        png_ok = [int(tex.shape[1]), int(tex.shape[0])] == [atlas_w, atlas_h]
        uv_ok = bool(g["uvs"].size and g["uvs"].min() >= 0.0 and g["uvs"].max() <= 1.0)
        chk(sanity, f"glb_{kern}_{pat}_{vname}_geometry_material_png",
            bool(geo_equal and mat_ok and png_ok and uv_ok and
                 "TEXCOORD_0" in prim.get("attributes", {})),
            {"geometryEqualCanonical": bool(geo_equal), "materialOk": bool(mat_ok),
             "pngDimsOk": bool(png_ok), "uvInRange": uv_ok,
             "windingAgreement": agree, "weldedVertices": int(weld_count)})
        chk(sanity, f"glb_{kern}_{pat}_{vname}_validate_ok",
            bool(info["validate"]["ok"]) and not info["validate"]["errors"],
            {"errors": info["validate"]["errors"], "bytes": info["bytes"]})
    # Ideal GLB must be byte-identical across kernels (same ideal texture,
    # same exporter; only the linked bake differs).
    for pat in PATTERNS:
        chk(sanity, f"ideal_glb_identical_across_kernels_{pat}",
            glbs[("bil", pat, "idealPNG")]["sha256"] ==
            glbs[("guard", pat, "idealPNG")]["sha256"] ==
            glbs[("plane", pat, "idealPNG")]["sha256"],
            {"bil": glbs[("bil", pat, "idealPNG")]["sha256"][:12],
             "guard": glbs[("guard", pat, "idealPNG")]["sha256"][:12],
             "plane": glbs[("plane", pat, "idealPNG")]["sha256"][:12]})

    # --- shared texel binaries: cross-kernel byte equality + f64 worlds -------
    atlas_w, atlas_h = bil_probe["atlas"]["width"], bil_probe["atlas"]["height"]
    ntex = atlas_w * atlas_h

    def texbin_rgb(kern, name):
        return read_bin(runs[kern]["texbin"] / name, np.float32, (ntex, 3)).astype(np.float64)

    def texbin_u8(kern, name):
        return read_bin(runs[kern]["texbin"] / name, np.uint8, (ntex,))

    def texbin_i32(kern, name):
        return read_bin(runs[kern]["texbin"] / name, np.int32, (ntex,))

    for shared in ("texel_world.f64", "texel_covered.u8", "texel_component.i8", "texel_edge.u8"):
        hb = sha256_file(runs["bil"]["texbin"] / shared)
        hg = sha256_file(runs["guard"]["texbin"] / shared)
        hp = sha256_file(runs["plane"]["texbin"] / shared)
        chk(sanity, f"shared_texbin_equal_{shared}", hb == hg == hp,
            {"bil": hb[:12], "guard": hg[:12], "plane": hp[:12]})
    texel_world = read_bin(runs["bil"]["texbin"] / "texel_world.f64", np.float64, (ntex, 3))
    texel_covered = texbin_u8("bil", "texel_covered.u8") != 0
    texel_comp = read_bin(runs["bil"]["texbin"] / "texel_component.i8", np.int8, (ntex,)).astype(np.int64)
    texel_edge = texbin_u8("bil", "texel_edge.u8") != 0

    # Cell-boundary control (fine hash): vectorized evaluator cell/value vs an
    # independent scalar implementation, at points exactly on cell boundaries
    # and at +-1 ulp neighbours, plus the covered texel nearest a boundary.
    def fine_value_scalar(x, y, z, channel, fx_, fy_):
        off = 0.37 * channel - (0.29 if channel == 1 else 0.0)
        cx = math.floor((x + 3.0 + off) * fx_)
        cy = math.floor((y + 3.0 - off) * fy_)
        cz = math.floor((z + 3.0 + 0.13 * channel) * fx_ * 0.7)
        h = cx * 0x9E3779B97F4A7C15 ^ cy * 0xC2B2AE3D27D4EB4F ^ \
            cz * 0x165667B19E3779F9 ^ (channel + 1) * 0x27D4EB2F165667C5
        h &= (1 << 64) - 1
        h = (h + 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
        h = ((h ^ (h >> 30)) * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
        h = ((h ^ (h >> 27)) * 0x94D049BB133111EB) & ((1 << 64) - 1)
        h ^= h >> 31
        return 0.08 + 0.84 * (h >> 11) / 9007199254740992.0

    boundary_ok, boundary_detail = True, {"points": 0, "maxAbsDiff": 0.0}
    fx_, fy_ = params["fineX"], params["fineY"]
    test_points = []
    for k in (-40, -7, 0, 13, 55):
        for channel in range(3):
            off = 0.37 * channel - (0.29 if channel == 1 else 0.0)
            xb = k / fx_ - 3.0 - off
            for cand in (xb, math.nextafter(xb, math.inf), math.nextafter(xb, -math.inf)):
                test_points.append((cand, 0.37 * channel - 0.11, 0.29 - 0.07 * channel, channel))
    # Covered texel nearest an x-boundary (the W77 failure geometry).
    if np.any(texel_covered):
        xs = texel_world[texel_covered, 0]
        frac = np.abs((xs + 3.0) * fx_ - np.round((xs + 3.0) * fx_))
        j = int(np.argmin(frac))
        nearest = texel_world[texel_covered][j]
        boundary_detail["nearestTexelBoundaryFracDist"] = float(frac[j])
        for dx in (0.0, 1e-9, -1e-9):
            test_points.append((float(nearest[0]) + dx, float(nearest[1]), float(nearest[2]), 0))
    pts = np.array([[p[0], p[1], p[2]] for p in test_points], dtype=np.float64)
    got = field_rgb_np(pts, np.full(len(test_points), -1), "fine", params)
    for idx, (x, y, z, channel) in enumerate(test_points):
        expect = fine_value_scalar(x, y, z, channel, fx_, fy_)
        boundary_detail["maxAbsDiff"] = max(boundary_detail["maxAbsDiff"],
                                            abs(float(got[idx, channel]) - expect))
        boundary_detail["points"] += 1
    boundary_ok = boundary_detail["maxAbsDiff"] <= 1e-12
    chk(sanity, "cell_boundary_control", boundary_ok, boundary_detail)

    # --- quantization oracle: controls, mutation proof, exact byte checks -----
    control_values = [0.0, 1.0, 0.5, 0.0031308, 0.00313080000001, 1e-7, -0.25, 1.75,
                      0.25, 0.42, 0.68310845]
    for b in (0, 1, 64, 127, 128, 215, 254, 255):
        target = (b + 0.5) / 255.0
        lin = target / 12.92 if target <= 0.04045 else ((target + 0.055) / 1.055) ** 2.4
        control_values.append(float(np.float32(lin)))
    rng = np.random.default_rng(20261212)
    random_values = (rng.random(2048) * 1.1 - 0.05).astype(np.float32)
    ctrl_ok, ctrl_detail = True, {"count": 0, "vectorVsScalarDiffs": 0, "vectorVsDecimalDiffs": 0}
    for val in list(control_values) + [float(v) for v in random_values]:
        vec = int(predicted_png_byte(np.array([val], dtype=np.float32))[0])
        sca = oracle_byte_scalar(val)
        dec = oracle_byte_decimal(val)
        ctrl_detail["count"] += 1
        ctrl_detail["vectorVsScalarDiffs"] += int(vec != sca)
        ctrl_detail["vectorVsDecimalDiffs"] += int(vec != dec)
        ctrl_ok = ctrl_ok and (vec == sca == dec)
    chk(sanity, "quant_oracle_controls", ctrl_ok, ctrl_detail)
    # One-byte mutation proof: the comparison must detect a single flipped byte.
    mut_src = texbin_rgb("bil", "sine_ideal_point.f32")
    mut_pred = predicted_png_byte(mut_src)
    mut_png = glbs[("bil", "sine", "idealPNG")]["png_img"].reshape(-1, 3).astype(np.int64)
    mut_mask = ((texbin_u8("bil", "sine_ideal_point_valid.u8") != 0) |
                (texbin_u8("bil", "sine_ideal_point_gutter.u8") != 0))
    base_diffs = int(np.count_nonzero(mut_png[mut_mask] != mut_pred[mut_mask]))
    flat_idx = int(np.flatnonzero(mut_mask.ravel())[0]) * 3
    mutated = mut_png.copy()
    mutated.reshape(-1)[flat_idx] = (int(mutated.reshape(-1)[flat_idx]) + 1) % 256
    mut_diffs = int(np.count_nonzero(mutated[mut_mask] != mut_pred[mut_mask]))
    chk(sanity, "quant_mutation_detected", base_diffs == 0 and mut_diffs == base_diffs + 1,
        {"baseDiffChannels": base_diffs, "afterOneByteMutation": mut_diffs})
    # Exact byte prediction for every GLB with a float texbin source.
    quant_specs = []  # (kernel, pattern, variant, f32 texbin, valid mask, gutter mask or None)
    for pat in PATTERNS:
        quant_specs.append(("bil", pat, "idealPNG", f"{pat}_ideal_point.f32",
                            f"{pat}_ideal_point_valid.u8", f"{pat}_ideal_point_gutter.u8"))
        quant_specs.append(("bil", pat, "texintPNG", f"{pat}_ideal_texint.f32",
                            f"{pat}_ideal_texint_valid.u8", f"{pat}_ideal_texint_gutter.u8"))
        for src in SOURCES:
            for kern in KERNELS:
                quant_specs.append((kern, pat, f"prodPNG_{src}", f"{pat}_{src}_prod.f32",
                                    f"{pat}_{src}_prod_valid.u8", f"{pat}_{src}_prod_gutter.u8"))
                quant_specs.append((kern, pat, f"bestPNG_{src}", f"{pat}_{src}_best.f32",
                                    f"{pat}_{src}_best_valid.u8", None))
    for kern, pat, vname, f32name, validname, guttername in quant_specs:
        lin = texbin_rgb(kern, f32name).astype(np.float32)
        mask = texbin_u8(kern, validname) != 0
        if guttername is not None:
            mask = mask | (texbin_u8(kern, guttername) != 0)
        png = glbs[(kern, pat, vname)]["png_img"].reshape(-1, 3).astype(np.int64)
        pred = predicted_png_byte(lin)
        diff = int(np.count_nonzero(png[mask] != pred[mask]))
        chk(sanity, f"quant_prediction_{kern}_{pat}_{vname}", diff == 0,
            {"diffChannels": diff, "checkedTexels": int(np.count_nonzero(mask))})

    # --- held-pixel sampling on frozen masks -----------------------------------
    views = masks["views"]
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

    sampled = {}  # (kernel, pattern, variant) -> per-view sRGB images
    holes = {}
    hole_masks = {}  # (kernel, pattern, variant) -> per-view hole arrays

    def add_variant(kern, pat, vname, per_view_imgs):
        sampled[(kern, pat, vname)] = []
        holes[(kern, pat, vname)] = 0
        hole_masks[(kern, pat, vname)] = []
        for vi, v in enumerate(views):
            s, hole = sample_png_bilinear(per_view_imgs[vi], v["uv"][..., 0], v["uv"][..., 1])
            sampled[(kern, pat, vname)].append(s)
            hole_masks[(kern, pat, vname)].append(hole)
            holes[(kern, pat, vname)] += int(np.count_nonzero(hole & v["interior"]))

    for pat in PATTERNS:
        # Shared ideal variants (bilinear run texbins; CR ideal is byte-equal).
        add_variant("bil", pat, "idealPNG",
                    [glbs[("bil", pat, "idealPNG")]["png_img"].astype(np.float64) / 255.0] * len(views))
        add_variant("bil", pat, "texintPNG",
                    [glbs[("bil", pat, "texintPNG")]["png_img"].astype(np.float64) / 255.0] * len(views))
        add_variant("bil", pat, "idealF",
                    [float_atlas_srgb(texbin_rgb("bil", f"{pat}_ideal_point.f32"))] * len(views))
        add_variant("bil", pat, "texintF",
                    [float_atlas_srgb(texbin_rgb("bil", f"{pat}_ideal_texint.f32"))] * len(views))
        for kern in KERNELS:
            for src in SOURCES:
                add_variant(kern, pat, f"bestPNG_{src}",
                            [glbs[(kern, pat, f"bestPNG_{src}")]["png_img"].astype(np.float64) / 255.0] * len(views))
                add_variant(kern, pat, f"prodPNG_{src}",
                            [glbs[(kern, pat, f"prodPNG_{src}")]["png_img"].astype(np.float64) / 255.0] * len(views))
                add_variant(kern, pat, f"bestF_{src}",
                            [float_atlas_srgb(texbin_rgb(kern, f"{pat}_{src}_best.f32"))] * len(views))
                add_variant(kern, pat, f"l0bestF_{src}",
                            [float_atlas_srgb(texbin_rgb(kern, f"{pat}_{src}_l0best.f32"))] * len(views))
                add_variant(kern, pat, f"prodF_{src}",
                            [float_atlas_srgb(texbin_rgb(kern, f"{pat}_{src}_prod.f32"))] * len(views))
                add_variant(kern, pat, f"replblendF_{src}",
                            [float_atlas_srgb(texbin_rgb(kern, f"{pat}_{src}_replblend.f32"))] * len(views))

    # --- per-variant held metrics ----------------------------------------------
    def variant_metrics(kern, pat, vname):
        entry = {"holesInterior": holes.get((kern, pat, vname), 0)}
        for mask_name in ("interior", "all", "band"):
            per_view = []
            for vi, v in enumerate(views):
                m = v["both"] if mask_name == "all" else v[mask_name]
                per_view.append(mask_metrics(sampled[(kern, pat, vname)][vi],
                                             cont_srgb[pat][vi], m))
            entry[mask_name] = pool_metrics(per_view)
        return entry

    pattern_results = {}
    var_keys = []
    for pat in PATTERNS:
        entry = {"kernels": {}}
        for kern in KERNELS:
            kentry = {}
            names = ["bestPNG_point", "bestPNG_int", "prodPNG_point", "prodPNG_int",
                     "bestF_point", "bestF_int", "l0bestF_point", "l0bestF_int",
                     "prodF_point", "prodF_int", "replblendF_point", "replblendF_int"]
            if kern == "bil":
                names += ["idealPNG", "texintPNG", "idealF", "texintF"]
            for vname in names:
                kentry[vname] = variant_metrics(kern, pat, vname)
            entry["kernels"][kern] = {"variants": kentry}
        pattern_results[pat] = entry

    # Edge-band (ringing proxy) for the sharp-step pattern: interior pixels
    # whose analytic truth differs from a 4-neighbour by > 0.30 in any channel.
    edge_band_masks = []
    for vi, v in enumerate(views):
        truth = cont_lin["edge"][vi]
        edgepx = np.zeros(truth.shape[:2], dtype=bool)
        for dy, dx in ((0, 1), (1, 0)):
            if dy:
                d = np.max(np.abs(truth[:-1] - truth[1:]), axis=-1)
                edgepx[:-1, :] |= d > 0.30
                edgepx[1:, :] |= d > 0.30
            else:
                d = np.max(np.abs(truth[:, :-1] - truth[:, 1:]), axis=-1)
                edgepx[:, :-1] |= d > 0.30
                edgepx[:, 1:] |= d > 0.30
        edge_band_masks.append(edgepx & v["interior"])
    for kern in KERNELS:
        for vname in ("prodPNG_point", "prodF_point"):
            per_view = [mask_metrics(sampled[(kern, "edge", vname)][vi],
                                     cont_srgb["edge"][vi], edge_band_masks[vi])
                        for vi in range(len(views))]
            pattern_results["edge"]["kernels"][kern]["edgeBand_" + vname] = pool_metrics(per_view)

    # --- transfers: sine/smooth tone amplitude, fine/edge contrast -------------
    def tone_regression(pat, kern, vname):
        prefix = "sine" if pat == "sine" else "smooth"
        freq_x, freq_y, phases = params[f"{prefix}Fx"], params[f"{prefix}Fy"], params[f"{prefix}Phase"]
        amp0 = float(params[f"{prefix}Amp"])
        chans = []
        for c in range(3):
            G = np.zeros((3, 3)); rhs = np.zeros(3); s_all, t_all = [], []
            for vi, v in enumerate(views):
                mask = v["interior"]
                s_lin = srgb_to_linear_np(np.clip(sampled[(kern, pat, vname)][vi], 0.0, 1.0))
                xw = v["hit"]["world"][..., 0][mask]; yw = v["hit"]["world"][..., 1][mask]
                theta = 2.0 * np.pi * (freq_x[c] * xw + freq_y[c] * yw)
                basis = np.stack([np.sin(theta), np.cos(theta), np.ones_like(theta)], axis=1)
                vals = s_lin[..., c][mask]
                G += basis.T @ basis; rhs += basis.T @ vals
                s_all.append(vals); t_all.append(cont_lin[pat][vi][..., c][mask])
            coef = np.linalg.solve(G, rhs)
            amp = float(np.hypot(coef[0], coef[1]))
            s_cat = np.concatenate(s_all); t_cat = np.concatenate(t_all)
            chans.append({"ampRatio": amp / amp0,
                          "phaseErr": float(wrap_angle(float(np.arctan2(coef[1], coef[0])) - phases[c])),
                          "contrastRatio": float(np.std(s_cat) / np.std(t_cat)) if np.std(t_cat) > 0 else 0.0})
        return chans

    def contrast_only(pat, kern, vname):
        chans = []
        for c in range(3):
            s_all, t_all = [], []
            for vi, v in enumerate(views):
                s_lin = srgb_to_linear_np(np.clip(sampled[(kern, pat, vname)][vi], 0.0, 1.0))
                s_all.append(s_lin[..., c][v["interior"]])
                t_all.append(cont_lin[pat][vi][..., c][v["interior"]])
            s_cat = np.concatenate(s_all); t_cat = np.concatenate(t_all)
            chans.append({"contrastRatio": float(np.std(s_cat) / np.std(t_cat)) if np.std(t_cat) > 0 else 0.0})
        return chans

    for pat in PATTERNS:
        for kern in KERNELS:
            transfers = {}
            names = ["prodPNG_point", "prodPNG_int", "prodF_point", "prodF_int",
                     "bestF_point", "bestF_int"]
            if kern == "bil":
                names += ["idealPNG", "idealF", "texintF"]
            for vname in names:
                if pat in ("sine", "smooth"):
                    transfers[vname] = tone_regression(pat, kern, vname)
                else:
                    transfers[vname] = contrast_only(pat, kern, vname)
            pattern_results[pat]["kernels"][kern]["transfers"] = transfers

    def min_amp(pat, kern, vname):
        return min(ch["ampRatio"] for ch in pattern_results[pat]["kernels"][kern]["transfers"][vname])

    def mean_contrast(pat, kern, vname):
        return float(np.mean([ch["contrastRatio"] for ch in
                              pattern_results[pat]["kernels"][kern]["transfers"][vname]]))

    # --- matched stage chains per kernel (point branch, float) ------------------
    chains = {}
    for pat in PATTERNS:
        def lum_cat(kern, vname):
            parts = []
            for vi, v in enumerate(views):
                parts.append(lum_of(sampled[(kern, pat, vname)][vi])[v["interior"]])
            return np.concatenate(parts)

        cont_parts = []
        for vi, v in enumerate(views):
            cont_parts.append(lum_of(cont_srgb[pat][vi])[v["interior"]])
        c0 = np.concatenate(cont_parts)
        c1 = lum_cat("bil", "idealF")
        chains[pat] = {}
        for kern in KERNELS:
            c2 = lum_cat(kern, "bestF_point")
            c3 = lum_cat(kern, "prodF_point")
            incs = [c1 - c0, c2 - c1, c3 - c2]
            mses = [float(np.mean(i * i)) for i in incs]
            cov = [[float(np.mean(incs[i] * incs[j])) for j in range(3)] for i in range(3)]
            total_mse = float(np.mean((c3 - c0) ** 2))
            reconstructed = sum(mses) + 2.0 * (cov[0][1] + cov[0][2] + cov[1][2])
            identity_resid = abs(total_mse - reconstructed)
            names3 = ["representation", "source", "blend"]
            chains[pat][kern] = {
                "incrementMse": {names3[i]: mses[i] for i in range(3)},
                "covariance": cov,
                "totalMseProdFloat": total_mse,
                "identityResidual": float(identity_resid),
                "quantMseIdeal": float(np.mean((lum_cat("bil", "idealPNG") - c1) ** 2)),
                "quantMseProdPoint": float(np.mean((lum_cat(kern, "prodPNG_point") - c3) ** 2)),
                "count": int(c0.size),
            }
            chk(sanity, f"chain_identity_{kern}_{pat}",
                identity_resid <= 1e-12 + 1e-9 * max(1.0, total_mse),
                {"residual": float(identity_resid), "totalMse": total_mse})
        pattern_results[pat]["chains"] = chains[pat]
    # Continuous-reference sine self-check (regression recovers amp 1 on truth).
    self_ok, self_detail = True, {}
    for c in range(3):
        G = np.zeros((3, 3)); rhs = np.zeros(3)
        for vi, v in enumerate(views):
            mask = v["interior"]
            xw = v["hit"]["world"][..., 0][mask]; yw = v["hit"]["world"][..., 1][mask]
            theta = 2.0 * np.pi * (params["sineFx"][c] * xw + params["sineFy"][c] * yw)
            basis = np.stack([np.sin(theta), np.cos(theta), np.ones_like(theta)], axis=1)
            vals = cont_lin["sine"][vi][..., c][mask]
            G += basis.T @ basis; rhs += basis.T @ vals
        coef = np.linalg.solve(G, rhs)
        ratio = float(np.hypot(coef[0], coef[1]) / params["sineAmp"])
        self_detail[f"ch{c}"] = ratio
        self_ok = self_ok and abs(ratio - 1.0) <= 0.01
    chk(sanity, "cont_sine_amplitude_sane", self_ok, self_detail)

    # --- texel-level analysis per kernel ----------------------------------------
    analytic_by_pat = {pat: field_rgb_np(texel_world, texel_comp, pat, params) for pat in PATTERNS}
    texel_results = {}
    for pat in PATTERNS:
        analytic = analytic_by_pat[pat]
        ideal = texbin_rgb("bil", f"{pat}_ideal_point.f32")
        entry = {
            "coveredTexels": int(np.count_nonzero(texel_covered)),
            "idealVsAnalyticMaxAbs": float(np.max(np.abs(ideal[texel_covered] - analytic[texel_covered])))
            if np.any(texel_covered) else 0.0,
            "kernels": {},
        }
        for kern in KERNELS:
            kentry = {"variants": {}, "coverage": {}, "pyramid": {}, "blendMatched": {}}
            for src in SOURCES:
                prod = texbin_rgb(kern, f"{pat}_{src}_prod.f32")
                prod_valid = texbin_u8(kern, f"{pat}_{src}_prod_valid.u8") != 0
                best = texbin_rgb(kern, f"{pat}_{src}_best.f32")
                best_valid = texbin_u8(kern, f"{pat}_{src}_best_valid.u8") != 0
                l0best = texbin_rgb(kern, f"{pat}_{src}_l0best.f32")
                l0_valid = texbin_u8(kern, f"{pat}_{src}_l0best_valid.u8") != 0
                repl = texbin_rgb(kern, f"{pat}_{src}_replblend.f32")
                repl_valid = texbin_u8(kern, f"{pat}_{src}_replblend_valid.u8") != 0
                kentry["variants"][f"prod_{src}"] = texel_metrics(prod, analytic, texel_covered & prod_valid)
                kentry["variants"][f"best_{src}"] = texel_metrics(best, analytic, texel_covered & best_valid)
                kentry["variants"][f"l0best_{src}"] = texel_metrics(l0best, analytic, texel_covered & l0_valid)
                kentry["variants"][f"replblend_{src}"] = texel_metrics(repl, analytic, texel_covered & repl_valid)
                kentry["coverage"][src] = {
                    "prodValidTexels": int(np.count_nonzero(prod_valid)),
                    "coveredNoViewTexels": int(np.count_nonzero(texel_covered & ~prod_valid)),
                    "coverageOfCovered": float(np.count_nonzero(texel_covered & prod_valid) /
                                                max(1, np.count_nonzero(texel_covered))),
                    # Pre-clip float texels outside [0,1] (overshoot made visible).
                    "prodOutside01Texels": int(np.count_nonzero(
                        np.any((prod < 0.0) | (prod > 1.0), axis=1) & prod_valid)),
                    "prodMaxOutside01": float(np.max(np.maximum(
                        np.maximum(-prod.min(axis=0), 0.0), np.maximum(prod.max(axis=0) - 1.0, 0.0))))
                    if np.any(prod_valid) else 0.0,
                }
                if src == "point":
                    matched = texel_covered & prod_valid & best_valid & repl_valid
                    if np.any(matched):
                        kentry["blendMatched"]["point"] = {
                            "matchedTexels": int(np.count_nonzero(matched)),
                            "prod": texel_metrics(prod, analytic, matched),
                            "best": texel_metrics(best, analytic, matched),
                            "replblend": texel_metrics(repl, analytic, matched),
                        }
                    both_valid = texel_covered & best_valid & l0_valid
                    lvl = read_bin(runs[kern]["texbin"] / f"{pat}_point_level_best.u8",
                                   np.uint8, (ntex,)).astype(np.int64)
                    if np.any(both_valid):
                        kentry["pyramid"]["point"] = {
                            "matchedTexels": int(np.count_nonzero(both_valid)),
                            "mseChosenVsAnalytic": float(np.mean((best[both_valid] - analytic[both_valid]) ** 2)),
                            "mseL0VsAnalytic": float(np.mean((l0best[both_valid] - analytic[both_valid]) ** 2)),
                            "mseChosenVsL0": float(np.mean((best[both_valid] - l0best[both_valid]) ** 2)),
                            "levelGe1TexelsBest": int(np.count_nonzero(texel_covered & (lvl >= 1))),
                        }
            kentry["variants"]["idealF"] = texel_metrics(ideal, analytic, texel_covered)
            entry["kernels"][kern] = kentry
        texel_results[pat] = entry
    chk(sanity, "texel_ideal_matches_analytic",
        all(texel_results[p]["idealVsAnalyticMaxAbs"] <= 1e-6 for p in PATTERNS),
        {p: texel_results[p]["idealVsAnalyticMaxAbs"] for p in PATTERNS})

    # --- paired source-level L0 MSE (bilinear vs CR vs guarded vs plane, best view) ---
    paired_l0 = {}
    nviews = len(bil_probe["bakeCameras"])
    guard_category_counts = {}
    plane_category_counts = {}
    for pat in PATTERNS:
        paired_l0[pat] = {}
        guard_category_counts[pat] = {}
        plane_category_counts[pat] = {}
        analytic = analytic_by_pat[pat]
        for src in SOURCES:
            def load_l0(kern, suffix):
                return read_bin(runs[kern]["texbin"] / f"{pat}_{src}_{suffix}",
                                np.float32, (nviews * ntex, 3)).astype(np.float64)
            bil_l0 = load_l0("bil", "viewl0bil.f32")
            cr_l0 = load_l0("bil", "viewl0cr.f32")
            guard_l0 = load_l0("guard", "viewl0guard.f32")
            plane_l0 = load_l0("plane", "viewl0plane.f32")
            eq_runs = all(
                np.array_equal(bil_l0, load_l0(k, "viewl0bil.f32")) and
                np.array_equal(cr_l0, load_l0(k, "viewl0cr.f32")) and
                np.array_equal(guard_l0, load_l0(k, "viewl0guard.f32")) and
                np.array_equal(plane_l0, load_l0(k, "viewl0plane.f32"))
                for k in KERNELS)
            chk(sanity, f"paired_l0_replication_equal_{pat}_{src}", bool(eq_runs),
                "probe replication L0 samples (bil/CR/guard/plane) identical in all three binaries")
            # Guard category exactness on the stored float32 binaries: accepted
            # reads equal unconditional CR exactly; every fallback category
            # (border/no-depth/invalid/bad-depth/near/far/guard-input) equals
            # production bilinear exactly.
            cats = read_bin(runs["guard"]["texbin"] / f"{pat}_{src}_viewguardcat.u8",
                            np.uint8, (nviews * ntex,))
            cat_counts = {int(c): int(np.count_nonzero(cats == c)) for c in range(9)}
            guard_category_counts[pat][src] = cat_counts
            acc = cats == 1
            fb = (cats >= 2) & (cats <= 8)
            chk(sanity, f"guard_exactness_{pat}_{src}",
                bool(np.array_equal(guard_l0[acc], cr_l0[acc])) and
                bool(np.array_equal(guard_l0[fb], bil_l0[fb])),
                {"accepted": int(np.count_nonzero(acc)),
                 "fallback": int(np.count_nonzero(fb)),
                 "catCounts": cat_counts})
            # Plane category exactness (same form; categories 2..9 fall back).
            pcats = read_bin(runs["plane"]["texbin"] / f"{pat}_{src}_viewplanecat.u8",
                             np.uint8, (nviews * ntex,))
            pcat_counts = {int(c): int(np.count_nonzero(pcats == c)) for c in range(10)}
            plane_category_counts[pat][src] = pcat_counts
            pacc = pcats == 1
            pfb = (pcats >= 2) & (pcats <= 9)
            chk(sanity, f"plane_exactness_{pat}_{src}",
                bool(np.array_equal(plane_l0[pacc], cr_l0[pacc])) and
                bool(np.array_equal(plane_l0[pfb], bil_l0[pfb])),
                {"accepted": int(np.count_nonzero(pacc)),
                 "fallback": int(np.count_nonzero(pfb)),
                 "catCounts": pcat_counts})
            bestview = texbin_i32("bil", f"{pat}_{src}_bestview.i32")
            mask = texel_covered & (bestview >= 0)
            idx = np.flatnonzero(mask)
            sel_bil = bil_l0.reshape(nviews, ntex, 3)[bestview[idx], idx]
            sel_cr = cr_l0.reshape(nviews, ntex, 3)[bestview[idx], idx]
            sel_guard = guard_l0.reshape(nviews, ntex, 3)[bestview[idx], idx]
            sel_plane = plane_l0.reshape(nviews, ntex, 3)[bestview[idx], idx]
            d_bil = sel_bil - analytic[idx]
            d_cr = sel_cr - analytic[idx]
            d_guard = sel_guard - analytic[idx]
            d_plane = sel_plane - analytic[idx]
            # Trimmed MSE: trim set defined by the BILINEAR per-texel squared
            # error only (kernel-blind), lowest 95% applied symmetrically.
            texel_err_bil = np.mean(d_bil ** 2, axis=1)
            cutoff = float(np.percentile(texel_err_bil, 95)) if idx.size else 0.0
            keep = texel_err_bil <= cutoff
            mse_bil_t = float(np.mean(d_bil[keep] ** 2)) if np.any(keep) else 0.0
            mse_cr_t = float(np.mean(d_cr[keep] ** 2)) if np.any(keep) else 0.0
            mse_guard_t = float(np.mean(d_guard[keep] ** 2)) if np.any(keep) else 0.0
            mse_plane_t = float(np.mean(d_plane[keep] ** 2)) if np.any(keep) else 0.0
            paired_l0[pat][src] = {
                "texels": int(idx.size),
                "mseBilL0": float(np.mean(d_bil ** 2)),
                "mseCrL0": float(np.mean(d_cr ** 2)),
                "mseGuardL0": float(np.mean(d_guard ** 2)),
                "msePlaneL0": float(np.mean(d_plane ** 2)),
                "ratioCrOverBil": float(np.mean(d_cr ** 2) / np.mean(d_bil ** 2))
                if np.mean(d_bil ** 2) > 0 else 0.0,
                "ratioGuardOverBil": float(np.mean(d_guard ** 2) / np.mean(d_bil ** 2))
                if np.mean(d_bil ** 2) > 0 else 0.0,
                "ratioPlaneOverBil": float(np.mean(d_plane ** 2) / np.mean(d_bil ** 2))
                if np.mean(d_bil ** 2) > 0 else 0.0,
                "mseBilL0Trim95": mse_bil_t,
                "mseCrL0Trim95": mse_cr_t,
                "mseGuardL0Trim95": mse_guard_t,
                "msePlaneL0Trim95": mse_plane_t,
                "ratioCrOverBilTrim95": float(mse_cr_t / mse_bil_t) if mse_bil_t > 0 else 0.0,
                "ratioGuardOverBilTrim95": float(mse_guard_t / mse_bil_t) if mse_bil_t > 0 else 0.0,
                "ratioPlaneOverBilTrim95": float(mse_plane_t / mse_bil_t) if mse_bil_t > 0 else 0.0,
                "trimCutoffBilSqErr": cutoff,
                "fracCrOutside01Texels": float(np.mean(np.any((sel_cr < 0.0) | (sel_cr > 1.0), axis=1))),
                "fracGuardOutside01Texels": float(np.mean(np.any((sel_guard < 0.0) | (sel_guard > 1.0), axis=1))),
                "fracPlaneOutside01Texels": float(np.mean(np.any((sel_plane < 0.0) | (sel_plane > 1.0), axis=1))),
            }

    # --- visibility / level-choice equality + non-level-zero control -------------
    for pat in PATTERNS:
        for src in SOURCES:
            eq_ok, eq_detail = True, {}
            for suffix in ("bestview.i32", "level_best.u8", "footprint_best.f32",
                           "viewlevel.u8", "viewvalid.u8"):
                hb = sha256_file(runs["bil"]["texbin"] / f"{pat}_{src}_{suffix}")
                hg = sha256_file(runs["guard"]["texbin"] / f"{pat}_{src}_{suffix}")
                hp = sha256_file(runs["plane"]["texbin"] / f"{pat}_{src}_{suffix}")
                eq_detail[suffix + "_equal"] = (hb == hg == hp)
                eq_ok = eq_ok and (hb == hg == hp)
            rep_b = runs["bil"]["probe"]["patterns"][pat]["sources"][src]["replication"]
            rep_g = runs["guard"]["probe"]["patterns"][pat]["sources"][src]["replication"]
            rep_p = runs["plane"]["probe"]["patterns"][pat]["sources"][src]["replication"]
            # Disagreement counts are reported, not gated: blend acceptance
            # compares kernel-sampled luminance, so counts legitimately move
            # with the kernel (W78 froze no such gate; dev1 defect, see the
            # preregistration). Visibility itself is the byte-equal binaries.
            eq_ok = eq_ok and rep_b["candidates"] == rep_g["candidates"] == rep_p["candidates"] and \
                rep_b["levelHistogram"] == rep_g["levelHistogram"] == rep_p["levelHistogram"]
            chk(sanity, f"visibility_level_equal_{pat}_{src}", eq_ok,
                {**eq_detail, "candidatesBil": rep_b["candidates"],
                 "candidatesGuard": rep_g["candidates"],
                 "candidatesPlane": rep_p["candidates"],
                 "disagreementsBil": rep_b["disagreements"],
                 "disagreementsGuard": rep_g["disagreements"],
                 "disagreementsPlane": rep_p["disagreements"]})
            # Non-level-zero control: chosen samples at level >= 1 identical
            # across kernels (both overlays touch level 0 only).
            chosen_b = read_bin(runs["bil"]["texbin"] / f"{pat}_{src}_viewchosen.f32",
                                np.float32, (nviews * ntex, 3))
            lvl_v = read_bin(runs["bil"]["texbin"] / f"{pat}_{src}_viewlevel.u8",
                             np.uint8, (nviews * ntex,))
            valid_v = read_bin(runs["bil"]["texbin"] / f"{pat}_{src}_viewvalid.u8",
                               np.uint8, (nviews * ntex,)) != 0
            ge1 = (lvl_v >= 1) & valid_v
            n_ge1 = int(np.count_nonzero(ge1))
            for other in ("guard", "plane"):
                chosen_o = read_bin(runs[other]["texbin"] / f"{pat}_{src}_viewchosen.f32",
                                    np.float32, (nviews * ntex, 3))
                maxdiff = float(np.max(np.abs(chosen_b[ge1].astype(np.float64) -
                                              chosen_o[ge1].astype(np.float64)))) if n_ge1 else 0.0
                chk(sanity, f"nonlevelzero_control_{other}_{pat}_{src}",
                    n_ge1 > 0 and maxdiff == 0.0,
                    {"levelGe1Candidates": n_ge1, "maxAbsDiff": maxdiff})
    # Meaningful seams: production metrics must have seam pairs to assess.
    seam_counts = {}
    for kern in KERNELS:
        seam_counts[kern] = {pat: runs[kern]["probe"]["patterns"][pat]["sources"]["point"]["metrics"]["seamSamples"]
                             for pat in PATTERNS}
    chk(sanity, "seam_pairs_positive",
        all(v > 0 for kern in seam_counts for v in seam_counts[kern].values()),
        seam_counts)

    # --- overshoot aggregates (pre-clip, from probe replication) -----------------
    overshoot = {}
    for pat in PATTERNS:
        overshoot[pat] = {}
        for src in SOURCES:
            ob = runs["bil"]["probe"]["patterns"][pat]["sources"][src]["replication"].get("crOvershoot", {})
            og = guard_probe["patterns"][pat]["sources"][src]["replication"].get("guard", {})
            op = plane_probe["patterns"][pat]["sources"][src]["replication"].get("plane", {})
            overshoot[pat][src] = {"bilRun": ob, "guardAccepted": og.get("acceptedOvershoot", {}),
                                   "guard": og,
                                   "planeAccepted": op.get("acceptedOvershoot", {}),
                                   "plane": op,
                                   "outside01Fraction": (ob.get("outside01", 0) / ob["samples"]) if ob.get("samples") else 0.0,
                                   "guardOutside01Fraction": (og.get("acceptedOvershoot", {}).get("outside01", 0) / og["acceptedOvershoot"]["samples"]) if og.get("acceptedOvershoot", {}).get("samples") else 0.0,
                                   "planeOutside01Fraction": (op.get("acceptedOvershoot", {}).get("outside01", 0) / op["acceptedOvershoot"]["samples"]) if op.get("acceptedOvershoot", {}).get("samples") else 0.0}
    chk(sanity, "overshoot_replication_equal_runs",
        all(overshoot[p][s]["bilRun"] ==
            runs["guard"]["probe"]["patterns"][p]["sources"][s]["replication"].get("crOvershoot", {}) ==
            runs["plane"]["probe"]["patterns"][p]["sources"][s]["replication"].get("crOvershoot", {})
            for p in PATTERNS for s in SOURCES),
        "CR overshoot aggregates identical in all three binaries' replication")

    # --- W80 per-view/component/band strata (independent matched scores) ----
    strata_results = {}
    worst_strata_delta = {}
    for pat in PATTERNS:
        for src in SOURCES:
            vname = f"prodPNG_{src}"
            for vi, v in enumerate(views):
                for comp in range(7):
                    for zone in ("interior", "band"):
                        mask = v[zone] & (v["comp"] == comp)
                        n = int(np.count_nonzero(mask))
                        minimum = STRATA_MINIMA[comp][zone]
                        if pat == PATTERNS[0] and src == SOURCES[0]:
                            chk(sanity, f"strata_minimum_v{vi}_c{comp}_{zone}",
                                n >= minimum,
                                {"count": n, "minimum": minimum,
                                 "component": COMPONENT_NAMES[comp]})
                        mb = mask_metrics(sampled[("bil", pat, vname)][vi], cont_srgb[pat][vi], mask)
                        mg = mask_metrics(sampled[("guard", pat, vname)][vi], cont_srgb[pat][vi], mask)
                        mp = mask_metrics(sampled[("plane", pat, vname)][vi], cont_srgb[pat][vi], mask)
                        hb = int(np.count_nonzero(hole_masks[("bil", pat, vname)][vi][mask])) if n else 0
                        hg = int(np.count_nonzero(hole_masks[("guard", pat, vname)][vi][mask])) if n else 0
                        hp = int(np.count_nonzero(hole_masks[("plane", pat, vname)][vi][mask])) if n else 0
                        key = f"{pat}|{src}|v{vi}|c{comp}|{zone}"
                        if n == 0:
                            psnr_ok = mae_ok = holes_ok = False
                            delta = 0.0
                            mse_b = mse_g = 0.0
                        else:
                            delta = float(mp["psnr"] - mb["psnr"])
                            mse_b = mb["se"] / n
                            mse_g = mp["se"] / n
                            if zone == "band":
                                psnr_ok = mp["psnr"] >= mb["psnr"] - DIAGNOSTIC["strata_band_psnr_loss_max_db"]
                            else:
                                psnr_ok = (mp["psnr"] >= mb["psnr"] - DIAGNOSTIC["strata_interior_psnr_loss_max_db"]) or \
                                    (mse_g <= mse_b + DIAGNOSTIC["nonreg_psnr_abs_mse_max"] and
                                     mp["psnr"] >= DIAGNOSTIC["nonreg_psnr_perfect_min_db"])
                            mae_ok = mp["mae"] <= mb["mae"] * DIAGNOSTIC["strata_mae_factor"] + DIAGNOSTIC["strata_mae_abs_max"]
                            if not mae_ok:
                                # Perfect-clause twin (as for PSNR): negligible-error
                                # strata pass MAE when plane MSE is within the
                                # frozen absolute allowance of bilinear.
                                mae_ok = (mp["psnr"] >= DIAGNOSTIC["nonreg_psnr_perfect_min_db"] and
                                          mse_g <= mse_b + DIAGNOSTIC["nonreg_psnr_abs_mse_max"])
                            holes_ok = (hp == hb)
                        ok = bool(n >= minimum and psnr_ok and mae_ok and holes_ok)
                        strata_results[key] = {"count": n, "minimum": minimum,
                            "bilPsnr": mb["psnr"], "planePsnr": mp["psnr"], "deltaDb": delta,
                            "guardPsnr": mg["psnr"],
                            "guardDeltaDb": float(mg["psnr"] - mb["psnr"]) if n else 0.0,
                            "bilMae": mb["mae"], "planeMae": mp["mae"], "guardMae": mg["mae"],
                            "bilHoles": hb, "planeHoles": hp, "guardHoles": hg,
                            "bilMse": mse_b, "planeMse": mse_g}
                        chk(diagnostic, f"strata_{pat}_{src}_v{vi}_c{comp}_{zone}", ok,
                            strata_results[key])
                        wkey = f"{pat}|{src}|c{comp}|{zone}"
                        if wkey not in worst_strata_delta or delta < worst_strata_delta[wkey]["deltaDb"]:
                            worst_strata_delta[wkey] = {"deltaDb": delta, "view": vi,
                                                         "bilPsnr": mb["psnr"], "planePsnr": mp["psnr"],
                                                         "guardPsnr": mg["psnr"]}
    # --- W81 accepted-tap crossing + foreign contamination (texel level) ------
    # Plane entries are the gated candidate measurements; guard entries are
    # the reported W79 control on the same candidates (same labels, its own
    # accepted set). Labels are evaluation-only (image-mesh source frame).
    cross_results = {}
    cross_guard_results = {}
    for pat in PATTERNS:
        for src in SOURCES:
            if src == "point":
                ref = analytic_by_pat[pat]
            else:
                ref = texbin_rgb("bil", f"{pat}_ideal_texint.f32")
            bil_l0 = read_bin(runs["plane"]["texbin"] / f"{pat}_{src}_viewl0bil.f32",
                              np.float32, (nviews * ntex, 3)).astype(np.float64)
            guard_l0 = read_bin(runs["guard"]["texbin"] / f"{pat}_{src}_viewl0guard.f32",
                                np.float32, (nviews * ntex, 3)).astype(np.float64)
            plane_l0x = read_bin(runs["plane"]["texbin"] / f"{pat}_{src}_viewl0plane.f32",
                                 np.float32, (nviews * ntex, 3)).astype(np.float64)
            gbits = read_bin(runs["guard"]["texbin"] / f"{pat}_{src}_viewcross.u8",
                             np.uint8, (nviews * ntex,))
            pbits = read_bin(runs["plane"]["texbin"] / f"{pat}_{src}_viewcrossplane.u8",
                             np.uint8, (nviews * ntex,))
            valid_v = read_bin(runs["plane"]["texbin"] / f"{pat}_{src}_viewvalid.u8",
                               np.uint8, (nviews * ntex,)) != 0
            comp_by_cand = np.tile(texel_comp, nviews)
            covered_by_cand = np.tile(texel_covered, nviews)
            ref_by_cand = np.tile(ref, (nviews, 1))

            def _subset_mse(mask_arr, arr):
                return float(np.mean((arr[mask_arr] - ref_by_cand[mask_arr]) ** 2)) if np.any(mask_arr) else 0.0

            def _cross_entry(bits, kern_l0, by_comp, comp, fbkeys):
                cm = comp_by_cand == comp
                acc_m = valid_v & covered_by_cand & ((bits & 1) != 0)
                cross_m = acc_m & ((bits & 6) != 0)
                clean_m = acc_m & ((bits & 6) == 0)
                acc_c = acc_m & cm
                cross_c = cross_m & cm
                clean_c = clean_m & cm
                n_acc = int(np.count_nonzero(acc_c))
                n_cross = int(np.count_nonzero(cross_c))
                gj = by_comp.get(comp, {})
                return {
                    "component": COMPONENT_NAMES[comp],
                    "accepted": n_acc,
                    "acceptedCrossAny": n_cross,
                    "acceptedCrossComp": int(np.count_nonzero(cross_c & ((bits & 2) != 0))),
                    "acceptedCrossBg": int(np.count_nonzero(cross_c & ((bits & 4) != 0))),
                    "acceptedCrossFrac": (n_cross / n_acc) if n_acc else 0.0,
                    "mseBilCross": _subset_mse(cross_c, bil_l0),
                    "mseKernCross": _subset_mse(cross_c, kern_l0),
                    "mseBilClean": _subset_mse(clean_c, bil_l0),
                    "mseKernClean": _subset_mse(clean_c, kern_l0),
                    "meanAbsKernMinusBilCross": float(np.mean(np.abs(kern_l0[cross_c] - bil_l0[cross_c]))) if np.any(cross_c) else 0.0,
                    "meanAbsKernMinusBilClean": float(np.mean(np.abs(kern_l0[clean_c] - bil_l0[clean_c]))) if np.any(clean_c) else 0.0,
                    "fallback": {k: gj.get(k) for k in fbkeys},
                }

            guard_by_comp = {g["component"]: g for g in
                             guard_probe["patterns"][pat]["sources"][src]["replication"].get("guardByComponent", [])}
            plane_by_comp = {g["component"]: g for g in
                             plane_probe["patterns"][pat]["sources"][src]["replication"].get("planeByComponent", [])}
            pfbkeys = ("l0", "accepted", "fallbackBorder", "fallbackNoDepth",
                       "fallbackTapInvalid", "fallbackTapBadDepth", "fallbackPlaneNear",
                       "fallbackPlaneFar", "fallbackPlaneInput", "fallbackUncertain")
            gfbkeys = ("l0", "accepted", "fallbackBorder", "fallbackNoDepth",
                       "fallbackTapInvalid", "fallbackTapBadDepth", "fallbackTapNear",
                       "fallbackTapFar", "fallbackGuardInput")
            for comp in range(7):
                entry = _cross_entry(pbits, plane_l0x, plane_by_comp, comp, pfbkeys)
                entry["msePlaneCross"] = entry.pop("mseKernCross")
                entry["msePlaneClean"] = entry.pop("mseKernClean")
                gentry = _cross_entry(gbits, guard_l0, guard_by_comp, comp, gfbkeys)
                gentry["mseGuardCross"] = gentry.pop("mseKernCross")
                gentry["mseGuardClean"] = gentry.pop("mseKernClean")
                cross_results[f"{pat}|{src}|c{comp}"] = entry
                cross_guard_results[f"{pat}|{src}|c{comp}"] = gentry
                if comp == 5:
                    # Control validity: the unchanged W79 guard must exhibit
                    # the W80 near-pair crossing mechanism on this fixture
                    # (otherwise the fixture does not stress the step).
                    chk(sanity, f"cross_taps_exercised_nearfg_guard_{pat}_{src}",
                        gentry["acceptedCrossAny"] > 0, gentry)
                if comp in (0, 1, 3, 4, 5, 6):
                    chk(diagnostic, f"cross_taps_clean_plane_{pat}_{src}_c{comp}",
                        entry["accepted"] > 0 and
                        entry["acceptedCrossFrac"] <= DIAGNOSTIC["cross_accepted_fraction_max_plane"],
                        entry)
                pjson = plane_by_comp.get(comp, {})
                acc_json = pjson.get("accepted", 0)
                frac_out = (pjson.get("overshootOutside01", 0) / acc_json) if acc_json else 0.0
                ov_ok_c = acc_json >= 50 and \
                    frac_out <= DIAGNOSTIC["overshoot_outside01_fraction_max"] and \
                    pjson.get("maxOutside01", 9.9) <= DIAGNOSTIC["overshoot_max_outside01_max"] and \
                    pjson.get("maxNeighOvershoot", 9.9) <= DIAGNOSTIC["overshoot_max_neigh_max"]
                chk(diagnostic, f"overshoot_comp_plane_{pat}_{src}_c{comp}", ov_ok_c,
                    {"accepted": acc_json, "outside01Fraction": frac_out,
                     "maxOutside01": pjson.get("maxOutside01"),
                     "maxNeighOvershoot": pjson.get("maxNeighOvershoot")})
            def _g(comp, key):
                return guard_by_comp.get(comp, {}).get(key, 0)

            def _p(comp, key):
                return plane_by_comp.get(comp, {}).get(key, 0)

            exercise_ok = all(_g(c, "accepted") > 0 for c in range(7)) and \
                _g(2, "fallbackTapInvalid") > 0 and _g(3, "fallbackTapInvalid") > 0 and \
                _g(0, "fallbackTapNear") > 0 and _g(0, "fallbackTapFar") > 0 and \
                (_g(1, "fallbackTapNear") + _g(1, "fallbackTapFar")) > 0 and \
                (_g(6, "fallbackTapNear") + _g(6, "fallbackTapFar")) > 0
            chk(sanity, f"comp_guard_exercise_{pat}_{src}", exercise_ok,
                {str(c): guard_by_comp.get(c, {}) for c in range(7)})
            # Plane exercise: accepted everywhere (useful acceptance, no
            # all-bilinear pass), invalid taps at plate edges, plane-near/far
            # rejection on the curved main, the near pair (step rejection)
            # and the thin occluder; steep-slope acceptance gated below.
            p_exercise_ok = all(_p(c, "accepted") > 0 for c in range(7)) and \
                _p(2, "fallbackTapInvalid") > 0 and _p(3, "fallbackTapInvalid") > 0 and \
                (_p(0, "fallbackPlaneNear") + _p(0, "fallbackPlaneFar")) > 0 and \
                (_p(4, "fallbackPlaneNear") + _p(4, "fallbackPlaneFar")) > 0 and \
                (_p(5, "fallbackPlaneNear") + _p(5, "fallbackPlaneFar")) > 0 and \
                (_p(1, "fallbackPlaneNear") + _p(1, "fallbackPlaneFar")) > 0
            chk(sanity, f"comp_plane_exercise_{pat}_{src}", p_exercise_ok,
                {str(c): plane_by_comp.get(c, {}) for c in range(7)})
            steep_l0 = _p(6, "l0")
            steep_acc = _p(6, "accepted")
            chk(diagnostic, f"plane_steep_acceptance_{pat}_{src}",
                steep_l0 > 0 and (steep_acc / steep_l0) >= DIAGNOSTIC["plane_steep_accept_min"],
                {"steepL0": steep_l0, "steepAccepted": steep_acc,
                 "steepAcceptFrac": (steep_acc / steep_l0) if steep_l0 else 0.0})
            pl0 = _p(0, "l0")
            # Pooled acceptance over components (sum of per-component JSON).
            tot_l0 = sum(_p(c, "l0") for c in range(7))
            tot_acc = sum(_p(c, "accepted") for c in range(7))
            chk(diagnostic, f"plane_pooled_acceptance_{pat}_{src}",
                tot_l0 > 0 and (tot_acc / tot_l0) >= DIAGNOSTIC["plane_pooled_accept_min"],
                {"l0": tot_l0, "accepted": tot_acc,
                 "acceptFrac": (tot_acc / tot_l0) if tot_l0 else 0.0})
            _ = pl0
    # --- W81 paired native bake timing/memory (uninstrumented path) ----------
    timing_summary = {}
    tdata = {}
    for kern in KERNELS:
        tp = results / f"timing-{kern}.json"
        tdata[kern] = {}
        if tp.is_file():
            try:
                tdata[kern] = json.loads(tp.read_text(encoding="utf-8").splitlines()[0])
            except Exception:
                tdata[kern] = {}
        timing_summary[kern] = tdata[kern]
        chk(sanity, f"timing_reps_{kern}",
            tdata[kern].get("kernel") == KERNEL_NAMES[kern] and
            tdata[kern].get("reps") == DIAGNOSTIC["timing_reps"] and
            tdata[kern].get("warmupReps") == DIAGNOSTIC["timing_warmup_reps"] and
            len(tdata[kern].get("seconds", [])) == DIAGNOSTIC["timing_reps"],
            tdata[kern])
    if tdata.get("bil") and tdata.get("guard") and tdata.get("plane"):
        med_b = float(tdata["bil"]["medianSeconds"]); med_g = float(tdata["guard"]["medianSeconds"])
        med_p = float(tdata["plane"]["medianSeconds"])
        min_b = float(tdata["bil"]["minSeconds"]); min_g = float(tdata["guard"]["minSeconds"])
        min_p = float(tdata["plane"]["minSeconds"])
        med_ratio = med_p / med_b if med_b > 0 else 9.9
        min_ratio = min_p / min_b if min_b > 0 else 9.9
        med_ratio_g = med_g / med_b if med_b > 0 else 9.9
        ws_b = int(tdata["bil"].get("peakWorkingSetBytes", 0))
        ws_g = int(tdata["guard"].get("peakWorkingSetBytes", 0))
        ws_p = int(tdata["plane"].get("peakWorkingSetBytes", 0))
        ws_ok = ws_p <= ws_b * (1.0 + DIAGNOSTIC["timing_peak_ws_fraction_max"]) + DIAGNOSTIC["timing_peak_ws_abs_bytes_max"]
        chk(diagnostic, "timing_cost_bounded",
            med_ratio <= DIAGNOSTIC["timing_median_ratio_max"] and
            min_ratio <= DIAGNOSTIC["timing_min_ratio_max"] and ws_ok,
            {"medianBil": med_b, "medianGuard": med_g, "medianPlane": med_p,
             "medianRatio": med_ratio, "medianRatioGuard(control)": med_ratio_g,
             "minBil": min_b, "minGuard": min_g, "minPlane": min_p, "minRatio": min_ratio,
             "peakWsBil": ws_b, "peakWsGuard": ws_g, "peakWsPlane": ws_p, "peakWsOk": bool(ws_ok)})
    else:
        chk(diagnostic, "timing_cost_bounded", False, {"missing": "timing-{bil,guard,plane}.json"})

    # --- guard fixture/spec sanity: categories exercised, alpha, background ----
    chk(sanity, "guard_spec_margin",
        all(abs(runs[k]["probe"].get("guardSpec", {}).get("marginRelative", -1) -
                DIAGNOSTIC["guard_margin_relative"]) <= 0.0 for k in KERNELS) and
        all(runs[k]["probe"].get("guardSpec", {}).get("kernelId") ==
            {"bil": 0, "guard": 1, "plane": 2}[k] for k in KERNELS),
        {k: runs[k]["probe"].get("guardSpec") for k in KERNELS})
    chk(sanity, "plane_spec_tol",
        all(abs(runs[k]["probe"].get("guardSpec", {}).get("planeTolRel", -1) -
                DIAGNOSTIC["plane_tol_rel"]) <= 0.0 for k in KERNELS) and
        all(abs(runs[k]["probe"].get("guardSpec", {}).get("planeMinSinTriangle", -1) -
                DIAGNOSTIC["plane_min_sin_triangle"]) <= 0.0 for k in KERNELS) and
        all(abs(runs[k]["probe"].get("guardSpec", {}).get("planeMinRayCos", -1) -
                DIAGNOSTIC["plane_min_ray_cos"]) <= 0.0 for k in KERNELS),
        {k: runs[k]["probe"].get("guardSpec") for k in KERNELS})
    chk(sanity, "source_alpha_opaque_everywhere",
        all(runs[k]["probe"].get("sourceAlpha", {}).get("nonOpaque") == 0 and
            runs[k]["probe"].get("sourceAlpha", {}).get("checked", 0) > 0 for k in KERNELS),
        {k: runs[k]["probe"].get("sourceAlpha") for k in KERNELS})
    chk(sanity, "background_textured_contrasting",
        bil_probe.get("background", {}).get("uncoveredChecked", 0) > 0 and
        bil_probe.get("background", {}).get("distinctQuantized", 0) >= 8 and
        bil_probe.get("background", {}).get("allIn01") is True,
        bil_probe.get("background"))
    chk(sanity, "stress_component_present",
        (abs(params.get("stressDx", 0.0)) + abs(params.get("stressDy", 0.0)) +
         abs(params.get("stressDz", 0.0))) > 0 and
        bil_probe.get("stress", {}).get("component") == 2,
        {**bil_probe.get("stress", {}),
         "dx": params.get("stressDx"), "dy": params.get("stressDy"), "dz": params.get("stressDz")})
    chk(sanity, "near_pair_step_within_margin",
        DIAGNOSTIC["near_pair_dz_abs_min"] <= abs(params.get("nearFgDz", 0.0)) <=
        DIAGNOSTIC["near_pair_dz_abs_max"],
        {"nearFgDz": params.get("nearFgDz"),
         "note": "camera-z step < 2% at fixture depths (>= ~4 units)"})
    # Synthetic controls: every guard category exercised on fabricated arrays
    # with exact bilinear (fallback) / CR (accept) equality.
    ctl = bil_probe.get("guardControls", {})
    ctl_expect = {"accept": (1, "diffVsCr"), "tapInvalid": (4, "diffVsBil"),
                  "tapBadDepth": (5, "diffVsBil"), "tapBadDepthNaN": (5, "diffVsBil"),
                  "tapNear": (6, "diffVsBil"), "tapFar": (7, "diffVsBil"),
                  "noDepth": (3, "diffVsBil"), "border": (2, "diffVsBil")}
    ctl_ok = all(k in ctl and ctl[k].get("ok") is True and ctl[k].get("cat") == cat and
                 ctl[k].get(eq_key, 1.0) == 0.0 for k, (cat, eq_key) in ctl_expect.items())
    chk(sanity, "guard_synthetic_category_controls", ctl_ok, ctl)
    # Synthetic plane controls: sloped coplanar accept (exact CR), invalid /
    # NaN / near / far / no-depth / border / degenerate-plane fallbacks
    # (exact bilinear, categories 4/5/6/7/3/2/9).
    pctl = bil_probe.get("guardControls", {}).get("planeControls", {})
    pctl_expect = {"acceptSloped": (1, "diffVsCr"), "tapInvalid": (4, "diffVsBil"),
                   "tapBadDepthNaN": (5, "diffVsBil"), "planeNear": (6, "diffVsBil"),
                   "planeFar": (7, "diffVsBil"), "noDepth": (3, "diffVsBil"),
                   "border": (2, "diffVsBil"), "uncertainDegenerate": (9, "diffVsBil")}
    pctl_ok = all(k in pctl and pctl[k].get("ok") is True and pctl[k].get("cat") == cat and
                  pctl[k].get(eq_key, 1.0) == 0.0 for k, (cat, eq_key) in pctl_expect.items())
    chk(sanity, "plane_synthetic_category_controls", pctl_ok, pctl)
    # Real-candidate fallback prevalence + missing-depth control (guard run).
    for pat in PATTERNS:
        for src in SOURCES:
            g = guard_probe["patterns"][pat]["sources"][src]["replication"].get("guard", {})
            chk(sanity, f"guard_fallbacks_exercised_{pat}_{src}",
                g.get("accepted", 0) > 0 and g.get("fallbackBorder", 0) > 0 and
                g.get("fallbackTapInvalid", 0) > 0 and g.get("fallbackTapNear", 0) > 0 and
                g.get("fallbackTapFar", 0) > 0 and
                g.get("fallbackDiffVsBilMax", 1.0) == 0.0 and
                g.get("acceptedDiffVsCrMax", 1.0) == 0.0 and
                g.get("missingDepthChecked", 0) > 0 and
                g.get("missingDepthMaxDiff", 1.0) == 0.0,
                g)
    # Real-candidate plane fallback prevalence + missing-depth control.
    for pat in PATTERNS:
        for src in SOURCES:
            pl = plane_probe["patterns"][pat]["sources"][src]["replication"].get("plane", {})
            chk(sanity, f"plane_fallbacks_exercised_{pat}_{src}",
                pl.get("accepted", 0) > 0 and pl.get("fallbackBorder", 0) > 0 and
                pl.get("fallbackTapInvalid", 0) > 0 and pl.get("fallbackPlaneNear", 0) > 0 and
                pl.get("fallbackPlaneFar", 0) > 0 and
                pl.get("fallbackDiffVsBilMax", 1.0) == 0.0 and
                pl.get("acceptedDiffVsCrMax", 1.0) == 0.0 and
                pl.get("missingDepthChecked", 0) > 0 and
                pl.get("missingDepthMaxDiff", 1.0) == 0.0,
                pl)

    # --- W72 absolute gates per kernel (unchanged thresholds) --------------------
    def w72_for_kernel(kern):
        checks = {}
        ssim_by = {}
        for pat in PATTERNS:
            lum_s, lum_t = [], []
            for vi, v in enumerate(views):
                lum_s.append(lum_of(sampled[(kern, pat, "prodPNG_point")][vi])[v["interior"]])
                lum_t.append(lum_of(cont_srgb[pat][vi])[v["interior"]])
            ssim_by[pat] = pooled_global_ssim(lum_s, lum_t)
        for pat in PATTERNS:
            mm = runs[kern]["probe"]["patterns"][pat]["sources"]["point"]["metrics"]
            ext = pattern_results[pat]["kernels"][kern]["variants"]["prodPNG_point"]
            def ac(label, ok, detail, seam_samples=None):
                if seam_samples is not None and seam_samples == 0:
                    checks[label] = {"ok": None, "status": "vacuous", "detail": detail}
                else:
                    checks[label] = {"ok": bool(ok), "status": "pass" if ok else "fail", "detail": detail}
            ac(f"w72_{pat}_coverage",
               mm["coverageOfTriangleTexels"] >= W72_ABSOLUTE["coverage_of_triangle_texels_min"],
               mm["coverageOfTriangleTexels"])
            ac(f"w72_{pat}_leakage_zero",
               mm["leakedTexels"] <= W72_ABSOLUTE["leaked_texels_max"], mm["leakedTexels"])
            ac(f"w72_{pat}_sharpness",
               mm["sharpnessRatio"] >= W72_ABSOLUTE["sharpness_min"], mm["sharpnessRatio"])
            if mm["seamSamples"] == 0:
                ac(f"w72_{pat}_seam", False,
                   {"seamErrorMean": mm["seamErrorMean"], "seamSamples": mm["seamSamples"],
                    "note": "vacuous: zero seam pairs"}, seam_samples=mm["seamSamples"])
            else:
                ac(f"w72_{pat}_seam", mm["seamErrorMean"] <= W72_ABSOLUTE["seam_mean_max"],
                   {"seamErrorMean": mm["seamErrorMean"], "seamSamples": mm["seamSamples"]})
            ac(f"w72_{pat}_distortion",
               max(mm["distortionMax"], runs[kern]["probe"]["atlas"]["maxDistortion"]) <=
               W72_ABSOLUTE["distortion_max"],
               {"metrics": mm["distortionMax"], "atlas": runs[kern]["probe"]["atlas"]["maxDistortion"]})
            ac(f"w72_{pat}_psnr", ext["interior"]["psnr"] >= W72_ABSOLUTE["heldout_psnr_min_db"],
               ext["interior"]["psnr"])
            ac(f"w72_{pat}_ssim", ssim_by[pat] >= W72_ABSOLUTE["heldout_ssim_min"], ssim_by[pat])
            ac(f"w72_{pat}_mae", ext["interior"]["mae"] <= W72_ABSOLUTE["heldout_mae_max"],
               ext["interior"]["mae"])
            ac(f"w72_{pat}_holes_zero",
               ext["holesInterior"] <= W72_ABSOLUTE["heldout_holes_max"], ext["holesInterior"])
            ac(f"w72_{pat}_winding",
               winding_by_variant[(kern, pat, "prodPNG_point")] >= W72_ABSOLUTE["winding_agreement_min"],
               winding_by_variant[(kern, pat, "prodPNG_point")])
        return checks, ssim_by

    w72_bil, ssim_bil = w72_for_kernel("bil")
    w72_guard, ssim_guard = w72_for_kernel("guard")
    w72_plane, ssim_plane = w72_for_kernel("plane")
    for pat in PATTERNS:
        pattern_results[pat]["ssimProdPointBil"] = ssim_bil[pat]
        pattern_results[pat]["ssimProdPointGuard"] = ssim_guard[pat]
        pattern_results[pat]["ssimProdPointPlane"] = ssim_plane[pat]

    # --- diagnostic gates: attribution + nonregression ---------------------------
    for pat in PATTERNS:
        for kern in KERNELS:
            total_mse = pattern_results[pat]["kernels"][kern]["variants"]["prodPNG_point"]["interior"]["mse"]
            quant = max(chains[pat][kern]["quantMseIdeal"], chains[pat][kern]["quantMseProdPoint"])
            chk(diagnostic, f"quant_negligible_{kern}_{pat}",
                total_mse <= 0 or quant <= max(
                    DIAGNOSTIC["quant_mse_fraction_max"] * total_mse,
                    DIAGNOSTIC["quant_mse_abs_max"]),
                {"quantMse": quant, "totalMse": total_mse,
                 "fraction": (quant / total_mse if total_mse > 0 else 0.0)})
    # Attribution (sine): the PLANE kernel recovers amplitude/PSNR; source
    # L0 MSE drops. The W79 guard and unconditional CR arms are reported
    # controls only (their sine values ride in pattern_results/paired_l0).
    chk(diagnostic, "sine_plane_amp_gain",
        min_amp("sine", "plane", "prodF_point") >= min_amp("sine", "bil", "prodF_point") +
        DIAGNOSTIC["sine_plane_amp_gain_min"],
        {"bilMinAmp": min_amp("sine", "bil", "prodF_point"),
         "planeMinAmp": min_amp("sine", "plane", "prodF_point"),
         "guardMinAmp(control)": min_amp("sine", "guard", "prodF_point")})
    chk(diagnostic, "sine_plane_amp_floor",
        min_amp("sine", "plane", "prodF_point") >= DIAGNOSTIC["sine_plane_amp_floor_min"],
        {"planeMinAmp": min_amp("sine", "plane", "prodF_point")})
    chk(diagnostic, "sine_plane_psnr_gain",
        pattern_results["sine"]["kernels"]["plane"]["variants"]["prodPNG_point"]["interior"]["psnr"] >=
        pattern_results["sine"]["kernels"]["bil"]["variants"]["prodPNG_point"]["interior"]["psnr"] +
        DIAGNOSTIC["sine_plane_psnr_gain_min_db"],
        {"bilPsnr": pattern_results["sine"]["kernels"]["bil"]["variants"]["prodPNG_point"]["interior"]["psnr"],
         "planePsnr": pattern_results["sine"]["kernels"]["plane"]["variants"]["prodPNG_point"]["interior"]["psnr"],
         "guardPsnr(control)": pattern_results["sine"]["kernels"]["guard"]["variants"]["prodPNG_point"]["interior"]["psnr"]})
    chk(diagnostic, "sine_plane_source_l0_mse",
        paired_l0["sine"]["point"]["ratioPlaneOverBilTrim95"] <= DIAGNOSTIC["sine_plane_l0_mse_ratio_max"],
        paired_l0["sine"]["point"])
    chk(diagnostic, "sine_ideal_representation_ok",
        min_amp("sine", "bil", "idealF") >= DIAGNOSTIC["sine_ideal_amp_min"] and
        pattern_results["sine"]["kernels"]["bil"]["variants"]["idealF"]["interior"]["psnr"] >=
        DIAGNOSTIC["sine_ideal_psnr_min_db"],
        {"minAmpRatio": min_amp("sine", "bil", "idealF"),
         "idealFPsnr": pattern_results["sine"]["kernels"]["bil"]["variants"]["idealF"]["interior"]["psnr"]})
    # Nonregression per pattern for the plane candidate vs bilinear
    # (GLB interior/band incl. the frozen -0.50 dB band bound, holes, seam,
    # leakage). Guard/CR controls are reported in the summary.
    for pat in PATTERNS:
        bil_v = pattern_results[pat]["kernels"]["bil"]["variants"]["prodPNG_point"]
        grd_v = pattern_results[pat]["kernels"]["plane"]["variants"]["prodPNG_point"]
        psnr_ok = grd_v["interior"]["psnr"] >= bil_v["interior"]["psnr"] - \
            DIAGNOSTIC["nonreg_psnr_loss_max_db"]
        perfect_ok = (grd_v["interior"]["mse"] <= bil_v["interior"]["mse"] +
                      DIAGNOSTIC["nonreg_psnr_abs_mse_max"] and
                      grd_v["interior"]["psnr"] >= DIAGNOSTIC["nonreg_psnr_perfect_min_db"])
        chk(diagnostic, f"nonreg_psnr_{pat}", psnr_ok or perfect_ok,
            {"bil": bil_v["interior"]["psnr"], "plane": grd_v["interior"]["psnr"],
             "bilMse": bil_v["interior"]["mse"], "guardMse": grd_v["interior"]["mse"],
             "viaPerfectClause": bool(perfect_ok and not psnr_ok)})
        chk(diagnostic, f"nonreg_mae_{pat}",
            grd_v["interior"]["mae"] <= bil_v["interior"]["mae"] * DIAGNOSTIC["nonreg_mae_factor"] +
            DIAGNOSTIC["nonreg_mae_abs_max"],
            {"bil": bil_v["interior"]["mae"], "plane": grd_v["interior"]["mae"]})
        chk(diagnostic, f"nonreg_band_{pat}",
            grd_v["band"]["psnr"] >= bil_v["band"]["psnr"] - DIAGNOSTIC["nonreg_band_psnr_loss_max_db"],
            {"bilBandPsnr": bil_v["band"]["psnr"], "planeBandPsnr": grd_v["band"]["psnr"]})
        chk(diagnostic, f"nonreg_holes_{pat}",
            grd_v["holesInterior"] == bil_v["holesInterior"],
            {"bil": bil_v["holesInterior"], "plane": grd_v["holesInterior"]})
        mm_b = runs["bil"]["probe"]["patterns"][pat]["sources"]["point"]["metrics"]
        mm_g = runs["plane"]["probe"]["patterns"][pat]["sources"]["point"]["metrics"]
        chk(diagnostic, f"nonreg_seam_{pat}",
            mm_g["seamErrorMean"] <= mm_b["seamErrorMean"] + DIAGNOSTIC["nonreg_seam_abs_max"],
            {"bilSeamMean": mm_b["seamErrorMean"], "planeSeamMean": mm_g["seamErrorMean"],
             "bilSamples": mm_b["seamSamples"], "planeSamples": mm_g["seamSamples"]})
        chk(diagnostic, f"nonreg_leakage_{pat}",
            mm_g["leakedTexels"] == 0,
            {"bilLeaked": mm_b["leakedTexels"], "planeLeaked": mm_g["leakedTexels"]})
    chk(diagnostic, "fine_plane_contrast_nonreg",
        mean_contrast("fine", "plane", "prodPNG_point") >=
        mean_contrast("fine", "bil", "prodPNG_point") - DIAGNOSTIC["fine_cr_contrast_drop_max"],
        {"bilContrast": mean_contrast("fine", "bil", "prodPNG_point"),
         "planeContrast": mean_contrast("fine", "plane", "prodPNG_point"),
         "guardContrast(control)": mean_contrast("fine", "guard", "prodPNG_point")})
    chk(diagnostic, "edge_plane_edgepsnr_nonreg",
        pattern_results["edge"]["kernels"]["plane"]["edgeBand_prodPNG_point"]["psnr"] >=
        pattern_results["edge"]["kernels"]["bil"]["edgeBand_prodPNG_point"]["psnr"] -
        DIAGNOSTIC["edge_cr_edgepsnr_loss_max_db"],
        {"bilEdgePsnr": pattern_results["edge"]["kernels"]["bil"]["edgeBand_prodPNG_point"]["psnr"],
         "planeEdgePsnr": pattern_results["edge"]["kernels"]["plane"]["edgeBand_prodPNG_point"]["psnr"],
         "guardEdgePsnr(control)": pattern_results["edge"]["kernels"]["guard"]["edgeBand_prodPNG_point"]["psnr"]})
    # Overshoot bounds on ACCEPTED plane reads (pre-clip raw CR values).
    ov_ok, ov_detail = True, {}
    for pat in PATTERNS:
        og = overshoot[pat]["point"]["planeAccepted"]
        frac = overshoot[pat]["point"]["planeOutside01Fraction"]
        ov_detail[pat] = {"outside01Fraction": frac, "maxOutside01": og.get("maxOutside01"),
                          "maxBelowNeigh": og.get("maxBelowNeigh"),
                          "maxAboveNeigh": og.get("maxAboveNeigh"), "stats": og,
                          "crOutside01Fraction(control)": overshoot[pat]["point"]["outside01Fraction"],
                          "guardOutside01Fraction(control)": overshoot[pat]["point"]["guardOutside01Fraction"]}
        ov_ok = ov_ok and frac <= DIAGNOSTIC["overshoot_outside01_fraction_max"] and \
            og.get("maxOutside01", 0.0) <= DIAGNOSTIC["overshoot_max_outside01_max"] and \
            max(og.get("maxBelowNeigh", 0.0), og.get("maxAboveNeigh", 0.0)) <= \
            DIAGNOSTIC["overshoot_max_neigh_max"]
    chk(diagnostic, "overshoot_bounded_plane", ov_ok, ov_detail)

    # --- W81 same-surface ringing isolation (edge pattern, point) -------------
    # Edge-band INTERIOR pixels (analytic truth steps between neighbours) on
    # component 0 (continuous bent main) and component 6 (continuous steep
    # PLANE; the fixture's edge line crosses both by design): any plane loss
    # here is within-surface Catmull-Rom ringing, since the plane guard's
    # accepted taps on these components are same-surface by the crossing
    # gates above. The flat pattern is the matched control: within-surface
    # CR on a constant is exact, so flat-pattern strata losses (gated in the
    # strata loop, esp. c4/c5) isolate cross-surface contamination instead.
    ringing_results = {}
    for comp in (0, 6):
        per_b, per_p, per_g = [], [], []
        n_tot = 0
        for vi, v in enumerate(views):
            rmask = edge_band_masks[vi] & (v["comp"] == comp)
            n_tot += int(np.count_nonzero(rmask))
            per_b.append(mask_metrics(sampled[("bil", "edge", "prodPNG_point")][vi],
                                      cont_srgb["edge"][vi], rmask))
            per_p.append(mask_metrics(sampled[("plane", "edge", "prodPNG_point")][vi],
                                      cont_srgb["edge"][vi], rmask))
            per_g.append(mask_metrics(sampled[("guard", "edge", "prodPNG_point")][vi],
                                      cont_srgb["edge"][vi], rmask))
        mb_r, mp_r, mg_r = pool_metrics(per_b), pool_metrics(per_p), pool_metrics(per_g)
        perfect_r = (mp_r["mse"] <= mb_r["mse"] + DIAGNOSTIC["nonreg_psnr_abs_mse_max"] and
                     mp_r["psnr"] >= DIAGNOSTIC["nonreg_psnr_perfect_min_db"])
        ringing_results[f"c{comp}"] = {
            "count": n_tot, "bilPsnr": mb_r["psnr"], "planePsnr": mp_r["psnr"],
            "guardPsnr(control)": mg_r["psnr"],
            "deltaDb": float(mp_r["psnr"] - mb_r["psnr"]),
            "bilMae": mb_r["mae"], "planeMae": mp_r["mae"]}
        chk(sanity, f"ringing_subset_exercised_c{comp}",
            n_tot >= DIAGNOSTIC["ringing_subset_min"], ringing_results[f"c{comp}"])
        chk(diagnostic, f"ringing_same_surface_c{comp}",
            n_tot >= DIAGNOSTIC["ringing_subset_min"] and
            (mp_r["psnr"] >= mb_r["psnr"] - DIAGNOSTIC["strata_interior_psnr_loss_max_db"]
             or perfect_r),
            ringing_results[f"c{comp}"])

    def count_checks(store):
        total = len(store)
        passed = sum(1 for c in store.values() if c["ok"] is True)
        vacuous = [k for k, c in store.items() if c["status"] == "vacuous"]
        return {"pass": passed, "total": total,
                "assessable": total - len(vacuous), "vacuous": vacuous}

    sanity_ok = all(c["ok"] for c in sanity.values())
    diagnostic_ok = all(c["ok"] for c in diagnostic.values())
    abs_bil = [c for c in w72_bil.values() if c["status"] != "vacuous"]
    abs_guard = [c for c in w72_guard.values() if c["status"] != "vacuous"]
    abs_plane = [c for c in w72_plane.values() if c["status"] != "vacuous"]
    w72_bil_ok = all(c["ok"] for c in abs_bil)
    w72_guard_ok = all(c["ok"] for c in abs_guard)
    w72_plane_ok = all(c["ok"] for c in abs_plane)
    if not sanity_ok:
        kernel_verdict = "FAIL-SANITY"
    elif diagnostic_ok:
        kernel_verdict = "PLANE-CANDIDATE-PASS"
    else:
        kernel_verdict = "PLANE-REJECTED"
    summary = {
        "config": probe_config,
        "verdictSanity": "PASS" if sanity_ok else "FAIL",
        "verdictDiagnostic": "PASS" if (sanity_ok and diagnostic_ok) else "FAIL",
        "verdictKernel": kernel_verdict,
        "verdictW72AbsoluteBil": "PASS" if w72_bil_ok else "FAIL",
        "verdictW72AbsoluteGuard": "PASS" if w72_guard_ok else "FAIL",
        "verdictW72AbsolutePlane": "PASS" if w72_plane_ok else "FAIL",
        "counts": {"sanity": count_checks(sanity),
                   "diagnostic": count_checks(diagnostic),
                   "w72Bil": count_checks(w72_bil),
                   "w72Guard": count_checks(w72_guard),
                   "w72Plane": count_checks(w72_plane)},
        "sanityChecks": sanity,
        "diagnosticChecks": diagnostic,
        "w72BilChecks": w72_bil,
        "w72GuardChecks": w72_guard,
        "w72PlaneChecks": w72_plane,
        "strata": strata_results,
        "worstStrataDeltaDb": worst_strata_delta,
        "crossContamination": cross_results,
        "crossContaminationGuard(control)": cross_guard_results,
        "ringingIsolation": ringing_results,
        "timing": timing_summary,
        "components": list(COMPONENT_NAMES),
        "guardFallback": {pat: {src: guard_probe["patterns"][pat]["sources"][src]["replication"].get("guard", {})
                                for src in SOURCES} for pat in PATTERNS},
        "planeFallback": {pat: {src: plane_probe["patterns"][pat]["sources"][src]["replication"].get("plane", {})
                                for src in SOURCES} for pat in PATTERNS},
        "guardCategoryCounts": guard_category_counts,
        "planeCategoryCounts": plane_category_counts,
        "masks": {"hash": masks["hash"], "counts": masks["counts"],
                  "frozenHash": frozen_masks.get("hash")},
        "nyquist": nyq,
        "depthDiag": {kern: runs[kern]["probe"]["depthDiag"] for kern in KERNELS},
        "patterns": pattern_results,
        "texel": texel_results,
        "chains": chains,
        "pairedL0": paired_l0,
        "overshoot": overshoot,
        "replication": {kern: {pat: {src: runs[kern]["probe"]["patterns"][pat]["sources"][src]["replication"]
                                      for src in SOURCES} for pat in PATTERNS} for kern in KERNELS},
        "seamEffect": {kern: {pat: {src: runs[kern]["probe"]["patterns"][pat]["sources"][src]["seamEffect"]
                                     for src in SOURCES} for pat in PATTERNS} for kern in KERNELS},
        "bakeStats": {kern: {pat: {src: {"prod": runs[kern]["probe"]["patterns"][pat]["sources"][src]["prodBakeStats"],
                                          "noSeam": runs[kern]["probe"]["patterns"][pat]["sources"][src]["noSeamBakeStats"]}
                                    for src in SOURCES} for pat in PATTERNS} for kern in KERNELS},
        "metrics": {kern: {pat: {src: runs[kern]["probe"]["patterns"][pat]["sources"][src]["metrics"]
                                  for src in SOURCES} for pat in PATTERNS} for kern in KERNELS},
        "glb": {f"{kern}/{pat}/{vname}": {"sha256": glbs[(kern, pat, vname)]["sha256"],
                                          "bytes": len(glbs[(kern, pat, vname)]["bytes"]),
                                          "pngSha256": glbs[(kern, pat, vname)]["png_sha256"],
                                          "path": glbs[(kern, pat, vname)]["path"]}
                for kern, pat, vname, _info in variant_defs},
        "inputHash": {"bil": bil_probe.get("inputHash"),
                      "guard": guard_probe.get("inputHash"),
                      "plane": plane_probe.get("inputHash")},
        "externalSeconds": round(time.time() - t0, 3),
    }
    out_path = results / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8", newline="\n")
    print(f"[external] sanity={summary['verdictSanity']} diagnostic={summary['verdictDiagnostic']} "
          f"kernel={kernel_verdict} w72bil={summary['verdictW72AbsoluteBil']} "
          f"w72guard={summary['verdictW72AbsoluteGuard']} w72plane={summary['verdictW72AbsolutePlane']} "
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
        launches.append(build_probe(root, results, tmp_root / "build-bil",
                                    build_dir_name="build-probe-bil", kernel="bil"))
        launches.append(build_probe(root, results, tmp_root / "build-guard",
                                    build_dir_name="build-probe-guard", kernel="guard"))
        launches.append(build_probe(root, results, tmp_root / "build-plane",
                                    build_dir_name="build-probe-plane", kernel="plane"))
        ok = all(x["rc"] == 0 for x in launches)
        append_stage(root, results, stage, launches, extra={"passed": ok})
        return 0 if ok else 2

    require_stage(root, results, "build-probe")

    if stage == "run-probe":
        for kern in KERNELS:
            exe = root / f"build-probe-{kern}" / f"w81_probe_{kern}.exe"
            run_dir = results / f"run-{kern}"
            run_dir.mkdir(parents=True, exist_ok=True)
            e = run_launch(root, results, f"probe:{kern}",
                           [str(exe), "--config", args.probe_config,
                            "--outdir", run_dir.as_posix()],
                           cwd=run_dir, tmp_root=run_dir / "tmp",
                           save_stdout=run_dir / "stdout.txt")
            launches.append(e)
            out_file = run_dir / "stdout.txt"
            first = ""
            if out_file.is_file():
                lines = out_file.read_text(encoding="utf-8", newline="").splitlines()
                first = lines[0] if lines else ""
            (results / f"probe-{kern}.json").write_text(first + "\n", encoding="utf-8", newline="\n")
        ok = all(x["rc"] == 0 for x in launches)
        append_stage(root, results, stage, launches, extra={"passed": ok})
        return 0 if ok else 2

    require_stage(root, results, "run-probe")

    if stage == "run-timing":
        for kern in KERNELS:
            exe = root / f"build-probe-{kern}" / f"w81_probe_{kern}.exe"
            run_dir = results / f"timing-{kern}"
            run_dir.mkdir(parents=True, exist_ok=True)
            e = run_launch(root, results, f"timing:{kern}",
                           [str(exe), "--config", args.probe_config, "--timing-only",
                            "--outdir", run_dir.as_posix()],
                           cwd=run_dir, tmp_root=run_dir / "tmp",
                           save_stdout=run_dir / "stdout.txt")
            launches.append(e)
            out_file = run_dir / "stdout.txt"
            first = ""
            if out_file.is_file():
                lines = out_file.read_text(encoding="utf-8", newline="").splitlines()
                first = lines[0] if lines else ""
            (results / f"timing-{kern}.json").write_text(first + "\n", encoding="utf-8", newline="\n")
        ok = all(x["rc"] == 0 for x in launches)
        append_stage(root, results, stage, launches, extra={"passed": ok})
        return 0 if ok else 2

    require_stage(root, results, "run-timing")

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
                            "verdictKernel": summary.get("verdictKernel") if summary else None,
                            "verdictW72AbsoluteBil": summary.get("verdictW72AbsoluteBil")
                            if summary else None,
                            "verdictW72AbsoluteGuard": summary.get("verdictW72AbsoluteGuard")
                            if summary else None,
                            "verdictW72AbsolutePlane": summary.get("verdictW72AbsolutePlane")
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
        # W81: preserve the per-kernel timing provenance in summary["timing"]
        # (written by the external stage) and record launch wall-clock totals
        # separately -- W80's finalize overwrote summary["timing"] instead.
        summary["launchTiming"] = {"launchCount": len(all_launches), "totalSeconds": total,
                                   "slowestLaunch": slowest}
        (results / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        append_stage(root, results, stage, launches,
                     extra={"passed": True, "verdictDiagnostic": summary["verdictDiagnostic"],
                            "verdictKernel": summary["verdictKernel"],
                            "verdictW72AbsoluteBil": summary["verdictW72AbsoluteBil"],
                                                        "verdictW72AbsoluteGuard": summary.get("verdictW72AbsoluteGuard"),
                            "verdictW72AbsolutePlane": summary.get("verdictW72AbsolutePlane")})
        entries = []
        for path in sorted(results.rglob("*")):
            if path.is_file() and path.name != "SHA256SUMS":
                entries.append((path.relative_to(results).as_posix(), sha256_file(path)))
        sums = "".join(f"{h}  {rel}\n" for rel, h in entries)
        (results / "SHA256SUMS").write_bytes(sums.encode("utf-8"))
        verified = sum(1 for rel, h in entries if sha256_file(results / rel) == h)
        print(f"[finalize] SHA256SUMS entries={len(entries)} verified={verified} "
              f"diagnostic={summary['verdictDiagnostic']} kernel={summary['verdictKernel']} "
              f"w72bil={summary['verdictW72AbsoluteBil']} "
              f"w72guard={summary.get('verdictW72AbsoluteGuard')} w72plane={summary.get('verdictW72AbsolutePlane')}")
        return 0

    print(f"ABORT unknown stage {stage}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
