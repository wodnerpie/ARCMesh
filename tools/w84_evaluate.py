#!/usr/bin/env python3
"""W84 evaluator (evaluation only): fail-closed staged qualification of
the W84 projected-footprint candidate vs production bilinear and the
frozen W82 six-hop connectivity control. Three kernel arms built from
one probe source: bil (production bake, kernelId 0), conn (frozen W82
overlay, kernelId 3), fp (W84 footprint overlay from
tools/w84_gen_overlay.py, kernelId 4). Nine co-located tessellation
variants (separate scenes, identical panel centre/size/cameras/atlas
density, exact subdivisions isolating tessellation + diagonal) share
17 components per scene.

Reuse by reference: GLB decoding, matched masks, metrics, stage
receipts/launches, source lists and W72 thresholds are imported from
tools/w81_evaluate.py unchanged; the raster-check stage is imported
from tools/w82_evaluate.py unchanged. See
Docs/07_validation/w84_preregistration.md.

Stages, each refusing to rerun (single run per root):
  preflight | raster-check | build-probe | run-probe | run-timing
  | external | finalize
`build-probe-raw` is pre-freeze tooling only (bilinear probe,
geometry-only canonical GLBs for freezing matched-mask hashes).

Usage:
  python tools/w84_evaluate.py --root D:/ARCMesh/W84-... --stage preflight
Exit: 0 stage completed, 2 abort (preflight mismatch / failure / rerun).
"""
import argparse
import json
import math
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w81_evaluate as E  # noqa: E402  (W81 harness reused by reference)
import w82_evaluate as E82  # noqa: E402  (W82 raster-check reused by reference)

REPO = E.REPO
sha256_file = E.sha256_file
read_stages = E.read_stages
append_stage = E.append_stage
run_launch = E.run_launch
require_stage = E.require_stage
refuse_if_done = E.refuse_if_done
compute_masks = E.compute_masks
glb_geometry = E.glb_geometry
mask_metrics = E.mask_metrics
pool_metrics = E.pool_metrics
predicted_png_byte = E.predicted_png_byte
read_bin = E.read_bin
W72_ABSOLUTE = E.W72_ABSOLUTE
CL_FLAGS = E.CL_FLAGS
CL_LIBS = E.CL_LIBS
VCVARS = E.VCVARS

W84_TOOLS = ["tools/w84_probe.cpp", "tools/w84_evaluate.py", "tools/w84_freeze.py",
             "tools/w84_gen_overlay.py", "tools/w82_gen_overlay.py",
             "tools/w82_evaluate.py", "tools/w82_raster_check.cpp",
             "tools/w81_evaluate.py", "tools/w79_gen_overlay.py"]
PREREG = "Docs/07_validation/w84_preregistration.md"
KERNELS = ("bil", "conn", "fp")
KERNEL_NAMES = {"bil": "bilinear-prod",
                "conn": "connectivityguarded-catmullrom-overlay",
                "fp": "footprintguarded-catmullrom-overlay"}
KERNEL_IDS = {"bil": 0, "conn": 3, "fp": 4}
PATTERNS = ("sine", "fine", "smooth", "edge", "flat")
SOURCES = ("point",)
# Variant order = probe build order (frozen).
VARIANTS = [
    {"name": "plane_sub0_diagA", "kind": "plane", "subdiv": 0, "flip": False},
    {"name": "plane_sub1_diagA", "kind": "plane", "subdiv": 1, "flip": False},
    {"name": "plane_sub2_diagA", "kind": "plane", "subdiv": 2, "flip": False},
    {"name": "plane_sub2_diagB", "kind": "plane", "subdiv": 2, "flip": True},
    {"name": "plane_sub3_diagA", "kind": "plane", "subdiv": 3, "flip": False},
    {"name": "curved_sub0", "kind": "curved", "subdiv": 0, "flip": False},
    {"name": "curved_sub1", "kind": "curved", "subdiv": 1, "flip": False},
    {"name": "curved_sub2", "kind": "curved", "subdiv": 2, "flip": False},
    {"name": "curved_sub3", "kind": "curved", "subdiv": 3, "flip": False},
]
VARIANT_NAMES = [v["name"] for v in VARIANTS]
# Component 0 is the variant panel (name varies per variant scene).
COMPONENT_NAMES = [
    "<variant>", "cont_curved", "cont_planar",
    "slit_sub_upper", "slit_sub_bridge", "slit_sub_lower",
    "slit_wide_upper", "slit_wide_bridge", "slit_wide_lower",
    "close_back", "close_front",
    "curl_lower", "curl_facet1", "curl_facet2", "curl_upper",
    "disc_back", "disc_front",
]
PART_TABLE = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 11, 11, 14, 15, 16]
# Bridges (4, 7) are topological devices and curl facets (12, 13) are
# foreshortened transition quads: recorded, no minima, no strata gate
# (exercised through crossing/oracle checks instead).
EXCLUDED_STRATA = (4, 7, 12, 13)
# Slit bands/bridges: probe acceptedCrossAny counts bridge-surface taps
# as foreign; the segment oracle (bridge-continuity classification) is
# the cross gate for these components instead.
SLIT_COMPONENTS = (3, 4, 5, 6, 7, 8)
STRATA_MINIMA = {
    0: {"interior": 75, "band": 40}, 1: {"interior": 75, "band": 40},
    2: {"interior": 75, "band": 40},
    3: {"interior": 60, "band": 40}, 4: {"interior": 0, "band": 0},
    5: {"interior": 60, "band": 40},
    6: {"interior": 60, "band": 40}, 7: {"interior": 0, "band": 0},
    8: {"interior": 60, "band": 40},
    9: {"interior": 10, "band": 30}, 10: {"interior": 75, "band": 40},
    11: {"interior": 30, "band": 30}, 12: {"interior": 0, "band": 0},
    13: {"interior": 0, "band": 0}, 14: {"interior": 0, "band": 10},
    15: {"interior": 80, "band": 40}, 16: {"interior": 80, "band": 40},
}
DENOMINATORS = {"prospective": {"bake_views": 6, "held_views": 3, "variants": 9},
                "dev": {"bake_views": 6, "held_views": 3, "variants": 9}}
# Retained W83 thresholds (values unchanged) applied to the fp candidate;
# conn_* constants are the frozen control spec (sanity).
DIAGNOSTIC = {
    "field_formula_max_abs": 1e-6,
    "prod_depth_max_rel_max": 1e-5,
    "replication_max_abs": 1e-6,
    "sine_nyquist_factor": 0.75,
    "sine_fp_amp_gain_min": 0.02,
    "sine_fp_amp_floor_min": 0.93,
    "sine_fp_psnr_gain_min_db": 1.0,
    "sine_fp_l0_mse_ratio_max": 0.60,
    "conn_max_hops": 6,
    "conn_min_normal_dot": 0.7660444431189780364,
    "conn_min_sin_triangle": 1e-3,
    "fp_sharp_dot": 0.8660254037844386,
    "fp_min_sin_triangle": 1e-3,
    "fp_rect_margin_px": 0.25,
    "fp_clip_z": 0.01,
    "fp_subdiv_px": 1.0,
    "fp_max_subdiv": 1024,
    "fp_pooled_accept_min": 0.05,
    "tess_panel_accept_min": 0.35,
    "cross_accepted_fraction_max": 0.02,
    "strata_band_psnr_loss_max_db": 0.50,
    "strata_interior_psnr_loss_max_db": 0.50,
    "strata_mae_factor": 1.25,
    "strata_mae_abs_max": 0.002,
    "nonreg_psnr_abs_mse_max": 2e-5,
    "nonreg_psnr_perfect_min_db": 40.0,
    "overshoot_outside01_fraction_max": 0.05,
    "overshoot_max_outside01_max": 0.30,
    "timing_median_ratio_max": 2.0,
    "timing_min_ratio_max": 2.0,
    "timing_peak_ws_fraction_max": 0.25,
    "timing_peak_ws_abs_bytes_max": 33554432,
    "oracle_views": [0, 1, 2],
    "oracle_variants": ["plane_sub0_diagA", "plane_sub2_diagA", "curved_sub3"],
    "oracle_cap_per_category_view": 24,
    "oracle_min_pooled": 16,
    "oracle_min_single_view": 8,
    "oracle_segment_steps": 17,
    "oracle_cross_segment_max": 0.02,
    "oracle_clean_segment_max": 0.02,
}
EXPECTED_CONN_OVERLAY_SHA256 = "334f9693422cff2f68af8e567c2b81fc7625fb1d04325a9dc4d03a64cd85fbe1"
EXPECTED_RASTER_OVERLAY_SHA256 = "5f089556337a8ba03280e955bca495a4239ed50ef2945857c03d42e58c7921dd"
EXPECTED_PROD_BAKE_SHA256 = "4e4554ff77659de7ef498f8c6be53279f4df80fae607f11b3110568771a5a16c"
EXPECTED_PROD_RASTER_SHA256 = "557c617bf5f9aa5acd79deadace78f684b214c91cadc326efee77e6ebb532caf"


def field_rgb(world, component, pattern, params):
    """W84 field formula: W81 sine/smooth/edge/fine (no inversions), flat
    from the probe params table (single source of truth, hash-bound)."""
    x, y, z = world[..., 0], world[..., 1], world[..., 2]
    if pattern == "flat":
        table = np.array(params["flatTable"], dtype=np.float64)
        comp = np.asarray(component)
        idx = np.clip(comp.astype(np.int64), 0, len(table) - 1)
        out = table[idx]
        return np.where((comp < 0)[..., None], 0.5, out).astype(np.float64)
    if pattern == "sine":
        chans = []
        for c in range(3):
            phase = 2.0 * np.pi * (params["sineFx"][c] * x + params["sineFy"][c] * y) \
                + params["sinePhase"][c]
            chans.append(0.5 + params["sineAmp"] * np.sin(phase))
        return np.stack(chans, axis=-1)
    if pattern == "smooth":
        chans = []
        for c in range(3):
            phase = 2.0 * np.pi * (params["smoothFx"][c] * x + params["smoothFy"][c] * y) \
                + params["smoothPhase"][c]
            chans.append(0.5 + params["smoothAmp"] * np.sin(phase))
        return np.stack(chans, axis=-1)
    if pattern == "edge":
        d1 = x + params["edgeTilt"] * y - params["edgeOffset"]
        d2 = y - 0.30 * x + 0.10
        return np.stack([np.where(d1 > 0, 0.92, 0.08),
                         np.where(d1 > 0, 0.08, 0.92),
                         np.where(d2 > 0, 0.85, 0.15)], axis=-1)
    # fine
    fx_, fy_ = params["fineX"], params["fineY"]
    chans = []
    for channel in range(3):
        off = 0.37 * channel - (0.29 if channel == 1 else 0.0)
        cellx = np.floor((x + 3.0 + off) * fx_).astype(np.int64).astype(np.uint64)
        celly = np.floor((y + 3.0 - off) * fy_).astype(np.int64).astype(np.uint64)
        cellz = np.floor((z + 3.0 + 0.13 * channel) * fx_ * 0.7).astype(np.int64).astype(np.uint64)
        hh = E.splitmix_np(cellx * np.uint64(0x9E3779B97F4A7C15) ^
                           celly * np.uint64(0xC2B2AE3D27D4EB4F) ^
                           cellz * np.uint64(0x165667B19E3779F9) ^
                           np.uint64(channel + 1) * np.uint64(0x27D4EB2F165667C5))
        chans.append(0.08 + 0.84 * (hh >> np.uint64(11)).astype(np.float64) / 9007199254740992.0)
    return np.stack(chans, axis=-1)


def prod_source_files():
    return E.prod_source_files()


def required_files():
    files = {}
    for rel in W84_TOOLS + prod_source_files() + [PREREG]:
        files[Path(rel).as_posix()] = REPO / rel
    return files


def expected_config(root, probe_config):
    return {
        "root": Path(root).as_posix(),
        "probe_config": probe_config,
        "raster": "production src/geometry/raster.cpp (integer pixel centres); "
                  "probe/raster-check builds link the additive W82 ID raster "
                  "overlay (proven byte-identical depth/coverage by the "
                  "raster-check stage)",
        "compiler": "MSVC cl via VS2022 vcvars64, " + CL_FLAGS,
        "w72_absolute": dict(W72_ABSOLUTE),
        "diagnostic": dict(DIAGNOSTIC),
        "denominators": DENOMINATORS[probe_config],
        "patterns": list(PATTERNS),
        "sources": list(SOURCES),
        "kernels": list(KERNELS),
        "kernel_names": dict(KERNEL_NAMES),
        "variants": [dict(v) for v in VARIANTS],
        "components": list(COMPONENT_NAMES),
        "part_table": list(PART_TABLE),
        "strata_minima": {str(k): dict(v) for k, v in STRATA_MINIMA.items()},
        "overlay": "overlay/bake_conn.cpp + overlay/bake_fp.cpp + "
                   "overlay/raster_id.cpp + overlay headers (frozen W82 "
                   "conn/raster byte-verified; W84 fp generated by "
                   "tools/w84_gen_overlay.py); all hash-bound at freeze",
        "stages": ["preflight", "raster-check", "build-probe", "run-probe",
                   "run-timing", "external", "finalize"],
    }


def _geometry_paths(root, variant_name):
    geo_dir = Path(root) / "geometry" / variant_name
    return geo_dir / "canonical.glb", geo_dir / "geometry.json"


def _check_masks_minima(root, prereg, details):
    """Recompute per-variant masks; compare to frozen (prospective) and
    enforce strata minima. Returns problem list."""
    problems = []
    frozen_all = (prereg or {}).get("masks", {})
    geo_frozen = (prereg or {}).get("geometry", {})
    for vname in VARIANT_NAMES:
        canon, geom_path = _geometry_paths(root, vname)
        if not canon.is_file() or not geom_path.is_file():
            problems.append("geometry_missing")
            details.setdefault("missing", []).append(vname)
            continue
        gf = geo_frozen.get(vname, {})
        if prereg is not None:
            if sha256_file(canon) != gf.get("canonicalGlbSha256"):
                problems.append("canonical_glb_hash_mismatch")
            if sha256_file(geom_path) != gf.get("geometryJsonSha256"):
                problems.append("geometry_json_hash_mismatch")
        try:
            geom = json.loads(geom_path.read_text(encoding="utf-8"))
            masks = compute_masks(canon, geom)
        except Exception as exc:
            problems.append("mask_recompute_failed")
            details.setdefault("maskError", {})[vname] = repr(exc)
            continue
        details.setdefault("maskHash", {})[vname] = masks["hash"]
        details.setdefault("maskCounts", {})[vname] = masks["counts"]
        if prereg is not None:
            frozen = frozen_all.get(vname, {})
            if masks["hash"] != frozen.get("hash") or masks["counts"] != frozen.get("counts"):
                problems.append("mask_mismatch_frozen")
        for vi, cnt in enumerate(masks["counts"]):
            for comp in range(17):
                for zone, minimum in STRATA_MINIMA[comp].items():
                    have = cnt.get(f"comp{comp}{zone.capitalize()}", 0)
                    if have < minimum:
                        problems.append("strata_minimum_unmet")
                        details.setdefault("minimaViolated", []).append(
                            {"variant": vname, "view": vi, "comp": comp,
                             "zone": zone, "have": have, "minimum": minimum})
    return problems


def preflight(root, results, probe_config):
    problems, details = [], {}
    if probe_config == "dev":
        # Dev rehearsal: no freeze to verify; geometry/minima only.
        probe_src = REPO / "tools/w84_probe.cpp"
        if not probe_src.is_file():
            return ["probe_source_missing"], {}
        details["probeSourceSha256"] = sha256_file(probe_src)
        problems = _check_masks_minima(root, None, details)
        details["devUnfrozen"] = True
        return sorted(set(problems)), details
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
    details["checkedFiles"] = checked
    details["expectedFiles"] = len(required)
    geo = prereg.get("geometry", {})
    root_geom = Path(root) / "geometry" / "geometry.json"
    if not root_geom.is_file() or sha256_file(root_geom) != geo.get("geometryRootJsonSha256"):
        problems.append("geometry_root_hash_mismatch")
    probe_src = REPO / "tools/w84_probe.cpp"
    if not probe_src.is_file() or sha256_file(probe_src) != geo.get("probeSourceSha256"):
        problems.append("probe_source_not_geometry_source")
    problems += _check_masks_minima(root, prereg, details)
    ov = prereg.get("overlay", {})
    overlay_specs = [
        ("conn", "overlay/bake_conn.cpp", "overlay/bake_conn.diff",
         ov.get("overlayConnSha256"), ov.get("overlayConnDiffSha256"),
         ("sampleConnectivityGuardedCatmullRom", "connLocallyLinked",
          "buildConnectivityAdjacency", "triangleIdMap", "sourceTriangle",
          "connAdjacency", "kConnMaxHops", "levelIndex == 0")),
        ("rasterid", "overlay/raster_id.cpp", "overlay/raster_id.diff",
         ov.get("overlayRasterSha256"), ov.get("overlayRasterDiffSha256"),
         ("view.triangleId[index]", "triangleIndex", "view.triangleId.assign")),
        ("fp", "overlay/bake_fp.cpp", "overlay/bake_fp.diff",
         ov.get("overlayFpSha256"), ov.get("overlayFpDiffSha256"),
         ("sampleFootprintGuardedCatmullRom", "footprintCategory",
          "buildFootprintContext", "segmentIntersectsRect", "kFpSharpDot",
          "levelIndex == 0")),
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
    # FP sampler isolation: the footprint decision region must not read
    # winner IDs or the W79 depth margin, and contains no hop walk.
    fp_path = Path(root) / "overlay/bake_fp.cpp"
    if fp_path.is_file():
        text = fp_path.read_text(encoding="utf-8")
        region = text.split("bool sampleFootprintGuardedCatmullRom", 1)
        region = region[1].split("buildFootprintContextFromViews", 1)[0] if len(region) > 1 else ""
        if "triangleIdMap" in region or "occlusionMarginRelative" in region:
            problems.append("overlay_fp_samplerolation_violation")
        if "kConnMaxHops" in text or "connLocallyLinked" in text:
            problems.append("overlay_fp_contains_hop_walk")
    header_specs = [
        ("raster_h", "overlay/include/geometry/raster.h",
         ov.get("overlayRasterHeaderSha256"), ("triangleId",)),
        ("bake_h", "overlay/include/geometry/bake.h",
         ov.get("overlayBakeHeaderSha256"), ("triangleIdMap",)),
    ]
    for tag, rel, want, symbols in header_specs:
        p = Path(root) / rel
        if not p.is_file():
            problems.append(f"overlay_{tag}_missing")
            continue
        if sha256_file(p) != want:
            problems.append(f"overlay_{tag}_hash_mismatch")
        text = p.read_text(encoding="utf-8")
        if any(sym not in text for sym in symbols):
            problems.append(f"overlay_{tag}_symbols_missing")
    if ov.get("overlayConnSha256") != EXPECTED_CONN_OVERLAY_SHA256:
        problems.append("conn_overlay_not_frozen_w82")
    if ov.get("overlayRasterSha256") != EXPECTED_RASTER_OVERLAY_SHA256:
        problems.append("raster_overlay_not_frozen_w82")
    if sha256_file(REPO / "src/geometry/bake.cpp") != ov.get("prodBakeSha256"):
        problems.append("prod_bake_changed_since_overlay")
    if sha256_file(REPO / "src/geometry/raster.cpp") != ov.get("prodRasterSha256"):
        problems.append("prod_raster_changed_since_overlay")
    return sorted(set(problems)), details


def build_probe(root, results, tmp_root, build_dir_name="build-probe", kernel="bil"):
    name = f"w84_probe_{kernel}"
    build_dir = Path(root) / build_dir_name
    obj_dir = build_dir / "obj" / name
    obj_dir.mkdir(parents=True, exist_ok=True)
    exe = build_dir / f"{name}.exe"
    overlay_include = Path(root) / "overlay" / "include"
    raster_overlay = Path(root) / "overlay" / "raster_id.cpp"
    bake_by_kernel = {"conn": Path(root) / "overlay" / "bake_conn.cpp",
                      "fp": Path(root) / "overlay" / "bake_fp.cpp"}
    needed = [overlay_include / "geometry" / "raster.h",
              overlay_include / "geometry" / "bake.h", raster_overlay]
    if kernel in bake_by_kernel:
        needed.append(bake_by_kernel[kernel])
    for need in needed:
        if not need.is_file():
            print(f"ABORT W84 overlay missing: {need}")
            raise SystemExit(2)
    sources = [str(REPO / "tools/w84_probe.cpp")]
    resolved = []
    for rel in E.GEO_SOURCES:
        if rel == "src/geometry/raster.cpp":
            resolved.append(str(raster_overlay))
        elif kernel in bake_by_kernel and rel == "src/geometry/bake.cpp":
            resolved.append(str(bake_by_kernel[kernel]))
        else:
            resolved.append(str(REPO / rel))
    sources += resolved
    sources += [str(REPO / s) for s in E.IMAGE_SOURCES + E.EXTRA_SOURCES]
    flags = CL_FLAGS + f" /D W84_KERNEL={KERNEL_IDS[kernel]}"
    rsp_lines = [flags, f"/I{overlay_include.as_posix()}", f"/I{REPO.as_posix()}/src",
                 "/Fo" + obj_dir.as_posix() + "\\", "/Fe" + exe.as_posix()]
    rsp_lines += sources
    rsp_lines.append(CL_LIBS)
    rsp = build_dir / f"{name}.rsp"
    rsp.write_text("\n".join(rsp_lines) + "\n", encoding="utf-8", newline="\n")
    bat = build_dir / f"{name}.bat"
    bat.write_text(f'@echo off\ncall "{VCVARS}" >nul\ncl @{rsp.name}\n', encoding="utf-8", newline="\n")
    return run_launch(root, results, f"build:{name}", ["cmd", "/c", str(bat)],
                      cwd=build_dir, tmp_root=tmp_root, save_stdout=build_dir / f"{name}.build.log")


def require_passed(root, results, stage):
    recs = [r for r in read_stages(root, results) if r["stage"] == stage]
    if not recs or not recs[-1]["extra"].get("passed"):
        print(f"ABORT stage {stage} did not pass; fail closed")
        raise SystemExit(2)


# ---------------------------------------------------------------------------
# Independent graph / ray oracles (evaluation only; no bake decision reads
# these). Adjacency re-derives the frozen W82 walk rule in Python;
# segment rays use an independent Moller-Trumbore cast.
# ---------------------------------------------------------------------------

def build_adjacency_python(positions, tris):
    positions = np.asarray(positions, dtype=np.float64)
    tris = np.asarray(tris, dtype=np.int64)
    v0 = positions[tris[:, 0]]
    e1 = positions[tris[:, 1]] - v0
    e2 = positions[tris[:, 2]] - v0
    nrm = np.cross(e1, e2)
    llen = np.linalg.norm(nrm, axis=1)
    elen = np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1)
    usable = (elen > 0) & (llen > 0) & np.isfinite(llen) & (llen / np.maximum(elen, 1e-300) >= 1e-3)
    unit = np.zeros_like(nrm)
    unit[usable] = nrm[usable] / llen[usable][:, None]
    edge_map = {}
    for t, tri in enumerate(tris):
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            key = (int(min(a, b)), int(max(a, b)))
            edge_map.setdefault(key, []).append(t)
    neighbours = [[] for _ in range(len(tris))]
    edge_dot = {}
    for key, ts in edge_map.items():
        if len(ts) != 2:
            continue
        i, j = ts
        if not (usable[i] and usable[j]) or i == j:
            continue
        d = float(np.dot(unit[i], unit[j]))
        edge_dot[(i, j)] = d
        edge_dot[(j, i)] = d
        if d >= DIAGNOSTIC["conn_min_normal_dot"]:
            neighbours[i].append(j)
            neighbours[j].append(i)
    return neighbours, unit, usable, edge_dot


def bfs_path(neighbours, anchor, winner):
    if anchor == winner:
        return [anchor]
    parent = {anchor: -1}
    q = deque([anchor])
    while q:
        node = q.popleft()
        for nxt in neighbours[node]:
            if nxt in parent:
                continue
            parent[nxt] = node
            if nxt == winner:
                path = [nxt]
                while parent[path[-1]] >= 0:
                    path.append(parent[path[-1]])
                return list(reversed(path))
            q.append(nxt)
    return None


def project_points(cam, points):
    points = np.asarray(points, dtype=np.float64)
    rotation = np.array(cam["rotation"], dtype=np.float64).reshape(3, 3)
    center = np.array(cam["center"], dtype=np.float64)
    pc = (points - center) @ rotation.T
    z = pc[:, 2]
    nd = np.stack([pc[:, 0] / z, pc[:, 1] / z], axis=-1)
    if int(cam["model"]) == 1 and (cam["k1"] or cam["k2"] or cam["p1"] or cam["p2"]):
        nd = E.distort_np(nd, cam["k1"], cam["k2"], cam["p1"], cam["p2"])
    u = nd[:, 0] * cam["fx"] + cam["cx"]
    v = nd[:, 1] * cam["fy"] + cam["cy"]
    return np.stack([u, v], axis=-1), z


def raycast_points(cam, positions, tris, uv_points):
    """Independent Moller-Trumbore first hits for arbitrary screen points.
    Returns hit triangle index per point (-1 = uncovered)."""
    positions = np.asarray(positions, dtype=np.float64)
    tris = np.asarray(tris, dtype=np.int64)
    uv_points = np.asarray(uv_points, dtype=np.float64)
    distorted = np.stack([(uv_points[:, 0] - cam["cx"]) / cam["fx"],
                          (uv_points[:, 1] - cam["cy"]) / cam["fy"]], axis=-1)
    if int(cam["model"]) == 1 and (cam["k1"] or cam["k2"] or cam["p1"] or cam["p2"]):
        nd = E.undistort_np(distorted, cam["k1"], cam["k2"], cam["p1"], cam["p2"])
    else:
        nd = distorted
    dirs_cam = np.stack([nd[:, 0], nd[:, 1], np.ones(len(nd))], axis=-1)
    rotation = np.array(cam["rotation"], dtype=np.float64).reshape(3, 3)
    origin = np.array(cam["center"], dtype=np.float64)
    dirs = dirs_cam @ rotation
    v0 = positions[tris[:, 0]]
    e1 = positions[tris[:, 1]] - v0
    e2 = positions[tris[:, 2]] - v0
    npts = len(dirs)
    hit_tri = np.full(npts, -1, dtype=np.int64)
    chunk = 128
    for start in range(0, npts, chunk):
        d = dirs[start:start + chunk]
        pvec = np.cross(d[:, None, :], e2[None, :, :])
        det = np.einsum("ij,pij->pi", e1, pvec)
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = np.where(np.abs(det) > 1e-14, 1.0 / np.where(det == 0, 1.0, det), 0.0)
        tvec = origin[None, None, :] - v0[None, :, :]
        u = np.einsum("pij,pij->pi", tvec, pvec) * inv
        qvec = np.cross(tvec, e1[None, :, :])
        v = np.einsum("pj,pij->pi", d, qvec) * inv
        s = np.einsum("ij,pij->pi", e2, qvec) * inv
        valid = (np.abs(det) > 1e-14) & (u >= -1e-12) & (u <= 1.0 + 1e-12) & \
                (v >= -1e-12) & (u + v <= 1.0 + 1e-12) & (s > 1e-9)
        s_valid = np.where(valid, s, np.inf)
        best = np.argmin(s_valid, axis=1)
        best_s = s_valid[np.arange(len(d)), best]
        ok = np.isfinite(best_s)
        idx = np.arange(start, start + len(d))[ok]
        hit_tri[idx] = best[ok]
    return hit_tri


def tri_component_array(geom_mesh):
    comp_of_tri = np.full(len(geom_mesh["triangleIndices"]), -1, dtype=np.int64)
    for ci, comp in enumerate(geom_mesh["components"]):
        lo = comp["triFirst"]
        comp_of_tri[lo:lo + comp["triCount"]] = ci
    return comp_of_tri


def _lum(rgb):
    return rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722


def external_stage(root, results, probe_config):
    root = Path(root)
    results = Path(results)
    frozen = probe_config != "dev"
    prereg = {}
    prereg_path = root / "PREREGISTRATION.json"
    if frozen:
        if not prereg_path.is_file():
            print(f"ABORT missing {prereg_path}")
            return 2, {}
        prereg = json.loads(prereg_path.read_text(encoding="utf-8"))
    runs = {}
    for kern in KERNELS:
        probe_file = results / f"probe-{kern}.json"
        if not probe_file.is_file():
            print(f"ABORT missing {probe_file}")
            return 2, {}
        doc = json.loads(probe_file.read_text(encoding="utf-8"))
        by_name = {}
        for entry in doc.get("variants", []):
            by_name[entry.get("variantName")] = entry
        runs[kern] = {"dir": results / f"run-{kern}",
                      "doc": doc, "by_variant": by_name}
    sanity, diagnostic = {}, {}

    def chk(store, label, ok, detail):
        store[label] = {"ok": bool(ok), "status": "pass" if ok else "fail", "detail": detail}
        return bool(ok)

    # Per-variant geometry + frozen masks.
    geoms, masks_by_variant = {}, {}
    for vname in VARIANT_NAMES:
        canon, geom_path = _geometry_paths(root, vname)
        if not canon.is_file() or not geom_path.is_file():
            print(f"ABORT missing geometry for {vname}")
            return 2, {}
        geoms[vname] = json.loads(geom_path.read_text(encoding="utf-8"))
        masks_by_variant[vname] = compute_masks(canon, geoms[vname])
    params = runs["bil"]["by_variant"][VARIANT_NAMES[0]]["params"]

    for kern in KERNELS:
        chk(sanity, f"kernel_field_{kern}",
            runs[kern]["doc"].get("kernel") == KERNEL_NAMES[kern] and
            runs[kern]["doc"].get("kernelId") == KERNEL_IDS[kern] and
            runs[kern]["doc"].get("variantCount") == 9,
            {"kernel": runs[kern]["doc"].get("kernel"),
             "kernelId": runs[kern]["doc"].get("kernelId")})
    for vname in VARIANT_NAMES:
        geom = geoms[vname]
        masks = masks_by_variant[vname]
        if frozen:
            frozen_masks = prereg.get("masks", {}).get(vname, {})
            chk(sanity, f"mask_hash_{vname}", masks["hash"] == frozen_masks.get("hash"),
                {"computed": masks["hash"], "frozen": frozen_masks.get("hash")})
            chk(sanity, f"mask_counts_{vname}", masks["counts"] == frozen_masks.get("counts"),
                {"computed": masks["counts"], "frozen": frozen_masks.get("counts")})
        for vi, cnt in enumerate(masks["counts"]):
            chk(sanity, f"denominator_{vname}_view{vi}_positive",
                cnt["interior"] > 1000 and cnt["hit"] > 0, cnt)
            for comp in range(17):
                for zone in ("interior", "band"):
                    have = cnt.get(f"comp{comp}{zone.capitalize()}", 0)
                    chk(sanity, f"strata_minimum_{vname}_v{vi}_c{comp}_{zone}",
                        have >= STRATA_MINIMA[comp][zone],
                        {"count": have, "minimum": STRATA_MINIMA[comp][zone]})
        for kern in KERNELS:
            probe = runs[kern]["by_variant"].get(vname)
            chk(sanity, f"variant_present_{kern}_{vname}", probe is not None, sorted(runs[kern]["by_variant"]))
            if probe is None:
                continue
            vdef = next(v for v in VARIANTS if v["name"] == vname)
            chk(sanity, f"variant_def_{kern}_{vname}",
                probe.get("variantKind") == vdef["kind"] and
                probe.get("variantSubdiv") == vdef["subdiv"] and
                probe.get("variantFlip") == vdef["flip"], vdef)
            chk(sanity, f"mesh_equal_geometry_{kern}_{vname}",
                probe["mesh"] == geom["mesh"], "exact JSON equality")
            chk(sanity, f"atlas_hash_equal_geometry_{kern}_{vname}",
                probe["atlas"]["hash"] == geom["atlas"]["hash"],
                {"probe": probe["atlas"]["hash"], "geometry": geom["atlas"]["hash"]})
            chk(sanity, f"cameras_equal_{kern}_{vname}",
                probe["bakeCameras"] == geom["bakeCameras"] and
                probe["heldCameras"] == geom["heldCameras"], "exact JSON equality")
            chk(sanity, f"params_equal_{kern}_{vname}",
                probe["params"] == params, "exact JSON equality")
            chk(sanity, f"part_table_{kern}_{vname}",
                list(probe["params"].get("partTable", [])) == PART_TABLE and
                len(probe["params"].get("flatTable", [])) == 17,
                {"partTable": probe["params"].get("partTable")})
        chk(sanity, f"input_hash_equal_{vname}",
            len({runs[k]["by_variant"][vname].get("inputHash") for k in KERNELS}) == 1,
            {k: str(runs[k]["by_variant"][vname].get("inputHash"))[:12] for k in KERNELS})
        for pat in PATTERNS:
            ok_src = all(
                runs["bil"]["by_variant"][vname]["patterns"][pat]["sources"]["point"]["sourceViewHashes"] ==
                runs[k]["by_variant"][vname]["patterns"][pat]["sources"]["point"]["sourceViewHashes"]
                for k in KERNELS)
            chk(sanity, f"source_hashes_equal_{vname}_{pat}", ok_src,
                "per-view source image FNV hashes identical across kernels")
        bake_ids = {int(c["id"]) for c in geom["bakeCameras"]}
        held_ids = {int(c["id"]) for c in geom["heldCameras"]}
        chk(sanity, f"bake_held_disjoint_{vname}", bake_ids.isdisjoint(held_ids),
            {"bake_ids": sorted(bake_ids), "held_ids": sorted(held_ids)})
        # Frozen guard specs echoed by the probe.
        bil_v = runs["bil"]["by_variant"][vname]
        spec = bil_v.get("connectivity", {})
        chk(sanity, f"conn_spec_frozen_{vname}",
            spec.get("maxHops") == DIAGNOSTIC["conn_max_hops"] and
            abs(float(spec.get("minNormalDot", 0)) - DIAGNOSTIC["conn_min_normal_dot"]) <= 1e-15 and
            float(spec.get("minSinTriangle", 0)) == DIAGNOSTIC["conn_min_sin_triangle"], spec)
        fp_spec = bil_v.get("footprint", {})
        chk(sanity, f"fp_spec_frozen_{vname}",
            abs(float(fp_spec.get("sharpDot", 0)) - DIAGNOSTIC["fp_sharp_dot"]) <= 1e-15 and
            float(fp_spec.get("minSinTriangle", 0)) == DIAGNOSTIC["fp_min_sin_triangle"] and
            float(fp_spec.get("rectMarginPx", 0)) == DIAGNOSTIC["fp_rect_margin_px"] and
            float(fp_spec.get("clipZ", 0)) == DIAGNOSTIC["fp_clip_z"] and
            float(fp_spec.get("subdivPx", 0)) == DIAGNOSTIC["fp_subdiv_px"] and
            int(fp_spec.get("maxSubdiv", 0)) == DIAGNOSTIC["fp_max_subdiv"] and
            fp_spec.get("anyUncertainGlobal") is False and
            int(fp_spec.get("totalPieces", 0)) > 0 and
            all(g.get("uncertainGlobal") is False for g in fp_spec.get("views", [])),
            {"sharpDot": fp_spec.get("sharpDot"), "totalPieces": fp_spec.get("totalPieces"),
             "anyUncertainGlobal": fp_spec.get("anyUncertainGlobal"),
             "buildSeconds": fp_spec.get("buildSeconds"), "contextBytes": fp_spec.get("contextBytes")})
        # Nyquist (sine below bound) per variant from bil geometry/probe.
        nyq = bil_v["nyquist"]
        nyq_bound = DIAGNOSTIC["sine_nyquist_factor"] * min(
            nyq["minSourcePxPerUnit"] / 2.0, nyq["atlasTexelsPerUnitMin"] / 2.0)
        for c in range(3):
            fmag = float(np.hypot(params["sineFx"][c], params["sineFy"][c]))
            chk(sanity, f"sine_below_nyquist_{vname}_ch{c}", fmag < nyq_bound,
                {"freqMag": fmag, "bound": nyq_bound})
        for kern in KERNELS:
            probe = runs[kern]["by_variant"][vname]
            pooled_depth = max(d["maxRelNonBand"] for d in probe["depthDiag"])
            chk(sanity, f"prod_depth_exact_vs_analytic_{kern}_{vname}",
                pooled_depth <= DIAGNOSTIC["prod_depth_max_rel_max"],
                {"pooledMaxRelNonBand": pooled_depth,
                 "coverageDiffTotal": sum(d["coverageDiff"] for d in probe["depthDiag"])})
            rid = probe.get("rasterIdDiag", [])
            chk(sanity, f"raster_id_diag_{kern}_{vname}",
                len(rid) == len(probe["bakeCameras"]) and all(
                    d["invalidIdCovered"] == 0 and d["sentinelUncoveredElse"] == 0 and
                    d["planeMismatchPixels"] == 0 for d in rid), rid)
            chk(sanity, f"alpha_opaque_background_{kern}_{vname}",
                probe.get("sourceAlpha", {}).get("nonOpaque", 1) == 0 and
                probe.get("sourceAlpha", {}).get("checked", 0) > 0 and
                probe.get("background", {}).get("allIn01") is True,
                {"sourceAlpha": probe.get("sourceAlpha"), "background": probe.get("background")})
            for pat in PATTERNS:
                rep = probe["patterns"][pat]["sources"]["point"]["replication"]
                chk(sanity, f"replication_blend_{kern}_{vname}_{pat}",
                    rep["blendValidDiffTexels"] == 0 and
                    rep["blendMaxAbsDiff"] <= DIAGNOSTIC["replication_max_abs"],
                    {"validDiff": rep["blendValidDiffTexels"], "maxAbsDiff": rep["blendMaxAbsDiff"]})
                chk(sanity, f"replication_single_{kern}_{vname}_{pat}",
                    rep["singleViewValidDiffTexels"] == 0 and
                    rep["singleViewMaxAbsDiff"] <= DIAGNOSTIC["replication_max_abs"],
                    {"validDiff": rep["singleViewValidDiffTexels"], "maxAbsDiff": rep["singleViewMaxAbsDiff"]})
                # Stored-binary exactness for both guarded rules (sine-anchored
                # in W83; here all patterns, cheap JSON stats).
                cs = rep["conn"]
                chk(sanity, f"conn_stored_exact_{kern}_{vname}_{pat}",
                    cs["fallbackDiffVsBilMax"] == 0.0 and cs["acceptedDiffVsCrMax"] == 0.0 and
                    cs["missingIdMaxDiff"] == 0.0 and cs["missingIdChecked"] > 0,
                    {"fallbackDiffVsBilMax": cs["fallbackDiffVsBilMax"],
                     "acceptedDiffVsCrMax": cs["acceptedDiffVsCrMax"],
                     "missingIdChecked": cs["missingIdChecked"],
                     "missingIdMaxDiff": cs["missingIdMaxDiff"]})
                fs = probe["patterns"][pat]["sources"]["point"]["fp"]
                chk(sanity, f"fp_stored_exact_{kern}_{vname}_{pat}",
                    fs["fallbackDiffVsBilMax"] == 0.0 and fs["acceptedDiffVsCrMax"] == 0.0 and
                    fs["missingDepthMaxDiff"] == 0.0 and fs["missingDepthChecked"] > 0,
                    {"fallbackDiffVsBilMax": fs["fallbackDiffVsBilMax"],
                     "acceptedDiffVsCrMax": fs["acceptedDiffVsCrMax"],
                     "missingDepthChecked": fs["missingDepthChecked"],
                     "missingDepthMaxDiff": fs["missingDepthMaxDiff"]})
            for pat in PATTERNS:
                fmax, n = 0.0, 0
                for sample in probe.get("truthSamples", []):
                    if sample.get("pattern") != pat:
                        continue
                    n += 1
                    world = np.array(sample["world"], dtype=np.float64).reshape(1, 3)
                    got = field_rgb(world, np.array([sample["component"]]), pat, params)[0]
                    fmax = max(fmax, float(np.max(np.abs(got - np.array(sample["rgb"])))))
                chk(sanity, f"field_formula_{kern}_{vname}_{pat}",
                    n > 0 and fmax <= DIAGNOSTIC["field_formula_max_abs"],
                    {"maxAbs": fmax, "samples": n})
        # Cross-kernel agreement of the (kernel-independent) replication stats.
        for stat_key in ("connByComponent", "fpByComponent"):
            base = runs["bil"]["by_variant"][vname]["patterns"]["sine"]["sources"]["point"]
            if stat_key == "connByComponent":
                ref = base["replication"]["connByComponent"]
                got = {k: runs[k]["by_variant"][vname]["patterns"]["sine"]["sources"]["point"]["replication"]["connByComponent"] for k in KERNELS}
            else:
                ref = base["fpByComponent"]
                got = {k: runs[k]["by_variant"][vname]["patterns"]["sine"]["sources"]["point"]["fpByComponent"] for k in KERNELS}
            chk(sanity, f"{stat_key}_agree_across_kernels_{vname}",
                all(v == ref for v in got.values()), {"entries": len(ref)})
        # Synthetic controls (bilinary records both guards' controls).
        cc = bil_v.get("connectivityControls", {})
        conn_ctl_expect = {
            "acceptSame": (1, "diffVsCr"), "acceptNeighbour": (1, "diffVsCr"),
            "acceptTwoHop": (1, "diffVsCr"), "rejectFolded": (7, "diffVsBil"),
            "rejectDisconnected": (7, "diffVsBil"), "rejectFarHop": (7, "diffVsBil"),
            "rejectInvalidId": (6, "diffVsBil"), "rejectNoIdMap": (3, "diffVsBil"),
            "rejectTapInvalid": (4, "diffVsBil"), "rejectBorder": (2, "diffVsBil"),
            "rejectBadDepthNaN": (5, "diffVsBil"),
        }
        for name, (cat, diffkey) in conn_ctl_expect.items():
            row = cc.get(name, {})
            chk(sanity, f"conn_control_{vname}_{name}",
                row.get("cat") == cat and row.get("ok") is True and float(row.get(diffkey, 1)) == 0.0, row)
        chk(sanity, f"conn_control_nonmanifold_{vname}", cc.get("nonmanifoldAdjacencyEmpty") is True,
            {"nonmanifoldAdjacencyEmpty": cc.get("nonmanifoldAdjacencyEmpty")})
        fc = bil_v.get("footprintControls", {})
        fp_ctl_expect = {
            "acceptSmooth": (1, "diffVsCr"), "acceptManyHops": (1, "diffVsCr"),
            "rejectSubpixelSlit": (6, "diffVsBil"), "rejectSharp": (6, "diffVsBil"),
            "rejectSilhouette": (6, "diffVsBil"), "rejectNonmanifold": (6, "diffVsBil"),
            "rejectUncertain": (7, "diffVsBil"), "rejectBorder": (2, "diffVsBil"),
            "rejectTapInvalid": (4, "diffVsBil"), "rejectBadDepthNaN": (5, "diffVsBil"),
            "rejectNoDepth": (3, "diffVsBil"),
        }
        for name, (cat, diffkey) in fp_ctl_expect.items():
            row = fc.get(name, {})
            chk(sanity, f"fp_control_{vname}_{name}",
                row.get("cat") == cat and row.get("ok") is True and float(row.get(diffkey, 1)) == 0.0, row)
        chk(sanity, f"fp_control_manyhops_extra_{vname}",
            fc.get("acceptManyHops", {}).get("extraOk") is True and
            int(fc.get("acceptManyHops", {}).get("maxConnHop", -1)) > DIAGNOSTIC["conn_max_hops"],
            fc.get("acceptManyHops", {}))
        chk(sanity, f"fp_control_silhouette_extra_{vname}",
            fc.get("rejectSilhouette", {}).get("extraOk") is True,
            fc.get("rejectSilhouette", {}))

    rc_path = results / "rastercheck.json"
    rc_detail = json.loads(rc_path.read_text(encoding="utf-8")) if rc_path.is_file() else {}
    chk(sanity, "raster_depth_coverage_byte_identical_to_production",
        rc_detail.get("depthCoverageByteIdentical") is True,
        {"depthDiffBytes": rc_detail.get("depthDiffBytes"),
         "coverageDiffBytes": rc_detail.get("coverageDiffBytes")})
    chk(sanity, "raster_winner_ids_plane_consistent",
        rc_detail.get("idsPlaneConsistent") is True, rc_detail.get("idDiag"))

    # Co-location across variants: cameras identical (root summary),
    # common-component (1..16) triangle-position multisets identical,
    # panel bbox identical, panel area identical within plane/curved
    # groups, mask hashes identical within groups.
    root_geom_path = root / "geometry" / "geometry.json"
    root_geom = json.loads(root_geom_path.read_text(encoding="utf-8")) if root_geom_path.is_file() else {}
    chk(sanity, "geometry_root_variants",
        [v.get("name") for v in root_geom.get("variants", [])] == VARIANT_NAMES and
        root_geom.get("bakeCameras") == geoms[VARIANT_NAMES[0]]["bakeCameras"] and
        root_geom.get("heldCameras") == geoms[VARIANT_NAMES[0]]["heldCameras"],
        {"variants": [v.get("name") for v in root_geom.get("variants", [])]})
    def comp_tri_multiset(geom, comp):
        pos = np.array(geom["mesh"]["positions"], dtype=np.float64)
        tris = np.array(geom["mesh"]["triangleIndices"], dtype=np.int64)
        info = geom["mesh"]["components"][comp]
        sel = tris[info["triFirst"]:info["triFirst"] + info["triCount"]]
        pts = np.round(pos[sel], 9)
        keys = [tuple(sorted(map(tuple, t.tolist()))) for t in pts]
        return collections_sorted(keys)
    def collections_sorted(keys):
        return sorted(keys)
    def panel_area(geom):
        pos = np.array(geom["mesh"]["positions"], dtype=np.float64)
        tris = np.array(geom["mesh"]["triangleIndices"], dtype=np.int64)
        info = geom["mesh"]["components"][0]
        sel = tris[info["triFirst"]:info["triFirst"] + info["triCount"]]
        a, b, c = pos[sel[:, 0]], pos[sel[:, 1]], pos[sel[:, 2]]
        return float(0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum())
    def panel_bbox(geom):
        pos = np.array(geom["mesh"]["positions"], dtype=np.float64)
        info = geom["mesh"]["components"][0]
        verts = pos[info["vertexFirst"]:info["vertexFirst"] + info["vertexCount"]]
        return (tuple(np.round(verts.min(axis=0), 9).tolist()),
                tuple(np.round(verts.max(axis=0), 9).tolist()))
    for comp in range(1, 17):
        ref = comp_tri_multiset(geoms[VARIANT_NAMES[0]], comp)
        ok_all = all(comp_tri_multiset(geoms[vn], comp) == ref for vn in VARIANT_NAMES)
        chk(sanity, f"common_component_geometry_identical_c{comp}", ok_all,
            {"component": COMPONENT_NAMES[comp]})
    chk(sanity, "panel_xy_bbox_identical_all_variants",
        len({(panel_bbox(geoms[vn])[0][:2], panel_bbox(geoms[vn])[1][:2]) for vn in VARIANT_NAMES}) == 1,
        {vn: panel_bbox(geoms[vn]) for vn in VARIANT_NAMES[:2]})
    for group, names in (("plane", VARIANT_NAMES[:5]), ("curved", VARIANT_NAMES[5:])):
        chk(sanity, f"panel_z_bbox_identical_{group}",
            len({panel_bbox(geoms[vn]) for vn in names}) == 1,
            {vn: panel_bbox(geoms[vn]) for vn in names[:2]})
    for group, names in (("plane", VARIANT_NAMES[:5]), ("curved", VARIANT_NAMES[5:])):
        areas = {vn: panel_area(geoms[vn]) for vn in names}
        vals = list(areas.values())
        chk(sanity, f"panel_area_identical_{group}",
            max(vals) - min(vals) <= 1e-9 * max(1.0, abs(vals[0])), areas)
        hashes = {masks_by_variant[vn]["hash"] for vn in names}
        chk(sanity, f"mask_hash_identical_{group}", len(hashes) == 1, sorted(hashes))

    # GLB decode + quantization + held sampling per variant.
    pooled, strata_results, worst_strata_delta = {}, {}, {}
    sampled_all, cont_all, holes_all = {}, {}, {}
    glbs = {}
    for vname in VARIANT_NAMES:
        geom = geoms[vname]
        masks = masks_by_variant[vname]
        views = masks["views"]
        canon_g = masks["canonical"]
        atlas_w, atlas_h = geom["atlas"]["width"], geom["atlas"]["height"]
        ntex = atlas_w * atlas_h
        pooled[vname] = {}
        cont_lin, cont_srgb = {}, {}
        for pat in PATTERNS:
            cont_lin[pat], cont_srgb[pat] = [], []
            for v in views:
                lin = field_rgb(v["hit"]["world"], v["comp"], pat, params)
                cont_lin[pat].append(lin)
                cont_srgb[pat].append(E.linear_to_srgb_np(lin))
        cont_all[vname] = cont_srgb
        for pat in PATTERNS:
            for kern in KERNELS:
                probe = runs[kern]["by_variant"][vname]
                info = probe["patterns"][pat]["sources"]["point"]["prodGlb"]
                path = runs[kern]["dir"] / vname / Path(info["path"]).name
                g = glb_geometry(path)
                g["path"] = path.as_posix()
                glbs[(vname, kern, pat)] = g
                doc, prim = g["doc"], g["primitive"]
                pbr = g["material"].get("pbrMetallicRoughness", {}) if g["material"] else {}
                mat_ok = (prim.get("material") == 0 and "baseColorTexture" in pbr and
                          pbr["baseColorTexture"].get("index") == 0)
                tex = g["png_img"]
                geo_equal = (np.array_equal(g["positions"], canon_g["positions"]) and
                             np.array_equal(g["tris"], canon_g["tris"]) and
                             np.array_equal(g["uvs"], canon_g["uvs"]))
                png_ok = [int(tex.shape[1]), int(tex.shape[0])] == [atlas_w, atlas_h]
                uv_ok = bool(g["uvs"].size and g["uvs"].min() >= 0.0 and g["uvs"].max() <= 1.0)
                chk(sanity, f"glb_{vname}_{kern}_{pat}_geometry_material_png",
                    bool(geo_equal and mat_ok and png_ok and uv_ok and
                         "TEXCOORD_0" in prim.get("attributes", {})),
                    {"geometryEqualCanonical": bool(geo_equal), "materialOk": bool(mat_ok),
                     "pngDimsOk": bool(png_ok), "uvInRange": uv_ok})
                chk(sanity, f"glb_{vname}_{kern}_{pat}_validate_ok",
                    bool(info["validate"]["ok"]) and not info["validate"]["errors"],
                    {"errors": info["validate"]["errors"], "bytes": info["bytes"]})
                # Quantization prediction from texbin prod values.
                texbin = runs[kern]["dir"] / vname / "texbin"
                lin = read_bin(texbin / f"{pat}_point_prod.f32", np.float32, (ntex, 3)).astype(np.float32)
                mask = (read_bin(texbin / f"{pat}_point_prod_valid.u8", np.uint8, (ntex,)) != 0) | \
                       (read_bin(texbin / f"{pat}_point_prod_gutter.u8", np.uint8, (ntex,)) != 0)
                png = g["png_img"].reshape(-1, 3).astype(np.int64)
                pred = predicted_png_byte(lin)
                diff = int(np.count_nonzero(png[mask] != pred[mask]))
                chk(sanity, f"quant_prediction_{vname}_{kern}_{pat}", diff == 0,
                    {"diffChannels": diff, "checkedTexels": int(np.count_nonzero(mask))})
            # Ideal-point GLB identical across kernels.
            ideal_shas = {}
            for kern in KERNELS:
                info = runs[kern]["by_variant"][vname]["patterns"][pat]["idealPointGlb"]
                ipath = runs[kern]["dir"] / vname / Path(info["path"]).name
                ideal_shas[kern] = sha256_file(ipath)
            chk(sanity, f"ideal_glb_identical_across_kernels_{vname}_{pat}",
                len(set(ideal_shas.values())) == 1, {k: v[:12] for k, v in ideal_shas.items()})
        # Held-view sampling from decoded GLBs.
        sampled, holes, hole_masks = {}, {}, {}
        for pat in PATTERNS:
            for kern in KERNELS:
                key = (kern, pat)
                sampled[key] = []
                hole_masks[key] = []
                holes[key] = 0
                img = glbs[(vname, kern, pat)]["png_img"].astype(np.float64) / 255.0
                for vi, v in enumerate(views):
                    s, hole = E.sample_png_bilinear(img, v["uv"][..., 0], v["uv"][..., 1])
                    sampled[key].append(s)
                    hole_masks[key].append(hole)
                    holes[key] += int(np.count_nonzero(hole & v["interior"]))
        sampled_all[vname] = sampled
        holes_all[vname] = holes
        for pat in PATTERNS:
            pooled[vname][pat] = {}
            for kern in KERNELS:
                entry = {"holesInterior": holes[(kern, pat)]}
                for mask_name in ("interior", "all", "band"):
                    per_view = []
                    for vi, v in enumerate(views):
                        m = v["both"] if mask_name == "all" else v[mask_name]
                        per_view.append(mask_metrics(sampled[(kern, pat)][vi], cont_srgb[pat][vi], m))
                    entry[mask_name] = pool_metrics(per_view)
                pooled[vname][pat][kern] = entry
            for zone in ("interior", "band"):
                mb = pooled[vname][pat]["bil"][zone]
                mf = pooled[vname][pat]["fp"][zone]
                if mb["count"] > 0:
                    chk(diagnostic, f"pooled_nonreg_fp_vs_bil_{vname}_{pat}_{zone}",
                        mf["psnr"] >= mb["psnr"] - DIAGNOSTIC["strata_band_psnr_loss_max_db"] and
                        mf["mae"] <= mb["mae"] * DIAGNOSTIC["strata_mae_factor"] + DIAGNOSTIC["strata_mae_abs_max"],
                        {"bilPsnr": mb["psnr"], "fpPsnr": mf["psnr"],
                         "bilMae": mb["mae"], "fpMae": mf["mae"], "count": mb["count"]})
        chk(sanity, f"holes_pooled_equal_{vname}",
            all(holes[("bil", pat)] == holes[("fp", pat)] == holes[("conn", pat)] for pat in PATTERNS),
            {pat: [holes[("bil", pat)], holes[("conn", pat)], holes[("fp", pat)]] for pat in PATTERNS})
        # Per-stratum nonregression fp vs bil (bridges/facets recorded only).
        for pat in PATTERNS:
            for vi, v in enumerate(views):
                for comp in range(17):
                    for zone in ("interior", "band"):
                        mask = v[zone] & (v["comp"] == comp)
                        n = int(np.count_nonzero(mask))
                        minimum = STRATA_MINIMA[comp][zone]
                        mb = mask_metrics(sampled[("bil", pat)][vi], cont_srgb[pat][vi], mask)
                        mf = mask_metrics(sampled[("fp", pat)][vi], cont_srgb[pat][vi], mask)
                        mc = mask_metrics(sampled[("conn", pat)][vi], cont_srgb[pat][vi], mask)
                        hb = int(np.count_nonzero(hole_masks[("bil", pat)][vi][mask])) if n else 0
                        hf = int(np.count_nonzero(hole_masks[("fp", pat)][vi][mask])) if n else 0
                        key = f"{vname}|{pat}|v{vi}|c{comp}|{zone}"
                        if n == 0:
                            psnr_ok = mae_ok = holes_ok = False
                            delta = 0.0
                            mse_b = mse_f = 0.0
                        else:
                            delta = float(mf["psnr"] - mb["psnr"])
                            mse_b = mb["se"] / n
                            mse_f = mf["se"] / n
                            if zone == "band":
                                psnr_ok = mf["psnr"] >= mb["psnr"] - DIAGNOSTIC["strata_band_psnr_loss_max_db"]
                            else:
                                psnr_ok = (mf["psnr"] >= mb["psnr"] - DIAGNOSTIC["strata_interior_psnr_loss_max_db"]) or \
                                          (mse_f <= mse_b + DIAGNOSTIC["nonreg_psnr_abs_mse_max"] and
                                           mf["psnr"] >= DIAGNOSTIC["nonreg_psnr_perfect_min_db"])
                            mae_ok = mf["mae"] <= mb["mae"] * DIAGNOSTIC["strata_mae_factor"] + DIAGNOSTIC["strata_mae_abs_max"]
                            if not mae_ok:
                                mae_ok = (mf["psnr"] >= DIAGNOSTIC["nonreg_psnr_perfect_min_db"] and
                                          mse_f <= mse_b + DIAGNOSTIC["nonreg_psnr_abs_mse_max"])
                            holes_ok = (hf == hb)
                        excluded = comp in EXCLUDED_STRATA
                        strata_results[key] = {
                            "count": n, "minimum": minimum, "excluded": excluded,
                            "vacuous": bool(n == 0),
                            "bilPsnr": mb["psnr"], "fpPsnr": mf["psnr"], "connPsnr": mc["psnr"],
                            "deltaDb": delta,
                            "bilMae": mb["mae"], "fpMae": mf["mae"],
                            "bilHoles": hb, "fpHoles": hf, "bilMse": mse_b, "fpMse": mse_f,
                            "component": COMPONENT_NAMES[comp] if comp else vname}
                        if not excluded and n > 0:
                            chk(diagnostic, f"strata_{vname}_{pat}_v{vi}_c{comp}_{zone}",
                                bool(psnr_ok and mae_ok and holes_ok), strata_results[key])
                        wkey = f"{pat}|c{comp}|{zone}"
                        if wkey not in worst_strata_delta or delta < worst_strata_delta[wkey]["deltaDb"]:
                            worst_strata_delta[wkey] = {"deltaDb": delta, "variant": vname, "view": vi,
                                                         "bilPsnr": mb["psnr"], "fpPsnr": mf["psnr"]}

    # Sine attribution over the co-located panel (comp 0 of every variant),
    # interior pooled across variants/views.
    def sine_amp_ratio(kern):
        chans = []
        for c in range(3):
            G = np.zeros((3, 3))
            rhs = np.zeros(3)
            for vname in VARIANT_NAMES:
                views = masks_by_variant[vname]["views"]
                for vi, v in enumerate(views):
                    mask = v["interior"] & (v["comp"] == 0)
                    s_lin = E.srgb_to_linear_np(np.clip(sampled_all[vname][(kern, "sine")][vi], 0.0, 1.0))
                    xw = v["hit"]["world"][..., 0][mask]
                    yw = v["hit"]["world"][..., 1][mask]
                    theta = 2.0 * np.pi * (params["sineFx"][c] * xw + params["sineFy"][c] * yw)
                    basis = np.stack([np.sin(theta), np.cos(theta), np.ones_like(theta)], axis=1)
                    vals = s_lin[..., c][mask]
                    G += basis.T @ basis
                    rhs += basis.T @ vals
            coef = np.linalg.solve(G, rhs)
            chans.append(float(np.hypot(coef[0], coef[1]) / params["sineAmp"]))
        return chans

    def pooled_psnr_for(kern, pat, comp):
        per_view = []
        for vname in VARIANT_NAMES:
            views = masks_by_variant[vname]["views"]
            for vi, v in enumerate(views):
                m = v["interior"] & (v["comp"] == comp)
                if np.any(m):
                    per_view.append(mask_metrics(sampled_all[vname][(kern, pat)][vi],
                                                 cont_all[vname][pat][vi], m))
        return pool_metrics(per_view)

    amp = {kern: sine_amp_ratio(kern) for kern in KERNELS}
    panel_psnr = {kern: pooled_psnr_for(kern, "sine", 0) for kern in KERNELS}
    fp_amp_gain = min(amp["fp"]) - min(amp["bil"])
    fp_sine_gain = float(panel_psnr["fp"]["psnr"] - panel_psnr["bil"]["psnr"])
    conn_amp_gain = min(amp["conn"]) - min(amp["bil"])
    conn_sine_gain = float(panel_psnr["conn"]["psnr"] - panel_psnr["bil"]["psnr"])
    chk(diagnostic, "sine_panel_amp_gain_fp",
        fp_amp_gain >= DIAGNOSTIC["sine_fp_amp_gain_min"] and
        min(amp["fp"]) >= DIAGNOSTIC["sine_fp_amp_floor_min"],
        {"ampBil": amp["bil"], "ampFp": amp["fp"], "gain": fp_amp_gain,
         "ampConn": amp["conn"], "connGain": conn_amp_gain})
    chk(diagnostic, "sine_panel_psnr_gain_fp",
        fp_sine_gain >= DIAGNOSTIC["sine_fp_psnr_gain_min_db"],
        {"gainDb": fp_sine_gain, "bil": panel_psnr["bil"], "fp": panel_psnr["fp"],
         "connGainDb": conn_sine_gain, "conn": panel_psnr["conn"]})
    # Paired L0 trimmed MSE over panel candidates (all variants pooled).
    err = {k: [] for k in KERNELS}
    for vname in VARIANT_NAMES:
        geom = geoms[vname]
        nviews = len(geom["bakeCameras"])
        ntex = geom["atlas"]["width"] * geom["atlas"]["height"]
        texbin = runs["fp"]["dir"] / vname / "texbin"
        texel_world = read_bin(texbin / "texel_world.f64", np.float64, (ntex, 3))
        texel_comp = read_bin(texbin / "texel_component.i8", np.int8, (ntex,)).astype(np.int64)
        analytic_sine = field_rgb(texel_world, texel_comp, "sine", params)
        analytic_tiled = np.tile(analytic_sine, (nviews, 1))
        cand_mask = None
        per_kern = {}
        for kern, suffix in (("bil", "viewl0bil"), ("conn", "viewl0conn"), ("fp", "viewl0fp")):
            arr = read_bin(texbin / f"sine_point_{suffix}.f32", np.float32, (nviews * ntex, 3)).astype(np.float64)
            per_kern[kern] = np.mean((arr - analytic_tiled) ** 2, axis=1)
        valid = read_bin(texbin / "sine_point_viewvalid.u8", np.uint8, (nviews * ntex,)) != 0
        level = read_bin(texbin / "sine_point_viewlevel.u8", np.uint8, (nviews * ntex,))
        comp_tiled = np.tile(texel_comp, nviews)
        cand_mask = valid & (level == 0) & (comp_tiled == 0)
        for kern in KERNELS:
            err[kern].append(per_kern[kern][cand_mask])
    eb = np.concatenate(err["bil"]) if err["bil"] else np.zeros(0)
    ef = np.concatenate(err["fp"]) if err["fp"] else np.zeros(0)
    ec = np.concatenate(err["conn"]) if err["conn"] else np.zeros(0)
    thr = float(np.quantile(eb, 0.95)) if eb.size else 0.0
    keep = eb <= thr
    def _ratio(e):
        return float(np.mean(e[keep]) / np.mean(eb[keep])) if np.any(keep) and np.mean(eb[keep]) > 0 else float("inf")
    trimmed_fp = _ratio(ef)
    trimmed_conn = _ratio(ec)
    chk(diagnostic, "sine_panel_l0_trimmed_ratio_fp",
        trimmed_fp <= DIAGNOSTIC["sine_fp_l0_mse_ratio_max"],
        {"ratio": trimmed_fp, "connRatio": trimmed_conn,
         "candidates": int(eb.size), "trimThreshold": thr})

    # Acceptance / crossing / overshoot per variant x component (fp stats
    # from the fp binary; identical across binaries checked above).
    acceptance_fp, acceptance_conn = {}, {}
    total_l0 = total_acc_fp = 0
    for vname in VARIANT_NAMES:
        src = runs["fp"]["by_variant"][vname]["patterns"]["sine"]["sources"]["point"]
        fp_stats, conn_stats = src["fpByComponent"], src["replication"]["connByComponent"]
        acceptance_fp[vname], acceptance_conn[vname] = {}, {}
        for comp in range(17):
            row_f, row_c = fp_stats[comp], conn_stats[comp]
            total_l0 += row_f["l0"]
            total_acc_fp += row_f["accepted"]
            acceptance_fp[vname][comp] = row_f["accepted"] / row_f["l0"] if row_f["l0"] else 0.0
            acceptance_conn[vname][comp] = row_c["accepted"] / row_c["l0"] if row_c["l0"] else 0.0
            chk(sanity, f"fp_denom_{vname}_c{comp}",
                row_f["l0"] > 0 and
                row_f["accepted"] + row_f["fallbackBorder"] + row_f["fallbackNoDepth"] + row_f["fallbackTapInvalid"] +
                row_f["fallbackTapBadDepth"] + row_f["fallbackBarrier"] + row_f["fallbackUncertain"] + row_f["fallbackFpInput"] > 0,
                row_f)
            if comp not in EXCLUDED_STRATA:
                chk(sanity, f"fp_accepted_positive_{vname}_c{comp}", row_f["accepted"] > 0,
                    {"accepted": row_f["accepted"], "l0": row_f["l0"]})
            cross_frac = (row_f["acceptedCrossAny"] / row_f["accepted"]) if row_f["accepted"] else 0.0
            if comp not in EXCLUDED_STRATA and comp not in SLIT_COMPONENTS:
                chk(diagnostic, f"cross_clean_fp_{vname}_c{comp}",
                    row_f["accepted"] > 0 and cross_frac <= DIAGNOSTIC["cross_accepted_fraction_max"],
                    {"accepted": row_f["accepted"], "acceptedCrossAny": row_f["acceptedCrossAny"],
                     "crossFrac": cross_frac,
                     "component": COMPONENT_NAMES[comp] if comp else vname})
            if comp == 0:
                chk(diagnostic, f"tess_panel_accept_fp_{vname}",
                    acceptance_fp[vname][0] >= DIAGNOSTIC["tess_panel_accept_min"],
                    {"acceptance": acceptance_fp[vname][0],
                     "minimum": DIAGNOSTIC["tess_panel_accept_min"],
                     "connAcceptance": acceptance_conn[vname][0],
                     "l0": row_f["l0"], "accepted": row_f["accepted"]})
        over = src["fp"]["acceptedOvershoot"]
        over_frac = over["outside01"] / max(1, over["samples"])
        chk(diagnostic, f"fp_overshoot_{vname}",
            over_frac <= DIAGNOSTIC["overshoot_outside01_fraction_max"] and
            over["maxOutside01"] <= DIAGNOSTIC["overshoot_max_outside01_max"],
            {"fractionOutside01": over_frac, "maxOutside01": over["maxOutside01"],
             "samples": over["samples"]})
    pooled_acc = total_acc_fp / total_l0 if total_l0 else 0.0
    chk(diagnostic, "fp_pooled_accept", pooled_acc >= DIAGNOSTIC["fp_pooled_accept_min"],
        {"pooledAcceptance": pooled_acc, "l0": total_l0, "accepted": total_acc_fp})

    # Tessellation table (panel comp 0 per variant).
    def panel_edge_medians(vname):
        geom = geoms[vname]
        positions = np.array(geom["mesh"]["positions"], dtype=np.float64)
        tris_arr = np.array(geom["mesh"]["triangleIndices"], dtype=np.int64)
        comp_info = geom["mesh"]["components"][0]
        tris_c = tris_arr[comp_info["triFirst"]:comp_info["triFirst"] + comp_info["triCount"]]
        per_view = []
        for cam in geom["bakeCameras"]:
            pts = positions[tris_c.reshape(-1)]
            uv, zz = project_points(cam, pts)
            uv = uv.reshape(-1, 3, 2)
            zz = zz.reshape(-1, 3)
            lens = []
            for a, b in ((0, 1), (1, 2), (2, 0)):
                ok = (zz[:, a] > 0) & (zz[:, b] > 0)
                if np.any(ok):
                    lens.append(np.linalg.norm(uv[ok, b] - uv[ok, a], axis=1))
            if lens:
                per_view.append(float(np.median(np.concatenate(lens))))
        return per_view

    tessellation = {}
    for vname in VARIANT_NAMES:
        geom = geoms[vname]
        src = runs["fp"]["by_variant"][vname]["patterns"]["sine"]["sources"]["point"]
        row_f = src["fpByComponent"][0]
        row_c = src["replication"]["connByComponent"][0]
        med = panel_edge_medians(vname)
        entry = {
            "variant": vname,
            "kind": next(v["kind"] for v in VARIANTS if v["name"] == vname),
            "subdiv": next(v["subdiv"] for v in VARIANTS if v["name"] == vname),
            "flip": next(v["flip"] for v in VARIANTS if v["name"] == vname),
            "panelTriangles": int(geom["mesh"]["components"][0]["triCount"]),
            "edgePxMedianPerBakeView": med,
            "edgePxMedian": float(np.median(med)) if med else 0.0,
            "fpAcceptance": acceptance_fp[vname][0],
            "connAcceptance": acceptance_conn[vname][0],
            "fpAccepted": row_f["accepted"], "fpL0": row_f["l0"],
            "connAccepted": row_c["accepted"], "connL0": row_c["l0"],
        }
        for pat in ("sine", "flat"):
            for kern in KERNELS:
                entry[f"{pat}Interior{kern}Psnr"] = pooled_psnr_for(kern, pat, 0)["psnr"]
            entry[f"{pat}InteriorFpDeltaDb"] = float(entry[f"{pat}InteriorfpPsnr"] - entry[f"{pat}InteriorbilPsnr"])
            entry[f"{pat}InteriorConnDeltaDb"] = float(entry[f"{pat}InteriorconnPsnr"] - entry[f"{pat}InteriorbilPsnr"])
        tessellation[vname] = entry

    # ------------------------------------------------------------------
    # Independent segment / crossing oracle over diag records.
    # Categories (anchor comp -> foreign winner part present in the 4x4
    # taps): slit_sub_cross (bridge 4), slit_wide_cross (bridge 7;
    # sentinel taps count as tapped exposure), curl_cross, disc_cross,
    # close_cross, clean_smooth (cont_curved/cont_planar all-same-part),
    # clean_panel (panel all-same-part). Segment crossing = interior
    # 17-sample raycast hits uncovered pixels, a third part, or (slit
    # pairs) a direct anchor<->other transition without the bridge
    # surface in between — the bridge is continuous mesh joining the
    # bands, so via-bridge segments are continuous-surface segments.
    # ------------------------------------------------------------------
    oracle = {}
    oracle_views = DIAGNOSTIC["oracle_views"]
    oracle_variants = DIAGNOSTIC["oracle_variants"]
    cap = DIAGNOSTIC["oracle_cap_per_category_view"]
    steps = DIAGNOSTIC["oracle_segment_steps"]
    CAT_DEFS = ["slit_sub_cross", "slit_wide_cross", "curl_cross", "disc_cross",
                "close_cross", "clean_smooth", "clean_panel"]

    def category_info(acomp, wparts):
        out = []
        if acomp == 3 and 5 in wparts:
            out.append(("slit_sub_cross", 3, 5, 4))
        if acomp == 5 and 3 in wparts:
            out.append(("slit_sub_cross", 5, 3, 4))
        if acomp == 6 and (8 in wparts or -9 in wparts):
            out.append(("slit_wide_cross", 6, 8, 7))
        if acomp == 8 and (6 in wparts or -9 in wparts):
            out.append(("slit_wide_cross", 8, 6, 7))
        apart = PART_TABLE[acomp]
        if apart == 11 and 14 in wparts:
            out.append(("curl_cross", 11, 14, None))
        if acomp == 14 and 11 in wparts:
            out.append(("curl_cross", 14, 11, None))
        if acomp == 15 and 16 in wparts:
            out.append(("disc_cross", 15, 16, None))
        if acomp == 16 and 15 in wparts:
            out.append(("disc_cross", 16, 15, None))
        if acomp == 9 and 10 in wparts:
            out.append(("close_cross", 9, 10, None))
        if acomp == 10 and 9 in wparts:
            out.append(("close_cross", 10, 9, None))
        if acomp in (1, 2) and all(p == acomp for p in wparts):
            out.append(("clean_smooth", acomp, acomp, None))
        if acomp == 0 and all(p == 0 for p in wparts):
            out.append(("clean_panel", 0, 0, None))
        return out

    # Counts (uncapped) + capped selections per category/view.
    tapped_counts = {c: {vi: 0 for vi in oracle_views} for c in CAT_DEFS}
    acc_counts = {c: {"fp": 0, "conn": 0} for c in CAT_DEFS}
    # Selections are capped per (kernel, category, view) over candidates
    # ACCEPTED by that kernel (first-in-atlas-order over all tapped
    # candidates is edge-biased and can yield zero accepted taps).
    selections = {"fp": {c: [] for c in CAT_DEFS}, "conn": {c: [] for c in CAT_DEFS}}
    sel_counts = {"fp": {c: {vi: 0 for vi in oracle_views} for c in CAT_DEFS},
                  "conn": {c: {vi: 0 for vi in oracle_views} for c in CAT_DEFS}}
    oracle_data = {}
    for vname in oracle_variants:
        geom = geoms[vname]
        compof = tri_component_array(geom["mesh"])
        texbin = runs["fp"]["dir"] / vname / "texbin"
        covered_index = np.fromfile(texbin / "diag_covered_index.u32", dtype=np.uint32)
        anchor_tris = np.fromfile(texbin / "diag_anchor.u32", dtype=np.uint32)
        nviews = len(geom["bakeCameras"])
        cov_n = len(covered_index)
        diag_uv = np.fromfile(texbin / "diag_uv.f32", dtype=np.float32).reshape(nviews, cov_n, 2).astype(np.float64)
        diag_win = np.fromfile(texbin / "diag_winners.u32", dtype=np.uint32).reshape(nviews, cov_n, 16)
        diag_cat = np.fromfile(texbin / "diag_cat.u8", dtype=np.uint8).reshape(nviews, cov_n)
        diag_catfp = np.fromfile(texbin / "diag_catfp.u8", dtype=np.uint8).reshape(nviews, cov_n)
        diag_valid = np.fromfile(texbin / "diag_valid.u8", dtype=np.uint8).reshape(nviews, cov_n) != 0
        texel_comp = read_bin(texbin / "texel_component.i8", np.int8,
                              (geom["atlas"]["width"] * geom["atlas"]["height"],)).astype(np.int64)
        cov_comp = texel_comp[covered_index.astype(np.int64)]
        partmap = np.array(PART_TABLE, dtype=np.int64)
        win_part = np.full(diag_win.shape, -9, dtype=np.int64)
        validw = diag_win < len(compof)
        win_part[validw] = partmap[compof[diag_win[validw]]]
        oracle_data[vname] = {"geom": geom, "compof": compof, "covered_index": covered_index,
                              "anchor_tris": anchor_tris, "uv": diag_uv, "win": diag_win,
                              "win_part": win_part, "cat": diag_cat, "catfp": diag_catfp,
                              "valid": diag_valid, "cov_comp": cov_comp}
        # diag binaries identical across kernels (winners/uv/cats).
        for kern in ("bil", "conn"):
            tb2 = runs[kern]["dir"] / vname / "texbin"
            same = all(sha256_file(texbin / fn) == sha256_file(tb2 / fn) for fn in
                       ("diag_winners.u32", "diag_cat.u8", "diag_catfp.u8", "diag_uv.f32", "diag_valid.u8"))
            chk(sanity, f"diag_records_identical_{kern}_{vname}", same,
                "diag winner/cat/uv binaries identical in fp and " + kern + " runs")
    for vname in oracle_variants:
        d = oracle_data[vname]
        for vi in oracle_views:
            camw = int(d["geom"]["bakeCameras"][vi]["width"])
            camh = int(d["geom"]["bakeCameras"][vi]["height"])
            valid_idx = np.flatnonzero(d["valid"][vi])
            for oi in valid_idx:
                acomp = int(d["cov_comp"][oi])
                wparts = [int(x) for x in d["win_part"][vi, oi]]
                for (cname, apart, wpart, bridge) in category_info(acomp, wparts):
                    tapped_counts[cname][vi] += 1
                    if int(d["catfp"][vi, oi]) == 1:
                        acc_counts[cname]["fp"] += 1
                    if int(d["cat"][vi, oi]) == 1:
                        acc_counts[cname]["conn"] += 1
                    entry = None
                    for kern_label, catval in (("fp", int(d["catfp"][vi, oi])),
                                               ("conn", int(d["cat"][vi, oi]))):
                        if catval != 1 or sel_counts[kern_label][cname][vi] >= cap:
                            continue
                        if entry is None:
                            entry = {
                                "variant": vname, "view": vi, "ordinal": int(oi),
                                "texel": int(d["covered_index"][oi]),
                                "anchorTri": int(d["anchor_tris"][oi]), "anchorComp": acomp,
                                "anchorPart": apart, "winnerPart": wpart, "bridgePart": bridge,
                                "catConn": int(d["cat"][vi, oi]), "catFp": int(d["catfp"][vi, oi]),
                                "uv": (float(d["uv"][vi, oi, 0]), float(d["uv"][vi, oi, 1])),
                                "winners": [int(x) for x in d["win"][vi, oi]],
                                "winnerParts": wparts, "camW": camw, "camH": camh,
                            }
                        sel_counts[kern_label][cname][vi] += 1
                        selections[kern_label][cname].append(entry)
    for cname in CAT_DEFS:
        pooled_n = sum(tapped_counts[cname].values())
        max_view = max(tapped_counts[cname].values()) if tapped_counts[cname] else 0
        chk(sanity, f"oracle_denominator_{cname}",
            pooled_n >= DIAGNOSTIC["oracle_min_pooled"] and max_view >= DIAGNOSTIC["oracle_min_single_view"],
            {"pooled": pooled_n, "perView": tapped_counts[cname]})
    chk(sanity, "oracle_conn_exposure_slit_sub",
        acc_counts["slit_sub_cross"]["conn"] >= DIAGNOSTIC["oracle_min_pooled"],
        acc_counts["slit_sub_cross"])
    for cname in ("clean_smooth", "clean_panel"):
        chk(sanity, f"oracle_fp_exposure_{cname}",
            acc_counts[cname]["fp"] >= DIAGNOSTIC["oracle_min_pooled"], acc_counts[cname])

    # Projected bbox prefilter cache per oracle variant/view.
    proj_cache = {}
    for vname in oracle_variants:
        geom = geoms[vname]
        positions = np.array(geom["mesh"]["positions"], dtype=np.float64)
        tris_arr = np.array(geom["mesh"]["triangleIndices"], dtype=np.int64)
        for vi in oracle_views:
            cam = geom["bakeCameras"][vi]
            allpts = positions[tris_arr.reshape(-1)]
            uv_all, zz_all = project_points(cam, allpts)
            proj_cache[(vname, vi)] = (uv_all.reshape(-1, 3, 2), zz_all.reshape(-1, 3),
                                       positions, tris_arr)

    def raycast_filtered(vname, vi, pts_uv):
        uv_tris, zz_tris, positions, tris_arr = proj_cache[(vname, vi)]
        valid = zz_tris > 0
        uv_masked = np.where(valid[:, :, None], uv_tris, np.nan)
        with np.errstate(invalid="ignore"):
            lo = np.nanmin(uv_masked, axis=1)
            hi = np.nanmax(uv_masked, axis=1)
        plo = pts_uv.min(axis=0) - 2.0
        phi = pts_uv.max(axis=0) + 2.0
        keep = np.any(valid, axis=1) & (lo[:, 0] <= phi[0]) & (hi[:, 0] >= plo[0]) & \
               (lo[:, 1] <= phi[1]) & (hi[:, 1] >= plo[1])
        subset = np.flatnonzero(keep)
        cam = geoms[vname]["bakeCameras"][vi]
        hits = raycast_points(cam, positions, tris_arr[subset], pts_uv)
        out = np.full(len(pts_uv), -1, dtype=np.int64)
        ok = hits >= 0
        out[ok] = subset[hits[ok]]
        return out

    def segment_crosses(hitparts, apart, wpart, bridge):
        interior = hitparts[1:-1]
        if any(p == -1 for p in interior):
            return True
        allowed = {apart, wpart}
        if bridge is not None:
            allowed.add(bridge)
        if any(p not in allowed for p in interior):
            return True
        if bridge is not None and apart != wpart:
            seq = []
            for p in interior:
                if not seq or seq[-1] != p:
                    seq.append(p)
            for a, b in zip(seq, seq[1:]):
                if {a, b} == {apart, wpart}:
                    return True
        return False

    # BFS agreement (conn rule) on selected candidates.
    agreement_mismatch = 0
    agreement_checked = 0
    for vname in oracle_variants:
        geom = geoms[vname]
        positions = np.array(geom["mesh"]["positions"], dtype=np.float64)
        tris_arr = np.array(geom["mesh"]["triangleIndices"], dtype=np.int64)
        neighbours_py, _, usable_py, _ = build_adjacency_python(positions, tris_arr)
        for cname in CAT_DEFS:
            union_sels = []
            seen_keys = set()
            for kern_label in ("fp", "conn"):
                for sel in selections[kern_label][cname]:
                    kkey = (sel["variant"], sel["view"], sel["ordinal"])
                    if kkey in seen_keys:
                        continue
                    seen_keys.add(kkey)
                    union_sels.append(sel)
            for sel in union_sels:
                if sel["variant"] != vname:
                    continue
                u, v = sel["uv"]
                x0 = int(math.floor(min(max(u, 0.0), sel["camW"] - 1.0)))
                y0 = int(math.floor(min(max(v, 0.0), sel["camH"] - 1.0)))
                in_bounds = x0 >= 1 and y0 >= 1 and x0 + 2 <= sel["camW"] - 1 and y0 + 2 <= sel["camH"] - 1
                dists = []
                for w in sel["winners"]:
                    if int(w) < len(tris_arr) and usable_py[int(w)]:
                        path = bfs_path(neighbours_py, sel["anchorTri"], int(w))
                        dists.append(-1 if path is None else len(path) - 1)
                    else:
                        dists.append(None)
                anchor_ok = sel["anchorTri"] < len(usable_py) and usable_py[sel["anchorTri"]]
                expected_accept = bool(in_bounds and anchor_ok and
                                       all(d is not None and 0 <= d <= DIAGNOSTIC["conn_max_hops"] for d in dists))
                agreement_checked += 1
                if expected_accept != (sel["catConn"] == 1):
                    agreement_mismatch += 1
    chk(sanity, "oracle_python_bfs_agrees_with_probe_conn",
        agreement_mismatch == 0,
        {"mismatches": agreement_mismatch, "checkedCandidates": agreement_checked})

    # Segment classification for accepted taps (both kernels recorded).
    for cname in CAT_DEFS:
        results_by_kernel = {}
        for kern_label, cat_key in (("fp", "catFp"), ("conn", "catConn")):
            sels = selections[kern_label][cname]
            jobs = []  # (sel_index, tx, ty, apart, wpart, bridge)
            for si, sel in enumerate(sels):
                if sel[cat_key] != 1:
                    continue
                u, v = sel["uv"]
                x0 = int(math.floor(min(max(u, 0.0), sel["camW"] - 1.0)))
                y0 = int(math.floor(min(max(v, 0.0), sel["camH"] - 1.0)))
                if cname.startswith("clean"):
                    # Farthest tap (W83 clean convention).
                    best_slot, best_d2 = 15, -1.0
                    for slot in range(16):
                        tx, ty = x0 - 1 + (slot % 4), y0 - 1 + (slot // 4)
                        d2 = (tx - u) ** 2 + (ty - v) ** 2
                        if d2 > best_d2:
                            best_d2, best_slot = d2, slot
                    slots = [best_slot]
                else:
                    slots = [s for s in range(16)
                             if sel["winnerParts"][s] not in (sel["anchorPart"],)
                             and sel["winnerParts"][s] != -9]
                    if cname == "slit_wide_cross":
                        slots = [s for s in slots if sel["winnerParts"][s] == sel["winnerPart"]]
                for slot in slots:
                    jobs.append((si, x0 - 1 + (slot % 4), y0 - 1 + (slot // 4),
                                 sel["anchorPart"], sel["winnerPart"], sel["bridgePart"]))
            # Raycast batched per (variant, view).
            by_vv = {}
            for ji, (si, tx, ty, apart, wpart, bridge) in enumerate(jobs):
                sel = sels[si]
                by_vv.setdefault((sel["variant"], sel["view"]), []).append(ji)
            hitparts = [None] * len(jobs)
            for (vname, vi), jis in by_vv.items():
                pts = []
                for ji in jis:
                    si, tx, ty, apart, wpart, bridge = jobs[ji]
                    u, v = sels[si]["uv"]
                    pts += [(u + (tx - u) * (j / (steps - 1)), v + (ty - v) * (j / (steps - 1)))
                            for j in range(steps)]
                hits = raycast_filtered(vname, vi, np.array(pts, dtype=np.float64))
                d = oracle_data[vname]
                compof = d["compof"]
                hp_all = [(-1 if h < 0 else int(PART_TABLE[int(compof[int(h)])])) for h in hits]
                for k, ji in enumerate(jis):
                    hitparts[ji] = hp_all[k * steps:(k + 1) * steps]
            cross = 0
            for ji, (si, tx, ty, apart, wpart, bridge) in enumerate(jobs):
                if segment_crosses(hitparts[ji], apart, wpart, bridge):
                    cross += 1
            results_by_kernel[kern_label] = {
                "acceptedCandidatesSelected": len({j[0] for j in jobs}),
                "taps": len(jobs),
                "segmentCrossTaps": cross,
                "segmentCrossFrac": (cross / len(jobs)) if jobs else 0.0,
            }
        oracle[cname] = {
            "tappedPooled": sum(tapped_counts[cname].values()),
            "tappedPerView": tapped_counts[cname],
            "acceptedTotal": acc_counts[cname],
            "selectedPerView": {"fp": sel_counts["fp"][cname], "conn": sel_counts["conn"][cname]},
            "fp": results_by_kernel["fp"],
            "conn": results_by_kernel["conn"],
        }
        # FP gates.
        if cname == "slit_sub_cross":
            chk(diagnostic, "oracle_fp_slit_sub_segment_clean",
                results_by_kernel["fp"]["taps"] >= DIAGNOSTIC["oracle_min_pooled"] and
                results_by_kernel["fp"]["segmentCrossFrac"] <= DIAGNOSTIC["oracle_cross_segment_max"],
                results_by_kernel["fp"])
        elif cname in ("slit_wide_cross", "curl_cross", "disc_cross", "close_cross"):
            chk(diagnostic, f"oracle_fp_{cname}_zero_accepted",
                acc_counts[cname]["fp"] == 0,
                {"acceptedTotal": acc_counts[cname], "fpSegment": results_by_kernel["fp"]})
        elif cname.startswith("clean"):
            chk(diagnostic, f"oracle_fp_{cname}_segment_clean",
                results_by_kernel["fp"]["taps"] >= DIAGNOSTIC["oracle_min_pooled"] and
                results_by_kernel["fp"]["segmentCrossFrac"] <= DIAGNOSTIC["oracle_clean_segment_max"],
                results_by_kernel["fp"])

    # Timing (retained bounds, incl. preparation).
    timing = {}
    for kern in KERNELS:
        tp = results / f"timing-{kern}.json"
        timing[kern] = json.loads(tp.read_text(encoding="utf-8")) if tp.is_file() else {}
    timing_by_variant = {}
    have_timing = True
    for kern in KERNELS:
        doc = timing.get(kern, {})
        entries = {e.get("variantName"): e for e in doc.get("variants", [])}
        timing_by_variant[kern] = entries
        if doc.get("kernelId") != KERNEL_IDS[kern] or len(entries) != 9:
            have_timing = False
    def _med(vals):
        vals = sorted(vals)
        return vals[len(vals) // 2] if vals else float("inf")
    med_ratio = min_ratio = prep_ratio = float("inf")
    ws_ok = False
    if have_timing:
        med_bil = _med([timing_by_variant["bil"][vn]["medianSeconds"] for vn in VARIANT_NAMES])
        med_fp = _med([timing_by_variant["fp"][vn]["medianSeconds"] for vn in VARIANT_NAMES])
        min_bil = _med([timing_by_variant["bil"][vn]["minSeconds"] for vn in VARIANT_NAMES])
        min_fp = _med([timing_by_variant["fp"][vn]["minSeconds"] for vn in VARIANT_NAMES])
        prep_fp = _med([timing_by_variant["fp"][vn].get("fpBuildSeconds", 0.0) for vn in VARIANT_NAMES])
        med_ratio = med_fp / med_bil if med_bil > 0 else float("inf")
        min_ratio = min_fp / min_bil if min_bil > 0 else float("inf")
        prep_ratio = (med_fp + prep_fp) / med_bil if med_bil > 0 else float("inf")
        ws_ok = timing["fp"].get("peakWorkingSetBytes", 0) <= \
            timing["bil"].get("peakWorkingSetBytes", 0) * (1.0 + DIAGNOSTIC["timing_peak_ws_fraction_max"]) + \
            DIAGNOSTIC["timing_peak_ws_abs_bytes_max"]
    chk(diagnostic, "timing_median_ratio_fp",
        have_timing and med_ratio <= DIAGNOSTIC["timing_median_ratio_max"],
        {"medianRatio": med_ratio, "prepInclusiveRatio": prep_ratio})
    chk(diagnostic, "timing_min_ratio_fp",
        have_timing and min_ratio <= DIAGNOSTIC["timing_min_ratio_max"],
        {"minRatio": min_ratio})
    chk(diagnostic, "timing_prep_inclusive_ratio_fp",
        have_timing and prep_ratio <= DIAGNOSTIC["timing_median_ratio_max"],
        {"prepInclusiveRatio": prep_ratio, "medianRatio": med_ratio})
    chk(diagnostic, "timing_working_set_fp", bool(ws_ok),
        {"bilPeakWs": timing.get("bil", {}).get("peakWorkingSetBytes"),
         "fpPeakWs": timing.get("fp", {}).get("peakWorkingSetBytes"),
         "connPeakWs": timing.get("conn", {}).get("peakWorkingSetBytes")})
    chk(sanity, "timing_records_present", have_timing,
        {k: (timing.get(k, {}).get("kernelId"), len(timing_by_variant.get(k, {}))) for k in KERNELS})

    # W72 absolute gates (separate verdicts per kernel, per variant).
    w72 = {}
    for kern in KERNELS:
        checks = {}
        npass = 0
        total = 0
        for vname in VARIANT_NAMES:
            _, directed_probe = E.component_map_from_geometry(runs[kern]["by_variant"][vname])
            directed_set = set(directed_probe)
            views = masks_by_variant[vname]["views"]
            for pat in PATTERNS:
                mm = runs[kern]["by_variant"][vname]["patterns"][pat]["sources"]["point"]["metrics"]
                ext = pooled[vname][pat][kern]["interior"]
                lum_a, lum_b = [], []
                for vi, v in enumerate(views):
                    lum_a.append(_lum(sampled_all[vname][(kern, pat)][vi])[v["interior"]])
                    lum_b.append(_lum(cont_all[vname][pat][vi])[v["interior"]])
                ssim = E.pooled_global_ssim(lum_a, lum_b)
                g = glbs[(vname, kern, pat)]
                directed = [tuple(E._pos_key(g["positions"][vtx]) for vtx in tri) for tri in g["tris"]]
                agree = sum(1 for d in directed if d in directed_set) / max(1, len(directed))
                seam_vacuous = mm["seamSamples"] == 0
                rows = {
                    "coverage": (mm["coverageOfTriangleTexels"] >= W72_ABSOLUTE["coverage_of_triangle_texels_min"], mm["coverageOfTriangleTexels"]),
                    "leaked": (mm["leakedTexels"] <= W72_ABSOLUTE["leaked_texels_max"], mm["leakedTexels"]),
                    "sharpness": (mm["sharpnessRatio"] >= W72_ABSOLUTE["sharpness_min"], mm["sharpnessRatio"]),
                    "seam": ((mm["seamErrorMean"] <= W72_ABSOLUTE["seam_mean_max"]) if not seam_vacuous else False, mm["seamErrorMean"]),
                    "distortion": (mm["distortionMax"] <= W72_ABSOLUTE["distortion_max"], mm["distortionMax"]),
                    "externalPsnr": (ext["psnr"] >= W72_ABSOLUTE["heldout_psnr_min_db"], ext["psnr"]),
                    "externalSsim": (ssim >= W72_ABSOLUTE["heldout_ssim_min"], ssim),
                    "externalMae": (ext["mae"] <= W72_ABSOLUTE["heldout_mae_max"], ext["mae"]),
                    "holes": (holes_all[vname][(kern, pat)] <= W72_ABSOLUTE["heldout_holes_max"], holes_all[vname][(kern, pat)]),
                    "winding": (agree >= W72_ABSOLUTE["winding_agreement_min"], agree),
                }
                for name, (ok, val) in rows.items():
                    checks[f"{vname}|{pat}_{name}"] = {"ok": bool(ok), "value": val,
                                                       "vacuous": bool(name == "seam" and seam_vacuous)}
                    npass += int(bool(ok))
                    total += 1
        w72[kern] = {"passed": npass, "total": total, "checks": checks}

    sanity_pass = all(v["ok"] for v in sanity.values())
    diagnostic_pass = all(v["ok"] for v in diagnostic.values())
    if not sanity_pass:
        verdict_kernel = "FAIL-SANITY"
    elif diagnostic_pass:
        verdict_kernel = "FP-STRESS-PASS"
    else:
        verdict_kernel = "FP-STRESS-REJECTED"
    summary = {
        "config": prereg.get("config") if frozen else expected_config(root, probe_config),
        "devUnfrozen": not frozen,
        "maskHashByVariant": {vn: masks_by_variant[vn]["hash"] for vn in VARIANT_NAMES},
        "maskCountsByVariant": {vn: masks_by_variant[vn]["counts"] for vn in VARIANT_NAMES},
        "verdictSanity": "PASS" if sanity_pass else "FAIL",
        "sanityPassed": sum(1 for v in sanity.values() if v["ok"]),
        "sanityTotal": len(sanity),
        "verdictDiagnostic": "PASS" if diagnostic_pass else "FAIL",
        "diagnosticPassed": sum(1 for v in diagnostic.values() if v["ok"]),
        "diagnosticTotal": len(diagnostic),
        "verdictKernel": verdict_kernel,
        "verdictW72AbsoluteBil": "PASS" if w72["bil"]["passed"] == w72["bil"]["total"] else "FAIL",
        "verdictW72AbsoluteConn": "PASS" if w72["conn"]["passed"] == w72["conn"]["total"] else "FAIL",
        "verdictW72AbsoluteFp": "PASS" if w72["fp"]["passed"] == w72["fp"]["total"] else "FAIL",
        "w72": w72,
        "sanity": sanity,
        "diagnostic": diagnostic,
        "pooled": pooled,
        "strata": strata_results,
        "worstStrataDeltaDb": worst_strata_delta,
        "sineAttributionPanel": {
            "ampBil": amp["bil"], "ampConn": amp["conn"], "ampFp": amp["fp"],
            "ampGainFp": fp_amp_gain, "ampGainConn": conn_amp_gain,
            "psnrGainDbFp": fp_sine_gain, "psnrGainDbConn": conn_sine_gain,
            "trimmedL0RatioFp": trimmed_fp, "trimmedL0RatioConn": trimmed_conn,
            "trimmedCandidates": int(eb.size), "trimThreshold": thr,
            "bilPsnr": panel_psnr["bil"], "connPsnr": panel_psnr["conn"], "fpPsnr": panel_psnr["fp"]},
        "tessellation": tessellation,
        "acceptanceFpByVariant": {vn: acceptance_fp[vn] for vn in VARIANT_NAMES},
        "acceptanceConnByVariant": {vn: acceptance_conn[vn] for vn in VARIANT_NAMES},
        "oracle": oracle,
        "oracleAgreement": {"mismatches": agreement_mismatch, "checked": agreement_checked},
        "timing": {"bil": timing.get("bil", {}), "conn": timing.get("conn", {}),
                   "fp": timing.get("fp", {}), "medianRatioFp": med_ratio,
                   "minRatioFp": min_ratio, "prepInclusiveRatioFp": prep_ratio},
    }
    (results / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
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
            print(json.dumps({"problems": sorted(set(problems)),
                              "minimaViolated": details.get("minimaViolated", [])[:20],
                              "maskHash": details.get("maskHash")}, indent=1, sort_keys=True))
            append_stage(root, results, stage, [], extra={"preflight": details, "passed": False, "seconds": el})
            return 2
        print(f"PREFLIGHT-PASS checked={details.get('checkedFiles')} "
              f"expected={details.get('expectedFiles')} dev={args.probe_config == 'dev'}")
        append_stage(root, results, stage, [], extra={"preflight": details, "passed": True, "seconds": el})
        return 0

    require_stage(root, results, "preflight")
    pre = [r for r in read_stages(root, results) if r["stage"] == "preflight"][-1]
    if not pre["extra"].get("passed"):
        print("ABORT preflight failed; fail closed (zero launches)")
        return 2
    refuse_if_done(root, results, stage)
    launches = []

    if stage == "raster-check":
        return E82.raster_check_stage(root, results)

    require_stage(root, results, "raster-check")
    require_passed(root, results, "raster-check")

    if stage == "build-probe":
        for kern in KERNELS:
            launches.append(build_probe(root, results, tmp_root / f"build-{kern}",
                                        build_dir_name=f"build-probe-{kern}", kernel=kern))
        ok = all(x["rc"] == 0 for x in launches)
        append_stage(root, results, stage, launches, extra={"passed": ok})
        return 0 if ok else 2

    require_stage(root, results, "build-probe")

    if stage == "run-probe":
        for kern in KERNELS:
            exe = root / f"build-probe-{kern}" / f"w84_probe_{kern}.exe"
            run_dir = results / f"run-{kern}"
            run_dir.mkdir(parents=True, exist_ok=True)
            e = run_launch(root, results, f"probe:{kern}",
                           [str(exe), "--config", args.probe_config, "--outdir", run_dir.as_posix()],
                           cwd=run_dir, tmp_root=run_dir / "tmp",
                           save_stdout=run_dir / "stdout.txt")
            launches.append(e)
            out_file = run_dir / "stdout.txt"
            payload = ""
            if out_file.is_file():
                # Probe root JSON spans one line per variant fragment
                # (each fragment ends with a newline); take the whole
                # stdout payload before run_launch's STDERR separator.
                payload = out_file.read_text(encoding="utf-8", newline="").split("\nSTDERR\n", 1)[0].strip()
            try:
                json.loads(payload)
                parse_ok = True
            except Exception:
                parse_ok = False
            (results / f"probe-{kern}.json").write_text(payload + "\n", encoding="utf-8", newline="\n")
            launches[-1]["jsonParseOk"] = parse_ok
        ok = all(x["rc"] == 0 and x.get("jsonParseOk") for x in launches)
        append_stage(root, results, stage, launches, extra={"passed": ok})
        return 0 if ok else 2

    require_stage(root, results, "run-probe")

    if stage == "run-timing":
        for kern in KERNELS:
            exe = root / f"build-probe-{kern}" / f"w84_probe_{kern}.exe"
            run_dir = results / f"timing-{kern}"
            run_dir.mkdir(parents=True, exist_ok=True)
            e = run_launch(root, results, f"timing:{kern}",
                           [str(exe), "--config", args.probe_config, "--timing-only",
                            "--outdir", run_dir.as_posix()],
                           cwd=run_dir, tmp_root=run_dir / "tmp",
                           save_stdout=run_dir / "stdout.txt")
            launches.append(e)
            out_file = run_dir / "stdout.txt"
            payload = ""
            if out_file.is_file():
                payload = out_file.read_text(encoding="utf-8", newline="").split("\nSTDERR\n", 1)[0].strip()
            try:
                json.loads(payload)
                parse_ok = True
            except Exception:
                parse_ok = False
            (results / f"timing-{kern}.json").write_text(payload + "\n", encoding="utf-8", newline="\n")
            launches[-1]["jsonParseOk"] = parse_ok
        ok = all(x["rc"] == 0 and x.get("jsonParseOk") for x in launches)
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
                            "verdictDiagnostic": summary.get("verdictDiagnostic") if summary else None,
                            "verdictKernel": summary.get("verdictKernel") if summary else None,
                            "verdictW72AbsoluteBil": summary.get("verdictW72AbsoluteBil") if summary else None,
                            "verdictW72AbsoluteConn": summary.get("verdictW72AbsoluteConn") if summary else None,
                            "verdictW72AbsoluteFp": summary.get("verdictW72AbsoluteFp") if summary else None})
        return 0 if ok else 2

    require_stage(root, results, "external")

    if stage == "finalize":
        summary = json.loads((results / "summary.json").read_text(encoding="utf-8"))
        all_launches = []
        for rec in read_stages(root, results):
            all_launches.extend(rec.get("launches", []))
        total = round(sum(e["seconds"] for e in all_launches), 3)
        slowest = max(all_launches, key=lambda e: e["seconds"]) if all_launches else None
        summary["launchTiming"] = {"launchCount": len(all_launches), "totalSeconds": total,
                                   "slowestLaunch": slowest}
        (results / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        append_stage(root, results, stage, launches,
                     extra={"passed": True, "verdictDiagnostic": summary["verdictDiagnostic"],
                            "verdictKernel": summary["verdictKernel"],
                            "verdictW72AbsoluteBil": summary.get("verdictW72AbsoluteBil"),
                            "verdictW72AbsoluteConn": summary.get("verdictW72AbsoluteConn"),
                            "verdictW72AbsoluteFp": summary.get("verdictW72AbsoluteFp")})
        entries = []
        for path in sorted(results.rglob("*")):
            if path.is_file() and path.name != "SHA256SUMS":
                entries.append((path.relative_to(results).as_posix(), sha256_file(path)))
        sums = "".join(f"{h}  {rel}\n" for rel, h in entries)
        (results / "SHA256SUMS").write_bytes(sums.encode("utf-8"))
        verified = sum(1 for rel, h in entries if sha256_file(results / rel) == h)
        print(f"[finalize] SHA256SUMS entries={len(entries)} verified={verified} "
              f"diagnostic={summary['verdictDiagnostic']} kernel={summary['verdictKernel']} "
              f"w72bil={summary.get('verdictW72AbsoluteBil')} "
              f"w72conn={summary.get('verdictW72AbsoluteConn')} "
              f"w72fp={summary.get('verdictW72AbsoluteFp')}")
        return 0

    print(f"ABORT unknown stage {stage}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
