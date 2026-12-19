#!/usr/bin/env python3
"""W82 evaluator (evaluation only): fail-closed staged paired source-kernel
experiment. The W82 probe is built four times (production bilinear; the
hash-verified unchanged W79 relative-depth guard overlay from
tools/w79_gen_overlay.py as control; the FROZEN W81 plane-consistency overlay
from tools/w81_gen_overlay.py by reference as control; and the W82
connectivity overlay from tools/w82_gen_overlay.py as the single candidate)
and run on identical fresh synthetic inputs. `external` compares all four on
frozen matched masks with decoded GLBs under the retained W81 diagnostic
gates repointed at the connectivity kernel (per-view/component/band strata,
sine attribution incl. PSNR gain >= +1.0 dB and paired L0 trimmed ratio
<= 0.60, overshoot, timing), plus W82 gates: raster depth/coverage byte
equality vs production (raster-check stage), winner-ID validity, same-
connected folded-flap rejection vs curved-main acceptance, and the retained
crossing/ringing/seam isolations. The W72 absolute gates are reported
separately per kernel.

Reuse by reference: pure helpers (GLB decode, matched masks, metrics, stage
receipts, launches, hashing, source lists, W72 thresholds and the W81
diagnostic bound values) are imported from tools/w81_evaluate.py unchanged;
this module adds only the W82 constants, stages, and external verdict logic.

Stages, each refusing to rerun (single prospective run):
  preflight | raster-check | build-probe | run-probe | run-timing | external
  | finalize

`build-probe-raw` is pre-freeze tooling only (bilinear probe, geometry-only
canonical GLB for freezing matched-mask hashes; see w82_freeze.py). It needs
the W82 overlays generated first (tools/w82_gen_overlay.py into <root>/overlay).

Usage:
  python tools/w82_evaluate.py --root D:/ARCMesh/W82-... --stage preflight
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
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w81_evaluate as E  # noqa: E402  (W81 harness reused by reference)

REPO = E.REPO
sha256_file = E.sha256_file
read_stages = E.read_stages
append_stage = E.append_stage
run_launch = E.run_launch
require_stage = E.require_stage
refuse_if_done = E.refuse_if_done
compute_masks = E.compute_masks
glb_geometry = E.glb_geometry
read_bin = E.read_bin
mask_metrics = E.mask_metrics
pool_metrics = E.pool_metrics
lum_of = E.lum_of
texel_metrics = E.texel_metrics
wrap_angle = E.wrap_angle
pooled_global_ssim = E.pooled_global_ssim
predicted_png_byte = E.predicted_png_byte
oracle_byte_scalar = E.oracle_byte_scalar
oracle_byte_decimal = E.oracle_byte_decimal
weld_map = E.weld_map
sample_png_bilinear = E.sample_png_bilinear
linear_to_srgb_np = E.linear_to_srgb_np
srgb_to_linear_np = E.srgb_to_linear_np
component_map_from_geometry = E.component_map_from_geometry
pos_key = E._pos_key
W72_ABSOLUTE = E.W72_ABSOLUTE
CL_FLAGS = E.CL_FLAGS
CL_LIBS = E.CL_LIBS
VCVARS = E.VCVARS

W82_TOOLS = ["tools/w82_probe.cpp", "tools/w82_evaluate.py", "tools/w82_freeze.py",
             "tools/w82_gen_overlay.py", "tools/w82_raster_check.cpp",
             "tools/w81_probe.cpp", "tools/w81_evaluate.py", "tools/w81_freeze.py",
             "tools/w81_gen_overlay.py", "tools/w79_gen_overlay.py"]
PREREG = "Docs/07_validation/w82_preregistration.md"
KERNELS = ("bil", "guard", "plane", "conn")
KERNEL_NAMES = {"bil": "bilinear-prod",
                "guard": "guarded-catmullrom-overlay",
                "plane": "planeguarded-catmullrom-overlay",
                "conn": "connectivityguarded-catmullrom-overlay"}
KERNEL_IDS = {"bil": 0, "guard": 1, "plane": 2, "conn": 3}
PATTERNS = E.PATTERNS
SOURCES = E.SOURCES
COMPONENT_NAMES = list(E.COMPONENT_NAMES) + ["folded_flap"]
FLAT8 = np.array([
    [0.72, 0.28, 0.45], [0.15, 0.85, 0.30], [0.30, 0.40, 0.90],
    [0.85, 0.75, 0.20], [0.90, 0.20, 0.25], [0.10, 0.85, 0.70],
    [0.45, 0.35, 0.80], [0.08, 0.95, 0.88],
])
STRATA_MINIMA = {**{k: dict(v) for k, v in E.STRATA_MINIMA.items()},
                 7: {"interior": 150, "band": 60}}
DENOMINATORS = {
    "prospective": {
        "held0_pixels": 150 * 116, "held1_pixels": 144 * 108, "held2_pixels": 156 * 116,
        "bake_views": 7, "held_views": 3,
    },
    "dev": {
        "held0_pixels": 132 * 102, "held1_pixels": 128 * 96, "held2_pixels": 138 * 100,
        "bake_views": 7, "held_views": 3,
    },
}
# Retained W81 bound VALUES (imported dict) repointed at the connectivity
# kernel, plus the frozen W82 constants/gates (see w82_preregistration.md).
DIAGNOSTIC = dict(E.DIAGNOSTIC)
DIAGNOSTIC.update({
    "sine_conn_amp_gain_min": E.DIAGNOSTIC["sine_plane_amp_gain_min"],
    "sine_conn_amp_floor_min": E.DIAGNOSTIC["sine_plane_amp_floor_min"],
    "sine_conn_psnr_gain_min_db": E.DIAGNOSTIC["sine_plane_psnr_gain_min_db"],
    "sine_conn_l0_mse_ratio_max": E.DIAGNOSTIC["sine_plane_l0_mse_ratio_max"],
    "conn_max_hops": 6,
    "conn_min_normal_dot": 0.7660444431189780364,  # cos(40 degrees)
    "conn_min_sin_triangle": 1e-3,
    "conn_pooled_accept_min": 0.05,
    "conn_steep_accept_min": 0.50,
    "conn_main_accept_min": 0.35,
    "conn_flap_accept_min": 0.25,
    "cross_accepted_fraction_max_conn": 0.02,
})


def field_rgb(world, component, pattern, params):
    """W81 field formula (imported), with the W82 8-entry flat table."""
    if pattern == "flat":
        comp = np.asarray(component)
        idx = np.clip(comp.astype(np.int64), 0, 7)
        out = FLAT8[idx]
        out = np.where((comp < 0)[..., None], 0.5, out)
        return np.array(out, dtype=np.float64)
    return E.field_rgb_np(world, component, pattern, params)


def prod_source_files():
    return E.prod_source_files()


def required_files():
    files = {}
    for rel in W82_TOOLS + prod_source_files() + [PREREG]:
        files[Path(rel).as_posix()] = REPO / rel
    return files


def expected_config(root, probe_config):
    return {
        "root": Path(root).as_posix(),
        "probe_config": probe_config,
        "raster": "production src/geometry/raster.cpp (integer pixel centres); "
                  "probe builds link the additive W82 ID raster overlay (proven "
                  "byte-identical depth/coverage by the raster-check stage)",
        "compiler": "MSVC cl via VS2022 vcvars64, " + CL_FLAGS,
        "w72_absolute": dict(W72_ABSOLUTE),
        "diagnostic": dict(DIAGNOSTIC),
        "denominators": DENOMINATORS[probe_config],
        "patterns": list(PATTERNS),
        "sources": list(SOURCES),
        "kernels": list(KERNELS),
        "kernel_names": dict(KERNEL_NAMES),
        "overlay": "overlay/bake_guard.cpp (tools/w79_gen_overlay.py, hash-verified "
                   "unchanged vs W79) + overlay/bake_plane.cpp (tools/w81_gen_overlay.py, "
                   "frozen W81) + overlay/bake_conn.cpp + overlay/raster_id.cpp + overlay "
                   "headers (tools/w82_gen_overlay.py); all hash-bound at freeze",
        "stages": ["preflight", "raster-check", "build-probe", "run-probe",
                   "run-timing", "external", "finalize"],
    }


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
        probe_src = REPO / "tools/w82_probe.cpp"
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
        except Exception as exc:
            problems.append("mask_recompute_failed")
            details["maskError"] = repr(exc)
    ov = prereg.get("overlay", {})
    overlay_specs = [
        ("guard", "overlay/bake_guard.cpp", "overlay/bake_guard.diff",
         ov.get("overlayGuardSha256"), ov.get("overlayGuardDiffSha256"),
         ("sampleGuardedCatmullRom", "occlusionMarginRelative", "depthMap", "levelIndex == 0")),
        ("plane", "overlay/bake_plane.cpp", "overlay/bake_plane.diff",
         ov.get("overlayPlaneSha256"), ov.get("overlayPlaneDiffSha256"),
         ("samplePlaneGuardedCatmullRom", "planePredictedDepth", "kPlaneTolRel",
          "depthMap", "levelIndex == 0", "position0")),
        ("conn", "overlay/bake_conn.cpp", "overlay/bake_conn.diff",
         ov.get("overlayConnSha256"), ov.get("overlayConnDiffSha256"),
         ("sampleConnectivityGuardedCatmullRom", "connLocallyLinked",
          "buildConnectivityAdjacency", "triangleIdMap", "sourceTriangle",
          "connAdjacency", "kConnMaxHops", "levelIndex == 0")),
        ("rasterid", "overlay/raster_id.cpp", "overlay/raster_id.diff",
         ov.get("overlayRasterSha256"), ov.get("overlayRasterDiffSha256"),
         ("view.triangleId[index]", "triangleIndex", "view.triangleId.assign")),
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
    if sha256_file(REPO / "src/geometry/bake.cpp") != ov.get("prodBakeSha256"):
        problems.append("prod_bake_changed_since_overlay")
    if sha256_file(REPO / "src/geometry/raster.cpp") != ov.get("prodRasterSha256"):
        problems.append("prod_raster_changed_since_overlay")
    details["checkedFiles"] = checked
    details["expectedFiles"] = len(required)
    return sorted(set(problems)), details


def _overlay_bake_for(root, kernel):
    return {"guard": "overlay/bake_guard.cpp",
            "plane": "overlay/bake_plane.cpp",
            "conn": "overlay/bake_conn.cpp"}.get(kernel)


def build_probe(root, results, tmp_root, build_dir_name="build-probe", kernel="bil"):
    name = f"w82_probe_{kernel}"
    build_dir = Path(root) / build_dir_name
    obj_dir = build_dir / "obj" / name
    obj_dir.mkdir(parents=True, exist_ok=True)
    exe = build_dir / f"{name}.exe"
    overlay_include = Path(root) / "overlay" / "include"
    raster_overlay = Path(root) / "overlay" / "raster_id.cpp"
    for needed in (overlay_include / "geometry" / "raster.h",
                   overlay_include / "geometry" / "bake.h", raster_overlay):
        if not needed.is_file():
            print(f"ABORT W82 overlay missing: {needed} (run tools/w82_gen_overlay.py)")
            raise SystemExit(2)
    sources = [str(REPO / "tools/w82_probe.cpp")]
    geo = list(E.GEO_SOURCES)
    overlay_rel = _overlay_bake_for(root, kernel)
    resolved = []
    for rel in geo:
        if rel == "src/geometry/raster.cpp":
            resolved.append(str(raster_overlay))
        elif overlay_rel is not None and rel == "src/geometry/bake.cpp":
            overlay = Path(root) / overlay_rel
            if not overlay.is_file():
                print(f"ABORT {kernel} overlay missing: {overlay} (run overlay generators)")
                raise SystemExit(2)
            resolved.append(str(overlay))
        else:
            resolved.append(str(REPO / rel))
    sources += resolved
    sources += [str(REPO / s) for s in E.IMAGE_SOURCES + E.EXTRA_SOURCES]
    flags = CL_FLAGS + f" /D W82_KERNEL={KERNEL_IDS[kernel]}"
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


def build_raster_check(root, results, tmp_root, variant):
    name = f"w82_raster_check_{variant}"
    build_dir = Path(root) / f"build-rastercheck-{variant}"
    obj_dir = build_dir / "obj" / name
    obj_dir.mkdir(parents=True, exist_ok=True)
    exe = build_dir / f"{name}.exe"
    geo = list(E.GEO_SOURCES)
    sources = [str(REPO / "tools/w82_raster_check.cpp")]
    includes = []
    defines = ""
    if variant == "id":
        overlay_include = Path(root) / "overlay" / "include"
        raster_overlay = Path(root) / "overlay" / "raster_id.cpp"
        bake_overlay = Path(root) / "overlay" / "bake_conn.cpp"
        for needed in (overlay_include / "geometry" / "raster.h",
                       overlay_include / "geometry" / "bake.h",
                       raster_overlay, bake_overlay):
            if not needed.is_file():
                print(f"ABORT W82 overlay missing: {needed} (run tools/w82_gen_overlay.py)")
                raise SystemExit(2)
        includes = [f"/I{overlay_include.as_posix()}"]
        defines = " /D W82_IDS=1"
        resolved = []
        for rel in geo:
            if rel == "src/geometry/raster.cpp":
                resolved.append(str(raster_overlay))
            elif rel == "src/geometry/bake.cpp":
                resolved.append(str(bake_overlay))
            else:
                resolved.append(str(REPO / rel))
        sources += resolved
    else:
        sources += [str(REPO / rel) for rel in geo]
    sources += [str(REPO / s) for s in E.IMAGE_SOURCES]
    flags = CL_FLAGS + defines
    rsp_lines = [flags] + includes + [f"/I{REPO.as_posix()}/src",
                                      "/Fo" + obj_dir.as_posix() + "\\",
                                      "/Fe" + exe.as_posix()]
    rsp_lines += sources
    rsp_lines.append(CL_LIBS)
    rsp = build_dir / f"{name}.rsp"
    rsp.write_text("\n".join(rsp_lines) + "\n", encoding="utf-8", newline="\n")
    bat = build_dir / f"{name}.bat"
    bat.write_text(f'@echo off\ncall "{VCVARS}" >nul\ncl @{rsp.name}\n', encoding="utf-8", newline="\n")
    return run_launch(root, results, f"build:{name}", ["cmd", "/c", str(bat)],
                      cwd=build_dir, tmp_root=tmp_root, save_stdout=build_dir / f"{name}.build.log")


def raster_check_stage(root, results):
    launches = []
    tmp_root = Path(root) / "work" / "tmp" / "rastercheck"
    for variant in ("prod", "id"):
        launches.append(build_raster_check(root, results, tmp_root / f"build-{variant}", variant))
    ok = all(x["rc"] == 0 for x in launches)
    detail = {"buildPassed": bool(ok)}
    if ok:
        for variant in ("prod", "id"):
            exe = Path(root) / f"build-rastercheck-{variant}" / f"w82_raster_check_{variant}.exe"
            run_dir = Path(results) / "rastercheck" / variant
            run_dir.mkdir(parents=True, exist_ok=True)
            e = run_launch(root, results, f"rastercheck:{variant}",
                           [str(exe), "--outdir", run_dir.as_posix()],
                           cwd=run_dir, tmp_root=run_dir / "tmp",
                           save_stdout=run_dir / "stdout.txt")
            launches.append(e)
            ok = ok and e["rc"] == 0
    if ok:
        diff_depth, diff_cov, compared = 0, 0, 0
        for vi in range(3):
            for suffix in ("_depth.f32", "_coverage.u8"):
                a = (Path(results) / "rastercheck" / "prod" / f"view{vi}{suffix}").read_bytes()
                b = (Path(results) / "rastercheck" / "id" / f"view{vi}{suffix}").read_bytes()
                compared += 1
                n = sum(1 for x, y in zip(a, b) if x != y) + abs(len(a) - len(b))
                if suffix.endswith("_depth.f32"):
                    diff_depth += n
                else:
                    diff_cov += n
        id_stdout = (Path(results) / "rastercheck" / "id" / "stdout.txt").read_text(
            encoding="utf-8").splitlines()[0]
        id_diag = json.loads(id_stdout)
        detail.update({
            "comparedFiles": compared,
            "depthDiffBytes": diff_depth,
            "coverageDiffBytes": diff_cov,
            "idDiag": id_diag,
            "depthCoverageByteIdentical": diff_depth == 0 and diff_cov == 0,
            "idsPlaneConsistent": bool(id_diag.get("idsBuild")) and all(
                v["invalidIdCovered"] == 0 and v["sentinelUncoveredElse"] == 0 and
                v["planeMismatchPixels"] == 0 for v in id_diag.get("views", [])),
        })
        ok = bool(detail["depthCoverageByteIdentical"] and detail["idsPlaneConsistent"])
    detail["passed"] = bool(ok)
    (Path(results) / "rastercheck.json").write_text(
        json.dumps(detail, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    append_stage(root, results, "raster-check", launches, extra=detail)
    return 0 if ok else 2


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
        probe_file = results / f"probe-{kern}.json"
        if not probe_file.is_file():
            print(f"ABORT missing {probe_file}")
            return 2, {}
        probe = json.loads(probe_file.read_text(encoding="utf-8"))
        runs[kern] = {"dir": results / f"run-{kern}",
                      "texbin": results / f"run-{kern}" / "texbin", "probe": probe}
    bil_probe = runs["bil"]["probe"]
    guard_probe = runs["guard"]["probe"]
    plane_probe = runs["plane"]["probe"]
    conn_probe = runs["conn"]["probe"]
    params = bil_probe["params"]
    sanity, diagnostic = {}, {}

    def chk(store, label, ok, detail):
        store[label] = {"ok": bool(ok), "status": "pass" if ok else "fail", "detail": detail}
        return bool(ok)

    for kern in KERNELS:
        chk(sanity, f"kernel_field_{kern}",
            runs[kern]["probe"].get("kernel") == KERNEL_NAMES[kern] and
            runs[kern]["probe"].get("kernelId") == KERNEL_IDS[kern],
            {"kernel": runs[kern]["probe"].get("kernel"),
             "kernelId": runs[kern]["probe"].get("kernelId")})
    masks = compute_masks(canon_path, geom)
    frozen_masks = prereg.get("masks", {})
    chk(sanity, "mask_hash_matches_frozen", masks["hash"] == frozen_masks.get("hash"),
        {"computed": masks["hash"], "frozen": frozen_masks.get("hash")})
    chk(sanity, "mask_counts_match_frozen", masks["counts"] == frozen_masks.get("counts"),
        {"computed": masks["counts"], "frozen": frozen_masks.get("counts")})
    for vi, cnt in enumerate(masks["counts"]):
        chk(sanity, f"denominator_view{vi}_positive", cnt["interior"] > 1000 and cnt["hit"] > 0, cnt)
        for comp in range(8):
            for zone in ("interior", "band"):
                have = cnt.get(f"comp{comp}{zone.capitalize()}", 0)
                chk(sanity, f"strata_minimum_v{vi}_c{comp}_{zone}",
                    have >= STRATA_MINIMA[comp][zone],
                    {"count": have, "minimum": STRATA_MINIMA[comp][zone],
                     "component": COMPONENT_NAMES[comp]})
    # Raster overlay identity: depth/coverage byte-equal to production, IDs true.
    rc_path = results / "rastercheck.json"
    rc_detail = json.loads(rc_path.read_text(encoding="utf-8")) if rc_path.is_file() else {}
    chk(sanity, "raster_depth_coverage_byte_identical_to_production",
        rc_detail.get("depthCoverageByteIdentical") is True,
        {"depthDiffBytes": rc_detail.get("depthDiffBytes"),
         "coverageDiffBytes": rc_detail.get("coverageDiffBytes")})
    chk(sanity, "raster_winner_ids_plane_consistent",
        rc_detail.get("idsPlaneConsistent") is True, rc_detail.get("idDiag"))
    rid = bil_probe.get("rasterIdDiag", [])
    chk(sanity, "raster_id_diag_probe",
        len(rid) == len(bil_probe["bakeCameras"]) and all(
            d["invalidIdCovered"] == 0 and d["sentinelUncoveredElse"] == 0 and
            d["planeMismatchPixels"] == 0 for d in rid),
        rid)
    chk(sanity, "input_hash_equal",
        len({runs[k]["probe"].get("inputHash") for k in KERNELS}) == 1,
        {k: runs[k]["probe"].get("inputHash") for k in KERNELS})
    for kern in KERNELS:
        chk(sanity, f"mesh_equal_geometry_{kern}",
            runs[kern]["probe"]["mesh"] == geom["mesh"], "exact JSON equality")
    chk(sanity, "atlas_hash_equal_all",
        all(runs[k]["probe"]["atlas"]["hash"] == geom["atlas"]["hash"] for k in KERNELS),
        {k: runs[k]["probe"]["atlas"]["hash"] for k in KERNELS} | {"geometry": geom["atlas"]["hash"]})
    chk(sanity, "cameras_equal_all",
        all(runs[k]["probe"]["bakeCameras"] == geom["bakeCameras"] and
            runs[k]["probe"]["heldCameras"] == geom["heldCameras"] for k in KERNELS),
        "exact JSON equality of camera blocks")
    chk(sanity, "params_equal",
        all(runs[k]["probe"]["params"] == params for k in KERNELS), "exact JSON equality")
    bake_ids = {int(c["id"]) for c in bil_probe["bakeCameras"]}
    held_ids = {int(c["id"]) for c in bil_probe["heldCameras"]}
    chk(sanity, "bake_held_disjoint", bake_ids.isdisjoint(held_ids),
        {"bake_ids": sorted(bake_ids), "held_ids": sorted(held_ids)})
    for kern in KERNELS:
        probe = runs[kern]["probe"]
        src_hash_ok = all(
            bil_probe["patterns"][pat]["sources"][src]["sourceViewHashes"] ==
            probe["patterns"][pat]["sources"][src]["sourceViewHashes"]
            for pat in PATTERNS for src in SOURCES)
        chk(sanity, f"source_hashes_equal_{kern}", src_hash_ok,
            "per-view source image FNV hashes identical across kernels")
        pooled_depth = max(d["maxRelNonBand"] for d in probe["depthDiag"])
        chk(sanity, f"prod_depth_exact_vs_analytic_{kern}",
            pooled_depth <= DIAGNOSTIC["prod_depth_max_rel_max"],
            {"pooledMaxRelNonBand": pooled_depth,
             "pooledMaxRelBothCovered": max(d["maxRelBothCovered"] for d in probe["depthDiag"]),
             "coverageDiffTotal": sum(d["coverageDiff"] for d in probe["depthDiag"]),
             "bandDepthDiffPixelsTotal": sum(d["bandDepthDiffPixels"] for d in probe["depthDiag"]),
             "note": "non-band pixels only: band pixels are where the two independent "
                     "casters legitimately pick adjacent triangles at silhouette/fold "
                     "edges; band disagreement counts are reported in depthDiag"})
    for pat in PATTERNS:
        for kern in KERNELS:
            fmax, n = 0.0, 0
            for sample in runs[kern]["probe"].get("truthSamples", []):
                if sample.get("pattern") != pat:
                    continue
                n += 1
                world = np.array(sample["world"], dtype=np.float64).reshape(1, 3)
                got = field_rgb(world, np.array([sample["component"]]), pat, params)[0]
                fmax = max(fmax, float(np.max(np.abs(got - np.array(sample["rgb"])))))
            chk(sanity, f"field_formula_{kern}_{pat}",
                n > 0 and fmax <= DIAGNOSTIC["field_formula_max_abs"],
                {"maxAbs": fmax, "samples": n})
    nyq = bil_probe["nyquist"]
    nyq_src = nyq["minSourcePxPerUnit"] / 2.0
    nyq_atlas = nyq["atlasTexelsPerUnitMin"] / 2.0
    for c in range(3):
        fmag = float(np.hypot(params["sineFx"][c], params["sineFy"][c]))
        bound = DIAGNOSTIC["sine_nyquist_factor"] * min(nyq_src, nyq_atlas)
        chk(sanity, f"sine_below_nyquist_ch{c}", fmag < bound,
            {"freqMag": fmag, "bound": bound, "nyquistSource": nyq_src, "nyquistAtlas": nyq_atlas})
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
                    {"validDiff": rep["singleViewValidDiffTexels"], "maxAbsDiff": rep["singleViewMaxAbsDiff"],
                     "checked": rep["singleViewCheckedTexels"]})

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

    glbs = {}
    variant_defs = []
    for pat in PATTERNS:
        variant_defs.append(("bil", pat, "idealPNG", bil_probe["patterns"][pat]["idealPointGlb"]))
        variant_defs.append(("bil", pat, "texintPNG", bil_probe["patterns"][pat]["idealTexintGlb"]))
        for kern in ("guard", "plane", "conn"):
            variant_defs.append((kern, pat, "idealPNG",
                                 runs[kern]["probe"]["patterns"][pat]["idealPointGlb"]))
        for src in SOURCES:
            for kern in KERNELS:
                prb = runs[kern]["probe"]
                variant_defs.append((kern, pat, f"bestPNG_{src}",
                                     prb["patterns"][pat]["sources"][src]["bestGlb"]))
                variant_defs.append((kern, pat, f"prodPNG_{src}",
                                     prb["patterns"][pat]["sources"][src]["prodGlb"]))
    canon_g = masks["canonical"]
    _, directed_probe = component_map_from_geometry(bil_probe)
    directed_probe_set = set(directed_probe)
    winding_by_variant = {}
    for kern, pat, vname, info in variant_defs:
        key = (kern, pat, vname)
        g = load_glb_variant(kern, f"{pat}/{vname}", info)
        glbs[key] = g
        weld, weld_count = weld_map(g["positions"])
        directed = [tuple(pos_key(g["positions"][v]) for v in tri) for tri in g["tris"]]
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
    for pat in PATTERNS:
        chk(sanity, f"ideal_glb_identical_across_kernels_{pat}",
            len({glbs[(k, pat, "idealPNG")]["sha256"] for k in KERNELS}) == 1,
            {k: glbs[(k, pat, "idealPNG")]["sha256"][:12] for k in KERNELS})

    atlas_w, atlas_h = bil_probe["atlas"]["width"], bil_probe["atlas"]["height"]
    ntex = atlas_w * atlas_h

    def texbin_rgb(kern, name):
        return read_bin(runs[kern]["texbin"] / name, np.float32, (ntex, 3)).astype(np.float64)

    def texbin_u8(kern, name):
        return read_bin(runs[kern]["texbin"] / name, np.uint8, (ntex,))

    def texbin_i32(kern, name):
        return read_bin(runs[kern]["texbin"] / name, np.int32, (ntex,))

    for shared in ("texel_world.f64", "texel_covered.u8", "texel_component.i8", "texel_edge.u8"):
        hashes = {k: sha256_file(runs[k]["texbin"] / shared) for k in KERNELS}
        chk(sanity, f"shared_texbin_equal_{shared}", len(set(hashes.values())) == 1,
            {k: v[:12] for k, v in hashes.items()})
    texel_world = read_bin(runs["bil"]["texbin"] / "texel_world.f64", np.float64, (ntex, 3))
    texel_covered = texbin_u8("bil", "texel_covered.u8") != 0
    texel_comp = read_bin(runs["bil"]["texbin"] / "texel_component.i8", np.int8, (ntex,)).astype(np.int64)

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

    boundary_detail = {"points": 0, "maxAbsDiff": 0.0}
    fx_, fy_ = params["fineX"], params["fineY"]
    test_points = []
    for k in (-40, -7, 0, 13, 55):
        for channel in range(3):
            off = 0.37 * channel - (0.29 if channel == 1 else 0.0)
            xb = k / fx_ - 3.0 - off
            for cand in (xb, math.nextafter(xb, math.inf), math.nextafter(xb, -math.inf)):
                test_points.append((cand, 0.37 * channel - 0.11, 0.29 - 0.07 * channel, channel))
    if np.any(texel_covered):
        xs = texel_world[texel_covered, 0]
        frac = np.abs((xs + 3.0) * fx_ - np.round((xs + 3.0) * fx_))
        j = int(np.argmin(frac))
        nearest = texel_world[texel_covered][j]
        boundary_detail["nearestTexelBoundaryFracDist"] = float(frac[j])
        for dx in (0.0, 1e-9, -1e-9):
            test_points.append((float(nearest[0]) + dx, float(nearest[1]), float(nearest[2]), 0))
    pts = np.array([[p[0], p[1], p[2]] for p in test_points], dtype=np.float64)
    got = field_rgb(pts, np.full(len(test_points), -1), "fine", params)
    for idx, (x, y, z, channel) in enumerate(test_points):
        expect = fine_value_scalar(x, y, z, channel, fx_, fy_)
        boundary_detail["maxAbsDiff"] = max(boundary_detail["maxAbsDiff"],
                                            abs(float(got[idx, channel]) - expect))
        boundary_detail["points"] += 1
    chk(sanity, "cell_boundary_control", boundary_detail["maxAbsDiff"] <= 1e-12, boundary_detail)

    control_values = [0.0, 1.0, 0.5, 0.0031308, 0.00313080000001, 1e-7, -0.25, 1.75,
                      0.25, 0.42, 0.68310845]
    for b in (0, 1, 64, 127, 128, 215, 254, 255):
        target = (b + 0.5) / 255.0
        lin = target / 12.92 if target <= 0.04045 else ((target + 0.055) / 1.055) ** 2.4
        control_values.append(float(np.float32(lin)))
    rng = np.random.default_rng(20261213)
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
    quant_specs = []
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

    views = masks["views"]
    cont_lin, cont_srgb = {}, {}
    for pat in PATTERNS:
        cont_lin[pat], cont_srgb[pat] = [], []
        for v in views:
            lin = field_rgb(v["hit"]["world"], v["comp"], pat, params)
            cont_lin[pat].append(lin)
            cont_srgb[pat].append(linear_to_srgb_np(lin))

    def float_atlas_srgb(lin_flat):
        img = np.clip(lin_flat.reshape(atlas_h, atlas_w, 3), 0.0, 1.0)
        return linear_to_srgb_np(img)

    sampled, holes, hole_masks = {}, {}, {}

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

    def variant_metrics(kern, pat, vname):
        entry = {"holesInterior": holes.get((kern, pat, vname), 0)}
        for mask_name in ("interior", "all", "band"):
            per_view = []
            for vi, v in enumerate(views):
                m = v["both"] if mask_name == "all" else v[mask_name]
                per_view.append(mask_metrics(sampled[(kern, pat, vname)][vi], cont_srgb[pat][vi], m))
            entry[mask_name] = pool_metrics(per_view)
        return entry

    pattern_results = {}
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

    chains = {}
    for pat in PATTERNS:
        def lum_cat(kern, vname, pat=pat):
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

    analytic_by_pat = {pat: field_rgb(texel_world, texel_comp, pat, params) for pat in PATTERNS}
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

    paired_l0 = {}
    nviews = len(bil_probe["bakeCameras"])
    category_counts = {k: {} for k in ("guard", "plane", "conn")}
    for pat in PATTERNS:
        paired_l0[pat] = {}
        for src in SOURCES:
            def load_l0(kern, suffix, pat=pat, src=src):
                return read_bin(runs[kern]["texbin"] / f"{pat}_{src}_{suffix}",
                                np.float32, (nviews * ntex, 3)).astype(np.float64)

            samples = {name: load_l0("bil", suf) for name, suf in
                       (("bil", "viewl0bil.f32"), ("cr", "viewl0cr.f32"),
                        ("guard", "viewl0guard.f32"), ("plane", "viewl0plane.f32"),
                        ("conn", "viewl0conn.f32"))}
            eq_runs = all(
                all(np.array_equal(samples[name], load_l0(k, suf)) for name, suf in
                    (("bil", "viewl0bil.f32"), ("cr", "viewl0cr.f32"),
                     ("guard", "viewl0guard.f32"), ("plane", "viewl0plane.f32"),
                     ("conn", "viewl0conn.f32")))
                for k in KERNELS)
            chk(sanity, f"paired_l0_replication_equal_{pat}_{src}", bool(eq_runs),
                "probe replication L0 samples (bil/CR/guard/plane/conn) identical in all four binaries")
            for kern, catfile, ncat in (("guard", "viewguardcat.u8", 9),
                                        ("plane", "viewplanecat.u8", 10),
                                        ("conn", "viewconncat.u8", 9)):
                cats = read_bin(runs[kern]["texbin"] / f"{pat}_{src}_{catfile}",
                                np.uint8, (nviews * ntex,))
                counts = {int(c): int(np.count_nonzero(cats == c)) for c in range(ncat)}
                category_counts[kern].setdefault(pat, {})[src] = counts
                acc = cats == 1
                fb = (cats >= 2) & (cats <= ncat - 1)
                chk(sanity, f"{kern}_exactness_{pat}_{src}",
                    bool(np.array_equal(samples[kern][acc], samples["cr"][acc])) and
                    bool(np.array_equal(samples[kern][fb], samples["bil"][fb])),
                    {"accepted": int(np.count_nonzero(acc)),
                     "fallback": int(np.count_nonzero(fb)), "catCounts": counts})
            bestview = texbin_i32("bil", f"{pat}_{src}_bestview.i32")
            mask = texel_covered & (bestview >= 0)
            idx = np.flatnonzero(mask)
            sel = {name: samples[name].reshape(nviews, ntex, 3)[bestview[idx], idx]
                   for name in samples}
            d = {name: sel[name] - analytic_by_pat[pat][idx] for name in sel}
            texel_err_bil = np.mean(d["bil"] ** 2, axis=1)
            cutoff = float(np.percentile(texel_err_bil, 95)) if idx.size else 0.0
            keep = texel_err_bil <= cutoff
            mse_t = {name: (float(np.mean(d[name][keep] ** 2)) if np.any(keep) else 0.0)
                     for name in d}
            mse_all = {name: float(np.mean(d[name] ** 2)) for name in d}
            paired_l0[pat][src] = {
                "texels": int(idx.size),
                **{f"mse{name.capitalize()}L0": mse_all[name] for name in mse_all},
                **{f"ratio{name.capitalize()}OverBil": (mse_all[name] / mse_all["bil"] if mse_all["bil"] > 0 else 0.0)
                   for name in mse_all if name != "bil"},
                **{f"mse{name.capitalize()}L0Trim95": mse_t[name] for name in mse_t},
                **{f"ratio{name.capitalize()}OverBilTrim95": (mse_t[name] / mse_t["bil"] if mse_t["bil"] > 0 else 0.0)
                   for name in mse_t if name != "bil"},
                "trimCutoffBilSqErr": cutoff,
                **{f"frac{name.capitalize()}Outside01Texels":
                   float(np.mean(np.any((sel[name] < 0.0) | (sel[name] > 1.0), axis=1)))
                   for name in sel if name != "bil"},
            }

    for pat in PATTERNS:
        for src in SOURCES:
            eq_ok, eq_detail = True, {}
            for suffix in ("bestview.i32", "level_best.u8", "footprint_best.f32",
                           "viewlevel.u8", "viewvalid.u8"):
                hh = {sha256_file(runs[k]["texbin"] / f"{pat}_{src}_{suffix}") for k in KERNELS}
                eq_detail[suffix + "_equal"] = len(hh) == 1
                eq_ok = eq_ok and len(hh) == 1
            reps = {k: runs[k]["probe"]["patterns"][pat]["sources"][src]["replication"] for k in KERNELS}
            eq_ok = eq_ok and len({r["candidates"] for r in reps.values()}) == 1 and \
                len({tuple(r["levelHistogram"]) for r in reps.values()}) == 1
            chk(sanity, f"visibility_level_equal_{pat}_{src}", eq_ok,
                {**eq_detail,
                 **{f"disagreements{k}": reps[k]["disagreements"] for k in KERNELS}})
            chosen_b = read_bin(runs["bil"]["texbin"] / f"{pat}_{src}_viewchosen.f32",
                                np.float32, (nviews * ntex, 3))
            lvl_v = read_bin(runs["bil"]["texbin"] / f"{pat}_{src}_viewlevel.u8",
                             np.uint8, (nviews * ntex,))
            valid_v = read_bin(runs["bil"]["texbin"] / f"{pat}_{src}_viewvalid.u8",
                               np.uint8, (nviews * ntex,)) != 0
            ge1 = (lvl_v >= 1) & valid_v
            n_ge1 = int(np.count_nonzero(ge1))
            for other in ("guard", "plane", "conn"):
                chosen_o = read_bin(runs[other]["texbin"] / f"{pat}_{src}_viewchosen.f32",
                                    np.float32, (nviews * ntex, 3))
                maxdiff = float(np.max(np.abs(chosen_b[ge1].astype(np.float64) -
                                              chosen_o[ge1].astype(np.float64)))) if n_ge1 else 0.0
                chk(sanity, f"nonlevelzero_control_{other}_{pat}_{src}",
                    n_ge1 > 0 and maxdiff == 0.0,
                    {"levelGe1Candidates": n_ge1, "maxAbsDiff": maxdiff})
    seam_counts = {kern: {pat: runs[kern]["probe"]["patterns"][pat]["sources"]["point"]["metrics"]["seamSamples"]
                          for pat in PATTERNS} for kern in KERNELS}
    chk(sanity, "seam_pairs_positive",
        all(v > 0 for kern in seam_counts for v in seam_counts[kern].values()), seam_counts)

    overshoot = {}
    for pat in PATTERNS:
        overshoot[pat] = {}
        for src in SOURCES:
            ob = runs["bil"]["probe"]["patterns"][pat]["sources"][src]["replication"].get("crOvershoot", {})
            og = guard_probe["patterns"][pat]["sources"][src]["replication"].get("guard", {})
            op = plane_probe["patterns"][pat]["sources"][src]["replication"].get("plane", {})
            oc = conn_probe["patterns"][pat]["sources"][src]["replication"].get("conn", {})

            def frac(o):
                a = o.get("acceptedOvershoot", {})
                return (a.get("outside01", 0) / a["samples"]) if a.get("samples") else 0.0

            overshoot[pat][src] = {"bilRun": ob, "guardAccepted": og.get("acceptedOvershoot", {}),
                                   "guard": og, "planeAccepted": op.get("acceptedOvershoot", {}),
                                   "plane": op, "connAccepted": oc.get("acceptedOvershoot", {}),
                                   "conn": oc,
                                   "outside01Fraction": (ob.get("outside01", 0) / ob["samples"]) if ob.get("samples") else 0.0,
                                   "guardOutside01Fraction": frac(og),
                                   "planeOutside01Fraction": frac(op),
                                   "connOutside01Fraction": frac(oc)}
    chk(sanity, "overshoot_replication_equal_runs",
        all(overshoot[p][s]["bilRun"] ==
            runs[k]["probe"]["patterns"][p]["sources"][s]["replication"].get("crOvershoot", {})
            for p in PATTERNS for s in SOURCES for k in KERNELS),
        "CR overshoot aggregates identical in all four binaries' replication")

    strata_results = {}
    worst_strata_delta = {}
    for pat in PATTERNS:
        for src in SOURCES:
            vname = f"prodPNG_{src}"
            for vi, v in enumerate(views):
                for comp in range(8):
                    for zone in ("interior", "band"):
                        mask = v[zone] & (v["comp"] == comp)
                        n = int(np.count_nonzero(mask))
                        minimum = STRATA_MINIMA[comp][zone]
                        mb = mask_metrics(sampled[("bil", pat, vname)][vi], cont_srgb[pat][vi], mask)
                        mg = mask_metrics(sampled[("guard", pat, vname)][vi], cont_srgb[pat][vi], mask)
                        mp = mask_metrics(sampled[("plane", pat, vname)][vi], cont_srgb[pat][vi], mask)
                        mc = mask_metrics(sampled[("conn", pat, vname)][vi], cont_srgb[pat][vi], mask)
                        hb = int(np.count_nonzero(hole_masks[("bil", pat, vname)][vi][mask])) if n else 0
                        hg = int(np.count_nonzero(hole_masks[("guard", pat, vname)][vi][mask])) if n else 0
                        hp = int(np.count_nonzero(hole_masks[("plane", pat, vname)][vi][mask])) if n else 0
                        hc = int(np.count_nonzero(hole_masks[("conn", pat, vname)][vi][mask])) if n else 0
                        key = f"{pat}|{src}|v{vi}|c{comp}|{zone}"
                        if n == 0:
                            psnr_ok = mae_ok = holes_ok = False
                            delta = 0.0
                            mse_b = mse_c = mse_p = 0.0
                        else:
                            delta = float(mc["psnr"] - mb["psnr"])
                            mse_b = mb["se"] / n
                            mse_c = mc["se"] / n
                            mse_p = mp["se"] / n
                            if zone == "band":
                                psnr_ok = mc["psnr"] >= mb["psnr"] - DIAGNOSTIC["strata_band_psnr_loss_max_db"]
                            else:
                                psnr_ok = (mc["psnr"] >= mb["psnr"] - DIAGNOSTIC["strata_interior_psnr_loss_max_db"]) or \
                                    (mse_c <= mse_b + DIAGNOSTIC["nonreg_psnr_abs_mse_max"] and
                                     mc["psnr"] >= DIAGNOSTIC["nonreg_psnr_perfect_min_db"])
                            mae_ok = mc["mae"] <= mb["mae"] * DIAGNOSTIC["strata_mae_factor"] + DIAGNOSTIC["strata_mae_abs_max"]
                            if not mae_ok:
                                mae_ok = (mc["psnr"] >= DIAGNOSTIC["nonreg_psnr_perfect_min_db"] and
                                          mse_c <= mse_b + DIAGNOSTIC["nonreg_psnr_abs_mse_max"])
                            holes_ok = (hc == hb)
                        ok = bool(n >= minimum and psnr_ok and mae_ok and holes_ok)
                        strata_results[key] = {"count": n, "minimum": minimum,
                            "bilPsnr": mb["psnr"], "connPsnr": mc["psnr"], "deltaDb": delta,
                            "guardPsnr": mg["psnr"], "planePsnr": mp["psnr"],
                            "guardDeltaDb": float(mg["psnr"] - mb["psnr"]) if n else 0.0,
                            "planeDeltaDb": float(mp["psnr"] - mb["psnr"]) if n else 0.0,
                            "bilMae": mb["mae"], "connMae": mc["mae"],
                            "guardMae": mg["mae"], "planeMae": mp["mae"],
                            "bilHoles": hb, "connHoles": hc, "guardHoles": hg, "planeHoles": hp,
                            "bilMse": mse_b, "connMse": mse_c, "planeMse": mse_p}
                        chk(diagnostic, f"strata_{pat}_{src}_v{vi}_c{comp}_{zone}", ok, strata_results[key])
                        wkey = f"{pat}|{src}|c{comp}|{zone}"
                        if wkey not in worst_strata_delta or delta < worst_strata_delta[wkey]["deltaDb"]:
                            worst_strata_delta[wkey] = {"deltaDb": delta, "view": vi,
                                                         "bilPsnr": mb["psnr"], "connPsnr": mc["psnr"],
                                                         "guardPsnr": mg["psnr"], "planePsnr": mp["psnr"]}

    cross_results, cross_plane_results, cross_guard_results = {}, {}, {}
    for pat in PATTERNS:
        for src in SOURCES:
            ref = analytic_by_pat[pat] if src == "point" else texbin_rgb("bil", f"{pat}_ideal_texint.f32")
            bil_l0 = read_bin(runs["conn"]["texbin"] / f"{pat}_{src}_viewl0bil.f32",
                              np.float32, (nviews * ntex, 3)).astype(np.float64)
            kern_l0 = {
                "guard": read_bin(runs["guard"]["texbin"] / f"{pat}_{src}_viewl0guard.f32",
                                  np.float32, (nviews * ntex, 3)).astype(np.float64),
                "plane": read_bin(runs["plane"]["texbin"] / f"{pat}_{src}_viewl0plane.f32",
                                  np.float32, (nviews * ntex, 3)).astype(np.float64),
                "conn": read_bin(runs["conn"]["texbin"] / f"{pat}_{src}_viewl0conn.f32",
                                 np.float32, (nviews * ntex, 3)).astype(np.float64),
            }
            bits_map = {
                "guard": read_bin(runs["guard"]["texbin"] / f"{pat}_{src}_viewcross.u8",
                                  np.uint8, (nviews * ntex,)),
                "plane": read_bin(runs["plane"]["texbin"] / f"{pat}_{src}_viewcrossplane.u8",
                                  np.uint8, (nviews * ntex,)),
                "conn": read_bin(runs["conn"]["texbin"] / f"{pat}_{src}_viewcrossconn.u8",
                                 np.uint8, (nviews * ntex,)),
            }
            valid_v = read_bin(runs["conn"]["texbin"] / f"{pat}_{src}_viewvalid.u8",
                               np.uint8, (nviews * ntex,)) != 0
            comp_by_cand = np.tile(texel_comp, nviews)
            covered_by_cand = np.tile(texel_covered, nviews)
            ref_by_cand = np.tile(ref, (nviews, 1))

            def _subset_mse(mask_arr, arr, ref_by_cand=ref_by_cand):
                return float(np.mean((arr[mask_arr] - ref_by_cand[mask_arr]) ** 2)) if np.any(mask_arr) else 0.0

            by_comp = {
                "guard": {g["component"]: g for g in guard_probe["patterns"][pat]["sources"][src]["replication"].get("guardByComponent", [])},
                "plane": {g["component"]: g for g in plane_probe["patterns"][pat]["sources"][src]["replication"].get("planeByComponent", [])},
                "conn": {g["component"]: g for g in conn_probe["patterns"][pat]["sources"][src]["replication"].get("connByComponent", [])},
            }
            fbkeys = {
                "guard": ("l0", "accepted", "fallbackBorder", "fallbackNoDepth",
                          "fallbackTapInvalid", "fallbackTapBadDepth", "fallbackTapNear",
                          "fallbackTapFar", "fallbackGuardInput"),
                "plane": ("l0", "accepted", "fallbackBorder", "fallbackNoDepth",
                          "fallbackTapInvalid", "fallbackTapBadDepth", "fallbackPlaneNear",
                          "fallbackPlaneFar", "fallbackPlaneInput", "fallbackUncertain"),
                "conn": ("l0", "accepted", "fallbackBorder", "fallbackNoDepth",
                         "fallbackTapInvalid", "fallbackTapBadDepth", "fallbackTapInvalidId",
                         "fallbackDisconnected", "fallbackConnInput"),
            }

            def _cross_entry(kern, bits, comp):
                cm = comp_by_cand == comp
                acc_m = valid_v & covered_by_cand & ((bits & 1) != 0)
                cross_m = acc_m & ((bits & 6) != 0)
                clean_m = acc_m & ((bits & 6) == 0)
                acc_c = acc_m & cm
                cross_c = cross_m & cm
                clean_c = clean_m & cm
                n_acc = int(np.count_nonzero(acc_c))
                n_cross = int(np.count_nonzero(cross_c))
                gj = by_comp[kern].get(comp, {})
                return {
                    "component": COMPONENT_NAMES[comp],
                    "accepted": n_acc,
                    "acceptedCrossAny": n_cross,
                    "acceptedCrossComp": int(np.count_nonzero(cross_c & ((bits & 2) != 0))),
                    "acceptedCrossBg": int(np.count_nonzero(cross_c & ((bits & 4) != 0))),
                    "acceptedCrossFrac": (n_cross / n_acc) if n_acc else 0.0,
                    f"mse{kern.capitalize()}Cross": _subset_mse(cross_c, kern_l0[kern]),
                    f"mse{kern.capitalize()}Clean": _subset_mse(clean_c, kern_l0[kern]),
                    "mseBilCross": _subset_mse(cross_c, bil_l0),
                    "mseBilClean": _subset_mse(clean_c, bil_l0),
                    "meanAbsKernMinusBilCross": float(np.mean(np.abs(kern_l0[kern][cross_c] - bil_l0[cross_c]))) if np.any(cross_c) else 0.0,
                    "meanAbsKernMinusBilClean": float(np.mean(np.abs(kern_l0[kern][clean_c] - bil_l0[clean_c]))) if np.any(clean_c) else 0.0,
                    "fallback": {k: gj.get(k) for k in fbkeys[kern]},
                }

            stores = {"guard": cross_guard_results, "plane": cross_plane_results, "conn": cross_results}
            for comp in range(8):
                for kern in ("guard", "plane", "conn"):
                    stores[kern][f"{pat}|{src}|c{comp}"] = _cross_entry(kern, bits_map[kern], comp)
                gentry = stores["guard"][f"{pat}|{src}|c{comp}"]
                entry = stores["conn"][f"{pat}|{src}|c{comp}"]
                if comp == 5:
                    chk(sanity, f"cross_taps_exercised_nearfg_guard_{pat}_{src}",
                        gentry["acceptedCrossAny"] > 0, gentry)
                if comp in (0, 1, 3, 4, 5, 6, 7):
                    chk(diagnostic, f"cross_taps_clean_conn_{pat}_{src}_c{comp}",
                        entry["accepted"] > 0 and
                        entry["acceptedCrossFrac"] <= DIAGNOSTIC["cross_accepted_fraction_max_conn"],
                        entry)
                pjson = by_comp["conn"].get(comp, {})
                acc_json = pjson.get("accepted", 0)
                frac_out = (pjson.get("overshootOutside01", 0) / acc_json) if acc_json else 0.0
                ov_ok_c = acc_json >= 50 and \
                    frac_out <= DIAGNOSTIC["overshoot_outside01_fraction_max"] and \
                    pjson.get("maxOutside01", 9.9) <= DIAGNOSTIC["overshoot_max_outside01_max"] and \
                    pjson.get("maxNeighOvershoot", 9.9) <= DIAGNOSTIC["overshoot_max_neigh_max"]
                chk(diagnostic, f"overshoot_comp_conn_{pat}_{src}_c{comp}", ov_ok_c,
                    {"accepted": acc_json, "outside01Fraction": frac_out,
                     "maxOutside01": pjson.get("maxOutside01"),
                     "maxNeighOvershoot": pjson.get("maxNeighOvershoot")})

            def _g(kern, comp, key):
                return by_comp[kern].get(comp, {}).get(key, 0)

            guard_ex = all(_g("guard", c, "accepted") > 0 for c in range(8)) and \
                _g("guard", 2, "fallbackTapInvalid") > 0 and _g("guard", 3, "fallbackTapInvalid") > 0 and \
                _g("guard", 0, "fallbackTapNear") > 0 and _g("guard", 0, "fallbackTapFar") > 0 and \
                (_g("guard", 1, "fallbackTapNear") + _g("guard", 1, "fallbackTapFar")) > 0 and \
                (_g("guard", 6, "fallbackTapNear") + _g("guard", 6, "fallbackTapFar")) > 0
            chk(sanity, f"comp_guard_exercise_{pat}_{src}", guard_ex,
                {str(c): by_comp["guard"].get(c, {}) for c in range(8)})
            plane_ex = all(_g("plane", c, "accepted") > 0 for c in range(8)) and \
                _g("plane", 2, "fallbackTapInvalid") > 0 and _g("plane", 3, "fallbackTapInvalid") > 0 and \
                (_g("plane", 0, "fallbackPlaneNear") + _g("plane", 0, "fallbackPlaneFar")) > 0 and \
                (_g("plane", 4, "fallbackPlaneNear") + _g("plane", 4, "fallbackPlaneFar")) > 0 and \
                (_g("plane", 5, "fallbackPlaneNear") + _g("plane", 5, "fallbackPlaneFar")) > 0 and \
                (_g("plane", 1, "fallbackPlaneNear") + _g("plane", 1, "fallbackPlaneFar")) > 0
            chk(sanity, f"comp_plane_exercise_{pat}_{src}", plane_ex,
                {str(c): by_comp["plane"].get(c, {}) for c in range(8)})
            conn_ex = all(_g("conn", c, "accepted") > 0 for c in range(8)) and \
                _g("conn", 2, "fallbackTapInvalid") > 0 and _g("conn", 3, "fallbackTapInvalid") > 0 and \
                _g("conn", 0, "fallbackDisconnected") > 0 and \
                _g("conn", 1, "fallbackDisconnected") > 0 and \
                _g("conn", 4, "fallbackDisconnected") > 0 and \
                _g("conn", 5, "fallbackDisconnected") > 0 and \
                _g("conn", 7, "fallbackDisconnected") > 0
            chk(sanity, f"comp_conn_exercise_{pat}_{src}", conn_ex,
                {str(c): by_comp["conn"].get(c, {}) for c in range(8)})

            def accept_frac(comp):
                l0 = _g("conn", comp, "l0")
                return (_g("conn", comp, "accepted") / l0) if l0 else 0.0

            tot_l0 = sum(_g("conn", c, "l0") for c in range(8))
            tot_acc = sum(_g("conn", c, "accepted") for c in range(8))
            chk(diagnostic, f"conn_pooled_acceptance_{pat}_{src}",
                tot_l0 > 0 and (tot_acc / tot_l0) >= DIAGNOSTIC["conn_pooled_accept_min"],
                {"l0": tot_l0, "accepted": tot_acc, "acceptFrac": (tot_acc / tot_l0) if tot_l0 else 0.0})
            chk(diagnostic, f"conn_steep_acceptance_{pat}_{src}",
                accept_frac(6) >= DIAGNOSTIC["conn_steep_accept_min"],
                {"steepAcceptFrac": accept_frac(6), "l0": _g("conn", 6, "l0"),
                 "accepted": _g("conn", 6, "accepted")})
            chk(diagnostic, f"conn_main_acceptance_{pat}_{src}",
                accept_frac(0) >= DIAGNOSTIC["conn_main_accept_min"],
                {"mainAcceptFrac": accept_frac(0), "l0": _g("conn", 0, "l0"),
                 "accepted": _g("conn", 0, "accepted")})
            chk(diagnostic, f"conn_flap_acceptance_{pat}_{src}",
                accept_frac(7) >= DIAGNOSTIC["conn_flap_accept_min"],
                {"flapAcceptFrac": accept_frac(7), "l0": _g("conn", 7, "l0"),
                 "accepted": _g("conn", 7, "accepted"),
                 "flapDisconnectedFallbacks": _g("conn", 7, "fallbackDisconnected")})

    timing_summary, tdata = {}, {}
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
            tdata[kern].get("kernelId") == KERNEL_IDS[kern] and
            tdata[kern].get("reps") == DIAGNOSTIC["timing_reps"] and
            tdata[kern].get("warmupReps") == DIAGNOSTIC["timing_warmup_reps"] and
            len(tdata[kern].get("seconds", [])) == DIAGNOSTIC["timing_reps"],
            tdata[kern])
    chk(sanity, "conn_timing_accounting_fields",
        tdata["conn"].get("adjacencyBytes", 0) > 0 and
        tdata["conn"].get("idMapBytesBakeViews", 0) > 0 and
        tdata["conn"].get("adjacencyBuildSeconds", 0.0) > 0.0 and
        tdata["conn"].get("rasterPrepareSeconds", 0.0) > 0.0,
        {k: tdata["conn"].get(k) for k in
         ("adjacencyBytes", "adjacencyTempApproxBytes", "idMapBytesBakeViews",
          "adjacencyBuildSeconds", "rasterPrepareSeconds", "triangles")})
    if all(tdata.get(k) for k in KERNELS):
        med = {k: float(tdata[k]["medianSeconds"]) for k in KERNELS}
        mn = {k: float(tdata[k]["minSeconds"]) for k in KERNELS}
        ws_b = int(tdata["bil"].get("peakWorkingSetBytes", 0))
        ws_c = int(tdata["conn"].get("peakWorkingSetBytes", 0))
        ws_ok = ws_c <= ws_b * (1.0 + DIAGNOSTIC["timing_peak_ws_fraction_max"]) + DIAGNOSTIC["timing_peak_ws_abs_bytes_max"]
        chk(diagnostic, "timing_cost_bounded",
            med["conn"] / med["bil"] <= DIAGNOSTIC["timing_median_ratio_max"] and
            mn["conn"] / mn["bil"] <= DIAGNOSTIC["timing_min_ratio_max"] and ws_ok,
            {"median": med, "min": mn,
             "medianRatioConn": med["conn"] / med["bil"] if med["bil"] > 0 else 9.9,
             "medianRatioGuard(control)": med["guard"] / med["bil"] if med["bil"] > 0 else 9.9,
             "medianRatioPlane(control)": med["plane"] / med["bil"] if med["bil"] > 0 else 9.9,
             "minRatioConn": mn["conn"] / mn["bil"] if mn["bil"] > 0 else 9.9,
             "peakWsBil": ws_b, "peakWsConn": ws_c, "peakWsOk": bool(ws_ok),
             "adjacencyBytes": tdata["conn"].get("adjacencyBytes"),
             "idMapBytesBakeViews": tdata["conn"].get("idMapBytesBakeViews"),
             "adjacencyBuildSeconds": tdata["conn"].get("adjacencyBuildSeconds"),
             "note": "conn bake reps include the once-per-bake adjacency build; "
                     "ID-map raster preparation is reported separately in "
                     "rasterPrepareSeconds (all kernels share the ID raster)"})
    else:
        chk(diagnostic, "timing_cost_bounded", False, {"missing": "timing-{bil,guard,plane,conn}.json"})

    chk(sanity, "guard_spec_margin",
        all(abs(runs[k]["probe"].get("guardSpec", {}).get("marginRelative", -1) -
                DIAGNOSTIC["guard_margin_relative"]) <= 0.0 for k in KERNELS) and
        all(runs[k]["probe"].get("guardSpec", {}).get("kernelId") == KERNEL_IDS[k] for k in KERNELS),
        {k: runs[k]["probe"].get("guardSpec") for k in KERNELS})
    chk(sanity, "plane_spec_tol",
        all(abs(runs[k]["probe"].get("guardSpec", {}).get("planeTolRel", -1) -
                DIAGNOSTIC["plane_tol_rel"]) <= 0.0 for k in KERNELS) and
        all(abs(runs[k]["probe"].get("guardSpec", {}).get("planeMinSinTriangle", -1) -
                DIAGNOSTIC["plane_min_sin_triangle"]) <= 0.0 for k in KERNELS) and
        all(abs(runs[k]["probe"].get("guardSpec", {}).get("planeMinRayCos", -1) -
                DIAGNOSTIC["plane_min_ray_cos"]) <= 0.0 for k in KERNELS),
        {k: runs[k]["probe"].get("guardSpec") for k in KERNELS})
    chk(sanity, "conn_spec_constants",
        all(int(runs[k]["probe"].get("guardSpec", {}).get("connMaxHops", -1)) == DIAGNOSTIC["conn_max_hops"] and
            abs(runs[k]["probe"].get("guardSpec", {}).get("connMinNormalDot", -1) -
                DIAGNOSTIC["conn_min_normal_dot"]) <= 0.0 and
            abs(runs[k]["probe"].get("guardSpec", {}).get("connMinSinTriangle", -1) -
                DIAGNOSTIC["conn_min_sin_triangle"]) <= 0.0 for k in KERNELS),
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
        {**bil_probe.get("stress", {}), "dx": params.get("stressDx"),
         "dy": params.get("stressDy"), "dz": params.get("stressDz")})
    chk(sanity, "near_pair_step_within_margin",
        DIAGNOSTIC["near_pair_dz_abs_min"] <= abs(params.get("nearFgDz", 0.0)) <=
        DIAGNOSTIC["near_pair_dz_abs_max"],
        {"nearFgDz": params.get("nearFgDz")})
    ctl = bil_probe.get("guardControls", {})
    ctl_expect = {"accept": (1, "diffVsCr"), "tapInvalid": (4, "diffVsBil"),
                  "tapBadDepth": (5, "diffVsBil"), "tapBadDepthNaN": (5, "diffVsBil"),
                  "tapNear": (6, "diffVsBil"), "tapFar": (7, "diffVsBil"),
                  "noDepth": (3, "diffVsBil"), "border": (2, "diffVsBil")}
    ctl_ok = all(k in ctl and ctl[k].get("ok") is True and ctl[k].get("cat") == cat and
                 ctl[k].get(eq_key, 1.0) == 0.0 for k, (cat, eq_key) in ctl_expect.items())
    chk(sanity, "guard_synthetic_category_controls", ctl_ok, ctl)
    pctl = bil_probe.get("guardControls", {}).get("planeControls", {})
    pctl_expect = {"acceptSloped": (1, "diffVsCr"), "tapInvalid": (4, "diffVsBil"),
                   "tapBadDepthNaN": (5, "diffVsBil"), "planeNear": (6, "diffVsBil"),
                   "planeFar": (7, "diffVsBil"), "noDepth": (3, "diffVsBil"),
                   "border": (2, "diffVsBil"), "uncertainDegenerate": (9, "diffVsBil")}
    pctl_ok = all(k in pctl and pctl[k].get("ok") is True and pctl[k].get("cat") == cat and
                  pctl[k].get(eq_key, 1.0) == 0.0 for k, (cat, eq_key) in pctl_expect.items())
    chk(sanity, "plane_synthetic_category_controls", pctl_ok, pctl)
    cctl = bil_probe.get("connectivityControls", {})
    cctl_expect = {"acceptSame": (1, "diffVsCr"), "acceptNeighbour": (1, "diffVsCr"),
                   "acceptTwoHop": (1, "diffVsCr"), "rejectFolded": (7, "diffVsBil"),
                   "rejectDisconnected": (7, "diffVsBil"), "rejectFarHop": (7, "diffVsBil"),
                   "rejectInvalidId": (6, "diffVsBil"), "rejectNoIdMap": (3, "diffVsBil"),
                   "rejectTapInvalid": (4, "diffVsBil"), "rejectBorder": (2, "diffVsBil"),
                   "rejectBadDepthNaN": (5, "diffVsBil")}
    cctl_ok = all(k in cctl and cctl[k].get("ok") is True and cctl[k].get("cat") == cat and
                  cctl[k].get(eq_key, 1.0) == 0.0 for k, (cat, eq_key) in cctl_expect.items()) and \
        cctl.get("nonmanifoldAdjacencyEmpty") is True
    chk(sanity, "conn_synthetic_category_controls", cctl_ok, cctl)
    for pat in PATTERNS:
        for src in SOURCES:
            g = guard_probe["patterns"][pat]["sources"][src]["replication"].get("guard", {})
            chk(sanity, f"guard_fallbacks_exercised_{pat}_{src}",
                g.get("accepted", 0) > 0 and g.get("fallbackBorder", 0) > 0 and
                g.get("fallbackTapInvalid", 0) > 0 and g.get("fallbackTapNear", 0) > 0 and
                g.get("fallbackTapFar", 0) > 0 and
                g.get("fallbackDiffVsBilMax", 1.0) == 0.0 and
                g.get("acceptedDiffVsCrMax", 1.0) == 0.0 and
                g.get("missingDepthChecked", 0) > 0 and g.get("missingDepthMaxDiff", 1.0) == 0.0, g)
            pl = plane_probe["patterns"][pat]["sources"][src]["replication"].get("plane", {})
            chk(sanity, f"plane_fallbacks_exercised_{pat}_{src}",
                pl.get("accepted", 0) > 0 and pl.get("fallbackBorder", 0) > 0 and
                pl.get("fallbackTapInvalid", 0) > 0 and pl.get("fallbackPlaneNear", 0) > 0 and
                pl.get("fallbackPlaneFar", 0) > 0 and
                pl.get("fallbackDiffVsBilMax", 1.0) == 0.0 and
                pl.get("acceptedDiffVsCrMax", 1.0) == 0.0 and
                pl.get("missingDepthChecked", 0) > 0 and pl.get("missingDepthMaxDiff", 1.0) == 0.0, pl)
            cc = conn_probe["patterns"][pat]["sources"][src]["replication"].get("conn", {})
            chk(sanity, f"conn_fallbacks_exercised_{pat}_{src}",
                cc.get("accepted", 0) > 0 and cc.get("fallbackBorder", 0) > 0 and
                cc.get("fallbackTapInvalid", 0) > 0 and cc.get("fallbackDisconnected", 0) > 0 and
                cc.get("fallbackDiffVsBilMax", 1.0) == 0.0 and
                cc.get("acceptedDiffVsCrMax", 1.0) == 0.0 and
                cc.get("missingIdChecked", 0) > 0 and cc.get("missingIdMaxDiff", 1.0) == 0.0, cc)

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

    w72, ssim_by_kernel = {}, {}
    for kern in KERNELS:
        w72[kern], ssim_by_kernel[kern] = w72_for_kernel(kern)
    for pat in PATTERNS:
        for kern in KERNELS:
            pattern_results[pat][f"ssimProdPoint{kern.capitalize()}"] = ssim_by_kernel[kern][pat]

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
    chk(diagnostic, "sine_conn_amp_gain",
        min_amp("sine", "conn", "prodF_point") >= min_amp("sine", "bil", "prodF_point") +
        DIAGNOSTIC["sine_conn_amp_gain_min"],
        {"bilMinAmp": min_amp("sine", "bil", "prodF_point"),
         "connMinAmp": min_amp("sine", "conn", "prodF_point"),
         "planeMinAmp(control)": min_amp("sine", "plane", "prodF_point"),
         "guardMinAmp(control)": min_amp("sine", "guard", "prodF_point")})
    chk(diagnostic, "sine_conn_amp_floor",
        min_amp("sine", "conn", "prodF_point") >= DIAGNOSTIC["sine_conn_amp_floor_min"],
        {"connMinAmp": min_amp("sine", "conn", "prodF_point")})
    chk(diagnostic, "sine_conn_psnr_gain",
        pattern_results["sine"]["kernels"]["conn"]["variants"]["prodPNG_point"]["interior"]["psnr"] >=
        pattern_results["sine"]["kernels"]["bil"]["variants"]["prodPNG_point"]["interior"]["psnr"] +
        DIAGNOSTIC["sine_conn_psnr_gain_min_db"],
        {"bilPsnr": pattern_results["sine"]["kernels"]["bil"]["variants"]["prodPNG_point"]["interior"]["psnr"],
         "connPsnr": pattern_results["sine"]["kernels"]["conn"]["variants"]["prodPNG_point"]["interior"]["psnr"],
         "planePsnr(control)": pattern_results["sine"]["kernels"]["plane"]["variants"]["prodPNG_point"]["interior"]["psnr"],
         "guardPsnr(control)": pattern_results["sine"]["kernels"]["guard"]["variants"]["prodPNG_point"]["interior"]["psnr"]})
    chk(diagnostic, "sine_conn_source_l0_mse",
        paired_l0["sine"]["point"]["ratioConnOverBilTrim95"] <= DIAGNOSTIC["sine_conn_l0_mse_ratio_max"],
        paired_l0["sine"]["point"])
    chk(diagnostic, "sine_ideal_representation_ok",
        min_amp("sine", "bil", "idealF") >= DIAGNOSTIC["sine_ideal_amp_min"] and
        pattern_results["sine"]["kernels"]["bil"]["variants"]["idealF"]["interior"]["psnr"] >=
        DIAGNOSTIC["sine_ideal_psnr_min_db"],
        {"minAmpRatio": min_amp("sine", "bil", "idealF"),
         "idealFPsnr": pattern_results["sine"]["kernels"]["bil"]["variants"]["idealF"]["interior"]["psnr"]})
    for pat in PATTERNS:
        bil_v = pattern_results[pat]["kernels"]["bil"]["variants"]["prodPNG_point"]
        grd_v = pattern_results[pat]["kernels"]["conn"]["variants"]["prodPNG_point"]
        psnr_ok = grd_v["interior"]["psnr"] >= bil_v["interior"]["psnr"] - \
            DIAGNOSTIC["nonreg_psnr_loss_max_db"]
        perfect_ok = (grd_v["interior"]["mse"] <= bil_v["interior"]["mse"] +
                      DIAGNOSTIC["nonreg_psnr_abs_mse_max"] and
                      grd_v["interior"]["psnr"] >= DIAGNOSTIC["nonreg_psnr_perfect_min_db"])
        chk(diagnostic, f"nonreg_psnr_{pat}", psnr_ok or perfect_ok,
            {"bil": bil_v["interior"]["psnr"], "conn": grd_v["interior"]["psnr"],
             "plane(control)": pattern_results[pat]["kernels"]["plane"]["variants"]["prodPNG_point"]["interior"]["psnr"],
             "viaPerfectClause": bool(perfect_ok and not psnr_ok)})
        chk(diagnostic, f"nonreg_mae_{pat}",
            grd_v["interior"]["mae"] <= bil_v["interior"]["mae"] * DIAGNOSTIC["nonreg_mae_factor"] +
            DIAGNOSTIC["nonreg_mae_abs_max"],
            {"bil": bil_v["interior"]["mae"], "conn": grd_v["interior"]["mae"]})
        chk(diagnostic, f"nonreg_band_{pat}",
            grd_v["band"]["psnr"] >= bil_v["band"]["psnr"] - DIAGNOSTIC["nonreg_band_psnr_loss_max_db"],
            {"bilBandPsnr": bil_v["band"]["psnr"], "connBandPsnr": grd_v["band"]["psnr"]})
        chk(diagnostic, f"nonreg_holes_{pat}",
            grd_v["holesInterior"] == bil_v["holesInterior"],
            {"bil": bil_v["holesInterior"], "conn": grd_v["holesInterior"]})
        mm_b = runs["bil"]["probe"]["patterns"][pat]["sources"]["point"]["metrics"]
        mm_g = runs["conn"]["probe"]["patterns"][pat]["sources"]["point"]["metrics"]
        chk(diagnostic, f"nonreg_seam_{pat}",
            mm_g["seamErrorMean"] <= mm_b["seamErrorMean"] + DIAGNOSTIC["nonreg_seam_abs_max"],
            {"bilSeamMean": mm_b["seamErrorMean"], "connSeamMean": mm_g["seamErrorMean"],
             "bilSamples": mm_b["seamSamples"], "connSamples": mm_g["seamSamples"]})
        chk(diagnostic, f"nonreg_leakage_{pat}", mm_g["leakedTexels"] == 0,
            {"bilLeaked": mm_b["leakedTexels"], "connLeaked": mm_g["leakedTexels"]})
    chk(diagnostic, "fine_conn_contrast_nonreg",
        mean_contrast("fine", "conn", "prodPNG_point") >=
        mean_contrast("fine", "bil", "prodPNG_point") - DIAGNOSTIC["fine_cr_contrast_drop_max"],
        {"bilContrast": mean_contrast("fine", "bil", "prodPNG_point"),
         "connContrast": mean_contrast("fine", "conn", "prodPNG_point"),
         "planeContrast(control)": mean_contrast("fine", "plane", "prodPNG_point")})
    chk(diagnostic, "edge_conn_edgepsnr_nonreg",
        pattern_results["edge"]["kernels"]["conn"]["edgeBand_prodPNG_point"]["psnr"] >=
        pattern_results["edge"]["kernels"]["bil"]["edgeBand_prodPNG_point"]["psnr"] -
        DIAGNOSTIC["edge_cr_edgepsnr_loss_max_db"],
        {"bilEdgePsnr": pattern_results["edge"]["kernels"]["bil"]["edgeBand_prodPNG_point"]["psnr"],
         "connEdgePsnr": pattern_results["edge"]["kernels"]["conn"]["edgeBand_prodPNG_point"]["psnr"],
         "planeEdgePsnr(control)": pattern_results["edge"]["kernels"]["plane"]["edgeBand_prodPNG_point"]["psnr"]})
    ov_ok, ov_detail = True, {}
    for pat in PATTERNS:
        og = overshoot[pat]["point"]["connAccepted"]
        frac = overshoot[pat]["point"]["connOutside01Fraction"]
        ov_detail[pat] = {"outside01Fraction": frac, "maxOutside01": og.get("maxOutside01"),
                          "maxBelowNeigh": og.get("maxBelowNeigh"),
                          "maxAboveNeigh": og.get("maxAboveNeigh"), "stats": og,
                          "crOutside01Fraction(control)": overshoot[pat]["point"]["outside01Fraction"],
                          "planeOutside01Fraction(control)": overshoot[pat]["point"]["planeOutside01Fraction"]}
        ov_ok = ov_ok and frac <= DIAGNOSTIC["overshoot_outside01_fraction_max"] and \
            og.get("maxOutside01", 0.0) <= DIAGNOSTIC["overshoot_max_outside01_max"] and \
            max(og.get("maxBelowNeigh", 0.0), og.get("maxAboveNeigh", 0.0)) <= \
            DIAGNOSTIC["overshoot_max_neigh_max"]
    chk(diagnostic, "overshoot_bounded_conn", ov_ok, ov_detail)

    ringing_results = {}
    for comp in (0, 6):
        per = {k: [] for k in KERNELS}
        n_tot = 0
        for vi, v in enumerate(views):
            rmask = edge_band_masks[vi] & (v["comp"] == comp)
            n_tot += int(np.count_nonzero(rmask))
            for kern in KERNELS:
                per[kern].append(mask_metrics(sampled[(kern, "edge", "prodPNG_point")][vi],
                                              cont_srgb["edge"][vi], rmask))
        mb_r = pool_metrics(per["bil"]); mp_r = pool_metrics(per["conn"])
        perfect_r = (mp_r["mse"] <= mb_r["mse"] + DIAGNOSTIC["nonreg_psnr_abs_mse_max"] and
                     mp_r["psnr"] >= DIAGNOSTIC["nonreg_psnr_perfect_min_db"])
        ringing_results[f"c{comp}"] = {
            "count": n_tot, "bilPsnr": mb_r["psnr"], "connPsnr": mp_r["psnr"],
            "planePsnr(control)": pool_metrics(per["plane"])["psnr"],
            "guardPsnr(control)": pool_metrics(per["guard"])["psnr"],
            "deltaDb": float(mp_r["psnr"] - mb_r["psnr"]),
            "bilMae": mb_r["mae"], "connMae": mp_r["mae"]}
        chk(sanity, f"ringing_subset_exercised_c{comp}",
            n_tot >= DIAGNOSTIC["ringing_subset_min"], ringing_results[f"c{comp}"])
        chk(diagnostic, f"ringing_same_surface_c{comp}",
            n_tot >= DIAGNOSTIC["ringing_subset_min"] and
            (mp_r["psnr"] >= mb_r["psnr"] - DIAGNOSTIC["strata_interior_psnr_loss_max_db"] or perfect_r),
            ringing_results[f"c{comp}"])

    def count_checks(store):
        total = len(store)
        passed = sum(1 for c in store.values() if c["ok"] is True)
        vacuous = [k for k, c in store.items() if c["status"] == "vacuous"]
        return {"pass": passed, "total": total, "assessable": total - len(vacuous), "vacuous": vacuous}

    sanity_ok = all(c["ok"] for c in sanity.values())
    diagnostic_ok = all(c["ok"] for c in diagnostic.values())
    w72_ok = {}
    for kern in KERNELS:
        assessable = [c for c in w72[kern].values() if c["status"] != "vacuous"]
        w72_ok[kern] = all(c["ok"] for c in assessable)
    if not sanity_ok:
        kernel_verdict = "FAIL-SANITY"
    elif diagnostic_ok:
        kernel_verdict = "CONN-CANDIDATE-PASS"
    else:
        kernel_verdict = "CONN-REJECTED"
    summary = {
        "config": probe_config,
        "verdictSanity": "PASS" if sanity_ok else "FAIL",
        "verdictDiagnostic": "PASS" if (sanity_ok and diagnostic_ok) else "FAIL",
        "verdictKernel": kernel_verdict,
        **{f"verdictW72Absolute{k.capitalize()}": ("PASS" if w72_ok[k] else "FAIL") for k in KERNELS},
        "counts": {"sanity": count_checks(sanity), "diagnostic": count_checks(diagnostic),
                   **{f"w72{k.capitalize()}": count_checks(w72[k]) for k in KERNELS}},
        "sanityChecks": sanity,
        "diagnosticChecks": diagnostic,
        **{f"w72{k.capitalize()}Checks": w72[k] for k in KERNELS},
        "strata": strata_results,
        "worstStrataDeltaDb": worst_strata_delta,
        "crossContamination": cross_results,
        "crossContaminationPlane(control)": cross_plane_results,
        "crossContaminationGuard(control)": cross_guard_results,
        "ringingIsolation": ringing_results,
        "timing": timing_summary,
        "rastercheck": rc_detail,
        "rasterIdDiag": rid,
        "connectivity": bil_probe.get("connectivity"),
        "components": list(COMPONENT_NAMES),
        "guardFallback": {pat: {src: guard_probe["patterns"][pat]["sources"][src]["replication"].get("guard", {})
                                for src in SOURCES} for pat in PATTERNS},
        "planeFallback(control)": {pat: {src: plane_probe["patterns"][pat]["sources"][src]["replication"].get("plane", {})
                                         for src in SOURCES} for pat in PATTERNS},
        "connFallback": {pat: {src: conn_probe["patterns"][pat]["sources"][src]["replication"].get("conn", {})
                               for src in SOURCES} for pat in PATTERNS},
        "categoryCounts": category_counts,
        "masks": {"hash": masks["hash"], "counts": masks["counts"], "frozenHash": frozen_masks.get("hash")},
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
        "inputHash": {k: runs[k]["probe"].get("inputHash") for k in KERNELS},
        "externalSeconds": round(time.time() - t0, 3),
    }
    out_path = results / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8", newline="\n")
    print(f"[external] sanity={summary['verdictSanity']} diagnostic={summary['verdictDiagnostic']} "
          f"kernel={kernel_verdict} "
          f"w72=" + ",".join(f"{k}={'PASS' if w72_ok[k] else 'FAIL'}" for k in KERNELS) +
          f" seconds={summary['externalSeconds']}", flush=True)
    return 0, summary


def require_passed(root, results, stage):
    recs = [r for r in read_stages(root, results) if r["stage"] == stage]
    if not recs or not recs[-1].get("extra", {}).get("passed"):
        print(f"ABORT stage {stage} did not pass; fail closed")
        raise SystemExit(2)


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
            print(json.dumps({"problems": sorted(set(problems)), **details}, indent=1, sort_keys=True))
            details["problems"] = sorted(set(problems))
            append_stage(root, results, stage, [], extra={"preflight": details, "passed": False, "seconds": el})
            return 2
        print(f"PREFLIGHT-PASS checked={details.get('checkedFiles')} "
              f"expected={details.get('expectedFiles')} masks={details.get('maskHash')}")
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
        return raster_check_stage(root, results)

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
            exe = root / f"build-probe-{kern}" / f"w82_probe_{kern}.exe"
            run_dir = results / f"run-{kern}"
            run_dir.mkdir(parents=True, exist_ok=True)
            e = run_launch(root, results, f"probe:{kern}",
                           [str(exe), "--config", args.probe_config, "--outdir", run_dir.as_posix()],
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
            exe = root / f"build-probe-{kern}" / f"w82_probe_{kern}.exe"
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
                            "verdictDiagnostic": summary.get("verdictDiagnostic") if summary else None,
                            "verdictKernel": summary.get("verdictKernel") if summary else None,
                            **{f"verdictW72Absolute{k.capitalize()}":
                               (summary.get(f"verdictW72Absolute{k.capitalize()}") if summary else None)
                               for k in KERNELS}})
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
                            **{f"verdictW72Absolute{k.capitalize()}": summary.get(f"verdictW72Absolute{k.capitalize()}")
                               for k in KERNELS}})
        entries = []
        for path in sorted(results.rglob("*")):
            if path.is_file() and path.name != "SHA256SUMS":
                entries.append((path.relative_to(results).as_posix(), sha256_file(path)))
        sums = "".join(f"{h}  {rel}\n" for rel, h in entries)
        (results / "SHA256SUMS").write_bytes(sums.encode("utf-8"))
        verified = sum(1 for rel, h in entries if sha256_file(results / rel) == h)
        print(f"[finalize] SHA256SUMS entries={len(entries)} verified={verified} "
              f"diagnostic={summary['verdictDiagnostic']} kernel={summary['verdictKernel']} "
              + " ".join(f"w72{k}={summary.get(f'verdictW72Absolute{k.capitalize()}')}" for k in KERNELS))
        return 0

    print(f"ABORT unknown stage {stage}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
