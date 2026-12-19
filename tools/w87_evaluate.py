#!/usr/bin/env python3
"""W87 evaluator (evaluation only): fail-closed staged qualification of
the W87 renormalized-bilinear candidate vs production bilinear.

Two kernel arms built from one probe source: bil (production bake,
kernelId 0) and renorm (W87 overlay from tools/w87_gen_overlay.py,
kernelId 5). The probe records, for every candidate, the native weight,
the accepted stage (anchor/contributor/disagreement/cap-dropped), the
normalized contribution, the renormalized category/masks, the W84 4x4
footprint category and the diag 4x4 tap winners, so the active-2x2
support slice can be separated from the W84 4x4 proxy offline.

Reuse by reference (unchanged): GLB decoding, matched masks, metrics,
stage receipts/launches, source lists, W72 thresholds and the field
formula are imported from tools/w81_evaluate.py (E) and
tools/w84_evaluate.py (E84) (field_rgb, strata minima/tables, variants).
The raster-check stage reuses tools/w82_raster_check.cpp through the
same build recipe as tools/w82_evaluate.py, with the renorm overlay
linked in place of the conn overlay (the check itself reads only the
rasteriser). See Docs/07_validation/w87_preregistration.md.

Stages, each refusing to rerun (single run per root):
  preflight | raster-check | build-probe | run-probe | run-timing
  | external | finalize
`build-probe-raw` is pre-freeze tooling only (bilinear probe,
geometry-only canonical GLBs for freezing matched-mask hashes).

Usage:
  python tools/w87_evaluate.py --root D:/ARCMesh/W87-... --stage preflight
Exit: 0 stage completed, 2 abort (preflight mismatch / failure / rerun).
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w81_evaluate as E  # noqa: E402  (W81 harness reused by reference)
import w84_evaluate as E84  # noqa: E402  (W84 field/strata reused by reference)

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
field_rgb = E84.field_rgb
STRATA_MINIMA = E84.STRATA_MINIMA
COMPONENT_NAMES = E84.COMPONENT_NAMES
EXCLUDED_STRATA = E84.EXCLUDED_STRATA
VARIANT_NAMES = E84.VARIANT_NAMES
VARIANTS = E84.VARIANTS

W87_TOOLS = ["tools/w87_probe.cpp", "tools/w87_make_probe.py",
             "tools/w87_evaluate.py", "tools/w87_freeze.py",
             "tools/w87_gen_overlay.py", "tools/w82_gen_overlay.py",
             "tools/w82_raster_check.cpp", "tools/w81_evaluate.py",
             "tools/w84_evaluate.py", "tools/w79_gen_overlay.py"]
PREREG = "Docs/07_validation/w87_preregistration.md"
KERNELS = ("bil", "renorm")
KERNEL_NAMES = {"bil": "bilinear-prod", "renorm": "renormalized-bilinear-overlay"}
KERNEL_IDS = {"bil": 0, "renorm": 5}
PATTERNS = ("sine", "fine", "smooth", "edge", "flat")
COMBOS = [(p, "point") for p in PATTERNS] + [("sine", "int")]
DENOMINATORS = {"prospective": {"bake_views": 6, "held_views": 3, "variants": 9},
                "dev": {"bake_views": 6, "held_views": 3, "variants": 9}}
# Frozen W87 diagnostic thresholds (w87_preregistration.md). Retained
# W84/W83 bounds are preserved verbatim where they apply.
DIAGNOSTIC = {
    "replication_max_abs": 1e-6,
    "weight_recon_max_abs": 1e-5,
    "seam_gain_fit_tol": 1e-5,
    "pooled_trimmed_ratio_max": 0.60,       # W84 gate, preserved (panel sine/point L0)
    "partial_trimmed_ratio_max": 0.90,      # renorm slice must improve >= 10%
    "partial_min_candidates": 1000,         # pooled partial panel candidates (sine/point)
    "foreign_active_ratio_max": 1.25,       # pooled foreign-active er/eb nonregression
    "strata_band_psnr_loss_max_db": 0.50,
    "strata_interior_psnr_loss_max_db": 0.50,
    "strata_mae_factor": 1.25,
    "strata_mae_abs_max": 0.002,
    "nonreg_psnr_abs_mse_max": 2e-5,
    "nonreg_psnr_perfect_min_db": 40.0,
    "timing_median_ratio_max": 2.0,
    "timing_min_ratio_max": 2.0,
    "timing_peak_ws_fraction_max": 0.25,
    "timing_peak_ws_abs_bytes_max": 33554432,
    "sine_amp_loss_max": 0.02,
    "renorm_fallback_diff_max": 0.0,
}
RENORM_CAT_NAMES = {0: "NotL0", 1: "RenormPartial", 2: "AllValidExact",
                    3: "ZeroSupportExact", 4: "MissingDepthExact",
                    5: "DimMismatchExact", 6: "BadInput"}
FP_CAT_NAMES = {0: "NotL0", 1: "Accept", 2: "Border", 3: "NoDepth",
                4: "TapInvalid", 5: "TapBadDepth", 6: "Barrier",
                7: "Uncertain", 8: "FpInput"}


def prod_source_files():
    return E.prod_source_files()


def required_files():
    files = {}
    for rel in W87_TOOLS + prod_source_files() + [PREREG]:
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
        "combos": [list(c) for c in COMBOS],
        "kernels": list(KERNELS),
        "kernel_names": dict(KERNEL_NAMES),
        "variants": [dict(v) for v in VARIANTS],
        "components": list(COMPONENT_NAMES),
        "strata_minima": {str(k): dict(v) for k, v in STRATA_MINIMA.items()},
        "overlay": "overlay/bake_renorm.cpp (generated by "
                   "tools/w87_gen_overlay.py) + overlay/raster_id.cpp + "
                   "overlay headers (frozen W82 raster, byte-verified); "
                   "all hash-bound at freeze",
        "stages": ["preflight", "raster-check", "build-probe", "run-probe",
                   "run-timing", "external", "finalize"],
    }


def _geometry_paths(root, variant_name):
    geo_dir = Path(root) / "geometry" / variant_name
    return geo_dir / "canonical.glb", geo_dir / "geometry.json"


def _check_masks_minima(root, prereg, details):
    problems = []
    masks_by_variant = {}
    for vname in VARIANT_NAMES:
        canon, geom_path = _geometry_paths(root, vname)
        if not canon.is_file() or not geom_path.is_file():
            problems.append(f"geometry_missing_{vname}")
            continue
        try:
            geom = json.loads(geom_path.read_text(encoding="utf-8"))
            masks = compute_masks(canon, geom)
        except Exception as exc:  # fail closed with the reason recorded
            problems.append(f"mask_recompute_failed_{vname}")
            details[f"maskError_{vname}"] = repr(exc)
            continue
        masks_by_variant[vname] = masks
        details[f"maskHash_{vname}"] = masks["hash"]
        details[f"maskCounts_{vname}"] = masks["counts"]
        if prereg:
            frozen = prereg.get("masks", {}).get(vname, {})
            if masks["hash"] != frozen.get("hash") or masks["counts"] != frozen.get("counts"):
                problems.append(f"mask_mismatch_frozen_{vname}")
        for vi, cnt in enumerate(masks["counts"]):
            if not (cnt["interior"] > 1000 and cnt["hit"] > 0):
                problems.append(f"mask_minima_{vname}_view{vi}")
            for comp in range(17):
                for zone, minimum in STRATA_MINIMA[comp].items():
                    have = cnt.get(f"comp{comp}{zone.capitalize()}", 0)
                    if have < minimum:
                        problems.append(f"strata_minima_{vname}_view{vi}_comp{comp}_{zone}")
    return problems, masks_by_variant


def preflight(root, results, probe_config):
    problems, details = [], {}
    prereg_path = Path(root) / "PREREGISTRATION.json"
    if not prereg_path.is_file():
        if probe_config == "dev":
            # Dev rehearsal only: no freeze exists yet. Geometry + mask
            # minima are still checked in-process; the prospective
            # root (probe_config == "prospective") never takes this path.
            mask_problems, masks_by_variant = _check_masks_minima(root, None, details)
            details["devUnfrozen"] = True
            details["checkedFiles"] = 0
            return mask_problems, details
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
    for vname in VARIANT_NAMES:
        canon, geom_path = _geometry_paths(root, vname)
        if not canon.is_file() or not geom_path.is_file():
            problems.append(f"geometry_missing_{vname}")
        elif (sha256_file(canon) != geo.get(vname, {}).get("canonicalGlbSha256")
              or sha256_file(geom_path) != geo.get(vname, {}).get("geometryJsonSha256")):
            problems.append(f"geometry_hash_mismatch_{vname}")
    probe_src = REPO / "tools/w87_probe.cpp"
    if not probe_src.is_file() or sha256_file(probe_src) != geo.get("probeSourceSha256"):
        problems.append("probe_source_not_geometry_source")
    mask_problems, _ = _check_masks_minima(root, prereg, details)
    problems.extend(mask_problems)
    ov = prereg.get("overlay", {})
    overlay_specs = [
        ("renorm", "overlay/bake_renorm.cpp", "overlay/bake_renorm.diff",
         ov.get("overlayRenormSha256"), ov.get("overlayRenormDiffSha256"),
         ("sampleRenormalizedBilinear", "depthMap", "levelIndex == 0")),
        ("rasterid", "overlay/raster_id.cpp", "overlay/raster_id.diff",
         ov.get("overlayRasterSha256"), ov.get("overlayRasterDiffSha256"),
         ("triangleId",)),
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
    renorm_path = Path(root) / "overlay/bake_renorm.cpp"
    if renorm_path.is_file():
        text = renorm_path.read_text(encoding="utf-8")
        fn = text.split("sampleRenormalizedBilinear", 1)[1].split("choosePyramidLevel", 1)[0] \
            if "sampleRenormalizedBilinear" in text else ""
        if "triangleIdMap" in fn:
            problems.append("overlay_renorm_reads_winner_ids")
        if "CatmullRom" in fn:
            problems.append("overlay_renorm_contains_cubic")
        if "occlusionMarginRelative" in fn:
            problems.append("overlay_renorm_reads_margin")
    if ov.get("overlayRasterSha256") != E84.EXPECTED_RASTER_OVERLAY_SHA256:
        problems.append("raster_overlay_not_frozen_w82")
    if sha256_file(REPO / "src/geometry/bake.cpp") != ov.get("prodBakeSha256"):
        problems.append("prod_bake_changed_since_overlay")
    if sha256_file(REPO / "src/geometry/raster.cpp") != ov.get("prodRasterSha256"):
        problems.append("prod_raster_changed_since_overlay")
    details["checkedFiles"] = checked
    details["expectedFiles"] = len(required)
    return sorted(set(problems)), details


def build_probe(root, results, tmp_root, build_dir_name="build-probe", kernel="bil"):
    name = f"w87_probe_{kernel}"
    build_dir = Path(root) / build_dir_name
    obj_dir = build_dir / "obj" / name
    obj_dir.mkdir(parents=True, exist_ok=True)
    exe = build_dir / f"{name}.exe"
    overlay_include = Path(root) / "overlay" / "include"
    raster_overlay = Path(root) / "overlay" / "raster_id.cpp"
    bake_by_kernel = {"renorm": Path(root) / "overlay/bake_renorm.cpp"}
    needed = [overlay_include / "geometry" / "raster.h",
              overlay_include / "geometry" / "bake.h", raster_overlay]
    if kernel in bake_by_kernel:
        needed.append(bake_by_kernel[kernel])
    for need in needed:
        if not need.is_file():
            print(f"ABORT W87 overlay missing: {need}")
            raise SystemExit(2)
    sources = [str(REPO / "tools/w87_probe.cpp")]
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
    flags = CL_FLAGS + f" /D W87_KERNEL={KERNEL_IDS[kernel]}"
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
        bake_overlay = Path(root) / "overlay/bake_renorm.cpp"
        for needed in (overlay_include / "geometry" / "raster.h",
                       overlay_include / "geometry" / "bake.h",
                       raster_overlay, bake_overlay):
            if not needed.is_file():
                print(f"ABORT W87 overlay missing: {needed} (run overlay generators)")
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


def require_passed(root, results, stage):
    recs = [r for r in read_stages(root, results) if r["stage"] == stage]
    if not recs or not recs[-1]["extra"].get("passed"):
        print(f"ABORT stage {stage} did not pass; fail closed")
        raise SystemExit(2)


def _lum(img):
    return img[..., 0] * 0.2126 + img[..., 1] * 0.7152 + img[..., 2] * 0.0722


def _ratio(num, den):
    return float(num / den) if den > 0 else float("inf")


def classify_active(diag_winners_row, ntri, tri_comp, anchor_comp, fx, fy):
    """W86 active-2x2 support class from diag winners (slots 5,6,9,10)."""
    weights = [(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy]
    slots = [5, 6, 9, 10]
    active = [wl for wl, wt in zip(slots, weights) if wt > 0]
    classes = []
    for s, wt in zip(slots, weights):
        if wt <= 0:
            continue
        w = int(diag_winners_row[s])
        if w >= ntri:
            classes.append("missing")
        elif int(tri_comp[w]) == anchor_comp:
            classes.append("clean")
        elif int(tri_comp[w]) < 0:
            classes.append("missing")
        else:
            classes.append("foreign")
    if not classes:
        return "clean"
    # W86 definition: clean taps coexist with the bad ones; the class is
    # missing iff some active tap is sentinel and none is foreign,
    # foreign iff some active tap is another component and none is
    # sentinel, mixed iff both kinds occur among active taps.
    if "missing" in classes and "foreign" in classes:
        return "mixed"
    if "missing" in classes:
        return "missing"
    if "foreign" in classes:
        return "foreign"
    return "clean"


def external_stage(root, results, probe_config):
    root = Path(root)
    results = Path(results)
    prereg_path = root / "PREREGISTRATION.json"
    frozen = prereg_path.is_file()
    prereg = json.loads(prereg_path.read_text(encoding="utf-8")) if frozen else {}
    if frozen and probe_config == "prospective":
        mask_problems, _ = _check_masks_minima(root, prereg, {})
        if mask_problems:
            print(f"ABORT external mask recompute mismatch: {mask_problems[:5]}")
            return 2, None
    sanity, diagnostic = {}, {}

    def chk(bucket, name, ok, detail=None):
        bucket[name] = {"ok": bool(ok), "detail": detail}

    # Load probe runs.
    runs = {}
    for kern in KERNELS:
        pjson = results / f"probe-{kern}.json"
        if not pjson.is_file():
            print(f"ABORT probe output missing: {pjson}")
            return 2, None
        doc = json.loads(pjson.read_text(encoding="utf-8"))
        runs[kern] = {"doc": doc, "dir": results / f"run-{kern}",
                      "by_variant": {v["variantName"]: v for v in doc["variants"]}}
    geoms = {}
    masks_by_variant = {}
    for vname in VARIANT_NAMES:
        canon, geom_path = _geometry_paths(root, vname)
        geom = json.loads(geom_path.read_text(encoding="utf-8"))
        geoms[vname] = geom
        masks_by_variant[vname] = compute_masks(canon, geom)
    params = geoms[VARIANT_NAMES[0]]["params"]

    # --- sanity: equal inputs, replication, renorm exactness, controls ---
    for vname in VARIANT_NAMES:
        b = runs["bil"]["by_variant"][vname]
        r = runs["renorm"]["by_variant"][vname]
        chk(sanity, f"input_hash_equal_{vname}", b["inputHash"] == r["inputHash"],
            {"bil": b["inputHash"], "renorm": r["inputHash"]})
        for pat, src in COMBOS:
            pb = b["patterns"][pat]["sources"][src]
            pr = r["patterns"][pat]["sources"][src]
            chk(sanity, f"source_hash_equal_{vname}_{pat}_{src}",
                pb["sourceViewHashes"] == pr["sourceViewHashes"], None)
            for tag, prec in (("bil", pb), ("renorm", pr)):
                rep = prec["replication"]
                chk(sanity, f"replication_{tag}_{vname}_{pat}_{src}",
                    rep["blendMaxAbsDiff"] <= DIAGNOSTIC["replication_max_abs"]
                    and rep["singleViewMaxAbsDiff"] <= DIAGNOSTIC["replication_max_abs"]
                    and rep["blendValidDiffTexels"] == 0
                    and rep["singleViewValidDiffTexels"] == 0,
                    {"blendMax": rep["blendMaxAbsDiff"], "singleMax": rep["singleViewMaxAbsDiff"]})
                rn = prec["renorm"]
                chk(sanity, f"renorm_exact_{tag}_{vname}_{pat}_{src}",
                    rn["fallbackDiffVsBilMax"] <= DIAGNOSTIC["renorm_fallback_diff_max"]
                    and rn["missingDepthDiffVsBilMax"] <= DIAGNOSTIC["renorm_fallback_diff_max"]
                    and rn["dimMismatchDiffVsBilMax"] <= DIAGNOSTIC["renorm_fallback_diff_max"]
                    and rn["partial"] > 0,
                    {"partial": rn["partial"], "allValid": rn["allValid"],
                     "zeroSupport": rn["zeroSupport"], "fallbackMax": rn["fallbackDiffVsBilMax"]})
                ctl = prec["renormControls"]
                exp = {"allValid": (2, 0.0), "partial": (1, 0.0), "zeroSupport": (3, 0.0),
                       "missingDepth": (4, 0.0), "dimMismatch": (5, 0.0),
                       "zeroWeightInvalid": (2, 0.0), "badDepthPartial": (1, 0.0),
                       "oneValidLeft": (1, 0.0)}
                ok_ctl = all(ctl[k]["cat"] == exp[k][0] and ctl[k]["ok"]
                             and ctl[k]["diffVsExpected"] <= 1e-12
                             and (ctl[k]["diffVsBil"] == 0.0 if exp[k][0] != 1
                                  else ctl[k]["diffVsBil"] > 0.0)
                             for k in exp)
                chk(sanity, f"renorm_controls_{tag}_{vname}_{pat}_{src}", ok_ctl,
                    {k: [ctl[k]["cat"], ctl[k]["diffVsBil"], ctl[k]["diffVsExpected"]] for k in exp})
            # Cross-run renorm recording identity.
            chk(sanity, f"renorm_recording_equal_{vname}_{pat}_{src}",
                pb["renorm"] == pr["renorm"], None)
    # Background opacity evidence.
    b0 = runs["bil"]["by_variant"][VARIANT_NAMES[0]]
    chk(sanity, "background_opaque_textured",
        b0["background"]["allIn01"] and b0["background"]["distinctQuantized"] > 10
        and b0["sourceAlpha"]["nonOpaque"] == 0 and b0["sourceAlpha"]["checked"] > 0,
        {"background": b0["background"], "alpha": b0["sourceAlpha"]})

    # --- texbin attribution (sine/point primary; all combos pooled ratios) ---
    attribution = {}
    # Diag support classification needs mesh component table (sine/point).
    def tri_comp_of(vname):
        geom = geoms[vname]
        tris = np.array(geom["mesh"]["triangleIndices"], dtype=np.int64)
        tc = np.full(len(tris), -1, dtype=np.int64)
        for ci, comp in enumerate(geom["mesh"]["components"]):
            tc[comp["triFirst"]:comp["triFirst"] + comp["triCount"]] = ci
        return tc, len(tris)

    pooled_trim = {}   # per combo pooled panel candidate ratios
    support_tables = {}
    blend_tables = {}
    for pat, src in COMBOS:
        # Collect panel L0 candidates pooled.
        eb_all, er_all, keep_all = [], [], []
        partial_all, allvalid_all, zero_all = [], [], []
        fpaccept_all, activeclean_all, activecompclean_all = [], [], []
        level_all, ec_all = [], []
        # For trim we first need pooled eb threshold (panel, this combo).
        per_var = []
        for vname in VARIANT_NAMES:
            geom = geoms[vname]
            nviews = len(geom["bakeCameras"])
            ntex = geom["atlas"]["width"] * geom["atlas"]["height"]
            tdir = runs["bil"]["dir"] / vname / "texbin"
            world = read_bin(tdir / "texel_world.f64", np.float64, (ntex, 3))
            comp = read_bin(tdir / "texel_component.i8", np.int8, (ntex,)).astype(np.int64)
            truth_tex = field_rgb(world, comp, pat, params)
            truth_tiled = np.tile(truth_tex, (nviews, 1))
            bil = read_bin(tdir / f"{pat}_{src}_viewl0bil.f32", np.float32, (nviews * ntex, 3)).astype(np.float64)
            ren = read_bin(runs["renorm"]["dir"] / vname / "texbin" / f"{pat}_{src}_viewl0renorm.f32",
                           np.float32, (nviews * ntex, 3)).astype(np.float64)
            valid = read_bin(tdir / f"{pat}_{src}_viewvalid.u8", np.uint8, (nviews * ntex,)) != 0
            level = read_bin(tdir / f"{pat}_{src}_viewlevel.u8", np.uint8, (nviews * ntex,))
            rcat = read_bin(tdir / f"{pat}_{src}_viewrenormcat.u8", np.uint8, (nviews * ntex,))
            fpcat = read_bin(tdir / f"{pat}_{src}_viewfpcat.u8", np.uint8, (nviews * ntex,))
            chosen_b = read_bin(tdir / f"{pat}_{src}_viewchosen.f32", np.float32, (nviews * ntex, 3)).astype(np.float64)
            chosen_r = read_bin(runs["renorm"]["dir"] / vname / "texbin" / f"{pat}_{src}_viewchosen.f32",
                                np.float32, (nviews * ntex, 3)).astype(np.float64)
            comp_tiled = np.tile(comp, nviews)
            eb = np.mean((bil - truth_tiled) ** 2, axis=1)
            er = np.mean((ren - truth_tiled) ** 2, axis=1)
            ec = np.mean((chosen_b - truth_tiled) ** 2, axis=1)
            # Exact unchanged paths (evaluator-side, from texbins).
            l0 = valid & (level == 0)
            nonpartial = l0 & (rcat != 1)
            maxdiff_nonpartial = float(np.max(np.abs(ren[nonpartial] - bil[nonpartial]))) if np.any(nonpartial) else 0.0
            maxdiff_lgt = float(np.max(np.abs(chosen_r[valid & (level > 0)] - chosen_b[valid & (level > 0)]))) \
                if np.any(valid & (level > 0)) else 0.0
            maxdiff_np_chosen = float(np.max(np.abs(chosen_r[nonpartial] - bil[nonpartial]))) if np.any(nonpartial) else 0.0
            chk(sanity, f"exact_unchanged_{vname}_{pat}_{src}",
                maxdiff_nonpartial == 0.0 and maxdiff_lgt == 0.0 and maxdiff_np_chosen == 0.0,
                {"nonpartialL0": maxdiff_nonpartial, "levelGt0Chosen": maxdiff_lgt,
                 "nonpartialChosen": maxdiff_np_chosen})
            per_var.append(dict(vname=vname, eb=eb, er=er, ec=ec, valid=valid, level=level,
                                rcat=rcat, fpcat=fpcat, comp_tiled=comp_tiled, nviews=nviews, ntex=ntex,
                                world=world, comp=comp, truth_tex=truth_tex))
        panel_eb = np.concatenate([p["eb"][p["valid"] & (p["level"] == 0) & (p["comp_tiled"] == 0)] for p in per_var])
        thr = float(np.quantile(panel_eb, 0.95)) if panel_eb.size else 0.0
        agg = {"trimThreshold": thr, "panelL0Candidates": int(panel_eb.size)}
        def group_stats(mask_fn, name):
            eb_g, er_g = [], []
            for p in per_var:
                m = mask_fn(p)
                eb_g.append(p["eb"][m]); er_g.append(p["er"][m])
            eb_g = np.concatenate(eb_g) if eb_g else np.zeros(0)
            er_g = np.concatenate(er_g) if er_g else np.zeros(0)
            keep = eb_g <= thr
            return {"candidates": int(eb_g.size), "trimmed": int(np.count_nonzero(keep)),
                    "ebMass": float(np.sum(eb_g)), "erMass": float(np.sum(er_g)),
                    "trimmedEbMass": float(np.sum(eb_g[keep])) if eb_g.size else 0.0,
                    "trimmedErMass": float(np.sum(er_g[keep])) if eb_g.size else 0.0,
                    "ratio": _ratio(np.sum(er_g), np.sum(eb_g)),
                    "trimmedRatio": _ratio(np.sum(er_g[keep]), np.sum(eb_g[keep])) if eb_g.size else float("inf")}
        panel = lambda p: p["valid"] & (p["level"] == 0) & (p["comp_tiled"] == 0)
        agg["panel"] = group_stats(panel, "panel")
        agg["partial"] = group_stats(lambda p: panel(p) & (p["rcat"] == 1), "partial")
        agg["allValid"] = group_stats(lambda p: panel(p) & (p["rcat"] == 2), "allValid")
        agg["zeroSupport"] = group_stats(lambda p: panel(p) & (p["rcat"] == 3), "zeroSupport")
        agg["fpAccept"] = group_stats(lambda p: panel(p) & (p["fpcat"] == 1), "fpAccept")
        agg["activeCleanNotFp"] = group_stats(lambda p: panel(p) & (p["rcat"] == 2) & (p["fpcat"] != 1), "acnf")
        agg["fpBarrier"] = group_stats(lambda p: panel(p) & (p["fpcat"] == 6), "barrier")
        agg["fpBorder"] = group_stats(lambda p: panel(p) & (p["fpcat"] == 2), "border")
        agg["fpTapInvalid"] = group_stats(lambda p: panel(p) & (p["fpcat"] == 4), "tapinvalid")
        # Levels separately (chosen-level error mass; L0 renorm hypothetical).
        for lv in (0, 1, 2):
            if lv < 2:
                mf = lambda p, lv=lv: p["valid"] & (p["comp_tiled"] == 0) & (p["level"] == lv)
            else:
                mf = lambda p: p["valid"] & (p["comp_tiled"] == 0) & (p["level"] >= 2)
            eb_g = np.concatenate([p["eb"][mf(p)] for p in per_var]) if per_var else np.zeros(0)
            ec_g = np.concatenate([p["ec"][mf(p)] for p in per_var]) if per_var else np.zeros(0)
            agg[f"level{lv if lv < 2 else '2plus'}"] = {
                "candidates": int(eb_g.size), "ebMassL0": float(np.sum(eb_g)),
                "chosenMass": float(np.sum(ec_g))}
        pooled_trim[f"{pat}_{src}"] = agg
        attribution[f"{pat}_{src}"] = agg

    # Sine/point support proxy distinction via diag winners (active 2x2 comp).
    if True:
        pat, src = "sine", "point"
        thr = pooled_trim[f"{pat}_{src}"]["trimThreshold"]
        rows = {"activeCleanComp": [], "activeMissingComp": [], "activeForeignComp": [],
                "activeMixedComp": [], "activeCleanNotFp": [], "fpAccept": [],
                "foreignActiveAllComp": [], "missingActiveAllComp": []}
        eb_rows = {k: [] for k in rows}; er_rows = {k: [] for k in rows}
        for vname in VARIANT_NAMES:
            geom = geoms[vname]
            tc, ntri = tri_comp_of(vname)
            nviews = len(geom["bakeCameras"])
            ntex = geom["atlas"]["width"] * geom["atlas"]["height"]
            tdir = runs["bil"]["dir"] / vname / "texbin"
            world = read_bin(tdir / "texel_world.f64", np.float64, (ntex, 3))
            comp = read_bin(tdir / "texel_component.i8", np.int8, (ntex,)).astype(np.int64)
            truth_tex = field_rgb(world, comp, pat, params)
            truth_tiled = np.tile(truth_tex, (nviews, 1))
            bil = read_bin(tdir / f"{pat}_{src}_viewl0bil.f32", np.float32, (nviews * ntex, 3)).astype(np.float64)
            ren = read_bin(runs["renorm"]["dir"] / vname / "texbin" / f"{pat}_{src}_viewl0renorm.f32",
                           np.float32, (nviews * ntex, 3)).astype(np.float64)
            valid = read_bin(tdir / f"{pat}_{src}_viewvalid.u8", np.uint8, (nviews * ntex,)) != 0
            level = read_bin(tdir / f"{pat}_{src}_viewlevel.u8", np.uint8, (nviews * ntex,))
            fpcat = read_bin(tdir / f"{pat}_{src}_viewfpcat.u8", np.uint8, (nviews * ntex,))
            eb = np.mean((bil - truth_tiled) ** 2, axis=1)
            er = np.mean((ren - truth_tiled) ** 2, axis=1)
            covered_idx = read_bin(tdir / "diag_covered_index.u32", np.uint32, (int(np.count_nonzero(read_bin(tdir / 'texel_covered.u8', np.uint8, (ntex,)))),))
            anchors = read_bin(tdir / "diag_anchor.u32", np.uint32, covered_idx.shape)
            diag_uv = read_bin(tdir / "diag_uv.f32", np.float32, (nviews * covered_idx.size, 2)).reshape(nviews, covered_idx.size, 2)
            diag_win = read_bin(tdir / "diag_winners.u32", np.uint32, (nviews * covered_idx.size * 16,)).reshape(nviews, covered_idx.size, 16)
            diag_valid = read_bin(tdir / "diag_valid.u8", np.uint8, (nviews * covered_idx.size,)).reshape(nviews, covered_idx.size) != 0
            ordinal = -np.ones(ntex, dtype=np.int64)
            ordinal[covered_idx] = np.arange(covered_idx.size)
            comp_tiled = np.tile(comp, nviews)
            mask_panel = valid & (level == 0) & (comp_tiled == 0)
            mask_all = valid & (level == 0)
            idxs = np.nonzero(mask_all)[0]
            cls_arr = np.full(mask_panel.shape, "", dtype=object)
            for flat in idxs:
                vi = int(flat // ntex); t = int(flat % ntex)
                o = int(ordinal[t])
                if o < 0 or not diag_valid[vi, o]:
                    cls_arr[flat] = "unclassifiable"; continue
                anchor_tri = int(anchors[o])
                acom = int(tc[anchor_tri]) if anchor_tri < ntri else -1
                if acom < 0:
                    cls_arr[flat] = "unclassifiable"; continue
                u_, v_ = diag_uv[vi, o]
                camw, camh = geom["bakeCameras"][vi]["width"], geom["bakeCameras"][vi]["height"]
                uc = min(max(float(u_), 0.0), camw - 1.0); vc = min(max(float(v_), 0.0), camh - 1.0)
                cls_arr[flat] = classify_active(diag_win[vi, o], ntri, tc, acom, uc - np.floor(uc), vc - np.floor(vc))
            for name, sel in (("activeCleanComp", cls_arr == "clean"),
                              ("activeMissingComp", cls_arr == "missing"),
                              ("activeForeignComp", cls_arr == "foreign"),
                              ("activeMixedComp", cls_arr == "mixed"),
                              ("activeCleanNotFp", (cls_arr == "clean") & (fpcat != 1)),
                              ("fpAccept", fpcat == 1)):
                m = mask_panel & sel
                eb_rows[name].append(eb[m]); er_rows[name].append(er[m])
            for name, sel in (("foreignActiveAllComp", (cls_arr == "foreign") | (cls_arr == "mixed")),
                              ("missingActiveAllComp", (cls_arr == "missing") | (cls_arr == "mixed"))):
                m = mask_all & sel
                eb_rows[name].append(eb[m]); er_rows[name].append(er[m])
        sup = {}
        for name in rows:
            e_ = np.concatenate(eb_rows[name]) if eb_rows[name] else np.zeros(0)
            r_ = np.concatenate(er_rows[name]) if er_rows[name] else np.zeros(0)
            keep = e_ <= thr
            sup[name] = {"candidates": int(e_.size), "trimmed": int(np.count_nonzero(keep)),
                         "ebMass": float(np.sum(e_)), "erMass": float(np.sum(r_)),
                         "trimmedRatio": _ratio(np.sum(r_[keep]), np.sum(e_[keep])) if e_.size else float("inf"),
                         "ratio": _ratio(np.sum(r_), np.sum(e_))}
        support_tables = sup
        chk(diagnostic, "active2x2_proxy_distinguished",
            sup["activeCleanComp"]["candidates"] > sup["fpAccept"]["candidates"] > 0
            and sup["activeCleanNotFp"]["candidates"] > 0,
            {k: v["candidates"] for k, v in sup.items()})
        chk(diagnostic, "foreign_active_nonregression",
            sup["foreignActiveAllComp"]["ratio"] <= DIAGNOSTIC["foreign_active_ratio_max"]
            if sup["foreignActiveAllComp"]["candidates"] > 0 else False,
            sup["foreignActiveAllComp"])

    # Blend-level attribution with native weights (sine point + sine int).
    for pat, src in (("sine", "point"), ("sine", "int")):
        net_b = net_r = gross_b = gross_r = 0.0
        wmand_b = wmand_r = 0.0
        recon_max = 0.0
        stage_counts = {}
        texels_total = 0
        for vname in VARIANT_NAMES:
            geom = geoms[vname]
            nviews = len(geom["bakeCameras"])
            ntex = geom["atlas"]["width"] * geom["atlas"]["height"]
            tdir_b = runs["bil"]["dir"] / vname / "texbin"
            tdir_r = runs["renorm"]["dir"] / vname / "texbin"
            world = read_bin(tdir_b / "texel_world.f64", np.float64, (ntex, 3))
            comp = read_bin(tdir_b / "texel_component.i8", np.int8, (ntex,)).astype(np.int64)
            truth = field_rgb(world, comp, pat, params)
            panel = comp == 0
            for kern, tdir in (("bil", tdir_b), ("renorm", tdir_r)):
                chosen = read_bin(tdir / f"{pat}_{src}_viewchosen.f32", np.float32, (nviews * ntex, 3)).astype(np.float64).reshape(nviews, ntex, 3)
                repl = read_bin(tdir / f"{pat}_{src}_replblend.f32", np.float32, (ntex, 3)).astype(np.float64)
                rvalid = read_bin(tdir / f"{pat}_{src}_replblend_valid.u8", np.uint8, (ntex,)) != 0
                nw = read_bin(tdir / f"{pat}_{src}_viewnormweight.f32", np.float32, (nviews * ntex,)).astype(np.float64).reshape(nviews, ntex)
                rcat = read_bin(tdir / f"{pat}_{src}_viewrenormcat.u8", np.uint8, (nviews * ntex,)).reshape(nviews, ntex)
                level = read_bin(tdir / f"{pat}_{src}_viewlevel.u8", np.uint8, (nviews * ntex,)).reshape(nviews, ntex)
                bil = read_bin(tdir_b / f"{pat}_{src}_viewl0bil.f32", np.float32, (nviews * ntex, 3)).astype(np.float64).reshape(nviews, ntex, 3)
                ren = read_bin(tdir_r / f"{pat}_{src}_viewl0renorm.f32", np.float32, (nviews * ntex, 3)).astype(np.float64).reshape(nviews, ntex, 3)
                eb_c = np.mean((bil - truth[None]) ** 2, axis=2)
                er_c = np.mean((ren - truth[None]) ** 2, axis=2)
                ec_c = np.mean((chosen - truth[None]) ** 2, axis=2)
                err_c = np.where(level == 0, eb_c if kern == "bil" else er_c, ec_c)
                sel = rvalid & panel
                texels_total += int(np.count_nonzero(sel)) if kern == "bil" else 0
                net = float(np.sum(np.mean((repl[sel] - truth[sel]) ** 2, axis=1)))
                gross = float(np.sum(nw[:, sel] * err_c[:, sel]))
                recon = np.sum(nw[:, sel, None] * chosen[:, sel, :], axis=0)
                if recon.size:
                    recon_max = max(recon_max, float(np.max(np.abs(recon - repl[sel]))))
                partial_acc = (rcat == 1) & (level == 0)
                wm = float(np.sum(nw[:, sel][partial_acc[:, sel]] *
                                  (eb_c[:, sel] if kern == "bil" else er_c[:, sel])[partial_acc[:, sel]])) \
                    if np.any(partial_acc[:, sel]) else 0.0
                if kern == "bil":
                    net_b += net; gross_b += gross; wmand_b += wm
                else:
                    net_r += net; gross_r += gross; wmand_r += wm
            # Stage table (renorm run, panel L0 candidates).
            acc = read_bin(tdir_r / f"{pat}_{src}_viewaccepted.u8", np.uint8, (nviews * ntex,)).reshape(nviews, ntex)
            rcat2 = read_bin(tdir_r / f"{pat}_{src}_viewrenormcat.u8", np.uint8, (nviews * ntex,)).reshape(nviews, ntex)
            level2 = read_bin(tdir_r / f"{pat}_{src}_viewlevel.u8", np.uint8, (nviews * ntex,)).reshape(nviews, ntex)
            valid2 = read_bin(tdir_r / f"{pat}_{src}_viewvalid.u8", np.uint8, (nviews * ntex,)).reshape(nviews, ntex) != 0
            bil2 = read_bin(tdir_b / f"{pat}_{src}_viewl0bil.f32", np.float32, (nviews * ntex, 3)).astype(np.float64).reshape(nviews, ntex, 3)
            eb2 = np.mean((bil2 - truth[None]) ** 2, axis=2)
            for code, cname in ((1, "anchor"), (2, "contributor"), (3, "disagreement"), (4, "capDropped")):
                for rname, rsel in (("partial", rcat2 == 1), ("nonpartial", rcat2 != 1)):
                    m = valid2 & (level2 == 0) & panel[None] & rsel & (acc == code)
                    key = f"{cname}_{rname}"
                    e0 = stage_counts.get(key, {"n": 0, "ebMass": 0.0})
                    e0["n"] += int(np.count_nonzero(m)); e0["ebMass"] += float(np.sum(eb2[m]))
                    stage_counts[key] = e0
        blend_tables[f"{pat}_{src}"] = {
            "panelTexels": texels_total, "netBil": net_b, "netRenorm": net_r,
            "grossBil": gross_b, "grossRenorm": gross_r,
            "netOverGrossBil": _ratio(net_b, gross_b), "netOverGrossRenorm": _ratio(net_r, gross_r),
            "weightedPartialBil": wmand_b, "weightedPartialRenorm": wmand_r,
            "weightedPartialRatio": _ratio(wmand_r, wmand_b),
            "reconMaxAbsDiff": recon_max, "stages": stage_counts}
        chk(sanity, f"weight_reconstruction_{pat}_{src}",
            recon_max <= DIAGNOSTIC["weight_recon_max_abs"] and texels_total > 0,
            {"reconMax": recon_max, "texels": texels_total})
        # Seam gains per texel (prod ~= g * replblend), renorm run.
        gains_all, seam_bad = [], 0
        seam_mse_repl = seam_mse_prod = 0.0
        for vname in VARIANT_NAMES:
            geom = geoms[vname]
            ntex = geom["atlas"]["width"] * geom["atlas"]["height"]
            tdir = runs["renorm"]["dir"] / vname / "texbin"
            repl = read_bin(tdir / f"{pat}_{src}_replblend.f32", np.float32, (ntex, 3)).astype(np.float64)
            prod = read_bin(tdir / f"{pat}_{src}_prod.f32", np.float32, (ntex, 3)).astype(np.float64)
            rv = read_bin(tdir / f"{pat}_{src}_replblend_valid.u8", np.uint8, (ntex,)) != 0
            pv = read_bin(tdir / f"{pat}_{src}_prod_valid.u8", np.uint8, (ntex,)) != 0
            m = rv & pv
            if np.any(m):
                denom = np.sum(repl[m] ** 2, axis=1)
                g = np.where(denom > 0, np.sum(prod[m] * repl[m], axis=1) / np.maximum(denom, 1e-300), 1.0)
                resid = np.max(np.abs(prod[m] - g[:, None] * repl[m]), axis=1)
                gains_all.append(g); seam_bad += int(np.count_nonzero(resid > DIAGNOSTIC["seam_gain_fit_tol"]))
                okm = resid <= DIAGNOSTIC["seam_gain_fit_tol"]
                seam_mse_prod += float(np.sum(np.mean((prod[m] - repl[m]) ** 2, axis=1)[okm]))
        gains = np.concatenate(gains_all) if gains_all else np.zeros(0)
        blend_tables[f"{pat}_{src}"]["seamGain"] = {
            "n": int(gains.size), "bad": int(seam_bad),
            "min": float(np.min(gains)) if gains.size else None,
            "max": float(np.max(gains)) if gains.size else None,
            "median": float(np.median(gains)) if gains.size else None}

    # --- pooled trimmed + partial gates (sine/point primary) ---
    agg = pooled_trim["sine_point"]
    chk(diagnostic, "pooled_trimmed_ratio_renorm",
        agg["panel"]["trimmedRatio"] <= DIAGNOSTIC["pooled_trimmed_ratio_max"],
        {"ratio": agg["panel"]["trimmedRatio"], "candidates": agg["panel"]["candidates"],
         "trimmed": agg["panel"]["trimmed"], "threshold": agg["trimThreshold"]})
    chk(diagnostic, "partial_trimmed_ratio",
        agg["partial"]["trimmedRatio"] <= DIAGNOSTIC["partial_trimmed_ratio_max"]
        and agg["partial"]["candidates"] >= DIAGNOSTIC["partial_min_candidates"],
        {"ratio": agg["partial"]["trimmedRatio"], "candidates": agg["partial"]["candidates"],
         "trimmedEbMass": agg["partial"]["trimmedEbMass"]})
    # Finest colour controls: flat leakage slice.
    flat_agg = pooled_trim["flat_point"]["panel"]
    chk(diagnostic, "flat_panel_nonregression",
        flat_agg["ratio"] <= 1.0, {"ratio": flat_agg["ratio"], "candidates": flat_agg["candidates"]})

    # --- decoded GLB external (point patterns + sine int) ---
    masks_by_variant = {vn: masks_by_variant[vn] for vn in VARIANT_NAMES}
    pooled, strata_results = {}, {}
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
        cont_srgb = {}
        for pat, _src in COMBOS:
            if pat not in cont_srgb:
                cont_srgb[pat] = [E.linear_to_srgb_np(field_rgb(v["hit"]["world"], v["comp"], pat, params)) for v in views]
        cont_all[vname] = {p: cont_srgb[p] for p in PATTERNS}
        for pat, src in COMBOS:
            for kern in KERNELS:
                info = runs[kern]["by_variant"][vname]["patterns"][pat]["sources"][src]["prodGlb"]
                path = runs[kern]["dir"] / vname / Path(info["path"]).name
                g = glb_geometry(path)
                glbs[(vname, kern, pat, src)] = g
                geo_equal = (np.array_equal(g["positions"], canon_g["positions"])
                             and np.array_equal(g["tris"], canon_g["tris"])
                             and np.array_equal(g["uvs"], canon_g["uvs"]))
                chk(sanity, f"glb_{vname}_{kern}_{pat}_{src}_geometry",
                    bool(geo_equal) and bool(info["validate"]["ok"]), None)
                # Quantization prediction from texbin prod (point only in W84;
                # applied to every combo here against its own texbin).
                tdir = runs[kern]["dir"] / vname / "texbin"
                lin = read_bin(tdir / f"{pat}_{src}_prod.f32", np.float32, (ntex, 3)).astype(np.float32)
                mask = (read_bin(tdir / f"{pat}_{src}_prod_valid.u8", np.uint8, (ntex,)) != 0) | \
                       (read_bin(tdir / f"{pat}_{src}_prod_gutter.u8", np.uint8, (ntex,)) != 0)
                png = g["png_img"].reshape(-1, 3).astype(np.int64)
                pred = predicted_png_byte(lin)
                diff = int(np.count_nonzero(png[mask] != pred[mask]))
                chk(sanity, f"quant_prediction_{vname}_{kern}_{pat}_{src}", diff == 0,
                    {"diffChannels": diff, "checkedTexels": int(np.count_nonzero(mask))})
                # Coverage/holes equality is structural (same candidates):
                # prod valid counts will be compared across kernels below.
        sampled, holes, hole_masks = {}, {}, {}
        for pat, src in COMBOS:
            for kern in KERNELS:
                key = (kern, pat, src)
                sampled[key] = []; hole_masks[key] = []; holes[key] = 0
                img = glbs[(vname, kern, pat, src)]["png_img"].astype(np.float64) / 255.0
                for v in views:
                    s, hole = E.sample_png_bilinear(img, v["uv"][..., 0], v["uv"][..., 1])
                    sampled[key].append(s); hole_masks[key].append(hole)
                    holes[key] += int(np.count_nonzero(hole & v["interior"]))
        sampled_all[vname] = sampled
        holes_all[vname] = holes
        for pat, src in COMBOS:
            pooled[vname][f"{pat}_{src}"] = {}
            for kern in KERNELS:
                entry = {"holesInterior": holes[(kern, pat, src)]}
                for mask_name in ("interior", "all", "band"):
                    per_view = []
                    for vi, v in enumerate(views):
                        m = v["both"] if mask_name == "all" else v[mask_name]
                        per_view.append(mask_metrics(sampled[(kern, pat, src)][vi], cont_srgb[pat][vi], m))
                    entry[mask_name] = pool_metrics(per_view)
                pooled[vname][f"{pat}_{src}"][kern] = entry
        for pat, src in COMBOS:
            for vi, v in enumerate(views):
                for comp in range(17):
                    for zone in ("interior", "band"):
                        mask = v[zone] & (v["comp"] == comp)
                        n = int(np.count_nonzero(mask))
                        minimum = STRATA_MINIMA[comp][zone]
                        mb = mask_metrics(sampled[("bil", pat, src)][vi], cont_srgb[pat][vi], mask)
                        mf = mask_metrics(sampled[("renorm", pat, src)][vi], cont_srgb[pat][vi], mask)
                        hb = int(np.count_nonzero(hole_masks[("bil", pat, src)][vi][mask])) if n else 0
                        hf = int(np.count_nonzero(hole_masks[("renorm", pat, src)][vi][mask])) if n else 0
                        key = f"{vname}|{pat}_{src}|v{vi}|c{comp}|{zone}"
                        if n == 0:
                            psnr_ok = mae_ok = holes_ok = False; delta = 0.0; mse_b = mse_f = 0.0
                        else:
                            delta = float(mf["psnr"] - mb["psnr"]); mse_b = mb["se"] / n; mse_f = mf["se"] / n
                            bound = DIAGNOSTIC["strata_band_psnr_loss_max_db"] if zone == "band" \
                                else DIAGNOSTIC["strata_interior_psnr_loss_max_db"]
                            psnr_ok = (mf["psnr"] >= mb["psnr"] - bound) or \
                                      (mse_f <= mse_b + DIAGNOSTIC["nonreg_psnr_abs_mse_max"] and
                                       mf["psnr"] >= DIAGNOSTIC["nonreg_psnr_perfect_min_db"])
                            mae_ok = mf["mae"] <= mb["mae"] * DIAGNOSTIC["strata_mae_factor"] + \
                                     DIAGNOSTIC["strata_mae_abs_max"]
                            if not mae_ok:
                                mae_ok = (mf["psnr"] >= DIAGNOSTIC["nonreg_psnr_perfect_min_db"] and
                                          mse_f <= mse_b + DIAGNOSTIC["nonreg_psnr_abs_mse_max"])
                            holes_ok = (hf == hb)
                        excluded = comp in EXCLUDED_STRATA
                        strata_results[key] = {
                            "count": n, "minimum": minimum, "excluded": excluded, "vacuous": bool(n == 0),
                            "bilPsnr": mb["psnr"], "renormPsnr": mf["psnr"], "deltaDb": delta,
                            "bilMae": mb["mae"], "renormMae": mf["mae"], "bilHoles": hb, "renormHoles": hf,
                            "bilMse": mse_b, "renormMse": mse_f,
                            "component": COMPONENT_NAMES[comp] if comp else vname}
                        if not excluded and n > 0:
                            chk(diagnostic, f"strata_{vname}_{pat}_{src}_v{vi}_c{comp}_{zone}",
                                bool(psnr_ok and mae_ok and holes_ok), strata_results[key])
        # Holes equality across kernels per combo (structural).
        chk(sanity, f"holes_equal_{vname}",
            all(holes[("bil", p, s)] == holes[("renorm", p, s)] for p, s in COMBOS),
            {f"{p}_{s}": [holes[("bil", p, s)], holes[("renorm", p, s)]] for p, s in COMBOS})

    def pooled_psnr_for(kern, pat, src, comp):
        per_view = []
        for vname in VARIANT_NAMES:
            for vi, v in enumerate(masks_by_variant[vname]["views"]):
                m = v["interior"] & (v["comp"] == comp)
                if np.any(m):
                    per_view.append(mask_metrics(sampled_all[vname][(kern, pat, src)][vi],
                                                 cont_all[vname][pat][vi], m))
        return pool_metrics(per_view)

    def sine_amp_ratio(kern, src):
        chans = []
        for c in range(3):
            G = np.zeros((3, 3)); rhs = np.zeros(3)
            for vname in VARIANT_NAMES:
                for vi, v in enumerate(masks_by_variant[vname]["views"]):
                    mask = v["interior"] & (v["comp"] == 0)
                    s_lin = E.srgb_to_linear_np(np.clip(sampled_all[vname][(kern, "sine", src)][vi], 0.0, 1.0))
                    xw = v["hit"]["world"][..., 0][mask]; yw = v["hit"]["world"][..., 1][mask]
                    theta = 2.0 * np.pi * (params["sineFx"][c] * xw + params["sineFy"][c] * yw)
                    basis = np.stack([np.sin(theta), np.cos(theta), np.ones_like(theta)], axis=1)
                    G += basis.T @ basis; rhs += basis.T @ s_lin[..., c][mask]
            coef = np.linalg.solve(G, rhs)
            chans.append(float(np.hypot(coef[0], coef[1]) / params["sineAmp"]))
        return chans

    amp_b = sine_amp_ratio("bil", "point"); amp_r = sine_amp_ratio("renorm", "point")
    ps_b = pooled_psnr_for("bil", "sine", "point", 0); ps_r = pooled_psnr_for("renorm", "sine", "point", 0)
    chk(diagnostic, "sine_panel_nonregression",
        min(amp_r) >= min(amp_b) - DIAGNOSTIC["sine_amp_loss_max"]
        and ps_r["psnr"] >= ps_b["psnr"] - DIAGNOSTIC["strata_interior_psnr_loss_max_db"],
        {"ampBil": amp_b, "ampRenorm": amp_r, "psnrBil": ps_b, "psnrRenorm": ps_r})

    # Timing.
    timing = {}
    for kern in KERNELS:
        tp = results / f"timing-{kern}.json"
        if tp.is_file():
            timing[kern] = json.loads(tp.read_text(encoding="utf-8"))
    timing_by_variant = {k: {v["variantName"]: v for v in timing.get(k, {}).get("variants", [])}
                         for k in KERNELS}
    def _med(vals):
        vals = sorted(vals); return vals[len(vals) // 2] if vals else 0.0
    have_timing = all(k in timing_by_variant and len(timing_by_variant[k]) == len(VARIANT_NAMES)
                        for k in KERNELS)
    med_b = _med([timing_by_variant["bil"][vn]["medianSeconds"] for vn in VARIANT_NAMES]) if have_timing else 0.0
    med_r = _med([timing_by_variant["renorm"][vn]["medianSeconds"] for vn in VARIANT_NAMES]) if have_timing else 0.0
    min_b = _med([timing_by_variant["bil"][vn]["minSeconds"] for vn in VARIANT_NAMES]) if have_timing else 0.0
    min_r = _med([timing_by_variant["renorm"][vn]["minSeconds"] for vn in VARIANT_NAMES]) if have_timing else 0.0
    med_ratio = _ratio(med_r, med_b); min_ratio = _ratio(min_r, min_b)
    ws_ok = have_timing and timing["renorm"].get("peakWorkingSetBytes", 0) <= \
        timing["bil"].get("peakWorkingSetBytes", 0) * (1.0 + DIAGNOSTIC["timing_peak_ws_fraction_max"]) + \
        DIAGNOSTIC["timing_peak_ws_abs_bytes_max"]
    chk(diagnostic, "timing_median_ratio", have_timing and med_ratio <= DIAGNOSTIC["timing_median_ratio_max"],
        {"medianRatio": med_ratio, "minRatio": min_ratio})
    chk(diagnostic, "timing_min_ratio", have_timing and min_ratio <= DIAGNOSTIC["timing_min_ratio_max"],
        {"minRatio": min_ratio})
    chk(diagnostic, "timing_working_set", bool(ws_ok),
        {"bilPeakWs": timing.get("bil", {}).get("peakWorkingSetBytes"),
         "renormPeakWs": timing.get("renorm", {}).get("peakWorkingSetBytes")})
    chk(sanity, "timing_records_present", have_timing,
        {k: (timing.get(k, {}).get("kernelId"), len(timing_by_variant.get(k, {}))) for k in KERNELS})

    # W72 absolute (separate verdicts per kernel).
    w72 = {}
    for kern in KERNELS:
        checks = {}; npass = 0; total = 0
        for vname in VARIANT_NAMES:
            _, directed_probe = E.component_map_from_geometry(runs[kern]["by_variant"][vname])
            directed_set = set(directed_probe)
            views = masks_by_variant[vname]["views"]
            for pat in PATTERNS:
                mm = runs[kern]["by_variant"][vname]["patterns"][pat]["sources"]["point"]["metrics"]
                ext = pooled[vname][f"{pat}_point"][kern]["interior"]
                lum_a, lum_b = [], []
                for vi, v in enumerate(views):
                    lum_a.append(_lum(sampled_all[vname][(kern, pat, "point")][vi])[v["interior"]])
                    lum_b.append(_lum(cont_all[vname][pat][vi])[v["interior"]])
                ssim = E.pooled_global_ssim(lum_a, lum_b)
                g = glbs[(vname, kern, pat, "point")]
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
                    "holes": (holes_all[vname][(kern, pat, "point")] <= W72_ABSOLUTE["heldout_holes_max"], holes_all[vname][(kern, pat, "point")]),
                    "winding": (agree >= W72_ABSOLUTE["winding_agreement_min"], agree),
                }
                for name, (ok, val) in rows.items():
                    checks[f"{vname}|{pat}_{name}"] = {"ok": bool(ok), "value": val,
                                                        "vacuous": bool(name == "seam" and seam_vacuous)}
                    npass += int(bool(ok)); total += 1
        w72[kern] = {"passed": npass, "total": total, "checks": checks}

    sanity_pass = all(v["ok"] for v in sanity.values())
    diagnostic_pass = all(v["ok"] for v in diagnostic.values())
    partial_ratio = agg["partial"]["trimmedRatio"]
    pooled_ratio = agg["panel"]["trimmedRatio"]
    if not sanity_pass:
        verdict = "FAIL-SANITY"
    elif diagnostic_pass:
        verdict = "RENORM_PASS"
    elif (pooled_ratio > DIAGNOSTIC["pooled_trimmed_ratio_max"]
          and partial_ratio <= DIAGNOSTIC["partial_trimmed_ratio_max"]
          and agg["partial"]["candidates"] >= DIAGNOSTIC["partial_min_candidates"]):
        verdict = "RENORM_PARTIAL_BENEFIT_POOLED_FAIL"
    else:
        verdict = "RENORM_REJECTED"
    summary = {
        "config": prereg.get("config") if frozen else expected_config(root, probe_config),
        "devUnfrozen": not frozen,
        "maskHashByVariant": {vn: masks_by_variant[vn]["hash"] for vn in VARIANT_NAMES},
        "verdictSanity": "PASS" if sanity_pass else "FAIL",
        "sanityPassed": sum(1 for v in sanity.values() if v["ok"]), "sanityTotal": len(sanity),
        "verdictDiagnostic": "PASS" if diagnostic_pass else "FAIL",
        "diagnosticPassed": sum(1 for v in diagnostic.values() if v["ok"]),
        "diagnosticTotal": len(diagnostic),
        "verdictKernel": verdict,
        "verdictW72AbsoluteBil": "PASS" if w72["bil"]["passed"] == w72["bil"]["total"] else "FAIL",
        "verdictW72AbsoluteRenorm": "PASS" if w72["renorm"]["passed"] == w72["renorm"]["total"] else "FAIL",
        "w72": w72, "sanity": sanity, "diagnostic": diagnostic,
        "pooledTrimmed": pooled_trim, "supportProxy": support_tables,
        "blendAttribution": blend_tables,
        "pooled": pooled, "strata": strata_results,
        "sinePanel": {"ampBil": amp_b, "ampRenorm": amp_r, "psnrBil": ps_b, "psnrRenorm": ps_r,
                      "trimmedRatio": pooled_ratio, "partialTrimmedRatio": partial_ratio},
        "timing": {"bil": timing.get("bil", {}), "renorm": timing.get("renorm", {}),
                   "medianRatio": med_ratio, "minRatio": min_ratio},
    }
    (results / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return (0 if sanity_pass else 2), summary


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
            detail = {"problems": sorted(set(problems)), "details": details, "passed": False}
            Path(results).mkdir(parents=True, exist_ok=True)
            append_stage(root, results, stage, [], extra=detail)
            print(json.dumps({"problems": sorted(set(problems)), "seconds": el}, indent=2))
            return 2
        detail = {"problems": [], "details": details, "passed": True}
        append_stage(root, results, stage,
                     [{"label": "preflight-inprocess", "argv": ["inprocess"], "rc": 0, "seconds": el}],
                     extra=detail)
        print(f"[preflight] PASS checked={details.get('checkedFiles')} seconds={el}")
        return 0

    if stage == "raster-check":
        refuse_if_done(root, results, stage)
        require_stage(root, results, "preflight")
        require_passed(root, results, "preflight")
        return raster_check_stage(root, results)

    if stage == "build-probe":
        refuse_if_done(root, results, stage)
        require_stage(root, results, "preflight")
        require_passed(root, results, "preflight")
        launches = []
        for kern in KERNELS:
            launches.append(build_probe(root, results, tmp_root / f"build-{kern}",
                                        build_dir_name=f"build-probe-{kern}", kernel=kern))
        ok = all(x["rc"] == 0 for x in launches)
        append_stage(root, results, stage, launches, extra={"passed": bool(ok)})
        return 0 if ok else 2

    if stage == "run-probe":
        refuse_if_done(root, results, stage)
        require_stage(root, results, "build-probe")
        launches = []
        for kern in KERNELS:
            exe = root / f"build-probe-{kern}" / f"w87_probe_{kern}.exe"
            outdir = results / f"run-{kern}"
            outdir.mkdir(parents=True, exist_ok=True)
            e = run_launch(root, results, f"run-probe:{kern}",
                           [str(exe), "--config", args.probe_config, "--outdir", outdir.as_posix()],
                           cwd=outdir, tmp_root=tmp_root / f"run-{kern}",
                           save_stdout=outdir / "stdout.txt")
            launches.append(e)
            payload = ""
            out_file = outdir / "stdout.txt"
            if out_file.is_file():
                payload = out_file.read_text(encoding="utf-8").split("\nSTDERR\n", 1)[0].strip()
            try:
                json.loads(payload)
                parse_ok = True
            except Exception:
                parse_ok = False
            (results / f"probe-{kern}.json").write_text(payload + "\n", encoding="utf-8", newline="\n")
            launches[-1]["jsonParseOk"] = parse_ok
        ok = all(x["rc"] == 0 and x.get("jsonParseOk") for x in launches)
        append_stage(root, results, stage, launches, extra={"passed": bool(ok)})
        return 0 if ok else 2

    if stage == "run-timing":
        refuse_if_done(root, results, stage)
        require_stage(root, results, "build-probe")
        launches = []
        for kern in KERNELS:
            exe = root / f"build-probe-{kern}" / f"w87_probe_{kern}.exe"
            outdir = results / f"timing-{kern}"
            outdir.mkdir(parents=True, exist_ok=True)
            e = run_launch(root, results, f"run-timing:{kern}",
                           [str(exe), "--config", args.probe_config, "--timing-only",
                            "--outdir", outdir.as_posix()],
                           cwd=outdir, tmp_root=tmp_root / f"timing-{kern}",
                           save_stdout=outdir / "stdout.txt")
            launches.append(e)
            payload = ""
            out_file = outdir / "stdout.txt"
            if out_file.is_file():
                payload = out_file.read_text(encoding="utf-8").split("\nSTDERR\n", 1)[0].strip()
            try:
                json.loads(payload)
                parse_ok = True
            except Exception:
                parse_ok = False
            (results / f"timing-{kern}.json").write_text(payload + "\n", encoding="utf-8", newline="\n")
            launches[-1]["jsonParseOk"] = parse_ok
        ok = all(x["rc"] == 0 and x.get("jsonParseOk") for x in launches)
        append_stage(root, results, stage, launches, extra={"passed": bool(ok)})
        return 0 if ok else 2

    if stage == "external":
        refuse_if_done(root, results, stage)
        require_stage(root, results, "run-probe")
        require_stage(root, results, "run-timing")
        t0 = time.time()
        rc, summary = external_stage(root, results, args.probe_config)
        el = round(time.time() - t0, 3)
        if summary is None:
            append_stage(root, results, stage,
                         [{"label": "external-inprocess", "argv": ["inprocess"], "rc": rc, "seconds": el}],
                         extra={"passed": False})
            return 2
        append_stage(root, results, stage,
                     [{"label": "external-inprocess", "argv": ["inprocess"], "rc": rc, "seconds": el}],
                     extra={"passed": bool(summary["verdictSanity"] == "PASS"),
                            "verdictKernel": summary["verdictKernel"],
                            "verdictDiagnostic": summary["verdictDiagnostic"],
                            "summarySha256": sha256_file(results / "summary.json")})
        print(f"[external] verdict={summary['verdictKernel']} sanity={summary['sanityPassed']}/{summary['sanityTotal']} "
              f"diagnostic={summary['diagnosticPassed']}/{summary['diagnosticTotal']} seconds={el}")
        return 0 if rc == 0 else 2

    if stage == "finalize":
        refuse_if_done(root, results, stage)
        require_stage(root, results, "external")
        sp = results / "summary.json"
        if not sp.is_file():
            print("ABORT summary.json missing")
            return 2
        summary = json.loads(sp.read_text(encoding="utf-8"))
        all_launches = []
        for rec in read_stages(root, results):
            all_launches.extend(rec.get("launches", []))
        summary["launchTiming"] = {
            "launchCount": len(all_launches),
            "totalSeconds": round(sum(e["seconds"] for e in all_launches), 3),
            "slowestLaunch": max(all_launches, key=lambda e: e["seconds"]) if all_launches else None}
        sp.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n",
                      encoding="utf-8", newline="\n")
        entries = []
        for path in sorted(results.rglob("*")):
            if path.is_file() and path.name != "SHA256SUMS":
                entries.append((path.relative_to(results).as_posix(), sha256_file(path)))
        sums = "".join(f"{h}  {rel}\n" for rel, h in entries)
        (results / "SHA256SUMS").write_bytes(sums.encode("utf-8"))
        verified = sum(1 for rel, h in entries if sha256_file(results / rel) == h)
        detail = {"passed": bool(summary.get("verdictSanity") == "PASS"),
                  "verdictKernel": summary.get("verdictKernel"),
                  "verdictDiagnostic": summary.get("verdictDiagnostic"),
                  "verdictW72AbsoluteBil": summary.get("verdictW72AbsoluteBil"),
                  "verdictW72AbsoluteRenorm": summary.get("verdictW72AbsoluteRenorm"),
                  "summarySha256": sha256_file(sp),
                  "sha256sumsEntries": len(entries), "sha256sumsVerified": verified}
        append_stage(root, results, stage, [], extra=detail)
        print(f"[finalize] verdict={detail['verdictKernel']} diagnostic={detail['verdictDiagnostic']} "
              f"w72bil={detail['verdictW72AbsoluteBil']} w72renorm={detail['verdictW72AbsoluteRenorm']}")
        return 0

    print(f"ABORT unknown stage {stage}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
