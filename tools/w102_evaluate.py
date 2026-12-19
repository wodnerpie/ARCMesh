#!/usr/bin/env python3
"""W102 evaluator (evaluation only).

Modes:
  --dev-controls   miniature analytic controls (selftests + five
                   fixtures, all four variants, target 8192 texels),
                   strict summary, exit 0 iff all preregistered
                   control gates pass. Run BEFORE freeze.
  --preflight-only verify FREEZE.json hashes/commands, zero launches.
  (main)           verify freeze, append stages, launch the sixteen
                   frozen probe runs (2 meshes x sphere/doublecone x
                   base/overlay/base_instr/overlay_instr on one fixed
                   geometry-only atlas, phase 211), recount every texel
                   CSV, compute the oracle/strict gate decomposition
                   (section A) and the instrumented seam/gutter
                   accounting (section B), strict-finalize with the
                   W88 module (by reference, unedited).
  --verify-only    fresh-process W88 manifest verification.

Section A reuses the frozen W101 false-paint definition by reference
(tools/w101_evaluate.py, unedited). Nothing is deleted.
Results/freeze roots must be fresh W102 roots.
"""

import argparse
import json
import math
import os
import statistics
import struct
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))

from w88_verdict import (  # noqa: E402  (reused by reference, unedited)
    append_stage_record,
    finalize_results,
    refuse_if_finalized,
    sha256_file,
    verify_manifest,
)

import w101_evaluate as w101ev  # noqa: E402  (reused by reference, unedited)

import numpy as np  # noqa: E402

TOOLS = HERE
DOCS = REPO / "Docs" / "07_validation"

EXPECTED_PLYS = {
    "ordinary": (
        "D:/ARCMesh/W66-diag-20261212/dev-eval1/results/arms/ordinary/whole512_cand.ply",
        "617cf2faeef7205d66ccbc033f09fb8605d59ead68fef705aa4b1d487cc2e22d",
    ),
    "thingap": (
        "D:/ARCMesh/W66-diag-20261212/dev-eval1/results/arms/thingap/whole512_cand.ply",
        "abdf296e3ecc63724f3eadb90f04e4d70bb3ac6e15fccc1448b75937d96d22b4",
    ),
}

CODE_FILES = [
    TOOLS / "w102_make_fixtures.py",
    TOOLS / "w102_freeze.py",
    TOOLS / "w102_evaluate.py",
    TOOLS / "w102_test.py",
    TOOLS / "w102_integration" / "CMakeLists.txt",
    TOOLS / "w102_integration" / "w102_probe.cpp",
    TOOLS / "w102_integration" / "README.md",
    TOOLS / "w102_integration" / "instr_base" / "geometry" / "bake.cpp",
    TOOLS / "w102_integration" / "instr_overlay" / "geometry" / "bake.cpp",
    TOOLS / "w101_integration" / "overlay" / "geometry" / "bake.cpp",
    TOOLS / "w101_evaluate.py",
    TOOLS / "w88_verdict.py",
    TOOLS / "w99_make_fixtures.py",
    TOOLS / "w100_make_fixtures.py",
    TOOLS / "w101_make_fixtures.py",
    REPO / "src" / "geometry" / "bake.cpp",
    DOCS / "w102_preregistration.md",
]

MAIN_MESHES = ["ordinary", "thingap"]
MAIN_RIGS = ["sphere", "doublecone"]
VARIANTS = ["base", "overlay", "base_instr", "overlay_instr"]
INSTR_VARIANTS = {"base_instr", "overlay_instr"}

IMAGE_SIZE = 512
COVERAGE_FRACTION = 0.7
DISTANCE_FACTOR = 3.0
ATLAS_CAP = 2048
GUTTER = 4
ELEVATION_DEG = 40.0
AZIMUTH_PHASE_DEG = 211.0
TARGET_COVERED_TEXELS = 131072
MAIN_BRUTE_STRIDE = 6311
CONTROL_BRUTE_STRIDE = 1
CONTROL_TARGET_TEXELS = 8192
LAUNCH_TIMEOUT_S = 1200

STRICT_COLS = [
    "strict_active_level", "strict_zero_weight_taps", "strict_zero_weight_views",
    "strict_invalid_views", "strict_max_level",
    "strict_level_owntri_front", "strict_level_owntri_grazing",
    "strict_level_owntri_neg", "strict_level_owntri_unknowninc",
    "strict_level_owncomp_front", "strict_level_owncomp_grazing",
    "strict_level_owncomp_neg", "strict_level_owncomp_unknowninc",
    "strict_level_foreign_front", "strict_level_foreign_grazing",
    "strict_level_foreign_neg", "strict_level_foreign_unknowninc",
    "strict_level_none",
    "strict_expanded_active", "strict_expanded_owntri_front",
    "strict_expanded_owntri_grazing", "strict_expanded_owntri_neg",
    "strict_expanded_owntri_unknowninc", "strict_expanded_owncomp_front",
    "strict_expanded_owncomp_grazing", "strict_expanded_owncomp_neg",
    "strict_expanded_owncomp_unknowninc", "strict_expanded_foreign_front",
    "strict_expanded_foreign_grazing", "strict_expanded_foreign_neg",
    "strict_expanded_foreign_unknowninc", "strict_expanded_none",
]

CSV_HEADER = list(w101ev.CSV_HEADER) + STRICT_COLS
KEY_COLS = list(w101ev.KEY_COLS)
CENSUS_COLS = list(w101ev.CENSUS_COLS) + STRICT_COLS


def probe_command(probe_exe, ply, rig, views, brute_stride, out_json, texel_csv=None,
                  texture_dump=None, elevation_deg=ELEVATION_DEG,
                  azimuth_phase_deg=AZIMUTH_PHASE_DEG,
                  target_covered=TARGET_COVERED_TEXELS, direction=None):
    cmd = [
        str(probe_exe), "run",
        "--ply", str(ply),
        "--rig", rig,
        "--views", str(views),
        "--elevation-deg", repr(float(elevation_deg)),
        "--azimuth-phase-deg", repr(float(azimuth_phase_deg)),
        "--target-covered-texels", repr(float(target_covered)),
        "--image-size", str(IMAGE_SIZE),
        "--coverage-fraction", repr(COVERAGE_FRACTION),
        "--distance-factor", repr(DISTANCE_FACTOR),
        "--atlas-cap", str(ATLAS_CAP),
        "--gutter", str(GUTTER),
        "--brute-stride", str(brute_stride),
        "--out", str(out_json),
    ]
    if direction is not None:
        cmd += ["--dir", direction]
    if texel_csv is not None:
        cmd += ["--texel-csv", str(texel_csv)]
    if texture_dump is not None:
        cmd += ["--texture-dump", str(texture_dump)]
    return cmd


def build_main_commands(base_exe, overlay_exe, base_instr_exe, overlay_instr_exe, results_dir):
    """Frozen launch commands (single source used by freeze + evaluator)."""
    results_dir = Path(results_dir)
    exes = {"base": base_exe, "overlay": overlay_exe,
            "base_instr": base_instr_exe, "overlay_instr": overlay_instr_exe}
    planned = []
    for mesh in MAIN_MESHES:
        ply, _sha = EXPECTED_PLYS[mesh]
        for rig in MAIN_RIGS:
            for variant in VARIANTS:
                label = f"{mesh}-{rig}-{variant}"
                out_json = results_dir / mesh / f"{label}.json"
                texel_csv = results_dir / mesh / f"{label}.texels.csv"
                dump = results_dir / mesh / f"{label}.texture.bin"
                instrument = (results_dir / mesh / f"{label}.instrument.bin"
                              if variant in INSTR_VARIANTS else None)
                planned.append({
                    "label": label,
                    "mesh": mesh,
                    "rig": rig,
                    "variant": variant,
                    "command": probe_command(exes[variant], ply, rig, 24, MAIN_BRUTE_STRIDE,
                                             out_json, texel_csv, dump),
                    "out_json": str(out_json),
                    "texel_csv": str(texel_csv),
                    "texture_dump": str(dump),
                    "instrument_path": str(instrument) if instrument else None,
                })
    return planned


STAGE_SEQUENCE = (
    ["preflight"]
    + [f"run:{p['label']}" for p in build_main_commands("B", "O", "BI", "OI", "R")]
    + ["analyze", "finalize"]
)


# --------------------------------------------------------------------- helpers
def fnum(row, col):
    return float(row[col])


def inum(row, col):
    return int(float(row[col])) if "." in str(row[col]) else int(row[col])


def close(a, b, tol=1e-9):
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(a)), abs(float(b)))


def load_rows(path):
    import csv as _csv
    with open(path, newline="") as fh:
        reader = _csv.DictReader(fh)
        if reader.fieldnames != CSV_HEADER:
            raise ValueError(f"CSV header mismatch in {path}: {reader.fieldnames}")
        rows = list(reader)
    for r in rows:
        if r.get(None) is not None or any(v is None for v in r.values()):
            raise ValueError(f"CSV row field-count mismatch in {path}")
    return rows


def key_mismatches(rows_a, rows_b):
    if len(rows_a) != len(rows_b):
        return abs(len(rows_a) - len(rows_b)) + 1
    bad = 0
    for a, b in zip(rows_a, rows_b):
        for col in KEY_COLS:
            if col in ("area", "world_x", "world_y", "world_z"):
                if not close(a[col], b[col], 1e-9):
                    bad += 1
                    break
            elif a[col] != b[col]:
                bad += 1
                break
    return bad


def census_mismatches(rows_a, rows_b):
    if len(rows_a) != len(rows_b):
        return abs(len(rows_a) - len(rows_b)) + 1
    bad = 0
    string_cols = {"attribution", "rep_accepted"}
    for a, b in zip(rows_a, rows_b):
        for col in CENSUS_COLS:
            if col in string_cols:
                if a[col] != b[col]:
                    bad += 1
                    break
            elif not close(a[col], b[col], 1e-9):
                bad += 1
                break
    return bad


def read_texture_dump(path):
    raw = Path(path).read_bytes()
    magic = b"W102TEX1\n"
    if raw.startswith(b"W101TEX1\n"):
        magic = b"W101TEX1\n"
    if not raw.startswith(magic):
        raise ValueError(f"bad texture dump magic: {path}")
    width, height = np.frombuffer(raw[len(magic):len(magic) + 8], dtype="<u4")
    dtype = np.dtype([("rgb", "<f4", (3,)), ("valid", "u1"), ("gutter", "u1"),
                      ("src", "<i4"), ("n", "u1")])
    arr = np.frombuffer(raw[len(magic) + 8:], dtype=dtype)
    if arr.size != int(width) * int(height):
        raise ValueError(f"texture dump size mismatch: {path}")
    return int(width), int(height), arr


def parse_instrument(path):
    raw = Path(path).read_bytes()
    magic = b"W102INST1\n"
    if not raw.startswith(magic):
        raise ValueError(f"bad instrument magic: {path}")
    off = len(magic)
    chart_count, pair_count, fill_count, width, height = struct.unpack_from("<IQQII", raw, off)
    off += struct.calcsize("<IQQII")
    gains = list(struct.unpack_from(f"<{chart_count}d", raw, off)) if chart_count else []
    off += 8 * chart_count
    pairs = []
    pair_struct = struct.Struct("<IIQQ")
    for _ in range(pair_count):
        pairs.append(pair_struct.unpack_from(raw, off))
        off += pair_struct.size
    fill_struct = struct.Struct("<QIQII")
    fills = []
    duplicate_fills = 0
    seen = set()
    for _ in range(fill_count):
        texel, chart, source, source_chart, phase = fill_struct.unpack_from(raw, off)
        off += fill_struct.size
        fills.append((texel, chart, source, source_chart, phase))
        if texel in seen:
            duplicate_fills += 1
        seen.add(texel)
    if off != len(raw):
        raise ValueError(f"instrument size mismatch: {path}: consumed {off} of {len(raw)}")
    return {
        "chartCount": chart_count, "width": width, "height": height,
        "gains": gains, "pairs": pairs, "fills": fills,
        "duplicateFills": duplicate_fills,
    }


# ------------------------------------------------------------------ section A
def needed_count(covered):
    """Smallest valid count with valid*100 >= 99*covered."""
    return -(-99 * int(covered) // 100)


def gate_pass_count(valid, covered):
    return int(covered) > 0 and int(valid) * 100 >= 99 * int(covered)


def _strict_counts(row, prefix):
    def iv(suffix):
        return inum(row, f"strict_{prefix}_{suffix}")
    return {
        "active": iv("active") if prefix == "expanded" else inum(row, "strict_active_level"),
        "ownTriFront": iv("owntri_front"),
        "ownTriGrazing": iv("owntri_grazing"),
        "ownTriNeg": iv("owntri_neg"),
        "ownTriUnknownInc": iv("owntri_unknowninc"),
        "ownCompFront": iv("owncomp_front"),
        "ownCompGrazing": iv("owncomp_grazing"),
        "ownCompNeg": iv("owncomp_neg"),
        "ownCompUnknownInc": iv("owncomp_unknowninc"),
        "foreignFront": iv("foreign_front"),
        "foreignGrazing": iv("foreign_grazing"),
        "foreignNeg": iv("foreign_neg"),
        "foreignUnknownInc": iv("foreign_unknowninc"),
        "none": iv("none"),
    }


def strict_flags(row):
    """Derive section-A strict flags from one overlay CSV row (dict of strings)."""
    try:
        level = _strict_counts(row, "level")
        expanded = _strict_counts(row, "expanded")
        zero_taps = inum(row, "strict_zero_weight_taps")
        zero_views = inum(row, "strict_zero_weight_views")
        invalid_views = inum(row, "strict_invalid_views")
        max_level = inum(row, "strict_max_level")
    except Exception:
        return {"known": False, "levelKnown": False, "expandedKnown": False}
    if level["active"] < 0 or expanded["active"] < 0:
        return {"known": False, "levelKnown": False, "expandedKnown": False}

    def unknown_inc(c):
        return (c["ownTriUnknownInc"] + c["ownCompUnknownInc"] + c["foreignUnknownInc"])

    def any_of(c, *keys):
        return any(c[k] > 0 for k in keys)

    level_known = level["active"] > 0 and unknown_inc(level) == 0 and invalid_views == 0
    expanded_known = (expanded["active"] > 0 and unknown_inc(expanded) == 0
                      and invalid_views == 0)
    return {
        "known": True,
        "levelKnown": level_known,
        "expandedKnown": expanded_known,
        "unknownSupport": not (level_known and expanded_known),
        "zeroWeightTaps": zero_taps,
        "zeroWeightViews": zero_views,
        "invalidViews": invalid_views,
        "maxLevel": max_level,
        "level": level,
        "expanded": expanded,
        "strictLevelTri": bool(level["active"] > 0 and level["ownTriFront"] == level["active"]),
        "strictLevelComp": bool(level["active"] > 0
                                and level["ownTriFront"] + level["ownCompFront"] == level["active"]),
        "strictExpandedTri": bool(expanded["active"] > 0
                                  and expanded["ownTriFront"] == expanded["active"]),
        "strictExpandedComp": bool(expanded["active"] > 0
                                   and expanded["ownTriFront"] + expanded["ownCompFront"]
                                   == expanded["active"]),
        "anyForeignLevel": any_of(level, "foreignFront", "foreignGrazing", "foreignNeg",
                                  "foreignUnknownInc"),
        "anyNoneLevel": level["none"] > 0,
        "anyOwnCompLevel": any_of(level, "ownCompFront", "ownCompGrazing", "ownCompNeg",
                                  "ownCompUnknownInc"),
        "anyNegLevel": any_of(level, "ownTriNeg", "ownCompNeg", "foreignNeg"),
        "anyGrazingLevel": any_of(level, "ownTriGrazing", "ownCompGrazing", "foreignGrazing"),
        "anyUnknownIncLevel": unknown_inc(level) > 0,
        "anyForeignExpanded": any_of(expanded, "foreignFront", "foreignGrazing", "foreignNeg",
                                     "foreignUnknownInc"),
        "anyNoneExpanded": expanded["none"] > 0,
        "anyOwnCompExpanded": any_of(expanded, "ownCompFront", "ownCompGrazing", "ownCompNeg",
                                     "ownCompUnknownInc"),
        "anyNegExpanded": any_of(expanded, "ownTriNeg", "ownCompNeg", "foreignNeg"),
        "anyGrazingExpanded": any_of(expanded, "ownTriGrazing", "ownCompGrazing",
                                     "foreignGrazing"),
        "anyUnknownIncExpanded": unknown_inc(expanded) > 0,
    }


def decide_label(integrity_ok, strict_flip, strict_false_total, oracle_flip):
    if not integrity_ok:
        return "W102_INCONCLUSIVE_INTEGRITY_OR_PARITY"
    if strict_flip and strict_false_total == 0:
        return "W102_NARROW_STRICT_GUARD_MERITS_TESTING"
    if oracle_flip:
        return "W102_ORACLE_ONLY_NO_BAKER_SIDE_GUARD"
    return "W102_NO_RESCUE_PARK_NORMAL_FALLBACK"


# ------------------------------------------------------------------ section B
def _ultimate_source(texel, fills, valid_set, memo):
    """Follow filled-source chain to its covered texel; None if broken/cyclic."""
    if texel in memo:
        return memo[texel]
    path = []
    cur = texel
    seen = set()
    result = None
    while True:
        if cur in memo:
            result = memo[cur]
            break
        if cur in seen:
            result = None
            break
        seen.add(cur)
        path.append(cur)
        rec = fills.get(cur)
        if rec is None:
            result = cur if cur in valid_set else None
            break
        cur = rec[1]
    for node in path:
        memo[node] = result
    return result


def classify_gutter_partition(base_fills, ov_fills, base_rgb, ov_rgb,
                              base_valid_set, ov_valid_set, changed_atlas_set):
    """Partition overlay gutter texels (preregistration section B).

    base_fills/ov_fills: dict texel -> (ownerChart, sourceTexel, sourceChart, phase).
    rgb arrays indexable by texel with 3 channels (numpy rows or tuples).
    Returns (counts dict, categories dict texel->label, m2 mismatch counts).
    """
    def rgb_eq(rgb, a, b):
        if a is None or b is None:
            return False
        try:
            return list(rgb[a]) == list(rgb[b])
        except Exception:
            return False

    def m2_mismatches(fills, rgb):
        bad = 0
        for texel, rec in fills.items():
            if not rgb_eq(rgb, texel, rec[1]):
                bad += 1
        return bad

    m2 = {"base": m2_mismatches(base_fills, base_rgb),
          "overlay": m2_mismatches(ov_fills, ov_rgb)}
    base_gutter = set(base_fills)
    ov_gutter = set(ov_fills)
    both = base_gutter & ov_gutter
    lost = base_gutter - ov_gutter
    memo_b, memo_o = {}, {}
    counts = Counter()
    categories = {}
    for texel in sorted(ov_gutter):
        rec_o = ov_fills[texel]
        owner_o, src_o, srcchart_o, _phase_o = rec_o
        cat = None
        internal_bad = srcchart_o != owner_o
        colour_bad_o = not rgb_eq(ov_rgb, texel, src_o)
        ult_o = _ultimate_source(texel, ov_fills, ov_valid_set, memo_o)
        if internal_bad or colour_bad_o or ult_o is None:
            cat = "ambiguous"
        elif texel not in base_gutter:
            cat = "new_gutter"
            counts["new_from_changed" if ult_o in changed_atlas_set
                   else "new_from_original"] += 1
        else:
            rec_b = base_fills[texel]
            owner_b, src_b, srcchart_b, _phase_b = rec_b
            colour_bad_b = not rgb_eq(base_rgb, texel, src_b)
            if owner_b != owner_o or colour_bad_b:
                cat = "ambiguous"
            elif src_o == src_b and srcchart_o == srcchart_b:
                if list(ov_rgb[texel]) == list(base_rgb[texel]):
                    cat = "unchanged_same_source"
                else:
                    cat = "gain_only_same_source"
                    if src_o in base_valid_set and src_o in ov_valid_set:
                        counts["gain_only_covered_source_both"] += 1
                    else:
                        counts["gain_only_source_role_change"] += 1
            elif srcchart_o == srcchart_b:
                cat = "changed_source_within_chart"
                if list(ov_rgb[texel]) == list(base_rgb[texel]):
                    counts["within_chart_colour_same"] += 1
                else:
                    counts["within_chart_colour_diff"] += 1
            else:
                cat = "true_cross_chart_transfer"
        categories[texel] = cat
        counts[cat] += 1
    counts["lost_gutter"] = len(lost)
    counts["both_gutter"] = len(both)
    counts["base_gutter_total"] = len(base_gutter)
    counts["overlay_gutter_total"] = len(ov_gutter)
    partition = (counts["unchanged_same_source"] + counts["gain_only_same_source"]
                 + counts["changed_source_within_chart"] + counts["true_cross_chart_transfer"]
                 + counts["ambiguous"] + counts["new_gutter"])
    counts["partition_sum"] = partition
    counts["partition_ok"] = bool(partition == len(ov_gutter))
    base_accounting = len(both) + len(lost)
    counts["base_accounting_ok"] = bool(base_accounting == len(base_gutter))
    return dict(counts), categories, m2


def proxy_spill_set(base_arr, ov_arr, rects, changed_charts, width):
    """Frozen W101 spill proxy (for cross-tabulation only)."""
    b_gutter = (base_arr["gutter"] == 1) & (base_arr["valid"] == 0)
    o_gutter = (ov_arr["gutter"] == 1) & (ov_arr["valid"] == 0)
    new_gutter = o_gutter & ~b_gutter
    both_gutter = b_gutter & o_gutter
    colour_diff = np.any(base_arr["rgb"] != ov_arr["rgb"], axis=1)
    candidates = np.nonzero(new_gutter | (both_gutter & colour_diff))[0]
    if len(candidates) == 0 or not rects:
        return set(), set(int(c) for c in candidates)
    rect_arr = np.array(rects, dtype=np.int64)  # x0,y0,w,h
    spill = set()
    cand_set = set(int(c) for c in candidates)
    for start in range(0, len(candidates), 8192):
        chunk = candidates[start:start + 8192]
        xs = (chunk % width).astype(np.int64)
        ys = (chunk // width).astype(np.int64)
        x0 = rect_arr[:, 0][None, :]
        y0 = rect_arr[:, 1][None, :]
        x1 = x0 + rect_arr[:, 2][None, :] - 1
        y1 = y0 + rect_arr[:, 3][None, :] - 1
        dx = np.where(xs[:, None] < x0, x0 - xs[:, None],
                      np.where(xs[:, None] > x1, xs[:, None] - x1, 0))
        dy = np.where(ys[:, None] < y0, y0 - ys[:, None],
                      np.where(ys[:, None] > y1, ys[:, None] - y1, 0))
        dist = np.hypot(dx.astype(np.float64), dy.astype(np.float64))
        owner = np.argmin(dist, axis=1)  # ties -> lowest chart index
        for texel, own in zip(chunk.tolist(), owner.tolist()):
            if int(own) not in changed_charts:
                spill.add(int(texel))
    return spill, cand_set


# ------------------------------------------------------------------- analysis
def _atlas_fingerprint(js):
    a = js["atlas"]
    return (a["width"], a["height"], a["charts"], a["texelsPerUnit"],
            a["coverage"], a["maxDistortion"], a["flippedTriangles"])


def _texture_mismatch_count(arr_a, arr_b):
    if arr_a.shape != arr_b.shape:
        return -1
    diff = (np.any(arr_a["rgb"] != arr_b["rgb"], axis=1) | (arr_a["valid"] != arr_b["valid"])
            | (arr_a["gutter"] != arr_b["gutter"]) | (arr_a["src"] != arr_b["src"])
            | (arr_a["n"] != arr_b["n"]))
    return int(diff.sum())


def _csv_variant_mismatches(rows_a, rows_b):
    if len(rows_a) != len(rows_b):
        return abs(len(rows_a) - len(rows_b)) + 1
    bad = 0
    cols = ("valid_pre", "srcview_pre", "samplecount_pre", "valid_seam",
            "srcview_seam", "samplecount_seam")
    rgb_cols = ("r_pre", "g_pre", "b_pre", "r_seam", "g_seam", "b_seam")
    for a, b in zip(rows_a, rows_b):
        if any(a[c] != b[c] for c in cols):
            bad += 1
            continue
        if any(abs(float(a[c]) - float(b[c])) > 1e-7 for c in rgb_cols):
            bad += 1
    return bad


def analyze_pair(mesh, rig, loaded, instr):
    """loaded: variant -> (json, rows, width, arr). instr: variant -> parsed or None."""
    result = {"mesh": mesh, "rig": rig}
    base_json, base_rows, width, base_arr = loaded["base"]
    ov_json, ov_rows, _w, ov_arr = loaded["overlay"]
    result["covered"] = len(base_rows)
    result["atlas"] = {
        "width": base_json["atlas"]["width"], "height": base_json["atlas"]["height"],
        "charts": base_json["atlas"]["charts"],
        "texelsPerUnit": base_json["atlas"]["texelsPerUnit"],
    }
    result["atlas_equal_all"] = all(
        _atlas_fingerprint(loaded[v][0]) == _atlas_fingerprint(base_json) for v in VARIANTS)
    result["key_mismatches"] = {v: key_mismatches(base_rows, loaded[v][1])
                                for v in VARIANTS if v != "base"}
    result["census_mismatches"] = {v: census_mismatches(base_rows, loaded[v][1])
                                   for v in VARIANTS if v != "base"}
    result["replica_parity"] = {v: loaded[v][0]["replicaParity"]["mismatchTexels"]
                                for v in VARIANTS}
    result["brute_mismatches"] = {v: loaded[v][0]["bruteValidation"]["mismatches"]
                                  for v in VARIANTS}
    result["texture_parity_mismatches"] = {
        "base_instr_vs_base": _texture_mismatch_count(base_arr, loaded["base_instr"][3]),
        "overlay_instr_vs_overlay": _texture_mismatch_count(ov_arr, loaded["overlay_instr"][3]),
    }
    result["csv_parity_mismatches"] = {
        "base_instr_vs_base": _csv_variant_mismatches(base_rows, loaded["base_instr"][1]),
        "overlay_instr_vs_overlay": _csv_variant_mismatches(ov_rows, loaded["overlay_instr"][1]),
    }

    def valid_set(rows):
        return {i for i, r in enumerate(rows) if inum(r, "valid_pre") == 1}

    base_set = valid_set(base_rows)
    sets = {v: valid_set(loaded[v][1]) for v in VARIANTS}
    result["valid_counts"] = {v: len(sets[v]) for v in VARIANTS}
    changed = sorted(sets["overlay"] - base_set)
    changed_set = set(changed)
    lost = sorted(base_set - sets["overlay"])
    result["changed_pre"] = len(changed)
    result["lost_pre"] = len(lost)
    result["instr_sets_equal"] = bool(sets["base_instr"] == base_set
                                      and sets["overlay_instr"] == sets["overlay"])

    # Pre-seam original-valid changes (each variant vs base).
    result["pre_seam_original_changed"] = {}
    for v in VARIANTS:
        if v == "base":
            continue
        rows_v = loaded[v][1]
        bad = 0
        for i in base_set:
            a, b = base_rows[i], rows_v[i]
            if (any(abs(fnum(a, c) - fnum(b, c)) > 1e-7 for c in ("r_pre", "g_pre", "b_pre"))
                    or inum(a, "srcview_pre") != inum(b, "srcview_pre")
                    or inum(a, "samplecount_pre") != inum(b, "samplecount_pre")):
                bad += 1
        result["pre_seam_original_changed"][v] = bad

    # Seam validity per variant.
    seam_ok = {}
    for v in VARIANTS:
        rows_v = loaded[v][1]
        seam_set = {i for i, r in enumerate(rows_v) if inum(r, "valid_seam") == 1}
        seam_ok[v] = bool(seam_set == sets[v])
    result["seam_valid_equals_pre"] = seam_ok

    # Harm threshold + false paints on additions (frozen W101 definition).
    base_errors = [fnum(base_rows[i], "err_pre") for i in sorted(base_set)]
    threshold = w101ev.harm_threshold(base_errors)
    result["harm_threshold"] = threshold
    result["baseline_err_median"] = statistics.median(base_errors) if base_errors else 0.0
    result["baseline_err_p99"] = w101ev.percentile(base_errors, 0.99) if base_errors else 0.0

    reason_counts = Counter()
    false_set = set()
    strict_by_index = {}
    for i in changed:
        reasons = w101ev.false_paint_reasons(ov_rows[i], threshold)
        if reasons:
            false_set.add(i)
            reason_counts.update(reasons)
        strict_by_index[i] = strict_flags(ov_rows[i])
    result["false_paint_count"] = len(false_set)
    result["false_paint_reasons"] = dict(reason_counts)
    result["changed_err_mean"] = (
        sum(fnum(ov_rows[i], "err_pre") for i in changed) / len(changed)) if changed else 0.0
    result["changed_err_max"] = max((fnum(ov_rows[i], "err_pre") for i in changed),
                                    default=0.0)

    presence_keys = ["anyForeignLevel", "anyNoneLevel", "anyOwnCompLevel", "anyNegLevel",
                     "anyGrazingLevel", "anyUnknownIncLevel", "anyForeignExpanded",
                     "anyNoneExpanded", "anyOwnCompExpanded", "anyNegExpanded",
                     "anyGrazingExpanded", "anyUnknownIncExpanded"]
    presence = {k: 0 for k in presence_keys}
    presence["zeroWeightTapTexels"] = 0
    presence["zeroWeightViewTexels"] = 0
    presence["unknownSupport"] = 0
    presence["sentinelSupport"] = 0
    for i in changed:
        sf = strict_by_index[i]
        if not sf.get("known"):
            presence["sentinelSupport"] += 1
            presence["unknownSupport"] += 1
            continue
        for k in presence_keys:
            if sf.get(k):
                presence[k] += 1
        if sf["zeroWeightTaps"] > 0:
            presence["zeroWeightTapTexels"] += 1
        if sf["zeroWeightViews"] > 0:
            presence["zeroWeightViewTexels"] += 1
        if sf["unknownSupport"]:
            presence["unknownSupport"] += 1
    result["addition_presence"] = presence
    result["strict_max_level_over_additions"] = max(
        (strict_by_index[i].get("maxLevel", -1) for i in changed
         if strict_by_index[i].get("known")), default=-1)

    def subset_tri(sf_key):
        return {i for i in changed
                if strict_by_index[i].get(sf_key)}

    oracle_kept = {i for i in changed
                   if i not in false_set and strict_by_index[i].get("known")
                   and not strict_by_index[i].get("unknownSupport")}
    subsets = {
        "all": set(changed),
        "oracle": oracle_kept,
        "strictLevelTri": subset_tri("strictLevelTri"),
        "strictLevelComp": subset_tri("strictLevelComp"),
        "strictExpandedTri": subset_tri("strictExpandedTri"),
        "strictExpandedComp": subset_tri("strictExpandedComp"),
    }
    result["subset_kept_counts"] = {k: len(v) for k, v in subsets.items()}
    result["subset_false_counts"] = {
        k: sum(1 for i in v if i in false_set) for k, v in subsets.items()}
    result["oracle_dropped_unknown_only"] = sum(
        1 for i in changed if i not in false_set and i not in oracle_kept)

    # Gate decomposition (GLOBAL99 / COMP99), integer-exact count rule.
    areas = [fnum(r, "area") for r in base_rows]
    area_total = sum(areas)
    base_area_valid = sum(areas[i] for i in base_set)
    comp_covered = Counter()
    comp_area = {}
    comp_base = Counter()
    comp_changed = Counter()
    for i, r in enumerate(base_rows):
        cid = inum(r, "component_id")
        comp_covered[cid] += 1
        comp_area[cid] = comp_area.get(cid, 0.0) + areas[i]
        if i in base_set:
            comp_base[cid] += 1
        if i in changed_set:
            comp_changed[cid] += 1
    eligible = sorted(cid for cid, n in comp_covered.items() if n >= 16)
    subset_comp_counts = {}
    for name, subset in subsets.items():
        c = Counter()
        for i in subset:
            c[inum(base_rows[i], "component_id")] += 1
        subset_comp_counts[name] = c

    def global_stats(subset):
        valid_n = len(base_set) + len(subset)
        valid_area = base_area_valid + sum(areas[i] for i in subset)
        return {
            "valid_count": valid_n,
            "count_fraction": valid_n / len(base_rows) if base_rows else 0.0,
            "count_pass": gate_pass_count(valid_n, len(base_rows)),
            "area_pass": bool(area_total > 0 and valid_area / area_total >= 0.99),
        }

    result["global"] = {"baseline": global_stats(set())}
    for name, subset in subsets.items():
        result["global"][name] = global_stats(subset)

    comps = {}
    flips = {name: [] for name in subsets}
    flips_to_fail = {name: [] for name in subsets}
    impossible = 0
    oracle_insufficient_possible = 0
    for cid in eligible:
        cov = comp_covered[cid]
        need = needed_count(cov)
        base_n = comp_base[cid]
        all_n = base_n + comp_changed[cid]
        base_pass = gate_pass_count(base_n, cov)
        entry = {
            "covered": cov, "needed": need, "base_valid": base_n,
            "all_valid": all_n, "base_pass": base_pass,
            "impossible_under_additions": bool(all_n < need),
            "area_covered": comp_area[cid],
        }
        if all_n < need:
            impossible += 1
        for name in subsets:
            kept = base_n + subset_comp_counts[name][cid]
            entry[f"{name}_valid"] = kept
            entry[f"{name}_pass"] = gate_pass_count(kept, cov)
            if not base_pass and entry[f"{name}_pass"]:
                flips[name].append(cid)
            if base_pass and not entry[f"{name}_pass"]:
                flips_to_fail[name].append(cid)
        if (not entry["impossible_under_additions"] and not base_pass
                and not entry["oracle_pass"]):
            oracle_insufficient_possible += 1
        comps[str(cid)] = entry
    result["components"] = comps
    result["eligible_components"] = len(eligible)
    result["comp_base_pass"] = sum(1 for c in comps.values() if c["base_pass"])
    result["gate_flips_to_pass"] = flips
    result["gate_flips_to_fail"] = flips_to_fail
    result["decomposition"] = {
        "eligible": len(eligible),
        "impossible_under_additions": impossible,
        "possible_under_additions": len(eligible) - impossible,
        "possible_but_oracle_insufficient": oracle_insufficient_possible,
        "baseline_failing": sum(1 for c in comps.values() if not c["base_pass"]),
    }
    result["census"] = dict(Counter(r["attribution"] for r in base_rows))
    result["changed_attr_counts"] = dict(
        Counter(base_rows[i]["attribution"] for i in changed))

    # ---------------------------------------------------------- section B
    result["seam"] = _analyze_seam(mesh, rig, loaded, instr, base_rows, base_set,
                                   changed, changed_set)
    result["strict_by_index"] = strict_by_index  # stripped before serialization

    # Integrity categories (I1-I5).
    cats = set()
    if (any(result["key_mismatches"].values()) or any(result["census_mismatches"].values())
            or not result["atlas_equal_all"]):
        cats.add("identity")
    if any(v for v in result["replica_parity"].values()) or \
            any(v for v in result["brute_mismatches"].values()):
        cats.add("parity")
    if lost or any(result["pre_seam_original_changed"].values()):
        cats.add("loss")
    if (any(v for v in result["texture_parity_mismatches"].values())
            or any(v for v in result["csv_parity_mismatches"].values())
            or not result["instr_sets_equal"]):
        cats.add("parity")
    if not all(seam_ok.values()):
        cats.add("identity")
    seam = result["seam"]
    if (seam["gain_apply_mismatches"]["base"] or seam["gain_apply_mismatches"]["overlay"]
            or seam["m2_mismatches"]["base"] or seam["m2_mismatches"]["overlay"]
            or seam["fill_set_mismatches"]["base"] or seam["fill_set_mismatches"]["overlay"]
            or not seam["gutter_partition"]["partition_ok"]
            or not seam["gutter_partition"]["base_accounting_ok"]
            or seam["gutter_partition"].get("ambiguous", 0)
            or seam["gutter_partition"].get("true_cross_chart_transfer", 0)
            or seam["gutter_partition"].get("lost_gutter", 0)
            or seam["instr_dims_mismatch"]):
        cats.add("mass")
    result["integrity_categories"] = sorted(cats)
    return result


def _analyze_seam(mesh, rig, loaded, instr, base_rows, base_set, changed, changed_set):
    base_json, _br, width, base_arr = loaded["base"]
    _oj, _orows, _w, ov_arr = loaded["overlay"]
    b_instr = instr["base_instr"]
    o_instr = instr["overlay_instr"]
    charts_n = base_json["atlas"]["charts"]
    height = base_json["atlas"]["height"]
    dims_mismatch = bool(
        b_instr["width"] != width or b_instr["height"] != height
        or o_instr["width"] != width or o_instr["height"] != height
        or len(b_instr["gains"]) != charts_n or len(o_instr["gains"]) != charts_n)

    def fills_dict(parsed):
        return {t: (chart, src, srcchart, phase)
                for (t, chart, src, srcchart, phase) in parsed["fills"]}

    b_fills = fills_dict(b_instr)
    o_fills = fills_dict(o_instr)

    def gutter_set(arr):
        return set(int(x) for x in np.nonzero((arr["gutter"] == 1) & (arr["valid"] == 0))[0])

    def valid_atlas_set(arr):
        return set(int(x) for x in np.nonzero(arr["valid"] == 1)[0])

    b_gutter_dump = gutter_set(loaded["base_instr"][3])
    o_gutter_dump = gutter_set(loaded["overlay_instr"][3])
    fill_set_mismatches = {
        "base": len(set(b_fills) ^ b_gutter_dump),
        "overlay": len(set(o_fills) ^ o_gutter_dump),
    }

    # M1: seam colour == pre * gain[chart] for covered texels (instr CSVs).
    def gain_apply(rows, gains):
        mismatches = 0
        max_diff = 0.0
        out_of_range = 0
        for r in rows:
            chart = inum(r, "chart")
            if chart < 0 or chart >= len(gains):
                out_of_range += 1
                continue
            gain = gains[chart]
            for pre_c, seam_c in (("r_pre", "r_seam"), ("g_pre", "g_seam"), ("b_pre", "b_seam")):
                expected = fnum(r, pre_c) * gain
                diff = abs(fnum(r, seam_c) - expected)
                if diff > max_diff:
                    max_diff = diff
                if diff > 1e-5:
                    mismatches += 1
                    break
        return mismatches, max_diff, out_of_range

    ga_b = gain_apply(loaded["base_instr"][1], b_instr["gains"])
    ga_o = gain_apply(loaded["overlay_instr"][1], o_instr["gains"])

    # Covered original-valid gain-only verification (instrumented seam dumps).
    b_instr_arr = loaded["base_instr"][3]
    o_instr_arr = loaded["overlay_instr"][3]
    covered_gain_only = 0
    covered_unexplained = 0
    seam_colour_changed_covered = 0
    for i in sorted(base_set):
        r = base_rows[i]
        idx = inum(r, "x") + inum(r, "y") * width
        chart = inum(r, "chart")
        if not np.array_equal(b_instr_arr["rgb"][idx], o_instr_arr["rgb"][idx]):
            seam_colour_changed_covered += 1
            explained = True
            if 0 <= chart < charts_n:
                for ch, pre_c in enumerate(("r_pre", "g_pre", "b_pre")):
                    pre = fnum(r, pre_c)
                    if abs(float(o_instr_arr["rgb"][idx][ch]) - pre * o_instr["gains"][chart]) > 1e-5:
                        explained = False
                    if abs(float(b_instr_arr["rgb"][idx][ch]) - pre * b_instr["gains"][chart]) > 1e-5:
                        explained = False
            else:
                explained = False
            if explained:
                covered_gain_only += 1
            else:
                covered_unexplained += 1

    changed_atlas = {inum(base_rows[i], "x") + inum(base_rows[i], "y") * width
                     for i in changed}
    changed_charts = {inum(base_rows[i], "chart") for i in changed}
    counts, categories, m2 = classify_gutter_partition(
        b_fills, o_fills, b_instr_arr["rgb"], o_instr_arr["rgb"],
        valid_atlas_set(b_instr_arr), valid_atlas_set(o_instr_arr), changed_atlas)

    # W101 proxy cross-tabulation.
    rects = [tuple(c["rect"]) for c in base_json["atlas"]["chartRects"]]
    spill, proxy_candidates = proxy_spill_set(base_arr, ov_arr, rects,
                                              changed_charts, width)
    crosstab = Counter()
    for texel in proxy_candidates:
        cat = categories.get(texel, "not_overlay_gutter")
        crosstab[(cat, texel in spill)] += 1
    proxy_xtab = {f"{cat}|spill={sp}": n for (cat, sp), n in sorted(crosstab.items())}

    # Gains and pairs.
    gains_b, gains_o = b_instr["gains"], o_instr["gains"]
    gain_changed = [c for c in range(min(len(gains_b), len(gains_o)))
                    if gains_b[c] != gains_o[c]]
    pairs_b = set(b_instr["pairs"])
    pairs_o = set(o_instr["pairs"])
    pairs_involving = sum(1 for (_ca, _cb, ta, tb) in pairs_o
                          if ta in changed_atlas or tb in changed_atlas)

    def weighted_mean_log_gains(pairs, gains):
        parent = list(range(len(gains)))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        weight = [0.0] * len(gains)
        for (ca, cb, _ta, _tb) in pairs:
            if ca < len(gains) and cb < len(gains) and ca != cb:
                weight[ca] += 1.0
                weight[cb] += 1.0
                ra, rb = find(ca), find(cb)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
        comps = {}
        for c in range(len(gains)):
            if weight[c] > 0:
                comps.setdefault(find(c), []).append(c)
        worst = 0.0
        for members in comps.values():
            if len(members) < 2:
                continue
            wsum = sum(weight[c] for c in members)
            if wsum > 0:
                mean = sum(weight[c] * math.log(gains[c]) for c in members) / wsum
                worst = max(worst, abs(mean))
        return {"components": len(comps), "max_abs_weighted_mean_log_gain": worst}

    return {
        "instr_dims_mismatch": dims_mismatch,
        "gain_apply_mismatches": {"base": ga_b[0], "overlay": ga_o[0]},
        "gain_apply_max_diff": {"base": ga_b[1], "overlay": ga_o[1]},
        "gain_apply_out_of_range": {"base": ga_b[2], "overlay": ga_o[2]},
        "m2_mismatches": m2,
        "fill_set_mismatches": fill_set_mismatches,
        "duplicate_fills": {"base": b_instr["duplicateFills"],
                            "overlay": o_instr["duplicateFills"]},
        "covered_seam_colour_changed": seam_colour_changed_covered,
        "covered_gain_only": covered_gain_only,
        "covered_seam_unexplained": covered_unexplained,
        "gutter_partition": counts,
        "proxy_spill_count": len(spill),
        "proxy_candidate_count": len(proxy_candidates),
        "proxy_crosstab": proxy_xtab,
        "gains": {
            "charts": charts_n,
            "changed_charts": gain_changed,
            "changed_count": len(gain_changed),
            "changed_and_touched": sum(1 for c in gain_changed if c in changed_charts),
            "changed_untouched": sum(1 for c in gain_changed if c not in changed_charts),
            "touched_charts": sorted(changed_charts),
        },
        "pairs": {
            "base": len(pairs_b), "overlay": len(pairs_o),
            "only_overlay": len(pairs_o - pairs_b), "only_base": len(pairs_b - pairs_o),
            "overlay_involving_changed": pairs_involving,
        },
        "weighted_mean_log_gain": {
            "base": weighted_mean_log_gains(b_instr["pairs"], gains_b),
            "overlay": weighted_mean_log_gains(o_instr["pairs"], gains_o),
        },
    }


def strip_work_fields(analyses):
    for a in analyses.values():
        a.pop("strict_by_index", None)
    return analyses


# ------------------------------------------------------------------ launching
def load_json_strict(path):
    text = Path(path).read_text(encoding="utf-8")

    def bad_const(tok):
        raise ValueError(f"non-finite JSON constant {tok}")

    return json.loads(text, parse_constant=bad_const)


def run_launch(planned, exe_env, cwd):
    started = time.perf_counter()
    Path(planned["out_json"]).parent.mkdir(parents=True, exist_ok=True)
    env = dict(exe_env)
    if planned.get("instrument_path"):
        env["W102_INSTRUMENT_PATH"] = planned["instrument_path"]
    else:
        env.pop("W102_INSTRUMENT_PATH", None)
    proc = subprocess.run(planned["command"], cwd=str(cwd), env=env,
                          timeout=LAUNCH_TIMEOUT_S, capture_output=True, text=True)
    seconds = time.perf_counter() - started
    record = {
        "stage": f"run:{planned['label']}",
        "label": planned["label"],
        "mesh": planned["mesh"],
        "rig": planned["rig"],
        "variant": planned["variant"],
        "exitCode": proc.returncode,
        "seconds": round(seconds, 6),
        "command": planned["command"],
    }
    if planned.get("instrument_path"):
        record["instrumentPath"] = planned["instrument_path"]
    if proc.returncode == 0:
        for key, path in (("outJsonSha256", planned["out_json"]),
                          ("texelCsvSha256", planned["texel_csv"]),
                          ("textureDumpSha256", planned["texture_dump"])):
            if Path(path).is_file():
                record[key] = sha256_file(path)
        if planned.get("instrument_path") and Path(planned["instrument_path"]).is_file():
            record["instrumentSha256"] = sha256_file(planned["instrument_path"])
    else:
        record["stderrTail"] = (proc.stderr or "")[-2000:]
        record["stdoutTail"] = (proc.stdout or "")[-2000:]
    return record, seconds


def verify_freeze(freeze_path, exes):
    freeze = load_json_strict(freeze_path)
    errors = []
    for rel, expected in freeze.get("files", {}).items():
        path = REPO / rel
        if not path.is_file():
            errors.append(f"missing code file {rel}")
        elif sha256_file(path) != expected:
            errors.append(f"hash mismatch {rel}")
    for name, (path, expected) in freeze.get("plys", {}).items():
        if not Path(path).is_file():
            errors.append(f"missing ply {name}")
        elif sha256_file(path) != expected:
            errors.append(f"ply hash mismatch {name}")
    for variant in VARIANTS:
        expected = freeze.get("executables", {}).get(variant)
        exe = exes.get(variant)
        if expected is None or exe is None:
            errors.append(f"freeze/exe missing executable {variant}")
        elif not Path(exe).is_file() or sha256_file(exe) != expected:
            errors.append(f"executable hash mismatch {variant}")
    actual = build_main_commands(exes["base"], exes["overlay"], exes["base_instr"],
                                 exes["overlay_instr"], freeze["resultsDir"])

    def norm_cmds(cmds):
        return [[str(tok).replace("\\", "/") for tok in cmd] for cmd in (cmds or [])]

    if norm_cmds(freeze.get("commands")) != norm_cmds([p["command"] for p in actual]):
        errors.append("frozen commands mismatch")
    frozen_instr = freeze.get("instrumentPaths")
    actual_instr = [p["instrument_path"] for p in actual]
    if frozen_instr != actual_instr:
        errors.append("frozen instrument paths mismatch")
    return errors, freeze


def check_results_fresh(results_dir):
    p = Path(results_dir)
    if p.exists() and any(p.rglob("*")):
        return [f"results dir not fresh: {results_dir}"]
    return []


def collect_variant(results_dir, mesh, rig, variant):
    label = f"{mesh}-{rig}-{variant}"
    base = Path(results_dir) / mesh
    js = load_json_strict(base / f"{label}.json")
    rows = load_rows(base / f"{label}.texels.csv")
    width, _h, arr = read_texture_dump(base / f"{label}.texture.bin")
    return js, rows, width, arr


def collect_instr(results_dir, mesh, rig, variant):
    label = f"{mesh}-{rig}-{variant}"
    return parse_instrument(Path(results_dir) / mesh / f"{label}.instrument.bin")


# ---------------------------------------------------------------- dev controls
CONTROL_SPECS = [
    ("front_plate", "single", 1, "0,0,1", CONTROL_TARGET_TEXELS),
    ("closed_sphere", "doublecone", 24, None, TARGET_COVERED_TEXELS),
    ("inverted_plate", "single", 1, "0,0,1", CONTROL_TARGET_TEXELS),
    ("occluded_inverted_plate", "single", 1, "0,0,1", CONTROL_TARGET_TEXELS),
    ("bent_sheet", "single", 1, "0,0,1", CONTROL_TARGET_TEXELS),
    ("close_surfaces", "single", 1, "0,0,1", CONTROL_TARGET_TEXELS),
]


def dev_expectations(label, analysis, rows_by_variant):
    failures = []
    if analysis["integrity_categories"]:
        failures.append(f"integrity {analysis['integrity_categories']}")
    if analysis["lost_pre"]:
        failures.append("lost texels")
    presence = analysis["addition_presence"]
    changed = analysis["changed_pre"]
    if label == "front_plate":
        frac = analysis["valid_counts"]["base"] / max(1, analysis["covered"])
        if frac < 0.98:
            failures.append("front base < 0.98")
        if changed != 0:
            failures.append("front additions != 0")
    elif label == "closed_sphere":
        if analysis["valid_counts"]["overlay"] < analysis["valid_counts"]["base"]:
            failures.append("closed overlay lost texels")
        if changed == 0:
            failures.append("closed additions == 0")
        if presence["anyGrazingLevel"] == 0 and presence["anyNegLevel"] == 0:
            failures.append("closed no backside (grazing/neg) level tap among additions")
    elif label == "bent_sheet":
        if analysis["atlas"]["charts"] < 2:
            failures.append("bent atlas charts < 2")
        if changed == 0:
            failures.append("bent additions == 0")
        seam = analysis["seam"]
        # Spine boundary texels are baseline-valid (their interpolated
        # normals are dominated by the shared spine vertex normal), so
        # seam pairs already exist in the baseline; the control requires
        # pairs on both sides (exercising pair/gain recording) plus
        # detected same-source colour propagation at the gutter.
        if not (seam["pairs"]["base"] > 0 and seam["pairs"]["overlay"] > 0):
            failures.append("bent seam pairs missing on a side")
        if not (seam["covered_gain_only"] > 0
                or seam["gutter_partition"].get("gain_only_same_source", 0) > 0):
            failures.append("bent no same-source colour propagation detected")
    elif label == "inverted_plate":
        if analysis["valid_counts"]["base"] != 0:
            failures.append("inverted base != 0")
        frac = analysis["valid_counts"]["overlay"] / max(1, analysis["covered"])
        if frac < 0.99:
            failures.append("inverted overlay < 0.99")
        if presence["anyNoneLevel"] == 0:
            failures.append("inverted no none level tap among additions")
    elif label == "occluded_inverted_plate":
        for v in ("base", "overlay"):
            rows = rows_by_variant[v]
            comp1 = [r for r in rows if inum(r, "component_id") == 1]
            if comp1 and sum(inum(r, "valid_pre") for r in comp1) / len(comp1) <= 0.98:
                failures.append(f"occluded {v} occluder <= 0.98")
        rows_b, rows_o = rows_by_variant["base"], rows_by_variant["overlay"]
        comp1_changed = sum(1 for i, r in enumerate(rows_b)
                            if inum(r, "component_id") == 1
                            and inum(rows_o[i], "valid_pre") == 1
                            and inum(r, "valid_pre") == 0)
        if comp1_changed:
            failures.append("occluded occluder changed")
        if changed == 0:
            failures.append("occluded additions == 0")
        if presence["anyForeignLevel"] == 0:
            failures.append("occluded no foreign level tap among additions")
        comp0_invalid = sum(1 for r in rows_o
                            if inum(r, "component_id") == 0 and inum(r, "valid_pre") == 0)
        if comp0_invalid == 0:
            failures.append("occluded covered patch not still invalid")
    elif label == "close_surfaces":
        for v in ("base", "overlay"):
            rows = rows_by_variant[v]
            comp1 = [r for r in rows if inum(r, "component_id") == 1]
            if comp1 and sum(inum(r, "valid_pre") for r in comp1) / len(comp1) < 0.98:
                failures.append(f"close {v} front < 0.98")
        rows_b, rows_o = rows_by_variant["base"], rows_by_variant["overlay"]
        bad = 0
        for i, r in enumerate(rows_b):
            if (inum(r, "component_id") == 0 and inum(rows_o[i], "valid_pre") == 1
                    and inum(r, "valid_pre") == 0
                    and abs(fnum(r, "world_x")) <= 0.6 and abs(fnum(r, "world_y")) <= 0.6):
                bad += 1
        if bad:
            failures.append("close changed back texels under front footprint")
        if changed == 0:
            failures.append("close additions == 0")
        if analysis["subset_kept_counts"]["strictExpandedTri"] == 0:
            failures.append("close no strictExpandedTri addition")
    else:
        failures.append(f"unknown fixture {label}")
    return failures


def run_dev_controls(args, exes):
    fixtures_dir = Path(args.fixtures_dir)
    work_root = Path(args.work_root)
    manifest_path = fixtures_dir / "manifest.json"
    manifest = load_json_strict(manifest_path)
    env = dict(os.environ)
    tmp_dir = work_root / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    env["TMP"] = str(tmp_dir)
    env["TEMP"] = str(tmp_dir)
    (work_root / "dev").mkdir(parents=True, exist_ok=True)
    (work_root / "dev" / "instr").mkdir(parents=True, exist_ok=True)

    failures_all = []
    details = {}
    total_seconds = 0.0
    slowest = 0.0
    slowest_label = "none"
    for variant in VARIANTS:
        exe = Path(exes[variant])
        if not exe.is_file():
            raise SystemExit(f"probe exe missing: {exe}")
        started = time.perf_counter()
        proc = subprocess.run([str(exe), "selftest"], cwd=str(work_root), env=env,
                              timeout=300, capture_output=True, text=True)
        seconds = time.perf_counter() - started
        total_seconds += seconds
        if seconds > slowest:
            slowest, slowest_label = seconds, f"selftest-{variant}"
        ok = proc.returncode == 0 and "SELFTEST PASS" in proc.stdout
        details[f"selftest-{variant}"] = {"ok": ok, "seconds": seconds,
                                          "stdoutTail": proc.stdout[-2000:]}
        if not ok:
            failures_all.append(f"selftest {variant} failed: {proc.stdout[-500:]} {proc.stderr[-500:]}")

    for label, rig, views, direction, target in CONTROL_SPECS:
        if label not in manifest:
            failures_all.append(f"manifest missing fixture {label}")
            continue
        ply = fixtures_dir / manifest[label]["file"]
        loaded = {}
        instr = {}
        ok_all = True
        for variant in VARIANTS:
            tag = f"{label}-{rig}-{variant}"
            out_json = work_root / "dev" / f"{tag}.json"
            texel_csv = work_root / "dev" / f"{tag}.texels.csv"
            dump = work_root / "dev" / f"{tag}.texture.bin"
            cmd = probe_command(exes[variant], ply, rig, views, CONTROL_BRUTE_STRIDE,
                                out_json, texel_csv, dump,
                                target_covered=target, direction=direction)
            run_env = dict(env)
            if variant in INSTR_VARIANTS:
                inst_path = work_root / "dev" / "instr" / f"{tag}.instrument.bin"
                run_env["W102_INSTRUMENT_PATH"] = str(inst_path)
            else:
                run_env.pop("W102_INSTRUMENT_PATH", None)
            started = time.perf_counter()
            proc = subprocess.run(cmd, cwd=str(work_root), env=run_env,
                                  timeout=LAUNCH_TIMEOUT_S, capture_output=True, text=True)
            seconds = time.perf_counter() - started
            total_seconds += seconds
            if seconds > slowest:
                slowest, slowest_label = seconds, tag
            if proc.returncode != 0:
                failures_all.append(f"{tag} exit {proc.returncode}: {proc.stderr[-500:]}")
                ok_all = False
                continue
            js = load_json_strict(out_json)
            rows = load_rows(texel_csv)
            w, _h, arr = read_texture_dump(dump)
            loaded[variant] = (js, rows, w, arr)
            if variant in INSTR_VARIANTS:
                instr[variant] = parse_instrument(work_root / "dev" / "instr"
                                                  / f"{tag}.instrument.bin")
        if not ok_all or len(loaded) != 4:
            continue
        analysis = analyze_pair(label, rig, loaded, instr)
        strip_work_fields({f"{label}-{rig}": analysis})
        exp_failures = dev_expectations(
            label, analysis, {v: loaded[v][1] for v in VARIANTS})
        details[f"{label}-{rig}"] = {
            "analysis": analysis,
            "expectation_failures": exp_failures,
        }
        if exp_failures:
            failures_all.extend([f"{label}-{rig}: {f}" for f in exp_failures])

    summary = {
        "ok": not failures_all,
        "failures": failures_all,
        "totalSeconds": round(total_seconds, 6),
        "slowestSeconds": round(slowest, 6),
        "slowestLabel": slowest_label,
        "details": details,
    }
    out = Path(args.dev_summary)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise SystemExit(f"dev summary already exists: {out}")
    text = json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with open(out, "xb") as fh:
        fh.write(text.encode("utf-8"))
    print(f"dev controls {'PASS' if not failures_all else 'FAIL'} "
          f"failures={len(failures_all)} total={total_seconds:.3f}s slowest={slowest:.3f}s")
    for f in failures_all:
        print("FAIL", f)
    return 0 if not failures_all else 1


# ---------------------------------------------------------------------- main
def run_main(args, exes):
    results_dir = Path(args.results_dir)
    freeze_path = Path(args.freeze)
    work_root = Path(args.work_root)
    errors, freeze = verify_freeze(freeze_path, exes)
    errors += check_results_fresh(results_dir)
    refuse_if_finalized(results_dir)
    if errors:
        for e in errors:
            print("PREFLIGHT FAIL", e)
        return 2
    print("preflight PASS (zero launches before this point)")

    results_dir.mkdir(parents=True, exist_ok=True)
    work_root.mkdir(parents=True, exist_ok=True)
    tmp_dir = work_root / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["TMP"] = str(tmp_dir)
    env["TEMP"] = str(tmp_dir)

    planned = build_main_commands(exes["base"], exes["overlay"], exes["base_instr"],
                                  exes["overlay_instr"], results_dir)
    append_stage_record(results_dir, {
        "stage": "preflight",
        "freezeSha256": sha256_file(freeze_path),
        "launches": len(planned),
    }, expected_sequence=STAGE_SEQUENCE)

    launch_records = []
    total_seconds = 0.0
    slowest = ("none", 0.0)
    for item in planned:
        record, seconds = run_launch(item, env, work_root)
        total_seconds += seconds
        if seconds > slowest[1]:
            slowest = (item["label"], seconds)
        append_stage_record(results_dir, record, expected_sequence=STAGE_SEQUENCE)
        launch_records.append(record)
        print(f"run {item['label']} exit={record['exitCode']} {seconds:.3f}s")
        if record["exitCode"] != 0:
            print("LAUNCH FAILED; aborting without finalization")
            return 1

    analyses = {}
    for mesh in MAIN_MESHES:
        for rig in MAIN_RIGS:
            loaded = {v: collect_variant(results_dir, mesh, rig, v) for v in VARIANTS}
            instr = {v: collect_instr(results_dir, mesh, rig, v) for v in INSTR_VARIANTS}
            analyses[f"{mesh}-{rig}"] = analyze_pair(mesh, rig, loaded, instr)
    strip_work_fields(analyses)

    integrity_ok = all(not a["integrity_categories"] for a in analyses.values())
    strict_flip = any(bool(analyses[f"{m}-sphere"]["gate_flips_to_pass"]["strictExpandedTri"])
                      for m in MAIN_MESHES)
    strict_false_total = sum(a["subset_false_counts"]["strictExpandedTri"]
                             for a in analyses.values())
    oracle_flip = any(bool(analyses[f"{m}-sphere"]["gate_flips_to_pass"]["oracle"])
                      for m in MAIN_MESHES)
    label = decide_label(integrity_ok, strict_flip, strict_false_total, oracle_flip)
    summary = {
        "decision": label,
        "integrityOk": integrity_ok,
        "strictExpandedTriSphereFlip": strict_flip,
        "strictExpandedTriFalseTotal": strict_false_total,
        "oracleSphereFlip": oracle_flip,
        "launchSeconds": {r["label"]: r["seconds"] for r in launch_records},
        "launchTotalSeconds": round(total_seconds, 6),
        "launchSlowest": {"label": slowest[0], "seconds": slowest[1]},
        "pairs": analyses,
    }
    summary_path = results_dir / "summary.json"
    text = json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with open(summary_path, "xb") as fh:
        fh.write(text.encode("utf-8"))
    append_stage_record(results_dir, {
        "stage": "analyze",
        "summarySha256": sha256_file(summary_path),
        "decision": label,
    }, expected_sequence=STAGE_SEQUENCE)
    fin = finalize_results(results_dir, {
        "stage": "finalize",
        "decision": label,
    }, expected_stage_sequence=STAGE_SEQUENCE)
    print(f"decision {label}")
    print(f"finalized entries={fin['entries']} manifestSha256={fin['manifestSha256']}")
    return 0


def run_verify_only(args):
    result = verify_manifest(Path(args.results_dir))
    print(f"verify PASS entries={result['entries']} verified={result['verified']}")
    return 0


def parse_exes(args):
    return {
        "base": args.probe_base,
        "overlay": args.probe_overlay,
        "base_instr": args.probe_base_instr,
        "overlay_instr": args.probe_overlay_instr,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev-controls", action="store_true")
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--probe-base")
    ap.add_argument("--probe-overlay")
    ap.add_argument("--probe-base-instr")
    ap.add_argument("--probe-overlay-instr")
    ap.add_argument("--freeze")
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--work-root")
    ap.add_argument("--fixtures-dir")
    ap.add_argument("--dev-summary")
    args = ap.parse_args()

    if args.verify_only:
        return run_verify_only(args)
    exes = parse_exes(args)
    if not all(exes.values()):
        raise SystemExit("--probe-base/--probe-overlay/--probe-base-instr/"
                         "--probe-overlay-instr are required")
    if args.dev_controls:
        if not args.fixtures_dir or not args.dev_summary or not args.work_root:
            raise SystemExit("--dev-controls needs --fixtures-dir/--dev-summary/--work-root")
        return run_dev_controls(args, exes)
    if args.preflight_only:
        if not args.freeze:
            raise SystemExit("--preflight-only needs --freeze")
        errors, _freeze = verify_freeze(Path(args.freeze), exes)
        errors += check_results_fresh(Path(args.results_dir))
        refuse_if_finalized(Path(args.results_dir))
        if errors:
            for e in errors:
                print("PREFLIGHT FAIL", e)
            return 2
        print("preflight PASS (zero launches)")
        return 0
    if not args.freeze or not args.work_root:
        raise SystemExit("main run needs --freeze and --work-root")
    return run_main(args, exes)


if __name__ == "__main__":
    sys.exit(main())
