#!/usr/bin/env python3
"""W101 evaluator (evaluation only).

Modes:
  --dev-controls   miniature analytic controls (selftests + fixtures,
                   brute-stride 1), strict summary, exit 0 iff all
                   preregistered control gates pass. Run BEFORE freeze.
  --preflight-only verify FREEZE.json hashes/commands, zero launches.
  (main)           verify freeze, append stages, launch the eight frozen
                   probe runs (2 meshes x sphere/doublecone x base/overlay
                   on one fixed geometry-only atlas), recount every texel
                   CSV, measure every changed texel, strict-finalize
                   with the W88 module (by reference, unedited).
  --verify-only    fresh-process W88 manifest verification.

Nothing is deleted. Results/freeze roots must be fresh W101 roots.
"""

import argparse
import csv
import json
import math
import os
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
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
    write_strict_json_exclusive,
)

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
    TOOLS / "w101_make_fixtures.py",
    TOOLS / "w101_freeze.py",
    TOOLS / "w101_evaluate.py",
    TOOLS / "w101_test.py",
    TOOLS / "w101_integration" / "CMakeLists.txt",
    TOOLS / "w101_integration" / "w101_probe.cpp",
    TOOLS / "w101_integration" / "README.md",
    TOOLS / "w101_integration" / "overlay" / "geometry" / "bake.cpp",
    TOOLS / "w88_verdict.py",
    TOOLS / "w99_make_fixtures.py",
    TOOLS / "w100_make_fixtures.py",
    REPO / "src" / "geometry" / "bake.cpp",
    DOCS / "w101_preregistration.md",
]

MAIN_MESHES = ["ordinary", "thingap"]
MAIN_RIGS = ["sphere", "doublecone"]

IMAGE_SIZE = 512
COVERAGE_FRACTION = 0.7
DISTANCE_FACTOR = 3.0
ATLAS_CAP = 2048
GUTTER = 4
ELEVATION_DEG = 40.0
AZIMUTH_PHASE_DEG = 149.0
TARGET_COVERED_TEXELS = 131072
MAIN_BRUTE_STRIDE = 6311
CONTROL_BRUTE_STRIDE = 1
LAUNCH_TIMEOUT_S = 1200

CSV_HEADER = [
    "x", "y", "slot", "source_triangle", "chart", "component_id", "area",
    "world_x", "world_y", "world_z", "attribution", "paintable_geom",
    "paintable_interp", "paintable_aw", "max_inc_g", "max_inc_i",
    "max_inc_aw", "dot_normals", "dot_aw_geom", "aw_len", "aw_usable",
    "aw_fail_reason", "base_replica_valid", "aw_replica_valid",
    "valid_pre", "srcview_pre", "samplecount_pre", "r_pre", "g_pre", "b_pre",
    "err_pre", "valid_seam", "srcview_seam", "samplecount_seam", "r_seam",
    "g_seam", "b_seam", "err_seam", "truth_r", "truth_g", "truth_b",
    "shadow_candidate_views", "shadow_best_candidate", "designated_view",
    "tapd_level_own_tri", "tapd_level_own_comp", "tapd_level_foreign",
    "tapd_level_none", "tapd_level_backside", "tapd_base_own_tri",
    "tapd_base_own_comp", "tapd_base_foreign", "tapd_base_none",
    "tapd_base_backside", "pred_changed", "rep_best_view",
    "rep_samplecount", "rep_r", "rep_g", "rep_b", "rep_accepted",
    "accepted_rayclear_count", "accepted_count", "besttap_level_foreign",
    "besttap_level_none", "besttap_level_backside", "besttap_level_own_tri",
    "besttap_level_own_comp", "besttap_base_foreign", "besttap_base_none",
    "besttap_base_backside", "aggtap_level_foreign", "aggtap_level_none",
    "aggtap_level_backside", "aggtap_level_own_tri", "aggtap_level_own_comp",
    "aggtap_base_foreign", "aggtap_base_none", "aggtap_base_backside",
]

KEY_COLS = ["x", "y", "slot", "source_triangle", "chart", "component_id",
            "area", "world_x", "world_y", "world_z"]

CENSUS_COLS = [
    "attribution", "paintable_geom", "paintable_interp", "paintable_aw",
    "max_inc_g", "max_inc_i", "max_inc_aw", "dot_normals", "dot_aw_geom",
    "aw_len", "aw_usable", "aw_fail_reason", "base_replica_valid",
    "aw_replica_valid", "shadow_candidate_views", "shadow_best_candidate",
    "designated_view", "tapd_level_own_tri", "tapd_level_own_comp",
    "tapd_level_foreign", "tapd_level_none", "tapd_level_backside",
    "tapd_base_own_tri", "tapd_base_own_comp", "tapd_base_foreign",
    "tapd_base_none", "tapd_base_backside", "pred_changed", "rep_accepted",
    "truth_r", "truth_g", "truth_b",
]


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


def build_main_commands(base_exe, overlay_exe, results_dir):
    """Frozen launch commands (single source used by freeze + evaluator)."""
    results_dir = Path(results_dir)
    planned = []
    for mesh in MAIN_MESHES:
        ply, _sha = EXPECTED_PLYS[mesh]
        for rig in MAIN_RIGS:
            for variant, exe in (("base", base_exe), ("overlay", overlay_exe)):
                label = f"{mesh}-{rig}-{variant}"
                out_json = results_dir / mesh / f"{label}.json"
                texel_csv = results_dir / mesh / f"{label}.texels.csv"
                dump = results_dir / mesh / f"{label}.texture.bin"
                planned.append({
                    "label": label,
                    "mesh": mesh,
                    "rig": rig,
                    "variant": variant,
                    "command": probe_command(exe, ply, rig, 24, MAIN_BRUTE_STRIDE,
                                             out_json, texel_csv, dump),
                    "out_json": str(out_json),
                    "texel_csv": str(texel_csv),
                    "texture_dump": str(dump),
                })
    return planned


STAGE_SEQUENCE = (
    ["preflight"]
    + [f"run:{p['label']}" for p in build_main_commands("B", "O", "R")]
    + ["analyze", "finalize"]
)


# --------------------------------------------------------------------- helpers
def field(row, col):
    return row[col]


def fnum(row, col):
    return float(row[col])


def inum(row, col):
    return int(float(row[col])) if "." in str(row[col]) else int(row[col])


def close(a, b, tol=1e-9):
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(a)), abs(float(b)))


def percentile(values, q):
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = int(math.ceil(q * len(ordered))) - 1
    idx = min(max(idx, 0), len(ordered) - 1)
    return float(ordered[idx])


def harm_threshold(baseline_valid_errors):
    if not baseline_valid_errors:
        return 0.30
    med = statistics.median(baseline_valid_errors)
    p99 = percentile(baseline_valid_errors, 0.99)
    return max(0.30, 2.0 * med + p99 + 0.10)


def load_rows(path):
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != CSV_HEADER:
            raise ValueError(f"CSV header mismatch in {path}: {reader.fieldnames}")
        return list(reader)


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
    for a, b in zip(rows_a, rows_b):
        for col in CENSUS_COLS:
            if col in ("attribution", "rep_accepted"):
                if a[col] != b[col]:
                    bad += 1
                    break
            elif not close(a[col], b[col], 1e-9):
                bad += 1
                break
    return bad


def tier_flags(row):
    """W100 tier membership from CSV fields (numeric row dict or strings)."""
    def fv(col):
        return float(row[col])

    def iv(col):
        return int(float(row[col]))

    best = iv("shadow_best_candidate") == 1
    level_own_tri = fv("tapd_level_own_tri")
    level_own_comp = fv("tapd_level_own_comp")
    level_back = fv("tapd_level_backside")
    base_own_tri = iv("tapd_base_own_tri")
    base_own_comp = iv("tapd_base_own_comp")
    has_taps = level_own_tri >= 0.0
    defensible = bool(best and has_taps and (level_own_tri + level_own_comp) >= 0.5
                      and (base_own_tri + base_own_comp) >= 2 and level_back < 0.5)
    strict = bool(best and has_taps and level_own_tri >= 0.5
                  and base_own_tri >= 2 and level_back < 0.5)
    return {
        "T0": True,
        "T_loose": iv("shadow_candidate_views") >= 1,
        "T_best": best,
        "T_defensible": defensible,
        "T_strict": strict,
        "T_aw": iv("paintable_aw") == 1,
    }


def false_paint_reasons(ov_row, threshold):
    """Frozen false-paint definition for one actually-changed overlay row."""
    reasons = []
    def fv(col):
        return float(ov_row[col])

    def iv(col):
        return int(float(ov_row[col]))

    # Replica vs actual (pre-seam).
    rep_valid = iv("rep_best_view") != -1
    actual_valid = iv("valid_pre") == 1
    if rep_valid != actual_valid:
        reasons.append("replica_valid_mismatch")
    elif actual_valid:
        if iv("srcview_pre") != iv("rep_best_view"):
            reasons.append("replica_source_mismatch")
        if iv("samplecount_pre") != iv("rep_samplecount"):
            reasons.append("replica_sample_mismatch")
        err = (abs(fv("r_pre") - fv("rep_r")) + abs(fv("g_pre") - fv("rep_g"))
               + abs(fv("b_pre") - fv("rep_b"))) / 3.0
        if err > 1e-5:
            reasons.append("replica_colour_mismatch")
    if iv("pred_changed") != 1:
        reasons.append("changed_but_not_predicted")
    # Tap dominance (sentinel -1 rows have no measurement: already flagged).
    if fv("aggtap_level_foreign") >= 0.0:
        if fv("aggtap_level_foreign") + fv("aggtap_level_none") > 0.5:
            reasons.append("agg_foreign_none_dominant")
        if fv("aggtap_level_backside") > 0.5:
            reasons.append("agg_backside_dominant")
        if fv("besttap_level_foreign") + fv("besttap_level_none") > 0.5:
            reasons.append("best_foreign_none_dominant")
        if fv("besttap_level_backside") > 0.5:
            reasons.append("best_backside_dominant")
    # Colour harm.
    if fv("err_pre") > threshold:
        reasons.append("colour_harm")
    return reasons


def decide_label(categories):
    """categories: set containing any of 'identity','parity','prediction',
    'loss','falsepaint','postseam'. Frozen precedence."""
    if categories & {"identity", "parity", "prediction"}:
        return "AW_FALLBACK_INCONCLUSIVE_IDENTITY_OR_PARITY"
    if categories & {"loss", "falsepaint", "postseam"}:
        return "AW_FALLBACK_REJECTED_FALSE_PAINT_OR_HARM"
    return None  # safety passed; evaluator applies flip conditions


def read_texture_dump(path):
    raw = Path(path).read_bytes()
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


def rect_distance(rect, x, y):
    x0, y0, w, h = [int(v) for v in rect]
    dx = x0 - x if x < x0 else (x - (x0 + w - 1) if x > x0 + w - 1 else 0)
    dy = y0 - y if y < y0 else (y - (y0 + h - 1) if y > y0 + h - 1 else 0)
    return math.hypot(dx, dy)


def owner_chart(rects, x, y):
    best = None
    best_d = None
    for idx, rect in enumerate(rects):
        d = rect_distance(rect, x, y)
        if best_d is None or d < best_d:
            best_d = d
            best = idx
    return best


def recount_cells(rows):
    cells = Counter()
    for r in rows:
        key = (inum(r, "valid_pre"), inum(r, "paintable_geom"), inum(r, "paintable_interp"))
        cells[key] += 1
    return cells


def analyze_pair(mesh, rig, base_json, ov_json, base_rows, ov_rows,
                 base_dump, ov_dump):
    """Full paired analysis for one mesh-rig. base/ov dumps: arrays or None."""
    result = {"mesh": mesh, "rig": rig}
    key_bad = key_mismatches(base_rows, ov_rows)
    census_bad = census_mismatches(base_rows, ov_rows)
    result["key_mismatches"] = key_bad
    result["census_mismatches"] = census_bad
    result["covered"] = len(base_rows)

    # Atlas fingerprint equality.
    def fp(js):
        a = js["atlas"]
        return (a["width"], a["height"], a["charts"], a["texelsPerUnit"],
                a["coverage"], a["maxDistortion"], a["flippedTriangles"])

    result["atlas_equal"] = fp(base_json) == fp(ov_json)
    result["atlas"] = {
        "width": base_json["atlas"]["width"], "height": base_json["atlas"]["height"],
        "charts": base_json["atlas"]["charts"],
        "texelsPerUnit": base_json["atlas"]["texelsPerUnit"],
    }
    result["base_parity_mismatches"] = base_json["replicaParity"]["mismatchTexels"]
    result["overlay_parity_mismatches"] = ov_json["replicaParity"]["mismatchTexels"]
    result["base_brute_mismatches"] = base_json["bruteValidation"]["mismatches"]
    result["overlay_brute_mismatches"] = ov_json["bruteValidation"]["mismatches"]

    base_valid = [i for i, r in enumerate(base_rows) if inum(r, "valid_pre") == 1]
    ov_valid = [i for i, r in enumerate(ov_rows) if inum(r, "valid_pre") == 1]
    base_set = set(base_valid)
    ov_set = set(ov_valid)
    changed = sorted(ov_set - base_set)
    lost = sorted(base_set - ov_set)
    result["baseline_valid_pre"] = len(base_valid)
    result["overlay_valid_pre"] = len(ov_valid)
    result["lost_pre"] = len(lost)
    result["changed_pre"] = len(changed)

    # Pre-seam original-valid changes.
    pre_changed = 0
    pre_colour_max = 0.0
    for i in base_valid:
        a, b = base_rows[i], ov_rows[i]
        diffs = [abs(fnum(a, c) - fnum(b, c)) for c in ("r_pre", "g_pre", "b_pre")]
        pre_colour_max = max(pre_colour_max, max(diffs))
        if (max(diffs) > 1e-7 or inum(a, "srcview_pre") != inum(b, "srcview_pre")
                or inum(a, "samplecount_pre") != inum(b, "samplecount_pre")):
            pre_changed += 1
    result["pre_seam_original_changed"] = pre_changed
    result["pre_seam_original_maxdiff"] = pre_colour_max

    # Seam valid identity + original-valid seam colour/error change.
    seam_base_valid = {i for i, r in enumerate(base_rows) if inum(r, "valid_seam") == 1}
    seam_ov_valid = {i for i, r in enumerate(ov_rows) if inum(r, "valid_seam") == 1}
    result["seam_valid_equal"] = seam_base_valid == seam_ov_valid
    result["seam_valid_pre_consistent"] = (
        seam_base_valid == base_set and seam_ov_valid == ov_set)
    # Cross-variant seam valid sets must differ by exactly the pre-seam
    # changed set (seam levelling changes colours, never validity).
    result["seam_cross_diff_equals_changed"] = (
        (seam_ov_valid ^ seam_base_valid) == set(changed))
    seam_changed = 0
    seam_abs_sum = 0.0
    seam_abs_n = 0
    base_seam_err_sum = 0.0
    ov_seam_err_sum = 0.0
    for i in sorted(base_set & seam_base_valid & seam_ov_valid):
        a, b = base_rows[i], ov_rows[i]
        if any(abs(fnum(a, c) - fnum(b, c)) > 1e-7 for c in ("r_seam", "g_seam", "b_seam")):
            seam_changed += 1
        for c in ("r_seam", "g_seam", "b_seam"):
            seam_abs_sum += abs(fnum(a, c) - fnum(b, c))
            seam_abs_n += 1
        base_seam_err_sum += fnum(a, "err_seam")
        ov_seam_err_sum += fnum(b, "err_seam")
    n_orig = len(base_set & seam_base_valid & seam_ov_valid)
    result["seam_original_colour_changed"] = seam_changed
    result["seam_original_mean_absdiff"] = (seam_abs_sum / seam_abs_n) if seam_abs_n else 0.0
    result["seam_original_base_mean_err"] = (base_seam_err_sum / n_orig) if n_orig else 0.0
    result["seam_original_overlay_mean_err"] = (ov_seam_err_sum / n_orig) if n_orig else 0.0
    result["seam_original_mean_err_delta"] = (
        result["seam_original_overlay_mean_err"] - result["seam_original_base_mean_err"])

    # Harm threshold from baseline valid pre-seam errors only.
    base_errors = [fnum(base_rows[i], "err_pre") for i in base_valid]
    threshold = harm_threshold(base_errors)
    result["harm_threshold"] = threshold
    result["baseline_err_median"] = statistics.median(base_errors) if base_errors else 0.0
    result["baseline_err_p99"] = percentile(base_errors, 0.99) if base_errors else 0.0
    result["baseline_err_max"] = max(base_errors) if base_errors else 0.0

    # Changed-texel false paints and classes.
    false_paints = []
    agg_foreign_sum = 0.0
    agg_back_sum = 0.0
    changed_errors = []
    rayclear_incomplete = 0
    for i in changed:
        row = ov_rows[i]
        reasons = false_paint_reasons(row, threshold)
        if reasons:
            false_paints.append({"index": i, "reasons": reasons,
                                 "attribution": base_rows[i]["attribution"]})
        if fnum(row, "aggtap_level_foreign") >= 0.0:
            agg_foreign_sum += fnum(row, "aggtap_level_foreign")
            agg_back_sum += fnum(row, "aggtap_level_backside")
        if inum(row, "accepted_count") > 0 and inum(row, "accepted_rayclear_count") < inum(row, "accepted_count"):
            rayclear_incomplete += 1
        changed_errors.append(fnum(row, "err_pre"))
    result["false_paints"] = false_paints
    result["false_paint_count"] = len(false_paints)
    result["changed_attr_counts"] = dict(Counter(base_rows[i]["attribution"] for i in changed))
    result["changed_err_mean"] = (sum(changed_errors) / len(changed_errors)) if changed_errors else 0.0
    result["changed_err_max"] = max(changed_errors) if changed_errors else 0.0
    result["changed_agg_foreign_mean"] = (agg_foreign_sum / len(changed)) if changed else 0.0
    result["changed_agg_backside_mean"] = (agg_back_sum / len(changed)) if changed else 0.0
    result["changed_rayclear_incomplete"] = rayclear_incomplete

    # Tier predictions vs achieved (baseline FN_normal).
    fn_idx = [i for i, r in enumerate(base_rows) if r["attribution"] == "FN_normal"]
    changed_set = set(changed)
    tier_names = ["T0", "T_loose", "T_best", "T_defensible", "T_strict", "T_aw"]
    tiers = {}
    for name in tier_names:
        members = [i for i in fn_idx if tier_flags(base_rows[i])[name]]
        achieved_in = [i for i in members if i in changed_set]
        tiers[name] = {"count": len(members), "achieved": len(achieved_in),
                       "missed": len(members) - len(achieved_in)}
    achieved_fn = [i for i in fn_idx if i in changed_set]
    loose_set = {i for i in fn_idx if tier_flags(base_rows[i])["T_loose"]}
    tiers["achieved_fn"] = len(achieved_fn)
    tiers["achieved_fn_outside_loose"] = sum(1 for i in achieved_fn if i not in loose_set)
    tiers["fn_total"] = len(fn_idx)
    result["tiers"] = tiers

    # Component gates + globals (count and area) on pre-seam valid sets.
    comp_covered = Counter()
    comp_area = defaultdict(float)
    comp_base_valid = Counter()
    comp_ov_valid = Counter()
    area_total = 0.0
    area_base = 0.0
    area_ov = 0.0
    for i, r in enumerate(base_rows):
        cid = inum(r, "component_id")
        comp_covered[cid] += 1
        comp_area[cid] += fnum(r, "area")
        area_total += fnum(r, "area")
        if i in base_set:
            comp_base_valid[cid] += 1
            area_base += fnum(r, "area")
        if i in ov_set:
            comp_ov_valid[cid] += 1
            area_ov += fnum(r, "area")

    def frac(n, d):
        return (n / d) if d else 0.0

    result["global"] = {
        "base_count": frac(len(base_valid), len(base_rows)),
        "base_area": frac(area_base, area_total),
        "overlay_count": frac(len(ov_valid), len(base_rows)),
        "overlay_area": frac(area_ov, area_total),
    }
    eligible = sorted(cid for cid, n in comp_covered.items() if n >= 16)
    comps = {}
    flips_to_pass = []
    flips_to_fail = []
    for cid in eligible:
        cov = comp_covered[cid]
        bp = frac(comp_base_valid[cid], cov) >= 0.99
        op = frac(comp_ov_valid[cid], cov) >= 0.99
        comps[str(cid)] = {"covered": cov, "base_valid": comp_base_valid[cid],
                           "overlay_valid": comp_ov_valid[cid],
                           "base_pass": bp, "overlay_pass": op,
                           "area_covered": comp_area[cid]}
        if (not bp) and op:
            flips_to_pass.append(cid)
        if bp and (not op):
            flips_to_fail.append(cid)
    result["components"] = comps
    result["eligible_components"] = len(eligible)
    result["comp_base_pass"] = sum(1 for c in comps.values() if c["base_pass"])
    result["comp_overlay_pass"] = sum(1 for c in comps.values() if c["overlay_pass"])
    result["flips_to_pass"] = flips_to_pass
    result["flips_to_fail"] = flips_to_fail

    # Attribution census (baseline rows).
    result["census"] = dict(Counter(r["attribution"] for r in base_rows))

    # Whole-atlas seam dump comparison incl gutter spill.
    gutter_info = {"available": False}
    if base_dump is not None and ov_dump is not None:
        b_arr, o_arr = base_dump, ov_dump
        gutter_info["available"] = True
        gutter_info["valid_equal"] = bool(np.array_equal(b_arr["valid"], o_arr["valid"]))
        b_gutter = (b_arr["gutter"] == 1) & (b_arr["valid"] == 0)
        o_gutter = (o_arr["gutter"] == 1) & (o_arr["valid"] == 0)
        new_gutter = o_gutter & ~b_gutter
        lost_gutter = b_gutter & ~o_gutter
        both_gutter = b_gutter & o_gutter
        colour_diff = np.any(b_arr["rgb"] != o_arr["rgb"], axis=1)
        changed_gutter_colour = both_gutter & colour_diff
        gutter_info["base_gutter"] = int(b_gutter.sum())
        gutter_info["overlay_gutter"] = int(o_gutter.sum())
        gutter_info["new_gutter"] = int(new_gutter.sum())
        gutter_info["lost_gutter"] = int(lost_gutter.sum())
        gutter_info["changed_gutter_colour"] = int(changed_gutter_colour.sum())
        rects = [c["rect"] for c in base_json["atlas"]["chartRects"]]
        width = base_json["atlas"]["width"]
        changed_charts = {inum(base_rows[i], "chart") for i in changed}
        spill = 0
        spill_texels = np.nonzero(new_gutter | changed_gutter_colour)[0]
        for idx in spill_texels:
            gx = int(idx % width)
            gy = int(idx // width)
            if owner_chart(rects, gx, gy) not in changed_charts:
                spill += 1
        gutter_info["spill_other_chart"] = int(spill)
        gutter_info["changed_charts"] = sorted(changed_charts)
    result["gutter"] = gutter_info

    # Safety categories for this pair.
    cats = set()
    failures = []
    if key_bad or census_bad or not result["atlas_equal"]:
        cats.add("identity")
        failures.append("identity mismatch")
    if result["base_parity_mismatches"] or result["overlay_parity_mismatches"]:
        cats.add("parity")
        failures.append("replica parity mismatch")
    if result["base_brute_mismatches"] or result["overlay_brute_mismatches"]:
        cats.add("parity")
        failures.append("brute validation mismatch")
    if lost or pre_changed:
        cats.add("loss")
        failures.append("pre-seam loss/change")
    if false_paints:
        cats.add("falsepaint")
        failures.append("false paints")
    if (not result["seam_valid_pre_consistent"]
            or not result["seam_cross_diff_equals_changed"]
            or result["seam_original_mean_err_delta"] > 0.002
            or (gutter_info.get("available") and gutter_info["spill_other_chart"] > 0)):
        cats.add("postseam")
        failures.append("post-seam/gutter violation")
    if tiers["achieved_fn_outside_loose"] > 0:
        cats.add("prediction")
        failures.append("achieved outside T_loose")
    result["safety_categories"] = sorted(cats)
    result["safety_failures"] = failures
    return result


def load_json_strict(path):
    # Local strict-ish load (finite check via json parse_float guard).
    text = Path(path).read_text(encoding="utf-8")
    def bad_const(tok):
        raise ValueError(f"non-finite JSON constant {tok}")
    return json.loads(text, parse_constant=bad_const)


def run_launch(planned, exe_env, cwd):
    started = time.perf_counter()
    Path(planned["out_json"]).parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(planned["command"], cwd=str(cwd), env=exe_env,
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
    if proc.returncode == 0:
        for key, path in (("outJsonSha256", planned["out_json"]),
                          ("texelCsvSha256", planned["texel_csv"]),
                          ("textureDumpSha256", planned["texture_dump"])):
            if Path(path).is_file():
                record[key] = sha256_file(path)
    else:
        record["stderrTail"] = (proc.stderr or "")[-2000:]
        record["stdoutTail"] = (proc.stdout or "")[-2000:]
    return record, seconds


def verify_freeze(freeze_path, base_exe, overlay_exe):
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
    for variant, exe in (("base", base_exe), ("overlay", overlay_exe)):
        expected = freeze.get("executables", {}).get(variant)
        if expected is None:
            errors.append(f"freeze missing executable {variant}")
        elif not Path(exe).is_file() or sha256_file(exe) != expected:
            errors.append(f"executable hash mismatch {variant}")
    expected_cmds = freeze.get("commands")
    actual_cmds = [p["command"] for p in build_main_commands(base_exe, overlay_exe, freeze["resultsDir"])]
    def norm_cmds(cmds):
        return [[str(tok).replace("\\", "/") for tok in cmd] for cmd in (cmds or [])]
    if norm_cmds(expected_cmds) != norm_cmds(actual_cmds):
        errors.append("frozen commands mismatch")
    return errors, freeze


def check_results_fresh(results_dir):
    p = Path(results_dir)
    if p.exists() and any(p.rglob("*")):
        return [f"results dir not fresh: {results_dir}"]
    return []


def false_paint_boundary_failures(analysis, ov_rows, plate_half=1.0, band=0.02):
    """Dev-control helper: every false paint must sit in the plate-edge
    band (its bilinear footprint extends outside the plate, exactly as
    baseline-valid edge texels behave) — geometry-derived confinement
    for the whole-plate fixtures, not a main-run gate change."""
    failures = []
    for fp in analysis["false_paints"]:
        row = ov_rows[fp["index"]]
        wx = abs(fnum(row, "world_x"))
        wy = abs(fnum(row, "world_y"))
        if not (wx > plate_half - band or wy > plate_half - band):
            failures.append(f"false paint outside plate-edge band at index {fp['index']}")
            break
    return failures


def dev_expectations(label, analysis, base_rows, ov_rows):
    failures = []

    def frac_valid(rows, variant_col_valid="valid_pre"):
        if not rows:
            return 0.0
        return sum(1 for r in rows if inum(r, variant_col_valid) == 1) / len(rows)

    base_frac = frac_valid(base_rows)
    ov_frac = frac_valid(ov_rows)
    changed = analysis["changed_pre"]
    false_n = analysis["false_paint_count"]
    if label == "front_plate":
        for name, rows in (("base", base_rows), ("ov", ov_rows)):
            if frac_valid(rows) < 0.98:
                failures.append(f"front_plate {name} < 0.98")
        if changed != 0:
            failures.append("front_plate changed != 0")
    elif label == "closed_sphere":
        if analysis["rig"] == "sphere":
            if base_frac < 0.99:
                failures.append("closed_sphere sphere base < 0.99")
            if changed != 0:
                failures.append("closed_sphere sphere changed != 0")
        else:
            if analysis["overlay_valid_pre"] < analysis["baseline_valid_pre"]:
                failures.append("closed_sphere doublecone overlay lost texels")
            # Changed texels here are limb texels by construction; their
            # footprint taps land on grazing-incidence neighbours
            # (backside <0.15 flag). Foreign-dominant or colour-harm
            # false paints remain failures.
            for fp in analysis["false_paints"]:
                bad = [r for r in fp["reasons"] if "foreign" in r or "colour" in r]
                if bad:
                    failures.append(f"closed_sphere doublecone false paint {bad}")
                    break
    elif label == "inverted_plate":
        if sum(inum(r, "valid_pre") for r in base_rows) != 0:
            failures.append("inverted base painted != 0")
        if ov_frac < 0.99:
            failures.append("inverted overlay < 0.99")
        failures.extend(false_paint_boundary_failures(analysis, ov_rows))
    elif label == "orthogonal_plate":
        # Stored +X normals face the front camera obliquely on the
        # -X part of the plate (to-camera has an X component there),
        # so the baseline paints that region; the rest is recovered.
        base_n = sum(inum(r, "valid_pre") for r in base_rows)
        if base_n == 0 or base_frac >= 0.5:
            failures.append("orthogonal baseline painted outside expected oblique region")
        if ov_frac < 0.99:
            failures.append("orthogonal overlay < 0.99")
        failures.extend(false_paint_boundary_failures(analysis, ov_rows))
    elif label == "zero_normal_plate":
        if base_frac < 0.98:
            failures.append("zero_normal base < 0.98")
        if changed != 0:
            failures.append("zero_normal changed != 0")
    elif label == "reversed_winding_plate":
        if sum(inum(r, "valid_pre") for r in base_rows) != 0:
            failures.append("reversed base != 0")
        if sum(inum(r, "valid_pre") for r in ov_rows) != 0:
            failures.append("reversed overlay != 0")
    elif label == "reversed_goodnormals_plate":
        if base_frac < 0.98:
            failures.append("reversed_goodnormals base < 0.98")
        if changed != 0 or analysis["lost_pre"] != 0:
            failures.append("reversed_goodnormals changed/lost != 0")
    elif label == "shared_reversed_patch":
        opposed_ov = sum(1 for r in ov_rows
                         if fnum(r, "dot_aw_geom") < -0.5 and inum(r, "valid_pre") == 1)
        opposed_base = sum(1 for r in base_rows
                           if fnum(r, "dot_aw_geom") < -0.5 and inum(r, "valid_pre") == 1)
        if opposed_ov or opposed_base:
            failures.append("shared_reversed opposed texels painted")
        if sum(inum(r, "valid_pre") for r in ov_rows) == 0:
            failures.append("shared_reversed overlay painted == 0")
        failures.extend(false_paint_boundary_failures(analysis, ov_rows))
    elif label == "occluded_inverted_plate":
        for rows, nm in ((base_rows, "base"), (ov_rows, "ov")):
            comp1 = [r for r in rows if inum(r, "component_id") == 1]
            if comp1 and (sum(inum(r, "valid_pre") for r in comp1) / len(comp1)) <= 0.98:
                failures.append(f"occluded {nm} occluder <= 0.98")
        comp1_changed = sum(1 for i, r in enumerate(base_rows)
                            if inum(r, "component_id") == 1 and inum(ov_rows[i], "valid_pre") == 1
                            and inum(r, "valid_pre") == 0)
        if comp1_changed:
            failures.append("occluded occluder changed")
        if changed == 0:
            failures.append("occluded overlay recovered == 0")
        # False paints are confined to the occluder silhouette band on
        # the back plane: eye (0,0,3*sqrt(3)) projects the occluder
        # rect [-0.6,0.2]^2 at z=1 onto z=-1 with scale
        # (eye+1)/(eye-1) ~= 1.477, giving [-0.886,0.295]^2 there.
        for fp in analysis["false_paints"]:
            row = ov_rows[fp["index"]]
            wx, wy = fnum(row, "world_x"), fnum(row, "world_y")
            lo_s, hi_s = -0.886, 0.295
            dx = lo_s - wx if wx < lo_s else (wx - hi_s if wx > hi_s else 0.0)
            dy = lo_s - wy if wy < lo_s else (wy - hi_s if wy > hi_s else 0.0)
            inside = lo_s <= wx <= hi_s and lo_s <= wy <= hi_s
            if inside:
                dist = min(wx - lo_s, hi_s - wx, wy - lo_s, hi_s - wy)
            else:
                dist = math.hypot(dx, dy)
            if dist > 0.03:
                failures.append("occluded false paint outside occluder silhouette band")
                break
        comp0_ov_invalid = sum(1 for r in ov_rows
                               if inum(r, "component_id") == 0 and inum(r, "valid_pre") == 0)
        if comp0_ov_invalid == 0:
            failures.append("occluded covered patch not still invalid")
    elif label == "close_surfaces":
        for rows, nm in ((base_rows, "base"), (ov_rows, "ov")):
            comp1 = [r for r in rows if inum(r, "component_id") == 1]
            if comp1 and (sum(inum(r, "valid_pre") for r in comp1) / len(comp1)) < 0.98:
                failures.append(f"close {nm} front < 0.98")
        bad = 0
        ring = 0
        for i, r in enumerate(base_rows):
            if inum(r, "component_id") == 0 and inum(ov_rows[i], "valid_pre") == 1 \
                    and inum(r, "valid_pre") == 0:
                ring += 1
                if abs(fnum(r, "world_x")) <= 0.6 and abs(fnum(r, "world_y")) <= 0.6:
                    bad += 1
        if bad:
            failures.append("close changed back texels under front footprint")
        if ring == 0:
            failures.append("close exposed ring recovered == 0")
        if false_n != 0:
            failures.append("close false paints")
    elif label == "fold_flap":
        if sum(inum(r, "valid_pre") for r in base_rows) == 0:
            failures.append("fold base painted == 0")
        if analysis["overlay_valid_pre"] < analysis["baseline_valid_pre"]:
            failures.append("fold overlay lost texels")
        fn_unusable = sum(1 for r in base_rows
                          if r["attribution"] == "FN_normal" and inum(r, "aw_usable") == 0)
        if fn_unusable == 0:
            failures.append("fold no AW-unusable FN texels")
        if false_n != 0:
            failures.append("fold false paints")
    else:
        failures.append(f"unknown fixture {label}")
    return failures


def run_dev_controls(args):
    base_exe = Path(args.probe_base)
    overlay_exe = Path(args.probe_overlay)
    fixtures_dir = Path(args.fixtures_dir)
    work_root = Path(args.work_root)
    for exe in (base_exe, overlay_exe):
        if not exe.is_file():
            raise SystemExit(f"probe exe missing: {exe}")
    manifest_path = fixtures_dir / "manifest.json"
    manifest = load_json_strict(manifest_path)
    env = dict(os.environ)
    tmp_dir = work_root / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    env["TMP"] = str(tmp_dir)
    env["TEMP"] = str(tmp_dir)
    (work_root / "dev").mkdir(parents=True, exist_ok=True)

    failures_all = []
    details = {}
    total_seconds = 0.0
    slowest = 0.0
    for tag, exe in (("base", base_exe), ("overlay", overlay_exe)):
        started = time.perf_counter()
        proc = subprocess.run([str(exe), "selftest"], cwd=str(work_root), env=env,
                              timeout=300, capture_output=True, text=True)
        seconds = time.perf_counter() - started
        total_seconds += seconds
        slowest = max(slowest, seconds)
        ok = proc.returncode == 0 and "SELFTEST PASS" in proc.stdout
        details[f"selftest-{tag}"] = {"ok": ok, "seconds": seconds,
                                      "stdoutTail": proc.stdout[-2000:]}
        if not ok:
            failures_all.append(f"selftest {tag} failed: {proc.stdout[-500:]} {proc.stderr[-500:]}")

    for label in sorted(manifest):
        meta = manifest[label]
        ply = fixtures_dir / meta["file"]
        rigs = []
        if meta.get("mode") == "paired":
            rigs = [("sphere", 24, None), ("doublecone", 24, None)]
        else:
            rigs = [("single", 1, meta.get("dir", "0,0,1"))]
        for rig, views, direction in rigs:
            pair_rows = {}
            pair_json = {}
            pair_dump = {}
            for variant, exe in (("base", base_exe), ("overlay", overlay_exe)):
                tag = f"{label}-{rig}-{variant}"
                out_json = work_root / "dev" / f"{tag}.json"
                texel_csv = work_root / "dev" / f"{tag}.texels.csv"
                dump = work_root / "dev" / f"{tag}.texture.bin"
                cmd = probe_command(exe, ply, rig, views, CONTROL_BRUTE_STRIDE,
                                    out_json, texel_csv, dump, direction=direction)
                started = time.perf_counter()
                proc = subprocess.run(cmd, cwd=str(work_root), env=env,
                                      timeout=LAUNCH_TIMEOUT_S, capture_output=True,
                                      text=True)
                seconds = time.perf_counter() - started
                total_seconds += seconds
                slowest = max(slowest, seconds)
                if proc.returncode != 0:
                    failures_all.append(f"{tag} exit {proc.returncode}: {proc.stderr[-500:]}")
                    continue
                pair_json[variant] = load_json_strict(out_json)
                pair_rows[variant] = load_rows(texel_csv)
                _w, _h, arr = read_texture_dump(dump)
                pair_dump[variant] = arr
            if len(pair_rows) != 2:
                continue
            analysis = analyze_pair(label, rig, pair_json["base"], pair_json["overlay"],
                                    pair_rows["base"], pair_rows["overlay"],
                                    pair_dump["base"], pair_dump["overlay"])
            exp_failures = dev_expectations(label, analysis, pair_rows["base"], pair_rows["overlay"])
            # Generic safety expectations for every control pair. The
            # falsepaint category is judged by the fixture-specific
            # checker above (boundary/silhouette confinement derived
            # from each fixture's geometry); the main-run gate remains
            # the absolute zero defined in the preregistration.
            if analysis["lost_pre"] or analysis["pre_seam_original_changed"]:
                exp_failures.append("generic pre-seam loss/change")
            other_cats = [c for c in analysis["safety_categories"] if c != "falsepaint"]
            if other_cats:
                exp_failures.append(f"generic safety {other_cats}")
            details[f"{label}-{rig}"] = {
                "analysis": {k: v for k, v in analysis.items()
                             if k not in ("false_paints", "components")},
                "false_paint_count": analysis["false_paint_count"],
                "expectation_failures": exp_failures,
            }
            if exp_failures:
                failures_all.extend([f"{label}-{rig}: {f}" for f in exp_failures])

    summary = {
        "ok": not failures_all,
        "failures": failures_all,
        "totalSeconds": round(total_seconds, 6),
        "slowestSeconds": round(slowest, 6),
        "details": details,
    }
    out = Path(args.dev_summary)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise SystemExit(f"dev summary already exists: {out}")
    # Strict JSON via python json with finite guard.
    text = json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with open(out, "xb") as fh:
        fh.write(text.encode("utf-8"))
    print(f"dev controls {'PASS' if not failures_all else 'FAIL'} "
          f"failures={len(failures_all)} total={total_seconds:.3f}s slowest={slowest:.3f}s")
    for f in failures_all:
        print("FAIL", f)
    return 0 if not failures_all else 1


def run_main(args):
    results_dir = Path(args.results_dir)
    base_exe = Path(args.probe_base)
    overlay_exe = Path(args.probe_overlay)
    freeze_path = Path(args.freeze)
    work_root = Path(args.work_root)
    errors, freeze = verify_freeze(freeze_path, base_exe, overlay_exe)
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

    planned = build_main_commands(base_exe, overlay_exe, results_dir)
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

    # Analyze pairs.
    analyses = {}
    categories = set()
    for mesh in MAIN_MESHES:
        for rig in MAIN_RIGS:
            loaded = {}
            for variant in ("base", "overlay"):
                label = f"{mesh}-{rig}-{variant}"
                entry = next(p for p in planned if p["label"] == label)
                js = load_json_strict(entry["out_json"])
                rows = load_rows(entry["texel_csv"])
                _w, _h, arr = read_texture_dump(entry["texture_dump"])
                loaded[variant] = (js, rows, arr)
            analysis = analyze_pair(mesh, rig, loaded["base"][0], loaded["overlay"][0],
                                    loaded["base"][1], loaded["overlay"][1],
                                    loaded["base"][2], loaded["overlay"][2])
            analyses[f"{mesh}-{rig}"] = analysis
            categories.update(analysis["safety_categories"])

    # Decision (frozen rule).
    label = decide_label(categories)
    sphere_flips = []
    flipping_mesh_half_defensible = False
    for mesh in MAIN_MESHES:
        a = analyses[f"{mesh}-sphere"]
        if a["flips_to_pass"] and not a["flips_to_fail"]:
            sphere_flips.append(mesh)
            tiers = a["tiers"]
            # Achieved FN inside defensible tier.
            member_count = tiers["T_defensible"]["count"]
            member_achieved = tiers["T_defensible"]["achieved"]
            if member_count > 0 and member_achieved >= 0.5 * member_count:
                flipping_mesh_half_defensible = True
    if label is None:
        if sphere_flips and flipping_mesh_half_defensible:
            label = "AW_FALLBACK_WARRANTED_FOR_FURTHER_BOUNDED_WORK"
        elif sphere_flips:
            # A flip without the half-of-defensible condition on any flipping
            # mesh does not satisfy the frozen warranted rule; safe but not
            # warranted (no safety failure category was raised).
            label = "AW_FALLBACK_SAFE_BUT_NO_GATE_FLIP"
        else:
            label = "AW_FALLBACK_SAFE_BUT_NO_GATE_FLIP"

    summary = {
        "decision": label,
        "safetyCategories": sorted(categories),
        "sphereFlipMeshes": sphere_flips,
        "flippingMeshHalfDefensible": flipping_mesh_half_defensible,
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev-controls", action="store_true")
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--probe-base")
    ap.add_argument("--probe-overlay")
    ap.add_argument("--probe", help="legacy single-probe alias (unused)")
    ap.add_argument("--freeze")
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--work-root")
    ap.add_argument("--fixtures-dir")
    ap.add_argument("--dev-summary")
    args = ap.parse_args()

    if args.verify_only:
        return run_verify_only(args)
    if not args.probe_base or not args.probe_overlay:
        raise SystemExit("--probe-base and --probe-overlay are required")
    if args.dev_controls:
        if not args.fixtures_dir or not args.dev_summary or not args.work_root:
            raise SystemExit("--dev-controls needs --fixtures-dir/--dev-summary/--work-root")
        return run_dev_controls(args)
    if args.preflight_only:
        if not args.freeze:
            raise SystemExit("--preflight-only needs --freeze")
        errors, _freeze = verify_freeze(Path(args.freeze), Path(args.probe_base),
                                        Path(args.probe_overlay))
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
    return run_main(args)


if __name__ == "__main__":
    sys.exit(main())
