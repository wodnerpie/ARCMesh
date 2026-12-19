#!/usr/bin/env python3
"""W100 evaluator (evaluation only).

Modes:
  --dev-controls   miniature analytic controls (selftest + paired/single
                   fixtures, brute-stride 1), strict summary, exit 0 iff
                   all preregistered control gates pass. Run BEFORE the
                   main freeze.
  --preflight-only verify FREEZE.json hashes/commands, zero launches.
  (main)           verify freeze, append stages, launch the four frozen
                   probe runs (2 meshes x sphere/doublecone on one fixed
                   geometry-only atlas), recount every texel CSV, verify
                   paired keys, analyze FN_normal headroom tiers,
                   strict-finalize with the W88 module (by reference).
  --verify-only    fresh-process W88 manifest verification.

Core census helpers (check_run, compare_csv_to_json, paired/gates) are
imported by reference from tools/w99_evaluate.py, unedited. The W100
probe JSON keeps the W99 census field names and adds diag fields.
Nothing is deleted. Results/freeze roots must be fresh W100 roots.
"""

import argparse
import math
import os
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))

from w88_verdict import (  # noqa: E402  (reused by reference, unedited)
    FinalizationError,
    append_stage_record,
    finalize_results,
    read_stage_records,
    refuse_if_finalized,
    sha256_file,
    strict_loads,
    verify_manifest,
    write_strict_json_exclusive,
)
from w99_evaluate import (  # noqa: E402  (reused by reference, unedited)
    ALL_BUCKETS,
    CROSSTAB_CELLS,
    G_BUCKETS,
    FN_BUCKETS,
    atlas_fingerprint,
    capture_label,
    check_paired_rows,
    check_run,
    compare_csv_to_json,
    fn_depth_detail,
    geometry_texels_per_unit,
    paired_analysis,
    per_component_gates,
    recount_rows,
    summarize_run,
    support_outcome,
)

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
    TOOLS / "w100_make_fixtures.py",
    TOOLS / "w100_freeze.py",
    TOOLS / "w100_evaluate.py",
    TOOLS / "w100_test.py",
    TOOLS / "w100_integration" / "CMakeLists.txt",
    TOOLS / "w100_integration" / "w100_probe.cpp",
    TOOLS / "w100_integration" / "README.md",
    TOOLS / "w88_verdict.py",
    TOOLS / "w99_evaluate.py",
    TOOLS / "w99_make_fixtures.py",
    TOOLS / "w66_integration" / "CMakeLists.txt",
    TOOLS / "w65_integration" / "CMakeLists.txt",
    DOCS / "w100_preregistration.md",
]

# Frozen main matrix: fresh sphere phase 83 vs paired 12+12 double cone,
# equal budget (24 views), elevation +40deg, one fixed geometry-only atlas.
MAIN_RUNS = [
    {"label": "ordinary-sphere", "capture": "ordinary", "rig": "sphere", "views": 24},
    {"label": "ordinary-doublecone", "capture": "ordinary", "rig": "doublecone", "views": 24},
    {"label": "thingap-sphere", "capture": "thingap", "rig": "sphere", "views": 24},
    {"label": "thingap-doublecone", "capture": "thingap", "rig": "doublecone", "views": 24},
]

STAGE_SEQUENCE = ["preflight"] + [f"run:{r['label']}" for r in MAIN_RUNS] + ["analyze", "finalize"]

IMAGE_SIZE = 512
COVERAGE_FRACTION = 0.7
DISTANCE_FACTOR = 3.0
CELLS_PER_UNIT = 8.0
ATLAS_CAP = 2048
GUTTER = 4
ELEVATION_DEG = 40.0
AZIMUTH_PHASE_DEG = 83.0
TARGET_COVERED_TEXELS = 131072
MAIN_BRUTE_STRIDE = 997
CONTROL_BRUTE_STRIDE = 1
LAUNCH_TIMEOUT_S = 1200

CSV_HEADER = [
    "x", "y", "slot", "source_triangle", "chart", "component_id", "area",
    "world_x", "world_y", "world_z", "status", "attribution", "valid",
    "paintable_geom", "paintable_interp", "max_inc_g", "max_inc_i",
    "dot_normals", "facing_geom_views", "facing_interp_views",
    "prod_visible_views", "prod_depth_views", "prod_mesh_views",
    "depth_excess_min",
    "dot_aw_geom", "aw_len", "aw_interp_zero", "max_inc_aw", "paintable_aw",
    "vertex_dot_g_min", "vertex_dot_g_max", "vertex_spread_min_dot",
    "raw_aw_dot_min", "neigh_min_dot_geom", "w95_fail_any",
    "w95_nonpos_corners", "w95_dot_min", "w95_dot_sum",
    "geom_only_views", "interp_only_views", "both_facing_views",
    "shadow_geom_views", "shadow_full_pass_views", "shadow_depth_fail_views",
    "shadow_mesh_fail_views", "shadow_candidate_views", "shadow_best_candidate",
    "shadow_best_inc_g", "shadow_excess_min", "shadow_depth_ratio_nearest",
    "tap_base_own_tri_count", "tap_base_own_comp_count", "tap_base_foreign_count",
    "tap_base_none_count", "tap_base_backside_count",
    "tap_level_own_tri_weight", "tap_level_own_comp_weight",
    "tap_level_foreign_weight", "tap_level_none_weight",
    "tap_level_backside_weight",
]
COL = {name: i for i, name in enumerate(CSV_HEADER)}

DIAG_FLOAT_COLS = [
    "max_inc_g", "max_inc_i", "dot_normals", "depth_excess_min",
    "dot_aw_geom", "aw_len", "max_inc_aw",
    "vertex_dot_g_min", "vertex_dot_g_max", "vertex_spread_min_dot",
    "raw_aw_dot_min", "neigh_min_dot_geom", "w95_dot_min", "w95_dot_sum",
    "shadow_best_inc_g", "shadow_excess_min", "shadow_depth_ratio_nearest",
    "tap_level_own_tri_weight", "tap_level_own_comp_weight",
    "tap_level_foreign_weight", "tap_level_none_weight",
    "tap_level_backside_weight",
]
DIAG_INT_COLS = [
    "aw_interp_zero", "paintable_aw", "w95_fail_any", "w95_nonpos_corners",
    "geom_only_views", "interp_only_views", "both_facing_views",
    "shadow_geom_views", "shadow_full_pass_views", "shadow_depth_fail_views",
    "shadow_mesh_fail_views", "shadow_candidate_views", "shadow_best_candidate",
    "tap_base_own_tri_count", "tap_base_own_comp_count",
    "tap_base_foreign_count", "tap_base_none_count", "tap_base_backside_count",
]


def probe_command(probe_exe, ply, rig, views, brute_stride, out_json, texel_csv=None,
                  elevation_deg=ELEVATION_DEG, azimuth_phase_deg=AZIMUTH_PHASE_DEG,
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
        "--cells-per-unit", repr(CELLS_PER_UNIT),
        "--atlas-cap", str(ATLAS_CAP),
        "--gutter", str(GUTTER),
        "--brute-stride", str(brute_stride),
        "--out", str(out_json),
    ]
    if direction is not None:
        cmd += ["--dir", direction]
    if texel_csv is not None:
        cmd += ["--texel-csv", str(texel_csv)]
    return cmd


def build_main_commands(probe_exe, results_dir):
    """Frozen launch commands (single source used by freeze + evaluator)."""
    results_dir = Path(results_dir)
    planned = []
    for run in MAIN_RUNS:
        ply, _sha = EXPECTED_PLYS[run["capture"]]
        out_json = results_dir / run["capture"] / f"{run['label']}.json"
        texel_csv = results_dir / run["capture"] / f"{run['label']}.texels.csv"
        planned.append(probe_command(probe_exe, ply, run["rig"], run["views"],
                                     MAIN_BRUTE_STRIDE, out_json, texel_csv))
    return planned


def launch(cmd, cwd, tmp_dir, timeout=LAUNCH_TIMEOUT_S):
    env = dict(os.environ)
    env["TEMP"] = str(tmp_dir)
    env["TMP"] = str(tmp_dir)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    start = time.monotonic()
    proc = subprocess.run(cmd, cwd=str(cwd), env=env, timeout=timeout,
                          capture_output=True, text=True)
    elapsed = time.monotonic() - start
    return proc, elapsed


# ---------------------------------------------------------------- CSV rows
# Rows keep the exact W99 10-tuple shape so the by-reference W99 helpers
# (recount/paired/gates/fn_depth) work unchanged; diagnostics travel in
# a parallel list of dicts.
def read_texel_csv(path):
    import csv as _csv
    rows = []
    diags = []
    with open(path, "r", encoding="utf-8", newline="") as fh:
        reader = _csv.reader(fh)
        header = next(reader, None)
        if header != CSV_HEADER:
            raise ValueError(f"csv header mismatch in {path}: {header!r}")
        for lno, raw in enumerate(reader, start=2):
            if len(raw) != len(CSV_HEADER):
                raise ValueError(f"{path}:{lno}: field count {len(raw)}")
            try:
                diag = {name: float(raw[COL[name]]) for name in DIAG_FLOAT_COLS}
                diag.update({name: int(raw[COL[name]]) for name in DIAG_INT_COLS})
                rows.append((
                    tuple(raw[:10]),
                    int(raw[COL["valid"]]),
                    int(raw[COL["paintable_geom"]]),
                    int(raw[COL["paintable_interp"]]),
                    raw[COL["status"]],
                    raw[COL["attribution"]],
                    int(raw[COL["component_id"]]),
                    float(raw[COL["area"]]),
                    float(raw[COL["depth_excess_min"]]),
                    int(raw[COL["facing_geom_views"]]),
                ))
                diags.append(diag)
            except ValueError as exc:
                raise ValueError(f"{path}:{lno}: unparsable field: {exc}")
    return rows, diags


def _median(values):
    vals = [v for v in values if isinstance(v, (int, float)) and math.isfinite(v)]
    return float(statistics.median(vals)) if vals else 0.0


def _frac(num, den):
    return (num / den) if den else 0.0


TIER_NAMES = ["t0", "t_loose", "t_best", "t_defensible", "t_strict", "t_aw"]


def fn_tier_flags(diag):
    """Frozen tier membership for one FN_normal texel's diag dict."""
    loose = diag.get("shadow_candidate_views", -1) >= 1
    best = diag.get("shadow_best_candidate", -1) == 1
    level_own = diag.get("tap_level_own_tri_weight", -1.0) + \
        diag.get("tap_level_own_comp_weight", -1.0)
    base_own = diag.get("tap_base_own_tri_count", -1) + \
        diag.get("tap_base_own_comp_count", -1)
    back_w = diag.get("tap_level_backside_weight", -1.0)
    defensible = bool(best and level_own >= 0.5 and base_own >= 2 and back_w < 0.5)
    strict = bool(best and diag.get("tap_level_own_tri_weight", -1.0) >= 0.5
                  and diag.get("tap_base_own_tri_count", -1) >= 2 and back_w < 0.5)
    return {
        "t0": True,
        "t_loose": bool(loose),
        "t_best": bool(best),
        "t_defensible": defensible,
        "t_strict": strict,
        "t_aw": diag.get("paintable_aw", -1) == 1,
    }


def fn_normal_analysis(rows, diags):
    """FN_normal aggregates + tier headroom + gate-flip arithmetic."""
    recount = recount_rows(rows)
    comps = recount["perComponent"]
    covered = recount["covered"]
    total_valid = sum(c["valid"] for c in comps.values())
    total_area = sum(c["area_covered"] for c in comps.values())
    total_valid_area = sum(c["area_valid"] for c in comps.values())
    global_now_pass = covered > 0 and _frac(total_valid, covered) >= 0.99 \
        and _frac(total_valid_area, total_area) >= 0.99

    fn_idx = [i for i, r in enumerate(rows) if r[5] == "FN_normal"]
    per_comp = {}
    tier_counts = {t: 0 for t in TIER_NAMES}
    tier_areas = {t: 0.0 for t in TIER_NAMES}
    tier_by_comp = {}
    for i in fn_idx:
        row = rows[i]
        comp = row[6]
        area = row[7]
        flags = fn_tier_flags(diags[i])
        entry = per_comp.setdefault(comp, {"covered": 0, "valid": 0, "fn_normal": 0})
        entry["fn_normal"] += 1
        tentry = tier_by_comp.setdefault(comp, {t: 0 for t in TIER_NAMES})
        for t in TIER_NAMES:
            if flags[t]:
                tier_counts[t] += 1
                tier_areas[t] += area
                tentry[t] += 1
    for comp, c in comps.items():
        entry = per_comp.setdefault(comp, {"covered": 0, "valid": 0, "fn_normal": 0})
        entry["covered"] = c["covered"]
        entry["valid"] = c["valid"]

    tiers = {}
    eligible = {comp: c for comp, c in comps.items() if c["covered"] >= 16}
    for t in TIER_NAMES:
        hyp_valid = total_valid + tier_counts[t]
        hyp_area = total_valid_area + tier_areas[t]
        hyp_frac = _frac(hyp_valid, covered)
        hyp_area_frac = _frac(hyp_area, total_area)
        global_flip = bool(not global_now_pass and hyp_frac >= 0.99 and hyp_area_frac >= 0.99)
        comp_flips = []
        hyp_pass = 0
        for comp in sorted(eligible):
            c = eligible[comp]
            add = tier_by_comp.get(comp, {}).get(t, 0)
            now_pass = c["covered"] > 0 and _frac(c["valid"], c["covered"]) >= 0.99
            hyp_pass_now = _frac(c["valid"] + add, c["covered"]) >= 0.99
            if hyp_pass_now:
                hyp_pass += 1
            if not now_pass and hyp_pass_now:
                comp_flips.append({
                    "component": comp,
                    "covered": c["covered"],
                    "valid": c["valid"],
                    "tierCount": add,
                    "hypValid": c["valid"] + add,
                })
        tiers[t] = {
            "count": tier_counts[t],
            "area": tier_areas[t],
            "hypGlobalCountFrac": hyp_frac,
            "hypGlobalAreaFrac": hyp_area_frac,
            "globalFlip": global_flip,
            "compFlips": comp_flips,
            "hypCompPassCount": hyp_pass,
            "eligibleGe16": len(eligible),
        }

    def fn_vals(col):
        return [diags[i][col] for i in fn_idx]

    def fn_count(pred):
        return sum(1 for i in fn_idx if pred(diags[i]))

    w95_all_defined = [d for d in diags if d["w95_fail_any"] >= 0]
    w95_fn_defined = [diags[i] for i in fn_idx if diags[i]["w95_fail_any"] >= 0]
    w95_all_rate = _frac(sum(1 for d in w95_all_defined if d["w95_fail_any"] == 1),
                         len(w95_all_defined))
    w95_fn_rate = _frac(sum(1 for d in w95_fn_defined if d["w95_fail_any"] == 1),
                        len(w95_fn_defined))
    return {
        "fnNormalCount": len(fn_idx),
        "globalNowPass99": bool(global_now_pass),
        "tiers": tiers,
        "perComponent": {str(k): per_comp[k] for k in sorted(per_comp)},
        "tierByComponent": {str(k): tier_by_comp[k] for k in sorted(tier_by_comp)},
        "dotAwGeomMedian": _median([v for v in fn_vals("dot_aw_geom") if v > -2.0]),
        "dotRawMedian": _median([v for v in fn_vals("dot_normals") if v > -2.0]),
        "awLenMedian": _median(fn_vals("aw_len")),
        "fracDotAwGtHalf": _frac(fn_count(lambda d: d["dot_aw_geom"] > 0.5), len(fn_idx)),
        "fracNeighFoldBack": _frac(
            fn_count(lambda d: -2.0 < d["neigh_min_dot_geom"] < 0.0), len(fn_idx)),
        "fracVertexSpreadNeg": _frac(
            fn_count(lambda d: d["vertex_spread_min_dot"] < 0.0), len(fn_idx)),
        "fracAwZero": _frac(fn_count(lambda d: d["aw_interp_zero"] == 1), len(fn_idx)),
        "w95FailRateAllCovered": w95_all_rate,
        "w95FailRateFnNormal": w95_fn_rate,
        "w95RateRatio": (w95_fn_rate / w95_all_rate) if w95_all_rate > 0 else 0.0,
        "distinctSourceTrianglesFn": len({rows[i][0][3] for i in fn_idx}),
        "viewClassSums": {
            "geomOnly": sum(max(0, diags[i]["geom_only_views"]) for i in fn_idx),
            "interpOnly": sum(max(0, diags[i]["interp_only_views"]) for i in fn_idx),
            "bothFacing": sum(max(0, diags[i]["both_facing_views"]) for i in fn_idx),
        },
        "shadowSums": {
            "geomViews": sum(max(0, diags[i]["shadow_geom_views"]) for i in fn_idx),
            "fullPassViews": sum(max(0, diags[i]["shadow_full_pass_views"]) for i in fn_idx),
            "depthFailViews": sum(max(0, diags[i]["shadow_depth_fail_views"]) for i in fn_idx),
            "meshFailViews": sum(max(0, diags[i]["shadow_mesh_fail_views"]) for i in fn_idx),
            "candidateViews": sum(max(0, diags[i]["shadow_candidate_views"]) for i in fn_idx),
        },
        "fnDepthDetail": fn_depth_detail(rows),
        "byComponentAttribution": {str(k): v for k, v in sorted(
            Counter(rows[i][6] for i in fn_idx).items())},
    }


def decision_rule(sphere_fn_by_mesh):
    """Frozen decision rule (preregistration). Returns (label, detail)."""
    detail = {}
    any_warranted = False
    any_loose_flip = False
    for mesh, analysis in sphere_fn_by_mesh.items():
        tiers = analysis["tiers"]
        defensible = tiers["t_defensible"]
        loose = tiers["t_loose"]
        flip_def = bool(defensible["globalFlip"] or defensible["compFlips"])
        cond = bool(flip_def and loose["count"] > 0
                    and defensible["count"] >= 0.5 * loose["count"]
                    and tiers["t_strict"]["count"] >= 1)
        loose_flip = any(tiers[t]["globalFlip"] or tiers[t]["compFlips"]
                         for t in ("t_loose", "t0"))
        detail[mesh] = {
            "defensibleFlip": flip_def,
            "defensibleCount": defensible["count"],
            "looseCount": loose["count"],
            "strictCount": tiers["t_strict"]["count"],
            "warrantedMesh": cond,
            "looseOrT0Flip": bool(loose_flip),
        }
        any_warranted = any_warranted or cond
        any_loose_flip = any_loose_flip or loose_flip
    if any_warranted:
        return "BOUNDED_NORMAL_DIAGNOSTIC_CANDIDATE_WARRANTED", detail
    if any_loose_flip:
        return "NOT_WARRANTED_TAP_OR_SHADOW_LIMITED", detail
    return "NOT_WARRANTED_NO_GATE_FLIP", detail


def doublecone_outcome(summary, gates):
    global99 = summary["validFractionDedup"] >= 0.99 and summary["validAreaFraction"] >= 0.99
    comp_all = gates["eligibleGe16"] > 0 and gates["fail99Count"] == 0
    if global99 and comp_all:
        return "DOUBLECONE_CLOSES_GLOBAL_AND_PER_COMPONENT"
    if global99:
        return "DOUBLECONE_CLOSES_GLOBAL_NOT_PER_COMPONENT"
    return "DOUBLECONE_DOES_NOT_CLOSE_GLOBAL"


# --------------------------------------------------------------- dev controls
DEV_RUNS = []
for _fixture in ("front_plate", "closed_sphere"):
    for _rig in ("sphere", "doublecone"):
        DEV_RUNS.append({"fixture": _fixture, "rig": _rig, "views": 24})
for _fixture in ("inverted_plate", "fold_flap", "occluded_inverted_plate"):
    DEV_RUNS.append({"fixture": _fixture, "rig": "single", "views": 1, "dir": "0,0,1"})

PAIRED_FIXTURES = ("front_plate", "closed_sphere")


def control_expectations(fixture, runs_by_rig, paired):
    reasons = []
    for rig, run in runs_by_rig.items():
        if run["problems"]:
            reasons.append(f"{rig}: conservation/csv problems {run['problems'][:3]}")
        parity = run["data"]["census"].get("parity", {})
        if parity.get("mismatch_pred_painted_invalid", 0) or parity.get("mismatch_pred_unpainted_valid", 0):
            reasons.append(f"{rig}: parity mismatch nonzero")
        if parity.get("source_not_visible", 0):
            reasons.append(f"{rig}: source_not_visible nonzero")
        if run["data"]["census"].get("ray_validation", {}).get("mismatches", 0):
            reasons.append(f"{rig}: ray validation mismatches nonzero")
        if run["summary"]["coveredDedup"] == 0:
            reasons.append(f"{rig}: covered == 0")

    def frac(rig):
        return runs_by_rig[rig]["summary"]["validFractionDedup"]

    def fn_total(rig):
        ac = runs_by_rig[rig]["summary"]["attributionCounts"]
        return sum(ac[k] for k in FN_BUCKETS)

    def notvalid(rig):
        return runs_by_rig[rig]["summary"]["notValid"]

    def fn_analysis(rig):
        run = runs_by_rig[rig]
        return fn_normal_analysis(run["rows"], run["diags"])

    if fixture == "front_plate":
        for rig in ("sphere", "doublecone"):
            if frac(rig) < 0.98:
                reasons.append(f"{rig}: painted fraction {frac(rig):.4f} < 0.98")
            if fn_total(rig) != 0:
                reasons.append(f"{rig}: FN total {fn_total(rig)} != 0")
    elif fixture == "closed_sphere":
        if frac("sphere") < 0.99:
            reasons.append(f"sphere: painted fraction {frac('sphere'):.4f} < 0.99")
        if fn_total("sphere") != 0:
            reasons.append(f"sphere: FN total {fn_total('sphere')} != 0")
        covered = runs_by_rig["sphere"]["summary"]["coveredDedup"]
        losses = paired["doublecone"]["lossesSphereValidRingNotvalid"]
        facing = paired["doublecone"]["lossesByRingAttribution"].get(
            "G_facing_geom_all", {"count": 0})["count"]
        occluded = paired["doublecone"]["lossesByRingAttribution"].get(
            "G_occluded_all_facing", {"count": 0})["count"]
        if losses <= 0.01 * covered:
            reasons.append(f"doublecone: losses vs sphere {losses} <= 1% covered")
        if losses == 0 or facing < 0.90 * losses:
            reasons.append(f"doublecone: G_facing losses {facing} < 90% of losses {losses}")
        if occluded != 0:
            reasons.append(f"doublecone: G_occluded losses {occluded} != 0 (convex control)")
    elif fixture == "inverted_plate":
        run = runs_by_rig["single"]
        if run["summary"]["valid"] != 0:
            reasons.append(f"painted {run['summary']['valid']} != 0")
        if run["summary"]["attributionCounts"]["FN_normal"] != notvalid("single"):
            reasons.append("FN_normal != all not-valid")
        analysis = fn_analysis("single")
        if not (analysis["awLenMedian"] > 0.9):
            reasons.append(f"median FN aw_len {analysis['awLenMedian']} <= 0.9")
        if not (analysis["dotAwGeomMedian"] > 0.99):
            reasons.append(f"median FN dot_aw_geom {analysis['dotAwGeomMedian']} <= 0.99")
        n_fn = analysis["fnNormalCount"]
        if analysis["tiers"]["t_loose"]["count"] != n_fn:
            reasons.append(
                f"T_loose {analysis['tiers']['t_loose']['count']} != FN count {n_fn}")
        if analysis["tiers"]["t_defensible"]["count"] < 0.99 * n_fn:
            reasons.append(
                f"T_defensible {analysis['tiers']['t_defensible']['count']} "
                f"< 99% of FN count {n_fn} (edge tap support)")
    elif fixture == "fold_flap":
        run = runs_by_rig["single"]
        if run["summary"]["valid"] <= 0:
            reasons.append("painted == 0, expected > 0")
        ac = run["summary"]["attributionCounts"]
        analysis = fn_analysis("single")
        if ac["FN_normal"] <= 0:
            reasons.append("FN_normal == 0, expected > 0")
        if ac["G_facing_geom_all"] <= 0:
            reasons.append("G_facing_geom_all == 0, expected > 0 (flap segment)")
        if analysis["fracVertexSpreadNeg"] < 0.90:
            reasons.append(
                f"FN spread-negative fraction {analysis['fracVertexSpreadNeg']:.4f} < 0.90")
        if not (analysis["awLenMedian"] < 0.75):
            reasons.append(f"median FN aw_len {analysis['awLenMedian']} >= 0.75")
    elif fixture == "occluded_inverted_plate":
        run = runs_by_rig["single"]
        ac = run["summary"]["attributionCounts"]
        recount = recount_rows(run["rows"])
        occluder = recount["perComponent"].get(1)
        back = recount["perComponent"].get(0)
        if occluder is None or occluder["covered"] == 0 or \
                occluder["valid"] / occluder["covered"] <= 0.98:
            reasons.append("occluder component painted fraction <= 0.98")
        if back is None or back["valid"] <= 0:
            reasons.append("back component painted == 0")
        if ac["FN_normal"] <= 0:
            reasons.append("FN_normal == 0, expected > 0 (uncovered inverted patch)")
        if ac["G_occluded_all_facing"] <= 0:
            reasons.append("G_occluded_all_facing == 0, expected > 0 (covered patch)")
    else:
        reasons.append(f"unknown control fixture {fixture}")
    return (not reasons), reasons


def run_dev_controls(probe_exe, fixtures_dir, out_summary, work_root):
    probe_exe = Path(probe_exe)
    fixtures_dir = Path(fixtures_dir)
    out_summary = Path(out_summary)
    work_root = Path(work_root)
    if out_summary.exists():
        print(f"ABORT dev summary exists (immutable): {out_summary}")
        return 2
    results = {"schema": "w100-dev-controls-v1", "runs": {}, "paired": {}, "timings": {}}
    all_ok = True
    total_start = time.monotonic()

    start = time.monotonic()
    proc, elapsed = launch([str(probe_exe), "selftest"], cwd=work_root, tmp_dir=work_root / "tmp")
    results["timings"]["selftest"] = elapsed
    results["selftest"] = {"returnCode": proc.returncode, "seconds": elapsed,
                           "stdout": proc.stdout.strip(), "stderr": proc.stderr.strip()}
    if proc.returncode != 0:
        all_ok = False

    dev_results_dir = work_root / "results-dev"
    by_fixture = {}
    for plan in DEV_RUNS:
        fixture = plan["fixture"]
        rig = plan["rig"]
        tag = f"{fixture}-{rig}"
        ply = fixtures_dir / f"{fixture}.ply"
        if not ply.is_file():
            print(f"ABORT missing fixture {ply}")
            return 2
        out_json = dev_results_dir / f"{tag}.json"
        texel_csv = dev_results_dir / f"{tag}.texels.csv"
        out_json.parent.mkdir(parents=True, exist_ok=True)
        cmd = probe_command(probe_exe, ply, rig, plan["views"], CONTROL_BRUTE_STRIDE,
                            out_json, texel_csv, direction=plan.get("dir"))
        proc, elapsed = launch(cmd, cwd=work_root, tmp_dir=work_root / "tmp")
        results["timings"][tag] = elapsed
        if proc.returncode != 0:
            all_ok = False
            results["runs"][tag] = {"returnCode": proc.returncode, "seconds": elapsed,
                                    "stderr": proc.stderr.strip()}
            by_fixture.setdefault(fixture, {})[rig] = {
                "data": {"census": {"status": {"valid": {"count": 0}}, "covered_dedup": 0,
                                    "attribution": {k: {"count": 0, "area": 0.0} for k in ALL_BUCKETS},
                                    "parity": {}, "ray_validation": {}}},
                "rows": [], "diags": [],
                "summary": {"coveredDedup": 0, "validFractionDedup": 0.0,
                            "valid": 0, "notValid": 0,
                            "attributionCounts": {k: 0 for k in ALL_BUCKETS}},
                "problems": [f"launch failed rc={proc.returncode}"]}
            continue
        data = strict_loads(out_json.read_text(encoding="utf-8"))
        rows, diags = read_texel_csv(texel_csv)
        problems = check_run(data) + compare_csv_to_json(rows, data)
        entry = summarize_run(data, problems)
        entry.update({"fixture": fixture, "rig": rig, "seconds": elapsed,
                      "csvProblems": problems,
                      "fnNormal": fn_normal_analysis(rows, diags)})
        results["runs"][tag] = entry
        by_fixture.setdefault(fixture, {})[rig] = {
            "data": data, "rows": rows, "diags": diags, "summary": entry, "problems": problems}

    for fixture, runs_by_rig in by_fixture.items():
        paired = {}
        paired_problems = []
        if fixture in PAIRED_FIXTURES and "sphere" in runs_by_rig:
            sphere_rows = runs_by_rig["sphere"]["rows"]
            aps = check_paired_rows(sphere_rows, runs_by_rig["doublecone"]["rows"],
                                    "sphere", "doublecone")
            fps = atlas_fingerprint(runs_by_rig["sphere"]["data"]) != \
                atlas_fingerprint(runs_by_rig["doublecone"]["data"])
            if fps:
                aps = aps + ["atlas fingerprint mismatch sphere vs doublecone"]
            paired_problems.extend(aps)
            if not aps:
                paired["doublecone"] = paired_analysis(
                    sphere_rows, runs_by_rig["doublecone"]["rows"])
            results["paired"][fixture] = {"problems": paired_problems, "vsSphere": paired}
        ok, reasons = control_expectations(fixture, runs_by_rig, paired)
        results.setdefault("expectations", {})[fixture] = {
            "ok": ok, "reasons": reasons, "pairedProblems": paired_problems}
        if not ok or paired_problems:
            all_ok = False
    results["totalSeconds"] = time.monotonic() - total_start
    results["allOk"] = all_ok
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    sha = write_strict_json_exclusive(out_summary, results)
    print(f"[w100 dev-controls] allOk={all_ok} summarySha256={sha} out={out_summary}")
    for fixture, exp in results.get("expectations", {}).items():
        for reason in exp["reasons"]:
            print(f"  {fixture}: {reason}")
        for problem in exp["pairedProblems"]:
            print(f"  {fixture}: paired {problem}")
    if results["selftest"]["returnCode"] != 0:
        print(f"  selftest rc={results['selftest']['returnCode']} stderr={results['selftest']['stderr']}")
    return 0 if all_ok else 1


# ------------------------------------------------------------------- freeze
def verify_freeze(freeze_path, probe_exe, results_dir):
    problems = []
    freeze_path = Path(freeze_path)
    if not freeze_path.is_file():
        return None, [f"freeze missing: {freeze_path}"]
    try:
        freeze = strict_loads(freeze_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return None, [f"freeze strict parse failed: {exc}"]
    entries = {e["path"]: e for e in freeze.get("files", [])}
    for path, entry in entries.items():
        p = Path(path)
        if not p.is_file():
            problems.append(f"frozen file missing: {path}")
        elif sha256_file(p) != entry.get("sha256"):
            problems.append(f"frozen hash mismatch: {path}")
        elif p.stat().st_size != entry.get("bytes"):
            problems.append(f"frozen size mismatch: {path}")
    if freeze.get("count") != len(entries):
        problems.append("freeze count mismatch")
    for capture, (ply, expected_sha) in EXPECTED_PLYS.items():
        entry = entries.get(Path(ply).resolve().as_posix())
        if entry is None:
            problems.append(f"PLY not in freeze: {capture}")
        elif entry.get("sha256") != expected_sha:
            problems.append(f"PLY freeze hash != W54 expected: {capture}")
    probe_entry = entries.get(Path(probe_exe).resolve().as_posix())
    if probe_entry is None:
        problems.append(f"probe exe not in freeze: {probe_exe}")
    planned = build_main_commands(Path(probe_exe), Path(results_dir))
    if freeze.get("commands") != planned:
        problems.append("planned commands != frozen commands")
    return freeze, problems


def analyze_paired_mesh(capture, runs_data, rows_by_rig, diags_by_rig):
    problems = []
    rigs = ["sphere", "doublecone"]
    fingerprints = {rig: atlas_fingerprint(runs_data[rig]) for rig in rigs}
    if len(set(fingerprints.values())) != 1:
        problems.append(f"atlas fingerprint mismatch across rigs for {capture}: {fingerprints}")
    aps = check_paired_rows(rows_by_rig["sphere"], rows_by_rig["doublecone"],
                            "sphere", "doublecone")
    problems.extend(aps)
    paired_vs_sphere = {}
    if not aps:
        paired_vs_sphere["doublecone"] = paired_analysis(
            rows_by_rig["sphere"], rows_by_rig["doublecone"])
    gates = per_component_gates({rig: rows_by_rig[rig] for rig in rigs})
    fn_detail = {rig: fn_depth_detail(rows_by_rig[rig]) for rig in rigs}
    fn_normal = {rig: fn_normal_analysis(rows_by_rig[rig], diags_by_rig[rig]) for rig in rigs}
    return {
        "problems": problems,
        "pairedVsSphere": paired_vs_sphere,
        "gates": gates,
        "fnDepthDetail": fn_detail,
        "fnNormal": fn_normal,
    }


def run_main(probe_exe, freeze_path, results_dir, work_root):
    probe_exe = Path(probe_exe)
    results_dir = Path(results_dir)
    work_root = Path(work_root)
    freeze_path = Path(freeze_path)
    total_start = time.monotonic()
    freeze, problems = verify_freeze(freeze_path, probe_exe, results_dir)
    if problems:
        for problem in problems:
            print(f"ABORT preflight: {problem}")
        return 2
    try:
        refuse_if_finalized(results_dir)
    except FinalizationError as exc:
        print(f"ABORT {exc}")
        return 2
    if results_dir.exists() and any(results_dir.iterdir()):
        print(f"ABORT results dir not empty (single-run root): {results_dir}")
        return 2
    results_dir.mkdir(parents=True, exist_ok=True)
    planned = build_main_commands(probe_exe, results_dir)
    freeze_sha = sha256_file(freeze_path)
    append_stage_record(results_dir,
                        {"stage": "preflight", "freezeSha256": freeze_sha,
                         "probeSha256": sha256_file(probe_exe)},
                        expected_sequence=STAGE_SEQUENCE)

    launches = {}
    for run, cmd in zip(MAIN_RUNS, planned):
        for path in (cmd[cmd.index("--out") + 1], cmd[cmd.index("--texel-csv") + 1]):
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        proc, elapsed = launch(cmd, cwd=work_root, tmp_dir=work_root / "tmp")
        label = run["label"]
        launches[label] = {"returnCode": proc.returncode, "seconds": elapsed}
        if proc.returncode != 0:
            print(f"ABORT run {label} rc={proc.returncode} stderr={proc.stderr.strip()[:2000]}")
            return 3
        out_json = Path(cmd[cmd.index("--out") + 1])
        texel_csv = Path(cmd[cmd.index("--texel-csv") + 1])
        append_stage_record(results_dir,
                            {"stage": f"run:{label}", "seconds": elapsed,
                             "outSha256": sha256_file(out_json),
                             "csvSha256": sha256_file(texel_csv)},
                            expected_sequence=STAGE_SEQUENCE)

    captures = {}
    runs_data_by_mesh = {}
    rows_by_mesh = {}
    diags_by_mesh = {}
    for run in MAIN_RUNS:
        out_json = results_dir / run["capture"] / f"{run['label']}.json"
        texel_csv = results_dir / run["capture"] / f"{run['label']}.texels.csv"
        data = strict_loads(out_json.read_text(encoding="utf-8"))
        rows, diags = read_texel_csv(texel_csv)
        problems = check_run(data) + compare_csv_to_json(rows, data)
        entry = summarize_run(data, problems)
        entry["runLabel"] = run["label"]
        entry["capture"] = run["capture"]
        entry["rig"] = run["rig"]
        entry["fnDepthDetail"] = fn_depth_detail(rows)
        entry["fnNormal"] = fn_normal_analysis(rows, diags)
        captures[run["label"]] = entry
        runs_data_by_mesh.setdefault(run["capture"], {})[run["rig"]] = data
        rows_by_mesh.setdefault(run["capture"], {})[run["rig"]] = rows
        diags_by_mesh.setdefault(run["capture"], {})[run["rig"]] = diags

    mesh_analysis = {}
    fatal = False
    for capture in ("ordinary", "thingap"):
        analysis = analyze_paired_mesh(capture, runs_data_by_mesh[capture],
                                       rows_by_mesh[capture], diags_by_mesh[capture])
        mesh_analysis[capture] = analysis
        if analysis["problems"]:
            fatal = True
            for rig in ("sphere", "doublecone"):
                label = f"{capture}-{rig}"
                captures[label]["conservationProblems"] = (
                    captures[label]["conservationProblems"] + analysis["problems"])
                captures[label]["label"] = "RECORDS_INSUFFICIENT"
        sphere_summary = captures[f"{capture}-sphere"]
        sphere_gates = analysis["gates"]["perRig"]["sphere"]
        outcome = (support_outcome(sphere_summary, sphere_gates)
                   if not analysis["problems"] else "RECORDS_INSUFFICIENT")
        analysis["supportOutcomeSphere"] = outcome
        captures[f"{capture}-sphere"]["meshSupportOutcome"] = outcome
        captures[f"{capture}-sphere"]["pairedMeshProblems"] = analysis["problems"]
        captures[f"{capture}-sphere"]["componentGates"] = analysis["gates"]
        dc_summary = captures[f"{capture}-doublecone"]
        dc_gates = analysis["gates"]["perRig"]["doublecone"]
        dc_outcome = (doublecone_outcome(dc_summary, dc_gates)
                      if not analysis["problems"] else "RECORDS_INSUFFICIENT")
        analysis["supportOutcomeDoublecone"] = dc_outcome
        dc_entry = captures[f"{capture}-doublecone"]
        dc_entry["meshSupportOutcome"] = dc_outcome
        dc_entry["pairedMeshProblems"] = analysis["problems"]
        dc_entry["componentGates"] = analysis["gates"]
        dc_entry["pairedVsSphere"] = analysis["pairedVsSphere"].get("doublecone", {})
    for entry in captures.values():
        if entry["conservationProblems"] or entry["label"] in (
                "PARITY_FAIL", "RAY_VALIDATION_FAIL", "RECORDS_INSUFFICIENT"):
            fatal = True

    decision, decision_detail = decision_rule(
        {cap: mesh_analysis[cap]["fnNormal"]["sphere"] for cap in ("ordinary", "thingap")})

    summary = {
        "schema": "w100-main-v1",
        "freezeSha256": freeze_sha,
        "normalDiagnosticDecision": decision,
        "normalDiagnosticDecisionDetail": decision_detail,
        "captures": captures,
        "meshAnalysis": {
            cap: {
                "problems": a["problems"],
                "supportOutcomeSphere": a["supportOutcomeSphere"],
                "supportOutcomeDoublecone": a["supportOutcomeDoublecone"],
                "gates": a["gates"],
                "fnDepthDetail": a["fnDepthDetail"],
                "fnNormal": a["fnNormal"],
                "pairedVsSphere": a["pairedVsSphere"],
            } for cap, a in mesh_analysis.items()
        },
        "launches": launches,
        "totalSeconds": time.monotonic() - total_start,
    }
    summary_path = results_dir / "summary.json"
    summary_sha = write_strict_json_exclusive(summary_path, summary)
    append_stage_record(results_dir,
                        {"stage": "analyze", "summarySha256": summary_sha},
                        expected_sequence=STAGE_SEQUENCE)
    final_record = {
        "stage": "finalize",
        "summarySha256": summary_sha,
        "labels": {label: entry["label"] for label, entry in captures.items()},
        "meshSupport": {cap: a["supportOutcomeSphere"] for cap, a in mesh_analysis.items()},
        "meshSupportDoublecone": {cap: a["supportOutcomeDoublecone"]
                                  for cap, a in mesh_analysis.items()},
        "normalDiagnosticDecision": decision,
        "fatal": fatal,
    }
    result = finalize_results(results_dir, final_record, expected_stage_sequence=STAGE_SEQUENCE)
    print(f"[w100 main] labels={final_record['labels']} fatal={fatal}")
    print(f"[w100 main] meshSupport={final_record['meshSupport']}")
    print(f"[w100 main] meshSupportDoublecone={final_record['meshSupportDoublecone']}")
    print(f"[w100 main] normalDiagnosticDecision={decision}")
    print(f"[w100 main] manifestSha256={result['manifestSha256']} entries={result['entries']}")
    print(f"[w100 main] totalSeconds={summary['totalSeconds']:.3f}")
    return 1 if fatal else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", required=True)
    ap.add_argument("--freeze", default="")
    ap.add_argument("--results-dir", default="")
    ap.add_argument("--work-root", default="")
    ap.add_argument("--fixtures-dir", default="")
    ap.add_argument("--dev-summary", default="")
    ap.add_argument("--dev-controls", action="store_true")
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    if args.verify_only:
        if not args.results_dir:
            print("ABORT --verify-only needs --results-dir")
            return 2
        try:
            result = verify_manifest(Path(args.results_dir))
            records = read_stage_records(Path(args.results_dir))
        except Exception as exc:
            print(f"VERIFY FAIL: {exc}")
            return 1
        print(f"[w100 verify] entries={result['verified']} stages={[r['stage'] for r in records]}")
        print(f"[w100 verify] manifestSha256={sha256_file(Path(args.results_dir) / 'SHA256SUMS')}")
        return 0

    if args.dev_controls:
        if not args.fixtures_dir or not args.dev_summary or not args.work_root:
            print("ABORT --dev-controls needs --fixtures-dir --dev-summary --work-root")
            return 2
        return run_dev_controls(args.probe, args.fixtures_dir, args.dev_summary, args.work_root)

    if not args.freeze or not args.results_dir:
        print("ABORT main/preflight needs --freeze --results-dir")
        return 2
    if args.preflight_only:
        _freeze, problems = verify_freeze(Path(args.freeze), Path(args.probe), Path(args.results_dir))
        if problems:
            for problem in problems:
                print(f"PREFLIGHT FAIL: {problem}")
            return 2
        print("[w100 preflight] PASS (zero launches)")
        return 0
    return run_main(args.probe, Path(args.freeze), Path(args.results_dir),
                    Path(args.work_root) if args.work_root else Path(args.results_dir).parent)


if __name__ == "__main__":
    raise SystemExit(main())
