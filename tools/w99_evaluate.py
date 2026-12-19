#!/usr/bin/env python3
"""W99 evaluator (evaluation only).

Modes:
  --dev-controls   miniature analytic controls (selftest + paired/single
                   fixtures, brute-stride 1), strict summary, exit 0 iff
                   all preregistered control gates pass. Run BEFORE the
                   main freeze; a failure is a harness defect to fix in
                   tools/w99_* only and disclose.
  --preflight-only verify FREEZE.json hashes/commands, zero launches.
  (main)           verify freeze, append stages, launch the six frozen
                   paired probe runs (2 meshes x yring/zring/sphere on
                   one fixed geometry-only atlas), recount every texel
                   CSV, verify paired keys, analyze, strict-finalize
                   with the W88 module (reused by reference, unedited).
  --verify-only    fresh-process W88 manifest verification.

Cross-tab identities are counted directly (valid x paintableGeom x
paintableInterp for ALL texels) and recounted from the CSVs; the W98
omission of notvalid_not_geom_interp texels is a tested red case.
Nothing is deleted. Results/freeze roots must be fresh W99 roots.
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
    TOOLS / "w99_make_fixtures.py",
    TOOLS / "w99_freeze.py",
    TOOLS / "w99_evaluate.py",
    TOOLS / "w99_test.py",
    TOOLS / "w99_integration" / "CMakeLists.txt",
    TOOLS / "w99_integration" / "w99_probe.cpp",
    TOOLS / "w99_integration" / "README.md",
    TOOLS / "w88_verdict.py",
    TOOLS / "w66_integration" / "CMakeLists.txt",
    TOOLS / "w65_integration" / "CMakeLists.txt",
    DOCS / "w99_preregistration.md",
]

G_BUCKETS = ["G_behind_all", "G_frustum_all", "G_facing_geom_all", "G_occluded_all_facing"]
FN_BUCKETS = ["FN_normal", "FN_depth", "FN_meshray", "FN_sampling", "FN_other"]
ALL_BUCKETS = G_BUCKETS + FN_BUCKETS

# Eight directly-counted cross-tab cells (valid x geom x interp).
CROSSTAB_CELLS = [
    "notvalid_not_geom_not_interp",
    "notvalid_not_geom_interp",
    "notvalid_geom_not_interp",
    "notvalid_geom_interp",
    "valid_not_geom_not_interp",
    "valid_not_geom_interp",
    "valid_geom_not_interp",
    "valid_geom_interp",
]

# Frozen main matrix (preregistration): label, capture, rig. Equal budget:
# 24 views, elevation +40deg (rings), common azimuth phase 37deg, one
# fixed geometry-only atlas (target 131072 covered texels) for every rig.
MAIN_RUNS = [
    {"label": "ordinary-yring", "capture": "ordinary", "rig": "yring", "views": 24},
    {"label": "ordinary-zring", "capture": "ordinary", "rig": "zring", "views": 24},
    {"label": "ordinary-sphere", "capture": "ordinary", "rig": "sphere", "views": 24},
    {"label": "thingap-yring", "capture": "thingap", "rig": "yring", "views": 24},
    {"label": "thingap-zring", "capture": "thingap", "rig": "zring", "views": 24},
    {"label": "thingap-sphere", "capture": "thingap", "rig": "sphere", "views": 24},
]

STAGE_SEQUENCE = ["preflight"] + [f"run:{r['label']}" for r in MAIN_RUNS] + ["analyze", "finalize"]

IMAGE_SIZE = 512
COVERAGE_FRACTION = 0.7
DISTANCE_FACTOR = 3.0
CELLS_PER_UNIT = 8.0
ATLAS_CAP = 2048
GUTTER = 4
ELEVATION_DEG = 40.0
AZIMUTH_PHASE_DEG = 37.0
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
]
# Column indices in CSV_HEADER.
COL = {name: i for i, name in enumerate(CSV_HEADER)}
KEY_COLS = CSV_HEADER[:10]  # x,y,slot,source_triangle,chart,component,area,world xyz


def geometry_texels_per_unit(total_area, target=TARGET_COVERED_TEXELS):
    """Geometry-only atlas density (python mirror of the probe formula)."""
    if not (total_area > 0) or not (target > 0):
        raise ValueError("geometry density needs positive area and target")
    return math.sqrt(target / total_area)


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


def _close(a, b, tol=1e-6):
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


# ---------------------------------------------------------------- CSV rows
# Row tuple: (key_raw_tuple10, valid, geom, interp, status, attribution,
#             component_id, area, depth_excess_min, facing_geom_views)
def read_texel_csv(path):
    rows = []
    with open(path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if header != CSV_HEADER:
            raise ValueError(f"csv header mismatch in {path}: {header!r}")
        for lno, raw in enumerate(reader, start=2):
            if len(raw) != len(CSV_HEADER):
                raise ValueError(f"{path}:{lno}: field count {len(raw)}")
            try:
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
            except ValueError as exc:
                raise ValueError(f"{path}:{lno}: unparsable field: {exc}")
    return rows


def row_key(row):
    return row[0]


def recount_rows(rows):
    """Direct recount from CSV rows; no identity is assumed."""
    crosstab = {name: {"count": 0, "area": 0.0} for name in CROSSTAB_CELLS}
    status_counts = Counter()
    attribution_counts = Counter()
    per_component = {}
    paint_geom = 0
    paint_interp = 0
    for row in rows:
        _key, valid, geom, interp, status, attribution, comp, area, _exc, _fg = row
        cell = ("valid" if valid else "notvalid") + ("_geom" if geom else "_not_geom") + \
               ("_interp" if interp else "_not_interp")
        # Cell names use not_geom/not_interp spelling in both branches.
        cell = cell.replace("_geom_not", "_geom_not").replace("_not_geom", "_not_geom")
        if cell not in crosstab:
            # Build the canonical name explicitly to avoid spelling drift.
            cell = "_".join([
                "valid" if valid else "notvalid",
                "geom" if geom else "not_geom",
                "interp" if interp else "not_interp",
            ])
        crosstab[cell]["count"] += 1
        crosstab[cell]["area"] += area
        status_counts[status] += 1
        attribution_counts[attribution] += 1
        if geom:
            paint_geom += 1
        if interp:
            paint_interp += 1
        entry = per_component.setdefault(comp, {
            "covered": 0, "valid": 0, "gutter_only": 0, "neither": 0,
            "area_covered": 0.0, "area_valid": 0.0, "area_neither": 0.0})
        entry["covered"] += 1
        entry["area_covered"] += area
        if status == "valid":
            entry["valid"] += 1
            entry["area_valid"] += area
        elif status == "gutter_only":
            entry["gutter_only"] += 1
        elif status == "neither":
            entry["neither"] += 1
            entry["area_neither"] += area
    return {
        "covered": len(rows),
        "crosstab": crosstab,
        "statusCounts": dict(status_counts),
        "attributionCounts": dict(attribution_counts),
        "paintableGeomCovered": paint_geom,
        "paintableInterpCovered": paint_interp,
        "perComponent": per_component,
    }


def check_paired_rows(rows_a, rows_b, label_a="a", label_b="b"):
    """Paired identity gate over in-memory rows (red-testable)."""
    problems = []
    if len(rows_a) != len(rows_b):
        problems.append(f"paired length mismatch {label_a}={len(rows_a)} {label_b}={len(rows_b)}")
    for tag, rows in ((label_a, rows_a), (label_b, rows_b)):
        keys = [row_key(r) for r in rows]
        if len(set(keys)) != len(keys):
            problems.append(f"duplicate texel keys in {tag}")
    mismatches = 0
    first = None
    for idx, (ra, rb) in enumerate(zip(rows_a, rows_b)):
        if row_key(ra) != row_key(rb):
            mismatches += 1
            if first is None:
                first = (idx, row_key(ra), row_key(rb))
    if mismatches:
        problems.append(
            f"paired key/position/area mismatch {label_a} vs {label_b}: "
            f"{mismatches} rows, first at index {first[0]}: {first[1]} != {first[2]}")
    return problems


def paired_analysis(rows_sphere, rows_ring):
    """Paired losses/recoveries vs sphere. Caller must have verified keys."""
    both_valid = 0
    both_notvalid = 0
    losses = 0          # sphere valid, ring not-valid
    recoveries = 0      # ring valid, sphere not-valid
    losses_area = 0.0
    recoveries_area = 0.0
    losses_by_ring_attr = {}
    recoveries_by_sphere_attr = {}
    losses_by_component = {}
    recoveries_by_component = {}
    losses_by_component_attr = {}
    ring_fn_depth_sphere_valid = 0
    ring_fn_depth_sphere_notvalid = 0
    sphere_fn_depth_ring_valid = 0
    sphere_fn_depth_ring_notvalid = 0

    def bump(table, key, area):
        entry = table.setdefault(key, {"count": 0, "area": 0.0})
        entry["count"] += 1
        entry["area"] += area

    for rs, rr in zip(rows_sphere, rows_ring):
        comp = rs[6]
        area = rs[7]
        s_valid = bool(rs[1])
        r_valid = bool(rr[1])
        if s_valid and r_valid:
            both_valid += 1
        elif not s_valid and not r_valid:
            both_notvalid += 1
        elif s_valid and not r_valid:
            losses += 1
            losses_area += area
            bump(losses_by_ring_attr, rr[5], area)
            bump(losses_by_component_attr.setdefault(comp, {}), rr[5], area)
            losses_by_component[comp] = losses_by_component.get(comp, 0) + 1
        else:
            recoveries += 1
            recoveries_area += area
            bump(recoveries_by_sphere_attr, rs[5], area)
            recoveries_by_component[comp] = recoveries_by_component.get(comp, 0) + 1
        if rr[5] == "FN_depth":
            if s_valid:
                ring_fn_depth_sphere_valid += 1
            else:
                ring_fn_depth_sphere_notvalid += 1
        if rs[5] == "FN_depth":
            if r_valid:
                sphere_fn_depth_ring_valid += 1
            else:
                sphere_fn_depth_ring_notvalid += 1
    covered = len(rows_sphere)
    sphere_valid = both_valid + losses
    ring_valid = both_valid + recoveries
    return {
        "covered": covered,
        "bothValid": both_valid,
        "bothNotvalid": both_notvalid,
        "lossesSphereValidRingNotvalid": losses,
        "lossesArea": losses_area,
        "recoveriesRingValidSphereNotvalid": recoveries,
        "recoveriesArea": recoveries_area,
        "netSphereMinusRing": sphere_valid - ring_valid,
        "sphereValid": sphere_valid,
        "ringValid": ring_valid,
        "sphereCoverage": (sphere_valid / covered) if covered else 0.0,
        "ringCoverage": (ring_valid / covered) if covered else 0.0,
        "lossesByRingAttribution": losses_by_ring_attr,
        "recoveriesBySphereAttribution": recoveries_by_sphere_attr,
        "lossesByComponent": {str(k): v for k, v in sorted(losses_by_component.items())},
        "recoveriesByComponent": {str(k): v for k, v in sorted(recoveries_by_component.items())},
        "lossesByComponentAttribution": {
            str(k): v for k, v in sorted(losses_by_component_attr.items())},
        "fnDepthOverlap": {
            "ringFnDepthSphereValid": ring_fn_depth_sphere_valid,
            "ringFnDepthSphereNotvalid": ring_fn_depth_sphere_notvalid,
            "sphereFnDepthRingValid": sphere_fn_depth_ring_valid,
            "sphereFnDepthRingNotvalid": sphere_fn_depth_ring_notvalid,
        },
    }


def per_component_gates(rows_by_rig):
    """COMP99 gates from CSV recounts (own-rig denominators)."""
    rigs = {}
    eligible_by_rig = {}
    for rig, rows in rows_by_rig.items():
        recount = recount_rows(rows)
        comps = recount["perComponent"]
        total_area = sum(c["area_covered"] for c in comps.values())
        eligible = {}
        failures = []
        for comp_id in sorted(comps):
            c = comps[comp_id]
            if c["covered"] >= 16:
                frac = c["valid"] / c["covered"] if c["covered"] else 0.0
                area_frac = (c["area_covered"] / total_area) if total_area > 0 else 0.0
                rec = {
                    "component": comp_id,
                    "covered": c["covered"],
                    "valid": c["valid"],
                    "validFraction": frac,
                    "areaCovered": c["area_covered"],
                    "areaFractionCovered": area_frac,
                    "pass99": frac >= 0.99,
                }
                eligible[comp_id] = rec
                if frac < 0.99:
                    failures.append(rec)
        eligible_by_rig[rig] = eligible
        largest_id = None
        largest = None
        for comp_id in sorted(comps):
            c = comps[comp_id]
            if largest is None or c["covered"] > largest["covered"]:
                largest_id = comp_id
                largest = {
                    "component": comp_id,
                    "covered": c["covered"],
                    "valid": c["valid"],
                    "validFraction": (c["valid"] / c["covered"]) if c["covered"] else 0.0,
                    "areaFractionCovered": (c["area_covered"] / total_area) if total_area > 0 else 0.0,
                }
        rigs[rig] = {
            "eligibleGe16": len(eligible),
            "pass99Count": sum(1 for r in eligible.values() if r["pass99"]),
            "fail99Count": len(failures),
            "failures": failures,
            "largestComponent": largest,
        }
    # Common eligible set (fixed-atlas expectation): components eligible
    # in every rig. Reported alongside per-rig eligibility.
    common = None
    for eligible in eligible_by_rig.values():
        keys = set(eligible.keys())
        common = keys if common is None else (common & keys)
    return {
        "perRig": rigs,
        "commonEligibleGe16AcrossRigs": sorted(common) if common else [],
        "commonEligibleCount": len(common) if common else 0,
    }


def fn_depth_detail(rows):
    """CSV-based FN_depth diagnostics (excess bins + components)."""
    hits = [r for r in rows if r[5] == "FN_depth"]
    excesses = sorted(r[8] for r in hits if r[8] > 0)
    bins = {"le_1_05": 0, "1_05_1_10": 0, "1_10_1_25": 0, "gt_1_25": 0, "unknown": 0}
    for r in hits:
        e = r[8]
        if not (e > 0):
            bins["unknown"] += 1
        elif e <= 1.05:
            bins["le_1_05"] += 1
        elif e <= 1.10:
            bins["1_05_1_10"] += 1
        elif e <= 1.25:
            bins["1_10_1_25"] += 1
        else:
            bins["gt_1_25"] += 1
    comps = Counter(r[6] for r in hits)
    return {
        "texels": len(hits),
        "excessBins": bins,
        "excessMedian": statistics.median(excesses) if excesses else 0.0,
        "excessMin": excesses[0] if excesses else 0.0,
        "excessMax": excesses[-1] if excesses else 0.0,
        "byComponent": {str(k): v for k, v in sorted(comps.items())},
    }


def atlas_fingerprint(data):
    atlas = data.get("atlas", {})
    density = data.get("density", {})
    inputs = data.get("inputs", {})
    return (
        atlas.get("width"), atlas.get("height"), atlas.get("requested_width"),
        atlas.get("charts"), atlas.get("texels_per_unit"), atlas.get("coverage"),
        atlas.get("max_distortion"), atlas.get("duplicate_vertices"),
        density.get("geometry_texels_per_unit"), density.get("wanted_texels_per_unit"),
        density.get("geometry_world_area"), inputs.get("target_covered_texels"),
        inputs.get("atlas_cap"), inputs.get("gutter"),
    )


# ------------------------------------------------------------ JSON checks
def check_run(data):
    """Conservation/consistency checks on one probe JSON (corrected IDs)."""
    problems = []
    census = data.get("census", {})
    status = census.get("status", {})
    attribution = census.get("attribution", {})
    crosstab = census.get("crosstab", {})
    covered = census.get("covered_dedup")
    counts = {k: status.get(k, {}).get("count") for k in ("valid", "gutter_only", "neither")}
    if covered is None or any(v is None for v in counts.values()):
        return ["missing census status/covered fields"]
    if counts["valid"] + counts["gutter_only"] + counts["neither"] != covered:
        problems.append("status counts do not sum to covered_dedup")
    not_valid = covered - counts["valid"]
    attr_counts = {k: attribution.get(k, {}).get("count") for k in ALL_BUCKETS}
    if any(v is None for v in attr_counts.values()):
        problems.append("missing attribution buckets")
    elif sum(attr_counts.values()) != not_valid:
        problems.append("attribution counts do not sum to covered-valid")
    # Direct cross-tab conservation (no assumed identity).
    if any(name not in crosstab for name in CROSSTAB_CELLS):
        problems.append("missing cross-tab cells")
        cell_counts = {name: 0 for name in CROSSTAB_CELLS}
        cell_areas = {name: 0.0 for name in CROSSTAB_CELLS}
    else:
        cell_counts = {name: crosstab[name].get("count") for name in CROSSTAB_CELLS}
        cell_areas = {name: crosstab[name].get("area", 0.0) for name in CROSSTAB_CELLS}
        if sum(cell_counts.values()) != covered:
            problems.append("cross-tab counts do not sum to covered_dedup")
        if not _close(sum(cell_areas.values()), census.get("area_weighting", {}).get("covered_area", -1)):
            problems.append("cross-tab areas do not sum to covered_area")
    ceil = census.get("ceilings", {})
    geom_cells = ["notvalid_geom_not_interp", "notvalid_geom_interp",
                  "valid_geom_not_interp", "valid_geom_interp"]
    interp_cells = ["notvalid_not_geom_interp", "notvalid_geom_interp",
                    "valid_not_geom_interp", "valid_geom_interp"]
    if ceil.get("paintable_geom_covered") != sum(cell_counts[n] for n in geom_cells):
        problems.append("paintable_geom_covered != directly counted geom cells")
    if ceil.get("paintable_interp_covered") != sum(cell_counts[n] for n in interp_cells):
        problems.append("paintable_interp_covered != directly counted interp cells "
                        "(W98 omission cell notvalid_not_geom_interp must be included)")
    if ceil.get("painted_but_not_geom") != (
            cell_counts["valid_not_geom_not_interp"] + cell_counts["valid_not_geom_interp"]):
        problems.append("painted_but_not_geom != valid_not_geom cells")
    if ceil.get("painted_but_not_interp") != (
            cell_counts["valid_not_geom_not_interp"] + cell_counts["valid_geom_not_interp"]):
        problems.append("painted_but_not_interp != valid_not_interp cells")
    if all(v is not None for v in attr_counts.values()):
        fn_sum = sum(attr_counts.get(k, 0) for k in FN_BUCKETS)
        g_sum = sum(attr_counts.get(k, 0) for k in G_BUCKETS)
        if fn_sum != cell_counts["notvalid_geom_not_interp"] + cell_counts["notvalid_geom_interp"]:
            problems.append("FN sum != notvalid_geom cells")
        if attr_counts.get("FN_normal") != cell_counts["notvalid_geom_not_interp"]:
            problems.append("FN_normal != notvalid_geom_not_interp cell")
        if g_sum != cell_counts["notvalid_not_geom_not_interp"] + cell_counts["notvalid_not_geom_interp"]:
            problems.append("G sum != notvalid_not_geom cells (incl. interp-paintable G cell)")
    areas = {k: status.get(k, {}).get("area") for k in ("valid", "gutter_only", "neither")}
    if all(v is not None for v in areas.values()):
        total_area = sum(areas.values())
        if not _close(total_area, census.get("area_weighting", {}).get("covered_area", -1)):
            problems.append("status areas do not sum to covered_area")
        attr_area = sum(attribution.get(k, {}).get("area", 0.0) for k in ALL_BUCKETS)
        if not _close(attr_area, areas["gutter_only"] + areas["neither"]):
            problems.append("attribution areas do not sum to not-valid area")
    bake = data.get("bake", {})
    tex_counts = data.get("texture_counts", {})
    if bake.get("valid_texels") != tex_counts.get("valid_only", 0) + tex_counts.get("both", 0):
        problems.append("bake valid_texels != texture valid total")
    if bake.get("no_view_texels") != counts["gutter_only"] + counts["neither"]:
        problems.append("bake no_view_texels != covered not-valid (dedup census)")
    components = census.get("components", [])
    if sum(c.get("covered", 0) for c in components) != covered:
        problems.append("per-component covered does not sum to covered_dedup")
    if sum(c.get("valid", 0) for c in components) != counts["valid"]:
        problems.append("per-component valid does not sum to status valid")
    if sum(c.get("neither", 0) for c in components) != counts["neither"]:
        problems.append("per-component neither does not sum to status neither")
    for bucket in ALL_BUCKETS:
        comp_sum = sum(c.get("attribution", {}).get(bucket, {}).get("count", 0) for c in components)
        if comp_sum != attr_counts.get(bucket):
            problems.append(f"per-component attribution[{bucket}] mismatch")
            break
    return problems


def compare_csv_to_json(rows, data):
    """Independent CSV recount vs probe JSON (counts exact, areas tolerant)."""
    problems = []
    census = data.get("census", {})
    recount = recount_rows(rows)
    covered = census.get("covered_dedup")
    if recount["covered"] != covered:
        problems.append(f"csv rows {recount['covered']} != covered_dedup {covered}")
    status = census.get("status", {})
    for key in ("valid", "gutter_only", "neither"):
        if recount["statusCounts"].get(key, 0) != status.get(key, {}).get("count"):
            problems.append(f"csv status[{key}] != json")
    attribution = census.get("attribution", {})
    for bucket in ALL_BUCKETS:
        if recount["attributionCounts"].get(bucket, 0) != attribution.get(bucket, {}).get("count"):
            problems.append(f"csv attribution[{bucket}] != json")
    crosstab = census.get("crosstab", {})
    for name in CROSSTAB_CELLS:
        if name not in crosstab:
            continue
        if recount["crosstab"][name]["count"] != crosstab[name].get("count"):
            problems.append(f"csv crosstab[{name}] count != json")
        elif not _close(recount["crosstab"][name]["area"], crosstab[name].get("area", 0.0), tol=1e-5):
            problems.append(f"csv crosstab[{name}] area != json")
    if recount["paintableGeomCovered"] != census.get("ceilings", {}).get("paintable_geom_covered"):
        problems.append("csv paintableGeom != json ceilings")
    if recount["paintableInterpCovered"] != census.get("ceilings", {}).get("paintable_interp_covered"):
        problems.append("csv paintableInterp != json ceilings")
    json_comps = {c.get("census_id"): c for c in census.get("components", [])}
    for comp_id, entry in recount["perComponent"].items():
        jc = json_comps.get(comp_id)
        if jc is None:
            problems.append(f"csv component {comp_id} absent from json components")
            continue
        if entry["covered"] != jc.get("covered") or entry["valid"] != jc.get("valid") \
                or entry["neither"] != jc.get("neither") or entry["gutter_only"] != jc.get("gutter_only"):
            problems.append(f"csv component {comp_id} counts != json")
    return problems


def capture_label(data, problems):
    if problems:
        return "RECORDS_INSUFFICIENT"
    census = data["census"]
    parity = census.get("parity", {})
    if (parity.get("mismatch_pred_painted_invalid", 0) > 0
            or parity.get("mismatch_pred_unpainted_valid", 0) > 0
            or parity.get("source_not_visible", 0) > 0):
        return "PARITY_FAIL"
    if census.get("ray_validation", {}).get("mismatches", 0) > 0:
        return "RAY_VALIDATION_FAIL"
    attribution = census["attribution"]
    not_valid = census["covered_dedup"] - census["status"]["valid"]["count"]
    if not_valid == 0:
        return "NO_UNPAINTED"
    g_share = sum(attribution[k]["count"] for k in G_BUCKETS) / not_valid
    fn_share = sum(attribution[k]["count"] for k in FN_BUCKETS) / not_valid
    if g_share >= 0.5:
        return "UNSUPPORTED_GEOMETRY_DOMINANT"
    if fn_share >= 0.5:
        return "FALSE_NEGATIVE_DOMINANT"
    return "MIXED"


def summarize_run(data, problems):
    census = data["census"]
    status = census["status"]
    attribution = census["attribution"]
    covered = census["covered_dedup"]
    valid = status["valid"]["count"]
    not_valid = covered - valid
    metrics = data.get("metrics", {})
    valid_area = status["valid"]["area"]
    covered_area = census.get("area_weighting", {}).get("covered_area", 0.0)
    return {
        "label": capture_label(data, problems),
        "conservationProblems": problems,
        "coveredDedup": covered,
        "valid": valid,
        "gutterOnlyCovered": status["gutter_only"]["count"],
        "neither": status["neither"]["count"],
        "notValid": not_valid,
        "validFractionDedup": (valid / covered) if covered else 0.0,
        "validAreaFraction": (valid_area / covered_area) if covered_area else 0.0,
        "metricsTriangleTexels": metrics.get("triangle_texels"),
        "metricsObservedTexels": metrics.get("observed_texels"),
        "metricsCoverageFraction": metrics.get("coverage_fraction_of_texels_inside_triangles"),
        "metricsMinusDedup": (metrics.get("triangle_texels", 0) - covered)
        if isinstance(metrics.get("triangle_texels"), int) else None,
        "attributionCounts": {k: attribution[k]["count"] for k in ALL_BUCKETS},
        "attributionAreas": {k: attribution[k]["area"] for k in ALL_BUCKETS},
        "gShareOfNotValid": (sum(attribution[k]["count"] for k in G_BUCKETS) / not_valid) if not_valid else 0.0,
        "fnShareOfNotValid": (sum(attribution[k]["count"] for k in FN_BUCKETS) / not_valid) if not_valid else 0.0,
        "crosstab": census.get("crosstab", {}),
        "fnDepthProbe": census.get("fn_depth", {}),
        "ceilings": census.get("ceilings", {}),
        "areaWeighting": census.get("area_weighting", {}),
        "concentration": census.get("concentration", {}),
        "parity": census.get("parity", {}),
        "rayValidation": census.get("ray_validation", {}),
        "firstReasonUnpaintedPerView": census.get("first_reason_unpainted_per_view", {}),
        "normals": census.get("normals", {}),
        "bake": data.get("bake", {}),
        "atlas": data.get("atlas", {}),
        "density": data.get("density", {}),
        "inputs": data.get("inputs", {}),
        "views": data.get("views", []),
        "largestComponent": (census.get("components") or [None])[0],
    }


def support_outcome(sphere_summary, sphere_gates):
    """Pre-registered descriptive support-alone outcome for the sphere rig."""
    global99 = sphere_summary["validFractionDedup"] >= 0.99 and sphere_summary["validAreaFraction"] >= 0.99
    comp_all = (sphere_gates["eligibleGe16"] > 0
                and sphere_gates["fail99Count"] == 0)
    # No eligible components is not a component pass on this evidence.
    if global99 and comp_all:
        return "SUPPORT_CLOSES_GLOBAL_AND_PER_COMPONENT"
    if global99:
        return "SUPPORT_CLOSES_GLOBAL_NOT_PER_COMPONENT"
    return "SUPPORT_DOES_NOT_CLOSE_GLOBAL"


# --------------------------------------------------------------- dev controls
DEV_RUNS = []
for _fixture in ("front_plate", "closed_sphere", "closed_sphere_flipped_normals", "open_cup"):
    for _rig in ("yring", "zring", "sphere"):
        DEV_RUNS.append({"fixture": _fixture, "rig": _rig, "views": 24})
DEV_RUNS.append({"fixture": "occluded_plate", "rig": "single", "views": 1, "dir": "0,0,1"})
DEV_RUNS.append({"fixture": "flipped_normal_plate", "rig": "single", "views": 1, "dir": "0,0,1"})

PAIRED_FIXTURES = ("front_plate", "closed_sphere", "closed_sphere_flipped_normals", "open_cup")


def control_expectations(fixture, runs_by_rig, paired):
    """Returns (ok, reasons) against the preregistered known answers.

    runs_by_rig: rig -> {"data":..., "rows":..., "summary":..., "problems": [...]}
    paired: rig -> paired_analysis vs sphere (paired fixtures only).
    """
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

    if fixture == "front_plate":
        for rig in ("yring", "zring", "sphere"):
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
        for rig in ("yring", "zring"):
            losses = paired[rig]["lossesSphereValidRingNotvalid"]
            facing = paired[rig]["lossesByRingAttribution"].get(
                "G_facing_geom_all", {"count": 0})["count"]
            occluded = paired[rig]["lossesByRingAttribution"].get(
                "G_occluded_all_facing", {"count": 0})["count"]
            if losses <= 0.10 * covered:
                reasons.append(f"{rig}: losses vs sphere {losses} <= 10% covered")
            if losses == 0 or facing < 0.95 * losses:
                reasons.append(f"{rig}: G_facing losses {facing} < 95% of losses {losses}")
            if occluded != 0:
                reasons.append(f"{rig}: G_occluded losses {occluded} != 0 (convex control)")
    elif fixture == "closed_sphere_flipped_normals":
        for rig in ("yring", "zring", "sphere"):
            if frac(rig) > 0.02:
                reasons.append(f"{rig}: painted fraction {frac(rig):.4f} > 0.02")
            fnn = runs_by_rig[rig]["summary"]["attributionCounts"]["FN_normal"]
            if rig == "sphere":
                if notvalid(rig) == 0 or fnn < 0.95 * notvalid(rig):
                    reasons.append("sphere: FN_normal < 95% of not-valid")
            else:
                facing = runs_by_rig[rig]["summary"]["attributionCounts"]["G_facing_geom_all"]
                if notvalid(rig) == 0 or fnn < 0.60 * notvalid(rig) or fnn <= facing:
                    reasons.append(
                        f"{rig}: FN_normal {fnn} not >=60% of not-valid or not > G_facing {facing}")
    elif fixture == "open_cup":
        recount_sphere = recount_rows(runs_by_rig["sphere"]["rows"])
        back = recount_sphere["perComponent"].get(0)
        if back is None or back["covered"] == 0:
            reasons.append("sphere: back-wall component 0 missing/empty")
        elif back["valid"] / back["covered"] <= 0.20:
            reasons.append(
                f"sphere: back-wall valid fraction {back['valid']/back['covered']:.4f} <= 0.20")
        losses_comp = paired["zring"]["lossesByComponentAttribution"].get("0", {})
        total = sum(v["count"] for v in losses_comp.values())
        occluded = losses_comp.get("G_occluded_all_facing", {"count": 0})["count"]
        if total <= 0:
            reasons.append("zring: no back-wall losses vs sphere")
        elif occluded < 0.95 * total:
            reasons.append(f"zring: back-wall G_occluded losses {occluded} < 95% of {total}")
    elif fixture == "occluded_plate":
        run = runs_by_rig["single"]
        if notvalid("single") <= 0:
            reasons.append("expected unpainted texels, got none")
        ac = run["summary"]["attributionCounts"]
        occ = ac["G_occluded_all_facing"]
        if occ <= 0:
            reasons.append("G_occluded_all_facing == 0")
        for bucket in ALL_BUCKETS:
            if bucket != "G_occluded_all_facing" and ac[bucket] > occ:
                reasons.append(f"G_occluded not plurality: {bucket} larger")
        recount = recount_rows(run["rows"])
        occluder = recount["perComponent"].get(1)
        if occluder is not None and occluder["neither"] != 0:
            reasons.append("occluder component has neither texels")
    elif fixture == "flipped_normal_plate":
        run = runs_by_rig["single"]
        if run["summary"]["valid"] != 0:
            reasons.append(f"painted {run['summary']['valid']} != 0")
        if run["summary"]["attributionCounts"]["FN_normal"] != notvalid("single"):
            reasons.append("FN_normal != all not-valid")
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
    results = {"schema": "w99-dev-controls-v1", "runs": {}, "paired": {}, "timings": {}}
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
                "rows": [], "summary": {"coveredDedup": 0, "validFractionDedup": 0.0,
                                        "valid": 0, "notValid": 0,
                                        "attributionCounts": {k: 0 for k in ALL_BUCKETS}},
                "problems": [f"launch failed rc={proc.returncode}"]}
            continue
        data = strict_loads(out_json.read_text(encoding="utf-8"))
        rows = read_texel_csv(texel_csv)
        problems = check_run(data) + compare_csv_to_json(rows, data)
        entry = summarize_run(data, problems)
        entry.update({"fixture": fixture, "rig": rig, "seconds": elapsed,
                      "csvProblems": problems})
        results["runs"][tag] = entry
        by_fixture.setdefault(fixture, {})[rig] = {
            "data": data, "rows": rows, "summary": entry, "problems": problems}

    for fixture, runs_by_rig in by_fixture.items():
        paired = {}
        paired_problems = []
        if fixture in PAIRED_FIXTURES and "sphere" in runs_by_rig:
            sphere_rows = runs_by_rig["sphere"]["rows"]
            for rig in ("yring", "zring"):
                if rig not in runs_by_rig:
                    continue
                aps = check_paired_rows(sphere_rows, runs_by_rig[rig]["rows"], "sphere", rig)
                fps = atlas_fingerprint(runs_by_rig["sphere"]["data"]) != \
                    atlas_fingerprint(runs_by_rig[rig]["data"])
                if fps:
                    aps = aps + [f"atlas fingerprint mismatch sphere vs {rig}"]
                paired_problems.extend(aps)
                if not aps:
                    paired[rig] = paired_analysis(sphere_rows, runs_by_rig[rig]["rows"])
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
    print(f"[w99 dev-controls] allOk={all_ok} summarySha256={sha} out={out_summary}")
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
    except Exception as exc:  # strict parse failure is a freeze failure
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


def analyze_paired_mesh(capture, runs_data, rows_by_rig):
    """Atlas/paired-key verification + paired analysis + gates for one mesh."""
    problems = []
    rigs = ["yring", "zring", "sphere"]
    fingerprints = {rig: atlas_fingerprint(runs_data[rig]) for rig in rigs}
    if len(set(fingerprints.values())) != 1:
        problems.append(f"atlas fingerprint mismatch across rigs for {capture}: {fingerprints}")
    paired_vs_sphere = {}
    for rig in ("yring", "zring"):
        aps = check_paired_rows(rows_by_rig["sphere"], rows_by_rig[rig], "sphere", rig)
        problems.extend(aps)
        if not aps:
            paired_vs_sphere[rig] = paired_analysis(rows_by_rig["sphere"], rows_by_rig[rig])
    aps_yz = check_paired_rows(rows_by_rig["yring"], rows_by_rig["zring"], "yring", "zring")
    problems.extend(aps_yz)
    gates = per_component_gates(rows_by_rig)
    fn_depth = {rig: fn_depth_detail(rows_by_rig[rig]) for rig in rigs}
    return {
        "problems": problems,
        "pairedVsSphere": paired_vs_sphere,
        "gates": gates,
        "fnDepthDetail": fn_depth,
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
    per_run_problems = {}
    for run in MAIN_RUNS:
        out_json = results_dir / run["capture"] / f"{run['label']}.json"
        texel_csv = results_dir / run["capture"] / f"{run['label']}.texels.csv"
        data = strict_loads(out_json.read_text(encoding="utf-8"))
        rows = read_texel_csv(texel_csv)
        problems = check_run(data) + compare_csv_to_json(rows, data)
        per_run_problems[run["label"]] = problems
        entry = summarize_run(data, problems)
        entry["runLabel"] = run["label"]
        entry["capture"] = run["capture"]
        entry["rig"] = run["rig"]
        entry["fnDepthDetail"] = fn_depth_detail(rows)
        captures[run["label"]] = entry
        runs_data_by_mesh.setdefault(run["capture"], {})[run["rig"]] = data
        rows_by_mesh.setdefault(run["capture"], {})[run["rig"]] = rows

    mesh_analysis = {}
    fatal = False
    for capture in ("ordinary", "thingap"):
        analysis = analyze_paired_mesh(capture, runs_data_by_mesh[capture], rows_by_mesh[capture])
        mesh_analysis[capture] = analysis
        if analysis["problems"]:
            fatal = True
            for rig in ("yring", "zring", "sphere"):
                label = f"{capture}-{rig}"
                captures[label]["conservationProblems"] = (
                    captures[label]["conservationProblems"] + analysis["problems"])
                captures[label]["label"] = "RECORDS_INSUFFICIENT"
        # Attach paired/gate/support evidence to each capture of the mesh.
        sphere_summary = captures[f"{capture}-sphere"]
        sphere_gates = analysis["gates"]["perRig"]["sphere"]
        outcome = (support_outcome(sphere_summary, sphere_gates)
                   if not analysis["problems"] else "RECORDS_INSUFFICIENT")
        analysis["supportOutcomeSphere"] = outcome
        captures[f"{capture}-sphere"]["meshSupportOutcome"] = outcome
        captures[f"{capture}-sphere"]["pairedMeshProblems"] = analysis["problems"]
        captures[f"{capture}-sphere"]["componentGates"] = analysis["gates"]
        for rig in ("yring", "zring"):
            entry = captures[f"{capture}-{rig}"]
            entry["pairedVsSphere"] = analysis["pairedVsSphere"].get(rig, {})
            entry["pairedMeshProblems"] = analysis["problems"]
            entry["componentGates"] = analysis["gates"]
            entry["fnDepthOverlapVsSphere"] = (
                analysis["pairedVsSphere"].get(rig, {}).get("fnDepthOverlap", {}))
    for entry in captures.values():
        if entry["conservationProblems"] or entry["label"] in (
                "PARITY_FAIL", "RAY_VALIDATION_FAIL", "RECORDS_INSUFFICIENT"):
            fatal = True

    summary = {
        "schema": "w99-main-v1",
        "freezeSha256": freeze_sha,
        "captures": captures,
        "meshAnalysis": {
            cap: {
                "problems": a["problems"],
                "supportOutcomeSphere": a["supportOutcomeSphere"],
                "gates": a["gates"],
                "fnDepthDetail": a["fnDepthDetail"],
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
        "fatal": fatal,
    }
    result = finalize_results(results_dir, final_record, expected_stage_sequence=STAGE_SEQUENCE)
    print(f"[w99 main] labels={final_record['labels']} fatal={fatal}")
    print(f"[w99 main] meshSupport={final_record['meshSupport']}")
    print(f"[w99 main] manifestSha256={result['manifestSha256']} entries={result['entries']}")
    print(f"[w99 main] totalSeconds={summary['totalSeconds']:.3f}")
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
        print(f"[w99 verify] entries={result['verified']} stages={[r['stage'] for r in records]}")
        print(f"[w99 verify] manifestSha256={sha256_file(Path(args.results_dir) / 'SHA256SUMS')}")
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
        print("[w99 preflight] PASS (zero launches)")
        return 0
    return run_main(args.probe, Path(args.freeze), Path(args.results_dir),
                    Path(args.work_root) if args.work_root else Path(args.results_dir).parent)


if __name__ == "__main__":
    raise SystemExit(main())
