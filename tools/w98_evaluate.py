#!/usr/bin/env python3
"""W98 evaluator (evaluation only).

Modes:
  --dev-controls   miniature analytic controls (selftest + fixtures,
                   brute-stride 1), strict summary, exit 0 iff all
                   preregistered control gates pass. Run BEFORE the
                   main freeze; a failure is a harness defect to fix
                   in tools/w98_* only and disclose.
  --preflight-only verify FREEZE.json hashes/commands, zero launches.
  (main)           verify freeze, append stages, launch the four
                   frozen probe runs, analyze, strict-finalize with
                   the W88 module (reused by reference, unedited).
  --verify-only    fresh-process W88 manifest verification.

Nothing is deleted. Results/freeze roots must be fresh W98 roots.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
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
    TOOLS / "w98_make_fixtures.py",
    TOOLS / "w98_freeze.py",
    TOOLS / "w98_evaluate.py",
    TOOLS / "w98_test.py",
    TOOLS / "w98_integration" / "CMakeLists.txt",
    TOOLS / "w98_integration" / "w98_probe.cpp",
    TOOLS / "w98_integration" / "README.md",
    TOOLS / "w88_verdict.py",
    TOOLS / "w66_integration" / "CMakeLists.txt",
    TOOLS / "w65_integration" / "CMakeLists.txt",
    DOCS / "w98_preregistration.md",
]

G_BUCKETS = ["G_behind_all", "G_frustum_all", "G_facing_geom_all", "G_occluded_all_facing"]
FN_BUCKETS = ["FN_normal", "FN_depth", "FN_meshray", "FN_sampling", "FN_other"]
ALL_BUCKETS = G_BUCKETS + FN_BUCKETS

# Frozen main matrix (preregistration): label, capture, rig, views, elevation.
MAIN_RUNS = [
    {"label": "ordinary-ring", "capture": "ordinary", "rig": "ring", "views": 24, "elevation_deg": 40.0},
    {"label": "ordinary-sphere", "capture": "ordinary", "rig": "sphere", "views": 24, "elevation_deg": 40.0},
    {"label": "thingap-sphere", "capture": "thingap", "rig": "sphere", "views": 32, "elevation_deg": 40.0},
    {"label": "thingap-ring", "capture": "thingap", "rig": "ring", "views": 24, "elevation_deg": 40.0},
]

STAGE_SEQUENCE = ["preflight"] + [f"run:{r['label']}" for r in MAIN_RUNS] + ["analyze", "finalize"]

IMAGE_SIZE = 512
COVERAGE_FRACTION = 0.7
DISTANCE_FACTOR = 3.0
CELLS_PER_UNIT = 8.0
ATLAS_CAP = 2048
GUTTER = 4
MAIN_BRUTE_STRIDE = 997
CONTROL_BRUTE_STRIDE = 1
LAUNCH_TIMEOUT_S = 1200


def probe_command(probe_exe, ply, rig, views, elevation_deg, brute_stride, out_json, texel_csv=None):
    cmd = [
        str(probe_exe), "run",
        "--ply", str(ply),
        "--rig", rig,
        "--views", str(views),
        "--elevation-deg", repr(float(elevation_deg)),
        "--image-size", str(IMAGE_SIZE),
        "--coverage-fraction", repr(COVERAGE_FRACTION),
        "--distance-factor", repr(DISTANCE_FACTOR),
        "--cells-per-unit", repr(CELLS_PER_UNIT),
        "--atlas-cap", str(ATLAS_CAP),
        "--gutter", str(GUTTER),
        "--brute-stride", str(brute_stride),
        "--out", str(out_json),
    ]
    if texel_csv is not None:
        cmd += ["--texel-csv", str(texel_csv)]
    return cmd


def control_command(probe_exe, ply, rig, views, brute_stride, out_json, texel_csv=None, direction=None):
    cmd = [
        str(probe_exe), "run",
        "--ply", str(ply),
        "--rig", rig,
        "--views", str(views),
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
                                     run["elevation_deg"], MAIN_BRUTE_STRIDE,
                                     out_json, texel_csv))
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


def check_run(data):
    """Conservation/consistency checks on one probe JSON. Returns problems."""
    problems = []
    census = data.get("census", {})
    status = census.get("status", {})
    attribution = census.get("attribution", {})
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
    # Ceiling identities.
    ceil = census.get("ceilings", {})
    fn_sum = sum(attr_counts.get(k, 0) for k in FN_BUCKETS)
    interp_not_valid = sum(attr_counts.get(k, 0) for k in
                           ("FN_depth", "FN_meshray", "FN_sampling", "FN_other"))
    if ceil.get("paintable_geom_covered") != (counts["valid"] - ceil.get("painted_but_not_geom", 0)) + fn_sum:
        problems.append("paintable_geom_covered inconsistent with paintedNotGeom+FN buckets")
    if ceil.get("paintable_interp_covered") != (counts["valid"] - ceil.get("painted_but_not_interp", 0)) + interp_not_valid:
        problems.append("paintable_interp_covered inconsistent with paintedNotInterp+interp FN buckets")
    # Areas.
    areas = {k: status.get(k, {}).get("area") for k in ("valid", "gutter_only", "neither")}
    if all(v is not None for v in areas.values()):
        total_area = sum(areas.values())
        if not _close(total_area, census.get("area_weighting", {}).get("covered_area", -1)):
            problems.append("status areas do not sum to covered_area")
        attr_area = sum(attribution.get(k, {}).get("area", 0.0) for k in ALL_BUCKETS)
        if not _close(attr_area, areas["gutter_only"] + areas["neither"]):
            problems.append("attribution areas do not sum to not-valid area")
    # Bake accounting.
    bake = data.get("bake", {})
    tex_counts = data.get("texture_counts", {})
    if bake.get("valid_texels") != tex_counts.get("valid_only", 0) + tex_counts.get("both", 0):
        problems.append("bake valid_texels != texture valid total")
    if bake.get("no_view_texels") != counts["gutter_only"] + counts["neither"]:
        problems.append("bake no_view_texels != covered not-valid (dedup census)")
    # Components.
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
    summary = {
        "label": capture_label(data, problems),
        "conservationProblems": problems,
        "coveredDedup": covered,
        "valid": valid,
        "gutterOnlyCovered": status["gutter_only"]["count"],
        "neither": status["neither"]["count"],
        "notValid": not_valid,
        "validFractionDedup": (valid / covered) if covered else 0.0,
        "metricsTriangleTexels": metrics.get("triangle_texels"),
        "metricsObservedTexels": metrics.get("observed_texels"),
        "metricsCoverageFraction": metrics.get("coverage_fraction_of_texels_inside_triangles"),
        "metricsMinusDedup": (metrics.get("triangle_texels", 0) - covered)
        if isinstance(metrics.get("triangle_texels"), int) else None,
        "attributionCounts": {k: attribution[k]["count"] for k in ALL_BUCKETS},
        "attributionAreas": {k: attribution[k]["area"] for k in ALL_BUCKETS},
        "gShareOfNotValid": (sum(attribution[k]["count"] for k in G_BUCKETS) / not_valid) if not_valid else 0.0,
        "fnShareOfNotValid": (sum(attribution[k]["count"] for k in FN_BUCKETS) / not_valid) if not_valid else 0.0,
        "ceilings": census.get("ceilings", {}),
        "areaWeighting": census.get("area_weighting", {}),
        "concentration": census.get("concentration", {}),
        "parity": census.get("parity", {}),
        "rayValidation": census.get("ray_validation", {}),
        "firstReasonUnpaintedPerView": census.get("first_reason_unpainted_per_view", {}),
        "normals": census.get("normals", {}),
        "bake": data.get("bake", {}),
        "atlas": {k: data.get("atlas", {}).get(k) for k in
                  ("width", "height", "charts", "coverage", "max_distortion", "texels_per_unit")},
        "density": data.get("density", {}),
        "largestComponent": (census.get("components") or [None])[0],
        "componentsRankedByFaces": [
            {k: c.get(k) for k in ("census_id", "faces", "vertices", "covered", "valid",
                                   "gutter_only", "neither", "area_covered", "area_neither")}
            for c in (census.get("components") or [])
        ],
    }
    return summary


# --------------------------------------------------------------- dev controls
CONTROLS = [
    {"label": "front_plate", "rig": "sphere", "views": 24},
    {"label": "occluded_plate", "rig": "single", "views": 1, "dir": "0,0,1"},
    {"label": "flipped_normal_plate", "rig": "single", "views": 1, "dir": "0,0,1"},
    {"label": "closed_sphere", "rig": "sphere", "views": 24},
    {"label": "closed_sphere_flipped_normals", "rig": "sphere", "views": 24},
]


def control_expectations(label, data):
    """Returns (ok, reasons) against the preregistered known answers."""
    reasons = []
    census = data["census"]
    status = census["status"]
    attribution = census["attribution"]
    covered = census["covered_dedup"]
    valid = status["valid"]["count"]
    not_valid = covered - valid
    fn_total = sum(attribution[k]["count"] for k in FN_BUCKETS)
    parity = census.get("parity", {})
    if parity.get("mismatch_pred_painted_invalid", 0) or parity.get("mismatch_pred_unpainted_valid", 0):
        reasons.append("parity mismatch nonzero")
    if parity.get("source_not_visible", 0):
        reasons.append("source_not_visible nonzero")
    if census.get("ray_validation", {}).get("mismatches", 0):
        reasons.append("ray validation mismatches nonzero")
    if covered == 0:
        reasons.append("covered == 0")
        return False, reasons
    if label == "front_plate":
        if valid / covered < 0.98:
            reasons.append(f"painted fraction {valid/covered:.4f} < 0.98")
        if fn_total != 0:
            reasons.append(f"FN total {fn_total} != 0")
    elif label == "occluded_plate":
        if not_valid <= 0:
            reasons.append("expected unpainted texels, got none")
        occ = attribution["G_occluded_all_facing"]["count"]
        if occ <= 0:
            reasons.append("G_occluded_all_facing == 0")
        for bucket in ALL_BUCKETS:
            if bucket != "G_occluded_all_facing" and attribution[bucket]["count"] > occ:
                reasons.append(f"G_occluded not plurality: {bucket} larger")
        components = census.get("components") or []
        # Ranked by faces: back plate (128 F) first, occluder (72 F) second.
        if len(components) >= 2 and components[1].get("neither", 1) != 0:
            reasons.append("occluder component has neither texels")
    elif label == "flipped_normal_plate":
        if valid != 0:
            reasons.append(f"painted {valid} != 0")
        if attribution["FN_normal"]["count"] != not_valid:
            reasons.append("FN_normal != all not-valid")
    elif label == "closed_sphere":
        if valid / covered < 0.99:
            reasons.append(f"painted fraction {valid/covered:.4f} < 0.99")
        if fn_total != 0:
            reasons.append(f"FN total {fn_total} != 0")
    elif label == "closed_sphere_flipped_normals":
        if valid / covered > 0.02:
            reasons.append(f"painted fraction {valid/covered:.4f} > 0.02")
        if not_valid == 0 or attribution["FN_normal"]["count"] < 0.95 * not_valid:
            reasons.append("FN_normal < 95% of not-valid")
    else:
        reasons.append(f"unknown control {label}")
    return (not reasons), reasons


def run_dev_controls(probe_exe, fixtures_dir, out_summary, work_root):
    probe_exe = Path(probe_exe)
    fixtures_dir = Path(fixtures_dir)
    out_summary = Path(out_summary)
    work_root = Path(work_root)
    if out_summary.exists():
        print(f"ABORT dev summary exists (immutable): {out_summary}")
        return 2
    results = {"schema": "w98-dev-controls-v1", "controls": {}, "timings": {}}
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
    for control in CONTROLS:
        label = control["label"]
        ply = fixtures_dir / f"{label}.ply"
        if not ply.is_file():
            print(f"ABORT missing fixture {ply}")
            return 2
        out_json = dev_results_dir / f"{label}.json"
        texel_csv = dev_results_dir / f"{label}.texels.csv"
        out_json.parent.mkdir(parents=True, exist_ok=True)
        cmd = control_command(probe_exe, ply, control["rig"], control["views"],
                              CONTROL_BRUTE_STRIDE, out_json, texel_csv,
                              direction=control.get("dir"))
        proc, elapsed = launch(cmd, cwd=work_root, tmp_dir=work_root / "tmp")
        results["timings"][label] = elapsed
        if proc.returncode != 0:
            all_ok = False
            results["controls"][label] = {"returnCode": proc.returncode, "seconds": elapsed,
                                          "stderr": proc.stderr.strip()}
            continue
        data = strict_loads(out_json.read_text(encoding="utf-8"))
        problems = check_run(data)
        ok, reasons = control_expectations(label, data)
        entry = summarize_run(data, problems)
        entry.update({"expectationOk": ok, "expectationReasons": reasons,
                      "conservationOk": not problems, "seconds": elapsed})
        results["controls"][label] = entry
        if not ok or problems:
            all_ok = False
    results["totalSeconds"] = time.monotonic() - total_start
    results["allOk"] = all_ok
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    sha = write_strict_json_exclusive(out_summary, results)
    print(f"[w98 dev-controls] allOk={all_ok} summarySha256={sha} out={out_summary}")
    for label, entry in results["controls"].items():
        if "expectationReasons" in entry and entry["expectationReasons"]:
            print(f"  {label}: {entry['expectationReasons']}")
        if entry.get("conservationProblems"):
            print(f"  {label}: conservation {entry['conservationProblems']}")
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
        append_stage_record(results_dir,
                            {"stage": f"run:{label}", "seconds": elapsed,
                             "outSha256": sha256_file(out_json)},
                            expected_sequence=STAGE_SEQUENCE)

    captures = {}
    fatal = False
    for run in MAIN_RUNS:
        out_json = results_dir / run["capture"] / f"{run['label']}.json"
        data = strict_loads(out_json.read_text(encoding="utf-8"))
        problems = check_run(data)
        entry = summarize_run(data, problems)
        entry["runLabel"] = run["label"]
        entry["capture"] = run["capture"]
        entry["rig"] = run["rig"]
        captures[run["label"]] = entry
        if problems or entry["label"] in ("PARITY_FAIL", "RAY_VALIDATION_FAIL"):
            fatal = True
    summary = {
        "schema": "w98-main-v1",
        "freezeSha256": freeze_sha,
        "captures": captures,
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
        "fatal": fatal,
    }
    result = finalize_results(results_dir, final_record, expected_stage_sequence=STAGE_SEQUENCE)
    print(f"[w98 main] labels={final_record['labels']} fatal={fatal}")
    print(f"[w98 main] manifestSha256={result['manifestSha256']} entries={result['entries']}")
    print(f"[w98 main] totalSeconds={summary['totalSeconds']:.3f}")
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
        print(f"[w98 verify] entries={result['verified']} stages={[r['stage'] for r in records]}")
        print(f"[w98 verify] manifestSha256={sha256_file(Path(args.results_dir) / 'SHA256SUMS')}")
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
        print("[w98 preflight] PASS (zero launches)")
        return 0
    return run_main(args.probe, Path(args.freeze), Path(args.results_dir),
                    Path(args.work_root) if args.work_root else Path(args.results_dir).parent)


if __name__ == "__main__":
    raise SystemExit(main())
