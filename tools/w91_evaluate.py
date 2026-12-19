#!/usr/bin/env python3
"""W91 evaluation runner (evaluation only).

Modes:
  dev          Runs the production probe + Blender import + independent
               analyzer on the dev synthetic controls and (when present
               and hash-matching) the two retained W66-diag synthetic
               PLYs. Dev only: no freeze is consulted, nothing in the
               prospective root is touched.
  prospective  The single frozen prospective run: verifies FREEZE.json
               (zero launches on mismatch), generates the prospective
               disjoint control fixtures with the frozen generator,
               runs probe + Blender + analyzer once per fixture,
               evaluates the preregistered gates, writes summary.json,
               and finalizes the results root with the W88 strict
               finalization (final stage record first, then LF
               SHA256SUMS, then in-process verification). Independent
               post-exit verification is tools/w91_verify.py, run as a
               separate process by the operator.

All subprocesses are CPU-only foreground launches with TMP/TEMP and the
Blender user config pointed at the scratch roots; working directories are
the scratch roots. Timings are recorded per launch.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

from w91_analyze import analyze  # noqa: E402
from w88_verdict import (  # noqa: E402
    append_stage_record, finalize_results, sha256_file,
)

REPO = Path(__file__).resolve().parent.parent
DEV_ROOT = Path("D:/ARCMesh/W91-diag-20261212")
PROS_ROOT = Path("D:/ARCMesh/W91-prospective-20261212")
RETAINED = [
    {"label": "retained-ordinary",
     "ply": "D:/ARCMesh/W66-diag-20261212/dev-eval1/results/arms/ordinary/whole512_cand.ply",
     "sha256": "617cf2faeef7205d66ccbc033f09fb8605d59ead68fef705aa4b1d487cc2e22d",
     "atlasCap": 2048, "texelsPerUnit": 88.82, "minChartTriangles": 32},
    {"label": "retained-thingap",
     "ply": "D:/ARCMesh/W66-diag-20261212/dev-eval1/results/arms/thingap/whole512_cand.ply",
     "sha256": "abdf296e3ecc63724f3eadb90f04e4d70bb3ac6e15fccc1448b75937d96d22b4",
     "atlasCap": 2048, "texelsPerUnit": 218.28, "minChartTriangles": 32},
]
CONTROL_OPTS = {"atlasCap": 512, "gutter": 4, "texelsPerUnit": 0.0,
                "minChartTriangles": 0}


def find_blender():
    roots = [Path("C:/Program Files/Blender Foundation")]
    found = []
    for root in roots:
        if root.is_dir():
            found += sorted(root.glob("*/blender.exe"))
    return found[-1] if found else None


def launch(label, argv, cwd, env_extra, timeout=900):
    env = dict(os.environ)
    env.update(env_extra)
    t0 = time.time()
    proc = subprocess.run([str(a) for a in argv], cwd=str(cwd), env=env,
                          capture_output=True, text=True, timeout=timeout)
    wall = time.time() - t0
    print(f"[launch] {label} rc={proc.returncode} wall={wall:.3f}s")
    if proc.stdout.strip():
        print("  stdout:", proc.stdout.strip().splitlines()[-1][:300])
    if proc.returncode != 0 and proc.stderr.strip():
        print("  stderr:", proc.stderr.strip().splitlines()[-1][:500])
    return proc, wall


def run_fixture(spec, root, results_dir, probe_exe, blender_exe):
    label = spec["label"]
    out_dir = results_dir / label
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = root / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    timings = {}
    probe_json = out_dir / "probe.json"
    glb_path = out_dir / f"{label}.glb"
    _proc, wall = launch(
        f"probe:{label}",
        [probe_exe, "--ply", spec["ply"], "--glb", glb_path, "--out", probe_json,
         "--atlas-cap", spec["atlasCap"], "--gutter", spec.get("gutter", 4),
         "--texels-per-unit", spec["texelsPerUnit"],
         "--min-chart-triangles", spec["minChartTriangles"]],
        cwd=root,
        env_extra={"TMP": str(tmp_dir), "TEMP": str(tmp_dir)})
    timings["probeWall"] = wall
    if _proc.returncode != 0:
        return {"label": label, "error": f"probe rc={_proc.returncode}",
                "timings": timings}
    blender_json = out_dir / "blender.json"
    cfg_dir = root / "blender-config" / label
    cfg_dir.mkdir(parents=True, exist_ok=True)
    _proc, wall = launch(
        f"blender:{label}",
        [blender_exe, "--background", "--factory-startup", "--python",
         REPO / "tools" / "w91_blender_check.py", "--",
         "--glb", glb_path, "--json", blender_json],
        cwd=root,
        env_extra={"TMP": str(tmp_dir), "TEMP": str(tmp_dir),
                   "BLENDER_USER_CONFIG": str(cfg_dir)})
    timings["blenderWall"] = wall
    if _proc.returncode != 0:
        return {"label": label, "error": f"blender rc={_proc.returncode}",
                "timings": timings}
    t0 = time.time()
    result = analyze(label, spec["ply"], str(probe_json), str(glb_path),
                     str(blender_json))
    timings["analyzeWall"] = time.time() - t0
    analyze_json = out_dir / "analyze.json"
    analyze_json.write_text(json.dumps(result, indent=1, sort_keys=True,
                                       allow_nan=False) + "\n",
                            encoding="utf-8", newline="\n")
    result["timings"] = timings
    result["glbSha256"] = sha256_file(glb_path)
    result["probeSha256"] = sha256_file(probe_json)
    result["blenderSha256"] = sha256_file(blender_json)
    return result


def face_entry(result, face_idx):
    for e in result["interestingFaces"]:
        if e["face"] == face_idx:
            return e
    return None


def face_pred_counts(result, rep_common):
    return result["predicateCounts"].get(rep_common, {})


def prospective_gates(results_by_label, manifest):
    gates = []
    def gate(name, ok, detail=""):
        gates.append({"name": name, "ok": bool(ok), "detail": detail})

    labels = sorted(results_by_label)
    def get(label):
        return results_by_label.get(label, {})

    # sanity
    for label in labels:
        r = get(label)
        if "error" in r:
            gate(f"sanity:{label}:run", False, r["error"])
            continue
        gate(f"sanity:{label}:probe_validation",
             r["probe"]["validation"]["ok"] is True
             and r["probe"]["orientation"]["matchesExport"] is True,
             f"validation={r['probe']['validation']['ok']} "
             f"oriMatches={r['probe']['orientation']['matchesExport']}")
        gate(f"sanity:{label}:glb_atlas_bytes",
             r["glbVsAtlas"]["positionByteMismatches"] == 0
             and r["glbVsAtlas"]["uvByteMismatches"] == 0
             and r["glbVsAtlas"]["normalByteMismatchesVsOrientedDouble"] == 0,
             str(r["glbVsAtlas"]))
        fit_ok = (r["axisFit"]["samples"] > 0
                  and r["axisFit"]["best"]["posMatch"] == r["axisFit"]["samples"])
        gate(f"sanity:{label}:axis_fit", fit_ok,
             f"det={r['axisTransform']['determinant']} samples="
             f"{r['axisFit']['samples']} best={r['axisFit']['best']['posMatch']}")
        gate(f"sanity:{label}:blender_matching",
             r["blenderMatching"]["matchedPolygons"]
             == min(r["blenderMatching"]["blenderPolygons"],
                    r["blenderMatching"]["glbSlots"])
             and not r["errors"],
             str(r["blenderMatching"]))

    def counts(label, key):
        return get(label).get("predicateCounts", {}).get(key, {})

    def common_pass(label, rep):
        c = counts(label, rep)
        return c.get("n", 0) > 0 and c.get("majorityFail", 1) == 0 \
            and c.get("sumFail", 1) == 0

    # global orientation gate (oriented production misoriented == 0 except spine)
    for label in labels:
        if label == "nonmanifold_spine":
            continue
        r = get(label)
        if "edgeAuditsWelded" in r:
            gate(f"orientation:{label}:zero_misoriented",
                 r["edgeAuditsWelded"]["ori"]["misorientedProduction"] == 0,
                 f"ori={r['edgeAuditsWelded']['ori']['misorientedProduction']} "
                 f"raw={r['edgeAuditsWelded']['raw']['misorientedProduction']} "
                 f"glb={r['edgeAuditsWelded']['glb']['misorientedProduction']}")
    # baselines pass everywhere
    for label in ("flat_quad", "gentle_fold", "seam_arc", "seam_sharp"):
        gate(f"baseline:{label}:all_pass",
             common_pass(label, "glbCommon") and common_pass(label, "blenderCommon")
             and common_pass(label, "oriCommon"),
             str(get(label).get("predicateCounts", {})))
    # opposed single: raw fails, production repairs
    r = get("opposed_single")
    gate("repair:opposed_single",
         counts("opposed_single", "rawCommon").get("majorityFail", 0) >= 1
         and common_pass("opposed_single", "glbCommon")
         and common_pass("opposed_single", "blenderCommon"),
         str(r.get("predicateCounts", {})))
    # reversed fan: raw edge conflict repaired, all pass after orient
    r = get("reversed_fan")
    gate("repair:reversed_fan",
         r.get("edgeAuditsWelded", {}).get("raw", {}).get("misorientedProduction", 0) >= 1
         and common_pass("reversed_fan", "glbCommon")
         and common_pass("reversed_fan", "blenderCommon"),
         str(r.get("edgeAuditsWelded", {}).get("raw", {})))
    # genuine fold / pinch both-fail
    for label, face in (("fold_both_fail", 2), ("pinch_both_fail", 0)):
        e = face_entry(get(label), face)
        gate(f"genuine:{label}:both_fail",
             e is not None and e["primary"] == "both_fail_genuine"
             and not e["flags"]["loopDivergent"],
             str(e["primary"] if e else None))
    # definition discrepancies
    e = face_entry(get("pinch_majority_only"), 0)
    gate("definition:pinch_majority_only",
         e is not None and e["primary"] == "definition_only",
         str(e["primary"] if e else None))
    e = face_entry(get("pinch_sum_only"), 0)
    gate("definition:pinch_sum_only",
         e is not None and e["flags"]["glbMajPass"] and not e["flags"]["glbSumPass"]
         and e["flags"]["blenderMajPass"],
         str(e["flags"] if e else None))
    # zero-sum opposed retention
    e = face_entry(get("opposed_zero_sum"), 0)
    gate("genuine:opposed_zero_sum_retained",
         e is not None and len(e["retainedNormalCorners"]) >= 2
         and e["primary"] == "both_fail_genuine",
         f"retained={e['retainedNormalCorners'] if e else None} "
         f"primary={e['primary'] if e else None}")
    # seam duplication present, but Blender preserves GLB normals
    r = get("seam_sharp")
    gate("seam:duplicated_and_no_loop_divergence",
         r.get("atlasDuplicatedSourceVertices", 0) > 0
         and r.get("loopDivergentCommonFaces", 1) == 0,
         f"dupSrc={r.get('atlasDuplicatedSourceVertices')} "
         f"loopDiv={r.get('loopDivergentCommonFaces')} "
         f"maxLoopDiff={r.get('maxLoopAbsDiffCommon')}")
    # nearzero sensitive tier (direction recorded, not gated)
    e0 = face_entry(get("nearzero"), 0)
    e1 = face_entry(get("nearzero"), 3)
    gate("float32:nearzero_sensitive_tier",
         e0 is not None and e1 is not None and e0["sensitiveMargin"]
         and e1["sensitiveMargin"],
         f"cornerFaceDots={e0['glbDots'] if e0 else None} "
         f"sumFaceSum={e1['glbSum'] if e1 else None}")
    # float32 flips only inside the sensitive tier (global): oriented-
    # double vs packed-GLB flips, and Blender-vs-GLB material dot-sign
    # flips (Blender INT16 custom-normal quantization / float polygon
    # normal), are both confined to the <=1e-6 sensitive margin tier.
    flips_outside = []
    material_outside = []
    for label in labels:
        r = get(label)
        for e in r.get("interestingFaces", []):
            if e["flags"]["glbMajPass"] != e["flags"]["oriMajPass"] \
                    or e["flags"]["glbSumPass"] != (e["oriSum"] > 0):
                if not e["sensitiveMargin"]:
                    flips_outside.append(f"{label}:{e['face']}")
            if e["flags"].get("loopDivergent") and not e["sensitiveMargin"]:
                material_outside.append(f"{label}:{e['face']}")
    gate("float32:no_flip_outside_sensitive_tier", not flips_outside,
         f"flipsOutside={flips_outside[:10]}")
    gate("blender:no_material_divergence_outside_sensitive",
         not material_outside, f"materialOutside={material_outside[:10]}")
    # sliver denominators
    r = get("sliver_mix")
    gate("denominators:sliver_mix",
         r.get("denominators", {}).get("commonNondegenerate") == 2
         and r.get("denominators", {}).get("glbNondegenerate") == 3,
         str(r.get("denominators", {})))
    r = get("degenerate_mix")
    gate("denominators:degenerate_mix",
         r.get("denominators", {}).get("commonNondegenerate") == 1,
         str(r.get("denominators", {})))
    # nonmanifold spine reported nonmanifold in GLB welded audit
    r = get("nonmanifold_spine")
    gate("nonmanifold:spine_reported",
         r.get("edgeAuditsWelded", {}).get("glb", {}).get("nonManifold", 0) >= 1,
         str(r.get("edgeAuditsWelded", {}).get("glb", {})))
    return gates


def verdict_from_gates(gates):
    if any(g["ok"] is False and g["name"].startswith("sanity:") for g in gates):
        return "PROSPECTIVE_INSUFFICIENT"
    if any(g["ok"] is False and g["name"].startswith("blender:") for g in gates):
        return "BLENDER_DIVERGENCE_OBSERVED"
    attribution = [g for g in gates if g["name"].startswith(
        ("genuine:", "definition:", "baseline:", "repair:", "seam:",
         "denominators:", "float32:", "orientation:", "nonmanifold:"))]
    if attribution and all(g["ok"] for g in attribution):
        return "ATTRIBUTION_CONFIRMED"
    return "ATTRIBUTION_MIXED"


def sha_of(path):
    return sha256_file(path)


def verify_freeze(freeze_path):
    freeze = json.loads(Path(freeze_path).read_text(encoding="utf-8"))
    bad = []
    for rel, expected in freeze["files"].items():
        p = Path(rel)
        if not p.is_file():
            bad.append(f"{rel}:missing")
        elif sha256_file(p) != expected:
            bad.append(f"{rel}:hash_mismatch")
    return freeze, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["dev", "prospective"])
    ap.add_argument("--probe-exe", required=True)
    ap.add_argument("--root", required=True, help="scratch root (diag/prospective)")
    ap.add_argument("--preflight-only", action="store_true")
    args = ap.parse_args()
    root = Path(args.root)
    probe_exe = Path(args.probe_exe)
    blender_exe = find_blender()
    if blender_exe is None:
        print("W91EVAL no blender.exe found")
        return 2
    root.mkdir(parents=True, exist_ok=True)
    (root / "tmp").mkdir(exist_ok=True)

    if args.mode == "dev":
        results_dir = root / "results-dev"
        results_dir.mkdir(parents=True, exist_ok=True)
        specs = []
        controls_dir = root / "controls-dev"
        for ply in sorted(controls_dir.glob("*.ply")):
            specs.append({"label": ply.stem, "ply": str(ply), **CONTROL_OPTS})
        retained_notes = []
        for ret in RETAINED:
            p = Path(ret["ply"])
            if p.is_file() and sha_of(p) == ret["sha256"]:
                specs.append({"label": ret["label"], "ply": ret["ply"],
                              "atlasCap": ret["atlasCap"], "gutter": 4,
                              "texelsPerUnit": ret["texelsPerUnit"],
                              "minChartTriangles": ret["minChartTriangles"]})
                retained_notes.append(f"{ret['label']}:present_hash_ok")
            else:
                present = p.is_file()
                retained_notes.append(
                    f"{ret['label']}:{'present_hash_mismatch' if present else 'absent'}")
        t_all = time.time()
        results = {}
        for spec in specs:
            results[spec["label"]] = run_fixture(spec, root, results_dir,
                                                 probe_exe, blender_exe)
        summary = {"mode": "dev", "retained": retained_notes,
                   "labels": sorted(results),
                   "totalWall": time.time() - t_all,
                   "results": {k: ({"error": v["error"]} if "error" in v else {
                       "denominators": v["denominators"],
                       "predicateCounts": v["predicateCounts"],
                       "w72Legacy": v["w72Legacy"],
                       "blenderMajorityFailPrimary": v["blenderMajorityFailPrimary"],
                       "loopDivergentCommonFaces": v["loopDivergentCommonFaces"],
                       "loopDiffTierCountsCommon": v["loopDiffTierCountsCommon"],
                       "maxLoopAbsDiffCommon": v["maxLoopAbsDiffCommon"],
                       "axisDeterminant": v["axisTransform"]["determinant"],
                       "edgeAuditsOriMisorientedProduction":
                           v["edgeAuditsWelded"]["ori"]["misorientedProduction"],
                       "timings": v["timings"]}) for k, v in sorted(results.items())}}
        out = results_dir / "summary-dev.json"
        out.write_text(json.dumps(summary, indent=1, sort_keys=True,
                                  allow_nan=False) + "\n",
                       encoding="utf-8", newline="\n")
        print(f"W91EVAL dev done labels={summary['labels']} "
              f"totalWall={summary['totalWall']:.3f}s")
        return 0

    # prospective
    results_dir = root / "results"
    freeze_path = root / "FREEZE.json"
    freeze, bad = verify_freeze(freeze_path)
    if bad:
        print(f"W91EVAL prospective preflight FAIL: {bad[:5]}")
        return 2
    print(f"W91EVAL prospective preflight PASS files={len(freeze['files'])}")
    if args.preflight_only:
        return 0
    if results_dir.exists() and any(results_dir.rglob("*")):
        print("W91EVAL prospective results root not empty; refusing rerun")
        return 2
    results_dir.mkdir(parents=True, exist_ok=True)
    append_stage_record(results_dir, {"stage": "preflight",
                                      "freezeSha256": sha256_file(freeze_path),
                                      "filesChecked": len(freeze["files"])},
                        expected_sequence=["preflight", "run", "finalize"])
    t_all = time.time()
    # generate prospective fixtures with the frozen generator
    controls_dir = root / "controls"
    _proc, wall = launch(
        "make-controls",
        [sys.executable, REPO / "tools" / "w91_make_controls.py",
         "--out", controls_dir, "--set", "prospective", "--assert-design"],
        cwd=root, env_extra={"TMP": str(root / "tmp"), "TEMP": str(root / "tmp")})
    if _proc.returncode != 0:
        print("W91EVAL prospective control generation failed")
        return 2
    specs = []
    for ply in sorted(controls_dir.glob("*.ply")):
        specs.append({"label": ply.stem, "ply": str(ply), **CONTROL_OPTS})
    results = {}
    for spec in specs:
        results[spec["label"]] = run_fixture(spec, root, results_dir,
                                             probe_exe, blender_exe)
        if "error" in results[spec["label"]]:
            print(f"W91EVAL prospective fixture {spec['label']} failed: "
                  f"{results[spec['label']]['error']}")
    manifest = json.loads((controls_dir / "manifest.json").read_text(encoding="utf-8"))
    gates = prospective_gates(results, manifest)
    verdict = verdict_from_gates(gates)
    summary = {
        "mode": "prospective",
        "verdict": verdict,
        "freezeSha256": sha256_file(freeze_path),
        "labels": sorted(results),
        "gates": gates,
        "gatesPassed": sum(1 for g in gates if g["ok"]),
        "gatesTotal": len(gates),
        "totalWall": time.time() - t_all,
        "results": {k: ({"error": v["error"]} if "error" in v else {
            "denominators": v["denominators"],
            "predicateCounts": v["predicateCounts"],
            "w72Legacy": v["w72Legacy"],
            "blenderMajorityFailPrimary": v["blenderMajorityFailPrimary"],
            "loopDivergentCommonFaces": v["loopDivergentCommonFaces"],
            "loopDiffTierCountsCommon": v["loopDiffTierCountsCommon"],
            "maxLoopAbsDiffCommon": v["maxLoopAbsDiffCommon"],
            "sensitiveMarginCommonFaces": v["sensitiveMarginCommonFaces"],
            "axisDeterminant": v["axisTransform"]["determinant"],
            "timings": v["timings"],
            "glbSha256": v["glbSha256"]}) for k, v in sorted(results.items())},
    }
    summary_path = results_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=1, sort_keys=True,
                                       allow_nan=False) + "\n",
                            encoding="utf-8", newline="\n")
    append_stage_record(results_dir,
                        {"stage": "run", "labels": summary["labels"],
                         "gatesPassed": summary["gatesPassed"],
                         "gatesTotal": summary["gatesTotal"],
                         "summarySha256": sha256_file(summary_path)},
                        expected_sequence=["preflight", "run", "finalize"])
    fin = finalize_results(results_dir,
                           {"stage": "finalize", "verdict": verdict,
                            "gatesPassed": summary["gatesPassed"],
                            "gatesTotal": summary["gatesTotal"],
                            "summarySha256": sha256_file(summary_path)},
                           expected_stage_sequence=["preflight", "run", "finalize"])
    print(f"W91EVAL prospective verdict={verdict} gates="
          f"{summary['gatesPassed']}/{summary['gatesTotal']} "
          f"manifestEntries={fin['entries']} wall={summary['totalWall']:.3f}s")
    return 0 if verdict == "ATTRIBUTION_CONFIRMED" else 1


if __name__ == "__main__":
    sys.exit(main())
