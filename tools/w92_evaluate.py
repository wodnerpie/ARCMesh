#!/usr/bin/env python3
"""W92 evaluation runner (evaluation only).

Modes:
  dev          Production probe (baseline+candidate) + Blender import of
               both GLBs + independent pair analyzer on the dev synthetic
               controls and (when present and hash-matching) the two
               retained W66-diag synthetic PLYs (W54 hashes). Dev only:
               no freeze consulted, prospective root untouched.
  prospective  The single frozen prospective run: verifies FREEZE.json
               (zero launches on mismatch), generates the prospective
               disjoint controls with the frozen generator, runs every
               fixture once (probe, both Blender imports, analyzer) plus
               the in-memory corruption cases once, evaluates the
               preregistered gates, writes summary.json, and finalizes
               the results root with W88 strict finalization. Independent
               post-exit verification is tools/w92_verify.py.

All subprocesses are CPU-only foreground launches with TMP/TEMP and the
Blender user config pointed at the scratch roots; working directories are
the scratch roots. Timings are recorded per launch.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

from w92_analyze import analyze_pair, scan_glb  # noqa: E402
from w88_verdict import (  # noqa: E402
    append_stage_record, finalize_results, sha256_file,
)

REPO = Path(__file__).resolve().parent.parent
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
SIZE_SLACK_LOW = 64
SIZE_SLACK_HIGH = 256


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


def run_fixture(spec, root, results_dir, probe_exe, blender_exe, watch_faces=()):
    label = spec["label"]
    out_dir = results_dir / label
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = root / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    timings = {}
    probe_json = out_dir / "probe.json"
    baseline_glb = out_dir / f"{label}-baseline.glb"
    candidate_glb = out_dir / f"{label}-candidate.glb"
    _proc, wall = launch(
        f"probe:{label}",
        [probe_exe, "--mode", "export", "--ply", spec["ply"],
         "--baseline-glb", baseline_glb, "--candidate-glb", candidate_glb,
         "--out", probe_json,
         "--atlas-cap", spec["atlasCap"], "--gutter", spec.get("gutter", 4),
         "--texels-per-unit", spec["texelsPerUnit"],
         "--min-chart-triangles", spec["minChartTriangles"]],
        cwd=root,
        env_extra={"TMP": str(tmp_dir), "TEMP": str(tmp_dir)})
    timings["probeWall"] = wall
    if _proc.returncode != 0:
        return {"label": label, "error": f"probe rc={_proc.returncode}",
                "timings": timings}
    probe_data = json.loads(probe_json.read_text(encoding="utf-8"))
    if probe_data["baseline"]["threw"] or probe_data["candidate"]["threw"]:
        return {"label": label,
                "error": (f"baselineThrew={probe_data['baseline']['message']!r} "
                          f"candidateThrew={probe_data['candidate']['message']!r}"),
                "timings": timings}
    blender_paths = {}
    for side, glb_path in (("baseline", baseline_glb), ("candidate", candidate_glb)):
        blender_json = out_dir / f"blender-{side}.json"
        blender_paths[side] = blender_json
        cfg_dir = root / "blender-config" / f"{label}-{side}"
        cfg_dir.mkdir(parents=True, exist_ok=True)
        _proc, wall = launch(
            f"blender:{label}:{side}",
            [blender_exe, "--background", "--factory-startup", "--python",
             REPO / "tools" / "w91_blender_check.py", "--",
             "--glb", glb_path, "--json", blender_json],
            cwd=root,
            env_extra={"TMP": str(tmp_dir), "TEMP": str(tmp_dir),
                       "BLENDER_USER_CONFIG": str(cfg_dir)})
        timings[f"blender{side.capitalize()}Wall"] = wall
        if _proc.returncode != 0:
            return {"label": label, "error": f"blender-{side} rc={_proc.returncode}",
                    "timings": timings}
    t0 = time.time()
    result = analyze_pair(label, spec["ply"], str(probe_json), str(baseline_glb),
                          str(candidate_glb), str(blender_paths["baseline"]),
                          str(blender_paths["candidate"]), watch_faces)
    timings["analyzeWall"] = time.time() - t0
    analyze_json = out_dir / "analyze.json"
    analyze_json.write_text(json.dumps(result, indent=1, sort_keys=True,
                                       allow_nan=False) + "\n",
                            encoding="utf-8", newline="\n")
    result["timings"] = timings
    result["baselineGlbSha256"] = sha256_file(baseline_glb)
    result["candidateGlbSha256"] = sha256_file(candidate_glb)
    result["probeSha256"] = sha256_file(probe_json)
    result["baselineBlenderSha256"] = sha256_file(blender_paths["baseline"])
    result["candidateBlenderSha256"] = sha256_file(blender_paths["candidate"])
    return result


def run_corrupt(root, results_dir, probe_exe):
    corrupt_dir = results_dir / "corrupt"
    corrupt_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = root / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    work_dir = corrupt_dir / "cases"
    work_dir.mkdir(parents=True, exist_ok=True)
    out_json = corrupt_dir / "corrupt.json"
    _proc, wall = launch(
        "probe:corrupt",
        [probe_exe, "--mode", "corrupt", "--work-dir", work_dir, "--out", out_json],
        cwd=root,
        env_extra={"TMP": str(tmp_dir), "TEMP": str(tmp_dir)})
    if _proc.returncode != 0:
        return {"error": f"corrupt probe rc={_proc.returncode}", "wall": wall}
    data = json.loads(out_json.read_text(encoding="utf-8"))
    cases = {}
    for case in data["cases"]:
        name = case["name"]
        entry = {"expectThrow": case["expectThrow"],
                 "baselineThrew": case["baseline"]["threw"],
                 "candidateThrew": case["candidate"]["threw"],
                 "baselineMessage": case["baseline"]["message"],
                 "candidateMessage": case["candidate"]["message"],
                 "baselineExists": case["baseline"]["exists"],
                 "candidateExists": case["candidate"]["exists"],
                 "candidatePhase": case["candidatePhase"],
                 "overlay": case["overlay"],
                 "baselineValidation": case["baseline"]["validation"],
                 "candidateValidation": case["candidate"]["validation"]}
        for side in ("baseline", "candidate"):
            p = work_dir / name / f"{side}.glb"
            if p.is_file():
                entry[f"{side}Sha256"] = sha256_file(p)
                entry[f"{side}Bytes"] = p.stat().st_size
                try:
                    sc = scan_glb(str(p))
                    entry[f"{side}MajFail"] = int(sc["majFail"].sum())
                    entry[f"{side}SumFail"] = int(sc["sumFail"].sum())
                    entry[f"{side}FailingSlots"] = [int(x) for x in
                                                    np.nonzero(sc["failing"])[0]]
                except Exception as exc:  # noqa: BLE001
                    entry[f"{side}ScanError"] = str(exc)
        cases[name] = entry
    return {"cases": cases, "wall": wall, "sha256": sha256_file(out_json)}


def face_entry(result, face_idx):
    for e in result.get("interestingFaces", []):
        if e["face"] == face_idx:
            return e
    return None


def prospective_gates(results_by_label, manifest, corrupt):
    gates = []

    def gate(name, ok, detail=""):
        gates.append({"name": name, "ok": bool(ok), "detail": str(detail)[:600]})

    labels = sorted(results_by_label)

    def get(label):
        return results_by_label.get(label, {})

    for label in labels:
        r = get(label)
        if "error" in r:
            gate(f"sanity:{label}:run", False, r["error"])
            continue
        gate(f"sanity:{label}:run", True, "probe+blender+analyze completed")
        pm = r["probeMeta"]
        exp_b = r["expectedNativeValidation"]["baseline"]
        base_val = pm["baseline"]["validation"]
        gate(f"sanity:{label}:baseline_validation_precise",
             base_val.get("present") is True and base_val.get("ok") == exp_b["ok"]
             and base_val.get("errors", []) == exp_b["errors"],
             f"probe ok={base_val.get('ok')} errors={base_val.get('errors')} "
             f"expected={exp_b}")
        exp_c = r["expectedNativeValidation"]["candidate"]
        cand_val = pm["candidate"]["validation"]
        gate(f"sanity:{label}:candidate_validation",
             cand_val.get("present") is True and cand_val.get("ok") is True
             and cand_val.get("errors", []) == [] and exp_c["ok"] is True,
             f"probe ok={cand_val.get('ok')} errors={cand_val.get('errors')} "
             f"expected={exp_c}")
        ba = r["baselineAtlasBytesCorrected"]
        gate(f"sanity:{label}:baseline_atlas_bytes_corrected",
             ba["positionByteMismatches"] == 0 and ba["uvByteMismatches"] == 0
             and ba["normalByteMismatches"] == 0 and ba["slotsChecked"] > 0,
             str(ba))
        ca = r["candidateAtlasBytes"]
        gate(f"sanity:{label}:candidate_atlas_bytes",
             ca["positionByteMismatches"] == 0 and ca["uvByteMismatches"] == 0
             and ca["normalByteMismatchesVsExpected"] == 0 and ca["slotsChecked"] > 0,
             str(ca))
        for side, key in (("baseline", "blenderBaseline"), ("candidate", "blenderCandidate")):
            b = r[key]
            gate(f"sanity:{label}:axis_fit_{side}",
                 b["fitOk"] and b["fitPosMatch"] == b["fitSamples"]
                 and b["determinant"] == 1,
                 f"fit samples={b['fitSamples']} posMatch={b['fitPosMatch']} "
                 f"det={b['determinant']}")
            gate(f"sanity:{label}:blender_matching_{side}",
                 b["matchedSlots"] == b["glbSlots"] == b["matchedPolygons"]
                 and b["orderMatches"] == b["glbSlots"] and not r["errors"],
                 f"matchedSlots={b['matchedSlots']} slots={b['glbSlots']} "
                 f"order={b['orderMatches']} errors={r['errors']}")

    for label in labels:
        if label == "nonmanifold_spine":
            continue
        r = get(label)
        if "error" not in r:
            gate(f"orientation:{label}:zero_misoriented",
                 r["probeMeta"]["orientation"]["misorientedEdgesAfter"] == 0,
                 f"after={r['probeMeta']['orientation']['misorientedEdgesAfter']} "
                 f"before={r['probeMeta']['orientation']['misorientedEdgesBefore']}")

    # Baseline predicate patterns per manifest target (W91 attribution preserved).
    for label in labels:
        targets = manifest.get(label, {}).get("targets", [])
        for t in targets:
            e = face_entry(get(label), t["face"])
            ok = e is not None
            detail = []
            if e is not None:
                if t.get("majFail") is not None:
                    ok = ok and e["glbBaseMajPass"] == (not t["majFail"])
                    detail.append(f"majPass={e['glbBaseMajPass']} expFail={t['majFail']}")
                if t.get("sumFail") is not None:
                    ok = ok and e["glbBaseSumPass"] == (not t["sumFail"])
                    detail.append(f"sumPass={e['glbBaseSumPass']} expFail={t['sumFail']}")
                if t.get("blenderMajFail") is not None:
                    ok = ok and e["blenderBaseMajPass"] == (not t["blenderMajFail"])
                    detail.append(f"blMajPass={e['blenderBaseMajPass']}")
                if t.get("primary") is not None:
                    ok = ok and e["primaryBaseline"] == t["primary"]
                    detail.append(f"primary={e['primaryBaseline']}")
                if t.get("sensitive"):
                    ok = ok and e["sensitiveBase"] is True
                    detail.append(f"sensitiveBase={e['sensitiveBase']}")
                if t.get("slotRegion") == "<64":
                    ok = ok and e["slot"] is not None and e["slot"] < 64
                    detail.append(f"slot={e['slot']}")
                if t.get("slotRegion") == ">=64":
                    ok = ok and e["slot"] is not None and e["slot"] >= 64
                    detail.append(f"slot={e['slot']}")
            gate(f"baseline-pattern:{label}:face{t['face']}", ok, "; ".join(detail))

    # Denominators / preservation spot gates.
    r = get("sliver_mix")
    gate("denominators:sliver_mix",
         r.get("denominators", {}).get("commonW91Baseline") == 2
         and r.get("denominators", {}).get("baselineNondegenerate") == 3
         and r.get("scans", {}).get("matchedNondegenerate") == 3,
         str(r.get("denominators", {})))
    r = get("degenerate_mix")
    gate("denominators:degenerate_mix",
         r.get("denominators", {}).get("commonW91Baseline") == 1
         and r.get("denominators", {}).get("baselineNondegenerate") == 1,
         str(r.get("denominators", {})))
    r = get("seam_sharp")
    gate("preservation:seam_sharp_duplicated_and_clean_baseline",
         r.get("atlasDuplicatedSourceVertices", 0) > 0
         and r.get("scans", {}).get("baseline", {}).get("failingCount") == 0,
         f"dupSrc={r.get('atlasDuplicatedSourceVertices')} "
         f"baseFail={r.get('scans', {}).get('baseline', {})}")
    r = get("seam_dup")
    gate("preservation:seam_dup_clean_baseline",
         r.get("scans", {}).get("baseline", {}).get("failingCount") == 0,
         str(r.get("scans", {}).get("baseline", {})))
    gate("preservation:closed_topology_no_boundary",
         get("sphere_closed").get("welded", {}).get("baselineAudit", {}).get("boundary") == 0
         and get("closed_pinch").get("welded", {}).get("baselineAudit", {}).get("boundary") == 0,
         f"sphere={get('sphere_closed').get('welded', {}).get('baselineAudit')} "
         f"closed_pinch={get('closed_pinch').get('welded', {}).get('baselineAudit')}")
    r = get("nonmanifold_spine")
    gate("preservation:nonmanifold_spine_reported",
         r.get("welded", {}).get("baselineAudit", {}).get("nonManifold", 0) >= 1
         and r.get("welded", {}).get("candidateAudit", {}).get("nonManifold", 0) >= 1,
         str(r.get("welded", {})))

    # Candidate efficacy + integrity, per label.
    for label in labels:
        r = get(label)
        if "error" in r:
            continue
        cand = r["scans"]["candidate"]
        gate(f"candidate:{label}:fullscan_both_predicates_zero",
             cand["majorityFail"] == 0 and cand["sumFail"] == 0
             and cand["failingCount"] == 0 and cand["n"] > 0,
             str(cand))
        gate(f"candidate:{label}:no_new_blender_disagreement",
             set(r["candidateBlenderMajFailSlots"]) <= set(r["baselineBlenderMajFailSlots"]),
             f"cand={r['candidateBlenderMajFailSlots']} "
             f"base={r['baselineBlenderMajFailSlots']}")
        sensitive_set = set(r["candidateSensitiveSlots"])
        gate(f"candidate:{label}:blender_clean_outside_sensitive",
             not r["candidateBlenderMaterialOutsideSensitive"]
             and all(s in sensitive_set for s in r["candidateBlenderMajFailSlots"]),
             f"materialOutside={r['candidateBlenderMaterialOutsideSensitive'][:10]} "
             f"candBlMajFail={r['candidateBlenderMajFailSlots']} "
             f"candSensitive={r['candidateSensitiveSlots'][:20]}")
        pc = r["perCorner"]
        gate(f"integrity:{label}:per_corner_pos_uv_png_exact",
             pc["positionByteMismatches"] == 0 and pc["uvByteMismatches"] == 0
             and pc["pngEqual"] is True,
             str(pc))
        gate(f"integrity:{label}:welded_topology_identical",
             r["welded"]["triplesMismatchSlots"] == 0 and r["welded"]["auditsEqual"],
             str(r["welded"]))
        gate(f"integrity:{label}:unaffected_normals_exact",
             r["unaffectedNormals"]["mismatchCount"] == 0,
             str(r["unaffectedNormals"]))
        scmp = r["splitsComparison"]
        gate(f"integrity:{label}:splits_exact_expected",
             scmp["setsEqual"] and scmp["statsMatch"]
             and scmp["maxProbeDotDiff"] <= 1e-9,
             f"probe={scmp['probeCount']} expected={scmp['expectedCount']} "
             f"statsMatch={scmp['statsMatch']} maxDotDiff={scmp['maxProbeDotDiff']}")
        gate(f"integrity:{label}:split_geo_bytes",
             r["splitNormals"]["mismatchVsGeoFloat32"] == 0,
             str(r["splitNormals"]))
        cu = r["probeMeta"]["callerUnchanged"]
        gate(f"integrity:{label}:caller_unchanged",
             cu.get("meshEqual") is True and cu.get("layoutEqual") is True
             and cu.get("textureEqual") is True
             and r["probeVsPly"]["maxPosDiff"] == 0.0
             and r["probeVsPly"]["maxRawNorDiff"] == 0.0
             and r["probeVsPly"]["facesEqual"] is True,
             f"caller={cu} probeVsPly={r['probeVsPly']}")
        sz = r["sizes"]
        core = sz["coreDeltaBytes"]
        gate(f"integrity:{label}:size_formula",
             sz["vertexDelta"] == sz["splitsCount"]
             and core - SIZE_SLACK_LOW <= sz["byteDelta"] <= core + SIZE_SLACK_HIGH
             and (sz["splitsCount"] == 0 or sz["byteDelta"] != 0),
             f"vertexDelta={sz['vertexDelta']} splits={sz['splitsCount']} "
             f"byteDelta={sz['byteDelta']} core={core}")
        base_fail = r["scans"]["baseline"]["failingCount"]
        gate(f"noop:{label}:conditional_byte_parity",
             base_fail > 0 or sz["byteParity"] is True,
             f"baseFailing={base_fail} byteParity={sz['byteParity']}")

    # Validator blind-spot gates (placed anomalies).
    for label in ("place_after64_bothfail", "place_after64_sumonly"):
        r = get(label)
        val_ok = r.get("probeMeta", {}).get("baseline", {}).get("validation", {}).get("ok")
        gate(f"blindspot:{label}:validation_ok_despite_failures_beyond64",
             val_ok is True
             and r.get("scans", {}).get("baselineFailingAllAtOrAfter64") is True
             and r.get("scans", {}).get("baseline", {}).get("failingCount", 0) >= 1
             and r.get("scans", {}).get("candidate", {}).get("failingCount") == 0,
             f"valOk={val_ok} scans={r.get('scans', {}).get('baseline')} "
             f"allBeyond64={r.get('scans', {}).get('baselineFailingAllAtOrAfter64')}")
    r = get("place_before64_bothfail")
    e = face_entry(r, 2)
    expected_err = [f"triangle {e['slot']} winds against its vertex normals"] if e and e["slot"] is not None else []
    gate("blindspot:place_before64_bothfail:precise_validation_blames_target_slot",
         e is not None and e["slot"] is not None and e["slot"] < 64
         and r.get("probeMeta", {}).get("baseline", {}).get("validation", {}).get("errors") == expected_err,
         f"slot={e['slot'] if e else None} expected={expected_err} "
         f"errors={r.get('probeMeta', {}).get('baseline', {}).get('validation', {}).get('errors')}")

    # Corruption cases: raw writer refusals preserved exactly.
    cases = corrupt.get("cases", {}) if isinstance(corrupt, dict) else {}
    if "error" in corrupt:
        gate("corrupt:run", False, corrupt["error"])
    for name in sorted(cases):
        c = cases[name]
        if c["expectThrow"]:
            ok = (c["baselineThrew"] and c["candidateThrew"]
                  and c["baselineMessage"] == c["candidateMessage"]
                  and c["baselineMessage"] != ""
                  and not c["baselineExists"] and not c["candidateExists"]
                  and c["candidatePhase"] == "writeGlb")
            detail = (f"base={c['baselineMessage']!r} cand={c['candidateMessage']!r} "
                      f"phase={c['candidatePhase']} exists={c['baselineExists']}/{c['candidateExists']}")
        elif name == "valid_control":
            ok = (not c["baselineThrew"] and not c["candidateThrew"]
                  and c["baselineExists"] and c["candidateExists"]
                  and c.get("baselineSha256") == c.get("candidateSha256")
                  and c["overlay"].get("splitsCount") == 0
                  and c["baselineValidation"].get("ok") is True
                  and c["candidateValidation"].get("ok") is True)
            detail = f"shaEqual={c.get('baselineSha256') == c.get('candidateSha256')}"
        elif name == "valid_failing":
            ok = (not c["baselineThrew"] and not c["candidateThrew"]
                  and c["baselineValidation"].get("ok") is False
                  and c["baselineValidation"].get("errors") ==
                  ["triangle 0 winds against its vertex normals"]
                  and c["candidateValidation"].get("ok") is True
                  and c["overlay"].get("splitsCount") == 2
                  and c.get("candidateMajFail") == 0 and c.get("candidateSumFail") == 0
                  and c.get("baselineFailingSlots") == [0])
            detail = (f"baseVal={c['baselineValidation']} candValOk="
                      f"{c['candidateValidation'].get('ok')} splits={c['overlay'].get('splitsCount')} "
                      f"baseFail={c.get('baselineFailingSlots')} candMaj={c.get('candidateMajFail')}")
        elif name == "degenerate_opposed":
            ok = (not c["baselineThrew"] and not c["candidateThrew"]
                  and c["baselineValidation"].get("errors") ==
                  ["triangle 1 winds against its vertex normals"]
                  and c["candidateValidation"].get("ok") is True
                  and c["overlay"].get("degenerateSlots") == 1
                  and c["overlay"].get("splitsCount") == 3
                  and c.get("candidateMajFail") == 0 and c.get("candidateSumFail") == 0)
            detail = (f"baseVal={c['baselineValidation']} overlay={c['overlay']}")
        else:
            ok = False
            detail = "unknown corrupt case expectation"
        gate(f"corrupt:{name}:precise", ok, detail)
    return gates


def verdict_from_gates(gates):
    if any(g["ok"] is False and g["name"].startswith("sanity:") for g in gates):
        return "PROSPECTIVE_INSUFFICIENT"
    if all(g["ok"] for g in gates):
        return "OVERLAY_CONFIRMED"
    if any(g["ok"] is False and g["name"].startswith(
            ("candidate:", "integrity:", "blindspot:", "corrupt:", "noop:")) for g in gates):
        return "OVERLAY_NOT_CONFIRMED"
    return "OVERLAY_MIXED"


def verify_freeze(freeze_path):
    freeze = json.loads(Path(freeze_path).read_text(encoding="utf-8"))
    bad = []
    for rel, expected in freeze["files"].items():
        exp = expected["sha256"] if isinstance(expected, dict) else expected
        p = Path(rel)
        if not p.is_file():
            bad.append(f"{rel}:missing")
        elif sha256_file(p) != exp:
            bad.append(f"{rel}:hash_mismatch")
    return freeze, bad


def compact_result(v):
    if "error" in v:
        return {"error": v["error"], "timings": v.get("timings", {})}
    return {
        "denominators": v["denominators"],
        "scansBaseline": v["scans"]["baseline"],
        "scansCandidate": v["scans"]["candidate"],
        "attributionBaseline": v["attributionBaseline"],
        "splits": v["splitsComparison"],
        "sizes": v["sizes"],
        "shading": v["shading"],
        "blenderBaselineMajFail": v["blenderBaseline"]["majorityFail"],
        "blenderCandidateMajFail": v["blenderCandidate"]["majorityFail"],
        "candidateBlenderMaterialOutsideSensitive":
            v["candidateBlenderMaterialOutsideSensitive"],
        "expectedNativeValidation": v["expectedNativeValidation"],
        "probeBaselineValidation": v["probeMeta"]["baseline"]["validation"],
        "probeCandidateValidation": v["probeMeta"]["candidate"]["validation"],
        "timings": v["timings"],
        "baselineGlbSha256": v.get("baselineGlbSha256"),
        "candidateGlbSha256": v.get("candidateGlbSha256"),
    }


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
        print("W92EVAL no blender.exe found")
        return 2
    root.mkdir(parents=True, exist_ok=True)
    (root / "tmp").mkdir(exist_ok=True)

    if args.mode == "dev":
        results_dir = root / "results-dev"
        results_dir.mkdir(parents=True, exist_ok=True)
        manifest = {}
        cmap = root / "controls-dev" / "manifest.json"
        if cmap.is_file():
            manifest = json.loads(cmap.read_text(encoding="utf-8"))
        specs = []
        controls_dir = root / "controls-dev"
        for ply in sorted(controls_dir.glob("*.ply")):
            specs.append({"label": ply.stem, "ply": str(ply), **CONTROL_OPTS})
        retained_notes = []
        for ret in RETAINED:
            p = Path(ret["ply"])
            if p.is_file() and sha256_file(p) == ret["sha256"]:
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
            watch = [t["face"] for t in manifest.get(spec["label"], {}).get("targets", [])]
            results[spec["label"]] = run_fixture(spec, root, results_dir, probe_exe,
                                                 blender_exe, watch)
        corrupt = run_corrupt(root, results_dir, probe_exe)
        summary = {"mode": "dev", "retained": retained_notes,
                   "labels": sorted(results),
                   "totalWall": time.time() - t_all,
                   "corrupt": corrupt,
                   "results": {k: compact_result(v) for k, v in sorted(results.items())}}
        out = results_dir / "summary-dev.json"
        out.write_text(json.dumps(summary, indent=1, sort_keys=True,
                                  allow_nan=False) + "\n",
                       encoding="utf-8", newline="\n")
        print(f"W92EVAL dev done labels={summary['labels']} "
              f"totalWall={summary['totalWall']:.3f}s")
        return 0

    # prospective
    results_dir = root / "results"
    freeze_path = root / "FREEZE.json"
    freeze, bad = verify_freeze(freeze_path)
    if bad:
        print(f"W92EVAL prospective preflight FAIL: {bad[:5]}")
        return 2
    print(f"W92EVAL prospective preflight PASS files={len(freeze['files'])}")
    if args.preflight_only:
        return 0
    if results_dir.exists() and any(results_dir.rglob("*")):
        print("W92EVAL prospective results root not empty; refusing rerun")
        return 2
    results_dir.mkdir(parents=True, exist_ok=True)
    append_stage_record(results_dir, {"stage": "preflight",
                                      "freezeSha256": sha256_file(freeze_path),
                                      "filesChecked": len(freeze["files"])},
                        expected_sequence=["preflight", "run", "finalize"])
    t_all = time.time()
    controls_dir = root / "controls"
    _proc, wall = launch(
        "make-controls",
        [sys.executable, REPO / "tools" / "w92_make_controls.py",
         "--out", controls_dir, "--set", "prospective", "--assert-design"],
        cwd=root, env_extra={"TMP": str(root / "tmp"), "TEMP": str(root / "tmp")})
    if _proc.returncode != 0:
        print("W92EVAL prospective control generation failed")
        return 2
    manifest = json.loads((controls_dir / "manifest.json").read_text(encoding="utf-8"))
    specs = []
    for ply in sorted(controls_dir.glob("*.ply")):
        specs.append({"label": ply.stem, "ply": str(ply), **CONTROL_OPTS})
    results = {}
    for spec in specs:
        watch = [t["face"] for t in manifest.get(spec["label"], {}).get("targets", [])]
        results[spec["label"]] = run_fixture(spec, root, results_dir, probe_exe,
                                             blender_exe, watch)
        if "error" in results[spec["label"]]:
            print(f"W92EVAL prospective fixture {spec['label']} failed: "
                  f"{results[spec['label']]['error']}")
    corrupt = run_corrupt(root, results_dir, probe_exe)
    gates = prospective_gates(results, manifest, corrupt)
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
        "corrupt": corrupt,
        "results": {k: compact_result(v) for k, v in sorted(results.items())},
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
    print(f"W92EVAL prospective verdict={verdict} gates="
          f"{summary['gatesPassed']}/{summary['gatesTotal']} "
          f"manifestEntries={fin['entries']} wall={summary['totalWall']:.3f}s")
    return 0 if verdict == "OVERLAY_CONFIRMED" else 1


if __name__ == "__main__":
    sys.exit(main())
