#!/usr/bin/env python3
"""W95 baseline-vs-candidate production-path evaluator (evaluation only).

Modes:
  dev          Fresh dev controls + corruption cases + the two retained
               W66-diag synthetic PLYs (hash-verified) through both probe
               variants, plus Blender representatives and retained Blender
               imports. No freeze consulted.
  prospective  The single frozen run: verifies FREEZE.json (zero probe
               launches on mismatch), appends the W88 preflight stage,
               generates the disjoint prospective specs with the frozen
               generator, re-runs the float32 spec preflight BEFORE any
               probe launch (exit 2 on mismatch), then runs every fixture
               once, evaluates the preregistered gates, writes
               summary.json and finalizes with W88 strict finalization
               (tools/w88_verdict.py by reference; tools/w95_verify.py
               post-exit).

Both probe variants call the real exportGlbChecked seam; baseline links the
preserved pre-W95 surface_export.cpp, candidate links the current one. All
subprocesses are CPU-only foreground launches with TMP/TEMP and the Blender
user config pointed at scratch roots; cwd is the scratch root. Nothing is
deleted; no renders, saves or reconstruction happen here.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from w93_analyze import blender_prim0_side, blender_watertight_side, scan_prim  # noqa: E402
from w93_make_controls import sliver_preflight_problems  # noqa: E402
from w95_analyze import analyze_ply_pair, analyze_spec_pair  # noqa: E402
from w95_make_controls import float32_denominators, load_spec  # noqa: E402
from w88_verdict import append_stage_record, finalize_results, sha256_file  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
EXPECTED_GATES = 380
BLENDER_REPR = {"fold_bothfail", "place_after64", "dense_strip_65536", "wt_split_fill"}
WATERTIGHT_LABELS = {"wt_noop_fill", "wt_split_fill", "wt_split_fill_cross"}
EXPECTED_FAILING = {
    "flat_pass": [], "fold_bothfail": [2], "pinch_majority": [0],
    "pinch_sumonly": [0], "place_after64": [92], "sliver_mix": [],
    "bnd_65535_65534": [], "bnd_65536_65534_unused": [],
    "bnd_65536_65535_reserved": [], "bnd_65537_65536": [],
    "bnd_unusedbig": [], "dense_strip_65536": [],
    "split_stay_65535": [2], "split_cross_65536": [2], "split_single_cross": [0],
    "split_at_65537": [2],
    "wt_noop_fill": [], "wt_split_fill": [12], "wt_split_fill_cross": [12],
}
RETAINED = [
    {"label": "retained-ordinary",
     "ply": "D:/ARCMesh/W66-diag-20261212/dev-eval1/results/arms/ordinary/whole512_cand.ply",
     "sha256": "617cf2faeef7205d66ccbc033f09fb8605d59ead68fef705aa4b1d487cc2e22d",
     "majority": 3, "sum": 0},
    {"label": "retained-thingap",
     "ply": "D:/ARCMesh/W66-diag-20261212/dev-eval1/results/arms/thingap/whole512_cand.ply",
     "sha256": "abdf296e3ecc63724f3eadb90f04e4d70bb3ac6e15fccc1448b75937d96d22b4",
     "majority": 7, "sum": 2},
]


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


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def spec_preflight(controls_dir, manifest):
    """Recompute counts/maxRef/float32 denominators from spec binaries (no launches)."""
    problems = []
    for label, entry in sorted(manifest.items()):
        spec_path = controls_dir / entry["specFile"]
        if not spec_path.is_file():
            problems.append(f"{label}:missing spec")
            continue
        spec = load_spec(spec_path)
        dens = float32_denominators(spec)
        max_ref = int(spec["atlasTris"].max()) if len(spec["atlasTris"]) else -1
        if max_ref != entry["baselineMaxReferenced"]:
            problems.append(f"{label}:maxRef {max_ref} != {entry['baselineMaxReferenced']}")
        if len(spec["atlasSource"]) != entry["atlasVertices"]:
            problems.append(f"{label}:atlasVertices mismatch")
        if len(spec["atlasTris"]) != entry["atlasTriangles"]:
            problems.append(f"{label}:atlasTriangles mismatch")
        if len(spec["meshPos"]) != entry["meshVertices"] or len(spec["meshTris"]) != entry["meshTriangles"]:
            problems.append(f"{label}:mesh counts mismatch")
        if dens != entry["denominatorsFloat32"]:
            problems.append(f"{label}:denominators {dens} != manifest {entry['denominatorsFloat32']}")
        if entry.get("compKind") == "sliver":
            problems += [f"{label}: {p}" for p in sliver_preflight_problems(spec, dens)]
    return problems


def run_blender_side(label, side, glb_path, out_json, root, blender_exe, tmp_dir, timings):
    cfg_dir = root / "blender-config" / f"{label}-{side}"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    proc, wall = launch(f"blender:{label}:{side}",
                        [blender_exe, "--background", "--factory-startup", "--python",
                         REPO / "tools" / "w91_blender_check.py", "--",
                         "--glb", glb_path, "--json", out_json],
                        cwd=root,
                        env_extra={"TMP": str(tmp_dir), "TEMP": str(tmp_dir),
                                   "BLENDER_USER_CONFIG": str(cfg_dir)})
    timings[f"blender{side.capitalize()}Wall"] = wall
    if proc.returncode != 0 or not out_json.is_file():
        return {"error": f"blender rc={proc.returncode}"}
    t1 = time.time()
    try:
        if label in WATERTIGHT_LABELS:
            side_data = blender_watertight_side(str(glb_path), str(out_json))
        else:
            side_data = blender_prim0_side(str(glb_path), str(out_json))
    except Exception as exc:  # noqa: BLE001
        side_data = {"error": f"blender analyze: {exc}"}
    timings[f"blenderAnalyze{side.capitalize()}Wall"] = time.time() - t1
    return side_data


def run_spec_fixture(manifest_entry, label, spec_path, root, results_dir,
                     base_exe, cand_exe, blender_exe):
    timings = {}
    out_dir = results_dir / label
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = root / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    kind = manifest_entry["kind"]
    policy = "preserve" if kind == "preserve" else "watertight"
    probes = {}
    glbs = {}
    for side, exe in (("baseline", base_exe), ("candidate", cand_exe)):
        glb_path = out_dir / f"{label}-{side}.glb"
        json_path = out_dir / f"probe-{side}.json"
        proc, wall = launch(f"probe:{label}:{side}",
                            [exe, "--mode", "export", "--spec", spec_path,
                             "--policy", policy, "--glb", glb_path, "--out", json_path],
                            cwd=root, env_extra={"TMP": str(tmp_dir), "TEMP": str(tmp_dir)})
        timings[f"probe{side.capitalize()}Wall"] = wall
        if not json_path.is_file():
            return {"label": label, "error": f"{side} probe produced no JSON rc={proc.returncode}",
                    "timings": timings}
        probes[side] = load_json(json_path)
        glbs[side] = glb_path
    if kind == "watertight_refusal":
        return {"label": label, "kind": kind, "probes": probes, "timings": timings,
                "baselineExists": bool(glbs["baseline"].is_file()),
                "candidateExists": bool(glbs["candidate"].is_file())}
    for side in ("baseline", "candidate"):
        if probes[side]["result"]["threw"] or probes[side]["refused"]:
            return {"label": label, "kind": kind,
                    "error": f"{side}: threw={probes[side]['result']['message']!r} "
                             f"refused={probes[side]['refused']}",
                    "probes": probes, "timings": timings}
    t0 = time.time()
    result = analyze_spec_pair(label, str(spec_path), str(glbs["baseline"]),
                               str(glbs["candidate"]), probes["baseline"], probes["candidate"])
    timings["analyzeWall"] = time.time() - t0
    result["kind"] = kind
    result["timings"] = timings
    result["baselineGlbSha256"] = sha256_file(glbs["baseline"])
    result["candidateGlbSha256"] = sha256_file(glbs["candidate"])
    if label in BLENDER_REPR:
        blender_sides = {}
        for side in ("baseline", "candidate"):
            blender_sides[side] = run_blender_side(label, side, glbs[side],
                                                   out_dir / f"blender-{side}.json",
                                                   root, blender_exe, tmp_dir, timings)
        result["blender"] = blender_sides
    return result


def run_retained(root, results_dir, base_exe, cand_exe, blender_exe):
    tmp_dir = root / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for entry in RETAINED:
        label = entry["label"]
        ply_path = Path(entry["ply"])
        rec = {"label": label, "ply": entry["ply"],
               "hashOk": bool(ply_path.is_file() and sha256_file(ply_path) == entry["sha256"]),
               "expectedMajority": entry["majority"], "expectedSum": entry["sum"],
               "timings": {}}
        out_dir = results_dir / label
        out_dir.mkdir(parents=True, exist_ok=True)
        if not rec["hashOk"]:
            rec["error"] = "retained PLY missing or hash mismatch"
            out[label] = rec
            continue
        probes = {}
        glbs = {}
        failed = False
        for side, exe in (("baseline", base_exe), ("candidate", cand_exe)):
            glb_path = out_dir / f"{label}-{side}.glb"
            json_path = out_dir / f"probe-{side}.json"
            proc, wall = launch(f"probe-ply:{label}:{side}",
                                [exe, "--mode", "export-ply", "--ply", ply_path,
                                 "--glb", glb_path, "--out", json_path],
                                cwd=root, env_extra={"TMP": str(tmp_dir), "TEMP": str(tmp_dir)})
            rec["timings"][f"probe{side.capitalize()}Wall"] = wall
            if not json_path.is_file():
                rec["error"] = f"{side} probe-ply produced no JSON rc={proc.returncode}"
                failed = True
                break
            probes[side] = load_json(json_path)
            glbs[side] = glb_path
            if probes[side]["result"]["threw"] or probes[side]["refused"]:
                rec["error"] = f"{side}: {probes[side]['result']['message']!r}"
                failed = True
                break
        if failed:
            out[label] = rec
            continue
        t0 = time.time()
        analyzed = analyze_ply_pair(label, str(glbs["baseline"]), str(glbs["candidate"]),
                                    probes["baseline"], probes["candidate"])
        rec["timings"]["analyzeWall"] = time.time() - t0
        rec.update(analyzed)
        rec["baselineGlbSha256"] = sha256_file(glbs["baseline"])
        rec["candidateGlbSha256"] = sha256_file(glbs["candidate"])
        blender_sides = {}
        for side in ("baseline", "candidate"):
            blender_sides[side] = run_blender_side(label, side, glbs[side],
                                                   out_dir / f"blender-{side}.json",
                                                   root, blender_exe, tmp_dir, rec["timings"])
        rec["blender"] = blender_sides
        out[label] = rec
    return out


def run_corrupt(root, results_dir, base_exe, cand_exe):
    tmp_dir = root / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    merged = {}
    walls = {}
    for side_name, exe in (("baseline", base_exe), ("candidate", cand_exe)):
        cdir = results_dir / "corrupt" / side_name
        cdir.mkdir(parents=True, exist_ok=True)
        out_json = results_dir / "corrupt" / f"corrupt-{side_name}.json"
        proc, wall = launch(f"probe:corrupt:{side_name}",
                            [exe, "--mode", "corrupt", "--work-dir", cdir / "cases",
                             "--out", out_json],
                            cwd=root, env_extra={"TMP": str(tmp_dir), "TEMP": str(tmp_dir)})
        walls[side_name] = wall
        if proc.returncode != 0 or not out_json.is_file():
            merged["error"] = f"corrupt {side_name} rc={proc.returncode}"
            continue
        data = load_json(out_json)
        for case in data["cases"]:
            entry = merged.setdefault(case["name"], {})
            entry[side_name] = {"threw": case["result"]["threw"],
                                "message": case["result"]["message"],
                                "exists": case["result"]["exists"],
                                "phase": case["candidatePhase"],
                                "validation": case["result"]["validation"],
                                "report": case["result"]["report"]}
            glb = cdir / "cases" / case["name"] / "out.glb"
            if glb.is_file():
                entry[f"{side_name}Sha256"] = sha256_file(glb)
                try:
                    sc = scan_prim(str(glb))
                    entry[f"{side_name}MajFail"] = int(sc["majFail"].sum())
                    entry[f"{side_name}SumFail"] = int(sc["sumFail"].sum())
                    entry[f"{side_name}Vertices"] = int(len(sc["pos"]))
                except Exception as exc:  # noqa: BLE001
                    entry[f"{side_name}ScanError"] = str(exc)
            entry["expectThrow"] = case["expectThrow"]
    return {"cases": merged, "walls": walls}


def val_of(probe_result):
    v = probe_result.get("validation", {})
    return {"ok": v.get("ok"), "errors": v.get("errors", [])}


def build_spec_gates(results, manifest, corrupt):
    gates = []

    def gate(name, ok, detail=""):
        gates.append({"name": name, "ok": bool(ok), "detail": str(detail)[:800]})

    results_by_label = {}
    for label in sorted(manifest):
        entry = manifest[label]
        kind = entry["kind"]
        r = results.get(label, {})
        results_by_label[label] = r
        if kind == "watertight_refusal":
            probes = r.get("probes", {})
            gate(f"sanity:{label}:run", "error" not in r and bool(probes), str(r.get("error", "")))
            bm = probes.get("baseline", {}).get("result", {}).get("message", "")
            cm = probes.get("candidate", {}).get("result", {}).get("message", "")
            gate(f"refusal:{label}:identical_no_file",
                 bm != "" and bm == cm and r.get("baselineExists") is False
                 and r.get("candidateExists") is False,
                 f"baseline={bm!r} candidate={cm!r} exists={r.get('baselineExists')}/{r.get('candidateExists')}")
            continue
        if "error" in r:
            gate(f"sanity:{label}:run", False, r.get("error", ""))
            continue
        gate(f"sanity:{label}:run", True, label)
        caller_b = r.get("probeBaselineMeta", {}).get("callerUnchanged", {})
        caller_c = r.get("probeCandidateMeta", {}).get("callerUnchanged", {})
        gate(f"sanity:{label}:variant_records",
             r.get("probeBaselineMeta", {}).get("variant") == "base"
             and r.get("probeCandidateMeta", {}).get("variant") == "cand"
             and caller_b.get("meshEqual") is True and caller_b.get("layoutEqual") is True
             and caller_b.get("textureEqual") is True
             and caller_c.get("meshEqual") is True and caller_c.get("layoutEqual") is True
             and caller_c.get("textureEqual") is True
             and r.get("probeBaselineMeta", {}).get("input") == r.get("probeCandidateMeta", {}).get("input"),
             f"base={r.get('probeBaselineMeta')} cand={r.get('probeCandidateMeta')}")
        exp = r.get("expectedValidation", {})
        gate(f"sanity:{label}:baseline_validation_precise",
             val_of(r.get("probeBaseline", {})) == exp.get("baseline"),
             f"actual={val_of(r.get('probeBaseline', {}))} expected={exp.get('baseline')}")
        gate(f"sanity:{label}:candidate_validation_precise",
             val_of(r.get("probeCandidate", {})) == exp.get("candidate"),
             f"actual={val_of(r.get('probeCandidate', {}))} expected={exp.get('candidate')}")
        cand_scan = r["scans"]["candidate"]
        gate(f"candidate:{label}:fullscan_both_predicates_zero",
             cand_scan["majorityFail"] == 0 and cand_scan["sumFail"] == 0
             and cand_scan["failingCount"] == 0 and cand_scan["n"] > 0, str(cand_scan))
        pcx = r["perCorner"]
        gate(f"integrity:{label}:per_corner_pos_uv_png_exact",
             pcx["positionByteMismatches"] == 0 and pcx["uvByteMismatches"] == 0
             and pcx["pngEqual"] is True, str(pcx))
        gate(f"integrity:{label}:welded_topology_identical",
             r["welded"]["triplesMismatchSlots"] == 0 and r["welded"]["auditsEqual"],
             str(r["welded"]))
        gate(f"integrity:{label}:unaffected_normals_exact",
             r["unaffectedNormals"]["mismatchCount"] == 0, str(r["unaffectedNormals"]))
        scmp = r["splitsComparison"]
        gate(f"integrity:{label}:splits_exact_expected",
             scmp["setsEqual"] and scmp["actualCount"] == scmp["expectedCount"]
             and r["sizes"]["vertexDelta"] == scmp["actualCount"],
             f"actual={scmp['actualCount']} expected={scmp['expectedCount']} "
             f"missing={scmp['missingFromCandidate'][:3]} extra={scmp['extraInCandidate'][:3]}")
        gate(f"integrity:{label}:split_geo_bytes",
             r["splitNormals"]["mismatchVsGeoFloat32"] == 0, str(r["splitNormals"]))
        sz = r["sizes"]
        width_changed = r["glbBaseline"]["componentType"] != r["glbCandidate"]["componentType"]
        gate(f"integrity:{label}:size_formula",
             sz["vertexDelta"] == sz["splitsCount"]
             and sz["coreDeltaBytes"] - 64 <= sz["byteDelta"] <= sz["coreDeltaBytes"] + 256
             and (sz["splitsCount"] > 0 or width_changed or sz["byteDelta"] == 0),
             f"vDelta={sz['vertexDelta']} splits={sz['splitsCount']} delta={sz['byteDelta']} "
             f"core={sz['coreDeltaBytes']} widthChanged={width_changed}")
        ew = r["expectedWidths"]
        gate(f"integrity:{label}:index_widths_expected",
             (r["glbBaseline"]["componentType"] == 5123) == ew["baselineUint16"]
             and (r["glbCandidate"]["componentType"] == 5123) == ew["candidateUint16"],
             f"baseComp={r['glbBaseline']['componentType']} candComp={r['glbCandidate']['componentType']} "
             f"expected={ew} baseMax={r['glbBaseline']['referencedMax']} "
             f"candMax={r['glbCandidate']['referencedMax']}")
        gate(f"integrity:{label}:candidate_no_reserved",
             r["glbCandidate"]["reservedCount"] == 0,
             f"reserved={r['glbCandidate']['reservedCount']}")
        gate(f"integrity:{label}:baseline_no_reserved",
             r["glbBaseline"]["reservedCount"] == 0,
             f"reserved={r['glbBaseline']['reservedCount']}")
        gate(f"noop:{label}:conditional_parity",
             (sz["splitsCount"] == 0) == bool(sz["byteParity"]),
             f"splits={sz['splitsCount']} parity={sz['byteParity']}")
        if label == "nearzero":
            base_fail = set(r["scans"]["baseline"]["failingSlots"])
            sens = set(r["sensitiveSlotsBaseline"])
            gate(f"baseline-pattern:{label}:sensitive_only_failures",
                 len(sens) > 0 and base_fail <= sens,
                 f"baseFail={sorted(base_fail)} sensitive={sorted(sens)}")
        else:
            exp_fail = EXPECTED_FAILING.get(label)
            gate(f"baseline-pattern:{label}:failing_set",
                 exp_fail is not None
                 and r["scans"]["baseline"]["failingSlots"] == exp_fail,
                 f"actual={r['scans']['baseline']['failingSlots']} expected={exp_fail}")
        dens = r["denominators"]
        gate(f"denominators:{label}:float32_spec_match",
             dens["specFloat32"] == entry.get("denominatorsFloat32")
             and dens["baselineGlbNondegenerate"] == dens["specFloat32"]["nondegenerate"]
             and dens["candidateGlbNondegenerate"] == dens["specFloat32"]["nondegenerate"]
             and dens["matchedNondegenerate"] == dens["specFloat32"]["nondegenerate"],
             f"dens={dens} manifest={entry.get('denominatorsFloat32')}")
        if label in WATERTIGHT_LABELS:
            f = r["fill"]
            gate(f"fill:{label}:present_both_nonzero",
                 f.get("baselinePresent") is True and f.get("candidatePresent") is True
                 and f.get("inferredFacesBaseline") == 2 and f.get("inferredFacesCandidate") == 2
                 and f.get("baselineTriangles") == 2 and f.get("candidateTriangles") == 2,
                 str(f))
            gate(f"fill:{label}:data_equal",
                 f.get("posBytesEqual") is True and f.get("norBytesEqual") is True
                 and f.get("indicesEqual") is True
                 and f.get("materialBaseline") == 1 and f.get("materialCandidate") == 1
                 and f.get("materialsJsonEqual") is True and f.get("modeEqual") is True
                 and f.get("baselineVertices") == f.get("candidateVertices"),
                 str(f))

    for label in sorted(BLENDER_REPR):
        r = results_by_label.get(label, {})
        b = r.get("blender", {})
        for side in ("baseline", "candidate"):
            s = b.get(side, {})
            if label in WATERTIGHT_LABELS:
                ok = (s.get("passed") is True and s.get("meshObjects") == 1
                      and s.get("blenderPolygons") == s.get("glbTrianglesTotal")
                      and s.get("finiteLoopDots") == s.get("totalLoopDots"))
            else:
                ok = (s.get("fitOk") is True and s.get("matchedSlots") == s.get("glbSlots")
                      and s.get("orderMatches") == s.get("glbSlots"))
            gate(f"blender:{label}:{side}_import", ok, str(s)[:500])
        if label in WATERTIGHT_LABELS:
            ok = b.get("candidate", {}).get("passed") is True
            gate(f"blender:{label}:candidate_no_new_majority", ok,
                 f"watertight combined-poly import only: {b.get('candidate')}")
        else:
            cand_maj = set(b.get("candidate", {}).get("majorityFailSlots", []))
            base_maj = set(b.get("baseline", {}).get("majorityFailSlots", []))
            sens = set(r.get("sensitiveSlotsCandidate", []))
            gate(f"blender:{label}:candidate_no_new_majority",
                 cand_maj <= base_maj and cand_maj <= sens,
                 f"cand={sorted(cand_maj)} base={sorted(base_maj)} candSensitive={sorted(sens)}")
        if label in ("fold_bothfail", "place_after64"):
            gate(f"blender:{label}:baseline_majority_fires",
                 b.get("baseline", {}).get("majorityFail", 0) >= 1
                 and b.get("candidate", {}).get("majorityFail", 1) == 0,
                 f"base={b.get('baseline', {}).get('majorityFail')} "
                 f"cand={b.get('candidate', {}).get('majorityFail')}")

    r = results_by_label.get("place_after64", {})
    base_fail = r.get("scans", {}).get("baseline", {}).get("failingSlots", [])
    gate("blindspot:place_after64:winding_blindspot",
         r.get("expectedValidation", {}).get("baseline") == {"ok": True, "errors": []}
         and len(base_fail) >= 1 and min(base_fail) >= 64
         and r.get("scans", {}).get("candidate", {}).get("failingCount") == 0,
         f"baseFail={base_fail} exp={r.get('expectedValidation')}")
    r = results_by_label.get("pinch_majority", {})
    bscan = r.get("scans", {}).get("baseline", {})
    gate("blindspot:pinch_majority:majority_invisible_to_validator",
         r.get("expectedValidation", {}).get("baseline") == {"ok": True, "errors": []}
         and bscan.get("majorityFail", 0) >= 1 and bscan.get("sumFail", 1) == 0
         and r.get("scans", {}).get("candidate", {}).get("failingCount") == 0,
         f"baseScan={bscan} exp={r.get('expectedValidation')}")

    cases = corrupt.get("cases", {}) if isinstance(corrupt, dict) else {}
    gate("corrupt:run", "error" not in corrupt and len(cases) == 13,
         f"cases={len(cases)} corrupt={corrupt.get('error') if isinstance(corrupt, dict) else corrupt}")
    for name in sorted(cases):
        c = cases[name]
        prod, cand = c.get("baseline", {}), c.get("candidate", {})
        if c.get("expectThrow"):
            ok = (prod.get("threw") is True and cand.get("threw") is True
                  and prod.get("message", "") != ""
                  and prod.get("message") == cand.get("message")
                  and prod.get("exists") is False and cand.get("exists") is False
                  and cand.get("phase") == "exportGlbChecked")
            detail = f"base={prod.get('message')!r} cand={cand.get('message')!r} phase={cand.get('phase')}"
        elif name == "valid_control":
            ok = (prod.get("threw") is False and cand.get("threw") is False
                  and c.get("baselineSha256") is not None
                  and c.get("baselineSha256") == c.get("candidateSha256")
                  and prod.get("validation", {}).get("ok") is True
                  and cand.get("validation", {}).get("ok") is True
                  and c.get("candidateMajFail") == 0 and c.get("candidateSumFail") == 0)
            detail = f"shaEqual={c.get('baselineSha256') == c.get('candidateSha256')}"
        elif name == "valid_failing":
            ok = (prod.get("validation", {}).get("errors") ==
                  ["triangle 0 winds against its vertex normals"]
                  and cand.get("validation", {}).get("ok") is True
                  and c.get("candidateMajFail") == 0 and c.get("candidateSumFail") == 0
                  and c.get("candidateVertices", 0) == c.get("baselineVertices", -1) + 2)
            detail = f"baseVal={prod.get('validation')} candVerts={c.get('candidateVertices')}"
        elif name == "degenerate_opposed":
            ok = (prod.get("validation", {}).get("errors") ==
                  ["triangle 1 winds against its vertex normals"]
                  and cand.get("validation", {}).get("ok") is True
                  and c.get("candidateMajFail") == 0 and c.get("candidateSumFail") == 0
                  and c.get("candidateVertices", 0) == c.get("baselineVertices", -1) + 3)
            detail = f"baseVal={prod.get('validation')} candVerts={c.get('candidateVertices')}"
        else:
            ok = False
            detail = "unhandled corrupt case"
        gate(f"corrupt:{name}:precise", ok, detail)
    return gates


def build_retained_gates(retained):
    gates = []

    def gate(name, ok, detail=""):
        gates.append({"name": name, "ok": bool(ok), "detail": str(detail)[:800]})

    for entry in RETAINED:
        label = entry["label"]
        r = retained.get(label, {})
        gate(f"retained:{label}:hash_ok", r.get("hashOk") is True,
             f"ply={entry['ply']} sha256={entry['sha256']}")
        if "error" in r or "scans" not in r:
            gate(f"retained:{label}:run", False, r.get("error", "missing analysis"))
            continue
        bscan = r["scans"]["baseline"]
        cscan = r["scans"]["candidate"]
        gate(f"retained:{label}:baseline_counts",
             bscan["majorityFail"] == entry["majority"] and bscan["sumFail"] == entry["sum"],
             f"actual maj={bscan['majorityFail']} sum={bscan['sumFail']} "
             f"expected maj={entry['majority']} sum={entry['sum']}")
        gate(f"retained:{label}:candidate_zero",
             cscan["majorityFail"] == 0 and cscan["sumFail"] == 0 and cscan["failingCount"] == 0
             and cscan["n"] == bscan["n"] and cscan["n"] > 0, str(cscan))
        pcx = r["perCorner"]
        gate(f"retained:{label}:per_corner_pos_uv_png_exact",
             pcx["positionByteMismatches"] == 0 and pcx["uvByteMismatches"] == 0
             and pcx["pngEqual"] is True
             and r["unaffectedNormals"]["mismatchCount"] == 0
             and r["splitNormals"]["mismatchVsGeoFloat32"] == 0, str(pcx))
        gate(f"retained:{label}:welded_topology_identical",
             r["welded"]["triplesMismatchSlots"] == 0 and r["welded"]["auditsEqual"],
             str(r["welded"]))
        scmp = r["splitsComparison"]
        gate(f"retained:{label}:splits_exact_expected",
             scmp["setsEqual"] and scmp["actualCount"] == scmp["expectedCount"] > 0,
             f"actual={scmp['actualCount']} expected={scmp['expectedCount']}")
        exp = r.get("expectedValidation", {})
        gate(f"retained:{label}:candidate_validation_ok",
             val_of(r.get("probeCandidate", {})) == exp.get("candidate")
             and exp.get("candidate", {}).get("ok") is True,
             f"actual={val_of(r.get('probeCandidate', {}))} expected={exp.get('candidate')}")
        b = r.get("blender", {})
        for side in ("baseline", "candidate"):
            s = b.get(side, {})
            gate(f"retained:{label}:blender_{side}_import",
                 s.get("fitOk") is True and s.get("matchedSlots") == s.get("glbSlots")
                 and s.get("orderMatches") == s.get("glbSlots"), str(s)[:500])
        gate(f"retained:{label}:blender_baseline_majority_counts",
             b.get("baseline", {}).get("majorityFail") == entry["majority"],
             f"baseMaj={b.get('baseline', {}).get('majorityFail')} expected={entry['majority']}")
        cand_maj = set(b.get("candidate", {}).get("majorityFailSlots", []))
        base_maj = set(b.get("baseline", {}).get("majorityFailSlots", []))
        gate(f"retained:{label}:blender_candidate_no_new_majority",
             b.get("candidate", {}).get("majorityFail") == 0 and cand_maj <= base_maj,
             f"cand={sorted(cand_maj)} base={sorted(base_maj)}")
    return gates


def verdict_from_gates(gates):
    if any(not g["ok"] and g["name"].startswith("sanity:") for g in gates):
        return "PROSPECTIVE_INSUFFICIENT"
    if all(g["ok"] for g in gates):
        return "NORMAL_REPAIR_PRODUCTION_CONFIRMED"
    hard = ("candidate:", "integrity:", "blindspot:", "corrupt:", "noop:",
            "fill:", "refusal:", "blender:", "retained:")
    if any(not g["ok"] and g["name"].startswith(hard) for g in gates):
        return "NORMAL_REPAIR_PRODUCTION_NOT_CONFIRMED"
    return "NORMAL_REPAIR_PRODUCTION_MIXED"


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


def compact_spec_result(r):
    if "error" in r:
        return {"error": r["error"], "timings": r.get("timings", {})}
    if r.get("kind") == "watertight_refusal":
        return {"kind": r["kind"],
                "baselineMessage": r["probes"]["baseline"]["result"]["message"],
                "candidateMessage": r["probes"]["candidate"]["result"]["message"],
                "baselineExists": r.get("baselineExists"),
                "candidateExists": r.get("candidateExists"),
                "timings": r.get("timings", {})}
    return {
        "kind": r.get("kind"), "denominators": r["denominators"],
        "scansBaseline": r["scans"]["baseline"], "scansCandidate": r["scans"]["candidate"],
        "splits": r["splitsComparison"], "sizes": r["sizes"], "shading": r["shading"],
        "glbBaseline": r["glbBaseline"], "glbCandidate": r["glbCandidate"],
        "expectedWidths": r["expectedWidths"], "expectedValidation": r["expectedValidation"],
        "fill": r["fill"], "blender": r.get("blender"),
        "sensitiveBaseline": r["sensitiveSlotsBaseline"],
        "sensitiveCandidate": r["sensitiveSlotsCandidate"],
        "probeBaselineMeta": r.get("probeBaselineMeta"),
        "probeCandidateMeta": r.get("probeCandidateMeta"),
        "timings": r.get("timings", {}),
        "baselineGlbSha256": r.get("baselineGlbSha256"),
        "candidateGlbSha256": r.get("candidateGlbSha256"),
    }


def compact_retained_result(r):
    if "error" in r and "scans" not in r:
        return {"error": r.get("error"), "hashOk": r.get("hashOk"), "timings": r.get("timings", {})}
    return {
        "hashOk": r.get("hashOk"), "expectedMajority": r.get("expectedMajority"),
        "expectedSum": r.get("expectedSum"),
        "denominators": r.get("denominators"), "scansBaseline": r["scans"]["baseline"],
        "scansCandidate": r["scans"]["candidate"], "splits": r["splitsComparison"],
        "sizes": r["sizes"], "shading": r["shading"],
        "glbBaseline": r["glbBaseline"], "glbCandidate": r["glbCandidate"],
        "expectedWidths": r["expectedWidths"], "expectedValidation": r["expectedValidation"],
        "blender": r.get("blender"), "timings": r.get("timings", {}),
        "baselineGlbSha256": r.get("baselineGlbSha256"),
        "candidateGlbSha256": r.get("candidateGlbSha256"),
    }


def run_spec_suite(root, results_dir, controls_dir, manifest, base_exe, cand_exe, blender_exe):
    results = {}
    for label in sorted(manifest):
        entry = manifest[label]
        results[label] = run_spec_fixture(entry, label, controls_dir / entry["specFile"],
                                          root, results_dir, base_exe, cand_exe, blender_exe)
        if "error" in results[label]:
            print(f"W95EVAL fixture {label} failed: {results[label]['error']}")
    corrupt = run_corrupt(root, results_dir, base_exe, cand_exe)
    return results, corrupt


def generate_controls(mode, root, controls_dir):
    return launch(f"make-controls-{mode}",
                  [sys.executable, REPO / "tools" / "w95_make_controls.py",
                   "--out", controls_dir, "--set", mode, "--assert-design"],
                  cwd=root, env_extra={"TMP": str(root / "tmp"), "TEMP": str(root / "tmp")})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["dev", "prospective"])
    ap.add_argument("--base-exe", required=True)
    ap.add_argument("--cand-exe", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--preflight-only", action="store_true")
    args = ap.parse_args()
    root = Path(args.root)
    base_exe, cand_exe = Path(args.base_exe), Path(args.cand_exe)
    root.mkdir(parents=True, exist_ok=True)
    (root / "tmp").mkdir(exist_ok=True)

    if args.mode == "dev":
        blender_exe = find_blender()
        if blender_exe is None:
            print("W95EVAL no blender.exe found")
            return 2
        results_dir = root / "results-dev"
        results_dir.mkdir(parents=True, exist_ok=True)
        controls_dir = root / "controls-dev"
        proc, wall = generate_controls("dev", root, controls_dir)
        if proc.returncode != 0:
            print("W95EVAL dev control generation failed")
            return 2
        manifest = load_json(controls_dir / "manifest.json")
        problems = spec_preflight(controls_dir, manifest)
        print(f"W95EVAL dev spec preflight problems={problems}")
        if problems:
            return 2
        t_all = time.time()
        results, corrupt = run_spec_suite(root, results_dir, controls_dir, manifest,
                                          base_exe, cand_exe, blender_exe)
        retained = run_retained(root, results_dir, base_exe, cand_exe, blender_exe)
        gates = build_spec_gates(results, manifest, corrupt) + build_retained_gates(retained)
        verdict = verdict_from_gates(gates)
        summary = {"mode": "dev", "verdict": verdict, "labels": sorted(results),
                   "gates": gates, "gatesPassed": sum(1 for g in gates if g["ok"]),
                   "gatesTotal": len(gates), "expectedSpecGates": EXPECTED_GATES,
                   "totalWall": time.time() - t_all, "genWall": wall,
                   "corrupt": corrupt,
                   "results": {k: compact_spec_result(v) for k, v in sorted(results.items())},
                   "retained": {k: compact_retained_result(v) for k, v in sorted(retained.items())}}
        out = results_dir / "summary-dev.json"
        out.write_text(json.dumps(summary, indent=1, sort_keys=True, allow_nan=False) + "\n",
                       encoding="utf-8", newline="\n")
        print(f"W95EVAL dev verdict={verdict} gates={summary['gatesPassed']}/{summary['gatesTotal']} "
              f"wall={summary['totalWall']:.3f}s genWall={wall:.3f}s")
        for g in gates:
            if not g["ok"]:
                print("  FAIL", g["name"], "::", g["detail"][:300])
        return 0

    # prospective: freeze verification before any launch
    results_dir = root / "results"
    freeze_path = root / "FREEZE.json"
    freeze, bad = verify_freeze(freeze_path)
    if bad:
        print(f"W95EVAL prospective preflight FAIL: {bad[:5]}")
        return 2
    print(f"W95EVAL prospective freeze preflight PASS files={len(freeze['files'])}")
    if args.preflight_only:
        return 0
    blender_exe = find_blender()
    if blender_exe is None:
        print("W95EVAL no blender.exe found")
        return 2
    if results_dir.exists() and any(results_dir.rglob("*")):
        print("W95EVAL prospective results root not empty; refusing rerun")
        return 2
    results_dir.mkdir(parents=True, exist_ok=True)
    append_stage_record(results_dir, {"stage": "preflight",
                                      "freezeSha256": sha256_file(freeze_path),
                                      "filesChecked": len(freeze["files"])},
                        expected_sequence=["preflight", "run", "finalize"])
    t_all = time.time()
    controls_dir = root / "controls"
    proc, gen_wall = generate_controls("prospective", root, controls_dir)
    if proc.returncode != 0:
        print("W95EVAL prospective control generation failed (zero probe launches)")
        return 2
    manifest = load_json(controls_dir / "manifest.json")
    problems = spec_preflight(controls_dir, manifest)
    if problems:
        print(f"W95EVAL prospective float32 spec preflight FAIL (zero probe launches): {problems[:5]}")
        return 2
    print("W95EVAL prospective float32 spec preflight PASS")
    keep = results_dir / "controls"
    keep.mkdir(exist_ok=True)
    for f in sorted(controls_dir.glob("*")):
        if f.is_file():
            shutil.copyfile(f, keep / f.name)
    results, corrupt = run_spec_suite(root, results_dir, controls_dir, manifest,
                                      base_exe, cand_exe, blender_exe)
    gates = build_spec_gates(results, manifest, corrupt)
    verdict = verdict_from_gates(gates)
    if len(gates) != EXPECTED_GATES:
        verdict = "PROSPECTIVE_INSUFFICIENT"
    summary = {
        "mode": "prospective", "verdict": verdict,
        "freezeSha256": sha256_file(freeze_path),
        "labels": sorted(results), "gates": gates,
        "gatesPassed": sum(1 for g in gates if g["ok"]), "gatesTotal": len(gates),
        "expectedGates": EXPECTED_GATES, "totalWall": time.time() - t_all,
        "genWall": gen_wall, "corrupt": corrupt,
        "results": {k: compact_spec_result(v) for k, v in sorted(results.items())},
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
    print(f"W95EVAL prospective verdict={verdict} gates={summary['gatesPassed']}/"
          f"{summary['gatesTotal']} manifestEntries={fin['entries']} wall={summary['totalWall']:.3f}s")
    return 0 if verdict == "NORMAL_REPAIR_PRODUCTION_CONFIRMED" else 1


if __name__ == "__main__":
    sys.exit(main())
