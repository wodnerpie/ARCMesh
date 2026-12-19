#!/usr/bin/env python3
"""W96 evaluator (evaluation only).

Modes:
  python tools/w96_evaluate.py dev --root DIR --base-exe EXE --cand-exe EXE
  python tools/w96_evaluate.py prospective --root DIR --base-exe EXE \
      --cand-exe EXE [--preflight-only]

Dev rehearses the full gate set on dev parameters. Prospective verifies
the freeze (zero probe launches on mismatch, and zero launches in
--preflight-only mode), appends the W88 preflight stage, generates the
prospective controls with the frozen generator, re-preflights the specs
before any probe launch, then runs seam (baseline preserved-W95 vs
candidate production surface_export, common current glb library), raw
validator/reader, derived malformed-count and capacity suites exactly
once, writes summary.json and finalizes W88-strict. Gates (140 total)
are frozen in Docs/07_validation/w96_preregistration.md; any other
count forces PROSPECTIVE_INSUFFICIENT. Nothing is deleted; a non-empty
prospective results root refuses a rerun.
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from w88_verdict import append_stage_record, finalize_results, sha256_file  # noqa: E402
from w93_make_controls import float32_denominators, sliver_preflight_problems  # noqa: E402
from w96_analyze import (  # noqa: E402
    expected_new_validation,
    expected_old_validation,
    fill_equality,
    flat_index_count,
    pair_equality,
    patch_primary_count,
    primary_index_count_from_json,
    scan_prim,
    sensitive_slots,
)
from w96_make_controls import load_spec

EXPECTED_GATES = 140
LIMIT = 4294967295

# Frozen raw-fixture expectations: label -> (new_ok, new_error_slot, counter, old_ok)
RAW_EXPECTED = {
    "raw_pass": (True, None, 0, True),
    "raw_slot63_sum": (False, 63, 0, False),
    "raw_slot64_sum": (False, 64, 0, True),
    "raw_last_sum": (False, 92, 0, True),
    "raw_majority_slot1": (True, None, 1, True),
    "raw_majority_late": (True, None, 1, True),
    "raw_degenerate_late": (True, None, 0, True),
    "raw_passing_negative": (True, None, 0, True),
    "raw_sum_and_majority": (False, 0, 1, False),
}

MALFORMED_CASES = [
    ("count34", 34, False, "index count 34 is not a multiple of 3"),
    ("count35", 35, False, "index count 35 is not a multiple of 3"),
    ("count0", 0, False, "the primitive has no triangles"),
    ("count34_badfirst", 34, True, "index count 34 is not a multiple of 3"),
]

CAPACITY_EXPECTED = [
    (0, 0, 0, True),
    (3, 3, 2, True),
    (LIMIT, LIMIT, 0, True),
    (LIMIT, LIMIT, 1, False),
    (LIMIT, 0, 1, False),
    (0, LIMIT, 1, False),
    (LIMIT - 1, LIMIT - 1, 1, True),
    (LIMIT - 1, LIMIT - 1, 2, False),
    (LIMIT - 2, LIMIT - 1, 1, True),
    (LIMIT - 2, LIMIT, 1, False),
    (LIMIT - 3, 0, 3, True),
    (LIMIT - 3, 0, 4, False),
    (LIMIT + 1, 0, 0, False),
    (0, LIMIT + 1, 0, False),
]


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=1, sort_keys=True, allow_nan=False) + "\n",
                          encoding="utf-8", newline="\n")


def run_cmd(cmd):
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    return proc, time.time() - t0


def run_probe(exe, args, out_json):
    """Run one probe launch; return record dict (never raises)."""
    rec = {"rc": None, "wall": 0.0, "stderrTail": "", "probe": {}}
    try:
        proc, wall = run_cmd([str(exe)] + args)
        rec["rc"] = proc.returncode
        rec["wall"] = wall
        rec["stderrTail"] = (proc.stderr or "")[-400:]
        if Path(out_json).is_file():
            try:
                rec["probe"] = load_json(out_json)
            except Exception as exc:  # recorded, gate will fail closed
                rec["stderrTail"] += f" json-parse:{exc}"
    except Exception as exc:
        rec["rc"] = -1
        rec["stderrTail"] = str(exc)[-400:]
    return rec


def generate_controls(set_name, root, controls_dir):
    cmd = [sys.executable, str(Path(__file__).resolve().parent / "w96_make_controls.py"),
           "--out", str(controls_dir), "--set", set_name, "--assert-design"]
    proc, wall = run_cmd(cmd)
    print(proc.stdout[-2000:])
    if proc.stderr:
        print(proc.stderr[-2000:], file=sys.stderr)
    return proc, wall


def spec_preflight(controls_dir, manifest):
    problems = []
    for label, entry in sorted(manifest.items()):
        spec_path = Path(controls_dir) / entry["specFile"]
        if not spec_path.is_file():
            problems.append(f"{label}: missing spec")
            continue
        try:
            spec = load_spec(spec_path)
        except Exception as exc:
            problems.append(f"{label}: load failed {exc}")
            continue
        dens = float32_denominators(spec)
        if dens != entry["denominatorsFloat32"]:
            problems.append(f"{label}: denominators mismatch {dens} vs manifest")
        if entry["compKind"] == "sliver":
            problems += [f"{label}: {p}" for p in sliver_preflight_problems(spec, dens)]
    return problems


def scan_summary(path):
    data = scan_prim(path)
    scan = data["scan"]
    return {
        "data": data,
        "vertices": int(len(data["pos"])),
        "slots": int(len(data["idx"])),
        "flatIndices": int(len(data["flat"])),
        "componentType": data["componentType"],
        "referencedMax": data["referencedMax"],
        "reservedCount": data["reservedCount"],
        "nondegenerate": int(sum(scan["nondeg"])),
        "majFailCount": int(sum(data["majFail"])),
        "sumFailCount": int(sum(data["sumFail"])),
        "failingSlots": [int(x) for x in range(len(data["failing"]))
                         if data["failing"][x]][:50],
        "sensitiveSlots": sensitive_slots(data),
        "expectedNew": expected_new_validation(data),
        "expectedOld": expected_old_validation(data),
    }


def compact_scan(s):
    if s is None:
        return None
    return {k: v for k, v in s.items() if k != "data"}


def run_seam_suite(results_dir, controls_dir, manifest, base_exe, cand_exe):
    results = {}
    for label, entry in sorted(manifest.items()):
        if entry["kind"] not in ("preserve", "watertight"):
            continue
        case_dir = results_dir / label
        case_dir.mkdir(parents=True, exist_ok=True)
        variants = {}
        for name, exe in (("base", base_exe), ("cand", cand_exe)):
            glb = case_dir / f"{name}.glb"
            out_json = case_dir / f"probe-{name}.json"
            rec = run_probe(exe, ["--mode", "export", "--spec", str(controls_dir / entry["specFile"]),
                                  "--policy", entry["kind"], "--glb", str(glb),
                                  "--out", str(out_json)], out_json)
            rec["glb"] = str(glb)
            rec["exists"] = glb.is_file()
            rec["sha256"] = sha256_file(glb) if glb.is_file() else None
            rec["bytes"] = glb.stat().st_size if glb.is_file() else 0
            variants[name] = rec
        entry_rec = {"manifest": entry, "variants": variants}
        if variants["base"]["exists"] and variants["cand"]["exists"]:
            try:
                b = scan_summary(Path(variants["base"]["glb"]))
                c = scan_summary(Path(variants["cand"]["glb"]))
                entry_rec["oracleBase"] = compact_scan(b)
                entry_rec["oracleCand"] = compact_scan(c)
                entry_rec["pair"] = pair_equality(b["data"], c["data"])
                if entry["kind"] == "watertight":
                    entry_rec["fill"] = fill_equality(b["data"], c["data"])
            except Exception as exc:
                entry_rec["oracleError"] = str(exc)
        results[label] = entry_rec
    return results


def run_raw_suite(results_dir, controls_dir, manifest, cand_exe):
    results = {}
    for label, entry in sorted(manifest.items()):
        if entry["kind"] != "raw":
            continue
        case_dir = results_dir / label
        case_dir.mkdir(parents=True, exist_ok=True)
        glb = case_dir / "cand.glb"
        out_json = case_dir / "probe-raw.json"
        rec = run_probe(cand_exe, ["--mode", "raw", "--spec",
                                   str(controls_dir / entry["specFile"]),
                                   "--policy", "preserve", "--raw", "1",
                                   "--glb", str(glb), "--out", str(out_json)], out_json)
        rec["glb"] = str(glb)
        rec["exists"] = glb.is_file()
        vrec = {"rc": None, "probe": {}}
        if glb.is_file():
            vout = case_dir / "validate-cand.json"
            vrec = run_probe(cand_exe, ["--mode", "validate", "--glb", str(glb),
                                        "--out", str(vout)], vout)
        entry_rec = {"manifest": entry, "raw": rec, "validate": vrec}
        if glb.is_file():
            try:
                entry_rec["oracle"] = compact_scan(scan_summary(glb))
            except Exception as exc:
                entry_rec["oracleError"] = str(exc)
        results[label] = entry_rec
    return results


def run_malformed_suite(results_dir, raw_results, cand_exe):
    results = {}
    # Patch counts DOWN from a 210-index raw file, so the declared count
    # stays inside its bufferView (the malformed-count fault in isolation).
    source = raw_results.get("raw_slot64_sum", {}).get("raw", {}).get("glb")
    for case_name, count, patch_bad, expected_msg in MALFORMED_CASES:
        case_dir = results_dir / "malformed" / case_name
        case_dir.mkdir(parents=True, exist_ok=True)
        patched = case_dir / f"{case_name}.glb"
        entry_rec = {"expectedCount": count, "patchFirstBad": patch_bad,
                     "expectedMessage": expected_msg, "patched": str(patched)}
        try:
            patch_primary_count(source, patched, count, patch_bad)
            entry_rec["patchedCount"] = primary_index_count_from_json(patched)
            entry_rec["patchedFlat"] = flat_index_count(patched)
        except Exception as exc:
            entry_rec["patchError"] = str(exc)
        if patched.is_file():
            vout = case_dir / "validate-cand.json"
            entry_rec["validate"] = run_probe(
                cand_exe, ["--mode", "validate", "--glb", str(patched),
                           "--out", str(vout)], vout)
        results[case_name] = entry_rec
    return results


def run_capacity(cand_exe, results_dir):
    out_json = results_dir / "capacity" / "probe-capacity.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    rec = run_probe(cand_exe, ["--mode", "capacity", "--out", str(out_json)], out_json)
    return rec


def validation_matches(probe_validation, oracle_scan):
    """Probe validation vs oracle new-validator expectation (+counts)."""
    if not probe_validation or not probe_validation.get("present"):
        return False, "validation absent"
    exp = oracle_scan["expectedNew"] if oracle_scan else None
    if exp is None:
        return False, "oracle absent"
    # vertices/triangles are assigned by the production validator once
    # the count checks pass (before both the index-value scan outcome is
    # known to be clean and the winding scan), so they are compared on
    # ok and winding-error outcomes; the error/ok/counter fields are
    # always compared.
    detail = (f"probe ok={probe_validation.get('ok')} errors={probe_validation.get('errors')} "
              f"majOnly={probe_validation.get('majorityOnlyTriangles')} "
              f"verts={probe_validation.get('vertices')} tris={probe_validation.get('triangles')} "
              f"oracle={exp} scanVerts={oracle_scan['vertices']} scanSlots={oracle_scan['slots']}")
    core = (bool(probe_validation.get("ok")) == exp["ok"] and
            list(probe_validation.get("errors") or []) == list(exp["errors"]) and
            int(probe_validation.get("majorityOnlyTriangles", -1)) == int(exp["majorityOnlyTriangles"]))
    if exp["ok"] or (exp["errors"] and exp["errors"][0].startswith("triangle")):
        core = core and int(probe_validation.get("vertices", -1)) == int(oracle_scan["vertices"]) \
            and int(probe_validation.get("triangles", -1)) == int(oracle_scan["slots"])
    return bool(core), detail


def _gate(gates, name, ok, detail):
    gates.append({"name": name, "ok": bool(ok), "detail": detail[:500]})


def build_gates(seam, raw, malformed, capacity):
    gates = []
    sanity_ok = True

    for label in sorted(seam):
        rec = seam[label]
        entry = rec["manifest"]
        vb, vc = rec["variants"]["base"], rec["variants"]["cand"]
        pb = vb.get("probe") or {}
        pc = vc.get("probe") or {}
        run_ok = (vb.get("rc") == 0 and vc.get("rc") == 0 and not pb.get("threw") and
                  not pc.get("threw") and not pb.get("refused") and not pc.get("refused") and
                  vb.get("exists") and vc.get("exists"))
        sanity_ok = sanity_ok and run_ok
        _gate(gates, f"{label}:sanity_run", run_ok,
              f"base rc={vb.get('rc')} cand rc={vc.get('rc')} baseExists={vb.get('exists')} candExists={vc.get('exists')}")
        _gate(gates, f"{label}:parity_bytes_identical",
              vb.get("sha256") is not None and vb.get("sha256") == vc.get("sha256"),
              f"base={vb.get('sha256')} cand={vc.get('sha256')}")
        ok_c, det_c = validation_matches((pc.get("validation") or {}), rec.get("oracleCand"))
        _gate(gates, f"{label}:validation_candidate_oracle", ok_c, det_c)
        ok_b, det_b = validation_matches((pb.get("validation") or {}), rec.get("oracleBase"))
        _gate(gates, f"{label}:validation_baseline_oracle", ok_b, det_b)
        oc, ob = rec.get("oracleCand") or {}, rec.get("oracleBase") or {}
        splits_exp = entry.get("splitsExpected")
        delta_c = (oc.get("vertices", -1) - int(entry["atlasVertices"])) if oc else None
        fullscan_ok = (oc.get("majFailCount") == 0 and oc.get("sumFailCount") == 0 and
                       ob.get("majFailCount") == 0 and ob.get("sumFailCount") == 0 and
                       delta_c == splits_exp)
        _gate(gates, f"{label}:integrity_fullscan_and_splits", fullscan_ok,
              f"cand maj/sum={oc.get('majFailCount')}/{oc.get('sumFailCount')} vertexDelta={delta_c} splitsExpected={splits_exp}")
        caller_ok = all(pb.get("callerUnchanged", {}).get(k) and pc.get("callerUnchanged", {}).get(k)
                        for k in ("meshEqual", "layoutEqual", "textureEqual"))
        _gate(gates, f"{label}:integrity_caller_unchanged", caller_ok,
              f"base={pb.get('callerUnchanged')} cand={pc.get('callerUnchanged')}")
        pair = rec.get("pair") or {}
        pair_ok = (pair.get("positionByteMismatches") == 0 and pair.get("uvByteMismatches") == 0 and
                   pair.get("pngEqual") is True and pair.get("weldedTriplesMismatchSlots") == 0 and
                   pair.get("edgeAuditsEqual") is True)
        _gate(gates, f"{label}:integrity_pair_equality", pair_ok, str(pair))
        if entry["kind"] == "watertight":
            fill = rec.get("fill") or {}
            fill_ok = (fill.get("presentBoth") is True and fill.get("posBytesEqual") is True and
                       fill.get("norBytesEqual") is True and fill.get("indicesEqual") is True and
                       fill.get("materialsJsonEqual") is True and
                       fill.get("baselineTriangles") == 2 and fill.get("candidateTriangles") == 2 and
                       fill.get("inferredFacesBaseline") == fill.get("inferredFacesCandidate") and
                       (pc.get("fillInferredFaces") or 0) == 2)
            _gate(gates, f"{label}:fill_data_equal", fill_ok, str(fill))

    for label in sorted(raw):
        rec = raw[label]
        exp_ok, exp_slot, exp_counter, exp_old_ok = RAW_EXPECTED[label]
        probe_raw = rec["raw"].get("probe") or {}
        val = ((rec.get("validate") or {}).get("probe") or {}).get("validation") or {}
        reader = ((rec.get("validate") or {}).get("probe") or {}).get("reader") or {}
        oracle = rec.get("oracle") or {}
        run_ok = (rec["raw"].get("rc") == 0 and not probe_raw.get("threw") and
                  rec["raw"].get("exists") and (rec.get("validate") or {}).get("rc") == 0)
        sanity_ok = sanity_ok and run_ok
        _gate(gates, f"{label}:sanity_raw_run", run_ok,
              f"raw rc={rec['raw'].get('rc')} exists={rec['raw'].get('exists')}")
        ok_v, det_v = validation_matches(val, oracle if oracle else None)
        _gate(gates, f"{label}:raw_validation_oracle", ok_v, det_v)
        reader_ok = (reader.get("threw") is False and
                     int(reader.get("indices", -1)) == int(oracle.get("flatIndices", -2)) and
                     int(reader.get("positions", -1)) == int(oracle.get("vertices", -2)))
        _gate(gates, f"{label}:raw_reader_oracle", reader_ok,
              f"reader={reader} flat={oracle.get('flatIndices')} verts={oracle.get('vertices')}")
        exp_new = oracle.get("expectedNew") or {}
        exp_old = oracle.get("expectedOld") or {}
        slot_now = None
        if exp_new.get("errors") and exp_new["errors"][0].startswith("triangle"):
            slot_now = int(exp_new["errors"][0].split()[1])
        blind_ok = (exp_new.get("ok") == exp_ok and slot_now == exp_slot and
                    int(exp_new.get("majorityOnlyTriangles", -1)) == exp_counter and
                    exp_old.get("ok") == exp_old_ok)
        _gate(gates, f"{label}:blindspot_old_new", blind_ok,
              f"expectedNew={exp_new} expectedOld={exp_old} frozen={(exp_ok, exp_slot, exp_counter, exp_old_ok)}")
        _gate(gates, f"{label}:raw_margins_clear", oracle.get("sensitiveSlots") == [] and bool(oracle),
              f"sensitive={oracle.get('sensitiveSlots')}")

    for case_name in sorted(malformed):
        rec = malformed[case_name]
        probe = (rec.get("validate") or {}).get("probe") or {}
        val = probe.get("validation") or {}
        reader = probe.get("reader") or {}
        expected_msg = rec["expectedMessage"]
        _gate(gates, f"malformed_{case_name}:patch_oracle",
              rec.get("patchedCount") == rec["expectedCount"] and
              rec.get("patchedFlat") == rec["expectedCount"],
              f"patchedCount={rec.get('patchedCount')} flat={rec.get('patchedFlat')} err={rec.get('patchError')}")
        _gate(gates, f"malformed_{case_name}:validator_count_error",
              val.get("ok") is False and list(val.get("errors") or []) == [expected_msg],
              f"errors={val.get('errors')}")
        _gate(gates, f"malformed_{case_name}:reader_count_error",
              reader.get("threw") is True and expected_msg in str(reader.get("message")),
              f"reader={reader.get('threw')} message={str(reader.get('message'))[:200]}")
        joined = " ".join(val.get("errors") or []) + " " + str(reader.get("message"))
        _gate(gates, f"malformed_{case_name}:count_precedence",
              list(val.get("errors") or []) == [expected_msg] and
              "out of range for" not in joined and "index 200" not in joined,
              f"joinedErrors={joined[:300]}")

    cases = ((capacity.get("probe") or {}).get("cases") or [])
    for i, (mesh, atlas, splits, fits) in enumerate(CAPACITY_EXPECTED):
        got = cases[i] if i < len(cases) else {}
        ok = (int(got.get("mesh", -1)) == mesh and int(got.get("atlas", -1)) == atlas and
              int(got.get("splits", -1)) == splits and bool(got.get("fits")) == fits)
        _gate(gates, f"capacity_case_{i}:fits_matches", ok,
              f"expected mesh={mesh} atlas={atlas} splits={splits} fits={fits} got={got}")
    return gates, sanity_ok


def verdict_from_gates(gates, sanity_ok):
    if len(gates) != EXPECTED_GATES:
        return "PROSPECTIVE_INSUFFICIENT"
    if not sanity_ok:
        return "PROSPECTIVE_INSUFFICIENT"
    if all(g["ok"] for g in gates):
        return "GLB_COMPLETENESS_CONFIRMED"
    return "GLB_COMPLETENESS_NOT_CONFIRMED"


def compact_seam(rec):
    out = {"manifest": rec["manifest"]}
    for name in ("base", "cand"):
        v = rec["variants"][name]
        p = v.get("probe") or {}
        out[name] = {"rc": v.get("rc"), "wall": v.get("wall"), "exists": v.get("exists"),
                     "sha256": v.get("sha256"), "bytes": v.get("bytes"),
                     "threw": p.get("threw"), "refused": p.get("refused"),
                     "message": p.get("message"), "report": p.get("report"),
                     "validation": p.get("validation"),
                     "callerUnchanged": p.get("callerUnchanged"),
                     "fillInferredFaces": p.get("fillInferredFaces")}
    out["oracleBase"] = rec.get("oracleBase")
    out["oracleCand"] = rec.get("oracleCand")
    out["pair"] = rec.get("pair")
    out["fill"] = rec.get("fill")
    out["oracleError"] = rec.get("oracleError")
    return out


def compact_raw(rec):
    probe = ((rec.get("validate") or {}).get("probe") or {})
    return {"manifest": rec["manifest"], "rawRc": rec["raw"].get("rc"),
            "exists": rec["raw"].get("exists"), "oracle": rec.get("oracle"),
            "validation": probe.get("validation"), "reader": probe.get("reader")}


def verify_freeze(freeze_path):
    problems = []
    try:
        freeze = load_json(freeze_path)
    except Exception as exc:
        return None, [f"freeze unreadable: {exc}"]
    for rel, expected in sorted(freeze.get("files", {}).items()):
        exp = expected["sha256"] if isinstance(expected, dict) else expected
        p = Path(rel)
        if not p.is_file():
            problems.append(f"{rel}:missing")
        elif sha256_file(p) != exp:
            problems.append(f"{rel}:hash_mismatch")
    return freeze, problems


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
        results_dir = root / "results-dev"
        results_dir.mkdir(parents=True, exist_ok=True)
        controls_dir = root / "controls-dev"
        proc, wall = generate_controls("dev", root, controls_dir)
        if proc.returncode != 0:
            print("W96EVAL dev control generation failed")
            return 2
        manifest = load_json(controls_dir / "manifest.json")
        problems = spec_preflight(controls_dir, manifest)
        print(f"W96EVAL dev spec preflight problems={problems}")
        if problems:
            return 2
        t_all = time.time()
        seam = run_seam_suite(results_dir, controls_dir, manifest, base_exe, cand_exe)
        raw = run_raw_suite(results_dir, controls_dir, manifest, cand_exe)
        malformed = run_malformed_suite(results_dir, raw, cand_exe)
        capacity = run_capacity(cand_exe, results_dir)
        gates, sanity_ok = build_gates(seam, raw, malformed, capacity)
        verdict = verdict_from_gates(gates, sanity_ok)
        summary = {"mode": "dev", "verdict": verdict, "gates": gates,
                   "gatesPassed": sum(1 for g in gates if g["ok"]),
                   "gatesTotal": len(gates), "expectedGates": EXPECTED_GATES,
                   "totalWall": time.time() - t_all, "genWall": wall,
                   "seam": {k: compact_seam(v) for k, v in sorted(seam.items())},
                   "raw": {k: compact_raw(v) for k, v in sorted(raw.items())},
                   "malformed": {k: {kk: vv for kk, vv in v.items() if kk != "validate"}
                                 | {"validation": ((v.get("validate") or {}).get("probe") or {}).get("validation"),
                                    "reader": ((v.get("validate") or {}).get("probe") or {}).get("reader")}
                                 for k, v in sorted(malformed.items())},
                   "capacity": capacity.get("probe")}
        write_json(results_dir / "summary-dev.json", summary)
        print(f"W96EVAL dev verdict={verdict} gates={summary['gatesPassed']}/{summary['gatesTotal']} "
              f"wall={summary['totalWall']:.3f}s genWall={wall:.3f}s")
        for g in gates:
            if not g["ok"]:
                print("  FAIL", g["name"], "::", g["detail"][:300])
        return 0 if verdict == "GLB_COMPLETENESS_CONFIRMED" else 1

    # prospective: freeze verification before any launch
    results_dir = root / "results"
    freeze_path = root / "FREEZE.json"
    freeze, bad = verify_freeze(freeze_path)
    if bad:
        print(f"W96EVAL prospective preflight FAIL: {bad[:5]}")
        return 2
    print(f"W96EVAL prospective freeze preflight PASS files={len(freeze['files'])}")
    if args.preflight_only:
        return 0
    if results_dir.exists() and any(results_dir.rglob("*")):
        print("W96EVAL prospective results root not empty; refusing rerun")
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
        print("W96EVAL prospective control generation failed (zero probe launches)")
        return 2
    manifest = load_json(controls_dir / "manifest.json")
    problems = spec_preflight(controls_dir, manifest)
    if problems:
        print(f"W96EVAL prospective spec preflight FAIL (zero probe launches): {problems[:5]}")
        return 2
    print("W96EVAL prospective spec preflight PASS")
    keep = results_dir / "controls"
    keep.mkdir(exist_ok=True)
    for f in sorted(controls_dir.glob("*")):
        if f.is_file():
            shutil.copyfile(f, keep / f.name)
    seam = run_seam_suite(results_dir, controls_dir, manifest, base_exe, cand_exe)
    raw = run_raw_suite(results_dir, controls_dir, manifest, cand_exe)
    malformed = run_malformed_suite(results_dir, raw, cand_exe)
    capacity = run_capacity(cand_exe, results_dir)
    gates, sanity_ok = build_gates(seam, raw, malformed, capacity)
    verdict = verdict_from_gates(gates, sanity_ok)
    summary = {"mode": "prospective", "verdict": verdict,
               "freezeSha256": sha256_file(freeze_path),
               "gates": gates,
               "gatesPassed": sum(1 for g in gates if g["ok"]),
               "gatesTotal": len(gates), "expectedGates": EXPECTED_GATES,
               "totalWall": time.time() - t_all, "genWall": gen_wall,
               "seam": {k: compact_seam(v) for k, v in sorted(seam.items())},
               "raw": {k: compact_raw(v) for k, v in sorted(raw.items())},
               "malformed": {k: {kk: vv for kk, vv in v.items() if kk != "validate"}
                             | {"validation": ((v.get("validate") or {}).get("probe") or {}).get("validation"),
                                "reader": ((v.get("validate") or {}).get("probe") or {}).get("reader")}
                             for k, v in sorted(malformed.items())},
               "capacity": capacity.get("probe")}
    summary_path = results_dir / "summary.json"
    write_json(summary_path, summary)
    append_stage_record(results_dir,
                        {"stage": "run",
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
    print(f"W96EVAL prospective verdict={verdict} gates={summary['gatesPassed']}/"
          f"{summary['gatesTotal']} manifestEntries={fin['entries']} wall={summary['totalWall']:.3f}s")
    for g in gates:
        if not g["ok"]:
            print("  FAIL", g["name"], "::", g["detail"][:300])
    return 0 if verdict == "GLB_COMPLETENESS_CONFIRMED" else 1


if __name__ == "__main__":
    sys.exit(main())
