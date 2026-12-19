#!/usr/bin/env python3
"""W94 prospective/dev evaluator (evaluation only).

Modes:
  dev          Rehearsal with the dev parameter set (no freeze consulted).
  prospective  The single frozen run: verifies FREEZE.json first (zero
               probe/Blender launches on mismatch), appends the W88
               preflight stage, generates the disjoint prospective specs,
               re-checks them against the manifest BEFORE any launch
               (exit 2 on mismatch), runs every fixture and patch once,
               evaluates the preregistered gates, writes summary.json and
               finalizes with W88 strict finalization (tools/w88_verdict).
               Independent post-exit verification: tools/w94_verify.py.

All launches are the single production probe (no overlay variant), the
independent strict parser in tools/w94_analyze.py, and representative
factory headless Blender CPU imports (dense + unused cases). TMP/TEMP and
the Blender user config point at scratch roots; cwd is the scratch root.
Nothing is deleted; no renders, saves or reconstruction happen here.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from w94_analyze import (  # noqa: E402
    UINT16, UINT32, fill_summary, parse_glb, patch_component_type, patch_index,
    prim_index_accessor, prim_summary,
)
from w94_make_controls import load_spec  # noqa: E402
from w88_verdict import append_stage_record, finalize_results, sha256_file  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
EXPECTED_GATES = 101
BLENDER_REPR = ["dense_strip_65536", "bnd_unusedbig"]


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
    """Recompute count/maxRef from the spec binaries (no launches)."""
    problems = []
    for label, entry in sorted(manifest.items()):
        spec_path = controls_dir / entry["specFile"]
        if not spec_path.is_file():
            problems.append(f"{label}:missing spec")
            continue
        spec = load_spec(spec_path)
        max_ref = max((max(t) for t in spec["atlasTris"]), default=-1)
        if max_ref != entry["maxReferenced"]:
            problems.append(f"{label}:maxRef {max_ref} != {entry['maxReferenced']}")
        if len(spec["atlasSource"]) != entry["atlasVertices"]:
            problems.append(f"{label}:atlasVertices mismatch")
        if len(spec["atlasTris"]) != entry["atlasTriangles"]:
            problems.append(f"{label}:atlasTriangles mismatch")
        if bool(max_ref < 65535) != entry["expectUint16"]:
            problems.append(f"{label}:expectUint16 mismatch")
    return problems


def run_blender(label, glb_path, out_json, root, blender_exe, tmp_dir):
    cfg_dir = root / "blender-config" / label
    cfg_dir.mkdir(parents=True, exist_ok=True)
    return launch(f"blender:{label}",
                  [blender_exe, "--background", "--factory-startup", "--python",
                   REPO / "tools" / "w91_blender_check.py", "--",
                   "--glb", glb_path, "--json", out_json],
                  cwd=root,
                  env_extra={"TMP": str(tmp_dir), "TEMP": str(tmp_dir),
                             "BLENDER_USER_CONFIG": str(cfg_dir)})


def blender_side(glb_path, blender_json_path):
    """Independent GLB parse + Blender dump cross-check (import only)."""
    glb = parse_glb(glb_path)
    total_tris = sum(len(p["indices"]) // 3 for p in glb["prims"])
    dump = load_json(blender_json_path)
    meshes = [o for o in dump["objects"] if o.get("type") == "MESH"]
    polys = sum(int(o.get("polygons", 0)) for o in meshes)
    finite_dots = 0
    total_dots = 0
    for o in meshes:
        for poly in o.get("polygons_detail", []):
            total_dots += len(poly.get("dots", []))
            finite_dots += sum(1 for d in poly.get("dots", [])
                                if d == d and abs(float(d)) != float("inf"))
    return {
        "passed": bool(dump.get("passed")),
        "errors": dump.get("errors", []),
        "meshObjects": len(meshes),
        "glbTrianglesTotal": int(total_tris),
        "blenderPolygons": int(polys),
        "finiteLoopDots": int(finite_dots),
        "totalLoopDots": int(total_dots),
        "nonfinitePositions": sum(int(o.get("nonfinite_positions", 0)) for o in meshes),
    }


def run_fixture(label, entry, spec_path, root, results_dir, probe_exe, blender_exe):
    timings = {}
    out_dir = results_dir / label
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = root / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    policy = entry["kind"]  # "preserve" or "watertight"
    glb_path = out_dir / f"{label}.glb"
    json_path = out_dir / "probe.json"
    proc, wall = launch(f"probe:{label}",
                        [probe_exe, "--mode", "export", "--spec", spec_path,
                         "--policy", policy, "--glb", glb_path, "--out", json_path],
                        cwd=root, env_extra={"TMP": str(tmp_dir), "TEMP": str(tmp_dir)})
    timings["probeWall"] = wall
    if not json_path.is_file():
        return {"label": label, "error": f"probe produced no JSON rc={proc.returncode}",
                "timings": timings}
    probe = load_json(json_path)
    result = {"label": label, "kind": entry["kind"], "probe": probe, "timings": timings,
              "glbPath": str(glb_path)}
    if probe["refused"] or probe["result"]["threw"]:
        result["error"] = f"threw={probe['result']['message']!r} refused={probe['refused']}"
        return result
    t0 = time.time()
    glb = parse_glb(glb_path)
    result["glb"] = glb
    result["prim"] = prim_summary(glb, 0)
    result["fill"] = fill_summary(glb)
    spec = load_spec(spec_path)
    result["specFlat"] = np.array([v for t in spec["atlasTris"] for v in t], dtype=np.int64)
    timings["analyzeWall"] = time.time() - t0
    if label in BLENDER_REPR:
        bjson = out_dir / "blender.json"
        proc, wall = launch(f"blender:{label}",
                            run_blender_argv(blender_exe, glb_path, bjson),
                            cwd=root,
                            env_extra={"TMP": str(tmp_dir), "TEMP": str(tmp_dir),
                                       "BLENDER_USER_CONFIG": str(root / "blender-config" / label)})
        timings["blenderWall"] = wall
        if proc.returncode != 0 or not bjson.is_file():
            result["blender"] = {"error": f"blender rc={proc.returncode}"}
        else:
            t0 = time.time()
            try:
                result["blender"] = blender_side(str(glb_path), str(bjson))
            except Exception as exc:  # noqa: BLE001
                result["blender"] = {"error": f"blender analyze: {exc}"}
            timings["blenderAnalyzeWall"] = time.time() - t0
    return result


def run_blender_argv(blender_exe, glb_path, out_json):
    return [blender_exe, "--background", "--factory-startup", "--python",
            REPO / "tools" / "w91_blender_check.py", "--",
            "--glb", glb_path, "--json", out_json]


def run_validate(label, glb_path, root, results_dir, probe_exe, patch_dir):
    tmp_dir = root / "tmp"
    vjson = patch_dir / f"{label}.json"
    proc, wall = launch(f"validate-patch:{label}",
                        [probe_exe, "--mode", "validate", "--glb", glb_path, "--out", vjson],
                        cwd=root, env_extra={"TMP": str(tmp_dir), "TEMP": str(tmp_dir)})
    if not vjson.is_file():
        return {"error": f"validator rc={proc.returncode}"}
    data = load_json(vjson)
    data["wall"] = wall
    return data


PATCH_DEFS = [
    # name, source label, kind, prim, element/accessor, value, expected substring
    ("reserved16_first", "bnd_65536_65534_unused", "index", 0, 0, 65535,
     "reserved UINT16 primitive-restart"),
    ("reserved16_late", "strip_patch60", "index", 0, 267, 65535,
     "reserved UINT16 primitive-restart"),
    ("reserved32_max", "dense_strip_65536", "index", 0, 0, 4294967295,
     "reserved UINT32 primitive-restart"),
    ("float_component", "bnd_65537_65536", "component", 0, None, 5126,
     "neither UINT16 nor UINT32"),
    ("fill_u32max", "wt_fill_padded65535", "index", 1, 0, 4294967295,
     "primitive 1 index 4294967295"),
    ("fill_uint16_component", "wt_fill_padded65535", "component", 1, None, 5123,
     "primitive 1 indices must be a SCALAR uint32"),
    ("out_of_range_small", "flat_small", "index", 0, 0, 999,
     "is out of range for 4 vertices"),
]


def run_patches(root, results_dir, probe_exe):
    patch_dir = results_dir / "patches"
    patch_dir.mkdir(parents=True, exist_ok=True)
    cases = {}
    for name, src_label, kind, prim, element, value, _needle in PATCH_DEFS:
        src = results_dir / src_label / f"{src_label}.glb"
        dst = patch_dir / f"{name}.glb"
        entry = {"sourceLabel": src_label, "kind": kind, "prim": prim,
                 "element": element, "value": value}
        if kind == "index":
            entry["patch"] = patch_index(str(src), str(dst), prim, element, value)
        else:
            glb = parse_glb(str(src))
            acc_idx = prim_index_accessor(glb, prim)
            entry["accessor"] = acc_idx
            entry["patch"] = patch_component_type(str(src), str(dst), acc_idx, value)
        entry["validation"] = run_validate(name, dst, root, results_dir, probe_exe, patch_dir)
        cases[name] = entry
    return cases


def build_gates(results, manifest, patches, spec_problems):
    gates = []

    def gate(name, ok, detail=""):
        gates.append({"name": name, "ok": bool(ok), "detail": str(detail)[:700]})

    gate("sanity:spec_preflight", not spec_problems, f"problems={spec_problems[:5]}")
    for label in sorted(results):
        r = results[label]
        entry = manifest[label]
        if "error" in r:
            gate(f"sanity:{label}:run", False, r["error"])
            continue
        probe = r["probe"]
        report = probe["result"].get("report", {})
        validation = probe["result"].get("validation", {})
        reader = probe.get("reader", {})
        prim = r["prim"]
        gate(f"sanity:{label}:run", True, "probe+independent parse completed")
        expect_u16 = entry["expectUint16"]
        gate(f"width:{label}:referenced_max_rule",
             prim["componentType"] == (UINT16 if expect_u16 else UINT32)
             and report.get("indicesUint16") is expect_u16,
             f"comp={prim['componentType']} reportU16={report.get('indicesUint16')} "
             f"maxRef={entry['maxReferenced']} count={entry['atlasVertices']}")
        gate(f"width:{label}:no_reserved",
             prim["reservedCount"] == 0,
             f"reserved={prim['reservedCount']} first={prim['reservedFirstElement']}")
        gate(f"integrity:{label}:indices_match_spec",
             prim["indices"] is not None and len(prim["indices"]) == len(r["specFlat"])
             and bool(np.array_equal(prim["indices"], r["specFlat"])),
             f"glbCount={prim['indexCount']} specCount={len(r['specFlat'])}")
        gate(f"native:{label}:validator_ok",
             validation.get("ok") is True and validation.get("errors", []) == [],
             f"errors={validation.get('errors')}")
        gate(f"native:{label}:reader_agrees_ok",
             reader.get("threw") is False
             and reader.get("indexCount") == prim["indexCount"]
             and reader.get("indexMax") == prim["referencedMax"]
             and reader.get("indexHash") == prim["indexHash"],
             f"readerThrew={reader.get('threw')} hash={reader.get('indexHash')} "
             f"indep={prim['indexHash']} max={reader.get('indexMax')}")
        gate(f"integrity:{label}:vertex_counts",
             prim["vertexCount"] == entry["atlasVertices"]
             and report.get("vertices") == entry["atlasVertices"]
             and reader.get("vertexCount") == entry["atlasVertices"],
             f"glbV={prim['vertexCount']} reportV={report.get('vertices')} "
             f"readerV={reader.get('vertexCount')}")
        if entry["kind"] == "watertight":
            fill = r["fill"] or {}
            ok = (r["fill"] is not None and fill.get("componentType") == UINT32
                  and fill.get("triangles") == 2 and fill.get("material") == 1
                  and validation.get("hasFillPrimitive") is True
                  and validation.get("fillTriangles") == 2
                  and report.get("inferredFaces") == 2)
            gate(f"fill:{label}:present_uint32", ok,
                 f"fill={ {k: fill.get(k) for k in ('componentType','triangles','material')} } "
                 f"valFill={validation.get('fillTriangles')} reportInf={report.get('inferredFaces')}")
        else:
            gate(f"fill:{label}:absent", r["fill"] is None,
                 f"prims={0 if r['fill'] is None else 2}")
        if label in BLENDER_REPR:
            b = r.get("blender", {})
            gate(f"blender:{label}:import",
                 b.get("passed") is True and b.get("meshObjects") == 1,
                 str(b)[:400])
            gate(f"blender:{label}:polygons_match",
                 b.get("blenderPolygons") == b.get("glbTrianglesTotal")
                 and b.get("glbTrianglesTotal") == prim["triangles"],
                 f"blenderPolys={b.get('blenderPolygons')} glbTris={b.get('glbTrianglesTotal')}")
            gate(f"blender:{label}:finite",
                 b.get("finiteLoopDots") == b.get("totalLoopDots")
                 and b.get("totalLoopDots", 0) > 0
                 and b.get("nonfinitePositions") == 0,
                 f"dots={b.get('finiteLoopDots')}/{b.get('totalLoopDots')} "
                 f"nonfinite={b.get('nonfinitePositions')}")

    needles = {d[0]: d[6] for d in PATCH_DEFS}
    for name in sorted(patches):
        p = patches[name]
        needle = needles[name]
        v = p.get("validation", {})
        val = v.get("validation", {}) if isinstance(v, dict) else {}
        reader = v.get("reader", {}) if isinstance(v, dict) else {}
        val_text = "\n".join(val.get("errors", []))
        gate(f"patch:{name}:validator_precise",
             val.get("ok") is False and needle in val_text,
             f"errors={val.get('errors')} needle={needle!r} patch={p.get('patch')}")
        gate(f"patch:{name}:reader_precise",
             reader.get("threw") is True and needle in reader.get("message", ""),
             f"message={reader.get('message','')[:300]!r} needle={needle!r}")
    return gates


def verdict_from_gates(gates):
    if any(not g["ok"] and g["name"].startswith("sanity:") for g in gates):
        return "PROSPECTIVE_INSUFFICIENT"
    if all(g["ok"] for g in gates):
        return "INDEX_PRODUCTION_CONFIRMED"
    return "INDEX_PRODUCTION_NOT_CONFIRMED"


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


def compact_result(r):
    if "error" in r:
        return {"error": r["error"], "timings": r.get("timings", {})}
    prim = {k: v for k, v in r["prim"].items() if k != "indices"}
    fill = r["fill"]
    if fill is not None:
        fill = {k: v for k, v in fill.items() if k != "indices"}
    return {"kind": r["kind"], "prim": prim, "fill": fill,
            "blender": r.get("blender"), "timings": r.get("timings", {}),
            "probeResult": r["probe"]["result"], "reader": r["probe"].get("reader"),
            "refused": r["probe"].get("refused")}


def run_suite(root, results_dir, controls_dir, manifest, probe_exe, blender_exe, spec_problems):
    results = {}
    for label in sorted(manifest):
        entry = manifest[label]
        results[label] = run_fixture(label, entry, controls_dir / entry["specFile"],
                                     root, results_dir, probe_exe, blender_exe)
        if "error" in results[label]:
            print(f"W94EVAL fixture {label} failed: {results[label]['error']}")
    patches = {}
    if all((results_dir / n / f"{n}.glb").is_file()
           for n in {d[1] for d in PATCH_DEFS}):
        patches = run_patches(root, results_dir, probe_exe)
    else:
        patches = {"error": "patch source GLBs missing"}
        for name, *_rest in PATCH_DEFS:
            patches[name] = {"validation": {"error": "patch source missing"}}
    return results, patches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["dev", "prospective"])
    ap.add_argument("--probe-exe", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--preflight-only", action="store_true")
    args = ap.parse_args()
    root = Path(args.root)
    probe_exe = Path(args.probe_exe)
    blender_exe = find_blender()
    if blender_exe is None:
        print("W94EVAL no blender.exe found")
        return 2
    root.mkdir(parents=True, exist_ok=True)
    (root / "tmp").mkdir(exist_ok=True)

    if args.mode == "dev":
        results_dir = root / "results-dev"
        results_dir.mkdir(parents=True, exist_ok=True)
        controls_dir = root / "controls-dev"
        proc, wall = launch("make-controls-dev",
                            [sys.executable, REPO / "tools" / "w94_make_controls.py",
                             "--out", controls_dir, "--set", "dev"],
                            cwd=root, env_extra={"TMP": str(root / "tmp"), "TEMP": str(root / "tmp")})
        if proc.returncode != 0:
            print("W94EVAL dev control generation failed")
            return 2
        manifest = load_json(controls_dir / "manifest.json")
        problems = spec_preflight(controls_dir, manifest)
        print(f"W94EVAL dev spec preflight problems={problems}")
        if problems:
            return 2
        t_all = time.time()
        results, patches = run_suite(root, results_dir, controls_dir, manifest,
                                     probe_exe, blender_exe, [])
        gates = build_gates(results, manifest, patches, [])
        verdict = verdict_from_gates(gates)
        summary = {"mode": "dev", "verdict": verdict, "labels": sorted(results),
                   "gates": gates, "gatesPassed": sum(1 for g in gates if g["ok"]),
                   "gatesTotal": len(gates), "expectedGates": EXPECTED_GATES,
                   "totalWall": time.time() - t_all, "genWall": wall,
                   "patches": {k: {kk: vv for kk, vv in v.items() if kk != "validation"}
                               if "validation" in v else v for k, v in patches.items()},
                   "patchValidations": {k: v.get("validation") for k, v in patches.items()},
                   "results": {k: compact_result(v) for k, v in results.items()}}
        out = results_dir / "summary-dev.json"
        out.write_text(json.dumps(summary, indent=1, sort_keys=True, allow_nan=False) + "\n",
                       encoding="utf-8", newline="\n")
        print(f"W94EVAL dev verdict={verdict} gates={summary['gatesPassed']}/"
              f"{summary['gatesTotal']} expected={EXPECTED_GATES} wall={summary['totalWall']:.3f}s")
        for g in gates:
            if not g["ok"]:
                print("  FAIL", g["name"], "::", g["detail"][:300])
        return 0 if verdict == "INDEX_PRODUCTION_CONFIRMED" else 1

    # prospective
    results_dir = root / "results"
    freeze_path = root / "FREEZE.json"
    freeze, bad = verify_freeze(freeze_path)
    if bad:
        print(f"W94EVAL prospective preflight FAIL: {bad[:5]}")
        return 2
    print(f"W94EVAL prospective freeze preflight PASS files={len(freeze['files'])}")
    if args.preflight_only:
        return 0
    if results_dir.exists() and any(results_dir.rglob("*")):
        print("W94EVAL prospective results root not empty; refusing rerun")
        return 2
    results_dir.mkdir(parents=True, exist_ok=True)
    append_stage_record(results_dir, {"stage": "preflight",
                                      "freezeSha256": sha256_file(freeze_path),
                                      "filesChecked": len(freeze["files"])},
                        expected_sequence=["preflight", "run", "finalize"])
    t_all = time.time()
    controls_dir = root / "controls"
    proc, gen_wall = launch("make-controls-prospective",
                            [sys.executable, REPO / "tools" / "w94_make_controls.py",
                             "--out", controls_dir, "--set", "prospective"],
                            cwd=root, env_extra={"TMP": str(root / "tmp"), "TEMP": str(root / "tmp")})
    if proc.returncode != 0:
        print("W94EVAL prospective control generation failed (zero probe launches)")
        return 2
    manifest = load_json(controls_dir / "manifest.json")
    problems = spec_preflight(controls_dir, manifest)
    if problems:
        print(f"W94EVAL prospective spec preflight FAIL (zero probe launches): {problems[:5]}")
        return 2
    print("W94EVAL prospective spec preflight PASS")
    results, patches = run_suite(root, results_dir, controls_dir, manifest,
                                 probe_exe, blender_exe, problems)
    gates = build_gates(results, manifest, patches, problems)
    verdict = verdict_from_gates(gates)
    if len(gates) != EXPECTED_GATES:
        verdict = "PROSPECTIVE_INSUFFICIENT"
    summary = {
        "mode": "prospective", "verdict": verdict,
        "freezeSha256": sha256_file(freeze_path),
        "labels": sorted(results), "gates": gates,
        "gatesPassed": sum(1 for g in gates if g["ok"]), "gatesTotal": len(gates),
        "expectedGates": EXPECTED_GATES, "totalWall": time.time() - t_all,
        "genWall": gen_wall,
        "patches": {k: {kk: vv for kk, vv in v.items() if kk != "validation"}
                    if "validation" in v else v for k, v in patches.items()},
        "patchValidations": {k: v.get("validation") for k, v in patches.items()},
        "results": {k: compact_result(v) for k, v in results.items()},
    }
    summary_path = results_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=1, sort_keys=True,
                                       allow_nan=False) + "\n",
                            encoding="utf-8", newline="\n")
    keep = results_dir / "controls"
    keep.mkdir(exist_ok=True)
    for f in sorted(controls_dir.glob("*")):
        if f.is_file():
            shutil.copyfile(f, keep / f.name)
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
    print(f"W94EVAL prospective verdict={verdict} gates={summary['gatesPassed']}/"
          f"{summary['gatesTotal']} manifestEntries={fin['entries']} wall={summary['totalWall']:.3f}s")
    return 0 if verdict == "INDEX_PRODUCTION_CONFIRMED" else 1


if __name__ == "__main__":
    sys.exit(main())
