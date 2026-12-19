#!/usr/bin/env python3
"""W75 evaluator (evaluation only): fail-closed staged confirmation.

Arms: base = preserved pre-fix raster.cpp (root/preserved), prod = production
src/geometry/raster.cpp. Everything else is identical. Stages, each refusing
to rerun (single prospective run, no retries):

  preflight | gen | build-probes | run-probes |
  build-regressions | run-regressions | finalize

Usage:
  python tools/w75_evaluate.py --root D:/ARCMesh/W75-pixelcentre-20261212 --stage preflight
Exit: 0 stage completed, 2 abort (preflight mismatch / build or probe failure / rerun).
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

W75_TOOLS = ["tools/w75_probe.cpp", "tools/w75_evaluate.py", "tools/w75_freeze.py"]
PROD_SOURCES = [
    "CMakeLists.txt",
    "src/geometry/camera.h", "src/geometry/camera.cpp",
    "src/geometry/raster.h", "src/geometry/raster.cpp",
    "src/app/reconstruct.cpp",
]
TEST_SOURCES = [
    "tests/geometry/camera_tests.cpp", "tests/geometry/raster_tests.cpp",
    "tests/geometry/bake_tests.cpp", "tests/geometry/atlas_tests.cpp",
    "tests/geometry/glb_tests.cpp", "tests/colmap/model_tests.cpp",
    "tests/testkit/texture_scenes.h",
]
PREREG = "Docs/07_validation/w75_preregistration.md"

GEO_SOURCES = [
    "src/geometry/camera.cpp", "src/geometry/se3.cpp", "src/geometry/synthetic.cpp",
    "src/geometry/sweep.cpp", "src/geometry/stereo_prior.cpp", "src/geometry/patchmatch.cpp",
    "src/geometry/fusion.cpp", "src/geometry/marching_cubes.cpp", "src/geometry/surface_refine.cpp",
    "src/geometry/surface_placement.cpp", "src/geometry/depth_consensus.cpp",
    "src/geometry/mesh_audit.cpp", "src/geometry/component_support.cpp",
    "src/geometry/mesh_orient.cpp", "src/geometry/ply.cpp", "src/geometry/analytic_field.cpp",
    "src/geometry/texture.cpp", "src/geometry/bvh.cpp", "src/geometry/atlas.cpp",
    "src/geometry/bake.cpp", "src/geometry/glb.cpp", "src/geometry/raster.cpp",
    "src/geometry/metrics.cpp",
]
IMAGE_SOURCES = [
    "src/image/color.cpp", "src/image/decode.cpp", "src/image/orientation.cpp",
    "src/image/pyramid.cpp", "src/image/tile_cache.cpp", "src/image/encode.cpp",
]

REG_SUITES = [
    ("camera", "tests/geometry/camera_tests.cpp"),
    ("raster", "tests/geometry/raster_tests.cpp"),
    ("bake", "tests/geometry/bake_tests.cpp"),
    ("atlas", "tests/geometry/atlas_tests.cpp"),
    ("glb", "tests/geometry/glb_tests.cpp"),
    ("colmap", "tests/colmap/model_tests.cpp"),
]

CL_FLAGS = "/nologo /std:c++20 /EHsc /O2 /MD /fp:precise"
CL_LIBS = "windowscodecs.lib ole32.lib bcrypt.lib"
VCVARS = r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"

# W74 gates, preserved verbatim (w74_preregistration.md, "Metrics, denominators, gates").
THRESHOLDS = {
    "uv_max": 0.003,
    "depth_max_rel": 1e-5,
    "world_mae_max": 1e-5,
    "smooth_regress_db_max": 0.05,
}
DENOMINATORS = {
    "prospective": {
        "p1_pixels": 80 * 52, "p2_half_pixels": 40 * 26, "p2_double_pixels": 160 * 104,
        "p3_pixels": 80 * 52, "edge_pixels_each": 72 * 56, "shared_pixels": 12 * 12,
        "occlusion_pixels": 56 * 40, "heldout_h0_pixels": 76 * 60, "heldout_h1_pixels": 84 * 52,
    },
    "dev": {
        "p1_pixels": 64 * 44, "p2_half_pixels": 32 * 22, "p2_double_pixels": 128 * 88,
        "p3_pixels": 64 * 44, "edge_pixels_each": 64 * 48, "shared_pixels": 9 * 9,
        "occlusion_pixels": 44 * 32, "heldout_h0_pixels": 64 * 48, "heldout_h1_pixels": 68 * 44,
    },
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def required_files():
    files = {}
    for rel in W75_TOOLS + PROD_SOURCES + TEST_SOURCES + [PREREG]:
        files[Path(rel).as_posix()] = REPO / rel
    return files


def expected_config(root, probe_config):
    return {
        "root": Path(root).as_posix(),
        "probe_config": probe_config,
        "arms": {
            "base": "preserved pre-fix src/geometry/raster.cpp under <root>/preserved",
            "prod": "production src/geometry/raster.cpp (integer pixel centres)",
        },
        "compiler": "MSVC cl via VS2022 vcvars64, " + CL_FLAGS,
        "thresholds": dict(THRESHOLDS),
        "denominators": DENOMINATORS[probe_config],
        "suites": [name for name, _ in REG_SUITES],
    }


def receipt_path(root, results):
    return Path(results) / "STAGES.jsonl"


def read_stages(root, results):
    p = receipt_path(root, results)
    if not p.is_file():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_stage(root, results, stage, launches, extra=None):
    rec = {"stage": stage, "launches": launches, "extra": extra or {},
           "wallSeconds": round(sum(e["seconds"] for e in launches), 3)}
    slow = max(launches, key=lambda e: e["seconds"]) if launches else None
    rec["slowestLaunch"] = slow
    Path(results).mkdir(parents=True, exist_ok=True)
    with open(receipt_path(root, results), "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(rec, sort_keys=True) + "\n")
    print(f"[stage {stage}] launches={len(launches)} wall={rec['wallSeconds']}s slowest={slow}", flush=True)
    return rec


def require_stage(root, results, stage):
    done = [r["stage"] for r in read_stages(root, results)]
    if stage not in done:
        print(f"ABORT stage {stage} has not completed (done={done})")
        raise SystemExit(2)
    if done.count(stage) > 1:
        print(f"ABORT duplicate stage receipt {stage}")
        raise SystemExit(2)


def refuse_if_done(root, results, stage):
    done = [r["stage"] for r in read_stages(root, results)]
    if stage in done:
        print(f"ABORT stage {stage} already completed; single run, no retry")
        raise SystemExit(2)


def run_launch(root, results, label, argv, cwd, tmp_root, save_stdout=None):
    env = dict(os.environ)
    Path(tmp_root).mkdir(parents=True, exist_ok=True)
    env["TEMP"] = Path(tmp_root).resolve().as_posix()
    env["TMP"] = Path(tmp_root).resolve().as_posix()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    t0 = time.time()
    proc = subprocess.run([str(a) for a in argv], capture_output=True, text=True,
                          env=env, cwd=str(cwd))
    el = time.time() - t0
    entry = {"label": label, "argv": [str(a) for a in argv], "rc": proc.returncode,
             "seconds": round(el, 3)}
    print(f"[{label}] rc={proc.returncode} {el:.3f}s", flush=True)
    if save_stdout:
        p = Path(save_stdout)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(proc.stdout + "\nSTDERR\n" + proc.stderr, encoding="utf-8", newline="\n")
    entry["stdoutTail"] = (proc.stdout or "")[-500:]
    entry["stderrTail"] = (proc.stderr or "")[-500:]
    return entry


def preflight(root, results, probe_config):
    problems = []
    details = {}
    prereg_path = Path(root) / "PREREGISTRATION.json"
    if not prereg_path.is_file():
        return ["prereg_missing"], {}
    prereg = json.loads(prereg_path.read_text(encoding="utf-8"))
    if prereg.get("config") != expected_config(root, probe_config):
        problems.append("config_mismatch")
        details["config"] = prereg.get("config")
    required = required_files()
    hashes = prereg.get("hashes", {})
    if set(hashes) != set(required):
        problems.append("hash_coverage_mismatch")
        details["omitted"] = sorted(set(required) - set(hashes))[:20]
        details["extra"] = sorted(set(hashes) - set(required))[:20]
    checked = 0
    for key in sorted(set(required) & set(hashes)):
        p = required[key]
        if not p.is_file():
            problems.append("bound_file_missing")
            details.setdefault("missing", []).append(key)
            continue
        if sha256_file(p) != hashes[key]:
            problems.append("hash_mismatch")
            details.setdefault("mismatched", []).append(key)
        checked += 1
    preserved = Path(root) / "preserved" / "src" / "geometry" / "raster.cpp"
    if not preserved.is_file() or sha256_file(preserved) != prereg.get("preservedRasterSha256"):
        problems.append("preserved_raster_mismatch")
    details["checkedFiles"] = checked
    details["expectedFiles"] = len(required)
    return sorted(set(problems)), details


def build_exe(root, results, arm_label, name, main_rel, gen_tests_dir, tmp_root, build_root_name="build-probes"):
    build_dir = Path(root) / build_root_name
    obj_dir = build_dir / "obj" / name
    obj_dir.mkdir(parents=True, exist_ok=True)
    exe = build_dir / f"{name}.exe"
    geo = []
    for rel in GEO_SOURCES:
        if rel == "src/geometry/raster.cpp" and arm_label == "base":
            geo.append(str(Path(root) / "preserved" / "src" / "geometry" / "raster.cpp"))
        else:
            geo.append(str(REPO / rel))
    if main_rel.startswith("<gen>"):
        main_path = str(Path(gen_tests_dir) / main_rel[5:])
    else:
        main_path = str(REPO / main_rel)
    sources = [main_path] + geo + [str(REPO / s) for s in IMAGE_SOURCES] + \
              [str(REPO / "src/colmap/model.cpp"), str(REPO / "src/colmap/diagnostics.cpp")]
    fixture_dir = (Path(gen_tests_dir) / "tests" / "images").as_posix()
    rsp_lines = [CL_FLAGS,
                 f"/I{REPO.as_posix()}/src",
                 f"/I{Path(gen_tests_dir).as_posix()}/tests",
                 f"/I{REPO.as_posix()}/tests",
                 f'/DARCMESH_IMAGE_FIXTURE_DIR=\\"{fixture_dir}\\"',
                 "/Fo" + obj_dir.as_posix() + "\\",
                 "/Fe" + exe.as_posix()]
    rsp_lines += sources
    rsp_lines.append(CL_LIBS)
    rsp = build_dir / f"{name}.rsp"
    rsp.write_text("\n".join(rsp_lines) + "\n", encoding="utf-8", newline="\n")
    bat = build_dir / f"{name}.bat"
    bat.write_text(
        "@echo off\n"
        f'call "{VCVARS}" >nul\n'
        f"cl @{rsp.name}\n", encoding="utf-8", newline="\n")
    return run_launch(root, results, f"build:{arm_label}:{name}",
                      ["cmd", "/c", str(bat)], cwd=build_dir, tmp_root=tmp_root,
                      save_stdout=build_dir / f"{name}.build.log")


def fingerprint_inspection():
    """Direct seam inspection of the actual production fingerprint strings."""
    text = (REPO / "src/app/reconstruct.cpp").read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()

    def block(marker, span):
        for i, line in enumerate(lines):
            if marker in line:
                return "\n".join(lines[i:i + span])
        return ""

    checks = {}
    checks["bake_has_pixelcentre_v2"] = "pixelcentre=v2" in block('stage.fingerprint = "bake:', 3)
    checks["export_has_v3_pixelcentre_v2"] = '";v3;pixelcentre=v2"' in block('stage.fingerprint = "export:', 4)
    checks["export_pair_seam_keeps_v3"] = 'find(";v3")' in text
    checks["export_revision_3_kept"] = 'export_revision\\":3' in text
    checks["atlas_unchanged_record_v2"] = '";record=v2"' in block('stage.fingerprint = "atlas:', 1) and \
        "pixelcentre" not in block('stage.fingerprint = "atlas:', 1)
    checks["audit_unchanged_v1"] = '";v1"' in block('stage.fingerprint = "audit:', 1)
    checks["calibration_version_unchanged"] = "calibrationVersion = 1" in \
        (REPO / "src/geometry/camera.h").read_text(encoding="utf-8", errors="replace")
    checks["pipeline_dependency_cascade"] = "fresh.count(dependency)" in \
        (REPO / "src/app/pipeline.cpp").read_text(encoding="utf-8", errors="replace")
    return checks


def evaluate_gates(base, prod):
    reasons = []
    checks = {}

    def scene(doc, name):
        for s in doc["scenes"]:
            if s["name"] == name:
                return s
        raise KeyError(name)

    def check(label, ok, detail):
        checks[label] = {"ok": bool(ok), "detail": detail}
        if not ok:
            reasons.append(label)

    for name in ("p1_pinhole", "p2_resized_half", "p2_resized_double", "p3_distorted"):
        s = scene(prod, name)
        check(f"prod_{name}_uv", s["uvMax"] <= THRESHOLDS["uv_max"], s["uvMax"])
        check(f"prod_{name}_depth", s["depthMaxRel"] <= THRESHOLDS["depth_max_rel"], s["depthMaxRel"])
        check(f"prod_{name}_world", s["worldMae"] <= THRESHOLDS["world_mae_max"], s["worldMae"])
        check(f"prod_{name}_analytic_only_interior_zero", s["analyticOnlyInterior"] == 0,
              s["analyticOnlyInterior"])
        check(f"prod_{name}_arm_only_exterior_zero", s["armOnlyExterior"] == 0, s["armOnlyExterior"])
    zero = scene(prod, "p3_zero_control")
    p1 = scene(prod, "p1_pinhole")
    check("prod_zero_control_equals_pinhole",
          zero["both"] == p1["both"] and zero["uvMax"] == p1["uvMax"] and zero["interior"] == p1["interior"],
          {"both": zero["both"], "p1_both": p1["both"]})
    check("base_p1_fails_uv_gate_discrimination", scene(base, "p1_pinhole")["uvMax"] > THRESHOLDS["uv_max"],
          scene(base, "p1_pinhole")["uvMax"])
    for edge in prod["edges"]:
        check(f"prod_{edge['name']}_exact", edge["targetCovered"] and edge["covered"] == 1 and
              abs(edge["depth"] - 2.0) <= 1e-5 * 2.0, edge)
    for edge in base["edges"]:
        check(f"base_{edge['name']}_clipped_discrimination", not edge["targetCovered"], edge)
    for arm_name, doc in (("prod", prod), ("base", base)):
        sh = doc["shared"]
        check(f"{arm_name}_shared_order_independent",
              sh["rgbMismatches"] == 0 and sh["depthMismatches"] == 0 and sh["coverageMismatches"] == 0,
              sh)
    check("prod_shared_full_coverage", prod["shared"]["covered"] ==
          prod["shared"]["onDiagonal"] * prod["shared"]["onDiagonal"], prod["shared"])
    occ = prod["occlusion"]
    check("prod_occlusion_near_wins", occ["analyticOnlyInterior"] == 0 and
          occ["depthMaxRel"] <= THRESHOLDS["depth_max_rel"] and occ["interior"] > 100, occ)
    check("prod_synthetic_exact", prod["synthetic"]["worst"] <= 1e-5 and
          prod["synthetic"]["compared"] > 10, prod["synthetic"])
    check("base_synthetic_discrimination", base["synthetic"]["worst"] > 1e-3, base["synthetic"])
    check("bake_hash_equal_across_arms", base["bakeHashSmooth"] == prod["bakeHashSmooth"],
          {"base": base["bakeHashSmooth"], "prod": prod["bakeHashSmooth"]})

    def held(doc, pattern, view):
        for h in doc["heldOut"]:
            if h["pattern"] == pattern and h["view"] == view:
                return h
        raise KeyError((pattern, view))

    for view in ("h0", "h1"):
        for pattern in ("smooth", "fine"):
            b = held(base, pattern, view)
            p = held(prod, pattern, view)
            if pattern == "fine":
                check(f"prod_fine_{view}_psnr_improves", p["psnr"] > b["psnr"],
                      {"base": b["psnr"], "prod": p["psnr"]})
                check(f"prod_fine_{view}_mae_falls", p["mae"] < b["mae"],
                      {"base": b["mae"], "prod": p["mae"]})
            else:
                check(f"prod_smooth_{view}_no_regress",
                      p["psnr"] >= b["psnr"] - THRESHOLDS["smooth_regress_db_max"],
                      {"base": b["psnr"], "prod": p["psnr"]})
            check(f"prod_{pattern}_{view}_holes_not_more", p["erodedHoles"] <= b["erodedHoles"],
                  {"base": b["erodedHoles"], "prod": p["erodedHoles"]})
    return reasons, checks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--results", default=None, help="defaults to <root>/results")
    ap.add_argument("--stage", required=True)
    ap.add_argument("--probe-config", default="prospective", choices=["prospective", "dev"])
    args = ap.parse_args()
    root = Path(args.root)
    results = Path(args.results) if args.results else root / "results"
    stage = args.stage
    tmp_stage_root = root / "work" / "tmp"

    if stage == "preflight":
        refuse_if_done(root, results, stage)
        problems, details = preflight(root, results, args.probe_config)
        if problems:
            print("PREFLIGHT-FAIL " + ",".join(sorted(set(problems))), flush=True)
            print(json.dumps({"problems": sorted(set(problems)), **details}, indent=1, sort_keys=True))
            details["problems"] = sorted(set(problems))
            append_stage(root, results, stage, [], extra={"preflight": details, "passed": False})
            return 2
        print(f"PREFLIGHT-PASS checked={details.get('checkedFiles')} expected={details.get('expectedFiles')}")
        append_stage(root, results, stage, [], extra={"preflight": details, "passed": True})
        return 0

    require_stage(root, results, "preflight")
    pre = [r for r in read_stages(root, results) if r["stage"] == "preflight"][-1]
    if not pre["extra"].get("passed"):
        print("ABORT preflight failed; fail closed (zero launches)")
        return 2
    refuse_if_done(root, results, stage)
    launches = []

    if stage == "gen":
        gen = root / "gen"
        tests_out = gen / "tests"
        if tests_out.exists():
            print("ABORT gen tests dir already exists")
            return 2
        (tests_out / "geometry").mkdir(parents=True)
        (tests_out / "colmap").mkdir(parents=True)
        log_lines = []
        for name, rel in REG_SUITES:
            src = REPO / rel
            dst = tests_out / Path(rel).relative_to("tests")
            dst.parent.mkdir(parents=True, exist_ok=True)
            text = src.read_text(encoding="utf-8", newline="")
            crlf = "\r\n" in text
            normalised = text.replace("\r\n", "\n")
            if name == "colmap":
                old = "        std::filesystem::remove_all(path_, error);"
                if normalised.count(old) != 1:
                    print(f"ABORT colmap cleanup anchor count != 1")
                    append_stage(root, results, stage, [], extra={"passed": False})
                    return 2
                normalised = normalised.replace(old, "        // W75 gen copy: cleanup disabled (evidence preserved under root).")
                log_lines.append("colmap/model_tests.cpp: 1 remove_all disabled")
            else:
                if "remove_all" in normalised:
                    print(f"ABORT unexpected remove_all in {rel}")
                    append_stage(root, results, stage, [], extra={"passed": False})
                    return 2
                log_lines.append(f"{rel}: byte-identical copy")
            payload = normalised.replace("\n", "\r\n") if crlf else normalised
            dst.write_bytes(payload.encode("utf-8"))
        shutil.copytree(REPO / "tests" / "testkit", tests_out / "testkit")
        shutil.copytree(REPO / "tests" / "images", tests_out / "images")
        log_lines.append("testkit + images copied unchanged")
        (gen / "tests.diff.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8", newline="\n")
        (gen / "GEN_COMPLETE.txt").write_text("test copies generated\n", encoding="utf-8", newline="\n")
        append_stage(root, results, stage, [], extra={"passed": True, "log": log_lines})
        return 0

    require_stage(root, results, "gen")
    gen_tests = root / "gen" / "testcopies"  # unused marker; gen layout is root/gen/tests
    gen_tests_root = root / "gen"

    if stage == "build-probes":
        for arm in ("base", "prod"):
            e = build_exe(root, results, arm, f"w75_probe_{arm}",
                          "tools/w75_probe.cpp", gen_tests_root, tmp_stage_root / f"build-{arm}")
            launches.append(e)
        ok = all(x["rc"] == 0 for x in launches)
        append_stage(root, results, stage, launches, extra={"passed": ok})
        return 0 if ok else 2

    require_stage(root, results, "build-probes")

    if stage == "run-probes":
        for arm in ("base", "prod"):
            exe = root / "build-probes" / f"w75_probe_{arm}.exe"
            run_dir = results / f"probe-{arm}"
            run_dir.mkdir(parents=True, exist_ok=True)
            e = run_launch(root, results, f"probe:{arm}",
                           [str(exe), "--config", args.probe_config, "--arm", arm],
                           cwd=run_dir, tmp_root=run_dir / "tmp",
                           save_stdout=run_dir / "stdout.txt")
            launches.append(e)
            # The probe's JSON is the first line of its stdout.
            out_file = run_dir / "stdout.txt"
            first = out_file.read_text(encoding="utf-8", newline="").splitlines()[0] if out_file.is_file() else ""
            (run_dir / f"probe-{arm}.json").write_text(first + "\n", encoding="utf-8", newline="\n")
        ok = all(x["rc"] == 0 for x in launches)
        append_stage(root, results, stage, launches, extra={"passed": ok})
        return 0 if ok else 2

    require_stage(root, results, "run-probes")

    if stage == "build-regressions":
        for name, _rel in REG_SUITES:
            e = build_exe(root, results, "prod", f"{name}_tests_prod",
                          f"<gen>tests/geometry/{name}_tests.cpp" if name != "colmap"
                          else "<gen>tests/colmap/model_tests.cpp",
                          gen_tests_root, tmp_stage_root / f"build-reg-{name}",
                          build_root_name="build-regressions")
            launches.append(e)
        ok = all(x["rc"] == 0 for x in launches)
        append_stage(root, results, stage, launches, extra={"passed": ok})
        return 0 if ok else 2

    require_stage(root, results, "build-regressions")

    if stage == "run-regressions":
        suite_results = {}
        for name, _rel in REG_SUITES:
            exe = root / "build-regressions" / f"{name}_tests_prod.exe"
            run_dir = results / "regressions" / name
            run_dir.mkdir(parents=True, exist_ok=True)
            e = run_launch(root, results, f"regression:{name}", [str(exe)],
                           cwd=run_dir, tmp_root=run_dir / "tmp",
                           save_stdout=run_dir / "stdout.txt")
            launches.append(e)
            suite_results[name] = {"rc": e["rc"], "seconds": e["seconds"]}
        ok = all(v["rc"] == 0 for v in suite_results.values())
        append_stage(root, results, stage, launches,
                     extra={"passed": ok, "suites": suite_results})
        return 0 if ok else 2

    require_stage(root, results, "run-regressions")

    if stage == "finalize":
        base_doc = json.loads((results / "probe-base" / "probe-base.json").read_text(encoding="utf-8"))
        prod_doc = json.loads((results / "probe-prod" / "probe-prod.json").read_text(encoding="utf-8"))
        reasons, checks = evaluate_gates(base_doc, prod_doc)
        inspection = fingerprint_inspection()
        for key, value in inspection.items():
            checks[f"fingerprint_{key}"] = {"ok": bool(value), "detail": value}
            if not value:
                reasons.append(f"fingerprint_{key}")
        reg = [r for r in read_stages(root, results) if r["stage"] == "run-regressions"][-1]
        reg_ok = bool(reg["extra"].get("passed"))
        checks["regressions_all_pass"] = {"ok": reg_ok, "detail": reg["extra"].get("suites")}
        if not reg_ok:
            reasons.append("regressions_all_pass")
        # App build receipt: compiled/linked under the W75 root pre-freeze from
        # the same production bytes bound in the freeze (rehashed at preflight).
        app_exe = root / "dev" / "build-app" / "arcmesh.exe"
        app_info = {"exists": app_exe.is_file()}
        if app_exe.is_file():
            app_info["bytes"] = app_exe.stat().st_size
            app_info["sha256"] = sha256_file(app_exe)
            app_info["executed"] = False
        checks["app_exe_built_not_executed"] = {"ok": bool(app_info["exists"]), "detail": app_info}
        if not app_info["exists"]:
            reasons.append("app_exe_built_not_executed")
        all_launches = []
        for rec in read_stages(root, results):
            all_launches.extend(rec.get("launches", []))
        total = round(sum(e["seconds"] for e in all_launches), 3)
        slowest = max(all_launches, key=lambda e: e["seconds"]) if all_launches else None
        summary = {
            "config": args.probe_config,
            "verdict": "PASS" if not reasons else "FAIL",
            "reasons": reasons,
            "checks": checks,
            "fingerprintInspection": inspection,
            "app": app_info,
            "timing": {"launchCount": len(all_launches), "totalSeconds": total,
                       "slowestLaunch": slowest},
            "base": base_doc,
            "prod": prod_doc,
        }
        results.mkdir(parents=True, exist_ok=True)
        (results / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n",
                                              encoding="utf-8", newline="\n")
        append_stage(root, results, stage, launches,
                     extra={"passed": not reasons, "verdict": summary["verdict"], "reasons": reasons})
        # LF SHA256SUMS over every results file except itself, then verify.
        entries = []
        for path in sorted(results.rglob("*")):
            if path.is_file() and path.name != "SHA256SUMS":
                entries.append((path.relative_to(results).as_posix(), sha256_file(path)))
        sums = "".join(f"{h}  {rel}\n" for rel, h in entries)
        (results / "SHA256SUMS").write_bytes(sums.encode("utf-8"))
        verified = 0
        for rel, h in entries:
            if sha256_file(results / rel) == h:
                verified += 1
        print(f"[finalize] SHA256SUMS entries={len(entries)} verified={verified} verdict={summary['verdict']}")
        return 0 if not reasons else 2

    print(f"ABORT unknown stage {stage}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
