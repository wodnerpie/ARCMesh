"""W74 evaluator (evaluation only): fail-closed staged A/B.

Arms: base = production raster.cpp; cand = generated integer-centre
raster_candidate.cpp (tools/w74_make_candidate.py). Stages, each refusing
to rerun (single prospective run, no retries):

  preflight | gen | build-probes | run-probes |
  build-regressions-base | build-regressions-cand |
  run-regressions | finalize

Usage:
  python tools/w74_evaluate.py --root D:/ARCMesh/W74-pixel-20261212 --stage preflight
Exit: 0 stage completed (regression failures recorded, classified in
finalize), 2 abort (preflight mismatch / build or probe failure / rerun).
"""
import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent

W74_TOOLS = ["tools/w74_probe.cpp", "tools/w74_make_candidate.py",
             "tools/w74_make_test_copies.py", "tools/w74_freeze.py",
             "tools/w74_evaluate.py"]
PROD_SOURCES = [
    "CMakeLists.txt",
    "src/geometry/camera.h", "src/geometry/camera.cpp",
    "src/geometry/raster.h", "src/geometry/raster.cpp",
    "src/geometry/bake.h", "src/geometry/bake.cpp",
    "src/geometry/metrics.h", "src/geometry/metrics.cpp",
    "src/geometry/texture.h", "src/geometry/atlas.h",
    "src/geometry/marching_cubes.h",
    "src/colmap/model.h", "src/colmap/model.cpp",
    "src/image/pyramid.h", "src/image/linear_image.h", "src/image/color.h",
]
TEST_SOURCES = [
    "tests/geometry/camera_tests.cpp", "tests/geometry/raster_tests.cpp",
    "tests/geometry/bake_tests.cpp", "tests/geometry/atlas_tests.cpp",
    "tests/geometry/glb_tests.cpp", "tests/colmap/model_tests.cpp",
    "tests/testkit/texture_scenes.h",
]

GEO_SOURCES = [
    "src/geometry/camera.cpp", "src/geometry/se3.cpp", "src/geometry/synthetic.cpp",
    "src/geometry/sweep.cpp", "src/geometry/stereo_prior.cpp", "src/geometry/patchmatch.cpp",
    "src/geometry/fusion.cpp", "src/geometry/marching_cubes.cpp", "src/geometry/surface_refine.cpp",
    "src/geometry/depth_consensus.cpp", "src/geometry/mesh_audit.cpp",
    "src/geometry/component_support.cpp", "src/geometry/mesh_orient.cpp",
    "src/geometry/ply.cpp", "src/geometry/analytic_field.cpp", "src/geometry/texture.cpp",
    "src/geometry/bvh.cpp", "src/geometry/atlas.cpp", "src/geometry/bake.cpp",
    "src/geometry/glb.cpp", "src/geometry/raster.cpp", "src/geometry/metrics.cpp",
]
IMAGE_SOURCES = [
    "src/image/color.cpp", "src/image/decode.cpp", "src/image/orientation.cpp",
    "src/image/pyramid.cpp", "src/image/tile_cache.cpp", "src/image/encode.cpp",
]
COLMAP_SOURCES = ["src/colmap/model.cpp", "src/colmap/diagnostics.cpp"]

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


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def required_files():
    files = {}
    for rel in W74_TOOLS + PROD_SOURCES + TEST_SOURCES + ["Docs/07_validation/w74_preregistration.md"]:
        files[Path(rel).as_posix()] = REPO / rel
    return files


def expected_config(root):
    return {
        "root": Path(root).as_posix(),
        "probe_config": "prospective",
        "arms": {"base": "production src/geometry/raster.cpp (+0.5 centres)",
                 "cand": "generated integer-centre raster_candidate.cpp"},
        "compiler": "MSVC cl via VS2022 vcvars64, " + CL_FLAGS,
        "denominators": {
            "s1_pixels": 4096, "s2_pixels": 6144,
            "s3_half_pixels": 1024, "s3_double_pixels": 16384,
            "s5_s6_pixels": 64, "heldout_view_pixels": 9216,
            "colmap_pixels": 196608,
        },
        "thresholds": {
            "analytic_uv_max": 0.003,
            "analytic_depth_max_rel": 1e-5,
            "analytic_world_mae_max": 1e-5,
            "colmap_intrinsics_err_max": 1e-9,
            "colmap_pose_err_max": 1e-9,
            "evaluate_replication_psnr_tol_db": 1e-6,
            "hole_allowance_fraction_of_truth": 0.002,
        },
        "expected_candidate_regression_failures": {
            "raster": "first failure substring: Depth on the tilted plane must be the analytic camera z",
        },
        "suites": [name for name, _ in REG_SUITES],
        "commands": [
            "python tools/w74_make_candidate.py --repo <repo> --out <root>/gen/raster_candidate.cpp --log <root>/gen/candidate.diff.log",
            "python tools/w74_make_test_copies.py --repo <repo> --out <root>/gen --log <root>/gen/tests.diff.log",
            "cl (vcvars64) build probe-base / probe-cand (see stage launches in summary)",
            "probe-base/probe-cand --config prospective",
            "cl builds + runs of camera/raster/bake/atlas/glb/colmap suites, both arms",
        ],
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
    print(f"[stage {stage}] launches={len(launches)} wall={rec['wallSeconds']}s slowest={slow}")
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
        print(f"ABORT stage {stage} already completed; single prospective run, no retry")
        raise SystemExit(2)


def run_launch(root, results, label, argv, cwd, env_extra=None, save_stdout=None):
    env = dict(os.environ)
    tmp_root = Path(root) / "work" / "tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    env["TEMP"] = tmp_root.as_posix()
    env["TMP"] = tmp_root.as_posix()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if env_extra:
        env.update(env_extra)
    t0 = time.time()
    proc = subprocess.run([str(a) for a in argv], capture_output=True, text=True,
                          env=env, cwd=str(cwd))
    el = time.time() - t0
    entry = {"label": label, "argv": [str(a) for a in argv], "rc": proc.returncode,
             "seconds": round(el, 3)}
    print(f"[{label}] rc={proc.returncode} {el:.3f}s")
    if save_stdout:
        p = Path(save_stdout)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(proc.stdout + "\nSTDERR\n" + proc.stderr, encoding="utf-8", newline="\n")
    entry["stdoutTail"] = (proc.stdout or "")[-500:]
    entry["stderrTail"] = (proc.stderr or "")[-500:]
    return entry


def preflight(root, results):
    problems = []
    details = {}
    out = Path(results)
    out.mkdir(parents=True, exist_ok=True)
    prereg_path = Path(root) / "PREREGISTRATION.json"
    if not prereg_path.is_file():
        return ["prereg_missing"], {}
    prereg = json.loads(prereg_path.read_text(encoding="utf-8"))
    if prereg.get("config") != expected_config(root):
        problems.append("config_mismatch")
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
    details["checkedFiles"] = checked
    details["expectedFiles"] = len(required)
    return sorted(set(problems)), details


def build_exe(root, results, arm, name, main_rel, gen_tests_dir):
    build_dir = Path(root) / ("build-base" if arm == "base" else "build-cand")
    obj_dir = build_dir / "obj" / name
    obj_dir.mkdir(parents=True, exist_ok=True)
    exe = build_dir / f"{name}.exe"
    geo = []
    for rel in GEO_SOURCES:
        if rel == "src/geometry/raster.cpp" and arm == "cand":
            geo.append(str(Path(root) / "gen" / "raster_candidate.cpp"))
        else:
            geo.append(str(REPO / rel))
    sources = [str(REPO / main_rel) if not main_rel.startswith("<gen>") else str(main_rel[5:])]
    sources += geo + [str(REPO / s) for s in IMAGE_SOURCES] + [str(REPO / s) for s in COLMAP_SOURCES]
    fixture_dir = (Path(gen_tests_dir) / "tests" / "images").as_posix()
    rsp_lines = [CL_FLAGS,
                 f"/I{REPO.as_posix()}/src",
                 f"/I{Path(gen_tests_dir).as_posix()}/tests",
                 f"/DARCMESH_IMAGE_FIXTURE_DIR=\\\"{fixture_dir}\\\"",
                 "/Fo" + obj_dir.as_posix() + "\\",
                 "/Fe" + exe.as_posix()]
    rsp_lines += sources
    rsp_lines.append(CL_LIBS)
    rsp = build_dir / f"{name}.rsp"
    rsp.write_text("\n".join(rsp_lines) + "\n", encoding="utf-8", newline="\n")
    bat = build_dir / f"{name}.bat"
    bat.write_text(
        "@echo off\n"
        "call \"C:\\Program Files\\Microsoft Visual Studio\\2022\\Community\\VC\\Auxiliary\\Build\\vcvars64.bat\" >nul\n"
        f"cl @{rsp.name}\n", encoding="utf-8", newline="\n")
    return run_launch(root, results, f"build:{arm}:{name}",
                      ["cmd", "/c", str(bat)], cwd=build_dir,
                      save_stdout=build_dir / f"{name}.build.log")


def stage_main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--results", default=None, help="defaults to <root>/results")
    ap.add_argument("--stage", required=True)
    ap.add_argument("--probe-config", default="prospective")
    args = ap.parse_args()
    root = Path(args.root)
    results = Path(args.results) if args.results else root / "results"
    stage = args.stage

    if stage == "preflight":
        refuse_if_done(root, results, stage)
        problems, details = preflight(root, results)
        if problems:
            print("PREFLIGHT-FAIL " + ",".join(sorted(set(problems))))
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
        print("ABORT preflight failed; fail closed")
        return 2
    refuse_if_done(root, results, stage)
    py = sys.executable
    launches = []

    if stage == "gen":
        gen = root / "gen"
        gen.mkdir(parents=True, exist_ok=True)
        e = run_launch(root, results, "gen:candidate",
                       [py, str(REPO / "tools" / "w74_make_candidate.py"), "--repo", str(REPO),
                        "--out", str(gen / "raster_candidate.cpp"),
                        "--log", str(gen / "candidate.diff.log")],
                       cwd=root, save_stdout=results / "gen-candidate.stdout.txt")
        launches.append(e)
        # test copies use their own fresh dir so the script's fresh check passes
        tests_out = gen / "testcopies"
        e = run_launch(root, results, "gen:testcopies",
                       [py, str(REPO / "tools" / "w74_make_test_copies.py"), "--repo", str(REPO),
                        "--out", str(tests_out), "--log", str(gen / "tests.diff.log")],
                       cwd=root, save_stdout=results / "gen-tests.stdout.txt")
        launches.append(e)
        if any(x["rc"] != 0 for x in launches):
            append_stage(root, results, stage, launches, extra={"passed": False})
            return 2
        (gen / "GEN_COMPLETE.txt").write_text("candidate + test copies generated\n",
                                              encoding="utf-8", newline="\n")
        append_stage(root, results, stage, launches, extra={"passed": True})
        return 0

    require_stage(root, results, "gen")

    if stage == "build-probes":
        gen_tests = root / "gen" / "testcopies"
        for arm in ("base", "cand"):
            e = build_exe(root, results, arm, f"w74_probe_{arm}",
                          "tools/w74_probe.cpp", gen_tests)
            launches.append(e)
        ok = all(x["rc"] == 0 for x in launches)
        append_stage(root, results, stage, launches, extra={"passed": ok})
        return 0 if ok else 2

    if stage == "run-probes":
        for arm in ("base", "cand"):
            exe = root / ("build-base" if arm == "base" else "build-cand") / f"w74_probe_{arm}.exe"
            work = root / f"probe-work-{arm}"
            work.mkdir(parents=True, exist_ok=True)
            e = run_launch(root, results, f"probe:{arm}",
                           [str(exe), "--arm", arm, "--config", args.probe_config,
                            "--work", str(work), "--out", str(results / f"probe-{arm}.json")],
                           cwd=root, save_stdout=results / f"probe-{arm}.stdout.txt")
            launches.append(e)
        ok = all(x["rc"] == 0 for x in launches)
        append_stage(root, results, stage, launches, extra={"passed": ok})
        return 0 if ok else 2

    if stage in ("build-regressions-base", "build-regressions-cand"):
        arm = "base" if stage.endswith("base") else "cand"
        gen_tests = root / "gen" / "testcopies"
        for name, rel in REG_SUITES:
            # main_rel: generated test copy (cleanup-disabled), not repo original
            main_gen = str(gen_tests / rel)
            e = build_exe(root, results, arm, f"{name}_tests_{arm}",
                          "<gen>" + main_gen, gen_tests)
            launches.append(e)
        ok = all(x["rc"] == 0 for x in launches)
        append_stage(root, results, stage, launches, extra={"passed": ok})
        return 0 if ok else 2

    if stage == "run-regressions":
        require_stage(root, results, "build-regressions-base")
        require_stage(root, results, "build-regressions-cand")
        record = {}
        for arm in ("base", "cand"):
            build_dir = root / ("build-base" if arm == "base" else "build-cand")
            for name, _rel in REG_SUITES:
                exe = build_dir / f"{name}_tests_{arm}.exe"
                run_dir = root / f"run-{arm}" / name
                run_dir.mkdir(parents=True, exist_ok=True)
                e = run_launch(root, results, f"regression:{arm}:{name}",
                               [str(exe)], cwd=run_dir,
                               save_stdout=results / f"regression-{arm}-{name}.stdout.txt")
                launches.append(e)
                record[f"{arm}:{name}"] = {"rc": e["rc"], "seconds": e["seconds"]}
        append_stage(root, results, stage, launches, extra={"passed": True, "record": record})
        return 0

    if stage == "finalize":
        require_stage(root, results, "run-probes")
        require_stage(root, results, "run-regressions")
        summary = finalize(root, results)
        # write summary + checksums
        sp = results / "summary.json"
        with open(sp, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(summary, fh, indent=1, sort_keys=True)
            fh.write("\n")
        entries = []
        for path in sorted(results.rglob("*")):
            if path.is_file() and path.name not in ("SHA256SUMS", "summary.json"):
                entries.append((sha256_file(path), path.relative_to(results).as_posix()))
        sums = results / "SHA256SUMS"
        with open(sums, "w", encoding="utf-8", newline="\n") as fh:
            for d, rel in entries:
                fh.write(f"{d}  {rel}\n")
        stages = read_stages(root, results)
        total = round(sum(e["seconds"] for r in stages for e in r["launches"]), 3)
        slow = max((e for r in stages for e in r["launches"]),
                   key=lambda e: e["seconds"], default=None)
        print(f"DONE totalLaunchSeconds={total} slowest={slow} sums={len(entries)} "
              f"sha256={sha256_file(sums)} verdict={summary['verdict']}")
        append_stage(root, results, stage, [], extra={"passed": True, "verdict": summary["verdict"]})
        return 0

    print(f"unknown stage {stage}")
    return 2


def _load_dump(path, channels):
    raw = Path(path).read_bytes()
    w, h = struct.unpack_from("<II", raw, 0)
    n = w * h
    rgb = np.frombuffer(raw, dtype="<f4", count=n * channels, offset=8).reshape(h, w, channels)
    cov = np.frombuffer(raw, dtype=np.uint8, count=n, offset=8 + n * channels * 4).reshape(h, w)
    return w, h, rgb, cov


def _enc_lum(rgb):
    lin = 0.2126 * rgb[:, :, 0].astype(np.float64) + 0.7152 * rgb[:, :, 1].astype(np.float64) \
        + 0.0722 * rgb[:, :, 2].astype(np.float64)
    lin = np.clip(lin, 0.0, 1.0)
    return np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(lin, 1.0 / 2.4) - 0.055)


def _matched_metrics(render_rgb, render_cov, truth_rgba, truth_cov, mask):
    n = int(mask.sum())
    if n == 0:
        return {"n": 0, "psnr": 0.0, "ssim": 0.0, "maeLum": 0.0, "maeRgb": 0.0}
    x = _enc_lum(render_rgb)[mask]
    y = _enc_lum(truth_rgba[:, :, :3])[mask]
    d = x - y
    mse = float(np.mean(d * d))
    psnr = 100.0 if mse <= 0 else min(100.0, -10.0 * np.log10(mse))
    mr, mt = float(x.mean()), float(y.mean())
    vr = max(0.0, float(np.mean(x * x)) - mr * mr)
    vt = max(0.0, float(np.mean(y * y)) - mt * mt)
    cov = float(np.mean(x * y)) - mr * mt
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    num = (2 * mr * mt + c1) * (2 * cov + c2)
    den = (mr * mr + mt * mt + c1) * (vr + vt + c2)
    ssim = num / den if den > 0 else 1.0
    mae_rgb = float(np.mean(np.abs(render_rgb[mask].astype(np.float64)
                                   - truth_rgba[:, :, :3][mask].astype(np.float64))))
    return {"n": n, "psnr": float(psnr), "ssim": float(ssim),
            "maeLum": float(np.mean(np.abs(d))), "maeRgb": mae_rgb}


def finalize(root, results):
    results = Path(results)
    base = json.loads((results / "probe-base.json").read_text(encoding="utf-8"))
    cand = json.loads((results / "probe-cand.json").read_text(encoding="utf-8"))
    stages = read_stages(root, results)
    reg = {}
    for r in stages:
        if r["stage"] == "run-regressions":
            reg = r["extra"].get("record", {})
    cfg = expected_config(root)
    th = cfg["thresholds"]
    den = cfg["denominators"]
    problems = []

    def check_denoms(probe, label):
        pairs = [("scene_s1_slanted_pinhole", "tex_nPixels", den["s1_pixels"]),
                 ("scene_s2_nonsquare_offaxis", "tex_nPixels", den["s2_pixels"]),
                 ("scene_s3_resized_half", "tex_nPixels", den["s3_half_pixels"]),
                 ("scene_s3_resized_double", "tex_nPixels", den["s3_double_pixels"]),
                 ("scene_s5_shared_edge", None, den["s5_s6_pixels"])]
        for scene, field, expect in pairs:
            if field is None:
                continue
            got = probe.get(scene, {}).get(field)
            if got != expect:
                problems.append(f"denominator:{label}:{scene}={got}!={expect}")

    check_denoms(base, "base")
    check_denoms(cand, "cand")
    if base.get("config") != "prospective" or cand.get("config") != "prospective":
        problems.append("probe_config_not_prospective")
    if base.get("armOffset") != 0.5 or cand.get("armOffset") != 0.0:
        problems.append("arm_offset_mismatch")

    def analytic_ok(probe):
        s = probe["scene_s1_slanted_pinhole"]
        return (s.get("tex_uvInteriorN", 0) > 0
                and s["tex_uvMax"] <= th["analytic_uv_max"]
                and s["tex_depthMaxRel"] <= th["analytic_depth_max_rel"]
                and s["tex_worldMAE"] <= th["analytic_world_mae_max"])

    base_analytic_ok = analytic_ok(base)
    cand_analytic_ok = analytic_ok(cand)
    # texture hash A must match across arms (fixed bake identical)
    bake_hash_equal = {}
    for pat in ("smooth", "fine"):
        bake_hash_equal[pat] = (base["heldout_scenes"][pat].get("texA_fnv")
                                == cand["heldout_scenes"][pat].get("texA_fnv"))
    # evaluate seam: non-heldout fields identical across arms
    eval_fields = ["coverage", "coverageFractionOfTexelsInsideTriangles", "observedTexels",
                   "triangleTexels", "leakedTexels", "leakageFraction", "seamSamples",
                   "seamErrorMean", "sharpnessRatio"]
    eval_equal = {}
    for pat in ("smooth", "fine"):
        eb = base["heldout_scenes"][pat]["evaluate_fixed"]
        ec = cand["heldout_scenes"][pat]["evaluate_fixed"]
        eval_equal[pat] = all(eb.get(f) == ec.get(f) for f in eval_fields)
    # heldout gains (fixed bake, per view)
    gains = {}
    for pat in ("smooth", "fine"):
        gains[pat] = {}
        for hi in (0, 1):
            hb = base["heldout_scenes"][pat][f"fixedBake_h{hi}"]
            hc = cand["heldout_scenes"][pat][f"fixedBake_h{hi}"]
            gains[pat][f"h{hi}"] = {
                "psnr_base": hb["fixed_psnrLumDb"], "psnr_cand": hc["fixed_psnrLumDb"],
                "psnr_delta": hc["fixed_psnrLumDb"] - hb["fixed_psnrLumDb"],
                "maeRgb_base": hb["fixed_maeRgb"], "maeRgb_cand": hc["fixed_maeRgb"],
                "ssim_base": hb["fixed_ssimLum"], "ssim_cand": hc["fixed_ssimLum"],
                "holesTruth_base": hb["fixed_holesTruthOnly"],
                "holesTruth_cand": hc["fixed_holesTruthOnly"],
                "holesRender_base": hb["fixed_holesRenderOnly"],
                "holesRender_cand": hc["fixed_holesRenderOnly"],
            }
    # Matched-mask scoring (primary endpoint): same pixels for both arms —
    # truth-covered AND covered by both renders. Per-arm masked metrics
    # above use different denominators and are reported as secondary.
    matched = {}
    matched_problems = []
    for pat in ("smooth", "fine"):
        matched[pat] = {}
        for hi in (0, 1):
            try:
                _w, _h, trgb, tcov = _load_dump(
                    Path(root) / "probe-work-base" / f"heldout_{pat}_h{hi}_truth.bin", 4)
                _w2, _h2, tcov2_rgb, tcov2 = _load_dump(
                    Path(root) / "probe-work-cand" / f"heldout_{pat}_h{hi}_truth.bin", 4)
                if not np.array_equal(tcov, tcov2):
                    matched_problems.append(f"truth_cov_mismatch:{pat}:h{hi}")
                entry = {}
                # Primary mask: truth-eroded (4-neighbour) interior pixels
                # covered by both renders. Silhouette-adjacent pixels are
                # excluded from the primary endpoint because analytic-source
                # edge texels are contaminated by miss-fill; full-mask
                # metrics are kept as secondary fields.
                tmask = tcov != 0
                eroded = tmask.copy()
                eroded[1:-1, 1:-1] = (tmask[1:-1, 1:-1] & tmask[:-2, 1:-1]
                                      & tmask[2:, 1:-1] & tmask[1:-1, :-2]
                                      & tmask[1:-1, 2:])
                eroded[0, :] = False
                eroded[-1, :] = False
                eroded[:, 0] = False
                eroded[:, -1] = False
                for bake in ("fixed", "prod"):
                    _w3, _h3, brgb, bcov = _load_dump(
                        Path(root) / "probe-work-base" / f"heldout_{pat}_h{hi}_{bake}.bin", 3)
                    _w4, _h4, crgb, ccov = _load_dump(
                        Path(root) / "probe-work-cand" / f"heldout_{pat}_h{hi}_{bake}.bin", 3)
                    full_mask = tmask & (bcov != 0) & (ccov != 0)
                    mask = eroded & (bcov != 0) & (ccov != 0)
                    mb = _matched_metrics(brgb, bcov, trgb, tcov, mask)
                    mc = _matched_metrics(crgb, ccov, trgb, tcov, mask)
                    fb = _matched_metrics(brgb, bcov, trgb, tcov, full_mask)
                    fc = _matched_metrics(crgb, ccov, trgb, tcov, full_mask)
                    entry[bake] = {
                        "n_matched": mb["n"],
                        "base": mb, "cand": mc,
                        "psnr_delta": mc["psnr"] - mb["psnr"],
                        "maeRgb_delta": mc["maeRgb"] - mb["maeRgb"],
                        "ssim_delta": mc["ssim"] - mb["ssim"],
                        "full_n_matched": fb["n"],
                        "full_base": fb, "full_cand": fc,
                        "full_psnr_delta": fc["psnr"] - fb["psnr"],
                        "full_maeRgb_delta": fc["maeRgb"] - fb["maeRgb"],
                    }
                matched[pat][f"h{hi}"] = entry
            except Exception as exc:  # noqa: BLE001 - recorded as gate problem
                matched_problems.append(f"dump_load_failed:{pat}:h{hi}:{exc}")
    problems.extend(matched_problems)
    fine_gain = (not matched_problems) and all(
        matched["fine"][f"h{hi}"]["fixed"]["psnr_delta"] > 0
        and matched["fine"][f"h{hi}"]["fixed"]["maeRgb_delta"] < 0
        for hi in (0, 1))
    smooth_ok = (not matched_problems) and all(
        matched["smooth"][f"h{hi}"]["fixed"]["psnr_delta"] >= -0.05
        for hi in (0, 1))
    # Replication: probe pooled (C++) vs production evaluateTexture (C++).
    replication = {}
    replication_ok = True
    for arm_label, probe in (("base", base), ("cand", cand)):
        replication[arm_label] = {}
        for pat in ("smooth", "fine"):
            pooled = probe["heldout_scenes"][pat]["fixedPooled"]
            ev = probe["heldout_scenes"][pat]["evaluate_fixed"]
            d_psnr = abs(pooled["psnrLumDb"] - ev["heldOutPsnr"])
            d_ssim = abs(pooled["ssimLum"] - ev["heldOutSsim"])
            d_mae = abs(pooled["maeLum"] - ev["heldOutMeanAbsError"])
            replication[arm_label][pat] = {"d_psnr": d_psnr, "d_ssim": d_ssim, "d_mae": d_mae,
                                           "n_pooled": pooled["nBoth"],
                                           "n_evaluate": ev["heldOutPixels"]}
            if d_psnr > 1e-6 or d_ssim > 1e-9 or d_mae > 1e-12:
                replication_ok = False
    holes_ok = True
    for pat in ("smooth", "fine"):
        for hi in (0, 1):
            g = gains[pat][f"h{hi}"]
            allow = th["hole_allowance_fraction_of_truth"] * den["heldout_view_pixels"]
            if g["holesTruth_cand"] > g["holesTruth_base"] + allow:
                holes_ok = False
    shared_ok = (base["scene_s5_shared_edge"]["rgbMismatch.Reversed"] == 0
                 and cand["scene_s5_shared_edge"]["rgbMismatch.Reversed"] == 0
                 and base["scene_s5_shared_edge"]["depthMismatchReversed"] == 0
                 and cand["scene_s5_shared_edge"]["depthMismatchReversed"] == 0)
    colmap_ok = (base["colmap_roundtrip"].get("ok") and cand["colmap_roundtrip"].get("ok")
                 and base["colmap_roundtrip"]["intrinsicsErrMax"] <= th["colmap_intrinsics_err_max"]
                 and cand["colmap_roundtrip"]["intrinsicsErrMax"] <= th["colmap_intrinsics_err_max"]
                 and base["colmap_roundtrip"]["poseErrMax"] <= th["colmap_pose_err_max"]
                 and cand["colmap_roundtrip"]["poseErrMax"] <= th["colmap_pose_err_max"])
    # regressions classification
    reg_class = {}
    for name, _ in REG_SUITES:
        b = reg.get(f"base:{name}", {}).get("rc")
        c = reg.get(f"cand:{name}", {}).get("rc")
        if name == "raster":
            exp_sub = cfg["expected_candidate_regression_failures"]["raster"]
            exp_sub = exp_sub.split("substring: ", 1)[1]
            logp = results / "regression-cand-raster.stdout.txt"
            text = logp.read_text(encoding="utf-8", errors="replace") if logp.is_file() else ""
            if b == 0 and c != 0 and exp_sub in text:
                cls = "expected_failure"
            elif b == 0 and c == 0:
                cls = "pass_both"
            else:
                cls = "unexpected"
        else:
            cls = "pass_both" if (b == 0 and c == 0) else "unexpected"
        reg_class[name] = {"base_rc": b, "cand_rc": c, "class": cls}
    reg_ok = all(v["class"] in ("pass_both", "expected_failure") for v in reg_class.values())
    gen_hash = sha256_file(Path(root) / "gen" / "raster_candidate.cpp") \
        if (Path(root) / "gen" / "raster_candidate.cpp").is_file() else None
    verdict_reasons = []
    if problems:
        verdict_reasons.append("denominator/config problems: " + ",".join(problems))
    if not cand_analytic_ok:
        verdict_reasons.append("candidate fails analytic gate")
    if base_analytic_ok:
        verdict_reasons.append("baseline unexpectedly passes analytic gate (non-discriminating harness)")
    if not fine_gain:
        verdict_reasons.append("fine matched held-out gain absent")
    if not smooth_ok:
        verdict_reasons.append("smooth matched PSNR regression beyond 0.05 dB")
    if not replication_ok:
        verdict_reasons.append("probe replication disagrees with production evaluateTexture")
    if not holes_ok:
        verdict_reasons.append("hole regression beyond allowance")
    if not shared_ok:
        verdict_reasons.append("shared-edge order dependence")
    if not colmap_ok:
        verdict_reasons.append("COLMAP roundtrip failure")
    if not all(bake_hash_equal.values()):
        verdict_reasons.append("fixed-bake texture hash differs across arms")
    if not all(eval_equal.values()):
        verdict_reasons.append("evaluate non-heldout fields differ across arms")
    if not reg_ok:
        verdict_reasons.append("unexpected regression classification")
    verdict = "RECOMMEND_FIX" if not verdict_reasons else "DO_NOT_FIX"
    total = round(sum(e["seconds"] for r in stages for e in r["launches"]), 3)
    slow = max((e for r in stages for e in r["launches"]), key=lambda e: e["seconds"], default=None)
    return {
        "schema": "w74-evaluation-v1",
        "root": Path(root).as_posix(),
        "preregistrationSha256": sha256_file(Path(root) / "PREREGISTRATION.json"),
        "candidateRasterSha256": gen_hash,
        "problems": problems,
        "gates": {
            "base_analytic_ok": base_analytic_ok,
            "cand_analytic_ok": cand_analytic_ok,
            "fine_gain_matched": fine_gain,
            "smooth_no_regression_matched": smooth_ok,
            "replication_ok": replication_ok,
            "holes_ok": holes_ok,
            "shared_edge_ok": shared_ok,
            "colmap_ok": colmap_ok,
            "bake_hash_equal": bake_hash_equal,
            "evaluate_nonheldout_equal": eval_equal,
            "regressions_ok": reg_ok,
        },
        "heldout_gains_fixed_bake_perarm": gains,
        "heldout_matched": matched,
        "replication": replication,
        "regressions": reg_class,
        "scene_s1_base": base["scene_s1_slanted_pinhole"],
        "scene_s1_cand": cand["scene_s1_slanted_pinhole"],
        "scene_s4_distorted_base": base["scene_s4_distorted"],
        "scene_s4_distorted_cand": cand["scene_s4_distorted"],
        "verdict": verdict,
        "verdict_reasons": verdict_reasons,
        "totalLaunchSeconds": total,
        "slowestLaunch": slow,
        "stages": [r["stage"] for r in stages],
    }


if __name__ == "__main__":
    raise SystemExit(stage_main())
