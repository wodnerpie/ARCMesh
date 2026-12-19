"""W72 evaluator (evaluation only): fail-closed preflight, geometry-only
denominator re-check, then the SINGLE retained evaluation (probe run +
independent strict GLB parse + headless Blender import per capture).

Preflight re-derives the required file set and the expected config
independently of the incoming preregistration (duplicated derivation, as
in W66) and fails closed BEFORE any subprocess launch on: missing or
malformed preregistration, duplicate JSON keys, aliased/non-canonical or
omitted/extra hash keys, config mismatch, hash mismatch, missing bound
files, or a non-fresh results root. The denominators phase re-runs the
geometry-only probe mode and compares against the frozen denominators;
a mismatch aborts (exit 2) before any bake/export launch. `--preflight-only`
runs preflight alone (zero launches by construction). Exit: 0 all primary
gates pass, 1 any primary gate fails (reported, not retried), 2 abort.

Usage:
  python tools/w72_evaluate.py --root <root> --build-dir <build> \
      --out-root <results> [--dev] [--preflight-only]
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

THRESHOLDS = {
    "coverageMin": 0.99,
    "leakageTexelsMax": 0,
    "sharpnessMin": 0.80,
    "seamErrorMeanMax": 0.08,
    "chartDistortionMax": 0.25,
    "heldOutPsnrMin": 30.0,
    "heldOutSsimMin": 0.95,
    "heldOutMaeMax": 0.03,
    "heldOutHolesMax": 0,
    "componentUnpaintedMax": 0.01,
    "componentCoveredTexelsMin": 16,
    "vertexBlackMax": 0.01,
    "pngBlackVsNeitherMaxDiff": 0.005,
    "windingAgreementMin": 0.999,
    "blenderRelTol": 0.0001,
}
W29_LARGEST_FRACTION_GATE = 0.99
SCALE = 1.0
ATLAS_CAP = 2048
GUTTER = 4

GEOM_COMMON = [
    "camera", "se3", "synthetic", "sweep", "stereo_prior", "patchmatch",
    "fusion", "surface_refine", "surface_placement", "depth_consensus",
    "component_support", "mesh_orient", "ply", "analytic_field", "texture",
    "bvh", "atlas", "bake", "glb", "raster", "metrics",
]
IMAGE_COMMON = ["color", "decode", "orientation", "pyramid", "tile_cache", "encode"]


def captures_config(mode, root):
    if mode == "dev":
        base = Path(root) / "fixture4"
        return [{
            "capture": "fixture4",
            "ply": (base / "mesh.ply").as_posix(),
            "expected_ply_sha256": None,
            "model": (base / "model").as_posix(),
            "images": (base / "images").as_posix(),
            "frames": (base / "frames.json").as_posix(),
            "dense_model": None,
            "w66_audit": None,
            "fixture_manifest": (base / "fixture.json").as_posix(),
            "held_indices": [2, 6, 10],
        }]
    w29 = "D:/ARCMesh/W29-topology-admission-20261211"
    return [
        {
            "capture": "ordinary",
            "ply": "D:/ARCMesh/W66-prospective-20261212/results/arms/ordinary/whole512_cand.ply",
            "expected_ply_sha256": "617cf2faeef7205d66ccbc033f09fb8605d59ead68fef705aa4b1d487cc2e22d",
            "model": f"{w29}/runs/eval-ordinary-ring24/native/align",
            "images": f"{w29}/controls/ordinary-ring24/input/images",
            "frames": f"{w29}/controls/ordinary-ring24/input/frames.json",
            "dense_model": f"{w29}/runs/eval-ordinary-ring24/native/dense/model.json",
            "w66_audit": "D:/ARCMesh/W66-prospective-20261212/results/audits/ordinary_cand_audit.json",
            "held_indices": [4, 12, 20],
        },
        {
            "capture": "thin-gap",
            "ply": "D:/ARCMesh/W66-prospective-20261212/results/arms/thingap/whole512_cand.ply",
            "expected_ply_sha256": "abdf296e3ecc63724f3eadb90f04e4d70bb3ac6e15fccc1448b75937d96d22b4",
            "model": f"{w29}/runs/eval-thin-gap-small-part-32/native/align",
            "images": f"{w29}/controls/thin-gap-small-part-32/input/images",
            "frames": f"{w29}/controls/thin-gap-small-part-32/input/frames.json",
            "dense_model": f"{w29}/runs/eval-thin-gap-small-part-32/native/dense/model.json",
            "w66_audit": "D:/ARCMesh/W66-prospective-20261212/results/audits/thingap_cand_audit.json",
            "held_indices": [5, 16, 26],
        },
    ]


def held_names_for(frames_path, indices):
    frames = json.loads(Path(frames_path).read_text(encoding="utf-8"))
    if len(set(frames)) != len(frames):
        raise ValueError(f"duplicate frame names in {frames_path}")
    return [frames[i] for i in indices]


def find_blender():
    roots = [Path("C:/Program Files/Blender Foundation")]
    found = []
    for root in roots:
        if root.is_dir():
            found += sorted(root.glob("*/blender.exe"))
    return found[-1] if found else None


def key_for(path):
    path = Path(path)
    try:
        rel = path.resolve().relative_to(REPO.resolve())
        return rel.as_posix()
    except ValueError:
        return path.as_posix()


def required_files(mode, root, build_dir):
    """Canonical key -> absolute Path. Duplicated in w72_freeze.py."""
    files = {}

    def add(path):
        path = Path(path)
        files[key_for(path)] = path

    repo_files = [
        "tools/w72_freeze.py", "tools/w72_evaluate.py", "tools/w72_glb_strict.py",
        "tools/w72_blender_check.py", "tools/w72_make_fixture.py",
        "tools/w72_integration/CMakeLists.txt", "tools/w72_integration/README.md",
        "tools/w72_integration/w72_probe.cpp",
        "tools/w66_integration/CMakeLists.txt", "tools/w65_integration/CMakeLists.txt",
        "tools/w65_make_test_copies.py",
        "tools/w61_lowmem/overlay/geometry/marching_cubes.cpp",
        "tools/w61_lowmem/overlay/geometry/marching_cubes.h",
        "tools/w64_mesh_audit.cpp",
        "src/app/surface_export.h", "src/app/surface_export.cpp",
        "src/app/dense_common.h",
        "src/colmap/model.h", "src/colmap/model.cpp",
    ]
    repo_files += [f"src/geometry/{name}.cpp" for name in GEOM_COMMON]
    repo_files += [f"src/image/{name}.cpp" for name in IMAGE_COMMON]
    for rel in repo_files:
        add(REPO / rel)
    for pattern in ("src/geometry/*.h", "src/image/*.h", "src/colmap/*.h",
                    "tools/w61_lowmem/overlay/geometry/*.h"):
        for path in sorted(REPO.glob(pattern)):
            add(path)
    add(Path(build_dir) / "Release" / "w72_probe_cand.exe")
    add(Path(build_dir) / "Release" / "w72_surface_export.lib")
    add(Path(build_dir) / "generated-tests.diff.log")
    blender = find_blender()
    if blender is not None:
        add(blender)
    for cap in captures_config(mode, root):
        add(cap["ply"])
        model = Path(cap["model"])
        for name in ("cameras.txt", "images.txt", "points3D.txt"):
            add(model / name)
        add(cap["frames"])
        frames = json.loads(Path(cap["frames"]).read_text(encoding="utf-8"))
        for name in frames:
            add(Path(cap["images"]) / name)
        if cap.get("dense_model"):
            add(cap["dense_model"])
        if cap.get("w66_audit"):
            add(cap["w66_audit"])
        if cap.get("fixture_manifest"):
            add(cap["fixture_manifest"])
        add(Path(root) / "denominators" / f"{cap['capture']}.json")
    return files


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_json_no_dupes(path):
    text = Path(path).read_text(encoding="utf-8")

    def hook(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(f"duplicate JSON key: {key}")
            obj[key] = value
        return obj

    return json.loads(text, object_pairs_hook=hook)


def expected_config(mode, root, build_dir):
    captures = []
    for cap in captures_config(mode, root):
        entry = dict(cap)
        entry["held_names"] = held_names_for(cap["frames"], cap["held_indices"])
        captures.append(entry)
    return {
        "mode": mode,
        "scale": SCALE,
        "atlas_cap": ATLAS_CAP,
        "gutter": GUTTER,
        "thresholds": THRESHOLDS,
        "w29_largest_fraction_gate": W29_LARGEST_FRACTION_GATE,
        "captures": captures,
        "blender_exe": find_blender().as_posix() if find_blender() else None,
        "probe_exe": (Path(build_dir) / "Release" / "w72_probe_cand.exe").as_posix(),
        "holdout_rule": "held_indices are 0-based into the frozen frames.json "
                        "list; bake set = all other frames; density and bake "
                        "use bake views only; held views finalise identically "
                        "and are used only for evaluation (texture-only "
                        "holdout; geometry/cameras reused, disclosed).",
        "commands": [
            "w72_probe_cand denominators --ply <ply> --model <model> --scale 1.0 "
            "--heldout <names> --out <denominators-check.json>",
            "w72_probe_cand run --ply <ply> --model <model> --images <images> "
            "--scale 1.0 --atlas-cap 2048 --gutter 4 --heldout <names> "
            "--glb <out.glb> --out <run.json>",
            "python tools/w72_glb_strict.py --glb <out.glb> --ply <ply> --json <strict.json>",
            "blender --background --factory-startup --python "
            "tools/w72_blender_check.py -- --glb <out.glb> --json <blender.json>",
        ],
    }


def config_matches(expected, actual):
    problems = []
    if not isinstance(actual, dict):
        return ["config_not_object"]
    for key in ("mode", "scale", "atlas_cap", "gutter", "thresholds",
                "w29_largest_fraction_gate", "blender_exe", "probe_exe",
                "holdout_rule", "commands"):
        if actual.get(key) != expected.get(key):
            problems.append(f"config_mismatch:{key}")
    exp_caps = expected["captures"]
    act_caps = actual.get("captures")
    if not isinstance(act_caps, list) or len(act_caps) != len(exp_caps):
        problems.append("config_mismatch:captures_length")
        return problems
    for exp, act in zip(exp_caps, act_caps):
        if not isinstance(act, dict):
            problems.append("config_mismatch:capture_not_object")
            continue
        for key in exp:
            if key == "denominators":
                continue
            if act.get(key) != exp[key]:
                problems.append(f"config_mismatch:{exp.get('capture')}:{key}")
        denom = act.get("denominators")
        if not isinstance(denom, dict) or not all(
                k in denom for k in ("mesh_vertices", "mesh_triangles",
                                     "vertex_component_count",
                                     "component_face_counts_sorted_desc",
                                     "held_covered_pixels", "held_width_height")):
            problems.append(f"config_mismatch:{exp.get('capture')}:denominators")
    return problems


def preflight(mode, root, build_dir, out_root):
    categories = []
    details = {}
    out = Path(out_root)
    fresh = (not out.exists()) or (out.is_dir() and not any(out.iterdir()))
    if not fresh:
        categories.append("results_root_not_fresh")
        return categories, details, None
    prereg_path = Path(root) / "PREREGISTRATION.json"
    if not prereg_path.is_file():
        categories.append("prereg_missing")
        return categories, details, None
    try:
        prereg = load_json_no_dupes(prereg_path)
    except Exception as exc:  # noqa: BLE001
        categories.append("prereg_malformed")
        details["error"] = str(exc)
        return categories, details, None
    try:
        expected = expected_config(mode, root, build_dir)
    except Exception as exc:  # noqa: BLE001
        categories.append("expected_config_failed")
        details["error"] = str(exc)
        return categories, details, prereg
    categories += config_matches(expected, prereg.get("config", {}))
    # Required-set derivation (independent of the incoming manifest).
    try:
        required = required_files(mode, root, build_dir)
    except Exception as exc:  # noqa: BLE001
        categories.append("required_files_failed")
        details["error"] = str(exc)
        return categories, details, prereg
    hashes = prereg.get("hashes", {})
    if not isinstance(hashes, dict):
        categories.append("hashes_not_object")
        hashes = {}
    wanted_keys = set(required.keys())
    have_keys = set(hashes.keys())
    for key in sorted(wanted_keys - have_keys):
        categories.append("hash_coverage_omitted")
        details.setdefault("omitted", []).append(key)
    for key in sorted(have_keys - wanted_keys):
        categories.append("hash_coverage_extra")
        details.setdefault("extra", []).append(key)
    # Duplicate-alias: two different keys resolving to the same path.
    seen_paths = {}
    for key in have_keys:
        p = Path(key)
        norm = key_for(p if p.is_absolute() else REPO / key)
        if norm in seen_paths and seen_paths[norm] != key:
            categories.append("hash_key_duplicate_alias")
            details.setdefault("aliases", []).append(key)
        seen_paths[norm] = key
    checked = 0
    for key in sorted(wanted_keys & have_keys):
        path = required[key]
        if not path.is_file():
            categories.append("bound_file_missing")
            details.setdefault("missing", []).append(key)
            continue
        digest = sha256_file(path)
        checked += 1
        expected_hash = hashes[key]
        if not (isinstance(expected_hash, str) and len(expected_hash) == 64
                and all(c in "0123456789abcdef" for c in expected_hash)):
            categories.append("hash_value_malformed")
            details.setdefault("malformed", []).append(key)
        elif digest != expected_hash:
            categories.append("hash_mismatch")
            details.setdefault("mismatched", []).append(key)
    details["checkedFiles"] = checked
    details["expectedFiles"] = len(wanted_keys)
    return categories, details, prereg


def rel_close(a, b, tol):
    return abs(a - b) <= tol * (1.0 + abs(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--build-dir", required=True)
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--preflight-only", action="store_true")
    args = ap.parse_args()
    mode = "dev" if args.dev else "prospective"
    root = Path(args.root)
    build_dir = Path(args.build_dir)
    out_root = Path(args.out_root) if args.out_root else root / "results"
    wall_start = time.time()
    categories, details, prereg = preflight(mode, root, build_dir, out_root)
    if categories:
        print("PREFLIGHT-FAIL " + ",".join(sorted(set(categories))))
        print(json.dumps({"categories": sorted(set(categories)), **details},
                         indent=1, sort_keys=True))
        if "results_root_not_fresh" not in categories:
            out_root.mkdir(parents=True, exist_ok=True)
            with open(out_root / "PREFLIGHT_FAILED.json", "w", newline="\n") as fh:
                json.dump({"categories": sorted(set(categories)), **details,
                           "subprocessesLaunchedBeforeFailure": 0},
                          fh, indent=1, sort_keys=True)
                fh.write("\n")
        return 2
    print(f"PREFLIGHT-PASS checked={details.get('checkedFiles')} "
          f"expected={details.get('expectedFiles')} launches=0")
    if args.preflight_only:
        return 0

    out_root.mkdir(parents=True, exist_ok=True)
    tmp_root = out_root / "tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    launches = []

    def launch(label, argv, env_extra=None, save_stdout=None):
        env = dict(os.environ)
        env["TEMP"] = tmp_root.as_posix()
        env["TMP"] = tmp_root.as_posix()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        if env_extra:
            env.update(env_extra)
        started = time.time()
        proc = subprocess.run(argv, capture_output=True, text=True, env=env)
        elapsed = time.time() - started
        launches.append({"label": label, "argv": [str(a) for a in argv],
                         "rc": proc.returncode, "seconds": round(elapsed, 3)})
        if save_stdout is not None:
            Path(save_stdout).parent.mkdir(parents=True, exist_ok=True)
            Path(save_stdout).write_text(
                proc.stdout + "\nSTDERR\n" + proc.stderr, encoding="utf-8", newline="\n")
        return proc, elapsed

    captures_cfg = {c["capture"]: c for c in prereg["config"]["captures"]}
    probe_exe = Path(build_dir) / "Release" / "w72_probe_cand.exe"
    blender = find_blender()
    hashes = prereg["hashes"]

    def frozen_hash_for(abs_path):
        return hashes.get(key_for(Path(abs_path)))

    evaluation = {
        "schema": "w72-evaluation-v1",
        "mode": mode,
        "root": root.as_posix(),
        "buildDir": build_dir.as_posix(),
        "preregistrationSha256": sha256_file(root / "PREREGISTRATION.json"),
        "launches": launches,
        "captures": {},
        "w29Gates": [],
        "denominatorsPhase": {},
        "notes": [
            "Texture-only holdout: mesh geometry, production cameras and "
            "mesh-rendered occlusion depth are reused from the retained "
            "reconstruction; only RGB colour is held out. This is not a "
            "release claim.",
            "Held-out images enter through the production finalise path "
            "(alpha forced opaque), so the held-out denominator is the "
            "render-covered pixel count; covered-on-black pixels are "
            "reported per view as a diagnostic.",
        ],
    }

    # ---- denominators phase (geometry only; abort before bake on mismatch)
    denom_abort = None
    for cap_name, cap in captures_cfg.items():
        cap_dir = out_root / cap_name
        cap_dir.mkdir(parents=True, exist_ok=True)
        check_path = cap_dir / "denominators-check.json"
        argv = [str(probe_exe), "denominators", "--ply", cap["ply"],
                "--model", cap["model"], "--scale", str(SCALE),
                "--heldout", ",".join(cap["held_names"]),
                "--out", str(check_path)]
        proc, _ = launch(f"denominators:{cap_name}", argv,
                         save_stdout=cap_dir / "denominators.stdout.txt")
        entry = {"rc": proc.returncode}
        if proc.returncode != 0:
            denom_abort = f"denominators probe failed rc={proc.returncode} ({cap_name})"
            evaluation["denominatorsPhase"][cap_name] = entry
            break
        got = json.loads(check_path.read_text(encoding="utf-8"))
        frozen = cap["denominators"]
        checks = {
            "mesh_vertices": got["mesh"]["vertices"] == frozen["mesh_vertices"],
            "mesh_triangles": got["mesh"]["triangles"] == frozen["mesh_triangles"],
            "vertex_component_count":
                got["vertex_components"]["count"] == frozen["vertex_component_count"],
            "component_face_counts":
                got["vertex_components"]["face_counts_sorted_desc"]
                == frozen["component_face_counts_sorted_desc"],
            "held_covered_pixels":
                {h["name"]: h["covered_pixels"] for h in got["held_out"]}
                == frozen["held_covered_pixels"],
            "held_width_height":
                {h["name"]: [h["width"], h["height"]] for h in got["held_out"]}
                == frozen["held_width_height"],
            "view_names_equal_frames":
                sorted(v["name"] for v in got["views"])
                == sorted(json.loads(Path(cap["frames"]).read_text(encoding="utf-8"))),
        }
        entry["checks"] = checks
        entry["ok"] = all(checks.values())
        evaluation["denominatorsPhase"][cap_name] = entry
        if not entry["ok"]:
            denom_abort = (f"denominators mismatch for {cap_name}: "
                           + ",".join(k for k, v in checks.items() if not v))
            break
    if denom_abort is not None:
        evaluation["abort"] = denom_abort
        with open(out_root / "w72_evaluation.json", "w", newline="\n") as fh:
            json.dump(evaluation, fh, indent=1, sort_keys=True)
            fh.write("\n")
        print(f"ABORT before bake: {denom_abort}")
        return 2

    # ---- single retained evaluation ---------------------------------------
    blender_exe = find_blender()
    total_pass = 0
    total_gates = 0
    for cap_name, cap in captures_cfg.items():
        cap_dir = out_root / cap_name
        gates = []

        def gate(name, ok, detail):
            gates.append({"name": name, "ok": bool(ok), "detail": str(detail)})

        frames = json.loads(Path(cap["frames"]).read_text(encoding="utf-8"))
        images_dir = Path(cap["images"])
        listing = sorted(p.name for p in images_dir.iterdir() if p.is_file())
        gate("provenance:frames_equal_images_dir", sorted(frames) == listing,
             f"frames={len(frames)} files={len(listing)}")
        ply_hash = frozen_hash_for(cap["ply"])
        if cap.get("expected_ply_sha256"):
            gate("provenance:ply_sha256_matches_w54", ply_hash == cap["expected_ply_sha256"],
                 str(ply_hash))
        # Dense provenance cross-checks (prospective only).
        if cap.get("dense_model"):
            try:
                dense = json.loads(Path(cap["dense_model"]).read_text(encoding="utf-8"))
                mf = {e["name"]: e["sha256"] for e in dense.get("model_files", [])}
                model_dir = Path(cap["model"])
                ok_mf = all(
                    mf.get(name) == frozen_hash_for(model_dir / name)
                    for name in ("cameras.txt", "images.txt", "points3D.txt"))
                gate("provenance:dense_model_files_match", ok_mf, str(mf))
                gate("provenance:dense_images_path",
                     str(dense.get("images", "")).replace("\\", "/").rstrip("/")
                     == cap["images"].rstrip("/"),
                     str(dense.get("images")))
                gate("provenance:dense_model_path",
                     str(dense.get("model", "")).replace("\\", "/").rstrip("/")
                     == cap["model"].rstrip("/"),
                     str(dense.get("model")))
                view_hashes_ok = True
                view_detail = []
                for view in dense.get("views", []):
                    want = frozen_hash_for(images_dir / view["name"])
                    if view.get("sha256") != want:
                        view_hashes_ok = False
                        view_detail.append(view["name"])
                gate("provenance:dense_view_hashes_match", view_hashes_ok,
                     ",".join(view_detail) or f"{len(dense.get('views', []))} views")
            except Exception as exc:  # noqa: BLE001
                gate("provenance:dense_model_files_match", False, f"error {exc}")
        # W66 audit cross-check (prospective only).
        if cap.get("w66_audit"):
            try:
                audit66 = json.loads(Path(cap["w66_audit"]).read_text(encoding="utf-8"))
                denom = json.loads((cap_dir / "denominators-check.json")
                                   .read_text(encoding="utf-8"))
                ok = (audit66["vertices"] == denom["mesh"]["vertices"]
                      and audit66["triangles"] == denom["mesh"]["triangles"]
                      and audit66["vertex_components"]
                      == denom["vertex_components"]["count"]
                      and audit66["largest_vertex_faces"]
                      == denom["vertex_components"]["face_counts_sorted_desc"][0])
                gate("provenance:w66_audit_topology_matches", ok,
                     json.dumps(audit66)[:200])
            except Exception as exc:  # noqa: BLE001
                gate("provenance:w66_audit_topology_matches", False, f"error {exc}")

        glb_path = cap_dir / f"{cap_name}.glb"
        run_json = cap_dir / "run.json"
        argv = [str(probe_exe), "run", "--ply", cap["ply"], "--model", cap["model"],
                "--images", cap["images"], "--scale", str(SCALE),
                "--atlas-cap", str(ATLAS_CAP), "--gutter", str(GUTTER),
                "--heldout", ",".join(cap["held_names"]),
                "--glb", str(glb_path), "--out", str(run_json)]
        proc, _ = launch(f"run:{cap_name}", argv,
                         save_stdout=cap_dir / "run.stdout.txt")
        gate("run:probe_rc0", proc.returncode == 0, f"rc={proc.returncode}")
        run = None
        if proc.returncode == 0 and run_json.is_file():
            run = json.loads(run_json.read_text(encoding="utf-8"))
        strict = None
        blender_report = None
        if run is not None:
            TH = THRESHOLDS
            m = run["metrics"]
            gate("atlas:valid_and_sized",
                 run["atlas"]["valid"] and run["atlas"]["width"] > 0
                 and run["export"]["report"]["texture_width"] == run["atlas"]["width"]
                 and run["export"]["report"]["texture_height"] == run["atlas"]["height"],
                 f"{run['atlas']['width']}x{run['atlas']['height']} charts="
                 f"{run['atlas']['charts']}")
            gate("atlas:chart_distortion_max", m["chart_distortion_max"] <= TH["chartDistortionMax"],
                 f"{m['chart_distortion_max']}")
            gate("bake:coverage_ge_0.99",
                 m["triangle_coverage_fraction"] >= TH["coverageMin"],
                 f"{m['triangle_coverage_fraction']} ({m['observed_texels']}/"
                 f"{m['triangle_texels']} texels)")
            gate("bake:leakage_zero", m["leaked_texels"] <= TH["leakageTexelsMax"],
                 f"leaked={m['leaked_texels']} from_occlusion={m['leaked_texels_from_occlusion']}")
            gate("bake:sharpness_ge_0.80", m["sharpness_ratio"] >= TH["sharpnessMin"],
                 f"{m['sharpness_ratio']} over {m['sharpness_pairs']} pairs")
            gate("bake:seam_mean_le_0.08", m["seam_error_mean"] <= TH["seamErrorMeanMax"],
                 f"{m['seam_error_mean']} over {m['seam_samples']} pairs")
            frozen_denoms = cap["denominators"]["held_covered_pixels"]
            frozen_total = sum(frozen_denoms.values())
            gate("heldout:pixels_eq_frozen_denominator",
                 run["held_out"]["pixels"] == frozen_total,
                 f"pixels={run['held_out']['pixels']} frozen={frozen_total}")
            gate("heldout:per_view_covered_eq_frozen",
                 all(h["covered_pixels"] == frozen_denoms.get(h["name"])
                     for h in run["held_out_per_view"]),
                 json.dumps({h["name"]: h["covered_pixels"]
                             for h in run["held_out_per_view"]}))
            gate("heldout:psnr_ge_30", run["held_out"]["psnr"] >= TH["heldOutPsnrMin"],
                 f"{run['held_out']['psnr']} dB")
            gate("heldout:ssim_ge_0.95", run["held_out"]["ssim"] >= TH["heldOutSsimMin"],
                 f"{run['held_out']['ssim']}")
            gate("heldout:mae_le_0.03", run["held_out"]["mae"] <= TH["heldOutMaeMax"],
                 f"{run['held_out']['mae']}")
            holes_total = sum(h["hole_pixels"] for h in run["held_out_per_view"])
            gate("heldout:holes_zero", holes_total <= TH["heldOutHolesMax"], f"holes={holes_total}")
            # Per-component unpainted (native texel-centre census).
            paints = run["components_paint"]
            gated = [p for p in paints if p["covered_texels"] >= TH["componentCoveredTexelsMin"]]
            worst = max((p["unpainted_fraction"] for p in gated), default=0.0)
            gate("components:unpainted_le_0.01", worst <= TH["componentUnpaintedMax"],
                 f"worst={worst} over {len(gated)} components with covered>="
                 f"{TH['componentCoveredTexelsMin']}; largest={paints[0] if paints else None}; "
                 f"second={paints[1] if len(paints) > 1 else None}")
            # Export / native validation.
            gate("export:preserve_ok",
                 run["export"]["ok"] and run["export"]["policy"] == "preserve"
                 and run["export"]["report"]["inferred_faces"] == 0,
                 f"bytes={run['export']['report']['bytes']}")
            gate("export:raw_mesh_unchanged",
                 run["export"]["raw_mesh_hash_before"] == run["export"]["raw_mesh_hash_after"],
                 run["export"]["raw_mesh_hash_before"])
            gate("export:orientation_clean",
                 run["export"]["orientation"]["misoriented_after"] == 0
                 and run["export"]["orientation"]["nonmanifold_edges"] == 0,
                 json.dumps(run["export"]["orientation"]))
            gate("glb:native_validate_ok",
                 run["validation"]["ok"] and run["validation"]["errors"] == []
                 and not run["validation"]["has_fill_primitive"],
                 f"errors={run['validation']['errors']}")
            gate("glb:round_trip_exact",
                 run["round_trip"]["pos_uv_mismatch"] == 0
                 and run["round_trip"]["tri_mismatch"] == 0,
                 json.dumps(run["round_trip"]))
            # Independent strict parse.
            strict_path = cap_dir / "strict.json"
            sargs = [sys.executable, str(REPO / "tools" / "w72_glb_strict.py"),
                     "--glb", str(glb_path), "--ply", cap["ply"],
                     "--json", str(strict_path)]
            sproc, _ = launch(f"strict:{cap_name}", sargs,
                              save_stdout=cap_dir / "strict.stdout.txt")
            if strict_path.is_file():
                strict = json.loads(strict_path.read_text(encoding="utf-8"))
            gate("strict:passed", strict is not None and strict.get("passed") is True,
                 f"rc={sproc.returncode}")
            if strict is not None:
                gate("strict:topology_unchanged",
                     strict["glb_boundary_edges"] == strict["ply_boundary_edges"]
                     and strict["glb_nonmanifold_edges"] == strict["ply_nonmanifold_edges"]
                     and strict["glb_misoriented_edges"] == strict["ply_misoriented_edges"]
                     and strict["glb_component_face_counts"] == strict["ply_component_face_counts"]
                     and strict["position_set_equal"] and strict["triangles_unordered_equal"],
                     f"boundary {strict['glb_boundary_edges']} vs {strict['ply_boundary_edges']}, "
                     f"components {strict['glb_vertex_components']}")
                gate("strict:winding_agreement",
                     strict.get("winding_agreement", 0.0) >= TH["windingAgreementMin"],
                     f"{strict.get('winding_agreement')}")
                gate("strict:uv_in_range",
                     strict.get("uv_out_of_range", 1) == 0
                     and strict.get("uv_nonfinite", 1) == 0
                     and strict.get("position_nonfinite", 1) == 0,
                     f"uvout={strict.get('uv_out_of_range')}")
                gate("strict:png_dimensions_match_atlas",
                     strict.get("png_width") == run["atlas"]["width"]
                     and strict.get("png_height") == run["atlas"]["height"],
                     f"{strict.get('png_width')}x{strict.get('png_height')}")
                neither_frac = (run["texture_counts"]["neither"]
                                / run["texture_counts"]["texels"]) \
                    if run["texture_counts"]["texels"] else 0.0
                gate("strict:png_black_matches_neither",
                     abs(strict.get("png_black_fraction", 1.0) - neither_frac)
                     <= TH["pngBlackVsNeitherMaxDiff"],
                     f"png_black={strict.get('png_black_fraction')} neither={neither_frac}")
                bake_ids = {str(v["id"]) for v in run["views"] if v["role"] == "bake"}
                held_ids = {str(v["id"]) for v in run["views"] if v["role"] == "held_out"}
                src_ids = set(strict.get("extras", {}).get("textureSourceIds", []))
                gate("strict:texture_source_ids_are_bake_ids",
                     src_ids == bake_ids and not (src_ids & held_ids),
                     f"src={sorted(src_ids)} bake={sorted(bake_ids)}")
                gate("strict:extras_consistent",
                     strict.get("extras", {}).get("inferredFaces") == 0
                     and strict.get("extras", {}).get("metric") is False
                     and strict.get("extras", {}).get("vertices") == strict.get("prim0_vertices")
                     and strict.get("extras", {}).get("triangles") == strict.get("prim0_triangles"),
                     json.dumps(strict.get("extras", {}))[:240])
                comp_black = strict.get("components_vertex_black", [])
                gated_b = [c for c in comp_black if c["prim_vertices"] >= TH["componentCoveredTexelsMin"]]
                worst_b = max((c["black_fraction"] for c in gated_b), default=0.0)
                gate("strict:vertex_black_le_0.01", worst_b <= TH["vertexBlackMax"],
                     f"worst={worst_b}; largest={comp_black[0] if comp_black else None}; "
                     f"second={comp_black[1] if len(comp_black) > 1 else None}")
            # Blender import.
            if blender_exe is None:
                gate("blender:available", False, "no blender.exe found")
            else:
                cfg_dir = out_root / "blender-config" / cap_name
                cfg_dir.mkdir(parents=True, exist_ok=True)
                bjson = cap_dir / "blender.json"
                bargs = [str(blender_exe), "--background", "--factory-startup",
                         "--python", str(REPO / "tools" / "w72_blender_check.py"), "--",
                         "--glb", str(glb_path), "--json", str(bjson)]
                bproc, _ = launch(f"blender:{cap_name}", bargs,
                                  env_extra={"BLENDER_USER_CONFIG": cfg_dir.as_posix()},
                                  save_stdout=cap_dir / "blender.stdout.txt")
                if bjson.is_file():
                    blender_report = json.loads(bjson.read_text(encoding="utf-8"))
                gate("blender:passed", blender_report is not None
                     and blender_report.get("passed") is True, f"rc={bproc.returncode}")
                if blender_report is not None and strict is not None:
                    gate("blender:counts_match",
                         blender_report["vertices"] == strict["prim0_vertices"]
                         and blender_report["triangles"] == strict["prim0_triangles"]
                         and blender_report["uv_out_of_range"] == 0
                         and blender_report["normal_mismatch_faces"] == 0,
                         f"v={blender_report['vertices']} t={blender_report['triangles']}")
                    imgs = blender_report.get("images", [])
                    gate("blender:image_packed_srgb",
                         bool(imgs) and imgs[0]["packed"] is True
                         and imgs[0]["colorspace"] == "sRGB"
                         and list(imgs[0]["size"]) == [run["atlas"]["width"], run["atlas"]["height"]],
                         json.dumps(imgs))
                    per_obj = blender_report["per_object"][0] if blender_report.get("per_object") else {}
                    tol = TH["blenderRelTol"]
                    ext_ok = len(per_obj.get("world_bbox_sorted_extents", [])) == 3 and all(
                        rel_close(a, b, tol) for a, b in zip(
                            per_obj["world_bbox_sorted_extents"], strict["sorted_extents"]))
                    gate("blender:extents_match", ext_ok,
                         f"{per_obj.get('world_bbox_sorted_extents')} vs {strict['sorted_extents']}")
                    vol_b = per_obj.get("object_space_signed_volume", 0.0)
                    vol_s = strict.get("signed_volume", 0.0)
                    gate("blender:volume_matches",
                         abs(vol_s) > 0 and rel_close(vol_b, vol_s, tol),
                         f"blender={vol_b} strict={vol_s} det={per_obj.get('matrix_world_determinant')}")
        passed = sum(1 for g in gates if g["ok"])
        total_pass += passed
        total_gates += len(gates)
        evaluation["captures"][cap_name] = {
            "gatesPassed": passed,
            "gatesTotal": len(gates),
            "allPass": passed == len(gates),
            "gates": gates,
            "runSeconds": run["seconds"] if run else None,
            "heldOutPerView": run["held_out_per_view"] if run else None,
            "metrics": run["metrics"] if run else None,
            "bake": run["bake"] if run else None,
            "atlas": run["atlas"] if run else None,
            "density": run["density"] if run else None,
            "componentsPaint": run["components_paint"] if run else None,
            "exportReport": run["export"]["report"] if run else None,
            "glbPath": glb_path.as_posix() if glb_path.is_file() else None,
            "glbSha256": sha256_file(glb_path) if glb_path.is_file() else None,
            "glbBytes": glb_path.stat().st_size if glb_path.is_file() else None,
            "strictPassed": strict.get("passed") if strict else None,
            "blenderPassed": blender_report.get("passed") if blender_report else None,
        }
        # W29 gate reported separately, unchanged (never in primary count).
        if run is not None:
            frac = run["vertex_components"]["largest_fraction"]
            evaluation["w29Gates"].append({
                "capture": cap_name,
                "name": "w29_largest_component_face_fraction_ge_0.99",
                "value": frac,
                "gate": W29_LARGEST_FRACTION_GATE,
                "ok": frac >= W29_LARGEST_FRACTION_GATE,
            })

    evaluation["primaryGatesPassed"] = total_pass
    evaluation["primaryGatesTotal"] = total_gates
    evaluation["allPrimaryPass"] = total_pass == total_gates
    evaluation["wallSeconds"] = round(time.time() - wall_start, 3)
    slow = max(launches, key=lambda e: e["seconds"]) if launches else None
    evaluation["slowestLaunch"] = slow
    with open(out_root / "w72_evaluation.json", "w", newline="\n") as fh:
        json.dump(evaluation, fh, indent=1, sort_keys=True)
        fh.write("\n")
    # LF SHA256SUMS over the results tree.
    entries = []
    for path in sorted(out_root.rglob("*")):
        if path.is_file() and path.name != "SHA256SUMS":
            rel = path.relative_to(out_root).as_posix()
            entries.append((sha256_file(path), rel))
    sums_path = out_root / "SHA256SUMS"
    with open(sums_path, "w", encoding="utf-8", newline="\n") as fh:
        for digest, rel in entries:
            fh.write(f"{digest}  {rel}\n")
    print(f"GATES {total_pass}/{total_gates} launches={len(launches)} "
          f"slowest={slow['label'] if slow else '-'} "
          f"{slow['seconds'] if slow else 0}s wall={evaluation['wallSeconds']}s")
    print(f"sums: {len(entries)} entries sha256={sha256_file(sums_path)}")
    return 0 if evaluation["allPrimaryPass"] else 1


if __name__ == "__main__":
    sys.exit(main())
