#!/usr/bin/env python3
"""W69 freeze: hash every source/header/generated-test-copy/binary file
the W69 suite binds, plus the exact config the evaluator checks, into
<root>/PREREGISTRATION.json. Run AFTER the W69 build, BEFORE the frozen
(dev or prospective) evaluator run.

Single canonical key per file (the corrected W66 rule): repo-relative
POSIX for in-repo files, absolute POSIX otherwise. No phantom keys, no
aliases. The required set is derived here from explicit lists, header
globs, build-output discovery and the local Blender discovery -- never
from an incoming manifest. Missing files or key collisions abort the
freeze (exit 1) writing NOTHING. tools/w69_evaluate.py independently
re-derives the identical set (duplicated lists by design) and fails
closed before launching any subprocess on any mismatch. This freeze
refuses to overwrite an existing preregistration.
"""
import argparse
import hashlib
import json
import os
import pathlib

REPO = pathlib.Path(__file__).resolve().parent.parent

EXPLICIT_SOURCES = [
    # W69-owned files.
    "tools/w69_integration/CMakeLists.txt",
    "tools/w69_integration/README.md",
    "tools/w69_integration/w69_probe.cpp",
    "tools/w69_integration/sycl_shim/sycl/sycl.hpp",
    "tools/w69_freeze.py",
    "tools/w69_evaluate.py",
    "tools/w69_glb_strict.py",
    "tools/w69_blender_check.py",
    "tools/w69_controls_check.py",
    # Exact prior stack (referenced, not copied).
    "tools/w66_integration/CMakeLists.txt",
    "tools/w66_integration/README.md",
    "tools/w66_integration/w66_probe.cpp",
    "tools/w65_integration/CMakeLists.txt",
    "tools/w65_integration/README.md",
    "tools/w65_integration/w65_probe.cpp",
    "tools/w65_integration/w65_abi_check.cpp",
    "tools/w65_integration/w65_audit_diff_tests.cpp",
    "tools/w65_integration/audit_prod_wrapper.cpp",
    "tools/w65_make_test_copies.py",
    "tools/w65_evaluate.py",
    "tools/w65_freeze.py",
    "tools/w63_runner.cpp", "tools/w62_runner.cpp", "tools/w60_runner.cpp",
    "tools/w59_bounded.hpp", "tools/w59_sha256.hpp", "tools/w60_bounded.hpp",
    "tools/w62_stream_load.hpp", "tools/w63_bounded.hpp", "tools/w63_orient.hpp",
    "tools/w61_lowmem/overlay/geometry/marching_cubes.h",
    "tools/w61_lowmem/overlay/geometry/marching_cubes.cpp",
    "tools/w53_conflict_local/overlay/geometry/marching_cubes.h",
    "tools/w53_conflict_local/overlay/geometry/marching_cubes.cpp",
    "tools/w64_mesh_audit.cpp",
    "tools/w56_hardening/w56_adapter.hpp",
    "tools/w54_orientation_fix/w54_orient.hpp",
    "tools/w61_tests.cpp", "tools/w62_tests.cpp", "tools/w63_tests.cpp",
    "tools/w61_audit.py",
    "AGENTS.md",
    # Production geometry/image TUs compiled into the W65 libraries.
    "src/geometry/camera.cpp", "src/geometry/se3.cpp", "src/geometry/synthetic.cpp",
    "src/geometry/sweep.cpp", "src/geometry/stereo_prior.cpp", "src/geometry/patchmatch.cpp",
    "src/geometry/fusion.cpp", "src/geometry/surface_refine.cpp",
    "src/geometry/surface_placement.cpp", "src/geometry/depth_consensus.cpp",
    "src/geometry/component_support.cpp", "src/geometry/mesh_orient.cpp",
    "src/geometry/ply.cpp", "src/geometry/analytic_field.cpp", "src/geometry/texture.cpp",
    "src/geometry/bvh.cpp", "src/geometry/atlas.cpp", "src/geometry/bake.cpp",
    "src/geometry/glb.cpp", "src/geometry/raster.cpp", "src/geometry/metrics.cpp",
    "src/geometry/marching_cubes.cpp", "src/geometry/marching_cubes.h",
    "src/geometry/mesh_audit.cpp", "src/geometry/mesh_audit.h",
    "src/image/color.cpp", "src/image/decode.cpp", "src/image/orientation.cpp",
    "src/image/pyramid.cpp", "src/image/tile_cache.cpp", "src/image/encode.cpp",
    # The ACTUAL application export TU linked into w69_probe_cand
    # (compiled /Gy against the sycl_shim; GPU-referencing functions are
    # dead-stripped at link and never executed -- see CMakeLists.txt).
    "src/app/texture.cpp", "src/app/surface_stage.h", "src/app/surface_stage.cpp",
    "src/gpu/runtime.h", "src/gpu/device_info.h", "src/gpu/fusion.h", "src/gpu/sweep.h",
    "src/app/dense_common.h",
    # Repo regression test sources (generated copies are frozen too).
    "tests/geometry/marching_cubes_tests.cpp", "tests/geometry/mesh_orient_tests.cpp",
    "tests/geometry/atlas_tests.cpp", "tests/geometry/bake_tests.cpp",
    "tests/geometry/glb_tests.cpp", "tests/geometry/raster_tests.cpp",
    "tests/testkit/mesh_scenes.h", "tests/testkit/texture_scenes.h",
    "tests/testkit/bake_scene.h", "tests/testkit/sweep_scene.h",
    "tests/testkit/fusion_scene.h",
]

HEADER_GLOBS = [
    ("src/geometry", False),
    ("src/image", False),
    ("src/app", False),
    ("tests/testkit", False),
    ("tools/w61_lowmem/overlay", True),
    ("tools/w53_conflict_local/overlay", True),
]

STACK_BINARIES = [
    "w60_runner.exe", "w65_worker_cand.exe", "w65_worker_base.exe", "w65_probe.exe",
    "w65_abi_cand.exe", "w65_abi_base.exe", "w65_audit_diff_tests.exe",
    "w61_tests.exe", "w62_tests.exe", "w63_tests.exe", "w66_probe.exe",
    "w65_marching_cubes_tests_cand.exe", "w65_marching_cubes_tests_base.exe",
    "w65_mesh_orient_tests_cand.exe", "w65_mesh_orient_tests_base.exe",
    "w65_atlas_tests_cand.exe", "w65_atlas_tests_base.exe",
    "w65_bake_tests_cand.exe", "w65_bake_tests_base.exe",
    "w65_glb_tests_cand.exe", "w65_glb_tests_base.exe",
    "w65_raster_tests_cand.exe", "w65_raster_tests_base.exe",
]
W69_BINARIES = ["w69_probe_cand.exe", "w69_surface_stage.lib"]
REPO_MODULES = ["marching_cubes", "mesh_orient", "atlas", "bake", "glb", "raster"]

WORKSTREAM = "W69 isolated CPU verification of actual application GLB export (exportGlbChecked)"


def find_blender():
    """Newest locally installed Blender under the standard Program Files
    location, or None. Duplicated in w69_evaluate.py by design."""
    base = pathlib.Path(os.environ.get("ProgramFiles", "C:/Program Files"))
    root = base / "Blender Foundation"
    found = []
    if root.is_dir():
        for exe in root.rglob("blender.exe"):
            if exe.is_file():
                found.append(exe)
    if not found:
        return None
    return sorted(found, key=lambda p: p.as_posix())[-1]


def expected_config():
    blender = find_blender()
    return {
        "workerCapBytes": 512 * 1024 * 1024,
        "minWeight": "1.1",
        "repoModules": list(REPO_MODULES),
        "devSpec": "w69d1",
        "prospectiveSpec": "w69p1",
        "fields": {
            "w69d1": {"windowCentre": [0.05, 0.04, -0.02], "n": 168, "voxel": 0.016,
                      "mainCentre": [0.28, -0.34, 0.26], "mainRadius": 0.60,
                      "smallCentre": [-0.58, 0.42, -0.30], "smallRadius": 0.205},
            "w69p1": {"windowCentre": [0.02, 0.00, 0.03], "n": 166, "voxel": 0.0155,
                      "mainCentre": [-0.26, 0.32, -0.18], "mainRadius": 0.545,
                      "smallCentre": [0.60, -0.42, 0.30], "smallRadius": 0.185},
        },
        "patternId": "w69-smooth-sin-checker-v1",
        "controls": {"sheet": "7x6 open planar grid, every 4th face from 1 flipped",
                     "texturePattern": "controlPatternUV(u,v)=(0.12+0.76u, 0.10+0.72v, 0.85-0.55uv)",
                     "invalidPolicies": ["bogus-policy", ""]},
        "rig": {"views": 13, "bakeViews": 12, "heldOutView": 13, "width": 512, "height": 512},
        "atlas": {"targetSize": 1024, "gutter": 4},
        "thresholds": {
            "coverageMin": 0.99,
            "sharpnessMin": 0.80,
            "seamErrorMeanMax": 0.08,
            "chartDistortionMax": 0.25,
            "heldOutPsnrMin": 30.0,
            "heldOutSsimMin": 0.95,
            "heldOutMaeMax": 0.03,
            "pngBlackFractionMax": 0.75,
            "pngUniqueColorsMin": 1000,
            "pngChannelStdMin": 0.03,
            "vertexPatternMeanAbsMax": 0.08,
            "vertexPatternMedianAbsMax": 0.05,
            "vertexPatternP95AbsMax": 0.20,
            "vertexPatternFracLt015Min": 0.95,
            "windingAgreementMin": 0.999,
            "volumeRelTolAnalytic": 0.07,
            "maxNormalError": 0.001,
            "controlTextureFlippedMaxError": 0.03,
            "controlTextureUnflippedMaxError": 0.03,
        },
        "w29LargestFractionGate": 0.99,
        "blenderExe": blender.as_posix() if blender is not None else None,
        "preflightVersion": "w69-failclosed-1",
        "canonicalPathRule": "single canonical POSIX key per file: repo-relative "
                             "for in-repo files, absolute otherwise",
        "commands": [
            "cmake -S tools/w69_integration -B <W69_BUILD> -G \"Visual Studio 17 2022\" -A x64",
            "cmake --build <W69_BUILD> --config Release --parallel",
            "python tools/w69_freeze.py --root <root> --build-dir <W69_BUILD>",
            "python tools/w69_evaluate.py --root <root> --build-dir <W69_BUILD>",
        ],
        "note": "Single prospective run after this freeze; no retuning/retries. "
                "Export is the ACTUAL arcmesh::app::surface::exportGlbChecked "
                "linked from src/app/surface_stage.cpp (no mirrored body). "
                "W29 largest-fraction gate reported separately, intact and "
                "unchanged (the fresh two-part fixture is expected to sit "
                "below 0.99 by design). No production promotion.",
    }


def canonical_key(path):
    rp = pathlib.Path(path).resolve()
    try:
        return rp.relative_to(REPO.resolve()).as_posix()
    except ValueError:
        return rp.as_posix()


def find_in_build(build, name):
    hits = sorted(p for p in pathlib.Path(build).rglob(name) if p.is_file())
    if hits:
        return hits[0]
    return pathlib.Path(build) / "Release" / name


def build_layout(build_dir):
    build = pathlib.Path(build_dir)
    return {
        "build": build,
        "launcher": find_in_build(build, "w60_runner.exe"),
        "worker_cand": find_in_build(build, "w65_worker_cand.exe"),
        "worker_base": find_in_build(build, "w65_worker_base.exe"),
        "probe_cand": find_in_build(build, "w69_probe_cand.exe"),
        "surface_lib": find_in_build(build, "w69_surface_stage.lib"),
        "gen_dir": build / "generated-tests",
        "gen_log": build / "generated-tests.diff.log",
    }


def tasklist_path():
    root = pathlib.Path(os.environ.get("SystemRoot", "C:/Windows"))
    return root / "System32" / "tasklist.exe"


def expected_files(build_dir):
    layout = build_layout(build_dir)
    out = {}

    def add(path):
        key = canonical_key(path)
        if key in out and out[key] != pathlib.Path(path).resolve():
            raise ValueError(f"canonical key collision: {key} -> {out[key]} vs {path}")
        out[key] = pathlib.Path(path).resolve()

    for rel in EXPLICIT_SOURCES:
        add(REPO / rel)
    for rel_dir, recursive in HEADER_GLOBS:
        base = REPO / rel_dir
        files = []
        if base.is_dir():
            it = base.rglob("*") if recursive else base.iterdir()
            files = [p for p in it if p.is_file() and p.suffix.lower() in (".h", ".hpp")]
        for p in sorted(files):
            add(p)
    for name in STACK_BINARIES + W69_BINARIES:
        add(find_in_build(layout["build"], name))
    for mod in REPO_MODULES:
        add(layout["gen_dir"] / f"{mod}_tests.cpp")
    add(layout["gen_log"])
    add(tasklist_path())
    blender = find_blender()
    if blender is not None:
        add(blender)
    return out


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="root (gets PREREGISTRATION.json)")
    ap.add_argument("--build-dir", required=True, help="CMake binary dir of the W69 build")
    a = ap.parse_args()
    root = pathlib.Path(a.root)
    try:
        expected = expected_files(a.build_dir)
    except ValueError as e:
        print(f"FREEZE ABORTED: {e}")
        return 1
    hashes = {}
    missing = []
    for key in sorted(expected):
        p = expected[key]
        if p.is_file():
            hashes[key] = sha256(p)
        else:
            missing.append(key)
    if missing:
        print(f"FREEZE ABORTED, missing {len(missing)} required file(s):")
        for m in missing:
            print("  ", m)
        return 1
    if len(hashes) != len(set(hashes)):
        print("FREEZE ABORTED: duplicate canonical keys")
        return 1
    for key, p in expected.items():
        if canonical_key(p) != key:
            print(f"FREEZE ABORTED: non-canonical key {key!r}")
            return 1
    prereg = {
        "workstream": WORKSTREAM,
        "hashes": hashes,
        "config": expected_config(),
    }
    root.mkdir(parents=True, exist_ok=True)
    out_file = root / "PREREGISTRATION.json"
    if out_file.exists():
        print(f"FREEZE ABORTED: {out_file} already exists; refusing to overwrite a frozen record")
        return 1
    out_file.write_bytes((json.dumps(prereg, indent=1, sort_keys=True) + "\n").encode("utf-8"))
    print(f"froze {len(hashes)} hashes -> {out_file}")
    print(f"preregistration sha256={sha256(out_file)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
