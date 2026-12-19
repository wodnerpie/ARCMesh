#!/usr/bin/env python3
"""W66 freeze: hash every source/header/generated-test-copy/binary/retained
file the W66 suite binds, plus the exact config the evaluator checks, into
<root>/PREREGISTRATION.json. Run AFTER the W66 build, BEFORE the frozen
evaluator run.

Corrected successor to tools/w65_freeze.py. The W65 freeze stored each
retained field twice (a phantom "retained:<label>:field.tsdf" key in
addition to its absolute path); W66 stores exactly ONE canonical path per
file:

  * in-repo files: POSIX path relative to the repo root
    (e.g. "tools/w63_runner.cpp");
  * files outside the repo (build outputs, generated test copies,
    retained fields, the system tasklist.exe the evaluator invokes):
    absolute POSIX path
    (e.g. "D:/ARCMesh/W66-prospective-20261212/build/Release/w66_probe.exe").

The required file set is derived here from explicit source lists plus a
glob of the exact header include directories the unchanged W65 CMake
project uses -- never from any incoming manifest. If any required file
is missing, or two entries would collide on one canonical key, the
freeze aborts (exit 1) and writes NOTHING. The evaluator
(tools/w66_evaluate.py) independently re-derives the identical set and
fails closed on any mismatch before launching a single subprocess.
"""
import argparse
import hashlib
import json
import os
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent

# Explicit in-repo sources (compiled, invoked, or read by the suite).
EXPLICIT_SOURCES = [
    # W66-owned files.
    "tools/w66_integration/CMakeLists.txt",
    "tools/w66_integration/README.md",
    "tools/w66_integration/w66_probe.cpp",
    "tools/w66_freeze.py",
    "tools/w66_evaluate.py",
    "tools/w66_test_preflight.py",
    # Exact prior-variant stack (referenced, not copied), as built by the
    # unchanged tools/w65_integration project.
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
    # Repo regression test sources (generated copies are derived from
    # these; the copy diff log in the build dir records the only
    # transformation, and the generated copies themselves are frozen).
    "tests/geometry/marching_cubes_tests.cpp", "tests/geometry/mesh_orient_tests.cpp",
    "tests/geometry/atlas_tests.cpp", "tests/geometry/bake_tests.cpp",
    "tests/geometry/glb_tests.cpp", "tests/geometry/raster_tests.cpp",
    "tests/testkit/mesh_scenes.h", "tests/testkit/texture_scenes.h",
    "tests/testkit/bake_scene.h", "tests/testkit/sweep_scene.h",
    "tests/testkit/fusion_scene.h",
]

# Header include directories the W65 CMake project puts on the include
# path for its TUs: every header there is frozen (derived by globbing,
# independently of any manifest).
HEADER_GLOBS = [
    ("src/geometry", False),
    ("src/image", False),
    ("tests/testkit", False),
    ("tools/w61_lowmem/overlay", True),
    ("tools/w53_conflict_local/overlay", True),
]

RETAINED = {
    "ordinary": "D:/ARCMesh/W29-topology-admission-20261211/runs/eval-ordinary-ring24/native/dense/field.tsdf",
    "thingap": "D:/ARCMesh/W29-topology-admission-20261211/runs/eval-thin-gap-small-part-32/native/dense/field.tsdf",
}

# Binaries produced by the unchanged W65 stack (under
# <build>/w65stack/Release for the W66 wrapper build).
STACK_BINARIES = [
    "w60_runner.exe", "w65_worker_cand.exe", "w65_worker_base.exe", "w65_probe.exe",
    "w65_abi_cand.exe", "w65_abi_base.exe", "w65_audit_diff_tests.exe",
    "w61_tests.exe", "w62_tests.exe", "w63_tests.exe",
    "w65_marching_cubes_tests_cand.exe", "w65_marching_cubes_tests_base.exe",
    "w65_mesh_orient_tests_cand.exe", "w65_mesh_orient_tests_base.exe",
    "w65_atlas_tests_cand.exe", "w65_atlas_tests_base.exe",
    "w65_bake_tests_cand.exe", "w65_bake_tests_base.exe",
    "w65_glb_tests_cand.exe", "w65_glb_tests_base.exe",
    "w65_raster_tests_cand.exe", "w65_raster_tests_base.exe",
]
REPO_MODULES = ["marching_cubes", "mesh_orient", "atlas", "bake", "glb", "raster"]

WORKSTREAM = "W66 isolated fail-closed opt-in native C++20 Windows integration qualification"


def expected_config():
    return {
        "generousCapBytes": 512 * 1024 * 1024,
        "endpoint64MiBBytes": 64 * 1024 * 1024,
        "peakFactor": 1.05,
        "runtimeFactor": 1.25,
        "repOrder": ["base", "cand", "cand", "base", "base", "cand"],
        "minWeight": "1.1",
        "auditDiffChecks": 29,
        "w61Checks": 23,
        "w62Checks": 56,
        "w63Checks": 143,
        "repoModules": list(REPO_MODULES),
        "retainedFieldShas": {
            "ordinary": "4f6cbe32fe1b47648ab27f1e22213fecc67a2b20b0588da65a4debafa2004c9b",
            "thingap": "6bf73603e96559fa4d254b22dec41116b402113c8c43e23ef3445dafa78f24cc",
        },
        "retainedFinalShas": {
            "ordinary": "617cf2faeef7205d66ccbc033f09fb8605d59ead68fef705aa4b1d487cc2e22d",
            "thingap": "abdf296e3ecc63724f3eadb90f04e4d70bb3ac6e15fccc1448b75937d96d22b4",
        },
        "retainedFlippedFaces": {"ordinary": 64, "thingap": 104},
        "w29LargestFractionGate": 0.99,
        "prospectiveSpecs": {"sparse": "w66psparse", "small": "w66p1"},
        "devSpecs": {"sparse": "w66dsparse", "small": "w66d1"},
        "preflightVersion": "w66-failclosed-1",
        "canonicalPathRule": "single canonical POSIX key per file: repo-relative "
                             "for in-repo files, absolute otherwise",
        "commands": [
            "cmake -S tools/w66_integration -B <W66_BUILD> -G \"Visual Studio 17 2022\" -A x64",
            "cmake --build <W66_BUILD> --config Release --parallel",
            "python tools/w66_freeze.py --root <root> --build-dir <W66_BUILD>",
            "python tools/w66_evaluate.py --root <root> --build-dir <W66_BUILD>",
        ],
        "note": "Single prospective run after this freeze; no retuning/retries. "
                "W29 largest-fraction gates reported separately, intact. "
                "W65 frozen 160/161 record stands unpatched; this preregistration "
                "is new and independent.",
    }


def canonical_key(path):
    rp = pathlib.Path(path).resolve()
    try:
        return rp.relative_to(REPO.resolve()).as_posix()
    except ValueError:
        return rp.as_posix()


def build_layout(build_dir):
    """Resolve stack binary dir, W66 probe, and generated-test locations.

    Identical algorithm to w66_evaluate.py (independent re-derivation).
    """
    build = pathlib.Path(build_dir)
    stack_candidates = [build / "w65stack" / "Release", build / "Release",
                        build / "w65stack", build]
    stack_bindir = stack_candidates[0]
    for cand in stack_candidates:
        if (cand / "w60_runner.exe").is_file():
            stack_bindir = cand
            break
    stack_build = stack_bindir.parent if stack_bindir.name.lower() == "release" else stack_bindir
    probe_candidates = [build / "Release" / "w66_probe.exe", build / "w66_probe.exe",
                        stack_bindir / "w66_probe.exe"]
    probe = probe_candidates[0]
    for cand in probe_candidates:
        if cand.is_file():
            probe = cand
            break
    # The W65 CMakeLists writes generated copies under ${CMAKE_BINARY_DIR}
    # (the TOP-level binary dir), even when added via add_subdirectory.
    gen_root = stack_build.parent if stack_build.name.lower() == "w65stack" else stack_build
    return {
        "build": build,
        "stack_bindir": stack_bindir,
        "stack_build": stack_build,
        "probe": probe,
        "gen_dir": gen_root / "generated-tests",
        "gen_log": gen_root / "generated-tests.diff.log",
    }


def tasklist_path():
    root = pathlib.Path(os.environ.get("SystemRoot", "C:/Windows"))
    return root / "System32" / "tasklist.exe"


def expected_files(build_dir):
    """{canonical_key: absolute Path} for every required file. Pure
    derivation: no manifest is consulted."""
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
    for path in RETAINED.values():
        add(pathlib.Path(path))
    for name in STACK_BINARIES:
        add(layout["stack_bindir"] / name)
    add(layout["probe"])
    for mod in REPO_MODULES:
        add(layout["gen_dir"] / f"{mod}_tests.cpp")
    add(layout["gen_log"])
    add(tasklist_path())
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
    ap.add_argument("--build-dir", required=True, help="CMake binary dir of the W66 build")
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
    # Internal consistency: exactly one key per file, keys canonical.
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
