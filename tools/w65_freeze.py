#!/usr/bin/env python3
"""W65 freeze: hash every source/binary/input the prospective suite binds,
plus the exact config the evaluator checks, into <root>/PREREGISTRATION.json.
Run AFTER the prospective build, BEFORE the single prospective evaluator run.
"""
import argparse
import hashlib
import json
import pathlib

REPO = pathlib.Path(__file__).resolve().parent.parent

SOURCES = [
    "tools/w65_integration/CMakeLists.txt",
    "tools/w65_integration/README.md",
    "tools/w65_integration/w65_probe.cpp",
    "tools/w65_integration/w65_abi_check.cpp",
    "tools/w65_integration/w65_audit_diff_tests.cpp",
    "tools/w65_integration/audit_prod_wrapper.cpp",
    "tools/w65_make_test_copies.py",
    "tools/w65_evaluate.py",
    "tools/w65_freeze.py",
    # Exact prior-variant sources (referenced, not copied).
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
    # Repo regression test sources (generated copies are derived from these;
    # the copy diff log in the build dir records the only transformation).
    "tests/geometry/marching_cubes_tests.cpp", "tests/geometry/mesh_orient_tests.cpp",
    "tests/geometry/atlas_tests.cpp", "tests/geometry/bake_tests.cpp",
    "tests/geometry/glb_tests.cpp", "tests/geometry/raster_tests.cpp",
    "tests/testkit/mesh_scenes.h", "tests/testkit/texture_scenes.h",
    "tests/testkit/bake_scene.h", "tests/testkit/sweep_scene.h",
    "tests/testkit/fusion_scene.h",
]

RETAINED = {
    "ordinary": "D:/ARCMesh/W29-topology-admission-20261211/runs/eval-ordinary-ring24/native/dense/field.tsdf",
    "thingap": "D:/ARCMesh/W29-topology-admission-20261211/runs/eval-thin-gap-small-part-32/native/dense/field.tsdf",
}

BINARIES = [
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


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="prospective root (gets PREREGISTRATION.json)")
    ap.add_argument("--build-dir", required=True, help="CMake binary dir of the prospective build")
    a = ap.parse_args()
    root = pathlib.Path(a.root)
    build = pathlib.Path(a.build_dir)
    bindir = build / "Release"
    if not (bindir / "w60_runner.exe").is_file():
        bindir = build
    hashes = {}
    missing = []
    for rel in SOURCES:
        p = REPO / rel
        if p.is_file():
            hashes[rel] = sha256(p)
        else:
            missing.append(rel)
    for label, path in RETAINED.items():
        p = pathlib.Path(path)
        if p.is_file():
            hashes[f"retained:{label}:{p.name}"] = sha256(p)
            hashes[path] = hashes[f"retained:{label}:{p.name}"]
        else:
            missing.append(path)
    for name in BINARIES:
        p = bindir / name
        if p.is_file():
            hashes[str(p.resolve())] = sha256(p)
        else:
            missing.append(str(p))
    # Generated test-copy diff log is part of the frozen record of the only
    # transformation applied to repo test sources.
    genlog = build / "generated-tests.diff.log"
    if genlog.is_file():
        hashes[str(genlog.resolve())] = sha256(genlog)
    else:
        missing.append(str(genlog))
    if missing:
        print(f"FREEZE ABORTED, missing {len(missing)}:")
        for m in missing:
            print("  ", m)
        return 1
    prereg = {
        "workstream": "W65 isolated opt-in native C++20 Windows integration qualification",
        "hashes": hashes,
        "config": {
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
            "repoModules": ["marching_cubes", "mesh_orient", "atlas", "bake", "glb", "raster"],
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
            "prospectiveSpecs": {"sparse": "w65psparse", "small": "w65p1"},
            "devSpecs": {"sparse": "w65dsparse", "small": "w65d1"},
            "commands": [
                "cmake -S tools/w65_integration -B <W65_BUILD> -G \"Visual Studio 17 2022\" -A x64",
                "cmake --build <W65_BUILD> --config Release --parallel",
                "python tools/w65_freeze.py --root <prospective-root> --build-dir <W65_BUILD>",
                "python tools/w65_evaluate.py --root <prospective-root> --build-dir <W65_BUILD>",
            ],
            "note": "Single prospective run after this freeze; no retuning/retries. "
                    "W29 largest-fraction gates reported separately, intact.",
        },
    }
    root.mkdir(parents=True, exist_ok=True)
    out = root / "PREREGISTRATION.json"
    out.write_bytes((json.dumps(prereg, indent=1, sort_keys=True) + "\n").encode("utf-8"))
    print(f"froze {len(hashes)} hashes -> {out}")
    print(f"preregistration sha256={sha256(out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
