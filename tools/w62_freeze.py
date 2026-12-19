#!/usr/bin/env python3
"""W62 freeze (evaluation only): hash every source/binary that the
single prospective suite will use and write PREREGISTRATION.json/.md
into the prospective root. Refuses to overwrite an existing prereg.
Run AFTER building the prospective binaries and BEFORE the one
prospective evaluator run. No tuning afterwards.
"""
import argparse
import hashlib
import json
import pathlib
import sys

REPO = pathlib.Path(r"E:\AI\ARCMesh")

REPO_FILES = [
    "tools/w62_runner.cpp",
    "tools/w62_stream_load.hpp",
    "tools/w62_probe.cpp",
    "tools/w62_tests.cpp",
    "tools/w62_evaluate.py",
    "tools/w62_freeze.py",
    "tools/w62_build_cand_worker.bat",
    "tools/w62_build_base_worker.bat",
    "tools/w62_build_launcher.bat",
    "tools/w62_build_probe.bat",
    "tools/w62_build_tests.bat",
    "tools/w59_runner.cpp",
    "tools/w59_bounded.hpp",
    "tools/w59_sha256.hpp",
    "tools/w60_runner.cpp",
    "tools/w60_bounded.hpp",
    "tools/w61_audit.py",
    "tools/w56_hardening/w56_adapter.hpp",
    "tools/w54_orientation_fix/w54_orient.hpp",
    "tools/w61_lowmem/overlay/geometry/marching_cubes.h",
    "tools/w61_lowmem/overlay/geometry/marching_cubes.cpp",
    "tools/w53_conflict_local/overlay/geometry/marching_cubes.h",
    "tools/w53_conflict_local/overlay/geometry/marching_cubes.cpp",
    "src/geometry/mesh_audit.cpp",
    "src/geometry/ply.cpp",
    "src/geometry/fusion.cpp",
    "src/geometry/camera.cpp",
    "src/geometry/sweep.cpp",
    "src/geometry/se3.cpp",
    "src/geometry/raster.cpp",
    "src/geometry/analytic_field.cpp",
    "src/geometry/fusion.h",
    "src/geometry/analytic_field.h",
    "src/geometry/marching_cubes.h",
    "src/geometry/mesh_audit.h",
    "src/geometry/ply.h",
    "AGENTS.md",
]

BINARY_FILES = [
    "build-probe/w62_probe.exe",
    "build-tests/w62_tests.exe",
    "build-launcher/w60_runner.exe",
    "build-baseworker/w62_worker_base.exe",
    "build-candworker/w62_worker_cand.exe",
]

CONFIG = {
    "reductionThreshold": 0.20,
    "runtimeFactor": 1.25,
    "sparsePeakFactor": 1.05,
    "launcherPeakFactor": 1.25,
    "launcherPeakSlackBytes": 4194304,
    "generousCapBytes": 536870912,
    "discCapDenseBytes": 137363456,
    "endpoint64MiBSparseBytes": 67108864,
    "chunkBytes": 65536,
    "testsChecks": 56,
    "reps": 3,
    "repOrder": ["base", "cand", "cand", "base", "base", "cand"],
    "minWeight": "1.1",
}

SPECS = {
    "dev": {
        "wd1": "sphere c=(-0.29,0.17,0.23) r=0.57 voxel=0.046 n=56 kind0-dense",
        "wd2": "sphere c=(0.33,-0.07,-0.19) r=0.64 voxel=0.032 n=80 kind0-dense",
        "wddense": "sphere c=(-0.13,0.27,0.09) r=0.62 voxel=0.0125 n=168 kind0-dense",
        "wdsparse": "sphere c=(0.19,-0.23,-0.05) r=0.65 voxel=0.0105 n=184 kind3-sparse-band",
        "wdpert": "perturbed c=(0.05,-0.03,0.07) r=0.58 voxel=0.021 n=112 kind1",
        "wdadj": "adjacent-infeasible fixture kind2",
    },
    "prospective": {
        "wp1": "sphere c=(0.23,0.31,-0.17) r=0.58 voxel=0.044 n=60 kind0-dense",
        "wp2": "sphere c=(-0.37,-0.11,0.29) r=0.66 voxel=0.030 n=84 kind0-dense",
        "wpdense": "sphere c=(0.09,-0.29,0.21) r=0.63 voxel=0.013 n=164 kind0-dense",
        "wpsparse": "sphere c=(-0.21,0.13,-0.31) r=0.64 voxel=0.010 n=188 kind3-sparse-band",
        "wppert": "perturbed c=(-0.07,0.09,-0.05) r=0.60 voxel=0.020 n=116 kind1",
        "wpadj": "adjacent-infeasible fixture kind2",
    },
}

GATES_SUMMARY = [
    "binaries present + marker separation (cand=w62-streaming+w61, base=w61 only)",
    "w62_tests 56/56 (malformed matrix, hash mismatch, concurrent denial, estimator/preflight)",
    "direct probe buffered-vs-stream byte+stats parity on every field, stream SHA/FNV tokens",
    "final PLY byte parity base-vs-cand per field/rep; extract stats parity on controls",
    "dense median whole peak reduction >=20% (512MiB whole cap, medians of 3)",
    "sparse median whole peak <=1.05x baseline (no material regression)",
    "median worker wall <=1.25x on rep fields",
    "launcher median poll peak <=1.25x + 4MiB on rep fields (launcher hashing streams; measured separately)",
    "load preflight demand delta == fileSize-65536 (within 1MiB) on rep fields",
    "dense discriminating cap 137363456 B: candidate publishes, baseline refuses W59_FAIL_MEMORY_CAP_LOAD",
    "fault-inject arm exit 11 W59_FAIL_HARDWARE_FAULT; publish-inject preserves staged evidence",
    "hash-mismatch direct refusal W59_FAIL_INPUT_HASH with no output",
    "malformed truncated/trailing launcher refusals W59_FAIL_PHASE_EXCEPTION, unpublished",
    "sentinel destination preserved (DESTINATION_EXISTS, bytes intact)",
    "concurrent write/read-write/rename denied during held load; then publishes with parity",
    "zero Job members (affirmative zero, singleton PID) on every launch; zero unexpected SEH",
    "independent audits clean on dense+sparse candidate finals",
    "SEPARATE outstanding endpoint (not a primary gate): 64MiB whole-cap sparse publication, reported honestly",
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"D:\ARCMesh\W62-prospective-20261212")
    args = ap.parse_args()
    root = pathlib.Path(args.root)
    prereg = root / "PREREGISTRATION.json"
    if prereg.exists():
        print(f"refusing to overwrite existing {prereg}")
        return 3
    hashes = {}
    missing = []
    for rel in REPO_FILES:
        p = REPO / rel
        if not p.is_file():
            missing.append(rel)
        else:
            hashes[rel] = sha256(p)
    for rel in BINARY_FILES:
        p = root / rel
        if not p.is_file():
            missing.append(str(p))
        else:
            hashes[p.as_posix()] = sha256(p)
    if missing:
        print(f"missing files: {missing}")
        return 3
    doc = {
        "schema": "w62_preregistration_v1",
        "config": CONFIG,
        "specs": SPECS,
        "gates": GATES_SUMMARY,
        "hashes": hashes,
    }
    prereg.write_text(json.dumps(doc, indent=1) + "\n")
    md = [
        "# W62 preregistration (frozen before the prospective run)",
        "",
        "Single prospective suite: `python tools/w62_evaluate.py` (no --dev).",
        "No retuning, no rerun into the same results directory.",
        "",
        "Config: " + json.dumps(CONFIG, sort_keys=True),
        "",
        "Prospective specs:",
    ]
    for k, v in SPECS["prospective"].items():
        md.append(f"- {k}: {v}")
    md.append("")
    md.append("Gates:")
    for g in GATES_SUMMARY:
        md.append(f"- {g}")
    md.append("")
    md.append(f"Hashed inputs: {len(hashes)} (see PREREGISTRATION.json).")
    (root / "PREREGISTRATION.md").write_text("\n".join(md) + "\n")
    print(f"froze {len(hashes)} hashes -> {prereg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
