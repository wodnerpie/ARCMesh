#!/usr/bin/env python3
"""W63 freeze (evaluation only): hash every source/binary that the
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
    "tools/w63_orient.hpp",
    "tools/w63_bounded.hpp",
    "tools/w63_runner.cpp",
    "tools/w63_probe.cpp",
    "tools/w63_tests.cpp",
    "tools/w63_evaluate.py",
    "tools/w63_freeze.py",
    "tools/w63_build_cand_worker.bat",
    "tools/w63_build_base_worker.bat",
    "tools/w63_build_launcher.bat",
    "tools/w63_build_probe.bat",
    "tools/w63_build_tests.bat",
    "tools/w62_runner.cpp",
    "tools/w62_stream_load.hpp",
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
    "src/geometry/math.h",
    "AGENTS.md",
]

BINARY_FILES = [
    "build-probe/w63_probe.exe",
    "build-tests/w63_tests.exe",
    "build-launcher/w60_runner.exe",
    "build-baseworker/w63_worker_base.exe",
    "build-candworker/w63_worker_cand.exe",
]

RETAINED_FIELDS = {
    "ordinary": "D:/ARCMesh/W29-topology-admission-20261211/runs/eval-ordinary-ring24/native/dense/field.tsdf",
    "thingap": "D:/ARCMesh/W29-topology-admission-20261211/runs/eval-thin-gap-small-part-32/native/dense/field.tsdf",
}

CONFIG = {
    "runtimeFactor": 1.25,
    "peakFactor": 1.05,
    "launcherPeakFactor": 1.25,
    "launcherPeakSlackBytes": 4194304,
    "generousCapBytes": 536870912,
    "endpoint64MiBSparseBytes": 67108864,
    "chunkBytes": 65536,
    "testsChecks": 143,
    "reps": 3,
    "repOrder": ["base", "cand", "cand", "base", "base", "cand"],
    "minWeight": "1.1",
    "retainedFieldShas": {
        "ordinary": "4f6cbe32fe1b47648ab27f1e22213fecc67a2b20b0588da65a4debafa2004c9b",
        "thingap": "6bf73603e96559fa4d254b22dec41116b402113c8c43e23ef3445dafa78f24cc",
    },
    "retainedFinalShas": {
        "ordinary": "617cf2faeef7205d66ccbc033f09fb8605d59ead68fef705aa4b1d487cc2e22d",
        "thingap": "abdf296e3ecc63724f3eadb90f04e4d70bb3ac6e15fccc1448b75937d96d22b4",
    },
    "retainedFlippedFaces": {"ordinary": 64, "thingap": 104},
}

SPECS = {
    "dev": {
        "w63d1": "sphere c=(-0.31,0.19,0.07) r=0.57 voxel=0.046 n=56 kind0-dense",
        "w63d2": "sphere c=(0.27,-0.15,-0.23) r=0.64 voxel=0.032 n=80 kind0-dense",
        "w63ddense": "sphere c=(-0.17,0.23,-0.11) r=0.62 voxel=0.0125 n=168 kind0-dense",
        "w63dsparse": "sphere c=(0.15,-0.19,0.21) r=0.65 voxel=0.0105 n=184 kind3-sparse-band",
        "w63dpert": "perturbed c=(0.03,-0.05,0.09) r=0.58 voxel=0.021 n=112 kind1",
        "w63dadj": "adjacent-infeasible fixture kind2",
    },
    "prospective": {
        "w63p1": "sphere c=(0.19,-0.27,0.15) r=0.58 voxel=0.044 n=60 kind0-dense",
        "w63p2": "sphere c=(-0.29,0.21,-0.31) r=0.66 voxel=0.030 n=84 kind0-dense",
        "w63pdense": "sphere c=(0.13,0.17,-0.19) r=0.63 voxel=0.013 n=164 kind0-dense",
        "w63psparse": "sphere c=(-0.17,-0.23,0.29) r=0.64 voxel=0.010 n=188 kind3-sparse-band",
        "w63ppert": "perturbed c=(-0.05,0.07,-0.09) r=0.60 voxel=0.020 n=116 kind1",
        "w63padj": "adjacent-infeasible fixture kind2",
    },
}

GATES_SUMMARY = [
    "binaries present + marker separation (cand=w63-compact-orient+w62-streaming+w61, base=w62-streaming+w61 only)",
    "w63_tests 143/143 (demand formulas, baseline parity incl. diag bits, failures, permutations, in-place atomicity)",
    "direct probe buffered-vs-stream byte+stats parity on every generated field, stream SHA/FNV tokens",
    "direct probe orient parity baseline-vs-compact (unscrambled+scrambled): PLY bytes, full diag text, real flips, compact peak <= baseline",
    "final PLY byte parity base-vs-cand per field/rep; extract stats parity on controls",
    "512MiB rep fields: median whole peak <=1.05x baseline, median worker wall <=1.25x, launcher poll peak <=1.25x+4MiB",
    "512MiB rep fields: candidate orient lower bound equals proven compact formula; orient stage-peak median <= baseline",
    "PRIMARY ENDPOINT 64MiB (67108864 B unchanged) sparse: candidate publishes byte-identical to generous, peak under cap; baseline refuses W59_FAIL_MEMORY_CAP_ORIENT; failed attempt preserved",
    "retained ordinary/thin-gap: allowlist hashes, worker parity, W54 reference finals, natural flip counts 64/104",
    "fault-inject arm exit 11 W59_FAIL_HARDWARE_FAULT; publish-inject preserves staged evidence",
    "hash-mismatch direct refusal W59_FAIL_INPUT_HASH with no output",
    "malformed truncated/trailing launcher refusals W59_FAIL_PHASE_EXCEPTION, unpublished",
    "sentinel destination preserved (DESTINATION_EXISTS, bytes intact)",
    "concurrent write/read-write/rename denied during held load; then publishes with parity",
    "zero Job members (affirmative zero, singleton PID) on every launch; zero unexpected SEH",
    "independent audits clean on dense+sparse+thin-gap candidate finals",
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"D:\ARCMesh\W63-prospective-20261212")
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
    for _name, rel in RETAINED_FIELDS.items():
        p = pathlib.Path(rel)
        if not p.is_file():
            missing.append(rel)
        else:
            hashes[p.as_posix()] = sha256(p)
    if missing:
        print(f"missing files: {missing}")
        return 3
    doc = {
        "schema": "w63_preregistration_v1",
        "config": CONFIG,
        "specs": SPECS,
        "gates": GATES_SUMMARY,
        "hashes": hashes,
    }
    prereg.write_text(json.dumps(doc, indent=1) + "\n")
    md = [
        "# W63 preregistration (frozen before the prospective run)",
        "",
        "Single prospective suite: `python tools/w63_evaluate.py` (no --dev).",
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
