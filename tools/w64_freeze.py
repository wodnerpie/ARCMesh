#!/usr/bin/env python3
"""W64 freeze (evaluation only): hash every source/binary that the
single prospective suite will use and write PREREGISTRATION.json/.md
into the prospective root. Refuses to overwrite an existing prereg.
Run AFTER building the prospective binaries and BEFORE the one
prospective evaluator run. No tuning afterwards.
"""
import argparse
import hashlib
import json
import pathlib

REPO = pathlib.Path(r"E:\AI\ARCMesh")

REPO_FILES = [
    "tools/w64_mesh_audit.cpp",
    "tools/w64_probe.cpp",
    "tools/w64_tests.cpp",
    "tools/w64_evaluate.py",
    "tools/w64_freeze.py",
    "tools/w64_build_probe.bat",
    "tools/w64_build_tests.bat",
    "tools/w64_build_base_worker.bat",
    "tools/w64_build_cand_worker.bat",
    "tools/w64_build_launcher.bat",
    "tools/w63_runner.cpp",
    "tools/w63_bounded.hpp",
    "tools/w63_orient.hpp",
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
    "build-probe/w64_probe.exe",
    "build-tests/w64_tests.exe",
    "build-launcher/w60_runner.exe",
    "build-baseworker/w64_worker_base.exe",
    "build-candworker/w64_worker_cand.exe",
]

CONFIG = {
    "runtimeFactor": 1.25,
    "peakFactor": 1.05,
    "auditPeakTargetRatio": 0.70,
    "generousCapBytes": 536870912,
    "endpoint64MiBSparseBytes": 67108864,
    "testsChecks": 74,
    "reps": 3,
    "probeReps": 3,
    "repOrder": ["base", "cand", "cand", "base", "base", "cand"],
    "minWeight": "1.1",
}

SPECS = {
    "dev": {
        "w64d1": "sphere c=(-0.23,0.11,0.17) r=0.59 voxel=0.040 n=60 kind0",
        "w64d2": "sphere c=(0.21,-0.19,0.09) r=0.63 voxel=0.028 n=88 kind0",
        "w64ddense": "sphere c=(-0.13,0.17,-0.21) r=0.61 voxel=0.012 n=172 kind0",
        "w64dsparse": "sphere c=(0.19,-0.13,0.15) r=0.64 voxel=0.0105 n=192 kind3-sparse-band",
        "w64dpert": "perturbed c=(0.05,-0.03,0.11) r=0.57 voxel=0.020 n=116 kind1",
        "probe_meshes": "w64dico6 w64dico7 w64dtorus(288x144) w64duv(180x360) w64dsheet(320x320)",
    },
    "prospective": {
        "w64p1": "sphere c=(0.17,-0.23,0.11) r=0.57 voxel=0.042 n=64 kind0",
        "w64p2": "sphere c=(-0.25,0.19,-0.17) r=0.65 voxel=0.029 n=84 kind0",
        "w64pdense": "sphere c=(0.11,0.15,-0.17) r=0.62 voxel=0.0125 n=168 kind0",
        "w64psparse": "sphere c=(-0.15,-0.21,0.23) r=0.64 voxel=0.010 n=192 kind3-sparse-band",
        "w64ppert": "perturbed c=(-0.03,0.05,-0.07) r=0.59 voxel=0.019 n=120 kind1",
        "probe_meshes": "w64pico6(transform+perturb) w64pico7(axis-swap scale) w64ptorus(320x192) w64puv(240x480) w64psheet(352x352)",
    },
}

GATES_SUMMARY = [
    "binaries present; both workers carry W63/W62 markers; worker binaries differ by hash (audit TU)",
    "w64_tests 74/74 differential (all MeshAudit fields bit-for-bit, boundary list exact) incl. shuffled/permuted, nonmanifold, malformed/repeated, empty, high-degree, duplicate, pinch, open, cavity, disconnected, Mobius, nonfinite",
    "probe large meshes: audit-only live peak candidate <=0.70x baseline (median of 3 counting-allocator reps); field parity all reps (doubles by bits, boundary hash)",
    "probe large meshes: candidate median audit time <=1.25x baseline; separate single-arm whole-process peaks candidate <=1.05x baseline",
    "worker final PLY byte parity base-vs-cand per field/rep; before/after audit triplets identical; extract stats parity on controls",
    "512MiB rep fields: median whole peak <=1.05x baseline, median worker wall <=1.25x, extract stage-peak median candidate <=1.05x baseline (2ms current-private sampler)",
    "endpoint 64MiB (67108864 B unchanged) sparse: candidate publishes byte-identical to generous under cap; baseline publishes byte-identical too (W63 stack)",
    "fault-inject arm exit 11 W59_FAIL_HARDWARE_FAULT with failed evidence preserved; publish-inject preserves staged evidence",
    "hash-mismatch direct refusal W59_FAIL_INPUT_HASH with no output",
    "malformed truncated/trailing launcher refusals W59_FAIL_PHASE_EXCEPTION, unpublished, failed evidence preserved",
    "sentinel destination preserved (DESTINATION_EXISTS, bytes intact)",
    "zero Job members (affirmative zero, singleton PID) on every launch; zero unexpected SEH",
    "independent audits clean on dense+sparse candidate finals; no leftover processes",
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"D:\ARCMesh\W64-prospective-20261212")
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
        "schema": "w64_preregistration_v1",
        "config": CONFIG,
        "specs": SPECS,
        "gates": GATES_SUMMARY,
        "hashes": hashes,
    }
    prereg.write_text(json.dumps(doc, indent=1) + "\n")
    md = [
        "# W64 preregistration (frozen before the prospective run)",
        "",
        "Single prospective suite: `python tools/w64_evaluate.py` (no --dev).",
        "No retuning, no rerun into the same results directory, no W63 rerun.",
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
