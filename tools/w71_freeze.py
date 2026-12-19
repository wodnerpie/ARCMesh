#!/usr/bin/env python3
"""W71 freeze: hash every source/header/build file the W71 suite
binds, plus the exact config the evaluator checks, into
<root>/PREREGISTRATION.json. Run AFTER the W71 build, BEFORE the
frozen (dev or prospective) evaluator run.

Single canonical key per file (the W66/W70 rule): repo-relative POSIX
for in-repo files, absolute POSIX otherwise. The required set is
derived here from explicit lists, header globs, build-output
discovery and local Blender discovery -- never from an incoming
manifest. Missing files or key collisions abort the freeze (exit 1)
writing NOTHING. tools/w71_evaluate.py independently re-derives the
identical set (duplicated lists by design) and fails closed before
launching any subprocess on any mismatch. This freeze refuses to
overwrite an existing preregistration.
"""
import argparse
import hashlib
import json
import os
import pathlib

REPO = pathlib.Path(__file__).resolve().parent.parent

EXPLICIT_SOURCES = [
    # W71-owned files.
    "tools/w71_integration/CMakeLists.txt",
    "tools/w71_integration/README.md",
    "tools/w71_integration/w71_probe.cpp",
    "tools/w71_freeze.py",
    "tools/w71_evaluate.py",
    "tools/w71_oracle.py",
    "tools/w71_blender_check.py",
    # Reused W70 independent parser (low-level decoding only).
    "tools/w70_glb_strict.py",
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
    # Production geometry/image TUs compiled into the W65 candidate
    # library the W71 probe links.
    "src/geometry/camera.cpp", "src/geometry/se3.cpp", "src/geometry/synthetic.cpp",
    "src/geometry/sweep.cpp", "src/geometry/stereo_prior.cpp", "src/geometry/patchmatch.cpp",
    "src/geometry/fusion.cpp", "src/geometry/surface_refine.cpp",
    "src/geometry/surface_placement.cpp", "src/geometry/depth_consensus.cpp",
    "src/geometry/component_support.cpp", "src/geometry/mesh_orient.cpp",
    "src/geometry/ply.cpp", "src/geometry/analytic_field.cpp", "src/geometry/texture.cpp",
    "src/geometry/bvh.cpp", "src/geometry/atlas.cpp", "src/geometry/bake.cpp",
    "src/geometry/glb.cpp", "src/geometry/raster.cpp", "src/geometry/metrics.cpp",
    "src/geometry/marching_cubes.h",
    "src/image/color.cpp", "src/image/decode.cpp", "src/image/orientation.cpp",
    "src/image/pyramid.cpp", "src/image/tile_cache.cpp", "src/image/encode.cpp",
    # The ACTUAL CPU-only application export TU linked into
    # w71_probe_cand (src/app/surface_export.cpp; no GPU references,
    # no shim, no stubs -- see CMakeLists.txt). surface_stage.* are
    # hashed too so the split state itself is frozen.
    "CMakeLists.txt",
    "src/app/surface_export.h", "src/app/surface_export.cpp",
    "src/app/surface_stage.h", "src/app/surface_stage.cpp",
    "src/app/dense_common.h",
]

HEADER_GLOBS = [
    ("src/geometry", False),
    ("src/image", False),
    ("src/app", False),
    ("tools/w61_lowmem/overlay", True),
    ("tools/w53_conflict_local/overlay", True),
]

W71_BINARIES = [
    "w71_probe_cand.exe", "w71_surface_export.lib",
    "w65_geom_cand.lib", "w65_image.lib",
]

WORKSTREAM = "W71 isolated CPU verification of actual application watertight GLB export (exportGlbChecked watertight policy paired against preserve)"


def find_blender():
    """Newest locally installed Blender under the standard Program Files
    location, or None. Duplicated in w71_evaluate.py by design."""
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
        "devSpec": "w71d1",
        "prospectiveSpec": "w71p1",
        "specs": {
            "w71d1": {
                "subdiv": 3,
                "closedCentre": [-0.42, 0.31, 0.18], "closedRadius": 0.54,
                "holeCentre": [0.38, -0.24, -0.30], "holeRadius": 0.62,
                "holeDirRaw": [0.45, 0.78, 0.44],
                "sepACentre": [-0.85, 0.42, -0.36], "sepARadius": 0.46,
                "sepHoleDirRaw": [-0.30, 0.88, 0.37],
                "sepBCentre": [0.78, -0.48, 0.44], "sepBRadius": 0.34,
                "largeCentre": [0.10, 0.52, -0.55], "largeRadius": 0.58,
                "largeDirRaw": [0.20, 0.35, 1.00],
                "nonmanCentre": [-0.15, -0.62, 0.48], "nonmanRadius": 0.52,
                "finDirRaw": [0.55, 0.45, 0.70],
                "interACentre": [-0.38, 0.10, 0.22], "interARadius": 0.55,
                "interBCentre": [0.42, -0.18, -0.14], "interBRadius": 0.48,
                "flipStride": 173, "flipOffset": 41,
            },
            "w71p1": {
                "subdiv": 3,
                "closedCentre": [0.47, -0.36, -0.14], "closedRadius": 0.50,
                "holeCentre": [-0.34, 0.28, 0.41], "holeRadius": 0.57,
                "holeDirRaw": [-0.62, 0.41, 0.67],
                "sepACentre": [0.82, 0.38, 0.30], "sepARadius": 0.43,
                "sepHoleDirRaw": [0.52, -0.74, 0.44],
                "sepBCentre": [-0.76, -0.44, -0.40], "sepBRadius": 0.37,
                "largeCentre": [-0.08, -0.48, 0.52], "largeRadius": 0.53,
                "largeDirRaw": [-0.31, 0.18, 1.00],
                "nonmanCentre": [0.18, 0.60, -0.44], "nonmanRadius": 0.48,
                "finDirRaw": [-0.48, 0.62, 0.61],
                "interACentre": [0.36, -0.12, -0.20], "interARadius": 0.51,
                "interBCentre": [-0.44, 0.20, 0.16], "interBRadius": 0.45,
                "flipStride": 149, "flipOffset": 97,
            },
        },
        "cases": [
            {"name": "closed", "expectedWatertightOk": True,
             "expectInferredPositive": False, "expectedComponents": 1,
             "refusalNeedle": ""},
            {"name": "hole_small", "expectedWatertightOk": True,
             "expectInferredPositive": True, "expectedComponents": 1,
             "refusalNeedle": ""},
            {"name": "separated", "expectedWatertightOk": True,
             "expectInferredPositive": True, "expectedComponents": 2,
             "refusalNeedle": ""},
            {"name": "large_hole_refuse", "expectedWatertightOk": False,
             "expectInferredPositive": False, "expectedComponents": 1,
             "refusalNeedle": "inferred fill area"},
            {"name": "nonmanifold_refuse", "expectedWatertightOk": False,
             "expectInferredPositive": False, "expectedComponents": 1,
             "refusalNeedle": "not a valid orientable surface"},
            {"name": "intersecting_refuse", "expectedWatertightOk": False,
             "expectInferredPositive": False, "expectedComponents": 2,
             "refusalNeedle": "observed face pairs are invalid"},
        ],
        "atlas": {"targetSize": 512, "gutter": 4, "texelsPerUnit": 150.0,
                  "maxChartAngleDegrees": 54.0},
        "texturePattern": {
            "id": "w71-uv-smooth-v1",
            "formula": "r=0.24+0.46u+0.13sin(2pi(1.25u+0.65v)+phaseR);"
                       "g=0.22+0.42v+0.12cos(2pi(0.85u-1.45v)+phaseG);"
                       "b=0.80-0.40uv+0.11sin(2pi(1.90v-0.35u)+phaseB);"
                       "clamp[0.03,0.97]",
            "phases": {"w71d1": [0.7, 2.1, 4.0], "w71p1": [2.9, 0.4, 1.3]},
        },
        "textureSourceIds": ["7101", "7102"],
        "thresholds": {
            "textureMaxError": 0.03,
            "areaRelTol": 0.0001,
            "maxNormalError": 0.001,
            "blenderNormalMismatchFractionMax": 0.005,
            "blenderExtentTol": 0.001,
            "blenderVolumeRelTol": 0.02,
        },
        "w29LargestFractionGate": 0.99,
        "blenderExe": blender.as_posix() if blender is not None else None,
        "preflightVersion": "w71-failclosed-1",
        "canonicalPathRule": "single canonical POSIX key per file: repo-relative "
                             "for in-repo files, absolute otherwise",
        "commands": [
            "cmake -S tools/w71_integration -B <W71_BUILD> -G \"Visual Studio 17 2022\" -A x64",
            "cmake --build <W71_BUILD> --config Release --parallel --target w71_probe_cand",
            "python tools/w71_freeze.py --root <root> --build-dir <W71_BUILD>",
            "python tools/w71_evaluate.py --root <root> --build-dir <W71_BUILD>",
        ],
        "note": "Single prospective run after this freeze; no retuning/retries. "
                "Exports are the ACTUAL arcmesh::app::surface::exportGlbChecked "
                "linked from the CPU-only production module "
                "src/app/surface_export.cpp (no mirrored body, no shim, "
                "no stubs, no surface_stage.cpp link), paired preserve vs "
                "watertight on identical synthetic caller inputs. W29 "
                "largest-fraction gate reported separately, intact and "
                "unchanged (the separated fixture sits below 0.99 by "
                "design). No production promotion, no release claim.",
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
        "probe_cand": find_in_build(build, "w71_probe_cand.exe"),
        "surface_lib": find_in_build(build, "w71_surface_export.lib"),
        "geom_lib": find_in_build(build, "w65_geom_cand.lib"),
        "image_lib": find_in_build(build, "w65_image.lib"),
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
    for name in W71_BINARIES:
        add(find_in_build(layout["build"], name))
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
    ap.add_argument("--build-dir", required=True, help="CMake binary dir of the W71 build")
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
