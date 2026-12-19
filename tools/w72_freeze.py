"""W72 freeze (evaluation only).

Hashes the exact file set the evaluator re-derives independently, embeds
the frozen config (captures, held-out names, scale/atlas/gutter,
thresholds) and the geometry-only denominators summaries produced by
`w72_probe_cand denominators`, and writes <root>/PREREGISTRATION.json.
Refuses to overwrite an existing preregistration and writes nothing if a
required file is missing. The derivation below is duplicated in
tools/w72_evaluate.py by design (drift fails closed in preflight).

Usage:
  python tools/w72_freeze.py --root D:/ARCMesh/W72-prospective-20261212 \
      --build-dir <build>
  python tools/w72_freeze.py --dev --root D:/ARCMesh/W72-diag-20261212 \
      --build-dir <diag build>
"""

import argparse
import hashlib
import json
import os
import sys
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
SCALE = 1.0        # resolved --scale auto of the W29 dense runs (512px -> 1.0)
ATLAS_CAP = 2048   # production reconstruct default
GUTTER = 4         # production reconstruct default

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
    """Canonical key -> absolute Path. Duplicated in w72_evaluate.py."""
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--build-dir", required=True)
    ap.add_argument("--dev", action="store_true")
    args = ap.parse_args()
    mode = "dev" if args.dev else "prospective"
    root = Path(args.root)
    prereg_path = root / "PREREGISTRATION.json"
    if prereg_path.exists():
        print(f"freeze refused: preregistration exists: {prereg_path}")
        return 2
    captures = captures_config(mode, root)
    for cap in captures:
        cap["held_names"] = held_names_for(cap["frames"], cap["held_indices"])
        denom_path = root / "denominators" / f"{cap['capture']}.json"
        if not denom_path.is_file():
            print(f"freeze refused: missing denominators file {denom_path}")
            return 2
        denom = json.loads(denom_path.read_text(encoding="utf-8"))
        held = {h["name"]: h["covered_pixels"] for h in denom.get("held_out", [])}
        if sorted(held) != sorted(cap["held_names"]):
            print(f"freeze refused: denominators held names {sorted(held)} "
                  f"!= configured {sorted(cap['held_names'])} for {cap['capture']}")
            return 2
        cap["denominators"] = {
            "mesh_vertices": denom["mesh"]["vertices"],
            "mesh_triangles": denom["mesh"]["triangles"],
            "vertex_component_count": denom["vertex_components"]["count"],
            "component_face_counts_sorted_desc":
                denom["vertex_components"]["face_counts_sorted_desc"],
            "held_covered_pixels": held,
            "held_width_height": {
                h["name"]: [h["width"], h["height"]] for h in denom["held_out"]},
        }
    files = required_files(mode, root, args.build_dir)
    missing = [key for key, path in sorted(files.items()) if not path.is_file()]
    if missing:
        print("freeze refused: missing required files:")
        for key in missing:
            print(f"  {key} -> {files[key]}")
        return 2
    hashes = {key: sha256_file(path) for key, path in sorted(files.items())}
    config = {
        "mode": mode,
        "scale": SCALE,
        "atlas_cap": ATLAS_CAP,
        "gutter": GUTTER,
        "thresholds": THRESHOLDS,
        "w29_largest_fraction_gate": W29_LARGEST_FRACTION_GATE,
        "captures": captures,
        "blender_exe": find_blender().as_posix() if find_blender() else None,
        "probe_exe": (Path(args.build_dir) / "Release" / "w72_probe_cand.exe").as_posix(),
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
    prereg = {
        "schema": "w72-preregistration-v1",
        "config": config,
        "hashes": hashes,
        "hash_count": len(hashes),
    }
    root.mkdir(parents=True, exist_ok=True)
    with open(prereg_path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(prereg, fh, indent=1, sort_keys=True)
        fh.write("\n")
    digest = sha256_file(prereg_path)
    print(f"freeze ok: {len(hashes)} hashes, preregistration sha256={digest}")
    print(f"  -> {prereg_path.as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
