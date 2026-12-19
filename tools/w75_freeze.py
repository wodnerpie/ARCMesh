#!/usr/bin/env python3
"""W75 freeze: bind every prospective input by SHA-256 before measurement.

Writes <root>/PREREGISTRATION.json (refuses to overwrite). The bound file set
is exactly the evaluator's required_files() set; the preserved pre-fix
raster.cpp hash is recorded separately. Run once, before any prospective
stage. Usage:
  python tools/w75_freeze.py --root D:/ARCMesh/W75-pixelcentre-20261212
"""
import argparse
import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

FILES = [
    "tools/w75_probe.cpp", "tools/w75_evaluate.py", "tools/w75_freeze.py",
    "CMakeLists.txt",
    "src/geometry/camera.h", "src/geometry/camera.cpp",
    "src/geometry/raster.h", "src/geometry/raster.cpp",
    "src/app/reconstruct.cpp",
    "tests/geometry/camera_tests.cpp", "tests/geometry/raster_tests.cpp",
    "tests/geometry/bake_tests.cpp", "tests/geometry/atlas_tests.cpp",
    "tests/geometry/glb_tests.cpp", "tests/colmap/model_tests.cpp",
    "tests/testkit/texture_scenes.h",
    "Docs/07_validation/w75_preregistration.md",
]

THRESHOLDS = {
    "uv_max": 0.003,
    "depth_max_rel": 1e-5,
    "world_mae_max": 1e-5,
    "smooth_regress_db_max": 0.05,
}
DENOMINATORS = {
    "prospective": {
        "p1_pixels": 80 * 52, "p2_half_pixels": 40 * 26, "p2_double_pixels": 160 * 104,
        "p3_pixels": 80 * 52, "edge_pixels_each": 72 * 56, "shared_pixels": 12 * 12,
        "occlusion_pixels": 56 * 40, "heldout_h0_pixels": 76 * 60, "heldout_h1_pixels": 84 * 52,
    },
    "dev": {
        "p1_pixels": 64 * 44, "p2_half_pixels": 32 * 22, "p2_double_pixels": 128 * 88,
        "p3_pixels": 64 * 44, "edge_pixels_each": 64 * 48, "shared_pixels": 9 * 9,
        "occlusion_pixels": 44 * 32, "heldout_h0_pixels": 64 * 48, "heldout_h1_pixels": 68 * 44,
    },
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--probe-config", default="prospective", choices=["prospective", "dev"])
    args = ap.parse_args()
    root = Path(args.root)
    out = root / "PREREGISTRATION.json"
    if out.exists():
        print(f"ABORT {out} already exists; freeze is single-shot")
        return 2
    hashes = {}
    for rel in FILES:
        path = REPO / rel
        if not path.is_file():
            print(f"ABORT bound file missing: {rel}")
            return 2
        hashes[Path(rel).as_posix()] = sha256_file(path)
    preserved = root / "preserved" / "src" / "geometry" / "raster.cpp"
    if not preserved.is_file():
        print(f"ABORT preserved raster missing: {preserved}")
        return 2
    doc = {
        "config": {
            "root": root.as_posix(),
            "probe_config": args.probe_config,
            "arms": {
                "base": "preserved pre-fix src/geometry/raster.cpp under <root>/preserved",
                "prod": "production src/geometry/raster.cpp (integer pixel centres)",
            },
            "compiler": "MSVC cl via VS2022 vcvars64, /nologo /std:c++20 /EHsc /O2 /MD /fp:precise",
            "thresholds": dict(THRESHOLDS),
            "denominators": DENOMINATORS[args.probe_config],
            "suites": ["camera", "raster", "bake", "atlas", "glb", "colmap"],
        },
        "hashes": hashes,
        "preservedRasterSha256": sha256_file(preserved),
    }
    root.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"w75_freeze: wrote {out} ({len(hashes)} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
