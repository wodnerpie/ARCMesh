#!/usr/bin/env python3
"""W95 freeze: hash code + preregistration + build outputs BEFORE the
single prospective run. Writes <root>/FREEZE.json (strict JSON, exclusive).
Refuses overwrite and aborts (writing nothing) if any frozen input is
missing. Evaluation only; nothing is deleted.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from w88_verdict import sha256_file, write_strict_json_exclusive  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
BASELINE_SURFACE_EXPORT = Path(
    "D:/ARCMesh/W95-20261213-010238/preserved/src/app/surface_export.cpp")

CODE_FILES = [
    "tools/w95_make_controls.py",
    "tools/w95_analyze.py",
    "tools/w95_evaluate.py",
    "tools/w95_freeze.py",
    "tools/w95_verify.py",
    "tools/w95_integration/CMakeLists.txt",
    "tools/w95_integration/w95_probe.cpp",
    "tools/w93_analyze.py",
    "tools/w93_make_controls.py",
    "tools/w92_analyze.py",
    "tools/w92_make_controls.py",
    "tools/w91_analyze.py",
    "tools/w91_make_controls.py",
    "tools/w91_blender_check.py",
    "tools/w88_verdict.py",
    "tools/w65_make_test_copies.py",
    "Docs/07_validation/w95_preregistration.md",
    "CMakeLists.txt",
    "src/app/reconstruct.cpp",
    "src/app/surface_export.cpp",
    "src/app/surface_export.h",
    "tests/app/surface_export_tests.cpp",
    "tests/geometry/glb_tests.cpp",
]

# Production TUs compiled into the probes (mirrors the integration lists).
GEOMETRY_TUS = [
    "camera", "se3", "synthetic", "sweep", "stereo_prior", "patchmatch",
    "fusion", "marching_cubes", "surface_refine", "surface_placement",
    "depth_consensus", "mesh_audit", "component_support", "mesh_orient",
    "ply", "analytic_field", "texture", "bvh", "atlas", "bake", "glb",
    "raster", "metrics",
]
IMAGE_TUS = ["color", "decode", "orientation", "pyramid", "tile_cache", "encode"]


def find_blender():
    roots = [Path("C:/Program Files/Blender Foundation")]
    found = []
    for root in roots:
        if root.is_dir():
            found += sorted(root.glob("*/blender.exe"))
    return found[-1] if found else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="prospective root")
    ap.add_argument("--build-dir", required=True, help="prospective probe build dir")
    ap.add_argument("--blender", default=None)
    args = ap.parse_args()
    root = Path(args.root)
    build = Path(args.build_dir)
    out = root / "FREEZE.json"
    if out.exists():
        print(f"ABORT freeze exists (immutable): {out}")
        return 2
    rel_files = list(CODE_FILES)
    rel_files += [f"src/geometry/{name}.cpp" for name in GEOMETRY_TUS]
    rel_files += [f"src/geometry/{name}.h" for name in GEOMETRY_TUS]
    rel_files += [f"src/image/{name}.cpp" for name in IMAGE_TUS]
    rel_files += [f"src/image/{name}.h" for name in IMAGE_TUS]
    paths = [REPO / rel for rel in rel_files]
    paths = [p for p in paths if p.suffix != ".h" or p.is_file()]
    paths.append(BASELINE_SURFACE_EXPORT)
    for exe_name in ("w95_probe_base.exe", "w95_probe_cand.exe",
                     "w95_surface_export_base.lib", "w95_surface_export_cand.lib"):
        for cand in (build / "Release" / exe_name, build / exe_name):
            if cand.is_file():
                paths.append(cand)
                break
    gen_log = build / "generated-tests.diff.log"
    if gen_log.is_file():
        paths.append(gen_log)
    blender = Path(args.blender) if args.blender else find_blender()
    if blender is None or not Path(blender).is_file():
        print("ABORT blender.exe not found")
        return 2
    paths.append(Path(blender))
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        print(f"ABORT missing frozen inputs (first 5): {missing[:5]} count={len(missing)}")
        return 2
    files = {}
    for p in paths:
        rp = Path(p).resolve()
        key = rp.as_posix()
        files[key] = {"sha256": sha256_file(rp), "bytes": rp.stat().st_size}
    freeze = {"schema": "w95_prospective_freeze_v1", "files": files,
              "count": len(files),
              "probeBaseExe": (build / "Release" / "w95_probe_base.exe").resolve().as_posix(),
              "probeCandExe": (build / "Release" / "w95_probe_cand.exe").resolve().as_posix(),
              "blenderExe": Path(blender).resolve().as_posix()}
    out.parent.mkdir(parents=True, exist_ok=True)
    sha = write_strict_json_exclusive(out, freeze)
    print(f"[w95_freeze] files={len(files)} freezeSha256={sha} out={out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
