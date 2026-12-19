#!/usr/bin/env python3
"""W102 freeze writer (evaluation only).

Writes FREEZE.json (exclusive, strict) binding: every w102 code file
plus the by-reference W101 overlay, W101 evaluator, production
bake.cpp and the by-reference W88/W99/W100/W101 helpers (SHA-256 by
repo-relative path), both permitted PLYs, all four built probe
executables, the exact frozen main commands (via
w102_evaluate.build_main_commands, the single source) and their
instrument paths, and the fixed constants. Nothing is deleted; the
freeze root must be fresh.
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))

from w88_verdict import sha256_file  # noqa: E402  (by reference, unedited)
import w102_evaluate as ev  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evidence-root", required=True,
                    help="prospective root holding FREEZE.json")
    ap.add_argument("--probe-base", required=True)
    ap.add_argument("--probe-overlay", required=True)
    ap.add_argument("--probe-base-instr", required=True)
    ap.add_argument("--probe-overlay-instr", required=True)
    ap.add_argument("--results-dir", required=True)
    args = ap.parse_args()

    root = Path(args.evidence_root)
    root.mkdir(parents=True, exist_ok=True)
    out = root / "FREEZE.json"
    if out.exists():
        raise SystemExit(f"freeze already exists: {out}")

    files = {}
    for path in ev.CODE_FILES:
        rel = path.relative_to(REPO).as_posix()
        if not path.is_file():
            raise SystemExit(f"missing code file: {rel}")
        files[rel] = sha256_file(path)

    pl_files = {}
    for name, (path, sha) in ev.EXPECTED_PLYS.items():
        p = Path(path)
        if not p.is_file():
            raise SystemExit(f"missing ply {name}: {path}")
        actual = sha256_file(p)
        if actual != sha:
            raise SystemExit(f"ply hash mismatch {name}: {actual} != {sha}")
        pl_files[name] = [path, actual]

    exes = {}
    exe_args = {"base": args.probe_base, "overlay": args.probe_overlay,
                "base_instr": args.probe_base_instr,
                "overlay_instr": args.probe_overlay_instr}
    for variant, exe in exe_args.items():
        p = Path(exe)
        if not p.is_file():
            raise SystemExit(f"missing probe exe {variant}: {exe}")
        exes[variant] = sha256_file(p)

    planned = ev.build_main_commands(args.probe_base, args.probe_overlay,
                                     args.probe_base_instr, args.probe_overlay_instr,
                                     Path(args.results_dir))
    freeze = {
        "version": 1,
        "resultsDir": str(Path(args.results_dir)),
        "files": files,
        "plys": pl_files,
        "executables": exes,
        "commands": [p["command"] for p in planned],
        "instrumentPaths": [p["instrument_path"] for p in planned],
        "constants": {
            "azimuthPhaseDeg": ev.AZIMUTH_PHASE_DEG,
            "elevationDeg": ev.ELEVATION_DEG,
            "viewsPerRig": 24,
            "imageSize": ev.IMAGE_SIZE,
            "coverageFraction": ev.COVERAGE_FRACTION,
            "distanceFactor": ev.DISTANCE_FACTOR,
            "atlasCap": ev.ATLAS_CAP,
            "gutter": ev.GUTTER,
            "targetCoveredTexels": ev.TARGET_COVERED_TEXELS,
            "mainBruteStride": ev.MAIN_BRUTE_STRIDE,
            "stageSequence": ev.STAGE_SEQUENCE,
        },
    }
    text = json.dumps(freeze, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with open(out, "xb") as fh:
        fh.write(text.encode("utf-8"))
    print(f"freeze written {out} files={len(files)} commands={len(planned)}")


if __name__ == "__main__":
    sys.exit(main())
