#!/usr/bin/env python3
"""Inert CPU stage fixture: writes a deterministic COLMAP text model or mesh."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fixture_common as common  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("cpu_align", "cpu_dense"), required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--align", type=Path, required=True)
    parser.add_argument("--dense", type=Path, required=True)
    parser.add_argument("--params", type=Path, required=True)
    parser.add_argument("--fault", default="none")
    args = parser.parse_args(argv)
    params = common.load_params(args.params)
    common.mark(args.stage, params)
    if args.stage == "cpu_align":
        if args.fault == "cpu_align_exit_7":
            return 7
        count = len(params["frames"]) - 1 if args.fault == "cpu_camera_23" \
            else len(params["frames"])
        common.write_model(args.align / "colmap" / "sparse-txt-1", count, params)
        return 0
    common.write_mesh(args.dense / "mesh.ply", params)
    return 0


if __name__ == "__main__":
    sys.exit(main())
