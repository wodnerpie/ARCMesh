#!/usr/bin/env python3
"""Inert Blender/GLB validation fixture for the next-capture rehearsal."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fixture_common as common  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--background", action="store_true")
    parser.add_argument("--factory-startup", action="store_true")
    parser.add_argument("--python")
    parser.add_argument("--glb", type=Path, required=True)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--expect")
    parser.add_argument("--samples")
    parser.add_argument("--resolution")
    raw = list(sys.argv[1:] if argv is None else argv)
    if "--" in raw:
        index = raw.index("--")
        raw = raw[:index] + raw[index + 1:]
    args = parser.parse_args(raw)
    mesh = args.json.parent / "mesh.ply"
    vertices, triangles = common.mesh_counts(mesh)
    common.write_json(args.json, {
        "checks": {"imported": True, "triangle_mesh": True,
                   "uv_present": True, "uv_in_unit_square": True,
                   "has_material": True, "has_base_color_texture": True,
                   "texture_srgb": True},
        "passed": True,
        "vertices": vertices,
        "triangles": triangles,
        "materials": ["inert"],
        "images": ["inert"],
    })
    return 0


if __name__ == "__main__":
    sys.exit(main())
