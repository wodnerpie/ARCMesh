#!/usr/bin/env python3
"""Inert CPU Preserve adopt fixture for the next-capture rehearsal."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fixture_common as common  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("reconstruct")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--images", type=Path)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--adopt-geometry", type=Path, required=True)
    parser.add_argument("--adopt-baseline", type=Path, required=True)
    parser.add_argument("--export-policy", default="preserve")
    parser.add_argument("--texels-per-unit")
    parser.add_argument("--atlas")
    parser.add_argument("--gutter")
    parser.add_argument("--budget-seconds")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    dense = args.adopt_geometry.resolve()
    preserve = args.run.resolve()
    preserve.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(dense / "mesh.ply", preserve / "mesh.ply")
    baseline_sha = common.sha256_file(dense / "baseline.json")
    manifest_sha = common.sha256_file(dense / "manifest.json")
    audit_sha = common.sha256_file(dense / "audit.json")
    mesh_sha = common.sha256_file(dense / "mesh.ply")
    baseline = json.loads((dense / "baseline.json").read_text(encoding="utf-8"))
    common.write_json(preserve / "geometry_source.json", {
        "kind": "arcmesh_geometry_source",
        "stage": "adopt-geometry",
        "source_run": str(dense),
        "baseline": str(dense / "baseline.json"),
        "baseline_sha256": baseline_sha,
        "source_manifest_sha256": manifest_sha,
        "mesh": {"artifact": "mesh.ply", "sha256": mesh_sha,
                 "bytes": (dense / "mesh.ply").stat().st_size,
                 "vertices": baseline["mesh"]["vertices"],
                 "triangles": baseline["mesh"]["triangles"]},
        "audit_sha256": audit_sha,
    })
    (preserve / "model.glb").write_bytes(b"glTF-inert")
    (preserve / "export.json").write_text('{"inert": true}\n', encoding="utf-8")
    (preserve / "atlas.json").write_text('{"inert": true}\n', encoding="utf-8")
    common.write_json(preserve / "audit.json", {
        "vertices": baseline["mesh"]["vertices"],
        "triangles": baseline["mesh"]["triangles"],
    })
    common.write_json(preserve / "manifest.json", {
        "run": {"ok": True},
        "stages": [
            {"name": "adopt-geometry", "status": "succeeded",
             "artifacts": [{"path": "mesh.ply"},
                           {"path": "geometry_source.json"}]},
            {"name": "atlas", "status": "succeeded",
             "artifacts": [{"path": "atlas.json"}]},
            {"name": "export", "status": "succeeded",
             "artifacts": [{"path": "model.glb"}]},
        ],
    })
    return 0


if __name__ == "__main__":
    sys.exit(main())
