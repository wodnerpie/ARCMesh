#!/usr/bin/env python3
"""Frozen W28 native dense probe for a positive control.

Runs the candidate dense stage once with ``--scale auto`` on an already camera-
qualified align tree, then scores the untouched mesh against the evaluation
truth and reports topology. No CPU arm, no retry, no threshold override, and no
evaluation file is read by the dense stage.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import trimesh

TOOLS = Path("E:/AI/ARCMesh/tools")
sys.path.insert(0, str(TOOLS))

import w28_supported_resolution_runner as runner  # noqa: E402

SCHEMA = "arcmesh-w28-native-dense-probe-v1"


def topology(mesh_path: Path) -> dict:
    mesh = trimesh.load_mesh(str(mesh_path), process=False, force="mesh")
    parts = sorted(mesh.split(only_watertight=False), key=lambda p: len(p.faces),
                   reverse=True)
    faces = max(1, sum(len(part.faces) for part in parts))
    edges = mesh.edges_sorted
    unique, counts = np.unique(edges[:, 0].astype(np.int64) * (1 << 32) +
                               edges[:, 1].astype(np.int64), return_counts=True)
    return {
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "components": len(parts),
        "largest_component_faces": int(len(parts[0].faces)) if parts else 0,
        "largest_component_face_fraction": float(len(parts[0].faces) / faces)
        if parts else 0.0,
        "watertight": bool(mesh.is_watertight),
        "boundary_edges": int((counts == 1).sum()),
        "non_manifold_edges": int((counts > 2).sum()),
        "euler_characteristic": int(mesh.euler_number),
        "components_le_8_faces": int(sum(1 for part in parts if len(part.faces) <= 8)),
        "area": float(mesh.area),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--align", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--tag", default="native")
    args = parser.parse_args()
    align = args.align.resolve()
    root_align = (args.root / "native" / "align").resolve()
    if align != root_align:
        raise SystemExit("the dense probe runs in the camera-qualified root; --align must be "
                         "<root>/native/align")
    if not (align / "points3D.txt").is_file():
        raise SystemExit(f"camera-qualified align tree is missing: {align}")
    dense_dir = args.root / "native" / "dense"
    if dense_dir.exists():
        raise SystemExit(f"dense output already exists: {dense_dir}")
    args.root.mkdir(parents=True, exist_ok=True)
    control = runner.load_control(args.control)
    if control["expected"] != "positive" or control["truth"] is None:
        raise SystemExit("the dense probe needs a positive control with a truth mesh")
    env = runner._environment()
    if runner._sha256(runner.NATIVE_CLI) != runner.CANDIDATE_BINARY_SHA256:
        raise SystemExit("candidate binary hash mismatch")
    dense = runner.native_dense(args.root, control, env)
    score = runner._score(args.root, control, args.align, Path(dense["mesh"]),
                          args.tag, env)
    topology_report = topology(Path(dense["mesh"]))
    voxel = json.loads((args.root / "native" / "dense" / "voxel.json").read_text())
    result = {
        "schema": SCHEMA,
        "control": {
            "path": str(control["path"]),
            "control_sha256": control["control_sha256"],
            "truth_sha256": runner._sha256(control["truth"]),
        },
        "align": str(args.align),
        "dense": dense,
        "score": score,
        "topology": topology_report,
        "voxel": voxel,
        "candidate_binary_sha256": runner.CANDIDATE_BINARY_SHA256,
    }
    (args.root / "dense-result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "f5": score["f5"], "precision": score["precision"],
        "recall": score["recall"], "accuracy_p90_mm": score["accuracy_p90_mm"],
        "topology": topology_report, "voxel": voxel,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
