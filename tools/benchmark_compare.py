#!/usr/bin/env python3
"""Evaluation-only independent truth gate for the two-arm benchmark workflow.

For each arm this adapter scores the arm's dense mesh against the frozen truth
mesh with the camera-only fit into the reference (truth-frame) cameras.  The
truth mesh and reference cameras are evaluation inputs and are never written
into a solver directory.  The adapter then applies the frozen W5 gates:

* native F@5 >= reference F@5
* native recall@5 >= 0.95
* native accuracy p90 <= 10 mm
* both arms must score; a missing reference is not a native win.

Mesh-to-mesh agreement (the optional comparator diagnostic) is not read by the
gate and is only included when explicitly requested with ``--agreement``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import surface_score

SCHEMA = "arcmesh-benchmark-comparison-v1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def score_arm(name: str, mesh: Path, model: Path, truth: Path, reference: Path,
              args: argparse.Namespace) -> dict:
    try:
        score = surface_score.score_pair(
            mesh, truth, model, reference, args.tau_mm,
            args.accuracy_samples, args.completeness_samples, args.cap_mm, args.seed)
        return {"name": name, "status": "scored", "surface_score": score}
    except surface_score.ScoreError as exc:
        return {"name": name, "status": "failed", "code": exc.code,
                "reason": exc.reason, "details": exc.details}


def agreement_document(args: argparse.Namespace, reference_path: Path) -> dict:
    try:
        from compare_object_meshes import compare
        return {"status": "ok", "document": compare(
            args.manifest, args.native_model, args.reference_model,
            [args.native_mesh], args.reference_mesh, args.samples)}
    except Exception as exc:  # noqa: BLE001 - diagnostic must never break the gate
        return {"status": "failed", "reason": str(exc)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--native-model", type=Path, required=True)
    parser.add_argument("--reference-model", type=Path, required=True)
    parser.add_argument("--native-mesh", type=Path, required=True)
    parser.add_argument("--reference-mesh", type=Path, required=True)
    parser.add_argument("--truth-mesh", type=Path, required=True)
    parser.add_argument("--reference-cameras", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tau-mm", type=float, default=surface_score.FROZEN_GATES["tau_mm"])
    parser.add_argument("--cap-mm", type=float, default=60.0)
    parser.add_argument("--accuracy-samples", type=int, default=4000)
    parser.add_argument("--completeness-samples", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--agreement", action="store_true",
                        help="also run the optional mesh-agreement diagnostic")
    parser.add_argument("--samples", type=int, default=10000)
    args = parser.parse_args(argv)
    for path in (args.native_mesh, args.reference_mesh, args.truth_mesh,
                 args.reference_cameras, args.manifest):
        if not path.is_file():
            parser.error(f"missing input: {path}")
    if args.out.exists():
        parser.error(f"refusing to overwrite comparison output: {args.out}")
    reference = json.loads(args.reference_cameras.read_text(encoding="utf-8-sig"))
    frames = reference.get("selected_frames") or []
    arms = [
        score_arm("native", args.native_mesh, args.native_model, args.truth_mesh,
                  args.reference_cameras, args),
        score_arm("cpu", args.reference_mesh, args.reference_model, args.truth_mesh,
                  args.reference_cameras, args),
    ]
    by_name = {arm["name"]: arm for arm in arms}
    native = by_name["native"]["surface_score"] if by_name["native"]["status"] == "scored" else None
    reference_score = by_name["cpu"]["surface_score"] if by_name["cpu"]["status"] == "scored" else None
    gate = surface_score.gate(native, reference_score, {"tau_mm": args.tau_mm})
    document = {
        "schema": SCHEMA,
        "decision": gate["decision"],
        "reference_sha256": sha256_file(args.reference_cameras),
        "reference_image_count": len(frames),
        "truth_mesh": str(args.truth_mesh.resolve()),
        "truth_mesh_sha256": sha256_file(args.truth_mesh),
        "arms": arms,
        "gate": gate,
        "role": "independent_physical_truth_gate",
        "note": "camera-only Sim(3) per arm into the independent truth frame; no mesh fit, "
                "no per-arm cropping, no truth agreement substitution",
    }
    if args.agreement:
        document["agreement"] = agreement_document(args, args.reference_cameras)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n"
    args.out.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
