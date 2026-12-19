#!/usr/bin/env python3
"""Inert synthetic arm/evaluator used only by the benchmark workflow tests.

It writes text files, never reads an image, never touches a dataset and never
uses a GPU.  The "camera" reports can be made to fail in specific ways so the
workflow's gates can be exercised deterministically.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def align(args: argparse.Namespace) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    images_dir = Path(args.inference) / "images"
    images = sorted(item.name for item in images_dir.iterdir() if item.is_file())
    receipt = {
        "schema": "arcmesh-fake-align-v1",
        "arm": args.arm,
        "scenario": args.scenario,
        "images": images,
        "image_count": len(images),
        "config_sha256": sha256_file(Path(args.config)),
    }
    write_json(out / "receipt.json", receipt)
    (out / "align.txt").write_text(f"aligned {len(images)} synthetic frames\n", encoding="utf-8")
    return 0


def camera(args: argparse.Namespace) -> int:
    reference_path = Path(args.reference)
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    frames = reference["selected_frames"]
    align_dir = Path(args.align)
    if args.scenario == "explode":
        raise SystemExit("synthetic camera evaluator failure")
    receipt_path = align_dir / "receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt_images = receipt.get("images", [])
    count = len(receipt_images)
    names = hashlib.sha256(canonical_json(receipt_images).encode("utf-8")).hexdigest()
    registered = len(frames)
    reference_images = len(frames)
    focal_error = 0.0
    principal_error = 0.0
    center_rms = 1.0
    rotation_p90 = 0.5
    if args.scenario == "low-registration":
        registered = 5
    elif args.scenario == "bad-focal":
        focal_error = 25.0
    elif args.scenario == "bad-principal":
        principal_error = 120.0
    elif args.scenario == "high-center":
        center_rms = 22.229486
    elif args.scenario == "bad-rotation":
        rotation_p90 = 3.0
    elif args.scenario == "wrong-frame":
        count = len(receipt_images) - 1
        names = hashlib.sha256(canonical_json(receipt_images[:-1]).encode("utf-8")).hexdigest()
    elif args.scenario not in ("pass", "mutate-align"):
        raise SystemExit(f"unknown camera scenario {args.scenario!r}")
    report = {
        "schema": "arcmesh-camera-admission-report-v1",
        "arm": args.arm,
        "frame": {
            "image_count": count,
            "image_names_sha256": names,
            "reference_sha256": sha256_file(reference_path),
        },
        "registered_images": registered,
        "reference_images": reference_images,
        "focal_error_pct": focal_error,
        "principal_point_error_px": principal_error,
        "center_rms_mm": center_rms,
        "rotation_p90_deg": rotation_p90,
        "align_receipt_sha256": sha256_file(receipt_path),
        "align_image_count": receipt.get("image_count"),
    }
    write_json(Path(args.out), report)
    if args.scenario == "mutate-align":
        (align_dir / "post-camera-mutation.txt").write_text(
            "align output changed after the camera report\n", encoding="utf-8")
    return 0


def dense(args: argparse.Namespace) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "mesh.ply").write_text(
        "ply\nformat ascii 1.0\nelement vertex 4\nproperty float x\nproperty float y\n"
        "property float z\nelement face 2\nproperty list uchar int vertex_indices\n"
        "end_header\n0 0 0\n1 0 0\n0 1 0\n0 0 1\n3 0 1 2\n3 0 1 3\n",
        encoding="utf-8",
    )
    write_json(
        out / "dense-receipt.json",
        {"schema": "arcmesh-fake-dense-v1", "arm": args.arm, "scenario": args.scenario},
    )
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    with (run / "dense-calls.log").open("a", encoding="utf-8") as stream:
        stream.write(args.arm + "\n")
    return 0


def compare(args: argparse.Namespace) -> int:
    document = json.loads(Path(args.input).read_text(encoding="utf-8"))
    result = {
        "schema": "arcmesh-benchmark-comparison-v1",
        "reference_sha256": document["reference_sha256"],
        "arms": [
            {"name": arm["name"], "dense_artifact_sha256": arm["dense_artifact_sha256"]}
            for arm in document["arms"]
        ],
        "f5": 0.9,
        "note": "synthetic comparison; no mesh was measured",
    }
    if args.scenario == "gate-refuse":
        result["gate"] = {"decision": "refuse",
                          "reasons": ["native_recall_below_min"]}
    write_json(Path(args.out), result)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    align_parser = sub.add_parser("align")
    align_parser.add_argument("--inference", required=True)
    align_parser.add_argument("--config", required=True)
    align_parser.add_argument("--out", required=True)
    align_parser.add_argument("--arm", required=True)
    align_parser.add_argument("--scenario", default="pass")
    align_parser.set_defaults(handler=align)
    camera_parser = sub.add_parser("camera")
    camera_parser.add_argument("--align", required=True)
    camera_parser.add_argument("--reference", required=True)
    camera_parser.add_argument("--out", required=True)
    camera_parser.add_argument("--arm", required=True)
    camera_parser.add_argument("--scenario", default="pass")
    camera_parser.set_defaults(handler=camera)
    dense_parser = sub.add_parser("dense")
    dense_parser.add_argument("--align", required=True)
    dense_parser.add_argument("--out", required=True)
    dense_parser.add_argument("--arm", required=True)
    dense_parser.add_argument("--scenario", default="pass")
    dense_parser.add_argument("--run", required=True)
    dense_parser.set_defaults(handler=dense)
    compare_parser = sub.add_parser("compare")
    compare_parser.add_argument("--input", required=True)
    compare_parser.add_argument("--out", required=True)
    compare_parser.add_argument("--scenario", default="pass")
    compare_parser.set_defaults(handler=compare)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
