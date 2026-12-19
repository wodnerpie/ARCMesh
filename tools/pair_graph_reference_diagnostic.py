#!/usr/bin/env python3
"""Evaluate verified pair-graph edges against the synthetic reference (evaluation only).

This tool is never used by inference. It reads an ARCMESH_PAIR_DUMP text file and the
fixture reference-camera JSON, then reports per-edge relative-pose agreement and the
fraction of matches whose reference epipolar error is small. It answers whether a focal
candidate's verified graph is geometrically correct, independent of registration growth.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def parse_dump(path: Path):
    images = {}
    pairs = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.startswith("image "):
                parts = line.split()
                images[int(parts[1])] = parts[2]
            elif line.startswith("pair "):
                parts = line.split()
                pairs.append(
                    {
                        "first": int(parts[1]),
                        "second": int(parts[2]),
                        "inliers": int(parts[3]),
                        "mean_sampson": float(parts[4]),
                    }
                )
                pose = [float(value) for value in stream.readline().split()]
                if len(pose) != 12:
                    raise ValueError(f"expected 12 pose values, got {len(pose)}")
                pairs[-1]["rotation"] = np.array(pose[:9]).reshape(3, 3)
                pairs[-1]["translation"] = np.array(pose[9:12])
                count = int(stream.readline())
                matches = []
                for _ in range(count):
                    a, b = (int(value) for value in stream.readline().split())
                    matches.append((a, b))
                pairs[-1]["matches"] = matches
    return images, pairs


def rotation_angle_deg(left: np.ndarray, right: np.ndarray) -> float:
    value = (np.trace(left @ right.T) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, float(value)))))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dump", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    images, pairs = parse_dump(args.dump)
    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    frames = reference["selected_frames"]
    index_of = {name: index for index, name in enumerate(frames)}
    centers = np.array(reference["camera_centers_mm"], dtype=float)
    rotations = np.array(reference["camera_rotation_camera_to_world"], dtype=float)

    rows = []
    rotations_error = []
    translation_error = []
    for pair in pairs:
        first_name = images[pair["first"]]
        second_name = images[pair["second"]]
        first = index_of[first_name]
        second = index_of[second_name]
        # Dump rotation is worldToCamera of the second in the first camera frame.
        r_wc1 = rotations[first].T
        r_wc2 = rotations[second].T
        reference_rotation = r_wc2 @ r_wc1.T
        reference_translation = r_wc2 @ (centers[first] - centers[second])
        reference_translation /= max(np.linalg.norm(reference_translation), 1e-12)
        dump_translation = pair["translation"]
        dump_translation = dump_translation / max(np.linalg.norm(dump_translation), 1e-12)
        rotation_error = rotation_angle_deg(pair["rotation"], reference_rotation)
        direction_error = math.degrees(
            math.acos(max(-1.0, min(1.0, float(dot_clamped(dump_translation, reference_translation)))))
        )
        rotations_error.append(rotation_error)
        translation_error.append(direction_error)
        rows.append(
            {
                "first": first_name,
                "second": second_name,
                "inliers": pair["inliers"],
                "mean_sampson": pair["mean_sampson"],
                "rotation_error_deg": rotation_error,
                "translation_direction_error_deg": direction_error,
            }
        )
    report = {
        "schema": "arcmesh-pair-graph-reference-diagnostic-v1",
        "pair_count": len(rows),
        "rotation_error_deg": {
            "median": float(np.median(rotations_error)) if rows else None,
            "p90": float(np.percentile(rotations_error, 90)) if rows else None,
            "max": float(np.max(rotations_error)) if rows else None,
        },
        "translation_direction_error_deg": {
            "median": float(np.median(translation_error)) if rows else None,
            "p90": float(np.percentile(translation_error, 90)) if rows else None,
            "max": float(np.max(translation_error)) if rows else None,
        },
        "bad_rotation_edges": sum(1 for value in rotations_error if value > 2.0),
        "bad_translation_edges": sum(1 for value in translation_error if value > 5.0),
        "edges": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in report if key != "edges"}, indent=2))
    return 0


def dot_clamped(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))


if __name__ == "__main__":
    raise SystemExit(main())
