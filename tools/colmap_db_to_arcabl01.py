#!/usr/bin/env python3
"""Convert a COLMAP 4.2 database into the ARCABL01 native evaluation fixture.

The fixture is the offline evaluation seam used by ``arcmesh_sfm_ablation``:
keypoints, L2-normalized-at-read SIFT descriptors and one match list per pair.
This converter is read-only on the COLMAP database and writes the fixture plus a
small JSON summary.  It is deliberately evaluation-only: production ``arcmesh
align`` never reads it.

The same COLMAP database therefore feeds both the CPU mapper and the native
incremental driver, which is the apples-to-apples correspondence population the
W21 attribution needs.  ``--matches raw`` injects the putative ratio-test
matches and lets the native verifier do its own two-view gate; ``--matches
verified`` injects COLMAP's two-view geometry inliers, isolating registration
from verification.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np

MAGIC = b"ARCABL01"
PAIR_ID_BASE = 2147483647


def _decode_pair_id(pair_id: int) -> tuple[int, int]:
    first = pair_id // PAIR_ID_BASE
    second = pair_id % PAIR_ID_BASE
    if first == 0 or second == 0:
        raise ValueError(f"invalid COLMAP pair id {pair_id}")
    return first, second


def _read_images(con: sqlite3.Connection) -> tuple[dict[int, dict[str, Any]], int, int]:
    cameras: dict[int, tuple[int, int]] = {}
    for camera_id, _model, width, height, _params, _prior in con.execute(
            "SELECT camera_id, model, width, height, params, prior_focal_length FROM cameras"):
        cameras[int(camera_id)] = (int(width), int(height))
    images: dict[int, dict[str, Any]] = {}
    for image_id, name, camera_id in con.execute(
            "SELECT image_id, name, camera_id FROM images ORDER BY image_id"):
        width, height = cameras[int(camera_id)]
        images[int(image_id)] = {"name": str(name), "width": width, "height": height}
    return images, 0, 0


def _read_keypoints(con: sqlite3.Connection) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for image_id, rows, cols, data in con.execute(
            "SELECT image_id, rows, cols, data FROM keypoints"):
        rows = int(rows)
        cols = int(cols)
        array = np.frombuffer(data, dtype=np.float32)
        if array.size != rows * cols or cols < 2:
            raise ValueError(f"keypoint shape mismatch for image {image_id}")
        out[int(image_id)] = (array.reshape(rows, cols)[:, :2].astype(np.float64).copy(),
                              array.reshape(rows, cols))
    return out


def _read_descriptors(con: sqlite3.Connection) -> dict[int, np.ndarray]:
    out: dict[int, np.ndarray] = {}
    for image_id, rows, cols, data in con.execute(
            "SELECT image_id, rows, cols, data FROM descriptors"):
        rows = int(rows)
        cols = int(cols)
        array = np.frombuffer(data, dtype=np.uint8)
        if array.size != rows * cols or cols != 128:
            raise ValueError(f"descriptor shape mismatch for image {image_id}")
        out[int(image_id)] = array.reshape(rows, cols).copy()
    return out


def _read_matches(con: sqlite3.Connection, mode: str) -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = []
    if mode == "raw":
        query = "SELECT pair_id, rows, cols, data FROM matches"
    elif mode == "verified":
        query = ("SELECT pair_id, rows, cols, data FROM two_view_geometries "
                 "WHERE rows > 0 AND data IS NOT NULL")
    else:
        raise ValueError(mode)
    for pair_id, rows, cols, data in con.execute(query):
        first, second = _decode_pair_id(int(pair_id))
        rows = int(rows)
        cols = int(cols)
        if rows == 0:
            continue
        array = np.frombuffer(data, dtype=np.uint32)
        if array.size != rows * cols or cols != 2:
            raise ValueError(f"match shape mismatch for pair {pair_id}")
        pairs.append({
            "first": first,
            "second": second,
            "matches": array.reshape(rows, 2).astype(np.uint32).copy(),
        })
    pairs.sort(key=lambda item: (item["first"], item["second"]))
    return pairs


def write_fixture(path: Path, images: dict[int, dict[str, Any]],
                  keypoints: dict[int, tuple[np.ndarray, np.ndarray]],
                  descriptors: dict[int, np.ndarray],
                  pairs: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        file.write(MAGIC)
        file.write(struct.pack("<I", len(images)))
        for image_id in sorted(images):
            info = images[image_id]
            xy, _raw = keypoints[image_id]
            desc = descriptors[image_id]
            if desc.shape[0] != xy.shape[0]:
                raise ValueError(f"descriptor/keypoint count mismatch for image {image_id}")
            file.write(struct.pack("<Q", image_id))
            name = info["name"].encode("utf-8")
            file.write(struct.pack("<I", len(name)))
            file.write(name)
            file.write(struct.pack("<II", info["width"], info["height"]))
            file.write(struct.pack("<I", xy.shape[0]))
            file.write(xy.astype("<f8").tobytes())
            file.write(np.ascontiguousarray(desc, dtype=np.uint8).tobytes())
        file.write(struct.pack("<I", len(pairs)))
        for pair in pairs:
            matches = pair["matches"]
            file.write(struct.pack("<II", pair["first"], pair["second"]))
            file.write(struct.pack("<I", matches.shape[0]))
            file.write(np.ascontiguousarray(matches, dtype="<u4").tobytes())
            file.write(b"\x00")


def summary(images: dict[int, dict[str, Any]],
            keypoints: dict[int, tuple[np.ndarray, np.ndarray]],
            descriptors: dict[int, np.ndarray],
            pairs: list[dict[str, Any]], mode: str, database: Path) -> dict[str, Any]:
    counts = np.array([matches["matches"].shape[0] for matches in pairs], dtype=np.int64)
    keypoint_counts = np.array([keypoints[image_id][0].shape[0] for image_id in images],
                               dtype=np.int64)

    def pair_stats(threshold: int) -> int:
        return int((counts >= threshold).sum())

    return {
        "schema": "arcmesh-colmap-arcabl01-summary-v1",
        "database": str(database),
        "mode": mode,
        "images": len(images),
        "camera": {"width": next(iter(images.values()))["width"],
                   "height": next(iter(images.values()))["height"]},
        "keypoints_total": int(keypoint_counts.sum()),
        "keypoints_median": float(np.median(keypoint_counts)),
        "keypoints_min": int(keypoint_counts.min()),
        "keypoints_max": int(keypoint_counts.max()),
        "descriptor_bytes": int(sum(descriptors[image_id].size for image_id in images)),
        "pairs": len(pairs),
        "matches_total": int(counts.sum()),
        "matches_median": float(np.median(counts)) if len(counts) else 0.0,
        "matches_max": int(counts.max()) if len(counts) else 0,
        "pairs_ge_10": pair_stats(10),
        "pairs_ge_16": pair_stats(16),
        "pairs_ge_24": pair_stats(24),
        "pairs_ge_50": pair_stats(50),
        "images_names": [images[image_id]["name"] for image_id in sorted(images)],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--matches", choices=("raw", "verified"), default="raw")
    args = parser.parse_args(argv)
    if not args.database.is_file():
        print(json.dumps({"decision": "refuse", "reason": "database missing"}))
        return 2
    con = sqlite3.connect(str(args.database))
    try:
        images, _, _ = _read_images(con)
        keypoints = _read_keypoints(con)
        descriptors = _read_descriptors(con)
        pairs = _read_matches(con, args.matches)
    finally:
        con.close()
    if set(images) != set(keypoints) or set(images) != set(descriptors):
        print(json.dumps({"decision": "refuse", "reason": "image/keypoint/descriptor id mismatch"}))
        return 2
    report = summary(images, keypoints, descriptors, pairs, args.matches, args.database)
    write_fixture(args.out, images, keypoints, descriptors, pairs)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                            encoding="utf-8")
    print(json.dumps({"decision": "complete", "fixture": str(args.out),
                      "summary": str(args.summary)}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
