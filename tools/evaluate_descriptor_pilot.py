"""Compare the fixed T031 development batches with CPU SIFT and COLMAP mapping.

This offline validation tool uses Python's standard library only. It never
updates the input database and does not train or run the encoder.
"""

import argparse
import csv
import json
import math
import sqlite3
import subprocess
from collections import defaultdict
from contextlib import closing
from pathlib import Path


def batches(path):
    groups = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            groups[row["phase"], int(row["batch"])].append(row)
    for group in groups.values():
        group.sort(key=lambda row: int(row["row"]))
        if [int(row["row"]) for row in group] != list(range(16)):
            raise ValueError("Each evaluation batch must contain rows 0 to 15.")
    untrained = {number: group for (phase, number), group in groups.items() if phase == "untrained"}
    trained = {number: group for (phase, number), group in groups.items() if phase == "trained"}
    if not untrained or untrained.keys() != trained.keys():
        raise ValueError("Both phases must contain the same development batches.")
    for number, group in untrained.items():
        if keys(group) != keys(trained[number]):
            raise ValueError("Evaluation keypoints changed between phases.")
    return untrained, trained


def keys(group):
    return [tuple(int(row[f"{side}_{field}"]) for side in ("first", "second")
                  for field in ("image", "keypoint")) for row in group]


def match_groups(groups, descriptor, similarity):
    matches = defaultdict(set)
    correct = 0
    queries = 0
    for group in groups.values():
        points = keys(group)
        first_id, _, second_id, _ = points[0]
        if not all(a == first_id and b == second_id for a, _, b, _ in points):
            raise ValueError("Batch mixes different image pairs.")
        left = [descriptor(row, "first") for row in group]
        right = [descriptor(row, "second") for row in group]
        scores = [[similarity(a, b) for b in right] for a in left]

        def unique_top(row):
            top = max(row)
            return row.index(top) if row.count(top) == 1 else None

        forward = [unique_top(row) for row in scores]
        reverse = [unique_top(list(column)) for column in zip(*scores)]
        correct += sum(i == result for direction in (forward, reverse)
                       for i, result in enumerate(direction))
        queries += len(forward) + len(reverse)
        pair_matches = matches[first_id, second_id]
        for i, j in enumerate(forward):
            if j is not None and reverse[j] == i:
                pair_matches.add((points[i][1], points[j][3]))
    return matches, {"rank1_correct": correct, "queries": queries}


def map_matches(source, colmap, folder, image_root, names, matches):
    folder.mkdir()
    database = folder / "matches.db"
    with closing(sqlite3.connect(database)) as copy, copy:
        source.backup(copy)
        copy.execute("DELETE FROM matches")
        copy.execute("DELETE FROM two_view_geometries")
    raw = folder / "raw.txt"
    with raw.open("x", encoding="utf-8", newline="\n") as stream:
        for (a, b), points in sorted(matches.items()):
            if points:
                stream.write(f"{names[a]} {names[b]}\n")
                stream.writelines(f"{i} {j}\n" for i, j in sorted(points))
                stream.write("\n")

    def run(name, *arguments, check=True):
        with (folder / f"{name}.log").open("xb") as log:
            return subprocess.run([colmap, name, *arguments], stdin=subprocess.DEVNULL,
                                  stdout=log, stderr=subprocess.STDOUT, check=check,
                                  timeout=90).returncode

    run("matches_importer", "--database_path", database, "--match_list_path", raw,
        "--match_type", "raw", "--FeatureMatching.use_gpu", "0", "--FeatureMatching.num_threads",
        "2", "--TwoViewGeometry.min_num_inliers", "8", "--TwoViewGeometry.random_seed", "47")
    registered = folder / "sparse"
    registered.mkdir()
    mapper_exit = run("mapper", "--database_path", database, "--image_path", image_root,
                      "--output_path", registered, "--Mapper.num_threads", "2",
                      "--Mapper.ba_use_gpu", "0", "--Mapper.multiple_models", "0",
                      "--Mapper.min_model_size", "3", "--Mapper.min_num_matches", "8",
                      "--Mapper.init_min_num_inliers", "12", "--Mapper.abs_pose_min_num_inliers",
                      "8", check=False)
    with closing(sqlite3.connect(database)) as copy:
        confidence = copy.execute("SELECT COUNT(*), COALESCE(SUM(rows),0) "
                                  "FROM two_view_geometries WHERE rows >= 8").fetchone()
    model = registered / "0"
    if (model / "images.bin").is_file():
        run("model_analyzer", "--path", model)
        # COLMAP binary model format starts with the little-endian uint64 image count.
        with (model / "images.bin").open("rb") as image_file:
            header = image_file.read(8)
            if len(header) != 8:
                raise ValueError(f"COLMAP returned a truncated image table in {model}.")
            count = int.from_bytes(header, "little")
    elif "Failed to create any sparse model" in (folder / "mapper.log").read_text(errors="replace"):
        count = 0
    else:
        raise RuntimeError(f"Unexpected COLMAP mapper result {mapper_exit}; see {folder}.")
    return {"candidate_pairs": len(matches), "mutual_matches": sum(map(len, matches.values())),
            "verified_pairs": confidence[0], "verified_inliers": confidence[1],
            "registered_images": count, "mapper_exit": mapper_exit}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dev_csv", "sift_database", "image_root", "colmap", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    before, after = batches(args.dev_csv)
    args.output.mkdir()
    uri = args.sift_database.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        names = dict(db.execute("SELECT image_id, name FROM images"))
        sift = {}
        for image, descriptor_type, count, width, data in db.execute(
                "SELECT image_id, type, rows, cols, data FROM descriptors"):
            if descriptor_type != 0 or width != 128 or len(data) != count * width:
                raise ValueError(f"Image {image}: expected uint8 SIFT rows.")
            sift[image] = data

        def sift_descriptor(row, side):
            image = int(row[f"{side}_image"])
            offset = 128 * int(row[f"{side}_keypoint"])
            result = sift[image][offset:offset + 128]
            if len(result) != 128:
                raise ValueError(f"Invalid SIFT keypoint offset for image {image}.")
            return result

        def learned_descriptor(row, side):
            values = [float(row[f"{side}_{channel}"]) for channel in range(16)]
            if not all(map(math.isfinite, values)):
                raise ValueError("Non-finite descriptor in the development report.")
            return values

        def squared_distance(a, b):
            return -sum((x - y) ** 2 for x, y in zip(a, b))

        def dot(a, b):
            return sum(x * y for x, y in zip(a, b))

        methods = (("sift", before, sift_descriptor, squared_distance),
                   ("untrained", before, learned_descriptor, dot),
                   ("trained", after, learned_descriptor, dot))
        result = {}
        for name, groups, descriptor, similarity in methods:
            matches, stats = match_groups(groups, descriptor, similarity)
            stats.update(map_matches(db, args.colmap.resolve(), args.output / name,
                                     args.image_root.resolve(), names, matches))
            result[name] = stats
    summary = json.dumps(result, indent=2)
    (args.output / "summary.json").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
