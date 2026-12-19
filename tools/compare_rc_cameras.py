"""Compare ARC Mesh and RealityScan cameras on one frozen photo manifest (offline)."""

import argparse
import itertools
import json
import math
from pathlib import Path
import statistics
import xml.etree.ElementTree as ET

from score_dtu_mesh import camera_center, fit_named_camera_centers, quat_to_R, read_colmap_images


XCR = "{http://www.capturingreality.com/ns/xcr/1.1#}"
DESCRIPTION = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}Description"


def read_xmp_camera(path):
    node = ET.parse(path).find(f".//{DESCRIPTION}")
    if node is None:
        raise ValueError(f"{path}: missing RDF description")

    def values(field, count):
        key = XCR + field
        raw = node.get(key) or node.findtext(key) or ""
        vals = tuple(map(float, raw.split()))
        if len(vals) != count or not all(map(math.isfinite, vals)):
            raise ValueError(f"{path}: invalid {field}")
        return vals

    center = values("Position", 3)
    raw_rotation = values("Rotation", 9)
    rotation = tuple(raw_rotation[i:i + 3] for i in range(0, 9, 3))
    a, b, c = rotation
    cross = (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
             a[0] * b[1] - a[1] * b[0])
    if (
        any(abs(math.hypot(*row) - 1) > 1e-6 for row in rotation)
        or math.dist(cross, c) > 1e-6
    ):
        raise ValueError(f"{path}: XMP rotation is not a proper orthonormal matrix")
    return center, rotation


def distribution(values):
    return {
        "median": statistics.median(values),
        "p95": statistics.quantiles(values, n=20, method="inclusive")[-1],
        "max": max(values),
    }


def compare(manifest, native_dir, xmp_dir):
    files = [entry["file"] for entry in json.loads(manifest.read_text(encoding="utf-8-sig"))["images"]]
    names = {Path(file).stem.casefold(): file for file in files}
    if len(names) != len(files):
        raise ValueError("manifest image stems must be unique")
    attempted = set(files)
    native = read_colmap_images(str(native_dir))
    if native.keys() - attempted:
        raise ValueError("ARC Mesh model includes images outside the frozen manifest")
    reference = {}
    for path in sorted(xmp_dir.glob("*.xmp")):
        name = names.get(path.stem.casefold())
        if name is None or name in reference:
            raise ValueError(f"unexpected or duplicate XMP: {path}")
        reference[name] = read_xmp_camera(path)

    centers = {name: camera_center(*pose) for name, pose in native.items()}
    ref_centers = {name: pose[0] for name, pose in reference.items()}
    scale, rotation, translation, fit = fit_named_camera_centers(centers, ref_centers)
    diameter = max(math.dist(a, b) for a, b in itertools.combinations(ref_centers.values(), 2))
    if diameter <= 0 or not math.isfinite(diameter):
        raise ValueError("invalid RealityScan camera-center diameter")
    per_image = []
    for name, distance in zip(fit["cameras"], fit["center_residuals"], strict=True):
        native_rotation = quat_to_R(native[name][0])
        # XMP R is row-major world-to-camera, with x_cam = R (X - C).
        # For X_ref = s * G * X_arc + t, the comparable native rotation is R_arc * G^T.
        mapped = [[sum(a * b for a, b in zip(row, g_row)) for g_row in rotation]
                  for row in native_rotation]
        trace = sum(a * b for row_a, row_b in zip(mapped, reference[name][1])
                    for a, b in zip(row_a, row_b))
        angle = math.degrees(math.acos(max(-1.0, min(1.0, (trace - 1.0) / 2.0))))
        per_image.append({"image": name, "rotation_deg": angle, "center_units": distance,
                          "center_percent_of_reference_camera_diameter": 100 * distance / diameter})
    return {
        "meaning": "Agreement on the same inputs, not accuracy against ground truth.",
        "attempted": len(files),
        "arcmesh_registered": len(native),
        "realityscan_registered": len(reference),
        "arcmesh_missing": sorted(attempted - native.keys()),
        "realityscan_missing": sorted(attempted - reference.keys()),
        "common_registered": len(per_image),
        "sim3_arcmesh_to_realityscan_xmp": {
            "method": fit["method"], "scale": scale, "rotation": rotation, "translation": translation,
        },
        "reference_camera_diameter_units": diameter,
        "rotation_deg": distribution([row["rotation_deg"] for row in per_image]),
        "center_percent_of_reference_camera_diameter": distribution(
            [row["center_percent_of_reference_camera_diameter"] for row in per_image]
        ),
        "per_image": per_image,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--arcmesh-model", type=Path, required=True)
    parser.add_argument("--realityscan-xmp", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.manifest, args.arcmesh_model, args.realityscan_xmp)
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
