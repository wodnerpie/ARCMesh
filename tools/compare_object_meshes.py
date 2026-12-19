"""Offline mesh agreement after one camera-center fit; no surface fit or cropping."""

import argparse
from importlib.metadata import version
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import trimesh

from score_dtu_mesh import camera_center, fit_named_camera_centers, quat_to_R, read_colmap_images


def load_mesh(path):
    mesh = trimesh.load_mesh(path, process=False)
    if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
        raise ValueError(f"{path}: expected a nonempty triangle mesh")
    if not np.isfinite(mesh.vertices).all() or mesh.faces.min() < 0 or mesh.faces.max() >= len(mesh.vertices):
        raise ValueError(f"{path}: invalid vertices or indices")
    return mesh


def topology(mesh):
    edges = mesh.edges_unique
    counts = np.bincount(mesh.edges_unique_inverse)
    graph = coo_matrix((np.ones(len(edges), dtype=bool), (edges[:, 0], edges[:, 1])),
                       shape=(len(mesh.vertices), len(mesh.vertices))).tocsr()
    _, labels = connected_components(graph, directed=False)
    triangle_components = np.bincount(labels[mesh.faces[:, 0]])
    return {
        "vertices": len(mesh.vertices),
        "triangles": len(mesh.faces),
        "boundary_edges": int(np.count_nonzero(counts == 1)),
        "non_manifold_edges": int(np.count_nonzero(counts > 2)),
        "triangle_bearing_components": int(np.count_nonzero(triangle_components)),
        "largest_component_triangle_fraction": float(triangle_components.max() / len(mesh.faces)),
        "zero_area_faces": int(np.count_nonzero(mesh.area_faces == 0)),
    }


def stats(values):
    median, p90, p95 = np.quantile(values, [0.5, 0.9, 0.95])
    return {k: float(v) for k, v in zip(
        ("mean", "median", "p90", "p95", "max"), (np.mean(values), median, p90, p95, max(values))
    )}


def directed(source, target, count, seed, diameter):
    if not source.area > 0:
        raise ValueError("sampling requires nonzero surface area")
    samples, _ = trimesh.sample.sample_surface(source, count, seed=seed)
    query = trimesh.proximity.ProximityQuery(target)
    distances = np.concatenate([
        query.on_surface(chunk)[1] for chunk in np.array_split(samples, math.ceil(count / 128))
    ])
    if not np.isfinite(distances).all():
        raise ValueError("nearest-triangle query returned nonfinite distances")
    normalized = 100 * distances / diameter
    return {
        "samples": count,
        "distance_percent_of_reference_camera_diameter": stats(normalized),
        "fraction_within_percent": {str(limit): float(np.mean(normalized <= limit))
                                    for limit in (0.25, 0.5, 1, 2)},
    }


def compare(manifest, native_model, reference_model, native_paths, reference_path, samples):
    names = [entry["file"] for entry in json.loads(manifest.read_text(encoding="utf-8-sig"))["images"]]
    attempted = set(names)
    native = read_colmap_images(native_model)
    reference = read_colmap_images(reference_model)
    if len(attempted) != len(names) or (native.keys() | reference.keys()) - attempted:
        raise ValueError("duplicate or unexpected photo identity")
    centers = {name: camera_center(*pose) for name, pose in native.items()}
    ref_centers = {name: camera_center(*pose) for name, pose in reference.items()}
    scale, rotation, translation, fit = fit_named_camera_centers(centers, ref_centers)
    diameter = max(math.dist(a, b) for a, b in itertools.combinations(ref_centers.values(), 2))
    if not math.isfinite(diameter) or diameter <= 0:
        raise ValueError("invalid reference camera-center diameter")
    angles = []
    for name in fit["cameras"]:
        native_rotation = np.asarray(quat_to_R(native[name][0]))
        ref_rotation = np.asarray(quat_to_R(reference[name][0]))
        trace = np.sum((native_rotation @ np.asarray(rotation).T) * ref_rotation)
        angles.append(math.degrees(math.acos(float(np.clip((trace - 1) / 2, -1, 1)))))
    native_audit = {}
    source_scores = {}
    target = load_mesh(reference_path)
    target_audit = topology(target)
    for path in native_paths:
        mesh = load_mesh(path)
        mesh.vertices = scale * (mesh.vertices @ np.asarray(rotation).T) + translation
        native_audit[str(path)] = topology(mesh)
        source_scores[str(path)] = {
            "arcmesh_to_reference": directed(mesh, target, samples, 12345, diameter),
            "reference_to_arcmesh": directed(target, mesh, samples, 12346, diameter),
        }
    return {
        "meaning": "Agreement on the same images; no independent ground truth.",
        "backend": {package: version(package) for package in ("trimesh", "numpy", "scipy", "rtree")},
        "attempted": len(names), "arcmesh_registered": len(native),
        "reference_registered": len(reference), "common_registered": len(angles),
        "arcmesh_missing": sorted(attempted - native.keys()),
        "reference_missing": sorted(attempted - reference.keys()),
        "camera_rotation_deg": stats(angles),
        "camera_center_percent_of_reference_camera_diameter": stats(
            100 * np.asarray(fit["center_residuals"]) / diameter
        ),
        "reference_camera_diameter_units": diameter,
        "sim3": fit,
        "reference_mesh": str(reference_path),
        "reference_topology": target_audit,
        "arcmesh_topology": native_audit,
        "mesh_agreement": source_scores,
        "sampling": "Area-weighted samples to nearest target triangle; seeds 12345/12346.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--arcmesh-model", type=Path, required=True)
    parser.add_argument("--reference-model", type=Path, required=True)
    parser.add_argument("--arcmesh-mesh", type=Path, action="append", required=True)
    parser.add_argument("--reference-mesh", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    result = compare(args.manifest, args.arcmesh_model, args.reference_model,
                     args.arcmesh_mesh, args.reference_mesh, args.samples)
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
