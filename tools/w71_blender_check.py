"""W71 Blender CPU import check (evaluation only, no rendering).

Runs inside Blender's Python:  blender --background --factory-startup
--python tools/w71_blender_check.py -- --glb PATH --json PATH
The scene is reset to factory-empty, the GLB is imported with the
native glTF importer, and geometry/material/image/transforms plus
per-material polygon counts are measured and written as JSON.
Nothing is rendered (no render call, no GPU device selection),
nothing is saved, and no user state is touched (the caller points
BLENDER_USER_CONFIG and TEMP/TMP at a fresh W71 scratch directory).

Adapted from tools/w70_blender_check.py for the two-primitive
watertight GLB: the labelled inferred-fill faces must arrive as
polygons on the ARCMeshInferredFill material, the observed faces on
ARCMeshBaseColor.
"""

import json
import math
import os
import sys
from collections import Counter

import bpy
from mathutils import Vector


def parse_args():
    argv = sys.argv
    rest = argv[argv.index("--") + 1:] if "--" in argv else []
    args = {}
    i = 0
    while i < len(rest):
        if rest[i] in ("--glb", "--json") and i + 1 < len(rest):
            args[rest[i][2:]] = rest[i + 1]
            i += 2
        else:
            i += 1
    return args


def signed_volume(mesh):
    total = 0.0
    for poly in mesh.polygons:
        if len(poly.vertices) != 3:
            return float("nan")
        a = mesh.vertices[poly.vertices[0]].co
        b = mesh.vertices[poly.vertices[1]].co
        c = mesh.vertices[poly.vertices[2]].co
        total += a.dot(b.cross(c)) / 6.0
    return total


def main():
    args = parse_args()
    report = {
        "glb": os.path.abspath(args.get("glb", "")),
        "blender": bpy.app.version_string,
        "objects": 0,
        "vertices": 0,
        "triangles": 0,
        "uv_layers": [],
        "uv_out_of_range": 0,
        "nonfinite_vertices": 0,
        "normal_mismatch_faces": 0,
        "polygons": 0,
        "materials": [],
        "images": [],
        "per_object": [],
        "errors": [],
    }
    out_path = args.get("json", "")
    try:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        if not os.path.exists(args.get("glb", "")):
            report["errors"].append("file does not exist")
            raise RuntimeError("missing glb")
        bpy.ops.import_scene.gltf(filepath=args["glb"])
        objects = [o for o in bpy.context.scene.objects if o.type == "MESH"]
        report["objects"] = len(objects)
        report["all_objects"] = [
            {"name": o.name, "type": o.type} for o in bpy.context.scene.objects
        ]
        uv_names = set()
        mismatch = 0
        polys_seen = 0
        for obj in objects:
            mesh = obj.data
            report["vertices"] += len(mesh.vertices)
            report["triangles"] += sum(max(len(p.vertices) - 2, 0)
                                       for p in mesh.polygons)
            for layer in mesh.uv_layers:
                uv_names.add(layer.name)
                for loop_uv in layer.data:
                    u, v = loop_uv.uv
                    if not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
                        report["uv_out_of_range"] += 1
            for vertex in mesh.vertices:
                if not all(math.isfinite(c) for c in vertex.co):
                    report["nonfinite_vertices"] += 1
            material_names = [m.name if m is not None else None
                              for m in mesh.materials]
            poly_by_material = Counter()
            for poly in mesh.polygons:
                polys_seen += 1
                idx = poly.material_index
                name = material_names[idx] if 0 <= idx < len(material_names) \
                    else f"index{idx}"
                poly_by_material[name] += 1
                if len(poly.vertices) != 3:
                    report["errors"].append("non-triangle polygon")
                    continue
                if poly.area <= 1e-12:
                    continue
                geometric = poly.normal
                agree = 0
                for loop_index in poly.loop_indices:
                    if geometric.dot(Vector(mesh.loops[loop_index].normal)) > 0.0:
                        agree += 1
                if agree * 2 <= poly.loop_total:
                    mismatch += 1
            lower = Vector((1e30, 1e30, 1e30))
            upper = Vector((-1e30, -1e30, -1e30))
            for corner in obj.bound_box:
                world = obj.matrix_world @ Vector(corner)
                for i in range(3):
                    lower[i] = min(lower[i], world[i])
                    upper[i] = max(upper[i], world[i])
            extents = [upper[i] - lower[i] for i in range(3)]
            centre = [(lower[i] + upper[i]) * 0.5 for i in range(3)]
            matrix = [list(row) for row in obj.matrix_world]
            det = obj.matrix_world.determinant()
            volume = signed_volume(mesh)
            report["per_object"].append({
                "name": obj.name,
                "vertices": len(mesh.vertices),
                "triangles": sum(max(len(p.vertices) - 2, 0)
                                  for p in mesh.polygons),
                "polygons_by_material": dict(poly_by_material),
                "material_names": material_names,
                "object_space_signed_volume": volume,
                "world_bbox_min": list(lower),
                "world_bbox_max": list(upper),
                "world_bbox_sorted_extents": sorted(extents),
                "world_bbox_centre": centre,
                "matrix_world": matrix,
                "matrix_world_determinant": det,
                "location": list(obj.location),
                "scale": list(obj.scale),
            })
        report["uv_layers"] = sorted(uv_names)
        report["normal_mismatch_faces"] = mismatch
        report["polygons"] = polys_seen
        report["normal_mismatch_fraction"] = mismatch / polys_seen if polys_seen else 0.0
        for material in bpy.data.materials:
            entry = {"name": material.name, "base_color_texture": None}
            if material.use_nodes and material.node_tree is not None:
                for node in material.node_tree.nodes:
                    if node.type == "TEX_IMAGE" and node.image is not None:
                        image = node.image
                        entry["base_color_texture"] = {
                            "name": image.name,
                            "size": list(image.size),
                            "colorspace": image.colorspace_settings.name,
                            "packed": image.packed_file is not None,
                            "channels": image.channels,
                            "file_format": image.file_format,
                        }
                        report["images"].append(entry["base_color_texture"])
            report["materials"].append(entry)
        report["passed"] = (
            report["objects"] == 1
            and report["errors"] == []
            and report["uv_out_of_range"] == 0
            and report["nonfinite_vertices"] == 0
            and len(report["uv_layers"]) >= 1
            and any(m["base_color_texture"] for m in report["materials"])
        )
    except Exception as exc:  # noqa: BLE001
        report["errors"].append(f"{type(exc).__name__}: {exc}")
        report["passed"] = False
    if out_path:
        with open(out_path, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(report, handle, indent=1, sort_keys=True)
            handle.write("\n")
    print("W71BLENDER passed=%s errors=%s" % (
        report.get("passed"), "; ".join(report["errors"]) if report["errors"] else "none"))
    return 0 if report.get("passed") else 1


if __name__ == "__main__":
    sys.exit(main())
