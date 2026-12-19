"""W91 Blender CPU import dump (evaluation only, no rendering).

Runs inside Blender's Python:
  blender --background --factory-startup --python tools/w91_blender_check.py
          -- --glb PATH --json PATH

The scene is reset to factory-empty, the GLB is imported with the native
glTF importer, and the imported geometry is dumped per-vertex / per-loop /
per-polygon as JSON so an independent analyzer can recompute both the W72
Blender majority predicate and the W72 strict sum predicate on the same
faces. Nothing is rendered, nothing is saved, and no normals are
recalculated or modified by this script (read-only inspection).
"""

import json
import math
import os
import sys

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


def main():
    args = parse_args()
    report = {
        "glb": os.path.abspath(args.get("glb", "")),
        "blender": bpy.app.version_string,
        "objects": [],
        "errors": [],
    }
    out_path = args.get("json", "")
    try:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        if not os.path.exists(args.get("glb", "")):
            raise RuntimeError("missing glb")
        bpy.ops.import_scene.gltf(filepath=args["glb"])
        for obj in bpy.context.scene.objects:
            if obj.type != "MESH":
                report["objects"].append({"name": obj.name, "type": obj.type})
                continue
            mesh = obj.data
            attrs = []
            try:
                for attr in mesh.attributes:
                    attrs.append({"name": attr.name, "domain": attr.domain,
                                  "data_type": attr.data_type})
            except Exception as exc:  # noqa: BLE001
                report["errors"].append(f"attributes: {exc}")
            uv_layer_names = [layer.name for layer in mesh.uv_layers]
            active_uv = mesh.uv_layers.active.data if mesh.uv_layers.active else None
            positions = [[float(c) for c in v.co] for v in mesh.vertices]
            loop_vertex = []
            loop_normal = []
            loop_uv = []
            for loop in mesh.loops:
                loop_vertex.append(int(loop.vertex_index))
                n = loop.normal
                loop_normal.append([float(n.x), float(n.y), float(n.z)])
                if active_uv is not None:
                    uv = active_uv[loop.index].uv
                    loop_uv.append([float(uv.x), float(uv.y)])
            polygons = []
            mismatch_w72 = 0
            sum_fail_w72def = 0
            skipped_area = 0
            for pi, poly in enumerate(mesh.polygons):
                pn = poly.normal
                poly_normal = [float(pn.x), float(pn.y), float(pn.z)]
                dots = []
                for li in poly.loop_indices:
                    ln = loop_normal[li]
                    dots.append(poly_normal[0] * ln[0] + poly_normal[1] * ln[1]
                                + poly_normal[2] * ln[2])
                agree = sum(1 for d in dots if d > 0.0)
                if poly.area <= 1e-12:
                    skipped_area += 1
                elif agree * 2 <= poly.loop_total:
                    mismatch_w72 += 1
                if poly.area > 1e-12 and sum(dots) <= 0.0:
                    sum_fail_w72def += 1
                smooth = None
                try:
                    smooth = bool(poly.use_smooth)
                except Exception:  # noqa: BLE001
                    smooth = None
                polygons.append({
                    "index": pi,
                    "vertices": [int(v) for v in poly.vertices],
                    "loop_indices": [int(x) for x in poly.loop_indices],
                    "normal": poly_normal,
                    "area": float(poly.area),
                    "use_smooth": smooth,
                    "dots": dots,
                    "agree": agree,
                })
            report["objects"].append({
                "name": obj.name,
                "type": "MESH",
                "matrix_world": [[float(x) for x in row] for row in obj.matrix_world],
                "matrix_world_determinant": float(obj.matrix_world.determinant()),
                "location": [float(x) for x in obj.location],
                "scale": [float(x) for x in obj.scale],
                "vertices": len(mesh.vertices),
                "loops": len(mesh.loops),
                "polygons": len(mesh.polygons),
                "edges": len(mesh.edges),
                "attributes": attrs,
                "uv_layers": uv_layer_names,
                "has_custom_normals": bool(getattr(mesh, "has_custom_normals", False)),
                "positions": positions,
                "loop_vertex": loop_vertex,
                "loop_normal": loop_normal,
                "loop_uv": loop_uv,
                "polygons_detail": polygons,
                "w72_mismatch_faces": mismatch_w72,
                "w72_skipped_area_faces": skipped_area,
                "sum_fail_faces_area_gt": sum_fail_w72def,
                "nonfinite_positions": sum(
                    1 for p in positions if not all(math.isfinite(c) for c in p)),
            })
        report["passed"] = not report["errors"]
    except Exception as exc:  # noqa: BLE001
        report["errors"].append(f"{type(exc).__name__}: {exc}")
        report["passed"] = False
    if out_path:
        with open(out_path, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(report, handle, allow_nan=False)
            handle.write("\n")
    print("W91BLENDER passed=%s errors=%s" % (
        report.get("passed"),
        "; ".join(report["errors"]) if report["errors"] else "none"))
    return 0 if report.get("passed") else 1


if __name__ == "__main__":
    sys.exit(main())
