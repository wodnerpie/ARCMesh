"""Independent glTF/GLB import validation in Blender.

The C++ validator checks the container and the accessors; this script checks the
only thing the C++ side cannot: that a real glTF consumer imports the file and
gets the geometry, UVs, normals and material the exporter claims. It runs in
Blender's background mode, imports the file with the native glTF importer,
measures the imported result, renders two images (textured and untextured) and
writes a JSON report.

Usage:
    blender --background --factory-startup --python tools/validate_glb.py -- \
        --glb PATH.glb --json PATH.json --render PREFIX [--expect-triangles N] \
        [--samples N] [--resolution WxH]

Exit code is 0 only when every check passes. Numbers are always reported, so a
failure can be diagnosed from the JSON instead of from a log.
"""

import argparse
import json
import math
import os
import sys

import bpy
from mathutils import Vector


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--glb", required=True)
    parser.add_argument("--json", required=True)
    parser.add_argument("--render", default="")
    parser.add_argument("--expect-triangles", type=int, default=-1)
    parser.add_argument("--expect-vertices", type=int, default=-1)
    parser.add_argument("--expect", choices=["any", "open", "closed"], default="any",
                        help="closure expectation: 'open' requires boundary edges > 0 "
                             "(Preserve gaps), 'closed' requires a closed, outward mesh "
                             "(Make watertight)")
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--resolution", default="800x600")
    return parser.parse_args(argv)


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def collect_meshes():
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    return meshes


def signed_volume(obj) -> float:
    """Volume of a closed mesh from the divergence theorem, in object space."""
    mesh = obj.data
    total = 0.0
    for poly in mesh.polygons:
        indices = list(poly.vertices)
        if len(indices) != 3:
            return float("nan")
        a = mesh.vertices[indices[0]].co
        b = mesh.vertices[indices[1]].co
        c = mesh.vertices[indices[2]].co
        total += a.dot(b.cross(c)) / 6.0
    return total


def frame_camera(objects, resolution):
    """Places a camera on the -Y side looking at the bounding box, framed to fit."""
    lower = Vector((1e30, 1e30, 1e30))
    upper = Vector((-1e30, -1e30, -1e30))
    for obj in objects:
        for corner in obj.bound_box:
            world = obj.matrix_world @ Vector(corner)
            lower = Vector((min(lower[i], world[i]) for i in range(3)))
            upper = Vector((max(upper[i], world[i]) for i in range(3)))
    center = (lower + upper) * 0.5
    extent = (upper - lower)
    radius = max(extent.length * 0.5, 1e-6)

    camera_data = bpy.data.cameras.new("ValidationCamera")
    camera = bpy.data.objects.new("ValidationCamera", camera_data)
    bpy.context.scene.collection.objects.link(camera)
    camera.location = center + Vector((0.0, -radius * 2.6, radius * 0.35))
    direction = (center - camera.location).normalized()
    camera.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    camera_data.lens = 50.0
    camera_data.clip_start = radius * 0.01
    camera_data.clip_end = radius * 100.0
    bpy.context.scene.camera = camera
    return camera, center, radius


def add_lights(center, radius):
    sun_data = bpy.data.lights.new("ValidationSun", type="SUN")
    sun_data.energy = 3.0
    sun = bpy.data.objects.new("ValidationSun", sun_data)
    sun.rotation_euler = (math.radians(55.0), 0.0, math.radians(35.0))
    bpy.context.scene.collection.objects.link(sun)

    world = bpy.context.scene.world
    if world is None:
        world = bpy.data.worlds.new("ValidationWorld")
        bpy.context.scene.world = world
    world.use_nodes = True
    background = world.node_tree.nodes.get("Background")
    if background is not None:
        background.inputs[0].default_value = (0.35, 0.38, 0.42, 1.0)
        background.inputs[1].default_value = 1.0


def configure_render(width, height, samples):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = False
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False


def render_to(path):
    bpy.context.scene.render.filepath = path
    bpy.ops.render.render(write_still=True)


def main() -> int:
    args = parse_args()
    width, height = (int(v) for v in args.resolution.lower().split("x"))
    report = {
        "glb": os.path.abspath(args.glb),
        "blender": bpy.app.version_string,
        "checks": {},
        "objects": 0,
        "vertices": 0,
        "triangles": 0,
        "uv_layers": [],
        "materials": [],
        "images": [],
        "errors": [],
        "renders": [],
    }

    clear_scene()
    if not os.path.exists(args.glb):
        report["errors"].append("file does not exist")
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
        return 1

    bpy.ops.import_scene.gltf(filepath=args.glb)
    objects = collect_meshes()
    report["objects"] = len(objects)
    if not objects:
        report["errors"].append("no mesh imported")
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
        return 1

    uv_layer_names = set()
    uv_out_of_range = 0
    uv_area = 0.0
    normal_mismatch = 0
    degenerate_faces = 0
    polygons_seen = 0
    total_volume = 0.0
    open_meshes = 0

    for obj in objects:
        mesh = obj.data
        report["vertices"] += len(mesh.vertices)
        report["triangles"] += sum(max(len(p.vertices) - 2, 0) for p in mesh.polygons)
        for layer in mesh.uv_layers:
            uv_layer_names.add(layer.name)
            for loop_uv in layer.data:
                u, v = loop_uv.uv
                if not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
                    uv_out_of_range += 1
        for poly in mesh.polygons:
            polygons_seen += 1
            uv_area += poly.area
            if poly.loop_total != 3:
                report["errors"].append("non-triangle polygon in imported mesh")
            # A face is consistent when the stored loop normals agree with the
            # geometric normal over the majority of its corners. A sliver whose
            # area is at the noise floor of float32 has no reliable geometric
            # normal, so it is counted and excluded rather than failed: the same
            # one-texel floor the atlas and the evaluator use.
            geometric = poly.normal
            if poly.area <= 1e-12:
                degenerate_faces += 1
                continue
            agree = 0
            for loop_index in poly.loop_indices:
                loop_normal = mesh.loops[loop_index].normal
                if geometric.dot(Vector(loop_normal)) > 0.0:
                    agree += 1
            if agree * 2 <= poly.loop_total:
                normal_mismatch += 1
        # Boundary edges mean the mesh is open. UV seams split vertices, so the
        # edge graph has to be built over welded positions: an unwelded count
        # reports every chart boundary as a hole.
        weld = {}
        for vertex in mesh.vertices:
            key = (round(vertex.co.x, 6), round(vertex.co.y, 6), round(vertex.co.z, 6))
            if key not in weld:
                weld[key] = len(weld)
        edge_face_counts = {}
        for poly in mesh.polygons:
            loops = [weld[(round(mesh.vertices[i].co.x, 6), round(mesh.vertices[i].co.y, 6),
                           round(mesh.vertices[i].co.z, 6))] for i in poly.vertices]
            for i in range(len(loops)):
                a, b = loops[i], loops[(i + 1) % len(loops)]
                key = (min(a, b), max(a, b))
                edge_face_counts[key] = edge_face_counts.get(key, 0) + 1
        boundary_edges = sum(1 for count in edge_face_counts.values() if count == 1)
        report["welded_vertices"] = report.get("welded_vertices", 0) + len(weld)
        report["boundary_edges"] = report.get("boundary_edges", 0) + boundary_edges
        volume = signed_volume(obj)
        if math.isnan(volume):
            report["errors"].append("non-triangle face stopped the volume check")
        else:
            total_volume += volume
        report.setdefault("per_object", []).append(
            {
                "name": obj.name,
                "vertices": len(mesh.vertices),
                "triangles": sum(max(len(p.vertices) - 2, 0) for p in mesh.polygons),
                "volume": volume,
            }
        )

    report["uv_layers"] = sorted(uv_layer_names)
    report["uv_out_of_range"] = uv_out_of_range
    report["normal_mismatch_faces"] = normal_mismatch
    report["degenerate_faces"] = degenerate_faces
    report["polygons"] = polygons_seen
    report["vertex_uv_area"] = uv_area
    report["signed_volume"] = total_volume

    # Texel density uniformity, the numeric form of the checkerboard check: with
    # a world-space checkerboard baked at one texel density, every triangle must
    # map to UV area proportional to its world area, so the squares come out
    # square and the same size everywhere. Report the ratio spread, and how many
    # triangles are within 2x of the median ratio (a chart seam or a distorting
    # chart shows up here before it is visible in a render).
    ratios = []
    seam_vertices = 0
    for obj in objects:
        mesh = obj.data
        if not mesh.uv_layers:
            continue
        layer = mesh.uv_layers[0]
        seen_positions = {}
        for vertex in mesh.vertices:
            key = (round(vertex.co.x, 6), round(vertex.co.y, 6), round(vertex.co.z, 6))
            seen_positions[key] = seen_positions.get(key, 0) + 1
        seam_vertices += sum(1 for count in seen_positions.values() if count > 1)
        for poly in mesh.polygons:
            if poly.loop_total != 3:
                continue
            uvs = [layer.data[i].uv for i in poly.loop_indices]
            a, b, c = mesh.vertices[poly.vertices[0]].co, mesh.vertices[poly.vertices[1]].co, \
                      mesh.vertices[poly.vertices[2]].co
            world_area = (b - a).cross(c - a).length * 0.5
            uv_area_tri = abs((uvs[1][0] - uvs[0][0]) * (uvs[2][1] - uvs[0][1]) -
                              (uvs[2][0] - uvs[0][0]) * (uvs[1][1] - uvs[0][1])) * 0.5
            if world_area > 1e-12 and uv_area_tri > 1e-12:
                ratios.append(uv_area_tri / world_area)
    report["texel_density_triangles"] = len(ratios)
    report["uv_duplicate_positions"] = seam_vertices
    if ratios:
        ratios.sort()
        median = ratios[len(ratios) // 2]
        report["texel_density_median"] = median
        report["texel_density_min"] = ratios[0]
        report["texel_density_max"] = ratios[-1]
        report["texel_density_spread"] = ratios[-1] / ratios[0]
        within = sum(1 for r in ratios if 0.5 * median <= r <= 2.0 * median)
        report["texel_density_within_2x_fraction"] = within / len(ratios)

    for material in bpy.data.materials:
        entry = {"name": material.name, "base_color_texture": None, "sources": []}
        if material.use_nodes and material.node_tree is not None:
            for node in material.node_tree.nodes:
                if node.type == "TEX_IMAGE" and node.image is not None:
                    image = node.image
                    entry["sources"].append(image.name)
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

    checks = report["checks"]
    checks["imported"] = True
    checks["triangle_mesh"] = all(
        poly.loop_total == 3 for obj in objects for poly in obj.data.polygons
    )
    checks["uv_present"] = len(uv_layer_names) > 0
    checks["uv_in_unit_square"] = uv_out_of_range == 0
    # A handful of faces whose interpolated normals oppose the geometric normal is
    # expected on a reconstructed surface: the normals come from the field gradient
    # of a noisy 1 cm field, so a nearly edge-on triangle can end up sideways. What
    # matters is that it stays rare; a systematic flip shows up as a large fraction.
    mismatch_fraction = normal_mismatch / polygons_seen if polygons_seen else 0.0
    report["normal_mismatch_fraction"] = mismatch_fraction
    checks["normals_consistent"] = mismatch_fraction <= 0.005
    checks["closed_and_outward"] = total_volume > 0.0
    # Explicit closure expectation: 'closed' means an embedded closed surface
    # (no welded boundary edges and positive signed volume); 'open' means the
    # mesh keeps its measured gaps (boundary edges present).
    if args.expect == "closed":
        checks["closed_and_outward"] = (
            report.get("boundary_edges", 1) == 0 and total_volume > 0.0
        )
    elif args.expect == "open":
        checks["closed_and_outward"] = report.get("boundary_edges", 0) > 0
    checks["has_material"] = len(report["materials"]) > 0
    checks["has_base_color_texture"] = any(
        m["base_color_texture"] is not None for m in report["materials"]
    )
    checks["texture_srgb"] = all(
        image["colorspace"] == "sRGB" for image in report["images"]
    ) if report["images"] else False
    if args.expect_triangles >= 0:
        checks["triangle_count_matches"] = report["triangles"] == args.expect_triangles
    if args.expect_vertices >= 0:
        checks["vertex_count_matches"] = report["vertices"] == args.expect_vertices
    if report.get("texel_density_triangles", 0) >= 8:
        # The checkerboard check in numeric form: one texel density means the
        # UV-to-world area ratio is the same on every triangle.
        checks["texel_density_uniform"] = report.get("texel_density_within_2x_fraction", 0.0) >= 0.9

    if not checks["triangle_mesh"]:
        report["errors"].append("imported geometry is not all triangles")

    if args.render:
        configure_render(width, height, args.samples)
        frame_camera(objects, (width, height))
        add_lights(Vector((0, 0, 0)), 1.0)
        textured = args.render + "-textured.png"
        render_to(textured)
        report["renders"].append(textured)
        # Untextured render: hide the texture nodes, keep geometry and lighting, so
        # the geometry can be judged without the atlas hiding its problems.
        for material in bpy.data.materials:
            if material.use_nodes and material.node_tree is not None:
                for node in material.node_tree.nodes:
                    if node.type == "TEX_IMAGE":
                        node.mute = True
        untextured = args.render + "-untextured.png"
        render_to(untextured)
        report["renders"].append(untextured)

    failed = [name for name, value in checks.items() if not value]
    report["passed"] = len(failed) == 0
    report["failed_checks"] = failed
    with open(args.json, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print("VALIDATION_JSON " + args.json)
    print("FAILED_CHECKS " + (",".join(failed) if failed else "none"))
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
