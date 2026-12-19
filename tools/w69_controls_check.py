#!/usr/bin/env python3
"""W69 independent controls oracle (evaluation only, stdlib only).

Verifies the synthetic open-sheet controls exported through the ACTUAL
arcmesh::app::surface::exportGlbChecked, without sharing code with the
exporter: it re-parses the GLB with the independent strict parser
(tools/w69_glb_strict.py, imported by path) and checks, against the raw
mesh + atlas layout dumps written by w69_probe controls:

  * exact GLB vertex position/UV correspondence to the layout dump
    (position of each layout vertex's source vertex, float32-exact);
  * a bijection between GLB triangles and raw triangles by ordered
    position set (no inferred/added triangles, none lost);
  * winding repair: GLB triangles for deliberately flipped raw faces run
    opposite to their raw winding, unflipped faces keep theirs;
  * winding agreement of every GLB triangle with its vertex normals;
  * boundary preservation: welded GLB boundary-edge count equals the raw
    sheet's (and is non-zero), no non-manifold/misoriented edges;
  * exactly one GLB primitive (no labelled fill primitive);
  * texture preserved on flipped faces: bilinear PNG sample at each
    flipped face's UV centroid vs the deterministic UV pattern
    (reimplemented here, constants identical to controlPatternUV in
    tools/w69_integration/w69_probe.cpp), with unflipped faces as the
    same-oracle control group.

Usage:
    python tools/w69_controls_check.py --controls-json PATH --out PATH
Numbers are always reported; "ok" is this script's structural verdict
(the texture threshold is gated by the evaluator from the frozen config).
"""
import argparse
import importlib.util
import json
import math
import pathlib
import struct


def load_strict():
    here = pathlib.Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location(
        "w69_glb_strict", here / "w69_glb_strict.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def f32bits(value):
    return struct.pack("<f", float(value))


def pos_key(positions, tri):
    return tuple(tuple(f32bits(c) for c in positions[i]) for i in tri)


def control_pattern_uv(u, v):
    return (0.12 + 0.76 * u, 0.10 + 0.72 * v, 0.85 - 0.55 * u * v)


def geometric_normal(pa, pb, pc):
    ux, uy, uz = pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]
    vx, vy, vz = pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]
    return (uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--controls-json", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    strict = load_strict()
    report = {"controlsJson": args.controls_json}
    errors = []
    try:
        controls = json.loads(pathlib.Path(args.controls_json).read_text())
        raw_dir = pathlib.Path(controls["rawDir"])
        raw = json.loads((raw_dir / "controls_raw.json").read_text())
        layout = json.loads((raw_dir / "controls_layout.json").read_text())
        glb_path = controls["glbPath"]
        data = open(glb_path, "rb").read()
        container, doc, bin_data = strict.parse_glb(data)
        meshes = doc.get("meshes", [])
        if len(meshes) != 1:
            raise ValueError(f"expected exactly 1 mesh, got {len(meshes)}")
        prims = meshes[0].get("primitives", [])
        report["primitiveCount"] = len(prims)
        if len(prims) != 1:
            raise ValueError(f"expected exactly 1 primitive, got {len(prims)}")
        prim = prims[0]
        attrs = prim["attributes"]
        _, pos = strict.accessor_data(doc, bin_data, attrs["POSITION"])
        _, nrm = strict.accessor_data(doc, bin_data, attrs["NORMAL"])
        _, uv = strict.accessor_data(doc, bin_data, attrs["TEXCOORD_0"])
        _, idx_vals = strict.accessor_data(doc, bin_data, prim["indices"])
        indices = [v[0] for v in idx_vals]
        tris = [(indices[t], indices[t + 1], indices[t + 2])
                for t in range(0, len(indices) - 2, 3)]
        report["glbVertices"] = len(pos)
        report["glbTriangles"] = len(tris)

        # Exact position->UV correspondence vs the layout dump.
        raw_positions = raw["positions"]
        layout_vertices = layout["vertices"]
        pos_mismatch = 0
        uv_mismatch = 0
        if len(pos) != len(layout_vertices) or len(uv) != len(layout_vertices):
            pos_mismatch = 1 + abs(len(pos) - len(layout_vertices))
        else:
            for i, (source, u, v) in enumerate(layout_vertices):
                expected = tuple(f32bits(c) for c in raw_positions[source])
                actual = tuple(f32bits(c) for c in pos[i])
                if expected != actual:
                    pos_mismatch += 1
                if f32bits(uv[i][0]) != f32bits(u) or f32bits(uv[i][1]) != f32bits(v):
                    uv_mismatch += 1
        report["positionMismatches"] = pos_mismatch
        report["uvMismatches"] = uv_mismatch

        # Triangle bijection by position set + winding direction vs raw.
        raw_tris = [tuple(t) for t in raw["triangles"]]
        raw_by_set = {}
        for face, tri in enumerate(raw_tris):
            key = tuple(sorted(pos_key(raw_positions, tri)))
            raw_by_set.setdefault(key, []).append(face)
        flipped = set(controls["rawMesh"]["flippedRawFaceIndices"])
        glb_by_set = {}
        for tri in tris:
            key = tuple(sorted(pos_key(pos, tri)))
            glb_by_set.setdefault(key, []).append(tri)
        unmatched = 0
        repaired_flipped = 0
        flipped_total = 0
        wrong_unflipped = 0
        unflipped_total = 0
        for key, faces in raw_by_set.items():
            glb_tris = glb_by_set.get(key, [])
            if len(glb_tris) != len(faces):
                unmatched += abs(len(glb_tris) - len(faces))
                continue
            for face, gtri in zip(faces, glb_tris):
                rtri = raw_tris[face]
                rn = geometric_normal(*[raw_positions[i] for i in rtri])
                gn = geometric_normal(*[pos[i] for i in gtri])
                dot = rn[0] * gn[0] + rn[1] * gn[1] + rn[2] * gn[2]
                if face in flipped:
                    flipped_total += 1
                    if dot < 0:
                        repaired_flipped += 1
                else:
                    unflipped_total += 1
                    if dot <= 0:
                        wrong_unflipped += 1
        extra = sum(len(v) for k, v in glb_by_set.items() if k not in raw_by_set)
        unmatched += extra
        report["triangleUnmatched"] = unmatched
        report["rawTriangles"] = len(raw_tris)
        report["flippedFacesTested"] = flipped_total
        report["flippedFacesRepaired"] = repaired_flipped
        report["unflippedFacesTested"] = unflipped_total
        report["unflippedFacesWrongDirection"] = wrong_unflipped

        # Winding agreement with GLB vertex normals.
        agree = 0
        tested = 0
        for a, b, c in tris:
            g = geometric_normal(pos[a], pos[b], pos[c])
            gl = math.sqrt(g[0] ** 2 + g[1] ** 2 + g[2] ** 2)
            if gl <= 1e-20:
                continue
            tested += 1
            mx = (nrm[a][0] + nrm[b][0] + nrm[c][0]) / 3.0
            my = (nrm[a][1] + nrm[b][1] + nrm[c][1]) / 3.0
            mz = (nrm[a][2] + nrm[b][2] + nrm[c][2]) / 3.0
            if g[0] * mx + g[1] * my + g[2] * mz > 0:
                agree += 1
        report["windingAgreementFraction"] = agree / tested if tested else 0.0

        # Boundary/topology preservation (welded by exact position).
        glb_topo, _, _ = strict.topology(pos, tris)
        raw_topo, _, _ = strict.topology(
            [tuple(p) for p in raw_positions], raw_tris)
        report["glbTopology"] = glb_topo
        report["rawTopology"] = raw_topo

        # Texture on flipped faces (unflipped faces: same-oracle control).
        mat = doc["materials"][prim["material"]]
        tex_idx = mat["pbrMetallicRoughness"]["baseColorTexture"]["index"]
        img_idx = doc["textures"][tex_idx]["source"]
        png = strict.buffer_view_bytes(doc, bin_data, doc["images"][img_idx]["bufferView"])
        info, pixels, channels = strict.decode_png(png)
        w, h = info["width"], info["height"]
        lin = [strict.srgb8_to_linear(v) for v in range(256)]

        def bilinear(u, v):
            gx = u * w - 0.5
            gy = v * h - 0.5
            x0 = math.floor(gx)
            y0 = math.floor(gy)
            fx = gx - x0
            fy = gy - y0
            out = [0.0, 0.0, 0.0]
            for dy, wy in ((0, 1.0 - fy), (1, fy)):
                yy = min(h - 1, max(0, y0 + dy))
                for dx, wx in ((0, 1.0 - fx), (1, fx)):
                    xx = min(w - 1, max(0, x0 + dx))
                    at = (yy * w + xx) * channels
                    wgt = wx * wy
                    for c in range(3):
                        out[c] += wgt * lin[pixels[at + c]]
            return out

        def face_texture_error(face):
            key = tuple(sorted(pos_key(raw_positions, raw_tris[face])))
            gtri = glb_by_set[key][0]
            cu = sum(uv[i][0] for i in gtri) / 3.0
            cv = sum(uv[i][1] for i in gtri) / 3.0
            expected = control_pattern_uv(cu, cv)
            sampled = bilinear(cu, cv)
            return max(abs(expected[c] - sampled[c]) for c in range(3))

        flipped_errs = [face_texture_error(f) for f in sorted(flipped)
                        if tuple(sorted(pos_key(raw_positions, raw_tris[f]))) in glb_by_set]
        unflipped_errs = [face_texture_error(f) for f in range(len(raw_tris))
                          if f not in flipped
                          and tuple(sorted(pos_key(raw_positions, raw_tris[f]))) in glb_by_set]
        report["flippedTextureMaxError"] = max(flipped_errs) if flipped_errs else 9.9
        report["flippedTextureMeanError"] = (
            sum(flipped_errs) / len(flipped_errs) if flipped_errs else 9.9)
        report["unflippedTextureMaxError"] = max(unflipped_errs) if unflipped_errs else 9.9
        report["pngWidth"] = w
        report["pngHeight"] = h

        report["ok"] = (
            pos_mismatch == 0 and uv_mismatch == 0 and unmatched == 0
            and repaired_flipped == flipped_total > 0
            and wrong_unflipped == 0
            and report["windingAgreementFraction"] == 1.0
            and glb_topo["boundaryEdges"] == raw_topo["boundaryEdges"] > 0
            and glb_topo["nonManifoldEdges"] == 0
            and glb_topo["misorientedEdges"] == 0
            and glb_topo["components"] == 1
            and len(tris) == len(raw_tris)
            and report["primitiveCount"] == 1
            and container["magicOk"] is True and container["version"] == 2
        )
    except Exception as exc:  # noqa: BLE001 - preserved in the report
        errors.append(str(exc))
        report["ok"] = False
    report["errors"] = errors
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(report, fh, indent=1, sort_keys=True)
        fh.write("\n")
    print("W69CONTROLS ok=%s errors=%s" % (
        report.get("ok"), "; ".join(errors) if errors else "none"))
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
