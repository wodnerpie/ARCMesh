#!/usr/bin/env python3
"""W71 independent oracle (evaluation only, stdlib only).

Re-parses every W71 GLB produced through the ACTUAL
arcmesh::app::surface::exportGlbChecked, without sharing code with
the production exporter. Low-level container/accessor/PNG/topology
decoding is reused from the proven W70 strict parser
(tools/w70_glb_strict.py, imported by path); everything W71-specific
(two-primitive parsing, welded combined topology, per-component
volumes and cross-component checks, observed/fill areas, layout
correspondence, flipped-face texture/winding checks against the
w71_probe raw/layout dumps) is implemented here from the dumps.

Usage:
    python tools/w71_oracle.py --spec w71p1 --cases-json PROBE.json \
        --dir OUTDIR --out ORACLE.json

Numbers are always reported; thresholds are gated by the evaluator
from the frozen config. "ok" is this script's structural verdict.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import pathlib
import struct
from collections import Counter

PHASES = {
    "w71d1": (0.7, 2.1, 4.0),
    "w71p1": (2.9, 0.4, 1.3),
}


def load_strict():
    here = pathlib.Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location(
        "w70_glb_strict", here / "w70_glb_strict.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def f32bits(value):
    return struct.pack("<f", float(value))


def pos_key(pos):
    return tuple(f32bits(c) for c in pos)


def pattern_uv(spec_name, u, v):
    ph_r, ph_g, ph_b = PHASES[spec_name]
    pi = math.pi

    def clamp01(x):
        return min(0.97, max(0.03, x))

    r = 0.24 + 0.46 * u + 0.13 * math.sin(2 * pi * (1.25 * u + 0.65 * v) + ph_r)
    g = 0.22 + 0.42 * v + 0.12 * math.cos(2 * pi * (0.85 * u - 1.45 * v) + ph_g)
    b = 0.80 - 0.40 * u * v + 0.11 * math.sin(2 * pi * (1.90 * v - 0.35 * u) + ph_b)
    return clamp01(r), clamp01(g), clamp01(b)


def geometric_normal(pa, pb, pc):
    ux, uy, uz = pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]
    vx, vy, vz = pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]
    return (uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx)


def tri_area(positions, tri):
    a, b, c = (positions[tri[0]], positions[tri[1]], positions[tri[2]])
    n = geometric_normal(a, b, c)
    return 0.5 * math.sqrt(n[0] ** 2 + n[1] ** 2 + n[2] ** 2)


def winding_agreement(positions, normals, tris):
    agree = 0
    tested = 0
    for a, b, c in tris:
        g = geometric_normal(positions[a], positions[b], positions[c])
        if math.sqrt(g[0] ** 2 + g[1] ** 2 + g[2] ** 2) <= 1e-20:
            continue
        tested += 1
        mx = (normals[a][0] + normals[b][0] + normals[c][0]) / 3.0
        my = (normals[a][1] + normals[b][1] + normals[c][1]) / 3.0
        mz = (normals[a][2] + normals[b][2] + normals[c][2]) / 3.0
        if g[0] * mx + g[1] * my + g[2] * mz > 0:
            agree += 1
    return agree / tested if tested else 0.0


def sha_of_prim0(pos, nrm, uv, indices):
    h = hashlib.sha256()
    for p in pos:
        h.update(struct.pack("<fff", *p))
    for n in nrm:
        h.update(struct.pack("<fff", *n))
    for t in uv:
        h.update(struct.pack("<ff", *t))
    h.update(struct.pack("<%dI" % len(indices), *indices))
    return h.hexdigest()


def parse_policy(strict, spec_name, glb_path, raw, layout, case):
    report = {
        "glb": str(glb_path),
        "parsed": False,
        "errors": [],
    }
    try:
        data = open(glb_path, "rb").read()
        report["fileBytes"] = len(data)
        container, doc, bin_data = strict.parse_glb(data)
        report["container"] = container
        report["generator"] = doc.get("asset", {}).get("generator")
        report["extras"] = doc.get("asset", {}).get("extras", {})
        meshes = doc.get("meshes", [])
        if len(meshes) != 1:
            raise ValueError(f"expected exactly 1 mesh, got {len(meshes)}")
        prims = meshes[0].get("primitives", [])
        report["primitiveCount"] = len(prims)
        report["materials"] = doc.get("materials", [])
        report["materialCount"] = len(doc.get("materials", []))

        raw_positions = [tuple(p) for p in raw["positions"]]
        raw_tris = [tuple(t) for t in raw["triangles"]]
        raw_by_set = {}
        for face, tri in enumerate(raw_tris):
            key = tuple(sorted(pos_key(raw_positions[i]) for i in tri))
            raw_by_set.setdefault(key, []).append(face)
        flipped = set(case["raw"]["flippedFaceIndices"])

        # --- both primitives -------------------------------------------
        prim_data = []
        for pi, prim in enumerate(prims):
            attrs = prim.get("attributes", {})
            _, pos = strict.accessor_data(doc, bin_data, attrs["POSITION"])
            _, nrm = strict.accessor_data(doc, bin_data, attrs["NORMAL"])
            uv = None
            if "TEXCOORD_0" in attrs:
                _, uv = strict.accessor_data(doc, bin_data, attrs["TEXCOORD_0"])
            idx_acc, idx_vals = strict.accessor_data(doc, bin_data, prim["indices"])
            indices = [v[0] for v in idx_vals]
            tris = [(indices[t], indices[t + 1], indices[t + 2])
                    for t in range(0, len(indices) - 2, 3)]
            prim_data.append({
                "index": pi,
                "mode": prim.get("mode", 4),
                "material": prim.get("material", -1),
                "attributes": sorted(attrs.keys()),
                "hasTexcoord0": "TEXCOORD_0" in attrs,
                "vertices": len(pos),
                "triangles": len(tris),
                "indexComponentType": idx_acc["componentType"],
                "indexOutOfRange": sum(1 for i in indices if not (0 <= i < len(pos))),
                "degenerateIndexTriangles": sum(
                    1 for t in tris if len(set(t)) < 3),
                "pos": pos, "nrm": nrm, "uv": uv, "indices": indices, "tris": tris,
            })
        p0 = prim_data[0]
        pos0, tris0 = p0["pos"], p0["tris"]
        report["prim0"] = {k: p0[k] for k in
                           ("index", "mode", "material", "attributes",
                            "hasTexcoord0", "vertices", "triangles",
                            "indexComponentType", "indexOutOfRange",
                            "degenerateIndexTriangles")}
        if len(prim_data) > 1:
            p1 = prim_data[1]
            report["prim1"] = {k: p1[k] for k in
                               ("index", "mode", "material", "attributes",
                                "hasTexcoord0", "vertices", "triangles",
                                "indexComponentType", "indexOutOfRange",
                                "degenerateIndexTriangles")}
        else:
            report["prim1"] = {"present": False, "vertices": 0, "triangles": 0}
        report["prim1Present"] = len(prim_data) > 1

        # POSITION accessor min/max agreement (prim0).
        pos_acc = doc["accessors"][prims[0]["attributes"]["POSITION"]]
        comp_min = [min(p[i] for p in pos0) for i in range(3)]
        comp_max = [max(p[i] for p in pos0) for i in range(3)]
        report["positionMinMaxError"] = max(
            max(abs(a - b) for a, b in zip(comp_min, pos_acc.get("min", comp_min))),
            max(abs(a - b) for a, b in zip(comp_max, pos_acc.get("max", comp_max))))
        report["prim0DataSha256"] = sha_of_prim0(p0["pos"], p0["nrm"], p0["uv"],
                                                 p0["indices"])

        # --- combined geometry -----------------------------------------
        all_pos = list(pos0)
        all_nrm = list(p0["nrm"])
        all_tris = list(tris0)
        if len(prim_data) > 1:
            p1 = prim_data[1]
            off = len(all_pos)
            all_pos += list(p1["pos"])
            all_nrm += list(p1["nrm"])
            all_tris += [(a + off, b + off, c + off) for a, b, c in p1["tris"]]
        topo, wtris, wpos = strict.topology(all_pos, all_tris)
        report["combinedTopology"] = topo
        topo0, _, _ = strict.topology(pos0, tris0)
        report["prim0Topology"] = topo0
        dup_counter = Counter(tuple(sorted(t)) for t in wtris)
        report["combinedDuplicateWeldedTriples"] = sum(
            1 for n in dup_counter.values() if n > 1)
        report["combinedDuplicateExcessFaces"] = sum(
            n - 1 for n in dup_counter.values() if n > 1)
        report["areas"] = {
            "prim0Area": sum(tri_area(pos0, t) for t in tris0),
            "prim1Area": (sum(tri_area(prim_data[1]["pos"], t)
                              for t in prim_data[1]["tris"])
                          if len(prim_data) > 1 else 0.0),
        }
        report["areas"]["combinedArea"] = (report["areas"]["prim0Area"] +
                                           report["areas"]["prim1Area"])
        report["combinedWindingAgreementFraction"] = winding_agreement(
            all_pos, all_nrm, all_tris)
        report["prim0WindingAgreementFraction"] = winding_agreement(
            pos0, p0["nrm"], tris0)

        # Component labels from the raw dump, by exact float32 position.
        comp_of_key = {}
        for idx, comp in enumerate(raw.get("componentOfVertex", [])):
            comp_of_key.setdefault(pos_key(raw_positions[idx]), int(comp))
        cross = 0
        unknown = 0
        comp_volumes = {}
        comp_faces = Counter()
        for tri in wtris:
            labels = []
            for vi in tri:
                labels.append(comp_of_key.get(pos_key(wpos[vi]), -1))
            if any(lb < 0 for lb in labels):
                unknown += 1
                continue
            if len(set(labels)) > 1:
                cross += 1
                continue
            lb = labels[0]
            comp_faces[lb] += 1
            a, b, c = (wpos[tri[0]], wpos[tri[1]], wpos[tri[2]])
            vol = (a[0] * (b[1] * c[2] - b[2] * c[1]) -
                   a[1] * (b[0] * c[2] - b[2] * c[0]) +
                   a[2] * (b[0] * c[1] - b[1] * c[0])) / 6.0
            comp_volumes[lb] = comp_volumes.get(lb, 0.0) + vol
        report["crossComponentTriangles"] = cross
        report["unknownComponentWeldedTriangles"] = unknown
        report["perComponentVolumes"] = {str(k): v for k, v in
                                         sorted(comp_volumes.items())}
        report["perComponentFaceCounts"] = {str(k): v for k, v in
                                            sorted(comp_faces.items())}

        # Fill vertices must come only from the raw boundary loop.
        loop_keys = set(pos_key(raw_positions[i])
                        for i in case["raw"]["boundaryVertexIndices"])
        loop_violations = 0
        if len(prim_data) > 1:
            for a, b, c in prim_data[1]["tris"]:
                for vi in (a, b, c):
                    if pos_key(prim_data[1]["pos"][vi]) not in loop_keys:
                        loop_violations += 1
        report["prim1LoopVertexViolations"] = loop_violations

        # --- exact layout correspondence (prim0) ------------------------
        layout_vertices = layout["vertices"]
        pos_mismatch = 0
        uv_mismatch = 0
        if len(pos0) != len(layout_vertices) or len(p0["uv"]) != len(layout_vertices):
            pos_mismatch = 1 + abs(len(pos0) - len(layout_vertices))
            uv_mismatch = pos_mismatch
        else:
            for i, (source, u, v) in enumerate(layout_vertices):
                if pos_key(pos0[i]) != pos_key(raw_positions[source]):
                    pos_mismatch += 1
                if f32bits(p0["uv"][i][0]) != f32bits(u) or \
                        f32bits(p0["uv"][i][1]) != f32bits(v):
                    uv_mismatch += 1
        report["positionMismatchesVsLayout"] = pos_mismatch
        report["uvMismatchesVsLayout"] = uv_mismatch

        # --- triangle bijection vs raw + winding repair -----------------
        unmatched = 0
        repaired = 0
        flipped_matched = 0
        wrong_unflipped = 0
        unflipped_matched = 0
        glb_by_set = {}
        for tri in tris0:
            key = tuple(sorted(pos_key(pos0[i]) for i in tri))
            glb_by_set.setdefault(key, []).append(tri)
        for key, faces in raw_by_set.items():
            glb_tris = glb_by_set.get(key, [])
            if len(glb_tris) != len(faces):
                unmatched += abs(len(glb_tris) - len(faces))
                continue
            for face, gtri in zip(faces, glb_tris):
                rn = geometric_normal(*[raw_positions[i] for i in raw_tris[face]])
                gn = geometric_normal(*[pos0[i] for i in gtri])
                dot = rn[0] * gn[0] + rn[1] * gn[1] + rn[2] * gn[2]
                if face in flipped:
                    flipped_matched += 1
                    if dot < 0:
                        repaired += 1
                else:
                    unflipped_matched += 1
                    if dot <= 0:
                        wrong_unflipped += 1
        unmatched += sum(len(v) for k, v in glb_by_set.items()
                         if k not in raw_by_set)
        report["prim0TriangleUnmatchedVsRaw"] = unmatched
        report["flippedFacesMatched"] = flipped_matched
        report["flippedFacesRepaired"] = repaired
        report["unflippedFacesMatched"] = unflipped_matched
        report["unflippedFacesWrongDirection"] = wrong_unflipped

        # --- texture -----------------------------------------------------
        mat0 = doc["materials"][p0["material"]]
        tex_idx = mat0["pbrMetallicRoughness"]["baseColorTexture"]["index"]
        img_idx = doc["textures"][tex_idx]["source"]
        png = strict.buffer_view_bytes(doc, bin_data,
                                       doc["images"][img_idx]["bufferView"])
        info, pixels, channels = strict.decode_png(png)
        w, h = info["width"], info["height"]
        report["pngSha256"] = hashlib.sha256(png).hexdigest()
        report["texture"] = {
            "pngBytes": len(png),
            "width": w, "height": h,
            "crcOk": info["crcOk"],
            "hasSRGBChunk": info["hasSRGBChunk"],
            "mimeType": doc["images"][img_idx].get("mimeType"),
        }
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
                    for ch in range(3):
                        out[ch] += wgt * lin[pixels[at + ch]]
            return out

        def face_error(tri):
            cu = sum(p0["uv"][i][0] for i in tri) / 3.0
            cv = sum(p0["uv"][i][1] for i in tri) / 3.0
            expected = pattern_uv(spec_name, cu, cv)
            sampled = bilinear(cu, cv)
            return max(abs(expected[ch] - sampled[ch]) for ch in range(3))

        flipped_errs = []
        unflipped_errs = []
        for tri in tris0:
            key = tuple(sorted(pos_key(pos0[i]) for i in tri))
            faces = raw_by_set.get(key, [])
            err = face_error(tri)
            if len(faces) == 1 and faces[0] in flipped:
                flipped_errs.append(err)
            else:
                unflipped_errs.append(err)
        report["texture"]["maxErrorAll"] = max(flipped_errs + unflipped_errs,
                                               default=9.9)
        report["texture"]["maxErrorFlipped"] = max(flipped_errs) if flipped_errs else 0.0
        report["texture"]["maxErrorUnflipped"] = (max(unflipped_errs)
                                                  if unflipped_errs else 9.9)
        report["texture"]["flippedFacesSampled"] = len(flipped_errs)
        report["texture"]["unflippedFacesSampled"] = len(unflipped_errs)

        # Combined extents (all primitives).
        report["combinedPositionMin"] = [min(p[i] for p in all_pos) for i in range(3)]
        report["combinedPositionMax"] = [max(p[i] for p in all_pos) for i in range(3)]

        report["parsed"] = True
        report["ok"] = (
            container["magicOk"] is True and container["version"] == 2
            and container["declaredLength"] == container["fileLength"]
            and report["positionMinMaxError"] < 1e-6
            and p0["indexOutOfRange"] == 0
            and (not report["prim1Present"]
                 or (prim_data[1]["indexOutOfRange"] == 0
                     and prim_data[1]["indexComponentType"] == 5125
                     and not prim_data[1]["hasTexcoord0"]))
            and pos_mismatch == 0 and uv_mismatch == 0 and unmatched == 0
        )
    except Exception as exc:  # noqa: BLE001 - preserved in the report
        report["errors"].append(str(exc))
        report["parsed"] = False
        report["ok"] = False
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True, choices=sorted(PHASES))
    ap.add_argument("--cases-json", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    strict = load_strict()
    out_dir = pathlib.Path(args.dir)
    probe = json.loads(pathlib.Path(args.cases_json).read_text())
    report = {"spec": args.spec, "cases": [], "errors": []}
    all_ok = True
    for case in probe["cases"]:
        name = case["name"]
        entry = {"name": name}
        try:
            raw = json.loads((out_dir / f"{name}_raw.json").read_text())
            layout = json.loads((out_dir / f"{name}_layout.json").read_text())
            used = set()
            for t in raw["triangles"]:
                used.update(t)
            raw_area = sum(tri_area([tuple(p) for p in raw["positions"]],
                                    tuple(t)) for t in raw["triangles"])
            entry["rawUsedVertices"] = len(used)
            entry["rawAreaFloat32"] = raw_area
            entry["layoutWidth"] = layout["width"]
            entry["layoutHeight"] = layout["height"]
            entry["layoutVertices"] = len(layout["vertices"])
            entry["layoutTriangles"] = len(layout["triangles"])
        except Exception as exc:  # noqa: BLE001
            entry["errors"] = [f"dump load: {exc}"]
            entry["preserve"] = {"parsed": False, "ok": False, "errors": [str(exc)]}
            entry["watertight"] = {"parsed": False, "ok": False, "errors": [str(exc)]}
            report["cases"].append(entry)
            all_ok = False
            continue
        entry["preserve"] = parse_policy(
            strict, args.spec, out_dir / f"{name}_preserve.glb", raw, layout, case)
        if case["expectedWatertightOk"]:
            entry["watertight"] = parse_policy(
                strict, args.spec, out_dir / f"{name}_watertight.glb",
                raw, layout, case)
        else:
            sentinel = out_dir / f"{name}_watertight.glb"
            expected = f"W71-SENTINEL-{name}-{args.spec}\n".encode("utf-8")
            actual = sentinel.read_bytes() if sentinel.is_file() else b""
            entry["watertight"] = {
                "parsed": False,
                "sentinelUnchanged": actual == expected,
                "sentinelBytes": len(actual),
            }
        absent_path = out_dir / f"{name}_watertight_absent.glb"
        entry["absentAttemptFileExists"] = absent_path.is_file()
        report["cases"].append(entry)
        case_ok = entry["preserve"].get("ok") is True
        if case["expectedWatertightOk"]:
            case_ok = case_ok and entry["watertight"].get("ok") is True
        all_ok = all_ok and case_ok
    report["ok"] = all_ok
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(report, fh, indent=1, sort_keys=True)
        fh.write("\n")
    print("W71ORACLE ok=%s cases=%d" % (report["ok"], len(report["cases"])))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
