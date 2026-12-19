#!/usr/bin/env python3
"""W68 independent strict GLB + PLY parser (evaluation only, stdlib only).

This parser shares no code with the production GLB writer/reader: it
re-reads the container framing, the glTF JSON, every accessor/bufferView
bound, the POSITION/NORMAL/TEXCOORD_0/index payloads, the material and
texture chain, and the embedded PNG (chunk CRCs plus a from-scratch zlib
PNG decode), then welds duplicated seam vertices by exact position and
re-derives topology (boundary / non-manifold / misoriented edges, Euler,
vertex components, signed volume, winding agreement) from the welded
triangles. It also parses the source binary PLY independently and
re-derives its topology, and checks vertex colours sampled from the
embedded PNG against the W68 world-space RGB pattern reimplemented here
(constants identical to patternRGB in tools/w68_integration/w68_probe.cpp).

Usage:
    python tools/w68_glb_strict.py --glb PATH.glb --ply PATH.ply \
        --scene main,-0.45,0.10,0.00,0.60 ... (see --help; scene parts are
        passed by the evaluator as --main-cx ... or simply rely on the
        spec names w68d1/w68p1 below)

The analytic volume gate uses the two sphere specs (w68d1/w68p1) selected
with --spec. Numbers are always reported; "ok" is this script's own
structural verdict, and the evaluator gates each number separately.
"""
import argparse
import binascii
import json
import math
import struct
import sys
import zlib

SPECS = {
    # name: (main centre, main radius, small centre, small radius)
    "w68d1": ((0.34, 0.30, -0.22), 0.62, (-0.66, -0.38, 0.30), 0.215),
    "w68p1": ((-0.32, -0.28, 0.22), 0.565, (0.62, 0.40, -0.28), 0.195),
}

COMPONENT_SIZES = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}
COMPONENT_FORMATS = {5123: "H", 5125: "I", 5126: "f"}
TYPE_COMPONENTS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def fail(msg):
    raise ValueError(msg)


def parse_glb(data):
    if len(data) < 12:
        fail("file shorter than GLB header")
    magic, version, total = struct.unpack_from("<III", data, 0)
    out = {"magicOk": magic == 0x46546C67, "version": version,
           "declaredLength": total, "fileLength": len(data)}
    if not out["magicOk"]:
        fail("bad magic")
    if version != 2:
        fail(f"unsupported GLB version {version}")
    if total != len(data):
        fail(f"declared length {total} != file length {len(data)}")
    # JSON chunk
    if len(data) < 20:
        fail("missing JSON chunk header")
    jlen, jtype = struct.unpack_from("<II", data, 12)
    if jtype != 0x4E4F534A:
        fail("first chunk is not JSON")
    if jlen % 4 != 0 or 20 + jlen > len(data):
        fail("JSON chunk length out of bounds")
    raw_json = data[20:20 + jlen]
    pad = 0
    body = raw_json
    while body and body[-1:] == b" ":
        body = body[:-1]
        pad += 1
    out["jsonPaddingBytes"] = pad
    out["jsonPaddingAllSpaces"] = all(b == 0x20 for b in raw_json[len(body):])
    doc = json.loads(body.decode("utf-8"))
    # BIN chunk
    off = 20 + jlen
    if off + 8 > len(data):
        fail("missing BIN chunk header")
    blen, btype = struct.unpack_from("<II", data, off)
    if btype != 0x004E4942:
        fail("second chunk is not BIN")
    if blen % 4 != 0 or off + 8 + blen != len(data):
        fail("BIN chunk does not end the file on a 4-byte boundary")
    bin_data = data[off + 8:off + 8 + blen]
    return out, doc, bin_data


def accessor_data(doc, bin_data, index):
    accessors = doc["accessors"]
    if not (0 <= index < len(accessors)):
        fail(f"accessor index {index} out of range")
    acc = accessors[index]
    views = doc["bufferViews"]
    bv_idx = acc["bufferView"]
    if not (0 <= bv_idx < len(views)):
        fail(f"bufferView index {bv_idx} out of range")
    bv = views[bv_idx]
    if bv.get("buffer", 0) != 0:
        fail("only buffer 0 (embedded BIN) is supported here")
    comp_type = acc["componentType"]
    ncomp = TYPE_COMPONENTS[acc["type"]]
    size = COMPONENT_SIZES[comp_type]
    stride = bv.get("byteStride", ncomp * size)
    start = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    count = acc["count"]
    values = []
    fmt = COMPONENT_FORMATS[comp_type]
    for i in range(count):
        at = start + i * stride
        if at + ncomp * size > bv.get("byteOffset", 0) + bv["byteLength"]:
            fail(f"accessor {index} overflows its bufferView at element {i}")
        if at + ncomp * size > len(bin_data):
            fail(f"accessor {index} overflows the BIN chunk at element {i}")
        values.append(struct.unpack_from("<" + fmt * ncomp, bin_data, at))
    return acc, values


def buffer_view_bytes(doc, bin_data, index):
    bv = doc["bufferViews"][index]
    start = bv.get("byteOffset", 0)
    if start + bv["byteLength"] > len(bin_data):
        fail(f"bufferView {index} overflows the BIN chunk")
    return bin_data[start:start + bv["byteLength"]]


def decode_png(png):
    """From-scratch PNG decode (8-bit, colour types 2/6, non-interlaced)."""
    if png[:8] != b"\x89PNG\r\n\x1a\n":
        fail("embedded image lacks the PNG signature")
    pos = 8
    idat = bytearray()
    info = {"width": 0, "height": 0, "bitDepth": 0, "colorType": -1,
            "crcOk": True, "chunks": [], "hasSRGBChunk": False,
            "hasGAMAChunk": False}
    seen_iend = False
    while pos + 8 <= len(png):
        length, ctype = struct.unpack_from(">I4s", png, pos)
        if pos + 12 + length > len(png):
            fail(f"PNG chunk {ctype!r} overflows the image bytes")
        payload = png[pos + 8:pos + 8 + length]
        stored_crc, = struct.unpack_from(">I", png, pos + 8 + length)
        if binascii.crc32(ctype + payload) & 0xFFFFFFFF != stored_crc:
            info["crcOk"] = False
        name = ctype.decode("ascii", "replace")
        info["chunks"].append(name)
        if name == "sRGB":
            info["hasSRGBChunk"] = True
        if name == "gAMA":
            info["hasGAMAChunk"] = True
        if name == "IHDR":
            (info["width"], info["height"], info["bitDepth"], info["colorType"],
             comp, filt, inter) = struct.unpack_from(">IIBBBBB", payload, 0)
            info["compression"] = comp
            info["filterMethod"] = filt
            info["interlace"] = inter
        elif name == "IDAT":
            idat.extend(payload)
        elif name == "IEND":
            seen_iend = True
        pos += 12 + length
    if not seen_iend:
        fail("PNG has no IEND chunk")
    if info["bitDepth"] != 8 or info["colorType"] not in (2, 6) or info["interlace"] != 0:
        fail(f"unsupported PNG encoding bitDepth={info['bitDepth']} "
             f"colorType={info['colorType']} interlace={info['interlace']}")
    channels = 3 if info["colorType"] == 2 else 4
    raw = zlib.decompress(bytes(idat))
    w, h = info["width"], info["height"]
    stride = w * channels
    pixels = bytearray(w * h * channels)
    prev = bytearray(stride)
    p = 0
    for y in range(h):
        ftype = raw[p]
        p += 1
        row = bytearray(raw[p:p + stride])
        p += stride
        if ftype == 1:
            for i in range(channels, stride):
                row[i] = (row[i] + row[i - channels]) & 0xFF
        elif ftype == 2:
            for i in range(stride):
                row[i] = (row[i] + prev[i]) & 0xFF
        elif ftype == 3:
            for i in range(stride):
                a = row[i - channels] if i >= channels else 0
                row[i] = (row[i] + ((a + prev[i]) >> 1)) & 0xFF
        elif ftype == 4:
            for i in range(stride):
                a = row[i - channels] if i >= channels else 0
                b = prev[i]
                c = prev[i - channels] if i >= channels else 0
                pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                pred = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                row[i] = (row[i] + pred) & 0xFF
        elif ftype != 0:
            fail(f"unsupported PNG filter {ftype}")
        pixels[y * stride:(y + 1) * stride] = row
        prev = row
    return info, bytes(pixels), channels


def pattern_rgb(x, y, z):
    """Reimplementation of patternRGB in w68_probe.cpp (same constants)."""
    pi = math.pi

    def clamp01(v):
        return min(0.97, max(0.03, v))

    def parity(a, b):
        s = math.floor(a) + math.floor(b)
        return 0.12 if s % 2 == 0 else -0.12

    r = 0.51 + 0.30 * math.sin(2 * pi * (1.7 * x - 0.9 * y + 1.6 * z) + 1.1) * \
        math.cos(2 * pi * (-0.6 * x + 1.4 * y + 0.5 * z))
    g = 0.49 + 0.30 * math.sin(2 * pi * (0.8 * x + 1.9 * y - 1.5 * z) + 2.6) * \
        math.cos(2 * pi * (1.8 * x + 0.4 * y - 0.9 * z))
    b = 0.53 + 0.30 * math.sin(2 * pi * (-1.2 * x + 0.7 * y + 1.8 * z) + 0.2) * \
        math.cos(2 * pi * (0.5 * x - 1.7 * y + 1.3 * z))
    r += parity(x * 7.0, y * 7.0)
    g += parity(y * 7.0, z * 7.0)
    b += parity(z * 7.0, x * 7.0)
    return clamp01(r), clamp01(g), clamp01(b)


def srgb8_to_linear(v):
    c = v / 255.0
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def topology(positions, triangles):
    """Weld by exact position; derive edge/topology counts over welds."""
    weld = {}
    welded = []
    for p in positions:
        key = (p[0], p[1], p[2])
        idx = weld.get(key)
        if idx is None:
            idx = len(weld)
            weld[key] = idx
        welded.append(idx)
    wtris = [(weld[(positions[a][0], positions[a][1], positions[a][2])],
              weld[(positions[b][0], positions[b][1], positions[b][2])],
              weld[(positions[c][0], positions[c][1], positions[c][2])])
             for a, b, c in triangles]
    directed = {}
    undirected = {}
    for a, b, c in wtris:
        for u, v in ((a, b), (b, c), (c, a)):
            directed[(u, v)] = directed.get((u, v), 0) + 1
            key = (u, v) if u < v else (v, u)
            undirected[key] = undirected.get(key, 0) + 1
    boundary = sum(1 for n in undirected.values() if n == 1)
    nonmanifold = sum(1 for n in undirected.values() if n > 2)
    misoriented = 0
    for (u, v), n in undirected.items():
        # Consistent orientation traverses a 2-incident edge once each way;
        # misoriented means both triangles traverse it the same way (2, 0).
        if n == 2 and (directed.get((u, v), 0) == 2 or directed.get((v, u), 0) == 2):
            misoriented += 1
    # Vertex components (union-find over welded vertices used by triangles).
    parent = list(range(len(weld)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    used = set()
    for a, b, c in wtris:
        used.update((a, b, c))
        union(a, b)
        union(b, c)
    comp_faces = {}
    for a, b, c in wtris:
        root = find(a)
        comp_faces[root] = comp_faces.get(root, 0) + 1
    sizes = sorted(comp_faces.values(), reverse=True)
    volume = 0.0
    wpos = [None] * len(weld)
    for key, idx in weld.items():
        wpos[idx] = key
    degenerate = 0
    for a, b, c in wtris:
        if a == b or b == c or a == c:
            degenerate += 1
            continue
        ax, ay, az = wpos[a]
        bx, by, bz = wpos[b]
        cx, cy, cz = wpos[c]
        volume += (ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) +
                   az * (bx * cy - by * cx)) / 6.0
    return {
        "weldedVertices": len(weld),
        "duplicateVertices": len(positions) - len(weld),
        "weldedTriangles": len(wtris),
        "degenerateWeldedTriangles": degenerate,
        "edges": len(undirected),
        "boundaryEdges": boundary,
        "nonManifoldEdges": nonmanifold,
        "misorientedEdges": misoriented,
        "eulerCharacteristic": len(weld) - len(undirected) + len(wtris),
        "components": len(sizes),
        "componentFaceSizes": sizes,
        "largestComponentFaces": sizes[0] if sizes else 0,
        "smallestComponentFaces": sizes[-1] if sizes else 0,
        "signedVolume": volume,
    }, wtris, wpos


def parse_ply(path):
    data = open(path, "rb").read()
    marker = data.index(b"end_header\n") + len(b"end_header\n")
    header = data[:marker].decode("ascii")
    lines = header.splitlines()
    nv = nf = 0
    props = []
    in_vertex = False
    for ln in lines:
        parts = ln.split()
        if not parts:
            continue
        if parts[0] == "element":
            if parts[1] == "vertex":
                nv = int(parts[2])
                in_vertex = True
            elif parts[1] == "face":
                nf = int(parts[2])
                in_vertex = False
        elif parts[0] == "property" and in_vertex:
            props.append(parts[-1])
    # Production writer: float x y z nx ny nz confidence per vertex.
    if props != ["x", "y", "z", "nx", "ny", "nz", "confidence"]:
        fail(f"unexpected PLY vertex properties {props}")
    vsize = 7 * 4
    faces_off = marker + nv * vsize
    positions = []
    for i in range(nv):
        x, y, z = struct.unpack_from("<fff", data, marker + i * vsize)
        positions.append((x, y, z))
    triangles = []
    off = faces_off
    for _ in range(nf):
        count, = struct.unpack_from("<B", data, off)
        off += 1
        if count != 3:
            fail(f"PLY face with {count} corners is not a triangle")
        a, b, c = struct.unpack_from("<III", data, off)
        off += 12
        triangles.append((a, b, c))
    topo, _, _ = topology(positions, triangles)
    return {"vertices": nv, "triangles": nf, "positions": positions,
            "indices": [i for t in triangles for i in t],
            "topology": topo}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glb", required=True)
    ap.add_argument("--ply", required=True)
    ap.add_argument("--spec", required=True, choices=sorted(SPECS))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    errors = []
    report = {"glb": args.glb, "ply": args.ply, "spec": args.spec}
    try:
        data = open(args.glb, "rb").read()
        report["glbBytes"] = len(data)
        container, doc, bin_data = parse_glb(data)
        report["container"] = container
        report["generator"] = doc.get("asset", {}).get("generator")
        report["assetVersion"] = doc.get("asset", {}).get("version")
        report["assetExtras"] = doc.get("asset", {}).get("extras", {})
        meshes = doc.get("meshes", [])
        if len(meshes) != 1:
            fail(f"expected exactly 1 mesh, got {len(meshes)}")
        prims = meshes[0].get("primitives", [])
        if len(prims) != 1:
            fail(f"expected exactly 1 primitive, got {len(prims)}")
        prim = prims[0]
        report["primitiveMode"] = prim.get("mode", 4)
        report["materialIndex"] = prim.get("material", -1)
        attrs = prim["attributes"]
        _, pos = accessor_data(doc, bin_data, attrs["POSITION"])
        _, nrm = accessor_data(doc, bin_data, attrs["NORMAL"])
        _, uv = accessor_data(doc, bin_data, attrs["TEXCOORD_0"])
        idx_acc, idx_vals = accessor_data(doc, bin_data, prim["indices"])
        indices = [v[0] for v in idx_vals]
        report["vertices"] = len(pos)
        report["indexCount"] = len(indices)
        report["triangles"] = len(indices) // 3
        report["indexComponentType"] = idx_acc["componentType"]
        pos_acc = doc["accessors"][attrs["POSITION"]]
        comp_min = [min(p[i] for p in pos) for i in range(3)]
        comp_max = [max(p[i] for p in pos) for i in range(3)]
        report["positionMin"] = comp_min
        report["positionMax"] = comp_max
        report["positionMinMaxError"] = max(
            max(abs(a - b) for a, b in zip(comp_min, pos_acc["min"])),
            max(abs(a - b) for a, b in zip(comp_max, pos_acc["max"])))
        report["indexOutOfRange"] = sum(1 for i in indices if not (0 <= i < len(pos)))
        report["indexCountMod3"] = len(indices) % 3
        degen = sum(1 for t in range(0, len(indices) - 2, 3)
                    if len({indices[t], indices[t + 1], indices[t + 2]}) < 3)
        report["degenerateIndexTriangles"] = degen
        nonfinite = 0
        for arr in (pos, nrm, uv):
            for v in arr:
                if not all(math.isfinite(c) for c in v):
                    nonfinite += 1
        report["nonFiniteVertexValues"] = nonfinite
        report["uvOutOfRange"] = sum(1 for u, v in uv if not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0))
        report["maxNormalError"] = max(
            (abs(1.0 - math.sqrt(n[0] ** 2 + n[1] ** 2 + n[2] ** 2)) for n in nrm), default=0.0)
        # Winding agreement: geometric face normal vs mean vertex normal.
        agree = 0
        tested = 0
        for t in range(0, len(indices) - 2, 3):
            a, b, c = indices[t], indices[t + 1], indices[t + 2]
            if max(a, b, c) >= len(pos):
                continue
            pa, pb, pc = pos[a], pos[b], pos[c]
            ux, uy, uz = pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]
            vx, vy, vz = pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]
            gx, gy, gz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
            gl = math.sqrt(gx * gx + gy * gy + gz * gz)
            if gl <= 1e-20:
                continue
            mx = (nrm[a][0] + nrm[b][0] + nrm[c][0]) / 3.0
            my = (nrm[a][1] + nrm[b][1] + nrm[c][1]) / 3.0
            mz = (nrm[a][2] + nrm[b][2] + nrm[c][2]) / 3.0
            tested += 1
            if gx * mx + gy * my + gz * mz > 0:
                agree += 1
        report["windingTestedTriangles"] = tested
        report["windingAgreementFraction"] = agree / tested if tested else 0.0
        # Material / texture chain.
        materials = doc.get("materials", [])
        report["materialCount"] = len(materials)
        mat = materials[prim["material"]] if 0 <= prim.get("material", -1) < len(materials) else {}
        report["material"] = mat
        tex_idx = mat.get("pbrMetallicRoughness", {}).get("baseColorTexture", {}).get("index", -1)
        report["baseColorTextureIndex"] = tex_idx
        textures = doc.get("textures", [])
        images = doc.get("images", [])
        samplers = doc.get("samplers", [])
        if tex_idx is not None and tex_idx >= 0 and tex_idx < len(textures):
            tex = textures[tex_idx]
            report["textureSamplerIndex"] = tex.get("sampler", -1)
            if 0 <= tex.get("sampler", -1) < len(samplers):
                report["sampler"] = samplers[tex["sampler"]]
            img_idx = tex.get("source", -1)
            report["imageIndex"] = img_idx
            if 0 <= img_idx < len(images):
                img = images[img_idx]
                report["imageMimeType"] = img.get("mimeType")
                if "bufferView" in img:
                    png = buffer_view_bytes(doc, bin_data, img["bufferView"])
                    report["pngBytes"] = len(png)
                    info, pixels, channels = decode_png(png)
                    report["png"] = info
                    w, h = info["width"], info["height"]
                    total = w * h
                    black = 0
                    colors = set()
                    sums = [0.0, 0.0, 0.0]
                    for i in range(total):
                        r, g, b = pixels[i * channels], pixels[i * channels + 1], pixels[i * channels + 2]
                        if r == 0 and g == 0 and b == 0:
                            black += 1
                        colors.add((r << 16) | (g << 8) | b)
                        sums[0] += r
                        sums[1] += g
                        sums[2] += b
                    means = [s / total for s in sums]
                    report["pngBlackFraction"] = black / total if total else 1.0
                    report["pngUniqueColors"] = len(colors)
                    report["pngChannelStdMin"] = min(
                        math.sqrt(sum((pixels[i * channels + c] - means[c]) ** 2
                                      for i in range(total)) / total)
                        for c in range(3)) if total else 0.0
                    # Vertex colour fidelity vs the W68 pattern. Hole
                    # vertices are counted by the writer's texelUnder rule
                    # (nearest texel floor(u*W) is black); the colour error
                    # uses bilinear sampling at the vertex UV in linear
                    # light, which is how a consumer (and the production
                    # renderer's sampleAtlasBilinear) reads the atlas.
                    lin = [srgb8_to_linear(v) for v in range(256)]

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

                    errs = []
                    hole_vertices = 0
                    for vi, (u, v) in enumerate(uv):
                        px = min(w - 1, max(0, int(u * w)))
                        py = min(h - 1, max(0, int(v * h)))
                        at = (py * w + px) * channels
                        if pixels[at] == 0 and pixels[at + 1] == 0 and pixels[at + 2] == 0:
                            hole_vertices += 1
                            continue
                        pr, pg, pb = pattern_rgb(pos[vi][0], pos[vi][1], pos[vi][2])
                        sr, sg, sb = bilinear(u, v)
                        errs.append(max(abs(sr - pr), abs(sg - pg), abs(sb - pb)))
                    errs.sort()
                    report["vertexHoleTexelCount"] = hole_vertices
                    if errs:
                        report["vertexPatternMeanAbsMaxChannelError"] = sum(errs) / len(errs)
                        report["vertexPatternMedianAbsMaxChannelError"] = errs[len(errs) // 2]
                        report["vertexPatternP95AbsMaxChannelError"] = errs[int(0.95 * (len(errs) - 1))]
                        report["vertexPatternFracErrorLt015"] = \
                            sum(1 for e in errs if e < 0.15) / len(errs)
                    else:
                        report["vertexPatternMeanAbsMaxChannelError"] = 9.9
                        report["vertexPatternMedianAbsMaxChannelError"] = 9.9
                        report["vertexPatternP95AbsMaxChannelError"] = 9.9
                        report["vertexPatternFracErrorLt015"] = 0.0
        tris = [(indices[t], indices[t + 1], indices[t + 2])
                for t in range(0, len(indices) - 2, 3)]
        topo, _, _ = topology(pos, tris)
        report["glbTopology"] = topo
        ply = parse_ply(args.ply)
        report["plyVertices"] = ply["vertices"]
        report["plyTriangles"] = ply["triangles"]
        report["plyTopology"] = ply["topology"]
        # Analytic volume of the spec (two disjoint spheres).
        _, rm, _, rs = SPECS[args.spec]
        analytic = 4.0 / 3.0 * math.pi * (rm ** 3 + rs ** 3)
        report["analyticVolume"] = analytic
        report["volumeRelativeErrorVsAnalytic"] = \
            abs(topo["signedVolume"] - analytic) / analytic
        report["ok"] = True
    except Exception as exc:  # noqa: BLE001 - preserved in the report
        errors.append(str(exc))
        report["ok"] = False
    report["errors"] = errors
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(report, fh, indent=1, sort_keys=True)
        fh.write("\n")
    print("W68STRICT ok=%s errors=%s" % (report.get("ok"),
          "; ".join(errors) if errors else "none"))
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
