#!/usr/bin/env python3
"""W94 independent strict GLB analyzer (evaluation only).

Parses GLBs from scratch with strict framing checks (magic/version/length,
chunk bounds and padding, duplicate-key-free JSON, accessor bounds) and
reports, per primitive: component types, vertex/index counts, referenced
maximum, reserved-value count/first element (UINT16 65535, UINT32
4294967295) and an FNV-1a hash of the flat index stream matching the
production probe's reader hash. Also provides byte-patch helpers for the
handcrafted validator/reader patch cases.

Nothing here imports a production parser; numpy is used only for array
handling of already-bound-checked accessor payloads.
"""

import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np

UINT16 = 5123
UINT32 = 5125
FLOAT = 5126
_RESERVED = {UINT16: 65535, UINT32: 4294967295}
_COMP_SIZE = {UINT16: 2, UINT32: 4, FLOAT: 4}


def _no_duplicate_keys(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key {key!r}")
        out[key] = value
    return out


def _reject_constant(token):
    raise ValueError(f"non-strict JSON constant {token}")


def strict_json_loads(text):
    return json.loads(text, parse_constant=_reject_constant,
                      object_pairs_hook=_no_duplicate_keys)


def fnv1a_indices(indices):
    """FNV-1a 64 over each index as four little-endian bytes (probe match)."""
    h = 1469598103934665603
    arr = np.ascontiguousarray(indices, dtype="<u4")
    for b in arr.tobytes():
        h ^= b
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


def parse_glb(path):
    data = Path(path).read_bytes()
    if len(data) < 12 or data[:4] != b"glTF":
        raise ValueError("bad magic")
    version, declared = struct.unpack_from("<II", data, 4)
    if version != 2:
        raise ValueError(f"bad container version {version}")
    if declared != len(data):
        raise ValueError(f"header length {declared} != file size {len(data)}")
    off = 12
    chunks = []
    while off < len(data):
        if off + 8 > len(data):
            raise ValueError("truncated chunk header")
        clen, ctype = struct.unpack_from("<I4s", data, off)
        if clen % 4 != 0:
            raise ValueError(f"chunk length {clen} not a multiple of 4")
        if off + 8 + clen > len(data):
            raise ValueError("chunk overruns file")
        chunks.append((ctype, off + 8, clen))
        off += 8 + clen
    if off != len(data):
        raise ValueError("trailing bytes after last chunk")
    if len(chunks) != 2 or chunks[0][0] != b"JSON" or chunks[1][0] != b"BIN\x00":
        raise ValueError(f"expected exactly JSON+BIN chunks, got {[c[0] for c in chunks]}")
    _, jstart, jlen = chunks[0]
    _, bstart, blen = chunks[1]
    raw_json = data[jstart:jstart + jlen]
    text = raw_json.decode("utf-8")
    doc = strict_json_loads(text)
    # JSON padding: spaces, at most 3 (decoder consumed the value; emulate by
    # checking the tail after the final closing brace).
    stripped = text.rstrip(" ")
    if jlen - len(stripped.encode("utf-8")) > 3:
        raise ValueError("JSON padding longer than 3")
    if set(text[len(stripped):]) - {" "}:
        raise ValueError("non-space JSON padding")
    bin_bytes = data[bstart:bstart + blen]
    buffer_len = doc["buffers"][0]["byteLength"]
    if buffer_len > blen or blen - buffer_len > 3:
        raise ValueError("buffer byteLength/padding inconsistent with BIN chunk")
    if any(b != 0 for b in bin_bytes[buffer_len:]):
        raise ValueError("non-zero BIN padding")

    views = doc["bufferViews"]
    accessors = doc["accessors"]

    def accessor_payload(acc_idx):
        acc = accessors[acc_idx]
        comp = acc["componentType"]
        csize = _COMP_SIZE.get(comp)
        if csize is None:
            raise ValueError(f"unsupported componentType {comp}")
        ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}.get(acc["type"])
        if ncomp is None:
            raise ValueError(f"unsupported accessor type {acc['type']}")
        view = views[acc["bufferView"]]
        stride = view.get("byteStride", csize * ncomp)
        acc_off = acc.get("byteOffset", 0)
        start = view.get("byteOffset", 0) + acc_off
        count = acc["count"]
        need = 0 if count == 0 else (count - 1) * stride + csize * ncomp
        if acc_off < 0 or acc_off + need > view["byteLength"]:
            raise ValueError(f"accessor {acc_idx} overflows bufferView")
        dtype = {FLOAT: "<f4", UINT16: "<u2", UINT32: "<u4"}[comp]
        out = np.empty((count, ncomp), dtype=dtype)
        elem = np.dtype(dtype)
        for i in range(count):
            vals = np.frombuffer(bin_bytes, dtype=elem, count=ncomp,
                                  offset=start + i * stride)
            out[i] = vals
        return {"componentType": comp, "count": int(count), "data": out}

    prims = []
    for prim in doc["meshes"][0]["primitives"]:
        entry = {"material": prim.get("material"), "mode": prim.get("mode", 4),
                 "attributes": {}}
        for name, acc_idx in prim["attributes"].items():
            entry["attributes"][name] = accessor_payload(acc_idx)
        if "indices" in prim:
            idx = accessor_payload(prim["indices"])
            entry["indices"] = idx["data"].reshape(-1).astype(np.int64)
            entry["indexComponentType"] = idx["componentType"]
        else:
            entry["indices"] = None
            entry["indexComponentType"] = None
        prims.append(entry)
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
            "json": doc, "prims": prims, "bin": bin_bytes}


def prim_summary(glb, prim_index=0):
    prim = glb["prims"][prim_index]
    comp = prim["indexComponentType"]
    flat = prim["indices"]
    reserved_value = _RESERVED.get(comp)
    positions = [i for i, v in enumerate(flat.tolist()) if v == reserved_value] \
        if reserved_value is not None and flat is not None else []
    return {
        "componentType": comp,
        "indicesUint16": comp == UINT16,
        "vertexCount": int(prim["attributes"]["POSITION"]["count"]),
        "indexCount": int(len(flat)) if flat is not None else 0,
        "triangles": int(len(flat) // 3) if flat is not None else 0,
        "referencedMax": int(flat.max()) if flat is not None and len(flat) else -1,
        "reservedCount": len(positions),
        "reservedFirstElement": positions[0] if positions else None,
        "indexHash": fnv1a_indices(flat.astype("<u4")) if flat is not None else None,
        "indices": flat,
    }


def fill_summary(glb):
    if len(glb["prims"]) < 2:
        return None
    prim = glb["prims"][1]
    flat = prim["indices"]
    return {
        "componentType": prim["indexComponentType"],
        "vertexCount": int(prim["attributes"]["POSITION"]["count"]),
        "triangles": int(len(flat) // 3),
        "referencedMax": int(flat.max()) if len(flat) else -1,
        "material": prim["material"],
        "indices": flat,
    }


# ------------------------------------------------------------------- patching

def _chunk_offsets(data):
    if data[:4] != b"glTF":
        raise ValueError("not a GLB")
    off = 12
    js = bin_start = None
    jstart = jlen = None
    while off < len(data):
        clen, ctype = struct.unpack_from("<I4s", data, off)
        if ctype == b"JSON":
            js = data[off + 8:off + 8 + clen]
            jstart, jlen = off + 8, clen
        elif ctype == b"BIN\x00":
            bin_start = off + 8
        off += 8 + clen
    if js is None or bin_start is None:
        raise ValueError("missing JSON/BIN chunk")
    return strict_json_loads(js.decode("utf-8")), bin_start, jstart, jlen


def _prim_accessor_offset(data, prim_index):
    doc, bin_start, _, _ = _chunk_offsets(bytes(data))
    acc_idx = doc["meshes"][0]["primitives"][prim_index]["indices"]
    acc = doc["accessors"][acc_idx]
    view = doc["bufferViews"][acc["bufferView"]]
    rel = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
    return bin_start + rel, acc["componentType"], acc["count"]


def patch_index(glb_in, glb_out, prim_index, element_index, value):
    """Copy glb_in to glb_out with one prim index element rewritten."""
    data = bytearray(Path(glb_in).read_bytes())
    base_off, comp, count = _prim_accessor_offset(data, prim_index)
    if not (0 <= element_index < count):
        raise ValueError(f"element {element_index} outside index count {count}")
    if comp == UINT16:
        if not (0 <= value <= 65535):
            raise ValueError("uint16 patch value out of range")
        elem = struct.pack("<H", value)
    elif comp == UINT32:
        elem = struct.pack("<I", value)
    else:
        raise ValueError(f"unexpected index componentType {comp}")
    pos = base_off + element_index * len(elem)
    old = struct.unpack_from("<H" if comp == UINT16 else "<I", bytes(data), pos)[0]
    data[pos:pos + len(elem)] = elem
    out = Path(glb_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(bytes(data))
    return {"offset": int(pos), "componentType": int(comp), "count": int(count),
            "element": int(element_index), "oldValue": int(old), "newValue": int(value)}


def patch_component_type(glb_in, glb_out, accessor_index, new_component_type):
    """Rewrite an accessor's componentType digits in place (same 4-digit width)."""
    data = bytearray(Path(glb_in).read_bytes())
    doc, bin_start, jstart, jlen = _chunk_offsets(bytes(data))
    acc = doc["accessors"][accessor_index]
    old = acc["componentType"]
    needle = ('"bufferView":%d,"componentType":%d' % (acc["bufferView"], old)).encode()
    pos = bytes(data).find(needle)
    if pos < 0:
        raise ValueError(f"accessor {accessor_index} fragment {needle!r} not found verbatim")
    digit_pos = pos + len(needle) - 4
    data[digit_pos:digit_pos + 4] = ("%d" % new_component_type).encode()
    out = Path(glb_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(bytes(data))
    return {"accessor": int(accessor_index), "oldComponentType": int(old),
            "newComponentType": int(new_component_type), "jsonOffset": int(digit_pos)}


def prim_index_accessor(glb, prim_index=0):
    return glb["json"]["meshes"][0]["primitives"][prim_index]["indices"]


if __name__ == "__main__":
    # Tiny smoke entry: summarize one GLB.
    if len(sys.argv) != 2:
        print("usage: python tools/w94_analyze.py FILE.glb")
        raise SystemExit(2)
    glb = parse_glb(sys.argv[1])
    print(json.dumps({str(k): v for k, v in prim_summary(glb).items()
                      if k != "indices"}, indent=1, sort_keys=True))
