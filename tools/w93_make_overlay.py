#!/usr/bin/env python3
"""Generate the ONE isolated W93 glb.cpp overlay (evaluation only).

Reads the production src/geometry/glb.cpp and applies exactly three
asserted single-occurrence replacements:

1. Writer width: the production rule `vertexCount <= 65536` (UINT16
   allowed at vertexCount == 65536, so index 65535 can be emitted)
   becomes a referenced-maximum rule: UINT16 iff the maximum index
   actually referenced by layout.triangles is < 65535. glTF 2.0
   (section 3.7.2) forbids the component-type maximum value in an
   indices accessor (65535 for UINT16 triggers primitive restart).
   Trailing unreferenced atlas vertices therefore do not force
   UINT32, and a referenced 65535 always selects UINT32.

2. Validator capacity: the production early rejection
   `UINT16 && vertexCount > 65536` is removed. Capacity is judged by
   the index values actually present (rule 3) plus the existing
   index < vertexCount range check, matching the specification:
   a UINT16 accessor may address a subset of a larger vertex array
   provided no value is 65535 or out of range.

3. Validator reserved values: inside the existing all-indices loop
   (which already runs over every element, unlike the first-64
   winding check), reject the first UINT16 value 65535 and the
   first UINT32 value 4294967295 with a reserved-value error.

No other byte of the production TU changes. The generated file is
written only where --out points (the W93 build scratch), never into
the repository production tree. Run at CMake configure time by
tools/w93_integration/CMakeLists.txt.
"""

import argparse
import hashlib
import sys
from pathlib import Path

WRITER_OLD = "    const bool indicesUint16 = vertexCount <= 65536;\n"
WRITER_NEW = (
    "    std::uint32_t maxReferencedIndex = 0;\n"
    "    for (const auto& triangle : layout.triangles) {\n"
    "        for (const auto corner : triangle) {\n"
    "            maxReferencedIndex = std::max(maxReferencedIndex, corner);\n"
    "        }\n"
    "    }\n"
    "    // glTF 2.0: an indices accessor MUST NOT contain the component type's\n"
    "    // maximum value (65535 for UINT16 triggers primitive restart). Width\n"
    "    // follows the actual referenced maximum, not atlas capacity, so\n"
    "    // trailing unreferenced vertices do not force UINT32.\n"
    "    const bool indicesUint16 = maxReferencedIndex < 65535u;\n"
)

CAPACITY_OLD = (
    "    if (mesh.indices.componentType == kComponentUint16 && vertexCount > 65536) {\n"
    "        result.errors.push_back(\"UINT16 indices cannot address \" + std::to_string(vertexCount) +\n"
    "                                \" vertices\");\n"
    "        return result;\n"
    "    }\n"
)
CAPACITY_NEW = (
    "    // UINT16 capacity is judged by the index values below (reserved 65535\n"
    "    // and the index < vertexCount range check), not by POSITION count\n"
    "    // alone: a UINT16 accessor may address a subset of a larger vertex\n"
    "    // array as long as no value is 65535 or out of range.\n"
)

RESERVED_OLD = (
    "        indices[index] = mesh.indices.componentType == kComponentUint16 ? readU16(element)\n"
    "                                                                       : readU32(element);\n"
    "        if (indices[index] >= vertexCount) {\n"
)
RESERVED_NEW = (
    "        indices[index] = mesh.indices.componentType == kComponentUint16 ? readU16(element)\n"
    "                                                                       : readU32(element);\n"
    "        // glTF 2.0: indices accessors MUST NOT contain the component type's\n"
    "        // maximum value. This scan covers every element (unlike the\n"
    "        // first-64 winding check below), so a reserved value beyond slot\n"
    "        // 64 is still rejected.\n"
    "        if (mesh.indices.componentType == kComponentUint16 && indices[index] == 65535u) {\n"
    "            result.errors.push_back(\"index 65535 at element \" +\n"
    "                                    std::to_string(index) +\n"
    "                                    \" is the reserved UINT16 primitive-restart value \"\n"
    "                                    \"(glTF indices accessors MUST NOT contain 65535)\");\n"
    "            return result;\n"
    "        }\n"
    "        if (mesh.indices.componentType == kComponentUint32 &&\n"
    "            indices[index] == 4294967295u) {\n"
    "            result.errors.push_back(\"index 4294967295 at element \" +\n"
    "                                    std::to_string(index) +\n"
    "                                    \" is the reserved UINT32 primitive-restart value \"\n"
    "                                    \"(glTF indices accessors MUST NOT contain 4294967295)\");\n"
    "            return result;\n"
    "        }\n"
    "        if (indices[index] >= vertexCount) {\n"
)

REPLACEMENTS = (
    ("writer_width", WRITER_OLD, WRITER_NEW),
    ("validator_capacity", CAPACITY_OLD, CAPACITY_NEW),
    ("validator_reserved", RESERVED_OLD, RESERVED_NEW),
)


def transform_text(text):
    """Apply the three replacements; raise ValueError unless each hits once."""
    out = text
    for name, old, new in REPLACEMENTS:
        count = out.count(old)
        if count != 1:
            raise ValueError(f"replacement {name}: expected exactly 1 occurrence, found {count}")
        out = out.replace(old, new)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="production src/geometry/glb.cpp")
    ap.add_argument("--out", required=True, help="generated overlay glb.cpp (scratch only)")
    ap.add_argument("--log", default=None, help="optional LF log of hashes/counts")
    args = ap.parse_args()
    src = Path(args.src)
    raw = src.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        print(f"W93OVERLAY source is not UTF-8: {exc}")
        return 2
    if b"\r" in raw:
        print("W93OVERLAY refusing source with CR bytes (expected LF production TU)")
        return 2
    try:
        generated = transform_text(text)
    except ValueError as exc:
        print(f"W93OVERLAY transformation failed: {exc}")
        return 2
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = generated.encode("utf-8")
    out.write_bytes(data)
    sha_src = hashlib.sha256(raw).hexdigest()
    sha_out = hashlib.sha256(data).hexdigest()
    lines = [
        "w93 generated glb overlay",
        f"source={src.as_posix()}",
        f"sourceSha256={sha_src}",
        f"sourceBytes={len(raw)}",
        f"generated={out.as_posix()}",
        f"generatedSha256={sha_out}",
        f"generatedBytes={len(data)}",
        "replacements=writer_width,validator_capacity,validator_reserved (1 each)",
    ]
    if args.log:
        log = Path(args.log)
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"W93OVERLAY wrote {out} srcSha={sha_src} outSha={sha_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
