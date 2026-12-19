#!/usr/bin/env python3
"""D1 oracle diagnostic: replace depths in copies of the binary's own depth
artifacts with exact analytic sphere depths (valid inside the silhouette,
invalid outside), recomputing the FNV-1a payload checksum so the production
artifact reader accepts them. The oracle depths are then fused+extracted by
the production tool (arcmesh_fuse_depth_dir). Never presented as a
reconstruction result; it isolates fusion/extraction only.

Usage: python make_oracle_depths.py <A1-run-dir> <out-depth-dir>
"""
import struct, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from run_cpu_usability import read_depth_artifact, true_depths

# magic4+ver4 + viewId8 + camera(id8,w4,h4,model4, 9 doubles, rot 9 doubles, trans 3 doubles, calibVer8)
# + scale/min/max(3 doubles) + range1 + count8 = 245 (stage_artifacts.h writeDepth/writeCamera)
HEADER_LEN = 245

def fnv1a(data: bytes) -> int:
    h = 14695981039346656037
    for b in data:
        h ^= b
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h

def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    dt = np.dtype([("depth","<f8"),("inv","<f8"),("cost","<f8"),("second","<f8"),
                   ("plane","<u4"),("support","<u4"),("valid","u1")], align=False)
    for path in sorted((src/"depth").glob("*.depth")):
        cam = read_depth_artifact(path)
        raw = path.read_bytes()
        assert len(raw) == HEADER_LEN + cam["width"]*cam["height"]*dt.itemsize + 8, (path, len(raw))
        # sanity: stored checksum matches payload fnv
        payload0 = raw[HEADER_LEN:-8]
        stored, = struct.unpack_from("<Q", raw, len(raw)-8)
        assert fnv1a(payload0) == stored, f"checksum mismatch on {path}"
        td = true_depths("sphere", cam, cam["width"], cam["height"])
        arr = np.zeros(cam["width"]*cam["height"], dtype=dt)
        inside = np.isfinite(td)
        arr["depth"] = np.where(inside, td, 0.0)
        arr["inv"] = np.where(inside & (td>0), 1.0/np.where(td>0,td,1.0), 0.0)
        arr["cost"] = 0.0; arr["second"] = 1.0; arr["plane"] = 0; arr["support"] = 2
        arr["valid"] = inside.astype(np.uint8)
        payload = arr.tobytes()
        (out/path.name).write_bytes(raw[:HEADER_LEN] + payload + struct.pack("<Q", fnv1a(payload)))
        print(path.name, "inside", int(inside.sum()), "/", len(td))
    print("wrote", out)

if __name__ == "__main__":
    main()
