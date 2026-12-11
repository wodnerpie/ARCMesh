#!/usr/bin/env python3
"""W32 evaluation-only stage attribution for thin-part recall loss and gap
connectivity, on retained completed W30 synthetic positives.

W31 showed that 215/239 thin-gap misses are range-admissible in at least one
view.  That does NOT prove stereo eligibility or downstream failure: a view
in whose range the true depth lies may still have no usable source (its two
nearest-centre sweep sources may not see the point, or may be camera revisits
with zero baseline), the retained depth at that pixel may be missing or on
the wrong surface, the consistency stage may have rejected it, or the TSDF
field near it may carry no extractable supported crossing.  This tool traces
every missed W31-protocol sample (and, for comparison, every covered sample)
through the stages the retained native artifacts actually record:

  visibility (native first-hit raster, W31 protocol)
  -> reference range (depth-range.json, cross-checked vs AMDP headers)
  -> actual source selection (manifest sources vs recomputed nearest-centre)
     and geometric source usability (distinct centre, first-hit visible in
     the source, whole sweep patch in image)
  -> retained depth accuracy in depth/ (sweep), depth-refined/ (PatchMatch)
     and depth-consistent/ (hard consistency output), at the exact pixel,
     with a 3x3 neighbourhood sensitivity for misses
  -> consistency outcome (proven refined->consistent transitions) and a
     validated recomputation of the production votes for missed candidates
  -> TSDF field weight/sign near the sample (field.tsdf, AMTS v1) against
     the extract stage's min-weight sample rule
  -> extraction component-support pruning (extract-support.json: how many
     components/faces were actually removed)
  -> the final mesh (the miss itself; covered/missed at tau)

Proven transitions (a retained artifact differs from its predecessor at the
same pixel/view) are kept separate from proxies (geometric usability, vote
recomputation, TSDF neighbourhood crossings).  Every stage count carries its
denominator; anything not observable in the retained artifacts is reported
as unknown with a bound, never silently attributed.

Gap connectivity is checked on the Sim3-aligned reconstruction against the
actual truth geometry: vertices inside the geometric air gap, triangles
whose interior crosses the gap slab (including triangles with no vertex in
the gap), and true mesh connectivity (a component containing main-shell,
small-shell and gap-crossing triangles).  Triangle crossings alone are not
called a bridge, and vertices in the gap alone prove nothing.

Evaluation only: no reconstruction is rerun, no gate is changed, and no
production code is touched.  Retained positives only; interrupted/reserved
run roots are refused unread.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import struct
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

try:  # optional acceleration only; pure-Python fallback is identical
    from numba import njit
except Exception:  # noqa: BLE001
    def njit(func=None, **_kwargs):  # type: ignore[no-untyped-def]
        if func is None:
            return lambda f: f
        return func

import w31_geometry_audit as w31  # noqa: E402
from score_w2_mesh import TriBVH  # noqa: E402

SCHEMA = "arcmesh-w32-stage-attribution-v1"
SCHEMA_SUMMARY = "arcmesh-w32-w30-summary-v1"

CENTRE_TOL = 1e-6          # native units; duplicate-pose separation (W31 POSE_MATCH_TOL)
RANGE_REL_TOL = 1e-6       # depth-range.json vs AMDP header range agreement
EDGE_AMBIGUOUS_REL_TOL = w31.EDGE_AMBIGUOUS_REL_TOL

AMDP_HEADER_STRUCT = struct.Struct("<4sIQ QII I9d9d3dQdddBQ")
# magic4 ver4 viewQ camQ wI hI modelI params9d rot9d trans3d calibQ scale d
# min d max d rangeFromSparse B count Q  -> compute field offsets explicitly below
AMDP_RECORD = struct.Struct("<ddddIIB")   # depth, inv, cost, cost2, plane, support, valid
AMDP_RECORD_DT = np.dtype([
    ("depth", "<f8"), ("inv_depth", "<f8"), ("cost", "<f8"), ("cost2", "<f8"),
    ("plane", "<u4"), ("support", "<u4"), ("valid", "u1")])
assert AMDP_RECORD_DT.itemsize == 41
TSDF_VOXEL_DT = np.dtype([("tsdf", "<f4"), ("weight", "<f4"), ("free", "<u4")])
assert TSDF_VOXEL_DT.itemsize == 12

_FNV_OFFSET = 0xCBF29CE484222325
_FNV_PRIME = 0x100000001B3
_MASK64 = (1 << 64) - 1


class AttributionRefusal(RuntimeError):
    def __init__(self, code: str, reason: str, **details: Any) -> None:
        super().__init__(reason)
        self.code = code
        self.reason = reason
        self.details = details


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path, what: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as error:
        raise AttributionRefusal("json_invalid", f"cannot read {what}: {error}",
                                 path=str(path)) from error


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True,
                               allow_nan=False) + "\n", encoding="utf-8")


def _check_run_path_allowed(path: Path) -> None:
    lowered = str(path).lower()
    for token in ("interrupted", "reserved", "closed-comparison"):
        if token in lowered:
            raise AttributionRefusal(
                "excluded_run_root",
                f"run path contains excluded token {token!r}; refusing to read it",
                path=str(path))


# ---------------------------------------------------------------------------
# AMDP depth artifacts: header-validated random access (payload checksum by
# numba FNV-1a over the payload when available; size always validated)
# ---------------------------------------------------------------------------

@njit
def _fnv1a_numba(data: np.ndarray) -> np.uint64:
    h = np.uint64(0xCBF29CE484222325)
    prime = np.uint64(0x100000001B3)
    for i in range(data.shape[0]):
        h ^= np.uint64(data[i])
        h *= prime
    return h


def fnv1a(data: bytes | np.ndarray) -> int:
    if isinstance(data, np.ndarray):
        arr = np.ascontiguousarray(data, dtype=np.uint8)
        return int(_fnv1a_numba(arr))
    h = _FNV_OFFSET
    for b in data:
        h ^= b
        h = (h * _FNV_PRIME) & _MASK64
    return h


def parse_amdp_header(path: Path) -> dict[str, Any]:
    """Header + size validation of one AMDP depth artifact.  Layout mirrors
    score_w2_mesh.read_depth_artifact / stage_artifacts writeDepth."""
    try:
        size = path.stat().st_size
        with path.open("rb") as stream:
            head = stream.read(8 + 8 + 8 + 4 + 4 + 4 + 72 + 72 + 24 + 8 + 8 + 8 + 8 + 1 + 8)
    except OSError as error:
        raise AttributionRefusal("amdp_missing", f"cannot read AMDP {path}: {error}",
                                 path=str(path)) from error
    if len(head) < 8 or head[:4] != b"AMDP":
        raise AttributionRefusal("amdp_invalid", f"{path} is not an AMDP file", path=str(path))
    version = struct.unpack_from("<I", head, 4)[0]
    if version != 1:
        raise AttributionRefusal("amdp_invalid", f"{path}: schema version {version}", path=str(path))
    off = 8
    view_id = struct.unpack_from("<Q", head, off)[0]; off += 8
    cam_id = struct.unpack_from("<Q", head, off)[0]; off += 8
    width = struct.unpack_from("<I", head, off)[0]; off += 4
    height = struct.unpack_from("<I", head, off)[0]; off += 4
    model = struct.unpack_from("<I", head, off)[0]; off += 4
    params = struct.unpack_from("<9d", head, off); off += 72
    rot = struct.unpack_from("<9d", head, off); off += 72
    trans = struct.unpack_from("<3d", head, off); off += 24
    off += 8  # calibrationVersion
    scale = struct.unpack_from("<d", head, off)[0]; off += 8
    min_d = struct.unpack_from("<d", head, off)[0]; off += 8
    max_d = struct.unpack_from("<d", head, off)[0]; off += 8
    off += 1  # rangeFromSparse
    count = struct.unpack_from("<Q", head, off)[0]; off += 8
    header_end = off
    if width <= 0 or height <= 0 or count != width * height:
        raise AttributionRefusal(
            "amdp_invalid", f"{path}: {count} pixels for a {width}x{height} camera",
            path=str(path))
    expected = header_end + count * 41 + 8
    if size != expected:
        raise AttributionRefusal(
            "amdp_invalid",
            f"{path}: file size {size} != header+payload+checksum {expected}",
            path=str(path))
    return {
        "view_id": int(view_id), "camera_id": int(cam_id),
        "width": int(width), "height": int(height), "model": int(model),
        "fx": float(params[0]), "fy": float(params[1]),
        "cx": float(params[2]), "cy": float(params[3]),
        "R": [[float(rot[0]), float(rot[1]), float(rot[2])],
              [float(rot[3]), float(rot[4]), float(rot[5])],
              [float(rot[6]), float(rot[7]), float(rot[8])]],
        "t": [float(trans[0]), float(trans[1]), float(trans[2])],
        "scale": float(scale), "min_depth": float(min_d), "max_depth": float(max_d),
        "pixel_count": int(count), "header_end": int(header_end),
        "path": str(path), "file_size": int(size),
    }


class AmdpMap:
    """Random-access reader for one AMDP artifact (traced pixels only)."""

    def __init__(self, path: Path) -> None:
        self.header = parse_amdp_header(path)
        self.path = path
        self._fh = path.open("rb")
        self.checksum_validated: bool | None = None

    def close(self) -> None:
        if self._fh is not None and not self._fh.closed:
            self._fh.close()
        self._fh = None

    def validate_checksum(self) -> bool:
        if self.checksum_validated is not None:
            return self.checksum_validated
        h = self.header
        try:
            payload = np.memmap(self.path, dtype=np.uint8, mode="r",
                                offset=h["header_end"],
                                shape=(h["pixel_count"] * 41,))
            stored = struct.unpack_from(
                "<Q", np.fromfile(self.path, dtype=np.uint8,
                                  offset=h["header_end"] + h["pixel_count"] * 41,
                                  count=8).tobytes(), 0)[0]
            self.checksum_validated = (fnv1a(payload) == stored)
        except Exception:  # noqa: BLE001 - fall back to unvalidated, recorded
            self.checksum_validated = False
        return self.checksum_validated

    def read_pixel(self, index: int) -> dict[str, Any]:
        h = self.header
        if not (0 <= index < h["pixel_count"]):
            raise AttributionRefusal("amdp_pixel_oob", f"pixel {index} out of range",
                                     path=str(self.path))
        self._fh.seek(h["header_end"] + index * 41)
        raw = self._fh.read(41)
        if len(raw) != 41:
            raise AttributionRefusal("amdp_truncated", f"short read in {self.path}",
                                     path=str(self.path))
        depth, inv, cost, cost2, plane, support, valid = AMDP_RECORD.unpack(raw)
        return {"depth": float(depth), "inverse_depth": float(inv),
                "cost": float(cost), "second_cost": float(cost2),
                "plane": int(plane), "support": int(support),
                "valid": bool(valid) and float(depth) > 0.0}

    def read_xy(self, x: int, y: int) -> dict[str, Any]:
        return self.read_pixel(y * self.header["width"] + x)


# ---------------------------------------------------------------------------
# TSDF field (AMTS v1): sparse blocks, production voxel addressing
# ---------------------------------------------------------------------------

def parse_amts(path: Path) -> dict[str, Any]:
    try:
        data = path.read_bytes()
    except OSError as error:
        raise AttributionRefusal("field_missing", f"cannot read field {path}: {error}",
                                 path=str(path)) from error
    if len(data) < 36 or data[:4] != b"AMTS":
        raise AttributionRefusal("field_invalid", f"{path} is not an AMTS file", path=str(path))
    version = struct.unpack_from("<I", data, 4)[0]
    if version != 1:
        raise AttributionRefusal("field_invalid", f"{path}: version {version}", path=str(path))
    voxel_size = struct.unpack_from("<d", data, 8)[0]
    block_size = struct.unpack_from("<I", data, 16)[0]
    truncation = struct.unpack_from("<d", data, 20)[0]
    block_count = struct.unpack_from("<Q", data, 28)[0]
    if not (math.isfinite(voxel_size) and voxel_size > 0) or not (1 <= block_size <= 64):
        raise AttributionRefusal("field_invalid", f"{path}: bad voxel/block size",
                                 voxel_size=voxel_size, block_size=block_size)
    voxels_per_block = block_size ** 3
    block_bytes = 24 + voxels_per_block * 12
    payload_len = block_count * block_bytes
    expected = 36 + payload_len + 8  # trailing FNV-1a checksum (writePayload)
    if len(data) != expected:
        raise AttributionRefusal(
            "field_invalid",
            f"{path}: size {len(data)} != header + {block_count} blocks + checksum ({expected})",
            path=str(path))
    stored_checksum = struct.unpack_from("<Q", data, 36 + payload_len)[0]
    checksum_ok = fnv1a(data[36:36 + payload_len]) == stored_checksum
    if not checksum_ok:
        raise AttributionRefusal("field_invalid",
                                 f"{path}: payload checksum mismatch", path=str(path))
    blocks: dict[tuple[int, int, int], np.ndarray] = {}
    off = 36
    for _ in range(block_count):
        kx, ky, kz = struct.unpack_from("<qqq", data, off)
        off += 24
        arr = np.frombuffer(data, dtype=TSDF_VOXEL_DT,
                            count=voxels_per_block, offset=off).copy()
        off += voxels_per_block * 12
        blocks[(int(kx), int(ky), int(kz))] = arr
    return {"voxel_size": float(voxel_size), "block_size": int(block_size),
            "truncation": float(truncation), "block_count": int(block_count),
            "blocks": blocks, "path": str(path), "checksum_validated": bool(checksum_ok)}


def _floor_div(a: int, b: int) -> int:
    return a // b  # python // is floor division, matching production floorDiv


def world_to_voxel(point, voxel_size: float) -> tuple[int, int, int]:
    return tuple(int(math.floor(float(c) / voxel_size)) for c in point)  # type: ignore[return-value]


def field_voxel_at(blocks: dict, block_size: int, coord: tuple[int, int, int]):
    """Return (tsdf, weight, free) or None when the block is absent."""
    b = int(block_size)
    key = (_floor_div(coord[0], b), _floor_div(coord[1], b), _floor_div(coord[2], b))
    arr = blocks.get(key)
    if arr is None:
        return None
    lx, ly, lz = coord[0] - key[0] * b, coord[1] - key[1] * b, coord[2] - key[2] * b
    local = lz * b * b + ly * b + lx
    v = arr[local]
    return (float(v["tsdf"]), float(v["weight"]), int(v["free"]))


def field_neighbourhood(blocks: dict, block_size: int, coord: tuple[int, int, int],
                        min_weight: float) -> dict[str, Any]:
    """Supported-crossing evidence in the 3x3x3 voxel neighbourhood.

    Mirrors the extractor's sample rule (marching_cubes.cpp sampleVoxel):
    a voxel carries a surface sample only when weight > 0 and
    weight >= minWeight; inside is tsdf <= iso (0).  A supported axis edge
    joining opposite signs is where marching cubes can place a vertex.
    """
    def supported(c):
        v = field_voxel_at(blocks, block_size, c)
        if v is None or not (v[1] > 0.0 and v[1] >= min_weight):
            return None
        return v

    centre = field_voxel_at(blocks, block_size, coord)
    present = supported_count = inside_count = outside_count = 0
    crossing_edges = 0
    grid: dict[tuple[int, int, int], tuple | None] = {}
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                c = (coord[0] + dx, coord[1] + dy, coord[2] + dz)
                v = field_voxel_at(blocks, block_size, c)
                grid[c] = v
                if v is not None:
                    present += 1
                s = supported(c)
                if s is not None:
                    supported_count += 1
                    if s[0] <= 0.0:
                        inside_count += 1
                    else:
                        outside_count += 1
    for axis in range(3):
        for dx in (-1, 0):
            for dy in (-1, 0):
                for dz in (-1, 0):
                    base = [coord[0] + dx, coord[1] + dy, coord[2] + dz]
                    a = tuple(base)
                    b = list(base); b[axis] += 1
                    va, vb = supported(a), supported(tuple(b))
                    if va is not None and vb is not None:
                        if (va[0] <= 0.0) != (vb[0] <= 0.0):
                            crossing_edges += 1
    centre_supported = centre is not None and centre[1] > 0.0 and centre[1] >= min_weight
    return {
        "coord": list(coord), "centre_present": centre is not None,
        "centre_tsdf": centre[0] if centre else None,
        "centre_weight": centre[1] if centre else None,
        "centre_free": centre[2] if centre else None,
        "centre_supported": bool(centre_supported),
        "neighbourhood_present": present,
        "neighbourhood_supported": supported_count,
        "neighbourhood_supported_inside": inside_count,
        "neighbourhood_supported_outside": outside_count,
        "supported_crossing_edges_3x3x3": crossing_edges,
        "min_weight": float(min_weight),
    }


def classify_field(nbhd: dict[str, Any]) -> str:
    if not nbhd["centre_present"] and nbhd["neighbourhood_present"] == 0:
        return "field_missing_no_voxel_in_3x3x3"
    if nbhd["supported_crossing_edges_3x3x3"] > 0:
        return "field_supported_crossing_in_3x3x3"
    if nbhd["neighbourhood_supported"] == 0:
        return "field_present_but_no_supported_voxel_in_3x3x3"
    return "field_supported_but_no_sign_crossing_in_3x3x3"


# ---------------------------------------------------------------------------
# Source selection / geometric usability (pure logic, frozen)
# ---------------------------------------------------------------------------

def recompute_sources(centres_by_id: dict[int, tuple[float, float, float]],
                      view_id: int, count: int) -> list[int]:
    """Production rule (reconstruct.cpp sourcesFor): nearest other centres,
    ties broken by id (pair<double,uint64> sort)."""
    ref = centres_by_id[view_id]
    candidates = []
    for other_id, centre in centres_by_id.items():
        if other_id == view_id:
            continue
        candidates.append((math.dist(ref, centre), other_id))
    candidates.sort()
    return [vid for _d, vid in candidates[:count]]


def parse_manifest_sources(manifest: dict[str, Any]) -> dict[int, dict[str, Any]]:
    """Actual sources recorded per depth/refine stage in manifest.json."""
    out: dict[int, dict[str, Any]] = {}
    for stage in manifest.get("stages", []):
        name = str(stage.get("name", ""))
        match = re.fullmatch(r"(depth|refine)-(\d+)", name)
        if not match:
            continue
        detail = str(stage.get("detail", ""))
        src_match = re.search(r"sources ([0-9,]+),", detail)
        if not src_match:
            continue
        vid = int(match.group(2))
        sources = [int(v) for v in src_match.group(1).split(",") if v]
        out.setdefault(vid, {})[match.group(1)] = sources
    return out


def centre_groups(centres_by_id: dict[int, tuple[float, float, float]],
                  tol: float = CENTRE_TOL) -> dict[int, list[int]]:
    """Group view ids whose centres coincide within tol (camera revisits)."""
    groups: list[list[int]] = []
    reps: list[tuple[float, float, float]] = []
    for vid in sorted(centres_by_id):
        centre = centres_by_id[vid]
        placed = False
        for group, rep in zip(groups, reps):
            if math.dist(centre, rep) <= tol:
                group.append(vid)
                placed = True
                break
        if not placed:
            groups.append([vid])
            reps.append(centre)
    return {group[0]: group for group in groups}


def usable_sources(*, ref_id: int, source_ids: list[int],
                   visible_by_view: dict[int, bool],
                   proj_by_view: dict[int, tuple[float, float] | None],
                   centres_by_id: dict[int, tuple[float, float, float]],
                   width: int, height: int, patch_radius: int,
                   centre_tol: float = CENTRE_TOL) -> dict[str, Any]:
    """Geometric source usability per the sweep/PatchMatch scoring contract.

    A source can support a hypothesis for this point only when: it is a
    different camera centre (zero baseline cannot triangulate depth, however
    many revisit ids share the centre), the point is first-hit visible
    there, and the whole (2r+1) patch around the projection lies in image
    (sampleLuminance rejects a source patch that leaves the image).  This is
    a geometric eligibility proxy: photometric success itself is only
    observable through the retained depth maps.
    """
    ref_centre = centres_by_id[ref_id]
    usable: list[int] = []
    zero_baseline: list[int] = []
    for sid in source_ids:
        if math.dist(centres_by_id[sid], ref_centre) <= centre_tol:
            zero_baseline.append(sid)
            continue
        if not visible_by_view.get(sid, False):
            continue
        proj = proj_by_view.get(sid)
        if proj is None:
            continue
        u_imp, v_imp = proj
        r = patch_radius
        if (r - 1e-4 <= u_imp <= (width - 1 - r) + 1e-4
                and r - 1e-4 <= v_imp <= (height - 1 - r) + 1e-4):
            usable.append(sid)
    # distinct centres among usable sources
    distinct = 0
    seen_centres: list[tuple[float, float, float]] = []
    for sid in usable:
        c = centres_by_id[sid]
        if all(math.dist(c, s) > centre_tol for s in seen_centres):
            seen_centres.append(c)
            distinct += 1
    return {"usable_ids": usable, "zero_baseline_ids": zero_baseline,
            "n_usable": len(usable), "n_distinct_centres": distinct,
            "stereo_usable": distinct >= 1}


# ---------------------------------------------------------------------------
# Depth accuracy / transitions (pure logic, frozen)
# ---------------------------------------------------------------------------

def classify_depth_pixel(pixel: dict[str, Any] | None, true_cz_native: float,
                         scale: float, tau_mm: float,
                         voxel_mm: float) -> dict[str, Any]:
    if pixel is None:
        return {"present": False, "valid": False, "depth_native": None,
                "error_mm": None, "accurate_tau": False, "accurate_2vox": False,
                "support": None}
    valid = bool(pixel["valid"])
    depth = float(pixel["depth"])
    err_mm = abs(depth - true_cz_native) * scale if valid else None
    return {"present": True, "valid": valid,
            "depth_native": depth if valid else None,
            "error_mm": err_mm,
            "accurate_tau": bool(valid and err_mm is not None and err_mm <= tau_mm),
            "accurate_2vox": bool(valid and err_mm is not None
                                  and err_mm <= 2.0 * voxel_mm),
            "support": int(pixel["support"]) if "support" in pixel else None}


def attribute_miss(counters: dict[str, Any]) -> dict[str, Any]:
    """Frozen hierarchy for a missed sample.  First proven loss in pipeline
    order wins; proxies are labelled in the reason fields by the caller.
    counters keys: n_visible, w31_category, n_stereo_actual, n_stereo_any,
    sweep_acc_stereo, sweep_valid_stereo, sweep_acc_any_inrange,
    refined_acc_stereo, refined_valid_stereo, consistent_acc_stereo,
    field_class, edge_ambiguous_views"""
    if counters["n_visible"] <= 0:
        return {"category": "never_visible", "subtype": counters.get("w31_category")}
    if counters["n_in_perview"] <= 0:
        return {"category": "range_excluded_in_all_visible_views",
                "subtype": counters.get("w31_category")}
    if counters["n_stereo_actual"] <= 0:
        if counters["n_stereo_any"] <= 0:
            return {"category": "no_distinct_usable_source_anywhere",
                    "subtype": "single_view_or_revisit_only"}
        return {"category": "actual_sources_not_usable",
                "subtype": "stereo_exists_from_other_views_but_not_chosen_sources"}
    if not counters["sweep_acc_stereo"]:
        subtype = ("sweep_valid_but_inaccurate_all_stereo_views"
                   if counters["sweep_valid_stereo"] else "sweep_missing_all_stereo_views")
        return {"category": "sweep_depth_missing_or_inaccurate", "subtype": subtype}
    if not counters["refined_acc_stereo"]:
        subtype = ("refined_valid_but_inaccurate_all_stereo_views"
                   if counters["refined_valid_stereo"] else "refined_missing_all_stereo_views")
        return {"category": "refine_lost_accurate_sweep_depth", "subtype": subtype}
    if not counters["consistent_acc_stereo"]:
        return {"category": "consistency_rejected_accurate_refined_depth",
                "subtype": "refined_accurate_to_consistent_invalid_transition"}
    if counters["field_class"] != "field_supported_crossing_in_3x3x3":
        return {"category": "fusion_extraction_support_lost",
                "subtype": counters["field_class"]}
    return {"category": "field_crossing_present_but_mesh_miss_unknown",
            "subtype": "extraction_geometry_or_scale_unknown"}


# ---------------------------------------------------------------------------
# Consistency vote recomputation (production formula, validated against the
# retained consistent maps before any reason split is trusted)
# ---------------------------------------------------------------------------

def classify_consistency_vote(candidate_z: float, neighbour_z: float, tol: float) -> str:
    if abs(candidate_z - neighbour_z) <= tol:
        return "agreement"
    return "occluded" if neighbour_z < candidate_z else "mismatch"


def consistency_local_plane_tol(camera_z: float, zmin: float, zmax: float,
                                planes: int, fallback: float) -> float:
    if not (camera_z > 0 and math.isfinite(camera_z) and zmin > 0
            and zmax > zmin and math.isfinite(zmin) and math.isfinite(zmax)
            and planes >= 2):
        return fallback
    spacing = camera_z * camera_z * (1.0 / zmin - 1.0 / zmax) / (planes - 1)
    if not math.isfinite(spacing) or spacing <= 0:
        return fallback
    return max(fallback, spacing)


def project_native(cam: dict[str, Any], world):
    """Imported PINHOLE projection (cx already minus 0.5 in AMDP/native)."""
    R = np.asarray(cam["R_wc"], dtype=float)
    t = np.asarray(cam["t"], dtype=float)
    p = R @ np.asarray(world, dtype=float) + t
    if p[2] <= w31.NEAR_EPS:
        return None
    fx, fy = float(cam["fx"]), float(cam["fy"])
    return (fx * p[0] / p[2] + float(cam["cx_imp"]),
            fy * p[1] / p[2] + float(cam["cy_imp"]), float(p[2]))


def unproject_native(cam: dict[str, Any], x: int, y: int, depth: float):
    R = np.asarray(cam["R_wc"], dtype=float)
    t = np.asarray(cam["t"], dtype=float)
    dx = (x - float(cam["cx_imp"])) / float(cam["fx"])
    dy = (y - float(cam["cy_imp"])) / float(cam["fy"])
    cam_point = np.array([dx * depth, dy * depth, depth])
    return R.T @ (cam_point - t)


def recompute_votes(*, ref_id: int, x: int, y: int, refined_depth: float,
                    native_cams_by_id: dict[int, dict[str, Any]],
                    refined_maps: dict[int, AmdpMap], tol: float,
                    min_agree: int, planes: int,
                    centres_by_id: dict[int, tuple[float, float, float]]) -> dict[str, Any]:
    """Replicates reconstruct.cpp consistency voting for one candidate pixel."""
    ref_cam = native_cams_by_id[ref_id]
    world = unproject_native(ref_cam, x, y, refined_depth)
    votes = {"agreement": 0, "occluded": 0, "mismatch": 0, "none": 0}
    agree_ids: list[int] = []
    for other_id, other_map in refined_maps.items():
        if other_id == ref_id:
            continue
        other_cam = native_cams_by_id[other_id]
        ow, oh = other_map.header["width"], other_map.header["height"]
        proj = project_native(other_cam, world)
        if proj is None:
            votes["none"] += 1
            continue
        u, v, depth = proj
        if u < 0.0 or u > ow - 1.0 or v < 0.0 or v > oh - 1.0:
            votes["none"] += 1
            continue
        x0 = min(int(u), ow - 1)
        y0 = min(int(v), oh - 1)
        x1 = min(x0 + 1, ow - 1)
        y1 = min(y0 + 1, oh - 1)
        fx, fy = u - x0, v - y0
        total = wsum = 0.0
        zmin = zmax = None
        for cx_, wx in ((x0, 1.0 - fx), (x1, fx)):
            for cy_, wy in ((y0, 1.0 - fy), (y1, fy)):
                px = other_map.read_xy(cx_, cy_)
                if px["valid"]:
                    total += wx * wy * px["depth"]
                    wsum += wx * wy
                    zmin = px["depth"] if zmin is None else min(zmin, px["depth"])
                    zmax = px["depth"] if zmax is None else max(zmax, px["depth"])
        if wsum <= 0.0 or zmin is None or (zmax - zmin) > tol:
            votes["none"] += 1
            continue
        agree_tol = consistency_local_plane_tol(
            depth, other_map.header["min_depth"], other_map.header["max_depth"],
            planes, tol)
        vote = classify_consistency_vote(depth, total / wsum, agree_tol)
        votes[vote] += 1
        if vote == "agreement":
            agree_ids.append(other_id)
    # distinct-centre agreement (diagnostic; production counts per view id)
    distinct_agree = 0
    seen: list[tuple[float, float, float]] = []
    for vid in agree_ids:
        c = centres_by_id[vid]
        if all(math.dist(c, s) > CENTRE_TOL for s in seen):
            seen.append(c)
            distinct_agree += 1
    keep = votes["agreement"] >= min_agree and votes["agreement"] > votes["mismatch"]
    return {"votes": votes, "agree_view_ids": agree_ids,
            "distinct_centre_agree": distinct_agree,
            "predicted_keep": bool(keep)}


# ---------------------------------------------------------------------------
# Mesh components + gap geometry (pure logic where possible)
# ---------------------------------------------------------------------------

def mesh_components(vertices, triangles) -> tuple[list[int], list[int]]:
    """Vertex-connected components: union triangle vertices by edges.
    Returns (vertex_component, triangle_component)."""
    parent = list(range(len(vertices)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for a, b, c in triangles:
        union(a, b); union(b, c)
    roots = {}
    vertex_comp: list[int] = []
    for i in range(len(vertices)):
        r = find(i)
        if r not in roots:
            roots[r] = len(roots)
        vertex_comp.append(roots[r])
    tri_comp = [vertex_comp[a] for a, _b, _c in triangles]
    return vertex_comp, tri_comp


def clip_polygon_y(poly, y_lo: float, y_hi: float):
    """Sutherland clip of a 3D polygon against y_lo <= y <= y_hi."""
    def clip(poly, keep, intersect):
        if not poly:
            return poly
        out = []
        prev = poly[-1]
        prev_in = keep(prev)
        for cur in poly:
            cur_in = keep(cur)
            if cur_in != prev_in:
                out.append(intersect(prev, cur))
            if cur_in:
                out.append(cur)
            prev, prev_in = cur, cur_in
        return out

    def at(plane):
        def f(a, b):
            t = (plane - a[1]) / (b[1] - a[1]) if b[1] != a[1] else 0.0
            return tuple(a[i] + t * (b[i] - a[i]) for i in range(3))
        return f

    poly = clip(poly, lambda p: p[1] >= y_lo, at(y_lo))
    poly = clip(poly, lambda p: p[1] <= y_hi, at(y_hi))
    return poly


def _dist_point_to_segment2d(px, py, ax, ay, bx, by) -> float:
    dx, dy = bx - ax, by - ay
    denom = dx * dx + dy * dy
    if denom == 0:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / denom))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def radial_min_of_triangle_xz(tri_pts, axis_xz=(0.0, 0.0)) -> float:
    """Min distance from the y-axis (axis_xz in xz) to a 3D triangle,
    via its (x,z) projection: 0 if the axis point lies in the projection,
    else min distance to the projected edges."""
    ax_ = float(axis_xz[0]); az_ = float(axis_xz[1])
    pts2d = [(float(p[0]), float(p[2])) for p in tri_pts]
    # barycentric containment of (ax_, az_) in projected triangle (handles
    # zero-area projection: then distance to segments decides)
    (x1, y1), (x2, y2), (x3, y3) = pts2d
    den = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3)
    if den != 0.0:
        a = ((y2 - y3) * (ax_ - x3) + (x3 - x2) * (az_ - y3)) / den
        b = ((y3 - y1) * (ax_ - x3) + (x1 - x3) * (az_ - y3)) / den
        c = 1.0 - a - b
        if a >= -1e-12 and b >= -1e-12 and c >= -1e-12:
            return 0.0
    return min(
        _dist_point_to_segment2d(ax_, az_, *pts2d[0], *pts2d[1]),
        _dist_point_to_segment2d(ax_, az_, *pts2d[1], *pts2d[2]),
        _dist_point_to_segment2d(ax_, az_, *pts2d[2], *pts2d[0]))


def triangle_crosses_gap_slab(tri_pts, y_lo: float, y_hi: float,
                              radial_max: float, axis_xz=(0.0, 0.0)) -> dict[str, Any]:
    """Does the triangle interior intersect {y_lo<y<y_hi, radial<radial_max}?
    Exact via y-clipping + projected-triangle radial minimum."""
    clipped = clip_polygon_y([tuple(float(v) for v in p) for p in tri_pts], y_lo, y_hi)
    min_radial = None
    crosses = False
    if len(clipped) >= 3:
        for k in range(1, len(clipped) - 1):
            sub = (clipped[0], clipped[k], clipped[k + 1])
            r = radial_min_of_triangle_xz(sub, axis_xz)
            min_radial = r if min_radial is None else min(min_radial, r)
            if r < radial_max:
                crosses = True
    ys = [float(p[1]) for p in tri_pts]
    return {"crosses": bool(crosses), "min_radial_in_slab_mm":
            (float(min_radial) if min_radial is not None else None),
            "spans_slab": bool(min(ys) < y_lo and max(ys) > y_hi),
            "has_vertex_in_slab_cylinder": any(
                y_lo < float(p[1]) < y_hi
                and math.hypot(float(p[0]) - axis_xz[0],
                               float(p[2]) - axis_xz[1]) < radial_max
                for p in tri_pts)}


def sphere_shell_distance(point, centre, radius: float) -> float:
    return abs(math.dist(point, centre) - radius)


# ---------------------------------------------------------------------------
# Single-control audit
# ---------------------------------------------------------------------------

STAGES = ("depth", "depth-refined", "depth-consistent")


def _parse_run_config(manifest: dict[str, Any], consistency_doc: dict[str, Any],
                      extract_support: dict[str, Any], voxel_doc: dict[str, Any]) -> dict[str, Any]:
    fingerprint = ""
    for stage in manifest.get("stages", []):
        if str(stage.get("name", "")).startswith("depth-"):
            fingerprint = str(stage.get("fingerprint", ""))
            break
    def grab(pattern, default=None):
        m = re.search(pattern, fingerprint)
        return int(m.group(1)) if m else default
    planes = grab(r"planes=(\d+)")
    patch = grab(r"patch=(\d+)")
    min_support = grab(r"min_support=(\d+)")
    sources_per_view = grab(r"sources_per_view=(\d+)")
    if None in (planes, patch, min_support, sources_per_view):
        raise AttributionRefusal("run_config_unproven",
                                 "manifest fingerprint lacks planes/patch/min_support/sources_per_view",
                                 fingerprint=fingerprint)
    policy = extract_support.get("policy") or {}
    min_weight = policy.get("least_support_weight")
    if not isinstance(min_weight, (int, float)):
        raise AttributionRefusal("extract_policy_missing",
                                 "extract-support.json lacks least_support_weight")
    return {
        "planes": planes, "patch_radius": patch, "min_support": min_support,
        "sources_per_view": sources_per_view,
        "consistency_min_agree": int(consistency_doc["min_agree"]),
        "consistency_tolerance": float(consistency_doc["tolerance"]),
        "consistency_voxel": float(consistency_doc["voxel"]),
        "consistency_mode": consistency_doc.get("mode"),
        "voxel_used": float(voxel_doc["used"]),
        "extract_min_weight": float(min_weight),
        "fingerprint": fingerprint,
    }


def audit_single(*, control_path: Path | None, control_document: dict[str, Any] | None,
                 run_root: Path, reference_path: Path, truth_path: Path,
                 model_dir: Path, dense_dir: Path, mesh_path: Path,
                 results_path: Path | None = None,
                 w31_audit_path: Path | None = None,
                 samples: int = 3000, seed: int = 12345, tau_mm: float = 5.0,
                 regions: list[dict[str, Any]] | None = None,
                 spheres: dict[str, Any] | None = None,
                 gap_radial_max: float = 10.0) -> dict[str, Any]:
    regions = regions or []
    for p in (run_root, model_dir, dense_dir):
        _check_run_path_allowed(p)
    if tau_mm <= 0 or not math.isfinite(tau_mm):
        raise AttributionRefusal("tau_invalid", "tau must be positive and finite")
    if control_document is None:
        if control_path is None:
            raise AttributionRefusal("control_missing", "audit needs a control document")
        control_document = _load_json(control_path, "control manifest")
    kind = control_document.get("kind")

    manifest_path = dense_dir / "manifest.json"
    consistency_path = dense_dir / "consistency.json"
    extract_support_path = dense_dir / "extract-support.json"
    voxel_path = dense_dir / "voxel.json"
    field_path = dense_dir / "field.tsdf"
    for required in (manifest_path, consistency_path, extract_support_path,
                     voxel_path, field_path):
        if not required.is_file():
            raise AttributionRefusal(
                "artifact_missing",
                f"retained stage artifact missing (attribution would be unbounded): {required}",
                path=str(required))
    manifest = _load_json(manifest_path, "dense manifest")
    consistency_doc = _load_json(consistency_path, "consistency record")
    extract_support = _load_json(extract_support_path, "extract-support record")
    voxel_doc = _load_json(voxel_path, "voxel record")
    run_cfg = _parse_run_config(manifest, consistency_doc, extract_support, voxel_doc)
    if not (abs(run_cfg["consistency_voxel"] - run_cfg["voxel_used"])
            <= 1e-9 * max(1.0, run_cfg["voxel_used"])):
        raise AttributionRefusal(
            "voxel_disagreement",
            "consistency voxel and fuse voxel disagree",
            consistency_voxel=run_cfg["consistency_voxel"],
            voxel_used=run_cfg["voxel_used"])
    if run_cfg["consistency_mode"] != "hard":
        raise AttributionRefusal("consistency_mode_unexpected",
                                 f"expected hard consistency, got {run_cfg['consistency_mode']!r}")

    reference = w31.load_reference(reference_path)
    frames = reference["frames"]
    native = w31.load_native_model(model_dir)
    native_by_name = native["by_name"]
    w31.check_exact_name_set(native_by_name, frames)
    depth_range = w31.load_depth_range(dense_dir, len(frames))
    by_view = {v["view"]: v for v in depth_range["views"]}
    mapping = w31.establish_view_name_mapping(
        native_by_name=native_by_name, frames=frames, dense_dir=dense_dir)
    id_to_name = {int(k): v for k, v in mapping["id_to_name"].items()}
    model_dims = {tuple(d) for d in mapping["model_json_dimensions"]}
    amdp_dims = {tuple(d) for d in mapping["amdp_dimensions"]}
    rig = control_document.get("rig") or {}
    rig_dims = None
    if isinstance(rig.get("width"), int) and isinstance(rig.get("height"), int):
        rig_dims = (int(rig["width"]), int(rig["height"]))
    native_dims = {(e["width"], e["height"]) for e in native_by_name.values()}
    dims = w31.establish_dimensions(
        reference_declared=tuple(reference["declared_dimensions"]) if reference["declared_dimensions"] else None,
        control_rig=rig_dims, native_dims=native_dims,
        model_json_dims=model_dims, amdp_dims=amdp_dims)
    width, height = dims["width"], dims["height"]

    sim3 = w31.compute_sim3(model_dir, reference_path,
                            native_by_name=native_by_name, reference=reference)
    alignment = sim3["alignment"]
    scale = float(alignment["scale"])

    truth_vertices, truth_triangles, truth_info = w31.load_mesh_checked(truth_path, "truth")
    recon_vertices_raw, recon_triangles, recon_info = w31.load_mesh_checked(mesh_path, "reconstructed")
    recon_vertices = [tuple(float(v) for v in row)
                      for row in w31.apply_sim3(recon_vertices_raw, alignment)]

    # native cameras by view id (imported PINHOLE: cx_imp = file cx - 0.5)
    centres_by_id: dict[int, tuple[float, float, float]] = {}
    native_cams_by_id: dict[int, dict[str, Any]] = {}
    nat_cameras: dict[str, Any] = {}
    for vid, name in id_to_name.items():
        entry = native_by_name[name]
        centres_by_id[vid] = tuple(float(v) for v in entry["center"])  # type: ignore[assignment]
        r_wc = np.asarray(entry["R_wc"], dtype=float)
        cam = {"R_wc": entry["R_wc"], "t": entry["t"],
               "fx": entry["fx"], "fy": entry["fy"],
               "cx_imp": float(entry["cx"]) - 0.5, "cy_imp": float(entry["cy"]) - 0.5,
               "cx": entry["cx"], "cy": entry["cy"],
               "model": entry["camera_model"], "distortion": entry["distortion"]}
        native_cams_by_id[vid] = cam
        nat_cameras[name] = {
            "center": entry["center"], "R_cw": (r_wc.T).tolist(),
            "fx": entry["fx"], "fy": entry["fy"],
            "cx": entry["cx"], "cy": entry["cy"],
            "width": entry["width"], "height": entry["height"]}
    view_ids = sorted(id_to_name)

    # --- actual source selection: manifest vs recomputed nearest-centre
    manifest_sources = parse_manifest_sources(manifest)
    sources_actual: dict[int, list[int]] = {}
    sources_checks = []
    for vid in view_ids:
        recorded = manifest_sources.get(vid, {})
        depth_src = recorded.get("depth")
        refine_src = recorded.get("refine")
        recomputed = recompute_sources(centres_by_id, vid, run_cfg["sources_per_view"])
        if depth_src is None or refine_src is None:
            raise AttributionRefusal("source_selection_unrecorded",
                                     f"manifest lacks sources for view {vid}",
                                     view=vid)
        if depth_src != refine_src:
            raise AttributionRefusal("source_selection_disagreement",
                                     f"depth/refine sources differ for view {vid}",
                                     view=vid, depth=depth_src, refine=refine_src)
        if depth_src != recomputed:
            raise AttributionRefusal(
                "source_recompute_disagreement",
                f"recorded sources for view {vid} != nearest-centre recomputation",
                view=vid, recorded=depth_src, recomputed=recomputed)
        sources_actual[vid] = list(depth_src)
        sources_checks.append({"view": vid, "sources": list(depth_src),
                               "recomputed_matches": True})
    groups_dir = centre_groups(centres_by_id)
    duplicate_centre_groups = [sorted(g) for g in groups_dir.values() if len(g) > 1]

    # --- deterministic samples, identical protocol to W31
    sample_points, sample_tris = w31.sample_surface_with_triangles(
        truth_vertices, truth_triangles, samples, seed + 1)
    sample_points_np = np.asarray(sample_points, dtype=float)
    sample_regions = [w31.assign_region(point, regions) for point in sample_points]
    recon_bvh = TriBVH(recon_vertices, recon_triangles)
    sample_distances: list[float] = []
    for point in sample_points:
        d = recon_bvh.nearest(point)
        sample_distances.append(float(d) if d is not None else math.inf)
    sample_hit = [d <= tau_mm for d in sample_distances]
    n_samples = len(sample_points)

    truth_native_np = w31.invert_sim3(np.asarray(truth_vertices, dtype=float), alignment)
    truth_native = [tuple(float(v) for v in row) for row in truth_native_np]
    samples_native_np = w31.invert_sim3(sample_points_np, alignment)
    global_min, global_max = depth_range["consensus"]["global"]

    # --- AMDP maps (headers validated; ranges cross-checked)
    amdp_maps: dict[str, dict[int, AmdpMap]] = {stage: {} for stage in STAGES}
    amdp_header_checks = []
    try:
        for stage in STAGES:
            for vid in view_ids:
                path = dense_dir / stage / f"{vid}.depth"
                if not path.is_file():
                    raise AttributionRefusal(
                        "artifact_missing",
                        f"retained depth artifact missing (stage bound unbounded): {path}",
                        path=str(path))
                amap = AmdpMap(path)
                amdp_maps[stage][vid] = amap
                hdr = amap.header
                lo_v, hi_v = by_view[vid]["range"]
                range_ok = (abs(hdr["min_depth"] - lo_v) <= RANGE_REL_TOL * max(1.0, abs(lo_v))
                            and abs(hdr["max_depth"] - hi_v) <= RANGE_REL_TOL * max(1.0, abs(hi_v)))
                if stage == "depth-refined" and not range_ok:
                    raise AttributionRefusal(
                        "range_header_disagreement",
                        f"AMDP header range disagrees with depth-range.json for view {vid}",
                        view=vid, header=[hdr["min_depth"], hdr["max_depth"]],
                        depth_range=[lo_v, hi_v])
                pose_entry = native_by_name[id_to_name[vid]]
                r_diff = max(abs(hdr["R"][i][j] - pose_entry["R_wc"][i][j])
                             for i in range(3) for j in range(3))
                t_diff = max(abs(hdr["t"][i] - pose_entry["t"][i]) for i in range(3))
                if max(r_diff, t_diff) > w31.POSE_MATCH_TOL:
                    raise AttributionRefusal(
                        "amdp_pose_disagreement",
                        f"AMDP pose disagrees with images.txt for view {vid}",
                        view=vid, r_diff=r_diff, t_diff=t_diff)
                amdp_header_checks.append(
                    {"stage": stage, "view": vid, "range_matches_depth_range": bool(range_ok),
                     "pose_max_diff": float(max(r_diff, t_diff)),
                     "checksum_validated": None})  # filled lazily below

        # --- visibility pass (native raster, W31 primary rule)
        visible = np.zeros((n_samples, len(view_ids)), dtype=bool)
        edge_amb = np.zeros((n_samples, len(view_ids)), dtype=bool)
        cz_native = np.full((n_samples, len(view_ids)), np.nan)
        proj_imp = {}  # (sample, view_idx) -> (u_imp, v_imp)
        pixel_xy = {}  # (sample, view_idx) -> (x, y) or None
        view_pos = {vid: i for i, vid in enumerate(view_ids)}
        for vid in view_ids:
            name = id_to_name[vid]
            zbuf, idbuf = w31.rasterize_visible(truth_native, truth_triangles, nat_cameras[name])
            cam_nat, u_nat, v_nat = w31.project_points(samples_native_np, nat_cameras[name])
            czs = cam_nat[:, 2]
            vi = view_pos[vid]
            for idx in range(n_samples):
                cz = float(czs[idx])
                cz_native[idx, vi] = cz
                if cz <= w31.NEAR_EPS:
                    continue
                col = int(w31.np.floor(u_nat[idx])); row = int(w31.np.floor(v_nat[idx]))
                if not (0 <= col < width and 0 <= row < height):
                    continue
                proj_imp[(idx, vi)] = (float(u_nat[idx]) - 0.5, float(v_nat[idx]) - 0.5)
                pixel_xy[(idx, vi)] = (col, row)
                hit_id = int(idbuf[row, col])
                if hit_id == sample_tris[idx]:
                    visible[idx, vi] = True
                elif hit_id >= 0:
                    hit_cz = float(zbuf[row, col])
                    if math.isfinite(hit_cz) and abs(hit_cz - cz) <= EDGE_AMBIGUOUS_REL_TOL * cz:
                        edge_amb[idx, vi] = True

        # --- TSDF field
        field = parse_amts(field_path)
        if abs(field["voxel_size"] - run_cfg["voxel_used"]) > 1e-9 * max(1.0, run_cfg["voxel_used"]):
            raise AttributionRefusal("field_voxel_disagreement",
                                     "field.tsdf voxel size != voxel.json used size",
                                     field_voxel=field["voxel_size"],
                                     voxel_used=run_cfg["voxel_used"])
        voxel_mm = run_cfg["voxel_used"] * scale
        min_weight = run_cfg["extract_min_weight"]

        # --- per-sample traces
        per_sample: list[dict[str, Any]] = []
        vote_validation = {"candidates": 0, "predicted_matches_retained": 0,
                           "mismatches": []}
        miss_records: list[dict[str, Any]] = []
        for idx in range(n_samples):
            hit = sample_hit[idx]
            vis_views = [vid for vid in view_ids if visible[idx, view_pos[vid]]]
            n_in_perview = 0; n_in_global = 0; n_below = 0; n_above = 0
            counters = {
                "n_visible": len(vis_views), "n_in_perview": 0, "n_in_global": 0,
                "n_stereo_actual": 0, "n_stereo_any": 0,
                "sweep_acc_stereo": False, "sweep_valid_stereo": False,
                "sweep_acc_any_inrange": False,
                "refined_acc_stereo": False, "refined_valid_stereo": False,
                "consistent_acc_stereo": False,
            }
            visible_by_view = {vid: bool(visible[idx, view_pos[vid]]) for vid in view_ids}
            proj_by_view = {}
            for vid in view_ids:
                key = (idx, view_pos[vid])
                if key in proj_imp:
                    proj_by_view[vid] = proj_imp[key]
            view_details: list[dict[str, Any]] = []
            neighbourhood_rescue = {"depth": 0, "depth-refined": 0}
            for vid in vis_views:
                vi = view_pos[vid]
                cz = float(cz_native[idx, vi])
                lo_v, hi_v = by_view[vid]["range"]
                in_per = lo_v <= cz <= hi_v
                in_glob = global_min <= cz <= global_max
                if in_per:
                    n_in_perview += 1
                if in_glob:
                    n_in_global += 1
                if cz < global_min:
                    n_below += 1
                if cz > global_max:
                    n_above += 1
                actual = usable_sources(
                    ref_id=vid, source_ids=sources_actual[vid],
                    visible_by_view=visible_by_view, proj_by_view=proj_by_view,
                    centres_by_id=centres_by_id, width=width, height=height,
                    patch_radius=run_cfg["patch_radius"])
                any_src = usable_sources(
                    ref_id=vid,
                    source_ids=[v for v in view_ids if v != vid],
                    visible_by_view=visible_by_view, proj_by_view=proj_by_view,
                    centres_by_id=centres_by_id, width=width, height=height,
                    patch_radius=run_cfg["patch_radius"])
                stereo_actual = bool(actual["stereo_usable"])
                stereo_any = bool(any_src["stereo_usable"])
                if stereo_actual:
                    counters["n_stereo_actual"] += 1
                if stereo_any:
                    counters["n_stereo_any"] += 1
                px = pixel_xy.get((idx, vi))
                stage_info: dict[str, Any] = {}
                for stage in STAGES:
                    if px is None:
                        stage_info[stage] = classify_depth_pixel(None, cz, scale, tau_mm, voxel_mm)
                    else:
                        pix = amdp_maps[stage][vid].read_xy(px[0], px[1])
                        amdp_maps[stage][vid].validate_checksum()
                        stage_info[stage] = classify_depth_pixel(pix, cz, scale, tau_mm, voxel_mm)
                        stage_info[stage]["raw_valid"] = bool(pix["valid"])
                sweep = stage_info["depth"]; refined = stage_info["depth-refined"]
                consistent = stage_info["depth-consistent"]
                if in_per and sweep["accurate_tau"]:
                    counters["sweep_acc_any_inrange"] = True
                if stereo_actual:
                    if sweep["valid"]:
                        counters["sweep_valid_stereo"] = True
                    if sweep["accurate_tau"]:
                        counters["sweep_acc_stereo"] = True
                    if refined["valid"]:
                        counters["refined_valid_stereo"] = True
                    if refined["accurate_tau"]:
                        counters["refined_acc_stereo"] = True
                    if consistent["accurate_tau"]:
                        counters["consistent_acc_stereo"] = True
                # 3x3 neighbourhood sensitivity (misses only: bounds pixel choice)
                nbhd_acc = {}
                if not hit and px is not None:
                    for stage in ("depth", "depth-refined"):
                        found = False
                        for ddy in (-1, 0, 1):
                            for ddx in (-1, 0, 1):
                                if ddx == 0 and ddy == 0:
                                    continue
                                nx, ny = px[0] + ddx, px[1] + ddy
                                if 0 <= nx < width and 0 <= ny < height:
                                    npix = amdp_maps[stage][vid].read_xy(nx, ny)
                                    if classify_depth_pixel(npix, cz, scale, tau_mm, voxel_mm)["accurate_tau"]:
                                        found = True
                        nbhd_acc[stage] = found
                        if found and not stage_info[stage]["accurate_tau"]:
                            neighbourhood_rescue[stage] += 1
                detail = {
                    "view": vid, "name": id_to_name[vid],
                    "cz_native": cz, "in_perview_range": bool(in_per),
                    "in_global_range": bool(in_glob),
                    "pixel": list(px) if px else None,
                    "stereo_actual": stereo_actual, "stereo_any": stereo_any,
                    "actual_usable_ids": actual["usable_ids"],
                    "actual_zero_baseline_ids": actual["zero_baseline_ids"],
                    "any_usable_count": any_src["n_usable"],
                    "sweep": sweep, "refined": refined, "consistent": consistent,
                }
                if nbhd_acc:
                    detail["neighbourhood_3x3"] = nbhd_acc
                view_details.append(detail)
            counters["n_in_perview"] = n_in_perview
            counters["n_in_global"] = n_in_global
            w31_category = w31.classify_sample(
                hit=hit, n_visible=len(vis_views), n_inside_perview=n_in_perview,
                n_inside_global=n_in_global, n_below_global=n_below, n_above_global=n_above)

            # TSDF neighbourhood at the native sample point
            coord = world_to_voxel(samples_native_np[idx], run_cfg["voxel_used"])
            nbhd = field_neighbourhood(field["blocks"], field["block_size"], coord, min_weight)
            field_class = classify_field(nbhd)

            base = {
                "index": idx, "region": sample_regions[idx], "hit": bool(hit),
                "distance_to_recon_mm": (sample_distances[idx]
                                         if math.isfinite(sample_distances[idx]) else None),
                "point_mm": [float(v) for v in sample_points[idx]],
                "w31_category": w31_category,
                "counters": {"n_visible": counters["n_visible"],
                             "n_in_perview": counters["n_in_perview"],
                             "n_in_global": counters["n_in_global"],
                             "n_stereo_actual_views": counters["n_stereo_actual"],
                             "n_stereo_any_views": counters["n_stereo_any"],
                             "sweep_accurate_stereo": counters["sweep_acc_stereo"],
                             "sweep_valid_stereo": counters["sweep_valid_stereo"],
                             "sweep_accurate_any_inrange": counters["sweep_acc_any_inrange"],
                             "refined_accurate_stereo": counters["refined_acc_stereo"],
                             "consistent_accurate_stereo": counters["consistent_acc_stereo"],
                             "edge_ambiguous_views": int(sum(1 for v in view_ids if edge_amb[idx, view_pos[v]]))},
                "field": nbhd, "field_class": field_class,
            }
            if hit:
                per_sample.append({k: base[k] for k in
                                   ("index", "region", "hit", "point_mm", "w31_category",
                                    "counters", "field_class")})
            else:
                attribution = attribute_miss({
                    "n_visible": counters["n_visible"],
                    "n_in_perview": counters["n_in_perview"],
                    "n_stereo_actual": counters["n_stereo_actual"],
                    "n_stereo_any": counters["n_stereo_any"],
                    "sweep_acc_stereo": counters["sweep_acc_stereo"],
                    "sweep_valid_stereo": counters["sweep_valid_stereo"],
                    "refined_acc_stereo": counters["refined_acc_stereo"],
                    "refined_valid_stereo": counters["refined_valid_stereo"],
                    "consistent_acc_stereo": counters["consistent_acc_stereo"],
                    "field_class": field_class,
                    "w31_category": w31_category,
                })
                record = dict(base)
                record["attribution"] = attribution
                record["neighbourhood_rescue_views"] = {
                    "sweep": neighbourhood_rescue["depth"],
                    "refined": neighbourhood_rescue["depth-refined"]}
                record["views"] = view_details
                # consistency vote recomputation for refined-accurate stereo
                # candidates (explains the proven rejection; validated below)
                vote_records = []
                for detail in view_details:
                    if not (detail["stereo_actual"] and detail["refined"]["accurate_tau"]):
                        continue
                    px = detail["pixel"]
                    votes = recompute_votes(
                        ref_id=detail["view"], x=px[0], y=px[1],
                        refined_depth=float(detail["refined"]["depth_native"]),
                        native_cams_by_id=native_cams_by_id,
                        refined_maps=amdp_maps["depth-refined"],
                        tol=run_cfg["consistency_tolerance"],
                        min_agree=run_cfg["consistency_min_agree"],
                        planes=run_cfg["planes"],
                        centres_by_id=centres_by_id)
                    retained_valid = bool(detail["consistent"]["raw_valid"])
                    vote_validation["candidates"] += 1
                    match = bool(votes["predicted_keep"] == retained_valid)
                    if match:
                        vote_validation["predicted_matches_retained"] += 1
                    else:
                        vote_validation["mismatches"].append(
                            {"sample": idx, "view": detail["view"],
                             "predicted_keep": votes["predicted_keep"],
                             "retained_valid": retained_valid})
                    vote_records.append({"view": detail["view"], "votes": votes["votes"],
                                         "distinct_centre_agree": votes["distinct_centre_agree"],
                                         "predicted_keep": votes["predicted_keep"],
                                         "retained_consistent_valid": retained_valid,
                                         "prediction_matches_retained": match})
                record["consistency_vote_recomputation"] = vote_records
                miss_records.append(record)
                per_sample.append(record)

        # checksum validation status per file (lazy, recorded honestly)
        checksum_status = {}
        for stage in STAGES:
            ok = all(amdp_maps[stage][vid].validate_checksum() for vid in view_ids)
            checksum_status[stage] = bool(ok)
        for entry in amdp_header_checks:
            entry["checksum_validated"] = checksum_status[entry["stage"]]
    finally:
        for stage_maps in amdp_maps.values():
            for amap in stage_maps.values():
                amap.close()

    # --- aggregates
    def tally(counter, key):
        counter[key] = counter.get(key, 0) + 1

    w31_cats: dict[str, int] = {}
    w32_miss_cats: dict[str, int] = {}
    by_region: dict[str, dict[str, Any]] = {}
    survival = {"total": n_samples, "covered": 0, "missed": 0,
                "stereo_actual_ge1": 0, "sweep_acc_stereo": 0,
                "refined_acc_stereo": 0, "consistent_acc_stereo": 0,
                "field_supported_crossing": 0}
    survival_covered = {"total": 0, "stereo_actual_ge1": 0, "sweep_acc_stereo": 0,
                        "refined_acc_stereo": 0, "consistent_acc_stereo": 0,
                        "field_supported_crossing": 0}
    survival_missed = {"total": 0, "stereo_actual_ge1": 0, "sweep_acc_stereo": 0,
                       "refined_acc_stereo": 0, "consistent_acc_stereo": 0,
                       "field_supported_crossing": 0}
    for rec in per_sample:
        tally(w31_cats, rec["w31_category"])
        bucket = by_region.setdefault(rec["region"], {
            "total": 0, "covered": 0, "missed": 0, "w31_categories": {},
            "w32_missed_categories": {}, "counter_totals": defaultdict(int)})
        bucket["total"] += 1
        bucket["covered" if rec["hit"] else "missed"] += 1
        tally(bucket["w31_categories"], rec["w31_category"])
        for k, v in rec["counters"].items():
            if isinstance(v, bool):
                bucket["counter_totals"][k] += int(v)
            elif isinstance(v, int):
                bucket["counter_totals"][k] += v
        flags = {
            "stereo_actual_ge1": rec["counters"]["n_stereo_actual_views"] >= 1,
            "sweep_acc_stereo": bool(rec["counters"]["sweep_accurate_stereo"]),
            "refined_acc_stereo": bool(rec["counters"]["refined_accurate_stereo"]),
            "consistent_acc_stereo": bool(rec["counters"]["consistent_accurate_stereo"]),
            "field_supported_crossing": rec["field_class"] == "field_supported_crossing_in_3x3x3",
        }
        target = survival_covered if rec["hit"] else survival_missed
        target["total"] += 1
        if rec["hit"]:
            survival["covered"] += 1
        else:
            survival["missed"] += 1
            tally(w32_miss_cats, rec["attribution"]["category"])
            tally(bucket["w32_missed_categories"], rec["attribution"]["category"])
        for k, v in flags.items():
            if v:
                survival[k] += 1
                target[k] += 1
    for bucket in by_region.values():
        bucket["recall_at_tau"] = bucket["covered"] / bucket["total"] if bucket["total"] else None
        bucket["counter_totals"] = dict(bucket["counter_totals"])

    # W31 reproduction (fail closed unless the W31 audit is supplied+matching)
    reproduction = None
    if w31_audit_path is not None:
        if not w31_audit_path.is_file():
            raise AttributionRefusal("w31_audit_missing",
                                     f"W31 audit not found: {w31_audit_path}",
                                     path=str(w31_audit_path))
        w31_doc = _load_json(w31_audit_path, "W31 audit")
        cov = w31_doc.get("coverage_and_holes") or {}
        w31_cats_recorded = cov.get("sample_categories") or {}
        w31_by_region = cov.get("by_region") or {}
        diffs = []
        if dict(w31_cats) != {str(k): int(v) for k, v in w31_cats_recorded.items()}:
            diffs.append({"field": "sample_categories", "ours": w31_cats,
                          "w31": w31_cats_recorded})
        for region, rec in w31_by_region.items():
            ours = by_region.get(region)
            if ours is None or ours["total"] != rec.get("total") or ours["missed"] != rec.get("missed"):
                diffs.append({"field": f"by_region.{region}",
                              "ours": ({"total": ours["total"], "missed": ours["missed"]}
                                       if ours else None),
                              "w31": {"total": rec.get("total"), "missed": rec.get("missed")}})
        reproduction = {"w31_audit_path": str(w31_audit_path),
                        "w31_audit_sha256": sha256_file(w31_audit_path),
                        "differences": diffs}
        if diffs:
            raise AttributionRefusal("w31_reproduction_mismatch",
                                     "W32 sample reproduction disagrees with the W31 audit",
                                     differences=diffs)

    # --- gap analysis (aligned reconstruction vs actual truth geometry)
    gap_analysis = None
    if spheres is not None:
        gap_analysis = analyse_gap(
            recon_vertices, recon_triangles, truth_vertices, truth_triangles,
            spheres, voxel_mm=voxel_mm, gap_radial_max=gap_radial_max,
            tau_mm=tau_mm)
        # W31 vertex-count reproduction inside the gap analysis dict

    audit_doc: dict[str, Any] = {
        "schema": SCHEMA,
        "decision": "attributed (evaluation only; no promotion, no gate change)",
        "kind": kind,
        "inputs": {
            "run_root": str(run_root), "control_path": str(control_path) if control_path else None,
            "reference_path": reference["path"], "reference_sha256": reference["sha256"],
            "truth_path": str(truth_path), "truth_sha256": sha256_file(truth_path),
            "truth_mesh": truth_info,
            "recon_mesh_path": str(mesh_path), "recon_mesh_sha256": sha256_file(mesh_path),
            "recon_mesh": recon_info,
            "model_dir": str(model_dir),
            "manifest_path": str(manifest_path), "manifest_sha256": sha256_file(manifest_path),
            "consistency_path": str(consistency_path),
            "consistency_sha256": sha256_file(consistency_path),
            "extract_support_path": str(extract_support_path),
            "extract_support_sha256": sha256_file(extract_support_path),
            "field_path": str(field_path), "field_sha256": sha256_file(field_path),
            "voxel_path": str(voxel_path),
            "depth_range_path": depth_range["path"],
            "depth_range_sha256": depth_range["sha256"],
            "amdp_checksum_validated_by_stage": checksum_status,
        },
        "run_config_from_artifacts": run_cfg,
        "dimensions": dims,
        "sim3": {"alignment": alignment, "cross_check": sim3["cross_check"],
                 "per_view_residuals": sim3["per_view_residuals"]},
        "camera_correspondence": {
            "view_id_to_name": {str(k): v for k, v in id_to_name.items()},
            "duplicate_centre_groups_view_ids": duplicate_centre_groups,
            "duplicate_pose_groups_by_name": mapping["duplicate_pose_groups"],
        },
        "source_selection": {
            "actual_sources_by_view": {str(k): v for k, v in sources_actual.items()},
            "checks": sources_checks,
            "rule": "manifest depth-N/refine-N recorded sources == recomputed nearest-centre (dist,id), sources_per_view from manifest fingerprint",
        },
        "amdp_header_checks": amdp_header_checks,
        "extraction_component_pruning": {
            "components_before": extract_support.get("components_before"),
            "components_after": extract_support.get("components_after"),
            "removed_components": extract_support.get("removed_components"),
            "removed_faces": extract_support.get("removed_faces"),
            "removed_vertices": extract_support.get("removed_vertices"),
            "removed_area": extract_support.get("removed_area"),
            "policy": extract_support.get("policy"),
            "note": "component-support pruning removed exactly these counts in the retained run; 0 proves this stage lost nothing globally",
        },
        "consistency_record": {
            "min_agree": run_cfg["consistency_min_agree"],
            "tolerance": run_cfg["consistency_tolerance"],
            "mode": run_cfg["consistency_mode"],
            "totals": consistency_doc.get("totals"),
            "votes_totals": consistency_doc.get("votes"),
        },
        "field": {"voxel_size_native": field["voxel_size"],
                  "block_size": field["block_size"], "block_count": field["block_count"],
                  "truncation": field["truncation"], "voxel_mm_via_sim3_scale": voxel_mm},
        "vote_recomputation_validation": {
            "candidates": vote_validation["candidates"],
            "predicted_matches_retained": vote_validation["predicted_matches_retained"],
            "match_fraction": (vote_validation["predicted_matches_retained"]
                               / vote_validation["candidates"]
                               if vote_validation["candidates"] else None),
            "mismatches": vote_validation["mismatches"][:50],
            "note": "vote reason splits are trusted only insofar as this validation matches the retained consistent maps",
        },
        "samples": {"total": n_samples, "seed_for_completeness_sampler": seed + 1,
                    "tau_mm": tau_mm,
                    "covered_at_tau": sum(sample_hit),
                    "missed_at_tau": n_samples - sum(sample_hit),
                    "recall_at_tau": sum(sample_hit) / n_samples if n_samples else None},
        "w31_categories": w31_cats,
        "w31_reproduction": reproduction,
        "w32_missed_categories": w32_miss_cats,
        "by_region": by_region,
        "stage_survival": {"all": survival, "covered": survival_covered,
                           "missed": survival_missed},
        "regions_defined": regions,
        "gap_analysis": gap_analysis,
        "miss_records": miss_records,
        "limitations": [
            "Geometric source usability is a proxy for sweep/PatchMatch photometric support: visibility/patch/centre conditions are necessary per the scoring code, not sufficient (texture, NCC and plane choice decide the retained depth, observed directly in the AMDP maps).",
            "Depth accuracy in mm uses the single global Sim3 scale per view; per-view residual scale error is second-order and bounded by the reported centre residuals.",
            "Exact-pixel depth traces use the production integer pixel for the sample ray; a 3x3 neighbourhood sensitivity is recorded for misses (neighbourhood_rescue_views) so pixel-choice ambiguity is bounded, not hidden.",
            "Visibility uses the W31 pixel-centre first-hit rule; edge-ambiguous sample-view pairs are counted per sample (counters.edge_ambiguous_views) and can only flip a miss between the visibility-adjacent categories.",
            "Consistency vote reasons are a recomputation of the production formula; they are reported with a validation fraction against the retained consistent maps and are not trusted beyond it.",
            "TSDF neighbourhood crossing is a proxy for extractability (the extractor's own sample rule on the same voxels); a supported crossing within 1 voxel does not prove a triangle within tau of the sample, hence the residual unknown category.",
            "Gap shell tolerance is a frozen sensitivity family (1x/2x voxel, tau); bridge conclusions are reported across it, not at a single fitted tolerance.",
        ],
    }
    return audit_doc


def analyse_gap(recon_vertices, recon_triangles, truth_vertices, truth_triangles,
                spheres: dict[str, Any], *, voxel_mm: float,
                gap_radial_max: float, tau_mm: float) -> dict[str, Any]:
    main_c = [float(v) for v in spheres["main_center"]]
    main_r = float(spheres["main_radius"])
    small_c = [float(v) for v in spheres["small_center"]]
    small_r = float(spheres["small_radius"])
    y_lo = main_c[1] + main_r
    y_hi = small_c[1] - small_r
    axis_xz = (main_c[0], main_c[2])

    # truth geometry evidence: vertices lie on the analytic spheres; pole extremes
    def shell_devs(verts, centre, radius):
        return [abs(math.dist(v, centre) - radius) for v in verts]
    truth_main_dev = max(shell_devs(truth_vertices, main_c, main_r), default=None)
    # assign each truth vertex to its nearer sphere shell for reporting
    dev_main, dev_small = [], []
    for v in truth_vertices:
        dm = abs(math.dist(v, main_c) - main_r)
        ds = abs(math.dist(v, small_c) - small_r)
        (dev_main if dm <= ds else dev_small).append(v)
    truth_info = {
        "main_center": main_c, "main_radius": main_r,
        "small_center": small_c, "small_radius": small_r,
        "gap_y_range": [y_lo, y_hi], "gap_width_mm": y_hi - y_lo,
        "truth_vertices_nearer_main_shell": len(dev_main),
        "truth_vertices_nearer_small_shell": len(dev_small),
        "max_shell_deviation_to_assigned_sphere_mm":
            max([abs(math.dist(v, main_c) - main_r) for v in dev_main]
                + [abs(math.dist(v, small_c) - small_r) for v in dev_small] or [None]),
        "truth_mesh_max_y_main_side_mm":
            max((v[1] for v in dev_main), default=None),
        "truth_mesh_min_y_small_side_mm":
            min((v[1] for v in dev_small), default=None),
    }

    verts = [tuple(float(c) for c in v) for v in recon_vertices]
    def radial(p):
        return math.hypot(p[0] - axis_xz[0], p[2] - axis_xz[1])

    in_gap = [p for p in verts if y_lo < p[1] < y_hi and radial(p) < gap_radial_max]
    in_slab_any_radial = [p for p in verts if y_lo < p[1] < y_hi]
    radial_bands: dict[str, int] = {}
    for p in in_slab_any_radial:
        r = radial(p)
        band = ("0-10" if r < 10 else "10-20" if r < 20 else "20-40" if r < 40 else ">=40")
        radial_bands[band] = radial_bands.get(band, 0) + 1
    w30_band = [p for p in verts
                if 61.0 < p[1] < 65.0 and math.hypot(p[0], p[2]) < 10.0]
    gap_vertex_details = {
        "count": len(in_gap),
        "radial_range_mm": [min((radial(p) for p in in_gap), default=None),
                            max((radial(p) for p in in_gap), default=None)],
        "y_range_mm": [min((p[1] for p in in_gap), default=None),
                       max((p[1] for p in in_gap), default=None)],
        "min_distance_outside_both_spheres_mm":
            min((min(math.dist(p, main_c) - main_r, math.dist(p, small_c) - small_r)
                 for p in in_gap), default=None),
        "max_distance_outside_both_spheres_mm":
            max((min(math.dist(p, main_c) - main_r, math.dist(p, small_c) - small_r)
                 for p in in_gap), default=None),
    }

    # per-triangle gap crossings (exact slab clip + radial minimum)
    tri_crossing: list[bool] = []
    tri_crossing_no_vertex = 0
    tri_spans = 0
    for a, b, c in recon_triangles:
        pts = (verts[a], verts[b], verts[c])
        res = triangle_crosses_gap_slab(pts, y_lo, y_hi, gap_radial_max, axis_xz)
        tri_crossing.append(bool(res["crosses"]))
        if res["crosses"] and not res["has_vertex_in_slab_cylinder"]:
            tri_crossing_no_vertex += 1
        if res["spans_slab"]:
            tri_spans += 1

    _vc, tri_comp = mesh_components(verts, recon_triangles)
    n_comp = (max(tri_comp) + 1) if tri_comp else 0

    def shell_flag(tri, centre, radius, tol):
        a, b, c = tri
        return min(sphere_shell_distance(verts[i], centre, radius)
                   for i in (a, b, c)) <= tol

    sensitivities = {}
    for label, tol in (("1x_voxel", voxel_mm), ("2x_voxel", 2 * voxel_mm),
                       ("tau", tau_mm)):
        comp_main = defaultdict(bool); comp_small = defaultdict(bool)
        comp_gap = defaultdict(bool); comp_tris = defaultdict(int)
        for ti, tri in enumerate(recon_triangles):
            comp = tri_comp[ti]
            comp_tris[comp] += 1
            if shell_flag(tri, main_c, main_r, tol):
                comp_main[comp] = True
            if shell_flag(tri, small_c, small_r, tol):
                comp_small[comp] = True
            if tri_crossing[ti]:
                comp_gap[comp] = True
        bridge_comps = sorted(comp for comp in comp_tris
                              if comp_main[comp] and comp_small[comp] and comp_gap[comp])
        merged_comps = sorted(comp for comp in comp_tris
                              if comp_main[comp] and comp_small[comp])
        sensitivities[label] = {
            "shell_tol_mm": float(tol),
            "components_touching_both_shells": len(merged_comps),
            "gap_bridge_components": bridge_comps,
            "gap_bridge_exists": bool(bridge_comps),
        }

    # largest components summary at the primary (2x voxel) tolerance
    tol_primary = 2 * voxel_mm
    comp_stats: dict[int, dict[str, Any]] = {}
    comp_verts_in_gap = defaultdict(int)
    for vi, p in enumerate(verts):
        if y_lo < p[1] < y_hi and radial(p) < gap_radial_max:
            comp_verts_in_gap[_vc[vi]] += 1
    for ti, tri in enumerate(recon_triangles):
        comp = tri_comp[ti]
        st = comp_stats.setdefault(comp, {"triangles": 0, "main_shell": False,
                                          "small_shell": False, "gap_crossing_triangles": 0,
                                          "min_main_shell_mm": None, "min_small_shell_mm": None})
        st["triangles"] += 1
        dm = min(sphere_shell_distance(verts[i], main_c, main_r) for i in tri)
        ds = min(sphere_shell_distance(verts[i], small_c, small_r) for i in tri)
        st["min_main_shell_mm"] = dm if st["min_main_shell_mm"] is None else min(st["min_main_shell_mm"], dm)
        st["min_small_shell_mm"] = ds if st["min_small_shell_mm"] is None else min(st["min_small_shell_mm"], ds)
        if dm <= tol_primary:
            st["main_shell"] = True
        if ds <= tol_primary:
            st["small_shell"] = True
        if tri_crossing[ti]:
            st["gap_crossing_triangles"] += 1
    for comp, st in comp_stats.items():
        st["vertices_in_gap"] = comp_verts_in_gap.get(comp, 0)
        st["component"] = comp
    largest = sorted(comp_stats.values(), key=lambda s: -s["triangles"])[:5]

    return {
        "truth_geometry": truth_info,
        "gap_definition": {
            "y_range_mm": [y_lo, y_hi], "radial_max_mm": gap_radial_max,
            "axis_xz": list(axis_xz),
            "note": "slab between the analytic poles: every point with "
                    "y_lo<y<y_hi is automatically outside both spheres, and "
                    "the truth mesh pole extremes are reported separately",
        },
        "vertices_in_gap_radial10": len(in_gap),
        "vertices_in_gap_details": gap_vertex_details,
        "vertices_in_slab_any_radial": len(in_slab_any_radial),
        "vertices_in_slab_by_radial_band": radial_bands,
        "w30_runner_band_vertices_61_65": len(w30_band),
        "triangles_crossing_gap_slab_radial10": int(sum(tri_crossing)),
        "triangles_crossing_without_vertex_in_gap": int(tri_crossing_no_vertex),
        "triangles_spanning_slab_in_y": int(tri_spans),
        "recon_components_total": n_comp,
        "bridge_sensitivities": sensitivities,
        "largest_components_at_2x_voxel": largest,
        "bridge_definition": (
            "a component containing a main-shell triangle, a small-shell "
            "triangle and a gap-slab-crossing triangle (undirected vertex "
            "connectivity, so a main-to-gap-to-small path exists); triangle "
            "crossings or gap vertices alone are not a bridge"),
    }


# ---------------------------------------------------------------------------
# Batch: the two retained completed positives in scope
# ---------------------------------------------------------------------------

W32_CONTROLS = [
    ("thin-gap-small-part-32", "positive-thin-gap-small-part-32",
     "synthetic_thin_gap_small_part_control"),
    ("ordinary-ring24", "positive-ordinary-ring24",
     "synthetic_measured_like_control"),
]


def audit_w30_subset(w30_root: Path, out_dir: Path, w31_root: Path | None, *,
                     samples: int, seed: int, tau_mm: float) -> dict[str, Any]:
    runs_dir = w30_root / "runs"
    if not runs_dir.is_dir():
        raise AttributionRefusal("w30_runs_missing", f"W30 runs directory missing: {runs_dir}")
    excluded = []
    for entry in sorted(p.name for p in runs_dir.iterdir() if p.is_dir()):
        if entry not in {r for _c, r, _k in W32_CONTROLS}:
            reason = ("excluded unread (not a W32 in-scope completed positive)"
                      if "interrupted" not in entry and not entry.startswith("negative-")
                      else "interrupted/negative; excluded unread")
            excluded.append({"run": entry, "reason": reason})
    summaries = {}
    for control_name, run_name, expected_kind in W32_CONTROLS:
        run_root = runs_dir / run_name
        if not run_root.is_dir():
            raise AttributionRefusal("w30_positive_missing",
                                     f"expected completed positive missing: {run_name}",
                                     run=run_name)
        results_path = run_root / "results.json"
        if not results_path.is_file():
            raise AttributionRefusal("w30_positive_incomplete",
                                     f"completed positive lacks results.json: {run_name}",
                                     run=run_name)
        results_doc = _load_json(results_path, "W30 results")
        control_rel = (results_doc.get("control") or {}).get("path")
        if not control_rel:
            raise AttributionRefusal("w30_positive_incomplete",
                                     f"{run_name} results lack a control path", run=run_name)
        control_path = Path(control_rel)
        control_doc = _load_json(control_path, "W30 control")
        if control_doc.get("kind") != expected_kind:
            raise AttributionRefusal("w30_positive_incomplete",
                                     f"{run_name} control kind mismatch",
                                     run=run_name, kind=control_doc.get("kind"))
        evaluation = control_doc.get("evaluation") or {}
        reference_path = Path(evaluation.get("reference") or
                              (control_path.parent / "evaluation" / "reference-cameras.json"))
        truth_path = Path(evaluation.get("truth") or
                          (control_path.parent / "evaluation" / "truth.ply"))
        regions: list[dict[str, Any]] = []
        spheres = None
        if control_name == "thin-gap-small-part-32":
            obj = control_doc.get("object") or {}
            try:
                small_centre = [float(v) for v in obj["small_center_mm"]]
                small_radius = float(obj["small_radius_mm"])
                main_centre = [float(v) for v in obj["main_center_mm"]]
                main_radius = float(obj["main_radius_mm"])
            except (KeyError, TypeError, ValueError) as error:
                raise AttributionRefusal("w30_positive_incomplete",
                                         "thin-gap control lacks object centres/radii",
                                         run=run_name) from error
            regions = [
                {"name": "small_part", "kind": "sphere", "centre": small_centre,
                 "radius": small_radius, "radius_tolerance_factor": 1.01},
                {"name": "main_part", "kind": "sphere", "centre": main_centre,
                 "radius": main_radius, "radius_tolerance_factor": 1.01},
            ]
            spheres = {"main_center": main_centre, "main_radius": main_radius,
                       "small_center": small_centre, "small_radius": small_radius}
        w31_audit_path = None
        if w31_root is not None:
            candidate = w31_root / "runs" / control_name / "audit.json"
            if candidate.is_file():
                w31_audit_path = candidate
            else:
                raise AttributionRefusal("w31_audit_missing",
                                         f"W31 audit for {control_name} missing under {w31_root}",
                                         path=str(candidate))
        audit_doc = audit_single(
            control_path=control_path, control_document=control_doc,
            run_root=run_root, reference_path=reference_path, truth_path=truth_path,
            model_dir=run_root / "native" / "align",
            dense_dir=run_root / "native" / "dense",
            mesh_path=run_root / "native" / "dense" / "mesh.ply",
            results_path=results_path, w31_audit_path=w31_audit_path,
            samples=samples, seed=seed, tau_mm=tau_mm,
            regions=regions, spheres=spheres)
        out_path = out_dir / "runs" / control_name / "audit.json"
        _write_json(out_path, audit_doc)
        gap = audit_doc.get("gap_analysis") or {}
        summaries[control_name] = {
            "control": control_name, "run": run_name, "kind": expected_kind,
            "audit_path": str(out_path), "audit_sha256": sha256_file(out_path),
            "samples": audit_doc["samples"],
            "w31_categories": audit_doc["w31_categories"],
            "w32_missed_categories": audit_doc["w32_missed_categories"],
            "by_region_recall": {k: v["recall_at_tau"]
                                 for k, v in audit_doc["by_region"].items()},
            "by_region_missed": {k: v["missed"] for k, v in audit_doc["by_region"].items()},
            "stage_survival": audit_doc["stage_survival"],
            "vote_validation": audit_doc["vote_recomputation_validation"],
            "extraction_component_pruning": audit_doc["extraction_component_pruning"],
            "gap": ({k: gap.get(k) for k in
                     ("vertices_in_gap_radial10", "vertices_in_slab_any_radial",
                      "w30_runner_band_vertices_61_65",
                      "triangles_crossing_gap_slab_radial10",
                      "triangles_crossing_without_vertex_in_gap",
                      "recon_components_total", "bridge_sensitivities")}
                    if gap else None),
            "w31_reproduction": audit_doc["w31_reproduction"],
        }
    summary = {
        "schema": SCHEMA_SUMMARY,
        "decision": "attribution complete (evaluation only; no promotion, no gate change)",
        "w30_root": str(w30_root),
        "excluded_unread": excluded,
        "samples_per_control": samples, "seed": seed, "tau_mm": tau_mm,
        "controls": summaries,
    }
    _write_json(out_dir / "SUMMARY.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("audit", help="attribute one retained run")
    one.add_argument("--control", type=Path)
    one.add_argument("--run-root", type=Path, required=True)
    one.add_argument("--reference", type=Path, required=True)
    one.add_argument("--truth", type=Path, required=True)
    one.add_argument("--model", type=Path, required=True)
    one.add_argument("--dense", type=Path, required=True)
    one.add_argument("--mesh", type=Path, required=True)
    one.add_argument("--results", type=Path)
    one.add_argument("--w31-audit", type=Path)
    one.add_argument("--out", type=Path, required=True)
    one.add_argument("--samples", type=int, default=3000)
    one.add_argument("--seed", type=int, default=12345)
    one.add_argument("--tau-mm", type=float, default=5.0)
    batch = sub.add_parser("audit-w30", help="attribute the two in-scope W30 positives")
    batch.add_argument("--w30-root", type=Path, required=True)
    batch.add_argument("--w31-root", type=Path)
    batch.add_argument("--out-dir", type=Path, required=True)
    batch.add_argument("--samples", type=int, default=3000)
    batch.add_argument("--seed", type=int, default=12345)
    batch.add_argument("--tau-mm", type=float, default=5.0)
    args = parser.parse_args(argv)
    try:
        if args.command == "audit":
            result = audit_single(
                control_path=args.control.resolve() if args.control else None,
                control_document=None,
                run_root=args.run_root.resolve(), reference_path=args.reference.resolve(),
                truth_path=args.truth.resolve(), model_dir=args.model.resolve(),
                dense_dir=args.dense.resolve(), mesh_path=args.mesh.resolve(),
                results_path=args.results.resolve() if args.results else None,
                w31_audit_path=args.w31_audit.resolve() if args.w31_audit else None,
                samples=args.samples, seed=args.seed, tau_mm=args.tau_mm)
            _write_json(args.out, result)
            print(json.dumps({"decision": result["decision"], "out": str(args.out),
                              "w32_missed_categories": result["w32_missed_categories"]},
                             indent=2, sort_keys=True))
            return 0
        summary = audit_w30_subset(
            args.w30_root.resolve(), args.out_dir.resolve(),
            args.w31_root.resolve() if args.w31_root else None,
            samples=args.samples, seed=args.seed, tau_mm=args.tau_mm)
        print(json.dumps({"decision": summary["decision"],
                          "controls": list(summary["controls"]),
                          "excluded_unread": summary["excluded_unread"]},
                         indent=2, sort_keys=True))
        return 0
    except AttributionRefusal as error:
        print(json.dumps({"decision": "refuse", "code": error.code,
                          "reason": error.reason, "details": error.details},
                         indent=2, sort_keys=True))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
