#!/usr/bin/env python3
"""W93 synthetic unit validation (evaluation only).

Preserves the W91/W92 tests BY REFERENCE (tools/w92_test.py runs the
W91 attribution suite and the W92 overlay-decision / validator
blind-spot cases unedited) and adds W93 cases:

  * writer width mirrors: production rule (count <= 65536) vs W93
    candidate rule (referenced max < 65535) over the boundary table
    (maxima 65534/65535/65536, unused capacity, split crossings);
  * validator mirrors (w93_analyze expectations): production accepts
    a within-range 65535 beyond slot 64 and at slot 0 (duplicate
    position), candidate rejects the first reserved element anywhere;
    production capacity-rejects a value-safe UINT16 accessor over
    >65536 vertices, candidate accepts it; UINT32 reserved rejected;
  * float32 sliver preflight for BOTH parameter sets: the packed
    pattern is exactly [nondegenerate, degenerate, degenerate,
    nondegenerate] (representable + deliberately collapsed);
  * generated-overlay transform: exactly three hunks, production
    thresholds gone, reserved/width strings present, and a mutated
    source (threshold text changed) is refused.

Scratch under W93_TEST_SCRATCH (default the W93 diag root), retained.
Run: python tools/w93_test.py  (exit 0 = all pass)
"""

import os
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import w91_test as wt  # noqa: E402
import w92_test as w92t  # noqa: E402
from w92_analyze import scan_triangles  # noqa: E402
from w93_analyze import expected_cand_validation, expected_prod_validation  # noqa: E402
from w93_make_controls import (  # noqa: E402
    DEV, PROSPECTIVE, float32_denominators, load_spec, sliver_mix,
    write_spec, identity_atlas,
)
from w93_make_overlay import transform_text  # noqa: E402

FAILURES = []
REPO = Path(__file__).resolve().parent.parent


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}")
    if not cond:
        FAILURES.append(name)


def prod_uint16(count):
    return count <= 65536


def cand_uint16(max_ref):
    return max_ref < 65535


def width_tests():
    # (count, max_ref, prod_u16, cand_u16)
    cases = [
        (65535, 65534, True, True),
        (65536, 65534, True, True),    # unused trailing vertex: both safe
        (65536, 65535, True, False),   # production emits reserved 65535 (bug)
        (65537, 65535, False, False),
        (65537, 65536, False, False),
        (65540, 65534, False, True),   # unused capacity: candidate stays UINT16
        (65533, 4, True, True),        # split_stay baseline
        (65535, 65534, True, True),    # split_stay candidate (65535 verts)
        (65536, 65535, True, False),   # split_cross candidate
        (65538, 65537, False, False),  # split_from_unused candidate
        (4, 3, True, True),
    ]
    for count, mx, ep, ec in cases:
        check(f"width_count{count}_max{mx}", prod_uint16(count) == ep and cand_uint16(mx) == ec,
              f"prod={prod_uint16(count)} cand={cand_uint16(mx)}")


def _data_for(count, flat, comp):
    """Minimal validator-expectation data: one passing +Z triangle repeated."""
    pos = np.zeros((count, 3), dtype=np.float32)
    idx = np.array(flat, dtype=np.int64).reshape(-1, 3)
    nor = np.tile(np.array([(0.0, 0, 1)], dtype=np.float32), (count, 1))
    # positions: grid so any referenced triple is nondegenerate CCW-ish in z=0
    for i in range(count):
        pos[i] = (i % 256, i // 256, 0.0)
    idx_clip = np.minimum(idx, count - 1)  # scan only; reserved check precedes winding
    scan = scan_triangles(pos[idx_clip], nor[idx_clip])
    return {"pos": pos, "flat": np.array(flat, dtype=np.int64), "componentType": comp,
            "scan": scan}


def validator_tests():
    # 70000 vertices impossible to build cheaply per-element in python loop for
    # positions is fine at 65540 scale; use smaller counts where the logic is
    # identical, plus the real 65536 case for the reserved-in-range checks.
    # (a) reserved 65535 at slot 0 element 0, count 65536: prod ok, cand rejects
    d = _data_for(65536, [65535, 1, 2, 0, 1, 2], 5123)
    # winding: triangle (65535,1,2) positions (255,255),(1,0),(2,0) -> geo -Z?
    # normals +Z dots negative may trip winding; force pass by checking only
    # the reserved/capacity fragment: use a triangle whose geo is +Z:
    # vertices 0:(0,0) 1:(1,0) 256:(0,1) form +Z; put 65535's position = vertex0's
    d["pos"][65535] = d["pos"][0]
    _tri = d["pos"][np.array([65535, 1, 256, 0, 1, 256])].reshape(2, 3, 3)
    _nor = np.zeros((2, 3, 3), dtype=np.float32)
    _nor[:, :, 2] = 1.0
    d["scan"] = scan_triangles(_tri, _nor)
    d["flat"] = np.array([65535, 1, 256, 0, 1, 256], dtype=np.int64)
    ep = expected_prod_validation(d)
    ec = expected_cand_validation(d)
    check("validator_prod_accepts_reserved_slot0", ep == {"ok": True, "errors": []}, str(ep))
    check("validator_cand_rejects_reserved_slot0",
          ec["ok"] is False and ec["errors"][0].startswith("index 65535 at element 0"), str(ec))
    # (b) reserved beyond slot 64: prod blind (winding), cand rejects at element
    flat = []
    tris = []
    for s in range(90):
        tris.append([0, 1, 256])
    tris[89] = [65535, 1, 256]
    flat = [v for t in tris for v in t]
    d2 = _data_for(65536, flat, 5123)
    d2["pos"][65535] = d2["pos"][0]
    _nor90 = np.zeros((90, 3, 3), dtype=np.float32)
    _nor90[:, :, 2] = 1.0
    d2["scan"] = scan_triangles(
        d2["pos"][np.array(flat)].reshape(90, 3, 3), _nor90)
    ep2 = expected_prod_validation(d2)
    ec2 = expected_cand_validation(d2)
    check("validator_prod_blind_post64_reserved", ep2 == {"ok": True, "errors": []}, str(ep2))
    check("validator_cand_rejects_post64_reserved",
          ec2["ok"] is False and "element 267" in ec2["errors"][0], str(ec2))
    # (c) value-safe UINT16 over 65537 vertices: prod capacity-rejects, cand ok
    d3 = _data_for(65537, [0, 1, 256], 5123)
    ep3 = expected_prod_validation(d3)
    ec3 = expected_cand_validation(d3)
    check("validator_prod_capacity_rejects_65537",
          ep3 == {"ok": False, "errors": ["UINT16 indices cannot address 65537 vertices"]}, str(ep3))
    check("validator_cand_accepts_value_safe_65537", ec3 == {"ok": True, "errors": []}, str(ec3))
    # (d) UINT32 reserved maximum rejected by candidate scan
    d4 = _data_for(10, [0, 1, 4294967295], 5125)
    ec4 = expected_cand_validation(d4)
    check("validator_cand_rejects_uint32_reserved",
          ec4["ok"] is False and "4294967295 at element 2" in ec4["errors"][0], str(ec4))
    # (e) plain out-of-range still rejected by both (first such element)
    d5 = _data_for(10, [0, 1, 10], 5123)
    check("validator_both_reject_out_of_range",
          expected_prod_validation(d5)["ok"] is False
          and expected_cand_validation(d5)["ok"] is False
          and expected_cand_validation(d5)["errors"] ==
          ["index 10 at element 2 is out of range for 10 vertices"],
          str(expected_cand_validation(d5)))


def sliver_tests(scratch):
    for set_name, params in (("dev", DEV["sliver"]), ("prospective", PROSPECTIVE["sliver"])):
        mesh = sliver_mix(params)
        path = scratch / f"sliver-{set_name}.w93spec"
        write_spec(path, mesh, identity_atlas(mesh), [tuple(t) for t in mesh.tris],
                   list(range(len(mesh.tris))))
        spec = load_spec(path)
        dens = float32_denominators(spec)
        from w93_make_controls import float32_slot_areas
        _area, nondeg = float32_slot_areas(spec)
        pattern = [bool(x) for x in nondeg]
        check(f"sliver_float32_pattern_{set_name}",
              pattern == [True, False, False, True] and dens["nondegenerate"] == 2
              and dens["degenerate"] == 2,
              f"pattern={pattern} dens={dens}")


def overlay_transform_tests():
    src = (REPO / "src" / "geometry" / "glb.cpp").read_text(encoding="utf-8")
    out = transform_text(src)
    check("overlay_writer_rule", "maxReferencedIndex < 65535u" in out
          and "vertexCount <= 65536" not in out)
    check("overlay_capacity_removed", "vertexCount > 65536" not in out
          and "UINT16 indices cannot address" not in out)
    check("overlay_reserved_strings",
          "reserved UINT16 primitive-restart value" in out
          and "reserved UINT32 primitive-restart value" in out)
    # exactly the three hunks: line counts of unchanged common lines preserved
    src_lines = src.splitlines()
    out_lines = out.splitlines()
    # writer +10 lines, capacity -1 line, reserved +19 lines = +28 net
    check("overlay_only_additive_hunks",
          len(out_lines) - len(src_lines) == 28,
          f"src={len(src_lines)} out={len(out_lines)}")
    mutated = src.replace("vertexCount <= 65536", "vertexCount <= 1")
    try:
        transform_text(mutated)
        check("overlay_refuses_mutated_source", False, "no error raised")
    except ValueError:
        check("overlay_refuses_mutated_source", True)


def main():
    scratch_env = os.environ.get("W93_TEST_SCRATCH")
    scratch = Path(scratch_env) if scratch_env else \
        Path("D:/ARCMesh/W93-diag-20261213/test-scratch")
    scratch = scratch / f"run-{uuid.uuid4().hex[:8]}"
    scratch.mkdir(parents=True, exist_ok=True)

    # Preserved W91/W92 tests by reference (W92 main runs W91's suite).
    wt.predicate_tests()
    wt.classify_tests()
    wt.edge_tests()
    wt.axis_fit_test()
    wt.finalization_tests(scratch)
    check("w91_preserved_tests_all_pass", not wt.FAILURES, f"w91 failures={wt.FAILURES}")
    w92t.overlay_tests()
    w92t.scan_and_validation_tests()
    check("w92_preserved_tests_all_pass", not w92t.FAILURES, f"w92 failures={w92t.FAILURES}")

    width_tests()
    validator_tests()
    sliver_tests(scratch)
    overlay_transform_tests()
    print(f"W93TEST failures={FAILURES} w91failures={wt.FAILURES} w92failures={w92t.FAILURES}")
    return 1 if FAILURES or wt.FAILURES or w92t.FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
