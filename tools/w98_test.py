#!/usr/bin/env python3
"""W98 unit tests (fresh synthetic data only; scratch under --scratch).

Covers: census conservation checker (accept + detect), descriptive
label logic, frozen-command determinism (no held-out/W72 strings),
fixture-manifest consistency with the evaluator control table, and a
W88 strict-finalization mini-root verified in-process.
"""

import argparse
import copy
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from w98_evaluate import (  # noqa: E402
    ALL_BUCKETS,
    CONTROLS,
    build_main_commands,
    capture_label,
    check_run,
)
from w88_verdict import (  # noqa: E402
    append_stage_record,
    finalize_results,
    verify_manifest,
    write_strict_json_exclusive,
)


def bucket(count=0, area=0.0):
    return {"count": count, "area": area}


def minimal_run():
    attribution = {k: bucket() for k in ALL_BUCKETS}
    attribution["G_occluded_all_facing"] = bucket(2, 0.2)
    attribution["FN_normal"] = bucket(1, 0.1)
    components = [{
        "census_id": 0, "faces": 10, "vertices": 8, "covered": 13, "valid": 10,
        "gutter_only": 0, "neither": 3, "area_covered": 1.3, "area_neither": 0.3,
        "attribution": copy.deepcopy(attribution),
    }]
    return {
        "census": {
            "covered_dedup": 13,
            "status": {
                "valid": bucket(10, 1.0),
                "gutter_only": bucket(0, 0.0),
                "neither": bucket(3, 0.3),
            },
            "attribution": attribution,
            # paintableGeom = valid-paintedNotGeom + FN sum = (10-0) + 1
            # paintableInterp = (10-0) + (FN_depth+meshray+sampling+other=0) = 10
            "ceilings": {"paintable_geom_covered": 11, "paintable_interp_covered": 10,
                         "painted_but_not_geom": 0, "painted_but_not_interp": 0},
            "area_weighting": {"covered_area": 1.3},
            "parity": {"mismatch_pred_painted_invalid": 0,
                       "mismatch_pred_unpainted_valid": 0, "source_not_visible": 0},
            "ray_validation": {"mismatches": 0},
            "components": components,
        },
        "bake": {"valid_texels": 10, "no_view_texels": 3},
        "texture_counts": {"valid_only": 10, "both": 0},
        "metrics": {"triangle_texels": 13, "observed_texels": 10,
                    "coverage_fraction_of_texels_inside_triangles": 10 / 13},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", required=True)
    args = ap.parse_args()
    failures = []

    def check(name, condition):
        print(f"{'ok' if condition else 'FAIL'}: {name}")
        if not condition:
            failures.append(name)

    run = minimal_run()
    check("conservation accepts consistent run", check_run(run) == [])
    check("label MIXED (G 2/3, FN 1/3 -> G>=50% actually dominant)",
          capture_label(run, []) == "UNSUPPORTED_GEOMETRY_DOMINANT")

    broken = copy.deepcopy(run)
    broken["census"]["attribution"]["FN_normal"] = bucket(5, 0.1)
    check("conservation detects attribution sum", check_run(broken) != [])
    check("label RECORDS_INSUFFICIENT on conservation fail",
          capture_label(broken, check_run(broken)) == "RECORDS_INSUFFICIENT")

    parity = copy.deepcopy(run)
    parity["census"]["parity"]["source_not_visible"] = 1
    check("label PARITY_FAIL on source_not_visible",
          capture_label(parity, []) == "PARITY_FAIL")

    empty = copy.deepcopy(run)
    # NO_UNPAINTED: all covered valid.
    empty["census"]["status"]["neither"] = bucket(0, 0.0)
    empty["census"]["attribution"] = {k: bucket() for k in ALL_BUCKETS}
    empty["census"]["covered_dedup"] = 10
    empty["census"]["components"][0]["covered"] = 10
    empty["census"]["components"][0]["neither"] = 0
    empty["census"]["components"][0]["attribution"] = {k: bucket() for k in ALL_BUCKETS}
    empty["census"]["ceilings"] = {"paintable_geom_covered": 10, "paintable_interp_covered": 10,
                                   "painted_but_not_geom": 0, "painted_but_not_interp": 0}
    empty["bake"]["no_view_texels"] = 0
    empty["census"]["area_weighting"]["covered_area"] = 1.0
    empty["census"]["components"][0]["area_covered"] = 1.0
    check("label NO_UNPAINTED", capture_label(empty, check_run(empty)) == "NO_UNPAINTED")

    # Frozen commands: deterministic, no held-out/W72 content.
    cmds1 = build_main_commands(Path("D:/ARCMesh/W98-prospective-20261212/build/Release/w98_probe_cand.exe"),
                                Path("D:/ARCMesh/W98-prospective-20261212/results"))
    cmds2 = build_main_commands(Path("D:/ARCMesh/W98-prospective-20261212/build/Release/w98_probe_cand.exe"),
                                Path("D:/ARCMesh/W98-prospective-20261212/results"))
    check("main commands deterministic", cmds1 == cmds2 and len(cmds1) == 4)
    joined = " ".join(" ".join(c) for c in cmds1).lower()
    check("main commands have no heldout/W72 strings",
          "heldout" not in joined and "held-out" not in joined and "w72" not in joined
          and "w29" not in joined)

    # Control table matches fixture generator labels/rigs.
    from w98_make_fixtures import build_fixtures
    fixtures = build_fixtures()
    check("control labels == fixture labels",
          {c["label"] for c in CONTROLS} == set(fixtures.keys()))
    check("control rigs match fixtures",
          all(c["rig"] == fixtures[c["label"]][1]["rig"] for c in CONTROLS))

    # W88 strict finalization mini-root (fresh scratch subdir).
    root = Path(tempfile.mkdtemp(prefix="w98-test-", dir=str(Path(args.scratch))))
    results = root / "results"
    results.mkdir(parents=True)
    seq = ["preflight", "finalize"]
    append_stage_record(results, {"stage": "preflight", "note": "test"}, expected_sequence=seq)
    payload = results / "payload.json"
    write_strict_json_exclusive(payload, {"ok": True})
    result = finalize_results(results, {"stage": "finalize", "summarySha256": "0" * 64},
                              expected_stage_sequence=seq)
    check("mini finalize entries", result["entries"] == 2)
    verified = verify_manifest(results)
    check("mini verify from disk", verified["verified"] == 2)
    try:
        append_stage_record(results, {"stage": "preflight"}, expected_sequence=seq)
        check("append after manifest refused", False)
    except Exception:
        check("append after manifest refused", True)

    if failures:
        print(f"w98_test FAILURES={failures}")
        return 1
    print("w98_test ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
