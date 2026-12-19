#!/usr/bin/env python3
"""W99 unit/red tests (fresh synthetic data only; scratch under --scratch).

Covers: corrected cross-tab conservation (including the W98 identity
omission as a red case with exactly 15 omitted texels), painted-but-
not-geometric accounting, mismatched paired texel keys/positions/
areas, paired loss/recovery counting, parity/stage failure labelling,
geometry-density formula, frozen-command determinism/equal budgets,
fixture-manifest consistency with the evaluator control table, and a
W88 strict-finalization mini-root verified in-process.
"""

import argparse
import copy
import math
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from w99_evaluate import (  # noqa: E402
    ALL_BUCKETS,
    CROSSTAB_CELLS,
    DEV_RUNS,
    PAIRED_FIXTURES,
    build_main_commands,
    capture_label,
    check_paired_rows,
    check_run,
    geometry_texels_per_unit,
    paired_analysis,
    recount_rows,
    support_outcome,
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
    attribution["FN_normal"] = bucket(3, 0.3)
    attribution["FN_depth"] = bucket(1, 0.1)
    attribution["FN_meshray"] = bucket(1, 0.1)
    attribution["G_facing_geom_all"] = bucket(17, 1.7)
    attribution["G_occluded_all_facing"] = bucket(5, 0.5)
    crosstab = {
        "valid_geom_interp": bucket(10, 1.0),
        "valid_not_geom_interp": bucket(2, 0.2),      # painted absent geom
        "valid_geom_not_interp": bucket(0, 0.0),
        "valid_not_geom_not_interp": bucket(1, 0.1),  # painted absent both
        "notvalid_geom_not_interp": bucket(3, 0.3),   # == FN_normal
        "notvalid_geom_interp": bucket(2, 0.2),       # FN_depth + FN_meshray
        "notvalid_not_geom_interp": bucket(15, 1.5),  # W98-omitted cell
        "notvalid_not_geom_not_interp": bucket(7, 0.7),
    }
    assert set(crosstab) == set(CROSSTAB_CELLS)
    components = [{
        "census_id": 0, "faces": 40, "vertices": 20, "covered": 40, "valid": 13,
        "gutter_only": 0, "neither": 27, "area_covered": 4.0, "area_neither": 2.7,
        "attribution": copy.deepcopy(attribution),
    }]
    return {
        "census": {
            "covered_dedup": 40,
            "status": {
                "valid": bucket(13, 1.3),
                "gutter_only": bucket(0, 0.0),
                "neither": bucket(27, 2.7),
            },
            "attribution": attribution,
            "crosstab": crosstab,
            # geom cells: 10+0+3+2 = 15; interp cells: 10+2+2+15 = 29
            "ceilings": {"paintable_geom_covered": 15, "paintable_interp_covered": 29,
                         "painted_but_not_geom": 3, "painted_but_not_interp": 1},
            "area_weighting": {"covered_area": 4.0},
            "parity": {"mismatch_pred_painted_invalid": 0,
                       "mismatch_pred_unpainted_valid": 0, "source_not_visible": 0},
            "ray_validation": {"mismatches": 0},
            "components": components,
        },
        "bake": {"valid_texels": 13, "no_view_texels": 27},
        "texture_counts": {"valid_only": 13, "both": 0},
        "metrics": {"triangle_texels": 40, "observed_texels": 13,
                    "coverage_fraction_of_texels_inside_triangles": 13 / 40},
    }


def make_row(idx, valid, geom, interp, status, attribution, comp=0, area=0.25):
    key = (str(idx), "0", str(idx), str(idx), "0", str(comp),
           f"{area:.15g}", f"{float(idx) + 0.5:.15g}", "0", "0")
    return (key, valid, geom, interp, status, attribution, comp, area, -1.0, geom)


def arg_after(cmd, flag):
    return cmd[cmd.index(flag) + 1]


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
    check("label UNSUPPORTED (G 22/27)", capture_label(run, []) == "UNSUPPORTED_GEOMETRY_DOMINANT")

    # W98 identity omission red case: old identity misses exactly the 15.
    ceil = run["census"]["ceilings"]
    fn_interp = sum(run["census"]["attribution"][k]["count"]
                    for k in ("FN_depth", "FN_meshray", "FN_sampling", "FN_other"))
    w98_identity_value = run["census"]["status"]["valid"]["count"] - ceil["painted_but_not_interp"] + fn_interp
    check("W98 identity omits exactly 15 texels",
          ceil["paintable_interp_covered"] - w98_identity_value == 15)

    omitted = copy.deepcopy(run)
    omitted["census"]["ceilings"]["paintable_interp_covered"] = w98_identity_value
    check("omitted-cell interp ceiling detected", check_run(omitted) != [])

    zeroed = copy.deepcopy(run)
    zeroed["census"]["crosstab"]["notvalid_not_geom_interp"] = bucket(0, 0.0)
    check("zeroed omission cell detected", check_run(zeroed) != [])
    check("zeroed omission cell label RECORDS_INSUFFICIENT",
          capture_label(zeroed, check_run(zeroed)) == "RECORDS_INSUFFICIENT")

    painted_not_geom = copy.deepcopy(run)
    painted_not_geom["census"]["ceilings"]["painted_but_not_geom"] = 0
    check("painted-but-not-geom miscount detected (geom does not bound paint)",
          check_run(painted_not_geom) != [])

    broken = copy.deepcopy(run)
    broken["census"]["attribution"]["FN_normal"] = bucket(5, 0.3)
    check("conservation detects attribution sum", check_run(broken) != [])

    parity = copy.deepcopy(run)
    parity["census"]["parity"]["source_not_visible"] = 1
    check("label PARITY_FAIL on source_not_visible",
          capture_label(parity, []) == "PARITY_FAIL")

    empty = copy.deepcopy(run)
    empty["census"]["status"] = {"valid": bucket(40, 4.0), "gutter_only": bucket(0, 0.0),
                                 "neither": bucket(0, 0.0)}
    empty["census"]["attribution"] = {k: bucket() for k in ALL_BUCKETS}
    empty["census"]["crosstab"] = {name: bucket() for name in CROSSTAB_CELLS}
    empty["census"]["crosstab"]["valid_geom_interp"] = bucket(40, 4.0)
    empty["census"]["ceilings"] = {"paintable_geom_covered": 40, "paintable_interp_covered": 40,
                                   "painted_but_not_geom": 0, "painted_but_not_interp": 0}
    empty["census"]["components"][0].update({"covered": 40, "valid": 40, "neither": 0,
                                             "area_covered": 4.0, "area_neither": 0.0})
    empty["census"]["components"][0]["attribution"] = {k: bucket() for k in ALL_BUCKETS}
    empty["bake"] = {"valid_texels": 40, "no_view_texels": 0}
    empty["texture_counts"] = {"valid_only": 40, "both": 0}
    check("label NO_UNPAINTED", capture_label(empty, check_run(empty)) == "NO_UNPAINTED")

    # Paired keys: identical passes; area/position/length/duplicates detected.
    rows_a = [make_row(i, 1, 1, 1, "valid", "PAINTED") for i in range(6)]
    check("paired identical keys pass", check_paired_rows(rows_a, copy.deepcopy(rows_a)) == [])
    rows_b = copy.deepcopy(rows_a)
    key = list(rows_b[2][0]); key[6] = "999"
    rows_b[2] = (tuple(key),) + rows_b[2][1:]
    check("paired area mismatch detected", check_paired_rows(rows_a, rows_b) != [])
    rows_c = copy.deepcopy(rows_a)
    key = list(rows_c[3][0]); key[7] = "-1.5"
    rows_c[3] = (tuple(key),) + rows_c[3][1:]
    check("paired position mismatch detected", check_paired_rows(rows_a, rows_c) != [])
    check("paired length mismatch detected", check_paired_rows(rows_a, rows_a[:-1]) != [])
    rows_dup = copy.deepcopy(rows_a)
    rows_dup[1] = rows_dup[0]
    check("paired duplicate keys detected", check_paired_rows(rows_a, rows_dup) != [])

    # CSV recount + paired loss/recovery counting.
    recount = recount_rows(rows_a)
    check("csv recount cells", recount["covered"] == 6
          and recount["crosstab"]["valid_geom_interp"]["count"] == 6
          and recount["paintableGeomCovered"] == 6
          and recount["paintableInterpCovered"] == 6)
    sphere_rows = [
        make_row(0, 1, 1, 1, "valid", "PAINTED"),
        make_row(1, 1, 1, 1, "valid", "PAINTED"),
        make_row(2, 1, 1, 1, "valid", "PAINTED"),
        make_row(3, 0, 0, 0, "neither", "G_occluded_all_facing"),
        make_row(4, 0, 1, 1, "neither", "FN_depth"),
        make_row(5, 0, 0, 0, "neither", "G_facing_geom_all"),
    ]
    ring_rows = [
        make_row(0, 1, 1, 1, "valid", "PAINTED"),
        make_row(1, 0, 0, 0, "neither", "G_facing_geom_all"),
        make_row(2, 0, 1, 0, "neither", "FN_normal"),
        make_row(3, 1, 1, 1, "valid", "PAINTED"),
        make_row(4, 0, 0, 1, "neither", "G_facing_geom_all"),
        make_row(5, 0, 0, 0, "neither", "G_facing_geom_all"),
    ]
    check("paired fixture keys identical", check_paired_rows(sphere_rows, ring_rows) == [])
    paired = paired_analysis(sphere_rows, ring_rows)
    check("paired losses/recoveries counted",
          paired["lossesSphereValidRingNotvalid"] == 2
          and paired["recoveriesRingValidSphereNotvalid"] == 1
          and paired["netSphereMinusRing"] == 1
          and paired["bothValid"] == 1 and paired["bothNotvalid"] == 2
          and paired["lossesByRingAttribution"]["G_facing_geom_all"]["count"] == 1
          and paired["lossesByRingAttribution"]["FN_normal"]["count"] == 1
          and paired["recoveriesBySphereAttribution"]["G_occluded_all_facing"]["count"] == 1)

    # Support-alone descriptive outcome rule.
    good_summary = {"validFractionDedup": 0.995, "validAreaFraction": 0.995}
    check("support outcome all pass",
          support_outcome(good_summary, {"eligibleGe16": 3, "fail99Count": 0})
          == "SUPPORT_CLOSES_GLOBAL_AND_PER_COMPONENT")
    check("support outcome global only",
          support_outcome(good_summary, {"eligibleGe16": 3, "fail99Count": 1})
          == "SUPPORT_CLOSES_GLOBAL_NOT_PER_COMPONENT")
    check("support outcome global fail",
          support_outcome({"validFractionDedup": 0.98, "validAreaFraction": 0.995},
                          {"eligibleGe16": 0, "fail99Count": 0})
          == "SUPPORT_DOES_NOT_CLOSE_GLOBAL")

    # Geometry density formula.
    check("geometry density formula",
          abs(geometry_texels_per_unit(4.0) - math.sqrt(131072.0 / 4.0)) < 1e-12)
    try:
        geometry_texels_per_unit(0.0)
        check("geometry density zero area rejected", False)
    except ValueError:
        check("geometry density zero area rejected", True)

    # Frozen commands: deterministic, equal budgets, no held-out/prior-rig strings.
    probe = Path("D:/ARCMesh/W99-prospective-20261212/build/Release/w99_probe_cand.exe")
    results = Path("D:/ARCMesh/W99-prospective-20261212/results")
    cmds1 = build_main_commands(probe, results)
    cmds2 = build_main_commands(probe, results)
    check("main commands deterministic", cmds1 == cmds2 and len(cmds1) == 6)
    joined = " ".join(" ".join(c) for c in cmds1).lower()
    check("main commands have no heldout/W72/W98 strings",
          "heldout" not in joined and "held-out" not in joined and "w72" not in joined
          and "w98" not in joined and "w29" not in joined)
    for flag, want in (("--views", "24"), ("--elevation-deg", "40.0"),
                       ("--azimuth-phase-deg", "37.0"), ("--target-covered-texels", "131072.0"),
                       ("--image-size", "512"), ("--atlas-cap", "2048"), ("--gutter", "4"),
                       ("--coverage-fraction", "0.7"), ("--distance-factor", "3.0")):
        check(f"main commands equal {flag}={want}",
              all(arg_after(c, flag) == want for c in cmds1))
    check("main rigs are yring/zring/sphere x2",
          [arg_after(c, "--rig") for c in cmds1]
          == ["yring", "zring", "sphere", "yring", "zring", "sphere"])

    # Control table matches fixture generator labels/modes.
    from w99_make_fixtures import build_fixtures
    fixtures = build_fixtures()
    dev_fixtures = {d["fixture"] for d in DEV_RUNS}
    check("control labels == fixture labels", dev_fixtures == set(fixtures.keys()))
    paired_ok = all(
        sorted(d["rig"] for d in DEV_RUNS if d["fixture"] == name) == ["sphere", "yring", "zring"]
        and fixtures[name][1]["mode"] == "paired"
        for name in PAIRED_FIXTURES)
    check("paired fixtures have yring/zring/sphere dev runs", paired_ok)
    single_ok = all(
        [d for d in DEV_RUNS if d["fixture"] == name][0]["rig"] == fixtures[name][1]["rig"]
        for name in ("occluded_plate", "flipped_normal_plate"))
    check("single fixtures match generator rigs", single_ok)

    # W88 strict finalization mini-root + stage failure red cases.
    Path(args.scratch).mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="w99-test-", dir=str(Path(args.scratch))))
    results_dir = root / "results"
    results_dir.mkdir(parents=True)
    seq = ["preflight", "finalize"]
    try:
        append_stage_record(results_dir, {"stage": "finalize"}, expected_sequence=seq)
        check("out-of-sequence stage append refused", False)
    except Exception:
        check("out-of-sequence stage append refused", True)
    append_stage_record(results_dir, {"stage": "preflight", "note": "test"}, expected_sequence=seq)
    payload = results_dir / "payload.json"
    write_strict_json_exclusive(payload, {"ok": True})
    result = finalize_results(results_dir, {"stage": "finalize", "summarySha256": "0" * 64},
                              expected_stage_sequence=seq)
    check("mini finalize entries", result["entries"] == 2)
    verified = verify_manifest(results_dir)
    check("mini verify from disk", verified["verified"] == 2)
    try:
        append_stage_record(results_dir, {"stage": "preflight"}, expected_sequence=seq)
        check("append after manifest refused", False)
    except Exception:
        check("append after manifest refused", True)

    if failures:
        print(f"w99_test FAILURES={failures}")
        return 1
    print("w99_test ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
