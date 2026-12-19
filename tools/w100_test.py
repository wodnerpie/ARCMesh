#!/usr/bin/env python3
"""W100 unit/red tests (fresh synthetic data only; scratch under --scratch).

Covers: W99 conservation/pairing helpers reused by reference (incl. the
exactly-15 W98 omission red case), FN_normal headroom tier logic and
gate-flip arithmetic on synthetic rows, the frozen decision-rule table,
the W95 majority/sum predicate mirror, frozen-command determinism
(4 commands, sphere/doublecone, phase 83, equal budgets), fixture
manifest consistency, and a W88 mini finalization round-trip.
"""

import argparse
import copy
import math
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from w99_test import bucket, make_row, minimal_run  # noqa: E402  (by reference)
from w99_evaluate import (  # noqa: E402  (by reference, unedited)
    check_paired_rows,
    check_run,
    geometry_texels_per_unit,
)
from w100_evaluate import (  # noqa: E402
    CSV_HEADER,
    DEV_RUNS,
    PAIRED_FIXTURES,
    build_main_commands,
    decision_rule,
    doublecone_outcome,
    fn_normal_analysis,
    fn_tier_flags,
    support_outcome,
)
from w88_verdict import (  # noqa: E402
    append_stage_record,
    finalize_results,
    verify_manifest,
    write_strict_json_exclusive,
)


def arg_after(cmd, flag):
    return cmd[cmd.index(flag) + 1]


def w95_mirror(dots):
    """Independent W95 majority/sum mirror for the predicate table."""
    positive = sum(1 for d in dots if d > 0.0)
    majority_fail = positive < 2
    sum_fail = not (sum(dots) > 0.0)
    return majority_fail, sum_fail, majority_fail or sum_fail


def make_fn_row(idx, comp=0, area=0.1):
    key = (str(idx), "0", str(idx), str(idx), "0", str(comp),
           f"{area:.15g}", f"{float(idx) + 0.5:.15g}", "0", "0")
    return (key, 0, 1, 0, "neither", "FN_normal", comp, area, -1.0, 1)


def make_valid_row(idx, comp=0, area=0.1):
    key = (str(idx), "0", str(idx), str(idx), "0", str(comp),
           f"{area:.15g}", f"{float(idx) + 0.5:.15g}", "0", "0")
    return (key, 1, 1, 1, "valid", "PAINTED", comp, area, -1.0, 1)


def blank_diag(**overrides):
    diag = {}
    for name in CSV_HEADER:
        diag[name] = -1.0
    diag.update({
        "shadow_candidate_views": -1, "shadow_best_candidate": -1,
        "paintable_aw": -1,
        "tap_level_own_tri_weight": -1.0, "tap_level_own_comp_weight": -1.0,
        "tap_level_backside_weight": -1.0,
        "tap_base_own_tri_count": -1, "tap_base_own_comp_count": -1,
        "dot_aw_geom": -2.0, "dot_normals": -2.0, "aw_len": 0.0,
        "neigh_min_dot_geom": 1.0, "vertex_spread_min_dot": 1.0,
        "w95_fail_any": 0, "geom_only_views": 1, "interp_only_views": 0,
        "both_facing_views": 0, "shadow_geom_views": 0,
        "shadow_full_pass_views": 0, "shadow_depth_fail_views": 0,
        "shadow_mesh_fail_views": 0,
    })
    diag.update(overrides)
    return diag


def synth_mesh(n_valid, fn_diags, comp=0):
    rows = []
    diags = []
    idx = 0
    for _ in range(n_valid):
        rows.append(make_valid_row(idx, comp))
        diags.append(blank_diag())
        idx += 1
    for d in fn_diags:
        rows.append(make_fn_row(idx, comp))
        diags.append(d)
        idx += 1
    return rows, diags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", required=True)
    args = ap.parse_args()
    failures = []

    def check(name, condition):
        print(f"{'ok' if condition else 'FAIL'}: {name}")
        if not condition:
            failures.append(name)

    # --- W99 helpers by reference: conservation + exactly-15 omission.
    run = minimal_run()
    check("conservation accepts consistent run", check_run(run) == [])
    ceil = run["census"]["ceilings"]
    fn_interp = sum(run["census"]["attribution"][k]["count"]
                    for k in ("FN_depth", "FN_meshray", "FN_sampling", "FN_other"))
    w98_identity_value = run["census"]["status"]["valid"]["count"] \
        - ceil["painted_but_not_interp"] + fn_interp
    check("W98 identity omits exactly 15 texels",
          ceil["paintable_interp_covered"] - w98_identity_value == 15)
    omitted = copy.deepcopy(run)
    omitted["census"]["ceilings"]["paintable_interp_covered"] = w98_identity_value
    check("omitted-cell interp ceiling detected", check_run(omitted) != [])

    rows_a = [make_row(i, 1, 1, 1, "valid", "PAINTED") for i in range(6)]
    check("paired identical keys pass", check_paired_rows(rows_a, copy.deepcopy(rows_a)) == [])
    rows_b = copy.deepcopy(rows_a)
    key = list(rows_b[2][0]); key[6] = "999"
    rows_b[2] = (tuple(key),) + rows_b[2][1:]
    check("paired area mismatch detected", check_paired_rows(rows_a, rows_b) != [])

    # --- Geometry density + support outcomes.
    check("geometry density formula",
          abs(geometry_texels_per_unit(4.0) - math.sqrt(131072.0 / 4.0)) < 1e-12)
    good = {"validFractionDedup": 0.995, "validAreaFraction": 0.995}
    check("sphere support outcome global only",
          support_outcome(good, {"eligibleGe16": 3, "fail99Count": 1})
          == "SUPPORT_CLOSES_GLOBAL_NOT_PER_COMPONENT")
    check("doublecone outcome closes all",
          doublecone_outcome(good, {"eligibleGe16": 3, "fail99Count": 0})
          == "DOUBLECONE_CLOSES_GLOBAL_AND_PER_COMPONENT")
    check("doublecone outcome global fail",
          doublecone_outcome({"validFractionDedup": 0.98, "validAreaFraction": 0.995},
                             {"eligibleGe16": 0, "fail99Count": 0})
          == "DOUBLECONE_DOES_NOT_CLOSE_GLOBAL")

    # --- CSV header shape.
    check("csv header 60 unique cols", len(CSV_HEADER) == 60 and len(set(CSV_HEADER)) == 60)
    check("csv header keeps W99 key prefix",
          CSV_HEADER[:10] == ["x", "y", "slot", "source_triangle", "chart",
                              "component_id", "area", "world_x", "world_y", "world_z"])

    # --- Tier sentinel handling.
    flags = fn_tier_flags(blank_diag())
    check("sentinel diag reaches only t0",
          flags == {"t0": True, "t_loose": False, "t_best": False,
                    "t_defensible": False, "t_strict": False, "t_aw": False})

    # --- Tier counting on a synthetic mesh: 90 valid + 10 FN.
    d_strict = blank_diag(shadow_candidate_views=2, shadow_best_candidate=1,
                          paintable_aw=1, tap_level_own_tri_weight=0.8,
                          tap_level_own_comp_weight=0.2, tap_level_backside_weight=0.0,
                          tap_base_own_tri_count=3, tap_base_own_comp_count=1)
    d_loose_only = blank_diag(shadow_candidate_views=1, shadow_best_candidate=0,
                              tap_level_own_tri_weight=0.8, tap_level_own_comp_weight=0.2,
                              tap_level_backside_weight=0.0,
                              tap_base_own_tri_count=3, tap_base_own_comp_count=1)
    d_best_foreign = blank_diag(shadow_candidate_views=1, shadow_best_candidate=1,
                                tap_level_own_tri_weight=0.1, tap_level_own_comp_weight=0.0,
                                tap_level_backside_weight=0.9,
                                tap_base_own_tri_count=0, tap_base_own_comp_count=0)
    d_def_not_strict = blank_diag(shadow_candidate_views=1, shadow_best_candidate=1,
                                  tap_level_own_tri_weight=0.2, tap_level_own_comp_weight=0.4,
                                  tap_level_backside_weight=0.0,
                                  tap_base_own_tri_count=1, tap_base_own_comp_count=2)
    rest = [blank_diag(paintable_aw=1) for _ in range(3)] + [blank_diag() for _ in range(3)]
    rows, diags = synth_mesh(90, [d_strict, d_loose_only, d_best_foreign,
                                  d_def_not_strict] + rest)
    analysis = fn_normal_analysis(rows, diags)
    tiers = analysis["tiers"]
    check("tier counts nested exact",
          tiers["t0"]["count"] == 10 and tiers["t_loose"]["count"] == 4
          and tiers["t_best"]["count"] == 3 and tiers["t_defensible"]["count"] == 2
          and tiers["t_strict"]["count"] == 1 and tiers["t_aw"]["count"] == 4)
    check("t0 flips global+comp (90+10 of 100), defensible does not",
          tiers["t0"]["globalFlip"] and tiers["t0"]["compFlips"]
          and not tiers["t_defensible"]["globalFlip"]
          and not tiers["t_defensible"]["compFlips"])
    check("fn aggregates present", analysis["fnNormalCount"] == 10
          and analysis["distinctSourceTrianglesFn"] == 10)

    # --- Decision-rule table.
    # Warranted: 97 valid + 3 FN all defensible/strict/loose -> flip at 100.
    d_ok = blank_diag(shadow_candidate_views=1, shadow_best_candidate=1,
                      tap_level_own_tri_weight=0.9, tap_level_own_comp_weight=0.1,
                      tap_level_backside_weight=0.0,
                      tap_base_own_tri_count=4, tap_base_own_comp_count=0)
    rows_w, diags_w = synth_mesh(97, [copy.deepcopy(d_ok) for _ in range(3)])
    analysis_w = fn_normal_analysis(rows_w, diags_w)
    label, detail = decision_rule({"ordinary": analysis_w})
    check("decision warranted on defensible flip",
          label == "BOUNDED_NORMAL_DIAGNOSTIC_CANDIDATE_WARRANTED"
          and detail["ordinary"]["warrantedMesh"])

    # Tap-limited: same flip only at t_loose/t0 (taps foreign).
    d_foreign = blank_diag(shadow_candidate_views=1, shadow_best_candidate=1,
                           tap_level_own_tri_weight=0.0, tap_level_own_comp_weight=0.0,
                           tap_level_backside_weight=0.0,
                           tap_base_own_tri_count=0, tap_base_own_comp_count=0)
    rows_f, diags_f = synth_mesh(97, [copy.deepcopy(d_foreign) for _ in range(3)])
    analysis_f = fn_normal_analysis(rows_f, diags_f)
    label_f, _detail_f = decision_rule({"ordinary": analysis_f})
    check("decision tap-limited on loose-only flip",
          label_f == "NOT_WARRANTED_TAP_OR_SHADOW_LIMITED")

    # No flip: 90 valid + 3 FN + 7 genuine G texels (covered 100);
    # even T0 reaches only 93/100.
    rows_n, diags_n = synth_mesh(90, [copy.deepcopy(d_ok) for _ in range(3)])
    for j in range(7):
        idx = 93 + j
        gkey = (str(idx), "0", str(idx), str(idx), "0", "0", "0.1",
                f"{float(idx) + 0.5:.15g}", "0", "0")
        rows_n.append((gkey, 0, 0, 0, "neither", "G_facing_geom_all", 0, 0.1, -1.0, 0))
        diags_n.append(blank_diag())
    analysis_n = fn_normal_analysis(rows_n, diags_n)
    label_n, _detail_n = decision_rule({"ordinary": analysis_n})
    check("decision no-gate-flip", label_n == "NOT_WARRANTED_NO_GATE_FLIP")

    # --- W95 predicate mirror table.
    check("w95 mirror all-negative both fail",
          w95_mirror([-1.0, -1.0, -1.0]) == (True, True, True))
    check("w95 mirror sum-only fail at zero sum",
          w95_mirror([0.5, 0.5, -1.0]) == (False, True, True))
    check("w95 mirror pass", w95_mirror([0.5, 0.5, 0.1]) == (False, False, False))
    check("w95 mirror majority-only fail",
          w95_mirror([0.5, -0.1, -0.1]) == (True, False, True))

    # --- Frozen commands: deterministic, equal budgets, fresh phase.
    probe = Path("D:/ARCMesh/W100-prospective-20261213/build/Release/w100_probe_cand.exe")
    results = Path("D:/ARCMesh/W100-prospective-20261213/results")
    cmds1 = build_main_commands(probe, results)
    cmds2 = build_main_commands(probe, results)
    check("main commands deterministic", cmds1 == cmds2 and len(cmds1) == 4)
    joined = " ".join(" ".join(c) for c in cmds1).lower()
    check("main commands have no heldout/W72 strings",
          "heldout" not in joined and "held-out" not in joined and "w72" not in joined)
    for flag, want in (("--views", "24"), ("--elevation-deg", "40.0"),
                       ("--azimuth-phase-deg", "83.0"), ("--target-covered-texels", "131072.0"),
                       ("--image-size", "512"), ("--atlas-cap", "2048"), ("--gutter", "4"),
                       ("--coverage-fraction", "0.7"), ("--distance-factor", "3.0")):
        check(f"main commands equal {flag}={want}",
              all(arg_after(c, flag) == want for c in cmds1))
    check("main rigs are sphere/doublecone x2",
          [arg_after(c, "--rig") for c in cmds1]
          == ["sphere", "doublecone", "sphere", "doublecone"])

    # --- Control table matches fixture generator.
    from w100_make_fixtures import build_fixtures
    fixtures = build_fixtures()
    dev_fixtures = {d["fixture"] for d in DEV_RUNS}
    check("control labels == fixture labels", dev_fixtures == set(fixtures.keys()))
    paired_ok = all(
        sorted(d["rig"] for d in DEV_RUNS if d["fixture"] == name) == ["doublecone", "sphere"]
        and fixtures[name][1]["mode"] == "paired"
        for name in PAIRED_FIXTURES)
    check("paired fixtures have sphere/doublecone dev runs", paired_ok)
    single_ok = True
    for name in ("inverted_plate", "fold_flap", "occluded_inverted_plate"):
        entries = [d for d in DEV_RUNS if d["fixture"] == name]
        single_ok = single_ok and len(entries) == 1 and entries[0]["rig"] == "single" \
            and fixtures[name][1]["mode"] == "single"
    check("single fixtures match generator rigs", single_ok)

    # --- W88 strict finalization mini-root + stage red cases.
    Path(args.scratch).mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="w100-test-", dir=str(Path(args.scratch))))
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
    check("mini verify from disk", verify_manifest(results_dir)["verified"] == 2)
    try:
        append_stage_record(results_dir, {"stage": "preflight"}, expected_sequence=seq)
        check("append after manifest refused", False)
    except Exception:
        check("append after manifest refused", True)

    if failures:
        print(f"w100_test FAILURES={failures}")
        return 1
    print("w100_test ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
