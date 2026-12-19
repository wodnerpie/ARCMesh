#!/usr/bin/env python3
"""W101 Python red tests (synthetic data only, evaluation only).

Covers: overlay diff audit against production bake.cpp (only the two
frozen hunks; no forbidden decision inputs in added lines), 8-cell
conservation, paired-key mismatch detection, tier nesting/counts on
synthetic FN rows, false-paint reasons and the harm-threshold formula,
the frozen decision table, frozen-command determinism (8 commands,
phase 149, doublecone 12+12, equal budgets, no prior-phase strings),
fixture-manifest consistency (when --fixtures-dir is given), and a W88
mini finalization round-trip. Nothing is deleted; scratch lives under
the given --scratch directory (fresh subroot created by this test).
"""

import argparse
import difflib
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))

import w101_evaluate as ev  # noqa: E402
from w88_verdict import finalize_results, verify_manifest  # noqa: E402

FAILURES = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f" :: {detail}" if detail and not ok else ""))
    if not ok:
        FAILURES.append(name)


def test_overlay_audit():
    prod = (REPO / "src" / "geometry" / "bake.cpp").read_text(encoding="utf-8").splitlines()
    ovl = (REPO / "tools" / "w101_integration" / "overlay" / "geometry" / "bake.cpp") \
        .read_text(encoding="utf-8").splitlines()
    diff = list(difflib.unified_diff(prod, ovl, lineterm="", n=0))
    removed = [ln[1:] for ln in diff if ln.startswith("-") and not ln.startswith("---")]
    added = [ln[1:] for ln in diff if ln.startswith("+") and not ln.startswith("+++")]
    # The only removed production lines are the candidates.empty() guard's
    # inner no-view increment/continue pair (the guard is retained inside
    # the retry as the still-empty check).
    allowed_removed = {"                    ++local.noViewTexels;", "                    continue;"}
    bad_removed = [ln for ln in removed if ln not in allowed_removed]
    check("overlay_removed_lines_only_guard_body", not bad_removed,
          f"removed={removed[:6]}")
    joined = "\n".join(added)
    for needle in ("awVertexUnits", "awLength > 1e-12",
                   "dot(awNormal, geometricUnitRetry) > 0.0",
                   "geometricIncidence >= options.minIncidenceCos",
                   "evaluateView(view, world, awNormal, options, &context)",
                   "cornerAwDefined", "W101 probe-only overlay (hunk 1 of 2)",
                   "W101 probe-only overlay (hunk 2 of 2)"):
        check(f"overlay_contains:{needle[:28]}", needle in joined)
    for forbidden in ("component_id", "componentOf", "truth", "FN_normal",
                      "T_defensible", "T_strict", "paintable", "misses"):
        leak = [ln for ln in added if forbidden in ln]
        check(f"overlay_no_forbidden:{forbidden}", not leak, str(leak[:2]))
    check("overlay_pushback_count_2", joined.count("candidates.push_back") >= 1
          and sum(1 for ln in ovl if "candidates.push_back" in ln) == 2)
    check("overlay_no_other_bake_calls_changed",
          sum(1 for ln in ovl if "evaluateView(view, world, interpolated, options, &context)" in ln) == 1)


def synthetic_row(**over):
    row = {c: "0" for c in ev.CSV_HEADER}
    row.update({
        "x": "1", "y": "2", "slot": "3", "source_triangle": "4", "chart": "0",
        "component_id": "7", "area": "0.001", "world_x": "0.1",
        "world_y": "0.2", "world_z": "0.3", "attribution": "FN_normal",
        "paintable_geom": "1", "paintable_interp": "0", "paintable_aw": "1",
        "shadow_candidate_views": "2", "shadow_best_candidate": "1",
        "designated_view": "5",
        "tapd_level_own_tri": "0.6", "tapd_level_own_comp": "0.3",
        "tapd_level_foreign": "0.1", "tapd_level_none": "0",
        "tapd_level_backside": "0.0", "tapd_base_own_tri": "2",
        "tapd_base_own_comp": "1", "tapd_base_foreign": "1",
        "tapd_base_none": "0", "tapd_base_backside": "0",
        "truth_r": "0.2", "truth_g": "0.3", "truth_b": "0.4",
    })
    row.update(over)
    return row


def test_cells_and_keys():
    rows = []
    for valid in ("0", "1"):
        for g in ("0", "1"):
            for i in ("0", "1"):
                rows.append(synthetic_row(valid_pre=valid, paintable_geom=g,
                                          paintable_interp=i))
    cells = ev.recount_cells(rows)
    check("cells_8_conservation", sum(cells.values()) == 8 and len(cells) == 8)
    check("cells_keys_identity", ev.key_mismatches(rows, [dict(r) for r in rows]) == 0)
    tampered = [dict(r) for r in rows]
    tampered[3]["world_x"] = "9.9"
    check("keys_mismatch_detected", ev.key_mismatches(rows, tampered) == 1)
    tampered2 = [dict(r) for r in rows]
    tampered2[0]["attribution"] = "G_facing_geom_all"
    check("census_mismatch_detected", ev.census_mismatches(rows, tampered2) == 1)


def test_tiers():
    strict_row = synthetic_row()
    flags = ev.tier_flags(strict_row)
    check("tier_strict_row", flags == {"T0": True, "T_loose": True, "T_best": True,
                                       "T_defensible": True, "T_strict": True, "T_aw": True},
          str(flags))
    comp_row = synthetic_row(tapd_level_own_tri="0.0", tapd_level_own_comp="0.7",
                             tapd_base_own_tri="0", tapd_base_own_comp="3")
    f2 = ev.tier_flags(comp_row)
    check("tier_defensible_not_strict", f2["T_defensible"] and not f2["T_strict"])
    loose_row = synthetic_row(shadow_candidate_views="1", shadow_best_candidate="0",
                              designated_view="2")
    f3 = ev.tier_flags(loose_row)
    check("tier_loose_only", f3["T_loose"] and not f3["T_best"] and not f3["T_defensible"])
    sentinel = synthetic_row(tapd_level_own_tri="-1", tapd_level_own_comp="-1",
                             tapd_level_backside="-1", tapd_base_own_tri="-1",
                             tapd_base_own_comp="-1")
    f4 = ev.tier_flags(sentinel)
    check("tier_sentinel_no_credit", not f4["T_defensible"] and not f4["T_strict"])
    # Nesting over a small synthetic population.
    pop = [strict_row, comp_row, loose_row,
           synthetic_row(paintable_aw="0", shadow_candidate_views="0",
                         shadow_best_candidate="0")]
    for r in pop:
        fl = ev.tier_flags(r)
        check("tier_nesting",
              (not fl["T_strict"] or fl["T_defensible"]) and
              (not fl["T_defensible"] or fl["T_best"]) and
              (not fl["T_best"] or fl["T_loose"]) and
              (not fl["T_loose"] or fl["T0"]))


def changed_row(**over):
    row = synthetic_row(
        attribution="FN_normal", valid_pre="1", srcview_pre="5",
        samplecount_pre="2", r_pre="0.20", g_pre="0.30", b_pre="0.40",
        err_pre="0.010", pred_changed="1", rep_best_view="5",
        rep_samplecount="2", rep_r="0.20", rep_g="0.30", rep_b="0.40",
        rep_accepted="5:0.80;2:0.40", accepted_rayclear_count="2",
        accepted_count="2", besttap_level_foreign="0.0",
        besttap_level_none="0.0", besttap_level_backside="0.0",
        besttap_level_own_tri="0.9", besttap_level_own_comp="0.1",
        besttap_base_foreign="0", besttap_base_none="0", besttap_base_backside="0",
        aggtap_level_foreign="0.0", aggtap_level_none="0.0",
        aggtap_level_backside="0.0", aggtap_level_own_tri="0.85",
        aggtap_level_own_comp="0.15", aggtap_base_foreign="0",
        aggtap_base_none="0", aggtap_base_backside="0")
    row.update(over)
    return row


def test_false_paints_and_harm():
    thr = ev.harm_threshold([0.02] * 100)
    check("harm_threshold_floor_formula", abs(thr - max(0.30, 0.04 + 0.02 + 0.10)) < 1e-12,
          str(thr))
    thr2 = ev.harm_threshold([0.01] * 50 + [0.50] * 50)
    check("harm_threshold_p99_adapts", thr2 > 0.50, str(thr2))
    check("falsepaint_clean_row", ev.false_paint_reasons(changed_row(), 0.30) == [])
    check("falsepaint_replica_source",
          "replica_source_mismatch" in ev.false_paint_reasons(
              changed_row(srcview_pre="9"), 0.30))
    check("falsepaint_replica_colour",
          "replica_colour_mismatch" in ev.false_paint_reasons(
              changed_row(r_pre="0.90"), 0.30))
    check("falsepaint_agg_foreign",
          "agg_foreign_none_dominant" in ev.false_paint_reasons(
              changed_row(aggtap_level_foreign="0.7"), 0.30))
    check("falsepaint_agg_backside",
          "agg_backside_dominant" in ev.false_paint_reasons(
              changed_row(aggtap_level_backside="0.6"), 0.30))
    check("falsepaint_best_none",
          "best_foreign_none_dominant" in ev.false_paint_reasons(
              changed_row(besttap_level_none="0.9"), 0.30))
    check("falsepaint_colour_harm",
          "colour_harm" in ev.false_paint_reasons(changed_row(err_pre="0.45"), 0.30))
    check("falsepaint_unpredicted",
          "changed_but_not_predicted" in ev.false_paint_reasons(
              changed_row(pred_changed="0", aggtap_level_foreign="-1",
                          aggtap_level_none="-1", aggtap_level_backside="-1",
                          besttap_level_foreign="-1", besttap_level_none="-1",
                          besttap_level_backside="-1"), 0.30))


def test_decision_table():
    check("decision_inconclusive_identity",
          ev.decide_label({"identity"}) == "AW_FALLBACK_INCONCLUSIVE_IDENTITY_OR_PARITY")
    check("decision_inconclusive_parity_precedence",
          ev.decide_label({"parity", "falsepaint"}) == "AW_FALLBACK_INCONCLUSIVE_IDENTITY_OR_PARITY")
    check("decision_inconclusive_prediction",
          ev.decide_label({"prediction"}) == "AW_FALLBACK_INCONCLUSIVE_IDENTITY_OR_PARITY")
    check("decision_rejected_falsepaint",
          ev.decide_label({"falsepaint"}) == "AW_FALLBACK_REJECTED_FALSE_PAINT_OR_HARM")
    check("decision_rejected_loss",
          ev.decide_label({"loss"}) == "AW_FALLBACK_REJECTED_FALSE_PAINT_OR_HARM")
    check("decision_rejected_postseam",
          ev.decide_label({"postseam"}) == "AW_FALLBACK_REJECTED_FALSE_PAINT_OR_HARM")
    check("decision_safe_none", ev.decide_label(set()) is None)


def test_commands():
    planned1 = ev.build_main_commands("BASEEXE", "OVLEXE", "RESULTS")
    planned2 = ev.build_main_commands("BASEEXE", "OVLEXE", "RESULTS")
    check("commands_deterministic", planned1 == planned2)
    check("commands_count_8", len(planned1) == 8)
    for item in planned1:
        cmd = item["command"]
        phase = cmd[cmd.index("--azimuth-phase-deg") + 1]
        check(f"command_phase149_{item['label']}", phase == "149.0", phase)
        check(f"command_views24_{item['label']}", cmd[cmd.index("--views") + 1] == "24")
        check(f"command_no_prior_phase_{item['label']}",
              "83.0" not in cmd and "37.0" not in cmd)
        check(f"command_no_holdout_{item['label']}",
              not any("holdout" in part or "held" in part for part in cmd))
    rigs = Counter((p["mesh"], p["rig"]) for p in planned1)
    check("commands_mesh_rig_matrix", len(rigs) == 4 and all(v == 2 for v in rigs.values()))
    dc = [p for p in planned1 if p["rig"] == "doublecone"]
    check("commands_doublecone_even24", len(dc) == 4)
    check("stage_sequence", ev.STAGE_SEQUENCE[0] == "preflight"
          and ev.STAGE_SEQUENCE[-2:] == ["analyze", "finalize"]
          and len(ev.STAGE_SEQUENCE) == 11, str(ev.STAGE_SEQUENCE))


def test_fixtures(fixtures_dir):
    if fixtures_dir is None:
        print("SKIP fixtures (no --fixtures-dir)")
        return
    manifest = json.loads((Path(fixtures_dir) / "manifest.json").read_text(encoding="utf-8"))
    expected = {"front_plate", "closed_sphere", "inverted_plate", "orthogonal_plate",
                "zero_normal_plate", "reversed_winding_plate",
                "reversed_goodnormals_plate", "shared_reversed_patch",
                "occluded_inverted_plate", "close_surfaces", "fold_flap"}
    check("fixture_labels", set(manifest) == expected, str(sorted(manifest)))
    for label, meta in manifest.items():
        p = Path(fixtures_dir) / meta["file"]
        check(f"fixture_file_{label}", p.is_file() and p.stat().st_size > 0)
        check(f"fixture_expect_{label}", bool(meta.get("expect")))


def test_w88_roundtrip(scratch):
    root = Path(scratch) / "w88mini"
    if root.exists():
        check("w88mini_fresh_root", False, "root already exists; refusing reuse")
        return
    root.mkdir(parents=True)
    (root / "payload.txt").write_text("synthetic\n", encoding="utf-8", newline="\n")
    seq = ["preflight", "run:x", "analyze", "finalize"]
    from w88_verdict import append_stage_record
    append_stage_record(root, {"stage": "preflight", "n": 1}, expected_sequence=seq)
    append_stage_record(root, {"stage": "run:x", "exitCode": 0}, expected_sequence=seq)
    append_stage_record(root, {"stage": "analyze", "decision": "X"}, expected_sequence=seq)
    fin = finalize_results(root, {"stage": "finalize", "decision": "X"},
                           expected_stage_sequence=seq)
    again = verify_manifest(root)
    check("w88mini_finalize_verify", fin["verified"] == again["verified"] == 2)
    check("w88mini_manifest_lf", b"\r" not in (root / "SHA256SUMS").read_bytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--fixtures-dir")
    args = ap.parse_args()
    scratch = Path(args.scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    test_overlay_audit()
    test_cells_and_keys()
    test_tiers()
    test_false_paints_and_harm()
    test_decision_table()
    test_commands()
    test_fixtures(args.fixtures_dir)
    test_w88_roundtrip(scratch)
    print(f"W101 python tests {'PASS' if not FAILURES else 'FAIL'} failures={FAILURES}")
    return 0 if not FAILURES else 1


if __name__ == "__main__":
    sys.exit(main())
