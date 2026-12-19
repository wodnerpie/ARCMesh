#!/usr/bin/env python3
"""W89 synthetic validation (evaluation only).

Tiny hand-checkable arrays only; no DEV2/fixture/prospective data.
Covers ties/zero/partial/foreign/cap, conservative rcat/level
handling, truth-independence, decision labels, and W88 strict
finalization reuse (incl. post-exit verification). Scratch under
W89_TEST_SCRATCH (or TEMP) RETAINED; nothing deleted.

Run: python tools/w89_test.py   (exit 0 = all pass)
"""
import os
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

from w88_verdict import (  # noqa: E402
    FinalizationError, StrictJsonError, append_stage_record, finalize_results,
    load_strict_json, sha256_file, strict_dumps, strict_loads, verify_manifest,
    write_strict_json_exclusive,
)
from w89_policy import (  # noqa: E402
    CLASS_CLEAN, CLASS_FOREIGN, CLASS_MISSING, CLASS_MIXED, CLASS_UNKNOWN,
    RCAT_ALL_VALID, RCAT_BAD_INPUT, RCAT_DIM_MISMATCH, RCAT_MISSING_DEPTH,
    RCAT_NOTL0, RCAT_PARTIAL, RCAT_ZERO_SUPPORT, STAGE_ANCHOR,
    STAGE_CAP_DROPPED, STAGE_CONTRIBUTOR, STAGE_DISAGREEMENT,
    blend_colors, counterfactual_weights, decide_label,
    evaluation_only_splits, texel_errors,
)

FAILURES = []


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}")
    if not cond:
        FAILURES.append(name)


def expect_raises(name, fn, kinds):
    try:
        fn()
    except kinds as exc:
        check(name, True, f"raised {type(exc).__name__}")
        return
    except Exception as exc:
        check(name, False, f"wrong exception {type(exc).__name__}: {exc}")
        return
    check(name, False, "no exception raised")


def pol(valid, level, rcat, stage, wn):
    return counterfactual_weights(
        np.array(valid, dtype=bool), np.array(level, dtype=np.uint8),
        np.array(rcat, dtype=np.uint8), np.array(stage, dtype=np.uint8),
        np.array(wn, dtype=np.float64))


def close(a, b, tol=1e-12):
    return bool(np.allclose(np.asarray(a, dtype=np.float64),
                            np.asarray(b, dtype=np.float64), atol=tol, rtol=0.0))


def policy_tests():
    # 1 partial only, no trigger -> exact unchanged copies.
    p = pol([[True], [True]], [[0], [0]], [[RCAT_PARTIAL], [RCAT_PARTIAL]],
            [[STAGE_ANCHOR], [STAGE_CONTRIBUTOR]], [[0.7], [0.3]])
    check("partial_only_unchanged", close(p["wcf"][:, 0], [0.7, 0.3])
          and not p["affected"][0] and not np.any(p["drop"]))
    # Partial anchor dropped by clean contributor.
    p = pol([[True], [True]], [[0], [0]], [[RCAT_PARTIAL], [RCAT_ALL_VALID]],
            [[STAGE_ANCHOR], [STAGE_CONTRIBUTOR]], [[0.4], [0.6]])
    check("anchor_partial_dropped", close(p["wcf"][:, 0], [0.0, 1.0])
          and bool(p["affected"][0]) and close(p["retainedSum"][0], 0.6))
    # Clean anchor retained, partial contributor dropped.
    p = pol([[True], [True]], [[0], [0]], [[RCAT_ALL_VALID], [RCAT_PARTIAL]],
            [[STAGE_ANCHOR], [STAGE_CONTRIBUTOR]], [[0.25], [0.75]])
    check("clean_anchor_retained", close(p["wcf"][:, 0], [1.0, 0.0]))
    # Cap/disagreement clean views never trigger (even with stored wn>0 anomaly).
    for stg, nm in ((STAGE_CAP_DROPPED, "cap"), (STAGE_DISAGREEMENT, "disagree")):
        p = pol([[True], [True]], [[0], [0]], [[RCAT_PARTIAL], [RCAT_ALL_VALID]],
                [[STAGE_ANCHOR], [stg]], [[0.5], [0.5]])
        check(f"unselected_clean_no_trigger_{nm}", not p["affected"][0]
              and close(p["wcf"][:, 0], [0.5, 0.5]))
    # Accepted zero-weight clean never triggers (zero tie).
    p = pol([[True], [True]], [[0], [0]], [[RCAT_PARTIAL], [RCAT_ALL_VALID]],
            [[STAGE_ANCHOR], [STAGE_CONTRIBUTOR]], [[1.0], [0.0]])
    check("zero_weight_clean_no_trigger", not p["affected"][0])
    # Multiple clean triggers (tie): relative weights preserved.
    p = pol([[True], [True], [True]], [[0], [0], [0]],
            [[RCAT_PARTIAL], [RCAT_ALL_VALID], [RCAT_ALL_VALID]],
            [[STAGE_ANCHOR], [STAGE_CONTRIBUTOR], [STAGE_CONTRIBUTOR]],
            [[0.5], [0.3], [0.2]])
    check("multi_trigger_relative_weights", close(p["wcf"][:, 0], [0.0, 0.6, 0.4]))
    # Equal-weight partial/clean tie still drops the partial.
    p = pol([[True], [True]], [[0], [0]], [[RCAT_PARTIAL], [RCAT_ALL_VALID]],
            [[STAGE_ANCHOR], [STAGE_CONTRIBUTOR]], [[0.5], [0.5]])
    check("equal_weight_tie_drops_partial", close(p["wcf"][:, 0], [0.0, 1.0]))
    # Clean present but no partial: exact copy, no renormalization arithmetic.
    p = pol([[True], [True]], [[0], [0]], [[RCAT_ALL_VALID], [RCAT_ALL_VALID]],
            [[STAGE_ANCHOR], [STAGE_CONTRIBUTOR]], [[0.333], [0.667]])
    check("no_partial_exact_copy", close(p["wcf"][:, 0], [0.333, 0.667], tol=0.0)
          and not p["affected"][0])
    # Level>0 never triggers/drops; rcat 0/3/4/5/6 never trigger/drop.
    for lvl, rc, nm in ((1, RCAT_ALL_VALID, "level1_clean"),
                        (2, RCAT_PARTIAL, "level2_partial"),
                        (0, RCAT_NOTL0, "notl0"),
                        (0, RCAT_ZERO_SUPPORT, "zero_support"),
                        (0, RCAT_MISSING_DEPTH, "missing_depth"),
                        (0, RCAT_DIM_MISMATCH, "dim_mismatch"),
                        (0, RCAT_BAD_INPUT, "bad_input")):
        # view0 partial L0 (the would-be drop), view1 the odd case.
        p = pol([[True], [True]], [[0], [lvl]], [[RCAT_PARTIAL], [rc]],
                [[STAGE_ANCHOR], [STAGE_CONTRIBUTOR]], [[0.5], [0.5]])
        check(f"conservative_{nm}", not p["affected"][0]
              and close(p["wcf"][:, 0], [0.5, 0.5]))
    # Odd-case retained view is renormalized when a real trigger drops a partial.
    p = pol([[True], [True], [True]], [[0], [0], [1]],
            [[RCAT_PARTIAL], [RCAT_ALL_VALID], [RCAT_ZERO_SUPPORT]],
            [[STAGE_ANCHOR], [STAGE_CONTRIBUTOR], [STAGE_CONTRIBUTOR]],
            [[0.4], [0.4], [0.2]])
    check("unknown_retained_renormalized", close(p["wcf"][:, 0], [0.0, 2 / 3, 1 / 3]))
    # Invalid view never contributes/triggers.
    p = pol([[True], [False]], [[0], [0]], [[RCAT_PARTIAL], [RCAT_ALL_VALID]],
            [[STAGE_ANCHOR], [STAGE_CONTRIBUTOR]], [[1.0], [0.5]])
    check("invalid_clean_no_trigger", not p["affected"][0])
    # Non-finite wn never triggers (and is excluded from contrib).
    p = pol([[True], [True]], [[0], [0]], [[RCAT_PARTIAL], [RCAT_ALL_VALID]],
            [[STAGE_ANCHOR], [STAGE_CONTRIBUTOR]], [[1.0], [float("inf")]])
    check("nonfinite_clean_no_trigger", not p["affected"][0])
    # Shape guard.
    expect_raises("shape_guard",
                  lambda: pol([[True]], [[0], [0]], [[1]], [[1]], [[1.0]]),
                  (ValueError,))
    # Unchanged blend bitwise equality + changed blend value.
    valid = np.array([[True, True], [True, True]])
    level = np.zeros((2, 2), dtype=np.uint8)
    rcat = np.array([[RCAT_PARTIAL, RCAT_ALL_VALID], [RCAT_ALL_VALID, RCAT_PARTIAL]], dtype=np.uint8)
    stage = np.array([[STAGE_ANCHOR, STAGE_ANCHOR], [STAGE_CONTRIBUTOR, STAGE_CONTRIBUTOR]], dtype=np.uint8)
    wn = np.array([[0.5, 0.25], [0.5, 0.75]])
    chosen = np.array([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                       [[0.0, 0.0, 1.0], [0.0, 1.0, 1.0]]])
    p = counterfactual_weights(valid, level, rcat, stage, wn)
    base = blend_colors(wn, chosen)
    cf = blend_colors(p["wcf"], chosen)
    # texel0 affected (anchor partial dropped); texel1: anchor clean + partial contrib -> affected too.
    check("blend_affected_values", close(base[0], [0.5, 0.0, 0.5])
          and close(cf[0], [0.0, 0.0, 1.0]) and close(cf[1], [0.0, 1.0, 0.0]))
    # texel with no drop in a 3-texel patch is bitwise identical.
    wn2 = wn.copy()
    rcat2 = rcat.copy()
    rcat2[:, 1] = RCAT_PARTIAL  # texel1: both partial -> no trigger
    p2 = counterfactual_weights(valid, level, rcat2, stage, wn2)
    cf2 = blend_colors(p2["wcf"], chosen)
    check("blend_unchanged_bitwise", bool(np.array_equal(cf2[:, 1] if False else cf2[1], base[1]))
          and close(p2["wcf"][:, 1], wn2[:, 1], tol=0.0))
    # Truth-independence: weights do not depend on truth/errors/labels.
    truth_a = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    truth_b = np.array([[1.0, 0.0, 0.5], [0.25, 0.75, 0.0]])
    check("truth_independence_weights",
          bool(np.array_equal(p["wcf"], counterfactual_weights(valid, level, rcat, stage, wn)["wcf"]))
          and texel_errors(base, truth_a)[0].shape == (2,)
          and not np.allclose(texel_errors(base, truth_a)[0], texel_errors(base, truth_b)[0]))
    # texel_errors hand values.
    mse, mae = texel_errors(np.array([[1.0, 0.0, 0.5]]), np.array([[0.0, 0.0, 0.0]]))
    check("texel_errors_hand", close(mse, [1.25 / 3]) and close(mae, [1.5 / 3]))


def evaluation_split_tests():
    # Blind policy upweights a depth-clean FOREIGN view; evaluator flags it.
    valid = np.array([[True], [True], [True]])
    level = np.zeros((3, 1), dtype=np.uint8)
    rcat = np.array([[RCAT_PARTIAL], [RCAT_ALL_VALID], [RCAT_ALL_VALID]], dtype=np.uint8)
    stage = np.array([[STAGE_ANCHOR], [STAGE_CONTRIBUTOR], [STAGE_CONTRIBUTOR]], dtype=np.uint8)
    wn = np.array([[0.4], [0.3], [0.3]])
    p = counterfactual_weights(valid, level, rcat, stage, wn)
    classes = np.array([[CLASS_MISSING], [CLASS_FOREIGN], [CLASS_CLEAN]], dtype=np.int64)
    ev = evaluation_only_splits(p, stage, classes, wn)
    check("false_clean_flagged",
          bool(ev["hasFalseClean"][0]) and bool(ev["hasCleanTrigger"][0])
          and close(ev["shiftFalseCleanMass"][0], 0.5 - 0.3)
          and bool(ev["anchorDropped"][0]) and not bool(ev["anchorCleanRetained"][0]))
    # Mixed also counts false-clean; unknown bounds separately.
    classes2 = np.array([[CLASS_MISSING], [CLASS_MIXED], [CLASS_UNKNOWN]], dtype=np.int64)
    ev2 = evaluation_only_splits(p, stage, classes2, wn)
    check("mixed_false_unknown_bounded",
          bool(ev2["hasFalseClean"][0]) and bool(ev2["hasUnknownTrigger"][0])
          and not bool(ev2["hasCleanTrigger"][0]))
    # Anchor already clean: clean anchor retained, flagged as such.
    rcat_b = np.array([[RCAT_ALL_VALID], [RCAT_PARTIAL]], dtype=np.uint8)
    stage_b = np.array([[STAGE_ANCHOR], [STAGE_CONTRIBUTOR]], dtype=np.uint8)
    p_b = counterfactual_weights(valid[:2], level[:2], rcat_b, stage_b, wn[:2])
    ev_b = evaluation_only_splits(p_b, stage_b,
                                  np.array([[CLASS_CLEAN], [CLASS_MISSING]], dtype=np.int64),
                                  wn[:2])
    check("anchor_already_clean_flagged",
          bool(ev_b["anchorCleanRetained"][0]) and not bool(ev_b["anchorDropped"][0])
          and bool(ev_b["contribPartialDropped"][0]))


def decision_tests():
    lab, _ = decide_label(True, 0.9, 0.9, 0.9, 0.8, {9: (0.9, 100)})
    check("decide_warrant", lab == "W89_WARRANT_FRESH_NATIVE")
    lab, g = decide_label(True, 0.9, 0.9, 0.9, 1.2, {9: (0.9, 100)})
    check("decide_foreign_harm", lab == "W89_BENEFIT_WITH_FOREIGN_HARM" and g["foreignHarm"])
    lab, g = decide_label(True, 0.9, 0.9, 0.9, None, {9: (1.10, 100)})
    check("decide_component_harm", lab == "W89_BENEFIT_WITH_FOREIGN_HARM" and g["componentHarm"])
    lab, _ = decide_label(True, 0.9, 0.9, 0.9, None, {9: (1.50, 10)})
    check("decide_small_component_ungated", lab == "W89_WARRANT_FRESH_NATIVE")
    lab, _ = decide_label(True, 1.0, 0.9, 0.9, 0.8, {})
    check("decide_no_benefit_boundary", lab == "W89_NO_PANEL_BENEFIT")
    lab, _ = decide_label(True, None, None, None, None, {})
    check("decide_no_affected_no_benefit", lab == "W89_NO_PANEL_BENEFIT")
    lab, _ = decide_label(False, 0.9, 0.9, 0.9, 0.8, {})
    check("decide_insufficient_precedence", lab == "RECORDS_INSUFFICIENT")
    lab, _ = decide_label(True, 0.9, 0.9, 0.9, 1.0, {})
    check("decide_falseclean_ratio1_no_harm", lab == "W89_WARRANT_FRESH_NATIVE")


def finalization_tests(scratch):
    check("strict_roundtrip", strict_loads(strict_dumps({"a": [1, 2.5]}))["a"][1] == 2.5)
    expect_raises("dumps_inf_rejected", lambda: strict_dumps({"a": float("inf")}),
                  (StrictJsonError,))
    root = scratch / "fin"
    root.mkdir(parents=True)
    sp = root / "summary.json"
    write_strict_json_exclusive(sp, {"verdict": "W89-SYNTHETIC", "v": 1})
    summary_sha = sha256_file(sp)
    append_stage_record(root, {"stage": "preregistered", "summarySha256": summary_sha})
    out = finalize_results(root, {"stage": "finalize", "summarySha256": summary_sha},
                           expected_stage_sequence=["preregistered", "finalize"])
    check("finalize_entries", out["entries"] == 2 and out["verified"] == 2, str(out))
    v = verify_manifest(root)
    check("finalize_verifies_after_return", v == {"entries": 2, "verified": 2}, str(v))
    tools_dir = str(Path(__file__).resolve().parent)
    code = ("import sys; sys.path.insert(0, sys.argv[2]); "
            "from w88_verdict import verify_manifest; "
            "print(verify_manifest(sys.argv[1]))")
    proc = subprocess.run([sys.executable, "-c", code, str(root), tools_dir],
                          capture_output=True, text=True, timeout=60)
    check("finalize_verifies_after_process_exit",
          proc.returncode == 0 and "'entries': 2" in proc.stdout,
          f"rc={proc.returncode} out={proc.stdout.strip()} err={proc.stderr.strip()[:200]}")
    expect_raises("append_after_manifest_refused",
                  lambda: append_stage_record(root, {"stage": "late"}), (FinalizationError,))
    expect_raises("circular_key_refused",
                  lambda: append_stage_record(root, {"stage": "x", "manifestSha256": "a"}),
                  (FinalizationError,))
    check("strict_file_reload", load_strict_json(sp) == {"verdict": "W89-SYNTHETIC", "v": 1})


def main():
    base = Path(os.environ.get("W89_TEST_SCRATCH")
                or (Path(tempfile.gettempdir()) / "w89-test-scratch"))
    scratch = base / f"run-{os.getpid()}-{int(time.time())}-{uuid.uuid4().hex[:6]}"
    scratch.mkdir(parents=True)
    print(f"W89 test scratch (retained): {scratch}")
    policy_tests()
    evaluation_split_tests()
    decision_tests()
    finalization_tests(scratch)
    if FAILURES:
        print(f"W89 TEST FAILURES: {FAILURES}")
        return 1
    print("W89 TEST ALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
