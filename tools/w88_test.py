#!/usr/bin/env python3
"""W88 synthetic validation (evaluation only).

Hand-checkable controls for the fail-closed W87-rule verdict, strict
JSON, immutable finalization, and the Part B DEV2 weighted-alt
summaries. Fresh tiny arrays only; no fixture/prospective/dev data is
read. Test scratch is created under W88_TEST_SCRATCH (or TEMP) and
RETAINED (nothing is deleted).

Run: python tools/w88_test.py   (exit 0 = all pass)
"""
import os
import random
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

from w88_verdict import (  # noqa: E402
    FinalizationError, Gate, StrictJsonError, VerdictError,
    append_stage_record, decide_w87_verdict, finalize_results,
    legacy_parse, load_strict_json, sha256_file, strict_dumps, strict_loads,
    verify_manifest, write_strict_json_exclusive,
)
from w88_analyze import (  # noqa: E402
    ALT_DEF_CONTRIB, ALT_DEF_UNSELECTED, ALT_POSSIBLE_ONLY, CLASS_CLEAN,
    CLASS_FOREIGN, CLASS_MISSING, CLASS_UNKNOWN,
    PartitionAccumulator, _records_from_mask,
    alt_state_from_counts, classify_active_from_taps, compute_alt_fields,
    compute_class_codes, partition_conservation_ok, trim_keep,
)

FAILURES = []


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}")
    if not cond:
        FAILURES.append(name)


def expect_raises(name, fn, kinds=(VerdictError,)):
    try:
        fn()
    except kinds as exc:
        check(name, True, f"raised {type(exc).__name__}: {exc}")
        return
    except Exception as exc:  # wrong exception type is a failure, shown
        check(name, False, f"wrong exception {type(exc).__name__}: {exc}")
        return
    check(name, False, "no exception raised")


def make_gates(pooled=0.50, partial=0.50, candidates=2000, strata_fail=0,
               extra_fail=(), sanity_fail=False):
    dia = {
        "pooled_trimmed_ratio_renorm": {"ok": pooled <= 0.60, "detail": {"ratio": pooled}},
        "partial_trimmed_ratio": {"ok": partial <= 0.90 and candidates >= 1000,
                                  "detail": {"ratio": partial, "candidates": candidates}},
        "foreign_active_nonregression": {"ok": "foreign_active_nonregression" not in extra_fail},
        "flat_panel_nonregression": {"ok": True},
        "active2x2_proxy_distinguished": {"ok": True},
        "sine_panel_nonregression": {"ok": True},
        "timing_median_ratio": {"ok": "timing_median_ratio" not in extra_fail},
        "timing_min_ratio": {"ok": True},
        "timing_working_set": {"ok": True},
    }
    for i in range(3):
        dia[f"strata_v_sine_point_v0_c{i}_interior"] = {"ok": i >= strata_fail}
    sanity = {"sanity_a": {"ok": not sanity_fail}, "sanity_b": {"ok": True}}
    return sanity, dia


def decide(sanity, dia, **kw):
    args = {"pooled_ratio": 0.50, "partial_ratio": 0.50, "partial_candidates": 2000}
    args.update(kw)
    return decide_w87_verdict(sanity, dia, **args).verdict


def verdict_tests():
    san, dia = make_gates()
    check("all_pass", decide(san, dia) == "RENORM_PASS")
    san, dia = make_gates(pooled=0.67)
    check("partial_only_pooled_fails",
          decide(san, dia, pooled_ratio=0.67) == "RENORM_PARTIAL_BENEFIT_POOLED_FAIL")
    san, dia = make_gates(pooled=0.67, strata_fail=1)
    check("pooled_plus_strata_rejected_W87_mirror",
          decide(san, dia, pooled_ratio=0.67) == "RENORM_REJECTED")
    san, dia = make_gates(pooled=0.67, extra_fail=("foreign_active_nonregression",))
    check("pooled_plus_foreign_rejected", decide(san, dia, pooled_ratio=0.67) == "RENORM_REJECTED")
    san, dia = make_gates(pooled=0.67, extra_fail=("timing_median_ratio",))
    check("pooled_plus_timing_rejected", decide(san, dia, pooled_ratio=0.67) == "RENORM_REJECTED")
    san, dia = make_gates(pooled=0.67, partial=0.95)
    check("partial_ratio_fails_rejected", decide(san, dia, pooled_ratio=0.67, partial_ratio=0.95) == "RENORM_REJECTED")
    san, dia = make_gates(pooled=0.67, candidates=999)
    check("partial_floor_rejected", decide(san, dia, pooled_ratio=0.67, partial_candidates=999) == "RENORM_REJECTED")
    san, dia = make_gates(pooled=0.67, sanity_fail=True)
    check("sanity_precedence", decide(san, dia, pooled_ratio=0.67) == "FAIL-SANITY")
    # pooled passes but partial fails -> rejected (not partial label)
    san, dia = make_gates(partial=0.95)
    check("pooled_pass_partial_fail_rejected", decide(san, dia, partial_ratio=0.95) == "RENORM_REJECTED")

    san, dia = make_gates(pooled=0.67)
    del dia["pooled_trimmed_ratio_renorm"]
    expect_raises("missing_pooled_rejected", lambda: decide(san, dia, pooled_ratio=0.67))
    san, dia = make_gates(pooled=0.67)
    dia2 = {k: v for k, v in dia.items() if not k.startswith("strata_")}
    expect_raises("missing_strata_rejected", lambda: decide(san, dia2, pooled_ratio=0.67))
    san, dia = make_gates(pooled=0.67)
    dia_list = [(k, v) for k, v in dia.items()] + [("partial_trimmed_ratio", {"ok": True})]
    expect_raises("duplicate_gate_rejected",
                  lambda: decide_w87_verdict(san, dia_list, pooled_ratio=0.67,
                                             partial_ratio=0.50, partial_candidates=2000))
    san, dia = make_gates(pooled=0.67)
    dia["bogus_gate"] = {"ok": True}
    expect_raises("unknown_gate_rejected", lambda: decide(san, dia, pooled_ratio=0.67))
    san, dia = make_gates(pooled=0.67)
    expect_raises("nonfinite_pooled_rejected",
                  lambda: decide(san, dia, pooled_ratio=float("inf")))
    san, dia = make_gates(pooled=0.67)
    expect_raises("nan_partial_rejected", lambda: decide(san, dia, pooled_ratio=0.67, partial_ratio=float("nan")))
    san, dia = make_gates(pooled=0.50)
    dia["pooled_trimmed_ratio_renorm"] = {"ok": False, "detail": {"ratio": 0.50}}
    expect_raises("ok_metric_mismatch_rejected", lambda: decide(san, dia))
    san, dia = make_gates(pooled=0.67)
    expect_raises("float_candidates_rejected",
                  lambda: decide(san, dia, pooled_ratio=0.67, partial_candidates=2000.0))
    san, dia = make_gates(pooled=0.67)
    expect_raises("expected_sanity_missing_rejected",
                  lambda: decide_w87_verdict(san, dia, pooled_ratio=0.67, partial_ratio=0.50,
                                             partial_candidates=2000,
                                             expected_sanity_names={"sanity_a", "sanity_b", "sanity_c"}))
    san, dia = make_gates(pooled=0.67)
    expect_raises("missing_candidates_rejected",
                  lambda: decide_w87_verdict(san, {**dia, "partial_trimmed_ratio": {"ok": True, "detail": {"ratio": 0.50}}},
                                             pooled_ratio=0.67, partial_ratio=0.50))
    san, dia = make_gates(pooled=0.67)
    dia["foreign_active_nonregression"] = {"ok": 1}
    expect_raises("nonbool_ok_rejected", lambda: decide(san, dia, pooled_ratio=0.67))
    # Gate objects / detail-carried metrics path
    san2 = [Gate("s1", True)]
    dia2 = [Gate("pooled_trimmed_ratio_renorm", False, 0.67),
            Gate("partial_trimmed_ratio", True, 0.50),
            Gate("foreign_active_nonregression", True),
            Gate("flat_panel_nonregression", True),
            Gate("active2x2_proxy_distinguished", True),
            Gate("sine_panel_nonregression", True),
            Gate("timing_median_ratio", True),
            Gate("timing_min_ratio", True),
            Gate("timing_working_set", True),
            Gate("strata_x", True)]
    r = decide_w87_verdict(san2, dia2, pooled_ratio=0.67, partial_ratio=0.50, partial_candidates=1500)
    check("gate_objects_partial", r.verdict == "RENORM_PARTIAL_BENEFIT_POOLED_FAIL", str(r.to_dict()))


def strict_json_tests(scratch):
    check("strict_roundtrip", strict_loads(strict_dumps({"a": [1, 2.5, None, True]}))["a"][1] == 2.5)
    check("strict_string_word_infinity_ok",
          strict_loads(strict_dumps({"note": "Infinity tokens rejected"}))["note"].startswith("Infinity"))
    expect_raises("dumps_inf_rejected", lambda: strict_dumps({"a": float("inf")}), (StrictJsonError,))
    expect_raises("dumps_nan_rejected", lambda: strict_dumps([float("nan")]), (StrictJsonError,))
    expect_raises("loads_infinity_rejected", lambda: strict_loads('{"a": Infinity}'), (StrictJsonError,))
    expect_raises("loads_neg_infinity_rejected", lambda: strict_loads('{"a": -Infinity}'), (StrictJsonError,))
    expect_raises("loads_nan_rejected", lambda: strict_loads('{"a": NaN}'), (StrictJsonError,))
    expect_raises("loads_overflow_rejected", lambda: strict_loads('{"a": 1e999}'), (StrictJsonError,))
    expect_raises("loads_duplicate_rejected", lambda: strict_loads('{"a": 1, "a": 2}'), (StrictJsonError,))
    obj, info = legacy_parse('{"a": Infinity, "a": 1}')
    check("legacy_parse_records", info["constants"] == ["Infinity"] and info["duplicateKeys"] == ["a"],
          str(info))
    p = scratch / "strict.json"
    write_strict_json_exclusive(p, {"x": 1})
    check("strict_file_reload", load_strict_json(p) == {"x": 1})
    expect_raises("strict_file_exclusive", lambda: write_strict_json_exclusive(p, {"x": 2}),
                  (FileExistsError,))


def _copy_tree_files(src, dst):
    dst.mkdir(parents=True, exist_ok=True)
    for path in sorted(src.rglob("*")):
        if path.is_file():
            rel = path.relative_to(src)
            target = dst / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(path.read_bytes())


def finalization_tests(scratch):
    root = scratch / "fin"
    root.mkdir(parents=True)
    sp = root / "summary.json"
    write_strict_json_exclusive(sp, {"verdict": "SYNTHETIC", "v": 1})
    summary_sha = sha256_file(sp)
    append_stage_record(root, {"stage": "preflight", "summarySha256": summary_sha})
    out = finalize_results(root, {"stage": "finalize", "summarySha256": summary_sha},
                           expected_stage_sequence=["preflight", "finalize"])
    check("finalize_entries", out["entries"] == 2 and out["verified"] == 2, str(out))
    v = verify_manifest(root)
    check("finalize_verifies_after_return", v == {"entries": 2, "verified": 2}, str(v))
    manifest_bytes = (root / "SHA256SUMS").read_bytes()
    check("manifest_lf_only", b"\r" not in manifest_bytes and manifest_bytes.endswith(b"\n"))
    stage_sha_in_manifest = sha256_file(root / "STAGES.jsonl")
    check("manifest_includes_final_stages",
          f"{stage_sha_in_manifest}  STAGES.jsonl".encode() in manifest_bytes)
    # Verified again from a fresh process (after exit).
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
    expect_raises("refinalize_refused",
                  lambda: finalize_results(root, {"stage": "again"}), (FinalizationError,))
    # Stale modification detected (synthetic file mutated on purpose).
    sp.write_bytes(b'{"verdict":"MUTATED"}\n')
    expect_raises("stale_modified_detected", lambda: verify_manifest(root), (FinalizationError,))
    # Missing file detected via a copied manifest in an empty dir.
    d2 = scratch / "fin_missing"
    d2.mkdir()
    (d2 / "SHA256SUMS").write_bytes(manifest_bytes)
    expect_raises("missing_file_detected", lambda: verify_manifest(d2), (FinalizationError,))
    # Extra unlisted file detected.
    d3src = scratch / "fin-src"
    d3src.mkdir()
    write_strict_json_exclusive(d3src / "a.json", {"a": 1})
    finalize_results(d3src, {"stage": "finalize"})
    d3 = scratch / "fin_extra"
    _copy_tree_files(d3src, d3)
    (d3 / "extra.txt").write_bytes(b"extra\n")
    expect_raises("extra_file_detected", lambda: verify_manifest(d3), (FinalizationError,))
    # Duplicate stage / circular keys / non-finite stage record.
    d4 = scratch / "fin_dup"
    d4.mkdir()
    append_stage_record(d4, {"stage": "one"})
    expect_raises("duplicate_stage_refused",
                  lambda: append_stage_record(d4, {"stage": "one"}), (FinalizationError,))
    expect_raises("circular_manifest_key_refused",
                  lambda: append_stage_record(d4, {"stage": "two", "manifestSha256": "abc"}),
                  (FinalizationError,))
    expect_raises("circular_stages_key_refused",
                  lambda: append_stage_record(d4, {"stage": "two", "stagesSha256": "abc"}),
                  (FinalizationError,))
    expect_raises("nonfinite_stage_refused",
                  lambda: append_stage_record(d4, {"stage": "two", "x": float("inf")}),
                  (StrictJsonError,))
    # Crafted bad manifests: duplicate, CR, unsorted.
    for name, content in (("dup", b"a" * 64 + b"  x\n" + b"a" * 64 + b"  x\n"),
                          ("cr", b"a" * 64 + b"  x\r\n"),
                          ("unsorted", b"a" * 64 + b"  z\n" + b"b" * 64 + b"  a\n")):
        d = scratch / f"fin_bad_{name}"
        d.mkdir()
        (d / "z").write_bytes(b"z\n")
        (d / "a").write_bytes(b"a\n")
        (d / "x").write_bytes(b"x\n")
        (d / "SHA256SUMS").write_bytes(content)
        expect_raises(f"bad_manifest_{name}_rejected", lambda d=d: verify_manifest(d),
                      (FinalizationError,))


def partb_tests():
    check("class_clean_zero_weight_foreign_ignored",
          classify_active_from_taps(["clean", "foreign", "clean", "clean"],
                                    [1.0, 0.0, 0.5, 0.5]) == "clean")
    check("class_missing",
          classify_active_from_taps(["clean", "missing", "clean", "clean"],
                                    [1.0, 0.1, 0.5, 0.5]) == "missing")
    check("class_foreign",
          classify_active_from_taps(["clean", "foreign", "clean", "clean"],
                                    [1.0, 0.1, 0.5, 0.5]) == "foreign")
    check("class_mixed",
          classify_active_from_taps(["missing", "foreign", "clean", "clean"],
                                    [1.0, 0.1, 0.5, 0.5]) == "mixed")
    check("class_unknown_active",
          classify_active_from_taps(["unknown", "clean", "clean", "clean"],
                                    [1.0, 0.1, 0.5, 0.5]) == "unknown")
    check("alt_state_contrib", alt_state_from_counts(1, 1, 1) == ALT_DEF_CONTRIB)
    check("alt_state_unselected", alt_state_from_counts(2, 0, 2) == ALT_DEF_UNSELECTED)
    check("alt_state_possible", alt_state_from_counts(0, 0, 1) == ALT_POSSIBLE_ONLY)
    check("alt_state_none", alt_state_from_counts(0, 0, 0) == 0)
    check("trim_keep", list(trim_keep(np.array([0.0, 1.0, 2.0, 3.0]), 1.5)) == [True, True, False, False])
    check("trim_keep_boundary", list(trim_keep(np.array([1.5]), 1.5)) == [True])

    # compute_class_codes hand case: 1 view, cov texels {0,2} of 3, anchor comps 0/1.
    ntri = 4
    tri_comp = np.array([0, 0, 1, 1])
    winners = np.zeros((1, 2, 16), dtype=np.uint32)
    winners[0, 0, :] = 0      # anchor-comp-0 triangles everywhere
    winners[0, 1, :] = 2      # anchor-comp-1 triangles...
    winners[0, 1, 5] = 999    # ...except one active sentinel slot (missing)
    uv = np.array([[[0.5, 0.5], [0.5, 0.5]]], dtype=np.float32)
    valid = np.array([[True, True]])
    codes = compute_class_codes(winners, uv, valid, np.array([0, 2]),
                                np.array([0, 2], dtype=np.uint32), 3,
                                [(10, 10)], ntri, tri_comp)
    check("class_codes_hand", codes[0].tolist() == [CLASS_CLEAN, CLASS_UNKNOWN, CLASS_MISSING],
          str(codes.tolist()))
    valid2 = np.array([[True, False]])
    codes2 = compute_class_codes(winners, uv, valid2, np.array([0, 2]),
                                 np.array([0, 2], dtype=np.uint32), 3,
                                 [(10, 10)], ntri, tri_comp)
    check("class_codes_diag_invalid_unknown", codes2[0, 2] == CLASS_UNKNOWN)
    # zero-weight foreign tap: fx=0 -> slots 6/10 inactive; make them foreign.
    winners3 = winners.copy()
    winners3[0, 0, 6] = 2
    winners3[0, 0, 10] = 2
    uv3 = np.array([[[0.0, 0.5], [0.5, 0.5]]], dtype=np.float32)
    codes3 = compute_class_codes(winners3, uv3, valid, np.array([0, 2]),
                                 np.array([0, 2], dtype=np.uint32), 3,
                                 [(10, 10)], ntri, tri_comp)
    check("class_codes_zero_weight_foreign_clean", codes3[0, 0] == CLASS_CLEAN)

    # compute_alt_fields hand case: views V0 partial, V1 clean contributing, V2 clean cap-dropped.
    valid_l0 = np.ones((3, 2), dtype=bool)
    rcat = np.array([[1, 1], [2, 2], [2, 2]], dtype=np.uint8)
    fpcat = np.array([[4, 4], [1, 4], [6, 4]], dtype=np.uint8)
    class_code = np.array([[CLASS_MISSING, CLASS_MISSING],
                           [CLASS_CLEAN, CLASS_UNKNOWN],
                           [CLASS_CLEAN, CLASS_MISSING]])
    accepted = np.array([[True, True], [True, True], [False, False]])
    wn = np.array([[1.0, 1.0], [0.5, 0.5], [0.0, 0.0]])
    alt = compute_alt_fields(valid_l0, rcat, fpcat, class_code, accepted, wn)
    # tex0 V0: different clean views V1(contrib)+V2 -> definite_contributing; strict via V1.
    check("alt_tex0_definite_contrib", alt["primaryState"][0, 0] == ALT_DEF_CONTRIB
          and alt["hasAltStrict"][0, 0])
    # tex1 V0: V1 depth-clean but class unknown (possible only), V2 missing -> possible_only.
    check("alt_tex1_possible_only", alt["primaryState"][0, 1] == ALT_POSSIBLE_ONLY
          and not alt["hasAltPrimary"][0, 1] and alt["hasAltPrimaryPossible"][0, 1])
    # tex0 V1 (clean itself): self excluded; V2 clean unselected remains -> definite_unselected.
    check("alt_self_excluded", alt["primaryState"][1, 0] == ALT_DEF_UNSELECTED)
    # tex0 V2 (clean cap-dropped): V1 clean contributing remains -> definite_contributing.
    check("alt_other_view_contrib", alt["primaryState"][2, 0] == ALT_DEF_CONTRIB)

    # _records_from_mask hand case.
    arrays = {"accepted": np.array([[1, 3], [4, 2]], dtype=np.uint8),
              "wn": np.array([[0.7, 0.0], [0.0, 0.3]]),
              "eb": np.array([[2.0, 9.0], [8.0, 4.0]]),
              "er": np.array([[1.0, 9.0], [8.0, 1.0]]),
              "class_code": np.array([[CLASS_MISSING, CLASS_CLEAN], [CLASS_CLEAN, CLASS_FOREIGN]]),
              "primaryState": np.array([[ALT_DEF_CONTRIB, 0], [0, ALT_POSSIBLE_ONLY]]),
              "strictState": np.array([[ALT_DEF_UNSELECTED, 0], [0, 0]]),
              "hasAltPrimary": np.array([[True, False], [False, False]]),
              "hasAltPrimaryPossible": np.array([[True, False], [False, True]]),
              "hasAltStrict": np.array([[True, False], [False, False]]),
              "hasAltDepthClean": np.array([[True, False], [False, True]]),
              "hasAltCompClean": np.array([[False, False], [False, True]]),
              "hasAltUnionClean": np.array([[True, False], [False, True]])}
    mask = np.array([[True, False], [False, True]])
    recs = list(_records_from_mask(mask, arrays, {"variant": "synth"}))
    check("records_extraction", len(recs) == 2 and recs[0]["stageName"] == "anchor"
          and recs[0]["supportClass"] == "missing" and recs[1]["stageName"] == "contributor"
          and recs[1]["view"] == 1 and recs[1]["texel"] == 1, str(recs))

    # PartitionAccumulator conservation on seeded random small tables.
    rng = random.Random(20261212)
    acc = PartitionAccumulator("bil")
    manual_w = 0.0
    for _ in range(300):
        rec = {"wn": rng.random(), "eb": rng.random() * 3, "er": rng.random() * 3,
               "stageName": rng.choice(["anchor", "contributor"]),
               "altState": rng.choice(["none", "definite_contributing",
                                       "definite_unselected_only", "possible_only"]),
               "strictAltState": rng.choice(["none", "definite_contributing"]),
               "supportClass": rng.choice(["clean", "missing", "foreign", "mixed", "unknown"])}
        manual_w += rec["wn"] * rec["eb"]
        acc.add(rec)
    summary = acc.summary()
    ok, worst = partition_conservation_ok(summary)
    check("partition_conservation_random", ok and summary["total"]["n"] == 300
          and abs(summary["total"]["weightedError"] - manual_w) < 1e-9,
          f"worst={worst}")
    # renorm arm weightedError uses er.
    acc_r = PartitionAccumulator("renorm")
    acc_r.add({"wn": 0.5, "eb": 10.0, "er": 2.0, "stageName": "anchor",
               "altState": "none", "strictAltState": "none", "supportClass": "missing"})
    check("partition_renorm_arm", acc_r.summary()["total"]["weightedError"] == 1.0)


def main():
    base = Path(os.environ.get("W88_TEST_SCRATCH")
                or (Path(tempfile.gettempdir()) / "w88-test-scratch"))
    scratch = base / f"run-{os.getpid()}-{int(time.time())}-{uuid.uuid4().hex[:6]}"
    scratch.mkdir(parents=True)
    print(f"W88 test scratch (retained): {scratch}")
    verdict_tests()
    strict_json_tests(scratch)
    finalization_tests(scratch)
    partb_tests()
    if FAILURES:
        print(f"W88 TEST FAILURES: {FAILURES}")
        return 1
    print("W88 TEST ALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
