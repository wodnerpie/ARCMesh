#!/usr/bin/env python3
"""W55 fixture-contract regression tests (evaluation only, pre-freeze).

Proves the strict preflight in w55_contract.py accepts a well-formed
canonical manifest and rejects every mutation class, including the
historical W54 mismatch tokens ("success" from the W54 generator and
"W54_OK" from the W54 evaluator expectation) that produced the frozen
W54 185/186 disposition. Also proves generator->consumer agreement:
  * pure-Python manifest written here is consumed by w55_contract, and
  * when the frozen prospective binary exists, its `gen` output under
    D:/ARCMesh/W55-combined-20261212/ contract_tmp is consumed likewise,
  * the C++ adapter token list in w55_adapter.hpp equals ALLOWED_TOKENS.
Writes only under the given work dir (created, never deleted).
Exit 0 iff all checks pass.
"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import w55_contract as C  # noqa: E402

DROOT = Path(r"D:\ARCMesh\W55-combined-20261212")
EXE = DROOT / "build" / "w55_prospective.exe"

failures = 0
checks = 0


def check(ok, label):
    global failures, checks
    checks += 1
    print(("PASS " if ok else "FAIL ") + label)
    if not ok:
        failures += 1


def write_manifest(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1) + "\n")


def expect_reject(work, label, data_or_text, needle):
    p = work / f"case_{label}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data_or_text, str):
        p.write_text(data_or_text)
    else:
        write_manifest(p, data_or_text)
    _data, errors = C.load_manifest_errors(p)
    check(_data is None and any(needle in e for e in errors),
          f"{label}: rejected with {needle} (errors={errors})")


CANON = {
    "q1_sphere": "W55_OK",
    "q2_torus": "W55_OK",
    "f1_mobius_fail": "W55_FAIL_ORIENTATION_NONORIENTABLE_CONFLICT",
}


def manifest_of(mapping):
    return {"version": 1,
            "fixtures": [{"name": k, "expected": v} for k, v in mapping.items()]}


def main():
    work = Path(sys.argv[1]) if len(sys.argv) > 1 else DROOT / "build" / "contract_tmp"
    work.mkdir(parents=True, exist_ok=True)

    valid = work / "valid.json"
    write_manifest(valid, manifest_of(CANON))
    data, errors = C.load_manifest_errors(valid)
    check(not errors and data is not None, "valid canonical manifest accepted")
    ok, errs, _ = C.preflight_manifest(valid, CANON)
    check(ok and not errs, "valid manifest passes preflight vs frozen expectation")

    # Historical W54 mismatch regression: both old tokens must be rejected.
    expect_reject(work, "old_success_token",
                  manifest_of({"q1_sphere": "success"}), "CONTRACT_MALFORMED_TOKEN")
    expect_reject(work, "old_w54_ok_token",
                  manifest_of({"q1_sphere": "W54_OK"}), "CONTRACT_MALFORMED_TOKEN")

    # Missing / unexpected fixtures vs frozen expectation.
    _d, _e = C.load_manifest_errors(valid)
    errs_missing = C.compare_to_expected(_d, {**CANON, "q9_missing": "W55_OK"})
    check(any("CONTRACT_MISSING_FIXTURE" in e for e in errs_missing),
          "missing fixture detected vs frozen expectation")
    errs_unexpected = C.compare_to_expected(_d, {"q1_sphere": "W55_OK"})
    check(any("CONTRACT_UNEXPECTED_FIXTURE" in e for e in errs_unexpected),
          "unexpected fixture detected vs frozen expectation")
    errs_mismatch = C.compare_to_expected(
        _d, {**CANON, "q1_sphere": "W55_FAIL_EXTRACTION"})
    check(any("CONTRACT_TOKEN_MISMATCH" in e for e in errs_mismatch),
          "per-fixture token mismatch detected")

    expect_reject(work, "duplicate_fixture",
                  {"version": 1, "fixtures": [
                      {"name": "q1_sphere", "expected": "W55_OK"},
                      {"name": "q1_sphere", "expected": "W55_OK"}]},
                  "CONTRACT_DUPLICATE_FIXTURE")
    expect_reject(work, "duplicate_json_key",
                  '{"version": 1, "version": 1, "fixtures": []}',
                  "CONTRACT_DUPLICATE_KEY")
    expect_reject(work, "unexpected_top_level_field",
                  {"version": 1, "fixtures": [], "extra": 1},
                  "CONTRACT_MALFORMED_TOPLEVEL")
    expect_reject(work, "missing_fixture_field",
                  {"version": 1, "fixtures": [{"name": "q1_sphere"}]},
                  "CONTRACT_MALFORMED_FIXTURE")
    expect_reject(work, "unexpected_fixture_field",
                  {"version": 1, "fixtures": [
                      {"name": "q1_sphere", "expected": "W55_OK", "note": "x"}]},
                  "CONTRACT_MALFORMED_FIXTURE")
    expect_reject(work, "bad_version",
                  {"version": 2, "fixtures": []}, "CONTRACT_MALFORMED_VERSION")
    expect_reject(work, "bad_name",
                  manifest_of({"Q1 Sphere!": "W55_OK"}), "CONTRACT_MALFORMED_NAME")
    expect_reject(work, "nonstring_token",
                  {"version": 1, "fixtures": [{"name": "q1_sphere", "expected": 1}]},
                  "CONTRACT_MALFORMED_TOKEN")
    expect_reject(work, "malformed_json", "{not json", "CONTRACT_MALFORMED_JSON")

    _data, errors = C.load_manifest_errors(work / "does_not_exist.json")
    check(_data is None and any("CONTRACT_MISSING_MANIFEST" in e for e in errors),
          "missing manifest file detected")

    # C++ <-> Python vocabulary parity (single canonical list).
    header_tokens = C.parse_adapter_tokens(HERE / "w55_adapter.hpp")
    check(header_tokens == C.ALLOWED_TOKENS,
          f"adapter.hpp tokens == python ALLOWED_TOKENS "
          f"(header-only={sorted(header_tokens - C.ALLOWED_TOKENS)} "
          f"python-only={sorted(C.ALLOWED_TOKENS - header_tokens)})")

    # Generator -> consumer integration with the real frozen binary, if built.
    if EXE.exists():
        gen_dir = DROOT / "fixtures" / "contract_gen"
        gen_dir.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run([str(EXE), "gen", str(gen_dir)],
                              capture_output=True, text=True)
        check(proc.returncode == 0, f"generator gen rc=0 (rc={proc.returncode})")
        gdata, gerrors = C.load_manifest_errors(gen_dir / "manifest.json")
        check(not gerrors and gdata is not None,
              f"consumer accepts generator manifest (errors={gerrors})")
        if gdata is not None:
            expected = {fx["name"]: "W55_OK" for fx in gdata["fixtures"]
                        if fx["name"].startswith("q")}
            expected.update({fx["name"]: fx["expected"] for fx in gdata["fixtures"]
                             if fx["name"].startswith("f")})
            ok2, errs2, _ = C.preflight_manifest(gen_dir / "manifest.json", expected)
            check(ok2 and not errs2, "generator manifest passes consumer preflight (exact)")
    else:
        print("SKIP generator-binary integration (exe not built yet)")

    print(f"checks={checks} failures={failures}")
    print("ALL PASS" if failures == 0 else "FAILURES")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
