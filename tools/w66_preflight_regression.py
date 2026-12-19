#!/usr/bin/env python3
"""W66 preflight regression successor (evaluation only).

Standalone successor to tools/w66_test_preflight.py with ONLY the two
harness-expectation defects corrected; every other case keeps its
strictness (now exact category-set equality):

  * w65_phantom_retained_keys: expects exactly {hash_coverage_extra},
    with the failure detail naming BOTH phantom paths
    (retained:ordinary:field.tsdf and retained:thingap:field.tsdf).
    The frozen battery's extra non-canonical expectation was wrong:
    a "retained:..." key is canonical in form and is correctly
    rejected as unrequired/extra.
  * nonfresh_results_root: reads the failure category from stdout
    (PREFLIGHT-FAIL results_root_not_fresh), because the evaluator
    deliberately writes no PREFLIGHT_FAILED.json into a non-fresh
    results root. Asserts the sentinel is the sole, byte-identical
    file afterwards (no writes at all).

The frozen tools/w66_evaluate.py is reused unchanged. Tests run
against a DEV preregistration/build only (no builds, no scoring, no
frozen prospective suite rerun). A sitecustomize tripwire records
every subprocess.Popen inside the evaluator process to
$W66_TRIPWIRE_LOG; every bad case must exit 2 with zero recorded
launches. A tripwire self-test proves recording works, and a valid
control (--preflight-only against the genuine dev preregistration)
must exit 0 with zero launches.

Usage:
  python tools/w66_preflight_regression.py --root <dev prereg root>
      --build-dir <dev W66 build dir>
      --trip-root <fresh D:/ARCMesh/W66-preflight-regression-* dir>

The trip root must be fresh (refuses a non-empty existing directory;
nothing is ever deleted). Mutated preregistrations are written as new
files under the trip root; the genuine preregistration is only read.
Writes w66_preflight_regression_results.json and an LF SHA256SUMS
over the trip root.
"""
import argparse
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import time

REPO = pathlib.Path(__file__).resolve().parent.parent
EVALUATOR = REPO / "tools" / "w66_evaluate.py"

SITECUSTOMIZE = '''import json as _json
import os as _os
import subprocess as _sp

_log = _os.environ.get("W66_TRIPWIRE_LOG")
_real_popen = _sp.Popen


class _RecordingPopen(_real_popen):
    def __init__(self, args, *a, **k):
        if _log:
            try:
                _argv0 = str(args[0]) if isinstance(args, (list, tuple)) and args else str(args)
                with open(_log, "a", encoding="utf-8") as _f:
                    _f.write(_json.dumps({"argv0": _argv0}) + "\\n")
            except Exception:
                pass
        super().__init__(args, *a, **k)


_sp.Popen = _RecordingPopen
'''


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_evaluator(root, build_dir, out_root, tripwire_dir, log_path, preflight_only=False):
    argv = [sys.executable, str(EVALUATOR), "--root", str(root),
            "--build-dir", str(build_dir), "--out-root", str(out_root)]
    if preflight_only:
        argv.append("--preflight-only")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(tripwire_dir) + os.pathsep + env.get("PYTHONPATH", "")
    env["W66_TRIPWIRE_LOG"] = str(log_path)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    t0 = time.perf_counter()
    r = subprocess.run(argv, capture_output=True, text=True, env=env)
    dt = time.perf_counter() - t0
    launches = 0
    if log_path.is_file():
        launches = len([ln for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()])
    return r, dt, launches


def categories_of(out_root, stdout):
    """Failure categories from PREFLIGHT_FAILED.json when present,
    otherwise from PREFLIGHT-FAIL stdout lines (non-fresh root case:
    the evaluator deliberately writes nothing there)."""
    p = out_root / "PREFLIGHT_FAILED.json"
    if p.is_file():
        data = json.loads(p.read_text(encoding="utf-8"))
        return [e.get("category") for e in data.get("errors", [])], data
    return re.findall(r"PREFLIGHT-FAIL (\S+)", stdout), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="dev root holding the genuine PREREGISTRATION.json")
    ap.add_argument("--build-dir", required=True, help="dev W66 build dir bound by that preregistration")
    ap.add_argument("--trip-root", required=True, help="fresh results dir under a W66-preflight-regression-* tree")
    a = ap.parse_args()
    root = pathlib.Path(a.root)
    trip_root = pathlib.Path(a.trip_root)
    if trip_root.exists() and any(trip_root.iterdir()):
        print(f"refusing non-fresh trip root {trip_root}")
        return 2
    trip_root.mkdir(parents=True, exist_ok=True)
    tripwire_dir = trip_root / "tripwire"
    tripwire_dir.mkdir(parents=True, exist_ok=True)
    (tripwire_dir / "sitecustomize.py").write_bytes(SITECUSTOMIZE.encode("utf-8"))

    base_path = root / "PREREGISTRATION.json"
    if not base_path.is_file():
        print(f"genuine preregistration missing: {base_path}")
        return 2
    base_text = base_path.read_text(encoding="utf-8")
    base = json.loads(base_text)

    results = []

    def record(name, ok, detail, seconds=0.0, launches=None, categories=None, stdout=""):
        results.append({"case": name, "ok": bool(ok), "detail": str(detail),
                        "seconds": round(seconds, 3), "tripwireLaunches": launches,
                        "categories": categories or [], "stdout": stdout[:4000]})
        print(("PASS " if ok else "FAIL ") + name + f" :: {detail}", flush=True)

    def write_case_prereg(case, mutate=None, raw=None):
        case_root = trip_root / "cases" / case / "root"
        case_root.mkdir(parents=True, exist_ok=True)
        if raw is not None:
            (case_root / "PREREGISTRATION.json").write_bytes(raw)
        else:
            obj = json.loads(base_text)
            mutate(obj)
            (case_root / "PREREGISTRATION.json").write_bytes(
                (json.dumps(obj, indent=1, sort_keys=True) + "\n").encode("utf-8"))
        return case_root

    def bad_case(name, case_root, want_categories, build_dir=None, out_pre=None,
                 want_detail_contains=()):
        out_root = trip_root / "cases" / name / "results"
        log_path = trip_root / "cases" / name / "tripwire.log"
        if out_pre is not None:
            out_root.mkdir(parents=True, exist_ok=True)
            (out_root / "sentinel.txt").write_bytes(out_pre)
        r, dt, launches = run_evaluator(case_root, build_dir or a.build_dir,
                                        out_root, tripwire_dir, log_path)
        cats, data = categories_of(out_root, r.stdout)
        ok = (r.returncode == 2 and launches == 0
              and "PREFLIGHT FAILED" in r.stdout
              and set(cats) == set(want_categories) and len(cats) == len(want_categories))
        detail = (f"rc={r.returncode} launches={launches} categories={cats} "
                  f"want_exact={sorted(want_categories)}")
        if want_detail_contains:
            joined = json.dumps(data.get("errors", [])) if data else r.stdout
            named = all(s in joined for s in want_detail_contains)
            ok = ok and named
            detail += f" detail_names_all={named} {list(want_detail_contains)}"
        if out_pre is not None:
            sole = sorted(p.name for p in out_root.iterdir()) == ["sentinel.txt"]
            identical = ((out_root / "sentinel.txt").is_file()
                         and (out_root / "sentinel.txt").read_bytes() == out_pre)
            no_write_json = not (out_root / "PREFLIGHT_FAILED.json").exists()
            stdout_exact = ("PREFLIGHT-FAIL results_root_not_fresh" in r.stdout)
            ok = ok and sole and identical and no_write_json and stdout_exact
            detail += (f" sole_sentinel={sole} byte_identical={identical} "
                       f"no_writes={no_write_json} stdout_category_exact={stdout_exact}")
        record(name, ok, detail, dt, launches, cats, r.stdout)
        return ok

    # --- tripwire self-test: prove the recorder records a launch ---
    selftest_log = trip_root / "tripwire_selftest.log"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(tripwire_dir) + os.pathsep + env.get("PYTHONPATH", "")
    env["W66_TRIPWIRE_LOG"] = str(selftest_log)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    t0 = time.perf_counter()
    r = subprocess.run([sys.executable, "-c",
                        "import subprocess; subprocess.run(['tasklist'], capture_output=True)"],
                       capture_output=True, text=True, env=env)
    dt = time.perf_counter() - t0
    n = len(selftest_log.read_text(encoding="utf-8").splitlines()) if selftest_log.is_file() else 0
    record("tripwire_selftest_records_launch", r.returncode == 0 and n >= 1,
           f"rc={r.returncode} recorded={n}", dt, n, [], r.stdout)

    # --- 1. missing preregistration ---
    miss_root = trip_root / "cases" / "missing_prereg" / "root"
    miss_root.mkdir(parents=True, exist_ok=True)
    bad_case("missing_prereg", miss_root, ["prereg_missing"])

    # --- 2. malformed JSON ---
    bad_case("malformed_json",
             write_case_prereg("malformed_json", raw=b"{ not json !!"),
             ["prereg_malformed"])

    # --- 3. W65 defect: phantom retained: keys (CORRECTED expectation) ---
    def add_phantom(obj):
        for label, frag in (("ordinary", "eval-ordinary-ring24"),
                            ("thingap", "eval-thin-gap-small-part-32")):
            abs_key = next(k for k in obj["hashes"] if frag in k)
            obj["hashes"][f"retained:{label}:field.tsdf"] = obj["hashes"][abs_key]
    bad_case("w65_phantom_retained_keys", write_case_prereg("w65_phantom_retained_keys", add_phantom),
             ["hash_coverage_extra"],
             want_detail_contains=("retained:ordinary:field.tsdf",
                                   "retained:thingap:field.tsdf"))

    # --- 4. duplicate JSON key (raw text) ---
    dup_raw = ('{"hashes": {}, ' + base_text.lstrip()[1:]).encode("utf-8")
    bad_case("duplicate_json_key", write_case_prereg("duplicate_json_key", raw=dup_raw),
             ["prereg_duplicate_json_keys"])

    # --- 5. alias: absolute key duplicating a repo-relative entry ---
    def add_alias(obj):
        rel = "tools/w63_runner.cpp"
        obj["hashes"][(REPO / rel).as_posix()] = obj["hashes"][rel]
    bad_case("alias_absolute_for_relative", write_case_prereg("alias_absolute_for_relative", add_alias),
             ["hash_key_noncanonical_or_alias", "hash_key_duplicate_alias", "hash_coverage_extra"])

    # --- 6. omitted required entry ---
    def omit_entry(obj):
        key = next(k for k in obj["hashes"] if k.endswith("w66_probe.exe"))
        del obj["hashes"][key]
    bad_case("omitted_entry", write_case_prereg("omitted_entry", omit_entry),
             ["hash_coverage_omitted"])

    # --- 7. extra unknown key ---
    def add_extra(obj):
        obj["hashes"]["tools/w66_nonexistent_extra.cpp"] = "0" * 64
    bad_case("extra_unknown_key", write_case_prereg("extra_unknown_key", add_extra),
             ["hash_coverage_extra"])

    # --- 8. hash mismatch ---
    def mismatch(obj):
        v = obj["hashes"]["tools/w61_tests.cpp"]
        obj["hashes"]["tools/w61_tests.cpp"] = ("0" if v[0] != "0" else "1") + v[1:]
    bad_case("hash_mismatch", write_case_prereg("hash_mismatch", mismatch),
             ["hash_mismatch"])

    # --- 9. malformed hash value ---
    def malformed_value(obj):
        obj["hashes"]["tools/w61_tests.cpp"] = "XYZ-not-hex"
    bad_case("hash_value_malformed", write_case_prereg("hash_value_malformed", malformed_value),
             ["hash_value_malformed"])

    # --- 10. config mismatch (threshold tamper) ---
    def cfg_tamper(obj):
        obj["config"]["peakFactor"] = 1.5
    bad_case("config_mismatch", write_case_prereg("config_mismatch", cfg_tamper),
             ["config_mismatch"])

    # --- 11. wrong/empty build dir: bound binaries missing ---
    empty_build = trip_root / "empty-build"
    empty_build.mkdir(parents=True, exist_ok=True)
    bad_case("wrong_build_dir", root, ["hash_coverage_omitted", "hash_coverage_extra"],
             build_dir=empty_build)

    # --- 12. non-fresh results root (CORRECTED expectation) ---
    bad_case("nonfresh_results_root", root, ["results_root_not_fresh"],
             out_pre=b"sentinel-do-not-touch\n")

    # --- 13. valid control: --preflight-only on the genuine dev prereg ---
    valid_out = trip_root / "cases" / "valid_preflight_only" / "results"
    valid_log = trip_root / "cases" / "valid_preflight_only" / "tripwire.log"
    r, dt, launches = run_evaluator(root, a.build_dir, valid_out, tripwire_dir,
                                    valid_log, preflight_only=True)
    proof = valid_out / "w66_preflight.json"
    proof_ok = proof.is_file() and json.loads(proof.read_text(encoding="utf-8")).get("ok") is True
    record("valid_preflight_only",
           r.returncode == 0 and launches == 0 and "PREFLIGHT-ONLY PASS" in r.stdout and proof_ok,
           f"rc={r.returncode} launches={launches} proof={proof_ok}", dt, launches, [], r.stdout)

    passed = sum(1 for x in results if x["ok"])
    slowest = max(results, key=lambda x: x["seconds"]) if results else None
    summary = {
        "casesTotal": len(results), "casesPassed": passed,
        "allPass": passed == len(results),
        "genuinePreregSha256": sha256(base_path),
        "genuinePreregPath": str(base_path),
        "buildDir": str(a.build_dir),
        "evaluator": str(EVALUATOR),
        "cases": results,
        "slowestCase": slowest["case"] if slowest else None,
        "slowestCaseSeconds": slowest["seconds"] if slowest else 0,
        "totalCaseSeconds": round(sum(x["seconds"] for x in results), 3),
    }
    (trip_root / "w66_preflight_regression_results.json").write_bytes(
        (json.dumps(summary, indent=1) + "\n").encode("utf-8"))

    # LF SHA256SUMS over the whole trip root (everything except itself).
    sums_path = trip_root / "SHA256SUMS"
    files = sorted(p for p in trip_root.rglob("*") if p.is_file() and p != sums_path)
    lines = [f"{sha256(p)}  {p.relative_to(trip_root).as_posix()}" for p in files]
    sums_path.write_bytes(("\n".join(lines) + "\n").encode("ascii"))
    mismatches = sum(1 for line in lines
                     if sha256(trip_root / line.split("  ", 1)[1]) != line.split("  ", 1)[0])
    print(f"SHA256SUMS entries={len(lines)} mismatches={mismatches} sha256={sha256(sums_path)}")
    print(f"PREFLIGHT REGRESSION {passed}/{len(results)} allPass={summary['allPass']} "
          f"totalCaseSeconds={summary['totalCaseSeconds']} slowest={summary['slowestCaseSeconds']} "
          f"({summary['slowestCase']})")
    return 0 if summary["allPass"] and not mismatches else 1


if __name__ == "__main__":
    raise SystemExit(main())
