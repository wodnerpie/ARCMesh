#!/usr/bin/env python3
"""W94 independent post-exit verification (evaluation only).

Run as a separate process after the prospective evaluator has exited.
Re-verifies, from disk and in a fresh interpreter:
  * the W88 strict LF SHA256SUMS manifest over the prospective results
    root via tools/w88_verdict.verify_manifest;
  * summary.json strict-JSON reload through w88_verdict.strict_loads
    (correct duplicate-key hook: the hook returns only after consuming
    every pair -- unlike the defective tools/w93_verify.py hook);
  * every FREEZE.json hash against the current file bytes.
Nothing is written. Exit 0 = all checks pass.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from w88_verdict import load_strict_json, sha256_file, verify_manifest  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="prospective root")
    args = ap.parse_args()
    root = Path(args.root)
    results = root / "results"
    problems = []

    man = verify_manifest(results)
    print(f"manifest verified entries={man['entries']}")

    summary = load_strict_json(results / "summary.json")
    print(f"summary strict reload ok verdict={summary.get('verdict')} "
          f"gates={summary.get('gatesPassed')}/{summary.get('gatesTotal')}")

    freeze = load_strict_json(root / "FREEZE.json")
    checked = 0
    for rel, expected in freeze["files"].items():
        exp = expected["sha256"] if isinstance(expected, dict) else expected
        p = Path(rel)
        if not p.is_file():
            problems.append(f"{rel}:missing")
        elif sha256_file(p) != exp:
            problems.append(f"{rel}:hash_mismatch")
        checked += 1
    print(f"freeze rechecked files={checked} problems={len(problems)}")
    for pr in problems[:10]:
        print("PROBLEM:", pr)
    ok = not problems and summary.get("gatesPassed") == summary.get("gatesTotal")
    print(f"W94VERIFY {'PASS' if ok else 'FAIL'} "
          f"manifestSha256={sha256_file(results / 'SHA256SUMS')} "
          f"summarySha256={sha256_file(results / 'summary.json')} "
          f"freezeSha256={sha256_file(root / 'FREEZE.json')}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
