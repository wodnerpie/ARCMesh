#!/usr/bin/env python3
"""W91 independent post-exit verification (evaluation only).

Run as a separate process after the prospective evaluator has exited.
Re-verifies, from disk and in a fresh interpreter:
  * the W88 strict LF SHA256SUMS manifest over the prospective results
    root (exact entry set, hashes, LF only, stage records strict-parse
    with unique stage names) via tools/w88_verdict.verify_manifest;
  * summary.json strict-JSON reload (no Infinity/NaN, no duplicate keys);
  * every FREEZE.json hash against the current file bytes.
Nothing is written. Exit 0 = all checks pass.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from w88_verdict import sha256_file, verify_manifest  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="prospective root")
    args = ap.parse_args()
    root = Path(args.root)
    results = root / "results"
    problems = []

    man = verify_manifest(results)
    print(f"manifest verified entries={man['entries']}")

    summary_path = results / "summary.json"
    text = summary_path.read_text(encoding="utf-8")
    def reject(tok):
        raise ValueError(f"non-strict constant {tok}")
    def no_dupes(pairs):
        out = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"duplicate key {k}")
            out[k] = v
        return out
    summary = json.loads(text, parse_constant=reject,
                         object_pairs_hook=no_dupes)
    print(f"summary strict reload ok verdict={summary.get('verdict')} "
          f"gates={summary.get('gatesPassed')}/{summary.get('gatesTotal')}")

    freeze = json.loads((root / "FREEZE.json").read_text(encoding="utf-8"))
    checked = 0
    for rel, expected in freeze["files"].items():
        p = Path(rel)
        if not p.is_file():
            problems.append(f"{rel}:missing")
        elif sha256_file(p) != expected:
            problems.append(f"{rel}:hash_mismatch")
        checked += 1
    print(f"freeze rechecked files={checked} problems={len(problems)}")
    for pr in problems[:10]:
        print("PROBLEM:", pr)
    ok = not problems
    print(f"W91VERIFY {'PASS' if ok else 'FAIL'} "
          f"manifestSha256={sha256_file(results / 'SHA256SUMS')}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
