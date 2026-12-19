#!/usr/bin/env python3
"""W89 finalization (evaluation only): W88 strict protocol, reused.

Creates <final-root>/results/summary.json (strict JSON, payload
hashes only), appends stage records in frozen sequence through
tools/w88_verdict.py (final record first, then sorted LF manifest,
then re-verification from disk), and finally writes a top-level LF
SHA256SUMS with absolute paths (W88-audit style) covering code,
docs, freeze, receipt and the finalized results root. The top-level
manifest hash is printed for handoff and never written back into
any hashed file. Refuses every pre-existing output; deletes nothing.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from w88_verdict import (  # noqa: E402
    append_stage_record, finalize_results, load_strict_json, sha256_file,
    verify_manifest, write_strict_json_exclusive,
)

REPO = Path(__file__).resolve().parent.parent
PACKAGE_FILES = [
    "tools/w89_policy.py", "tools/w89_analyze.py", "tools/w89_freeze.py",
    "tools/w89_test.py", "tools/w89_finalize.py",
    "Docs/07_validation/w89_preregistration.md",
    "Docs/07_validation/w89_evaluation.md",
]
SEQUENCE = ["preregistered", "tests", "freeze", "analyze", "finalize"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evidence-root", required=True)
    ap.add_argument("--final-root", required=True)
    args = ap.parse_args()
    evidence = Path(args.evidence_root)
    final_root = Path(args.final_root)
    results_dir = final_root / "results"
    freeze_path = evidence / "FREEZE.json"
    receipt_path = evidence / "evidence" / "w89_results.json"
    for p in (freeze_path, receipt_path):
        if not p.is_file():
            print(f"ABORT required evidence missing: {p}")
            return 2
    if (results_dir / "SHA256SUMS").exists() or (results_dir / "STAGES.jsonl").exists() \
            or (results_dir / "summary.json").exists():
        print(f"ABORT final results root already started (immutable): {results_dir}")
        return 2
    top_manifest = final_root / "SHA256SUMS"
    if top_manifest.exists():
        print(f"ABORT top-level manifest exists (immutable): {top_manifest}")
        return 2
    receipt = load_strict_json(receipt_path)
    freeze_sha = sha256_file(freeze_path)
    if receipt.get("freezeSha256") != freeze_sha:
        print("ABORT receipt freeze hash mismatch (stale evidence)")
        return 2
    results_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "schema": "w89_final_summary_v1",
        "decision": receipt.get("decision"),
        "decisionGates": receipt.get("decisionGates"),
        "freezeSha256": freeze_sha,
        "resultsSha256": sha256_file(receipt_path),
        "preregistrationSha256": sha256_file(
            REPO / "Docs/07_validation/w89_preregistration.md"),
        "evaluationSha256": sha256_file(
            REPO / "Docs/07_validation/w89_evaluation.md"),
        "policySha256": sha256_file(REPO / "tools/w89_policy.py"),
        "analyzerSha256": sha256_file(REPO / "tools/w89_analyze.py"),
        "freezeToolSha256": sha256_file(REPO / "tools/w89_freeze.py"),
        "testSha256": sha256_file(REPO / "tools/w89_test.py"),
        "finalizeToolSha256": sha256_file(REPO / "tools/w89_finalize.py"),
        "headlineClaimed": receipt.get("headlineClaimed"),
        "elapsedSeconds": receipt.get("elapsedSeconds"),
    }
    summary_path = results_dir / "summary.json"
    summary_sha = write_strict_json_exclusive(summary_path, summary)
    for stage, extra in (
            ("preregistered", {"preregistrationSha256": summary["preregistrationSha256"]}),
            ("tests", {"testSha256": summary["testSha256"]}),
            ("freeze", {"freezeSha256": summary["freezeSha256"]}),
            ("analyze", {"resultsSha256": summary["resultsSha256"]})):
        append_stage_record(results_dir,
                            {"stage": stage, "summarySha256": summary_sha, **extra},
                            expected_sequence=SEQUENCE)
    out = finalize_results(results_dir,
                           {"stage": "finalize", "summarySha256": summary_sha,
                            "decision": summary["decision"]},
                           expected_stage_sequence=SEQUENCE)
    ver = verify_manifest(results_dir)
    print(f"[w89_finalize] results verified={ver} summarySha256={summary_sha} "
          f"finalize={out}")
    # Top-level absolute-path LF manifest (sorted), written exclusively last.
    packaged = [REPO / rel for rel in PACKAGE_FILES]
    packaged += [freeze_path, receipt_path]
    packaged += sorted(p for p in results_dir.rglob("*") if p.is_file())
    lines = []
    for p in packaged:
        rp = Path(p).resolve()
        lines.append((rp.as_posix(), sha256_file(rp)))
    lines.sort(key=lambda kv: kv[0])
    data = "".join(f"{h}  {p}\n" for p, h in lines).encode("utf-8")
    import os
    with open(top_manifest, "xb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    # Re-read and verify the top-level manifest from disk.
    raw = top_manifest.read_bytes()
    assert b"\r" not in raw, "top manifest CR bytes"
    for line in raw.decode("utf-8").splitlines():
        digest, path = line.split("  ", 1)
        assert sha256_file(Path(path)) == digest, f"top manifest mismatch: {path}"
    print(f"[w89_finalize] topManifest entries={len(lines)} "
          f"topManifestSha256={sha256_file(top_manifest)} path={top_manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
