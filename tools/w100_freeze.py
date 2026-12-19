#!/usr/bin/env python3
"""W100 freeze: hash code + preregistration + permitted PLYs + probe exe.

Writes <evidence-root>/FREEZE.json (strict JSON, exclusive) BEFORE the
single main diagnostic. Refuses overwrite, refuses an evidence root
whose results dir is not the frozen one, and aborts (writing nothing)
if any frozen input is missing or a PLY hash differs from the W54
expected value. Evaluation only; nothing is deleted.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from w100_evaluate import CODE_FILES, EXPECTED_PLYS, build_main_commands  # noqa: E402
from w88_verdict import sha256_file, write_strict_json_exclusive  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evidence-root", required=True)
    ap.add_argument("--probe", required=True)
    ap.add_argument("--results-dir", required=True)
    args = ap.parse_args()
    evidence = Path(args.evidence_root)
    out = evidence / "FREEZE.json"
    if out.exists():
        print(f"ABORT freeze exists (immutable): {out}")
        return 2
    probe = Path(args.probe)
    files = list(CODE_FILES) + [probe]
    for _capture, (ply, expected_sha) in EXPECTED_PLYS.items():
        ply_path = Path(ply)
        if not ply_path.is_file():
            print(f"ABORT missing permitted PLY: {ply_path}")
            return 2
        got = sha256_file(ply_path)
        if got != expected_sha:
            print(f"ABORT PLY hash mismatch {_capture}: got {got} expected {expected_sha}")
            return 2
        files.append(ply_path)
    missing = [str(p) for p in files if not Path(p).is_file()]
    if missing:
        print(f"ABORT missing frozen inputs (first 5): {missing[:5]} count={len(missing)}")
        return 2
    entries = []
    seen = set()
    for p in files:
        rp = Path(p).resolve()
        key = rp.as_posix()
        if key in seen:
            continue
        seen.add(key)
        entries.append({"path": key, "sha256": sha256_file(rp), "bytes": rp.stat().st_size})
    commands = build_main_commands(probe.resolve(), Path(args.results_dir))
    freeze = {
        "schema": "w100_freeze_v1",
        "evidenceRoot": str(evidence.resolve()),
        "resultsDir": str(Path(args.results_dir).resolve()),
        "files": entries,
        "count": len(entries),
        "codeFiles": [Path(p).resolve().as_posix() for p in CODE_FILES],
        "probeExe": probe.resolve().as_posix(),
        "commands": commands,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    sha = write_strict_json_exclusive(out, freeze)
    print(f"[w100_freeze] files={len(entries)} commands={len(commands)} freezeSha256={sha} out={out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
