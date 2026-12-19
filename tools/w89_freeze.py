#!/usr/bin/env python3
"""W89 freeze: hash code + preregistration + DEV2 bilinear inputs.

Writes <evidence-root>/FREEZE.json (strict JSON, exclusive) BEFORE
any counterfactual result computation. Refuses overwrite, refuses an
evidence root inside the dev root, and aborts (writing nothing) if
any frozen input is missing. Evaluation only; nothing is deleted.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from w89_analyze import DEV_ROOT, code_input_files, dev2_bil_input_files  # noqa: E402
from w88_verdict import sha256_file, write_strict_json_exclusive  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev-root", default=str(DEV_ROOT))
    ap.add_argument("--evidence-root", required=True)
    args = ap.parse_args()
    dev_root = Path(args.dev_root)
    if dev_root.resolve() != DEV_ROOT.resolve():
        print(f"ABORT non-DEV2 root refused: {dev_root}")
        return 2
    evidence = Path(args.evidence_root)
    if evidence.resolve().is_relative_to(dev_root.resolve()):
        print(f"ABORT evidence root inside dev root refused: {evidence}")
        return 2
    out = evidence / "FREEZE.json"
    if out.exists():
        print(f"ABORT freeze exists (immutable): {out}")
        return 2
    files = dev2_bil_input_files(dev_root) + code_input_files()
    missing = [str(p) for p in files if not p.is_file()]
    if missing:
        print(f"ABORT missing frozen inputs (first 5): {missing[:5]} count={len(missing)}")
        return 2
    entries = []
    for p in files:
        rp = Path(p).resolve()
        entries.append({"path": rp.as_posix(), "sha256": sha256_file(rp),
                        "bytes": rp.stat().st_size})
    freeze = {"schema": "w89_dev2_freeze_v1", "devRoot": str(dev_root.resolve()),
              "files": entries, "count": len(entries),
              "codeFiles": [str(Path(p).resolve()).replace("\\", "/")
                            for p in code_input_files()]}
    out.parent.mkdir(parents=True, exist_ok=True)
    sha = write_strict_json_exclusive(out, freeze)
    print(f"[w89_freeze] files={len(entries)} freezeSha256={sha} out={out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
