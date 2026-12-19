"""W74 freeze: hash the bound file set and write PREREGISTRATION.json under
the W74 root. Run once, before --stage preflight / prospective stages.
Usage: python tools/w74_freeze.py --root D:/ARCMesh/W74-pixel-20261212
"""
import argparse
import hashlib
import json
from pathlib import Path

import w74_evaluate as E


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    args = ap.parse_args()
    root = Path(args.root)
    files = E.required_files()
    hashes = {}
    for key in sorted(files):
        p = files[key]
        if not p.is_file():
            raise SystemExit(f"bound file missing: {p}")
        hashes[key] = sha256_file(p)
    prereg = {
        "schema": "w74-preregistration-v1",
        "config": E.expected_config(root),
        "hashes": hashes,
        "hash_count": len(hashes),
    }
    out = root / "PREREGISTRATION.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(prereg, fh, indent=1, sort_keys=True)
        fh.write("\n")
    print(f"preregistration -> {out} files={len(hashes)} sha256={sha256_file(out)}")


if __name__ == "__main__":
    main()
