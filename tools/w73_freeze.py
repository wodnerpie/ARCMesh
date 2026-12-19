"""W73 freeze: hash the bound file set and write PREREGISTRATION.json under
the W73 root. Run once, before --preflight-only / prospective evaluation.
Usage: python tools/w73_freeze.py --root D:/ARCMesh/W73-diag-20261212
"""

import argparse
import hashlib
import json
from pathlib import Path

import w73_evaluate as E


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
    files = E.required_files(root)
    hashes = {}
    for key in sorted(files):
        p = files[key]
        if not p.is_file():
            raise SystemExit(f"bound file missing: {p}")
        hashes[key] = sha256_file(p)
    prereg = {
        "schema": "w73-preregistration-v1",
        "config": E.expected_config(root),
        "hashes": hashes,
        "hash_count": len(hashes),
    }
    out = root / "PREREGISTRATION.json"
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(prereg, fh, indent=1, sort_keys=True)
        fh.write("\n")
    print(f"preregistration -> {out} files={len(hashes)} "
          f"sha256={sha256_file(out)}")


if __name__ == "__main__":
    main()
