#!/usr/bin/env python3
"""W76 freeze (evaluation only): bind hashes + frozen config before the
single prospective run.

  python tools/w76_freeze.py --root D:/ARCMesh/W76-pairedglb-20261212
  python tools/w76_freeze.py --root D:/ARCMesh/W76-dev-20261212 --probe-config dev

Writes <root>/PREREGISTRATION.json. The evaluator's preflight recomputes
every hash and requires an exact config match before any launch.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w76_evaluate as ev  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--probe-config", default="prospective", choices=["prospective", "dev"])
    args = ap.parse_args()
    root = Path(args.root)
    if (root / "PREREGISTRATION.json").exists():
        print(f"ABORT preregistration already exists under {root}")
        return 2
    if not ev.PRESERVED_RASTER.is_file():
        print(f"ABORT preserved raster missing: {ev.PRESERVED_RASTER}")
        return 2
    preserved_hash = ev.sha256_file(ev.PRESERVED_RASTER)
    if preserved_hash != ev.PRESERVED_RASTER_SHA256:
        print(f"ABORT preserved raster hash mismatch: {preserved_hash}")
        return 2
    required = ev.required_files()
    hashes = {}
    for key in sorted(required):
        path = required[key]
        if not path.is_file():
            print(f"ABORT bound file missing: {key}")
            return 2
        hashes[key] = ev.sha256_file(path)
    doc = {
        "config": ev.expected_config(root, args.probe_config),
        "hashes": hashes,
        "preservedRasterSha256": preserved_hash,
        "prodRasterSha256": hashes.get("src/geometry/raster.cpp"),
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / "PREREGISTRATION.json").write_text(
        json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"[freeze] root={root.as_posix()} config={args.probe_config} hashes={len(hashes)} "
          f"preserved={preserved_hash[:12]} prod={doc['prodRasterSha256'][:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
