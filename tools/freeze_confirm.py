#!/usr/bin/env python3
"""Generate the frozen confirmation captures and record a hash-bound manifest.

The pre-freeze JSON must already exist. It pins the SHA-256 of every spec, the
gate, the candidate binary and the generator/evaluator tools. This script
verifies those hashes before it writes a single capture, generates each scene
into a fresh directory, then hashes every capture and vault file. A mismatch
aborts before generation, so "freeze first" is mechanically enforced.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--specs", required=True, help="directory of frozen spec JSON files")
    parser.add_argument("--out", required=True, help="fresh confirmation root")
    parser.add_argument("--freeze", required=True, help="pre-freeze JSON")
    parser.add_argument("--generator", required=True)
    parser.add_argument("--manifest", required=True)
    args = parser.parse_args()
    specs_dir = Path(args.specs).resolve()
    out = Path(args.out).resolve()
    freeze = json.loads(Path(args.freeze).read_text(encoding="utf-8"))
    if out.exists():
        raise SystemExit(f"refusing existing confirmation root: {out}")
    specs = sorted(specs_dir.glob("*.json"))
    if not specs:
        raise SystemExit(f"no specs in {specs_dir}")

    for spec in specs:
        expected_entry = freeze.get("specs", {}).get(spec.name)
        expected = expected_entry.get("sha256") if isinstance(expected_entry, dict) else expected_entry
        actual = sha256_file(spec)
        if expected != actual:
            raise SystemExit(f"spec hash changed since freeze: {spec.name} expected={expected} actual={actual}")
    for key in ("plan", "gate", "binary", "generator", "evaluator", "runner"):
        entry = freeze.get(key)
        if not entry:
            raise SystemExit(f"freeze is missing {key}")
        path = Path(entry["path"])
        actual = sha256_file(path)
        if entry["sha256"] != actual:
            raise SystemExit(f"{key} hash changed since freeze: {path} expected={entry['sha256']} actual={actual}")

    out.mkdir(parents=True)
    manifest = {
        "schema_version": 1,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "freeze": freeze,
        "scenes": {},
    }
    for spec in specs:
        spec_data = json.loads(spec.read_text(encoding="utf-8"))
        name = spec_data["name"]
        scene = out / name
        subprocess.run([sys.executable, args.generator, "--spec", str(spec),
                        "--out", str(scene)], check=True)
        files = {}
        for path in sorted(scene.rglob("*")):
            if path.is_file():
                files[str(path.relative_to(out))] = sha256_file(path)
        manifest["scenes"][name] = {
            "spec": spec.name,
            "spec_sha256": sha256_file(spec),
            "capture_images": sum(1 for key in files if "/capture/images/" in key),
            "files": files,
        }
    manifest_path = Path(args.manifest)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n",
                             encoding="utf-8")
    sums = []
    for path in sorted(out.rglob("*")):
        if path.is_file() and path != manifest_path:
            sums.append(f"{sha256_file(path)}  {path.relative_to(out).as_posix()}")
    (manifest_path.parent / "SHA256SUMS.captures").write_text("\n".join(sums) + "\n",
                                                              encoding="utf-8", newline="\n")
    print(f"generated {len(specs)} frozen captures -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
