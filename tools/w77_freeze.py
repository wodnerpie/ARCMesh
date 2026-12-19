#!/usr/bin/env python3
"""W77 freeze (evaluation only): bind hashes, frozen config and matched-mask
hashes before the single prospective run.

Sequence (see Docs/07_validation/w77_preregistration.md):
  1. python tools/w77_evaluate.py --root <root> --stage build-probe-raw
  2. <root>/build-probe-raw/w77_probe.exe --config <cfg> --geometry-only \
       --outdir <root>/geometry
  3. sha256sum tools/w77_probe.cpp > <root>/geometry/probe_source.sha256
  4. python tools/w77_freeze.py --root <root> --probe-config <cfg>

Writes <root>/PREREGISTRATION.json embedding the config, bound file hashes,
the geometry-file hashes, and the matched-mask hash/counts recomputed here
from the canonical GLB with the evaluator's own raycaster. The evaluator's
preflight recomputes every hash (including the masks) and rejects any
mismatch with zero launches.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w77_evaluate as ev  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--probe-config", default="prospective", choices=["prospective", "dev"])
    ap.add_argument("--geometry-dir", default=None,
                    help="default <root>/geometry (canonical.glb + geometry.json)")
    args = ap.parse_args()
    root = Path(args.root)
    if (root / "PREREGISTRATION.json").exists():
        print(f"ABORT preregistration already exists under {root}")
        return 2
    geo_dir = Path(args.geometry_dir) if args.geometry_dir else root / "geometry"
    canon = geo_dir / "canonical.glb"
    geom_path = geo_dir / "geometry.json"
    probe_sha_path = geo_dir / "probe_source.sha256"
    for needed in (canon, geom_path, probe_sha_path):
        if not needed.is_file():
            print(f"ABORT geometry input missing: {needed} "
                  "(run build-probe-raw + --geometry-only first)")
            return 2
    recorded_probe_sha = probe_sha_path.read_text(encoding="utf-8").split()[0].lower()
    current_probe_sha = ev.sha256_file(ev.REPO / "tools/w77_probe.cpp")
    if recorded_probe_sha != current_probe_sha:
        print(f"ABORT probe source changed since geometry run: "
              f"recorded={recorded_probe_sha[:12]} current={current_probe_sha[:12]}")
        return 2
    geom = json.loads(geom_path.read_text(encoding="utf-8"))
    if geom.get("config") != args.probe_config:
        print(f"ABORT geometry config {geom.get('config')!r} != {args.probe_config!r}")
        return 2
    # Sine must sit below source/atlas Nyquist (factors frozen in DIAGNOSTIC).
    nyq = geom["nyquist"]
    bound = ev.DIAGNOSTIC["sine_nyquist_factor"] * min(
        nyq["minSourcePxPerUnit"] / 2.0, nyq["atlasTexelsPerUnitMin"] / 2.0)
    for c in range(3):
        import math
        fmag = math.hypot(geom["params"]["sineFx"][c], geom["params"]["sineFy"][c])
        if not fmag < bound:
            print(f"ABORT sine channel {c} frequency {fmag:.4f} not below bounds {bound:.4f}")
            return 2
    bake_ids = {cam["id"] for cam in geom["bakeCameras"]}
    held_ids = {cam["id"] for cam in geom["heldCameras"]}
    if bake_ids & held_ids:
        print("ABORT bake/held ids overlap in geometry")
        return 2
    masks = ev.compute_masks(canon, geom)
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
        "masks": {"hash": masks["hash"], "counts": masks["counts"]},
        "geometry": {
            "canonicalGlbSha256": ev.sha256_file(canon),
            "geometryJsonSha256": ev.sha256_file(geom_path),
            "probeSourceSha256": current_probe_sha,
        },
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / "PREREGISTRATION.json").write_text(
        json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"[freeze] root={root.as_posix()} config={args.probe_config} hashes={len(hashes)} "
          f"masks={masks['hash'][:12]} canon={doc['geometry']['canonicalGlbSha256'][:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
