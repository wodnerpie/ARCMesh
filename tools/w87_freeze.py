#!/usr/bin/env python3
"""W87 freeze (evaluation only): bind hashes, generate the frozen W82
raster overlay and the W87 renormalized overlay, and freeze
per-variant matched-mask hashes before the single prospective run.

Sequence (see Docs/07_validation/w87_preregistration.md):
  1. python tools/w82_gen_overlay.py --outdir <root>/overlay
  2. python tools/w87_gen_overlay.py --outdir <root>/overlay
  3. python tools/w87_evaluate.py --root <root> --stage build-probe-raw
  4. <root>/build-probe-raw/w87_probe_bil.exe --config prospective \
       --geometry-only --outdir <root>/geometry
  5. sha256sum tools/w87_probe.cpp > <root>/geometry/probe_source.sha256
  6. python tools/w87_freeze.py --root <root>

Writes <root>/PREREGISTRATION.json. The evaluator's preflight
recomputes every hash (including masks and overlays) and rejects any
mismatch with zero launches.
"""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w87_evaluate as ev  # noqa: E402
import w84_evaluate as E84  # noqa: E402


def run_gen(argv, what):
    proc = subprocess.run([sys.executable] + argv, capture_output=True, text=True)
    print(proc.stdout.strip())
    if proc.returncode != 0:
        print(f"ABORT {what} generation failed: {proc.stderr.strip()}")
        return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--probe-config", default="prospective", choices=["prospective"])
    args = ap.parse_args()
    root = Path(args.root)
    if (root / "PREREGISTRATION.json").exists():
        print(f"ABORT preregistration already exists under {root}")
        return 2
    geo_dir = root / "geometry"
    root_geom_path = geo_dir / "geometry.json"
    probe_sha_path = geo_dir / "probe_source.sha256"
    if not root_geom_path.is_file() or not probe_sha_path.is_file():
        print(f"ABORT geometry input missing under {geo_dir} "
              "(run build-probe-raw + --geometry-only first)")
        return 2
    recorded_probe_sha = probe_sha_path.read_text(encoding="utf-8").split()[0].lower()
    current_probe_sha = ev.sha256_file(ev.REPO / "tools/w87_probe.cpp")
    if recorded_probe_sha != current_probe_sha:
        print(f"ABORT probe source changed since geometry run: "
              f"recorded={recorded_probe_sha[:12]} current={current_probe_sha[:12]}")
        return 2
    root_geom = json.loads(root_geom_path.read_text(encoding="utf-8"))
    if root_geom.get("config") != args.probe_config:
        print(f"ABORT geometry config {root_geom.get('config')!r} != {args.probe_config!r}")
        return 2
    if [v.get("name") for v in root_geom.get("variants", [])] != ev.VARIANT_NAMES:
        print("ABORT geometry variant table mismatch")
        return 2
    geom_by_variant = {}
    for vname in ev.VARIANT_NAMES:
        canon = geo_dir / vname / "canonical.glb"
        geom_path = geo_dir / vname / "geometry.json"
        if not canon.is_file() or not geom_path.is_file():
            print(f"ABORT variant geometry missing: {vname}")
            return 2
        geom = json.loads(geom_path.read_text(encoding="utf-8"))
        if geom.get("config") != args.probe_config or geom.get("variantName") != vname:
            print(f"ABORT variant geometry mismatch for {vname}")
            return 2
        nyq = geom["nyquist"]
        bound = E84.DIAGNOSTIC["sine_nyquist_factor"] * min(
            nyq["minSourcePxPerUnit"] / 2.0, nyq["atlasTexelsPerUnitMin"] / 2.0)
        for c in range(3):
            fmag = math.hypot(geom["params"]["sineFx"][c], geom["params"]["sineFy"][c])
            if not fmag < bound:
                print(f"ABORT sine channel {c} frequency {fmag:.4f} not below bound {bound:.4f} ({vname})")
                return 2
        geom_by_variant[vname] = geom
    overlay_dir = root / "overlay"
    if not run_gen([str(ev.REPO / "tools/w82_gen_overlay.py"), "--bake",
                    str(ev.REPO / "src/geometry/bake.cpp"), "--raster",
                    str(ev.REPO / "src/geometry/raster.cpp"),
                    "--outdir", overlay_dir.as_posix()],
                   "connectivity/raster overlay"):
        return 2
    if not run_gen([str(ev.REPO / "tools/w87_gen_overlay.py"), "--bake",
                    str(ev.REPO / "src/geometry/bake.cpp"),
                    "--outdir", overlay_dir.as_posix()],
                   "renormalized overlay"):
        return 2
    overlay_info = {
        "overlayRenormSha256": ev.sha256_file(overlay_dir / "bake_renorm.cpp"),
        "overlayRenormDiffSha256": ev.sha256_file(overlay_dir / "bake_renorm.diff"),
        "overlayRasterSha256": ev.sha256_file(overlay_dir / "raster_id.cpp"),
        "overlayRasterDiffSha256": ev.sha256_file(overlay_dir / "raster_id.diff"),
        "overlayRasterHeaderSha256": ev.sha256_file(overlay_dir / "include/geometry/raster.h"),
        "overlayBakeHeaderSha256": ev.sha256_file(overlay_dir / "include/geometry/bake.h"),
        "prodBakeSha256": ev.sha256_file(ev.REPO / "src/geometry/bake.cpp"),
        "prodRasterSha256": ev.sha256_file(ev.REPO / "src/geometry/raster.cpp"),
    }
    if overlay_info["overlayRasterSha256"] != E84.EXPECTED_RASTER_OVERLAY_SHA256:
        print("ABORT raster overlay SHA != frozen W82 raster overlay: "
              f"{overlay_info['overlayRasterSha256']}")
        return 2
    if overlay_info["prodBakeSha256"] != E84.EXPECTED_PROD_BAKE_SHA256:
        print("ABORT production bake SHA changed since W79/W82 freeze")
        return 2
    if overlay_info["prodRasterSha256"] != E84.EXPECTED_PROD_RASTER_SHA256:
        print("ABORT production raster SHA changed since W82 freeze")
        return 2
    if overlay_info["overlayRenormSha256"] == overlay_info["overlayRasterSha256"]:
        print("ABORT renormalized overlay is not distinct from raster overlay")
        return 2
    masks_by_variant = {}
    geometry_info = {
        "geometryRootJsonSha256": ev.sha256_file(root_geom_path),
        "probeSourceSha256": current_probe_sha,
    }
    minima_problems = []
    for vname in ev.VARIANT_NAMES:
        canon = geo_dir / vname / "canonical.glb"
        geom_path = geo_dir / vname / "geometry.json"
        masks = ev.compute_masks(canon, geom_by_variant[vname])
        masks_by_variant[vname] = {"hash": masks["hash"], "counts": masks["counts"]}
        geometry_info[vname] = {
            "canonicalGlbSha256": ev.sha256_file(canon),
            "geometryJsonSha256": ev.sha256_file(geom_path),
        }
        for vi, cnt in enumerate(masks["counts"]):
            if not (cnt["interior"] > 1000 and cnt["hit"] > 0):
                minima_problems.append(f"{vname} view{vi}: interior/hit empty")
            for comp in range(17):
                for zone, minimum in ev.STRATA_MINIMA[comp].items():
                    have = cnt.get(f"comp{comp}{zone.capitalize()}", 0)
                    if have < minimum:
                        minima_problems.append(f"{vname} view{vi} comp{comp} {zone}: {have} < {minimum}")
    if minima_problems:
        print("ABORT strata minima unmet at freeze: " + "; ".join(minima_problems[:30]))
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
        "masks": masks_by_variant,
        "overlay": overlay_info,
        "geometry": geometry_info,
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / "PREREGISTRATION.json").write_text(
        json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"[freeze] root={root.as_posix()} config={args.probe_config} hashes={len(hashes)} "
          f"renorm={overlay_info['overlayRenormSha256'][:12]} raster={overlay_info['overlayRasterSha256'][:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
