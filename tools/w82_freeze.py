#!/usr/bin/env python3
"""W82 freeze (evaluation only): bind hashes, generate all overlays, frozen
config and matched-mask hashes before the single prospective run.

Sequence (see Docs/07_validation/w82_preregistration.md):
  1. python tools/w82_gen_overlay.py --outdir <root>/overlay
  2. python tools/w82_evaluate.py --root <root> --stage build-probe-raw
  3. <root>/build-probe-raw/w82_probe_bil.exe --config <cfg> --geometry-only \
       --outdir <root>/geometry
  4. sha256sum tools/w82_probe.cpp > <root>/geometry/probe_source.sha256
  5. python tools/w82_freeze.py --root <root> --probe-config <cfg>
     (regenerates the W79 guard overlay via tools/w79_gen_overlay.py, the
     frozen W81 plane overlay via tools/w81_gen_overlay.py, and the W82
     connectivity + raster overlays via tools/w82_gen_overlay.py; binds all
     overlay, header, diff and production bake/raster hashes)

Writes <root>/PREREGISTRATION.json. The evaluator's preflight recomputes
every hash (including masks and all overlays) and rejects any mismatch with
zero launches. Harness helpers are imported from tools/w82_evaluate.py (which
itself reuses tools/w81_evaluate.py by reference).
"""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w82_evaluate as ev  # noqa: E402

EXPECTED_GUARD_OVERLAY_SHA256 = "28877a3b9a71005c50f16537c7a4dc860f18443c44c2778221c2a1c31f06cbda"
EXPECTED_PROD_BAKE_SHA256 = "4e4554ff77659de7ef498f8c6be53279f4df80fae607f11b3110568771a5a16c"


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
    current_probe_sha = ev.sha256_file(ev.REPO / "tools/w82_probe.cpp")
    if recorded_probe_sha != current_probe_sha:
        print(f"ABORT probe source changed since geometry run: "
              f"recorded={recorded_probe_sha[:12]} current={current_probe_sha[:12]}")
        return 2
    geom = json.loads(geom_path.read_text(encoding="utf-8"))
    if geom.get("config") != args.probe_config:
        print(f"ABORT geometry config {geom.get('config')!r} != {args.probe_config!r}")
        return 2
    nyq = geom["nyquist"]
    bound = ev.DIAGNOSTIC["sine_nyquist_factor"] * min(
        nyq["minSourcePxPerUnit"] / 2.0, nyq["atlasTexelsPerUnitMin"] / 2.0)
    for c in range(3):
        fmag = math.hypot(geom["params"]["sineFx"][c], geom["params"]["sineFy"][c])
        if not fmag < bound:
            print(f"ABORT sine channel {c} frequency {fmag:.4f} not below bound {bound:.4f}")
            return 2
    bake_ids = {cam["id"] for cam in geom["bakeCameras"]}
    held_ids = {cam["id"] for cam in geom["heldCameras"]}
    if bake_ids & held_ids:
        print("ABORT bake/held ids overlap in geometry")
        return 2
    overlay_dir = root / "overlay"
    if not run_gen([str(ev.REPO / "tools/w79_gen_overlay.py"), "--bake",
                    str(ev.REPO / "src/geometry/bake.cpp"),
                    "--out-cr", (overlay_dir / "bake_cr.cpp").as_posix(),
                    "--out-guard", (overlay_dir / "bake_guard.cpp").as_posix()],
                   "guard overlay"):
        return 2
    if not run_gen([str(ev.REPO / "tools/w81_gen_overlay.py"), "--bake",
                    str(ev.REPO / "src/geometry/bake.cpp"),
                    "--out-plane", (overlay_dir / "bake_plane.cpp").as_posix()],
                   "plane overlay"):
        return 2
    if not run_gen([str(ev.REPO / "tools/w82_gen_overlay.py"), "--bake",
                    str(ev.REPO / "src/geometry/bake.cpp"), "--raster",
                    str(ev.REPO / "src/geometry/raster.cpp"),
                    "--outdir", overlay_dir.as_posix()],
                   "connectivity/raster overlay"):
        return 2
    overlay_info = {
        "overlayCrSha256": ev.sha256_file(overlay_dir / "bake_cr.cpp"),
        "overlayCrDiffSha256": ev.sha256_file(overlay_dir / "bake_cr.diff"),
        "overlayGuardSha256": ev.sha256_file(overlay_dir / "bake_guard.cpp"),
        "overlayGuardDiffSha256": ev.sha256_file(overlay_dir / "bake_guard.diff"),
        "overlayPlaneSha256": ev.sha256_file(overlay_dir / "bake_plane.cpp"),
        "overlayPlaneDiffSha256": ev.sha256_file(overlay_dir / "bake_plane.diff"),
        "overlayConnSha256": ev.sha256_file(overlay_dir / "bake_conn.cpp"),
        "overlayConnDiffSha256": ev.sha256_file(overlay_dir / "bake_conn.diff"),
        "overlayRasterSha256": ev.sha256_file(overlay_dir / "raster_id.cpp"),
        "overlayRasterDiffSha256": ev.sha256_file(overlay_dir / "raster_id.diff"),
        "overlayRasterHeaderSha256": ev.sha256_file(overlay_dir / "include/geometry/raster.h"),
        "overlayBakeHeaderSha256": ev.sha256_file(overlay_dir / "include/geometry/bake.h"),
        "prodBakeSha256": ev.sha256_file(ev.REPO / "src/geometry/bake.cpp"),
        "prodRasterSha256": ev.sha256_file(ev.REPO / "src/geometry/raster.cpp"),
    }
    if len({overlay_info["overlayGuardSha256"], overlay_info["overlayPlaneSha256"],
            overlay_info["overlayConnSha256"], overlay_info["overlayRasterSha256"]}) != 4:
        print("ABORT overlays are not all distinct (not isolated)")
        return 2
    if overlay_info["overlayGuardSha256"] != EXPECTED_GUARD_OVERLAY_SHA256:
        print("ABORT guard overlay SHA != hash-verified W79 overlay: "
              f"{overlay_info['overlayGuardSha256']}")
        return 2
    if overlay_info["prodBakeSha256"] != EXPECTED_PROD_BAKE_SHA256:
        print("ABORT production bake SHA changed since W79: "
              f"{overlay_info['prodBakeSha256']}")
        return 2
    masks = ev.compute_masks(canon, geom)
    minima_problems = []
    for vi, cnt in enumerate(masks["counts"]):
        for comp in range(8):
            for zone, minimum in ev.STRATA_MINIMA[comp].items():
                have = cnt.get(f"comp{comp}{zone.capitalize()}", 0)
                if have < minimum:
                    minima_problems.append(f"view{vi} comp{comp} {zone}: {have} < {minimum}")
    if minima_problems:
        print("ABORT strata minima unmet at freeze: " + "; ".join(minima_problems))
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
        "masks": {"hash": masks["hash"], "counts": masks["counts"]},
        "overlay": overlay_info,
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
