#!/usr/bin/env python3
"""Wide-baseline decisive driver (Docs/07_validation/wide-baseline-cpu/PLAN.md).

Reuses run_cpu_usability's independent audit (read-only import) to run the
locked base argv on retained hash-frozen scenes, including the RING guard
scene that harness does not list. Ground truth is evaluation-only.

Usage:
  python tools/wide_baseline_cpu/run_wide.py --exe <arcmesh.exe> \
      --out <fresh-root> --scenes <retained-scenes-root> \
      [--only A1,A2,A4,C2,RING] [--extra "--consistency 2"] ...
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "cpu_reconstruction_usability"))
import run_cpu_usability as H  # noqa: E402

_BOOLEAN = {"--refine-occ", "--refine-facing", "--sweep-facing", "--refine-trim-worst", "--consistency-soft",
            "--consistency-local-tol", "--consistency-covisible",
            "--consistency-geo-independent", "--extract-component-support",
            "--geometry-only", "--json", "--resume"}


def _override(argv, additions):
    """Flag-aware override: boolean flags in `additions` take no value."""
    pairs, i = [], 0
    while i < len(additions):
        if additions[i] in _BOOLEAN:
            pairs.append((additions[i], None))
            i += 1
        elif i + 1 < len(additions):
            pairs.append((additions[i], additions[i + 1]))
            i += 2
        else:
            pairs.append((additions[i], None))
            i += 1
    drop = {f for f, _ in pairs}
    out, j = [], 0
    while j < len(argv):
        tok = argv[j]
        if tok in drop:
            j += 1 if tok in _BOOLEAN else 2
            continue
        out.append(tok)
        j += 1
    for f, v in pairs:
        out.append(f)
        if v is not None:
            out.append(v)
    return out


H.override = _override  # boolean-safe (upstream override assumes flag/value pairs)

# id -> (dir name, shape, geometry_only, freeze)
SCENES = {
    "A1": ("sphere-checker8-v8", "sphere", False, True),
    "A2": ("sphere-hash8-v8", "sphere", True, False),
    "A3": ("sphere-checker8-v32", "sphere", True, False),
    "A4": ("sphere-hash8-v32", "sphere", True, False),
    "C1": ("box-checker8-v16", "box", True, False),
    "C2": ("box-hash8-v16", "box", True, False),
    "RING": ("ring24-hash8-el20", "sphere", True, False),
    "RINGCHK": ("ring24-checker8-el20", "sphere", True, False),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--only", default="A1,A2,A4,C2,RING")
    ap.add_argument("--extra", action="append", default=[],
                    help="extra reconstruct flags, appended (exploratory probes only)")
    ap.add_argument("--oneapi-bin", default=H.ONEAPI_BIN_DEFAULT)
    args = ap.parse_args()

    exe, out, scenes = Path(args.exe), Path(args.out), Path(args.scenes)
    if not exe.is_file():
        print(f"PREFLIGHT-FAIL executable missing: {exe}")
        return 2
    if out.exists() and any(out.iterdir()):
        print(f"PREFLIGHT-FAIL output root already exists and is not empty: {out}")
        return 2
    out.mkdir(parents=True, exist_ok=True)
    # verify retained manifests where present (read-only)
    h = H.Harness(exe, out, out / "scene-manifests", args.oneapi_bin)
    results = {"exe": str(exe), "exe_sha256": H.sha256_file(exe),
               "usable_gate": H.USABLE, "scenes": {}}
    extra_tokens = []
    for e in args.extra:
        extra_tokens += e.split()
    for sid in [s.strip() for s in args.only.split(",") if s.strip()]:
        dirname, shape, geom_only, freeze = SCENES[sid]
        cap = scenes / dirname
        man = scenes / f"{dirname}.manifest.json"
        if man.is_file():
            want = json.loads(man.read_text())["files"]
            got = {str(p.relative_to(cap)): H.sha256_file(p)
                   for p in sorted(cap.rglob("*")) if p.is_file()}
            if got != want:
                print(f"PREFLIGHT-FAIL scene {dirname} fails its manifest")
                return 2
        truth = json.loads((cap / "truth.json").read_text())
        print(f"=== {sid} ({dirname}) ===", flush=True)
        entry = H.audit_scene(h, sid, shape, cap, truth, tuple(extra_tokens),
                              geom_only, freeze, out)
        entry["extra"] = extra_tokens
        results["scenes"][sid] = entry
        m = entry.get("metrics")
        if m:
            d = entry.get("depth", {})
            print(f"  usable={m['usable']} mean={m['err_mean']:.4f} p95={m['err_p95']:.4f} "
                  f"max={m['err_max']:.4f} comp={m['components']} "
                  f"largest={m['largest_component_face_fraction']:.3f} "
                  f"volrel={m['volume_rel_err']:.4f} depth<=0.1={d.get('frac_le_0.10')}",
                  flush=True)
        else:
            print(f"  FAILED rc={entry.get('rc')} err={str(entry.get('error'))[:300]}", flush=True)
        (out / "results.json").write_text(json.dumps(results, indent=1, sort_keys=True) + "\n",
                                           encoding="utf-8")
    failed = [s for s, e in results["scenes"].items() if "metrics" not in e]
    usable = [s for s, e in results["scenes"].items()
              if e.get("metrics", {}).get("usable")]
    print(f"done: {len(results['scenes']) - len(failed)}/{len(results['scenes'])} audited; usable={usable}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
