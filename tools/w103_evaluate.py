#!/usr/bin/env python
"""W103 evaluator: applies FROZEN decision rules to w103_probe JSON output,
and implements the W88-style freeze -> preflight -> single confirmation ->
strict finalization protocol.

Decision rules (frozen; changing them after a freeze is a preflight mismatch
because this file is hashed into the preregistration):

Crafted cases (tools/w103_integration/w103_probe.cpp, mode=crafted):
  * Every case: parityEval must be true and parityWriterViolations must be 0
    (replica instrumentation validity; failure = INSTRUMENTATION-INVALID).
  * C0_clean: leaked == 0 and validTexels > 0 (negative control).
  * C1_zeroNormalFallback: leaked == 4, leakedFromOcclusion == 0, every leak
    verdict == backface, writer.rawLen == 0, writer.geometricFallback true,
    eval.rawLen == 0  => mechanism ZERO-NORMAL-FALLBACK confirmed.
  * C1b_allZeroNormals: leaked == validTexels, occlusion 0 => confirmed variant.
  * C2_sharedEdgeSplitNormals: mechanism EDGE-TIE confirmed iff >= 1 leak has
    writer.slot != eval.slot, worldDist < 1e-9, verdict backface; otherwise
    recorded as NOT OBSERVED in this construction (either outcome is a result).
  * C3_uvOverlapOwner: leaked > 0, every leak owner-differ, occlusion 0
    => mechanism OWNER-OVERLAP confirmed.
  * C3b_centroidShrinkOverlap: leaked == 0 required (overlap without an
    evaluator winner change must not leak).
  * C5_meshRayAsymmetry: leaked == 0 and rejectedOccluded > 0 required.
  * C6_optionsMismatch_NONPRODUCTION: leaked == validTexels (sensitivity only;
    production bake uses default visibility options, only gutterDilation is
    set from the request -- src/app/surface_stage.cpp).
  * C6b_permutedSources_NONPRODUCTION: leaked == validTexels (sensitivity only;
    production passes the same source array to bake and evaluate).
  * P1_corruptSourceToBackView: leaked == validTexels, occlusion 0.
  * P2_fakeNearDepthAtEval: leaked == validTexels, leakedFromOcclusion ==
    validTexels (evaluator DOES attribute occlusion when present).
  * P3_corruptSourceMinus1: leaked == validTexels, occlusion 0.
  * C4_nearZeroBlendPrecision: if c4Found, confirmed iff the target texel
    (c4TargetTexelX/Y) appears in leaks with writer.slot == eval.slot,
    writer.rawLen < 1e-6, incWriter >= 0.15 > incEval. If not found in the
    frozen grid (70001 log points, t in [1e-13, 1e-6]): precise negative.

Production cases (mode=production; fresh dev cameras, procedural RGB,
depthMap=nullptr, default BakeOptions, production buildAtlasCompact):
  * parityEval true, parityWriterViolations 0, atlasValid true required.
  * Every leak classified by frozen precedence:
      1 verdict invalidSourceView                     -> invalid-source
      2 writer.rawLen==0 and eval.rawLen==0 and
        writer.geometricFallback                      -> zero-normal-fallback
      3 owner differs and worldDist > 1e-6            -> owner-overlap-world
      4 owner differs and worldDist <= 1e-6 and
        normalAngleDeg > 0.01                         -> owner-edge-split-normal
      5 owner same and eval.rawLen < 1e-6 and
        incWriter >= 0.15 > incEval                   -> near-zero-blend-precision
      6 owner same and not projValid                  -> behind-or-invalid-projection
      7 otherwise                                     -> unclassified (FAIL)
  * visibilityChosenButHidden == leaked when stride == 1 (corroboration check).
  * Census fields are reported verbatim; no gate is loosened by this script.

Protocol modes:
  check-crafted <crafted.json> <summary-out.json>
  check-production <production.json> <summary-out.json>
  freeze <root> <probe-exe> <ply-thin-gap>   (hash manifest -> preregistration.json)
  preflight <preregistration.json>           (zero launches; exit 2 on mismatch)
  confirm <preregistration.json> <probe-exe> <ply-thin-gap> <results-dir>
      internal preflight first (exit 2, zero launches, on mismatch); then
      exactly ONE probe launch (production thin-gap, atlas 1024); then
      classification; then strict finalization (LF SHA256SUMS + verify).
      Exit 0 = rules pass, 1 = rule failure reported, 2 = preflight mismatch.
"""

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RULES_VERSION = "w103-rules-v1"
ATLAS_SIZE = 1024
EXPECTED_PLY_SHA256 = {
    "ordinary": "617cf2faeef7205d66ccbc033f09fb8605d59ead68fef705aa4b1d487cc2e22d",
    "thin-gap": "abdf296e3ecc63724f3eadb90f04e4d70bb3ac6e15fccc1448b75937d96d22b4",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_lf(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ------------------------------------------------------------------ rules

def check_case_parity(case, checks):
    ok = case.get("parityEval") is True and case.get("parityWriterViolations") == 0
    checks.append({
        "case": case.get("name"),
        "rule": "parity (replica reproduces production counts; writer verdicts visible)",
        "pass": ok,
        "detail": f"parityEval={case.get('parityEval')} predLeaks={case.get('predLeaks')} "
                  f"leaked={case.get('leaked')} predOcc={case.get('predLeaksFromOcclusion')} "
                  f"leakedOcc={case.get('leakedFromOcclusion')} "
                  f"writerViolations={case.get('parityWriterViolations')}",
    })
    return ok


def eval_leak(writer, ev, leak):
    if leak.get("verdict") == "invalidSourceView":
        return "invalid-source"
    if writer is None:
        return "unclassified"
    if writer.get("rawLen") == 0 and ev.get("rawLen") == 0 and writer.get("geometricFallback"):
        return "zero-normal-fallback"
    owner_differ = writer.get("slot") != ev.get("slot")
    world_dist = leak.get("worldDist") or 0.0
    if owner_differ and world_dist > 1e-6:
        return "owner-overlap-world"
    angle = leak.get("normalAngleDeg")
    if owner_differ and world_dist <= 1e-6 and angle is not None and angle > 0.01:
        return "owner-edge-split-normal"
    inc_w = leak.get("incWriter")
    inc_e = leak.get("incEval")
    if (not owner_differ and (ev.get("rawLen") or 1e30) < 1e-6
            and inc_w is not None and inc_e is not None and inc_w >= 0.15 > inc_e):
        return "near-zero-blend-precision"
    if not owner_differ and leak.get("projValid") is False:
        return "behind-or-invalid-projection"
    return "unclassified"


def classify_production(case):
    """Returns (classes_by_index, counts) applying the frozen precedence."""
    classes = []
    counts = {}
    for leak in case.get("leaks", []):
        cls = eval_leak(leak.get("writer"), leak.get("eval") or {}, leak)
        classes.append(cls)
        counts[cls] = counts.get(cls, 0) + 1
    return classes, counts


def check_crafted(data):
    checks = []
    mechanisms = {}
    cases = {c["name"]: c for c in data.get("cases", [])}
    for case in data.get("cases", []):
        check_case_parity(case, checks)

    def record(name, rule, passed, detail):
        checks.append({"case": name, "rule": rule, "pass": bool(passed), "detail": detail})

    c = cases.get("C0_clean")
    if c:
        record("C0_clean", "negative control: no leaks on clean scene",
               c["leaked"] == 0 and c["validTexels"] > 0,
               f"valid={c['validTexels']} leaked={c['leaked']}")

    c = cases.get("C1_zeroNormalFallback")
    if c:
        ok = (c["leaked"] == 4 and c["leakedFromOcclusion"] == 0 and all(
            l["verdict"] == "backface" and l["writer"] and l["writer"]["rawLen"] == 0
            and l["writer"]["geometricFallback"] and l["eval"]["rawLen"] == 0
            for l in c["leaks"]))
        mechanisms["zero-normal-fallback"] = "CONFIRMED" if ok else "NOT-CONFIRMED"
        record("C1_zeroNormalFallback", "exact zero blend: bake geometric fallback vs evaluator zero normal",
               ok, f"leaked={c['leaked']} occ={c['leakedFromOcclusion']}")

    c = cases.get("C1b_allZeroNormals")
    if c:
        ok = c["leaked"] == c["validTexels"] and c["leakedFromOcclusion"] == 0
        mechanisms["zero-normal-fallback-allzero"] = "CONFIRMED" if ok else "NOT-CONFIRMED"
        record("C1b_allZeroNormals", "all-zero normals leak on every valid texel", ok,
               f"valid={c['validTexels']} leaked={c['leaked']}")

    c = cases.get("C2_sharedEdgeSplitNormals")
    if c:
        hit = [l for l in c["leaks"] if l["writer"] and l["eval"]
               and l["writer"]["slot"] != l["eval"]["slot"]
               and (l["worldDist"] or 0) < 1e-9 and l["verdict"] == "backface"]
        mechanisms["edge-tie-split-normal"] = "CONFIRMED" if hit else "NOT OBSERVED"
        record("C2_sharedEdgeSplitNormals", "shared-edge tie with split normals (recorded either way)",
               True, f"leaked={c['leaked']} edge-tie-classified={len(hit)}")

    c = cases.get("C3_uvOverlapOwner")
    if c:
        ok = c["leaked"] > 0 and c["leakedFromOcclusion"] == 0 and all(
            l["writer"] and l["eval"] and l["writer"]["slot"] != l["eval"]["slot"]
            for l in c["leaks"])
        mechanisms["owner-overlap-maxleast"] = "CONFIRMED" if ok else "NOT-CONFIRMED"
        record("C3_uvOverlapOwner", "strict UV overlap: evaluator max-least owner differs from writer first-slot",
               ok, f"leaked={c['leaked']} valid={c['validTexels']}")

    c = cases.get("C3b_centroidShrinkOverlap")
    if c:
        record("C3b_centroidShrinkOverlap", "overlap without winner change must not leak",
               c["leaked"] == 0, f"leaked={c['leaked']}")

    c = cases.get("C5_meshRayAsymmetry")
    if c:
        record("C5_meshRayAsymmetry", "bake mesh-ray rejection is stricter; no leak, occluded rejections > 0",
               c["leaked"] == 0 and c["rejectedOccluded"] > 0,
               f"leaked={c['leaked']} rejectedOccluded={c['rejectedOccluded']}")

    c = cases.get("C6_optionsMismatch_NONPRODUCTION")
    if c:
        record("C6_optionsMismatch_NONPRODUCTION", "sensitivity only: relaxed bake floor leaks under default evaluator",
               c["leaked"] == c["validTexels"], f"valid={c['validTexels']} leaked={c['leaked']}")

    c = cases.get("C6b_permutedSources_NONPRODUCTION")
    if c:
        record("C6b_permutedSources_NONPRODUCTION", "sensitivity only: permuted evaluator sources leak",
               c["leaked"] == c["validTexels"], f"valid={c['validTexels']} leaked={c['leaked']}")

    c = cases.get("P1_corruptSourceToBackView")
    if c:
        record("P1_corruptSourceToBackView", "positive: corrupted source to back-facing view detected",
               c["leaked"] == c["validTexels"] and c["leakedFromOcclusion"] == 0,
               f"valid={c['validTexels']} leaked={c['leaked']}")

    c = cases.get("P2_fakeNearDepthAtEval")
    if c:
        record("P2_fakeNearDepthAtEval", "positive: near depth at eval attributed to occlusion",
               c["leaked"] == c["validTexels"] and c["leakedFromOcclusion"] == c["validTexels"],
               f"valid={c['validTexels']} leaked={c['leaked']} occ={c['leakedFromOcclusion']}")

    c = cases.get("P3_corruptSourceMinus1")
    if c:
        record("P3_corruptSourceMinus1", "positive: missing source view detected, not occlusion",
               c["leaked"] == c["validTexels"] and c["leakedFromOcclusion"] == 0,
               f"valid={c['validTexels']} leaked={c['leaked']}")

    c = cases.get("C4_nearZeroBlendPrecision")
    if c:
        if c.get("c4Found"):
            tx, ty = c.get("c4TargetTexelX"), c.get("c4TargetTexelY")
            hit = [l for l in c["leaks"] if l["x"] == tx and l["y"] == ty]
            ok = bool(hit) and hit[0]["writer"] and hit[0]["eval"] \
                and hit[0]["writer"]["slot"] == hit[0]["eval"]["slot"] \
                and (hit[0]["writer"]["rawLen"] or 1e30) < 1e-6 \
                and hit[0]["incWriter"] is not None and hit[0]["incWriter"] >= 0.15 \
                and hit[0]["incEval"] is not None and hit[0]["incEval"] < 0.15
            mechanisms["near-zero-blend-precision"] = "CONFIRMED" if ok else "NOT-CONFIRMED"
            record("C4_nearZeroBlendPrecision", "near-zero blend: same owner, incidences straddle 0.15",
                   ok, f"foundT={c.get('c4T')} incW={c.get('c4IncWriter')} incE={c.get('c4IncEval')} leaked={c['leaked']}")
        else:
            mechanisms["near-zero-blend-precision"] = "NOT FOUND in frozen grid"
            record("C4_nearZeroBlendPrecision", "precise negative within frozen grid",
                   True, "grid 70001 log points t in [1e-13, 1e-6], no straddle")

    passed = all(ch["pass"] for ch in checks)
    return {"mode": "crafted", "rulesVersion": RULES_VERSION, "pass": passed,
            "mechanisms": mechanisms, "checks": checks}


def check_production(data):
    checks = []
    case = data["case"]
    parity_ok = check_case_parity(case, checks)
    checks.append({"case": "production", "rule": "production atlas passes validateAtlas",
                   "pass": case.get("atlasValid") is True,
                   "detail": f"atlasValid={case.get('atlasValid')} err={case.get('atlasError')}"})
    classes, counts = classify_production(case)
    unclassified = counts.get("unclassified", 0)
    checks.append({"case": "production",
                   "rule": "every leak classified by frozen precedence",
                   "pass": unclassified == 0,
                   "detail": f"leaked={case['leaked']} occ={case['leakedFromOcclusion']} classes={counts}"})
    if case.get("visibilityStride") == 1:
        checks.append({"case": "production",
                       "rule": "measureViewVisibility corroboration at stride 1",
                       "pass": case.get("visibilityChosenButHidden") == case["leaked"],
                       "detail": f"hidden={case.get('visibilityChosenButHidden')} leaked={case['leaked']}"})
    passed = all(ch["pass"] for ch in checks)
    census = {k: case.get(k) for k in sorted(case) if k.startswith("census")}
    return {"mode": "production", "rulesVersion": RULES_VERSION, "pass": passed,
            "parityOk": parity_ok, "leakClasses": counts, "leakClassPerTexel": classes,
            "census": census, "checks": checks,
            "leaked": case["leaked"], "leakedFromOcclusion": case["leakedFromOcclusion"]}


# ------------------------------------------------------------- freeze logic

def freeze_file_list(probe_exe: Path, ply_thin: Path):
    files = []
    def add(p: Path, label=None):
        p = p.resolve()
        files.append({"path": str(p), "label": label or p.name,
                      "bytes": p.stat().st_size, "sha256": sha256_file(p)})

    add(REPO / "tools/w103_integration/CMakeLists.txt")
    add(REPO / "tools/w103_integration/w103_probe.cpp")
    add(REPO / "tools/w103_evaluate.py")
    add(REPO / "tools/w66_integration/CMakeLists.txt")
    add(REPO / "tools/w65_integration/CMakeLists.txt")
    add(REPO / "tools/w65_make_test_copies.py")
    for pat in ("src/geometry/*.cpp", "src/geometry/*.h", "src/image/*.cpp", "src/image/*.h"):
        for p in sorted(REPO.glob(pat)):
            add(p)
    overlay = REPO / "tools/w61_lowmem/overlay/geometry"
    for name in ("marching_cubes.cpp", "marching_cubes.h"):
        if (overlay / name).is_file():
            add(overlay / name)
    add(REPO / "tools/w64_mesh_audit.cpp")
    add(probe_exe.resolve(), "w103_probe.exe (prospective build)")
    add(ply_thin.resolve(), "thin-gap PLY (W66 diag dev-eval1, W54 hash)")
    return files


def build_prereg(probe_exe: Path, ply_thin: Path):
    thin_hash = sha256_file(ply_thin.resolve())
    return {
        "initiative": "W103 focused CPU synthetic leakage diagnostic",
        "rulesVersion": RULES_VERSION,
        "atlasSize": ATLAS_SIZE,
        "expectedThinGapPlySha256": EXPECTED_PLY_SHA256["thin-gap"],
        "thinGapPlySha256AtFreeze": thin_hash,
        "thinGapHashMatchesExpected": thin_hash == EXPECTED_PLY_SHA256["thin-gap"],
        "confirmation": {
            "command": "w103_probe.exe production <thin-gap PLY> production-thin-gap.json 1024",
            "launches": 1,
            "note": "single disjoint confirmation on thin-gap after dev miniature controls and dev ordinary run",
        },
        "files": freeze_file_list(probe_exe, ply_thin),
    }


def verify_prereg(prereg):
    """Returns (ok, mismatches). Pure hashing: launches nothing."""
    mismatches = []
    for entry in prereg.get("files", []):
        p = Path(entry["path"])
        if not p.is_file():
            mismatches.append(f"MISSING {entry['path']}")
            continue
        actual = sha256_file(p)
        if actual != entry["sha256"]:
            mismatches.append(f"HASH {entry['path']}: expected {entry['sha256']} got {actual}")
    return (not mismatches), mismatches


# ------------------------------------------------------------------- modes

def mode_check_crafted(args):
    data = load_json(Path(args[0]))
    summary = check_crafted(data)
    write_lf(Path(args[1]), json.dumps(summary, indent=2) + "\n")
    print(f"crafted: {'PASS' if summary['pass'] else 'FAIL'} "
          f"({sum(c['pass'] for c in summary['checks'])}/{len(summary['checks'])} checks)")
    for k, v in summary["mechanisms"].items():
        print(f"  mechanism {k}: {v}")
    return 0 if summary["pass"] else 1


def mode_check_production(args):
    data = load_json(Path(args[0]))
    summary = check_production(data)
    write_lf(Path(args[1]), json.dumps(summary, indent=2) + "\n")
    print(f"production: {'PASS' if summary['pass'] else 'FAIL'} leaked={summary['leaked']} "
          f"occ={summary['leakedFromOcclusion']} classes={summary['leakClasses']}")
    return 0 if summary["pass"] else 1


def mode_freeze(args):
    root, exe, ply = Path(args[0]), Path(args[1]), Path(args[2])
    prereg = build_prereg(exe, ply)
    out = root / "preregistration.json"
    write_lf(out, json.dumps(prereg, indent=2) + "\n")
    print(f"freeze: {len(prereg['files'])} files -> {out} "
          f"(thinGapHashMatchesExpected={prereg['thinGapHashMatchesExpected']})")
    return 0 if prereg["thinGapHashMatchesExpected"] else 1


def mode_preflight(args):
    prereg = load_json(Path(args[0]))
    ok, mismatches = verify_prereg(prereg)
    if ok:
        print(f"preflight PASS ({len(prereg['files'])} files, zero launches)")
        return 0
    print("preflight FAIL (zero launches):")
    for m in mismatches:
        print(f"  {m}")
    return 2


def mode_confirm(args):
    prereg_path, exe, ply, results_dir = Path(args[0]), Path(args[1]), Path(args[2]), Path(args[3])
    results_dir.mkdir(parents=True, exist_ok=True)
    prereg = load_json(prereg_path)
    ok, mismatches = verify_prereg(prereg)
    if not ok:
        print("confirm ABORTED by internal preflight (zero launches):")
        for m in mismatches:
            print(f"  {m}")
        return 2
    print(f"internal preflight PASS ({len(prereg['files'])} files); launching confirmation once")
    out_json = results_dir / "production-thin-gap.json"
    log_path = results_dir / "confirm-probe.log"
    cmd = [str(exe.resolve()), "production", str(ply.resolve()), str(out_json), str(ATLAS_SIZE)]
    write_lf(results_dir / "commands.txt",
             (" ".join(cmd) + "\n"
              f"preflight: python tools/w103_evaluate.py preflight {prereg_path}\n"
              f"freeze rules: {RULES_VERSION}\n"))
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = time.perf_counter() - t0
    write_lf(log_path, f"rc={proc.returncode} wallSeconds={elapsed:.3f}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
    if proc.returncode != 0:
        print(f"confirm probe FAILED rc={proc.returncode} wall={elapsed:.3f}s (see {log_path})")
        return 1
    summary = check_production(load_json(out_json))
    summary["confirmWallSeconds"] = round(elapsed, 3)
    write_lf(results_dir / "summary.json", json.dumps(summary, indent=2) + "\n")
    write_lf(results_dir / "preregistration.json", json.dumps(prereg, indent=2) + "\n")
    print(f"confirm: {'PASS' if summary['pass'] else 'FAIL'} leaked={summary['leaked']} "
          f"occ={summary['leakedFromOcclusion']} classes={summary['leakClasses']} wall={elapsed:.3f}s")
    # Strict finalization: LF SHA256SUMS over the evidence set, then verify.
    members = ["commands.txt", "confirm-probe.log", "preregistration.json",
               "production-thin-gap.json", "summary.json"]
    lines = []
    for name in members:
        p = results_dir / name
        lines.append(f"{sha256_file(p)}  {name}")
    sums_path = results_dir / "SHA256SUMS"
    write_lf(sums_path, "\n".join(lines) + "\n")
    bad = []
    for line in lines:
        digest, name = line.split("  ", 1)
        if sha256_file(results_dir / name) != digest:
            bad.append(name)
    raw = sums_path.read_bytes()
    if bad or b"\r" in raw:
        print(f"finalization VERIFY FAILED bad={bad} crBytes={raw.count(bytes([13]))}")
        return 1
    print(f"finalization OK: {sums_path} ({len(members)} entries, 0 CR bytes, sha256sum -c clean)")
    return 0 if summary["pass"] else 1


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 64
    mode, args = argv[1], argv[2:]
    if mode == "check-crafted" and len(args) == 2:
        return mode_check_crafted(args)
    if mode == "check-production" and len(args) == 2:
        return mode_check_production(args)
    if mode == "freeze" and len(args) == 3:
        return mode_freeze(args)
    if mode == "preflight" and len(args) == 1:
        return mode_preflight(args)
    if mode == "confirm" and len(args) == 4:
        return mode_confirm(args)
    print(__doc__)
    return 64


if __name__ == "__main__":
    sys.exit(main(sys.argv))
