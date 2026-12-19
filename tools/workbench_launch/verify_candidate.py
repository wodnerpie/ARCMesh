#!/usr/bin/env python3
"""Headless proof that the qualified workbench and the corrected integrated
CPU candidate CLI cooperate through a clean launch, using candidate preset.
(The candidate binary is the read-only immutable copy; its dir has no
adjacent OpenCV DLL, so OpenCV must resolve from the pinned bin.)

Scope (no GPU, no reconstruction, no desktop, 2 logical CPUs via affinity
0x3 inherited by children):

  1. pins: candidate CLI hash, qualified workbench hash, OpenCV beside the
     candidate, published run artifacts; archived repo evidence snapshot
  2. launcher `--preset candidate --strict-runtime check` (clean env):
     candidate pin + full DLL closures for workbench and candidate CLI
  3. negatives: candidate on a bare stock PATH still fails 0xC0000135;
     cross-preset confusion (candidate under qualified, qualified under
     candidate) refuses with a --preset hint -- no silent fallback
  4. cooperation: workbench --probe-only against the candidate CLI, and
     candidate CLI --version, both through the launcher in a clean env
  5. publication audit (READ-ONLY) of the candidate's published synthetic
     output .../out-success-integrated/: photos.json ok/cpu plus every
     artifact hash re-verified against the files on disk in run/
  6. textured preview: workbench --glb-texture-test on run/model.glb
  7. reopen: workbench --reopen-dump on run/ (second-process read of the
     candidate's publication); any failure is reported as a blocker with
     the dump fields, never papered over
  8. GUI dry-run under --preset candidate (constructs argv/env, spawns
     nothing -- this harness never opens a desktop window)
  9. archived repo evidence hashes unchanged after the whole run

Outputs go ONLY to fresh private scratch under
D:/ARCMesh/workbench-launch-scratch-20261217/candidate-verify-<ts>/
(report + evidence/ copies there, exclusive-create writes). Nothing in
the integration root or the repo is written. Exit 0 iff every step passes.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arcmesh_launch as L  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
ARCHIVED_EVIDENCE_DIR = REPO_ROOT / "Docs/07_validation/workbench-launch/evidence"
SCRATCH_ROOT = Path(r"D:/ARCMesh/workbench-launch-scratch-20261217")
PUBLISHED_OUT = Path(
    r"D:/ARCMesh/cpu-accel-integration-20261217-v1/out-success-integrated")
RUN_DIR = PUBLISHED_OUT / "run"
DLL_NOT_FOUND = 0xC0000135


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def set_affinity(mask: int) -> bool:
    if os.name != "nt":
        return False
    try:
        h = ctypes.windll.kernel32.GetCurrentProcess()  # type: ignore[attr-defined]
        return bool(ctypes.windll.kernel32.SetProcessAffinityMask(h, mask))  # type: ignore[attr-defined]
    except Exception:
        return False


def run(argv: list[str], env: dict, timeout: int = 240) -> dict:
    t0 = time.monotonic()
    try:
        r = subprocess.run(argv, env=env, capture_output=True, text=True,
                           timeout=timeout)
        return {"argv": argv, "rc": r.returncode,
                "stdout": (r.stdout or "")[:200_000],
                "stderr": (r.stderr or "")[:200_000],
                "seconds": round(time.monotonic() - t0, 3)}
    except subprocess.TimeoutExpired:
        return {"argv": argv, "rc": "TIMEOUT", "stdout": "", "stderr": "",
                "seconds": round(time.monotonic() - t0, 3)}


def minimal_env() -> dict:
    root = os.environ.get("SystemRoot", r"C:\Windows")
    return {
        "SystemRoot": root, "windir": root,
        "PATH": os.pathsep.join(L.minimal_system_path()),
        "TEMP": os.environ.get("TEMP", r"C:\Windows\Temp"),
        "TMP": os.environ.get("TMP", r"C:\Windows\Temp"),
        "NUMBER_OF_PROCESSORS": os.environ.get("NUMBER_OF_PROCESSORS", ""),
    }


def write_new(path: Path, text: str) -> None:
    with open(path, "x", encoding="utf-8") as f:
        f.write(text)


def archived_snapshot() -> dict[str, str]:
    snap = {}
    if ARCHIVED_EVIDENCE_DIR.is_dir():
        for p in sorted(ARCHIVED_EVIDENCE_DIR.iterdir()):
            if p.is_file():
                snap[p.name] = sha256_file(p)
    return snap


def is_dll_not_found(rc) -> bool:
    return isinstance(rc, int) and (rc & 0xFFFFFFFF) == DLL_NOT_FOUND


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scratch", type=Path, default=None,
                    help="fresh scratch root (default: timestamped under "
                         "D:/ARCMesh/workbench-launch-scratch-20261217/)")
    ap.add_argument("--run-dir", type=Path, default=RUN_DIR,
                    help="published candidate run dir for read-only preview/reopen")
    ap.add_argument("--affinity", type=lambda s: int(s, 0), default=0x3)
    ap.add_argument("--no-pause", action="store_true",
                    help="accepted for .cmd wrapper compatibility; ignored")
    args = ap.parse_args()

    stamp = time.strftime("%Y%m%d-%H%M%S")
    if args.scratch:
        scratch = args.scratch
        scratch.mkdir(parents=True, exist_ok=False)
    else:
        scratch = SCRATCH_ROOT / f"candidate-verify-{stamp}"
        suffix = 0
        while True:
            try:
                scratch.mkdir(parents=True, exist_ok=False)
                break
            except FileExistsError:
                suffix += 1
                if suffix > 100:
                    raise
                scratch = SCRATCH_ROOT / f"candidate-verify-{stamp}-{suffix}"
    evidence = scratch / "evidence"
    evidence.mkdir()

    affinity_ok = set_affinity(args.affinity) if args.affinity else False
    launcher = Path(__file__).resolve().parent / "arcmesh_launch.py"
    wb = L.DEFAULT_WORKBENCH
    cand = L.CANDIDATE_CLI
    run_dir: Path = args.run_dir
    base_env = dict(os.environ)
    steps: list[dict] = []

    def step(name: str, ok: bool, **extra) -> bool:
        rec = {"step": name, "ok": bool(ok), **extra}
        steps.append(rec)
        print(f"[{'PASS' if ok else 'FAIL'}] {name}"
              + (f" -- {extra.get('detail', '')}" if extra.get("detail") else ""))
        return bool(ok)

    archived_before = archived_snapshot()
    report: dict = {
        "harness": "verify_candidate.py",
        "preset": "candidate",
        "scratch": str(scratch),
        "evidence_dir": str(evidence),
        "evidence_mode": "scratch-only fresh dir (exclusive writes); "
                         "repo/archived evidence never written",
        "affinity_mask_requested": hex(args.affinity),
        "affinity_applied_to_harness": affinity_ok,
        "workbench": str(wb), "candidate_cli": str(cand),
        "published_run_dir": str(run_dir),
        "archived_evidence_before": archived_before,
        "started_epoch": int(time.time()),
    }

    def cand_run(*a: str) -> list[str]:
        return [sys.executable, str(launcher), "--clean", "--preset", "candidate", *a]

    # 1 -- pins ---------------------------------------------------------------
    pins: dict[str, dict] = {}
    # No OpenCV beside the immutable candidate: it must come pinned from
    # DEFAULT_OPENCV_BIN (recorded explicitly so this never silently relies
    # on whatever happens to be on the host PATH).
    for label, p in (("workbench", wb), ("candidate_cli", cand),
                     ("pinned_opencv", L.DEFAULT_OPENCV_BIN / L.OPENCV_DLL),
                     ("photos_json", PUBLISHED_OUT / "photos.json"),
                     ("model_glb", run_dir / "model.glb")):
        pins[label] = ({"path": str(p), "sha256": sha256_file(p),
                        "bytes": p.stat().st_size}
                       if p.is_file() else {"path": str(p), "missing": True})
    pins["opencv_beside_candidate"] = (cand.parent / L.OPENCV_DLL).is_file()
    report["pins"] = pins
    step("pinned-hashes",
         pins["workbench"].get("sha256") == L.EXPECTED_SHA256["arcmesh_workbench.exe"]
         and pins["candidate_cli"].get("sha256") == L.CANDIDATE_CLI_SHA256
         and pins["pinned_opencv"].get("sha256") == L.OPENCV_DLL_SHA256
         and pins["opencv_beside_candidate"] is False,
         detail=f"candidate={pins['candidate_cli'].get('sha256', '?')[:12]}... "
                f"wb={pins['workbench'].get('sha256', '?')[:12]}... "
                f"opencv_from_pinned_bin={pins['pinned_opencv'].get('sha256', '?')[:12]}... "
                f"beside_candidate={pins['opencv_beside_candidate']}")

    # 2 -- candidate strict check ----------------------------------------------
    r = run(cand_run("--strict-runtime", "check", "--json"), base_env)
    check_report: dict = {}
    try:
        check_report = json.loads(r["stdout"][r["stdout"].index("{"):])
    except Exception:
        pass
    report["candidate_check"] = {"run": r, "report": check_report}
    step("candidate-strict-check-clean",
         r["rc"] == 0 and check_report.get("preset") == "candidate"
         and check_report.get("ok") is True
         and not (check_report.get("cli_closure") or {}).get("missing")
         and not (check_report.get("workbench_closure") or {}).get("missing"),
         detail=f"oneapi_bin={check_report.get('oneapi_bin')}")

    # 3 -- negatives -------------------------------------------------------------
    neg_bare = run([str(cand), "--help"], minimal_env())
    report["negative_bare_path"] = neg_bare
    step("negative-bare-path-candidate-0xc0000135",
         is_dll_not_found(neg_bare["rc"]), detail=f"rc={neg_bare['rc']}")

    cross_q = run([sys.executable, str(launcher), "--cli", str(cand), "check"], base_env)
    cross_c = run([sys.executable, str(launcher), "--preset", "candidate",
                   "--cli", str(L.DEFAULT_CLI), "check"], base_env)
    report["preset_confusion_refusals"] = {"qualified_with_candidate": cross_q,
                                           "candidate_with_qualified": cross_c}
    step("refusal-candidate-under-qualified-preset",
         cross_q["rc"] == 2 and "--preset candidate" in (cross_q["stderr"] + cross_q["stdout"]),
         detail=f"rc={cross_q['rc']}")
    step("refusal-qualified-under-candidate-preset",
         cross_c["rc"] == 2 and "--preset qualified" in (cross_c["stderr"] + cross_c["stdout"]),
         detail=f"rc={cross_c['rc']}")

    # 4 -- cooperation: probe + candidate CLI version ------------------------------
    probe_file = scratch / "probe.json"
    r = run(cand_run("wb", "--", "--probe-only", "--out", str(probe_file),
                     "--cli", str(cand)), base_env)
    probe: dict = {}
    if probe_file.is_file():
        probe = json.loads(probe_file.read_text())
    report["probe_only"] = {"run": r, "json": probe}
    step("probe-only-workbench-candidate-cooperation",
         r["rc"] == 0 and probe.get("cliUsable") is True and probe.get("photos") is True,
         detail=f"rc={r['rc']} usable={probe.get('cliUsable')} photos={probe.get('photos')} "
                f"exportPolicy={probe.get('exportPolicy')} "
                f"geometryOnly={probe.get('geometryOnly')} device={probe.get('device')}")

    r = run(cand_run("cli", "--", "--version"), base_env)
    report["candidate_version"] = r
    step("candidate-cli-version-clean",
         r["rc"] == 0 and "ARC Mesh" in r["stdout"], detail=f"rc={r['rc']}")

    # 5 -- publication audit (read-only) --------------------------------------------
    pub: dict = {"ok": False, "checks": {}}
    try:
        photos = json.loads((PUBLISHED_OUT / "photos.json").read_text())
        pub["photos_ok"] = photos.get("ok") is True
        pub["device"] = photos.get("device")
        pub["align_used"] = (photos.get("align") or {}).get("used")
        artifacts = photos.get("artifacts") or {}
        for name in ("mesh.ply", "model.glb", "audit.json", "export.json",
                     "extract-debris.json"):
            want = artifacts.get(name) or {}
            on_disk = run_dir / name
            got_sha = sha256_file(on_disk) if on_disk.is_file() else None
            pub["checks"][name] = {
                "exists_flag": want.get("exists"),
                "hash_matches": got_sha is not None and got_sha == want.get("sha256"),
                "bytes_match": on_disk.is_file()
                               and on_disk.stat().st_size == want.get("bytes"),
            }
        export = json.loads((run_dir / "export.json").read_text())
        pub["export_ok"] = export.get("ok") is True
        pub["export_glb_sha_matches"] = (
            export.get("glb_sha256") == (artifacts.get("model.glb") or {}).get("sha256"))
        pub["ok"] = bool(pub["photos_ok"] and pub["device"] == "cpu"
                         and pub["export_ok"] and pub["export_glb_sha_matches"]
                         and all(c["hash_matches"] and c["bytes_match"]
                                 for c in pub["checks"].values())
                         and len(pub["checks"]) == 5)
    except Exception as exc:  # audit failure is a finding, not a crash
        pub["error"] = f"{type(exc).__name__}: {exc}"
    report["publication_audit"] = pub
    step("candidate-publication-audit-readonly", pub["ok"],
         detail=f"photos_ok={pub.get('photos_ok')} device={pub.get('device')} "
                f"views={pub.get('align_used')} export_ok={pub.get('export_ok')}")

    # 6 -- textured preview -----------------------------------------------------------
    glb = run_dir / "model.glb"
    glb_out = scratch / "glb-out"
    r = run(cand_run("wb", "--", "--glb-texture-test", "--glb", str(glb),
                     "--out", str(glb_out)), base_env)
    glb_json: dict = {}
    preview_sha = None
    if (glb_out / "glb-texture-test.json").is_file():
        glb_json = json.loads((glb_out / "glb-texture-test.json").read_text())
    if (glb_out / "glb-preview.png").is_file():
        preview_sha = sha256_file(glb_out / "glb-preview.png")
    report["glb_texture_test"] = {"run": r, "json": glb_json,
                                  "preview_sha256": preview_sha}
    step("candidate-textured-preview-clean",
         r["rc"] == 0 and glb_json.get("loaded") is True
         and glb_json.get("textured_triangles", 0) > 0
         and glb_json.get("distinct_colors", 0) >= 4 and preview_sha is not None,
         detail=f"rc={r['rc']} triangles={glb_json.get('triangles')} "
                f"textured={glb_json.get('textured_triangles')} "
                f"distinct={glb_json.get('distinct_colors')} preview={preview_sha}")

    # 7 -- reopen ----------------------------------------------------------------------
    reopen_file = scratch / "reopen-dump.json"
    r = run(cand_run("wb", "--", "--reopen-dump", "--run", str(run_dir),
                     "--out", str(reopen_file)), base_env)
    reopen: dict = {}
    if reopen_file.is_file():
        reopen = json.loads(reopen_file.read_text())
    report["reopen_dump"] = {"run": r, "json": reopen}
    reopen_ok = (r["rc"] == 0 and reopen.get("manifest_ok") is True
                 and reopen.get("export_known") is True
                 and reopen.get("verified_present") is True
                 and reopen.get("glb_matches_verified") is True
                 and reopen.get("invalidated") is not True)
    step("candidate-reopen-after-clean-launch", reopen_ok,
         detail=f"rc={r['rc']} manifest_ok={reopen.get('manifest_ok')} "
                f"export_known={reopen.get('export_known')} "
                f"verified={reopen.get('verified_present')} "
                f"glb_matches={reopen.get('glb_matches_verified')} "
                f"invalidated={reopen.get('invalidated')} "
                f"reason={reopen.get('invalidated_reason')!r} "
                f"verified_sha={reopen.get('verified_sha256')}")

    # 8 -- GUI dry-run (candidate) -------------------------------------------------------
    r = run(cand_run("gui", "--dry-run"), base_env)
    dry: dict = {}
    try:
        dry = json.loads(r["stdout"][r["stdout"].index("{"):])
    except Exception:
        pass
    report["gui_dry_run"] = {"run": r, "plan": dry}
    step("gui-dry-run-candidate-wiring",
         r["rc"] == 0 and dry.get("preset") == "candidate"
         and str(cand) in dry.get("argv", []),
         detail=f"argv={dry.get('argv')}")

    # 9 -- archived evidence untouched -----------------------------------------------------
    archived_after = archived_snapshot()
    report["archived_evidence_after"] = archived_after
    step("archived-evidence-unchanged", archived_after == archived_before,
         detail=f"{len(archived_after)} files hashed before/after")

    # -- verdict + scratch-only evidence ---------------------------------------------------
    report["steps"] = steps
    all_ok = all(s["ok"] for s in steps)
    report["verdict"] = "PASS" if all_ok else "FAIL"
    if not reopen_ok:
        report["blockers"] = [
            "reopen-dump did not verify the candidate publication "
            "(see reopen_dump step/detail); preview/probe results stand, "
            "but reopen cooperation is NOT proven."]
    report["finished_epoch"] = int(time.time())
    text = json.dumps(report, indent=2)
    write_new(scratch / "verify-report.json", text)
    write_new(evidence / "verify-report.json", text)
    for src_name, key in (("probe.json", "probe-only.json"),
                          ("reopen-dump.json", "reopen-dump.json")):
        src = scratch / src_name
        if src.is_file():
            with open(src, "rb") as fin, open(evidence / key, "xb") as fout:
                import shutil
                shutil.copyfileobj(fin, fout)
    if (glb_out / "glb-texture-test.json").is_file():
        with open(glb_out / "glb-texture-test.json", "rb") as fin, \
                open(evidence / "glb-texture-test.json", "xb") as fout:
            import shutil
            shutil.copyfileobj(fin, fout)
    if (glb_out / "glb-preview.png").is_file():
        with open(glb_out / "glb-preview.png", "rb") as fin, \
                open(evidence / "glb-preview.png", "xb") as fout:
            import shutil
            shutil.copyfileobj(fin, fout)
    if check_report:
        write_new(evidence / "dependency-check.json", json.dumps(check_report, indent=2))

    print(f"\nverdict: {report['verdict']}  ({sum(s['ok'] for s in steps)}/{len(steps)} steps)")
    print(f"scratch : {scratch}")
    print(f"evidence: {evidence / 'verify-report.json'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
