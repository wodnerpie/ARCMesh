#!/usr/bin/env python3
"""Headless, reproducible verification of the workbench/CLI launch workflow.

Runs, in order, from a *clean* (pinned-dirs + stock Windows only) child
environment, on at most two logical CPUs (this harness pins its own
affinity mask to 0x3; children inherit it, and the workbench GLB test also
sets mask 3 internally):

  1. pin hashes of both qualified exes + the published model GLB
  2. dependency closure of both exes (PE imports resolved in launcher dirs)
  3. NEGATIVE controls: both exes launched directly with a bare system PATH
     must fail with 0xC0000135 (the original desktop failure)
  4. NEGATIVE launcher refusals: empty runtime dir, wrong-binary hash, and
     missing CLI must each refuse with actionable diagnostics (exit 2),
     never a bare loader crash
  5. POSITIVE runs through the launcher (--clean):
       check --strict-runtime
       workbench --glb-texture-test on the published model GLB
         (preview PNG must be byte-identical to the published evidence)
       workbench --probe-only against the qualified CLI
         (cliUsable + photos capability must be true)
       cli --help / --version (exit 0), reconstruct / photos bare
         (exit 1 usage -- the exact shape the workbench probe keys on)
  6. GUI dry-run (constructs argv+env, spawns nothing -- this harness never
     opens a desktop window)

No GPU work, no reconstruction matrices, no interactive desktop, no
installs/downloads/deletes. The qualified photos pipeline itself is NOT
executed (that would be a compute run, out of scope here); loader-level
and probe-level interoperability is what is proven. See README.

Outputs: FRESH SCRATCH ONLY by default -- under
D:/ARCMesh/workbench-launch-scratch-20261217/verify-<timestamp>/ (report
and evidence/ copies live there). The archived repo evidence in
Docs/07_validation/workbench-launch/evidence/ is never written by
default, and repeat runs cannot overwrite it: an explicit
--evidence-dir is refused up front if it is the archived dir or already
contains any evidence filename, and every evidence write uses exclusive
create ('x'). To archive a run by hand, copy from scratch afterwards.
Exit 0 iff every required step passes.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arcmesh_launch as L  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GLB = REPO_ROOT / "Docs/07_validation/workbench-photos/evidence/model-real-success.glb"
DEFAULT_EVIDENCE_PREVIEW = (
    REPO_ROOT / "Docs/07_validation/workbench-photos/evidence/glb-preview-real.png"
)
# Archived evidence from the first qualified verification. READ-ONLY for
# this harness: never a default output target, and refused as an explicit
# --evidence-dir (see main). Repeat runs write fresh scratch instead.
ARCHIVED_EVIDENCE_DIR = REPO_ROOT / "Docs/07_validation/workbench-launch/evidence"
EVIDENCE_FILES = ("verify-report.json", "dependency-check.json", "probe-only.json",
                  "glb-texture-test.json", "glb-preview.png")
SCRATCH_ROOT = Path(r"D:/ARCMesh/workbench-launch-scratch-20261217")


def write_new_text(path: Path, text: str) -> None:
    """Exclusive-create write: refuses to overwrite any existing file."""
    with open(path, "x", encoding="utf-8") as f:
        f.write(text)


def copy_new(src: Path, dst: Path) -> None:
    """Exclusive-create copy: refuses to overwrite any existing file."""
    with open(src, "rb") as fin, open(dst, "xb") as fout:
        shutil.copyfileobj(fin, fout)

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
        out, err = r.stdout or "", r.stderr or ""
        return {"argv": argv, "rc": r.returncode,
                "stdout": out[:200_000], "stderr": err[:200_000],
                "stdout_tail": out[-800:], "stderr_tail": err[-800:],
                "seconds": round(time.monotonic() - t0, 3)}
    except subprocess.TimeoutExpired:
        return {"argv": argv, "rc": "TIMEOUT", "stdout": "", "stderr": "",
                "stdout_tail": "", "stderr_tail": "",
                "seconds": round(time.monotonic() - t0, 3)}


def minimal_env() -> dict:
    """Stock Windows only -- deliberately NO Intel dir (the broken desktop)."""
    root = os.environ.get("SystemRoot", r"C:\Windows")
    env = {
        "SystemRoot": root,
        "windir": root,
        "PATH": os.pathsep.join(L.minimal_system_path()),
        "TEMP": os.environ.get("TEMP", r"C:\Windows\Temp"),
        "TMP": os.environ.get("TMP", r"C:\Windows\Temp"),
        "NUMBER_OF_PROCESSORS": os.environ.get("NUMBER_OF_PROCESSORS", ""),
    }
    return env


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--glb", type=Path, default=DEFAULT_GLB)
    ap.add_argument("--evidence-preview", type=Path, default=DEFAULT_EVIDENCE_PREVIEW)
    ap.add_argument("--evidence-dir", type=Path, default=None,
                    help="evidence output dir (default: <scratch>/evidence). "
                         "Explicit dirs must be fresh: refused if it is the "
                         "archived repo evidence dir or already contains any "
                         "evidence filename, so repeats can never overwrite it.")
    ap.add_argument("--scratch", type=Path, default=None,
                    help="fresh scratch root (default: timestamped under "
                         "D:/ARCMesh/workbench-launch-scratch-20261217/)")
    ap.add_argument("--affinity", type=lambda s: int(s, 0), default=0x3,
                    help="affinity mask for this harness/children (default 0x3 = 2 CPUs)")
    ap.add_argument("--no-pause", action="store_true",
                    help="accepted for the VerifyLaunch.cmd wrapper; ignored here")
    args = ap.parse_args()

    stamp = time.strftime("%Y%m%d-%H%M%S")
    if args.scratch:
        scratch = args.scratch
        scratch.mkdir(parents=True, exist_ok=False)
    else:
        # Collision-proof fresh dir (a refused prior run may have left its
        # same-second scratch dir behind; never reuse, never crash).
        scratch = SCRATCH_ROOT / f"verify-{stamp}"
        suffix = 0
        while True:
            try:
                scratch.mkdir(parents=True, exist_ok=False)
                break
            except FileExistsError:
                suffix += 1
                if suffix > 100:
                    raise
                scratch = SCRATCH_ROOT / f"verify-{stamp}-{suffix}"
    if args.evidence_dir is None:
        evidence = scratch / "evidence"
        evidence_mode = "scratch-default (archived repo evidence untouched)"
    else:
        evidence = args.evidence_dir
        evidence_mode = "explicit --evidence-dir"
        try:
            is_archived = evidence.resolve() == ARCHIVED_EVIDENCE_DIR.resolve()
        except OSError:
            is_archived = False
        clashes = [n for n in EVIDENCE_FILES if (evidence / n).exists()]
        if is_archived or clashes:
            reasons = []
            if is_archived:
                reasons.append("it is the archived repo evidence dir (read-only)")
            if clashes:
                reasons.append("already contains: " + ", ".join(clashes))
            print(f"verify_launch: refusing --evidence-dir {evidence}: "
                  f"{'; '.join(reasons)}. "
                  f"Repeat verification writes fresh scratch by default; "
                  f"choose a new empty dir to archive into.", file=sys.stderr)
            return 2
    evidence.mkdir(parents=True, exist_ok=True)

    affinity_ok = set_affinity(args.affinity) if args.affinity else False
    launcher = Path(__file__).resolve().parent / "arcmesh_launch.py"
    wb, cli = L.DEFAULT_WORKBENCH, L.DEFAULT_CLI
    steps: list[dict] = []

    def step(name: str, ok: bool, **extra) -> bool:
        rec = {"step": name, "ok": bool(ok), **extra}
        steps.append(rec)
        print(f"[{'PASS' if ok else 'FAIL'}] {name}"
              + (f" -- {extra.get('detail', '')}" if extra.get("detail") else ""))
        return bool(ok)

    report: dict = {
        "harness": "verify_launch.py",
        "scratch": str(scratch),
        "evidence_dir": str(evidence),
        "evidence_mode": evidence_mode,
        "affinity_mask_requested": hex(args.affinity),
        "affinity_applied_to_harness": affinity_ok,
        "workbench": str(wb), "cli": str(cli), "glb": str(args.glb),
        "started_epoch": int(time.time()),
    }

    # 1 -- pins -------------------------------------------------------------
    pins_ok = True
    pin_info = {}
    for label, p in (("workbench", wb), ("cli", cli), ("glb", args.glb),
                     ("evidence_preview", args.evidence_preview)):
        if p.is_file():
            pin_info[label] = {"path": str(p), "sha256": sha256_file(p),
                               "bytes": p.stat().st_size}
        else:
            pins_ok = False
            pin_info[label] = {"path": str(p), "missing": True}
    pins_ok &= pin_info["workbench"].get("sha256") == L.EXPECTED_SHA256["arcmesh_workbench.exe"]
    pins_ok &= pin_info["cli"].get("sha256") == L.EXPECTED_SHA256["arcmesh.exe"]
    report["pins"] = pin_info
    step("pinned-artifact-hashes", pins_ok,
         detail=f"wb={pin_info['workbench'].get('sha256', '?')[:12]}... "
                f"cli={pin_info['cli'].get('sha256', '?')[:12]}...")

    # 2 -- closure + strict check data --------------------------------------
    clean_base = dict(os.environ)  # launcher subprocesses get --clean anyway
    r = run([sys.executable, str(launcher), "--clean", "--strict-runtime",
             "check", "--json"], clean_base)
    check_report = {}
    try:
        check_report = json.loads(r["stdout"][r["stdout"].index("{"):])
    except Exception:
        pass
    report["launcher_check"] = {"run": r, "report": check_report}
    closure_ok = bool(check_report) and check_report.get("ok") is True
    for label in ("workbench", "cli"):
        closure_ok &= not (check_report.get(f"{label}_closure") or {}).get("missing")
    step("dependency-closure-clean", closure_ok,
         detail=f"oneapi_bin={check_report.get('oneapi_bin')}")

    # 3 -- negative controls: bare desktop PATH ------------------------------
    bare = minimal_env()
    neg: dict[str, dict] = {}
    neg_out = scratch / "neg-wb-out"
    neg["workbench"] = run([str(wb), "--glb-texture-test", "--glb", str(args.glb),
                            "--out", str(neg_out)], bare)
    neg["cli"] = run([str(cli), "--help"], bare)
    report["negative_bare_path"] = neg
    def is_dll_not_found(rc) -> bool:
        return rc in (DLL_NOT_FOUND, -1073741515) or (
            isinstance(rc, int) and (rc & 0xFFFFFFFF) == DLL_NOT_FOUND)
    step("negative-bare-path-workbench-0xc0000135",
         is_dll_not_found(neg["workbench"]["rc"]),
         detail=f"rc={neg['workbench']['rc']}")
    step("negative-bare-path-cli-0xc0000135",
         is_dll_not_found(neg["cli"]["rc"]), detail=f"rc={neg['cli']['rc']}")

    # 4 -- negative launcher refusals ----------------------------------------
    refusals: dict[str, dict] = {}
    empty_dir = scratch / "empty-runtime"
    empty_dir.mkdir(exist_ok=True)
    refusals["empty_runtime_dir"] = run(
        [sys.executable, str(launcher), "--oneapi-bin", str(empty_dir), "check"],
        clean_base)
    refusals["wrong_binary_for_workbench"] = run(
        [sys.executable, str(launcher), "--workbench", str(cli), "check"],
        clean_base)
    refusals["missing_cli"] = run(
        [sys.executable, str(launcher), "--cli",
         str(scratch / "no-such-arcmesh.exe"), "check"], clean_base)
    report["negative_launcher_refusals"] = refusals

    def refused(r: dict, needle: str) -> bool:
        return r["rc"] == 2 and needle in (r["stderr"] + r["stdout"])

    step("refusal-empty-runtime-dir-diagnosed",
         refused(refusals["empty_runtime_dir"], "ARCMESH_ONEAPI_BIN"),
         detail=f"rc={refusals['empty_runtime_dir']['rc']}")
    step("refusal-wrong-binary-hash-diagnosed",
         refused(refusals["wrong_binary_for_workbench"], "SHA-256 mismatch"),
         detail=f"rc={refusals['wrong_binary_for_workbench']['rc']}")
    step("refusal-missing-cli-diagnosed",
         refused(refusals["missing_cli"], "not found"),
         detail=f"rc={refusals['missing_cli']['rc']}")

    # 5a -- GLB texture test through launcher (clean) -------------------------
    glb_out = scratch / "glb-out"
    r = run([sys.executable, str(launcher), "--clean", "wb", "--",
             "--glb-texture-test", "--glb", str(args.glb), "--out", str(glb_out)],
            clean_base)
    glb_json = {}
    preview_sha = None
    prev = glb_out / "glb-preview.png"
    if (glb_out / "glb-texture-test.json").is_file():
        glb_json = json.loads((glb_out / "glb-texture-test.json").read_text())
    if prev.is_file():
        preview_sha = sha256_file(prev)
    report["glb_texture_test"] = {"run": r, "json": glb_json, "preview_sha256": preview_sha}
    step("glb-texture-test-clean-launcher",
         r["rc"] == 0 and glb_json.get("loaded") is True
         and glb_json.get("textured_triangles", 0) > 0,
         detail=f"rc={r['rc']} triangles={glb_json.get('triangles')} "
                f"textured={glb_json.get('textured_triangles')}")
    expected_preview = pin_info.get("evidence_preview", {}).get("sha256")
    step("glb-preview-byte-identical-to-published-evidence",
         preview_sha is not None and preview_sha == expected_preview,
         detail=f"preview={preview_sha} expected={expected_preview}")

    # 5b -- probe-only against qualified CLI ----------------------------------
    probe_file = scratch / "probe.json"
    r = run([sys.executable, str(launcher), "--clean", "wb", "--",
             "--probe-only", "--out", str(probe_file), "--cli", str(cli)],
            clean_base)
    probe = {}
    if probe_file.is_file():
        probe = json.loads(probe_file.read_text())
    report["probe_only"] = {"run": r, "json": probe}
    step("probe-only-qualified-cli",
         r["rc"] == 0 and probe.get("cliUsable") is True and probe.get("photos") is True,
         detail=f"rc={r['rc']} usable={probe.get('cliUsable')} photos={probe.get('photos')} "
                f"exportPolicy={probe.get('exportPolicy')} "
                f"geometryOnly={probe.get('geometryOnly')} device={probe.get('device')}")

    # 5c -- CLI usage forms -----------------------------------------------------
    cli_runs: dict[str, dict] = {}
    for name, cargs in (("help", ["--help"]), ("version", ["--version"]),
                        ("reconstruct_bare", ["reconstruct"]),
                        ("photos_bare", ["photos"])):
        cli_runs[name] = run([sys.executable, str(launcher), "--clean", "cli", "--",
                              *cargs], clean_base)
    report["cli_usage_forms"] = cli_runs
    step("cli-help-clean", cli_runs["help"]["rc"] == 0
         and "Usage: arcmesh" in cli_runs["help"]["stdout"],
         detail=f"rc={cli_runs['help']['rc']}")
    step("cli-version-clean", cli_runs["version"]["rc"] == 0
         and "ARC Mesh" in cli_runs["version"]["stdout"],
         detail=f"rc={cli_runs['version']['rc']}")
    step("cli-reconstruct-bare-usage-exit1",
         cli_runs["reconstruct_bare"]["rc"] == 1
         and "--model" in (cli_runs["reconstruct_bare"]["stderr"]
                           + cli_runs["reconstruct_bare"]["stdout"]),
         detail=f"rc={cli_runs['reconstruct_bare']['rc']}")
    step("cli-photos-bare-usage-exit1",
         cli_runs["photos_bare"]["rc"] == 1
         and "--images" in (cli_runs["photos_bare"]["stderr"]
                            + cli_runs["photos_bare"]["stdout"]),
         detail=f"rc={cli_runs['photos_bare']['rc']}")

    # 6 -- GUI dry-run ------------------------------------------------------------
    r = run([sys.executable, str(launcher), "--clean", "gui", "--dry-run"], clean_base)
    dry: dict = {}
    try:
        dry = json.loads(r["stdout"][r["stdout"].index("{"):])
    except Exception:
        pass
    report["gui_dry_run"] = {"run": r, "plan": dry}
    step("gui-dry-run-wires-qualified-cli",
         r["rc"] == 0 and str(cli) in dry.get("argv", [])
         and any(str(L.ONEAPI_CANDIDATES[0]) == d for d in dry.get("path_dirs_prepended", [])),
         detail=f"argv={dry.get('argv')}")

    # -- verdict + evidence copies ----------------------------------------------
    report["steps"] = steps
    all_ok = all(s["ok"] for s in steps)
    report["verdict"] = "PASS" if all_ok else "FAIL"
    report["finished_epoch"] = int(time.time())
    report_text = json.dumps(report, indent=2)
    write_new_text(scratch / "verify-report.json", report_text)
    write_new_text(evidence / "verify-report.json", report_text)
    for src_name, dst_name in (("probe.json", "probe-only.json"),
                               ("glb-out/glb-texture-test.json", "glb-texture-test.json"),
                               ("glb-out/glb-preview.png", "glb-preview.png")):
        src = scratch / src_name
        if src.is_file():
            copy_new(src, evidence / dst_name)
    if check_report:
        write_new_text(evidence / "dependency-check.json",
                       json.dumps(check_report, indent=2))

    print(f"\nverdict: {report['verdict']}  ({sum(s['ok'] for s in steps)}/{len(steps)} steps)")
    print(f"scratch : {scratch}")
    print(f"evidence: {evidence / 'verify-report.json'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
