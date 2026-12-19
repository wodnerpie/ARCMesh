#!/usr/bin/env python3
"""Workbench photos-journey acceptance runner (Windows, CPU only).

Orchestrates the headless workbench test modes against a freshly built
arcmesh_workbench.exe and a real arcmesh.exe:

  1. --probe-only           capability probe must report photos:true
  2. --photos-test          stub-CLI matrix (12 checks): published build,
                            reopen, every refusal shape, cancel/duplicate
  3. --photos-real-test     real CLI on a tiny fresh synthetic set; the named
                            refusal must be understood exactly as recorded
  4. --reopen-dump          second-process reopen of the stub-published run
  5. reused --out guard     the stub matrix root must refuse a second run
  6. --render-test          viewport renders the stub-published mesh/cameras
  7. --glb-texture-test     fresh process renders the stub GLB's embedded
                            texture from the GLB bytes alone
  8+. with --real-success-images <fresh synth photos>: real-CLI success
      through the handler, standalone GLB texture proof, reopen-dump
      (long; ~30 min at two logical CPUs for 36x320px views)

Usage (from the repo root, inside the pinned oneAPI/VS environment):

    .tools\\run.cmd python tests\\workbench\\run_photos_tests.py ^
        --workbench D:\\ARCMesh\\workbench-photos-<date>\\build\\arcmesh_workbench.exe ^
        --cli <arcmesh.exe that accepts `photos`> [--root <fresh D: dir>]

The script never uses historical captures: every input is generated fresh by
the test modes themselves. Exit code 0 only when every step passes.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def run_cmd(argv, via_run_cmd, timeout_s=1800):
    if via_run_cmd:
        repo = Path(__file__).resolve().parents[2]
        wrapped = [str(repo / ".tools" / "run.cmd")] + [str(a) for a in argv]
    else:
        wrapped = [str(a) for a in argv]
    started = time.time()
    proc = subprocess.run(wrapped, capture_output=True, text=True, timeout=timeout_s)
    log = proc.stdout + proc.stderr
    # .tools/run.cmd ends with `echo RUN_EXIT_%errorlevel%`, so the batch
    # process itself exits 0 even when the child failed; the marker printed
    # into the log carries the child's real exit code.
    rc = proc.returncode
    if via_run_cmd:
        for line in reversed(log.splitlines()):
            if line.strip().startswith("RUN_EXIT_"):
                try:
                    rc = int(line.strip().rsplit("_", 1)[1])
                except ValueError:
                    pass
                break
    return rc, log, time.time() - started


def load_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbench", required=True, help="arcmesh_workbench.exe (fresh build)")
    parser.add_argument("--cli", required=True, help="arcmesh.exe accepting the photos command")
    parser.add_argument("--root", default="", help="fresh evidence root (default: timestamped D: dir)")
    parser.add_argument("--real-success-images", default="",
                        help="optional: fresh synthetic photos dir (e.g. synth-capture images) "
                             "for the long real-CLI success + texture + reopen steps")
    parser.add_argument("--no-run-cmd", action="store_true",
                        help="do not wrap commands in .tools/run.cmd (env already prepared)")
    args = parser.parse_args()

    workbench = Path(args.workbench)
    cli = Path(args.cli)
    if not workbench.is_file():
        print(f"FAIL workbench not found: {workbench}")
        return 1
    if not cli.is_file():
        print(f"FAIL cli not found: {cli}")
        return 1
    root = Path(args.root) if args.root else Path(
        "D:/ARCMesh/workbench-photos-tests/" + time.strftime("%Y%m%d-%H%M%S"))
    if root.exists() and any(root.iterdir()):
        print(f"FAIL root exists and is not empty: {root}")
        return 1
    root.mkdir(parents=True, exist_ok=True)
    via = not args.no_run_cmd and sys.platform == "win32"

    results = []

    def record(name, ok, detail):
        results.append((name, ok, detail))
        print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}")

    # 1. Capability probe against the real CLI.
    probe_out = root / "probe.json"
    rc, log, secs = run_cmd(
        [workbench, "--probe-only", "--cli", cli, "--out", probe_out], via)
    probe = load_json(probe_out) if probe_out.is_file() else {}
    record("probe-only-real-cli",
           rc == 0 and probe.get("cliUsable") is True and probe.get("photos") is True,
           f"rc={rc} usable={probe.get('cliUsable')} photos={probe.get('photos')} ({secs:.1f}s)")

    # 2. Stub-CLI matrix through the ordinary handlers.
    stub_root = root / "stub"
    rc, log, secs = run_cmd([workbench, "--photos-test", "--out", stub_root], via)
    stub_receipt = stub_root / "photos-test.json"
    stub = load_json(stub_receipt) if stub_receipt.is_file() else {}
    record("photos-test-stub-matrix",
           rc == 0 and stub.get("passed") == stub.get("total") and stub.get("total", 0) >= 12,
           f"rc={rc} passed={stub.get('passed')}/{stub.get('total')} ({secs:.1f}s)")

    # 3. Real CLI refusal on a tiny fresh synthetic set.
    real_root = root / "real"
    rc, log, secs = run_cmd(
        [workbench, "--photos-real-test", "--out", real_root, "--cli", cli], via)
    real_receipt = real_root / "photos-real-test.json"
    real = load_json(real_receipt) if real_receipt.is_file() else {}
    record("photos-real-test-refusal",
           rc == 0 and real.get("passed") == real.get("total") and real.get("total", 0) >= 2,
           f"rc={rc} passed={real.get('passed')}/{real.get('total')} ({secs:.1f}s)")

    # 4. Second-process reopen of the stub-published run.
    success_run = stub_root / "attempts" / "success-output" / "run"
    reopen_out = root / "reopen-dump.json"
    rc, log, secs = run_cmd(
        [workbench, "--reopen-dump", "--run", success_run, "--out", reopen_out], via)
    reopen = load_json(reopen_out) if reopen_out.is_file() else {}
    record("reopen-dump-second-process",
           rc == 0 and reopen.get("verified_present") is True
           and reopen.get("verified_policy") == "preserve",
           f"rc={rc} verified={reopen.get('verified_present')} "
           f"policy={reopen.get('verified_policy')} sha={(reopen.get('verified_sha256') or '')[:12]}")

    # 5. Reused --out must be refused before any write.
    rc, log, secs = run_cmd([workbench, "--photos-test", "--out", stub_root], via)
    record("reused-out-refused", rc == 1 and "refusing to reuse" in log,
           f"rc={rc}")

    # 6. Viewport render of the stub-published mesh + cameras.
    render_root = root / "render"
    rc, log, secs = run_cmd(
        [workbench, "--render-test", "--out", render_root,
         "--mesh", success_run / "mesh.ply",
         "--model", stub_root / "attempts" / "success-output" / "model"], via)
    render_receipts = sorted(render_root.glob("*.json")) if render_root.is_dir() else []
    render = load_json(render_receipts[0]) if render_receipts else {}
    record("render-test-published-mesh",
           rc == 0 and render.get("pass") is True and render.get("mesh_ok") is True,
           f"rc={rc} pass={render.get('pass')} tris={render.get('source_triangles')}")

    # 7. Standalone GLB texture proof on the stub-published GLB (fresh process,
    #    GLB bytes only): embedded texture must drive the preview pixels.
    glb_stub_root = root / "glb-stub"
    rc, log, secs = run_cmd(
        [workbench, "--glb-texture-test", "--glb", success_run / "model.glb",
         "--out", glb_stub_root], via)
    glb_stub_out = glb_stub_root / "glb-texture-test.json"
    glb_stub = load_json(glb_stub_out) if glb_stub_out.is_file() else {}
    record("glb-texture-test-stub",
           rc == 0 and glb_stub.get("loaded") is True
           and glb_stub.get("textured_pixels", 0) > 0
           and glb_stub.get("distinct_colors", 0) >= 4
           and (glb_stub_root / "glb-preview.png").is_file(),
           f"rc={rc} texturedPx={glb_stub.get('textured_pixels')} "
           f"distinct={glb_stub.get('distinct_colors')} tex="
           f"{glb_stub.get('texture_width')}x{glb_stub.get('texture_height')}")

    # 8-10. Optional long real-CLI success (fresh synthetic photos supplied by
    # the caller, e.g. `arcmesh synth-capture --views 36 --texture hash`).
    if args.real_success_images:
        success_root = root / "real-success"
        rc, log, secs = run_cmd(
            [workbench, "--photos-real-test", "--expect-success",
             "--images", args.real_success_images,
             "--out", success_root, "--cli", cli], via, timeout_s=10800)
        receipt = success_root / "photos-real-test.json"
        real_success = load_json(receipt) if receipt.is_file() else {}
        record("photos-real-test-success",
               rc == 0 and real_success.get("passed") == real_success.get("total")
               and real_success.get("total", 0) >= 3,
               f"rc={rc} passed={real_success.get('passed')}/{real_success.get('total')} "
               f"({secs:.1f}s)")
        real_glb = (success_root / "attempts" / "real-success-output" / "run"
                    / "model.glb")
        glb_real_root = root / "glb-real"
        rc, log, secs = run_cmd(
            [workbench, "--glb-texture-test", "--glb", real_glb,
             "--out", glb_real_root], via)
        glb_real_out = glb_real_root / "glb-texture-test.json"
        glb_real = load_json(glb_real_out) if glb_real_out.is_file() else {}
        record("glb-texture-test-real",
               rc == 0 and glb_real.get("textured_pixels", 0) > 10000
               and glb_real.get("distinct_colors", 0) >= 64,
               f"rc={rc} tris={glb_real.get('triangles')} "
               f"texturedPx={glb_real.get('textured_pixels')} "
               f"distinct={glb_real.get('distinct_colors')} tex="
               f"{glb_real.get('texture_width')}x{glb_real.get('texture_height')} "
               f"sha={(glb_real.get('sha256') or '')[:12]}")
        reopen_real_out = root / "reopen-dump-real.json"
        rc, log, secs = run_cmd(
            [workbench, "--reopen-dump", "--run", real_glb.parent,
             "--out", reopen_real_out], via)
        reopen_real = load_json(reopen_real_out) if reopen_real_out.is_file() else {}
        record("reopen-dump-real-success",
               rc == 0 and reopen_real.get("verified_present") is True
               and reopen_real.get("verified_sha256") == glb_real.get("sha256"),
               f"rc={rc} sha={(reopen_real.get('verified_sha256') or '')[:12]}")

    failed = [name for name, ok, _ in results if not ok]
    print(f"\n{len(results) - len(failed)}/{len(results)} steps passed; evidence root: {root}")
    if failed:
        print("FAILED steps: " + ", ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
