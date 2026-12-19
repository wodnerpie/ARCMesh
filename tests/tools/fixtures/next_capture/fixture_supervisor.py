#!/usr/bin/env python3
"""Inert supervisor fixture for the next-capture rehearsal.

It writes the same ``arcmesh-supervisor-launch-v1`` receipt fields the real
validated supervisor writes, but performs no monitor, GPU or reconstruction
work.  Workload output is a deterministic text COLMAP model and a sphere mesh.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fixture_common as common  # noqa: E402


def _option(values: list[str], name: str) -> str:
    found = [values[index + 1] for index, item in enumerate(values[:-1]) if item == name]
    if len(found) != 1:
        raise SystemExit(f"fixture supervisor needs exactly one {name}: {found}")
    return found[0]


def _frames(images: Path) -> list[str]:
    frames_path = images.parent / "frames.json"
    return list(json.loads(frames_path.read_text(encoding="utf-8")))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True)
    parser.add_argument("--monitor-script", required=True)
    parser.add_argument("--build-dir", required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--workload", required=True)
    parser.add_argument("--workload-args", required=True)
    parser.add_argument("--timeout-seconds", required=True)
    parser.add_argument("--lease-name", required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    args = parser.parse_args(argv)
    tokens = shlex.split(args.workload_args, posix=True)
    fault = "none"
    if "--rehearsal-fault" in tokens:
        fault = _option(tokens, "--rehearsal-fault")
    params_path = Path(_option(tokens, "--rehearsal-params"))
    params = common.load_params(params_path)
    images = Path(_option(tokens, "--images"))
    frames = _frames(images)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.log.write_text("$ inert rehearsal supervisor\n", encoding="utf-8")

    summary = args.run_root / "inert-summary"
    summary.mkdir(parents=True, exist_ok=True)
    common.write_json(summary / "summary.json", {"inert": True,
                                                  "workload": args.workload})
    details: dict[str, Any] = {}
    if args.workload.casefold() == "align":
        common.mark("native_align", params)
        output = Path(_option(tokens, "--output"))
        if output.exists():
            raise SystemExit(f"native align output already exists: {output}")
        count = len(frames) - 1 if fault == "native_camera_23" else len(frames)
        common.write_model(output, count, params)
        (output / "points3D.txt").write_text("# empty\n", encoding="utf-8")
        common.write_json(summary / "workload.log", {
            "schema_version": 1,
            "images_found": len(frames),
            "images_used": len(frames),
            "images_registered": count,
            "camera_qualification": {"enabled": True, "pass": True,
                                     "abstain": False, "decision": "pass"},
        })
        details = {"output": str(output), "images_registered": count}
    elif args.workload.casefold() == "reconstruct":
        common.mark("native_dense", params)
        run = Path(_option(tokens, "--run"))
        if run.exists() and any(run.iterdir()):
            raise SystemExit(f"native dense output not fresh: {run}")
        run.mkdir(parents=True, exist_ok=True)
        common.write_mesh(run / "mesh.ply", params)
        vertices, triangles = common.mesh_counts(run / "mesh.ply", params)
        mesh_sha = common.sha256_file(run / "mesh.ply")
        common.write_json(run / "audit.json", {
            "vertices": vertices, "triangles": triangles})
        model = _option(tokens, "--model")
        views = [{"id": index + 1,
                  "sha256": common.sha256_file(images / name)}
                 for index, name in enumerate(frames)]
        common.write_json(run / "baseline.json", {
            "kind": "arcmesh_geometry_baseline",
            "schema_version": 1,
            "configuration": {
                "model": model,
                "images": str(images),
                "views": list(range(1, len(frames) + 1)),
            },
            "comparability": {"model_digest": "inert", "views": views},
            "mesh": {"artifact": "mesh.ply", "sha256": mesh_sha,
                     "bytes": (run / "mesh.ply").stat().st_size,
                     "vertices": vertices, "triangles": triangles},
            "audit": {"vertices": vertices, "triangles": triangles},
        })
        common.write_json(run / "manifest.json", {
            "run": {"ok": True},
            "configuration": {"geometry_only": True},
            "stages": [
                {"name": "extract", "status": "succeeded",
                 "artifacts": [{"path": "mesh.ply"}]},
                {"name": "audit", "status": "succeeded",
                 "artifacts": [{"path": "audit.json"}]},
            ],
        })
        details = {"run": str(run), "vertices": vertices, "triangles": triangles}
    else:
        raise SystemExit(f"unsupported rehearsal workload {args.workload!r}")

    owned_zero = fault not in ("supervisor_owned_nonzero", "supervisor_refused")
    decision = "refuse" if fault == "supervisor_refused" else "pass"
    failure_code = "fixture_refused" if decision == "refuse" else ""
    failure_reason = "fixture supervisor refusal" if decision == "refuse" else ""
    lanes = []
    for phase in ("idle", "load", "recovery"):
        for lane in ("ui", "graphics"):
            lanes.append({"phase": phase, "lane": lane, "samples": 1,
                          "timeouts": 0, "errors": 0,
                          "sufficient_coverage": True})
    launch_args = [
        "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
        "-File", str(args.monitor_script), "-BuildDir", str(args.build_dir),
        "-RunRoot", str(args.run_root), "-Workload", args.workload,
        f"-{args.workload}Args", args.workload_args,
        "-WorkerTimeoutSeconds", str(args.timeout_seconds),
    ]
    receipt = {
        "schema": "arcmesh-supervisor-launch-v1",
        "decision": decision,
        "failure_code": failure_code,
        "failure_reason": failure_reason,
        "started_utc": "2026-12-10T00:00:00+00:00",
        "elapsed_seconds": 1.0,
        "lease": {"name": args.lease_name, "acquired": True,
                  "recovered_abandoned": False, "released": True,
                  "released_after_owned_zero": True, "error": ""},
        "job": {"created": True, "assigned_before_resume": True,
                "is_process_in_job_before_resume": True, "resume_thread_ok": True,
                "active_processes_peak": 1, "total_processes": 1,
                "active_processes_after": 0 if owned_zero else 1,
                "owned_zero": owned_zero, "pid_query_ok": True,
                "observed_pids": [os.getpid()]},
        "launch": {"executable": "inert", "args": launch_args,
                   "command_line": "inert rehearsal", "pid": os.getpid(),
                   "exit_code": 0, "timed_out": False, "started": True},
        "monitor": {"present": True, "parsed": True, "ok": True,
                    "summary": str(summary / "summary.json"), "worker_exit": "0",
                    "worker_timed_out": "false", "sampler_exit": "0",
                    "sampler_timed_out": "false",
                    "phases": ["idle", "load", "recovery"], "lanes": lanes,
                    "reasons": []},
        "fixture": {"first_action_present": False, "first_action_in_job": False,
                    "nested_first_action_present": False, "nested_in_job": False,
                    "full_evidence_present": False, "args_roundtrip": False,
                    "reasons": []},
        "test_seam": False,
        "benchmark": {"real_execution_enabled": False},
        "details": details,
    }
    common.write_json(args.receipt, receipt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
