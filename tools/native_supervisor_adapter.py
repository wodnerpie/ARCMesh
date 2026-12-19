#!/usr/bin/env python3
"""Inert adapter from the verified Windows supervisor fixture to a benchmark arm.

This tool exists only for the benchmark dress rehearsal.  It launches the real
``arcmesh_supervisor_launch.exe`` in ``fixture`` mode (a harmless CPU fixture,
never a GPU workload), validates the real ``arcmesh-supervisor-launch-v1``
receipt, and publishes a supplied inert model / mesh into the arm's align or
dense output directory.  It has no monitor or real-execution mode and refuses
to publish when the receipt is not a pass or when ``benchmark
.real_execution_enabled`` is not false.

The live native path is the fixed profile's supervisor command; it is plan-only
in this release.  This adapter is not that path.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from benchmark_profile import Refusal, load_json, sha256_file, validate_supervisor_receipt

SCHEMA_PUBLICATION = "arcmesh-native-fixture-publication-v1"


def atomic_write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def run_fixture(supervisor: Path, fixture: Path, receipt: Path, log: Path,
                evidence: Path, probe_arg: str, timeout: int) -> dict:
    for path in (receipt, log, evidence):
        if path.exists():
            raise Refusal("fixture_output_exists", f"fixture output already exists: {path}")
    command = [
        str(supervisor), "--mode", "fixture",
        "--fixture-exe", str(fixture),
        "--require-nested",
        "--fixture-arg", "--nested",
        "--fixture-arg", "--probe-arg",
        "--fixture-arg", probe_arg,
        "--fixture-arg", "--child-sleep-ms",
        "--fixture-arg", "5",
        "--fixture-evidence", str(evidence),
        "--timeout-seconds", str(timeout),
        "--receipt", str(receipt),
        "--log", str(log),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=timeout + 30)
    if not receipt.is_file():
        raise Refusal("fixture_receipt_missing",
                      f"supervisor wrote no receipt (exit {completed.returncode})",
                      stdout=completed.stdout[-4000:], stderr=completed.stderr[-4000:])
    document = load_json(receipt, "fixture_receipt_invalid", "supervisor fixture receipt")
    report = validate_supervisor_receipt(
        document, mode="fixture", require_nested=True,
        expected_arguments=probe_arg)
    if completed.returncode != 0:
        raise Refusal("fixture_refused", f"supervisor fixture exited {completed.returncode}",
                      report=report)
    return {"report": report, "document": document, "stdout": completed.stdout,
            "stderr": completed.stderr, "exit": completed.returncode}


def copy_tree(source: Path, target: Path) -> None:
    if target.exists():
        raise Refusal("publication_exists", f"arm output already exists: {target}")
    shutil.copytree(source, target)


def publish_model(source: Path, align: Path, receipt: Path, report: dict,
                  probe_arg: str) -> dict:
    copy_tree(source, align)
    files = []
    for path in sorted(align.rglob("*")):
        if path.is_file():
            files.append({"path": path.relative_to(align).as_posix(),
                          "bytes": path.stat().st_size,
                          "sha256": sha256_file(path)})
    publication = {
        "schema": SCHEMA_PUBLICATION,
        "arm": "native",
        "stage": "align",
        "mode": "fixture",
        "receipt": str(receipt.resolve()),
        "receipt_sha256": sha256_file(receipt),
        "probe_arg": probe_arg,
        "supervisor": report,
        "published_files": files,
        "benchmark_real_execution_enabled": False,
        "note": "Inert supervisor fixture publication for the dress rehearsal only.",
    }
    atomic_write_json(align / "supervisor-publication.json", publication)
    return publication


def publish_mesh(source: Path, dense: Path, receipt: Path, report: dict,
                 probe_arg: str) -> dict:
    if dense.exists() and any(dense.iterdir()):
        raise Refusal("publication_not_fresh", f"dense output is not empty: {dense}")
    dense.mkdir(parents=True, exist_ok=True)
    target = dense / "mesh.ply"
    if target.exists():
        raise Refusal("publication_exists", f"dense mesh already exists: {target}")
    shutil.copyfile(source, target)
    publication = {
        "schema": SCHEMA_PUBLICATION,
        "arm": "native",
        "stage": "dense",
        "mode": "fixture",
        "receipt": str(receipt.resolve()),
        "receipt_sha256": sha256_file(receipt),
        "probe_arg": probe_arg,
        "supervisor": report,
        "published_files": [{"path": "mesh.ply", "bytes": target.stat().st_size,
                             "sha256": sha256_file(target)}],
        "benchmark_real_execution_enabled": False,
        "note": "Inert supervisor fixture publication for the dress rehearsal only.",
    }
    atomic_write_json(dense / "supervisor-publication.json", publication)
    return publication


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("fixture-align", "fixture-dense"):
        command = sub.add_parser(name)
        command.add_argument("--supervisor", type=Path, required=True)
        command.add_argument("--fixture-exe", type=Path, required=True)
        command.add_argument("--receipt", type=Path, required=True)
        command.add_argument("--log", type=Path, required=True)
        command.add_argument("--evidence", type=Path, required=True)
        command.add_argument("--timeout-seconds", type=int, default=60)
        command.add_argument("--calls", type=Path)
        command.add_argument("--json", action="store_true")
        if name == "fixture-align":
            command.add_argument("--align", type=Path, required=True)
            command.add_argument("--inert-model", type=Path, required=True)
        else:
            command.add_argument("--dense", type=Path, required=True)
            command.add_argument("--inert-mesh", type=Path, required=True)
    check = sub.add_parser("check-receipt")
    check.add_argument("--receipt", type=Path, required=True)
    check.add_argument("--mode", choices=("monitor", "fixture"), default="fixture")
    check.add_argument("--require-nested", action="store_true")
    check.add_argument("--expected-arguments")
    args = parser.parse_args(argv)
    try:
        if args.command == "check-receipt":
            document = load_json(args.receipt, "receipt_unavailable", "supervisor receipt")
            report = validate_supervisor_receipt(
                document, mode=args.mode, require_nested=args.require_nested,
                expected_arguments=args.expected_arguments)
            print(json.dumps(report, indent=2, sort_keys=True))
            return 0
        supervisor = args.supervisor.resolve()
        fixture = args.fixture_exe.resolve()
        for path, what in ((supervisor, "supervisor"), (fixture, "fixture")):
            if not path.is_file():
                raise Refusal("tool_missing", f"{what} executable is missing: {path}")
        output = args.align if args.command == "fixture-align" else args.dense
        probe_arg = f"--inert-output {output.resolve()}"
        result = run_fixture(supervisor, fixture, args.receipt.resolve(), args.log.resolve(),
                             args.evidence.resolve(), probe_arg, args.timeout_seconds)
        if args.calls is not None:
            args.calls.parent.mkdir(parents=True, exist_ok=True)
            with args.calls.open("a", encoding="utf-8") as stream:
                stream.write(f"{args.command.replace('fixture-', '')}:supervisor\n")
        if args.command == "fixture-align":
            publication = publish_model(args.inert_model.resolve(), output.resolve(),
                                        args.receipt.resolve(), result["report"], probe_arg)
        else:
            publication = publish_mesh(args.inert_mesh.resolve(), output.resolve(),
                                       args.receipt.resolve(), result["report"], probe_arg)
        print(json.dumps({"decision": "complete", "publication": publication,
                          "receipt": result["report"]}, indent=2, sort_keys=True))
        return 0
    except Refusal as exc:
        print(json.dumps({"decision": "refuse", "code": exc.code, "reason": exc.reason,
                          "details": exc.details}, indent=2, sort_keys=True))
        return 2


if __name__ == "__main__":
    sys.exit(main())
