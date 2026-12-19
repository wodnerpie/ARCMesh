#!/usr/bin/env python3
"""Run a downloader, inference command or scorer only after admission verifies.

The launcher does not contain a dataset allow list.  It accepts a sealed
admission record, re-checks it against the current registry and the expected
identity, and only then spawns the child process.  A refusal exits before any
output directory, download file or child process exists.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from dataset_admission import DEFAULT_REGISTRY, Refusal, verify_record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--admission", type=Path, required=True)
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--dataset", help="Expected canonical dataset identity.")
    parser.add_argument("--scene", help="Expected canonical scene identity.")
    parser.add_argument("--requested-bytes", type=int)
    parser.add_argument(
        "--kind",
        choices=("download", "inference", "score", "export"),
        default="inference",
        help="Kind of side effect being guarded.",
    )
    parser.add_argument("--log", type=Path, help="Optional log path, written only after admission.")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)

    command = list(args.command)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        print(
            json.dumps(
                {"decision": "refuse", "code": "missing_command", "reason": "no child command supplied"},
                indent=2,
            )
        )
        return 2

    try:
        admission = verify_record(
            args.admission,
            args.registry,
            expected_dataset=args.dataset,
            expected_scene=args.scene,
            requested_bytes=args.requested_bytes,
        )
    except Refusal as exc:
        admission = {
            "decision": "refuse",
            "code": exc.code,
            "reason": exc.reason,
            "details": exc.details,
            "verified": False,
        }
        print(json.dumps(admission, indent=2, sort_keys=True))
        return 2

    receipt = {
        "decision": "admit",
        "verified": True,
        "kind": args.kind,
        "record_id": admission["record"]["record_id"],
        "record_sha256": admission["record"]["record_sha256"],
        "canonical": admission["canonical"],
        "budget": admission["budget"],
        "child": command,
    }
    print(json.dumps(receipt, indent=2, sort_keys=True))
    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        args.log.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    completed = subprocess.run(command, check=False)
    return int(completed.returncode)


if __name__ == "__main__":
    sys.exit(main())
