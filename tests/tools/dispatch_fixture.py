#!/usr/bin/env python3
"""Harmless CPU dispatch fixture for the release-runner regression seam.

It records the exact argv it received and writes a receipt file, then exits
with the requested code.  It performs no reconstruction, reads no input image
or truth data, starts no other process and touches no network.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--marker", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--timeout-seconds", type=int)
    parser.add_argument("--budget-seconds", type=int)
    parser.add_argument("--sleep-ms", type=int, default=0)
    parser.add_argument("--exit", type=int, default=0)
    args, unknown = parser.parse_known_args(argv)
    if args.sleep_ms:
        time.sleep(args.sleep_ms / 1000.0)
    document = {
        "schema": "arcmesh-dispatch-fixture-v1",
        "label": args.label,
        "argv": list(sys.argv),
        "unknown": unknown,
        "timeout_seconds": args.timeout_seconds,
        "budget_seconds": args.budget_seconds,
    }
    args.marker.parent.mkdir(parents=True, exist_ok=True)
    args.marker.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8")
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(
        json.dumps({"schema": "arcmesh-dispatch-fixture-receipt-v1",
                    "label": args.label, "exit": args.exit},
                   indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    return args.exit


if __name__ == "__main__":
    raise SystemExit(main())
