#!/usr/bin/env python3
"""Pinned native CLI placeholder for the next-capture rehearsal.

The successor path does not invoke the native CLI probe.  This file exists so
the rehearsal profile's ``native_cli`` pin is a real, harmless file.
"""

from __future__ import annotations

import sys


def main() -> int:
    print("ARC Mesh inert rehearsal native CLI")
    return 0


if __name__ == "__main__":
    sys.exit(main())
