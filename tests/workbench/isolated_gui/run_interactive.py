#!/usr/bin/env python3
"""RETIRED 2026-12-17 — do not import or execute.

This was the real-GUI journey driver for the pinned launcher pairs. It
depended on the retired iso_gui primitives (session-desktop switching,
synthetic input, cursor positioning, screen capture) that changed the
user's active desktop on WinSta0 during bursts, so its isolation claims
were false. Containment: fails immediately on import, before launching
anything or interacting with any desktop.

Former source (inert evidence only, do not run):
D:/ARCMesh/workbench-interactive-containment-20261217-forensic/src-inert/run_interactive.py.txt
Functional results from the historical runs are preserved, separated
from the failed isolation verdict, in
Docs/07_validation/workbench-photos/INTERACTIVE.md.
"""

raise RuntimeError(
    "RETIRED: run_interactive GUI journey is contained (2026-12-17). "
    "It relied on foreground desktop switching / synthetic input that "
    "violated non-visible isolation. Refusing to import or run; see "
    "Docs/07_validation/workbench-photos/INTERACTIVE.md correction."
)
