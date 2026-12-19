#!/usr/bin/env python3
"""RETIRED 2026-12-17 — do not import or execute.

This was the desktop mechanism probe. It switched the session input
desktop on WinSta0 and sent synthetic input / captured the screen, so
running it disturbs the user's active desktop — the opposite of the
non-visible isolation it was meant to prove. Containment: fails
immediately on import, before creating any desktop or process.

Former source (inert evidence only, do not run):
D:/ARCMesh/workbench-interactive-containment-20261217-forensic/src-inert/probe_desktop.py.txt
"""

raise RuntimeError(
    "RETIRED: probe_desktop is contained (2026-12-17). The probe "
    "switched the user's session desktop and sent synthetic input. "
    "Refusing to import or run."
)
