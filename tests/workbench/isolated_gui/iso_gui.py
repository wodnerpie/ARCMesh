#!/usr/bin/env python3
"""RETIRED 2026-12-17 — do not import or execute.

This module formerly provided created-desktop launching, foreground
session-desktop switching, synthetic mouse/keyboard input, cursor
positioning, and screen capture for the workbench GUI journey. Static
review found that switching the session input desktop on WinSta0 changes
the user's active desktop during input/capture bursts, violating the
non-visible, non-interfering isolation requirement. Thread-desktop
guards did not prevent that session-wide switch.

Containment: this live copy now fails immediately on import, before any
desktop, process, window, input, or capture interaction. The former
source is preserved only as inert text at
D:/ARCMesh/workbench-interactive-containment-20261217-forensic/src-inert/iso_gui.py.txt
Do not restore, rename back, or re-enable it in the live suite. Any
future GUI automation needs a redesigned, genuinely non-interfering
mechanism reviewed before use.
"""

raise RuntimeError(
    "RETIRED: iso_gui.isolated-desktop automation is contained "
    "(2026-12-17). Foreground desktop switching / synthetic input / "
    "cursor positioning violated non-visible isolation. Refusing to "
    "import or run; see Docs/07_validation/workbench-photos/"
    "INTERACTIVE.md correction and the forensic inert copy under "
    "D:/ARCMesh/workbench-interactive-containment-20261217-forensic/."
)
