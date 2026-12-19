# RETIRED — isolated-GUI workbench harness (contained 2026-12-17)

> **Do not run, import, or copy any code from this directory.** Every
> `.py` file here is now a fail-closed stub that raises immediately on
> import, before any desktop, process, window, input, or capture
> interaction.

## Why it was retired

Static review found the former harness switched the **session input
desktop on WinSta0** to its created desktop during input and capture
bursts, then switched back. A session-wide desktop switch changes the
user's active desktop, so the previous claims — "genuinely isolated,
non-visible", "the user's desktop is never shown a window, never
focused, and never sent input" — were **false**. Verifying the calling
thread's desktop did not prevent the session switch. The retired entry
points (created-desktop automation library, journey driver, desktop
probe, Tk probe app, input-preparation import of the library, and the
three debug click scripts) have all been replaced with stubs; no
runnable foreground-switching, synthetic-input, cursor-positioning, or
screen-capture code remains in this live suite.

## What happened to the former source

Byte-for-byte pre-containment copies are preserved as inert `.txt`
evidence (not importable, not runnable as modules) under the fresh
scratch directory:

`D:/ARCMesh/workbench-interactive-containment-20261217-forensic/`

See `README-INERT.md` there for SHA-256 hashes. Prior run evidence
under `D:/ARCMesh/workbench-interactive-20261217/` was left untouched.

## Record correction

`Docs/07_validation/workbench-photos/INTERACTIVE.md` now separates the
**observed functional results** of the historical runs (pinned-pair
launcher checks, refusal/publication outcomes, hashes — preserved) from
the **failed isolation verdict** (non-interference acceptance withdrawn).

Any future interactive GUI acceptance needs a mechanism that provably
never switches, focuses, or inputs to the user's session desktop,
reviewed as a new design before implementation — not a re-enable of
the code preserved in the forensic copies.
