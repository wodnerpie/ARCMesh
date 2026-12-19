# Interactive GUI acceptance — pinned launcher pairs (CORRECTED 2026-12-17: isolation failed, harness retired)

**Date:** 2026-12-17 · **Scope:** this record, `tests/workbench/isolated_gui/`.
All historical evidence under `D:/ARCMesh/workbench-interactive-20261217/`
(untouched by the correction). No live app edits, no launcher changes,
no global settings changed.

> **Correction notice (2026-12-17, containment) — supersedes the isolation
> claims of the previous version of this record.** Static review found the
> harness called `SwitchDesktop` on WinSta0, plus `SendInput` and
> `SetCursorPos`, switching the session input desktop — i.e. the user's
> active desktop — to its created desktop during every input and
> screenshot burst, then switching back. The previous statements that the
> runs were "genuinely isolated / non-visible", that "the user's desktop
> was never shown a window, focused, or sent input", and that guards plus
> restore proved non-interference are **withdrawn as false**. Thread-desktop
> checks did not prevent the session-wide switch. The live harness under
> `tests/workbench/isolated_gui/` has been retired to fail-closed stubs
> (raise on import, before any interaction); pre-containment sources are
> preserved only as inert text under
> `D:/ARCMesh/workbench-interactive-containment-20261217-forensic/`.
> The **functional** results below are preserved separately and remain
> valid observations of app behaviour; acceptance **as a non-interfering
> isolated-desktop test is failed/withdrawn** and must be re-earned with a
> redesigned mechanism if pursued.

> 🧠 **From Hindsight memory (Windows workbench launch readiness)** — the pinned-pair background
> (qualified default vs explicit corrected-candidate preset, same workbench
> binary, per-preset CLI hash pins) matches the launcher code actually driven
> here; all values below were re-measured in these runs, not taken from memory.

## Verdict — split

**Functional (preserved):** Both pinned launcher pairs passed the full
interactive journey functionally through the real GUI. For each preset
(qualified default and explicit corrected candidate), the harness launched
the actual pinned launcher, clicked the real custom-drawn buttons with real
mouse events, drove the real `IFileOpenDialog` folder picker (typed paths +
Enter + select-button click, plus a cancel leg), ran a real CPU publication
job to completion, reopened the published output through the GUI, and
reopened a one-byte-tampered copy through the GUI, which was **refused at
publication on hash mismatch** with the previous verified export left
displayed. No usability blockers were found functionally; minor observations
are recorded below.

**Isolation (failed):** The runs were **not** non-visible or
non-interfering. Input and screenshot bursts ran only after switching the
WinSta0 session input desktop to the created desktop, and restoration
switched it back. The user therefore had their active desktop switched away
and back repeatedly during the runs. Any claim of verified restore or
unchanged user foreground from those runs is not evidence of
non-interference.

## What was wrong with the isolation mechanism

- `IsoDesktop.attached()` combined `SetThreadDesktop` with `SwitchDesktop`
  on the created desktop (in `iso_gui.py`), and the probe and journey driver
  used it for every click/key burst and every screenshot. Switching the
  input desktop is session-wide on WinSta0: it changes what the user sees
  and where their input goes for the duration of the burst.
- Clicks additionally used `SetCursorPos` (with read-back) and `SendInput`
  button/key events while attached. The empirical finding that absolute
  `SendInput` moves are dropped on created desktops — and the earlier probe
  "click PASS" being cursor-position luck, superseded by probe7 — remains a
  historical note about that (now retired) mechanism, not a justification
  for it.
- The pre-input guards verified thread-desktop/input-desktop/foreground-PID
  identity *after* the switch had already been performed. They could catch
  wrong-target sends, but they could not make the switch itself
  non-interfering. "Restored after every burst" likewise describes recovery,
  not absence of disturbance.
- Containment applied 2026-12-17: all live entry points in
  `tests/workbench/isolated_gui/` (`iso_gui.py`, `run_interactive.py`,
  `probe_desktop.py`, `iso_probe_app.py`, `prepare_synth.py` and its import
  of the library, `debug_click.py`, `debug_tkclick.py`, `debug_tkclick2.py`)
  replaced with stubs raising on import; stale bytecode neutralized; former
  sources preserved as inert `.txt` under
  `D:/ARCMesh/workbench-interactive-containment-20261217-forensic/src-inert/`
  with hashes in its `README-INERT.md`. No GUI/probe/input code was executed
  for the containment; verification was static only.

## Pairs driven (launcher `--strict-runtime check`, both clean)

| Preset | Workbench SHA-256 | CLI SHA-256 | Closures |
|---|---|---|---|
| qualified (default) | `7abe75148a4beabe…298159` | `5323b6c8cc90ba37…401b3` | 0 missing |
| candidate (explicit) | same | `bb6b53704ec8a596…be77` | 0 missing |

Launched as the launchers launch them:
`arcmesh_launch.py --preset <p> --clean --self-affinity 0xF0 gui`
(BELOW_NORMAL priority, CPUs 4–7). The workbench capability probe runs
before window creation; the window appeared with "Build from photos"
already enabled in both runs.

## Journey and results (per preset, one launch each) — functional record

Legs: launch → Photos… picker **cancel** (state untouched) → Photos… pick
2-view folder → Build from photos (output-parent picker) → refusal job →
Open Run… refused output → Photos… pick 36-view folder → Build → long CPU
job → Open Run… published output → Open Run… tampered copy → close via X
(clean launcher exit 0, no forced termination).

| Leg | Candidate | Qualified |
|---|---|---|
| Tiny 2-view build | **Refused at `align`** — photos.json `ok:false`, "no image pair passed geometric verification" (~2 s) | **Refused at `capture-envelope`** — `ok:false`, "registered views 2 < minimum 24…" (~2 s) |
| Tiny reopen (GUI) | Status: "Opened photos output: REFUSED at align — …" | Same shape, capture-envelope stage |
| 36-view build | **Published** photos-v6, GLB 794,464 B, sha256 `26857670886cafad4f22edf9a6c173ec6239ed75f2cfc3e64f059d32c33a2471`, 11,260/11,260 tris, 99.9% surface coverage, 15.5 min | **Published** photos-v6, GLB **byte-identical** (same sha256/bytes), 20.7 min |
| Published reopen (GUI) | "Opened photos build (published photos-v6): …", EXPORT "verified: preserve · sha 2685767088…" | Same |
| Tampered reopen (GUI) | **Refused at publication** — "published artifact hashes in photos.json do not match the bytes on disk; not published"; previous verified export still displayed | Same (tamper sha `df92dba91559d560…` both) |
| Supplemental (labelled, not GUI coverage) | `--reopen-dump` rc 0, verified_present, sha matches | Same |

The GUI-published GLB is byte-identical across both presets **and** to the
handler-published GLB in `INTEGRATED_PAIR.md` (`26857670…2471`) — the GUI
path and the handler path produce the same publication from the same input
class. All hashes above were independently re-hashed from disk after the
runs (match).

Status text below was transcribed by reading the PNG screenshots (the
custom-drawn window exposes no accessible text):

- Tiny loaded: "Loaded 2 photos" · "2 photos · 0 views · 0/0 tris · 0 cams"
- Candidate tiny done: inspector "REFUSED at align — no image pair passed
  geo…metric verification" (red); status "Photos refused at align: …"
- Qualified tiny done: inspector "REFUSED at capture-envelope — capture is
  outside the photos envelope: registered views 2 < minimum 24…"
- Main done: viewport shows textured sphere inside 36 camera frustums;
  "textured GLB preview 740×740 (embedded texture)"; "surface coverage:
  99.9% (84324/84425 tri texels)"; status "Photos build published
  (photos-v6, CPU): textured object at … · GLB sha256 26857670886c…"
- Main reopened: "Opened photos build (published photos-v6): …"
- Tamper reopened: "Opened photos output: REFUSED at publication …"

## Usability observations (non-blocking, functional)

1. **Long status lines truncate** in the single-line status bar
   ("Photos refused at align: no image pair passed ge…"). The full reason
   is visible in the inspector block and authoritatively in `photos.json`,
   so nothing is hidden — but a user scanning only the status bar sees a
   cut reason. Minor.
2. **Picker confirmation is two-step for typed paths:** typing a folder
   path into the picker and pressing Enter *navigates* into it; a second
   click on "Sélectionner un dossier" is required to confirm. This is
   standard Explorer-picker behaviour, but keyboard-only users may expect
   Enter to confirm. Observed on this host's French-localized picker.
3. The system picker is **French-localized** on this host; the app itself
   is unaffected. (Automation matches button labels locale-proof.)
4. Long-job progress is legible in the LOG/stage panes (stage JSON lines,
   per-stage "succeeded"); ETA permanently "unknown" — honest, if unhelpful.
5. No dead ends found functionally: picker cancel leaves state untouched,
   Build is enabled post-probe, refusal keeps the previous verified export
   displayed, tamper reopen refuses without disturbing it, window X closes
   cleanly (launcher exit 0 both runs).

## Notes / honesty bounds (corrected)

- Machine verdicts come from on-disk `photos.json`, independent re-hashes,
  dialog open/close behaviour, and process exit codes; displayed status
  text is screenshot-transcribed (quoted above). The `--reopen-dump`
  supplement is explicitly not counted as GUI coverage.
- **Foreground observation reinterpreted:** the candidate run recorded the
  user foreground title changing (OpenCode → Task Manager) during the run.
  The previous version attributed this to external user activity because
  thread/input desktops "verified restored". That attribution is **not
  sustained**: the harness repeatedly switched the session desktop, so
  harness-related disturbance cannot be ruled out from these records, and
  no non-interference conclusion is drawn from foreground titles in either
  run (qualified: Task Manager → Task Manager).
- A parallel lane's `arcmesh.exe` (reg-bright candidate photos job, started
  12:44) was observed during the qualified run; unrelated, untouched. It
  may explain the qualified main job taking 20.7 vs 15.5 min.
- Debug scripts (`debug_click.py` etc.) terminated only launcher PIDs and
  orphaned three workbench processes on dead desktops; these were killed
  by exact PID after the runs (no workbench processes remain). The full
  driver closes via the X button and left no orphans. All debug scripts are
  now retired stubs (see Correction above).
- Inputs: fresh per-preset synth-capture (36×320², hash texture), PNG-only
  opaque shuffled copies; generator truth/model never entered inference.
  No GPU commands, no historical/consumed/blind/reserved data.

## Evidence index

`D:/ARCMesh/workbench-interactive-20261217/`

- `probe7/` mechanism probe outputs (historical; mechanism now retired as
  interfering — see Correction above)
- `prep-candidate/`, `prep-qualified/` manifests + PNG-only inference dirs
- `candidate-run1/`, `qualified-run1/` — `interactive-report.json`,
  37/38 screenshots (launch, picker open/after-enter/after-select,
  loaded, running, progress, done, reopened, tamper), outputs,
  `tampered-output/`, `supplemental-reopen-dump.json`, `launcher.log`
- `candidate-explore3/` picker-anatomy smoke (French picker screenshot)

Containment evidence (2026-12-17):

- `D:/ARCMesh/workbench-interactive-containment-20261217-forensic/` —
  `README-INERT.md` (hashes) + `src-inert/*.py.txt` byte-for-byte
  pre-containment sources, including the pre-correction text of this record
  (`INTERACTIVE.md.before-containment.txt`) and the former harness README.

Reproduce: **do not reproduce with the former harness.** It is retired
(fail-closed stubs in `tests/workbench/isolated_gui/`; see its README).
A non-interfering retest would require a new, reviewed mechanism.
