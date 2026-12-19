# W4 specification: first native desktop workbench slice

## Outcome and visual brief

Build a native Windows C++20 workbench for the small-object workflow. The
owner's `Capture d'écran 2026-11-30 005326.png` and
[product requirements](../00_overview/requirements.md#product-and-release-scope)
set the layout. Use the sketch as reference, not as a shipped asset. The
layout is a low-motion production workbench: compact action strip for
**Photos / Align / Mesh / Texture / Export**, project and stage states on the
left, an interactive scene at center, selected-stage inspector plus log on
the right, and real activity in the status bar. Use quiet charcoal surfaces,
a restrained blue selection accent, readable Windows UI typography, and
clear separators. The viewport and real reconstructed content carry the
visual weight. Leave the quarry, GCP, orthographic and CUDA controls out.

## Implement and verify

1. Add a separate native GUI target using the available Windows toolchain.
   Keep the reconstruction engine and CLI usable independently. Reuse an
   installed/pinned native toolkit or existing Win32 facilities rather than
   introducing a browser stack. Record build and launch commands.
2. Own the photos→alignment→geometry slice using real local data. The user
   can pick a folder or open an existing project/run, see the actual input
   and stage state, and run a bounded CPU development job via the supported
   CLI. Keep long work off the UI thread, retain the CLI logs and exit
   outcome, allow cancellation scoped to the owned worker, and prevent
   duplicate active jobs. Use actual artifacts or stage events for progress;
   show an explicit unknown ETA when it cannot be estimated. Failed reads,
   cancelled jobs and incomplete manifests must show accurate status and a
   way to recover.
3. Give the viewport real registered cameras or mesh data with fit, orbit
   and zoom, and bound CPU rendering work when displaying a large mesh.
   Exercise resizing and keyboard focus. Prove an empty workbench, a
   loaded fixture and a running/cancelled or completed job with screenshots
   and exact artifact/worker checks. Record gaps as such; fixture images,
   status percentages and logs must not pose as live reconstruction.
4. Design the last two stages against actual artifact boundaries. Show
   **Preserve gaps** and **Make watertight** with labelled inferred fill in
   the export inspector. Use the verified W3 contract for any enabled
   action; expose unavailable states honestly until W3 is verified. Do not
   edit W3's implementation or assume a successful watertight result from
   the presence of `model.glb` alone.

Own the first usable slice, tests and a report. Use W1/W2 development
fixtures only; no held-out input or reference calibration enters inference.
Keep bulky outputs and build trees under `D:/ARCMesh-w4-workbench/`; `E:`
has little free space. Use CPU for this checkpoint. The final A770 job path
must use the existing independent taskbar/D3D11 monitoring contract before
being enabled. Preserve existing source/artifact ownership, the sketch,
Windows settings and paused T034.

## Supervisor review of the first built workbench

The Win32 target builds and opens. The interrupted run did not complete its
self-test. The supervisor reproduced a workbench-owned `arcmesh extract`
child stuck with an empty log under a plain GUI environment; the exact CPU
extract action returns `RUN_EXIT_0` when launched through `.tools/run.cmd`.
The supervisor stopped only the two processes created for this reproduction.
Check the full worker runtime environment and the child lifecycle rather than
assuming a DLL path alone is sufficient.

- `JobRunner::start` can assign a new thread while the previous thread is
  still joinable. Reap completed jobs safely, close handles once, and verify
  two sequential jobs, cancellation, failure before the first log line, and
  main-window close. Use real exit/status/artifact observations. Reporting
  missing files must not throw, and an empty log after cancellation is valid.
- The saved `03-mesh.png` shows a blank white viewport even though the
  status bar says cameras are loaded. Toolbar text has poor contrast and
  several strings display mojibake. Verify pixels and visible content,
  correct source encoding, and use an actual project/viewport render on
  both loaded and resized screenshots before calling the visual slice done.
- Use a known-passing development alignment command and fixture for the
  normal Photos→Align→Mesh path, or explicitly separate a load-existing
  fixture test from the unresolved alignment action. CPU only, even if an
  output goes missing. Give each test run a fresh destination and leave the
  previous failure evidence intact.

The subsequent self-test ran sequential extracts, successful DTU alignment,
failure and cancellation. The saved viewport is still blank, and the test
does not drive the Mesh action. The supervisor verified that the two loaded
screenshots are byte-identical; `drawFrame` calls GDI `Rectangle` after
blitting the viewport while a filled brush is selected. Use an outline-only
border and ensure the screenshot reader does not select the same DIB in
multiple DCs. Validate pixels, not just asset load counters. Wire the
successful Align output into the Workbench project without requiring a
second manual model selection. Use the actual UI actions in the test and
require material camera→geometry state transitions and a real CPU mesh.

## Follow-up: connect Texture and Export to the current native CLI

The [first CPU workflow report](../../runs/w4-workbench/REPORT.md) passed
21/21 checks. The supervisor verified the real 12-stage mesh output and
inspected the loaded/resized and completed-job screenshots: the viewport
shows real mesh/cameras, though large-mesh subsampling looks sparse.
The tested worker binary predates W3 export policies.

Use the current [revision-3 export contract](../../runs/w3-object-export/FOLLOWUP5.md)
and a current CPU worker build. Verify the following through normal
workbench actions:

1. A real development run goes from Mesh to Texture to an exported
   **Preserve gaps** GLB. Show measured mesh and texture coverage from
   actual artifacts. The job result includes its run, policy, output path
   and outcome; a prior successful export may remain available after
   failure without being shown as the new result. Verify the GLB and SHA
   pairing in the workbench, and reimport it in headless Blender.
2. Wire **Make watertight** to the verified W3 policy. Verify that a real
   non-manifold mesh returns the actionable refusal and leaves its prior
   Preserve gaps export distinguishable. Use the known safe synthetic
   fixture to demonstrate labelled inferred output if convenient; do not
   relax any W3 acceptance or load reference inputs into a product worker.
   Clearly identify an unavailable backend that lacks these flags.
3. Keep the CPU job path responsive and the project recoverable. Exercise
   texture/export switches, reopen, duplicate protection, and final artifact
   state after an interrupted or refused request. Keep the viewport truthful
   and report exact displayed triangle counts and any preview sampling.
   Test the normal build/application path rather than only direct helper
   calls. Report any workbench/UI limits alongside screenshots and raw
   status receipts.

Retain previous evidence and use fresh D: directories. No GPU in this
checkpoint, no changes to W1/W2 or W3's core algorithm, and T034 paused.

The bounded two-view replay passed 9/9. The supervisor verified the
Preserve gaps GLB SHA, the later refusal for two non-manifold edges, and
the embedded 742×742 sRGB texture. The GLB index accessor encodes 45,502
triangles; the Blender import report counts 45,501. The current screenshot
reports the refused policy and retained GLB together without identifying
that artifact's verified successful policy. The 9/9 replay drives handlers
and reloads metadata; it does not yet verify a clean application restart
or a full current-backend Align → Mesh → Texture → Export workflow.

Before any workbench A770 job, keep CPU arguments explicit and refuse
incompatible or unavailable backends. Put a bounded capability check before
job launch; a stalled `--help` pipe must not hold the window open or cause a
request without `--device cpu`. Keep the job's identity and artifact paths
fixed from accepted launch to result, including under duplicate and cancel.
Show the latest attempt and distinguish any earlier successful GLB by policy,
path, and a checked hash; handle missing, stale, and invalid evidence.
Show view count and actual baked coverage (`observed_texels/triangle_texels`)
with mesh/preview counts. Verify this state after a true reopen and
interruption through the normal application path.

Capability regression fixture: both the older worker and W3 revision 3
omit `--geometry-only` from **global** `arcmesh --help`. Their
`arcmesh reconstruct` missing-argument usage includes it. Verify the
accepted Mesh invocation contains `--geometry-only` and its result has no
atlas, bake or export from a fresh run. The current global-help check
silently turns Mesh into a full texture/export request.

The supervisor verified the later 14/14 CPU export replay at
`D:/ARCMesh-w4-workbench/exporttest-20261202-113241/`, including the retained
Preserve gaps SHA and the distinct refusal in the screenshot and state
file. The screenshot's 3.4% refers to the entire atlas; measured surface
coverage is 18,907 of 42,657 triangle texels (44.3%), baked with two views
from an eight-camera model. The GLB has one duplicate indexed face and no
zero-area faces, consistent with the one-face difference on Blender import.
Those were limits of the 14-check run. The later CPU replay at
`D:/ARCMesh-w4-workbench/exporttest-20261202-120100/` passed 16/16. The
supervisor verified `mesh.log`: CPU, `geometry_only=true`, six stages and
no texture/export stages. A separately launched `--reopen-dump` process
reverified the old Preserve gaps SHA, the later refusal and two-view
44.3% coverage from disk. The final screenshot shows those same facts.

The follow-up bounded the capability probe even for continuously writing
children and inherited output handles. The supervisor reran all five
fixtures successfully: the stream hit the 256 KiB cap and failed closed,
the quiet stall hit its test deadline, the inherited writer did not
block the probe, and both supported backends still reported the correct
capabilities. The new build also passed the full 21-check CPU Align→Mesh
self-test (`D:/ARCMesh-w4-workbench/selftest-20261202-121902/`); the
supervisor verified all 12 geometry stages and the original mesh SHA.
The 16-check export chain and separate reopen were verified on the
preceding build. Workbench A770 execution remains unqualified.

## Next gate: use the monitored A770 path from the workbench

Keep the verified CPU path as an explicit reference option. Add a
development A770 path through the owned job runner that reuses the
qualified dual-lane monitor and reports the requested device, progress,
worker exit and probe outcome in the project. On a timeout, error,
coverage loss or cancellation, stop only the processes owned by the
job, leave the prior export distinguishable and show actionable details.
Missing monitor or runtime support must disable or reject A770 launch.
Do not silently fall back to CPU. Do not enable A770 by default before
the exact workbench build, worker and monitored job path pass on real
local development RGB.

The CLI recovery work owns the only A770 lease until its acceptance
check is complete. Develop the workbench path with bounded fake workers
and monitor receipts first: verified success, stop on either lane,
cancel without orphaning an owned worker, preserved export on failure,
and process restart. Keep CPU and diagnostic jobs usable. Coordinate the
real GUI/worker verification after the lease is handed back. Use fresh
artifact directories; the prior evidence on `D:` remains in place.

The initial fake monitor passed eight cases, but the live adapter still
needs qualification. Its argument string omitted the `reconstruct`
verb and duplicated options. Its receipt reader looked for a compact
JSON spelling that the real PowerShell monitor does not emit, did not
isolate `load` rows, and could select a previous job's summary.
The current process launcher also creates the child before Job Object
assignment and cancels the parent rather than the tree. Before any
real GUI/A770 run, use job-specific receipts, test the actual command
line with a PowerShell stub, and verify that a launched grandchild
cannot outlive cancellation even when job assignment fails.

The later PowerShell seam replay passed 16/16, including argument
transport, tree cancellation and a stub Photos→Align→Reconstruct
handoff. The supervisor compared the stub and real paced outputs:
the stub had nine fields per image record and no tracks, whereas native
`images.txt` has a nonempty POINTS2D line after each camera line. The
current handoff treats those track lines as camera records and publishes
a model before validating the monitor receipt. Replace that check with
the normal COLMAP model loader and require receipt success before
publication. The current reader also loads the expected worker arguments
without comparing them to the receipt. Test these cases before handing
the device to the real workbench acceptance run.

The strict handoff now uses the normal COLMAP loader and publishes
only after checking the launcher, worker/sampler identities, arguments,
and both load lanes. The supervisor verified the 20/20 PowerShell seam
and 8/8 monitor regression receipts, and confirmed the copied real
camera model is identical to the paced development output. The live
launcher is `D:/ARCMesh-w4-workbench/launch-paced-dev-gui.cmd`, using
the qualified worker separately from the workbench executable. The
live run still needs the A770 lease.

The real scan1 GUI run then passed. With 12 RGB photos and no input
model, GPU Align published all 12 cameras; GPU Reconstruct consumed
that model and produced the qualified mesh byte for byte. The supervisor
checked both original monitor receipts and verified that only path
arguments differed from the qualified CLI commands. Both probe lanes
had zero errors or timeouts. This qualifies the GUI geometry handoff;
texture and export were validated separately in W3. See
`D:/ARCMesh-w4-workbench/gui-accept-20261203-012639/acceptance.json`.

## Developer check: full-chain CPU RGB to GLB (`--fullchain-test`)

Opt-in test mode in the product binary; `--self-test` and `--export-test`
callers and semantics are unchanged and no user-facing flow or default
changes. It runs ONE fresh non-activating session from unordered RGB with
no input model through the ordinary handlers — Photos, Align (frozen CPU
policy, publishes its own model, 8/8 inputs registered), Mesh
(geometry-only), Texture, Preserve gaps to a published GLB — then a true
reopen, using the bounded dev capture (first 8 sorted images of
`E:\AI\ARCMesh\data\dtu-mvs-scan1-rect-w2dev\images`), views `1,2`,
planes `16`, CPU only (`--device cpu` in every worker log).

Verified 20/20 on the tightened build (exit 0); evidence in
`D:/ARCMesh/W4-workbench/ARCMesh-w4-workbench/fullchain-tighten-20261204T132251Z/`:
own model into Mesh (exactly 8 registered image records with matching
names via the native COLMAP loader), `model.json` digest matches the run's
`align` dir, mesh.ply sha256 `1a7ca14e…`, GLB sha256 `e4d13a71…` == typed
`export.json` `glb_sha256`, real coverage 23356/48726 triangle texels
(0.479333), independent `--reopen-dump` exit 0. Regression on the same
binary: `--self-test` 21/21. The mode requires an explicit fresh empty
`--out` (missing or reused `--out` exits 1 without touching it) and
validates `--images` (at least 8 supported photos) before any directory
creation or CLI probe; negative cases (missing/dirty `--out`, too few or
nonexistent photos) exit 1 with a failure receipt and no jobs started.

    arcmesh_workbench.exe --fullchain-test --out <fresh empty D: dir> ^
      --cli <current CPU arcmesh.exe> ^
      --images E:\AI\ARCMesh\data\dtu-mvs-scan1-rect-w2dev\images
    arcmesh_workbench.exe --reopen-dump --run <out>\runs\wb-<ts> --out <out>\reopen.json

Writes `<out>/fullchain-test.json` (rewritten after every check),
`shots/`, `runs/wb-<ts>/`, `photos8/`; historical evidence dirs are never
overwritten.

## Monitored-handoff entry-point safety (2026-12-04 checkpoint)

Texture/Export routing is decided by the run's geometry ORIGIN, not by UI state:

- CPU-origin runs (normal Align/Mesh flow, or any opened run without a typed
  `baseline.json`) keep the legacy writable CPU `--resume` flow unchanged.
- Monitored-origin runs (a GPU producer launch, or a reopened run dir that
  contains a readable `baseline.json` of kind `arcmesh_geometry_baseline`) can
  ONLY consume a verified handoff through the CPU `--adopt-geometry` mode into a
  fresh sibling destination. Pending / invalid / unsupported-worker / missing
  density states all refuse with an explicit status; there is never a CPU
  remesh/resume fallback that would write the producer run. An accepted
  Photos/Model change, an accepted CPU Mesh, or an accepted Align invalidates a
  monitored handoff (fail safe). Displayed publication advances only on owned
  process success + typed hash-verified export pair + `geometry_source`/mesh
  pinned to the verified producer; a refusal leaves the previous verified GLB
  usable.

Supported development invocation (CPU-only checks, no GPU/monitor):

    arcmesh_workbench.exe --texels-per-unit 200 --out <fresh empty D: dir> ^
      --cli <current CPU arcmesh.exe> [--demo ...]
    arcmesh_workbench.exe --monitor-seam-test --out <fresh dir> --cli <cli> ^
      --monitor-script <stub-monitor.ps1> --model <align> ^
      --images E:\AI\ARCMesh\data\dtu-mvs-scan1-rect-w2dev\images

`--texels-per-unit` must be a finite positive number; any other value exits 2
before any write (no directories created). An explicit `--out` on the normal /
`--demo` path is accepted only when fresh (no pre-existing `runs/` or
`monitor-runs/` inside); otherwise it exits 3 before any write. Test modes
(`--self-test`, `--export-test`, `--fullchain-test`, `--monitor-seam-test`,
`--monitor-default-test`, `--reopen-dump`, `--probe-only`) keep their own `--out` semantics and are
unaffected. There is no UI density field and no silent default: without the
launch option, a monitored-origin Texture/Export refuses with a status naming
`--texels-per-unit`.

## Pre-live monitored admission seam (2026-12-04, CPU/stub verified; no live GPU yet)

- **Machine-wide named OS lease (authority)**: `Global\ARCMeshW4MonitoredJobLease`
  via CreateMutexW, held for the whole process lifecycle (dry and live), released at
  exit. Scope is machine/session-wide, NOT per-`--out` (proved with a second process
  under a different `--out`: contention exit 4). Contention with a live owner fails
  closed; an abandoned mutex (dead owner) is taken over only through the OS
  WAIT_ABANDONED path — JSON `lease.json` in the receipt root is per-run EVIDENCE
  only, never authority, and no old artifact is edited. Distinct from the closed W5
  runner lease `Global\ARCMeshW5RunnerLease-<digest>` (no runner changes).
  External enumeration before live: `handle.exe -a ARCMeshW4MonitoredJobLease`, or
  PowerShell process listing + a mutex open probe of the same name.
- **Two-lane witness gate**: a fresh production monitored Align/Reconstruct requires
  a separate `-NoWorkload` witness run (`--run-witness`) under the same real
  monitor/sampler pins: both idle AND recovery lanes healthy, owned launcher/sampler
  exit 0, zero remaining ARCMesh worker processes, pins matching current
  worker/sampler sha256, record <= 600 s old. GetLastInputInfo idle seconds are
  recorded in preflight.json but are NOT the witness. Without a fresh witness the
  handler refuses before launch.
- **Production preflight**: real worker/sampler/PowerShell/script/oneAPI
  (svml_dispmd.dll) all present and sha256-hashed into `preflight.json`; fixture
  simulation only in internal test modes (`--monitor-seam-test`,
  `--monitor-test`); any `--monitor-script`/launcher override outside them is
  refused.
- **Executable-relative default monitor (2026-12-10)**: when `--monitor-script`
  is omitted, the Workbench resolves `tools/run_desktop_probe.ps1` relative to
  its own executable in this fixed order: `<exe-dir>/tools`,
  `<exe-dir>/../tools`, `<exe-dir>/../../tools`. The first existing candidate is
  authoritative and its sha256 must equal the approved pin
  `e5c43c4380fe53b96faa0bcdbdfc7f7a0c99e16337324049f9af55ff7bc5f259`; a
  same-named stub is rejected without falling through. Launch CWD is
  irrelevant. Explicit `--monitor-script` remains available (test fixtures only
  outside production mode). `--monitor-default-test` proves installed/root/
  development layouts, foreign CWD, stub rejection and zero-child refusal; the
  packaged Workbench resolves the packaged `tools\run_desktop_probe.ps1` from
  `bin\` when launched from `C:\`.
- **Bounded non-activating dev driver**: `--monitored-job-test` (real mode, no fixture
  flag) verifies offline: preflight hash manifest, named-lease contention across two
  processes with different `--out`, witness gate refusal + parser (good / idle-fault /
  pin-mismatch / timeout), dry-run argv/flag/hash manifest of the real GPU job handler
  (nothing launched), and a real normal CPU adopt end-to-end.
- **Sole pre-live command contract (2026-12-04 fix)**: the split `--run-witness` +
  same-`--out` startup is REPLACED — a `--run-witness` writes into the `--out` that the
  startup then rejects as non-fresh, and its old argv (`-Workload Reconstruct
  -NoWorkload` without `-ReconstructArgs`) trips the pinned guard at
  tools/run_desktop_probe.ps1:264-265 before `-NoWorkload`. One bounded non-activating
  workflow entry instead, from a fresh `--out`, holding the global mutex, per stage
  witness-then-normal-job, no supplied model (12 unordered dev RGB only):

      arcmesh_workbench.exe --monitored-dev-run --out <fresh empty D: dir> ^
        --cli <bundle>\bin\arcmesh.exe ^
        --images E:\AI\ARCMesh\data\dtu-mvs-scan1-rect-w2dev\images ^
        --monitor-script <print-only stub .ps1> --job-stub <receipt stub .ps1>

  Offline default runs stub/dry only (print-only stub through real PowerShell -File
  transport; synthetic receipts only in this internal mode). A real later run requires
  explicit `--live --pins <pins.json>` with the exact immutable preflight hashes and the
  the approved pinned `tools\run_desktop_probe.ps1` as an explicit
  `--monitor-script`.
  The witness argv uses the monitor DEFAULT workload with `-NoWorkload` (never
  `-Workload Reconstruct`), so the pinned early guard cannot fire. No reusable
  self-asserted JSON witness admits actual GPU: admission is the in-session witness
  only (idle+recovery lanes healthy, owned exit, zero job members, <= 600 s), consumed
  after each monitored job. After simulated geometry the same driver runs the normal
  CPU adopt Texture/Preserve (explicit density 200) and verifies source mesh SHA +
  typed reopened GLB; then --reopen-dump / headless Blender validate_glb as before.
  Stage bounds: witness 360 s, Align 720 s, Reconstruct 1380 s, and the live CPU adopt
  stage uses a single explicit documented budget of 1200 s internal (propagated to the
  CLI as `--budget-seconds 1200`) plus a 1260 s external hard timeout on the owned
  Windows Job Object with verified zero-member drain (justified by standalone
  measurement cpu-cont-20261204T185439Z: 633.6 s on the real A770 mesh).
- **Verified development acceptance (2026-12-04)**: one opt-in 12-RGB A770 development run
  (`--monitored-dev-run --live`; workbench `238d2f00…`, pins `7cb5f75c…`) passed end to end,
  28/28 (`monitored-dev-run.json` sha `839cadf3…`): a fresh idle/recovery witness before EACH
  A770 stage, 12-photo Align (load 173.4 s) and geometry-only Reconstruct with scoped `--freeze`
  (load 28.3 s); all four raw monitor receipts show zero errors/timeouts/≥200 ms samples and
  clean phases, with owned zero job members after every stage. The in-workflow CPU adopt
  Texture/Preserve (internal 1200 s / external 1260 s; 638.6 s actual) recomputed no geometry
  (no depth/refine/consistency/fuse/extract stages; producer and adopt mesh both sha
  `a7c42efc…`). Published Preserve GLB sha `b2743293…` (6344292 bytes, 138660 vertices,
  126990 triangles, 0 inferred faces), 62.84% observed surface texels (0.628394; atlas layout
  coverage 0.5655), independently typed `--reopen-dump` (verified, GLB matches) and headless
  CPU Blender import (1 mesh, UVs, 847×847 texture). Stage times excluding witnesses
  ≈ 173 + 28 + 639 s. Real watertight export remains appropriately refused on unsupported
  meshes. Prior unsuccessful invocations are preserved. Evidence:
  `D:/ARCMesh/W4-workbench/ARCMesh-w4-workbench/live-run-20261204T195305Z/REPORT.md`.
  This single development fixture does NOT establish full release qualification or default
  promotion.

- **Validated CPU replay performance (2026-12-05)**: after integrating the compact-canvas
  atlas build (production `buildAtlasCompact` in `src/geometry/atlas.cpp`), one fresh CPU
  adopt replay was run inside a verified owned Windows Job Object (existing
  `cpu-cont-20261204T185439Z/joblaunch.exe`, hard 1260 s): receipt `exit_code 0`,
  `timed_out false`, `job_members_after 0`, `drained_to_zero true`, elapsed 26.8 s. This is
  a CPU replay adopt on the PREEXISTING A770-produced mesh (`a7c42efc�`,
  `live-run-20261204T195305Z/runs/stage-recon`), not a new live Workbench run and not a GPU
  run. Measured: atlas stage 22.55 s (was ~250 s of repeated charting), total 26.0 s (was
  ~639 s), bake 2.57 s, export 0.59 s; all eight artifacts byte-identical to the validated
  result (mesh `a7c42efc�`, atlas.json `3c96ef53�`, texture.amtex `af18683d�`, model.glb
  `b2743293�`, export.json `5611e052�`, audit `cac589a9�`, texture.json `db6aa59c�`,
  model.json `c67b0964�`). Evidence:
  `D:/ARCMesh/W4-workbench/ARCMesh-w4-workbench/atlas-compact-ownership-20261204T230811Z/`
  (`adopt-receipt.json`, `adopt.log`, `runs/adopt-owned-1/`); integration checks:
  `D:/ARCMesh/W4-workbench/ARCMesh-w4-workbench/atlas-compact-prod-20261204T230047Z/`.
