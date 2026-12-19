# Release status — executive scorecard

**Updated:** 2026-12-17 (fourth assessment this day: actual interactive evidence recorded below
with its isolation failure; supersedes “interactive never witnessed” passages) · **HEAD:** `150833f`
(2026-11-29, “T033”) · **Tree:** dirty and supervisor-managed
(716 status entries observed 2026-12-17; workbench, launcher, CPU-acceleration patches and all
validation records below are uncommitted working-tree work). This assessment is read-only
inspection of current source and published repo records — no build, test, GPU run or new capture
was performed, so results are as recorded in the cited RESULT documents for their pinned binaries.

## Verdict

**Still not release-ready under the product’s own requirements — but closer to a usable personal
product than this morning.** The fragments have been joined into one product-shaped journey:
the workbench’s “Build from photos” drives the qualified `photos-v6` CLI to a published textured
GLB (or a named refusal), shown textured in the viewport and after reopen; a pinned launcher makes
that pair start from an ordinary desktop PATH (headless-verified); and the CPU-acceleration patches
are now integrated into the live tree with byte-identical output at 1.34× whole-workflow speed on
the matched pair. The corrected candidate handoff has landed (`--preset candidate` selects
that integrated binary `bb6b5370…4be77`, headless cooperation 12/12 re-verified, qualified
preset unchanged as default), and **same-tree pair acceptance has now landed**: a fresh
workbench+CLI pair built together from the current 411-file tree (supervisor-verified pins;
CLI `b72146cf…`, workbench `1f8adfbb…`) reproduces the pinned pair’s headless behaviours and
produces a GLB byte-identical to the qualified same-scene output, with a one-byte tamper
rejected. Actual interactive runs have now also been observed: both pinned presets drove the
real controls (picker, Build, reopen, tamper refusal) successfully on a regenerated 36-view
scene — **recorded as functional observations only**. Those runs used `SwitchDesktop`, which
switches the *active* Windows desktop, so the claimed non-visible isolation **failed**: this
is not safe unattended GUI qualification, it promotes nothing automatically, the automated
harness is being retired by its owner and must not be re-run or recommended, and no further
active-desktop testing should be done. None of this is real-world qualification: every
demonstration is synthetic work inside the v6 envelope, on a regenerated same scene.

Shortest honest summary: **the usable product is now a build-from-source, launcher-started,
workbench-fronted CPU tool for in-envelope captures, pending real-photo dev evidence and an
owner promotion/packaging decision (same-tree pair acceptance and interactive functional
observations are done, both within their stated limits; a normal manual launch by the owner
remains the only acceptable interactive confirmation — not the retired harness). 0 of 5
first-release workstreams is release-qualified (unchanged), the held-out W5 gate has already
failed twice, and the closed v9 experiment did not fix the coverage blocker.**

## Initial baseline (2026-12-17 morning) → verified progress since

The morning baseline was: three disagreeing journeys (CPU `photos` CLI, workbench that never
called it, legacy plain CLI); no trustworthy desktop startup (`0xC0000135` on an ordinary PATH);
synthetic-only v6 qualification; an acc17 speedup quoted against an experimental snapshot; W5
failed twice; 0/5 release-qualified. What has since been *verified* (not merely built):

| Progress (2026-12-17) | What is proven, exactly | Hard limits (do not over-claim) |
|---|---|---|
| **Workbench photos journey** ([RESULT](../07_validation/workbench-photos/RESULT.md)) | “Build from photos” button → owned job `arcmesh photos --device cpu --json` (no experimental flags, no device choice) → strict publication gate (`evaluatePhotosOutput`: policy `photos-v6` only, `surface-quality-v1`, CPU, no truth/calibration, artifact hashes, Preserve export) → textured GLB preview (`Viewport::loadGlb`, embedded PNG, perspective-correct UV) incl. reopen and a standalone GLB-only second process. Real run: fresh synthetic 36-view sphere, **27.2 min at 2 logical CPUs**, 36/36 aligned (auto-policy 2→36), envelope passed, 2 components / largest 0.9933 / boundary 64 / non-manifold 2, 11,260 tris, 740×740 embedded texture, GLB sha `26857670…2471` identical across `photos.json`/`export.json`/workbench/reopen/standalone test. Fast matrix 7/7, stub 12/12, real-CLI refusals 2/2. | **One** fresh synthetic 320px hash-texture sphere on a plain background. Real photos, ordinary backgrounds, flat/glossy/reflective and non-genus-0 objects remain outside and refuse by design. *That original run* paired a current-tree workbench with the Dec-16 qualified CLI (mixed-session — historical); the same-tree pair acceptance row below now closes that gap for the fresh pair. Preview is a bounded CPU rasterizer, not PBR. Folder-picker covered via the identical handler, not automated clicking. *(Interactive functional observations have since been recorded — see INTERACTIVE row; isolation failed there, so they are observations only.)* |
| **Trustworthy launcher** ([README](../07_validation/workbench-launch/README.md)) | `tools/workbench_launch/` pins workbench `7abe7514…8159` + qualified CLI `5323b6c8…01b3` by SHA-256 role, diagnoses the Intel/OpenCV DLL closure, and prepends the pinned oneAPI 2026.1 bin to the child env *before* process creation — fixing the `libmmd.dll` `0xC0000135` bare-launch failure. Headless clean-env verification **15/15, twice** (negative bare-path controls, refusal diagnoses, probe, byte-identical textured preview, GUI dry-run argv). | At that verification the GUI window itself was **not opened** (headless constraint); later interactive functional observations exist (INTERACTIVE row) but their `SwitchDesktop` isolation failed — not a qualification. Requires the pinned oneAPI install present + Python 3 for the scripts; it is a launcher, not an installer. `arcmesh doctor` deliberately not run. |
| **Corrected candidate preview** ([CORRECTED_CANDIDATE_PREVIEW](../07_validation/workbench-launch/CORRECTED_CANDIDATE_PREVIEW.md), supersedes the acc17 record) | `--preset candidate` now selects the corrected integrated CLI `bb6b5370…4be77` (immutable copy `D:/ARCMesh/cpu-accel-integration-20261217-v1/immutable/arcmesh.exe`); qualified default `5323b6c8…01b3` unchanged; the old acc17 binary `87e05826…` under the candidate preset is now a hard mismatch refusal, and cross-preset confusion refuses by role. Headless clean-env cooperation **12/12 PASS** (supervisor re-verified): strict closure with OpenCV resolved from the launcher's pinned bin (immutable dir has no adjacent `opencv_world4100.dll` — always launch via the launcher), probe true, published synthetic output (47 views, GLB `7a7c015b…c58`, 5,380 tris) audited by hash, textured preview, reopen accepted. Qualified preset re-verified **15/15** same day. | **Explicit preview selection ≠ promotion and ≠ default.** At that preview stage the candidate GUI window was not opened (headless); real-control functional observations followed later (INTERACTIVE row, isolation failed). No new reconstruction was run for the preview — publication/preview/reopen rest on the integration's published synthetic output audited read-only; speed/equivalence rest on the [CPU-acceleration RESULT](../07_validation/cpu-acceleration/RESULT.md) for this same binary, not re-measured by the preview. Same-tree pair acceptance has since landed as a *separate fresh pair* (next row) — it does not change this preset’s selection and is wired into no preset. |
| **Same-tree integrated pair acceptance** ([INTEGRATED_PAIR](../07_validation/workbench-photos/INTEGRATED_PAIR.md)) | Fresh workbench+CLI built together from the live tree (supervisor-verified **411/411 source pins** vs the 44/44 manifest; fresh CLI `b72146cf…513d3f89`, workbench `1f8adfbb…cf71479`, sizes identical to pinned pair). Headless: probe all-true, stub matrix 12/12, real-CLI refusal 2/2, probe-fixture 5/5, script 7/7, real success 3/3 — GLB **byte-identical** to the qualified same-scene output (sha `26857670…2471`, 11,260 tris, 740×740), **all five publication hashes verified**, standalone GLB preview + reopen identical, **one-byte tamper rejected** (`verified_present=false`). Cross-probes with pinned binaries all-true (with pinned OpenCV bin on PATH). | **Acceptance ≠ promotion, ≠ generalization.** Fresh pair is wired into **no launcher preset** (qualified default and candidate selection unchanged). Limits: (1) CLI hash diff vs pinned candidate includes **844 `.text` bytes** — attribution solely to metadata is **not established** (workbench diff 81 bytes is confined to metadata clusters); equivalence is behavioural, not byte-identity of binaries. (2) Runtime 23.2 vs 27.2 min is **not attributed solely to core allocation** (allocation/settings and code both differ) — no speedup claimed from this pair. (3) Input was a **regenerated same synthetic scene** — same-scene reproducibility, **not independent generalization**. Interactive GUI use remains unverified (all headless). |
| **Actual interactive GUI observations** ([INTERACTIVE](../07_validation/workbench-photos/INTERACTIVE.md)) | Both pinned launcher presets (qualified default `7abe7514…`+`5323b6c8…`; candidate `7abe7514…`+`bb6b5370…`) drove **real controls** on a regenerated 36-view synthetic scene: real `SendInput` clicks, real `IFileOpenDialog` picker (typed path + Enter + select, plus a cancel leg leaving state untouched), Build from photos (candidate 15.5 min, qualified 20.7 min), GUI reopen of the published output, and GUI reopen of a one-byte-tampered copy **refused at publication** on hash mismatch with the previous verified export left displayed; X-close clean (launcher exit 0). Both presets published the **same GLB byte-identical** (`26857670…2471`, 794,464 B, 11,260 tris, 99.9% coverage) as the handler-path runs; hashes independently re-hashed. Tiny 2-view negatives both refused through the GUI, at **different stages**: candidate at `align` (“no image pair passed geometric verification”), qualified at `capture-envelope` (“registered views 2 < minimum 24…”). Minor usability notes only (status-line truncation with full reason in inspector/`photos.json`, two-step picker confirmation, French-localized picker on this host, ETA permanently unknown). | **Functional observations only — isolation failed, no promotion.** The harness used `SetThreadDesktop` + **`SwitchDesktop`**, which switches the *active* Windows desktop to the isolated one during input bursts: the “genuinely isolated / user’s desktop never shown a window” claims in that record’s title/verdict are **superseded by this correction** — non-visible isolation did not hold, so this is **not safe unattended GUI qualification** (the candidate run even saw external foreground changes on the user desktop). Record only what was functionally observed (controls, publication, refusals, tamper rejection); do not cite the isolation mechanism as proven. **No automatic promotion** follows (qualified preset still sole default; candidate still explicit only; fresh pair still in no preset and never driven interactively). **No more active-desktop testing**: the `SwitchDesktop` harness is being retired by its owner — do not re-run it and do not recommend running it. Regenerated same synthetic scene only — not independent generalization, not real photos. |
| **Closed v9 decision** ([record](../07_validation/photos-reliable-geometry/README.md)) | `photos-v9` candidate (`--experimental-reliable-geometry`, opt-in) was put through fresh frozen confirmation (seeds 92001–92012, one attempt/arm). Verdict **`KEEP_QUALIFIED_PHOTOS_V6`**: no inaccurate candidate publishes; c1 (MAE 0.0177) and c3 (MAE 0.0369 vs v6 0.1728) publish accurately with geometry identical to v6; negatives refuse correctly; 44/44 on the frozen candidate build. Post-confirmation correction gates the guided-frontier PnP fallback behind explicit `--guided-frontier-pnp` (default off; verified in current source: `src/app/photos.cpp` adds it only inside the v9 branch, `src/app/align.cpp` defaults it false). | **Promotion blocked by coverage: 2/5 positives.** c2's accurate mesh refused by the frozen non-manifold clause (6 > 4, both arms); c4/c5 refuse at align in both arms. v9 is closed, not a pending promotion, and it did not close the W2 coverage blocker. Default remains v6 everywhere. |
| **Live CPU acceleration integrated** ([RESULT](../07_validation/cpu-acceleration/RESULT.md)) | Both accepted patches applied to the live tree (exactly 10 files, verified in current source incl. `src/geometry/dense_workers.h` used by `sweep.cpp`/`patchmatch.cpp`); guided-frontier gate preserved off on the default path. Full CPU regression **44/44** single pass. Matched fresh synthetic pairs vs the actual qualified v6 binary: 47-view success produces **byte-identical `model.glb`/`mesh.ply`** (205/212 files identical, 7 timing/path-only), 24-view refusal identical (`capture-envelope`, same metrics, no `run/` published). Speed vs v6: **whole-workflow 1.337×** (918→687 s), dense reconstruct **2.16×** internally, matching sub-stage ~3×, **alignment total unchanged**. Integrated exe `bb6b5370…4be77` — now also the explicit candidate-preset selection (row above). | **Integrated/selected ≠ promoted.** Launcher default remains qualified v6 `5323b6c8…` (`DEFAULT_PRESET="qualified"` in current launcher source); no confirmation study was run. Same-tree pair acceptance (row above) verifies a fresh rebuild behaviourally but is promotion-neutral: that pair is in no preset, its CLI differs from `bb6b5370…` by 844 `.text` bytes (metadata-only attribution not established), and its runtime delta is not attributed solely to allocation. Do **not** quote the acc17 1.87× (different, experimental basis) for the v6 comparison. Single pair per case, synthetic spheres only, no truth-accuracy claim; guided-PnP runtime evidence narrow (bridge found no island in these runs). |

## Scorecard — denominator unchanged

Denominator = the five first-release workstreams W1–W5 in [milestones](milestones.md#first-release-object-reconstruction-workstreams)
(how [requirements](../00_overview/requirements.md#first-release-requirements-and-candidates) defines
the release; G0–G10 experiment gates are explicitly not the release definition, so task/test counts
are not release percentages).

| # | Workstream | Release grade | Status after today's verified progress |
|---|---|---|---|
| W1 | Photos-only alignment, meaningful A770 acceleration | **Dev-only partial (unchanged)** | GPU matching speedup stands on opt-in dev profiles; the product journey below is CPU-only by design. No GPU-first production path exists. |
| W2 | Dense reconstruction from product poses | **Dev-only partial; release FAIL** | v9 closed without fixing coverage (2/5 positives). CPU acceleration improves speed, not coverage. Wide-baseline/sparse failure and the W5 verdict stand. |
| W3 | GLB export, observed/inferred separation | **Dev pass; real-mesh partial (unchanged)** | Preserve + textured preview now reach the user in the workbench; real-mesh watertight still refuses; GLB unitless. |
| W4 | Desktop workbench | **Dev pass on the product journey; not qualified** *(upgraded evidence, same grade)* | “Build from photos” is the unified front door; launcher cooperation headless-proven for both presets (qualified 15/15, corrected candidate 12/12), same-tree fresh-pair acceptance landed (411 pins, five publication hashes, tamper rejected), and both pinned presets functionally drove real GUI controls interactively (picker/Build/reopen/tamper refusal, identical GLB). Still: synthetic fixtures and a regenerated same scene only; the interactive runs’ `SwitchDesktop` isolation **failed** (active desktop switched) so they are functional observations only — no safe unattended GUI qualification, no automatic promotion; fresh pair in no preset and never driven interactively; no release qualification. |
| W5 | Locked held-out parity evidence | **FAIL (twice, unchanged)** | No new held-out run today; consumed cohorts remain terminal. The launcher/evaluator machinery being trustworthy does not move the quality verdict. |

**Quantification:** release-qualified **0/5**; development-demonstrated **4/5** (W1–W4). Today’s
progress merged the journeys, made startup trustworthy, landed same-tree pair acceptance, and
produced real-control interactive functional observations — it did not change any release grade,
because every new proof remains synthetic and (pair/interactive cases) a regenerated same scene
rather than independent generalization, and the interactive runs’ isolation failed.
Optional research
(T030–T036, G4–G10; T034 owner-paused, T036 open) remains excluded from this denominator.

## Current default — one product journey, plus expert paths

| Layer | What runs by default today | Pinned identity |
|---|---|---|
| **Product journey (new)** | `LaunchWorkbench.cmd` → workbench → “Build from photos” → qualified v6 CLI (`photos-v6`, CPU, Preserve, surface-quality gate) → textured GLB in viewport, reopenable. Refusals surface faithfully and never replace the displayed export. Real controls functionally observed via the (now retired) `SwitchDesktop` harness — observations only, isolation failed, no unattended qualification. | Workbench `7abe7514…8159` + CLI `5323b6c8…01b3` (launcher-qualified preset, the default) |
| **Explicit candidate preview (selected, not default)** | `--preset candidate` launcher → qualified workbench `7abe7514…8159` + corrected integrated CLI `bb6b5370…4be77` (immutable copy; OpenCV from pinned bin — launch only via the launcher, never by double-clicking the immutable exe). Headless cooperation 12/12 and real-control functional observations (same GLB/tamper behaviour as qualified); the superseded acc17 binary `87e05826…` is now a hard mismatch under this preset. | Opt-in only; qualified preset is the sole default; interactive observations ≠ promotion, isolation failed |
| **Same-tree accepted pair (not wired)** | Fresh workbench `1f8adfbb…cf71479` + CLI `b72146cf…513d3f89` built together from the live 411-file tree; headless acceptance passed (incl. five publication hashes, tamper rejection). **In no launcher preset** — running it needs the same launcher-constructed environment (oneAPI + pinned OpenCV bin); bare launch fails DLL resolution. No promotion; selecting it anywhere is the D3 decision. | Acceptance record only; interactive GUI unverified |
| **Expert/legacy (unchanged)** | Workbench expert Align/Mesh/Texture/Export buttons and plain `align`→`reconstruct` CLI retain their legacy defaults and opt-in flag profiles. They are no longer the front door, but they still exist; do not confuse their settings with the product journey’s. | Legacy byte-stable defaults |

Working journey today, precisely: *install oneAPI 2026.1 + Python 3 → run the pinned launcher
from `tools/workbench_launch/` (qualified preset by default; `--preset candidate` to select the
integrated CLI `bb6b5370…` explicitly) → open workbench → Photos… → Build from photos →
(in-envelope capture) textured unitless GLB in ~27 min at 2 CPUs for 36×320px, or a named
refusal.* Headless verification covers process loading, probing, publication audit, preview
rendering and reopen for both presets and for the same-tree fresh pair. Real GUI controls were
then functionally observed on both pinned presets (picker/Build/reopen/tamper) — but via
`SwitchDesktop`, which switched the active desktop, so that evidence is **functional
observations only, not safe unattended GUI qualification**, and the fresh pair was never
driven interactively. A normal manual launch by the owner remains the only acceptable
interactive confirmation; the automated harness must not be re-run (being retired).

## Missing or unverified against requirements (reassessed)

1. **A770-accelerated production path — still NOT MET.** The unified journey is CPU-only
   (`photos` rejects any non-CPU device). Requirements demand GPU-first production stages or a
   measured justification; that amendment/qualification decision (D2) is still owed.
2. **General small-object quality on real photos — still UNVERIFIED.** All of v6, the workbench
   journey, v9 and CPU acceleration are qualified/demonstrated on synthetic captures (now
   including fresh synth spheres). No real-photo capture inside (or outside) the envelope has
   been run through the product journey. Envelope remains: ≥36 photos/3 bands, compact opaque
   textured genus-0 object, plain background, fixed focal.
3. **Coverage — the technical blocker, now with a closed negative result.** v9's failure (2/5)
   proves the reliable-geometry candidate as built does not promote; W5's two failures stand.
   A materially better estimator or a denser/narrower predeclared protocol is still required
   for any parity claim — on a *new* frozen cohort.
4. **Promotion & packaging — now the near-term blockers (closer than this morning).** GPU-first
   aside: same-tree pair acceptance has landed (fresh pair, five hashes, tamper rejected) and
   the integrated binary is *selected* under the explicit candidate preset (headless 12/12) —
   but neither is the launcher default, the fresh pair is in no preset at all, and promotion is
   still an explicit owner decision (D3). Interactive functional observations now exist for
   both pinned presets, but their `SwitchDesktop` isolation failed — no safe unattended GUI
   qualification, no automatic promotion, and the fresh pair was never driven interactively;
   the tree is uncommitted; there is no installer (launcher
   scripts + pinned D:-path binaries + oneAPI/Python prerequisites); README/milestones/
   environment-lock still predate today's state.
5. **Desktop responsiveness per quality mode — partial.** CPU journeys don't contend for the
   display GPU, but there is still no long-run per-mode qualification of the default journey,
   and interactive observations do not substitute for it (flawed isolation, single synthetic
   scene, automated active-desktop testing now prohibited/retired).

## Stale or contradictory claims (still open, plus new traps)

- [README](../../README.md), [environment.lock.json](../../environment.lock.json) (2026-11-29,
  internally contradictory 25/25 vs 19/19 counts) and [milestones](milestones.md) (2026-12-08) all
  predate the workbench journey, launcher, v9 closure and CPU integration. This file is currently
  the only place they are reconciled.
- **Do not quote “1.87×”** for CPU acceleration vs qualified v6 — that was the acc17 experimental
  basis. Correct matched figures: 1.337× whole-workflow, 2.16× dense, ~1.0× alignment total.
- **Do not call the candidate preview “the candidate release,” and do not cite its old
  selection.** `--preset candidate` now selects the corrected integrated binary `bb6b5370…`
  (explicit opt-in, headless 12/12); the earlier acc17 binary `87e05826…` is superseded and is a
  hard mismatch refusal under the candidate preset today ([CANDIDATE_PREVIEW](../07_validation/workbench-launch/CANDIDATE_PREVIEW.md)
  is history only). Selection ≠ promotion: the qualified preset is still the only default.
- **Headless ≠ interactive ≠ qualified, and interactive ≠ real-world.** 15/15, 12/12 and the
  same-tree pair acceptance prove clean-env loading, probing, audit, preview and reopen.
  Real-control interactive observations now exist for both pinned presets — but they were
  obtained by `SwitchDesktop`-switching the **active** desktop, so that evidence is functional
  observations only (see next bullet), not a witnessed unattended-safe desktop session, and
  not a single real photo. The fresh pair was never driven interactively.
- **Interactive isolation trap — do not cite [INTERACTIVE](../07_validation/workbench-photos/INTERACTIVE.md)
  at face value.** Its title/verdict claim a “genuinely isolated desktop” where “the user’s
  desktop was never shown a window.” That is superseded: `SetThreadDesktop` + `SwitchDesktop`
  makes the isolated desktop the **active** desktop during input bursts, so non-visible
  isolation **failed**. Keep only the functional results (real picker/Build/reopen/tamper
  behaviour, identical GLB, differing tiny-negative stages, clean X-close). The automated
  harness is **being retired by its owner**: do not re-run it, do not recommend running it,
  and do no more automated active-desktop testing. No automatic promotion follows from these
  observations.
- **Pair-acceptance attribution traps.** (a) CLI hash diff vs the pinned candidate includes
  **844 `.text` bytes** — attribution solely to build metadata is **not established** (only the
  workbench’s 81-byte diff is confined to metadata clusters); do not call the host code
  byte-identical. (b) The 23.2 vs 27.2 min runtime difference **cannot be attributed solely to
  core allocation** (allocation/settings and code both changed) — claim no speedup from that
  pair. (c) GLB identity was on a **regenerated same synthetic scene** — same-scene
  reproducibility, **not independent generalization**. (d) The fresh pair (`b72146cf…`/`1f8adfbb…`)
  is in **no launcher preset** — acceptance ≠ selection ≠ promotion.
- **Do not present v9 as pending or guided-frontier as default.** Verdict is closed
  (`KEEP_QUALIFIED_PHOTOS_V6`); the guided fallback is gated off by default in current source.
- **Do not mislabel the workbench demo as real-world qualified.** The original demo was a
  verified *local preview journey* on one synthetic sphere with a mixed-session CLI pin; the
  same-tree pair acceptance closes the mixed-session gap headlessly on a regenerated same
  scene, and interactive functional observations (flawed isolation) now exist for the pinned
  presets — still not real-world qualification, and not safe unattended GUI qualification.

## Shortest path to the user's usable product

Reassessed after today's progress, in dependency order. The corrected candidate handoff
(candidate preset selects `bb6b5370…`, headless 12/12), same-tree pair acceptance (fresh pair
`b72146cf…`/`1f8adfbb…`, five publication hashes verified, tamper rejected) and real-control
interactive functional observations (both pinned presets; `SwitchDesktop` isolation failed)
have all landed; the qualified default is unchanged throughout. No step below treats headless
or flawed-isolation interactive evidence as real-world qualification, and **no step recommends
running the retired automated harness**.

1. **Normal manual use by the owner (minutes; not automated testing).** Open the workbench the
   ordinary way (`LaunchWorkbench.cmd` on the user’s own desktop, as normal use — not a
   `SwitchDesktop` test run), pick a small *synthetic or in-envelope* photo set, run “Build
   from photos,” confirm textured viewport + reopen. This remains the only acceptable
   interactive confirmation. Do **not** re-run the automated isolated-GUI harness: it switches
   the active desktop, its isolation claim failed, and it is being retired by its owner. No
   more automated active-desktop testing.
2. **CPU-acceleration promotion decision (owner/supervisor).** Same-tree pair acceptance is
   done (headless, same-scene — see its attribution limits: 844 `.text` bytes, confounded
   runtime, regenerated same scene). The remaining decision is whether a same-tree pair
   replaces a current pin as launcher default: the candidate-preset binary `bb6b5370…`, the
   fresh pair `b72146cf…`/`1f8adfbb…` (currently in no preset), or keep qualified
   `5323b6c8…` as default. Promotion is a named decision after step 1 (normal manual use),
   not a side-effect of acceptance, selection, or the interactive functional observations —
   and it must not be gated on re-running the retired `SwitchDesktop` harness.
3. **Real-photo dev captures inside the envelope.** Run ordinary real cameras/backgrounds through
   the product journey (refusals recorded honestly). This is the first evidence that speaks to
   the user's actual use; until it exists, every qualification words itself “synthetic.”
4. **Clean candidate & distribution decision.** Commit the integrated tree, regenerate lock/README/
   milestones against it, bump version from 0.1.0, and decide: pinned-launcher distribution
   (oneAPI + Python prerequisites, D:-path pins replaced by package-relative pins) vs a real
   installer (Route A below).
5. **Full written-requirements release (only if D1 chooses it).** GPU-first qualification or
   formal amendment, coverage fix on dev data (v9 closed — new approach needed), then a *new*
   frozen held-out cohort. This remains the long pole and no date is defensible yet.

**Route A (recommended shortest usable product):** steps 1–4 with the scope explicitly amended to
the proven envelope (CPU workflow, Preserve-only, unitless, in-envelope captures). **Route B:**
steps 1–5 as written in requirements. The difference is D1, not engineering effort guesswork.

## Stop conditions

- **Consumed cohorts and the v9 confirmation are terminal.** No retuning/re-runs on scan24/65/83,
  scan2/3/4, scan5/9/10, or seeds 92001–92012 to manufacture a pass.
- **No silent promotion:** candidate-preset selection (`bb6b5370…`, 12/12 headless) ≠ default;
  same-tree pair acceptance (`b72146cf…`/`1f8adfbb…`, in no preset) ≠ selection ≠ promotion;
  interactive functional observations (real controls, identical GLB, tamper refusal) ≠ automatic
  promotion and ≠ safe unattended GUI qualification; v9 ≠ pending (closed `KEEP_V6`).
  Pair acceptance claims stop at its boundaries: no metadata-only CLI attribution (844 `.text`
  bytes differ), no allocation-only runtime attribution, no generalization from a regenerated
  same synthetic scene.
- **No more automated active-desktop testing.** The `SwitchDesktop` isolated-GUI harness switched
  the active desktop (isolation failed) and is being retired by its owner: do not re-run it, do
  not recommend running it, and do not treat re-running it as a promotion gate. Interactive
  confirmation, if wanted, is normal manual use by the owner (step 1) only.
- **Desktop lane timeout/coverage loss stops GPU workers** (existing contract); a lost lane voids
  a release run regardless of mesh quality.
- **Envelope/alignment refusals are results.** Repeated real-photo refusals inside the claimed
  envelope mean narrow the claim (Route A) or fix guidance/algorithm — never relabel.
- **Watertight refusal on unsupported real meshes is correct.** Ship Preserve-only there.

## Decisions requiring the owner

| # | Decision | Why it blocks now |
|---|---|---|
| D1 | **Ship definition:** Route A (narrow CPU v0.1 via the new workbench journey) vs Route B (hold until GPU-first + held-out parity)? | Everything freezes against this. The journey now exists; its scope label is the decision. |
| D2 | **GPU-first:** amend the requirement for the measured CPU journey, or qualify a GPU production path? | Written requirement still contradicts the shipped journey. |
| D3 | **Promote CPU acceleration:** replace the qualified pin as launcher default with the candidate binary (`bb6b5370…`), the same-tree fresh pair (`b72146cf…`/`1f8adfbb…`, currently in no preset), or keep qualified? | Same-tree acceptance has landed (411 pins, five hashes, tamper rejected) within its limits (844 `.text` bytes; confounded runtime; same-scene only), and real-control interactive functional observations exist for both pinned presets — but with failed `SwitchDesktop` isolation. Promotion remains a named owner decision after normal manual use (step 1); it is **not** automatic from those observations and must not be gated on re-running the retired harness. |
| D4 | **Watertight & scale:** Preserve-only + unitless for v1, or require real watertight success / metric scale? | Sets W3 exit criteria and capture guidance. |
| D5 | **Next held-out cohort (Route B only):** dataset, density/protocol, gates reaffirmed or refrozen on dev data. | v9 closed; W5 cohorts consumed. |
| D6 | **Distribution:** pinned launcher scripts as the v1 vehicle (oneAPI+Python prerequisites), or invest in packaging/installer first? | Determines step 4; today “launchable” ≠ “installable.” |

## Evidence index

- Today’s progress: [workbench-photos RESULT](../07_validation/workbench-photos/RESULT.md) · [same-tree integrated pair acceptance](../07_validation/workbench-photos/INTEGRATED_PAIR.md) · [interactive functional observations (isolation failed; harness retired — do not run)](../07_validation/workbench-photos/INTERACTIVE.md) · [workbench-launch README](../07_validation/workbench-launch/README.md) · [corrected candidate preview (current; acc17 record superseded)](../07_validation/workbench-launch/CORRECTED_CANDIDATE_PREVIEW.md) · [superseded acc17 preview (history)](../07_validation/workbench-launch/CANDIDATE_PREVIEW.md) · [v9 closed record](../07_validation/photos-reliable-geometry/README.md) · [CPU acceleration RESULT](../07_validation/cpu-acceleration/RESULT.md) + [README](../07_validation/cpu-acceleration/README.md)
- Current default journey in source: [`src/workbench/main.cpp`](../../src/workbench/main.cpp) (“Build from photos”, `evaluatePhotosOutput`) · [`src/workbench/viewport.cpp`](../../src/workbench/viewport.cpp) (`loadGlb`) · [`src/app/photos.cpp`](../../src/app/photos.cpp) (v6 default; v9 opt-in; guided-frontier gated) · [`tools/workbench_launch/arcmesh_launch.py`](../../tools/workbench_launch/arcmesh_launch.py) + [launcher README](../../tools/workbench_launch/README.md) (`DEFAULT_PRESET="qualified"`; candidate pin `bb6b5370…` immutable copy, OpenCV from pinned bin)
- Requirements & prior gates: [requirements](../00_overview/requirements.md) · [milestones](milestones.md) · [decisions](../00_overview/decisions.md) · [metrics protocol](../07_validation/metrics.md#object-release-comparison-against-the-local-reference) · [W5 checkpoint](w5_object_benchmark_checkpoint.md) · [photos workflow](../05_surface/photos_cpu_workflow.md)
- Build: [CMakeLists.txt](../../CMakeLists.txt) (v0.1.0, no install rules) · [CMakePresets.json](../../CMakePresets.json) · [environment.lock.json](../../environment.lock.json) (2026-11-29, stale vs tree)
