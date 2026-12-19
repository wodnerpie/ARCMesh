# W5 checkpoint pointer (data + plan live on D:)

Frozen cohort manifest, staged RGB/evaluation-only data, replay scripts and the
evaluator/readiness plan are under `D:/ARCMesh-w5-benchmark/`
(`manifest.json`, `w5_evaluator_readiness_plan.md`, `rgb/`, `evaluation-only/`, `.tools/`).

Cohort: DTU scan24, scan65, scan83 — 12 rectified light-3 views each (positions
1,5,…,45), scan truth + ObsMask/Plane + cal18 poses staged evaluation-only.
scan1/scan6, birdhouse, sphere, Dragon and the ETH3D fixture are excluded as
development cases. This cohort's six attempts are terminal and failed for
launcher reasons; see the execution record below. T034 stays paused.

Readiness follow-up (2026-12-02): evaluation-only rig TXT with exact RGB names,
corrected reference Sim(3), pinned binary hashes and a scoring rehearsal on
scan1/scan6 dev artifacts (all rows reproduce published scores) are under
`D:/ARCMesh-w5-readiness/` — plan v2: `w5_evaluator_readiness_plan_v2.md`,
scorecard: `rehearsal/rehearsal-scorecard.json` (PASS). The 94-file cohort
manifest is unchanged; no engine ran on the held-out cohort.

Appearance rehearsal (2026-12-02, scan1/scan6 dev only): bounded CPU 12-view GLBs
(RUN_EXIT_0) vs the pinned OpenMVS textured PLYs, rendered on 4 disjoint target views
under the common ObsMask region with one Sim(3) per arm — evidence and the measured
photometric blocker are in `D:/ARCMesh-w5-appearance-dev/APPEARANCE_REHEARSAL.md`
(summary: `rehearsal/appearance-summary.json`). Evaluator audit v2 at
`D:/ARCMesh-w5-appearance-dev/audit-v2/AUDIT-v2.md` adds bidirectional RGB
hash checks on both development objects and scores both arms on shared
hit pixels. It still imports the original screen-linear renderer.

Supervisor audit: the rehearsal rasterizer uses screen-linear UV and depth
interpolation. At a controlled tilted-triangle pixel it returned UV
`(0.25, 0.25)` and depth `3.5` instead of `(0.076923, 0.307692)` and
`2.461538`. The v2 test's selected samples miss the triangle, so its
value and occlusion assertions are skipped. The v2 output does not
isolate atlas color transfer. The native rehearsal arm uses rig input
and a reduced geometry/atlas profile. These appearance scores are diagnostic
only; the rehearsal does not establish a photometric ranking or a release
threshold.

Audit v3 fixes perspective-correct UV and depth interpolation. The
supervisor reran the [tilted triangle and occlusion fixtures](D:/ARCMesh-w5-appearance-dev/audit-v3/README.md);
both passed. The appearance scores still use the wrong OpenMVS PLY UV
origin. OpenMVS 2.4.0 [`Mesh::SavePLY`](https://github.com/cdcseacave/openMVS/blob/v2.4.0/libs/MVS/Mesh.cpp#L1583)
flips and normalizes its internal image-row coordinate for PLY export.
The [TextureMesh default](https://github.com/cdcseacave/openMVS/blob/v2.4.0/apps/TextureMesh/TextureMesh.cpp)
empty color is RGB `(255,127,39)`. On both reference atlases, **every**
triangle's centroid sampled this exact empty color when PLY `v` was
read as a top-down row; **none** did after conversion with `1-v`
(nearest texel, 318,403 and 309,600 faces). The color occupies
73.0% and 70.5% of the respective atlases, so counting non-black texels
does not measure how much mesh is textured. Fix and test the format
adapter before drawing any conclusion about exposure or color transfer.

Reference texture qualification: `D:/ARCMesh-w5-reference-texture-dev/SUMMARY.md`
and `COMMANDS.md`. Both DTU development meshes kept their vertex and face
payloads, and OpenMVS produced per-face UVs plus one 4096×4096 external PNG
per mesh. The supervisor verified the PNGs and their PLY references. No
held-out appearance score yet.

Reference geometry launcher v2: `D:/ARCMesh-w5-reference-preflight-v2/`
pins the CPU executables and bundled DLLs. Its 12 stubbed orchestration
checks passed, and its loaders verified the two existing development
meshes and exact camera-name/pose joins. A real CPU development replay
completed scan1 in 63 seconds with 12/12 exact names and a 299,014-face
mesh. The supervisor verified the mesh SHA and independently replayed
the DTU proxy: F@5 mm 0.82684, accuracy p90 17.71 mm. Mesh bytes differ
from the earlier same-profile run (F@5 0.82500), so freeze the profile
and report the actual run rather than assuming byte repeatability.
The development launcher deliberately refuses held-out scan paths; the
locked launcher must admit only manifest-matched RGB. Evidence:
`D:/ARCMesh-w5-reference-preflight-v2/REAL-RUN-QUALIFICATION.md`.

Native geometry preflight failed on development scan1. The first
monitored launch returned a device-discovery error with both lanes
healthy. The subsequent monitored launch with the oneAPI environment
loaded stopped after 12.22 seconds and published no camera model.
The [raw receipts](D:/ARCMesh-w5-native-preflight-candidate/dev-replay/REPORT.md)
record live stop reason `lane_coverage_lost:ui`, but the completed CSV
shows 122 UI samples with no timeout/error, a maximum 108 ms sample gap,
and 99.0% span. Graphics timed out at 7.45 seconds and produced no further
load or recovery sample. The [offline replay](D:/ARCMesh-w5-native-preflight-candidate/probe-audit/REPORT.md)
reproduced the reported UI reason with a modeled buffered log, and
reported the actual graphics timeout with immediate visibility. The
supervisor then ran an isolated CPU child through the real monitor I/O
functions: the buffered stream hid its timeout row until close; the
unbuffered stdout stream exposed it while the child was still running.
`tools/run_desktop_probe.ps1` now uses that unbuffered stream; all nine
health self-tests pass. Exact original flush timing and the underlying
graphics timeout cause remain unknown. The graphics failure
independently invalidates the run. The intervening
direct diagnostic bypassed the probe and timed out; it cannot establish
device selection or responsiveness and must not be repeated. The owned
worker is gone, reconstruction did not start, and the held-out native
run stays blocked.

Audit v4 (2026-12-02) fixed the OpenMVS PLY v-up adapter (reference v
converted exactly once with `1-v`; GLB v stays down) and half-texel-center
bilinear sampling. The shared-geometry development rerun gives reference
PSNR 6.92–12.17 dB across the eight novel views. These are engineering
diagnostics: the native arm is calibrated and downscaled, and the low
input-view score does not isolate a color-transfer cause.
`D:/ARCMesh-w5-appearance-dev/audit-v4/README.md` preserves the replay.

The v4 fields named texture support use absence of the OpenMVS orange
sentinel in both arms. This is not a measurement of observed texture.
The supervisor read the native runs' AMTX observation flags: actual
atlases are 1024×1024, with 45,220/75,924 and 44,606/72,474 observed
triangle texels, matching the bake receipts. Only 41,787/90,857 and
41,121/86,235 native face-centroid nearest texels are flagged observed.
These centroid counts are a diagnostic, not projected coverage. Use the
evidence from each format (OpenMVS zero-footprint UV faces, native AMTX
validity and gutter flags), and keep missing texture separate from
geometry and shared-pixel metrics.

Audit v5 measures each format separately: visible OpenMVS faces with
noncollapsed UVs are *texture-assigned*; native observation uses the
nearest texel's AMTX valid flag. The supervisor reran the occlusion and
valid-black fixture and checked both GLB atlases against their AMTX files:
every valid or gutter texel agrees at the same coordinate to within half
an sRGB byte after quantization. All ten PSNR/SSIM rows on joint geometry
match v4. Across the eight novel development views, the calibrated native
control has observed texture on 46.0–52.2% of the projected ObsMask
region; 74.8–77.3% of joint-geometry pixels have both a reference
texture assignment and a native observed nearest texel. These measures
do not establish comparable reference per-texel support or release
appearance. See `D:/ARCMesh-w5-appearance-dev/audit-v5/README.md`.

The supervisor matched all 12 RGB names and SHA-256 values per development
scan between the paced native qualification and the textured reference's
original input manifest. The same four light-3 targets (positions 2, 6, 10,
14) remain disjoint, and all eight target images and both OpenMVS appearance
artifact pairs rehashed correctly. The target manifest at
`D:/ARCMesh-w5-appearance-dev/target-rgb/manifest.json` has SHA-256
`220baf47b6a153bb14fd6c2ad21b3f44cbfb8dd9adcb7c8458da262a735dbc55`.
For the matched development comparison, retain the v5 400×300 renderer,
common projected ObsMask, and per-format support rules. Apply one
camera-center Sim(3) to each RGB-only arm before rendering.

W5 runner prototype: `D:/ARCMesh-w5-runner-candidate/` has a synthetic
executor and scorecard exercise. No real solver ran. The exercise did
copy actual held-out RGB files into its staging directories because the
staging code used a fixed cohort root instead of the synthetic manifest
root. The supervisor also reproduced two release-blocking failures:
`validate_lock` accepted empty tool/profile/scorer identities, and an
interrupt before the terminal receipt let the same row launch twice.
The next version needs a verified lock and an exclusive start record
before execution. Use only synthetic or development RGB, rig and truth
in runner exercises. The existing runner remains a prototype and may
not launch the held-out comparison.

W5 runner v2 (`D:/ARCMesh-w5-runner-v2/`) addresses the start-marker race
and uses synthetic RGB in its ten passing tests. It does not yet execute
the real adapters. Its score extraction looks for the wrong F@5 key
and ignores the thresholds; a saved passing dev report produced
`f5_mm=null` in the supervisor's check. Missing models can still reach
the scorer without a Sim(3), and the CLI replaces the fixed workspace with
the caller's path. V3 must close these issues before the lock.
The [reference adapter v3.1](D:/ARCMesh-w5-reference-lock-adapter-v3.1/RUNNER-V2-INTEGRATION.md)
adds canonical receipt rederivation and an exclusive workspace start.

Native recovery results: `D:/ARCMesh-w5-native-recovery/REPORT.md`.
Three idle controls passed; GPU matching on both tested binaries failed
the graphics lane during scan1 alignment. Traces place the failure in
matching after startup, but do not distinguish dispatch pressure from
upload or driver behavior. CPU alignment from RGB registered all 12
photos on both scans. A770 dense reconstruction on those CPU camera
models passed the monitor (406/406 and 324/323 load samples; zero
timeouts/errors) and reproduced the frozen meshes byte for byte
(p90 6.33/4.85 mm, recall@5 95.1%/95.4%). This qualifies a control,
not the required A770 alignment path. Test a matching-specific pacing
correction under the unchanged gates before locking the benchmark.

The matching pacing candidate then passed the full native geometry
development gate on both scans. `runTop1Paced` uses one in-flight launch,
a 10 ms sizing target, no floor subtraction, and an 8 ms yield after each
drain. The supervisor verified four healthy exact-worker probe receipts,
both 12-name joins, byte-identical camera files and mesh payloads, and
the unchanged DTU proxy scores. This is a joint pacing change; it does
not isolate which parameter caused the earlier graphics timeout.
Alignment wall times were 175.68/204.76 s. The [supervisor receipt](D:/ARCMesh-w5-native-pacing/receipts/supervisor-geometry-qualification.json)
pins worker `7877e978148df86eaf2bb8c24739b9725669a4fbcf834c9e39df544dc9602c0b`,
sampler, monitor, selected runtime files, stage arguments and evidence.
Receipt SHA-256:
`d85100e9b20c0032c65a1cde7acafd43bfe76a5c1887e4002153f6c1be396cc7`.
It qualifies the native geometry candidate on development data; the
runner's actual monitor integration and the held-out lock remain separate.

W5 runner v3 (`D:/ARCMesh-w5-runner-v3/`) corrects F@5 and recall extraction
and exercises the unchanged gates on saved development scores. It still
does not launch native jobs; the entry point selects one executor for both
arms. A supervisor replay also showed a scored reference receipt being
treated as missing after restart. Before locking, test executable adapters
through one coordinator with per-arm dispatch, real-shaped monitor receipts
and a scorecard that retains previous terminal rows and their adjudication.

Runner v4 (`D:/ARCMesh-w5-runner-v4/`) adds per-arm dispatch and retains a
scored reference across restart. Ten checks are recorded in the stub
report. The supervisor verified the actual monitor rejects the adapter's
`-SummaryPath` option before launching anything. Correct the adapter to
use `-RunRoot` and the matching workload-specific argument parameter;
bind the qualification gate to real passing development receipts rather
than a signed-off boolean and hash of arbitrary bytes. V4 is not approved
for held-out execution.

V4.1 adopted the actual PowerShell parameter list and validated the saved
receipt shape. The supervisor independently verified that a correctly
quoted inner command survives Windows PowerShell `-File` and decodes to
the exact tokens with two spaced paths. V4.1's own profile check still
accepted `--device invalid`; cancellation recorded `START` but returned
to a loop that could dispatch the next row. V4.2 needs an owned process
tree, exact profile/threshold binding and a clean stop before another
row can start. Keep the four real development receipts distinct from the
final six-row execution lock.

The v4.2 core passes all nine supervisor-replayed offline tests. A
separate check killed the actual launcher process and confirmed by
retained process handles that its bound PowerShell process and native
descendant both exited. The first core revision still accepted malformed
lane statistics and a qualification with no `BuildDir`; the coordinator
must reject both before creating any attempt marker. The supervisor
also rehashed all 151 files in the COLMAP/OpenMVS runtime manifest.

The v4.2 integration added the idle gate and strict receipt checks,
but its plan-only pass does not qualify execution. A supervisor replay
using a synthetic image and executor found that the new live entry
point sent an empty staging directory, wrote no terminal receipt, and
raised on an existing `START`. It also omitted scoring, and the six-row
plan reused the scan1 development paths verbatim for each native row.
The integration test recursively recreated the canonical run root;
it must be replaced with a fresh isolated fixture before rerunning
the suite. No held-out engine run was made.

The follow-up runner uses isolated workspaces for its tests. The
supervisor verified the canonical plan lock's SHA-256
`b30f499608027e7991b634dfae404ea9dd9d3bf619cf9e8fcce60f32e797a1e3`
and its admission against the development receipts. Synthetic rows
now exercise the native adapter through a PowerShell monitor stub,
with persisted scores and a restart control that rejects a changed
mesh. The production plan and these stub results cannot authorize
execution. The row worker's direct entry, ownership and real scorer
handoff still need development verification before the final lock.

The first scorer smoke test paired the saved native scan1 mesh with
the **reference** sparse model. Its exact-name join succeeded, but
the Sim(3) scale was 87.65 rather than the native model's 336.33,
yielding F@5 of zero and p90 of 324.49 mm. Retain that row as a
wrong-frame control. A valid rehearsal must replay the native mesh
with its own camera model and reproduce the qualified scores.

The corrected real scorer replay joined the 12 native cameras to the
development rig. The supervisor compared the complete report with the
qualification: only the absolute versus relative paths to the same truth
and rig directories differed. F@5 was 0.8440148, recall@5 was 95.1%, and
accuracy p90 was 6.3258 mm. This verifies development scoring; the
held-out lock remains plan-only.

The supervisor rehashed all 51 entries in the
`D:/ARCMesh-w5-runner-v4.2/final-lock-package-v2/final-lock-template-v2.json`
review package (`735375c2ee1530637d440f3bd344c664f92a4d148aaa7bf2389464fb958217a6`).
The template passes development qualification and refuses live admission.
The scorer's imported helper is now pinned. The scorer still uses a
literal 1,800-second timeout, and the native adapter uses the timeout
values under the qualified native profile; the similarly named
top-level fields are not authoritative. Treat this as a reviewed plan,
not an approved execution lock.

The CPU reference operator independently verified the v2 scan1 run:
the selected model and the mesh-frame model each contain 12 unique
camera records; their camera centers match exactly. The mesh hash
matches `result.json`, and the saved proxy score is F@5 0.82684 with
accuracy p90 17.71 mm. COLMAP and OpenMVS executable and runtime
identities match the v3.1 lock. v3.1 itself has only been exercised
offline. Its runner must let the launcher create the reference
workspace and retain any interrupted attempt without restarting it.

The next runner candidate applies explicit bounds of 7,200 s per row,
1,800 s for scoring, and 600/1,260 s for native Align/Reconstruct.
The supervisor reran its six offline checks and verified all 51
bound files. Its commands expand to distinct per-capture native model
and run paths. The current candidate remains plan-only: the launch
path does not yet verify the separate approval receipt described in
the plan.

The successor passed the detached-approval checks, including refusal
when the receipt is absent or points to a different lock. The
supervisor rehashed its 51 file bindings, checked the exact inventory
and revalidated all 59 native development checks before freezing the
geometry-only execution lock:
`D:/ARCMesh-w5-execution-20261203T153137Z/heldout-geometry-lock.json`,
SHA-256 `91954858dfc6051fe241f32fc82b40b3be178b626cf5f67cdf7d3e26e5921a8e`.
The detached receipt and exact argument arrays are in the same
directory. The CPU reference operator was given the reference arm
first; the native arm waits for its terminal rows and the sole A770
lease. Each arm gets one attempt per capture.

All three locked CPU reference rows stopped at `feature_extractor`,
exit 1, before a database was created. The raw COLMAP error requires
the database's parent directory to exist. The v3.1 launcher staged
all 12 RGBs per capture correctly but did not create its `colmap`
directory; the successful v2 development launcher did. The parent
runner's zero exit means it recorded the rows, not that any engine
passed. The supervisor verified all three raw errors and saved
`D:/ARCMesh-w5-execution-20261203T153137Z/reference-scorecard.json`.
Those attempts are consumed.

The three locked native attempts also failed. All used 12 RGB inputs
and stopped at Align with exit 1, zero registered images and zero
matching pairs. Neither probe lane reported a fault; no Reconstruct
stage or scoring ran. The raw worker logs say the selected Arc A770 was
unavailable. The supervisor independently replayed the wrapper's
`cmd.exe /c` environment initialization: it treated the unquoted path
as `C:\Program`, returned exit 1 and emitted no environment. The
wrapper ignored the exit and reported that oneAPI was loaded.
All six terminal receipts and exclusive start markers remain on disk.
The archived `D:/ARCMesh-w5-execution-20261203T153137Z/final-six-row-scorecard.json`
has SHA-256 `eef59d547d7b82c9c30f6fbc4a49944a02d3c1dd1dd64062cf915ac7c874dd90`.
The cohort provides no absolute or paired geometry result. Do not retry
its rows.

The first reference patch (v3.2) creates the database parent, but a
supervisor synthetic replay found that it still lacks `colmap/sparse`,
the directory passed to COLMAP's mapper. [COLMAP 4.2.1 requires the
directory itself](https://github.com/colmap/colmap/blob/4.2.1/src/colmap/exe/sfm.cc).
The printed v3.2 replay also points at consumed scan24 and is rejected.
Both launchers need an end-to-end real development replay from their
normal coordinator entry before a successor lock can be approved.
For that successor, the supervisor reproduced the metadata-only rule:
intersect the 80 active DTU evaluation scenes with the required archive
members and take the lowest three unused IDs. That yields scan2, scan3
and scan4. DTU also publishes rotated repeats outside the paper set, so
an arbitrary different scan ID alone does not establish physical
independence. Selection evidence:
`D:/ARCMesh-w5-followup-cohort/SELECTION-RECORD.md`.

The matched scan1 appearance rehearsal now uses the real RGB-only
Preserve gaps export and the same 12 source photos for both engines.
Its `D:/ARCMesh-w5-appearance-dev/release-scan1/` results are diagnostic.
The supervisor found that only 1,269 of 120,000 pixels in the reference
view-002 preview are nonblack. With the documented PLY UV conversion,
315,679 of 318,403 face centroids sample pure black in the stored PNG;
without the conversion every centroid samples the orange empty color.
The scene's twelve undistorted sources are 8-bit RGB, with at most
0.027% black in a regular sample. The texture payload is therefore the
next development-only control. Preserve the initial evaluation and
withhold the relative image scores until this is resolved.

The reference texture defect is now resolved and the appearance
re-run is fair. OpenMVS global+local seam leveling together produced an
atlas whose UVs did not match the stored image; a no-seam retexture
(both flags off) gives full centroid coverage with identical geometry
on both development scans. The unchanged common-protocol comparison
now puts reference at 14.5-16.5 dB / 0.41-0.57 SSIM and native at
14.7-16.1 dB / 0.40-0.54 SSIM: the earlier apparent native lead was an
artifact of the broken reference atlas. There is no appearance
advantage to claim on this evidence.

## Successor paired cohort result (scan2/3/4, frozen)

The corrected reference launcher passed a real paired development
gate on scan1 (reference through its sanctioned dev entry, native via
the repaired oneAPI entry). Reference F@5 0.8212 / recall 0.8373 /
p90 18.11 mm; native 0.8440 / 0.951 / 6.33 mm.

The successor cohort was then frozen metadata-first and run once per
arm and capture. Frozen source manifest
`D:/ARCMesh-w5-followup-cohort/staging/manifest.json`,
SHA-256 `357835cfb6033383b97b8b305929c43885dc00c8a39ced58aadbab970454bc0f`
(94 archive members, 362,171,510 bytes, every CRC/SHA verified). The
successor lock is
`D:/ARCMesh-w5-successor/successor-lock.json`, SHA-256
`55a8a1402857a9d4178d5055622386cfe5c8c811a5567d22022edc1c2f2210fa`,
with a new detached approval receipt
`85c7b0380893fa0dea2ce7e53ae56376b50b4218ad762092024633e84c687ea1`.
Native parameters, pacing, bounds and gates were unchanged.

| scan | reference F@5 / recall@5 / p90 mm | native F@5 / recall@5 / p90 mm |
|---|---|---|
| scan2 | 0.7794 / 0.6587 / 1.159 | 0.6098 / 0.5843 / 10.249 |
| scan3 | 0.8922 / 0.9083 / 6.316 | 0.8870 / 0.8903 / 5.306 |
| scan4 | 0.7601 / 0.6537 / 4.318 | 0.9247 / 0.8933 / 3.816 |

All six rows are terminal; no retries. **The release geometry gates do
not pass.** Native F@5 >= reference holds only on scan4; native
recall@5 is below 0.95 on all three scans; native p90 <= 10 mm holds on
scan3 and scan4 and fails on scan2 (10.249 mm). The result is honest:
the native pipeline is broadly at parity with CPU COLMAP+OpenMVS on
these twelve-view captures (better F@5 on two scans, worse on one) but
does not meet the absolute coverage bar. No gate, parameter or
threshold change is permitted from this outcome. Evidence:
`D:/ARCMesh-w5-successor/ws/scorecard.json` and the per-row receipts.
The next development work is coverage-focused on development data with
a newly frozen cohort for any release claim; T034 stays paused.

## Coverage investigation (development-only, after the successor result)

Diagnosis on the qualified development outputs: the recall shortfall is
not scene coverage. Failing truth points are seen by at least three
native views with valid depth, and every one of them has a weighted
surface voxel within 5 mm. They fall below the extraction weight gate
because soft-consistency abstentions dominate, and the field is then
carved free. The loss is at the fusion weight seam, not in the photos.

Tested levers, each opt-in with defaults unchanged:

| lever | dev result | verdict |
|---|---|---|
| `--extract-min-weight 0.8/0.5/0.3` | recall +0.9 to +2.5 pp; accuracy p90 6.4→9.9→16.8 mm; F@5 down at every value | rejected |
| `--consistency-soft-abstain-weight 0.5/0.7` | recall 0.9533 both scans (no movement) | rejected |
| `--planes 128` | scan1 recall 0.9507, scan6 0.9533 | rejected |
| `--sources-per-view 4` | scan1 0.9340, scan6 0.9620 | rejected |
| 16 views (density) | recall 0.9610, accuracy p90 11.5 mm, F@5 0.8267 | not sufficient |
| 24 views (density) | align exceeded the 900 s budget (276/276 pairs matched, no model) | unmeasured |

The classical pipeline saturates at recall@5 ≈0.95–0.96 on the
development scans regardless of the tested weighting, extraction,
sweep or density lever. The successor cohort's much lower recall on
harder objects (0.58–0.89) is consistent with the reference arm's own
0.66–0.91: twelve-view captures of these objects do not contain enough
surface evidence for either engine. Capture density is the only
direction that moved recall up, at an accuracy cost.

One engineering result is actionable: a pacing variant
(maximumSlices 8, yield 16 ms, one launch in flight, 10 ms target)
keeps dense monitored aligns inside the strict responsiveness gate.
With it, a 24-view align ran 900 s with a 140.7 ms graphics maximum
and zero lane timeouts, where production pacing faulted at 16 and 24
views with single 109–212 ms samples. The variant is a development
build only; its 12-view output parity against the qualified models is
being checked before any adoption. Dense captures also need a longer
align budget (the 24-view align exceeded 900 s in focal/BA rounds).

No release-quality geometry claim follows from this investigation.
The honest position is parity with the CPU reference on identical
photos, with absolute coverage set by capture density and object
difficulty; Preserve gaps remains the truthful export for sparse
captures. Any future release claim needs either a denser predeclared
protocol with the pacing and budget above, or a materially better
estimator; neither was available here.

Evidence: session scratchpad runs and score JSONs for the lever table;
pacing receipts `desktop-probe-20261203T230640Z-fcb795b0` (16-view),
`desktop-probe-20261203T231903Z-696f87a9` (24-view).

## Dense-24 successor result (scan5/9/10, frozen) — FAILED release geometry qualification

The frozen 24-view cohort (`D:/ARCMesh-w5-followup-cohort/staging-24/manifest.json`,
SHA-256 `d1a0e9415ec9a8acc82256ba4f9caa48a6c3f48259afd402f0e72d78e74552f3`,
24 rectified light-3 views at positions 1,3,…,47 per scan) was run once per
arm and capture under the v48 release-candidate coordinator
(`D:/ARCMesh-w5-release-candidate-dense24-opt/`). Execution lock
`freeze-v48/dense24-lock-v48.json` SHA-256
`3f8f3d48dbcc5a5dea4a7f07b20f3730f6a47e39e947bbea38a5a370cd3342d4`
(56 bindings), detached supervisor approval
`freeze-v48/dense24-approval-v48.json` SHA-256
`bc4a4ae6daf4d03a058ad5f056f072befe1af3e9dc667fde66663480c8eaa9d3`,
supervisor-verified dense qualification receipt SHA-256
`f5263c3e33aa7d572c7f9f77a743916d71e4dc89fd5ad7e9ff72bbdf5d0b544c`
(63/63 checks). Build optimization correction: this run used the optimized
dense worker `29f5c1eb34546b4db2321b19f9b2a33f942a9d5ab00eaaa1032bf59d08460089`
(sampler `e24a90f9…a769`, monitor `03693216…d9fb4`), superseding the earlier
`ab062d2c…` qualification evidence. Bounds 2400/1260 s align/reconstruct,
row 7200 s, scorer 1800 s; frozen gates unchanged (native F@5 ≥ reference,
recall@5 ≥ 0.95, p90 ≤ 10 mm).

| scan | reference F@5 / recall@5 / p90 mm | native F@5 / recall@5 / p90 mm | gates |
|---|---|---|---|
| scan5 | 0.92242 / 0.93133 / 3.721 | 0.90833 / 0.96033 / 12.198 | F<ref FAIL, recall PASS, p90 FAIL |
| scan9 | 0.89487 / 0.97767 / 11.435 | 0.21605 / 0.19600 / 19.633 | all three FAIL |
| scan10 | 0.96280 / 0.93233 / 1.136 | 0.97538 / 0.96467 / 2.412 | all PASS |

**Overall: FAIL** — the release requires all three native rows to pass all
gates; only scan10 does. All six rows are terminal and consumed
(one attempt per arm/capture, no retries; reference rows inherited from
predecessor lock `4385930a…`, not rerun). Scorecard:
`D:/ARCMesh-w5-successor-24/ws/scorecard.json` SHA-256
`32836d8075588a87771c166e6f8fbd0701b6447db02bb94d61ebd425122fff0b`.

Operational status is clean and separate from the quality failure: no
qualification or desktop-probe fault occurred. All 12 monitor summaries
(`ws/runs/<scan>/native/runroot-*/desktop-probe-*/summary.json`) record
worker exit 0, no timeout, no stop reason, sampler `e24a90f9…`; idle-only
gates show idle/recovery phases, loaded monitors idle/load/recovery, all
ui+graphics lanes healthy with zero timeouts/errors. The supervisor
independently rehashed the meshes and scores, reproduced each adjudication,
and checked the raw CSV status and both-phase lane records of all 12
summaries. Per-row receipts: `ws/receipts/<scan>/{reference,native}/`;
producer mesh/model: `ws/runs/<scan>/native/{mesh.ply,model}`; result record:
`D:/ARCMesh-w5-release-candidate-dense24-opt/freeze-v48/NATIVE-ARM-V48-RESULT.md`.

Scope separation: this closes the dense-24 **geometry** qualification only.
Appearance parity (v4/v5 development diagnostics, no release appearance
claim), workbench/watertight evaluation, and any learned-training scope are
unchanged and separate. No quality setting is prescribed and no parameter
was optimized from these held-out outcomes; per the frozen rules, no gate,
threshold or profile change is permitted from this result. T034/T036 stay
paused.
