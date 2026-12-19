# Development pilot: compare ARC Mesh and RealityCapture on Chocolate Dragon

Historical: the RealityScan camera comparison is preserved. Its Normal mesh run
failed on the A770. See the [replacement reference spec](metashape_object_baseline_spec.md)
for active development and release comparisons.

## Outcome

Own the first same-photo development comparison using the owner's `Test du dragon`
RealityCapture project as the starting point. Produce a frozen input manifest and
replayable ARC Mesh and RealityCapture results, or the largest verified portion and
the exact missing reference dependency. This pilot informs the release protocol;
it is not a held-out test or a claim of parity.

## Inputs and constraints

- Read [the comparison protocol](../07_validation/metrics.md#object-release-comparison-against-the-local-reference),
  [the W1 acceleration evidence](w1_a770_alignment_spec.md#repeated-same-binary-timing-result),
  and the photos-only results in [W2 object baseline](../07_validation/w2_object_baseline.md).
- Source projects are in `H:\Reality Capture pers`. Preserve every `.rcproj` and
  companion `.dat` file in place. `Test du dragon.rcproj` is RealityCapture
  1.2.0.17385 and lists 269 JPEGs. Recovery uses the publisher's archives and exact
  matching filenames, not images extracted from the project. Verify staging through
  `data/realitycapture-personal/dragon/manifest.json`; sibling `handmade` has 311
  project JPEGs and is a possible separate follow-up. `cadastre` is aerial and
  outside the object pilot. `Manette` and `Papa` frames were not found.
- ARC Mesh currently accepts at most 64 photos per alignment. An old full-project
  mesh may be useful for visual context, but quantitative comparison requires both
  tools to consume the same frozen subset. Recovery checks publisher identity and
  file bytes; historic local copies cannot be independently byte-compared.
- Do not install tools, change system settings, or claim that this A770 can run
  RealityCapture reconstruction without evidence. If a local reference application
  is available, make a fresh project under an owned output directory and record its
  version, hardware, and settings. Do not send project data off this machine.

## Work and evidence

1. Pick a deterministic overlap-preserving subset of up to 64 photos using only
   the RGB and capture metadata available to both tools. Record the selection rule,
   SHA-256, given filenames, dimensions, and image list before inspecting either
   output. If necessary, inspect capture coverage to avoid missing a side; don't
   choose images based on either application's result. Keep the recovered files
   intact and share one immutable byte set between the two runs.
2. Freeze settings and execute the normal native ARC Mesh alignment and dense path,
   keeping the verified W1 RGB-only policy as the baseline. Record the useful W2
   geometry/coverage tradeoff rather than assuming soft consistency is a release
   default; the DTU runs improved the outlier tail but missed recall. Use fresh run
   directories, actual worker markers, and imports to verify artifacts. Obtain
   comparable RealityCapture cameras and mesh on the exact same subset if local
   hardware permits. If it does not, return an import-ready photo list and replayable
   reference-run instructions, with the exact missing capability and whether an
   existing full-set reference mesh can be exported without recomputing it.
3. If both same-subset outputs exist, compare registrations and one global
   camera-derived similarity fit; report camera agreement, bidirectional surface
   agreement, mesh detail/topology, and comparable appearance if available.
   Record stage and wall times with hardware disclosed. Report failures as results.
   Without a separate physical scan, surface agreement does not establish accuracy.

Save the brief, input manifest, commands, configurations, output paths, and one
consolidated report under a fresh `runs/rc-dragon-pilot-*` directory. Use one owned
A770 workload at a time under both desktop probe lanes, stop on timeout/error/loss,
and keep all Windows safeguards. No changes to W1/W2 production defaults, further
delegation, background shells, publication, commits, or pushes. T034 remains paused.

## RealityScan reference follow-up

The ARC Mesh arm is complete; see `runs/rc-dragon-pilot-1548/REPORT.md`. The
final immutable subset is `runs/rc-dragon-pilot-1548/images/` (32 JPEGs, pinned
by `manifest-frozen.json`), including `DSC_1498.jpg`, which ARC Mesh attempted
and did not register. Do not mix in photos from the superseded subset.

RealityScan 2.2.0.119430.RS is now installed and verified at
`F:\Downloads\RealityScan\RealityScan_2.2\RealityScan.exe`
(`runs/rc-install-20261201/INSTALL-STATUS.md`). Only the dedicated DeepSeek
OpenCode Go session operates it. Use the documented CLI first and save
alignment and registration before attempting the monitored Normal mesh.
Preserve registration evidence if local reconstruction is unavailable.

Use the exported mesh and cameras in a documented common coordinate frame.
Count all attempted views and components, fit one positive-scale camera-center
Sim(3) on common views, and use that fit for both ARC Mesh meshes. Report each
directed surface-distance distribution separately using area-weighted samples
and compare topology without relabeling missing surface as improvement. No
mesh-based refit or post-hoc crop; no assertion of physical accuracy.
