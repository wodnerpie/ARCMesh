# PLAN — shipped-binary acceptance (`arcmesh` executable, CPU only)

## Mission

Prove that the shipped `arcmesh` application binary — executed from its own
command line, the way a user runs it — produces correct, trustworthy results,
and fix what that proof exposes. All prior validation drove library entry
points from purpose-built probes; the binary itself has never been the
acceptance subject. Recent production fixes (GLB index widths / reserved
values, localised normal repair at the export seam, whole-primitive winding
validation, capacity-refusal propagation, within-chart UV-overlap
elimination, atlas/bake cost work) must be shown to be wired correctly
through argument parsing, stage orchestration, cache/fingerprint
invalidation, manifest/sidecar publication, exit codes, refusal paths and
reported numbers.

## Hard constraints (restated as operating rules)

- CPU only. No command that needs the Arc GPU is executed. Before any
  command is run, its path is verified in source to be CPU-only (or to
  refuse before any device code). GPU-requiring paths (`doctor`, `bench`,
  `soak`, `--device gpu` execution) are stopped at the boundary and
  reported, never run.
- Inputs only: the retained W66-diag-20261212 synthetic development PLYs
  (ordinary SHA-256 `617cf2fa…`, thin-gap `abdf296e…`), analytic shapes the
  binary generates itself (`extract`, `texture --shape`, `synth-capture`),
  and synthetic fixtures this harness generates. No real / consumed /
  closed captures, no W5, no reserved/blind material, no W29 capture data.
- No installs/downloads, no commits/pushes, nothing deleted (failed
  attempts retained as evidence), no GPU lease.
- Parked verdicts stand (interpolation kernels, source-view suppression,
  area-weighted normal fallback); no frozen gate is weakened to make the
  binary look good. Gates that do not apply to a case are declared N/A
  with the reason, not silently dropped.
- Production edits only where evidence supports them: minimal, reviewable,
  each with a regression that fails without the fix. Prior dirty files are
  others' work and are not reverted or reformatted.

## Method

Build a fresh `arcmesh` binary from the current tree (Ninja +
`icx-cl`, RelWithDebInfo, oneAPI 2026.1) into the evidence root, hash it,
and drive only that executable. Every case checks what a user actually
receives — output files, sidecar JSON, manifest, exit code, stdout/stderr
numbers — and every number is re-derived independently in Python (stdlib
only: PLY/GLB/PNG parsers written for this harness) rather than trusting
the binary's own arithmetic. Determinism is checked by repeating the
flagship case from a clean state and comparing hashes.

### Cases

1. **CLI surface and parse refusals** (no device code reachable):
   `--help`, `--version`, unknown command, unknown option, missing mode,
   mixed analytic+reconstruction texture modes, `--views all`,
   resolution/shape refusals, `synth-capture` existing-out refusal,
   `--device gpu` parse refusals (`texture`, `reconstruct
   --adopt-geometry`) proving the GPU boundary refuses before execution.
2. **Analytic extract** (`extract --shape sphere|box|torus`): exit code,
   JSON parse, PLY independently audited (counts, topology, signed volume
   vs analytic volume, distance-to-surface error vs the reported numbers,
   file-size accounting).
3. **Analytic texture** (`texture --shape … --synthetic-views N`):
   GLB independently audited (container, accessors, POSITION min/max in
   float32 round-trip terms, index width rule vs max referenced index,
   reserved-value absence, unit normals, UV range, whole-primitive
   winding-vs-normals scan, embedded PNG structure/decodability).
   Reported mesh/atlas/bake/GLB numbers cross-checked against the audit.
4. **Synthetic capture + full reconstruct** (`synth-capture` sphere, then
   `reconstruct --device cpu … --freeze baseline.json`): stage graph
   statuses, every declared artifact present, manifest artifact hashes
   re-derived, `export.json` GLB hash/bytes/counts re-derived, `audit.json`
   topology/volume/bounds recomputed from `mesh.ply`, GLB geometry tied
   back to `mesh.ply` positions, freeze baseline tied to mesh/audit/view
   hashes, sphere-accuracy numbers (distance to unit sphere, volume).
   Texture metrics (`texture.json`) cross-checked against the frozen
   W67/W68 gates where they apply (coverage ≥ 0.99, leakage 0, sharpness
   ≥ 0.80, seam mean ≤ 0.08, distortion ≤ 0.25, volume rel. err ≤ 0.07,
   normal err < 0.001, winding agreement ≥ 0.999).
5. **Texture from a reconstruction capture** (`texture --model …` CPU
   sweep path on the same synthetic capture): held-out PSNR/SSIM/MAE
   cross-checked against the frozen gates (≥ 30 dB / ≥ 0.95 / ≤ 0.03)
   where a held-out view exists.
6. **Second run / cache behaviour**: identical re-run (all stages skipped,
   artifacts byte-identical); a fingerprint-changing option re-run (only
   the affected stages re-run; upstream skipped; GLB returns to the
   original hash when the option is restored); a corrupted cached
   `model.glb` (export pair invalidated and re-exported, prior pair never
   trusted blindly).
7. **Corrupted-input refusals**: corrupted producer mesh for
   `--adopt-geometry` (hash mismatch; no destination publication);
   corrupted image bytes for `texture --model` (nonzero exit, no GLB);
   truncated COLMAP model for `reconstruct` (preflight refusal before any
   run artifact).
8. **W66 PLY adoption through the shipped binary**: each retained W66 PLY
   packaged — by this harness, disclosed — as a synthetic producer run
   (`mesh.ply` byte copy, independently computed `audit.json`, manifest
   with completed extract/audit records, baseline taking comparability/
   views/digests from a genuine `--freeze` of the consumer capture and
   mesh/audit fields from the W66 mesh). Then
   `reconstruct --adopt-geometry … --texels-per-unit N --device cpu`:
   destination `mesh.ply` must be byte-identical to the W66 PLY
   (hashes `617cf2fa…` / `abdf296e…`), `geometry_source.json` hashes must
   match the producer evidence, and the GLB must pass the full structural
   audit — including the index-width rule on the 75,959-vertex thin-gap
   mesh (atlas-duplicated vertices must force uint32 indices with no
   reserved value). Texture-fidelity gates are declared N/A here: the
   consumer cameras are the binary's own unit-sphere rig, not cameras of
   the W66 fields, so colour coverage measures fixture mismatch, not
   product quality. Structural/winding/normal gates still apply.
9. **Native suites**: the CPU-labelled CTest suites relevant to the
   exercised seams (geometry, atlas, bake, glb, raster, marching cubes,
   mesh orient, surface export, pipeline, reconstruct budget/reuse,
   atlas record, image CLI, colmap) run green. GPU-labelled suites are
   not run (GPU constraint).

## Acceptance bar

- Harness exits 0 only if every applicable gate passes; precondition
  failures (missing binary, W66 hash mismatch) fail closed before any
  subprocess launch.
- Every defect found is either fixed with a regression that fails without
  the fix, or reported in RESULT.md with exact reproduction and why it
  was left alone.
- All evidence under `D:/ARCMesh/app-binary-acceptance-20261213/` with an
  LF `SHA256SUMS` that verifies from a fresh process after the tools exit.

## Homes

- Tools: `tools/app_binary_acceptance/run_acceptance.py`
- Docs: this file and `RESULT.md` beside it
- Evidence: `D:/ARCMesh/app-binary-acceptance-20261213/`
