# Release review — textured-background subject reconstruction (2026-12-15)

**Keep the shipped `photos-v2` workflow as the default. Do not promote the
`photos-v4` candidate.** The candidate remains available only through the explicit
experimental flag:

```bat
arcmesh photos --images <photos> --output <fresh-output> --device cpu --json ^
  --experimental-subject-isolation
```

The pre-registered [confirmation plan](PLAN.md) required all three fresh positives
(clean c1, textured-background cushion c2, textured-background drift egg c3) to pass
every unchanged frozen gate clause, completeness/audit clause and non-gate
surface-detail diagnostic. On the fresh frozen confirmation (seeds 24001–24052, one
attempt per arm/capture, no retries/tuning):

- **c1 clean sphere (A1) qualified** every clause: 36/36, symmetric mean/p95
  0.0105/0.0224, 1 component, volume +0.14%, colour MAE 0.0294, textured recall 0.999,
  detail correlation 0.812 / amplitude 0.902 / contrast 0.964, 22 boundary edges,
  0 non-manifold, `inferredFaces=0`, `metric=false`.
- **c3 textured-background drift egg (A1) qualified** every clause: 36/36, symmetric
  mean/p95 0.0101/0.0210, 1 component, volume +0.08%, colour MAE 0.0428, recall 0.998,
  detail correlation 0.673 / amplitude 0.970 / contrast 0.980, 7 boundary edges,
  0 non-manifold.
- **c2 textured-background cushion (A1) was refused at `surface-quality`**: 36/36
  aligned and the rejected diagnostic passed the frozen gate/detail diagnostics, but the
  fused preserve mesh had **8 non-manifold edges > the frozen limit of 4** (4 components,
  largest fraction 0.972, 5 boundary edges). No `run/` was published; the failed surface
  is retained under `rejected-run/`. Criterion 1 therefore failed and no retry or tuning
  was performed on confirmation.
- **All three negatives refused with no published mesh**: n1 near-flat and n2 pastel
  refused at `align` (no verified pair); n3 world-fixed textured room refused at
  `subject-isolation` before any dense run, preventing room/background publication.
- **Shipped v2 comparator (A0)** published and passed every frozen gate clause on c1
  (sym 0.0105/0.0217, MAE 0.0311, detail corr 0.749, 11 boundary edges), while refusing
  c2 at `align` (no verified pair) and c3 at `capture-envelope` (covering radius 179.75°).
  This measures the textured-background gain and confirms clean behavior is preserved;
  runtime on c1 was 1,075.6 s candidate vs 985.4 s v2 (~9% slower in this attempt).
- **Tests**: full `ctest -LE gpu` passed **41/41** on the frozen candidate build
  (1,371.43 s, `logs/ctest-full.log`) including new background-separation and
  foreground-handoff regressions, reuse/publication and camera-recovery/photos
  acceptance; the final v2-default build also passed **41/41** (1,283.87 s,
  `logs/ctest-final.log`).

## What changed for users

- Default `arcmesh photos` is again **photos-v2**: same align arguments, original
  photos, original dense settings, strict `surface-quality-v1` staging/publication,
  `keep_largest_component=false`, bounded debris rule, `preserve`, `inferredFaces=0`,
  `metric=false`. Default JSON fields are unchanged.
- New lower-level opt-in flags remain available for experiments:
  `align --background-isolation` (RGB-only static-backdrop separation and
  foreground-masked adaptive SIFT), `FeatureOptions.detectionMask` (OpenCV only, native
  refuses), and foreground-mask `writeSubjectHandoff` support (`mask_source` manifest
  field). `photos --experimental-subject-isolation` selects the unqualified photos-v4
  path and reports `policy=photos-v4`; it must not be described as qualified.
- Existing guarantees are unchanged: strict audit cannot be bypassed; incomplete/open or
  over-limit surfaces are refused under `rejected-run/`; world-fixed moving backgrounds
  without an RGB handoff fail closed at `subject-isolation` rather than producing room
  geometry.

## Final-build hash and evidence integrity

Evidence root: `D:/ARCMesh/photos-textured-subject-20261215-v1/`.
`confirm/summary.json` records the pre-registered criteria and the verdict
`keep_photos_v2_experimental_candidate` (criteria 2–5 met, criterion 1 not met on c2).
Frozen confirmation pins and 228 capture/vault hashes are under `confirm/freeze.json`,
`confirm/freeze-manifest.json` and `confirm/SHA256SUMS.captures`; provenance is under
`confirm/provenance/`, evaluations under `confirm/eval/`, independent assessments under
`confirm/assessment/`, and CPU Blender renders/contact sheet under `confirm/render/`.

| SHA-256 | Value |
|---|---|
| shipped v2 comparator `baseline/arcmesh.exe` | `8931c47df0aa2f5841be18db6e2d78d811e18eb2dc55912ce57f77328b1f1bc9` |
| frozen candidate exe recorded in provenance/freeze | `85adc3ae48ae39b24a04497fd93afd6d4af68ba6569013c8ee545840f779d9d7` |
| final v2-default `build/arcmesh.exe` (copied `final/bin/arcmesh.exe`) | `2b454794b0ef3ca32e221d5f9d30a62b36a3d765d3c46462892972fbd5f1d167` |
| rebuilt experimental candidate (`experimental-candidate/bin/arcmesh.exe`) | `9fddb80961a28f0a29d29b5e71b974f2aeedc79920de252c9b5303a828df3b77` |
| c1 candidate `run/model.glb` (955,556 B) | `cf4aab3e7abcb55d5e9c645518badbf921bb9eec18d1bc6c1ccfad2a85ba9b70` |
| c3 candidate `run/model.glb` (746,508 B) | `2315c23006ccf65617ec1e793427aba785a8d8cfb488ce80a66714ee531b272d` |
| c1 shipped v2 `run/model.glb` (921,376 B) | `1255bf584f03f894475d65287d9acf6bdbd5793928bb00d50a8a7f1f4cd5d263` |

Integrity caveat: after the release decision the shared build directory was rebuilt
with the final v2-default `photos.cpp` and updated help, overwriting the frozen candidate
executable path; relinking the same source also yields different PE hashes across
builds. The candidate source is preserved verbatim in `confirm/source/`. Re-running
`freeze_confirm.py` today would flag only that overwritten executable pin; the freeze
was verified before arm execution and all capture, artifact, provenance and evaluation
hashes remain intact. No confirmation capture was retried or re-scored.
