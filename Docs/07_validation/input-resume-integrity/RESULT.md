# RESULT — input and resume integrity for the shipped CPU workflow

## Verdict

Both verified leads are fixed at the production seam, proven at binary
level against the retained pre-fix binary, and the audit behind them
found and fixed three further unbound inputs (bake evaluator revision,
consistency voxel tolerance, fuse census budget) plus one silent
bad-input class (image/camera dimension mismatch). The acceptance
harness (`tools/input_resume_integrity/run_integrity_acceptance.py`,
fresh binary, `acceptance/runA`) passes **34/34 integration gates**
plus 3 prefix-behaviour records that confirm the old binary accepted
the corrupt inputs. Native CPU suites: **34/34 CTest tests pass**
(`ctest -LE gpu`), including new regressions that were red on the
pre-fix production code. No frozen gate was changed; no historical
evidence was modified.

What a user can now trust:

- **Bad image bytes refuse actionably, before anything is published.**
  A PNG truncated to 1,000 bytes (the lead fixture) is refused by
  `image`, by `texture --model` (prior output GLB byte-unchanged), and
  by `reconstruct` in preflight (no run directory; a refused resume
  leaves the prior run's GLB and mesh byte-unchanged). The refusal
  names the file and the defect, e.g. `Invalid image …/view-001.png:
  chunk 'IDAT' declares 14398 data bytes but only 942 remain in the
  file (truncated PNG); re-copy or re-export the image file complete,
  then run again`.
- **Resumed runs are as trustworthy as fresh runs.** A run directory
  written by the retained pre-fix binary (SHA-256 `ad58765e…`) resumed
  with the fixed binary reruns all 8 depth stages (11 ran / 1 skipped),
  and its `depth/1.depth` lands byte-identical to a fresh fixed-binary
  run (`4d6894fa…`, independently the same hash as the usability
  workstream's after-fix A1 depth) and different from the pre-fix
  depth (`b0136a5e…`). A second identical resume skips all 12 stages.
- **Valid reuse is preserved.** Identical resumes skip every stage and
  leave the GLB byte-identical; the pre-existing relocation, legacy
  manifest and adoption reuse tests all still pass unchanged.

## The two leads, closed

### Lead 1 — truncated PNG published a GLB

Root cause: `decodeImage`/`probeImage` trusted WIC completely. WIC's
PNG decoder tolerates a truncated IDAT stream (filled rows, successful
`CopyPixels`), so with the improved sweep the corrupt capture produced
19 triangles and a 3,452-byte GLB at exit 0. Reproduced directly:
the retained build-after binary runs `image` on the 1,000-byte fixture
at exit 0 with full reported dimensions.

Fix (`src/image/decode.cpp`, shared by `decodeImage` and
`probeImage`): strict container validation before WIC sees the bytes.

- PNG: every chunk length must fit the file; every CRC-32 must match;
  first chunk IHDR (exactly one, sane colour-type/bit-depth/interlace
  combination); at least one IDAT; terminating IEND. The concatenated
  IDAT zlib stream must then inflate completely — final block reached,
  exactly the decompressed size the IHDR geometry implies (Adam7
  passes included), Adler-32 verified, stream ending flush with the
  last IDAT byte. Trailing bytes after IEND are tolerated.
- JPEG: marker walk (segments by length, entropy scans honouring
  `FF00` stuffing and `FFD0–D7` restarts) must reach EOI after a frame
  header and a scan. A 90%-truncated fixture JPEG, which WIC accepts
  with a "premature end of data segment" warning at exit 0, now refuses.

Decisive cases (all in `acceptance/runA/results.json`): 1,000-byte
truncation refused at `image`/`texture`/`reconstruct` with prior
outputs preserved; a single flipped IDAT byte refused on CRC; a
crafted PNG with repaired lengths/CRCs/IEND but a half-length zlib
stream refused on stream completeness; valid palette, 16-bit grey,
interlaced RGB and RGBA PNGs and the JPEG fixture still decode.

### Lead 2 — identical depth fingerprints across the scorer change

Root cause: stage fingerprints in `src/app/reconstruct.cpp` bound
inputs and options but not algorithm revisions. The warped
fronto-parallel scorer changed every depth product while the `depth-*`
fingerprint strings stayed byte-identical (`before-full2/A1` ≡
`after-full/A1`, re-verified from the retained manifests), so a resume
with the new binary would have skipped the depth stages and presented
pre-fix depths as its own output. The atlas overlap elimination
(texture-release) shipped the same way.

Fix: descriptive revision tokens bound into the affected fingerprints
(constants at the top of `reconstruct.cpp`, with the bump-on-semantic-
change rule stated there):

| stage | binding added | evidence it was missing |
|---|---|---|
| `depth-*` | `;scorer=warped-fronto-v2` | identical fingerprints, changed depths (lead 2) |
| `atlas` | `;overlap=positive-area-rejected-v1` | texture-release layouts changed (134/240 overlap pairs → 0) with the fingerprint unchanged |
| `bake` | `;evaluator=zero-blend-geometric-v1` | texture-release zero-blend metric parity changes `texture.json`, a bake artifact |
| `consistency` | `;voxel=<value>` | vote tolerance is 2× the voxel plan, which reads `--voxel`; the fingerprint omitted it, so a voxel-only change resumed stale filtered depths into fuse |
| `fuse` | `;census-budget=<bytes>` | the voxel census cap (`--budget-memory-mib`) can change the derived/coarsened plan and `voxel.json` with no other recorded input moving |

Upstream reruns cascade through the pipeline's fresh-dependency rule,
so a depth rerun redoes fuse/extract and an atlas rerun redoes
bake/export. Records from older builds carry no tokens, rerun the
bound stages once, and thereafter skip normally — the upgrade case
above is the end-to-end proof. Seeded-token binary cases confirm the
cascade is exact (atlas token stripped → only atlas/bake/export rerun,
GLB restored to the fresh hash).

## Further finding fixed: image/camera dimension mismatch

Neither preflight nor view loading compared decoded image dimensions
to the camera's declared size, so a resized image would silently
reconstruct through wrong intrinsics. `reconstruct` preflight and
`dense::loadLevelView` (the shared loader behind `texture`, `sweep`,
`patchmatch`, `reconstruct`) now refuse, naming view, file, declared
and actual sizes. Either the stored or the EXIF-oriented size may
match, so rotated captures are not refused. Proven at binary level
for both `reconstruct` (preflight, no run manifest) and `texture`
(prior output preserved).

## Regressions (red before, green after)

- `tests/image/image_tests.cpp` — mid-IDAT truncated PNG refused by
  decode and probe, CRC-flipped PNG refused, crafted short-stream PNG
  (valid CRCs/IEND) refused, 90%-truncated JPEG refused. Red on the
  pre-fix build at the first new case (`red-before/image-red.log`);
  all pre-existing fixture decodes (8/16-bit PNG, TIFF, JPEG, ICC
  probes) still pass.
- `tests/app/reconstruct_reuse_tests.cpp` — seeded pre-revision
  fingerprints rerun exactly the bound stage (sweep, fuse, atlas,
  bake); `--voxel` change under `--consistency` reruns the consistency
  stage; dimension-mismatched image refused in preflight with no run
  manifest. Red on the pre-fix build (`red-before/reuse-red.log`:
  recorded `depth-1` fingerprint had no scorer token); green after,
  with all pre-existing relocation/legacy/adoption cases unchanged.

## Costs and compatibility notes

- Image validation adds one container pass and one inflate per decode
  (probe and decode share it; `reconstruct` preflight probes every
  selected view once). A generated 2048×2048 PNG runs the `image`
  command in 0.23 s end-to-end. The inflate materialises the
  decompressed scanlines (IHDR-implied size capped at 4 GiB), bounded
  by the already-in-memory file bytes.
- Fingerprint format is append-only per stage. Runs recorded by this
  binary skip exactly as before. Runs recorded by older builds rerun
  the five bound stages (and their cascade) once on first resume;
  geometry, audit, load-model, refine and export fingerprints are
  unchanged, so e.g. an older run whose depth stages are still trusted
  does not redo export unless an upstream bound stage reran.
- `texture`/`extract`/`image` commands have no checkpoint reuse, so
  the decode-boundary fix covers them directly.

## Remaining limits (honest)

- **TIFF and other formats are not container-validated by us.** 75%
  truncations of both repo TIFF fixtures refuse via WIC hard failures,
  but that is the platform decoder's behaviour, not a proved contract
  for every truncation point.
- **JPEG entropy corruption that still reaches EOI is not detected**
  (JPEG has no checksum); completeness, not content integrity, is the
  guarantee. PNG content flips are caught by CRC/Adler-32.
- **Legacy schema-1 manifests keep their documented existence-only
  same-path reuse** (`legacy-existence` hash origin): artifacts that
  predate hashed manifests cannot be authenticated, and that
  compatibility tradeoff is unchanged. Cross-path legacy copies
  already recompute everything (existing test).
- **Revision tokens are manual.** A future semantic change must bump
  its token (the rule is now stated at the constants); there is no
  automatic source-hash stamping. The GPU sweep kernel still uses
  translated sampling (noted in the usability RESULT); `;device=gpu`
  already separates backends in the fingerprint, and a future GPU
  scorer fix must bump the sweep token then.
- **Dimension check accepts stored-or-oriented matches**, so a file
  whose stored size coincidentally equals the oriented camera size
  under a rotation tag would pass; the common resize failure is
  refused.
- COLMAP text truncation exactly at a line boundary (dropping whole
  trailing records) remains undetectable in principle — the format
  carries no length or checksum. Mid-line truncation already refuses
  in the parser (existing behaviour, re-verified by the native suite).

## Files changed

Production (layered on the existing dirty tree; no other work reverted):

- `src/image/decode.cpp` — PNG/JPEG container validation + strict inflate.
- `src/image/decode.h` — contract comment.
- `src/app/dense_common.h` — dimension agreement in `loadLevelView`.
- `src/app/reconstruct.cpp` — preflight dimension check; five fingerprint bindings.

Tests and harness:

- `tests/image/image_tests.cpp` — decode refusal regressions.
- `tests/app/reconstruct_reuse_tests.cpp` — stale-fingerprint, consistency-voxel and dimension regressions.
- `tools/input_resume_integrity/run_integrity_acceptance.py` — new binary-level harness.
- `Docs/07_validation/input-resume-integrity/{PLAN,RESULT}.md` — this workstream.

## Reproduction

```bat
call "C:\Program Files (x86)\Intel\oneAPI\2026.1\oneapi-vars.bat"
cmake -S E:\AI\ARCMesh -B D:\ARCMesh\input-resume-integrity-20261213\build -G Ninja ^
  -DCMAKE_CXX_COMPILER=icx-cl -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build D:\ARCMesh\input-resume-integrity-20261213\build
python tools/input_resume_integrity/run_integrity_acceptance.py ^
  --exe D:\ARCMesh\input-resume-integrity-20261213\build\arcmesh.exe ^
  --out D:\ARCMesh\input-resume-integrity-20261213\acceptance\runA
ctest --test-dir D:\ARCMesh\input-resume-integrity-20261213\build -LE gpu --output-on-failure
```

Evidence: `D:/ARCMesh/input-resume-integrity-20261213/` — `build/`
(fresh binaries; fixed `arcmesh.exe` SHA-256
`525bfb9fd24256ebd41e92efeed5337fa388b828410ba36d1dd51a35b53fa430`),
`acceptance/runA/` (34 integration + 3 prefix gates, decisive GLB
SHA-256 `ab417ac744f6da1934da854489d25992d092d27fe8b42da663dd947f4c0dce6d`),
`red-before/` (pre-fix regression failures), `green-after/` (native
green logs + reuse scratch), `ctest-cpu.log` (34/34), build/configure
logs and the `.bat` drivers at the root, and an LF `SHA256SUMS` over
the acceptance tree and logs (verify from the evidence root).

The retained older binary used for the upgrade/pre-fix probes is
`D:/ARCMesh/cpu-reconstruction-usability-20261213/build-before/arcmesh.exe`,
SHA-256 `ad58765e5cc01f5b0b508ccb10e2d22fcea25f0871a27ea12c4a3ae441167c5f`
(matching its documented `bin-before` copy), executed read-only.

## Single most useful next action

Add the same completeness idea to the remaining decode format in
active use — a TIFF IFD/strip-extent check in `validateImageContainer`
— and extend the harness with one truncated-TIFF binary case, closing
the last format where refusal currently rests on WIC's goodwill.
