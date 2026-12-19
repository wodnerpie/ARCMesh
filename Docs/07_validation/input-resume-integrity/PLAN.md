# PLAN — input and resume integrity for the shipped CPU workflow

## Mission

A successful `arcmesh` CPU export must be trustworthy whether the run is
fresh, resumed after input changes, or resumed by a newer build than the
one that wrote the checkpoint. Two verified symptoms motivate this
workstream (`Docs/07_validation/cpu-reconstruction-usability/RESULT.md`,
`Docs/07_validation/app-binary-acceptance/RESULT.md`):

1. `D:/ARCMesh/cpu-reconstruction-usability-20261213/acceptance-after/runA`
   contains a 3,452-byte GLB (`refusals/corrupt.glb`) produced from a PNG
   truncated to 1,000 bytes. The platform (WIC) decoder tolerates the
   truncation and silently fills the missing rows, so a corrupt capture
   publishes a successful export instead of refusing.
2. In `before-full2/A1` and `after-full/A1`, the `depth-1` stage
   fingerprint is byte-identical although the CPU sweep scorer changed
   (translated → warped fronto-parallel sampling) and the depth quality
   changed with it. Resuming such a run directory with the new binary
   would skip the depth stages and present pre-fix depths as the new
   binary's output. The atlas overlap-elimination semantics
   (`Docs/07_validation/texture-release/RESULT.md`) changed the same way
   with no fingerprint revision.

These are treated as symptoms of two classes, not an exhaustive list:
unvalidated input bytes at the decode boundary, and stage fingerprints
that do not bind every input and algorithm revision an output depends
on. Each stage fingerprint in `reconstruct` is audited against what its
body actually reads; every gap found is fixed with a regression that
fails without the fix.

## Hard constraints (operating rules)

- CPU only. No GPU-labelled command or test is executed. Inputs are
  synthetic only (binary-generated captures, repo image fixtures).
  No real/consumed/closed captures, no W5, no reserved/blind inputs.
- All scratch, builds, test outputs and evidence live under fresh
  `D:/ARCMesh/input-resume-integrity-20261213/` subfolders. Historical
  evidence (including the retained `build-before`/`build-after` trees of
  the usability workstream) is read-only input, never modified.
- No deletes of existing work, no installs/downloads, no commits or
  pushes, no `AGENTS.md` changes. Prior dirty files are not reverted.
- Frozen gates and parked verdicts stand. Compatible provenance is
  preserved: a run whose inputs and algorithm revisions still match the
  recorded fingerprint must still skip every finished stage.

## Design (chosen after investigation)

### Input integrity — validate the container before WIC decodes it

`src/image/decode.cpp` gains a container validation step, run by both
`decodeImage` and `probeImage` (so `reconstruct` preflight refuses
before a run directory exists), with actionable messages naming the
file, chunk/marker and expected-vs-actual extent:

- **PNG**: walk every chunk; each declared length must fit the file,
  each chunk CRC-32 must match, the first chunk must be a sane IHDR,
  exactly one IHDR, at least one IDAT, a terminating IEND. The
  concatenated IDAT zlib stream must inflate completely: final block
  reached, exactly the byte count the IHDR geometry implies (all
  colour types/bit depths, Adam7 passes included), Adler-32 matches,
  and the stream ends exactly at the last IDAT byte. Trailing bytes
  after IEND are tolerated (some writers append padding; truncation
  cannot be hidden by them because the zlib stream must still be
  complete and exact).
- **JPEG**: walk the marker structure (segments skipped by length,
  entropy-coded scans skipped honouring `FF00` stuffing and `FFD0–D7`
  restart markers); an EOI must be reached after at least one scan.
  A truncated file reaches EOF inside a segment or scan instead.

Other formats (TIFF/BMP/…) keep relying on the WIC decoder's own
hard failures; that boundary is recorded as a remaining limit.

### Camera/image dimension agreement

A COLMAP camera declares the pixel dimensions its intrinsics belong
to. If a selected image file decodes to different dimensions (either
the stored size or the EXIF-oriented size), the intrinsics silently
describe the wrong pixels. `reconstruct` preflight and
`dense::loadLevelView` therefore refuse, naming the view, file,
expected and actual dimensions. Matching either the stored or the
oriented size is accepted, so EXIF-rotated captures are not refused.

### Resume integrity — bind algorithm revisions and derived inputs

Stage fingerprints in `src/app/reconstruct.cpp` gain descriptive
revision tokens for every demonstrated un-bumped semantic change and
every derived input found missing by the audit:

| stage | new binding | why |
|---|---|---|
| `depth-*` (sweep) | `scorer=warped-fronto-v2` | the CPU scorer fix (usability RESULT) changed depths with an identical fingerprint |
| `atlas` | `overlap=positive-area-rejected-v1` | texture-release eliminated within-chart UV overlap (layouts changed, fingerprint did not) |
| `bake` | `evaluator=zero-blend-geometric-v1` | texture-release made metrics use the bake's zero-blend geometric-normal fallback (`texture.json` is a bake artifact) |
| `consistency` | `voxel=<value>` | the vote tolerance is 2× the voxel plan, which reads `--voxel`; the fingerprint omitted it, so a voxel change resumed stale filtered depths |
| `fuse` | `census-budget=<bytes>` | the voxel census is capped by `--budget-memory-mib`, which can change the plan (and `voxel.json`) without changing any recorded fingerprint input |

Upstream reruns cascade through the existing fresh-dependency rule, so
a depth rerun redoes refine/consistency/fuse/extract and a atlas rerun
redoes bake/export, exactly as a fresh run would. Runs recorded by the
older builds (fingerprints without the new tokens) rerun the affected
stages once — their artifacts cannot be proved to carry the new
semantics — and are byte-identical to fresh runs when inputs are
unchanged. Runs recorded by this build keep skipping.

## Acceptance (binary level, independent re-derivation)

A new harness (`tools/input_resume_integrity/run_integrity_acceptance.py`)
drives only the freshly built `arcmesh.exe` from its command line, plus
the retained pre-fix binary (`build-before`, hash-verified, read-only)
as the simulated older build. Cases:

1. **Upgrade resume**: a run directory produced by the pre-fix binary
   (warped-scorer absent) is resumed with the fixed binary. Decisive
   expectation: every depth stage reruns, and the resulting depth
   artifacts are byte-identical to a fresh fixed-binary run on the
   same capture; an identical second resume then skips everything.
2. **Truncated PNG** (1,000-byte fixture from the lead, and a
   mid-IDAT cut of a generated capture): `image` refuses exit 1 naming
   the file; `texture --model` refuses exit 1 and a pre-existing
   output GLB at the target path is byte-unchanged; `reconstruct`
   preflight refuses before creating a run directory, and refusing a
   resume leaves the prior run's GLB/mesh byte-unchanged.
3. **CRC-flipped PNG** and a **crafted short-zlib-stream PNG** (chunk
   lengths/CRCs repaired, IEND present, stream incomplete):
   `image` refuses. Valid exotic PNGs generated by the harness
   (palette, 16-bit grey, interlaced RGB) still decode.
4. **Truncated JPEG**: refuses; the intact fixture decodes.
5. **Dimension mismatch**: a capture whose image 1 is a valid PNG of
   the wrong size refuses in preflight naming expected/actual size.
6. **Changed-input resume**: swapping one image's bytes reruns the
   stages (existing content-digest behaviour, re-proven at binary
   level); byte-identical resume skips all stages and leaves the GLB
   byte-identical.
7. **Seeded stale fingerprints**: stripping each new token from a
   manifest (simulating an older build's record) reruns exactly the
   bound stage and its dependants.
8. **Consistency voxel change**: resuming a `--consistency` run with a
   different `--voxel` reruns `consistency` (and dependants), not just
   fuse/extract.
9. **Native suites**: the CPU-labelled CTest suites pass (`ctest -LE
   gpu`), including new regressions in `arcmesh_image` (truncated /
   CRC-corrupt PNG, truncated JPEG, crafted short stream at the
   fixture seam) and `arcmesh_reconstruct_reuse` (seeded stale
   sweep/atlas/bake fingerprints, consistency+voxel).

Evidence: `D:/ARCMesh/input-resume-integrity-20261213/` with an LF
`SHA256SUMS` verified from a fresh process after the tools exit.

## Homes

- Production: `src/image/decode.cpp`, `src/app/dense_common.h`,
  `src/app/reconstruct.cpp`.
- Regressions: `tests/image/image_tests.cpp`,
  `tests/app/reconstruct_reuse_tests.cpp`.
- Harness: `tools/input_resume_integrity/run_integrity_acceptance.py`.
- Docs: this file and `RESULT.md` beside it.
