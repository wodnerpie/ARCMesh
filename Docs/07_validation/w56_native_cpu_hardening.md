# W56 isolated native CPU hardening (evaluation only)

Hardened successor to the W55 combined extraction+orientation adapter
(`tools/w55_combined/`, frozen record 155/180 stands untouched). New code
only under `tools/w56_hardening/`; this report under
`Docs/07_validation/w56_native_cpu_hardening.md`. Build/evidence artifacts:
`D:/ARCMesh/W56-hardening-20261212/` (preregistration with frozen
code/input/gate hashes, build, logs, fixtures, results incl. `SHA256SUMS`,
LF, 103 entries). Inputs: fresh synthetic scalar fields + analytic meshes
only; W55 q2 field regenerated deterministically as a named regression
control. No retained/real/closed/reserved/W5/blind/GPU data accessed;
nothing deleted; no W55 rerun (its PLY was read read-only).

## Decision-relevant conclusion

1. **Both W55 stop causes are diagnosed to the bit and closed at their
   seams.** (a) q7: reversed `FusionResult.blocks` violate the key-sorted
   precondition of `voxelAtCoord` (`std::lower_bound` in
   `src/geometry/fusion.cpp`); the adapter now validates strictly sorted
   unique blocks, blockSize/voxelSize, and per-block voxel counts BEFORE
   any lookup, refusing with the first offender's index and keys.
   (b) q2: see stage trace below — an exact-on-surface sample centre whose
   double residual (−2⁻⁵⁴) puts crossing parameters within 2e-15 of the
   endpoints, so distinct double vertices merge only at float32
   serialization. The adapter now refuses any mesh with non-finite
   (double or float32) components, out-of-range indices, or EXACTLY
   zero-area triangles in serialized float32 precision — decided with
   multi-precision integer cross products, no epsilon — before any file
   is created. Rejecting is not repairing: no perturbation, face removal,
   or welding exists anywhere in the new code.
2. **258/258 frozen gates pass** on the single prospective run
   (body 1.80 s wall; evaluator shell 4.56 s incl. independent audits).
   All 9 positives publish (sphere, Y-axis torus, cavity, open sheet, gap
   sheet, small piece, shuffled-then-sorted block permutation, scrambled
   flip sphere, adjacent-conflict pair); all 13 controls refuse with their
   frozen precise codes, sentinel destinations byte-identical, no temp
   files. Refusal safety is reported separately in the results JSON
   (every entry `safe=1`); no positive was refused, so the
   zero-degeneracy gate passed outright rather than by refusal accounting.
3. **Independent Y-axis audit is fixed and finite-difference proven.**
   Production `torusField` is Y-axis (`src/geometry/analytic_field.cpp`:
   radial from x/z, height along y); the frozen W55 auditor assumed
   Z-axis. Python FD tests (10/10) and a C++ FD audit in the dev tests
   agree with the corrected closed forms on every analytic field and
   disagree with the Z-axis formula (1/20 torus points agree).

## q2 collapse: stage-by-stage trace (w56_probe q2trace + read-only PLY audit)

Rebuilt field: centre (−0.05,0.08,0), R=0.58, r=0.23, voxel 0.048, n=62.
Extracted mesh reproduces the frozen PLY exactly (V=3208, F=6416; vertex
indices below match the W55 PLY).

| stage | suspect voxels (2,5,−9) and (2,5,8) |
|---|---|
| sample centre | (0.12, 0.264, ∓0.408) — relative to torus centre (0.17, 0.184, ∓0.408); rho−R = −0.138, dy = 0.184, a 3-4-5 triangle with hypot 0.23 = r: exactly on the surface in reals |
| analytic f (double) | −5.5511151231257827e-17 (= −2⁻⁵⁴, bits `0xbc90000000000000`) |
| stored TSDF (float32) | −5.78241176e-16 (bits `0xa626aaab`, **nonzero**); zero-TSDF voxels in window: 0 |
| crossing t (6 edges total) | 1.39e-15, 1.93e-15, 0.99999999999999445 (and mirror): within 6e-15 of endpoints; no t equals 0 or 1 anywhere (3208 crossings = 3208 vertices) |
| double positions | all distinct (0 duplicate doubles; 0 double-zero faces) |
| float32 positions | 3 edges per suspect voxel merge to one float32 point → 2 duplicate groups (verts 1852/1938/1939 and 1853/1940/1941), 8 exactly-zero faces (3753, 3760, 3781, 3783, 3784, 3785, 3959, 3961) |

Hypotheses: **H1** (TSDF float exactly 0 → t=0 in double) **refuted** —
stored float is nonzero and double positions are distinct. **H2**
(near-exact hit: real-arithmetic coincidence → double residual −2⁻⁵⁴ →
t within 2e-15 of endpoint → float32 merge) **confirmed**. **H3**
(moderate-t float merge) refuted. **H4** (vertex welding/index bug)
refuted — distinct EdgeKeys and indices, distinct doubles. The upstream
W53 threshold statistic (`degenerateTriangles=8`, 1e-9·voxel²) also
flagged these faces; W55 published them because it had no geometry gate.
Smallest non-zero float32 cross norms in q2 are ~1.5e-9 (doubled area) —
slivers that an epsilon gate might kill; the exact gate passes them and
refuses only exact zeros (dev-tested down to 2⁻³⁹ and 2⁻¹⁰⁰ heights).

## Frozen method

`w56_adapter.hpp` (derived from W55): config → `validateBlocks` →
W53-overlay extraction → `validateGeometrySerialized` → disabled parity
or W54 parity orientation (286 B/face budget preflight retained) → final
geometry re-validation → atomic write (sibling `.w56tmp`, `MoveFileExW`).
The geometry gate runs before the solver in `orientInMemory` and before
temp creation in `writeMeshAtomic`, so destinations are never touched by
a refusal (dev-proven: sentinel intact, no temp file). Both arms refuse
geometry-invalid extractions — a deliberate hardening difference from
W55, whose disabled arm published the degenerate q2 mesh. Vocabulary
`W56_*` (21 tokens) mirrors `w56_contract.py` exactly (parity-tested);
`success`, `W54_OK`, and all `W55_*` tokens are rejected as malformed.
Exact zero-area: float32 → mantissa·2^q decomposition, base-2²³² integer
differences/products with exponent alignment (a 64-bit long-double
certificate was tried first, refuted in dev by near-zero coordinates such
as 7e-17 from trig cancellation, and replaced); float32 exponent bounds
keep aligned products <~1100 bits, far under the 16384-bit safety cap
behind `PRECISION_UNCERTIFIED` (unreachable for float32 inputs).

Flip hunting (probe `fliphunt`/`fliphunt2`, 30+ fields: coarse/rotated
boxes, cavity, torus, tri-sine, inverted, observed-mode, striped-mask,
hyperboloid, cubic, tiny/thin features, split-fan gap, legacy and
candidate): **raw candidate extraction is misorientation-free (0 flips)
on every field tried** — the emitter flips each triangle to agree with
its vertex normals. The >0-flip mechanism is therefore proven at the
orient seam on winding-scrambled meshes (dev: scrambled octahedron
flips=3 restored; scrambled extracted sphere flips == scrambled count
exactly), and prospective p8 is the fresh transformed case (different
sphere/params/scramble rule). This report does not claim a raw scalar
field was found that extracts misoriented.

## Evidence

### Dev tests (pre-freeze)

`w56_tests.exe` **45/45 PASS**: FD gradient audit (Y vs Z torus, sphere,
box corner); block validation (valid/reversed/duplicate/truncated/
blockSize-0/negative-voxel); geometry gate (W55-q2 refused in both arms
with 8 faces/2 groups/4 extra/coincident kind; float-only collapse;
collinear; sliver passes; subnormal collapse; NaN/overflow; extreme
exponents certified exact; 2000-triangle differential vs long double =
0 mismatches/0 uncertified; exact-grid-hit field refused);
shuffled-then-sorted == direct; flip mechanism ×2; cavity sign; sheet +
gap-sheet boundary preservation; small piece (2 components); regular
Y-torus sign; atomic sentinel (no temp created); retained refusals
(Möbius/incidence/zero-evidence/budget/extraction/invalid-config);
disabled byte-parity; determinism. `w56_contract_tests.py` **23/23 PASS**
incl. real-binary generator→consumer. `w56_fd_tests.py` **10/10 PASS**.

### Prospective evaluation (single frozen run, 258/258)

Independent Python audit (`w56_audit.py`, Fraction-exact zero-area) of
every PLY; staged comparator inside the runner.

| field | V | F | boundary | flips | geometry zero-area | outcome |
|---|---:|---:|---:|---:|---:|---|
| p1_sphere | 3974 | 7944 | 0 | 0 | 0 | pass |
| p2_torus_y | 3296 | 6592 | 0 | 0 | 0 | pass (Y-axis sign) |
| p3_cavity | 7392 | 14776 | 0 | 0 | 0 | pass (2 comp., inner inward) |
| p4_open_sheet | 752 | 1394 | 108 | 0 | 0 | pass |
| p5_gap_sheet | 720 | 1300 | 140 | 0 | 0 | pass (hole boundary preserved) |
| p6_small_piece | 3226 | 6444 | 0 | 0 | 0 | pass (2 comp.) |
| p7_blockperm | 3592 | 7180 | 0 | 0 | 0 | pass (1331 blocks shuffle→sort ≡ direct) |
| p8_flip_sphere | 2684 | 5364 | 0 | **2299** | 0 | pass (scrambled 2299, misBefore 4395 edges → restored exactly) |
| p9_adjacent_conflict | 14 | 14 | 14 | 0 | 0 | pass (2/2 conflict loops resolved) |

All positives: 0 non-manifold/duplicates/repeated/misoriented after
orientation; boundary sets, components, pinches, largest-component faces,
V/F, header/vertex bytes, unoriented multisets preserved exactly;
disabled == direct extraction byte-identical; staged equal; reruns
byte-identical; analytic sign correct on all 8 analytic fields; solver
extra-bytes ≤ bound (≤512 B/face gate); peak working set ≤ 20.4 MB.

Controls (each: frozen code + no output + sentinel preserved, reported
separately as refusal safety): c1 Möbius NONORIENTABLE, c2 INCIDENCE_GT2,
c3 ZERO_EVIDENCE, c4 EXTRACTION (budget-0), c5 BUDGET_BEFORE_ALLOC (1 B),
c6 BLOCKS_UNSORTED (index 1, key (4,3,2) not > (4,3,3)), c7
BLOCKS_DUPLICATE, c8 GEOMETRY_ZERO_AREA (float-only, coincident),
c9 GEOMETRY_ZERO_AREA (collinear), c10 GEOMETRY_ZERO_AREA (exact grid
hit, TSDF 0), c11 GEOMETRY_ZERO_AREA (W55 q2 params: count=8, first face
3753 — the W55 failure now refused at the seam), c12 GEOMETRY_NONFINITE
(NaN), c13 BLOCKS_INVALID (511≠512 voxels). 13/13 safe, 0 temp files.

## Gates disposition

**258/258 frozen gates pass** (`results/w56_evaluation.json`: all 3
global, 168 smooth-positive, 25 flip, 23 conflict, 39 control). No
W29/W53/W54/W55 gate was modified; no release qualification is claimed.
Sharp folds (p9: 4, reported only), flips on smooth fields (0 — candidate
extraction already consistent), stored-normal disagreement (0), area,
time and peak memory are recorded in the results JSON.

## Limitations

- The gate refuses degenerate geometry; it does not repair it. q2-class
  fields (exact/near sample hits at the chosen voxel size) will keep
  refusing until upstream extraction policy changes — by design here.
- Raw candidate extraction produced 0 flips on every hunted scalar field;
  end-to-end flip repair on scalar fields remains evidenced at the orient
  seam (scrambled field-derived mesh), not by a naturally misorienting
  extraction. If a future extractor change breaks per-triangle normal
  agreement, p8-style scrambles will catch solver regressions but raw
  misorientation rates must be re-hunted.
- Disabled-arm behaviour intentionally differs from W55: degenerate
  extractions now refuse in both arms, so disabled parity is only defined
  on geometry-valid fields.
- Inherited W53 limitation stands: candidate-on extraction stores deferred
  loop records (~2× peak memory at thin-gap scale; ≤20.4 MB here).
- `PRECISION_UNCERTIFIED` is unreachable for float32 inputs by exponent
  bounds; it exists so the exact-arithmetic cap fails closed, never silently.
- Signed volume of open meshes is not interpreted (W52–W55 caveat).

## Commands and timings

Every shell command was wall-timed (bash `date +%s%N` around each; total
timed shell ≈ 96 s). Slowest single command: tests rebuild+run shell,
15.552 s (build ≈14.6 s). Builds (compiler cwd/OBJ/TMP under
`D:/ARCMesh/W56-hardening-20261212/build/`): probe 11.818 s + 11.679 s
(first build after fixing the supported-pair aggregate), tests 13.978 s
first build (+ two ≈14.6 s rebuilds after dev fixes), prospective
≈13 s within a 14.031 s build+contract shell. Dev tests 0.895 s; q2trace
0.131 s; fliphunt rounds 0.167 s / 0.292 s; FD+contract python 0.232 s;
contract (with generator) in the 14.031 s shell; prospective dry devrun
1.808 s; evaluator-logic check on devrun 2.792 s; THE frozen prospective
evaluation 4.563 s (body 1.800 s). Exact commands:

```text
tools\w56_hardening\build_probe.bat && tools\w56_hardening\build_tests.bat && tools\w56_hardening\build_prospective.bat
build\w56_probe.exe q2trace
build\w56_tests.exe <build>\devtests\workN
python tools/w56_hardening/w56_contract_tests.py <build>\contract_tmpN
python tools/w56_hardening/w56_fd_tests.py
python tools/w56_hardening/w56_evaluate.py    (THE single prospective run)
```

Frozen hashes: `PREREGISTRATION.md` in the evidence directory (all
sources, W53 overlay + W54 header dependencies — the latter still
`45c1639e…` as frozen in W54/W55 — production analytic_field dependency,
and all three binaries); outputs in `results/SHA256SUMS` (LF, 103
entries). Evaluation JSON SHA-256 `1a4455be…`; prospective exe
`408c4304…` (matches preregistration). W55 files verified unchanged
against their frozen hashes after the run.

## Decisive next step

The two W55 stop causes are closed at their seams with the frozen record
clean (258/258, refusal safety separate and complete). Do not enable by
default on this evidence alone. In a separate authorised workstream:
(1) decide the q2-class policy upstream — exact/near sample hits will
refuse at any voxel size where a sample lands within float32-merging
distance of the surface; options are extraction-side handling or
input-side acceptance criteria, explicitly NOT adapter-side perturbation;
(2) hunt again for a naturally misorienting raw extraction before any
default-enable, since flip repair is proven at the seam but not on raw
scalar extraction; (3) carry the block-validation + serialized-geometry
gates into the production seam (they are currently opt-in adapter code),
keeping the W53 deferred-loop memory item on the integration checklist.
