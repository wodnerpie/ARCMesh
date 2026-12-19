# W63 isolated compact native orientation variant

Evaluation-only candidate: low-memory orientation over the W62
streaming-load / W61 low-memory-extraction baseline. Fresh files only:
`tools/w63_*` (`w63_orient.hpp`, `w63_bounded.hpp`, `w63_runner.cpp`,
`w63_probe.cpp`, `w63_tests.cpp`, `w63_evaluate.py`, `w63_freeze.py`,
five build bats) and this report under `Docs/07_validation/w63_*.md`.
No production code, defaults, `AGENTS.md`, or prior W52-W62 artifacts
were modified by this workstream; nothing was deleted, installed,
downloaded, reconstructed, or run on GPU. Build/evidence:
`D:/ARCMesh/W63-diag-20261212/` (dev trace/builds/evaluator) and
`D:/ARCMesh/W63-prospective-20261212/` (frozen preregistration,
prospective binaries, `results/` incl. LF `SHA256SUMS`, 257 entries,
re-verified after the run by evaluator recompute and independent
`sha256sum -c`: 0 CR bytes introduced by the writer, 0 mismatches;
`SHA256SUMS` file SHA-256
`8af8106fc35765adf571e7f27063434ef8878177e870e45bfe78e4b7bd3124b5`).

Inputs: fresh disjoint synthetic fields — dev series `w63d*`
(pre-freeze) and prospective series `w63p*` (generated only inside the
single frozen prospective run) — plus, for regression only, the two
W52 hash-allowlisted W29 synthetic development-positive TSDFs
(ordinary / thin-gap, hashes verified before use, `minWeight` 1.1).
No real/closed/reserved/W5/blind inputs.

## Decision-relevant conclusion

1. **The 64 MiB sparse endpoint now publishes, byte-identical.** Under
   the unchanged whole cap **67,108,864 B**, on the prospective
   sparse-band field (same scale class as W62 `wpsparse`: 77,352
   vertices / 154,700 faces, no shrinking to fit), the compact-orient
   candidate publishes (`W59_OK`, parent-measured whole peak
   **39,165,952 B**, headroom 27,943,912 B below the cap) with a final
   PLY byte-identical to its own 512 MiB generous-cap final
   (`166555b9...da1303`), while the matched W62 baseline worker refuses
   at orient (`W59_FAIL_MEMORY_CAP_ORIENT`, exit 10, unpublished, Job
   zero, failed attempt preserved) — baseline pressure demonstrated in
   the same frozen run. This closes the outstanding W62 endpoint as a
   **primary gate** (296/296 prospective gates pass).
2. **At the 512 MiB generous cap there is no material regression;
   peaks fall sharply where orient dominated.** Matched arms (identical
   W62 streaming load + W61 extractor + W56 gates; only the orient
   stage differs), median of 3 cold launches: sparse whole peak
   **75,431,936 -> 39,104,512 B (-48.2 %)**, dense whole peak
   **101,183,488 -> 81,367,040 B (-19.6 %)**; orient stage-peak medians
   sparse **71,647,232 -> 33,288,192 B**, dense 96,837,632 ->
   78,323,712 B. Worker wall medians improve: sparse 1.072 -> 0.895 s,
   dense 2.384 -> 2.283 s (frozen gate <=1.25x). All final PLYs are
   byte-identical base-vs-candidate on every field/rep, including the
   retained ordinary/thin-gap finals (W54 reference hashes
   `617cf2fa...`, `abdf296e...`; natural flip counts 64 / 104 in both
   arms).
3. **Semantics are preserved bit-for-bit where measured.** Patch/global
   diagnostics (including evidence/area doubles), flip decisions,
   failure codes and messages match the frozen W56/W54 baseline on
   analytic, field-derived, retained and scrambled meshes (143 native
   checks; direct probe parity unscrambled and scrambled on all eight
   evaluator fields). The only nonzero SEH is the deliberate
   fault-inject control (exit 11, `W59_FAIL_HARDWARE_FAULT`); Job zero
   is affirmatively verified on every launch; the destination sentinel
   survives its refusal arm; staged evidence is preserved on
   publish-inject.

The prospective sparse whole peak is now set by extraction (stage
median 36.6 MB) and the post-orient audit/serialize path, not orient
(33.3 MB stage median); the dense whole peak remains set by the live
decoded field plus extraction (~81 MB). The 64 MiB endpoint is a
sparse-class result: at this dense scale the candidate whole peak
(81 MB) is still above 64 MiB before orient is even reached (see
Limitations).

## Allocation trace (pre-design, dev)

The W62 evidence (`w62_streaming_load.md`: sparse whole peaks ~75 MB,
orient sampler peak ~71.8 MB against a 22.0 MB orient-stage baseline)
plus a source census of `w56::orientInMemory` / `w54::solveOrientation`
identified the simultaneous-live sets at orient for a closed mesh
(V=77,352, F=154,700, E~232k in the prospective sparse scale):

| baseline representation | bytes formula | at F=154,700 |
|---|---:|---:|
| float-mesh copy held by wrapper (pos+nrm+tris) | 24V+12F | 3.7 MB |
| `FaceKey` array (2xPosKey triples + face) | 76F | 11.8 MB |
| canonicalOrder + faceRank | 8F | 1.2 MB |
| `unordered_map` edges (node/edge + buckets, held while EdgeRec vector built) | ~48B/node + 4 MB buckets | ~15 MB |
| EdgeRec vector | ~28E | 6.5 MB |
| adjacency `vector<vector<pair>>` objects + per-face heap data | 24F + alloc/face | ~8.6 MB |
| geom normals (24F) + evidence (8F) + misc per-face arrays | ~37F | 5.7 MB |
| output-mesh copy while float mesh still live | 56V+12F | 6.2 MB |

plus two extra `validateGeometrySerialized` passes inside orient
(each: 24V float views + a `std::map` over distinct positions + many
per-face big-integer temporaries), on top of the caller's validate and
serialize gates. Measured dev confirmation (separate probe processes,
same extracted scrambled mesh, F=144,544 / 57,820 flips): process peak
before orient 34,324,480 / 34,332,672 B; baseline after orient
**71,041,024 B (+36.7 MB)**; compact after orient **34,332,672 B (no new
peak commit — solver allocations are served inside the already-committed
extraction heap)**; oriented PLYs byte-identical. A first compact
build exposed one parity-critical detail: the baseline computes vertex
differences as float-float subtractions widened to double; widening
first changed evidence/area in the last bits. Replicating the baseline
arithmetic made every diagnostic double bit-identical.

## Frozen method (`tools/w63_orient.hpp` + `tools/w63_bounded.hpp`)

Matched-pair design: the baseline worker is the pristine W62 candidate
(`tools/w62_runner.cpp`: streaming load, W61 extractor, frozen
W56/W54 orient); the candidate worker (`tools/w63_runner.cpp`, the W62
runner with only the combine call and two report fields changed) runs
`w59::combineBounded63`, which reuses the pristine
`w59::combineBounded` extract+validate stages verbatim via its
orient-disabled path (block validation, extraction,
descriptive pre-orient audit, stats, serialized-geometry validate
stage, hooks/telemetry), then runs the compact orient stage under
identical stage-boundary hooks, preflight and failure mapping
(preflight/allocation/phase/hardware classification unchanged). The
unchanged W60 launcher supervises every measured launch; no embedded
launcher is invoked (candidate binary refuses its `launch` mode).

Compact solver, preserving the baseline's check order (empty, index
range, nonfinite, repeated, duplicate, incidence>2, nonorientable
conflict, zero evidence — after the caller's geometry gate), canonical
patch seeding, neighbour order (by face rank), and Kahan summation
orders (patch evidence/abs/area in canonical order; total area in
global canonical order):

- **No float-mesh copy, no output-mesh copy.** Float32 positions and
  normals are converted on demand from the double `MeshVertex` values
  (identical conversion); flips live in one `uint8`/face array and are
  applied to the extracted mesh in place (swap indices [1]/[2]) only
  after every patch succeeds — the mesh is untouched on any failure.
- **No `FaceKey` array.** Vertices are ranked once by float32 PosKey
  (4V, equal positions share a rank); canonical face order compares
  rank triples computed on the fly. Rank order is order-isomorphic to
  PosKey order, so all comparisons (seed order, neighbour order,
  evidence order, conflict ordering) are identical.
- **No hash map, no adjacency structure.** Edges are one flat sorted
  array of 16-byte entries (3F: key64 + face + direction bit). Groups
  give incidence/need; BFS neighbours are binary-searched in the same
  array (<=3 per face, sorted by rank); the same groups feed the
  sharp-fold diagnostic. The canonical edge sort of the baseline is
  dropped: no output depends on it (adjacency was re-sorted per face).
- **No geom/evidence arrays.** Per-face geometric normal, stored-normal
  evidence and area are recomputed on demand with the baseline's exact
  arithmetic (including its float-subtraction widening, above).
- **Two redundant geometry validations removed, with proof.** The
  worker validate stage has just run the identical
  `validateGeometrySerialized` on the same unmutated mesh, and flips
  swap only triangle indices [1]/[2], which cannot change finiteness,
  index range, any face's vertex multiset, or any cross-product norm;
  the removed pre/post validations would return the identical verdict
  and `GeometryValidation` fields. The validate-stage gate and the
  serialize-stage gate (in the unchanged bounded writer) are retained,
  so serialized-precision safety is preserved (2 of the baseline's 4
  passes remain; the two removed passes provably could not differ).
  `auditMesh` descriptive audits (before, inside the extract stage;
  after, in the runner) are likewise retained unchanged.
- **Failure/partial-diagnostic semantics replicated**, including the
  baseline's partial `Diag`/`patchId` states on conflict and
  zero-evidence failures and its legacy `extraBytesEstimate` value
  (formula retained verbatim for report parity; the proven compact
  demand is reported separately as `orientCompactDemandBytes`).
  One deliberate determinism addition: incidence offenders with
  coincident endpoint positions (a tie the baseline leaves to
  `std::sort` instability over hash-map order) are tie-broken by
  vertex indices; code, count and reported positions are unaffected
  except in that pathological tie.

Demand preflight uses only the proven compact formula
(`orientLowerBoundBytes63` = max of the simultaneously-live phases:
duplicate sort 16F; vertex ranking 8V; canonical ordering 8F+4V;
edge/BFS phase 62F — saturating). No budget check was weakened: the
legacy 286-bytes/face upper-bound refusal (same messages) is kept, and
the whole-cap preflight now accounts the allocations this stage
actually makes coexist (sparse: 16,707,648 -> 9,591,400 B; dense:
9,555,024 -> 5,485,264 B). The hard Job cap remains the backstop in
every stage.

## Evidence

### Native tests (pre-freeze, frozen count)

`w63_tests.exe` **143/143** (0.9 s): demand-formula exactness, overflow
saturation and the preflight window; wrapper and core-solver parity
(code, message, full Diag incl. patch list with bit-exact doubles,
flip/patch vectors, output mesh) on clean/scrambled octahedra,
disconnected pair, vertex pinch, open sheet, Mobius, incidence>2,
empty, index-range, NaN/inf, repeated, duplicate, collinear and
float-collapse geometry refusals, sliver pass, tiny-budget refusal;
field-derived scrambled sphere (flips == scrambled count, original
restored), cavity (2 patches, analytic signs), open sheet (boundary
preserved), two-sphere, torus and perturbed-sphere parity;
permutations (vertex renumber + face shuffle + cyclic rotations,
3 seeds on sphere and octahedron, canonical outcome restored);
degenerate-face counting in the core solver; in-place atomicity
(mesh untouched on Mobius/budget failure, input untouched and output
empty on wrapper failure); serialized-safety sentinel behaviour
downstream of compact orient.

### Dev evaluator (pre-freeze)

`--dev` on disjoint `w63d*` fields plus the retained pair: first dev
run 249/293 exposed a probe-side dangling output-path pointer in the
new orient mode (diagnostic only, pre-freeze); fixed, dev re-run
**293/293** (66.6 s shell). Dev analogs: `w63dsparse` whole peak
72,708,096 -> 37,060,608 B, endpoint at 64 MiB passed with baseline
refusing at orient; retained finals matched the W54 hashes in both
arms.

### Prospective evaluation (single frozen run, 296/296)

Preregistration verified before any prospective field was generated
(47 hashes: all W63 sources/build bats, W62/W60/W59/W61/W56/W54
dependencies, production geometry TUs, `AGENTS.md`, all five
prospective binaries, both retained fields). 65.9 s evaluator shell
wall (65.0 s internal). Evaluation JSON SHA-256
`598994e9a6ff7d68b5bba747210c52c88acf24326d7f8a870e5f91c466636cb5`.

| field | V / F | median whole peak B (base -> cand) | median worker wall s | orient LB B (base -> cand) | orient stage peak B (base -> cand) |
|---|---:|---:|---:|---:|---:|
| w63psparse (sparse, rep) | 77,352 / 154,700 | 75,431,936 -> **39,104,512 (-48.2 %)** | 1.072 -> 0.895 | 16,707,648 -> 9,591,400 | 71,647,232 -> 33,288,192 |
| w63pdense (dense, rep) | 44,238 / 88,472 | 101,183,488 -> **81,367,040 (-19.6 %)** | 2.384 -> 2.283 | 9,555,024 -> 5,485,264 | 96,837,632 -> 78,323,712 |
| w63p1 / w63p2 / w63ppert / w63padj (controls) | — | single-arm peaks fall in both arms' parity (cand <= base on every control) | — | formula gated per launch | — |
| ordinary (retained) | 14,795 / 28,246 | 19,738,624 -> 13,914,112, flips 64 = 64 | 0.247 -> 0.211 | — | — |
| thin-gap (retained) | 75,959 / 142,583 | 88,129,536 -> 54,542,336, flips 104 = 104 | 1.445 -> 1.216 | — | — |

Endpoint (both arms, unchanged 67,108,864 B whole cap): candidate
publishes, final byte-identical to generous (`166555b9...`), parent
peak 39,165,952 B, stage peaks B [load 12,226,560; extract 38,166,528;
validate 26,202,112; orient 33,255,424; serialize 37,347,328], Job
zero, misoriented/non-manifold after = 0/0. Baseline refuses at orient
(`W59_FAIL_MEMORY_CAP_ORIENT`, exit 10, parent peak at refusal
62,615,552 B), unpublished, Job zero, failed attempt directory
preserved. Launcher poll peaks are unchanged (sparse medians
1,142,784 -> 1,146,880 B).

Direct probe parity: buffered-vs-stream pre-orientation PLYs/stats
equal on all six generated fields; baseline-vs-compact orient PLYs
and full diag text equal unscrambled and scrambled on all six
generated fields plus both retained fields (scrambled flips exercised:
sparse 61,879; dense 35,388; thin-gap 57,059; ordinary 11,308; compact
process peaks below baseline in every scrambled pair, e.g. sparse
73,764,864 -> 36,016,128 B). Fault arm (w63p1): exit 11 hardware
classification. Publish-inject (w63p2): exit 3, staged PLY preserved
with hash equal to the generous candidate final. Hash-mismatch:
`W59_FAIL_INPUT_HASH`, no output. Truncated/trailing: exit 10 phase
exception, unpublished. Sentinel: `DESTINATION_EXISTS`, bytes intact.
Concurrent hold: write/read-write/rename all denied, then publishes
with parity and Job zero. Every launch: affirmative zero with
singleton PID during, clean exit; exactly one nonzero SEH (the fault
control). Independent audits (dense, sparse, thin-gap candidate
finals): 0 non-manifold, 0 misoriented. No leftover processes.

## Commands and timings

Every shell command was wall-timed (bash `date +%s%N`, appended to
`D:/ARCMesh/W63-diag-20261212/wall.log`): 24 deliberately timed
commands, total ≈412 s counted per command (parallel builds counted
per command, as in W61/W62). Slowest single command: first dev
evaluator shell 68.7 s (the pre-freeze probe-bug run above);
prospective evaluator shell 65.9 s (slowest internal launch 6.41 s,
the 6 s concurrent-hold arm). MSVC builds 13-20 s each (five
prospective builds in parallel; objects/cwd/TMP confined to
`D:/ARCMesh/W63-*/build-*/`).

```text
tools/w63_build_probe.bat / w63_build_tests.bat / w63_build_cand_worker.bat / w63_build_base_worker.bat / w63_build_launcher.bat
python tools/w63_evaluate.py --dev --out-root D:/ARCMesh/W63-diag-20261212/dev-eval2   (pre-freeze, 293/293)
W63_*_BUILD=D:\ARCMesh\W63-prospective-20261212\build-* tools/w63_build_*.bat           (frozen binaries)
python tools/w63_freeze.py --root D:/ARCMesh/W63-prospective-20261212                  (47 hashes)
python tools/w63_evaluate.py    (THE single prospective run, 296/296)
```

Frozen hashes: `PREREGISTRATION.json` in the prospective root (file
SHA-256 `b3689b18fad1215abc00e66fbf2c7971e4276021127f34f6bf979cb623902a0a`;
candidate worker `9d075e0a...`, baseline worker `09715ed0...`,
launcher `32d37342...`, probe `136eb2db...`, tests `64347623...`).
Outputs: `results/w63_evaluation.json` + `results/SHA256SUMS` (LF, 257
entries, 0 mismatches by recompute and by independent
`sha256sum -c`). The prospective results directory is non-fresh and
the evaluator refuses to rerun into it; no retuning or retry was made
after the freeze, and the W62 suite was not rerun.

## Limitations

- **The floor moved downstream/upstream.** Sparse whole peak is now
  extract-set (~36.6 MB stage median, including the retained
  `auditMesh` edge map) with serialize/audit transients at ~35-37 MB;
  dense whole peak (~81 MB) is set by the live decoded field plus
  extraction. Further whole-peak reduction needs extract/audit memory
  work (e.g. the `std::map` edge audits), not more orient work. The
  64 MiB endpoint is demonstrated for the sparse-band scale class
  only; the dense field at this scale remains above 64 MiB overall.
- **Two validations remain by design** (validate stage, serialize
  stage). Removing the two orient-internal duplicates rests on the
  swap-invariance proof in `w63_orient.hpp`; a future orient variant
  that moved vertices would have to restore the post-check.
- **`extraBytesEstimate` is a legacy parity figure**, retained
  verbatim (including its zero edge term) so reported diagnostics are
  unchanged; the authoritative compact demand is
  `orientCompactDemandBytes` / the frozen LB formula.
- **Pathological tie note:** incidence-offender ordering for edges
  whose endpoints coincide in position is tie-broken by vertex index
  (baseline order there is unspecified); code/count/message positions
  are otherwise identical, and no evaluated field exercises the tie.
- **Synthetic fields only** (plus the two allowlisted retained
  synthetic TSDFs). No real/closed/reserved/W5/blind inputs were run.
  Compact evidence recomputation trades a small amount of CPU for
  memory on multi-patch inputs; measured wall medians nevertheless
  improved on every rep field.
- This is an evaluation candidate only. No production promotion, no
  default change, and no W54/W56/W59/W60/W61/W62 gate was modified.

## Decisive next step

Under a **new** preregistration (new prospective seeds, no reuse of
this record): (1) decide production promotion of the combined
W61+W62+W63 stack on a broader gate set — the 64 MiB sparse endpoint,
byte parity, and peak/runtime gates are now all met on synthetic
fields, but this single frozen record does not promote it; (2) if
lower whole-process floors are needed, authorise the next lever
separately — a compact/streaming `auditMesh` (its `std::map` edge set
is now a leading transient) and extract-stage peaks — deriving any
new discriminating cap from frozen stage-demand formulas, not analog
fields. Do not rerun this frozen suite, and do not raise the 64 MiB
endpoint cap post hoc.
