# W64 isolated compact native mesh-audit variant

Evaluation-only candidate: a compact drop-in `arcmesh::auditMesh`
translation unit (`tools/w64_mesh_audit.cpp`) replacing the baseline
`src/geometry/mesh_audit.cpp` (`std::map` edge set + disjoint sets)
with flat sorted keys, packed counters and sequential phases.
Fresh files only: `tools/w64_*` (`w64_mesh_audit.cpp`, `w64_probe.cpp`,
`w64_tests.cpp`, `w64_evaluate.py`, `w64_freeze.py`, five build bats)
and this report. No production code, defaults, `AGENTS.md`, runner, or
any prior W52–W63 artifact was modified; nothing was deleted,
installed, downloaded, reconstructed, or run on GPU. The candidate
worker links the **unchanged** `tools/w63_runner.cpp` (not copied)
with only the audit TU swapped. Build/evidence:
`D:/ARCMesh/W64-diag-20261212/` (stage-1 trace, dev builds,
`dev-eval1/`, `wall.log`) and
`D:/ARCMesh/W64-prospective-20261212/` (frozen preregistration,
prospective binaries, `results/` incl. LF `SHA256SUMS`, 147 entries,
re-verified after the run by evaluator recompute and independent
`sha256sum -c`: 147 OK, 0 CR bytes; `SHA256SUMS` SHA-256
`8cdf79fd16b14ea2777ef87b203e4595c15556577af92dd876b3512140d324cb`).

Inputs: fresh disjoint synthetic data only — dev series `w64d*`
(pre-freeze) and prospective series `w64p*` (generated only inside
the single frozen prospective run), for both direct audit probe
meshes and AMTS fields. No real/closed/reserved/W5/blind inputs and
no retained W29 fields in this workstream. The W63 suite was not
rerun.

## Decision-relevant conclusion

1. **Audit-only peak live allocation falls 55 %, target met with
   margin.** On every large prospective mesh the compact audit's
   median counting-allocator live peak is 0.448–0.453× the baseline
   (target ≤0.70×): ico7 (V 163,842 / F 327,680)
   26,306,971 → 11,796,558 B (−55.2 %); uv (114,722 / 229,440)
   18,373,743 → 8,259,918 B; torus (61,440 / 122,880)
   9,756,451 → 4,423,758 B; ico6 (40,962 / 81,920)
   6,504,403 → 2,949,198 B; open sheet (123,904 / 246,402)
   19,716,134 → 8,887,437 B. Median audit times also improve on
   every mesh (e.g. ico7 125.9 → 98.5 ms; uv 73.6 → 53.7 ms).
2. **All `MeshAudit` fields are preserved bit-for-bit where
   measured**, including edge orientation
   (forward/backward counts), the repeated-index denominator in
   `largestComponentFaceFraction`, vertex-index connectivity,
   tiny-component counting, Euler characteristic over used
   vertices, `signedVolume` bit patterns, and `boundaryEdgeList`
   exact content/order: 74/74 native differential checks against a
   renamed baseline oracle plus hand-computed semantic counts;
   probe field parity on all large meshes/reps; worker
   before/after audit triplets identical between arms on every
   field; final PLYs byte-identical base-vs-candidate everywhere.
3. **Whole-process peaks improve only modestly — reported
   separately, as they must be.** At the 512 MiB generous cap
   (matched W63-stack workers, only the audit TU differs), median
   whole peaks: sparse 39,100,416 → 37,826,560 B (−3.3 %),
   dense 85,180,416 → 84,910,080 B (−0.3 %); worker wall medians
   improve slightly (sparse 0.904 → 0.880 s, dense 2.470 → 2.380 s).
   The audit saving is largely absorbed by already-committed heap
   (process peak is a monotonic commit watermark), so the honest
   whole-process effect is small; the stage sampler does show the
   extract-stage transient falling (sparse extract-stage median
   37,814,272 → 32,714,752 B; serialize 38,113,280 → 29,143,040 B).
   At the unchanged 64 MiB whole cap the sparse field candidate
   publishes byte-identical to generous (peak 37,851,136 B); the
   W63-stack baseline also publishes (39,108,608 B) — as in W63,
   this endpoint is not audit-gated. 186/186 prospective gates
   pass; Job zero verified on every launch; the only nonzero SEH
   is the deliberate fault-inject control, with failed evidence
   preserved.

## Stage-1 isolation (pre-design, dev)

Before writing the compact TU, the baseline audit was measured in
isolation on fresh synthetic dev meshes with a counting global
`operator new` in the probe (requested-byte live peak inside a
snapshot window around each call):

| dev mesh | V / F | edges | baseline live peak B | median ms |
|---|---:|---:|---:|---:|
| w64dico6 | 40,962 / 81,920 | 122,880 | 6,504,403 | ~27 |
| w64dico7 | 163,842 / 327,680 | 491,520 | 26,306,971 | ~128–158 |
| w64dtorus | 41,472 / 82,944 | 124,416 | 6,718,819 | ~22 |
| w64duv | 64,442 / 128,880 | 193,320 | 10,417,663 | ~44 |
| w64dsheet | 102,400 / 203,522 | 305,921 | 16,450,982 | ~54 |

All-in this is ~53 B per distinct edge at ico7: the `std::map`
node (~48–49 B/edge) coexists with the disjoint sets (8V:
uint32 parent + uint32 rank), the `vector<bool>` seen set, the
roots vector (sources grow past the used count), and a
per-component `std::map`. That is material against any 30 %
target, so the compact TU was implemented (no quantified stop).

## Frozen method (`tools/w64_mesh_audit.cpp`)

Drop-in TU, same signature and field definitions, phases sequential
with each phase's storage released before the next allocates (peak
= max of phase peaks, not the sum):

- **Edges.** One flat `uint64` array of undirected keys
  `(min<<32)|max` for non-repeated triangles (8 B × 3F), sorted and
  unique-compacted in place (E distinct). Forward/backward counts
  (2×uint32 = 8E) are filled by a second triangle pass using
  branchless binary search over the sorted keys. Classification
  scans counters in key order — exactly the baseline `std::map`
  lex order — so `boundaryEdgeList` order is bit-identical; the
  list is reserved to its exact counted size. Peak of this phase:
  24·F_nonrep + 8E (+ retained boundary list).
- **Connectivity / used / volume.** Disjoint sets with uint32
  parent + uint8 rank (rank is bounded by ⌊log2 V⌋, so uint8 cannot
  overflow for any allocable mesh) and a uint8 seen array; joins,
  used counting and the divergence volume sum run in triangle
  order with the baseline's exact `dot(pa, cross(pb, pc))`
  expression, preserving summation order and signed-volume bits.
  Partition identity (hence component counts) is independent of
  union order, as in the baseline.
- **Components.** Rank/seen are released, then one uint32 root per
  non-repeated triangle is collected under the parent array
  (4F), the sets are released, and sorted-root run lengths give
  `components`, `largestComponentFaces`, and `componentsLe8Faces`.
  Distinct roots over triangles equal distinct roots over used
  vertices (every used vertex lies on a non-repeated triangle
  sharing that root).
- **Exact semantics preserved:** empty-vertices early return
  (triangles count kept, everything else zero); repeated-index
  triangles counted and excluded from edges/connectivity/volume
  but included in the `largestComponentFaceFraction` denominator
  (`largest / mesh.triangles.size()`); Euler over used vertices;
  misoriented = total-2 edges with both incidences one way;
  non-manifold = total > 2. Forward/backward counters are uint32
  exactly as baseline. Out-of-range triangle indices remain
  unchecked (baseline `operator[]` UB; documented, not tested as
  defined behaviour).

No other phase changed: candidate worker = pristine
`w63_runner.cpp` + compact audit TU; baseline worker = same runner
+ baseline audit TU; unchanged W60 launcher supervises every
measured launch.

## Evidence

### Native differential tests (pre-freeze, frozen count)

`w64_tests.exe` **74/74** (0.09 s): every case compares all fields
against the embedded baseline oracle (doubles by bit pattern,
boundary list exact) plus hand-computed semantic expectations —
empty (both, verts-with-tris early return, verts-no-tris), single
triangle, tetra outward/inward/one-face-flipped, open sheet,
sheet with vertex renumber + face shuffle + cyclic rotations,
non-manifold shared edge, duplicate same/opposite/triple
triangles, repeated-index mixed with tetra (denominator check:
fraction = 4/6 exactly, repeated-only vertices not "used"),
all-repeated, two disconnected tetrahedra, vertex pinch (shared
vertex ⇒ one component), pinch + disconnected, 11 tiny/large
components, cavity (opposite-winding inner tetra, net volume),
high-degree edge (500 triangles on one edge, 1001 edges),
360-triangle vertex fan, Möbius strip, UV sphere under 3
permute/shuffle/rotate seeds, scrambled windings, collinear
zero-area, coincident positions with distinct indices, sheet +
50 unused vertices, vertex-pinch triangle pair, closed torus,
duplicate geometry by distinct indices (two components — index
connectivity), square diagonal both ways, large permuted/flipped
sheet, and NaN position (no finiteness check in baseline; volume
bits still match).

### Dev evaluator (pre-freeze)

`--dev` on disjoint `w64d*` fields/meshes: **183/183** (35.5 s
shell). Dev analogs: probe audit peaks −55 % on all five meshes,
endpoint at 64 MiB published byte-identical in both arms.

### Prospective evaluation (single frozen run, 186/186)

Preregistration verified before any prospective field/mesh was
generated (46 hashes: all W64 sources/build bats, W63/W62/W59/W60
dependencies, production geometry TUs, `AGENTS.md`, all five
prospective binaries). 35.9 s evaluator shell wall (35.2 s
internal; slowest internal launch 2.848 s). Evaluation JSON
SHA-256 `528e235345b6da09815ef46e1a224af28c73b6197fd114d4c63b632624d591d5`.

| prospective probe mesh | V / F | live peak B (base → cand) | median ms | whole-process peak B (single-arm processes) |
|---|---:|---:|---:|---:|
| w64pico7 | 163,842 / 327,680 | 26,306,971 → 11,796,558 (−55.2 %) | 125.9 → 98.5 | 58,892,288 → 26,017,792 |
| w64puv | 114,722 / 229,440 | 18,373,743 → 8,259,918 (−55.0 %) | 73.6 → 53.7 | 43,507,712 → 22,884,352 |
| w64ptorus | 61,440 / 122,880 | 9,756,451 → 4,423,758 (−54.7 %) | 32.4 → 28.3 | 22,573,056 → 12,259,328 |
| w64pico6 | 40,962 / 81,920 | 6,504,403 → 2,949,198 (−54.7 %) | 27.0 → 22.9 | 15,286,272 → 8,945,664 |
| w64psheet | 123,904 / 246,402 | 19,716,134 → 8,887,437 (−54.9 %) | 66.9 → 56.1 | 44,965,888 → 22,282,240 |

Whole-process single-arm peaks are the probe process
`PeakPrivateUsage` after mesh generation + audit (separate
processes per arm); audit-only live peaks are the counting
allocator's requested-byte peaks. Both are reported; neither is a
substitute for the other. (Retained after-call live bytes:
0 B closed meshes both arms; sheet boundary list
12,831 → 11,271 B, exact-reserve vs growth overallocation.)

| field | V / F extracted | median whole peak B (base → cand) | median worker wall s | final PLY SHA-256 (both arms) |
|---|---:|---:|---:|---|
| w64psparse (sparse, rep) | 77,352 / 154,700 | 39,100,416 → 37,826,560 (−3.3 %) | 0.904 → 0.880 | `3dd940f4…b35f1` |
| w64pdense (dense, rep) | 46,366 / 92,728 | 85,180,416 → 84,910,080 (−0.3 %) | 2.470 → 2.380 | `aa0978f8…240` |

Endpoint (both arms, unchanged 67,108,864 B whole cap): candidate
publishes, final byte-identical to generous (`3dd940f4…`), parent
peak 37,851,136 B, stage peaks B [load 15,249,408; extract
31,481,856; validate 26,341,376; orient 34,140,160; serialize
29,102,080], Job zero, misoriented/non-manifold after 0/0.
Baseline (W63 stack, baseline audit) also publishes byte-identical
at 39,108,608 B. Controls w64p1/w64p2/w64ppert: byte parity,
extract-stats and audit-triplet parity in both arms. Fault arm
(w64p1): exit 11 hardware classification, failed attempt preserved
(manifest present). Publish-inject (w64p2): exit 3, staged PLY
preserved with hash equal to the generous candidate final.
Hash-mismatch: `W59_FAIL_INPUT_HASH`, no output.
Truncated/trailing: exit 10 phase exception, unpublished, attempt
directories preserved. Sentinel: `DESTINATION_EXISTS`, bytes
intact. Every launch: affirmative Job zero with singleton PID;
exactly one nonzero SEH (the fault control). Independent audits
(dense, sparse candidate finals): 0 non-manifold, 0 misoriented.
No leftover processes.

## Commands and timings

Every shell command was wall-timed (bash `date +%s%N`, appended to
`D:/ARCMesh/W64-diag-20261212/wall.log`): 27 valid timed entries,
total ≈248.0 s counted per command (parallel builds counted per
command, as in W61–W63). Slowest single command: prospective
evaluator shell 35.8 s. MSVC builds 3.8–17.9 s each (five
prospective builds in parallel; objects/cwd/TMP confined to
`D:/ARCMesh/W64-*/build-*/`). One garbled first wall-log entry is
retained evidence of an MSYS `/c`-conversion mis-invocation that
built nothing; the corrected `//c` build follows it in the log.

```text
tools/w64_build_probe.bat            (W64_AUDIT_TU selects baseline vs compact TU)
tools/w64_build_tests.bat / w64_build_base_worker.bat / w64_build_cand_worker.bat / w64_build_launcher.bat
python tools/w64_evaluate.py --dev --out-root D:/ARCMesh/W64-diag-20261212/dev-eval1   (pre-freeze, 183/183)
W64_*_BUILD=D:\ARCMesh\W64-prospective-20261212\build-* tools/w64_build_*.bat           (frozen binaries)
python tools/w64_freeze.py --root D:/ARCMesh/W64-prospective-20261212                  (46 hashes)
python tools/w64_evaluate.py    (THE single prospective run, 186/186)
sha256sum -c SHA256SUMS         (independent re-verification, 147 OK)
```

Frozen hashes: `PREREGISTRATION.json` in the prospective root
(file SHA-256 `fc9a4e79c4406134fa4d793c93acf194c733d87ea8933754812ec7d5120dffa3`;
candidate worker `f11ef3a3…`, baseline worker `3fd182b6…`,
launcher `16b2bae7…`, probe `a2c5c3be…`, tests `2d9b7ea8…`;
compact audit source `4abf5b74…`). Outputs:
`results/w64_evaluation.json` + `results/SHA256SUMS` (LF, 147
entries, 0 mismatches by recompute and by independent
`sha256sum -c`). The prospective results directory is non-fresh
and the evaluator refuses to rerun into it; no retuning or retry
was made after the freeze, and no W63 suite was rerun.

## Limitations

- **Audit-only ≠ whole-process.** The −55 % figure is requested-byte
  live peak inside the audit call (counting `operator new` in the
  probe only; worker binaries use the normal CRT allocator).
  Whole-process commit peaks move far less (sparse −3.3 %, dense
  −0.3 % medians) because load/extract commits dominate and freed
  blocks are reused. The 64 MiB endpoint was already met by the
  W63 stack; W64 does not change endpoint capability, and the
  dense field remains ~85 MB whole-process, above 64 MiB.
- **CPU trade:** binary-search edge counting is O(F log E) with
  cache-random accesses. It measured faster than the map on every
  tested mesh (including high-degree and permuted cases), but a
  pathological triangle order could erode that margin; the
  1.25× timing gates passed with headroom everywhere here.
- **Oracle risk:** the differential oracle is a renamed
  transcription of the baseline compiled in the same binary. It is
  backed by hand-computed semantic expectations in 74 checks,
  worker audit-triplet parity on field meshes, byte-identical
  finals, and independent Python audits — but a misreading shared
  by transcription and compact implementation would only be caught
  by those semantic/worker checks, which is why they are included.
- **Undefined inputs stay undefined:** out-of-range triangle
  indices are UB in baseline and here (unchecked `operator[]`);
  uint32 direction counters wrap identically at >4·10⁹ incidences
  on one edge (not allocable in practice).
- **Boundary lists are mandated output:** open meshes still
  allocate O(boundary) retained storage (exact-reserved here,
  growth-allocated in baseline); the target was met even on the
  sheet because edges dominate.
- **Synthetic only**, disjoint `w64p*` fields/meshes (icosphere
  graphs reuse the dev topology at equal subdivisions with
  disjoint transformed/perturbed geometry; torus/uv/sheet/field
  parameters all differ). No retained-field regression was run in
  W64. The concurrent-hold arm was not rerun (launcher and runner
  unchanged except the audit TU); Job zero was verified on every
  launch that did run.
- This is an evaluation candidate only. No production promotion,
  no default change, and no W54/W56/W59/W60/W61/W62/W63 gate was
  modified.

## Decisive next step

The compact audit is **ready for an opt-in integration path**: it
is a pure TU swap (same symbol, no API/config change), with
bit-for-bit field parity and a halved audit live peak. Under a
**new** preregistration (new prospective seeds, no reuse of this
record): (1) decide production promotion of the combined
W61+W62+W63+W64 stack — a TU swap in the production build plus the
retained-field and existing test-suite regressions that W64
deliberately did not run; (2) if lower whole-process floors are
needed, the audit is no longer the lever on field pipelines
(whole peaks are set by load/extract/validate commits) — authorise
extract/validate-stage work separately, deriving any cap from
frozen stage-demand formulas, not analog fields. Do not rerun
this frozen suite, and do not raise the 64 MiB endpoint cap
post hoc.
