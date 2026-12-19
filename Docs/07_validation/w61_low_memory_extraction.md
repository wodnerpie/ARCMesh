# W61 isolated low-memory native extraction variant

Evaluation-only candidate in `tools/w61_lowmem/overlay/` (fresh files only
under `tools/w61_*`; this report under `Docs/07_validation/w61_*.md`).
No production code, defaults, `AGENTS.md`, or prior W52–W60 artifacts were
modified; nothing was deleted, installed, downloaded, reconstructed, or
run on GPU. Build/evidence artifacts: `D:/ARCMesh/W61-diag-20261212/`
(instrumented-baseline diagnostics, dev builds, dev evaluator run) and
`D:/ARCMesh/W61-prospective-20261212/` (frozen `PREREGISTRATION.json` /
`.md`, prospective binaries, `results/` incl. LF `SHA256SUMS`, 209
entries, re-verified after the run: 0 CR bytes, 0 mismatches;
`SHA256SUMS` file SHA-256 `b1e2651288ff482294b6ec476ce295c73084daf7563b1fb291e70b6f2cd147fc`).

Inputs: fresh synthetic development fields (dev `d*`/`ds*` specs) for
design measurement; read-only W52-allowlisted retained W29 synthetic
development-positive ordinary/thin-gap TSDFs **for regression only**
(hashes verified, `minWeight` 1.1, no new reconstruction); fresh
prospective `p*` fields generated only inside the single frozen
prospective run. No real/closed/reserved/W5/blind inputs.

## Decision-relevant conclusion

1. **The candidate materially lowers actual peak demand where extraction
   dominates, with byte-identical output.** Under the same W60 whole cap
   (512 MiB, uninstrumented matched builds, median of 3 cold launches):
   thin-gap process peak private (PeakPagefileUsage, parent-measured)
   **126,984,192 -> 88,317,952 B (-30.4 %)**; largest fresh field (psbig,
   sparse-band sphere, 77,354 loops) **113,569,792 -> 75,431,936 B
   (-33.6 %)**. Direct pre-orientation PLYs are byte-identical
   baseline-vs-candidate on every dev/prospective/retained field; W60
   final PLYs are byte-identical per field, and retained finals equal
   the W54 reference hashes (`617cf2fa…` ordinary,
   `abdf296e…` thin-gap) in both arms. Runtime medians improve or hold:
   thin-gap 1.412 -> 1.306 s, psbig 1.202 -> 1.061 s, ps3 1.792 ->
   1.757 s (all <= 1.25x gate).
2. **The frozen prospective record is 230/232 gates — a recorded
   failure, not a pass.** Two frozen gates failed and, per protocol,
   there was no tuning or retry:
   - `ps3:peak_reduction_ge20pct`: ps3 (dense signed-distance field)
     process peak is set at the **load** stage (~117.5 MB both arms,
     bytes+decode simultaneous), before extraction begins, so the
     whole-process peak cannot fall however much extraction saves
     (extract-stage sampler peak did fall 96,583,680 -> 63,000,576 B,
     -34.8 %). The prompt target fields are thin-gap and the largest
     fresh scale; both pass (conclusion 1). The frozen evaluator also
     gated ps3, and that gate as frozen failed. Reported as-is.
   - `psbig:disc_cap_candidate_publishes`: the frozen 64 MiB
     discriminating cap sits **below the candidate's whole-process
     peak** (median 75,431,936 B; orient-stage floor ~73 MB sampler
     peak, unchanged W54 orient allocations). The candidate cleared
     extraction under the cap (extract stage peak 34,254,848 B vs the
     baseline's extract refusal) but refused at orient
     (`W59_FAIL_MEMORY_CAP_ORIENT`, exit 10). The cap was derived from
     the dev dsparse analog (candidate peak 53.7 MB), whose orient
     floor is lower than psbig's; the derivation underestimated psbig.
     A discriminating cap must lie between the two whole peaks
     (here ~75–113 MB); choosing a corrected cap now would be tuning
     after a prospective failure, so none was run.
3. **Semantics are preserved where measured.** Joint conflict
   resolution, neighbour refinement, deterministic order, and stats are
   byte/stat-identical to the W53 baseline on every evaluated field,
   including thin-gap's 1 conflict loop and 33 winding loops and
   ordinary's 2 conflict loops / 18 winding loops (identical
   changed-triangle and search-node counts). Block-layout parity
   (blockSize 3/8/default) holds; the adjacent-infeasible fixture
   resolves jointly (2 loops, 1 cluster, 2 SF diagonals, 0
   non-manifold) in the probe, in all 6 axis permutations in the native
   tests, and under W60; the chord fixture passes all 48 orientations
   with misoriented <= legacy. Zero unexpected hardware faults (the
   single fault-inject arm is classified `W59_FAIL_HARDWARE_FAULT`,
   exit 11, SEH 3221225477); clean Job zero on every launch; the
   publish-inject control preserves staged evidence in its attempt
   directory (hash equal to the generous-arm final).

## Allocation diagnosis (pre-freeze, fresh dev fields)

An instrumented copy of the pristine W53 overlay (generated read-only by
`tools/w61_make_instrumented.py` into the diag dir; global operator-new
live-byte tracker + per-phase container snapshots) on fresh synthetic
fields identified the dominant overheads. At the largest dev scale
(ds3big, 59,860 loops, 12167 decoded blocks):

| phase | live alloc | note |
|---|---:|---|
| pass1_cells | 82.9 MB | decoded field dominates; cells vector 1.5 MB at ds3 scale |
| pass2_stored (peakSince) | 132.2 MB | storedLoops_ records 21.07 MB + payloads 9.58 MB (+ vector slack, vertexIds ~4 MB) |
| refine_owners | 139.6 MB live / 177.1 MB proc peak | owners map +17.2 MB over ~119,720 entries (~144 B/entry), built over **every** loop even when no loop needs refinement |

sizeof: LoopRecord 352 B, TriChoice 124 B, ScoredTri 200 B (plus two
heap vectors per candidate), EdgeKey 32 B, CellRecord 56 B. Refinement
domains were 0 on smooth dev fields; on retained fields they are small
(727 compact-candidate equivalents on thin-gap) but each baseline
candidate carries two allocations. Conclusion: **stored loop records
first, the all-loops owners map second**; vertex-id map and cell store
are minor. The candidate therefore streams perfect loops and retains
only imperfect-feasible + conflict loops (thin-gap: 35 of 71,582 loops;
ordinary: 20 of 14,154), and recomputes neighbour loops geometrically
instead of building an owners map (thin-gap: 203 neighbour
recomputations, one per deferred loop edge).

## Frozen method (candidate `tools/w61_lowmem/overlay/geometry/marching_cubes.{h,cpp}`)

Same `extractSurface` seam and `conflictLocalTriangulation` semantics as
W53; non-candidate modes (legacy fan, guarded DP, strict) keep the
baseline emission logic. In candidate mode, per loop in canonical cell
order: compute the guarded baseline; if perfect (non-degenerate,
sign-coherent, shared-face-free — the exact W53 preservation test) or
length <= 3, emit immediately. Otherwise defer compactly: cell
coordinates (3 x int64), loop cube-edges packed 4 bits/position in a
uint64, vertex ids in one flat arena, chosen triangulation, and
placeholder triangle slots already reserved in `triangles_` at the
correct sequential position (filled in place after resolution, through
the same winding/degenerate emission logic), so final triangle order
is byte-identical. Keys are recomputed from cell+edges on demand.
Cells are stored as coordinates only (24 B vs 56 B; values resampled in
pass 2); the extracted-cells set is populated only when
`splitDiagonalEdgeFans` is on (its only reader). Domains are
fixed-size compact candidates (no per-candidate heap vectors), sorted
by the identical cost tuple / diagonal / tris ordering. Conflict
clustering, joint DFS (same pruning, budget, node counting via the
identical cost tuple and SF-key sets), neighbour refinement
(<= 4 Gauss-Seidel passes in deferred order; incident-misorientation
against live deferred neighbours or static perfect-neighbour flips
recomputed per loop edge) and changed-triangle accounting follow the
W53 algorithms step for step; only the storage differs. Unresolved
clusters throw fail-closed with the same telemetry format (prefix
`w61 lowmem conflict-local:`). The candidate worker is the pristine
`tools/w59_runner.cpp` compiled with this overlay first on the include
path and this `marching_cubes.cpp` as its own TU (build log + binary
marker strings prove it: candidate worker contains `w61 lowmem`,
baseline contains `w53 conflict-local`, neither the other); it is
driven only in `worker` mode by the unchanged W60 launcher. W56 gates
(block validation, serialized-geometry) and W54 orientation are
unchanged.

## Evidence

### Dev tests (pre-freeze)

`w61_tests.exe` 23/23 (chord 48 orientations; adjacent pair + all 6
permutations; single infeasible; slab/pinch/split/two-sphere controls;
block-size/order invariance; budget-0 fail-closed; candidate+strict
rejected; streaming telemetry: sphere 0 deferred, adjacent exactly 2).
Dev evaluator (`--dev`, disjoint d-fields + retained): **212/212**,
42 s wall (thin-gap -30.5 %, dsparse -33.7 % median peaks — the dev
analog of psbig; dsparse discriminating cap passed there, foreshadowing
nothing about psbig's higher orient floor).

### Prospective evaluation (single frozen run, 230/232, 48.3 s internal)

Preregistration verified before any prospective field was generated
(45 hashes: all W61/vendored sources and build bats, W59/W60/W56/W54
dependencies, production geometry TUs, `AGENTS.md`, all six prospective
binaries, both retained fields). 48.98 s evaluator shell wall.
Evaluation JSON SHA-256 `f36b266392f9bab2bd69c37f64ababaacd5efab49a2b843258fb8d4f8bbf78d6`.

| field | V / F | direct PLY parity | final parity | median peak private B (base -> cand) | median worker wall s |
|---|---:|---|---|---:|---:|
| ps1 | — | equal | equal (single) | single-arm only | — |
| ps2 | — | equal | equal (single) | single-arm only | — |
| ps3 (dense) | 31,194 loops | equal | equal (3 reps) | 117,522,432 -> 117,514,240 (-0.007 %, **load floor**) | 1.792 -> 1.757 |
| psbig (sparse, largest) | 77,354 loops | equal | equal (3 reps) | **113,569,792 -> 75,431,936 (-33.6 %)** | 1.202 -> 1.061 |
| ppert | — | equal | equal (single) | single-arm only | — |
| padj | 14 / 14 | equal | equal (single) | — | — |
| ordinary (retained) | 14,795 / 28,246 | equal (`473ddb13…`) | equal, W54 hash `617cf2fa…` | single-arm | — |
| thin-gap (retained) | 75,959 / 142,583 | equal (`b8822e32…`) | equal, W54 hash `abdf296e…` | **126,984,192 -> 88,317,952 (-30.4 %)** | 1.412 -> 1.306 |

Extract-stage sampler peaks (same reps): thin-gap 126,984,192 ->
53,014,528 B; psbig 113,569,792 -> 36,225,024 B; ps3 96,583,680 ->
63,000,576 B. All success arms: misoriented-after 0, non-manifold 0,
parent peak == worker peak, singleton Job membership during, final Job
zero, staged verified, attempt contents exact. Fault arm (ps1):
exit 11, `W59_FAIL_HARDWARE_FAULT`, unpublished, zero verified.
Publish-inject arm (ps2): exit 3, `PUBLISH_INJECTED_FAILURE`, staged
PLY preserved in the attempt dir with hash equal to the generous-arm
candidate final, destination absent. Discriminating caps: thin-gap
100 MiB — baseline refuses at extract (exit 10,
`W59_FAIL_MEMORY_CAP_EXTRACT`), candidate publishes; psbig 64 MiB —
baseline refuses at extract, candidate refuses at orient (the second
failed gate). Independent Python audits of candidate finals
(ordinary/thin-gap/psbig/ps3): 0 non-manifold, 0 misoriented. No
leftover worker/launcher processes after the suite.

### Failed gates (complete list)

1. `ps3:peak_reduction_ge20pct` — dense-field load floor (above). The
   >=20 % whole-process target is met on thin-gap and psbig, the two
   fields the target names; the frozen gate also covered ps3 and
   failed there. No post-hoc re-scoping was applied to the record.
2. `psbig:disc_cap_candidate_publishes` — frozen cap mis-derived from
   the dev analog (above). No corrected cap was run.

## Commands and timings

Every shell command was wall-timed (bash `date +%s%N`); total timed
shell ≈ 340 s (sum of per-command wall times; parallel builds counted
per command). Slowest single command: the prospective evaluator shell,
48.98 s (slowest internal launch 2.257 s). Compiler builds ~10–17 s
each (12 builds across dev/prospective probe/tests/workers/launcher;
objects/cwd/TMP confined to `D:/ARCMesh/W61-*/build-*/`). Dev
evaluator 41.9 s; instrumented baseline build+run ~12.8 s.

```text
python tools/w61_make_instrumented.py D:/ARCMesh/W61-diag-20261212/instr-overlay
tools/w61_build_probe_instr.bat / tools/w61_build_probe_base.bat / tools/w61_build_probe_cand.bat
tools/w61_build_tests.bat && build-tests/w61_tests.exe
tools/w60_build_w59worker.bat (baseline worker) && tools/w61_build_cand_worker.bat && tools/w60_build_runner.bat
python tools/w61_evaluate.py --dev --out-root D:/ARCMesh/W61-diag-20261212/dev-eval1   (pre-freeze, 212/212)
python tools/w61_evaluate.py    (THE single prospective run, 230/232, exit 1)
```

Frozen hashes: `PREREGISTRATION.json` in the prospective root (45
entries; candidate worker `f98071ed…`, baseline worker `3c01cb02…`).
Outputs: `results/w61_evaluation.json` + `results/SHA256SUMS` (LF, 209
entries, re-verified 0 mismatches). The prospective results directory
`results/` is non-fresh and the evaluator refuses to rerun into it; any
follow-up needs a new preregistration (none was made).

## Limitations

- **Whole-process peak on dense fields is load-set.** With dense
  signed-distance AMTS inputs the worker's load transient (file bytes +
  decoded field simultaneously) exceeds extraction demand in both
  arms (dev ds3big: 176.0 vs 176.1 MB process peak despite -36.6 %
  extract-stage sampler peak). The extractor variant cannot lower that
  floor; a streaming field decoder in the worker (outside the
  unchanged-worker scope here) would be needed.
- **The new floor is downstream.** After streaming, whole peaks are set
  by unchanged W56 validate / W54 orient / audit allocations
  (psbig orient sampler peak ~73 MB; thin-gap orient ~85 MB). Further
  whole-peak reduction needs orient/audit memory work, not more
  extractor streaming. The vertex-id map and the sort/remap duplicate
  vertex array are retained (measured small: ~4 MB live at ds3big
  scale) to keep the seam byte-stable.
- Neighbour facts are recomputed geometrically (the unique cell across
  the shared face), which reproduces the baseline owners-map semantics
  on every evaluated field including permutations and retained fields;
  it is not a proof for configurations outside the cube-face topology
  the baseline itself relies on.
- Smooth prospective fields have no conflict loops and no winding
  loops; resolution evidence is padj, the chord/adjacent suites, and
  the retained fields (where stats match exactly).
- This is an evaluation candidate only. No production promotion, no
  default change, and no W29/W53/W54/W56/W60 gate was modified.

## Decisive next step

Under a **new** preregistration (new prospective seeds, no reuse of
this record): (1) scope the >=20 % whole-peak gate to extraction-
dominated fields as the target states (thin-gap-class sparse fields),
and report dense-field extract-stage sampler peaks separately instead
of gating the load-set process peak; (2) derive discriminating caps
from a frozen formula based on measured stage lower bounds (e.g.
between the candidate whole peak predicted by load+orient lower bounds
and the baseline extract demand), not from a single analog field;
(3) if whole-process peaks on dense production-like inputs must fall
further, authorise the two remaining levers separately — streaming
field decode in the worker and a low-memory orient/audit pass — since
extraction is no longer the binding constraint on either. Do not rerun
this frozen suite, and do not enable the candidate by default on this
evidence alone (recorded disposition: 230/232 with the two named
failures above).
