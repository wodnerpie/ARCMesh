# W62 isolated streaming AMTS load variant

Evaluation-only candidate: streaming field load over the W61 low-memory
baseline. Fresh files only: `tools/w62_*` (runner, stream header, probe,
tests, five build bats, evaluator, freeze script) and this report under
`Docs/07_validation/w62_*.md`. No production code, defaults, `AGENTS.md`,
or prior W52–W61 artifacts were modified; nothing was deleted,
installed, downloaded, reconstructed, or run on GPU. Build/evidence:
`D:/ARCMesh/W62-diag-20261212/` (dev builds, manual reps, dev evaluator)
and `D:/ARCMesh/W62-prospective-20261212/` (frozen preregistration,
prospective binaries, `results/` incl. LF `SHA256SUMS`, 201 entries,
re-verified after the run: 0 CR bytes introduced by the writer, 0
mismatches by evaluator recompute and independent `sha256sum -c`;
`SHA256SUMS` file SHA-256
`a9328624d937c377b7eb04ee5c85322d6f0c32abe6ec98fbc7e7a04a3abca7fc`).

Inputs: fresh disjoint synthetic fields only — dev series `wd*`
(pre-freeze) and prospective series `wp*` (generated only inside the
single frozen prospective run). No real/closed/reserved/W5/blind or
retained inputs.

## Decision-relevant conclusion

1. **Streaming load removes the dense-field load floor, byte-identical.**
   Matched arms (identical W61 extractor/W56/W54 stages; only the load
   stage differs) under the same W60 512 MiB whole cap, uninstrumented
   builds, median of 3 cold launches: dense prospective field whole
   process peak (parent-measured PeakPagefileUsage) **162,410,496 ->
   104,144,896 B (-35.9 %)**, exceeding the frozen >=20 % gate (dev
   analog -33.6 %). Final PLYs are byte-identical base-vs-cand on every
   field/rep; direct probe buffered-vs-stream pre-orientation PLYs and
   stats are identical on all six prospective fields; worker runtime
   medians hold (dense 2.361 -> 2.412 s, +2.2 %; sparse 1.060 -> 1.060 s).
   At the frozen discriminating dense cap (131 MiB, midpoint of the dev
   medians) the candidate publishes while the baseline refuses at load
   preflight (`W59_FAIL_MEMORY_CAP_LOAD`, exit 10).
2. **Prospective primary gates: 186/186 pass.** One further check is a
   **separate outstanding endpoint that FAILED and is not counted above**:
   the 64 MiB whole-cap sparse-field publication test. Both arms refuse
   at orient (`W59_FAIL_MEMORY_CAP_ORIENT`, exit 10, unpublished, Job
   zero); the candidate clears load+extract under 64 MiB (extract
   sampler median 35.1 MB) but the unchanged W54 orient stage needs
   more than the cap allows (whole peaks ~75 MB). This is the same
   structural floor W61 recorded for psbig. Per scope, no cap was
   raised and no orientation change was made here; the endpoint stays
   explicitly outstanding for a separate orient-memory workstream
   under a new preregistration.
3. **Semantics and supervision are preserved.** SHA-256 is verified
   before decode (streaming, fixed buffer, stable handle); the decode
   pass rehashes the exact bytes consumed and checks the payload FNV
   before any extraction use. Malformed/truncated/trailing inputs,
   hash mismatch, concurrent write/rename/delete during the held load
   handle, memory-cap refusals, and a pre-existing destination sentinel
   all refuse/preserve as gated. Zero Job members on every launcher arm;
   the only nonzero SEH is the deliberate fault-inject control
   (exit 11, `W59_FAIL_HARDWARE_FAULT`); publish-inject preserves staged
   evidence in its attempt directory.

Sparse whole peak is unchanged (+0.2 % prospective median, within the
frozen <=1.05x no-regression gate): its whole peak is set downstream at
orient (~75 MB), while the load-stage saving is real but small
(checked demand 22,693,004 -> 11,434,048 B; load-stage sampler peaks
fall accordingly). The dense whole peak is now likewise downstream-set
(~104 MB with a 63.0 MB load demand), so further whole-peak reduction
needs orient/audit memory work, not more load streaming.

## Frozen method (candidate `tools/w62_runner.cpp` + `tools/w62_stream_load.hpp`)

Matched-pair design: the baseline worker is the pristine
`tools/w59_runner.cpp` (full-buffer load) and the candidate is a copy
whose load stage only is replaced; both link the identical W61
`marching_cubes.cpp` TU (own-TU compile precedes the runner compile in
both bats) and run the identical W56 combine options (conflict-local
on, `minWeight` 1.1, orient budget 2^30) under the unchanged W60
launcher (pristine `tools/w60_runner.cpp`, built as in W60). The W59
launcher is never invoked: evaluation drives workers only in `worker`
mode through W60, and the candidate binary additionally refuses its
embedded `launch` mode at `main` (exit 2).

Streaming load sequence over one stable handle
(`CreateFileW(GENERIC_READ, FILE_SHARE_READ|FILE_FLAG_SEQUENTIAL_SCAN)` —
no write/delete sharing, so concurrent writers, deleters and renamers
are denied while held):

1. Streaming SHA-256 pass in fixed 64 KiB chunks; mismatch (including
   an empty expected hash) refuses with `W59_FAIL_INPUT_HASH` before
   any decode or header-sized allocation.
2. Optional test-only hold (`--hold-load-ms`, default 0) with the
   handle still open.
3. Rewind the same handle; buffered streaming decode (single 64 KiB
   buffer). Header scalars are validated first — magic/version,
   finite `voxelSize > 0`, finite `truncation >= 0`, `blockSize >= 1` —
   and every size product (`blockSize^3`, `24 + voxels*12`,
   `blockCount*blockBytes`, `payload+44`) is overflow-checked uint64
   arithmetic that must equal the actual file size exactly (truncation
   and trailing bytes rejected) **before** any allocation sized by
   header lengths. Blocks are then filled in file order (bulk voxel
   reads; `FusionVoxel` layout is static-asserted to the three 32-bit
   file fields, reproducing the baseline field-wise decode bit for bit).
4. The reader simultaneously rehashes (pass-2 SHA-256 over exactly the
   bytes consumed) and recomputes the format FNV-1a payload checksum.
   Trailer FNV equality, exact full-file consumption, and pass-2 ==
   expected SHA are all required before the field is returned; the
   caller's `FusionResult` is assigned only on full success (sentinel
   contract verified in native tests).

Load preflight now uses the checked live demand actually incurred:
`blockCount*(sizeof(FusionBlock) + voxelsPerBlock*sizeof(FusionVoxel))
+ 65536` (saturating), replacing `fileSize + decoded`. The peek is
advisory only (36-byte stack buffer, allocates nothing; the verified
decode revalidates everything). Overflowed size claims saturate the
demand to `UINT64_MAX` so any whole cap refuses at preflight; other
invalid headers fall back to file size and are refused by the decode.
On the prospective dense field the checked demand halves exactly:
125,627,004 B-class baseline demand vs 63,001,024 B streaming (delta ==
fileSize − 65,536, gated).

W60 launcher check: its hashing already streams — `hashHandle`
(`tools/w60_bounded.hpp` lines 357–386) reads through a fixed
`char buf[65536]` stack buffer for the field, staged PLY and final PLY;
no full-buffer copy exists to move the peak into. Measured separately
every launch by parent-process polling (median launcher
PeakPagefileUsage ≈1.15 MB in both arms on both rep fields, gated
<=1.25x + 4 MiB), confirming no peak displacement. (Field *generation*
in the probe setup path buffers its output file in memory; that is
unmeasured setup, identical for both arms, never a measured endpoint.)

## Evidence

### Native tests (pre-freeze, frozen count)

`w62_tests.exe` **56/56** (0.5 s): SHA-256 known answers through the
streaming hasher; small crafted + generated (>64 KiB, chunk-crossing)
field stream-vs-reference deep parity and re-encode byte equality;
zero-block edge; malformed matrix (bad magic/version, short,
truncated, trailing byte, FNV flip, blockSize 0/overflow, blockCount
huge/+1, voxelSize NaN/0/negative, truncation NaN/negative — each
rejects leaving a sentinel `FusionResult` untouched, overflow cases
without `bad_alloc`); SHA mismatch classified distinctly; concurrent
CreateFileW-write/DeleteFileW/MoveFileW denied during the held handle
while reads succeed and the load still completes with parity;
estimator demand equality, file-minus-chunk saving, and the
preflight window (old demand refuses where new demand fits).

### Dev evaluator (pre-freeze)

`--dev` on disjoint `wd*` fields: **183/183** gates, 47.4 s internal
(48.0 s shell). Dev analogs foreshadow prospective: `wddense` peak
166,047,744 -> 110,247,936 B (-33.6 %, wall +5.1 %); `wdsparse`
71,581,696 -> 72,794,112 B (+1.7 %, wall -2.3 %); discriminating cap
(pass/fail) behaved as frozen; endpoint failed at orient in dev too —
recorded then, unchanged by prospective.

### Prospective evaluation (single frozen run, 186/186 primary, 47.3 s internal)

Preregistration verified before any prospective field was generated
(42 hashes: all W62/vendored sources and build bats, W59/W60/W61/W56/
W54 dependencies, production geometry TUs, `AGENTS.md`, all five
prospective binaries, `w61_audit.py`). 47.9 s evaluator shell wall.
Evaluation JSON SHA-256
`eb01b640e8edf3ffcfb8716ba8955009eb4c3cdce86d842a3f57ba7b84435114`.

| field | median peak private B (base -> cand) | median worker wall s | checked load demand B (base -> cand) | launcher peak poll B (base -> cand) |
|---|---:|---:|---:|---:|
| wpdense (dense, rep) | 162,410,496 -> 104,144,896 (**-35.9 %**) | 2.361 -> 2.412 | 125,627,084 -> 63,001,024 | 1,150,976 -> 1,138,688 |
| wpsparse (sparse large, rep) | 75,362,304 -> 75,522,048 (+0.2 %) | 1.060 -> 1.060 | 22,693,004 -> 11,434,048 | 1,146,880 -> 1,150,976 |
| wp1 (control) | 13,336,576 -> 9,736,192 | 0.118 -> 0.144 | — | — |
| wp2 (control) | 24,145,920 -> 18,571,264 | 0.391 -> 0.331 | — | — |
| wppert (control) | 52,785,152 -> 39,952,384 | 0.805 -> 0.875 | — | — |
| wpadj (control) | 2,723,840 -> 2,674,688 | 0.021 -> 0.024 | — | — |

All final PLY parities equal (single arms and 3-rep sets); direct
buffered-vs-stream parity equal on all six fields with stream
SHA-pass1 == pass-2 == field SHA and FNV ok. Discriminating dense cap
137,363,456 B: baseline refuses at load (`W59_FAIL_MEMORY_CAP_LOAD`,
failed attempt preserved), candidate publishes (peak 104,140,800 B).
Fault arm (wp1): exit 11 hardware-classified, unpublished. Publish-
inject (wp2): exit 3, staged PLY preserved with hash equal to the
generous-arm candidate final. Hash-mismatch direct arm: exit 10
`W59_FAIL_INPUT_HASH`, no output. Truncated/trailing launcher arms:
exit 10 `W59_FAIL_PHASE_EXCEPTION`, unpublished. Sentinel arm: exit 3
`DESTINATION_EXISTS`, sentinel bytes intact. Concurrent arm (wp2,
`--hold-load-ms 6000`): CreateFileW write, read+write and MoveFileW
rename all denied during the hold; launch then publishes with parity
and Job zero. Every launch: affirmative zero with singleton PID
during, clean exit; exactly one nonzero SEH (the fault control).
Independent audits of dense+sparse candidate finals: 0 non-manifold,
0 misoriented. No leftover worker/launcher processes.

### Outstanding endpoint (separate, FAILED)

64 MiB whole-cap sparse publication (`wpsparse`, 67,108,864 B): base
and candidate both exit 10 at orient
(`W59_FAIL_MEMORY_CAP_ORIENT`), unpublished, Job zero (parent peaks
62,631,936 / 62,623,744 B at refusal). The candidate satisfied the cap
through load and extract; the binding constraint is the unchanged W54
orient demand (whole peaks ~75 MB). No cap raise, orientation change,
or retune was performed in W62. This endpoint remains open and
requires its own preregistered workstream (low-memory orient/audit,
or a re-derived cap between measured whole peaks — choosing either
now would be post-hoc tuning).

## Commands and timings

Every shell command was wall-timed (bash `date +%s%N`, appended to
`D:/ARCMesh/W62-diag-20261212/wall.log`): 25 timed commands, total
≈300 s counted per command (parallel builds counted per command, as
in W61). Slowest single command: dev evaluator shell 47.98 s
(prospective evaluator 47.92 s; slowest internal launch 6.41 s, the
6 s concurrent-hold arm). Ten MSVC builds 14–19 s each
(objects/cwd/TMP confined to `D:/ARCMesh/W62-*/build-*/`).

```text
tools/w62_build_tests.bat && build-tests/w62_tests.exe <workdir>     (56/56)
tools/w62_build_probe.bat / w62_build_base_worker.bat / w62_build_cand_worker.bat / w62_build_launcher.bat
python tools/w62_evaluate.py --dev --out-root D:/ARCMesh/W62-diag-20261212/dev-eval1   (183/183)
W62_*_BUILD=D:\ARCMesh\W62-prospective-20261212\build-* tools/w62_build_*.bat           (frozen binaries)
python tools/w62_freeze.py --root D:/ARCMesh/W62-prospective-20261212                  (42 hashes)
python tools/w62_evaluate.py    (THE single prospective run, 186/186 primary + endpoint outstanding)
```

Frozen hashes: `PREREGISTRATION.json` in the prospective root
(file SHA-256
`8172890ce8b6552ea4d921034824742ab91b84e0a2e1c0702e0652bc68168331`;
candidate worker `62b51fb8…`, baseline worker `5d87461b…`,
launcher `955e8a23…`, probe `776ab2a7…`, tests `bd0db8d8…`).
Outputs: `results/w62_evaluation.json` + `results/SHA256SUMS`
(LF, 201 entries, 0 mismatches). The prospective results directory
is non-fresh and the evaluator refuses to rerun into it; any follow-up
needs a new preregistration (none was made).

## Limitations

- **Sparse whole peak is orient-set.** Streaming halves checked load
  demand on the sparse field, but whole-process peak moves +0.2 %
  (noise-level) because W54 orient/audit allocations (~75 MB) dominate.
  The 64 MiB sparse endpoint therefore still fails at orient (above).
- **Dense floor moved downstream.** With the load transient gone
  (63.0 MB demand), the candidate dense whole peak (~104 MB) is set by
  extract/orient stages over the live decoded field + mesh. Further
  reduction needs orient-memory work; extraction (W61) and load (W62)
  are no longer the binding levers from this evidence.
- **Synthetic AMTS v1 only.** No retained/real fields were run (by
  scope); format parity is against the W59 replica reader on generated
  fields, including the adjacent-infeasible fixture via the identical
  extractor TU. New header validations (finite voxelSize/truncation)
  are stricter than the replica reader, which accepted them silently;
  all evaluated legitimate fields satisfy them.
- The advisory preflight peek opens the file briefly (shared-read)
  before the SHA-verified decode. It allocates nothing and can only
  affect the refusal decision; correctness never depends on it because
  the decode revalidates from the SHA-checked stable handle.
- `--hold-load-ms` and the direct (launcher-less) worker invocation
  are test-only surfaces (default off); measured arms all ran under
  the W60 launcher with Job supervision.
- This is an evaluation candidate only. No production promotion, no
  default change, and no W54/W56/W60/W61 gate was modified.

## Decisive next step

Under a **new** preregistration (new prospective seeds, no reuse of
this record): (1) authorise a low-memory orient/audit pass as the
separate workstream that makes the 64 MiB sparse endpoint reachable,
deriving any discriminating cap from frozen stage-demand formulas
rather than analog fields; (2) decide production promotion of the
streaming load on its own broader gate set — the dense >=20 % target
is now met with byte-identical output, but this record alone (synthetic
fields, one frozen run) does not promote it. Do not rerun this frozen
suite, and do not raise the 64 MiB endpoint cap post hoc.
