# W58 bounded native CPU runner — fixing the two W57 failures (evaluation only)

Isolated successor in `tools/w58_bounded/` (fresh files only;
diagnostics in `tools/w58_diag/`). Prior W53–W57 code, docs,
`AGENTS.md` and production untouched (dependency hashes re-verified
against the W57 freeze after the run). Evidence:
`D:/ARCMesh/W58-bounded-20261212/` (frozen `PREREGISTRATION.md`,
build, logs, `results/` incl. LF `SHA256SUMS`, 166 entries) and
diagnosis artifacts in `D:/ARCMesh/W58-diag-20261212/`.
Inputs: only fresh synthetic in-worker sphere fields (prospective
t1–t3, disjoint from all W57/dev/diagnostic fields). No retained,
real, closed, reserved or blind inputs; no reconstruction, GPU,
downloads, commits or deletions.

## Decision-relevant conclusion

1. **Both W57 failures are root-caused, not patched over.**
   (a) The forced-extract test failure was a test-design bug, not an
   enforcement bug: cold, the small-sphere extraction transient commit
   peak is *exactly* baseline+4MiB (7,380,992 B peak vs 7,385,088 B
   limit in the instrumented probe), so the old assertion sat on a
   razor edge; warm, allocations are served from already-committed
   free heap segments (`_heapmin` returns 0 and changes nothing), so
   success inside the budget is correct Job behaviour.
   (b) The orient 0xC00000FD was stack-growth commit starvation:
   fault address ≈ RSP on the stack guard page ~20 KiB below the
   initial stack top, identical for 1 MiB and 8 MiB stack reserves;
   precommitting as few as 4 stack frames before any cap converts it
   to clean `bad_alloc`, while a larger reserve alone does not.
   W57 counted it as graceful CAP_ORIENT through a blanket SEH
   shield — that masking is removed.
2. **The successor refuses cleanly before unsafe exhaustion and
   passes its single frozen prospective suite 558/558** (55 launches,
   11.7 s, exit 0; frozen in `PREREGISTRATION.md`, no tuning/retries).
   Stage-forced deltas (lowerBound//4) refuse by preflight in cold
   and warm workers with zero SEH; a whole-cap arm sized between the
   measured load and extract peaks refuses by actual `bad_alloc`
   during extraction under a launcher-owned hard cap held through
   write and exit; generous whole-cap output is byte-identical to
   unbounded on all three fields; serialize-stage limits are now
   reported and enforced; a deliberate fault-inject arm proves
   hardware faults are a distinct failure (exit 11), never a refusal.
3. **Containment is still not an algorithmic memory reduction**
   (unchanged from W57, deliberate): with sufficient budget the
   algorithm allocates identically to unbounded and peaks match.

## Diagnosis evidence (pre-freeze, `tools/w58_diag/`)

Tight loops first: `w57_tests.exe <freshDir>` reproduced 21/22 twice
(test 4 got `W57_OK`); `w57_runner` s2 orient-forced reproduced
sehCode 3221225725 (0xC00000FD) 2/2, s2 extract-forced refused cleanly.

| hypothesis | prediction | result |
|---|---|---|
| H1 reused heap avoids commit | warm succeeds, cold refuses at +4MiB; `_heapmin` no-op | **Supported.** Cold+sampler extract refuses 3/3 (allocation request would exceed); warm (512MiB-fail + 16MiB churn + unbounded combine) succeeds 3/3. `_heapmin` ret=0, private unchanged (±8KiB) in every probe. Cold no-sampler success peak = limit exactly (delta 4,194,304 B). Large single allocations still fail cleanly under +4MiB after free (baseline probe). |
| H2 job commit starvation blocks stack growth | fault at stack guard; precommit fixes; bigger reserve doesn't | **Supported decisively.** Instrumented runner copy: faultInfo0=1 (write), faultAddr−stackAlloc ≈1,032,152 in a 1MiB reserve (≈16KiB below top), fault≈RSP. 8MiB reserve: still SEH, fault ≈20KiB below top. Precommit 48 and 200 frames: seh=0 clean CAP_ORIENT 2/2 each; even 4 frames (~16KiB) converts. Threshold is one guard-expansion chunk. |
| H3 broad SEH misclassification | any SEH under cap → CAP code | **Supported by code + injection.** W57 shield mapped status 4 + cappedInStage → cap code for every fault type. Null-deref injection captures 0xC0000005/faultAddr=0. In-process (no shield) orient cap gave clean bad_alloc, showing the shield was load-bearing only because of H2. |
| H4 sampler thread causes the fault | removing sampler removes SEH | **Rejected.** No-sampler runner copy still SEH (and once crashed hard, exit 0xC0000409, in the handler path — itself evidence against continuing allocation-heavy handling after a stack fault). Sampler presence does shift the cold extract borderline (heap layout), which is part of H1. |
| H5 reserve-size fix | /STACK:8MiB alone fixes | **Rejected** (above): reserve ≠ commit; guard expansion still needs commit under the exhausted cap. |

Minimisation: probe modes `heap-cold/warm/baseline`,
`orient-noshield/shield/precommit/sampler-*`, `fault-inject`
(`tools/w58_diag/w58_probe.cpp`) and the instrumented runner copy
(`w58_runner_dbg.cpp`, faultAddr/RSP/RIP + sampler/precommit toggles)
are retained under `tools/w58_diag/` as clearly-marked diagnostics,
not shipped code. Logs: `D:/ARCMesh/W58-diag-20261212/logs/`.

## Fix design (`tools/w58_bounded/`)

- **Stack precommit before any cap**: `w58::precommitStack()` touches
  384×4KiB frames (~1.6MiB committed, stays committed) at worker/test
  start; binaries link `/STACK:4194304`. Deep paths (solver,
  unwinding, report formatting) reuse committed pages instead of
  needing a commit a saturated cap would refuse.
- **Preflight refusal before exhaustion**: allocation-free rigorous
  lower bounds on simultaneous live demand per stage (extract:
  subset bracketing-cell count × cells/loops/vertices/maps/sets
  bytes; validate: 24V; orient: max of float-mesh+sorted,
  +faceKeys/order/rank, +output-copy phases; serialize: PLY body
  reserve 28V+13F; load: file bytes + decoded field, or window
  blocks). Refuse iff `baseline + lowerBound + reserve(2MiB) > limit`,
  before payload allocation; the reserve stays untouched for
  exception/report paths. Bounds are conditional on the stage being
  reached successfully (preceding gates in the same combine run
  first, in fixed order).
- **No blanket masking**: SEH capture records code/faultAddr/RSP/RIP
  and classifies every hardware fault as `W58_FAIL_HARDWARE_FAULT`
  (worker exit 11), capped or not. Only `bad_alloc` maps to a cap
  code, and only when that stage is capped. The tests cover
  the classifier and an injected fault.
- **Real hard cap through write and exit**: whole policy is a
  launcher-owned Job Object (child created suspended, assigned,
  limited, resumed; parent polls actual accounting, queries again
  after closing child handles). Worker-owned stage policies adjust
  only at stage boundaries; no path raises a cap for output/report
  (`capRaisedForReport=false` on every arm). Stage limits now
  include serialize on all paths.
- **Corrected forced-failure tests**: delta = lowerBound//4
  (deterministic cold and warm, by preflight), plus a whole-cap
  actual-pressure arm. Original +4MiB/+256KiB cases are preserved
  as observation arms (disjunction gate: parity success XOR clean
  stage refusal, zero SEH), never asserted to refuse.

## Dev tests (pre-freeze)

`w58_tests.exe` 26/26 with both dev and frozen binaries: SHA-256
KATs; Job mechanics (512MiB under tiny cap throws `bad_alloc`);
unbounded parity vs `w56::combine`; observations (extract+4MiB
in-process warm → success-within-budget; orient+256KiB → preflight
CAP_ORIENT, LB_orient=630,768B > 256KiB+reserve); guaranteed-demand
extract (delta=LB/4=262,429B) and orient (LB/4) preflight refusals;
direct `extractSurface`/`orientInMemory` under a 32KiB-delta cap
throw clean `bad_alloc` (no shield — a fault would crash the test
distinctly); SEH classifier + fault injection; generous parity;
preserved W56 codes; serialize preflight arithmetic; atomic-write
sentinel; sampler; determinism. Dev evaluator (disjoint d1–d3):
558/558 over the same 55-arm plan in 9.5 s before freezing.

## Prospective results (single frozen run, 558/558, 11.7 s)

| field | V / F | none = whole-512MiB hash | peak private (whole) | LB extract / orient (B) |
|---|---|---|---|---|
| t1 | 2112 / 4220 | identical | 7.84 MB | 759,008 / 455,808 |
| t2 | 6762 / 13520 | identical | 17.3 MB | 2,428,276 / 1,460,208 |
| t3 | 9936 / 19868 | identical | 27.9 MB | 3,567,824 / 2,145,792 |

All success arms: misoriented-after 0, non-manifold 0, stage limits
all 536,870,912 (whole) incl. serialize, parent peak == worker
PeakPagefileUsage, no temps. Forced arms (×3 cold + ×2 warm per
field): extract delta = LB_extract//4 → `CAP_EXTRACT` preflight,
extractedVertices=0; orient delta = LB_orient//4 → `CAP_ORIENT`
preflight after actual extraction (extractedVertices>0); serialize
delta=64KiB → `CAP_SERIALIZE` preflight, write not attempted. Every
refusal: exit 10, sehCode=0, sentinel byte-identical, no `.w58tmp`,
stage limit == reported baseline + delta exactly.

Selected arms:

- **Whole-low actual pressure (t3 ×2)**: cap 22,800,384 =
  (loadPeak 16,379,904 + pre-orient peak 29,220,864)//2 →
  `CAP_EXTRACT` by `bad_alloc` inside extraction (not preflight),
  peak 21.3MB ≤ cap, launcher job accounting 2 running / 1 after /
  total 2, sentinel intact. This is the hard-cap backstop exercised
  on the real allocation path with the precommitted stack.
- **Observations (t2 ×2 each)**: extract+4MiB → CAP_EXTRACT
  preflight both reps (LB 2,428,276 + 2MiB reserve > 4MiB delta);
  orient+256KiB → CAP_ORIENT preflight both reps. (In the in-process
  dev test the same +4MiB on the small sphere succeeded within
  budget, and the cold s2 runner arm refused by allocation —
  the outcome is heap-state dependent, which is the point.)
- **Fault-inject (t1 ×1)**: `W58_FAIL_HARDWARE_FAULT`, sehCode
  3221225477 (0xC0000005), faultAddr=0, stage orient, exit 11,
  sentinel intact — hardware faults are distinct failures, and
  this arm is the only permitted non-zero SEH in the suite.

## Gates disposition

**558/558 frozen gates pass** (`results/w58_evaluation.json`;
`results/SHA256SUMS` LF, 166 entries, all re-verified after the run).
PREREGISTRATION hashes (14 files incl. both binaries) verified by
the evaluator before launch and re-verified after: unchanged.
No W29/W53/W54/W55/W56/W57 file was modified; no release
qualification is claimed.

## Limitations (decisive)

- Preflight refusal is a *demand-budget* refusal: it can refuse a
  stage that a warmed heap might have served within the commit cap
  from free segments (conservative, deterministic). Success within
  budget above the bound is legitimate and is gated as parity, not
  failure. Lower bounds are rigorous but weak (true demand is
  higher: container over-allocation, map/set node overhead beyond
  stored values, audit/solver temporaries are uncounted); the
  whole-low arm covers the actual-allocation path, but bounds
  should not be quoted as sizing recommendations.
- Whole caps below the startup floor cannot be serviced: the
  launcher applies the cap before the worker precommits its stack
  and the load preflight needs baseline+LB_load+reserve ≤ cap.
  Measured load-entry baseline is ~2.4MB (includes the ~1.6MB stack
  precommit); caps near/below that fail at startup as a distinct
  hardware/startup failure, not a graceful refusal. Gated caps are
  tens of MB and above.
- After a genuine hardware fault, continuing to write the report is
  best-effort under the remaining reserve (proven for the injected
  AV; a stack-overflow at exact exhaustion could still lose the
  report — observed once pre-freeze as exit 0xC0000409 in a diag
  variant). Precommit + preflight make that path unreachable on
  gated arms; if it occurred prospectively it would fail gates as
  a distinct hardware failure, never as a refusal.
- Sampler stage peaks are sparse (2ms sleep ≈ 15ms effective on
  Windows): `stagePeakProcessAtStart/End` monotonic snapshots are
  the accurate stage-end peaks; sampler current-maxima may miss
  intra-stage transients. Cap compliance is gated on the monotonic
  process peak (parent == worker).
- Parent Job accounting on this kernel build counts the creator
  alongside the assigned child (2 running / 1 after exit, total 2;
  reproduced with ping, a sleeper child and the worker). Gates
  assert that measured parent-observed pattern plus PID-gone
  reaping; on a kernel with documented 1/0 semantics the gate
  expressions (maxDuring≥1, afterWait=maxDuring−1, total=maxDuring)
  would need revisiting. Worker-owned arms are verified by
  PID-gone + exit code (the launcher cannot query a job created
  inside the child).
- Peaks are PeakPagefileUsage (no PeakPrivateUsage field exists);
  signed volume of open meshes not interpreted (W52–W57 caveat).

## Commands and timings

Every shell command was wall-timed. Slowest single commands: the
four ~13.5s compiler builds (13.84s runner dev rebuild is the max);
prospective suite 11.7s; dev evaluator runs 9.5–9.8s; dev tests
~0.5–0.6s; smokes ≤0.5s/arm. Total timed shell ≈ 240s including
diagnostic iterations (5 probe builds, 3 instrumented-runner builds,
job-accounting probes).

```text
tools\w58_bounded\build_runner.bat && tools\w58_bounded\build_tests.bat
build\w58_tests.exe <build>\devtests\frozen1          (26/26, pre-freeze)
python tools/w58_bounded/w58_evaluate.py --dev --out-root D:\ARCMesh\W58-diag-20261212\dev-eval2   (pre-freeze, d1-d3)
python tools/w58_bounded/w58_evaluate.py              (THE single prospective run, t1-t3)
```

Frozen hashes: `PREREGISTRATION.md` in the evidence root (all W58
sources, W56/W54/W53-overlay/analytic dependencies, both binaries);
outputs in `results/SHA256SUMS` (LF, 166 entries). Runner exe
`bb3d1e32…`; dependency hashes identical to the W57 freeze.

## Decisive next step

Adopt the W58 runner as the opt-in bounded execution seam if the
parent program wants containment: precommit + demand preflight +
parent-owned whole cap are proven with zero SEH on the gated paths,
and the W57 failure modes are now regression-tested at the correct
seams (guaranteed-demand refusal, direct bad_alloc, fault
classification). Do not enable by default on this evidence alone.
Remaining production item is unchanged from W57: actually lowering
peak demand (W53 deferred-loop streaming), since the cap contains
but does not shrink the working set (t3 peak 27.9MB bounded ==
unbounded). Any future change to a lower bound, reserve, or gate
formula requires a new preregistration and a fresh prospective run.
