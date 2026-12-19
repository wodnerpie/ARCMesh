# W60 publication hardening — staging ownership proven, nothing deleted

Isolated successor in `tools/w60_*` (fresh files only). Prior W53–W59
code, docs, `AGENTS.md` and production untouched (frozen dependency
hashes re-verified before the prospective run, see below). Evidence:
`D:/ARCMesh/W60-prospective-20261212/` (frozen
`PREREGISTRATION.md`, 26 hashes; `build-runner/`, `build-tests/`,
`build-w59worker/`, `test-work/`, `results/` incl. LF `SHA256SUMS`,
194 entries, re-verified after the run: 0 CR bytes, 0 mismatches)
and pre-freeze diagnostics in `D:/ARCMesh/W60-diag-20261212/`
(builds, `smoke1/`, `dev-eval1/`…`dev-eval5/`). Inputs: only fresh
synthetic development controls — W60 genfield fields d1–d3 (dev) and
v1–v3 (prospective), disjoint from every W59 u/e field and each
other. No retained, real, closed, reserved or blind inputs; no
reconstruction, GPU, downloads, installs, commits, pushes or
deletions by the agent; the unsafe W59 launcher/`--stage-out` path
was never invoked on any path (only the pristine W59 *worker* mode,
under W60 supervision).

## Decision-relevant conclusion

1. **The W59 publication flaw is closed by construction.** W59's
   launcher trusted a caller-supplied `--stage-out` (or the fixed
   `<final>.w59stage`) and deleted that path and `.w59tmp` on refusal
   without proving ownership — two W59 failed controls actually
   removed staging. W60 takes **no caller-supplied staging path at
   all** (`--stage-out` is rejected pre-launch), creates a fresh
   exclusive per-attempt directory itself, and contains **no delete
   call anywhere** (verified by source grep: no `DeleteFile`,
   `RemoveDirectory`, `remove_all`, `unlink`). Refusals preserve
   evidence; they never clean up.
2. **Publication is provable, not positional.** The launcher moves
   the staged PLY to the final destination only after (a) the W59
   affirmative-zero proof — parent Job handle still open, accounting
   `ActiveProcesses==0` **and** empty `JobObjectBasicProcessIdList`
   in 3 consecutive samples, on a clean exit with no terminations —
   **and** (b) verified current worker output: the staged file's
   volume+file-index identity, size and SHA-256 recorded before the
   move and re-verified on the published file after it
   (`publishedFileId == stagedFileId`, hashes equal, in every
   published arm). The move itself is `MoveFileExW` **without**
   `REPLACE_EXISTING`, so at most one concurrent attempt can publish
   and a loser cannot disturb the winner (prospective concurrent
   pair, below).
3. **Failures are preserved, outside the published namespace.**
   Every launch (including preflight refusals) writes a
   `manifest.json` into its attempt directory recording status,
   staged size/SHA-256/file identity, worker exit, zero-proof state
   and final-state hash. 44 attempt directories exist in the
   prospective evidence; failed staged PLYs remain in them with
   hashes matching the published parity hashes. The destination on
   failure is either absent (never pre-created by the evaluator — the
   W59 sentinel-overwrite semantics are gone) or a pre-existing
   victim file left byte-identical.
4. **All W59 guarantees are retained.** Memory ceiling and stage
   preflight semantics, SEH fault classification (exit 11
   `W59_FAIL_HARDWARE_FAULT`, never a cap refusal) and mesh byte
   parity (whole/warm/none hash-identical per field) are the W59
   worker's, driven unchanged. The single frozen prospective suite
   passes **733/733** (36 generic launch arms + 5 preflight arms +
   concurrent pair + destination-created-during-hold + 41 generic
   executions recorded; 23.9 s internal), plus unit tests 21/21.

## Design (`tools/w60_*`, no full runner fork)

Reused, not forked: `tools/w60_bounded.hpp` includes
`w59_bounded.hpp`/`w59_sha256.hpp` (Job queries,
`decidePublication`, caps, classifiers, lower bounds) and adds only
the staging/publication layer (file identity, alias resolution via
nearest-existing-ancestor final paths + file-index identity,
exclusive creation, no-replace move, attempt inventory, extended
decision `decidePublication2`). `tools/w60_runner.cpp` is a new
launcher + `genfield` mode; the compute worker is the pristine W59
binary built read-only from `tools/w59_runner.cpp` by
`tools/w60_build_w59worker.bat` and invoked **only** in `worker`
mode with `--out <attempt>/staged.ply --report
<attempt>/worker-report.json --parent-job 1`. There is no W60 worker
mode and no W59 launcher invocation anywhere.

Launch sequence (fail-closed at every step): create the fresh
exclusive attempt directory `<finalParent>/.w60attempt-<leaf>-<pid>-
<rand>-<seq>` (`CreateDirectoryW`, bounded retries with fresh
random names on collision, never reusing an existing directory);
preflight — caller `--stage-out` rejected, `--synthetic` rejected
(fresh `--field` AMTS inputs only, generated CREATE_NEW by
`genfield`), destination must not exist, stale siblings
(`<final>.w59stage/.w59tmp/.w60stage/.w60tmp`) refuse, external
worker-report and launch-report paths must not exist, pairwise
alias checks among final/report/launch-report/input/worker-exe/
staged path (lexical-resolved **and** file-identity, so hardlinks
alias), input hashed by the launcher (volume+index+SHA-256 recorded;
the worker independently verifies that hash before decode),
same-volume proof for staging vs destination; launcher-owned Job on
**every** path (W59 `none` arms had none — W60 `none` uses a generous
8 GiB tracking Job so the zero proof applies uniformly), detached
suspended worker, limit before resume, tick-based wait/timeout,
affirmative-zero drain (2 s grace / 7 s max, owned-PID termination
only), attempt inventory must be exactly `{staged.ply,
worker-report.json}` for a publishing worker, staged identity/hash
verification against the worker's own success report, worker-report
copy to the external path with CREATE_NEW **before** publication
(a failed copy blocks publication), then the no-replace move and
post-move identity/size/hash re-verification. Exit 0 = published;
10/11 passthrough on clean worker failure; 9 timeout; 3 any
setup/preflight/zero/publication failure.

Fresh fields: `genfield` samples analytic spheres (d1–d3 dev,
v1–v3 prospective; centres/radii/voxel/window all distinct from W59
u1–u3/e1–e3) and encodes AMTS v1 exactly as the W59 worker's reader
expects (FNV-1a payload checksum), written CREATE_NEW. Prospective
field SHA-256s: v1 `67d7fbb7…`, v2 `6a68957d…`, v3 `0f206d32…`
(full hashes in the evaluation JSON/`SHA256SUMS`).

One evaluator-formula change from W59, pre-freeze and documented:
the W59 whole-low cap `(loadPeak + preOrientPeak)//2` relied on
synthetic load peaks below extract peaks. With `--field` inputs the
load transient (file bytes + decode) inverts that ordering (dev d3:
load peak 24.5 MB ≥ extract-end peak 24.5 MB; the W59 formula
degenerated to cap == load peak == extract peak and the arm
succeeded). W60 whole-low therefore uses
`cap = loadBaseline + loadLowerBound(AMTS)//2`, a whole-policy
**load**-preflight refusal (`W59_FAIL_MEMORY_CAP_LOAD`, peak
2,568,192 B ≤ cap), with the load lower bound recomputed
independently by the evaluator from the AMTS header and asserted
equal to the worker's.

## Prospective results (single frozen run, 733/733, 23.9 s)

Preregistration verified before launch: `checked=26 all match`;
executed gate list exactly matches the frozen plan (733). 41 generic
+ preflight executions recorded in `arms`, 12 published (per field:
none×2 + whole + warm-whole, hash-identical). 44 attempt directories
(all with manifests).

| field | V / F | none = whole-512MiB hash | peak private (whole) | LB extract / orient (B) |
|---|---|---|---|---|
| v1 | 2972 / 5940 | identical | 12.57 MB | 1,067,748 / 641,568 |
| v2 | 6770 / 13536 | identical | 17.34 MB | 2,431,148 / 1,461,936 |
| v3 | 8604 / 17204 | identical | 34.16 MB | 3,089,636 / 1,858,080 |

All success arms: misoriented-after 0, non-manifold 0, parent peak
== worker peak, singleton Job membership during (observed PIDs ==
[worker] exactly, now including `none`), final zero on every generic
arm, no stray `.w59stage/.w59tmp/.w60stage/.w60tmp` siblings, worker
report SHA equal between attempt copy and external copy. Forced
arms (extract/orient/serialize, per field) refuse by preflight at
the exact baseline+delta limits, exit 10, `sehCode=0`, final absent.
Fault-inject (v1): `W59_FAIL_HARDWARE_FAULT`, sehCode 3221225477,
exit 11, zero/clean, unpublished.

Hardening controls (the point of W60):

| control | expected | prospective outcome |
|---|---|---|
| preexisting final | refuse before worker, victim intact | exit 3, status `DESTINATION_EXISTS`, victim byte-identical, worker never ran (manifest workerPid 0, no staged/report) |
| stale siblings | `.w59stage` + `.w60tmp` victims refuse | exit 3, `STALE_SIBLING`, both victims byte-identical, final absent |
| caller `--stage-out` | reject, victim untouched | exit 3, `CALLER_STAGE_OUT_REJECTED`, victim intact, final absent |
| alias report==out | refuse pre-launch | exit 3, `ALIAS_REJECTED`, final absent |
| alias input==out | refuse, input bytes unchanged | exit 3, `DESTINATION_EXISTS`, copy SHA still == field SHA |
| publish-failure after staging | worker OK + staged, injected publish failure | exit 3, `PUBLISH_INJECTED_FAILURE`, zero verified, staged preserved in attempt with hash == none hash `bc474ecd…`, final absent |
| unexpected attempt output | injected extra file blocks | exit 3, `UNEXPECTED_OUTPUT`, staged preserved (hash == none), final absent |
| query-failure (W59 control) | decision zero false, real zero after drain | exit 3, `QUERY_FAILURE_BLOCKED`, staged preserved, final absent |
| outlive descendant (W59) | detect, terminate owned only, no publish | exit 3, `CLEANUP_NOT_VERIFIED`, sleeper terminated, staged preserved, final absent |
| timeout (W59) | terminate owned worker, no publish | exit 9, `TIMEOUT`, final absent, no staged file |
| concurrent pair, same destination | exactly one publisher; loser after staging cannot disturb winner | A held 4 s before publish; B published first (exit 0, identity `…:1970324837594709`); A woke, no-replace move refused `PUBLISH_COLLISION` (exit 3), A's staged PLY preserved in its attempt (hash == winner/none hash), final SHA unchanged before/after A |
| destination created during hold | external collision after staging | exit 3, `PUBLISH_COLLISION`, victim final byte-identical, staged preserved (hash == none) |

Globals: zero unexpected hardware faults; zero final members on all
36 generic launch arms; no unobserved successes outside the four
designated blocked-publication controls; terminations subset of
owned PIDs (only outlive/timeout terminated anything, exactly their
owned PIDs). After the suite: no `w60_runner`/`w59_worker`
processes remain.

## Pre-freeze development (diagnostics only, disjoint d-fields)

`w60_tests` 21/21 three times (dev binary ×2, frozen binary ×1):
exclusive creation, identity/hardlink aliasing, fresh attempt dirs,
no-replace winner/loser moves, CREATE_NEW copy, stale-sibling
detection, inventory exactness, `decidePublication2` truth table,
retained W59 combine parity / fault classifier / Job-query refusals,
same-volume proof. Dev evaluator (d1–d3): `dev-eval1` crashed
pre-freeze on an evaluator double-create bug in the alias-input arm
(fixed; partial evidence preserved); `dev-eval2` scored 571/734 —
diagnosed to the launcher copying the worker report only on success
(fixed: copy whenever the worker wrote one; publication still
blocked on copy failure) plus the whole-low `--field` formula change
above; `dev-eval3` 733/734 — sole failure the whole-low
`field_hash_matches_input` gate (load preflight legitimately refuses
before the field is read; gate scoped accordingly);
`dev-eval4`/`dev-eval5` 733/733 twice (21.3–21.4 s each). No
prospective field was touched before freezing; the prospective run
above is the first and only run on v1–v3.

## Commands and timings

Every shell command was wall-timed (`time`) unless certainly
sub-second. Slowest single command: frozen prospective builds at
16.42 s (runner), 16.33 s (tests), 16.29 s (W59 worker), run in
parallel (wall ≈16.4 s). Prospective suite: 24.12 s wall (23.9 s
internal). Dev evaluator runs 21.5–21.9 s (×4 completed) + one 12.9 s
pre-freeze crash. Dev builds (including the first failed compile,
fixed in `w60_bounded.hpp`): 10.7 s + 13.0 s runner, 14.6 s tests,
14.5 s worker (parallel pair), then 13.8 s + 14.6 s rebuilds and a
12.9 s runner rebuild after the report-copy fix. Total timed shell
≈ 290 s (sum of per-command wall times; parallel builds counted per
command), dominated by 10 compiler builds and 6 evaluator suites.

```text
tools\w60_build_runner.bat    (W60_BUILD=<diag|prospective>\build-runner)
tools\w60_build_tests.bat     (W60_BUILD=<...>\build-tests)
tools\w60_build_w59worker.bat (W60_BUILD=<...>\build-w59worker; pristine W59 worker)
<build-tests>\w60_tests.exe <freshWorkDir>                 (21/21 ×3)
python tools/w60_evaluate.py --dev --out-root D:\ARCMesh\W60-diag-20261212\dev-eval4   (733/733, pre-freeze)
python tools/w60_evaluate.py --dev --out-root D:\ARCMesh\W60-diag-20261212\dev-eval5   (733/733, pre-freeze)
python tools/w60_evaluate.py                                (THE single prospective run, v1-v3: preregistration ok, 733/733, exit 0)
```

Frozen hashes: `PREREGISTRATION.md` in the evidence root (26
entries: all W60 sources/build bats/evaluator, W59 worker sources,
W56 adapter, marching-cubes overlay, geometry sources/headers, all
three prospective binaries; w60_runner.exe `ef15bb18…`). Outputs in
`results/SHA256SUMS` (LF, 194 entries covering `results/` incl.
attempt manifests, re-verified after the run; no CR bytes). The
prospective run must not be repeated into this root (the evaluator
refuses); any future change needs a new preregistration.

## Limitations (decisive)

- The compute worker is the frozen W59 binary (hash-verified in the
  preregistration, invoked only in `worker` mode). The enforcement
  claim covers this binary's paths plus the parent's independent
  queries/identity checks — a deliberately modified worker is out of
  scope, exactly as in W59 (the parent zero proof would still catch
  its processes; identity/hash verification would catch substituted
  staged bytes only as a post-move mismatch, loud but after the
  move — the attempt directory is launcher-created and private to
  the session, so same-session swap attacks are out of scope).
- Controls are honest injections at the real decision points, as in
  W59: query failure = invalid-handle query at the publication
  decision (real failures take the same `ok==false` path and fail
  closed); publish failure = refuse the move after successful
  staging/verification; unexpected output = launcher control file in
  the attempt directory standing in for worker misbehavior (the
  inventory scan that rejects it is the production path); hold-
  before-publish = deterministic pause after verification (the
  concurrent/collision moves themselves are real).
- Attempt directories accumulate by design (nothing is ever deleted,
  including on success — the moved staged file leaves manifest +
  worker report). Long-running production use would need a separate
  retention/GC policy designed and authorized as its own change;
  W60 deliberately has none.
- Destination/report/launch paths require pre-existing parent
  directories; W60 creates only the attempt directory (and nothing
  else) inside the destination's parent. Basename length for the
  attempt directory is sanitized to 40 chars.
- Cap/preflight semantics and their conservatism are unchanged from
  W58/W59 (see `w59_owned_job_zero.md`); W60 changes
  staging/ownership/publication only, plus the whole-low evaluator
  formula for `--field` inputs and uniform Job ownership for `none`.
  Mesh parity is against the in-run unbounded arm on the same fields.
- `none`-policy arms now run under a generous 8 GiB tracking Job
  (previously no Job): output bytes are unchanged (parity gates
  pass), but `none` is no longer literally uncapped at the OS level;
  peaks here are ≪ 8 GiB.

## Decisive next step

Adopt the W60 launcher as the bounded-execution seam: any future
capped run should go through it (or a successor preserving its
invariants — no caller staging, exclusive attempt dir, affirmative
zero + identity-verified no-replace publication, preserved-failure
manifests, no deletes), and W59-era launch logs should be read with
the knowledge that their staging paths were caller-chosen and
deletable (the two W59 controls that removed staging are evidence
preservation failures, not mesh failures). Remaining work toward
actually lowering extraction memory peak is unchanged in kind from
W58/W59 and now measurable against the v-field lower bounds
(extract LB 1.07/2.43/3.09 MB vs whole peaks 12.6/17.3/34.2 MB —
the gap is field footprint, heap reuse and transient demand, not
the LB-counted allocations): under a separate authorization,
instrument per-allocation extract demand (subset-cell store,
vertex-id map nodes) and prototype a streaming/budgeted extraction
variant, gated by the same W60 publication suite under a new
preregistration. Do not rerun the frozen prospective suite, and do
not enable any of this by default on this evidence alone.
