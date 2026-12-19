# W95 evaluation: production GLB normal repair confirmed (localized packed split at the application export seam; prospective 380/380)

CPU-only confirmation under `w95_preregistration.md`. The W92/W93-qualified
split is now production code in `src/app/surface_export.cpp` only: after
orientation, the atlas UV slot swap and any successful watertight fill,
failing packed faces split only their nonpositive corners before
`writeGlb`. `src/app/reconstruct.cpp` appends `;normalrepair=v1` to the
export fingerprint only (W94 `;v3;pixelcentre=v2;indexwidth=v2`,
`export_revision:3` and the bake fingerprint unchanged). Low-level
`writeGlb`/`validateGlb`, topology and winding are unchanged. No release
claim.

## Answer in one paragraph

On the retained dev captures the production candidate takes ordinary
3 majority / 0 sum and thin-gap 7 majority / 2 sum to **0/0 on the
independent full-scan packed corner identity**, and to 0 Blender
majority failures, for 6 and 14 split corners (+192 B and +448 B). On the
single frozen prospective suite (22 fresh fixtures, baseline = preserved
`surface_export.cpp` linked into the same probe, candidate = current
production; no overlay in either) all **380/380** gates pass
(`NORMAL_REPAIR_PRODUCTION_CONFIRMED`): candidate full-scan majority/sum
0 everywhere, per-corner position/UV/PNG byte-exact, unaffected normals
byte-exact, split normals float32-exact against the packed geometric
unit, welded topology identical, byte parity exactly when 0 splits,
index width by referenced maximum on both files including the
65535-crossing splits, labelled fill data identical with nonzero fill
and a split, identical watertight and writer refusals (including
index-laundering attempts), and Blender representatives imported with no
new majority failures. The validator's first-64/sum-only blind spots and
the <=1e-6 Blender sensitive tier remain disclosed limitations for
consumers of `validateGlb` alone.

## Production change (vs preserved pre-edit bytes)

Pre-edit originals (exact bytes, SHA-256 and git diffs) are preserved at
`D:/ARCMesh/W95-20261213-010238/preserved/`; unified diffs vs preserved
are at `D:/ARCMesh/W95-20261213-010238/diff-vs-preserved/`
(`src_app_surface_export.cpp.patch` 8,576 B,
`src_app_reconstruct.cpp.patch` 1,198 B, `CMakeLists.txt.patch` 1,434 B).

| file | change | preserved SHA-256 | current SHA-256 | newlines |
|---|---|---|---|---|
| `src/app/surface_export.cpp` | packed scan + append-only split seam | `9870c70b…da429` | `322eebee…cc4` | CRLF (pure) |
| `src/app/reconstruct.cpp` | export fingerprint `;normalrepair=v1` only | `725bd770…83816` | `2ba673fc…7d01` | CRLF (pure) |
| `CMakeLists.txt` | `arcmesh_surface_export_tests` target only | `1c0ee3a8…1018` | `922c0b7a…c9fd` | CRLF (pure) |
| `src/app/surface_export.h` | unchanged | `60fd201e…cf3aa` | `60fd201e…cf3aa` | — |

Semantics: the scan copies nothing on a no-op. When splits exist it
copies the export (oriented or filled) mesh/layout once, appends one
mesh vertex (same position/confidence, normal = packed geometric unit)
and one atlas vertex (same UV) per offending corner, and repoints only
that slot corner. `result.orientation`/`result.fill`, the inferred
flags and the caller's raw mesh/atlas are never mutated. Invalid packed
faces are skipped; a global guard (any originally out-of-range triangle
or source index -> no splits at all) plus per-append `uint32` capacity
checks guarantee appended vertices can never launder an invalid index
or wrap.

## Native regression (red first, then green)

New `tests/app/surface_export_tests.cpp` drives the real
`exportGlbChecked` seam (38 assertions). Red run (pre-fix production,
MSVC Release, cwd under W95): **15 failures** — majority-only (exactly
2 splits), sum-only (1), both-fail at slot 92 after 64 filler faces,
split across 65535 (candidate count 65536, UINT32), and watertight
1-split (prim0 16 vertices) all failed as designed; passing
one-negative-corner, no-op determinism, slivers and malformed refusals
already passed. Green run after the fix: **38/38 PASS, failures=0**
(0.286 s), including representable-vs-collapsed slivers with no epsilon
tuning, malformed zero/non-finite/UV/source/triangle cases with
verbatim writer messages, and source/triangle laundering attempts that
still refuse.

Cleanup-disabled generated copies (unchanged
`tools/w65_make_test_copies.py`; 4 marching-cubes cleanup lines disabled
in generation, 0 in the selected modules) against the rebuilt production
libraries, run from a fresh W95 cwd: atlas 21 PASS, bake 18 PASS,
glb 34 PASS, raster 24 PASS, mesh_orient 28 PASS. Application build
(oneAPI `icx-cl` 2026.1.0, Ninja, RelWithDebInfo, workbench off,
compile/link only, binary not executed): `arcmesh.exe` linked under
`D:/ARCMesh/W95-20261213-010238/build-oneapi/` (135.460 s; only
pre-existing deprecation warnings).

## Dev evidence (before freeze; not a prospective verdict)

Dev suite `D:/ARCMesh/W95-diag-20261213/results-dev/`:
**402/402 gates** (380 spec/corrupt/Blender gates on dev parameters +
22 retained gates). Retained PLYs hash-verified before any launch
(`617cf2fa…` ordinary, `abdf296e…` thingap):

| retained | baseline maj/sum (packed = Blender) | candidate maj/sum | splits | byte Δ | split angles |
|---|---|---|---|---|---|
| ordinary | 3/0 (3) | 0/0 (0) | 6 | +192 | 90.5–115.0°, mean 100.8° |
| thingap | 7/2 (7) | 0/0 (0) | 14 | +448 | 90.5–154.4°, mean 111.7° |

Per-corner position/UV/PNG and unaffected normals byte-exact, welded
topology identical, candidate validation ok on both. Dev `nearzero`
packed-failed inside the sensitive tier (slots [0,3]) and was repaired
by 2 splits; retained captures have no sensitive-tier faces.

## Prospective run (single, frozen): 380/380, NORMAL_REPAIR_PRODUCTION_CONFIRMED

Freeze `D:/ARCMesh/W95-prospective-20261213/FREEZE.json` (87 files,
SHA-256 `735a9397ae6a7110605a5ee95f3e24ce52799be7abbcacdaefaee96c475aa529`)
verified zero-launch (`--preflight-only` PASS, 0.384 s); specs generated
by the frozen generator and float32-spec-preflighted before any probe
launch; 22 fixtures + corruption cases run once each. Results finalized
W88-strict (stages `preflight -> run -> finalize`, 125 manifest entries,
manifest SHA-256
`eda17f1b3347723084095da5911f7b153983433c84ccee4ea621e01f23d5af97`,
STAGES SHA-256
`d60d956958481cf4ed3914690cdd87b5109aea54ace4b3d43e3f6957f9219386`,
summary SHA-256
`e5993d7d8db5f3cba64c0a74d6952395d751ecfcb2d325c665e3cce3d22ba329`)
and independently post-exit verified (`tools/w95_verify.py` via
`w88_verdict.strict_loads`: manifest 125/125, freeze re-hash 87/87
problems 0, verdict `NORMAL_REPAIR_PRODUCTION_CONFIRMED` 380/380).

| label | width base->cand | maxRef base->cand | reserved | splits | byte Δ (core) | baseline failing |
|---|---|---|---|---|---|---|
| flat_pass | 5123->5123 | 3->3 | 0->0 | 0 | 0 (0) parity | [] |
| fold_bothfail | 5123->5123 | 4->6 | 0->0 | 2 | +64 (+64) | [2] |
| pinch_majority | 5123->5123 | 6->8 | 0->0 | 2 | +68 (+64) | [0] |
| pinch_sumonly | 5123->5123 | 8->9 | 0->0 | 1 | +36 (+32) | [0] |
| nearzero | 5123->5123 | 15->15 | 0->0 | 0 | 0 (0) parity | [] (sensitive [0,3]) |
| place_after64 | 5123->5123 | 64->66 | 0->0 | 2 | +64 (+64) | [92] |
| sliver_mix | 5123->5123 | 11->11 | 0->0 | 0 | 0 (0) parity | [] (2 nondeg/2 deg) |
| bnd_65535_65534 | 5123->5123 | 65534->65534 | 0->0 | 0 | 0 (0) parity | [] |
| bnd_65536_65534_unused | 5123->5123 | 65534->65534 | 0->0 | 0 | 0 (0) parity | [] |
| bnd_65536_65535_reserved | 5125->5125 | 65535->65535 | 0->0 | 0 | 0 (0) parity | [] |
| bnd_65537_65536 | 5125->5125 | 65536->65536 | 0->0 | 0 | 0 (0) parity | [] |
| bnd_unusedbig | 5123->5123 | 65534->65534 | 0->0 | 0 | 0 (0) parity | [] |
| dense_strip_65536 | 5125->5125 | 65535->65535 | 0->0 | 0 | 0 (0) parity | [] |
| split_stay_65535 | 5123->5123 | 4->65534 | 0->0 | 2 | +64 (+64) | [2] |
| split_cross_65536 | 5123->5125 | 4->65535 | 0->0 | 2 | +80 (+82) | [2] |
| split_single_cross | 5123->5125 | 8->65535 | 0->0 | 1 | +56 (+56) | [0] |
| split_at_65537 | 5123->5125 | 4->65538 | 0->0 | 2 | +80 (+82) | [2] |
| wt_noop_fill | 5123->5123 | 7->7 | 0->0 | 0 | 0 (0) parity | [] |
| wt_split_fill | 5123->5123 | 14->15 | 0->0 | 1 | +32 (+32) | [12] |
| wt_split_fill_cross | 5123->5125 | 14->65535 | 0->0 | 1 | +152 (+152) | [12] |
| wt_refuse_nonmanifold | refusal | — | — | — | identical message, no file | — |
| wt_refuse_degenerate | refusal | — | — | — | identical message, no file | — |

Every candidate row: full-scan majority/sum 0 on the matched denominator,
candidate validator ok (precisely recomputed), no reserved values.
Integrity on every row: per-corner position/UV/PNG exact, unaffected
normals exact, split normals float32-exact, welded topology (slot
triples + edge audits) identical, caller checksums unchanged. Byte
parity holds exactly iff splits = 0. Watertight fill (both split cases):
fill position/normal bytes, indices, counts, material JSON and
`extras.inferredFaces` (2) identical to baseline; the split appended one
observed vertex and rewrote no fill triangle. Corruption (13 cases
through the production seam): all 10 refusal cases throw byte-identical
messages with no output in both variants (including the two
index-laundering attempts); `valid_control` is byte-identical;
`valid_failing` goes from baseline `triangle 0 winds…` to candidate ok
(+2 vertices, scan 0/0); `degenerate_opposed` blames triangle 1 in
baseline and is repaired (+3 vertices, scan 0/0 on the nondegenerate
denominator).

Blind spots (unchanged, gated): `place_after64` baseline fails at slot
92 while the production validator (first-64 sum only) returns ok on the
baseline file; `pinch_majority` baseline majority-fails at slot 0 with
sum passing, also validator-ok. Production export now repairs both
classes with a full scan, but a consumer relying on `validateGlb` alone
still cannot see them. Prospective `nearzero` packs a pass at tiny
margins (slot 0 dots `[8.5e-9, -1.8e-7, 1]`, slot 3 sum `1.34e-7`;
sensitive [0,3], parity); Blender's INT16 custom normals can still flip
such corners (W92 measured Blender majority 2/2 on its packed-pass
nearzero), so the <=1e-6 sensitive-tier allowance must stay in any
Blender-side consumer gate — the candidate creates no new disagreement.
Shading: prospective split-corner normal changes span 98.0–164.1° and
the maximum neighbour discontinuity at each split position equals the
split angle: affected corners become hard flat facets exactly where the
smooth normal opposed their own face by >= 90°. Passing faces
(including one-negative-corner faces) keep smooth shading byte-exact.
Blender representatives (factory headless, CPU, isolated config):
`fold_bothfail` and `place_after64` baseline majority fires (1) ->
candidate 0; `dense_strip_65536` both import and match (65,534
polygons); `wt_split_fill` 1 mesh object, 22 polygons = 20 observed + 2
fill on both sides with all loop dots finite. Slowest prospective
launch: Blender dense candidate import, 5.820 s.

## Limitations (explicit)

- `validateGlb` winding coverage is unchanged (first 64 slots, sum
  predicate only): it cannot detect the repaired defect class by itself.
  Production export correctness here rests on the full-scan repair plus
  independent full-scan verification, not on the validator.
- Packed-pass faces with dots/sums in the <=1e-6 sensitive tier can
  still disagree under Blender's INT16 normal storage; no new
  disagreement is introduced, but Blender-only failures at ~1e-7 margins
  are outside the packed repair by design.
- A split crossing to UINT32 adds the GLB index-width term on top of
  32 B/split vertex (dense-scale cost is 6 B/triangle over a UINT16
  baseline, as measured in W93); the frozen size gates bound it exactly.
- `arcmesh` was compile/link-verified only and not executed; CLI suites
  that execute reconstruction were not run (per scope).
- `tools/__pycache__/` bytecode from harness imports is retained
  untouched-over; nothing was deleted anywhere.

## Files

| file | bytes | SHA-256 |
|---|---|---|
| `src/app/surface_export.cpp` | 11,340 | `322eebee9a91eab47a4bb3544f529f80313007267d8181045674175748ca5cc4` |
| `src/app/reconstruct.cpp` | 222,857 | `2ba673fc361d7942e112dec16fd36f6b11fdc9d8577443a1735257121c717d01` |
| `CMakeLists.txt` | 47,023 | `922c0b7abbb0de486dd96ed70d522260832ffc9b574e8b8cefea9fd212ca90cc` |
| `tests/app/surface_export_tests.cpp` | 22,293 | `0f373795945fe591e7d7c2c29e43bc4ed3ead5f9edf1154d8895ffe54dd74ccd` |
| `tools/w95_make_controls.py` | 12,568 | `c30143a4b48735b5df9992ef1edbaecc35130f7addadb4847e4e94837a58d99c` |
| `tools/w95_analyze.py` | 15,410 | `e2beaff3e5fd6b571701f7780c2cf9d9fb79301c405604d332f5afe6e040cfee` |
| `tools/w95_evaluate.py` | 41,364 | `a074e1b0cffaf32b2592f8d14f53501a65dc6e0579dfdbee4bacf79928d456ba` |
| `tools/w95_freeze.py` | 4,644 | `b6a03b3197836267d42b53617b2e8781f5d264932cbe13e2ae89539a0d807522` |
| `tools/w95_verify.py` | 2,267 | `8554d71278305e670fed8c54777fa3c9b952a9ae66a088cdf32bd5b504406898` |
| `tools/w95_integration/CMakeLists.txt` | 6,428 | `ed551fdaca290b97ad41089b59cf444c00f4616b6de24af3685265ac85abc829` |
| `tools/w95_integration/w95_probe.cpp` | 32,640 | `675c021680efac515db63833b77f2b4fb229dfe50416cd8d3b13e521751b6699` |
| `Docs/07_validation/w95_preregistration.md` | 8,660 | `59fd9749f4c262603d071bbd29fa80801494a37b1f7f0f6ae1d246a39de24eb8` |
| `Docs/07_validation/w95_evaluation.md` | (this report) | — |
| `D:/ARCMesh/W95-prospective-20261213/FREEZE.json` | — | `735a9397ae6a7110605a5ee95f3e24ce52799be7abbcacdaefaee96c475aa529` |
| `D:/ARCMesh/W95-prospective-20261213/results/summary.json` | — | `e5993d7d8db5f3cba64c0a74d6952395d751ecfcb2d325c665e3cce3d22ba329` |
| `D:/ARCMesh/W95-prospective-20261213/results/SHA256SUMS` | — | `eda17f1b3347723084095da5911f7b153983433c84ccee4ea621e01f23d5af97` |

New `tools/w95_*`, test and Docs files are LF (0 CR bytes, verified);
the three edited existing files keep their original pure-CRLF style.
Prospective GLBs/specs are retained under
`D:/ARCMesh/W95-prospective-20261213/results/`; dev evidence under
`D:/ARCMesh/W95-diag-20261213/`; preserved originals, logs and
diff-vs-preserved patches under `D:/ARCMesh/W95-20261213-010238/`.

## Commands and timings

Wall-timed foreground shells (`time`): preserve 0.634 s; main configure
(red) 4.674 s; red build 63.463 s; red run 0.420 s (rc 1, 15 failures,
expected); green incremental build 4.269 s; green run 0.286 s; oneAPI
configure 8.282 s; oneAPI `arcmesh` build 135.460 s; dev/prospective
design-check control generation 4.456 s / 11.865 s; diag configure
5.106 s; **diag build (probes + 5 generated-copy suites) 157.386 s —
slowest single shell**; generated-copy runs atlas 1.533 s / bake
4.138 s / glb 2.414 s / raster 1.101 s / mesh_orient 0.191 s (total
10.897 s); dev evaluate 102.561 s shell / 97.235 s internal (slowest
launch Blender retained-thingap baseline 11.148 s); prospective
configure 2.571 s; prospective build 45.568 s; freeze 0.375 s;
preflight-only 0.384 s; **single prospective run 39.314 s shell /
38.370 s internal (slowest launch Blender dense candidate 5.820 s;
generation 2.822 s)**; post-exit verify 0.442 s. Total timed shell time
for the major commands above approx. 600 s plus certainly-short
inspections.

```text
cmake -S . -B D:/ARCMesh/W95-20261213-010238/build-main -A x64
cmake --build D:/ARCMesh/W95-20261213-010238/build-main --config Release --target arcmesh_surface_export_tests
cmake -S tools/w95_integration -B D:/ARCMesh/W95-diag-20261213/build -A x64
cmake --build D:/ARCMesh/W95-diag-20261213/build --config Release --target w95_probe_base w95_probe_cand w95_atlas_tests_copy w95_bake_tests_copy w95_glb_tests_copy w95_raster_tests_copy w95_mesh_orient_tests_copy
python tools/w95_evaluate.py dev --root D:/ARCMesh/W95-diag-20261213 --base-exe D:/ARCMesh/W95-diag-20261213/build/Release/w95_probe_base.exe --cand-exe D:/ARCMesh/W95-diag-20261213/build/Release/w95_probe_cand.exe
cmake -S tools/w95_integration -B D:/ARCMesh/W95-prospective-20261213/build -A x64
cmake --build D:/ARCMesh/W95-prospective-20261213/build --config Release --target w95_probe_base w95_probe_cand
python tools/w95_freeze.py --root D:/ARCMesh/W95-prospective-20261213 --build-dir D:/ARCMesh/W95-prospective-20261213/build
python tools/w95_evaluate.py prospective --root D:/ARCMesh/W95-prospective-20261213 --base-exe D:/ARCMesh/W95-prospective-20261213/build/Release/w95_probe_base.exe --cand-exe D:/ARCMesh/W95-prospective-20261213/build/Release/w95_probe_cand.exe --preflight-only
python tools/w95_evaluate.py prospective --root D:/ARCMesh/W95-prospective-20261213 --base-exe D:/ARCMesh/W95-prospective-20261213/build/Release/w95_probe_base.exe --cand-exe D:/ARCMesh/W95-prospective-20261213/build/Release/w95_probe_cand.exe
python tools/w95_verify.py --root D:/ARCMesh/W95-prospective-20261213
```

Compliance: edits only in `src/app/surface_export.cpp`,
`src/app/reconstruct.cpp` (fingerprint line), `CMakeLists.txt` (new test
target) plus new `tests/app/surface_export_tests.cpp`, `tools/w95_*`
(including `tools/w95_integration/`) and `Docs/07_validation/w95_*.md`;
`src/app/surface_export.h` unchanged; no prior-tool/evidence/`AGENTS.md`
edits; nothing deleted; no installs/downloads/commits/pushes; CPU only
(oneAPI build compile/link only, binary not executed; Blender factory
headless imports only, isolated config, no renders/saves); no
reconstruction/bake (procedural textures only); no real/closed/
reserved/W5/blind or past prospective inputs (prospective fixtures are
fresh W95 specs with disjoint parameters; retained inputs limited to the
two hash-verified W66-diag synthetic PLYs in dev); no background shells,
subagents or user questions. SOFA: session confirmed via MCP
(authenticated contributor), guidance status queried (unknown, skill
digest stale), attention feed checked (unrelated items), one search for
packed-normal/glTF guidance returned no applicable post -- a candidate
TIL ("apply the packed split only at the application export seam after
orientation/UV-swap/fill, guard originally-out-of-range indices so
appended vertices cannot launder writer refusals, and bump only the
export fingerprint") is left for parent-approved publication rather than
posted by this subagent. Hindsight knowledge pages were searched first
(W92/W93/W94 family); the W94 page's retained-token facts were confirmed
against the cited source lines, the initiative was captured as a tracked
page at start, and the work rests on the cited sources and the runs
above.
