# W94 evaluation: production GLB index-width fix confirmed (referenced-maximum writer, shared reserved/range/component checks in validator and reader, export-only fingerprint invalidation; prospective 101/101)

CPU-only confirmation under `w94_preregistration.md`. The W93-confirmed
overlay rule is now production code: `src/geometry/glb.cpp` chooses index
width by the maximum actually referenced index, and `validateGlb` /
`readGlbGeometry` share one per-element reserved/range check plus the
permitted-component-type rule. `src/app/reconstruct.cpp` invalidates only
cached exports (`;indexwidth=v2` appended; `;v3`, `export_revision:3` and
bake `;pixelcentre=v2` preserved). No normal-repair/winding change. No
release claim.

## Answer in one paragraph

The production defect is fixed in production (no overlay): a referenced
65535 now selects UINT32, value-safe UINT16 arrays over arbitrarily large
unused vertex capacity validate and read back, and a reserved maximum
(65535 / 4294967295), a float index component type, an out-of-range index
or a malformed fill index is rejected identically by the validator and by
`readGlbGeometry` — at element 0 and beyond slot 64 alike. Native evidence:
new W94 `glb_tests` cases were red before the fix (`count 65536 maxRef
65535: reported index width`, after 24 prior PASS) and green after
(34/34 PASS, exact PASS-name parity between the direct build and the
cleanup-disabled generated copy). Fresh disjoint prospective confirmation
against the actual production path (single probe, no overlay variant):
**101/101 gates, `INDEX_PRODUCTION_CONFIRMED`**, independently re-parsed,
with factory headless Blender CPU imports of the dense and unused-large
representatives. The `arcmesh` application builds/links with oneAPI
(compile/link only, not executed).

## Production change (vs preserved pre-edit bytes)

Pre-edit originals (exact bytes, SHA-256 and git diffs) are preserved at
`D:/ARCMesh/W94-20261213-004647/preserved/`; unified diffs of the change
are at `D:/ARCMesh/W94-20261213-004647/diff-vs-preserved/`
(`src_geometry_glb.cpp.patch` 7,143 B, `src_app_reconstruct.cpp.patch`
1,315 B, `tests_geometry_glb_tests.cpp.patch` 18,420 B, additive only).

| file | vs preserved | preserved SHA-256 | current SHA-256 | newlines |
|---|---|---|---|---|
| `src/geometry/glb.cpp` | +59/-18 | `80033483…a58fe51` | `511aaae0…eed0d2` | LF (pure) |
| `tests/geometry/glb_tests.cpp` | +304/-0 | `10ce0f39…0040bba` | `88e000f7…6979d802` | CRLF (pure) |
| `src/app/reconstruct.cpp` | +6/-1 | `530314c3…977789670` | `725bd770…383816` | CRLF (pure) |

`glb.cpp` hunks: (1) shared `isPermittedIndexComponentType` /
`primaryIndexValueError` helpers (reserved UINT16/UINT32 messages verbatim
from the W93 overlay wording, then the pre-existing range message shape);
(2) permitted-component check in `resolveMesh` (shared by both paths,
same `neither UINT16 nor UINT32` message); (3) fill scan in `resolveMesh`
rejects reserved UINT32 fill indices with a primitive-1 message (existing
range aggregation and uint32-only fill contract unchanged); (4) writer
tracks `maxReferencedIndex` in the existing gutter/hole traversal and
selects UINT16 iff it is `< 65535u` (fill indices remain cap-local uint32);
(5) validator capacity rejection removed (value-based judging), both
index scans call the shared helper, winding window untouched.
`reconstruct.cpp`: export fingerprint
`...;v3;pixelcentre=v2;indexwidth=v2` with an explanatory comment;
`export_revision:3` sidecars and the `;v3` verifyExportPair key unchanged,
bake fingerprint unchanged.

## Native tests

Red run (new tests, unfixed production, MSVC Release, cwd under W94):
24 prior PASS, then `GLB export test failed: count 65536 maxRef 65535:
reported index width` (rc 1, 1.014 s) — the first two width cases
(65535/65534 and 65536/65534-unused) already passed, isolating the defect.
Green run after the fix: **34/34 PASS** (29 prior + 5 W94: width table at
maxRef 65534/65535/65536 incl. unused-large, reserved UINT16 at elements
0 and 267, reserved UINT32 maximum, float-primary/uint16-fill component
agreement, wide indices with inferred fill), corruption paths (bad magic,
unpadded JSON, accessor overflow, index out of range, truncated PNG)
unchanged and passing.

Generated-copy parity: `w94_glb_tests_copy` (cleanup lines disabled by the
unchanged `tools/w65_make_test_copies.py`; glb copy disables 0 lines) run
from a fresh W94 cwd: 34 PASS with PASS-name list exactly equal to the
direct build. Adjacent generated-copy suites against the rebuilt
production libraries also pass: atlas 21 PASS, bake 18 PASS, raster 24
PASS (raster's own arcmesh-CLI sub-check self-skips when no `arcmesh.exe`
sits in its cwd, by that suite's design; the application link is proven
separately below).

Application build (oneAPI, compile/link only, **not executed**):
`icx-cl` 2026.1.0, Ninja, RelWithDebInfo, workbench off, all outputs under
`D:/ARCMesh/W94-20261213-004647/build-oneapi/` — `arcmesh.exe` linked
successfully (128.480 s; only pre-existing deprecation warnings).

## Prospective run (single, frozen): 101/101, INDEX_PRODUCTION_CONFIRMED

Freeze `D:/ARCMesh/W94-prospective-20261213/FREEZE.json` (75 files,
SHA-256 `ec938827b7b4e1f190ff215e3704a656f7217e83cbe6781d9ccf6993372c0c98`)
verified zero-launch (`--preflight-only` PASS, results root absent);
specs generated by the frozen generator and re-derived against the
manifest before any launch; 10 fixtures + 7 patches run once each.
Results finalized W88-strict (stages `preflight -> run -> finalize`,
49 manifest entries, manifest SHA-256
`5f74637901ed4a039bdffd2754ceeea5720e0b1347fc3b351549f329752d4415`,
STAGES SHA-256
`4b84f1371c5685df472a3c06440fe4e08e5e8fc476754e6abd216e714842f643`,
summary SHA-256
`de02d16df461c78e6f5eeb26e7e73e5311754c9bbfd0e99db5e6dd4465eafe91`)
and independently post-exit verified with the new `tools/w94_verify.py`
(correct strict hook via `w88_verdict.strict_loads`; the defective
`tools/w93_verify.py` hook was not used): manifest 49/49, freeze re-hash
75/75 problems 0, verdict `INDEX_PRODUCTION_CONFIRMED` 101/101.

| label | count | maxRef | component | reserved (indep.) | fill prim1 | Blender |
|---|---|---|---|---|---|---|
| flat_small | 4 | 3 | 5123 | 0 | — | — |
| bnd_65535_65534 | 65,535 | 65,534 | 5123 | 0 | — | — |
| bnd_65536_65534_unused | 65,536 | 65,534 | 5123 | 0 | — | — |
| bnd_65536_65535_reserved | 65,536 | 65,535 | **5125** | 0 | — | — |
| bnd_65537_65536 | 65,537 | 65,536 | 5125 | 0 | — | — |
| bnd_unusedbig | 65,552 | 65,534 | **5123** | 0 | — | import pass, 3 polys, finite |
| dense_strip_65536 | 65,536 | 65,535 | 5125 | 0 | — | import pass, 65,534 polys, finite |
| strip_patch60 | 65,536 | 65,534 | 5123 | 0 | — | — |
| wt_fill_padded65535 | 65,535 | 7 | 5123 | 0 | 5125, 2 tris, mat 1 | — |
| wt_fill_unusedlarge | 70,052 | 7 | 5123 | 0 | 5125, 2 tris, mat 1 | — |

Every fixture: production validator ok, reader ok with index count/max and
FNV hash equal to the independent strict parse, flat indices exactly the
spec triangles. Patches (validator and reader both reject, fixed
substrings): `reserved16_first` (element 0 -> 65535),
`reserved16_late` (element 267 -> 65535), `reserved32_max` (dense
element 0 -> 4294967295), `float_component` (5125->5126: `neither UINT16
nor UINT32`), `fill_u32max` (`primitive 1 index 4294967295 … reserved
UINT32 …`), `fill_uint16_component` (`primitive 1 indices must be a
SCALAR uint32`), `out_of_range_small` (`index 999 at element 0 is out of
range for 4 vertices`). Blender representatives ran factory-headless,
isolated config, no renders/saves (dense candidate slowest launch
7.604 s; Blender also imports the now-spec-valid files — import success
was never treated as conformance).

## Limitations (explicit)

- Winding is still checked only in the first 64 slots by `validateGlb`
  (unchanged per W94 scope: no winding/normal-repair change). Reserved,
  range and component checks now cover every element in both paths;
  winding failures at slots >= 64 remain invisible to the validator.
- `readGlbGeometry` remains a geometry reader, not a full validator:
  beyond the now-shared index rules (component type, reserved maxima,
  range, fill structure via `resolveMesh`) it agrees to share structure,
  not winding/normal/UV/min-max/PNG checks, and it still returns flat
  indices for a count not divisible by 3 (the validator rejects those).
  Both residuals sit outside the W94 agreement list and are unchanged.
- Reserved checks precede range checks (W93 overlay order), so a
  UINT32-max index in a small file reports the reserved message first.
- The fill primitive remains uint32-only by contract (the writer always
  emits cap-local uint32 fill indices); a uint16 fill accessor is
  rejected by both paths.
- `arcmesh` was compile/link-verified only and not executed; CLI suites
  that execute the binary/reconstruction were not run (per scope).
- `tools/__pycache__/` bytecode (incl. freshly imported `w94_*` modules)
  is retained untouched-over; nothing was deleted anywhere.

## Files

| file | bytes | SHA-256 |
|---|---|---|
| `src/geometry/glb.cpp` | 94,422 | `511aaae04fc0834e79f2f2d9891a5a490ad6b691a76427e86a46395448eed0d2` |
| `tests/geometry/glb_tests.cpp` | 102,182 | `88e000f7b5babba810bd0d820c854384fb363526a93b5414e9b8da6d6979d802` |
| `src/app/reconstruct.cpp` | 222,559 | `725bd7706f2ce32b8a8d4c04a301d20e9e9276630d72bd83bdfc83e798383816` |
| `tools/w94_make_controls.py` | 10,684 | `f111f5307c520d587b678efa4950d7d7140135dd09b4b09342f5afa79225bdfa` |
| `tools/w94_analyze.py` | 10,744 | `bc573b8c16cd4c1a1c51f7a7c8a31e7a22d1e4a0a5543e81d74397f8b4c7af96` |
| `tools/w94_evaluate.py` | 24,613 | `3bb4ed5df80a3a81b5b5ef57390fa4c589d0078a0fd9e7199d64ba2758b2c268` |
| `tools/w94_freeze.py` | 4,127 | `f8c9d5588933f96eb99c1613726b597911be3df564883dbe14242a686be2ca8c` |
| `tools/w94_verify.py` | 2,297 | `0b9891572e9799972e9c5bdb48d2e02671b6a22739a86ba2146dc0a8d9082bdf` |
| `tools/w94_integration/CMakeLists.txt` | 4,975 | `6900a5367177eb1bf38e85ad061db4eee5703202a3b2645cfd368478d846fbba` |
| `tools/w94_integration/w94_probe.cpp` | 15,606 | `0c0fba6a70329fc054bfe33df5beb9e38c4905962f303739507acfa76c237e00` |
| `Docs/07_validation/w94_preregistration.md` | 10,025 | `d40c9abae8390a3888d192bb929838b03e15b9e78d73c781cbe8da4d9b42e527` |
| `Docs/07_validation/w94_evaluation.md` | (this report) | — |
| `D:/ARCMesh/W94-prospective-20261213/FREEZE.json` | 12,287 | `ec938827b7b4e1f190ff215e3704a656f7217e83cbe6781d9ccf6993372c0c98` |
| `D:/ARCMesh/W94-prospective-20261213/results/summary.json` | 37,974 | `de02d16df461c78e6f5eeb26e7e73e5311754c9bbfd0e99db5e6dd4465eafe91` |
| `D:/ARCMesh/W94-prospective-20261213/results/SHA256SUMS` | 4,778 | `5f74637901ed4a039bdffd2754ceeea5720e0b1347fc3b351549f329752d4415` |

New `tools/w94_*`/`Docs` files are LF (0 CR bytes, verified); the two
CRLF production/test files keep their original pure-CRLF style and
`glb.cpp` its pure-LF style. Prospective GLBs/specs are retained under
`D:/ARCMesh/W94-prospective-20261213/results/` (fixtures + `patches/` +
copied `controls/`); dev evidence under
`D:/ARCMesh/W94-diag-20261213/`; logs, preserved originals and
diff-vs-preserved patches under `D:/ARCMesh/W94-20261213-004647/`.

## Commands and timings

Wall-timed foreground shells: preserve 0.305 s; main configure (red)
4.836 s; red build 48.397 s; red run 1.014 s (rc 1, expected); oneAPI
configure 6.954 s; **oneAPI `arcmesh` build 128.480 s (slowest single
shell)**; green incremental build 6.107 s; green run 1.538 s;
W94-dev configure 3.176 s; dev probe+copies build 66.028 s; copy runs
glb 1.467 s / atlas 0.812 s / bake 2.128 s / raster 0.646 s; dev evaluate
19.396 s (internal 16.542 s, slowest launch Blender dense 7.678 s);
prospective configure 3.577 s; prospective probe build 49.561 s; freeze
0.387 s; preflight-only 0.446 s; **single prospective run 19.501 s shell /
18.548 s internal (slowest launch Blender dense 7.604 s; generation
2.040 s)**; post-exit verify 0.473 s. Total timed shell time approx.
365 s plus certainly-short inspections.

```text
cmake -S E:/AI/ARCMesh -B D:/ARCMesh/W94-20261213-004647/build-main -A x64
cmake --build D:/ARCMesh/W94-20261213-004647/build-main --config Release --target arcmesh_glb_tests
cmake -S tools/w94_integration -B D:/ARCMesh/W94-diag-20261213/build -A x64
cmake --build D:/ARCMesh/W94-diag-20261213/build --config Release --target w94_probe w94_glb_tests_copy w94_atlas_tests_copy w94_bake_tests_copy w94_raster_tests_copy
python tools/w94_evaluate.py dev --root D:/ARCMesh/W94-diag-20261213 --probe-exe D:/ARCMesh/W94-diag-20261213/build/Release/w94_probe.exe
cmake -S tools/w94_integration -B D:/ARCMesh/W94-prospective-20261213/build -A x64
cmake --build D:/ARCMesh/W94-prospective-20261213/build --config Release --target w94_probe
python tools/w94_freeze.py --root D:/ARCMesh/W94-prospective-20261213 --build-dir D:/ARCMesh/W94-prospective-20261213/build
python tools/w94_evaluate.py prospective --root D:/ARCMesh/W94-prospective-20261213 --probe-exe D:/ARCMesh/W94-prospective-20261213/build/Release/w94_probe.exe --preflight-only
python tools/w94_evaluate.py prospective --root D:/ARCMesh/W94-prospective-20261213 --probe-exe D:/ARCMesh/W94-prospective-20261213/build/Release/w94_probe.exe
python tools/w94_verify.py --root D:/ARCMesh/W94-prospective-20261213
```

Compliance: edits only in the three named production files (minimal,
newline styles preserved, no reformat) plus new `tools/w94_*` and
`Docs/07_validation/w94_*.md`; no prior-tool/evidence/`AGENTS.md` edits;
nothing deleted; no installs/downloads/commits/pushes; CPU only (no GPU
execution — the oneAPI build is compile/link only and the binary was not
run; Blender factory headless imports only, isolated config, no
renders/saves); no reconstruction; no real/closed/reserved/W5/blind or
past prospective inputs (all fixtures fresh W94 specs, disjoint
parameters); no background shells, subagents or user questions.
Hindsight knowledge pages were searched first (W93/W92 index family);
none contained the W94 production-change design, so the work rests on the
cited source, the glTF 2.0 §3.7.2 rule as qualified by W93, and the runs
above.
