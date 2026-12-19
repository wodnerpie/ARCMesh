# CPU acceleration live integration — 2026-12-17

Integration of the two verified CPU performance patches into the corrected
live tree at `E:/AI/ARCMesh`, built and measured fresh in a private D:
root. This record supersedes the acc17 comparison basis (experimental
snapshot) with a comparison against the **actual qualified photos-v6
binary** on the **corrected default path** (guided frontier PnP off by
default). It is not a promotion and not a confirmation study: the launcher
default remains pinned to the qualified v6 executable (see Identities).

Evidence root (everything below is relative to it unless marked otherwise):
`D:/ARCMesh/cpu-accel-integration-20261217-v1/`

## Identities

| Item | SHA-256 / value |
|---|---|
| Dense patch `D:/ARCMesh/perf-v2a/final.patch` | `f9855dd994b3ea21933ce2d69519ad91900f9f09443df199d04e2a2af168f959` |
| Alignment patch `D:/ARCMesh/acc17/alignment.patch` | `2bb7e5b53fc64c9a272a97315c63574593f70d1a8b6ee84961fd8d11a0547cc8` |
| Live HEAD at integration | `150833fc166ff9edbe8092cd38ed4c2e3bee7761` (tree already heavily dirty; preserved) |
| Corrected pre-integration exe `D:/ARCMesh/photos-reliable-geometry-20261217-v1/build-corrected2/arcmesh.exe` | `7c2d89bf5860827112ca672bbb63b3ed16cc72fe85889e3c2c8fbac7c13d86d4` |
| Qualified v6 exe `D:/ARCMesh/photos-lighting-20261216-v1/build-final/arcmesh.exe` | `5323b6c8cc90ba3752290287c5a3602e0b681f3c0d4fe1e6ab41ffe16bd401b3` |
| Integrated exe `build-integrated/arcmesh.exe` = immutable copy `immutable/arcmesh.exe` (read-only) | `bb6b53704ec8a596bd28feaff56e4d78b65ec9555ffad7750f706aab48f4be77` |
| OpenCV `opencv_world4100.dll` (identical beside both exes) | `e6e31e55b9b377b775782c4b27a80b2460dffe3dbee7898e034d25729dca0198` |
| Source manifest pre (410 files) | `c62534d4616f7dd7d906d792204f9b2c33eb5c0386227c52368fbae99937a3f6` |
| Source manifest post (411 files; also `source-manifest.sha256` in this directory) | `835fd1cb08829d06270c4dc047a547ab877b6f9024e0bd7f969cd6a068a75b38` |

Compiler: IntelLLVM `icx-cl` from oneAPI 2026.1
(`C:/Program Files (x86)/Intel/oneAPI/2026.1/bin/icx-cl.exe`),
RelWithDebInfo, Ninja, OpenCV 4.10.0. All executions: process affinity
CPUs 4–7 (mask `0xF0`) enforced in the driver before launch, priority
BELOW_NORMAL; serial CTest (`-j1`) with `-LE gpu` only. No GPU commands,
no installs/downloads, no historical/consumed/real/blind/reserved inputs.

## Application accounting (live tree)

`git apply --check` passed for both patches before applying; applied
dense patch then alignment patch; `git apply --check --reverse` then
passed for both, proving exact application. Pre/post source-manifest
diff (`evidence/manifest-diff-pre-post.txt`,
`7b45b4365d99062382c66d64204ae5b889cd234e4f2e64ed007762c010e37718`) is
exactly the 10 patch-touched paths — nothing else in the 411-file live
source scope changed during integration, build, regression, or workflow
runs (post-apply vs final pre-docs manifests identical; `git status`
snapshots identical). All 10 post-patch files are byte-identical modulo
CRLF to their `D:/ARCMesh/acc17/work/` counterparts, including
`CMakeLists.txt`.

| Changed path | Post SHA-256 |
|---|---|
| `CMakeLists.txt` | `43afc3c136bd27bcc2f2e2db20120aa7afe6bbdbf0815c38a503e7708c5c18dc` |
| `src/geometry/dense_workers.h` (new) | `3b1c9de9fa5761cd8c651624d2e22739e075400637c5b2a5d2ed7ba1463a3afc` |
| `src/geometry/patchmatch.cpp` | `ed300ed67a17033b69e635514f2c9635df39669afdde5114648177e7281fe7fe` |
| `src/geometry/sweep.cpp` | `b9658c97611d4592c8950dd9c1ec6065cd4844b4932dafd60064b080ebe20ace` |
| `src/sfm/incremental.cpp` | `0766f34ede8d9d42621912ab6d2447c73e4290d3e5438fe433614f90fc71d830` |
| `src/sfm/matching.cpp` | `e0bf4113b348b9fef3f8a1fa3e7798a65fa9b3de77d55a8372e98825c54f8860` |
| `src/sfm/matching.h` | `0fa399574354ad0d4f0cae36214f56af8e4d848dbef67824331f58f6223f3e68` |
| `tests/geometry/patchmatch_tests.cpp` | `b61ff429414748d753835a042a72f6351f25e84d595c0f13994b3985cf12b67f` |
| `tests/geometry/sweep_tests.cpp` | `4c46000ab3949949813d9099a4006b8a633cec81185d645d6b9ff1aa076ca764` |
| `tests/sfm/sfm_tests.cpp` | `3a68fe9f2f02e0dc64ef08608e4feae8957ac70c66b8b9fcb0f1518eea4538ee` |

Preservation: experimental policy, prior gates, historical evidence,
launchers and defaults untouched. In particular these pre/post hashes are
identical (integration changed none of them): `src/app/photos.cpp`
`c1a049a050dc8bad809bcbfb58f8b309d16999954c726dcd48d1683117f9c0b1`,
`src/app/main.cpp`
`50b6d0ed295da71b9ca184c61f220ebfab115d4eaef5f38f5302cb1ec7cf48e9`,
`src/app/align.cpp`
`5785e728f3a7d1d35637956ea87f15a740c08fdb0717d7b9fce634d8de34305c`,
`src/sfm/island_bridge.cpp`
`7925ed64daf19d4c10c850def60b463f1ea039690f4b16bb4b8e2d7655f677e7`,
`src/sfm/incremental.h`
`93b4a3124a2a064e22c34f2597b37578123213970ac39a93a367c46fab6cd9d7`,
`src/app/photos_publication.h`
`5a184eeb80f556679f0a2fe989ff7d826ea4225a4e2d8997caaefe239d6ef86f`.
The workbench launcher still pins the qualified default
CLI `5323b6c8…401b3`; no launcher or default was changed, and the
integrated binary is not wired in as any default.

### Guided frontier PnP is off on the default path (corrected gate)

- `src/app/photos.cpp` adds `--guided-frontier-pnp` to the align retry
  flags only inside `if (options.experimentalReliableGeometry)`
  (photos-v9 opt-in); the default v6 branch never adds it.
- `src/app/align.cpp`: `guidedFrontierPnp` defaults false; the
  auto-policy retry sets only `islandBridge = true`.
- `src/sfm/island_bridge.cpp` pnpGrowFrontier: descriptor-guided fallback
  guarded by `options.guidedFrontierPnp`.
- Runtime corroboration on both matched pairs below: island bridge was
  enabled by the auto-policy retry in both binaries, with decision
  "no unregistered verified island" and `pnp_growth_views = 0` — the
  guided branch never fired (see Limits for what this does not prove).

## Build

Fresh out-of-source build in `build-integrated/` (configure 4.5344 s,
build 211.2481 s, both rc 0; exact commands in `evidence/runs.tsv`):

```
cmake -S E:/AI/ARCMesh -B D:/ARCMesh/cpu-accel-integration-20261217-v1/build-integrated -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_CXX_COMPILER=icx-cl -DARCMESH_OPENCV_ROOT=E:/AI/ARCMesh/.tools/opencv-4.10.0 -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build D:/ARCMesh/cpu-accel-integration-20261217-v1/build-integrated --parallel 4
```

52 executables/DLL hashed in `evidence/binary-hashes.json`
(`10e725e919f45084b3c1f7a47aaaae36b774e1c3a51fd7fddedbd374d6c7a3af`);
`immutable/arcmesh.exe` is a hash-identical read-only copy of the built
CLI, reverified after all runs.

## Full CPU regression — 44/44, single pass

Inventory before runs: 44 tests under `ctest -LE gpu`
(`evidence/inventory.json`). Run once each, serially, in five partitions
(no retries, no skips; JUnit failures/errors/skipped all zero):

| Partition | Tests | Wall (s) | rc | JUnit SHA-256 |
|---|---:|---:|---:|---|
| quick | 38 | 51.9215 | 0 | `3d74d8ffc2dad85ba5fa4b29afc9c9056b53523cb69205b140ad98854c0ec2a9` |
| mid (sweep, patchmatch, exact_consensus) | 3 | 79.7454 | 0 | `51d0525ed28983e610cbbc8ed00df15f401967a53013d9dfccca5a95f0da56e9` |
| sfm | 1 | 156.1698 | 0 | `62df8a9a97d9386ce8ca22c6b3f185fc0154c54a52eb7ed0dd68dde923ab50f4` |
| camrec (camera_recovery_acceptance) | 1 | 350.7562 | 0 | `f84a45bbecb3287315e049eb14b54707d7938ae9b0f3cd0200265d04bddf45e6` |
| workflow (photos_workflow_acceptance) | 1 | 1624.7010 | 0 | `29fd1fb60cf2df0e5c959e6b404629e17ea4c9344f4b86cad3c6990d43f19eb8` |

Partition wall sum 2263.2939 s; summed JUnit test time 2255.34 s.
Per-test JUnit durations (s): supervisor 2.77644, smoke 0.136672, image
0.0907191, image_cli 0.166935, geometry 0.0327534, global_sfm 0.0955898,
pair_refit 0.0614726, refit_accept 0.052297, camera_qualification
0.813244, subject_motion 0.631134, subject_handoff 0.177757,
background_separation 0.12616, photometric_normalization 0.188204,
albedo_recovery 17.2865, sweep 24.647, patchmatch 29.02,
exact_consensus 24.4557, fusion 1.69383, stereo_prior 0.0649666,
surface_placement 0.0401869, marching_cubes 0.843523, mesh_orient
0.0566513, atlas 0.788716, bake 1.78156, glb 1.18399, raster 0.629987,
nn 0.238665, pipeline 0.323816, reconstruct_budget 6.84077,
reconstruct_reuse 11.4822, readiness 0.0252466, depth_range 0.0271846,
exact_feed_confidence 0.0274088, atlas_record 0.0551543, surface_export
0.1389, atlas_compact 0.230059, colmap 0.0973006, sfm 154.599,
photos_publication 0.0730633, camera_recovery_acceptance 349.152,
photos_workflow_acceptance 1623.15, photos_lighting_cli 0.924348,
gpu_conversion 0.0534546 (device-free, as in acc17), pacing 0.057174.

## Matched default-photos equivalence vs qualified v6

Fresh RGB-only synthetic **development** inputs, generated for this
integration and disjoint from the acc17 sets (pixel-hash overlap 0/47 and
0/24 respectively). Staged inputs contain PNG files only (re-encoded RGB,
named by pixel SHA-256, fixed timestamps); no truth, calibration, bounds,
masks, generator metadata or order cues were present in the input
directories or used by either binary (`photos.json` in every run reports
`truth_used=false`, `reference_calibration_used=false`, `masks_used=false`,
`fixture_metadata_used=false`).

- Success: v6 `synth-capture --views 47 --width 228 --height 228
  --texture hash --cells-per-unit 11.3721` (render 3.1904 s), staged to
  `rgb-success/` (47 PNGs; `evidence/rgb-success.sha256`
  `f183166392239697629d49ad621225186cca4090ce5a4bbf2eaf5dad46e22776`).
  The render tree (with its truth file) was never passed to `photos`.
- Refusal: analytic-field generator (`gen_refusal.py`, copy of the acc17
  fixture generator, hash `118ec494…21f51`) with new seed `2026121717`,
  224×224, 12 views/ring, elevations −13/+13°, staged to `rgb-refusal/`
  (24 PNGs; manifest `be4945e2f7fa155f4b5f089681a3ed57d3069828254addec8c261a22d6b64a78`).
- Each arm: `<exe> photos --images <dir> --output <fresh-out> --device cpu
  --json` via the same env harness. Order alternated: success v6 first;
  refusal integrated first. Full accounting in `evidence/runs.tsv`
  (`769244aa52ed6551384a165158c5b0ce7c4c087c5aa5b0bac30bd982e4ca2405`),
  outputs in `out-success-{v6,integrated}` / `out-refusal-{integrated,v6}`,
  comparison in `evidence/workflow-compare.json`
  (`96380faf3d7774559b508e4c3a6f6b130cb440f24c823cebeaf41f7606328411`,
  produced by `compare.py` `026648d9…3b75`).

| Pair | Wall v6 (s) | Wall integrated (s) | Ratio | Align total v6 → integrated (s) | Matching v6 → integrated (s) | Reconstruct v6 → integrated (s) |
|---|---:|---:|---:|---:|---:|---:|
| 47-view success | 917.9547 | 686.6656 | 1.337x | 480.296 → 482.526 | 3.9729 → 1.16078 (3.42x) | 434.138 → 200.664 (2.16x) |
| 24-view refusal | 142.8092 | 142.2095 | 1.004x | 140.457 → 139.872 | 1.03009 → 0.345608 (2.98x) | — (refused before reconstruct) |

Success equivalence: 212 files in each output; 205 byte-identical, 7
differing, none only-in-one. Identical includes `run/model.glb`
(`7a7c015b1b1f80e7b1c64aa43d8c212bb9b4b197c5670c8bf76bc61482b15c58`),
`run/mesh.ply` (`48c6f2d96f962299f0b4d53f6af5036bf703a36d5b31713925b587d9d630cdfe`),
sparse `model/{cameras,images,points3D}.txt`, `run/field.tsdf`,
`run/texture.amtex`, all depth data. Both: policy `photos-v6`, ok=true,
102/102 reconstruct stages succeeded (0 skipped), surface quality passed
with 5380 triangles, 1 component, 0 non-manifold edges. The 7 differing
files are fully accounted for: `logs/align.stdout.log` (only `seconds.*`
fields), `photos.json` and `run/consistency.json` (zero non-timing,
non-path differences under JSON normalization), `run/model.json` and
`run/run-provenance.json` (`path_digest` only), and
`logs/reconstruct.stdout.log` / `run/manifest.json` (`path_digest` plus
the stage-0 `model.json` and stage-95 `consistency.json` artifact-hash
cascade caused by the output-directory name embedded in `model.json`
paths and timing contents in `consistency.json`). No geometry, camera,
registration-count, or mesh-content difference exists.

Refusal equivalence: 31 files in each output; 29 byte-identical
(including the complete sparse model), 2 differing (`logs/align.stdout.log`
seconds only; `photos.json` zero normalized non-timing differences),
none only-in-one, and no `run/` tree or mesh published by either binary.
Both exited 1 with `ok=false`, `failed_stage=capture-envelope`, identical
reason text, and identical envelope metrics (24 views, covering radius
75.8687347883°, nearest-neighbour max 28.1797182659°). This proves the
integrated default refuses exactly where qualified v6 refuses, on this
fresh negative.

## Remaining limits

- **Timing basis changed.** The acc17 1.87x was against the experimental
  snapshot on different inputs. Against actual qualified v6 here:
  whole-workflow success wall 1.337x, driven by dense reconstruction
  (2.16x internal); alignment **total** is unchanged (~1.00x on both
  pairs) despite the matching sub-stage improving ~3x, because matching
  is a small part of alignment wall. The refusal pair is alignment-bound,
  so its wall ratio is 1.004x. Do not quote 1.87x for the v6 comparison.
- **Single pair per case, shared machine.** One success and one refusal
  run per binary, order alternated, affinity-isolated to CPUs 4–7 at
  below-normal priority while another agent used CPUs 0–3; cache/memory
  contention is unmeasured. Treat ratios as indicative, not isolated
  benchmarks.
- **Synthetic spheres only.** Fresh development fixtures (native
  synth-capture sphere; analytic-field sphere). No real, blind, reserved
  or historical capture was used, and no accuracy-against-truth claim is
  made (truth files were excluded from inference and never scored).
- **Guided-PnP runtime evidence is narrow.** The gate rests on code
  inspection plus the corrected default-off design; in these runs the
  bridge found no island (`pnp_growth_views=0`), so no forced frontier
  failure exercised the gated branch. Equivalence on a capture where
  guided growth would have fired pre-correction is not claimed here.
- **Exactness scope.** The integrated exact-consistency SFM test (which
  compares pose/point components exactly, twice) passes inside the
  44-test regression. The acc17-documented one-bit diagnostic failure
  belonged to the earlier rejected Ember patch, not these accepted
  patches; no TSan or universal-reproducibility claim is made.

## Reproduction

Private root `D:/ARCMesh/cpu-accel-integration-20261217-v1/`; driver
(`driver.py` `28dbe57fb87647057a4093f96b039f9ca4733800e42c656592ba0dd3ba9671a4`)
sets affinity mask `0xF0` + BELOW_NORMAL and writes create-exclusive logs
plus `evidence/runs.tsv` — reruns need a fresh root/tags. Sequence:
`pre` (hash asserts + apply --check + pre-manifest) → `apply` →
`configure` → `build` → `inventory` → `ctest-quick`, `ctest mid`,
`ctest sfm`, `ctest camrec`, `ctest workflow` → `gen-success`,
`gen-refusal` → `workflow success-v6`, `workflow success-integrated`,
`workflow refusal-integrated`, `workflow refusal-v6` → `compare.py`.
`env.cmd` is the acc17 oneAPI/MSVC environment wrapper (hash
`8cb4667e001314b17d964a0e77400b50bc452799c78509b4bf977670a1f20ce9`).
