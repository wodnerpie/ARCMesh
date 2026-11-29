# First implementation backlog (agent-ready)

The following tasks are intended to be implemented sequentially with verifiable outputs. No downloaded learned weights, no cloud or CUDA, native Windows only. Each task records files changed, build/test commands, measured results, and remaining problems. Do not claim code compiles until actually built on target machine.

## Sprint 0 — prove the platform

- T001 (verified): native C++20 build, strict A770/Level Zero selection, profiled device kernel and checked readback. See the [GPU smoke check](../02_platform/windows_toolchain.md#gpu-smoke-check) and [environment lock](../../environment.lock.json).
- T002 (verified): device USM buffers with event-safe lifetime, live WDDM budget checks, sticky async errors, and cooperative cancellation. Native GPU tests cover lifetime, overflow, budget rejection, and cancellation. See the [runtime contract](../08_engineering/interfaces.md#gpu-runtime-contract).
- T003 (verified): nine CPU-checked GPU microbenchmarks, `joint_matrix` capability query, and DPAS confirmed in the A770 JIT binary. See the [kernel suite and XMX evidence](../02_platform/profiling.md#t003-kernel-suite-and-xmx-evidence).
- T004 (verified audit): oneDNN forward/backward shapes and the pinned tiny-dpcpp-nn Windows build ran on the A770. MLP and hash-parameter gradients passed; hash coordinate gradients are unsupported. See the [native library audit](../02_platform/library_probes.md).
- T005 (verified): bounded soak on the locked Windows/A770 environment, and process restart from a verified checkpoint after corruption. See the [recovery procedure](../08_engineering/recovery.md#t005-gpu-soak-and-restart) and [G0 review](milestones.md#g0-platform-review).

## Sprint 1 — camera and geometry

- T010 (verified): native WIC decoder, direct EXIF orientation normalization, exact sRGB→linear conversion, area pyramid and bounded tile cache; tests cover odd resolution, all eight orientations and 8/16-bit decode. See the [CPU ingestion implementation](../03_geometry/ingest_and_capture.md#t010-cpu-ingestion-implementation).
- T011 (verified): pinhole and radial-tangential projection/unprojection with analytic Jacobians, double-precision SE(3), half-pixel resize/crop intrinsics, two-camera plane/sphere generators, and a float SYCL project/unproject path checked against the FP64 CPU reference on the A770. See the [camera and pose implementation](../03_geometry/cameras.md#t011-camera-and-pose-implementation).
- T012 (verified): classic COLMAP text import for supported pinhole/radial-tangential cameras, strict ID/reference/track validation, COLMAP corner-to-integer pixel conversion, and a CPU reprojection/tracks diagnostic. The public south-building model and actual JPEGs verified parity. See the [COLMAP import section](../03_geometry/sfm.md#t012-colmap-text-model-import).
- T013 (verified): CPU scalar plane sweep for two/three calibrated views in `src/geometry/sweep.{h,cpp}` with `arcmesh sweep` on COLMAP models; exact known geometry, occlusion and flat-patch tests, and explicit camera-z / inverse-depth conventions. See the [T013 section](../03_geometry/dense_stereo.md#t013-cpu-scalar-plane-sweep) and [south-building evidence](../../benchmarks/sweep/t013-south-building.json).
- T014 (verified): SYCL streamed plane sweep in `src/gpu/sweep.{h,cpp}` with in-kernel per-pixel reductions (O(W*H) device state, no cost volume), CPU/GPU parity tests, bit-exact launch splits and a 2048x1536 high-res memory test; `arcmesh sweep --device both` compares CPU and GPU on real data. See the [T014 section](../03_geometry/dense_stereo.md#t014-sycl-streamed-plane-sweep) and [south-building evidence](../../benchmarks/sweep/t014-south-building.json).
- T015 (verified): CPU multi-view PatchMatch in `src/geometry/patchmatch.{h,cpp}` with checkerboard candidate propagation, plane-warped ZNCC scoring, decaying perturbations, forward/reverse geometry-consistency votes and confidence; `arcmesh patchmatch` compares against the sweep and logs failure patterns. See the [T015 section](../03_geometry/dense_stereo.md#t015-cpu-multi-view-patchmatch) and [south-building evidence](../../benchmarks/patchmatch/t015-south-building.json).
- T016 (verified): SYCL PatchMatch in `src/gpu/patchmatch.{h,cpp}` with ping-pong O(W*H) state, race-free checkerboard passes, in-kernel plane-warped scoring and a consistency/confidence pass; CPU/GPU parity tests, bit-exact launch splits and a 2048x1536 memory bound with a bounded dispatch length; `arcmesh patchmatch --device both` compares on real data. See the [T016 section](../03_geometry/dense_stereo.md#t016-sycl-patchmatch-with-cpu-parity) and [south-building evidence](../../benchmarks/patchmatch/t016-south-building.json).

## Sprint 2 — functional mesh

- T020 (verified): sparse TSDF fusion in `src/geometry/fusion.{h,cpp}` (CPU reference: 8³ blocks along surface bands, projective TSDF integration with capped weights, separate free-space evidence, unknown sentinel) plus the SYCL integration in `src/gpu/fusion.{h,cpp}` with CPU parity. Tests cover plane signs, thin rods, occlusion, unknown cells, weight caps and determinism. See the [T020 section](../03_geometry/fusion.md#t020-sparse-tsdf-fusion-verified) and [south-building evidence](../../benchmarks/fusion/t020-south-building.json).
- T021 (verified): streamed Marching Cubes in `src/geometry/marching_cubes.{h,cpp}` over the sparse T020 blocks with canonical int64 edge keys, asymptotic-decider face resolution, gradient normals and outward winding, plus binary PLY export in `src/geometry/ply.{h,cpp}`, a mesh audit and `arcmesh extract` for analytic shapes. Tests cover sphere, box, torus, saddle, an ambiguous cell, thin plate, disconnected components, open sheet, exact zero, brick seams (bit-identical), int64 voxel indices and the PLY round trip. See the [T021 section](../05_surface/mesh_extraction.md#t021-streamed-marching-cubes-verified) and [analytic evidence](../../benchmarks/mesh/t021-analytic.json).
- T022: UV atlas and visibility-aware texture baking; CPU BVH then GPU/SYCL or Embree candidate. Export GLB, validate Blender/import and checkerboard alignment.
- T023: full `reconstruct` CLI with stage DAG, checkpoints, budget and failure report. Run small real object from RGB images to mesh. Freeze geometry-only baseline.

## Sprint 3 — trainable modules and surface

- T030: tensor and explicit reverse graph, basic ops/AdamW, finite-difference tests and tiny training regression.
- T031: native CNN encoder, descriptor loss on local SfM tracks; run 1k step smoke, held-out registration comparison. Scale only if better.
- T032: differentiable calibrated warp/correlation and compact stereo recurrent network; classical pseudo-label builder and RGB-only losses. Gradient and coverage checks before pilot.
- T033: global hash SDF, tiny MLP, hash interpolation, SDF initialization and numerical spatial gradients. Tiny synthetic exact surface test (eval only).
- T034: NeuS-style renderer and backward; plane/sphere/color/alpha tests; train one scene from RGB/depth priors, measure mesh before/after.
- T035: high-res ray tiling/recompute, field extraction, refine geometry and texture. Compare quality under memory cap. Gate G6.

## Agent constraints

Use source references and local compiler help, do not invent APIs. Prefer small commits with executable tests, update ADRs only when measured. Avoid downloading huge datasets before manifest and license. Never silently change goals (e.g. train on imported weights, substitute GPU or WSL, use only splats). If a source library is incompatible, isolate the failed contract and implement a native substitute rather than abandoning target. No test-set tuning. Each task result includes exact commands run, exit codes, hashes, numeric results, unresolved compatibility and next actionable work. See [repository](../08_engineering/repository.md) and [experiments](../07_validation/experiments.md).

## First-pass data infrastructure (revision 0.2)

Alongside platform/repository bring-up, establish a minimal dataset manifest and configurable mounted-source/local-cache paths; measure the Storage Box and validate a small staged multi-view sample. See [storage and cache](../06_data/storage_and_cache.md) and [public dataset catalog](../06_data/public_dataset_catalog.md). Do not bulk download or impose an arbitrary cache size during this pass. Keep later optimizations contingent on actual I/O and GPU utilization measurements.
