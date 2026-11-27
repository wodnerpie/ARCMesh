# Requirements and scope

## Non-negotiable constraints

- Runtime and training: native Windows 11 x64, one physical Arc A770 16 GB, no other GPUs or cloud training. CPU for irregular sparse work, file I/O and numerical references; the GPU performs substantial dense parallel work. No assumption about CPU, RAM, motherboard, SSD or specific driver version: probe them.
- Native C++20 with DPC++/SYCL as the primary compute stack; use oneDNN/oneMKL, Level Zero, ESIMD, native Win32 and C++ libraries where justified. Optional GPU graphics/ray tracing interoperability must remain native. No Python runtime in the production training or reconstruction path; external official evaluation/data-access tools can be used as development references only if explicitly permitted. Provide equivalent C++ paths for strict end-to-end operation.
- All learned weights start from random initialization and are trained on the same A770. No imported foundation model, feature extractor, segmentation network, depth teacher or learned descriptors. A classical algorithm, procedural data generator and locally generated pseudo-labels are not external learned weights.
- Input: unordered RGB photographs of one static scene/object, mixed intrinsics permitted. EXIF, camera poses, masks, scale bars or capture metadata optional, not required. Supported input profile includes JPEG/PNG first, TIFF/RAW/video-derived frames later.
- Output: explicit triangle mesh with UV atlas and textures (GLB plus PLY/OBJ diagnostics), coordinate frame, scale status, per-vertex/face confidence, observation coverage, provenance and quality report. Do not output only splats or a NeRF. Keep measured surfaces separate from optional inferred hole fills.
- Offline reconstruction after installing tools/data; no telemetry or network dependency for execution. Deterministic reference mode plus faster optimized modes.

## Quality hierarchy

1. Correct geometry and registration, completeness in observable areas, fine detail and correct topology.
2. Honest uncertainty, robust failure detection, reproducibility.
3. Texture fidelity and seam quality, downstream mesh usability.
4. Runtime, memory and energy efficiency. Optimize a quality/time Pareto frontier, not speed alone.

A frontier goal means compare against public classical pipelines and state-of-the-art research on fixed splits and published protocols; never redefine a benchmark to hide failures. Strong performance on dense 360-degree scans is realistic as a research target; unqualified superiority on all images is not. Target multiple categories: small tabletop objects, textured monuments, indoor rooms, large outdoor scenes, thin structures, weak texture, varied exposure, repeated patterns, mixed cameras, sparse views. Dynamic scenes, mirrors/transparency, and scenes with no baseline are explicitly flagged as underconstrained. Initial product covers static diffuse/mostly opaque objects and scenes.

## Modes

| Mode | Purpose | Proposed policy |
|---|---|---|
| Reference | Debug math and exact reproducibility | CPU FP64 geometry; deterministic GPU reductions when possible |
| Preview | Early feedback and capture guidance | Low-res stereo and coarse mesh |
| Quality | General daily reconstruction | Classical + trained priors + robust fusion + refinement |
| Maximum | Frontier exploration | Full-res tiles, alternate hypotheses, repeated pose refinement, adaptive SDF and mesh refinement; configurable hours/energy |
| Strict evaluation | Locked benchmark | No target depth/mesh access, no per-benchmark tuning, immutable settings |

Do not silently substitute CPU for an expected GPU kernel. CPU reference algorithms are deliberately available and logged. No hard target runtime is known yet. Set budgets after platform measurement; give the user control over maximum time, memory, resolution and texture size.

## Acceptance criteria

Every completed reconstruction records registered views, component sizes, triangulation angles, scale source, residual distributions, coverage, mesh manifold defects, uncertainty, elapsed stage time, peak GPU allocation and WDDM budget. A run that cannot register enough images returns a partial result and a failure reason rather than fabricating a full mesh. A reconstruction can be useful without watertightness; distinguish a watertight export mode from an evidence-preserving export.

See [architecture](architecture.md), [metrics](../07_validation/metrics.md), and [decision log](decisions.md).
