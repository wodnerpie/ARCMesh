# Requirements and scope

## Product and release scope

ARC Mesh is a personal, native Windows photogrammetry tool for one Intel Arc A770 16 GB. The owner settled the direction on 30 November 2026:

- **The first release reconstructs small static objects.** Object datasets are sufficient for first-release development and evaluation. General-purpose scenes, rooms, architecture and large sites remain the long-term goal.
- **Input is unordered RGB photographs alone.** Poses, intrinsics, masks, scale bars and capture metadata are optional and never required to start a reconstruction.
- **Output is a Blender-ready textured GLB**, with PLY/OBJ diagnostics alongside it, plus coverage, confidence, provenance and a quality report. External tools are acceptable for optional simplification or post-editing; ARC Mesh itself produces the mesh and the texture.
- **Observed geometry and inferred fill stay separate.** The user chooses per export whether measured gaps are preserved or the surface is made watertight, and inferred regions are reported as inference rather than shown as observed result.
- **The desktop application follows the reconstruction core.** Its direction comes from the owner's local sketch `Capture d'écran 2026-11-30 005326.png` in the repository root, a supplied reference rather than a tracked asset: a top workflow toolbar (photos, align, mesh, texture, export), a central interactive 3D viewport showing cameras and the model, project and workflow progress on the left, the selected stage's settings and progress on the right, and status, ETA and logs. Quarry, orthographic, GCP and CUDA affordances in that sketch are illustrative, not first-release requirements.

**Object quality target.** Match or beat the local reference on object reconstruction. The active development reference is CPU COLMAP + OpenMVS. ARC Mesh parity is unverified. The [comparison protocol](../07_validation/metrics.md#object-release-comparison-against-the-local-reference) freezes reference versions, backends, inputs, settings, tolerances and metrics on development captures before the held-out run.

**Typical capture budget.** End-to-end reconstruction of a typical object capture should land around ten minutes to four hours depending on the chosen quality mode. This is a planning band from the product definition, not a measured guarantee; the object cohort and the budget per quality profile are frozen from measured data later.

## First-release requirements and candidates

Required for the first object release:

- **Native photos-only alignment with meaningful A770 acceleration.** Feature extraction, matching and geometric verification are device work where they pay; the bundle-adjustment solve keeps an FP64 sparse CPU reference, and any CPU stage left in the production path is justified by measurement. This requirement is independent of the paused T034 renderer.
- **Dense object reconstruction and texturing** that produce the Blender-ready GLB above from the product's own poses.
- **Desktop responsiveness during sustained jobs**, as described under modes below.
- **Locked object evidence** under the comparison protocol above, with the metric set and tolerances frozen on development data before the held-out run and time and VRAM reported.

Candidates, adopted only where measurement shows a gain and never required components: learned matchers and learned stereo (SIFT and classical stereo stay until a measured improvement), hash-SDF/NeuS surface fields (T033 is a verified reference, not a trained model), adaptive residual fields and direct mesh optimization. Verified experiments T031–T033 are evidence, not shipped features.

**A770 specialization is a core engineering goal.** Pursue native hot paths across alignment, dense reconstruction and training, including XMX and ESIMD. Judge them by meaningful gains in end-to-end time or attainable quality at equal memory.

## Non-negotiable constraints

- Runtime and training: native Windows 11 x64, one physical Arc A770 16 GB as the sole permanent GPU target, no other GPUs and no cloud, CUDA or WSL compute. CPU for irregular sparse work, file I/O and numerical references; the GPU performs substantial dense parallel work. No assumption about CPU, RAM, motherboard, SSD or specific driver version: probe them. A remote Hetzner Storage Box holds datasets only; all reconstruction and training stay on this machine.
- Native C++20 with DPC++/SYCL as the primary compute stack; use oneDNN/oneMKL, Level Zero, ESIMD, native Win32 and C++ libraries where justified. Pinned third-party libraries are allowed where they are the right tool, and CPU is allowed as a reference, bootstrap or for supporting work with no meaningful replacement benefit. Production alignment and dense stages are GPU-first, and a hot path is owned when acceleration changes end-to-end results rather than for isolated microbenchmarks. Optional GPU graphics/ray tracing interoperability must remain native. No Python runtime in the production training or reconstruction path; optional external simplification or post-editing tools may consume ARC Mesh output downstream, and evaluation/data-access tools are development references only if explicitly permitted. Provide equivalent C++ paths for strict end-to-end operation.
- All learned weights start from random initialization and are trained on the same A770. No imported foundation model, feature extractor, segmentation network, depth teacher or learned descriptors. Supervision is real RGB with geometry derived locally from those images; independent geometry and synthetic analytic cases are for evaluation and testing only. A classical algorithm, procedural data generator and locally generated pseudo-labels are not external learned weights.
- Input: unordered RGB photographs of one static object or scene, mixed intrinsics permitted. EXIF, camera poses, masks, scale bars or capture metadata optional, not required. Supported input profile includes JPEG/PNG first, TIFF/RAW/video-derived frames later. Capture advice is in [ingestion and capture](../03_geometry/ingest_and_capture.md#camera-and-object-capture-advice).
- Output: the product's GLB plus PLY/OBJ diagnostics; never only splats or a NeRF. Measured surfaces and optional inferred fills are labelled separately and the export chooses between them, with confidence, coverage and provenance in the report.
- Offline reconstruction after installing tools/data; no telemetry or network dependency for execution. Deterministic reference mode plus faster optimized modes.

## Quality dimensions

Evaluate each dimension separately and report it on its own. The owner has not assigned weights or a ranking between them, so no document here should imply one.

- Correct geometry and registration, completeness in observable areas.
- Detail and topology: fine features, thin structures, connected components, manifold and boundary behaviour.
- Texture and appearance: fidelity, seam continuity, downstream mesh usability.
- Honesty and reproducibility: uncertainty, failure detection, provenance.
- Runtime, memory and energy efficiency, judged as a quality/time Pareto view rather than speed alone.

Objects and captures that are reflective, transparent, textureless, non-rigid or extremely thin remain underconstrained. That is a limitation of what the photographs constrain, not a restriction on what the user may try.

A frontier goal means comparing against public classical pipelines and current research on fixed splits and published protocols. Strong performance on dense 360-degree scans is a research target. Beyond small objects, the long-term target includes monuments, rooms, outdoor scenes, and harder capture conditions such as weak texture, varied exposure, repeated patterns, mixed cameras and sparse views.

## Modes

| Mode | Purpose | Proposed policy |
|---|---|---|
| Reference | Debug math and exact reproducibility | CPU FP64 geometry; deterministic GPU reductions when possible |
| Preview | Early feedback and capture guidance | Low-res stereo and coarse mesh |
| Quality | General daily reconstruction | Classical geometry, robust fusion and refinement; learned priors only where a measured comparison shows they help |
| Maximum | Frontier exploration | Full-resolution tiles, alternate hypotheses, repeated pose refinement, larger texture and mesh budgets, configurable hours/energy; specific methods are chosen by measurement rather than fixed here |
| Strict evaluation | Locked benchmark | No target depth/mesh access, no per-benchmark tuning, immutable settings |

Do not silently substitute CPU for an expected GPU kernel. CPU reference algorithms are deliberately available and logged. Set budgets from measurement and give the user control over maximum time, memory, resolution and texture size. Hot-path specialization with XMX/ESIMD and native kernels is a core performance goal in every mode, judged by end-to-end effect rather than by an isolated kernel.

**Desktop responsiveness.** Desktop responsiveness during sustained jobs is a release acceptance condition. GPU work is paced, and the long-run verification in [profiling](../02_platform/profiling.md#desktop-responsiveness-on-the-shared-a770) is run per quality mode: the taskbar round trip and the lightweight D3D11 lane together. The job's owned worker is stopped when either lane times out or either lane loses coverage, instead of continuing unattended. No numeric latency threshold is invented here; desktop protections stay enabled, and remote streaming is not an accepted substitute for local responsiveness.

## Acceptance criteria

Every completed reconstruction records registered views, component sizes, triangulation angles, scale source, residual distributions, coverage, mesh manifold defects, uncertainty, elapsed stage time, peak GPU allocation and WDDM budget. A run that cannot register enough images returns a partial result and a failure reason rather than fabricating a full mesh. A reconstruction can be useful without watertightness, so the export states which mode produced it: an evidence-preserving mesh keeps measured gaps, a watertight mesh closes them, and every triangle added by inference is flagged as such rather than counted as observed surface.

GLB acceptance follows the validator and Blender import check in [texturing](../05_surface/texturing.md), and a watertight export is checked for being closed and manifold before it is written.

See [architecture](architecture.md), [metrics](../07_validation/metrics.md), and [decision log](decisions.md).
