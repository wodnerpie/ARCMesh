# Full document index

All files are Markdown; use a Markdown reader or an IDE.

## 00_overview

- [Proposed system architecture](00_overview/architecture.md)
- [Architecture decision records (initial)](00_overview/decisions.md)
- [Requirements and scope](00_overview/requirements.md)

## 01_research

- [Frontier context and strategy](01_research/frontier.md)
- [Research map: what to borrow, what to replace](01_research/methods.md)

## 02_platform

- [A770-specific specialization acceptance checklist](02_platform/arc_specialization_checklist.md)
- [Intel Arc A770 hardware: map algorithms to silicon](02_platform/hardware.md)
- [Native GPU library conformance: oneDNN and tiny-dpcpp-nn](02_platform/library_probes.md)
- [SYCL kernel design and XMX specialization](02_platform/kernel_design.md)
- [Memory management for a 16 GB Windows GPU](02_platform/memory.md)
- [Profiling, autotuning, and reliability](02_platform/profiling.md)
- [Windows 11 native toolchain and bring-up](02_platform/windows_toolchain.md)

## 03_geometry

- [Camera geometry and coordinate conventions](03_geometry/cameras.md)
- [Native dense multi-view stereo (MVS)](03_geometry/dense_stereo.md)
- [Multi-view depth fusion, free space and sparse TSDF](03_geometry/fusion.md)
- [Image ingestion, radiometry and capture quality](03_geometry/ingest_and_capture.md)
- [Structure from Motion: strong baseline and native redesign](03_geometry/sfm.md)

## 04_learning

- [Self-supervised objectives and failure prevention](04_learning/losses.md)
- [Locally trained correspondence and retrieval network](04_learning/matching_network.md)
- [Native C++ training runtime: no PyTorch dependency](04_learning/native_training.md)
- [Compact adaptive stereo network: proposed flagship learned module](04_learning/stereo_network.md)
- [Training on one Arc A770 from scratch](04_learning/training_strategy.md)

## 05_surface

- [Differentiable rendering and gradients](05_surface/differentiable_renderer.md)
- [Adaptive mesh extraction, topology and cleanup](05_surface/mesh_extraction.md)
- [Explicit mesh optimization: final geometric detail](05_surface/mesh_refinement.md)
- [Per-scene optimization and quality-driven compute allocation](05_surface/optimization_schedule.md)
- [Mesh-first surface representation: sparse residual SDF](05_surface/representation.md)
- [Texture reconstruction, UVs and export](05_surface/texturing.md)
- [Photos-only CPU workflow and capture envelope](05_surface/photos_cpu_workflow.md)

## 06_data

- [Dataset strategy: RGB-only training, independent geometry evaluation](06_data/datasets.md)
- [Expanded public multi-view photography catalog](06_data/public_dataset_catalog.md)
- [Storage Box and local cache strategy](06_data/storage_and_cache.md)
- [Native data pipeline and pseudo-label generation](06_data/preprocessing.md)
- [Procedural test scenes and independent physical ground truth](06_data/synthetic_and_capture.md)

## 07_validation

- [Research experiments and autonomous improvement loop](07_validation/experiments.md)
- [Evaluation: geometric accuracy first](07_validation/metrics.md)
- [Local measured-capture intake and validation](07_validation/measured_capture_intake.md)
- [Two-arm benchmark workflow: admission, freeze, camera gate, one shot](07_validation/benchmark_workflow.md)
- [Fixed-stage benchmark profiles and real-command adapters](07_validation/benchmark_fixed_profiles.md)
- [CPU baseline executor, independent surface gate and inert dress rehearsal](07_validation/benchmark_execution_contracts.md)
- [Photos-only surface completeness and capture envelope](07_validation/photos-surface-envelope/RESULT.md)
- [Exposure and lighting robustness for the photos-only CPU workflow](07_validation/photos-lighting-exposure/RESULT.md)
- [Lighting/exposure release review](07_validation/photos-lighting-exposure/PUBLICATION.md)
- [RGB-only CPU camera initialisation: staged SIMPLE_PINHOLE](07_validation/cpu_rgb_init_staged.md)
- [Next-capture release path: sealed intake, exact frames and Windows rehearsal](07_validation/next_capture_release_path.md)
- [Test plan and numerical conformance](07_validation/tests.md)
- [W2 object reconstruction: first real dense + fused surface baseline](07_validation/w2_object_baseline.md)

## 08_engineering

- [Proposed initial configurations and reproducibility](08_engineering/configuration.md)
- [Core C++ data contracts and pipeline APIs](08_engineering/interfaces.md)
- [Windows reliability, checkpointing and long runs](08_engineering/recovery.md)
- [Suggested code repository layout and build discipline](08_engineering/repository.md)

## 09_roadmap

- [Handoff instructions for an autonomous coding agent](09_roadmap/agent_handoff.md)
- [First implementation backlog (agent-ready)](09_roadmap/first_tasks.md)
- [Execution roadmap: ambitious but gated](09_roadmap/milestones.md)

## 10_references

- [Glossary and recurring traps](10_references/glossary.md)
- [Annotated source index](10_references/sources.md)
