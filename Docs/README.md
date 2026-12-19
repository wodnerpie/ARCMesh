# ARC-Mesh — native Windows photogrammetry for the Arc A770

**Product and engineering documentation | 30 November 2026 | revision 0.3**

Target: one Intel Arc A770 16 GB (Alchemist / Xe-HPG), native Windows 11, C++20 and Intel SYCL/oneAPI, all model weights trained locally from random initialization, RGB photographs in and explicit textured triangle meshes out. No remote compute, CUDA, WSL, pre-trained learned weights, or dependency on a Python ML runtime. CPU and system RAM/SSD are allowed and should be used where they are the right tools. Reference implementations may be studied; importing their learned weights is not allowed in the strict training track. Parts of this engine exist and are measured (see the roadmap and `benchmarks/`); the rest is design.

## Main conclusion

Build a **geometry-first, locally learned, test-time-optimized reconstruction system**, not a miniature foundation model. The first release is an object reconstructor: small static objects from unordered RGB photographs to a Blender-ready textured GLB, with the [first-release workstreams](09_roadmap/milestones.md#first-release-object-reconstruction-workstreams) as its gates. Classical calibrated multi-view geometry supplies the required physically anchored constraints, fusion and mesh extraction. Learned matching and stereo, neural or adaptive surface fields and mesh optimization are candidate experiments: each is adopted only where a measured comparison shows a gain, and the product contract is satisfied without them. Native XMX/ESIMD specialization of the hot paths is a core performance goal rather than an experiment, judged by end-to-end effect. Invest in memory scheduling, robust estimation and uncertainty. Treat every research novelty as a falsifiable hypothesis.

Frontier is a benchmark claim, not an architecture name. A single A770 may be competitive in well-observed scenes with extensive per-scene computation; there is no evidence this plan will outperform every commercial or large learned system, especially sparse-view, reflective, dynamic or textureless cases. More engineering cannot recover absent physical information. Do not equate render quality with geometric fidelity.

## Reading order

| Directory | Purpose |
|---|---|
| [00_overview](00_overview/requirements.md) | Requirements, architecture, success criteria, design decisions |
| [01_research](01_research/methods.md) | Literature, transfer of ideas and frontier comparison |
| [02_platform](02_platform/hardware.md) | A770 capabilities, Windows runtime, memory and performance |
| [03_geometry](03_geometry/cameras.md) | Calibration, SfM, dense matching, depth fusion |
| [04_learning](04_learning/training_strategy.md) | Self-supervised local learning, network and training implementation |
| [05_surface](05_surface/representation.md) | SDFs, differentiable rendering, extraction, textures |
| [06_data](06_data/datasets.md) | Data collection, preprocessing, synthetic evaluation |
| [07_validation](07_validation/metrics.md) | Geometric metrics, tests, controlled experiments |
| [08_engineering](08_engineering/repository.md) | APIs, storage, reliability, implementation contracts |
| [09_roadmap](09_roadmap/milestones.md) | Gates, experiments and execution backlog |
| [10_references](10_references/sources.md) | Annotated sources and terminology |

Start with the [requirements and release scope](00_overview/requirements.md#product-and-release-scope) and the [system architecture](00_overview/architecture.md). Platform bring-up is verified, so begin with the current [first-release workstreams](09_roadmap/milestones.md#first-release-object-reconstruction-workstreams) rather than the bring-up checklist, and keep [first implementation tasks](09_roadmap/first_tasks.md) and [experiments](07_validation/experiments.md) as the historical and experimental record. Do not begin by training a large neural network.

## Evidence conventions

- **Verified documentation**: a claim supported by a linked primary source, as reviewed for this report. Not equivalent to running code locally.
- **Proposal**: architecture, numeric setting or design choice to test. No claimed measured performance.
- **Gate**: test that must pass before integrating a dependency or replacing a baseline.
- **Strict RGB training**: real RGB images and geometry derived locally from RGB; no supplied depth/mesh targets or imported trained teacher. Procedural labels are allowed only for separate tests. Optional synthetic-supervision experiments are explicitly a separate track.

External URLs are documentation and research leads, not vendored packages. Pin source revisions and review licenses before using any code or dataset. Version examples and extension availability are not verified on the user's actual Windows PC. The code in this repository is the engine: claims marked verified point at committed evidence under `benchmarks/` and at the sections named beside them, and nothing else should be read as a measured result.

For device-specific optimization acceptance criteria, read [A770 specialization checklist](02_platform/arc_specialization_checklist.md). To give this project to an AI coding agent, use the [agent handoff](09_roadmap/agent_handoff.md), the [first-release workstreams](09_roadmap/milestones.md#first-release-object-reconstruction-workstreams) and [first implementation tasks](09_roadmap/first_tasks.md).

## Data acquisition and first-pass environment (revision 0.2)

The [public dataset catalog](06_data/public_dataset_catalog.md) expands the original source list with diverse real photographs and independent geometry benchmarks. The [storage and cache note](06_data/storage_and_cache.md) records the owner's mounted ~5 TB Hetzner Storage Box, wired 1 Gbps connection and preference for a small local cache. Remote storage is permitted, but all computation remains local. The initial groundwork pass should establish data contracts and test the actual storage/cache path with a small sample before bulk acquisition. See the updated [agent handoff](09_roadmap/agent_handoff.md).
