# Dataset strategy: RGB-only training, independent geometry evaluation

Do not start by downloading terabytes. First build a small diverse corpus, verify access/license, local parsing, calibration quality and training throughput. A dataset with ground-truth geometry can still supply RGB-only training **if labels are physically excluded**; reserve distinct scenes and labels for validation/test. Dataset terms may restrict commercial usage, derivative weights or redistribution. Review exact terms, not just code license.

**The first release is object-first.** It reconstructs small static objects, so object-centric sources lead: CO3D, uCO3D, OmniObject3D, DTU-style controlled scans and the owner's own object captures are enough to train and evaluate it, with a frozen object cohort chosen from real captures. Broad scene datasets stay in this catalog because the product is intended to generalize later; they are not a first-release prerequisite and are not a reason to bulk-download. The [cohort plan](../09_roadmap/w5_object_benchmark_spec.md) defines how captures are selected, and the [object comparison](../07_validation/metrics.md#object-release-comparison-against-the-local-reference) fixes how they are scored.

| Source | Useful content | Proposed use / caution |
|---|---|---|
| [CO3D](https://ai.meta.com/datasets/CO3D-dataset/), [code](https://github.com/facebookresearch/co3d) | object-centric multi-view sequences | RGB object training; ignore supplied depth/point clouds in strict track; split instance/category |
| [uCO3D](https://github.com/facebookresearch/uco3d), [project](https://uco3d.github.io/) | diverse full-360 object videos and metadata | sample RGB video frames, parse SQLite; local poses; check dataset access/terms; H5/video not individual frame files |
| [DL3DV-10K](https://github.com/DL3DV-10K/Dataset) | varied real scenes and videos | subset for scene training, decode locally; [terms](https://github.com/DL3DV-10K/Dataset/blob/main/License.md) include noncommercial CC BY-NC 4.0 |
| [MegaDepth](https://www.cs.cornell.edu/projects/megadepth/) | Internet landmark photo collections with SfM/MVS metadata | wide-baseline scene training; site-level split, check individual image rights/availability; ignore supplied depths in strict track |
| [BlendedMVS](https://github.com/YoYo000/BlendedMVS) | multi-view scenes with derived/synthetic depth | RGB-only subset or optional separate labeled track; verify image generation and split overlap |
| [ETH3D](https://eth3d.ethz.ch/datasets) | high-res multi-view and other benchmarks, scans/depth on train data | locked geometry validation/test; use official masks/protocol and terms |
| [Tanks and Temples](https://tanksandtemples.org/download/) | indoor/outdoor scene sequences and official evaluation | geometry benchmark, official evaluation; do not train on held-out benchmark scenes |
| [DTU MVS dataset](https://roboimagedata.compute.dtu.dk/?page_id=36) | controlled multi-view object scans | metric depth/point accuracy validation; use official split and masks; verify access |
| [ScanNet](https://www.scan-net.org/ScanNet/) | indoor RGB-D sequences and reconstructed surfaces | RGB-only training on permitted scenes or independent indoor geometry checks; terms separate from code |
| [MapAnything data processing](https://github.com/facebookresearch/map-anything/blob/main/data_processing/README.md) | dataset harmonization guides and metadata | study adapters and filtering; don't import learned predictions or their checkpoints |
| [VGGT Omega data guides](https://github.com/facebookresearch/vggt-omega) | 2026 collection/conversion/cleaning workflow | study dataset practices, not weights; verify licensing |

## Data phases (proposed)

- 10–30 self-captured/analytic scenes for ingest, calibration, classical depth and mesh tests. Include known measurements but keep them outside strict training.
- 50–200 diverse real scenes for first global training pilot (object and scenes, 15–100 useful images each). Manually inspect camera graph, depth confidence and duplicate rate. No blind bulk pseudo-labeling.
- 500–2,000 scenes if pilot shows held-out improvement. Balance domain and quality; use scene-balanced sampling, not all adjacent frames. Expand based on measured failure modes (thin structures, low texture, viewpoint, illumination).
- Further scale only after disk/GPU-hour budget and data diversity justify. Prefer active sampling over storing every frame. Reserve locked benchmark scene IDs at start.

## Split and leakage prevention

Assign by physical scene/object/site/capture session; disallow near-duplicates across splits using exact hashes, perceptual hashes and metadata. For landmarks cluster same physical site; for objects hold out both instances and selected categories; track dataset overlap with benchmark sources. Frame-level random split alone is not generalization. For each training scene, split input and target views when needed for self-supervised loss; this is not final test. Internal development validation labels may be used for model selection if separate from final test, documented explicitly; no gradients from labels in strict track. Test set is read-only and not used for repeated hyperparameter tuning.

## License manifest

For each dataset store source URL, version/date, terms snapshot hash, license and restrictions, permitted use, attribution, downloader agreement, data hashes, split IDs, provenance, supplied label policy. Do not redistribute raw datasets or third-party code in documentation ZIP. If access requires external script, use approved data acquisition as separate step or implement native adapter; strict production runtime C++ only. No claims of license compatibility until reviewed for chosen project distribution.

## Expanded acquisition catalog and storage context (revision 0.2)

Use [public dataset catalog](public_dataset_catalog.md) for all named training, photogrammetry and benchmark sources, including MVImgNet 2.0, ScanNet++ v2, OmniObject3D, WildRGB-D, heritage/macro/material/aerial datasets and Martine. [Storage and cache](storage_and_cache.md) documents the available mounted ~5 TB Hetzner Storage Box, 1 Gbps wired connection and local-cache preference. These enable a larger corpus but do not justify downloading entire datasets before measuring their value. The catalog supplements the original strategy above; source-specific restrictions and strict RGB policy still apply.
