# Annotated source index

Research reviewed 27 November 2026. Primary documentation, paper pages and official repositories are preferred. URLs are deliberately included in subsystem pages so a coding agent can follow the relevant source directly. This index distinguishes checked documentary evidence from general research leads. Not every linked paper, branch, dependency or license has been exhaustively audited; pin revisions and check relevant sections during implementation. No benchmark was executed on the target PC.

## Platform and native libraries (documentary evidence)

| Source | Relevance |
|---|---|
| [Intel Arc A770 16GB product specifications](https://www.intel.com/content/www/us/en/products/sku/229151/intel-arc-a770-graphics-16gb/specifications.html), [Arc series spec table](https://www.intel.com/content/www/us/en/ark/products/series/227957/intel-arc-a-series-graphics.html) | exact card class, 32 Xe cores, 512 XMX, RT units, bandwidth |
| [Intel oneAPI toolkit 2026 requirements/release notes](https://www.intel.com/content/www/us/en/developer/articles/release-notes/oneapi-toolkit/2026.html), [DPC++ 2026 notes](https://www.intel.com/content/www/us/en/developer/articles/release-notes/oneapi-dpcpp/2026.html) | Windows support, version-specific compatibility; pin and verify |
| [DPC++ compiler setup](https://intel.github.io/llvm/GetStartedGuide.html) | compiler/runtime/backend setup |
| [SYCL 2020 specification](https://registry.khronos.org/SYCL/) | language, memory model, queues/events, USM |
| [Intel Xe architecture guide](https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-2/intel-xe-gpu-architecture.html) | architecture comparison, SLM, device characteristics |
| [GPU occupancy guide](https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-2/thread-mapping-and-gpu-occupancy.html), [USM guide](https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2024-1/memory.html) | mapping, occupancy, device memory |
| [SYCL experimental matrix extension](https://github.com/intel/llvm/blob/sycl/sycl/doc/extensions/experimental/sycl_ext_matrix/sycl_ext_oneapi_matrix.asciidoc) | joint_matrix API and supported-combinations discovery |
| [ESIMD extension reference](https://www.intel.com/content/www/us/en/docs/dpcpp-cpp-compiler/developer-guide-reference/2025-2/explicit-simd-sycl-extension.html) | explicit SIMD and Windows backend support |
| [Intel GPU compute samples](https://github.com/intel/compute-samples), [Level Zero](https://github.com/oneapi-src/level-zero) | native low-level APIs and examples |
| [Intel PTI GPU](https://github.com/intel/pti-gpu), [unitrace README](https://github.com/intel/pti-gpu/blob/master/tools/unitrace/README.md), [Intel optimization workflow](https://www.intel.com/content/www/us/en/developer/tools/oneapi/training/gpu-optimization-workflow.html) | profiling, tool availability must be checked on A770 Windows |
| [Microsoft DXGI memory budget](https://learn.microsoft.com/en-us/windows/desktop/api/dxgi1_4/nf-dxgi1_4-idxgiadapter3-queryvideomemoryinfo), [budget struct](https://learn.microsoft.com/en-us/windows/win32/api/dxgi1_4/ns-dxgi1_4-dxgi_query_video_memory_info), [TDR](https://learn.microsoft.com/en-us/windows-hardware/drivers/display/timeout-detection-and-recovery) | real allocation budget and reset behavior |
| [oneDNN](https://github.com/uxlfoundation/oneDNN), [docs](https://uxlfoundation.github.io/oneDNN/) | C++ primitives, Intel GPU acceleration, backward primitive availability is shape-specific |
| [oneMath](https://github.com/uxlfoundation/oneMath) | interfaces and oneMKL backend, not blanket support for every solver |
| [tiny-dpcpp-nn](https://github.com/intel/tiny-dpcpp-nn), [native build](https://intel.github.io/tiny-dpcpp-nn/manual/build.html), [encodings](https://intel.github.io/tiny-dpcpp-nn/manual/encodings.html) | Arc fused MLPs/hash encodings; Windows native build and gradients need gate |
| [Embree](https://github.com/RenderKit/embree), [GPU API](https://github.com/RenderKit/embree/blob/master/doc/src/api.md), [platform overview](https://github.com/RenderKit/embree/blob/master/doc/src/overview.md) | SYCL ray tracing and Windows Intel GPU support; local Arc test required |
| [oneVPL](https://github.com/media-library/oneVPL) | optional hardware video decode |

## Photogrammetry and learning (official projects/papers)

| Source | Study |
|---|---|
| [COLMAP install](https://colmap.github.io/install.html), [FAQ](https://colmap.github.io/faq.html), [CLI](https://colmap.github.io/cli.html), [tutorial](https://colmap.github.io/tutorial.html) | sparse reference, CPU modes, CUDA/HIP dense limitations, import/export |
| [Ceres Solver](http://ceres-solver.org/) | sparse BA and nonlinear least squares |
| [OpenMVG](https://github.com/openMVG/openMVG), [OpenMVS](https://github.com/cdcseacave/openMVS), [OpenMVS modules](https://github.com/cdcseacave/openMVS/blob/develop/docs/wiki/Modules.md) | classical pipeline, mesh refinement, scalable partitioning and texturing |
| [Khot et al. 2019, Unsupervised MVS](https://tejaskhot.github.io/unsup_mvs/), [code](https://github.com/tejaskhot/unsup_mvs) | robust photometric supervision from calibrated RGB |
| [JDACS](https://ojs.aaai.org/index.php/AAAI/article/view/16411), [U-MVSNet](https://openaccess.thecvf.com/content/ICCV2021/html/Xu_Digging_Into_Uncertainty_in_Self-Supervised_Multi-View_Stereo_ICCV_2021_paper.html) | augmentation, cross-view uncertainty and geometric constraints |
| [Geometric-prior self-supervised MVS (2023)](https://doi.org/10.3390/rs15082109) | classical depth pseudo-labels and consistency |
| [PatchmatchNet](https://github.com/FangjinhuaWang/PatchmatchNet), [IterMVS](https://openaccess.thecvf.com/content/CVPR2022/html/Wang_IterMVS_Iterative_Probability_Estimation_for_Efficient_Multi-View_Stereo_CVPR_2022_paper.html), [DiffMVS](https://github.com/cvg/diffmvs) | compact hypothesis/recurrent and diffusion-inspired stereo |
| [MVSAnywhere (2025)](https://openaccess.thecvf.com/content/CVPR2025/papers/Izquierdo_MVSAnywhere_Zero-Shot_Multi-View_Stereo_CVPR_2025_paper.pdf) | generalization reference |
| [DUSt3R](https://github.com/naver/dust3r), [MASt3R](https://github.com/naver/mast3r) | learned point maps and matching |
| [VGGT](https://github.com/facebookresearch/vggt), [VGGT Omega](https://github.com/facebookresearch/vggt-omega) | 2025/2026 unified geometry and data preparation ideas |
| [MapAnything](https://github.com/facebookresearch/map-anything), [training guide](https://github.com/facebookresearch/map-anything/blob/main/train.md), [data preparation](https://github.com/facebookresearch/map-anything/blob/main/data_processing/README.md) | multi-view training and scaling reference, not a single-GPU reproduction |

## Neural surfaces and explicit mesh (official sources and leads)

| Source | Study |
|---|---|
| [NeRF](https://www.matthewtancik.com/nerf) | inverse volume rendering |
| [Instant-NGP](https://github.com/NVlabs/instant-ngp) | multiresolution hash encoding and small fused MLP |
| [NeuS](https://github.com/Totoro97/NeuS) | SDF surface rendering and loss formulation |
| [Neuralangelo](https://research.nvidia.com/labs/cosmos-lab/neuralangelo/), [code/FAQ](https://github.com/nvlabs/neuralangelo) | numerical gradients, progressive hash grids, reference memory requirement |
| [2D Gaussian Splatting](https://github.com/hbb1/2d-gaussian-splatting) | optional alternative surface rendering and TSDF extraction |
| [Curless-Levoy fusion](https://graphics.stanford.edu/papers/volrange/), [Voxel Hashing](https://www.graphics.stanford.edu/~niessner/niessner2013hashing.html) | TSDF and sparse volumetric integration |
| [Poisson reconstruction](https://hhoppe.com/proj/poissonrecon/) | alternative surface baseline |
| [Marching Cubes](https://doi.org/10.1145/37401.37422), [Dual Contouring](https://doi.org/10.1145/566570.566586), [Transvoxel](https://transvoxel.org/) | extraction and level transitions |
| [mvs-texturing](https://github.com/nmoehrle/mvs-texturing), [xatlas](https://github.com/jpcy/xatlas), [meshoptimizer](https://github.com/zeux/meshoptimizer) | texture selection, UV, mesh simplification |
| [glTF spec](https://github.com/KhronosGroup/glTF), [validator](https://github.com/KhronosGroup/glTF-Validator) | mesh interchange and conformance |

## Datasets and benchmark sources

[DTU MVS 2014](https://roboimagedata.compute.dtu.dk/?page_id=36), [ETH3D](https://eth3d.ethz.ch/datasets), [Tanks and Temples](https://tanksandtemples.org/download/), [CO3D](https://ai.meta.com/datasets/CO3D-dataset/), [uCO3D](https://github.com/facebookresearch/uco3d), [DL3DV-10K](https://github.com/DL3DV-10K/Dataset) and [license](https://github.com/DL3DV-10K/Dataset/blob/main/License.md), [MegaDepth](https://www.cs.cornell.edu/projects/megadepth/), [BlendedMVS](https://github.com/YoYo000/BlendedMVS), [ScanNet](https://www.scan-net.org/ScanNet/). See [dataset plan](../06_data/datasets.md) for role, split and license caveats.

## Known uncertainties requiring local verification

- Exact current device/driver/compiler versions and exposed extension combinations; no execution on the user's actual system.
- Native Windows tiny-dpcpp-nn integration, especially input derivatives and mixed derivatives; its build docs are Linux-oriented and target option names vary by path.
- Exact oneDNN backward primitives, matrix tile choices, profiling counters, graph capture and RT acceleration on A770; verify not merely runtime availability.
- Dataset availability, terms, external assets, exact benchmark alignment and redistribution rights; no bulk dataset downloads or license audit in this report.
- Proposed adaptive residual architecture, hyperparameters, memory schedules and quality targets are original design hypotheses; no measured superiority, runtime or guaranteed achievable accuracy.

## Expanded dataset and storage resources (revision 0.2)

The [public dataset catalog](../06_data/public_dataset_catalog.md) contains the expanded primary-source links, roles, data-format and licensing cautions for all candidate corpora and benchmarks. For the existing mounted storage, consult [Hetzner Storage Box docs](https://docs.hetzner.com/storage/storage-box/), [protocol overview](https://docs.hetzner.com/storage/storage-box/access/access-overview/) and [SMB/CIFS](https://docs.hetzner.com/storage/storage-box/access/access-smb-cifs/).
