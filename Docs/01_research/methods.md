# Research map: what to borrow, what to replace

## Classical foundations

- [COLMAP](https://colmap.github.io/) and [Schönberger & Frahm, Structure-from-Motion Revisited (CVPR 2016)](https://demuc.de/papers/schoenberger2016sfm.pdf): incremental registration, verified matches, triangulation, BA. Use CPU COLMAP as independent baseline/initial pose provider, not as the final dense engine. Current [install docs](https://colmap.github.io/install.html) describe CUDA/HIP acceleration, neither is a native SYCL path for this target.
- [OpenMVG](https://github.com/openMVG/openMVG) and [OpenMVS](https://github.com/cdcseacave/openMVS): classical graph, depth fusion, surface reconstruction, refinement and texturing. OpenMVS documents scene partitioning for memory scaling. Compare CPU/native paths only after dependency/license checks.
- [Ceres Solver](http://ceres-solver.org/): robust nonlinear least squares, manifold parameterizations, sparse Schur solvers. Sparse BA on CPU is the reference; GPU residual/Jacobian evaluation and matrix-free PCG are optional future work.
- PatchMatch MVS / ACMH / ACMM: propagate candidate depth/normal hypotheses, multi-scale search and view selection; excellent native GPU targets. [Geometric-prior self-supervised MVS review](https://doi.org/10.3390/rs15082109) describes these as pseudo-label sources. Reproduce geometry, not necessarily their memory layout.

## Learnable stereo

- [Unsupervised MVS (Khot et al. 2019)](https://tejaskhot.github.io/unsup_mvs/): view warping and robust photometric consistency without 3D labels. Critical foundation for the strict RGB track.
- [JDACS](https://ojs.aaai.org/index.php/AAAI/article/view/16411): co-segmentation/data augmentation and photometric limitations. Do not import pretrained segmentation weights; locally learn invariance and test simple masks first.
- [U-MVSNet](https://openaccess.thecvf.com/content/ICCV2021/html/Xu_Digging_Into_Uncertainty_in_Self-Supervised_Multi-View_Stereo_ICCV_2021_paper.html): uncertainty-guided training; study the failure modes of ambiguous supervision. Confidence cannot be an unconstrained loss switch.
- [PatchmatchNet](https://github.com/FangjinhuaWang/PatchmatchNet): learned hypothesis generation/propagation/aggregation, good memory-aware starting point. [IterMVS](https://openaccess.thecvf.com/content/CVPR2022/html/Wang_IterMVS_Iterative_Probability_Estimation_for_Efficient_Multi-View_Stereo_CVPR_2022_paper.html): iterative distribution refinement. [DiffMVS/CasDiffMVS](https://github.com/cvg/diffmvs): newer efficient diffusion-based stereo; test as a small conditional iterative refinement module, not a generative completion engine.
- [MVSAnywhere](https://openaccess.thecvf.com/content/CVPR2025/papers/Izquierdo_MVSAnywhere_Zero-Shot_Multi-View_Stereo_CVPR_2025_paper.pdf): domain generalization and comparison targets. Inspect data and supervision before borrowing any method; weights are forbidden in the strict track.

## Neural surfaces and rendering

- [NeRF](https://www.matthewtancik.com/nerf): inverse rendering from images; unconstrained density and view-dependent color can explain wrong geometry. Use as math background, not final representation.
- [Instant-NGP](https://github.com/NVlabs/instant-ngp): multi-resolution hash encodings and fused small MLPs. [tiny-dpcpp-nn](https://github.com/intel/tiny-dpcpp-nn) transfers much of that implementation idea to Intel GPUs. Treat it as a kernel library candidate, not an entire engine.
- [NeuS](https://github.com/Totoro97/NeuS): SDF-based volume rendering, surface-focused objective. Implement correct opacity model and derivative tests before optimization.
- [Neuralangelo](https://research.nvidia.com/labs/cosmos-lab/neuralangelo/), [code](https://github.com/nvlabs/neuralangelo): numerical spatial gradients, progressive hash levels and surface regularization. Default config documents at least 24 GB GPU memory, so the reference configuration is not the target. Rewrite batching, sampling, storage and gradient paths.
- [2D Gaussian Splatting](https://github.com/hbb1/2d-gaussian-splatting): oriented planar primitives, depth/normal regularization, mesh from rendered depths via TSDF. Useful ablation for fast initialization; not assumed better geometry than SDF.
- [Poisson Surface Reconstruction](https://hhoppe.com/proj/poissonrecon/): useful baseline for oriented samples; may invent surfaces in low-support areas. [Curless & Levoy volumetric fusion](https://graphics.stanford.edu/papers/volrange/): foundational TSDF fusion; [Marching Cubes](https://doi.org/10.1145/37401.37422): extraction baseline.

## Selection principle

A method may perform well because of pretrained priors, supervision, much larger hardware or evaluation alignment. Isolate transferable algorithmic ideas from resources the local engine cannot use. The primary research question is not whether a model can produce a plausible object, but whether it recovers observed geometry more accurately for the same locally available compute.

See [frontier systems](frontier.md), [sources](../10_references/sources.md) and [experiment protocol](../07_validation/experiments.md).
