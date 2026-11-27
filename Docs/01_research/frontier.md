# Frontier context and strategy

## Feed-forward multi-view reconstruction

[DUSt3R](https://github.com/naver/dust3r) predicts 3D point maps from images and aligns them; [MASt3R](https://github.com/naver/mast3r) adds dense matching; [VGGT](https://github.com/facebookresearch/vggt) jointly predicts cameras, depth, point maps and tracks. [MapAnything](https://github.com/facebookresearch/map-anything) uses a flexible multi-view geometry formulation and releases [training instructions](https://github.com/facebookresearch/map-anything/blob/main/train.md). [VGGT Omega](https://github.com/facebookresearch/vggt-omega), a 2026 extension, provides newer data preparation guides and geometry research to study. These are comparison references, not engines that can be trained at their published scales on this machine. DUSt3R lists multiple data sources, including unreleased training data; MapAnything has multi-GPU recipes and extensive metadata/data processing. Do not claim exact reproduction on one card.

### Borrow aggressively

- Joint reasoning over camera hypotheses, pairwise correspondences and confidence; use a sparse covisibility graph and explicit epipolar constraints to avoid global attention over all pixels/views.
- Predict multiple geometry hypotheses where needed; derive relative coordinates in local reference frames and perform robust global alignment.
- Use recurrence, parameter sharing and local context instead of a huge transformer. Train a small network across scenes, not a separate giant representation per camera.
- Iterative test-time optimization: solve correspondences and geometry, re-evaluate pair reliability, refine poses and recover details. Unlike a feed-forward-only system, it can spend more local time on difficult regions.
- Curriculum, data cleaning, camera diversity, confidence calibration and failure diagnostics are as important as architecture. The published training data preparation guides are useful even when their checkpoints are prohibited.

### Do not copy blindly

Global quadratic attention, giant feature pyramids, training a ViT from scratch at internet scale, monolithic scene volumes, semantic pretrained teachers or high-dimensional per-pixel point maps for every view simultaneously. These may be useful on a large cluster but are a poor initial allocation of local GPU hours.

## Comparison protocol

| Family | What to compare | Strict local treatment |
|---|---|---|
| COLMAP/OpenMVS | camera registration, depth/mesh quality | CPU reference, no pretrained weights; verify actual native builds |
| PatchMatch / MVSNet family | depth completeness, edge accuracy, memory | Reimplement small components and compare to published benchmark numbers cautiously |
| Neuralangelo / NeuS | surface accuracy and normals | Implement equivalent mathematical baseline in C++/SYCL; reference CUDA runs not claimed |
| 2DGS | surface/appearance trade-off | Optional native comparison |
| VGGT, Omega, MASt3R, MapAnything | sparse-view registration and global coherence | Study papers; published metrics only unless separately permitted comparison using existing weights (not part of target engine) |
| Commercial photogrammetry | usable mesh, textures, robustness | Only if licenses/hardware allow local comparative tests; no invented performance numbers |

Public metrics can differ in alignment, point sampling, masks and resolution. A claim of superiority requires matched data, metrics, and protocols, preferably direct runs or official submissions. Do not interpret a 2026 paper date as proof of best current performance across every domain.

## Research objective

The most plausible local win is dense or moderately sparse images where physics gives enough observations, but competing general models may not preserve fine detail. Optimize native-resolution geometry with long test-time compute, adaptive memory, reliable pose refinement, and confidence-aware mesh generation. Sparse single-view shape priors are the hardest gap: an arbitrarily good image renderer cannot discover invisible surfaces. Record this as a fundamental limit rather than a failure of implementation effort.
