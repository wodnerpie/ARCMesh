# Locally trained correspondence and retrieval network

Goal: improve registration and robust matching beyond classical SIFT without importing a pretrained model. Start with a descriptor network rather than pose regression. Geometry remains the source of truth. Inspiration: dense/local matching in [MASt3R](https://github.com/naver/mast3r) and [DUSt3R](https://github.com/naver/dust3r); their released weights are prohibited. The design below is proposed.

## Model v0

Use a small fully convolutional encoder: stem 3×3 stride 2, stages with channel widths e.g. 32/64/96, two residual blocks each, multi-scale features at 1/2,1/4,1/8; optional lightweight decoder. Descriptor head outputs 64 or 96 L2-normalized channels, detection/reliability head outputs local logits. Group/layer normalization rather than fragile small-batch batch norm; use supported oneDNN primitives or custom fused kernels. Start with classical keypoints and learned descriptors at positions; only later train detector. Use 1M–3M parameter target as a design hypothesis, actual count calculated from graph. Pad channels for XMX; test compute/memory vs smaller models. Native C++ training, all random initialization.

## Positive and negative mining

Local SfM tracks with ≥3 diverse verified views and low reprojection error give correspondences. Project 3D tracks or use verified observed keypoints; ensure augmentation coordinates update positions. Positives: same track across views, known geometric image warp (affine/photometric transforms from same image), consistent multi-scale patches. Negatives: different tracks far enough apart in projected geometry, same-image distinct physical points, hard near-descriptor alternatives. Do not mark unobserved tracks as negatives solely because correspondence is unknown. Repetitive structures cause ambiguous labels; filter using geometry and allow multiple hypotheses.

InfoNCE example for normalized descriptors `a,b` with temperature τ:

`L_i = -log exp(a_i·b_pos/τ) / Σ_j exp(a_i·b_j/τ)`

Use stable logsumexp, mask ambiguous pairs, optionally symmetric loss. Hard negatives from local batch or bounded memory queue; stale features should be refreshed. Add cycle consistency for A→B→C, inlier classification, descriptor augmentation invariance. Detector training with repeatability/covisibility target and spatial diversity, penalize trivial all-ones score. Calibration for match confidence on held-out track residuals. Use photometric augmentations without invalid geometry; if crop/rotate, propagate transforms to K/points.

## Native matching path

At inference, normalize descriptor blocks, XMX FP16/BF16 GEMM with FP32 accumulation, streamed top-k and mutual nearest. For high-resolution dense maps, use coarse retrieval then epipolar band/local search; avoid all-pixel cross-product. Optional sparse cross-attention on candidate matches: shared 2–4 blocks, local geometric relative embeddings, top-k candidate graph, Q/K/V projections on XMX, stable per-row softmax and masked edges. Do not let network assign pose unanchored by RANSAC. Train after descriptor baseline passes.

Retrieval: pool descriptor maps with locally trained aggregation or classical vocabulary; test recall@K on physical overlapping views, graph connectivity, false positives and query cost. Use scene graph expansion when descriptors fail under view change. Learned matching should be optional when no checkpoint exists.

## Evaluation and failure cases

Measure verified inliers, spatial coverage, track length, pose error on synthetic/benchmark data, registration percentage and total time/memory. Descriptor recall alone is insufficient. Train/test split by site and object instance; prevent using the same SfM graph in validation and training. Ablate feature widths, detector vs classical, contrastive negatives, local attention, geometric prior, XMX vs FP32. Look at textureless, specular, repeated patterns, extreme viewpoint and exposure. Use fallback SIFT if learned branch is worse on specific images; fusion of candidate sets must still be geometrically verified. Train only if incremental quality per local GPU-hour justifies the work.

## T031 reference and pilot data

The CPU oracle in `src/nn/descriptor.{h,cpp}` uses two 3×3 convolution/tanh layers (3→8→16), spatial mean pooling, and row L2 normalization with epsilon inside the square root. All operations and gradients use T030. From seed alone it initializes weights from scratch and exposes the four parameters to the optimizer. For the symmetric InfoNCE loss, row `i` in each view must represent the same track, with no repeated track across rows. The CPU tests verify the closed-form loss in both directions and gradient flow through both convolutions. The selected central differences at step `5e-3` gave worst relative error `1.65e-4` in Debug and `7.45e-5` in RelWithDebInfo.

The first data pilot uses the two different birdhouses below from [uCO3D](https://github.com/facebookresearch/uco3d) (Liu et al., CVPR 2025, CC BY 4.0). Only the `rgb_video.mp4` members were fetched from the [pinned archive](https://huggingface.co/datasets/facebook/uco3d/tree/56f6662a6aada86f8da7a6087330ba46e7e48dd3), `part_rgb_videos_0001.zip`. No provided pose, segmentation, point cloud or depth was used.

| Split | Archive directory under `animal-related_objects/birdhouse/` | RGB clip SHA-256 | Registered frames | Tracks with ≥3 different views and stored mean error ≤1 px | Native observation error mean |
|---|---|---|---:|---:|---:|
| Train | `13-97857-51526` | `fe61e9a0609a5675210aeb8d2daef43f612b315bd579987b1b4f5022bbcb2ec9` | 72/72 | 3,073 | 0.840 px |
| Dev | `19-55404-77391` | `41ebb3be4534762f76c7a863cadafd38282befebb450fa59be16429683f77548` | 49/72 | 1,794 | 0.812 px |

Decode 72 evenly spaced frames per clip using native FFmpeg with `fps=72/<clip duration>,scale=-2:1200`. From each set separately, run COLMAP 4.2.1 Windows no-CUDA: CPU SIFT (`SIMPLE_RADIAL`, one camera, `SiftExtraction.max_num_features=4096`), CPU sequential SIFT matching (overlap 8, quadratic overlap and loop detection off), CPU mapper (one model, minimum size 3), and a text model export. ARC Mesh's native importer verified the image dimensions and all reprojections. Count distinct images per track; some tracks contain multiple observations of one image. The earlier 24-frame attempt was too sparse to provide a training graph.

### Reproduce the bounded A770 pilot

`DescriptorCorpus` checks each observation against the native camera model, keeps one observation per view, and extracts 9×9 linear-RGB patches in the integer pixel-center convention. It rejects windows crossing the image border. Each of the 16 pairs in a batch comes from a different track observed in the same two frames, with non-overlapping patches to avoid using duplicate local evidence as negatives. The two corpora have 421 and 187 frame pairs respectively that support a full batch.

From the configured native Windows build shell:

```bat
cmake --build --preset windows-relwithdebinfo --target arcmesh_descriptor_pilot
build\windows-relwithdebinfo\arcmesh_descriptor_pilot.exe TRAIN_TEXT TRAIN_IMAGES DEV_TEXT DEV_IMAGES NEW_RUN_DIR 1000 100
python -I -B tools\evaluate_descriptor_pilot.py NEW_RUN_DIR\dev-descriptors.csv DEV_SIFT_DATABASE DEV_IMAGES COLMAP_EXE NEW_EVAL_DIR
```

`TRAIN_TEXT` and `DEV_TEXT` contain the COLMAP text exports; `DEV_SIFT_DATABASE` is the original, independently generated SIFT database for the development clip. Supply a fresh directory for each run. The pilot's FP32 convolutions, spatial pooling and parameter gradients run on the A770, while the small InfoNCE loss and AdamW update use T030 on the CPU. Its step and time limits cover the optimization loop; preprocessing and fixed evaluation run before and after it. The learned weights are written as a snapshot on success; optimizer resume is not implemented for this short pilot.

The offline evaluator uses Python's standard library to match learned and SIFT descriptors at the same development keypoints and to pass their mutual matches to the pinned CPU-only COLMAP verifier and mapper. It works on fresh database copies, clearing the input matches before replacing them. Both methods use the same candidate galleries and mapper flags. Because the gallery keypoints and frame pairs came from an existing SIFT-derived graph, this is a restricted comparison rather than an end-to-end test on unregistered images.

### Result: training verified; SIFT stays in use

Both Windows presets passed forward and parameter-gradient comparisons on the A770 (worst errors `7.2e-7` and `2.29e-5` absolute). The 1,000-step run took **15.51 s** in the training loop and tracked a **544,000-byte** peak device allocation. Repeating the training with the same seed produced byte-identical weights. Sampled across the wider pilot's worker lifetime, taskbar and graphics probes recorded worst successful round trips of 2.40 ms and 16.67 ms with no timeouts.

| Descriptor | Rank-1 (12,288 queries) | Verified inliers | Registered (48 candidate views) |
|---|---:|---:|---:|
| Untrained | 65.92% | 2,143 | 2 |
| Trained, 1,000 steps | 84.76% | 2,994 | 2 |
| CPU SIFT | 96.13% | 3,525 | 40 |

Training improved retrieval but did not improve registration. The 16-D pooled model stays a small validated training experiment. **Retain SIFT and do not scale this matcher** on the current evidence; T032 can use classical geometry and independent stereo validation. G4 integrated XMX and G5 quality are still open. See [machine-readable evidence](../../benchmarks/learning/t031-descriptor-pilot-a770.json).
