# Proposed system architecture

The core is an iterative inverse problem, with reusable learned components. One local model supplies efficient matching/depth hypotheses across scenes. Every new scene also has its own optimization state; this is where extensive compute can compensate for limited model capacity. Scene optimization is not the same as training a transferable model.

```mermaid
flowchart TD
  A[RGB images and optional metadata] --> B[Decode, radiometry, masks, quality]
  B --> C[Retrieval and correspondence graph]
  C --> D[Robust SfM and bundle adjustment]
  D --> E[Calibrated stereo: classical and learned]
  E --> F[Confidence and visibility fusion]
  F --> G[Sparse adaptive TSDF / neural SDF]
  G --> H[Inverse rendering and pose refinement]
  H --> I[Adaptive extraction and mesh optimization]
  I --> J[Visibility-aware texture atlas]
  J --> K[GLB, geometry, confidence, report]
  E --> L[Local self-supervised training]
  L --> C
  L --> E
  H -. accepted corrections .-> D
```

The feedback arrow is **not** unrestricted online learning. Shared weights are frozen within a reconstruction; training writes a new version that must pass held-out tests. Per-scene field/pose refinement can update scene state using only allowed input images.

## Stages and interfaces

| Stage | Primary representation | Compute owner | Persistent products |
|---|---|---|---|
| ingest | image tiles and metadata | CPU decode or verified hardware video decode; GPU pyramids | image manifest, calibrated pyramid |
| feature/match | descriptors, keypoints, edges | GPU XVE/ESIMD; XMX for learned matmuls | indexed matches, graph |
| SfM | cameras, 3D tracks | CPU FP64 sparse solver, GPU candidate scoring | poses, tracks, covariance/quality |
| stereo | inverse depth, normal, confidence | GPU SIMT/ESIMD for search; XMX for learned features | chunked depth distributions and depth maps |
| fusion | sparse bricks, observations | GPU sorted reductions, CPU scheduler | sparse TSDF, support/free-space stats |
| neural refinement | base field + trainable residual + appearance | XMX MLP, hash grids on XVE/ESIMD, fused rendering | field state, optimizer, ray coverage |
| mesh | vertices/faces, normals | GPU extraction/refinement; CPU topology checks | raw and refined meshes |
| texture | UV charts, view labels, texels | CPU unwrap/graph optimization, GPU ray/visibility & baking | texture atlas, GLB |

## Ambitious redesigns that actually fit the target

1. **Evidence-first matching graph.** Native multi-scale feature extractor with descriptor GEMM, geometry-aware sparse attention and graph-wide cycle checks. Train small descriptor heads using RGB-derived tracks; avoid global quadratic attention over all images.
2. **Arc-specialized stereo.** Coarse-to-fine inverse depth with block-sparse/local hypotheses, streamed cost aggregation, uncertainty-controlled adaptive search and iterative recurrent refinement. Fuse warp, sample, cost and reduction; materialize only necessary state. Use exact classical fallback for missed modes and high-confidence seeds.
3. **Hybrid surface field.** Sparse adaptive bricks retain measured TSDF/free-space and uncertainty. Local residual SDF learned via hash features or compact dense brick embeddings; small shared MLP, regional refinement. Use bounded support and overlap to avoid drift; preserve seams and allow streaming. Compare to simpler TSDF and dense hash SDF before enabling.
4. **Compute allocation.** Prioritize high expected information gain, geometric disagreement, thin structures, unregistered cameras and poorly observed surfaces; retain random exploration so high confidence cannot hide mistakes. Multi-pass work queues allow a very high quality mode without giant buffers.
5. **Explicit mesh as first-class state.** Differentiable or linearized photo-consistency mesh refinement with collision and inversion checks; remesh adaptively. Texture optimization uses actual visibility and exposure, not view-conditioned geometry cheats.
6. **Hardware mapping.** XMX for dense math only, vector engines for warps, search and sparse work; ESIMD for tiled memory-bound kernels; RT units where a supported Embree/DXR path proves value; CPU sparse numerical solve; SSD for cold tiles. No gratuitous use of specialized hardware that cannot accelerate the task.

## Control flow and fallback

Start with sparse reconstruction and image graph diagnostics. Retry difficult components with a wider retrieval graph, additional feature scales, different geometric estimators and alternative pair seeds. If dense depth is poor, increase evidence search or decline to fill holes. Never optimize away invalid observations with a free confidence/appearance parameter. Keep independent validation rays and frozen pose checks during every refinement.

For huge scenes partition using the covisibility graph into overlapping submaps with anchors; optimize local fields and stitch in common coordinates after global BA. For sparse input use conservative regularization, not unconstrained object completion. Only a separate, clearly marked inferred completion mode may add missing geometry.

## Runtime budgets

A device-memory manager grants memory leases to each stage based on live WDDM budget. Stage boundaries checkpoint artifacts to NVMe. Images are cached in pyramids and bounded tiles; no monolithic GPU copy of a collection. All stages must expose progress, cancellation, checkpoint/restart and failure codes. GPU queues and allocations owned by a single runtime, not scattered across subsystems. See [memory](../02_platform/memory.md) and [interfaces](../08_engineering/interfaces.md).
