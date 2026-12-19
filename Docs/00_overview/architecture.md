# Proposed system architecture

The core is an iterative inverse problem: classical calibrated geometry, fusion and extraction carry the product contract, and learned or adaptive components are optional additions where a measured comparison shows they earn their place. A local model could supply matching/depth hypotheses across scenes, and every new scene also has its own optimization state; scene optimization is not the same as training a transferable model.

```mermaid
flowchart TD
  A[RGB images and optional metadata] --> B[Decode, radiometry, masks, quality]
  B --> C[Retrieval and correspondence graph]
  C --> D[Robust SfM and bundle adjustment]
  D --> E[Calibrated stereo: classical, optionally learned]
  E --> F[Confidence and visibility fusion]
  F --> G[Sparse TSDF, optionally a neural field]
  G --> H[Optional inverse rendering and pose refinement]
  H --> I[Extraction; optional mesh optimization]
  I --> J[Visibility-aware texture atlas]
  J --> K[GLB, geometry, confidence, report]
  E --> L[Local training experiments]
  L --> C
  L --> E
  H -. accepted corrections .-> D
```

Every learned or adaptive stage in this graph is optional: the object-release contract is satisfied by the classical path, and a learned component replaces part of it only after a measured gain on the locked object comparison. The feedback arrow is **not** unrestricted online learning. Shared weights are frozen within a reconstruction; training writes a new version that must pass held-out tests. Per-scene field/pose refinement can update scene state using only allowed input images.

## Stages and interfaces

| Stage | Primary representation | Compute owner | Persistent products |
|---|---|---|---|
| ingest | image tiles and metadata | CPU decode or verified hardware video decode; GPU pyramids | image manifest, calibrated pyramid |
| feature/match | descriptors, keypoints, edges | GPU XVE/ESIMD; XMX for learned matmuls | indexed matches, graph |
| SfM | cameras, 3D tracks | CPU FP64 sparse solver, GPU candidate scoring | poses, tracks, covariance/quality |
| stereo | inverse depth, normal, confidence | GPU SIMT/ESIMD for search; XMX for learned features | chunked depth distributions and depth maps |
| fusion | sparse bricks, observations | GPU sorted reductions, CPU scheduler | sparse TSDF, support/free-space stats |
| neural refinement (optional) | base field + trainable residual + appearance | XMX MLP, hash grids on XVE/ESIMD, fused rendering | field state, optimizer, ray coverage |
| mesh | vertices/faces, normals | GPU extraction/refinement; CPU topology checks | raw and refined meshes |
| texture | UV charts, view labels, texels | CPU unwrap/graph optimization, GPU ray/visibility & baking | texture atlas, GLB |

## Ambitious redesigns that actually fit the target

These are candidates, each adopted only where a measured comparison shows a gain; none is a required release component.

1. **Evidence-first matching graph.** Native multi-scale feature extractor with descriptor GEMM, geometry-aware sparse attention and graph-wide cycle checks. Train small descriptor heads using RGB-derived tracks; avoid global quadratic attention over all images.
2. **Arc-specialized stereo.** Coarse-to-fine inverse depth with block-sparse/local hypotheses, streamed cost aggregation, uncertainty-controlled adaptive search and iterative recurrent refinement. Fuse warp, sample, cost and reduction; materialize only necessary state. Use exact classical fallback for missed modes and high-confidence seeds.
3. **Hybrid surface field (candidate).** Sparse adaptive bricks retain measured TSDF/free-space and uncertainty. Local residual SDF learned via hash features or compact dense brick embeddings; small shared MLP, regional refinement. Use bounded support and overlap to avoid drift; preserve seams and allow streaming. Compare to simpler TSDF and dense hash SDF before enabling.
4. **Compute allocation.** Prioritize high expected information gain, geometric disagreement, thin structures, unregistered cameras and poorly observed surfaces; retain random exploration so high confidence cannot hide mistakes. Multi-pass work queues allow a very high quality mode without giant buffers.
5. **Explicit mesh as first-class state.** Differentiable or linearized photo-consistency mesh refinement with collision and inversion checks; remesh adaptively. Texture optimization uses actual visibility and exposure, not view-conditioned geometry cheats.
6. **Hardware mapping.** XMX for dense math only, vector engines for warps, search and sparse work; ESIMD for tiled memory-bound kernels; RT units where a supported Embree/DXR path proves value; CPU sparse numerical solve; SSD for cold tiles. No gratuitous use of specialized hardware that cannot accelerate the task.

## Control flow and fallback

Start with sparse reconstruction and image graph diagnostics. Retry difficult components with a wider retrieval graph, additional feature scales, different geometric estimators and alternative pair seeds. If dense depth is poor, increase evidence search or decline to fill holes. Never optimize away invalid observations with a free confidence/appearance parameter. Keep independent validation rays and frozen pose checks during every refinement.

For huge scenes partition using the covisibility graph into overlapping submaps with anchors; optimize local fields and stitch in common coordinates after global BA. For sparse input use conservative regularization, not unconstrained object completion. Only a separate, clearly marked inferred completion mode may add missing geometry.

The first release exercises this graph on a single static object. Photos-only alignment is a release requirement: the feature/match and verification stages run natively on the A770 and the sparse solve keeps an FP64 CPU reference, so a user never has to supply poses or a COLMAP model. COLMAP ingest stays as an independent baseline, not the production path.

## Application shell

The desktop application wraps the same staged pipeline instead of a second code path. Its layout and interaction direction — the workbench toolbar, viewport, project and stage panels, and logs — are recorded once in [requirements](requirements.md#product-and-release-scope) from the owner's local sketch, so this document does not repeat them.

What the shell consumes is fixed here: camera frustums, the current mesh and texture, per-stage state, and the export-time choice between preserving measured gaps and writing a watertight surface. Inferred regions are labelled in the report and never presented as measured, and a watertight export is validated before it is written. Progress, cancellation, budgets and checkpoint/resume come from the stage graph the CLI exposes.

## Runtime budgets

A device-memory manager grants memory leases to each stage based on live WDDM budget. Stage boundaries checkpoint artifacts to NVMe. Images are cached in pyramids and bounded tiles; no monolithic GPU copy of a collection. All stages must expose progress, cancellation, checkpoint/restart and failure codes. GPU queues and allocations owned by a single runtime, not scattered across subsystems. See [memory](../02_platform/memory.md) and [interfaces](../08_engineering/interfaces.md).
