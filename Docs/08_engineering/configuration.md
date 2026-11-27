# Proposed initial configurations and reproducibility

This document defines exploratory seeds, not measured optimum. Config files are future implementation contracts. Every value should be validated and printed with units. Only sweep a parameter after baseline passes.

```json
{
  "schema_version": 1,
  "device": {"name_contains":"Arc A770", "backend":"level_zero", "strict":true},
  "memory": {"owned_cap_gib":10.5, "budget_margin_gib":1.5, "adaptive":true},
  "mode":"quality",
  "training_policy":{"external_weights":false,"supplied_geometry_labels":false,"local_rgb_pseudo_labels":true},
  "sfm":{"backend":"cpu_reference_initially", "allow_learned_if_local":true},
  "stereo":{"source_views":5,"coarse_planes":48,"local_hypotheses":12,"modes":3,"iterations":6,"tile_px":384},
  "field":{"backend":"hash_sdf_reference","levels":12,"features_per_level":2,"log2_hash_cap":18,"mlp_width":64,"hidden_layers":2},
  "render":{"rays_per_microbatch":4096,"max_samples_per_ray":64,"accumulation_steps":4},
  "optimizer":{"precision":"mixed_if_validated","master_dtype":"fp32","seed":42},
  "output":{"formats":["glb","ply"],"preserve_confidence":true,"inferred_fill":false},
  "checkpoint":{"minutes":10,"retain":3}
}
```

`owned_cap_gib` is a soft starting upper bound, clamped to live budget and measured allocation overhead; the actual machine may require smaller. Model shape, field levels and rendering batch are hypotheses. No assumption oneDNN/tiny-dpcpp-nn supports every chosen combination. Use FP32 baseline first. Define camera model, distortion, image normalization, field coordinate scale, precision and loss weights explicitly in real schema. Include code and data hashes automatically.

## Profiles

| Profile | Difference from quality |
|---|---|
| reference | CPU FP64 geometry, FP32 GPU ops, small fixed scene, deterministic reductions |
| preview | fewer image scales/iterations, lower mesh resolution, no neural refinement or minimal refinement |
| maximum | high-res tiles, more view/hypothesis passes, adaptive residual, pose/mesh refinement, higher compute cap |
| strict_train | label roots blocked, weights random/local provenance only, frozen train/dev/test split, no scene test contamination |
| benchmark | exact locked protocol, no adaptive config changes except documented memory safety, report time and quality |

## Validation and tuning

Reject negative budgets, missing model versions, invalid depth ranges, unsupported precision, invalid tile/halo, no source support, inconsistent camera versions, forbidden external weights and labels. Memory adaptation may change microbatch/tile but maintain mathematically equivalent objective and effective batch; if changes quality settings, record it as explicit fallback. All defaults versioned. Output resolved config and immutable run ID. `doctor` emits hardware capabilities and validates feature paths. Tuning cache invalidated on driver/compiler/kernel changes. Preserve exact dependency versions and config schema migrations.

## Storage configuration extension (revision 0.2)

Provide configurable source roots (including the existing mounted network drive), local cache root and disk budget, optional archive root and prefetch controls. Discover actual paths and free space at setup; do not embed credentials or assume a drive letter. See [storage and cache](../06_data/storage_and_cache.md). Exact config shape is an implementation decision; preserve portable relative manifest identifiers and fail clearly on inaccessible roots.
