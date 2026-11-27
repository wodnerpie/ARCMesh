# Native data pipeline and pseudo-label generation

## Proposed dataset directory

```
data/
  sources/<dataset>/<version>/original/   # immutable, checksummed
  manifests/{train,dev,test}.jsonl
  cache/<scene_hash>/images/,sfm/,depth/,tiles/
  labels_eval_only/<dataset>/             # separate access path
  licenses/<dataset>/
  rejected/<scene_hash>.json
```

Each manifest row: scene ID, dataset/license ID, physical object/site group, image path/hash, optional EXIF, dimensions, capture order, split, allowed supervision and calibration provenance. Use relative paths normalized for Windows and safe extraction (reject path traversal). Label directories must not be visible to strict trainer; fail if config requests forbidden labels/weights. Build manifest with C++ SQLite/JSON parser, immutable scene indices, checksums and versioning.

## Frame selection and calibration

Decode video with native oneVPL/Windows Media Foundation when verified (A770 supports relevant hardware video paths; [oneVPL](https://github.com/media-library/oneVPL)); fallback CPU codec. Sample frames by baseline/visual change after provisional pose estimate, not fixed FPS alone. Deduplicate adjacent frames, detect blur and exposure changes, rolling-shutter and moving objects. Keep original high-res frames for quality mode, create antialiased pyramids. Compute local SfM with strict settings, record registration and graph connectivity. For training exclude scenes failing minimum pose quality, but keep failure corpus for later robust matching research; avoid training only easy texture.

## Pseudo-depth builder

Run native classical MVS at coarse/medium resolutions with fixed config and independent source subsets. Validate depth cycle, reprojection, normals, triangulation angle and free-space; mask occlusions and ambiguous matches. Record teacher confidence from independent observations and σ; store invalid pixels explicitly. Optional run two algorithms/configs to find consensus (costly, useful on hard samples). Do not use student's own confidence as only filter. Pseudo-label version includes camera hash, depth settings, code hash, source images/selection. If poses update invalidate labels and regenerate; do not train stale pose-depth pairs.

## Data loader

Background CPU threads decode/prefetch next samples into bounded pinned buffers; GPU async copy, device-side augmentations and pyramids. Maintain reproducible order with counter RNG by scene/step and augmentation seed, bounded prefetch queue. Crops: choose ref ROI and projected source ROIs using depth range plus halo; if too large split or lower scale. Update intrinsics/crop offsets for every augmentation. Color augmentation shared or independent as objective specifies; preserve geometry and record exposure transforms. Masks nearest neighbor or conservative resampling; depth resize aware of invalid values/discontinuities. Never bilinear mix invalid or opposite-depth surfaces silently.

## Diagnostics and quality checks

Dataset dashboard: scenes per domain, baseline angles, registered views, photo quality, depth support, uncertainty distribution, masks, duplicates, resolution and licensing coverage. Save thumbnail contact sheets and low-res camera/mesh diagnostics. Audit a random stratified sample and hardest failures. Cache size estimate before generation: pixels × channels × bytes × number of views; features versioned and invalidated when encoder weights change. No stale feature caching during training unless encoder frozen; raw image tile cache safe. Track SSD write amplification and disk usage. Delete only reproducible cache after checksum-confirmed manifest; originals and labels immutable.

## Remote corpus and local staging

The project has an already-mounted ~5 TB Storage Box. The example tree above is logical, not a requirement to colocate all data on local disk. Keep persistent source payloads on remote storage where suitable, and stage the active working set locally. See [storage and cache](storage_and_cache.md) for environment facts, initial measurements and cache safety. The exact backend, packing layout and cache size are intentionally left open until local profiling.
