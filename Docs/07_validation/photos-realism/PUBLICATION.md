# CPU photos release review — 2026-12-15

**Keep photos-v2 reconstruction. Do not release the photos-v3 bundle.**
The [frozen experiment](RESULT.md) required both positives; only the clean
sphere passed. The comparator reused the candidate cameras and older dense
settings. It did not measure improvement over photos-v2. No new confirmation,
gate change, historical capture access or re-scoring was needed for this decision.

The [prior results](../photos-surface-beyond-spheres/RESULT.md) support four
clean synthetic examples, not an entire shape class: two other positives
were refused. All four had one component, 0–15 boundary and at most two
non-manifold edges. The admission checks therefore fit the reported examples;
this is not a new execution of those examples. Use static, textured, evenly
lit objects against plain backgrounds with full angular coverage. Real photos,
moving lights, complex backgrounds and low contrast remain unqualified.

## What changed for users

- `photos` again uses `align --auto-policy`, ordinary 24/12 inlier floors,
  the original photos and the v2 dense settings. Adaptive contrast, reduced
  floors, RGB subject handoff and keep-largest are separate experimental
  lower-level options. Largest-only removal can turn two substantial closed
  pieces into one apparently perfect component. The workflow retains the
  bounded debris rule and measures all surviving components.
- `publication_policy=surface-quality-v1` requires a complete, internally
  consistent audit and the existing limits: at most 20 components, largest
  fraction at least 0.90, boundary at most 100, non-manifold at most 4.
  Missing, duplicate, fractional, negative or overflowing counts cannot pass.
  This screens topology, not accuracy, albedo, or completeness relative to
  unknown truth. An inaccurate closed shell can still pass.
- Failed reconstruction and missing artifacts previously could move partial
  files into `run/`. Now only a passing candidate is published; diagnostic
  outputs go to `rejected-run/`. Publication errors leave staging unpublished.
  The manifest and input provenance name their destination, while captured
  child logs describe the actual staging invocation. A stale directory would
  be classified as relocated on resume: modern producer hashes can still
  permit reuse, but existence-only legacy reuse cannot rely on that identity.
  No fingerprint, stage digest, resume or adoption rule was relaxed.

## Final-build regression proof

Evidence: `D:/ARCMesh/photos-publication-20261215-v1/`. Native Windows
RelWithDebInfo, Intel oneAPI 2026.1, OpenCV 4.10.0. `build.cmd` and `test.cmd`
record the commands; copy them to a new scratch directory to reproduce.
`ctest -LE gpu --output-on-failure -j 3` passed **40/40** in 1,386.20 s,
including reconstruction reuse, camera recovery, marching cubes, the new
publication regression and the shipped binary workflow. These are development
regressions using generated fixtures, not independent quality confirmation.

The 48-view acceptance fixture registered 48/48, published 5,424 triangles
in one component, zero boundary and non-manifold edges. The two-band fixture
was refused at `capture-envelope` (66.82°), with no run. Native tests exercise
malformed audits, inclusive limits, closed fragmented surfaces, failed and
partial reconstruction routing and destination identity. From the repository
root, run `python D:/ARCMesh/photos-publication-20261215-v1/verify.py` to
check source pins, five photos artifact hashes, 156 producer artifacts across
104 stages, paths and independent GLB structure (textured primitive,
`inferredFaces=0`, `metric=false`). From the evidence root, run
`sha256sum -c SHA256SUMS` (268 entries verified).

| SHA-256 | Value |
|---|---|
| `build/arcmesh.exe` | `8931c47df0aa2f5841be18db6e2d78d811e18eb2dc55912ce57f77328b1f1bc9` |
| positive `run/model.glb` | `8ff13ecefa9bff90600c0c976847edbc46281a2c9b23bc72e7974c0500d39cc7` |
| `SHA256SUMS` | `2a14a8e5adc846b0f4de7b0b78caa2644a3d02414ef50e7021643c4b4238ded5` |
