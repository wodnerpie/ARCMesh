# Glossary and recurring traps

| Term | Meaning in this project |
|---|---|
| SfM | Structure from Motion: camera calibration/poses and sparse tracks from multiple views |
| BA | Bundle adjustment: jointly optimize poses, intrinsics and 3D tracks by reprojection residual |
| MVS | Multi-view stereo: dense surface depth/normal estimates from calibrated overlapping images |
| Camera-z | Depth along optical axis; different from Euclidean ray distance |
| Sim(3) | Similarity transform: rotation, translation and uniform scale; monocular gauge ambiguity |
| SDF | Signed distance function; zero level set defines a surface, local sign convention required |
| TSDF | Truncated signed/projective distance field fused from depth observations |
| NeRF | Neural radiance field, primarily rendering; visual correctness is not geometric proof |
| 2DGS/3DGS | Gaussian splatting primitives; may be intermediate representation, not required output |
| Eikonal | Regularizer encouraging unit spatial gradient magnitude of SDF |
| XMX | Intel matrix engines for supported dense low-precision matrix operations |
| XVE | Xe vector execution resources, used for general compute and irregular workloads |
| ESIMD | Intel explicit SIMD extension with distinct execution/memory semantics |
| USM | Unified shared memory API; device, host and shared allocations have different costs |
| WDDM | Windows display driver model; dynamic video memory budget and watchdog behavior |
| TDR | Timeout detection and recovery; GPU reset can invalidate context and allocations |
| RT | Ray tracing hardware; useful for explicit triangle visibility via supported APIs |
| Pseudo-label | Locally estimated target from RGB geometry; not independent ground truth |
| Self-supervised | Targets/constraints derived from inputs themselves, e.g. cross-view rendering |
| Per-scene fit | Optimization of scene-specific parameters using input photos; not shared model training |
| Hold-out | Excluded observations or scenes; distinguish training target views, dev and final test |
| Confidence | Estimated evidence/reliability; must be calibrated independently |
| Precision/recall | Surface accuracy/completeness at a specified metric distance threshold |
| GLB | Binary glTF asset, explicit mesh and embedded resources |
| Observed surface | Geometry the input photographs support; may be exported with its gaps intact |
| Inferred fill | Geometry added to close gaps; flagged as inference and never presented as measured |
| Watertight export | Export mode that closes the mesh, contrasted with the evidence-preserving mode that keeps gaps |
| Object cohort | The frozen set of small static captures used to gate the object release and compare against the qualified local reference |
| Release requirement | A workstream the product release needs, as opposed to a verified experimental milestone |
| Desktop probe | The taskbar round-trip plus lightweight D3D11 pacing measurement that shows the desktop stayed interactive |

## Most dangerous assumptions

- A low render loss implies a correct 3D shape (false).
- A single A770 can reproduce all capabilities of a foundation model simply by optimizing kernels (unproven; data/compute and information limits remain).
- Advertised 16 GB means safe 16 GiB allocations (false).
- SYCL compiler success means XMX/RT hardware used and all backward primitives supported (false).
- External teacher or pretrained feature extractor is compatible with from-scratch policy (false).
- A watertight mesh is necessarily accurate (false).
- CPU use contradicts Arc specialization (false; use the right unit).
- Pseudo-labels prove geometry independent of their source (false).
- More triangles means more measured detail (false).
- All data labeled with a permissive code license has unrestricted image rights (false).
- A quality target counts as a measured result before the locked comparison exists (false).
