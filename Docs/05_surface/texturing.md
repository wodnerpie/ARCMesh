# Texture reconstruction, UVs and export

Photogrammetry should output a usable textured mesh, not only vertex colors. Study [OpenMVS texturing](https://github.com/cdcseacave/openMVS/blob/develop/docs/wiki/Modules.md), [mvs-texturing](https://github.com/nmoehrle/mvs-texturing), [xatlas](https://github.com/jpcy/xatlas), [glTF spec](https://github.com/KhronosGroup/glTF), [meshoptimizer](https://github.com/zeux/meshoptimizer).

## Appearance pipeline

1. Freeze accepted geometry (or version it). For each triangle/chart, find visible source images by camera frustum, backface and depth/BVH occlusion; require valid mask, sufficient projected resolution and camera angle. Correct photometric gain/white balance in linear space using trusted overlaps; preserve highlights and avoid hallucinating albedo.
2. Score candidate views by projected area, sharpness, incidence, exposure, occlusion distance, geometric confidence and texture consistency. Build adjacency graph over faces, choose labels minimizing per-face quality cost + seam cost; graph cuts/alpha expansion or simpler baseline, license review. Avoid switching views per texel when this creates seams. Keep source IDs for provenance.
3. UV unwrap with xatlas CPU baseline; respect sharp seams, chart distortion, texture resolution and gutter padding. Select texel density based on native image resolution and actual support; multiple atlases/chunked textures for large scenes. Map seam-split vertices back to original mesh IDs.
4. Bake each texel: map barycentric coordinates to world point, project into chosen and backup views, verify visibility using ray hit/depth, sample linear color with appropriate footprint/mipmap. Robust blend only geometrically consistent samples; blending misaligned images blurs details. Use seam leveling in linear color, optional multiband blending near seam; don't blur entire atlas.
5. Fill gutters from valid chart texels for mipmapping, not across unrelated charts; mask unobserved areas and expose optional inferred fill. Convert base color to sRGB for storage; keep linear processing. Export normal maps only if derived from actual geometric detail; true material roughness/metalness/albedo cannot be uniquely recovered from arbitrary images under unknown lighting.

## Arc acceleration

CPU charting and graph label solve usually reasonable; GPU face visibility, candidate projection, per-texel ray/occlusion and sampling, texture blending and mipmaps. Use Embree SYCL/DXR if supported and proven faster; compare software BVH and rasterized depth. Use ESIMD for tile sampling/packing, regular vector kernels for irregular face work. Tile atlas (e.g. 512–1024 squares) with halo; no giant 16k×16k float atlas in VRAM. Keep source tiles resident across related chart tasks. PNG/JPEG encoding CPU or appropriate native codec; no assumption media engine accelerates still images.

## Export contract

Primary GLB/glTF 2.0, right-handed coordinates with explicit up-axis conversion, indexed triangles, normals, UVs, base color texture and material. Metric units only if calibrated; record transform and scale status in metadata and JSON sidecar. Optional OBJ+MTL, PLY with confidence attributes, measured-only vs inferred mesh, high-res raw and LODs. Verify index component types, vertex duplication on UV seams, winding, texture URI/embedded buffer alignment, tangent convention and linear/sRGB semantics. Use [glTF Validator](https://github.com/KhronosGroup/glTF-Validator) during development; local C++ structural checks in strict runtime. Avoid compressing geometry until validation metrics computed on exported mesh.

## Evaluation

Texture coverage, texel projected footprint, chart distortion, seam color error, blur, occluded texel leakage, held-out image rendering with fixed geometry, and user-inspected detail crops. PSNR/SSIM on sRGB/linear must state convention and mask. Include untextured mesh renders to prevent textures hiding geometry issues. Check Blender import, normals and UV seams. Test overlapping charts, tiny triangles, sparse visibility, mixed exposure, high-res atlases and missing views.

## T022 implementation and measured evidence

Verified on the locked Windows/A770 machine. Code: `src/geometry/atlas.{h,cpp}` (charting, parametrisation, packing), `src/geometry/bvh.{h,cpp}` (static triangle BVH), `src/geometry/bake.{h,cpp}` (visibility and baking), `src/geometry/texture.{h,cpp}` (linear-light atlas), `src/image/encode.{h,cpp}` (PNG through WIC), `src/geometry/glb.{h,cpp}` (GLB writer, validator, reader), `src/geometry/raster.{h,cpp}` (CPU rasteriser and the synthetic rig), `src/geometry/metrics.{h,cpp}` (evaluation), `src/app/texture.cpp` (`arcmesh texture`). Tests: `arcmesh_atlas` (21 scenarios), `arcmesh_bake` (18), `arcmesh_glb` (22), `arcmesh_raster` (21). Evidence: [`benchmarks/texture`](../../benchmarks/texture).

### Conventions fixed by this task

- UV space is `[0,1]^2` with `v` down; texel `(i, j)` has its centre at `((i+0.5)/w, (j+0.5)/h)`. A mesh vertex on a chart boundary therefore lands *between* texels, which is why the exporter and the rasteriser treat `valid || gutter` as coloured.
- One texel density for the whole atlas, derived from the source views (median of `focal / camera-z` over the surface the loaded views see) unless `--texels-per-unit` is given. `--atlas N` is a cap, not a request: the canvas is the smallest side that still holds the charts at that density.
- A texel is *observed* (`valid`) only when a view was accepted by frustum, incidence, depth-map and mesh-ray tests; `gutter` texels carry a colour copied from an observed texel and are never counted as evidence.
- Triangles below one texel of UV and world area are excluded from orientation and distortion statistics (their sign is float32 noise) and counted; a zero-area triangle can never fail validation.
- Seam levelling may only be applied when it strictly lowers the measured seam error; otherwise the charts keep unit gains.

### Measured, analytic (`--shape sphere --resolution 48 --synthetic-views 8`, 512² views, 16 checkerboard cells per unit)

| quantity | value |
|---|---|
| mesh | 7,584 vertices, 15,164 triangles |
| atlas | 48 charts, mean 316 triangles per chart, 1,743 duplicated vertices, coverage 0.793, 1,291² at 234.8 texels/unit, distortion max 0.224 / mean 0.040, 0 flipped |
| bake | 692,529 observed of 1,666,681 texels, 133,717 gutter, 0 with no view, 1.87 views per texel, footprint 1.014 source px per texel |
| metrics | triangle coverage **1.000**, rect fill 0.524, seam error 0.1358 → 0.1356, leakage 0, sharpness 0.998 |
| GLB | 1,145,292 bytes, 1,291² PNG (754 KB), uint16 indices, **0 black triangles** (1,644 gutter-sampled vertices keep their colour) |
| Blender 5.2 import | 15,164 triangles, 7,584 welded vertices, 0 boundary edges, volume 4.1825 against 4.1888 analytic (0.15%), no UV outside `[0,1]`, normal mismatch 0, texel density spread 1.26 with 100% of triangles within 2× of the median |
| time (CPU, RelWithDebInfo) | total 2.06 s: atlas 0.15 s, bake 1.35 s, evaluation 0.27 s |

### Measured, real (south building, reference 128, sources 124-127, 0.25 image scale, 64 planes, 1 cm voxels)

| quantity | before the fixes in this task | final |
|---|---|---|
| charts for 16,041 triangles | 6,643 (2.4 triangles per chart) | **171** (94 per chart) |
| atlas | 2,048² canvas | 672² at 306.7 texels/unit (derived) |
| foot print | 0.196 source px per texel | **0.945** |
| PNG size | 2.4 MB | **323 KB** |
| observed of triangle texels | — | 42,913 of 46,527 (0.922) |
| seam error | 0.1009 → 0.1344 (levelling made it worse) | **0.1082 → 0.0992** |
| held-out view 128 | PSNR 23.16 dB, SSIM 0.791 | **23.82 dB, SSIM 0.811** (sRGB luminance, 32,497 covered pixels) |
| black triangles in the GLB | 3,113 of 15,164 (20.5%) | 1,748 of 16,041 (10.9%) |
| leakage | 0.035% of observed texels | **0** |
| GLB | 3,408,152 bytes | 1,132,276 bytes |
| time (CPU) | 16.7 s texturing | 28.7 s total (23.7 s of it the 64-plane CPU sweep) |

The remaining 10.9% of dark triangles are honest holes: 3,614 texels had no accepted view at all, because four source views do not see the whole surface. They are reported by the exporter, not inpainted. Inferred fill is deliberately not enabled by default; the design note allows it as an option and it would have to be labelled as inferred.

### What this task deliberately does not do

- **No GPU baking.** The roadmap lists "CPU BVH then GPU/SYCL or Embree candidate"; the CPU path is implemented and verified, the device path is not. The bake is 1.35 s for a 1.29 M-texel atlas with 8 views, so the case for a GPU version is currently weak.
- **No graph-cut view labelling.** The design note asks for per-face labels minimising quality plus seam cost, or a simpler baseline. The baseline here is per-texel best view plus a geometric-consistency filter, with chart-level seam levelling. Face labelling is E20 in the experiment backlog and remains open.
- **No multiband blending.** Seam levelling is a per-chart gain in linear light; the design note allows it, multiband is the better option near strong gradients.
- **The reconstruction geometry is a single-reference sweep**, so the real-data mesh is a thin shell of what view 128 sees. Multi-view dense geometry belongs to T023, which is also where checkpointing and the gate G3 baseline are established.

### Known limits

- A hard-edged albedo (the synthetic checkerboard) makes the consistency filter reject 26% of runner-up samples at cell boundaries and leaves a seam error that levelling cannot remove; the filter's tolerance is stated in linear luminance and a continuous albedo is unaffected.
- The BVH misses rays that pass exactly through a shared edge; for occlusion that is conservative, and the pipeline's depth maps are rendered from the mesh, so the two tests agree in practice.
- `TriangleBvh` is rebuilt per command, not cached; the evaluator deliberately reuses the bake's rule through `testVisibility` and skips the ray test because the depth maps already encode mesh occlusion.
- Chart sizes on the real mesh peak at 412 triangles; the packer is a shelf packer, so 89% of the 672² canvas is unused because the density, not the canvas, is the binding constraint.
