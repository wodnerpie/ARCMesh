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
