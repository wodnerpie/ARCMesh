# Image ingestion, radiometry and capture quality

## Ingestion pipeline

Hash original bytes (SHA-256); keep immutable originals, file timestamp only metadata. Decode with a native codec library (OpenCV, libjpeg-turbo, libpng, WIC as candidates); record exact library/version. Normalize EXIF orientation, dimensions, focal metadata, camera grouping and color profile. Convert sRGB to linear for physically meaningful photometric losses; retain original sRGB for output. Use a consistent ICC path for unusual profiles. Mark saturated pixels, clipped blacks, low signal-to-noise, motion blur, compressed artifacts and potentially invalid pixels. Never auto-sharpen training images into inconsistent hallucinated detail. Build antialiased pyramids; store scale mapping with each level.

For very high resolution images, tiles with halos and mip levels are persistent cache objects. Store RGB8 or 16-bit encoded sources and FP16/FP32 linear tiles on demand. A tile has camera/image ID, bounds in native coordinates, pyramid level, photometric model version, valid mask and checksum. Decode once; avoid many lossy intermediate JPEG saves. C++ ingestion should be independent of GPU runtime; tests on CPU validate color transfer, EXIF and geometry.

## T010 CPU ingestion implementation

`src/image` implements the native CPU foundation; it is independent of the GPU runtime. `arcmesh image --input PATH [--json]` exposes it for manual inspection.

- **Decode and identity.** Windows Imaging Component (WIC) decodes the first frame of JPEG, PNG and TIFF, keeping 16-bit channels when the source is wider than 8 bits per channel. The original file is never modified; Windows CNG hashes its bytes with SHA-256, and the first eight digest bytes form the cache ID. WIC uses an in-memory stream, so paths with spaces or Unicode are only used for the file read.
- **Orientation.** EXIF orientation 1–8 is normalized before pixels are consumed. JPEG APP1, PNG `eXIf` and TIFF IFD0 are parsed directly, with WIC metadata as a fallback. The tested Windows build does not expose PNG `eXIf` orientation through WIC, so the direct PNG parser is required. All eight transforms are covered by a 3×2 unique-pixel test; lossless 4×3 TIFF and PNG fixtures and an 8×8 JPEG fixture verify orientation 6 end to end.
- **Color.** 8- and 16-bit encoded channels use the exact piecewise sRGB transfer function (not a 2.2 approximation) into linear FP32. Alpha is straight coverage and is not gamma-decoded. ICC profile presence is detected from PNG `iCCP`, JPEG APP2 and TIFF tag 34675, but conversion is not implemented yet: values are assumed sRGB and metadata reports `colorConverted = false`. Wide-gamut or unusual-profile inputs therefore need the follow-up ICC path before strict photometric work.
- **Pyramid.** `buildPyramid` area-averages 2:1 in linear light, uses ceil dimensions, and averages the one available pixel in an odd trailing row or column. Each level records the actual x/y scale from level zero; this is a tile/display pyramid, not a Gaussian feature scale space.
- **Tiles.** `TileKey` is `(imageId, level, x, y, photometricVersion)`. `extractTile` returns the core tile plus a clipped halo and an FNV-1a checksum. `TileCache` is a thread-safe LRU bounded by pixel bytes with hit/miss/eviction accounting; the loader runs outside the lock. Tiles are in memory only for now; disk persistence is deferred until scene ingestion needs it.
- **Limits.** One full-frame WIC readback is capped at 4 GiB, and tile origins use signed 32-bit level coordinates. Multi-frame files use frame zero. Tiled decode for very large images, RAW/video, ICC conversion, saturation/clipping masks and quality scoring remain follow-ups.

Tests cover exact sRGB values and 8/16-bit round trips, all orientations, a 7×5 odd-resolution pyramid, tile halos and LRU eviction, 8/16-bit PNG decode, orientation 6 in TIFF/PNG/JPEG, alpha preservation, ICC flag detection, corrupt/empty/missing files and the CLI JSON report. Fixtures are committed under `tests/images`; `python tests/images/generate.py` regenerates them but is not needed at test time.

## Camera and object capture advice

- Capture the object from multiple elevations including top/bottom where physically possible, neighboring views with meaningful overlap and translation baseline. Rotating a turntable while background remains static breaks the global rigid scene model; isolate object masks and estimate relative object-camera transforms. Do not mix moving foreground and fixed background into one pose solve.
- Prefer fixed focal length, exposure and focus, diffuse illumination, sharp images and textured backgrounds for static scenes. Low-texture surface: projected patterns can add observations if allowed in a dedicated capture mode; ordinary image-only input cannot invent true invisible texture. Reflective parts may benefit from cross-polarized capture if physically possible. Do not rely on polarization for arbitrary supplied datasets.
- Detect near duplicates and insufficient baseline. Keep a diverse connected subset for SfM, retain full-resolution photos for refinement and texturing. Remove frames only with logged reasons. Blur score (e.g. gradient energy) is content-dependent; use relative ranking, not a universal threshold.
- Distinguish exposure differences, white balance, vignetting, shadows, non-Lambertian color and actual motion. Fit constrained per-image gain/bias in linear space using trusted correspondences; use robust estimation and fixed gauge, not unrestricted color correction.

## Masks without external learned models

For strict track use user-supplied optional masks, background differencing for controlled capture, classical GrabCut/graph cuts, color cues, motion/epipolar consistency, and visibility masks. Train an optional small local mask head only from defensible weak signals; always allow opt-out. Mask accuracy and erosion matter for thin structures. If no reliable mask, reconstruct scene rather than assume background is empty. Separate photometric-valid mask from object-membership mask and predicted occlusion.

## Capture diagnostics

Generate a report before expensive processing: registered image graph, camera centers and directions, image blur/exposure distributions, estimated pair baseline angles, unresolved cameras, estimated surface coverage and suggested additional viewpoints. Coverage can use coarse mesh ray visibility and predicted depth uncertainty; do not claim a precise optimal next view where no geometry exists. For disconnected components report separately. Save HTML or JSON diagnostic data and PLY camera frustums for external inspection.
