# Image ingestion, radiometry and capture quality

## Ingestion pipeline

Hash original bytes (SHA-256); keep immutable originals, file timestamp only metadata. Decode with a native codec library (OpenCV, libjpeg-turbo, libpng, WIC as candidates); record exact library/version. Normalize EXIF orientation, dimensions, focal metadata, camera grouping and color profile. Convert sRGB to linear for physically meaningful photometric losses; retain original sRGB for output. Use a consistent ICC path for unusual profiles. Mark saturated pixels, clipped blacks, low signal-to-noise, motion blur, compressed artifacts and potentially invalid pixels. Never auto-sharpen training images into inconsistent hallucinated detail. Build antialiased pyramids; store scale mapping with each level.

For very high resolution images, tiles with halos and mip levels are persistent cache objects. Store RGB8 or 16-bit encoded sources and FP16/FP32 linear tiles on demand. A tile has camera/image ID, bounds in native coordinates, pyramid level, photometric model version, valid mask and checksum. Decode once; avoid many lossy intermediate JPEG saves. C++ ingestion should be independent of GPU runtime; tests on CPU validate color transfer, EXIF and geometry.

## Camera and object capture advice

- Capture the object from multiple elevations including top/bottom where physically possible, neighboring views with meaningful overlap and translation baseline. Rotating a turntable while background remains static breaks the global rigid scene model; isolate object masks and estimate relative object-camera transforms. Do not mix moving foreground and fixed background into one pose solve.
- Prefer fixed focal length, exposure and focus, diffuse illumination, sharp images and textured backgrounds for static scenes. Low-texture surface: projected patterns can add observations if allowed in a dedicated capture mode; ordinary image-only input cannot invent true invisible texture. Reflective parts may benefit from cross-polarized capture if physically possible. Do not rely on polarization for arbitrary supplied datasets.
- Detect near duplicates and insufficient baseline. Keep a diverse connected subset for SfM, retain full-resolution photos for refinement and texturing. Remove frames only with logged reasons. Blur score (e.g. gradient energy) is content-dependent; use relative ranking, not a universal threshold.
- Distinguish exposure differences, white balance, vignetting, shadows, non-Lambertian color and actual motion. Fit constrained per-image gain/bias in linear space using trusted correspondences; use robust estimation and fixed gauge, not unrestricted color correction.

## Masks without external learned models

For strict track use user-supplied optional masks, background differencing for controlled capture, classical GrabCut/graph cuts, color cues, motion/epipolar consistency, and visibility masks. Train an optional small local mask head only from defensible weak signals; always allow opt-out. Mask accuracy and erosion matter for thin structures. If no reliable mask, reconstruct scene rather than assume background is empty. Separate photometric-valid mask from object-membership mask and predicted occlusion.

## Capture diagnostics

Generate a report before expensive processing: registered image graph, camera centers and directions, image blur/exposure distributions, estimated pair baseline angles, unresolved cameras, estimated surface coverage and suggested additional viewpoints. Coverage can use coarse mesh ray visibility and predicted depth uncertainty; do not claim a precise optimal next view where no geometry exists. For disconnected components report separately. Save HTML or JSON diagnostic data and PLY camera frustums for external inspection.
