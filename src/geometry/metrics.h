#pragma once

#include "geometry/atlas.h"
#include "geometry/bake.h"
#include "geometry/camera.h"
#include "geometry/marching_cubes.h"
#include "geometry/raster.h"
#include "geometry/texture.h"
#include "image/linear_image.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace arcmesh {

// T022 texture evaluation, one measure per failure mode named in the design
// notes. Every scalar says what it is measured over and in which colour space;
// a metric without a stated convention is a metric that cannot be compared.
struct TextureMetrics {
    // Atlas level.
    double coverage = 0.0;             // chart rectangle area / atlas area
    double validFraction = 0.0;        // observed texels / texels inside chart rectangles
    double meanSampleCount = 0.0;      // over observed texels
    double meanTexelFootprint = 0.0;   // source pixels per texel, over observed texels
    double chartDistortionMax = 0.0;   // worst |s1 / s2 - 1| over all charts
    double chartDistortionMean = 0.0;

    // Seam quality, measured on pairs of texels that observe the same surface
    // point through two charts. Linear-light luminance difference.
    std::size_t seamSamples = 0;
    double seamErrorMean = 0.0;
    double seamErrorP95 = 0.0;
    double seamErrorMax = 0.0;

    // Leakage: texels whose chosen view could not actually see the surface
    // (occluded, outside the frustum, back-facing) but which got a colour
    // anyway. Any value above zero means the visibility test has a hole.
    std::size_t leakedTexels = 0;
    std::size_t leakedTexelsFromOcclusion = 0;

    // Blur, as the sharpness ratio of the atlas against the source images it was
    // baked from: 1 means the atlas holds as much high-frequency energy as the
    // projection of the sources, below 1 means the bake averaged detail away.
    double sharpnessRatio = 0.0;

    // Held-out reconstruction quality over the covered pixels of a view that was
    // not used for baking. Luminance PSNR in sRGB-encoded values with the atlas
    // converted per the same transfer function, and global SSIM on the same
    // pixels. Both are masked to pixels where the render is covered.
    std::size_t heldOutPixels = 0;
    double heldOutPsnr = 0.0;
    double heldOutSsim = 0.0;
    double heldOutMeanAbsError = 0.0;

    double seconds = 0.0;
};

struct HeldOutView {
    Camera camera;
    const LinearImage* image = nullptr; // linear light, the truth to compare against
};

// Leakage needs the same visibility test the baker used, so it re-runs it on the
// texel centres and counts disagreements.
[[nodiscard]] TextureMetrics evaluateTexture(const Mesh& mesh, const AtlasLayout& layout,
                                             const Texture& texture,
                                             const BakeSourceView* sources, std::size_t sourceCount,
                                             const HeldOutView* heldOut, std::size_t heldOutCount,
                                             const RasterOptions& renderOptions = {});

// PSNR over pixels where both images are covered, in the given space, following
// the convention in the comment above. Returns 0 for an empty mask.
[[nodiscard]] double psnrMasked(const RenderedView& rendered, const LinearImage& truth, bool sRGB);

} // namespace arcmesh
