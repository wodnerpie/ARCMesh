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

// PSNR is reported in decibels over sRGB-encoded luminance in [0, 1]. An identical
// pair has zero error and therefore an infinite PSNR, which is neither printable in
// JSON nor useful to compare, so the value is capped here. The cap is stated once so
// the metric and the CLI cannot disagree about what "perfect" prints as.
inline constexpr double maximumPsnr = 100.0;

// T022 texture evaluation, one measure per failure mode named in the design
// notes. Every scalar says what it is measured over and in which colour space;
// a metric without a stated convention is a metric that cannot be compared.
struct TextureMetrics {
    // Atlas level. Two coverage numbers with two different denominators, because they
    // answer two different questions and only one of them is about the bake:
    //  - coverageFractionOfTexelsInsideTriangles is observed texels over texel centres
    //    that lie inside some UV triangle, i.e. over the texels a bake could fill at
    //    all. A low value here is a bake hole.
    //  - rectFillFraction is observed texels over chart rectangle area. A rectangle is
    //    the bounding box of a projected chart, so part of it can never be covered by
    //    that chart's triangles; a low value is a packing inefficiency, not a defect.
    double coverage = 0.0;             // chart rectangle area / atlas area
    double coverageFractionOfTexelsInsideTriangles = 0.0;
    double rectFillFraction = 0.0;
    std::size_t observedTexels = 0;    // valid texels anywhere in the atlas
    std::size_t triangleTexels = 0;    // texel centres inside some UV triangle
    std::size_t rectangleTexels = 0;   // texel centres inside some chart rectangle
    double meanSampleCount = 0.0;      // over observed texels
    double meanTexelFootprint = 0.0;   // source pixels per texel, over observed texels
    // Parametrisation stretch, recomputed from the mesh and the UV map so the number can be
    // compared with AtlasLayout::maxDistortion and meanDistortion on the same layout: the
    // worst |s1 / s2 - 1| of the world-to-UV Jacobian over the measured triangles, and the
    // world-area-weighted mean over them. Both exclude a triangle whose UV area is under one
    // square texel: a sliver that spans a fraction of a texel has a Jacobian that is float32
    // noise, so it would dominate the tail without saying anything about the bake.
    double chartDistortionMax = 0.0;
    double chartDistortionMean = 0.0;
    std::size_t distortionExcludedTriangles = 0; // under one square texel of UV area

    // Seam quality, measured on pairs of texels that observe the same surface
    // point through two charts. Linear-light luminance difference.
    std::size_t seamSamples = 0;
    double seamErrorMean = 0.0;
    double seamErrorP95 = 0.0;
    double seamErrorMax = 0.0;

    // Leakage: texels whose chosen view could not actually see the surface
    // (occluded, outside the frustum, back-facing) but which got a colour
    // anyway. Any value above zero means the visibility test has a hole. The
    // fraction is over observed texels, because 3120 leaked of 4000 and 3120 of
    // four million are different diagnoses.
    std::size_t leakedTexels = 0;
    std::size_t leakedTexelsFromOcclusion = 0;
    double leakageFraction = 0.0;

    // Blur, as the slope that best maps the sources' first differences onto the
    // atlas': 1 means the atlas reproduces the detail its texel footprint can
    // carry, below 1 means the bake averaged detail away, above 1 means it
    // invented detail. Pairs is how many texel pairs the slope was fitted on, so a
    // slope fitted on nothing is recognisable.
    double sharpnessRatio = 0.0;
    std::size_t sharpnessPairs = 0;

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
//
// Conventions, fixed here because a metric without them cannot be compared:
//  - luminance is Rec.709 linear light, 0.2126 R + 0.7152 G + 0.0722 B;
//  - a seam error is the absolute luminance difference between the two atlas
//    samples at one source vertex that two charts place at different UVs, so the
//    same surface point is read twice; sources whose sample falls in a hole are
//    skipped rather than counted as agreement;
//  - the texel footprint is the world size of a texel times the source focal
//    length divided by the camera-z depth of the sample in the view the bake chose;
//  - chart distortion is |s1 / s2 - 1| of the world-to-UV Jacobian, maxed and
//    world-area-weighted over triangles with at least one square texel of UV area,
//    with the excluded count reported; that is the floor the atlas module applies to
//    its own statistics, so the two numbers can be compared at all;
//  - the sharpness ratio is the least-squares slope between the atlas' and the
//    sources' first differences along the atlas grid, so it is the fraction of the
//    source detail amplitude the atlas reproduces. The source reference is read at
//    the pyramid level whose scale factor matches the texel footprint, which is the
//    level the bake reads, so both fields carry the same band limit and the number
//    does not drift with atlas size. A high-pass of both fields would drift: its
//    energy at a hard albedo edge depends on how finely the atlas samples that edge,
//    not on how sharp the bake is, so it would fall as the atlas improved. Uncorrelated
//    bake noise contributes to neither term of the slope, so speckle cannot fake it;
//  - held-out error is measured on sRGB-encoded luminance in [0, 1], masked to
//    pixels the render covers and the truth image has alpha > 0.5 for, and SSIM is
//    a single global window over exactly those pixels.
[[nodiscard]] TextureMetrics evaluateTexture(const Mesh& mesh, const AtlasLayout& layout,
                                             const Texture& texture,
                                             const BakeSourceView* sources, std::size_t sourceCount,
                                             const HeldOutView* heldOut, std::size_t heldOutCount,
                                             const RasterOptions& renderOptions = {});

// PSNR over pixels where both images are covered, in the given space, following
// the convention in the comment above. Returns 0 for an empty mask.
[[nodiscard]] double psnrMasked(const RenderedView& rendered, const LinearImage& truth, bool sRGB);

// Per-view visibility accounting for the CLI: how many texel centres each source
// view can actually see, why the others are rejected, and how many texels the bake
// nevertheless took from it. This is what makes a real-data bake diagnosable, and it
// uses the same rule as the leakage metric.
struct ViewVisibilityStats {
    std::uint64_t viewId = 0;
    std::size_t tested = 0;            // texel centres projected into this view
    std::size_t accepted = 0;          // visible
    std::size_t rejectedFrustum = 0;   // outside the image or behind the camera
    std::size_t rejectedBackface = 0;  // surface faces away from the view
    std::size_t rejectedOccludedByDepth = 0;
    std::size_t rejectedOccludedByMesh = 0;
    std::size_t chosenByBake = 0;      // texels whose source view is this view
    std::size_t chosenButHidden = 0;   // ... and the visibility rule rejects them, which is
                                       // the per-view form of the leakage metric
};

// Walks the texel centres and classifies each against every source view. The walk is
// strided when `texels * views` would exceed `maxTests`, which keeps the diagnostic
// affordable on a real atlas; the stride used is reported in strideUsed.
[[nodiscard]] std::vector<ViewVisibilityStats> measureViewVisibility(
    const Mesh& mesh, const AtlasLayout& layout, const Texture& texture,
    const BakeSourceView* sources, std::size_t sourceCount, std::size_t maxTests = 4000000,
    std::size_t* strideUsed = nullptr);

} // namespace arcmesh
