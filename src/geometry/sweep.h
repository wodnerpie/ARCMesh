#pragma once

#include "geometry/camera.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace arcmesh {

// Linear-light float RGB image, row-major, exactly three floats per pixel.
// Not owned: the caller keeps the storage alive for the duration of the sweep.
struct SweepImage {
    const float* pixels = nullptr; // width * height * 3 floats
    std::uint32_t width = 0;
    std::uint32_t height = 0;
};

// Per-pixel sweep output. Depth is the camera-z depth in the reference view
// (not the Euclidean ray length); inverseDepth is exactly 1 / depth.
struct SweepPixel {
    double depth = 0.0;
    double inverseDepth = 0.0;
    double cost = 0.0;         // aggregated photo cost of the best plane
    double secondCost = 0.0;   // aggregated cost of the runner-up plane (ambiguity)
    std::uint32_t planeIndex = 0;
    std::uint32_t support = 0;  // sources with an unoccluded, in-bounds sample
    bool valid = false;
};

struct SweepSourceView {
    Camera camera;
    SweepImage image;
    // Optional per-pixel camera-z depth map of this source view (width*height
    // SweepPixel entries in the source image's row-major layout). When set and
    // SweepOptions::occlusionCheck is true, a hypothesis is occluded in this
    // view when the mapped source depth is closer than the hypothesis depth in
    // the source camera by more than the relative margin; occluded samples are
    // rejected and do not count toward support or cost.
    const SweepPixel* occlusionDepth = nullptr;
};

struct SweepOptions {
    double minDepth = 0.5;  // reference camera-z sweep range, inclusive
    double maxDepth = 8.0;
    std::uint32_t planeCount = 64;     // hypotheses, uniform in inverse depth
    std::uint32_t patchRadius = 2;     // square patch of (2r+1)^2 samples
    std::uint32_t minSupport = 1;      // required unoccluded source samples
    double flatVarianceEpsilon = 1e-8; // reference patch luminance variance below this is flat
    bool occlusionCheck = true;
    double occlusionMargin = 0.02;     // relative margin of the occlusion depth test
};

struct SweepStats {
    std::size_t pixelCount = 0;
    std::size_t validCount = 0;
    std::size_t flatCount = 0;
    std::size_t lowSupportCount = 0;
    std::size_t borderCount = 0;
    double meanCost = 0.0;      // over valid pixels
    double meanSupport = 0.0;   // over valid pixels
    double maxPlaneStep = 0.0;  // largest camera-z gap between adjacent planes
};

struct SweepResult {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::vector<double> planeDepths;        // ascending camera-z hypothesis depths
    std::vector<double> planeInverseDepths; // exactly uniform in inverse depth
    std::vector<SweepPixel> pixels;         // row-major, width * height
    SweepStats stats;
};

// CPU scalar plane sweep for two or three calibrated views. The reference
// pixel (integer center u, v) is unprojected at each hypothesis camera-z
// depth, projected into every source view, and scored with patch ZNCC on
// linear-light luminance. Planes are sampled uniformly in inverse depth over
// [1/maxDepth, 1/minDepth]; the reported depth is the reference camera-z of
// the best plane. Pixels whose patch touches the image border, whose
// reference patch variance is below flatVarianceEpsilon (flat patch), or
// whose support is below minSupport are invalid and report depth 0.
[[nodiscard]] SweepResult sweepPlanes(const Camera& reference, const SweepImage& referenceImage,
                                      const std::vector<SweepSourceView>& sources,
                                      const SweepOptions& options);

// One reference-pixel luminance patch, precomputed once and reused across
// depth hypotheses. Shared by the plane sweep and PatchMatch (T015) so both
// score hypotheses with exactly the same photometric rules.
struct ReferencePatch {
    std::uint32_t x = 0;
    std::uint32_t y = 0;
    std::uint32_t radius = 0;
    bool border = false; // patch touches the image edge
    bool flat = false;   // luminance variance below the epsilon
    double mean = 0.0;
    double variance = 0.0;
    std::vector<double> samples; // (2r+1)^2 luminance values, row-major
};

[[nodiscard]] ReferencePatch makeReferencePatch(const Camera& reference,
                                                const SweepImage& referenceImage,
                                                std::uint32_t patchRadius,
                                                double flatVarianceEpsilon,
                                                std::uint32_t x, std::uint32_t y);

struct HypothesisScore {
    double cost = 0.0; // mean (1 - NCC) over valid sources; meaningless when support == 0
    std::uint32_t support = 0;  // sources with an unoccluded, in-bounds, non-flat sample
    std::uint32_t occluded = 0; // sources rejected by the occlusion depth test
};

// Scores one reference camera-z depth hypothesis at the patch pixel: the
// pixel is unprojected at `depth`, projected into every source view and
// scored with patch ZNCC using the same rules as the sweep (sample bounds
// with the 1e-4 px edge clamp, source patch flatness, occlusion map). Only
// patchRadius, flatVarianceEpsilon, occlusionCheck and occlusionMargin of
// `options` are used.
[[nodiscard]] HypothesisScore scoreDepthHypothesis(const Camera& reference,
                                                   const ReferencePatch& patch,
                                                   const std::vector<SweepSourceView>& sources,
                                                   const SweepOptions& options, double depth);

// Bilinear camera-z over the valid entries of a source depth map at (u, v);
// known is false when no valid neighbor contributes (out of bounds or all
// invalid corners).
[[nodiscard]] double sampleSourceDepth(const SweepSourceView& source, double u, double v,
                                       bool& known);

// Plane-warped scoring used by PatchMatch (T015): each reference patch offset
// (x+dx, y+dy) is unprojected at the camera-z depth the plane n . X = d
// (reference camera frame, unit n) assigns to that pixel, z = d / dot(n, ray),
// and projected into every source at its own warped position, so the source
// patch is the image of the plane patch. For n = (0,0,1) every offset depth is
// d and this reduces to scoreDepthHypothesis. A source is skipped when any
// offset is non-positive-z, out of bounds, occluded, or leaves the image, or
// when the source patch is flat; the cost is the mean (1 - NCC) over the
// remaining sources.
[[nodiscard]] HypothesisScore scorePlaneHypothesis(const Camera& reference,
                                                   const ReferencePatch& patch,
                                                   const std::vector<SweepSourceView>& sources,
                                                   const SweepOptions& options,
                                                   const Vec3& normal, double d);

struct DepthRange {
    double minDepth = 0.0;
    double maxDepth = 0.0;
    std::size_t sampleCount = 0; // in-image points used
};

// Robust camera-z depth range of 3D points projected into a view: the given
// quantiles of the in-image camera-z depths, expanded by marginFraction of
// the inter-quantile range on both sides. Returns sampleCount 0 when no
// point projects into the image.
[[nodiscard]] DepthRange depthRangeFromPoints(const Camera& camera,
                                              const std::vector<Vec3>& points,
                                              double lowQuantile = 0.05,
                                              double highQuantile = 0.95,
                                              double marginFraction = 0.1);

} // namespace arcmesh
