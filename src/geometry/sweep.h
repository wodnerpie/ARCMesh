#pragma once

#include "geometry/camera.h"

#include <cstddef>
#include <cstdint>
#include <string>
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
    // Opt-in low-texture experiment: retry a flat reference patch with a wider context.
    // Default off keeps the historical hard flat-patch rejection and the certified baseline.
    bool widePatchFallback = false;
    bool occlusionCheck = true;
    double occlusionMargin = 0.02;     // relative margin of the occlusion depth test
    // Robust multi-source aggregation: when > 1, a hypothesis cost is the
    // mean of the smallest `bestSources` per-source costs instead of the
    // mean over every supporting source, so occluded/outlier sources that
    // the occlusion test did not reject cannot dilute a correct match.
    // 0 (default) preserves the historical mean over all supporting sources.
    std::uint32_t bestSources = 0;
    // Plane-hypothesis facing check (scorePlaneHypothesis only): reject a
    // source when the hypothesis plane's outward normal faces away from
    // the source centre at any patch offset. This is the hypothesis's own
    // self-visibility test — a front-facing surface element cannot be seen
    // by a camera it faces away from — and needs no depth maps. The plane
    // normal convention is n . X = d in the reference frame with n pointing
    // from the reference camera into the scene, so outward is -n. Default
    // false preserves the historical scoring exactly.
    bool planeFacingCheck = false;
};

struct SweepStats {
    std::size_t pixelCount = 0;
    std::size_t validCount = 0;
    std::size_t flatCount = 0;
    std::size_t widePatchCount = 0; // flat patches retried with a wider context window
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

// CPU scalar plane sweep for two or three calibrated views. Each hypothesis
// is the fronto-parallel plane at that camera-z depth: every patch offset is
// unprojected on the plane and projected into every source view (the
// plane-induced homography, as in scorePlaneHypothesis with n = +z), then
// scored with patch ZNCC on linear-light luminance. Planes are sampled
// uniformly in inverse depth over [1/maxDepth, 1/minDepth]; the reported
// depth is the reference camera-z of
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

// Scores one fronto-parallel camera-z depth hypothesis at the patch pixel:
// the centre pixel is unprojected at `depth` and projected into every source
// view for the occlusion test, and each patch offset is unprojected on the
// same fronto-parallel plane (camera-z = `depth` along its own ray) and
// projected into the source at its own warped position, then scored with
// patch ZNCC using the same rules as the sweep (sample bounds with the
// 1e-4 px edge clamp, source patch flatness, occlusion map at the centre).
// Only patchRadius, flatVarianceEpsilon, occlusionCheck and
// occlusionMargin of `options` are used.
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
// d, giving the same warped sampling as scoreDepthHypothesis (but this
// scorer tests occlusion at every offset, where that one tests the centre).
// A source is skipped when any
// offset is non-positive-z, out of bounds, occluded, or leaves the image, or
// when the source patch is flat; the cost is the mean (1 - NCC) over the
// remaining sources.
[[nodiscard]] HypothesisScore scorePlaneHypothesis(const Camera& reference,
                                                   const ReferencePatch& patch,
                                                   const std::vector<SweepSourceView>& sources,
                                                   const SweepOptions& options,
                                                   const Vec3& normal, double d,
                                                   bool trimWorstSource = false,
                                                   std::uint32_t bestSources = 0);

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

// Per-view summary of finite, positive, in-image sparse depths. The 5/95
// quintiles are the robust per-view core; the median and the min/max are
// diagnostics. `samples` is the number of values admitted to the summary.
struct DepthSummary {
    std::size_t samples = 0;
    double minDepth = 0.0;
    double maxDepth = 0.0;
    double q05 = 0.0;
    double q25 = 0.0;
    double q50 = 0.0;
    double q75 = 0.0;
    double q95 = 0.0;
};

[[nodiscard]] DepthSummary summarizeDepths(std::vector<double> depths);

// Policy constants for the W30 robust sparse-depth range. They are statistical
// conventions, frozen before evaluation, not per-scene thresholds:
//  - each admitted view contributes its 5/95 depth quintiles;
//  - the cross-view q05 and q95 pools are filtered with the Tukey far-out
//    fence (Q1 - 3 IQR .. Q3 + 3 IQR), so a minority of views whose sparse
//    structure contains a near-degenerate far (or near) tail cannot set the
//    global bounds, while ordinary view-to-view variation survives;
//  - the global core is [min retained q05, max retained q95], expanded by
//    10% of its span;
//  - a view's range is its own q05/q95 clamped to the global core, expanded
//    by 10% of its own span, and then clamped to the global range; if fewer
//    than minimumViewSamples or minimumCoverage of its samples survive, the
//    view falls back to the global range.
// Fewer than minimumGlobalViews admitted views, an empty fence result, or a
// degenerate range is a documented weak-consensus fallback to the median
// quintiles (and union when that is degenerate).
struct DepthConsensusOptions {
    double lowQuantile = 0.05;
    double highQuantile = 0.95;
    double marginFraction = 0.10;
    double fenceIqrMultiplier = 3.0; // Tukey far-out fence
    std::size_t minimumViewSamples = 8;
    std::size_t minimumGlobalViews = 3;
    double minimumCoverage = 0.10;
};

struct DepthConsensus {
    bool weak = false; // true when a documented fallback produced the bounds
    std::size_t admittedViews = 0;
    std::size_t viewsWithSamples = 0;
    std::size_t retainedLowViews = 0;
    std::size_t retainedHighViews = 0;
    double globalCoreMin = 0.0;
    double globalCoreMax = 0.0;
    double globalMin = 0.0;
    double globalMax = 0.0;
    std::string fallback; // empty when the normal consensus path succeeded
};

[[nodiscard]] DepthConsensus depthConsensus(const std::vector<DepthSummary>& summaries,
                                            const DepthConsensusOptions& options = {});

struct RobustViewRange {
    DepthRange range; // final [min, max] used by the sweep
    double coreMin = 0.0;
    double coreMax = 0.0;
    std::size_t used = 0;
    std::size_t rejectedOutside = 0;
    double coverage = 0.0;
    bool globalFallback = false; // true when the view used the global range
};

// Clamp one view's 5/95 summary to the cross-view consensus. `depths` must be
// the same finite positive in-image samples the summary came from.
[[nodiscard]] RobustViewRange robustViewRange(const std::vector<double>& depths,
                                              const DepthSummary& summary,
                                              const DepthConsensus& consensus,
                                              const DepthConsensusOptions& options = {});

} // namespace arcmesh
