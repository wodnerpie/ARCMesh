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
