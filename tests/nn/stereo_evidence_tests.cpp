#include "nn/harness.h"
#include "nn/stereo_evidence.h"
#include "nn/tensor.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using arcmesh::Camera;
using arcmesh::CameraModel;
using arcmesh::nn::Shape;
using arcmesh::nn::Tensor;
using arcmesh::nn::buildStereoEvidence;
using arcmesh::testkit::CounterRng;
using arcmesh::testkit::describe;
using arcmesh::testkit::expectThrow;
using arcmesh::testkit::fillRandom;
using arcmesh::testkit::require;
using arcmesh::testkit::requireNear;

// A camera with square pixels and the given principal point, pose at the origin.
[[nodiscard]] Camera pinhole(std::uint32_t width, std::uint32_t height, double focal,
                             double centerX, double centerY)
{
    Camera camera;
    camera.width = width;
    camera.height = height;
    camera.intrinsics.model = CameraModel::pinhole;
    camera.intrinsics.fx = focal;
    camera.intrinsics.fy = focal;
    camera.intrinsics.cx = centerX;
    camera.intrinsics.cy = centerY;
    return camera;
}

// ---- the analytic pair ----
//
// A quadratic ramp and its copy shifted right by the middle hypothesis' disparity. At
// the middle hypothesis (the initial depth itself) a reference pixel lands on a source
// pixel that holds its value bit for bit, so that cost plane is exactly zero; the two
// other hypotheses move the sample by +-0.32 px and the ramp's convexity makes their
// per-pixel and average costs strictly ordered.

constexpr float kAmplitudes[3] = {1.0f, 0.8f, 0.6f};

// a * (d^2 + 3y) / 64 at integer offset d along x. Both images are filled through this
// one expression, so a reference pixel and its exact source partner cannot differ by a
// rounding step.
[[nodiscard]] float rampIntensity(float amplitude, std::int64_t offset, std::int64_t row)
{
    return amplitude * static_cast<float>(offset * offset + 3 * row) / 64.0f;
}

struct AnalyticPair {
    Tensor reference; // (3, 4, 6)
    Tensor source;    // (3, 4, 12): the reference ramp shifted right by four pixels
    Tensor depth;     // (4, 6), every pixel at camera-z 1
    Camera referenceCamera;
    Camera sourceCamera;
};

[[nodiscard]] AnalyticPair makeAnalyticPair()
{
    constexpr std::int64_t referenceHeight = 4;
    constexpr std::int64_t referenceWidth = 6;
    constexpr std::int64_t sourceWidth = 12;
    AnalyticPair pair;
    pair.referenceCamera = pinhole(6, 4, 8.0, 2.5, 1.5);
    // Equal principal points keep the disparity independent of the centre: the source
    // sample of reference pixel x sits at x + f * baseline / depth = x + 4 / depth.
    pair.sourceCamera = pinhole(12, 4, 8.0, 2.5, 1.5);
    pair.sourceCamera.worldToCamera.translation = {0.5, 0.0, 0.0};

    std::vector<float> referenceValues(
        static_cast<std::size_t>(3 * referenceHeight * referenceWidth));
    std::vector<float> sourceValues(static_cast<std::size_t>(3 * referenceHeight * sourceWidth));
    for (std::int64_t channel = 0; channel < 3; ++channel) {
        for (std::int64_t y = 0; y < referenceHeight; ++y) {
            for (std::int64_t x = 0; x < referenceWidth; ++x) {
                referenceValues[static_cast<std::size_t>((channel * referenceHeight + y) *
                                                         referenceWidth + x)] =
                    rampIntensity(kAmplitudes[channel], x, y);
            }
            for (std::int64_t u = 0; u < sourceWidth; ++u) {
                sourceValues[static_cast<std::size_t>((channel * referenceHeight + y) *
                                                      sourceWidth + u)] =
                    rampIntensity(kAmplitudes[channel], u - 4, y);
            }
        }
    }
    // The fixture obeys the value contract the builder checks: every sample is finite RGB
    // in [0, 1]. The ramp peaks at (49 + 9) / 64 = 0.90625 on the source grid.
    for (const float value : referenceValues) {
        require(value >= 0.0f && value <= 1.0f, "the analytic reference ramp stays in [0, 1]");
    }
    for (const float value : sourceValues) {
        require(value >= 0.0f && value <= 1.0f, "the analytic source ramp stays in [0, 1]");
    }
    // Autograd leaves on purpose: the evidence has to come back detached anyway.
    pair.reference = Tensor::fromData(Shape{3, referenceHeight, referenceWidth},
                                      std::move(referenceValues), true);
    pair.source =
        Tensor::fromData(Shape{3, referenceHeight, sourceWidth}, std::move(sourceValues), true);
    pair.depth = Tensor::full(Shape{referenceHeight, referenceWidth}, 1.0f, true);
    return pair;
}

// The fixture's own geometry, in double: hypothesis `scale` puts the sample at
// x + 4 * scale pixels, and the value there is the bilinear interpolant of the analytic
// ramp. No call into the warp or the builder, so this is an independent derivation of
// the number the code has to produce.
[[nodiscard]] double expectedCost(std::int64_t x, std::int64_t y, double scale)
{
    const double sample = static_cast<double>(x) + 4.0 * scale;
    const auto cell = static_cast<std::int64_t>(std::floor(sample));
    const double fraction = sample - static_cast<double>(cell);
    const auto intensity = [y](double amplitude, std::int64_t offset) {
        return amplitude * static_cast<double>(offset * offset + 3 * y) / 64.0;
    };
    double total = 0.0;
    for (int channel = 0; channel < 3; ++channel) {
        const double amplitude = static_cast<double>(kAmplitudes[channel]);
        // Source pixel u holds the ramp at offset u - 4, which is what cell - 4 and
        // cell + 1 - 4 name below.
        const double warped = (1.0 - fraction) * intensity(amplitude, cell - 4) +
                              fraction * intensity(amplitude, cell + 1 - 4);
        total += std::fabs(intensity(amplitude, x) - warped);
    }
    return total / 3.0;
}

void testAnalyticFractionalShift()
{
    const AnalyticPair pair = makeAnalyticPair();
    Tensor evidence = buildStereoEvidence(pair.reference, pair.source, pair.depth,
                                          pair.referenceCamera, pair.sourceCamera);

    require(evidence.shape() == Shape{6, 4, 6}, "evidence is (6, H, W) on the reference grid");
    require(!evidence.requiresGrad(), "evidence is detached even when the inputs are not");
    require(!evidence.hasGrad(), "a detached result carries no gradient");
    // Only a leaf may be written, so this is the leaf check as well.
    evidence.atMutableLinear(0) = evidence.atLinear(0);
    require(!pair.reference.hasGrad() && !pair.source.hasGrad() && !pair.depth.hasGrad(),
            "the builder records no gradient on its inputs");

    constexpr std::int64_t grid = 4 * 6;
    for (std::int64_t pixel = 0; pixel < grid; ++pixel) {
        const float middle = evidence.data()[grid + pixel];
        require(middle == 0.0f, "the middle hypothesis is an exact match at pixel " +
                                    std::to_string(pixel) + ", got " + describe(middle));
    }

    double measured[3] = {0.0, 0.0, 0.0};
    double analytic[3] = {0.0, 0.0, 0.0};
    for (std::int64_t hypothesis = 0; hypothesis < 3; ++hypothesis) {
        const double scale = static_cast<double>(arcmesh::nn::kInverseDepthScales[hypothesis]);
        const float* cost = evidence.data() + hypothesis * grid;
        const float* support = evidence.data() + (3 + hypothesis) * grid;
        for (std::int64_t y = 0; y < 4; ++y) {
            for (std::int64_t x = 0; x < 6; ++x) {
                const std::int64_t pixel = y * 6 + x;
                const std::string where = "hypothesis " + std::to_string(hypothesis) + " at (" +
                                          std::to_string(x) + ", " + std::to_string(y) + ")";
                require(support[pixel] == 1.0f, "the analytic pair is fully supported: " + where);
                requireNear(cost[pixel], expectedCost(x, y, scale), 1e-6,
                            "mean absolute channel difference at " + where);
                measured[hypothesis] += static_cast<double>(cost[pixel]);
                analytic[hypothesis] += expectedCost(x, y, scale);
            }
        }
        measured[hypothesis] /= static_cast<double>(grid);
        analytic[hypothesis] /= static_cast<double>(grid);
        requireNear(measured[hypothesis], analytic[hypothesis], 1e-6,
                    "mean cost of hypothesis " + std::to_string(hypothesis));
    }
    require(measured[1] < measured[0] && measured[0] < measured[2],
            "the middle hypothesis is the cheapest and the far/near ones are ordered, got " +
                std::to_string(measured[0]) + ", " + std::to_string(measured[1]) + ", " +
                std::to_string(measured[2]));
    std::cout << "      analytic mean cost far / middle / near: " << measured[0] << " / "
              << measured[1] << " / " << measured[2] << '\n';
}

void testMissingDepthAndBoundaries()
{
    // 5x3 reference and a 12x3 source: the evidence follows the reference grid, which is
    // smaller than the source one.
    const Camera reference = pinhole(5, 3, 8.0, 2.0, 1.0);
    Camera source = pinhole(12, 3, 8.0, 2.0, 1.0);
    source.worldToCamera.translation = {0.5, 0.0, 0.0};

    CounterRng rng(20250607);
    Tensor referenceRgb = Tensor::zeros(Shape{3, 3, 5});
    fillRandom(referenceRgb, rng, 0.0f, 1.0f);
    Tensor sourceRgb = Tensor::zeros(Shape{3, 3, 12});
    fillRandom(sourceRgb, rng, 0.0f, 1.0f);

    Tensor depth = Tensor::full(Shape{3, 5}, 1.0f);
    for (std::int64_t y = 0; y < 3; ++y) {
        depth.atMutable({y, 2}) = 0.0f; // missing classical depth, a whole column
    }
    depth.atMutable({0, 4}) = 0.5 * arcmesh::minimumCameraDepth; // under the project floor
    depth.atMutable({1, 3}) = 0.02f; // near field: projects out of the source view

    const Tensor evidence =
        buildStereoEvidence(referenceRgb, sourceRgb, depth, reference, source);
    require(evidence.shape() == Shape{6, 3, 5}, "evidence follows the reference grid");

    const auto supported = [](std::int64_t y, std::int64_t x) {
        if (x == 2) {
            return false; // zero depth: missing everywhere
        }
        if (y == 0 && x == 4) {
            return false; // 5e-7 is below the depth the camera can project
        }
        if (y == 1 && x == 3) {
            return false; // 0.02 projects far outside the source image
        }
        return true;
    };

    constexpr std::int64_t grid = 3 * 5;
    for (std::int64_t hypothesis = 0; hypothesis < 3; ++hypothesis) {
        const float* cost = evidence.data() + hypothesis * grid;
        const float* support = evidence.data() + (3 + hypothesis) * grid;
        for (std::int64_t y = 0; y < 3; ++y) {
            for (std::int64_t x = 0; x < 5; ++x) {
                const std::int64_t pixel = y * 5 + x;
                const std::string where = "hypothesis " + std::to_string(hypothesis) + " at (" +
                                          std::to_string(x) + ", " + std::to_string(y) + ")";
                if (supported(y, x)) {
                    require(support[pixel] == 1.0f, "this pixel has a sample: " + where);
                    require(cost[pixel] > 0.0f,
                            "a sampled random pair costs more than zero: " + where);
                } else {
                    require(support[pixel] == 0.0f, "no sample means zero support: " + where);
                    require(cost[pixel] == 0.0f, "no sample means an exactly zero cost: " + where);
                }
            }
        }
    }

    // The boundary either side of the missing column, and the same support under every
    // hypothesis, so the refiner reads one hole rather than three different ones.
    for (std::int64_t y = 0; y < 3; ++y) {
        require(evidence.at({3, y, 1}) == 1.0f,
                "the column left of the missing depth keeps support");
    }
    require(evidence.at({3, 0, 3}) == 1.0f && evidence.at({3, 2, 3}) == 1.0f,
            "the column right of the missing depth keeps support where the depth projects");
    for (std::int64_t pixel = 0; pixel < grid; ++pixel) {
        require(evidence.data()[3 * grid + pixel] == evidence.data()[4 * grid + pixel] &&
                    evidence.data()[4 * grid + pixel] == evidence.data()[5 * grid + pixel],
                "every hypothesis reports the same support at pixel " + std::to_string(pixel));
    }
}

void testArgumentChecks()
{
    const Camera reference = pinhole(5, 3, 8.0, 2.0, 1.0);
    Camera source = pinhole(12, 3, 8.0, 2.0, 1.0);
    source.worldToCamera.translation = {0.5, 0.0, 0.0};
    const Tensor referenceRgb = Tensor::zeros(Shape{3, 3, 5});
    const Tensor sourceRgb = Tensor::zeros(Shape{3, 3, 12});
    const Tensor depth = Tensor::full(Shape{3, 5}, 1.0f);
    const auto build = [&reference, &source](const Tensor& referenceImage,
                                             const Tensor& sourceImage, const Tensor& depthMap) {
        return buildStereoEvidence(referenceImage, sourceImage, depthMap, reference, source);
    };

    // The refiner's window is inclusive at 32 and closed at 33.
    const Camera wide = pinhole(32, 32, 16.0, 15.5, 15.5);
    const Tensor wideRgb = Tensor::zeros(Shape{3, 32, 32});
    const Tensor wideDepth = Tensor::full(Shape{32, 32}, 1.0f);
    require(buildStereoEvidence(wideRgb, wideRgb, wideDepth, wide, wide).shape() ==
                Shape{6, 32, 32},
            "a 32x32 reference grid is accepted");
    const Camera huge = pinhole(33, 33, 16.0, 16.0, 16.0);
    expectThrow<std::invalid_argument>(
        [&wide, &huge] {
            return buildStereoEvidence(Tensor::zeros(Shape{3, 33, 33}),
                                       Tensor::zeros(Shape{3, 33, 33}),
                                       Tensor::full(Shape{33, 33}, 1.0f), huge, wide);
        },
        "a 33x33 reference grid is refused");

    expectThrow<std::invalid_argument>(
        [&build, &sourceRgb, &depth] {
            return build(Tensor::zeros(Shape{3, 5}), sourceRgb, depth);
        },
        "a rank-2 reference image must be refused");
    expectThrow<std::invalid_argument>(
        [&build, &sourceRgb, &depth] { return build(Tensor{}, sourceRgb, depth); },
        "an undefined reference image must be refused");
    expectThrow<std::invalid_argument>(
        [&build, &sourceRgb, &depth] {
            return build(Tensor::zeros(Shape{4, 3, 5}), sourceRgb, depth);
        },
        "a four-channel reference image must be refused");
    expectThrow<std::invalid_argument>(
        [&build, &referenceRgb, &depth] {
            return build(referenceRgb, Tensor::zeros(Shape{2, 3, 12}), depth);
        },
        "a source image without three channels must be refused");
    expectThrow<std::invalid_argument>(
        [&build, &referenceRgb, &depth] {
            return build(referenceRgb, Tensor::zeros(Shape{3, 3, 10}), depth);
        },
        "a source grid that disagrees with the source camera must be refused, by the warp");
    expectThrow<std::invalid_argument>(
        [&build, &referenceRgb, &sourceRgb] {
            return build(referenceRgb, sourceRgb, Tensor::full(Shape{5, 3}, 1.0f));
        },
        "a transposed depth grid must be refused");
    expectThrow<std::invalid_argument>(
        [&build, &referenceRgb, &sourceRgb] {
            return build(referenceRgb, sourceRgb, Tensor::full(Shape{1, 3, 5}, 1.0f));
        },
        "a rank-3 depth map must be refused");
    expectThrow<std::invalid_argument>(
        [&build, &referenceRgb, &sourceRgb, &depth, &source] {
            return buildStereoEvidence(referenceRgb, sourceRgb, depth,
                                       pinhole(6, 3, 8.0, 2.0, 1.0), source);
        },
        "a depth grid that disagrees with the reference camera must be refused, by the warp");

    Tensor negative = Tensor::full(Shape{3, 5}, 1.0f);
    negative.atMutable({2, 4}) = -0.25f;
    expectThrow<std::invalid_argument>(
        [&build, &referenceRgb, &sourceRgb, &negative] {
            return build(referenceRgb, sourceRgb, negative);
        },
        "a negative depth is not a missing depth and must be refused");

    Tensor notFinite = Tensor::full(Shape{3, 5}, 1.0f);
    notFinite.atMutable({0, 0}) = std::numeric_limits<float>::quiet_NaN();
    expectThrow<std::domain_error>(
        [&build, &referenceRgb, &sourceRgb, &notFinite] {
            return build(referenceRgb, sourceRgb, notFinite);
        },
        "a NaN depth must be refused");
    notFinite.atMutable({0, 0}) = -std::numeric_limits<float>::infinity();
    expectThrow<std::domain_error>(
        [&build, &referenceRgb, &sourceRgb, &notFinite] {
            return build(referenceRgb, sourceRgb, notFinite);
        },
        "a negative infinity depth is a domain error, not a sign error");
    notFinite.atMutable({0, 0}) = std::numeric_limits<float>::infinity();
    expectThrow<std::domain_error>(
        [&build, &referenceRgb, &sourceRgb, &notFinite] {
            return build(referenceRgb, sourceRgb, notFinite);
        },
        "a positive infinity depth must be refused");

    Tensor badReference = Tensor::zeros(Shape{3, 3, 5});
    badReference.atMutable({1, 2, 3}) = std::numeric_limits<float>::quiet_NaN();
    expectThrow<std::domain_error>(
        [&build, &sourceRgb, &depth, &badReference] {
            return build(badReference, sourceRgb, depth);
        },
        "the reference image's finiteness is checked against its value contract");
    Tensor badSource = Tensor::zeros(Shape{3, 3, 12});
    badSource.atMutable({0, 1, 1}) = std::numeric_limits<float>::quiet_NaN();
    expectThrow<std::domain_error>(
        [&build, &referenceRgb, &depth, &badSource] {
            return build(referenceRgb, badSource, depth);
        },
        "the source image's finiteness is checked against the same contract");
}

void testRgbRangeBoundary()
{
    // The value contract is closed at both ends, refused one representable step outside
    // it, and applies to either image rather than only the reference one.
    const Camera reference = pinhole(5, 3, 8.0, 2.0, 1.0);
    Camera source = pinhole(12, 3, 8.0, 2.0, 1.0);
    source.worldToCamera.translation = {0.5, 0.0, 0.0};
    const Tensor depth = Tensor::full(Shape{3, 5}, 1.0f);
    const auto build = [&reference, &source, &depth](const Tensor& referenceImage,
                                                     const Tensor& sourceImage) {
        return buildStereoEvidence(referenceImage, sourceImage, depth, reference, source);
    };

    // 0 and 1 are values, so an image holding both ends still builds.
    Tensor endsReference = Tensor::zeros(Shape{3, 3, 5});
    endsReference.atMutable({0, 0, 0}) = 1.0f;
    endsReference.atMutable({2, 2, 4}) = 0.0f;
    Tensor endsSource = Tensor::zeros(Shape{3, 3, 12});
    endsSource.atMutable({1, 2, 7}) = 1.0f;
    require(build(endsReference, endsSource).shape() == Shape{6, 3, 5},
            "0 and 1 are in-range RGB values on both images");

    Tensor bright = Tensor::zeros(Shape{3, 3, 12});
    bright.atMutable({1, 1, 6}) = std::nextafter(1.0f, 2.0f);
    expectThrow<std::invalid_argument>(
        [&build, &endsReference, &bright] { return build(endsReference, bright); },
        "a source value one step above 1 must be refused");
    Tensor dark = Tensor::zeros(Shape{3, 3, 5});
    dark.atMutable({0, 2, 3}) = -1.0e-3f;
    expectThrow<std::invalid_argument>(
        [&build, &dark, &endsSource] { return build(dark, endsSource); },
        "a reference value below 0 must be refused");
}

} // namespace

namespace arcmesh::testkit {

void runStereoEvidenceTests()
{
    testAnalyticFractionalShift();
    std::cout << "PASS analytic fractional shift: exact middle hypothesis, ordered costs\n";
    testMissingDepthAndBoundaries();
    std::cout << "PASS missing depth, floor and near-field boundaries keep an exactly zero cost\n";
    testArgumentChecks();
    std::cout << "PASS extents, shapes, depth sign and non-finite value paths\n";
    testRgbRangeBoundary();
    std::cout << "PASS RGB range boundary incl. one step outside it on either image\n";
}

} // namespace arcmesh::testkit
