#include "nn/harness.h"
#include "nn/ops.h"
#include "nn/stereo_cost.h"
#include "nn/tensor.h"
#include "nn/warp.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using arcmesh::Camera;
using arcmesh::CameraModel;
using arcmesh::nn::CalibratedWarp;
using arcmesh::nn::PhotometricLoss;
using arcmesh::nn::Shape;
using arcmesh::nn::Tensor;
using arcmesh::nn::groupwiseCorrelation;
using arcmesh::nn::maskedRgbCharbonnier;
using arcmesh::nn::warpCalibrated;
using arcmesh::testkit::checkGradients;
using arcmesh::testkit::CounterRng;
using arcmesh::testkit::expectThrow;
using arcmesh::testkit::fillRandom;
using arcmesh::testkit::require;
using arcmesh::testkit::requireGradientBound;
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

void testGroupedCorrelationValues()
{
    // C = 4 on a 2x2 grid, two groups of two contiguous channels. With the warped
    // values below, group 0 is (r0 + r1) / 2 and group 1 is (3 * r2 - r3) / 2, both
    // exact in float, so the forward pass is pinned rather than compared.
    const Tensor reference = Tensor::fromData(Shape{4, 2, 2},
                                              {1.0f, 2.0f, 3.0f, 4.0f,    // r0
                                               5.0f, 6.0f, 7.0f, 8.0f,    // r1
                                               1.0f, 1.0f, 1.0f, 1.0f,    // r2
                                               2.0f, 2.0f, 2.0f, 2.0f});  // r3
    const CalibratedWarp warped{
        Tensor::fromData(Shape{4, 2, 2},
                         {1.0f, 1.0f, 1.0f, 1.0f,
                          1.0f, 1.0f, 1.0f, 1.0f,
                          3.0f, 3.0f, 3.0f, 3.0f,
                          -1.0f, -1.0f, -1.0f, -1.0f}),
        // Row-major 2x2 grid with the second pixel of the first row masked.
        Tensor::fromData(Shape{2, 2}, {1.0f, 0.0f, 1.0f, 1.0f})};

    const Tensor correlation = groupwiseCorrelation(reference, warped, 2);
    require(correlation.shape() == Shape{2, 2, 2}, "correlation is (groups, H, W)");
    const std::vector<float> expected{3.0f, 0.0f, 5.0f, 6.0f, 0.5f, 0.0f, 0.5f, 0.5f};
    for (std::int64_t index = 0; index < correlation.numel(); ++index) {
        const float actual = correlation.atLinear(index);
        const float wanted = expected[static_cast<std::size_t>(index)];
        require(actual == wanted, "entry " + std::to_string(index) + " is " +
                                      arcmesh::testkit::describe(actual) + ", expected " +
                                      arcmesh::testkit::describe(wanted));
    }
    // A masked location is exactly zero in every group, not a small value.
    require(correlation.atLinear(1) == 0.0f && correlation.atLinear(5) == 0.0f,
            "a masked pixel is exactly zero in every group");
}

void testMaskedRgbLoss()
{
    // Mask before arithmetic: the middle pixel's residual would overflow.
    constexpr auto maximum = std::numeric_limits<float>::max();
    Tensor reference = Tensor::fromData(Shape{3, 1, 3},
                                         {0.75f, maximum, -1.0f,
                                          0.75f, maximum, -1.0f,
                                          0.75f, maximum, -1.0f},
                                         true);
    CalibratedWarp warped{Tensor::fromData(Shape{3, 1, 3},
                                          {0.0f, -maximum, 0.0f,
                                           0.0f, -maximum, 0.0f,
                                           0.0f, -maximum, 0.0f}, true),
                          Tensor::fromData(Shape{1, 3}, {1.0f, 0.0f, 1.0f})};

    PhotometricLoss loss = maskedRgbCharbonnier(reference, warped);
    require(loss.validPixels == 2, "the denominator counts the two valid pixels, got " +
                                       std::to_string(loss.validPixels));
    const auto robust = [](double residual) {
        return std::sqrt(residual * residual + 1e-6) - 1e-3;
    };
    requireNear(loss.value.item(), 0.5 * (robust(0.75) + robust(-1.0)), 1e-6,
                "masked Charbonnier mean over two pixels and three channels");

    loss.value.backward();
    // Each of the six live residuals contributes 1/6 of r / sqrt(r^2 + eps^2).
    requireNear(reference.grad()[0], (0.75 / std::sqrt(0.75 * 0.75 + 1e-6)) / 6.0, 1e-6,
                "reference gradient at the first valid pixel");
    requireNear(reference.grad()[2], (-1.0 / std::sqrt(1.0 + 1e-6)) / 6.0, 1e-6,
                "reference gradient at the second valid pixel");
    for (std::int64_t channel = 0; channel < 3; ++channel) {
        const auto maskedIndex = static_cast<std::size_t>(channel * 3 + 1);
        require(reference.grad()[maskedIndex] == 0.0f,
                "the masked reference pixel receives exactly zero gradient");
        require(warped.values.grad()[maskedIndex] == 0.0f,
                "the masked warped pixel receives exactly zero gradient");
    }
}

void testJointGradientThroughFractionalDepth()
{
    // fx = 8 with a 1/16 and 1/32 relative translation: at z = 1 the sample sits at
    // u = x + 0.5 and v = y + 0.25, and the last column and row project outside the
    // source view. A 5e-3 depth step moves a sample by ~2.5e-3 px, far from both the
    // cell boundaries and the mask, so one central difference serves both cost
    // compositions through a known fractional depth change.
    const Camera reference = pinhole(4, 3, 8.0, 1.5, 0.75);
    Camera source = reference;
    source.worldToCamera.translation = {0.0625, 0.03125, 0.0};

    CounterRng rng(20250405);
    Tensor features = Tensor::zeros(Shape{3, 3, 4}, true);
    fillRandom(features, rng, -1.0f, 1.0f);
    Tensor depth = Tensor::full(Shape{3, 4}, 1.0f, true);

    const CalibratedWarp probe = warpCalibrated(features, depth, reference, source);
    const std::int64_t valid = maskedRgbCharbonnier(features, probe).validPixels;
    require(valid == 6, "the fixture must keep 6 of 12 pixels valid, got " + std::to_string(valid));

    const auto build = [&features, &depth, &reference, &source]() {
        const CalibratedWarp warp = warpCalibrated(features, depth, reference, source);
        const PhotometricLoss photometric = maskedRgbCharbonnier(features, warp);
        return arcmesh::nn::add(
            arcmesh::nn::sum(groupwiseCorrelation(features, warp, 1)), photometric.value);
    };
    const auto error = checkGradients({&features, &depth}, build, 5e-3f);
    requireGradientBound(error, 1e-2,
                         "stereo cost, correlation and photometric loss through the warp");
}

void testErrorPaths()
{
    const Tensor reference = Tensor::fromData(Shape{2, 1, 2}, {1.0f, 2.0f, 3.0f, 4.0f});
    const Tensor rgb = Tensor::fromData(Shape{3, 1, 2}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    const CalibratedWarp pair{Tensor::zeros(Shape{2, 1, 2}),
                              Tensor::fromData(Shape{1, 2}, {1.0f, 1.0f})};
    const CalibratedWarp rgbPair{Tensor::zeros(Shape{3, 1, 2}),
                                 Tensor::fromData(Shape{1, 2}, {1.0f, 1.0f})};

    expectThrow<std::invalid_argument>(
        [&] { return groupwiseCorrelation(reference, pair, 0); },
        "zero groups must be refused");
    expectThrow<std::invalid_argument>(
        [&] { return groupwiseCorrelation(reference, pair, -2); },
        "negative groups must be refused");
    expectThrow<std::invalid_argument>(
        [&] { return groupwiseCorrelation(reference, pair, 3); },
        "groups that do not divide C must be refused");
    expectThrow<std::invalid_argument>(
        [&] { return groupwiseCorrelation(Tensor::zeros(Shape{2, 2}), pair, 1); },
        "a rank-2 reference must be refused");
    expectThrow<std::invalid_argument>(
        [&] { return groupwiseCorrelation(Tensor::zeros(Shape{2, 2, 2}), pair, 1); },
        "reference and warped values must share a shape");
    expectThrow<std::invalid_argument>(
        [&] { return groupwiseCorrelation(rgb, pair, 1); },
        "a reference channel count that differs from the warped values must be refused");
    expectThrow<std::invalid_argument>(
        [&] { return groupwiseCorrelation(reference, CalibratedWarp{pair.values,
                                                                    Tensor::zeros(Shape{2, 2})},
                                          1); },
        "a mask that is not (H, W) must be refused");
    expectThrow<std::invalid_argument>(
        [&] { return groupwiseCorrelation(reference,
                                          CalibratedWarp{pair.values,
                                                         Tensor::full(Shape{1, 2}, 1.0f, true)},
                                          1); },
        "a mask that carries a gradient must be refused");
    expectThrow<std::invalid_argument>(
        [&] { return groupwiseCorrelation(reference,
                                          CalibratedWarp{pair.values,
                                                         Tensor::fromData(Shape{1, 2},
                                                                          {1.0f, 0.5f})},
                                          1); },
        "a fractional mask value must be refused");

    const CalibratedWarp empty{Tensor::zeros(Shape{2, 1, 2}), Tensor::zeros(Shape{1, 2})};
    const CalibratedWarp emptyRgb{Tensor::zeros(Shape{3, 1, 2}), Tensor::zeros(Shape{1, 2})};
    require(arcmesh::nn::sum(groupwiseCorrelation(reference, empty, 1)).item() == 0.0f,
            "an unsupported hypothesis has zero masked correlation");
    expectThrow<std::invalid_argument>(
        [&] { return maskedRgbCharbonnier(rgb, emptyRgb); },
        "an all-masked pair has no photometric loss to report");
    expectThrow<std::invalid_argument>(
        [&] { return maskedRgbCharbonnier(reference, pair); },
        "the colour loss needs 3 channels");
    expectThrow<std::invalid_argument>(
        [&] { return maskedRgbCharbonnier(Tensor::zeros(Shape{3, 2}), rgbPair); },
        "a rank-2 reference must be refused by the loss too");

    Tensor notFinite = Tensor::fromData(Shape{3, 1, 2}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    notFinite.atMutable({2, 0, 1}) = std::numeric_limits<float>::quiet_NaN();
    expectThrow<std::domain_error>([&] { return maskedRgbCharbonnier(notFinite, rgbPair); },
                                   "a non-finite reference must be refused");
    Tensor badMask = Tensor::fromData(Shape{1, 2}, {1.0f, 0.0f});
    badMask.atMutable({0, 1}) = std::numeric_limits<float>::infinity();
    expectThrow<std::domain_error>(
        [&] { return groupwiseCorrelation(reference, CalibratedWarp{pair.values, badMask}, 1); },
        "a non-finite mask must be refused");
}

} // namespace

namespace arcmesh::testkit {

void runStereoCostTests()
{
    testGroupedCorrelationValues();
    std::cout << "PASS grouped correlation values and exact mask\n";
    testMaskedRgbLoss();
    std::cout << "PASS masked Charbonnier value, denominator and zero masked gradients\n";
    testJointGradientThroughFractionalDepth();
    std::cout << "PASS both costs through a fractional calibrated depth change\n";
    testErrorPaths();
    std::cout << "PASS groups, shape, finiteness and empty-visibility error paths\n";
}

} // namespace arcmesh::testkit
