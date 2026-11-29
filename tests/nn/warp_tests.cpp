#include "nn/harness.h"
#include "nn/ops.h"
#include "nn/tensor.h"
#include "nn/warp.h"

#include <cmath>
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
using arcmesh::nn::Shape;
using arcmesh::nn::Tensor;
using arcmesh::nn::warpCalibrated;
using arcmesh::testkit::checkGradients;
using arcmesh::testkit::CounterRng;
using arcmesh::testkit::expectThrow;
using arcmesh::testkit::fillRandom;
using arcmesh::testkit::require;
using arcmesh::testkit::requireGradientBound;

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

// A camera with the distortion the stereo network has to survive, pose at the
// origin. Small images keep the fixture cheap and the mask readable.
[[nodiscard]] Camera distorted(std::uint32_t width, std::uint32_t height)
{
    Camera camera;
    camera.width = width;
    camera.height = height;
    camera.intrinsics.model = CameraModel::radialTangential;
    camera.intrinsics.fx = 9.0;
    camera.intrinsics.fy = 8.0;
    camera.intrinsics.cx = 3.0;
    camera.intrinsics.cy = 2.0;
    camera.intrinsics.k1 = -0.12;
    camera.intrinsics.k2 = 0.04;
    camera.intrinsics.p1 = 0.0006;
    camera.intrinsics.p2 = -0.0005;
    camera.intrinsics.k3 = -0.01;
    return camera;
}

void testIdentityAndCollapsedBorder()
{
    // fx = 4 and a half-integer principal point make u = x and v = y exactly in
    // double, so the identity warp can be pinned bit-for-bit rather than "near".
    const Camera camera = pinhole(5, 4, 4.0, 2.0, 1.5);
    Tensor features = Tensor::zeros(Shape{2, 4, 5});
    for (std::int64_t channel = 0; channel < 2; ++channel) {
        for (std::int64_t y = 0; y < 4; ++y) {
            for (std::int64_t x = 0; x < 5; ++x) {
                features.atMutable({channel, y, x}) =
                    static_cast<float>(100 * channel + 10 * y + x) + 0.25f;
            }
        }
    }
    const Tensor depth = Tensor::full(Shape{4, 5}, 1.0f);
    const CalibratedWarp warp = warpCalibrated(features, depth, camera, camera);

    require(warp.values.shape() == Shape{2, 4, 5}, "identity warp keeps the reference shape");
    require(warp.valid.shape() == Shape{4, 5}, "identity mask keeps the reference shape");
    require(!warp.valid.requiresGrad(), "the mask is detached");
    require(!warp.values.requiresGrad(), "an inference warp carries no graph");
    for (std::int64_t channel = 0; channel < 2; ++channel) {
        for (std::int64_t y = 0; y < 4; ++y) {
            for (std::int64_t x = 0; x < 5; ++x) {
                require(warp.valid.at({y, x}) == 1.0f,
                        "identity warp is valid at every pixel");
                require(warp.values.at({channel, y, x}) == features.at({channel, y, x}),
                        "identity warp returns the source value exactly, including the "
                        "collapsed last row and column");
            }
        }
    }

    // A 1x1 feature map: both bilinear neighbours collapse onto the same cell, so
    // the clamp has to reproduce that value instead of reading past the image.
    const Camera single = pinhole(1, 1, 2.0, 0.0, 0.0);
    const CalibratedWarp collapsed = warpCalibrated(
        Tensor::fromData(Shape{1, 1, 1}, {0.375f}), Tensor::full(Shape{1, 1}, 1.0f),
        single, single);
    require(collapsed.valid.at({0, 0}) == 1.0f, "1x1 warp is valid");
    require(collapsed.values.at({0, 0, 0}) == 0.375f, "1x1 warp reproduces its single pixel");
}

void testTranslatedFractionalSample()
{
    // fx = 8 and a 1/16 relative translation give u = x + 0.5 exactly at z = 1, so
    // the sample is the exact mean of the two horizontal neighbours and the last
    // column falls outside the inclusive centre range.
    const Camera reference = pinhole(4, 3, 8.0, 1.5, 1.0);
    Camera source = reference;
    source.worldToCamera.translation = {0.0625, 0.0, 0.0};

    Tensor features = Tensor::zeros(Shape{2, 3, 4});
    for (std::int64_t channel = 0; channel < 2; ++channel) {
        for (std::int64_t y = 0; y < 3; ++y) {
            for (std::int64_t x = 0; x < 4; ++x) {
                features.atMutable({channel, y, x}) =
                    static_cast<float>(2 * x + 4 * y + 8 * channel);
            }
        }
    }
    const Tensor depth = Tensor::full(Shape{3, 4}, 1.0f, true);
    const CalibratedWarp warp = warpCalibrated(features, depth, reference, source);

    for (std::int64_t y = 0; y < 3; ++y) {
        for (std::int64_t x = 0; x < 4; ++x) {
            const bool outside = x == 3;
            require(warp.valid.at({y, x}) == (outside ? 0.0f : 1.0f),
                    "the half-pixel shift masks exactly the last column");
            for (std::int64_t channel = 0; channel < 2; ++channel) {
                // Mean of 2x + 4y + 8c and 2(x+1) + 4y + 8c, an exact integer.
                const float expected = static_cast<float>(2 * x + 1 + 4 * y + 8 * channel);
                const float actual = warp.values.at({channel, y, x});
                if (outside) {
                    require(actual == 0.0f, "a masked pixel is exactly zero");
                } else {
                    require(actual == expected, "the half-pixel sample is the exact mean");
                }
            }
        }
    }
    arcmesh::nn::sum(warp.values).backward();
    require(!features.hasGrad(), "fixed source features do not receive gradients");
    for (std::int64_t pixel = 0; pixel < depth.numel(); ++pixel) {
        // Each of the two channels has dS/du = 2 and du/dz = -0.5.
        require(depth.grad()[pixel] == (pixel % 4 == 3 ? 0.0f : -2.0f),
                "analytic depth gradient under the known translation");
    }
}

void testMaskedPixelsCarryNoGradient()
{
    // The same half-pixel shift puts the last column outside the source view; a zero
    // and a negative depth are rejected by the depth gate. A loss that weights only
    // those five pixels is exactly zero and every gradient must stay exactly zero,
    // even though the warp receives a non-zero gradient at each of them.
    const Camera reference = pinhole(4, 3, 8.0, 1.5, 1.0);
    Camera source = reference;
    source.worldToCamera.translation = {0.0625, 0.0, 0.0};

    Tensor features = Tensor::zeros(Shape{1, 3, 4}, true);
    for (std::int64_t y = 0; y < 3; ++y) {
        for (std::int64_t x = 0; x < 4; ++x) {
            features.atMutable({0, y, x}) = static_cast<float>(x + 10 * y);
        }
    }
    Tensor depth = Tensor::full(Shape{3, 4}, 1.0f, true);
    depth.atMutable({0, 0}) = 0.0f;
    depth.atMutable({1, 1}) = -2.0f;

    const CalibratedWarp warp = warpCalibrated(features, depth, reference, source);
    std::vector<float> weightValues(12, 0.0f);
    std::int64_t masked = 0;
    for (std::int64_t y = 0; y < 3; ++y) {
        for (std::int64_t x = 0; x < 4; ++x) {
            const float flag = warp.valid.at({y, x});
            require(flag == 0.0f || flag == 1.0f, "the mask is exactly 0 or 1");
            if (flag == 0.0f) {
                require(warp.values.at({0, y, x}) == 0.0f,
                        "a masked pixel is exactly zero");
                weightValues[static_cast<std::size_t>(y * 4 + x)] = 1.0f;
                ++masked;
            }
        }
    }
    require(masked == 5, "the fixture masks the last column and the two bad depths, got " +
                             std::to_string(masked));

    const Tensor weights = Tensor::fromData(Shape{3, 4}, weightValues);
    Tensor loss = arcmesh::nn::sum(arcmesh::nn::mul(warp.values, weights));
    loss.backward();

    require(loss.item() == 0.0f, "a loss over masked pixels is exactly zero");
    require(features.hasGrad() && depth.hasGrad(), "both leaves hold a gradient buffer");
    for (const float value : features.grad()) {
        require(value == 0.0f, "a masked pixel adds exactly zero to the feature gradient");
    }
    for (const float value : depth.grad()) {
        require(value == 0.0f, "a masked pixel adds exactly zero to the depth gradient");
    }
}

struct Sample {
    bool valid = false;
    double u = 0.0;
    double v = 0.0;
};

// The pixel geometry restated with the public camera API, so the gradient fixture
// does not reuse the op's own loop to decide where it is safe to difference.
[[nodiscard]] Sample warpPoint(const Camera& reference, const Camera& source, std::int64_t x,
                               std::int64_t y, double depth)
{
    Sample sample;
    const auto world = arcmesh::unproject(reference, static_cast<double>(x), static_cast<double>(y), depth);
    if (!world.valid) {
        return sample;
    }
    const auto projected = arcmesh::project(source, world.world);
    if (!projected.valid || !arcmesh::inImage(source, projected.u, projected.v)) {
        return sample;
    }
    sample.valid = true;
    sample.u = projected.u;
    sample.v = projected.v;
    return sample;
}

// A central difference needs a sample that stays inside one bilinear cell and inside
// the mask while z moves by the step. Keeping 0.05 of a cell and 0.1 px from the
// borders leaves ample room: on this fixture a 5e-3 depth step moves a pixel by
// about 1e-3 px.
[[nodiscard]] bool isStableInterior(const Sample& sample, std::int64_t width,
                                    std::int64_t height)
{
    if (!sample.valid) {
        return false;
    }
    const double fx = sample.u - std::floor(sample.u);
    const double fy = sample.v - std::floor(sample.v);
    return sample.u >= 0.1 && sample.v >= 0.1 &&
           sample.u <= static_cast<double>(width) - 1.1 &&
           sample.v <= static_cast<double>(height) - 1.1 && fx >= 0.05 && fx <= 0.95 &&
           fy >= 0.05 && fy <= 0.95;
}

void testDistortedGradientCheck()
{
    const Camera reference = distorted(7, 5);
    Camera source = reference;
    source.worldToCamera = arcmesh::se3Exp({{0.16, -0.05, 0.10}, {0.5, 0.2, 0.0}});

    const std::int64_t channels = 2;
    const std::int64_t height = 5;
    const std::int64_t width = 7;
    CounterRng rng(20250301);
    Tensor features = Tensor::zeros(Shape{channels, height, width}, true);
    fillRandom(features, rng, -1.0f, 1.0f);
    Tensor depth = Tensor::zeros(Shape{height, width}, true);
    for (std::int64_t y = 0; y < height; ++y) {
        for (std::int64_t x = 0; x < width; ++x) {
            depth.atMutable({y, x}) =
                static_cast<float>(2.0 + 0.06 * static_cast<double>(x) +
                                   0.04 * static_cast<double>(y));
        }
    }

    // The pair has to warp visibly, otherwise a pass proves nothing.
    const CalibratedWarp probe = warpCalibrated(features, depth, reference, source);
    double validCount = 0.0;
    std::vector<float> weightValues(
        static_cast<std::size_t>(channels * height * width), 0.0f);
    std::int64_t interior = 0;
    for (std::int64_t y = 0; y < height; ++y) {
        for (std::int64_t x = 0; x < width; ++x) {
            validCount += static_cast<double>(probe.valid.at({y, x}));
            if (!isStableInterior(warpPoint(reference, source, x, y,
                                            static_cast<double>(depth.at({y, x}))),
                                  width, height)) {
                continue;
            }
            ++interior;
            for (std::int64_t channel = 0; channel < channels; ++channel) {
                weightValues[static_cast<std::size_t>((channel * height + y) * width + x)] =
                    1.0f;
            }
        }
    }
    require(validCount > 0.0 && validCount < static_cast<double>(height * width),
            "the fixture must leave both valid and masked pixels, got " +
                std::to_string(validCount));
    require(interior >= 8,
            "the distorted fixture needs a stable valid interior, got " +
                std::to_string(interior));

    const Tensor weights = Tensor::fromData(Shape{channels, height, width}, weightValues);
    const auto build = [&features, &depth, &weights, &reference, &source]() {
        const CalibratedWarp warp = warpCalibrated(features, depth, reference, source);
        return arcmesh::nn::sum(arcmesh::nn::mul(warp.values, weights));
    };
    const auto error = checkGradients({&features, &depth}, build, 5e-3f);
    requireGradientBound(error, 1e-2, "calibrated warp, features and depth, distorted pair");
}

void testErrorPaths()
{
    const Camera reference = pinhole(4, 3, 8.0, 1.5, 1.0);
    const Camera source = reference;
    Tensor features = Tensor::zeros(Shape{1, 3, 4});
    Tensor depth = Tensor::full(Shape{3, 4}, 1.0f);

    expectThrow<std::invalid_argument>(
        [&] { return warpCalibrated(Tensor::zeros(Shape{1, 3, 4, 1}), depth, reference, source); },
        "rank-4 features must be refused");
    expectThrow<std::invalid_argument>(
        [&] { return warpCalibrated(features, Tensor::full(Shape{1, 3, 4}, 1.0f), reference, source); },
        "rank-3 depth must be refused");
    expectThrow<std::invalid_argument>(
        [&] { return warpCalibrated(Tensor::zeros(Shape{0, 3, 4}), depth, reference, source); },
        "zero channels must be refused");
    expectThrow<std::invalid_argument>(
        [&] { return warpCalibrated(Tensor::zeros(Shape{1, 2, 4}), depth, reference, source); },
        "a source height mismatch must be refused");
    expectThrow<std::invalid_argument>(
        [&] { return warpCalibrated(features, Tensor::full(Shape{4, 4}, 1.0f), reference, source); },
        "a reference depth extent mismatch must be refused");

    Tensor notFinite = Tensor::zeros(Shape{1, 3, 4});
    notFinite.atMutable({0, 0, 0}) = std::numeric_limits<float>::quiet_NaN();
    expectThrow<std::domain_error>(
        [&] { return warpCalibrated(notFinite, depth, reference, source); },
        "a non-finite feature must be refused");
    Tensor infiniteDepth = Tensor::full(Shape{3, 4}, 1.0f);
    infiniteDepth.atMutable({0, 0}) = std::numeric_limits<float>::infinity();
    expectThrow<std::domain_error>(
        [&] { return warpCalibrated(features, infiniteDepth, reference, source); },
        "a non-finite depth must be refused");

    Camera noFocal = source;
    noFocal.intrinsics.fx = 0.0;
    expectThrow<std::invalid_argument>(
        [&] { return warpCalibrated(features, depth, reference, noFocal); },
        "a non-positive focal length must be refused");
    Camera skewed = reference;
    skewed.worldToCamera.rotation.m[0] = 2.0;
    expectThrow<std::invalid_argument>(
        [&] { return warpCalibrated(features, depth, skewed, source); },
        "a non-orthonormal rotation must be refused");
}

} // namespace

namespace arcmesh::testkit {

void runWarpTests()
{
    testIdentityAndCollapsedBorder();
    std::cout << "PASS calibrated warp identity, collapsed border\n";
    testTranslatedFractionalSample();
    std::cout << "PASS half-pixel translation and its valid mask\n";
    testMaskedPixelsCarryNoGradient();
    std::cout << "PASS masked pixels carry no gradient\n";
    testDistortedGradientCheck();
    std::cout << "PASS distorted pair gradient check, features and depth\n";
    testErrorPaths();
    std::cout << "PASS shape, finiteness and camera error paths\n";
}

} // namespace arcmesh::testkit
