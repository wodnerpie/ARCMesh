#include "geometry/camera.h"
#include "geometry/sweep.h"
#include "geometry/synthetic.h"
#include "testkit/sweep_scene.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using arcmesh::Camera;
using arcmesh::CameraModel;
using arcmesh::SweepImage;
using arcmesh::SweepOptions;
using arcmesh::SweepPixel;
using arcmesh::SweepResult;
using arcmesh::SweepSourceView;
using arcmesh::Vec3;
using namespace arcmesh::testkit;

void require(bool condition, std::string_view message)
{
    if (!condition) {
        throw std::runtime_error(std::string(message));
    }
}

void requireNear(double actual, double expected, double tolerance, std::string_view message)
{
    if (!(std::fabs(actual - expected) <= tolerance)) {
        throw std::runtime_error(std::string(message) + " (actual " + std::to_string(actual) +
                                 ", expected " + std::to_string(expected) + ")");
    }
}

template <class Error, class Action>
void expectThrow(Action action, std::string_view message)
{
    try {
        action();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error(std::string(message));
}

// Two-view exact fronto-parallel plane: depth accuracy, plane table and the
// camera-z (not ray length) convention.
void testTwoViewPlaneExact()
{
    const Camera cam0 = testCamera(0, 0.0);
    const Camera cam1 = testCamera(1, 0.4);
    const std::vector<Surface> surfaces{{{0.0, 0.0, 1.0}, 2.0}};
    const auto image0 = renderSurfaces(cam0, surfaces);
    const auto image1 = renderSurfaces(cam1, surfaces);
    const auto options = defaultOptions(1.5, 2.5);
    const SweepResult result =
        arcmesh::sweepPlanes(cam0, sweepImage(image0), {{cam1, sweepImage(image1)}}, options);

    // Plane table: uniform in inverse depth, camera-z depths ascending.
    require(result.planeDepths.size() == 129, "Plane table size.");
    requireNear(result.planeInverseDepths.front(), 1.0 / 1.5, 1e-15, "First inverse depth.");
    requireNear(result.planeInverseDepths.back(), 1.0 / 2.5, 1e-15, "Last inverse depth.");
    double minGap = std::numeric_limits<double>::infinity();
    double maxGap = 0.0;
    for (std::size_t k = 1; k < result.planeInverseDepths.size(); ++k) {
        const double gap = std::fabs(result.planeInverseDepths[k] - result.planeInverseDepths[k - 1]);
        minGap = std::min(minGap, gap);
        maxGap = std::max(maxGap, gap);
    }
    require(maxGap - minGap < 1e-12, "Inverse depth samples must be uniform.");
    requireNear(result.planeDepths.front(), 1.5, 1e-15, "First plane depth.");
    requireNear(result.planeDepths.back(), 2.5, 1e-15, "Last plane depth.");
    double maxStep = 0.0;
    for (std::size_t k = 1; k < result.planeDepths.size(); ++k) {
        require(result.planeDepths[k] > result.planeDepths[k - 1], "Plane depths ascending.");
        maxStep = std::max(maxStep, result.planeDepths[k] - result.planeDepths[k - 1]);
        requireNear(result.planeDepths[k], 1.0 / result.planeInverseDepths[k], 1e-12,
                    "Plane depth must be the inverse of the sampled inverse depth.");
    }
    requireNear(result.stats.maxPlaneStep, maxStep, 1e-15, "Reported max plane step.");

    // Interior pixels: exact geometry within one plane step, one supporting
    // view. A cam0 pixel u maps to u - 26 in cam1 at the true depth 2, so from
    // u = 28 on the source patch is inside the image and the true plane wins.
    double maxError = 0.0;
    for (std::uint32_t y = 2; y < kHeight - 2; ++y) {
        for (std::uint32_t x = 28; x < kWidth - 2; ++x) {
            const auto& pixel = pixelAt(result, x, y);
            require(pixel.valid, "Interior plane pixel must be valid.");
            require(pixel.support == 1, "Two-view sweep must report support 1.");
            requireNear(pixel.depth, 2.0, maxStep + 1e-9, "Sweep depth must match the plane.");
            maxError = std::max(maxError, std::fabs(pixel.depth - 2.0));
            requireNear(pixel.inverseDepth, 1.0 / pixel.depth, 1e-12,
                        "inverseDepth must be exactly 1/depth.");
            requireNear(result.planeDepths[pixel.planeIndex], pixel.depth, 1e-15,
                        "planeIndex must select the reported depth.");
            require(pixel.cost >= 0.0 && pixel.cost <= 2.0, "ZNCC cost range.");
            require(pixel.secondCost >= pixel.cost - 1e-12, "Runner-up cost must not beat the best.");
        }
    }
    std::cout << "  two-view plane max depth error " << maxError << " (plane step " << maxStep
              << ")\n";

    // Depth convention: camera-z, not Euclidean ray length. At the corner the
    // ray length exceeds z by a wide margin, so a ray-length convention fails.
    const auto& corner = pixelAt(result, 30, 2);
    const Vec3 dirCorner{(30.0 - kCx) / kFocal, (2.0 - kCy) / kFocal, 1.0};
    const double rayLength = 2.0 * arcmesh::norm(dirCorner);
    require(rayLength - 2.0 > 0.1, "Test geometry must distinguish ray length from camera-z.");
    requireNear(corner.depth, 2.0, maxStep + 1e-9,
                "Depth must be camera-z; a ray-length report would be off by " +
                    std::to_string(rayLength - 2.0));

    // Borders are invalid and counted; every pixel falls into exactly one
    // bucket.
    require(result.stats.borderCount ==
                static_cast<std::size_t>(kWidth) * kHeight - interiorCount(),
            "Border pixel count.");
    require(result.stats.validCount >= static_cast<std::size_t>(kWidth - 4 - 26) * (kHeight - 4),
            "All pixels with an in-range source patch must be valid.");
    require(result.stats.flatCount == 0, "No flat pixels on the textured plane.");
    require(result.stats.validCount + result.stats.flatCount + result.stats.lowSupportCount +
                    result.stats.borderCount ==
                result.stats.pixelCount,
            "Stats buckets must partition the image.");

    // Determinism: identical second run.
    const SweepResult again =
        arcmesh::sweepPlanes(cam0, sweepImage(image0), {{cam1, sweepImage(image1)}}, options);
    require(again.pixels.size() == result.pixels.size(), "Deterministic size.");
    for (std::size_t index = 0; index < result.pixels.size(); ++index) {
        const auto& a = result.pixels[index];
        const auto& b = again.pixels[index];
        require(a.valid == b.valid && a.support == b.support && a.planeIndex == b.planeIndex &&
                    a.depth == b.depth && a.cost == b.cost && a.secondCost == b.secondCost,
                "Sweep must be deterministic.");
    }
}

// Slanted plane: the sweep depth must equal the analytic camera-z of the ray,
// which differs from the ray length off center.
void testSlantedPlaneDepthIsCameraZ()
{
    const double theta = 0.2;
    const Vec3 normal{std::sin(theta), 0.0, std::cos(theta)};
    const double d = 2.0 * std::cos(theta); // plane through (0, 0, 2)
    const Camera cam0 = testCamera(0, 0.0);
    const Camera cam1 = testCamera(1, 0.4);
    const std::vector<Surface> surfaces{{normal, d}};
    // Low texture frequency: the slant shear across a 5x5 patch (~0.4 px) must
    // stay small against the texture wavelength, otherwise a shifted
    // fronto-parallel plane can outscore the true one (expected for scalar
    // sweeps; slanted normals are T015 PatchMatch territory).
    const auto image0 = renderSurfaces(cam0, surfaces, 10.0);
    const auto image1 = renderSurfaces(cam1, surfaces, 10.0);
    const auto options = defaultOptions(1.5, 2.5);
    const SweepResult result =
        arcmesh::sweepPlanes(cam0, sweepImage(image0), {{cam1, sweepImage(image1)}}, options);
    const double step = result.stats.maxPlaneStep;

    double maxError = 0.0;
    double sumError = 0.0;
    std::size_t count = 0;
    for (std::uint32_t y = 2; y < kHeight - 2; ++y) {
        for (std::uint32_t x = 28; x < kWidth - 2; ++x) {
            const Vec3 dirCamera{(static_cast<double>(x) - kCx) / kFocal,
                                 (static_cast<double>(y) - kCy) / kFocal, 1.0};
            const double expectedZ = d / arcmesh::dot(normal, dirCamera);
            const auto& pixel = pixelAt(result, x, y);
            require(pixel.valid, "Slanted plane pixel must be valid.");
            requireNear(pixel.depth, expectedZ, 3.0 * step + 1e-9,
                        "Sweep depth must equal the analytic camera-z.");
            maxError = std::max(maxError, std::fabs(pixel.depth - expectedZ));
            sumError += std::fabs(pixel.depth - expectedZ);
            ++count;
            if (x == 28 && y == 2) {
                const double rayLength = expectedZ * arcmesh::norm(dirCamera);
                require(rayLength - expectedZ > 0.2,
                        "Corner must distinguish ray length from camera-z.");
                require(std::fabs(pixel.depth - rayLength) > 0.1,
                        "Reported depth must not be the ray length.");
            }
        }
    }
    std::cout << "  slanted plane max depth error " << maxError << ", mean " << sumError / count
              << " (plane step " << step << ")\n";
}

// Three views: per-source bounds reduce support; minSupport filters pixels
// whose projections leave a source image.
void testThreeViewsAndMinSupport()
{
    const Camera cam0 = testCamera(0, 0.0);
    const Camera cam1 = testCamera(1, 0.4);
    const Camera cam2 = testCamera(2, 0.8);
    const std::vector<Surface> surfaces{{{0.0, 0.0, 1.0}, 2.0}};
    const auto image0 = renderSurfaces(cam0, surfaces);
    const auto image1 = renderSurfaces(cam1, surfaces);
    const auto image2 = renderSurfaces(cam2, surfaces);
    const std::vector<SweepSourceView> sources{{cam1, sweepImage(image1)},
                                               {cam2, sweepImage(image2)}};
    const auto options = defaultOptions(1.5, 2.5);
    const double step = arcmesh::sweepPlanes(cam0, sweepImage(image0), sources, options)
                            .stats.maxPlaneStep;

    // Pinhole geometry (derived independently of the sweep): a cam0 pixel u
    // maps to u - 26 in cam1 and u - 52 in cam2 at the true depth 2. From
    // u = 56 on, both source patches are safely inside at the true plane
    // (u2 >= 4, away from floating-point edge effects), which wins
    // photometrically, so support is exactly 2. Below u = 54 the true plane
    // is not sampleable in cam2, so the best plane has support 1 and fails
    // minSupport 2.
    auto optionsMin2 = options;
    optionsMin2.minSupport = 2;
    const SweepResult strict = arcmesh::sweepPlanes(cam0, sweepImage(image0), sources, optionsMin2);
    std::size_t strictValid = 0;
    std::size_t bandInvalid = 0;
    std::size_t bandTotal = 0;
    for (std::uint32_t y = 2; y < kHeight - 2; ++y) {
        for (std::uint32_t x = 28; x < kWidth - 2; ++x) {
            const auto& pixel = pixelAt(strict, x, y);
            if (x >= 56) {
                require(pixel.valid && pixel.support == 2, "Both sources in range must support.");
                requireNear(pixel.depth, 2.0, step + 1e-9, "Three-view depth.");
                ++strictValid;
            } else if (x < 54) {
                ++bandTotal;
                if (!pixel.valid) {
                    ++bandInvalid;
                }
            }
        }
    }
    require(strictValid == static_cast<std::size_t>(kWidth - 4 - 54) * (kHeight - 4),
            "Strict valid count.");
    require(strict.stats.flatCount == 0, "Textured plane has no flat pixels.");
    require(strict.stats.lowSupportCount == interiorCount() - strict.stats.validCount,
            "Low-support count must equal the invalid interior pixels.");
    require(static_cast<double>(bandInvalid) >= 0.5 * static_cast<double>(bandTotal),
            "minSupport 2 must reject most pixels whose true plane leaves cam2, got " +
                std::to_string(bandInvalid) + "/" + std::to_string(bandTotal));

    const SweepResult relaxed = arcmesh::sweepPlanes(cam0, sweepImage(image0), sources, options);
    for (std::uint32_t y = 2; y < kHeight - 2; ++y) {
        for (std::uint32_t x = 28; x < kWidth - 2; ++x) {
            const auto& pixel = pixelAt(relaxed, x, y);
            require(pixel.valid, "minSupport 1 keeps the true plane supported by cam1.");
            require(pixel.support >= 1 && pixel.support <= 2, "Support range.");
            requireNear(pixel.depth, 2.0, step + 1e-9, "Relaxed depth.");
        }
    }
    std::cout << "  three-view: strict valid " << strictValid << ", band invalid " << bandInvalid
              << "/" << bandTotal << '\n';
}

// Occlusion: a near plane hides part of a far plane from one source. Without
// the occlusion check the sweep locks onto the occluder's depth; with a
// source depth map the occluded samples are rejected (support 0, invalid) and
// a second unoccluded source still yields the correct far depth.
void testOcclusion()
{
    const Camera cam0 = testCamera(0, 0.0);
    const Camera cam1 = testCamera(1, 0.4); // reference
    const Camera cam2 = testCamera(2, 0.8);
    // Near plane z = 1 covering world x < 0.05, far plane z = 2 everywhere.
    // Both planes share the same wallpaper so a wrong-depth hypothesis can
    // photometrically match the occluder in the source view.
    const std::vector<Surface> surfaces{{{0.0, 0.0, 1.0}, 1.0, -std::numeric_limits<double>::infinity(), 0.05},
                                        {{0.0, 0.0, 1.0}, 2.0}};
    // Both planes share the same smooth wallpaper so a wrong-depth hypothesis
    // can photometrically match the occluder in the source view. Frequency 20
    // keeps 5x5 patches textured on the near plane and the wrong-depth match
    // plateau wide enough to lock.
    const auto image0 = renderSurfaces(cam0, surfaces, 20.0);
    const auto image1 = renderSurfaces(cam1, surfaces, 20.0);
    const auto image2 = renderSurfaces(cam2, surfaces, 20.0);

    // Ground truth for cam1 pixels from the pinhole model: the near plane is
    // visible when 0.4 + (u - 80)/130 < 0.05, i.e. u < 34.5. A far point
    // (0.4 + 2(u-80)/130, y, 2) is occluded in cam0 when the cam0 ray crosses
    // z = 1 at x < 0.05, i.e. when the far point x < 0.1, i.e. u < 60.5.
    const auto trueDepth = [](std::uint32_t u) {
        return (0.4 + (static_cast<double>(u) - kCx) / kFocal < 0.05) ? 1.0 : 2.0;
    };
    const auto farOccludedInCam0 = [](std::uint32_t u) {
        const double farX = 0.4 + 2.0 * (static_cast<double>(u) - kCx) / kFocal;
        return farX / 2.0 < 0.05; // cam0 at the origin: crossing x at z = 1
    };
    // For 43 <= u <= 48 every plane in [1.5, 4] projects into cam0's clean
    // near-plane region (56 <= u + 52/d <= 82.7 for all d in range, away from
    // the straddle zone), so all samples are occluded.
    const std::uint32_t fullOcclusionMinU = 43;
    const std::uint32_t fullOcclusionMaxU = 48;
    // Pixels whose 5x5 patch straddles a coverage boundary (u ~ 34.5 in cam1,
    // u0 ~ 86.5 in cam0) mix two surfaces and are excluded from exact-depth
    // assertions.
    const auto straddleZone = [](std::uint32_t u) {
        return (u >= 33 && u <= 37) || (u >= 84 && u <= 89);
    };

    // Reference sweep of cam0 (source cam1) provides the occlusion depth map.
    // From u0 = 56 on, the true plane is safely sampleable in cam1
    // (u1 = u0 - 52/d >= 4 at d = 1), so those pixels are valid with the exact
    // depth.
    const auto occOptions = defaultOptions(0.8, 4.0);
    const SweepResult sweep0 =
        arcmesh::sweepPlanes(cam0, sweepImage(image0), {{cam1, sweepImage(image1)}}, occOptions);
    const double occStep = sweep0.stats.maxPlaneStep;
    for (std::uint32_t y = 2; y < kHeight - 2; ++y) {
        for (std::uint32_t x = 56; x < kWidth - 2; ++x) {
            if (straddleZone(x)) {
                continue;
            }
            const auto& pixel = pixelAt(sweep0, x, y);
            require(pixel.valid, "cam0 sweep must be valid where cam1 samples the true plane.");
            const double expected = ((static_cast<double>(x) - kCx) / kFocal < 0.05) ? 1.0 : 2.0;
            requireNear(pixel.depth, expected, occStep + 1e-9,
                        "cam0 sweep must resolve both planes.");
        }
    }

    const auto options = defaultOptions(1.5, 4.0);
    const double step = arcmesh::sweepPlanes(cam1, sweepImage(image1),
                                             {{cam0, sweepImage(image0)}}, options)
                            .stats.maxPlaneStep;

    // Run A: no occlusion map. Occluded far pixels must frequently lock onto
    // the wrong (occluder-matching) depth.
    const SweepResult runA =
        arcmesh::sweepPlanes(cam1, sweepImage(image1), {{cam0, sweepImage(image0)}}, options);
    std::size_t bandCount = 0;
    std::size_t wrongCount = 0;
    for (std::uint32_t y = 2; y < kHeight - 2; ++y) {
        for (std::uint32_t x = 2; x < kWidth - 2; ++x) {
            if (trueDepth(x) == 2.0 && farOccludedInCam0(x)) {
                ++bandCount;
                const auto& pixel = pixelAt(runA, x, y);
                if (pixel.valid && std::fabs(pixel.depth - 2.0) > 4.0 * step) {
                    ++wrongCount;
                }
            }
        }
    }
    require(bandCount > 500, "Occlusion band must be substantial.");
    require(static_cast<double>(wrongCount) >= 0.5 * static_cast<double>(bandCount),
            "Without the occlusion check at least half the occluded band must lock wrong, got " +
                std::to_string(wrongCount) + "/" + std::to_string(bandCount));

    // Run B: occlusion map on cam0. Fully occluded band pixels become invalid
    // with support 0 instead of reporting the occluder depth; far pixels that
    // cam0 sees unoccluded keep their exact depth. (Near-plane pixels at
    // depth 1 are outside the [1.5, 4] sweep range and are not asserted.)
    const SweepResult runB = arcmesh::sweepPlanes(
        cam1, sweepImage(image1),
        {{cam0, sweepImage(image0), sweep0.pixels.data()}}, options);
    std::size_t fullBand = 0;
    for (std::uint32_t y = 2; y < kHeight - 2; ++y) {
        for (std::uint32_t x = 2; x < kWidth - 2; ++x) {
            if (straddleZone(x)) {
                continue;
            }
            const auto& pixel = pixelAt(runB, x, y);
            if (!farOccludedInCam0(x) && x >= 64 && x <= 131) {
                // x >= 64 keeps the depth-2 projection (u + 26 >= 90) out of
                // the straddle zone; x <= 131 keeps it inside cam0.
                require(pixel.valid, "Unoccluded far plane stays valid.");
                requireNear(pixel.depth, 2.0, step + 1e-9, "Unoccluded far depth.");
            } else if (x >= fullOcclusionMinU && x <= fullOcclusionMaxU) {
                ++fullBand;
                require(!pixel.valid && pixel.support == 0,
                        "Fully occluded pixels must be invalid with support 0, not the occluder "
                        "depth.");
            }
        }
    }
    require(fullBand > 500, "Fully occluded band must be substantial.");

    // Run C: occlusion map on cam0 plus unoccluded cam2. The band recovers the
    // correct far depth with support 1 (cam2 only).
    const SweepResult runC = arcmesh::sweepPlanes(
        cam1, sweepImage(image1),
        {{cam0, sweepImage(image0), sweep0.pixels.data()}, {cam2, sweepImage(image2)}}, options);
    std::size_t recovered = 0;
    for (std::uint32_t y = 2; y < kHeight - 2; ++y) {
        for (std::uint32_t x = 2; x < kWidth - 2; ++x) {
            if (trueDepth(x) == 2.0 && farOccludedInCam0(x)) {
                const auto& pixel = pixelAt(runC, x, y);
                if (pixel.valid && std::fabs(pixel.depth - 2.0) <= 4.0 * step) {
                    ++recovered;
                    require(pixel.support == 1,
                            "Occluded source must not count; support comes from cam2 only.");
                }
            }
        }
    }
    require(static_cast<double>(recovered) >= 0.95 * static_cast<double>(bandCount),
            "With an unoccluded third view at least 95% of the band must recover depth 2, got " +
                std::to_string(recovered) + "/" + std::to_string(bandCount));
    std::cout << "  occlusion: band " << bandCount << ", wrong without check " << wrongCount
              << ", fully occluded invalid " << fullBand << ", recovered with third view "
              << recovered << '\n';
}

// Flat patches are rejected (invalid) instead of being marked a perfect match.
void testFlatPatchRejection()
{
    const Camera cam0 = testCamera(0, 0.0);
    const Camera cam1 = testCamera(1, 0.4);
    // Left half (world x <= 0) is a constant color, right half textured.
    const std::vector<Surface> surfaces{
        {{0.0, 0.0, 1.0}, 2.0, -std::numeric_limits<double>::infinity(), 0.0, true},
        {{0.0, 0.0, 1.0}, 2.0, 0.0, std::numeric_limits<double>::infinity()}};
    const auto image0 = renderSurfaces(cam0, surfaces);
    const auto image1 = renderSurfaces(cam1, surfaces);
    const auto options = defaultOptions(1.5, 2.5);
    const SweepResult result =
        arcmesh::sweepPlanes(cam0, sweepImage(image0), {{cam1, sweepImage(image1)}}, options);
    const double step = result.stats.maxPlaneStep;

    // World x at pixel u is 2(u - 80)/130, so u <= 80 renders flat. A 5x5
    // patch is fully flat for u <= 78 (all patch pixels <= 80) and textured
    // from u = 79 on.
    for (std::uint32_t y = 2; y < kHeight - 2; ++y) {
        for (std::uint32_t x = 2; x < kWidth - 2; ++x) {
            const auto& pixel = pixelAt(result, x, y);
            if (x <= 78) {
                require(!pixel.valid && pixel.depth == 0.0,
                        "Flat patch pixels must be invalid, not a perfect match.");
            } else if (x >= 84) {
                require(pixel.valid, "Textured pixels must be valid.");
                requireNear(pixel.depth, 2.0, step + 1e-9, "Textured plane depth.");
            }
        }
    }
    require(result.stats.flatCount == static_cast<std::size_t>(78 - 2 + 1) * (kHeight - 4),
            "Flat count.");
    require(result.stats.validCount == static_cast<std::size_t>(kWidth - 2 - 79) * (kHeight - 4),
            "Valid count is the textured region.");
}

// A source camera behind the surface rejects every hypothesis (negative
// camera-z in the source), leaving support 0 everywhere.
void testSourceBehindSurface()
{
    const Camera cam0 = testCamera(0, 0.0);
    const Camera behind = testCamera(1, 0.0, 3.0); // at z = 3 looking down +Z
    const std::vector<Surface> surfaces{{{0.0, 0.0, 1.0}, 2.0}};
    const auto image0 = renderSurfaces(cam0, surfaces);
    const auto imageBehind = renderSurfaces(behind, surfaces);
    const auto options = defaultOptions(1.5, 2.5);
    const SweepResult result = arcmesh::sweepPlanes(cam0, sweepImage(image0),
                                                    {{behind, sweepImage(imageBehind)}}, options);
    require(result.stats.validCount == 0, "No pixel may be valid behind the source.");
    require(result.stats.lowSupportCount == interiorCount(),
            "Every interior pixel must report support 0.");
}

// Depth range estimation from 3D points, including out-of-image and
// behind-camera rejection.
void testDepthRangeFromPoints()
{
    const Camera cam0 = testCamera(0, 0.0);
    std::vector<Vec3> points;
    for (int i = 0; i < 20; ++i) {
        // In-image points on a slanted band around z = 2.
        points.push_back({-0.5 + 0.05 * i, -0.3 + 0.03 * i, 1.8 + 0.02 * i});
    }
    points.push_back({0.0, 0.0, 50.0});  // in-image outlier
    points.push_back({0.0, 0.0, -1.0});  // behind the camera
    points.push_back({100.0, 0.0, 3.0}); // out of image
    const auto range = arcmesh::depthRangeFromPoints(cam0, points);
    require(range.sampleCount == 21, "Only in-image points count.");
    require(range.minDepth <= 2.0 && range.maxDepth >= 2.0, "Range must contain the band.");
    require(range.maxDepth < 50.0, "Quantiles must suppress the far outlier.");

    const auto empty = arcmesh::depthRangeFromPoints(cam0, {{100.0, 0.0, 3.0}, {0.0, 0.0, -1.0}});
    require(empty.sampleCount == 0 && empty.minDepth == 0.0 && empty.maxDepth == 0.0,
            "No in-image points must give an empty range.");

    expectThrow<std::invalid_argument>(
        [&] { (void)arcmesh::depthRangeFromPoints(cam0, points, -0.1, 0.9); },
        "Negative quantile must throw.");
    expectThrow<std::invalid_argument>(
        [&] { (void)arcmesh::depthRangeFromPoints(cam0, points, 0.9, 0.1); },
        "Inverted quantiles must throw.");
    expectThrow<std::invalid_argument>(
        [&] { (void)arcmesh::depthRangeFromPoints(cam0, points, 0.1, 0.9, -0.5); },
        "Negative margin must throw.");
}

// Rotated (converging) source camera: a fronto-parallel plane in the
// reference view must score with the plane-induced homography, not a
// translated source patch. With parallel-axis cameras the two samplings
// coincide; at a 50-degree azimuth the translated patch samples the wrong
// surface neighbourhood and the sweep locks onto wrong depths, while the
// warped fronto-parallel plane is exact for this scene.
void testRotatedSourceFrontoPlane()
{
    const Camera cam0 = testCamera(0, 0.0);
    const Vec3 target{0.0, 0.0, 2.0};
    const double az = 50.0 * 3.14159265358979 / 180.0;
    const Vec3 dirSrc = arcmesh::normalized(Vec3{std::sin(az), 0.25, -std::cos(az)});
    const Vec3 eye = target + dirSrc * 3.0;
    Camera cam1;
    cam1.id = 1;
    cam1.width = kWidth;
    cam1.height = kHeight;
    cam1.intrinsics.model = CameraModel::pinhole;
    cam1.intrinsics.fx = kFocal;
    cam1.intrinsics.fy = kFocal;
    cam1.intrinsics.cx = kCx;
    cam1.intrinsics.cy = kCy;
    const Vec3 fwd = arcmesh::normalized(target - eye);
    const Vec3 right = arcmesh::normalized(arcmesh::cross(fwd, Vec3{0.0, 1.0, 0.0}));
    const Vec3 down = arcmesh::cross(fwd, right);
    cam1.worldToCamera.rotation = arcmesh::Mat3{{right.x, right.y, right.z, down.x, down.y,
                                                 down.z, fwd.x, fwd.y, fwd.z}};
    cam1.worldToCamera.translation = -(cam1.worldToCamera.rotation * eye);

    const std::vector<Surface> surfaces{{{0.0, 0.0, 1.0}, 2.0}};
    const auto image0 = renderSurfaces(cam0, surfaces, 20.0);
    const auto image1 = renderSurfaces(cam1, surfaces, 20.0);
    const auto map0 = analyticDepthMap(cam0, surfaces);
    const auto map1 = analyticDepthMap(cam1, surfaces);
    const auto options = defaultOptions(1.5, 2.5);
    const SweepResult result =
        arcmesh::sweepPlanes(cam0, sweepImage(image0), {{cam1, sweepImage(image1)}}, options);
    const double step = result.stats.maxPlaneStep;

    std::size_t checked = 0;
    std::size_t valid = 0;
    std::size_t correct = 0;
    for (std::uint32_t y = 10; y < kHeight - 10; ++y) {
        for (std::uint32_t x = 30; x < kWidth - 30; ++x) {
            const std::size_t index = std::size_t(y) * kWidth + x;
            if (!map0[index].valid || !map1[index].valid) {
                continue;
            }
            ++checked;
            const auto& pixel = pixelAt(result, x, y);
            if (pixel.valid) {
                ++valid;
                if (std::fabs(pixel.depth - 2.0) <= 1.5 * step) {
                    ++correct;
                }
            }
        }
    }
    require(checked >= 800, "Rotated-source scene must cover a substantial both-visible area.");
    require(static_cast<double>(valid) >= 0.95 * static_cast<double>(checked),
            "Both-visible interior pixels must stay valid under the rotated source.");
    require(static_cast<double>(correct) >= 0.90 * static_cast<double>(checked),
            "Fronto-parallel plane under a rotated source must be recovered by warped "
            "scoring, got " +
                std::to_string(correct) + "/" + std::to_string(checked) + " within tolerance.");
    std::cout << "  rotated source fronto plane: " << correct << "/" << checked
              << " within 1.5 steps (valid " << valid << ", step " << step << ")\n";
}

// Best-k robust aggregation: with three supporting sources where one renders
// a different plane (an outlier voter), bestSources=2 must drop the worst
// cost from the aggregate while support still counts every source, and
// bestSources >= support must reproduce the historical mean exactly.
void testBestSourcesAggregation()
{
    const Camera cam0 = testCamera(0, 0.0);
    const Camera cam1 = testCamera(1, 0.4);
    const Camera cam2 = testCamera(2, -0.4);
    const Camera cam3 = testCamera(3, 0.8);
    const std::vector<Surface> plane{{{0.0, 0.0, 1.0}, 2.0}};
    const std::vector<Surface> outlier{{{0.0, 0.0, 1.0}, 2.6}};
    const auto image0 = renderSurfaces(cam0, plane);
    const auto image1 = renderSurfaces(cam1, plane);
    const auto image2 = renderSurfaces(cam2, plane);
    const auto image3 = renderSurfaces(cam3, outlier);
    const auto options = defaultOptions(1.5, 2.5);
    const auto patch = arcmesh::makeReferencePatch(
        cam0, sweepImage(image0), options.patchRadius, options.flatVarianceEpsilon, 80, 60);
    const std::vector<SweepSourceView> three{{cam1, sweepImage(image1)},
                                              {cam2, sweepImage(image2)},
                                              {cam3, sweepImage(image3)}};
    const auto mean = arcmesh::scoreDepthHypothesis(cam0, patch, three, options, 2.0);
    require(mean.support == 3, "best-k test: three supporting sources");
    SweepOptions best2Options = options;
    best2Options.bestSources = 2;
    const auto best2 = arcmesh::scoreDepthHypothesis(cam0, patch, three, best2Options, 2.0);
    require(best2.support == 3, "best-k test: aggregation keeps the support count");
    require(best2.cost < mean.cost - 1e-6,
            "best-k test: dropping the outlier source lowers the aggregate cost");
    SweepOptions best3Options = options;
    best3Options.bestSources = 3;
    const auto best3 = arcmesh::scoreDepthHypothesis(cam0, patch, three, best3Options, 2.0);
    requireNear(best3.cost, mean.cost, 1e-12,
                "best-k test: bestSources >= support reproduces the mean");
    std::cout << "  best-k aggregation: mean cost " << mean.cost << ", best-2 cost "
              << best2.cost << '\n';
}

// Look-at camera helper for the facing tests (eye/target, up +Y).
Camera lookAtCamera(std::uint64_t id, const Vec3& eye, const Vec3& target)
{
    Camera camera;
    camera.id = id;
    camera.width = kWidth;
    camera.height = kHeight;
    camera.intrinsics.model = CameraModel::pinhole;
    camera.intrinsics.fx = kFocal;
    camera.intrinsics.fy = kFocal;
    camera.intrinsics.cx = kCx;
    camera.intrinsics.cy = kCy;
    const Vec3 fwd = arcmesh::normalized(target - eye);
    const Vec3 right = arcmesh::normalized(arcmesh::cross(fwd, Vec3{0.0, 1.0, 0.0}));
    const Vec3 down = arcmesh::cross(fwd, right);
    camera.worldToCamera.rotation = arcmesh::Mat3{{right.x, right.y, right.z, down.x, down.y,
                                                   down.z, fwd.x, fwd.y, fwd.z}};
    camera.worldToCamera.translation = -(camera.worldToCamera.rotation * eye);
    return camera;
}

// Facing (self-visibility) check: a hypothesis plane cannot be seen by a
// source it faces away from. A source behind the plane must be rejected in
// both the fronto scorer (centre test) and the plane scorer (per-offset
// test), while a front source scores exactly as before.
void testFacingRejectsBackFacingSource()
{
    const Camera cam0 = testCamera(0, 0.0);
    const Camera front = testCamera(1, 0.4);
    const Camera back = lookAtCamera(2, {0.0, 0.0, 5.0}, {0.0, 0.0, 2.0});
    const std::vector<Surface> surfaces{{{0.0, 0.0, 1.0}, 2.0}};
    const auto image0 = renderSurfaces(cam0, surfaces);
    const auto imageFront = renderSurfaces(front, surfaces);
    const auto imageBack = renderSurfaces(back, surfaces);
    const auto options = defaultOptions(1.5, 2.5);
    const auto patch = arcmesh::makeReferencePatch(
        cam0, sweepImage(image0), options.patchRadius, options.flatVarianceEpsilon, 80, 60);
    const std::vector<SweepSourceView> both{{front, sweepImage(imageFront)},
                                             {back, sweepImage(imageBack)}};
    const std::vector<SweepSourceView> frontOnly{{front, sweepImage(imageFront)}};

    // Fronto scorer (centre facing test).
    const auto blind =
        arcmesh::scoreDepthHypothesis(cam0, patch, both, options, 2.0);
    SweepOptions facing = options;
    facing.planeFacingCheck = true;
    const auto faced = arcmesh::scoreDepthHypothesis(cam0, patch, both, facing, 2.0);
    const auto frontScore =
        arcmesh::scoreDepthHypothesis(cam0, patch, frontOnly, facing, 2.0);
    require(blind.support == 2, "facing test: blind scoring counts both sources");
    require(faced.support == 1 && faced.occluded >= 1,
            "facing test: fronto scorer rejects the back-facing source");
    requireNear(faced.cost, frontScore.cost, 1e-12,
                "facing test: fronto cost equals the front-only cost");

    // Plane scorer (per-offset facing test), same plane as a PM hypothesis.
    const auto planeBlind = arcmesh::scorePlaneHypothesis(
        cam0, patch, both, options, {0.0, 0.0, 1.0}, 2.0, false);
    const auto planeFaced = arcmesh::scorePlaneHypothesis(
        cam0, patch, both, facing, {0.0, 0.0, 1.0}, 2.0, false);
    require(planeBlind.support == 2, "facing test: blind plane scoring counts both sources");
    require(planeFaced.support == 1 && planeFaced.occluded >= 1,
            "facing test: plane scorer rejects the back-facing source");
    std::cout << "  facing rejection: fronto support " << blind.support << " -> "
              << faced.support << ", plane support " << planeBlind.support << " -> "
              << planeFaced.support << '\n';
}

// Input validation.
// W30 robust sparse-depth range: the retained W29 outlier distribution is a
// dominated 6.47-6.53 cluster plus a track-2 far tail; a minority of such
// views must not move the cross-view bounds.
void testRobustSparseDepthConsensus()
{
    // One W29-shaped contaminated view: 100 core samples, 73 medium and 38
    // near-degenerate far samples (>5% of the view, so linear q95 is far).
    std::vector<double> contaminated;
    for (int i = 0; i < 100; ++i) {
        contaminated.push_back(6.47 + 0.06 * static_cast<double>(i) / 99.0);
    }
    for (int i = 0; i < 73; ++i) {
        contaminated.push_back(10.0 + 90.0 * static_cast<double>(i) / 72.0);
    }
    for (int i = 0; i < 38; ++i) {
        contaminated.push_back(1000.0 + 2764.0 * static_cast<double>(i) / 37.0);
    }
    const arcmesh::DepthSummary contaminatedSummary =
        arcmesh::summarizeDepths(contaminated);
    // Thirty clean views with a 6.4-7.2 object core, with the two
    // contaminated views at the W29 positions (ids 8 and 9 of 32). The
    // position is load-bearing: it is where an unsorted quartile pool reads
    // the far tail as its first quartile and the fence inverts.
    std::vector<arcmesh::DepthSummary> summaries;
    for (int view = 0; view < 32; ++view) {
        if (view == 7 || view == 8) {
            summaries.push_back(contaminatedSummary);
            continue;
        }
        std::vector<double> depths;
        for (int i = 0; i < 40; ++i) {
            depths.push_back(6.4 + 0.8 * static_cast<double>(i) / 39.0);
        }
        summaries.push_back(arcmesh::summarizeDepths(depths));
    }
    require(contaminatedSummary.q95 > 1000.0, "The contamination must reach q95.");

    const arcmesh::DepthConsensus consensus = arcmesh::depthConsensus(summaries);
    require(!consensus.weak, "Thirty clean views must carry the consensus.");
    require(consensus.globalCoreMin < 6.6, "The global core must include the near surface.");
    require(consensus.globalCoreMax < 10.0, "The far SfM tail must not set the global max.");
    require(consensus.globalMax < 10.0, "The margin must not readmit the far tail.");
    require(consensus.admittedViews == 32 && consensus.retainedHighViews == 30,
            "Exactly the two far-tail views must be fenced out of the high pool.");
    require(consensus.retainedLowViews == 30,
            "The identical clean near pool is retained whole; the contaminated "
            "near values sit outside its zero-IQR fence.");

    const arcmesh::RobustViewRange robust = arcmesh::robustViewRange(
        contaminated, contaminatedSummary, consensus);
    require(!robust.globalFallback, "The contaminated view keeps a view range.");
    require(robust.range.maxDepth < 10.0, "The view range must reject the far tail.");
    require(robust.range.minDepth <= 6.47 + 1e-9, "The view range must keep the near core.");
    require(robust.used >= 100, "The view core must survive.");
    require(robust.coverage > 0.4, "The view coverage must report the retained core.");

    // A genuine far background seen by every view must survive: the q95 pool
    // is legitimately high, so the fence retains it and the global maximum
    // reaches it. This is the over-pruning guard.
    std::vector<arcmesh::DepthSummary> background;
    for (int view = 0; view < 4; ++view) {
        std::vector<double> depths;
        for (int i = 0; i < 50; ++i) {
            depths.push_back(6.5 + 0.4 * static_cast<double>(i) / 49.0);
        }
        for (int i = 0; i < 8; ++i) {
            depths.push_back(50.0);
        }
        background.push_back(arcmesh::summarizeDepths(depths));
    }
    const arcmesh::DepthConsensus backgroundConsensus =
        arcmesh::depthConsensus(background);
    require(!backgroundConsensus.weak, "Even background support is a consensus.");
    require(backgroundConsensus.globalMax >= 45.0,
            "Legitimate far support must not be pruned by the fence.");

    // A view with fewer than the minimum samples does not set the consensus;
    // it falls back to the global range rather than inventing a local one.
    std::vector<arcmesh::DepthSummary> sparse;
    sparse.push_back(arcmesh::summarizeDepths({6.5, 6.6}));
    const arcmesh::DepthConsensus weak = arcmesh::depthConsensus(sparse);
    require(weak.weak, "Too few views must use the documented weak fallback.");
    require(weak.viewsWithSamples == 1 && weak.admittedViews == 0,
            "The sparse view must not be admitted to the consensus.");
    const arcmesh::RobustViewRange weakRange = arcmesh::robustViewRange(
        {6.5, 6.6}, sparse.front(), weak);
    require(weakRange.globalFallback, "A sparse view must fall back to global bounds.");
    require(weakRange.range.maxDepth >= 6.6, "The fallback must contain the samples.");

    // Non-finite and non-positive values never enter a summary.
    const arcmesh::DepthSummary filtered =
        arcmesh::summarizeDepths({6.5, std::numeric_limits<double>::quiet_NaN(),
                                  std::numeric_limits<double>::infinity(), -1.0, 1e-9});
    require(filtered.samples == 1 && filtered.q05 == 6.5,
            "Summaries must filter non-finite and non-positive depths.");
}

void testInvalidInputs()
{
    const Camera cam0 = testCamera(0, 0.0);
    const Camera cam1 = testCamera(1, 0.4);
    const std::vector<Surface> surfaces{{{0.0, 0.0, 1.0}, 2.0}};
    const auto image0 = renderSurfaces(cam0, surfaces);
    const auto image1 = renderSurfaces(cam1, surfaces);
    const auto options = defaultOptions(1.5, 2.5);
    const std::vector<SweepSourceView> sources{{cam1, sweepImage(image1)}};

    expectThrow<std::invalid_argument>(
        [&] { (void)arcmesh::sweepPlanes(cam0, {nullptr, kWidth, kHeight}, sources, options); },
        "Null reference pixels must throw.");
    expectThrow<std::invalid_argument>(
        [&] { (void)arcmesh::sweepPlanes(cam0, {image0.data(), 100, kHeight}, sources, options); },
        "Reference image/camera size mismatch must throw.");
    expectThrow<std::invalid_argument>(
        [&] { (void)arcmesh::sweepPlanes(cam0, sweepImage(image0), {}, options); },
        "Empty source list must throw.");
    expectThrow<std::invalid_argument>(
        [&] {
            (void)arcmesh::sweepPlanes(cam0, sweepImage(image0),
                                      {{cam1, {image1.data(), kWidth, 100}}}, options);
        },
        "Source image/camera size mismatch must throw.");
    expectThrow<std::invalid_argument>(
        [&] {
            auto bad = options;
            bad.planeCount = 1;
            (void)arcmesh::sweepPlanes(cam0, sweepImage(image0), sources, bad);
        },
        "planeCount < 2 must throw.");
    expectThrow<std::invalid_argument>(
        [&] {
            auto bad = options;
            bad.minDepth = 0.0;
            (void)arcmesh::sweepPlanes(cam0, sweepImage(image0), sources, bad);
        },
        "minDepth <= 0 must throw.");
    expectThrow<std::invalid_argument>(
        [&] {
            auto bad = options;
            bad.minDepth = 3.0;
            bad.maxDepth = 2.0;
            (void)arcmesh::sweepPlanes(cam0, sweepImage(image0), sources, bad);
        },
        "minDepth >= maxDepth must throw.");
    expectThrow<std::invalid_argument>(
        [&] {
            auto bad = options;
            bad.maxDepth = std::numeric_limits<double>::quiet_NaN();
            (void)arcmesh::sweepPlanes(cam0, sweepImage(image0), sources, bad);
        },
        "NaN range must throw.");
    expectThrow<std::invalid_argument>(
        [&] {
            auto bad = options;
            bad.patchRadius = 0;
            (void)arcmesh::sweepPlanes(cam0, sweepImage(image0), sources, bad);
        },
        "patchRadius 0 must throw.");
    expectThrow<std::invalid_argument>(
        [&] {
            auto bad = options;
            bad.minSupport = 0;
            (void)arcmesh::sweepPlanes(cam0, sweepImage(image0), sources, bad);
        },
        "minSupport 0 must throw.");
    expectThrow<std::invalid_argument>(
        [&] {
            auto bad = options;
            bad.occlusionMargin = 1.0;
            (void)arcmesh::sweepPlanes(cam0, sweepImage(image0), sources, bad);
        },
        "occlusionMargin >= 1 must throw.");
    expectThrow<std::invalid_argument>(
        [&] {
            Camera bad = cam0;
            bad.worldToCamera.rotation.at(0, 0) = 2.0;
            (void)arcmesh::sweepPlanes(bad, sweepImage(image0), sources, options);
        },
        "Non-rotation pose must throw.");
}

// Tie into the T011 synthetic fixture: sweep depths at the scene's observed
// pixels must match the generator's own depths.
void testSyntheticSceneFixture()
{
    arcmesh::TwoCameraOptions sceneOptions;
    sceneOptions.width = kWidth;
    sceneOptions.height = kHeight;
    sceneOptions.focal = kFocal;
    sceneOptions.baseline = 0.2; // disparity 13 px at z = 2: all grid points stay in view 1
    sceneOptions.distance = 2.0;
    sceneOptions.gridX = 9;
    sceneOptions.gridY = 7;
    const auto scene = arcmesh::makeTwoCameraPlaneScene(sceneOptions);
    const std::vector<Surface> surfaces{{{0.0, 0.0, 1.0}, sceneOptions.distance}};
    const auto image0 = renderSurfaces(scene.cameras[0], surfaces);
    const auto image1 = renderSurfaces(scene.cameras[1], surfaces);
    const auto options = defaultOptions(1.5, 2.5);
    const SweepResult result = arcmesh::sweepPlanes(
        scene.cameras[0], {image0.data(), kWidth, kHeight},
        {{scene.cameras[1], {image1.data(), kWidth, kHeight}}}, options);
    const double step = result.stats.maxPlaneStep;
    std::size_t checked = 0;
    for (std::size_t index = 0; index < scene.points.size(); ++index) {
        const auto& observation = scene.observations[0][index];
        if (!observation.valid) {
            continue;
        }
        const auto x = static_cast<std::uint32_t>(std::lround(observation.pixel.x));
        const auto y = static_cast<std::uint32_t>(std::lround(observation.pixel.y));
        const auto& pixel = pixelAt(result, x, y);
        require(pixel.valid, "Scene observation pixel must be valid.");
        requireNear(pixel.depth, observation.depth, step + 1e-9,
                    "Sweep depth must match the synthetic scene depth.");
        ++checked;
    }
    require(checked == scene.points.size(), "All scene grid points are observed.");
}

template <class Action>
void run(std::string_view name, Action action)
{
    action();
    std::cout << "PASS " << name << '\n';
}

} // namespace

// Parallel determinism: at 200x200 the sweep crosses its row-parallel
// threshold, so two runs must agree bit for bit (pixels and statistics),
// not merely within tolerance. Guards the serial statistics reduction and
// the per-pixel independence the parallel loop relies on.
void testParallelDeterminism()
{
    const Camera cam0 = testCamera(0, 0.0, 0.0, 200, 200);
    const Camera cam1 = testCamera(1, 0.4, 0.0, 200, 200);
    const std::vector<Surface> surfaces{{{0.0, 0.0, 1.0}, 2.0}};
    const auto image0 = renderSurfaces(cam0, surfaces);
    const auto image1 = renderSurfaces(cam1, surfaces);
    const auto options = defaultOptions(1.5, 2.5);
    const std::vector<SweepSourceView> sources{{cam1, sweepImage(image1, 200, 200)}};
    const SweepResult first = arcmesh::sweepPlanes(cam0, sweepImage(image0, 200, 200), sources,
                                                   options);
    const SweepResult second = arcmesh::sweepPlanes(cam0, sweepImage(image0, 200, 200), sources,
                                                    options);
    require(first.stats.validCount == second.stats.validCount &&
                first.stats.borderCount == second.stats.borderCount &&
                first.stats.flatCount == second.stats.flatCount &&
                first.stats.lowSupportCount == second.stats.lowSupportCount &&
                first.stats.widePatchCount == second.stats.widePatchCount &&
                first.stats.meanCost == second.stats.meanCost &&
                first.stats.meanSupport == second.stats.meanSupport,
            "Parallel sweep statistics must be identical across runs.");
    require(first.pixels.size() == second.pixels.size(), "Parallel sweep pixel count.");
    for (std::size_t i = 0; i < first.pixels.size(); ++i) {
        const auto& a = first.pixels[i];
        const auto& b = second.pixels[i];
        require(a.valid == b.valid && a.planeIndex == b.planeIndex && a.support == b.support &&
                    a.depth == b.depth && a.inverseDepth == b.inverseDepth && a.cost == b.cost &&
                    a.secondCost == b.secondCost,
                "Parallel sweep pixels must be identical across runs.");
    }
}

int main()
{
    try {
        run("two-view exact plane and conventions", testTwoViewPlaneExact);
        run("slanted plane camera-z convention", testSlantedPlaneDepthIsCameraZ);
        run("three views and min support", testThreeViewsAndMinSupport);
        run("occlusion with source depth maps", testOcclusion);
        run("flat patch rejection", testFlatPatchRejection);
        run("source behind surface", testSourceBehindSurface);
        run("depth range from points", testDepthRangeFromPoints);
        run("robust sparse-depth consensus", testRobustSparseDepthConsensus);
        run("rotated source fronto-parallel plane", testRotatedSourceFrontoPlane);
        run("best-k source aggregation", testBestSourcesAggregation);
        run("facing rejects back-facing source", testFacingRejectsBackFacingSource);
        run("invalid inputs", testInvalidInputs);
        run("T011 synthetic scene fixture", testSyntheticSceneFixture);
        run("parallel determinism (200x200)", testParallelDeterminism);
        std::cout << "All plane sweep tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Plane sweep test failed: " << error.what() << '\n';
        return 1;
    }
}
