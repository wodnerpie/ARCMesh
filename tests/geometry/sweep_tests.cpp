#include "geometry/camera.h"
#include "geometry/sweep.h"
#include "geometry/synthetic.h"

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

// Test rig: 160x120 pinhole cameras, focal 130, principal point (80, 60),
// all looking down +Z with the camera center on the world X axis. With
// baseline 0.4 the disparity at depth 2 is exactly 26 integer pixels, so the
// true plane maps to integer source pixels and the photo-cost minimum is
// unique instead of spread over a subpixel plateau.
constexpr std::uint32_t kWidth = 160;
constexpr std::uint32_t kHeight = 120;
constexpr double kFocal = 130.0;
constexpr double kCx = 80.0;
constexpr double kCy = 60.0;

Camera testCamera(std::uint64_t id, double centerX, double centerZ = 0.0)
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
    camera.worldToCamera.translation = {-centerX, 0.0, -centerZ};
    return camera;
}

// Deterministic smooth high-frequency RGB texture. Smooth (unlike a
// piecewise-constant cell hash) so that 1-ulp differences in the world
// coordinate between the renderer and the sweep's project/unproject round
// trip cannot flip a cell at a boundary; the photo-cost minimum is then
// exactly at zero disparity shift.
Vec3 wallpaper(const Vec3& point, double freq = 80.0)
{
    return {0.5 + 0.5 * std::sin(freq * point.x + 1.3) * std::sin(0.79 * freq * point.y + 0.7),
            0.5 + 0.5 * std::sin(0.89 * freq * point.x + 2.1) * std::cos(0.74 * freq * point.y + 1.9),
            0.5 + 0.5 * std::cos(0.84 * freq * point.x + 0.3) * std::sin(0.96 * freq * point.y + 2.9)};
}

struct Surface {
    Vec3 normal;
    double d = 0.0; // n . X = d
    double coverXMin = -std::numeric_limits<double>::infinity();
    double coverXMax = std::numeric_limits<double>::infinity();
    bool flat = false;
};

// Analytic pinhole renderer: nearest ray/plane intersection per pixel.
std::vector<float> renderSurfaces(const Camera& camera, const std::vector<Surface>& surfaces,
                                  double textureFreq = 80.0)
{
    std::vector<float> image(static_cast<std::size_t>(camera.width) * camera.height * 3, 0.0f);
    const Vec3 center = camera.worldToCamera.center();
    const auto rotationT = arcmesh::transpose(camera.worldToCamera.rotation);
    for (std::uint32_t y = 0; y < camera.height; ++y) {
        for (std::uint32_t x = 0; x < camera.width; ++x) {
            const Vec3 dirCamera{(static_cast<double>(x) - camera.intrinsics.cx) /
                                     camera.intrinsics.fx,
                                 (static_cast<double>(y) - camera.intrinsics.cy) /
                                     camera.intrinsics.fy,
                                 1.0};
            const Vec3 dirWorld = rotationT * dirCamera;
            double bestT = std::numeric_limits<double>::infinity();
            int bestIndex = -1;
            for (std::size_t index = 0; index < surfaces.size(); ++index) {
                const auto& surface = surfaces[index];
                const double denominator = arcmesh::dot(surface.normal, dirWorld);
                if (std::fabs(denominator) < 1e-12) {
                    continue;
                }
                const double t =
                    (surface.d - arcmesh::dot(surface.normal, center)) / denominator;
                if (t <= 1e-9 || t >= bestT) {
                    continue;
                }
                const Vec3 point = center + dirWorld * t;
                if (point.x < surface.coverXMin || point.x > surface.coverXMax) {
                    continue;
                }
                bestT = t;
                bestIndex = static_cast<int>(index);
            }
            if (bestIndex >= 0) {
                const Vec3 point = center + dirWorld * bestT;
                const Vec3 color = surfaces[static_cast<std::size_t>(bestIndex)].flat
                                       ? Vec3{0.5, 0.5, 0.5}
                                       : wallpaper(point, textureFreq);
                float* pixel = image.data() +
                               (static_cast<std::size_t>(y) * camera.width + x) * 3;
                pixel[0] = static_cast<float>(color.x);
                pixel[1] = static_cast<float>(color.y);
                pixel[2] = static_cast<float>(color.z);
            }
        }
    }
    return image;
}

SweepImage sweepImage(const std::vector<float>& image)
{
    return {image.data(), kWidth, kHeight};
}

SweepOptions defaultOptions(double minDepth, double maxDepth, std::uint32_t planeCount = 129)
{
    SweepOptions options;
    options.minDepth = minDepth;
    options.maxDepth = maxDepth;
    options.planeCount = planeCount;
    options.patchRadius = 2;
    options.minSupport = 1;
    return options;
}

const SweepPixel& pixelAt(const SweepResult& result, std::uint32_t x, std::uint32_t y)
{
    return result.pixels[static_cast<std::size_t>(y) * result.width + x];
}

std::size_t interiorCount()
{
    return static_cast<std::size_t>(kWidth - 4) * (kHeight - 4); // patchRadius 2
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

// Input validation.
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
        run("invalid inputs", testInvalidInputs);
        run("T011 synthetic scene fixture", testSyntheticSceneFixture);
        std::cout << "All plane sweep tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Plane sweep test failed: " << error.what() << '\n';
        return 1;
    }
}
