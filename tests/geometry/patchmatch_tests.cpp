#include "geometry/patchmatch.h"
#include "geometry/dense_workers.h"
#include "geometry/sweep.h"
#include "testkit/sweep_scene.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using arcmesh::Camera;
using arcmesh::PatchMatchOptions;
using arcmesh::PatchMatchResult;
using arcmesh::SweepImage;
using arcmesh::SweepOptions;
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

// Two-view exact fronto-parallel plane: PatchMatch with the sweep prior must
// refine to the plane within one sweep plane step, recover the +z normal,
// report camera-z (not ray length), stay geometry-consistent against the exact
// source depth map, and be deterministic per seed.
void testTwoViewPlaneExact()
{
    const Camera cam0 = testCamera(0, 0.0);
    const Camera cam1 = testCamera(1, 0.4);
    const std::vector<Surface> surfaces{{{0.0, 0.0, 1.0}, 2.0}};
    const auto image0 = renderSurfaces(cam0, surfaces);
    const auto image1 = renderSurfaces(cam1, surfaces);
    const auto map1 = analyticDepthMap(cam1, surfaces);
    const SweepSourceView source{cam1, sweepImage(image1), map1.data()};

    const SweepResult sweep =
        arcmesh::sweepPlanes(cam0, sweepImage(image0), {{cam1, sweepImage(image1)}},
                             defaultOptions(1.5, 2.5));
    const double step = sweep.stats.maxPlaneStep;

    PatchMatchOptions options;
    options.minDepth = 1.5;
    options.maxDepth = 2.5;
    options.iterations = 8;
    const PatchMatchResult pm =
        arcmesh::patchMatch(cam0, sweepImage(image0), {source}, options, &sweep);

    double maxError = 0.0;
    double sumError = 0.0;
    std::size_t count = 0;
    double minConfidence = 1.0;
    for (std::uint32_t y = 2; y < kHeight - 2; ++y) {
        for (std::uint32_t x = 30; x < kWidth - 2; ++x) {
            const auto& pixel = pm.pixels[static_cast<std::size_t>(y) * pm.width + x];
            require(pixel.valid, "Interior plane pixel must be valid.");
            require(pixel.support == 1, "Two-view PatchMatch must report support 1.");
            requireNear(pixel.depth, 2.0, step, "PatchMatch depth must match the plane.");
            maxError = std::max(maxError, std::fabs(pixel.depth - 2.0));
            sumError += std::fabs(pixel.depth - 2.0);
            ++count;
            requireNear(pixel.inverseDepth, 1.0 / pixel.depth, 1e-12,
                        "inverseDepth must be exactly 1/depth.");
            const double angle =
                std::acos(std::clamp(arcmesh::dot(pixel.normal, Vec3{0.0, 0.0, 1.0}), -1.0, 1.0));
            require(angle < 8.0 * 3.14159265358979 / 180.0,
                    "Normal must recover +z on a fronto-parallel plane, angle " +
                        std::to_string(angle * 180.0 / 3.14159265358979) + " deg.");
            require(pixel.cost >= 0.0 && pixel.cost <= 2.0, "ZNCC cost range.");
            require(pixel.secondCost >= pixel.cost - 1e-12, "Runner-up must not beat the best.");
            require(pixel.consistent && pixel.consistentViews == 1,
                    "Exact source depth map must vote consistent.");
            require(pixel.confidence > 0.5, "Exact plane must be confident.");
            minConfidence = std::min(minConfidence, pixel.confidence);
        }
    }
    require(count == static_cast<std::size_t>(kWidth - 2 - 30) * (kHeight - 4),
            "Asserted region size.");
    const double meanError = sumError / static_cast<double>(count);
    require(maxError < step, "PatchMatch must beat one sweep plane step, max error " +
                                 std::to_string(maxError) + " vs step " + std::to_string(step));
    require(meanError < 0.3 * step, "Mean error must be well below the plane step.");
    require(pm.stats.meanConfidence > 0.8, "Exact plane mean confidence must be high.");

    // Depth convention: camera-z, not Euclidean ray length.
    const auto& corner = pm.pixels[static_cast<std::size_t>(2) * pm.width + 30];
    const Vec3 dirCorner{(30.0 - kCx) / kFocal, (2.0 - kCy) / kFocal, 1.0};
    const double rayLength = 2.0 * arcmesh::norm(dirCorner);
    require(rayLength - 2.0 > 0.1, "Test geometry must distinguish ray length from camera-z.");
    requireNear(corner.depth, 2.0, step,
                "Depth must be camera-z; a ray-length report would be off by " +
                    std::to_string(rayLength - 2.0));

    // Stats partition the image.
    require(pm.stats.validCount + pm.stats.flatCount + pm.stats.lowSupportCount +
                    pm.stats.borderCount ==
                pm.stats.pixelCount,
            "Stats buckets must partition the image.");
    require(pm.stats.borderCount == static_cast<std::size_t>(kWidth) * kHeight - interiorCount(),
            "Border count.");
    require(pm.stats.inconsistentCount == 0, "Exact maps must leave nothing inconsistent.");
    require(pm.stats.iterationsRun >= 1 && pm.stats.iterationsRun <= options.iterations,
            "iterationsRun range.");

    // Determinism: identical rerun is bit-identical.
    const PatchMatchResult again =
        arcmesh::patchMatch(cam0, sweepImage(image0), {source}, options, &sweep);
    require(again.pixels.size() == pm.pixels.size(), "Deterministic size.");
    for (std::size_t index = 0; index < pm.pixels.size(); ++index) {
        const auto& a = pm.pixels[index];
        const auto& b = again.pixels[index];
        require(a.valid == b.valid && a.support == b.support && a.depth == b.depth &&
                    a.normal.x == b.normal.x && a.normal.y == b.normal.y && a.normal.z == b.normal.z &&
                    a.cost == b.cost && a.secondCost == b.secondCost &&
                    a.confidence == b.confidence && a.consistent == b.consistent,
                "PatchMatch must be deterministic per seed.");
    }

    // A different seed converges to the same depths within one plane step.
    PatchMatchOptions otherSeed = options;
    otherSeed.seed = 42;
    const PatchMatchResult seeded =
        arcmesh::patchMatch(cam0, sweepImage(image0), {source}, otherSeed, &sweep);
    double maxSeedDiff = 0.0;
    for (std::size_t index = 0; index < pm.pixels.size(); ++index) {
        if (pm.pixels[index].valid && seeded.pixels[index].valid) {
            maxSeedDiff = std::max(maxSeedDiff,
                                   std::fabs(pm.pixels[index].depth - seeded.pixels[index].depth));
        }
    }
    require(maxSeedDiff < step, "Different seeds must converge within a plane step.");

    // Random init (no sweep prior) converges on all but a few texture-alias
    // outliers (the wallpaper is periodic, so a wrong depth can photometrically
    // near-match); the failure pattern is a small outlier tail, logged here.
    const PatchMatchResult noPrior =
        arcmesh::patchMatch(cam0, sweepImage(image0), {source}, options, nullptr);
    std::vector<double> noPriorErrors;
    for (std::uint32_t y = 2; y < kHeight - 2; ++y) {
        for (std::uint32_t x = 30; x < kWidth - 2; ++x) {
            const auto& pixel = noPrior.pixels[static_cast<std::size_t>(y) * noPrior.width + x];
            require(pixel.valid, "No-prior pixel must be valid on the exact plane.");
            noPriorErrors.push_back(std::fabs(pixel.depth - 2.0));
        }
    }
    std::sort(noPriorErrors.begin(), noPriorErrors.end());
    const double p99NoPrior =
        noPriorErrors[static_cast<std::size_t>(0.99 * (noPriorErrors.size() - 1))];
    const double meanNoPrior =
        std::accumulate(noPriorErrors.begin(), noPriorErrors.end(), 0.0) /
        static_cast<double>(noPriorErrors.size());
    const std::size_t outliersNoPrior =
        noPriorErrors.size() -
        (std::upper_bound(noPriorErrors.begin(), noPriorErrors.end(), step) - noPriorErrors.begin());
    require(p99NoPrior < step, "No-prior p99 error within one plane step.");
    require(meanNoPrior < 0.25 * step, "No-prior mean error well below the plane step.");
    require(static_cast<double>(outliersNoPrior) < 0.01 * static_cast<double>(noPriorErrors.size()),
            "No-prior outliers must be a logged minority (< 1%).");

    std::cout << "  two-view plane: max error " << maxError << ", mean " << meanError
              << " (sweep step " << step << "), no-prior p99 " << p99NoPrior << ", mean "
              << meanNoPrior << ", outliers " << outliersNoPrior << "/" << noPriorErrors.size()
              << ", min confidence " << minConfidence << ", mean confidence "
              << pm.stats.meanConfidence << ", iterations " << pm.stats.iterationsRun << '\n';
}

// Input validation.
void testTrimWorstSource()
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
    const SweepOptions options = defaultOptions(1.5, 2.5);
    const auto patch = arcmesh::makeReferencePatch(
        cam0, sweepImage(image0), options.patchRadius, options.flatVarianceEpsilon, 80, 60);
    const std::vector<SweepSourceView> three{{cam1, sweepImage(image1)},
                                             {cam2, sweepImage(image2)},
                                             {cam3, sweepImage(image3)}};
    const auto mean = arcmesh::scorePlaneHypothesis(cam0, patch, three, options,
                                                    {0.0, 0.0, 1.0}, 2.0, false);
    const auto trim = arcmesh::scorePlaneHypothesis(cam0, patch, three, options,
                                                    {0.0, 0.0, 1.0}, 2.0, true);
    require(mean.support == 3, "trim test: three supporting sources");
    require(trim.support == 3, "trim test: trim keeps the support count");
    require(trim.cost < mean.cost - 1e-6,
            "trim test: dropping the outlier source lowers the cost");

    const std::vector<SweepSourceView> two{{cam1, sweepImage(image1)},
                                           {cam3, sweepImage(image3)}};
    const auto twoMean = arcmesh::scorePlaneHypothesis(cam0, patch, two, options,
                                                       {0.0, 0.0, 1.0}, 2.0, false);
    const auto twoTrim = arcmesh::scorePlaneHypothesis(cam0, patch, two, options,
                                                       {0.0, 0.0, 1.0}, 2.0, true);
    requireNear(twoTrim.cost, twoMean.cost, 1e-12,
                "trim test: two sources keep the mean");
}

void testInvalidInputs()
{
    const Camera cam0 = testCamera(0, 0.0);
    const Camera cam1 = testCamera(1, 0.4);
    const std::vector<Surface> surfaces{{{0.0, 0.0, 1.0}, 2.0}};
    const auto image0 = renderSurfaces(cam0, surfaces);
    const auto image1 = renderSurfaces(cam1, surfaces);
    PatchMatchOptions options;
    options.minDepth = 1.5;
    options.maxDepth = 2.5;
    const std::vector<SweepSourceView> sources{{cam1, sweepImage(image1)}};

    expectThrow<std::invalid_argument>(
        [&] { (void)arcmesh::patchMatch(cam0, {nullptr, kWidth, kHeight}, sources, options); },
        "Null reference pixels must throw.");
    expectThrow<std::invalid_argument>(
        [&] { (void)arcmesh::patchMatch(cam0, {image0.data(), 100, kHeight}, sources, options); },
        "Reference image/camera size mismatch must throw.");
    expectThrow<std::invalid_argument>(
        [&] { (void)arcmesh::patchMatch(cam0, sweepImage(image0), {}, options); },
        "Empty source list must throw.");
    expectThrow<std::invalid_argument>(
        [&] {
            (void)arcmesh::patchMatch(cam0, sweepImage(image0),
                                      {{cam1, {image1.data(), kWidth, 100}}}, options);
        },
        "Source image/camera size mismatch must throw.");
    expectThrow<std::invalid_argument>(
        [&] {
            auto bad = options;
            bad.minDepth = 0.0;
            (void)arcmesh::patchMatch(cam0, sweepImage(image0), sources, bad);
        },
        "minDepth <= 0 must throw.");
    expectThrow<std::invalid_argument>(
        [&] {
            auto bad = options;
            bad.maxDepth = 1.0;
            (void)arcmesh::patchMatch(cam0, sweepImage(image0), sources, bad);
        },
        "maxDepth <= minDepth must throw.");
    expectThrow<std::invalid_argument>(
        [&] {
            auto bad = options;
            bad.iterations = 0;
            (void)arcmesh::patchMatch(cam0, sweepImage(image0), sources, bad);
        },
        "iterations 0 must throw.");
    expectThrow<std::invalid_argument>(
        [&] {
            auto bad = options;
            bad.patchRadius = 0;
            (void)arcmesh::patchMatch(cam0, sweepImage(image0), sources, bad);
        },
        "patchRadius 0 must throw.");
    expectThrow<std::invalid_argument>(
        [&] {
            auto bad = options;
            bad.minSupport = 0;
            (void)arcmesh::patchMatch(cam0, sweepImage(image0), sources, bad);
        },
        "minSupport 0 must throw.");
    expectThrow<std::invalid_argument>(
        [&] {
            auto bad = options;
            bad.occlusionMargin = 1.0;
            (void)arcmesh::patchMatch(cam0, sweepImage(image0), sources, bad);
        },
        "occlusionMargin >= 1 must throw.");
    expectThrow<std::invalid_argument>(
        [&] {
            auto bad = options;
            bad.perturbationDecay = 0.0;
            (void)arcmesh::patchMatch(cam0, sweepImage(image0), sources, bad);
        },
        "perturbationDecay 0 must throw.");
    expectThrow<std::invalid_argument>(
        [&] {
            auto bad = options;
            bad.consistencyEpsilon = -0.1;
            (void)arcmesh::patchMatch(cam0, sweepImage(image0), sources, bad);
        },
        "negative consistencyEpsilon must throw.");
    expectThrow<std::invalid_argument>(
        [&] {
            auto bad = options;
            bad.minConsistentViews = 0;
            (void)arcmesh::patchMatch(cam0, sweepImage(image0), sources, bad);
        },
        "minConsistentViews 0 must throw.");
    expectThrow<std::invalid_argument>(
        [&] {
            auto bad = options;
            bad.globalProposalFraction = 1.5;
            (void)arcmesh::patchMatch(cam0, sweepImage(image0), sources, bad);
        },
        "globalProposalFraction > 1 must throw.");
    expectThrow<std::invalid_argument>(
        [&] {
            Camera bad = cam0;
            bad.worldToCamera.rotation.at(0, 0) = 2.0;
            (void)arcmesh::patchMatch(bad, sweepImage(image0), sources, options);
        },
        "Non-rotation pose must throw.");
    expectThrow<std::invalid_argument>(
        [&] {
            SweepResult prior;
            prior.width = 10;
            prior.height = 10;
            prior.pixels.assign(100, arcmesh::SweepPixel{});
            (void)arcmesh::patchMatch(cam0, sweepImage(image0), sources, options, &prior);
        },
        "Mismatched sweep prior must throw.");
    expectThrow<std::invalid_argument>(
        [&] {
            PatchMatchResult pm;
            pm.width = kWidth;
            pm.height = kHeight;
            pm.pixels.assign(static_cast<std::size_t>(kWidth) * kHeight, arcmesh::PatchMatchPixel{});
            (void)arcmesh::compareWithSweep(pm, SweepResult{}, 0.1);
        },
        "Mismatched compare inputs must throw.");
    expectThrow<std::invalid_argument>(
        [&] {
            PatchMatchResult pm;
            pm.width = kWidth;
            pm.height = kHeight;
            pm.pixels.assign(static_cast<std::size_t>(kWidth) * kHeight, arcmesh::PatchMatchPixel{});
            SweepResult sw = arcmesh::sweepPlanes(cam0, sweepImage(image0), sources,
                                                  arcmesh::SweepOptions{});
            (void)arcmesh::compareWithSweep(pm, sw, -1.0);
        },
        "Negative tolerance must throw.");
}

// Slanted plane: with normal hypotheses PatchMatch must match the analytic
// camera-z at least as well as the fronto-parallel sweep and recover the true
// normal, which the T013 sweep cannot represent.
void testSlantedPlaneBeatsSweep()
{
    const double theta = 0.2;
    const Vec3 normal{std::sin(theta), 0.0, std::cos(theta)};
    const double d = 2.0 * std::cos(theta); // plane through (0, 0, 2)
    const Camera cam0 = testCamera(0, 0.0);
    const Camera cam1 = testCamera(1, 0.4);
    const std::vector<Surface> surfaces{{normal, d}};
    // High texture frequency: the slant shear across the 5x5 patch is
    // observable, so the normal hypothesis is constrained (at low frequency
    // the sweep test showed the shear is subpixel and normals are weakly
    // observable). The fronto-parallel sweep fails badly here.
    const auto image0 = renderSurfaces(cam0, surfaces, 80.0);
    const auto image1 = renderSurfaces(cam1, surfaces, 80.0);
    const auto map1 = analyticDepthMap(cam1, surfaces);
    const SweepSourceView source{cam1, sweepImage(image1), map1.data()};

    const SweepResult sweep =
        arcmesh::sweepPlanes(cam0, sweepImage(image0), {{cam1, sweepImage(image1)}},
                             defaultOptions(1.5, 2.5));
    const double step = sweep.stats.maxPlaneStep;

    PatchMatchOptions options;
    options.minDepth = 1.5;
    options.maxDepth = 2.5;
    options.iterations = 12;
    options.convergenceTolerance = 0.0;
    const PatchMatchResult pm =
        arcmesh::patchMatch(cam0, sweepImage(image0), {source}, options, &sweep);

    auto expectedZ = [&](std::uint32_t x, std::uint32_t y) {
        const Vec3 dir{(static_cast<double>(x) - kCx) / kFocal,
                       (static_cast<double>(y) - kCy) / kFocal, 1.0};
        return d / arcmesh::dot(normal, dir);
    };
    double sweepMax = 0.0;
    double pmMax = 0.0;
    double pmSum = 0.0;
    double sweepSum = 0.0;
    double normalAngleSum = 0.0;
    double normalAngleMax = 0.0;
    std::vector<double> normalAngles;
    std::size_t count = 0;
    for (std::uint32_t y = 2; y < kHeight - 2; ++y) {
        for (std::uint32_t x = 28; x < kWidth - 2; ++x) {
            const auto& p = pm.pixels[static_cast<std::size_t>(y) * pm.width + x];
            const auto& s = sweep.pixels[static_cast<std::size_t>(y) * sweep.width + x];
            require(p.valid && s.valid, "Slanted plane pixels must be valid in both.");
            const double z = expectedZ(x, y);
            sweepMax = std::max(sweepMax, std::fabs(s.depth - z));
            pmMax = std::max(pmMax, std::fabs(p.depth - z));
            sweepSum += std::fabs(s.depth - z);
            pmSum += std::fabs(p.depth - z);
            ++count;
            const double cosAngle = std::clamp(arcmesh::dot(p.normal, normal), -1.0, 1.0);
            const double angle = std::acos(cosAngle);
            normalAngleSum += angle;
            normalAngleMax = std::max(normalAngleMax, angle);
            normalAngles.push_back(angle);
            // Camera-z convention: off-center ray length differs from camera-z.
            if (x == 28 && y == 2) {
                const Vec3 dir{(static_cast<double>(x) - kCx) / kFocal,
                               (static_cast<double>(y) - kCy) / kFocal, 1.0};
                require(z * arcmesh::norm(dir) - z > 0.2,
                        "Corner must distinguish ray length from camera-z.");
                require(std::fabs(p.depth - z * arcmesh::norm(dir)) > 0.1,
                        "PatchMatch depth must be camera-z, not ray length.");
            }
        }
    }
    const double sweepMean = sweepSum / count;
    const double pmMean = pmSum / count;
    std::sort(normalAngles.begin(), normalAngles.end());
    const double normalAngleP95 =
        normalAngles[static_cast<std::size_t>(0.95 * (normalAngles.size() - 1))];
    require(pmMax < step, "PatchMatch slanted max error within one sweep plane step, got " +
                               std::to_string(pmMax) + " vs step " + std::to_string(step));
    require(pmMax <= sweepMax + 1e-12,
            "PatchMatch must be no worse than the sweep on the slanted plane.");
    require(pmMean < sweepMean, "PatchMatch mean error must beat the sweep on the slanted plane.");
    require(normalAngleMax < 12.0 * 3.14159265358979 / 180.0,
            "Recovered normal angle within 12 deg, max " +
                std::to_string(normalAngleMax * 180.0 / 3.14159265358979));
    require(normalAngleP95 < 5.0 * 3.14159265358979 / 180.0,
            "Normal angle p95 within 5 deg, got " +
                std::to_string(normalAngleP95 * 180.0 / 3.14159265358979));
    require(normalAngleSum / count < 3.0 * 3.14159265358979 / 180.0,
            "Mean normal angle within 3 deg.");

    const auto comparison = arcmesh::compareWithSweep(pm, sweep, 2.0 * step);
    require(comparison.bothValid >= count, "Both-valid count covers the asserted region.");
    require(comparison.bothValid + comparison.patchMatchOnly + comparison.sweepOnly +
                    comparison.bothInvalid ==
                pm.stats.pixelCount,
            "Comparison buckets must partition the image.");
    require(comparison.bothInvalid <=
                pm.stats.borderCount + pm.stats.flatCount + pm.stats.lowSupportCount,
            "Both-invalid cannot exceed the PatchMatch invalid count.");
    std::cout << "  slanted plane: sweep max " << sweepMax << " mean " << sweepMean << ", patchmatch max "
              << pmMax << " mean " << pmMean << " (step " << step << "), normal angle mean "
              << normalAngleSum / count * 180.0 / 3.14159265358979 << " deg, max "
              << normalAngleMax * 180.0 / 3.14159265358979 << " deg, agree "
              << comparison.agree << "/" << comparison.bothValid << '\n';
}

// Convergence control: the run stops early when the mean cost barely moves and
// always runs all iterations when the tolerance is zero; more iterations never
// increase the mean cost on the exact plane.
void testConvergenceAndIterations()
{
    const Camera cam0 = testCamera(0, 0.0);
    const Camera cam1 = testCamera(1, 0.4);
    const std::vector<Surface> surfaces{{{0.0, 0.0, 1.0}, 2.0}};
    const auto image0 = renderSurfaces(cam0, surfaces);
    const auto image1 = renderSurfaces(cam1, surfaces);
    const std::vector<SweepSourceView> sources{{cam1, sweepImage(image1)}};

    PatchMatchOptions base;
    base.minDepth = 1.5;
    base.maxDepth = 2.5;
    base.convergenceTolerance = 0.0; // never stop early

    PatchMatchOptions four = base;
    four.iterations = 4;
    const PatchMatchResult run4 = arcmesh::patchMatch(cam0, sweepImage(image0), sources, four);
    require(run4.stats.iterationsRun == 4, "Zero tolerance must run all iterations.");

    PatchMatchOptions eight = base;
    eight.iterations = 8;
    const PatchMatchResult run8 = arcmesh::patchMatch(cam0, sweepImage(image0), sources, eight);
    require(run8.stats.iterationsRun == 8, "Zero tolerance must run all iterations.");
    require(run8.stats.meanCost <= run4.stats.meanCost + 1e-12,
            "More iterations must not increase the mean cost.");

    PatchMatchOptions loose = base;
    loose.iterations = 8;
    loose.convergenceTolerance = 1e9; // stop at the first check (iteration 1)
    const PatchMatchResult early = arcmesh::patchMatch(cam0, sweepImage(image0), sources, loose);
    require(early.stats.iterationsRun == 2,
            "Huge tolerance must stop after the second iteration, got " +
                std::to_string(early.stats.iterationsRun));
    std::cout << "  convergence: itersRun 4/8/early=" << run4.stats.iterationsRun << '/'
              << run8.stats.iterationsRun << '/' << early.stats.iterationsRun << ", meanCost "
              << run4.stats.meanCost << " -> " << run8.stats.meanCost << '\n';
}

// compareWithSweep on fabricated results: exact bucket accounting.
void testCompareWithSweepFabricated()
{
    PatchMatchResult pm;
    pm.width = 4;
    pm.height = 1;
    pm.pixels.resize(4);
    pm.pixels[0].valid = true;
    pm.pixels[0].depth = 2.0;
    pm.pixels[1].valid = true;
    pm.pixels[1].depth = 2.005;
    pm.pixels[2].valid = false;
    pm.pixels[3].valid = true;
    pm.pixels[3].depth = 3.0;

    SweepResult sweep;
    sweep.width = 4;
    sweep.height = 1;
    sweep.pixels.resize(4);
    sweep.pixels[0].valid = true;
    sweep.pixels[0].depth = 2.0;
    sweep.pixels[1].valid = true;
    sweep.pixels[1].depth = 2.1;
    sweep.pixels[2].valid = true;
    sweep.pixels[2].depth = 2.0;
    sweep.pixels[3].valid = false;

    const auto c = arcmesh::compareWithSweep(pm, sweep, 0.01);
    require(c.bothValid == 2 && c.agree == 1 && c.disagree == 1, "Both-valid buckets.");
    require(c.patchMatchOnly == 1 && c.sweepOnly == 1 && c.bothInvalid == 0, "One-sided buckets.");
    requireNear(c.maxDepthDiff, 0.095, 1e-12, "Max depth diff.");
    requireNear(c.meanDepthDiff, 0.0475, 1e-12, "Mean depth diff.");
    requireNear(c.tolerance, 0.01, 1e-15, "Tolerance recorded.");
    std::cout << "  compareWithSweep fabricated: bothValid " << c.bothValid << ", agree "
              << c.agree << ", disagree " << c.disagree << ", pmOnly " << c.patchMatchOnly
              << ", sweepOnly " << c.sweepOnly << ", maxDiff " << c.maxDepthDiff << '\n';
}

// Occlusion scene (near plane z=1 covering world x<0.05 over a far plane
// z=2, same wallpaper, freq 20), reference cam1, exact analytic depth maps on
// the sources. PatchMatch must recover the far band via the unoccluded cam2,
// vote geometry-consistent there, and a corrupted cam2 map must flip exactly
// those votes to inconsistent while lowering confidence.
void testGeometryConsistency()
{
    const Camera cam0 = testCamera(0, 0.0);
    const Camera cam1 = testCamera(1, 0.4); // reference
    const Camera cam2 = testCamera(2, 0.8);
    const std::vector<Surface> surfaces{{{0.0, 0.0, 1.0}, 1.0, -std::numeric_limits<double>::infinity(), 0.05},
                                        {{0.0, 0.0, 1.0}, 2.0}};
    const auto image0 = renderSurfaces(cam0, surfaces, 20.0);
    const auto image1 = renderSurfaces(cam1, surfaces, 20.0);
    const auto image2 = renderSurfaces(cam2, surfaces, 20.0);
    const auto map0 = analyticDepthMap(cam0, surfaces);
    const auto map2 = analyticDepthMap(cam2, surfaces);
    auto map2Corrupt = map2;
    for (auto& entry : map2Corrupt) {
        if (entry.valid) {
            entry.depth += 0.3;
        }
    }

    const auto trueDepth = [](std::uint32_t u) {
        return (0.4 + (static_cast<double>(u) - kCx) / kFocal < 0.05) ? 1.0 : 2.0;
    };
    const auto farOccludedInCam0 = [](std::uint32_t u) {
        const double farX = 0.4 + 2.0 * (static_cast<double>(u) - kCx) / kFocal;
        return farX / 2.0 < 0.05;
    };
    const auto straddleZone = [](std::uint32_t u) {
        return (u >= 33 && u <= 37) || (u >= 84 && u <= 89);
    };

    const auto sweepOptions = defaultOptions(1.5, 4.0);
    const SweepResult prior =
        arcmesh::sweepPlanes(cam1, sweepImage(image1),
                             {{cam0, sweepImage(image0)}, {cam2, sweepImage(image2)}},
                             sweepOptions);
    const double step = prior.stats.maxPlaneStep;

    PatchMatchOptions options;
    options.minDepth = 1.5;
    options.maxDepth = 4.0;
    options.iterations = 8;
    options.convergenceTolerance = 0.0;

    const PatchMatchResult clean = arcmesh::patchMatch(
        cam1, sweepImage(image1),
        {{cam0, sweepImage(image0), map0.data()}, {cam2, sweepImage(image2), map2.data()}},
        options, &prior);

    // Unoccluded far region: exact depth, geometry-consistent via cam2/cam0.
    std::size_t unoccluded = 0;
    for (std::uint32_t y = 2; y < kHeight - 2; ++y) {
        for (std::uint32_t x = 64; x <= 131; ++x) {
            if (straddleZone(x)) {
                continue;
            }
            const auto& pixel = clean.pixels[static_cast<std::size_t>(y) * clean.width + x];
            require(pixel.valid, "Unoccluded far pixel must be valid.");
            requireNear(pixel.depth, 2.0, 2.0 * step, "Unoccluded far depth.");
            require(pixel.consistent && pixel.consistentViews >= 1,
                    "Unoccluded far pixel must be geometry-consistent.");
            ++unoccluded;
        }
    }
    require(unoccluded > 500, "Unoccluded region must be substantial.");

    // Occluded-in-cam0 far band: recovered via cam2 at the true depth and
    // consistent, or invalid — never a confident wrong depth.
    std::size_t bandTotal = 0;
    std::size_t recovered = 0;
    for (std::uint32_t y = 2; y < kHeight - 2; ++y) {
        for (std::uint32_t x = 2; x < kWidth - 2; ++x) {
            if (straddleZone(x) || trueDepth(x) != 2.0 || !farOccludedInCam0(x)) {
                continue;
            }
            ++bandTotal;
            const auto& pixel = clean.pixels[static_cast<std::size_t>(y) * clean.width + x];
            if (pixel.valid) {
                require(std::fabs(pixel.depth - 2.0) <= 4.0 * step,
                        "Recovered band pixel must sit at the far depth, got " +
                            std::to_string(pixel.depth));
                require(pixel.consistent,
                        "Band pixel recovered via cam2 must be consistent (cam0 occluded).");
                ++recovered;
            }
        }
    }
    require(bandTotal > 500, "Occlusion band must be substantial.");
    require(static_cast<double>(recovered) >= 0.9 * static_cast<double>(bandTotal),
            "At least 90% of the band must recover depth 2 via cam2, got " +
                std::to_string(recovered) + "/" + std::to_string(bandTotal));

    // Corrupted cam2 map: band pixels lose their only consistency vote.
    const PatchMatchResult corrupt = arcmesh::patchMatch(
        cam1, sweepImage(image1),
        {{cam0, sweepImage(image0), map0.data()}, {cam2, sweepImage(image2), map2Corrupt.data()}},
        options, &prior);
    require(corrupt.stats.inconsistentCount > clean.stats.inconsistentCount + 500,
            "Corrupted cam2 map must mark the band inconsistent: clean " +
                std::to_string(clean.stats.inconsistentCount) + " vs corrupt " +
                std::to_string(corrupt.stats.inconsistentCount));
    require(corrupt.stats.meanConfidence < clean.stats.meanConfidence,
            "Corrupted map must lower the mean confidence.");

    // geometryCheck off: no inconsistency is ever recorded.
    PatchMatchOptions noCheck = options;
    noCheck.geometryCheck = false;
    const PatchMatchResult unchecked = arcmesh::patchMatch(
        cam1, sweepImage(image1),
        {{cam0, sweepImage(image0), map0.data()}, {cam2, sweepImage(image2), map2Corrupt.data()}},
        noCheck, &prior);
    require(unchecked.stats.inconsistentCount == 0, "geometryCheck off records no inconsistency.");
    for (std::size_t index = 0; index < unchecked.pixels.size(); ++index) {
        if (unchecked.pixels[index].valid) {
            require(unchecked.pixels[index].consistent, "Vacuous consistency must be true.");
        }
    }
    std::cout << "  consistency: band " << bandTotal << ", recovered " << recovered
              << ", inconsistent clean " << clean.stats.inconsistentCount << " vs corrupt "
              << corrupt.stats.inconsistentCount << ", meanConf " << clean.stats.meanConfidence
              << " -> " << corrupt.stats.meanConfidence << '\n';
}

// Fully occluded band pixels (every hypothesis occluded in the only mapped
// source) must be invalid with support 0, not locked onto the occluder.
void testOcclusionMapsReject()
{
    const Camera cam0 = testCamera(0, 0.0);
    const Camera cam1 = testCamera(1, 0.4); // reference
    const std::vector<Surface> surfaces{{{0.0, 0.0, 1.0}, 1.0, -std::numeric_limits<double>::infinity(), 0.05},
                                        {{0.0, 0.0, 1.0}, 2.0}};
    const auto image0 = renderSurfaces(cam0, surfaces, 20.0);
    const auto image1 = renderSurfaces(cam1, surfaces, 20.0);
    const auto map0 = analyticDepthMap(cam0, surfaces);

    PatchMatchOptions options;
    options.minDepth = 1.5;
    options.maxDepth = 4.0;
    options.iterations = 6;
    options.convergenceTolerance = 0.0;
    const PatchMatchResult pm = arcmesh::patchMatch(
        cam1, sweepImage(image1), {{cam0, sweepImage(image0), map0.data()}}, options, nullptr);

    // For 44 <= u <= 47 every hypothesis in [1.5, 4] projects into cam0's
    // clean near-plane region and is occluded (same geometry as the T013 test).
    std::size_t fullBand = 0;
    for (std::uint32_t y = 2; y < kHeight - 2; ++y) {
        for (std::uint32_t x = 44; x <= 47; ++x) {
            const auto& pixel = pm.pixels[static_cast<std::size_t>(y) * pm.width + x];
            require(!pixel.valid && pixel.support == 0,
                    "Fully occluded pixel must be invalid with support 0.");
            ++fullBand;
        }
    }
    require(fullBand > 300, "Fully occluded band must be substantial.");
    std::cout << "  occlusion reject: fully occluded invalid " << fullBand << " pixels\n";
}

// Confidence separates unambiguous matches from photometrically ambiguous
// ones: on the same-wallpaper occlusion band (wrong and right depths both
// near-zero cost) the mean confidence must drop well below the unoccluded
// region's.
void testConfidenceAmbiguity()
{
    const Camera cam0 = testCamera(0, 0.0);
    const Camera cam1 = testCamera(1, 0.4); // reference
    const std::vector<Surface> surfaces{{{0.0, 0.0, 1.0}, 1.0, -std::numeric_limits<double>::infinity(), 0.05},
                                        {{0.0, 0.0, 1.0}, 2.0}};
    const auto image0 = renderSurfaces(cam0, surfaces, 20.0);
    const auto image1 = renderSurfaces(cam1, surfaces, 20.0);

    const auto farOccludedInCam0 = [](std::uint32_t u) {
        const double farX = 0.4 + 2.0 * (static_cast<double>(u) - kCx) / kFocal;
        return farX / 2.0 < 0.05;
    };
    const auto straddleZone = [](std::uint32_t u) {
        return (u >= 33 && u <= 37) || (u >= 84 && u <= 89);
    };

    PatchMatchOptions options;
    options.minDepth = 1.5;
    options.maxDepth = 4.0;
    options.iterations = 8;
    options.convergenceTolerance = 0.0;
    options.geometryCheck = false; // no maps: isolate the photometric confidence
    const PatchMatchResult pm =
        arcmesh::patchMatch(cam1, sweepImage(image1), {{cam0, sweepImage(image0)}}, options,
                            nullptr);

    double bandSum = 0.0;
    std::size_t bandCount = 0;
    double clearSum = 0.0;
    std::size_t clearCount = 0;
    for (std::uint32_t y = 2; y < kHeight - 2; ++y) {
        for (std::uint32_t x = 2; x < kWidth - 2; ++x) {
            if (straddleZone(x)) {
                continue;
            }
            const auto& pixel = pm.pixels[static_cast<std::size_t>(y) * pm.width + x];
            if (!pixel.valid) {
                continue;
            }
            if (farOccludedInCam0(x) && x <= 60) {
                bandSum += pixel.confidence;
                ++bandCount;
            } else if (!farOccludedInCam0(x) && x >= 64 && x <= 131) {
                clearSum += pixel.confidence;
                ++clearCount;
            }
        }
    }
    require(bandCount > 500 && clearCount > 500, "Both regions must be substantial.");
    const double bandMean = bandSum / bandCount;
    const double clearMean = clearSum / clearCount;
    require(clearMean > 0.9, "Unoccluded region must be highly confident, got " +
                                 std::to_string(clearMean));
    require(bandMean < clearMean - 0.2,
            "Ambiguous band confidence must drop well below the clear region: band " +
                std::to_string(bandMean) + " vs clear " + std::to_string(clearMean));
    std::cout << "  confidence: ambiguous band " << bandMean << " (" << bandCount
              << " px) vs unoccluded " << clearMean << " (" << clearCount << " px)\n";
}

template <class Action>
void run(std::string_view name, Action action)
{
    action();
    std::cout << "PASS " << name << '\n';
}

} // namespace

// Parallel determinism: at 200x200 PatchMatch crosses its row-parallel
// threshold (init, checkerboard passes, finalization), so two runs must
// agree bit for bit. Guards the row-barrier pass semantics (diagonal reads
// must observe the same updated/unupdated state as the serial scan) and
// the serial statistics reductions.
void testParallelDeterminism()
{
    const Camera cam0 = testCamera(0, 0.0, 0.0, 200, 200);
    const Camera cam1 = testCamera(1, 0.4, 0.0, 200, 200);
    const std::vector<Surface> surfaces{{{0.0, 0.0, 1.0}, 2.0}};
    const auto image0 = renderSurfaces(cam0, surfaces);
    const auto image1 = renderSurfaces(cam1, surfaces);
    const auto map1 = analyticDepthMap(cam1, surfaces);
    const SweepSourceView source{cam1, sweepImage(image1, 200, 200), map1.data()};
    const SweepResult sweep =
        arcmesh::sweepPlanes(cam0, sweepImage(image0, 200, 200),
                             {{cam1, sweepImage(image1, 200, 200)}}, defaultOptions(1.5, 2.5));
    PatchMatchOptions options;
    options.minDepth = 1.5;
    options.maxDepth = 2.5;
    options.iterations = 8;
    const PatchMatchResult first =
        arcmesh::patchMatch(cam0, sweepImage(image0, 200, 200), {source}, options, &sweep);
    const PatchMatchResult second =
        arcmesh::patchMatch(cam0, sweepImage(image0, 200, 200), {source}, options, &sweep);
    require(first.stats.iterationsRun == second.stats.iterationsRun &&
                first.stats.validCount == second.stats.validCount &&
                first.stats.borderCount == second.stats.borderCount &&
                first.stats.flatCount == second.stats.flatCount &&
                first.stats.lowSupportCount == second.stats.lowSupportCount &&
                first.stats.inconsistentCount == second.stats.inconsistentCount &&
                first.stats.lowConfidenceCount == second.stats.lowConfidenceCount &&
                first.stats.meanCost == second.stats.meanCost &&
                first.stats.meanSupport == second.stats.meanSupport &&
                first.stats.meanConfidence == second.stats.meanConfidence,
            "Parallel PatchMatch statistics must be identical across runs.");
    require(first.pixels.size() == second.pixels.size(), "Parallel PatchMatch pixel count.");
    for (std::size_t i = 0; i < first.pixels.size(); ++i) {
        const auto& a = first.pixels[i];
        const auto& b = second.pixels[i];
        require(a.valid == b.valid && a.consistent == b.consistent &&
                    a.support == b.support && a.consistentViews == b.consistentViews &&
                    a.depth == b.depth && a.inverseDepth == b.inverseDepth &&
                    a.normal.x == b.normal.x && a.normal.y == b.normal.y &&
                    a.normal.z == b.normal.z && a.cost == b.cost &&
                    a.secondCost == b.secondCost && a.confidence == b.confidence,
                "Parallel PatchMatch pixels must be identical across runs.");
    }
}

void testPartialLaunch()
{
    for (int failAt = 0; failAt < 3; ++failAt) {
        std::atomic<int> entered{0};
        std::atomic<int> finished{0};
        auto worker = [&](std::size_t) { ++entered; };
        int launched = 0;
        try {
            arcmesh::detail::runDenseTeam(4, worker, [&](auto task) {
                if (launched++ == failAt) {
                    throw std::runtime_error("launch failed");
                }
                return std::jthread([&, task] {
                    task();
                    ++finished;
                });
            });
        } catch (const std::runtime_error& error) {
            require(std::string_view(error.what()) == "launch failed", "Wrong launch error");
            require(entered == 0 && finished == failAt, "Partial team entered or leaked");
            continue;
        }
        require(false, "Missing launch error");
    }
}

int main()
{
    try {
        run("two-view exact plane, conventions, determinism", testTwoViewPlaneExact);
        run("slanted plane beats sweep", testSlantedPlaneBeatsSweep);
        run("convergence and iterations", testConvergenceAndIterations);
        run("compare with sweep fabricated", testCompareWithSweepFabricated);
        run("geometry consistency votes", testGeometryConsistency);
        run("occlusion maps reject", testOcclusionMapsReject);
        run("confidence ambiguity", testConfidenceAmbiguity);
        run("trim worst source", testTrimWorstSource);
        run("invalid inputs", testInvalidInputs);
        run("partial team cancellation and join", testPartialLaunch);
        run("parallel determinism (200x200)", testParallelDeterminism);
        std::cout << "All PatchMatch tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "PatchMatch test failed: " << error.what() << '\n';
        return 1;
    }
}
