// W1 native alignment tests: the linear algebra, two-view geometry, PnP and bundle
// adjustment against synthetic scenes with known ground truth, the degenerate and
// rejection cases, an end-to-end run over rendered synthetic images (deterministic, so
// no real-capture claim is made), input-order independence, and the COLMAP text export
// read back through the existing importer.

#include "colmap/diagnostics.h"
#include "colmap/model.h"
#include "geometry/camera.h"
#include "geometry/se3.h"
#include "sfm/features.h"
#include "sfm/five_point.h"
#include "sfm/incremental.h"
#include "sfm/linalg.h"
#include "sfm/matching.h"
#include "sfm/model.h"
#include "sfm/solve.h"
#include "sfm/verify_opencv.h"
#include "sfm/two_view.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _MSC_VER
#include <crtdbg.h>
#endif

namespace {

using namespace arcmesh;
using namespace arcmesh::sfm;

void require(bool condition, const std::string& message)
{
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <class Action>
void expectThrow(Action action, const std::string& message)
{
    try {
        action();
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error("expected an exception: " + message);
}

constexpr double kPi = 3.14159265358979323846;

// A camera looking at the origin from a given azimuth/elevation and radius.
[[nodiscard]] Rigid3 lookAt(double azimuth, double elevation, double radius)
{
    const double ce = std::cos(elevation);
    Vec3 center{radius * ce * std::cos(azimuth), radius * ce * std::sin(azimuth),
                radius * std::sin(elevation)};
    Vec3 forward = normalized(Vec3{0.0, 0.0, 0.0} - center);
    Vec3 right = normalized(cross(forward, Vec3{0.0, 0.0, 1.0}));
    Vec3 down = cross(forward, right);
    // World-to-camera rotation rows are right/down/forward, so the camera looks along
    // +z in its own frame and the determinant is +1.
    Mat3 rotation;
    const double rightComponents[3] = {right.x, right.y, right.z};
    const double downComponents[3] = {down.x, down.y, down.z};
    const double forwardComponents[3] = {forward.x, forward.y, forward.z};
    for (std::size_t column = 0; column < 3; ++column) {
        rotation.at(0, column) = rightComponents[column];
        rotation.at(1, column) = downComponents[column];
        rotation.at(2, column) = forwardComponents[column];
    }
    const Vec3 translation = rotation * (Vec3{0.0, 0.0, 0.0} - center);
    return {rotation, translation};
}

[[nodiscard]] Intrinsics testIntrinsics(std::uint32_t size, double focalFactor)
{
    return priorIntrinsics(size, size, focalFactor);
}

void testLinalg()
{
    std::vector<std::vector<double>> matrix = {{4.0, 1.0, 0.0}, {1.0, 3.0, 1.0}, {0.0, 1.0, 2.0}};
    std::vector<std::vector<double>> vectors;
    const auto values = jacobiEigen(matrix, vectors);
    require(values.size() == 3, "three eigenvalues");
    for (std::size_t index = 1; index < values.size(); ++index) {
        require(values[index - 1] <= values[index], "eigenvalues sorted ascending");
    }
    // A v = lambda v for each pair.
    for (std::size_t column = 0; column < 3; ++column) {
        for (std::size_t row = 0; row < 3; ++row) {
            double sum = 0.0;
            for (std::size_t inner = 0; inner < 3; ++inner) {
                sum += matrix[row][inner] * vectors[inner][column];
            }
            require(std::fabs(sum - values[column] * vectors[row][column]) < 1e-9,
                    "eigenpair residual");
        }
    }
    std::vector<double> direction;
    require(smallestEigenvector(matrix, direction), "smallest eigenvector exists");
    std::vector<double> rhs = {1.0, 2.0, 3.0};
    std::vector<double> solution;
    require(choleskySolve(matrix, rhs, solution), "cholesky solve");
    for (std::size_t row = 0; row < 3; ++row) {
        double sum = 0.0;
        for (std::size_t column = 0; column < 3; ++column) {
            sum += matrix[row][column] * solution[column];
        }
        require(std::fabs(sum - rhs[row]) < 1e-9, "cholesky residual");
    }
    std::vector<std::vector<double>> singular = {{1.0, 2.0}, {2.0, 4.0}};
    require(!choleskySolve(singular, {1.0, 1.0}, solution),
            "a singular matrix must not solve");
    expectThrow([&] { jacobiEigen({{1.0, 2.0}, {3.0, 4.0}}, vectors); },
                "a non-symmetric matrix must be refused");
    {
        // The eigenvector matrix must be orthonormal: pose recovery depends on it.
        double worst = 0.0;
        for (std::size_t a = 0; a < 3; ++a) {
            for (std::size_t b = 0; b < 3; ++b) {
                double sum = 0.0;
                for (std::size_t k = 0; k < 3; ++k) {
                    sum += vectors[k][a] * vectors[k][b];
                }
                worst = std::max(worst, std::fabs(sum - (a == b ? 1.0 : 0.0)));
            }
        }
        require(worst < 1e-9, "eigenvectors are orthonormal");
    }
    std::cout << "PASS linalg\n";
}

// choleskyFactorize + choleskySolveLower is the bundle-adjustment point-block fast path:
// one factor per 3x3 Hessian serves the gradient, three identity columns and the later
// back-substitution. It must be bit-identical to calling choleskySolve for every RHS.
void testCholeskyFactorReuse()
{
    auto sameBits = [](double first, double second) {
        return std::bit_cast<std::uint64_t>(first) == std::bit_cast<std::uint64_t>(second);
    };
    const std::vector<std::vector<std::vector<double>>> matrices = {
        {{4.0, 1.0, 0.0}, {1.0, 3.0, 1.0}, {0.0, 1.0, 2.0}},
        {{1e-6, 2e-7, -1e-7}, {2e-7, 3e-6, 4e-7}, {-1e-7, 4e-7, 2e-6}},
        {{120.5, -3.25, 7.125}, {-3.25, 88.75, 2.5}, {7.125, 2.5, 64.25}},
    };
    const std::vector<std::vector<double>> rightHandSides = {
        {1.0, 2.0, 3.0}, {0.0, 0.0, 0.0}, {-4.5, 0.25, 9.0}, {1e-3, -2e-3, 3e-3}};
    for (const auto& matrix : matrices) {
        std::vector<std::vector<double>> factor;
        require(choleskyFactorize(matrix, factor), "cholesky factorize");
        require(factor.size() == 3, "cholesky factor shape");
        for (const auto& rhs : rightHandSides) {
            std::vector<double> direct;
            std::vector<double> reused;
            require(choleskySolve(matrix, rhs, direct), "direct cholesky solve");
            require(choleskySolveLower(factor, rhs, reused), "factor reuse solve");
            for (std::size_t row = 0; row < 3; ++row) {
                require(sameBits(direct[row], reused[row]),
                        "factor reuse must reproduce every solution bit");
            }
        }
        for (std::size_t column = 0; column < 3; ++column) {
            std::vector<double> unit(3, 0.0);
            unit[column] = 1.0;
            std::vector<double> direct;
            std::vector<double> reused;
            require(choleskySolve(matrix, unit, direct), "identity column direct solve");
            require(choleskySolveLower(factor, unit, reused), "identity column reused solve");
            for (std::size_t row = 0; row < 3; ++row) {
                require(sameBits(direct[row], reused[row]),
                        "identity columns must reproduce every solution bit");
            }
        }
    }
    // Fail closed for the same inputs choleskySolve rejects.
    std::vector<std::vector<double>> factor;
    std::vector<double> solution;
    const std::vector<std::vector<double>> singular = {
        {1.0, 2.0, 2.0}, {2.0, 4.0, 4.0}, {2.0, 4.0, 4.0}};
    require(!choleskyFactorize(singular, factor), "a singular matrix must not factor");
    require(factor.empty(), "a failed factorization must leave no usable factor");
    require(!choleskySolveLower(factor, {1.0, 1.0, 1.0}, solution),
            "an empty factor must not solve");
    const std::vector<std::vector<double>> lateSingular = {
        {1.0, 1.0, 0.0}, {1.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
    require(!choleskyFactorize(lateSingular, factor),
            "a matrix that loses positive definiteness at a later pivot must not factor");
    require(factor.empty(), "a late failed factorization must leave no usable factor");
    require(!choleskySolveLower(factor, {1.0, 1.0, 1.0}, solution),
            "a late failed factor must not solve");
    const std::vector<std::vector<double>> nonFinite = {
        {1.0, 0.0, 0.0}, {0.0, std::numeric_limits<double>::infinity(), 0.0}, {0.0, 0.0, 1.0}};
    require(!choleskyFactorize(nonFinite, factor), "a non-finite matrix must not factor");
    require(factor.empty(), "a non-finite factorization must leave no usable factor");
    const std::vector<std::vector<double>> nonSymmetric = {
        {1.0, 2.0, 0.0}, {3.0, 4.0, 0.0}, {0.0, 0.0, 1.0}};
    require(!choleskyFactorize(nonSymmetric, factor),
            "a non-symmetric matrix must not factor");
    require(factor.empty(), "a non-symmetric factorization must leave no usable factor");
    // A 2x2 SPD block exercises the general-n path as well.
    {
        const std::vector<std::vector<double>> small = {{4.0, 1.0}, {1.0, 3.0}};
        const std::vector<double> smallRhs = {1.0, -2.0};
        std::vector<std::vector<double>> smallFactor;
        std::vector<double> direct;
        std::vector<double> reused;
        require(choleskyFactorize(small, smallFactor), "2x2 factorize");
        require(choleskySolve(small, smallRhs, direct), "2x2 direct solve");
        require(choleskySolveLower(smallFactor, smallRhs, reused), "2x2 factor reuse solve");
        for (std::size_t row = 0; row < 2; ++row) {
            require(sameBits(direct[row], reused[row]), "2x2 factor reuse bit parity");
        }
    }
    std::cout << "PASS choleskyFactorReuse\n";
}

// Fixed-intrinsics and frozen-block behavior must survive the point-factor fast path:
// frozen points and poses must stay bit-identical, and fixed intrinsics must not move.
void testBundleFrozenBlocks()
{
    const std::uint32_t size = 640;
    const Intrinsics intrinsics = testIntrinsics(size, 1.2);
    std::mt19937 rng(31u);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::vector<Vec3> points;
    for (int index = 0; index < 80; ++index) {
        const double theta = unit(rng) * 2.0 * kPi;
        const double z = 2.0 * unit(rng) - 1.0;
        const double r = std::sqrt(std::max(0.0, 1.0 - z * z));
        points.push_back({r * std::cos(theta), r * std::sin(theta), z});
    }
    auto makeModel = [&](std::vector<SfmImage>& images, std::vector<SfmPoint>& modelPoints,
                         std::vector<BaObservation>& observations) {
        images.clear();
        modelPoints.clear();
        observations.clear();
        for (int view = 0; view < 3; ++view) {
            SfmImage image;
            image.id = static_cast<std::uint64_t>(view + 1);
            image.name = "frozen-view" + std::to_string(view);
            image.camera.id = 1;
            image.camera.width = size;
            image.camera.height = size;
            image.camera.intrinsics = intrinsics;
            image.camera.worldToCamera = lookAt(view * 18.0 * kPi / 180.0, 0.2, 3.0);
            image.registered = true;
            images.push_back(image);
        }
        std::uniform_real_distribution<double> noise(-0.25, 0.25);
        for (const Vec3& point : points) {
            std::vector<TrackObservation> track;
            std::vector<BaObservation> candidate;
            for (std::size_t view = 0; view < images.size(); ++view) {
                const ProjectedPoint projected = project(images[view].camera, point);
                if (!projected.valid || !inImage(images[view].camera, projected.u, projected.v)) {
                    continue;
                }
                track.push_back({images[view].id, static_cast<std::uint32_t>(view * 1000)});
                candidate.push_back({view, 0, {projected.u + noise(rng), projected.v + noise(rng)}});
            }
            if (track.size() < 2) {
                continue;
            }
            SfmPoint modelPoint;
            modelPoint.position = point + Vec3{0.01 * unit(rng) - 0.005, 0.01 * unit(rng) - 0.005,
                                               0.01 * unit(rng) - 0.005};
            modelPoint.observations = track;
            const std::size_t pointIndex = modelPoints.size();
            for (BaObservation& observation : candidate) {
                observation.pointIndex = pointIndex;
                observations.push_back(observation);
            }
            modelPoints.push_back(modelPoint);
        }
    };
    auto samePose = [](const Rigid3& first, const Rigid3& second) {
        for (std::size_t index = 0; index < 9; ++index) {
            if (first.rotation.m[index] != second.rotation.m[index]) {
                return false;
            }
        }
        return first.translation.x == second.translation.x &&
               first.translation.y == second.translation.y &&
               first.translation.z == second.translation.z;
    };
    std::vector<SfmImage> images;
    std::vector<SfmPoint> modelPoints;
    std::vector<BaObservation> observations;
    makeModel(images, modelPoints, observations);
    require(modelPoints.size() > 30, "frozen-block scene has enough points");

    // Fixed intrinsics: the shared calibration must be untouched.
    {
        std::vector<SfmImage> runImages = images;
        std::vector<SfmPoint> runPoints = modelPoints;
        BaOptions options;
        const std::vector<Intrinsics> before = [&] {
            std::vector<Intrinsics> values;
            for (const SfmImage& image : runImages) {
                values.push_back(image.camera.intrinsics);
            }
            return values;
        }();
        const BaResult result = bundleAdjust(runImages, runPoints, observations, options);
        require(result.ok, "fixed-intrinsics BA succeeds: " + result.rejection);
        require(result.finalCost < result.initialCost, "fixed-intrinsics BA reduces cost");
        for (std::size_t index = 0; index < runImages.size(); ++index) {
            const Intrinsics& now = runImages[index].camera.intrinsics;
            require(now.fx == before[index].fx && now.fy == before[index].fy &&
                        now.cx == before[index].cx && now.cy == before[index].cy &&
                        now.k1 == before[index].k1 && now.k2 == before[index].k2,
                    "fixed intrinsics must stay bit-identical");
        }
    }
    // Frozen points: poses may move, point positions must not.
    {
        std::vector<SfmImage> runImages = images;
        std::vector<SfmPoint> runPoints = modelPoints;
        BaOptions options;
        options.refinePoints = false;
        const std::vector<Vec3> before = [&] {
            std::vector<Vec3> values;
            for (const SfmPoint& point : runPoints) {
                values.push_back(point.position);
            }
            return values;
        }();
        const BaResult result = bundleAdjust(runImages, runPoints, observations, options);
        require(result.ok, "frozen-point BA succeeds: " + result.rejection);
        require(result.finalCost < result.initialCost, "frozen-point BA reduces cost");
        for (std::size_t index = 0; index < runPoints.size(); ++index) {
            require(runPoints[index].position.x == before[index].x &&
                        runPoints[index].position.y == before[index].y &&
                        runPoints[index].position.z == before[index].z,
                    "frozen points must stay bit-identical");
        }
    }
    // Frozen poses: points may move, camera poses must not.
    {
        std::vector<SfmImage> runImages = images;
        std::vector<SfmPoint> runPoints = modelPoints;
        BaOptions options;
        options.refinePoses = false;
        const std::vector<Rigid3> before = [&] {
            std::vector<Rigid3> values;
            for (const SfmImage& image : runImages) {
                values.push_back(image.camera.worldToCamera);
            }
            return values;
        }();
        const BaResult result = bundleAdjust(runImages, runPoints, observations, options);
        require(result.ok, "frozen-pose BA succeeds: " + result.rejection);
        require(result.finalCost < result.initialCost, "frozen-pose BA reduces cost");
        for (std::size_t index = 0; index < runImages.size(); ++index) {
            require(samePose(before[index], runImages[index].camera.worldToCamera),
                    "frozen poses must stay bit-identical");
        }
    }
    std::cout << "PASS bundle frozen blocks\n";
}

// Synthetic two-view scene: points on a sphere, two cameras, small pixel noise.
struct SyntheticPair {
    Intrinsics intrinsics;
    std::vector<Vec3> points;
    std::vector<FeaturePoint> first;
    std::vector<FeaturePoint> second;
    Rigid3 truth;
};

[[nodiscard]] SyntheticPair makePair(double rotationDegrees, double baseline, int count,
                                     double noisePixels, std::uint32_t seed)
{
    SyntheticPair scene;
    scene.intrinsics = testIntrinsics(640, 1.2);
    scene.truth = lookAt(0.0, 0.2, 3.0);
    const Rigid3 second = lookAt(rotationDegrees * kPi / 180.0, 0.2, 3.0);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    for (int index = 0; index < count; ++index) {
        // Points on a sphere of radius 1 in front of both cameras.
        const double theta = unit(rng) * 2.0 * kPi;
        const double z = 2.0 * unit(rng) - 1.0;
        const double r = std::sqrt(std::max(0.0, 1.0 - z * z));
        scene.points.push_back({r * std::cos(theta), r * std::sin(theta), z});
    }
    Camera firstCamera;
    firstCamera.width = 640; firstCamera.height = 640;
    firstCamera.intrinsics = scene.intrinsics;
    firstCamera.worldToCamera = scene.truth;
    Camera secondCamera;
    secondCamera.intrinsics = scene.intrinsics;
    secondCamera.width = 640; secondCamera.height = 640;
    secondCamera.worldToCamera = second;
    std::uniform_real_distribution<double> noise(-noisePixels, noisePixels);
    for (const Vec3& point : scene.points) {
        const ProjectedPoint a = project(firstCamera, point);
        const ProjectedPoint b = project(secondCamera, point);
        if (!a.valid || !b.valid) {
            continue;
        }
        if (!inImage(firstCamera, a.u, a.v) || !inImage(secondCamera, b.u, b.v)) {
            continue;
        }
        scene.first.push_back({a.u + noise(rng), a.v + noise(rng)});
        scene.second.push_back({b.u + noise(rng), b.v + noise(rng)});
    }
    (void)baseline;
    return scene;
}

void testTwoView()
{
    const SyntheticPair scene = makePair(20.0, 1.0, 300, 0.3, 7u);
    require(scene.first.size() > 100, "the synthetic pair has enough correspondences");
    std::vector<std::pair<std::uint32_t, std::uint32_t>> matches;
    for (std::size_t index = 0; index < scene.first.size(); ++index) {
        matches.push_back({static_cast<std::uint32_t>(index), static_cast<std::uint32_t>(index)});
    }
    TwoViewOptions options;
    const TwoViewResult result =
        verifyPair(scene.intrinsics, scene.intrinsics, scene.first, scene.second, matches, options);
    require(result.ok, "two-view verification succeeds: " + result.rejection);
    require(result.inliers.size() == matches.size(), "inlier flags per match");
    std::size_t inliers = 0;
    for (const char flag : result.inliers) {
        inliers += flag != 0;
    }
    require(inliers >= matches.size() * 9 / 10, "most correspondences are inliers");
    // The recovered relative pose must match the truth up to scale: compare the rotation
    // exactly and the translation direction.
    // The recovered pose is the second camera's world-to-camera in the first camera's
    // frame, so the truth is R2 R1^T and t2 - R2 R1^T t1, not the world-frame pose.
    const Rigid3 firstPose = scene.truth;
    const Rigid3 secondPose = lookAt(20.0 * kPi / 180.0, 0.2, 3.0);
    const Mat3 truthRotation = secondPose.rotation * transpose(firstPose.rotation);
    const Vec3 truthTranslation =
        secondPose.translation - truthRotation * firstPose.translation;
    double rotationError = 0.0;
    for (std::size_t index = 0; index < 9; ++index) {
        rotationError = std::max(rotationError,
                                 std::fabs(result.relativePose.rotation.m[index] -
                                           truthRotation.m[index]));
    }
    require(rotationError < 0.02, "recovered rotation matches the truth, error " +
                                     std::to_string(rotationError));
    const Vec3 direction = normalized(result.relativePose.translation);
    const Vec3 truthDirection = normalized(truthTranslation);
    require(std::fabs(dot(direction, truthDirection)) > 0.999,
            "recovered translation direction matches the truth");

    // Degenerate: identical poses (zero baseline) must be rejected.
    const SyntheticPair degenerate = makePair(0.0, 0.0, 300, 0.0, 9u);
    std::vector<std::pair<std::uint32_t, std::uint32_t>> degenerateMatches;
    for (std::size_t index = 0; index < degenerate.first.size(); ++index) {
        degenerateMatches.push_back(
            {static_cast<std::uint32_t>(index), static_cast<std::uint32_t>(index)});
    }
    const TwoViewResult rejected =
        verifyPair(degenerate.intrinsics, degenerate.intrinsics, degenerate.first,
                   degenerate.second, degenerateMatches, options);
    require(!rejected.ok, "a zero-baseline pair must be rejected, got success");

    // Too few matches is refused before any RANSAC.
    std::vector<std::pair<std::uint32_t, std::uint32_t>> few = {{0, 0}, {1, 1}, {2, 2}};
    const TwoViewResult tooFew = verifyPair(scene.intrinsics, scene.intrinsics, scene.first,
                                             scene.second, few, options);
    require(!tooFew.ok && tooFew.rejection.find("too few") != std::string::npos,
            "a handful of matches is refused");
    std::cout << "PASS two-view geometry (inliers " << inliers << "/" << matches.size()
              << ", rotation error " << rotationError << ")\n";
}

void testFivePointSolver()
{
    std::mt19937_64 rng(0x5eed1234ull);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    // Known second-camera pose: Xc2 = R X + t (unit baseline direction).
    const Rigid3 truth = lookAt(0.6, 0.2, 1.8);
    std::array<Vec2, 5> first{};
    std::array<Vec2, 5> second{};
    std::array<Vec3, 5> world{};
    for (int index = 0; index < 5; ++index) {
        const Vec3 point{0.9 * (2.0 * unit(rng) - 1.0), 0.9 * (2.0 * unit(rng) - 1.0),
                         3.0 + 1.5 * unit(rng)};
        const Vec3 inSecond = truth.apply(point);
        world[static_cast<std::size_t>(index)] = point;
        first[static_cast<std::size_t>(index)] = {point.x / point.z, point.y / point.z};
        second[static_cast<std::size_t>(index)] = {inSecond.x / inSecond.z, inSecond.y / inSecond.z};
    }
    std::array<Mat3, 10> solutions{};
    const int count = solveEssentialFivePoint(first, second, solutions);
    require(count > 0, "five-point solver returns at least one candidate");
    const Mat3 truthEssential = skew(truth.translation) * truth.rotation;
    double truthNorm = 0.0;
    for (double value : truthEssential.m) {
        truthNorm += value * value;
    }
    truthNorm = std::sqrt(truthNorm);
    double best = 1e9;
    for (int s = 0; s < count; ++s) {
        const Mat3& essential = solutions[static_cast<std::size_t>(s)];
        double normValue = 0.0;
        for (double value : essential.m) {
            normValue += value * value;
        }
        normValue = std::sqrt(normValue);
        if (!(normValue > 0.0)) {
            continue;
        }
        double difference = 0.0;
        double differenceFlipped = 0.0;
        for (std::size_t index = 0; index < 9; ++index) {
            const double scaled = essential.m[index] / normValue;
            const double reference = truthEssential.m[index] / truthNorm;
            difference += (scaled - reference) * (scaled - reference);
            differenceFlipped += (scaled + reference) * (scaled + reference);
        }
        best = std::min(best, std::min(std::sqrt(difference), std::sqrt(differenceFlipped)));
    }
    require(best < 1e-3, "five-point E matches the generating essential, error " +
                             std::to_string(best));
    // A coplanar sample is a legitimate degenerate input: the solver must not crash and
    // must only return candidates that still satisfy the five epipolar equations.
    std::array<Vec2, 5> planarFirst{};
    std::array<Vec2, 5> planarSecond{};
    for (int index = 0; index < 5; ++index) {
        const double u = static_cast<double>(index) * 0.1;
        planarFirst[static_cast<std::size_t>(index)] = {u, 0.2 * u};
        planarSecond[static_cast<std::size_t>(index)] = {u + 0.02, 0.2 * u};
    }
    std::array<Mat3, 10> planarSolutions{};
    const int planarCount = solveEssentialFivePoint(planarFirst, planarSecond, planarSolutions);
    for (int s = 0; s < planarCount; ++s) {
        double worst = 0.0;
        for (int index = 0; index < 5; ++index) {
            const Vec3 a{planarFirst[static_cast<std::size_t>(index)].x,
                         planarFirst[static_cast<std::size_t>(index)].y, 1.0};
            const Vec3 b{planarSecond[static_cast<std::size_t>(index)].x,
                         planarSecond[static_cast<std::size_t>(index)].y, 1.0};
            worst = std::max(worst, std::fabs(dot(b, planarSolutions[static_cast<std::size_t>(s)] * a)));
        }
        require(worst < 1e-4, "planar five-point candidate satisfies its sample");
    }
    std::cout << "PASS five-point solver (best essential error " << best << ")\n";
}

void testLoPnpResection()
{
    const std::uint32_t size = 640;
    const Intrinsics intrinsics = testIntrinsics(size, 1.2);
    const Rigid3 truth = lookAt(0.4, 0.15, 4.0);
    std::mt19937 rng(29u);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    // A local, nearly planar surface patch: exactly the configuration where a 6-point DLT
    // hypothesis is ill-conditioned, plus far triangulated outliers.
    std::vector<Vec3> points;
    for (int index = 0; index < 160; ++index) {
        points.push_back({0.7 * (2.0 * unit(rng) - 1.0), 0.7 * (2.0 * unit(rng) - 1.0),
                          0.02 * (2.0 * unit(rng) - 1.0)});
    }
    Camera camera;
    camera.intrinsics = intrinsics;
    camera.width = size;
    camera.height = size;
    camera.worldToCamera = truth;
    std::vector<Vec2> observations;
    std::uniform_real_distribution<double> noise(-0.3, 0.3);
    for (const Vec3& point : points) {
        const ProjectedPoint projected = project(camera, point);
        require(projected.valid && inImage(camera, projected.u, projected.v),
                "LO PnP fixture point is visible");
        observations.push_back({projected.u + noise(rng), projected.v + noise(rng)});
    }
    for (int index = 0; index < 6; ++index) {
        points.push_back({(index % 2 == 0 ? 1.0 : -1.0) * 1.0e4,
                          0.5 * static_cast<double>(index) * 1.0e3, 2.0e4});
        observations.push_back({30.0 + 40.0 * index, 50.0 + 17.0 * index});
    }
    PnpOptions plain;
    const PnpResult baseline = solvePnP(intrinsics, points, observations, plain);
    PnpOptions local;
    local.localOptimization = true;
    const PnpResult robust = solvePnP(intrinsics, points, observations, local);
    require(robust.ok, "LO-RANSAC PnP succeeds: " + robust.rejection);
    std::size_t robustInliers = 0;
    for (const char flag : robust.inliers) {
        robustInliers += flag != 0 ? 1 : 0;
    }
    std::size_t baselineInliers = 0;
    for (const char flag : baseline.inliers) {
        baselineInliers += flag != 0 ? 1 : 0;
    }
    require(robustInliers >= 150, "LO-RANSAC keeps the surface support, got " +
                                      std::to_string(robustInliers));
    require(robustInliers >= baselineInliers, "LO-RANSAC does not regress the plain solve");
    const double rotationError = [&] {
        const Mat3 product = robust.pose.rotation * transpose(truth.rotation);
        double cosine = (product.at(0, 0) + product.at(1, 1) + product.at(2, 2) - 1.0) * 0.5;
        cosine = std::min(1.0, std::max(-1.0, cosine));
        return std::acos(cosine) * 180.0 / kPi;
    }();
    require(rotationError < 1.0, "LO-RANSAC rotation error " + std::to_string(rotationError));
    std::cout << "PASS LO-RANSAC PnP (inliers " << baselineInliers << " -> " << robustInliers
              << ", rotation error " << rotationError << " deg)\n";
}

void testPnPAndBundle()
{
    const std::uint32_t size = 640;
    const Intrinsics intrinsics = testIntrinsics(size, 1.2);
    const Rigid3 truth = lookAt(0.7, 0.25, 3.0);
    std::mt19937 rng(11u);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::vector<Vec3> points;
    for (int index = 0; index < 200; ++index) {
        const double theta = unit(rng) * 2.0 * kPi;
        const double z = 2.0 * unit(rng) - 1.0;
        const double r = std::sqrt(std::max(0.0, 1.0 - z * z));
        points.push_back({r * std::cos(theta), r * std::sin(theta), z});
    }
    Camera camera;
    camera.intrinsics = intrinsics;
    camera.width = 640; camera.height = 640;
    camera.worldToCamera = truth;
    std::vector<Vec2> observations;
    std::vector<Vec3> cloud;
    std::uniform_real_distribution<double> noise(-0.4, 0.4);
    for (const Vec3& point : points) {
        const ProjectedPoint projected = project(camera, point);
        if (!projected.valid || !inImage(camera, projected.u, projected.v)) {
            continue;
        }
        cloud.push_back(point);
        observations.push_back({projected.u + noise(rng), projected.v + noise(rng)});
    }
    // Ten gross outliers must not break the solve.
    for (int index = 0; index < 10 && index < static_cast<int>(observations.size()); ++index) {
        observations[static_cast<std::size_t>(index)] = {17.0, 23.0};
    }
    PnpOptions pnpOptions;
    const PnpResult pnp = solvePnP(intrinsics, cloud, observations, pnpOptions);
    require(pnp.ok, "PnP succeeds: " + pnp.rejection);
    double rotationError = 0.0;
    for (std::size_t index = 0; index < 9; ++index) {
        rotationError = std::max(rotationError,
                                 std::fabs(pnp.pose.rotation.m[index] - truth.rotation.m[index]));
    }
    require(rotationError < 0.01, "PnP rotation error " + std::to_string(rotationError));
    const Vec3 direction = normalized(pnp.pose.translation);
    const Vec3 truthDirection = normalized(truth.translation);
    require(std::fabs(dot(direction, truthDirection)) > 0.999, "PnP translation direction");

    // Bundle adjustment over five views and the shared points must reduce the cost.
    std::vector<SfmImage> images;
    std::vector<SfmPoint> modelPoints;
    std::vector<BaObservation> baObservations;
    for (int view = 0; view < 5; ++view) {
        SfmImage image;
        image.id = static_cast<std::uint64_t>(view + 1);
        image.name = "view" + std::to_string(view);
        image.camera.id = 1;
        image.camera.width = size;
        image.camera.height = size;
        image.camera.intrinsics = intrinsics;
        image.camera.worldToCamera = lookAt(view * 15.0 * kPi / 180.0, 0.2, 3.0);
        image.registered = true;
        images.push_back(image);
    }
    // Perturb the initialization: pixels come from the true points, but at least one
    // non-anchor pose (view 0 stays the gauge anchor) and the points start off truth.
    for (std::size_t view = 1; view < images.size(); ++view) {
        Se3Tangent delta;
        delta.omega = {0.004 * unit(rng) - 0.002, 0.004 * unit(rng) - 0.002,
                       0.004 * unit(rng) - 0.002};
        delta.upsilon = {0.01 * unit(rng) - 0.005, 0.01 * unit(rng) - 0.005,
                         0.01 * unit(rng) - 0.005};
        images[view].camera.worldToCamera =
            perturbLeft(images[view].camera.worldToCamera, delta);
    }
    for (const Vec3& point : points) {
        SfmPoint modelPoint;
        modelPoint.position = point + Vec3{0.01 * unit(rng) - 0.005, 0.01 * unit(rng) - 0.005,
                                           0.01 * unit(rng) - 0.005};
        for (std::size_t view = 0; view < images.size(); ++view) {
            const ProjectedPoint projected = project(images[view].camera, point);
            if (!projected.valid || !inImage(images[view].camera, projected.u, projected.v)) {
                continue;
            }
            modelPoint.observations.push_back(
                {images[view].id, static_cast<std::uint32_t>(view * 1000 + modelPoints.size())});
            baObservations.push_back(
                {view, modelPoints.size(), {projected.u + noise(rng), projected.v + noise(rng)}});
        }
        if (modelPoint.observations.size() >= 2) {
            modelPoints.push_back(modelPoint);
        }
    }
    require(modelPoints.size() > 100, "the synthetic bundle has enough points");
    BaOptions baOptions;
    const BaResult before = reprojectionStats(images, modelPoints, baObservations);
    const BaResult result = bundleAdjust(images, modelPoints, baObservations, baOptions);
    require(result.ok, "bundle adjustment succeeds: " + result.rejection);
    require(result.finalCost < result.initialCost, "bundle adjustment reduces the cost: " +
            std::to_string(result.initialCost) + " -> " + std::to_string(result.finalCost) +
            " over " + std::to_string(result.iterations) + " iterations");
    const BaResult after = reprojectionStats(images, modelPoints, baObservations);
    require(after.meanReprojectionError < before.meanReprojectionError,
            "mean reprojection error decreases: " + std::to_string(before.meanReprojectionError) +
                " -> " + std::to_string(after.meanReprojectionError));
    require(after.meanReprojectionError < 1.0,
            "the adjusted model reprojects within a pixel, got " +
                std::to_string(after.meanReprojectionError));
    std::cout << "PASS PnP and bundle (PnP rotation error " << rotationError
              << ", reprojection " << before.meanReprojectionError << " -> "
              << after.meanReprojectionError << " px)\n";
}

// --- deterministic synthetic capture: blobs on a dark background from known poses ---

[[nodiscard]] LinearImage renderView(const Camera& camera, const std::vector<Vec3>& points,
                                     const std::vector<float>& intensities, std::uint32_t size)
{
    LinearImage image;
    image.width = size;
    image.height = size;
    image.rgba.assign(static_cast<std::size_t>(size) * size * 4, 0.0f);
    for (std::size_t index = 0; index < points.size(); ++index) {
        const ProjectedPoint projected = project(camera, points[index]);
        if (!projected.valid || !inImage(camera, projected.u, projected.v)) {
            continue;
        }
        const float value = intensities[index];
        const int radius = 3;
        const int cx = static_cast<int>(std::lround(projected.u));
        const int cy = static_cast<int>(std::lround(projected.v));
        for (int dy = -radius; dy <= radius; ++dy) {
            for (int dx = -radius; dx <= radius; ++dx) {
                const double distance = std::sqrt(dx * dx + dy * dy);
                if (distance > radius) {
                    continue;
                }
                const int x = cx + dx;
                const int y = cy + dy;
                if (x < 0 || y < 0 || x >= static_cast<int>(size) || y >= static_cast<int>(size)) {
                    continue;
                }
                const float weight = static_cast<float>(std::exp(-distance * distance / 2.0) * value);
                float* pixel = image.pixel(static_cast<std::uint32_t>(x), static_cast<std::uint32_t>(y));
                pixel[0] = std::min(1.0f, pixel[0] + weight);
                pixel[1] = std::min(1.0f, pixel[1] + weight);
                pixel[2] = std::min(1.0f, pixel[2] + weight);
                pixel[3] = 1.0f;
            }
        }
    }
    return image;
}

struct SyntheticCapture {
    std::vector<Camera> cameras;
    std::vector<LinearImage> images;
    std::vector<Vec3> points;
};

[[nodiscard]] SyntheticCapture makeCapture(int viewCount, std::uint32_t size, std::uint32_t seed)
{
    SyntheticCapture capture;
    const Intrinsics intrinsics = testIntrinsics(size, 1.2);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::vector<float> intensities;
    for (int index = 0; index < 260; ++index) {
        const double theta = unit(rng) * 2.0 * kPi;
        const double z = 2.0 * unit(rng) - 1.0;
        const double r = std::sqrt(std::max(0.0, 1.0 - z * z));
        capture.points.push_back({r * std::cos(theta), r * std::sin(theta), z});
        intensities.push_back(0.35f + 0.65f * static_cast<float>(unit(rng)));
    }
    for (int view = 0; view < viewCount; ++view) {
        const double azimuth = view * 2.0 * kPi / viewCount + 0.13 * view;
        Camera camera;
        camera.id = 1;
        camera.width = size; camera.height = size;
        camera.height = size;
        camera.intrinsics = intrinsics;
        camera.worldToCamera = lookAt(azimuth, 0.25 + 0.05 * (view % 3), 3.0);
        capture.cameras.push_back(camera);
        capture.images.push_back(renderView(camera, capture.points, intensities, size));
    }
    return capture;
}

void testEndToEndSynthetic()
{
    const std::uint32_t size = 480;
    const SyntheticCapture capture = makeCapture(8, size, 4242u);
    // Deterministic distinctive cross-view descriptors: one unique L2-normalized 128-D
    // vector per 3D point, identical in every view that sees it. Isotropic blobs make
    // descriptor correspondence meaningless, so the end-to-end leg uses projected truth
    // points instead of rendered-blob features.
    std::mt19937 descriptorRng(97531u);
    std::uniform_real_distribution<float> unit(0.0f, 1.0f);
    std::vector<std::vector<float>> pointDescriptors(capture.points.size(),
                                                      std::vector<float>(128, 0.0f));
    for (auto& descriptor : pointDescriptors) {
        float norm = 0.0f;
        for (float& value : descriptor) {
            value = unit(descriptorRng);
            norm += value * value;
        }
        norm = std::sqrt(norm);
        for (float& value : descriptor) {
            value /= norm;
        }
    }
    std::vector<ImageFeatures> features;
    for (std::size_t view = 0; view < capture.images.size(); ++view) {
        ImageFeatures feature;
        feature.imageId = view + 1;
        feature.name = "view" + std::to_string(view) + ".png";
        feature.width = size;
        feature.height = size;
        for (std::size_t point = 0; point < capture.points.size(); ++point) {
            const ProjectedPoint projected =
                project(capture.cameras[view], capture.points[point]);
            if (!projected.valid || !inImage(capture.cameras[view], projected.u, projected.v)) {
                continue;
            }
            feature.keypoints.push_back({projected.u, projected.v});
            feature.descriptors.insert(feature.descriptors.end(),
                                       pointDescriptors[point].begin(),
                                       pointDescriptors[point].end());
        }
        require(feature.keypoints.size() > 200,
                "view " + std::to_string(view) + " projects enough points, got " +
                    std::to_string(feature.keypoints.size()));
        features.push_back(std::move(feature));
    }
    // Independent RGB extraction regression: the rendered blob views still go through the
    // real extractor, and every descriptor must be finite (an out-of-range orientation bin
    // would read or write outside the 128-value block).
    {
        FeatureOptions extractionOptions;
        extractionOptions.maxKeypoints = 1500;
        for (std::size_t view = 0; view < capture.images.size(); view += 4) {
            const ImageFeatures extracted =
                extractFeatures(capture.images[view], view + 1,
                                "view" + std::to_string(view) + ".png", extractionOptions);
            require(extracted.keypoints.size() > 100, "RGB extraction still finds keypoints");
            require(extracted.descriptors.size() == extracted.keypoints.size() * 128,
                    "descriptors are exactly keypointCount*128, got " +
                        std::to_string(extracted.descriptors.size()) + " for " +
                        std::to_string(extracted.keypoints.size()) + " keypoints");
            for (std::size_t row = 0; row < extracted.keypoints.size(); ++row) {
                float norm = 0.0f;
                for (int index = 0; index < 128; ++index) {
                    const float value = extracted.descriptors[row * 128 + index];
                    require(std::isfinite(value), "descriptor values are finite");
                    norm += value * value;
                }
                require(norm > 0.0f, "every descriptor row is nonzero (L2-normalized)");
            }
        }
    }
    AlignOptions options;
    options.maximumImages = 16;
    options.twoView.minimumInliers = 16;
    options.pnp.minimumInliers = 10;
    options.match.ratioThreshold = 0.85f;
    AlignOutput output = alignFeatures(nullptr, features, options);
    require(output.report.imagesRegistered >= 6,
            "at least six views register, got " + std::to_string(output.report.imagesRegistered) +
                " (failure: " + output.report.failure + ")");
    require(output.report.points > 100, "the model has points");
    require(output.report.meanReprojectionError < 2.0,
            "mean reprojection error below 2 px, got " +
                std::to_string(output.report.meanReprojectionError));
    // Compare the estimated camera centers with the ground truth up to a similarity
    // (the model frame is the seed pair's frame, so only relative geometry is comparable).
    // Ground truth is matched by image identity (name), never by sorted index: the driver
    // orders images by content key, which renaming must not change.
    auto centerByName = [](const SfmModel& model, const std::string& name, bool& registered,
                           Vec3& center) {
        for (const SfmImage& image : model.images) {
            if (image.name == name) {
                registered = image.registered;
                center = image.camera.worldToCamera.applyInverse({0, 0, 0});
                return true;
            }
        }
        return false;
    };
    std::vector<std::string> registeredNames;
    for (const SfmImage& image : output.model.images) {
        if (image.registered) {
            registeredNames.push_back(image.name);
        }
    }
    std::sort(registeredNames.begin(), registeredNames.end());
    std::vector<Vec3> estimatedCenters;
    std::vector<Vec3> truthCenters;
    for (const std::string& name : registeredNames) {
        bool registered = false;
        Vec3 center;
        require(centerByName(output.model, name, registered, center), "model has " + name);
        require(registered, name + " is registered");
        const std::size_t view = static_cast<std::size_t>(std::stoi(name.substr(4)));
        estimatedCenters.push_back(center);
        truthCenters.push_back(capture.cameras[view].worldToCamera.applyInverse({0, 0, 0}));
    }
    require(estimatedCenters.size() == truthCenters.size(), "paired centers");
    // Similarity-invariant check: all pairwise camera-center distances, each set
    // normalized by its own mean, must agree. This is invariant to the arbitrary
    // rotation, translation and scale of the model frame.
    auto pairwiseRatios = [](const std::vector<Vec3>& centers) {
        std::vector<double> distances;
        for (std::size_t a = 0; a < centers.size(); ++a) {
            for (std::size_t b = a + 1; b < centers.size(); ++b) {
                distances.push_back(norm(centers[a] - centers[b]));
            }
        }
        double mean = 0.0;
        for (const double value : distances) {
            mean += value;
        }
        mean /= static_cast<double>(distances.size());
        for (double& value : distances) {
            value /= mean;
        }
        return distances;
    };
    const auto truthRatios = pairwiseRatios(truthCenters);
    const auto estimatedRatios = pairwiseRatios(estimatedCenters);
    require(truthRatios.size() == estimatedRatios.size(), "same number of pairs");
    double worst = 0.0;
    for (std::size_t index = 0; index < truthRatios.size(); ++index) {
        worst = std::max(worst, std::fabs(truthRatios[index] - estimatedRatios[index]));
    }
    require(worst < 0.05, "camera-center geometry matches the ground truth up to a similarity, "
                         "worst normalized distance residual " + std::to_string(worst));

    // Input-order independence: shuffling the feature list must not change the outcome.
    // The registered set, the poses and the geometry are compared by content identity.
    std::vector<ImageFeatures> shuffled = features;
    std::reverse(shuffled.begin(), shuffled.end());
    AlignOutput shuffledOutput = alignFeatures(nullptr, shuffled, options);
    require(shuffledOutput.report.imagesRegistered == output.report.imagesRegistered,
            "shuffled input registers the same number of images: " +
                std::to_string(output.report.imagesRegistered) + " vs " +
                std::to_string(shuffledOutput.report.imagesRegistered));
    std::vector<std::string> shuffledNames;
    for (const SfmImage& image : shuffledOutput.model.images) {
        if (image.registered) {
            shuffledNames.push_back(image.name);
        }
    }
    std::sort(shuffledNames.begin(), shuffledNames.end());
    require(shuffledNames == registeredNames, "shuffled input registers the same image set by name");
    // Same geometry up to a similarity: pairwise center-distance ratios must agree between
    // the two runs (each normalized by its own mean), matched by name.
    std::vector<Vec3> shuffledCenters;
    for (const std::string& name : shuffledNames) {
        bool registered = false;
        Vec3 center;
        require(centerByName(shuffledOutput.model, name, registered, center), "shuffled has " + name);
        shuffledCenters.push_back(center);
    }
    const auto ratiosOf = [](const std::vector<Vec3>& centers) {
        std::vector<double> distances;
        for (std::size_t a = 0; a < centers.size(); ++a) {
            for (std::size_t b = a + 1; b < centers.size(); ++b) {
                distances.push_back(norm(centers[a] - centers[b]));
            }
        }
        double mean = 0.0;
        for (const double value : distances) {
            mean += value;
        }
        mean /= static_cast<double>(distances.size());
        for (double& value : distances) {
            value /= mean;
        }
        return distances;
    };
    const auto ratiosA = ratiosOf(estimatedCenters);
    const auto ratiosB = ratiosOf(shuffledCenters);
    require(ratiosA.size() == ratiosB.size(), "same pair count across runs");
    double crossWorst = 0.0;
    for (std::size_t index = 0; index < ratiosA.size(); ++index) {
        crossWorst = std::max(crossWorst, std::fabs(ratiosA[index] - ratiosB[index]));
    }
    require(crossWorst < 1e-6, "shuffled run has identical relative camera geometry by content "
                               "identity, worst ratio difference " + std::to_string(crossWorst));

    // Identical input must reproduce each floating-point component, including signed zero.
    const auto exact = [](double a, double b, const char* field, std::size_t index) {
        if (std::memcmp(&a, &b, sizeof(a)) != 0) {
            std::cerr << field << "[" << index << "]: " << std::hexfloat << a << " vs " << b
                      << std::defaultfloat << std::endl;
            require(false, "repeated align differs");
        }
    };
    const auto exactVec = [&](Vec3 a, Vec3 b, const char* field, std::size_t index) {
        exact(a.x, b.x, field, index);
        exact(a.y, b.y, field, index);
        exact(a.z, b.z, field, index);
    };
    for (int repeat = 0; repeat < 2; ++repeat) {
        AlignOutput again = alignFeatures(nullptr, features, options);
        require(again.report.imagesRegistered == output.report.imagesRegistered &&
                    again.report.points == output.report.points &&
                    again.report.seedPair == output.report.seedPair &&
                    again.report.pairsVerified == output.report.pairsVerified &&
                    again.report.verifiedSupport == output.report.verifiedSupport,
                "repeated align reports identical counts and seed");
        require(again.model.images.size() == output.model.images.size() &&
                    again.model.points.size() == output.model.points.size(),
                "repeated align model sizes match");
        for (std::size_t i = 0; i < output.model.images.size(); ++i) {
            const SfmImage& a = output.model.images[i];
            const SfmImage& b = again.model.images[i];
            const auto& lhs = a.camera.worldToCamera;
            const auto& rhs = b.camera.worldToCamera;
            require(a.registered == b.registered && a.registrationSequence == b.registrationSequence,
                    "repeated align registration");
            for (int e = 0; e < 9; ++e) {
                exact(lhs.rotation.m[e], rhs.rotation.m[e], "rotation", i);
            }
            exactVec(lhs.translation, rhs.translation, "translation", i);
        }
        for (std::size_t i = 0; i < output.model.points.size(); ++i) {
            const Vec3& pa = output.model.points[i].position;
            const Vec3& pb = again.model.points[i].position;
            exactVec(pa, pb, "point", i);
            require(output.model.points[i].observations.size() ==
                            again.model.points[i].observations.size(),
                "repeated align points agree");
        }
    }

    // Whole-search timing accounting: every evaluated focal candidate (winner, loser
    // or failed) is recorded, totals reconcile with the driver wall, and the legacy
    // winner-only stage fields match the winning candidate's entry.
    {
        std::vector<double> expectedCandidates = options.focalCandidates;
        if (std::find(expectedCandidates.begin(), expectedCandidates.end(),
                      options.focalPriorFactor) == expectedCandidates.end()) {
            expectedCandidates.push_back(options.focalPriorFactor);
        }
        std::sort(expectedCandidates.begin(), expectedCandidates.end());
        expectedCandidates.erase(
            std::unique(expectedCandidates.begin(), expectedCandidates.end()),
            expectedCandidates.end());
        const AlignReport& timing = output.report;
        require(timing.focalCandidateTimings.size() == expectedCandidates.size(),
                "one timing entry per evaluated focal candidate, got " +
                    std::to_string(timing.focalCandidateTimings.size()) + " want " +
                    std::to_string(expectedCandidates.size()));
        double sumTotal = 0.0;
        double sumVerification = 0.0;
        double sumRegistration = 0.0;
        double sumBundle = 0.0;
        bool winnerMatched = false;
        for (const FocalCandidateTiming& entry : timing.focalCandidateTimings) {
            require(entry.totalSeconds >= 0.0, "candidate wall time is never negative");
            sumTotal += entry.totalSeconds;
            sumVerification += entry.verificationSeconds;
            sumRegistration += entry.registrationSeconds;
            sumBundle += entry.bundleSeconds;
            if (entry.focalFactor == timing.focalFactorUsed && !winnerMatched) {
                winnerMatched = true;
                require(entry.verificationSeconds == timing.verificationSeconds &&
                            entry.registrationSeconds == timing.registrationSeconds &&
                            entry.bundleSeconds == timing.bundleSeconds,
                        "legacy stage times are the winning candidate's entry");
                require(!entry.failed, "the winning candidate is not marked failed");
            }
        }
        require(winnerMatched, "the winning focal factor has a timing entry");
        // Candidates evaluate concurrently: candidateSecondsTotal is the phase
        // WALL, so it covers every entry's span without summing them.
        {
            double maxTotal = 0.0;
            for (const FocalCandidateTiming& entry : timing.focalCandidateTimings) {
                maxTotal = std::max(maxTotal, entry.totalSeconds);
            }
            require(timing.candidateSecondsTotal + 1e-6 >= maxTotal &&
                        timing.candidateSecondsTotal <= sumTotal + 1.0,
                    "candidate phase wall covers the longest candidate and no more than "
                    "the summed candidate work (plus reassembly overhead)");
        }
        require(std::fabs(timing.verificationSecondsTotal -
                          (timing.sharedVerificationSeconds + sumVerification)) < 1e-6,
                "verification total is shared pass plus every candidate");
        require(std::fabs(timing.registrationSecondsTotal - sumRegistration) < 1e-6,
                "registration total sums every candidate");
        require(std::fabs(timing.bundleSecondsTotal -
                          (sumBundle + timing.finalRefinementSeconds)) < 1e-6,
                "bundle total is every candidate plus the final intrinsics grid");
        const double accounted = timing.matchingSeconds + timing.sharedVerificationSeconds +
                                 timing.candidateSecondsTotal + timing.finalRefinementSeconds +
                                 timing.postCandidateSeconds;
        require(timing.otherSeconds >= 0.0, "residual other time is never negative");
        require(std::fabs(timing.driverSeconds - accounted - timing.otherSeconds) < 1e-6,
                "driver wall reconciles: accounted buckets plus residual");
        require(timing.candidateSecondsTotal > 0.0 && timing.driverSeconds > 0.0,
                "whole-search timing is populated");

        // Refusal path: descriptors rotated per view destroy cross-view consistency.
        // The run must fail closed AND still account for every candidate it evaluated.
        std::vector<ImageFeatures> scrambled = features;
        for (std::size_t view = 0; view < scrambled.size(); ++view) {
            ImageFeatures& feature = scrambled[view];
            const std::size_t count = feature.keypoints.size();
            if (count == 0 || feature.descriptors.size() != count * 128) {
                continue;
            }
            const std::size_t shift = (view * 13 + 7) % count;
            std::vector<float> rotated(feature.descriptors.size());
            for (std::size_t row = 0; row < count; ++row) {
                const std::size_t from = (row + shift) % count;
                std::copy(feature.descriptors.begin() +
                              static_cast<std::ptrdiff_t>(from * 128),
                          feature.descriptors.begin() +
                              static_cast<std::ptrdiff_t>((from + 1) * 128),
                          rotated.begin() + static_cast<std::ptrdiff_t>(row * 128));
            }
            feature.descriptors = std::move(rotated);
        }
        const AlignOutput refused = alignFeatures(nullptr, scrambled, options);
        require(!refused.report.failure.empty(),
                "scrambled descriptors must refuse, got registered " +
                    std::to_string(refused.report.imagesRegistered));
        require(refused.report.focalCandidateTimings.size() == expectedCandidates.size(),
                "refusal still records every candidate's timing");
        double refusedMax = 0.0;
        for (const FocalCandidateTiming& entry : refused.report.focalCandidateTimings) {
            refusedMax = std::max(refusedMax, entry.totalSeconds);
        }
        require(refused.report.candidateSecondsTotal + 1e-6 >= refusedMax,
                "refusal candidate phase wall covers every candidate span");
        require(refused.report.candidateSecondsTotal > 0.0 &&
                    refused.report.driverSeconds >= refused.report.candidateSecondsTotal - 1e-6,
                "refusal search time is accounted inside the driver wall");
        require(refused.report.verificationSecondsTotal >=
                    refused.report.sharedVerificationSeconds - 1e-9,
                "refusal verification total includes the shared pass");
    }

    // The exported model loads back through the existing COLMAP importer.
    const std::filesystem::path directory =
        std::filesystem::temp_directory_path() / "arcmesh_w1_sfm_test_model";
    std::filesystem::remove_all(directory);
    const ColmapExportReport exported =
        writeColmapTextModel(output.model, output.features, directory);
    require(exported.images == static_cast<std::uint64_t>(output.report.imagesRegistered),
            "every registered image is exported");
    require(exported.observations > 0, "observations are exported");
    const ColmapModel model = loadColmapTextModel(directory);
    require(model.images.size() == exported.images, "the exported model reads back");
    const ColmapDiagnostics diagnostics = diagnoseColmapModel(model);
    require(diagnostics.reprojectionCount > 0, "the read-back model reprojects");
    require(diagnostics.meanReprojectionErrorPx < 2.5,
            "the read-back model's reprojection error is small, got " +
                std::to_string(diagnostics.meanReprojectionErrorPx));
    std::filesystem::remove_all(directory);
    std::cout << "PASS end-to-end synthetic (registered " << output.report.imagesRegistered
              << "/" << features.size() << ", points " << output.report.points
              << ", reprojection " << output.report.meanReprojectionError
              << " px, centers residual " << worst << ", read-back mean "
              << diagnostics.meanReprojectionErrorPx << " px)\n";
}

void testMatchingCpu()
{
    const int dimension = 128;
    const std::size_t count = 300;
    std::mt19937 rng(99u);
    std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
    std::vector<float> first(count * dimension);
    std::vector<float> second(count * dimension);
    for (float& value : first) {
        value = unit(rng);
    }
    for (float& value : second) {
        value = unit(rng);
    }
    // Normalize both sides.
    auto normalize = [&](std::vector<float>& descriptors) {
        for (std::size_t row = 0; row < count; ++row) {
            float norm = 0.0f;
            for (int index = 0; index < dimension; ++index) {
                const float value = descriptors[row * dimension + index];
                norm += value * value;
            }
            norm = std::sqrt(norm);
            for (int index = 0; index < dimension; ++index) {
                descriptors[row * dimension + index] /= norm;
            }
        }
    };
    normalize(first);
    normalize(second);
    // Plant correspondences: second row i is a noisy copy of first row i for i < 100.
    for (std::size_t row = 0; row < 100; ++row) {
        for (int index = 0; index < dimension; ++index) {
            second[row * dimension + index] =
                std::min(1.0f, std::max(-1.0f, first[row * dimension + index] + 0.01f * unit(rng)));
        }
        float norm = 0.0f;
        for (int index = 0; index < dimension; ++index) {
            const float value = second[row * dimension + index];
            norm += value * value;
        }
        norm = std::sqrt(norm);
        for (int index = 0; index < dimension; ++index) {
            second[row * dimension + index] /= norm;
        }
    }
    const TopMatches forward = matchTop1Cpu(first.data(), count, second.data(), count, dimension);
    const TopMatches backward = matchTop1Cpu(second.data(), count, first.data(), count, dimension);
    MatchOptions options;
    options.ratioThreshold = 0.9f;
    const auto matches = filterMatches(forward, backward, count, count, options);
    require(matches.size() >= 80, "planted correspondences are recovered, got " +
                                     std::to_string(matches.size()));
    std::size_t planted = 0;
    for (const auto& match : matches) {
        if (match.first == match.second && match.first < 100) {
            ++planted;
        }
    }
    require(planted >= 80, "most recovered matches are the planted ones");
    std::cout << "PASS CPU matching (" << matches.size() << " matches, " << planted
              << " planted)\n";
}

// Focused regression for the Lowe ratio semantics: for L2-normalized descriptors the accept
// test is d_best^2 < ratio^2 * d_second^2 with d^2 = 2 - 2*dot, so exact ambiguity and
// near-equal positive scores are rejected (the old dot-domain test accepted both), while a
// decisive best passes. A single candidate has no second neighbor and is decided by the
// mutual-best check alone.
void testMatchingRatioSemantics()
{
    const int dimension = 128;
    MatchOptions options; // ratioThreshold 0.8
    // Unit row whose cosine against e0 is exactly `cosine`.
    auto oriented = [&](float cosine) {
        std::vector<float> descriptor(static_cast<std::size_t>(dimension), 0.0f);
        descriptor[0] = cosine;
        descriptor[1] = std::sqrt(std::max(0.0f, 1.0f - cosine * cosine));
        return descriptor;
    };
    const std::vector<float> query = oriented(1.0f); // e0
    auto run = [&](const std::vector<std::vector<float>>& secondRows) {
        std::vector<float> second;
        for (const auto& row : secondRows) {
            second.insert(second.end(), row.begin(), row.end());
        }
        const TopMatches forward =
            matchTop1Cpu(query.data(), 1, second.data(), secondRows.size(), dimension);
        const TopMatches backward =
            matchTop1Cpu(second.data(), secondRows.size(), query.data(), 1, dimension);
        return filterMatches(forward, backward, 1, secondRows.size(), options);
    };
    // Exact ambiguity: two identical candidates, equal positive scores -> rejected.
    require(run({oriented(0.9f), oriented(0.9f)}).empty(),
            "exact ambiguity (equal best and second) is rejected");
    // Near-equal positive scores: 0.9 vs 0.89 passes the old dot test (0.9 > 0.8*0.89) but
    // fails the distance form: 0.2 < 0.64*0.22 is false.
    require(run({oriented(0.9f), oriented(0.89f)}).empty(),
            "near-equal positive scores are rejected");
    // Decisive best: 0.95 vs 0.5 -> d^2 0.1 < 0.64*1.0 -> accepted, mutual best holds.
    require(run({oriented(0.95f), oriented(0.5f)}).size() == 1,
            "a decisive best match is accepted");
    // Perfect match against a weaker second: d_best^2 clamps to 0 and is accepted.
    require(run({oriented(1.0f), oriented(0.9f)}).size() == 1,
            "dot of 1 clamps to zero distance and is accepted");
    // No second neighbor: the ratio test is vacuous, mutual best decides -> accepted.
    require(run({oriented(0.3f)}).size() == 1,
            "a single candidate is accepted through mutual best");
    // Mutual best is still enforced: the candidate's own best is the other query row.
    {
        std::vector<float> first;
        const std::vector<float> e0 = oriented(1.0f);
        std::vector<float> e1(static_cast<std::size_t>(dimension), 0.0f);
        e1[1] = 1.0f;
        first.insert(first.end(), e0.begin(), e0.end());
        first.insert(first.end(), e1.begin(), e1.end());
        const std::vector<float> mixed = oriented(0.5f); // closer to e1 than to e0
        const TopMatches forward = matchTop1Cpu(first.data(), 2, mixed.data(), 1, dimension);
        const TopMatches backward = matchTop1Cpu(mixed.data(), 1, first.data(), 2, dimension);
        const auto mutual = filterMatches(forward, backward, 2, 1, options);
        for (const auto& match : mutual) {
            require(match.first != 0, "mutual best still rejects the one-sided best of query 0");
        }
    }
    // Threshold validation: outside (0, 1] is refused instead of silently inverting the test.
    for (const float bad : {0.0f, -0.5f, 1.5f, std::numeric_limits<float>::quiet_NaN()}) {
        MatchOptions invalid;
        invalid.ratioThreshold = bad;
        const std::vector<float> second = oriented(0.9f);
        const TopMatches forward = matchTop1Cpu(query.data(), 1, second.data(), 1, dimension);
        const TopMatches backward = matchTop1Cpu(second.data(), 1, query.data(), 1, dimension);
        expectThrow([&] { (void)filterMatches(forward, backward, 1, 1, invalid); },
                    "ratioThreshold " + std::to_string(bad) + " is rejected");
    }
    std::cout << "PASS ratio semantics (ambiguity rejected, decisive accepted, mutual best "
                 "kept)\n";
}

// The one-sweep both-directions matcher must be bit-identical to the two-call reference:
// same dot products in the same summation order and same first-maximum tie-breaking in
// both directions. Random rows, tie-heavy duplicate rows, unequal and empty counts.
void testMatchingBothSweep()
{
    auto sameBits = [](const std::vector<float>& a, const std::vector<float>& b) {
        return a.size() == b.size() &&
               (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
    };
    auto checkBoth = [&](const std::vector<float>& first, std::size_t firstCount,
                         const std::vector<float>& second, std::size_t secondCount, int dimension,
                         const char* label) {
        const TopMatches forwardRef =
            matchTop1Cpu(first.data(), firstCount, second.data(), secondCount, dimension);
        const TopMatches backwardRef =
            matchTop1Cpu(second.data(), secondCount, first.data(), firstCount, dimension);
        const auto [forward, backward] =
            matchTop1CpuBoth(first.data(), firstCount, second.data(), secondCount, dimension);
        require(forward.bestIndex == forwardRef.bestIndex &&
                    sameBits(forward.bestScore, forwardRef.bestScore) &&
                    sameBits(forward.secondScore, forwardRef.secondScore),
                std::string(label) + ": forward lists are bit-identical");
        require(backward.bestIndex == backwardRef.bestIndex &&
                    sameBits(backward.bestScore, backwardRef.bestScore) &&
                    sameBits(backward.secondScore, backwardRef.secondScore),
                std::string(label) + ": backward lists are bit-identical");
    };
    std::mt19937 rng(20261217u);
    std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
    auto randomRows = [&](std::size_t rows, int dimension, bool duplicateSome) {
        std::vector<float> data(rows * static_cast<std::size_t>(dimension));
        for (float& value : data) {
            value = unit(rng);
        }
        if (duplicateSome && rows >= 4) {
            for (int d = 0; d < dimension; ++d) {
                const std::size_t dim = static_cast<std::size_t>(dimension);
                data[dim + static_cast<std::size_t>(d)] = data[static_cast<std::size_t>(d)];
                data[3 * dim + static_cast<std::size_t>(d)] =
                    data[2 * dim + static_cast<std::size_t>(d)];
            }
        }
        return data;
    };
    checkBoth(randomRows(37, 128, false), 37, randomRows(53, 128, false), 53, 128,
              "random 37x53");
    checkBoth(randomRows(29, 128, true), 29, randomRows(31, 128, true), 31, 128,
              "duplicate rows");
    checkBoth(randomRows(1, 128, false), 1, randomRows(5, 128, false), 5, 128, "single query");
    checkBoth(randomRows(5, 128, false), 5, randomRows(1, 128, false), 1, 128,
              "single candidate");
    checkBoth(randomRows(7, 16, true), 7, randomRows(9, 16, false), 9, 16, "dimension 16");
    checkBoth({}, 0, randomRows(4, 128, false), 4, 128, "empty first");
    checkBoth(randomRows(4, 128, false), 4, {}, 0, 128, "empty second");
    // Pair level: matchImagePairBoth on the CPU equals the two matchImagePair calls.
    ImageFeatures first;
    first.imageId = 1;
    first.name = "a.png";
    first.width = 64;
    first.height = 64;
    ImageFeatures second;
    second.imageId = 2;
    second.name = "b.png";
    second.width = 64;
    second.height = 64;
    first.descriptors = randomRows(24, 128, false);
    second.descriptors = randomRows(24, 128, false);
    for (std::uint32_t i = 0; i < 24; ++i) {
        first.keypoints.push_back({10.0 + i, 20.0 + i});
        second.keypoints.push_back({30.0 + i, 40.0 + i});
    }
    MatchOptions strict;
    MatchOptions wide = strict;
    wide.requireMutualBest = false;
    const auto [bothStrict, bothWide] = matchImagePairBoth(nullptr, first, second, strict, wide);
    require(bothStrict == matchImagePair(nullptr, first, second, strict),
            "matchImagePairBoth strict set equals matchImagePair");
    require(bothWide == matchImagePair(nullptr, first, second, wide),
            "matchImagePairBoth wide set equals matchImagePair");
    std::cout << "PASS matching both-sweep (bit-identical forward/backward lists and pair "
                 "sets)\n";
}

} // namespace

// Focused noisy/outlier regression at the geometric seam: with pixel noise and a quarter of
// gross outliers, verification must still recover the pose and the inlier mask must come
// from pose-supported geometry, so outliers are excluded rather than counted.
void testTwoViewNoisyOutliers()
{
    const SyntheticPair scene = makePair(20.0, 1.0, 300, 1.0, 7u);
    const std::size_t good = scene.first.size();
    require(good > 100, "enough good correspondences");
    std::vector<std::pair<std::uint32_t, std::uint32_t>> matches;
    for (std::size_t index = 0; index < good; ++index) {
        matches.push_back({static_cast<std::uint32_t>(index), static_cast<std::uint32_t>(index)});
    }
    std::mt19937 rng(4242u);
    const std::size_t outliers = good / 4;
    for (std::size_t index = 0; index < outliers; ++index) {
        const std::uint32_t a = static_cast<std::uint32_t>(rng() % good);
        std::uint32_t b = static_cast<std::uint32_t>(rng() % good);
        if (b == a) {
            b = static_cast<std::uint32_t>((b + 1) % good);
        }
        matches.push_back({a, b});
    }
    TwoViewOptions options;
    const TwoViewResult result =
        verifyPair(scene.intrinsics, scene.intrinsics, scene.first, scene.second, matches, options);
    require(result.ok, "noisy verification with outliers still succeeds: " + result.rejection);
    std::size_t inliers = 0;
    for (const char flag : result.inliers) {
        inliers += flag != 0;
    }
    require(inliers >= good * 7 / 10, "most good correspondences are inliers, got " +
                                         std::to_string(inliers) + " of " + std::to_string(good));
    require(inliers <= good + outliers / 4,
            "gross outliers are not counted as pose-supported inliers, got " +
                std::to_string(inliers) + " of " + std::to_string(matches.size()));
    const Rigid3 firstPose = scene.truth;
    const Rigid3 secondPose = lookAt(20.0 * kPi / 180.0, 0.2, 3.0);
    const Mat3 truthRotation = secondPose.rotation * transpose(firstPose.rotation);
    double rotationError = 0.0;
    for (std::size_t index = 0; index < 9; ++index) {
        rotationError = std::max(rotationError,
                                 std::fabs(result.relativePose.rotation.m[index] -
                                           truthRotation.m[index]));
    }
    require(rotationError < 0.05, "rotation survives noise and outliers, error " +
                                      std::to_string(rotationError));
    std::cout << "PASS two-view noisy/outlier seam (inliers " << inliers << "/" << matches.size()
              << ", good " << good << ", rotation error " << rotationError << ")\n";
}

void testRefineDegeneratePose()
{
    // A verified pair must be left bit-identical by the opt-in fallback; the flag only
    // adds a rescue after the normal support pass fails.
    AlignOptions alignOptions;
    require(!alignOptions.calibratedPairFallback,
            "calibrated pair fallback is opt-in and off by default");
    TwoViewOptions defaultOptions;
    require(!defaultOptions.refineDegeneratePose,
            "degenerate-pose refinement is opt-in and off by default");

    const SyntheticPair scene = makePair(20.0, 1.0, 240, 0.3, 27u);
    std::vector<std::pair<std::uint32_t, std::uint32_t>> matches;
    for (std::size_t index = 0; index < scene.first.size(); ++index) {
        matches.push_back({static_cast<std::uint32_t>(index),
                           static_cast<std::uint32_t>(index)});
    }
    const FundamentalEstimate fundamental = estimateFundamentalRansac(
        scene.first, scene.second, matches, defaultOptions);
    require(fundamental.ok, "the synthetic pair has a focal-free F: " +
                                fundamental.rejection);
    const TwoViewResult baseline = verifyPairWithFundamental(
        scene.intrinsics, scene.intrinsics, scene.first, scene.second, matches,
        defaultOptions, fundamental);
    require(baseline.ok, "the baseline verifier accepts the pair: " + baseline.rejection);
    TwoViewOptions refinedOptions = defaultOptions;
    refinedOptions.refineDegeneratePose = true;
    const TwoViewResult refined = verifyPairWithFundamental(
        scene.intrinsics, scene.intrinsics, scene.first, scene.second, matches,
        refinedOptions, fundamental);
    require(refined.ok, "the fallback leaves a verified pair accepted: " + refined.rejection);
    for (std::size_t index = 0; index < 9; ++index) {
        require(refined.relativePose.rotation.m[index] ==
                    baseline.relativePose.rotation.m[index],
                "the fallback must not change an already-verified rotation");
    }
    for (std::size_t index = 0; index < 3; ++index) {
        const double a = index == 0 ? refined.relativePose.translation.x
                                    : index == 1 ? refined.relativePose.translation.y
                                                 : refined.relativePose.translation.z;
        const double b = index == 0 ? baseline.relativePose.translation.x
                                    : index == 1 ? baseline.relativePose.translation.y
                                                 : baseline.relativePose.translation.z;
        require(a == b, "the fallback must not change an already-verified translation");
    }

    // A deliberately wrong pixel-unit F must be handled deterministically and must never
    // publish a model that the same support gate cannot verify.
    FundamentalEstimate bad = fundamental;
    bad.fundamental = Mat3{};
    bad.fundamental.at(0, 2) = 0.01;
    bad.fundamental.at(1, 2) = -0.02;
    bad.fundamental.at(2, 0) = -0.01;
    bad.fundamental.at(2, 1) = 0.02;
    bad.fundamental.at(2, 2) = 0.0;
    bad.inliers.assign(matches.size(), 1);
    const TwoViewResult firstBad = verifyPairWithFundamental(
        scene.intrinsics, scene.intrinsics, scene.first, scene.second, matches,
        refinedOptions, bad);
    const TwoViewResult secondBad = verifyPairWithFundamental(
        scene.intrinsics, scene.intrinsics, scene.first, scene.second, matches,
        refinedOptions, bad);
    require(firstBad.ok == secondBad.ok, "the fallback is deterministic");
    if (firstBad.ok) {
        std::size_t supported = 0;
        for (const char flag : firstBad.inliers) {
            supported += flag != 0;
        }
        require(supported >= static_cast<std::size_t>(refinedOptions.minimumInliers),
                "a fallback acceptance must carry the normal support");
    }
    std::cout << "PASS refine degenerate pose (verified pair unchanged, bad F deterministic)\n";
}

void testSimilarity3()
{
    std::mt19937_64 rng(4242u);
    std::uniform_real_distribution<double> unit(-1.0, 1.0);
    // Known similarity dst = s R src + t (rotation about z).
    const double angle = 0.37;
    const double c = std::cos(angle);
    const double s = std::sin(angle);
    Mat3 rotation;
    rotation.at(0, 0) = c;
    rotation.at(0, 1) = -s;
    rotation.at(1, 0) = s;
    rotation.at(1, 1) = c;
    rotation.at(2, 2) = 1.0;
    const double scale = 2.5;
    const Vec3 shift{0.3, -0.7, 1.1};
    std::vector<Vec3> src, dst;
    for (int i = 0; i < 60; ++i) {
        const Vec3 p{unit(rng) * 3.0, unit(rng) * 3.0, unit(rng) * 3.0 + 5.0};
        src.push_back(p);
        dst.push_back(scale * (rotation * p) + shift);
    }
    Similarity3 est;
    std::vector<char> inliers;
    require(estimateSimilarity3(src, dst, 1e-9, 10, 200, est, inliers), "sim3 clean solve failed");
    require(std::fabs(est.scale - scale) < 1e-6, "sim3 scale wrong");
    require((est.translation - shift).x * (est.translation - shift).x +
                (est.translation - shift).y * (est.translation - shift).y +
                (est.translation - shift).z * (est.translation - shift).z <
            1e-12, "sim3 translation wrong");
    require(std::fabs((est.rotation * transpose(rotation)).at(0, 0) - 1.0) < 1e-6 &&
                std::fabs((est.rotation * transpose(rotation)).at(1, 1) - 1.0) < 1e-6 &&
                std::fabs((est.rotation * transpose(rotation)).at(2, 2) - 1.0) < 1e-6,
            "sim3 rotation wrong");
    // 40% gross outliers must not break the consensus solve.
    for (int i = 0; i < 24; ++i) {
        dst[i] = dst[i] + Vec3{10.0, -8.0, 6.0};
    }
    require(estimateSimilarity3(src, dst, 1e-6, 20, 2000, est, inliers), "sim3 outlier solve failed");
    require(std::fabs(est.scale - scale) < 1e-4, "sim3 outlier scale wrong");
    // Wrong (random) shared tracks must fail closed, not return a bogus similarity.
    std::vector<Vec3> randomDst;
    for (int i = 0; i < 60; ++i) {
        randomDst.push_back({unit(rng) * 100.0, unit(rng) * 100.0, unit(rng) * 100.0});
    }
    Similarity3 dummy;
    std::vector<char> dummyInliers;
    require(!estimateSimilarity3(src, randomDst, 1e-9, 30, 500, dummy, dummyInliers),
            "sim3 accepted wrong shared tracks");
    require(!estimateSimilarity3({}, {}, 1.0, 3, 10, dummy, dummyInliers), "sim3 accepted empty input");
}

void testGraphGrowthAdversarial()
{
    const std::uint32_t size = 480;
    const SyntheticCapture capture = makeCapture(10, size, 777u);
    std::mt19937 descriptorRng(2468u);
    std::uniform_real_distribution<float> unit(0.0f, 1.0f);
    std::vector<std::vector<float>> pointDescriptors(capture.points.size(),
                                                      std::vector<float>(128, 0.0f));
    for (auto& descriptor : pointDescriptors) {
        float norm = 0.0f;
        for (float& value : descriptor) {
            value = unit(descriptorRng);
            norm += value * value;
        }
        norm = std::sqrt(norm);
        for (float& value : descriptor) {
            value /= norm;
        }
    }
    auto buildFeatures = [&](std::size_t viewCount) {
        std::vector<ImageFeatures> features;
        std::vector<std::vector<int>> pointOfKeypoint(viewCount);
        for (std::size_t view = 0; view < viewCount; ++view) {
            ImageFeatures feature;
            feature.imageId = view + 1;
            feature.name = "view" + std::to_string(view) + ".png";
            feature.width = size;
            feature.height = size;
            for (std::size_t point = 0; point < capture.points.size(); ++point) {
                const ProjectedPoint projected =
                    project(capture.cameras[view], capture.points[point]);
                if (!projected.valid || !inImage(capture.cameras[view], projected.u, projected.v)) {
                    continue;
                }
                pointOfKeypoint[view].push_back(static_cast<int>(point));
                feature.keypoints.push_back({projected.u, projected.v});
                feature.descriptors.insert(feature.descriptors.end(),
                                           pointDescriptors[point].begin(),
                                           pointDescriptors[point].end());
            }
            features.push_back(std::move(feature));
        }
        return std::make_pair(features, pointOfKeypoint);
    };
    // The driver sorts features in place by (content key, image id); injected pair indices
    // must refer to that post-sort order.
    auto sortedPosOf = [](const std::vector<ImageFeatures>& features) {
        std::vector<std::size_t> order(features.size());
        std::iota(order.begin(), order.end(), std::size_t{0});
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            const std::uint64_t ka = featureContentKey(features[a]);
            const std::uint64_t kb = featureContentKey(features[b]);
            if (ka != kb) {
                return ka < kb;
            }
            return features[a].imageId < features[b].imageId;
        });
        std::vector<std::size_t> sortedPos(features.size());
        for (std::size_t i = 0; i < order.size(); ++i) {
            sortedPos[order[i]] = i;
        }
        return sortedPos;
    };
    auto trueMatches = [](const std::vector<int>& aPoints, const std::vector<int>& bPoints) {
        std::unordered_map<int, std::uint32_t> keypointOfPointB;
        for (std::size_t kb = 0; kb < bPoints.size(); ++kb) {
            keypointOfPointB[bPoints[kb]] = static_cast<std::uint32_t>(kb);
        }
        std::vector<std::pair<std::uint32_t, std::uint32_t>> matches;
        for (std::size_t ka = 0; ka < aPoints.size(); ++ka) {
            const auto found = keypointOfPointB.find(aPoints[ka]);
            if (found != keypointOfPointB.end()) {
                matches.push_back({static_cast<std::uint32_t>(ka), found->second});
            }
        }
        return matches;
    };
    AlignOptions options;
    options.maximumImages = 16;
    options.twoView.minimumInliers = 16;
    options.pnp.minimumInliers = 10;
    options.match.ratioThreshold = 0.85f;

    // Case 1: chain-only verified graph (i, i+1). Every view beyond the seed must be
    // resected through the full track graph, and all 8 views must register.
    {
        auto built = buildFeatures(8);
        const std::vector<std::size_t> pos = sortedPosOf(built.first);
        std::vector<InjectedPair> chain;
        for (std::size_t i = 0; i + 1 < 8; ++i) {
            InjectedPair pair;
            pair.first = pos[i];
            pair.second = pos[i + 1];
            pair.matches = trueMatches(built.second[i], built.second[i + 1]);
            chain.push_back(std::move(pair));
        }
        options.injectedMatches = &chain;
        AlignOutput output = alignFeatures(nullptr, built.first, options);
        options.injectedMatches = nullptr;
        require(output.report.imagesRegistered == 8,
                "chain graph grows to all 8 views through the track graph, got " +
                    std::to_string(output.report.imagesRegistered) + " (" +
                    output.report.failure + ")");
        require(output.report.meanReprojectionError < 2.0, "chain growth stays accurate");
    }

    // Case 2: corrupt one view (all its keypoints shifted). It must NOT register (no false
    // success on inconsistent data) and the remaining 7 views must still register cleanly.
    {
        auto built = buildFeatures(8);
        // Per-keypoint random displacement: geometrically inconsistent (unlike a uniform
        // shift, which is a valid principal-point change and must stay registrable).
        std::mt19937 corruptRng(9182u);
        std::uniform_real_distribution<double> jitter(-30.0, 30.0);
        for (auto& keypoint : built.first[7].keypoints) {
            keypoint.x += jitter(corruptRng);
            keypoint.y += jitter(corruptRng);
        }
        const std::vector<std::size_t> pos = sortedPosOf(built.first);
        std::vector<InjectedPair> full;
        for (std::size_t a = 0; a < 8; ++a) {
            for (std::size_t b = a + 1; b < 8; ++b) {
                InjectedPair pair;
                pair.first = pos[a];
                pair.second = pos[b];
                pair.matches = trueMatches(built.second[a], built.second[b]);
                if (!pair.matches.empty()) {
                    full.push_back(std::move(pair));
                }
            }
        }
        options.injectedMatches = &full;
        AlignOutput output = alignFeatures(nullptr, built.first, options);
        options.injectedMatches = nullptr;
        require(output.report.imagesRegistered == 7,
                "corrupt view is not registered, got " +
                    std::to_string(output.report.imagesRegistered));
        bool view7registered = false;
        for (const SfmImage& image : output.model.images) {
            if (image.name == "view7.png" && image.registered) {
                view7registered = true;
            }
        }
        require(!view7registered, "corrupt view7.png stays unregistered");
        require(output.report.meanReprojectionError < 2.0,
                "corrupt run leaves the accepted model accurate, reproj " +
                    std::to_string(output.report.meanReprojectionError));
    }

    // Case 3: a disconnected two-view island must never be merged or registered into the
    // main model (no false success on disconnected input).
    {
        auto built = buildFeatures(10);
        const std::vector<std::size_t> pos = sortedPosOf(built.first);
        std::vector<InjectedPair> mixed;
        for (std::size_t a = 0; a < 8; ++a) {
            for (std::size_t b = a + 1; b < 8; ++b) {
                InjectedPair pair;
                pair.first = pos[a];
                pair.second = pos[b];
                pair.matches = trueMatches(built.second[a], built.second[b]);
                if (!pair.matches.empty()) {
                    mixed.push_back(std::move(pair));
                }
            }
        }
        InjectedPair island;
        island.first = pos[8];
        island.second = pos[9];
        island.matches = trueMatches(built.second[8], built.second[9]);
        if (!island.matches.empty()) {
            mixed.push_back(std::move(island));
        }
        options.injectedMatches = &mixed;
        AlignOutput output = alignFeatures(nullptr, built.first, options);
        options.injectedMatches = nullptr;
        require(output.report.imagesRegistered == 8,
                "disconnected island is not registered, got " +
                    std::to_string(output.report.imagesRegistered));
        for (const SfmImage& image : output.model.images) {
            require(!(image.name == "view8.png" && image.registered), "island view8 not registered");
            require(!(image.name == "view9.png" && image.registered), "island view9 not registered");
        }
        // Case 4: the opt-in frontier bridge must fail closed on the same disconnected
        // island. There is no verified frontier and no overlap, so it cannot add a view.
        options.injectedMatches = &mixed;
        options.islandBridge = true;
        AlignOutput bridged = alignFeatures(nullptr, built.first, options);
        options.islandBridge = false;
        options.injectedMatches = nullptr;
        require(bridged.report.imagesRegistered == 8,
                "island bridge leaves a disconnected island unregistered, got " +
                    std::to_string(bridged.report.imagesRegistered));
        require(bridged.report.islandBridge.enabled,
                "island bridge report is enabled");
        require(bridged.report.islandBridge.islandsAccepted == 0,
                "island bridge accepts no disconnected island");
        for (const SfmImage& image : bridged.model.images) {
            require(!(image.name == "view8.png" && image.registered),
                    "bridge keeps island view8 unregistered");
            require(!(image.name == "view9.png" && image.registered),
                    "bridge keeps island view9 unregistered");
        }
        require(bridged.report.meanReprojectionError < 2.0,
                "bridge abstention leaves the accepted model accurate");
    }
}

void testPnPRobustOpencv()
{
    if (!opencvVerifierAvailable()) {
        return; // build without the pinned OpenCV pack skips this leg
    }
    const std::uint32_t size = 640;
    const Intrinsics intrinsics = testIntrinsics(size, 1.2);
    const Rigid3 truth = lookAt(0.7, 0.25, 3.0);
    std::mt19937 rng(31337u);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::vector<Vec3> points;
    for (int index = 0; index < 150; ++index) {
        const double theta = unit(rng) * 2.0 * kPi;
        const double z = 2.0 * unit(rng) - 1.0;
        const double r = std::sqrt(std::max(0.0, 1.0 - z * z));
        points.push_back({r * std::cos(theta), r * std::sin(theta), z});
    }
    auto rotationErrorDeg = [](const Mat3& a, const Mat3& b) {
        const Mat3 product = transpose(a) * b;
        const double trace = product.at(0, 0) + product.at(1, 1) + product.at(2, 2);
        const double cosine = std::min(1.0, std::max(-1.0, (trace - 1.0) / 2.0));
        return std::acos(cosine) * 180.0 / kPi;
    };
    auto makePixels = [&](const Intrinsics& camIntrinsics, const Rigid3& pose,
                          const std::vector<Vec3>& pts) {
        Camera camera;
        camera.intrinsics = camIntrinsics;
        camera.width = size;
        camera.height = size;
        camera.worldToCamera = pose;
        std::vector<Vec2> pixels;
        for (const Vec3& point : pts) {
            const ProjectedPoint projected = project(camera, point);
            require(projected.valid, "synthetic P3P projection valid");
            pixels.push_back({projected.u, projected.v});
        }
        return pixels;
    };
    PnpOptions options; // native defaults: 1000 iterations, 3 px gate, 12 inliers
    // Clean recovery.
    const std::vector<Vec2> pixels = makePixels(intrinsics, truth, points);
    const PnpResult clean = solvePnPRobustOpencv(intrinsics, points, pixels, options);
    require(clean.ok, "clean P3P resection succeeds: " + clean.rejection);
    require(rotationErrorDeg(clean.pose.rotation, truth.rotation) < 0.05,
            "clean P3P rotation accurate");
    std::size_t cleanInliers = 0;
    for (const char flag : clean.inliers) {
        if (flag != 0) {
            ++cleanInliers;
        }
    }
    require(cleanInliers >= 140, "clean P3P keeps almost all inliers");
    // Determinism: identical inputs give the identical pose.
    const PnpResult again = solvePnPRobustOpencv(intrinsics, points, pixels, options);
    // R * transpose(R) can round away from the identity even for identical matrices.
    require(again.ok && norm(again.pose.translation - clean.pose.translation) == 0.0 &&
                std::equal(again.pose.rotation.m, again.pose.rotation.m + 9,
                           clean.pose.rotation.m) &&
                again.inliers == clean.inliers,
            "P3P resection is deterministic");
    // 40% gross outliers: low-inlier real-like fixture must still recover the pose.
    std::vector<Vec2> noisy = pixels;
    for (std::size_t i = 0; i < noisy.size(); i += 5) {
        for (std::size_t j = 0; j < noisy.size(); j += 5) {
            noisy[j].x += 25.0;
            noisy[j].y -= 31.0;
        }
        (void)i;
    }
    for (std::size_t j = 0; j < noisy.size(); j += 5) {
        noisy[j].x += 25.0;
        noisy[j].y -= 31.0;
    }
    const PnpResult robust = solvePnPRobustOpencv(intrinsics, points, noisy, options);
    require(robust.ok, "outlier P3P resection succeeds: " + robust.rejection);
    require(rotationErrorDeg(robust.pose.rotation, truth.rotation) < 0.2,
            "outlier P3P rotation stays accurate, got " +
                std::to_string(rotationErrorDeg(robust.pose.rotation, truth.rotation)));
    // Garbage observations must fail closed, never return a dubious pose.
    std::vector<Vec2> garbage;
    for (std::size_t i = 0; i < points.size(); ++i) {
        garbage.push_back({unit(rng) * size, unit(rng) * size});
    }
    const PnpResult bad = solvePnPRobustOpencv(intrinsics, points, garbage, options);
    require(!bad.ok, "garbage P3P input fails closed");
    // RADIAL convention: distorted observations must be solved with the same k1.
    Intrinsics radial = intrinsics;
    radial.model = CameraModel::radialTangential;
    radial.k1 = -0.05;
    const std::vector<Vec2> distorted = makePixels(radial, truth, points);
    const PnpResult radialResult = solvePnPRobustOpencv(radial, points, distorted, options);
    require(radialResult.ok, "radial P3P resection succeeds: " + radialResult.rejection);
    require(rotationErrorDeg(radialResult.pose.rotation, truth.rotation) < 0.2,
            "radial P3P rotation accurate");
}

void testSharedIntrinsicsRecovery()
{
    // Controlled calibration regression: synthetic scene with known shared (f, k1), model
    // started from a WRONG pinhole prior (factor 0.8 vs true 1.2, k1=0 vs true -0.08) and
    // perturbed poses. bundleAdjust with refineSharedIntrinsics must recover f within a few
    // percent and reduce pose error - or, if unobservable, fail closed without corrupting.
    const std::uint32_t size = 640;
    Intrinsics truth = testIntrinsics(size, 1.2);
    truth.model = CameraModel::radialTangential;
    truth.k1 = -0.08;
    const SyntheticCapture capture = makeCapture(8, size, 5150u);
    // Builds (images, points, observations) with exact geometry, wrong shared prior factor.
    auto buildFixture = [&](double priorFactor, std::vector<SfmImage>& imagesOut,
                            std::vector<SfmPoint>& pointsOut,
                            std::vector<BaObservation>& observationsOut) {
        std::mt19937 rng2(60221u);
        std::uniform_real_distribution<double> noise(-0.5, 0.5);
        for (std::size_t view = 0; view < capture.images.size(); ++view) {
            SfmImage image;
            image.id = view + 1;
            image.name = "view" + std::to_string(view) + ".png";
            image.camera.intrinsics = testIntrinsics(size, priorFactor); // wrong prior
            image.camera.width = size;
            image.camera.height = size;
            image.registered = true;
            image.camera.worldToCamera = capture.cameras[view].worldToCamera;
            imagesOut.push_back(std::move(image));
        }
        for (const Vec3& point : capture.points) {
            SfmPoint sfmPoint;
            sfmPoint.position = point;
            pointsOut.push_back(std::move(sfmPoint));
        }
        for (std::size_t view = 0; view < capture.images.size(); ++view) {
            Camera truthCamera;
            truthCamera.intrinsics = truth;
            truthCamera.width = size;
            truthCamera.height = size;
            truthCamera.worldToCamera = capture.cameras[view].worldToCamera;
            for (std::size_t point = 0; point < capture.points.size(); ++point) {
                const ProjectedPoint projected = project(truthCamera, capture.points[point]);
                if (!projected.valid || !inImage(truthCamera, projected.u, projected.v)) {
                    continue;
                }
                observationsOut.push_back({view, point, {projected.u + noise(rng2) * 0.3,
                                                          projected.v + noise(rng2) * 0.3}});
            }
        }
    };
    // Leg A: mild prior error (1.15 vs true 1.2) - the shared focal must be recovered tightly.
    {
        std::vector<SfmImage> imagesA;
        std::vector<SfmPoint> pointsA;
        std::vector<BaObservation> observationsA;
        buildFixture(1.15, imagesA, pointsA, observationsA);
        BaOptions optionsA;
        optionsA.refineSharedIntrinsics = true;
        optionsA.maxIterations = 600;
        const BaResult resultA = bundleAdjust(imagesA, pointsA, observationsA, optionsA);
        require(resultA.ok, "mild-prior calibration BA runs");
        const double fA = imagesA.front().camera.intrinsics.fx;
        require(std::fabs(fA - truth.fx) / truth.fx < 0.03,
                "mild-prior shared focal recovered within 3%, got " + std::to_string(fA) +
                    " vs true " + std::to_string(truth.fx));
    }
    // Leg B: far prior error (0.8 vs true 1.2) - the optimizer must make substantial
    // progress toward the truth and stay finite/sane (fail-closed shape), even though the
    // far prior is only weakly observable jointly with the free geometry.
    {
        std::vector<SfmImage> images;
        std::vector<SfmPoint> points;
        std::vector<BaObservation> observations;
        buildFixture(0.8, images, points, observations);
        require(observations.size() > 400, "calibration fixture has observations");
        const BaResult before = reprojectionStats(images, points, observations);
        BaOptions options;
        options.refineSharedIntrinsics = true;
        options.maxIterations = 600;
        const BaResult result = bundleAdjust(images, points, observations, options);
        require(result.ok, "far-prior calibration BA runs");
        const double fB = images.front().camera.intrinsics.fx;
        const double k1B = images.front().camera.intrinsics.k1;
        std::cout << "  [calib far-prior] iters " << result.iterations << " f " << fB << " k1 "
                  << k1B << " reproj " << result.meanReprojectionError << " (was "
                  << before.meanReprojectionError << ")" << std::endl;
        require(result.iterations > 50, "far-prior intrinsics BA actually iterates (no stall)");
        require(fB > 0.8 * size + 0.5 * (truth.fx - 0.8 * size) && fB < truth.fx * 1.05,
                "far-prior focal moves at least halfway to the truth, got " + std::to_string(fB));
        require(std::isfinite(fB) && std::fabs(k1B) <= 2.0, "far-prior result stays in the sane bracket");
        require(result.meanReprojectionError < before.meanReprojectionError,
                "far-prior BA reduces the residual");
    }
}


void testCommonValidationAdversarial()
{
    // Adversarial scorer check: a FIXED match set containing one garbage observation must
    // score worse than the same-size all-good set, and the fixed denominator (total) means
    // dropping the bad observation cannot improve the score - it is counted as penalized.
    const std::uint32_t size = 640;
    const Intrinsics intr = testIntrinsics(size, 1.2);
    std::vector<Vec3> points;
    for (int i = 0; i < 11; ++i) {
        points.push_back({-0.5 + 0.1 * i, 0.05 * (i % 3), 0.5 + 0.05 * i});
    }
    std::vector<ImageFeatures> features(2);
    for (int v = 0; v < 2; ++v) {
        features[v].imageId = v + 1;
        features[v].name = "v" + std::to_string(v) + ".png";
        features[v].width = size;
        features[v].height = size;
    }
    SfmModel model;
    for (int v = 0; v < 2; ++v) {
        SfmImage image;
        image.id = v + 1;
        image.name = features[v].name;
        image.camera.intrinsics = intr;
        image.camera.width = size;
        image.camera.height = size;
        image.camera.worldToCamera = lookAt(v == 0 ? 0.0 : 0.4, 0.0, 4.0);
        image.registered = true;
        model.images.push_back(std::move(image));
        Camera camera = image.camera;
        for (const Vec3& point : points) {
            const ProjectedPoint projected = project(camera, point);
            require(projected.valid && inImage(camera, projected.u, projected.v),
                    "adversarial fixture projects into both views");
            features[v].keypoints.push_back({projected.u, projected.v});
        }
    }
    auto buildSet = [&](bool garbage) {
        CommonMatchSet set;
        set.stride = 1;
        CommonMatchSet::Pair pair;
        pair.first = 0;
        pair.second = 1;
        for (std::size_t i = 0; i < points.size(); ++i) {
            pair.matches.push_back({static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(i)});
        }
        set.pairs.push_back(pair);
        set.total = static_cast<int>(points.size());
        if (garbage) {
            // Corrupt the last match's second-view observation: geometrically inconsistent.
            features[1].keypoints.back().x += 50.0;
            features[1].keypoints.back().y -= 50.0;
        }
        return set;
    };
    const CommonMatchSet goodSet = buildSet(false);
    const CommonValidationScore good = scoreCommonValidation(model, features, goodSet, 4.0);
    require(good.total == 11 && good.penalized == 0, "all-good set: no penalties, fixed total");
    require(good.cappedMeanPx < 0.5, "all-good set scores well, got " +
                                        std::to_string(good.cappedMeanPx));
    const CommonMatchSet badSet = buildSet(true);
    const CommonValidationScore bad = scoreCommonValidation(model, features, badSet, 4.0);
    require(bad.total == 11, "denominator is the fixed set size, not the scorable count");
    require(bad.penalized >= 1, "garbage match is penalized, not skipped");
    require(bad.cappedMeanPx > good.cappedMeanPx,
            "a bad observation worsens the fixed-set score (dropping it cannot help)");
    require(bad.medianPx < 1.0, "median stays robust to the single outlier");
    // Unregistered candidate: everything penalized at the cap, nothing silently skipped.
    model.images[1].registered = false;
    const CommonValidationScore unreg = scoreCommonValidation(model, features, goodSet, 4.0);
    require(unreg.penalized == 11 && unreg.total == 11, "unregistered endpoint penalizes all");
    require(unreg.medianPx == 4.0, "penalized matches score the cap");
}

void testCameraPolish()
{
    const std::uint32_t size = 480;
    const SyntheticCapture capture = makeCapture(8, size, 9090u);
    const std::size_t viewCount = capture.cameras.size();
    std::vector<ImageFeatures> features(viewCount);
    std::vector<std::unordered_map<int, std::uint32_t>> keypointOfPoint(viewCount);
    SfmModel model;
    for (std::size_t view = 0; view < viewCount; ++view) {
        ImageFeatures feature;
        feature.imageId = view + 1;
        feature.name = "view" + std::to_string(view) + ".png";
        feature.width = size;
        feature.height = size;
        for (std::size_t point = 0; point < capture.points.size(); ++point) {
            const ProjectedPoint projected =
                project(capture.cameras[view], capture.points[point]);
            if (!projected.valid || !inImage(capture.cameras[view], projected.u, projected.v)) {
                continue;
            }
            keypointOfPoint[view][static_cast<int>(point)] =
                static_cast<std::uint32_t>(feature.keypoints.size());
            feature.keypoints.push_back({projected.u, projected.v});
        }
        features[view] = std::move(feature);
        SfmImage image;
        image.id = view + 1;
        image.name = "view" + std::to_string(view) + ".png";
        image.camera = capture.cameras[view];
        image.camera.id = 1;
        image.registered = true;
        model.images.push_back(image);
    }
    for (std::size_t point = 0; point < capture.points.size(); ++point) {
        SfmPoint track;
        track.position = capture.points[point];
        for (std::size_t view = 0; view < viewCount; ++view) {
            const auto found = keypointOfPoint[view].find(static_cast<int>(point));
            if (found != keypointOfPoint[view].end()) {
                track.observations.push_back({view + 1, found->second});
            }
        }
        if (track.observations.size() >= 3) {
            model.points.push_back(track);
        }
    }
    model.registeredCount = static_cast<std::uint32_t>(viewCount);
    // Corrupt one camera by ~6 degrees about the world origin.
    const std::size_t victim = 3;
    const Rigid3 truth = model.images[victim].camera.worldToCamera;
    const double angle = 6.0 * kPi / 180.0;
    Mat3 rotZ{};
    rotZ.m[0] = std::cos(angle); rotZ.m[1] = -std::sin(angle);
    rotZ.m[3] = std::sin(angle); rotZ.m[4] = std::cos(angle);
    rotZ.m[8] = 1.0;
    Rigid3 wrong;
    wrong.rotation = rotZ * truth.rotation;
    wrong.translation = rotZ * truth.translation;
    model.images[victim].camera.worldToCamera = wrong;

    AlignOptions options;
    options.pnp.minimumInliers = 12;
    options.cameraPolishRounds = 2;

    // Adversarial: scrambled 2D observations have no geometric consensus, so the corrupt
    // pose must be preserved (fail closed), not "repaired" into another wrong pose.
    {
        std::vector<ImageFeatures> scrambled = features;
        std::mt19937 rng(31u);
        std::uniform_real_distribution<double> unit(0.0, 1.0);
        for (auto& keypoint : scrambled[victim].keypoints) {
            keypoint = {unit(rng) * size, unit(rng) * size};
        }
        SfmModel guarded = model;
        const CameraPolishReport adversarial =
            polishRegisteredCameras(guarded, scrambled, options, 1);
        require(adversarial.camerasRepaired == 0,
                "scrambled observations never trigger a repair, repaired " +
                    std::to_string(adversarial.camerasRepaired));
        for (int i = 0; i < 9; ++i) {
            require(guarded.images[victim].camera.worldToCamera.rotation.m[i] ==
                        wrong.rotation.m[i],
                    "adversarial: corrupt pose preserved");
        }
    }

    // Real repair: the LOO resection from independently supported tracks must recover the
    // corrupted camera, and the clean cameras must stay byte-identical.
    const CameraPolishReport report = polishRegisteredCameras(model, features, options, 2);
    require(report.camerasRepaired >= 1,
            "polish repairs the corrupted camera, repaired " +
                std::to_string(report.camerasRepaired));
    const Mat3 relative =
        transpose(truth.rotation) * model.images[victim].camera.worldToCamera.rotation;
    double cosine = (relative.m[0] + relative.m[4] + relative.m[8] - 1.0) * 0.5;
    cosine = std::min(1.0, std::max(-1.0, cosine));
    const double recoveredDegrees = std::acos(cosine) * 180.0 / kPi;
    require(recoveredDegrees < 1.0,
            "repaired rotation within 1 deg of truth, got " + std::to_string(recoveredDegrees));
    // Clean views must not move appreciably (the post-repair global BA may distribute
    // floating-point-level steps, so compare with a tight tolerance, not bitwise).
    for (std::size_t view = 0; view < viewCount; ++view) {
        if (view == victim) {
            continue;
        }
        for (int i = 0; i < 9; ++i) {
            require(std::fabs(model.images[view].camera.worldToCamera.rotation.m[i] -
                              capture.cameras[view].worldToCamera.rotation.m[i]) < 1e-6,
                    "clean view pose untouched (idempotent)");
        }
    }
}

void testCvRefine()
{
    const std::uint32_t size = 480;
    const double trueFactor = 1.2;
    const double modelFactor = 0.9; // wrong prior the refinement must recover from
    const Intrinsics truthIntrinsics = testIntrinsics(size, trueFactor);
    const double trueF = truthIntrinsics.fx;
    std::mt19937 pointRng(4242u);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::vector<Vec3> points;
    for (int index = 0; index < 260; ++index) {
        const double theta = unit(pointRng) * 2.0 * kPi;
        const double z = 2.0 * unit(pointRng) - 1.0;
        const double r = std::sqrt(std::max(0.0, 1.0 - z * z));
        points.push_back({r * std::cos(theta), r * std::sin(theta), z});
    }
    // Build a registered model whose poses are exact but whose intrinsics carry the wrong
    // prior; the keypoints come from projecting with the TRUE intrinsics (RGB-derived truth).
    auto buildModel = [&](const std::vector<Rigid3>& poses, const Intrinsics& truthK) {
        const std::size_t viewCount = poses.size();
        std::vector<ImageFeatures> features(viewCount);
        std::vector<std::unordered_map<int, std::uint32_t>> keypointOfPoint(viewCount);
        SfmModel model;
        for (std::size_t view = 0; view < viewCount; ++view) {
            Camera camera;
            camera.id = 1;
            camera.width = size;
            camera.height = size;
            camera.intrinsics = truthK;
            camera.worldToCamera = poses[view];
            ImageFeatures feature;
            feature.imageId = view + 1;
            feature.name = "view" + std::to_string(view) + ".png";
            feature.width = size;
            feature.height = size;
            for (std::size_t point = 0; point < points.size(); ++point) {
                const ProjectedPoint projected = project(camera, points[point]);
                if (!projected.valid || !inImage(camera, projected.u, projected.v)) {
                    continue;
                }
                keypointOfPoint[view][static_cast<int>(point)] =
                    static_cast<std::uint32_t>(feature.keypoints.size());
                feature.keypoints.push_back({projected.u, projected.v});
            }
            features[view] = std::move(feature);
            SfmImage image;
            image.id = view + 1;
            image.name = "view" + std::to_string(view) + ".png";
            image.camera = camera;
            image.camera.intrinsics = testIntrinsics(size, modelFactor); // wrong prior
            image.registered = true;
            model.images.push_back(image);
        }
        for (std::size_t point = 0; point < points.size(); ++point) {
            SfmPoint track;
            track.position = points[point];
            for (std::size_t view = 0; view < viewCount; ++view) {
                const auto found = keypointOfPoint[view].find(static_cast<int>(point));
                if (found != keypointOfPoint[view].end()) {
                    track.observations.push_back({view + 1, found->second});
                }
            }
            if (track.observations.size() >= 3) {
                model.points.push_back(track);
            }
        }
        model.registeredCount = static_cast<std::uint32_t>(viewCount);
        return std::make_pair(features, model);
    };
    AlignOptions options;
    options.cvRefineIterations = 4;
    // Broad control: 8 views around the full circle - focal is observable; the held-out
    // cross-validated refinement must accept and recover the known focal.
    {
        std::vector<Rigid3> poses;
        for (int view = 0; view < 8; ++view) {
            poses.push_back(lookAt(view * 2.0 * kPi / 8.0, 0.2, 3.0));
        }
        auto built = buildModel(poses, truthIntrinsics);
        const CvRefineReport report = cvRefineCalibration(built.second, built.first, options, 4);
        std::cout << "[cv broad] iters " << report.iterations << " accepted " << report.accepted
                  << " held " << report.heldOutBefore << " -> " << report.heldOutAfter
                  << " f " << report.focalBefore << " -> " << report.focalAfter << " trace:";
        for (double f : report.focalTrace) {
            std::cout << " " << f;
        }
        std::cout << " heldTrace:";
        for (double h : report.heldTrace) {
            std::cout << " " << h;
        }
        std::cout << "\n";
        require(report.accepted, "broad-view cv-refine accepts a held-out improvement");
        require(std::fabs(report.focalAfter - trueF) / trueF < 0.05,
                "broad view recovers focal within 5% (got " + std::to_string(report.focalAfter) +
                    " vs " + std::to_string(trueF) + ")");
        require(report.heldOutAfter < report.heldOutBefore, "held-out score improves");
    }
    // Idempotence control: when the model already carries the correct calibration, the
    // refinement must not move the focal (gauge/acceptance sanity).
    {
        std::vector<Rigid3> poses;
        for (int view = 0; view < 8; ++view) {
            poses.push_back(lookAt(view * 2.0 * kPi / 8.0, 0.2, 3.0));
        }
        auto built = buildModel(poses, truthIntrinsics);
        for (SfmImage& image : built.second.images) {
            image.camera.intrinsics = truthIntrinsics;
        }
        const CvRefineReport report = cvRefineCalibration(built.second, built.first, options, 4);
        require(std::fabs(report.focalAfter - trueF) / trueF < 1e-6,
                "correct calibration is not perturbed (idempotent), f " +
                    std::to_string(report.focalAfter));
    }
    // Adversarial control: scrambled 2D evidence cannot produce a held-out improvement, so
    // the refinement must fail closed (no accepted step).
    {
        std::vector<Rigid3> poses;
        for (int view = 0; view < 8; ++view) {
            poses.push_back(lookAt(view * 2.0 * kPi / 8.0, 0.2, 3.0));
        }
        auto built = buildModel(poses, truthIntrinsics);
        std::mt19937 rng(77u);
        std::uniform_real_distribution<double> uni(0.0, 1.0);
        for (auto& feature : built.first) {
            for (auto& keypoint : feature.keypoints) {
                keypoint = {uni(rng) * size, uni(rng) * size};
            }
        }
        const CvRefineReport report = cvRefineCalibration(built.second, built.first, options, 4);
        require(!report.accepted,
                "scrambled evidence fails closed (no accepted step), held " +
                    std::to_string(report.heldOutBefore) + " -> " +
                    std::to_string(report.heldOutAfter));
    }
    // Narrow-arc diagnostic (informational): 8 views inside a ~40-degree arc.
    {
        std::vector<Rigid3> poses;
        for (int view = 0; view < 8; ++view) {
            poses.push_back(lookAt(view * 0.10, 0.2, 3.0));
        }
        auto built = buildModel(poses, truthIntrinsics);
        const CvRefineReport report = cvRefineCalibration(built.second, built.first, options, 4);
        std::cout << "[cv narrow-arc] accepted " << report.accepted << " f " << report.focalAfter
                  << " (true " << trueF << ") held " << report.heldOutBefore << " -> "
                  << report.heldOutAfter << "\n";
    }
    // Off-center control: the true camera has a NON-centered principal point and the model
    // starts centered at the wrong focal; the coupled (f, k1, cx, cy) block must recover all
    // of them from RGB-derived residuals alone (poses/structure fixed at truth).
    {
        Intrinsics offCenter = testIntrinsics(size, trueFactor);
        offCenter.cx = size / 2.0 + 15.0;
        offCenter.cy = size / 2.0 - 10.0;
        std::vector<Rigid3> poses;
        for (int view = 0; view < 8; ++view) {
            poses.push_back(lookAt(view * 2.0 * kPi / 8.0, 0.2, 3.0));
        }
        auto built = buildModel(poses, offCenter);
        const CvRefineReport report = cvRefineCalibration(built.second, built.first, options, 4);
        std::cout << "[cv off-center] accepted " << report.accepted << " f "
                  << report.focalAfter << " (true " << offCenter.fx << ") cx "
                  << report.cxAfter << " (true " << offCenter.cx << ") cy " << report.cyAfter
                  << " (true " << offCenter.cy << ")\n";
        require(report.accepted, "off-center cv-refine accepts a held-out improvement");
        require(std::fabs(report.focalAfter - offCenter.fx) / offCenter.fx < 0.05,
                "off-center recovers focal within 5%");
        require(std::fabs(report.cxAfter - offCenter.cx) < 3.0 &&
                    std::fabs(report.cyAfter - offCenter.cy) < 3.0,
                "off-center recovers principal point within 3 px");
    }
}

void testStructureQuarantine()
{
    const std::uint32_t size = 480;
    const SyntheticCapture capture = makeCapture(8, size, 2121u);
    const std::size_t viewCount = capture.cameras.size();
    const std::size_t victim = 3;
    // Features from the TRUE geometry; model cameras registered with sequence numbers, the
    // victim registered LAST (youngest).
    std::vector<ImageFeatures> features(viewCount);
    std::vector<std::unordered_map<int, std::uint32_t>> keypointOfPoint(viewCount);
    SfmModel model;
    for (std::size_t view = 0; view < viewCount; ++view) {
        ImageFeatures feature;
        feature.imageId = view + 1;
        feature.name = "view" + std::to_string(view) + ".png";
        feature.width = size;
        feature.height = size;
        for (std::size_t point = 0; point < capture.points.size(); ++point) {
            const ProjectedPoint projected =
                project(capture.cameras[view], capture.points[point]);
            if (!projected.valid || !inImage(capture.cameras[view], projected.u, projected.v)) {
                continue;
            }
            keypointOfPoint[view][static_cast<int>(point)] =
                static_cast<std::uint32_t>(feature.keypoints.size());
            feature.keypoints.push_back({projected.u, projected.v});
        }
        features[view] = std::move(feature);
        SfmImage image;
        image.id = view + 1;
        image.name = "view" + std::to_string(view) + ".png";
        image.camera = capture.cameras[view];
        image.camera.id = 1;
        image.registered = true;
        image.registrationSequence = view == victim ? 99 : static_cast<int>(view);
        model.images.push_back(image);
    }
    for (std::size_t point = 0; point < capture.points.size(); ++point) {
        SfmPoint track;
        track.position = capture.points[point];
        for (std::size_t view = 0; view < viewCount; ++view) {
            const auto found = keypointOfPoint[view].find(static_cast<int>(point));
            if (found != keypointOfPoint[view].end()) {
                track.observations.push_back({view + 1, found->second});
            }
        }
        if (track.observations.size() >= 3) {
            model.points.push_back(track);
        }
    }
    model.registeredCount = static_cast<std::uint32_t>(viewCount);
    SfmModel cleanModel = model; // healthy copy before any corruption
    // Adversarial: corrupt the victim pose ~6 deg, then CONTAMINATE its landmarks by
    // re-triangulating each victim-observed point from (wrong victim pose, one good view) -
    // the exact failure pattern: a wrong pose initializing the points that later validate it.
    const Rigid3 truth = model.images[victim].camera.worldToCamera;
    const double angle = 6.0 * kPi / 180.0;
    Mat3 rotZ{};
    rotZ.m[0] = std::cos(angle); rotZ.m[1] = -std::sin(angle);
    rotZ.m[3] = std::sin(angle); rotZ.m[4] = std::cos(angle);
    rotZ.m[8] = 1.0;
    Rigid3 wrong;
    wrong.rotation = rotZ * truth.rotation;
    wrong.translation = rotZ * truth.translation;
    model.images[victim].camera.worldToCamera = wrong;
    std::size_t contaminated = 0;
    for (SfmPoint& track : model.points) {
        const TrackObservation* victimObs = nullptr;
        int other = -1;
        for (const TrackObservation& observation : track.observations) {
            if (observation.imageId == victim + 1) {
                victimObs = &observation;
            } else if (other < 0) {
                other = static_cast<int>(observation.imageId) - 1;
            }
        }
        if (victimObs == nullptr || other < 0) {
            continue;
        }
        Vec3 world;
        const SfmImage& wrongImage = model.images[victim];
        const SfmImage& otherImage = model.images[static_cast<std::size_t>(other)];
        const Vec2 victimPixel = {features[victim].keypoints[victimObs->keypointIndex].x,
                                  features[victim].keypoints[victimObs->keypointIndex].y};
        std::size_t otherKp = 0;
        for (const TrackObservation& observation : track.observations) {
            if (observation.imageId == static_cast<std::uint64_t>(other) + 1) {
                otherKp = observation.keypointIndex;
            }
        }
        const Vec2 otherPixel = {features[static_cast<std::size_t>(other)].keypoints[otherKp].x,
                                 features[static_cast<std::size_t>(other)].keypoints[otherKp].y};
        if (triangulatePoint(wrongImage.camera.intrinsics, wrongImage.camera.worldToCamera,
                             otherImage.camera.intrinsics, otherImage.camera.worldToCamera,
                             victimPixel, otherPixel, world)) {
            track.position = world; // contaminated initializer
            ++contaminated;
        }
    }
    require(contaminated > 20, "enough contaminated landmarks, got " + std::to_string(contaminated));
    AlignOptions options;
    options.cvRefineIterations = 4;
    options.structureQuarantine = true;
    const CvRefineReport report = cvRefineCalibration(model, features, options, 4);
    std::cout << "[quarantine adversarial] rebuilt " << report.structureRebuilt << " accepted "
              << report.accepted << " held " << report.heldOutBefore << " -> "
              << report.heldOutAfter << "\n";
    require(report.structureRebuilt > 20, "quarantine rebuilt the contaminated tracks");
    require(report.accepted, "held-out score improves after quarantine");
    require(report.heldOutAfter < report.heldOutBefore, "withheld evidence improved");
    const Mat3 relative =
        transpose(truth.rotation) * model.images[victim].camera.worldToCamera.rotation;
    double cosine = (relative.m[0] + relative.m[4] + relative.m[8] - 1.0) * 0.5;
    cosine = std::min(1.0, std::max(-1.0, cosine));
    const double recoveredDegrees = std::acos(cosine) * 180.0 / kPi;
    require(recoveredDegrees < 1.5,
            "victim pose recovered within 1.5 deg, got " + std::to_string(recoveredDegrees));
    // Healthy case: clean model, quarantine must not harm the withheld score or poses.
    {
        const CvRefineReport healthy = cvRefineCalibration(cleanModel, features, options, 2);
        std::cout << "[quarantine healthy] rebuilt " << healthy.structureRebuilt << " accepted "
                  << healthy.accepted << " held " << healthy.heldOutBefore << " -> "
                  << healthy.heldOutAfter << "\n";
        require(healthy.heldOutAfter <= healthy.heldOutBefore + 1e-9,
                "healthy model is never made worse by the held-out guard");
    }
}

void testJointCalibrationK2()
{
    const std::uint32_t size = 480;
    // Known calibration with a NONZERO k2: recover it from RGB residuals with poses and
    // structure frozen at truth (block-B style), starting from a pinhole prior.
    Intrinsics truth = testIntrinsics(size, 1.2);
    truth.model = CameraModel::radialTangential;
    truth.k1 = -0.05;
    truth.k2 = 0.012;
    std::mt19937 pointRng(818u);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::vector<Vec3> points;
    for (int index = 0; index < 260; ++index) {
        const double theta = unit(pointRng) * 2.0 * kPi;
        const double z = 2.0 * unit(pointRng) - 1.0;
        const double r = std::sqrt(std::max(0.0, 1.0 - z * z));
        points.push_back({r * std::cos(theta), r * std::sin(theta), z});
    }
    const std::size_t viewCount = 8;
    std::vector<ImageFeatures> features(viewCount);
    std::vector<std::unordered_map<int, std::uint32_t>> keypointOfPoint(viewCount);
    SfmModel model;
    for (std::size_t view = 0; view < viewCount; ++view) {
        Camera camera;
        camera.id = 1;
        camera.width = size;
        camera.height = size;
        camera.intrinsics = truth;
        camera.worldToCamera = lookAt(view * 2.0 * kPi / 8.0, 0.2, 3.0);
        ImageFeatures feature;
        feature.imageId = view + 1;
        feature.name = "view" + std::to_string(view) + ".png";
        feature.width = size;
        feature.height = size;
        for (std::size_t point = 0; point < points.size(); ++point) {
            const ProjectedPoint projected = project(camera, points[point]);
            if (!projected.valid || !inImage(camera, projected.u, projected.v)) {
                continue;
            }
            keypointOfPoint[view][static_cast<int>(point)] =
                static_cast<std::uint32_t>(feature.keypoints.size());
            feature.keypoints.push_back({projected.u, projected.v});
        }
        features[view] = std::move(feature);
        SfmImage image;
        image.id = view + 1;
        image.name = feature.name;
        image.camera = camera;
        image.camera.intrinsics = testIntrinsics(size, 1.0); // wrong pinhole prior
        image.registered = true;
        image.registrationSequence = static_cast<int>(view);
        model.images.push_back(image);
    }
    for (std::size_t point = 0; point < points.size(); ++point) {
        SfmPoint track;
        track.position = points[point];
        for (std::size_t view = 0; view < viewCount; ++view) {
            const auto found = keypointOfPoint[view].find(static_cast<int>(point));
            if (found != keypointOfPoint[view].end()) {
                track.observations.push_back({view + 1, found->second});
            }
        }
        if (track.observations.size() >= 3) {
            model.points.push_back(track);
        }
    }
    model.registeredCount = static_cast<std::uint32_t>(viewCount);
    auto joint = model;
    for (auto& image : joint.images) {
        image.camera.intrinsics = truth;
        image.camera.intrinsics.fx = image.camera.intrinsics.fy = 552.0;
        image.camera.intrinsics.k1 = -0.02;
        image.camera.intrinsics.k2 = 0.002;
    }
    for (std::size_t view = 1; view < viewCount; ++view) {
        const Se3Tangent perturbation{{0.008, -0.012, 0.004}, {0.01, -0.02, 0.015}};
        auto& pose = joint.images[view].camera.worldToCamera;
        pose = perturbLeft(pose, perturbation);
    }
    const auto anchor = std::max_element(
        joint.points.begin(), joint.points.end(), [](const SfmPoint& a, const SfmPoint& b) {
            return a.observations.size() < b.observations.size();
        });
    std::vector<BaObservation> jointObservations;
    for (std::size_t index = 0; index < joint.points.size(); ++index) {
        auto& point = joint.points[index];
        if (&point != &*anchor) {
            point.position = point.position + Vec3{0.018, -0.012, 0.01};
        }
        for (const auto& observation : point.observations) {
            const std::size_t view = observation.imageId - 1;
            const auto& pixel = features[view].keypoints[observation.keypointIndex];
            jointObservations.push_back({view, index, {pixel.x, pixel.y}});
        }
    }
    BaOptions jointOptions;
    jointOptions.refineSharedIntrinsics = true;
    jointOptions.refineSharedK2 = true;
    const BaResult jointFit = bundleAdjust(joint.images, joint.points, jointObservations, jointOptions);
    const Intrinsics& fitted = joint.images.front().camera.intrinsics;
    require(jointFit.ok && jointFit.meanReprojectionError < 0.002 &&
                std::abs(fitted.fx - truth.fx) < 0.1 &&
                std::abs(fitted.k1 - truth.k1) < 0.002 &&
                std::abs(fitted.k2 - truth.k2) < 0.002,
            "coupled BA recovers perturbed geometry and calibration, RMS " +
                std::to_string(jointFit.meanReprojectionError));
    AlignOptions options;
    options.cvRefineIterations = 4;
    options.cvRefinePrincipalPoint = false;
    options.jointCalibrationK2 = true;
    const CvRefineReport report = cvRefineCalibration(model, features, options, 4);
    std::cout << "[joint-k2] accepted " << report.accepted << " f " << report.focalAfter
              << " (true " << truth.fx << ") k1 " << report.k1After << " (true " << truth.k1
              << ") held " << report.heldOutBefore << " -> " << report.heldOutAfter << "\n";
    require(report.accepted, "joint-k2 refines on held-out improvement");
    require(std::fabs(report.focalAfter - truth.fx) / truth.fx < 0.05, "joint-k2 recovers f");
    // k2 is reported via k1After? no - check the model directly:
    const double k2After = model.images.front().camera.intrinsics.k2;
    require(std::fabs(k2After - truth.k2) < 0.01,
            "joint-k2 recovers k2 within 0.01, got " + std::to_string(k2After));
    // Weakly constrained rejection: same setup but all views in a tiny arc - no held-out
    // improvement may be claimed without recovery.
    {
        SfmModel narrow = model;
        for (std::size_t view = 0; view < viewCount; ++view) {
            narrow.images[view].camera.worldToCamera = lookAt(view * 0.05, 0.2, 3.0);
        }
        // rebuild features for the narrow geometry with the true calibration
        for (std::size_t view = 0; view < viewCount; ++view) {
            features[view].keypoints.clear();
            keypointOfPoint[view].clear();
            const Camera& camera = narrow.images[view].camera;
            for (std::size_t point = 0; point < points.size(); ++point) {
                const ProjectedPoint projected = project(camera, points[point]);
                if (!projected.valid || !inImage(camera, projected.u, projected.v)) {
                    continue;
                }
                keypointOfPoint[view][static_cast<int>(point)] =
                    static_cast<std::uint32_t>(features[view].keypoints.size());
                features[view].keypoints.push_back({projected.u, projected.v});
            }
        }
        // NOTE: camera intrinsics in `narrow` carry the wrong prior; features use true K.
        for (SfmPoint& track : narrow.points) {
            track.observations.clear();
        }
        for (std::size_t point = 0; point < points.size(); ++point) {
            for (std::size_t view = 0; view < viewCount; ++view) {
                const auto found = keypointOfPoint[view].find(static_cast<int>(point));
                if (found != keypointOfPoint[view].end()) {
                    narrow.points[point].observations.push_back({view + 1, found->second});
                }
            }
        }
        const CvRefineReport weak = cvRefineCalibration(narrow, features, options, 2);
        const double k2Weak = narrow.images.front().camera.intrinsics.k2;
        std::cout << "[joint-k2 narrow] accepted " << weak.accepted << " k2 " << k2Weak
                  << " (true " << truth.k2 << ")\n";
        const bool spurious = weak.accepted && std::fabs(k2Weak - truth.k2) < 0.01 &&
                              std::fabs(weak.focalAfter - truth.fx) / truth.fx < 0.05;
        require(!spurious, "weakly constrained arc does not claim full calibration recovery");
    }
}

void testPPGuard()
{
    // Mirrors the offline synthetic controls in tools/dense_calib_ablation.cpp
    // (makeScene: 1600x1200, f=1000, k1=0.05, k2=-0.02, 600 cloud points, ring cameras,
    // 0.3 px observation noise, seed 777) so the product guard is exercised on the same
    // known-truth surface as the audited offline arm.
    auto buildScene = [&](int camCount, double arcDeg, double offX, double offY,
                          std::vector<SfmImage>& images, std::vector<SfmPoint>& tracks,
                          std::vector<BaObservation>& observations) {
        constexpr double kF = 1000.0, kK1 = 0.05, kK2 = -0.02;
        constexpr std::uint32_t kW = 1600, kH = 1200;
        std::mt19937 rng(777u);
        std::uniform_real_distribution<double> unit(-1.0, 1.0);
        std::normal_distribution<double> noise(0.0, 0.3);
        const double arc = arcDeg * kPi / 180.0;
        images.clear();
        for (int c = 0; c < camCount; ++c) {
            const double angle = -arc / 2.0 + arc * (camCount == 1 ? 0.5 : c / (camCount - 1.0));
            const Vec3 center{4.0 * std::sin(angle), 0.5, 4.0 * std::cos(angle)};
            const Vec3 target{0.0, 0.0, 0.0};
            const Vec3 zAxis = normalized(target - center);
            const Vec3 up{0.0, 1.0, 0.0};
            const Vec3 xAxis = normalized(cross(up, zAxis));
            const Vec3 yAxis = cross(zAxis, xAxis);
            Mat3 rot;
            rot.at(0, 0) = xAxis.x; rot.at(0, 1) = xAxis.y; rot.at(0, 2) = xAxis.z;
            rot.at(1, 0) = yAxis.x; rot.at(1, 1) = yAxis.y; rot.at(1, 2) = yAxis.z;
            rot.at(2, 0) = zAxis.x; rot.at(2, 1) = zAxis.y; rot.at(2, 2) = zAxis.z;
            SfmImage image;
            image.id = static_cast<std::uint64_t>(c + 1);
            image.name = "synthetic-" + std::to_string(c + 1) + ".png";
            image.registered = true;
            image.camera.id = 1;
            image.camera.width = kW;
            image.camera.height = kH;
            image.camera.intrinsics.model = CameraModel::radialTangential;
            image.camera.intrinsics.fx = kF;
            image.camera.intrinsics.fy = kF;
            image.camera.intrinsics.cx = kW / 2.0; // incumbent: CENTERED principal point
            image.camera.intrinsics.cy = kH / 2.0;
            image.camera.intrinsics.k1 = kK1;
            image.camera.intrinsics.k2 = kK2;
            image.camera.worldToCamera = {rot, -(rot * center)};
            images.push_back(image);
        }
        Intrinsics truthK = images.front().camera.intrinsics;
        truthK.cx = kW / 2.0 + offX;
        truthK.cy = kH / 2.0 + offY;
        std::vector<Vec3> cloud;
        for (int i = 0; i < 600; ++i) {
            cloud.push_back({unit(rng) * 0.8, unit(rng) * 0.8, unit(rng) * 0.8});
        }
        tracks.clear();
        observations.clear();
        for (std::size_t pi = 0; pi < cloud.size(); ++pi) {
            SfmPoint point;
            point.position = cloud[pi];
            std::size_t obsCount = 0;
            const std::size_t firstObs = observations.size();
            for (std::size_t ci = 0; ci < images.size(); ++ci) {
                Camera cam = images[ci].camera;
                cam.intrinsics = truthK;
                const ProjectedPoint q = project(cam, cloud[pi]);
                if (!q.valid || q.u < 0 || q.u >= kW || q.v < 0 || q.v >= kH || q.depth <= 0.1) {
                    continue;
                }
                observations.push_back({ci, pi, {q.u + noise(rng), q.v + noise(rng)}});
                ++obsCount;
            }
            if (obsCount >= 3) {
                tracks.push_back(point);
            } else {
                observations.resize(firstObs);
            }
        }
        std::unordered_map<std::size_t, std::size_t> remap;
        std::vector<SfmPoint> compact;
        for (std::size_t i = 0; i < tracks.size(); ++i) {
            remap[i] = compact.size();
            compact.push_back(tracks[i]);
        }
        for (BaObservation& o : observations) {
            o.pointIndex = remap[o.pointIndex];
        }
        tracks = std::move(compact);
    };
    // Observable off-center principal point: the withheld-observation guard must accept.
    {
        std::vector<SfmImage> images;
        std::vector<SfmPoint> tracks;
        std::vector<BaObservation> observations;
        buildScene(8, 360.0, 15.0, 8.0, images, tracks, observations);
        const GuardReport report = guardPrincipalPoint(images, tracks, observations, true);
        require(report.orderInvariant, "pp-guard fold-order invariance");
        require(report.foldEligible[0] && report.foldEligible[1], "pp-guard folds eligible");
        require(report.accept, "pp-guard accepts an observable off-center principal point");
        const GuardReport again = guardPrincipalPoint(images, tracks, observations, true);
        require(again.accept == report.accept && again.ppMean[0] == report.ppMean[0] &&
                    again.ppMean[1] == report.ppMean[1] &&
                    again.centeredMean[0] == report.centeredMean[0] &&
                    again.centeredMean[1] == report.centeredMean[1],
                "pp-guard deterministic across calls");
    }
    // Neutral principal point: no held-out gain, must reject (fail closed to incumbent).
    {
        std::vector<SfmImage> images;
        std::vector<SfmPoint> tracks;
        std::vector<BaObservation> observations;
        buildScene(8, 360.0, 0.0, 0.0, images, tracks, observations);
        const GuardReport report = guardPrincipalPoint(images, tracks, observations, true);
        require(!report.accept, "pp-guard rejects a neutral principal point");
        require(report.orderInvariant, "pp-guard neutral fold-order invariance");
    }
    // Empty evidence: never eligible, never accepts.
    {
        std::vector<SfmImage> images;
        std::vector<SfmPoint> tracks;
        std::vector<BaObservation> observations;
        buildScene(8, 360.0, 15.0, 8.0, images, tracks, observations);
        const GuardReport report = guardPrincipalPoint(images, tracks, {}, true);
        require(!report.accept && !report.foldEligible[0] && !report.foldEligible[1],
                "pp-guard never accepts on empty evidence");
    }
    // Degenerate two-view narrow-arc scene: the principal point is not observable.
    {
        std::vector<SfmImage> images;
        std::vector<SfmPoint> tracks;
        std::vector<BaObservation> observations;
        buildScene(2, 30.0, 15.0, 8.0, images, tracks, observations);
        const GuardReport report = guardPrincipalPoint(images, tracks, observations, true);
        require(!report.accept, "pp-guard rejects a degenerate two-view scene");
    }
}

void testCandidateRanking()
{
    // Point-count-only (legacy default) picks the candidate with MORE points even when its
    // fixed-set residual is worse; the common-score rule must pick the lower-residual one.
    CandidateRankKey bad;
    bad.imagesRegistered = 30;
    bad.points = 3100; // more points...
    bad.commonCappedMeanPx = 2.50; // ...but worse common fixed-set residual
    bad.commonPenalized = 900;
    bad.focalFactor = 1.2;
    bad.focalPriorFactor = 1.2;
    CandidateRankKey good;
    good.imagesRegistered = 30;
    good.points = 3071; // fewer points
    good.commonCappedMeanPx = 1.90; // better common fixed-set residual
    good.commonPenalized = 700;
    good.focalFactor = 0.9;
    good.focalPriorFactor = 1.2;
    require(candidateRankBetter(bad, good, false),
            "legacy rule: more points wins at equal coverage");
    require(candidateRankBetter(good, bad, true),
            "rank-common rule: lower common capped mean wins despite fewer points");
    // Coverage still dominates under the new rule.
    CandidateRankKey fewer = good;
    fewer.imagesRegistered = 25;
    require(!candidateRankBetter(fewer, good, true), "coverage dominates common score");
    // Penalty tie-break: equal residual, fewer penalized wins.
    CandidateRankKey pen = good;
    pen.commonPenalized = 800;
    require(candidateRankBetter(good, pen, true), "fewer penalized wins at equal residual");
    // Deterministic: identical keys are not better (stable tie-break by prior distance).
    require(!candidateRankBetter(good, good, true), "identical keys: not better");
    // Camera-qualified selection: a model that passes the whole-camera held-out check wins
    // over an in-sample-better model that fails it, and coverage still dominates.
    CandidateRankKey qualified = good;
    qualified.qualificationComputed = true;
    qualified.qualificationPass = true;
    qualified.qualificationAbstain = false;
    qualified.qualificationFailingFolds = 0;
    qualified.qualificationWorstRotationDeg = 0.3;
    qualified.qualificationWorstCenterRel = 0.002;
    qualified.qualificationProjectionP90Px = 0.8;
    CandidateRankKey unqualified = bad;
    unqualified.qualificationComputed = true;
    unqualified.qualificationPass = false;
    unqualified.qualificationAbstain = false;
    unqualified.qualificationFailingFolds = 1;
    unqualified.qualificationWorstRotationDeg = 45.9;
    unqualified.qualificationWorstCenterRel = 0.35;
    unqualified.qualificationProjectionP90Px = 1.0;
    require(candidateRankBetter(qualified, unqualified, false, true),
            "camera-qualified selection: a passing whole-camera check wins");
    require(!candidateRankBetter(unqualified, qualified, false, true),
            "camera-qualified selection: a failing check cannot displace a pass");
    CandidateRankKey qualifiedFewer = qualified;
    qualifiedFewer.imagesRegistered = 25;
    require(!candidateRankBetter(qualifiedFewer, unqualified, false, true),
            "camera-qualified selection: coverage still dominates");
    // Focal-bootstrap reprojection ranking: at equal coverage the lower mean fitted
    // reprojection wins before held-out/common/point-count tie-breaks, and only when the
    // opt-in rule is enabled.
    CandidateRankKey lowResidual;
    lowResidual.imagesRegistered = 36;
    lowResidual.meanReprojection = 0.204;
    lowResidual.heldOutTrackPx = 0.90; // worse held-out than the alternative
    lowResidual.commonCappedMeanPx = 2.10;
    lowResidual.points = 3000;
    lowResidual.focalFactor = 1.1;
    lowResidual.focalPriorFactor = 1.2;
    CandidateRankKey wrongBranch;
    wrongBranch.imagesRegistered = 36;
    wrongBranch.meanReprojection = 0.231;
    wrongBranch.heldOutTrackPx = 0.40; // opportunistic better held-out
    wrongBranch.commonCappedMeanPx = 1.80;
    wrongBranch.points = 3400;
    wrongBranch.focalFactor = 1.4;
    wrongBranch.focalPriorFactor = 1.2;
    require(candidateRankBetter(lowResidual, wrongBranch, true, false, true),
            "rank-reproj: lower fitted mean residual wins despite held-out/common/points");
    require(!candidateRankBetter(wrongBranch, lowResidual, true, false, true),
            "rank-reproj: higher fitted mean residual cannot displace lower residual");
    require(!candidateRankBetter(lowResidual, wrongBranch, true, false, false),
            "rank-reproj off: held-out/common ranking is unchanged");
    CandidateRankKey equalResidual = wrongBranch;
    equalResidual.meanReprojection = lowResidual.meanReprojection;
    require(candidateRankBetter(equalResidual, lowResidual, true, false, true),
            "rank-reproj: equal mean residual falls through to held-out ranking");
    CandidateRankKey fewerViews = lowResidual;
    fewerViews.imagesRegistered = 30;
    require(!candidateRankBetter(fewerViews, lowResidual, true, false, true),
            "rank-reproj: coverage still dominates");
    CandidateRankKey failedRetry = lowResidual;
    failedRetry.meanReprojection = 0.10;
    failedRetry.failed = true;
    require(!candidateRankBetter(failedRetry, wrongBranch, true, false, true),
            "rank-reproj: a failed candidate never beats a publishable one");
}

void testAutoPolicyAdoption()
{
    // The CPU auto-policy retry may replace the shipped-default result only with a
    // publishable (failure-free) result that improves on the default. A failed
    // retry must never displace the default by registered count: the default's
    // model and failure diagnostics are preserved exactly.
    require(autoPolicyShouldAdopt(2, true, 24, false),
            "publishable recovery replaces a failed default");
    require(autoPolicyShouldAdopt(11, true, 13, false),
            "publishable partial (at/above the driver minimum) replaces a failed default");
    require(!autoPolicyShouldAdopt(2, true, 3, true),
            "failed retry with more views never replaces a failed default");
    require(!autoPolicyShouldAdopt(2, true, 2, true),
            "failed retry at equal count never replaces a failed default");
    require(!autoPolicyShouldAdopt(13, false, 11, true),
            "failed retry never replaces a valid partial default");
    require(!autoPolicyShouldAdopt(13, false, 13, false),
            "publishable retry at equal coverage does not displace a valid default");
    require(!autoPolicyShouldAdopt(13, false, 12, false),
            "publishable retry with fewer views does not displace a valid default");
    require(autoPolicyShouldAdopt(13, false, 24, false),
            "publishable retry with strictly more views replaces a valid partial default");
    require(!autoPolicyShouldAdopt(0, true, 0, false),
            "empty publishable-shaped retry is not adopted");
    require(!autoPolicyShouldAdopt(0, true, 1, false),
            "single-view retry is not adopted");
}

int main()
{
#ifdef _MSC_VER
    // Route CRT/MSVC assertions (e.g. vector subscript out of range) to stderr instead of
    // an interactive popup, so automated runs record the failing check in the test log.
    _CrtSetReportMode(_CRT_ASSERT, _CRTDBG_MODE_FILE);
    _CrtSetReportFile(_CRT_ASSERT, _CRTDBG_FILE_STDERR);
    _CrtSetReportMode(_CRT_ERROR, _CRTDBG_MODE_FILE);
    _CrtSetReportFile(_CRT_ERROR, _CRTDBG_FILE_STDERR);
#endif
    try {
        // Optional name filter (ARCMESH_SFM_TEST_FILTER) so a Debug build can run a
        // focused selection within the foreground time cap; empty runs everything.
        // A single token keeps the legacy substring match. A comma-separated
        // value is an exact-name shard list (CTest registers disjoint shards
        // whose union is every name below; exact tokens avoid one name being
        // a substring of another, e.g. twoView vs twoViewNoisyOutliers).
        const char* filterEnv = std::getenv("ARCMESH_SFM_TEST_FILTER");
        const std::string filter = filterEnv != nullptr ? filterEnv : "";
        const bool shardList = filter.find(',') != std::string::npos;
        int selectedCount = 0;
        auto run = [&](const char* name, void (*fn)()) {
            bool selected = filter.empty();
            if (!selected && shardList) {
                std::size_t start = 0;
                while (!selected && start <= filter.size()) {
                    const std::size_t comma = filter.find(',', start);
                    const std::string token = filter.substr(
                        start, comma == std::string::npos ? std::string::npos : comma - start);
                    selected = token == name;
                    if (comma == std::string::npos) break;
                    start = comma + 1;
                }
            } else if (!selected) {
                selected = std::string(name).find(filter) != std::string::npos;
            }
            if (selected) {
                ++selectedCount;
                fn();
            }
        };
        run("linalg", testLinalg);
        run("choleskyFactorReuse", testCholeskyFactorReuse);
        run("bundleFrozenBlocks", testBundleFrozenBlocks);
        run("twoView", testTwoView);
        run("fivePoint", testFivePointSolver);
        run("loPnp", testLoPnpResection);
        run("twoViewNoisyOutliers", testTwoViewNoisyOutliers);
        run("refineDegeneratePose", testRefineDegeneratePose);
        run("pnpAndBundle", testPnPAndBundle);
        run("matchingCpu", testMatchingCpu);
        run("matchingRatioSemantics", testMatchingRatioSemantics);
        run("matchingBothSweep", testMatchingBothSweep);
        run("endToEndSynthetic", testEndToEndSynthetic);
        run("similarity3", testSimilarity3);
        run("pnPRobustOpencv", testPnPRobustOpencv);
        run("sharedIntrinsicsRecovery", testSharedIntrinsicsRecovery);
        run("commonValidationAdversarial", testCommonValidationAdversarial);
        run("graphGrowthAdversarial", testGraphGrowthAdversarial);
        run("cameraPolish", testCameraPolish);
        run("cvRefine", testCvRefine);
        run("structureQuarantine", testStructureQuarantine);
        run("jointCalibrationK2", testJointCalibrationK2);
        run("ppGuard", testPPGuard);
        run("candidateRanking", testCandidateRanking);
        run("autoPolicyAdoption", testAutoPolicyAdoption);
        // Empty-selection guard (audit SFM-EMPTY): a non-empty filter that
        // selects nothing (or, for a comma shard list, fewer subtests than
        // tokens) must fail, never pass vacuously. Empty filter = run all.
        if (!filter.empty()) {
            int expectedCount = -1;
            if (shardList) {
                expectedCount = 0;
                std::size_t start = 0;
                while (start <= filter.size()) {
                    const std::size_t comma = filter.find(',', start);
                    const std::string token = filter.substr(
                        start, comma == std::string::npos ? std::string::npos : comma - start);
                    if (!token.empty()) ++expectedCount;
                    if (comma == std::string::npos) break;
                    start = comma + 1;
                }
            }
            if (selectedCount == 0 || (expectedCount >= 0 && selectedCount != expectedCount)) {
                std::cerr << "FAIL: sfm filter '" << filter << "' selected " << selectedCount
                          << " subtest(s)"
                          << (expectedCount >= 0 ? " (expected " + std::to_string(expectedCount) + ")" : "")
                          << "; refusing a vacuous/partial pass\n";
                return 1;
            }
            std::cout << "sfm filter selected " << selectedCount << " subtest(s)\n";
        }
        std::cout << "All sfm tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "sfm test failed: " << error.what() << '\n';
        return 1;
    }
}
