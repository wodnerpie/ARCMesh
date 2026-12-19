#include "sfm/solve.h"

#include "geometry/se3.h"
#include "sfm/linalg.h"
#include "sfm/two_view.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace arcmesh::sfm {
namespace {

constexpr double kPi = 3.14159265358979323846;

// Moves preallocated storage into a loop-local container and returns it at scope exit.
// The container keeps its original declaration and lifetime, so the solver's arithmetic
// and decision code is unchanged; only the allocator traffic is removed. Early exits are
// safe because the destructor swaps the storage back.
template <typename Workspace>
class SwapWorkspace {
public:
    SwapWorkspace(Workspace& local, Workspace& workspace)
        : local_(local), workspace_(workspace)
    {
        std::swap(local_, workspace_);
    }
    ~SwapWorkspace() { std::swap(local_, workspace_); }
    SwapWorkspace(const SwapWorkspace&) = delete;
    SwapWorkspace& operator=(const SwapWorkspace&) = delete;

private:
    Workspace& local_;
    Workspace& workspace_;
};

[[nodiscard]] Mat3 nearestRotation(Mat3 rotation)
{
    // Newton iteration for the orthogonal polar factor; converges for well-conditioned
    // inputs, which a DLT seed always is.
    for (int iteration = 0; iteration < 20; ++iteration) {
        // R <- 0.5 * (R + R^-T), with the 3x3 inverse written out.
        Mat3 inverseTranspose{};
        const double determinantValue = determinant(rotation);
        if (std::fabs(determinantValue) < 1e-12) {
            return rotation;
        }
        // Explicit 3x3 inverse.
        Mat3 adjugate{};
        adjugate.at(0, 0) = rotation.at(1, 1) * rotation.at(2, 2) - rotation.at(1, 2) * rotation.at(2, 1);
        adjugate.at(0, 1) = rotation.at(0, 2) * rotation.at(2, 1) - rotation.at(0, 1) * rotation.at(2, 2);
        adjugate.at(0, 2) = rotation.at(0, 1) * rotation.at(1, 2) - rotation.at(0, 2) * rotation.at(1, 1);
        adjugate.at(1, 0) = rotation.at(1, 2) * rotation.at(2, 0) - rotation.at(1, 0) * rotation.at(2, 2);
        adjugate.at(1, 1) = rotation.at(0, 0) * rotation.at(2, 2) - rotation.at(0, 2) * rotation.at(2, 0);
        adjugate.at(1, 2) = rotation.at(0, 2) * rotation.at(1, 0) - rotation.at(0, 0) * rotation.at(1, 2);
        adjugate.at(2, 0) = rotation.at(1, 0) * rotation.at(2, 1) - rotation.at(1, 1) * rotation.at(2, 0);
        adjugate.at(2, 1) = rotation.at(0, 1) * rotation.at(2, 0) - rotation.at(0, 0) * rotation.at(2, 1);
        adjugate.at(2, 2) = rotation.at(0, 0) * rotation.at(1, 1) - rotation.at(0, 1) * rotation.at(1, 0);
        for (std::size_t row = 0; row < 3; ++row) {
            for (std::size_t column = 0; column < 3; ++column) {
                inverseTranspose.at(row, column) = adjugate.at(column, row) / determinantValue;
            }
        }
        Mat3 next;
        for (std::size_t index = 0; index < 9; ++index) {
            next.m[index] = 0.5 * (rotation.m[index] + inverseTranspose.m[index]);
        }
        double change = 0.0;
        for (std::size_t index = 0; index < 9; ++index) {
            change += std::fabs(next.m[index] - rotation.m[index]);
        }
        rotation = next;
        if (change < 1e-14) {
            break;
        }
    }
    if (determinant(rotation) < 0.0) {
        for (std::size_t row = 0; row < 3; ++row) {
            rotation.at(row, 0) = -rotation.at(row, 0);
        }
    }
    return rotation;
}

// DLT seed for [R|t] from at least six 3D-2D correspondences.
[[nodiscard]] bool dltPose(const Intrinsics& intrinsics, const std::vector<Vec3>& points,
                          const std::vector<Vec2>& observations, Rigid3& pose,
                          bool normalizeThreeDimensionalPoints = false)
{
    if (points.size() < 6 || points.size() != observations.size()) {
        return false;
    }
    (void)intrinsics; // The DLT solves for the full projection matrix K [R|t].
    // The 12-unknown DLT is solved in NORMALIZED coordinates. Without this, a single
    // far outlier point (a badly triangulated track can sit orders of magnitude outside
    // the scene) dominates the normal equations and every minimal sample that contains
    // it produces a garbage pose; the native resection then reports a handful of inliers
    // on a correspondence set that is mostly correct. The 2D side is already in camera
    // normalized coordinates; normalize the 3D side to unit RMS around its centroid and
    // undo the similarity after extraction.
    Vec3 centroid{0.0, 0.0, 0.0};
    for (const Vec3& point : points) {
        centroid = centroid + point;
    }
    centroid = centroid * (1.0 / static_cast<double>(points.size()));
    double meanSquared = 0.0;
    for (const Vec3& point : points) {
        const Vec3 delta = point - centroid;
        meanSquared += dot(delta, delta);
    }
    double spatialScale = std::sqrt(meanSquared / static_cast<double>(points.size()));
    if (!(spatialScale > 1e-12) || !std::isfinite(spatialScale)) {
        spatialScale = 1.0;
    }
    if (!normalizeThreeDimensionalPoints) {
        spatialScale = 1.0;
        centroid = {0.0, 0.0, 0.0};
    }
    std::vector<std::vector<double>> normal(12, std::vector<double>(12, 0.0));
    for (std::size_t index = 0; index < points.size(); ++index) {
        // The unknowns are the 12 entries of P = K [R|t] written row-major as
        // [p11 p12 p13 p14 ... p33 p34]; each correspondence gives two rows
        //   u (P3 X) - (P1 X) = 0,   v (P3 X) - (P2 X) = 0.
        const double x = observations[index].x;
        const double y = observations[index].y;
        const double X = (points[index].x - centroid.x) / spatialScale;
        const double Y = (points[index].y - centroid.y) / spatialScale;
        const double Z = (points[index].z - centroid.z) / spatialScale;
        const double coords[4] = {X, Y, Z, 1.0};
        for (std::size_t row = 0; row < 2; ++row) {
            const double pixel = row == 0 ? x : y;
            const std::size_t base = row == 0 ? 0 : 4;
            double coefficients[12] = {0.0};
            for (std::size_t column = 0; column < 4; ++column) {
                coefficients[base + column] = coords[column];
                coefficients[8 + column] -= pixel * coords[column];
            }
            for (std::size_t a = 0; a < 12; ++a) {
                for (std::size_t b = 0; b < 12; ++b) {
                    normal[a][b] += coefficients[a] * coefficients[b];
                }
            }
        }
    }
    std::vector<double> direction;
    if (!smallestEigenvector(normal, direction)) {
        return false;
    }
    Mat3 rotation;
    Vec3 translation;
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            rotation.at(row, column) = direction[row * 4 + column];
        }
        translation.x = direction[3];
        translation.y = direction[7];
        translation.z = direction[11];
    }
    const double scale = std::sqrt(rotation.at(0, 0) * rotation.at(0, 0) +
                                   rotation.at(0, 1) * rotation.at(0, 1) +
                                   rotation.at(0, 2) * rotation.at(0, 2));
    if (!(scale > 1e-12)) {
        return false;
    }
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            rotation.at(row, column) /= scale;
        }
    }
    for (std::size_t index = 0; index < 3; ++index) {
        (&translation.x)[index] /= scale;
    }
    rotation = nearestRotation(rotation);
    if (!isApproxRotation(rotation, 1e-6)) {
        return false;
    }
    if (normalizeThreeDimensionalPoints) {
        // X = spatialScale * X' + centroid, and the extracted pose maps X' to camera
        // coordinates; the world mapping is t = spatialScale * t' - R * centroid.
        translation = spatialScale * translation - rotation * centroid;
    }
    pose = {rotation, translation};
    return isFinite(pose);
}

// LM refinement of one pose against fixed 3D points, Huber loss in pixels.
[[nodiscard]] double refinePose(const Intrinsics& intrinsics, const std::vector<Vec3>& points,
                               const std::vector<Vec2>& observations, Rigid3& pose,
                               const std::vector<char>& inliers, int maxIterations,
                               double huberDelta)
{    double damping = 1e-6;
    auto cost = [&](const Rigid3& current) {
        Camera camera;
        camera.intrinsics = intrinsics;
        camera.worldToCamera = current;
        double total = 0.0;
        for (std::size_t index = 0; index < points.size(); ++index) {
            if (inliers[index] == 0) {
                continue;
            }
            const ProjectedPoint projected = project(camera, points[index]);
            if (!projected.valid) {
                continue;
            }
            const double dx = projected.u - observations[index].x;
            const double dy = projected.v - observations[index].y;
            const double distance = std::sqrt(dx * dx + dy * dy);
            total += distance <= huberDelta ? 0.5 * (dx * dx + dy * dy)
                                            : huberDelta * (distance - 0.5 * huberDelta);
        }
        return total;
    };
    double currentCost = cost(pose);
    for (int iteration = 0; iteration < maxIterations; ++iteration) {
        // Normal equations over the 6 left-update parameters.
        std::vector<std::vector<double>> hessian(6, std::vector<double>(6, 0.0));
        std::vector<double> gradient(6, 0.0);
        Camera camera;
        camera.intrinsics = intrinsics;
        camera.worldToCamera = pose;
        for (std::size_t index = 0; index < points.size(); ++index) {
            if (inliers[index] == 0) {
                continue;
            }
            const Vec3 pointInCamera = pose.apply(points[index]);
            if (!(pointInCamera.z > minimumCameraDepth) || !std::isfinite(pointInCamera.x) ||
                !std::isfinite(pointInCamera.y) || !std::isfinite(pointInCamera.z)) {
                continue; // behind the camera: skip, do not differentiate
            }
            const ProjectedPoint projected = project(camera, points[index]);
            if (!projected.valid) {
                continue;
            }
            const double dx = projected.u - observations[index].x;
            const double dy = projected.v - observations[index].y;
            const double distance = std::sqrt(dx * dx + dy * dy);
            const double weight = distance <= huberDelta ? 1.0 : huberDelta / std::max(distance, 1e-12);
            const Jacobian2x6 jacobian = projectionJacobianPoseLeft(camera, points[index]);
            const double residual[2] = {dx, dy};
            for (std::size_t row = 0; row < 2; ++row) {
                for (std::size_t a = 0; a < 6; ++a) {
                    gradient[a] += weight * jacobian.m[row][a] * residual[row];
                    for (std::size_t b = 0; b < 6; ++b) {
                        hessian[a][b] += weight * jacobian.m[row][a] * jacobian.m[row][b];
                    }
                }
            }
        }
        for (std::size_t a = 0; a < 6; ++a) {
            hessian[a][a] *= 1.0 + damping;
            hessian[a][a] += 1e-12;
        }
        std::vector<double> step;
        if (!choleskySolve(hessian, gradient, step)) {
            damping *= 10.0;
            continue;
        }
        Se3Tangent delta;
        for (std::size_t axis = 0; axis < 3; ++axis) {
            (&delta.omega.x)[axis] = -step[axis];
            (&delta.upsilon.x)[axis] = -step[3 + axis];
        }
        const Rigid3 candidate = perturbLeft(pose, delta);
        const double candidateCost = cost(candidate);
        if (candidateCost < currentCost) {
            pose = candidate;
            currentCost = candidateCost;
            damping = std::max(damping * 0.3, 1e-12);
        } else {
            damping *= 10.0;
            if (damping > 1e12) {
                break;
            }
        }
    }
    return currentCost;
}

// Minimal-sample pose refinement that does NOT discard points behind the camera. A
// 6-point DLT hypothesis can land on the wrong side of its own sample (the homogeneous
// projection matrix is not a camera until the rotation is extracted); the regular
// refinement then sees zero valid residuals and cannot move. This variant keeps the
// signed-depth projection throughout the LM path, so the pose can cross to the correct
// side. It is used ONLY on the minimal sample of an opt-in LO-RANSAC hypothesis.
[[nodiscard]] bool refinePoseSignedDepth(const Intrinsics& intrinsics,
                                         const std::vector<Vec3>& points,
                                         const std::vector<Vec2>& observations, Rigid3& pose,
                                         int maxIterations)
{
    auto residuals = [&](const Rigid3& current, std::vector<double>& out) {
        out.resize(points.size() * 2);
        double cost = 0.0;
        for (std::size_t index = 0; index < points.size(); ++index) {
            const Vec3 cameraPoint = current.apply(points[index]);
            if (!std::isfinite(cameraPoint.x) || !std::isfinite(cameraPoint.y) ||
                !std::isfinite(cameraPoint.z) || std::fabs(cameraPoint.z) < 1e-9) {
                return std::numeric_limits<double>::infinity();
            }
            const Vec2 normalized{cameraPoint.x / cameraPoint.z,
                                  cameraPoint.y / cameraPoint.z};
            const Vec2 distorted =
                intrinsics.model == CameraModel::radialTangential
                    ? distortNormalized(intrinsics, normalized)
                    : normalized;
            const double u = intrinsics.fx * distorted.x + intrinsics.cx;
            const double v = intrinsics.fy * distorted.y + intrinsics.cy;
            const double dx = u - observations[index].x;
            const double dy = v - observations[index].y;
            out[2 * index] = dx;
            out[2 * index + 1] = dy;
            cost += dx * dx + dy * dy;
        }
        return std::isfinite(cost) ? cost : std::numeric_limits<double>::infinity();
    };
    std::vector<double> baseResiduals;
    double cost = residuals(pose, baseResiduals);
    if (!std::isfinite(cost)) {
        return false;
    }
    std::vector<std::vector<double>> jacobian(6, std::vector<double>(baseResiduals.size()));
    std::vector<std::vector<double>> hessian(6, std::vector<double>(6, 0.0));
    std::vector<double> gradient(6, 0.0);
    std::vector<double> plusResiduals;
    std::vector<double> minusResiduals;
    double damping = 1e-4;
    for (int iteration = 0; iteration < maxIterations; ++iteration) {
        const double epsilon = 1e-6;
        for (int parameter = 0; parameter < 6; ++parameter) {
            Se3Tangent plus{};
            Se3Tangent minus{};
            if (parameter < 3) {
                (&plus.omega.x)[parameter] = epsilon;
                (&minus.omega.x)[parameter] = -epsilon;
            } else {
                (&plus.upsilon.x)[parameter - 3] = epsilon;
                (&minus.upsilon.x)[parameter - 3] = -epsilon;
            }
            const double plusCost = residuals(perturbLeft(pose, plus), plusResiduals);
            const double minusCost = residuals(perturbLeft(pose, minus), minusResiduals);
            if (!std::isfinite(plusCost) || !std::isfinite(minusCost)) {
                return false;
            }
            for (std::size_t row = 0; row < baseResiduals.size(); ++row) {
                jacobian[parameter][row] =
                    (plusResiduals[row] - minusResiduals[row]) / (2.0 * epsilon);
            }
        }
        std::fill(gradient.begin(), gradient.end(), 0.0);
        for (auto& row : hessian) {
            std::fill(row.begin(), row.end(), 0.0);
        }
        for (int a = 0; a < 6; ++a) {
            for (std::size_t row = 0; row < baseResiduals.size(); ++row) {
                gradient[a] += jacobian[a][row] * baseResiduals[row];
            }
            for (int b = 0; b < 6; ++b) {
                double sum = 0.0;
                for (std::size_t row = 0; row < baseResiduals.size(); ++row) {
                    sum += jacobian[a][row] * jacobian[b][row];
                }
                hessian[a][b] = sum;
            }
        }
        for (int diagonal = 0; diagonal < 6; ++diagonal) {
            hessian[diagonal][diagonal] *= 1.0 + damping;
            hessian[diagonal][diagonal] += 1e-12;
        }
        std::vector<double> step;
        if (!choleskySolve(hessian, gradient, step)) {
            damping *= 10.0;
            if (damping > 1e10) {
                return false;
            }
            continue;
        }
        Se3Tangent delta{};
        for (std::size_t axis = 0; axis < 3; ++axis) {
            (&delta.omega.x)[axis] = -step[axis];
            (&delta.upsilon.x)[axis] = -step[3 + axis];
        }
        const Rigid3 candidate = perturbLeft(pose, delta);
        std::vector<double> candidateResiduals;
        const double candidateCost = residuals(candidate, candidateResiduals);
        if (std::isfinite(candidateCost) && candidateCost < cost) {
            pose = candidate;
            baseResiduals = candidateResiduals;
            const double improvement = cost - candidateCost;
            cost = candidateCost;
            damping = std::max(damping * 0.3, 1e-12);
            if (improvement <= 1e-10 * std::max(1.0, cost)) {
                break;
            }
        } else {
            damping *= 10.0;
            if (damping > 1e10) {
                break;
            }
        }
    }
    return isFinite(pose);
}

} // namespace

PnpResult solvePnP(const Intrinsics& intrinsics, const std::vector<Vec3>& points,
                   const std::vector<Vec2>& observations, const PnpOptions& options)
{
    PnpResult result;
    if (points.size() != observations.size() || points.size() < static_cast<std::size_t>(options.minimumInliers)) {
        result.rejection = "too few 2D-3D correspondences for PnP (" + std::to_string(points.size()) +
                           " < " + std::to_string(options.minimumInliers) + ")";
        return result;
    }
    std::mt19937_64 rng(0x243f6a8885a308d3ull);
    const double thresholdSquared = options.inlierPixelThreshold * options.inlierPixelThreshold;
    const double looseThreshold = 2.0 * options.inlierPixelThreshold;
    const double looseThresholdSquared = looseThreshold * looseThreshold;
    std::vector<char> bestInliers(points.size(), 0);
    Rigid3 bestPose;
    std::size_t bestCount = 0;
    std::size_t bestLooseCount = 0;
    Rigid3 bestLoosePose;
    int localOptimizations = 0;
    const bool tracePnp = std::getenv("ARCMESH_PNP_TRACE") != nullptr;
    // Reused per-iteration buffers (previously allocated/freed every iteration). The
    // RNG-consuming sample draws happen in exactly the same order and count, and every
    // buffer is fully rewritten before use, so hypotheses and scores are unchanged.
    std::vector<char> chosen(points.size(), 0);
    std::vector<char> inliers(points.size(), 0);
    std::vector<Vec3> samplePoints(6);
    std::vector<Vec2> sampleObservations(6);
    std::vector<Vec2> samplePixels(6);
    std::size_t sample[6] = {};
    for (int iteration = 0; iteration < options.maxRansacIterations; ++iteration) {
        std::fill(chosen.begin(), chosen.end(), static_cast<char>(0));
        std::size_t sampleCount = 0;
        while (sampleCount < 6) {
            const std::size_t index = static_cast<std::size_t>(rng() % points.size());
            if (chosen[index] != 0) {
                continue;
            }
            chosen[index] = 1;
            sample[sampleCount++] = index;
        }
        for (std::size_t index = 0; index < 6; ++index) {
            samplePoints[index] = points[sample[index]];
            // Normalized camera coordinates: the DLT then solves for [R|t] directly, which is
            // far better conditioned than solving for K [R|t] in pixel units.
            sampleObservations[index] = {
                (observations[sample[index]].x - intrinsics.cx) / intrinsics.fx,
                (observations[sample[index]].y - intrinsics.cy) / intrinsics.fy};
            samplePixels[index] = observations[sample[index]];
        }
        Rigid3 pose;
        if (!dltPose(intrinsics, samplePoints, sampleObservations, pose,
                     options.localOptimization)) {
            continue;
        }
        if (options.localOptimization) {
            // The exactly determined 6-point DLT of a local, nearly coplanar surface patch
            // is ill-conditioned: its 3x3 block is not a rotation and the extracted pose
            // can miss even its own sample by hundreds of pixels. Refine it on the minimal
            // sample itself (a 6-DOF pose is exactly constrained by 6 correspondences)
            // before scoring; the refined hypothesis then competes on the full set. This
            // is the LO half of LO-RANSAC and it is what makes the native resection see
            // the correct pose at all on such support.
            std::vector<char> sampleMask(6, 1);
            (void)sampleMask;
            (void)refinePoseSignedDepth(intrinsics, samplePoints, samplePixels, pose,
                                       options.maxRefinementIterations);
        }
        Camera camera;
        camera.intrinsics = intrinsics;
        camera.worldToCamera = pose;
        std::fill(inliers.begin(), inliers.end(), static_cast<char>(0));
        std::size_t count = 0;
        std::size_t looseCount = 0;
        for (std::size_t index = 0; index < points.size(); ++index) {
            const ProjectedPoint projected = project(camera, points[index]);
            if (!projected.valid) {
                continue;
            }
            const double dx = projected.u - observations[index].x;
            const double dy = projected.v - observations[index].y;
            const double squared = dx * dx + dy * dy;
            if (squared <= thresholdSquared) {
                inliers[index] = 1;
                ++count;
            }
            if (squared <= looseThresholdSquared) {
                ++looseCount;
            }
        }
        if (count > bestCount) {
            bestCount = count;
            bestInliers = inliers;
            bestPose = pose;
            if (tracePnp) {
                std::fprintf(stderr, "[pnp] corr=%zu iter=%d best=%zu\n", points.size(), iteration,
                             bestCount);
            }
        }
        // Perfect score: no later hypothesis can strictly beat N inliers (replacement
        // requires count > bestCount), and the loose tracking below feeds no output,
        // so stopping here returns the identical pose/inliers.
        if (bestCount == points.size()) {
            break;
        }
        if (options.localOptimization && looseCount > bestLooseCount) {
            bestLooseCount = looseCount;
            bestLoosePose = pose;
        }
        // LO-RANSAC: refine a promising raw hypothesis on its LOOSE support, then score
        // the refined pose at the strict gate. The minimal DLT hypothesis of a local,
        // nearly coplanar surface patch is too ill-conditioned to have usable strict
        // support by itself, but it is an adequate starting point for the pose-only LM
        // refinement on the wider support. Bounded to `minimumInliers`-passing
        // hypotheses and a fixed refinement cap, so runtime stays bounded.
        if (options.localOptimization && looseCount >= static_cast<std::size_t>(options.minimumInliers) &&
            localOptimizations < 32) {
            ++localOptimizations;
            std::vector<Vec3> loosePoints;
            std::vector<Vec2> looseObservations;
            for (std::size_t index = 0; index < points.size(); ++index) {
                const ProjectedPoint projected = project(camera, points[index]);
                if (!projected.valid) {
                    continue;
                }
                const double dx = projected.u - observations[index].x;
                const double dy = projected.v - observations[index].y;
                if (dx * dx + dy * dy <= looseThresholdSquared) {
                    loosePoints.push_back(points[index]);
                    looseObservations.push_back(observations[index]);
                }
            }
            if (loosePoints.size() >= static_cast<std::size_t>(options.minimumInliers)) {
                Rigid3 refined = pose;
                std::vector<char> allLoose(loosePoints.size(), 1);
                refinePose(intrinsics, loosePoints, looseObservations, refined, allLoose,
                           options.maxRefinementIterations, looseThreshold);
                Camera refinedCamera;
                refinedCamera.intrinsics = intrinsics;
                refinedCamera.worldToCamera = refined;
                std::vector<char> refinedInliers(points.size(), 0);
                std::size_t refinedCount = 0;
                for (std::size_t index = 0; index < points.size(); ++index) {
                    const ProjectedPoint projected = project(refinedCamera, points[index]);
                    if (!projected.valid) {
                        continue;
                    }
                    const double dx = projected.u - observations[index].x;
                    const double dy = projected.v - observations[index].y;
                    if (dx * dx + dy * dy <= thresholdSquared) {
                        refinedInliers[index] = 1;
                        ++refinedCount;
                    }
                }
                if (refinedCount > bestCount) {
                    bestCount = refinedCount;
                    bestInliers = std::move(refinedInliers);
                    bestPose = refined;
                    if (tracePnp) {
                        std::fprintf(stderr, "[pnp-lo] corr=%zu iter=%d best=%zu loose=%zu\n",
                                     points.size(), iteration, bestCount, looseCount);
                    }
                }
            }
        }
    }
    if (bestCount < static_cast<std::size_t>(options.minimumInliers)) {
        result.rejection = "PnP RANSAC kept " + std::to_string(bestCount) + " inliers, need " +
                           std::to_string(options.minimumInliers);
        return result;
    }
    std::vector<Vec3> inlierPoints;
    std::vector<Vec2> inlierObservations;
    for (std::size_t index = 0; index < points.size(); ++index) {
        if (bestInliers[index] != 0) {
            inlierPoints.push_back(points[index]);
            inlierObservations.push_back(observations[index]);
        }
    }
    std::vector<char> refined(inlierPoints.size(), 1);
    refinePose(intrinsics, inlierPoints, inlierObservations, bestPose,
               refined, options.maxRefinementIterations, options.inlierPixelThreshold);
    // Re-evaluate inliers after refinement.
    Camera camera;
    camera.intrinsics = intrinsics;
    camera.worldToCamera = bestPose;
    result.inliers.assign(points.size(), 0);
    double sum = 0.0;
    std::size_t counted = 0;
    for (std::size_t index = 0; index < points.size(); ++index) {
        const ProjectedPoint projected = project(camera, points[index]);
        if (!projected.valid) {
            continue;
        }
        const double dx = projected.u - observations[index].x;
        const double dy = projected.v - observations[index].y;
        const double distance = std::sqrt(dx * dx + dy * dy);
        if (distance * distance <= thresholdSquared) {
            result.inliers[index] = 1;
            sum += distance;
            ++counted;
        }
    }
    if (counted < static_cast<std::size_t>(options.minimumInliers)) {
        result.rejection = "refined PnP kept only " + std::to_string(counted) + " inliers";
        return result;
    }
    result.ok = true;
    result.pose = bestPose;
    result.meanReprojectionError = sum / static_cast<double>(counted);
    return result;
}


namespace {

// Largest eigenvector of a symmetric 4x4 matrix by cyclic Jacobi sweeps (Horn quaternion).
[[nodiscard]] bool largestEigenvectorSymmetric4(const double input[4][4], double out[4])
{
    double a[4][4];
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            a[i][j] = input[i][j];
        }
    }
    double v[4][4] = {{1.0, 0.0, 0.0, 0.0},
                      {0.0, 1.0, 0.0, 0.0},
                      {0.0, 0.0, 1.0, 0.0},
                      {0.0, 0.0, 0.0, 1.0}};
    for (int sweep = 0; sweep < 64; ++sweep) {
        double off = 0.0;
        for (int p = 0; p < 3; ++p) {
            for (int q = p + 1; q < 4; ++q) {
                off += a[p][q] * a[p][q];
            }
        }
        if (off < 1e-24) {
            break;
        }
        for (int p = 0; p < 3; ++p) {
            for (int q = p + 1; q < 4; ++q) {
                if (std::fabs(a[p][q]) < 1e-18) {
                    continue;
                }
                const double theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
                const double sign = theta >= 0.0 ? 1.0 : -1.0;
                const double t = sign / (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
                const double c = 1.0 / std::sqrt(t * t + 1.0);
                const double s = t * c;
                for (int k = 0; k < 4; ++k) {
                    const double akp = a[k][p];
                    const double akq = a[k][q];
                    a[k][p] = c * akp - s * akq;
                    a[k][q] = s * akp + c * akq;
                }
                for (int k = 0; k < 4; ++k) {
                    const double apk = a[p][k];
                    const double aqk = a[q][k];
                    a[p][k] = c * apk - s * aqk;
                    a[q][k] = s * apk + c * aqk;
                }
                for (int k = 0; k < 4; ++k) {
                    const double vkp = v[k][p];
                    const double vkq = v[k][q];
                    v[k][p] = c * vkp - s * vkq;
                    v[k][q] = s * vkp + c * vkq;
                }
            }
        }
    }
    int best = 0;
    for (int i = 1; i < 4; ++i) {
        if (a[i][i] > a[best][best]) {
            best = i;
        }
    }
    double length = 0.0;
    for (int i = 0; i < 4; ++i) {
        length += v[i][best] * v[i][best];
    }
    length = std::sqrt(length);
    if (!(length > 1e-12)) {
        return false;
    }
    for (int i = 0; i < 4; ++i) {
        out[i] = v[i][best] / length;
    }
    return true;
}

// Closed-form similarity src -> dst over the given correspondence subset (Horn rotation,
// Umeyama scale). Returns false for degenerate (collinear/coplanar-to-a-point) input.
[[nodiscard]] bool similarityFromCorrespondences(const std::vector<Vec3>& src,
                                                  const std::vector<Vec3>& dst,
                                                  const std::vector<std::size_t>& indices,
                                                  Similarity3& out)
{
    if (indices.size() < 3) {
        return false;
    }
    Vec3 centerSrc{0.0, 0.0, 0.0};
    Vec3 centerDst{0.0, 0.0, 0.0};
    for (const std::size_t index : indices) {
        centerSrc = centerSrc + src[index];
        centerDst = centerDst + dst[index];
    }
    const double inv = 1.0 / static_cast<double>(indices.size());
    centerSrc = centerSrc * inv;
    centerDst = centerDst * inv;
    double m[3][3] = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
    double varSrc = 0.0;
    for (const std::size_t index : indices) {
        const Vec3 ps = src[index] - centerSrc;
        const Vec3 pd = dst[index] - centerDst;
        varSrc += dot(ps, ps);
        m[0][0] += ps.x * pd.x;
        m[0][1] += ps.x * pd.y;
        m[0][2] += ps.x * pd.z;
        m[1][0] += ps.y * pd.x;
        m[1][1] += ps.y * pd.y;
        m[1][2] += ps.y * pd.z;
        m[2][0] += ps.z * pd.x;
        m[2][1] += ps.z * pd.y;
        m[2][2] += ps.z * pd.z;
    }
    if (!(varSrc > 1e-18)) {
        return false;
    }
    const double sxx = m[0][0], sxy = m[0][1], sxz = m[0][2];
    const double syx = m[1][0], syy = m[1][1], syz = m[1][2];
    const double szx = m[2][0], szy = m[2][1], szz = m[2][2];
    const double n[4][4] = {{sxx + syy + szz, syz - szy, szx - sxz, sxy - syx},
                            {syz - szy, sxx - syy - szz, sxy + syx, szx + sxz},
                            {szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy},
                            {sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz}};
    double q[4];
    if (!largestEigenvectorSymmetric4(n, q)) {
        return false;
    }
    const double w = q[0], x = q[1], y = q[2], z = q[3];
    Mat3 rotation;
    rotation.at(0, 0) = 1.0 - 2.0 * (y * y + z * z);
    rotation.at(0, 1) = 2.0 * (x * y - z * w);
    rotation.at(0, 2) = 2.0 * (x * z + y * w);
    rotation.at(1, 0) = 2.0 * (x * y + z * w);
    rotation.at(1, 1) = 1.0 - 2.0 * (x * x + z * z);
    rotation.at(1, 2) = 2.0 * (y * z - x * w);
    rotation.at(2, 0) = 2.0 * (x * z - y * w);
    rotation.at(2, 1) = 2.0 * (y * z + x * w);
    rotation.at(2, 2) = 1.0 - 2.0 * (x * x + y * y);
    double numerator = 0.0;
    for (const std::size_t index : indices) {
        numerator += dot(dst[index] - centerDst, rotation * (src[index] - centerSrc));
    }
    const double scale = numerator / varSrc;
    if (!std::isfinite(scale) || !(scale > 0.0)) {
        return false;
    }
    out.rotation = rotation;
    out.scale = scale;
    out.translation = centerDst - scale * (rotation * centerSrc);
    return true;
}

[[nodiscard]] std::size_t countSimilarityInliers(const std::vector<Vec3>& src,
                                                  const std::vector<Vec3>& dst,
                                                  const Similarity3& sim,
                                                  double thresholdSquared,
                                                  std::vector<char>& flags)
{
    flags.assign(src.size(), 0);
    std::size_t count = 0;
    for (std::size_t i = 0; i < src.size(); ++i) {
        const Vec3 mapped = sim.scale * (sim.rotation * src[i]) + sim.translation;
        const Vec3 diff = dst[i] - mapped;
        if (dot(diff, diff) <= thresholdSquared) {
            flags[i] = 1;
            ++count;
        }
    }
    return count;
}

} // namespace

bool estimateSimilarity3(const std::vector<Vec3>& src, const std::vector<Vec3>& dst,
                         double inlierThreshold, int minimumInliers, int maxIterations,
                         Similarity3& out, std::vector<char>& inliers)
{
    if (src.size() != dst.size() || src.size() < 3) {
        return false;
    }
    std::mt19937_64 rng(0x51ed270b7f4a9c21ull);
    const double thresholdSquared = inlierThreshold * inlierThreshold;
    std::size_t bestCount = 0;
    Similarity3 best;
    std::vector<char> bestFlags;
    std::vector<std::size_t> sample(3);
    for (int iteration = 0; iteration < maxIterations; ++iteration) {
        std::vector<char> chosen(src.size(), 0);
        for (int k = 0; k < 3; ++k) {
            std::size_t index = 0;
            do {
                index = static_cast<std::size_t>(rng() % src.size());
            } while (chosen[index] != 0);
            chosen[index] = 1;
            sample[k] = index;
        }
        Similarity3 candidate;
        if (!similarityFromCorrespondences(src, dst, sample, candidate)) {
            continue;
        }
        std::vector<char> flags;
        const std::size_t count = countSimilarityInliers(src, dst, candidate, thresholdSquared, flags);
        if (count > bestCount) {
            bestCount = count;
            best = candidate;
            bestFlags = flags;
        }
    }
    if (bestCount < static_cast<std::size_t>(minimumInliers)) {
        return false;
    }
    std::vector<std::size_t> consensus;
    for (std::size_t i = 0; i < src.size(); ++i) {
        if (bestFlags[i] != 0) {
            consensus.push_back(i);
        }
    }
    Similarity3 refined;
    if (!similarityFromCorrespondences(src, dst, consensus, refined)) {
        return false;
    }
    std::vector<char> flags;
    const std::size_t count = countSimilarityInliers(src, dst, refined, thresholdSquared, flags);
    if (count < static_cast<std::size_t>(minimumInliers)) {
        return false;
    }
    out = refined;
    inliers = flags;
    return true;
}

BaResult reprojectionStats(const std::vector<SfmImage>& images, const std::vector<SfmPoint>& points,
                          const std::vector<BaObservation>& observations)
{
    BaResult result;
    result.ok = true;
    std::vector<double> errors;
    errors.reserve(observations.size());
    for (const BaObservation& observation : observations) {
        if (observation.imageIndex >= images.size() || observation.pointIndex >= points.size()) {
            continue;
        }
        const SfmImage& image = images[observation.imageIndex];
        if (!image.registered) {
            continue;
        }
        const ProjectedPoint projected = project(image.camera, points[observation.pointIndex].position);
        if (!projected.valid) {
            continue;
        }
        const double dx = projected.u - observation.pixel.x;
        const double dy = projected.v - observation.pixel.y;
        errors.push_back(std::sqrt(dx * dx + dy * dy));
    }
    if (errors.empty()) {
        result.rejection = "no valid observations";
        result.ok = false;
        return result;
    }
    std::sort(errors.begin(), errors.end());
    double sum = 0.0;
    for (const double error : errors) {
        sum += error;
    }
    result.meanReprojectionError = sum / static_cast<double>(errors.size());
    result.medianReprojectionError = errors[errors.size() / 2];
    result.finalCost = result.meanReprojectionError;
    return result;
}
// Dense reduced Schur bundle adjustment (FP64 CPU reference for W1). The point blocks
// are eliminated exactly: for each point the damped 3x3 Hessian C is factored once and
// reused for every pose that observes it, and the cross terms W_i C^-1 W_j^T are summed
// over all pairs of observing poses, not only the diagonal pose block. What remains is a
// dense (6V x 6V) system in the pose updates solved by Cholesky - a dense reduced system,
// not a general sparse solver - and V is bounded by the align cap.
//
// Gauge: the similarity gauge is fixed by anchoring the first registered pose (its six
// parameters are held) and anchoring one point (the most-observed one). The model keeps
// the seed pair's frame and that anchor's scale; no physical scale is claimed.
BaResult bundleAdjust(std::vector<SfmImage>& images, std::vector<SfmPoint>& points,
                      const std::vector<BaObservation>& observations, const BaOptions& options)
{
    BaResult result;
    std::vector<std::size_t> registered;
    for (std::size_t index = 0; index < images.size(); ++index) {
        if (images[index].registered) {
            registered.push_back(index);
        }
    }
    if (registered.size() < 2) {
        result.rejection = "bundle adjustment needs at least two registered images";
        return result;
    }
    std::vector<std::size_t> poseOfImage(images.size(), std::numeric_limits<std::size_t>::max());
    for (std::size_t pose = 0; pose < registered.size(); ++pose) {
        poseOfImage[registered[pose]] = pose;
    }
    struct Observation {
        std::size_t pose;
        std::size_t point; // Index into `participating`.
        Vec2 pixel;
    };
    std::vector<std::size_t> pointIndexOf(points.size(), std::numeric_limits<std::size_t>::max());
    std::vector<std::size_t> participating;
    std::vector<Observation> usable;
    usable.reserve(observations.size());
    for (const BaObservation& observation : observations) {
        if (observation.imageIndex >= images.size() || observation.pointIndex >= points.size()) {
            continue;
        }
        const std::size_t pose = poseOfImage[observation.imageIndex];
        if (pose == std::numeric_limits<std::size_t>::max()) {
            continue;
        }
        if (pointIndexOf[observation.pointIndex] == std::numeric_limits<std::size_t>::max()) {
            pointIndexOf[observation.pointIndex] = participating.size();
            participating.push_back(observation.pointIndex);
        }
        usable.push_back({pose, pointIndexOf[observation.pointIndex], observation.pixel});
    }
    if (usable.size() < 6) {
        result.rejection = "bundle adjustment has too few observations";
        return result;
    }
    const std::size_t poseCount = registered.size();
    const std::size_t pointCount = participating.size();
    std::vector<std::size_t> observationCount(pointCount, 0);
    for (const Observation& observation : usable) {
        ++observationCount[observation.point];
    }
    std::size_t anchorPoint = 0;
    for (std::size_t point = 1; point < pointCount; ++point) {
        if (observationCount[point] > observationCount[anchorPoint]) {
            anchorPoint = point;
        }
    }
    const std::size_t poseSize = poseCount * 6;

    // Optional shared-intrinsics refinement (f, k1): only when one camera is shared by
    // every registered image with fx == fy and no other distortion coefficients.
    bool refineIntr = options.refineSharedIntrinsics && poseCount >= 3;
    double baseF = 0.0;
    double baseK1 = 0.0;
    double baseK2 = 0.0;
    if (refineIntr) {
        const Camera& first = images[registered[0]].camera;
        baseF = 0.5 * (first.intrinsics.fx + first.intrinsics.fy);
        baseK1 = first.intrinsics.k1;
        baseK2 = first.intrinsics.k2;
        for (const std::size_t imageIndex : registered) {
            const Camera& camera = images[imageIndex].camera;
            const Intrinsics& k = camera.intrinsics;
            // k2 must be shared (equal across images) when it is refined, exactly zero
            // otherwise - same rule as the principal point.
            const bool k2Ok = options.refineSharedK2
                                  ? std::fabs(k.k2 - first.intrinsics.k2) <= 1e-12
                                  : std::fabs(k.k2) <= 1e-12;
            if (camera.width != first.width || camera.height != first.height ||
                std::fabs(k.cx - first.intrinsics.cx) > 1e-9 ||
                std::fabs(k.cy - first.intrinsics.cy) > 1e-9 ||
                std::fabs(k.fx - k.fy) > 1e-6 * std::max(k.fx, 1.0) ||
                !k2Ok || std::fabs(k.k3) > 1e-12 ||
                std::fabs(k.p1) > 1e-12 || std::fabs(k.p2) > 1e-12) {
                refineIntr = false;
                break;
            }
        }
        if (refineIntr) {
            for (SfmImage& image : images) {
                image.camera.intrinsics.model = CameraModel::radialTangential;
                image.camera.intrinsics.fx = baseF;
                image.camera.intrinsics.fy = baseF;
                image.camera.intrinsics.k1 = baseK1;
                image.camera.intrinsics.k2 = baseK2;
            }
        }
    }
    // Parameter order: (f, k1, [cx, cy], [k2]) - k2 is appended last.
    const std::size_t intrSize =
        refineIntr ? (2 + (options.refineSharedPrincipalPoint ? 2 : 0) +
                      (options.refineSharedK2 ? 1 : 0))
                   : 0;
    const std::size_t k2Index =
        options.refineSharedK2 && refineIntr ? intrSize - 1 : 0;
    const std::size_t systemSize = poseSize + intrSize;
    // Keep the validated legacy path stable while the k2 experiment exercises the
    // complete coupled normal equations.
    const bool correctedCoupling = refineIntr && options.refineSharedK2;

    // Cost over the fixed observation set. An invalid projection (point behind a camera)
    // contributes a fixed penalty, so a trial cannot look better just by losing
    // observations behind the camera.
    auto computeCost = [&](double& meanError) {
        double total = 0.0;
        double squaredSum = 0.0;
        std::size_t counted = 0;
        for (const Observation& observation : usable) {
            const SfmImage& image = images[registered[observation.pose]];
            const Vec3& world = points[participating[observation.point]].position;
            const ProjectedPoint projected = project(image.camera, world);
            if (!projected.valid) {
                total += 1e6;
                continue;
            }
            const double dx = projected.u - observation.pixel.x;
            const double dy = projected.v - observation.pixel.y;
            const double distance = std::sqrt(dx * dx + dy * dy);
            total += distance <= options.huberDeltaPixels
                         ? 0.5 * (dx * dx + dy * dy)
                         : options.huberDeltaPixels * (distance - 0.5 * options.huberDeltaPixels);
            squaredSum += distance * distance;
            ++counted;
        }
        meanError = counted > 0 ? std::sqrt(squaredSum / static_cast<double>(counted)) : 0.0;
        return total;
    };

    double meanError = 0.0;
    double cost = computeCost(meanError);
    result.initialCost = cost;
    double damping = options.initialDamping;

    struct Link {
        std::size_t pose;
        std::size_t point;
        double w[11][3]; // Rows 0-5: pose Jacobian; rows 6..: shared intrinsics Jacobian.
    };
    // One reusable workspace per bundleAdjust call. The per-iteration declarations stay in
    // their original scopes below and swap this storage in/out, so the hot loops and their
    // floating-point code shape are unchanged. Every array is reset to the exact zero/empty
    // state a fresh construction would have, and a failed point factor is cleared so it can
    // never be reused.
    std::vector<std::vector<double>> uWorkspace(systemSize,
                                                 std::vector<double>(systemSize, 0.0));
    std::vector<std::vector<std::vector<double>>> cWorkspace(
        pointCount, std::vector<std::vector<double>>(3, std::vector<double>(3, 0.0)));
    std::vector<std::vector<double>> gPoseWorkspace(poseCount, std::vector<double>(6, 0.0));
    std::vector<double> gIntrWorkspace(intrSize, 0.0);
    std::vector<std::vector<double>> gPointWorkspace(pointCount, std::vector<double>(3, 0.0));
    std::vector<Link> linksWorkspace;
    linksWorkspace.reserve(usable.size());
    std::vector<std::vector<std::size_t>> linksOfPointWorkspace(pointCount);
    std::vector<std::vector<std::vector<double>>> cInverseWorkspace(
        pointCount, std::vector<std::vector<double>>(3, std::vector<double>(3, 0.0)));
    std::vector<std::vector<double>> cInverseTimesGWorkspace(pointCount,
                                                             std::vector<double>(3, 0.0));
    std::vector<std::vector<std::vector<double>>> pointFactorsWorkspace(pointCount);
    std::vector<double> pointStepWorkspace(pointCount * 3, 0.0);
    std::vector<std::vector<double>> pointRhsWorkspace(pointCount,
                                                       std::vector<double>(3, 0.0));
    std::vector<Rigid3> oldPosesWorkspace(poseCount);
    std::vector<Vec3> oldPointsWorkspace(pointCount);
    std::vector<Intrinsics> oldIntrinsicsWorkspace(images.size());
    for (int iteration = 0; iteration < options.maxIterations; ++iteration) {
        std::vector<std::vector<double>> u;
        std::vector<std::vector<std::vector<double>>> c;
        std::vector<std::vector<double>> gPose;
        std::vector<double> gIntr;
        std::vector<std::vector<double>> gPoint;
        std::vector<Link> links;
        std::vector<std::vector<std::size_t>> linksOfPoint;
        SwapWorkspace<decltype(u)> uSwap(u, uWorkspace);
        SwapWorkspace<decltype(c)> cSwap(c, cWorkspace);
        SwapWorkspace<decltype(gPose)> gPoseSwap(gPose, gPoseWorkspace);
        SwapWorkspace<decltype(gIntr)> gIntrSwap(gIntr, gIntrWorkspace);
        SwapWorkspace<decltype(gPoint)> gPointSwap(gPoint, gPointWorkspace);
        SwapWorkspace<decltype(links)> linksSwap(links, linksWorkspace);
        SwapWorkspace<decltype(linksOfPoint)> linksOfPointSwap(linksOfPoint,
                                                               linksOfPointWorkspace);
        for (auto& row : u) { std::fill(row.begin(), row.end(), 0.0); }
        for (auto& point : c) { for (auto& row : point) { std::fill(row.begin(), row.end(), 0.0); } }
        for (auto& row : gPose) { std::fill(row.begin(), row.end(), 0.0); }
        std::fill(gIntr.begin(), gIntr.end(), 0.0);
        for (auto& row : gPoint) { std::fill(row.begin(), row.end(), 0.0); }
        links.clear();
        links.reserve(usable.size());
        for (auto& pointLinks : linksOfPoint) { pointLinks.clear(); }
        for (const Observation& observation : usable) {
            SfmImage& image = images[registered[observation.pose]];
            const Vec3& world = points[participating[observation.point]].position;
            const Vec3 worldInCamera = image.camera.worldToCamera.apply(world);
            if (!(worldInCamera.z > minimumCameraDepth) || !std::isfinite(worldInCamera.x) ||
                !std::isfinite(worldInCamera.y) || !std::isfinite(worldInCamera.z)) {
                continue; // behind the camera: invalid evidence, never a Jacobian
            }
            const ProjectedPoint projected = project(image.camera, world);
            if (!projected.valid) {
                continue;
            }
            const double dx = projected.u - observation.pixel.x;
            const double dy = projected.v - observation.pixel.y;
            const double distance = std::sqrt(dx * dx + dy * dy);
            const double weight = distance <= options.huberDeltaPixels
                                      ? 1.0
                                      : options.huberDeltaPixels / std::max(distance, 1e-12);
            const Jacobian2x6 jp = projectionJacobianPoseLeft(image.camera, world);
            const Jacobian2x3 jw = projectionJacobianWorld(image.camera, world);
            const double residual[2] = {dx, dy};
            Link link{};
            link.pose = observation.pose;
            link.point = observation.point;
            // Analytic projection Jacobian wrt the shared intrinsics: with normalized camera
            // coordinates (xn, yn), r2 = xn^2 + yn^2, xd = xn (1 + k1 r2),
            // u = f xd + cx, v = f yd + cy, so du/df = xd, du/dk1 = f xn r2, du/dcx = 1,
            // dv/df = yd, dv/dk1 = f yn r2, dv/dcy = 1.
            double jintr[2][5] = {{0.0, 0.0, 0.0, 0.0, 0.0},
                                  {0.0, 0.0, 0.0, 0.0, 0.0}};
            if (refineIntr) {
                const Vec3 inCamera = image.camera.worldToCamera.apply(world);
                const double invZ = 1.0 / inCamera.z;
                const double xn = inCamera.x * invZ;
                const double yn = inCamera.y * invZ;
                const double r2 = xn * xn + yn * yn;
                const double radial = 1.0 + image.camera.intrinsics.k1 * r2 +
                                      image.camera.intrinsics.k2 * r2 * r2;
                const double xd = xn * radial;
                const double yd = yn * radial;
                jintr[0][0] = xd;
                jintr[1][0] = yd;
                jintr[0][1] = image.camera.intrinsics.fx * xn * r2;
                jintr[1][1] = image.camera.intrinsics.fy * yn * r2;
                if (options.refineSharedPrincipalPoint) {
                    jintr[0][2] = 1.0; // du/dcx
                    jintr[1][3] = 1.0; // dv/dcy
                }
                if (options.refineSharedK2) {
                    // du/dk2 = f xn r^4, dv/dk2 = f yn r^4
                    const double r4 = r2 * r2;
                    jintr[0][k2Index] = image.camera.intrinsics.fx * xn * r4;
                    jintr[1][k2Index] = image.camera.intrinsics.fy * yn * r4;
                }
            }
            for (std::size_t row = 0; row < 2; ++row) {
                for (std::size_t a = 0; a < 6; ++a) {
                    gPose[observation.pose][a] += weight * jp.m[row][a] * residual[row];
                    for (std::size_t b = 0; b < 6; ++b) {
                        u[observation.pose * 6 + a][observation.pose * 6 + b] +=
                            weight * jp.m[row][a] * jp.m[row][b];
                    }
                    for (std::size_t b = 0; b < 3; ++b) {
                        link.w[a][b] += weight * jp.m[row][a] * jw.m[row][b];
                    }
                    if (refineIntr) {
                        for (std::size_t p = 0; p < intrSize; ++p) {
                            u[observation.pose * 6 + a][poseSize + p] +=
                                weight * jp.m[row][a] * jintr[row][p];
                            if (!correctedCoupling) {
                                for (std::size_t b = 0; b < 3; ++b) {
                                    link.w[6 + p][b] += weight * jintr[row][p] * jw.m[row][b];
                                }
                            }
                        }
                    }
                }
                if (refineIntr) {
                    for (std::size_t p = 0; p < intrSize; ++p) {
                        gIntr[p] += weight * jintr[row][p] * residual[row];
                        if (correctedCoupling) {
                            for (std::size_t b = 0; b < 3; ++b) {
                                link.w[6 + p][b] += weight * jintr[row][p] * jw.m[row][b];
                            }
                        }
                        for (std::size_t q = 0; q < intrSize; ++q) {
                            u[poseSize + p][poseSize + q] += weight * jintr[row][p] * jintr[row][q];
                        }
                    }
                }
                for (std::size_t a = 0; a < 3; ++a) {
                    gPoint[observation.point][a] += weight * jw.m[row][a] * residual[row];
                    for (std::size_t b = 0; b < 3; ++b) {
                        c[observation.point][a][b] += weight * jw.m[row][a] * jw.m[row][b];
                    }
                }
            }
            links.push_back(link);
            linksOfPoint[observation.point].push_back(links.size() - 1);
        }
        // Damp the original U and C, not the already reduced Schur diagonal.
        for (std::size_t p = 0; p < systemSize; ++p) {
            u[p][p] *= 1.0 + damping;
            u[p][p] += 1e-12;
        }
        for (std::size_t point = 0; point < pointCount; ++point) {
            for (std::size_t a = 0; a < 3; ++a) {
                c[point][a][a] *= 1.0 + damping;
                c[point][a][a] += 1e-12;
            }
        }
        // Schur complement over the pose (+intrinsics) blocks:
        // S = U - sum_p sum_{i,j} W_i C_p^-1 W_j^T, rhs = -g + sum_p sum_i W_i C_p^-1 g_p.
        std::vector<std::vector<double>> schur = u;
        std::vector<double> rhs(systemSize, 0.0);
        for (std::size_t pose = 0; pose < poseCount; ++pose) {
            for (std::size_t a = 0; a < 6; ++a) {
                rhs[pose * 6 + a] = -gPose[pose][a];
            }
        }
        for (std::size_t p = 0; p < intrSize; ++p) {
            rhs[poseSize + p] = -gIntr[p];
        }
        std::vector<std::vector<std::vector<double>>> cInverse;
        std::vector<std::vector<double>> cInverseTimesG;
        SwapWorkspace<decltype(cInverse)> cInverseSwap(cInverse, cInverseWorkspace);
        SwapWorkspace<decltype(cInverseTimesG)> cInverseTimesGSwap(cInverseTimesG,
                                                                   cInverseTimesGWorkspace);
        for (auto& point : cInverse) {
            for (auto& row : point) { std::fill(row.begin(), row.end(), 0.0); }
        }
        for (auto& row : cInverseTimesG) { std::fill(row.begin(), row.end(), 0.0); }
        // Factor each point block once; the same factor serves the gradient solve, the three
        // identity columns and the later point back-substitution. choleskyFactorize and
        // choleskySolveLower copy choleskySolve's two halves exactly, so this is bit-identical
        // to the previous five independent choleskySolve calls (verified by the first-seed
        // model digest and the 4-view byte-parity check).
        std::vector<std::vector<std::vector<double>>> pointFactors;
        SwapWorkspace<decltype(pointFactors)> pointFactorsSwap(pointFactors,
                                                               pointFactorsWorkspace);
        for (auto& factor : pointFactors) {
            factor.clear(); // a failed factorization must never reuse a stale factor
        }
        for (std::size_t point = 0; point < pointCount; ++point) {
            if (point == anchorPoint) {
                continue;
            }
            if (!choleskyFactorize(c[point], pointFactors[point])) {
                continue;
            }
            if (!choleskySolveLower(pointFactors[point], gPoint[point], cInverseTimesG[point])) {
                continue;
            }
            std::vector<double> unit(3, 0.0);
            std::vector<double> solved;
            for (std::size_t column = 0; column < 3; ++column) {
                unit[0] = 0.0;
                unit[1] = 0.0;
                unit[2] = 0.0;
                unit[column] = 1.0;
                if (choleskySolveLower(pointFactors[point], unit, solved)) {
                    for (std::size_t a = 0; a < 3; ++a) {
                        cInverse[point][a][column] = solved[a];
                    }
                }
            }
        }
        // When points are frozen (block-coordinate intrinsics step), their Jacobian rows
        // are zero: skip the Schur elimination entirely so the reduced system is exactly the
        // normal equations over the remaining (pose + intrinsics) parameters. Eliminating
        // frozen points would assume they move and stall the step.
        if (!options.refinePoints) {
            goto skipPointElimination;
        }
        for (std::size_t point = 0; point < pointCount; ++point) {
            if (point == anchorPoint) {
                continue;
            }
            const auto& pointLinks = linksOfPoint[point];
            for (const std::size_t i : pointLinks) {
                const Link& linkI = links[i];
                for (std::size_t a = 0; a < 6; ++a) {
                    for (std::size_t b = 0; b < 3; ++b) {
                        rhs[linkI.pose * 6 + a] += linkI.w[a][b] * cInverseTimesG[point][b];
                    }
                }
                for (std::size_t p = 0; p < intrSize; ++p) {
                    for (std::size_t b = 0; b < 3; ++b) {
                        rhs[poseSize + p] += linkI.w[6 + p][b] * cInverseTimesG[point][b];
                    }
                }
                for (const std::size_t j : pointLinks) {
                    const Link& linkJ = links[j];
                    for (std::size_t a = 0; a < 6; ++a) {
                        for (std::size_t a2 = 0; a2 < 6; ++a2) {
                            double sum = 0.0;
                            for (std::size_t b = 0; b < 3; ++b) {
                                for (std::size_t b2 = 0; b2 < 3; ++b2) {
                                    sum += linkI.w[a][b] * cInverse[point][b][b2] * linkJ.w[a2][b2];
                                }
                            }
                            schur[linkI.pose * 6 + a][linkJ.pose * 6 + a2] -= sum;
                        }
                    }
                    for (std::size_t p = 0; p < intrSize; ++p) {
                        for (std::size_t a = 0; a < 6; ++a) {
                            double sum = 0.0;
                            for (std::size_t b = 0; b < 3; ++b) {
                                for (std::size_t b2 = 0; b2 < 3; ++b2) {
                                    sum += linkI.w[a][b] * cInverse[point][b][b2] * linkJ.w[6 + p][b2];
                                }
                            }
                            schur[linkI.pose * 6 + a][poseSize + p] -= sum;
                        }
                        for (std::size_t q = 0; q < intrSize; ++q) {
                            double sum = 0.0;
                            for (std::size_t b = 0; b < 3; ++b) {
                                for (std::size_t b2 = 0; b2 < 3; ++b2) {
                                    sum += linkI.w[6 + p][b] * cInverse[point][b][b2] * linkJ.w[6 + q][b2];
                                }
                            }
                            schur[poseSize + p][poseSize + q] -= sum;
                        }
                    }
                }
            }
        }
        skipPointElimination:
        if (correctedCoupling) {
            // Both the direct and reduced pose/intrinsics cross terms were assembled
            // in the upper block only. Copy the transpose before averaging.
            for (std::size_t pose = 0; pose < poseSize; ++pose) {
                for (std::size_t p = 0; p < intrSize; ++p) {
                    schur[poseSize + p][pose] = schur[pose][poseSize + p];
                }
            }
        }
        // The cross terms are accumulated in different orders for [i][j] and [j][i], so
        // symmetrize explicitly (choleskySolve requires an exactly symmetric matrix).
        for (std::size_t row = 0; row < systemSize; ++row) {
            for (std::size_t column = row + 1; column < systemSize; ++column) {
                const double average = 0.5 * (schur[row][column] + schur[column][row]);
                schur[row][column] = average;
                schur[column][row] = average;
            }
        }
        // Anchor pose 0 (gauge): pin its six updates to zero after the Schur assembly.
        // When pose refinement is disabled (block-coordinate intrinsics step), pin EVERY
        // pose the same way so only the shared intrinsics can move.
        const std::size_t posePinCount = options.refinePoses ? 1 : poseCount;
        for (std::size_t pose = 0; pose < posePinCount; ++pose) {
            for (std::size_t a = 0; a < 6; ++a) {
                for (std::size_t k = 0; k < systemSize; ++k) {
                    schur[pose * 6 + a][k] = 0.0;
                    schur[k][pose * 6 + a] = 0.0;
                }
                schur[pose * 6 + a][pose * 6 + a] = 1.0;
                rhs[pose * 6 + a] = 0.0;
            }
        }
        std::vector<double> step;
        if (intrSize > 0) {
            // Jacobi equilibration before Cholesky, used ONLY when the shared intrinsics
            // are free: the system then mixes radians, world units, focal in pixels
            // (f ~ 1e3) and a dimensionless radial coefficient (k1 ~ 1e-2), and without
            // column scaling the focal row is numerically crushed. With intrinsics fixed
            // the plain solve keeps the validated default numerics byte-identical.
            std::vector<double> diagScale(systemSize, 1.0);
            for (std::size_t row = 0; row < systemSize; ++row) {
                const double diagonal = schur[row][row];
                diagScale[row] = diagonal > 1e-12 ? std::sqrt(diagonal) : 1.0;
            }
            std::vector<std::vector<double>> scaled(systemSize,
                                                    std::vector<double>(systemSize, 0.0));
            std::vector<double> scaledRhs(systemSize, 0.0);
            for (std::size_t row = 0; row < systemSize; ++row) {
                scaledRhs[row] = rhs[row] / diagScale[row];
                for (std::size_t column = 0; column < systemSize; ++column) {
                    scaled[row][column] =
                        schur[row][column] / (diagScale[row] * diagScale[column]);
                }
            }
            std::vector<double> scaledStep;
            if (!choleskySolve(scaled, scaledRhs, scaledStep)) {
                damping *= 10.0;
                if (damping > 1e12) {
                    break;
                }
                continue;
            }
            step.resize(systemSize);
            for (std::size_t row = 0; row < systemSize; ++row) {
                step[row] = scaledStep[row] / diagScale[row];
            }
        } else if (!choleskySolve(schur, rhs, step)) {
            damping *= 10.0;
            if (damping > 1e12) {
                break;
            }
            continue;
        }
        // Back-substitution accumulated once per point: rhs_p = -g_p - sum_i W_i^T dPose_i.
        std::vector<double> pointStep;
        std::vector<std::vector<double>> pointRhs;
        SwapWorkspace<decltype(pointStep)> pointStepSwap(pointStep, pointStepWorkspace);
        SwapWorkspace<decltype(pointRhs)> pointRhsSwap(pointRhs, pointRhsWorkspace);
        std::fill(pointStep.begin(), pointStep.end(), 0.0);
        for (auto& row : pointRhs) { std::fill(row.begin(), row.end(), 0.0); }
        {
            for (std::size_t point = 0; point < pointCount; ++point) {
                for (std::size_t a = 0; a < 3; ++a) {
                    pointRhs[point][a] = -gPoint[point][a];
                }
            }
            for (const Link& link : links) {
                for (std::size_t a = 0; a < 3; ++a) {
                    for (std::size_t a2 = 0; a2 < 6; ++a2) {
                        pointRhs[link.point][a] -= link.w[a2][a] * step[link.pose * 6 + a2];
                    }
                    if (correctedCoupling) {
                        for (std::size_t p = 0; p < intrSize; ++p) {
                            pointRhs[link.point][a] -= link.w[6 + p][a] * step[poseSize + p];
                        }
                    }
                }
            }
            if (options.refinePoints) {
                std::vector<double> solved;
                for (std::size_t point = 0; point < pointCount; ++point) {
                    if (point == anchorPoint) {
                        continue;
                    }
                    if (choleskySolveLower(pointFactors[point], pointRhs[point], solved)) {
                        for (std::size_t a = 0; a < 3; ++a) {
                            pointStep[point * 3 + a] = solved[a];
                        }
                    }
                }
            }
        }
        std::vector<Rigid3> oldPoses;
        SwapWorkspace<decltype(oldPoses)> oldPosesSwap(oldPoses, oldPosesWorkspace);
        for (std::size_t pose = 0; pose < poseCount; ++pose) {
            oldPoses[pose] = images[registered[pose]].camera.worldToCamera;
        }
        std::vector<Vec3> oldPoints;
        SwapWorkspace<decltype(oldPoints)> oldPointsSwap(oldPoints, oldPointsWorkspace);
        for (std::size_t point = 0; point < pointCount; ++point) {
            oldPoints[point] = points[participating[point]].position;
        }
        std::vector<Intrinsics> oldIntrinsics;
        SwapWorkspace<decltype(oldIntrinsics)> oldIntrinsicsSwap(oldIntrinsics,
                                                                 oldIntrinsicsWorkspace);
        for (std::size_t index = 0; index < images.size(); ++index) {
            oldIntrinsics[index] = images[index].camera.intrinsics;
        }
        for (std::size_t pose = 1; pose < poseCount; ++pose) {
            Se3Tangent delta;
            for (std::size_t axis = 0; axis < 3; ++axis) {
                (&delta.omega.x)[axis] = step[pose * 6 + axis];
                (&delta.upsilon.x)[axis] = step[pose * 6 + 3 + axis];
            }
            images[registered[pose]].camera.worldToCamera = perturbLeft(oldPoses[pose], delta);
        }
        for (std::size_t point = 0; point < pointCount; ++point) {
            if (point == anchorPoint) {
                continue;
            }
            points[participating[point]].position =
                oldPoints[point] +
                Vec3{pointStep[point * 3 + 0], pointStep[point * 3 + 1], pointStep[point * 3 + 2]};
        }
        // Shared intrinsics update: keep the focal in a physically sane bracket.
        const double size = static_cast<double>(std::max(images[registered[0]].camera.width,
                                                          images[registered[0]].camera.height));
        bool intrOk = true;
        // The LM linearization happens at the CURRENT intrinsics, so the step must be
        // applied incrementally to the current values (adding it to the iteration-start
        // base instead would discard the previous accepted update and stall the loop).
        const double currentF = images[registered[0]].camera.intrinsics.fx;
        const double currentK1 = images[registered[0]].camera.intrinsics.k1;
        const double currentCx = images[registered[0]].camera.intrinsics.cx;
        const double currentCy = images[registered[0]].camera.intrinsics.cy;
        const double currentK2 = images[registered[0]].camera.intrinsics.k2;
        double newF = currentF;
        double newK1 = currentK1;
        double newCx = currentCx;
        double newCy = currentCy;
        double newK2 = currentK2;
        if (refineIntr) {
            newF = currentF + step[poseSize];
            newK1 = currentK1 + step[poseSize + 1];
            if (options.refineSharedPrincipalPoint) {
                newCx = currentCx + step[poseSize + 2];
                newCy = currentCy + step[poseSize + 3];
            }
            if (options.refineSharedK2) {
                newK2 = currentK2 + step[poseSize + k2Index];
            }
            const double width = static_cast<double>(images[registered[0]].camera.width);
            const double height = static_cast<double>(images[registered[0]].camera.height);
            if (!(newF > 0.1 * size && newF < 10.0 * size) || !std::isfinite(newF) ||
                !std::isfinite(newK1) || std::fabs(newK1) > 2.0 || !std::isfinite(newK2) ||
                std::fabs(newK2) > 2.0 ||
                (options.refineSharedPrincipalPoint &&
                 (!std::isfinite(newCx) || !std::isfinite(newCy) || newCx < 0.0 ||
                  newCx > width || newCy < 0.0 || newCy > height))) {
                intrOk = false;
            } else {
                for (SfmImage& image : images) {
                    image.camera.intrinsics.fx = newF;
                    image.camera.intrinsics.fy = newF;
                    image.camera.intrinsics.k1 = newK1;
                    image.camera.intrinsics.k2 = newK2;
                    if (options.refineSharedPrincipalPoint) {
                        image.camera.intrinsics.cx = newCx;
                        image.camera.intrinsics.cy = newCy;
                    }
                }
            }
        }
        double newMean = 0.0;
        const double newCost = intrOk ? computeCost(newMean) : std::numeric_limits<double>::max();
        if (newCost < cost) {
            const double relative = (cost - newCost) / std::max(cost, 1e-30);
            cost = newCost;
            meanError = newMean;
            damping = std::max(damping * 0.3, 1e-12);
            ++result.iterations;
            if (relative < options.convergenceRatio) {
                break;
            }
        } else {
            for (std::size_t pose = 0; pose < poseCount; ++pose) {
                images[registered[pose]].camera.worldToCamera = oldPoses[pose];
            }
            for (std::size_t point = 0; point < pointCount; ++point) {
                points[participating[point]].position = oldPoints[point];
            }
            for (std::size_t index = 0; index < images.size(); ++index) {
                images[index].camera.intrinsics = oldIntrinsics[index];
            }
            damping *= 10.0;
            if (damping > 1e12) {
                break;
            }
        }
    }
    result.ok = true;
    result.finalCost = cost;
    result.meanReprojectionError = meanError;
    const BaResult stats = reprojectionStats(images, points, observations);
    result.medianReprojectionError = stats.medianReprojectionError;
    return result;
}


namespace {

constexpr double kGuardCapPx = 5.0;
constexpr std::size_t kGuardMinTrainViews = 2;

struct GuardFoldResult {
    double centeredMean = kGuardCapPx;
    double ppMean = kGuardCapPx;
    bool centeredFitOk = false;
    bool ppFitOk = false;
    std::size_t evalN = 0;
    std::size_t unsupportedN = 0;
    bool eligible = false;
    bool accept = false;
};

GuardFoldResult guardFold(const std::vector<SfmImage>& images, const std::vector<SfmPoint>& points,
                          const std::vector<BaObservation>& train,
                          const std::vector<BaObservation>& eval, bool refineK2)
{
    std::unordered_map<std::size_t, std::unordered_set<std::size_t>> trainViews;
    for (const BaObservation& o : train) {
        trainViews[o.pointIndex].insert(o.imageIndex);
    }
    GuardFoldResult rep;
    rep.evalN = eval.size();
    for (int arm = 0; arm < 2; ++arm) {
        std::vector<SfmImage> imgs = images; // fresh copies per arm/fold: the mutating BA
        std::vector<SfmPoint> pts = points;  // never sees shared state
        BaOptions options;
        options.refineSharedIntrinsics = true;
        options.refineSharedK2 = refineK2;
        options.refineSharedPrincipalPoint = arm == 1;
        options.refinePoses = true;
        options.refinePoints = true;
        options.maxIterations = 400;
        const BaResult fit = bundleAdjust(imgs, pts, train, options);
        double sum = 0.0;
        std::size_t unsup = 0;
        for (const BaObservation& e : eval) {
            const auto it = trainViews.find(e.pointIndex);
            const bool supported = it != trainViews.end() && it->second.size() >= kGuardMinTrainViews;
            double r = kGuardCapPx; // missing/unsupported/invalid prediction penalty
            if (supported) {
                const ProjectedPoint pr = project(imgs[e.imageIndex].camera, pts[e.pointIndex].position);
                if (pr.valid) {
                    r = std::min(kGuardCapPx, std::hypot(pr.u - e.pixel.x, pr.v - e.pixel.y));
                }
            } else {
                ++unsup;
            }
            sum += r;
        }
        const double mean = eval.empty() ? kGuardCapPx : sum / static_cast<double>(eval.size());
        if (arm == 0) {
            rep.centeredMean = mean;
            rep.centeredFitOk = fit.ok;
        } else {
            rep.ppMean = mean;
            rep.ppFitOk = fit.ok;
            rep.unsupportedN = unsup;
        }
    }
    rep.eligible = rep.centeredFitOk && rep.ppFitOk && !eval.empty(); // NEVER accept if either fit failed
    rep.accept = rep.eligible && rep.ppMean < rep.centeredMean;
    return rep;
}

} // namespace

GuardReport guardPrincipalPoint(const std::vector<SfmImage>& images,
                                const std::vector<SfmPoint>& points,
                                const std::vector<BaObservation>& observations, bool refineK2)
{
    GuardReport report;
    std::vector<BaObservation> eval[2], train[2];
    for (const BaObservation& o : observations) {
        const std::uint64_t h = (o.pointIndex * 2654435761ull) ^ (o.imageIndex * 40503ull) ^
                                (static_cast<std::uint64_t>(o.pixel.x * 1024.0) * 97ull) ^
                                (static_cast<std::uint64_t>(o.pixel.y * 1024.0) * 193ull);
        const std::size_t m = static_cast<std::size_t>(h % 10);
        if (m == 0) eval[0].push_back(o); else train[0].push_back(o); // train0 omits ONLY eval0
        if (m == 5) eval[1].push_back(o); else train[1].push_back(o); // train1 omits ONLY eval1
    }
    const GuardFoldResult f0 = guardFold(images, points, train[0], eval[0], refineK2);
    const GuardFoldResult f1 = guardFold(images, points, train[1], eval[1], refineK2);
    // Fold-order invariance: recompute in reverse order; with fresh per-arm state the
    // numbers must be bit-identical, proving no cross-fold contamination.
    const GuardFoldResult r1 = guardFold(images, points, train[1], eval[1], refineK2);
    const GuardFoldResult r0 = guardFold(images, points, train[0], eval[0], refineK2);
    report.foldEligible[0] = f0.eligible;
    report.foldEligible[1] = f1.eligible;
    report.fitOk[0][0] = f0.centeredFitOk;
    report.fitOk[0][1] = f0.ppFitOk;
    report.fitOk[1][0] = f1.centeredFitOk;
    report.fitOk[1][1] = f1.ppFitOk;
    report.centeredMean[0] = f0.centeredMean;
    report.ppMean[0] = f0.ppMean;
    report.centeredMean[1] = f1.centeredMean;
    report.ppMean[1] = f1.ppMean;
    report.evalN[0] = f0.evalN;
    report.evalN[1] = f1.evalN;
    report.unsupportedN[0] = f0.unsupportedN;
    report.unsupportedN[1] = f1.unsupportedN;
    report.orderInvariant = f0.accept == r0.accept && f1.accept == r1.accept &&
                            f0.ppMean == r0.ppMean && f1.ppMean == r1.ppMean &&
                            f0.centeredMean == r0.centeredMean && f1.centeredMean == r1.centeredMean;
    report.accept = f0.accept && f1.accept && report.orderInvariant;
    return report;
}

} // namespace arcmesh::sfm

