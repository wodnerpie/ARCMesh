#include "sfm/camera_qualification.h"

#include "geometry/camera.h"
#include "geometry/math.h"
#include "sfm/linalg.h"
#include "sfm/solve.h"
#include "sfm/two_view.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <utility>

namespace arcmesh::sfm {
namespace {

constexpr double kPi = 3.14159265358979323846;

[[nodiscard]] std::uint64_t stableNameHash(const std::string& name)
{
    std::uint64_t hash = 1469598103934665603ull;
    for (const unsigned char byte : name) {
        hash ^= byte;
        hash *= 1099511628211ull;
    }
    return hash;
}

[[nodiscard]] double median(std::vector<double> values)
{
    if (values.empty()) {
        return 0.0;
    }
    const std::size_t middle = values.size() / 2;
    std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(middle),
                     values.end());
    const double upper = values[middle];
    if (values.size() % 2 != 0) {
        return upper;
    }
    std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(middle - 1),
                     values.begin() + static_cast<std::ptrdiff_t>(middle));
    return 0.5 * (values[middle - 1] + upper);
}

[[nodiscard]] double percentile(const std::vector<double>& sorted, double fraction)
{
    if (sorted.empty()) {
        return 0.0;
    }
    const std::size_t index = static_cast<std::size_t>(
        fraction * static_cast<double>(sorted.size() - 1));
    return sorted[std::min(index, sorted.size() - 1)];
}

[[nodiscard]] double rotationErrorDegrees(const Mat3& first, const Mat3& second)
{
    const Mat3 relative = first * transpose(second);
    const double trace = relative.at(0, 0) + relative.at(1, 1) + relative.at(2, 2);
    const double cosine = std::clamp((trace - 1.0) * 0.5, -1.0, 1.0);
    return std::acos(cosine) * 180.0 / kPi;
}

[[nodiscard]] double triangulationAngleDegrees(const Vec3& world, const Vec3& firstCenter,
                                               const Vec3& secondCenter)
{
    const Vec3 firstRay = normalized(world - firstCenter);
    const Vec3 secondRay = normalized(world - secondCenter);
    const double cosine = std::clamp(dot(firstRay, secondRay), -1.0, 1.0);
    return std::acos(cosine) * 180.0 / kPi;
}

[[nodiscard]] double sceneDiameter(const QualificationModel& model)
{
    double diameter = 0.0;
    for (std::size_t first = 0; first < model.cameras.size(); ++first) {
        if (!model.cameras[first].registered) {
            continue;
        }
        const Vec3 firstCenter = model.cameras[first].camera.worldToCamera.center();
        for (std::size_t second = first + 1; second < model.cameras.size(); ++second) {
            if (!model.cameras[second].registered) {
                continue;
            }
            const Vec3 secondCenter = model.cameras[second].camera.worldToCamera.center();
            diameter = std::max(diameter, norm(firstCenter - secondCenter));
        }
    }
    return diameter;
}

[[nodiscard]] double pointSpreadRatio(const std::vector<Vec3>& points)
{
    if (points.size() < 3) {
        return 0.0;
    }
    Vec3 minimum = points.front();
    Vec3 maximum = points.front();
    for (const Vec3& point : points) {
        minimum.x = std::min(minimum.x, point.x);
        minimum.y = std::min(minimum.y, point.y);
        minimum.z = std::min(minimum.z, point.z);
        maximum.x = std::max(maximum.x, point.x);
        maximum.y = std::max(maximum.y, point.y);
        maximum.z = std::max(maximum.z, point.z);
    }
    const Vec3 extent = maximum - minimum;
    const double largest = std::max({extent.x, extent.y, extent.z});
    const double smallest = std::min({extent.x, extent.y, extent.z});
    return largest > 1e-12 ? smallest / largest : 0.0;
}

// Multi-view DLT over the training observations only. The held-out observation is never
// in the input, so the structure is genuinely disjoint from the camera being predicted.
[[nodiscard]] bool triangulateTrainingViews(
    const QualificationModel& model,
    const std::vector<const QualificationObservation*>& observations, Vec3& world)
{
    if (observations.size() < 2) {
        return false;
    }
    std::vector<std::vector<double>> normal(4, std::vector<double>(4, 0.0));
    std::size_t used = 0;
    for (const QualificationObservation* observation : observations) {
        const Camera& camera = model.cameras[observation->imageIndex].camera;
        const Intrinsics& intrinsics = camera.intrinsics;
        const Mat3& rotation = camera.worldToCamera.rotation;
        const Vec3& translation = camera.worldToCamera.translation;
        // DLT is a pinhole solve. Undistort the observed pixel first so a radial model
        // contributes ideal pinhole coordinates, not a distorted ray; the held-out
        // projection below still uses the full radial projector.
        const double distortedX =
            (observation->pixel.x - intrinsics.cx) / intrinsics.fx;
        const double distortedY =
            (observation->pixel.y - intrinsics.cy) / intrinsics.fy;
        bool undistorted = false;
        const Vec2 normalized =
            undistortNormalized(intrinsics, {distortedX, distortedY}, undistorted);
        if (!undistorted) {
            continue;
        }
        const double idealU = intrinsics.fx * normalized.x + intrinsics.cx;
        const double idealV = intrinsics.fy * normalized.y + intrinsics.cy;
        double projection[3][4];
        for (std::size_t column = 0; column < 3; ++column) {
            projection[0][column] =
                intrinsics.fx * rotation.at(0, column) +
                intrinsics.cx * rotation.at(2, column);
            projection[1][column] =
                intrinsics.fy * rotation.at(1, column) +
                intrinsics.cy * rotation.at(2, column);
            projection[2][column] = rotation.at(2, column);
        }
        projection[0][3] = intrinsics.fx * translation.x +
                           intrinsics.cx * translation.z;
        projection[1][3] = intrinsics.fy * translation.y +
                           intrinsics.cy * translation.z;
        projection[2][3] = translation.z;
        double rows[2][4];
        for (std::size_t column = 0; column < 4; ++column) {
            rows[0][column] = idealU * projection[2][column] - projection[0][column];
            rows[1][column] = idealV * projection[2][column] - projection[1][column];
        }
        for (std::size_t first = 0; first < 4; ++first) {
            for (std::size_t second = 0; second < 4; ++second) {
                normal[first][second] +=
                    rows[0][first] * rows[0][second] +
                    rows[1][first] * rows[1][second];
            }
        }
        ++used;
    }
    if (used < 2) {
        return false;
    }
    std::vector<double> direction;
    if (!smallestEigenvector(normal, direction) || std::fabs(direction[3]) < 1e-12) {
        return false;
    }
    world = {direction[0] / direction[3], direction[1] / direction[3],
             direction[2] / direction[3]};
    return isFinite(world);
}

[[nodiscard]] std::vector<std::size_t> selectFoldCameras(
    const QualificationModel& model, int maximumFolds)
{
    std::vector<std::size_t> registered;
    for (std::size_t index = 0; index < model.cameras.size(); ++index) {
        if (model.cameras[index].registered) {
            registered.push_back(index);
        }
    }
    std::sort(registered.begin(), registered.end(), [&](std::size_t first, std::size_t second) {
        const std::uint64_t firstHash = stableNameHash(model.cameras[first].name);
        const std::uint64_t secondHash = stableNameHash(model.cameras[second].name);
        if (firstHash != secondHash) {
            return firstHash < secondHash;
        }
        if (model.cameras[first].name != model.cameras[second].name) {
            return model.cameras[first].name < model.cameras[second].name;
        }
        return first < second;
    });
    if (maximumFolds <= 0 || registered.size() <= static_cast<std::size_t>(maximumFolds)) {
        return registered;
    }
    std::vector<std::size_t> selected;
    selected.reserve(static_cast<std::size_t>(maximumFolds));
    for (int fold = 0; fold < maximumFolds; ++fold) {
        const std::size_t position =
            maximumFolds > 1
                ? static_cast<std::size_t>(
                      static_cast<double>(fold) *
                      static_cast<double>(registered.size() - 1) /
                      static_cast<double>(maximumFolds - 1))
                : 0;
        const std::size_t camera = registered[position];
        if (selected.empty() || selected.back() != camera) {
            selected.push_back(camera);
        }
    }
    return selected;
}

[[nodiscard]] std::vector<std::size_t> poseSubsample(std::size_t count, int maximumPoints)
{
    std::vector<std::size_t> indices;
    if (count == 0) {
        return indices;
    }
    const std::size_t limit = maximumPoints > 0
                                  ? std::min<std::size_t>(count, static_cast<std::size_t>(maximumPoints))
                                  : count;
    indices.reserve(limit);
    if (limit >= count) {
        for (std::size_t index = 0; index < count; ++index) {
            indices.push_back(index);
        }
        return indices;
    }
    const double stride = static_cast<double>(count) / static_cast<double>(limit);
    for (std::size_t index = 0; index < limit; ++index) {
        const std::size_t position =
            std::min(count - 1, static_cast<std::size_t>(static_cast<double>(index) * stride));
        if (indices.empty() || indices.back() != position) {
            indices.push_back(position);
        }
    }
    return indices;
}

// Uses the model's own 3D point when available, otherwise a multi-view DLT over the
// registered observations, then the widest-baseline two-view pair as a bounded fallback.
[[nodiscard]] bool trackWorldPoint(const QualificationModel& model,
                                   const QualificationTrack& track, Vec3& world)
{
    if (track.hasPosition && isFinite(track.position)) {
        world = track.position;
        return true;
    }
    std::vector<const QualificationObservation*> observations;
    observations.reserve(track.observations.size());
    for (const QualificationObservation& observation : track.observations) {
        if (observation.imageIndex < model.cameras.size() &&
            model.cameras[observation.imageIndex].registered) {
            observations.push_back(&observation);
        }
    }
    if (observations.size() < 2) {
        return false;
    }
    if (triangulateTrainingViews(model, observations, world) && isFinite(world)) {
        return true;
    }
    std::size_t bestFirst = 0;
    std::size_t bestSecond = 0;
    double bestBaseline = 0.0;
    for (std::size_t first = 0; first < observations.size(); ++first) {
        const Vec3 firstCenter =
            model.cameras[observations[first]->imageIndex].camera.worldToCamera.center();
        for (std::size_t second = first + 1; second < observations.size(); ++second) {
            const Vec3 secondCenter =
                model.cameras[observations[second]->imageIndex].camera.worldToCamera.center();
            const double baseline = norm(firstCenter - secondCenter);
            if (baseline > bestBaseline) {
                bestBaseline = baseline;
                bestFirst = first;
                bestSecond = second;
            }
        }
    }
    if (bestBaseline <= 1e-12) {
        return false;
    }
    const Camera& firstCamera = model.cameras[observations[bestFirst]->imageIndex].camera;
    const Camera& secondCamera = model.cameras[observations[bestSecond]->imageIndex].camera;
    return triangulatePoint(firstCamera.intrinsics, firstCamera.worldToCamera,
                            secondCamera.intrinsics, secondCamera.worldToCamera,
                            observations[bestFirst]->pixel, observations[bestSecond]->pixel,
                            world) &&
           isFinite(world);
}

// Warps a first-camera pixel into the second camera using the model's relative rotation and
// both intrinsics only, then measures the pixel residual to the second observation. A
// pure-rotation pair has a small residual regardless of the model's translation gauge; a
// genuinely translating pair leaves a larger residual.
[[nodiscard]] Vec3 cameraForwardAxis(const Camera& camera)
{
    return transpose(camera.worldToCamera.rotation) * Vec3{0.0, 0.0, 1.0};
}

[[nodiscard]] double cameraDirectionSeparationDeg(const Camera& first, const Camera& second)
{
    const double cosine =
        std::clamp(dot(cameraForwardAxis(first), cameraForwardAxis(second)), -1.0, 1.0);
    return std::acos(cosine) * 180.0 / kPi;
}

// The correlation rule used by both the legacy leave-one-out abstention and the new
// grouped-fold buffer: a camera is not independent evidence when it is either too close
// in centre (no baseline) or too similar in view direction (the prediction is mostly a
// rotation copy). The rule is intentionally an OR, matching the frozen W24 gate.
[[nodiscard]] bool nearDuplicateCamera(const Camera& first, const Camera& second,
                                       double diameter, double centerSeparationRel,
                                       double directionSeparationDeg)
{
    if (diameter <= 1e-12) {
        return true;
    }
    const double centerSeparation =
        norm(first.worldToCamera.center() - second.worldToCamera.center()) / diameter;
    if (centerSeparation < centerSeparationRel) {
        return true;
    }
    return cameraDirectionSeparationDeg(first, second) < directionSeparationDeg;
}

struct CameraGroup {
    std::vector<std::size_t> members;
};

// Sort registered cameras by a deterministic angle around their centre plane. The
// largest angular gap is used as the seam so a cluster straddling the seam (for example
// around azimuth zero) remains contiguous. Degenerate centre distributions fall back to
// the stable name-hash order.
[[maybe_unused]] [[nodiscard]] std::vector<std::size_t> geometricCameraOrder(
    const QualificationModel& model, const std::vector<std::size_t>& registered)
{
    std::vector<std::size_t> ordered = registered;
    if (ordered.size() < 3) {
        return ordered;
    }
    Vec3 centroid{0.0, 0.0, 0.0};
    for (const std::size_t index : ordered) {
        centroid = centroid + model.cameras[index].camera.worldToCamera.center();
    }
    centroid = centroid * (1.0 / static_cast<double>(ordered.size()));
    std::vector<std::vector<double>> covariance(3, std::vector<double>(3, 0.0));
    for (const std::size_t index : ordered) {
        const Vec3 delta =
            model.cameras[index].camera.worldToCamera.center() - centroid;
        const double values[3] = {delta.x, delta.y, delta.z};
        for (int row = 0; row < 3; ++row) {
            for (int column = 0; column < 3; ++column) {
                covariance[static_cast<std::size_t>(row)]
                          [static_cast<std::size_t>(column)] +=
                    values[row] * values[column];
            }
        }
    }
    std::vector<std::vector<double>> eigenvectors;
    const std::vector<double> eigenvalues = jacobiEigen(covariance, eigenvectors);
    if (eigenvalues.size() != 3 || !(eigenvalues[2] > 1e-12) ||
        eigenvectors.size() != 3 || eigenvectors[0].size() != 3) {
        return ordered;
    }
    const Vec3 axisU{eigenvectors[2][0], eigenvectors[2][1], eigenvectors[2][2]};
    const Vec3 axisV{eigenvectors[1][0], eigenvectors[1][1], eigenvectors[1][2]};
    std::vector<std::pair<double, std::size_t>> angles;
    angles.reserve(ordered.size());
    for (const std::size_t index : ordered) {
        const Vec3 delta =
            model.cameras[index].camera.worldToCamera.center() - centroid;
        angles.emplace_back(std::atan2(dot(delta, axisV), dot(delta, axisU)), index);
    }
    std::sort(angles.begin(), angles.end(), [](const auto& first, const auto& second) {
        if (first.first != second.first) {
            return first.first < second.first;
        }
        return first.second < second.second;
    });
    // Rotate the circular order so the largest angular gap is the seam.
    std::size_t seam = 0;
    double largestGap = -1.0;
    for (std::size_t position = 0; position < angles.size(); ++position) {
        const double next =
            position + 1 < angles.size() ? angles[position + 1].first
                                         : angles.front().first + 2.0 * kPi;
        const double gap = next - angles[position].first;
        if (gap > largestGap) {
            largestGap = gap;
            seam = (position + 1) % angles.size();
        }
    }
    ordered.clear();
    ordered.reserve(angles.size());
    for (std::size_t offset = 0; offset < angles.size(); ++offset) {
        ordered.push_back(angles[(seam + offset) % angles.size()].second);
    }
    return ordered;
}

// Near-duplicate groups are cliques under the same centre/direction correlation relation
// used by the legacy abstention. A greedy deterministic clique keeps every pair inside the
// group inside both correlation radii, so the group cannot chain across a long arc. The
// training buffer below is stronger still: it removes every camera within the radius of
// ANY group member, including correlated views that did not fit in the clique.
[[nodiscard]] std::vector<CameraGroup> buildCameraGroups(
    const QualificationModel& model, const std::vector<std::size_t>& registered,
    double diameter, double centerSeparationRel, double directionSeparationDeg)
{
    const std::vector<std::size_t> ordered = selectFoldCameras(model, 0);
    std::vector<char> assigned(model.cameras.size(), 0);
    std::vector<CameraGroup> groups;
    for (const std::size_t seed : ordered) {
        if (assigned[seed] != 0) {
            continue;
        }
        CameraGroup group;
        group.members.push_back(seed);
        assigned[seed] = 1;
        bool added = true;
        while (added) {
            added = false;
            for (const std::size_t candidate : ordered) {
                if (assigned[candidate] != 0) {
                    continue;
                }
                bool nearAll = true;
                for (const std::size_t member : group.members) {
                    if (!nearDuplicateCamera(model.cameras[member].camera,
                                             model.cameras[candidate].camera,
                                             diameter, centerSeparationRel,
                                             directionSeparationDeg)) {
                        nearAll = false;
                        break;
                    }
                }
                if (nearAll) {
                    group.members.push_back(candidate);
                    assigned[candidate] = 1;
                    added = true;
                }
            }
        }
        groups.push_back(std::move(group));
    }
    return groups;
}

[[nodiscard]] std::vector<std::size_t> subsamplePositions(std::size_t count, int maximum)
{
    std::vector<std::size_t> selected;
    if (count == 0) {
        return selected;
    }
    const std::size_t limit =
        maximum > 0 ? std::min<std::size_t>(count, static_cast<std::size_t>(maximum))
                    : count;
    selected.reserve(limit);
    if (limit >= count) {
        for (std::size_t index = 0; index < count; ++index) {
            selected.push_back(index);
        }
        return selected;
    }
    for (std::size_t index = 0; index < limit; ++index) {
        const std::size_t position =
            limit > 1 ? static_cast<std::size_t>(
                            static_cast<double>(index) *
                            static_cast<double>(count - 1) /
                            static_cast<double>(limit - 1))
                      : 0;
        if (selected.empty() || selected.back() != position) {
            selected.push_back(position);
        }
    }
    return selected;
}

[[nodiscard]] double cappedPoseCost(const Rigid3& pose, const Intrinsics& intrinsics,
                                    const std::vector<Vec3>& points,
                                    const std::vector<Vec2>& pixels, double capPx)
{
    if (points.empty() || points.size() != pixels.size()) {
        return capPx;
    }
    Camera camera;
    camera.intrinsics = intrinsics;
    camera.worldToCamera = pose;
    double sum = 0.0;
    for (std::size_t index = 0; index < points.size(); ++index) {
        const ProjectedPoint projected = project(camera, points[index]);
        double error = capPx;
        if (projected.valid) {
            error = std::hypot(projected.u - pixels[index].x,
                               projected.v - pixels[index].y);
        }
        sum += std::min(capPx, error);
    }
    return sum / static_cast<double>(points.size());
}

struct PoseRefitResult {
    bool scored = false;
    std::string reason;
    std::string mode;
    int points = 0;
    int inliers = 0;
    double inlierFraction = 0.0;
    double reprojectionPx = 0.0;
    double rotationErrorDeg = 0.0;
    double centerErrorRel = 0.0;
    bool plainScored = false;
    int plainInliers = 0;
    double plainInlierFraction = 0.0;
    double plainReprojectionPx = 0.0;
    double plainRotationErrorDeg = 0.0;
    double plainCenterErrorRel = 0.0;
    double candidateCostPx = 0.0;
    double refitCostPx = 0.0;
    double costImprovementPx = 0.0;
    double costImprovementFraction = 0.0;
    bool costFails = false;
};

// Bounded held-out pose re-fit. The plain RANSAC resection is retained as a diagnostic;
// the guard uses the same signed-depth LO-RANSAC path as --pnp-local, and also compares
// the candidate camera's capped reprojection cost with the best independent re-fit. A
// pose-angle disagreement is only a proven camera error when the re-fit explains the
// held-out pixels materially better.
[[nodiscard]] PoseRefitResult refitHeldOutPose(
    const Camera& heldCamera, const std::vector<Vec3>& posePoints,
    const std::vector<Vec2>& posePixels, double diameter,
    const CameraQualificationOptions& options)
{
    PoseRefitResult result;
    if (posePoints.size() < 6 || posePixels.size() != posePoints.size()) {
        result.reason = "abstain: too few points for a held-out pose re-fit";
        return result;
    }
    Intrinsics pnpIntrinsics = heldCamera.intrinsics;
    pnpIntrinsics.model = CameraModel::pinhole;
    pnpIntrinsics.k1 = 0.0;
    pnpIntrinsics.k2 = 0.0;
    pnpIntrinsics.p1 = 0.0;
    pnpIntrinsics.p2 = 0.0;
    pnpIntrinsics.k3 = 0.0;
    std::vector<Vec3> samplePoints;
    std::vector<Vec2> samplePixels;
    samplePoints.reserve(posePoints.size());
    samplePixels.reserve(posePixels.size());
    for (std::size_t index = 0; index < posePoints.size(); ++index) {
        bool undistorted = false;
        const Vec2 normalized = undistortNormalized(
            heldCamera.intrinsics,
            {(posePixels[index].x - heldCamera.intrinsics.cx) / heldCamera.intrinsics.fx,
             (posePixels[index].y - heldCamera.intrinsics.cy) / heldCamera.intrinsics.fy},
            undistorted);
        if (!undistorted) {
            continue;
        }
        samplePoints.push_back(posePoints[index]);
        samplePixels.push_back(
            {pnpIntrinsics.fx * normalized.x + pnpIntrinsics.cx,
             pnpIntrinsics.fy * normalized.y + pnpIntrinsics.cy});
    }
    if (samplePoints.size() < 6) {
        result.reason = "abstain: too few undistorted points for a held-out pose re-fit";
        return result;
    }
    // Normalize the 3D structure for the DLT. The recovery below maps the normalized
    // pose back to the model frame.
    Vec3 centroid{0.0, 0.0, 0.0};
    for (const Vec3& point : samplePoints) {
        centroid = centroid + point;
    }
    centroid = centroid * (1.0 / static_cast<double>(samplePoints.size()));
    double structureScale = 0.0;
    for (const Vec3& point : samplePoints) {
        structureScale = std::max(structureScale, norm(point - centroid));
    }
    if (structureScale <= 1e-12) {
        result.reason = "abstain: degenerate held-out structure scale";
        return result;
    }
    std::vector<Vec3> normalizedPoints;
    normalizedPoints.reserve(samplePoints.size());
    for (const Vec3& point : samplePoints) {
        normalizedPoints.push_back((point - centroid) * (1.0 / structureScale));
    }
    PnpOptions pnpOptions;
    pnpOptions.maxRansacIterations = options.poseRansacIterations;
    pnpOptions.inlierPixelThreshold = options.poseInlierPixelThreshold;
    pnpOptions.minimumInliers =
        std::min(options.poseMinimumInliers,
                 std::max(6, static_cast<int>(normalizedPoints.size())));
    pnpOptions.localOptimization = options.poseLocalOptimization;
    const PnpResult robust = solvePnP(pnpIntrinsics, normalizedPoints, samplePixels,
                                      pnpOptions);
    PnpResult plain;
    if (options.poseDiagnosePlainRefit || !options.poseLocalOptimization) {
        PnpOptions plainOptions = pnpOptions;
        plainOptions.localOptimization = false;
        plain = solvePnP(pnpIntrinsics, normalizedPoints, samplePixels, plainOptions);
    } else {
        plain = robust;
    }

    Rigid3 candidateNormalized;
    candidateNormalized.rotation = heldCamera.worldToCamera.rotation;
    candidateNormalized.translation =
        (heldCamera.worldToCamera.rotation * centroid +
         heldCamera.worldToCamera.translation) *
        (1.0 / structureScale);
    result.candidateCostPx = cappedPoseCost(candidateNormalized, pnpIntrinsics,
                                            normalizedPoints, samplePixels,
                                            options.capPx);

    bool haveBest = false;
    Rigid3 bestPose;
    PnpResult bestResult;
    double bestCost = 0.0;
    std::string bestMode;
    const auto consider = [&](const PnpResult& pnp, const char* mode) {
        if (!pnp.ok) {
            return;
        }
        const double cost = cappedPoseCost(pnp.pose, pnpIntrinsics, normalizedPoints,
                                           samplePixels, options.capPx);
        if (!haveBest || cost < bestCost) {
            haveBest = true;
            bestPose = pnp.pose;
            bestResult = pnp;
            bestCost = cost;
            bestMode = mode;
        }
    };
    consider(plain, "plain");
    if (options.poseLocalOptimization) {
        consider(robust, "lo-ransac");
    }
    if (!haveBest) {
        result.reason = "abstain: held-out pose re-fit failed (" + robust.rejection + ")";
        return result;
    }
    result.scored = true;
    result.mode = bestMode;
    result.points = static_cast<int>(normalizedPoints.size());
    result.inliers = static_cast<int>(
        std::count(bestResult.inliers.begin(), bestResult.inliers.end(), 1));
    result.inlierFraction =
        static_cast<double>(result.inliers) / static_cast<double>(result.points);
    result.reprojectionPx = bestResult.meanReprojectionError;
    result.refitCostPx = bestCost;
    result.costImprovementPx = result.candidateCostPx - bestCost;
    result.costImprovementFraction =
        result.candidateCostPx > 1e-12
            ? result.costImprovementPx / result.candidateCostPx
            : 0.0;
    const bool costPolicy =
        options.poseRefitCostImprovementPx > 0.0 ||
        options.poseRefitCostImprovementFraction > 0.0;
    result.costFails =
        !costPolicy ||
        (result.costImprovementPx > 0.0 &&
         result.costImprovementPx + 1e-12 >= options.poseRefitCostImprovementPx &&
         result.costImprovementFraction + 1e-12 >=
             options.poseRefitCostImprovementFraction);
    result.rotationErrorDeg = rotationErrorDegrees(
        bestPose.rotation, heldCamera.worldToCamera.rotation);
    Rigid3 bestOriginal = bestPose;
    bestOriginal.translation =
        bestPose.translation * structureScale - bestPose.rotation * centroid;
    result.centerErrorRel =
        norm(bestOriginal.center() - heldCamera.worldToCamera.center()) / diameter;
    if (options.poseDiagnosePlainRefit) {
        if (plain.ok) {
            result.plainScored = true;
            result.plainInliers = static_cast<int>(
                std::count(plain.inliers.begin(), plain.inliers.end(), 1));
            result.plainInlierFraction =
                static_cast<double>(result.plainInliers) /
                static_cast<double>(normalizedPoints.size());
            result.plainReprojectionPx = plain.meanReprojectionError;
            result.plainRotationErrorDeg = rotationErrorDegrees(
                plain.pose.rotation, heldCamera.worldToCamera.rotation);
            Rigid3 plainOriginal = plain.pose;
            plainOriginal.translation =
                plain.pose.translation * structureScale - plain.pose.rotation * centroid;
            result.plainCenterErrorRel =
                norm(plainOriginal.center() - heldCamera.worldToCamera.center()) / diameter;
        }
    }
    return result;
}

[[nodiscard]] bool rotationWarpResidual(const Camera& first, const Camera& second,
                                        const Vec2& firstPixel, const Vec2& secondPixel,
                                        double& residual)
{
    bool firstOk = false;
    bool secondOk = false;
    const Vec2 firstNormalized = undistortNormalized(
        first.intrinsics,
        {(firstPixel.x - first.intrinsics.cx) / first.intrinsics.fx,
         (firstPixel.y - first.intrinsics.cy) / first.intrinsics.fy},
        firstOk);
    const Vec2 secondNormalized = undistortNormalized(
        second.intrinsics,
        {(secondPixel.x - second.intrinsics.cx) / second.intrinsics.fx,
         (secondPixel.y - second.intrinsics.cy) / second.intrinsics.fy},
        secondOk);
    if (!firstOk || !secondOk) {
        return false;
    }
    const Vec3 firstRay{firstNormalized.x, firstNormalized.y, 1.0};
    const Vec3 secondRay =
        second.worldToCamera.rotation *
        (transpose(first.worldToCamera.rotation) * firstRay);
    if (!(secondRay.z > minimumCameraDepth)) {
        return false;
    }
    const double predictedU =
        second.intrinsics.fx * secondRay.x / secondRay.z + second.intrinsics.cx;
    const double predictedV =
        second.intrinsics.fy * secondRay.y / secondRay.z + second.intrinsics.cy;
    residual = std::hypot(predictedU - secondPixel.x, predictedV - secondPixel.y);
    return std::isfinite(residual);
}

// Scores one held-out set (one camera in the legacy mode, a whole near-duplicate cluster
// in grouped mode). Structure is triangulated only from trainingMask cameras; bufferMask
// cameras are charged as unavailable even if they observe the track, so a correlated view
// can never leak into training.
void evaluateHeldOutSet(const QualificationModel& model,
                        const std::vector<std::size_t>& heldOut,
                        const std::vector<char>& trainingMask,
                        const std::vector<char>& bufferMask,
                        double diameter,
                        bool grouped,
                        int groupIndex,
                        const CameraQualificationOptions& options,
                        CameraQualificationFold& fold)
{
    const std::size_t cameraCount = model.cameras.size();
    std::vector<char> heldOutMask(cameraCount, 0);
    for (const std::size_t index : heldOut) {
        if (index < cameraCount) {
            heldOutMask[index] = 1;
        }
    }
    fold.grouped = grouped;
    fold.groupIndex = groupIndex;
    fold.heldOutCameras = heldOut;
    fold.heldOutCamera = heldOut.empty() ? 0 : heldOut.front();
    fold.memberNames.clear();
    for (const std::size_t index : heldOut) {
        fold.memberNames.push_back(model.cameras[index].name);
    }
    fold.trainingCameras = 0;
    fold.bufferedCameras = 0;
    for (std::size_t index = 0; index < cameraCount; ++index) {
        if (!model.cameras[index].registered) {
            continue;
        }
        if (trainingMask[index] != 0) {
            ++fold.trainingCameras;
        }
        if (bufferMask[index] != 0) {
            ++fold.bufferedCameras;
        }
    }
    fold.groupSpanDirectionDeg = 0.0;
    for (std::size_t first = 0; first < heldOut.size(); ++first) {
        for (std::size_t second = first + 1; second < heldOut.size(); ++second) {
            fold.groupSpanDirectionDeg = std::max(
                fold.groupSpanDirectionDeg,
                cameraDirectionSeparationDeg(model.cameras[heldOut[first]].camera,
                                             model.cameras[heldOut[second]].camera));
        }
    }
    fold.minimumTrainingDirectionSeparationDeg = 180.0;
    fold.minimumTrainingCenterSeparationRel = std::numeric_limits<double>::max();
    bool anyTraining = false;
    for (std::size_t index = 0; index < cameraCount; ++index) {
        if (!model.cameras[index].registered || trainingMask[index] == 0) {
            continue;
        }
        anyTraining = true;
        for (const std::size_t held : heldOut) {
            fold.minimumTrainingDirectionSeparationDeg = std::min(
                fold.minimumTrainingDirectionSeparationDeg,
                cameraDirectionSeparationDeg(model.cameras[index].camera,
                                             model.cameras[held].camera));
            fold.minimumTrainingCenterSeparationRel = std::min(
                fold.minimumTrainingCenterSeparationRel,
                norm(model.cameras[index].camera.worldToCamera.center() -
                     model.cameras[held].camera.worldToCamera.center()) /
                    diameter);
        }
    }
    if (!anyTraining) {
        fold.minimumTrainingDirectionSeparationDeg = 0.0;
        fold.minimumTrainingCenterSeparationRel = 0.0;
    }

    std::vector<std::vector<double>> errors(cameraCount);
    std::vector<std::vector<Vec3>> posePoints(cameraCount);
    std::vector<std::vector<Vec2>> posePixels(cameraCount);
    std::vector<int> expected(cameraCount, 0);
    std::vector<int> missing(cameraCount, 0);
    std::vector<double> angles;
    for (const QualificationTrack& track : model.tracks) {
        std::vector<const QualificationObservation*> heldObservations;
        std::vector<const QualificationObservation*> trainingObservations;
        for (const QualificationObservation& observation : track.observations) {
            if (observation.imageIndex >= cameraCount) {
                continue;
            }
            if (heldOutMask[observation.imageIndex] != 0) {
                heldObservations.push_back(&observation);
            } else if (trainingMask[observation.imageIndex] != 0) {
                trainingObservations.push_back(&observation);
            }
        }
        if (heldObservations.empty()) {
            continue;
        }
        for (const QualificationObservation* observation : heldObservations) {
            ++expected[observation->imageIndex];
        }
        if (trainingObservations.size() < 2) {
            for (const QualificationObservation* observation : heldObservations) {
                ++missing[observation->imageIndex];
            }
            continue;
        }
        Vec3 world;
        if (!triangulateTrainingViews(model, trainingObservations, world) ||
            !isFinite(world)) {
            for (const QualificationObservation* observation : heldObservations) {
                ++missing[observation->imageIndex];
            }
            continue;
        }
        std::size_t bestFirst = 0;
        std::size_t bestSecond = 1;
        double bestBaseline = -1.0;
        for (std::size_t first = 0; first < trainingObservations.size(); ++first) {
            const Vec3 firstCenter = model.cameras[trainingObservations[first]->imageIndex]
                                         .camera.worldToCamera.center();
            for (std::size_t second = first + 1; second < trainingObservations.size();
                 ++second) {
                const Vec3 secondCenter =
                    model.cameras[trainingObservations[second]->imageIndex]
                        .camera.worldToCamera.center();
                const double baseline = norm(firstCenter - secondCenter);
                if (baseline > bestBaseline) {
                    bestBaseline = baseline;
                    bestFirst = first;
                    bestSecond = second;
                }
            }
        }
        if (!(bestBaseline > 1e-12)) {
            for (const QualificationObservation* observation : heldObservations) {
                ++missing[observation->imageIndex];
            }
            continue;
        }
        const Camera& firstCamera =
            model.cameras[trainingObservations[bestFirst]->imageIndex].camera;
        const Camera& secondCamera =
            model.cameras[trainingObservations[bestSecond]->imageIndex].camera;
        if (!(firstCamera.worldToCamera.apply(world).z > minimumCameraDepth) ||
            !(secondCamera.worldToCamera.apply(world).z > minimumCameraDepth)) {
            for (const QualificationObservation* observation : heldObservations) {
                ++missing[observation->imageIndex];
            }
            continue;
        }
        const double angle = triangulationAngleDegrees(
            world, firstCamera.worldToCamera.center(),
            secondCamera.worldToCamera.center());
        bool anyProjected = false;
        for (const QualificationObservation* observation : heldObservations) {
            const std::size_t imageIndex = observation->imageIndex;
            const Camera& heldCamera = model.cameras[imageIndex].camera;
            if (!(heldCamera.worldToCamera.apply(world).z > minimumCameraDepth)) {
                ++missing[imageIndex];
                continue;
            }
            const ProjectedPoint projected = project(heldCamera, world);
            if (!projected.valid) {
                ++missing[imageIndex];
                continue;
            }
            const double error = std::hypot(projected.u - observation->pixel.x,
                                            projected.v - observation->pixel.y);
            errors[imageIndex].push_back(std::min(options.capPx, error));
            posePoints[imageIndex].push_back(world);
            posePixels[imageIndex].push_back(observation->pixel);
            anyProjected = true;
        }
        if (anyProjected) {
            angles.push_back(angle);
        }
    }

    fold.expectedTracks = 0;
    fold.missingTracks = 0;
    fold.scorableTracks = 0;
    for (std::size_t index = 0; index < cameraCount; ++index) {
        fold.expectedTracks += expected[index];
        fold.missingTracks += missing[index];
        fold.scorableTracks += static_cast<int>(errors[index].size());
    }
    fold.missingFraction =
        fold.expectedTracks > 0
            ? static_cast<double>(fold.missingTracks) /
                  static_cast<double>(fold.expectedTracks)
            : 1.0;
    if (fold.expectedTracks < options.minimumTracksPerFold) {
        fold.abstained = true;
        fold.reason = "abstain: too few tracks with a held-out observation";
        return;
    }
    if (fold.missingFraction > options.maximumMissingFraction) {
        fold.abstained = true;
        fold.reason = "abstain: too many missing training views/tracks";
        return;
    }
    if (fold.scorableTracks < options.minimumScorableTracksPerFold) {
        fold.abstained = true;
        fold.reason = "abstain: too few scorable held-out tracks";
        return;
    }
    fold.medianTriangulationAngleDeg = median(angles);
    if (fold.medianTriangulationAngleDeg <
        options.minimumMedianTriangulationAngleDeg) {
        fold.abstained = true;
        fold.reason = "abstain: ill-conditioned training triangulation";
        return;
    }

    double projectionMedianWorst = 0.0;
    double projectionP90Worst = 0.0;
    double projectionCappedMeanSum = 0.0;
    int projectedCameras = 0;
    std::vector<double> poseRotations;
    std::vector<double> poseCenters;
    std::vector<double> poseReprojections;
    int posePointsTotal = 0;
    int poseInliersTotal = 0;
    double minimumSpread = 1.0;
    for (const std::size_t held : heldOut) {
        CameraQualificationCameraFold camera;
        camera.cameraIndex = held;
        camera.name = model.cameras[held].name;
        camera.expectedTracks = expected[held];
        camera.scorableTracks = static_cast<int>(errors[held].size());
        camera.missingTracks = missing[held];
        camera.missingFraction =
            camera.expectedTracks > 0
                ? static_cast<double>(camera.missingTracks) /
                      static_cast<double>(camera.expectedTracks)
                : 1.0;
        if (camera.scorableTracks < options.minimumGroupCameraTracks) {
            camera.poseDecision =
                "abstain: too few scorable held-out tracks for this camera";
            fold.cameraResults.push_back(std::move(camera));
            continue;
        }
        std::vector<double> sortedErrors = errors[held];
        std::sort(sortedErrors.begin(), sortedErrors.end());
        camera.projectionMedianPx = percentile(sortedErrors, 0.5);
        camera.projectionP90Px = percentile(sortedErrors, 0.9);
        double errorSum = 0.0;
        for (const double value : errors[held]) {
            errorSum += value;
        }
        camera.projectionCappedMeanPx =
            errors[held].empty()
                ? 0.0
                : errorSum / static_cast<double>(errors[held].size());
        camera.projected = true;
        ++projectedCameras;
        projectionMedianWorst =
            std::max(projectionMedianWorst, camera.projectionMedianPx);
        projectionP90Worst =
            std::max(projectionP90Worst, camera.projectionP90Px);
        projectionCappedMeanSum += camera.projectionCappedMeanPx;

        if (options.requirePoseRefit) {
            if (posePoints[held].size() <
                    static_cast<std::size_t>(options.minimumGroupCameraPosePoints) ||
                posePoints[held].size() < 6) {
                camera.poseDecision =
                    "abstain: too few points for a held-out pose re-fit";
            } else {
                const PoseRefitResult refit = refitHeldOutPose(
                    model.cameras[held].camera, posePoints[held], posePixels[held],
                    diameter, options);
                camera.plainPoseScored = refit.plainScored;
                camera.plainPoseInliers = refit.plainInliers;
                camera.plainPoseInlierFraction = refit.plainInlierFraction;
                camera.plainPoseReprojectionPx = refit.plainReprojectionPx;
                camera.plainPoseRotationErrorDeg = refit.plainRotationErrorDeg;
                camera.plainPoseCenterErrorRel = refit.plainCenterErrorRel;
                camera.candidatePoseCostPx = refit.candidateCostPx;
                camera.refitPoseCostPx = refit.refitCostPx;
                camera.poseCostImprovementPx = refit.costImprovementPx;
                camera.poseCostImprovementFraction =
                    refit.costImprovementFraction;
                if (!refit.scored) {
                    camera.poseDecision = refit.reason;
                } else {
                    camera.poseScored = true;
                    camera.posePoints = refit.points;
                    camera.poseInliers = refit.inliers;
                    camera.poseInlierFraction = refit.inlierFraction;
                    camera.poseReprojectionPx = refit.reprojectionPx;
                    camera.poseRotationErrorDeg = refit.rotationErrorDeg;
                    camera.poseCenterErrorRel = refit.centerErrorRel;
                    camera.pointSpreadRatio = pointSpreadRatio(posePoints[held]);
                    if (camera.poseInlierFraction <
                        options.minimumPoseInlierFraction) {
                        camera.poseScored = false;
                        camera.poseDecision =
                            "abstain: held-out pose re-fit has weak support";
                    } else {
                        poseRotations.push_back(camera.poseRotationErrorDeg);
                        poseCenters.push_back(camera.poseCenterErrorRel);
                        poseReprojections.push_back(camera.poseReprojectionPx);
                        posePointsTotal += camera.posePoints;
                        poseInliersTotal += camera.poseInliers;
                        minimumSpread =
                            std::min(minimumSpread, camera.pointSpreadRatio);
                        const bool exceeds =
                            camera.poseRotationErrorDeg >
                                options.maximumPoseRotationMedianDeg ||
                            camera.poseCenterErrorRel >
                                options.maximumPoseCenterMedianRel;
                        if (exceeds && refit.costFails) {
                            camera.poseCostFails = true;
                            camera.poseDecision =
                                "fail: pose re-fit differs and improves held-out "
                                "cost by " +
                                std::to_string(camera.poseCostImprovementPx) +
                                " px (" +
                                std::to_string(
                                    camera.poseCostImprovementFraction * 100.0) +
                                "%)";
                        } else if (exceeds) {
                            camera.poseAmbiguous = true;
                            camera.poseDecision =
                                "ambiguous: pose re-fit differs by " +
                                std::to_string(camera.poseRotationErrorDeg) +
                                " deg but improves held-out cost by only " +
                                std::to_string(camera.poseCostImprovementPx) +
                                " px (" +
                                std::to_string(
                                    camera.poseCostImprovementFraction * 100.0) +
                                "%)";
                        } else {
                            camera.poseDecision =
                                "pass: held-out pose re-fit is within limits";
                        }
                    }
                }
            }
        } else {
            camera.poseDecision = "disabled";
        }
        fold.cameraResults.push_back(std::move(camera));
    }

    if (projectedCameras == 0) {
        fold.abstained = true;
        fold.reason = "abstain: no held-out camera produced a scorable projection";
        return;
    }
    fold.projectionMedianPx = projectionMedianWorst;
    fold.projectionP90Px = projectionP90Worst;
    fold.projectionCappedMeanPx =
        projectionCappedMeanSum / static_cast<double>(projectedCameras);
    if (!poseRotations.empty()) {
        fold.poseScored = true;
        fold.poseRotationErrorDeg =
            *std::max_element(poseRotations.begin(), poseRotations.end());
        fold.poseRotationMedianDeg = median(poseRotations);
        fold.poseCenterErrorRel =
            *std::max_element(poseCenters.begin(), poseCenters.end());
        fold.poseCenterMedianRel = median(poseCenters);
        fold.poseReprojectionPx = median(poseReprojections);
        fold.posePoints = posePointsTotal;
        fold.poseInliers = poseInliersTotal;
        fold.poseInlierFraction =
            posePointsTotal > 0
                ? static_cast<double>(poseInliersTotal) /
                      static_cast<double>(posePointsTotal)
                : 0.0;
        fold.pointSpreadRatio = minimumSpread;
        for (const CameraQualificationCameraFold& camera : fold.cameraResults) {
            if (camera.poseScored && camera.poseAmbiguous) {
                fold.poseAmbiguous = true;
                break;
            }
        }
    }
    fold.scored = true;
}

} // namespace

ModelBaselineReport evaluateModelBaseline(const QualificationModel& model,
                                          const ModelBaselineOptions& options)
{
    ModelBaselineReport report;
    report.enabled = true;
    report.minimumBaselineRatio = options.minimumBaselineRatio;
    report.minimumParallaxDeg = options.minimumParallaxDeg;
    report.minimumCoverage = options.minimumCoverage;
    report.minimumTracks = options.minimumTracks;

    std::vector<double> ratios;
    std::vector<double> angles;
    std::vector<double> allDepths;
    ratios.reserve(model.tracks.size());
    angles.reserve(model.tracks.size());
    allDepths.reserve(model.tracks.size());
    std::vector<Vec3> registeredCenters;
    registeredCenters.reserve(model.cameras.size());
    for (const QualificationCamera& camera : model.cameras) {
        if (camera.registered) {
            registeredCenters.push_back(camera.camera.worldToCamera.center());
        }
    }
    std::vector<Vec3> structurePoints;
    structurePoints.reserve(model.tracks.size());
    for (const QualificationTrack& track : model.tracks) {
        std::vector<std::size_t> observers;
        observers.reserve(track.observations.size());
        for (const QualificationObservation& observation : track.observations) {
            if (observation.imageIndex < model.cameras.size() &&
                model.cameras[observation.imageIndex].registered) {
                observers.push_back(observation.imageIndex);
            }
        }
        if (observers.size() < 2) {
            continue;
        }
        ++report.tracksConsidered;
        Vec3 world;
        if (!trackWorldPoint(model, track, world)) {
            continue;
        }
        std::vector<std::size_t> inFront;
        std::vector<double> depths;
        std::vector<Vec3> centers;
        inFront.reserve(observers.size());
        depths.reserve(observers.size());
        centers.reserve(observers.size());
        for (const std::size_t index : observers) {
            const Camera& camera = model.cameras[index].camera;
            const double depth = camera.worldToCamera.apply(world).z;
            if (depth > minimumCameraDepth) {
                inFront.push_back(index);
                depths.push_back(depth);
                centers.push_back(camera.worldToCamera.center());
                allDepths.push_back(depth);
            }
        }
        if (inFront.size() < 2) {
            continue;
        }
        double maximumRatio = 0.0;
        double maximumAngle = 0.0;
        for (std::size_t first = 0; first < inFront.size(); ++first) {
            for (std::size_t second = first + 1; second < inFront.size(); ++second) {
                const double baseline = norm(centers[first] - centers[second]);
                if (!(baseline > 1e-12)) {
                    continue;
                }
                const double depth = 0.5 * (depths[first] + depths[second]);
                if (!(depth > minimumCameraDepth)) {
                    continue;
                }
                const double ratio = baseline / depth;
                const double angle = triangulationAngleDegrees(world, centers[first],
                                                               centers[second]);
                if (std::isfinite(ratio) && std::isfinite(angle)) {
                    maximumRatio = std::max(maximumRatio, ratio);
                    maximumAngle = std::max(maximumAngle, angle);
                }
            }
        }
        if (!(maximumRatio > 0.0) || !(maximumAngle > 0.0)) {
            continue;
        }
        ++report.eligibleTracks;
        structurePoints.push_back(world);
        ratios.push_back(maximumRatio);
        angles.push_back(maximumAngle);
        if (maximumRatio + 1e-12 >= options.minimumBaselineRatio &&
            maximumAngle + 1e-12 >= options.minimumParallaxDeg) {
            ++report.supportedTracks;
        }
    }

    report.coverage =
        report.eligibleTracks > 0
            ? static_cast<double>(report.supportedTracks) /
                  static_cast<double>(report.eligibleTracks)
            : 0.0;
    report.medianMaxBaselineRatio = median(ratios);
    report.medianMaxParallaxDeg = median(angles);
    std::vector<double> sortedRatios = ratios;
    std::sort(sortedRatios.begin(), sortedRatios.end());
    report.p25MaxBaselineRatio = percentile(sortedRatios, 0.25);

    // Robust model-level camera translation extent. The 95th percentile pairwise centre
    // distance is insensitive to one stray camera, and the median depth is insensitive to a
    // few shallow points that can make an individual best-pair ratio look large.
    std::vector<double> centerDistances;
    for (std::size_t first = 0; first < registeredCenters.size(); ++first) {
        for (std::size_t second = first + 1; second < registeredCenters.size(); ++second) {
            centerDistances.push_back(norm(registeredCenters[first] - registeredCenters[second]));
        }
    }
    std::sort(centerDistances.begin(), centerDistances.end());
    report.cameraCenterDiameter = percentile(centerDistances, 0.95);
    report.medianPointDepth = median(allDepths);
    report.cameraToDepthRatio =
        report.medianPointDepth > minimumCameraDepth
            ? report.cameraCenterDiameter / report.medianPointDepth
            : 0.0;
    report.cameraToDepthPass =
        std::isfinite(report.cameraToDepthRatio) &&
        report.cameraToDepthRatio + 1e-12 >= options.minimumBaselineRatio;

    // Rotation-only pair evidence. The model's relative rotations and intrinsics are used to
    // warp shared observations without any translation, so a pure-rotation capture is
    // recognised even when its estimated centres spread enough to pass a centre/depth test.
    std::vector<std::pair<std::size_t, std::size_t>> cameraPairs;
    for (std::size_t first = 0; first < model.cameras.size(); ++first) {
        if (!model.cameras[first].registered) {
            continue;
        }
        for (std::size_t second = first + 1; second < model.cameras.size(); ++second) {
            if (model.cameras[second].registered) {
                cameraPairs.emplace_back(first, second);
            }
        }
    }
    const std::vector<std::size_t> pairSample =
        poseSubsample(cameraPairs.size(), options.maximumPairs);
    report.rotationOnlyResidualPx = options.rotationOnlyResidualPx;
    report.minimumTranslationPairFraction = options.minimumTranslationPairFraction;
    for (const std::size_t pairIndex : pairSample) {
        const auto [firstCameraIndex, secondCameraIndex] = cameraPairs[pairIndex];
        const Camera& firstCamera = model.cameras[firstCameraIndex].camera;
        const Camera& secondCamera = model.cameras[secondCameraIndex].camera;
        std::vector<double> pairResiduals;
        pairResiduals.reserve(std::min<std::size_t>(
            model.tracks.size(), static_cast<std::size_t>(options.maximumTracksPerPair)));
        for (const QualificationTrack& track : model.tracks) {
            const QualificationObservation* firstObservation = nullptr;
            const QualificationObservation* secondObservation = nullptr;
            for (const QualificationObservation& observation : track.observations) {
                if (observation.imageIndex == firstCameraIndex) {
                    firstObservation = &observation;
                } else if (observation.imageIndex == secondCameraIndex) {
                    secondObservation = &observation;
                }
            }
            if (firstObservation == nullptr || secondObservation == nullptr) {
                continue;
            }
            double residual = 0.0;
            if (rotationWarpResidual(firstCamera, secondCamera, firstObservation->pixel,
                                     secondObservation->pixel, residual)) {
                pairResiduals.push_back(residual);
                if (pairResiduals.size() >=
                    static_cast<std::size_t>(options.maximumTracksPerPair)) {
                    break;
                }
            }
        }
        if (pairResiduals.size() <
            static_cast<std::size_t>(std::max(1, options.minimumSharedTracksPerPair))) {
            continue;
        }
        ++report.pairsEvaluated;
        if (median(pairResiduals) <= options.rotationOnlyResidualPx) {
            ++report.rotationOnlyPairs;
        } else {
            ++report.translationPairs;
        }
    }
    report.translationPairFraction =
        report.pairsEvaluated > 0
            ? static_cast<double>(report.translationPairs) /
                  static_cast<double>(report.pairsEvaluated)
            : 0.0;
    report.translationParallaxPass =
        report.pairsEvaluated > 0 &&
        report.translationPairFraction + 1e-12 >= options.minimumTranslationPairFraction;

    // Structure planarity in the low-baseline regime. A planar structure with a small
    // camera-to-depth ratio has a homography family that can explain a pure rotation as a
    // circular orbit. Below the low-baseline threshold the model must carry 3D structure to
    // be admissible; this is a targeted ambiguity abstention, not a global planarity veto.
    report.lowBaselinePlanarityThreshold = options.lowBaselinePlanarityThreshold;
    report.minimumStructurePlanarityRatio = options.minimumStructurePlanarityRatio;
    if (structurePoints.size() >= 3) {
        Vec3 centroid{0.0, 0.0, 0.0};
        for (const Vec3& point : structurePoints) {
            centroid = centroid + point;
        }
        centroid = centroid * (1.0 / static_cast<double>(structurePoints.size()));
        std::vector<std::vector<double>> covariance(3, std::vector<double>(3, 0.0));
        for (const Vec3& point : structurePoints) {
            const Vec3 delta = point - centroid;
            const double values[3] = {delta.x, delta.y, delta.z};
            for (int row = 0; row < 3; ++row) {
                for (int column = 0; column < 3; ++column) {
                    covariance[static_cast<std::size_t>(row)]
                              [static_cast<std::size_t>(column)] +=
                        values[row] * values[column];
                }
            }
        }
        std::vector<std::vector<double>> eigenvectors;
        const std::vector<double> eigenvalues = jacobiEigen(covariance, eigenvectors);
        if (eigenvalues.size() == 3 && eigenvalues[2] > 1e-12) {
            report.structurePlanarityRatio =
                std::sqrt(std::max(0.0, eigenvalues[0] / eigenvalues[2]));
        }
    }
    report.lowBaselinePlanarityPass =
        report.cameraToDepthRatio >= options.lowBaselinePlanarityThreshold ||
        report.structurePlanarityRatio + 1e-12 >=
            options.minimumStructurePlanarityRatio;

    report.enoughTracks = report.eligibleTracks >= std::max(1, options.minimumTracks);

    if (!report.enoughTracks) {
        report.abstain = true;
        report.pass = false;
        report.reason = "insufficient triangulable tracks with a nonzero baseline (" +
                        std::to_string(report.eligibleTracks) + " < " +
                        std::to_string(std::max(1, options.minimumTracks)) + ")";
        return report;
    }
    if (report.pairsEvaluated == 0) {
        report.abstain = true;
        report.pass = false;
        report.reason = "insufficient shared-track camera pairs for the rotation-only test";
        return report;
    }
    const bool medianParallaxPass =
        report.medianMaxParallaxDeg + 1e-12 >= options.minimumParallaxDeg;
    const bool coveragePass = report.coverage + 1e-12 >= options.minimumCoverage;
    report.pass = report.cameraToDepthPass && report.translationParallaxPass &&
                  medianParallaxPass && coveragePass && report.lowBaselinePlanarityPass;
    const std::string cameraRatioText =
        "camera-to-depth ratio " + std::to_string(report.cameraToDepthRatio) +
        " (floor " + std::to_string(options.minimumBaselineRatio) + ")";
    const std::string translationText =
        "translation-pair fraction " + std::to_string(report.translationPairFraction) +
        " (floor " + std::to_string(options.minimumTranslationPairFraction) +
        ", rotation-only residual " + std::to_string(options.rotationOnlyResidualPx) +
        " px)";
    const std::string parallaxText =
        "median track parallax " + std::to_string(report.medianMaxParallaxDeg) +
        " deg (floor " + std::to_string(options.minimumParallaxDeg) + ")";
    const std::string coverageText =
        "track coverage " + std::to_string(report.coverage) + " (floor " +
        std::to_string(options.minimumCoverage) + ")";
    const std::string planarityText =
        "structure planarity " + std::to_string(report.structurePlanarityRatio) +
        " (floor " + std::to_string(options.minimumStructurePlanarityRatio) +
        " when camera-to-depth < " + std::to_string(options.lowBaselinePlanarityThreshold) +
        ")";
    if (report.pass) {
        report.reason = cameraRatioText + " >= floor, " + translationText +
                        " >= floor, " + parallaxText + " >= floor, " + coverageText +
                        " >= floor, " + planarityText + " >= floor";
    } else {
        report.reason = cameraRatioText + ", " + translationText + ", " + parallaxText +
                        ", " + coverageText + ", " + planarityText;
    }
    return report;
}

QualificationModel makeQualificationModel(const SfmModel& model,
                                          const std::vector<ImageFeatures>& features)
{
    QualificationModel qualification;
    if (features.size() != model.images.size()) {
        return qualification;
    }
    qualification.cameras.resize(model.images.size());
    for (std::size_t index = 0; index < model.images.size(); ++index) {
        qualification.cameras[index].name = model.images[index].name;
        qualification.cameras[index].camera = model.images[index].camera;
        qualification.cameras[index].registered = model.images[index].registered;
    }
    std::unordered_map<std::uint64_t, std::size_t> imageIndexOfId;
    imageIndexOfId.reserve(model.images.size());
    for (std::size_t index = 0; index < model.images.size(); ++index) {
        imageIndexOfId[model.images[index].id] = index;
    }
    qualification.tracks.reserve(model.points.size());
    for (const SfmPoint& point : model.points) {
        QualificationTrack track;
        track.position = point.position;
        track.hasPosition = isFinite(point.position);
        track.observations.reserve(point.observations.size());
        for (const TrackObservation& observation : point.observations) {
            const auto found = imageIndexOfId.find(observation.imageId);
            if (found == imageIndexOfId.end()) {
                continue;
            }
            const std::size_t imageIndex = found->second;
            if (observation.keypointIndex >= features[imageIndex].keypoints.size()) {
                continue;
            }
            const FeaturePoint& keypoint =
                features[imageIndex].keypoints[observation.keypointIndex];
            track.observations.push_back({imageIndex, {keypoint.x, keypoint.y}});
        }
        std::sort(track.observations.begin(), track.observations.end(),
                  [](const QualificationObservation& first,
                     const QualificationObservation& second) {
                      return first.imageIndex < second.imageIndex;
                  });
        track.observations.erase(
            std::unique(track.observations.begin(), track.observations.end(),
                        [](const QualificationObservation& first,
                           const QualificationObservation& second) {
                            return first.imageIndex == second.imageIndex;
                        }),
            track.observations.end());
        if (!track.observations.empty()) {
            qualification.tracks.push_back(std::move(track));
        }
    }
    return qualification;
}

CameraQualificationReport qualifyCameraModel(const QualificationModel& model,
                                              const CameraQualificationOptions& options)
{
    CameraQualificationReport report;
    report.enabled = true;
    report.baselineRequired = options.requireBaselineAdmission;
    report.groupedFolds = options.groupedFolds;
    report.poseLocalOptimization = options.poseLocalOptimization;
    report.poseDiagnosePlainRefit = options.poseDiagnosePlainRefit;
    report.poseRefitCostImprovementPx = options.poseRefitCostImprovementPx;
    report.poseRefitCostImprovementFraction = options.poseRefitCostImprovementFraction;
    report.maximumAmbiguousPoseFraction = options.maximumAmbiguousPoseFraction;
    report.minimumScoredGroups = options.minimumScoredGroups;
    report.minimumGroupCoverage = options.minimumGroupCoverage;
    report.groupDirectionSeparationDeg = options.groupDirectionSeparationDeg;
    report.groupCenterSeparationRel = options.groupCenterSeparationRel;
    report.minimumTrainingCamerasPerGroup = options.minimumTrainingCamerasPerGroup;
    report.cameras = static_cast<int>(model.cameras.size());
    report.baseline = evaluateModelBaseline(model, options.baseline);
    const std::vector<std::size_t> allRegistered = selectFoldCameras(model, 0);
    if (allRegistered.size() < 3) {
        report.abstain = true;
        report.decision = "abstain: fewer than three registered cameras";
        return report;
    }
    const double diameter = sceneDiameter(model);
    if (diameter <= 1e-12) {
        report.abstain = true;
        report.decision = "abstain: degenerate camera-center diameter";
        return report;
    }

    if (options.groupedFolds) {
        const std::vector<CameraGroup> groups =
            buildCameraGroups(model, allRegistered, diameter,
                              options.groupCenterSeparationRel,
                              options.groupDirectionSeparationDeg);
        const std::vector<std::size_t> selectedGroups =
            subsamplePositions(groups.size(), options.maximumFolds);
        report.groups = static_cast<int>(groups.size());
        report.folds = static_cast<int>(selectedGroups.size());
        for (const std::size_t groupPosition : selectedGroups) {
            const CameraGroup& group = groups[groupPosition];
            CameraQualificationFold fold;
            fold.grouped = true;
            fold.groupIndex = static_cast<int>(groupPosition);
            fold.heldOutCamera = group.members.front();
            fold.heldOutCameras = group.members;
            std::string key = "group:";
            for (std::size_t member = 0; member < group.members.size(); ++member) {
                if (member != 0) {
                    key += "+";
                }
                key += model.cameras[group.members[member]].name;
            }
            fold.name = key;
            std::vector<char> heldOutMask(model.cameras.size(), 0);
            std::vector<char> bufferMask(model.cameras.size(), 0);
            std::vector<char> trainingMask(model.cameras.size(), 0);
            for (const std::size_t member : group.members) {
                heldOutMask[member] = 1;
            }
            for (const std::size_t candidate : allRegistered) {
                if (heldOutMask[candidate] != 0) {
                    continue;
                }
                bool buffered = false;
                for (const std::size_t member : group.members) {
                    if (nearDuplicateCamera(model.cameras[candidate].camera,
                                            model.cameras[member].camera, diameter,
                                            options.groupCenterSeparationRel,
                                            options.groupDirectionSeparationDeg)) {
                        buffered = true;
                        break;
                    }
                }
                if (buffered) {
                    bufferMask[candidate] = 1;
                } else {
                    trainingMask[candidate] = 1;
                }
            }
            int trainingCameras = 0;
            int bufferedCameras = 0;
            for (const std::size_t index : allRegistered) {
                if (trainingMask[index] != 0) {
                    ++trainingCameras;
                }
                if (bufferMask[index] != 0) {
                    ++bufferedCameras;
                }
            }
            fold.trainingCameras = trainingCameras;
            fold.bufferedCameras = bufferedCameras;
            if (trainingCameras < options.minimumTrainingCamerasPerGroup) {
                fold.abstained = true;
                fold.reason =
                    "abstain: too few independent training cameras after the "
                    "correlation buffer (" +
                    std::to_string(trainingCameras) + " < " +
                    std::to_string(options.minimumTrainingCamerasPerGroup) + ")";
                report.foldResults.push_back(std::move(fold));
                continue;
            }
            evaluateHeldOutSet(model, group.members, trainingMask, bufferMask,
                               diameter, true, static_cast<int>(groupPosition),
                               options, fold);
            if (fold.scored &&
                (fold.minimumTrainingDirectionSeparationDeg + 1e-9 <
                     options.groupDirectionSeparationDeg ||
                 fold.minimumTrainingCenterSeparationRel + 1e-9 <
                     options.groupCenterSeparationRel)) {
                fold.scored = false;
                fold.abstained = true;
                fold.cameraResults.clear();
                fold.reason =
                    "abstain: correlation buffer left a near-duplicate in training";
            }
            report.foldResults.push_back(std::move(fold));
        }
    } else {
        const std::vector<std::size_t> foldCameras =
            selectFoldCameras(model, options.maximumFolds);
        report.folds = static_cast<int>(foldCameras.size());
        for (const std::size_t heldOut : foldCameras) {
            CameraQualificationFold fold;
            fold.name = model.cameras[heldOut].name;
            fold.heldOutCamera = heldOut;
            double nearestCenter = std::numeric_limits<double>::max();
            double nearestDirection = 180.0;
            for (const std::size_t other : allRegistered) {
                if (other == heldOut) {
                    continue;
                }
                nearestCenter = std::min(
                    nearestCenter,
                    norm(model.cameras[other].camera.worldToCamera.center() -
                         model.cameras[heldOut].camera.worldToCamera.center()) /
                        diameter);
                nearestDirection = std::min(
                    nearestDirection,
                    cameraDirectionSeparationDeg(model.cameras[other].camera,
                                                 model.cameras[heldOut].camera));
            }
            fold.minimumTrainingCenterSeparationRel = nearestCenter;
            fold.minimumTrainingDirectionSeparationDeg = nearestDirection;
            fold.trainingCameras = static_cast<int>(allRegistered.size()) - 1;
            if (nearestCenter < options.minimumHeldOutCenterSeparationRel) {
                fold.abstained = true;
                fold.reason =
                    "abstain: correlated fold (held-out camera too close to training)";
                report.foldResults.push_back(std::move(fold));
                continue;
            }
            if (nearestDirection < options.minimumHeldOutDirectionSeparationDeg) {
                fold.abstained = true;
                fold.reason =
                    "abstain: correlated fold (held-out view direction too similar)";
                report.foldResults.push_back(std::move(fold));
                continue;
            }
            std::vector<char> trainingMask(model.cameras.size(), 0);
            std::vector<char> bufferMask(model.cameras.size(), 0);
            for (const std::size_t index : allRegistered) {
                if (index != heldOut) {
                    trainingMask[index] = 1;
                }
            }
            evaluateHeldOutSet(model, {heldOut}, trainingMask, bufferMask, diameter,
                               false, -1, options, fold);
            report.foldResults.push_back(std::move(fold));
        }
    }

    std::vector<double> projectionMedians;
    std::vector<double> projectionP90s;
    std::vector<double> poseRotations;
    std::vector<double> poseCenters;
    std::vector<double> missingFractions;
    int scoredCameras = 0;
    int poseCameras = 0;
    int ambiguousCameras = 0;
    int ambiguousFolds = 0;
    int scoredFolds = 0;
    int abstainedFolds = 0;
    for (const CameraQualificationFold& fold : report.foldResults) {
        int foldScoredCameras = 0;
        bool foldAmbiguous = false;
        bool foldFails = false;
        for (const CameraQualificationCameraFold& camera : fold.cameraResults) {
            if (!camera.projected) {
                continue;
            }
            ++foldScoredCameras;
            ++scoredCameras;
            projectionMedians.push_back(camera.projectionMedianPx);
            projectionP90s.push_back(camera.projectionP90Px);
            missingFractions.push_back(camera.missingFraction);
            report.projectionWorstPx =
                std::max(report.projectionWorstPx, camera.projectionMedianPx);
            if (camera.poseScored) {
                ++poseCameras;
                poseRotations.push_back(camera.poseRotationErrorDeg);
                poseCenters.push_back(camera.poseCenterErrorRel);
                report.poseRotationWorstDeg =
                    std::max(report.poseRotationWorstDeg,
                             camera.poseRotationErrorDeg);
                report.poseCenterWorstRel =
                    std::max(report.poseCenterWorstRel,
                             camera.poseCenterErrorRel);
            }
            if (camera.projectionMedianPx >
                    options.maximumProjectionMedianPx ||
                camera.projectionP90Px > options.maximumProjectionP90Px ||
                (camera.poseScored && camera.poseCostFails)) {
                foldFails = true;
            }
            if (camera.poseScored && camera.poseAmbiguous) {
                foldAmbiguous = true;
                ++ambiguousCameras;
            }
        }
        if (foldScoredCameras > 0) {
            ++scoredFolds;
        } else {
            ++abstainedFolds;
        }
        if (foldFails) {
            ++report.failingFolds;
        }
        if (foldAmbiguous) {
            ++ambiguousFolds;
        }
    }
    report.scoredFolds = scoredFolds;
    report.abstainedFolds = abstainedFolds;
    report.scoredCameras = scoredCameras;
    report.poseScoredCameras = poseCameras;
    report.ambiguousPoseCameras = ambiguousCameras;
    report.ambiguousPoseFolds = ambiguousFolds;
    if (options.groupedFolds) {
        report.scoredGroups = scoredFolds;
        report.abstainedGroups = abstainedFolds;
    }
    report.coverage =
        options.groupedFolds
            ? (allRegistered.empty()
                   ? 0.0
                   : static_cast<double>(scoredCameras) /
                         static_cast<double>(allRegistered.size()))
            : (report.folds > 0
                   ? static_cast<double>(scoredFolds) /
                         static_cast<double>(report.folds)
                   : 0.0);
    report.groupCoverage =
        report.folds > 0
            ? static_cast<double>(scoredFolds) /
                  static_cast<double>(report.folds)
            : 0.0;
    report.ambiguousPoseFraction =
        poseCameras > 0
            ? static_cast<double>(ambiguousCameras) /
                  static_cast<double>(poseCameras)
            : 0.0;
    report.medianMissingFraction = median(missingFractions);
    report.projectionMedianPx = median(projectionMedians);
    report.projectionP90Px = median(projectionP90s);
    report.poseRotationMedianDeg = median(poseRotations);
    report.poseCenterMedianRel = median(poseCenters);
    std::sort(poseRotations.begin(), poseRotations.end());
    std::sort(poseCenters.begin(), poseCenters.end());
    report.poseRotationP90Deg = percentile(poseRotations, 0.9);
    report.poseCenterP90Rel = percentile(poseCenters, 0.9);

    const int requiredFolds = std::max(
        3, static_cast<int>(std::ceil(options.minimumFoldCoverage *
                                      static_cast<double>(report.folds))));
    if (options.groupedFolds) {
        const int requiredGroups = std::max(
            options.minimumScoredGroups,
            static_cast<int>(std::ceil(options.minimumGroupCoverage *
                                       static_cast<double>(report.folds))));
        if (scoredFolds < requiredGroups) {
            report.abstain = true;
            report.decision =
                "abstain: insufficient scored whole-camera groups (" +
                std::to_string(scoredFolds) + " < " +
                std::to_string(requiredGroups) + " of " +
                std::to_string(report.folds) + ")";
            return report;
        }
        const int requiredCameras = std::max(
            3, static_cast<int>(std::ceil(options.minimumFoldCoverage *
                                          static_cast<double>(allRegistered.size()))));
        if (scoredCameras < requiredCameras) {
            report.abstain = true;
            report.decision =
                "abstain: insufficient scored held-out cameras (" +
                std::to_string(scoredCameras) + " < " +
                std::to_string(requiredCameras) + ")";
            return report;
        }
    } else if (scoredFolds < requiredFolds) {
        report.abstain = true;
        report.decision = "abstain: insufficient scored whole-camera folds";
        return report;
    }
    if (options.requirePoseRefit) {
        const int requiredPoseCameras = std::max(
            3, static_cast<int>(std::ceil(options.minimumFoldCoverage *
                                          static_cast<double>(scoredCameras))));
        if (poseCameras < requiredPoseCameras) {
            report.abstain = true;
            report.decision = "abstain: insufficient scored held-out pose re-fits";
            return report;
        }
    }
    if (report.ambiguousPoseFraction >
        options.maximumAmbiguousPoseFraction + 1e-12) {
        report.abstain = true;
        report.decision =
            "abstain: too many ambiguous held-out pose re-fits (" +
            std::to_string(ambiguousCameras) + "/" +
            std::to_string(poseCameras) + ")";
        return report;
    }

    const bool projectionPass =
        report.projectionMedianPx <= options.maximumProjectionMedianPx &&
        report.projectionP90Px <= options.maximumProjectionP90Px;
    const bool posePass =
        !options.requirePoseRefit ||
        (report.poseRotationMedianDeg <= options.maximumPoseRotationMedianDeg &&
         report.poseRotationP90Deg <= options.maximumPoseRotationP90Deg &&
         report.poseCenterMedianRel <= options.maximumPoseCenterMedianRel &&
         report.poseCenterP90Rel <= options.maximumPoseCenterP90Rel);
    const bool baselinePass =
        !options.requireBaselineAdmission ||
        (report.baseline.enabled && !report.baseline.abstain &&
         report.baseline.pass);
    report.pass = projectionPass && posePass && report.failingFolds == 0 &&
                  baselinePass;
    if (options.requireBaselineAdmission && report.baseline.abstain) {
        report.abstain = true;
        report.pass = false;
        report.decision = "abstain: model baseline/parallax admission: " +
                          report.baseline.reason;
    } else if (options.requireBaselineAdmission && !report.baseline.pass) {
        report.pass = false;
        report.decision = "fail: model baseline/parallax admission: " +
                          report.baseline.reason;
    } else if (report.pass) {
        report.decision = "pass: held-out whole-camera prediction is within limits";
    } else if (report.failingFolds > 0) {
        report.decision = "fail: " + std::to_string(report.failingFolds) +
                          " whole-camera fold(s) exceed the per-camera limits";
    } else if (!projectionPass) {
        report.decision = "fail: held-out cross-view projection exceeds limits";
    } else {
        report.decision = "fail: held-out pose re-fit exceeds limits";
    }
    return report;
}

CameraQualificationComparison compareCameraModels(
    const QualificationModel& baseline, const QualificationModel& candidate,
    const CameraQualificationOptions& options,
    const CameraQualificationComparisonOptions& comparisonOptions)
{
    CameraQualificationComparison comparison;
    comparison.enabled = true;
    comparison.baseline = qualifyCameraModel(baseline, options);
    comparison.candidate = qualifyCameraModel(candidate, options);
    comparison.baselineFailingFolds = comparison.baseline.failingFolds;
    comparison.candidateFailingFolds = comparison.candidate.failingFolds;
    if (comparison.baseline.abstain || comparison.candidate.abstain) {
        comparison.abstain = true;
        comparison.decision = "abstain: one or both models lack sufficient whole-camera evidence";
        return comparison;
    }
    if (!comparison.candidate.pass) {
        comparison.decision = "blocked: candidate fails whole-camera qualification";
        return comparison;
    }

    std::unordered_map<std::string, const CameraQualificationFold*> baselineFolds;
    for (const CameraQualificationFold& fold : comparison.baseline.foldResults) {
        if (fold.scored) {
            baselineFolds[fold.name] = &fold;
        }
    }
    std::vector<double> projectionDeltas;
    std::vector<double> rotationDeltas;
    std::vector<double> centerDeltas;
    for (const CameraQualificationFold& candidateFold : comparison.candidate.foldResults) {
        if (!candidateFold.scored) {
            continue;
        }
        const auto found = baselineFolds.find(candidateFold.name);
        if (found == baselineFolds.end()) {
            continue;
        }
        const CameraQualificationFold& baselineFold = *found->second;
        if (!baselineFold.poseScored || !candidateFold.poseScored) {
            continue;
        }
        ++comparison.matchedFolds;
        projectionDeltas.push_back(candidateFold.projectionMedianPx -
                                   baselineFold.projectionMedianPx);
        rotationDeltas.push_back(candidateFold.poseRotationErrorDeg -
                                 baselineFold.poseRotationErrorDeg);
        centerDeltas.push_back(candidateFold.poseCenterErrorRel -
                               baselineFold.poseCenterErrorRel);
        if (candidateFold.projectionMedianPx < baselineFold.projectionMedianPx &&
            candidateFold.poseRotationErrorDeg < baselineFold.poseRotationErrorDeg &&
            candidateFold.poseCenterErrorRel < baselineFold.poseCenterErrorRel) {
            ++comparison.improvedFolds;
        }
        if (candidateFold.projectionMedianPx > baselineFold.projectionMedianPx ||
            candidateFold.poseRotationErrorDeg > baselineFold.poseRotationErrorDeg ||
            candidateFold.poseCenterErrorRel > baselineFold.poseCenterErrorRel) {
            ++comparison.regressedFolds;
        }
    }
    comparison.projectionMedianDeltaPx = median(projectionDeltas);
    comparison.poseRotationMedianDeltaDeg = median(rotationDeltas);
    comparison.poseCenterMedianDeltaRel = median(centerDeltas);
    if (comparison.matchedFolds < comparisonOptions.minimumMatchedFolds) {
        comparison.abstain = true;
        comparison.decision = "abstain: too few matched whole-camera folds";
        return comparison;
    }
    if (comparison.candidate.coverage + comparisonOptions.maximumCoverageDrop <
        comparison.baseline.coverage) {
        comparison.decision = "blocked: candidate loses whole-camera fold coverage";
        return comparison;
    }
    if (comparison.candidate.medianMissingFraction >
        comparison.baseline.medianMissingFraction +
            comparisonOptions.maximumMissingIncrease) {
        comparison.decision = "blocked: candidate increases missing view/track evidence";
        return comparison;
    }
    if (comparison.projectionMedianDeltaPx >
            comparisonOptions.maximumProjectionRegressionPx ||
        comparison.poseRotationMedianDeltaDeg >
            comparisonOptions.maximumPoseRotationRegressionDeg ||
        comparison.poseCenterMedianDeltaRel >
            comparisonOptions.maximumPoseCenterRegressionRel) {
        comparison.decision = "blocked: candidate regresses held-out whole-camera prediction";
        return comparison;
    }
    if (comparison.baselineFailingFolds > 0) {
        comparison.candidateAccepted = true;
        comparison.decision =
            "admitted: candidate removes failing whole-camera folds without regression";
        return comparison;
    }
    const bool projectionImproved =
        comparison.projectionMedianDeltaPx <=
        -comparisonOptions.minimumProjectionImprovementPx;
    const bool rotationImproved =
        comparison.poseRotationMedianDeltaDeg <=
        -comparisonOptions.minimumPoseRotationImprovementDeg;
    const bool centerImproved =
        comparison.poseCenterMedianDeltaRel <=
        -comparisonOptions.minimumPoseCenterImprovementRel;
    if (!projectionImproved && !rotationImproved && !centerImproved) {
        comparison.decision = "baseline retained: no measurable whole-camera improvement";
        return comparison;
    }
    comparison.candidateAccepted = true;
    comparison.decision = "admitted: candidate improves held-out whole-camera prediction";
    return comparison;
}

} // namespace arcmesh::sfm
