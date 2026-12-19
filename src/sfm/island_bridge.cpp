// Opt-in verified same-focal frontier bridge.
//
// The incremental driver can leave a connected block of views unregistered when one
// frontier resection fails: every remaining view then has zero direct PnP support to the
// accepted model even though the verified pair graph is connected. This stage walks that
// frontier locally. For a verified edge between an accepted view U and an unregistered view
// V it composes U's accepted pose with the pair's relative pose, resolves the pair's
// unknown translation scale from main-model 3D points that the edge also observes, refines
// the pose with a bounded robust local fit, and predicts HELD-OUT cross-edge tracks into V.
// Only a pose that passes the held-out prediction is applied; the view is then committed
// only if the post-BA structure supports it and enough of that support is anchored to the
// already accepted model. Any insufficiency, ambiguity, bad prediction or model regression
// abstains and leaves the accepted model untouched.
//
// Everything here is RGB-derived native CPU evidence; reference data never enters.

#include "sfm/incremental.h"
#include "sfm/verify_opencv.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace arcmesh::sfm {
namespace {

constexpr double kPi = 3.14159265358979323846;

// Fixed bridge contract. These are not tuned thresholds: they are the minimum support
// that still provides an independent fit/held-out split and a PnP-gated insertion.
constexpr int kMinimumIslandViews = 3;
constexpr int kMaximumInsertions = 32;
constexpr int kMaximumEdgesPerView = 4;
constexpr int kMinimumFitTracks = 4;
constexpr int kMinimumHeldOutTracks = 6;
constexpr int kMinimumBridgeAnchoredObservations = 6;
constexpr double kMaximumMedianPredictionPx = 3.0;
constexpr double kMaximumP90PredictionPx = 6.0;
constexpr double kMinimumParallaxDegrees = 1.0;
constexpr double kMaximumScaleLogSpan = 1.25;

struct UnionFind {
    std::vector<std::size_t> parent;
    explicit UnionFind(std::size_t count) : parent(count)
    {
        std::iota(parent.begin(), parent.end(), std::size_t{0});
    }
    [[nodiscard]] std::size_t find(std::size_t index)
    {
        while (parent[index] != index) {
            parent[index] = parent[parent[index]];
            index = parent[index];
        }
        return index;
    }
    void unite(std::size_t a, std::size_t b) { parent[find(a)] = find(b); }
};

struct TrackPairIndex {
    std::vector<std::uint32_t> pairIndex;
    std::vector<std::uint32_t> matchIndex;
    std::vector<std::size_t> offset; // trackCount + 1
};

struct FrameState {
    std::vector<char> registered;   // per model image
    std::vector<Rigid3> poses;      // per model image, valid when registered
    std::vector<int> pointOfTrack;  // per global track, index into points
    std::vector<SfmPoint> points;
    int registeredCount = 0;
};

struct EdgeEstimate {
    bool ok = false;
    std::string reason;
    Rigid3 pose; // world-to-camera of the new view in the accepted model frame
    bool poseValid = false;
    double scale = 0.0;
    int fitTracks = 0;
    int heldOutTracks = 0;
    int fitInliers = 0;
    int heldOutInliers = 0;
    double medianPx = 0.0;
    double p90Px = 0.0;
    double parallaxDeg = 0.0;
};

struct EdgeCorrespondence {
    Vec3 world;
    Vec2 pixel;
    std::uint32_t keypoint = 0;
    int pointIndex = -1;
    bool fit = false;
};

[[nodiscard]] double percentile(std::vector<double> values, double fraction)
{
    if (values.empty()) {
        return 0.0;
    }
    std::sort(values.begin(), values.end());
    const std::size_t index = static_cast<std::size_t>(
        fraction * static_cast<double>(values.size() - 1));
    return values[std::min(index, values.size() - 1)];
}

[[nodiscard]] Vec3 cameraCenter(const Rigid3& pose)
{
    return transpose(pose.rotation) * (-1.0 * pose.translation);
}

[[nodiscard]] bool finitePose(const Rigid3& pose)
{
    for (const double value : pose.rotation.m) {
        if (!std::isfinite(value)) {
            return false;
        }
    }
    return std::isfinite(pose.translation.x) && std::isfinite(pose.translation.y) &&
           std::isfinite(pose.translation.z);
}

[[nodiscard]] double angleBetween(const Vec3& a, const Vec3& b)
{
    const double denominator = norm(a) * norm(b);
    if (!(denominator > 0.0)) {
        return 0.0;
    }
    const double cosine = std::max(-1.0, std::min(1.0, dot(a, b) / denominator));
    return std::acos(cosine) * 180.0 / kPi;
}

[[nodiscard]] std::vector<std::size_t> flatOffsets(const std::vector<ImageFeatures>& features)
{
    std::vector<std::size_t> offsets(features.size() + 1, 0);
    for (std::size_t index = 0; index < features.size(); ++index) {
        offsets[index + 1] = offsets[index] + features[index].keypoints.size();
    }
    return offsets;
}

[[nodiscard]] std::vector<int> trackOfFlatIndex(
    const std::vector<std::vector<std::pair<std::size_t, std::uint32_t>>>& trackList,
    const std::vector<std::size_t>& offsets)
{
    std::vector<int> trackOfFlat(offsets.empty() ? 0 : offsets.back(), -1);
    for (std::size_t track = 0; track < trackList.size(); ++track) {
        for (const auto& observation : trackList[track]) {
            trackOfFlat[offsets[observation.first] + observation.second] =
                static_cast<int>(track);
        }
    }
    return trackOfFlat;
}

[[nodiscard]] TrackPairIndex buildTrackPairIndex(
    const std::vector<VerifiedPair>& pairs, const std::vector<int>& trackOfFlat,
    const std::vector<std::size_t>& offsets, std::size_t trackCount)
{
    TrackPairIndex index;
    std::vector<std::size_t> counts(trackCount, 0);
    for (const VerifiedPair& pair : pairs) {
        for (std::size_t match = 0; match < pair.firstIndices.size(); ++match) {
            const int firstTrack = trackOfFlat[offsets[pair.first] + pair.firstIndices[match]];
            const int secondTrack =
                trackOfFlat[offsets[pair.second] + pair.secondIndices[match]];
            if (firstTrack >= 0 && firstTrack == secondTrack) {
                ++counts[static_cast<std::size_t>(firstTrack)];
            }
        }
    }
    index.offset.assign(trackCount + 1, 0);
    for (std::size_t track = 0; track < trackCount; ++track) {
        index.offset[track + 1] = index.offset[track] + counts[track];
    }
    const std::size_t total = index.offset[trackCount];
    index.pairIndex.resize(total);
    index.matchIndex.resize(total);
    std::vector<std::size_t> cursor(index.offset.begin(), index.offset.end() - 1);
    for (std::size_t pairIndex = 0; pairIndex < pairs.size(); ++pairIndex) {
        const VerifiedPair& pair = pairs[pairIndex];
        for (std::size_t match = 0; match < pair.firstIndices.size(); ++match) {
            const int firstTrack = trackOfFlat[offsets[pair.first] + pair.firstIndices[match]];
            const int secondTrack =
                trackOfFlat[offsets[pair.second] + pair.secondIndices[match]];
            if (firstTrack >= 0 && firstTrack == secondTrack) {
                const std::size_t position = cursor[static_cast<std::size_t>(firstTrack)]++;
                index.pairIndex[position] = static_cast<std::uint32_t>(pairIndex);
                index.matchIndex[position] = static_cast<std::uint32_t>(match);
            }
        }
    }
    return index;
}

[[nodiscard]] std::unordered_map<std::uint64_t, std::size_t> imageIndexById(
    const SfmModel& model)
{
    std::unordered_map<std::uint64_t, std::size_t> index;
    for (std::size_t image = 0; image < model.images.size(); ++image) {
        index[model.images[image].id] = image;
    }
    return index;
}

[[nodiscard]] std::vector<BaObservation> observationsOf(
    const SfmModel& model, const std::vector<ImageFeatures>& features,
    const std::unordered_map<std::uint64_t, std::size_t>& imageIndex)
{
    std::vector<BaObservation> observations;
    for (std::size_t pointIndex = 0; pointIndex < model.points.size(); ++pointIndex) {
        for (const TrackObservation& observation : model.points[pointIndex].observations) {
            const auto found = imageIndex.find(observation.imageId);
            if (found == imageIndex.end()) {
                continue;
            }
            const std::size_t image = found->second;
            if (image >= features.size() ||
                observation.keypointIndex >= features[image].keypoints.size()) {
                continue;
            }
            const FeaturePoint& pixel = features[image].keypoints[observation.keypointIndex];
            observations.push_back({image, pointIndex, {pixel.x, pixel.y}});
        }
    }
    return observations;
}

[[nodiscard]] bool runFrameBundle(
    FrameState& state, const SfmModel& model, const std::vector<ImageFeatures>& features,
    const std::unordered_map<std::uint64_t, std::size_t>& imageIndex,
    const AlignOptions& options, std::string& reason)
{
    std::vector<SfmImage> images = model.images;
    for (std::size_t image = 0; image < images.size(); ++image) {
        images[image].registered = state.registered[image] != 0;
        if (images[image].registered) {
            images[image].camera.worldToCamera = state.poses[image];
        }
    }
    std::vector<BaObservation> observations;
    for (std::size_t pointIndex = 0; pointIndex < state.points.size(); ++pointIndex) {
        if (!std::isfinite(state.points[pointIndex].position.x) ||
            !std::isfinite(state.points[pointIndex].position.y) ||
            !std::isfinite(state.points[pointIndex].position.z)) {
            reason = "non-finite structure in state";
            return false;
        }
        for (const TrackObservation& observation : state.points[pointIndex].observations) {
            const auto found = imageIndex.find(observation.imageId);
            if (found == imageIndex.end()) {
                continue;
            }
            const std::size_t image = found->second;
            if (image >= state.registered.size() || !state.registered[image] ||
                image >= features.size() ||
                observation.keypointIndex >= features[image].keypoints.size()) {
                continue;
            }
            const FeaturePoint& pixel = features[image].keypoints[observation.keypointIndex];
            observations.push_back({image, pointIndex, {pixel.x, pixel.y}});
        }
    }
    if (observations.empty()) {
        reason = "no observations to bundle";
        return false;
    }
    for (std::size_t image = 0; image < images.size(); ++image) {
        if (images[image].registered && !finitePose(images[image].camera.worldToCamera)) {
            reason = "non-finite camera pose in state";
            return false;
        }
    }
    try {
        const BaResult result = bundleAdjust(images, state.points, observations, options.ba);
        if (!result.ok) {
            reason = "bundle adjustment failed: " + result.rejection;
            return false;
        }
    } catch (const std::exception& error) {
        reason = std::string("bundle adjustment threw: ") + error.what();
        return false;
    }
    for (std::size_t image = 0; image < images.size(); ++image) {
        if (state.registered[image] != 0) {
            state.poses[image] = images[image].camera.worldToCamera;
        }
    }
    return true;
}

void triangulateTrackInFrame(
    std::size_t track, FrameState& state, const SfmModel& model,
    const std::vector<ImageFeatures>& features, const std::vector<VerifiedPair>& pairs,
    const TrackPairIndex& trackPairs,
    const std::vector<std::vector<std::pair<std::size_t, std::uint32_t>>>& trackList,
    double maximumReprojectionPx)
{
    if (state.pointOfTrack[track] >= 0) {
        return;
    }
    struct Candidate {
        Vec3 world;
        double angleDegrees = 0.0;
    };
    std::vector<Candidate> candidates;
    const std::size_t begin = trackPairs.offset[track];
    const std::size_t end = trackPairs.offset[track + 1];
    for (std::size_t position = begin; position < end && candidates.size() < 8; ++position) {
        const VerifiedPair& pair = pairs[trackPairs.pairIndex[position]];
        const std::size_t match = trackPairs.matchIndex[position];
        if (!state.registered[pair.first] || !state.registered[pair.second]) {
            continue;
        }
        const FeaturePoint& firstPoint =
            features[pair.first].keypoints[pair.firstIndices[match]];
        const FeaturePoint& secondPoint =
            features[pair.second].keypoints[pair.secondIndices[match]];
        Vec3 world;
        if (!triangulatePoint(model.images[pair.first].camera.intrinsics,
                              state.poses[pair.first],
                              model.images[pair.second].camera.intrinsics,
                              state.poses[pair.second], {firstPoint.x, firstPoint.y},
                              {secondPoint.x, secondPoint.y}, world)) {
            continue;
        }
        const Vec3 firstCamera = state.poses[pair.first].apply(world);
        const Vec3 secondCamera = state.poses[pair.second].apply(world);
        if (firstCamera.z <= 1e-6 || secondCamera.z <= 1e-6) {
            continue;
        }
        Camera firstView = model.images[pair.first].camera;
        firstView.worldToCamera = state.poses[pair.first];
        Camera secondView = model.images[pair.second].camera;
        secondView.worldToCamera = state.poses[pair.second];
        const ProjectedPoint projectedFirst = project(firstView, world);
        const ProjectedPoint projectedSecond = project(secondView, world);
        if (!projectedFirst.valid || !projectedSecond.valid ||
            std::hypot(projectedFirst.u - firstPoint.x, projectedFirst.v - firstPoint.y) >
                maximumReprojectionPx ||
            std::hypot(projectedSecond.u - secondPoint.x,
                       projectedSecond.v - secondPoint.y) > maximumReprojectionPx) {
            continue;
        }
        const Vec3 firstCenter = cameraCenter(state.poses[pair.first]);
        const Vec3 secondCenter = cameraCenter(state.poses[pair.second]);
        candidates.push_back(
            {world, angleBetween(world - firstCenter, world - secondCenter)});
    }
    if (candidates.empty()) {
        return;
    }
    const Candidate* best = &candidates.front();
    for (const Candidate& candidate : candidates) {
        if (candidate.angleDegrees > best->angleDegrees) {
            best = &candidate;
        }
    }
    SfmPoint point;
    point.position = best->world;
    for (const auto& observation : trackList[track]) {
        if (observation.first >= state.registered.size() ||
            !state.registered[observation.first] ||
            observation.first >= features.size() ||
            observation.second >= features[observation.first].keypoints.size()) {
            continue;
        }
        Camera view = model.images[observation.first].camera;
        view.worldToCamera = state.poses[observation.first];
        const FeaturePoint& keypoint =
            features[observation.first].keypoints[observation.second];
        const ProjectedPoint projected = project(view, point.position);
        if (!projected.valid ||
            std::hypot(projected.u - keypoint.x, projected.v - keypoint.y) >
                maximumReprojectionPx) {
            continue;
        }
        point.observations.push_back(
            {model.images[observation.first].id, observation.second});
    }
    if (point.observations.size() < 2) {
        return;
    }
    state.pointOfTrack[track] = static_cast<int>(state.points.size());
    state.points.push_back(std::move(point));
}

[[nodiscard]] bool solveSymmetric6(double matrix[6][6], double rhs[6], double solution[6])
{
    double a[6][7];
    for (std::size_t row = 0; row < 6; ++row) {
        for (std::size_t column = 0; column < 6; ++column) {
            a[row][column] = matrix[row][column];
        }
        a[row][6] = rhs[row];
    }
    for (std::size_t column = 0; column < 6; ++column) {
        std::size_t pivot = column;
        for (std::size_t row = column + 1; row < 6; ++row) {
            if (std::fabs(a[row][column]) > std::fabs(a[pivot][column])) {
                pivot = row;
            }
        }
        if (std::fabs(a[pivot][column]) < 1e-14) {
            return false;
        }
        if (pivot != column) {
            for (std::size_t k = column; k < 7; ++k) {
                std::swap(a[pivot][k], a[column][k]);
            }
        }
        const double diagonal = a[column][column];
        for (std::size_t row = column + 1; row < 6; ++row) {
            const double factor = a[row][column] / diagonal;
            if (factor == 0.0) {
                continue;
            }
            for (std::size_t k = column; k < 7; ++k) {
                a[row][k] -= factor * a[column][k];
            }
        }
    }
    for (int row = 5; row >= 0; --row) {
        double value = a[static_cast<std::size_t>(row)][6];
        for (std::size_t column = static_cast<std::size_t>(row) + 1; column < 6; ++column) {
            value -= a[static_cast<std::size_t>(row)][column] * solution[column];
        }
        const double diagonal = a[static_cast<std::size_t>(row)][static_cast<std::size_t>(row)];
        if (std::fabs(diagonal) < 1e-14) {
            return false;
        }
        solution[static_cast<std::size_t>(row)] = value / diagonal;
    }
    for (std::size_t index = 0; index < 6; ++index) {
        if (!std::isfinite(solution[index])) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] double robustCost(const Rigid3& pose, const Camera& camera,
                                const std::vector<Vec3>& points,
                                const std::vector<Vec2>& pixels, double delta)
{
    Camera view = camera;
    view.worldToCamera = pose;
    double cost = 0.0;
    for (std::size_t index = 0; index < points.size(); ++index) {
        const ProjectedPoint projected = project(view, points[index]);
        if (!projected.valid) {
            cost += delta * delta;
            continue;
        }
        const double error =
            std::hypot(projected.u - pixels[index].x, projected.v - pixels[index].y);
        cost += error <= delta ? 0.5 * error * error : delta * (error - 0.5 * delta);
    }
    return cost;
}

void refineEdgePose(Rigid3& pose, const Camera& camera, const std::vector<Vec3>& points,
                    const std::vector<Vec2>& pixels, double delta)
{
    double lambda = 1e-3;
    double cost = robustCost(pose, camera, points, pixels, delta);
    for (int iteration = 0; iteration < 30; ++iteration) {
        double hessian[6][6] = {};
        double gradient[6] = {};
        Camera view = camera;
        view.worldToCamera = pose;
        for (std::size_t index = 0; index < points.size(); ++index) {
            const ProjectedPoint projected = project(view, points[index]);
            if (!projected.valid) {
                continue;
            }
            const double dx = projected.u - pixels[index].x;
            const double dy = projected.v - pixels[index].y;
            const double error = std::hypot(dx, dy);
            const double weight = error <= delta ? 1.0 : delta / error;
            Camera current = camera;
            current.worldToCamera = pose;
            const Jacobian2x6 jacobian =
                projectionJacobianPoseLeft(current, points[index]);
            const double residual[2] = {dx, dy};
            for (std::size_t row = 0; row < 6; ++row) {
                gradient[row] -= weight * (jacobian.m[0][row] * residual[0] +
                                           jacobian.m[1][row] * residual[1]);
                for (std::size_t column = 0; column < 6; ++column) {
                    hessian[row][column] +=
                        weight * (jacobian.m[0][row] * jacobian.m[0][column] +
                                  jacobian.m[1][row] * jacobian.m[1][column]);
                }
            }
        }
        bool stepAccepted = false;
        for (int attempt = 0; attempt < 8 && !stepAccepted; ++attempt) {
            double damped[6][6];
            for (std::size_t row = 0; row < 6; ++row) {
                for (std::size_t column = 0; column < 6; ++column) {
                    damped[row][column] =
                        hessian[row][column] +
                        (row == column ? lambda * std::max(1e-9, hessian[row][row]) : 0.0);
                }
            }
            double solution[6] = {};
            if (!solveSymmetric6(damped, gradient, solution)) {
                lambda *= 4.0;
                continue;
            }
            Se3Tangent tangent;
            tangent.omega = {solution[0], solution[1], solution[2]};
            tangent.upsilon = {solution[3], solution[4], solution[5]};
            const Rigid3 candidate = se3Exp(tangent).compose(pose);
            const double candidateCost = robustCost(candidate, camera, points, pixels, delta);
            if (candidateCost < cost) {
                pose = candidate;
                cost = candidateCost;
                lambda = std::max(1e-9, lambda * 0.5);
                stepAccepted = true;
            } else {
                lambda *= 4.0;
            }
        }
        if (!stepAccepted) {
            break;
        }
    }
}

[[nodiscard]] std::vector<EdgeCorrespondence> edgeCorrespondences(
    std::size_t first, std::size_t second, const VerifiedPair& pair,
    const SfmModel& model, const std::vector<SfmPoint>& points,
    const std::vector<ImageFeatures>& features,
    const std::vector<int>& trackOfFlat, const std::vector<std::size_t>& offsets,
    const std::vector<int>& pointOfTrack, const std::vector<char>& trackCulled)
{
    std::vector<EdgeCorrespondence> correspondences;
    const bool firstIsU = pair.first == first;
    const bool secondIsU = pair.second == first;
    if (!firstIsU && !secondIsU) {
        return correspondences;
    }
    const bool firstIsV = pair.first == second;
    if (!firstIsU && !firstIsV) {
        return correspondences;
    }
    std::uint64_t hash = 1469598103934665603ull;
    std::size_t sameTrack = 0;
    std::size_t livePoint = 0;
    for (std::size_t match = 0; match < pair.firstIndices.size(); ++match) {
        const std::uint32_t firstKeypoint = pair.firstIndices[match];
        const std::uint32_t secondKeypoint = pair.secondIndices[match];
        const int firstTrack = trackOfFlat[offsets[pair.first] + firstKeypoint];
        const int secondTrack = trackOfFlat[offsets[pair.second] + secondKeypoint];
        if (firstTrack < 0 || firstTrack != secondTrack) {
            continue;
        }
        ++sameTrack;
        const int pointIndex = pointOfTrack[static_cast<std::size_t>(firstTrack)];
        if (pointIndex < 0 || trackCulled[static_cast<std::size_t>(firstTrack)] != 0) {
            continue;
        }
        ++livePoint;
        const std::uint32_t keypointU = firstIsU ? firstKeypoint : secondKeypoint;
        const std::uint32_t keypointV = firstIsV ? firstKeypoint : secondKeypoint;
        const FeaturePoint& pixelV = features[second].keypoints[keypointV];
        if (static_cast<std::size_t>(pointIndex) >= points.size()) {
            continue;
        }
        const Vec3 world = points[static_cast<std::size_t>(pointIndex)].position;
        EdgeCorrespondence correspondence;
        correspondence.world = world;
        correspondence.pixel = {pixelV.x, pixelV.y};
        correspondence.keypoint = keypointV;
        correspondence.pointIndex = pointIndex;
        std::uint64_t trackHash = hash;
        trackHash ^= (static_cast<std::uint64_t>(first) << 32) | keypointU;
        trackHash *= 1099511628211ull;
        trackHash ^= trackHash >> 29;
        correspondence.fit = (trackHash & 1) == 0;
        correspondences.push_back(correspondence);
    }
    if (std::getenv("ARCMESH_ISLAND_TRACE") != nullptr) {
        std::fprintf(stderr, "[island]   edge %s-%s matches %zu same %zu live %zu corr %zu\n",
                     model.images[pair.first].name.c_str(),
                     model.images[pair.second].name.c_str(), pair.firstIndices.size(),
                     sameTrack, livePoint, correspondences.size());
        std::fflush(stderr);
    }
    return correspondences;
}

[[nodiscard]] EdgeEstimate estimateEdgePose(
    std::size_t accepted, std::size_t candidate, const VerifiedPair& pair,
    const SfmModel& model, const std::vector<SfmPoint>& points,
    const std::vector<ImageFeatures>& features,
    const std::vector<int>& trackOfFlat, const std::vector<std::size_t>& offsets,
    const std::vector<int>& pointOfTrack, const std::vector<char>& trackCulled,
    double scalePrior, const AlignOptions& options)
{
    EdgeEstimate estimate;
    const std::vector<EdgeCorrespondence> correspondences = edgeCorrespondences(
        accepted, candidate, pair, model, points, features, trackOfFlat, offsets,
        pointOfTrack, trackCulled);
    std::vector<Vec3> fitPoints;
    std::vector<Vec2> fitPixels;
    std::vector<Vec3> heldOutPoints;
    std::vector<Vec2> heldOutPixels;
    for (const EdgeCorrespondence& correspondence : correspondences) {
        if (correspondence.fit) {
            fitPoints.push_back(correspondence.world);
            fitPixels.push_back(correspondence.pixel);
        } else {
            heldOutPoints.push_back(correspondence.world);
            heldOutPixels.push_back(correspondence.pixel);
        }
    }
    estimate.fitTracks = static_cast<int>(fitPoints.size());
    estimate.heldOutTracks = static_cast<int>(heldOutPoints.size());
    if (estimate.fitTracks < kMinimumFitTracks ||
        estimate.heldOutTracks < kMinimumHeldOutTracks) {
        estimate.reason = "edge split too small (fit " + std::to_string(estimate.fitTracks) +
                          ", held-out " + std::to_string(estimate.heldOutTracks) + ")";
        return estimate;
    }
    // Relative pose of the accepted view's camera frame to the candidate's camera frame.
    Rigid3 relative = pair.worldToCameraSecond;
    if (pair.first != accepted) {
        relative = relative.inverse();
    }
    const Rigid3& acceptedPose = model.images[accepted].camera.worldToCamera;
    const Mat3 rotation = relative.rotation * acceptedPose.rotation;
    const Vec3 offset = relative.rotation * acceptedPose.translation;
    const Camera camera = model.images[candidate].camera;
    const double inlierDelta = options.pnp.inlierPixelThreshold;
    std::vector<double> depths;
    depths.reserve(fitPoints.size());
    for (const Vec3& point : fitPoints) {
        const Vec3 cameraPoint = offset + rotation * point;
        depths.push_back(std::max(1e-6, cameraPoint.z));
    }
    std::sort(depths.begin(), depths.end());
    const double depthReference = depths[depths.size() / 2];
    // Bounded one-dimensional scale search: the pair translation is unit-norm, so the
    // only unknown in the composed pose is its metric scale in the accepted model frame.
    const int steps = 241;
    std::vector<int> counts(static_cast<std::size_t>(steps), 0);
    std::vector<double> scales(static_cast<std::size_t>(steps), 0.0);
    int bestCount = 0;
    int bestStep = 0;
    for (int step = 0; step < steps; ++step) {
        const double exponent = -3.0 + 5.0 * static_cast<double>(step) /
                                           static_cast<double>(steps - 1);
        const double scale = depthReference * std::pow(10.0, exponent);
        scales[static_cast<std::size_t>(step)] = scale;
        Rigid3 pose;
        pose.rotation = rotation;
        pose.translation = offset + relative.translation * scale;
        Camera view = camera;
        view.worldToCamera = pose;
        int count = 0;
        for (std::size_t index = 0; index < fitPoints.size(); ++index) {
            const ProjectedPoint projected = project(view, fitPoints[index]);
            if (projected.valid &&
                std::hypot(projected.u - fitPixels[index].x,
                           projected.v - fitPixels[index].y) <= inlierDelta) {
                ++count;
            }
        }
        counts[static_cast<std::size_t>(step)] = count;
        if (count > bestCount) {
            bestCount = count;
            bestStep = step;
        }
    }
    estimate.fitInliers = bestCount;
    // A flat scale score is an ambiguous bridge: a wide log range reaching the best score
    // means the observations do not locate the baseline, so abstain.
    int lowStep = bestStep;
    int highStep = bestStep;
    const int ambiguityFloor = std::max(1, bestCount - 1);
    for (int step = 0; step < steps; ++step) {
        if (counts[static_cast<std::size_t>(step)] >= ambiguityFloor) {
            lowStep = std::min(lowStep, step);
            highStep = std::max(highStep, step);
        }
    }
    const double logSpan = 5.0 * static_cast<double>(highStep - lowStep) /
                           static_cast<double>(steps - 1);
    if (logSpan > kMaximumScaleLogSpan) {
        estimate.reason = "edge scale is ambiguous (log span " + std::to_string(logSpan) +
                          ")";
        return estimate;
    }
    struct StartResult {
        bool ok = false;
        Rigid3 pose;
        double scale = 0.0;
        int fitInliers = 0;
        int heldOutInliers = 0;
        double medianPx = 0.0;
        double p90Px = 0.0;
        double parallaxDeg = 0.0;
    };
    auto evaluateStart = [&](double startScale) {
        StartResult result;
        result.scale = startScale;
        Rigid3 pose;
        pose.rotation = rotation;
        pose.translation = offset + relative.translation * startScale;
        // Graduated robust local refinement: a wide loss pulls a biased verified-pair
        // rotation into the basin, then the gate width decides the final consensus.
        refineEdgePose(pose, camera, fitPoints, fitPixels, 12.0);
        refineEdgePose(pose, camera, fitPoints, fitPixels, 6.0);
        refineEdgePose(pose, camera, fitPoints, fitPixels, inlierDelta);
        Camera view = camera;
        view.worldToCamera = pose;
        int count = 0;
        for (std::size_t index = 0; index < fitPoints.size(); ++index) {
            const ProjectedPoint projected = project(view, fitPoints[index]);
            if (projected.valid &&
                std::hypot(projected.u - fitPixels[index].x,
                           projected.v - fitPixels[index].y) <= inlierDelta) {
                ++count;
            }
        }
        result.fitInliers = count;
        std::vector<double> errors;
        errors.reserve(heldOutPoints.size());
        for (std::size_t index = 0; index < heldOutPoints.size(); ++index) {
            const ProjectedPoint projected = project(view, heldOutPoints[index]);
            if (!projected.valid) {
                errors.push_back(1.0e9);
                continue;
            }
            errors.push_back(std::hypot(projected.u - heldOutPixels[index].x,
                                        projected.v - heldOutPixels[index].y));
        }
        result.medianPx = percentile(errors, 0.5);
        result.p90Px = percentile(errors, 0.9);
        for (const double error : errors) {
            if (error <= inlierDelta) {
                ++result.heldOutInliers;
            }
        }
        std::vector<double> parallax;
        const Vec3 acceptedCenter = cameraCenter(acceptedPose);
        const Vec3 candidateCenter = cameraCenter(pose);
        for (std::size_t index = 0; index < fitPoints.size(); ++index) {
            parallax.push_back(angleBetween(fitPoints[index] - acceptedCenter,
                                            fitPoints[index] - candidateCenter));
        }
        result.parallaxDeg = percentile(parallax, 0.5);
        result.pose = pose;
        result.ok = true;
        return result;
    };
    std::vector<double> starts{scales[static_cast<std::size_t>(bestStep)]};
    if (scalePrior > 0.0 &&
        std::fabs(std::log(scalePrior / starts.front())) > 0.05) {
        starts.push_back(scalePrior);
    }
    StartResult bestStart;
    for (const double startScale : starts) {
        const StartResult candidate = evaluateStart(startScale);
        if (!candidate.ok) {
            continue;
        }
        if (!bestStart.ok || candidate.fitInliers > bestStart.fitInliers ||
            (candidate.fitInliers == bestStart.fitInliers &&
             candidate.p90Px < bestStart.p90Px)) {
            bestStart = candidate;
        }
    }
    if (!bestStart.ok) {
        estimate.reason = "edge refinement produced no pose";
        return estimate;
    }
    if (!finitePose(bestStart.pose)) {
        estimate.reason = "edge refinement produced a non-finite pose";
        return estimate;
    }
    estimate.pose = bestStart.pose;
    estimate.poseValid = true;
    estimate.fitInliers = bestStart.fitInliers;
    estimate.heldOutInliers = bestStart.heldOutInliers;
    estimate.scale = bestStart.scale;
    estimate.medianPx = bestStart.medianPx;
    estimate.p90Px = bestStart.p90Px;
    estimate.parallaxDeg = bestStart.parallaxDeg;
    if (estimate.fitInliers < std::max(4, static_cast<int>(fitPoints.size()) / 2)) {
        estimate.reason = "refined edge pose lost its fit consensus (" +
                          std::to_string(estimate.fitInliers) + "/" +
                          std::to_string(fitPoints.size()) + ")";
        return estimate;
    }
    if (estimate.medianPx > kMaximumMedianPredictionPx ||
        estimate.p90Px > kMaximumP90PredictionPx) {
        estimate.reason = "held-out edge prediction failed (" +
                          std::to_string(estimate.medianPx) + "/" +
                          std::to_string(estimate.p90Px) + " px)";
        return estimate;
    }
    if (estimate.parallaxDeg < kMinimumParallaxDegrees) {
        estimate.reason = "edge parallax is insufficient or ambiguous";
        return estimate;
    }
    estimate.pose = bestStart.pose;
    estimate.ok = true;
    estimate.reason = "accepted";
    return estimate;
}

// Pooled frontier estimate: a candidate view on a sparse verified graph often has only a
// handful of live (already triangulated) points per edge to accepted partners, below the
// per-edge fit/held-out minima, while the UNION over all its accepted edges is enough to
// fit and independently validate a pose. This pools the per-edge live correspondences
// (deduplicated by model point, split fit/held-out by point identity so no point is in
// both halves), then hypothesizes the candidate pose from (a) each edge's composed
// relative rotation with a bounded metric-scale search scored on the pooled fit points,
// and (b) when at least two edges exist, the least-squares intersection of the edges'
// camera-centre rays (each edge constrains the candidate centre to a line through the
// accepted partner centre). Every hypothesis is refined on the fit half and must pass
// the SAME held-out prediction, consensus and parallax gates as the per-edge path;
// applyInsertion keeps held-out observations out of the fit and BA. RGB-only evidence.
[[nodiscard]] bool solve3(const double matrix[3][3], const double rhs[3], double out[3])
{
    double a[3][4];
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
            a[row][column] = matrix[row][column];
        }
        a[row][3] = rhs[row];
    }
    for (int column = 0; column < 3; ++column) {
        int pivot = column;
        for (int row = column + 1; row < 3; ++row) {
            if (std::fabs(a[row][column]) > std::fabs(a[pivot][column])) {
                pivot = row;
            }
        }
        if (std::fabs(a[pivot][column]) < 1e-18) {
            return false;
        }
        if (pivot != column) {
            for (int k = 0; k < 4; ++k) {
                std::swap(a[pivot][k], a[column][k]);
            }
        }
        for (int row = column + 1; row < 3; ++row) {
            const double factor = a[row][column] / a[column][column];
            for (int k = column; k < 4; ++k) {
                a[row][k] -= factor * a[column][k];
            }
        }
    }
    for (int row = 2; row >= 0; --row) {
        double value = a[row][3];
        for (int column = row + 1; column < 3; ++column) {
            value -= a[row][column] * out[column];
        }
        out[row] = value / a[row][row];
    }
    return std::isfinite(out[0]) && std::isfinite(out[1]) && std::isfinite(out[2]);
}

[[nodiscard]] EdgeEstimate estimatePooledPose(
    std::size_t candidate, const std::vector<std::pair<std::size_t, const VerifiedPair*>>& edges,
    const SfmModel& model, const std::vector<SfmPoint>& points,
    const std::vector<ImageFeatures>& features, const std::vector<int>& trackOfFlat,
    const std::vector<std::size_t>& offsets, const std::vector<int>& pointOfTrack,
    const std::vector<char>& trackCulled, double scalePrior, const AlignOptions& options,
    std::vector<EdgeCorrespondence>& pooledOut, std::size_t& bestPartnerOut)
{
    EdgeEstimate estimate;
    // Pool live correspondences over every accepted edge, deduplicated by model point.
    std::unordered_set<int> seenPoints;
    for (const auto& [partner, pair] : edges) {
        const std::vector<EdgeCorrespondence> perEdge = edgeCorrespondences(
            partner, candidate, *pair, model, points, features, trackOfFlat, offsets,
            pointOfTrack, trackCulled);
        for (const EdgeCorrespondence& correspondence : perEdge) {
            if (correspondence.pointIndex < 0 || !seenPoints.insert(correspondence.pointIndex).second) {
                continue;
            }
            EdgeCorrespondence pooled = correspondence;
            // Disjoint fit/held-out split by point identity (per-edge splits used the
            // partner keypoint, which would leak the same point into both halves).
            const std::uint64_t hash =
                static_cast<std::uint64_t>(static_cast<std::uint32_t>(correspondence.pointIndex)) *
                    2654435761ull;
            pooled.fit = ((hash >> 16) & 1ull) == 0;
            pooledOut.push_back(pooled);
        }
    }
    std::vector<Vec3> fitPoints;
    std::vector<Vec2> fitPixels;
    std::vector<Vec3> heldOutPoints;
    std::vector<Vec2> heldOutPixels;
    for (const EdgeCorrespondence& correspondence : pooledOut) {
        if (correspondence.fit) {
            fitPoints.push_back(correspondence.world);
            fitPixels.push_back(correspondence.pixel);
        } else {
            heldOutPoints.push_back(correspondence.world);
            heldOutPixels.push_back(correspondence.pixel);
        }
    }
    estimate.fitTracks = static_cast<int>(fitPoints.size());
    estimate.heldOutTracks = static_cast<int>(heldOutPoints.size());
    if (estimate.fitTracks < kMinimumFitTracks ||
        estimate.heldOutTracks < kMinimumHeldOutTracks) {
        estimate.reason = "pooled split too small (fit " + std::to_string(estimate.fitTracks) +
                          ", held-out " + std::to_string(estimate.heldOutTracks) + ")";
        return estimate;
    }
    const Camera camera = model.images[candidate].camera;
    const double inlierDelta = options.pnp.inlierPixelThreshold;

    struct EdgeFrame {
        std::size_t partner = 0;
        Mat3 rotation;
        Vec3 offset;
        Vec3 relativeTranslation;
        Vec3 centre0;
        Vec3 centreDir;
        double bestScale = 0.0;
        int bestCount = 0;
        bool scaleAmbiguous = true;
    };
    std::vector<EdgeFrame> frames;
    std::vector<double> depths;
    depths.reserve(fitPoints.size());
    for (const auto& [partner, pair] : edges) {
        Rigid3 relative = pair->worldToCameraSecond;
        if (pair->first != partner) {
            relative = relative.inverse();
        }
        const Rigid3& acceptedPose = model.images[partner].camera.worldToCamera;
        EdgeFrame frame;
        frame.partner = partner;
        frame.rotation = relative.rotation * acceptedPose.rotation;
        frame.offset = relative.rotation * acceptedPose.translation;
        frame.relativeTranslation = relative.translation;
        frame.centre0 = transpose(frame.rotation) * (-1.0 * frame.offset);
        frame.centreDir = transpose(frame.rotation) * (-1.0 * frame.relativeTranslation);
        const double dirNorm = norm(frame.centreDir);
        if (dirNorm > 1e-12) {
            frame.centreDir = frame.centreDir * (1.0 / dirNorm);
        }
        frames.push_back(frame);
    }
    if (frames.empty()) {
        estimate.reason = "pooled: no usable edge frames";
        return estimate;
    }
    for (std::size_t index = 0; index < fitPoints.size(); ++index) {
        const Vec3 cameraPoint = frames.front().offset + frames.front().rotation * fitPoints[index];
        depths.push_back(std::max(1e-6, cameraPoint.z));
    }
    std::sort(depths.begin(), depths.end());
    const double depthReference = depths[depths.size() / 2];
    if (!(depthReference > 0.0)) {
        estimate.reason = "pooled: degenerate fit depths";
        return estimate;
    }
    // Per-edge bounded scale search scored on the pooled fit points (same score and
    // flatness/ambiguity rule as the per-edge path).
    const int steps = 241;
    for (EdgeFrame& frame : frames) {
        std::vector<int> counts(static_cast<std::size_t>(steps), 0);
        std::vector<double> scales(static_cast<std::size_t>(steps), 0.0);
        int bestCount = 0;
        int bestStep = 0;
        for (int step = 0; step < steps; ++step) {
            const double exponent = -3.0 + 5.0 * static_cast<double>(step) /
                                               static_cast<double>(steps - 1);
            const double scale = depthReference * std::pow(10.0, exponent);
            scales[static_cast<std::size_t>(step)] = scale;
            Rigid3 pose;
            pose.rotation = frame.rotation;
            pose.translation = frame.offset + frame.relativeTranslation * scale;
            Camera view = camera;
            view.worldToCamera = pose;
            int count = 0;
            for (std::size_t index = 0; index < fitPoints.size(); ++index) {
                const ProjectedPoint projected = project(view, fitPoints[index]);
                if (projected.valid &&
                    std::hypot(projected.u - fitPixels[index].x,
                               projected.v - fitPixels[index].y) <= inlierDelta) {
                    ++count;
                }
            }
            counts[static_cast<std::size_t>(step)] = count;
            if (count > bestCount) {
                bestCount = count;
                bestStep = step;
            }
        }
        frame.bestScale = scales[static_cast<std::size_t>(bestStep)];
        frame.bestCount = bestCount;
        int lowStep = bestStep;
        int highStep = bestStep;
        const int ambiguityFloor = std::max(1, bestCount - 1);
        for (int step = 0; step < steps; ++step) {
            if (counts[static_cast<std::size_t>(step)] >= ambiguityFloor) {
                lowStep = std::min(lowStep, step);
                highStep = std::max(highStep, step);
            }
        }
        const double logSpan = 5.0 * static_cast<double>(highStep - lowStep) /
                               static_cast<double>(steps - 1);
        frame.scaleAmbiguous = logSpan > kMaximumScaleLogSpan;
    }
    struct Hypothesis {
        Rigid3 startPose;
        std::size_t partner = 0;
        double scale = 0.0;
    };
    std::vector<Hypothesis> hypotheses;
    std::size_t bestEdgeIndex = 0;
    for (std::size_t index = 0; index < frames.size(); ++index) {
        if (frames[index].bestCount > frames[bestEdgeIndex].bestCount) {
            bestEdgeIndex = index;
        }
        if (!frames[index].scaleAmbiguous && frames[index].bestCount > 0) {
            Rigid3 pose;
            pose.rotation = frames[index].rotation;
            pose.translation = frames[index].offset +
                               frames[index].relativeTranslation * frames[index].bestScale;
            hypotheses.push_back({pose, frames[index].partner, frames[index].bestScale});
        }
    }
    if (scalePrior > 0.0 && !hypotheses.empty() &&
        std::fabs(std::log(scalePrior / hypotheses.front().scale)) > 0.05) {
        const EdgeFrame& frame = frames[bestEdgeIndex];
        Rigid3 pose;
        pose.rotation = frame.rotation;
        pose.translation = frame.offset + frame.relativeTranslation * scalePrior;
        hypotheses.push_back({pose, frame.partner, scalePrior});
    }
    // Ray-intersection hypothesis: least-squares candidate centre from the edges' centre
    // lines, with the best edge's rotation. Requires non-parallel rays and small residuals.
    if (frames.size() >= 2) {
        double matrix[3][3] = {};
        double rhs[3] = {};
        double maxRayAngle = 0.0;
        for (std::size_t i = 0; i < frames.size(); ++i) {
            for (std::size_t j = i + 1; j < frames.size(); ++j) {
                maxRayAngle = std::max(
                    maxRayAngle, angleBetween(frames[i].centreDir, frames[j].centreDir));
            }
            const Vec3& v = frames[i].centreDir;
            const double projector[3][3] = {{1.0 - v.x * v.x, -v.x * v.y, -v.x * v.z},
                                            {-v.y * v.x, 1.0 - v.y * v.y, -v.y * v.z},
                                            {-v.z * v.x, -v.z * v.y, 1.0 - v.z * v.z}};
            const double c[3] = {frames[i].centre0.x, frames[i].centre0.y, frames[i].centre0.z};
            for (int row = 0; row < 3; ++row) {
                rhs[row] += projector[row][0] * c[0] + projector[row][1] * c[1] +
                            projector[row][2] * c[2];
                for (int column = 0; column < 3; ++column) {
                    matrix[row][column] += projector[row][column];
                }
            }
        }
        double solution[3] = {};
        if (maxRayAngle >= 2.0 && solve3(matrix, rhs, solution)) {
            const Vec3 centre{solution[0], solution[1], solution[2]};
            std::vector<double> residuals;
            bool positiveScales = true;
            double bestEdgeScale = 0.0;
            for (const EdgeFrame& frame : frames) {
                const Vec3 delta = centre - frame.centre0;
                const double along = dot(delta, frame.centreDir);
                if (!(along > 0.0)) {
                    positiveScales = false;
                }
                if (frame.partner == frames[bestEdgeIndex].partner) {
                    bestEdgeScale = along;
                }
                const Vec3 closest = frame.centre0 + frame.centreDir * along;
                residuals.push_back(norm(centre - closest));
            }
            std::sort(residuals.begin(), residuals.end());
            const double medianResidual = residuals[residuals.size() / 2];
            if (positiveScales && bestEdgeScale > 0.0 &&
                medianResidual <= 0.1 * depthReference) {
                Rigid3 pose;
                pose.rotation = frames[bestEdgeIndex].rotation;
                pose.translation = transpose(pose.rotation) * (-1.0 * centre);
                hypotheses.push_back(
                    {pose, frames[bestEdgeIndex].partner, bestEdgeScale});
            }
        }
    }
    if (hypotheses.empty()) {
        estimate.reason = "pooled: every scale hypothesis is ambiguous";
        return estimate;
    }
    struct StartResult {
        bool ok = false;
        Rigid3 pose;
        std::size_t partner = 0;
        double scale = 0.0;
        int fitInliers = 0;
        int heldOutInliers = 0;
        double medianPx = 0.0;
        double p90Px = 0.0;
        double parallaxDeg = 0.0;
    };
    StartResult best;
    for (const Hypothesis& hypothesis : hypotheses) {
        Rigid3 pose = hypothesis.startPose;
        refineEdgePose(pose, camera, fitPoints, fitPixels, 12.0);
        refineEdgePose(pose, camera, fitPoints, fitPixels, 6.0);
        refineEdgePose(pose, camera, fitPoints, fitPixels, inlierDelta);
        if (!finitePose(pose)) {
            continue;
        }
        Camera view = camera;
        view.worldToCamera = pose;
        StartResult result;
        result.pose = pose;
        result.partner = hypothesis.partner;
        result.scale = hypothesis.scale;
        result.ok = true;
        for (std::size_t index = 0; index < fitPoints.size(); ++index) {
            const ProjectedPoint projected = project(view, fitPoints[index]);
            if (projected.valid &&
                std::hypot(projected.u - fitPixels[index].x,
                           projected.v - fitPixels[index].y) <= inlierDelta) {
                ++result.fitInliers;
            }
        }
        std::vector<double> errors;
        errors.reserve(heldOutPoints.size());
        for (std::size_t index = 0; index < heldOutPoints.size(); ++index) {
            const ProjectedPoint projected = project(view, heldOutPoints[index]);
            if (!projected.valid) {
                errors.push_back(1.0e9);
                continue;
            }
            errors.push_back(std::hypot(projected.u - heldOutPoints[index].x,
                                         projected.v - heldOutPoints[index].y));
        }
        result.medianPx = percentile(errors, 0.5);
        result.p90Px = percentile(errors, 0.9);
        for (const double error : errors) {
            if (error <= inlierDelta) {
                ++result.heldOutInliers;
            }
        }
        const Vec3 acceptedCenter =
            cameraCenter(model.images[hypothesis.partner].camera.worldToCamera);
        const Vec3 candidateCenter = cameraCenter(pose);
        std::vector<double> parallax;
        for (const Vec3& point : fitPoints) {
            parallax.push_back(angleBetween(point - acceptedCenter,
                                             point - candidateCenter));
        }
        result.parallaxDeg = percentile(parallax, 0.5);
        if (!best.ok || result.fitInliers > best.fitInliers ||
            (result.fitInliers == best.fitInliers && result.p90Px < best.p90Px)) {
            best = result;
        }
    }
    if (!best.ok) {
        estimate.reason = "pooled: refinement produced no finite pose";
        return estimate;
    }
    estimate.pose = best.pose;
    estimate.poseValid = true;
    estimate.fitInliers = best.fitInliers;
    estimate.heldOutInliers = best.heldOutInliers;
    estimate.scale = best.scale;
    estimate.medianPx = best.medianPx;
    estimate.p90Px = best.p90Px;
    estimate.parallaxDeg = best.parallaxDeg;
    bestPartnerOut = best.partner;
    if (estimate.fitInliers < std::max(4, static_cast<int>(fitPoints.size()) / 2)) {
        estimate.reason = "pooled pose lost its fit consensus (" +
                          std::to_string(estimate.fitInliers) + "/" +
                          std::to_string(fitPoints.size()) + ")";
        return estimate;
    }
    if (estimate.medianPx > kMaximumMedianPredictionPx ||
        estimate.p90Px > kMaximumP90PredictionPx) {
        estimate.reason = "pooled held-out prediction failed (" +
                          std::to_string(estimate.medianPx) + "/" +
                          std::to_string(estimate.p90Px) + " px)";
        return estimate;
    }
    if (estimate.parallaxDeg < kMinimumParallaxDegrees) {
        estimate.reason = "pooled parallax is insufficient or ambiguous";
        return estimate;
    }
    estimate.ok = true;
    estimate.reason = "accepted (pooled)";
    return estimate;
}

[[nodiscard]] std::size_t supportInState(
    std::size_t image, const FrameState& state, const SfmModel& model,
    const std::vector<ImageFeatures>& features, const std::vector<VerifiedPair>& pairs,
    const std::vector<int>& trackOfFlat, const std::vector<std::size_t>& offsets)
{
    std::unordered_set<std::size_t> direct;
    for (const VerifiedPair& pair : pairs) {
        if (pair.first == image && state.registered[pair.second]) {
            for (const std::uint32_t keypoint : pair.firstIndices) {
                direct.insert(offsets[image] + keypoint);
            }
        } else if (pair.second == image && state.registered[pair.first]) {
            for (const std::uint32_t keypoint : pair.secondIndices) {
                direct.insert(offsets[image] + keypoint);
            }
        }
    }
    std::unordered_set<int> usedPoints;
    std::size_t count = 0;
    for (std::size_t keypoint = 0; keypoint < features[image].keypoints.size(); ++keypoint) {
        if (direct.count(offsets[image] + keypoint) == 0) {
            continue;
        }
        const int track = trackOfFlat[offsets[image] + keypoint];
        if (track < 0 || state.pointOfTrack[static_cast<std::size_t>(track)] < 0) {
            continue;
        }
        if (!usedPoints.insert(state.pointOfTrack[static_cast<std::size_t>(track)]).second) {
            continue;
        }
        ++count;
    }
    return count;
}

[[nodiscard]] bool validateInsertedView(
    const FrameState& trial, const FrameState& accepted, std::size_t image,
    const SfmModel& model, const std::vector<ImageFeatures>& features,
    const std::unordered_map<std::uint64_t, std::size_t>& imageIndex,
    const AlignOptions& options)
{
    Camera camera = model.images[image].camera;
    camera.worldToCamera = trial.poses[image];
    const std::uint64_t imageId = model.images[image].id;
    std::size_t support = 0;
    std::size_t anchored = 0;
    for (const SfmPoint& point : trial.points) {
        const TrackObservation* own = nullptr;
        bool hasAccepted = false;
        for (const TrackObservation& observation : point.observations) {
            if (observation.imageId == imageId) {
                own = &observation;
                continue;
            }
            const auto found = imageIndex.find(observation.imageId);
            if (found != imageIndex.end() && accepted.registered[found->second]) {
                hasAccepted = true;
            }
        }
        if (own == nullptr || own->keypointIndex >= features[image].keypoints.size()) {
            continue;
        }
        const ProjectedPoint projected = project(camera, point.position);
        if (!projected.valid) {
            continue;
        }
        const FeaturePoint& keypoint = features[image].keypoints[own->keypointIndex];
        if (std::hypot(projected.u - keypoint.x, projected.v - keypoint.y) >
            options.pnp.inlierPixelThreshold) {
            continue;
        }
        ++support;
        if (hasAccepted) {
            ++anchored;
        }
    }
    return support >= static_cast<std::size_t>(options.pnp.minimumInliers) &&
           anchored >= static_cast<std::size_t>(kMinimumBridgeAnchoredObservations);
}

[[nodiscard]] int pnpGrowFrontier(
    FrameState& state, const std::vector<char>& eligible, const SfmModel& model,
    const std::vector<ImageFeatures>& features,
    const std::vector<std::vector<std::pair<std::size_t, std::uint32_t>>>& trackList,
    const std::vector<int>& trackOfFlat, const std::vector<std::size_t>& offsets,
    const std::vector<VerifiedPair>& pairs, const TrackPairIndex& trackPairs,
    const AlignOptions& options,
    const std::unordered_map<std::uint64_t, std::size_t>& imageIndex)
{
    int added = 0;
    const double maximumReprojectionPx = 2.0 * options.twoView.inlierPixelThreshold;
    // Guided-matching fallback state (reliable-geometry candidate): when the
    // verified-pair direct PnP fails for a frontier view, its keypoints are
    // matched by descriptor against the keypoints of already-triangulated
    // tracks in registered views. Acceptance below is unchanged (robust PnP
    // inlier gates, trial BA, anchored-support validation), so guided matches
    // only widen the correspondence pool; they never bypass a gate. The whole
    // fallback is inert unless options.guidedFrontierPnp is explicitly set
    // (--guided-frontier-pnp, photos-v9 only); the qualified default path,
    // including the align auto-policy retry that enables the bridge, never
    // sets it.
    struct GuidedEntry {
        int pointIndex = -1;
        const float* descriptor = nullptr;
    };
    std::vector<GuidedEntry> guidedIndex;
    int guidedIndexRound = -1;
    std::unordered_set<std::size_t> guidedAttempted;
    const double kGuidedMinInliers = 12.0;
    for (int round = 0; round < options.maximumRegistrationRounds; ++round) {
        bool grew = false;
        std::vector<std::pair<std::size_t, std::size_t>> pending; // (support, image)
        for (std::size_t image = 0; image < model.images.size(); ++image) {
            if (!eligible[image] || state.registered[image]) {
                continue;
            }
            pending.push_back(
                {supportInState(image, state, model, features, pairs, trackOfFlat, offsets),
                 image});
        }
        std::sort(pending.begin(), pending.end(),
                  [](const std::pair<std::size_t, std::size_t>& a,
                     const std::pair<std::size_t, std::size_t>& b) {
                      if (a.first != b.first) {
                          return a.first > b.first;
                      }
                      return a.second < b.second;
                  });
        for (const auto& entry : pending) {
            const std::size_t image = entry.second;
            if (state.registered[image] ||
                entry.first < static_cast<std::size_t>(options.pnp.minimumInliers)) {
                continue;
            }
            std::unordered_set<std::size_t> direct;
            for (const VerifiedPair& pair : pairs) {
                if (pair.first == image && state.registered[pair.second]) {
                    for (const std::uint32_t keypoint : pair.firstIndices) {
                        direct.insert(offsets[image] + keypoint);
                    }
                } else if (pair.second == image && state.registered[pair.first]) {
                    for (const std::uint32_t keypoint : pair.secondIndices) {
                        direct.insert(offsets[image] + keypoint);
                    }
                }
            }
            std::vector<Vec3> pointCloud;
            std::vector<Vec2> pixels;
            std::vector<std::uint32_t> keypointOfCorrespondence;
            std::vector<int> pointOfCorrespondence;
            std::unordered_set<int> usedPoints;
            for (std::size_t keypoint = 0; keypoint < features[image].keypoints.size();
                 ++keypoint) {
                if (direct.count(offsets[image] + keypoint) == 0) {
                    continue;
                }
                const int track = trackOfFlat[offsets[image] + keypoint];
                if (track < 0) {
                    continue;
                }
                const int pointIndex = state.pointOfTrack[static_cast<std::size_t>(track)];
                if (pointIndex < 0 || !usedPoints.insert(pointIndex).second) {
                    continue;
                }
                const FeaturePoint& feature = features[image].keypoints[keypoint];
                pointCloud.push_back(state.points[static_cast<std::size_t>(pointIndex)].position);
                pixels.push_back({feature.x, feature.y});
                keypointOfCorrespondence.push_back(static_cast<std::uint32_t>(keypoint));
                pointOfCorrespondence.push_back(pointIndex);
            }
            if (pointCloud.size() < static_cast<std::size_t>(options.pnp.minimumInliers)) {
                continue;
            }
            PnpResult pnp =
                options.pnpSolver == PnpSolver::OpenCVMinimal
                    ? solvePnPRobustOpencv(model.images[image].camera.intrinsics, pointCloud,
                                           pixels, options.pnp)
                    : solvePnP(model.images[image].camera.intrinsics, pointCloud, pixels,
                               options.pnp);
            if (std::getenv("ARCMESH_ISLAND_TRACE") != nullptr) {
                std::size_t inliers = 0;
                for (const char flag : pnp.inliers) {
                    inliers += flag != 0 ? 1 : 0;
                }
                std::fprintf(stderr,
                             "[island]   pnp %s support %zu result %s inliers %zu/%zu %s\n",
                             model.images[image].name.c_str(), entry.first,
                             pnp.ok ? "ok" : "fail", inliers, pointCloud.size(),
                             pnp.rejection.c_str());
                std::fflush(stderr);
            }
            if (!pnp.ok && options.guidedFrontierPnp && entry.first >= 4 &&
                guidedAttempted.insert(image).second) {
                // Descriptor-guided correspondences to triangulated tracks.
                if (guidedIndexRound != round) {
                    guidedIndex.clear();
                    for (std::size_t track = 0; track < trackList.size(); ++track) {
                        if (state.pointOfTrack[track] < 0) {
                            continue;
                        }
                        const int pointIndex = state.pointOfTrack[track];
                        for (const auto& observation : trackList[track]) {
                            const std::size_t owner = observation.first;
                            if (owner >= features.size() || !state.registered[owner] ||
                                features[owner].descriptors.size() !=
                                    features[owner].keypoints.size() * 128 ||
                                observation.second >= features[owner].keypoints.size()) {
                                continue;
                            }
                            guidedIndex.push_back(
                                {pointIndex,
                                 features[owner].descriptors.data() +
                                     static_cast<std::size_t>(observation.second) * 128});
                        }
                    }
                    constexpr std::size_t kGuidedIndexCap = 30000;
                    if (guidedIndex.size() > kGuidedIndexCap) {
                        std::vector<GuidedEntry> trimmed;
                        trimmed.reserve(kGuidedIndexCap);
                        const double stride = static_cast<double>(guidedIndex.size()) /
                                              static_cast<double>(kGuidedIndexCap);
                        for (std::size_t index = 0; index < kGuidedIndexCap; ++index) {
                            trimmed.push_back(guidedIndex[static_cast<std::size_t>(
                                static_cast<double>(index) * stride)]);
                        }
                        guidedIndex = std::move(trimmed);
                    }
                    guidedIndexRound = round;
                }
                const ImageFeatures& candidateFeatures = features[image];
                if (!guidedIndex.empty() &&
                    candidateFeatures.descriptors.size() ==
                        candidateFeatures.keypoints.size() * 128) {
                    // Best guided correspondence per triangulated point.
                    std::unordered_map<int, std::pair<double, std::uint32_t>> bestByPoint;
                    for (std::size_t keypoint = 0;
                         keypoint < candidateFeatures.keypoints.size(); ++keypoint) {
                        const float* mine = candidateFeatures.descriptors.data() +
                                            keypoint * 128;
                        double bestDot = -2.0;
                        int bestPoint = -1;
                        double secondDot = -2.0;
                        for (const GuidedEntry& entryGuided : guidedIndex) {
                            double dot = 0.0;
                            for (std::size_t dim = 0; dim < 128; ++dim) {
                                dot += static_cast<double>(mine[dim]) *
                                       static_cast<double>(entryGuided.descriptor[dim]);
                            }
                            if (dot > bestDot) {
                                secondDot = bestDot;
                                bestDot = dot;
                                bestPoint = entryGuided.pointIndex;
                            } else if (entryGuided.pointIndex != bestPoint && dot > secondDot) {
                                secondDot = dot;
                            }
                        }
                        if (bestPoint < 0 || !(secondDot < 2.0)) {
                            continue;
                        }
                        const double distBest = std::sqrt(std::max(0.0, 2.0 - 2.0 * bestDot));
                        const double distSecond =
                            std::sqrt(std::max(0.0, 2.0 - 2.0 * secondDot));
                        if (!(distSecond > 1e-9) || distBest / distSecond >= 0.75) {
                            continue;
                        }
                        const auto [found, inserted] = bestByPoint.try_emplace(
                            bestPoint, std::pair<double, std::uint32_t>{
                                           bestDot, static_cast<std::uint32_t>(keypoint)});
                        if (!inserted && bestDot > found->second.first) {
                            found->second = {bestDot, static_cast<std::uint32_t>(keypoint)};
                        }
                    }
                    if (bestByPoint.size() >= static_cast<std::size_t>(kGuidedMinInliers)) {
                        std::vector<Vec3> guidedCloud;
                        std::vector<Vec2> guidedPixels;
                        std::vector<std::uint32_t> guidedKeypoints;
                        std::vector<int> guidedPoints;
                        guidedCloud.reserve(bestByPoint.size());
                        for (const auto& [pointIndex, best] : bestByPoint) {
                            guidedCloud.push_back(state.points[static_cast<std::size_t>(pointIndex)]
                                                      .position);
                            const FeaturePoint& feature =
                                candidateFeatures.keypoints[best.second];
                            guidedPixels.push_back({feature.x, feature.y});
                            guidedKeypoints.push_back(best.second);
                            guidedPoints.push_back(pointIndex);
                        }
                        const PnpResult guidedPnp =
                            options.pnpSolver == PnpSolver::OpenCVMinimal
                                ? solvePnPRobustOpencv(
                                      model.images[image].camera.intrinsics, guidedCloud,
                                      guidedPixels, options.pnp)
                                : solvePnP(model.images[image].camera.intrinsics, guidedCloud,
                                           guidedPixels, options.pnp);
                        std::size_t guidedInliers = 0;
                        for (const char flag : guidedPnp.inliers) {
                            guidedInliers += flag != 0 ? 1 : 0;
                        }
                        if (guidedPnp.ok &&
                            guidedInliers >= static_cast<std::size_t>(kGuidedMinInliers) &&
                            guidedInliers * 2 >= guidedCloud.size()) {
                            if (std::getenv("ARCMESH_ISLAND_TRACE") != nullptr) {
                                std::fprintf(stderr,
                                             "[island]   guided pnp %s corr %zu inliers %zu\n",
                                             model.images[image].name.c_str(),
                                             guidedCloud.size(), guidedInliers);
                                std::fflush(stderr);
                            }
                            pointCloud = std::move(guidedCloud);
                            pixels = std::move(guidedPixels);
                            keypointOfCorrespondence = std::move(guidedKeypoints);
                            pointOfCorrespondence = std::move(guidedPoints);
                            pnp = guidedPnp;
                        }
                    }
                }
            }
            if (!pnp.ok) {
                continue;
            }
            FrameState trial = state;
            trial.registered[image] = 1;
            trial.poses[image] = pnp.pose;
            ++trial.registeredCount;
            const std::uint64_t imageId = model.images[image].id;
            for (std::size_t correspondence = 0;
                 correspondence < pointOfCorrespondence.size(); ++correspondence) {
                if (correspondence >= pnp.inliers.size() || pnp.inliers[correspondence] == 0) {
                    continue;
                }
                SfmPoint& point = trial.points[static_cast<std::size_t>(
                    pointOfCorrespondence[correspondence])];
                bool present = false;
                for (const TrackObservation& observation : point.observations) {
                    if (observation.imageId == imageId) {
                        present = true;
                        break;
                    }
                }
                if (!present) {
                    point.observations.push_back(
                        {imageId, keypointOfCorrespondence[correspondence]});
                }
            }
            for (std::size_t track = 0; track < trackList.size(); ++track) {
                if (trial.pointOfTrack[track] >= 0) {
                    continue;
                }
                bool hasNew = false;
                for (const auto& observation : trackList[track]) {
                    if (observation.first == image) {
                        hasNew = true;
                        break;
                    }
                }
                if (hasNew) {
                    triangulateTrackInFrame(track, trial, model, features, pairs, trackPairs,
                                               trackList, maximumReprojectionPx);
                }
            }
            std::string bundleReason;
            if (!runFrameBundle(trial, model, features, imageIndex, options, bundleReason)) {
                continue;
            }
            if (!validateInsertedView(trial, state, image, model, features, imageIndex,
                                      options)) {
                continue;
            }
            state = std::move(trial);
            grew = true;
            ++added;
        }
        if (!grew) {
            break;
        }
    }
    return added;
}

struct InsertionEvidence {
    bool accepted = false;
    std::string reason;
    int heldOutTracks = 0;
    int heldOutInliers = 0;
    double heldOutMedianPx = 0.0;
    double heldOutP90Px = 0.0;
};

[[nodiscard]] InsertionEvidence applyInsertion(
    FrameState& state, std::size_t image, const EdgeEstimate& estimate, bool weak,
    const std::vector<EdgeCorrespondence>& correspondences, const SfmModel& model,
    const std::vector<ImageFeatures>& features,
    const std::vector<std::vector<std::pair<std::size_t, std::uint32_t>>>& trackList,
    const std::vector<VerifiedPair>& pairs, const TrackPairIndex& trackPairs,
    const AlignOptions& options,
    const std::unordered_map<std::uint64_t, std::size_t>& imageIndex)
{
    InsertionEvidence evidence;
    if (state.registered[image]) {
        evidence.reason = "view already registered";
        return evidence;
    }
    if (!finitePose(estimate.pose)) {
        evidence.reason = "edge pose is not finite";
        return evidence;
    }
    FrameState trial = state;
    trial.registered[image] = 1;
    trial.poses[image] = estimate.pose;
    ++trial.registeredCount;
    const std::uint64_t imageId = model.images[image].id;
    const double maximumReprojectionPx = 2.0 * options.twoView.inlierPixelThreshold;
    const double initialGate = weak ? 50.0 : maximumReprojectionPx;
    Camera view = model.images[image].camera;
    view.worldToCamera = estimate.pose;
    for (const EdgeCorrespondence& correspondence : correspondences) {
        // Held-out candidate-view observations are NEVER appended before the acceptance
        // decision. Only the fit half participates in triangulation and the insertion BA.
        if (!correspondence.fit) {
            continue;
        }
        if (correspondence.pointIndex < 0 ||
            correspondence.pointIndex >= static_cast<int>(trial.points.size())) {
            continue;
        }
        SfmPoint& point = trial.points[static_cast<std::size_t>(correspondence.pointIndex)];
        bool present = false;
        for (const TrackObservation& observation : point.observations) {
            if (observation.imageId == imageId) {
                present = true;
                break;
            }
        }
        if (present) {
            continue;
        }
        const ProjectedPoint projected = project(view, point.position);
        if (!projected.valid ||
            std::hypot(projected.u - correspondence.pixel.x,
                       projected.v - correspondence.pixel.y) > initialGate) {
            continue;
        }
        point.observations.push_back({imageId, correspondence.keypoint});
    }
    for (std::size_t track = 0; track < trackList.size(); ++track) {
        if (trial.pointOfTrack[track] >= 0) {
            continue;
        }
        bool hasNew = false;
        for (const auto& observation : trackList[track]) {
            if (observation.first == image) {
                hasNew = true;
                break;
            }
        }
        if (hasNew) {
            triangulateTrackInFrame(track, trial, model, features, pairs, trackPairs,
                                       trackList, maximumReprojectionPx);
        }
    }
    std::string bundleReason;
    if (!runFrameBundle(trial, model, features, imageIndex, options, bundleReason)) {
        evidence.reason = bundleReason;
        return evidence;
    }
    if (!validateInsertedView(trial, state, image, model, features, imageIndex, options)) {
        evidence.reason = "inserted view support below the bridge gate";
        return evidence;
    }
    // Post-BA consistency check for every insertion. Held-out candidate observations are
    // still excluded from the fit/BA above; this measures how the accepted main landmarks
    // project into the post-BA camera.
    Camera inserted = model.images[image].camera;
    inserted.worldToCamera = trial.poses[image];
    std::vector<double> heldOutErrors;
    for (const EdgeCorrespondence& correspondence : correspondences) {
        if (correspondence.fit) {
            continue;
        }
        const ProjectedPoint projected = project(inserted, correspondence.world);
        if (!projected.valid) {
            heldOutErrors.push_back(1.0e9);
            continue;
        }
        heldOutErrors.push_back(
            std::hypot(projected.u - correspondence.pixel.x,
                       projected.v - correspondence.pixel.y));
    }
    evidence.heldOutTracks = static_cast<int>(heldOutErrors.size());
    if (evidence.heldOutTracks < kMinimumHeldOutTracks) {
        evidence.reason = "insertion lacks held-out tracks";
        return evidence;
    }
    evidence.heldOutMedianPx = percentile(heldOutErrors, 0.5);
    evidence.heldOutP90Px = percentile(heldOutErrors, 0.9);
    for (const double error : heldOutErrors) {
        if (error <= options.pnp.inlierPixelThreshold) {
            ++evidence.heldOutInliers;
        }
    }
    if (evidence.heldOutMedianPx > kMaximumMedianPredictionPx ||
        evidence.heldOutP90Px > kMaximumP90PredictionPx) {
        evidence.reason = "post-BA held-out prediction failed";
        return evidence;
    }
    state = std::move(trial);
    evidence.accepted = true;
    evidence.reason = "accepted";
    return evidence;
}

} // namespace

IslandBridgeReport bridgeUnregisteredIslands(
    SfmModel& model, std::vector<int>& pointOfTrack, std::vector<char>& trackCulled,
    const std::vector<ImageFeatures>& features, const std::vector<VerifiedPair>& pairs,
    const std::vector<std::vector<std::pair<std::size_t, std::uint32_t>>>& trackList,
    const AlignOptions& options)
{
    IslandBridgeReport report;
    report.enabled = true;
    const bool traceEnabled = std::getenv("ARCMESH_ISLAND_TRACE") != nullptr;
    auto trace = [&](const std::string& message) {
        if (traceEnabled) {
            std::fprintf(stderr, "[island] %s\n", message.c_str());
            std::fflush(stderr);
        }
    };
    if (model.images.empty() || trackList.empty()) {
        report.decision = "no track graph";
        return report;
    }
    const std::vector<std::size_t> offsets = flatOffsets(features);
    const std::vector<int> trackOfFlat = trackOfFlatIndex(trackList, offsets);
    const TrackPairIndex trackPairs =
        buildTrackPairIndex(pairs, trackOfFlat, offsets, trackList.size());
    const std::unordered_map<std::uint64_t, std::size_t> imageIndex =
        imageIndexById(model);

    // Report the unregistered verified components, then recover from the frontier inward.
    UnionFind components(model.images.size());
    for (const VerifiedPair& pair : pairs) {
        if (!model.images[pair.first].registered &&
            !model.images[pair.second].registered) {
            components.unite(pair.first, pair.second);
        }
    }
    std::unordered_map<std::size_t, std::vector<std::size_t>> groups;
    for (std::size_t image = 0; image < model.images.size(); ++image) {
        if (!model.images[image].registered) {
            groups[components.find(image)].push_back(image);
        }
    }
    std::vector<char> eligible(model.images.size(), 0);
    int frontierComponents = 0;
    for (const auto& entry : groups) {
        if (static_cast<int>(entry.second.size()) < kMinimumIslandViews) {
            continue;
        }
        ++report.islandsDetected;
        for (const std::size_t image : entry.second) {
            eligible[image] = 1;
        }
        bool hasFrontier = false;
        for (const std::size_t image : entry.second) {
            for (const VerifiedPair& pair : pairs) {
                if (pair.first != image && pair.second != image) {
                    continue;
                }
                const std::size_t partner = pair.first == image ? pair.second : pair.first;
                if (model.images[partner].registered) {
                    hasFrontier = true;
                    break;
                }
            }
            if (hasFrontier) {
                break;
            }
        }
        if (hasFrontier) {
            ++frontierComponents;
        }
    }
    report.islandsAttempted = frontierComponents;
    if (report.islandsDetected == 0) {
        report.decision = "no unregistered verified island";
        return report;
    }

    const BaResult originalStats = reprojectionStats(
        model.images, model.points, observationsOf(model, features, imageIndex));
    FrameState state;
    state.registered.resize(model.images.size(), 0);
    state.poses.resize(model.images.size(), Rigid3{});
    state.pointOfTrack = pointOfTrack;
    state.points = model.points;
    for (std::size_t image = 0; image < model.images.size(); ++image) {
        state.registered[image] = model.images[image].registered ? 1 : 0;
        state.poses[image] = model.images[image].camera.worldToCamera;
        if (state.registered[image]) {
            ++state.registeredCount;
        }
    }
    int inserted = 0;
    int bridgeTracks = 0;
    int fitTracksSum = 0;
    int heldOutTracksSum = 0;
    int strongInsertionsCount = 0;
    int weakInsertionsCount = 0;
    int pnpGrowthViews = 0;
    int strictHeldOutInliersSum = 0;
    int postBaHeldOutInliersSum = 0;
    bool anyIslandAccepted = false;
    std::vector<double> insertionMedian;
    std::vector<double> insertionP90;
    std::vector<double> postBaMedian;
    std::vector<double> postBaP90;
    std::vector<double> insertionParallax;
    std::vector<double> insertionScale;
    for (int pass = 0; pass < 8; ++pass) {
    for (int round = 0; round < kMaximumInsertions; ++round) {
        // Candidate views with at least one verified edge to an accepted view, ordered by
        // frontier support (number of accepted neighbours, then verified inlier count).
        struct CandidateView {
            std::size_t image = 0;
            std::vector<std::size_t> edges;
            int inlierSupport = 0;
        };
        std::vector<CandidateView> candidates;
        for (std::size_t image = 0; image < model.images.size(); ++image) {
            if (state.registered[image]) {
                continue;
            }
            CandidateView candidate;
            candidate.image = image;
            for (std::size_t pairIndex = 0; pairIndex < pairs.size(); ++pairIndex) {
                const VerifiedPair& pair = pairs[pairIndex];
                const bool firstIsImage = pair.first == image;
                const bool secondIsImage = pair.second == image;
                if (!firstIsImage && !secondIsImage) {
                    continue;
                }
                const std::size_t partner = firstIsImage ? pair.second : pair.first;
                if (!state.registered[partner]) {
                    continue;
                }
                candidate.edges.push_back(pairIndex);
                candidate.inlierSupport += pair.inlierCount;
            }
            if (!candidate.edges.empty()) {
                std::sort(candidate.edges.begin(), candidate.edges.end(),
                          [&pairs](std::size_t a, std::size_t b) {
                              if (pairs[a].inlierCount != pairs[b].inlierCount) {
                                  return pairs[a].inlierCount > pairs[b].inlierCount;
                              }
                              return a < b;
                          });
                candidates.push_back(std::move(candidate));
            }
        }
        if (candidates.empty()) {
            break;
        }
        std::sort(candidates.begin(), candidates.end(),
                  [](const CandidateView& a, const CandidateView& b) {
                      if (a.inlierSupport != b.inlierSupport) {
                          return a.inlierSupport > b.inlierSupport;
                      }
                      return a.image < b.image;
                  });
        bool progress = false;
        for (const CandidateView& candidate : candidates) {
            std::size_t acceptedPartner = 0;
            const VerifiedPair* acceptedEdge = nullptr;
            EdgeEstimate acceptedEstimate;
            std::vector<EdgeCorrespondence> acceptedCorrespondences;
            std::size_t weakPartner = 0;
            const VerifiedPair* weakEdge = nullptr;
            EdgeEstimate weakEstimate;
            bool weak = false;
            for (std::size_t edge = 0;
                 edge < std::min<std::size_t>(kMaximumEdgesPerView, candidate.edges.size());
                 ++edge) {
                const std::size_t pairIndex = candidate.edges[edge];
                const VerifiedPair& pair = pairs[pairIndex];
                const std::size_t partner =
                    pair.first == candidate.image ? pair.second : pair.first;
                trace("try " + model.images[candidate.image].name + " via " +
                      model.images[partner].name + " pair " +
                      std::to_string(pair.first) + "-" + std::to_string(pair.second));
                EdgeEstimate estimate = estimateEdgePose(
                    partner, candidate.image, pair, model, state.points, features,
                    trackOfFlat, offsets, state.pointOfTrack, trackCulled,
                    insertionScale.empty() ? 0.0 : percentile(insertionScale, 0.5), options);
                if (!estimate.ok) {
                    trace(model.images[candidate.image].name + " via " +
                          model.images[partner].name + ": " + estimate.reason);
                    if (weakEdge == nullptr && estimate.poseValid &&
                        estimate.fitTracks >= kMinimumHeldOutTracks &&
                        estimate.heldOutTracks >= kMinimumHeldOutTracks &&
                        estimate.parallaxDeg >= kMinimumParallaxDegrees) {
                        weakEstimate = estimate;
                        weakPartner = partner;
                        weakEdge = &pair;
                    }
                    continue;
                }
                acceptedEstimate = estimate;
                acceptedPartner = partner;
                acceptedEdge = &pair;
                acceptedCorrespondences = edgeCorrespondences(
                    partner, candidate.image, pair, model, state.points, features,
                    trackOfFlat, offsets, state.pointOfTrack, trackCulled);
                break;
            }
            if (acceptedEdge == nullptr) {
                // Pooled frontier estimate: per-edge live support can be a handful of
                // points on a sparse verified graph while the union over all accepted
                // edges is sufficient. Same held-out gates; only reached when no
                // per-edge strong estimate passed, so the per-edge path is unchanged.
                std::vector<std::pair<std::size_t, const VerifiedPair*>> pooledEdges;
                for (std::size_t edge = 0;
                     edge < std::min<std::size_t>(kMaximumEdgesPerView, candidate.edges.size());
                     ++edge) {
                    const VerifiedPair& pair = pairs[candidate.edges[edge]];
                    const std::size_t partner =
                        pair.first == candidate.image ? pair.second : pair.first;
                    pooledEdges.push_back({partner, &pair});
                }
                std::vector<EdgeCorrespondence> pooledCorrespondences;
                std::size_t pooledPartner = 0;
                const EdgeEstimate pooled = estimatePooledPose(
                    candidate.image, pooledEdges, model, state.points, features, trackOfFlat,
                    offsets, state.pointOfTrack, trackCulled,
                    insertionScale.empty() ? 0.0 : percentile(insertionScale, 0.5), options,
                    pooledCorrespondences, pooledPartner);
                trace(model.images[candidate.image].name + " pooled: " + pooled.reason);
                if (pooled.ok) {
                    acceptedEstimate = pooled;
                    acceptedPartner = pooledPartner;
                    for (const auto& [partner, pair] : pooledEdges) {
                        if (partner == pooledPartner) {
                            acceptedEdge = pair;
                            break;
                        }
                    }
                    acceptedCorrespondences = pooledCorrespondences;
                } else if (pooled.poseValid &&
                           pooled.fitTracks >= kMinimumHeldOutTracks &&
                           pooled.heldOutTracks >= kMinimumHeldOutTracks &&
                           pooled.parallaxDeg >= kMinimumParallaxDegrees &&
                           weakEdge == nullptr) {
                    acceptedEstimate = pooled;
                    acceptedPartner = pooledPartner;
                    for (const auto& [partner, pair] : pooledEdges) {
                        if (partner == pooledPartner) {
                            acceptedEdge = pair;
                            break;
                        }
                    }
                    weak = true;
                    acceptedCorrespondences = pooledCorrespondences;
                }
            }
            if (acceptedEdge == nullptr) {
                if (weakEdge == nullptr) {
                    continue;
                }
                acceptedEstimate = weakEstimate;
                acceptedPartner = weakPartner;
                acceptedEdge = weakEdge;
                weak = true;
                acceptedCorrespondences = edgeCorrespondences(
                    acceptedPartner, candidate.image, *acceptedEdge, model, state.points,
                    features, trackOfFlat, offsets, state.pointOfTrack, trackCulled);
            }
            const InsertionEvidence insertion = applyInsertion(
                state, candidate.image, acceptedEstimate, weak, acceptedCorrespondences,
                model, features, trackList, pairs, trackPairs, options, imageIndex);
            if (!insertion.accepted) {
                trace(model.images[candidate.image].name + ": insertion rejected: " +
                      insertion.reason);
                continue;
            }
            ++inserted;
            anyIslandAccepted = true;
            report.addedViews = inserted;
            bridgeTracks += static_cast<int>(acceptedCorrespondences.size());
            fitTracksSum += acceptedEstimate.fitTracks;
            heldOutTracksSum += insertion.heldOutTracks;
            if (weak) {
                ++weakInsertionsCount;
            } else {
                ++strongInsertionsCount;
                strictHeldOutInliersSum += acceptedEstimate.heldOutInliers;
                insertionMedian.push_back(acceptedEstimate.medianPx);
                insertionP90.push_back(acceptedEstimate.p90Px);
            }
            postBaMedian.push_back(insertion.heldOutMedianPx);
            postBaP90.push_back(insertion.heldOutP90Px);
            postBaHeldOutInliersSum += insertion.heldOutInliers;
            insertionParallax.push_back(acceptedEstimate.parallaxDeg);
            insertionScale.push_back(acceptedEstimate.scale);
            report.details.push_back(
                std::string(weak ? "weak joint-BA " : "strong ") +
                model.images[candidate.image].name + " from " +
                model.images[acceptedPartner].name + ": fit " +
                std::to_string(acceptedEstimate.fitInliers) + "/" +
                std::to_string(acceptedEstimate.fitTracks) + ", " +
                (weak ? "post-BA held-out " : "strict pre-BA held-out ") +
                std::to_string(acceptedEstimate.heldOutTracks) + " " +
                std::to_string(weak ? insertion.heldOutMedianPx
                                    : acceptedEstimate.medianPx) + "/" +
                std::to_string(weak ? insertion.heldOutP90Px
                                    : acceptedEstimate.p90Px) + " px, post-BA " +
                std::to_string(insertion.heldOutMedianPx) + "/" +
                std::to_string(insertion.heldOutP90Px) + " px, parallax " +
                std::to_string(acceptedEstimate.parallaxDeg) + " deg, scale " +
                std::to_string(acceptedEstimate.scale));
            trace(model.images[candidate.image].name + ": inserted via " +
                  model.images[acceptedPartner].name + " (" +
                  std::to_string(weak ? insertion.heldOutMedianPx
                                      : acceptedEstimate.medianPx) + "/" +
                  std::to_string(weak ? insertion.heldOutP90Px
                                      : acceptedEstimate.p90Px) + " px held-out)");
            progress = true;
            break;
        }
        if (!progress) {
            break;
        }
    }
    trace("pnp growth begin");
    const int pnpAdded = pnpGrowFrontier(state, eligible, model, features, trackList,
                                         trackOfFlat, offsets, pairs, trackPairs, options,
                                         imageIndex);
    trace("pnp growth end " + std::to_string(pnpAdded));
    if (pnpAdded == 0) {
        break;
    }
    inserted += pnpAdded;
    pnpGrowthViews += pnpAdded;
    anyIslandAccepted = true;
    report.addedViews = inserted;
    report.details.push_back("pnp frontier growth accepted " + std::to_string(pnpAdded) +
                             " view(s) (support-only; no held-out claim)");
    trace("pnp growth added " + std::to_string(pnpAdded) + " view(s)");
    } // pass
    report.bridgeTracks = bridgeTracks;
    report.fitTracks = fitTracksSum;
    report.heldOutTracks = heldOutTracksSum;
    report.strongInsertions = strongInsertionsCount;
    report.weakInsertions = weakInsertionsCount;
    report.pnpGrowthViews = pnpGrowthViews;
    report.strictHeldOutInliers = strictHeldOutInliersSum;
    report.strictHeldOutMedianPx = percentile(insertionMedian, 0.5);
    report.strictHeldOutP90Px = percentile(insertionP90, 0.9);
    report.postBaHeldOutInliers = postBaHeldOutInliersSum;
    report.postBaHeldOutMedianPx = percentile(postBaMedian, 0.5);
    report.postBaHeldOutP90Px = percentile(postBaP90, 0.9);
    report.heldOutInliers = strictHeldOutInliersSum;
    report.heldOutMedianPx = report.strictHeldOutMedianPx;
    report.heldOutP90Px = report.strictHeldOutP90Px;
    report.heldOutStage = "strict=pre-BA fit-pose held-out for strong insertions; post-BA=consistency check with held-out candidate observations excluded from the insertion fit/BA";
    report.islandsBootstrapped = anyIslandAccepted ? 1 : 0;
    report.islandsAccepted = anyIslandAccepted ? 1 : 0;
    report.scale = percentile(insertionScale, 0.5);
    report.parallaxMedianDeg = percentile(insertionParallax, 0.5);
    if (inserted == 0) {
        report.decision = "no frontier view passed the independent bridge test";
        return report;
    }
    const double originalMean = originalStats.ok ? originalStats.meanReprojectionError : 0.0;
    SfmModel finalModel = model;
    for (std::size_t image = 0; image < finalModel.images.size(); ++image) {
        finalModel.images[image].registered = state.registered[image] != 0;
        if (finalModel.images[image].registered) {
            finalModel.images[image].camera.worldToCamera = state.poses[image];
        }
    }
    finalModel.points = state.points;
    const std::vector<BaObservation> finalObservations =
        observationsOf(finalModel, features, imageIndex);
    const BaResult postStats =
        reprojectionStats(finalModel.images, finalModel.points, finalObservations);
    const double allowedMean = std::max(1.5 * originalMean, originalMean + 0.5);
    if (!postStats.ok || postStats.meanReprojectionError > allowedMean) {
        report.decision = "frontier growth regressed the whole-model reprojection";
        return report;
    }
    model = std::move(finalModel);
    pointOfTrack = std::move(state.pointOfTrack);
    model.registeredCount = 0;
    for (const SfmImage& image : model.images) {
        if (image.registered) {
            ++model.registeredCount;
        }
    }
    model.meanReprojectionError = postStats.meanReprojectionError;
    model.medianReprojectionError = postStats.medianReprojectionError;
    report.decision = "accepted " + std::to_string(inserted) +
                      " frontier view(s): " + std::to_string(strongInsertionsCount) +
                      " strong held-out, " + std::to_string(weakInsertionsCount) +
                      " weak joint-BA, " + std::to_string(pnpGrowthViews) +
                      " support-only PnP growth";
    return report;
}

} // namespace arcmesh::sfm
