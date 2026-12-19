#include "sfm/verify_opencv.h"

#ifdef ARCMESH_HAVE_OPENCV
#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>

#include <random>
#endif

#include "geometry/camera.h"
#include "geometry/math.h"
#include "geometry/se3.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace arcmesh::sfm {

#ifdef ARCMESH_HAVE_OPENCV
namespace {

Mat3 pinholeMatrixCv(const Intrinsics& intrinsics)
{
    Mat3 k{};
    k.at(0, 0) = intrinsics.fx;
    k.at(1, 1) = intrinsics.fy;
    k.at(0, 2) = intrinsics.cx;
    k.at(1, 2) = intrinsics.cy;
    k.at(2, 2) = 1.0;
    return k;
}

} // namespace
#endif

#ifdef ARCMESH_HAVE_OPENCV
namespace {

// Scores one candidate pose with the native projector (RADIAL honored, pixel-center
// convention identical to BA) and counts positive-depth inliers at the pixel gate.
[[nodiscard]] std::size_t countPoseInliers(const Intrinsics& intrinsics, const Rigid3& pose,
                                           const std::vector<Vec3>& points,
                                           const std::vector<Vec2>& observations,
                                           double thresholdSquared, std::vector<char>& flags)
{
    Camera camera;
    camera.intrinsics = intrinsics;
    camera.worldToCamera = pose;
    flags.assign(points.size(), 0);
    std::size_t count = 0;
    for (std::size_t i = 0; i < points.size(); ++i) {
        const Vec3 inCamera = pose.apply(points[i]);
        if (inCamera.z <= 1e-9) {
            continue;
        }
        const ProjectedPoint projected = project(camera, points[i]);
        if (!projected.valid) {
            continue;
        }
        const double dx = projected.u - observations[i].x;
        const double dy = projected.v - observations[i].y;
        if (dx * dx + dy * dy <= thresholdSquared) {
            flags[i] = 1;
            ++count;
        }
    }
    return count;
}

[[nodiscard]] Rigid3 poseFromCv(const cv::Mat& rvec, const cv::Mat& tvec)
{
    cv::Mat rotationCv;
    cv::Rodrigues(rvec, rotationCv);
    Rigid3 pose;
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
            pose.rotation.at(static_cast<std::size_t>(row), static_cast<std::size_t>(col)) =
                rotationCv.at<double>(row, col);
        }
    }
    pose.translation = {tvec.at<double>(0), tvec.at<double>(1), tvec.at<double>(2)};
    return pose;
}

} // namespace

PnpResult solvePnPRobustOpencv(const Intrinsics& intrinsics, const std::vector<Vec3>& points,
                               const std::vector<Vec2>& observations, const PnpOptions& options)
{
    PnpResult result;
    if (points.size() != observations.size() || points.size() < 4 ||
        points.size() < static_cast<std::size_t>(options.minimumInliers)) {
        result.rejection = "too few 2D-3D correspondences for P3P resection (" +
                           std::to_string(points.size()) + ")";
        return result;
    }
    cv::Mat cameraMatrix = (cv::Mat_<double>(3, 3) << intrinsics.fx, 0.0, intrinsics.cx,
                            0.0, intrinsics.fy, intrinsics.cy, 0.0, 0.0, 1.0);
    cv::Mat distCoeffs = cv::Mat::zeros(4, 1, CV_64F);
    if (intrinsics.model == CameraModel::radialTangential) {
        distCoeffs.at<double>(0) = intrinsics.k1;
        distCoeffs.at<double>(1) = intrinsics.k2;
        distCoeffs.at<double>(2) = intrinsics.p1;
        distCoeffs.at<double>(3) = intrinsics.p2;
    }
    const int n = static_cast<int>(points.size());
    cv::Mat objectPoints(n, 3, CV_64F);
    cv::Mat imagePoints(n, 2, CV_64F);
    for (int i = 0; i < n; ++i) {
        const std::size_t index = static_cast<std::size_t>(i);
        objectPoints.at<double>(i, 0) = points[index].x;
        objectPoints.at<double>(i, 1) = points[index].y;
        objectPoints.at<double>(i, 2) = points[index].z;
        imagePoints.at<double>(i, 0) = observations[index].x;
        imagePoints.at<double>(i, 1) = observations[index].y;
    }
    // Deterministic hypothesis order: fixed seed, 4-point minimal samples. A 4-point P3P
    // sample has a far higher all-inlier probability than a 6-point DLT sample, so a small
    // bounded budget (<= 300) is already generous; this keeps the growth loop affordable.
    std::mt19937_64 rng(0x9e3779b97f4a7c15ull);
    const double thresholdSquared = options.inlierPixelThreshold * options.inlierPixelThreshold;
    const int iterationBudget = std::min(options.maxRansacIterations, 48);
    std::size_t bestCount = 0;
    Rigid3 bestPose;
    std::vector<char> bestFlags;
    // Early exit once a solid consensus exists (>= half the correspondences, at least twice
    // the gate): easy views stop after a few hypotheses; only genuinely contested views
    // (the frontier) spend the whole budget.
    const std::size_t earlyExit = std::max<std::size_t>(
        2 * static_cast<std::size_t>(options.minimumInliers), points.size() / 3);
    for (int iteration = 0; iteration < iterationBudget; ++iteration) {
        if (bestCount >= earlyExit) {
            break;
        }
        std::vector<char> chosen(points.size(), 0);
        cv::Mat sampleObject(4, 3, CV_64F);
        cv::Mat sampleImage(4, 2, CV_64F);
        for (int k = 0; k < 4; ++k) {
            std::size_t index = 0;
            do {
                index = static_cast<std::size_t>(rng() % points.size());
            } while (chosen[index] != 0);
            chosen[index] = 1;
            sampleObject.at<double>(k, 0) = points[index].x;
            sampleObject.at<double>(k, 1) = points[index].y;
            sampleObject.at<double>(k, 2) = points[index].z;
            sampleImage.at<double>(k, 0) = observations[index].x;
            sampleImage.at<double>(k, 1) = observations[index].y;
        }
        std::vector<cv::Mat> rvecs;
        std::vector<cv::Mat> tvecs;
        try {
            cv::solvePnPGeneric(sampleObject, sampleImage, cameraMatrix, distCoeffs, rvecs, tvecs,
                                false, cv::SOLVEPNP_P3P);
        } catch (const cv::Exception&) {
            continue;
        }
        for (std::size_t solution = 0; solution < rvecs.size(); ++solution) {
            const Rigid3 pose = poseFromCv(rvecs[solution], tvecs[solution]);
            std::vector<char> flags;
            const std::size_t count =
                countPoseInliers(intrinsics, pose, points, observations, thresholdSquared, flags);
            if (count > bestCount) {
                bestCount = count;
                bestPose = pose;
                bestFlags = flags;
            }
        }
    }
    if (bestCount < static_cast<std::size_t>(options.minimumInliers)) {
        result.rejection = "P3P RANSAC kept " + std::to_string(bestCount) + " inliers, need " +
                           std::to_string(options.minimumInliers);
        return result;
    }
    // Refine on the consensus set with the iterative solver, then re-evaluate all points.
    std::vector<Vec3> inlierPoints;
    std::vector<Vec2> inlierObservations;
    for (std::size_t i = 0; i < points.size(); ++i) {
        if (bestFlags[i] != 0) {
            inlierPoints.push_back(points[i]);
            inlierObservations.push_back(observations[i]);
        }
    }
    const int inlierCount = static_cast<int>(inlierPoints.size());
    cv::Mat inlierObject(inlierCount, 3, CV_64F);
    cv::Mat inlierImage(inlierCount, 2, CV_64F);
    for (int i = 0; i < inlierCount; ++i) {
        const std::size_t index = static_cast<std::size_t>(i);
        inlierObject.at<double>(i, 0) = inlierPoints[index].x;
        inlierObject.at<double>(i, 1) = inlierPoints[index].y;
        inlierObject.at<double>(i, 2) = inlierPoints[index].z;
        inlierImage.at<double>(i, 0) = inlierObservations[index].x;
        inlierImage.at<double>(i, 1) = inlierObservations[index].y;
    }
    Rigid3 refinedPose = bestPose;
    try {
        cv::Mat guessRvec;
        cv::Mat rotationCv(3, 3, CV_64F);
        for (int row = 0; row < 3; ++row) {
            for (int col = 0; col < 3; ++col) {
                rotationCv.at<double>(row, col) =
                    bestPose.rotation.at(static_cast<std::size_t>(row), static_cast<std::size_t>(col));
            }
        }
        cv::Rodrigues(rotationCv, guessRvec);
        cv::Mat guessTvec = (cv::Mat_<double>(3, 1) << bestPose.translation.x,
                             bestPose.translation.y, bestPose.translation.z);
        if (cv::solvePnP(inlierObject, inlierImage, cameraMatrix, distCoeffs, guessRvec,
                         guessTvec, true, cv::SOLVEPNP_ITERATIVE)) {
            refinedPose = poseFromCv(guessRvec, guessTvec);
        }
    } catch (const cv::Exception&) {
        // keep the RANSAC consensus pose
    }
    std::vector<char> flags;
    const std::size_t count =
        countPoseInliers(intrinsics, refinedPose, points, observations, thresholdSquared, flags);
    if (count < static_cast<std::size_t>(options.minimumInliers)) {
        result.rejection =
            "refined P3P resection kept only " + std::to_string(count) + " inliers";
        return result;
    }
    result.ok = true;
    result.pose = refinedPose;
    result.inliers = flags;
    double sum = 0.0;
    std::size_t counted = 0;
    Camera camera;
    camera.intrinsics = intrinsics;
    camera.worldToCamera = refinedPose;
    for (std::size_t i = 0; i < points.size(); ++i) {
        if (flags[i] == 0) {
            continue;
        }
        const ProjectedPoint projected = project(camera, points[i]);
        if (!projected.valid) {
            continue;
        }
        sum += std::hypot(projected.u - observations[i].x, projected.v - observations[i].y);
        ++counted;
    }
    result.meanReprojectionError = counted > 0 ? sum / static_cast<double>(counted) : 0.0;
    return result;
}
#else
PnpResult solvePnPRobustOpencv(const Intrinsics&, const std::vector<Vec3>&,
                               const std::vector<Vec2>&, const PnpOptions&)
{
    throw std::runtime_error(
        "the opencv P3P resection requires a build with the pinned OpenCV pack (ARCMESH_HAVE_OPENCV)");
}
#endif

bool opencvVerifierAvailable()
{
#ifdef ARCMESH_HAVE_OPENCV
    return true;
#else
    return false;
#endif
}

FundamentalEstimate estimateFundamentalRansacOpencv(
    const std::vector<FeaturePoint>& firstKeypoints,
    const std::vector<FeaturePoint>& secondKeypoints,
    const std::vector<std::pair<std::uint32_t, std::uint32_t>>& matches,
    const TwoViewOptions& options)
{
    FundamentalEstimate result;
#ifdef ARCMESH_HAVE_OPENCV
    if (matches.size() < 8) {
        result.rejection = "too few matches for verification (" +
                           std::to_string(matches.size()) + " < 8)";
        return result;
    }
    std::vector<cv::Point2d> first(matches.size());
    std::vector<cv::Point2d> second(matches.size());
    for (std::size_t index = 0; index < matches.size(); ++index) {
        const FeaturePoint& a = firstKeypoints[matches[index].first];
        const FeaturePoint& b = secondKeypoints[matches[index].second];
        first[index] = {a.x, a.y};
        second[index] = {b.x, b.y};
    }
    // Pixel-unit RANSAC threshold, the same units as the native Sampson threshold.
    cv::Mat mask;
    cv::Mat fundamentalCv = cv::findFundamentalMat(first, second, cv::FM_RANSAC,
                                                   options.inlierPixelThreshold, 0.999, mask);
    if (fundamentalCv.empty()) {
        result.rejection = "opencv findFundamentalMat found no fundamental matrix";
        return result;
    }
    // One local-optimization refit on the RANSAC inliers, as in the native estimator.
    std::vector<cv::Point2d> inlierFirst;
    std::vector<cv::Point2d> inlierSecond;
    for (std::size_t index = 0; index < matches.size(); ++index) {
        if (mask.at<unsigned char>(static_cast<int>(index)) != 0) {
            inlierFirst.push_back(first[index]);
            inlierSecond.push_back(second[index]);
        }
    }
    if (inlierFirst.size() >= 8) {
        cv::Mat refit = cv::findFundamentalMat(inlierFirst, inlierSecond, cv::FM_RANSAC,
                                               options.inlierPixelThreshold, 0.999);
        if (!refit.empty()) {
            fundamentalCv = refit;
            mask = cv::Mat::ones(static_cast<int>(matches.size()), 1, CV_8U);
            for (std::size_t index = 0; index < matches.size(); ++index) {
                // Recount inliers of the refit model over the full match set.
                const cv::Mat p1 = (cv::Mat_<double>(3, 1) << first[index].x, first[index].y, 1.0);
                const cv::Mat p2 = (cv::Mat_<double>(3, 1) << second[index].x, second[index].y, 1.0);
                const cv::Mat product = p2.t() * fundamentalCv * p1;
                const double value = product.at<double>(0, 0);
                // Sampson-style denominator in pixel units.
                const cv::Mat f1 = fundamentalCv * p1;
                const cv::Mat f2 = fundamentalCv.t() * p2;
                const double denom = f1.at<double>(0) * f1.at<double>(0) +
                                     f1.at<double>(1) * f1.at<double>(1) +
                                     f2.at<double>(0) * f2.at<double>(0) +
                                     f2.at<double>(1) * f2.at<double>(1);
                const double sampson = denom > 0.0 ? value * value / denom : 1e30;
                mask.at<unsigned char>(static_cast<int>(index)) =
                    sampson <= options.inlierPixelThreshold * options.inlierPixelThreshold ? 1 : 0;
            }
        }
    }
    result.fundamental = Mat3{};
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            result.fundamental.at(row, column) =
                fundamentalCv.at<double>(static_cast<int>(row), static_cast<int>(column));
        }
    }
    if (!isFinite(result.fundamental)) {
        result.rejection = "opencv findFundamentalMat returned a non-finite matrix";
        return result;
    }
    result.inliers.assign(matches.size(), 0);
    double sum = 0.0;
    std::size_t count = 0;
    for (std::size_t index = 0; index < matches.size(); ++index) {
        const Vec2 a{first[index].x, first[index].y};
        const Vec2 b{second[index].x, second[index].y};
        const double error = sampsonError(result.fundamental, a, b);
        if (mask.at<unsigned char>(static_cast<int>(index)) != 0 &&
            error <= options.inlierPixelThreshold * options.inlierPixelThreshold) {
            result.inliers[index] = 1;
            sum += error;
            ++count;
        }
    }
    result.inlierCount = count;
    result.meanSampsonError =
        count > 0 ? std::sqrt(sum / static_cast<double>(count)) : 0.0;
    if (count < static_cast<std::size_t>(options.minimumInliers)) {
        result.ok = false;
        result.rejection = "opencv fundamental RANSAC kept " + std::to_string(count) +
                           " inliers, need " + std::to_string(options.minimumInliers);
        return result;
    }
    result.ok = true;
    return result;
#else
    (void)firstKeypoints;
    (void)secondKeypoints;
    (void)matches;
    (void)options;
    result.rejection =
        "the opencv fundamental estimator requires ARCMESH_HAVE_OPENCV";
    return result;
#endif
}

#ifdef ARCMESH_HAVE_OPENCV
Mat3 nearestRotation(const cv::Mat& matrix)
{
    cv::Mat u;
    cv::Mat w;
    cv::Mat vt;
    cv::SVD::compute(matrix, w, u, vt, cv::SVD::FULL_UV);
    cv::Mat rotation = u * vt;
    if (cv::determinant(rotation) < 0.0) {
        cv::Mat u2 = u.clone();
        u2.col(2) = -u2.col(2);
        rotation = u2 * vt;
    }
    Mat3 out;
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
            out.at(static_cast<std::size_t>(row), static_cast<std::size_t>(col)) =
                rotation.at<double>(row, col);
        }
    }
    return out;
}

struct PoseSupport {
    std::size_t supported = 0;
    std::vector<char> inliers;
    double meanSampson = 0.0;
    double medianDepth = 0.0;
    double medianAngle = 0.0;
};

// Native geometric support of one candidate pose over all raw matches. The gates are
// identical to the historical support pass: valid triangulation, positive depth in both
// cameras, bounded reprojection in both views, and Sampson through the pose-consistent F.
PoseSupport evaluatePoseSupport(const Intrinsics& firstIntrinsics,
                                const Intrinsics& secondIntrinsics,
                                const std::vector<Vec2>& firstPx,
                                const std::vector<Vec2>& secondPx,
                                const Rigid3& pose, const TwoViewOptions& options)
{
    PoseSupport support;
    support.inliers.assign(firstPx.size(), 0);
    const double inlierThreshold =
        options.inlierPixelThreshold * options.inlierPixelThreshold;
    const double reprojectionLimitPx = options.inlierPixelThreshold;
    const Rigid3 identityPose{identity3(), {0.0, 0.0, 0.0}};
    const Mat3 poseEssential = skew(pose.translation) * pose.rotation;
    const Mat3 poseFundamental =
        fundamentalFromEssential(poseEssential, firstIntrinsics, secondIntrinsics);
    auto pixelOf = [](const Intrinsics& intrinsics, const Rigid3& p, const Vec3& world,
                      double& u, double& v) {
        const Vec3 inCamera = p.apply(world);
        if (!(inCamera.z > 1e-9)) {
            return false;
        }
        u = intrinsics.fx * inCamera.x / inCamera.z + intrinsics.cx;
        v = intrinsics.fy * inCamera.y / inCamera.z + intrinsics.cy;
        return true;
    };
    std::vector<double> depths;
    std::vector<double> angles;
    const Vec3 secondCenter = transpose(pose.rotation) * (-1.0 * pose.translation);
    double sum = 0.0;
    for (std::size_t index = 0; index < firstPx.size(); ++index) {
        const double sampson =
            sampsonError(poseFundamental, firstPx[index], secondPx[index]);
        if (sampson > inlierThreshold) {
            continue;
        }
        Vec3 world;
        if (!triangulatePoint(firstIntrinsics, identityPose, secondIntrinsics, pose,
                              firstPx[index], secondPx[index], world)) {
            continue;
        }
        if (!(world.z > 0.0) || !(pose.apply(world).z > 0.0)) {
            continue;
        }
        double u = 0.0;
        double v = 0.0;
        if (!pixelOf(firstIntrinsics, identityPose, world, u, v) ||
            std::hypot(u - firstPx[index].x, v - firstPx[index].y) >
                reprojectionLimitPx) {
            continue;
        }
        if (!pixelOf(secondIntrinsics, pose, world, u, v) ||
            std::hypot(u - secondPx[index].x, v - secondPx[index].y) >
                reprojectionLimitPx) {
            continue;
        }
        support.inliers[index] = 1;
        ++support.supported;
        depths.push_back(world.z);
        sum += sampson;
        const Vec3 rayFirst = normalized(world);
        const Vec3 raySecond = normalized(world - secondCenter);
        const double cosine = std::min(1.0, std::max(-1.0, dot(rayFirst, raySecond)));
        angles.push_back(std::acos(cosine) * 180.0 / 3.14159265358979323846);
    }
    support.meanSampson =
        support.supported > 0
            ? std::sqrt(sum / static_cast<double>(support.supported))
            : 0.0;
    if (!depths.empty()) {
        std::sort(depths.begin(), depths.end());
        support.medianDepth = depths[depths.size() / 2];
    }
    if (!angles.empty()) {
        std::sort(angles.begin(), angles.end());
        support.medianAngle = angles[angles.size() / 2];
    }
    return support;
}

PairRefitGate gateOf(const PoseSupport& support, const Rigid3& pose)
{
    PairRefitGate gate;
    gate.supported = support.supported;
    gate.baselineRatio = support.medianDepth > 0.0
                             ? norm(pose.translation) / support.medianDepth
                             : std::numeric_limits<double>::infinity();
    gate.medianAngleDeg = support.medianAngle;
    gate.meanSampson = support.meanSampson;
    return gate;
}
#endif

bool pairGatePasses(const PairRefitGate& gate, const TwoViewOptions& options)
{
    return gate.supported >= static_cast<std::size_t>(options.minimumInliers) &&
           gate.baselineRatio >= options.minimumBaselineRatio &&
           gate.medianAngleDeg >= options.minimumTriangulationAngleDegrees;
}

bool pairRefitAccepted(const PairRefitGate& original, const PairRefitGate& refit,
                       const TwoViewOptions& options)
{
    if (!pairGatePasses(refit, options)) return false;
    if (!pairGatePasses(original, options)) return true;
    if (refit.supported != original.supported) {
        return refit.supported > original.supported;
    }
    return refit.meanSampson + 1e-9 < original.meanSampson;
}

TwoViewResult verifyPairOpencv(const Intrinsics& firstIntrinsics,
                               const Intrinsics& secondIntrinsics,
                               const std::vector<FeaturePoint>& firstKeypoints,
                               const std::vector<FeaturePoint>& secondKeypoints,
                               const std::vector<std::pair<std::uint32_t, std::uint32_t>>& matches,
                               const TwoViewOptions& options,
                               const FundamentalEstimate* sharedFundamental,
                               PairRefitProposal* refitProposal)
{
    TwoViewResult result;
    if (refitProposal != nullptr) {
        *refitProposal = {};
    }
#ifdef ARCMESH_HAVE_OPENCV
    if (matches.size() < 8) {
        result.rejection = "too few matches for verification (" + std::to_string(matches.size()) +
                           " < 8)";
        return result;
    }
    std::vector<cv::Point2d> first(matches.size());
    std::vector<cv::Point2d> second(matches.size());
    for (std::size_t index = 0; index < matches.size(); ++index) {
        const FeaturePoint& a = firstKeypoints[matches[index].first];
        const FeaturePoint& b = secondKeypoints[matches[index].second];
        first[index] = {a.x, a.y};
        second[index] = {b.x, b.y};
    }
    // Early reject from a shared focal-free fundamental when the driver provides one.
    if (sharedFundamental != nullptr && !sharedFundamental->ok) {
        result.rejection = sharedFundamental->rejection;
        return result;
    }
    // 5-point Stewenius RANSAC on the camera-normalized correspondences; the threshold is
    // the maximum point-to-epipolar-line distance in pixels, the same pixel units as the
    // native Sampson threshold.
    cv::Mat cameraMatrix = (cv::Mat_<double>(3, 3) << firstIntrinsics.fx, 0.0, firstIntrinsics.cx,
                            0.0, firstIntrinsics.fy, firstIntrinsics.cy, 0.0, 0.0, 1.0);
    cv::Mat essentialCv;
    cv::Mat mask;
    essentialCv = cv::findEssentialMat(first, second, cameraMatrix, cv::RANSAC, 0.99,
                                       options.inlierPixelThreshold, mask);
    if (essentialCv.empty()) {
        result.rejection = "opencv findEssentialMat found no essential matrix";
        return result;
    }
    cv::Mat rotationCv;
    cv::Mat translationCv;
    const int cheiralityInliers = static_cast<int>(cv::recoverPose(
        essentialCv, first, second, cameraMatrix, rotationCv, translationCv, mask));
    // OpenCV's own cheirality count is only a hint: the native support pass below recounts
    // over all raw matches with the full gate set, so a low count here does not reject the
    // pair by itself (the pose may still be the right one; the support pass decides).
    if (cheiralityInliers < 8) {
        result.rejection = "opencv recoverPose kept only " + std::to_string(cheiralityInliers) +
                           " cheirality inliers";
        return result;
    }
    Rigid3 pose;
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            pose.rotation.at(row, column) = rotationCv.at<double>(static_cast<int>(row),
                                                                 static_cast<int>(column));
        }
    }
    pose.translation = {translationCv.at<double>(0), translationCv.at<double>(1),
                        translationCv.at<double>(2)};
    if (!isApproxRotation(pose.rotation, 1e-6) || !isFinite(pose)) {
        result.rejection = "opencv recoverPose returned a non-finite pose";
        return result;
    }

    // --- native geometric support pass over ALL raw matches, identical gates to the
    // native verifier: valid triangulation, positive depth in both cameras, bounded
    // reprojection in both views, Sampson through the pose-consistent fundamental.
    std::vector<Vec2> firstPx(matches.size());
    std::vector<Vec2> secondPx(matches.size());
    for (std::size_t index = 0; index < matches.size(); ++index) {
        firstPx[index] = {first[index].x, first[index].y};
        secondPx[index] = {second[index].x, second[index].y};
    }
    const PoseSupport original = evaluatePoseSupport(
        firstIntrinsics, secondIntrinsics, firstPx, secondPx, pose, options);
    PoseSupport chosen = original;
    Rigid3 chosenPose = pose;
    const PairRefitGate originalGate = gateOf(original, pose);
    // Opt-in local two-view refit: the all-match RANSAC pose is not necessarily the
    // least-squares pose of its own supported inlier set. A refit is accepted only when
    // it passes the SAME final admission gates; otherwise the originally viable pose is
    // retained instead of being knocked out by a higher-support but inadmissible refit.
    if (options.refitOnInliers && original.supported >= 8) {
        std::vector<cv::Point2d> inlierFirst;
        std::vector<cv::Point2d> inlierSecond;
        inlierFirst.reserve(original.supported);
        inlierSecond.reserve(original.supported);
        for (std::size_t index = 0; index < original.inliers.size(); ++index) {
            if (original.inliers[index] == 0) continue;
            inlierFirst.push_back(first[index]);
            inlierSecond.push_back(second[index]);
        }
        if (inlierFirst.size() >= 8) {
            cv::Mat refitEssential = cv::findEssentialMat(
                inlierFirst, inlierSecond, cameraMatrix, cv::RANSAC, 0.99,
                options.inlierPixelThreshold);
            if (!refitEssential.empty() && refitEssential.rows == 3 &&
                refitEssential.cols == 3) {
                cv::Mat refitRotation;
                cv::Mat refitTranslation;
                cv::Mat refitMask;
                const int refitCheirality = static_cast<int>(cv::recoverPose(
                    refitEssential, inlierFirst, inlierSecond, cameraMatrix, refitRotation,
                    refitTranslation, refitMask));
                if (refitCheirality >= 8) {
                    Rigid3 refitPose = poseFromCv(refitRotation, refitTranslation);
                    refitPose.rotation = nearestRotation(refitRotation);
                    if (isApproxRotation(refitPose.rotation, 1e-6) &&
                        isFinite(refitPose)) {
                        const PoseSupport refit = evaluatePoseSupport(
                            firstIntrinsics, secondIntrinsics, firstPx, secondPx,
                            refitPose, options);
                        const PairRefitGate refitGate = gateOf(refit, refitPose);
                        if (refitProposal != nullptr) {
                            refitProposal->available = true;
                            refitProposal->gatePasses =
                                pairGatePasses(refitGate, options);
                            refitProposal->gate = refitGate;
                            refitProposal->relativePose = refitPose;
                            refitProposal->inliers = refit.inliers;
                            refitProposal->meanSampsonError = refit.meanSampson;
                            refitProposal->inlierCount =
                                static_cast<int>(refit.supported);
                        }
                        if (pairRefitAccepted(originalGate, refitGate, options)) {
                            chosen = refit;
                            chosenPose = refitPose;
                        }
                    }
                }
            }
        }
    }
    if (chosen.supported < static_cast<std::size_t>(options.minimumInliers)) {
        result.rejection = "only " + std::to_string(chosen.supported) +
                           " matches are supported by the recovered pose, need " +
                           std::to_string(options.minimumInliers);
        return result;
    }
    result.baseline = norm(chosenPose.translation);
    result.medianDepth = chosen.medianDepth;
    if (result.medianDepth > 0.0 &&
        result.baseline / result.medianDepth < options.minimumBaselineRatio) {
        result.rejection = "baseline too small relative to the scene depth";
        return result;
    }
    if (chosen.medianAngle < options.minimumTriangulationAngleDegrees) {
        result.rejection = "median triangulation angle " +
                           std::to_string(chosen.medianAngle) + " degrees is below the minimum";
        return result;
    }
    result.ok = true;
    result.relativePose = chosenPose;
    result.essential = skew(chosenPose.translation) * chosenPose.rotation;
    result.inliers = std::move(chosen.inliers);
    result.meanSampsonError = chosen.meanSampson;
    return result;
#else
    (void)firstIntrinsics;
    (void)secondIntrinsics;
    (void)firstKeypoints;
    (void)secondKeypoints;
    (void)matches;
    (void)options;
    result.rejection =
        "the opencv verifier requires a build with the pinned OpenCV pack (ARCMESH_HAVE_OPENCV)";
    return result;
#endif
}

} // namespace arcmesh::sfm
