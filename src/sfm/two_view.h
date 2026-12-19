#pragma once

// Two-view geometry for the native aligner: normalized 8-point essential estimation,
// RANSAC verification with a Sampson-error inlier test in original pixel units, and pose
// recovery with a cheirality check. All of it is FP64 CPU: these solves see a few
// hundred correspondences per pair, so the reference implementation is the right one
// and the A770 stages (extraction, matching) feed it.

#include "geometry/camera.h"
#include "geometry/math.h"
#include "sfm/model.h"

#include <array>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace arcmesh::sfm {

struct TwoViewOptions {
    int maxRansacIterations = 60000; // Adaptive: stops early once the inlier ratio implies a confident model.
    double inlierPixelThreshold = 2.0; // Sampson distance in original pixels.
    int minimumInliers = 24;
    double minimumBaselineRatio = 0.02; // |t| relative to the median point depth.
    double minimumTriangulationAngleDegrees = 1.0;
    // Opt-in local two-view refit: after the native support pass, re-estimate E on the
    // supported inlier set and keep the refit only when it preserves or improves support.
    // Off by default so the frozen baseline stays byte-reproducible.
    bool refitOnInliers = false;
    // Opt-in fallback for the focal-free-F pose: when none of the four essential
    // decompositions of K2^T F K1 passes the cheirality/reprojection gates (a near-planar
    // pair leaves the uncalibrated F ill-conditioned), refine the pose directly on the
    // matches with a bounded Cauchy-robust Sampson solve. The refined pose still has to
    // pass the SAME support, baseline and triangulation-angle gates. Off by default.
    bool refineDegeneratePose = false;
    // Opt-in calibrated essential refit at the verifier seam: the focal-free 8-point
    // fundamental F is fitted with 7 degrees of freedom, and imposing E = K2^T F K1 at a
    // focal hypothesis is not a projection onto the essential manifold - on a near-planar
    // pair the recovered E can have no cheirality-consistent support even though the SAME
    // correspondences support a calibrated essential. When set, the verifier refits an
    // essential matrix directly on the F inliers in camera-normalized coordinates (the
    // project-owned 8-point essential solver) with bounded local optimization, and uses
    // that E for pose recovery while keeping every existing support/baseline/angle gate.
    // Off by default so the frozen baseline is byte-reproducible.
    bool calibratedEssentialRefit = false;
};

struct TwoViewResult {
    bool ok = false;
    std::string rejection;
    Rigid3 relativePose; // World-to-camera of the second image in the first's frame.
    Mat3 essential;
    std::vector<char> inliers; // One flag per input match.
    double meanSampsonError = 0.0;
    double medianDepth = 0.0;
    double baseline = 0.0;
};

// Hartley normalization of a set of 2D points: returns the 3x3 transform T such that
// (T * (u, v, 1)) has centroid at the origin and mean distance sqrt(2).
[[nodiscard]] Mat3 normalizePoints(const std::vector<Vec2>& points, std::vector<Vec2>& normalized);

// Essential matrix from normalized correspondences (x2^T E x1 = 0), 8-point with the
// rank-2 constraint enforced. Returns false when the system is degenerate.
[[nodiscard]] bool estimateEssential(const std::vector<Vec2>& normalizedFirst,
                                     const std::vector<Vec2>& normalizedSecond, Mat3& essential);

// Sampson distance of one correspondence, in the squared units of the fundamental matrix.
[[nodiscard]] double sampsonError(const Mat3& fundamental, const Vec2& first, const Vec2& second);

// Fundamental matrix F = K2^-T E K1^-1 for the essential matrix of a normalized pair.
[[nodiscard]] Mat3 fundamentalFromEssential(const Mat3& essential, const Intrinsics& first,
                                            const Intrinsics& second);

// Four candidate relative poses of E; the caller picks by cheirality.
[[nodiscard]] std::array<Rigid3, 4> poseCandidates(const Mat3& essential);

// Projection rows P = K [R | t] (3x4, row-major) of one camera.
void projectionRows(const Intrinsics& intrinsics, const Rigid3& pose, double out[3][4]);

// Triangulates one point from two cameras by DLT. `world` is in the first camera's
// frame. Returns false when the homogeneous solve is degenerate.
[[nodiscard]] bool triangulatePoint(const Intrinsics& firstIntrinsics, const Rigid3& firstPose,
                                    const Intrinsics& secondIntrinsics, const Rigid3& secondPose,
                                    const Vec2& first, const Vec2& second, Vec3& world);

// RANSAC over the essential matrix for one image pair. `matches` index into the
// keypoint arrays of the two images. On success `inliers` is parallel to `matches`.
[[nodiscard]] TwoViewResult verifyPair(const Intrinsics& firstIntrinsics,
                                       const Intrinsics& secondIntrinsics,
                                       const std::vector<FeaturePoint>& firstKeypoints,
                                       const std::vector<FeaturePoint>& secondKeypoints,
                                       const std::vector<std::pair<std::uint32_t, std::uint32_t>>& matches,
                                       const TwoViewOptions& options);

// Focal-free first half of verifyPair: Hartley-normalized 8-point RANSAC plus an inlier
// refit, returned as a fundamental matrix in original pixel units. No intrinsics are
// assumed, so the focal length can be estimated from the result (below) before pose
// recovery.
struct FundamentalEstimate {
    bool ok = false;
    std::string rejection;
    Mat3 fundamental; // Pixel units, refit on the RANSAC inliers.
    std::vector<char> inliers; // Parallel to the input matches.
    std::size_t inlierCount = 0;
    double meanSampsonError = 0.0;
};

[[nodiscard]] FundamentalEstimate estimateFundamentalRansac(
    const std::vector<FeaturePoint>& firstKeypoints,
    const std::vector<FeaturePoint>& secondKeypoints,
    const std::vector<std::pair<std::uint32_t, std::uint32_t>>& matches,
    const TwoViewOptions& options);

// Pose recovery, cheirality selection and the pose-consistent inlier mask, given a
// precomputed pixel-unit fundamental matrix. This is the intrinsics-dependent second half
// of verifyPair; `fundamentalEstimate` must be ok.
[[nodiscard]] TwoViewResult verifyPairWithFundamental(
    const Intrinsics& firstIntrinsics, const Intrinsics& secondIntrinsics,
    const std::vector<FeaturePoint>& firstKeypoints,
    const std::vector<FeaturePoint>& secondKeypoints,
    const std::vector<std::pair<std::uint32_t, std::uint32_t>>& matches,
    const TwoViewOptions& options, const FundamentalEstimate& fundamentalEstimate);

} // namespace arcmesh::sfm
