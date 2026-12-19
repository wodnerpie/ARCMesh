#pragma once

// Optional in-process classical two-view verifier through the pinned OpenCV build
// (Apache-2.0, see environment.lock.json): cv::findEssentialMat (5-point Stewénius RANSAC)
// plus cv::recoverPose for the relative pose, followed by the SAME geometric support pass
// the native verifier applies (triangulation in front of both cameras, bounded
// reprojection in both views, Sampson through the pose-consistent fundamental, the
// minimum-inlier / baseline-ratio / triangulation-angle gates). Only the essential-matrix
// estimation and pose decomposition come from OpenCV; every acceptance threshold is the
// native one. Compiled only when CMake found the pinned pack (ARCMESH_HAVE_OPENCV).

#include "sfm/model.h"
#include "sfm/solve.h"
#include "sfm/two_view.h"

#include <cstdint>
#include <utility>
#include <vector>

namespace arcmesh::sfm {

// Scalar admission view of one two-view pose. `baselineRatio` is |t| / median depth
// (infinity when the median depth is zero, matching the historical no-depth rejection
// behavior); `medianAngleDeg` is the median triangulation angle over supported matches.
struct PairRefitGate {
    std::size_t supported = 0;
    double baselineRatio = 0.0;
    double medianAngleDeg = 0.0;
    double meanSampson = 0.0;
};

// Raw refit candidate from the support-set re-estimation, retained even when the
// support-first contract would not choose it. The multi-view acceptance path needs both
// the original pose and this proposal to compare third-view prediction; `gatePasses` is
// the refit's own final pair admission result, never a support comparison.
struct PairRefitProposal {
    bool available = false;
    bool gatePasses = false;
    PairRefitGate gate;
    Rigid3 relativePose;
    std::vector<char> inliers; // Parallel to the verifier's input matches.
    double meanSampsonError = 0.0;
    int inlierCount = 0;
    std::string rejection;
};

// True when a pose passes every final admission gate. This is the exact contract the
// verifier applies after the support pass, exposed so the refit fallback is testable.
[[nodiscard]] bool pairGatePasses(const PairRefitGate& gate, const TwoViewOptions& options);

// True when the refit pose should replace the original pose. A refit is never accepted
// when it fails the final gates: if the original was admissible, it is retained; if the
// original was already inadmissible, a gate-passing refit may rescue the pair.
[[nodiscard]] bool pairRefitAccepted(const PairRefitGate& original,
                                     const PairRefitGate& refit,
                                     const TwoViewOptions& options);

// Verifies one matched pair with the pinned OpenCV pose recovery (cv::recoverPose on the
// essential matrix of the pair) and the native support pass. `sharedFundamental`, when
// given and ok, is the focal-free fundamental RANSAC of the pair computed once by the
// driver and reused across focal hypotheses (E = K2^T F K1); when null it is computed
// here. Same contract as verifyPair: ok/rejection/relativePose/inliers over all matches.
[[nodiscard]] TwoViewResult verifyPairOpencv(const Intrinsics& firstIntrinsics,
                                             const Intrinsics& secondIntrinsics,
                                             const std::vector<FeaturePoint>& firstKeypoints,
                                             const std::vector<FeaturePoint>& secondKeypoints,
                                             const std::vector<std::pair<std::uint32_t, std::uint32_t>>& matches,
                                             const TwoViewOptions& options,
                                             const FundamentalEstimate* sharedFundamental = nullptr,
                                             PairRefitProposal* refitProposal = nullptr);

// Focal-free fundamental RANSAC of one matched pair through the pinned OpenCV
// (cv::findFundamentalMat, FM_RANSAC, pixel-unit threshold), returned in the same
// FundamentalEstimate shape the native estimateFundamentalRansac produces, so the driver
// can share one fundamental per pair across all focal candidates and both verifiers.
[[nodiscard]] FundamentalEstimate estimateFundamentalRansacOpencv(
    const std::vector<FeaturePoint>& firstKeypoints,
    const std::vector<FeaturePoint>& secondKeypoints,
    const std::vector<std::pair<std::uint32_t, std::uint32_t>>& matches,
    const TwoViewOptions& options);

// Robust calibrated resection through the pinned OpenCV: deterministic RANSAC over minimal
// P3P hypotheses (cv::solvePnPGeneric, SOLVEPNP_P3P, 4-point samples, fixed seed), every
// hypothesis scored by positive-depth inlier count at the native pixel gate with the NATIVE
// projector (so RADIAL distortion and the integer pixel-center convention match the bundle
// adjustment exactly), then ITERATIVE refinement on the consensus set and re-evaluation.
// Same PnpResult contract as the native solvePnP; fails closed below the inlier gate.
[[nodiscard]] PnpResult solvePnPRobustOpencv(const Intrinsics& intrinsics,
                                             const std::vector<Vec3>& points,
                                             const std::vector<Vec2>& observations,
                                             const PnpOptions& options);

// True when the binary was built with the pinned OpenCV pack.
[[nodiscard]] bool opencvVerifierAvailable();

} // namespace arcmesh::sfm
