#pragma once

// Independent global SfM initialization from verified RGB two-view relative poses.
//
// This runs before any incremental PnP. Rotations are estimated jointly over the full
// redundant pair graph with a robust multi-start IRLS solve (no edge is hard-screened
// against a spanning tree before averaging). Camera centres are then estimated from the
// perpendicular translation constraints, whose rank and conditioning are certified
// under the actual gauge (root translation removed; the homogeneous scale is the only
// free direction). The candidate is validated on a deterministic held-out edge split
// and on held-out tracks that are excluded from the bundle-adjustment fit. Degenerate,
// disconnected or rank-deficient graphs are rejected with a specific decision string.
//
// The incumbent model/poses are never read by the initializer.

#include "sfm/model.h"

#include <string>
#include <vector>

namespace arcmesh::sfm {

struct GlobalSfmOptions {
    int minViews = 3;
    int minEdges = 0; // 0 => require at least views - 1 verified edges (connectivity)
    double rotationGateDeg = 5.0; // final inlier cut after robust averaging, not a pre-screen
    double rotationKernelDeg = 2.0; // Cauchy scale used by the joint IRLS
    double rotationHeldOutGateDeg = 5.0;
    double translationGate = 0.5; // RMS of C_j - C_i - lambda*d_ij, unit-baseline scale
    double translationKernel = 0.05; // robust scale for translation refinement, baseline units
    double trackGatePx = 6.0;
    double heldOutTrackGatePx = 6.0;
    double heldOutTrackPassFraction = 0.8;
    double finalMeanReprojectionGatePx = 2.0;
    double finalMedianReprojectionGatePx = 1.0;
    int baIterations = 100;
    int heldOutStride = 5; // deterministic every-Nth edge/track holdout
    int rotationRestarts = 32; // spanning-tree initializations for the joint IRLS
    int minHeldOutEdges = 3;
    int minHeldOutTracks = 8;
    int minPoints = 30;
    double translationRankEps = 1e-9;
    double translationMaxCondition = 1e8;
};

struct GlobalSfmReport {
    bool ok = false;
    std::string decision;
    int views = 0;
    int edges = 0;
    int fitEdges = 0;
    int heldOutEdges = 0;
    int tracks = 0;
    int points = 0;
    int inlierEdges = 0;
    int edgesRemoved = 0;
    int rotationRestartsUsed = 0;
    double rotationRmsDeg = 0.0;
    double rotationP90Deg = 0.0;
    double rotationMaxDeg = 0.0;
    double rotationSigmaDeg = 0.0;
    double rotationFitRmsDeg = 0.0;
    int rotationFitInlierEdges = 0;
    double rotationHeldOutMeanDeg = 0.0;
    double rotationHeldOutMedianDeg = 0.0;
    double rotationHeldOutP90Deg = 0.0;
    double rotationHeldOutInlierFraction = 0.0;
    double translationRms = 0.0;
    double translationMinEigenvalue = 0.0;
    double translationMaxEigenvalue = 0.0;
    double translationCondition = 0.0;
    int translationNullity = 0;
    double translationNegativeScaleFraction = 0.0;
    double fitMeanReprojection = 0.0;
    double fitMedianReprojection = 0.0;
    double heldOutMeanReprojection = 0.0;
    double heldOutP90Reprojection = 0.0;
    double heldOutPassFraction = 0.0;
    int heldOutTracks = 0;
    double meanReprojection = 0.0;
    double medianReprojection = 0.0;
};

// `features` and `cameras` are parallel; `cameras` carry the photo-derived pinhole
// intrinsics for this attempt. `pairs` are the verified two-view edges. No reference
// poses/intrinsics/GT/masks enter.
[[nodiscard]] bool initializeGlobalSfm(const std::vector<ImageFeatures>& features,
                                       const std::vector<VerifiedPair>& pairs,
                                       const std::vector<Camera>& cameras,
                                       const GlobalSfmOptions& options, SfmModel& model,
                                       GlobalSfmReport& report);

// Synthetic recoverable/degenerate/adversarial self-test used by the native test target.
[[nodiscard]] bool globalSfmSelfTest(std::string& detail);

} // namespace arcmesh::sfm
