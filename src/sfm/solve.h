#pragma once

// The remaining CPU solves of the native aligner: perspective-n-point registration with
// a DLT seed and a Levenberg-Marquardt refinement, and the FP64 sparse bundle adjustment
// (Schur complement over the point blocks) that is the W1 reference solver. Both use the
// analytic Jacobians in geometry/camera.h, so the pose update convention is the left
// SE(3) update the rest of the code base already uses.

#include "geometry/camera.h"
#include "geometry/math.h"
#include "sfm/model.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace arcmesh::sfm {

struct PnpOptions {
    int maxRansacIterations = 1000;
    double inlierPixelThreshold = 3.0;
    int minimumInliers = 12;
    int maxRefinementIterations = 50;
    // Opt-in LO-RANSAC for resection: a minimal 6-point DLT hypothesis is exactly
    // determined and ill-conditioned when the sampled 3D points are nearly coplanar (a
    // local surface patch), so its strict-gate support can be tiny even though the same
    // correspondence set is mostly correct. When set, each hypothesis with enough
    // support at a loose gate is refined on that loose set, the refined pose is scored
    // at the strict gate, and the best refined hypothesis competes with the raw one.
    // Deterministic and bounded; off by default so the frozen baseline is unchanged.
    bool localOptimization = false;
};

struct PnpResult {
    bool ok = false;
    std::string rejection;
    Rigid3 pose; // World-to-camera of the image being registered.
    std::vector<char> inliers;
    double meanReprojectionError = 0.0;
};

// RANSAC + DLT + LM PnP. `points` are in the model frame; `observations` are integer
// pixel centers in the image being registered. The returned pose maps model
// coordinates to that image's camera coordinates.
[[nodiscard]] PnpResult solvePnP(const Intrinsics& intrinsics, const std::vector<Vec3>& points,
                                const std::vector<Vec2>& observations, const PnpOptions& options);

struct Similarity3 {
    Mat3 rotation; // dst = scale * (rotation * src) + translation
    Vec3 translation;
    double scale = 1.0;
};

// RANSAC similarity (Horn quaternion rotation + Umeyama scale) from 3D-3D
// correspondences, refined on the consensus set. Fails closed when the consensus
// stays below `minimumInliers`, so an unsupported alignment is never returned.
[[nodiscard]] bool estimateSimilarity3(const std::vector<Vec3>& src, const std::vector<Vec3>& dst,
                                        double inlierThreshold, int minimumInliers, int maxIterations,
                                        Similarity3& out, std::vector<char>& inliers);

struct BaObservation {
    std::size_t imageIndex = 0; // Index into the image vector passed to bundleAdjust.
    std::size_t pointIndex = 0; // Index into the point vector.
    Vec2 pixel{};
};

struct BaOptions {
    int maxIterations = 50;
    double huberDeltaPixels = 4.0;
    double initialDamping = 1e-4;
    double convergenceRatio = 1e-9; // Stop when the relative cost drop is below this.
    int minimumPointsPerPose = 6;
    // When set and every registered image shares one camera (same dimensions, principal
    // point, fx == fy, no tangential/higher-order coefficients), the shared focal length
    // and first radial coefficient k1 are refined as two extra parameters of the same LM
    // system, with analytic Jacobians. The camera model becomes radialTangential.
    bool refineSharedIntrinsics = false;
    // Additionally refine the SHARED principal point (cx, cy) as parameters 3 and 4 of the
    // intrinsics block: u = f*xd + cx, v = f*yd + cy, so du/dcx = 1, dv/dcy = 1. Off by default;
    // the follow-up milestone's evidence (fixed-graph Ceres: focal+radial+principal together
    // passes DTU, principal alone does not) supports coupling them, opt-in only.
    bool refineSharedPrincipalPoint = false;
    // Additionally refine the shared second radial coefficient k2 (appended as the LAST
    // intrinsics parameter; xd = xn*(1 + k1 r2 + k2 r4), so du/dk2 = f xn r4). Off by
    // default; the matched fixed-graph evidence (Ceres RADIAL f+k1+k2 passes wide30 where
    // fixed K fails) supports the coupled joint solve, opt-in only.
    bool refineSharedK2 = false;
    // Block-coordinate descent support: when false, poses (resp. points) are pinned so a
    // step can refine ONLY the shared intrinsics (resp. only geometry) - used by the
    // cross-validated calibration refinement, judged on a held-out partition.
    bool refinePoses = true;
    bool refinePoints = true;
};

struct BaResult {
    bool ok = false;
    std::string rejection;
    double initialCost = 0.0;
    double finalCost = 0.0;
    int iterations = 0;
    double meanReprojectionError = 0.0;
    double medianReprojectionError = 0.0;
};

// Schur-complement LM over all registered poses and points. Intrinsics stay fixed at
// their prior (the W1 slice documents this); poses use the left SE(3) update. Only
// images with `registered` set take part, and only observations whose image and point
// are both in range.
[[nodiscard]] BaResult bundleAdjust(std::vector<SfmImage>& images, std::vector<SfmPoint>& points,
                                    const std::vector<BaObservation>& observations,
                                    const BaOptions& options);

// Reprojection statistics over the same observation set, in original pixels.
[[nodiscard]] BaResult reprojectionStats(const std::vector<SfmImage>& images,
                                         const std::vector<SfmPoint>& points,
                                         const std::vector<BaObservation>& observations);

// Report of the opt-in RGB-only principal-point guard (--joint-calib-pp-guard).
struct GuardReport {
    bool accept = false;
    bool orderInvariant = false;
    bool foldEligible[2] = {false, false};
    bool fitOk[2][2] = {{false, false}, {false, false}}; // [fold][arm: 0 centered, 1 pp]
    double centeredMean[2] = {0.0, 0.0};
    double ppMean[2] = {0.0, 0.0};
    std::size_t evalN[2] = {0, 0};
    std::size_t unsupportedN[2] = {0, 0};
};

// Split-half withheld-observation guard, RGB-only (no reference data). Observations are
// split by a fixed identity hash (eval folds = hash % 10 in {0, 5}; each train fold omits
// ONLY its own eval fold). Both arms (centered / free shared principal point) are refit
// from FRESH copies with identical settings except the principal point; a fold is
// eligible only if BOTH fits succeed and its eval set is non-empty, and the pp update is
// accepted only when the capped held-out mean (fixed denominator, 5 px cap, evaluated
// tracks need >= 2 distinct training views) improves in BOTH folds. Fold-order invariance
// is verified by reverse recomputation and must be bit-identical. Never accepts on a
// failed fit, empty support, or ambiguity.
[[nodiscard]] GuardReport guardPrincipalPoint(const std::vector<SfmImage>& images,
                                               const std::vector<SfmPoint>& points,
                                               const std::vector<BaObservation>& observations,
                                               bool refineK2);

} // namespace arcmesh::sfm
