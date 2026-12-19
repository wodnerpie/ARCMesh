#pragma once

// Native RGB-only whole-camera qualification. A model is split into deterministic
// leave-one-camera-out folds. For each held-out camera the structure is re-triangulated
// from the OTHER registered views only, then the model's held-out pose is used to project
// that structure onto the untouched held-out observations. A bounded PnP re-fit of the
// held-out camera against the same training structure provides a pose-stability check.
// Missing views/tracks are charged at the cap, and ill-conditioned or correlated folds
// abstain instead of contributing an over-confident score. The check uses no reference
// poses, focal, masks or truth; it measures internal RGB-only prediction, not physical
// accuracy.
//
// The optional model-level baseline/parallax admission is independent of the folds. It
// asks whether the model's own camera centres and structure contain any pair that could
// actually triangulate each track at the already-frozen per-pair floor. It runs in the
// same RGB-only guard, so a pure-rotation or low-baseline model fails closed before the
// align driver publishes it.

#include "geometry/camera.h"
#include "sfm/model.h"

#include <cstddef>
#include <string>
#include <vector>

namespace arcmesh::sfm {

struct QualificationObservation {
    std::size_t imageIndex = 0;
    Vec2 pixel{};
};

struct QualificationTrack {
    // Model structure used by the model-level baseline admission. Optional: callers that
    // only have 2D tracks leave hasPosition false and the admission triangulates them.
    Vec3 position{};
    bool hasPosition = false;
    // At most one observation per image; sorted by imageIndex.
    std::vector<QualificationObservation> observations;
};

struct QualificationCamera {
    std::string name;
    Camera camera;
    bool registered = true;
};

struct QualificationModel {
    std::vector<QualificationCamera> cameras;
    std::vector<QualificationTrack> tracks;
};

// Converts an in-memory align model to the qualification view. The 2D pixels come from
// the shared feature keypoints, so the held-out observations are exactly the model's own
// observations. A point with fewer than two valid observations is retained as a track;
// folds charge it as missing rather than dropping it silently.
[[nodiscard]] QualificationModel makeQualificationModel(
    const SfmModel& model, const std::vector<ImageFeatures>& features);

// Model-level geometric admission independent of the leave-one-camera-out folds. It has
// two independent pieces of evidence:
//   * robust camera-to-depth ratio = p95 pairwise camera-centre distance / median point
//     depth. The p95 diameter ignores a single outlier camera; the median depth prevents a
//     few shallow points from manufacturing a baseline. The frozen per-pair floor is 0.02.
//   * per-track parallax coverage: for each triangulable track, the best observing pair's
//     baseline ratio ||C_i-C_j|| / mean depth and viewing-ray parallax. At least half of the
//     tracks must have a pair meeting the frozen 0.02 ratio and 1 degree angle, and the
//     median track parallax must meet the angle floor.
// A pure-rotation or low-baseline model fails the robust camera-to-depth ratio even when a
// few shallow points have a locally large best-pair ratio, while a legitimately small but
// above-floor model remains admissible.
struct ModelBaselineOptions {
    double minimumBaselineRatio = 0.02;
    double minimumParallaxDeg = 1.0;
    double minimumCoverage = 0.5;
    int minimumTracks = 8;
    // Rotation-only pair residual. For a shared-track pair, warp camera-i observations into
    // camera j using the model's relative rotation and intrinsics only. A pair whose median
    // residual is at or below this floor is explained by pure rotation; a genuinely
    // translating pair produces a larger residual. At least half the evaluable pairs must
    // show translation, otherwise the capture is admitted as rotation-only.
    double rotationOnlyResidualPx = 0.75;
    double minimumTranslationPairFraction = 0.5;
    int minimumSharedTracksPerPair = 8;
    int maximumPairs = 64;
    int maximumTracksPerPair = 256;
    // Planar/low-baseline ambiguity. A planar structure with a small camera-to-depth ratio
    // admits a homography family: the focal/translation split is not identifiable, so a
    // pure-rotation capture can masquerade as a circular orbit. Below this camera-to-depth
    // ratio the structure must be non-planar (smallest/largest principal std ratio) to be
    // admitted. A genuinely 3D low-baseline object passes; a planar one fails closed.
    double lowBaselinePlanarityThreshold = 0.1;
    double minimumStructurePlanarityRatio = 0.25;
};

struct ModelBaselineReport {
    bool enabled = false;
    int tracksConsidered = 0; // tracks with at least two registered observations
    int eligibleTracks = 0;   // triangulated with at least two positive-depth observers
    int supportedTracks = 0;  // eligible tracks whose best pair meets both floors
    double coverage = 0.0;
    double medianMaxBaselineRatio = 0.0;
    double medianMaxParallaxDeg = 0.0;
    double p25MaxBaselineRatio = 0.0;
    // Model-level robust camera translation extent relative to structure depth. The
    // diameter is the 90th percentile of pairwise registered camera-centre distances, so a
    // single outlier camera cannot manufacture a baseline; the depth is the median depth of
    // all positive-depth track observations. This is the primary admission statistic.
    double cameraCenterDiameter = 0.0;
    double medianPointDepth = 0.0;
    double cameraToDepthRatio = 0.0;
    int pairsEvaluated = 0;
    int rotationOnlyPairs = 0;
    int translationPairs = 0;
    double translationPairFraction = 0.0;
    double rotationOnlyResidualPx = 0.75;
    double minimumTranslationPairFraction = 0.5;
    double structurePlanarityRatio = 1.0;
    double lowBaselinePlanarityThreshold = 0.1;
    double minimumStructurePlanarityRatio = 0.25;
    double minimumBaselineRatio = 0.02;
    double minimumParallaxDeg = 1.0;
    double minimumCoverage = 0.5;
    int minimumTracks = 8;
    bool enoughTracks = false;
    bool cameraToDepthPass = false;
    bool translationParallaxPass = false;
    bool lowBaselinePlanarityPass = true;
    bool pass = false;
    bool abstain = false;
    std::string reason;
};

struct CameraQualificationOptions {
    int minimumTracksPerFold = 8;
    int minimumScorableTracksPerFold = 8;
    double maximumMissingFraction = 0.5;
    double capPx = 4.0;

    // Conditioning and correlation abstentions.
    double minimumMedianTriangulationAngleDeg = 1.0;
    double minimumHeldOutCenterSeparationRel = 0.005;
    double minimumHeldOutDirectionSeparationDeg = 0.5;
    double minimumPointSpreadRatio = 0.01;

    // Bounded pose re-fit.
    bool requirePoseRefit = true;
    int maximumPosePoints = 512;
    int poseRansacIterations = 1000;
    double poseInlierPixelThreshold = 3.0;
    int poseMinimumInliers = 8;
    double minimumPoseInlierFraction = 0.5;
    // The guard uses the same signed-depth LO-RANSAC resection that --pnp-local uses
    // for registration. The plain RANSAC pose is still computed when
    // poseDiagnosePlainRefit is set so the two pose estimates can be compared in JSON.
    bool poseLocalOptimization = false;
    bool poseDiagnosePlainRefit = false;
    // A raw pose-angle disagreement is only evidence that the candidate camera is
    // wrong when the independent re-fit explains the same held-out observations
    // materially better. The improvement must clear both the absolute and the
    // relative floor; a zero absolute floor preserves the historical plain gate.
    double poseRefitCostImprovementPx = 0.0;
    double poseRefitCostImprovementFraction = 0.0;
    // A fold whose re-fit disagrees but does not improve the held-out cost is an
    // ambiguity, not a proven camera error. More than this fraction of ambiguous
    // pose re-fits makes the whole model inconclusive.
    double maximumAmbiguousPoseFraction = 0.0;

    // Fold coverage and aggregate admission limits.
    int maximumFolds = 64;
    double minimumFoldCoverage = 0.5;
    double maximumProjectionMedianPx = 2.5;
    double maximumProjectionP90Px = 4.0;
    double maximumPoseRotationMedianDeg = 1.5;
    double maximumPoseRotationP90Deg = 2.0;
    double maximumPoseCenterMedianRel = 0.025;
    double maximumPoseCenterP90Rel = 0.04;

    // Grouped/blocked hold-out folds. When enabled, near-duplicate registered
    // cameras are clustered deterministically and a whole cluster is held out at a
    // time. Every registered camera within the center/direction correlation radius
    // of ANY held-out member is removed from training as a buffer, so the fold is
    // genuinely disjoint from near-duplicate evidence. If fewer than
    // minimumScoredGroups independent groups can be scored, the check abstains.
    bool groupedFolds = false;
    double groupCenterSeparationRel = 0.005;
    double groupDirectionSeparationDeg = 0.5;
    int minimumScoredGroups = 3;
    double minimumGroupCoverage = 0.5;
    int minimumTrainingCamerasPerGroup = 3;
    int minimumGroupCameraTracks = 8;
    int minimumGroupCameraPosePoints = 6;

    // Model-level baseline/parallax admission. Off by default: report-only qualification
    // and paired model comparison keep their historical decision. The RGB-only align guard
    // (--camera-qualification-guard) enables it so a model that cannot triangulate its own
    // structure is never published.
    bool requireBaselineAdmission = false;
    ModelBaselineOptions baseline;
};

// One held-out camera inside a fold. In ungrouped mode a fold has exactly one of
// these; in grouped mode a fold has one per cluster member.
struct CameraQualificationCameraFold {
    std::size_t cameraIndex = 0;
    std::string name;
    bool projected = false;
    int expectedTracks = 0;
    int scorableTracks = 0;
    int missingTracks = 0;
    double missingFraction = 0.0;
    double projectionMedianPx = 0.0;
    double projectionP90Px = 0.0;
    double projectionCappedMeanPx = 0.0;
    bool poseScored = false;
    int posePoints = 0;
    int poseInliers = 0;
    double poseInlierFraction = 0.0;
    double poseReprojectionPx = 0.0;
    double poseRotationErrorDeg = 0.0;
    double poseCenterErrorRel = 0.0;
    double pointSpreadRatio = 0.0;
    // Plain RANSAC diagnostic (no local optimization). It is populated when
    // poseDiagnosePlainRefit is set; the decision uses the robust/best re-fit.
    bool plainPoseScored = false;
    int plainPoseInliers = 0;
    double plainPoseInlierFraction = 0.0;
    double plainPoseReprojectionPx = 0.0;
    double plainPoseRotationErrorDeg = 0.0;
    double plainPoseCenterErrorRel = 0.0;
    // Candidate-camera cost and independent re-fit cost on the same held-out
    // correspondences, both with the capped pixel loss. A positive improvement means
    // the re-fit explains the held-out pixels better than the published camera.
    double candidatePoseCostPx = 0.0;
    double refitPoseCostPx = 0.0;
    double poseCostImprovementPx = 0.0;
    double poseCostImprovementFraction = 0.0;
    bool poseAmbiguous = false;
    bool poseCostFails = false;
    std::string poseDecision;
};

struct CameraQualificationFold {
    std::size_t heldOutCamera = 0; // first member, retained for compatibility
    std::string name;
    bool grouped = false;
    int groupIndex = -1;
    std::vector<std::size_t> heldOutCameras;
    std::vector<std::string> memberNames;
    int trainingCameras = 0;
    int bufferedCameras = 0;
    double groupSpanDirectionDeg = 0.0;
    double minimumTrainingDirectionSeparationDeg = 0.0;
    double minimumTrainingCenterSeparationRel = 0.0;
    bool scored = false;
    bool abstained = false;
    std::string reason;
    int expectedTracks = 0;
    int scorableTracks = 0;
    int missingTracks = 0;
    double missingFraction = 0.0;
    double medianTriangulationAngleDeg = 0.0;
    double projectionMedianPx = 0.0;
    double projectionP90Px = 0.0;
    double projectionCappedMeanPx = 0.0;
    bool poseScored = false;
    int posePoints = 0;
    int poseInliers = 0;
    double poseInlierFraction = 0.0;
    double poseReprojectionPx = 0.0;
    double poseRotationErrorDeg = 0.0;
    double poseRotationMedianDeg = 0.0;
    double poseCenterErrorRel = 0.0;
    double poseCenterMedianRel = 0.0;
    double pointSpreadRatio = 0.0;
    bool poseAmbiguous = false;
    std::vector<CameraQualificationCameraFold> cameraResults;
};

struct CameraQualificationReport {
    bool enabled = false;
    int cameras = 0;
    int folds = 0;
    int groups = 0;
    int scoredGroups = 0;
    int abstainedGroups = 0;
    int scoredCameras = 0;
    int poseScoredCameras = 0;
    int ambiguousPoseCameras = 0;
    int ambiguousPoseFolds = 0;
    int scoredFolds = 0;
    int abstainedFolds = 0;
    int failingFolds = 0;
    double coverage = 0.0;
    double groupCoverage = 0.0;
    double ambiguousPoseFraction = 0.0;
    bool groupedFolds = false;
    bool poseLocalOptimization = false;
    bool poseDiagnosePlainRefit = false;
    double poseRefitCostImprovementPx = 0.0;
    double poseRefitCostImprovementFraction = 0.0;
    double maximumAmbiguousPoseFraction = 0.0;
    int minimumScoredGroups = 0;
    double minimumGroupCoverage = 0.0;
    double groupDirectionSeparationDeg = 0.0;
    double groupCenterSeparationRel = 0.0;
    int minimumTrainingCamerasPerGroup = 0;
    double medianMissingFraction = 0.0;
    double projectionMedianPx = 0.0;
    double projectionP90Px = 0.0;
    double projectionWorstPx = 0.0;
    double poseRotationMedianDeg = 0.0;
    double poseRotationP90Deg = 0.0;
    double poseRotationWorstDeg = 0.0;
    double poseCenterMedianRel = 0.0;
    double poseCenterP90Rel = 0.0;
    double poseCenterWorstRel = 0.0;
    bool baselineRequired = false;
    ModelBaselineReport baseline;
    bool pass = false;
    bool abstain = false;
    std::string decision;
    std::vector<CameraQualificationFold> foldResults;
};

[[nodiscard]] ModelBaselineReport evaluateModelBaseline(
    const QualificationModel& model, const ModelBaselineOptions& options = {});

[[nodiscard]] CameraQualificationReport qualifyCameraModel(
    const QualificationModel& model, const CameraQualificationOptions& options);

struct CameraQualificationComparisonOptions {
    // Paired admission is based on the matched held-out cameras. Negative deltas are
    // improvements. A candidate must not regress beyond these limits and must improve at
    // least one whole-camera signal by its minimum amount.
    double maximumProjectionRegressionPx = 0.05;
    double maximumPoseRotationRegressionDeg = 0.05;
    double maximumPoseCenterRegressionRel = 0.001;
    double minimumProjectionImprovementPx = 0.05;
    double minimumPoseRotationImprovementDeg = 0.05;
    double minimumPoseCenterImprovementRel = 0.001;
    double maximumCoverageDrop = 0.10;
    double maximumMissingIncrease = 0.10;
    int minimumMatchedFolds = 3;
};

struct CameraQualificationComparison {
    bool enabled = false;
    bool candidateAccepted = false;
    bool abstain = false;
    std::string decision;
    int matchedFolds = 0;
    int improvedFolds = 0;
    int regressedFolds = 0;
    int baselineFailingFolds = 0;
    int candidateFailingFolds = 0;
    double projectionMedianDeltaPx = 0.0;
    double poseRotationMedianDeltaDeg = 0.0;
    double poseCenterMedianDeltaRel = 0.0;
    CameraQualificationReport baseline;
    CameraQualificationReport candidate;
};

[[nodiscard]] CameraQualificationComparison compareCameraModels(
    const QualificationModel& baseline, const QualificationModel& candidate,
    const CameraQualificationOptions& options,
    const CameraQualificationComparisonOptions& comparisonOptions = {});

} // namespace arcmesh::sfm
