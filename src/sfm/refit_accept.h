#pragma once

// RGB-only multi-view admission of a two-view pair refit. The essential-matrix refit is
// only a proposal: it must pass the same final pair gates AND predict genuinely
// independent third-view observations better than the already-verified model pose. The
// decision deliberately does not consume pair inlier counts, so a refit with more pair
// support cannot buy acceptance by itself. A rebuilt model is then guarded at whole-model
// level because a locally plausible pair can still move the downstream camera/track solve
// in the wrong direction.

#include "sfm/model.h"

#include <string>
#include <vector>

namespace arcmesh::sfm {

struct RefitTrackEvidence {
    double baselinePx = 0.0; // mean third-view reprojection error under the model pose
    double refitPx = 0.0;    // same third-view observations under the proposed pair pose
};

struct RefitMultiViewOptions {
    // Fixed admission limits, not a search grid. Weak or conflicting evidence keeps the
    // verified baseline in place.
    int minimumTracks = 8;
    double minimumMedianImprovementPx = 0.05;
    double maximumCappedMeanRegressionPx = 0.05;
    double worsenTolerancePx = 0.25;
    double maximumWorsenedFraction = 0.35;
    double capPx = 4.0;
};

struct RefitEvidenceSummary {
    int tracks = 0;
    double baselineMedianPx = 0.0;
    double refitMedianPx = 0.0;
    double baselineCappedMeanPx = 0.0;
    double refitCappedMeanPx = 0.0;
    int improved = 0;
    int worsened = 0;
    double worsenedFraction = 0.0;
};

struct RefitDecision {
    bool accepted = false;
    std::string reason;
    RefitEvidenceSummary evidence;
};

// Pure decision over one fixed third-view track set. `pairGatePasses` is the refit's
// final pair admission result; a gate failure rejects even when the tracks prefer it.
[[nodiscard]] RefitDecision decideRefit(bool pairGatePasses,
                                        const std::vector<RefitTrackEvidence>& tracks,
                                        const RefitMultiViewOptions& options);

// Computes the third-view evidence for one proposal from an already-built model. The
// already-verified pair edge is the baseline; `proposal` is the candidate. Every live
// point observed in both pair images and at least one other registered image contributes
// one track. The pair observations are the only inputs shared with the two-view refit;
// the extra views were never part of that fit. A failed triangulation or projection is
// scored at the cap for the affected candidate, so invalid proposals cannot win by
// dropping evidence.
[[nodiscard]] RefitEvidenceSummary evaluateRefitTracks(
    const SfmModel& model, const VerifiedPair& baseline, const VerifiedPair& proposal,
    const std::vector<ImageFeatures>& features, const RefitMultiViewOptions& options,
    std::vector<RefitTrackEvidence>* tracks);

// Rescales a pair's translation to the model's current pair baseline norm. The essential
// matrix is scale-free; the already-built model is the gauge authority, so both the
// verified baseline edge and the refit proposal must use the model scale. Rotation,
// inliers and pair statistics are unchanged.
[[nodiscard]] VerifiedPair scalePairToModel(const SfmModel& model,
                                            const VerifiedPair& pair);

struct RefitModelScore {
    bool failed = false;
    int imagesRegistered = 0;
    double commonCappedMeanPx = 0.0;
    int commonPenalized = 0;
    double meanReprojectionPx = 0.0;
};

struct RefitModelOptions {
    double minimumCommonImprovementPx = 0.01;
    double maximumCommonRegressionPx = 0.01;
    double maximumMeanRegressionPx = 0.05;
};

struct RefitModelDecision {
    bool accepted = false;
    std::string reason;
};

// Whole-model admission after rebuilding with selected refits. Coverage cannot drop. At
// equal coverage the fixed-identity common score must improve and neither penalized
// matches nor the in-sample mean may regress; a tie keeps the baseline.
[[nodiscard]] RefitModelDecision decideRefitModel(
    const RefitModelScore& baseline, const RefitModelScore& candidate,
    const RefitModelOptions& options = {});

} // namespace arcmesh::sfm
