#pragma once

// Subject-aware RGB-only alignment support.
//
// The existing aligner treats every verified two-view match as one rigid scene. A small
// object in front of a dominant textured plane, or a rotating subject against a fixed
// board, can therefore be outvoted by the background: the seed, tracks and PnP support
// are built from whichever motion has the most matches. This module measures a
// focal-free plane-versus-parallax decomposition on the raw RGB matches before the
// incremental solve. A dominant plane is treated as background; coherent non-plane
// tracks define a compact candidate subject. Only a clearly supported, compact and
// unambiguous subject is selected. Two comparable subject clusters (or a compact layer
// without enough support) produce an explicit refusal/uncertainty, never a silent
// background-only model.
//
// The module is pure C++ and deterministic. It has no truth, mask, pose, calibration or
// learned-model input; every cue is derived from image keypoints and descriptor matches.

#include "sfm/model.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace arcmesh::sfm {

struct ImagePairMatches {
    std::size_t first = 0;
    std::size_t second = 0;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> matches;
    // Optional, parallel to matches: 1 = subject/non-plane match, 0 = background plane.
    // Empty on ordinary raw pairs; filled by analyzeSubjectMotion for subject rows.
    std::vector<char> subject;
};

enum class SubjectMode {
    Off,     // byte-reproducible legacy path: no subject analysis
    Auto,    // select a clear subject, otherwise use the single-scene path
    Require  // require a clear subject; refuse single-scene/ambiguous/insufficient
};

enum class SubjectDecision {
    Disabled,
    SingleScene,
    Subject,
    Ambiguous,
    Insufficient
};

struct SubjectOptions {
    // Focal-free homography RANSAC. Coordinates are level-zero integer pixel centers.
    int homographyMaxIterations = 300;
    double homographyThresholdPx = 3.0;
    int homographyMinInliers = 20;
    double planeMinInlierRatio = 0.30;
    // A second coherent plane on the primary-plane outliers is the subject face /
    // foreground layer. It must be supported independently, not just be a random outlier
    // subset.
    // Two-plane role assignment.  A small textured subject face can produce more matches
    // than the surrounding background, so the primary homography is not always the
    // background.  A second plane is fitted on the primary-plane outliers; the plane whose
    // inliers span the larger image area is treated as background.  This keeps the compact
    // subject layer when the primary plane locked onto the subject face, and falls back to
    // the primary plane when the second fit is weak, degenerate or similarly compact.
    int secondaryHomographyMinInliers = 20;
    double secondaryHomographyMinRatio = 0.20;
    // The secondary plane becomes the background only when it spans at least this multiple
    // of the primary plane's inlier bounding-box area.  This is a role decision, not a
    // second subject; similar extents keep the legacy primary-plane assignment.
    double backgroundSpreadRatio = 1.25;
    // A background plane must span at least this fraction of the image bounding box, and
    // only a compact primary plane may be reclassified.  A compact object face is never
    // promoted to background just because it is slightly wider than another object face.
    double backgroundMinSpread = 0.25;
    // A plane must explain at least this fraction of analyzed pairs before it is treated
    // as a dominant background structure.
    double planeMinPairFraction = 0.25;
    // Coherent non-plane tracks and their image support.
    int minTrackObservations = 3;
    int minSubjectTracks = 12;
    double minViewCoverage = 0.60;
    int minFeaturesPerView = 5;
    double maxMedianBoxAreaFraction = 0.55;
    double boxMarginFraction = 0.06;
    int minSubjectPairMatches = 8;
    // A subject track must be non-plane in most of its two-view links; a background
    // feature that is occasionally an outlier must not enter the compact cluster.
    double minNonPlaneTrackFraction = 0.70;
    // Densest compact spatial cluster of subject tracks (normalized image coordinates).
    int densityGrid = 16;
    int minDenseTracks = 4;
    double clusterRadius = 0.16;
    // A track observation farther than this (normalized image units) from the track's
    // median position is a mismatched observation, not part of the subject box.
    double maxObservationDistance = 0.16;
    // If the all-in-box and subject-only two-view rotations agree within this angle, the
    // scene is treated as one camera motion and the all-in-box support is retained. A larger
    // disagreement is competing subject/background motion: publish subject-only inliers.
    double motionAgreementDeg = 2.0;
    // Two spatial track clusters are ambiguous only when both are substantial and their
    // normalized centroids are separated by this fraction of the image diagonal.
    double ambiguityMinTrackFraction = 0.50;
    double ambiguitySeparation = 0.25;
    // Two dense clusters are two subjects when they are co-visible in the same images and
    // both are substantial. A smaller secondary cluster does not veto the dominant subject;
    // this is an explicit uncertainty gate, not a background fallback.
    double ambiguityCoVisibility = 0.50;
    std::uint32_t ransacSeed = 0x5EED1234u;
};

struct SubjectBox {
    bool valid = false;
    double x0 = 0.0;
    double y0 = 0.0;
    double x1 = 0.0;
    double y1 = 0.0;

    [[nodiscard]] bool contains(double x, double y) const
    {
        return valid && x >= x0 && x <= x1 && y >= y0 && y <= y1;
    }
};

// A per-image convex hull of the solved subject points.  It is a dense-input
// handoff: the optional subject-images output masks outside this hull so the normal
// dense stage cannot match the background at the subject depth.
struct SubjectHull {
    std::string image;
    std::vector<std::pair<double, double>> points;
};

struct SubjectReport {
    bool enabled = false;
    bool abstain = false;
    SubjectDecision decision = SubjectDecision::Disabled;
    std::string decisionName;
    std::string reason;
    int images = 0;
    int analyzedPairs = 0;
    int planePairs = 0;
    int secondaryPairs = 0;
    int secondaryBackgroundPairs = 0;
    double planePairFraction = 0.0;
    int candidateTracks = 0;
    int subjectTracks = 0;
    int subjectViews = 0;
    int selectedPairs = 0;
    int selectedMatches = 0;
    double medianBoxAreaFraction = 0.0;
    double ambiguitySeparation = 0.0;
    int densityPeakTracks = 0;
    double densityPeakX = 0.0;
    double densityPeakY = 0.0;
    // Post-solve subject-depth refinement: a substantial far depth mode is the
    // background plane.  The sparse model keeps only the near subject mode.
    bool depthRefined = false;
    double depthCut = 0.0;
    int depthRemoved = 0;
    int depthKept = 0;
    std::vector<SubjectBox> boxes;
    std::vector<SubjectHull> hulls;
    // Published only with --subject-handoff: a self-contained model + PNG directory whose
    // images.txt names match the files the dense loader reads.
    int handoffImages = 0;
    std::string handoffDirectory;
};

struct SubjectAnalysis {
    SubjectDecision decision = SubjectDecision::Disabled;
    SubjectReport report;
    std::vector<ImagePairMatches> pairs; // subject-filtered; empty unless decision == Subject
    std::vector<SubjectBox> boxes;
};

// Deterministic plane-versus-parallax analysis over the supplied raw match graph.
// `pairs` may be the strict or wide candidate set; callers usually pass the union with
// the larger match list per image pair. The returned subject pairs contain only matches
// whose two keypoints fall inside the per-image subject boxes.
[[nodiscard]] SubjectAnalysis analyzeSubjectMotion(const std::vector<ImageFeatures>& features,
                                                   const std::vector<ImagePairMatches>& pairs,
                                                   SubjectMode mode,
                                                   const SubjectOptions& options);

[[nodiscard]] const char* subjectDecisionName(SubjectDecision decision);

// Post-solve subject refinement, called only when a clear subject was selected.
// Removes a substantial far depth mode (the background plane) from the sparse model
// and records a per-image convex hull of the remaining subject points.  The depth
// split requires a clear gap and a substantial far cluster; an ordinary single-depth
// scene is left untouched.  This never changes camera poses or registration.
void refineSubjectModel(SfmModel& model, SubjectReport& report);

} // namespace arcmesh::sfm
