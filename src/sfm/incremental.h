#pragma once

// The incremental driver of `arcmesh align`: exhaustive candidate pairs for small
// captures, A770 matching, two-view verification, a seed pair, then PnP registration of
// the remaining views with triangulation and local/global bundle adjustment. The output
// is a COLMAP-text-compatible sparse model. Diagnostics distinguish skipped images,
// rejected pairs and disconnected captures instead of reporting a false success.

#include "gpu/runtime.h"
#include "sfm/camera_qualification.h"
#include "sfm/matching.h"
#include "sfm/global_sfm.h"
#include "sfm/model.h"
#include "sfm/solve.h"
#include "sfm/subject_motion.h"
#include "sfm/two_view.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace arcmesh::sfm {

// Offline evaluation seam ONLY: a precomputed match list for one pair, indexed into the
// name-sorted feature order the driver produces. `arcmesh align` never sets this; it exists
// so tests and offline diagnostics can feed trusted correspondences through the native
// verifier, graph, PnP and BA without touching the matcher (see tools/sfm_ablation.cpp).
struct InjectedPair {
    std::size_t first = 0;
    std::size_t second = 0;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> matches;
};

// Two-view verifier backend. Native is the in-tree FP64 8-point + cheirality solver;
// OpenCV runs the pinned in-process 5-point solver (cv::findEssentialMat/recoverPose) and
// then the SAME native support gates, so acceptance thresholds never differ by backend.
enum class PairVerifier { Native, OpenCV };

// Resection solver used when growing registered cameras.
enum class PnpSolver {
    Dlt,           // Native FP64 6-point DLT RANSAC (the reproducible reference path).
    OpenCVMinimal  // Pinned in-process OpenCV P3P minimal hypotheses, native scoring/refinement.
};

struct AlignOptions {
    MatchOptions match;
    TwoViewOptions twoView;
    PnpOptions pnp;
    BaOptions ba;
    PairVerifier verifier = PairVerifier::Native;
    // Opt-in calibrated rescue for the focal-free-F near-planar degeneracy: a pair that
    // fails the native verifier (after the optional pose refinement) is retried with the
    // pinned in-process 5-point essential solver and still has to pass the SAME native
    // support/baseline/angle gates. The native verifier remains the primary path; off by
    // default so the frozen baseline is byte-reproducible.
    bool calibratedPairFallback = false;
    PnpSolver pnpSolver = PnpSolver::Dlt; // Resection solver for camera growth.
    // Subject-aware pre-solve. Auto keeps ordinary single-scene captures on the
    // byte-reproducible path and only filters a clearly supported compact subject.
    // Off reproduces the legacy path exactly; Require refuses when no subject is clear.
    SubjectMode subjectMode = SubjectMode::Off;
    SubjectOptions subject;
    // Corroboration gate for a 2D-3D correspondence feeding PnP: the track must carry a live
    // 3D point AND have at least this many REGISTERED observer views, unless the keypoint has
    // a directly verified edge to a registered view. When pnpRequireDirectVerifiedEdge is
    // set, only direct edges are used (the strictest corroboration).
    int pnpMinCorroboratingViews = 2;
    bool pnpRequireDirectVerifiedEdge = true; // default reproduces the validated direct-edge path
    // Opt-in multi-view corroboration for resection (--pnp-multiview-support): a 2D-3D
    // correspondence may place a camera only when its track is observed by at least
    // pnpMinCorroboratingViews OTHER already-registered cameras in addition to the direct
    // verified edge. A single high-inlier two-view edge can otherwise seed a self-consistent
    // wrong camera on a near-planar surface; two independent observers break that loop.
    bool pnpRequireMultiviewSupport = false;
    // When set, descriptor matching is skipped and these pairs are verified as given.
    // Production alignment leaves this null.
    const std::vector<InjectedPair>* injectedMatches = nullptr;
    // Optional diagnostic log sink (offline tools only; production leaves it null): one
    // line per PnP attempt with the correspondence count and the outcome.
    const std::function<void(const std::string&)>* debugLog = nullptr;
    double focalPriorFactor = 1.2; // Focal prior: focal = factor * max(width, height).
    // Bounded image-only focal bootstrap: the whole bounded reconstruction (verification,
    // seed, tracks, PnP, BA) runs once per candidate factor and the result with the most
    // registered cameras (then lowest residual) wins. The prior factor is always included.
    // The range covers wide-angle to telephoto lenses; no reference intrinsics, no relaxed
    // threshold. Matching runs once and is shared by all candidates.
    std::vector<double> focalCandidates = {0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2,
                                           1.4, 1.6, 1.8, 2.0, 2.2};
    int maximumImages = 64;
    int maximumRegistrationRounds = 64;
    double minimumRegisteredFraction = 0.5; // Below this the run reports a partial failure.
    // Submap merge: minimum number of shared live triangulated tracks required before
    // another seed's submap is aligned by a similarity estimated from those shared 3D
    // observations (input-derived scale only) and joined into the best seed's model.
    int submapMergeMinSharedTracks = 30;
    // Opt-in leave-one-camera-out pose polishing rounds on the winning candidate.
    // 0 (default) keeps the byte-reproducible baseline; >0 enables the repair pass.
    int cameraPolishRounds = 0;
    // Opt-in cross-validated calibration refinement iterations on the winning candidate
    // (block-coordinate BA judged on a fixed held-out observation partition). 0 = default.
    int cvRefineIterations = 0;
    // With cvRefineIterations > 0, the intrinsics block refines the SHARED principal point
    // (cx, cy) together with (f, k1) - the coupled model the fixed-graph evidence supports.
    bool cvRefinePrincipalPoint = true;
    // Opt-in align-time focal/distortion observability guard (--focal-guard). After the
    // normal RGB-only focal/bootstrap/final BA, abstain (no model published by the align
    // driver) when the shared radial calibration has no interior solution or support is
    // too weak; otherwise publish the unchanged model. A held-out calibration diagnostic
    // is recorded on a copy. Default false preserves the byte-reproducible path.
    bool focalObservabilityGuard = false;
    // Opt-in substantive self-calibration profile (--focal-profile): profile the focal
    // cost with poses/points re-optimized at fixed intrinsics, compare pinhole vs radial
    // models, and recover a bounded model only when the profile is interior and stable.
    // The publisher focal/GT never enter this path. Default false.
    bool focalProfile = false;
    // Deferred-influence guards against a wrong provisional pose contaminating its own
    // track geometry (the matched counterfactual: re-initializing the landmarks touched by
    // the bad pose fixed wide30). When set: (a) at registration, new tracks are triangulated
    // from ALREADY-established cameras only (fallback to the new camera if no established
    // pair exists); (b) each cv-refine iteration first re-triangulates every track from all
    // observers EXCEPT its youngest one, so no pose initializes the points it observes.
    // Opt-in; default false keeps the byte-reproducible baseline.
    bool deferredTriangulation = false;
    bool structureQuarantine = false;
    // Opt-in native JOINT calibration: the final intrinsics BA (and the cv-refine intrinsics
    // block) refine the shared (f, k1, k2) together with poses/points in one LM system.
    // Matched fixed-graph evidence: on the deferred wide30 graph, fixed K fails (1.067 deg)
    // while joint f+k1+k2 passes (0.816 deg). Default false keeps the byte-reproducible path.
    bool jointCalibrationK2 = false;
    // Opt-in: the final joint intrinsics BA also refines the SHARED principal point
    // (cx, cy) coupled with (f, k1, k2) in the same LM system. Matched fixed-graph
    // evidence on DTU scan1 (runs/w1-dense-calibration): shared-pp moves the frozen
    // score from 0.563 deg / 0.881% to 0.231 deg / 0.387% max center where shared
    // f+k1+k2 alone is already converged; the selection stays fail-closed on the
    // in-sample residual, and the default (false) keeps the byte-reproducible path.
    bool jointCalibrationPP = false;
    // Opt-in guarded variant of jointCalibrationPP (--joint-calib-pp-guard): the free
    // shared principal point is applied only when the RGB-only split-half
    // withheld-observation guard accepts it (guardPrincipalPoint in src/sfm/solve.cpp);
    // otherwise the export is byte-identical to the centered incumbent. Default false.
    bool jointCalibrationPPGuard = false;
    // Opt-in RGB-only candidate RANKING rule: at equal registration coverage, rank by the
    // fixed-identity common match score (capped mean, then penalized count) BEFORE point
    // count. The default comparator keeps point-count priority (byte-reproducible legacy).
    bool rankByCommonScore = false;
    // Opt-in focal-bootstrap ranking: at equal registration coverage and publishability,
    // prefer the candidate whose final fitted geometry has the lower mean reprojection
    // residual before the held-out/common tie-breaks. Mean residual is the only score
    // computed on every candidate's own fully optimized geometry; on sparse/repetitive
    // textures the short held-out refit can prefer a grossly wrong focal branch whose
    // in-bootstrap tracks happen to generalise. Default false preserves legacy ranking.
    bool rankByReprojection = false;
    bool cameraPolishVerbose = false; // per-camera polish diagnostics in the report
    // Opt-in global long-track geometry refinement: after the normal solve, run a
    // pose+point BA on tracks with at least longTrackMinObservations views, then a
    // full-observation BA from that state. The long tracks are the independent,
    // loop-spanning evidence; short local chains cannot move the global gauge alone.
    // Default false keeps the byte-reproducible path.
    bool longTrackBa = false;
    int longTrackMinObservations = 5;
    // Opt-in global pose-graph initialization from the verified two-view relative poses:
    // rotation averaging then translation averaging, followed by one full-observation BA.
    // The relative poses are RGB-only and independent of the incremental 3D points, so
    // loop-spanning pairs can move the global gauge. Fail-closed on the all-observation mean.
    bool poseGraph = false;
    // Opt-in independent global initialization from verified two-view relative poses,
    // before any incremental PnP. Default false preserves the incremental path.
    bool globalInit = false;
    // Opt-in complete RGB-only multi-view acceptance of OpenCV pair refits: the bootstrap
    // keeps the verified baseline poses; after the winning candidate, raw refit proposals
    // are scored against independent third-view track prediction and only accepted ones
    // are rebuilt through the full incremental path, with a whole-model fallback. Requires
    // the OpenCV verifier and is mutually exclusive with legacy twoView.refitOnInliers.
    // CLOSED for this release: the third-view+common-score rule did not transfer on the
    // independent dragon32 capture. The flag is rejected by the driver; the field remains
    // for the frozen evidence and tests only.
    bool pairRefitMultiview = false;
    // Opt-in native RGB-only whole-camera qualification of the final model. The check is
    // report-only unless cameraQualificationGuard is set, in which case a fail/abstain
    // makes the driver fail closed and publish no model.
    bool cameraQualification = false;
    bool cameraQualificationGuard = false;
    // Opt-in camera-qualified focal selection (--camera-qualified-select): the image-only
    // rank-common rule chooses the focal candidate first (held-out track/common residual at
    // equal coverage), then the RGB-only whole-camera leave-one-out check is a FAIL-CLOSED
    // admission guard on that winner. A physically wrong focal cannot replace the
    // image-only winner merely because its own model is internally self-consistent; the
    // run abstains instead of publishing it. Default false keeps the byte-reproducible path.
    bool cameraQualifiedSelection = false;
    // Opt-in verified same-focal island bridge (--island-bridge): unregistered blocks that
    // are internally connected by verified pairs are bootstrapped locally and joined only
    // when independent held-out track prediction validates the overlap. Default false keeps
    // the byte-reproducible incremental path.
    bool islandBridge = false;
    // Opt-in descriptor-guided frontier PnP inside the island bridge
    // (--guided-frontier-pnp): widen the PnP correspondence pool by NN-matching
    // candidate keypoints to triangulated-track keypoints when direct verified
    // PnP fails. Default false; the align auto-policy retry must NOT enable it,
    // so the qualified default path is byte-identical with or without this code.
    // Only the photos-v9 candidate passes the flag explicitly.
    bool guidedFrontierPnp = false;
    GlobalSfmOptions globalSfm;
};

struct LongTrackBaReport {
    bool enabled = false;
    int longTrackPoints = 0;
    int longTrackObservations = 0;
    double beforeAllMean = 0.0;
    double afterAllMean = 0.0;
    double beforeLongMean = 0.0;
    double afterLongMean = 0.0;
    bool accepted = false;
    std::string decision;
};

struct PoseGraphReport {
    bool enabled = false;
    int pairs = 0;
    int cameras = 0;
    double beforeAllMean = 0.0;
    double afterAllMean = 0.0;
    double beforeLongMean = 0.0;
    double afterLongMean = 0.0;
    bool accepted = false;
    std::string decision;
};

struct FocalProfileSample {
    double scale = 1.0;
    double focalPx = 0.0;
    double trainSse = 0.0;
    double heldOutSse = 0.0;
    bool ok = false;
};

struct FocalProfileReport {
    bool enabled = false;
    bool identifiable = false;
    bool abstain = true;
    bool stableCurrent = false;
    bool localMinima = false;
    bool startDisagreement = false;
    bool radialSupported = false;
    bool radialAtBound = false;
    std::string decision;
    std::string modelSelected;
    int observations = 0;
    int points = 0;
    int images = 0;
    double currentFocalPx = 0.0;
    double bestFocalPx = 0.0;
    double uncertaintyPct = 0.0;
    double radialSpreadP10 = 0.0;
    double radialSpreadP90 = 0.0;
    double motionSpanDeg = 0.0;
    double currentHeldSse = 0.0;
    double bestHeldSse = 0.0;
    std::vector<FocalProfileSample> pinhole;
    std::vector<FocalProfileSample> radial;
    SfmModel recoveredModel;
};

struct FocalGuardReport {
    bool enabled = false;
    bool identifiable = false;
    bool abstain = true;
    bool enoughSupport = false;
    bool k1AtBound = false;
    bool k2AtBound = false;
    bool calibrationAccepted = false;
    int points = 0;
    int imagesRegistered = 0;
    double focalPx = 0.0;
    double k1 = 0.0;
    double k2 = 0.0;
    double k1Bound = 2.0;
    double k2Bound = 2.0;
    double heldOutBefore = 0.0;
    double heldOutAfter = 0.0;
    double focalAfter = 0.0;
    double k1After = 0.0;
    std::string decision;
};

// Opt-in RGB-only multi-view acceptance of two-view refits. Pair support is recorded but
// never decides admission; independent third-view track prediction and a full-model
// rebuild guard do.
struct PairRefitMultiviewReport {
    bool enabled = false;
    int proposals = 0;
    int gatePassing = 0;
    int accepted = 0;
    int rejected = 0;
    int insufficient = 0;
    int independentTracks = 0;
    int improvedTracks = 0;
    int worsenedTracks = 0;
    double medianImprovementPx = 0.0;
    bool rebuilt = false;
    bool modelAccepted = false;
    int baselineRegistered = 0;
    int refitRegistered = 0;
    double baselineCommonCappedMeanPx = 0.0;
    int baselineCommonPenalized = 0;
    double refitCommonCappedMeanPx = 0.0;
    int refitCommonPenalized = 0;
    double proposalSeconds = 0.0;
    double rebuildSeconds = 0.0;
    std::string decision;
    std::vector<std::string> details;
};

// Opt-in verified same-focal island bridge. After ordinary seed growth (and the
// seed-submap merge), any still-unregistered block that is internally connected by
// verified pairs is bootstrapped as its own local submodel at the SAME focal. The
// island is joined to the accepted model only when shared live tracks align it under
// a similarity that is estimated on one deterministic half of those tracks and then
// predicts the OTHER half into the already-registered cameras (held-out track
// prediction). Insufficient overlap, a weak consensus, bad held-out prediction or
// bad parallax all abstain and leave the model untouched.
struct IslandBridgeReport {
    bool enabled = false;
    int islandsDetected = 0;
    int islandsAttempted = 0;
    int islandsBootstrapped = 0;
    int islandsAccepted = 0;
    int addedViews = 0;
    int bridgeTracks = 0;
    int fitTracks = 0;
    int heldOutTracks = 0;
    // STRICT held-out evidence for strong insertions: pre-BA prediction from the
    // fit-only pose. The held-out candidate observations are never appended before the
    // acceptance decision. Weak joint-BA fallbacks have no strict pre-BA claim; their
    // post-BA check is reported separately.
    int strongInsertions = 0;
    int weakInsertions = 0;
    int pnpGrowthViews = 0; // support-only fallback growth; no held-out claim
    int strictHeldOutInliers = 0;
    double strictHeldOutMedianPx = 0.0;
    double strictHeldOutP90Px = 0.0;
    // Post-BA consistency check for every accepted insertion. Candidate-view held-out
    // observations are still excluded from the insertion fit/BA; this check uses the
    // accepted main landmarks and the post-BA camera. It is a consistency gate, not the
    // strict pre-BA held-out claim.
    int postBaHeldOutInliers = 0;
    double postBaHeldOutMedianPx = 0.0;
    double postBaHeldOutP90Px = 0.0;
    // Legacy aggregate aliases: heldOutMedian/P90/Inliers are the STRICT values above.
    int heldOutInliers = 0;
    double heldOutMedianPx = 0.0;
    double heldOutP90Px = 0.0;
    std::string heldOutStage;
    double scale = 0.0;
    double parallaxMedianDeg = 0.0;
    double seconds = 0.0;
    std::string decision;
    std::vector<std::string> details;
};

struct BackgroundIsolationReport {
    bool enabled = false;
    bool detected = false;
    bool applied = false;
    double staticFraction = 0.0;
    double foregroundFractionMedian = 0.0;
    double gainMin = 1.0;
    double gainMax = 1.0;
    int rawMedianKeypoints = 0;
    std::string reason;
};

// Whole-search timing for ONE focal candidate (or one extra rebuild attempt). Every
// candidate the driver evaluates gets an entry, including candidates that fail or throw:
// a thrown candidate's category timers are zero but its wall total is still recorded, so
// unsuccessful work is never invisible. `registrationSeconds` keeps the candidate's legacy
// inclusive semantics (its timer spans the bundle adjustments run inside registration);
// `bundleSeconds` is the sum of every BA call in the candidate. Category sums therefore
// overlap by design; `totalSeconds` is the disjoint wall anchor for the candidate.
struct FocalCandidateTiming {
    double focalFactor = 0.0;
    int attempt = 0; // 0 = driver run; the align app layer stamps 1 on auto-policy entries
    std::string label = "focal"; // "focal" or "pair-refit-rebuild"
    double verificationSeconds = 0.0;
    double registrationSeconds = 0.0; // inclusive of in-registration BA (legacy semantics)
    double bundleSeconds = 0.0;
    double qualificationSeconds = 0.0;
    double totalSeconds = 0.0; // candidate wall, including in-candidate qualification
    int imagesRegistered = 0;
    bool failed = false; // the candidate recorded a failure or threw
    std::string failure;
};

struct AlignReport {
    int imagesFound = 0;
    int imagesUsed = 0;
    int imagesRegistered = 0;
    int pairsConsidered = 0;
    int pairsVerified = 0;
    int pairsRejected = 0;
    int points = 0;
    int rawMatches = 0;        // Sum of raw descriptor matches over all considered pairs.
    int verifiedSupport = 0;   // Sum of pose-supported inliers over verified pairs.
    int seedUsablePoints = 0;  // Points the seed pair actually triangulated.
    std::string seedPair;      // Names of the seed pair, for diagnostics.
    int mergedSubmaps = 0;     // Seed submaps joined into the winning model by Sim(3) merge.
    SubjectReport subject;     // Focal-free subject/background motion analysis.
    BackgroundIsolationReport backgroundIsolation; // RGB-only static-backdrop analysis.
    std::string handoffMaskSource;                 // "foreground_mask" or "subject_hull" or empty.
    double meanReprojectionError = 0.0;
    double medianReprojectionError = 0.0;
    double extractionSeconds = 0.0;
    double matchingSeconds = 0.0;
    // Legacy stage times: the WINNING candidate only (verification/registration/bundle)
    // plus the shared matching pass. Retained verbatim for existing consumers; they do
    // NOT account for the whole search. Use the whole-search fields below for that.
    double verificationSeconds = 0.0;
    double registrationSeconds = 0.0;
    double bundleSeconds = 0.0;
    // Whole-search accounting (this driver run). The disjoint wall identity is:
    //   driverSeconds ~= matchingSeconds + sharedVerificationSeconds
    //                    + candidateSecondsTotal + finalRefinementSeconds
    //                    + postCandidateSeconds + otherSeconds
    // where candidateSecondsTotal is the WALL time of the candidate phase
    // (focal candidates evaluate concurrently, plus any pair-refit rebuild),
    // while the focalCandidateTimings totalSeconds entries are per-candidate
    // elapsed times whose sum is total candidate work, not wall. otherSeconds
    // is the measured residual (subject analysis, report fill). Category totals
    // overlap as documented on FocalCandidateTiming and must not be summed
    // across categories.
    double sharedVerificationSeconds = 0.0; // focal-free fundamental RANSAC, computed once
    double verificationSecondsTotal = 0.0;  // shared + every candidate's verification
    double registrationSecondsTotal = 0.0;  // sum of candidate registration (inclusive)
    double bundleSecondsTotal = 0.0;        // sum of candidate bundle + final intrinsics BA
    double candidateSecondsTotal = 0.0;     // candidate phase wall (disjoint bucket)
    double finalRefinementSeconds = 0.0;    // final shared-intrinsics BA grid on the winner
    double postCandidateSeconds = 0.0;      // cv-refine/polish/long-track/pose-graph/profile/
                                            // guard/final qualification + refit evidence
    double otherSeconds = 0.0;              // residual: driverSeconds minus the buckets above
    double driverSeconds = 0.0;             // wall of this alignFeatures run (excl. extraction)
    double autoPolicySeconds = 0.0;         // app layer: wall of the auto-policy retry attempt
    std::vector<FocalCandidateTiming> focalCandidateTimings; // one per evaluated candidate
    double focalFactorUsed = 0.0; // Winning focal factor of the bootstrap.
    double refinedFocalPx = 0.0;    // Shared focal measured by the final intrinsics BA (0 = off).
    double refinedK1 = 0.0;          // Shared radial coefficient measured by the final BA.
    FocalGuardReport focalGuard;     // Opt-in bound/saturation refusal decision.
    PairRefitMultiviewReport pairRefitMultiview; // Opt-in third-view refit admission.
    CameraQualificationReport cameraQualification; // Opt-in whole-camera check.
    double cameraQualificationSeconds = 0.0;
    FocalProfileReport focalProfile; // Opt-in profiled focal/model selection.
    LongTrackBaReport longTrackBa;   // Opt-in long-track global geometry refinement.
    PoseGraphReport poseGraph;       // Opt-in verified-pair pose-graph initialization.
    GlobalSfmReport globalSfm;       // Opt-in independent global initialization.
    IslandBridgeReport islandBridge; // Opt-in same-focal verified island bridge.
    std::vector<std::string> focalCandidateScores; // One "factor: ..." line per candidate.
    // CPU auto-policy (align app layer): the shipped-default CPU run is retried
    // internally with the measured verifier/PnP/ranking policy only when the default
    // run is incomplete. Set by the app layer, never by the driver itself.
    bool autoPolicyTriggered = false;
    bool autoPolicyUsed = false;
    int autoPolicyFirstRegistered = 0;
    int autoPolicyPolicyRegistered = 0;
    std::vector<std::string> skippedImages; // "name: reason".
    std::vector<std::string> rejectedPairs;  // "a-b: reason".
    std::string failure;
    // Draft (instrumentation tranche, not built): QueryPerformanceCounter
    // span of the whole align invocation, set by the app layer. 0 =
    // unavailable (non-Windows or legacy report). Same clock/epoch as the
    // desktop sampler's scheduled_qpc, so load-phase spikes can be
    // attributed to the align window vs the reconstruct window.
    std::int64_t qpcBegin = 0;
    std::int64_t qpcEnd = 0;
    std::int64_t qpcFrequencyHz = 0;
};

struct AlignOutput {
    SfmModel model;
    std::vector<ImageFeatures> features;
    AlignReport report;
};

// Runs the pipeline over already-extracted features. `gpu` may be null, in which case
// matching runs on the CPU reference (logged in the report). The features are consumed
// in the order given; the driver sorts by name internally, so an unordered input is fine.
[[nodiscard]] AlignOutput alignFeatures(DeviceContext* gpu, std::vector<ImageFeatures> features,
                                        const AlignOptions& options);

struct CameraPolishReport {
    int camerasChecked = 0;
    int camerasRepaired = 0; // LOO resection accepted on withheld-support + global BA guard
    int camerasRejected = 0; // no consensus or BA got worse: the accepted pose is preserved
    std::vector<std::string> details; // per-camera diagnostics when verbose is on
};

// Leave-one-camera-out pose polishing. Every registered camera is re-resected from the
// 2D-3D correspondences whose 3D point is independently supported (observed by at least two
// OTHER registered views), then scored against its accepted pose on the same correspondences.
// The LOO pose replaces the accepted pose only when it wins on inlier support at the native
// gate, actually differs, and the global bundle adjustment does not worsen (transactional
// round rollback). All evidence is RGB-derived; no reference data enters here.
struct CvRefineReport {
    int iterations = 0;
    bool accepted = false; // at least one step improved the held-out score (else fail-closed)
    double heldOutBefore = 0.0;
    double heldOutAfter = 0.0;
    double trainBefore = 0.0;
    double trainAfter = 0.0;
    double focalBefore = 0.0;
    double focalAfter = 0.0;
    double k1After = 0.0;
    double cxAfter = 0.0; // shared principal point after refinement (when enabled)
    double cyAfter = 0.0;
    int structureRebuilt = 0; // tracks re-triangulated without their youngest observer
    std::vector<double> focalTrace; // focal after each iteration (diagnostics)
    std::vector<double> heldTrace;  // held-out score after each iteration
};

// Cross-validated global refinement: a FIXED held-out partition of the track observations
// (every 5th by fixed order) is excluded from ALL fitting; each iteration runs one BA step
// with poses+points free (intrinsics frozen) and one with intrinsics free (poses+points
// frozen), both fitted on the train partition only, and is accepted only if the held-out
// capped-mean reprojection improves. Fail-closed: the incumbent model is kept otherwise.
// All evidence is RGB-derived; no reference data.
// Unit-testable candidate ranking key (one entry per focal hypothesis).
struct CandidateRankKey {
    int imagesRegistered = 0;
    bool failed = false;
    int points = 0;
    int verifiedSupport = 0;
    double meanReprojection = 0.0;
    double matchedSampson = 0.0;
    double commonCappedMeanPx = 1e30; // fixed-identity, fixed-denominator common score
    int commonPenalized = 0;
    double heldOutTrackPx = 1e30; // track-level held-out capped mean (every 5th obs)
    double focalFactor = 0.0;
    double focalPriorFactor = 0.0;
    // Optional whole-camera qualification key (--camera-qualified-select).
    bool qualificationComputed = false;
    bool qualificationPass = false;
    bool qualificationAbstain = true;
    int qualificationFailingFolds = 0;
    double qualificationWorstRotationDeg = 1e30;
    double qualificationWorstCenterRel = 1e30;
    double qualificationProjectionP90Px = 1e30;
};

// CPU auto-policy adoption rule (app-layer retry selection), unit-tested in
// sfm_tests. The retry result replaces the shipped-default result ONLY when the
// retry is publishable (no failure recorded by the driver: registered at least
// the driver's minimum fraction) AND improves on the default (default failed,
// or retry registered strictly more views). A failed retry NEVER replaces the
// default, however many views it registered: the default's model, failure
// reason and diagnostics are preserved exactly, so a failed recovery attempt
// cannot degrade a valid partial default or rewrite a refusal.
[[nodiscard]] bool autoPolicyShouldAdopt(int firstRegistered, bool firstFailed,
                                         int policyRegistered, bool policyFailed);

// Returns true when `run` should replace `best`. With rankByCommonScore, coverage still
// dominates; then the track-level held-out capped mean (a fixed every-5th-observation
// partition excluded from a short refit), then the fixed-identity common match score, then
// penalties, then point count - so a candidate with MORE points but WORSE held-out/common
// residual loses.
[[nodiscard]] bool candidateRankBetter(const CandidateRankKey& run, const CandidateRankKey& best,
                                       bool rankByCommonScore,
                                       bool rankByCameraQualification = false,
                                       bool rankByReprojection = false);

// Opt-in verified same-focal island bridge. `model`, `pointOfTrack` and `trackCulled` are
// updated only when an island passes the held-out overlap test and the merged model passes
// the whole-model guard; otherwise they are left byte-identical. `trackList[t]` is the
// global track index space of the incremental run, with pointOfTrack[t] its live main-model
// point (-1 when untriangulated/culled). All evidence is RGB-derived; no reference data.
[[nodiscard]] IslandBridgeReport bridgeUnregisteredIslands(
    SfmModel& model, std::vector<int>& pointOfTrack, std::vector<char>& trackCulled,
    const std::vector<ImageFeatures>& features, const std::vector<VerifiedPair>& pairs,
    const std::vector<std::vector<std::pair<std::size_t, std::uint32_t>>>& trackList,
    const AlignOptions& options);

[[nodiscard]] CvRefineReport cvRefineCalibration(SfmModel& model,
                                                  const std::vector<ImageFeatures>& features,
                                                  const AlignOptions& options, int maxIterations);

// Opt-in focal/distortion observability guard (--focal-guard). Inspects the final shared
// calibration against the solver bounds and a held-out diagnostic; it never modifies the
// model. A bound-saturated or unsupported calibration is not identifiable from the tracks
// and must not be exported for dense reconstruction.
[[nodiscard]] FocalGuardReport evaluateFocalObservabilityGuard(
    const SfmModel& model, const std::vector<ImageFeatures>& features, const AlignOptions& options);

// Profiled focal/model selection over cached RGB tracks. For each trial focal scale and
// camera model, poses+points are re-optimized on a train partition while intrinsics stay
// fixed; held-out robust SSE defines the profile. The simpler pinhole model is preferred
// unless the radial model has measured radial support and a clear held-out gain. The
// current model is retained when the profile cannot beat it within uncertainty. The
// returned recoveredModel is populated only when the profile is interior/stable.
[[nodiscard]] FocalProfileReport profileFocalObservability(
    const SfmModel& model, const std::vector<BaObservation>& observations,
    const AlignOptions& options);

[[nodiscard]] CameraPolishReport polishRegisteredCameras(SfmModel& model,
                                                         const std::vector<ImageFeatures>& features,
                                                         const AlignOptions& options, int rounds);

// Opt-in global long-track BA: uses only tracks with at least longTrackMinObservations
// views as the independent loop-spanning evidence, then a full-observation BA from that
// state. Fail-closed on the all-observation mean; no reference data.
[[nodiscard]] LongTrackBaReport refineWithLongTracks(SfmModel& model,
                                                     const std::vector<BaObservation>& observations,
                                                     const AlignOptions& options);

// Opt-in global pose-graph initialization from verified two-view relative poses. Rotation
// averaging and translation averaging are RGB-only; the result is refined by one full BA
// and accepted only when the all-observation mean does not regress. No reference data.
[[nodiscard]] PoseGraphReport refineWithPoseGraph(
    SfmModel& model, const std::vector<VerifiedPair>& pairs,
    const std::vector<BaObservation>& observations, const AlignOptions& options);

// Stable content identity of one extracted image: an FNV-1a key over the dimensions, all
// keypoints and all descriptors. It depends only on the image bytes, never on the file
// name, so the driver can order images by content and be invariant under rename/reorder.
[[nodiscard]] std::uint64_t featureContentKey(const ImageFeatures& feature);

// Intrinsics prior shared by the driver and the tests: a fixed focal factor with the
// principal point at the image center, in integer pixel-center convention.
[[nodiscard]] Intrinsics priorIntrinsics(std::uint32_t width, std::uint32_t height,
                                         double focalFactor);

// One raw tentative pair for the common validation split.
struct RawMatchPair {
    std::size_t first = 0;
    std::size_t second = 0;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> matches;
};

// A FIXED set of match identities used to compare candidate models: every `stride`-th raw
// match per pair, built once per run, so the identities do not depend on any candidate's
// inlier selection, track set or registration outcome.
struct CommonMatchSet {
    struct Pair {
        std::size_t first = 0;
        std::size_t second = 0;
        std::vector<std::pair<std::uint32_t, std::uint32_t>> matches;
    };
    std::vector<Pair> pairs;
    int stride = 5;
    int total = 0; // fixed denominator: sum of matches over all pairs
};

[[nodiscard]] CommonMatchSet makeCommonMatchSet(const std::vector<RawMatchPair>& rawPairs,
                                                int stride);

struct CommonValidationScore {
    double medianPx = 0.0;
    double p90Px = 0.0;
    double cappedMeanPx = 0.0;
    int total = 0;     // fixed set size (denominator never varies across candidates)
    int penalized = 0; // matches scored at the cap (unregistered, degenerate, behind camera)
};

// Scores a candidate model on the common match set. EVERY held-out match is evaluated:
// unregistered endpoints, failed triangulation or behind-camera geometry score the full cap
// (counted in `penalized`), so dropping frontier evidence can never improve the score.
// NOTE: the matches may have participated in estimation (in-sample identities) - this is
// labeled in the report; no reference data is used here.
[[nodiscard]] CommonValidationScore scoreCommonValidation(const SfmModel& model,
                                                          const std::vector<ImageFeatures>& features,
                                                          const CommonMatchSet& set,
                                                          double capPx);

} // namespace arcmesh::sfm
