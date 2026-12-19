#pragma once

// The stage bodies that `arcmesh texture` (T022) and `arcmesh reconstruct` (T023) share.
//
// Everything here was lifted out of texture.cpp: the working-scale view, the plane sweep
// against a set of source views, the sparse fusion and the surface extraction, the charting
// pass with its density search, the bake, the evaluation and the GLB export. Neither
// command owns a second copy, so a change to how a view is loaded or how a texel finds its
// source view cannot make the two disagree about the same atlas.
//
// The functions take explicit inputs and return plain values. Persisting what a stage
// produces is the caller's business (see stage_artifacts.h), which is what lets
// `reconstruct` checkpoint between a sweep and a bake while `texture` stays one pass.

#include "colmap/model.h"
#include "dense_common.h"
#include "surface_export.h"
#include "geometry/analytic_field.h"

#include <stdexcept>

namespace arcmesh {
class DeviceContext; // gpu/runtime.h, forward-declared to keep SYCL out of this header
}
#include "gpu/kernel_telemetry.h"
#include "geometry/atlas.h"
#include "geometry/bake.h"
#include "geometry/camera.h"
#include "geometry/fusion.h"
#include "geometry/glb.h"
#include "geometry/marching_cubes.h"
#include "geometry/mesh_orient.h"
#include "geometry/metrics.h"
#include "geometry/raster.h"
#include "geometry/sweep.h"
#include "image/pyramid.h"

#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace arcmesh::app::surface {

// Empty margin in voxels between an analytic shape and the edge of its field window, so a
// shape that reaches the window boundary is still extracted correctly. The `texture` CLI's
// minimum resolution is derived from it (twice the margin plus room for a surface).
inline constexpr double analyticPaddingVoxels = 4.0;

// One view at the working scale.
//
// `rgb` is linear light, three floats per pixel, and is what the sweep reads. `finalise`
// converts it into pyramid level zero and releases it, then renders the occlusion depth map
// from the frozen mesh: the bake needs both, the sweep needs neither.
struct View {
    arcmesh::Camera camera;  // scaled to the working level
    std::uint64_t id = 0;
    std::string name;
    std::string sha256;
    double scale = 1.0;      // working level / original resolution
    std::vector<float> rgb;  // 3 * width * height, released by finalise
    arcmesh::Pyramid pyramid;
    std::vector<arcmesh::SweepPixel> depthMap; // camera-z depth of the frozen mesh
    std::size_t pyramidBytes = 0;

    [[nodiscard]] arcmesh::SweepImage image() const
    {
        return {rgb.data(), camera.width, camera.height};
    }

    void finalise(const arcmesh::Mesh& mesh);
};

// Depth in the layout fusion, the bake and the density measurement all read: one camera-z
// map per view on that view's own pixel grid. Not owned.
struct DepthMap {
    arcmesh::Camera camera;
    const arcmesh::SweepPixel* depth = nullptr;
    std::size_t pixels = 0;
    const float* confidence = nullptr; // optional per-pixel fusion weight in [0, 1]
};

// Cross-view consistency vote for one candidate pixel, in the model's camera-z
// convention: the candidate's world point has camera-z candidateZ in the other view and
// the other map samples neighborZ there. A sample SIGNIFICANTLY NEARER than the candidate
// means a closer surface may occlude it (possible occlusion - never an agreement vote);
// significantly farther is a visible depth mismatch (a true free-space contradiction);
// within tol is agreement. Occlusion and no-observation never count as agreement.
enum class ConsistencyVote { Agreement, Occluded, Mismatch, None };

[[nodiscard]] inline ConsistencyVote classifyConsistencyVote(double candidateZ, double neighborZ,
                                                             double tol)
{
    if (std::fabs(candidateZ - neighborZ) <= tol) {
        return ConsistencyVote::Agreement;
    }
    return neighborZ < candidateZ ? ConsistencyVote::Occluded : ConsistencyVote::Mismatch;
}

// Local quantization allowance for the agreement tolerance: the sweep samples planes
// uniformly in INVERSE depth over [zmin, zmax], so the camera-z spacing of adjacent
// planes near depth z is ~ z^2 * (1/zmin - 1/zmax) / (planes - 1) (1st-order hypothesis,
// not a proved mismatch cause). Returns max(fallback, that spacing); any invalid input
// (non-finite or non-positive z, degenerate range, planes < 2) falls back to `fallback`
// so bad data can never inflate the tolerance.
[[nodiscard]] inline double consistencyLocalPlaneTol(double cameraZ, double zmin, double zmax,
                                                     std::uint32_t planes, double fallback)
{
    if (!(cameraZ > 0.0) || !std::isfinite(cameraZ) || !(zmin > 0.0) || !(zmax > zmin) ||
        !std::isfinite(zmin) || !std::isfinite(zmax) || planes < 2) {
        return fallback;
    }
    const double spacing = cameraZ * cameraZ * (1.0 / zmin - 1.0 / zmax) / (planes - 1);
    if (!std::isfinite(spacing) || spacing <= 0.0) {
        return fallback;
    }
    return std::max(fallback, spacing);
}

// One other view's vote for a candidate pixel, with that view's solved
// camera centre. The reference view never votes for itself (as in the
// legacy per-view counting), so every record is an "other" view.
struct ConsistencyVoteRecord {
    ConsistencyVote vote = ConsistencyVote::None;
    arcmesh::Vec3 centre;
};

enum class ConsistencyDecisionReason {
    LegacyKeep,
    CandidateAdmit,
    RejectMismatchVeto,
    RejectNoSupport,
    RejectPerViewMismatch,
};

[[nodiscard]] inline const char* consistencyDecisionReasonName(ConsistencyDecisionReason reason)
{
    switch (reason) {
        case ConsistencyDecisionReason::LegacyKeep:
            return "legacy_keep";
        case ConsistencyDecisionReason::CandidateAdmit:
            return "candidate_admit";
        case ConsistencyDecisionReason::RejectMismatchVeto:
            return "reject_mismatch_veto";
        case ConsistencyDecisionReason::RejectNoSupport:
            return "reject_no_support";
        case ConsistencyDecisionReason::RejectPerViewMismatch:
            return "reject_per_view_mismatch";
    }
    return "unknown";
}

// The denominator-aware (W33 covisible-v1) decision for one candidate pixel.
// Legacy semantics are retained verbatim: legacyKeep is exactly
// agreeViews >= minAgree && agreeViews > mismatchViews over per-view votes,
// and a legacy keep is never stripped. The candidate only ADDS admissions
// for pixels legacy rejects, and only when every condition holds:
//   * at least one distinct other centre agrees (agreeCentres >= 1), i.e.
//     supporting centres total >= 2 including the reference centre
//     (supportingCentresInclRef = 1 + agreeCentres; excluding it,
//     supportingCentresExclRef = agreeCentres);
//   * decisive denominator agreeCentres+mismatchCentres >= 1 with
//     decisiveAgreementFraction >= 0.5 (occluded/none/discontinuous views
//     abstain: excluded from the denominator, never counted as support);
//   * no distinct centre mismatches (mismatchCentres == 0: veto);
//   * per-view sanity agreeViews > mismatchViews, and a finite reference.
// Other views are grouped by centre (first-representative greedy grouping
// at centreTolerance; groups within tolerance of the reference centre are
// not independent). A centre's vote priority is Mismatch > Agreement >
// Occluded > None, so aggregation is order independent for coincident
// centres. Non-finite centres never provide candidate support (their
// views still count in the legacy per-view totals).
struct ConsistencyDecision {
    bool keep = false;
    bool legacyKeep = false;
    bool admittedByCandidate = false;
    ConsistencyDecisionReason reason = ConsistencyDecisionReason::RejectNoSupport;
    std::uint64_t agreeViews = 0;
    std::uint64_t mismatchViews = 0;
    std::uint64_t occludedViews = 0;
    std::uint64_t noneViews = 0;
    std::uint64_t agreeCentres = 0;
    std::uint64_t mismatchCentres = 0;
    std::uint64_t occludedCentres = 0;
    std::uint64_t decisiveCentres = 0;
    std::uint64_t supportingCentresInclRef = 0;
    std::uint64_t supportingCentresExclRef = 0;
    double decisiveAgreementFraction = 0.0;
};

[[nodiscard]] inline ConsistencyDecision decideConsistencyVotes(
    const std::vector<ConsistencyVoteRecord>& otherVotes, const arcmesh::Vec3& referenceCentre,
    double centreTolerance, std::uint64_t minAgree)
{
    ConsistencyDecision decision;
    const double tol =
        (std::isfinite(centreTolerance) && centreTolerance >= 0.0) ? centreTolerance : 0.0;
    const bool referenceFinite = arcmesh::isFinite(referenceCentre);
    struct CentreGroup {
        arcmesh::Vec3 representative;
        bool finite = false;
        bool anyMismatch = false;
        bool anyAgreement = false;
        bool anyOccluded = false;
    };
    std::vector<CentreGroup> groups;
    groups.reserve(otherVotes.size());
    for (const ConsistencyVoteRecord& record : otherVotes) {
        switch (record.vote) {
            case ConsistencyVote::Agreement:
                ++decision.agreeViews;
                break;
            case ConsistencyVote::Mismatch:
                ++decision.mismatchViews;
                break;
            case ConsistencyVote::Occluded:
                ++decision.occludedViews;
                break;
            case ConsistencyVote::None:
                ++decision.noneViews;
                break;
        }
        if (!arcmesh::isFinite(record.centre)) {
            CentreGroup group;
            group.finite = false;
            group.anyMismatch = record.vote == ConsistencyVote::Mismatch;
            group.anyAgreement = record.vote == ConsistencyVote::Agreement;
            group.anyOccluded = record.vote == ConsistencyVote::Occluded;
            groups.push_back(group);
            continue;
        }
        CentreGroup* match = nullptr;
        for (CentreGroup& group : groups) {
            if (group.finite &&
                arcmesh::norm(group.representative - record.centre) <= tol) {
                match = &group;
                break;
            }
        }
        if (match == nullptr) {
            groups.push_back(CentreGroup{record.centre, true, false, false, false});
            match = &groups.back();
        }
        match->anyMismatch |= record.vote == ConsistencyVote::Mismatch;
        match->anyAgreement |= record.vote == ConsistencyVote::Agreement;
        match->anyOccluded |= record.vote == ConsistencyVote::Occluded;
    }
    for (const CentreGroup& group : groups) {
        if (!group.finite) {
            continue; // cannot prove distinctness: legacy views only
        }
        if (referenceFinite &&
            arcmesh::norm(group.representative - referenceCentre) <= tol) {
            continue; // reference centre: not independent support
        }
        if (group.anyMismatch) {
            ++decision.mismatchCentres;
        } else if (group.anyAgreement) {
            ++decision.agreeCentres;
        } else if (group.anyOccluded) {
            ++decision.occludedCentres;
        }
    }
    decision.decisiveCentres = decision.agreeCentres + decision.mismatchCentres;
    decision.supportingCentresExclRef = decision.agreeCentres;
    decision.supportingCentresInclRef =
        (referenceFinite ? 1 : 0) + decision.agreeCentres;
    decision.decisiveAgreementFraction =
        decision.decisiveCentres > 0
            ? static_cast<double>(decision.agreeCentres) /
                  static_cast<double>(decision.decisiveCentres)
            : 0.0;
    decision.legacyKeep = decision.agreeViews >= minAgree &&
                          decision.agreeViews > decision.mismatchViews;
    decision.admittedByCandidate =
        !decision.legacyKeep && referenceFinite && decision.agreeCentres >= 1 &&
        decision.supportingCentresInclRef >= 2 && decision.mismatchCentres == 0 &&
        decision.decisiveCentres >= 1 && decision.decisiveAgreementFraction >= 0.5 &&
        decision.agreeViews > decision.mismatchViews;
    decision.keep = decision.legacyKeep || decision.admittedByCandidate;
    if (decision.legacyKeep) {
        decision.reason = ConsistencyDecisionReason::LegacyKeep;
    } else if (decision.admittedByCandidate) {
        decision.reason = ConsistencyDecisionReason::CandidateAdmit;
    } else if (decision.agreeCentres == 0) {
        decision.reason = ConsistencyDecisionReason::RejectNoSupport;
    } else if (decision.mismatchCentres > 0) {
        decision.reason = ConsistencyDecisionReason::RejectMismatchVeto;
    } else {
        decision.reason = ConsistencyDecisionReason::RejectPerViewMismatch;
    }
    return decision;
}

// W34 geometric-independence candidate (separate from W33, never stacked
// on it). One other view's vote for a candidate pixel, with that view's
// solved camera centre and focal length in pixels. The reference view
// never votes for itself.
struct GeometricConsistencyVoteRecord {
    ConsistencyVote vote = ConsistencyVote::None;
    arcmesh::Vec3 centre;
    double focalPx = 0.0;
};

// Along-reference-ray conditioning half-width of one agreeing view: moving
// the candidate along the reference sightline by t displaces its bearing
// in the other view by t*sin(theta), where theta is the angle between the
// reference sightline (referenceCentre -> candidate) and the other
// sightline (otherCentre -> candidate). The other view samples its
// sightline to +/-1/2 pixel, i.e. a transverse half-width at the candidate
// of 0.5*D/focalPx (D = distance to the other centre), so agreement from
// that view localizes the candidate along the reference ray only to
// within U = (0.5*D/focalPx)/sin(theta). Returns +infinity for degenerate
// input (non-finite geometry, zero distance, non-positive focal, or
// collinear/opposite sightlines sin(theta) == 0): such a view provides no
// triangulation conditioning at any scale.
[[nodiscard]] inline double geometricConditioningHalfWidth(const arcmesh::Vec3& candidatePoint,
                                                           const arcmesh::Vec3& referenceCentre,
                                                           const arcmesh::Vec3& otherCentre,
                                                           double focalPx)
{
    if (!arcmesh::isFinite(candidatePoint) || !arcmesh::isFinite(referenceCentre) ||
        !arcmesh::isFinite(otherCentre) || !(focalPx > 0.0) || !std::isfinite(focalPx)) {
        return std::numeric_limits<double>::infinity();
    }
    const arcmesh::Vec3 referenceRay = candidatePoint - referenceCentre;
    const arcmesh::Vec3 otherRay = candidatePoint - otherCentre;
    const double referenceLength = arcmesh::norm(referenceRay);
    const double otherLength = arcmesh::norm(otherRay);
    if (!(referenceLength > 0.0) || !(otherLength > 0.0)) {
        return std::numeric_limits<double>::infinity();
    }
    const arcmesh::Vec3 referenceUnit = referenceRay / referenceLength;
    const arcmesh::Vec3 otherUnit = otherRay / otherLength;
    const double sinTheta = arcmesh::norm(arcmesh::cross(referenceUnit, otherUnit));
    if (!(sinTheta > 0.0) || !std::isfinite(sinTheta)) {
        return std::numeric_limits<double>::infinity();
    }
    return (0.5 * otherLength / focalPx) / sinTheta;
}

enum class GeometricConsistencyDecisionReason {
    LegacyKeep,
    CandidateAdmit,
    RejectMismatchVeto,
    RejectNoSupport,
    RejectNotConditioned,
    RejectPerViewMismatch,
};

[[nodiscard]] inline const char* geometricConsistencyDecisionReasonName(
    GeometricConsistencyDecisionReason reason)
{
    switch (reason) {
        case GeometricConsistencyDecisionReason::LegacyKeep:
            return "legacy_keep";
        case GeometricConsistencyDecisionReason::CandidateAdmit:
            return "candidate_admit";
        case GeometricConsistencyDecisionReason::RejectMismatchVeto:
            return "reject_mismatch_veto";
        case GeometricConsistencyDecisionReason::RejectNoSupport:
            return "reject_no_support";
        case GeometricConsistencyDecisionReason::RejectNotConditioned:
            return "reject_not_conditioned";
        case GeometricConsistencyDecisionReason::RejectPerViewMismatch:
            return "reject_per_view_mismatch";
    }
    return "unknown";
}

struct GeometricConsistencyDecision {
    bool keep = false;
    bool legacyKeep = false;
    bool admittedByCandidate = false;
    GeometricConsistencyDecisionReason reason =
        GeometricConsistencyDecisionReason::RejectNoSupport;
    std::uint64_t agreeViews = 0;
    std::uint64_t mismatchViews = 0;
    std::uint64_t occludedViews = 0;
    std::uint64_t noneViews = 0;
    std::uint64_t agreeCentres = 0;
    std::uint64_t mismatchCentres = 0;
    std::uint64_t decisiveCentres = 0;
    std::uint64_t conditionedCentres = 0;
    double bestHalfWidth = std::numeric_limits<double>::infinity();
    // Minimum U/(2*voxel) over agreeing records of agreeing centres; <= 1
    // exactly when some agreeing centre is conditioned.
    double bestRatio = std::numeric_limits<double>::infinity();
};

// The W34 geometric-independence decision for one candidate pixel. Legacy
// semantics are retained verbatim: legacyKeep is exactly
// agreeViews >= minAgree && agreeViews > mismatchViews over per-view
// votes, and a legacy keep is never stripped. The candidate only ADDS
// admissions for pixels legacy rejects, and only when every condition
// holds:
//   * at least one geometrically conditioned agreeing centre: some
//     agreeing view of a distinct centre (grouping and vote priority
//     Mismatch > Agreement > Occluded > None exactly as W33, reference
//     group excluded) with geometricConditioningHalfWidth <= 2*voxel,
//     the existing fixed agreement-tolerance scale. One such centre
//     plus the reference sightline is a well-conditioned triangulation
//     pair; a lone narrow-baseline/revisit/collinear/coarse-sampling
//     neighbour is not counted as independent corroboration.
//   * no distinct centre mismatches (mismatchCentres == 0: veto);
//   * per-view sanity agreeViews > mismatchViews;
//   * finite reference centre, candidate point and positive voxel size.
// Occluded/none neighbours abstain. Aggregation is order independent
// (per-group any-agreeing-view conditioning, centre priority votes).
// Uniform scaling of centres, point, tolerance and voxel leaves the
// decision and bestRatio unchanged (focal is in pixels, dimensionless).
[[nodiscard]] inline GeometricConsistencyDecision decideGeometricConsistencyVotes(
    const std::vector<GeometricConsistencyVoteRecord>& otherVotes,
    const arcmesh::Vec3& referenceCentre, const arcmesh::Vec3& candidatePoint,
    double centreTolerance, double voxelSize, std::uint64_t minAgree)
{
    GeometricConsistencyDecision decision;
    const double tol =
        (std::isfinite(centreTolerance) && centreTolerance >= 0.0) ? centreTolerance : 0.0;
    const bool referenceFinite = arcmesh::isFinite(referenceCentre);
    const bool pointFinite = arcmesh::isFinite(candidatePoint);
    const bool voxelValid = std::isfinite(voxelSize) && voxelSize > 0.0;
    const double budget = voxelValid ? 2.0 * voxelSize : 0.0;
    struct CentreGroup {
        arcmesh::Vec3 representative;
        bool finite = false;
        bool anyMismatch = false;
        bool anyAgreement = false;
        bool anyOccluded = false;
        double bestHalfWidth = std::numeric_limits<double>::infinity();
    };
    std::vector<CentreGroup> groups;
    groups.reserve(otherVotes.size());
    for (const GeometricConsistencyVoteRecord& record : otherVotes) {
        switch (record.vote) {
            case ConsistencyVote::Agreement:
                ++decision.agreeViews;
                break;
            case ConsistencyVote::Mismatch:
                ++decision.mismatchViews;
                break;
            case ConsistencyVote::Occluded:
                ++decision.occludedViews;
                break;
            case ConsistencyVote::None:
                ++decision.noneViews;
                break;
        }
        if (!arcmesh::isFinite(record.centre)) {
            CentreGroup group;
            group.finite = false;
            group.anyMismatch = record.vote == ConsistencyVote::Mismatch;
            group.anyAgreement = record.vote == ConsistencyVote::Agreement;
            group.anyOccluded = record.vote == ConsistencyVote::Occluded;
            groups.push_back(group);
            continue;
        }
        CentreGroup* match = nullptr;
        for (CentreGroup& group : groups) {
            if (group.finite &&
                arcmesh::norm(group.representative - record.centre) <= tol) {
                match = &group;
                break;
            }
        }
        if (match == nullptr) {
            groups.push_back(CentreGroup{record.centre, true, false, false, false,
                                         std::numeric_limits<double>::infinity()});
            match = &groups.back();
        }
        match->anyMismatch |= record.vote == ConsistencyVote::Mismatch;
        match->anyAgreement |= record.vote == ConsistencyVote::Agreement;
        match->anyOccluded |= record.vote == ConsistencyVote::Occluded;
        if (record.vote == ConsistencyVote::Agreement && pointFinite && referenceFinite) {
            const double halfWidth = geometricConditioningHalfWidth(
                candidatePoint, referenceCentre, record.centre, record.focalPx);
            match->bestHalfWidth = std::min(match->bestHalfWidth, halfWidth);
        }
    }
    for (const CentreGroup& group : groups) {
        if (!group.finite) {
            continue; // cannot prove distinctness: legacy views only
        }
        if (referenceFinite &&
            arcmesh::norm(group.representative - referenceCentre) <= tol) {
            continue; // reference centre: not independent support
        }
        if (group.anyMismatch) {
            ++decision.mismatchCentres;
        } else if (group.anyAgreement) {
            ++decision.agreeCentres;
            if (voxelValid && group.bestHalfWidth <= budget) {
                ++decision.conditionedCentres;
            }
            if (voxelValid && std::isfinite(group.bestHalfWidth)) {
                decision.bestHalfWidth = std::min(decision.bestHalfWidth, group.bestHalfWidth);
            }
        }
    }
    decision.decisiveCentres = decision.agreeCentres + decision.mismatchCentres;
    if (voxelValid && std::isfinite(decision.bestHalfWidth)) {
        decision.bestRatio = decision.bestHalfWidth / budget;
    }
    decision.legacyKeep = decision.agreeViews >= minAgree &&
                          decision.agreeViews > decision.mismatchViews;
    decision.admittedByCandidate =
        !decision.legacyKeep && referenceFinite && pointFinite && voxelValid &&
        decision.conditionedCentres >= 1 && decision.mismatchCentres == 0 &&
        decision.agreeViews > decision.mismatchViews;
    decision.keep = decision.legacyKeep || decision.admittedByCandidate;
    if (decision.legacyKeep) {
        decision.reason = GeometricConsistencyDecisionReason::LegacyKeep;
    } else if (decision.admittedByCandidate) {
        decision.reason = GeometricConsistencyDecisionReason::CandidateAdmit;
    } else if (decision.agreeCentres == 0) {
        decision.reason = GeometricConsistencyDecisionReason::RejectNoSupport;
    } else if (decision.mismatchCentres > 0) {
        decision.reason = GeometricConsistencyDecisionReason::RejectMismatchVeto;
    } else if (decision.conditionedCentres == 0) {
        decision.reason = GeometricConsistencyDecisionReason::RejectNotConditioned;
    } else {
        decision.reason = GeometricConsistencyDecisionReason::RejectPerViewMismatch;
    }
    return decision;
}

// The sweep inputs both commands accept.
struct SweepOptions {
    std::uint32_t planes = 64;
    std::uint32_t patch = 2;
    std::uint32_t minSupport = 1;
    double depthMin = 0.0; // both zero: the range comes from the reference's sparse tracks
    double depthMax = 0.0;
    // Opt-in W30 robust sparse-depth consensus. When set, the reference view's
    // range is taken from the plan instead of the historical 5/95 quintiles;
    // nullptr keeps the historical behavior and fingerprints unchanged.
    const arcmesh::app::dense::SparseRangePlan* rangePlan = nullptr;
    // Opt-in full-cloud range policy (photos workflow): when set and no robust
    // plan is supplied, the automatic range projects every sparse model point
    // into the view (2/98 quantiles, 12% margin) instead of only that image's
    // own track depths. Explicit --depth-min/--depth-max still win.
    bool depthRangeCloud = false;
    // Hypothesis facing check in the CPU sweep scorer (fronto centre test).
    bool facing = false;
};

// Which backend runs the dense stages. Cpu is the reference and the default everywhere;
// Gpu routes the plane sweep and the TSDF fusion through the proven SYCL kernels
// (gpu/sweep.cpp, gpu/fusion.cpp) on the shared DeviceContext. Gpu without a live
// context is a hard error, never a silent CPU fallback.
enum class DeviceBackend { Cpu, Gpu };

[[nodiscard]] inline const char* deviceBackendName(DeviceBackend backend)
{
    return backend == DeviceBackend::Gpu ? "gpu" : "cpu";
}

// The plane sweep for one reference view against its source views, with the sparse-track
// check that says whether the depth it produced is plausible at all. The backend fields
// say what actually ran: with DeviceBackend::Gpu the sweep is float32 on the device, so
// gpuSeconds/gpuPeakBytes carry the device measurement alongside the host-side result.
struct DepthSweep {
    arcmesh::SweepResult sweep;
    arcmesh::DepthRange range;
    bool rangeFromSparse = false;
    // Provenance of the chosen range: "sparse-quantiles", "view-global",
    // "global-fallback-*", or "explicit". The counts make the range decision
    // auditable without reading the depth artifact.
    std::string rangeSource = "sparse-quantiles";
    std::size_t rangeSamples = 0;
    std::size_t rangeUsed = 0;
    std::size_t rangeRejectedOutside = 0;
    std::size_t rangeRejectedNonFinite = 0;
    std::size_t rangeRejectedNonPositive = 0;
    std::size_t rangeRejectedProjection = 0;
    std::size_t rangeRejectedOutOfImage = 0;
    double rangeCoverage = 0.0;
    double rangeGlobalMin = 0.0;
    double rangeGlobalMax = 0.0;
    arcmesh::app::dense::SparseCheck sparse;
    double seconds = 0.0;
    DeviceBackend backend = DeviceBackend::Cpu;
    double gpuSeconds = 0.0;
    std::uint64_t gpuPeakBytes = 0;
    std::string gpuDevice;
    // Per-call compute/transfer/wait attribution behind gpuSeconds (which
    // stays the whole-call wall time). Zero on the CPU backend.
    arcmesh::KernelTimeStats gpuTelemetry;
};

// `sources` borrows views: a sweep reads their images and holds no copy, so a caller can
// name any subset without duplicating megabytes of pixels. The default argument keeps the
// CPU reference for existing callers (`texture`).
[[nodiscard]] DepthSweep sweepViewDepth(const arcmesh::ColmapModel& model,
                                        const arcmesh::ColmapImage& referenceImage,
                                        const View& reference,
                                        const std::vector<const View*>& sources,
                                        const SweepOptions& options,
                                        DeviceBackend backend = DeviceBackend::Cpu,
                                        arcmesh::DeviceContext* gpu = nullptr,
                                        const std::string& gpuDeviceName = {});

// Two source pixels at the mean camera-z depth of the range: the finest voxel the reference
// view can still support. Both commands derive an unset voxel size this way.
[[nodiscard]] inline double deriveVoxelSize(double focal, double minDepth, double maxDepth)
{
    return 2.0 * 0.5 * (minDepth + maxDepth) / std::max(1.0, focal);
}

// How many fusion blocks the field will hold for these depth maps at this voxel size. This is
// the allocation `fuseDepthMaps` performs, called on its own, so the count is the number of
// blocks the run is about to allocate rather than an estimate; it costs one pass over the
// valid depth pixels.
[[nodiscard]] inline std::uint64_t surfaceBlockCount(const std::vector<DepthMap>& depthMaps,
                                                     double voxelSize,
                                                     std::uint64_t censusBudgetBytes = 0)
{
    if (depthMaps.empty()) {
        throw std::runtime_error("Block counting needs at least one depth map.");
    }
    if (!std::isfinite(voxelSize) || !(voxelSize > 0.0)) {
        throw std::runtime_error("Block counting needs a positive voxel size.");
    }
    std::vector<arcmesh::FusionView> views;
    views.reserve(depthMaps.size());
    for (const DepthMap& map : depthMaps) {
        if (map.depth == nullptr ||
            map.pixels != static_cast<std::size_t>(map.camera.width) * map.camera.height) {
            throw std::runtime_error("A depth map does not cover its camera's pixel grid.");
        }
        views.push_back(arcmesh::FusionView{map.camera, map.depth, nullptr});
    }
    arcmesh::FusionOptions options;
    options.voxelSize = voxelSize;
    options.budgetBytes = censusBudgetBytes;
    std::size_t pixelsUsed = 0;
    return static_cast<std::uint64_t>(
        arcmesh::allocateSurfaceBlocks(views, options, pixelsUsed).size());
}

// Ceiling on the block count a run may ask for. A block is 8^3 voxels of 12 bytes held in
// memory while it is fused, so the block count is the fuse stage's memory demand: two million
// blocks is about twelve gigabytes of field, past what this machine fuses, which is why a
// derived size that lands above the ceiling is coarsened instead of attempted.
inline constexpr std::uint64_t defaultBlockCeiling = 350000;
// 350,000 blocks is about 2 GiB of field at the 6,144 bytes a block costs
// (8^3 voxels of tsdf, weight and free count). A block count is what the
// allocator answers, so the ceiling is expressed in blocks, and the byte cost
// is stated here rather than guessed at the call site: a derived voxel size that
// would need more is coarsened and reported instead of allocating the 12 GB that
// two million blocks would ask for.

// Supported-resolution policy for `--scale auto`.
//
// The CPU dense reference is qualified on a working grid of at most 512x512
// pixels per view: that is the grid on which the sweep, PatchMatch refinement,
// consistency vote and TSDF fusion have measured runtime and memory. A fixed
// 0.25 working scale downsamples a 512px object capture four times and makes the
// two-pixel voxel 5.25 mm in truth units, which is coarser than the 5 mm surface
// tolerance the same-photo comparison is scored at. `--scale auto` therefore
// spends the available source resolution up to that proven grid instead of
// always dividing it by four: a 512x512 source runs at 1.0, a 1024x1024 source
// at 0.5, and a source at or above 2048px keeps the historical 0.25 floor.
// The explicit default stays 0.25; only a caller that asks for `auto` gets this
// resolution, and the resolved scale is what every fingerprint records.
inline constexpr std::uint64_t supportedWorkingPixels = 512ull * 512ull;
inline constexpr double supportedResolutionFloor = 0.25;
inline constexpr double supportedResolutionCeiling = 1.0;

[[nodiscard]] inline double supportedResolutionScale(std::uint32_t width, std::uint32_t height)
{
    if (width == 0 || height == 0) {
        return supportedResolutionCeiling;
    }
    const double sourcePixels = static_cast<double>(width) * static_cast<double>(height);
    const double scale = std::sqrt(static_cast<double>(supportedWorkingPixels) / sourcePixels);
    return std::clamp(scale, supportedResolutionFloor, supportedResolutionCeiling);
}

// The voxel size fusion will use and the evidence for it: the requested size, the derived one,
// the block count at each, and the warning when the ceiling forced the derived size up.
struct VoxelPlan {
    double requested = 0.0;            // an explicit --voxel; 0 when the size is derived
    double derived = 0.0;              // what the two-pixel rule asks for (times derivedScale)
    double derivedScale = 1.0;         // opt-in multiplier on the two-pixel rule
    double voxelSize = 0.0;            // what fusion uses
    std::uint64_t blocks = 0;          // blocks at voxelSize; 0 until the field measures it
    std::uint64_t blocksAtDerived = 0; // blocks at derived: differs from blocks only when a
                                       // requested size was given or the ceiling coarsened it
    std::uint64_t ceiling = defaultBlockCeiling;
    bool coarsened = false;
    std::string warning; // empty unless the ceiling coarsened the derived size
    // W30 robust range provenance. Only written to voxel.json when the opt-in
    // robust policy supplied the global depth range; the default record is
    // byte-identical to the historical one.
    bool robustRange = false;
    double rangeMin = 0.0;
    double rangeMax = 0.0;
};

// The voxel size a run should use. An explicit request is honoured as given: the operator named
// a size, and changing it silently would make the run's own record wrong. An unset request
// comes from the two-pixel rule, and that rule follows the depth range and the focal length,
// not memory, so a set of high-resolution views can ask for a field no machine holds. The
// derived size is therefore measured against `blockCeiling` and coarsened to the finest size
// that fits, with a warning naming both sizes and both counts. Coarsening is deterministic -
// the same depth maps give the same size - so a resumed run fuses exactly what a cold one did.
//
// The plan measures the derived size unless a fusion working budget is set with an explicit requested
// size (then the diagnostic is skipped rather than making an untracked allocation), and it
// never measures the requested size: that size is used as it stands, and the fused field
// reports its own block count when it exists.
[[nodiscard]] inline VoxelPlan planVoxelSize(const std::vector<DepthMap>& depthMaps, double focal,
                                             double minDepth, double maxDepth,
                                             double requestedVoxel = 0.0,
                                             std::uint64_t blockCeiling = defaultBlockCeiling,
                                             std::uint64_t censusBudgetBytes = 0,
                                             double derivedFloor = 0.0,
                                             double derivedScale = 1.0)
{
    VoxelPlan plan;
    plan.requested = requestedVoxel;
    plan.ceiling = blockCeiling;
    plan.derivedScale = derivedScale > 0.0 ? derivedScale : 1.0;
    plan.derived = deriveVoxelSize(focal, minDepth, maxDepth) * plan.derivedScale;
    // Opt-in floor on the derived size (exact-consensus feed): plane-quantised
    // depths carry quantisation-scale slits a finer voxel cannot bridge.
    // Default 0 keeps the two-pixel rule exactly as before.
    if (derivedFloor > plan.derived) {
        plan.derived = derivedFloor;
    }
    if (censusBudgetBytes != 0 && requestedVoxel > 0.0) {
        // The derived size is only a diagnostic when the operator named a size. Under a
        // run-level memory budget it is skipped entirely: measuring it would be an
        // untracked transient allocation (and could be many times the requested field).
        plan.voxelSize = requestedVoxel;
        plan.blocks = 0;
        plan.blocksAtDerived = 0;
        plan.warning = "derived block count was not measured under the fusion working budget; "
                       "--voxel was used as given";
        return plan;
    }
    // The derived count is always measured: it is what decides whether the ceiling applies, and
    // it is the number a reader needs to see that it did or did not. Under a budget the census
    // stops at the cap instead of allocating past it.
    plan.blocksAtDerived = surfaceBlockCount(depthMaps, plan.derived, censusBudgetBytes);
    if (requestedVoxel > 0.0) {
        // An explicit size needs no measuring pass: it is used as given, and the field fusion is
        // about to allocate reports its own block count when it exists.
        plan.voxelSize = requestedVoxel;
        plan.blocks = 0;
        return plan;
    }
    plan.voxelSize = plan.derived;
    plan.blocks = plan.blocksAtDerived;
    if (plan.blocks <= blockCeiling) {
        return plan;
    }
    // Blocks fall roughly with the square of the voxel size, which is only used to seed the
    // bracket: block alignment and the 3x3x3 band around each point make the count not exactly
    // quadratic, so every step asks the allocator.
    double low = plan.derived; // known to be over the ceiling
    double high = low * std::max(1.01, std::sqrt(static_cast<double>(plan.blocks) /
                                                  static_cast<double>(blockCeiling)));
    while (surfaceBlockCount(depthMaps, high, censusBudgetBytes) > blockCeiling) {
        low = high;
        high *= 1.5;
        if (!std::isfinite(high) || high > 1.0e6) {
            throw std::runtime_error(
                "No voxel size up to 1e6 keeps the field under the block ceiling.");
        }
    }
    // Bisect towards the boundary from a size that is already known to fit, so the plan always
    // ends on a voxel size whose block count was measured, not predicted.
    for (std::uint32_t step = 0; step < 12; ++step) {
        const double middle = 0.5 * (low + high);
        if (surfaceBlockCount(depthMaps, middle, censusBudgetBytes) > blockCeiling) {
            low = middle;
        } else {
            high = middle;
        }
    }
    plan.voxelSize = high;
    plan.blocks = surfaceBlockCount(depthMaps, plan.voxelSize, censusBudgetBytes);
    plan.coarsened = true;
    std::ostringstream warning;
    warning << std::setprecision(9) << "voxel " << plan.derived
            << " derived from the two-pixel rule would need " << plan.blocksAtDerived
            << " fusion blocks, above the " << blockCeiling << " block ceiling; coarsened to "
            << plan.voxelSize << " (" << plan.blocks
            << " blocks). Pass --voxel to choose the size yourself.";
    plan.warning = warning.str();
    return plan;
}

[[nodiscard]] arcmesh::FusionResult fuseDepthMaps(const std::vector<DepthMap>& depthMaps,
                                                  double voxelSize);

// Fusion with an explicit backend, for `reconstruct --device`. The field is the same
// sparse-block FusionResult the CPU reference produces (the GPU flat output is regrouped
// into identical blocks), so extraction and every downstream stage are unchanged; the
// backend fields record what ran and the device measurement. Gpu without a live context
// throws rather than falling back.
struct FuseRun {
    arcmesh::FusionResult field;
    DeviceBackend backend = DeviceBackend::Cpu;
    double gpuSeconds = 0.0;
    std::uint64_t gpuPeakBytes = 0;
    // Accounted fusion working-set peak: census, backend working arrays, the
    // actual GPU result-to-field conversion overlap, and the field plus its
    // serialization copy. This is not process RSS; loaded depth inputs are not
    // charged. The stage records this as its peak and a nonzero budget must cover it.
    std::uint64_t hostPeakBytes = 0;
    std::string gpuDevice;
    arcmesh::KernelTimeStats gpuTelemetry;
};

// `budgetBytes` is the fusion working-set ceiling (0 = unbounded, the historical
// behavior), not process RSS: it covers the sparse census, the CPU/GPU working
// arrays, the conversion overlap and the field/publication copy. A nonzero value
// is checked before the sparse field is allocated and is also applied to the GPU
// device budget, so an over-budget job is refused before it can publish a field
// or mesh. Depth maps already loaded from stage artifacts are read-only inputs
// and are not charged to this fusion budget.
[[nodiscard]] FuseRun fuseDepthMapsDevice(const std::vector<DepthMap>& depthMaps,
                                          double voxelSize, DeviceBackend backend,
                                          arcmesh::DeviceContext* gpu,
                                          const std::string& gpuDeviceName = {},
                                          std::uint64_t budgetBytes = 0);

// Marching cubes over the fused blocks. Throws when the field contains no surface: a stage
// whose whole job is the mesh must not hand an empty mesh to the next one.
[[nodiscard]] arcmesh::Mesh extractSurface(
    const arcmesh::FusionResult& field,
    const arcmesh::MarchingCubesOptions& options = {});

// The depth maps of a view set, in declaration order, for fusion and density measurement.
[[nodiscard]] std::vector<DepthMap> depthMapsOf(const std::vector<View>& views);

// Texel density the depth maps can support: the median of focal / camera-z depth over the
// surface they actually see, sampled with the same stride the T022 CLI used. A density above
// this bakes texels that can only interpolate between source pixels.
[[nodiscard]] double derivedTexelsPerUnit(const std::vector<DepthMap>& depthMaps,
                                          std::size_t& sampleCount);

[[nodiscard]] View loadView(const arcmesh::ColmapModel& model, const arcmesh::ColmapImage& image,
                            const std::filesystem::path& imagesDir, double scale);

// One synthesised view of the analytic rig. The image is converted into the same
// three-channel working form, so nothing downstream can tell it from a decoded photograph.
[[nodiscard]] View syntheticView(const arcmesh::Mesh& mesh, const arcmesh::Camera& camera,
                                 std::array<std::uint8_t, 2> axes,
                                 const arcmesh::SyntheticRigOptions& rig);

struct AnalyticMesh {
    arcmesh::Mesh mesh;
    double voxelSize = 0.0;
    std::string parameters;
    double seconds = 0.0;
};

// The analytic shapes of the `texture` command: a field, sampled and extracted. This is not
// shared with `reconstruct`, which has no use for a synthetic object, but it is part of the
// same stage layer and belongs next to the rig it feeds.
[[nodiscard]] AnalyticMesh buildAnalyticMesh(const std::string& shape, std::uint32_t resolution,
                                             std::uint32_t block);

struct AtlasRequest {
    std::uint32_t atlas = 2048;       // maximum canvas side
    std::uint32_t gutter = 4;
    double texelsPerUnit = 0.0;       // > 0: given; 0: derive from derivedTexelsPerUnit
    double derivedTexelsPerUnit = 0.0; // measured by the caller, 0 when it measured nothing
    std::size_t densitySamples = 0;   // points the measurement used, for the report
};

struct AtlasResult {
    arcmesh::AtlasLayout layout;
    bool densityDerived = false;
    double wantedTexelsPerUnit = 0.0;
    double seconds = 0.0;
};

// Charts the mesh, then shrinks the canvas to the smallest side that still holds the
// requested density. The layout is validated here: an invalid layout is a stage failure, not
// something a later stage discovers as wrong texels.
[[nodiscard]] AtlasResult buildAtlasForMesh(const arcmesh::Mesh& mesh, const AtlasRequest& request);

// The bake inputs. `firstView` is the first view that contributes colour; the views before it
// are held out (they fixed the geometry or the comparison and must not colour the atlas).
struct BakeRequest {
    std::uint32_t gutter = 4;
    std::size_t firstView = 0;
    // 0 keeps the bake default (3); the albedo-recovery candidate can ask for a
    // smaller blend to preserve fine texture under residual camera/shading terms.
    std::uint32_t maxViewsPerTexel = 0;
};

struct BakeResult {
    arcmesh::Texture texture;
    arcmesh::BakeStats stats;
    std::vector<arcmesh::BakeSourceView> sources; // valid while the View set is alive
    double seconds = 0.0;
};

[[nodiscard]] BakeResult bakeAtlas(const arcmesh::Mesh& mesh, const arcmesh::AtlasLayout& layout,
                                   const std::vector<View>& views, const BakeRequest& request);

struct EvaluationRequest {
    const arcmesh::HeldOutView* heldOut = nullptr;
    std::size_t heldOutCount = 0;
};

struct Evaluation {
    arcmesh::TextureMetrics metrics;
    std::vector<arcmesh::ViewVisibilityStats> perView;
    std::size_t visibilityStride = 1;
    double seconds = 0.0;
};

[[nodiscard]] Evaluation evaluateAtlas(const arcmesh::Mesh& mesh, const arcmesh::AtlasLayout& layout,
                                       const arcmesh::Texture& texture,
                                       const std::vector<arcmesh::BakeSourceView>& sources,
                                       const EvaluationRequest& request);

// Share of the atlas that no texel centre inside a UV triangle claims: packing waste, not a
// bake hole. Both commands report the same number for the same layout.
[[nodiscard]] inline double wastedAtlasFraction(const arcmesh::AtlasLayout& layout,
                                                const arcmesh::TextureMetrics& metrics)
{
    const double texels = static_cast<double>(layout.width) * layout.height;
    return texels > 0.0 ? 1.0 - static_cast<double>(metrics.triangleTexels) / texels : 0.0;
}

// Renders the textured mesh from one camera. A texel that is neither observed nor gutter
// padding paints magenta, so `holePixels` counts the holes a consumer would see.
struct RenderCheck {
    std::uint64_t viewId = 0;
    std::size_t coveredPixels = 0;
    std::size_t holePixels = 0;
};

[[nodiscard]] RenderCheck renderCheck(const arcmesh::Mesh& mesh, const arcmesh::AtlasLayout& layout,
                                      const arcmesh::Texture& texture, const arcmesh::Camera& camera,
                                      std::uint64_t viewId);

} // namespace arcmesh::app::surface
