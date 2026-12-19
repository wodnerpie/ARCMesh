#pragma once

#include "geometry/marching_cubes.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace arcmesh {

// Export-time orientation cleanup. Marching cubes flips every triangle against its own
// vertex normals, so on noisy real data neighbouring faces can still be wound against each
// other (the audit counts them as misoriented edges), and a consumer that smooths normals
// over the face graph - Blender's importer does - then reports normal mismatches on those
// faces. The source mesh artifact is never rewritten; this returns an oriented copy with
// area-weighted vertex normals for the export path only.
struct OrientationResult {
    Mesh mesh; // oriented copy; vertex normals recomputed as area-weighted face normals
    // Per face of the INPUT mesh: 1 when the face was flipped in `mesh`. An atlas layout
    // built from the input keeps the input winding, so the exporter swaps the same slots.
    std::vector<std::uint8_t> flippedFaceMask;
    std::size_t flippedFaces = 0;
    std::size_t misorientedEdgesBefore = 0;
    std::size_t misorientedEdgesAfter = 0;
    std::size_t nonManifoldEdges = 0;
    std::size_t components = 0;
};

[[nodiscard]] OrientationResult orientMeshConsistent(const Mesh& mesh);

// Bounded, labelled fill of boundary loops for the "Make watertight" export policy.
// Observed vertices and faces are copied through unchanged; every added triangle is
// flagged in `inferred`. The fill is fail-closed: a mesh that cannot be filled into a
// valid embedded closed surface (non-manifold edges, a boundary vertex that is not a
// simple chain, a loop over the edge bound, more inferred faces/area than allowed, a
// degenerate cap triangle, a cap that intersects the observed surface or another cap,
// or a result that is not closed, manifold and consistently oriented) is refused:
// `ok` is false and `refusal` says why, so the caller fails the export instead of
// publishing a watertight-looking result.
struct FillOptions {
    std::size_t maxLoopEdges = 64;         // largest boundary loop filled at all
    double maxInferredAreaFraction = 0.25; // inferred area may not exceed this share of observed
    std::size_t maxInferredFaces = 100000; // hard cap on added triangles
    // Absolute geometric tolerance in mesh units. 0 derives 1e-6 * observed bounding-box
    // diagonal, i.e. one part per million: far below the reconstruction uncertainty and
    // above the float32 coordinate representation, so a surface that only touches itself
    // inside that band is not called self-intersecting. This is NOT a licence to accept a
    // measured crossing: every observed pair is reported with its penetration depth.
    double geometricTolerance = 0.0;
    // Broadphase work bound. A mesh whose candidate pair count exceeds this is refused
    // rather than audited partially (no silent skip).
    std::size_t maxCandidatePairs = 60000000;
    // Cap apex lift as a fraction of the loop diameter, used only when a flat cap would
    // coincide with observed geometry; the lift turns a zero-volume pouch into a shallow
    // closed tent whose cap faces are all inferred. Set false to pin flat-cap-only
    // behaviour (the historical refusal of a flat pouch).
    double flatCapLiftFraction = 0.05;
    bool allowLiftedCaps = true;
};

// Observed-surface embedding audit, exposed for diagnostics/evidence. Counts face pairs
// whose triangles cross or overlap beyond a shared vertex/edge, using a bounding-volume
// hierarchy so a real 100k-face mesh is audited instead of refused by an all-pairs bound.
struct ObservedAudit {
    bool complete = false;       // broadphase stayed inside maxCandidatePairs
    bool invalidIndices = false; // a face corner is outside the vertex array
    std::size_t candidatePairs = 0;
    std::size_t testedPairs = 0;
    std::size_t intersections = 0;
    std::size_t nonincidentContacts = 0; // pairs sharing no vertex that touch within tolerance
    std::size_t duplicateFacePairs = 0;  // two faces with the same three vertex indices
    double maxPenetration = 0.0; // largest vertex-to-other-plane distance among crossings
    double maxContactGap = 0.0;  // largest closest-approach among nonincident contacts
    double tolerance = 0.0;
    // First few violating face pairs, split by kind, for independent evidence checks.
    std::vector<std::array<std::uint32_t, 2>> crossingExamples;
    std::vector<std::array<std::uint32_t, 2>> contactExamples;
};

// `bruteForce` is the test oracle: it enumerates every bbox-overlapping triangle pair with
// the same predicate, so a BVH result can be checked against it exactly. The public product
// path leaves it false.
[[nodiscard]] ObservedAudit auditObservedEmbedding(const Mesh& mesh,
                                                   const FillOptions& options = {},
                                                   bool bruteForce = false);

struct FillResult {
    bool ok = false;
    std::string refusal;
    Mesh mesh;                          // observed faces first, then inferred faces
    std::vector<std::uint8_t> inferred; // per face of `mesh`: 1 = inferred fill
    std::size_t boundaryLoops = 0;
    std::size_t filledLoops = 0;
    std::size_t inferredFaces = 0;
    double inferredArea = 0.0;
    double observedArea = 0.0;
    std::size_t boundaryEdgesAfter = 0;
    std::size_t nonManifoldEdges = 0;
    // Post-fill validation results (fail-closed evidence): the audit of the filled
    // mesh and how many cap-intersection probes refused.
    std::size_t misorientedEdgesAfter = 0;
    std::size_t capIntersections = 0;
    std::size_t capContacts = 0; // nonincident cap/observed or cap/cap touches
    // Broadphase evidence: the absolute geometric tolerance used and how many candidate
    // face pairs the observed audit had to test (proves the audit was bounded, not skipped).
    double tolerance = 0.0;
    std::size_t candidatePairs = 0;
    // Loops closed with a lifted cap, and boundary vertices refused as pinches (two
    // surface fans meeting at one point, not resolvable without moving observed geometry).
    std::size_t liftedLoops = 0;
    // Boundary vertices with anything other than one in and one out boundary edge: they
    // are not simple manifold boundary points. Two-in/two-out are two-fan pinches; the
    // others are locally inconsistent orientation at the boundary. Both are refused.
    std::size_t ambiguousBoundaryVertices = 0;
    std::size_t pinchedBoundaryVertices = 0;
    std::size_t closedComponents = 0;
};

[[nodiscard]] FillResult fillBoundaryLoops(const Mesh& mesh, const FillOptions& options = {});

} // namespace arcmesh
