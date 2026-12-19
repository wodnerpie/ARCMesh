#pragma once

#include "geometry/fusion.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

// W61 low-memory extractor marker: this header (and the matching
// marching_cubes.cpp) is the isolated streaming variant. Builds that link
// it define W61_LOW_MEMORY_EXTRACTOR for probe telemetry.
#define W61_LOW_MEMORY_EXTRACTOR 1

namespace arcmesh {

// T021 streamed Marching Cubes over the sparse T020 block grid.
//
// Samples are the voxel centers (index + 0.5) * voxelSize of the T020
// convention; one cell spans the eight samples (i, i + 1) of its lower corner
// and is owned by the block that contains that lower corner, so every cell is
// visited exactly once no matter how the field was split into blocks.
//
// Canonical vertex identity is the crossing edge, not the cell. x, y and z are
// the global integer voxel coordinates (int64: indices past 2^31 are legal) of
// the edge's lower endpoint and axis is the edge direction, 0 = +x, 1 = +y,
// 2 = +z. The total order is lexicographic on (x, y, z, axis), which makes the
// vertex array and therefore the whole mesh independent of the block layout:
// two bricks that share an edge produce the same key and therefore one vertex.
struct EdgeKey {
    std::int64_t x = 0;
    std::int64_t y = 0;
    std::int64_t z = 0;
    std::uint8_t axis = 0;

    [[nodiscard]] bool operator<(const EdgeKey& other) const
    {
        if (x != other.x) {
            return x < other.x;
        }
        if (y != other.y) {
            return y < other.y;
        }
        if (z != other.z) {
            return z < other.z;
        }
        return axis < other.axis;
    }

    [[nodiscard]] bool operator==(const EdgeKey& other) const
    {
        return x == other.x && y == other.y && z == other.z && axis == other.axis;
    }
};

struct MeshVertex {
    Vec3 position;           // world units
    Vec3 normal;             // unit outward normal from the field gradient
    float confidence = 0.0f; // interpolated w / (1 + w) of the integrated weight, [0, 1)
};

struct MeshStats {
    std::size_t blocks = 0;
    std::size_t cellsVisited = 0;
    std::size_t cellsExtracted = 0;    // bracketing zero and fully supported
    std::size_t cellsUnsupported = 0;  // dropped: at least one corner has no evidence
    std::size_t ambiguousFaces = 0;    // alternating faces resolved by the decider
    std::size_t crossingLoops = 0;     // closed loop per extracted cell (fan source)
    std::size_t sharedFaceFallbacks = 0; // loops triangulated by fallback fan (flag on only)
    std::size_t diagonalInfeasibleLoops = 0; // loops with no legal triangulation at all (DP)
    std::size_t diagonalFanSplits = 0; // edges where two opposite supported cells were separated
    // W53 conflict-local candidate telemetry (zero unless conflictLocalTriangulation is on).
    std::size_t conflictLoops = 0;          // DP-infeasible loops entering joint resolution
    std::size_t conflictResolvedLoops = 0;  // conflict loops assigned a joint triangulation
    std::size_t conflictClusters = 0;       // joint-resolution clusters (see report)
    std::size_t conflictMaxClusterLoops = 0;
    std::size_t conflictSharedFaceDiagonals = 0; // SF diagonals chosen in conflict loops
    std::size_t conflictWindingLoops = 0;   // feasible loops retriangulated for winding/degenerate gain
    std::size_t conflictChangedLoops = 0;   // loops whose chosen triangles differ from the guarded baseline
    std::size_t conflictChangedTriangles = 0; // chosen triangles absent from the guarded baseline
    std::size_t conflictSearchNodes = 0;    // joint backtracking node visits
    std::size_t degenerateTriangles = 0;
    // W61 low-memory telemetry (zero unless conflictLocalTriangulation is on).
    std::size_t w61DeferredLoops = 0;       // loops retained compactly (imperfect feasible + conflict)
    std::size_t w61StreamedPerfectLoops = 0; // loops emitted immediately during the cell pass
    std::size_t w61DeferredVerts = 0;        // vertex ids retained in the deferred flat arena
    std::size_t w61PlaceholderTriangles = 0; // triangle slots reserved for deferred loops
    std::size_t w61NeighbourRecomputations = 0; // neighbour-loop reconstructions (refinement)
    std::size_t w61DomainCandidates = 0;     // compact candidates materialised for deferred loops
    double seconds = 0.0;
};

struct Mesh {
    std::vector<MeshVertex> vertices;
    std::vector<std::array<std::uint32_t, 3>> triangles;
    MeshStats stats;
};

// Support policy is fixed by the extraction contract, not configurable: only a
// voxel with integrated evidence (weight > 0) carries a distance sample, known
// free space may stand in as the maximum positive value, and a voxel with no
// evidence excludes every cell that touches it. Unknown is never treated as
// zero, so no surface is invented across unsupported regions.
struct MarchingCubesOptions {
    double iso = 0.0; // iso level in tsdf units; the TSDF convention puts the surface at 0
    std::uint32_t minFreeCount = 1; // free-space votes that make a corner known-empty
    bool freeSpaceAsOutside = true; // sample known free space as +1 instead of dropping the cell
    // Minimum accumulated integration weight for a voxel to carry a distance sample.
    // 0 (default) keeps the historical rule weight > 0; a positive value requires
    // real multi-view evidence, so low-confidence stray integrations do not extract.
    float minWeight = 0.0f;
    bool asymptoticDecider = true;  // Nielson-Hamann face decider (false = naive pairing)
    // Opt-in triangulation guard (default off = historical fan from loop[0]). When on,
    // each crossing loop is triangulated by a complete bounded interval DP that only
    // uses internal diagonals joining crossings on disjoint cube faces: such a chord
    // lies on a shared face and the neighbouring cell can emit the same chord,
    // producing a non-manifold edge. Loops with no legal triangulation fall back to
    // the fan from loop[0] (counted in stats); strictNoSharedFaceDiagonals turns that
    // fallback into a thrown error with per-loop telemetry instead.
    bool forbidSharedFaceDiagonals = false;
    bool strictNoSharedFaceDiagonals = false;
    // Opt-in support-boundary remedy. A grid edge can be used by two opposite extracted
    // cells while the two cells between them have no support: the two surface fans then
    // share one welded vertex (a point pinch). When this is on, each fan gets its own
    // vertex, offset along the edge by +/- (diagonalFanOffset * 0.5) voxel, so the fans
    // are separated by a bounded sub-voxel gap instead of touching. The level set is
    // preserved to within diagonalFanOffset voxels at those edges; all other vertices and
    // triangles are unchanged. Deterministic: the fan containing the smallest cell key
    // takes the lower offset. Default off preserves historical output exactly.
    bool splitDiagonalEdgeFans = false;
    double diagonalFanOffset = 0.02; // fraction of one voxel edge, (0, 0.25]
    // W53 conflict-local candidate semantics (default off = untouched
    // legacy/guarded behaviour), implemented by the W61 low-memory stream:
    // every loop is first triangulated as in guarded mode (shared-face
    // diagonals forbidden). Perfect feasible loops (non-degenerate,
    // sign-coherent, shared-face-free baseline) are emitted immediately in
    // cell order; only imperfect feasible and DP-infeasible loops are
    // retained, in a compact packed form with placeholder triangle slots,
    // and resolved afterwards. A DP-infeasible loop never falls back to the
    // fan: infeasible loops that could contend for a shared-face diagonal
    // are clustered and resolved jointly (deterministic backtracking
    // minimising degenerate, shared-face-diagonal, and winding-incoherence
    // costs; no shared-face diagonal may be used by two loops). Neighbour
    // refinement uses geometrically recomputed neighbour loops instead of an
    // owners map over every loop. If no joint assignment exists within
    // conflictSearchBudget node visits, extraction throws with per-loop
    // telemetry (fail closed) instead of emitting a fan.
    bool conflictLocalTriangulation = false;
    std::size_t conflictSearchBudget = 4000000; // joint-search node visits; 0 fails any cluster
};

// Asymptotic decider (Nielson and Hamann 1991) for one bilinear face: the value
// of the bilinear interpolant at the face saddle, for the four corner values
// taken in cyclic order. An alternating face (opposite corners share a sign) is
// resolved by comparing this value with the iso level: the sign of
// (saddle - iso) selects which pair of corners the surface cuts off, so the
// positive region joins across the face when the saddle value is on its side.
[[nodiscard]] double faceSaddleValue(double f0, double f1, double f2, double f3);

// Extracts the iso surface as a triangle mesh. Memory is O(vertices + cells that
// bracket the iso level); blocks are visited in key order and neighbour voxels
// are reached through the sparse index, so no global volume is allocated.
[[nodiscard]] Mesh extractSurface(const FusionResult& field,
                                  const MarchingCubesOptions& options = {});

// Opt-in sub-voxel surface refinement. Each extracted vertex is projected to the
// zero level set of the same frozen TSDF with a clamped Newton step along the
// field gradient; topology (vertices, triangles, winding) is unchanged. This
// targets the extraction-margin loss without re-fusing or changing the voxel size.
struct SurfaceRefinementOptions {
    int iterations = 2;
    double maxStepVoxels = 1.0; // per-iteration clamp in voxel edges
    bool freeSpaceAsOutside = true;
    std::uint32_t minFreeCount = 1;
};

struct SurfaceRefinementStats {
    std::size_t vertices = 0;
    std::size_t moved = 0;
    std::size_t skipped = 0;
    double meanStepVoxels = 0.0;
    double maxStepVoxels = 0.0;
    double seconds = 0.0;
};

[[nodiscard]] SurfaceRefinementStats refineSurfaceToField(
    const FusionResult& field, Mesh& mesh, const SurfaceRefinementOptions& options = {});

} // namespace arcmesh
