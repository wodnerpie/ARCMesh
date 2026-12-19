#pragma once

// W92 isolated export overlay (evaluation only; never linked into production).
//
// One overlay only: given the already-oriented export mesh and the already
// UV-remapped (slot-swapped) atlas layout exactly as surface_export.cpp
// hands them to the low-level writer, decide in packed (float32) precision
// which nondegenerate slots fail either the strict sum predicate or the
// majority predicate, and split only the offending corner slots of those
// slots. A split appends one mesh vertex (same position, normal = packed
// geometric unit normal) and one atlas vertex (same UV) to COPIES of the
// inputs and repoints only that slot corner. Positions, winding, topology,
// texture, the caller's mesh/atlas, and every non-offending corner are
// untouched. Faces with invalid packed data (non-finite position, zero or
// non-finite normal, out-of-range atlas/source indices, out-of-range UV)
// are never split and never counted as candidates: the unchanged original
// references stay in place so the low-level writer's own corruption
// refusals fire with their original messages.

#include "geometry/atlas.h"
#include "geometry/marching_cubes.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace arcmesh::w92 {

struct OverlaySplit {
    std::size_t slot = 0;
    std::size_t corner = 0;
    std::uint32_t sourceFace = 0; // chartTriangles[slot] if in range, else UINT32_MAX
    std::uint32_t originalAtlasVertex = 0;
    std::uint32_t newAtlasVertex = 0;
    std::uint32_t originalSourceVertex = 0;
    std::uint32_t newSourceVertex = 0;
    double originalDot = 0.0; // packed-precision dot vs packed geometric unit
    std::array<double, 3> geoUnit{0.0, 0.0, 0.0};
};

struct OverlayResult {
    Mesh mesh;           // copy of the input mesh plus appended split vertices
    AtlasLayout layout;  // copy of the input layout plus appended split vertices
    std::vector<OverlaySplit> splits;
    std::size_t slotsTotal = 0;
    std::size_t degenerateSlots = 0;   // packed |cross| == 0 (or not > 0)
    std::size_t invalidSlots = 0;      // skipped for invalid packed data, never split
    std::size_t failingSlots = 0;      // nondegenerate, valid, sum or majority fails
    std::size_t failingMajority = 0;
    std::size_t failingSum = 0;
    std::size_t failingBoth = 0;
    std::size_t failingMajorityOnly = 0;
    std::size_t failingSumOnly = 0;
    std::vector<std::string> invalidReasons; // one entry per invalid slot, capped by caller use
};

[[nodiscard]] OverlayResult prepareOverlayCandidate(const Mesh& orientedMesh,
                                                    const AtlasLayout& orientedLayout);

} // namespace arcmesh::w92
