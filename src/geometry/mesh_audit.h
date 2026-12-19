#pragma once

#include "geometry/marching_cubes.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace arcmesh {

// Topology audit of an extracted mesh: edge/face incidence, boundary and
// non-manifold edges, Euler characteristic, connected components over shared
// vertices and the closed-mesh signed volume from the divergence theorem.
struct MeshAudit {
    std::size_t vertices = 0;
    std::size_t triangles = 0;
    std::size_t edges = 0;
    std::size_t boundaryEdges = 0;
    std::size_t nonManifoldEdges = 0;
    std::size_t misorientedEdges = 0;   // two incident triangles wound the same way
    std::size_t repeatedIndexTriangles = 0;
    long long eulerCharacteristic = 0;  // V - E + F over vertices a triangle uses
    std::size_t components = 0;         // connected through triangle edges
    std::size_t largestComponentFaces = 0;
    double largestComponentFaceFraction = 0.0;
    std::size_t componentsLe8Faces = 0; // disconnected fragments this small are audited, not pruned
    double signedVolume = 0.0;          // positive when the winding is outward
    std::vector<std::array<std::uint32_t, 2>> boundaryEdgeList;
};

[[nodiscard]] MeshAudit auditMesh(const Mesh& mesh);

} // namespace arcmesh
