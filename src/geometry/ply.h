#pragma once

#include "geometry/marching_cubes.h"

#include <cstddef>
#include <filesystem>

namespace arcmesh {

// Binary little-endian PLY: per-vertex float x/y/z, float nx/ny/nz and float
// confidence, then one triangle per face as a uint32 index list.
void writePly(const std::filesystem::path& path, const Mesh& mesh);

struct PlyReadResult {
    Mesh mesh;
    std::size_t boundaryEdges = 0;     // edges with a single incident triangle
    std::size_t nonManifoldEdges = 0;  // edges with more than two incident triangles
    std::size_t misorientedEdges = 0;  // closed edge whose two triangles wind the same way
};

// Reads back the format writePly produces (binary little-endian, float positions,
// optional normals and confidence, uint32 triangle faces). Structure is checked
// strictly: a missing element, an out-of-range or repeated face index, a
// non-triangle face or a non-finite value throws std::runtime_error. Winding is
// reported rather than thrown, because an open mesh is legal.
[[nodiscard]] PlyReadResult readPly(const std::filesystem::path& path);

} // namespace arcmesh
