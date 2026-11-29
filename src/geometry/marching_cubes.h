#pragma once

#include "geometry/fusion.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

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
    std::size_t degenerateTriangles = 0;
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
    bool asymptoticDecider = true;  // Nielson-Hamann face decider (false = naive pairing)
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

} // namespace arcmesh
