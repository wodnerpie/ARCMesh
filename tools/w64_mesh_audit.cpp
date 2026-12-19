// W64 compact drop-in replacement for src/geometry/mesh_audit.cpp
// (evaluation only; same arcmesh::auditMesh signature and semantics).
//
// Baseline peak live set: a std::map node (~49 requested bytes/edge)
// held for the whole call, a uint32-rank disjoint-set (8V), a roots
// vector (4V) and a per-component std::map, all coexisting.
//
// Compact structure (phases run sequentially and each phase's storage
// is released before the next phase allocates, so the peak is the max
// of phase peaks, not their sum):
//  1. Edges: one flat uint64 array of undirected edge keys
//     ((uint64)min<<32|max), sorted and unique-compacted in place.
//     Forward/backward counts per distinct edge (8E) are then filled
//     by a second pass over the triangles with branchless binary
//     search over the sorted keys. Classification scans the counters
//     in key order, which is exactly the baseline std::map order, so
//     boundaryEdgeList order is preserved bit-for-bit. The boundary
//     list is reserved to its exact counted size before filling.
//  2. Connectivity/volume: disjoint sets with uint32 parent + uint8
//     rank (5V) and a uint8 seen array (V). Used-vertex count, joins
//     and the divergence-theorem volume sum run in triangle order
//     with the baseline's exact arithmetic, so signedVolume bits are
//     preserved. Rank/seen are released before allocating face roots.
//  3. Components: one uint32 root per non-repeated triangle (4F) with
//     the parent array still live; after the sets are released the
//     roots are sorted and run lengths give components, the largest
//     component face count and the <=8-face component count. (The
//     distinct roots over triangles equal the distinct roots over
//     used vertices: every used vertex lies on a non-repeated
//     triangle whose root it shares.)
//
// Peak live bytes are therefore max(24F_nonrep + 8E [+ boundary list],
// 6V, 4V + 4F_nonrep) versus the baseline's ~49E + 12V coexisting set.
// Early return for empty vertices, repeated-index handling (counted,
// excluded from edges/connectivity/volume, but included in the
// largestComponentFaceFraction denominator), Euler characteristic
// over used vertices, and all field definitions match the baseline.
// Out-of-range triangle indices remain unchecked exactly as in the
// baseline (vector operator[]; undefined there and here).
#include "geometry/mesh_audit.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <utility>
#include <vector>

namespace arcmesh {
namespace {

bool isRepeatedIndexTriangle(const std::array<std::uint32_t, 3>& t)
{
    return t[0] == t[1] || t[1] == t[2] || t[0] == t[2];
}

std::uint64_t edgeKey(std::uint32_t a, std::uint32_t b)
{
    const std::uint32_t lo = a < b ? a : b;
    const std::uint32_t hi = a < b ? b : a;
    return (static_cast<std::uint64_t>(lo) << 32) | static_cast<std::uint64_t>(hi);
}

// Index of key in the sorted unique array (key is always present).
std::size_t findEdgeIndex(const std::uint64_t* keys, std::size_t count, std::uint64_t key)
{
    const std::uint64_t* base = keys;
    std::size_t len = count;
    while (len > 0) {
        const std::size_t half = len >> 1;
        const std::uint64_t* mid = base + half;
        const bool less = *mid < key;
        base = less ? mid + 1 : base;
        len = less ? len - half - 1 : half;
    }
    return static_cast<std::size_t>(base - keys);
}

class DisjointSets {
public:
    explicit DisjointSets(std::size_t count) : parent_(count), rank_(count, 0)
    {
        for (std::size_t index = 0; index < count; ++index) {
            parent_[index] = static_cast<std::uint32_t>(index);
        }
    }

    [[nodiscard]] std::uint32_t find(std::uint32_t value)
    {
        std::uint32_t root = value;
        while (parent_[root] != root) {
            root = parent_[root];
        }
        while (parent_[value] != value) {
            const std::uint32_t next = parent_[value];
            parent_[value] = root;
            value = next;
        }
        return root;
    }

    void join(std::uint32_t a, std::uint32_t b)
    {
        a = find(a);
        b = find(b);
        if (a == b) {
            return;
        }
        if (rank_[a] < rank_[b]) {
            std::swap(a, b);
        }
        parent_[b] = a;
        if (rank_[a] == rank_[b]) {
            ++rank_[a];
        }
    }

    void releaseRank()
    {
        std::vector<std::uint8_t> empty;
        rank_.swap(empty);
    }

private:
    std::vector<std::uint32_t> parent_;
    std::vector<std::uint8_t> rank_;
};

struct EdgeCounts {
    std::uint32_t forward = 0;
    std::uint32_t backward = 0;
};

template <class T>
void releaseVector(std::vector<T>& v)
{
    std::vector<T> empty;
    v.swap(empty);
}

} // namespace

MeshAudit auditMesh(const Mesh& mesh)
{
    MeshAudit audit;
    audit.vertices = mesh.vertices.size();
    audit.triangles = mesh.triangles.size();
    if (mesh.vertices.empty()) {
        return audit;
    }

    const std::size_t vertexCount = mesh.vertices.size();
    const std::size_t triangleCount = mesh.triangles.size();

    std::size_t repeated = 0;
    for (const auto& triangle : mesh.triangles) {
        if (isRepeatedIndexTriangle(triangle)) {
            ++repeated;
        }
    }
    audit.repeatedIndexTriangles = repeated;
    const std::size_t nonRepeated = triangleCount - repeated;

    // ---- Phase 1: edges -------------------------------------------------------
    std::size_t edgeCount = 0;
    if (nonRepeated > 0) {
        std::vector<std::uint64_t> keys(3 * nonRepeated);
        std::size_t w = 0;
        for (const auto& triangle : mesh.triangles) {
            if (isRepeatedIndexTriangle(triangle)) {
                continue;
            }
            for (int k = 0; k < 3; ++k) {
                const std::uint32_t a = triangle[static_cast<std::size_t>(k)];
                const std::uint32_t b = triangle[static_cast<std::size_t>((k + 1) % 3)];
                keys[w++] = edgeKey(a, b);
            }
        }
        std::sort(keys.begin(), keys.end());
        std::size_t e = 0;
        for (std::size_t i = 0; i < keys.size(); ++i) {
            if (i == 0 || keys[i] != keys[e - 1]) {
                keys[e++] = keys[i];
            }
        }
        edgeCount = e;

        std::vector<EdgeCounts> counts(edgeCount);
        const std::uint64_t* keyData = keys.data();
        for (const auto& triangle : mesh.triangles) {
            if (isRepeatedIndexTriangle(triangle)) {
                continue;
            }
            for (int k = 0; k < 3; ++k) {
                const std::uint32_t a = triangle[static_cast<std::size_t>(k)];
                const std::uint32_t b = triangle[static_cast<std::size_t>((k + 1) % 3)];
                EdgeCounts& c = counts[findEdgeIndex(keyData, edgeCount, edgeKey(a, b))];
                if (a < b) {
                    ++c.forward;
                } else {
                    ++c.backward;
                }
            }
        }

        std::size_t boundary = 0;
        for (const EdgeCounts& c : counts) {
            const std::uint64_t total =
                static_cast<std::uint64_t>(c.forward) + static_cast<std::uint64_t>(c.backward);
            if (total == 1) {
                ++boundary;
            } else if (total == 2) {
                if (c.forward == 2 || c.backward == 2) {
                    ++audit.misorientedEdges;
                }
            } else {
                ++audit.nonManifoldEdges;
            }
        }
        audit.boundaryEdges = boundary;
        audit.boundaryEdgeList.reserve(boundary);
        for (std::size_t i = 0; i < edgeCount; ++i) {
            const std::uint64_t total = static_cast<std::uint64_t>(counts[i].forward) +
                                        static_cast<std::uint64_t>(counts[i].backward);
            if (total == 1) {
                const std::uint64_t key = keyData[i];
                audit.boundaryEdgeList.push_back(
                    {static_cast<std::uint32_t>(key >> 32), static_cast<std::uint32_t>(key)});
            }
        }
    }

    // ---- Phase 2: connectivity, used count, signed volume ---------------------
    std::size_t used = 0;
    double sixTimesVolume = 0.0;
    std::vector<std::uint32_t> faceRoots;
    {
        DisjointSets sets(vertexCount);
        std::vector<std::uint8_t> seen(vertexCount);
        for (const auto& triangle : mesh.triangles) {
            if (isRepeatedIndexTriangle(triangle)) {
                continue;
            }
            for (const auto index : triangle) {
                if (seen[index] == 0) {
                    seen[index] = 1;
                    ++used;
                }
            }
            for (int k = 0; k < 3; ++k) {
                sets.join(triangle[static_cast<std::size_t>(k)],
                          triangle[static_cast<std::size_t>((k + 1) % 3)]);
            }
            const Vec3& pa = mesh.vertices[triangle[0]].position;
            const Vec3& pb = mesh.vertices[triangle[1]].position;
            const Vec3& pc = mesh.vertices[triangle[2]].position;
            sixTimesVolume += dot(pa, cross(pb, pc));
        }
        sets.releaseRank();
        releaseVector(seen);
        faceRoots.resize(nonRepeated);
        std::size_t faceIndex = 0;
        for (const auto& triangle : mesh.triangles) {
            if (isRepeatedIndexTriangle(triangle)) {
                continue;
            }
            faceRoots[faceIndex++] = sets.find(triangle[0]);
        }
    }

    // ---- Phase 3: component face counts from sorted roots ---------------------
    {
        std::sort(faceRoots.begin(), faceRoots.end());
        std::size_t run = 0;
        for (std::size_t i = 0; i < faceRoots.size(); ++i) {
            if (i > 0 && faceRoots[i] != faceRoots[i - 1]) {
                audit.largestComponentFaces = std::max(audit.largestComponentFaces, run);
                if (run <= 8) {
                    ++audit.componentsLe8Faces;
                }
                ++audit.components;
                run = 0;
            }
            ++run;
        }
        if (run > 0) {
            audit.largestComponentFaces = std::max(audit.largestComponentFaces, run);
            if (run <= 8) {
                ++audit.componentsLe8Faces;
            }
            ++audit.components;
        }
    }

    audit.edges = edgeCount;
    audit.largestComponentFaceFraction =
        mesh.triangles.empty()
            ? 0.0
            : static_cast<double>(audit.largestComponentFaces) /
                  static_cast<double>(mesh.triangles.size());
    audit.eulerCharacteristic =
        static_cast<long long>(used) - static_cast<long long>(edgeCount) +
        static_cast<long long>(triangleCount - audit.repeatedIndexTriangles);
    audit.signedVolume = sixTimesVolume / 6.0;
    return audit;
}

} // namespace arcmesh
