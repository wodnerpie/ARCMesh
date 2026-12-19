#include "geometry/mesh_audit.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <utility>
#include <vector>

namespace arcmesh {
namespace {

// Union-find over vertex indices for connected components.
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
        while (parent_[value] != value) {
            parent_[value] = parent_[parent_[value]];
            value = parent_[value];
        }
        return value;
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

private:
    std::vector<std::uint32_t> parent_;
    std::vector<std::uint32_t> rank_;
};

struct EdgeIncidence {
    std::uint32_t forward = 0;  // triangles using the (min, max) direction
    std::uint32_t backward = 0; // triangles using the (max, min) direction
};

} // namespace

MeshAudit auditMesh(const Mesh& mesh)
{
    MeshAudit audit;
    audit.vertices = mesh.vertices.size();
    audit.triangles = mesh.triangles.size();
    if (mesh.vertices.empty()) {
        return audit;
    }

    std::map<std::pair<std::uint32_t, std::uint32_t>, EdgeIncidence> edges;
    DisjointSets sets(mesh.vertices.size());
    double sixTimesVolume = 0.0;
    for (const auto& triangle : mesh.triangles) {
        if (triangle[0] == triangle[1] || triangle[1] == triangle[2] ||
            triangle[0] == triangle[2]) {
            ++audit.repeatedIndexTriangles;
            continue;
        }
        for (int k = 0; k < 3; ++k) {
            const std::uint32_t a = triangle[static_cast<std::size_t>(k)];
            const std::uint32_t b = triangle[static_cast<std::size_t>((k + 1) % 3)];
            const auto key = a < b ? std::make_pair(a, b) : std::make_pair(b, a);
            auto& incidence = edges[key];
            if (a < b) {
                ++incidence.forward;
            } else {
                ++incidence.backward;
            }
            sets.join(a, b);
        }
        const Vec3& pa = mesh.vertices[triangle[0]].position;
        const Vec3& pb = mesh.vertices[triangle[1]].position;
        const Vec3& pc = mesh.vertices[triangle[2]].position;
        sixTimesVolume += dot(pa, cross(pb, pc));
    }

    audit.edges = edges.size();
    for (const auto& entry : edges) {
        const auto total = entry.second.forward + entry.second.backward;
        if (total == 1) {
            ++audit.boundaryEdges;
            audit.boundaryEdgeList.push_back({entry.first.first, entry.first.second});
        } else if (total == 2) {
            if (entry.second.forward == 2 || entry.second.backward == 2) {
                ++audit.misorientedEdges;
            }
        } else {
            ++audit.nonManifoldEdges;
        }
    }

    std::size_t used = 0;
    std::vector<bool> seen(mesh.vertices.size(), false);
    for (const auto& triangle : mesh.triangles) {
        if (triangle[0] == triangle[1] || triangle[1] == triangle[2] ||
            triangle[0] == triangle[2]) {
            continue;
        }
        for (const auto index : triangle) {
            if (!seen[index]) {
                seen[index] = true;
                ++used;
            }
        }
    }
    std::vector<std::uint32_t> roots;
    for (std::size_t index = 0; index < mesh.vertices.size(); ++index) {
        if (seen[index]) {
            roots.push_back(sets.find(static_cast<std::uint32_t>(index)));
        }
    }
    std::sort(roots.begin(), roots.end());
    roots.erase(std::unique(roots.begin(), roots.end()), roots.end());
    audit.components = roots.size();
    std::map<std::uint32_t, std::size_t> componentFaces;
    for (const auto& triangle : mesh.triangles) {
        if (triangle[0] == triangle[1] || triangle[1] == triangle[2] ||
            triangle[0] == triangle[2]) {
            continue;
        }
        ++componentFaces[sets.find(triangle[0])];
    }
    for (const auto& entry : componentFaces) {
        audit.largestComponentFaces = std::max(audit.largestComponentFaces, entry.second);
        if (entry.second <= 8) {
            ++audit.componentsLe8Faces;
        }
    }
    audit.largestComponentFaceFraction =
        mesh.triangles.empty()
            ? 0.0
            : static_cast<double>(audit.largestComponentFaces) /
                  static_cast<double>(mesh.triangles.size());
    audit.eulerCharacteristic =
        static_cast<long long>(used) - static_cast<long long>(edges.size()) +
        static_cast<long long>(mesh.triangles.size() - audit.repeatedIndexTriangles);
    audit.signedVolume = sixTimesVolume / 6.0;
    return audit;
}

} // namespace arcmesh
