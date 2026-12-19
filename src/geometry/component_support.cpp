#include "geometry/component_support.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace arcmesh {
namespace {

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

[[nodiscard]] double triangleArea(const Mesh& mesh, const std::array<std::uint32_t, 3>& triangle)
{
    const Vec3& a = mesh.vertices[triangle[0]].position;
    const Vec3& b = mesh.vertices[triangle[1]].position;
    const Vec3& c = mesh.vertices[triangle[2]].position;
    return 0.5 * norm(cross(b - a, c - a));
}

// Area-weighted median of a per-face value.  Faces with zero area contribute
// nothing, and the smallest value on a tie wins, so the result is deterministic.
[[nodiscard]] double areaWeightedMedian(std::vector<std::pair<double, double>>& values)
{
    if (values.empty()) {
        return 0.0;
    }
    std::sort(values.begin(), values.end(),
              [](const auto& left, const auto& right) {
                  if (left.first != right.first) {
                      return left.first < right.first;
                  }
                  return left.second < right.second;
              });
    double total = 0.0;
    for (const auto& entry : values) {
        total += entry.second;
    }
    if (!(total > 0.0)) {
        return values.front().first;
    }
    double accumulated = 0.0;
    for (const auto& entry : values) {
        accumulated += entry.second;
        if (accumulated >= 0.5 * total) {
            return entry.first;
        }
    }
    return values.back().first;
}

[[nodiscard]] float voxelWeightAt(const FusionResult& field, const Vec3& position)
{
    std::int64_t vx = 0;
    std::int64_t vy = 0;
    std::int64_t vz = 0;
    worldToVoxel(position.x, field.voxelSize, vx);
    worldToVoxel(position.y, field.voxelSize, vy);
    worldToVoxel(position.z, field.voxelSize, vz);
    const std::optional<FusionVoxel> voxel = voxelAtCoord(field, vx, vy, vz);
    return voxel.has_value() ? voxel->weight : 0.0f;
}

// Independent depth support: how many calibrated depth maps see a measured
// surface within the field truncation of this vertex along their own camera-z.
[[nodiscard]] std::uint32_t depthSupportAt(const FusionResult& field,
                                           const std::vector<FusionView>& views,
                                           const Vec3& position)
{
    std::uint32_t count = 0;
    for (const FusionView& view : views) {
        if (view.depthMap == nullptr || view.camera.width == 0 || view.camera.height == 0) {
            continue;
        }
        const ProjectedPoint projected = project(view.camera, position);
        if (!projected.valid || !inImage(view.camera, projected.u, projected.v)) {
            continue;
        }
        const auto x = static_cast<std::uint32_t>(std::llround(projected.u));
        const auto y = static_cast<std::uint32_t>(std::llround(projected.v));
        const SweepPixel& pixel = view.depthMap[static_cast<std::size_t>(y) * view.camera.width + x];
        if (pixel.valid && std::fabs(pixel.depth - projected.depth) <= field.truncation) {
            ++count;
        }
    }
    return count;
}

} // namespace

void pruneUnsupportedComponents(const FusionResult& field, Mesh& mesh,
                                const std::vector<FusionView>& depthViews,
                                const ComponentSupportOptions& options,
                                ComponentSupportStats* stats)
{
    ComponentSupportStats localStats;
    ComponentSupportStats& out = stats != nullptr ? *stats : localStats;
    out = {};
    if (mesh.vertices.empty() || mesh.triangles.empty()) {
        return;
    }
    if (!(options.minDepthViews > 0)) {
        throw std::invalid_argument("ComponentSupportOptions::minDepthViews must be positive.");
    }
    if (!std::isfinite(options.minWeight) || options.minWeight < 0.0f) {
        throw std::invalid_argument("ComponentSupportOptions::minWeight must be finite and non-negative.");
    }

    DisjointSets sets(mesh.vertices.size());
    for (const auto& triangle : mesh.triangles) {
        sets.join(triangle[0], triangle[1]);
        sets.join(triangle[1], triangle[2]);
    }

    // Per-vertex support is measured once.  A vertex that a component shares
    // with another cannot happen: shared vertices are exactly what joins them.
    std::vector<float> vertexWeight(mesh.vertices.size(), 0.0f);
    std::vector<std::uint32_t> vertexDepth(mesh.vertices.size(), 0);
    std::vector<bool> vertexSeen(mesh.vertices.size(), false);
    for (const auto& triangle : mesh.triangles) {
        for (const std::uint32_t index : triangle) {
            if (vertexSeen[index]) {
                continue;
            }
            vertexSeen[index] = true;
            vertexWeight[index] = voxelWeightAt(field, mesh.vertices[index].position);
            vertexDepth[index] = depthSupportAt(field, depthViews, mesh.vertices[index].position);
        }
    }

    struct FaceInfo {
        std::uint32_t root = 0;
        double area = 0.0;
        float minWeight = 0.0f;
        std::uint32_t minDepth = 0;
    };
    std::vector<FaceInfo> faces(mesh.triangles.size());
    std::map<std::uint32_t, std::size_t> componentIndex;
    std::vector<ComponentSupportRecord> components;
    std::vector<std::vector<std::pair<double, double>>> weights;
    std::vector<std::vector<std::pair<double, double>>> depths;
    std::vector<std::size_t> usedVertices;
    for (std::size_t faceIndex = 0; faceIndex < mesh.triangles.size(); ++faceIndex) {
        const auto& triangle = mesh.triangles[faceIndex];
        FaceInfo info;
        info.root = sets.find(triangle[0]);
        info.area = triangleArea(mesh, triangle);
        info.minWeight = std::min({vertexWeight[triangle[0]], vertexWeight[triangle[1]],
                                   vertexWeight[triangle[2]]});
        info.minDepth = std::min({vertexDepth[triangle[0]], vertexDepth[triangle[1]],
                                  vertexDepth[triangle[2]]});
        faces[faceIndex] = info;
        auto found = componentIndex.find(info.root);
        if (found == componentIndex.end()) {
            const std::size_t index = components.size();
            componentIndex.emplace(info.root, index);
            components.push_back({});
            weights.emplace_back();
            depths.emplace_back();
            components[index].largest = false;
            found = componentIndex.find(info.root);
        }
        const std::size_t index = found->second;
        ComponentSupportRecord& component = components[index];
        ++component.faces;
        component.area += info.area;
        weights[index].push_back({static_cast<double>(info.minWeight), info.area});
        depths[index].push_back({static_cast<double>(info.minDepth), info.area});
    }
    for (const auto& triangle : mesh.triangles) {
        for (const std::uint32_t index : triangle) {
            if (vertexSeen[index]) {
                vertexSeen[index] = false;
                usedVertices.push_back(index);
            }
        }
    }
    std::sort(usedVertices.begin(), usedVertices.end());
    usedVertices.erase(std::unique(usedVertices.begin(), usedVertices.end()), usedVertices.end());
    // Vertex counts per component: count the owned vertices from the face lists.
    for (std::size_t faceIndex = 0; faceIndex < mesh.triangles.size(); ++faceIndex) {
        const std::size_t index = componentIndex.at(faces[faceIndex].root);
        for (const std::uint32_t vertex : mesh.triangles[faceIndex]) {
            if (!vertexSeen[vertex]) {
                vertexSeen[vertex] = true;
                ++components[index].vertices;
            }
        }
    }

    if (components.size() > 1) {
        std::size_t largest = 0;
        for (std::size_t index = 1; index < components.size(); ++index) {
            if (components[index].area > components[largest].area) {
                largest = index;
            }
        }
        components[largest].largest = true;
    } else if (components.size() == 1) {
        components.front().largest = true;
    }

    out.components.reserve(components.size());
    for (std::size_t index = 0; index < components.size(); ++index) {
        ComponentSupportRecord component = components[index];
        component.medianWeight = areaWeightedMedian(weights[index]);
        component.medianDepthViews = static_cast<std::uint32_t>(
            std::llround(areaWeightedMedian(depths[index])));
        component.depthSupported = component.medianDepthViews >= options.minDepthViews;
        component.weightSupported =
            component.medianWeight >= static_cast<double>(options.minWeight);
        component.retained = component.largest || component.depthSupported ||
                             component.weightSupported;
        if (component.retained && !component.largest) {
            if (component.depthSupported) {
                ++out.retainedByDepth;
            }
            if (component.weightSupported) {
                ++out.retainedByWeight;
            }
        }
        out.components.push_back(component);
    }
    out.componentsBefore = out.components.size();

    std::vector<bool> keepComponent(out.components.size(), false);
    for (std::size_t index = 0; index < out.components.size(); ++index) {
        keepComponent[index] = out.components[index].retained;
        if (keepComponent[index]) {
            ++out.componentsAfter;
        } else {
            ++out.removedComponents;
            out.removedFaces += out.components[index].faces;
            out.removedVertices += out.components[index].vertices;
            out.removedArea += out.components[index].area;
        }
        if (out.components[index].largest) {
            out.largestComponentFaces = out.components[index].faces;
            out.largestComponentArea = out.components[index].area;
        }
    }
    out.largestComponentFaceFraction =
        mesh.triangles.empty()
            ? 0.0
            : static_cast<double>(out.largestComponentFaces) /
                  static_cast<double>(mesh.triangles.size());

    if (out.removedFaces == 0) {
        return;
    }

    std::vector<std::uint32_t> remap(
        mesh.vertices.size(), std::numeric_limits<std::uint32_t>::max());
    std::vector<MeshVertex> vertices;
    vertices.reserve(mesh.vertices.size() - out.removedVertices);
    for (const std::uint32_t index : usedVertices) {
        remap[index] = static_cast<std::uint32_t>(vertices.size());
        vertices.push_back(mesh.vertices[index]);
    }
    std::vector<std::array<std::uint32_t, 3>> triangles;
    triangles.reserve(mesh.triangles.size() - out.removedFaces);
    for (std::size_t faceIndex = 0; faceIndex < mesh.triangles.size(); ++faceIndex) {
        if (!keepComponent[componentIndex.at(faces[faceIndex].root)]) {
            continue;
        }
        std::array<std::uint32_t, 3> triangle = mesh.triangles[faceIndex];
        for (std::uint32_t& index : triangle) {
            index = remap[index];
        }
        triangles.push_back(triangle);
    }
    mesh.vertices = std::move(vertices);
    mesh.triangles = std::move(triangles);
}

void pruneDebrisComponents(Mesh& mesh, const DebrisCleanupOptions& options,
                           DebrisCleanupStats* stats)
{
    DebrisCleanupStats localStats;
    DebrisCleanupStats& out = stats != nullptr ? *stats : localStats;
    out = {};
    if (!(options.maxAreaFractionOfLargest > 0.0) ||
        !(options.maxAreaFractionOfLargest <= 1.0) ||
        !std::isfinite(options.maxAreaFractionOfLargest)) {
        throw std::invalid_argument(
            "DebrisCleanupOptions::maxAreaFractionOfLargest must be in (0, 1].");
    }
    if (mesh.vertices.empty() || mesh.triangles.empty()) {
        return;
    }

    DisjointSets sets(mesh.vertices.size());
    for (const auto& triangle : mesh.triangles) {
        sets.join(triangle[0], triangle[1]);
        sets.join(triangle[1], triangle[2]);
    }

    struct Component {
        std::uint32_t root = 0;
        std::size_t faces = 0;
        std::size_t vertices = 0;
        double area = 0.0;
        bool largest = false;
        bool removed = false;
    };
    std::map<std::uint32_t, std::size_t> componentIndex;
    std::vector<Component> components;
    std::vector<std::uint32_t> faceComponent(mesh.triangles.size(), 0);
    std::vector<bool> vertexSeen(mesh.vertices.size(), false);
    for (std::size_t faceIndex = 0; faceIndex < mesh.triangles.size(); ++faceIndex) {
        const auto& triangle = mesh.triangles[faceIndex];
        const std::uint32_t root = sets.find(triangle[0]);
        auto found = componentIndex.find(root);
        if (found == componentIndex.end()) {
            const std::size_t index = components.size();
            componentIndex.emplace(root, index);
            components.push_back({root});
            found = componentIndex.find(root);
        }
        const std::size_t index = found->second;
        Component& component = components[index];
        ++component.faces;
        component.area += triangleArea(mesh, triangle);
        faceComponent[faceIndex] = static_cast<std::uint32_t>(index);
        for (const std::uint32_t vertex : triangle) {
            if (!vertexSeen[vertex]) {
                vertexSeen[vertex] = true;
                ++component.vertices;
            }
        }
    }

    out.totalArea = 0.0;
    for (const Component& component : components) {
        out.totalArea += component.area;
    }
    if (components.size() > 1) {
        std::size_t largest = 0;
        for (std::size_t index = 1; index < components.size(); ++index) {
            if (components[index].area > components[largest].area) {
                largest = index;
            }
        }
        components[largest].largest = true;
        out.largestArea = components[largest].area;
    } else if (components.size() == 1) {
        components.front().largest = true;
        out.largestArea = components.front().area;
    }
    const double areaLimit = options.maxAreaFractionOfLargest * out.largestArea;
    for (Component& component : components) {
        if (!component.largest &&
            (options.keepLargestOnly ||
             (component.faces < options.maxFaces && component.area < areaLimit))) {
            component.removed = true;
            ++out.removedComponents;
            out.removedFaces += component.faces;
            out.removedVertices += component.vertices;
            out.removedArea += component.area;
        }
    }
    out.componentsBefore = components.size();
    out.componentsAfter = components.size() - out.removedComponents;
    out.components.reserve(components.size());
    for (const Component& component : components) {
        out.components.push_back(
            {component.faces, component.vertices, component.area, component.largest,
             component.removed});
    }

    if (out.removedFaces == 0) {
        return;
    }

    std::vector<bool> keepVertex(mesh.vertices.size(), false);
    for (std::size_t faceIndex = 0; faceIndex < mesh.triangles.size(); ++faceIndex) {
        if (components[faceComponent[faceIndex]].removed) {
            continue;
        }
        for (const std::uint32_t vertex : mesh.triangles[faceIndex]) {
            keepVertex[vertex] = true;
        }
    }
    std::vector<std::uint32_t> remap(
        mesh.vertices.size(), std::numeric_limits<std::uint32_t>::max());
    std::vector<MeshVertex> vertices;
    vertices.reserve(mesh.vertices.size() - out.removedVertices);
    for (std::size_t index = 0; index < mesh.vertices.size(); ++index) {
        if (!keepVertex[index]) {
            continue;
        }
        remap[index] = static_cast<std::uint32_t>(vertices.size());
        vertices.push_back(mesh.vertices[index]);
    }
    std::vector<std::array<std::uint32_t, 3>> triangles;
    triangles.reserve(mesh.triangles.size() - out.removedFaces);
    for (std::size_t faceIndex = 0; faceIndex < mesh.triangles.size(); ++faceIndex) {
        if (components[faceComponent[faceIndex]].removed) {
            continue;
        }
        std::array<std::uint32_t, 3> triangle = mesh.triangles[faceIndex];
        for (std::uint32_t& index : triangle) {
            index = remap[index];
        }
        triangles.push_back(triangle);
    }
    mesh.vertices = std::move(vertices);
    mesh.triangles = std::move(triangles);
}

} // namespace arcmesh
