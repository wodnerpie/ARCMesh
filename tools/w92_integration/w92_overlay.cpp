// W92 isolated export overlay (evaluation only). See w92_overlay.h.
//
// Packed precision mirrors the production writer/validator exactly:
// positions are cast to float32 first, the geometric cross is formed in
// double from those float32 positions, vertex normals are normalized in
// double and cast to float32 (glb.cpp writeGlb), and corner dots are
// double(gu) . double(float32 normal). A corner is offending iff its
// packed dot is <= 0 (strict > 0 agreement in both predicates).

#include "w92_overlay.h"

#include <cmath>
#include <limits>
#include <utility>

namespace arcmesh::w92 {
namespace {

struct PackedVertex {
    std::array<float, 3> position{};
    std::array<float, 3> normal{};
    bool valid = false;
    const char* invalidReason = "";
};

PackedVertex packVertex(const Mesh& mesh, const AtlasLayout& layout, std::uint32_t atlasIndex,
                        std::uint32_t& sourceVertexOut)
{
    PackedVertex packed;
    if (atlasIndex >= layout.vertices.size()) {
        packed.invalidReason = "triangle index out of range";
        return packed;
    }
    const AtlasVertex& atlasVertex = layout.vertices[atlasIndex];
    sourceVertexOut = atlasVertex.sourceVertex;
    if (!(atlasVertex.uv.u >= 0.0f) || !(atlasVertex.uv.u <= 1.0f) ||
        !(atlasVertex.uv.v >= 0.0f) || !(atlasVertex.uv.v <= 1.0f)) {
        packed.invalidReason = "uv out of range";
        return packed;
    }
    if (atlasVertex.sourceVertex >= mesh.vertices.size()) {
        packed.invalidReason = "source vertex out of range";
        return packed;
    }
    const MeshVertex& source = mesh.vertices[atlasVertex.sourceVertex];
    if (!isFinite(source.position) || !isFinite(source.normal)) {
        packed.invalidReason = "non-finite position or normal";
        return packed;
    }
    const double length = norm(source.normal);
    if (!(length > 0.0) || !std::isfinite(length)) {
        packed.invalidReason = "zero-length normal";
        return packed;
    }
    packed.position = {static_cast<float>(source.position.x), static_cast<float>(source.position.y),
                       static_cast<float>(source.position.z)};
    if (!std::isfinite(packed.position[0]) || !std::isfinite(packed.position[1]) ||
        !std::isfinite(packed.position[2])) {
        packed.invalidReason = "non-finite packed position";
        return packed;
    }
    packed.normal = {static_cast<float>(source.normal.x / length),
                     static_cast<float>(source.normal.y / length),
                     static_cast<float>(source.normal.z / length)};
    if (!std::isfinite(packed.normal[0]) || !std::isfinite(packed.normal[1]) ||
        !std::isfinite(packed.normal[2])) {
        packed.invalidReason = "non-finite packed normal";
        return packed;
    }
    packed.valid = true;
    return packed;
}

} // namespace

OverlayResult prepareOverlayCandidate(const Mesh& orientedMesh, const AtlasLayout& orientedLayout)
{
    OverlayResult result;
    result.mesh = orientedMesh;
    result.layout = orientedLayout;
    result.slotsTotal = orientedLayout.triangles.size();

    for (std::size_t slot = 0; slot < orientedLayout.triangles.size(); ++slot) {
        const auto& triangle = orientedLayout.triangles[slot];
        std::array<PackedVertex, 3> packed{};
        std::array<std::uint32_t, 3> sources{};
        bool valid = true;
        const char* reason = "";
        for (std::size_t corner = 0; corner < 3; ++corner) {
            packed[corner] = packVertex(orientedMesh, orientedLayout, triangle[corner],
                                        sources[corner]);
            if (!packed[corner].valid && valid) {
                valid = false;
                reason = packed[corner].invalidReason;
            }
        }
        if (!valid) {
            ++result.invalidSlots;
            if (result.invalidReasons.size() < 64) {
                result.invalidReasons.push_back("slot " + std::to_string(slot) + ": " + reason);
            }
            continue;
        }

        const std::array<double, 3> p0{packed[0].position[0], packed[0].position[1],
                                       packed[0].position[2]};
        const std::array<double, 3> p1{packed[1].position[0], packed[1].position[1],
                                       packed[1].position[2]};
        const std::array<double, 3> p2{packed[2].position[0], packed[2].position[1],
                                       packed[2].position[2]};
        const std::array<double, 3> e1{p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
        const std::array<double, 3> e2{p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
        const std::array<double, 3> g{e1[1] * e2[2] - e1[2] * e2[1],
                                      e1[2] * e2[0] - e1[0] * e2[2],
                                      e1[0] * e2[1] - e1[1] * e2[0]};
        const double area2 = std::sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
        if (!(area2 > 0.0)) {
            ++result.degenerateSlots;
            continue;
        }
        const std::array<double, 3> gu{g[0] / area2, g[1] / area2, g[2] / area2};

        std::array<double, 3> dots{};
        std::size_t agree = 0;
        double sum = 0.0;
        for (std::size_t corner = 0; corner < 3; ++corner) {
            dots[corner] = gu[0] * static_cast<double>(packed[corner].normal[0]) +
                           gu[1] * static_cast<double>(packed[corner].normal[1]) +
                           gu[2] * static_cast<double>(packed[corner].normal[2]);
            if (dots[corner] > 0.0) {
                ++agree;
            }
            sum += dots[corner];
        }
        const bool majorityFail = agree < 2;
        const bool sumFail = !(sum > 0.0);
        if (!majorityFail && !sumFail) {
            continue;
        }
        ++result.failingSlots;
        if (majorityFail) {
            ++result.failingMajority;
        }
        if (sumFail) {
            ++result.failingSum;
        }
        if (majorityFail && sumFail) {
            ++result.failingBoth;
        } else if (majorityFail) {
            ++result.failingMajorityOnly;
        } else {
            ++result.failingSumOnly;
        }

        std::uint32_t sourceFace = std::numeric_limits<std::uint32_t>::max();
        if (slot < orientedLayout.chartTriangles.size()) {
            sourceFace = orientedLayout.chartTriangles[slot];
        }
        for (std::size_t corner = 0; corner < 3; ++corner) {
            if (dots[corner] > 0.0) {
                continue;
            }
            const MeshVertex& original = orientedMesh.vertices[sources[corner]];
            MeshVertex splitVertex;
            splitVertex.position = original.position;
            splitVertex.normal = {gu[0], gu[1], gu[2]};
            splitVertex.confidence = original.confidence;
            const auto newSourceVertex = static_cast<std::uint32_t>(result.mesh.vertices.size());
            result.mesh.vertices.push_back(splitVertex);
            AtlasVertex splitAtlas;
            splitAtlas.sourceVertex = newSourceVertex;
            splitAtlas.uv = orientedLayout.vertices[triangle[corner]].uv;
            const auto newAtlasVertex = static_cast<std::uint32_t>(result.layout.vertices.size());
            result.layout.vertices.push_back(splitAtlas);
            result.layout.triangles[slot][corner] = newAtlasVertex;
            OverlaySplit split;
            split.slot = slot;
            split.corner = corner;
            split.sourceFace = sourceFace;
            split.originalAtlasVertex = triangle[corner];
            split.newAtlasVertex = newAtlasVertex;
            split.originalSourceVertex = sources[corner];
            split.newSourceVertex = newSourceVertex;
            split.originalDot = dots[corner];
            split.geoUnit = gu;
            result.splits.push_back(split);
        }
    }
    // Appended atlas vertices carry brand-new source vertices, so
    // vertices - distinct(sources) (the layout statistic) is unchanged.
    return result;
}

} // namespace arcmesh::w92
