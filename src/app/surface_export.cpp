#include "surface_export.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace arcmesh::app::surface {
namespace {

struct NormalSplit {
    std::size_t slot = 0;
    std::size_t corner = 0;
    std::uint32_t sourceVertex = 0;
    arcmesh::Uv uv{};
    std::array<double, 3> geometric{};
};

bool packCorner(const arcmesh::Mesh& mesh, const arcmesh::AtlasLayout& layout,
                std::uint32_t atlasIndex, std::array<float, 3>& position,
                std::array<float, 3>& normal, std::uint32_t& sourceVertex)
{
    if (atlasIndex >= layout.vertices.size()) {
        return false;
    }
    const arcmesh::AtlasVertex& atlasVertex = layout.vertices[atlasIndex];
    sourceVertex = atlasVertex.sourceVertex;
    if (!(atlasVertex.uv.u >= 0.0f) || !(atlasVertex.uv.u <= 1.0f) ||
        !(atlasVertex.uv.v >= 0.0f) || !(atlasVertex.uv.v <= 1.0f) ||
        sourceVertex >= mesh.vertices.size()) {
        return false;
    }
    const arcmesh::MeshVertex& source = mesh.vertices[sourceVertex];
    if (!arcmesh::isFinite(source.position) || !arcmesh::isFinite(source.normal)) {
        return false;
    }
    const double length = arcmesh::norm(source.normal);
    if (!(length > 0.0) || !std::isfinite(length)) {
        return false;
    }
    position = {static_cast<float>(source.position.x), static_cast<float>(source.position.y),
                static_cast<float>(source.position.z)};
    normal = {static_cast<float>(source.normal.x / length),
              static_cast<float>(source.normal.y / length),
              static_cast<float>(source.normal.z / length)};
    return std::isfinite(position[0]) && std::isfinite(position[1]) &&
           std::isfinite(position[2]) && std::isfinite(normal[0]) && std::isfinite(normal[1]) &&
           std::isfinite(normal[2]);
}

// W92/W93 packed-precision predicates, applied only at this application seam:
// positions are float32-rounded first, the face geometric unit is formed in
// double from those positions, and dots use double(float32 unit normals). A
// nondegenerate face splits only its nonpositive corners when agreement
// (strictly positive corners) is < 2 or the dot sum is not > 0. Invalid packed
// faces are left untouched so writeGlb keeps its original refusals; the global
// index/source guard also prevents appended vertices from laundering an
// originally out-of-range index into a valid one.
std::vector<NormalSplit> findNormalSplits(const arcmesh::Mesh& mesh,
                                          const arcmesh::AtlasLayout& layout)
{
    for (const auto& triangle : layout.triangles) {
        for (const std::uint32_t corner : triangle) {
            if (corner >= layout.vertices.size()) {
                return {};
            }
        }
    }
    for (const arcmesh::AtlasVertex& vertex : layout.vertices) {
        if (vertex.sourceVertex >= mesh.vertices.size()) {
            return {};
        }
    }

    std::vector<NormalSplit> splits;
    for (std::size_t slot = 0; slot < layout.triangles.size(); ++slot) {
        std::array<std::array<float, 3>, 3> positions{};
        std::array<std::array<float, 3>, 3> normals{};
        std::array<std::uint32_t, 3> sources{};
        bool valid = true;
        for (std::size_t corner = 0; corner < 3 && valid; ++corner) {
            valid = packCorner(mesh, layout, layout.triangles[slot][corner], positions[corner],
                               normals[corner], sources[corner]);
        }
        if (!valid) {
            continue;
        }
        const std::array<double, 3> p0{positions[0][0], positions[0][1], positions[0][2]};
        const std::array<double, 3> p1{positions[1][0], positions[1][1], positions[1][2]};
        const std::array<double, 3> p2{positions[2][0], positions[2][1], positions[2][2]};
        const std::array<double, 3> e1{p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
        const std::array<double, 3> e2{p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
        const std::array<double, 3> g{e1[1] * e2[2] - e1[2] * e2[1],
                                      e1[2] * e2[0] - e1[0] * e2[2],
                                      e1[0] * e2[1] - e1[1] * e2[0]};
        const double area2 = std::sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
        if (!(area2 > 0.0)) {
            continue;
        }
        const std::array<double, 3> geometric{g[0] / area2, g[1] / area2, g[2] / area2};
        std::array<double, 3> dots{};
        std::size_t agree = 0;
        double sum = 0.0;
        for (std::size_t corner = 0; corner < 3; ++corner) {
            dots[corner] = geometric[0] * static_cast<double>(normals[corner][0]) +
                           geometric[1] * static_cast<double>(normals[corner][1]) +
                           geometric[2] * static_cast<double>(normals[corner][2]);
            agree += dots[corner] > 0.0 ? 1 : 0;
            sum += dots[corner];
        }
        if (agree >= 2 && sum > 0.0) {
            continue;
        }
        for (std::size_t corner = 0; corner < 3; ++corner) {
            if (dots[corner] > 0.0) {
                continue;
            }
            splits.push_back(NormalSplit{slot, corner, sources[corner],
                                         layout.vertices[layout.triangles[slot][corner]].uv,
                                         geometric});
        }
    }
    return splits;
}

} // namespace

namespace detail {

// Subtraction-safe capacity test for the localized normal repair: every
// split appends one mesh vertex and one atlas vertex, so both final counts
// must stay within the uint32 index space (final count UINT32_MAX assigns
// last index UINT32_MAX-1; anything past it would wrap or use the reserved
// value). Pure arithmetic on counts, with no allocation, so the boundary
// cases are testable without building a mesh that large.
[[nodiscard]] bool splitCapacityFitsWithin(std::size_t meshVertexCount,
                                           std::size_t atlasVertexCount, std::size_t splitCount,
                                           std::size_t vertexLimit)
{
    if (meshVertexCount > vertexLimit || atlasVertexCount > vertexLimit) {
        return false;
    }
    return splitCount <= vertexLimit - meshVertexCount &&
           splitCount <= vertexLimit - atlasVertexCount;
}

[[nodiscard]] bool splitCapacityFits(std::size_t meshVertexCount, std::size_t atlasVertexCount,
                                     std::size_t splitCount)
{
    return splitCapacityFitsWithin(meshVertexCount, atlasVertexCount, splitCount,
                                   std::numeric_limits<std::uint32_t>::max());
}

} // namespace detail

namespace detail {

// Internal implementations behind exportGlbChecked/exportGlb. The vertex
// limit is the one input the public entry points cannot supply: production
// passes the uint32 limit, while tests (declaring these detail prototypes
// in the test TU, as for splitCapacityFits) pass a reduced limit so the
// capacity refusal is reachable without allocating a giant mesh. No public
// header or runtime knob is added.
ExportResult exportGlbCheckedWithLimit(const arcmesh::Mesh& mesh,
                                       const arcmesh::AtlasLayout& layout,
                                       const arcmesh::Texture& texture,
                                       const GlbRequest& request, std::size_t vertexLimit)
{
    if (request.exportPolicy != "preserve" && request.exportPolicy != "watertight") {
        throw std::invalid_argument("export policy must be preserve or watertight, got '" +
                                    request.exportPolicy + "'");
    }
    ExportResult result;
    result.policy = request.exportPolicy;
    // Every export path gets the oriented copy: the raw mesh artifact is never rewritten,
    // but the GLB must not carry the misoriented edges the audit counts on noisy real
    // data, because a consumer that smooths normals over the face graph (Blender's
    // importer does) then reports normal mismatches on those faces.
    result.orientation = arcmesh::orientMeshConsistent(mesh);
    // The atlas layout was charted from the raw mesh and keeps its winding per slot, so
    // the slots whose source face was flipped are swapped here: the UVs and chart
    // membership (and therefore the baked texture) stay exactly what was measured, only
    // the winding is repaired to match the oriented mesh the normals come from.
    arcmesh::AtlasLayout orientedLayout = layout;
    for (std::size_t slot = 0; slot < orientedLayout.triangles.size() &&
                             slot < orientedLayout.chartTriangles.size(); ++slot) {
        const std::uint32_t source = orientedLayout.chartTriangles[slot];
        if (source < result.orientation.flippedFaceMask.size() &&
            result.orientation.flippedFaceMask[source] != 0) {
            std::swap(orientedLayout.triangles[slot][1], orientedLayout.triangles[slot][2]);
        }
    }
    const arcmesh::Mesh* exportMesh = &result.orientation.mesh;
    const std::vector<std::uint8_t>* inferred = nullptr;
    if (request.exportPolicy == "watertight") {
        // Fail closed on the orientation pass too: an already-closed but invalid mesh
        // (non-manifold or still misoriented edges) must not be certified watertight.
        if (result.orientation.nonManifoldEdges != 0 ||
            result.orientation.misorientedEdgesAfter != 0) {
            result.ok = false;
            result.refusal = "the oriented mesh is not a valid orientable surface (non-manifold " +
                             std::to_string(result.orientation.nonManifoldEdges) +
                             ", misoriented " +
                             std::to_string(result.orientation.misorientedEdgesAfter) +
                             " edges); export with --export-policy preserve";
            return result;
        }
        result.fill = arcmesh::fillBoundaryLoops(result.orientation.mesh);
        if (!result.fill.ok) {
            result.ok = false;
            result.refusal = result.fill.refusal;
            return result;
        }
        exportMesh = &result.fill.mesh;
        inferred = &result.fill.inferred;
    }
    const arcmesh::AtlasLayout* exportLayout = &orientedLayout;
    // Localized normal repair, after orientation/UV swap and any successful
    // fill, before the writer. The scan copies nothing on a no-op; when splits
    // exist they append to private copies, so result.orientation/result.fill
    // provenance (and the caller's raw mesh/atlas) stay intact.
    std::optional<arcmesh::Mesh> splitMesh;
    std::optional<arcmesh::AtlasLayout> splitLayout;
    const std::vector<NormalSplit> splits = findNormalSplits(*exportMesh, *exportLayout);
    if (!splits.empty()) {
        // Preflight the total appended count against both vertex spaces
        // before any copy is made: exceeding the uint32 limit refuses the
        // export through the usual ok=false sentinel, before any write, so
        // a partial repair can never be published.
        if (!splitCapacityFitsWithin(exportMesh->vertices.size(), exportLayout->vertices.size(),
                                     splits.size(), vertexLimit)) {
            result.ok = false;
            result.refusal =
                "normal repair needs " + std::to_string(splits.size()) +
                " appended vertices, exceeding the uint32 vertex limit (mesh vertices " +
                std::to_string(exportMesh->vertices.size()) + ", atlas vertices " +
                std::to_string(exportLayout->vertices.size()) + ", limit " +
                std::to_string(vertexLimit) +
                "); export refused before writing";
            return result;
        }
        splitMesh = *exportMesh;
        splitLayout = *exportLayout;
        for (const NormalSplit& split : splits) {
            const arcmesh::MeshVertex& original = splitMesh->vertices[split.sourceVertex];
            arcmesh::MeshVertex vertex;
            vertex.position = original.position;
            vertex.normal = {split.geometric[0], split.geometric[1], split.geometric[2]};
            vertex.confidence = original.confidence;
            const auto newSourceVertex =
                static_cast<std::uint32_t>(splitMesh->vertices.size());
            splitMesh->vertices.push_back(vertex);
            const auto newAtlasVertex =
                static_cast<std::uint32_t>(splitLayout->vertices.size());
            splitLayout->vertices.push_back(arcmesh::AtlasVertex{newSourceVertex, split.uv});
            splitLayout->triangles[split.slot][split.corner] = newAtlasVertex;
        }
        exportMesh = &*splitMesh;
        exportLayout = &*splitLayout;
    }
    arcmesh::GlbExportOptions options;
    options.generator = "ARCMesh";
    options.metricScale = request.metricScale;
    options.sRGBTexture = true;
    options.inferredFaces = inferred;
    for (const std::uint64_t id : request.textureSourceIds) {
        options.textureSourceIds.push_back(std::to_string(id));
    }
    arcmesh::writeGlb(request.output, *exportMesh, *exportLayout, texture, options,
                      &result.report);
    return result;
}

arcmesh::GlbReport exportGlbWithLimit(const arcmesh::Mesh& mesh,
                                      const arcmesh::AtlasLayout& layout,
                                      const arcmesh::Texture& texture,
                                      const GlbRequest& request, std::size_t vertexLimit)
{
    GlbRequest preserve = request;
    preserve.exportPolicy = "preserve";
    ExportResult checked =
        exportGlbCheckedWithLimit(mesh, layout, texture, preserve, vertexLimit);
    if (!checked.ok) {
        // The unchecked wrapper has no refusal channel, so surface the
        // checked refusal verbatim as an exception: no caller may report
        // success for an export that wrote nothing. The texture command
        // handler prints std::exception::what() and exits nonzero, and
        // writer exceptions above already propagate unchanged.
        throw std::runtime_error(checked.refusal);
    }
    return checked.report;
}

} // namespace detail

ExportResult exportGlbChecked(const arcmesh::Mesh& mesh, const arcmesh::AtlasLayout& layout,
                              const arcmesh::Texture& texture, const GlbRequest& request)
{
    return detail::exportGlbCheckedWithLimit(
        mesh, layout, texture, request, std::numeric_limits<std::uint32_t>::max());
}

arcmesh::GlbReport exportGlb(const arcmesh::Mesh& mesh, const arcmesh::AtlasLayout& layout,
                             const arcmesh::Texture& texture, const GlbRequest& request)
{
    // exportGlbWithLimit forces "preserve" and propagates any checked
    // refusal as an exception, so this delegation is the whole wrapper.
    return detail::exportGlbWithLimit(mesh, layout, texture, request,
                                      std::numeric_limits<std::uint32_t>::max());
}

} // namespace arcmesh::app::surface
