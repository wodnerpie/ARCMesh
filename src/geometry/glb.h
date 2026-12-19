#pragma once

#include "geometry/atlas.h"
#include "geometry/marching_cubes.h"
#include "geometry/texture.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace arcmesh {

// T022 glTF 2.0 binary (GLB) export.
//
// The exported mesh is the atlas render mesh: one vertex per UV corner, indexed
// triangles, unit normals, UVs and one base-colour texture embedded in the
// binary chunk as a PNG. The material stores base colour in sRGB, as glTF
// requires, while every value before this call is linear light.
struct GlbExportOptions {
    std::string generator = "ARCMesh";
    // Geometry is in metres (glTF's unit) only when the reconstruction is
    // calibrated. Uncalibrated meshes are exported as unitless and say so in
    // asset.extras, so a consumer cannot mistake them for metric.
    bool metricScale = false;
    double metresPerUnit = 1.0;
    // Store the base-colour PNG as sRGB (standard) or linear (debug).
    bool sRGBTexture = true;
    // Extra provenance kept in asset.extras: source view ids per chart, atlas
    // options and measured statistics.
    std::vector<std::string> textureSourceIds;
    // One flag per mesh triangle (size must equal mesh.triangles.size()): triangles
    // flagged 1 are inferred fill. They are written as a second primitive of the same
    // mesh with the untextured ARCMeshInferredFill material, so a consumer can see and
    // select exactly the inferred faces. The atlas layout must cover the leading
    // observed triangles (layout.chartTriangles indexes the same mesh); inferred
    // triangles carry positions and normals only, no UVs, because no view observed them.
    const std::vector<std::uint8_t>* inferredFaces = nullptr;
};

struct GlbReport {
    std::uint64_t bytes = 0;
    std::size_t vertices = 0;
    std::size_t triangles = 0;
    std::uint32_t textureWidth = 0;
    std::uint32_t textureHeight = 0;
    std::uint32_t pngBytes = 0;
    bool indicesUint16 = false;
    std::size_t inferredFaces = 0; // triangles exported in the labelled fill primitive
    std::vector<std::string> warnings;
};

// Writes the GLB. A Texture texel is observed (valid), padded by the bake's
// dilation from an observed neighbour (gutter), or a hole. Gutter texels keep
// their dilated colour, because a seam vertex whose UV falls outside every UV
// triangle lands on one and black would be a lie; only a hole texel is exported
// black, and gutter-sampled and hole-sampled vertices are reported separately in
// GlbReport::warnings instead of being hidden.
void writeGlb(const std::filesystem::path& path, const Mesh& mesh, const AtlasLayout& layout,
              const Texture& texture, const GlbExportOptions& options = {},
              GlbReport* report = nullptr);

// Structural validation of a GLB, the local stand-in for the Khronos glTF
// Validator: container framing (magic, version, chunk pad with spaces or zeros,
// 4-byte alignment), JSON parse of the glTF document, accessor and bufferView
// bounds against the binary chunk length, component types and counts of the
// POSITION/NORMAL/TEXCOORD_0/index accessors, summed triangle winding over
// every nondegenerate primary triangle (the first failing slot is the error),
// UV range, normal unit length, presence of exactly one base-colour texture
// and its PNG signature. Returns an empty error list when the file is
// structurally valid. Majority-only faces (see GlbValidation below) are a
// diagnostic count only and do not affect ok: such a legacy file is still
// structurally valid, while summed-winding failures are errors. The
// inferred-fill primitive is not winding-checked here; its contract is its
// cap-local indices and counts, exactly as before.
struct GlbValidation {
    bool ok = false;
    std::vector<std::string> errors;
    std::size_t vertices = 0;
    std::size_t triangles = 0;
    std::uint32_t textureWidth = 0;
    std::uint32_t textureHeight = 0;
    std::size_t nonFiniteValues = 0;
    std::size_t uvOutOfRange = 0;
    double maxNormalError = 0.0; // |1 - |n||
    // Nondegenerate primary triangles failing the majority predicate
    // (fewer than 2 strictly positive packed corner dots) while passing the
    // summed predicate (dot sum > 0), counted over ALL primary triangles in
    // the same packed arithmetic the production repair uses. Diagnostic
    // only: it never makes an otherwise valid file fail, so a legacy GLB
    // carrying majority-only faces still validates ok and says how many
    // such faces it has. Triangles failing the summed predicate are
    // reported as the winding error instead and are not counted here;
    // degenerate triangles are skipped by both predicates.
    std::size_t majorityOnlyTriangles = 0;
    // The labelled inferred-fill primitive (present only in a two-primitive GLB).
    bool hasFillPrimitive = false;
    std::size_t fillVertices = 0;
    std::size_t fillTriangles = 0;
    std::size_t fillIndexOutOfRange = 0; // fill indices >= fillVertices
};

[[nodiscard]] GlbValidation validateGlb(const std::filesystem::path& path);

// Reads the geometry back for round-trip tests: positions, normals, UVs and
// triangle indices exactly as stored. Throws std::runtime_error on a malformed
// file, so a test can assert on the exception instead of on silent zeros.
struct GlbGeometry {
    std::vector<Vec3> positions;
    std::vector<Vec3> normals;
    std::vector<Uv> uvs;
    std::vector<std::uint32_t> indices;
    std::vector<std::uint8_t> png; // embedded base-colour image bytes
};
[[nodiscard]] GlbGeometry readGlbGeometry(const std::filesystem::path& path);

} // namespace arcmesh
