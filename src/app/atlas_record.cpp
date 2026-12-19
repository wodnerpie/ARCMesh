#include "atlas_record.h"

#include "json_escape.h"
#include "json_read.h"
#include "stage_artifacts.h"

#include <cstdlib>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace arcmesh::app {

[[nodiscard]] std::string atlasDocument(const surface::AtlasRequest& request,
                                        const surface::AtlasResult& atlas,
                                        const arcmesh::Mesh& mesh)
{
    std::ostringstream out;
    // max_digits10, not 12 significant digits: the derived density is the input the bake and
    // the export feed back into charting, and a 12-digit rendering of it parses back to a
    // different double, which charts a slightly different layout whose digest no longer
    // matches the recorded one. 17 digits round-trip every double bit-exactly.
    out << std::setprecision(std::numeric_limits<double>::max_digits10);
    out << "{\"schema_version\":" << kAtlasRecordSchemaVersion << ",\"stage\":\"atlas\",\"request\":{"
        << "\"atlas\":" << request.atlas << ",\"gutter\":" << request.gutter
        << ",\"texels_per_unit\":" << request.texelsPerUnit
        << ",\"derived_texels_per_unit\":" << request.derivedTexelsPerUnit
        << ",\"density_samples\":" << request.densitySamples << "},\"layout\":{\"width\":"
        << atlas.layout.width << ",\"height\":" << atlas.layout.height
        << ",\"requested_size\":" << atlas.layout.requestedAtlasSize
        << ",\"texels_per_unit\":" << atlas.layout.texelsPerUnit
        << ",\"wanted_texels_per_unit\":" << atlas.wantedTexelsPerUnit
        << ",\"density_derived\":" << (atlas.densityDerived ? "true" : "false")
        << ",\"charts\":" << atlas.layout.charts.size()
        << ",\"triangles\":" << atlas.layout.triangles.size()
        << ",\"duplicate_vertices\":" << atlas.layout.duplicateVertices
        << ",\"coverage\":" << atlas.layout.coverage
        << ",\"max_distortion\":" << atlas.layout.maxDistortion
        << ",\"mean_distortion\":" << atlas.layout.meanDistortion
        << ",\"flipped_triangles\":" << atlas.layout.flippedTriangles
        << ",\"mesh_triangles\":" << mesh.triangles.size()
        << ",\"mesh_vertices\":" << mesh.vertices.size() << "},\"digest\":";
    writeJsonText(out, artifacts::hex64(artifacts::layoutDigest(atlas.layout)));
    out << ",\"charting\":";
    writeJsonText(out, arcmesh::describeCharting(atlas.layout));
    // No duration in the file: this record is an artifact, and an artifact whose bytes change
    // with the clock says nothing when a later run compares hashes. The charting time belongs
    // in the manifest's stage detail, which is the ledger, not in the artifact.
    out << '}';
    return out.str();
}

namespace {

// readJsonFile with the bytes kept: one read feeds both the parse and the sha256, so the
// returned key is the exact record that was parsed.
[[nodiscard]] bool readRecordText(const std::filesystem::path& path, std::string& text)
{
    std::error_code error;
    const auto size = std::filesystem::file_size(path, error);
    if (error || size > json_parse::maximumBytes) {
        return false;
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return false;
    }
    text.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    return !in.bad();
}

} // namespace

[[nodiscard]] AtlasRecord readAtlasRecord(const std::filesystem::path& path)
{
    std::string recordSha256;
    return readAtlasRecord(path, recordSha256);
}

[[nodiscard]] AtlasRecord readAtlasRecord(const std::filesystem::path& path,
                                          std::string& recordSha256)
{
    std::string text;
    json_parse::JsonValue document;
    if (!readRecordText(path, text) || !json_parse::JsonReader(text).parse(document) ||
        document.kind != json_parse::JsonValue::Kind::object) {
        throw std::runtime_error("cannot read the atlas record " + path.generic_string());
    }
    recordSha256 = arcmesh::sha256Hex(
        std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(text.data()),
                                      text.size()));
    const double schema = jsonNumber(document.member("schema_version"));
    if (schema != static_cast<double>(kAtlasRecordSchemaVersion) &&
        schema != 1.0) {
        throw std::runtime_error("the atlas record " + path.generic_string() +
                                 " has an unsupported schema version " +
                                 std::to_string(static_cast<long long>(schema)));
    }
    const json_parse::JsonValue* request = document.member("request");
    const json_parse::JsonValue* layout = document.member("layout");
    if (request == nullptr || layout == nullptr) {
        throw std::runtime_error("the atlas record " + path.generic_string() +
                                 " has no request or layout object");
    }
    AtlasRecord record;
    record.atlas = static_cast<std::uint32_t>(jsonNumber(request->member("atlas")));
    record.gutter = static_cast<std::uint32_t>(jsonNumber(request->member("gutter")));
    record.texelsPerUnit = jsonNumber(request->member("texels_per_unit"));
    record.derivedTexelsPerUnit = jsonNumber(request->member("derived_texels_per_unit"));
    record.wantedTexelsPerUnit = jsonNumber(layout->member("wanted_texels_per_unit"));
    record.width = static_cast<std::uint32_t>(jsonNumber(layout->member("width")));
    record.height = static_cast<std::uint32_t>(jsonNumber(layout->member("height")));
    record.charts = static_cast<std::size_t>(jsonNumber(layout->member("charts")));
    const std::string digest = jsonText(document.member("digest"));
    char* end = nullptr;
    record.digest = std::strtoull(digest.c_str(), &end, 16);
    if (record.atlas == 0 || record.width == 0 || record.height == 0 || digest.empty() ||
        end == nullptr || *end != '\0') {
        throw std::runtime_error("the atlas record " + path.generic_string() + " is incomplete");
    }
    return record;
}

} // namespace arcmesh::app
