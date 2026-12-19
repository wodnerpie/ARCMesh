// Regression tests for the atlas record (atlas.json) double round-trip.
//
// Red history: version 1 records serialized doubles with 12 significant digits. At the
// densities a real reconstruction measures (~372.9 texels/unit for DTU scan1), adjacent
// doubles 1 ulp apart share the same 12-digit text, so the bake parsed back a different
// double than the atlas stage measured, rebuilt a slightly different layout, and the digest
// check refused the texture (recorded 45dcc940df112d7c vs rebuilt 30403b0ff5f380a8, scan1
// replay1). Version 2 serializes with max_digits10 and round-trips bit-exactly.

#include "app/atlas_record.h"
#include "app/stage_artifacts.h"

#include "geometry/atlas.h"
#include "geometry/mesh_orient.h"

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>

namespace {

int g_failures = 0;

void require(bool condition, const std::string& what)
{
    if (!condition) {
        ++g_failures;
        std::cerr << "FAIL " << what << std::endl;
    } else {
        std::cout << "PASS " << what << std::endl;
    }
}

std::uint64_t bitsOf(double value)
{
    std::uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

arcmesh::Mesh smallMesh()
{
    // A small open box: 8 corners, 12 triangles - big enough for the real packer to chart.
    arcmesh::Mesh mesh;
    const double s = 0.5;
    const arcmesh::Vec3 c[8] = {{-s, -s, -s}, {s, -s, -s}, {s, s, -s}, {-s, s, -s},
                                {-s, -s, s}, {s, -s, s}, {s, s, s}, {-s, s, s}};
    for (const arcmesh::Vec3& p : c) {
        mesh.vertices.push_back({p, arcmesh::Vec3{0, 0, 1}, 1.0f});
    }
    const std::uint32_t t[12][3] = {{0, 2, 1}, {0, 3, 2}, {4, 5, 6}, {4, 6, 7},
                                    {0, 1, 5}, {0, 5, 4}, {2, 3, 7}, {2, 7, 6},
                                    {1, 2, 6}, {1, 6, 5}, {0, 4, 7}, {0, 7, 3}};
    for (const auto& tri : t) {
        mesh.triangles.push_back({tri[0], tri[1], tri[2]});
    }
    return mesh;
}

std::string textAt(double value, int precision)
{
    std::ostringstream out;
    out << std::setprecision(precision) << value;
    return out.str();
}

double parseText(const std::string& text)
{
    std::istringstream in(text);
    double value = 0.0;
    in >> value;
    return value;
}

// The one variable that changed between record v1 and v2: serialization precision.
void testTwelveDigitsLoseTheMeasuredDouble()
{
    // The exact value the scan1 replay measured, reconstructed as the 1-ulp neighbour of the
    // parsed 12-digit text (the recorded text was "372.904739463").
    const double parsed = parseText("372.904739463");
    const double measured = std::nextafter(parsed, std::numeric_limits<double>::infinity());
    require(textAt(measured, 12) == "372.904739463",
            "red setup: the measured double renders as the recorded 12-digit text");
    require(bitsOf(parseText(textAt(measured, 12))) != bitsOf(measured),
            "red: 12 significant digits do not round-trip the measured double");
    require(bitsOf(parseText(textAt(measured, std::numeric_limits<double>::max_digits10))) ==
                bitsOf(measured),
            "green: max_digits10 round-trips the measured double bit-exactly");
}

void testRecordRoundTripsThroughRealPacker()
{
    const arcmesh::Mesh mesh = smallMesh();
    // A density in the range where 12 digits are lossy (magnitude ~100-1000).
    const double derived = 372.90473946300006;
    arcmesh::AtlasOptions options;
    options.targetAtlasSize = 256;
    options.gutter = 4;
    options.texelsPerUnit = derived;
    const arcmesh::AtlasLayout layout = arcmesh::buildAtlas(mesh, options);
    const std::uint64_t digest = arcmesh::app::artifacts::layoutDigest(layout);

    arcmesh::app::surface::AtlasRequest request;
    request.atlas = 256;
    request.gutter = 4;
    request.texelsPerUnit = 0.0; // derived
    request.derivedTexelsPerUnit = derived;
    request.densitySamples = 1000;
    arcmesh::app::surface::AtlasResult result;
    result.layout = layout;
    result.densityDerived = true;
    result.wantedTexelsPerUnit = derived;

    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() / "arcmesh_atlas_record_tests";
    std::filesystem::create_directories(dir);
    const std::filesystem::path path = dir / "atlas.json";
    {
        std::ofstream out(path);
        out << arcmesh::app::atlasDocument(request, result, mesh);
    }
    const arcmesh::app::AtlasRecord record = arcmesh::app::readAtlasRecord(path);
    require(bitsOf(record.derivedTexelsPerUnit) == bitsOf(derived),
            "record round-trips derived_texels_per_unit bit-exactly");
    require(record.digest == digest, "record carries the real packer digest");

    // Rebuild exactly like the bake does: feed the parsed double back into the real packer
    // and require the byte-identical layout (same digest).
    arcmesh::AtlasOptions rebuildOptions;
    rebuildOptions.targetAtlasSize = record.atlas;
    rebuildOptions.gutter = record.gutter;
    rebuildOptions.texelsPerUnit = record.derivedTexelsPerUnit;
    const arcmesh::AtlasLayout rebuilt = arcmesh::buildAtlas(mesh, rebuildOptions);
    require(arcmesh::app::artifacts::layoutDigest(rebuilt) == record.digest,
            "rebuilt layout digest matches the recorded digest (byte-equal downstream layout)");

    // Same input serialized twice gives identical bytes (deterministic record).
    const std::string again = arcmesh::app::atlasDocument(request, result, mesh);
    std::ifstream in(path);
    const std::string first((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    require(first == again, "atlas document is byte-stable across calls");

    // Backward compatibility: a version 1 record (12-digit doubles) still parses.
    {
        std::ofstream out(dir / "atlas_v1.json");
        out << "{\"schema_version\":1,\"stage\":\"atlas\",\"request\":{\"atlas\":256,"
               "\"gutter\":4,\"texels_per_unit\":0,\"derived_texels_per_unit\":372.904739463,"
               "\"density_samples\":1000},\"layout\":{\"width\":256,\"height\":256,"
               "\"wanted_texels_per_unit\":372.904739463},\"digest\":\"45dcc940df112d7c\"}";
    }
    const arcmesh::app::AtlasRecord v1 = arcmesh::app::readAtlasRecord(dir / "atlas_v1.json");
    require(v1.atlas == 256 && v1.digest == 0x45dcc940df112d7cULL,
            "version 1 records remain readable (backward compatibility)");

    // The temp record is left in place on purpose: remove_all crashed at teardown in this
    // environment (0xC0000409) after all assertions had already passed.
    (void)dir;
}

// The reuse cache key is the exact record bytes: a record edited so that the parsed digest
// and dimensions stay the same (here the requested atlas size) must still change the key,
// so the reuse path is never taken for altered rebuild inputs.
void testRecordKeyBindsExactBytes()
{
    const arcmesh::Mesh mesh = smallMesh();
    const double derived = 372.90473946300006;
    arcmesh::AtlasOptions options;
    options.targetAtlasSize = 256;
    options.gutter = 4;
    options.texelsPerUnit = derived;
    const arcmesh::AtlasLayout layout = arcmesh::buildAtlas(mesh, options);

    arcmesh::app::surface::AtlasRequest request;
    request.atlas = 256;
    request.gutter = 4;
    request.texelsPerUnit = 0.0; // derived
    request.derivedTexelsPerUnit = derived;
    request.densitySamples = 1000;
    arcmesh::app::surface::AtlasResult result;
    result.layout = layout;
    result.densityDerived = true;
    result.wantedTexelsPerUnit = derived;

    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() / "arcmesh_atlas_record_tests";
    std::filesystem::create_directories(dir);
    const std::filesystem::path path = dir / "atlas_key.json";
    {
        std::ofstream out(path);
        out << arcmesh::app::atlasDocument(request, result, mesh);
    }

    std::string sha;
    const arcmesh::app::AtlasRecord record = arcmesh::app::readAtlasRecord(path, sha);
    require(sha == arcmesh::app::artifacts::fileSha256(path),
            "hashed read returns the sha256 of the exact file bytes");
    require(record.digest == arcmesh::app::artifacts::layoutDigest(layout),
            "hashed read parses the same record");

    // Change the requested atlas size but keep digest/width/height: the identity the old
    // key checked is unchanged, the bytes are not.
    std::string text;
    {
        std::ifstream in(path);
        text.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    const std::string needle = "\"atlas\":256";
    const std::size_t at = text.find(needle);
    require(at != std::string::npos, "red setup: the record carries the request atlas size");
    text.replace(at, needle.size(), "\"atlas\":512");
    {
        std::ofstream out(path, std::ios::trunc);
        out << text;
    }
    std::string shaMutated;
    const arcmesh::app::AtlasRecord mutated = arcmesh::app::readAtlasRecord(path, shaMutated);
    require(mutated.atlas == 512, "mutated request parses the new atlas size");
    require(mutated.digest == record.digest && mutated.width == record.width &&
                mutated.height == record.height,
            "mutated request keeps the parsed digest/dimensions");
    require(shaMutated != sha,
            "a changed request retaining the old digest/dims changes the record-bytes key");

    // Version 1 records stay readable through the hashed overload too.
    const std::filesystem::path v1 = dir / "atlas_key_v1.json";
    {
        std::ofstream out(v1);
        out << "{\"schema_version\":1,\"stage\":\"atlas\",\"request\":{\"atlas\":256,"
               "\"gutter\":4,\"texels_per_unit\":0,\"derived_texels_per_unit\":372.904739463,"
               "\"density_samples\":1000},\"layout\":{\"width\":256,\"height\":256,"
               "\"wanted_texels_per_unit\":372.904739463},\"digest\":\"45dcc940df112d7c\"}";
    }
    std::string shaV1;
    const arcmesh::app::AtlasRecord v1Record = arcmesh::app::readAtlasRecord(v1, shaV1);
    require(v1Record.digest == 0x45dcc940df112d7cULL &&
                shaV1 == arcmesh::app::artifacts::fileSha256(v1),
            "version 1 records remain readable through the hashed overload");
}

// The mesh half of the reuse key describes the parsed mesh, not the mesh.ply bytes: the same
// parsed content digests equal whatever file it came from, and any change to a parsed
// vertex or triangle changes it.
void testMeshDigestDescribesParsedContent()
{
    const arcmesh::Mesh a = smallMesh();
    const arcmesh::Mesh b = smallMesh();
    require(arcmesh::app::artifacts::meshDigest(a) == arcmesh::app::artifacts::meshDigest(b),
            "identical parsed meshes digest equal (content, not file bytes)");
    arcmesh::Mesh moved = a;
    moved.vertices[0].position.x += 1e-9;
    require(arcmesh::app::artifacts::meshDigest(moved) != arcmesh::app::artifacts::meshDigest(a),
            "one changed vertex position changes the digest");
    arcmesh::Mesh reweighted = a;
    reweighted.vertices[0].confidence = 0.5f;
    require(arcmesh::app::artifacts::meshDigest(reweighted) !=
                arcmesh::app::artifacts::meshDigest(a),
            "confidence is part of the parsed mesh");
    arcmesh::Mesh rewound = a;
    rewound.triangles[0][0] = 1;
    require(arcmesh::app::artifacts::meshDigest(rewound) !=
                arcmesh::app::artifacts::meshDigest(a),
            "a changed triangle changes the digest");
}

} // namespace

int main()
{
    testTwelveDigitsLoseTheMeasuredDouble();
    testRecordRoundTripsThroughRealPacker();
    testRecordKeyBindsExactBytes();
    testMeshDigestDescribesParsedContent();
    if (g_failures != 0) {
        std::cerr << g_failures << " atlas record test(s) failed." << std::endl;
        return 1;
    }
    std::cout << "All atlas record tests passed." << std::endl;
    return 0;
}
