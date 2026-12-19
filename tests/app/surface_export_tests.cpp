// W95 production-seam regression tests for the localized GLB normal repair in
// src/app/surface_export.cpp.
//
// The seam under test is arcmesh::app::surface::exportGlbChecked: repair runs
// after orientation/UV-slot swap (and after watertight fill), before writeGlb.
// Expectations below are independent literals: a face whose packed corner dots
// fail sum (>0 strict) or majority (>=2 positive strict) splits only its
// nonpositive corners to the packed face geometric normal; passing faces,
// degenerate packed faces and invalid packed faces are never split.
//
// W97: the unchecked exportGlb wrapper must not swallow a checked capacity
// refusal (ok == false). The detail with-limit seam below (declared only in
// this TU, no public knob) drives the actual wrapper implementation with a
// reduced vertex limit, so the refusal is reachable with a tiny fixture;
// production exportGlb/exportGlbChecked delegate to the same seam with the
// uint32 limit.

#include "surface_export.h"

#include "geometry/glb.h"
#include "geometry/math.h"
#include "geometry/texture.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

int g_failures = 0;

void require(bool condition, const std::string& what)
{
    if (condition) {
        std::cout << "PASS " << what << '\n';
    } else {
        ++g_failures;
        std::cout << "FAIL " << what << '\n';
    }
}

bool near(double a, double b, double tol = 1e-6)
{
    return std::fabs(a - b) <= tol;
}

bool nearVec(const arcmesh::Vec3& a, const arcmesh::Vec3& b, double tol = 1e-6)
{
    return near(a.x, b.x, tol) && near(a.y, b.y, tol) && near(a.z, b.z, tol);
}

// Unit vector whose dot with +Z is exactly the requested cosine (to double precision).
arcmesh::Vec3 normalWithDotZ(double z)
{
    const double x = std::sqrt(std::max(0.0, 1.0 - z * z));
    return {z == 1.0 || z == -1.0 ? 0.0 : x, 0.0, z};
}

std::filesystem::path scratchRoot()
{
    const auto root = std::filesystem::current_path() / "arcmesh_w95_surface_export_tests";
    std::filesystem::create_directories(root);
    return root;
}

arcmesh::Texture makeTexture(std::uint32_t width, std::uint32_t height)
{
    arcmesh::Texture texture;
    texture.resize(width, height);
    for (std::uint32_t y = 0; y < height; ++y) {
        for (std::uint32_t x = 0; x < width; ++x) {
            const std::size_t idx = texture.index(x, y);
            texture.rgb[idx * 3 + 0] = width > 1 ? static_cast<float>(x) / static_cast<float>(width - 1) : 0.0f;
            texture.rgb[idx * 3 + 1] = height > 1 ? static_cast<float>(y) / static_cast<float>(height - 1) : 0.0f;
            texture.rgb[idx * 3 + 2] = 0.5f;
            texture.valid[idx] = 1;
            texture.gutter[idx] = 0;
            texture.sourceView[idx] = -1;
            texture.sampleCount[idx] = 1;
        }
    }
    return texture;
}

struct Fixture {
    arcmesh::Mesh mesh;
    arcmesh::AtlasLayout layout;
    arcmesh::Texture texture;
};

// Preserve-policy fixture with no mesh triangles: orientMeshConsistent returns
// the mesh unchanged, so the hand-set vertex normals reach the repair seam
// exactly. The atlas layout is the identity map over the same vertices.
Fixture makePreserveFixture(std::vector<arcmesh::MeshVertex> vertices,
                            std::vector<std::array<std::uint32_t, 3>> faces,
                            std::uint32_t textureSize = 4)
{
    Fixture fixture;
    fixture.mesh.vertices = std::move(vertices);
    fixture.mesh.triangles.clear();
    fixture.layout.width = textureSize;
    fixture.layout.height = textureSize;
    fixture.layout.requestedAtlasSize = textureSize;
    fixture.layout.gutter = 0;
    fixture.layout.vertices.reserve(fixture.mesh.vertices.size());
    for (std::size_t i = 0; i < fixture.mesh.vertices.size(); ++i) {
        const auto column = static_cast<std::uint32_t>(i % textureSize);
        const auto row = textureSize == 0 ? 0 : static_cast<std::uint32_t>((i / textureSize) % textureSize);
        fixture.layout.vertices.push_back(arcmesh::AtlasVertex{
            static_cast<std::uint32_t>(i),
            arcmesh::Uv{(static_cast<float>(column) + 0.5f) / static_cast<float>(textureSize),
                        (static_cast<float>(row) + 0.5f) / static_cast<float>(textureSize)}});
    }
    fixture.layout.triangles = std::move(faces);
    fixture.layout.triangleArea.assign(fixture.layout.triangles.size(), 0.5f);
    fixture.layout.chartTriangles.resize(fixture.layout.triangles.size());
    std::iota(fixture.layout.chartTriangles.begin(), fixture.layout.chartTriangles.end(), 0u);
    fixture.layout.sourceChart.assign(fixture.layout.triangles.size(), 0u);
    fixture.layout.duplicateVertices = 0;
    fixture.texture = makeTexture(textureSize, textureSize);
    return fixture;
}

struct ExportOutcome {
    bool threw = false;
    bool ok = false;
    std::string message;
    arcmesh::app::surface::ExportResult result;
    std::filesystem::path path;
};

ExportOutcome exportFixture(Fixture& fixture, const std::string& policy, const std::string& label)
{
    ExportOutcome outcome;
    outcome.path = scratchRoot() / (label + ".glb");
    arcmesh::app::surface::GlbRequest request;
    request.output = outcome.path;
    request.metricScale = false;
    request.exportPolicy = policy;
    try {
        outcome.result = arcmesh::app::surface::exportGlbChecked(fixture.mesh, fixture.layout,
                                                                 fixture.texture, request);
        outcome.ok = outcome.result.ok;
        outcome.message = outcome.result.refusal;
    } catch (const std::exception& error) {
        outcome.threw = true;
        outcome.message = error.what();
    }
    return outcome;
}

bool indicesEqualSlot(const arcmesh::GlbGeometry& geometry, std::size_t slot,
                      const std::array<std::uint32_t, 3>& expected)
{
    return geometry.indices.size() >= (slot + 1) * 3 &&
           geometry.indices[slot * 3 + 0] == expected[0] &&
           geometry.indices[slot * 3 + 1] == expected[1] &&
           geometry.indices[slot * 3 + 2] == expected[2];
}

std::string readFileBytes(const std::filesystem::path& path)
{
    std::ifstream in(path, std::ios::binary);
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

void expectThrowContains(Fixture& fixture, const std::string& label, const std::string& needle)
{
    const ExportOutcome outcome = exportFixture(fixture, "preserve", label);
    require(outcome.threw && outcome.message.find(needle) != std::string::npos,
            label + ": export throws with writer refusal containing '" + needle + "' (got '" +
                outcome.message + "')");
}

void testMajorityOnly()
{
    // Dots vs +Z: -0.1, -0.1, +1 -> agree=1 (majority fails), sum=+0.8 (sum passes).
    Fixture fixture = makePreserveFixture(
        {{{0.0, 0.0, 0.0}, normalWithDotZ(-0.1), 0.0f},
         {{1.0, 0.0, 0.0}, normalWithDotZ(-0.1), 0.0f},
         {{0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}, 0.0f}},
        {{{0, 1, 2}}});
    const ExportOutcome outcome = exportFixture(fixture, "preserve", "majority_only");
    require(outcome.ok, "majority-only: export succeeds");
    const arcmesh::GlbGeometry geometry = arcmesh::readGlbGeometry(outcome.path);
    require(geometry.positions.size() == 5, "majority-only: exactly the two nonpositive corners split");
    require(indicesEqualSlot(geometry, 0, {3, 4, 2}), "majority-only: slot repoints split corners only");
    require(nearVec(geometry.normals[3], {0.0, 0.0, 1.0}) && nearVec(geometry.normals[4], {0.0, 0.0, 1.0}),
            "majority-only: split normals are the packed geometric normal");
    require(nearVec(geometry.positions[3], {0.0, 0.0, 0.0}) &&
                nearVec(geometry.positions[4], {1.0, 0.0, 0.0}),
            "majority-only: split positions copy the originals");
    const arcmesh::GlbValidation majorityValidation = arcmesh::validateGlb(outcome.path);
    require(majorityValidation.ok, "majority-only: candidate validates");
    require(majorityValidation.majorityOnlyTriangles == 0,
            "majority-only: repaired file has no majority-only faces left");
}

void testSumOnly()
{
    // Dots: -0.9, +0.4, +0.5 -> agree=2 (majority passes), sum=0 (sum fails at <= 0 boundary side).
    Fixture fixture = makePreserveFixture(
        {{{0.0, 0.0, 0.0}, normalWithDotZ(-0.95), 0.0f},
         {{1.0, 0.0, 0.0}, normalWithDotZ(0.4), 0.0f},
         {{0.0, 1.0, 0.0}, normalWithDotZ(0.5), 0.0f}},
        {{{0, 1, 2}}});
    const ExportOutcome outcome = exportFixture(fixture, "preserve", "sum_only");
    require(outcome.ok, "sum-only: export succeeds");
    const arcmesh::GlbGeometry geometry = arcmesh::readGlbGeometry(outcome.path);
    require(geometry.positions.size() == 4, "sum-only: exactly one corner splits");
    require(indicesEqualSlot(geometry, 0, {3, 1, 2}), "sum-only: only the negative corner repoints");
}

void testPassingOneNegativeAndNoopParity()
{
    // Dots: -0.2, +0.2, +1 -> agree=2, sum>0: passing face with one negative corner.
    Fixture fixture = makePreserveFixture(
        {{{0.0, 0.0, 0.0}, normalWithDotZ(-0.2), 0.0f},
         {{1.0, 0.0, 0.0}, normalWithDotZ(0.2), 0.0f},
         {{0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}, 0.0f}},
        {{{0, 1, 2}}});
    const ExportOutcome first = exportFixture(fixture, "preserve", "passing_negative_a");
    const ExportOutcome second = exportFixture(fixture, "preserve", "passing_negative_b");
    require(first.ok && second.ok, "passing one-negative: exports succeed");
    const arcmesh::GlbGeometry geometry = arcmesh::readGlbGeometry(first.path);
    require(geometry.positions.size() == 3, "passing one-negative: no split vertices appended");
    require(indicesEqualSlot(geometry, 0, {0, 1, 2}), "passing one-negative: indices unchanged");
    require(nearVec(geometry.normals[0], normalWithDotZ(-0.2)),
            "passing one-negative: negative corner keeps its smooth normal byte value");
    require(readFileBytes(first.path) == readFileBytes(second.path),
            "no-op: repeated export is byte-identical");
}

void testBothFailAfter64()
{
    std::vector<arcmesh::MeshVertex> vertices;
    std::vector<std::array<std::uint32_t, 3>> faces;
    for (std::uint32_t slot = 0; slot < 92; ++slot) {
        const double x = static_cast<double>(slot) * 3.0;
        const std::uint32_t base = static_cast<std::uint32_t>(vertices.size());
        vertices.push_back({{x, 0.0, 0.0}, {0.0, 0.0, 1.0}, 0.0f});
        vertices.push_back({{x + 1.0, 0.0, 0.0}, {0.0, 0.0, 1.0}, 0.0f});
        vertices.push_back({{x, 1.0, 0.0}, {0.0, 0.0, 1.0}, 0.0f});
        faces.push_back({base, base + 1, base + 2});
    }
    const std::uint32_t failingBase = static_cast<std::uint32_t>(vertices.size());
    vertices.push_back({{1000.0, 0.0, 0.0}, {0.0, 0.0, -1.0}, 0.0f});
    vertices.push_back({{1001.0, 0.0, 0.0}, {0.0, 0.0, -1.0}, 0.0f});
    vertices.push_back({{1000.0, 1.0, 0.0}, {0.0, 0.0, 1.0}, 0.0f});
    faces.push_back({failingBase, failingBase + 1, failingBase + 2});
    Fixture fixture = makePreserveFixture(std::move(vertices), std::move(faces), 16);

    const ExportOutcome outcome = exportFixture(fixture, "preserve", "both_fail_after64");
    require(outcome.ok, "both-fail after 64: export succeeds");
    const arcmesh::GlbGeometry geometry = arcmesh::readGlbGeometry(outcome.path);
    require(geometry.positions.size() == 93 * 3 - 3 + 5, "both-fail after 64: two splits appended");
    require(indicesEqualSlot(geometry, 92, {279, 280, 278}),
            "both-fail after 64: slot 92 splits exactly its two opposed corners");
    const arcmesh::GlbValidation after64Validation = arcmesh::validateGlb(outcome.path);
    require(after64Validation.ok, "both-fail after 64: candidate validates");
    require(after64Validation.majorityOnlyTriangles == 0,
            "both-fail after 64: repaired file has no majority-only faces left");
}

void testSplitAcross65535()
{
    constexpr std::uint32_t count = 65534;
    std::vector<arcmesh::MeshVertex> vertices(count);
    vertices[0] = {{0.0, 0.0, 0.0}, {0.0, 0.0, -1.0}, 0.0f};
    vertices[1] = {{1.0, 0.0, 0.0}, {0.0, 0.0, -1.0}, 0.0f};
    vertices[2] = {{0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}, 0.0f};
    for (std::uint32_t i = 3; i < count; ++i) {
        vertices[i] = {{10.0 + static_cast<double>(i % 128u),
                        static_cast<double>((i / 128u) % 128u), 0.0},
                       {0.0, 0.0, 1.0}, 0.0f};
    }
    Fixture fixture = makePreserveFixture(std::move(vertices), {{{0, 1, 2}}}, 2);
    const ExportOutcome outcome = exportFixture(fixture, "preserve", "split_across_65535");
    require(outcome.ok, "split across 65535: export succeeds");
    require(!outcome.result.report.indicesUint16,
            "split across 65535: referenced 65535 selects UINT32 indices");
    const arcmesh::GlbGeometry geometry = arcmesh::readGlbGeometry(outcome.path);
    require(geometry.positions.size() == 65536, "split across 65535: candidate count reaches 65536");
    require(indicesEqualSlot(geometry, 0, {65534, 65535, 2}),
            "split across 65535: appended indices are 65534 and the reserved-boundary 65535 in UINT32");
    require(arcmesh::validateGlb(outcome.path).ok, "split across 65535: candidate validates");
}

void testSlivers()
{
    Fixture fixture = makePreserveFixture(
        {// Representable sliver at the origin: packed height 1e-3 stays nonzero.
         {{0.0, 0.0, 0.0}, {0.0, 0.0, 1.0}, 0.0f},
         {{2.0, 0.0, 0.0}, {0.0, 0.0, 1.0}, 0.0f},
         {{1.0, 1.0e-3, 0.0}, {0.0, 0.0, 1.0}, 0.0f},
         // Collapsed at float32: 3 + 6e-13 rounds to 3.0f, so the packed face is degenerate.
         {{12.0, 3.0, 0.0}, {0.0, 0.0, -1.0}, 0.0f},
         {{14.0, 3.0, 0.0}, {0.0, 0.0, -1.0}, 0.0f},
         {{13.0, 3.0 + 6.0e-13, 0.0}, {0.0, 0.0, -1.0}, 0.0f},
         // Far collapsed: 150000.0025 rounds to 150000.0f at float32 spacing there.
         {{250000.0, 150000.0, 0.0}, {0.0, 0.0, -1.0}, 0.0f},
         {{250002.0, 150000.0, 0.0}, {0.0, 0.0, -1.0}, 0.0f},
         {{250001.0, 150000.0 + 2.5e-3, 0.0}, {0.0, 0.0, -1.0}, 0.0f}},
        {{{0, 1, 2}, {3, 4, 5}, {6, 7, 8}}});
    const ExportOutcome outcome = exportFixture(fixture, "preserve", "slivers");
    require(outcome.ok, "slivers: export succeeds");
    const arcmesh::GlbGeometry geometry = arcmesh::readGlbGeometry(outcome.path);
    require(geometry.positions.size() == 9, "slivers: representable passes and collapsed faces stay untouched");
    require(indicesEqualSlot(geometry, 0, {0, 1, 2}) && indicesEqualSlot(geometry, 1, {3, 4, 5}) &&
                indicesEqualSlot(geometry, 2, {6, 7, 8}),
            "slivers: all indices unchanged (no epsilon tuning)");
    require(arcmesh::validateGlb(outcome.path).ok, "slivers: candidate validates (degenerate faces skipped)");
}

void setAreaWeightedNormals(arcmesh::Mesh& mesh)
{
    std::vector<arcmesh::Vec3> sums(mesh.vertices.size(), arcmesh::Vec3{0.0, 0.0, 0.0});
    for (const auto& tri : mesh.triangles) {
        const arcmesh::Vec3& a = mesh.vertices[tri[0]].position;
        const arcmesh::Vec3& b = mesh.vertices[tri[1]].position;
        const arcmesh::Vec3& c = mesh.vertices[tri[2]].position;
        const arcmesh::Vec3 face = arcmesh::cross(b - a, c - a);
        for (const std::uint32_t corner : tri) {
            sums[corner] = sums[corner] + face;
        }
    }
    for (std::size_t i = 0; i < mesh.vertices.size(); ++i) {
        const double length = arcmesh::norm(sums[i]);
        if (length > 0.0) {
            mesh.vertices[i].normal = sums[i] / length;
        }
    }
}

Fixture makeWatertightFixture()
{
    Fixture fixture;
    arcmesh::Mesh& mesh = fixture.mesh;
    const double s = 1.5;
    const arcmesh::Vec3 corners[8] = {{-s, -s, -s}, {s, -s, -s}, {s, s, -s}, {-s, s, -s},
                                      {-s, -s, s}, {s, -s, s}, {s, s, s}, {-s, s, s}};
    const double inv = 1.0 / std::sqrt(3.0);
    for (const arcmesh::Vec3& p : corners) {
        const double signX = p.x < 0.0 ? -1.0 : 1.0;
        const double signY = p.y < 0.0 ? -1.0 : 1.0;
        const double signZ = p.z < 0.0 ? -1.0 : 1.0;
        mesh.vertices.push_back({p, {signX * inv, signY * inv, signZ * inv}, 0.0f});
    }
    const std::uint32_t cubeFaces[10][3] = {{0, 2, 1}, {0, 3, 2}, {0, 1, 5}, {0, 5, 4}, {1, 2, 6},
                                            {1, 6, 5}, {2, 3, 7}, {2, 7, 6}, {3, 0, 4}, {3, 4, 7}};
    for (const auto& face : cubeFaces) {
        mesh.triangles.push_back({face[0], face[1], face[2]});
    }

    // Closed embedded bipyramid from the W93 design: one top face fails the sum
    // predicate after orientation's area-weighted normals, giving exactly one split.
    const std::uint32_t base = static_cast<std::uint32_t>(mesh.vertices.size());
    constexpr double pi = 3.14159265358979323846;
    std::array<std::uint32_t, 5> ring{};
    for (std::uint32_t i = 0; i < 5; ++i) {
        const double angle = 2.0 * pi * static_cast<double>(i) / 5.0;
        ring[i] = base + i;
        mesh.vertices.push_back(
            {{30.0 + std::cos(angle), std::sin(angle), 0.0}, {0.0, 0.0, 1.0}, 0.0f});
    }
    const std::uint32_t top = base + 5;
    const std::uint32_t bottom = base + 6;
    mesh.vertices.push_back({{27.5, 0.0, 0.3}, {0.0, 0.0, 1.0}, 0.0f});
    mesh.vertices.push_back({{30.0, 0.0, -12.0}, {0.0, 0.0, -1.0}, 0.0f});
    for (std::uint32_t i = 0; i < 5; ++i) {
        mesh.triangles.push_back({top, ring[i], ring[(i + 1) % 5]});
    }
    for (std::uint32_t i = 0; i < 5; ++i) {
        mesh.triangles.push_back({bottom, ring[(i + 1) % 5], ring[i]});
    }
    setAreaWeightedNormals(mesh);

    fixture.layout.width = 4;
    fixture.layout.height = 4;
    fixture.layout.requestedAtlasSize = 4;
    fixture.layout.vertices.reserve(mesh.vertices.size());
    for (std::size_t i = 0; i < mesh.vertices.size(); ++i) {
        const auto column = static_cast<std::uint32_t>(i % 4);
        const auto row = static_cast<std::uint32_t>((i / 4) % 4);
        fixture.layout.vertices.push_back(arcmesh::AtlasVertex{
            static_cast<std::uint32_t>(i),
            arcmesh::Uv{(static_cast<float>(column) + 0.5f) / 4.0f,
                        (static_cast<float>(row) + 0.5f) / 4.0f}});
    }
    fixture.layout.triangles = mesh.triangles;
    fixture.layout.triangleArea.assign(mesh.triangles.size(), 0.5f);
    fixture.layout.chartTriangles.resize(mesh.triangles.size());
    std::iota(fixture.layout.chartTriangles.begin(), fixture.layout.chartTriangles.end(), 0u);
    fixture.layout.sourceChart.assign(mesh.triangles.size(), 0u);
    fixture.texture = makeTexture(4, 4);
    return fixture;
}

void testWatertightFillWithSplit()
{
    Fixture fixture = makeWatertightFixture();
    const ExportOutcome outcome = exportFixture(fixture, "watertight", "watertight_split_fill");
    require(outcome.ok, "watertight split fill: export succeeds (" + outcome.message + ")");
    require(outcome.result.fill.inferredFaces == 2 && outcome.result.report.inferredFaces == 2,
            "watertight split fill: nonzero inferred fill remains 2 faces");
    std::size_t inferredOnes = 0;
    for (const std::uint8_t flag : outcome.result.fill.inferred) {
        inferredOnes += flag == 0 ? 0 : 1;
    }
    require(inferredOnes == 2 && outcome.result.fill.inferred.size() == 22,
            "watertight split fill: fill provenance flags intact (2 of 22)");
    require(outcome.result.report.vertices == 16,
            "watertight split fill: exactly one observed split vertex appended to prim0");
    require(outcome.result.orientation.mesh.vertices.size() == 15 &&
                outcome.result.fill.mesh.vertices.size() == 15,
            "watertight split fill: orientation and fill provenance meshes stay at 15 vertices");
    const arcmesh::GlbValidation validation = arcmesh::validateGlb(outcome.path);
    require(validation.ok && validation.hasFillPrimitive && validation.fillTriangles == 2,
            "watertight split fill: validator sees the labelled 2-triangle fill primitive");
    const arcmesh::GlbGeometry geometry = arcmesh::readGlbGeometry(outcome.path);
    require(geometry.positions.size() == 16 && geometry.indices.size() == 60,
            "watertight split fill: prim0 has 16 vertices and 20 observed triangles");
}

void testMalformedData()
{
    {
        Fixture fixture = makePreserveFixture(
            {{{0.0, 0.0, 0.0}, {0.0, 0.0, 1.0}, 0.0f},
             {{1.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, 0.0f},
             {{0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}, 0.0f}},
            {{{0, 1, 2}}});
        expectThrowContains(fixture, "malformed_zero_normal", "zero-length normal");
    }
    {
        Fixture fixture = makePreserveFixture(
            {{{0.0, 0.0, 0.0}, {0.0, 0.0, -1.0}, 0.0f},
             {{1.0, 0.0, 0.0}, {0.0, 0.0, -1.0}, 0.0f},
             {{0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}, 0.0f}},
            {{{0, 1, 2}}});
        fixture.layout.vertices.push_back(arcmesh::AtlasVertex{3u, arcmesh::Uv{0.25f, 0.25f}});
        expectThrowContains(fixture, "malformed_source_oob_not_laundered",
                            "references source vertex 3 of 3");
    }
    {
        Fixture fixture = makePreserveFixture(
            {{{0.0, 0.0, 0.0}, {0.0, 0.0, -1.0}, 0.0f},
             {{1.0, 0.0, 0.0}, {0.0, 0.0, -1.0}, 0.0f},
             {{0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}, 0.0f}},
            {{{0, 1, 2}, {0, 3, 2}}});
        expectThrowContains(fixture, "malformed_triangle_oob_not_laundered",
                            "Atlas triangle index is out of range");
    }
    {
        Fixture fixture = makePreserveFixture(
            {{{0.0, 0.0, 0.0}, {0.0, 0.0, 1.0}, 0.0f},
             {{1.0, 0.0, 0.0}, {0.0, 0.0, 1.0}, 0.0f},
             {{0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}, 0.0f}},
            {{{0, 1, 2}}});
        fixture.layout.vertices[2].uv.u = 1.5f;
        expectThrowContains(fixture, "malformed_uv_oob", "UV outside [0, 1]");
    }
    {
        Fixture fixture = makePreserveFixture(
            {{{0.0, 0.0, 0.0}, {0.0, 0.0, 1.0}, 0.0f},
             {{std::numeric_limits<double>::infinity(), 0.0, 0.0}, {0.0, 0.0, 1.0}, 0.0f},
             {{0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}, 0.0f}},
            {{{0, 1, 2}}});
        expectThrowContains(fixture, "malformed_nonfinite_position", "is not finite");
    }
}

// W96 capacity preflight: the production helper lives in surface_export.cpp
// under detail (no public header knob is added for tests, so the prototype is
// declared here). The cases pin the subtraction-safe boundary arithmetic at
// the uint32 limit without allocating billions of vertices: final counts may
// reach UINT32_MAX exactly (last assigned index UINT32_MAX-1) but never past
// it, and a base count already past the limit never fits.

} // namespace

namespace arcmesh::app::surface::detail {
[[nodiscard]] bool splitCapacityFits(std::size_t meshVertexCount, std::size_t atlasVertexCount,
                                     std::size_t splitCount);
[[nodiscard]] arcmesh::app::surface::ExportResult exportGlbCheckedWithLimit(
    const arcmesh::Mesh& mesh, const arcmesh::AtlasLayout& layout,
    const arcmesh::Texture& texture, const arcmesh::app::surface::GlbRequest& request,
    std::size_t vertexLimit);
[[nodiscard]] arcmesh::GlbReport exportGlbWithLimit(
    const arcmesh::Mesh& mesh, const arcmesh::AtlasLayout& layout,
    const arcmesh::Texture& texture, const arcmesh::app::surface::GlbRequest& request,
    std::size_t vertexLimit);
} // namespace arcmesh::app::surface::detail

namespace {

void testSplitCapacityArithmetic()
{
    constexpr std::size_t limit = std::numeric_limits<std::uint32_t>::max();
    using arcmesh::app::surface::detail::splitCapacityFits;
    require(splitCapacityFits(0, 0, 0), "capacity: empty base with no splits fits");
    require(splitCapacityFits(3, 3, 2), "capacity: small base with two splits fits");
    require(splitCapacityFits(limit, limit, 0), "capacity: base exactly at the limit with no splits fits");
    require(!splitCapacityFits(limit, limit, 1), "capacity: one split past the limit on both sides refused");
    require(!splitCapacityFits(limit, 0, 1), "capacity: mesh side alone past the limit refused");
    require(!splitCapacityFits(0, limit, 1), "capacity: atlas side alone past the limit refused");
    require(splitCapacityFits(limit - 1, limit - 1, 1),
            "capacity: final count exactly UINT32_MAX fits (last index UINT32_MAX-1)");
    require(!splitCapacityFits(limit - 1, limit - 1, 2),
            "capacity: final count UINT32_MAX+1 refused");
    require(splitCapacityFits(limit - 2, limit - 1, 1),
            "capacity: asymmetric bases both within their remaining room fit");
    require(!splitCapacityFits(limit - 2, limit, 1),
            "capacity: asymmetric atlas side with no room refused");
    require(splitCapacityFits(limit - 3, 0, 3), "capacity: three splits exactly filling the mesh side fit");
    require(!splitCapacityFits(limit - 3, 0, 4), "capacity: four splits overfilling the mesh side refused");
    require(!splitCapacityFits(limit + 1, 0, 0),
            "capacity: base already past the limit never fits (subtraction-safe)");
    require(!splitCapacityFits(0, limit + 1, 0),
            "capacity: atlas base already past the limit never fits (subtraction-safe)");
}

void writeSentinel(const std::filesystem::path& path)
{
    std::ofstream out(path, std::ios::binary);
    out << "W97-SENTINEL";
}

// Majority-only fixture (dots -0.1, -0.1, +1): 3 base vertices, exactly 2
// splits, final count 5. A reduced vertex limit of 4 therefore refuses and
// a limit of 5 fits exactly -- no giant allocation is needed.
Fixture makeTwoSplitFixture()
{
    return makePreserveFixture(
        {{{0.0, 0.0, 0.0}, normalWithDotZ(-0.1), 0.0f},
         {{1.0, 0.0, 0.0}, normalWithDotZ(-0.1), 0.0f},
         {{0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}, 0.0f}},
        {{{0, 1, 2}}});
}

void testWrapperCapacityRefusal()
{
    using arcmesh::app::surface::detail::exportGlbCheckedWithLimit;
    using arcmesh::app::surface::detail::exportGlbWithLimit;
    Fixture fixture = makeTwoSplitFixture();

    // Checked seam at reduced limit 4: refusal as data, output absent.
    const std::filesystem::path checkedPath = scratchRoot() / "w97_capacity_checked.glb";
    std::filesystem::remove(checkedPath);
    arcmesh::app::surface::GlbRequest request;
    request.output = checkedPath;
    request.metricScale = false;
    request.exportPolicy = "preserve";
    const arcmesh::app::surface::ExportResult checked =
        exportGlbCheckedWithLimit(fixture.mesh, fixture.layout, fixture.texture, request, 4);
    require(!checked.ok, "w97 capacity: checked seam refuses past reduced limit 4");
    require(checked.refusal.find("needs 2 appended vertices") != std::string::npos &&
                checked.refusal.find("exceeding the uint32 vertex limit") != std::string::npos &&
                checked.refusal.find("limit 4") != std::string::npos &&
                checked.refusal.find("export refused before writing") != std::string::npos,
            "w97 capacity: checked refusal is the actionable capacity reason (got '" +
                checked.refusal + "')");
    require(!std::filesystem::exists(checkedPath),
            "w97 capacity: checked refusal leaves output absent");

    // Actual wrapper implementation (production exportGlb delegates here with
    // the uint32 limit) at reduced limit 4: the same refusal must surface as
    // an exception, never as a success report, and a pre-existing output
    // must stay byte-identical. Policy "watertight" in the request also pins
    // that the wrapper seam still forces preserve before the refusal.
    const std::filesystem::path sentinelPath = scratchRoot() / "w97_capacity_sentinel.glb";
    writeSentinel(sentinelPath);
    arcmesh::app::surface::GlbRequest wrapperRequest;
    wrapperRequest.output = sentinelPath;
    wrapperRequest.metricScale = false;
    wrapperRequest.exportPolicy = "watertight";
    bool threw = false;
    std::string message;
    try {
        (void)exportGlbWithLimit(fixture.mesh, fixture.layout, fixture.texture, wrapperRequest, 4);
    } catch (const std::exception& error) {
        threw = true;
        message = error.what();
    }
    require(threw, "w97 capacity: wrapper throws on checked refusal (no success report)");
    require(message == checked.refusal,
            "w97 capacity: wrapper exception carries the original checked refusal verbatim");
    require(readFileBytes(sentinelPath) == "W97-SENTINEL",
            "w97 capacity: sentinel byte-identical after wrapper refusal");

    // Absent output stays absent through the wrapper refusal.
    const std::filesystem::path absentPath = scratchRoot() / "w97_capacity_absent.glb";
    std::filesystem::remove(absentPath);
    wrapperRequest.output = absentPath;
    threw = false;
    try {
        (void)exportGlbWithLimit(fixture.mesh, fixture.layout, fixture.texture, wrapperRequest, 4);
    } catch (const std::exception&) {
        threw = true;
    }
    require(threw, "w97 capacity: wrapper refusal propagates with absent output too");
    require(!std::filesystem::exists(absentPath), "w97 capacity: absent output stays absent");

    // Boundary the other way: reduced limit 5 exactly fits 3 + 2 splits.
    const std::filesystem::path fitsPath = scratchRoot() / "w97_capacity_fits.glb";
    std::filesystem::remove(fitsPath);
    request.output = fitsPath;
    const arcmesh::app::surface::ExportResult fits =
        exportGlbCheckedWithLimit(fixture.mesh, fixture.layout, fixture.texture, request, 5);
    require(fits.ok, "w97 capacity: limit exactly fitting the final count succeeds");
    require(std::filesystem::exists(fitsPath) &&
                arcmesh::readGlbGeometry(fitsPath).positions.size() == 5,
            "w97 capacity: fitting-limit export writes both split vertices");
}

void testWrapperSuccessParityAndPropagation()
{
    Fixture fixture = makeTwoSplitFixture();

    // Production checked preserve vs production wrapper at the real uint32
    // limit: identical report and byte-identical file. The wrapper request
    // carries a bogus policy, pinning that exportGlb still forces preserve;
    // the checked entry point still rejects a bogus policy by exception.
    const std::filesystem::path checkedPath = scratchRoot() / "w97_parity_checked.glb";
    arcmesh::app::surface::GlbRequest checkedRequest;
    checkedRequest.output = checkedPath;
    checkedRequest.metricScale = false;
    checkedRequest.exportPolicy = "preserve";
    const arcmesh::app::surface::ExportResult checked = arcmesh::app::surface::exportGlbChecked(
        fixture.mesh, fixture.layout, fixture.texture, checkedRequest);
    require(checked.ok, "w97 parity: checked preserve succeeds at the production limit");

    const std::filesystem::path wrapperPath = scratchRoot() / "w97_parity_wrapper.glb";
    arcmesh::app::surface::GlbRequest wrapperRequest;
    wrapperRequest.output = wrapperPath;
    wrapperRequest.metricScale = false;
    wrapperRequest.exportPolicy = "bogus-w97";
    const arcmesh::GlbReport report =
        arcmesh::app::surface::exportGlb(fixture.mesh, fixture.layout, fixture.texture, wrapperRequest);
    require(report.bytes == checked.report.bytes && report.vertices == checked.report.vertices &&
                report.triangles == checked.report.triangles &&
                report.pngBytes == checked.report.pngBytes &&
                report.indicesUint16 == checked.report.indicesUint16,
            "w97 parity: wrapper report matches checked preserve report");
    require(readFileBytes(checkedPath) == readFileBytes(wrapperPath),
            "w97 parity: wrapper file byte-identical to checked preserve file (forced preserve)");
    require(arcmesh::validateGlb(wrapperPath).ok, "w97 parity: wrapper output validates");

    bool policyThrew = false;
    try {
        arcmesh::app::surface::GlbRequest bogus = checkedRequest;
        bogus.exportPolicy = "bogus-w97";
        (void)arcmesh::app::surface::exportGlbChecked(fixture.mesh, fixture.layout,
                                                      fixture.texture, bogus);
    } catch (const std::exception& error) {
        policyThrew = std::string(error.what()).find("export policy must be") != std::string::npos;
    }
    require(policyThrew, "w97 parity: checked entry point still rejects a bogus policy");

    // Pre-existing writer exception propagation through the actual wrapper:
    // a zero-length normal still throws its original reason and leaves a
    // pre-existing output byte-identical (no partial success report).
    Fixture bad = makePreserveFixture(
        {{{0.0, 0.0, 0.0}, {0.0, 0.0, 1.0}, 0.0f},
         {{1.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, 0.0f},
         {{0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}, 0.0f}},
        {{{0, 1, 2}}});
    const std::filesystem::path badPath = scratchRoot() / "w97_wrapper_bad_normal.glb";
    writeSentinel(badPath);
    arcmesh::app::surface::GlbRequest badRequest;
    badRequest.output = badPath;
    badRequest.metricScale = false;
    badRequest.exportPolicy = "preserve";
    bool threw = false;
    std::string message;
    try {
        (void)arcmesh::app::surface::exportGlb(bad.mesh, bad.layout, bad.texture, badRequest);
    } catch (const std::exception& error) {
        threw = true;
        message = error.what();
    }
    require(threw && message.find("zero-length normal") != std::string::npos,
            "w97 propagation: writer exception propagates through wrapper (got '" + message + "')");
    require(readFileBytes(badPath) == "W97-SENTINEL",
            "w97 propagation: sentinel byte-identical after writer exception");
}

} // namespace

int main()
{
    try {
        testMajorityOnly();
        testSumOnly();
        testPassingOneNegativeAndNoopParity();
        testBothFailAfter64();
        testSplitAcross65535();
        testSlivers();
        testWatertightFillWithSplit();
        testMalformedData();
        testSplitCapacityArithmetic();
        testWrapperCapacityRefusal();
        testWrapperSuccessParityAndPropagation();
    } catch (const std::exception& error) {
        std::cout << "FAIL unexpected exception: " << error.what() << '\n';
        return 1;
    }
    std::cout << (g_failures == 0 ? "ALL PASS" : "FAILURES") << " failures=" << g_failures << '\n';
    return g_failures == 0 ? 0 : 1;
}
