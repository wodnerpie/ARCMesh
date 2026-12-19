// Tests for buildAtlasCompact: the one-call canvas search must produce the byte-exact
// layout the pre-split code produced by probing with the one-shot buildAtlas per side
// (initial pack at the requested side, bisection over [kCompactSearchMinimumSide, width]
// on "still holds >= kCompactSearchDensityFactor of the requested density", final pack at
// the smallest fitting side). The oracle below is that old probe sequence, run through the
// public one-shot buildAtlas, so the test pins the compact path to the one-shot path.

#include "geometry/atlas.h"
#include "geometry/marching_cubes.h"

#include <cmath>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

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

arcmesh::Mesh boxMesh()
{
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

// A subdivided icosphere with deterministic radial noise, so charting has real work to do.
arcmesh::Mesh sphereMesh()
{
    const double t = (1.0 + std::sqrt(5.0)) / 2.0;
    std::vector<arcmesh::Vec3> verts = {{-1, t, 0}, {1, t, 0}, {-1, -t, 0}, {1, -t, 0},
                                        {0, -1, t}, {0, 1, t}, {0, -1, -t}, {0, 1, -t},
                                        {t, 0, -1}, {t, 0, 1}, {-t, 0, -1}, {-t, 0, 1}};
    std::vector<std::array<std::uint32_t, 3>> tris = {
        {0, 11, 5}, {0, 5, 1}, {0, 1, 7}, {0, 7, 10}, {0, 10, 11}, {1, 5, 9}, {5, 11, 4},
        {11, 10, 2}, {10, 7, 6}, {7, 1, 8}, {3, 9, 4}, {3, 4, 2}, {3, 2, 6}, {3, 6, 8},
        {3, 8, 9}, {4, 9, 5}, {2, 4, 11}, {6, 2, 10}, {8, 6, 7}, {9, 8, 1}};
    for (int level = 0; level < 3; ++level) {
        std::vector<std::array<std::uint32_t, 3>> next;
        for (const auto& tri : tris) {
            const std::uint32_t a = tri[0], b = tri[1], c = tri[2];
            const std::uint32_t ab = static_cast<std::uint32_t>(verts.size());
            verts.push_back({(verts[a].x + verts[b].x) / 2, (verts[a].y + verts[b].y) / 2,
                             (verts[a].z + verts[b].z) / 2});
            const std::uint32_t bc = static_cast<std::uint32_t>(verts.size());
            verts.push_back({(verts[b].x + verts[c].x) / 2, (verts[b].y + verts[c].y) / 2,
                             (verts[b].z + verts[c].z) / 2});
            const std::uint32_t ca = static_cast<std::uint32_t>(verts.size());
            verts.push_back({(verts[c].x + verts[a].x) / 2, (verts[c].y + verts[a].y) / 2,
                             (verts[c].z + verts[a].z) / 2});
            next.push_back({a, ab, ca});
            next.push_back({b, bc, ab});
            next.push_back({c, ca, bc});
            next.push_back({ab, bc, ca});
        }
        tris = std::move(next);
    }
    arcmesh::Mesh mesh;
    for (const arcmesh::Vec3& v : verts) {
        const double n = std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
        const double r = 0.5 * (1.0 + 0.12 * std::sin(5.0 * v.x) * std::sin(4.0 * v.y) *
                                       std::sin(6.0 * v.z));
        const arcmesh::Vec3 p{v.x / n * r, v.y / n * r, v.z / n * r};
        mesh.vertices.push_back({p, arcmesh::Vec3{0, 0, 1}, 1.0f});
    }
    mesh.triangles = std::move(tris);
    return mesh;
}

bool sameBits(double a, double b)
{
    std::uint64_t x = 0, y = 0;
    std::memcpy(&x, &a, 8);
    std::memcpy(&y, &b, 8);
    return x == y;
}

bool sameBits(float a, float b)
{
    std::uint32_t x = 0, y = 0;
    std::memcpy(&x, &a, 4);
    std::memcpy(&y, &b, 4);
    return x == y;
}

// Full-field comparison: every scalar bitwise, every vector elementwise, the whole
// AtlasChartingStats included.
bool sameLayout(const arcmesh::AtlasLayout& a, const arcmesh::AtlasLayout& b, std::string& diff)
{
    const auto fail = [&diff](const std::string& what) {
        diff = what;
        return false;
    };
    if (a.width != b.width || a.height != b.height || a.requestedAtlasSize != b.requestedAtlasSize ||
        a.gutter != b.gutter || !sameBits(a.texelsPerUnit, b.texelsPerUnit) ||
        !sameBits(a.coverage, b.coverage) ||
        !sameBits(a.maxDistortion, b.maxDistortion) ||
        !sameBits(a.meanDistortion, b.meanDistortion) || a.flippedTriangles != b.flippedTriangles ||
        a.duplicateVertices != b.duplicateVertices) {
        return fail("scalars");
    }
    if (a.vertices.size() != b.vertices.size()) {
        return fail("vertex count");
    }
    for (std::size_t i = 0; i < a.vertices.size(); ++i) {
        if (a.vertices[i].sourceVertex != b.vertices[i].sourceVertex ||
            !sameBits(a.vertices[i].uv.u, b.vertices[i].uv.u) ||
            !sameBits(a.vertices[i].uv.v, b.vertices[i].uv.v)) {
            return fail("vertex " + std::to_string(i));
        }
    }
    if (a.triangles != b.triangles) {
        return fail("triangles");
    }
    if (a.triangleArea.size() != b.triangleArea.size()) {
        return fail("triangleArea count");
    }
    for (std::size_t i = 0; i < a.triangleArea.size(); ++i) {
        if (!sameBits(a.triangleArea[i], b.triangleArea[i])) {
            return fail("triangleArea " + std::to_string(i));
        }
    }
    if (a.chartTriangles != b.chartTriangles || a.sourceChart != b.sourceChart) {
        return fail("chart triangle mapping");
    }
    if (a.charts.size() != b.charts.size()) {
        return fail("chart count");
    }
    for (std::size_t i = 0; i < a.charts.size(); ++i) {
        const arcmesh::AtlasChart& x = a.charts[i];
        const arcmesh::AtlasChart& y = b.charts[i];
        if (x.firstTriangle != y.firstTriangle || x.triangleCount != y.triangleCount ||
            x.rect != y.rect || !sameBits(x.seedNormal.x, y.seedNormal.x) ||
            !sameBits(x.seedNormal.y, y.seedNormal.y) ||
            !sameBits(x.seedNormal.z, y.seedNormal.z) || !sameBits(x.worldArea, y.worldArea) ||
            !sameBits(x.texelArea, y.texelArea) || !sameBits(x.distortion, y.distortion)) {
            return fail("chart " + std::to_string(i));
        }
    }
    const arcmesh::AtlasChartingStats& s = a.charting;
    const arcmesh::AtlasChartingStats& t = b.charting;
    if (s.charts != t.charts || s.grown != t.grown || s.coneRefusals != t.coneRefusals ||
        s.takenRefusals != t.takenRefusals || s.nonManifoldEdges != t.nonManifoldEdges ||
        s.coneSplits != t.coneSplits || s.distortionSplits != t.distortionSplits ||
        s.inversionSplits != t.inversionSplits || s.topologySplits != t.topologySplits ||
        s.merged != t.merged || s.mergeRefusals != t.mergeRefusals || s.grouped != t.grouped ||
        !sameBits(s.coneDegrees, t.coneDegrees) || s.maxChartTriangles != t.maxChartTriangles ||
        !sameBits(s.meanChartTriangles, t.meanChartTriangles) || s.histogram != t.histogram ||
        s.seamEdges != t.seamEdges || s.seamVertices != t.seamVertices ||
        s.subTexelTriangles != t.subTexelTriangles || s.degenerateTriangles != t.degenerateTriangles) {
        return fail("charting stats");
    }
    return true;
}

// The pre-split canvas search, run through the one-shot buildAtlas per probed side.
arcmesh::AtlasLayout oracleBisection(const arcmesh::Mesh& mesh, arcmesh::AtlasOptions options)
{
    const double wanted = options.texelsPerUnit;
    arcmesh::AtlasLayout layout = arcmesh::buildAtlas(mesh, options);
    if (layout.width > arcmesh::kCompactSearchMinimumSide && wanted > 0.0) {
        std::uint32_t tooSmall = arcmesh::kCompactSearchMinimumSide;
        std::uint32_t fits = layout.width;
        while (tooSmall + 1 < fits) {
            const auto middle = tooSmall + (fits - tooSmall) / 2;
            options.targetAtlasSize = middle;
            const arcmesh::AtlasLayout probe = arcmesh::buildAtlas(mesh, options);
            if (probe.texelsPerUnit >= arcmesh::kCompactSearchDensityFactor * wanted) {
                fits = middle;
            } else {
                tooSmall = middle;
            }
        }
        if (fits < layout.width) {
            options.targetAtlasSize = fits;
            layout = arcmesh::buildAtlas(mesh, options);
        }
    }
    return layout;
}

void testCompactMatchesOracle(const arcmesh::Mesh& mesh, const std::string& meshName,
                              std::uint32_t atlas, std::uint32_t gutter, double texelsPerUnit)
{
    arcmesh::AtlasOptions options;
    options.targetAtlasSize = atlas;
    options.gutter = gutter;
    options.texelsPerUnit = texelsPerUnit;
    const arcmesh::AtlasLayout oracle = oracleBisection(mesh, options);
    const arcmesh::AtlasLayout compact = arcmesh::buildAtlasCompact(mesh, options);
    std::string diff;
    const std::string what = meshName + " atlas=" + std::to_string(atlas) +
                             " gutter=" + std::to_string(gutter) +
                             " tpu=" + std::to_string(texelsPerUnit);
    require(sameLayout(oracle, compact, diff),
            what + " compact == one-shot bisection oracle" + (diff.empty() ? "" : " (" + diff + ")"));
    std::string error;
    require(arcmesh::validateAtlas(compact, &error), what + " compact layout validates");
    // The one-shot path is unchanged: packing the chosen side one-shot must equal compact.
    arcmesh::AtlasOptions finalOptions = options;
    finalOptions.targetAtlasSize = compact.requestedAtlasSize;
    require(sameLayout(arcmesh::buildAtlas(mesh, finalOptions), compact, diff),
            what + " one-shot buildAtlas at the chosen side agrees" +
                (diff.empty() ? "" : " (" + diff + ")"));
}

} // namespace

int main()
{
    const arcmesh::Mesh box = boxMesh();
    const arcmesh::Mesh sphere = sphereMesh();
    const struct {
        std::uint32_t atlas;
        std::uint32_t gutter;
        double tpu;
    } cases[] = {
        {2048, 4, 200.0},
        {512, 2, 372.90473946300006},
        {2048, 4, 0.0},   // derived density: no bisection, climb loop inside the packer
        {256, 8, 50.0},
        {1024, 16, 1.0},  // minimum density: shrink loop under pressure
        {64, 4, 200.0},   // minimum side: no room to bisect
    };
    for (const auto& c : cases) {
        testCompactMatchesOracle(box, "box", c.atlas, c.gutter, c.tpu);
        testCompactMatchesOracle(sphere, "sphere", c.atlas, c.gutter, c.tpu);
    }
    if (g_failures != 0) {
        std::cerr << g_failures << " atlas compact test(s) failed." << std::endl;
        return 1;
    }
    std::cout << "All atlas compact tests passed." << std::endl;
    return 0;
}
