// W104 probe: paired production-baseline vs overlay-candidate atlas
// experiment. One source file, two executables (w104_probe_base linked with
// the production atlas.cpp, w104_probe_cand with the W104 overlay
// atlas.cpp); every other TU is production in both. Production calls are
// unmodified: buildAtlas / buildAtlasCompact / validateAtlas / readPly /
// bakeTexture / evaluateTexture / measureViewVisibility.
//
// Modes:
//   controls <out.json>
//     Hand-built layouts passed to validateAtlas (clean touches and shared
//     edges, identical / nested / crossing / sub-texel overlaps, a
//     vertex-on-edge degenerate overlap, repeated vertices, malformed
//     layouts, separated charts, plus deterministic random layouts the
//     Python Fraction oracle adjudicates), synthetic meshes through
//     buildAtlas (flat grid, wrapped-cylinder fold, closed smooth sphere,
//     non-manifold fan, degenerate mesh, two separated patches, one large
//     planar chart), and visibility-positive bake controls (an uncorrupted
//     bake must leak 0; corrupting the chosen source to a back-facing view
//     or to -1 must leak on every observed texel).
//   atlas <ply> <out.json> <target> <minChartTriangles> <texelsPerUnit> <maxAngleDeg>
//     buildAtlasCompact from a retained development PLY; layout exported
//     for the independent Python overlap oracle and stage tracing.
//   bake <ply> <out.json> <target>
//     Paired real run: buildAtlasCompact (derived density, gutter 4),
//     bake from 18 fresh procedural cameras (16 azimuth at 25 deg elevation
//     + 2 near-polar, distance 3.2x bounding radius, 256x256, procedural
//     gradient RGB, depthMap=nullptr, default BakeOptions), then
//     evaluateTexture and measureViewVisibility at stride 1.

#include "geometry/atlas.h"
#include "geometry/bake.h"
#include "geometry/camera.h"
#include "geometry/math.h"
#include "geometry/marching_cubes.h"
#include "geometry/metrics.h"
#include "geometry/ply.h"
#include "geometry/se3.h"
#include "geometry/sweep.h"
#include "geometry/texture.h"
#include "image/linear_image.h"
#include "image/pyramid.h"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <psapi.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace arcmesh;

std::string fmt(double value)
{
    if (!std::isfinite(value)) {
        return "null";
    }
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%.17g", value);
    return buffer;
}

std::string q(const std::string& text)
{
    std::string out = "\"";
    for (const char c : text) {
        if (c == '"' || c == '\\') {
            out += '\\';
        }
        out += c;
    }
    out += '"';
    return out;
}

double peakRssMb()
{
    PROCESS_MEMORY_COUNTERS counters{};
    counters.cb = sizeof(counters);
    if (!GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters))) {
        return -1.0;
    }
    return static_cast<double>(counters.PeakWorkingSetSize) / (1024.0 * 1024.0);
}

double millis(std::chrono::steady_clock::time_point start,
              std::chrono::steady_clock::time_point end)
{
    return std::chrono::duration<double, std::milli>(end - start).count();
}

// ------------------------------------------------------------------ export

std::string chartingJson(const AtlasChartingStats& s)
{
    std::string out = "{";
    const auto num = [&out](const char* key, std::uint32_t value, bool first) {
        out += (first ? "\"" : ",\"");
        out += key;
        out += "\":";
        out += std::to_string(value);
    };
    num("charts", s.charts, true);
    num("grown", s.grown, false);
    num("coneRefusals", s.coneRefusals, false);
    num("takenRefusals", s.takenRefusals, false);
    num("nonManifoldEdges", s.nonManifoldEdges, false);
    num("coneSplits", s.coneSplits, false);
    num("distortionSplits", s.distortionSplits, false);
    num("inversionSplits", s.inversionSplits, false);
    num("topologySplits", s.topologySplits, false);
    num("merged", s.merged, false);
    num("mergeRefusals", s.mergeRefusals, false);
    num("grouped", s.grouped, false);
    out += ",\"coneDegrees\":" + fmt(s.coneDegrees);
    num("maxChartTriangles", s.maxChartTriangles, false);
    out += ",\"meanChartTriangles\":" + fmt(s.meanChartTriangles);
    out += ",\"histogram\":[";
    for (std::size_t i = 0; i < s.histogram.size(); ++i) {
        out += (i ? "," : "") + std::to_string(s.histogram[i]);
    }
    out += "]";
    num("seamEdges", s.seamEdges, false);
    num("seamVertices", s.seamVertices, false);
    num("subTexelTriangles", s.subTexelTriangles, false);
    num("degenerateTriangles", s.degenerateTriangles, false);
    out += "}";
    return out;
}

std::string layoutJson(const AtlasLayout& layout)
{
    std::string out;
    out.reserve(1 << 20);
    out += "{\"width\":" + std::to_string(layout.width);
    out += ",\"height\":" + std::to_string(layout.height);
    out += ",\"requestedAtlasSize\":" + std::to_string(layout.requestedAtlasSize);
    out += ",\"gutter\":" + std::to_string(layout.gutter);
    out += ",\"texelsPerUnit\":" + fmt(layout.texelsPerUnit);
    out += ",\"coverage\":" + fmt(layout.coverage);
    out += ",\"maxDistortion\":" + fmt(layout.maxDistortion);
    out += ",\"meanDistortion\":" + fmt(layout.meanDistortion);
    out += ",\"flippedTriangles\":" + std::to_string(layout.flippedTriangles);
    out += ",\"duplicateVertices\":" + std::to_string(layout.duplicateVertices);
    out += ",\"vertices\":[";
    for (std::size_t i = 0; i < layout.vertices.size(); ++i) {
        if (i) out += ",";
        const AtlasVertex& v = layout.vertices[i];
        out += "[" + std::to_string(v.sourceVertex) + "," +
               fmt(static_cast<double>(v.uv.u)) + "," + fmt(static_cast<double>(v.uv.v)) + "]";
    }
    out += "],\"triangles\":[";
    for (std::size_t i = 0; i < layout.triangles.size(); ++i) {
        if (i) out += ",";
        const auto& t = layout.triangles[i];
        out += "[" + std::to_string(t[0]) + "," + std::to_string(t[1]) + "," +
               std::to_string(t[2]) + "]";
    }
    out += "],\"chartTriangles\":[";
    for (std::size_t i = 0; i < layout.chartTriangles.size(); ++i) {
        if (i) out += ",";
        out += std::to_string(layout.chartTriangles[i]);
    }
    out += "],\"triangleArea\":[";
    for (std::size_t i = 0; i < layout.triangleArea.size(); ++i) {
        if (i) out += ",";
        out += fmt(static_cast<double>(layout.triangleArea[i]));
    }
    out += "],\"sourceChart\":[";
    for (std::size_t i = 0; i < layout.sourceChart.size(); ++i) {
        if (i) out += ",";
        out += std::to_string(layout.sourceChart[i]);
    }
    out += "],\"charts\":[";
    for (std::size_t i = 0; i < layout.charts.size(); ++i) {
        if (i) out += ",";
        const AtlasChart& c = layout.charts[i];
        out += "{\"firstTriangle\":" + std::to_string(c.firstTriangle);
        out += ",\"triangleCount\":" + std::to_string(c.triangleCount);
        out += ",\"rect\":[" + std::to_string(c.rect[0]) + "," + std::to_string(c.rect[1]) + "," +
               std::to_string(c.rect[2]) + "," + std::to_string(c.rect[3]) + "]";
        out += ",\"worldArea\":" + fmt(c.worldArea);
        out += ",\"texelArea\":" + fmt(c.texelArea);
        out += ",\"distortion\":" + fmt(c.distortion);
        out += "}";
    }
    out += "],\"charting\":" + chartingJson(layout.charting) + "}";
    return out;
}

std::string metricsJson(const TextureMetrics& m)
{
    std::string out = "{";
    out += "\"coverage\":" + fmt(m.coverage);
    out += ",\"coverageFractionOfTexelsInsideTriangles\":" +
           fmt(m.coverageFractionOfTexelsInsideTriangles);
    out += ",\"rectFillFraction\":" + fmt(m.rectFillFraction);
    out += ",\"observedTexels\":" + std::to_string(m.observedTexels);
    out += ",\"triangleTexels\":" + std::to_string(m.triangleTexels);
    out += ",\"rectangleTexels\":" + std::to_string(m.rectangleTexels);
    out += ",\"meanSampleCount\":" + fmt(m.meanSampleCount);
    out += ",\"meanTexelFootprint\":" + fmt(m.meanTexelFootprint);
    out += ",\"chartDistortionMax\":" + fmt(m.chartDistortionMax);
    out += ",\"chartDistortionMean\":" + fmt(m.chartDistortionMean);
    out += ",\"distortionExcludedTriangles\":" + std::to_string(m.distortionExcludedTriangles);
    out += ",\"seamSamples\":" + std::to_string(m.seamSamples);
    out += ",\"seamErrorMean\":" + fmt(m.seamErrorMean);
    out += ",\"seamErrorP95\":" + fmt(m.seamErrorP95);
    out += ",\"seamErrorMax\":" + fmt(m.seamErrorMax);
    out += ",\"leakedTexels\":" + std::to_string(m.leakedTexels);
    out += ",\"leakedTexelsFromOcclusion\":" + std::to_string(m.leakedTexelsFromOcclusion);
    out += ",\"leakageFraction\":" + fmt(m.leakageFraction);
    out += ",\"sharpnessRatio\":" + fmt(m.sharpnessRatio);
    out += ",\"sharpnessPairs\":" + std::to_string(m.sharpnessPairs);
    out += ",\"seconds\":" + fmt(m.seconds);
    out += "}";
    return out;
}

std::string bakeStatsJson(const BakeStats& s)
{
    std::string out = "{";
    out += "\"texels\":" + std::to_string(s.texels);
    out += ",\"validTexels\":" + std::to_string(s.validTexels);
    out += ",\"gutterTexels\":" + std::to_string(s.gutterTexels);
    out += ",\"noViewTexels\":" + std::to_string(s.noViewTexels);
    out += ",\"rejectedFrustum\":" + std::to_string(s.rejectedFrustum);
    out += ",\"rejectedBehindCamera\":" + std::to_string(s.rejectedBehindCamera);
    out += ",\"rejectedBackface\":" + std::to_string(s.rejectedBackface);
    out += ",\"rejectedOccluded\":" + std::to_string(s.rejectedOccluded);
    out += ",\"rejectedDisagreement\":" + std::to_string(s.rejectedDisagreement);
    out += ",\"meanSampleCount\":" + fmt(s.meanSampleCount);
    out += ",\"meanTexelFootprint\":" + fmt(s.meanTexelFootprint);
    out += ",\"seamColourError\":" + fmt(s.seamColourError);
    out += ",\"seamColourErrorBefore\":" + fmt(s.seamColourErrorBefore);
    out += ",\"seamPairs\":" + std::to_string(s.seamPairs);
    out += ",\"seamPairsSkipped\":" + std::to_string(s.seamPairsSkipped);
    out += ",\"seconds\":" + fmt(s.seconds);
    out += "}";
    return out;
}

// ------------------------------------------------------------ hand layouts

struct HandSpec {
    std::string name;
    std::string expectation; // clean | overlap | malformed | oracle
    std::vector<std::pair<double, double>> pool; // texel coordinates
    std::vector<std::array<std::uint32_t, 3>> tris;
    std::vector<std::uint32_t> chartOf; // per tri, non-decreasing
    std::vector<std::array<std::uint32_t, 4>> rects;
};

AtlasLayout buildHand(const HandSpec& spec)
{
    constexpr std::uint32_t kSize = 64;
    AtlasLayout layout;
    layout.width = kSize;
    layout.height = kSize;
    layout.requestedAtlasSize = kSize;
    layout.gutter = 4;
    layout.texelsPerUnit = 1.0;
    for (std::size_t i = 0; i < spec.pool.size(); ++i) {
        AtlasVertex vertex;
        vertex.sourceVertex = static_cast<std::uint32_t>(i);
        vertex.uv = {static_cast<float>(spec.pool[i].first / static_cast<double>(kSize)),
                     static_cast<float>(spec.pool[i].second / static_cast<double>(kSize))};
        layout.vertices.push_back(vertex);
    }
    const auto texel = [&spec](std::uint32_t index, double& x, double& y) {
        const auto& uvFloat =
            static_cast<float>(spec.pool[index].first / 64.0);
        x = static_cast<double>(uvFloat) * 64.0;
        const auto& uvFloatY =
            static_cast<float>(spec.pool[index].second / 64.0);
        y = static_cast<double>(uvFloatY) * 64.0;
    };
    std::vector<double> chartWorldArea(spec.rects.size(), 0.0);
    std::vector<std::uint32_t> chartCount(spec.rects.size(), 0);
    for (std::size_t slot = 0; slot < spec.tris.size(); ++slot) {
        const auto& tri = spec.tris[slot];
        layout.triangles.push_back(tri);
        layout.chartTriangles.push_back(static_cast<std::uint32_t>(slot));
        float area = 0.0f;
        bool usable = tri[0] < spec.pool.size() && tri[1] < spec.pool.size() &&
                      tri[2] < spec.pool.size();
        if (usable) {
            double x0, y0, x1, y1, x2, y2;
            texel(tri[0], x0, y0);
            texel(tri[1], x1, y1);
            texel(tri[2], x2, y2);
            const double signedArea =
                0.5 * ((x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0));
            area = static_cast<float>(std::fabs(signedArea));
        }
        layout.triangleArea.push_back(area);
        const std::uint32_t chart = spec.chartOf[slot];
        chartWorldArea[chart] += static_cast<double>(area);
        ++chartCount[chart];
    }
    layout.sourceChart = spec.chartOf;
    double rectArea = 0.0;
    std::uint32_t first = 0;
    for (std::size_t c = 0; c < spec.rects.size(); ++c) {
        AtlasChart chart;
        chart.firstTriangle = first;
        chart.triangleCount = chartCount[c];
        chart.rect = spec.rects[c];
        chart.worldArea = chartWorldArea[c];
        chart.texelArea = static_cast<double>(spec.rects[c][2]) *
                          static_cast<double>(spec.rects[c][3]);
        chart.distortion = 0.0;
        layout.charts.push_back(chart);
        rectArea += chart.texelArea;
        first += chartCount[c];
    }
    layout.coverage = rectArea / (static_cast<double>(kSize) * kSize);
    layout.maxDistortion = 0.0;
    layout.meanDistortion = 0.0;
    layout.flippedTriangles = 0;
    layout.duplicateVertices = 0;
    AtlasChartingStats& st = layout.charting;
    st.charts = static_cast<std::uint32_t>(spec.rects.size());
    for (std::size_t c = 0; c < spec.rects.size(); ++c) {
        const std::uint32_t count = chartCount[c];
        st.maxChartTriangles = std::max(st.maxChartTriangles, count);
        const int bucket = count == 1   ? 0
                           : count <= 3  ? 1
                           : count <= 7  ? 2
                           : count <= 15 ? 3
                           : count <= 31 ? 4
                           : count <= 63 ? 5
                           : count <= 127 ? 6
                                          : 7;
        ++st.histogram[static_cast<std::size_t>(bucket)];
    }
    st.meanChartTriangles = spec.rects.empty()
                                ? 0.0
                                : static_cast<double>(spec.tris.size()) /
                                      static_cast<double>(spec.rects.size());
    return layout;
}

std::string handCaseJson(const HandSpec& spec)
{
    const AtlasLayout layout = buildHand(spec);
    std::string error;
    const bool valid = validateAtlas(layout, &error);
    return "{\"name\":" + q(spec.name) + ",\"kind\":\"hand\"" +
           ",\"expectation\":" + q(spec.expectation) +
           ",\"validatePass\":" + (valid ? "true" : "false") +
           ",\"validateError\":" + q(error) + ",\"layout\":" + layoutJson(layout) + "}";
}

// ---------------------------------------------------------- synthetic mesh

void addVertex(Mesh& mesh, const Vec3& position, const Vec3& normal)
{
    MeshVertex vertex;
    vertex.position = position;
    vertex.normal = normal;
    mesh.vertices.push_back(vertex);
}

Mesh makeGrid(std::uint32_t nx, std::uint32_t ny, double step, double z)
{
    Mesh mesh;
    for (std::uint32_t j = 0; j <= ny; ++j) {
        for (std::uint32_t i = 0; i <= nx; ++i) {
            addVertex(mesh, {static_cast<double>(i) * step, static_cast<double>(j) * step, z},
                      {0.0, 0.0, 1.0});
        }
    }
    const auto index = [nx](std::uint32_t i, std::uint32_t j) { return j * (nx + 1) + i; };
    for (std::uint32_t j = 0; j < ny; ++j) {
        for (std::uint32_t i = 0; i < nx; ++i) {
            const std::uint32_t a = index(i, j);
            const std::uint32_t b = index(i + 1, j);
            const std::uint32_t c = index(i + 1, j + 1);
            const std::uint32_t d = index(i, j + 1);
            mesh.triangles.push_back({a, b, c});
            mesh.triangles.push_back({a, c, d});
        }
    }
    return mesh;
}

Mesh makeCylinderWrap()
{
    Mesh mesh;
    constexpr std::uint32_t kAround = 48;
    constexpr std::uint32_t kLevels = 6;
    const double total = 270.0 * 3.14159265358979323846 / 180.0;
    for (std::uint32_t j = 0; j <= kLevels; ++j) {
        for (std::uint32_t i = 0; i <= kAround; ++i) {
            const double angle = total * static_cast<double>(i) / kAround;
            const double c = std::cos(angle);
            const double s = std::sin(angle);
            addVertex(mesh, {c, s, static_cast<double>(j) * 0.25}, {c, s, 0.0});
        }
    }
    const auto index = [](std::uint32_t i, std::uint32_t j) { return j * (kAround + 1) + i; };
    for (std::uint32_t j = 0; j < kLevels; ++j) {
        for (std::uint32_t i = 0; i < kAround; ++i) {
            const std::uint32_t a = index(i, j);
            const std::uint32_t b = index(i + 1, j);
            const std::uint32_t c = index(i + 1, j + 1);
            const std::uint32_t d = index(i, j + 1);
            mesh.triangles.push_back({a, b, c});
            mesh.triangles.push_back({a, c, d});
        }
    }
    return mesh;
}

// Helicoid: (r cos t, r sin t, c t) for two full turns. Every triangle's
// geometric normal has a positive z component (the chart plane), successive
// turns project onto the same xy footprint, and normals stay inside a
// narrow cone because only their small horizontal part rotates. A chart
// therefore accepts the whole helicoid while its projection overlaps.
Mesh makeHelicoid()
{
    Mesh mesh;
    constexpr std::uint32_t kTheta = 64;
    constexpr std::uint32_t kRadial = 10;
    const double turns = 4.0 * 3.14159265358979323846;
    const double pitch = 2.0 / turns; // z rises 2 units over two turns
    const auto point = [pitch, turns](std::uint32_t i, std::uint32_t j) {
        const double theta = turns * static_cast<double>(i) / kTheta;
        const double r = 0.3 + 1.0 * static_cast<double>(j) / kRadial;
        return std::pair<Vec3, Vec3>{{r * std::cos(theta), r * std::sin(theta), pitch * theta},
                                     normalized(Vec3{pitch * std::sin(theta),
                                                     -pitch * std::cos(theta), r})};
    };
    for (std::uint32_t i = 0; i <= kTheta; ++i) {
        for (std::uint32_t j = 0; j <= kRadial; ++j) {
            const auto [position, normal] = point(i, j);
            addVertex(mesh, position, normal);
        }
    }
    const auto index = [kRadial](std::uint32_t i, std::uint32_t j) {
        return i * (kRadial + 1) + j;
    };
    const auto addTriOriented = [&mesh, &point](std::uint32_t a, std::uint32_t b,
                                                std::uint32_t c) {
        std::array<std::uint32_t, 3> tri = {a, b, c};
        const Vec3 centroid =
            (mesh.vertices[a].position + mesh.vertices[b].position +
             mesh.vertices[c].position) /
            3.0;
        const Vec3 geometric = cross(mesh.vertices[b].position - mesh.vertices[a].position,
                                     mesh.vertices[c].position - mesh.vertices[a].position);
        const double theta = std::atan2(centroid.y, centroid.x);
        const double r = std::hypot(centroid.x, centroid.y);
        const double turns = 4.0 * 3.14159265358979323846;
        const double pitch = 2.0 / turns;
        const Vec3 wanted{pitch * std::sin(theta), -pitch * std::cos(theta), r};
        if (dot(geometric, wanted) < 0.0) {
            std::swap(tri[1], tri[2]);
        }
        mesh.triangles.push_back(tri);
        (void)point;
    };
    for (std::uint32_t i = 0; i < kTheta; ++i) {
        for (std::uint32_t j = 0; j < kRadial; ++j) {
            const std::uint32_t a = index(i, j);
            const std::uint32_t b = index(i + 1, j);
            const std::uint32_t c = index(i + 1, j + 1);
            const std::uint32_t d = index(i, j + 1);
            addTriOriented(a, b, c);
            addTriOriented(a, c, d);
        }
    }
    return mesh;
}

Mesh makeSphere()
{
    Mesh mesh;
    const double t = (1.0 + std::sqrt(5.0)) / 2.0;
    std::vector<Vec3> points = {{-1, t, 0}, {1, t, 0}, {-1, -t, 0}, {1, -t, 0},
                                {0, -1, t}, {0, 1, t},  {0, -1, -t}, {0, 1, -t},
                                {t, 0, -1},  {t, 0, 1},  {-t, 0, -1}, {-t, 0, 1}};
    for (auto& p : points) {
        p = normalized(p);
    }
    std::vector<std::array<std::uint32_t, 3>> faces = {
        {0, 11, 5}, {0, 5, 1}, {0, 1, 7}, {0, 7, 10}, {0, 10, 11}, {1, 5, 9}, {5, 11, 4},
        {11, 10, 2}, {10, 7, 6}, {7, 1, 8}, {3, 9, 4}, {3, 4, 2},  {3, 2, 6}, {3, 6, 8},
        {3, 8, 9},  {4, 9, 5},  {2, 4, 11}, {6, 2, 10}, {8, 6, 7},  {9, 8, 1}};
    const auto midpoint = [&points](std::uint32_t a, std::uint32_t b) {
        const Vec3 m = normalized((points[a] + points[b]) * 0.5);
        for (std::size_t i = 0; i < points.size(); ++i) {
            if (norm(points[i] - m) < 1e-12) {
                return static_cast<std::uint32_t>(i);
            }
        }
        points.push_back(m);
        return static_cast<std::uint32_t>(points.size() - 1);
    };
    for (int round = 0; round < 2; ++round) {
        std::vector<std::array<std::uint32_t, 3>> next;
        for (const auto& face : faces) {
            const std::uint32_t a = face[0];
            const std::uint32_t b = face[1];
            const std::uint32_t c = face[2];
            const std::uint32_t ab = midpoint(a, b);
            const std::uint32_t bc = midpoint(b, c);
            const std::uint32_t ca = midpoint(c, a);
            next.push_back({a, ab, ca});
            next.push_back({b, bc, ab});
            next.push_back({c, ca, bc});
            next.push_back({ab, bc, ca});
        }
        faces = std::move(next);
    }
    for (const auto& p : points) {
        addVertex(mesh, p, p);
    }
    for (auto face : faces) {
        const Vec3 centroid =
            (points[face[0]] + points[face[1]] + points[face[2]]) / 3.0;
        const Vec3 normal = cross(points[face[1]] - points[face[0]],
                                  points[face[2]] - points[face[0]]);
        if (dot(normal, centroid) < 0.0) {
            std::swap(face[1], face[2]);
        }
        mesh.triangles.push_back(face);
    }
    return mesh;
}

Mesh makeNonmanifoldFan()
{
    Mesh mesh;
    addVertex(mesh, {0.0, 0.0, -0.5}, {0.0, 0.0, 1.0});
    addVertex(mesh, {0.0, 0.0, 0.5}, {0.0, 0.0, 1.0});
    for (int k = 0; k < 5; ++k) {
        const double angle = 2.0 * 3.14159265358979323846 * k / 5.0;
        const double c = std::cos(angle);
        const double s = std::sin(angle);
        addVertex(mesh, {c, s, 0.0}, {c, s, 0.0});
    }
    for (std::uint32_t k = 0; k < 5; ++k) {
        mesh.triangles.push_back({0, 1, 2 + k});
    }
    return mesh;
}

Mesh makeDegenerate()
{
    Mesh mesh;
    addVertex(mesh, {0.0, 0.0, 0.0}, {0.0, 0.0, 1.0});
    addVertex(mesh, {1.0, 0.0, 0.0}, {0.0, 0.0, 1.0});
    addVertex(mesh, {2.0, 0.0, 0.0}, {0.0, 0.0, 1.0});
    addVertex(mesh, {3.0, 0.0, 0.0}, {0.0, 0.0, 1.0});
    mesh.triangles.push_back({0, 1, 2});
    mesh.triangles.push_back({1, 2, 3});
    mesh.triangles.push_back({0, 0, 1});
    return mesh;
}

Mesh makeTwoPatches()
{
    Mesh mesh = makeGrid(5, 5, 1.0, 0.0);
    Mesh upper = makeGrid(5, 5, 1.0, 1.0);
    const std::uint32_t offset = static_cast<std::uint32_t>(mesh.vertices.size());
    for (const auto& vertex : upper.vertices) {
        mesh.vertices.push_back(vertex);
    }
    for (const auto& tri : upper.triangles) {
        mesh.triangles.push_back({tri[0] + offset, tri[1] + offset, tri[2] + offset});
    }
    return mesh;
}

std::string meshCaseJson(const std::string& name, const std::string& expectation,
                         const Mesh& mesh, const AtlasOptions& options)
{
    const auto start = std::chrono::steady_clock::now();
    AtlasLayout layout = buildAtlas(mesh, options);
    const auto built = std::chrono::steady_clock::now();
    std::string error;
    const bool valid = validateAtlas(layout, &error);
    return "{\"name\":" + q(name) + ",\"kind\":\"mesh\"" +
           ",\"expectation\":" + q(expectation) +
           ",\"meshVertices\":" + std::to_string(mesh.vertices.size()) +
           ",\"meshTriangles\":" + std::to_string(mesh.triangles.size()) +
           ",\"buildMs\":" + fmt(millis(start, built)) +
           ",\"validatePass\":" + (valid ? "true" : "false") +
           ",\"validateError\":" + q(error) + ",\"layout\":" + layoutJson(layout) + "}";
}

// ------------------------------------------------------- visibility controls

Camera lookAtCamera(std::uint64_t id, const Vec3& centre, const Vec3& target,
                    const Vec3& upHint, std::uint32_t w, std::uint32_t h, double focal)
{
    const Vec3 fwd = normalized(target - centre);
    const Vec3 xc = normalized(cross(fwd, upHint));
    const Vec3 yc = cross(fwd, xc);
    Mat3 r;
    r.at(0, 0) = xc.x; r.at(0, 1) = xc.y; r.at(0, 2) = xc.z;
    r.at(1, 0) = yc.x; r.at(1, 1) = yc.y; r.at(1, 2) = yc.z;
    r.at(2, 0) = fwd.x; r.at(2, 1) = fwd.y; r.at(2, 2) = fwd.z;
    Camera cam;
    cam.id = id;
    cam.width = w;
    cam.height = h;
    cam.worldToCamera.rotation = r;
    cam.worldToCamera.translation = -(r * centre);
    cam.intrinsics.model = CameraModel::pinhole;
    cam.intrinsics.fx = focal;
    cam.intrinsics.fy = focal;
    cam.intrinsics.cx = static_cast<double>(w) * 0.5;
    cam.intrinsics.cy = static_cast<double>(h) * 0.5;
    return cam;
}

std::unique_ptr<Pyramid> constPyramid(std::uint32_t w, std::uint32_t h)
{
    auto pyramid = std::make_unique<Pyramid>();
    PyramidLevel level;
    level.image.width = w;
    level.image.height = h;
    level.image.rgba.assign(static_cast<std::size_t>(w) * h * 4, 0.5f);
    for (std::size_t i = 0; i < static_cast<std::size_t>(w) * h; ++i) {
        level.image.rgba[i * 4 + 3] = 1.0f;
    }
    level.scaleX = 1.0;
    level.scaleY = 1.0;
    pyramid->levels.push_back(std::move(level));
    return pyramid;
}

std::unique_ptr<Pyramid> gradientPyramid(std::uint32_t w, std::uint32_t h, std::uint32_t seed)
{
    auto pyramid = std::make_unique<Pyramid>();
    PyramidLevel level;
    level.image.width = w;
    level.image.height = h;
    level.image.rgba.resize(static_cast<std::size_t>(w) * h * 4);
    for (std::uint32_t y = 0; y < h; ++y) {
        for (std::uint32_t x = 0; x < w; ++x) {
            const std::size_t i = (static_cast<std::size_t>(y) * w + x) * 4;
            const double u = w > 1 ? static_cast<double>(x) / (w - 1) : 0.0;
            const double v = h > 1 ? static_cast<double>(y) / (h - 1) : 0.0;
            level.image.rgba[i + 0] =
                static_cast<float>(0.20 + 0.55 * u + 0.05 * ((seed * 7) % 5));
            level.image.rgba[i + 1] =
                static_cast<float>(0.20 + 0.55 * v + 0.05 * ((seed * 3) % 5));
            level.image.rgba[i + 2] = static_cast<float>(0.55 - 0.25 * u * v);
            level.image.rgba[i + 3] = 1.0f;
        }
    }
    level.scaleX = 1.0;
    level.scaleY = 1.0;
    pyramid->levels.push_back(std::move(level));
    return pyramid;
}

std::string visibilityControlsJson()
{
    struct Holder {
        std::deque<std::unique_ptr<Pyramid>> pyramids;
        const Pyramid* add(std::unique_ptr<Pyramid> p)
        {
            pyramids.push_back(std::move(p));
            return pyramids.back().get();
        }
    } holder;

    Mesh mesh;
    addVertex(mesh, {-1.0, -1.0, 0.0}, {0.0, 0.0, 1.0});
    addVertex(mesh, {1.0, -1.0, 0.0}, {0.0, 0.0, 1.0});
    addVertex(mesh, {1.0, 1.0, 0.0}, {0.0, 0.0, 1.0});
    addVertex(mesh, {-1.0, 1.0, 0.0}, {0.0, 0.0, 1.0});
    mesh.triangles.push_back({0, 1, 2});
    mesh.triangles.push_back({0, 2, 3});

    AtlasLayout layout;
    layout.width = 64;
    layout.height = 64;
    layout.requestedAtlasSize = 64;
    layout.gutter = 4;
    layout.texelsPerUnit = 24.0;
    const double pool[4][2] = {{8, 8}, {56, 8}, {56, 56}, {8, 56}};
    for (std::uint32_t i = 0; i < 4; ++i) {
        AtlasVertex vertex;
        vertex.sourceVertex = i;
        vertex.uv = {static_cast<float>(pool[i][0] / 64.0),
                     static_cast<float>(pool[i][1] / 64.0)};
        layout.vertices.push_back(vertex);
    }
    layout.triangles = {{0, 1, 2}, {0, 2, 3}};
    layout.chartTriangles = {0, 1};
    layout.triangleArea = {2.0f, 2.0f};
    layout.sourceChart = {0, 0};
    AtlasChart chart;
    chart.firstTriangle = 0;
    chart.triangleCount = 2;
    chart.rect = {4, 4, 56, 56};
    chart.worldArea = 4.0;
    chart.texelArea = 3136.0;
    layout.charts = {chart};
    layout.coverage = 3136.0 / 4096.0;
    layout.charting.charts = 1;
    layout.charting.histogram[1] = 1;
    layout.charting.maxChartTriangles = 2;
    layout.charting.meanChartTriangles = 2.0;

    const Pyramid* frontPyramid = holder.add(constPyramid(256, 256));
    const Pyramid* backPyramid = holder.add(constPyramid(256, 256));
    BakeSourceView front;
    front.camera = lookAtCamera(1, {0, 0, 5}, {0, 0, 0}, {0, 1, 0}, 256, 256, 280.0);
    front.pyramid = frontPyramid;
    BakeSourceView back;
    back.camera = lookAtCamera(2, {0, 0, -5}, {0, 0, 0}, {0, 1, 0}, 256, 256, 280.0);
    back.pyramid = backPyramid;
    const BakeSourceView views[2] = {front, back};

    const Texture texture = bakeTexture(mesh, layout, views, 1, BakeOptions{});
    const TextureMetrics clean = evaluateTexture(mesh, layout, texture, views, 2, nullptr, 0);

    Texture corruptedBack = texture;
    Texture corruptedMissing = texture;
    std::size_t validCount = 0;
    for (std::size_t i = 0; i < corruptedBack.sourceView.size(); ++i) {
        if (corruptedBack.valid[i] != 0) {
            ++validCount;
            corruptedBack.sourceView[i] = 1;
            corruptedMissing.sourceView[i] = -1;
        }
    }
    const TextureMetrics backMetrics =
        evaluateTexture(mesh, layout, corruptedBack, views, 2, nullptr, 0);
    const TextureMetrics missingMetrics =
        evaluateTexture(mesh, layout, corruptedMissing, views, 2, nullptr, 0);

    return std::string("{\"name\":\"V_visibility_positive\",\"kind\":\"visibility\"") +
           ",\"validTexels\":" + std::to_string(validCount) +
           ",\"cleanLeaked\":" + std::to_string(clean.leakedTexels) +
           ",\"cleanObserved\":" + std::to_string(clean.observedTexels) +
           ",\"backLeaked\":" + std::to_string(backMetrics.leakedTexels) +
           ",\"backObserved\":" + std::to_string(backMetrics.observedTexels) +
           ",\"backLeakedFromOcclusion\":" +
           std::to_string(backMetrics.leakedTexelsFromOcclusion) +
           ",\"missingLeaked\":" + std::to_string(missingMetrics.leakedTexels) +
           ",\"missingObserved\":" + std::to_string(missingMetrics.observedTexels) + "}";
}

// ---------------------------------------------------------------- controls

int runControls(const std::string& outPath)
{
    std::vector<std::string> cases;
    const std::array<std::uint32_t, 4> kFullRect = {4, 4, 56, 56};
    const auto hand = [&cases](HandSpec spec) { cases.push_back(handCaseJson(spec)); };

    hand({"H01_shared_edge_clean", "clean",
          {{8, 8}, {24, 8}, {24, 24}, {8, 24}},
          {{0, 1, 3}, {1, 2, 3}},
          {0, 0},
          {kFullRect}});
    hand({"H02_vertex_touch_clean", "clean",
          {{8, 8}, {20, 8}, {8, 20}, {32, 20}, {20, 20}},
          {{0, 1, 2}, {1, 3, 4}},
          {0, 0},
          {kFullRect}});
    hand({"H03_partial_edge_opposite_clean", "clean",
          {{8, 8}, {24, 8}, {8, 24}, {16, 8}, {20, 2}},
          {{0, 1, 2}, {3, 4, 1}},
          {0, 0},
          {kFullRect}});
    hand({"H04_identical_overlap", "overlap",
          {{8, 8}, {32, 8}, {8, 32}},
          {{0, 1, 2}, {0, 1, 2}},
          {0, 0},
          {kFullRect}});
    hand({"H05_nested_overlap", "overlap",
          {{8, 8}, {40, 8}, {8, 40}, {16, 16}, {24, 16}, {16, 24}},
          {{0, 1, 2}, {3, 4, 5}},
          {0, 0},
          {kFullRect}});
    hand({"H06_crossing_overlap", "overlap",
          {{8, 16}, {40, 16}, {24, 40}, {24, 8}, {40, 40}, {8, 40}},
          {{0, 1, 2}, {3, 4, 5}},
          {0, 0},
          {kFullRect}});
    hand({"H07_subtexel_nested_overlap", "overlap",
          {{8, 8}, {40, 8}, {8, 40}, {20, 20}, {20.5, 20}, {20, 20.5}},
          {{0, 1, 2}, {3, 4, 5}},
          {0, 0},
          {kFullRect}});
    hand({"H08_vertex_on_edge_overlap", "overlap",
          {{8, 8}, {40, 8}, {8, 40}, {16, 16}, {64, 0}, {0, 64}},
          {{0, 1, 2}, {3, 4, 5}},
          {0, 0},
          {kFullRect}});
    hand({"H09_repeated_vertex_clean", "clean",
          {{8, 8}, {40, 8}, {8, 40}, {16, 16}, {24, 24}},
          {{0, 1, 2}, {3, 3, 4}},
          {0, 0},
          {kFullRect}});
    hand({"H10_partial_edge_same_side_overlap", "overlap",
          {{8, 8}, {32, 8}, {8, 32}, {16, 8}, {40, 8}, {16, 24}},
          {{0, 1, 2}, {3, 4, 5}},
          {0, 0},
          {kFullRect}});
    hand({"H11_two_charts_separated_clean", "clean",
          {{8, 8}, {20, 8}, {8, 20}, {40, 8}, {52, 8}, {40, 20}},
          {{0, 1, 2}, {3, 4, 5}},
          {0, 1},
          {{{4, 4, 24, 24}, {36, 4, 24, 24}}}});
    hand({"H12_shared_base_opposite_clean", "clean",
          {{4, 30}, {60, 30}, {32, 8}, {32, 58}},
          {{0, 2, 1}, {0, 1, 3}},
          {0, 0},
          {kFullRect}});
    hand({"H13_malformed_index", "malformed",
          {{8, 8}, {24, 8}, {8, 24}},
          {{0, 1, 7}},
          {0},
          {kFullRect}});
    hand({"H14_malformed_uv_outside", "malformed",
          {{8, 8}, {70, 8}, {8, 24}},
          {{0, 1, 2}},
          {0},
          {kFullRect}});
    hand({"H15_malformed_flipped", "malformed",
          {{8, 8}, {8, 24}, {24, 8}},
          {{0, 1, 2}},
          {0},
          {kFullRect}});
    hand({"H16_malformed_rect_overlap", "malformed",
          {{8, 8}, {20, 8}, {8, 20}, {40, 8}, {52, 8}, {40, 20}},
          {{0, 1, 2}, {3, 4, 5}},
          {0, 1},
          {{{4, 4, 24, 24}, {20, 4, 24, 24}}}});

    // Deterministic random layouts: the Python oracle adjudicates.
    std::uint64_t state = 0x9E3779B97F4A7C15ull;
    const auto nextRandom = [&state]() {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<std::uint32_t>(state >> 33);
    };
    const auto randomPoint = [&nextRandom]() {
        const double x = 8.0 + static_cast<double>(nextRandom() % 97) * 0.5;
        const double y = 8.0 + static_cast<double>(nextRandom() % 97) * 0.5;
        return std::pair<double, double>{x, y};
    };
    const auto randomCase = [&cases, &randomPoint](const std::string& name,
                                                   std::uint32_t triCount) {
        HandSpec spec;
        spec.name = name;
        spec.expectation = "oracle";
        spec.rects = {{4, 4, 56, 56}};
        const std::uint32_t pointCount = triCount * 3;
        for (std::uint32_t i = 0; i < pointCount; ++i) {
            spec.pool.push_back(randomPoint());
        }
        for (std::uint32_t t = 0; t < triCount; ++t) {
            std::array<std::uint32_t, 3> tri = {3 * t, 3 * t + 1, 3 * t + 2};
            const auto& a = spec.pool[tri[0]];
            const auto& b = spec.pool[tri[1]];
            const auto& c = spec.pool[tri[2]];
            const double signedArea =
                0.5 * ((b.first - a.first) * (c.second - a.second) -
                       (b.second - a.second) * (c.first - a.first));
            if (signedArea < 0.0) {
                std::swap(tri[1], tri[2]);
            }
            spec.tris.push_back(tri);
            spec.chartOf.push_back(0);
        }
        cases.push_back(handCaseJson(spec));
    };
    for (int i = 0; i < 48; ++i) {
        char name[32];
        std::snprintf(name, sizeof(name), "R2_%02d", i);
        randomCase(name, 2);
    }
    for (int i = 0; i < 16; ++i) {
        char name[32];
        std::snprintf(name, sizeof(name), "R3_%02d", i);
        randomCase(name, 3);
    }

    // Synthetic meshes through buildAtlas.
    {
        AtlasOptions options;
        options.targetAtlasSize = 256;
        options.gutter = 4;
        options.texelsPerUnit = 32.0;
        cases.push_back(meshCaseJson("S1_flat_grid", "clean-noop", makeGrid(12, 12, 1.0, 0.0),
                                     options));
    }
    {
        AtlasOptions options;
        options.targetAtlasSize = 512;
        options.gutter = 4;
        options.texelsPerUnit = 0.0;
        cases.push_back(
            meshCaseJson("S2_wrapped_cylinder", "clean-noop", makeCylinderWrap(), options));
    }
    {
        AtlasOptions options;
        options.targetAtlasSize = 512;
        options.gutter = 4;
        options.texelsPerUnit = 0.0;
        cases.push_back(
            meshCaseJson("S2b_helicoid_fold", "fold", makeHelicoid(), options));
    }
    {
        AtlasOptions options;
        options.targetAtlasSize = 512;
        options.gutter = 4;
        options.texelsPerUnit = 0.0;
        cases.push_back(meshCaseJson("S3_closed_sphere", "clean-noop", makeSphere(), options));
    }
    {
        AtlasOptions options;
        options.targetAtlasSize = 256;
        options.gutter = 4;
        options.texelsPerUnit = 16.0;
        cases.push_back(meshCaseJson("S4_nonmanifold_fan", "candidate-clean",
                                     makeNonmanifoldFan(), options));
    }
    {
        AtlasOptions options;
        options.targetAtlasSize = 256;
        options.gutter = 4;
        options.texelsPerUnit = 16.0;
        cases.push_back(meshCaseJson("S5_degenerate_mesh", "clean-noop", makeDegenerate(),
                                     options));
    }
    {
        AtlasOptions options;
        options.targetAtlasSize = 256;
        options.gutter = 4;
        options.texelsPerUnit = 8.0;
        cases.push_back(meshCaseJson("S6_large_planar_grid", "clean-noop",
                                     makeGrid(160, 160, 0.125, 0.0), options));
    }
    {
        AtlasOptions options;
        options.targetAtlasSize = 256;
        options.gutter = 4;
        options.texelsPerUnit = 8.0;
        cases.push_back(
            meshCaseJson("S7_two_patches_stacked", "clean-noop", makeTwoPatches(), options));
    }

    cases.push_back(visibilityControlsJson());

    std::ofstream out(outPath);
    out << "{\"mode\":\"controls\",\"cases\":[";
    for (std::size_t i = 0; i < cases.size(); ++i) {
        out << (i ? "," : "") << cases[i];
    }
    out << "]}\n";
    return 0;
}

// ------------------------------------------------------------ atlas / bake

Vec3 bboxCentre(const Mesh& mesh, double& radius)
{
    Vec3 mn = mesh.vertices.front().position;
    Vec3 mx = mn;
    for (const auto& v : mesh.vertices) {
        mn.x = std::min(mn.x, v.position.x);
        mn.y = std::min(mn.y, v.position.y);
        mn.z = std::min(mn.z, v.position.z);
        mx.x = std::max(mx.x, v.position.x);
        mx.y = std::max(mx.y, v.position.y);
        mx.z = std::max(mx.z, v.position.z);
    }
    const Vec3 centre{(mn.x + mx.x) * 0.5, (mn.y + mx.y) * 0.5, (mn.z + mx.z) * 0.5};
    radius = 0.0;
    for (const auto& v : mesh.vertices) {
        radius = std::max(radius, norm(v.position - centre));
    }
    return centre;
}

AtlasOptions atlasOptionsFrom(std::uint32_t target, std::uint32_t minChart,
                              double texelsPerUnit, double maxAngle)
{
    AtlasOptions options;
    options.targetAtlasSize = target;
    options.gutter = 4;
    options.minChartTriangles = minChart;
    options.texelsPerUnit = texelsPerUnit;
    options.maxChartAngleDegrees = maxAngle;
    return options;
}

int runAtlas(const std::string& plyPath, const std::string& outPath, std::uint32_t target,
             std::uint32_t minChart, double texelsPerUnit, double maxAngle)
{
    const PlyReadResult read = readPly(plyPath);
    const Mesh& mesh = read.mesh;
    const AtlasOptions options = atlasOptionsFrom(target, minChart, texelsPerUnit, maxAngle);
    const auto start = std::chrono::steady_clock::now();
    AtlasLayout layout = buildAtlasCompact(mesh, options);
    const auto built = std::chrono::steady_clock::now();
    std::string error;
    const bool valid = validateAtlas(layout, &error);
    std::ofstream out(outPath);
    out << "{\"mode\":\"atlas\",\"ply\":" << q(plyPath)
        << ",\"options\":{\"targetAtlasSize\":" << target
        << ",\"minChartTriangles\":" << minChart
        << ",\"texelsPerUnit\":" << fmt(texelsPerUnit)
        << ",\"maxChartAngleDegrees\":" << fmt(maxAngle) << "}"
        << ",\"meshVertices\":" << mesh.vertices.size()
        << ",\"meshTriangles\":" << mesh.triangles.size()
        << ",\"buildMs\":" << fmt(millis(start, built))
        << ",\"validatePass\":" << (valid ? "true" : "false")
        << ",\"validateError\":" << q(error)
        << ",\"peakRssMb\":" << fmt(peakRssMb())
        << ",\"layout\":" << layoutJson(layout) << "}\n";
    return 0;
}

int runBake(const std::string& plyPath, const std::string& outPath, std::uint32_t target)
{
    const PlyReadResult read = readPly(plyPath);
    const Mesh& mesh = read.mesh;
    const AtlasOptions options = atlasOptionsFrom(target, 32, 0.0, 66.0);
    const auto start = std::chrono::steady_clock::now();
    AtlasLayout layout = buildAtlasCompact(mesh, options);
    const auto built = std::chrono::steady_clock::now();
    std::string error;
    const bool valid = validateAtlas(layout, &error);

    std::deque<std::unique_ptr<Pyramid>> pyramids;
    std::vector<BakeSourceView> views;
    double radius = 0.0;
    const Vec3 centre = bboxCentre(mesh, radius);
    const double dist = 3.2 * radius;
    const double elev = 25.0 * 3.14159265358979323846 / 180.0;
    std::uint32_t viewId = 0;
    const auto addView = [&pyramids, &views](const Camera& camera, std::uint32_t seed) {
        pyramids.push_back(gradientPyramid(256, 256, seed));
        BakeSourceView view;
        view.camera = camera;
        view.pyramid = pyramids.back().get();
        view.depthMap = nullptr;
        views.push_back(view);
    };
    for (int i = 0; i < 16; ++i) {
        const double az = 2.0 * 3.14159265358979323846 * i / 16.0;
        const Vec3 dir{std::cos(elev) * std::cos(az), std::sin(elev), std::cos(elev) * std::sin(az)};
        addView(lookAtCamera(++viewId, centre + dir * dist, centre, {0, 1, 0}, 256, 256, 280.0),
                viewId);
    }
    for (const double elDeg : {80.0, -80.0}) {
        const double el = elDeg * 3.14159265358979323846 / 180.0;
        const Vec3 dir{std::cos(el), std::sin(el), std::cos(el)};
        addView(lookAtCamera(++viewId, centre + normalized(dir) * dist, centre, {0, 1, 0}, 256,
                             256, 280.0),
                viewId);
    }

    BakeStats bakeStats;
    const auto bakeStart = std::chrono::steady_clock::now();
    Texture texture = bakeTexture(mesh, layout, views.data(), views.size(), BakeOptions{},
                                  &bakeStats);
    const auto bakeEnd = std::chrono::steady_clock::now();
    const TextureMetrics metrics =
        evaluateTexture(mesh, layout, texture, views.data(), views.size(), nullptr, 0);
    const auto evalEnd = std::chrono::steady_clock::now();
    const std::size_t texels = static_cast<std::size_t>(layout.width) * layout.height;
    std::size_t stride = 0;
    const auto perView =
        measureViewVisibility(mesh, layout, texture, views.data(), views.size(),
                              texels * views.size(), &stride);
    const auto visEnd = std::chrono::steady_clock::now();
    std::uint64_t hidden = 0;
    std::uint64_t chosen = 0;
    std::string perViewJson = "[";
    for (std::size_t i = 0; i < perView.size(); ++i) {
        hidden += perView[i].chosenButHidden;
        chosen += perView[i].chosenByBake;
        perViewJson += (i ? "," : "") + std::to_string(perView[i].chosenButHidden);
    }
    perViewJson += "]";

    std::ofstream out(outPath);
    out << "{\"mode\":\"bake\",\"ply\":" << q(plyPath)
        << ",\"targetAtlasSize\":" << target
        << ",\"meshVertices\":" << mesh.vertices.size()
        << ",\"meshTriangles\":" << mesh.triangles.size()
        << ",\"viewCount\":" << views.size()
        << ",\"atlasBuildMs\":" << fmt(millis(start, built))
        << ",\"validatePass\":" << (valid ? "true" : "false")
        << ",\"validateError\":" << q(error)
        << ",\"bakeMs\":" << fmt(millis(bakeStart, bakeEnd))
        << ",\"evaluateMs\":" << fmt(millis(bakeEnd, evalEnd))
        << ",\"visibilityMs\":" << fmt(millis(evalEnd, visEnd))
        << ",\"totalMs\":" << fmt(millis(start, visEnd))
        << ",\"peakRssMb\":" << fmt(peakRssMb())
        << ",\"visibilityStride\":" << stride
        << ",\"visibilityChosenButHidden\":" << hidden
        << ",\"visibilityChosenByBake\":" << chosen
        << ",\"perViewChosenButHidden\":" << perViewJson
        << ",\"bakeStats\":" << bakeStatsJson(bakeStats)
        << ",\"metrics\":" << metricsJson(metrics)
        << ",\"layout\":" << layoutJson(layout) << "}\n";
    return 0;
}

} // namespace

int main(int argc, char** argv)
{
    try {
        if (argc >= 3 && std::string(argv[1]) == "controls") {
            return runControls(argv[2]);
        }
        if (argc >= 8 && std::string(argv[1]) == "atlas") {
            return runAtlas(argv[2], argv[3], static_cast<std::uint32_t>(std::stoul(argv[4])),
                            static_cast<std::uint32_t>(std::stoul(argv[5])),
                            std::stod(argv[6]), std::stod(argv[7]));
        }
        if (argc >= 5 && std::string(argv[1]) == "bake") {
            return runBake(argv[2], argv[3], static_cast<std::uint32_t>(std::stoul(argv[4])));
        }
    } catch (const std::exception& exception) {
        std::fprintf(stderr, "w104_probe exception: %s\n", exception.what());
        return 1;
    }
    std::fprintf(stderr,
                 "usage:\n"
                 "  w104_probe controls <out.json>\n"
                 "  w104_probe atlas <ply> <out.json> <target> <minChart> <tpu> <maxAngle>\n"
                 "  w104_probe bake <ply> <out.json> <target>\n");
    return 64;
}
