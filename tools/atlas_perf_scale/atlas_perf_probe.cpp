// Atlas-perf-scale probe: textured-GLB pipeline timing/memory measurement
// on the two retained W66-diag synthetic PLYs and on synthetic meshes
// generated here. Production sources only. Modes:
//
//   controls <out.json>
//     Hand layouts through validateAtlas (clean shared edge / vertex touch /
//     repeated vertex; identical / nested / crossing / sub-texel /
//     vertex-on-edge overlaps), helicoid + flat-grid meshes through
//     buildAtlas, a clean quad bake/evaluate with corrupt-source positive
//     controls, and an all-zero-vertex-normal quad agreement control.
//
//   atlas-ply <ply> <out.json> <atlasSize> <minChart> <compact|oneshot>
//   atlas-synth <kind> <targetTris> <out.json> <atlasSize> <minChart> <compact|oneshot>
//     Atlas construction + validateAtlas only (scaling study). Writes one
//     JSON line with phase timings, charting counters, layout FNV hashes
//     (full + geometry-only) and this process's peak RSS. The layout hash
//     is the byte-identity comparator between binaries: it covers every
//     emitted vertex UV bit pattern, triangle, chart rectangle and counter
//     that determines the GLB.
//
//   full-ply <ply> <outdir> <glbPath> <atlasSize>
//   full-synth <kind> <targetTris> <outdir> <glbPath> <atlasSize>
//     readPly/generate -> buildAtlasCompact -> validateAtlas -> 24-view
//     Fibonacci sphere rig (phase 197 deg, 256 px, BVH wallpaper colour +
//     camera-z depth, the texture-release rig) -> bakeTexture ->
//     evaluateTexture -> exportGlbChecked("preserve"). Writes
//     <outdir>/run.json and <outdir>/layout.json; GLB to <glbPath>.
//
// Layout in Docs/07_validation/atlas-perf-scale/PLAN.md. Rig helpers and
// hand-layout builders follow tools/texture_release/texture_release_probe.cpp.

#include "app/surface_export.h"
#include "geometry/atlas.h"
#include "geometry/bake.h"
#include "geometry/bvh.h"
#include "geometry/camera.h"
#include "geometry/glb.h"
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
#include <cstring>
#include <deque>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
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
    return out + "\"";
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

// ------------------------------------------------------------ layout hash

struct Fnv {
    std::uint64_t h = 1469598103934665603ULL;
    void bytes(const void* data, std::size_t count)
    {
        const auto* p = static_cast<const unsigned char*>(data);
        for (std::size_t i = 0; i < count; ++i) {
            h ^= p[i];
            h *= 1099511628211ULL;
        }
    }
    void u32(std::uint32_t v) { bytes(&v, sizeof(v)); }
    void u64(std::uint64_t v) { bytes(&v, sizeof(v)); }
    void f32(float v) { bytes(&v, sizeof(v)); }
    void f64(double v) { bytes(&v, sizeof(v)); }
    void vec3(const Vec3& v)
    {
        f64(v.x);
        f64(v.y);
        f64(v.z);
    }
    std::string hex() const
    {
        char buffer[32];
        std::snprintf(buffer, sizeof(buffer), "%016llx",
                      static_cast<unsigned long long>(h));
        return buffer;
    }
};

// Full identity: everything that determines the exported GLB plus the
// charting counters. Geometry identity: vertices/triangles/charts only.
void layoutHashes(const AtlasLayout& layout, std::string& fullHash, std::string& geomHash)
{
    Fnv full;
    Fnv geom;
    const auto both = [&full, &geom](auto&& mix) {
        mix(full);
        mix(geom);
    };
    both([&](Fnv& f) {
        f.u32(layout.width);
        f.u32(layout.height);
        f.u32(layout.requestedAtlasSize);
        f.u32(layout.gutter);
        f.f64(layout.texelsPerUnit);
        f.u64(layout.vertices.size());
        for (const auto& v : layout.vertices) {
            f.u32(v.sourceVertex);
            f.f32(v.uv.u);
            f.f32(v.uv.v);
        }
        f.u64(layout.triangles.size());
        for (const auto& t : layout.triangles) {
            f.u32(t[0]);
            f.u32(t[1]);
            f.u32(t[2]);
        }
        f.u64(layout.charts.size());
        for (const auto& c : layout.charts) {
            f.u32(c.firstTriangle);
            f.u32(c.triangleCount);
            for (const auto r : c.rect) {
                f.u32(r);
            }
            f.vec3(c.seedNormal);
            f.f64(c.worldArea);
            f.f64(c.texelArea);
            f.f64(c.distortion);
        }
    });
    full.u64(layout.chartTriangles.size());
    for (const auto v : layout.chartTriangles) {
        full.u32(v);
    }
    full.u64(layout.triangleArea.size());
    for (const auto v : layout.triangleArea) {
        full.f32(v);
    }
    full.u64(layout.sourceChart.size());
    for (const auto v : layout.sourceChart) {
        full.u32(v);
    }
    full.f64(layout.coverage);
    full.f64(layout.maxDistortion);
    full.f64(layout.meanDistortion);
    full.u32(layout.flippedTriangles);
    full.u64(layout.duplicateVertices);
    const AtlasChartingStats& s = layout.charting;
    full.u32(s.charts);
    full.u32(s.grown);
    full.u32(s.coneRefusals);
    full.u32(s.takenRefusals);
    full.u32(s.nonManifoldEdges);
    full.u32(s.coneSplits);
    full.u32(s.distortionSplits);
    full.u32(s.inversionSplits);
    full.u32(s.overlapSplits);
    full.u32(s.topologySplits);
    full.u32(s.merged);
    full.u32(s.mergeRefusals);
    full.u32(s.grouped);
    full.f64(s.coneDegrees);
    full.u32(s.maxChartTriangles);
    full.f64(s.meanChartTriangles);
    for (const auto v : s.histogram) {
        full.u32(v);
    }
    full.u32(s.seamEdges);
    full.u32(s.seamVertices);
    full.u32(s.subTexelTriangles);
    full.u32(s.degenerateTriangles);
    fullHash = full.hex();
    geomHash = geom.hex();
}

// ------------------------------------------------------------------ json out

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
    num("overlapSplits", s.overlapSplits, false);
    num("topologySplits", s.topologySplits, false);
    num("merged", s.merged, false);
    num("mergeRefusals", s.mergeRefusals, false);
    num("grouped", s.grouped, false);
    out += ",\"coneDegrees\":" + fmt(s.coneDegrees);
    num("maxChartTriangles", s.maxChartTriangles, false);
    out += ",\"meanChartTriangles\":" + fmt(s.meanChartTriangles);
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
    out += "],\"charting\":" + chartingJson(layout.charting) + "}\n";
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

// ------------------------------------------------------------------ synth meshes

struct Rng {
    std::uint64_t state = 0x9E3779B97F4A7C15ULL;
    explicit Rng(std::uint64_t seed) : state(seed ? seed : 0x9E3779B97F4A7C15ULL) {}
    std::uint32_t next()
    {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        return static_cast<std::uint32_t>((state * 0x2545F4914F6CDD1DULL) >> 32);
    }
    double uniform() { return static_cast<double>(next()) / 4294967296.0; }
    double range(double lo, double hi) { return lo + (hi - lo) * uniform(); }
};

void addVertex(Mesh& mesh, const Vec3& position, const Vec3& normal)
{
    MeshVertex vertex;
    vertex.position = position;
    vertex.normal = normal;
    mesh.vertices.push_back(vertex);
}

// Push triangle (a,b,c), flipping to agree with `wanted` at its centroid.
void addTriOriented(Mesh& mesh, std::uint32_t a, std::uint32_t b, std::uint32_t c,
                    const Vec3& wanted)
{
    std::array<std::uint32_t, 3> tri = {a, b, c};
    const Vec3 geometric = cross(mesh.vertices[b].position - mesh.vertices[a].position,
                                   mesh.vertices[c].position - mesh.vertices[a].position);
    if (dot(geometric, wanted) < 0.0) {
        std::swap(tri[1], tri[2]);
    }
    mesh.triangles.push_back(tri);
}

void smoothNormals(Mesh& mesh)
{
    for (auto& v : mesh.vertices) {
        v.normal = {0.0, 0.0, 0.0};
    }
    for (const auto& t : mesh.triangles) {
        const Vec3& a = mesh.vertices[t[0]].position;
        const Vec3& b = mesh.vertices[t[1]].position;
        const Vec3& c = mesh.vertices[t[2]].position;
        const Vec3 n = cross(b - a, c - a);
        const double area2 = norm(n);
        if (!(area2 > 0.0)) {
            continue;
        }
        const Vec3 face = n / area2;
        mesh.vertices[t[0]].normal = mesh.vertices[t[0]].normal + face;
        mesh.vertices[t[1]].normal = mesh.vertices[t[1]].normal + face;
        mesh.vertices[t[2]].normal = mesh.vertices[t[2]].normal + face;
    }
    for (auto& v : mesh.vertices) {
        const double len = norm(v.normal);
        v.normal = len > 0.0 ? Vec3{v.normal.x / len, v.normal.y / len, v.normal.z / len}
                             : Vec3{0.0, 0.0, 1.0};
    }
}

Mesh makeGridMesh(std::uint32_t targetTris)
{
    const std::uint32_t n = std::max<std::uint32_t>(
        4, static_cast<std::uint32_t>(std::sqrt(static_cast<double>(targetTris) / 2.0) + 0.5));
    Mesh mesh;
    mesh.vertices.reserve(static_cast<std::size_t>(n + 1) * (n + 1));
    mesh.triangles.reserve(static_cast<std::size_t>(2) * n * n);
    const double step = 2.0 / static_cast<double>(n);
    for (std::uint32_t j = 0; j <= n; ++j) {
        for (std::uint32_t i = 0; i <= n; ++i) {
            addVertex(mesh,
                      {-1.0 + static_cast<double>(i) * step,
                       -1.0 + static_cast<double>(j) * step, 0.0},
                      {0.0, 0.0, 1.0});
        }
    }
    const auto index = [n](std::uint32_t i, std::uint32_t j) { return j * (n + 1) + i; };
    for (std::uint32_t j = 0; j < n; ++j) {
        for (std::uint32_t i = 0; i < n; ++i) {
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

Mesh makeTorusMesh(std::uint32_t targetTris)
{
    const std::uint32_t n = std::max<std::uint32_t>(
        8, static_cast<std::uint32_t>(std::sqrt(static_cast<double>(targetTris) / 2.0) + 0.5));
    const std::uint32_t nu = n;
    const std::uint32_t nv = n;
    const double R = 1.0;
    const double r = 0.35;
    Mesh mesh;
    mesh.vertices.reserve(static_cast<std::size_t>(nu) * nv);
    mesh.triangles.reserve(static_cast<std::size_t>(2) * nu * nv);
    constexpr double kPi = 3.14159265358979323846;
    for (std::uint32_t j = 0; j < nv; ++j) {
        const double v = 2.0 * kPi * static_cast<double>(j) / static_cast<double>(nv);
        for (std::uint32_t i = 0; i < nu; ++i) {
            const double u = 2.0 * kPi * static_cast<double>(i) / static_cast<double>(nu);
            const double ring = R + r * std::cos(v);
            const Vec3 pos{ring * std::cos(u), ring * std::sin(u), r * std::sin(v)};
            const Vec3 nrm{std::cos(v) * std::cos(u), std::cos(v) * std::sin(u), std::sin(v)};
            addVertex(mesh, pos, nrm);
        }
    }
    const auto index = [nu, nv](std::uint32_t i, std::uint32_t j) {
        return (j % nv) * nu + (i % nu);
    };
    for (std::uint32_t j = 0; j < nv; ++j) {
        for (std::uint32_t i = 0; i < nu; ++i) {
            const std::uint32_t a = index(i, j);
            const std::uint32_t b = index(i + 1, j);
            const std::uint32_t c = index(i + 1, j + 1);
            const std::uint32_t d = index(i, j + 1);
            const Vec3& na = mesh.vertices[a].normal;
            addTriOriented(mesh, a, b, c, na);
            addTriOriented(mesh, a, c, d, na);
        }
    }
    return mesh;
}

double crumpleZ(double x, double y)
{
    double z = 0.35 * std::sin(6.0 * x + 1.0) * std::cos(5.0 * y);
    z += 0.18 * std::sin(17.0 * x - 3.0 * y + 2.0);
    z += 0.12 * std::cos(23.0 * y + 7.0 * x);
    z += 0.22 * std::fabs(std::sin(9.0 * x + 4.0 * y));
    z += 0.10 * std::sin(41.0 * x + 0.7) * std::cos(37.0 * y + 1.3);
    return z;
}

Mesh makeCrumpleMesh(std::uint32_t targetTris)
{
    const std::uint32_t n = std::max<std::uint32_t>(
        8, static_cast<std::uint32_t>(std::sqrt(static_cast<double>(targetTris) / 2.0) + 0.5));
    Mesh mesh;
    mesh.vertices.reserve(static_cast<std::size_t>(n + 1) * (n + 1));
    mesh.triangles.reserve(static_cast<std::size_t>(2) * n * n);
    const double step = 2.0 / static_cast<double>(n);
    Rng jitter(20261213);
    const auto height = [&jitter](double x, double y) {
        return crumpleZ(x, y) + (jitter.uniform() - 0.5) * 0.004;
    };
    for (std::uint32_t j = 0; j <= n; ++j) {
        for (std::uint32_t i = 0; i <= n; ++i) {
            const double x = -1.0 + static_cast<double>(i) * step;
            const double y = -1.0 + static_cast<double>(j) * step;
            addVertex(mesh, {x, y, height(x, y)}, {0.0, 0.0, 1.0});
        }
    }
    const auto index = [n](std::uint32_t i, std::uint32_t j) { return j * (n + 1) + i; };
    for (std::uint32_t j = 0; j < n; ++j) {
        for (std::uint32_t i = 0; i < n; ++i) {
            const std::uint32_t a = index(i, j);
            const std::uint32_t b = index(i + 1, j);
            const std::uint32_t c = index(i + 1, j + 1);
            const std::uint32_t d = index(i, j + 1);
            mesh.triangles.push_back({a, b, c});
            mesh.triangles.push_back({a, c, d});
        }
    }
    smoothNormals(mesh);
    return mesh;
}

Mesh makeFragmentsMesh(std::uint32_t targetTris)
{
    constexpr std::uint32_t kPatch = 4; // 4x4 quads = 32 triangles per patch
    const std::uint32_t patchTris = 2 * kPatch * kPatch;
    const std::uint32_t patches = std::max<std::uint32_t>(16, targetTris / patchTris);
    Mesh mesh;
    mesh.vertices.reserve(static_cast<std::size_t>(patches) * (kPatch + 1) * (kPatch + 1));
    mesh.triangles.reserve(static_cast<std::size_t>(patches) * patchTris);
    Rng rng(88172645463325252ULL);
    const double step = 0.03;
    for (std::uint32_t p = 0; p < patches; ++p) {
        const Vec3 centre{rng.range(-1.0, 1.0), rng.range(-1.0, 1.0), rng.range(-1.0, 1.0)};
        Vec3 normal{rng.range(-1.0, 1.0), rng.range(-1.0, 1.0), rng.range(-1.0, 1.0)};
        if (!(norm(normal) > 1e-9)) {
            normal = {0.0, 0.0, 1.0};
        }
        normal = normalized(normal);
        Vec3 ref = std::fabs(normal.x) < 0.9 ? Vec3{1.0, 0.0, 0.0} : Vec3{0.0, 1.0, 0.0};
        const Vec3 tangent = normalized(cross(normal, ref));
        const Vec3 bitangent = cross(normal, tangent);
        const std::uint32_t base = static_cast<std::uint32_t>(mesh.vertices.size());
        const double bow = rng.range(-0.4, 0.4);
        for (std::uint32_t j = 0; j <= kPatch; ++j) {
            for (std::uint32_t i = 0; i <= kPatch; ++i) {
                const double u = (static_cast<double>(i) - 0.5 * kPatch) * step;
                const double v = (static_cast<double>(j) - 0.5 * kPatch) * step;
                const double w = bow * (u * u + v * v) / (step * step * 4.0);
                addVertex(mesh, centre + tangent * u + bitangent * v + normal * w, normal);
            }
        }
        const auto index = [base, kPatch](std::uint32_t i, std::uint32_t j) {
            return base + j * (kPatch + 1) + i;
        };
        for (std::uint32_t j = 0; j < kPatch; ++j) {
            for (std::uint32_t i = 0; i < kPatch; ++i) {
                addTriOriented(mesh, index(i, j), index(i + 1, j), index(i + 1, j + 1), normal);
                addTriOriented(mesh, index(i, j), index(i + 1, j + 1), index(i, j + 1), normal);
            }
        }
    }
    return mesh;
}

Mesh makeHelicoidMesh(std::uint32_t targetTris)
{
    constexpr std::uint32_t kRadial = 24;
    const std::uint32_t thetaSteps = std::max<std::uint32_t>(
        16, (targetTris + 2 * kRadial - 1) / (2 * kRadial));
    const double turns = 4.0 * 3.14159265358979323846; // two full turns
    const double pitch = 2.0 / turns;
    Mesh mesh;
    mesh.vertices.reserve(static_cast<std::size_t>(thetaSteps + 1) * (kRadial + 1));
    mesh.triangles.reserve(static_cast<std::size_t>(2) * thetaSteps * kRadial);
    const auto point = [pitch, turns, thetaSteps](std::uint32_t i, std::uint32_t j) {
        const double theta = turns * static_cast<double>(i) / static_cast<double>(thetaSteps);
        const double r = 0.3 + 1.0 * static_cast<double>(j) / static_cast<double>(kRadial);
        return std::pair<Vec3, Vec3>{{r * std::cos(theta), r * std::sin(theta), pitch * theta},
                                     normalized(Vec3{pitch * std::sin(theta),
                                                     -pitch * std::cos(theta), r})};
    };
    for (std::uint32_t i = 0; i <= thetaSteps; ++i) {
        for (std::uint32_t j = 0; j <= kRadial; ++j) {
            const auto [position, normal] = point(i, j);
            addVertex(mesh, position, normal);
        }
    }
    const auto index = [kRadial](std::uint32_t i, std::uint32_t j) {
        return i * (kRadial + 1) + j;
    };
    for (std::uint32_t i = 0; i < thetaSteps; ++i) {
        for (std::uint32_t j = 0; j < kRadial; ++j) {
            const std::uint32_t a = index(i, j);
            const std::uint32_t b = index(i + 1, j);
            const std::uint32_t c = index(i + 1, j + 1);
            const std::uint32_t d = index(i, j + 1);
            const auto [pa, na] = point(i, j);
            (void)pa;
            addTriOriented(mesh, a, b, c, na);
            addTriOriented(mesh, a, c, d, na);
        }
    }
    return mesh;
}

Mesh makeSynth(const std::string& kind, std::uint32_t targetTris)
{
    if (kind == "grid") {
        return makeGridMesh(targetTris);
    }
    if (kind == "torus") {
        return makeTorusMesh(targetTris);
    }
    if (kind == "crumple") {
        return makeCrumpleMesh(targetTris);
    }
    if (kind == "fragments") {
        return makeFragmentsMesh(targetTris);
    }
    if (kind == "helicoid") {
        return makeHelicoidMesh(targetTris);
    }
    throw std::invalid_argument("unknown synth kind: " + kind);
}

// ------------------------------------------------------------------ rig bits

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

Vec3 wallpaperColour(const Vec3& point, double freq)
{
    return {0.5 + 0.5 * std::sin(freq * point.x + 1.3) * std::sin(0.79 * freq * point.y + 0.7),
            0.5 + 0.5 * std::sin(0.89 * freq * point.x + 2.1) * std::cos(0.74 * freq * point.y + 1.9),
            0.5 + 0.5 * std::cos(0.84 * freq * point.x + 0.3) * std::sin(0.96 * freq * point.y + 2.9)};
}

struct RenderedView {
    Camera camera;
    Pyramid pyramid;
    std::vector<SweepPixel> depth;
};

RenderedView renderView(const Camera& camera, const TriangleBvh& bvh, double freq)
{
    RenderedView view;
    view.camera = camera;
    const std::size_t pixelCount = static_cast<std::size_t>(camera.width) * camera.height;
    view.depth.assign(pixelCount, SweepPixel{});
    LinearImage image;
    image.width = camera.width;
    image.height = camera.height;
    image.rgba.assign(pixelCount * 4, 0.0f);
    const Vec3 centre = camera.worldToCamera.center();
    const Mat3 rotationT = transpose(camera.worldToCamera.rotation);
    for (std::uint32_t y = 0; y < camera.height; ++y) {
        for (std::uint32_t x = 0; x < camera.width; ++x) {
            const Vec3 rayCamera{(static_cast<double>(x) - camera.intrinsics.cx) /
                                     camera.intrinsics.fx,
                                 (static_cast<double>(y) - camera.intrinsics.cy) /
                                     camera.intrinsics.fy,
                                 1.0};
            const Vec3 direction = rotationT * rayCamera;
            const RayHit hit = bvh.firstHit(centre, direction, 0.0,
                                            std::numeric_limits<double>::infinity());
            const std::size_t pixel = static_cast<std::size_t>(y) * camera.width + x;
            if (!hit.hit) {
                image.rgba[pixel * 4 + 3] = 1.0f;
                continue;
            }
            const Vec3 point = centre + direction * hit.t;
            const Vec3 colour = wallpaperColour(point, freq);
            image.rgba[pixel * 4 + 0] = static_cast<float>(colour.x);
            image.rgba[pixel * 4 + 1] = static_cast<float>(colour.y);
            image.rgba[pixel * 4 + 2] = static_cast<float>(colour.z);
            image.rgba[pixel * 4 + 3] = 1.0f;
            SweepPixel& entry = view.depth[pixel];
            entry.valid = true;
            entry.depth = camera.worldToCamera.apply(point).z;
            entry.inverseDepth = entry.depth != 0.0 ? 1.0 / entry.depth : 0.0;
        }
    }
    view.pyramid = buildPyramid(std::move(image), 1);
    return view;
}

std::pair<Vec3, double> bboxCentre(const Mesh& mesh)
{
    Vec3 lo = mesh.vertices.front().position;
    Vec3 hi = lo;
    for (const auto& vertex : mesh.vertices) {
        lo.x = std::min(lo.x, vertex.position.x);
        lo.y = std::min(lo.y, vertex.position.y);
        lo.z = std::min(lo.z, vertex.position.z);
        hi.x = std::max(hi.x, vertex.position.x);
        hi.y = std::max(hi.y, vertex.position.y);
        hi.z = std::max(hi.z, vertex.position.z);
    }
    return {(lo + hi) * 0.5, 0.5 * norm(hi - lo)};
}

// ------------------------------------------------------------ atlas-only mode

int atlasMode(const Mesh& mesh, const std::string& caseName, const std::string& outPath,
              std::uint32_t atlasSize, std::uint32_t minChart, const std::string& builder)
{
    AtlasOptions options;
    options.targetAtlasSize = atlasSize;
    options.gutter = 4;
    options.minChartTriangles = minChart;
    const auto start = std::chrono::steady_clock::now();
    AtlasLayout layout = builder == "oneshot" ? buildAtlas(mesh, options)
                                              : buildAtlasCompact(mesh, options);
    const auto built = std::chrono::steady_clock::now();
    std::string error;
    const bool valid = validateAtlas(layout, &error);
    const auto validated = std::chrono::steady_clock::now();
    std::string fullHash;
    std::string geomHash;
    layoutHashes(layout, fullHash, geomHash);
    std::ofstream out(outPath);
    out << "{\"case\":" << q(caseName)
        << ",\"meshVertices\":" << mesh.vertices.size()
        << ",\"meshTriangles\":" << mesh.triangles.size()
        << ",\"atlasSize\":" << atlasSize
        << ",\"minChartTriangles\":" << minChart
        << ",\"builder\":" << q(builder)
        << ",\"atlasBuildMs\":" << fmt(millis(start, built))
        << ",\"validateMs\":" << fmt(millis(built, validated))
        << ",\"validatePass\":" << (valid ? "true" : "false")
        << ",\"validateError\":" << q(error)
        << ",\"atlasWidth\":" << layout.width
        << ",\"texelsPerUnit\":" << fmt(layout.texelsPerUnit)
        << ",\"layoutHash\":" << q(fullHash)
        << ",\"geomHash\":" << q(geomHash)
        << ",\"peakRssMb\":" << fmt(peakRssMb())
        << ",\"charting\":" << chartingJson(layout.charting)
        << "}\n";
    return valid ? 0 : 1;
}

// ------------------------------------------------------------ full-pipeline mode

int fullMode(const Mesh& mesh, const std::string& caseName, const std::string& outDir,
             const std::string& glbPath, std::uint32_t atlasSize)
{
    const auto totalStart = std::chrono::steady_clock::now();
    const auto [centre, radius] = bboxCentre(mesh);

    AtlasOptions atlasOptions;
    atlasOptions.targetAtlasSize = atlasSize;
    atlasOptions.gutter = 4;
    const auto atlasStart = std::chrono::steady_clock::now();
    AtlasLayout layout = buildAtlasCompact(mesh, atlasOptions);
    const auto atlasEnd = std::chrono::steady_clock::now();
    std::string validateError;
    const bool validatePass = validateAtlas(layout, &validateError);
    const auto validateEnd = std::chrono::steady_clock::now();
    std::string fullHash;
    std::string geomHash;
    layoutHashes(layout, fullHash, geomHash);

    const auto rigStart = std::chrono::steady_clock::now();
    TriangleBvh bvh;
    bvh.build(mesh);
    std::deque<RenderedView> rendered;
    std::vector<BakeSourceView> views;
    constexpr int kViewCount = 24;
    const double dist = 3.2 * radius;
    const double phase = 197.0 * 3.14159265358979323846 / 180.0;
    const double golden = 2.39996322972865332;
    for (int i = 0; i < kViewCount; ++i) {
        const double y = 1.0 - (static_cast<double>(i) + 0.5) * 2.0 / kViewCount;
        const double r = std::sqrt(std::max(0.0, 1.0 - y * y));
        const double theta = phase + static_cast<double>(i) * golden;
        const Vec3 dir{r * std::cos(theta), y, r * std::sin(theta)};
        Camera camera = lookAtCamera(static_cast<std::uint64_t>(i + 1), centre + dir * dist,
                                     centre, {0, 1, 0}, 256, 256, 280.0);
        rendered.push_back(renderView(camera, bvh, 70.0));
        BakeSourceView view;
        view.camera = camera;
        view.pyramid = &rendered.back().pyramid;
        view.depthMap = rendered.back().depth.data();
        views.push_back(view);
    }
    const auto rigEnd = std::chrono::steady_clock::now();

    BakeStats bakeStats;
    const auto bakeStart = std::chrono::steady_clock::now();
    Texture texture = bakeTexture(mesh, layout, views.data(), views.size(), BakeOptions{}, &bakeStats);
    const auto bakeEnd = std::chrono::steady_clock::now();
    const TextureMetrics metrics =
        evaluateTexture(mesh, layout, texture, views.data(), views.size(), nullptr, 0);
    const auto evalEnd = std::chrono::steady_clock::now();

    const auto exportStart = std::chrono::steady_clock::now();
    arcmesh::app::surface::GlbRequest glbRequest;
    glbRequest.output = glbPath;
    glbRequest.metricScale = false;
    glbRequest.exportPolicy = "preserve";
    for (const auto& view : views) {
        glbRequest.textureSourceIds.push_back(view.camera.id);
    }
    const arcmesh::app::surface::ExportResult exported =
        arcmesh::app::surface::exportGlbChecked(mesh, layout, texture, glbRequest);
    const auto exportEnd = std::chrono::steady_clock::now();

    std::string glbJson = "null";
    if (exported.ok) {
        const GlbValidation validation = validateGlb(glbPath);
        const GlbGeometry geo = readGlbGeometry(glbPath);
        std::string errorsJson = "[";
        for (std::size_t i = 0; i < validation.errors.size(); ++i) {
            errorsJson += (i ? "," : "") + q(validation.errors[i]);
        }
        errorsJson += "]";
        std::string warningsJson = "[";
        for (std::size_t i = 0; i < exported.report.warnings.size(); ++i) {
            warningsJson += (i ? "," : "") + q(exported.report.warnings[i]);
        }
        warningsJson += "]";
        glbJson = "{\"ok\":true,\"bytes\":" + std::to_string(exported.report.bytes) +
                  ",\"vertices\":" + std::to_string(exported.report.vertices) +
                  ",\"triangles\":" + std::to_string(exported.report.triangles) +
                  ",\"textureWidth\":" + std::to_string(exported.report.textureWidth) +
                  ",\"textureHeight\":" + std::to_string(exported.report.textureHeight) +
                  ",\"pngBytes\":" + std::to_string(exported.report.pngBytes) +
                  ",\"indicesUint16\":" + (exported.report.indicesUint16 ? "true" : "false") +
                  ",\"inferredFaces\":" + std::to_string(exported.report.inferredFaces) +
                  ",\"warnings\":" + warningsJson +
                  ",\"validateOk\":" + (validation.ok ? "true" : "false") +
                  ",\"validateErrors\":" + errorsJson +
                  ",\"validateVertices\":" + std::to_string(validation.vertices) +
                  ",\"validateTriangles\":" + std::to_string(validation.triangles) +
                  ",\"maxNormalError\":" + fmt(validation.maxNormalError) +
                  ",\"majorityOnlyTriangles\":" + std::to_string(validation.majorityOnlyTriangles) +
                  ",\"uvOutOfRange\":" + std::to_string(validation.uvOutOfRange) +
                  ",\"geoPositions\":" + std::to_string(geo.positions.size()) +
                  ",\"geoTriangles\":" + std::to_string(geo.indices.size() / 3) +
                  ",\"geoPngBytes\":" + std::to_string(geo.png.size()) + "}";
    } else {
        glbJson = "{\"ok\":false,\"refusal\":" + q(exported.refusal) + "}";
    }
    const auto totalEnd = std::chrono::steady_clock::now();

    std::ofstream runOut(outDir + "/run.json");
    runOut << "{\"case\":" << q(caseName)
           << ",\"meshVertices\":" << mesh.vertices.size()
           << ",\"meshTriangles\":" << mesh.triangles.size()
           << ",\"atlasWidth\":" << layout.width
           << ",\"atlasHeight\":" << layout.height
           << ",\"atlasBuildMs\":" << fmt(millis(atlasStart, atlasEnd))
           << ",\"validateMs\":" << fmt(millis(atlasEnd, validateEnd))
           << ",\"validatePass\":" << (validatePass ? "true" : "false")
           << ",\"validateError\":" << q(validateError)
           << ",\"layoutHash\":" << q(fullHash)
           << ",\"geomHash\":" << q(geomHash)
           << ",\"rigRenderMs\":" << fmt(millis(rigStart, rigEnd))
           << ",\"bakeMs\":" << fmt(millis(bakeStart, bakeEnd))
           << ",\"evaluateMs\":" << fmt(millis(bakeEnd, evalEnd))
           << ",\"exportMs\":" << fmt(millis(exportStart, exportEnd))
           << ",\"totalMs\":" << fmt(millis(totalStart, totalEnd))
           << ",\"peakRssMb\":" << fmt(peakRssMb())
           << ",\"bakeStats\":" << bakeStatsJson(bakeStats)
           << ",\"metrics\":" << metricsJson(metrics)
           << ",\"layoutMaxDistortion\":" << fmt(layout.maxDistortion)
           << ",\"layoutMeanDistortion\":" << fmt(layout.meanDistortion)
           << ",\"layoutCoverage\":" << fmt(layout.coverage)
           << ",\"layoutTexelsPerUnit\":" << fmt(layout.texelsPerUnit)
           << ",\"layoutFlippedTriangles\":" << layout.flippedTriangles
           << ",\"duplicateVertices\":" << layout.duplicateVertices
           << ",\"charting\":" << chartingJson(layout.charting)
           << ",\"glb\":" << glbJson
           << "}\n";

    std::ofstream layoutOut(outDir + "/layout.json");
    layoutOut << layoutJson(layout);
    return (validatePass && exported.ok) ? 0 : 1;
}

// ------------------------------------------------------------------ controls

struct HandSpec {
    std::string name;
    std::vector<std::pair<double, double>> pool; // texel coordinates
    std::vector<std::array<std::uint32_t, 3>> tris;
    std::vector<std::uint32_t> chartOf;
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
            const double x0 = static_cast<double>(layout.vertices[tri[0]].uv.u) * kSize;
            const double y0 = static_cast<double>(layout.vertices[tri[0]].uv.v) * kSize;
            const double x1 = static_cast<double>(layout.vertices[tri[1]].uv.u) * kSize;
            const double y1 = static_cast<double>(layout.vertices[tri[1]].uv.v) * kSize;
            const double x2 = static_cast<double>(layout.vertices[tri[2]].uv.u) * kSize;
            const double y2 = static_cast<double>(layout.vertices[tri[2]].uv.v) * kSize;
            area = static_cast<float>(std::fabs(
                0.5 * ((x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0))));
        }
        layout.triangleArea.push_back(area);
        chartWorldArea[spec.chartOf[slot]] += static_cast<double>(area);
        ++chartCount[spec.chartOf[slot]];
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
        layout.charts.push_back(chart);
        rectArea += chart.texelArea;
        first += chartCount[c];
    }
    layout.coverage = rectArea / (static_cast<double>(kSize) * kSize);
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

struct QuadScene {
    Mesh mesh;
    AtlasLayout layout;
    std::deque<std::unique_ptr<Pyramid>> pyramids;
    std::vector<BakeSourceView> views;
};

QuadScene makeQuadScene(bool zeroNormals)
{
    QuadScene scene;
    const Vec3 normal = zeroNormals ? Vec3{} : Vec3{0.0, 0.0, 1.0};
    addVertex(scene.mesh, {-1.0, -1.0, 0.0}, normal);
    addVertex(scene.mesh, {1.0, -1.0, 0.0}, normal);
    addVertex(scene.mesh, {1.0, 1.0, 0.0}, normal);
    addVertex(scene.mesh, {-1.0, 1.0, 0.0}, normal);
    scene.mesh.triangles.push_back({0, 1, 2});
    scene.mesh.triangles.push_back({0, 2, 3});

    AtlasLayout& layout = scene.layout;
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

    scene.pyramids.push_back(constPyramid(256, 256));
    scene.pyramids.push_back(constPyramid(256, 256));
    BakeSourceView front;
    front.camera = lookAtCamera(1, {0, 0, 5}, {0, 0, 0}, {0, 1, 0}, 256, 256, 280.0);
    front.pyramid = scene.pyramids[0].get();
    BakeSourceView back;
    back.camera = lookAtCamera(2, {0, 0, -5}, {0, 0, 0}, {0, 1, 0}, 256, 256, 280.0);
    back.pyramid = scene.pyramids[1].get();
    scene.views = {front, back};
    return scene;
}

std::string visibilityControlsJson()
{
    QuadScene scene = makeQuadScene(false);
    const Texture texture = bakeTexture(scene.mesh, scene.layout, scene.views.data(), 2, BakeOptions{});
    const TextureMetrics clean =
        evaluateTexture(scene.mesh, scene.layout, texture, scene.views.data(), 2, nullptr, 0);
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
        evaluateTexture(scene.mesh, scene.layout, corruptedBack, scene.views.data(), 2, nullptr, 0);
    const TextureMetrics missingMetrics =
        evaluateTexture(scene.mesh, scene.layout, corruptedMissing, scene.views.data(), 2, nullptr, 0);

    QuadScene zeroScene = makeQuadScene(true);
    const Texture zeroTexture =
        bakeTexture(zeroScene.mesh, zeroScene.layout, zeroScene.views.data(), 2, BakeOptions{});
    const TextureMetrics zeroMetrics =
        evaluateTexture(zeroScene.mesh, zeroScene.layout, zeroTexture, zeroScene.views.data(), 2,
                        nullptr, 0);
    std::size_t zeroValid = 0;
    for (const std::uint8_t v : zeroTexture.valid) {
        if (v != 0) {
            ++zeroValid;
        }
    }

    return std::string("{\"name\":\"visibility\",\"cleanValid\":") + std::to_string(validCount) +
           ",\"cleanLeaked\":" + std::to_string(clean.leakedTexels) +
           ",\"cleanObserved\":" + std::to_string(clean.observedTexels) +
           ",\"backLeaked\":" + std::to_string(backMetrics.leakedTexels) +
           ",\"backObserved\":" + std::to_string(backMetrics.observedTexels) +
           ",\"backLeakedFromOcclusion\":" + std::to_string(backMetrics.leakedTexelsFromOcclusion) +
           ",\"missingLeaked\":" + std::to_string(missingMetrics.leakedTexels) +
           ",\"missingObserved\":" + std::to_string(missingMetrics.observedTexels) +
           ",\"zeroNormalValid\":" + std::to_string(zeroValid) +
           ",\"zeroNormalLeaked\":" + std::to_string(zeroMetrics.leakedTexels) +
           ",\"zeroNormalObserved\":" + std::to_string(zeroMetrics.observedTexels) + "}";
}

std::string meshCaseJson(const std::string& name, const Mesh& mesh, const AtlasOptions& options)
{
    const auto start = std::chrono::steady_clock::now();
    AtlasLayout layout = buildAtlas(mesh, options);
    const auto built = std::chrono::steady_clock::now();
    std::string error;
    const bool valid = validateAtlas(layout, &error);
    std::string fullHash;
    std::string geomHash;
    layoutHashes(layout, fullHash, geomHash);
    return "{\"name\":" + q(name) + ",\"kind\":\"mesh\"" +
           ",\"meshTriangles\":" + std::to_string(mesh.triangles.size()) +
           ",\"buildMs\":" + fmt(millis(start, built)) +
           ",\"validatePass\":" + (valid ? "true" : "false") +
           ",\"validateError\":" + q(error) +
           ",\"layoutHash\":" + q(fullHash) +
           ",\"geomHash\":" + q(geomHash) +
           ",\"charting\":" + chartingJson(layout.charting) + "}";
}

int runControls(const std::string& outPath)
{
    std::vector<std::string> cases;
    const std::array<std::uint32_t, 4> kFullRect = {4, 4, 56, 56};
    const auto hand = [&cases](const HandSpec& spec) {
        const AtlasLayout layout = buildHand(spec);
        std::string error;
        const bool valid = validateAtlas(layout, &error);
        cases.push_back("{\"name\":" + q(spec.name) + ",\"kind\":\"hand\"" +
                        ",\"validatePass\":" + (valid ? "true" : "false") +
                        ",\"validateError\":" + q(error) + "}");
    };
    hand({"H01_shared_edge_clean",
          {{8, 8}, {24, 8}, {24, 24}, {8, 24}},
          {{0, 1, 3}, {1, 2, 3}},
          {0, 0},
          {kFullRect}});
    hand({"H02_vertex_touch_clean",
          {{8, 8}, {20, 8}, {8, 20}, {32, 20}, {20, 20}},
          {{0, 1, 2}, {1, 3, 4}},
          {0, 0},
          {kFullRect}});
    hand({"H04_identical_overlap",
          {{8, 8}, {32, 8}, {8, 32}},
          {{0, 1, 2}, {0, 1, 2}},
          {0, 0},
          {kFullRect}});
    hand({"H05_nested_overlap",
          {{8, 8}, {40, 8}, {8, 40}, {16, 16}, {24, 16}, {16, 24}},
          {{0, 1, 2}, {3, 4, 5}},
          {0, 0},
          {kFullRect}});
    hand({"H06_crossing_overlap",
          {{8, 16}, {40, 16}, {24, 40}, {24, 8}, {40, 40}, {8, 40}},
          {{0, 1, 2}, {3, 4, 5}},
          {0, 0},
          {kFullRect}});
    hand({"H07_subtexel_nested_overlap",
          {{8, 8}, {40, 8}, {8, 40}, {20, 20}, {20.5, 20}, {20, 20.5}},
          {{0, 1, 2}, {3, 4, 5}},
          {0, 0},
          {kFullRect}});
    hand({"H08_vertex_on_edge_overlap",
          {{8, 8}, {40, 8}, {8, 40}, {16, 16}, {64, 0}, {0, 64}},
          {{0, 1, 2}, {3, 4, 5}},
          {0, 0},
          {kFullRect}});
    hand({"H09_repeated_vertex_clean",
          {{8, 8}, {40, 8}, {8, 40}, {16, 16}, {24, 24}},
          {{0, 1, 2}, {3, 3, 4}},
          {0, 0},
          {kFullRect}});
    hand({"H10_partial_edge_same_side_overlap",
          {{8, 8}, {32, 8}, {8, 32}, {16, 8}, {40, 8}, {16, 24}},
          {{0, 1, 2}, {3, 4, 5}},
          {0, 0},
          {kFullRect}});

    AtlasOptions options;
    options.targetAtlasSize = 256;
    options.gutter = 4;
    cases.push_back(meshCaseJson("M_flat_grid", makeGridMesh(288), options));
    cases.push_back(meshCaseJson("M_helicoid_fold", makeHelicoidMesh(1280), options));
    cases.push_back(visibilityControlsJson());

    std::ofstream out(outPath);
    out << "{\"controls\":[";
    for (std::size_t i = 0; i < cases.size(); ++i) {
        if (i) out << ",";
        out << cases[i];
    }
    out << "]}\n";
    return 0;
}

} // namespace

int main(int argc, char** argv)
{
    try {
        if (argc >= 3 && std::string(argv[1]) == "controls") {
            return runControls(argv[2]);
        }
        if (argc >= 7 && std::string(argv[1]) == "atlas-ply") {
            const PlyReadResult read = readPly(argv[2]);
            if (read.mesh.triangles.empty()) {
                std::fprintf(stderr, "empty mesh from %s\n", argv[2]);
                return 1;
            }
            return atlasMode(read.mesh, argv[2], argv[3],
                             static_cast<std::uint32_t>(std::stoul(argv[4])),
                             static_cast<std::uint32_t>(std::stoul(argv[5])), argv[6]);
        }
        if (argc >= 8 && std::string(argv[1]) == "atlas-synth") {
            Mesh mesh = makeSynth(argv[2], static_cast<std::uint32_t>(std::stoul(argv[3])));
            return atlasMode(mesh, std::string(argv[2]) + "-" + argv[3], argv[4],
                             static_cast<std::uint32_t>(std::stoul(argv[5])),
                             static_cast<std::uint32_t>(std::stoul(argv[6])), argv[7]);
        }
        if (argc >= 6 && std::string(argv[1]) == "full-ply") {
            const PlyReadResult read = readPly(argv[2]);
            if (read.mesh.triangles.empty()) {
                std::fprintf(stderr, "empty mesh from %s\n", argv[2]);
                return 1;
            }
            return fullMode(read.mesh, argv[2], argv[3], argv[4],
                            static_cast<std::uint32_t>(std::stoul(argv[5])));
        }
        if (argc >= 7 && std::string(argv[1]) == "full-synth") {
            Mesh mesh = makeSynth(argv[2], static_cast<std::uint32_t>(std::stoul(argv[3])));
            return fullMode(mesh, std::string(argv[2]) + "-" + argv[3], argv[4], argv[5],
                            static_cast<std::uint32_t>(std::stoul(argv[6])));
        }
    } catch (const std::exception& exception) {
        std::fprintf(stderr, "atlas_perf_probe exception: %s\n", exception.what());
        return 1;
    }
    std::fprintf(stderr,
                 "usage:\n"
                 "  atlas_perf_probe controls <out.json>\n"
                 "  atlas_perf_probe atlas-ply <ply> <out.json> <atlasSize> <minChart> <compact|oneshot>\n"
                 "  atlas_perf_probe atlas-synth <kind> <targetTris> <out.json> <atlasSize> <minChart> <compact|oneshot>\n"
                 "  atlas_perf_probe full-ply <ply> <outdir> <glbPath> <atlasSize>\n"
                 "  atlas_perf_probe full-synth <kind> <targetTris> <outdir> <glbPath> <atlasSize>\n");
    return 64;
}
