// Texture-release probe: production textured-GLB path measurement on the
// two retained W66-diag synthetic PLYs with a fresh synthetic sphere rig.
//
// One binary, production sources only. Modes:
//   controls <out.json>
//     Hand layouts through validateAtlas (clean shared edge / vertex touch /
//     repeated vertex; identical / nested / crossing / sub-texel /
//     vertex-on-edge overlaps), helicoid + flat-grid meshes through
//     buildAtlas, a clean quad bake/evaluate with corrupt-source positive
//     controls, and an all-zero-vertex-normal quad bake/evaluate agreement
//     control (the bake's geometric fallback vs the evaluator).
//   run <ply> <outdir> <glbPath>
//     readPly -> buildAtlasCompact (1024, gutter 4, derived density) ->
//     validateAtlas -> 24-view Fibonacci sphere rig (phase 197 deg, 256px,
//     BVH ray-rendered wallpaper colour + camera-z depth) -> bakeTexture
//     (defaults) -> evaluateTexture -> measureViewVisibility (stride 1) ->
//     writer-replica per-component census + geometric-shadow classification
//     of covered-but-unpainted texels -> exportGlbChecked("preserve") ->
//     validateGlb / readGlbGeometry. Writes <outdir>/run.json and
//     <outdir>/layout.json; the GLB goes to <glbPath>.
//
// Layout in Docs/07_validation/texture-release/PLAN.md.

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

// Smooth world-space colour (same form as tests/testkit wallpaper): a pure
// function of the surface point, so every view renders the same colour at
// the same point and seam/sharpness measure the baker, not the fixture.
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

// ------------------------------------------------------------- components

struct Dsu {
    std::vector<std::uint32_t> parent;
    explicit Dsu(std::size_t n) : parent(n) { for (std::size_t i = 0; i < n; ++i) parent[i] = static_cast<std::uint32_t>(i); }
    std::uint32_t find(std::uint32_t x)
    {
        while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
        return x;
    }
    void unite(std::uint32_t a, std::uint32_t b)
    {
        a = find(a); b = find(b);
        if (a != b) parent[b] = a;
    }
};

// Vertex-connectivity components (same definition as mesh_audit).
std::vector<std::uint32_t> triangleComponents(const Mesh& mesh)
{
    Dsu dsu(mesh.triangles.size());
    std::unordered_map<std::uint32_t, std::uint32_t> firstTriOfVertex;
    for (std::size_t t = 0; t < mesh.triangles.size(); ++t) {
        for (const std::uint32_t v : mesh.triangles[t]) {
            const auto [it, inserted] = firstTriOfVertex.emplace(v, static_cast<std::uint32_t>(t));
            if (!inserted) {
                dsu.unite(static_cast<std::uint32_t>(t), it->second);
            }
        }
    }
    std::vector<std::uint32_t> comp(mesh.triangles.size());
    for (std::size_t t = 0; t < mesh.triangles.size(); ++t) {
        comp[t] = dsu.find(static_cast<std::uint32_t>(t));
    }
    return comp;
}

// ------------------------------------------------------------ writer census

struct CensusResult {
    std::size_t covered = 0;
    std::size_t unsupportedGeom = 0;   // no view passes the geometric-normal shadow test
    std::size_t fnNormalCandidate = 0; // geometric passes somewhere, interpolated nowhere
    std::size_t otherBlocked = 0;      // both pass somewhere (mesh-ray / depth / disagreement)
    std::size_t degenerateGeom = 0;    // zero-area source triangle
    // Per component (index = dense component id sorted by face count desc):
    struct Comp {
        std::size_t faces = 0;
        std::size_t covered = 0;
        std::size_t valid = 0;
    };
    std::vector<Comp> comps;
};

CensusResult writerCensus(const Mesh& mesh, const AtlasLayout& layout, const Texture& texture,
                          const std::vector<BakeSourceView>& views, const TriangleBvh& bvh)
{
    CensusResult result;
    const std::vector<std::uint32_t> triComp = triangleComponents(mesh);
    // Dense ids sorted by face count descending (ties: smaller root first).
    std::map<std::uint32_t, std::size_t> facesOf;
    for (std::size_t t = 0; t < triComp.size(); ++t) {
        ++facesOf[triComp[t]];
    }
    std::vector<std::pair<std::uint32_t, std::size_t>> roots(facesOf.begin(), facesOf.end());
    std::sort(roots.begin(), roots.end(), [](const auto& a, const auto& b) {
        return a.second != b.second ? a.second > b.second : a.first < b.first;
    });
    std::unordered_map<std::uint32_t, std::uint32_t> denseOf;
    for (std::size_t i = 0; i < roots.size(); ++i) {
        denseOf[roots[i].first] = static_cast<std::uint32_t>(i);
        CensusResult::Comp comp;
        comp.faces = roots[i].second;
        result.comps.push_back(comp);
    }

    const std::int32_t kNone = -1;
    std::vector<std::int32_t> ownerSlot(static_cast<std::size_t>(layout.width) * layout.height, kNone);
    const double width = static_cast<double>(layout.width);
    const double height = static_cast<double>(layout.height);
    for (std::size_t slot = 0; slot < layout.triangles.size(); ++slot) {
        const auto& tri = layout.triangles[slot];
        double ax = 0.0, ay = 0.0, bx = 0.0, by = 0.0, cx = 0.0, cy = 0.0;
        const double xs[3] = {layout.vertices[tri[0]].uv.u, layout.vertices[tri[1]].uv.u,
                              layout.vertices[tri[2]].uv.u};
        const double ys[3] = {layout.vertices[tri[0]].uv.v, layout.vertices[tri[1]].uv.v,
                              layout.vertices[tri[2]].uv.v};
        ax = xs[0]; ay = ys[0]; bx = xs[1]; by = ys[1]; cx = xs[2]; cy = ys[2];
        const double determinant = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay);
        if (!(std::fabs(determinant) > 0.0)) {
            continue;
        }
        const double inverseDeterminant = 1.0 / determinant;
        const double minU = std::min({ax, bx, cx});
        const double maxU = std::max({ax, bx, cx});
        const double minV = std::min({ay, by, cy});
        const double maxV = std::max({ay, by, cy});
        const auto firstX = static_cast<std::int64_t>(std::floor(minU * width - 0.5));
        const auto lastX = static_cast<std::int64_t>(std::ceil(maxU * width - 0.5));
        const auto firstY = static_cast<std::int64_t>(std::floor(minV * height - 0.5));
        const auto lastY = static_cast<std::int64_t>(std::ceil(maxV * height - 0.5));
        for (std::int64_t y = std::max<std::int64_t>(firstY, 0);
             y <= std::min<std::int64_t>(lastY, static_cast<std::int64_t>(layout.height) - 1); ++y) {
            const double v = (static_cast<double>(y) + 0.5) / height;
            for (std::int64_t x = std::max<std::int64_t>(firstX, 0);
                 x <= std::min<std::int64_t>(lastX, static_cast<std::int64_t>(layout.width) - 1); ++x) {
                const double u = (static_cast<double>(x) + 0.5) / width;
                const double baryB = ((cy - ay) * (u - ax) - (cx - ax) * (v - ay)) * inverseDeterminant;
                const double baryC = ((bx - ax) * (v - ay) - (by - ay) * (u - ax)) * inverseDeterminant;
                const double baryA = 1.0 - baryB - baryC;
                if (!(baryA >= 0.0) || !(baryB >= 0.0) || !(baryC >= 0.0)) {
                    continue;
                }
                const std::size_t texel =
                    static_cast<std::size_t>(y) * layout.width + static_cast<std::size_t>(x);
                if (ownerSlot[texel] != kNone) {
                    continue; // writer rule: first slot wins
                }
                ownerSlot[texel] = static_cast<std::int32_t>(slot);
            }
        }
    }

    const BakeOptions shadowOptions{};
    for (std::size_t texel = 0; texel < ownerSlot.size(); ++texel) {
        const std::int32_t slot = ownerSlot[texel];
        if (slot == kNone) {
            continue;
        }
        ++result.covered;
        const std::uint32_t sourceTri = layout.chartTriangles[static_cast<std::size_t>(slot)];
        const std::uint32_t dense = denseOf[triComp[sourceTri]];
        result.comps[dense].covered += 1;
        const bool valid = texel < texture.valid.size() && texture.valid[texel] != 0;
        if (valid) {
            result.comps[dense].valid += 1;
            continue;
        }
        // Recompute the writer's sample for this texel.
        const auto& tri = layout.triangles[static_cast<std::size_t>(slot)];
        const auto& c0 = layout.vertices[tri[0]];
        const auto& c1 = layout.vertices[tri[1]];
        const auto& c2 = layout.vertices[tri[2]];
        const Vec3& p0 = mesh.vertices[c0.sourceVertex].position;
        const Vec3& p1 = mesh.vertices[c1.sourceVertex].position;
        const Vec3& p2 = mesh.vertices[c2.sourceVertex].position;
        const double ax = c0.uv.u, ay = c0.uv.v;
        const double bx = c1.uv.u, by = c1.uv.v;
        const double cx = c2.uv.u, cy = c2.uv.v;
        const double determinant = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay);
        if (!(std::fabs(determinant) > 0.0)) {
            ++result.degenerateGeom;
            continue;
        }
        const double inverseDeterminant = 1.0 / determinant;
        const std::uint32_t tx = static_cast<std::uint32_t>(texel % layout.width);
        const std::uint32_t ty = static_cast<std::uint32_t>(texel / layout.width);
        const double u = (static_cast<double>(tx) + 0.5) / width;
        const double v = (static_cast<double>(ty) + 0.5) / height;
        const double baryB = ((cy - ay) * (u - ax) - (cx - ax) * (v - ay)) * inverseDeterminant;
        const double baryC = ((bx - ax) * (v - ay) - (by - ay) * (u - ax)) * inverseDeterminant;
        const double baryA = 1.0 - baryB - baryC;
        const Vec3 world = p0 * baryA + p1 * baryB + p2 * baryC;
        const Vec3 geometricRaw = cross(p1 - p0, p2 - p0);
        const double geometricLength = norm(geometricRaw);
        if (!(geometricLength > 0.0)) {
            ++result.degenerateGeom;
            continue;
        }
        const Vec3 geometric = geometricRaw / geometricLength;
        Vec3 interpolated = mesh.vertices[c0.sourceVertex].normal * baryA +
                            mesh.vertices[c1.sourceVertex].normal * baryB +
                            mesh.vertices[c2.sourceVertex].normal * baryC;
        const double interpolatedLength = norm(interpolated);
        interpolated = interpolatedLength > 0.0 ? interpolated / interpolatedLength : geometric;
        // Shadow test with the bake's own context (depth map + mesh ray,
        // skipping the owner triangle): the only difference from the bake
        // is the normal substituted. Without the mesh context a texel
        // behind other geometry passes the depth slack and lands in
        // "other" instead of "unsupported", which hides the taxonomy.
        VisibilityContext context;
        context.mesh = &bvh;
        context.surface = &mesh;
        context.skipTriangle = sourceTri;
        bool geomVisible = false;
        bool interpVisible = false;
        for (const auto& view : views) {
            if (!geomVisible &&
                testVisibility(view, world, geometric, shadowOptions, &context) == Visibility::visible) {
                geomVisible = true;
            }
            if (!interpVisible &&
                testVisibility(view, world, interpolated, shadowOptions, &context) == Visibility::visible) {
                interpVisible = true;
            }
            if (geomVisible && interpVisible) {
                break;
            }
        }
        if (!geomVisible) {
            ++result.unsupportedGeom;
        } else if (!interpVisible) {
            ++result.fnNormalCandidate;
        } else {
            ++result.otherBlocked;
        }
    }
    return result;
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

void addVertex(Mesh& mesh, const Vec3& position, const Vec3& normal)
{
    MeshVertex vertex;
    vertex.position = position;
    vertex.normal = normal;
    mesh.vertices.push_back(vertex);
}

Mesh makeGrid(std::uint32_t nx, std::uint32_t ny, double step)
{
    Mesh mesh;
    for (std::uint32_t j = 0; j <= ny; ++j) {
        for (std::uint32_t i = 0; i <= nx; ++i) {
            addVertex(mesh, {static_cast<double>(i) * step, static_cast<double>(j) * step, 0.0},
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

// Two-turn helicoid (W104 control): every triangle normal keeps a positive
// z component, successive turns project onto the same footprint, so a chart
// accepts the whole surface while its projection overlaps itself.
Mesh makeHelicoid()
{
    Mesh mesh;
    constexpr std::uint32_t kTheta = 64;
    constexpr std::uint32_t kRadial = 10;
    const double turns = 4.0 * 3.14159265358979323846;
    const double pitch = 2.0 / turns;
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
    const auto index = [kRadial](std::uint32_t i, std::uint32_t j) { return i * (kRadial + 1) + j; };
    const auto addTriOriented = [&mesh](std::uint32_t a, std::uint32_t b, std::uint32_t c) {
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

std::string meshCaseJson(const std::string& name, const Mesh& mesh, const AtlasOptions& options)
{
    const auto start = std::chrono::steady_clock::now();
    AtlasLayout layout = buildAtlas(mesh, options);
    const auto built = std::chrono::steady_clock::now();
    std::string error;
    const bool valid = validateAtlas(layout, &error);
    return "{\"name\":" + q(name) + ",\"kind\":\"mesh\"" +
           ",\"meshTriangles\":" + std::to_string(mesh.triangles.size()) +
           ",\"buildMs\":" + fmt(millis(start, built)) +
           ",\"validatePass\":" + (valid ? "true" : "false") +
           ",\"validateError\":" + q(error) + ",\"layout\":" + layoutJson(layout) + "}";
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

// Quad scene used by the visibility and zero-normal controls. When
// zeroNormals is set every vertex normal is the zero vector, so the bake
// must fall back to the geometric normal everywhere.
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
                        ",\"validateError\":" + q(error) + ",\"layout\":" + layoutJson(layout) + "}");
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
    cases.push_back(meshCaseJson("M_flat_grid", makeGrid(12, 12, 0.25), options));
    cases.push_back(meshCaseJson("M_helicoid_fold", makeHelicoid(), options));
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

// ------------------------------------------------------------------ run mode

int runMode(const std::string& plyPath, const std::string& outDir, const std::string& glbPath)
{
    const auto totalStart = std::chrono::steady_clock::now();
    const PlyReadResult read = readPly(plyPath);
    const Mesh& mesh = read.mesh;
    if (mesh.vertices.empty() || mesh.triangles.empty()) {
        std::fprintf(stderr, "empty mesh from %s\n", plyPath.c_str());
        return 1;
    }
    const auto [centre, radius] = bboxCentre(mesh);

    AtlasOptions atlasOptions;
    atlasOptions.targetAtlasSize = 1024;
    atlasOptions.gutter = 4;
    const auto atlasStart = std::chrono::steady_clock::now();
    AtlasLayout layout = buildAtlasCompact(mesh, atlasOptions);
    const auto atlasEnd = std::chrono::steady_clock::now();
    std::string validateError;
    const bool validatePass = validateAtlas(layout, &validateError);

    // Fresh 24-view Fibonacci sphere rig, phase 197 degrees.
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

    const auto censusStart = std::chrono::steady_clock::now();
    const CensusResult census = writerCensus(mesh, layout, texture, views, bvh);
    const auto censusEnd = std::chrono::steady_clock::now();
    std::string compsJson = "[";
    std::size_t eligible = 0;
    std::size_t eligibleFail = 0;
    for (std::size_t i = 0; i < census.comps.size(); ++i) {
        const auto& comp = census.comps[i];
        const double unpainted =
            comp.covered > 0 ? static_cast<double>(comp.covered - comp.valid) /
                                  static_cast<double>(comp.covered)
                             : 0.0;
        const bool isEligible = comp.covered >= 16;
        if (isEligible) {
            ++eligible;
            if (unpainted > 0.01) {
                ++eligibleFail;
            }
        }
        compsJson += (i ? "," : "") + std::string("{\"id\":") + std::to_string(i) +
                     ",\"faces\":" + std::to_string(comp.faces) +
                     ",\"coveredTexels\":" + std::to_string(comp.covered) +
                     ",\"validTexels\":" + std::to_string(comp.valid) +
                     ",\"unpaintedFraction\":" + fmt(unpainted) +
                     ",\"eligible\":" + (isEligible ? "true" : "false") + "}";
    }
    compsJson += "]";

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

    const std::size_t notValidCovered = census.covered -
        [&] { std::size_t v = 0; for (const auto& c : census.comps) v += c.valid; return v; }();

    std::ofstream runOut(outDir + "/run.json");
    runOut << "{\"ply\":" << q(plyPath)
           << ",\"meshVertices\":" << mesh.vertices.size()
           << ",\"meshTriangles\":" << mesh.triangles.size()
           << ",\"centre\":[" << fmt(centre.x) << "," << fmt(centre.y) << "," << fmt(centre.z) << "]"
           << ",\"radius\":" << fmt(radius)
           << ",\"atlasWidth\":" << layout.width
           << ",\"atlasHeight\":" << layout.height
           << ",\"atlasBuildMs\":" << fmt(millis(atlasStart, atlasEnd))
           << ",\"validatePass\":" << (validatePass ? "true" : "false")
           << ",\"validateError\":" << q(validateError)
           << ",\"rigRenderMs\":" << fmt(millis(rigStart, rigEnd))
           << ",\"bakeMs\":" << fmt(millis(bakeStart, bakeEnd))
           << ",\"evaluateMs\":" << fmt(millis(bakeEnd, evalEnd))
           << ",\"visibilityMs\":" << fmt(millis(evalEnd, visEnd))
           << ",\"censusMs\":" << fmt(millis(censusStart, censusEnd))
           << ",\"exportMs\":" << fmt(millis(exportStart, exportEnd))
           << ",\"totalMs\":" << fmt(millis(totalStart, totalEnd))
           << ",\"peakRssMb\":" << fmt(peakRssMb())
           << ",\"visibilityStride\":" << stride
           << ",\"visibilityChosenButHidden\":" << hidden
           << ",\"visibilityChosenByBake\":" << chosen
           << ",\"perViewChosenButHidden\":" << perViewJson
           << ",\"bakeStats\":" << bakeStatsJson(bakeStats)
           << ",\"metrics\":" << metricsJson(metrics)
           << ",\"layoutMaxDistortion\":" << fmt(layout.maxDistortion)
           << ",\"layoutMeanDistortion\":" << fmt(layout.meanDistortion)
           << ",\"layoutCoverage\":" << fmt(layout.coverage)
           << ",\"layoutTexelsPerUnit\":" << fmt(layout.texelsPerUnit)
           << ",\"layoutFlippedTriangles\":" << layout.flippedTriangles
           << ",\"duplicateVertices\":" << layout.duplicateVertices
           << ",\"charting\":" << chartingJson(layout.charting)
           << ",\"censusCoveredTexels\":" << census.covered
           << ",\"censusNotValidCovered\":" << notValidCovered
           << ",\"censusUnsupportedGeom\":" << census.unsupportedGeom
           << ",\"censusFnNormalCandidate\":" << census.fnNormalCandidate
           << ",\"censusOtherBlocked\":" << census.otherBlocked
           << ",\"censusDegenerateGeom\":" << census.degenerateGeom
           << ",\"componentsEligible\":" << eligible
           << ",\"componentsFailingUnpainted\":" << eligibleFail
           << ",\"components\":" << compsJson
           << ",\"glb\":" << glbJson
           << "}\n";

    std::ofstream layoutOut(outDir + "/layout.json");
    layoutOut << layoutJson(layout);
    return exported.ok ? 0 : 1;
}

} // namespace

int main(int argc, char** argv)
{
    try {
        if (argc >= 3 && std::string(argv[1]) == "controls") {
            return runControls(argv[2]);
        }
        if (argc >= 5 && std::string(argv[1]) == "run") {
            return runMode(argv[2], argv[3], argv[4]);
        }
    } catch (const std::exception& exception) {
        std::fprintf(stderr, "texture_release_probe exception: %s\n", exception.what());
        return 1;
    }
    std::fprintf(stderr,
                 "usage:\n"
                 "  texture_release_probe controls <out.json>\n"
                 "  texture_release_probe run <ply> <outdir> <glb>\n");
    return 64;
}
