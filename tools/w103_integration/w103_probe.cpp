// W103: can the unmodified production bake and the unmodified production
// evaluator disagree on the chosen source view of the same texel under
// identical (default) options, and if so why?
//
// Production calls (unmodified, linked from the W65 candidate geometry
// library): bakeTexture, evaluateTexture, testVisibility, project,
// buildAtlasCompact, validateAtlas, readPly, TriangleBvh::build.
//
// Read-only replicas (attribution only, never fed back into production
// calls; the texture evaluated is the texture bakeTexture returned,
// untouched except in the explicitly labelled corrupt controls):
//  - writerScan replicates the owner/sample selection of bake.cpp
//    (slot order, covered[] first-wins, reciprocal-determinant barycentrics,
//    >= 0 acceptance, normalisation with geometric fallback at length 0).
//  - GridReplica + evaluatorSample replicate buildGrid/locateSurface of
//    metrics.cpp (cell registration, slot order per cell, max-min-barycentric
//    winner with the -1e-9 tolerance, zero-length normal kept as-is).
// Parity gates (checked by tools/w103_evaluate.py):
//  - every valid texel's chosen view must pass production testVisibility on
//    the writer replica sample WITH the production mesh context, and
//  - predicted leak / leak-from-occlusion counts from the evaluator replica
//    must equal evaluateTexture's counts exactly.

#include "geometry/atlas.h"
#include "geometry/bake.h"
#include "geometry/bvh.h"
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

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace arcmesh;

constexpr double kInf = std::numeric_limits<double>::infinity();

// ---------------------------------------------------------------- utilities

std::string fmt(double v)
{
    if (!std::isfinite(v)) {
        return "null";
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return buf;
}

std::string q(const std::string& s)
{
    std::string out = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') {
            out += '\\';
        }
        out += c;
    }
    out += '"';
    return out;
}

std::string vecJson(const Vec3& v)
{
    return "[" + fmt(v.x) + "," + fmt(v.y) + "," + fmt(v.z) + "]";
}

const char* verdictName(Visibility v)
{
    switch (v) {
    case Visibility::visible:
        return "visible";
    case Visibility::outsideFrustum:
        return "outsideFrustum";
    case Visibility::behindCamera:
        return "behindCamera";
    case Visibility::backface:
        return "backface";
    case Visibility::occludedByDepth:
        return "occludedByDepth";
    case Visibility::occludedByMesh:
        return "occludedByMesh";
    }
    return "unknown";
}

bool isOcclusion(Visibility v)
{
    return v == Visibility::occludedByDepth || v == Visibility::occludedByMesh;
}

// Incidence cosine exactly as evaluateView computes it, for reporting only.
double incidenceOf(const Camera& camera, const Vec3& world, const Vec3& normalUsed)
{
    const double nl = norm(normalUsed);
    if (!(nl > 0.0)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const Vec3 toCam = camera.worldToCamera.center() - world;
    const double d = norm(toCam);
    if (!(d > 0.0)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return dot(normalUsed / nl, toCam / d);
}

double angleDeg(const Vec3& a, const Vec3& b)
{
    const double la = norm(a);
    const double lb = norm(b);
    if (!(la > 0.0) || !(lb > 0.0)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    double c = dot(a / la, b / lb);
    c = std::clamp(c, -1.0, 1.0);
    return std::acos(c) * 180.0 / 3.14159265358979323846;
}

// ------------------------------------------------------------------- scenes

struct Scene {
    Mesh mesh;
    AtlasLayout layout;
    std::deque<std::unique_ptr<Pyramid>> pyramids; // pointees stay stable
    std::vector<BakeSourceView> views;
    std::vector<SweepPixel> fakeDepth; // kept alive for the P2 control

    std::uint32_t addVert(const Vec3& pos, const Vec3& normal)
    {
        MeshVertex v;
        v.position = pos;
        v.normal = normal;
        mesh.vertices.push_back(v);
        return static_cast<std::uint32_t>(mesh.vertices.size() - 1);
    }
    std::uint32_t addTri(std::uint32_t a, std::uint32_t b, std::uint32_t c)
    {
        mesh.triangles.push_back({a, b, c});
        return static_cast<std::uint32_t>(mesh.triangles.size() - 1);
    }
    std::uint32_t addAtlasVert(std::uint32_t sourceVertex, float u, float v)
    {
        AtlasVertex av;
        av.sourceVertex = sourceVertex;
        av.uv = {u, v};
        layout.vertices.push_back(av);
        return static_cast<std::uint32_t>(layout.vertices.size() - 1);
    }
    void addSlot(std::uint32_t a, std::uint32_t b, std::uint32_t c, std::uint32_t sourceTri)
    {
        layout.triangles.push_back({a, b, c});
        layout.chartTriangles.push_back(sourceTri);
        layout.triangleArea.push_back(1.0f);
    }
    void finishCharts(std::uint32_t width, std::uint32_t height,
                      const std::vector<std::array<std::uint32_t, 4>>& rects)
    {
        layout.width = width;
        layout.height = height;
        layout.sourceChart.assign(mesh.triangles.size(), 0);
        for (std::uint32_t s = 0; s < static_cast<std::uint32_t>(layout.triangles.size()); ++s) {
            const std::uint32_t src = layout.chartTriangles[s];
            if (src < layout.sourceChart.size()) {
                layout.sourceChart[src] = rects.size() == 1 ? 0 : layout.sourceChart[src];
            }
        }
        // Chart ranges are contiguous slot ranges assigned by the caller via
        // setChartForSource; default: one chart covering every slot.
        layout.charts.clear();
        AtlasChart ch;
        ch.firstTriangle = 0;
        ch.triangleCount = static_cast<std::uint32_t>(layout.triangles.size());
        ch.rect = rects.empty() ? std::array<std::uint32_t, 4>{0, 0, width, height} : rects[0];
        layout.charts.push_back(ch);
    }
    void setSourceChart(std::uint32_t sourceTri, std::uint32_t chart)
    {
        if (sourceTri < layout.sourceChart.size()) {
            layout.sourceChart[sourceTri] = chart;
        }
    }
    void setCharts(const std::vector<AtlasChart>& charts) { layout.charts = charts; }

    const Pyramid* addPyramid(std::unique_ptr<Pyramid> p)
    {
        pyramids.push_back(std::move(p));
        return pyramids.back().get();
    }
    void addView(const Camera& camera, const Pyramid* pyramid,
                 const SweepPixel* depthMap = nullptr)
    {
        BakeSourceView v;
        v.camera = camera;
        v.pyramid = pyramid;
        v.depthMap = depthMap;
        v.confidence = nullptr;
        v.exposureScale = 1.0;
        views.push_back(v);
    }
};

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

std::unique_ptr<Pyramid> constPyramid(std::uint32_t w, std::uint32_t h, float r, float g,
                                      float b)
{
    auto p = std::make_unique<Pyramid>();
    PyramidLevel lv;
    lv.image.width = w;
    lv.image.height = h;
    lv.image.rgba.assign(static_cast<std::size_t>(w) * h * 4, 1.0f);
    for (std::size_t i = 0; i < static_cast<std::size_t>(w) * h; ++i) {
        lv.image.rgba[i * 4 + 0] = r;
        lv.image.rgba[i * 4 + 1] = g;
        lv.image.rgba[i * 4 + 2] = b;
    }
    lv.scaleX = 1.0;
    lv.scaleY = 1.0;
    p->levels.push_back(std::move(lv));
    return p;
}

std::unique_ptr<Pyramid> gradientPyramid(std::uint32_t w, std::uint32_t h, std::uint32_t seed)
{
    auto p = std::make_unique<Pyramid>();
    PyramidLevel lv;
    lv.image.width = w;
    lv.image.height = h;
    lv.image.rgba.resize(static_cast<std::size_t>(w) * h * 4);
    for (std::uint32_t y = 0; y < h; ++y) {
        for (std::uint32_t x = 0; x < w; ++x) {
            const std::size_t i = (static_cast<std::size_t>(y) * w + x) * 4;
            const double u = w > 1 ? static_cast<double>(x) / (w - 1) : 0.0;
            const double v = h > 1 ? static_cast<double>(y) / (h - 1) : 0.0;
            lv.image.rgba[i + 0] = static_cast<float>(0.20 + 0.55 * u + 0.05 * ((seed * 7) % 5));
            lv.image.rgba[i + 1] = static_cast<float>(0.20 + 0.55 * v + 0.05 * ((seed * 3) % 5));
            lv.image.rgba[i + 2] = static_cast<float>(0.55 - 0.25 * u * v);
            lv.image.rgba[i + 3] = 1.0f;
        }
    }
    lv.scaleX = 1.0;
    lv.scaleY = 1.0;
    p->levels.push_back(std::move(lv));
    return p;
}

// ------------------------------------------------------- writer replica scan
// Mirrors bake.cpp slot loop (owner + sample only). Formulae are copied
// expression-for-expression from bake.cpp:794-799 (determinant/inverse) and
// :853-880 (barycentrics, world, normal with geometric fallback).

struct SampleInfo {
    bool found = false;
    std::uint32_t slot = 0;
    std::uint32_t chart = 0xffffffffu;
    std::uint32_t srcTri = 0xffffffffu;
    Vec3 world{};
    Vec3 normalRaw{};
    Vec3 normalUsed{};
    double rawLen = 0.0;
    double bary[3] = {0.0, 0.0, 0.0};
    double least = 0.0;
    bool geometricFallback = false;
};

std::vector<SampleInfo> writerScan(const Mesh& mesh, const AtlasLayout& layout)
{
    const std::size_t texels = static_cast<std::size_t>(layout.width) * layout.height;
    std::vector<SampleInfo> out(texels);
    std::vector<std::uint8_t> covered(texels, 0);
    for (std::size_t slot = 0; slot < layout.triangles.size(); ++slot) {
        const auto& uvTri = layout.triangles[slot];
        const auto& c0 = layout.vertices[uvTri[0]];
        const auto& c1 = layout.vertices[uvTri[1]];
        const auto& c2 = layout.vertices[uvTri[2]];
        const double ax = c0.uv.u, ay = c0.uv.v;
        const double bx = c1.uv.u, by = c1.uv.v;
        const double cx = c2.uv.u, cy = c2.uv.v;
        const double determinant = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay);
        if (!(std::fabs(determinant) > 0.0)) {
            continue;
        }
        const double inverseDeterminant = 1.0 / determinant;
        const Vec3 p0 = mesh.vertices[c0.sourceVertex].position;
        const Vec3 p1 = mesh.vertices[c1.sourceVertex].position;
        const Vec3 p2 = mesh.vertices[c2.sourceVertex].position;
        const Vec3 n0 = mesh.vertices[c0.sourceVertex].normal;
        const Vec3 n1 = mesh.vertices[c1.sourceVertex].normal;
        const Vec3 n2 = mesh.vertices[c2.sourceVertex].normal;
        const Vec3 geometricNormal = cross(p1 - p0, p2 - p0);
        const std::uint32_t sourceTriangle =
            slot < layout.chartTriangles.size() ? layout.chartTriangles[slot] : 0xffffffffu;
        std::uint32_t chart = 0xffffffffu;
        if (sourceTriangle != 0xffffffffu && sourceTriangle < layout.sourceChart.size()) {
            chart = layout.sourceChart[sourceTriangle];
        }
        const double minU = std::min(ax, std::min(bx, cx));
        const double maxU = std::max(ax, std::max(bx, cx));
        const double minV = std::min(ay, std::min(by, cy));
        const double maxV = std::max(ay, std::max(by, cy));
        const auto firstX = static_cast<std::int64_t>(
            std::floor(minU * static_cast<double>(layout.width) - 0.5));
        const auto lastX = static_cast<std::int64_t>(
            std::ceil(maxU * static_cast<double>(layout.width) - 0.5));
        const auto firstY = static_cast<std::int64_t>(
            std::floor(minV * static_cast<double>(layout.height) - 0.5));
        const auto lastY = static_cast<std::int64_t>(
            std::ceil(maxV * static_cast<double>(layout.height) - 0.5));
        for (std::int64_t y = std::max<std::int64_t>(firstY, 0);
             y <= std::min<std::int64_t>(lastY, static_cast<std::int64_t>(layout.height) - 1);
             ++y) {
            const double v = (static_cast<double>(y) + 0.5) / static_cast<double>(layout.height);
            for (std::int64_t x = std::max<std::int64_t>(firstX, 0);
                 x <= std::min<std::int64_t>(lastX, static_cast<std::int64_t>(layout.width) - 1);
                 ++x) {
                const double u =
                    (static_cast<double>(x) + 0.5) / static_cast<double>(layout.width);
                const double baryB = ((cy - ay) * (u - ax) - (cx - ax) * (v - ay)) *
                                     inverseDeterminant;
                const double baryC = ((bx - ax) * (v - ay) - (by - ay) * (u - ax)) *
                                     inverseDeterminant;
                const double baryA = 1.0 - baryB - baryC;
                if (!(baryA >= 0.0) || !(baryB >= 0.0) || !(baryC >= 0.0)) {
                    continue;
                }
                const std::size_t texel =
                    static_cast<std::size_t>(y) * layout.width + static_cast<std::size_t>(x);
                if (covered[texel] != 0) {
                    continue;
                }
                covered[texel] = 1;
                SampleInfo& s = out[texel];
                s.found = true;
                s.slot = static_cast<std::uint32_t>(slot);
                s.chart = chart;
                s.srcTri = sourceTriangle;
                s.bary[0] = baryA;
                s.bary[1] = baryB;
                s.bary[2] = baryC;
                s.least = std::min({baryA, baryB, baryC});
                s.world = p0 * baryA + p1 * baryB + p2 * baryC;
                Vec3 interpolated = n0 * baryA + n1 * baryB + n2 * baryC;
                const double len = norm(interpolated);
                s.rawLen = len;
                s.normalRaw = interpolated;
                if (len > 0.0) {
                    s.normalUsed = interpolated / len;
                } else {
                    s.geometricFallback = true;
                    const double gl = norm(geometricNormal);
                    s.normalUsed = gl > 0.0 ? geometricNormal / gl : Vec3{};
                }
            }
        }
    }
    return out;
}

// ----------------------------------------------------- evaluator grid replica
// Mirrors metrics.cpp buildGrid + locateSurface winner rule (no distortion /
// texel-size computation, which do not affect owner or leak logic).

struct GridReplica {
    std::uint32_t cellSize = 8;
    std::uint32_t cellsX = 0;
    std::uint32_t cellsY = 0;
    std::vector<std::uint32_t> offsets;
    std::vector<std::uint32_t> slots;
    std::vector<std::uint32_t> slotChart;
};

GridReplica buildGridReplica(const AtlasLayout& layout)
{
    GridReplica grid;
    if (layout.width == 0 || layout.height == 0 || layout.triangles.empty()) {
        return grid;
    }
    grid.cellSize = 8;
    grid.cellsX = (layout.width + grid.cellSize - 1) / grid.cellSize;
    grid.cellsY = (layout.height + grid.cellSize - 1) / grid.cellSize;
    const std::size_t cellCount = static_cast<std::size_t>(grid.cellsX) * grid.cellsY;
    grid.offsets.assign(cellCount + 1, 0);
    grid.slotChart.assign(layout.triangles.size(), 0);
    for (std::size_t chart = 0; chart < layout.charts.size(); ++chart) {
        const AtlasChart& entry = layout.charts[chart];
        const std::uint64_t end =
            static_cast<std::uint64_t>(entry.firstTriangle) + entry.triangleCount;
        for (std::uint64_t slot = entry.firstTriangle; slot < end; ++slot) {
            if (slot < grid.slotChart.size()) {
                grid.slotChart[slot] = static_cast<std::uint32_t>(chart);
            }
        }
    }
    const double width = static_cast<double>(layout.width);
    const double height = static_cast<double>(layout.height);
    const auto forEachCell = [&](std::uint32_t slot, auto&& action) {
        const auto& triangle = layout.triangles[slot];
        double minU = std::numeric_limits<double>::infinity();
        double minV = std::numeric_limits<double>::infinity();
        double maxU = -std::numeric_limits<double>::infinity();
        double maxV = -std::numeric_limits<double>::infinity();
        for (std::size_t corner = 0; corner < 3; ++corner) {
            if (triangle[corner] >= layout.vertices.size()) {
                return;
            }
            const Uv& uv = layout.vertices[triangle[corner]].uv;
            minU = std::min(minU, static_cast<double>(uv.u));
            maxU = std::max(maxU, static_cast<double>(uv.u));
            minV = std::min(minV, static_cast<double>(uv.v));
            maxV = std::max(maxV, static_cast<double>(uv.v));
        }
        if (!(maxU >= minU) || !(maxV >= minV)) {
            return;
        }
        const auto clampCell = [](double value, std::uint32_t count) {
            return static_cast<std::uint32_t>(
                std::min<double>(std::max<double>(value, 0.0),
                                 static_cast<double>(count) - 1.0));
        };
        const std::uint32_t firstX = clampCell(std::floor(minU * width / grid.cellSize),
                                               grid.cellsX);
        const std::uint32_t lastX =
            clampCell(std::floor(maxU * width / grid.cellSize), grid.cellsX);
        const std::uint32_t firstY = clampCell(std::floor(minV * height / grid.cellSize),
                                               grid.cellsY);
        const std::uint32_t lastY =
            clampCell(std::floor(maxV * height / grid.cellSize), grid.cellsY);
        for (std::uint32_t cellY = firstY; cellY <= lastY; ++cellY) {
            for (std::uint32_t cellX = firstX; cellX <= lastX; ++cellX) {
                action(static_cast<std::size_t>(cellY) * grid.cellsX + cellX);
            }
        }
    };
    for (std::uint32_t slot = 0; slot < layout.triangles.size(); ++slot) {
        forEachCell(slot, [&grid](std::size_t cell) { ++grid.offsets[cell + 1]; });
    }
    for (std::size_t cell = 0; cell < cellCount; ++cell) {
        grid.offsets[cell + 1] += grid.offsets[cell];
    }
    grid.slots.resize(grid.offsets[cellCount]);
    std::vector<std::uint32_t> cursor(grid.offsets.begin(), grid.offsets.end() - 1);
    for (std::uint32_t slot = 0; slot < layout.triangles.size(); ++slot) {
        forEachCell(slot, [&grid, &cursor, slot](std::size_t cell) {
            grid.slots[cursor[cell]++] = slot;
        });
    }
    return grid;
}

struct EvalCandidate {
    std::uint32_t slot = 0;
    double least = 0.0;
};

struct EvalResult {
    SampleInfo winner;
    std::vector<EvalCandidate> candidates; // least >= -1e-9, in grid order
    double secondLeast = -1e30;
};

EvalResult evaluatorSample(const Mesh& mesh, const AtlasLayout& layout,
                           const GridReplica& grid, std::uint32_t x, std::uint32_t y)
{
    EvalResult result;
    if (grid.cellsX == 0 || grid.cellsY == 0) {
        return result;
    }
    const double u = (static_cast<double>(x) + 0.5) / layout.width;
    const double v = (static_cast<double>(y) + 0.5) / layout.height;
    const std::uint32_t cellX = std::min(x / grid.cellSize, grid.cellsX - 1);
    const std::uint32_t cellY = std::min(y / grid.cellSize, grid.cellsY - 1);
    const std::size_t cell = static_cast<std::size_t>(cellY) * grid.cellsX + cellX;
    bool found = false;
    double best = -std::numeric_limits<double>::infinity();
    for (std::uint32_t entry = grid.offsets[cell]; entry < grid.offsets[cell + 1]; ++entry) {
        const std::uint32_t slot = grid.slots[entry];
        const auto& triangle = layout.triangles[slot];
        const Vec3* world[3] = {nullptr, nullptr, nullptr};
        const Vec3* normal[3] = {nullptr, nullptr, nullptr};
        double uvX[3];
        double uvY[3];
        bool usable = true;
        for (std::size_t corner = 0; corner < 3 && usable; ++corner) {
            if (triangle[corner] >= layout.vertices.size()) {
                usable = false;
                break;
            }
            const AtlasVertex& vertex = layout.vertices[triangle[corner]];
            if (vertex.sourceVertex >= mesh.vertices.size()) {
                usable = false;
                break;
            }
            uvX[corner] = vertex.uv.u;
            uvY[corner] = vertex.uv.v;
            world[corner] = &mesh.vertices[vertex.sourceVertex].position;
            normal[corner] = &mesh.vertices[vertex.sourceVertex].normal;
        }
        if (!usable) {
            continue;
        }
        const double denominator = (uvY[1] - uvY[2]) * (uvX[0] - uvX[2]) +
                                   (uvX[2] - uvX[1]) * (uvY[0] - uvY[2]);
        if (denominator == 0.0) {
            continue;
        }
        const double l0 = ((uvY[1] - uvY[2]) * (u - uvX[2]) + (uvX[2] - uvX[1]) * (v - uvY[2])) /
                          denominator;
        const double l1 = ((uvY[2] - uvY[0]) * (u - uvX[2]) + (uvX[0] - uvX[2]) * (v - uvY[2])) /
                          denominator;
        const double l2 = 1.0 - l0 - l1;
        const double least = std::min({l0, l1, l2});
        if (least < -1e-9) {
            continue;
        }
        result.candidates.push_back({slot, least});
        if (least <= best) {
            continue;
        }
        best = least;
        found = true;
        SampleInfo& s = result.winner;
        s.found = true;
        s.slot = slot;
        s.chart = grid.slotChart[slot];
        s.srcTri = slot < layout.chartTriangles.size() ? layout.chartTriangles[slot]
                                                       : 0xffffffffu;
        s.bary[0] = l0;
        s.bary[1] = l1;
        s.bary[2] = l2;
        s.least = least;
        s.world = *world[0] * l0 + *world[1] * l1 + *world[2] * l2;
        const Vec3 blended = *normal[0] * l0 + *normal[1] * l1 + *normal[2] * l2;
        const double length = norm(blended);
        s.rawLen = length;
        s.normalRaw = blended;
        s.normalUsed = length > 0.0 ? blended / length : blended;
    }
    if (result.candidates.size() >= 2) {
        std::vector<double> leasts;
        for (const auto& c : result.candidates) {
            leasts.push_back(c.least);
        }
        std::sort(leasts.begin(), leasts.end(), std::greater<double>());
        result.secondLeast = leasts[1];
    }
    (void)found;
    return result;
}

std::vector<std::uint8_t> rectMask(const AtlasLayout& layout)
{
    const std::size_t texels = static_cast<std::size_t>(layout.width) * layout.height;
    std::vector<std::uint8_t> inside(texels, 0);
    for (const AtlasChart& chart : layout.charts) {
        const std::uint32_t right = std::min(layout.width, chart.rect[0] + chart.rect[2]);
        const std::uint32_t bottom = std::min(layout.height, chart.rect[1] + chart.rect[3]);
        for (std::uint32_t y = std::min(layout.height, chart.rect[1]); y < bottom; ++y) {
            const std::size_t row = static_cast<std::size_t>(y) * layout.width;
            for (std::uint32_t x = std::min(layout.width, chart.rect[0]); x < right; ++x) {
                inside[row + x] = 1;
            }
        }
    }
    return inside;
}

// ------------------------------------------------------------- case runner

struct LeakDump {
    std::uint32_t x = 0, y = 0;
    std::int32_t chosen = -1;
    std::string verdict;
    SampleInfo writer;
    SampleInfo eval;
    bool writerFound = false;
    double worldDist = 0.0;
    double normalAngle = 0.0;
    double incWriter = 0.0;
    double incEval = 0.0;
    double projU = 0.0, projV = 0.0, projDepth = 0.0;
    bool projValid = false;
    std::uint32_t evalCandidates = 0;
    double evalSecondLeast = -1e30;
};

struct CaseResult {
    std::string name;
    std::string kind;
    std::string note;
    std::uint64_t validTexels = 0;
    std::uint64_t writerCovered = 0;
    std::uint64_t gutterTexels = 0;
    std::uint64_t noViewTexels = 0;
    std::uint64_t rejectedOccluded = 0;
    std::uint64_t rejectedBackface = 0;
    std::uint64_t rejectedFrustum = 0;
    std::uint64_t rejectedBehind = 0;
    std::uint64_t leaked = 0;
    std::uint64_t leakedOcc = 0;
    std::uint64_t predLeaks = 0;
    std::uint64_t predLeaksOcc = 0;
    std::uint64_t parityWriterViolations = 0;
    bool parityWriter = true;
    bool parityEval = true;
    std::vector<LeakDump> leaks;
    // census (production mode)
    std::uint64_t censusInRect = 0;
    std::uint64_t censusMultiCandidate = 0;
    std::uint64_t censusStrictOverlap = 0; // secondLeast > 1e-9
    std::uint64_t censusOwnerDifferValid = 0;
    std::uint64_t censusOwnerDifferWorld = 0;  // owner differ, worldDist > 1e-6
    std::uint64_t censusOwnerDifferNormal = 0; // owner differ, angle > 0.01 deg
    std::uint64_t censusValidNoEval = 0;
    std::uint64_t censusWriterRawZeroValid = 0;
    std::uint64_t censusEvalRawZeroValid = 0;
    std::uint64_t censusWriterRawTinyValid = 0; // 0 < rawLen < 1e-9
    std::uint64_t censusWriterRawSmallValid = 0; // 0 < rawLen < 1e-6
    std::uint64_t atlasWidth = 0, atlasHeight = 0;
    std::uint64_t atlasCharts = 0, atlasSlots = 0;
    std::string extraJson; // case-specific raw JSON already-formed fields
};

enum class Corrupt { none, sourceTo, sourceMinus1 };

CaseResult runCase(const std::string& name, const std::string& kind, Scene& scene,
                   const BakeOptions& bakeOptions,
                   const std::vector<BakeSourceView>* evalViewsOverride, Corrupt corrupt,
                   std::int32_t corruptIndex, bool doCensus,
                   const std::string& note = "")
{
    CaseResult out;
    out.name = name;
    out.kind = kind;
    out.note = note;
    const Mesh& mesh = scene.mesh;
    const AtlasLayout& layout = scene.layout;
    out.atlasWidth = layout.width;
    out.atlasHeight = layout.height;
    out.atlasCharts = layout.charts.size();
    out.atlasSlots = layout.triangles.size();

    BakeStats stats;
    Texture texture = bakeTexture(mesh, layout, scene.views.data(), scene.views.size(),
                                  bakeOptions, &stats);
    out.validTexels = stats.validTexels;
    out.gutterTexels = stats.gutterTexels;
    out.noViewTexels = stats.noViewTexels;
    out.rejectedOccluded = stats.rejectedOccluded;
    out.rejectedBackface = stats.rejectedBackface;
    out.rejectedFrustum = stats.rejectedFrustum;
    out.rejectedBehind = stats.rejectedBehindCamera;

    if (corrupt == Corrupt::sourceTo) {
        for (std::size_t i = 0; i < texture.valid.size(); ++i) {
            if (texture.valid[i] != 0) {
                texture.sourceView[i] = corruptIndex;
            }
        }
    } else if (corrupt == Corrupt::sourceMinus1) {
        for (std::size_t i = 0; i < texture.valid.size(); ++i) {
            if (texture.valid[i] != 0) {
                texture.sourceView[i] = -1;
            }
        }
    }

    const std::vector<BakeSourceView>& evalViews =
        evalViewsOverride != nullptr ? *evalViewsOverride : scene.views;
    const TextureMetrics metrics =
        evaluateTexture(mesh, layout, texture, evalViews.data(), evalViews.size(), nullptr, 0);
    out.leaked = metrics.leakedTexels;
    out.leakedOcc = metrics.leakedTexelsFromOcclusion;

    // Replica analysis (read-only).
    TriangleBvh bvh;
    if (!mesh.triangles.empty()) {
        bvh.build(mesh);
    }
    const std::vector<SampleInfo> owners = writerScan(mesh, layout);
    const GridReplica grid = buildGridReplica(layout);
    const std::vector<std::uint8_t> inRect = rectMask(layout);
    const BakeOptions defaults{};
    const std::uint32_t w = layout.width;
    const std::uint32_t h = layout.height;
    std::uint64_t parityViolations = 0;
    const bool untouched = corrupt == Corrupt::none && evalViewsOverride == nullptr &&
                           bakeOptions.minIncidenceCos == defaults.minIncidenceCos &&
                           bakeOptions.occlusionMarginPixels == defaults.occlusionMarginPixels &&
                           bakeOptions.occlusionMarginRelative ==
                               defaults.occlusionMarginRelative;

    for (std::uint32_t y = 0; y < h; ++y) {
        for (std::uint32_t x = 0; x < w; ++x) {
            const std::size_t idx = static_cast<std::size_t>(y) * w + x;
            if (owners[idx].found) {
                ++out.writerCovered;
            }
            if (doCensus && inRect[idx] != 0) {
                ++out.censusInRect;
            }
            const bool valid = idx < texture.valid.size() && texture.valid[idx] != 0;
            const std::int32_t chosen =
                idx < texture.sourceView.size() ? texture.sourceView[idx] : -1;
            EvalResult ev;
            bool haveEval = false;
            if (inRect[idx] != 0) {
                ev = evaluatorSample(mesh, layout, grid, x, y);
                haveEval = ev.winner.found;
            }
            if (doCensus && inRect[idx] != 0) {
                if (ev.candidates.size() >= 2) {
                    ++out.censusMultiCandidate;
                }
                if (ev.secondLeast > 1e-9) {
                    ++out.censusStrictOverlap;
                }
            }
            if (!valid) {
                continue;
            }
            // Writer parity: chosen view must pass production visibility on the
            // writer replica sample with the mesh context (bake's own test).
            const SampleInfo& wInfo = owners[idx];
            if (untouched && chosen >= 0 &&
                static_cast<std::size_t>(chosen) < scene.views.size()) {
                bool ok = false;
                if (wInfo.found) {
                    VisibilityContext ctx;
                    ctx.mesh = &bvh;
                    ctx.surface = &mesh;
                    ctx.skipTriangle = wInfo.srcTri;
                    ok = testVisibility(scene.views[static_cast<std::size_t>(chosen)],
                                        wInfo.world, wInfo.normalUsed, defaults, &ctx) ==
                         Visibility::visible;
                }
                if (!ok) {
                    ++parityViolations;
                }
            }
            if (!haveEval) {
                ++out.censusValidNoEval;
                continue; // production evaluator also skips: no leak predicted
            }
            if (doCensus) {
                if (wInfo.found && wInfo.slot != ev.winner.slot) {
                    ++out.censusOwnerDifferValid;
                    const double wd = norm(ev.winner.world - wInfo.world);
                    if (wd > 1e-6) {
                        ++out.censusOwnerDifferWorld;
                    }
                    const double ang = angleDeg(wInfo.normalUsed, ev.winner.normalUsed);
                    if (std::isfinite(ang) && ang > 0.01) {
                        ++out.censusOwnerDifferNormal;
                    }
                }
                if (wInfo.found && wInfo.rawLen == 0.0) {
                    ++out.censusWriterRawZeroValid;
                }
                if (ev.winner.rawLen == 0.0) {
                    ++out.censusEvalRawZeroValid;
                }
                if (wInfo.found && wInfo.rawLen > 0.0 && wInfo.rawLen < 1e-9) {
                    ++out.censusWriterRawTinyValid;
                }
                if (wInfo.found && wInfo.rawLen > 0.0 && wInfo.rawLen < 1e-6) {
                    ++out.censusWriterRawSmallValid;
                }
            }
            // Predicted leak, mirroring metrics.cpp:567-613 exactly.
            if (chosen < 0 || static_cast<std::size_t>(chosen) >= evalViews.size()) {
                ++out.predLeaks;
                LeakDump d;
                d.x = x; d.y = y; d.chosen = chosen;
                d.verdict = "invalidSourceView";
                d.writer = wInfo; d.writerFound = wInfo.found;
                d.eval = ev.winner;
                d.evalCandidates = static_cast<std::uint32_t>(ev.candidates.size());
                d.evalSecondLeast = ev.secondLeast;
                out.leaks.push_back(d);
                continue;
            }
            const BakeSourceView& view = evalViews[static_cast<std::size_t>(chosen)];
            const Visibility verdict =
                testVisibility(view, ev.winner.world, ev.winner.normalUsed, defaults, nullptr);
            if (verdict != Visibility::visible) {
                ++out.predLeaks;
                if (isOcclusion(verdict)) {
                    ++out.predLeaksOcc;
                }
                LeakDump d;
                d.x = x; d.y = y; d.chosen = chosen;
                d.verdict = verdictName(verdict);
                d.writer = wInfo; d.writerFound = wInfo.found;
                d.eval = ev.winner;
                d.evalCandidates = static_cast<std::uint32_t>(ev.candidates.size());
                d.evalSecondLeast = ev.secondLeast;
                if (wInfo.found) {
                    d.worldDist = norm(ev.winner.world - wInfo.world);
                    d.normalAngle = angleDeg(wInfo.normalUsed, ev.winner.normalUsed);
                    d.incWriter = incidenceOf(scene.views[static_cast<std::size_t>(chosen)].camera,
                                              wInfo.world, wInfo.normalUsed);
                }
                d.incEval = incidenceOf(view.camera, ev.winner.world, ev.winner.normalUsed);
                const ProjectedPoint pp = project(view.camera, ev.winner.world);
                d.projValid = pp.valid;
                d.projU = pp.u; d.projV = pp.v; d.projDepth = pp.depth;
                out.leaks.push_back(d);
            }
        }
    }
    out.parityWriterViolations = parityViolations;
    out.parityWriter = untouched ? (parityViolations == 0) : true;
    out.parityEval = out.predLeaks == out.leaked && out.predLeaksOcc == out.leakedOcc;
    return out;
}

std::string sampleJson(const SampleInfo& s, bool present)
{
    if (!present) {
        return "null";
    }
    char buf[1024];
    std::snprintf(buf, sizeof(buf),
                  "{\"slot\":%u,\"chart\":%u,\"srcTri\":%u,\"world\":%s,"
                  "\"normalRaw\":%s,\"normalUsed\":%s,\"rawLen\":%.17g,"
                  "\"bary\":[%.17g,%.17g,%.17g],\"least\":%.17g,\"geometricFallback\":%s}",
                  s.slot, s.chart, s.srcTri, vecJson(s.world).c_str(),
                  vecJson(s.normalRaw).c_str(), vecJson(s.normalUsed).c_str(), s.rawLen,
                  s.bary[0], s.bary[1], s.bary[2], s.least,
                  s.geometricFallback ? "true" : "false");
    return buf;
}

std::string caseJson(const CaseResult& c)
{
    std::string s = "{";
    s += "\"name\":" + q(c.name) + ",\"kind\":" + q(c.kind) + ",\"note\":" + q(c.note);
    s += ",\"validTexels\":" + std::to_string(c.validTexels);
    s += ",\"writerCovered\":" + std::to_string(c.writerCovered);
    s += ",\"gutterTexels\":" + std::to_string(c.gutterTexels);
    s += ",\"noViewTexels\":" + std::to_string(c.noViewTexels);
    s += ",\"rejectedOccluded\":" + std::to_string(c.rejectedOccluded);
    s += ",\"rejectedBackface\":" + std::to_string(c.rejectedBackface);
    s += ",\"rejectedFrustum\":" + std::to_string(c.rejectedFrustum);
    s += ",\"rejectedBehind\":" + std::to_string(c.rejectedBehind);
    s += ",\"leaked\":" + std::to_string(c.leaked);
    s += ",\"leakedFromOcclusion\":" + std::to_string(c.leakedOcc);
    s += ",\"predLeaks\":" + std::to_string(c.predLeaks);
    s += ",\"predLeaksFromOcclusion\":" + std::to_string(c.predLeaksOcc);
    s += ",\"parityWriter\":" + std::string(c.parityWriter ? "true" : "false");
    s += ",\"parityWriterViolations\":" + std::to_string(c.parityWriterViolations);
    s += ",\"parityEval\":" + std::string(c.parityEval ? "true" : "false");
    s += ",\"atlasWidth\":" + std::to_string(c.atlasWidth);
    s += ",\"atlasHeight\":" + std::to_string(c.atlasHeight);
    s += ",\"atlasCharts\":" + std::to_string(c.atlasCharts);
    s += ",\"atlasSlots\":" + std::to_string(c.atlasSlots);
    s += ",\"censusInRect\":" + std::to_string(c.censusInRect);
    s += ",\"censusMultiCandidate\":" + std::to_string(c.censusMultiCandidate);
    s += ",\"censusStrictOverlap\":" + std::to_string(c.censusStrictOverlap);
    s += ",\"censusOwnerDifferValid\":" + std::to_string(c.censusOwnerDifferValid);
    s += ",\"censusOwnerDifferWorld\":" + std::to_string(c.censusOwnerDifferWorld);
    s += ",\"censusOwnerDifferNormal\":" + std::to_string(c.censusOwnerDifferNormal);
    s += ",\"censusValidNoEval\":" + std::to_string(c.censusValidNoEval);
    s += ",\"censusWriterRawZeroValid\":" + std::to_string(c.censusWriterRawZeroValid);
    s += ",\"censusEvalRawZeroValid\":" + std::to_string(c.censusEvalRawZeroValid);
    s += ",\"censusWriterRawTinyValid\":" + std::to_string(c.censusWriterRawTinyValid);
    s += ",\"censusWriterRawSmallValid\":" + std::to_string(c.censusWriterRawSmallValid);
    if (!c.extraJson.empty()) {
        s += "," + c.extraJson;
    }
    s += ",\"leaks\":[";
    bool first = true;
    for (const LeakDump& d : c.leaks) {
        if (!first) {
            s += ",";
        }
        first = false;
        s += "{\"x\":" + std::to_string(d.x) + ",\"y\":" + std::to_string(d.y);
        s += ",\"chosen\":" + std::to_string(d.chosen);
        s += ",\"verdict\":" + q(d.verdict);
        s += ",\"writer\":" + sampleJson(d.writer, d.writerFound);
        s += ",\"eval\":" + sampleJson(d.eval, true);
        s += ",\"worldDist\":" + fmt(d.worldDist);
        s += ",\"normalAngleDeg\":" + fmt(d.normalAngle);
        s += ",\"incWriter\":" + fmt(d.incWriter);
        s += ",\"incEval\":" + fmt(d.incEval);
        s += ",\"projValid\":" + std::string(d.projValid ? "true" : "false");
        s += ",\"projU\":" + fmt(d.projU) + ",\"projV\":" + fmt(d.projV) +
             ",\"projDepth\":" + fmt(d.projDepth);
        s += ",\"evalCandidates\":" + std::to_string(d.evalCandidates);
        s += ",\"evalSecondLeast\":" + fmt(d.evalSecondLeast);
        s += "}";
    }
    s += "]}";
    return s;
}

// ------------------------------------------------------------- crafted cases

void singleChartRects(Scene& scene, std::uint32_t w, std::uint32_t h)
{
    scene.finishCharts(w, h, {{0, 0, w, h}});
}

Scene frontQuadScene()
{
    Scene s;
    const Vec3 n{0, 0, 1};
    auto v0 = s.addVert({-1, -1, 0}, n);
    auto v1 = s.addVert({1, -1, 0}, n);
    auto v2 = s.addVert({1, 1, 0}, n);
    auto v3 = s.addVert({-1, 1, 0}, n);
    auto t0 = s.addTri(v0, v1, v2);
    auto t1 = s.addTri(v0, v2, v3);
    auto a0 = s.addAtlasVert(v0, 0.1f, 0.1f);
    auto a1 = s.addAtlasVert(v1, 0.9f, 0.1f);
    auto a2 = s.addAtlasVert(v2, 0.9f, 0.9f);
    auto a3 = s.addAtlasVert(v3, 0.1f, 0.9f);
    s.addSlot(a0, a1, a2, t0);
    s.addSlot(a0, a2, a3, t1);
    singleChartRects(s, 32, 32);
    return s;
}

Scene frontTriangleScene(const Vec3& nA, const Vec3& nB, const Vec3& nC)
{
    Scene s;
    auto v0 = s.addVert({0, 0, 0}, nA);
    auto v1 = s.addVert({2, 0, 0}, nB);
    auto v2 = s.addVert({0, 2, 0}, nC);
    auto t0 = s.addTri(v0, v1, v2);
    auto a0 = s.addAtlasVert(v0, 0.0f, 0.0f);
    auto a1 = s.addAtlasVert(v1, 1.0f, 0.0f);
    auto a2 = s.addAtlasVert(v2, 0.0f, 1.0f);
    s.addSlot(a0, a1, a2, t0);
    singleChartRects(s, 8, 8);
    return s;
}

int runCrafted(const std::string& outPath)
{
    std::vector<CaseResult> results;
    const BakeOptions defaults{};

    // C0 clean control.
    {
        Scene s = frontQuadScene();
        Camera cam = lookAtCamera(1, {0, 0, 5}, {0, 0, 0}, {0, 1, 0}, 64, 64, 64.0);
        s.addView(cam, s.addPyramid(constPyramid(64, 64, 0.5f, 0.4f, 0.3f)));
        results.push_back(runCase("C0_clean", "crafted-negative-control", s, defaults,
                                  nullptr, Corrupt::none, -1, true));
    }

    // C1 exact normal cancellation -> bake geometric fallback vs evaluator zero.
    {
        Scene s = frontTriangleScene({0, 0, 2}, {0, 0, -2}, {0, 0, -2});
        Camera cam = lookAtCamera(1, {0.5, 0.5, 5}, {0.5, 0.5, 0}, {0, 1, 0}, 64, 64, 64.0);
        s.addView(cam, s.addPyramid(constPyramid(64, 64, 0.5f, 0.4f, 0.3f)));
        results.push_back(runCase("C1_zeroNormalFallback", "crafted", s, defaults, nullptr,
                                  Corrupt::none, -1, true,
                                  "texels x+y=3 have exact zero interpolated normal"));
    }

    // C1b all-zero vertex normals.
    {
        Scene s = frontTriangleScene({0, 0, 0}, {0, 0, 0}, {0, 0, 0});
        Camera cam = lookAtCamera(1, {0.5, 0.5, 5}, {0.5, 0.5, 0}, {0, 1, 0}, 64, 64, 64.0);
        s.addView(cam, s.addPyramid(constPyramid(64, 64, 0.5f, 0.4f, 0.3f)));
        results.push_back(runCase("C1b_allZeroNormals", "crafted", s, defaults, nullptr,
                                  Corrupt::none, -1, true));
    }

    // C2 shared diagonal, split normals per triangle (duplicated source
    // vertices at the same positions with opposite normals).
    {
        Scene s;
        const Vec3 np{0, 0, 1};
        const Vec3 nm{0, 0, -1};
        auto p0a = s.addVert({-1, -1, 0}, np);
        auto p1 = s.addVert({1, -1, 0}, np);
        auto p2a = s.addVert({1, 1, 0}, np);
        auto p0b = s.addVert({-1, -1, 0}, nm);
        auto p2b = s.addVert({1, 1, 0}, nm);
        auto p3 = s.addVert({-1, 1, 0}, nm);
        auto t0 = s.addTri(p0a, p1, p2a);
        auto t1 = s.addTri(p0b, p2b, p3);
        // UV quad (1/8..7/8): diagonal texel centres lie exactly on the edge.
        auto a0 = s.addAtlasVert(p0a, 0.125f, 0.125f);
        auto a1 = s.addAtlasVert(p1, 0.875f, 0.125f);
        auto a2 = s.addAtlasVert(p2a, 0.875f, 0.875f);
        auto b0 = s.addAtlasVert(p0b, 0.125f, 0.125f);
        auto b2 = s.addAtlasVert(p2b, 0.875f, 0.875f);
        auto b3 = s.addAtlasVert(p3, 0.125f, 0.875f);
        s.addSlot(a0, a1, a2, t0);
        s.addSlot(b0, b2, b3, t1);
        singleChartRects(s, 8, 8);
        Camera cam = lookAtCamera(1, {0, 0, 5}, {0, 0, 0}, {0, 1, 0}, 64, 64, 64.0);
        s.addView(cam, s.addPyramid(constPyramid(64, 64, 0.5f, 0.4f, 0.3f)));
        results.push_back(runCase("C2_sharedEdgeSplitNormals", "crafted", s, defaults,
                                  nullptr, Corrupt::none, -1, true,
                                  "slot0 faces camera, slot1 faces away; diagonal ties"));
    }

    // C3 overlapping UV triangles (competing owner): slot0 front triangle,
    // slot1 a homothetic half-size copy anchored at slot0's first vertex, on
    // a back-facing flap behind it. Near that vertex least_B > least_A, so
    // the evaluator picks the flap while the writer (first slot) used slot0.
    {
        Scene s;
        const Vec3 np{0, 0, 1};
        const Vec3 nm{0, 0, -1};
        auto A0 = s.addVert({-1, -1, 0}, np);
        auto A1 = s.addVert({1, -1, 0}, np);
        auto A2 = s.addVert({-1, 1, 0}, np);
        auto B0 = s.addVert({-1, -1, -1}, nm);
        auto B1 = s.addVert({0, -1, -1}, nm);
        auto B2 = s.addVert({-1, 0, -1}, nm);
        auto t0 = s.addTri(A0, A1, A2);
        auto t1 = s.addTri(B0, B1, B2);
        auto a0 = s.addAtlasVert(A0, 0.05f, 0.05f);
        auto a1 = s.addAtlasVert(A1, 0.95f, 0.05f);
        auto a2 = s.addAtlasVert(A2, 0.05f, 0.95f);
        auto b0 = s.addAtlasVert(B0, 0.05f, 0.05f);
        auto b1 = s.addAtlasVert(B1, 0.50f, 0.05f);
        auto b2 = s.addAtlasVert(B2, 0.05f, 0.50f);
        s.addSlot(a0, a1, a2, t0);
        s.addSlot(b0, b1, b2, t1);
        singleChartRects(s, 32, 32);
        Camera cam = lookAtCamera(1, {0, 0, 5}, {0, 0, 0}, {0, 1, 0}, 64, 64, 64.0);
        s.addView(cam, s.addPyramid(constPyramid(64, 64, 0.5f, 0.4f, 0.3f)));
        results.push_back(runCase("C3_uvOverlapOwner", "crafted", s, defaults, nullptr,
                                  Corrupt::none, -1, true,
                                  "bake first-slot wins; evaluator max-least wins"));
    }

    // C3b control: slot1 shrunk toward slot0's centroid. Its least never
    // exceeds slot0's, so overlap alone (without a max-least winner change)
    // must not leak.
    {
        Scene s;
        const Vec3 np{0, 0, 1};
        const Vec3 nm{0, 0, -1};
        auto A0 = s.addVert({-1, -1, 0}, np);
        auto A1 = s.addVert({1, -1, 0}, np);
        auto A2 = s.addVert({-1, 1, 0}, np);
        auto B0 = s.addVert({-0.5, -0.5, -1}, nm);
        auto B1 = s.addVert({0.5, -0.5, -1}, nm);
        auto B2 = s.addVert({-0.5, 0.5, -1}, nm);
        auto t0 = s.addTri(A0, A1, A2);
        auto t1 = s.addTri(B0, B1, B2);
        auto a0 = s.addAtlasVert(A0, 0.05f, 0.05f);
        auto a1 = s.addAtlasVert(A1, 0.95f, 0.05f);
        auto a2 = s.addAtlasVert(A2, 0.05f, 0.95f);
        auto b0 = s.addAtlasVert(B0, 0.23f, 0.23f);
        auto b1 = s.addAtlasVert(B1, 0.59f, 0.23f);
        auto b2 = s.addAtlasVert(B2, 0.23f, 0.59f);
        s.addSlot(a0, a1, a2, t0);
        s.addSlot(b0, b1, b2, t1);
        singleChartRects(s, 32, 32);
        Camera cam = lookAtCamera(1, {0, 0, 5}, {0, 0, 0}, {0, 1, 0}, 64, 64, 64.0);
        s.addView(cam, s.addPyramid(constPyramid(64, 64, 0.5f, 0.4f, 0.3f)));
        results.push_back(runCase("C3b_centroidShrinkOverlap", "crafted-control", s,
                                  defaults, nullptr, Corrupt::none, -1, true,
                                  "overlap present; evaluator winner never changes"));
    }

    // C5 mesh-ray asymmetry: occluder between surface and camera, no depth map.
    {
        Scene s;
        const Vec3 np{0, 0, 1};
        auto A0 = s.addVert({-1, -1, 0}, np);
        auto A1 = s.addVert({1, -1, 0}, np);
        auto A2 = s.addVert({-1, 1, 0}, np);
        auto O0 = s.addVert({-0.5, -0.5, 1}, np);
        auto O1 = s.addVert({0.5, -0.5, 1}, np);
        auto O2 = s.addVert({-0.5, 0.5, 1}, np);
        auto t0 = s.addTri(A0, A1, A2);
        s.addTri(O0, O1, O2); // occluder: in the mesh, not in the atlas
        auto a0 = s.addAtlasVert(A0, 0.05f, 0.05f);
        auto a1 = s.addAtlasVert(A1, 0.95f, 0.05f);
        auto a2 = s.addAtlasVert(A2, 0.05f, 0.95f);
        s.addSlot(a0, a1, a2, t0);
        singleChartRects(s, 32, 32);
        Camera cam = lookAtCamera(1, {0, 0, 5}, {0, 0, 0}, {0, 1, 0}, 64, 64, 64.0);
        s.addView(cam, s.addPyramid(constPyramid(64, 64, 0.5f, 0.4f, 0.3f)));
        results.push_back(runCase("C5_meshRayAsymmetry", "crafted", s, defaults, nullptr,
                                  Corrupt::none, -1, true,
                                  "bake rejects by mesh ray; evaluator has no mesh test"));
    }

    // C6 non-production options control: bake with a lower incidence floor
    // than the evaluator's defaults (production never does this).
    {
        Scene s;
        const double theta = std::acos(0.10);
        const Vec3 n{std::sin(theta), 0, std::cos(theta)};
        auto v0 = s.addVert({-0.2, -0.2, 0}, n);
        auto v1 = s.addVert({0.2, -0.2, 0}, n);
        auto v2 = s.addVert({0.2, 0.2, 0}, n);
        auto v3 = s.addVert({-0.2, 0.2, 0}, n);
        auto t0 = s.addTri(v0, v1, v2);
        auto t1 = s.addTri(v0, v2, v3);
        auto a0 = s.addAtlasVert(v0, 0.1f, 0.1f);
        auto a1 = s.addAtlasVert(v1, 0.9f, 0.1f);
        auto a2 = s.addAtlasVert(v2, 0.9f, 0.9f);
        auto a3 = s.addAtlasVert(v3, 0.1f, 0.9f);
        s.addSlot(a0, a1, a2, t0);
        s.addSlot(a0, a2, a3, t1);
        singleChartRects(s, 32, 32);
        Camera cam = lookAtCamera(1, {0, 0, 50}, {0, 0, 0}, {0, 1, 0}, 64, 64, 64.0);
        s.addView(cam, s.addPyramid(constPyramid(64, 64, 0.5f, 0.4f, 0.3f)));
        BakeOptions relaxed = defaults;
        relaxed.minIncidenceCos = 0.05;
        results.push_back(runCase("C6_optionsMismatch_NONPRODUCTION", "crafted-control", s,
                                  relaxed, nullptr, Corrupt::none, -1, false,
                                  "bake floor 0.05 vs evaluator default 0.15"));
    }

    // C6b non-production source-order permutation at evaluation time.
    {
        Scene s = frontQuadScene();
        Camera front = lookAtCamera(1, {0, 0, 5}, {0, 0, 0}, {0, 1, 0}, 64, 64, 64.0);
        Camera back = lookAtCamera(2, {0, 0, -5}, {0, 0, 0}, {0, 1, 0}, 64, 64, 64.0);
        s.addView(front, s.addPyramid(constPyramid(64, 64, 0.6f, 0.3f, 0.3f)));
        s.addView(back, s.addPyramid(constPyramid(64, 64, 0.3f, 0.3f, 0.6f)));
        std::vector<BakeSourceView> reversed = {s.views[1], s.views[0]};
        results.push_back(runCase("C6b_permutedSources_NONPRODUCTION", "crafted-control", s,
                                  defaults, &reversed, Corrupt::none, -1, false,
                                  "evaluator indexes a permuted source array"));
    }

    // P1 positive control: corrupt chosen source to a back-facing view.
    {
        Scene s = frontQuadScene();
        Camera front = lookAtCamera(1, {0, 0, 5}, {0, 0, 0}, {0, 1, 0}, 64, 64, 64.0);
        Camera back = lookAtCamera(2, {0, 0, -5}, {0, 0, 0}, {0, 1, 0}, 64, 64, 64.0);
        s.addView(front, s.addPyramid(constPyramid(64, 64, 0.6f, 0.3f, 0.3f)));
        s.addView(back, s.addPyramid(constPyramid(64, 64, 0.3f, 0.3f, 0.6f)));
        results.push_back(runCase("P1_corruptSourceToBackView", "positive-control", s,
                                  defaults, nullptr, Corrupt::sourceTo, 1, false,
                                  "texture.sourceView rewritten after bake (labelled)"));
    }

    // P2 positive occlusion control: fake near depth at evaluation time only.
    {
        Scene s = frontQuadScene();
        Camera front = lookAtCamera(1, {0, 0, 5}, {0, 0, 0}, {0, 1, 0}, 64, 64, 64.0);
        s.addView(front, s.addPyramid(constPyramid(64, 64, 0.5f, 0.4f, 0.3f)));
        s.fakeDepth.assign(64u * 64u, SweepPixel{});
        for (auto& p : s.fakeDepth) {
            p.depth = 1.0;
            p.inverseDepth = 1.0;
            p.valid = true;
        }
        std::vector<BakeSourceView> evalViews = s.views;
        evalViews[0].depthMap = s.fakeDepth.data();
        results.push_back(runCase("P2_fakeNearDepthAtEval", "positive-control", s, defaults,
                                  &evalViews, Corrupt::none, -1, false,
                                  "depth map near at evaluation only (labelled)"));
    }

    // P3 positive control: corrupt chosen source to -1.
    {
        Scene s = frontQuadScene();
        Camera front = lookAtCamera(1, {0, 0, 5}, {0, 0, 0}, {0, 1, 0}, 64, 64, 64.0);
        s.addView(front, s.addPyramid(constPyramid(64, 64, 0.5f, 0.4f, 0.3f)));
        results.push_back(runCase("P3_corruptSourceMinus1", "positive-control", s, defaults,
                                  nullptr, Corrupt::sourceMinus1, -1, false,
                                  "texture.sourceView rewritten after bake (labelled)"));
    }

    // C4 near-cancellation precision search (deterministic frozen grid).
    {
        CaseResult c4;
        c4.name = "C4_nearZeroBlendPrecision";
        c4.kind = "crafted-search";
        // Non-dyadic UV triangle so writer/evaluator barycentrics round
        // differently; target texel (20,30) of a 64x64 atlas.
        const double ax = static_cast<double>(0.02f), ay = static_cast<double>(0.03f);
        const double bx = static_cast<double>(0.97f), by = static_cast<double>(0.05f);
        const double cx = static_cast<double>(0.04f), cy = static_cast<double>(0.96f);
        const std::uint32_t tx = 20, ty = 30;
        const double u = (tx + 0.5) / 64.0;
        const double v = (ty + 0.5) / 64.0;
        // Long-double barycentric for the cancellation constant k.
        const long double lax = ax, lay = ay, lbx = bx, lby = by, lcx = cx, lcy = cy;
        const long double lu = u, lv = v;
        const long double ldet = (lbx - lax) * (lcy - lay) - (lcx - lax) * (lby - lay);
        const long double lbB = ((lcy - lay) * (lu - lax) - (lcx - lax) * (lv - lay)) / ldet;
        const long double lbC = ((lbx - lax) * (lv - lay) - (lby - lay) * (lu - lax)) / ldet;
        const long double lbA = 1.0L - lbB - lbC;
        const double kMul = static_cast<double>(2.0L * lbA / (lbB + lbC)); // nB,nC z = -kMul
        const Vec3 pA{0, 0, 0}, pB{2, 0, 0}, pC{0, 2, 0};
        const Vec3 Pw{static_cast<double>(lbA * 0 + lbB * 2 + lbC * 0),
                      static_cast<double>(lbA * 0 + lbB * 0 + lbC * 2), 0};
        // Camera placed so direction (1,0,0) has incidence 0.149999 at Pw.
        const double targetInc = 0.149999;
        const Vec3 centre = Pw + Vec3{targetInc, 0, std::sqrt(1.0 - targetInc * targetInc)} * 5.0;
        Camera cam = lookAtCamera(1, centre, Pw, {0, 1, 0}, 64, 64, 64.0);
        // Writer/evaluator barycentrics at the target texel (copied formulas).
        const double det = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay);
        const double invDet = 1.0 / det;
        const double wB = ((cy - ay) * (u - ax) - (cx - ax) * (v - ay)) * invDet;
        const double wC = ((bx - ax) * (v - ay) - (by - ay) * (u - ax)) * invDet;
        const double wA = 1.0 - wB - wC;
        const double denominator = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy);
        const double e0 = ((by - cy) * (u - cx) + (cx - bx) * (v - cy)) / denominator;
        const double e1 = ((cy - ay) * (u - cx) + (ax - cx) * (v - cy)) / denominator;
        const double e2 = 1.0 - e0 - e1;
        const Vec3 worldW = pA * wA + pB * wB + pC * wC;
        const Vec3 worldE = pA * e0 + pB * e1 + pC * e2;
        Mesh oneMesh;
        oneMesh.vertices = {{pA, {}, 0}, {pB, {}, 0}, {pC, {}, 0}};
        oneMesh.triangles = {{0, 1, 2}};
        TriangleBvh bvh;
        bvh.build(oneMesh);
        VisibilityContext wctx;
        wctx.mesh = &bvh;
        wctx.surface = &oneMesh;
        wctx.skipTriangle = 0;
        BakeSourceView view;
        view.camera = cam;
        view.pyramid = nullptr; // testVisibility does not read the pyramid
        const BakeOptions defaults2{};
        double foundT = 0.0;
        double foundIncW = 0.0, foundIncE = 0.0;
        bool found = false;
        constexpr int kGridPoints = 70001;
        constexpr double kTMin = 1e-13, kTMax = 1e-6;
        for (int j = 0; j < kGridPoints && !found; ++j) {
            const double t = kTMin * std::pow(kTMax / kTMin, static_cast<double>(j) / (kGridPoints - 1));
            const Vec3 nA{0, 0, 2};
            const Vec3 nB{0, 0, -kMul};
            const Vec3 nC{t, 0, -kMul};
            Vec3 rawW = nA * wA + nB * wB + nC * wC;
            Vec3 rawE = nA * e0 + nB * e1 + nC * e2;
            const double lenW = norm(rawW);
            const double lenE = norm(rawE);
            Vec3 usedW = lenW > 0.0 ? rawW / lenW : rawW;
            Vec3 usedE = lenE > 0.0 ? rawE / lenE : rawE;
            const Visibility vw = testVisibility(view, worldW, usedW, defaults2, &wctx);
            const Visibility ve = testVisibility(view, worldE, usedE, defaults2, nullptr);
            if (vw == Visibility::visible && ve != Visibility::visible) {
                found = true;
                foundT = t;
                foundIncW = incidenceOf(cam, worldW, usedW);
                foundIncE = incidenceOf(cam, worldE, usedE);
            }
        }
        c4.extraJson = "\"c4Found\":" + std::string(found ? "true" : "false") +
                       ",\"c4T\":" + fmt(foundT) + ",\"c4IncWriter\":" + fmt(foundIncW) +
                       ",\"c4IncEval\":" + fmt(foundIncE) +
                       ",\"c4TargetTexelX\":" + std::to_string(tx) +
                       ",\"c4TargetTexelY\":" + std::to_string(ty) +
                       ",\"c4KMul\":" + fmt(kMul) +
                       ",\"c4GridPoints\":70001,\"c4GridTMin\":1e-13,\"c4GridTMax\":1e-6";
        if (found) {
            Scene s;
            auto v0 = s.addVert(pA, {0, 0, 2});
            auto v1 = s.addVert(pB, {0, 0, -kMul});
            auto v2 = s.addVert(pC, {foundT, 0, -kMul});
            auto t0 = s.addTri(v0, v1, v2);
            auto a0 = s.addAtlasVert(v0, 0.02f, 0.03f);
            auto a1 = s.addAtlasVert(v1, 0.97f, 0.05f);
            auto a2 = s.addAtlasVert(v2, 0.04f, 0.96f);
            s.addSlot(a0, a1, a2, t0);
            singleChartRects(s, 64, 64);
            Camera cam2 = lookAtCamera(1, centre, Pw, {0, 1, 0}, 64, 64, 64.0);
            s.addView(cam2, s.addPyramid(constPyramid(64, 64, 0.5f, 0.4f, 0.3f)));
            CaseResult full = runCase("C4_nearZeroBlendPrecision", "crafted-search", s,
                                      defaults, nullptr, Corrupt::none, -1, true,
                                      "near-zero blend; writer accepts, evaluator rejects");
            full.extraJson = c4.extraJson;
            results.push_back(std::move(full));
        } else {
            c4.note = "no straddle found in frozen grid";
            c4.parityWriter = true;
            c4.parityEval = true;
            results.push_back(std::move(c4));
        }
    }

    std::ofstream out(outPath);
    out << "{\"mode\":\"crafted\",\"cases\":[";
    bool first = true;
    for (const auto& c : results) {
        if (!first) {
            out << ",";
        }
        first = false;
        out << caseJson(c);
    }
    out << "]}\n";
    return 0;
}

// ------------------------------------------------------------ production mode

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
    const Vec3 c{(mn.x + mx.x) * 0.5, (mn.y + mx.y) * 0.5, (mn.z + mx.z) * 0.5};
    radius = 0.0;
    for (const auto& v : mesh.vertices) {
        radius = std::max(radius, norm(v.position - c));
    }
    return c;
}

int runProduction(const std::string& plyPath, const std::string& outPath,
                  std::uint32_t targetAtlasSize)
{
    const PlyReadResult read = readPly(plyPath);
    const Mesh& mesh = read.mesh;
    AtlasOptions atlasOptions;
    atlasOptions.targetAtlasSize = targetAtlasSize;
    atlasOptions.gutter = 4;
    atlasOptions.texelsPerUnit = 0.0; // derived from target size (compact search)
    AtlasLayout layout = buildAtlasCompact(mesh, atlasOptions);
    std::string atlasError;
    const bool atlasValid = validateAtlas(layout, &atlasError);

    Scene s;
    s.mesh = mesh;
    s.layout = layout;
    double radius = 0.0;
    const Vec3 centre = bboxCentre(mesh, radius);
    // Fresh procedural dev cameras: 16 around at 25 deg elevation + 2 near-polar.
    const double dist = 3.2 * radius;
    const double elev = 25.0 * 3.14159265358979323846 / 180.0;
    std::uint32_t viewId = 0;
    for (int i = 0; i < 16; ++i) {
        const double az = 2.0 * 3.14159265358979323846 * i / 16.0;
        const Vec3 dir{std::cos(elev) * std::cos(az), std::sin(elev),
                       std::cos(elev) * std::sin(az)};
        Camera cam = lookAtCamera(++viewId, centre + dir * dist, centre, {0, 1, 0}, 256, 256,
                                  280.0);
        s.addView(cam, s.addPyramid(gradientPyramid(256, 256, viewId)));
    }
    for (double elDeg : {80.0, -80.0}) {
        const double el = elDeg * 3.14159265358979323846 / 180.0;
        const Vec3 dir{std::cos(el), std::sin(el), std::cos(el)};
        Camera cam = lookAtCamera(++viewId,
                                  centre + normalized(dir) * dist, centre, {0, 1, 0}, 256, 256,
                                  280.0);
        s.addView(cam, s.addPyramid(gradientPyramid(256, 256, viewId)));
    }

    CaseResult result = runCase("production", "production-dev-cameras", s, BakeOptions{},
                                nullptr, Corrupt::none, -1, true, atlasError);
    result.extraJson =
        "\"atlasValid\":" + std::string(atlasValid ? "true" : "false") +
        ",\"atlasError\":" + q(atlasError) +
        ",\"targetAtlasSize\":" + std::to_string(targetAtlasSize) +
        ",\"meshVertices\":" + std::to_string(mesh.vertices.size()) +
        ",\"meshTriangles\":" + std::to_string(mesh.triangles.size()) +
        ",\"boundingRadius\":" + fmt(radius) + ",\"viewCount\":" + std::to_string(s.views.size());

    // Corroboration: production measureViewVisibility at stride 1.
    {
        Texture texture = bakeTexture(mesh, layout, s.views.data(), s.views.size(),
                                      BakeOptions{}, nullptr);
        const std::size_t texels = static_cast<std::size_t>(layout.width) * layout.height;
        std::size_t stride = 0;
        const auto perView = measureViewVisibility(
            mesh, layout, texture, s.views.data(), s.views.size(),
            texels * s.views.size(), &stride);
        std::uint64_t hidden = 0;
        for (const auto& e : perView) {
            hidden += e.chosenButHidden;
        }
        result.extraJson +=
            ",\"visibilityStride\":" + std::to_string(stride) +
            ",\"visibilityChosenButHidden\":" + std::to_string(hidden);
    }

    std::ofstream out(outPath);
    out << "{\"mode\":\"production\",\"ply\":" << q(plyPath)
        << ",\"case\":" << caseJson(result) << "}\n";
    return 0;
}

} // namespace

int main(int argc, char** argv)
{
    if (argc >= 3 && std::string(argv[1]) == "crafted") {
        return runCrafted(argv[2]);
    }
    if (argc >= 5 && std::string(argv[1]) == "production") {
        const std::uint32_t size = static_cast<std::uint32_t>(std::stoul(argv[4]));
        return runProduction(argv[2], argv[3], size);
    }
    std::fprintf(stderr,
                 "usage: w103_probe crafted <out.json>\n"
                 "       w103_probe production <ply> <out.json> <targetAtlasSize>\n");
    return 64;
}
