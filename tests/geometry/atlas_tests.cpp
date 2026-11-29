#include "geometry/analytic_field.h"
#include "geometry/atlas.h"
#include "geometry/marching_cubes.h"
#include "testkit/mesh_scenes.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using arcmesh::AtlasChart;
using arcmesh::AtlasLayout;
using arcmesh::AtlasOptions;
using arcmesh::Mesh;
using arcmesh::Uv;
using arcmesh::Vec3;
using namespace arcmesh::testkit;


void require(bool condition, std::string_view message)
{
    if (!condition) {
        throw std::runtime_error(std::string(message));
    }
}

void requireNear(double actual, double expected, double tolerance, std::string_view message)
{
    if (!(std::fabs(actual - expected) <= tolerance)) {
        throw std::runtime_error(std::string(message) + " (actual " + std::to_string(actual) +
                                 ", expected " + std::to_string(expected) + ", tolerance " +
                                 std::to_string(tolerance) + ")");
    }
}

void requireLessEqual(double actual, double limit, std::string_view message)
{
    if (!(actual <= limit)) {
        throw std::runtime_error(std::string(message) + " (actual " + std::to_string(actual) +
                                 ", limit " + std::to_string(limit) + ")");
    }
}

template <class Error, class Action>
void expectThrow(Action action, std::string_view message)
{
    try {
        action();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error(std::string(message));
}

struct MeshBuilder {
    Mesh mesh;

    std::uint32_t add(const Vec3& position)
    {
        mesh.vertices.push_back({position, {0.0, 0.0, 1.0}, 1.0f});
        return static_cast<std::uint32_t>(mesh.vertices.size() - 1);
    }

    void triangle(std::uint32_t a, std::uint32_t b, std::uint32_t c)
    {
        mesh.triangles.push_back({a, b, c});
    }

    void quad(std::uint32_t a, std::uint32_t b, std::uint32_t c, std::uint32_t d)
    {
        triangle(a, b, c);
        triangle(a, c, d);
    }
};

double meshArea(const Mesh& mesh)
{
    double total = 0.0;
    for (const auto& triangle : mesh.triangles) {
        const Vec3& a = mesh.vertices[triangle[0]].position;
        const Vec3& b = mesh.vertices[triangle[1]].position;
        const Vec3& c = mesh.vertices[triangle[2]].position;
        total += 0.5 * arcmesh::norm(arcmesh::cross(b - a, c - a));
    }
    return total;
}

double chartWorldArea(const AtlasLayout& layout)
{
    double total = 0.0;
    for (const auto& chart : layout.charts) {
        total += chart.worldArea;
    }
    return total;
}

// UV area of a chart in texels, from the emitted triangles only.
double chartTexelArea(const AtlasLayout& layout, const AtlasChart& chart)
{
    double total = 0.0;
    for (std::uint32_t slot = chart.firstTriangle; slot < chart.firstTriangle + chart.triangleCount;
         ++slot) {
        const auto& corners = layout.triangles[slot];
        const Uv& a = layout.vertices[corners[0]].uv;
        const Uv& b = layout.vertices[corners[1]].uv;
        const Uv& c = layout.vertices[corners[2]].uv;
        const double u1 = static_cast<double>(b.u) * layout.width - static_cast<double>(a.u) * layout.width;
        const double v1 = static_cast<double>(b.v) * layout.height - static_cast<double>(a.v) * layout.height;
        const double u2 = static_cast<double>(c.u) * layout.width - static_cast<double>(a.u) * layout.width;
        const double v2 = static_cast<double>(c.v) * layout.height - static_cast<double>(a.v) * layout.height;
        total += 0.5 * (u1 * v2 - v1 * u2);
    }
    return total;
}

void requireValid(const AtlasLayout& layout, std::string_view label)
{
    std::string error;
    if (!arcmesh::validateAtlas(layout, &error)) {
        throw std::runtime_error(std::string(label) + ": validateAtlas rejected the layout: " + error);
    }
}

void requireUsable(const AtlasLayout& layout, const Mesh& mesh, std::string_view label)
{
    require(!layout.charts.empty(), std::string(label) + ": no chart");
    require(layout.triangles.size() == mesh.triangles.size(),
            std::string(label) + ": every source triangle must appear once");
    require(layout.chartTriangles.size() == mesh.triangles.size(),
            std::string(label) + ": chartTriangles must cover every source triangle");
    require(layout.triangleArea.size() == mesh.triangles.size(),
            std::string(label) + ": triangleArea must cover every source triangle");
    require(layout.width == layout.height, std::string(label) + ": the atlas must be square");
    requireValid(layout, label);
    require(layout.flippedTriangles == 0,
            std::string(label) + ": flipped triangles " + std::to_string(layout.flippedTriangles));
    for (const auto& vertex : layout.vertices) {
        require(std::isfinite(vertex.uv.u) && std::isfinite(vertex.uv.v),
                std::string(label) + ": a UV is not finite");
        require(vertex.uv.u >= 0.0f && vertex.uv.u <= 1.0f && vertex.uv.v >= 0.0f &&
                    vertex.uv.v <= 1.0f,
                std::string(label) + ": a UV is outside [0, 1]");
    }
    // Every UV triangle of a mesh without degenerate triangles is positively oriented.
    for (std::uint32_t slot = 0; slot < layout.triangles.size(); ++slot) {
        if (!(layout.triangleArea[slot] > 0.0f)) {
            continue;
        }
        const auto& corners = layout.triangles[slot];
        const Uv& a = layout.vertices[corners[0]].uv;
        const Uv& b = layout.vertices[corners[1]].uv;
        const Uv& c = layout.vertices[corners[2]].uv;
        const double area = 0.5 * ((static_cast<double>(b.u) - a.u) * (static_cast<double>(c.v) - a.v) -
                                   (static_cast<double>(b.v) - a.v) * (static_cast<double>(c.u) - a.u));
        require(area > 0.0, std::string(label) + ": slot " + std::to_string(slot) +
                                " is inverted, UV area " + std::to_string(area));
    }
    // Every UV a chart uses stays inside that chart's rectangle; the rectangle is convex,
    // so the whole triangle is inside it and the gutter is an actual margin.
    for (std::size_t index = 0; index < layout.charts.size(); ++index) {
        const AtlasChart& chart = layout.charts[index];
        const double lowU = chart.rect[0];
        const double lowV = chart.rect[1];
        const double highU = lowU + chart.rect[2];
        const double highV = lowV + chart.rect[3];
        for (std::uint32_t slot = chart.firstTriangle;
             slot < chart.firstTriangle + chart.triangleCount; ++slot) {
            for (const auto corner : layout.triangles[slot]) {
                const Uv& uv = layout.vertices[corner].uv;
                const double u = static_cast<double>(uv.u) * layout.width;
                const double v = static_cast<double>(uv.v) * layout.height;
                require(u >= lowU - 1e-3 && u <= highU + 1e-3 && v >= lowV - 1e-3 &&
                            v <= highV + 1e-3,
                        std::string(label) + ": chart " + std::to_string(index) + " has a UV at (" +
                            std::to_string(u) + ", " + std::to_string(v) +
                            ") outside its rectangle");
            }
        }
    }
    requireNear(chartWorldArea(layout), meshArea(mesh), 1e-9 * std::max(1.0, meshArea(mesh)),
                std::string(label) + ": the charts must stand for the whole surface");
}

void printLayout(std::string_view label, const AtlasLayout& layout)
{
    std::cout << "  " << label << ": " << layout.width << 'x' << layout.height << ", "
              << layout.vertices.size() << " vertices, " << layout.triangles.size()
              << " triangles, " << layout.charts.size() << " charts, "
              << layout.duplicateVertices << " duplicated, density " << layout.texelsPerUnit
              << " texels/unit, coverage " << layout.coverage << ", distortion max "
              << layout.maxDistortion << " mean " << layout.meanDistortion << ", flips "
              << layout.flippedTriangles << '\n';
}

bool sameLayout(const AtlasLayout& a, const AtlasLayout& b)
{
    if (a.width != b.width || a.height != b.height || a.gutter != b.gutter ||
        a.texelsPerUnit != b.texelsPerUnit || a.coverage != b.coverage ||
        a.maxDistortion != b.maxDistortion || a.meanDistortion != b.meanDistortion ||
        a.flippedTriangles != b.flippedTriangles || a.duplicateVertices != b.duplicateVertices ||
        a.vertices.size() != b.vertices.size() || a.triangles.size() != b.triangles.size() ||
        a.charts.size() != b.charts.size() || a.chartTriangles != b.chartTriangles ||
        a.sourceChart != b.sourceChart || a.triangleArea != b.triangleArea) {
        return false;
    }
    for (std::size_t index = 0; index < a.vertices.size(); ++index) {
        if (a.vertices[index].sourceVertex != b.vertices[index].sourceVertex ||
            a.vertices[index].uv.u != b.vertices[index].uv.u ||
            a.vertices[index].uv.v != b.vertices[index].uv.v) {
            return false;
        }
    }
    for (std::size_t index = 0; index < a.triangles.size(); ++index) {
        if (a.triangles[index] != b.triangles[index]) {
            return false;
        }
    }
    for (std::size_t index = 0; index < a.charts.size(); ++index) {
        const AtlasChart& first = a.charts[index];
        const AtlasChart& second = b.charts[index];
        if (first.firstTriangle != second.firstTriangle ||
            first.triangleCount != second.triangleCount || first.rect != second.rect ||
            first.seedNormal.x != second.seedNormal.x ||
            first.seedNormal.y != second.seedNormal.y ||
            first.seedNormal.z != second.seedNormal.z ||
            first.worldArea != second.worldArea || first.texelArea != second.texelArea ||
            first.distortion != second.distortion) {
            return false;
        }
    }
    return true;
}

Mesh unitCube()
{
    MeshBuilder builder;
    const double h = 0.5;
    const std::uint32_t v000 = builder.add({-h, -h, -h});
    const std::uint32_t v100 = builder.add({h, -h, -h});
    const std::uint32_t v110 = builder.add({h, h, -h});
    const std::uint32_t v010 = builder.add({-h, h, -h});
    const std::uint32_t v001 = builder.add({-h, -h, h});
    const std::uint32_t v101 = builder.add({h, -h, h});
    const std::uint32_t v111 = builder.add({h, h, h});
    const std::uint32_t v011 = builder.add({-h, h, h});
    builder.quad(v001, v101, v111, v011); // +z
    builder.quad(v100, v000, v010, v110); // -z
    builder.quad(v101, v100, v110, v111); // +x
    builder.quad(v000, v001, v011, v010); // -x
    builder.quad(v011, v111, v110, v010); // +y
    builder.quad(v000, v100, v101, v001); // -y
    return builder.mesh;
}

// A square of side `side` in the z = 0 plane, one connected component on its own.
void addSquare(MeshBuilder& builder, double side, double originX)
{
    const std::uint32_t a = builder.add({originX, 0.0, 0.0});
    const std::uint32_t b = builder.add({originX + side, 0.0, 0.0});
    const std::uint32_t c = builder.add({originX + side, side, 0.0});
    const std::uint32_t d = builder.add({originX, side, 0.0});
    builder.quad(a, b, c, d);
}

// Two 2x1 sheets meeting at a right angle along a shared edge: the crease is far
// outside any reasonable normal cone, so it forces two charts.
Mesh twoSheetsAtRightAngle()
{
    MeshBuilder builder;
    const std::uint32_t v0 = builder.add({-1.0, -1.0, 0.0});
    const std::uint32_t v1 = builder.add({1.0, -1.0, 0.0});
    const std::uint32_t v2 = builder.add({1.0, 0.0, 0.0}); // shared edge
    const std::uint32_t v3 = builder.add({-1.0, 0.0, 0.0}); // shared edge
    const std::uint32_t v4 = builder.add({1.0, 0.0, 1.0});
    const std::uint32_t v5 = builder.add({-1.0, 0.0, 1.0});
    builder.quad(v0, v1, v2, v3);
    builder.quad(v3, v2, v4, v5);
    return builder.mesh;
}

Mesh marchingCubesSphere()
{
    SceneOptions options;
    options.voxelSize = 0.0625;
    options.samplesPerAxis = 32;
    const auto field = sampleScene(sphereScene({0.0, 0.0, 0.0}, 0.9), {}, options);
    return arcmesh::extractSurface(field);
}

void testUnitCube()
{
    const Mesh mesh = unitCube();
    const AtlasOptions options;
    const AtlasLayout layout = arcmesh::buildAtlas(mesh, options);
    printLayout("cube", layout);
    requireUsable(layout, mesh, "cube");

    // Six perpendicular faces: a 66 degree cone rejects each 90 degree neighbour.
    require(layout.charts.size() == 6,
            "cube: a 90 degree crease must give six charts, got " +
                std::to_string(layout.charts.size()));
    require(layout.duplicateVertices == 16,
            "cube: 6 faces x 4 corners is 24 vertices for 8 sources, got " +
                std::to_string(layout.duplicateVertices));
    for (const auto& chart : layout.charts) {
        require(chart.triangleCount == 2, "cube: every face must be one chart of two triangles");
        requireNear(chart.worldArea, 1.0, 1e-12, "cube: every face has area 1");
        const double side = std::sqrt(chart.texelArea);
        requireNear(side, layout.texelsPerUnit, 2.0,
                    "cube: a face rectangle must be one density wide");
        // Measured on the emitted float32 UVs, so a flat face is conformal up to the
        // rounding of the UV coordinates themselves.
        requireLessEqual(chart.distortion, 1e-6, "cube: a flat face has no distortion");
    }
    require(layout.coverage > 0.4 && layout.coverage < 0.6,
            "cube: coverage " + std::to_string(layout.coverage) + " is not the expected half");
    requireLessEqual(layout.maxDistortion, 1e-6, "cube: no chart is distorted beyond UV rounding");
}

void testSphere()
{
    const Mesh mesh = marchingCubesSphere();
    require(mesh.triangles.size() > 2000,
            "sphere: expected a few thousand triangles, got " + std::to_string(mesh.triangles.size()));
    AtlasOptions options;
    const AtlasLayout layout = arcmesh::buildAtlas(mesh, options);
    printLayout("sphere", layout);
    requireUsable(layout, mesh, "sphere");

    require(layout.charts.size() >= 4,
            "sphere: a curved surface cannot be one chart, got " +
                std::to_string(layout.charts.size()));
    requireLessEqual(layout.maxDistortion, options.maxDistortion,
                     "sphere: worst chart distortion must stay under maxDistortion");
    require(layout.maxDistortion > 0.0, "sphere: a curved chart must report some distortion");
    require(layout.duplicateVertices > 0, "sphere: chart seams must duplicate vertices");
    require(layout.coverage > 0.1 && layout.coverage < 0.95,
            "sphere: coverage " + std::to_string(layout.coverage));
    // The charts of one mesh share one density: every chart's UV footprint stands for
    // worldArea * texelsPerUnit^2 texels.
    for (std::size_t index = 0; index < layout.charts.size(); ++index) {
        const AtlasChart& chart = layout.charts[index];
        const double expected = chart.worldArea * layout.texelsPerUnit * layout.texelsPerUnit;
        requireNear(chartTexelArea(layout, chart), expected, 1e-2 * expected + 1.0,
                    "sphere: chart " + std::to_string(index) + " texel area");
    }
}

// A closed surface of genus one: nothing in the charting may assume a sphere.
void testTorus()
{
    SceneOptions options;
    options.voxelSize = 0.0625;
    options.samplesPerAxis = 32;
    const auto field = sampleScene(torusScene({0.0, 0.0, 0.0}, 0.6, 0.25), {}, options);
    const Mesh mesh = arcmesh::extractSurface(field);
    require(mesh.triangles.size() > 1000,
            "torus: expected a few thousand triangles, got " + std::to_string(mesh.triangles.size()));

    const AtlasOptions atlasOptions;
    const AtlasLayout layout = arcmesh::buildAtlas(mesh, atlasOptions);
    printLayout("torus", layout);
    requireUsable(layout, mesh, "torus");
    require(layout.charts.size() >= 8,
            "torus: a curved closed surface needs many charts, got " +
                std::to_string(layout.charts.size()));
    requireLessEqual(layout.maxDistortion, atlasOptions.maxDistortion,
                     "torus: worst chart distortion must stay under maxDistortion");
    require(layout.duplicateVertices > 0, "torus: chart seams must duplicate vertices");
    require(layout.coverage > 0.1 && layout.coverage < 1.0,
            "torus: coverage " + std::to_string(layout.coverage));
}

void testSingleTriangle()
{
    MeshBuilder builder;
    const std::uint32_t a = builder.add({0.0, 0.0, 0.0});
    const std::uint32_t b = builder.add({1.0, 0.0, 0.0});
    const std::uint32_t c = builder.add({0.0, 1.0, 0.0});
    builder.triangle(a, b, c);
    const Mesh mesh = builder.mesh;

    AtlasOptions options;
    options.texelsPerUnit = 100.0;
    const AtlasLayout layout = arcmesh::buildAtlas(mesh, options);
    printLayout("single triangle", layout);
    requireUsable(layout, mesh, "single triangle");
    require(layout.charts.size() == 1, "single triangle: exactly one chart");
    require(layout.vertices.size() == 3, "single triangle: three corners");
    require(layout.duplicateVertices == 0, "single triangle: no seam");
    require(layout.charts[0].rect[2] == 100 && layout.charts[0].rect[3] == 100,
            "single triangle: a unit square at 100 texels/unit is 100x100 texels, got " +
                std::to_string(layout.charts[0].rect[2]) + "x" +
                std::to_string(layout.charts[0].rect[3]));
    require(layout.texelsPerUnit == 100.0, "single triangle: the requested density is achievable");
    requireNear(layout.charts[0].texelArea, 100.0 * 100.0, 1e-9, "single triangle: texel area");
    requireNear(chartTexelArea(layout, layout.charts[0]), 0.5 * 100.0 * 100.0, 0.5,
                "single triangle: the UV triangle covers half of the rectangle");

    // With no requested density the atlas picks one that fills its target size.
    const AtlasLayout derived = arcmesh::buildAtlas(mesh, AtlasOptions{});
    printLayout("single triangle derived", derived);
    requireUsable(derived, mesh, "single triangle derived");
    require(derived.texelsPerUnit > 0.0, "single triangle: derived density must be positive");
    require(derived.width == 2048, "single triangle: the atlas keeps its target size");
}

void testDegenerateAndTiny()
{
    MeshBuilder builder;
    addSquare(builder, 1.0, 0.0);
    // Zero area: three coincident positions at distinct indices, and three collinear ones.
    const std::uint32_t p0 = builder.add({0.25, 0.25, 0.0});
    const std::uint32_t p1 = builder.add({0.25, 0.25, 0.0});
    const std::uint32_t p2 = builder.add({0.25, 0.25, 0.0});
    builder.triangle(p0, p1, p2);
    const std::uint32_t q0 = builder.add({0.0, 0.0, 0.0});
    const std::uint32_t q1 = builder.add({0.5, 0.5, 0.0});
    const std::uint32_t q2 = builder.add({0.75, 0.75, 0.0});
    builder.triangle(q0, q1, q2);
    // A triangle that names one vertex three times has no edge either.
    const std::uint32_t r0 = builder.add({0.75, 0.25, 0.0});
    builder.triangle(r0, r0, r0);
    // A sliver a thousand times thinner than the square, still projecting to a
    // resolvable UV area.
    const std::uint32_t s0 = builder.add({0.5 + 1e-3, 0.0, 0.0});
    const std::uint32_t s1 = builder.add({0.5 + 2e-3, 0.0, 0.0});
    const std::uint32_t s2 = builder.add({0.5 + 1e-3, 1e-3, 0.0});
    builder.triangle(s0, s1, s2);
    const Mesh mesh = builder.mesh;

    const AtlasLayout layout = arcmesh::buildAtlas(mesh);
    printLayout("degenerate and tiny", layout);
    requireUsable(layout, mesh, "degenerate and tiny");
    require(layout.triangles.size() == mesh.triangles.size(),
            "degenerate: every triangle is kept, dropping one would open a hole");
    require(layout.charts.size() >= 2, "degenerate: the sheet and the sliver are separate charts");
    require(layout.coverage > 0.0 && layout.coverage < 1.0, "degenerate: coverage is a fraction");
    // The sliver must still be given its share of the density, not merged into nothing.
    bool sawSliver = false;
    for (const auto& chart : layout.charts) {
        if (std::fabs(chart.worldArea - 0.5e-6) < 1e-9) {
            sawSliver = true;
            requireNear(chartTexelArea(layout, chart),
                        chart.worldArea * layout.texelsPerUnit * layout.texelsPerUnit,
                        1e-2 * chart.worldArea * layout.texelsPerUnit * layout.texelsPerUnit + 1.0,
                        "sliver: texel area follows the shared density");
        }
    }
    require(sawSliver, "degenerate: the sliver is a chart of its own");
    // The degenerate triangles have no area, so their charts hold a single texel.
    for (const auto& chart : layout.charts) {
        if (chart.worldArea == 0.0) {
            require(chart.texelArea == 1.0, "degenerate: a chart without area takes one texel");
        }
    }

    // A mesh of nothing but zero-area triangles has no plane and no density at all.
    MeshBuilder empty(builder);
    empty.mesh.vertices.clear();
    empty.mesh.triangles.clear();
    const std::uint32_t z0 = empty.add({0.0, 0.0, 0.0});
    const std::uint32_t z1 = empty.add({1.0, 0.0, 0.0});
    const std::uint32_t z2 = empty.add({2.0, 0.0, 0.0});
    empty.triangle(z0, z1, z2);
    empty.triangle(z0, z2, z1);
    const Mesh flat = empty.mesh;
    const AtlasLayout flatLayout = arcmesh::buildAtlas(flat);
    printLayout("zero area only", flatLayout);
    requireUsable(flatLayout, flat, "zero area only");
    require(flatLayout.texelsPerUnit == 1.0,
            "zero area only: the reported density falls back to one texel per unit");
    for (const auto& chart : flatLayout.charts) {
        require(chart.texelArea == 1.0, "zero area only: every chart takes one texel");
    }
}

void testDuplicatePositions()
{
    MeshBuilder builder;
    // Two triangles that share positions but not indices: the surface is seamed, so the
    // index graph has two components even though the geometry is one square.
    const std::uint32_t a0 = builder.add({0.0, 0.0, 0.0});
    const std::uint32_t b0 = builder.add({1.0, 0.0, 0.0});
    const std::uint32_t c0 = builder.add({1.0, 1.0, 0.0});
    const std::uint32_t a1 = builder.add({0.0, 0.0, 0.0});
    const std::uint32_t b1 = builder.add({1.0, 1.0, 0.0});
    const std::uint32_t c1 = builder.add({0.0, 1.0, 0.0});
    builder.triangle(a0, b0, c0);
    builder.triangle(a1, b1, c1);
    const Mesh mesh = builder.mesh;

    const AtlasLayout layout = arcmesh::buildAtlas(mesh);
    printLayout("duplicate positions", layout);
    requireUsable(layout, mesh, "duplicate positions");
    require(layout.charts.size() == 2,
            "duplicate positions: no shared index means no shared chart, got " +
                std::to_string(layout.charts.size()));
    require(layout.vertices.size() == 6, "duplicate positions: one UV per corner");
    require(layout.duplicateVertices == 0,
            "duplicate positions: distinct source indices are not duplicated");
    std::vector<std::uint32_t> sources;
    for (const auto& vertex : layout.vertices) {
        sources.push_back(vertex.sourceVertex);
    }
    std::sort(sources.begin(), sources.end());
    require(std::adjacent_find(sources.begin(), sources.end()) == sources.end(),
            "duplicate positions: every source index is emitted once");
    requireNear(layout.charts[0].texelArea, layout.charts[1].texelArea, 1.0,
                "duplicate positions: equal areas get equal rectangles");
}

void testUnreferencedVertices()
{
    Mesh mesh = unitCube();
    const auto referenced = mesh.vertices.size();
    // Three vertices no triangle uses, one of them far away: they must not reach the
    // atlas and must not disturb the density.
    mesh.vertices.push_back({{-40.0, 12.0, 7.0}, {0.0, 0.0, 1.0}, 1.0f});
    mesh.vertices.push_back({{0.0, 0.0, 0.0}, {0.0, 0.0, 1.0}, 1.0f});
    mesh.vertices.push_back({{3.0, -3.0, 3.0}, {0.0, 0.0, 1.0}, 1.0f});

    const AtlasLayout layout = arcmesh::buildAtlas(mesh);
    printLayout("unreferenced vertices", layout);
    requireUsable(layout, mesh, "unreferenced vertices");
    require(layout.vertices.size() == 24, "unreferenced: only referenced corners are emitted");
    for (const auto& vertex : layout.vertices) {
        require(vertex.sourceVertex < referenced,
                "unreferenced: source vertex " + std::to_string(vertex.sourceVertex) +
                    " is not used by any triangle");
    }

    // A mesh with vertices but no triangles is an empty atlas, and validates as empty.
    Mesh tags = mesh;
    tags.triangles.clear();
    const AtlasLayout nothing = arcmesh::buildAtlas(tags);
    require(nothing.width == 0 && nothing.height == 0 && nothing.vertices.empty() &&
                nothing.triangles.empty() && nothing.charts.empty(),
            "empty mesh: buildAtlas returns an empty layout");
    std::string error;
    require(arcmesh::validateAtlas(nothing, &error),
            "empty mesh: an empty layout is valid, said: " + error);
    const AtlasLayout allEmpty = arcmesh::buildAtlas(Mesh{});
    require(arcmesh::validateAtlas(allEmpty, &error), "empty mesh: no vertices, no triangles");
}

void testSharpCrease()
{
    const Mesh mesh = twoSheetsAtRightAngle();
    AtlasOptions strict;
    const AtlasLayout split = arcmesh::buildAtlas(mesh, strict);
    printLayout("crease 66 deg cone", split);
    requireUsable(split, mesh, "crease");
    require(split.charts.size() == 2,
            "crease: a right angle exceeds the 66 degree cone, got " +
                std::to_string(split.charts.size()));
    for (const auto& chart : split.charts) {
        require(chart.triangleCount == 2, "crease: each sheet is one chart of two triangles");
        requireLessEqual(chart.distortion, 1e-6, "crease: each sheet is flat");
    }

    // A cone wide enough to swallow the crease keeps one chart, and then the distortion
    // limit decides: widened as well, the two sheets stay together.
    AtlasOptions wide;
    wide.maxChartAngleDegrees = 100.0;
    wide.maxDistortion = 1.0;
    const AtlasLayout united = arcmesh::buildAtlas(mesh, wide);
    printLayout("crease 100 deg cone", united);
    requireUsable(united, mesh, "crease wide cone");
    require(united.charts.size() == 1,
            "crease: a 100 degree cone accepts the fold, got " +
                std::to_string(united.charts.size()));
    require(united.maxDistortion > 0.3 && united.maxDistortion < 0.5,
            "crease: a 45 degree tilt must measure about 0.41, got " +
                std::to_string(united.maxDistortion));
    require(united.duplicateVertices == 0,
            "crease: one chart over the 6 shared vertices duplicates nothing, got " +
                std::to_string(united.duplicateVertices));

    // Same wide cone but the default distortion limit: the surface must be split again
    // by the distortion test rather than emitted inverted or squashed.
    AtlasOptions wideCone;
    wideCone.maxChartAngleDegrees = 100.0;
    const AtlasLayout refined = arcmesh::buildAtlas(mesh, wideCone);
    printLayout("crease 100 deg cone, 0.25 distortion", refined);
    requireUsable(refined, mesh, "crease refined");
    require(refined.charts.size() >= 2,
            "crease: the distortion limit must split a 45 degree fold");
    requireLessEqual(refined.maxDistortion, wideCone.maxDistortion,
                     "crease: the split brings the distortion under the limit");
}

void testPackingFallback()
{
    const Mesh mesh = unitCube();
    AtlasOptions options;
    options.targetAtlasSize = 16;
    options.gutter = 4;
    const AtlasLayout layout = arcmesh::buildAtlas(mesh, options);
    printLayout("cube target 16", layout);
    requireUsable(layout, mesh, "target 16");
    require(layout.gutter == 4, "target 16: the gutter is kept");
    require(layout.width > options.targetAtlasSize,
            "target 16: six charts with a 4 texel gutter do not fit in 16 texels, the atlas "
            "must grow, got " + std::to_string(layout.width));
    require(layout.texelsPerUnit < 100.0, "target 16: the density is lowered to fit");
    require(layout.coverage > 0.0 && layout.coverage <= 1.0, "target 16: coverage is a fraction");
    for (const auto& chart : layout.charts) {
        require(chart.rect[0] >= 4 && chart.rect[1] >= 4, "target 16: the border keeps its gutter");
        require(chart.rect[0] + chart.rect[2] + 4 <= layout.width,
                "target 16: the rectangle stays inside the atlas");
        require(chart.rect[1] + chart.rect[3] + 4 <= layout.height,
                "target 16: the rectangle stays inside the atlas");
        require(chart.rect[2] >= 1 && chart.rect[3] >= 1, "target 16: no empty rectangle");
    }
}

void testRequestedDensityDoesNotFit()
{
    const Mesh mesh = unitCube();
    AtlasOptions options;
    options.texelsPerUnit = 4000.0;
    const AtlasLayout layout = arcmesh::buildAtlas(mesh, options);
    printLayout("cube 4000 texels/unit", layout);
    requireUsable(layout, mesh, "4000 texels/unit");
    require(layout.texelsPerUnit < options.texelsPerUnit,
            "4000: the requested density cannot fit 2048 texels and must be lowered, got " +
                std::to_string(layout.texelsPerUnit));
    require(layout.texelsPerUnit > 100.0, "4000: the lowered density still uses the atlas");
    require(layout.width == options.targetAtlasSize,
            "4000: the atlas stays at its target size when a lower density fits");
    for (const auto& chart : layout.charts) {
        require(chart.rect[0] + chart.rect[2] + layout.gutter <= layout.width, "4000: inside");
        require(chart.rect[1] + chart.rect[3] + layout.gutter <= layout.height, "4000: inside");
    }
}

void testUniformDensity()
{
    MeshBuilder builder;
    addSquare(builder, 1.0, 0.0); // area 1
    addSquare(builder, 0.5, 4.0); // area 0.25
    const Mesh mesh = builder.mesh;

    const AtlasLayout layout = arcmesh::buildAtlas(mesh);
    printLayout("two squares 4x", layout);
    requireUsable(layout, mesh, "two squares");
    require(layout.charts.size() == 2, "two squares: two components, two charts");
    const AtlasChart* large = nullptr;
    const AtlasChart* small = nullptr;
    for (const auto& chart : layout.charts) {
        if (chart.worldArea > 0.75) {
            large = &chart;
        } else if (chart.worldArea < 0.3) {
            small = &chart;
        }
    }
    require(large != nullptr && small != nullptr, "two squares: areas 1 and 0.25");
    requireNear(large->worldArea / small->worldArea, 4.0, 1e-12, "two squares: areas differ by 4x");

    // Texel areas follow the world areas: 4x the surface takes 4x the texels.
    const double rectRatio = large->texelArea / small->texelArea;
    requireNear(rectRatio, 4.0, 0.08 * 4.0,
                "two squares: rectangle texel area must differ by 4x within 2 percent");
    const double uvRatio = chartTexelArea(layout, *large) / chartTexelArea(layout, *small);
    requireNear(uvRatio, 4.0, 0.04 * 4.0,
                "two squares: UV texel area must differ by 4x within 1 percent");
    requireNear(chartTexelArea(layout, *large),
                large->worldArea * layout.texelsPerUnit * layout.texelsPerUnit, 1.0,
                "two squares: the large chart follows the shared density");
    requireNear(chartTexelArea(layout, *small),
                small->worldArea * layout.texelsPerUnit * layout.texelsPerUnit, 1.0,
                "two squares: the small chart follows the shared density");
}

void testDeterminism()
{
    const Mesh mesh = unitCube();
    AtlasOptions options;
    options.targetAtlasSize = 256;
    const AtlasLayout first = arcmesh::buildAtlas(mesh, options);
    const AtlasLayout second = arcmesh::buildAtlas(mesh, options);
    printLayout("cube 256 run 1", first);
    require(sameLayout(first, second), "determinism: two runs must agree byte for byte");

    // Same mesh through a copy, so nothing can depend on the address of the input.
    Mesh copy = mesh;
    const AtlasLayout third = arcmesh::buildAtlas(copy, options);
    require(sameLayout(first, third), "determinism: a copied mesh must give the same layout");

    const Mesh sphere = marchingCubesSphere();
    const AtlasLayout sphereFirst = arcmesh::buildAtlas(sphere);
    const AtlasLayout sphereSecond = arcmesh::buildAtlas(sphere);
    printLayout("sphere run 1", sphereFirst);
    require(sameLayout(sphereFirst, sphereSecond),
            "determinism: the sphere layout must be identical across runs");
    require(!sphereFirst.charts.empty(), "determinism: the sphere has charts");
}

// Runs one corruption of `layout` and requires a specific rejection.
template <class Corrupt>
void requireRejected(AtlasLayout layout, std::string_view label, Corrupt corrupt)
{
    corrupt(layout);
    std::string error;
    const bool valid = arcmesh::validateAtlas(layout, &error);
    if (valid) {
        throw std::runtime_error("validator accepted a broken layout: " + std::string(label));
    }
    if (error.empty()) {
        throw std::runtime_error("validator rejected without a message: " + std::string(label));
    }
    if (arcmesh::validateAtlas(layout, nullptr)) {
        throw std::runtime_error("validator without an error sink accepted a broken layout: " +
                                 std::string(label));
    }
    std::cout << "  rejected " << label << ": " << error << '\n';
}

void testValidatorRejectsBrokenLayouts()
{
    const Mesh mesh = unitCube();
    const AtlasLayout clean = arcmesh::buildAtlas(mesh);
    require(clean.charts.size() >= 3, "validator: the cube gives several charts to corrupt");
    requireValid(clean, "validator");

    requireRejected(clean, "UV above one", [](AtlasLayout& layout) {
        layout.vertices[0].uv.u = 1.5f;
    });
    requireRejected(clean, "UV below zero", [](AtlasLayout& layout) {
        layout.vertices[1].uv.v = -0.25f;
    });
    requireRejected(clean, "non-finite UV", [](AtlasLayout& layout) {
        layout.vertices[2].uv.u = std::numeric_limits<float>::quiet_NaN();
    });
    requireRejected(clean, "inverted triangle", [](AtlasLayout& layout) {
        const auto corners = layout.triangles[0];
        layout.triangles[0] = {corners[1], corners[0], corners[2]};
    });
    requireRejected(clean, "overlapping rectangles", [](AtlasLayout& layout) {
        layout.charts[1].rect[0] = layout.charts[0].rect[0];
        layout.charts[1].rect[1] = layout.charts[0].rect[1];
    });
    requireRejected(clean, "rectangles inside the gutter", [](AtlasLayout& layout) {
        layout.charts[1].rect[0] = layout.charts[0].rect[0] + layout.charts[0].rect[2] + 1;
        layout.charts[1].rect[1] = layout.charts[0].rect[1];
    });
    requireRejected(clean, "rectangle outside the atlas", [](AtlasLayout& layout) {
        layout.charts[0].rect[0] = layout.width;
    });
    requireRejected(clean, "triangle index out of range", [](AtlasLayout& layout) {
        layout.triangles[0][0] = static_cast<std::uint32_t>(layout.vertices.size());
    });
    requireRejected(clean, "vertex shared between charts", [](AtlasLayout& layout) {
        layout.triangles[0][0] = layout.triangles[layout.charts[1].firstTriangle][0];
    });
    requireRejected(clean, "wrong duplicate count", [](AtlasLayout& layout) {
        layout.duplicateVertices += 1;
    });
    requireRejected(clean, "wrong flip count", [](AtlasLayout& layout) {
        layout.flippedTriangles = 1;
    });
    requireRejected(clean, "wrong coverage", [](AtlasLayout& layout) {
        layout.coverage *= 0.5;
    });
    requireRejected(clean, "chart slots out of order", [](AtlasLayout& layout) {
        layout.charts[1].firstTriangle += 1;
    });
    requireRejected(clean, "source chart mismatch", [](AtlasLayout& layout) {
        layout.sourceChart[layout.chartTriangles[0]] = 5;
    });
    requireRejected(clean, "density that no chart follows", [](AtlasLayout& layout) {
        layout.texelsPerUnit *= 2.0;
    });
}

void testInvalidInput()
{
    Mesh mesh = unitCube();
    mesh.triangles[0] = {0, 1, 99};
    expectThrow<std::invalid_argument>([&] { (void)arcmesh::buildAtlas(mesh); },
                                      "atlas: a triangle index out of range must throw");

    Mesh notFinite = unitCube();
    notFinite.vertices[0].position = {std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0};
    expectThrow<std::invalid_argument>([&] { (void)arcmesh::buildAtlas(notFinite); },
                                      "atlas: a non-finite position must throw");

    Mesh huge = unitCube();
    huge.vertices[0].position = {1e200, 0.0, 0.0};
    expectThrow<std::invalid_argument>([&] { (void)arcmesh::buildAtlas(huge); },
                                      "atlas: a position that overflows the area must throw");

    Mesh cube = unitCube();
    AtlasOptions options;
    options.maxDistortion = std::numeric_limits<double>::quiet_NaN();
    expectThrow<std::invalid_argument>([&] { (void)arcmesh::buildAtlas(cube, options); },
                                      "atlas: a non-finite option must throw");
    std::cout << "  validation: four rejections\n";
}

// A request that cannot be honoured has to be reported, not looped on: forty charts of
// one texel do not fit in a 16 texel atlas that is capped at 16 texels, because four
// is all the usable 8x8 texels hold once the gutter is kept.
void testUnfittableAtlas()
{
    MeshBuilder builder;
    for (int index = 0; index < 40; ++index) {
        const double x = static_cast<double>(index) * 0.01;
        const std::uint32_t a = builder.add({x, 0.0, 0.0});
        const std::uint32_t b = builder.add({x + 0.01, 0.0, 0.0});
        const std::uint32_t c = builder.add({x, 0.01, 0.0});
        builder.triangle(a, b, c);
    }
    const Mesh mesh = builder.mesh;
    AtlasOptions options;
    options.targetAtlasSize = 16;
    options.gutter = 4;
    const AtlasLayout layout = arcmesh::buildAtlas(mesh, options);
    printLayout("forty charts in 16 texels", layout);
    require(layout.width > 16,
            "unfittable: without a cap the atlas grows to hold the charts, got " +
                std::to_string(layout.width));
    requireUsable(layout, mesh, "forty charts grown");

    options.maxAtlasSize = 16;
    expectThrow<std::runtime_error>([&] { (void)arcmesh::buildAtlas(mesh, options); },
                                   "unfittable: a capped atlas must report that it cannot fit");
    std::cout << "  unfittable: the capped atlas reports instead of looping\n";
}

template <class Action>
void run(std::string_view name, Action action)
{
    action();
    std::cout << "PASS " << name << '\n';
}

} // namespace

int main()
{
    try {
        run("unit cube", testUnitCube);
        run("sphere 32 cubed", testSphere);
        run("torus 32 cubed", testTorus);
        run("single triangle", testSingleTriangle);
        run("degenerate and tiny triangles", testDegenerateAndTiny);
        run("duplicate positions", testDuplicatePositions);
        run("unreferenced vertices and empty mesh", testUnreferencedVertices);
        run("sharp crease", testSharpCrease);
        run("packing fallback at 16 texels", testPackingFallback);
        run("requested density does not fit", testRequestedDensityDoesNotFit);
        run("uniform texel density", testUniformDensity);
        run("determinism", testDeterminism);
        run("validator rejects broken layouts", testValidatorRejectsBrokenLayouts);
        run("invalid input", testInvalidInput);
        run("atlas that cannot hold the charts", testUnfittableAtlas);
        std::cout << "All atlas tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Atlas test failed: " << error.what() << '\n';
        return 1;
    }
}
