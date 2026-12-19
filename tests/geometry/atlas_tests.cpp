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
    // Where the texel grid can hold a triangle, its UV area must be positive. Under one
    // texel of area the sign is float32 noise, which is the same floor validateAtlas uses,
    // so the helper cannot demand more than the validator promises.
    for (std::uint32_t slot = 0; slot < layout.triangles.size(); ++slot) {
        const auto& corners = layout.triangles[slot];
        const Uv& a = layout.vertices[corners[0]].uv;
        const Uv& b = layout.vertices[corners[1]].uv;
        const Uv& c = layout.vertices[corners[2]].uv;
        const double area =
            0.5 * ((static_cast<double>(b.u) - a.u) * (static_cast<double>(c.v) - a.v) -
                   (static_cast<double>(b.v) - a.v) * (static_cast<double>(c.u) - a.u)) *
            static_cast<double>(layout.width) * static_cast<double>(layout.height);
        if (!(std::fabs(area) >= 1.0)) {
            continue; // under a texel of area: no sign to check
        }
        require(area > 0.0, std::string(label) + ": slot " + std::to_string(slot) +
                                " is inverted, UV area " + std::to_string(area) + " texels");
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
              << layout.flippedTriangles << ", sub-texel "
              << layout.charting.subTexelTriangles << '\n';
}

bool sameLayout(const AtlasLayout& a, const AtlasLayout& b)
{
    if (a.width != b.width || a.height != b.height || a.gutter != b.gutter ||
        a.texelsPerUnit != b.texelsPerUnit || a.coverage != b.coverage ||
        a.maxDistortion != b.maxDistortion || a.meanDistortion != b.meanDistortion ||
        a.flippedTriangles != b.flippedTriangles || a.duplicateVertices != b.duplicateVertices ||
        a.vertices.size() != b.vertices.size() || a.triangles.size() != b.triangles.size() ||
        a.charts.size() != b.charts.size() || a.chartTriangles != b.chartTriangles ||
        a.sourceChart != b.sourceChart || a.triangleArea != b.triangleArea ||
        a.requestedAtlasSize != b.requestedAtlasSize ||
        arcmesh::describeCharting(a) != arcmesh::describeCharting(b) ||
        arcmesh::describeAtlasGrowth(a) != arcmesh::describeAtlasGrowth(b)) {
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
    AtlasOptions options;
    options.minChartTriangles = 1; // the cube tests the cone, not the grouping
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
    // Six unit faces at one density: the derived density climbs while the rectangles still
    // pack, so the atlas is used rather than half empty.
    require(layout.coverage > 0.55 && layout.coverage < 0.95,
            "cube: coverage " + std::to_string(layout.coverage) + " does not use the atlas");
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
    require(!layout.charts.empty(), "degenerate: the surface still has a chart");
    require(layout.coverage > 0.0 && layout.coverage < 1.0, "degenerate: coverage is a fraction");
    // The sliver is a fragment, so it shares a rectangle with the other fragments, but its
    // own triangles still get the density they are owed.
    double sliverTexels = 0.0;
    for (std::uint32_t slot = 0; slot < layout.triangles.size(); ++slot) {
        if (!(layout.triangleArea[slot] > 0.0f) || layout.triangleArea[slot] > 1e-5f) {
            continue;
        }
        const auto& corners = layout.triangles[slot];
        const Uv& a = layout.vertices[corners[0]].uv;
        const Uv& b = layout.vertices[corners[1]].uv;
        const Uv& c = layout.vertices[corners[2]].uv;
        const double u1 = (static_cast<double>(b.u) - a.u) * layout.width;
        const double v1 = (static_cast<double>(b.v) - a.v) * layout.height;
        const double u2 = (static_cast<double>(c.u) - a.u) * layout.width;
        const double v2 = (static_cast<double>(c.v) - a.v) * layout.height;
        sliverTexels += 0.5 * (u1 * v2 - v1 * u2);
    }
    requireNear(sliverTexels, 0.5e-6 * layout.texelsPerUnit * layout.texelsPerUnit,
                0.02 * 0.5e-6 * layout.texelsPerUnit * layout.texelsPerUnit + 1.0,
                "sliver: its triangles cover the texels the shared density gives them");
    // A chart whose triangles have no area at all still holds a rectangle of its own size.
    for (const auto& chart : layout.charts) {
        if (chart.worldArea == 0.0) {
            requireLessEqual(chart.texelArea, 8.0, "degenerate: a chart without area takes a few texels");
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
        requireLessEqual(chart.texelArea, 8.0, "zero area only: a chart takes a few texels");
    }
    requireLessEqual(flatLayout.coverage, 1e-5, "zero area only: the atlas stays empty");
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

    // Grouping is what the default does with fragments; this test is about the index graph,
    // so it keeps every chart separate.
    AtlasOptions options;
    options.minChartTriangles = 1;
    const AtlasLayout layout = arcmesh::buildAtlas(mesh, options);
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

// Two 2x1 sheets meeting at `degrees` along a shared edge, wound so both normals point
// away from the fold: a shallow crease is a chart the distortion limit allows, a right
// angle is not.
Mesh twoSheetsAtAngle(double degrees)
{
    const double radians = degrees * 3.14159265358979323846 / 180.0;
    MeshBuilder builder;
    const std::uint32_t v0 = builder.add({-1.0, -1.0, 0.0});
    const std::uint32_t v1 = builder.add({1.0, -1.0, 0.0});
    const std::uint32_t v2 = builder.add({1.0, 0.0, 0.0}); // shared edge
    const std::uint32_t v3 = builder.add({-1.0, 0.0, 0.0}); // shared edge
    const std::uint32_t v4 = builder.add({1.0, std::cos(radians), std::sin(radians)});
    const std::uint32_t v5 = builder.add({-1.0, std::cos(radians), std::sin(radians)});
    builder.quad(v0, v1, v2, v3);
    builder.quad(v3, v2, v4, v5);
    return builder.mesh;
}

void testSharpCrease()
{
    const Mesh mesh = twoSheetsAtAngle(90.0);
    AtlasOptions strict;
    strict.minChartTriangles = 1; // the crease tests the cone, not the grouping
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

    // A cone wide enough for the fold still cannot hold it: the distortion limit admits
    // only acos(1 / (1 + maxDistortion)) of tilt, so the two limits now agree and the fold
    // is two charts at every setting instead of one chart over the budget.
    AtlasOptions loose;
    loose.minChartTriangles = 1;
    loose.maxChartAngleDegrees = 150.0;
    loose.maxDistortion = 1.0;
    const AtlasLayout united = arcmesh::buildAtlas(mesh, loose);
    printLayout("crease 150 deg cone, distortion 1.0", united);
    requireUsable(united, mesh, "crease loose");
    require(united.charts.size() == 2,
            "crease: even a 150 degree cone cannot make a right angle one chart, got " +
                std::to_string(united.charts.size()));
    requireLessEqual(united.maxDistortion, loose.maxDistortion,
                     "crease: the distortion stays inside the widened limit");
    require(united.charting.coneDegrees < loose.maxChartAngleDegrees,
            "crease: the effective cone is clamped to what the distortion limit allows, got " +
                std::to_string(united.charting.coneDegrees));

    // A shallow fold is inside both limits and stays one chart, which is what makes the
    // pair of limits consistent rather than merely restrictive.
    const Mesh shallow = twoSheetsAtAngle(25.0);
    AtlasOptions options;
    options.minChartTriangles = 1;
    const AtlasLayout folded = arcmesh::buildAtlas(shallow, options);
    printLayout("crease 25 deg", folded);
    requireUsable(folded, shallow, "shallow crease");
    require(folded.charts.size() == 1,
            "shallow crease: 25 degrees of fold is inside the cone and the limit, got " +
                std::to_string(folded.charts.size()));
    require(folded.maxDistortion > 0.0 && folded.maxDistortion < options.maxDistortion,
            "shallow crease: some distortion is measured and it is inside the limit, got " +
                std::to_string(folded.maxDistortion));
}

void testPackingFallback()
{
    const Mesh mesh = unitCube();
    AtlasOptions options;
    options.targetAtlasSize = 16;
    options.gutter = 4;
    options.minChartTriangles = 1; // six faces, so the atlas has to grow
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

    // Two charts, one per square: the density comparison needs them separate, and two
    // squares three units apart would be one island each either way.
    AtlasOptions options;
    options.minChartTriangles = 1;
    const AtlasLayout layout = arcmesh::buildAtlas(mesh, options);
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

// A noisy surface: the marching-cubes sphere with each vertex pushed along its radius by a
// deterministic pseudo-random amount, which jitters the triangle normals by a few degrees.
// This is the shape a fused reconstruction has, and the one the charting has to survive:
// a chart set that follows every normal jump gives thousands of charts and thousands of
// seams. The bound is eight times what the current charting needs, and the fragmented
// version that charted around a single seed triangle normal blows through it by an order
// of magnitude.
Mesh noisySphere(double amplitude)
{
    Mesh mesh = marchingCubesSphere();
    std::uint32_t state = 0x2545F491u; // fixed LCG state, no rand()
    const auto next = [&state]() {
        state = state * 1664525u + 1013904223u;
        return static_cast<double>(state >> 8) / static_cast<double>(1u << 24);
    };
    for (auto& vertex : mesh.vertices) {
        const Vec3 direction = arcmesh::normalized(vertex.position);
        vertex.position = vertex.position + direction * (amplitude * (2.0 * next() - 1.0));
    }
    return mesh;
}

void testNoisySphere()
{
    const double voxel = 0.0625;
    Mesh mesh = noisySphere(0.12 * voxel);
    printLayout("noisy sphere", arcmesh::buildAtlas(mesh));
    const AtlasLayout layout = arcmesh::buildAtlas(mesh);
    requireUsable(layout, mesh, "noisy sphere");
    require(mesh.triangles.size() > 2000,
            "noisy sphere: expected a few thousand triangles, got " +
                std::to_string(mesh.triangles.size()));
    requireLessEqual(static_cast<double>(layout.charts.size()), 256.0,
                     "noisy sphere: chart count stays bounded, a chart per normal jump gives "
                     "thousands");
    requireLessEqual(layout.maxDistortion, AtlasOptions{}.maxDistortion,
                     "noisy sphere: the distortion limit still holds");
    require(layout.duplicateVertices < layout.vertices.size(),
            "noisy sphere: not every vertex can be a seam vertex");
    // The report is what a regression is read from: the histogram has to add up, and the
    // split reasons have to be there.
    std::uint32_t histogram = 0;
    for (const auto count : layout.charting.histogram) {
        histogram += count;
    }
    require(histogram == layout.charts.size(), "noisy sphere: the chart size histogram adds up");
    require(layout.charting.grown >= layout.charts.size(),
            "noisy sphere: growth seeds at least the charts that survive");
    require(layout.charting.charts == layout.charts.size(), "noisy sphere: the report counts charts");
    require(!arcmesh::describeCharting(layout).empty(), "noisy sphere: the report prints");
    const double mean = static_cast<double>(layout.triangles.size()) /
                        static_cast<double>(layout.charts.size());
    requireNear(layout.charting.meanChartTriangles, mean, 1e-9,
                "noisy sphere: the reported mean is the layout's mean");
    // The guard has to be able to fail. Charted the way the fragmented version charted, with
    // the raw 66 degree cone as the only limit and no merging or grouping, the same surface
    // splits far past the bound: that is the regime this test exists to catch.
    AtlasOptions fragmented;
    fragmented.minChartTriangles = 1;
    fragmented.maxDistortion = 4.0;         // 78.5 degrees, so the cone is the only limit
    fragmented.maxChartAngleDegrees = 66.0; // the cone the pipeline used before the clamp
    const AtlasLayout spread = arcmesh::buildAtlas(mesh, fragmented);
    printLayout("noisy sphere, raw 66 degree cone", spread);
    require(spread.charts.size() > 256,
            "noisy sphere: the raw 66 degree cone fragments, so the bound discriminates, got " +
                std::to_string(spread.charts.size()) + " charts");
    require(spread.charts.size() > 4 * layout.charts.size(),
            "noisy sphere: the fixed charting is at least four times coarser than the "
            "fragmenting one, got " + std::to_string(layout.charts.size()) + " against " +
                std::to_string(spread.charts.size()));
}

// Grouping and the growth report: loose fragments share one rectangle instead of one
// rectangle each, and a packer that has to grow the atlas says so.
void testGroupingAndGrowthReport()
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

    AtlasOptions separate;
    separate.minChartTriangles = 1;
    const AtlasLayout many = arcmesh::buildAtlas(mesh, separate);
    printLayout("forty loose triangles, no grouping", many);
    requireUsable(many, mesh, "loose triangles");
    require(many.charts.size() == 40, "loose triangles: one chart per fragment without grouping");

    AtlasOptions grouped;
    grouped.targetAtlasSize = 256;
    const AtlasLayout few = arcmesh::buildAtlas(mesh, grouped);
    printLayout("forty loose triangles, grouped", few);
    requireUsable(few, mesh, "grouped fragments");
    require(few.charts.size() < many.charts.size(),
            "grouping: fragments share rectangles instead of each taking one, got " +
                std::to_string(few.charts.size()) + " against " + std::to_string(many.charts.size()));
    // Either route counts: fragments below the threshold are merged into a neighbour, and
    // what is left is grouped so one rectangle carries several islands.
    require(few.charting.merged + few.charting.grouped > 0,
            "grouping: the report counts merged or grouped fragments, got merged " +
                std::to_string(few.charting.merged) + " grouped " +
                std::to_string(few.charting.grouped));
    require(few.coverage < many.coverage,
            "grouping: one rectangle per group wastes less atlas than one per fragment");

    require(many.requestedAtlasSize == 2048, "growth: the requested size is recorded");
    require(few.requestedAtlasSize == 256, "growth: the requested size is recorded");
    require(arcmesh::describeAtlasGrowth(many).empty(),
            "growth: an atlas that did not grow reports nothing, said: " +
                arcmesh::describeAtlasGrowth(many));
    AtlasOptions tight;
    tight.targetAtlasSize = 16;
    tight.gutter = 4;
    tight.minChartTriangles = 1;
    const AtlasLayout grown = arcmesh::buildAtlas(mesh, tight);
    printLayout("forty charts in 16 texels", grown);
    require(grown.width > grown.requestedAtlasSize, "growth: the atlas had to grow");
    const std::string growth = arcmesh::describeAtlasGrowth(grown);
    require(!growth.empty(), "growth: the growth is reported, not silent");
    require(growth.find("grew from 16") != std::string::npos,
            "growth: the report names the requested size, said: " + growth);
    require(growth.find(std::to_string(grown.width)) != std::string::npos,
            "growth: the report names the achieved size, said: " + growth);
    std::string error;
    require(arcmesh::validateAtlas(grown, &error), "growth: the grown atlas validates: " + error);
}

// The distortion limit is a property of the mapping, not of the atlas size: a chart is
// projected once and scaled isotropically, so the same charts must measure the same
// distortion at 128 texels and at 2048. A limit that only holds at the largest atlas is a
// limit the pipeline silently violates when the caller asks for a small texture.
void testDistortionAtEveryAtlasSize()
{
    const Mesh sphere = marchingCubesSphere();
    const Mesh noisy = noisySphere(0.12 * 0.0625);
    const std::uint32_t sizes[] = {128, 256, 512, 1024, 2048};
    double largest = 0.0;
    for (const Mesh* mesh : {&sphere, &noisy}) {
        std::size_t previousCharts = 0;
        for (const std::uint32_t size : sizes) {
            AtlasOptions options;
            options.targetAtlasSize = size;
            const AtlasLayout layout = arcmesh::buildAtlas(*mesh, options);
            const std::string label =
                std::string(mesh == &sphere ? "sphere" : "noisy sphere") + " " +
                std::to_string(size);
            printLayout(label, layout);
            requireUsable(layout, *mesh, label);
            requireLessEqual(layout.maxDistortion, 0.25,
                             label + ": the distortion limit holds at this atlas size");
            requireNear(layout.charting.meanChartTriangles,
                        static_cast<double>(layout.triangles.size()) /
                            static_cast<double>(layout.charts.size()),
                        1e-9, label + ": the mean is the layout's mean");
            if (previousCharts != 0) {
                // Charting does not see the atlas size; only the density does.
                require(layout.charts.size() == previousCharts,
                        label + ": the chart set does not depend on the atlas size");
            }
            previousCharts = layout.charts.size();
            largest = std::max(largest, layout.maxDistortion);
        }
    }
    require(largest > 0.01, "distortion: the surface is tilted enough to measure something");
}

// A surface finer than the atlas: one triangle the texel grid resolves and one a hundred
// times smaller. The small triangle's UVs are a fraction of a texel apart, so no Jacobian
// can be read off them. Counting it is the honest answer; measuring it would put
// quantisation noise into maxDistortion and make the layout look like it breaks a limit it
// keeps wherever the mapping is representable.
void testSubTexelResolution()
{
    MeshBuilder builder;
    const std::uint32_t a = builder.add({0.0, 0.0, 0.0});
    const std::uint32_t b = builder.add({1.0, 0.0, 0.0});
    const std::uint32_t c = builder.add({0.0, 1.0, 0.0});
    builder.triangle(a, b, c);
    const std::uint32_t d = builder.add({10.0, 0.0, 0.0});
    const std::uint32_t e = builder.add({10.001, 0.0, 0.0});
    const std::uint32_t f = builder.add({10.0, 0.001, 0.0});
    builder.triangle(d, e, f);
    const Mesh mesh = builder.mesh;

    AtlasOptions small;
    small.targetAtlasSize = 128;
    const AtlasLayout coarse = arcmesh::buildAtlas(mesh, small);
    printLayout("fine detail at 128", coarse);
    requireUsable(coarse, mesh, "fine detail at 128");
    require(coarse.charting.subTexelTriangles >= 1,
            "sub-texel: a triangle a hundred times smaller than its neighbour is under a texel "
            "at 128, got " + std::to_string(coarse.charting.subTexelTriangles));
    requireLessEqual(coarse.maxDistortion, AtlasOptions{}.maxDistortion,
                     "sub-texel: a mapping the grid cannot hold does not break the limit");

    AtlasOptions fine;
    fine.targetAtlasSize = 4096;
    const AtlasLayout detailed = arcmesh::buildAtlas(mesh, fine);
    printLayout("fine detail at 4096", detailed);
    requireUsable(detailed, mesh, "fine detail at 4096");
    require(detailed.charting.subTexelTriangles == 0,
            "sub-texel: the same surface is representable at 4096, got " +
                std::to_string(detailed.charting.subTexelTriangles));
    requireLessEqual(detailed.maxDistortion, AtlasOptions{}.maxDistortion,
                     "sub-texel: the limit holds where the mapping is representable");
}

// A mesh made of the ways a triangle can have no area: three coincident positions at
// distinct indices, three collinear ones, one vertex named three times, and a sliver whose
// world area is 1e-14. None of them can be oriented, and a layout must not be rejected for
// the sign of a UV area that is float32 noise. They still keep their slots - sourceChart
// stays total and chartTriangles stays a partition - and the count is reported.
void testDegenerateTrianglesValidator()
{
    MeshBuilder builder;
    addSquare(builder, 1.0, 0.0);
    const std::uint32_t p0 = builder.add({2.25, 0.25, 0.0});
    const std::uint32_t p1 = builder.add({2.25, 0.25, 0.0});
    const std::uint32_t p2 = builder.add({2.25, 0.25, 0.0});
    builder.triangle(p0, p1, p2);
    const std::uint32_t q0 = builder.add({2.0, 0.0, 0.0});
    const std::uint32_t q1 = builder.add({2.5, 0.5, 0.0});
    const std::uint32_t q2 = builder.add({2.75, 0.75, 0.0});
    builder.triangle(q0, q1, q2);
    const std::uint32_t r0 = builder.add({2.75, 0.25, 0.0});
    builder.triangle(r0, r0, r0);
    // World area 0.5 * 1 * 2e-14 = 1e-14: a normal float, no area a texel could show.
    const std::uint32_t t0 = builder.add({2.0, 2.0, 0.0});
    const std::uint32_t t1 = builder.add({3.0, 2.0, 0.0});
    const std::uint32_t t2 = builder.add({2.5, 2.0 + 2e-14, 0.0});
    builder.triangle(t0, t1, t2);
    const Mesh mesh = builder.mesh;

    const AtlasLayout layout = arcmesh::buildAtlas(mesh);
    printLayout("degenerate triangles", layout);
    require(layout.triangles.size() == mesh.triangles.size(),
            "degenerate: every triangle keeps its slot");
    requireUsable(layout, mesh, "degenerate triangles");
    require(layout.charting.degenerateTriangles == 3,
            "degenerate: the zero-area triangles are counted, got " +
                std::to_string(layout.charting.degenerateTriangles) + " of 4 degenerate ones");
    require(layout.charting.subTexelTriangles >= 1,
            "degenerate: the 1e-14 sliver is a normal float, so it is sub-texel, not degenerate");
    require(layout.flippedTriangles == 0, "degenerate: no triangle is reported as flipped");

    // Parts of the layout contract that a degenerate triangle must not break.
    std::vector<std::uint32_t> slots = layout.chartTriangles;
    std::sort(slots.begin(), slots.end());
    for (std::size_t index = 0; index < slots.size(); ++index) {
        require(slots[index] == index, "degenerate: chartTriangles is a partition of the triangles");
    }
    for (std::size_t triangle = 0; triangle < layout.sourceChart.size(); ++triangle) {
        require(layout.sourceChart[triangle] < layout.charts.size(),
                "degenerate: every source triangle has a chart, triangle " +
                    std::to_string(triangle));
    }
    for (const auto& vertex : layout.vertices) {
        require(std::isfinite(vertex.uv.u) && std::isfinite(vertex.uv.v),
                "degenerate: every UV is finite");
        require(vertex.uv.u >= 0.0f && vertex.uv.u <= 1.0f && vertex.uv.v >= 0.0f &&
                    vertex.uv.v <= 1.0f,
                "degenerate: every UV is inside the atlas");
    }
    // The rest of the mesh still gets texels: the square's charts carry area and its
    // triangles a positive UV area.
    double squareTexels = 0.0;
    for (const auto& chart : layout.charts) {
        if (chart.worldArea > 1e-3) {
            squareTexels += chart.texelArea;
            require(chart.texelArea >= 1.0, "degenerate: a chart with area gets at least a texel");
        }
    }
    require(squareTexels > 0.0, "degenerate: the rest of the mesh still occupies the atlas");

    // A real inversion must still be caught: swapping two corners of the square's largest
    // triangle inverts a UV triangle many texels across.
    AtlasLayout inverted = layout;
    std::size_t worst = 0;
    for (std::size_t slot = 0; slot < inverted.triangles.size(); ++slot) {
        if (inverted.triangleArea[slot] > inverted.triangleArea[worst]) {
            worst = slot;
        }
    }
    std::swap(inverted.triangles[worst][1], inverted.triangles[worst][2]);
    std::string error;
    require(!arcmesh::validateAtlas(inverted, &error),
            "degenerate: an inverted triangle a texel or more across is still rejected");
    require(error.find("flipped") != std::string::npos,
            "degenerate: the rejection names the flipped triangle, said: " + error);
    const std::string report = arcmesh::describeCharting(layout);
    require(report.find("degenerate 3") != std::string::npos,
            "degenerate: the report carries the count, said: " + report);
}

// Hand-built layout in a 64x64 atlas (texel coordinates in `pool`), shaped so
// every validateAtlas rule holds except possibly the within-chart overlap
// rule: shared edges and vertex touches pass, positive-area intersections of
// two UV triangles in one chart are rejected naming the overlap.
AtlasLayout handLayout(const std::vector<std::pair<double, double>>& pool,
                       const std::vector<std::array<std::uint32_t, 3>>& tris)
{
    AtlasLayout layout;
    layout.width = 64;
    layout.height = 64;
    layout.requestedAtlasSize = 64;
    layout.gutter = 4;
    layout.texelsPerUnit = 1.0;
    for (std::size_t i = 0; i < pool.size(); ++i) {
        arcmesh::AtlasVertex vertex;
        vertex.sourceVertex = static_cast<std::uint32_t>(i);
        vertex.uv = {static_cast<float>(pool[i].first / 64.0),
                     static_cast<float>(pool[i].second / 64.0)};
        layout.vertices.push_back(vertex);
    }
    double rectArea = 0.0;
    for (std::size_t slot = 0; slot < tris.size(); ++slot) {
        layout.triangles.push_back(tris[slot]);
        layout.chartTriangles.push_back(static_cast<std::uint32_t>(slot));
        layout.sourceChart.push_back(0);
        const double x0 = static_cast<double>(layout.vertices[tris[slot][0]].uv.u) * 64.0;
        const double y0 = static_cast<double>(layout.vertices[tris[slot][0]].uv.v) * 64.0;
        const double x1 = static_cast<double>(layout.vertices[tris[slot][1]].uv.u) * 64.0;
        const double y1 = static_cast<double>(layout.vertices[tris[slot][1]].uv.v) * 64.0;
        const double x2 = static_cast<double>(layout.vertices[tris[slot][2]].uv.u) * 64.0;
        const double y2 = static_cast<double>(layout.vertices[tris[slot][2]].uv.v) * 64.0;
        const double area = std::fabs(0.5 * ((x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)));
        layout.triangleArea.push_back(static_cast<float>(area));
        rectArea += area;
    }
    AtlasChart chart;
    chart.firstTriangle = 0;
    chart.triangleCount = static_cast<std::uint32_t>(tris.size());
    chart.rect = {4, 4, 56, 56};
    chart.worldArea = rectArea;
    chart.texelArea = 56.0 * 56.0;
    layout.charts.push_back(chart);
    layout.coverage = 3136.0 / 4096.0;
    layout.charting.charts = 1;
    layout.charting.maxChartTriangles = static_cast<std::uint32_t>(tris.size());
    layout.charting.meanChartTriangles = static_cast<double>(tris.size());
    ++layout.charting.histogram[tris.size() <= 3 ? 1 : 2];
    return layout;
}

void testWithinChartOverlapValidation()
{
    const auto clean = [](const std::vector<std::pair<double, double>>& pool,
                          const std::vector<std::array<std::uint32_t, 3>>& tris,
                          std::string_view label) {
        requireValid(handLayout(pool, tris), label);
    };
    const auto overlaps = [](const std::vector<std::pair<double, double>>& pool,
                             const std::vector<std::array<std::uint32_t, 3>>& tris,
                             std::string_view label) {
        const AtlasLayout layout = handLayout(pool, tris);
        std::string error;
        require(!arcmesh::validateAtlas(layout, &error),
                std::string(label) + ": a positive-area UV overlap must be rejected");
        require(error.find("overlap") != std::string::npos,
                std::string(label) + ": the rejection names the overlap, said: " + error);
    };
    clean({{8, 8}, {24, 8}, {24, 24}, {8, 24}}, {{0, 1, 3}, {1, 2, 3}}, "overlap: shared edge");
    clean({{8, 8}, {20, 8}, {8, 20}, {32, 20}, {20, 20}}, {{0, 1, 2}, {1, 3, 4}},
          "overlap: vertex touch");
    clean({{8, 8}, {40, 8}, {8, 40}, {16, 16}, {24, 24}}, {{0, 1, 2}, {3, 3, 4}},
          "overlap: repeated-vertex zero-area triangle");
    overlaps({{8, 8}, {32, 8}, {8, 32}}, {{0, 1, 2}, {0, 1, 2}}, "overlap: identical");
    overlaps({{8, 8}, {40, 8}, {8, 40}, {16, 16}, {24, 16}, {16, 24}}, {{0, 1, 2}, {3, 4, 5}},
             "overlap: nested");
    overlaps({{8, 16}, {40, 16}, {24, 40}, {24, 8}, {40, 40}, {8, 40}}, {{0, 1, 2}, {3, 4, 5}},
             "overlap: crossing");
    overlaps({{8, 8}, {40, 8}, {8, 40}, {20, 20}, {20.5, 20}, {20, 20.5}}, {{0, 1, 2}, {3, 4, 5}},
             "overlap: sub-texel nested");
    overlaps({{8, 8}, {40, 8}, {8, 40}, {16, 16}, {64, 0}, {0, 64}}, {{0, 1, 2}, {3, 4, 5}},
             "overlap: vertex on edge");
    overlaps({{8, 8}, {32, 8}, {8, 32}, {16, 8}, {40, 8}, {16, 24}}, {{0, 1, 2}, {3, 4, 5}},
             "overlap: partial edge same side");
    // Two disjoint overlapping pairs in one chart: the identical pair holds
    // slots 0-1 but the nested pair sits at smaller minX, so the sweep
    // (and its banded fast path) must report slots 2 and 3 first.
    {
        const AtlasLayout layout = handLayout(
            {{36, 36}, {56, 36}, {36, 56}, {8, 8}, {32, 8}, {8, 32}, {12, 12}, {20, 12}, {12, 20}},
            {{0, 1, 2}, {0, 1, 2}, {3, 4, 5}, {6, 7, 8}});
        std::string error;
        require(!arcmesh::validateAtlas(layout, &error),
                "overlap: two pairs must be rejected");
        require(error.find("slots 2 and 3") != std::string::npos,
                "overlap: the first hit in sweep order is slots 2 and 3, said: " + error);
    }
}

// A two-turn helicoid projects successive turns onto the same footprint with
// every triangle keeping positive projected area, so only the pairwise
// overlap test can see the fold. The builder must split it into overlapping-
// free charts (counted in overlapSplits); a flat grid must not split at all.
void testOverlapFreeCharts()
{
    constexpr std::uint32_t kTheta = 64;
    constexpr std::uint32_t kRadial = 10;
    const double turns = 4.0 * 3.14159265358979323846;
    const double pitch = 2.0 / turns;
    Mesh helicoid;
    const auto point = [pitch, turns](std::uint32_t i, std::uint32_t j) {
        const double theta = turns * static_cast<double>(i) / kTheta;
        const double r = 0.3 + 1.0 * static_cast<double>(j) / kRadial;
        return std::pair<Vec3, Vec3>{{r * std::cos(theta), r * std::sin(theta), pitch * theta},
                                     arcmesh::normalized(Vec3{pitch * std::sin(theta),
                                                              -pitch * std::cos(theta), r})};
    };
    for (std::uint32_t i = 0; i <= kTheta; ++i) {
        for (std::uint32_t j = 0; j <= kRadial; ++j) {
            const auto [position, normal] = point(i, j);
            helicoid.vertices.push_back({position, normal, 1.0f});
        }
    }
    const auto index = [kRadial](std::uint32_t i, std::uint32_t j) { return i * (kRadial + 1) + j; };
    const auto addTriOriented = [&helicoid, pitch](std::uint32_t a, std::uint32_t b,
                                                   std::uint32_t c) {
        std::array<std::uint32_t, 3> tri = {a, b, c};
        const Vec3 centroid = (helicoid.vertices[a].position + helicoid.vertices[b].position +
                               helicoid.vertices[c].position) /
                              3.0;
        const Vec3 geometric = arcmesh::cross(helicoid.vertices[b].position - helicoid.vertices[a].position,
                                              helicoid.vertices[c].position - helicoid.vertices[a].position);
        const double theta = std::atan2(centroid.y, centroid.x);
        const double r = std::hypot(centroid.x, centroid.y);
        const Vec3 wanted{pitch * std::sin(theta), -pitch * std::cos(theta), r};
        if (arcmesh::dot(geometric, wanted) < 0.0) {
            std::swap(tri[1], tri[2]);
        }
        helicoid.triangles.push_back(tri);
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
    AtlasOptions options;
    options.targetAtlasSize = 256;
    options.gutter = 4;
    const AtlasLayout folded = arcmesh::buildAtlas(helicoid, options);
    requireUsable(folded, helicoid, "overlap builder: helicoid");
    // Exact pins (atlas-perf-scale): the fast paths must not move a single
    // acceptance decision on this mesh — chart count, split reasons and
    // merge outcomes are all observable in the report.
    require(folded.charts.size() == 12,
            "overlap builder: the helicoid pins at 12 charts, got " +
                std::to_string(folded.charts.size()));
    require(folded.charting.overlapSplits == 4,
            "overlap builder: the helicoid pins at 4 overlap splits, got " +
                std::to_string(folded.charting.overlapSplits));
    require(folded.charting.merged == 98,
            "overlap builder: the helicoid pins at 98 merges, got " +
                std::to_string(folded.charting.merged));
    require(folded.charting.mergeRefusals == 14,
            "overlap builder: the helicoid pins at 14 merge refusals, got " +
                std::to_string(folded.charting.mergeRefusals));
    require(folded.charts.size() > 1, "overlap builder: the helicoid must split into several charts");
    require(folded.charting.overlapSplits > 0,
            "overlap builder: the helicoid splits must be counted as overlap splits, got " +
                std::to_string(folded.charting.overlapSplits));

    MeshBuilder grid;
    constexpr std::uint32_t kGrid = 12;
    std::vector<std::uint32_t> ids;
    for (std::uint32_t row = 0; row <= kGrid; ++row) {
        for (std::uint32_t column = 0; column <= kGrid; ++column) {
            ids.push_back(grid.add({static_cast<double>(column) * 0.25,
                                    static_cast<double>(row) * 0.25, 0.0}));
        }
    }
    for (std::uint32_t row = 0; row < kGrid; ++row) {
        for (std::uint32_t column = 0; column < kGrid; ++column) {
            const std::uint32_t a = ids[row * (kGrid + 1) + column];
            const std::uint32_t b = a + 1;
            const std::uint32_t c = a + kGrid + 1;
            const std::uint32_t d = c + 1;
            grid.quad(a, b, c, d);
        }
    }
    const AtlasLayout flat = arcmesh::buildAtlas(grid.mesh, options);
    requireUsable(flat, grid.mesh, "overlap builder: flat grid");
    require(flat.charting.overlapSplits == 0,
            "overlap builder: a flat grid has no overlap splits, got " +
                std::to_string(flat.charting.overlapSplits));
}

// The two strings a layout exposes for a log line go into a JSON string, so they must not
// carry a double quote or a backslash: those are the two characters a writer that does not
// escape turns into an unparseable report, and the empty string on both sides of a stray
// quote is what made every --json run unreadable.
void testDescriptionsAreJsonSafe()
{
    const char quote = '"';
    const char backslash = 92; // written as a code so no escape can be lost on the way in
    const auto check = [quote, backslash](const AtlasLayout& layout, const std::string& label) {
        const std::string charting = arcmesh::describeCharting(layout);
        require(!charting.empty(), label + ": the charting line is not empty");
        require(charting.find(quote) == std::string::npos,
                label + ": the charting line carries no double quote, said: " + charting);
        require(charting.find(backslash) == std::string::npos,
                label + ": the charting line carries no backslash, said: " + charting);
        require(charting.rfind("charts ", 0) == 0,
                label + ": the charting line starts with its own text, not a quote, said: " +
                    charting);
        require(charting.back() != quote, label + ": the charting line does not end in a quote");
        const std::string growth = arcmesh::describeAtlasGrowth(layout);
        require(growth.find(quote) == std::string::npos,
                label + ": the growth line carries no double quote, said: " + growth);
        require(growth.find(backslash) == std::string::npos,
                label + ": the growth line carries no backslash, said: " + growth);
    };
    AtlasOptions options;
    options.targetAtlasSize = 256;
    const AtlasLayout cube = arcmesh::buildAtlas(unitCube(), options);
    check(cube, "cube descriptions");
    const AtlasLayout sphere = arcmesh::buildAtlas(marchingCubesSphere(), options);
    check(sphere, "sphere descriptions");
    require(sphere.charts.size() > 1, "sphere descriptions: the sphere has many charts");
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
    AtlasOptions options;
    options.minChartTriangles = 1; // several charts to corrupt
    const AtlasLayout clean = arcmesh::buildAtlas(mesh, options);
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

// Rectangle-pair failures are reported in (chart, chart) lexicographic
// order however they are enumerated internally (atlas-perf-scale x-sweep):
// with two overlapping pairs the earlier pair is named, with only the later
// pair broken it is named, and a gutter violation on the earlier pair beats
// an overlap on the later one.
void testValidatorRectangleOrder()
{
    const Mesh mesh = unitCube();
    AtlasOptions options;
    options.minChartTriangles = 1; // several charts to corrupt
    const AtlasLayout clean = arcmesh::buildAtlas(mesh, options);
    require(clean.charts.size() >= 4, "rect order: the cube gives several charts to corrupt");
    requireValid(clean, "rect order");

    const auto expectNamed = [&clean](AtlasLayout layout, const char* pairText,
                                      const char* kindText, std::string_view label) {
        std::string error;
        require(!arcmesh::validateAtlas(layout, &error),
                std::string(label) + ": the corrupt layout must be rejected");
        require(error.find(pairText) != std::string::npos,
                std::string(label) + ": the first failing pair is named, said: " + error);
        require(error.find(kindText) != std::string::npos,
                std::string(label) + ": the failure kind is named, said: " + error);
        (void)clean;
    };

    {
        AtlasLayout layout = clean;
        layout.charts[1].rect[0] = layout.charts[0].rect[0];
        layout.charts[1].rect[1] = layout.charts[0].rect[1];
        layout.charts[3].rect[0] = layout.charts[2].rect[0];
        layout.charts[3].rect[1] = layout.charts[2].rect[1];
        expectNamed(layout, "chart 0 and chart 1", "rectangles overlap",
                    "rect order: two overlapping pairs");
    }
    {
        AtlasLayout layout = clean;
        layout.charts[3].rect[0] = layout.charts[2].rect[0];
        layout.charts[3].rect[1] = layout.charts[2].rect[1];
        expectNamed(layout, "chart 2 and chart 3", "rectangles overlap",
                    "rect order: only the later pair overlaps");
    }
    {
        AtlasLayout layout = clean;
        layout.charts[1].rect[0] = layout.charts[0].rect[0] + layout.charts[0].rect[2] + 1;
        layout.charts[1].rect[1] = layout.charts[0].rect[1];
        layout.charts[3].rect[0] = layout.charts[2].rect[0];
        layout.charts[3].rect[1] = layout.charts[2].rect[1];
        require(layout.charts[1].rect[0] + layout.charts[1].rect[2] + layout.gutter <=
                    layout.width,
                "rect order: the gutter-corrupt chart stays inside the atlas");
        expectNamed(layout, "chart 0 and chart 1", "gutter",
                    "rect order: gutter pair beats later overlap");
    }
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
    options.minChartTriangles = 1; // forty separate rectangles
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
        run("within-chart UV overlap validation", testWithinChartOverlapValidation);
        run("overlap-free builder charts", testOverlapFreeCharts);
        run("validator rejects broken layouts", testValidatorRejectsBrokenLayouts);
        run("validator rectangle order", testValidatorRectangleOrder);
        run("invalid input", testInvalidInput);
        run("noisy sphere", testNoisySphere);
        run("distortion at every atlas size", testDistortionAtEveryAtlasSize);
        run("sub-texel resolution", testSubTexelResolution);
        run("degenerate triangles in the validator", testDegenerateTrianglesValidator);
        run("descriptions are json safe", testDescriptionsAreJsonSafe);
        run("grouping and growth report", testGroupingAndGrowthReport);
        run("atlas that cannot hold the charts", testUnfittableAtlas);
        std::cout << "All atlas tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Atlas test failed: " << error.what() << '\n';
        return 1;
    }
}
