#pragma once

// Synthetic calibrated scenes for the T022 bake tests.
//
// Three properties make these scenes checkable rather than merely plausible:
//
//  - Atlas patches are built here, by hand, from the mesh: the atlas module is a
//    separate workstream and the bake must not be tested through it.
//  - A plane patch can be placed so that its texel centres land exactly on
//    integer source pixels. Bilinear interpolation at an integer pixel centre is
//    that pixel, so the analytic colour of the surface point is the expected
//    texel colour and no interpolation error has to be guessed at.
//  - Images and depth maps come from the same geometry: depth maps are rendered
//    analytically for planes (testkit/sweep_scene.h) or by tracing the mesh
//    triangles themselves for curved surfaces, so a texel's world point is a
//    point the view really saw.

#include "geometry/analytic_field.h"
#include "geometry/atlas.h"
#include "geometry/bake.h"
#include "geometry/bvh.h"
#include "geometry/camera.h"
#include "geometry/marching_cubes.h"
#include "geometry/raster.h"
#include "geometry/sweep.h"
#include "image/linear_image.h"
#include "image/pyramid.h"
#include "testkit/sweep_scene.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace arcmesh::testkit {

// One rectangular grid patch of the mesh plus the atlas rectangle it is mapped
// into. Vertices are stored row-major, (columns + 1) * (rows + 1) of them, and
// the patch owns 2 * columns * rows consecutive mesh triangles.
struct GridPatch {
    std::uint32_t firstVertex = 0;
    std::uint32_t columns = 0;
    std::uint32_t rows = 0;
    std::uint32_t firstTriangle = 0;
    // Chart rectangle in atlas texels: the area this chart owns.
    std::uint32_t rectX = 0;
    std::uint32_t rectY = 0;
    std::uint32_t rectWidth = 0;
    std::uint32_t rectHeight = 0;
    // Patch area in atlas texels, inside the rectangle. A patch smaller than its
    // rectangle leaves padding that the gutter fill is expected to cover.
    double uvX0 = 0.0;
    double uvY0 = 0.0;
    double uvX1 = 0.0;
    double uvY1 = 0.0;
};

// Appends a plane grid in z = planeZ with the given outward normal (the bake's
// incidence test uses the vertex normals, so a surface seen from the -z side
// must carry a -z normal even though the geometric winding is arbitrary here).
[[nodiscard]] inline GridPatch appendPlaneGrid(Mesh& mesh, std::uint32_t columns,
                                               std::uint32_t rows, double x0, double x1,
                                               double y0, double y1, double planeZ,
                                               const Vec3& normal)
{
    GridPatch patch;
    patch.firstVertex = static_cast<std::uint32_t>(mesh.vertices.size());
    patch.columns = columns;
    patch.rows = rows;
    patch.firstTriangle = static_cast<std::uint32_t>(mesh.triangles.size());
    for (std::uint32_t row = 0; row <= rows; ++row) {
        for (std::uint32_t column = 0; column <= columns; ++column) {
            MeshVertex vertex;
            vertex.position = {x0 + (x1 - x0) * static_cast<double>(column) /
                                        static_cast<double>(columns),
                               y0 + (y1 - y0) * static_cast<double>(row) /
                                        static_cast<double>(rows),
                               planeZ};
            vertex.normal = normal;
            vertex.confidence = 1.0f;
            mesh.vertices.push_back(vertex);
        }
    }
    for (std::uint32_t row = 0; row < rows; ++row) {
        for (std::uint32_t column = 0; column < columns; ++column) {
            const std::uint32_t a = patch.firstVertex + row * (columns + 1) + column;
            const std::uint32_t b = a + 1;
            const std::uint32_t c = a + columns + 1;
            const std::uint32_t d = c + 1;
            mesh.triangles.push_back({a, b, d});
            mesh.triangles.push_back({a, d, c});
        }
    }
    return patch;
}

// A convex quad: four vertices in order, two triangles. Used as a rod in front
// of a plane when the occluder has to be mesh geometry.
inline std::uint32_t appendQuad(Mesh& mesh, const Vec3& p0, const Vec3& p1, const Vec3& p2,
                                const Vec3& p3, const Vec3& normal)
{
    const std::uint32_t first = static_cast<std::uint32_t>(mesh.vertices.size());
    for (const Vec3* corner : {&p0, &p1, &p2, &p3}) {
        MeshVertex vertex;
        vertex.position = *corner;
        vertex.normal = normal;
        vertex.confidence = 1.0f;
        mesh.vertices.push_back(vertex);
    }
    mesh.triangles.push_back({first, first + 1, first + 2});
    mesh.triangles.push_back({first, first + 2, first + 3});
    return first;
}

// Sets the atlas rectangle and the patch area of a grid patch.
inline void setPatchArea(GridPatch& patch, std::uint32_t rectX, std::uint32_t rectY,
                         std::uint32_t rectWidth, std::uint32_t rectHeight, double uvX0,
                         double uvY0, double uvX1, double uvY1)
{
    patch.rectX = rectX;
    patch.rectY = rectY;
    patch.rectWidth = rectWidth;
    patch.rectHeight = rectHeight;
    patch.uvX0 = uvX0;
    patch.uvY0 = uvY0;
    patch.uvX1 = uvX1;
    patch.uvY1 = uvY1;
}

// sourceChart is indexed by source triangle, so it has to be sized from the
// largest source triangle the layout references.
inline void fillSourceChart(AtlasLayout& layout)
{
    std::uint32_t largest = 0;
    bool any = false;
    for (const std::uint32_t source : layout.chartTriangles) {
        largest = any ? std::max(largest, source) : source;
        any = true;
    }
    layout.sourceChart.assign(any ? static_cast<std::size_t>(largest) + 1 : 0, 0);
    for (std::uint32_t chart = 0; chart < layout.charts.size(); ++chart) {
        const auto& entry = layout.charts[chart];
        for (std::uint32_t slot = 0; slot < entry.triangleCount; ++slot) {
            layout.sourceChart[layout.chartTriangles[entry.firstTriangle + slot]] = chart;
        }
    }
}

// One chart per patch, one atlas vertex per patch corner (so a source vertex in
// two patches is duplicated, which is exactly the seam the levelling resolves).
[[nodiscard]] inline AtlasLayout buildPatchLayout(const std::vector<GridPatch>& patches,
                                                  std::uint32_t width, std::uint32_t height,
                                                  std::uint32_t gutter)
{
    AtlasLayout layout;
    layout.width = width;
    layout.height = height;
    layout.gutter = gutter;
    for (const auto& patch : patches) {
        AtlasChart chart;
        chart.firstTriangle = static_cast<std::uint32_t>(layout.chartTriangles.size());
        chart.triangleCount = 2 * patch.columns * patch.rows;
        chart.rect = {patch.rectX, patch.rectY, patch.rectWidth, patch.rectHeight};
        chart.seedNormal = {0.0, 0.0, 1.0};
        const auto firstAtlasVertex = static_cast<std::uint32_t>(layout.vertices.size());
        for (std::uint32_t row = 0; row <= patch.rows; ++row) {
            for (std::uint32_t column = 0; column <= patch.columns; ++column) {
                AtlasVertex vertex;
                vertex.sourceVertex = patch.firstVertex + row * (patch.columns + 1) + column;
                const double tu =
                    static_cast<double>(column) / static_cast<double>(patch.columns);
                const double tv = static_cast<double>(row) / static_cast<double>(patch.rows);
                vertex.uv = {
                    static_cast<float>((patch.uvX0 + tu * (patch.uvX1 - patch.uvX0)) /
                                       static_cast<double>(width)),
                    static_cast<float>((patch.uvY0 + tv * (patch.uvY1 - patch.uvY0)) /
                                       static_cast<double>(height))};
                layout.vertices.push_back(vertex);
            }
        }
        for (std::uint32_t row = 0; row < patch.rows; ++row) {
            for (std::uint32_t column = 0; column < patch.columns; ++column) {
                const std::uint32_t a = firstAtlasVertex + row * (patch.columns + 1) + column;
                const std::uint32_t b = a + 1;
                const std::uint32_t c = a + patch.columns + 1;
                const std::uint32_t d = c + 1;
                layout.triangles.push_back({a, b, d});
                layout.triangles.push_back({a, d, c});
                layout.chartTriangles.push_back(patch.firstTriangle +
                                                2 * row * patch.columns + 2 * column);
                layout.chartTriangles.push_back(patch.firstTriangle +
                                                2 * row * patch.columns + 2 * column + 1);
            }
        }
        layout.charts.push_back(chart);
        ++layout.duplicateVertices;
    }
    fillSourceChart(layout);
    return layout;
}

// Linear-light RGB floats to the RGBA form the pyramid builder takes; the alpha
// channel is fully opaque because a synthetic scene has no coverage question.
[[nodiscard]] inline LinearImage toLinearImage(const std::vector<float>& rgb,
                                               std::uint32_t width, std::uint32_t height)
{
    LinearImage image;
    image.width = width;
    image.height = height;
    image.rgba.assign(image.pixelCount() * 4, 1.0f);
    for (std::size_t pixel = 0; pixel < image.pixelCount(); ++pixel) {
        float* rgba = image.rgba.data() + pixel * 4;
        rgba[0] = rgb[pixel * 3 + 0];
        rgba[1] = rgb[pixel * 3 + 1];
        rgba[2] = rgb[pixel * 3 + 2];
        rgba[3] = 1.0f;
    }
    return image;
}

// Pyramid down to a single pixel: the bake picks a level by footprint, so a
// coarse level has to exist to be picked.
[[nodiscard]] inline Pyramid makePyramid(const std::vector<float>& rgb, std::uint32_t width,
                                         std::uint32_t height)
{
    return buildPyramid(toLinearImage(rgb, width, height), 1);
}

struct TraceResult {
    std::vector<float> rgb;
    std::vector<SweepPixel> depth;
};

// Brute-force renderer used for surfaces that are not planes: every pixel is
// traced against the mesh triangles and coloured with the analytic texture at
// the hit point, so the image and the depth map describe exactly the geometry
// the bake will map texels onto.
//
// The barycentric test keeps a small negative tolerance: without it a ray that
// lands exactly on an edge shared by two triangles can be refused by both, which
// would punch single-pixel holes into the rendered image and make a colour
// assertion about the bake meaningless.
[[nodiscard]] inline TraceResult traceMesh(const Camera& camera, const Mesh& mesh,
                                           double frequency)
{
    constexpr double kEdgeTolerance = -1e-9;
    TraceResult result;
    const std::size_t pixelCount = static_cast<std::size_t>(camera.width) * camera.height;
    result.rgb.assign(pixelCount * 3, 0.0f);
    result.depth.assign(pixelCount, SweepPixel{});
    const auto centre = camera.worldToCamera.center();
    const auto rotationT = arcmesh::transpose(camera.worldToCamera.rotation);
    for (std::uint32_t y = 0; y < camera.height; ++y) {
        for (std::uint32_t x = 0; x < camera.width; ++x) {
            const Vec3 rayCamera{(static_cast<double>(x) - camera.intrinsics.cx) /
                                     camera.intrinsics.fx,
                                 (static_cast<double>(y) - camera.intrinsics.cy) /
                                     camera.intrinsics.fy,
                                 1.0};
            const Vec3 direction = rotationT * rayCamera;
            double bestT = std::numeric_limits<double>::infinity();
            for (const auto& triangle : mesh.triangles) {
                const Vec3& a = mesh.vertices[triangle[0]].position;
                const Vec3& b = mesh.vertices[triangle[1]].position;
                const Vec3& c = mesh.vertices[triangle[2]].position;
                const Vec3 edge1 = b - a;
                const Vec3 edge2 = c - a;
                const Vec3 pvec = cross(direction, edge2);
                const double determinant = dot(edge1, pvec);
                if (determinant == 0.0) {
                    continue;
                }
                const double inverse = 1.0 / determinant;
                const Vec3 tvec = centre - a;
                const double baryU = dot(tvec, pvec) * inverse;
                if (baryU < kEdgeTolerance || baryU > 1.0 - kEdgeTolerance) {
                    continue;
                }
                const Vec3 qvec = cross(tvec, edge1);
                const double baryV = dot(direction, qvec) * inverse;
                if (baryV < kEdgeTolerance || baryU + baryV > 1.0 - kEdgeTolerance) {
                    continue;
                }
                const double t = dot(edge2, qvec) * inverse;
                if (t > 1e-9 && t < bestT) {
                    bestT = t;
                }
            }
            if (!std::isfinite(bestT)) {
                continue;
            }
            const Vec3 point = centre + direction * bestT;
            const Vec3 colour = wallpaper(point, frequency);
            const std::size_t pixel = static_cast<std::size_t>(y) * camera.width + x;
            result.rgb[pixel * 3 + 0] = static_cast<float>(colour.x);
            result.rgb[pixel * 3 + 1] = static_cast<float>(colour.y);
            result.rgb[pixel * 3 + 2] = static_cast<float>(colour.z);
            result.depth[pixel].valid = true;
            result.depth[pixel].depth = camera.worldToCamera.apply(point).z;
            result.depth[pixel].inverseDepth = 1.0 / result.depth[pixel].depth;
        }
    }
    return result;
}

// A wavy sheet: a grid whose z is a smooth function of x and y, so a random ray
// set meets real depth complexity instead of a single plane.
[[nodiscard]] inline Mesh wavySheet(std::uint32_t columns, std::uint32_t rows, double extent,
                                    double amplitude)
{
    Mesh mesh;
    for (std::uint32_t row = 0; row <= rows; ++row) {
        for (std::uint32_t column = 0; column <= columns; ++column) {
            const double x = extent * (2.0 * static_cast<double>(column) /
                                           static_cast<double>(columns) -
                                       1.0);
            const double y =
                extent * (2.0 * static_cast<double>(row) / static_cast<double>(rows) - 1.0);
            MeshVertex vertex;
            vertex.position = {x, y, amplitude * std::sin(2.0 * x) * std::cos(2.0 * y)};
            vertex.normal = {0.0, 0.0, 1.0};
            vertex.confidence = 1.0f;
            mesh.vertices.push_back(vertex);
        }
    }
    for (std::uint32_t row = 0; row < rows; ++row) {
        for (std::uint32_t column = 0; column < columns; ++column) {
            const std::uint32_t a = row * (columns + 1) + column;
            const std::uint32_t b = a + 1;
            const std::uint32_t c = a + columns + 1;
            const std::uint32_t d = c + 1;
            mesh.triangles.push_back({a, b, d});
            mesh.triangles.push_back({a, d, c});
        }
    }
    return mesh;
}

// Deterministic pseudo-random sequence; the tests need reproducible rays, not
// statistical randomness.
class Lcg {
public:
    explicit Lcg(std::uint64_t seed) : state_(seed) {}

    [[nodiscard]] double next()
    {
        state_ = state_ * 6364136223846793005ULL + 1442695040888963407ULL;
        // Top 53 bits to [0, 1): exactly representable, so the sequence does not
        // depend on rounding of the low bits.
        return static_cast<double>(state_ >> 11) * (1.0 / 9007199254740992.0);
    }

    [[nodiscard]] double range(double low, double high) { return low + (high - low) * next(); }

private:
    std::uint64_t state_ = 0;
};

// Bilinear sample of a pyramid level at pixel-centre coordinates, with the same
// edge clamp the sweep uses. Written out here so the bake's sampling can be
// compared against a second implementation of the stated rule.
[[nodiscard]] inline Vec3 sampleLevelReference(const LinearImage& image, double u, double v)
{
    const double maxX = static_cast<double>(image.width) - 1.0;
    const double maxY = static_cast<double>(image.height) - 1.0;
    const double clampedU = std::clamp(u, 0.0, maxX);
    const double clampedV = std::clamp(v, 0.0, maxY);
    const auto x0 = static_cast<std::uint32_t>(std::floor(clampedU));
    const auto y0 = static_cast<std::uint32_t>(std::floor(clampedV));
    const auto x1 = std::min(x0 + 1, image.width - 1);
    const auto y1 = std::min(y0 + 1, image.height - 1);
    const double fx = clampedU - static_cast<double>(x0);
    const double fy = clampedV - static_cast<double>(y0);
    const float* p00 = image.pixel(x0, y0);
    const float* p01 = image.pixel(x1, y0);
    const float* p10 = image.pixel(x0, y1);
    const float* p11 = image.pixel(x1, y1);
    Vec3 colour;
    for (std::size_t channel = 0; channel < 3; ++channel) {
        const double top = p00[channel] * (1.0 - fx) + p01[channel] * fx;
        const double bottom = p10[channel] * (1.0 - fx) + p11[channel] * fx;
        const double value = top * (1.0 - fy) + bottom * fy;
        if (channel == 0) {
            colour.x = value;
        } else if (channel == 1) {
            colour.y = value;
        } else {
            colour.z = value;
        }
    }
    return colour;
}

// Distance in texels from a texel to a chart rectangle, zero inside it. The
// tests recompute chart ownership with this to check that padding never crosses
// into another chart's rectangle.
[[nodiscard]] inline double chartRectDistance(const AtlasChart& chart, std::int64_t x,
                                              std::int64_t y)
{
    const auto x0 = static_cast<std::int64_t>(chart.rect[0]);
    const auto y0 = static_cast<std::int64_t>(chart.rect[1]);
    const auto x1 = x0 + static_cast<std::int64_t>(chart.rect[2]) - 1;
    const auto y1 = y0 + static_cast<std::int64_t>(chart.rect[3]) - 1;
    const std::int64_t dx = x < x0 ? x0 - x : (x > x1 ? x - x1 : 0);
    const std::int64_t dy = y < y0 ? y0 - y : (y > y1 ? y - y1 : 0);
    return std::sqrt(static_cast<double>(dx * dx + dy * dy));
}

// Two charts of one plane patch split at splitX. Each chart maps its own half of
// the world into its own rectangle with the affine (x, y) map, so the split
// column of mesh vertices is duplicated and lands on the boundary texel of both
// charts: exactly the pair of texels seam levelling has to reconcile.
struct SeamChartSetup {
    double x0 = 0.0;
    double x1 = 0.0;
    double y0 = 0.0;
    double y1 = 0.0;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::uint32_t leftX = 0;
    std::uint32_t rightX = 0;
    std::uint32_t rectY = 0;
    std::uint32_t rectWidth = 0;
    std::uint32_t rectHeight = 0;
};

[[nodiscard]] inline AtlasLayout buildSeamLayout(const Mesh& mesh, double splitX,
                                                 const SeamChartSetup& setup)
{
    AtlasLayout layout;
    layout.width = setup.width;
    layout.height = setup.height;
    // One atlas vertex per (chart, source vertex): a vertex on the split belongs
    // to both charts and must appear once in each, which is what makes the seam.
    std::array<std::vector<std::uint32_t>, 2> atlasOfVertex;
    std::array<std::vector<std::uint8_t>, 2> assigned;
    for (std::uint32_t chart = 0; chart < 2; ++chart) {
        atlasOfVertex[chart].assign(mesh.vertices.size(), 0);
        assigned[chart].assign(mesh.vertices.size(), 0);
    }
    std::array<std::vector<std::uint32_t>, 2> slots;
    std::array<std::vector<std::array<std::uint32_t, 3>>, 2> atlasTriangles;
    std::array<std::uint32_t, 2> rectX{setup.leftX, setup.rightX};
    for (std::size_t triangle = 0; triangle < mesh.triangles.size(); ++triangle) {
        const auto& corner = mesh.triangles[triangle];
        const double centroidX = (mesh.vertices[corner[0]].position.x +
                                  mesh.vertices[corner[1]].position.x +
                                  mesh.vertices[corner[2]].position.x) /
                                 3.0;
        const std::uint32_t chart = centroidX < splitX ? 0 : 1;
        std::array<std::uint32_t, 3> atlasTriangle{};
        for (std::size_t k = 0; k < 3; ++k) {
            const std::uint32_t source = corner[k];
            if (assigned[chart][source] == 0) {
                const Vec3& position = mesh.vertices[source].position;
                const double lowX = chart == 0 ? setup.x0 : splitX;
                const double highX = chart == 0 ? splitX : setup.x1;
                AtlasVertex vertex;
                vertex.sourceVertex = source;
                vertex.uv = {
                    static_cast<float>((static_cast<double>(rectX[chart]) +
                                        (position.x - lowX) / (highX - lowX) *
                                            static_cast<double>(setup.rectWidth)) /
                                       static_cast<double>(setup.width)),
                    static_cast<float>((static_cast<double>(setup.rectY) +
                                        (position.y - setup.y0) / (setup.y1 - setup.y0) *
                                            static_cast<double>(setup.rectHeight)) /
                                       static_cast<double>(setup.height))};
                assigned[chart][source] = 1;
                atlasOfVertex[chart][source] =
                    static_cast<std::uint32_t>(layout.vertices.size());
                layout.vertices.push_back(vertex);
            }
            atlasTriangle[k] = atlasOfVertex[chart][source];
        }
        slots[chart].push_back(static_cast<std::uint32_t>(triangle));
        atlasTriangles[chart].push_back(atlasTriangle);
    }
    // Slots are grouped by chart, so layout.triangles and chartTriangles stay in
    // step with each other and with AtlasChart::firstTriangle.
    for (std::uint32_t chart = 0; chart < 2; ++chart) {
        AtlasChart entry;
        entry.firstTriangle = static_cast<std::uint32_t>(layout.chartTriangles.size());
        entry.triangleCount = static_cast<std::uint32_t>(slots[chart].size());
        entry.rect = {rectX[chart], setup.rectY, setup.rectWidth, setup.rectHeight};
        entry.seedNormal = {0.0, 0.0, 1.0};
        layout.chartTriangles.insert(layout.chartTriangles.end(), slots[chart].begin(),
                                     slots[chart].end());
        layout.triangles.insert(layout.triangles.end(), atlasTriangles[chart].begin(),
                                atlasTriangles[chart].end());
        layout.charts.push_back(entry);
    }
    fillSourceChart(layout);
    return layout;
}

// Fronto-parallel plane whose chart texel centres land on chosen source pixels.
// With integer positions the projected texel centre is an integer pixel, and a
// bilinear sample there is that pixel's value, so the analytic colour of the
// texel's world point is the exact expected texel colour.
struct AlignedPlaneSetup {
    std::uint32_t texels = 64;    // square chart, in texels
    std::uint32_t stepPixels = 1; // source pixels per texel
    double uStart = 129.0;        // source pixel of texel column 0's centre
    double vStart = 129.0;
    double frequency = 80.0;
    Vec3 normal{0.0, 0.0, -1.0}; // faces a camera in front of the plane
    std::vector<Surface> extraSurfaces;
    std::uint32_t width = 256;
    std::uint32_t height = 256;
    double focal = 130.0;
    double cx = 128.0;
    double cy = 128.0;
    double cameraX = 0.0;
    double cameraY = 0.0;
    double cameraZ = 0.0;
};

inline constexpr double kAlignedPlaneZ = 2.0;

struct AlignedPlane {
    Camera camera;
    Mesh mesh;
    AtlasLayout layout;
    std::vector<float> image;
    std::vector<SweepPixel> depth;
    Pyramid pyramid;
    double worldPerPixel = 0.0;
    double worldStep = 0.0; // world units per chart texel
    double worldX0 = 0.0;   // world x of the plane's left edge
    double worldY0 = 0.0;
    std::uint32_t texels = 0;
};

[[nodiscard]] inline AlignedPlane makeAlignedPlane(const AlignedPlaneSetup& setup)
{
    AlignedPlane scene;
    scene.texels = setup.texels;
    scene.camera = testCamera(0, setup.cameraX, setup.cameraZ, setup.width, setup.height,
                              setup.focal, setup.cx, setup.cy);
    scene.camera.worldToCamera.translation.y = -setup.cameraY;
    scene.worldPerPixel = (kAlignedPlaneZ - setup.cameraZ) / setup.focal;
    scene.worldStep = static_cast<double>(setup.stepPixels) * scene.worldPerPixel;
    scene.worldX0 = setup.cameraX +
                    (setup.uStart - 0.5 * static_cast<double>(setup.stepPixels) - setup.cx) *
                        scene.worldPerPixel;
    scene.worldY0 = setup.cameraY +
                    (setup.vStart - 0.5 * static_cast<double>(setup.stepPixels) - setup.cy) *
                        scene.worldPerPixel;
    const double x1 = scene.worldX0 + static_cast<double>(setup.texels) * scene.worldStep;
    const double y1 = scene.worldY0 + static_cast<double>(setup.texels) * scene.worldStep;

    std::vector<Surface> surfaces;
    Surface plane;
    plane.normal = {0.0, 0.0, 1.0};
    plane.d = kAlignedPlaneZ;
    plane.coverXMin = scene.worldX0 - 1e-9;
    plane.coverXMax = x1 + 1e-9;
    surfaces.push_back(plane);
    for (const auto& extra : setup.extraSurfaces) {
        surfaces.push_back(extra);
    }

    const std::uint32_t cells = std::max<std::uint32_t>(1, setup.texels / 8);
    auto patch = appendPlaneGrid(scene.mesh, cells, cells, scene.worldX0, x1, scene.worldY0,
                                 y1, kAlignedPlaneZ, setup.normal);
    setPatchArea(patch, 0, 0, setup.texels, setup.texels, 0.0, 0.0,
                 static_cast<double>(setup.texels), static_cast<double>(setup.texels));
    scene.layout = buildPatchLayout({patch}, setup.texels, setup.texels, 0);

    scene.image = renderSurfaces(scene.camera, surfaces, setup.frequency);
    scene.depth = analyticDepthMap(scene.camera, surfaces);
    scene.pyramid = makePyramid(scene.image, setup.width, setup.height);
    return scene;
}

// World point of a chart texel's centre.
[[nodiscard]] inline Vec3 alignedTexelPoint(const AlignedPlane& scene, std::uint32_t x,
                                            std::uint32_t y)
{
    return {scene.worldX0 + (static_cast<double>(x) + 0.5) * scene.worldStep,
            scene.worldY0 + (static_cast<double>(y) + 0.5) * scene.worldStep,
            kAlignedPlaneZ};
}

// Analytic flat slab at z = planeZ covering the given world x range: a plane
// when the mesh has the same surface, an occluder when it does not.
[[nodiscard]] inline Surface analyticSlab(double planeZ, double xMin, double xMax)
{
    Surface slab;
    slab.normal = {0.0, 0.0, 1.0};
    slab.d = planeZ;
    slab.coverXMin = xMin - 1e-9;
    slab.coverXMax = xMax + 1e-9;
    return slab;
}

// Barycentric map of an atlas texel centre back to the surface, exactly as the
// bake defines it: the weights that place the texel centre inside the layout's
// UV triangle are applied to the triangle's world corners. Covered is false when
// no chart triangle contains the texel centre.
[[nodiscard]] inline Vec3 texelWorldPoint(const Mesh& mesh, const AtlasLayout& layout,
                                          std::uint32_t x, std::uint32_t y, bool& covered)
{
    covered = false;
    const double u = (static_cast<double>(x) + 0.5) / static_cast<double>(layout.width);
    const double v = (static_cast<double>(y) + 0.5) / static_cast<double>(layout.height);
    for (const auto& triangle : layout.triangles) {
        const auto& corner0 = layout.vertices[triangle[0]];
        const auto& corner1 = layout.vertices[triangle[1]];
        const auto& corner2 = layout.vertices[triangle[2]];
        const double ax = corner0.uv.u;
        const double ay = corner0.uv.v;
        const double bx = corner1.uv.u;
        const double by = corner1.uv.v;
        const double cx = corner2.uv.u;
        const double cy = corner2.uv.v;
        const double determinant = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay);
        if (determinant == 0.0) {
            continue;
        }
        const double inverse = 1.0 / determinant;
        const double baryB = ((cy - ay) * (u - ax) - (cx - ax) * (v - ay)) * inverse;
        const double baryC = ((bx - ax) * (v - ay) - (by - ay) * (u - ax)) * inverse;
        const double baryA = 1.0 - baryB - baryC;
        if (!(baryA >= 0.0) || !(baryB >= 0.0) || !(baryC >= 0.0)) {
            continue;
        }
        covered = true;
        const Vec3& position0 = mesh.vertices[corner0.sourceVertex].position;
        const Vec3& position1 = mesh.vertices[corner1.sourceVertex].position;
        const Vec3& position2 = mesh.vertices[corner2.sourceVertex].position;
        return position0 * baryA + position1 * baryB + position2 * baryC;
    }
    return Vec3{};
}

// World x that projects to a given source pixel column at a given camera-z depth:
// the inverse of the projection, used to place an occluder on exact pixel
// columns.
[[nodiscard]] inline double pixelToWorldAtDepth(const Camera& camera, double pixel,
                                                double cameraDepth)
{
    return camera.worldToCamera.center().x +
           (pixel - camera.intrinsics.cx) * cameraDepth / camera.intrinsics.fx;
}
// ---------------------------------------------------------------------------
// Real layouts
//
// Everything above builds its atlas by hand so that the bake can be checked
// against arithmetic. The scenes below go through the real charting and packing,
// which is the only way to see what a many-chart atlas does to seam levelling and
// to the texels a mesh vertex samples.
// ---------------------------------------------------------------------------

// Sphere of radius one extracted from the analytic field, the way the analytic
// texture command builds its shapes.
[[nodiscard]] inline Mesh analyticSphere(std::uint32_t resolution)
{
    constexpr double kHalfSize = 1.0;
    constexpr std::uint32_t kPaddingVoxels = 2;
    const double voxelSize = 2.0 * kHalfSize /
                             (static_cast<double>(resolution) -
                              2.0 * static_cast<double>(kPaddingVoxels));
    SampleOptions sample;
    sample.voxelSize = voxelSize;
    sample.blockSize = 8;
    sample.truncationVoxels = 2.0;
    const FieldWindow window = centeredWindow({0.0, 0.0, 0.0}, resolution, voxelSize);
    const FusionResult field = sampleField(sphereField({0.0, 0.0, 0.0}, kHalfSize), window,
                                           sample);
    return extractSurface(field);
}

// One camera's view of a mesh plus its camera-z depth map, traced through a BVH so
// that a few thousand triangles stay cheap. The albedo is `wallpaper`, a sum of
// sines of the world position: smooth, so a 1-ulp difference in a coordinate
// cannot change a colour, and a real function of the surface rather than of a
// chart.
[[nodiscard]] inline TraceResult traceMeshBvh(const Camera& camera, const TriangleBvh& bvh,
                                              double frequency)
{
    TraceResult result;
    const std::size_t pixelCount =
        static_cast<std::size_t>(camera.width) * static_cast<std::size_t>(camera.height);
    result.rgb.assign(pixelCount * 3, 0.0f);
    result.depth.assign(pixelCount, SweepPixel{});
    const Vec3 centre = camera.worldToCamera.center();
    const Mat3 rotationT = arcmesh::transpose(camera.worldToCamera.rotation);
    for (std::uint32_t y = 0; y < camera.height; ++y) {
        for (std::uint32_t x = 0; x < camera.width; ++x) {
            const Vec3 rayCamera{(static_cast<double>(x) - camera.intrinsics.cx) /
                                     camera.intrinsics.fx,
                                 (static_cast<double>(y) - camera.intrinsics.cy) /
                                     camera.intrinsics.fy,
                                 1.0};
            const Vec3 direction = rotationT * rayCamera;
            const RayHit hit =
                bvh.firstHit(centre, direction, 0.0, std::numeric_limits<double>::infinity());
            if (!hit.hit) {
                continue;
            }
            const Vec3 point = centre + direction * hit.t;
            const Vec3 colour = wallpaper(point, frequency);
            const std::size_t pixel = static_cast<std::size_t>(y) * camera.width + x;
            result.rgb[pixel * 3 + 0] = static_cast<float>(colour.x);
            result.rgb[pixel * 3 + 1] = static_cast<float>(colour.y);
            result.rgb[pixel * 3 + 2] = static_cast<float>(colour.z);
            result.depth[pixel].valid = true;
            result.depth[pixel].depth = camera.worldToCamera.apply(point).z;
            result.depth[pixel].inverseDepth = 1.0 / result.depth[pixel].depth;
        }
    }
    return result;
}

// A mesh, the atlas the real charting builds for it, and a calibrated rig around
// it. `views` is what bakeTexture takes, and it stays valid as long as the scene
// does, because the pyramids and depth maps are owned here.
struct AtlasScene {
    Mesh mesh;
    AtlasLayout layout;
    std::array<std::uint8_t, 2> axes{0, 1};
    std::vector<Camera> cameras;
    std::vector<Pyramid> pyramids;
    std::vector<std::vector<SweepPixel>> depths;
    std::vector<BakeSourceView> views;
};

// Charts `mesh` into an atlas of `atlasSize` texels per side, then renders
// `viewCount` synthetic cameras of `viewSize` pixels around it: eight views
// placed the way the analytic texture command places them see the whole closed
// surface, which is what makes "every chart is observed" a checkable statement.
[[nodiscard]] inline AtlasScene makeAtlasScene(const Mesh& mesh, std::uint32_t atlasSize,
                                               std::uint32_t viewCount, std::uint32_t viewSize,
                                               double frequency)
{
    AtlasScene scene;
    scene.mesh = mesh;
    AtlasOptions atlas;
    atlas.targetAtlasSize = atlasSize;
    atlas.maxAtlasSize = atlasSize;
    scene.layout = buildAtlas(scene.mesh, atlas);
    scene.axes = syntheticAxes(scene.mesh);
    SyntheticRigOptions rig;
    rig.viewCount = viewCount;
    rig.width = viewSize;
    rig.height = viewSize;
    rig.distanceFactor = 3.0;
    rig.coverageFraction = 0.7;
    scene.cameras = syntheticCameras(scene.mesh, rig);
    TriangleBvh bvh;
    bvh.build(scene.mesh);
    scene.pyramids.reserve(scene.cameras.size());
    scene.depths.reserve(scene.cameras.size());
    for (const auto& camera : scene.cameras) {
        TraceResult trace = traceMeshBvh(camera, bvh, frequency);
        scene.pyramids.push_back(makePyramid(trace.rgb, camera.width, camera.height));
        scene.depths.push_back(std::move(trace.depth));
    }
    scene.views.reserve(scene.cameras.size());
    for (std::size_t index = 0; index < scene.cameras.size(); ++index) {
        BakeSourceView view;
        view.camera = scene.cameras[index];
        view.pyramid = &scene.pyramids[index];
        view.depthMap = scene.depths[index].data();
        view.exposureScale = 1.0;
        scene.views.push_back(view);
    }
    return scene;
}

// The texel a consumer samples for a UV: scale, truncate, clamp to the atlas. This
// is what glb.cpp and the rasteriser do, and it is not the same texel as a
// clamped-into-the-rectangle lookup, which is why the bake has to colour this one.
[[nodiscard]] inline std::size_t consumerTexel(const Texture& texture, const Uv& uv)
{
    const auto x = static_cast<std::uint32_t>(
        std::min(uv.u * static_cast<float>(texture.width),
                 static_cast<float>(texture.width) - 1.0f));
    const auto y = static_cast<std::uint32_t>(
        std::min(uv.v * static_cast<float>(texture.height),
                 static_cast<float>(texture.height) - 1.0f));
    return texture.index(x, y);
}

// Atlases built for a mesh that appears in more than one chart: `copies` counts,
// per source vertex, how many vertices carry it.
[[nodiscard]] inline std::vector<std::uint32_t> vertexCopyCounts(const AtlasLayout& layout,
                                                                 const Mesh& mesh)
{
    std::vector<std::uint32_t> counts(mesh.vertices.size(), 0);
    for (const auto& vertex : layout.vertices) {
        if (vertex.sourceVertex < counts.size()) {
            ++counts[vertex.sourceVertex];
        }
    }
    return counts;
}

} // namespace arcmesh::testkit
