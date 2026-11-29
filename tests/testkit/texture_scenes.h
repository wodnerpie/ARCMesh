#pragma once

// T022 testkit: meshes, atlas layouts, textures, pyramids and depth maps
// fabricated from the plain structs. The rasteriser and the metrics are proved
// against these instead of against buildAtlas/bakeTexture, which belong to other
// workstreams, so a raster or metric failure is never hidden by a bake failure.

#include "geometry/atlas.h"
#include "geometry/bake.h"
#include "geometry/camera.h"
#include "geometry/marching_cubes.h"
#include "geometry/math.h"
#include "geometry/raster.h"
#include "geometry/sweep.h"
#include "geometry/texture.h"
#include "image/pyramid.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace arcmesh::testkit {

// Quad as two triangles, wound so that `normal` is the outward face.
inline Mesh quadMesh(const Vec3& a, const Vec3& b, const Vec3& c, const Vec3& d,
                     const Vec3& normal)
{
    Mesh mesh;
    Vec3 corners[4] = {a, b, c, d};
    const Vec3 face = cross(corners[1] - corners[0], corners[2] - corners[0]);
    if (dot(face, normal) < 0.0) {
        std::swap(corners[1], corners[3]);
    }
    const Vec3 unit = normal / norm(normal);
    for (const Vec3& corner : corners) {
        mesh.vertices.push_back({corner, unit, 1.0f});
    }
    mesh.triangles.push_back({0, 1, 2});
    mesh.triangles.push_back({0, 2, 3});
    return mesh;
}

// Deterministic grid of quads in the z = planeZ plane, `cells` per axis, spanning
// [-halfExtent, halfExtent] in x and y, facing -z (towards a camera at the origin).
inline Mesh planeGrid(double halfExtent, double planeZ, std::uint32_t cells)
{
    Mesh mesh;
    const std::uint32_t side = cells + 1;
    for (std::uint32_t row = 0; row < side; ++row) {
        for (std::uint32_t column = 0; column < side; ++column) {
            const double x = -halfExtent + 2.0 * halfExtent * column / cells;
            const double y = -halfExtent + 2.0 * halfExtent * row / cells;
            mesh.vertices.push_back({{x, y, planeZ}, {0.0, 0.0, -1.0}, 1.0f});
        }
    }
    const auto index = [side](std::uint32_t column, std::uint32_t row) {
        return row * side + column;
    };
    for (std::uint32_t row = 0; row < cells; ++row) {
        for (std::uint32_t column = 0; column < cells; ++column) {
            const std::uint32_t a = index(column, row);
            const std::uint32_t b = index(column + 1, row);
            const std::uint32_t c = index(column + 1, row + 1);
            const std::uint32_t d = index(column, row + 1);
            mesh.triangles.push_back({a, d, c});
            mesh.triangles.push_back({a, c, b});
        }
    }
    return mesh;
}

// Appends `addition` to `mesh`, shifting its indices.
inline void appendMesh(Mesh& mesh, const Mesh& addition)
{
    const auto offset = static_cast<std::uint32_t>(mesh.vertices.size());
    mesh.vertices.insert(mesh.vertices.end(), addition.vertices.begin(), addition.vertices.end());
    for (const auto& triangle : addition.triangles) {
        mesh.triangles.push_back({triangle[0] + offset, triangle[1] + offset,
                                  triangle[2] + offset});
    }
}

struct Bounds {
    double minX = 0.0;
    double maxX = 0.0;
    double minY = 0.0;
    double maxY = 0.0;
};

inline Bounds boundsOf(const Mesh& mesh)
{
    Bounds bounds{std::numeric_limits<double>::infinity(),
                  -std::numeric_limits<double>::infinity(),
                  std::numeric_limits<double>::infinity(),
                  -std::numeric_limits<double>::infinity()};
    for (const auto& vertex : mesh.vertices) {
        bounds.minX = std::min(bounds.minX, vertex.position.x);
        bounds.maxX = std::max(bounds.maxX, vertex.position.x);
        bounds.minY = std::min(bounds.minY, vertex.position.y);
        bounds.maxY = std::max(bounds.maxY, vertex.position.y);
    }
    return bounds;
}

// One chart filling the atlas. The atlas UV is a linear function of world x and y
// over the mesh bounds, so a texel centre maps back to an exact world point and the
// UV-to-world map is uniform in both directions (distortion zero).
inline AtlasLayout planarAtlas(const Mesh& mesh, std::uint32_t size)
{
    const Bounds bounds = boundsOf(mesh);
    const double spanX = bounds.maxX - bounds.minX;
    const double spanY = bounds.maxY - bounds.minY;
    AtlasLayout layout;
    layout.width = size;
    layout.height = size;
    layout.gutter = 0;
    layout.texelsPerUnit = size / spanX;
    layout.coverage = 1.0;
    layout.vertices.reserve(mesh.triangles.size() * 3);
    for (const auto& triangle : mesh.triangles) {
        std::array<std::uint32_t, 3> atlasTriangle{};
        for (std::size_t corner = 0; corner < 3; ++corner) {
            const Vec3& position = mesh.vertices[triangle[corner]].position;
            AtlasVertex vertex;
            vertex.sourceVertex = triangle[corner];
            vertex.uv = {static_cast<float>((position.x - bounds.minX) / spanX),
                         static_cast<float>((position.y - bounds.minY) / spanY)};
            atlasTriangle[corner] = static_cast<std::uint32_t>(layout.vertices.size());
            layout.vertices.push_back(vertex);
        }
        layout.triangles.push_back(atlasTriangle);
        layout.chartTriangles.push_back(static_cast<std::uint32_t>(layout.triangles.size() - 1));
        layout.sourceChart.push_back(0);
    }
    AtlasChart chart;
    chart.firstTriangle = 0;
    chart.triangleCount = static_cast<std::uint32_t>(layout.triangles.size());
    chart.rect = {0, 0, size, size};
    chart.seedNormal = {0.0, 0.0, -1.0};
    chart.worldArea = spanX * spanY;
    chart.texelArea = static_cast<double>(size) * size;
    chart.distortion = 0.0;
    layout.charts.push_back(chart);
    return layout;
}

// Two charts splitting the plane at x = splitX, one to the left and one to the
// right of it, each packed into its own rectangle with a texel inset. Source
// vertices on the split appear in both charts, which is exactly the duplication the
// seam metric counts.
inline AtlasLayout splitAtlas(const Mesh& mesh, std::uint32_t size, double splitX,
                              std::uint32_t gutter = 4)
{
    const Bounds bounds = boundsOf(mesh);
    const double spanY = bounds.maxY - bounds.minY;
    const std::uint32_t half = size / 2;
    const std::uint32_t inset = 2;
    AtlasLayout layout;
    layout.width = size;
    layout.height = size;
    layout.gutter = gutter;
    const std::array<std::array<std::uint32_t, 4>, 2> rects = {
        std::array<std::uint32_t, 4>{0, 0, half - gutter / 2, size},
        std::array<std::uint32_t, 4>{half + gutter / 2, 0, size - half - gutter / 2, size}};
    for (std::size_t chart = 0; chart < 2; ++chart) {
        const bool left = chart == 0;
        const double minX = left ? bounds.minX : splitX;
        const double maxX = left ? splitX : bounds.maxX;
        const double spanX = maxX - minX;
        const auto& rect = rects[chart];
        const std::uint32_t firstSlot = static_cast<std::uint32_t>(layout.triangles.size());
        double area = 0.0;
        for (std::size_t t = 0; t < mesh.triangles.size(); ++t) {
            const auto& triangle = mesh.triangles[t];
            const Vec3& a = mesh.vertices[triangle[0]].position;
            const Vec3& b = mesh.vertices[triangle[1]].position;
            const Vec3& c = mesh.vertices[triangle[2]].position;
            const double centroid = (a.x + b.x + c.x) / 3.0;
            if (left != (centroid < splitX)) {
                continue;
            }
            area += 0.5 * norm(cross(b - a, c - a));
            std::array<std::uint32_t, 3> atlasTriangle{};
            const Vec3* corners[3] = {&a, &b, &c};
            for (std::size_t corner = 0; corner < 3; ++corner) {
                AtlasVertex vertex;
                vertex.sourceVertex = triangle[corner];
                const double u = (corners[corner]->x - minX) / spanX;
                const double v = (corners[corner]->y - bounds.minY) / spanY;
                vertex.uv = {static_cast<float>((rect[0] + inset +
                                                 u * static_cast<double>(rect[2] - 2 * inset)) /
                                                size),
                             static_cast<float>((rect[1] + inset +
                                                 v * static_cast<double>(rect[3] - 2 * inset)) /
                                                size)};
                atlasTriangle[corner] = static_cast<std::uint32_t>(layout.vertices.size());
                layout.vertices.push_back(vertex);
            }
            layout.triangles.push_back(atlasTriangle);
            layout.chartTriangles.push_back(static_cast<std::uint32_t>(t));
            layout.sourceChart.push_back(static_cast<std::uint32_t>(chart));
        }
        AtlasChart entry;
        entry.firstTriangle = firstSlot;
        entry.triangleCount = static_cast<std::uint32_t>(layout.triangles.size()) - firstSlot;
        entry.rect = rect;
        entry.seedNormal = {0.0, 0.0, -1.0};
        entry.worldArea = area;
        entry.texelArea = static_cast<double>(rect[2]) * rect[3];
        entry.distortion = 0.0;
        layout.charts.push_back(entry);
    }
    layout.texelsPerUnit = static_cast<double>(half) / (splitX - bounds.minX);
    double covered = 0.0;
    for (const auto& entry : layout.charts) {
        covered += entry.texelArea;
    }
    layout.coverage = covered / (static_cast<double>(size) * size);
    for (std::uint32_t source = 0; source < mesh.vertices.size(); ++source) {
        std::size_t copies = 0;
        for (const auto& vertex : layout.vertices) {
            copies += vertex.sourceVertex == source ? 1 : 0;
        }
        layout.duplicateVertices += copies > 1 ? copies - 1 : 0;
    }
    return layout;
}

// Constant linear-light texture with every texel observed.
inline Texture constantTexture(std::uint32_t size, float r, float g, float b)
{
    Texture texture;
    texture.resize(size, size);
    std::fill(texture.valid.begin(), texture.valid.end(), 1);
    std::fill(texture.sourceView.begin(), texture.sourceView.end(), 0);
    std::fill(texture.sampleCount.begin(), texture.sampleCount.end(), 1);
    for (std::size_t texel = 0; texel < texture.texelCount(); ++texel) {
        texture.rgb[texel * 3 + 0] = r;
        texture.rgb[texel * 3 + 1] = g;
        texture.rgb[texel * 3 + 2] = b;
    }
    return texture;
}

// Paints the rectangle of one chart and leaves every other texel unobserved, which is
// the shape of a real bake: colour inside the charts, nothing outside them.
inline void paintChart(const AtlasLayout& layout, Texture& texture, std::size_t chart, float r,
                       float g, float b)
{
    if (chart >= layout.charts.size()) {
        return;
    }
    const auto& rect = layout.charts[chart].rect;
    const std::uint32_t right = std::min(layout.width, rect[0] + rect[2]);
    const std::uint32_t bottom = std::min(layout.height, rect[1] + rect[3]);
    for (std::uint32_t y = std::min(layout.height, rect[1]); y < bottom; ++y) {
        for (std::uint32_t x = std::min(layout.width, rect[0]); x < right; ++x) {
            const std::size_t index = static_cast<std::size_t>(y) * layout.width + x;
            texture.rgb[index * 3 + 0] = r;
            texture.rgb[index * 3 + 1] = g;
            texture.rgb[index * 3 + 2] = b;
            texture.valid[index] = 1;
            texture.sourceView[index] = 0;
            texture.sampleCount[index] = 1;
        }
    }
}

inline Texture emptyAtlasTexture(const AtlasLayout& layout)
{
    Texture texture;
    texture.resize(layout.width, layout.height);
    return texture;
}

// Four quadrants of a 2x2 block layout, each painted one colour; the test can then
// point at a texel whose four bilinear taps all belong to the same quadrant.
inline Texture quadrantTexture(std::uint32_t size, const float colours[4][3])
{
    Texture texture;
    texture.resize(size, size);
    std::fill(texture.valid.begin(), texture.valid.end(), 1);
    std::fill(texture.sourceView.begin(), texture.sourceView.end(), 0);
    std::fill(texture.sampleCount.begin(), texture.sampleCount.end(), 1);
    for (std::uint32_t y = 0; y < size; ++y) {
        for (std::uint32_t x = 0; x < size; ++x) {
            const std::uint32_t quadrant = (x >= size / 2 ? 1u : 0u) + (y >= size / 2 ? 2u : 0u);
            float* pixel = texture.pixel(x, y);
            pixel[0] = colours[quadrant][0];
            pixel[1] = colours[quadrant][1];
            pixel[2] = colours[quadrant][2];
        }
    }
    return texture;
}

// Pyramid over a constant linear-light image, level zero at the requested size.
inline Pyramid constantPyramid(std::uint32_t width, std::uint32_t height, float r, float g,
                               float b)
{
    LinearImage base;
    base.width = width;
    base.height = height;
    base.rgba.resize(base.pixelCount() * 4);
    for (std::size_t pixel = 0; pixel < base.pixelCount(); ++pixel) {
        base.rgba[pixel * 4 + 0] = r;
        base.rgba[pixel * 4 + 1] = g;
        base.rgba[pixel * 4 + 2] = b;
        base.rgba[pixel * 4 + 3] = 1.0f;
    }
    return buildPyramid(std::move(base), 8);
}

// SweepPixel depth map from a rasterised view: camera-z depth, invalid where no
// triangle covered the pixel.
inline std::vector<SweepPixel> sweepDepthFrom(const RenderedView& rendered)
{
    std::vector<SweepPixel> pixels(rendered.depth.size());
    for (std::size_t index = 0; index < pixels.size(); ++index) {
        pixels[index].valid = rendered.coverage[index] != 0;
        pixels[index].depth = rendered.depth[index];
        pixels[index].inverseDepth =
            rendered.depth[index] > 0.0 ? 1.0 / rendered.depth[index] : 0.0;
    }
    return pixels;
}

inline LinearImage constantImage(std::uint32_t width, std::uint32_t height, float r, float g,
                                 float b, float alpha = 1.0f)
{
    LinearImage image;
    image.width = width;
    image.height = height;
    image.rgba.resize(image.pixelCount() * 4);
    for (std::size_t pixel = 0; pixel < image.pixelCount(); ++pixel) {
        image.rgba[pixel * 4 + 0] = r;
        image.rgba[pixel * 4 + 1] = g;
        image.rgba[pixel * 4 + 2] = b;
        image.rgba[pixel * 4 + 3] = alpha;
    }
    return image;
}

// A synthetic source view prepared the way `arcmesh texture` prepares its analytic rig:
// the albedo image becomes pyramid level zero and the occlusion depth map is rendered
// from the same camera, so a bake test reads the same structures the command builds.
struct PreparedView {
    Camera camera;
    Pyramid pyramid;
    std::vector<SweepPixel> depthMap;
};

inline std::vector<PreparedView> prepareSyntheticViews(
    const Mesh& mesh, const std::vector<Camera>& cameras, std::array<std::uint8_t, 2> axes,
    const SyntheticRigOptions& rig)
{
    std::vector<PreparedView> views;
    views.reserve(cameras.size());
    for (const Camera& camera : cameras) {
        LinearImage base = syntheticViewImage(mesh, camera, axes, rig);
        for (std::size_t pixel = 0; pixel < base.pixelCount(); ++pixel) {
            base.rgba[pixel * 4 + 3] = 1.0f;
        }
        PreparedView view;
        view.camera = camera;
        view.pyramid = buildPyramid(std::move(base), 32);
        view.depthMap = sweepDepthFrom(renderUntextured(mesh, camera));
        views.push_back(std::move(view));
    }
    return views;
}

inline std::vector<BakeSourceView> bakeSourceViews(const std::vector<PreparedView>& views)
{
    std::vector<BakeSourceView> sources;
    sources.reserve(views.size());
    for (const PreparedView& view : views) {
        BakeSourceView source;
        source.camera = view.camera;
        source.pyramid = &view.pyramid;
        source.depthMap = view.depthMap.empty() ? nullptr : view.depthMap.data();
        sources.push_back(source);
    }
    return sources;
}

} // namespace arcmesh::testkit
