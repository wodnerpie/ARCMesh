#include "app/json_escape.h"
#include "geometry/analytic_field.h"
#include "geometry/atlas.h"
#include "geometry/camera.h"
#include "geometry/metrics.h"
#include "geometry/raster.h"
#include "geometry/texture.h"
#include "image/color.h"
#include "testkit/json_check.h"
#include "testkit/texture_scenes.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using arcmesh::AtlasLayout;
using arcmesh::Camera;
using arcmesh::CameraModel;
using arcmesh::LinearImage;
using arcmesh::Mesh;
using arcmesh::RasterOptions;
using arcmesh::RenderedView;
using arcmesh::Texture;
using arcmesh::Uv;
using arcmesh::Vec2;
using arcmesh::Vec3;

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
                                 ", expected " + std::to_string(expected) + ")");
    }
}

void requireColour(const RenderedView& view, std::uint32_t x, std::uint32_t y,
                   const float* expected, double tolerance, std::string_view message)
{
    const std::size_t index = static_cast<std::size_t>(y) * view.width + x;
    for (int channel = 0; channel < 3; ++channel) {
        const double actual = view.rgb[index * 3 + channel];
        if (!(std::fabs(actual - expected[channel]) <= tolerance)) {
            throw std::runtime_error(std::string(message) + " at (" + std::to_string(x) + ", " +
                                     std::to_string(y) + "): channel " +
                                     std::to_string(channel) + " actual " +
                                     std::to_string(actual) + ", expected " +
                                     std::to_string(expected[channel]));
        }
    }
}

std::size_t coverageCount(const RenderedView& view)
{
    std::size_t covered = 0;
    for (const auto flag : view.coverage) {
        covered += flag != 0 ? 1 : 0;
    }
    return covered;
}

// Camera whose pixel coordinate equals the camera-space x and y at unit depth, so a
// scene can be placed in pixel units on the z = 1 plane.
Camera unitScaleCamera(std::uint32_t width, std::uint32_t height)
{
    Camera camera;
    camera.width = width;
    camera.height = height;
    camera.intrinsics.model = CameraModel::pinhole;
    camera.intrinsics.fx = 1.0;
    camera.intrinsics.fy = 1.0;
    camera.intrinsics.cx = 0.0;
    camera.intrinsics.cy = 0.0;
    return camera;
}

Camera squareCamera(std::uint32_t width, std::uint32_t height, double focal)
{
    Camera camera = unitScaleCamera(width, height);
    camera.intrinsics.fx = focal;
    camera.intrinsics.fy = focal;
    camera.intrinsics.cx = static_cast<double>(width) / 2.0;
    camera.intrinsics.cy = static_cast<double>(height) / 2.0;
    return camera;
}

// The 64x64 acceptance rig: a tilted plane z = 4 + x / 2 carrying a UV ramp that is
// linear in world x and y, so the perspective-correct answer is analytic.
constexpr double kPi = 3.14159265358979323846;

Mesh tiltedRampMesh()
{
    return arcmesh::testkit::quadMesh({-2.0, -1.0, 3.0}, {2.0, -1.0, 5.0}, {2.0, 1.0, 5.0},
                                      {-2.0, 1.0, 3.0}, arcmesh::normalized({0.5, 0.0, -1.0}));
}

// Atlas whose texel (i, j) holds ((i + 0.5) / n, (j + 0.5) / n, 0), so bilinear
// sampling reproduces the ramp exactly and the rendered colour is the UV itself.
Texture rampTexture(std::uint32_t size)
{
    Texture texture;
    texture.resize(size, size);
    std::fill(texture.valid.begin(), texture.valid.end(), 1);
    std::fill(texture.sourceView.begin(), texture.sourceView.end(), 0);
    std::fill(texture.sampleCount.begin(), texture.sampleCount.end(), 1);
    for (std::uint32_t y = 0; y < size; ++y) {
        for (std::uint32_t x = 0; x < size; ++x) {
            float* pixel = texture.pixel(x, y);
            pixel[0] = static_cast<float>((x + 0.5) / size);
            pixel[1] = static_cast<float>((y + 0.5) / size);
            pixel[2] = 0.0f;
        }
    }
    return texture;
}

// Where the pixel centre's ray meets z = 4 + x / 2, in atlas UV. The camera projects
// pixel coordinates as (focal * x / z + centre), so the ray direction at a pixel
// centre is ((u - cx) / focal, (v - cy) / focal, 1).
Vec2 rampUvAtPixel(double pixelX, double pixelY, const Camera& camera)
{
    const double dx = (pixelX - camera.intrinsics.cx) / camera.intrinsics.fx;
    const double dy = (pixelY - camera.intrinsics.cy) / camera.intrinsics.fy;
    const double scale = 4.0 / (1.0 - 0.5 * dx);
    const double worldX = scale * dx;
    const double worldY = scale * dy;
    return {(worldX + 2.0) / 4.0, (worldY + 1.0) / 2.0};
}

// Independent radial undistortion: solves n * (1 + k1 |n|^2) = d by Newton
// iteration (Jacobian (1 + k1 r^2) I + 2 k1 n n^T). The residual of the returned
// point is reported so a test can require the solve itself to be exact.
Vec2 undistortRadial(double distortedX, double distortedY, double k1, double& residual)
{
    double nx = distortedX;
    double ny = distortedY;
    for (int iteration = 0; iteration < 80; ++iteration) {
        const double radius2 = nx * nx + ny * ny;
        const double radial = 1.0 + k1 * radius2;
        const double residualX = nx * radial - distortedX;
        const double residualY = ny * radial - distortedY;
        const double j00 = radial + 2.0 * k1 * nx * nx;
        const double j01 = 2.0 * k1 * nx * ny;
        const double j11 = radial + 2.0 * k1 * ny * ny;
        const double determinant = j00 * j11 - j01 * j01;
        require(std::fabs(determinant) > 1e-15, "Independent undistortion must not be singular.");
        const double stepX = (residualX * j11 - residualY * j01) / determinant;
        const double stepY = (residualY * j00 - residualX * j01) / determinant;
        nx -= stepX;
        ny -= stepY;
        if (std::fabs(stepX) + std::fabs(stepY) < 1e-15) {
            break;
        }
    }
    const double radius2 = nx * nx + ny * ny;
    const double radial = 1.0 + k1 * radius2;
    residual = std::fabs(nx * radial - distortedX) + std::fabs(ny * radial - distortedY);
    return {nx, ny};
}

// Screen-space affine (no perspective divide) UV at a pixel centre, the value a
// naive rasteriser would produce; used only to show the test discriminates.
Vec2 affineUvAtPixel(const Mesh& mesh, const AtlasLayout& layout, const Camera& camera,
                     double pixelX, double pixelY)
{
    for (std::size_t slot = 0; slot < layout.triangles.size(); ++slot) {
        const auto& triangle = layout.triangles[slot];
        double sx[3];
        double sy[3];
        double u[3];
        double v[3];
        for (int corner = 0; corner < 3; ++corner) {
            const auto& vertex = layout.vertices[triangle[corner]];
            const auto projected =
                arcmesh::project(camera, mesh.vertices[vertex.sourceVertex].position);
            sx[corner] = projected.u;
            sy[corner] = projected.v;
            u[corner] = vertex.uv.u;
            v[corner] = vertex.uv.v;
        }
        const double area = (sx[1] - sx[0]) * (sy[2] - sy[0]) - (sy[1] - sy[0]) * (sx[2] - sx[0]);
        if (area == 0.0) {
            continue;
        }
        const double l0 = ((sy[1] - sy[2]) * (pixelX - sx[2]) + (sx[2] - sx[1]) * (pixelY - sy[2])) /
                          area;
        const double l1 = ((sy[2] - sy[0]) * (pixelX - sx[2]) + (sx[0] - sx[2]) * (pixelY - sy[2])) /
                          area;
        const double l2 = 1.0 - l0 - l1;
        if (l0 >= 0.0 && l1 >= 0.0 && l2 >= 0.0) {
            return {l0 * u[0] + l1 * u[1] + l2 * u[2], l0 * v[0] + l1 * v[1] + l2 * v[2]};
        }
    }
    return {-1.0, -1.0};
}

void testQuadCoverageAndColour()
{
    const Mesh mesh = arcmesh::testkit::quadMesh({0.0, 0.0, 1.0}, {8.0, 0.0, 1.0}, {8.0, 8.0, 1.0},
                                                 {0.0, 8.0, 1.0}, {0.0, 0.0, -1.0});
    const AtlasLayout layout = arcmesh::testkit::planarAtlas(mesh, 4);
    const Texture texture = arcmesh::testkit::constantTexture(4, 0.25f, 0.5f, 0.75f);
    const Camera camera = unitScaleCamera(8, 8);
    const RenderedView view = arcmesh::renderTextured(mesh, layout, texture, camera);
    require(view.width == 8 && view.height == 8, "Rendered view must match the camera.");
    require(coverageCount(view) == 64, "A quad covering the frame must cover 64 pixels.");
    const float expected[3] = {0.25f, 0.5f, 0.75f};
    for (std::uint32_t y = 0; y < view.height; ++y) {
        for (std::uint32_t x = 0; x < view.width; ++x) {
            requireColour(view, x, y, expected, 1e-6, "Constant atlas must paint every pixel");
            requireNear(view.depth[static_cast<std::size_t>(y) * view.width + x], 1.0, 1e-9,
                        "Camera-z depth of the z = 1 quad must be 1.");
        }
    }
    std::cout << "  quad 8x8 at z=1: covered " << coverageCount(view) << " of 64 pixels, colour ("
              << expected[0] << ", " << expected[1] << ", " << expected[2] << "), depth "
              << view.depth[0] << '\n';
}

void testSharedEdgeCoveredOnce()
{
    const Mesh base = arcmesh::testkit::quadMesh({0.0, 0.0, 1.0}, {8.0, 0.0, 1.0}, {8.0, 8.0, 1.0},
                                                 {0.0, 8.0, 1.0}, {0.0, 0.0, -1.0});
    const AtlasLayout layout = arcmesh::testkit::planarAtlas(base, 4);
    const Texture texture = arcmesh::testkit::constantTexture(4, 0.4f, 0.3f, 0.2f);
    const Camera camera = unitScaleCamera(8, 8);
    const RenderedView forward = arcmesh::renderTextured(base, layout, texture, camera);
    require(coverageCount(forward) == 64,
            "Two triangles sharing the diagonal must cover each of the 64 pixels exactly once.");

    Mesh reversed = base;
    std::swap(reversed.triangles[0], reversed.triangles[1]);
    // A layout belongs to the mesh it was built from, so the reversed mesh gets its
    // own: the UVs are derived from world position, so they are the same rectangles.
    const AtlasLayout reversedLayout = arcmesh::testkit::planarAtlas(reversed, 4);
    const RenderedView backward =
        arcmesh::renderTextured(reversed, reversedLayout, texture, camera);
    require(coverageCount(backward) == 64, "Reversing triangle order must not open a hole.");
    require(forward.rgb == backward.rgb, "Reversing triangle order must not change any colour.");
    require(forward.depth == backward.depth, "Reversing triangle order must not change any depth.");
    require(forward.coverage == backward.coverage,
            "Reversing triangle order must not change coverage.");

    // The shared edge is the a-c diagonal (y = x in screen coordinates); the
    // integer centres (0, 0) .. (7, 7) lie exactly on it.
    std::size_t onDiagonal = 0;
    for (std::uint32_t y = 0; y < 8; ++y) {
        for (std::uint32_t x = 0; x < 8; ++x) {
            const double centreX = static_cast<double>(x);
            const double centreY = static_cast<double>(y);
            onDiagonal += std::fabs(centreX - centreY) < 1e-12 ? 1 : 0;
        }
    }
    require(onDiagonal == 8, "The setup must put eight pixel centres exactly on the shared edge.");
    std::cout << "  shared diagonal: covered " << coverageCount(forward)
              << " of 64 pixels, " << onDiagonal
              << " pixel centres on the edge resolved by the top-left rule, order-independent "
                 "output identical\n";
}

void testDepthBufferKeepsTheNearTriangle()
{
    // The near quad covers the frame at z = 1, the far one at z = 3 needs three times
    // the extent for the same pixels.
    const Mesh nearQuad = arcmesh::testkit::quadMesh({0.0, 0.0, 1.0}, {8.0, 0.0, 1.0},
                                                     {8.0, 8.0, 1.0}, {0.0, 8.0, 1.0},
                                                     {0.0, 0.0, -1.0});
    const Mesh farQuad = arcmesh::testkit::quadMesh({0.0, 0.0, 3.0}, {24.0, 0.0, 3.0},
                                                    {24.0, 24.0, 3.0}, {0.0, 24.0, 3.0},
                                                    {0.0, 0.0, -1.0});
    const Camera camera = unitScaleCamera(8, 8);
    const Texture texture = arcmesh::testkit::constantTexture(4, 0.1f, 0.2f, 0.3f);

    Mesh farFirst;
    arcmesh::testkit::appendMesh(farFirst, farQuad);
    arcmesh::testkit::appendMesh(farFirst, nearQuad);
    Mesh nearFirst;
    arcmesh::testkit::appendMesh(nearFirst, nearQuad);
    arcmesh::testkit::appendMesh(nearFirst, farQuad);
    const AtlasLayout layout = arcmesh::testkit::planarAtlas(farFirst, 4);
    const AtlasLayout swappedLayout = arcmesh::testkit::planarAtlas(nearFirst, 4);
    const RenderedView view = arcmesh::renderTextured(farFirst, layout, texture, camera);
    require(coverageCount(view) == 64, "Overlapping quads must still cover 64 pixels.");
    double deepest = 0.0;
    for (const double depth : view.depth) {
        deepest = std::max(deepest, depth);
    }
    requireNear(deepest, 1.0, 1e-9, "The near quad at z = 1 must win every depth test.");
    const float expected[3] = {0.1f, 0.2f, 0.3f};
    requireColour(view, 4, 4, expected, 1e-6, "The winning surface must be the near quad");
    const RenderedView swapped =
        arcmesh::renderTextured(nearFirst, swappedLayout, texture, camera);
    require(swapped.depth == view.depth, "Quad order must not change the visible depth.");
    require(swapped.rgb == view.rgb, "Quad order must not change the visible colour.");
    std::cout << "  z-buffer: covered " << coverageCount(view) << " pixels, deepest visible "
              << deepest << " (far quad at z = 3 fully hidden)\n";
}

void testPerspectiveCorrectUv()
{
    const Mesh mesh = tiltedRampMesh();
    const AtlasLayout layout = arcmesh::testkit::planarAtlas(mesh, 128);
    const Texture texture = rampTexture(128);
    const Camera camera = squareCamera(64, 64, 8.0);
    const RenderedView view = arcmesh::renderTextured(mesh, layout, texture, camera);
    require(coverageCount(view) > 20, "The tilted quad must cover a useful patch of pixels.");

    const double samples[3][2] = {{30.0, 31.0}, {32.0, 33.0}, {28.0, 32.0}};
    double worstPerspective = 0.0;
    double worstAffineGap = 0.0;
    for (const auto& sample : samples) {
        const Vec2 expected = rampUvAtPixel(sample[0], sample[1], camera);
        require(std::fabs(expected.x) <= 1.0 && std::fabs(expected.y) <= 1.0,
                "Sample pixel must land inside the analytic quad.");
        const std::uint32_t x = static_cast<std::uint32_t>(sample[0]);
        const std::uint32_t y = static_cast<std::uint32_t>(sample[1]);
        require(view.coverage[static_cast<std::size_t>(y) * view.width + x] != 0,
                "Sample pixel must be covered.");
        const std::size_t index = static_cast<std::size_t>(y) * view.width + x;
        worstPerspective = std::max(worstPerspective,
                                    std::fabs(view.rgb[index * 3 + 0] - expected.x));
        worstPerspective = std::max(worstPerspective,
                                    std::fabs(view.rgb[index * 3 + 1] - expected.y));
        const Vec2 affine =
            affineUvAtPixel(mesh, layout, camera, sample[0], sample[1]);
        require(affine.x >= 0.0, "Affine reference must find the containing triangle.");
        worstAffineGap =
            std::max(worstAffineGap, std::fabs(affine.x - expected.x));
        worstAffineGap =
            std::max(worstAffineGap, std::fabs(affine.y - expected.y));
        const double expectedDepth = 4.0 / (1.0 - 0.5 * (sample[0] - camera.intrinsics.cx) /
                                                      camera.intrinsics.fx);
        // Depth is stored as float32, so the tolerance is the storage precision.
        requireNear(view.depth[index], expectedDepth, 1e-5 * expectedDepth,
                    "Depth on the tilted plane must be the analytic camera z.");
    }
    require(worstPerspective < 2e-3,
            "Rendered UV must match the analytic perspective-correct value.");
    require(worstAffineGap > 0.01,
            "The scene must be perspective-strong enough to separate the two answers.");
    std::cout << "  perspective UV: worst error against analytic " << worstPerspective
              << " over 3 pixels, screen-space affine would be off by " << worstAffineGap
              << '\n';
}

void testBackfaceCulling()
{
    const Mesh front = arcmesh::testkit::quadMesh({0.0, 0.0, 1.0}, {8.0, 0.0, 1.0},
                                                  {8.0, 8.0, 1.0}, {0.0, 8.0, 1.0},
                                                  {0.0, 0.0, -1.0});
    const Mesh back = arcmesh::testkit::quadMesh({0.0, 0.0, 1.0}, {8.0, 0.0, 1.0},
                                                 {8.0, 8.0, 1.0}, {0.0, 8.0, 1.0},
                                                 {0.0, 0.0, 1.0});
    const AtlasLayout layout = arcmesh::testkit::planarAtlas(front, 4);
    const Texture texture = arcmesh::testkit::constantTexture(4, 0.6f, 0.6f, 0.6f);
    const Camera camera = unitScaleCamera(8, 8);
    RasterOptions culled;
    culled.backfaceCull = true;
    RasterOptions both;
    both.backfaceCull = false;
    require(coverageCount(arcmesh::renderTextured(front, layout, texture, camera, culled)) == 64,
            "A front-facing quad must survive culling.");
    require(coverageCount(arcmesh::renderTextured(back, layout, texture, camera, culled)) == 0,
            "A back-facing quad must be culled.");
    const RenderedView open = arcmesh::renderTextured(back, layout, texture, camera, both);
    require(coverageCount(open) == 64, "Disabling culling must draw the back-facing quad.");
    std::cout << "  backface culling: front " << 64 << " pixels, back "
              << coverageCount(open) << " pixels with culling off, 0 with it on\n";
}

void testTexturedQuadrants()
{
    const Mesh mesh = arcmesh::testkit::quadMesh({0.0, 0.0, 1.0}, {16.0, 0.0, 1.0},
                                                 {16.0, 16.0, 1.0}, {0.0, 16.0, 1.0},
                                                 {0.0, 0.0, -1.0});
    const AtlasLayout layout = arcmesh::testkit::planarAtlas(mesh, 4);
    const float colours[4][3] = {{1.0f, 0.0f, 0.0f},
                                 {0.0f, 1.0f, 0.0f},
                                 {0.0f, 0.0f, 1.0f},
                                 {1.0f, 1.0f, 1.0f}};
    const Texture texture = arcmesh::testkit::quadrantTexture(4, colours);
    const Camera camera = unitScaleCamera(16, 16);
    const RenderedView view = arcmesh::renderTextured(mesh, layout, texture, camera);
    require(coverageCount(view) == 256, "The 2x2 atlas quad must cover all 256 pixels.");
    requireColour(view, 3, 3, colours[0], 1e-6, "Top-left quadrant must read texel (0, 0)");
    requireColour(view, 12, 3, colours[1], 1e-6, "Top-right quadrant must read texel (1, 0)");
    requireColour(view, 3, 12, colours[2], 1e-6, "Bottom-left quadrant must read texel (0, 1)");
    requireColour(view, 12, 12, colours[3], 1e-6, "Bottom-right quadrant must read texel (1, 1)");
    const std::size_t quadrants[4] = {3 * 16 + 3, 3 * 16 + 12, 12 * 16 + 3, 12 * 16 + 12};
    std::cout << "  2x2 atlas: quadrant colours";
    for (const std::size_t pixel : quadrants) {
        std::cout << " (" << view.rgb[pixel * 3] << ", " << view.rgb[pixel * 3 + 1] << ", "
                  << view.rgb[pixel * 3 + 2] << ')';
    }
    std::cout << " at the four quadrant centres\n";
}

void testHolePaintedMagenta()
{
    const Mesh mesh = arcmesh::testkit::quadMesh({0.0, 0.0, 1.0}, {16.0, 0.0, 1.0},
                                                 {16.0, 16.0, 1.0}, {0.0, 16.0, 1.0},
                                                 {0.0, 0.0, -1.0});
    const AtlasLayout layout = arcmesh::testkit::planarAtlas(mesh, 4);
    const float colours[4][3] = {{1.0f, 0.0f, 0.0f},
                                 {0.0f, 1.0f, 0.0f},
                                 {0.0f, 0.0f, 1.0f},
                                 {1.0f, 1.0f, 1.0f}};
    Texture texture = arcmesh::testkit::quadrantTexture(4, colours);
    texture.valid[0] = 0; // texel (0, 0) becomes a hole
    const Camera camera = unitScaleCamera(16, 16);
    const RenderedView view = arcmesh::renderTextured(mesh, layout, texture, camera);
    const float magenta[3] = {1.0f, 0.0f, 1.0f};
    std::size_t magentaPixels = 0;
    for (std::uint32_t y = 0; y < view.height; ++y) {
        for (std::uint32_t x = 0; x < view.width; ++x) {
            const std::size_t index = static_cast<std::size_t>(y) * view.width + x;
            const bool isMagenta = view.rgb[index * 3 + 0] == 1.0f &&
                                   view.rgb[index * 3 + 1] == 0.0f &&
                                   view.rgb[index * 3 + 2] == 1.0f;
            magentaPixels += isMagenta ? 1 : 0;
        }
    }
    // Nearest texel (0, 0) covers u < 0.25 and v < 0.25, which is four by four
    // pixels of the sixteen by sixteen frame.
    require(magentaPixels == 16, "Exactly the pixels whose nearest texel is the hole go magenta.");
    requireColour(view, 3, 3, magenta, 0.0, "A hole must be magenta, never black");
    requireColour(view, 4, 3, colours[0], 1e-6,
                  "A valid tap next to a hole must keep its own colour, not darken");
    requireColour(view, 12, 12, colours[3], 1e-6, "Far pixels must be unaffected by the hole");
    std::cout << "  hole: " << magentaPixels << " magenta pixels of 256, neighbour colour ("
              << view.rgb[(3 * 16 + 4) * 3] << ", " << view.rgb[(3 * 16 + 4) * 3 + 1] << ", "
              << view.rgb[(3 * 16 + 4) * 3 + 2] << ")\n";
}

void testUntexturedShading()
{
    const Camera camera = squareCamera(64, 64, 8.0);
    const Mesh plane = arcmesh::testkit::quadMesh({-4.0, -4.0, 1.0}, {4.0, -4.0, 1.0},
                                                  {4.0, 4.0, 1.0}, {-4.0, 4.0, 1.0},
                                                  {0.0, 0.0, -1.0});
    const RenderedView front = arcmesh::renderUntextured(plane, camera);
    require(coverageCount(front) == 4096, "The fronto-parallel quad must cover the frame.");
    const float expectedFront[3] = {0.5f, 0.5f, 0.0f}; // (n + 1) / 2 at full intensity
    requireColour(front, 32, 32, expectedFront, 1e-6, "Fronto-parallel normal shading");

    // Plane tilted 60 degrees about the y axis: the normal turns into
    // (sin 60, 0, -cos 60), so the Lambert term from the camera axis is cos 60 = 0.5.
    const double radians = 60.0 * kPi / 180.0;
    const Vec3 normal{std::sin(radians), 0.0, -std::cos(radians)};
    const Vec3 tilt{std::cos(radians), 0.0, std::sin(radians)};
    const Vec3 centre{0.0, 0.0, 3.0};
    const Vec3 side{0.0, 1.0, 0.0};
    const Mesh tilted = arcmesh::testkit::quadMesh(centre - tilt * 1.5 - side * 1.0,
                                                   centre + tilt * 1.5 - side * 1.0,
                                                   centre + tilt * 1.5 + side * 1.0,
                                                   centre - tilt * 1.5 + side * 1.0, normal);
    const RenderedView slanted = arcmesh::renderUntextured(tilted, camera);
    const std::size_t firstCovered = static_cast<std::size_t>(
        std::find(slanted.coverage.begin(), slanted.coverage.end(), 1) - slanted.coverage.begin());
    require(firstCovered < slanted.coverage.size(), "The tilted quad must be visible.");
    const double intensity = 0.25 + 0.75 * std::cos(radians);
    const float expectedSlanted[3] = {static_cast<float>(0.5 * (1.0 + normal.x) * intensity),
                                      static_cast<float>(0.5 * (1.0 + normal.y) * intensity),
                                      static_cast<float>(0.5 * (1.0 + normal.z) * intensity)};
    const std::uint32_t sampleX = static_cast<std::uint32_t>(firstCovered % slanted.width);
    const std::uint32_t sampleY = static_cast<std::uint32_t>(firstCovered / slanted.width);
    requireColour(slanted, sampleX, sampleY, expectedSlanted, 1e-6,
                  "Tilted normal shading must follow ambient plus Lambert");
    for (std::uint32_t y = 0; y < slanted.height; ++y) {
        for (std::uint32_t x = 0; x < slanted.width; ++x) {
            const std::size_t index = static_cast<std::size_t>(y) * slanted.width + x;
            for (int channel = 0; channel < 3; ++channel) {
                require(slanted.rgb[index * 3 + channel] >= 0.0f &&
                            slanted.rgb[index * 3 + channel] <= 1.0f,
                        "Normal shading must stay in [0, 1].");
            }
        }
    }
    std::cout << "  normal shading: front (0.5, 0.5, 0) at full intensity, 60 degree tilt ("
              << expectedSlanted[0] << ", " << expectedSlanted[1] << ", " << expectedSlanted[2]
              << ") at intensity " << intensity << '\n';
}

void testSurfaceNormalsRender()
{
    // Camera rotated 35 degrees about y; quad sits in the camera frame at z = 3
    // facing the camera, so its camera-frame normal is (0, 0, -1) everywhere.
    const double radians = 35.0 * kPi / 180.0;
    arcmesh::Mat3 rotation;
    rotation.at(0, 0) = std::cos(radians);
    rotation.at(0, 1) = 0.0;
    rotation.at(0, 2) = std::sin(radians);
    rotation.at(1, 0) = 0.0;
    rotation.at(1, 1) = 1.0;
    rotation.at(1, 2) = 0.0;
    rotation.at(2, 0) = -std::sin(radians);
    rotation.at(2, 1) = 0.0;
    rotation.at(2, 2) = std::cos(radians);
    Camera camera = squareCamera(64, 64, 8.0);
    camera.worldToCamera.rotation = rotation;
    camera.worldToCamera.translation = {0.0, 0.0, 0.0};
    const auto toWorld = [&rotation](const Vec3& cameraPoint) {
        return Vec3{
            rotation.at(0, 0) * cameraPoint.x + rotation.at(1, 0) * cameraPoint.y +
                rotation.at(2, 0) * cameraPoint.z,
            rotation.at(0, 1) * cameraPoint.x + rotation.at(1, 1) * cameraPoint.y +
                rotation.at(2, 1) * cameraPoint.z,
            rotation.at(0, 2) * cameraPoint.x + rotation.at(1, 2) * cameraPoint.y +
                rotation.at(2, 2) * cameraPoint.z};
    };
    const Vec3 worldNormal = toWorld({0.0, 0.0, -1.0});
    const Mesh plane = arcmesh::testkit::quadMesh(
        toWorld({-2.0, -2.0, 3.0}), toWorld({2.0, -2.0, 3.0}), toWorld({2.0, 2.0, 3.0}),
        toWorld({-2.0, 2.0, 3.0}), worldNormal);
    const RenderedView normals = arcmesh::renderSurfaceNormals(plane, camera);
    const RenderedView lit = arcmesh::renderUntextured(plane, camera);
    require(normals.coverage == lit.coverage, "Surface normals share the untextured coverage.");
    require(normals.depth == lit.depth, "Surface normals share the untextured depth buffer.");
    std::size_t checked = 0;
    for (std::uint32_t y = 0; y < normals.height; ++y) {
        for (std::uint32_t x = 0; x < normals.width; ++x) {
            const std::size_t index = static_cast<std::size_t>(y) * normals.width + x;
            if (normals.coverage[index] == 0) {
                continue;
            }
            ++checked;
            const float expected[3] = {0.0f, 0.0f, -1.0f};
            requireColour(normals, x, y, expected, 2e-6,
                          "Surface normals are unit camera-frame normals, unlit");
        }
    }
    require(checked > 50, "The rotated quad must cover a measurable patch.");
    std::cout << "  surface normals: " << checked
              << " covered pixels carry camera-frame (0, 0, -1) unlit\n";
}

void testDistortedCameraMatchesPinhole()
{
    const Mesh mesh = tiltedRampMesh();
    const AtlasLayout layout = arcmesh::testkit::planarAtlas(mesh, 128);
    const Texture texture = rampTexture(128);
    const Camera pinhole = squareCamera(64, 64, 8.0);
    Camera zero = pinhole;
    zero.intrinsics.model = CameraModel::radialTangential;
    const RenderedView reference = arcmesh::renderTextured(mesh, layout, texture, pinhole);
    const RenderedView equivalent = arcmesh::renderTextured(mesh, layout, texture, zero);
    require(reference.rgb == equivalent.rgb,
            "A radial-tangential camera with zero coefficients must equal the pinhole camera.");
    require(reference.coverage == equivalent.coverage,
            "Zero distortion must not change coverage.");

    // With k1 = -0.2 a pixel centre's ray is the fixed point of
    // n * (1 + k1 * |n|^2) = distorted, which the test solves independently; the
    // rendered colour must then still be the analytic ramp value on that ray.
    Camera barrel = pinhole;
    barrel.intrinsics.model = CameraModel::radialTangential;
    barrel.intrinsics.k1 = -0.2;
    const RenderedView distorted = arcmesh::renderTextured(mesh, layout, texture, barrel);
    require(coverageCount(distorted) > 20, "The distorted render must still see the quad.");
    double worst = 0.0;
    int compared = 0;
    for (std::uint32_t y = 0; y < distorted.height; ++y) {
        for (std::uint32_t x = 0; x < distorted.width; ++x) {
            const std::size_t index = static_cast<std::size_t>(y) * distorted.width + x;
            if (distorted.coverage[index] == 0) {
                continue;
            }
            const double distortedX = (static_cast<double>(x) - barrel.intrinsics.cx) / barrel.intrinsics.fx;
            const double distortedY = (static_cast<double>(y) - barrel.intrinsics.cy) / barrel.intrinsics.fy;
            double nx = distortedX;
            double ny = distortedY;
            for (int iteration = 0; iteration < 40; ++iteration) {
                const double radius = 1.0 + barrel.intrinsics.k1 * (nx * nx + ny * ny);
                nx = distortedX / radius;
                ny = distortedY / radius;
            }
            const double scale = 4.0 / (1.0 - 0.5 * nx);
            const Vec2 expected{(scale * nx + 2.0) / 4.0, (scale * ny + 1.0) / 2.0};
            if (expected.x < 0.02 || expected.x > 0.98 || expected.y < 0.02 || expected.y > 0.98) {
                continue;
            }
            require(std::fabs(expected.x) <= 1.0 && std::fabs(expected.y) <= 1.0,
                    "Undistorted ray must stay inside the quad.");
            worst = std::max(worst, std::fabs(distorted.rgb[index * 3 + 0] - expected.x));
            worst = std::max(worst, std::fabs(distorted.rgb[index * 3 + 1] - expected.y));
            ++compared;
        }
    }
    require(compared > 10, "The distorted render must produce enough comparable pixels.");
    require(worst < 3e-3, "Distorted sampling must follow the independently solved ray.");
    std::cout << "  distortion: zero-coefficient model identical to pinhole, k1 = -0.2 worst UV "
                 "error "
              << worst << " over " << compared << " pixels\n";
}

// Integer centres on a non-square, off-axis pinhole camera and on its
// half-pixel-resized children (scaledIntrinsics x0.5 and x2): every interior
// pixel's colour must be the analytic ramp UV on the integer ray and its depth
// the analytic camera z, and pixels whose ray misses the quad by a margin must
// stay uncovered.
void testIntegerCentresNonSquareOffAxisAndResized()
{
    const Mesh mesh = tiltedRampMesh();
    const AtlasLayout layout = arcmesh::testkit::planarAtlas(mesh, 128);
    const Texture texture = rampTexture(128);
    Camera base = unitScaleCamera(96, 48);
    base.intrinsics.fx = 37.5;
    base.intrinsics.fy = 53.25;
    base.intrinsics.cx = 39.75;
    base.intrinsics.cy = 19.25;
    const Camera variants[3] = {
        base,
        [] {
            Camera camera = unitScaleCamera(48, 24);
            arcmesh::Intrinsics intrinsics;
            intrinsics.fx = 37.5;
            intrinsics.fy = 53.25;
            intrinsics.cx = 39.75;
            intrinsics.cy = 19.25;
            camera.intrinsics = arcmesh::scaledIntrinsics(intrinsics, 0.5);
            return camera;
        }(),
        [] {
            Camera camera = unitScaleCamera(192, 96);
            arcmesh::Intrinsics intrinsics;
            intrinsics.fx = 37.5;
            intrinsics.fy = 53.25;
            intrinsics.cx = 39.75;
            intrinsics.cy = 19.25;
            camera.intrinsics = arcmesh::scaledIntrinsics(intrinsics, 2.0);
            return camera;
        }(),
    };
    const char* names[3] = {"96x48", "48x24 (x0.5)", "192x96 (x2)"};
    for (int variant = 0; variant < 3; ++variant) {
        const Camera& camera = variants[variant];
        const RenderedView view = arcmesh::renderTextured(mesh, layout, texture, camera);
        double worstColour = 0.0;
        double worstDepthRel = 0.0;
        std::size_t compared = 0;
        for (std::uint32_t y = 0; y < view.height; ++y) {
            for (std::uint32_t x = 0; x < view.width; ++x) {
                const Vec2 expected = rampUvAtPixel(static_cast<double>(x), static_cast<double>(y), camera);
                const std::size_t index = static_cast<std::size_t>(y) * view.width + x;
                if (expected.x >= 0.02 && expected.x <= 0.98 && expected.y >= 0.02 &&
                    expected.y <= 0.98) {
                    require(view.coverage[index] != 0,
                            "An interior integer ray must be covered on every camera variant.");
                    worstColour = std::max(worstColour, std::fabs(view.rgb[index * 3 + 0] - expected.x));
                    worstColour = std::max(worstColour, std::fabs(view.rgb[index * 3 + 1] - expected.y));
                    const double dx = (static_cast<double>(x) - camera.intrinsics.cx) / camera.intrinsics.fx;
                    const double expectedDepth = 4.0 / (1.0 - 0.5 * dx);
                    worstDepthRel = std::max(worstDepthRel,
                                             std::fabs(view.depth[index] - expectedDepth) / expectedDepth);
                    ++compared;
                } else if (expected.x < -0.02 || expected.x > 1.02 || expected.y < -0.02 ||
                           expected.y > 1.02) {
                    require(view.coverage[index] == 0,
                            "A ray missing the quad by a margin must stay uncovered.");
                }
            }
        }
        require(compared > 80, "Each camera variant must compare a useful interior patch.");
        require(worstColour < 2e-3,
                "Rendered UV must match the analytic integer-ray UV on non-square/resized cameras.");
        require(worstDepthRel < 1e-5,
                "Rendered depth must match the analytic camera z on non-square/resized cameras.");
        std::cout << "  integer centres " << names[variant] << ": worst UV error " << worstColour
                  << ", worst depth rel error " << worstDepthRel << " over " << compared
                  << " interior pixels\n";
    }
}

// Edge-of-frame distortion: a subpixel triangle centred on the undistorted ray
// of an edge pixel. For barrel distortion (k1 < 0) that ray's pinhole-space
// position lies beyond the last pixel centre, so the triangle's whole
// pinhole bounding box is outside the image extent; for pincushion
// distortion (k1 > 0) the ray lies well inside the frame while the pixel
// index is at the border. Neither may be clipped by the screen bounding box.
void testDistortedEdgeOfFrameTriangles()
{
    struct Case {
        const char* name;
        std::uint32_t width;
        std::uint32_t height;
        double focal;
        double k1;
        std::uint32_t pixelX;
        std::uint32_t pixelY;
        bool barrelBeyondExtent;
    };
    const Case cases[2] = {
        {"barrel k1=-0.35 f=64 pixel (63,31)", 64, 64, 64.0, -0.35, 63, 31, true},
        {"pincushion k1=+0.45 f=32 pixel (0,31)", 64, 64, 32.0, 0.45, 0, 31, false},
    };
    for (const Case& testCase : cases) {
        Camera camera = unitScaleCamera(testCase.width, testCase.height);
        camera.intrinsics.model = CameraModel::radialTangential;
        camera.intrinsics.fx = testCase.focal;
        camera.intrinsics.fy = testCase.focal;
        camera.intrinsics.cx = 0.5 * (static_cast<double>(testCase.width) - 1.0);
        camera.intrinsics.cy = 0.5 * (static_cast<double>(testCase.height) - 1.0);
        camera.intrinsics.k1 = testCase.k1;
        const double distortedX = (static_cast<double>(testCase.pixelX) - camera.intrinsics.cx) /
                                  camera.intrinsics.fx;
        const double distortedY = (static_cast<double>(testCase.pixelY) - camera.intrinsics.cy) /
                                  camera.intrinsics.fy;
        double residual = 0.0;
        const Vec2 normalised =
            undistortRadial(distortedX, distortedY, testCase.k1, residual);
        require(residual < 1e-12, "The independent edge-ray solve must be exact.");
        const double qx = camera.intrinsics.fx * normalised.x + camera.intrinsics.cx;
        const double qy = camera.intrinsics.fy * normalised.y + camera.intrinsics.cy;
        const double displacementX = qx - static_cast<double>(testCase.pixelX);
        if (testCase.barrelBeyondExtent) {
            require(qx > static_cast<double>(testCase.width) - 1.0,
                    "The barrel edge ray must lie beyond the last pixel centre in pinhole space.");
            require(displacementX > 3.0, "The barrel edge displacement must exceed three pixels.");
        } else {
            require(qx > 5.0 && displacementX > 5.0,
                    "The pincushion edge ray must lie well inside the frame, far from its pixel index.");
        }
        // Quantify the camera's whole displacement range over converged pixels.
        double rangeMinX = 0.0;
        double rangeMaxX = 0.0;
        bool rangeSeen = false;
        for (std::uint32_t y = 0; y < testCase.height; ++y) {
            for (std::uint32_t x = 0; x < testCase.width; ++x) {
                double pixelResidual = 0.0;
                const Vec2 pixelNormalised = undistortRadial(
                    (static_cast<double>(x) - camera.intrinsics.cx) / camera.intrinsics.fx,
                    (static_cast<double>(y) - camera.intrinsics.cy) / camera.intrinsics.fy,
                    testCase.k1, pixelResidual);
                if (pixelResidual > 1e-9) {
                    continue;
                }
                const double offset = camera.intrinsics.fx * pixelNormalised.x + camera.intrinsics.cx -
                                      static_cast<double>(x);
                rangeMinX = rangeSeen ? std::min(rangeMinX, offset) : offset;
                rangeMaxX = rangeSeen ? std::max(rangeMaxX, offset) : offset;
                rangeSeen = true;
            }
        }
        require(rangeSeen, "The edge camera must have converged pixels.");
        // Subpixel triangle (0.6 px across in pinhole space) at depth 2 on the ray.
        const double depth = 2.0;
        const double halfWorld = 0.3 * depth / testCase.focal;
        const Vec3 centre{normalised.x * depth, normalised.y * depth, depth};
        Mesh mesh;
        mesh.vertices.push_back({centre + Vec3{-halfWorld, -halfWorld, 0.0}, {0.0, 0.0, -1.0}, 1.0f});
        mesh.vertices.push_back({centre + Vec3{halfWorld, -halfWorld, 0.0}, {0.0, 0.0, -1.0}, 1.0f});
        mesh.vertices.push_back({centre + Vec3{0.0, halfWorld, 0.0}, {0.0, 0.0, -1.0}, 1.0f});
        mesh.triangles.push_back({0, 1, 2});
        double minScreenX = 0.0;
        double maxScreenX = 0.0;
        for (std::size_t corner = 0; corner < 3; ++corner) {
            const Vec3& vertex = mesh.vertices[corner].position;
            const double screenX = camera.intrinsics.fx * (vertex.x / vertex.z) + camera.intrinsics.cx;
            if (corner == 0) {
                minScreenX = screenX;
                maxScreenX = screenX;
            } else {
                minScreenX = std::min(minScreenX, screenX);
                maxScreenX = std::max(maxScreenX, screenX);
            }
        }
        require(maxScreenX - minScreenX < 1.0, "The edge triangle must be subpixel in pinhole space.");
        RasterOptions options;
        options.backfaceCull = false;
        const RenderedView view = arcmesh::renderUntextured(mesh, camera, options);
        const std::size_t index = static_cast<std::size_t>(testCase.pixelY) * view.width + testCase.pixelX;
        require(view.coverage[index] != 0,
                "The edge pixel whose ray hits the subpixel triangle must be covered.");
        require(coverageCount(view) == 1,
                "Only the edge pixel on the subpixel triangle ray may be covered.");
        requireNear(view.depth[index], depth, 1e-5 * depth,
                    "The edge triangle depth must be the analytic camera z.");
        std::cout << "  distorted edge " << testCase.name << ": ray q=(" << qx << ", " << qy
                  << "), displacement x " << displacementX << " px, converged displacement range ["
                  << rangeMinX << ", " << rangeMaxX << "] px, triangle pinhole x span ["
                  << minScreenX << ", " << maxScreenX << "]\n";
    }
}

// syntheticViewImage unprojects the raster depth at the pixel centre: the
// albedo of every sampled pixel must be the rig albedo at the world point on
// the integer ray through the tilted plane.
void testSyntheticViewImageUsesIntegerCentres()
{
    const Mesh mesh = tiltedRampMesh();
    const Camera camera = squareCamera(64, 64, 8.0);
    const std::array<std::uint8_t, 2> axes{0, 1};
    const arcmesh::SyntheticRigOptions rig;
    const LinearImage image = arcmesh::syntheticViewImage(mesh, camera, axes, rig);
    double worst = 0.0;
    std::size_t compared = 0;
    for (std::uint32_t y = 0; y < image.height; ++y) {
        for (std::uint32_t x = 0; x < image.width; ++x) {
            const double dx = (static_cast<double>(x) - camera.intrinsics.cx) / camera.intrinsics.fx;
            const double dy = (static_cast<double>(y) - camera.intrinsics.cy) / camera.intrinsics.fy;
            const double scale = 4.0 / (1.0 - 0.5 * dx);
            const Vec3 world{scale * dx, scale * dy, scale};
            const Vec2 uv{(world.x + 2.0) / 4.0, (world.y + 1.0) / 2.0};
            const float* pixel = image.pixel(x, y);
            if (uv.x >= 0.02 && uv.x <= 0.98 && uv.y >= 0.02 && uv.y <= 0.98) {
                // Stay away from checker cell boundaries, where a sub-1e-9 world
                // difference flips the board by design.
                const double fracX = std::fabs(world.x * rig.cellsPerUnit -
                                               std::floor(world.x * rig.cellsPerUnit));
                const double fracY = std::fabs(world.y * rig.cellsPerUnit -
                                               std::floor(world.y * rig.cellsPerUnit));
                if (fracX < 0.08 || fracX > 0.92 || fracY < 0.08 || fracY > 0.92) {
                    continue;
                }
                require(pixel[3] > 0.5f, "An interior synthetic pixel must be covered.");
                const double expected = arcmesh::syntheticAlbedo(world, axes, rig);
                worst = std::max(worst, std::fabs(static_cast<double>(pixel[0]) - expected));
                ++compared;
            } else if (uv.x < -0.02 || uv.x > 1.02 || uv.y < -0.02 || uv.y > 1.02) {
                require(pixel[3] == 0.0f, "A ray missing the quad by a margin must stay transparent.");
            }
        }
    }
    require(compared > 20, "The synthetic image must compare a useful interior patch.");
    require(worst < 1e-5,
            "Synthetic albedo must be evaluated on the integer-centre ray, not a half-pixel ray.");
    std::cout << "  synthetic integer centres: worst albedo error " << worst << " over " << compared
              << " pixels\n";
}

void testRasterHandlesDegenerateInput()
{
    const Camera camera = unitScaleCamera(8, 8);
    const Mesh empty;
    const RenderedView blank = arcmesh::renderUntextured(empty, camera);
    require(blank.width == 8 && blank.height == 8, "An empty mesh keeps the camera extent.");
    require(coverageCount(blank) == 0, "An empty mesh covers nothing.");
    require(std::all_of(blank.rgb.begin(), blank.rgb.end(),
                        [](float value) { return value == 0.0f; }),
            "An empty mesh renders the background.");
    Camera degenerate;
    const RenderedView none = arcmesh::renderUntextured(empty, degenerate);
    require(none.width == 0 && none.height == 0 && none.rgb.empty(),
            "A camera without an extent renders nothing.");

    // Behind the camera: every vertex has negative depth, so nothing may be drawn.
    const Mesh behind = arcmesh::testkit::quadMesh({0.0, 0.0, -1.0}, {8.0, 0.0, -1.0},
                                                   {8.0, 8.0, -1.0}, {0.0, 8.0, -1.0},
                                                   {0.0, 0.0, 1.0});
    RasterOptions open;
    open.backfaceCull = false;
    require(coverageCount(arcmesh::renderUntextured(behind, camera, open)) == 0,
            "Geometry behind the camera must not render.");

    // A triangle straddling the near plane is clipped, not dropped: its visible part
    // must still cover pixels.
    const Mesh straddling = arcmesh::testkit::quadMesh({-4.0, -4.0, -1.0}, {4.0, -4.0, 3.0},
                                                       {4.0, 4.0, 3.0}, {-4.0, 4.0, -1.0},
                                                       {0.0, 0.0, -1.0});
    require(coverageCount(arcmesh::renderUntextured(straddling, camera, open)) > 0,
            "A triangle crossing the near plane must be clipped and drawn.");
    std::cout << "  robustness: empty mesh and camera handled, geometry behind the camera dropped, "
                 "near-plane crossing clipped and drawn\n";
}

// The evaluation scene used by the metric tests: a 4x4 quad plane at z = 5 split into
// two charts, one source view that sees the whole plane, and its camera-z depth map
// produced by rendering the same mesh. Everything is fabricated from the structs, so
// the metrics are proved without the atlas, bake and GLB modules.
constexpr float kSceneR = 0.5f;
constexpr float kSceneG = 0.25f;
constexpr float kSceneB = 0.125f;

struct EvaluationScene {
    Mesh mesh;
    AtlasLayout layout;
    Camera camera;
    RenderedView depthRender;
    std::vector<arcmesh::SweepPixel> depthMap;
    arcmesh::Pyramid pyramid;
    arcmesh::BakeSourceView view;
    Texture texture;
    LinearImage truth;

    EvaluationScene()
    {
        mesh = arcmesh::testkit::planeGrid(2.0, 5.0, 4);
        layout = arcmesh::testkit::splitAtlas(mesh, 64, 0.0, 4);
        camera = squareCamera(64, 64, 64.0);
        depthRender = arcmesh::renderUntextured(mesh, camera);
        depthMap = arcmesh::testkit::sweepDepthFrom(depthRender);
        pyramid = arcmesh::testkit::constantPyramid(64, 64, kSceneR, kSceneG, kSceneB);
        view.camera = camera;
        view.pyramid = &pyramid;
        view.depthMap = depthMap.data();
        view.exposureScale = 1.0;
        texture = arcmesh::testkit::emptyAtlasTexture(layout);
        truth = arcmesh::testkit::constantImage(64, 64, kSceneR, kSceneG, kSceneB);
    }
};

void testMetricsOnPerfectBake()
{
    EvaluationScene scene;
    // Both charts carry the same constant colour as the source image, so the seam is
    // continuous and a held-out render reproduces the truth exactly.
    arcmesh::testkit::paintChart(scene.layout, scene.texture, 0, kSceneR, kSceneG, kSceneB);
    arcmesh::testkit::paintChart(scene.layout, scene.texture, 1, kSceneR, kSceneG, kSceneB);
    const arcmesh::HeldOutView heldOut{scene.camera, &scene.truth};
    const arcmesh::TextureMetrics metrics =
        arcmesh::evaluateTexture(scene.mesh, scene.layout, scene.texture, &scene.view, 1, &heldOut,
                                 1);

    // Chart rectangles: {0, 0, 30, 64} and {34, 0, 30, 64} of a 64 by 64 atlas. Both
    // fractions are 1 here because this fixture paints whole rectangles and every texel
    // centre inside a rectangle is also inside one of its chart's triangles.
    const double expectedCoverage = (30.0 * 64.0 + 30.0 * 64.0) / (64.0 * 64.0);
    requireNear(metrics.coverage, expectedCoverage, 1e-12, "Coverage must be the chart area");
    requireNear(metrics.coverageFractionOfTexelsInsideTriangles, 1.0, 1e-12,
                "Every texel inside a UV triangle is observed");
    requireNear(metrics.rectFillFraction, 1.0, 1e-12, "Every texel inside a chart is observed");
    require(metrics.triangleTexels > 0 && metrics.triangleTexels < metrics.rectangleTexels,
            "A chart rectangle is the bounding box of its chart, so it holds texels no "
            "triangle covers");
    require(metrics.observedTexels == metrics.rectangleTexels,
            "This fixture paints every rectangle texel");
    requireNear(metrics.meanSampleCount, 1.0, 1e-12, "One view contributed");
    // One texel spans mean(2 / 26, 4 / 60) world units and is seen at depth 5 through a
    // focal length of 64, which is 0.919 source pixels.
    const double expectedFootprint = 0.5 * (2.0 / 26.0 + 4.0 / 60.0) * 64.0 / 5.0;
    requireNear(metrics.meanTexelFootprint, expectedFootprint, 1e-3,
                "Mean texel footprint must be the analytic source pixels per texel");
    // The charts are not isotropic: two world units of x are stretched over 26 texels
    // while four of y cover 60, so the parametrisation has a real 15.4% distortion and
    // the metric must report exactly that rather than the layout's own field.
    const double expectedDistortion =
        std::fabs((64.0 * 2.0 / 26.0) / (64.0 * 4.0 / 60.0) - 1.0);
    requireNear(metrics.chartDistortionMax, expectedDistortion, 1e-9,
                "Chart distortion must be the anisotropy of the UV-to-world map");
    requireNear(metrics.chartDistortionMean, expectedDistortion, 1e-9,
                "Both charts are stretched the same way");

    require(metrics.seamSamples == 5, "The five seam vertices form five chart pairs");
    requireNear(metrics.seamErrorMean, 0.0, 1e-9, "A constant texture has no seam error");
    requireNear(metrics.seamErrorP95, 0.0, 1e-9, "A constant texture has no seam error");
    requireNear(metrics.seamErrorMax, 0.0, 1e-9, "A constant texture has no seam error");

    require(metrics.leakedTexels == 0, "A view that sees the surface leaks nothing");
    require(metrics.leakedTexelsFromOcclusion == 0, "Nothing is occluded in this scene");
    requireNear(metrics.leakageFraction, 0.0, 0.0, "A clean bake has no leakage fraction");
    requireNear(metrics.sharpnessRatio, 1.0, 1e-12,
                "A constant atlas against a constant source has unit sharpness");

    require(metrics.heldOutPixels > 1000, "The held-out render must cover a real area");
    requireNear(metrics.heldOutPsnr, arcmesh::maximumPsnr, 1e-12,
                "An identical held-out render is capped at the maximum PSNR");
    requireNear(metrics.heldOutSsim, 1.0, 1e-9, "An identical held-out render has SSIM 1");
    requireNear(metrics.heldOutMeanAbsError, 0.0, 1e-9, "An identical render has no error");

    const RenderedView render =
        arcmesh::renderTextured(scene.mesh, scene.layout, scene.texture, scene.camera);
    requireNear(arcmesh::psnrMasked(render, scene.truth, true), arcmesh::maximumPsnr, 1e-12,
                "psnrMasked of an identical pair is the cap");
    // Seam emphasis tints by chart, which is the only way to see the two sides of the
    // split atlas apart in a render.
    RasterOptions seamOptions;
    seamOptions.emphasiseSeams = true;
    const RenderedView tinted = arcmesh::renderTextured(scene.mesh, scene.layout, scene.texture,
                                                        scene.camera, seamOptions);
    require(coverageCount(tinted) == coverageCount(render),
            "Seam emphasis must not change coverage");
    require(tinted.rgb != render.rgb,
            "Seam emphasis must colour the two charts of the split atlas differently");
    std::cout << "  perfect bake: coverage " << metrics.coverage << ", triangle coverage "
              << metrics.coverageFractionOfTexelsInsideTriangles << " ("
              << metrics.observedTexels << " of " << metrics.triangleTexels
              << "), rect fill " << metrics.rectFillFraction << ", footprint "
              << metrics.meanTexelFootprint
              << " px/texel, seam pairs " << metrics.seamSamples << " (error "
              << metrics.seamErrorMean << "), leakage " << metrics.leakedTexels
              << ", sharpness " << metrics.sharpnessRatio << ", held-out PSNR "
              << metrics.heldOutPsnr << " dB over " << metrics.heldOutPixels << " pixels, SSIM "
              << metrics.heldOutSsim << '\n';
}

void testMetricsOnWrongBake()
{
    EvaluationScene scene;
    // Two charts that disagree across the seam, an atlas colour that is nothing like
    // the source image, and a depth map that puts an occluder in front of everything.
    arcmesh::testkit::paintChart(scene.layout, scene.texture, 0, 1.0f, 1.0f, 1.0f);
    arcmesh::testkit::paintChart(scene.layout, scene.texture, 1, 0.0f, 0.0f, 0.0f);
    std::vector<arcmesh::SweepPixel> occluder(scene.depthMap.size());
    for (auto& pixel : occluder) {
        pixel.valid = true;
        pixel.depth = 1.0; // in front of the plane at z = 5, so every texel is occluded
        pixel.inverseDepth = 1.0;
    }
    scene.view.depthMap = occluder.data();
    const arcmesh::HeldOutView heldOut{scene.camera, &scene.truth};
    const arcmesh::TextureMetrics metrics =
        arcmesh::evaluateTexture(scene.mesh, scene.layout, scene.texture, &scene.view, 1, &heldOut,
                                 1);

    require(metrics.leakedTexels > 3000,
            "A depth map that occludes the surface must be counted as leakage");
    require(metrics.leakedTexels == metrics.leakedTexelsFromOcclusion,
            "Every leaked texel here is leaked by occlusion");
    // The painted charts hold 3840 texels and 3120 of them land on a triangle, so the
    // fraction is what separates this diagnosis from "3120 of four million".
    require(metrics.leakageFraction > 0.75 && metrics.leakageFraction <= 1.0,
            "Leakage must be reported as a fraction of the observed texels");
    // The fixture paints both {30, 64} chart rectangles, so the denominator is 3840.
    requireNear(metrics.leakageFraction, static_cast<double>(metrics.leakedTexels) / 3840.0,
                1e-12, "The fraction is leaked texels over the painted texels");
    requireNear(metrics.seamErrorMean, 1.0, 1e-9,
                "White against black is a full luminance step at every seam vertex");
    requireNear(metrics.seamErrorMax, 1.0, 1e-9, "The worst seam step is the whole range");
    require(metrics.heldOutPsnr < arcmesh::maximumPsnr,
            "A wrong atlas cannot score the perfect PSNR");
    require(metrics.heldOutPsnr > 0.0, "The PSNR must still be a number");
    require(metrics.heldOutSsim < 0.99, "A wrong atlas must lower SSIM");
    require(metrics.heldOutMeanAbsError > 0.01, "A wrong atlas must show a real absolute error");

    // The same scene with a correct atlas, for the comparison the report needs.
    EvaluationScene reference;
    arcmesh::testkit::paintChart(reference.layout, reference.texture, 0, kSceneR, kSceneG,
                                 kSceneB);
    arcmesh::testkit::paintChart(reference.layout, reference.texture, 1, kSceneR, kSceneG,
                                 kSceneB);
    const arcmesh::HeldOutView referenceHeldOut{reference.camera, &reference.truth};
    const arcmesh::TextureMetrics good =
        arcmesh::evaluateTexture(reference.mesh, reference.layout, reference.texture,
                                 &reference.view, 1, &referenceHeldOut, 1);
    require(good.heldOutPsnr > metrics.heldOutPsnr, "The correct bake must score higher PSNR");
    require(good.seamErrorMean < metrics.seamErrorMean,
            "The correct bake must have the smaller seam error");
    std::cout << "  wrong bake: leakage " << metrics.leakedTexels << " of which occlusion "
              << metrics.leakedTexelsFromOcclusion << " (fraction " << metrics.leakageFraction
              << "), seam error " << metrics.seamErrorMean
              << " (correct bake " << good.seamErrorMean << "), held-out PSNR "
              << metrics.heldOutPsnr << " dB against " << good.heldOutPsnr << " dB, SSIM "
              << metrics.heldOutSsim << ", mean abs error " << metrics.heldOutMeanAbsError
              << '\n';
}

void testPsnrMaskedConvention()
{
    RenderedView rendered;
    rendered.width = 8;
    rendered.height = 8;
    rendered.rgb.assign(8 * 8 * 3, 0.5f);
    rendered.depth.assign(8 * 8, 1.0);
    rendered.coverage.assign(8 * 8, 1);
    LinearImage truth = arcmesh::testkit::constantImage(8, 8, 0.25f, 0.25f, 0.25f);

    const double expectedLinear = 10.0 * std::log10(
        1.0 / std::pow(0.2126 * 0.5 + 0.7152 * 0.5 + 0.0722 * 0.5 -
                           (0.2126 * 0.25 + 0.7152 * 0.25 + 0.0722 * 0.25),
                       2.0));
    requireNear(arcmesh::psnrMasked(rendered, truth, false), expectedLinear, 1e-9,
                "Linear-light PSNR must follow the luminance definition");
    const double encodedRender = arcmesh::linearToSrgb(0.5f);
    const double encodedTruth = arcmesh::linearToSrgb(0.25f);
    const double expectedSrgb = 10.0 * std::log10(1.0 / std::pow(encodedRender - encodedTruth, 2.0));
    requireNear(arcmesh::psnrMasked(rendered, truth, true), expectedSrgb, 1e-9,
                "sRGB PSNR must encode both sides of the comparison");
    require(std::fabs(arcmesh::psnrMasked(rendered, truth, true) -
                      arcmesh::psnrMasked(rendered, truth, false)) > 1.0,
            "The two conventions must differ by more than a decibel here");

    // Half the image becomes an unmasked difference: the mask must ignore it entirely,
    // even though the truth there is nothing like the render.
    for (std::uint32_t y = 0; y < 4; ++y) {
        for (std::uint32_t x = 0; x < 8; ++x) {
            float* pixel = truth.pixel(x, y);
            pixel[0] = 1.0f;
            pixel[1] = 1.0f;
            pixel[2] = 1.0f;
            pixel[3] = 0.0f;
        }
    }
    requireNear(arcmesh::psnrMasked(rendered, truth, true), expectedSrgb, 1e-9,
                "Pixels the truth image does not cover must not enter the PSNR");
    LinearImage covered = arcmesh::testkit::constantImage(8, 8, 0.5f, 0.5f, 0.5f);
    requireNear(arcmesh::psnrMasked(rendered, covered, true), arcmesh::maximumPsnr, 1e-12,
                "An identical pair is capped, not infinite");
    LinearImage empty = arcmesh::testkit::constantImage(8, 8, 0.5f, 0.5f, 0.5f, 0.0f);
    requireNear(arcmesh::psnrMasked(rendered, empty, true), 0.0, 0.0,
                "An empty mask has no PSNR");
    LinearImage smaller = arcmesh::testkit::constantImage(4, 4, 0.5f, 0.5f, 0.5f);
    bool threw = false;
    try {
        (void)arcmesh::psnrMasked(rendered, smaller, true);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, "A dimension mismatch must be an error, not a silent number");
    std::cout << "  psnrMasked: sRGB " << expectedSrgb << " dB, linear " << expectedLinear
              << " dB, capped at " << arcmesh::maximumPsnr << ", empty mask 0\n";
}

void testViewVisibilityAccounting()
{
    EvaluationScene scene;
    arcmesh::testkit::paintChart(scene.layout, scene.texture, 0, kSceneR, kSceneG, kSceneB);
    arcmesh::testkit::paintChart(scene.layout, scene.texture, 1, kSceneR, kSceneG, kSceneB);
    std::size_t stride = 0;
    const auto stats = arcmesh::measureViewVisibility(scene.mesh, scene.layout, scene.texture,
                                                      &scene.view, 1, 4000000, &stride);
    require(stats.size() == 1, "One view must produce one entry");
    require(stride == 1, "A small atlas needs no stride");
    require(stats[0].tested > 3000, "Most texel centres must land on the surface");
    require(stats[0].accepted == stats[0].tested,
            "The view sees every texel it is tested against");
    require(stats[0].chosenByBake == stats[0].tested,
            "Every tested texel was baked from this view");
    require(stats[0].chosenButHidden == 0, "Nothing is hidden from the only view");
    require(stats[0].rejectedFrustum == 0 && stats[0].rejectedBackface == 0 &&
                stats[0].rejectedOccludedByDepth == 0 && stats[0].rejectedOccludedByMesh == 0,
            "No rejection reason may fire in this scene");
    require(stats[0].viewId == scene.camera.id, "The entry must name its view");

    // A second camera turned around: the plane is behind it, so it must reject
    // everything through the frustum test and must not be reported as a bake choice.
    arcmesh::BakeSourceView behindView = scene.view;
    behindView.camera.worldToCamera.rotation = arcmesh::Mat3{{-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
                                                             0.0, -1.0}};
    behindView.camera.id = 7;
    const arcmesh::BakeSourceView views[2] = {scene.view, behindView};
    const auto both = arcmesh::measureViewVisibility(scene.mesh, scene.layout, scene.texture, views,
                                                     2, 4000000, &stride);
    require(both.size() == 2, "Two views must produce two entries");
    require(both[0].accepted == both[0].tested && both[0].tested > 3000,
            "The front view keeps seeing everything");
    require(both[1].accepted == 0 && both[1].rejectedFrustum == both[1].tested,
            "A camera facing the other way rejects everything");
    require(both[1].chosenByBake == 0, "The bake never chose the hidden view");
    require(both[1].viewId == 7, "The second entry must name its view");

    // Under a tight budget the walk is strided rather than quadratic.
    const auto sampled = arcmesh::measureViewVisibility(scene.mesh, scene.layout, scene.texture,
                                                        views, 2, 100, &stride);
    require(stride > 1, "A tight budget must stride the texel walk");
    require(sampled[0].tested <= 60, "The stride must respect the budget");
    std::cout << "  view visibility: " << both[0].accepted << " of " << both[0].tested
              << " texels visible to the front view, " << both[1].rejectedFrustum
              << " frustum rejections behind it, stride " << stride << " under a 100-test "
                 "budget\n";
}

// The analytic rig's mesh: the same field and extraction the command uses, at the
// resolution the lead's checkerboard check calls for.
Mesh analyticalSphere(double voxelSize, std::uint32_t samplesPerAxis)
{
    arcmesh::SampleOptions sample;
    sample.voxelSize = voxelSize;
    sample.blockSize = 8;
    sample.truncationVoxels = 2.0;
    const arcmesh::FieldWindow window =
        arcmesh::centeredWindow({0.0, 0.0, 0.0}, samplesPerAxis, voxelSize);
    const arcmesh::FusionResult field =
        arcmesh::sampleField(arcmesh::sphereField({0.0, 0.0, 0.0}, 1.0), window, sample);
    return arcmesh::extractSurface(field);
}

void testSyntheticRigCameras()
{
    const Mesh mesh = analyticalSphere(0.1, 24);
    require(!mesh.triangles.empty(), "The analytic sphere must extract.");
    arcmesh::SyntheticRigOptions rig;
    require(rig.viewCount == 8 && rig.width == 512 && rig.height == 512,
            "The rig defaults must be eight 512x512 views.");
    const std::vector<Camera> cameras = arcmesh::syntheticCameras(mesh, rig);
    require(cameras.size() == 8, "The rig must produce one camera per requested view.");
    const std::vector<Camera> single = arcmesh::syntheticCameras(mesh, [] {
        arcmesh::SyntheticRigOptions one;
        one.viewCount = 1;
        return one;
    }());
    require(single.size() == 1, "One requested view is one camera.");

    // The mesh centre is the point every camera was aimed at.
    Vec3 centre{0.0, 0.0, 0.0};
    for (const auto& vertex : mesh.vertices) {
        centre = centre + vertex.position;
    }
    centre = centre / static_cast<double>(mesh.vertices.size());
    double worstOffset = 0.0;
    for (std::size_t index = 0; index < cameras.size(); ++index) {
        const Camera& camera = cameras[index];
        require(camera.width == 512 && camera.height == 512, "Synthetic view extent");
        require(camera.id == index + 1, "Synthetic view ids run from 1");
        const auto projected = arcmesh::project(camera, centre);
        require(projected.valid && projected.depth > 0.0,
                "Every synthetic camera must see the centre in front of it.");
        require(arcmesh::inImage(camera, projected.u, projected.v),
                "The projected centre must land inside the image.");
        worstOffset = std::max(worstOffset, std::fabs(projected.u - camera.intrinsics.cx));
        worstOffset = std::max(worstOffset, std::fabs(projected.v - camera.intrinsics.cy));
        require(camera.worldToCamera.isApproxRotation(),
                "A synthetic camera pose must be a rotation with a translation.");
    }
    require(worstOffset < 1e-9,
            "A camera aimed at the centre projects it onto the principal point.");
    // The images are filled, not empty: the silhouette must cover a real fraction of the
    // frame, which is what coverageFraction promises.
    const std::array<std::uint8_t, 2> axes = arcmesh::syntheticAxes(mesh);
    const arcmesh::LinearImage image =
        arcmesh::syntheticViewImage(mesh, cameras.front(), axes, rig);
    std::size_t covered = 0;
    std::size_t rows = 0;
    for (std::uint32_t y = 0; y < image.height; ++y) {
        std::size_t rowCovered = 0;
        for (std::uint32_t x = 0; x < image.width; ++x) {
            const float* pixel = image.pixel(x, y);
            rowCovered += pixel[3] > 0.5f ? 1 : 0;
            if (pixel[3] > 0.5f) {
                require(pixel[0] >= 0.0f && pixel[0] <= 1.0f,
                        "Synthetic albedo must stay in [0, 1].");
            }
        }
        covered += rowCovered;
        rows += rowCovered > 0 ? 1 : 0;
    }
    const double fraction = static_cast<double>(covered) / image.pixelCount();
    require(fraction > 0.25 && fraction < 0.65,
            "The silhouette must cover a plausible share of the 512x512 frame.");
    require(rows > 200, "The silhouette must span most of the image height.");
    // "Fills about 70% of the image" is a diameter, so the covered bounding box must be
    // about seven tenths of the frame in both directions.
    std::uint32_t firstColumn = image.width;
    std::uint32_t lastColumn = 0;
    std::uint32_t firstRow = image.height;
    std::uint32_t lastRow = 0;
    for (std::uint32_t y = 0; y < image.height; ++y) {
        for (std::uint32_t x = 0; x < image.width; ++x) {
            if (image.pixel(x, y)[3] > 0.5f) {
                firstColumn = std::min(firstColumn, x);
                lastColumn = std::max(lastColumn, x);
                firstRow = std::min(firstRow, y);
                lastRow = std::max(lastRow, y);
            }
        }
    }
    const double widthFraction =
        static_cast<double>(lastColumn - firstColumn + 1) / image.width;
    const double heightFraction = static_cast<double>(lastRow - firstRow + 1) / image.height;
    requireNear(widthFraction, 0.7, 0.1, "The silhouette must fill about 70% of the width.");
    requireNear(heightFraction, 0.7, 0.1, "The silhouette must fill about 70% of the height.");
    std::cout << "  synthetic rig: " << cameras.size() << " cameras of " << cameras.front().width
              << 'x' << cameras.front().height << ", focal " << cameras.front().intrinsics.fx
              << ", centre on the principal point within " << worstOffset
              << " px, silhouette fills " << 100.0 * widthFraction << " x "
              << 100.0 * heightFraction << "% of the frame (" << 100.0 * fraction << "% of its "
                 "area)\n";
}

// The milestone evidence the analytic rig exists for, now against the real atlas and bake:
// eight synthetic views of a sphere at one texel density, a bake, and the three numbers
// that say whether the texture is usable. The sharpness comparison runs at two atlas
// sizes because a measure that falls as the atlas gets finer is measuring aliasing.
void testRealPipelineCoverageAndSharpness()
{
    const auto start = std::chrono::steady_clock::now();
    // The command's analytic sphere at resolution 24: voxel 2 / (24 - 8).
    const Mesh mesh = analyticalSphere(2.0 / (24.0 - 2.0 * 4.0), 24);
    require(!mesh.triangles.empty(), "The analytic sphere must extract.");
    arcmesh::SyntheticRigOptions rig;
    const std::array<std::uint8_t, 2> axes = arcmesh::syntheticAxes(mesh);
    const std::vector<Camera> cameras = arcmesh::syntheticCameras(mesh, rig);
    const std::vector<arcmesh::testkit::PreparedView> prepared =
        arcmesh::testkit::prepareSyntheticViews(mesh, cameras, axes, rig);
    const std::vector<arcmesh::BakeSourceView> sources =
        arcmesh::testkit::bakeSourceViews(prepared);

    struct Result {
        arcmesh::AtlasLayout layout;
        arcmesh::Texture texture;
        arcmesh::TextureMetrics metrics;
        std::size_t magenta = 0;
        std::size_t covered = 0;
    };
    const auto runAtlas = [&](std::uint32_t size) {
        Result result;
        arcmesh::AtlasOptions atlasOptions;
        atlasOptions.targetAtlasSize = size;
        atlasOptions.gutter = 4;
        result.layout = arcmesh::buildAtlas(mesh, atlasOptions);
        arcmesh::BakeOptions bakeOptions;
        bakeOptions.gutterDilation = 4;
        result.texture =
            arcmesh::bakeTexture(mesh, result.layout, sources.data(), sources.size(), bakeOptions);
        result.metrics = arcmesh::evaluateTexture(mesh, result.layout, result.texture,
                                                  sources.data(), sources.size(), nullptr, 0);
        // A render from one rig camera: no hole may read as magenta anywhere.
        const arcmesh::RenderedView render =
            arcmesh::renderTextured(mesh, result.layout, result.texture, cameras.front());
        for (std::size_t index = 0; index < render.coverage.size(); ++index) {
            if (render.coverage[index] == 0) {
                continue;
            }
            ++result.covered;
            const bool isMagenta = render.rgb[index * 3 + 0] == 1.0f &&
                                   render.rgb[index * 3 + 1] == 0.0f &&
                                   render.rgb[index * 3 + 2] == 1.0f;
            result.magenta += isMagenta ? 1 : 0;
        }
        return result;
    };

    const Result small = runAtlas(256);
    const Result large = runAtlas(512);
    // A deliberately blurred copy of the same bake: if the slope did not fall, it would
    // not be measuring sharpness at all.
    arcmesh::Texture blurred = small.texture;
    for (std::uint32_t y = 0; y + 2 < blurred.height; ++y) {
        for (std::uint32_t x = 0; x + 2 < blurred.width; ++x) {
            if (blurred.valid[static_cast<std::size_t>(y) * blurred.width + x] == 0) {
                continue;
            }
            for (std::size_t channel = 0; channel < 3; ++channel) {
                double sum = 0.0;
                for (std::uint32_t dy = 0; dy < 3; ++dy) {
                    for (std::uint32_t dx = 0; dx < 3; ++dx) {
                        const std::size_t sourceIndex =
                            (static_cast<std::size_t>(y) + dy) * small.texture.width + x + dx;
                        sum += small.texture.rgb[sourceIndex * 3 + channel];
                    }
                }
                const std::size_t targetIndex = static_cast<std::size_t>(y) * blurred.width + x;
                blurred.rgb[targetIndex * 3 + channel] = static_cast<float>(sum / 9.0);
            }
        }
    }
    const arcmesh::TextureMetrics blurredMetrics =
        arcmesh::evaluateTexture(mesh, small.layout, blurred, sources.data(), sources.size(),
                                 nullptr, 0);
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    // Print before asserting: a failed threshold is only diagnosable with the numbers.
    std::cout << "  real pipeline: atlas " << small.layout.width << ": triangle coverage "
              << small.metrics.coverageFractionOfTexelsInsideTriangles << ", rect fill "
              << small.metrics.rectFillFraction << ", sharpness " << small.metrics.sharpnessRatio
              << ", magenta " << small.magenta << " of " << small.covered;
    std::cout << "; atlas " << large.layout.width << ": triangle coverage "
              << large.metrics.coverageFractionOfTexelsInsideTriangles << ", rect fill "
              << large.metrics.rectFillFraction << ", sharpness " << large.metrics.sharpnessRatio
              << ", magenta " << large.magenta << " of " << large.covered << ", footprint "
              << large.metrics.meanTexelFootprint << " px/texel, " << seconds << " s\n";
    std::cout << "  sharpness on " << small.metrics.sharpnessPairs << " texel pairs, "
              << blurredMetrics.sharpnessPairs << " for the blurred copy: "
              << small.metrics.sharpnessRatio << " sharp against "
              << blurredMetrics.sharpnessRatio << " blurred\n";
    require(small.metrics.coverageFractionOfTexelsInsideTriangles > 0.99,
            "Eight synthetic views must fill the triangle-covered texels at atlas 256.");
    require(large.metrics.coverageFractionOfTexelsInsideTriangles > 0.99,
            "Eight synthetic views must fill the triangle-covered texels at atlas 512.");
    require(small.metrics.rectFillFraction < small.metrics.coverageFractionOfTexelsInsideTriangles,
            "A chart rectangle is a bounding box, so its fill fraction must be the smaller one.");
    require(small.covered > 10000 && large.covered > 10000,
            "The render must cover the sphere.");
    require(small.magenta == 0, "A fully baked atlas must render no magenta at atlas 256.");
    require(large.magenta == 0, "A fully baked atlas must render no magenta at atlas 512.");
    require(large.metrics.sharpnessRatio >= 0.9 * small.metrics.sharpnessRatio,
            "Sharpness must not fall as the atlas gets finer.");
    require(small.metrics.sharpnessRatio > 0.85 && large.metrics.sharpnessRatio > 0.85,
            "A bake that resolves its footprint must reproduce most of the source detail.");
    require(blurredMetrics.sharpnessRatio < 0.8 * small.metrics.sharpnessRatio,
            "A blurred atlas must score a lower sharpness than the bake it came from.");
    require(seconds < 10.0, "The real pipeline test must stay under ten seconds.");
}

// A gutter texel carries a colour the bake copied from an observed texel, so it renders
// that colour; only a texel that is neither observed nor gutter is a hole.
// A triangle that spans a fraction of a texel has a Jacobian that is float32 noise, so the
// atlas excludes it from its distortion statistics and the evaluator has to apply the same
// floor or the two numbers describe different atlases. The fixture makes the floor the only
// thing between a clean 3.0 and a four-figure worst case: the big triangle stretches a square
// UV patch by four to one, and the sliver's UV triangle is 0.0009 by 0.00002 while its world
// triangle is four units long, so its raw distortion is in the thousands.
void testDistortionFloorExcludesSlivers()
{
    const double uvs[6][2] = {{0.0, 0.0},   {1.0, 0.0},         {0.0, 1.0},
                              {0.5, 0.5},   {0.5009, 0.5},      {0.5, 0.50002}};
    const Vec3 positions[6] = {{0.0, 0.0, 0.0},    {4.0, 0.0, 0.0},      {0.0, 1.0, 0.0},
                               {2.0, 0.5, 0.0},    {6.0, 0.5, 0.0},      {2.0, 0.50002, 0.0}};
    const Vec3 normal{0.0, 0.0, 1.0};
    Mesh mesh;
    for (const Vec3& position : positions) {
        mesh.vertices.push_back({position, normal, 1.0f});
    }
    mesh.triangles.push_back({0, 1, 2});
    mesh.triangles.push_back({3, 4, 5});

    AtlasLayout layout;
    layout.width = 64;
    layout.height = 64;
    layout.gutter = 0;
    layout.texelsPerUnit = 16.0;
    layout.coverage = 1.0;
    for (std::uint32_t index = 0; index < 6; ++index) {
        layout.vertices.push_back({index, {static_cast<float>(uvs[index][0]),
                                           static_cast<float>(uvs[index][1])}});
    }
    layout.triangles = {{0, 1, 2}, {3, 4, 5}};
    layout.triangleArea = {2.0f, 4.0e-5f};
    layout.chartTriangles = {0, 1};
    layout.sourceChart = {0, 0};
    arcmesh::AtlasChart chart;
    chart.firstTriangle = 0;
    chart.triangleCount = 2;
    chart.rect = {0, 0, 64, 64};
    chart.worldArea = 2.00004;
    chart.texelArea = 64.0 * 64.0;
    layout.charts.push_back(chart);

    Texture texture;
    texture.resize(layout.width, layout.height);
    const arcmesh::TextureMetrics metrics =
        arcmesh::evaluateTexture(mesh, layout, texture, nullptr, 0, nullptr, 0);

    // The sliver's raw |s1 / s2 - 1| is (4 / 0.0009) / (0.00002 / 0.00002) - 1.
    const double sliverDistortion = 4.0 / 0.0009 - 1.0;
    const double sliverTexels = 0.5 * 0.0009 * 0.00002 * 64.0 * 64.0;
    require(sliverTexels < 1e-3, "The fixture's sliver must be far under one square texel.");
    require(sliverDistortion > 1000.0, "The fixture's sliver must be wildly distorted.");
    require(metrics.distortionExcludedTriangles == 1,
            "The sub-texel triangle must be excluded and counted");
    requireNear(metrics.chartDistortionMax, 3.0, 1e-9,
                "The worst measured triangle is the four-to-one stretch");
    requireNear(metrics.chartDistortionMean, 3.0, 1e-9,
                "The weighted mean over the measured triangles is that same stretch");
    std::cout << "  distortion floor: " << metrics.distortionExcludedTriangles
              << " sub-texel triangle excluded (" << sliverTexels
              << " texels squared, raw distortion " << sliverDistortion << "), max "
              << metrics.chartDistortionMax << " mean " << metrics.chartDistortionMean
              << " over the measured ones\n";
}

void testGutterRendersItsColour()
{
    const Mesh mesh = arcmesh::testkit::quadMesh({0.0, 0.0, 1.0}, {16.0, 0.0, 1.0},
                                                 {16.0, 16.0, 1.0}, {0.0, 16.0, 1.0},
                                                 {0.0, 0.0, -1.0});
    const AtlasLayout layout = arcmesh::testkit::planarAtlas(mesh, 4);
    const float colours[4][3] = {{1.0f, 0.0f, 0.0f},
                                 {0.0f, 1.0f, 0.0f},
                                 {0.0f, 0.0f, 1.0f},
                                 {1.0f, 1.0f, 1.0f}};
    const Camera camera = unitScaleCamera(16, 16);

    // Texel (0, 0) holds a copy of the red neighbour: invalid, gutter, red.
    Texture gutter = arcmesh::testkit::quadrantTexture(4, colours);
    gutter.valid[0] = 0;
    gutter.gutter[0] = 1;
    const RenderedView withGutter = arcmesh::renderTextured(mesh, layout, gutter, camera);
    const float red[3] = {1.0f, 0.0f, 0.0f};
    requireColour(withGutter, 3, 3, red, 1e-6,
                  "A gutter texel must render the colour the bake copied into it");

    // Clear the gutter flag and the same texel is a hole again.
    Texture hole = gutter;
    hole.gutter[0] = 0;
    const RenderedView withoutGutter = arcmesh::renderTextured(mesh, layout, hole, camera);
    const float magenta[3] = {1.0f, 0.0f, 1.0f};
    requireColour(withoutGutter, 3, 3, magenta, 0.0,
                  "Neither valid nor gutter is a hole, and a hole is magenta");
    std::cout << "  gutter: invalid gutter texel renders (" << withGutter.rgb[(3 * 16 + 3) * 3]
              << ", " << withGutter.rgb[(3 * 16 + 3) * 3 + 1] << ", "
              << withGutter.rgb[(3 * 16 + 3) * 3 + 2] << "), the same texel without its gutter "
                 "flag renders magenta\n";
}

// The JSON report has to survive a string from any module: a charting note can carry a
// quote, a Windows path a backslash, a note a newline, and a path in the local code page a
// byte that is not UTF-8 at all. The escaping is written so that a JSON reader decodes
// exactly what went in, apart from bytes that were not text in the first place and become
// U+FFFD rather than poisoning the document.
void testJsonStringEscaping()
{
    const std::string valid = "caf\xc3\xa9"; // café, a two-byte sequence
    std::string hostile = "charts \"48\" \\ gutters\n";
    hostile += '\t';
    hostile += '\x01';
    hostile += '\x7f';
    hostile += valid;
    hostile += '\xff'; // not the start of any UTF-8 sequence
    hostile += 'A';

    std::ostringstream escaped;
    arcmesh::app::writeJsonText(escaped, hostile);
    const std::string document = "{\"note\":" + escaped.str() + "}";
    const arcmesh::testkit::JsonValue parsed = arcmesh::testkit::parseJson(document);
    const std::string decoded = arcmesh::testkit::stringAt(parsed, "note");

    std::string expected = "charts \"48\" \\ gutters\n\t\x01\x7f" + valid + "\xef\xbf\xbd" "A";
    require(decoded == expected, "An escaped JSON string must decode back to what went in");
    // Nothing that could end the string or the line may survive raw in the document.
    for (const char character : escaped.str()) {
        require(character != '\n' && character != '\t' && character != '\x01' &&
                    character != '\x7f',
                "A control character must be written as an escape, never raw");
    }
    require(escaped.str().find("\\\"48\\\"") != std::string::npos,
            "Quotes inside the value must be escaped");
    require(escaped.str().find("\\\\") != std::string::npos,
            "A backslash inside the value must be escaped");
    require(escaped.str().find("\xef\xbf\xbd") != std::string::npos,
            "A byte that is not UTF-8 must become the replacement character");
    std::cout << "  json escaping: " << hostile.size() << " bytes in, " << escaped.str().size()
              << " bytes out, round-tripped through a strict parser\n";
}

// The command's own report, produced by the binary and read back by the same strict parser.
// A report a tool cannot load is a report that does not exist, so this runs the command
// instead of trusting the emitter by inspection.
void testAnalyticJsonReportParses()
{
    const std::filesystem::path executable = std::filesystem::current_path() / "arcmesh.exe";
    if (!std::filesystem::exists(executable)) {
        std::cout << "  json report: skipped, " << executable.string()
                  << " was not built; run the arcmesh target to check the document\n";
        return;
    }
    const std::filesystem::path report = std::filesystem::current_path() / "raster_json_check";
    std::filesystem::create_directories(report);
    const std::filesystem::path document = report / "texture.json";
    const std::filesystem::path glb = report / "texture.glb";
    const std::filesystem::path log = report / "texture.log";
    // cmd /c strips the first and last quote of a command that starts with one, which would
    // eat the redirection targets: the extra outer pair is the documented way to keep a
    // quoted executable path and a redirect in the same line.
    std::ostringstream command;
    command << "\"\"" << executable.string() << "\" texture --shape sphere --resolution 24"
            << " --synthetic-views 1 --atlas 128 --texels-per-unit 40 --json --output \""
            << glb.string() << "\" > \"" << document.string() << "\" 2> \"" << log.string()
            << "\"\"";
    const int status = std::system(command.str().c_str());
    if (status != 0) {
        // The child's own words are the only useful diagnosis here.
        std::ifstream diagnostics(log, std::ios::binary);
        const std::string message((std::istreambuf_iterator<char>(diagnostics)),
                                  std::istreambuf_iterator<char>());
        throw std::runtime_error("The analytic command exited " + std::to_string(status) +
                                 ": " + message + " (command: " + command.str() + ")");
    }

    std::ifstream input(document, std::ios::binary);
    require(input.good(), "The command must write its report where it was told");
    const std::string text((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    require(!text.empty(), "The report must not be empty");
    const arcmesh::testkit::JsonValue root = arcmesh::testkit::parseJson(text);
    require(arcmesh::testkit::stringAt(root, "stage") == "t022_texture",
            "The report must name its stage");
    require(arcmesh::testkit::stringAt(root, "mode") == "analytic",
            "The report must name its mode");
    require(arcmesh::testkit::stringAt(root, "input/shape") == "sphere",
            "The report must echo the shape, which is a string value");
    const arcmesh::testkit::JsonValue* metrics = root.find("metrics");
    require(metrics != nullptr && metrics->find("sharpness_ratio") != nullptr,
            "The report must carry the evaluation block");
    const arcmesh::testkit::JsonValue* warnings = root.find("glb") == nullptr
                                                      ? nullptr
                                                      : root.find("glb")->find("warnings");
    require(warnings != nullptr && warnings->kind == arcmesh::testkit::JsonValue::Kind::array,
            "The report must carry the exporter's warnings, which are strings");
    std::cout << "  json report: " << text.size() << " bytes parsed strictly, " << warnings->elements.size()
              << " strings in the warning array\n";
}

std::size_t passed = 0;

template <class Action>
void run(std::string_view name, Action action)
{
    action();
    ++passed;
    std::cout << "PASS " << name << '\n';
}

void testSyntheticAlbedoIsWorldSpace()
{
    const Mesh mesh = analyticalSphere(0.1, 24);
    const std::array<std::uint8_t, 2> axes = arcmesh::syntheticAxes(mesh);
    require(axes[0] == 0 && axes[1] == 1,
            "A sphere ties on every extent, so the fixed order picks x then y.");
    arcmesh::SyntheticRigOptions rig;
    const double cell = 1.0 / rig.cellsPerUnit;
    const Vec3 inside{0.2, 0.3, 0.0};
    const Vec3 closeBy = inside + Vec3{1e-3, 0.0, 0.0};
    const double value = arcmesh::syntheticAlbedo(inside, axes, rig);
    require(value >= 0.0 && value <= 1.0, "Albedo is linear light in [0, 1].");
    requireNear(arcmesh::syntheticAlbedo(closeBy, axes, rig), value, 1e-2,
                "The albedo is continuous inside one cell.");
    // One cell to the right the checker flips, so the step is the board amplitude.
    const Vec3 across{inside.x + cell, inside.y, 0.0};
    requireNear(std::fabs(arcmesh::syntheticAlbedo(across, axes, rig) - value), 0.8, 0.06,
                "Crossing a cell boundary flips the checkerboard by the full amplitude.");
    // And an image of it carries the same values: covered pixels only.
    const std::vector<Camera> cameras = arcmesh::syntheticCameras(mesh, rig);
    const arcmesh::LinearImage image =
        arcmesh::syntheticViewImage(mesh, cameras.front(), axes, rig);
    std::size_t checked = 0;
    for (std::uint32_t y = 0; y < image.height; y += 37) {
        for (std::uint32_t x = 0; x < image.width; x += 41) {
            const float* pixel = image.pixel(x, y);
            if (!(pixel[3] > 0.5f)) {
                continue;
            }
            ++checked;
            require(pixel[0] == pixel[1] && pixel[1] == pixel[2],
                    "The rig albedo is grey, so all three channels agree.");
        }
    }
    require(checked > 20, "The image must have covered pixels to sample.");
    std::cout << "  synthetic albedo: " << rig.cellsPerUnit << " cells per unit on axes "
              << static_cast<int>(axes[0]) << ',' << static_cast<int>(axes[1])
              << ", cell " << cell << ", value " << value << " jumps by 0.8 across the boundary, "
              << checked << " grey image samples agree\n";
}

} // namespace

int main()
{
    try {
        run("quad coverage and colour", testQuadCoverageAndColour);
        run("shared edge covered once", testSharedEdgeCoveredOnce);
        run("z-buffer keeps the near triangle", testDepthBufferKeepsTheNearTriangle);
        run("perspective-correct UV", testPerspectiveCorrectUv);
        run("backface culling", testBackfaceCulling);
        run("textured 2x2 atlas sampling", testTexturedQuadrants);
        run("hole painted magenta", testHolePaintedMagenta);
        run("untextured normal shading", testUntexturedShading);
        run("surface normals render", testSurfaceNormalsRender);
        run("distorted camera equals pinhole", testDistortedCameraMatchesPinhole);
        run("integer centres non-square off-axis resized",
            testIntegerCentresNonSquareOffAxisAndResized);
        run("distorted edge-of-frame triangles", testDistortedEdgeOfFrameTriangles);
        run("synthetic view image integer centres", testSyntheticViewImageUsesIntegerCentres);
        run("degenerate input", testRasterHandlesDegenerateInput);
        run("metrics on a perfect bake", testMetricsOnPerfectBake);
        run("metrics on a wrong bake", testMetricsOnWrongBake);
        run("psnrMasked convention", testPsnrMaskedConvention);
        run("per-view visibility accounting", testViewVisibilityAccounting);
        run("synthetic rig cameras", testSyntheticRigCameras);
        run("synthetic albedo is world space", testSyntheticAlbedoIsWorldSpace);
        run("gutter renders its colour", testGutterRendersItsColour);
        run("distortion floor excludes slivers", testDistortionFloorExcludesSlivers);
        run("real pipeline coverage and sharpness", testRealPipelineCoverageAndSharpness);
        run("json string escaping", testJsonStringEscaping);
        run("analytic json report parses", testAnalyticJsonReportParses);
        std::cout << "All raster tests passed: " << passed << " tests." << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Raster test failed: " << error.what() << '\n';
        return 1;
    }
}
