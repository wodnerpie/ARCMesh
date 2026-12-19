#include "geometry/bake.h"
#include "geometry/bvh.h"
#include "geometry/camera.h"
#include "geometry/marching_cubes.h"
#include "geometry/metrics.h"
#include "testkit/bake_scene.h"
#include "testkit/sweep_scene.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace arcmesh;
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
                                 ", expected " + std::to_string(expected) + ")");
    }
}

[[nodiscard]] double luminanceOf(const float* rgb)
{
    return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
}

[[nodiscard]] Vec3 wallpaperAt(const Vec3& point, double frequency)
{
    return wallpaper(point, frequency);
}

[[nodiscard]] double colourDistance(const Vec3& a, const Vec3& b)
{
    return std::max(std::fabs(a.x - b.x), std::max(std::fabs(a.y - b.y), std::fabs(a.z - b.z)));
}

// ---------------------------------------------------------------------------
// BVH

// A unit square split into two triangles: exact hit parameters, a clean miss,
// the open interval at t = 0, and a build that repeats node for node.
void testBvhKnownTriangles()
{
    const std::vector<Vec3> positions{{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0},
                                      {1.0, 1.0, 0.0}};
    const std::vector<std::array<std::uint32_t, 3>> triangles{{0, 1, 2}, {1, 3, 2}};
    TriangleBvh bvh;
    bvh.build(positions, triangles);
    require(bvh.triangleCount() == 2, "Both triangles are in the tree.");
    require(!bvh.empty(), "The tree must not be empty.");

    const RayHit first = bvh.firstHit({0.25, 0.25, 2.0}, {0.0, 0.0, -1.0}, 0.0, 10.0);
    require(first.hit, "The ray must hit the first triangle.");
    require(first.triangle == 0, "The nearest triangle must be the first one.");
    requireNear(first.t, 2.0, 1e-12, "Exact hit distance.");
    requireNear(first.u, 0.25, 1e-12, "Exact barycentric of (b - a).");
    requireNear(first.v, 0.25, 1e-12, "Exact barycentric of (c - a).");

    const RayHit second = bvh.firstHit({0.75, 0.75, 2.0}, {0.0, 0.0, -1.0}, 0.0, 10.0);
    require(second.hit, "The ray must hit the second triangle.");
    require(second.triangle == 1, "The nearest triangle must be the second one.");
    requireNear(second.t, 2.0, 1e-12, "Exact hit distance on the second triangle.");
    requireNear(second.u, 0.5, 1e-12, "Exact second barycentric of (b - a).");
    requireNear(second.v, 0.25, 1e-12, "Exact second barycentric of (c - a).");

    require(!bvh.firstHit({2.0, 2.0, 2.0}, {0.0, 0.0, -1.0}, 0.0, 10.0).hit,
            "A ray outside both triangles must miss.");
    require(!bvh.anyHit({2.0, 2.0, 2.0}, {0.0, 0.0, -1.0}, 0.0, 10.0),
            "Any-hit must agree with the closest hit on a clean miss.");

    // The sample sits on its own triangle: a hit at t = 0 is outside the open
    // interval, and asking for it explicitly (tMin < 0) does report it.
    require(!bvh.anyHit({0.25, 0.25, 0.0}, {0.0, 0.0, -1.0}, 0.0, 10.0),
            "The open interval must exclude the t = 0 self-hit.");
    require(bvh.anyHit({0.25, 0.25, 0.0}, {0.0, 0.0, -1.0}, -1.0, 10.0),
            "A negative lower bound must still see the t = 0 hit.");
    require(!bvh.anyHitExcept({0.25, 0.25, 0.0}, {0.0, 0.0, -1.0}, -1.0, 10.0, 0),
            "The triangle the sample sits on must be excludable by index.");
    require(bvh.anyHitExcept({0.25, 0.25, 0.0}, {0.0, 0.0, -1.0}, -1.0, 10.0, 1),
            "Excluding another triangle must not remove the hit.");

    TriangleBvh repeated;
    repeated.build(positions, triangles);
    require(repeated.nodeCount() == bvh.nodeCount(), "Two builds must agree on the node count.");
    for (int step = 0; step < 32; ++step) {
        const double x = 0.05 + 0.03 * static_cast<double>(step);
        const Vec3 origin{x, 1.0 - x, 2.0};
        const Vec3 direction{0.0, 0.0, -1.0};
        const RayHit a = bvh.firstHit(origin, direction, 0.0, 10.0);
        const RayHit b = repeated.firstHit(origin, direction, 0.0, 10.0);
        require(a.hit == b.hit && a.triangle == b.triangle && a.t == b.t,
                "Two builds must produce identical hits.");
    }
    std::cout << "  nodes " << bvh.nodeCount() << ", triangles " << bvh.triangleCount()
              << ", hit t " << first.t << ", barycentrics " << first.u << '/' << first.v
              << '\n';
}

// Independent nearest-hit reference: plane intersection then a barycentric
// inside test, no acceleration structure.
[[nodiscard]] RayHit bruteForceHit(const Mesh& mesh, const Vec3& origin, const Vec3& direction,
                                   double tMin, double tMax)
{
    RayHit best;
    double bestT = tMax;
    for (std::size_t index = 0; index < mesh.triangles.size(); ++index) {
        const auto& triangle = mesh.triangles[index];
        const Vec3& a = mesh.vertices[triangle[0]].position;
        const Vec3& b = mesh.vertices[triangle[1]].position;
        const Vec3& c = mesh.vertices[triangle[2]].position;
        const Vec3 normal = cross(b - a, c - a);
        const double denominator = dot(direction, normal);
        if (denominator == 0.0) {
            continue;
        }
        const double t = dot(a - origin, normal) / denominator;
        if (!(t > tMin && t < bestT)) {
            continue;
        }
        const Vec3 point = origin + direction * t;
        const Vec3 v0 = b - a;
        const Vec3 v1 = c - a;
        const Vec3 v2 = point - a;
        const double d00 = dot(v0, v0);
        const double d01 = dot(v0, v1);
        const double d11 = dot(v1, v1);
        const double d20 = dot(v2, v0);
        const double d21 = dot(v2, v1);
        const double determinant = d00 * d11 - d01 * d01;
        if (!(determinant > 0.0)) {
            continue;
        }
        const double baryB = (d11 * d20 - d01 * d21) / determinant;
        const double baryC = (d00 * d21 - d01 * d20) / determinant;
        constexpr double tolerance = -1e-12;
        if (baryB < tolerance || baryC < tolerance || baryB + baryC > 1.0 - tolerance) {
            continue;
        }
        best.hit = true;
        best.t = t;
        best.triangle = static_cast<std::uint32_t>(index);
        bestT = t;
    }
    return best;
}

// The tree must return exactly the nearest triangle a linear scan returns.
void testBvhAgreesWithBruteForce()
{
    const Mesh mesh = wavySheet(40, 40, 2.0, 0.35);
    TriangleBvh bvh;
    bvh.build(mesh);
    require(bvh.triangleCount() == 3200, "The sheet must have 3200 triangles.");
    require(bvh.nodeCount() < bvh.triangleCount(), "The tree must actually branch.");

    Lcg lcg(0x5eed0220ULL);
    std::size_t hits = 0;
    double worst = 0.0;
    for (int step = 0; step < 400; ++step) {
        Vec3 origin;
        Vec3 direction;
        if (step % 2 == 0) {
            // Aim at a triangle centroid: an interior point, so the ray has one
            // unambiguous nearest hit and the comparison is about the traversal,
            // not about which of six triangles sharing a vertex counts as first.
            origin = {lcg.range(-2.0, 2.0), lcg.range(-2.0, 2.0), lcg.range(-2.0, 2.0)};
            const std::size_t target = static_cast<std::size_t>(
                lcg.next() * static_cast<double>(mesh.triangles.size()));
            const auto& triangle = mesh.triangles[std::min(target, mesh.triangles.size() - 1)];
            const Vec3 centroid = (mesh.vertices[triangle[0]].position +
                                   mesh.vertices[triangle[1]].position +
                                   mesh.vertices[triangle[2]].position) /
                                  3.0;
            direction = normalized(centroid - origin);
        } else {
            origin = {lcg.range(-3.0, 3.0), lcg.range(-3.0, 3.0), lcg.range(-3.0, 3.0)};
            direction = normalized({lcg.range(-1.0, 1.0), lcg.range(-1.0, 1.0),
                                    lcg.range(-1.0, 1.0)});
        }
        const RayHit accelerated = bvh.firstHit(origin, direction, 0.0, 1e9);
        const RayHit reference = bruteForceHit(mesh, origin, direction, 0.0, 1e9);
        require(accelerated.hit == reference.hit,
                "The tree and the linear scan must agree on whether the ray hits.");
        if (!accelerated.hit) {
            continue;
        }
        require(accelerated.triangle == reference.triangle,
                "The tree and the linear scan must report the same nearest triangle.");
        requireNear(accelerated.t, reference.t, 1e-9,
                    "The tree and the linear scan must agree on the hit distance.");
        worst = std::max(worst, std::fabs(accelerated.t - reference.t));
        ++hits;
    }
    require(hits > 150, "Most rays of this set must hit, or the comparison is empty.");
    std::cout << "  rays 400, hits " << hits << ", nodes " << bvh.nodeCount()
              << ", worst |dt| " << worst << '\n';
}

// ---------------------------------------------------------------------------
// Visibility

// Frustum, camera plane, incidence cosine and depth-map occlusion, each with the
// reason the enum is supposed to report.
void testVisibilityReasons()
{
    const auto scene = makeAlignedPlane({});
    std::vector<BakeSourceView> views{{scene.camera, &scene.pyramid, scene.depth.data()}};
    const BakeOptions options;
    // The first texel sits almost on the optical axis, so the direction to the
    // camera is within a degree of (0, 0, -1) and the incidence cosine of a
    // normal tilted about x is its z component.
    const Vec3 point = alignedTexelPoint(scene, 0, 0);
    require(testVisibility(views[0], point, {0.0, 0.0, -1.0}, options) == Visibility::visible,
            "A front-facing sample inside the frustum and at the depth map must be visible.");

    // Incidence cosine: 80 degrees from the view direction is above the default
    // floor of 0.15, 82 degrees is below it.
    const double visibleAngle = 80.0 * 3.14159265358979323846 / 180.0;
    const double rejectedAngle = 82.0 * 3.14159265358979323846 / 180.0;
    require(testVisibility(views[0], point,
                           {std::sin(visibleAngle), 0.0, -std::cos(visibleAngle)}, options) ==
                Visibility::visible,
            "A sample just above the incidence floor must be visible.");
    require(testVisibility(views[0], point,
                           {std::sin(rejectedAngle), 0.0, -std::cos(rejectedAngle)}, options) ==
                Visibility::backface,
            "A sample just below the incidence floor must be rejected as a backface.");
    require(testVisibility(views[0], point, {0.0, 0.0, 1.0}, options) == Visibility::backface,
            "A normal pointing away from the camera must be rejected as a backface.");

    // Outside the image rectangle, and behind the camera plane.
    require(testVisibility(views[0], {20.0, 0.0, 2.0}, {0.0, 0.0, -1.0}, options) ==
                Visibility::outsideFrustum,
            "A sample far outside the image must be rejected by the frustum.");
    Camera behind = scene.camera;
    behind.worldToCamera.translation = {0.0, 0.0, -4.0};
    std::vector<BakeSourceView> behindViews{{behind, &scene.pyramid, nullptr}};
    require(testVisibility(behindViews[0], point, {0.0, 0.0, -1.0}, options) ==
                Visibility::behindCamera,
            "A sample behind the camera must be reported as behind the camera.");

    // The depth map sees the rod in front of the sample.
    const auto rodScene = makeAlignedPlane(
        [] {
            AlignedPlaneSetup setup;
            setup.extraSurfaces.push_back(analyticSlab(1.5, 0.25, 0.75));
            return setup;
        }());
    std::vector<BakeSourceView> rodViews{{rodScene.camera, &rodScene.pyramid,
                                          rodScene.depth.data()}};
    const Vec3 occluded = alignedTexelPoint(rodScene, 40, 32);
    require(testVisibility(rodViews[0], occluded, {0.0, 0.0, -1.0}, options) ==
                Visibility::occludedByDepth,
            "A sample behind the analytic rod must be rejected by the depth map.");
    const Vec3 clear = alignedTexelPoint(rodScene, 4, 32);
    require(testVisibility(rodViews[0], clear, {0.0, 0.0, -1.0}, options) == Visibility::visible,
            "A sample away from the rod must stay visible.");

    // Nothing in the way for the mesh ray either; then the mesh itself occludes.
    VisibilityContext context;
    context.mesh = nullptr;
    require(testVisibility(rodViews[0], clear, {0.0, 0.0, -1.0}, options, &context) ==
                Visibility::visible,
            "A disabled mesh test must not reject.");
    std::cout << "  incidence cosines " << std::cos(visibleAngle) << " visible, "
              << std::cos(rejectedAngle) << " rejected\n";
}

// ---------------------------------------------------------------------------
// Bake

// A front-facing plane one texel per source pixel: every texel must carry the
// analytic colour of its own surface point.
void testPlaneExactColour()
{
    AlignedPlaneSetup setup;
    const auto scene = makeAlignedPlane(setup);
    std::vector<BakeSourceView> views{{scene.camera, &scene.pyramid, scene.depth.data()}};
    BakeStats stats;
    const Texture texture = bakeTexture(scene.mesh, scene.layout, views.data(), views.size(), {},
                                       &stats);

    require(stats.texels == 4096, "A 64 by 64 atlas has 4096 texels.");
    std::cout << "  valid " << stats.validTexels << ", noView " << stats.noViewTexels
              << ", frustum " << stats.rejectedFrustum << ", behind "
              << stats.rejectedBehindCamera << ", backface " << stats.rejectedBackface
              << ", occluded " << stats.rejectedOccluded << ", disagreement "
              << stats.rejectedDisagreement << ", gutter " << stats.gutterTexels << '\n';
    require(stats.validTexels == 4096, "Every texel of a visible plane must be observed.");
    require(stats.noViewTexels == 0, "No texel may lack a view here.");
    require(stats.rejectedFrustum == 0 && stats.rejectedBehindCamera == 0 &&
                stats.rejectedBackface == 0 && stats.rejectedOccluded == 0 &&
                stats.rejectedDisagreement == 0,
            "A front-facing, unoccluded plane must not reject anything.");
    require(stats.gutterTexels == 0, "A chart that fills its rectangle leaves no gutter.");
    requireNear(stats.meanSampleCount, 1.0, 1e-12, "One view per texel.");
    requireNear(stats.meanTexelFootprint, 1.0, 1e-6, "One source pixel per texel.");

    double worst = 0.0;
    for (std::uint32_t y = 0; y < 64; ++y) {
        for (std::uint32_t x = 0; x < 64; ++x) {
            const std::size_t index = texture.index(x, y);
            require(texture.valid[index] == 1, "Every texel must be valid.");
            require(texture.gutter[index] == 0, "No texel may be marked as gutter.");
            require(texture.sampleCount[index] == 1, "Exactly one view contributes.");
            require(texture.sourceView[index] == 0, "The only view is view 0.");
            const Vec3 expected = wallpaperAt(alignedTexelPoint(scene, x, y), setup.frequency);
            const Vec3 actual{texture.pixel(x, y)[0], texture.pixel(x, y)[1],
                              texture.pixel(x, y)[2]};
            worst = std::max(worst, colourDistance(actual, expected));
        }
    }
    require(worst <= 1e-6, "Texel colours must equal the analytic colour of their surface point.");
    std::cout << "  valid " << stats.validTexels << ", worst colour error " << worst
              << ", mean footprint " << stats.meanTexelFootprint << '\n';
}

// The same plane with normals pointing away from the camera: the incidence test
// must refuse every texel of that view.
void testBackFaceRejected()
{
    AlignedPlaneSetup setup;
    setup.normal = {0.0, 0.0, 1.0};
    const auto scene = makeAlignedPlane(setup);
    std::vector<BakeSourceView> views{{scene.camera, &scene.pyramid, scene.depth.data()}};
    BakeStats stats;
    const Texture texture = bakeTexture(scene.mesh, scene.layout, views.data(), views.size(), {},
                                       &stats);
    require(stats.rejectedBackface == 4096, "Every texel of a one-sided plane must be a backface.");
    require(stats.validTexels == 0, "No texel may be observed through a backface.");
    require(stats.noViewTexels == 4096, "Unobserved texels are counted, not filled.");
    require(stats.gutterTexels == 0, "A texel inside a chart is never padding.");
    for (std::size_t index = 0; index < texture.valid.size(); ++index) {
        require(texture.valid[index] == 0 && texture.gutter[index] == 0,
                "Nothing may be invented where no view was accepted.");
        require(texture.sampleCount[index] == 0 && texture.sourceView[index] == -1,
                "An unobserved texel carries no sample.");
        require(texture.rgb[index * 3 + 0] == 0.0f && texture.rgb[index * 3 + 1] == 0.0f &&
                    texture.rgb[index * 3 + 2] == 0.0f,
                "An unobserved texel stays black.");
    }
    std::cout << "  rejected backface " << stats.rejectedBackface << ", valid "
              << stats.validTexels << '\n';
}

// Every vertex normal zero: the blended normal is exactly zero on every
// texel. The bake falls back to the triangle's geometric normal and paints;
// the evaluator must apply the same fallback or it re-tests the chosen view
// against a zero vector and counts every painted texel as backface leakage.
// The grid winding is flipped so the geometric normal faces the camera.
void testZeroNormalFallbackAgreement()
{
    AlignedPlaneSetup setup;
    auto scene = makeAlignedPlane(setup);
    for (auto& vertex : scene.mesh.vertices) {
        vertex.normal = Vec3{};
    }
    // The bake reads world corners through the atlas slots, so flip the slot
    // corner order (world and UV together) to face the geometric normal at
    // the camera.
    for (auto& triangle : scene.layout.triangles) {
        std::swap(triangle[1], triangle[2]);
    }
    std::vector<BakeSourceView> views{{scene.camera, &scene.pyramid, scene.depth.data()}};
    BakeStats stats;
    const Texture texture = bakeTexture(scene.mesh, scene.layout, views.data(), views.size(), {},
                                        &stats);
    require(stats.validTexels == 4096,
            "The bake's geometric fallback must paint the whole plane, valid " +
                std::to_string(stats.validTexels));
    const TextureMetrics metrics =
        evaluateTexture(scene.mesh, scene.layout, texture, views.data(), views.size(), nullptr, 0);
    require(metrics.observedTexels == 4096, "Every painted texel is observed.");
    require(metrics.leakedTexels == 0,
            "The evaluator must use the bake's geometric fallback at an exactly-zero blend, "
            "leaked " +
                std::to_string(metrics.leakedTexels));
    std::cout << "  zero-normal valid " << stats.validTexels << ", leaked "
              << metrics.leakedTexels << '\n';
}

// A camera looking away from the plane: everything is behind its camera plane.
void testBehindCameraRejected()
{
    const Camera camera = testCamera(0, 0.0, 4.0, 128, 128, 130.0, 64.0, 64.0);
    Mesh mesh;
    auto patch = appendPlaneGrid(mesh, 2, 2, -1.0, 1.0, -1.0, 1.0, 2.0, {0.0, 0.0, -1.0});
    setPatchArea(patch, 0, 0, 32, 32, 0.0, 0.0, 32.0, 32.0);
    const AtlasLayout layout = buildPatchLayout({patch}, 32, 32, 4);
    const std::vector<float> black(static_cast<std::size_t>(128) * 128 * 3, 0.0f);
    const Pyramid pyramid = makePyramid(black, 128, 128);
    const std::vector<BakeSourceView> views{{camera, &pyramid, nullptr}};

    const BakeOptions options;
    require(testVisibility(views[0], {0.0, 0.0, 2.0}, {0.0, 0.0, -1.0}, options) ==
                Visibility::behindCamera,
            "A surface behind the camera must be reported as behind the camera.");

    BakeStats stats;
    const Texture texture = bakeTexture(mesh, layout, views.data(), views.size(), {}, &stats);
    require(stats.rejectedBehindCamera == 32 * 32,
            "Every texel must be rejected by the camera plane.");
    require(stats.validTexels == 0 && stats.noViewTexels == 32 * 32,
            "Nothing behind the camera may be observed.");
    for (std::size_t index = 0; index < texture.valid.size(); ++index) {
        require(texture.valid[index] == 0, "No texel may be valid.");
    }
    std::cout << "  rejected behind camera " << stats.rejectedBehindCamera << '\n';
}

// A plane that only partly fits in the image: the texels whose centres project
// past the last column must be rejected by the frustum, and the count must match
// the analytic split.
void testFrustumEdge()
{
    AlignedPlaneSetup setup;
    setup.uStart = 200.5; // half-integer: no texel centre sits on the image edge
    const auto scene = makeAlignedPlane(setup);
    std::vector<BakeSourceView> views{{scene.camera, &scene.pyramid, scene.depth.data()}};
    BakeStats stats;
    const Texture texture = bakeTexture(scene.mesh, scene.layout, views.data(), views.size(), {},
                                       &stats);

    // Texel column i projects to pixel 200.5 + i; the inclusive image extent ends
    // at 255, so columns 0..54 are inside and 55..63 are not.
    const std::size_t insideColumns = 55;
    const std::size_t outsideColumns = 64 - insideColumns;
    require(stats.rejectedFrustum == outsideColumns * 64,
            "Only the columns past the image edge may be rejected by the frustum.");
    require(stats.validTexels == insideColumns * 64, "The remaining columns must be observed.");
    require(stats.noViewTexels == outsideColumns * 64,
            "Rejected texels are counted, not filled.");
    require(stats.gutterTexels == 0, "A texel covered by a chart triangle is never padding.");
    require(texture.valid[texture.index(54, 30)] == 1,
            "The last column inside the image must be observed.");
    require(texture.valid[texture.index(55, 30)] == 0,
            "The first column outside the image must not be observed.");
    std::cout << "  rejected frustum " << stats.rejectedFrustum << ", valid " << stats.validTexels
              << ", boundary columns 54/55 valid " << static_cast<int>(texture.valid[texture.index(54, 30)])
              << '/' << static_cast<int>(texture.valid[texture.index(55, 30)]) << '\n';
}

// A rod in front of the plane, present only in the depth map: exactly the texels
// whose depth window is covered by the rod may be rejected.
void testDepthMapOcclusion()
{
    AlignedPlaneSetup setup;
    const Camera probe = testCamera(0, 0.0, 0.0, 256, 256, 130.0, 128.0, 128.0);
    // The rod covers source pixel columns 150..190 at its own depth of 1.5.
    const double rodMin = pixelToWorldAtDepth(probe, 150.0, 1.5);
    const double rodMax = pixelToWorldAtDepth(probe, 190.0, 1.5);
    setup.extraSurfaces.push_back(analyticSlab(1.5, rodMin, rodMax));
    const auto scene = makeAlignedPlane(setup);
    std::vector<BakeSourceView> views{{scene.camera, &scene.pyramid, scene.depth.data()}};
    BakeStats stats;
    const Texture texture = bakeTexture(scene.mesh, scene.layout, views.data(), views.size(), {},
                                       &stats);

    // Texel column i projects to pixel 129 + i. A texel is rejected when every
    // depth within the 1.5 pixel transverse slack is the rod, which is columns
    // 151..189: the columns next to the rod still see the plane one pixel away.
    const std::size_t occludedColumns = 39;
    const std::size_t expectedRejected = occludedColumns * 64;
    require(stats.rejectedOccluded == expectedRejected,
            "The occluded columns must be exactly the columns the rod covers.");
    require(stats.validTexels == 4096 - expectedRejected, "The rest of the plane stays observed.");
    require(stats.noViewTexels == expectedRejected,
            "Every occluded texel is unobserved, never invented.");
    require(stats.rejectedFrustum == 0 && stats.rejectedBackface == 0,
            "Only occlusion may reject here.");
    require(texture.valid[texture.index(10, 30)] == 1, "A texel left of the rod must be valid.");
    require(texture.valid[texture.index(40, 30)] == 0, "A texel behind the rod must be invalid.");
    require(texture.valid[texture.index(62, 30)] == 1, "A texel right of the rod must be valid.");
    std::cout << "  rod columns 150..190, rejected occluded " << stats.rejectedOccluded
              << " (expected " << expectedRejected << "), valid " << stats.validTexels << '\n';
}

// The same rod, now as mesh geometry with a depth map that never saw it: only
// the ray test can find the occluder.
void testMeshRayOcclusion()
{
    AlignedPlaneSetup setup;
    auto scene = makeAlignedPlane(setup);

    // Occluder at z = 1.5 spanning the ray crossings of texel columns 22..60.
    const double scale = 1.5 / 130.0;
    const double rodMin = 22.5 * scale;
    const double rodMax = 61.5 * scale;
    const Vec3 rodNormal{0.0, 0.0, -1.0};
    appendQuad(scene.mesh, {rodMin, -1.6, 1.5}, {rodMax, -1.6, 1.5}, {rodMax, 1.6, 1.5},
               {rodMin, 1.6, 1.5}, rodNormal);

    std::vector<BakeSourceView> views{{scene.camera, &scene.pyramid, scene.depth.data()}};
    BakeStats stats;
    const Texture texture = bakeTexture(scene.mesh, scene.layout, views.data(), views.size(), {},
                                       &stats);
    const std::size_t occludedColumns = 39;
    require(stats.rejectedOccluded == occludedColumns * 64,
            "The mesh ray must reject exactly the texels hidden behind the rod.");
    require(stats.validTexels == 4096 - occludedColumns * 64,
            "The rest of the plane must stay observed.");
    require(texture.valid[texture.index(40, 30)] == 0,
            "A texel behind the mesh rod must be invalid.");
    require(texture.valid[texture.index(21, 30)] == 1 && texture.valid[texture.index(61, 30)] == 1,
            "The texels just outside the rod must stay valid.");

    // Control: the same bake without the rod in the mesh observes everything, so
    // the rejections above come from the ray test and not from the depth map.
    const auto control = makeAlignedPlane(setup);
    std::vector<BakeSourceView> controlViews{{control.camera, &control.pyramid,
                                              control.depth.data()}};
    BakeStats controlStats;
    const Texture controlTexture = bakeTexture(control.mesh, control.layout, controlViews.data(),
                                               controlViews.size(), {}, &controlStats);
    require(controlStats.validTexels == 4096 && controlStats.rejectedOccluded == 0,
            "Without the occluder every texel must be observed.");
    (void)controlTexture;
    std::cout << "  rejected occluded " << stats.rejectedOccluded << ", control valid "
              << controlStats.validTexels << '\n';
}

// ---------------------------------------------------------------------------
// Seam levelling and gutter

struct SeamScene {
    Mesh mesh;
    AtlasLayout layout;
    std::vector<float> image0;
    std::vector<float> image1;
    std::vector<SweepPixel> depth0;
    std::vector<SweepPixel> depth1;
    Pyramid pyramid0;
    Pyramid pyramid1;
    Camera camera0;
    Camera camera1;
};

// Two charts side by side on one plane, each seen by one camera only, with the
// second camera's exposure scaled down. The seam pairs therefore disagree by
// that exposure factor until the chart gains are fitted.
[[nodiscard]] SeamScene makeSeamScene()
{
    SeamScene scene;
    constexpr std::uint32_t width = 160;
    constexpr std::uint32_t height = 320;
    // The frustum edge of each camera falls just past the seam at x = 0, so each
    // chart is outside the other view while the texel next to the seam still has
    // room inside its own image. A texel covers 0.0095 world units, which is 1.9
    // source pixels at this focal length: coarse enough to exercise level choice
    // and fine enough that the seam column samples inside the image.
    constexpr double focal = 400.0;
    constexpr double texelSize = 0.0095;
    constexpr double extentX = 56.0 * texelSize;
    constexpr double extentY = 24.0 * texelSize;
    (void)appendPlaneGrid(scene.mesh, 16, 12, -extentX, extentX, -extentY, extentY, 2.0,
                          {0.0, 0.0, -1.0});
    SeamChartSetup setup;
    setup.x0 = -extentX;
    setup.x1 = extentX;
    setup.y0 = -extentY;
    setup.y1 = extentY;
    setup.width = 128;
    setup.height = 128;
    setup.leftX = 4;
    setup.rightX = 68;
    setup.rectY = 4;
    setup.rectWidth = 56;
    setup.rectHeight = 48;
    scene.layout = buildSeamLayout(scene.mesh, 0.0, setup);

    const std::vector<Surface> surfaces{analyticSlab(2.0, -extentX, extentX)};
    scene.camera0 = testCamera(0, -0.395, 0.0, width, height, focal, 80.0, 160.0);
    scene.camera1 = testCamera(1, 0.4, 0.0, width, height, focal, 80.0, 160.0);
    scene.image0 = renderSurfaces(scene.camera0, surfaces, 6.0);
    scene.image1 = renderSurfaces(scene.camera1, surfaces, 6.0);
    scene.depth0 = analyticDepthMap(scene.camera0, surfaces);
    scene.depth1 = analyticDepthMap(scene.camera1, surfaces);
    scene.pyramid0 = makePyramid(scene.image0, width, height);
    scene.pyramid1 = makePyramid(scene.image1, width, height);
    return scene;
}

[[nodiscard]] double meanChartLuminance(const Texture& texture, std::uint32_t rectX,
                                        std::uint32_t rectY, std::uint32_t rectWidth,
                                        std::uint32_t rectHeight)
{
    double sum = 0.0;
    std::size_t count = 0;
    for (std::uint32_t y = rectY; y < rectY + rectHeight; ++y) {
        for (std::uint32_t x = rectX; x < rectX + rectWidth; ++x) {
            const std::size_t index = texture.index(x, y);
            if (texture.valid[index] == 0) {
                continue;
            }
            sum += luminanceOf(texture.rgb.data() + index * 3);
            ++count;
        }
    }
    require(count > 0, "A chart with no observed texel cannot be averaged.");
    return sum / static_cast<double>(count);
}

void testSeamLevelling()
{
    const auto scene = makeSeamScene();
    const std::vector<BakeSourceView> views{{scene.camera0, &scene.pyramid0,
                                             scene.depth0.data(), nullptr, 1.0},
                                            {scene.camera1, &scene.pyramid1,
                                             scene.depth1.data(), nullptr, 0.6}};
    std::vector<BakeSourceView> mutableViews = views;

    BakeOptions plain;
    plain.levelSeams = false;
    BakeStats plainStats;
    const Texture plainTexture =
        bakeTexture(scene.mesh, scene.layout, mutableViews.data(), mutableViews.size(), plain,
                    &plainStats);

    BakeOptions levelled;
    levelled.levelSeams = true;
    BakeStats levelledStats;
    const Texture levelledTexture = bakeTexture(scene.mesh, scene.layout, mutableViews.data(),
                                                mutableViews.size(), levelled, &levelledStats);

    std::cout << "  plain valid " << plainStats.validTexels << ", frustum "
              << plainStats.rejectedFrustum << ", backface " << plainStats.rejectedBackface
              << ", occluded " << plainStats.rejectedOccluded << ", noView "
              << plainStats.noViewTexels << ", before " << plainStats.seamColourErrorBefore
              << ", after " << plainStats.seamColourError << '\n';
    require(plainStats.validTexels == 2 * 56 * 48, "Both charts must be fully observed.");
    // Each chart is outside the other camera's frustum, which is what gives each
    // chart exactly one view and therefore its own exposure. The camera centres
    // are slightly asymmetric because a pixel-centre projection ends half a pixel
    // before the geometric edge of the frustum.
    require(plainStats.rejectedFrustum == 2 * 56 * 48,
            "Each texel must be outside the other chart's camera.");
    require(plainStats.rejectedBackface == 0, "No texel may be backfacing here.");
    requireNear(plainStats.seamColourError, plainStats.seamColourErrorBefore, 1e-12,
                "Without levelling the seam error cannot change.");

    requireNear(levelledStats.seamColourErrorBefore, plainStats.seamColourErrorBefore, 1e-12,
                "The seam error before levelling must not depend on whether levelling runs.");
    require(levelledStats.seamColourError < 0.4 * levelledStats.seamColourErrorBefore,
            "Levelling must cut the seam error substantially.");

    const double plainLeft = meanChartLuminance(plainTexture, 4, 4, 56, 48);
    const double plainRight = meanChartLuminance(plainTexture, 68, 4, 56, 48);
    const double levelledLeft = meanChartLuminance(levelledTexture, 4, 4, 56, 48);
    const double levelledRight = meanChartLuminance(levelledTexture, 68, 4, 56, 48);
    const double plainRatio = plainRight / plainLeft;
    const double levelledRatio = levelledRight / levelledLeft;
    std::cout << "  chart luminance " << plainLeft << '/' << plainRight << " -> "
              << levelledLeft << '/' << levelledRight << " (ratio " << plainRatio << " -> "
              << levelledRatio << ")\n";
    require(plainRatio < 0.75,
            "Before levelling the second chart must be darker by about its exposure.");
    // Levelling removes the exposure factor and nothing else: the ratio of the
    // two charts is the ratio of the albedo they see, divided by the exposure
    // before levelling and by nothing after it.
    requireNear(levelledRatio / plainRatio, 1.0 / 0.6, 0.02,
                "Levelling must remove exactly the exposure difference between the charts.");

    std::cout << "  seam error before " << levelledStats.seamColourErrorBefore << ", after "
              << levelledStats.seamColourError << ", chart ratio " << plainRatio
              << " -> " << levelledRatio << '\n';
}

struct GutterScene {
    Mesh mesh;
    AtlasLayout layout;
    std::vector<float> image;
    std::vector<SweepPixel> depth;
    Pyramid pyramid;
    Camera camera;
};

// Texel areas the two patches of the gutter scene cover, by construction: the
// left patch fills its rectangle up to the boundary, the right patch sits inside
// its own rectangle with padding around it.
[[nodiscard]] int chartOfGutterTexel(std::uint32_t x, std::uint32_t y)
{
    if (x >= 16 && x < 52 && y >= 16 && y < 52) {
        return 0;
    }
    if (x >= 56 && x < 80 && y >= 12 && y < 40) {
        return 1;
    }
    return -1;
}

// Two patches whose chart rectangles touch: the left chart's valid texels stop
// one column before the right chart's rectangle, so a fill that ignored chart
// ownership would copy across the boundary.
[[nodiscard]] GutterScene makeGutterScene()
{
    GutterScene scene;
    constexpr std::uint32_t size = 96;
    auto left = appendPlaneGrid(scene.mesh, 4, 4, -0.6, -0.1, -0.3, 0.3, 2.0, {0.0, 0.0, -1.0});
    setPatchArea(left, 8, 8, 44, 44, 16.0, 16.0, 52.0, 52.0);
    auto right = appendPlaneGrid(scene.mesh, 3, 3, 1.0, 1.4, 0.0, 0.3, 2.0, {0.0, 0.0, -1.0});
    setPatchArea(right, 52, 8, 36, 36, 56.0, 12.0, 80.0, 40.0);
    scene.layout = buildPatchLayout({left, right}, size, size, 4);
    scene.camera = testCamera(0, 0.0, 0.0, 256, 256, 130.0, 128.0, 128.0);
    const std::vector<Surface> surfaces{analyticSlab(2.0, -2.0, 2.0)};
    scene.image = renderSurfaces(scene.camera, surfaces, 6.0);
    scene.depth = analyticDepthMap(scene.camera, surfaces);
    scene.pyramid = makePyramid(scene.image, scene.camera.width, scene.camera.height);
    return scene;
}

void testGutter()
{
    const auto scene = makeGutterScene();
    std::vector<BakeSourceView> views{{scene.camera, &scene.pyramid, scene.depth.data()}};
    BakeStats stats;
    const Texture texture = bakeTexture(scene.mesh, scene.layout, views.data(), views.size(), {},
                                       &stats);
    require(stats.validTexels == 36 * 36 + 24 * 28, "Both patches must be fully observed.");
    require(stats.gutterTexels > 0, "A chart with padding must produce gutter texels.");

    std::size_t gutterCount = 0;
    std::size_t crossingViolations = 0;
    std::size_t unmatched = 0;
    for (std::uint32_t y = 0; y < 96; ++y) {
        for (std::uint32_t x = 0; x < 96; ++x) {
            const std::size_t index = texture.index(x, y);
            if (texture.gutter[index] == 0) {
                continue;
            }
            ++gutterCount;
            require(texture.valid[index] == 0, "A gutter texel is never an observed texel.");
            require(texture.sampleCount[index] == 0 && texture.sourceView[index] == -1,
                    "A gutter texel carries no sample.");
            bool covered = false;
            (void)texelWorldPoint(scene.mesh, scene.layout, x, y, covered);
            require(!covered, "A gutter texel must lie outside every chart triangle.");

            // Ownership, recomputed from the rectangles: the nearest chart, ties
            // to the lower index.
            std::size_t owner = scene.layout.charts.size();
            double bestDistance = std::numeric_limits<double>::infinity();
            for (std::size_t chart = 0; chart < scene.layout.charts.size(); ++chart) {
                const double distance =
                    chartRectDistance(scene.layout.charts[chart], x, y);
                if (distance < bestDistance) {
                    bestDistance = distance;
                    owner = chart;
                }
            }
            if (owner >= scene.layout.charts.size() ||
                bestDistance > 4.0 + 1e-12) {
                ++crossingViolations;
                continue;
            }
            // The colour must be a bit-exact copy of a valid texel of the owner
            // chart within the dilation radius.
            bool matched = false;
            for (std::int64_t ny = std::max<std::int64_t>(static_cast<std::int64_t>(y) - 4, 0);
                 ny <= std::min<std::int64_t>(static_cast<std::int64_t>(y) + 4, 95) && !matched;
                 ++ny) {
                for (std::int64_t nx = std::max<std::int64_t>(static_cast<std::int64_t>(x) - 4, 0);
                     nx <= std::min<std::int64_t>(static_cast<std::int64_t>(x) + 4, 95); ++nx) {
                    const std::size_t neighbour =
                        static_cast<std::size_t>(ny) * 96 + static_cast<std::size_t>(nx);
                    if (texture.valid[neighbour] == 0 ||
                        chartOfGutterTexel(static_cast<std::uint32_t>(nx),
                                          static_cast<std::uint32_t>(ny)) !=
                            static_cast<int>(owner)) {
                        continue;
                    }
                    if (std::memcmp(texture.rgb.data() + neighbour * 3,
                                    texture.rgb.data() + index * 3, 3 * sizeof(float)) == 0) {
                        matched = true;
                        break;
                    }
                }
            }
            if (!matched) {
                ++unmatched;
            }
        }
    }
    require(gutterCount == stats.gutterTexels,
            "BakeStats::gutterTexels must count every gutter texel.");
    require(crossingViolations == 0,
            "No gutter texel may lie outside the owner chart's dilation radius.");
    require(unmatched == 0,
            "Every gutter texel must copy a valid texel of its own chart.");
    require(texture.gutter[texture.index(52, 30)] == 1,
            "The first column of the right chart is padding for that chart.");
    require(texture.valid[texture.index(51, 30)] == 1,
            "The left chart's last column must be observed.");
    require(std::memcmp(texture.rgb.data() + texture.index(52, 30) * 3,
                        texture.rgb.data() + texture.index(51, 30) * 3, 3 * sizeof(float)) != 0,
            "Padding must not cross into the neighbouring chart's rectangle.");
    std::cout << "  gutter texels " << gutterCount << ", unmatched " << unmatched
              << ", crossing violations " << crossingViolations << '\n';
}

// ---------------------------------------------------------------------------
// Footprint selection

// A texel covering four by four source pixels must be read from the pyramid
// level reduced by four, with the same bilinear rule.
void testFootprintChoosesCoarseLevel()
{
    AlignedPlaneSetup setup;
    setup.texels = 32;
    setup.stepPixels = 4;
    // Low enough that a four pixel block average is close to the analytic value
    // at the block centre; the level choice is still worth a measurable
    // difference against level zero.
    setup.frequency = 4.0;
    const auto scene = makeAlignedPlane(setup);
    std::vector<BakeSourceView> views{{scene.camera, &scene.pyramid, scene.depth.data()}};
    BakeStats stats;
    const Texture texture = bakeTexture(scene.mesh, scene.layout, views.data(), views.size(), {},
                                       &stats);
    require(stats.validTexels == 32 * 32, "Every texel must be observed.");
    requireNear(stats.meanTexelFootprint, 4.0, 0.05,
                "The recorded footprint must be four source pixels per texel.");

    // Level 2 of a 256 pixel image is the 4:1 reduction; the level coordinate uses
    // the half-pixel convention.
    require(scene.pyramid.levels.size() > 2, "The pyramid must reach the 4:1 level.");
    const auto& level = scene.pyramid.levels[2];
    requireNear(level.scaleX, 4.0, 1e-12, "Level 2 must be the 4:1 reduction.");
    double worstCoarse = 0.0;
    double worstAnalytic = 0.0;
    double coarseVersusFine = 0.0;
    for (std::uint32_t y = 0; y < 32; ++y) {
        for (std::uint32_t x = 0; x < 32; ++x) {
            const double pixelU = 129.0 + 4.0 * static_cast<double>(x);
            const double pixelV = 129.0 + 4.0 * static_cast<double>(y);
            const double levelU = (pixelU + 0.5) / level.scaleX - 0.5;
            const double levelV = (pixelV + 0.5) / level.scaleY - 0.5;
            const Vec3 coarse = sampleLevelReference(level.image, levelU, levelV);
            const Vec3 fine = sampleLevelReference(scene.pyramid.levels[0].image, pixelU, pixelV);
            const Vec3 baked{texture.pixel(x, y)[0], texture.pixel(x, y)[1],
                             texture.pixel(x, y)[2]};
            const Vec3 analytic = wallpaperAt(alignedTexelPoint(scene, x, y), setup.frequency);
            worstCoarse = std::max(worstCoarse, colourDistance(baked, coarse));
            worstAnalytic = std::max(worstAnalytic, colourDistance(baked, analytic));
            coarseVersusFine = std::max(coarseVersusFine, colourDistance(coarse, fine));
        }
    }
    std::cout << "  mean footprint " << stats.meanTexelFootprint << ", level scale "
              << level.scaleX << ", |coarse - level0| " << coarseVersusFine
              << ", worst coarse error " << worstCoarse << ", worst analytic error "
              << worstAnalytic << '\n';
    require(worstCoarse <= 2e-6,
            "The sampled colour must be the bilinear value of the 4:1 level.");
    require(coarseVersusFine > 0.01,
            "The chosen level must be distinguishable from level zero, or the test is empty.");
    require(worstAnalytic < 0.15,
            "A four pixel footprint must still track the analytic texture.");
}

// ---------------------------------------------------------------------------
// Multi-view blending and a curved surface

struct ViewScene {
    Camera camera;
    std::vector<float> image;
    std::vector<SweepPixel> depth;
    Pyramid pyramid;
};

[[nodiscard]] ViewScene makeViewScene(std::uint64_t id, double centreX, double centreZ,
                                      std::uint32_t width, std::uint32_t height, double focal,
                                      double cx, double cy, const std::vector<Surface>& surfaces,
                                      double frequency)
{
    ViewScene view;
    view.camera = testCamera(id, centreX, centreZ, width, height, focal, cx, cy);
    view.image = renderSurfaces(view.camera, surfaces, frequency);
    view.depth = analyticDepthMap(view.camera, surfaces);
    view.pyramid = makePyramid(view.image, width, height);
    return view;
}

// Three calibrated views of the same plane: every texel is consistent in all
// three, so all three must be blended and the result must track the analytic
// colour.
void testThreeViewBlend()
{
    AlignedPlaneSetup setup;
    setup.frequency = 20.0;
    const auto scene = makeAlignedPlane(setup);
    const double x1 = scene.worldX0 + 64.0 * scene.worldStep;
    const std::vector<Surface> surfaces{analyticSlab(2.0, scene.worldX0, x1)};
    ViewScene left = makeViewScene(1, -0.4, 0.0, 256, 256, 130.0, 128.0, 128.0, surfaces, 20.0);
    ViewScene right = makeViewScene(2, 0.4, 0.0, 256, 256, 130.0, 128.0, 128.0, surfaces, 20.0);
    std::vector<BakeSourceView> views{{scene.camera, &scene.pyramid, scene.depth.data()},
                                      {left.camera, &left.pyramid, left.depth.data()},
                                      {right.camera, &right.pyramid, right.depth.data()}};
    BakeStats stats;
    const Texture texture = bakeTexture(scene.mesh, scene.layout, views.data(), views.size(), {},
                                       &stats);
    require(stats.validTexels == 4096, "Every texel must be observed by all three views.");
    require(stats.rejectedDisagreement == 0,
            "Consistent views must not be dropped by the colour filter.");
    requireNear(stats.meanSampleCount, 3.0, 1e-12, "All three views must contribute.");
    require(stats.rejectedFrustum == 0 && stats.rejectedOccluded == 0,
            "No view may be rejected for a front-facing plane.");
    require(stats.meanTexelFootprint > 0.95 && stats.meanTexelFootprint < 1.15,
            "The footprint must stay near one source pixel.");

    double worst = 0.0;
    for (std::uint32_t y = 0; y < 64; ++y) {
        for (std::uint32_t x = 0; x < 64; ++x) {
            const std::size_t index = texture.index(x, y);
            require(texture.sampleCount[index] == 3, "Three views must contribute per texel.");
            const Vec3 analytic = wallpaperAt(alignedTexelPoint(scene, x, y), 20.0);
            const Vec3 baked{texture.pixel(x, y)[0], texture.pixel(x, y)[1],
                             texture.pixel(x, y)[2]};
            worst = std::max(worst, colourDistance(baked, analytic));
        }
    }
    require(worst < 0.02, "A blend of consistent views must stay close to the analytic colour.");
    std::cout << "  mean sample count " << stats.meanSampleCount << ", worst colour error "
              << worst << ", mean footprint " << stats.meanTexelFootprint << '\n';
}

// Curved surface: a sphere cap traced against its own triangles, so the texel's
// world point is a point the view really saw.
void testCurvedSurface()
{
    const Vec3 centre{0.0, 0.0, 2.0};
    const double radius = 1.0;
    const std::uint32_t slices = 24;
    const std::uint32_t stacks = 12;
    Mesh sphere;
    for (std::uint32_t stack = 0; stack <= stacks; ++stack) {
        const double phi = 3.14159265358979323846 * static_cast<double>(stack) /
                           static_cast<double>(stacks);
        for (std::uint32_t slice = 0; slice < slices; ++slice) {
            const double theta = 2.0 * 3.14159265358979323846 *
                                 static_cast<double>(slice) / static_cast<double>(slices);
            const Vec3 direction{std::sin(phi) * std::cos(theta), std::sin(phi) * std::sin(theta),
                                 std::cos(phi)};
            MeshVertex vertex;
            vertex.position = centre + direction * radius;
            vertex.normal = direction;
            vertex.confidence = 1.0f;
            sphere.vertices.push_back(vertex);
        }
    }
    const auto at = [slices](std::uint32_t stack, std::uint32_t slice) {
        return stack * slices + slice % slices;
    };
    const Camera camera = testCamera(0, 0.0, 0.0, 256, 256, 130.0, 128.0, 128.0);
    Mesh cap;
    // The mesh keeps every triangle the view can see at all; the chart keeps only
    // the well-conditioned middle. The mesh therefore extends past the chart, so
    // no chart texel projects onto the silhouette where the traced image has no
    // surface behind it.
    std::vector<std::uint8_t> charted;
    for (std::uint32_t stack = 0; stack < stacks; ++stack) {
        for (std::uint32_t slice = 0; slice < slices; ++slice) {
            const std::uint32_t a = at(stack, slice);
            const std::uint32_t b = at(stack, slice + 1);
            const std::uint32_t c = at(stack + 1, slice);
            const std::uint32_t d = at(stack + 1, slice + 1);
            for (const auto& triangle : {std::array<std::uint32_t, 3>{a, b, d},
                                         std::array<std::uint32_t, 3>{a, d, c}}) {
                if (triangle[0] == triangle[1] || triangle[1] == triangle[2] ||
                    triangle[0] == triangle[2]) {
                    continue;
                }
                const Vec3 centroid =
                    (sphere.vertices[triangle[0]].position + sphere.vertices[triangle[1]].position +
                     sphere.vertices[triangle[2]].position) /
                    3.0;
                const Vec3 outward = normalized(centroid - centre);
                const Vec3 towardsCamera = normalized(camera.worldToCamera.center() - centroid);
                const double incidence = dot(outward, towardsCamera);
                if (incidence < 0.2) {
                    continue;
                }
                cap.triangles.push_back(triangle);
                charted.push_back(incidence > 0.65 ? 1 : 0);
            }
        }
    }
    // Copy only the vertices the kept triangles use, in order.
    std::vector<std::uint32_t> remap(sphere.vertices.size(), 0);
    std::vector<std::uint8_t> used(sphere.vertices.size(), 0);
    for (auto& triangle : cap.triangles) {
        for (std::size_t k = 0; k < 3; ++k) {
            const std::uint32_t source = triangle[k];
            if (used[source] == 0) {
                used[source] = 1;
                remap[source] = static_cast<std::uint32_t>(cap.vertices.size());
                cap.vertices.push_back(sphere.vertices[source]);
            }
            triangle[k] = remap[source];
        }
    }
    require(!cap.triangles.empty(), "The cap must keep some triangles.");

    // One chart: orthographic (x, y) into the middle of a 128 square atlas.
    double minX = std::numeric_limits<double>::infinity();
    double maxX = -std::numeric_limits<double>::infinity();
    double minY = std::numeric_limits<double>::infinity();
    double maxY = -std::numeric_limits<double>::infinity();
    for (const auto& vertex : cap.vertices) {
        minX = std::min(minX, vertex.position.x);
        maxX = std::max(maxX, vertex.position.x);
        minY = std::min(minY, vertex.position.y);
        maxY = std::max(maxY, vertex.position.y);
    }
    constexpr std::uint32_t atlasSize = 192;
    const double margin = 0.05 * static_cast<double>(atlasSize);
    const double span = static_cast<double>(atlasSize) - 2.0 * margin;
    AtlasLayout layout;
    layout.width = atlasSize;
    layout.height = atlasSize;
    layout.gutter = 4;
    for (std::size_t index = 0; index < cap.vertices.size(); ++index) {
        AtlasVertex vertex;
        vertex.sourceVertex = static_cast<std::uint32_t>(index);
        vertex.uv = {
            static_cast<float>((margin + (cap.vertices[index].position.x - minX) / (maxX - minX) *
                                             span) /
                               static_cast<double>(atlasSize)),
            static_cast<float>((margin + (cap.vertices[index].position.y - minY) / (maxY - minY) *
                                             span) /
                               static_cast<double>(atlasSize))};
        layout.vertices.push_back(vertex);
    }
    // The chart holds the well-conditioned middle of the mesh, with the atlas
    // vertices remapped to the same orthographic (x, y) map.
    for (std::size_t index = 0; index < cap.triangles.size(); ++index) {
        if (charted[index] == 0) {
            continue;
        }
        layout.triangles.push_back(cap.triangles[index]);
        layout.chartTriangles.push_back(static_cast<std::uint32_t>(index));
        layout.sourceChart.push_back(0);
    }
    AtlasChart chart;
    chart.firstTriangle = 0;
    chart.triangleCount = static_cast<std::uint32_t>(layout.triangles.size());
    chart.rect = {0, 0, atlasSize, atlasSize};
    chart.seedNormal = {0.0, 0.0, -1.0};
    layout.charts.push_back(chart);

    const TraceResult traced = traceMesh(camera, cap, 3.0);
    const Pyramid pyramid = makePyramid(traced.rgb, camera.width, camera.height);
    std::vector<BakeSourceView> views{{camera, &pyramid, traced.depth.data()}};
    BakeStats stats;
    const Texture texture = bakeTexture(cap, layout, views.data(), views.size(), {}, &stats);
    std::cout << "  frustum " << stats.rejectedFrustum << ", behind "
              << stats.rejectedBehindCamera << ", backface " << stats.rejectedBackface
              << ", occluded " << stats.rejectedOccluded << ", noView "
              << stats.noViewTexels << ", valid " << stats.validTexels << ", footprint "
              << stats.meanTexelFootprint << '\n';
    require(stats.rejectedFrustum == 0 && stats.rejectedBehindCamera == 0 &&
                stats.rejectedBackface == 0,
            "A convex cap seen from outside must not be rejected by geometry or projection.");
    // The only thing a convex cap can lose is a texel whose ray to the camera
    // grazes the rim and finds another triangle: a handful of texels at most.
    require(stats.rejectedOccluded <= 16,
            "A convex cap must not lose more than a few tangential rim texels.");

    std::size_t covered = 0;
    double worst = 0.0;
    double worstSample = 0.0;
    for (std::uint32_t y = 0; y < atlasSize; ++y) {
        for (std::uint32_t x = 0; x < atlasSize; ++x) {
            bool isCovered = false;
            const Vec3 point = texelWorldPoint(cap, layout, x, y, isCovered);
            if (!isCovered) {
                continue;
            }
            ++covered;
            const std::size_t index = texture.index(x, y);
            if (texture.valid[index] == 0) {
                continue;
            }
            require(texture.sampleCount[index] == 1, "One view contributes one sample.");
            const auto projected = project(camera, point);
            // The footprint is about one source pixel here, so the bake must have
            // read level zero at the projected pixel centre.
            const Vec3 expected = sampleLevelReference(pyramid.levels[0].image, projected.u,
                                                       projected.v);
            const Vec3 baked{texture.pixel(x, y)[0], texture.pixel(x, y)[1],
                             texture.pixel(x, y)[2]};
            worstSample = std::max(worstSample, colourDistance(baked, expected));
            const Vec3 analytic = wallpaperAt(point, 3.0);
            worst = std::max(worst, colourDistance(baked, analytic));
        }
    }
    require(covered > 3000, "The chart must cover a real area of the atlas.");
    require(stats.validTexels + stats.rejectedOccluded == covered,
            "Every covered texel is either observed or refused, never silently dropped.");
    require(worstSample <= 2e-6,
            "A curved surface must be the bilinear sample of the projected pixel centre.");
    // A curved surface cannot be sampled exactly: the texel centre falls between
    // source pixels, whose rays hit surface points up to a pixel away. The bound
    // is therefore the texture's local variation over one pixel at this
    // frequency, not zero.
    require(worst < 0.1, "A curved surface must be baked from the analytic colour it carries.");
    std::cout << "  covered texels " << covered << ", cap triangles " << cap.triangles.size()
              << ", worst sample error " << worstSample << ", worst analytic error " << worst
              << '\n';
}

// ---------------------------------------------------------------------------
// Real layouts: many charts, unobserved seam sides, seam vertices

void requireIdenticalTextures(const Texture& a, const Texture& b, std::string_view message)
{
    require(a.width == b.width && a.height == b.height, "Identical texture size.");
    require(a.rgb.size() == b.rgb.size() && a.valid == b.valid && a.gutter == b.gutter &&
                a.sourceView == b.sourceView && a.sampleCount == b.sampleCount,
            "Identical texture metadata.");
    require(std::memcmp(a.rgb.data(), b.rgb.data(), a.rgb.size() * sizeof(float)) == 0,
            std::string(message));
}

// Mean luminance of the chart's observed texels: the visible effect of the per
// chart gain, which is the only thing a caller can see of the seam fit.
[[nodiscard]] double chartMeanLuminance(const Texture& texture, const AtlasChart& chart)
{
    double sum = 0.0;
    std::size_t count = 0;
    for (std::uint32_t y = chart.rect[1]; y < chart.rect[1] + chart.rect[3]; ++y) {
        for (std::uint32_t x = chart.rect[0]; x < chart.rect[0] + chart.rect[2]; ++x) {
            const std::size_t index = texture.index(x, y);
            if (texture.valid[index] == 0) {
                continue;
            }
            sum += luminanceOf(texture.rgb.data() + index * 3);
            ++count;
        }
    }
    return count > 0 ? sum / static_cast<double>(count) : 0.0;
}

// Seam levelling on a real many-chart atlas. The two-chart case above can be
// levelled by two Gauss-Seidel passes because its graph is a single edge; a
// sphere charted into dozens of charts is a graph with cycles, and a fit that is
// not solved properly leaves the atlas worse than it found it. The assertion is
// the rule the defect broke: levelling must measurably lower the error it reports,
// and no chart may move outside a defensible gain range.
void testManyChartSeams()
{
    const Mesh mesh = analyticSphere(24);
    auto scene = makeAtlasScene(mesh, 512, 8, 256, 2.5);
    require(scene.layout.charts.size() >= 8, "The real charting must produce many charts.");
    require(scene.views.size() == 8, "Eight calibrated views.");

    BakeOptions plain;
    plain.levelSeams = false;
    BakeStats plainStats;
    const Texture plainTexture = bakeTexture(scene.mesh, scene.layout, scene.views.data(),
                                             scene.views.size(), plain, &plainStats);

    BakeOptions levelled;
    levelled.levelSeams = true;
    BakeStats levelledStats;
    const Texture levelledTexture =
        bakeTexture(scene.mesh, scene.layout, scene.views.data(), scene.views.size(), levelled,
                    &levelledStats);

    std::cout << "  charts " << scene.layout.charts.size() << ", duplicates "
              << scene.layout.duplicateVertices << ", triangles " << scene.mesh.triangles.size()
              << ", texels " << levelledStats.texels << ", valid " << levelledStats.validTexels
              << ", gutter " << levelledStats.gutterTexels << '\n';
    std::cout << "  seam pairs " << levelledStats.seamPairs << " used, "
              << levelledStats.seamPairsSkipped << " skipped, before "
              << levelledStats.seamColourErrorBefore << ", after "
              << levelledStats.seamColourError << '\n';

    require(levelledStats.validTexels > 20000, "Most of the sphere must be observed.");
    require(levelledStats.seamPairs > 50, "A real atlas must give a usable number of seam pairs.");
    requireNear(plainStats.seamColourErrorBefore, levelledStats.seamColourErrorBefore, 1e-12,
                "The seam error before levelling must not depend on whether levelling runs.");
    require(levelledStats.seamColourErrorBefore > 0.0, "A real atlas has a measurable seam.");
    require(levelledStats.seamColourError <= levelledStats.seamColourErrorBefore * 0.99,
            "Levelling must never leave a real many-chart atlas as bad as it found it.");

    // Every chart gain the bake applied, measured on the texture: the ratio of the
    // chart's mean luminance with levelling to the same chart without it.
    double lowest = std::numeric_limits<double>::infinity();
    double highest = 0.0;
    std::size_t comparedCharts = 0;
    for (const auto& chart : scene.layout.charts) {
        const double before = chartMeanLuminance(plainTexture, chart);
        const double after = chartMeanLuminance(levelledTexture, chart);
        if (!(before > 0.0) || !(after > 0.0)) {
            continue;
        }
        const double gain = after / before;
        lowest = std::min(lowest, gain);
        highest = std::max(highest, gain);
        ++comparedCharts;
    }
    std::cout << "  chart gains " << comparedCharts << " measured, range " << lowest << " .. "
              << highest << '\n';
    require(comparedCharts > 8, "Most charts must be observed on both bakes.");
    require(lowest >= 0.5 && highest <= 2.0,
            "Every chart gain must stay inside the physically defensible range.");
}

// The rule the defect needed: a seam pair whose either side is unobserved, or only
// padding, is not a colour observation. Levelling towards it would darken a
// correctly exposed chart towards black, which is exactly how a levelling pass
// makes a real atlas worse.
void testUnobservedSeamSide()
{
    const auto scene = makeSeamScene();
    // Only the left camera: the right chart then has no observation at all, so
    // every seam pair has an unobserved side.
    std::vector<BakeSourceView> views{{scene.camera0, &scene.pyramid0, scene.depth0.data()}};

    BakeOptions plain;
    plain.levelSeams = false;
    BakeStats plainStats;
    const Texture plainTexture = bakeTexture(scene.mesh, scene.layout, views.data(), views.size(),
                                             plain, &plainStats);

    BakeOptions levelled;
    levelled.levelSeams = true;
    BakeStats levelledStats;
    const Texture levelledTexture = bakeTexture(scene.mesh, scene.layout, views.data(),
                                                views.size(), levelled, &levelledStats);

    const double plainLeft = meanChartLuminance(plainTexture, 4, 4, 56, 48);
    const double levelledLeft = meanChartLuminance(levelledTexture, 4, 4, 56, 48);
    std::cout << "  pairs used " << levelledStats.seamPairs << ", skipped "
              << levelledStats.seamPairsSkipped << ", before "
              << levelledStats.seamColourErrorBefore << ", after "
              << levelledStats.seamColourError << ", observed chart luminance " << plainLeft
              << " -> " << levelledLeft << '\n';

    require(plainStats.rejectedFrustum == 56 * 48,
            "The right chart must be outside the only camera.");
    require(plainStats.validTexels == 56 * 48, "Only the left chart may be observed.");
    require(levelledStats.seamPairs == 0, "A pair with an unobserved side must be skipped.");
    require(levelledStats.seamPairsSkipped > 0,
            "The skipped pairs must be counted, not silently dropped.");
    requireNear(levelledStats.seamColourErrorBefore, 0.0, 0.0,
                "No pair has two colours, so there is no seam error to report.");
    requireNear(levelledStats.seamColourError, 0.0, 0.0,
                "Levelling must not invent a seam error out of unobserved texels.");
    // The sharp assertion: an unobserved side is not black, so the observed chart
    // keeps its colour and no gain is applied anywhere.
    requireNear(levelledLeft, plainLeft, 0.0,
                "An unobserved seam side must not rescale the chart that was observed.");
    requireIdenticalTextures(plainTexture, levelledTexture,
                             "With every pair skipped the texture must be unchanged.");
}

// The texel a mesh vertex samples has to carry a colour, including the duplicated
// vertices on chart boundaries: their UVs sit where the texel centre is outside
// every UV triangle, so the texel is padding rather than an observation. A
// consumer that tests Texture::valid alone throws that colour away and exports a
// black vertex, so the bake has to colour those texels at every atlas size.
void testSeamVertexColour()
{
    const Mesh mesh = analyticSphere(24);
    for (const std::uint32_t atlasSize : {256u, 1024u}) {
        auto scene = makeAtlasScene(mesh, atlasSize, 8, 128, 2.5);
        BakeStats stats;
        const Texture texture = bakeTexture(scene.mesh, scene.layout, scene.views.data(),
                                            scene.views.size(), BakeOptions{}, &stats);
        const std::vector<std::uint32_t> copies = vertexCopyCounts(scene.layout, scene.mesh);

        std::size_t duplicates = 0;
        std::size_t observed = 0;
        std::size_t padded = 0;
        for (const auto& vertex : scene.layout.vertices) {
            if (vertex.sourceVertex >= copies.size() || copies[vertex.sourceVertex] < 2) {
                continue;
            }
            ++duplicates;
            const std::size_t texel = consumerTexel(texture, vertex.uv);
            if (texture.valid[texel] != 0) {
                ++observed;
            } else if (texture.gutter[texel] != 0) {
                ++padded;
            }
        }
        std::cout << "  atlas " << atlasSize << ": duplicate vertices " << duplicates
                  << ", observed " << observed << ", padded " << padded << ", uncoloured "
                  << (duplicates - observed - padded) << ", gutter texels "
                  << stats.gutterTexels << '\n';
        require(duplicates > 100, "A real atlas has a duplicated vertex per chart boundary.");
        require(observed + padded == duplicates,
                "Every duplicate vertex must sample an observed or padded texel.");
        require(padded > 0,
                "Boundary vertices must sample padding, which is why valid alone is not enough.");
    }
}

// ---------------------------------------------------------------------------
// Determinism

void testDeterminism()
{
    // A scene with two views, two charts, seam levelling and gutter padding, run
    // twice: every byte of the result must match.
    const auto seam = makeSeamScene();
    std::vector<BakeSourceView> seamViews{{seam.camera0, &seam.pyramid0, seam.depth0.data()},
                                          {seam.camera1, &seam.pyramid1, seam.depth1.data(),
                                           nullptr, 0.6}};
    BakeOptions options;
    BakeStats firstStats;
    BakeStats secondStats;
    const Texture first = bakeTexture(seam.mesh, seam.layout, seamViews.data(), seamViews.size(),
                                      options, &firstStats);
    const Texture second = bakeTexture(seam.mesh, seam.layout, seamViews.data(), seamViews.size(),
                                       options, &secondStats);
    requireIdenticalTextures(first, second, "Two bakes of one scene must be bit identical.");
    require(firstStats.validTexels == secondStats.validTexels &&
                firstStats.gutterTexels == secondStats.gutterTexels &&
                firstStats.rejectedFrustum == secondStats.rejectedFrustum &&
                firstStats.seamColourError == secondStats.seamColourError &&
                firstStats.seamColourErrorBefore == secondStats.seamColourErrorBefore &&
                firstStats.meanTexelFootprint == secondStats.meanTexelFootprint &&
                firstStats.meanSampleCount == secondStats.meanSampleCount,
            "Two bakes must agree on every reported number.");

    const auto gutter = makeGutterScene();
    std::vector<BakeSourceView> gutterViews{{gutter.camera, &gutter.pyramid,
                                             gutter.depth.data()}};
    const Texture gutterFirst = bakeTexture(gutter.mesh, gutter.layout, gutterViews.data(),
                                            gutterViews.size(), options, nullptr);
    const Texture gutterSecond = bakeTexture(gutter.mesh, gutter.layout, gutterViews.data(),
                                             gutterViews.size(), options, nullptr);
    requireIdenticalTextures(gutterFirst, gutterSecond, "Gutter fill must be reproducible.");
    require(gutterFirst.gutter == gutterSecond.gutter, "Gutter masks must match.");

    std::cout << "  compared " << first.texelCount() + gutterFirst.texelCount()
              << " texels across two scenes\n";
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
        run("bvh known triangles", testBvhKnownTriangles);
        run("bvh agrees with brute force", testBvhAgreesWithBruteForce);
        run("visibility reasons", testVisibilityReasons);
        run("plane exact colour", testPlaneExactColour);
        run("back face rejected", testBackFaceRejected);
        run("zero-normal fallback agreement", testZeroNormalFallbackAgreement);
        run("behind camera rejected", testBehindCameraRejected);
        run("frustum edge", testFrustumEdge);
        run("depth map occlusion", testDepthMapOcclusion);
        run("mesh ray occlusion", testMeshRayOcclusion);
        run("seam levelling", testSeamLevelling);
        run("many chart seams", testManyChartSeams);
        run("unobserved seam side", testUnobservedSeamSide);
        run("seam vertex colour", testSeamVertexColour);
        run("gutter", testGutter);
        run("footprint chooses coarse level", testFootprintChoosesCoarseLevel);
        run("three view blend", testThreeViewBlend);
        run("curved surface", testCurvedSurface);
        run("determinism", testDeterminism);
        std::cout << "All bake tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Bake test failed: " << error.what() << '\n';
        return 1;
    }
}
