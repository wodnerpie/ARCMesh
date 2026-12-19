// W75 confirmation probe (evaluation only; never part of the product).
//
// Independent analytic oracle: Brown-Conrady forward distortion with a
// numeric-Jacobian Newton inverse (residual gated), closed-form ray/plane
// hits on a slanted parallelogram quad, and world-space albedo fields
// evaluated at exact hits. References are always at integer pixel centres.
// The two arms differ only in which raster.cpp was linked (the preserved
// pre-fix raster for "base", the production raster for "prod"); every other
// production source is identical. Held-out truth is ray-cast here, never
// rendered by either arm. Bake depth for the held-out scene is analytic.
#include "geometry/atlas.h"
#include "geometry/bake.h"
#include "geometry/camera.h"
#include "geometry/raster.h"
#include "image/color.h"
#include "geometry/texture.h"
#include "image/linear_image.h"
#include "image/pyramid.h"
#include "testkit/texture_scenes.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {

using arcmesh::AtlasLayout;
using arcmesh::Camera;
using arcmesh::Intrinsics;
using arcmesh::LinearImage;
using arcmesh::Mesh;
using arcmesh::RasterOptions;
using arcmesh::RenderedView;
using arcmesh::Texture;
using arcmesh::Vec2;
using arcmesh::Vec3;

[[noreturn]] void fail(const std::string& message)
{
    std::cerr << "w75_probe: " << message << '\n';
    std::exit(1);
}

void require(bool condition, const std::string& message)
{
    if (!condition) {
        fail(message);
    }
}

// --- independent distortion -------------------------------------------------
struct Distortion {
    double k1 = 0.0;
    double k2 = 0.0;
    double p1 = 0.0;
    double p2 = 0.0;
};

Vec2 distortPoint(const Vec2& n, const Distortion& d)
{
    const double r2 = n.x * n.x + n.y * n.y;
    const double radial = 1.0 + d.k1 * r2 + d.k2 * r2 * r2;
    return {n.x * radial + 2.0 * d.p1 * n.x * n.y + d.p2 * (r2 + 2.0 * n.x * n.x),
            n.y * radial + d.p1 * (r2 + 2.0 * n.y * n.y) + 2.0 * d.p2 * n.x * n.y};
}

Vec2 undistortIndependent(const Vec2& distorted, const Distortion& d, double& residual)
{
    Vec2 n = distorted;
    const double eps = 1e-6;
    for (int iteration = 0; iteration < 80; ++iteration) {
        const Vec2 f = distortPoint(n, d);
        const Vec2 fx = distortPoint({n.x + eps, n.y}, d);
        const Vec2 fy = distortPoint({n.x, n.y + eps}, d);
        const double j00 = (fx.x - f.x) / eps;
        const double j10 = (fx.y - f.y) / eps;
        const double j01 = (fy.x - f.x) / eps;
        const double j11 = (fy.y - f.y) / eps;
        const double determinant = j00 * j11 - j01 * j10;
        require(std::fabs(determinant) > 1e-14, "independent undistortion singular");
        const double rx = f.x - distorted.x;
        const double ry = f.y - distorted.y;
        const double stepX = (rx * j11 - ry * j01) / determinant;
        const double stepY = (ry * j00 - rx * j10) / determinant;
        n.x -= stepX;
        n.y -= stepY;
        if (std::fabs(stepX) + std::fabs(stepY) < 1e-14) {
            break;
        }
    }
    const Vec2 f = distortPoint(n, d);
    residual = std::fabs(f.x - distorted.x) + std::fabs(f.y - distorted.y);
    return n;
}

// Normalised ray (x/z, y/z, 1) of an integer pixel centre.
Vec3 integerRay(const Camera& camera, std::uint32_t x, std::uint32_t y, const Distortion& d)
{
    const Vec2 distorted{(static_cast<double>(x) - camera.intrinsics.cx) / camera.intrinsics.fx,
                         (static_cast<double>(y) - camera.intrinsics.cy) / camera.intrinsics.fy};
    double residual = 0.0;
    const Vec2 n = undistortIndependent(distorted, d, residual);
    require(residual < 1e-9, "independent undistortion did not converge");
    return {n.x, n.y, 1.0};
}

Intrinsics makeIntrinsics(double fx, double fy, double cx, double cy, const Distortion& d,
                          bool distorted)
{
    Intrinsics intrinsics;
    intrinsics.model = distorted ? arcmesh::CameraModel::radialTangential
                                 : arcmesh::CameraModel::pinhole;
    intrinsics.fx = fx;
    intrinsics.fy = fy;
    intrinsics.cx = cx;
    intrinsics.cy = cy;
    intrinsics.k1 = d.k1;
    intrinsics.k2 = d.k2;
    intrinsics.p1 = d.p1;
    intrinsics.p2 = d.p2;
    return intrinsics;
}

Camera makeCamera(std::uint32_t width, std::uint32_t height, const Intrinsics& intrinsics)
{
    Camera camera;
    camera.width = width;
    camera.height = height;
    camera.intrinsics = intrinsics;
    return camera; // identity pose: world == camera space
}

// --- slanted parallelogram quad ---------------------------------------------
struct PlaneQuad {
    Vec3 a;
    Vec3 e1;
    Vec3 e2;
    Vec3 normal; // e1 x e2
    double g00 = 0.0;
    double g01 = 0.0;
    double g11 = 0.0;
    double det = 0.0;

    PlaneQuad() = default;
    PlaneQuad(const Vec3& cornerA, const Vec3& cornerB, const Vec3& cornerD)
        : a(cornerA), e1(cornerB - cornerA), e2(cornerD - cornerA)
    {
        normal = arcmesh::cross(e1, e2);
        g00 = arcmesh::dot(e1, e1);
        g01 = arcmesh::dot(e1, e2);
        g11 = arcmesh::dot(e2, e2);
        det = g00 * g11 - g01 * g01;
        require(std::fabs(det) > 0.0, "plane quad is degenerate");
    }

    Vec3 point(double u, double v) const { return a + e1 * u + e2 * v; }

    struct Hit {
        bool parallelOrBehind = false;
        Vec3 world;
        double u = 0.0;
        double v = 0.0;
        double depth = 0.0; // camera z (= ray parameter, dir.z == 1)
    };

    Hit rayHit(const Vec3& direction) const
    {
        Hit hit;
        const double denom = arcmesh::dot(direction, normal);
        if (std::fabs(denom) < 1e-15) {
            hit.parallelOrBehind = true;
            return hit;
        }
        const double t = arcmesh::dot(a, normal) / denom;
        if (!(t > 0.0)) {
            hit.parallelOrBehind = true;
            return hit;
        }
        hit.world = direction * t;
        hit.depth = t;
        const Vec3 rel = hit.world - a;
        const double r0 = arcmesh::dot(rel, e1);
        const double r1 = arcmesh::dot(rel, e2);
        hit.u = (r0 * g11 - r1 * g01) / det;
        hit.v = (r1 * g00 - r0 * g01) / det;
        return hit;
    }

    bool inside(const Hit& hit, double margin) const
    {
        return !hit.parallelOrBehind && hit.u >= -margin && hit.u <= 1.0 + margin &&
               hit.v >= -margin && hit.v <= 1.0 + margin;
    }
};

Mesh quadMeshFromPlane(const PlaneQuad& quad)
{
    const Vec3 b = quad.a + quad.e1;
    const Vec3 c = quad.a + quad.e1 + quad.e2;
    const Vec3 d = quad.a + quad.e2;
    const Vec3 n = arcmesh::normalized(arcmesh::cross(quad.e2, quad.e1)); // towards camera
    Mesh mesh;
    const Vec3 corners[4] = {quad.a, b, c, d};
    for (const Vec3& corner : corners) {
        mesh.vertices.push_back({corner, n, 1.0f});
    }
    mesh.triangles.push_back({0, 2, 1}); // front-facing in y-down screen space
    mesh.triangles.push_back({0, 3, 2});
    return mesh;
}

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

struct SceneResult {
    std::string name;
    std::size_t pixels = 0;
    std::size_t both = 0;
    std::size_t analyticOnlyInterior = 0;
    std::size_t armOnlyExterior = 0;
    std::size_t interior = 0;
    double uvMax = 0.0;
    double depthMaxRel = 0.0;
    double worldMae = 0.0;
};

// Textured slanted-plane scene: rendered colour vs analytic atlas UV of the
// integer-ray hit (planarAtlas UV is affine in world x/y over mesh bounds),
// rendered depth vs analytic camera z, analytic coverage by margin bands.
SceneResult runPlaneScene(const std::string& name, const PlaneQuad& quad, const Camera& camera,
                          const Distortion& distortion)
{
    const Mesh mesh = quadMeshFromPlane(quad);
    const AtlasLayout layout = arcmesh::testkit::planarAtlas(mesh, 256);
    // Atlas bounds exactly as planarAtlas computes them (scene definition).
    double minX = mesh.vertices[0].position.x;
    double maxX = minX;
    double minY = mesh.vertices[0].position.y;
    double maxY = minY;
    for (const auto& vertex : mesh.vertices) {
        minX = std::min(minX, vertex.position.x);
        maxX = std::max(maxX, vertex.position.x);
        minY = std::min(minY, vertex.position.y);
        maxY = std::max(maxY, vertex.position.y);
    }
    const Texture texture = rampTexture(256);
    const RenderedView view = arcmesh::renderTextured(mesh, layout, texture, camera);
    require(view.width == camera.width && view.height == camera.height, "view extent");

    SceneResult result;
    result.name = name;
    result.pixels = static_cast<std::size_t>(camera.width) * camera.height;
    double worldErrorSum = 0.0;
    for (std::uint32_t y = 0; y < camera.height; ++y) {
        for (std::uint32_t x = 0; x < camera.width; ++x) {
            const std::size_t index = static_cast<std::size_t>(y) * camera.width + x;
            const Vec3 direction = integerRay(camera, x, y, distortion);
            const PlaneQuad::Hit hit = quad.rayHit(direction);
            const bool rendered = view.coverage[index] != 0;
            const bool analytic = quad.inside(hit, 0.0);
            if (analytic && rendered) {
                ++result.both;
            }
            const bool interior = quad.inside(hit, 0.0) && hit.u >= 0.02 && hit.u <= 0.98 &&
                                  hit.v >= 0.02 && hit.v <= 0.98;
            if (interior && !rendered) {
                ++result.analyticOnlyInterior;
            }
            if (rendered && !quad.inside(hit, -0.02)) {
                // rendered although the analytic ray misses by more than the band
                if (hit.parallelOrBehind || hit.u < -0.02 || hit.u > 1.02 || hit.v < -0.02 ||
                    hit.v > 1.02) {
                    ++result.armOnlyExterior;
                }
            }
            if (interior && rendered) {
                ++result.interior;
                const double expectedU = (hit.world.x - minX) / (maxX - minX);
                const double expectedV = (hit.world.y - minY) / (maxY - minY);
                result.uvMax = std::max(result.uvMax, std::fabs(view.rgb[index * 3 + 0] - expectedU));
                result.uvMax = std::max(result.uvMax, std::fabs(view.rgb[index * 3 + 1] - expectedV));
                result.depthMaxRel = std::max(
                    result.depthMaxRel, std::fabs(view.depth[index] - hit.depth) / hit.depth);
                const Vec3 renderedWorld = direction * view.depth[index];
                worldErrorSum += arcmesh::norm(renderedWorld - hit.world);
            }
        }
    }
    result.worldMae = result.interior > 0 ? worldErrorSum / static_cast<double>(result.interior) : 0.0;
    return result;
}

// --- world-space albedo fields (held-out + synthetic scenes) -----------------
std::uint64_t splitmix64(std::uint64_t x)
{
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

double smoothField(const Vec3& world, double freqScale)
{
    const double value = 0.5 + 0.28 * std::sin(freqScale * (2.3 * world.x + 0.9 * world.y) + 0.7) *
                                     std::cos(freqScale * (1.9 * world.y - 1.1 * world.x)) +
                         0.10 * std::sin(freqScale * 5.1 * (world.x - world.y));
    return std::clamp(value, 0.0, 1.0);
}

double fineField(const Vec3& world, double freqX, double freqY)
{
    const auto cellX = static_cast<std::int64_t>(std::floor((world.x + 3.0) * freqX));
    const auto cellY = static_cast<std::int64_t>(std::floor((world.y + 3.0) * freqY));
    const std::uint64_t hash = splitmix64(static_cast<std::uint64_t>(cellX) * 0x9E3779B97F4A7C15ULL ^
                                          static_cast<std::uint64_t>(cellY) * 0xC2B2AE3D27D4EB4FULL);
    return 0.1 + 0.8 * static_cast<double>(hash >> 11) * (1.0 / 9007199254740992.0);
}

struct HeldOutResult {
    std::string pattern;
    std::string view;
    std::size_t truthPixels = 0;
    std::size_t erodedCovered = 0;
    std::size_t erodedHoles = 0;
    double psnr = 0.0;
    double mae = 0.0;
};

std::string num(double value)
{
    std::ostringstream out;
    out.precision(17);
    out << value;
    return out.str();
}

} // namespace

int main(int argc, char** argv)
{
    std::string config = "prospective";
    std::string arm = "prod";
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string key = argv[i];
        if (key == "--config") {
            config = argv[i + 1];
        } else if (key == "--arm") {
            arm = argv[i + 1];
        } else {
            fail("unknown argument " + key);
        }
    }
    const bool prospective = config == "prospective";
    require(prospective || config == "dev", "unknown config");
    require(arm == "base" || arm == "prod", "unknown arm");

    // Disjoint dev/prospective parameter tables (frozen in the preregistration).
    const PlaneQuad quad{Vec3{-2.2, -1.3, 3.4}, Vec3{4.6, -0.2, 1.7}, Vec3{-0.3, 2.7, -0.2}};
    const double freqScale = prospective ? 1.0 : 0.63;
    const double fineX = prospective ? 21.0 : 13.0;
    const double fineY = prospective ? 17.0 : 11.0;

    std::vector<SceneResult> scenes;

    // Pinhole slanted scene.
    {
        const Camera camera = prospective
            ? makeCamera(80, 52, makeIntrinsics(44.5, 31.75, 33.25, 21.75, {}, false))
            : makeCamera(64, 44, makeIntrinsics(29.0, 24.5, 28.75, 19.25, {}, false));
        scenes.push_back(runPlaneScene("p1_pinhole", quad, camera, {}));
    }
    // Resized children of the pinhole scene (half-pixel resize convention).
    {
        Camera base = prospective
            ? makeCamera(80, 52, makeIntrinsics(44.5, 31.75, 33.25, 21.75, {}, false))
            : makeCamera(64, 44, makeIntrinsics(29.0, 24.5, 28.75, 19.25, {}, false));
        Camera half = base;
        half.width = base.width / 2;
        half.height = base.height / 2;
        half.intrinsics = arcmesh::scaledIntrinsics(base.intrinsics, 0.5);
        scenes.push_back(runPlaneScene("p2_resized_half", quad, half, {}));
        Camera doubleSize = base;
        doubleSize.width = base.width * 2;
        doubleSize.height = base.height * 2;
        doubleSize.intrinsics = arcmesh::scaledIntrinsics(base.intrinsics, 2.0);
        scenes.push_back(runPlaneScene("p2_resized_double", quad, doubleSize, {}));
    }
    // Distorted scene + zero-coefficient control.
    {
        const Distortion distortion = prospective ? Distortion{-0.14, 0.03, 0.0012, -0.0008}
                                                  : Distortion{-0.09, 0.012, -0.001, 0.0006};
        const Camera distorted = prospective
            ? makeCamera(80, 52, makeIntrinsics(44.5, 31.75, 33.25, 21.75, distortion, true))
            : makeCamera(64, 44, makeIntrinsics(29.0, 24.5, 28.75, 19.25, distortion, true));
        scenes.push_back(runPlaneScene("p3_distorted", quad, distorted, distortion));
        Camera zero = distorted;
        zero.intrinsics.model = arcmesh::CameraModel::radialTangential;
        zero.intrinsics.k1 = 0.0;
        zero.intrinsics.k2 = 0.0;
        zero.intrinsics.p1 = 0.0;
        zero.intrinsics.p2 = 0.0;
        scenes.push_back(runPlaneScene("p3_zero_control", quad, zero, {}));
    }

    // Edge-of-frame subpixel triangles (barrel beyond extent, pincushion inside).
    struct EdgeOutcome {
        std::string name;
        double qx = 0.0;
        double displacementX = 0.0;
        std::size_t covered = 0;
        bool targetCovered = false;
        double depth = 0.0;
    };
    std::vector<EdgeOutcome> edges;
    {
        struct EdgeCase {
            std::string name;
            std::uint32_t width;
            std::uint32_t height;
            double focal;
            double cx;
            double cy;
            double k1;
            std::uint32_t pixelX;
            std::uint32_t pixelY;
        };
        const std::vector<EdgeCase> cases =
            prospective ? std::vector<EdgeCase>{
                              EdgeCase{"barrel", 72, 56, 56.0, 35.5, 27.5, -0.30, 71, 27},
                              EdgeCase{"pincushion", 72, 56, 36.0, 35.5, 27.5, 0.38, 0, 27}}
                        : std::vector<EdgeCase>{
                              EdgeCase{"barrel", 64, 48, 48.0, 31.5, 23.5, -0.25, 63, 23},
                              EdgeCase{"pincushion", 64, 48, 28.0, 31.5, 23.5, 0.30, 0, 23}};
        for (const EdgeCase& edgeCase : cases) {
            const Distortion distortion{edgeCase.k1, 0.0, 0.0, 0.0};
            const Camera camera = makeCamera(
                edgeCase.width, edgeCase.height,
                makeIntrinsics(edgeCase.focal, edgeCase.focal, edgeCase.cx, edgeCase.cy, distortion, true));
            const Vec2 distorted{(static_cast<double>(edgeCase.pixelX) - edgeCase.cx) / edgeCase.focal,
                                 (static_cast<double>(edgeCase.pixelY) - edgeCase.cy) / edgeCase.focal};
            double residual = 0.0;
            const Vec2 n = undistortIndependent(distorted, distortion, residual);
            require(residual < 1e-10, "edge ray solve must be exact");
            EdgeOutcome outcome;
            outcome.name = "p4_edge_" + edgeCase.name;
            outcome.qx = edgeCase.focal * n.x + edgeCase.cx;
            outcome.displacementX = outcome.qx - static_cast<double>(edgeCase.pixelX);
            const double depth = 2.0;
            const double halfWorld = 0.3 * depth / edgeCase.focal;
            const Vec3 centre{n.x * depth, n.y * depth, depth};
            Mesh mesh;
            mesh.vertices.push_back({centre + Vec3{-halfWorld, -halfWorld, 0.0}, {0.0, 0.0, -1.0}, 1.0f});
            mesh.vertices.push_back({centre + Vec3{halfWorld, -halfWorld, 0.0}, {0.0, 0.0, -1.0}, 1.0f});
            mesh.vertices.push_back({centre + Vec3{0.0, halfWorld, 0.0}, {0.0, 0.0, -1.0}, 1.0f});
            mesh.triangles.push_back({0, 1, 2});
            RasterOptions options;
            options.backfaceCull = false;
            const RenderedView view = arcmesh::renderUntextured(mesh, camera, options);
            const std::size_t index =
                static_cast<std::size_t>(edgeCase.pixelY) * view.width + edgeCase.pixelX;
            outcome.targetCovered = view.coverage[index] != 0;
            outcome.depth = view.depth[index];
            for (const auto flag : view.coverage) {
                outcome.covered += flag != 0 ? 1 : 0;
            }
            edges.push_back(outcome);
        }
    }

    // Shared edge: order reversal must not change a single output byte.
    struct SharedOutcome {
        std::size_t covered = 0;
        std::size_t rgbMismatches = 0;
        std::size_t depthMismatches = 0;
        std::size_t coverageMismatches = 0;
        std::size_t onDiagonal = 0;
    };
    SharedOutcome shared;
    {
        const double extent = prospective ? 12.0 : 9.0;
        const auto size = static_cast<std::uint32_t>(extent);
        const Mesh base = arcmesh::testkit::quadMesh({0.0, 0.0, 1.0}, {extent, 0.0, 1.0},
                                                     {extent, extent, 1.0}, {0.0, extent, 1.0},
                                                     {0.0, 0.0, -1.0});
        const AtlasLayout layout = arcmesh::testkit::planarAtlas(base, 4);
        const Texture texture = arcmesh::testkit::constantTexture(4, 0.4f, 0.3f, 0.2f);
        Camera camera;
        camera.width = size;
        camera.height = size;
        camera.intrinsics.model = arcmesh::CameraModel::pinhole;
        camera.intrinsics.fx = 1.0;
        camera.intrinsics.fy = 1.0;
        const RenderedView forward = arcmesh::renderTextured(base, layout, texture, camera);
        Mesh reversed = base;
        std::swap(reversed.triangles[0], reversed.triangles[1]);
        const AtlasLayout reversedLayout = arcmesh::testkit::planarAtlas(reversed, 4);
        const RenderedView backward = arcmesh::renderTextured(reversed, reversedLayout, texture, camera);
        for (const auto flag : forward.coverage) {
            shared.covered += flag != 0 ? 1 : 0;
        }
        for (std::size_t i = 0; i < forward.rgb.size(); ++i) {
            shared.rgbMismatches += forward.rgb[i] != backward.rgb[i] ? 1 : 0;
        }
        for (std::size_t i = 0; i < forward.depth.size(); ++i) {
            shared.depthMismatches += forward.depth[i] != backward.depth[i] ? 1 : 0;
            shared.coverageMismatches += forward.coverage[i] != backward.coverage[i] ? 1 : 0;
        }
        for (std::uint32_t y = 0; y < size; ++y) {
            for (std::uint32_t x = 0; x < size; ++x) {
                shared.onDiagonal += x == y ? 1 : 0; // centres (x, y) on the a-c diagonal
            }
        }
    }

    // Occlusion: near quad must win everywhere it is the analytic interior hit.
    struct OcclusionOutcome {
        std::size_t interior = 0;
        double depthMaxRel = 0.0;
        std::size_t analyticOnlyInterior = 0;
    };
    OcclusionOutcome occlusion;
    {
        const PlaneQuad nearQuad{Vec3{-1.2, -0.9, 1.3}, Vec3{2.8, -0.15, 0.35}, Vec3{-0.2, 2.1, -0.25}};
        const PlaneQuad farQuad{Vec3{-3.6, -2.7, 3.9}, Vec3{8.4, -0.45, 1.05}, Vec3{-0.6, 6.3, -0.75}};
        Mesh mesh = quadMeshFromPlane(nearQuad);
        const Mesh far = quadMeshFromPlane(farQuad);
        const std::uint32_t offset = static_cast<std::uint32_t>(mesh.vertices.size());
        mesh.vertices.insert(mesh.vertices.end(), far.vertices.begin(), far.vertices.end());
        for (const auto& triangle : far.triangles) {
            mesh.triangles.push_back({triangle[0] + offset, triangle[1] + offset, triangle[2] + offset});
        }
        const Camera camera = prospective
            ? makeCamera(56, 40, makeIntrinsics(38.5, 33.25, 24.75, 17.5, {}, false))
            : makeCamera(44, 32, makeIntrinsics(27.0, 23.5, 19.25, 13.75, {}, false));
        const RenderedView view = arcmesh::renderUntextured(mesh, camera);
        for (std::uint32_t y = 0; y < camera.height; ++y) {
            for (std::uint32_t x = 0; x < camera.width; ++x) {
                const std::size_t index = static_cast<std::size_t>(y) * camera.width + x;
                const PlaneQuad::Hit hit = nearQuad.rayHit(integerRay(camera, x, y, {}));
                if (nearQuad.inside(hit, 0.0) && hit.u >= 0.02 && hit.u <= 0.98 && hit.v >= 0.02 &&
                    hit.v <= 0.98) {
                    if (view.coverage[index] == 0) {
                        ++occlusion.analyticOnlyInterior;
                    } else {
                        ++occlusion.interior;
                        occlusion.depthMaxRel = std::max(
                            occlusion.depthMaxRel, std::fabs(view.depth[index] - hit.depth) / hit.depth);
                    }
                }
            }
        }
    }

    // Synthetic unprojection: albedo must be evaluated on the integer ray.
    struct SyntheticOutcome {
        std::size_t compared = 0;
        double worst = 0.0;
    };
    SyntheticOutcome synthetic;
    {
        const Mesh mesh = quadMeshFromPlane(quad);
        const Camera camera = prospective
            ? makeCamera(72, 48, makeIntrinsics(40.0, 40.0, 36.0, 24.0, {}, false))
            : makeCamera(56, 40, makeIntrinsics(28.0, 28.0, 28.0, 20.0, {}, false));
        const std::array<std::uint8_t, 2> axes{0, 1};
        const arcmesh::SyntheticRigOptions rig;
        const LinearImage image = arcmesh::syntheticViewImage(mesh, camera, axes, rig);
        for (std::uint32_t y = 0; y < camera.height; ++y) {
            for (std::uint32_t x = 0; x < camera.width; ++x) {
                const PlaneQuad::Hit hit = quad.rayHit(integerRay(camera, x, y, {}));
                if (!quad.inside(hit, 0.0) || hit.u < 0.02 || hit.u > 0.98 || hit.v < 0.02 ||
                    hit.v > 0.98) {
                    continue;
                }
                const double fracX = std::fabs(hit.world.x * rig.cellsPerUnit -
                                               std::floor(hit.world.x * rig.cellsPerUnit));
                const double fracY = std::fabs(hit.world.y * rig.cellsPerUnit -
                                               std::floor(hit.world.y * rig.cellsPerUnit));
                if (fracX < 0.08 || fracX > 0.92 || fracY < 0.08 || fracY > 0.92) {
                    continue;
                }
                const float* pixel = image.pixel(x, y);
                require(pixel[3] > 0.5f, "synthetic interior pixel must be covered");
                const double expected = arcmesh::syntheticAlbedo(hit.world, axes, rig);
                synthetic.worst =
                    std::max(synthetic.worst, std::fabs(static_cast<double>(pixel[0]) - expected));
                ++synthetic.compared;
            }
        }
        require(synthetic.compared > 10, "synthetic scene must compare pixels");
    }

    // Held-out texture: analytic-depth bake, held-out cameras never baked from.
    std::vector<HeldOutResult> heldOut;
    std::uint64_t bakeHash = 0;
    {
        const Mesh mesh = quadMeshFromPlane(quad);
        const AtlasLayout layout = arcmesh::testkit::planarAtlas(mesh, prospective ? 192 : 128);
        struct SourceDef {
            Camera camera;
            Distortion distortion;
        };
        const std::vector<SourceDef> sources =
            prospective ? std::vector<SourceDef>{
                              {makeCamera(88, 64, makeIntrinsics(52.0, 48.0, 41.25, 29.75, {}, false)), {}},
                              {makeCamera(80, 80, makeIntrinsics(61.0, 61.0, 39.5, 39.5,
                                                                 Distortion{-0.06, 0.01, 0.0, 0.0}, true)),
                               Distortion{-0.06, 0.01, 0.0, 0.0}},
                              {makeCamera(96, 56, makeIntrinsics(44.0, 57.0, 50.75, 25.25, {}, false)), {}}}
                          : std::vector<SourceDef>{
                                {makeCamera(72, 52, makeIntrinsics(41.0, 38.0, 33.25, 23.75, {}, false)), {}},
                                {makeCamera(64, 64, makeIntrinsics(47.0, 47.0, 31.5, 31.5,
                                                                   Distortion{-0.04, 0.008, 0.0, 0.0}, true)),
                                 Distortion{-0.04, 0.008, 0.0, 0.0}},
                                {makeCamera(80, 48, makeIntrinsics(36.0, 44.0, 41.75, 21.25, {}, false)), {}}};
        const std::vector<Camera> heldOutCameras =
            prospective ? std::vector<Camera>{
                              makeCamera(76, 60, makeIntrinsics(49.5, 43.25, 34.75, 27.25, {}, false)),
                              makeCamera(84, 52, makeIntrinsics(39.75, 51.5, 44.5, 22.75,
                                                                 Distortion{0.05, -0.008, 0.0007, -0.0005},
                                                                 true))}
                        : std::vector<Camera>{
                              makeCamera(64, 48, makeIntrinsics(38.0, 34.0, 27.25, 21.75, {}, false)),
                              makeCamera(68, 44, makeIntrinsics(33.0, 41.0, 36.5, 19.25,
                                                                 Distortion{0.03, -0.005, 0.0, 0.0}, true))};
        const std::vector<Distortion> heldOutDistortion =
            prospective ? std::vector<Distortion>{Distortion{},
                                                  Distortion{0.05, -0.008, 0.0007, -0.0005}}
                        : std::vector<Distortion>{Distortion{}, Distortion{0.03, -0.005, 0.0, 0.0}};

        for (int patternIndex = 0; patternIndex < 2; ++patternIndex) {
            const std::string pattern = patternIndex == 0 ? "smooth" : "fine";
            const auto field = [&](const Vec3& world) {
                return patternIndex == 0 ? smoothField(world, freqScale)
                                         : fineField(world, fineX, fineY);
            };
            struct Prepared {
                Camera camera;
                arcmesh::Pyramid pyramid;
                std::vector<arcmesh::SweepPixel> depth;
            };
            std::vector<Prepared> prepared;
            std::vector<arcmesh::BakeSourceView> views;
            for (const SourceDef& source : sources) {
                Prepared entry;
                entry.camera = source.camera;
                LinearImage image;
                image.width = source.camera.width;
                image.height = source.camera.height;
                image.rgba.assign(image.pixelCount() * 4, 0.0f);
                entry.depth.assign(image.pixelCount(), {});
                for (std::uint32_t y = 0; y < image.height; ++y) {
                    for (std::uint32_t x = 0; x < image.width; ++x) {
                        const std::size_t index = static_cast<std::size_t>(y) * image.width + x;
                        const PlaneQuad::Hit hit =
                            quad.rayHit(integerRay(source.camera, x, y, source.distortion));
                        if (!quad.inside(hit, 0.0)) {
                            continue;
                        }
                        float* pixel = image.pixel(x, y);
                        const float value = static_cast<float>(field(hit.world));
                        pixel[0] = value;
                        pixel[1] = value;
                        pixel[2] = value;
                        pixel[3] = 1.0f;
                        entry.depth[index].valid = true;
                        entry.depth[index].depth = static_cast<float>(hit.depth);
                        entry.depth[index].inverseDepth =
                            hit.depth > 0.0 ? static_cast<float>(1.0 / hit.depth) : 0.0f;
                    }
                }
                entry.pyramid = arcmesh::buildPyramid(std::move(image), 8);
                prepared.push_back(std::move(entry));
            }
            for (const Prepared& entry : prepared) {
                arcmesh::BakeSourceView view;
                view.camera = entry.camera;
                view.pyramid = &entry.pyramid;
                view.depthMap = entry.depth.data();
                views.push_back(view);
            }
            arcmesh::BakeOptions bakeOptions;
            bakeOptions.gutterDilation = 0;
            bakeOptions.levelSeams = false;
            const Texture texture = arcmesh::bakeTexture(mesh, layout, views.data(), views.size(),
                                                         bakeOptions);
            std::uint64_t hash = 1469598103934665603ULL;
            for (const float value : texture.rgb) {
                std::uint32_t bits = 0;
                std::memcpy(&bits, &value, sizeof(bits));
                hash ^= bits;
                hash *= 1099511628211ULL;
            }
            for (const auto flag : texture.valid) {
                hash ^= flag ? 0x9E3779B97F4A7C15ULL : 0xC2B2AE3D27D4EB4FULL;
                hash *= 1099511628211ULL;
            }
            if (patternIndex == 0) {
                bakeHash = hash;
            } else {
                require(hash != 0, "bake hash computed");
            }
            for (std::size_t viewIndex = 0; viewIndex < heldOutCameras.size(); ++viewIndex) {
                const Camera& camera = heldOutCameras[viewIndex];
                const Distortion& distortion = heldOutDistortion[viewIndex];
                const RenderedView view = arcmesh::renderTextured(mesh, layout, texture, camera);
                HeldOutResult result;
                result.pattern = pattern;
                result.view = "h" + std::to_string(viewIndex);
                // Truth coverage + erosion (4-neighbours all truth-covered).
                std::vector<char> truthCovered(static_cast<std::size_t>(camera.width) * camera.height, 0);
                std::vector<float> truthValue(truthCovered.size(), 0.0f);
                for (std::uint32_t y = 0; y < camera.height; ++y) {
                    for (std::uint32_t x = 0; x < camera.width; ++x) {
                        const std::size_t index = static_cast<std::size_t>(y) * camera.width + x;
                        const PlaneQuad::Hit hit = quad.rayHit(integerRay(camera, x, y, distortion));
                        if (quad.inside(hit, 0.0)) {
                            truthCovered[index] = 1;
                            truthValue[index] = static_cast<float>(field(hit.world));
                        }
                    }
                }
                double squaredError = 0.0;
                double absError = 0.0;
                for (std::uint32_t y = 0; y < camera.height; ++y) {
                    for (std::uint32_t x = 0; x < camera.width; ++x) {
                        const std::size_t index = static_cast<std::size_t>(y) * camera.width + x;
                        if (!truthCovered[index]) {
                            continue;
                        }
                        ++result.truthPixels;
                        const bool eroded = x > 0 && y > 0 && x + 1 < camera.width &&
                                            y + 1 < camera.height && truthCovered[index - 1] &&
                                            truthCovered[index + 1] && truthCovered[index - camera.width] &&
                                            truthCovered[index + camera.width];
                        if (!eroded) {
                            continue;
                        }
                        if (view.coverage[index] == 0) {
                            ++result.erodedHoles;
                            continue;
                        }
                        ++result.erodedCovered;
                        const double renderedLum =
                            arcmesh::linearToSrgb(view.rgb[index * 3 + 0]);
                        const double truthLum = arcmesh::linearToSrgb(truthValue[index]);
                        squaredError += (renderedLum - truthLum) * (renderedLum - truthLum);
                        absError += std::fabs(static_cast<double>(view.rgb[index * 3 + 0]) -
                                              static_cast<double>(truthValue[index]));
                    }
                }
                if (result.erodedCovered > 0) {
                    const double mse = squaredError / static_cast<double>(result.erodedCovered);
                    result.psnr = mse > 0.0 ? -10.0 * std::log10(mse) : 100.0;
                    result.mae = absError / static_cast<double>(result.erodedCovered);
                }
                heldOut.push_back(result);
            }
        }
    }

    // JSON report.
    std::ostringstream json;
    json << "{\"config\":\"" << config << "\",\"arm\":\"" << arm << "\",\"scenes\":[";
    for (std::size_t i = 0; i < scenes.size(); ++i) {
        const SceneResult& s = scenes[i];
        if (i > 0) {
            json << ",";
        }
        json << "{\"name\":\"" << s.name << "\",\"pixels\":" << s.pixels << ",\"both\":" << s.both
             << ",\"analyticOnlyInterior\":" << s.analyticOnlyInterior
             << ",\"armOnlyExterior\":" << s.armOnlyExterior << ",\"interior\":" << s.interior
             << ",\"uvMax\":" << num(s.uvMax) << ",\"depthMaxRel\":" << num(s.depthMaxRel)
             << ",\"worldMae\":" << num(s.worldMae) << "}";
    }
    json << "],\"edges\":[";
    for (std::size_t i = 0; i < edges.size(); ++i) {
        const EdgeOutcome& e = edges[i];
        if (i > 0) {
            json << ",";
        }
        json << "{\"name\":\"" << e.name << "\",\"qx\":" << num(e.qx)
             << ",\"displacementX\":" << num(e.displacementX) << ",\"covered\":" << e.covered
             << ",\"targetCovered\":" << (e.targetCovered ? "true" : "false")
             << ",\"depth\":" << num(e.depth) << "}";
    }
    json << "],\"shared\":{\"covered\":" << shared.covered
         << ",\"onDiagonal\":" << shared.onDiagonal
         << ",\"rgbMismatches\":" << shared.rgbMismatches
         << ",\"depthMismatches\":" << shared.depthMismatches
         << ",\"coverageMismatches\":" << shared.coverageMismatches << "}"
         << ",\"occlusion\":{\"interior\":" << occlusion.interior
         << ",\"depthMaxRel\":" << num(occlusion.depthMaxRel)
         << ",\"analyticOnlyInterior\":" << occlusion.analyticOnlyInterior << "}"
         << ",\"synthetic\":{\"compared\":" << synthetic.compared
         << ",\"worst\":" << num(synthetic.worst) << "}"
         << ",\"bakeHashSmooth\":" << bakeHash << ",\"heldOut\":[";
    for (std::size_t i = 0; i < heldOut.size(); ++i) {
        const HeldOutResult& h = heldOut[i];
        if (i > 0) {
            json << ",";
        }
        json << "{\"pattern\":\"" << h.pattern << "\",\"view\":\"" << h.view
             << "\",\"truthPixels\":" << h.truthPixels << ",\"erodedCovered\":" << h.erodedCovered
             << ",\"erodedHoles\":" << h.erodedHoles << ",\"psnr\":" << num(h.psnr)
             << ",\"mae\":" << num(h.mae) << "}";
    }
    json << "]}\n";
    std::cout << json.str();
    return 0;
}
