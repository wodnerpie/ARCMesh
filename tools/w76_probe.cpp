// W76 paired-GLB quality probe (evaluation only; never part of the product).
//
// Two arms differ only in the linked raster.cpp: "base" is the preserved
// pre-fix W75 raster (integer centres + 0.5), "prod" is the production
// raster (integer centres). Every other production source is identical.
//
// Scene (fresh, disjoint dev/prospective parameter tables): a curved main
// plate, a thin occluding bar in front of it, and a separated small plate.
// Bake-source RGB and held-out truth are generated here by an independent
// integer-centre analytic ray caster (own Newton undistortion, own
// Moller-Trumbore over the mesh triangles) -- never by either rasterizer.
// The only rasterizer use on the production path is the production depth
// seam itself: renderUntextured(mesh, camera) -> SweepPixel depth maps
// (mirroring View::finalise in src/app/surface_stage.cpp), then
// bakeTexture, then the actual surface_export.cpp preserve export and
// validateGlb. Held-out cameras are never passed to any bake.
//
// A second bake with analytic (oracle) depth maps gives a fixed-texture
// arm: rendering that one texture through both native rasterizers isolates
// the pure metric/rasterizer shift from any texture change.
#include "app/surface_export.h"
#include "geometry/atlas.h"
#include "geometry/bake.h"
#include "geometry/bvh.h"
#include "geometry/camera.h"
#include "geometry/glb.h"
#include "geometry/math.h"
#include "geometry/metrics.h"
#include "geometry/raster.h"
#include "geometry/se3.h"
#include "geometry/sweep.h"
#include "geometry/texture.h"
#include "image/color.h"
#include "image/linear_image.h"
#include "image/pyramid.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {

using arcmesh::AtlasLayout;
using arcmesh::BakeOptions;
using arcmesh::BakeSourceView;
using arcmesh::BakeStats;
using arcmesh::Camera;
using arcmesh::Intrinsics;
using arcmesh::LinearImage;
using arcmesh::Mat3;
using arcmesh::Mesh;
using arcmesh::RenderedView;
using arcmesh::SweepPixel;
using arcmesh::Texture;
using arcmesh::Vec2;
using arcmesh::Vec3;

[[noreturn]] void fail(const std::string& message)
{
    std::cerr << "w76_probe: " << message << '\n';
    std::exit(1);
}

void require(bool condition, const std::string& message)
{
    if (!condition) {
        fail(message);
    }
}

std::string num(double value)
{
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out.precision(17);
    out << value;
    return out.str();
}

std::uint64_t fnvBytes(std::uint64_t hash, const void* data, std::size_t bytes)
{
    const auto* p = static_cast<const std::uint8_t*>(data);
    for (std::size_t i = 0; i < bytes; ++i) {
        hash ^= p[i];
        hash *= 1099511628211ULL;
    }
    return hash;
}

std::uint64_t fnvDouble(std::uint64_t hash, double value)
{
    return fnvBytes(hash, &value, sizeof(value));
}

std::uint64_t fnvFloat(std::uint64_t hash, float value)
{
    return fnvBytes(hash, &value, sizeof(value));
}

// --- independent distortion (own Newton; never production undistort) ----------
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
        n.x -= (rx * j11 - ry * j01) / determinant;
        n.y -= (ry * j00 - rx * j10) / determinant;
        if (std::fabs(rx) + std::fabs(ry) < 1e-13) {
            break;
        }
    }
    const Vec2 f = distortPoint(n, d);
    residual = std::fabs(f.x - distorted.x) + std::fabs(f.y - distorted.y);
    return n;
}

// --- cameras -------------------------------------------------------------------
struct CamDef {
    std::string name;
    std::uint64_t id = 0;
    Vec3 center;
    Vec3 target;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    double fx = 1.0;
    double fy = 1.0;
    double cx = 0.0;
    double cy = 0.0;
    Distortion distortion;
    bool radial = false;
};

Camera makeCamera(const CamDef& def)
{
    Camera camera;
    camera.id = def.id;
    camera.width = def.width;
    camera.height = def.height;
    camera.intrinsics.model =
        def.radial ? arcmesh::CameraModel::radialTangential : arcmesh::CameraModel::pinhole;
    camera.intrinsics.fx = def.fx;
    camera.intrinsics.fy = def.fy;
    camera.intrinsics.cx = def.cx;
    camera.intrinsics.cy = def.cy;
    camera.intrinsics.k1 = def.distortion.k1;
    camera.intrinsics.k2 = def.distortion.k2;
    camera.intrinsics.p1 = def.distortion.p1;
    camera.intrinsics.p2 = def.distortion.p2;
    camera.intrinsics.k3 = 0.0;
    // Non-identity look-at pose. Rows are (right, down, forward); the world
    // hint (0,-1,0) is "up" because image v increases downwards.
    const Vec3 forward = arcmesh::normalized(def.target - def.center);
    const Vec3 upHint{0.0, -1.0, 0.0};
    Vec3 right = arcmesh::cross(forward, upHint);
    require(arcmesh::norm(right) > 1e-9, "look-at parallel to up hint");
    right = arcmesh::normalized(right);
    const Vec3 down = arcmesh::cross(forward, right);
    Mat3 rotation;
    const Vec3 rows[3] = {right, down, forward};
    for (int r = 0; r < 3; ++r) {
        rotation.m[r * 3 + 0] = rows[r].x;
        rotation.m[r * 3 + 1] = rows[r].y;
        rotation.m[r * 3 + 2] = rows[r].z;
    }
    camera.worldToCamera.rotation = rotation;
    camera.worldToCamera.translation = -(rotation * def.center);
    require(arcmesh::isFinite(camera), "camera finite");
    require(camera.worldToCamera.isApproxRotation(1e-9), "camera rotation orthonormal");
    std::string error;
    require(arcmesh::validateCamera(camera, &error), "camera valid: " + error);
    return camera;
}

// --- mesh -----------------------------------------------------------------------
struct ComponentInfo {
    std::string name;
    std::uint32_t vertexFirst = 0;
    std::uint32_t vertexCount = 0;
    std::uint32_t triFirst = 0;
    std::uint32_t triCount = 0;
};

struct SceneParams {
    // main plate
    std::uint32_t mainNx = 22;
    std::uint32_t mainNy = 15;
    double mainX0 = -2.2, mainX1 = 2.2, mainY0 = -1.5, mainY1 = 1.5;
    double mainCurve = 0.34;
    double mainWave = 0.18;
    double mainWaveFx = 1.3;
    double mainWaveFy = 0.9;
    double mainZ0 = 0.55;
    // thin occluder
    std::uint32_t occNx = 2;
    std::uint32_t occNy = 18;
    double occX0 = -0.10, occX1 = 0.10, occY0 = -1.75, occY1 = 1.75;
    double occZ0 = -0.95, occSlopeY = 0.22, occSlopeX = 0.10;
    // separated small part
    std::uint32_t smallNx = 7;
    std::uint32_t smallNy = 7;
    double smallX0 = 2.48, smallX1 = 3.02, smallY0 = -0.38, smallY1 = 0.38;
    double smallZ0 = 0.15, smallSlopeX = 0.25, smallSlopeY = 0.12;
    // fields / atlas
    double smoothFreqScale = 1.0;
    double fineX = 23.0;
    double fineY = 19.0;
    std::uint32_t atlasTarget = 512;
    double texelsPerUnit = 85.0;
};

void addGrid(Mesh& mesh, std::vector<ComponentInfo>& components, const std::string& name,
             std::uint32_t nx, std::uint32_t ny, double x0, double x1, double y0, double y1,
             const std::function<double(double, double)>& zAt,
             const std::function<double(double, double)>& dzDx,
             const std::function<double(double, double)>& dzDy)
{
    ComponentInfo info;
    info.name = name;
    info.vertexFirst = static_cast<std::uint32_t>(mesh.vertices.size());
    info.triFirst = static_cast<std::uint32_t>(mesh.triangles.size());
    for (std::uint32_t j = 0; j <= ny; ++j) {
        for (std::uint32_t i = 0; i <= nx; ++i) {
            const double x = x0 + (x1 - x0) * static_cast<double>(i) / static_cast<double>(nx);
            const double y = y0 + (y1 - y0) * static_cast<double>(j) / static_cast<double>(ny);
            const Vec3 normal = arcmesh::normalized(Vec3{dzDx(x, y), dzDy(x, y), -1.0});
            mesh.vertices.push_back({{x, y, zAt(x, y)}, normal, 1.0f});
        }
    }
    const auto at = [&](std::uint32_t i, std::uint32_t j) {
        return info.vertexFirst + j * (nx + 1) + i;
    };
    for (std::uint32_t j = 0; j < ny; ++j) {
        for (std::uint32_t i = 0; i < nx; ++i) {
            const std::uint32_t a = at(i, j);
            const std::uint32_t b = at(i + 1, j);
            const std::uint32_t c = at(i + 1, j + 1);
            const std::uint32_t d = at(i, j + 1);
            mesh.triangles.push_back({a, c, b});
            mesh.triangles.push_back({a, d, c});
        }
    }
    info.vertexCount =
        static_cast<std::uint32_t>(mesh.vertices.size()) - info.vertexFirst;
    info.triCount = static_cast<std::uint32_t>(mesh.triangles.size()) - info.triFirst;
    components.push_back(info);
}

std::vector<ComponentInfo> buildMesh(const SceneParams& p, Mesh& mesh)
{
    std::vector<ComponentInfo> components;
    const double halfX = 0.5 * (p.mainX1 - p.mainX0);
    const double midX = 0.5 * (p.mainX1 + p.mainX0);
    addGrid(mesh, components, "main", p.mainNx, p.mainNy, p.mainX0, p.mainX1, p.mainY0, p.mainY1,
            [&](double x, double y) {
                const double xn = (x - midX) / halfX;
                return p.mainZ0 + p.mainCurve * xn * xn +
                       p.mainWave * std::sin(p.mainWaveFx * x) * std::cos(p.mainWaveFy * y);
            },
            [&](double x, double y) {
                const double xn = (x - midX) / halfX;
                return p.mainCurve * 2.0 * xn / halfX +
                       p.mainWave * p.mainWaveFx * std::cos(p.mainWaveFx * x) *
                           std::cos(p.mainWaveFy * y);
            },
            [&](double x, double y) {
                return -p.mainWave * std::sin(p.mainWaveFx * x) * p.mainWaveFy *
                       std::sin(p.mainWaveFy * y);
            });
    addGrid(mesh, components, "thin_occluder", p.occNx, p.occNy, p.occX0, p.occX1, p.occY0,
            p.occY1,
            [&](double x, double y) { return p.occZ0 + p.occSlopeY * y + p.occSlopeX * x; },
            [&](double, double) { return p.occSlopeX; },
            [&](double, double) { return p.occSlopeY; });
    addGrid(mesh, components, "separated_small", p.smallNx, p.smallNy, p.smallX0, p.smallX1,
            p.smallY0, p.smallY1,
            [&](double x, double y) {
                return p.smallZ0 + p.smallSlopeX * (x - 0.5 * (p.smallX0 + p.smallX1)) +
                       p.smallSlopeY * (y - 0.5 * (p.smallY0 + p.smallY1));
            },
            [&](double, double) { return p.smallSlopeX; },
            [&](double, double) { return p.smallSlopeY; });
    return components;
}

// --- albedo fields ---------------------------------------------------------------
std::uint64_t splitmix64(std::uint64_t x)
{
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

double clamp01(double v) { return std::clamp(v, 0.05, 0.95); }

// pattern 0 = smooth, 1 = fine. Component 1 (thin occluder) is inverted so a
// visibility leak against the contrasting background behind it is visible.
Vec3 fieldRgb(const Vec3& w, int component, int pattern, const SceneParams& p)
{
    Vec3 colour;
    if (pattern == 0) {
        const double s = p.smoothFreqScale;
        colour.x = clamp01(0.52 + 0.30 * std::sin(s * (2.1 * w.x + 0.8 * w.y + 0.7 * w.z) + 0.4) *
                                     std::cos(s * (1.7 * w.y - 1.0 * w.x) + 0.3) +
                                 0.10 * std::sin(s * (3.7 * (w.x - w.y) + 0.5 * w.z)));
        colour.y = clamp01(0.50 + 0.30 * std::sin(s * (1.9 * w.y - 1.3 * w.z) + 1.1) *
                                     std::cos(s * (2.3 * w.x + 0.6 * w.y) - 0.2) +
                                 0.10 * std::sin(s * (4.1 * (w.y + 0.5 * w.x))));
        colour.z = clamp01(0.48 + 0.30 * std::sin(s * (2.6 * w.z + 1.2 * w.x) - 0.7) *
                                     std::cos(s * (1.5 * w.x + 2.0 * w.y) + 0.9) +
                                 0.10 * std::cos(s * (3.3 * (w.x + 0.7 * w.z))));
    } else {
        for (int channel = 0; channel < 3; ++channel) {
            const double off = 0.37 * channel - 0.29 * (channel == 1 ? 1.0 : 0.0);
            const auto cellX = static_cast<std::int64_t>(
                std::floor((w.x + 3.0 + off) * p.fineX));
            const auto cellY = static_cast<std::int64_t>(
                std::floor((w.y + 3.0 - off) * p.fineY));
            const auto cellZ = static_cast<std::int64_t>(
                std::floor((w.z + 3.0 + 0.13 * channel) * p.fineX * 0.7));
            const std::uint64_t hash = splitmix64(
                static_cast<std::uint64_t>(cellX) * 0x9E3779B97F4A7C15ULL ^
                static_cast<std::uint64_t>(cellY) * 0xC2B2AE3D27D4EB4FULL ^
                static_cast<std::uint64_t>(cellZ) * 0x165667B19E3779F9ULL ^
                static_cast<std::uint64_t>(channel + 1) * 0x27D4EB2F165667C5ULL);
            const double value =
                0.08 + 0.84 * static_cast<double>(hash >> 11) * (1.0 / 9007199254740992.0);
            if (channel == 0) colour.x = value;
            if (channel == 1) colour.y = value;
            if (channel == 2) colour.z = value;
        }
    }
    if (component == 1) {
        colour = Vec3{1.0 - colour.x, 1.0 - colour.y, 1.0 - colour.z};
    }
    return colour;
}

// --- independent analytic ray casting -------------------------------------------
struct AnalyticFrame {
    Camera camera;
    Distortion distortion;
    std::vector<char> covered;
    std::vector<Vec3> world;
    std::vector<int> component;
    std::vector<std::uint32_t> triangle;
    std::vector<double> camDepth; // camera-z (= ray parameter, dirCam.z == 1)
};

int componentOfTriangle(const std::vector<ComponentInfo>& components, std::size_t tri)
{
    for (std::size_t i = 0; i < components.size(); ++i) {
        if (tri >= components[i].triFirst && tri < components[i].triFirst + components[i].triCount) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

AnalyticFrame analyticFrame(const Mesh& mesh, const std::vector<ComponentInfo>& components,
                            const Camera& camera, const Distortion& distortion)
{
    AnalyticFrame frame;
    frame.camera = camera;
    frame.distortion = distortion;
    const std::size_t pixels = static_cast<std::size_t>(camera.width) * camera.height;
    frame.covered.assign(pixels, 0);
    frame.world.assign(pixels, Vec3{});
    frame.component.assign(pixels, -1);
    frame.triangle.assign(pixels, 0);
    frame.camDepth.assign(pixels, 0.0);
    const Vec3 origin = camera.worldToCamera.center();
    const Mat3 rt = arcmesh::transpose(camera.worldToCamera.rotation);
    for (std::uint32_t y = 0; y < camera.height; ++y) {
        for (std::uint32_t x = 0; x < camera.width; ++x) {
            const std::size_t index = static_cast<std::size_t>(y) * camera.width + x;
            // Integer pixel centre (the convention under test for the oracle).
            Vec2 distorted{(static_cast<double>(x) - camera.intrinsics.cx) / camera.intrinsics.fx,
                           (static_cast<double>(y) - camera.intrinsics.cy) / camera.intrinsics.fy};
            Vec2 nd = distorted;
            if (camera.intrinsics.model == arcmesh::CameraModel::radialTangential &&
                (distortion.k1 != 0.0 || distortion.k2 != 0.0 || distortion.p1 != 0.0 ||
                 distortion.p2 != 0.0)) {
                double residual = 0.0;
                nd = undistortIndependent(distorted, distortion, residual);
                require(residual < 1e-9, "analytic undistortion did not converge");
            }
            const Vec3 dirWorld = rt * Vec3{nd.x, nd.y, 1.0};
            double best = std::numeric_limits<double>::infinity();
            std::uint32_t bestTri = 0;
            double bestU = 0.0, bestV = 0.0;
            for (std::size_t t = 0; t < mesh.triangles.size(); ++t) {
                const auto& tri = mesh.triangles[t];
                const Vec3& a = mesh.vertices[tri[0]].position;
                const Vec3& b = mesh.vertices[tri[1]].position;
                const Vec3& c = mesh.vertices[tri[2]].position;
                const Vec3 e1 = b - a;
                const Vec3 e2 = c - a;
                const Vec3 pvec = arcmesh::cross(dirWorld, e2);
                const double det = arcmesh::dot(e1, pvec);
                if (std::fabs(det) < 1e-14) continue;
                const double inv = 1.0 / det;
                const Vec3 tvec = origin - a;
                const double u = arcmesh::dot(tvec, pvec) * inv;
                if (u < -1e-12 || u > 1.0 + 1e-12) continue;
                const Vec3 qvec = arcmesh::cross(tvec, e1);
                const double v = arcmesh::dot(dirWorld, qvec) * inv;
                if (v < -1e-12 || u + v > 1.0 + 1e-12) continue;
                const double s = arcmesh::dot(e2, qvec) * inv;
                if (s > 1e-9 && s < best) {
                    best = s;
                    bestTri = static_cast<std::uint32_t>(t);
                    bestU = u;
                    bestV = v;
                }
            }
            if (std::isfinite(best)) {
                const auto& tri = mesh.triangles[bestTri];
                const Vec3 a = mesh.vertices[tri[0]].position;
                const Vec3 b = mesh.vertices[tri[1]].position;
                const Vec3 c = mesh.vertices[tri[2]].position;
                frame.covered[index] = 1;
                frame.world[index] = a + (b - a) * bestU + (c - a) * bestV;
                frame.triangle[index] = bestTri;
                frame.component[index] = componentOfTriangle(components, bestTri);
                frame.camDepth[index] = best;
            }
        }
    }
    return frame;
}

LinearImage imageFromFrame(const AnalyticFrame& frame, int pattern, const SceneParams& params)
{
    LinearImage image;
    image.width = frame.camera.width;
    image.height = frame.camera.height;
    image.rgba.assign(image.pixelCount() * 4, 0.0f);
    for (std::size_t i = 0; i < frame.covered.size(); ++i) {
        if (!frame.covered[i]) continue;
        const Vec3 colour = fieldRgb(frame.world[i], frame.component[i], pattern, params);
        float* pixel = image.pixel(static_cast<std::uint32_t>(i % image.width),
                                   static_cast<std::uint32_t>(i / image.width));
        pixel[0] = static_cast<float>(colour.x);
        pixel[1] = static_cast<float>(colour.y);
        pixel[2] = static_cast<float>(colour.z);
        pixel[3] = 1.0f;
    }
    return image;
}

// Production depth seam, mirrored from View::finalise (surface_stage.cpp:103-110)
// with the arm's rasterizer; identical code for both arms.
std::vector<SweepPixel> rasterDepthMap(const Mesh& mesh, const Camera& camera)
{
    const RenderedView depth = arcmesh::renderUntextured(mesh, camera);
    std::vector<SweepPixel> map(depth.depth.size());
    for (std::size_t pixel = 0; pixel < map.size(); ++pixel) {
        map[pixel].valid = depth.coverage[pixel] != 0;
        map[pixel].depth = depth.depth[pixel];
        map[pixel].inverseDepth =
            depth.depth[pixel] > 0.0 ? 1.0 / depth.depth[pixel] : 0.0;
    }
    return map;
}

std::vector<SweepPixel> analyticDepthMap(const AnalyticFrame& frame)
{
    std::vector<SweepPixel> map(frame.covered.size());
    for (std::size_t i = 0; i < map.size(); ++i) {
        map[i].valid = frame.covered[i] != 0;
        map[i].depth = frame.camDepth[i];
        map[i].inverseDepth = frame.camDepth[i] > 0.0 ? 1.0 / frame.camDepth[i] : 0.0;
    }
    return map;
}

std::uint64_t textureHash(const Texture& texture)
{
    std::uint64_t hash = 1469598103934665603ULL;
    hash = fnvDouble(hash, static_cast<double>(texture.width));
    hash = fnvDouble(hash, static_cast<double>(texture.height));
    for (const float value : texture.rgb) hash = fnvFloat(hash, value);
    hash = fnvBytes(hash, texture.valid.data(), texture.valid.size());
    hash = fnvBytes(hash, texture.gutter.data(), texture.gutter.size());
    return hash;
}

std::uint64_t layoutHash(const AtlasLayout& layout)
{
    std::uint64_t hash = 1469598103934665603ULL;
    hash = fnvDouble(hash, static_cast<double>(layout.width));
    hash = fnvDouble(hash, static_cast<double>(layout.height));
    for (const auto& vertex : layout.vertices) {
        hash = fnvDouble(hash, static_cast<double>(vertex.sourceVertex));
        hash = fnvFloat(hash, vertex.uv.u);
        hash = fnvFloat(hash, vertex.uv.v);
    }
    for (const auto& tri : layout.triangles) {
        for (const auto index : tri) hash = fnvDouble(hash, static_cast<double>(index));
    }
    for (const auto& chart : layout.charts) {
        for (const auto rect : chart.rect) hash = fnvDouble(hash, static_cast<double>(rect));
    }
    return hash;
}

void bakeStatsJson(std::ostringstream& out, const BakeStats& s)
{
    out << "{\"texels\":" << s.texels << ",\"validTexels\":" << s.validTexels
        << ",\"gutterTexels\":" << s.gutterTexels << ",\"noViewTexels\":" << s.noViewTexels
        << ",\"rejectedFrustum\":" << s.rejectedFrustum
        << ",\"rejectedBehindCamera\":" << s.rejectedBehindCamera
        << ",\"rejectedBackface\":" << s.rejectedBackface
        << ",\"rejectedOccluded\":" << s.rejectedOccluded
        << ",\"rejectedDisagreement\":" << s.rejectedDisagreement
        << ",\"meanSampleCount\":" << num(s.meanSampleCount)
        << ",\"meanTexelFootprint\":" << num(s.meanTexelFootprint)
        << ",\"seamColourError\":" << num(s.seamColourError)
        << ",\"seamColourErrorBefore\":" << num(s.seamColourErrorBefore)
        << ",\"seamPairs\":" << s.seamPairs << "}";
}

struct NativeViewResult {
    std::size_t truthPixels = 0;
    std::size_t interiorPixels = 0;
    std::size_t interiorMatched = 0;
    std::size_t interiorHoles = 0;
    double psnrInterior = 0.0;
    double maeInterior = 0.0;
    std::size_t allMatched = 0;
    double psnrAll = 0.0;
    double maeAll = 0.0;
    // By-component interior matched (mae linear, count)
    std::array<std::size_t, 3> compMatched{};
    std::array<double, 3> compMae{};
    std::size_t occlusionBandPixels = 0;
    std::size_t occlusionBandMatched = 0;
    double occlusionBandMae = 0.0;
};

double srgbLum(const Vec3& linear)
{
    return 0.2126 * arcmesh::linearToSrgb(static_cast<float>(linear.x)) +
           0.7152 * arcmesh::linearToSrgb(static_cast<float>(linear.y)) +
           0.0722 * arcmesh::linearToSrgb(static_cast<float>(linear.z));
}

NativeViewResult nativeEvalView(const Mesh& mesh, const AtlasLayout& layout,
                                const Texture& texture, const AnalyticFrame& frame, int pattern,
                                const SceneParams& params)
{
    const RenderedView rendered = arcmesh::renderTextured(mesh, layout, texture, frame.camera);
    NativeViewResult result;
    const std::uint32_t w = frame.camera.width;
    const std::uint32_t h = frame.camera.height;
    const auto coveredAt = [&](std::uint32_t x, std::uint32_t y) {
        return frame.covered[static_cast<std::size_t>(y) * w + x] != 0;
    };
    double seInt = 0.0, aeInt = 0.0, seAll = 0.0, aeAll = 0.0, aeBand = 0.0;
    std::array<double, 3> compAe{};
    for (std::uint32_t y = 0; y < h; ++y) {
        for (std::uint32_t x = 0; x < w; ++x) {
            const std::size_t index = static_cast<std::size_t>(y) * w + x;
            if (!frame.covered[index]) continue;
            ++result.truthPixels;
            const int comp = frame.component[index];
            bool interior = x > 0 && y > 0 && x + 1 < w && y + 1 < h;
            bool band = !interior;
            const std::pair<std::int64_t, std::int64_t> neighbours[4] = {
                {1, 0}, {-1, 0}, {0, 1}, {0, -1}};
            for (const auto& nb : neighbours) {
                const std::int64_t nx = static_cast<std::int64_t>(x) + nb.first;
                const std::int64_t ny = static_cast<std::int64_t>(y) + nb.second;
                if (nx < 0 || ny < 0 || nx >= w || ny >= h) {
                    band = true;
                    interior = false;
                    continue;
                }
                const std::size_t nindex =
                    static_cast<std::size_t>(ny) * w + static_cast<std::size_t>(nx);
                if (!frame.covered[nindex] || frame.component[nindex] != comp ||
                    std::fabs(frame.camDepth[nindex] - frame.camDepth[index]) >
                        0.05 * frame.camDepth[index]) {
                    band = true;
                }
                if (!frame.covered[nindex] || frame.component[nindex] != comp) {
                    interior = false;
                }
            }
            if (band) ++result.occlusionBandPixels;
            const bool matched = rendered.coverage[index] != 0;
            const Vec3 truth = fieldRgb(frame.world[index], comp, pattern, params);
            const float* rp = &rendered.rgb[index * 3];
            const Vec3 got{rp[0], rp[1], rp[2]};
            const double maePix = (std::fabs(got.x - truth.x) + std::fabs(got.y - truth.y) +
                                   std::fabs(got.z - truth.z)) /
                                  3.0;
            if (band && matched) {
                ++result.occlusionBandMatched;
                aeBand += maePix;
            }
            if (interior) {
                ++result.interiorPixels;
                if (!matched) {
                    ++result.interiorHoles;
                } else {
                    ++result.interiorMatched;
                    const double d = srgbLum(got) - srgbLum(truth);
                    seInt += d * d;
                    aeInt += maePix;
                    if (comp >= 0 && comp < 3) {
                        result.compMatched[comp]++;
                        compAe[comp] += maePix;
                    }
                }
            }
            if (matched) {
                ++result.allMatched;
                const double d = srgbLum(got) - srgbLum(truth);
                seAll += d * d;
                aeAll += maePix;
            }
        }
    }
    if (result.interiorMatched > 0) {
        const double mse = seInt / static_cast<double>(result.interiorMatched);
        result.psnrInterior = mse > 0.0 ? -10.0 * std::log10(mse) : 100.0;
        result.maeInterior = aeInt / static_cast<double>(result.interiorMatched);
    }
    if (result.allMatched > 0) {
        const double mse = seAll / static_cast<double>(result.allMatched);
        result.psnrAll = mse > 0.0 ? -10.0 * std::log10(mse) : 100.0;
        result.maeAll = aeAll / static_cast<double>(result.allMatched);
    }
    if (result.occlusionBandMatched > 0) {
        result.occlusionBandMae = aeBand / static_cast<double>(result.occlusionBandMatched);
    }
    for (int c = 0; c < 3; ++c) {
        result.compMae[c] = result.compMatched[c] > 0
                                ? compAe[c] / static_cast<double>(result.compMatched[c])
                                : 0.0;
    }
    return result;
}

void cameraJson(std::ostringstream& out, const Camera& camera)
{
    const Vec3 center = camera.worldToCamera.center();
    out << "{\"id\":" << camera.id << ",\"width\":" << camera.width
        << ",\"height\":" << camera.height << ",\"model\":"
        << static_cast<std::uint32_t>(camera.intrinsics.model)
        << ",\"fx\":" << num(camera.intrinsics.fx) << ",\"fy\":" << num(camera.intrinsics.fy)
        << ",\"cx\":" << num(camera.intrinsics.cx) << ",\"cy\":" << num(camera.intrinsics.cy)
        << ",\"k1\":" << num(camera.intrinsics.k1) << ",\"k2\":" << num(camera.intrinsics.k2)
        << ",\"p1\":" << num(camera.intrinsics.p1) << ",\"p2\":" << num(camera.intrinsics.p2)
        << ",\"k3\":" << num(camera.intrinsics.k3) << ",\"rotation\":[";
    for (int i = 0; i < 9; ++i) {
        if (i) out << ",";
        out << num(camera.worldToCamera.rotation.m[i]);
    }
    out << "],\"translation\":[";
    out << num(camera.worldToCamera.translation.x) << "," << num(camera.worldToCamera.translation.y)
        << "," << num(camera.worldToCamera.translation.z) << "],\"center\":[";
    out << num(center.x) << "," << num(center.y) << "," << num(center.z) << "]}";
}

} // namespace

int main(int argc, char** argv)
{
    std::string config = "prospective";
    std::string arm = "prod";
    std::filesystem::path outdir;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string key = argv[i];
        if (key == "--config") config = argv[i + 1];
        else if (key == "--arm") arm = argv[i + 1];
        else if (key == "--outdir") outdir = argv[i + 1];
        else fail("unknown argument " + key);
    }
    const bool prospective = config == "prospective";
    require(prospective || config == "dev", "unknown config");
    require(arm == "base" || arm == "prod", "unknown arm");
    require(!outdir.empty(), "--outdir required");
    std::filesystem::create_directories(outdir);

    SceneParams params;
    std::vector<CamDef> bakeDefs;
    std::vector<CamDef> heldDefs;
    if (prospective) {
        bakeDefs = {
            {"bake0_front", 1, {0.0, -0.1, -5.2}, {0.0, 0.0, 0.35}, 132, 96, 118.0, 112.0, 64.25, 46.75, {}, false},
            {"bake1_left_up", 2, {-2.6, -1.4, -4.4}, {0.0, 0.0, 0.3}, 128, 92, 105.0, 118.0, 62.5, 44.25, {}, false},
            {"bake2_right_low_radial", 3, {2.4, 1.5, -4.6}, {0.1, 0.0, 0.3}, 136, 96, 112.0, 104.0, 67.75, 47.5, {-0.08, 0.02, 0.0, 0.0}, true},
            {"bake3_up_tilt", 4, {0.7, -2.4, -4.2}, {0.0, 0.0, 0.4}, 124, 94, 122.0, 98.0, 60.25, 45.75, {}, false},
            {"bake4_left_low_radial", 5, {-2.2, 1.8, -4.8}, {-0.1, 0.0, 0.3}, 140, 92, 96.0, 110.0, 69.5, 44.5, {0.06, -0.01, 0.0, 0.0}, true},
            {"bake5_right_up", 6, {2.8, -1.2, -4.0}, {0.2, 0.0, 0.3}, 120, 90, 108.0, 124.0, 58.75, 43.25, {}, false},
        };
        heldDefs = {
            {"held0", 101, {-1.3, 0.9, -5.0}, {0.0, 0.0, 0.35}, 128, 96, 114.0, 106.0, 63.5, 47.25, {}, false},
            {"held1_radial", 102, {1.6, -1.9, -4.5}, {0.0, 0.0, 0.35}, 124, 92, 100.0, 116.0, 61.75, 45.5, {-0.05, 0.01, 0.0008, -0.0004}, true},
            {"held2", 103, {0.2, 2.2, -4.7}, {0.0, 0.0, 0.3}, 136, 98, 126.0, 102.0, 66.25, 48.75, {}, false},
        };
    } else {
        params.mainNx = 16; params.mainNy = 11;
        params.mainX0 = -1.9; params.mainX1 = 1.9; params.mainY0 = -1.3; params.mainY1 = 1.3;
        params.mainCurve = 0.25; params.mainWave = 0.14;
        params.mainWaveFx = 1.7; params.mainWaveFy = 1.1; params.mainZ0 = 0.45;
        params.occNx = 2; params.occNy = 14;
        params.occX0 = 0.28; params.occX1 = 0.44; params.occY0 = -1.45; params.occY1 = 1.45;
        params.occZ0 = -0.75; params.occSlopeY = 0.18; params.occSlopeX = -0.08;
        params.smallNx = 6; params.smallNy = 6;
        params.smallX0 = -2.75; params.smallX1 = -2.25; params.smallY0 = 0.55; params.smallY1 = 1.05;
        params.smallZ0 = 0.05; params.smallSlopeX = 0.18; params.smallSlopeY = -0.10;
        params.smoothFreqScale = 0.72;
        params.fineX = 15.0; params.fineY = 12.5;
        params.atlasTarget = 384;
        params.texelsPerUnit = 62.0;
        bakeDefs = {
            {"bake0_front", 1, {0.2, 0.3, -4.6}, {0.0, 0.0, 0.3}, 112, 84, 96.0, 90.0, 54.25, 40.75, {}, false},
            {"bake1_left", 2, {-2.1, -1.0, -3.9}, {0.0, 0.0, 0.25}, 108, 80, 88.0, 98.0, 52.5, 38.25, {}, false},
            {"bake2_right_radial", 3, {2.0, 1.1, -4.1}, {0.0, 0.0, 0.25}, 116, 84, 92.0, 86.0, 57.75, 41.5, {-0.06, 0.015, 0.0, 0.0}, true},
            {"bake3_up", 4, {-0.6, -2.0, -3.8}, {0.0, 0.0, 0.35}, 104, 82, 100.0, 82.0, 50.25, 39.75, {}, false},
            {"bake4_low_radial", 5, {1.7, 1.9, -4.3}, {0.0, 0.0, 0.25}, 120, 80, 80.0, 92.0, 59.5, 38.5, {0.05, -0.008, 0.0, 0.0}, true},
            {"bake5_right_up", 6, {2.3, -1.5, -3.7}, {0.1, 0.0, 0.25}, 102, 78, 90.0, 102.0, 49.75, 37.25, {}, false},
        };
        heldDefs = {
            {"held0", 101, {-1.0, 1.2, -4.4}, {0.0, 0.0, 0.3}, 108, 82, 94.0, 88.0, 53.5, 40.25, {}, false},
            {"held1_radial", 102, {1.3, -1.6, -4.0}, {0.0, 0.0, 0.3}, 104, 80, 84.0, 97.0, 51.75, 38.5, {-0.04, 0.008, 0.0006, -0.0003}, true},
            {"held2", 103, {-0.3, 1.8, -4.2}, {0.0, 0.0, 0.25}, 114, 84, 104.0, 86.0, 56.25, 41.75, {}, false},
        };
    }

    Mesh mesh;
    const std::vector<ComponentInfo> components = buildMesh(params, mesh);
    require(mesh.vertices.size() > 100 && mesh.triangles.size() > 100, "mesh built");

    // Shared fixed production atlas (identical sources both arms; density is
    // fixed per config so the arm's depth maps cannot change the layout).
    arcmesh::AtlasOptions atlasOptions;
    atlasOptions.targetAtlasSize = params.atlasTarget;
    atlasOptions.maxAtlasSize = 8192;
    atlasOptions.gutter = 4;
    atlasOptions.texelsPerUnit = params.texelsPerUnit;
    const AtlasLayout layout = arcmesh::buildAtlasCompact(mesh, atlasOptions);
    std::string atlasError;
    const bool atlasOk = arcmesh::validateAtlas(layout, &atlasError);
    require(atlasOk, "atlas valid: " + atlasError);
    const std::uint64_t layoutHashValue = layoutHash(layout);

    std::vector<Camera> bakeCameras;
    for (const auto& def : bakeDefs) bakeCameras.push_back(makeCamera(def));
    std::vector<Camera> heldCameras;
    for (const auto& def : heldDefs) heldCameras.push_back(makeCamera(def));

    // Analytic frames (independent oracle) for every camera, once.
    std::vector<AnalyticFrame> bakeFrames;
    for (std::size_t i = 0; i < bakeCameras.size(); ++i) {
        bakeFrames.push_back(analyticFrame(mesh, components, bakeCameras[i], bakeDefs[i].distortion));
    }
    std::vector<AnalyticFrame> heldFrames;
    for (std::size_t i = 0; i < heldCameras.size(); ++i) {
        heldFrames.push_back(analyticFrame(mesh, components, heldCameras[i], heldDefs[i].distortion));
    }

    // Depth maps: arm raster (production seam) and analytic oracle.
    struct PreparedView {
        Camera camera;
        AnalyticFrame const* frame = nullptr;
        std::vector<SweepPixel> rasterDepth;
        std::vector<SweepPixel> analyticDepth;
    };
    std::vector<PreparedView> prepared;
    for (std::size_t i = 0; i < bakeCameras.size(); ++i) {
        PreparedView entry;
        entry.camera = bakeCameras[i];
        entry.frame = &bakeFrames[i];
        entry.rasterDepth = rasterDepthMap(mesh, bakeCameras[i]);
        entry.analyticDepth = analyticDepthMap(bakeFrames[i]);
        prepared.push_back(std::move(entry));
    }

    // Depth diagnostics: raster depth vs analytic oracle per bake view.
    struct DepthDiag {
        std::size_t rasterCovered = 0, analyticCovered = 0, coverageDiff = 0, bothCovered = 0;
        std::size_t depthDiffPixels = 0;
        double maxRelBoth = 0.0;
        std::size_t bandPixels = 0, bandCoverageDiff = 0, bandDepthDiff = 0;
    };
    std::vector<DepthDiag> depthDiags;
    for (std::size_t v = 0; v < prepared.size(); ++v) {
        const AnalyticFrame& frame = bakeFrames[v];
        DepthDiag d;
        const std::uint32_t w = frame.camera.width;
        const std::uint32_t h = frame.camera.height;
        for (std::uint32_t y = 0; y < h; ++y) {
            for (std::uint32_t x = 0; x < w; ++x) {
                const std::size_t index = static_cast<std::size_t>(y) * w + x;
                const bool rasterCov = prepared[v].rasterDepth[index].valid;
                const bool analyticCov = frame.covered[index] != 0;
                d.rasterCovered += rasterCov ? 1 : 0;
                d.analyticCovered += analyticCov ? 1 : 0;
                if (rasterCov != analyticCov) ++d.coverageDiff;
                bool depthDiff = false;
                if (rasterCov && analyticCov) {
                    ++d.bothCovered;
                    const double rel = std::fabs(prepared[v].rasterDepth[index].depth -
                                                 frame.camDepth[index]) /
                                       frame.camDepth[index];
                    d.maxRelBoth = std::max(d.maxRelBoth, rel);
                    depthDiff = rel > 1e-6;
                    if (depthDiff) ++d.depthDiffPixels;
                }
                bool band = false;
                if (analyticCov) {
                    const std::pair<std::int64_t, std::int64_t> neighbours[4] = {
                        {1, 0}, {-1, 0}, {0, 1}, {0, -1}};
                    for (const auto& nb : neighbours) {
                        const std::int64_t nx = static_cast<std::int64_t>(x) + nb.first;
                        const std::int64_t ny = static_cast<std::int64_t>(y) + nb.second;
                        if (nx < 0 || ny < 0 || nx >= w || ny >= h) { band = true; continue; }
                        const std::size_t nindex =
                            static_cast<std::size_t>(ny) * w + static_cast<std::size_t>(nx);
                        if (!frame.covered[nindex] ||
                            frame.component[nindex] != frame.component[index] ||
                            std::fabs(frame.camDepth[nindex] - frame.camDepth[index]) >
                                0.05 * frame.camDepth[index]) {
                            band = true;
                        }
                    }
                }
                if (band) {
                    ++d.bandPixels;
                    if (rasterCov != analyticCov) ++d.bandCoverageDiff;
                    if (depthDiff) ++d.bandDepthDiff;
                }
            }
        }
        depthDiags.push_back(d);
    }

    // Visibility-reason diagnostic over covered texels, per bake view:
    // production testVisibility with the arm depth map vs the analytic map.
    arcmesh::TriangleBvh bvh;
    bvh.build(mesh);
    BakeOptions prodBakeOptions; // production defaults via surface_stage bakeAtlas (gutter only)
    prodBakeOptions.gutterDilation = 4;
    struct VisCounts {
        std::array<std::size_t, 6> meshMode{};
        std::array<std::size_t, 6> analyticMode{};
        std::size_t reasonDiff = 0;
        std::size_t tested = 0;
    };
    VisCounts vis;
    {
        std::vector<std::uint8_t> coveredTexel(layout.width * layout.height, 0);
        for (std::size_t slot = 0; slot < layout.triangles.size(); ++slot) {
            const auto& uvTri = layout.triangles[slot];
            const auto& c0 = layout.vertices[uvTri[0]];
            const auto& c1 = layout.vertices[uvTri[1]];
            const auto& c2 = layout.vertices[uvTri[2]];
            const double det = (c1.uv.u - c0.uv.u) * (c2.uv.v - c0.uv.v) -
                               (c2.uv.u - c0.uv.u) * (c1.uv.v - c0.uv.v);
            if (!(std::fabs(det) > 0.0)) continue;
            const double invDet = 1.0 / det;
            const Vec3 p0 = mesh.vertices[c0.sourceVertex].position;
            const Vec3 p1 = mesh.vertices[c1.sourceVertex].position;
            const Vec3 p2 = mesh.vertices[c2.sourceVertex].position;
            const Vec3 n0 = mesh.vertices[c0.sourceVertex].normal;
            const Vec3 n1 = mesh.vertices[c1.sourceVertex].normal;
            const Vec3 n2 = mesh.vertices[c2.sourceVertex].normal;
            const double minU = std::min(c0.uv.u, std::min(c1.uv.u, c2.uv.u));
            const double maxU = std::max(c0.uv.u, std::max(c1.uv.u, c2.uv.u));
            const double minV = std::min(c0.uv.v, std::min(c1.uv.v, c2.uv.v));
            const double maxV = std::max(c0.uv.v, std::max(c1.uv.v, c2.uv.v));
            const auto firstX = std::max<std::int64_t>(
                0, static_cast<std::int64_t>(std::floor(minU * layout.width - 0.5)));
            const auto lastX = std::min<std::int64_t>(
                static_cast<std::int64_t>(layout.width) - 1,
                static_cast<std::int64_t>(std::ceil(maxU * layout.width - 0.5)));
            const auto firstY = std::max<std::int64_t>(
                0, static_cast<std::int64_t>(std::floor(minV * layout.height - 0.5)));
            const auto lastY = std::min<std::int64_t>(
                static_cast<std::int64_t>(layout.height) - 1,
                static_cast<std::int64_t>(std::ceil(maxV * layout.height - 0.5)));
            const std::uint32_t sourceTri =
                slot < layout.chartTriangles.size() ? layout.chartTriangles[slot] : 0;
            for (std::int64_t ty = firstY; ty <= lastY; ++ty) {
                const double v = (static_cast<double>(ty) + 0.5) / layout.height;
                for (std::int64_t tx = firstX; tx <= lastX; ++tx) {
                    const double u = (static_cast<double>(tx) + 0.5) / layout.width;
                    const double baryB = ((c2.uv.v - c0.uv.v) * (u - c0.uv.u) -
                                          (c2.uv.u - c0.uv.u) * (v - c0.uv.v)) * invDet;
                    const double baryC = ((c1.uv.u - c0.uv.u) * (v - c0.uv.v) -
                                          (c1.uv.v - c0.uv.v) * (u - c0.uv.u)) * invDet;
                    const double baryA = 1.0 - baryB - baryC;
                    if (!(baryA >= 0.0) || !(baryB >= 0.0) || !(baryC >= 0.0)) continue;
                    const std::size_t texel =
                        static_cast<std::size_t>(ty) * layout.width + static_cast<std::size_t>(tx);
                    if (coveredTexel[texel]) continue;
                    coveredTexel[texel] = 1;
                    const Vec3 world = p0 * baryA + p1 * baryB + p2 * baryC;
                    Vec3 normal = n0 * baryA + n1 * baryB + n2 * baryC;
                    if (arcmesh::norm(normal) > 0.0) normal = arcmesh::normalized(normal);
                    arcmesh::VisibilityContext context;
                    context.mesh = &bvh;
                    context.surface = &mesh;
                    context.skipTriangle = sourceTri;
                    for (std::size_t viewIndex = 0; viewIndex < prepared.size(); ++viewIndex) {
                        BakeSourceView ownView;
                        ownView.camera = prepared[viewIndex].camera;
                        ownView.depthMap = prepared[viewIndex].rasterDepth.data();
                        BakeSourceView anaView;
                        anaView.camera = prepared[viewIndex].camera;
                        anaView.depthMap = prepared[viewIndex].analyticDepth.data();
                        const auto reasonOwn = arcmesh::testVisibility(
                            ownView, world, normal, prodBakeOptions, &context);
                        const auto reasonAna = arcmesh::testVisibility(
                            anaView, world, normal, prodBakeOptions, &context);
                        vis.meshMode[static_cast<std::size_t>(reasonOwn)]++;
                        vis.analyticMode[static_cast<std::size_t>(reasonAna)]++;
                        if (reasonOwn != reasonAna) ++vis.reasonDiff;
                        ++vis.tested;
                    }
                }
            }
        }
    }

    std::ostringstream json;
    json << "{\"config\":\"" << config << "\",\"arm\":\"" << arm << "\"";
    json << ",\"params\":{\"smoothFreqScale\":" << num(params.smoothFreqScale)
         << ",\"fineX\":" << num(params.fineX) << ",\"fineY\":" << num(params.fineY)
         << ",\"atlasTarget\":" << params.atlasTarget
         << ",\"texelsPerUnit\":" << num(params.texelsPerUnit) << "}";
    // Mesh (exported for the external evaluator's topology/component mapping)
    json << ",\"mesh\":{\"vertices\":" << mesh.vertices.size()
         << ",\"triangles\":" << mesh.triangles.size() << ",\"positions\":[";
    for (std::size_t i = 0; i < mesh.vertices.size(); ++i) {
        if (i) json << ",";
        const Vec3& p = mesh.vertices[i].position;
        json << "[" << num(p.x) << "," << num(p.y) << "," << num(p.z) << "]";
    }
    json << "],\"triangleIndices\":[";
    for (std::size_t i = 0; i < mesh.triangles.size(); ++i) {
        if (i) json << ",";
        json << "[" << mesh.triangles[i][0] << "," << mesh.triangles[i][1] << ","
             << mesh.triangles[i][2] << "]";
    }
    json << "],\"components\":[";
    for (std::size_t i = 0; i < components.size(); ++i) {
        if (i) json << ",";
        const auto& c = components[i];
        json << "{\"name\":\"" << c.name << "\",\"vertexFirst\":" << c.vertexFirst
             << ",\"vertexCount\":" << c.vertexCount << ",\"triFirst\":" << c.triFirst
             << ",\"triCount\":" << c.triCount << "}";
    }
    json << "]}";
    // Atlas
    json << ",\"atlas\":{\"width\":" << layout.width << ",\"height\":" << layout.height
         << ",\"requested\":" << layout.requestedAtlasSize << ",\"charts\":" << layout.charts.size()
         << ",\"texelsPerUnit\":" << num(layout.texelsPerUnit)
         << ",\"coverage\":" << num(layout.coverage)
         << ",\"maxDistortion\":" << num(layout.maxDistortion)
         << ",\"meanDistortion\":" << num(layout.meanDistortion)
         << ",\"flippedTriangles\":" << layout.flippedTriangles
         << ",\"duplicateVertices\":" << layout.duplicateVertices
         << ",\"gutter\":" << layout.gutter << ",\"hash\":" << layoutHashValue
         << ",\"validateOk\":true" << "}";
    // Cameras
    json << ",\"bakeCameras\":[";
    for (std::size_t i = 0; i < bakeCameras.size(); ++i) {
        if (i) json << ",";
        cameraJson(json, bakeCameras[i]);
    }
    json << "],\"heldCameras\":[";
    for (std::size_t i = 0; i < heldCameras.size(); ++i) {
        if (i) json << ",";
        cameraJson(json, heldCameras[i]);
    }
    json << "]";
    // Depth diagnostics
    json << ",\"depthDiag\":[";
    for (std::size_t i = 0; i < depthDiags.size(); ++i) {
        if (i) json << ",";
        const auto& d = depthDiags[i];
        json << "{\"view\":" << i << ",\"rasterCovered\":" << d.rasterCovered
             << ",\"analyticCovered\":" << d.analyticCovered
             << ",\"coverageDiff\":" << d.coverageDiff << ",\"bothCovered\":" << d.bothCovered
             << ",\"depthDiffPixels\":" << d.depthDiffPixels
             << ",\"maxRelBothCovered\":" << num(d.maxRelBoth)
             << ",\"bandPixels\":" << d.bandPixels
             << ",\"bandCoverageDiff\":" << d.bandCoverageDiff
             << ",\"bandDepthDiffPixels\":" << d.bandDepthDiff << "}";
    }
    json << "]";
    // Visibility diagnostic
    json << ",\"visibilityDiag\":{\"testedTexelViews\":" << vis.tested << ",\"reasonDiff\":"
         << vis.reasonDiff << ",\"meshMode\":[";
    for (int i = 0; i < 6; ++i) { if (i) json << ","; json << vis.meshMode[i]; }
    json << "],\"analyticMode\":[";
    for (int i = 0; i < 6; ++i) { if (i) json << ","; json << vis.analyticMode[i]; }
    json << "]}";
    // Truth samples for the external field-formula check (smooth pattern).
    {
        json << ",\"truthSamples\":[";
        bool first = true;
        for (std::size_t hi = 0; hi < heldFrames.size(); ++hi) {
            const auto& frame = heldFrames[hi];
            const std::uint32_t coords[3][2] = {
                {frame.camera.width / 4, frame.camera.height / 4},
                {frame.camera.width / 2, frame.camera.height / 2},
                {3 * frame.camera.width / 4, frame.camera.height / 3}};
            for (const auto& xy : coords) {
                const std::size_t index =
                    static_cast<std::size_t>(xy[1]) * frame.camera.width + xy[0];
                if (!frame.covered[index]) continue;
                const Vec3 truth = fieldRgb(frame.world[index], frame.component[index], 0, params);
                const Vec3& w = frame.world[index];
                if (!first) json << ",";
                first = false;
                json << "{\"view\":" << hi << ",\"x\":" << xy[0] << ",\"y\":" << xy[1]
                     << ",\"world\":[" << num(w.x) << "," << num(w.y) << "," << num(w.z)
                     << "],\"component\":" << frame.component[index] << ",\"rgb\":["
                     << num(truth.x) << "," << num(truth.y) << "," << num(truth.z) << "]}";
            }
        }
        json << "]";
    }

    // Patterns.
    const char* patternNames[2] = {"smooth", "fine"};
    json << ",\"patterns\":{";
    for (int pattern = 0; pattern < 2; ++pattern) {
        if (pattern) json << ",";
        json << "\"" << patternNames[pattern] << "\":{";
        // Pyramids per bake view from analytic RGB (production finalise level).
        struct PatternView {
            arcmesh::Pyramid pyramid;
        };
        std::vector<PatternView> patternViews;
        for (std::size_t i = 0; i < prepared.size(); ++i) {
            PatternView entry;
            LinearImage image = imageFromFrame(bakeFrames[i], pattern, params);
            entry.pyramid = arcmesh::buildPyramid(std::move(image), 32);
            patternViews.push_back(std::move(entry));
        }
        std::vector<BakeSourceView> viewsMesh;
        std::vector<BakeSourceView> viewsAnalytic;
        for (std::size_t i = 0; i < prepared.size(); ++i) {
            BakeSourceView vm;
            vm.camera = prepared[i].camera;
            vm.pyramid = &patternViews[i].pyramid;
            vm.depthMap = prepared[i].rasterDepth.data();
            viewsMesh.push_back(vm);
            BakeSourceView va;
            va.camera = prepared[i].camera;
            va.pyramid = &patternViews[i].pyramid;
            va.depthMap = prepared[i].analyticDepth.data();
            viewsAnalytic.push_back(va);
        }
        BakeStats statsMesh, statsAnalytic;
        const Texture textureMesh = arcmesh::bakeTexture(mesh, layout, viewsMesh.data(),
                                                         viewsMesh.size(), prodBakeOptions,
                                                         &statsMesh);
        const Texture textureAnalytic = arcmesh::bakeTexture(
            mesh, layout, viewsAnalytic.data(), viewsAnalytic.size(), prodBakeOptions,
            &statsAnalytic);
        // Own (raster-depth) vs analytic-depth texture difference.
        std::size_t validDiff = 0, rgbExactDiff = 0;
        double maxAbsDiff = 0.0;
        for (std::size_t i = 0; i < textureMesh.texelCount(); ++i) {
            if (textureMesh.valid[i] != textureAnalytic.valid[i]) ++validDiff;
            for (int c = 0; c < 3; ++c) {
                const float a = textureMesh.rgb[i * 3 + c];
                const float b = textureAnalytic.rgb[i * 3 + c];
                if (a != b) ++rgbExactDiff;
                maxAbsDiff = std::max(maxAbsDiff, static_cast<double>(std::fabs(a - b)));
            }
        }
        std::size_t meshValid = 0, meshGutter = 0;
        for (std::size_t i = 0; i < textureMesh.texelCount(); ++i) {
            meshValid += textureMesh.valid[i] != 0 ? 1 : 0;
            meshGutter += textureMesh.gutter[i] != 0 ? 1 : 0;
        }
        json << "\"meshBake\":{\"stats\":";
        bakeStatsJson(json, statsMesh);
        json << ",\"hash\":" << textureHash(textureMesh) << ",\"validCount\":" << meshValid
             << ",\"gutterCount\":" << meshGutter << "}";
        json << ",\"analyticBake\":{\"stats\":";
        bakeStatsJson(json, statsAnalytic);
        json << ",\"hash\":" << textureHash(textureAnalytic) << "}";
        json << ",\"ownVsAnalytic\":{\"validDiffTexels\":" << validDiff
             << ",\"rgbExactDiffChannels\":" << rgbExactDiff
             << ",\"maxAbsRgbDiff\":" << num(maxAbsDiff) << "}";

        // Production texture metrics (W72-style coverage/leakage/sharpness/seam)
        // on the raster-depth bake, with held-out analytic truth images.
        std::vector<LinearImage> heldTruthImages;
        std::vector<arcmesh::HeldOutView> heldViews;
        for (std::size_t hi = 0; hi < heldFrames.size(); ++hi) {
            heldTruthImages.push_back(imageFromFrame(heldFrames[hi], pattern, params));
        }
        for (std::size_t hi = 0; hi < heldFrames.size(); ++hi) {
            arcmesh::HeldOutView hv;
            hv.camera = heldCameras[hi];
            hv.image = &heldTruthImages[hi];
            heldViews.push_back(hv);
        }
        const arcmesh::TextureMetrics metrics = arcmesh::evaluateTexture(
            mesh, layout, textureMesh, viewsMesh.data(), viewsMesh.size(), heldViews.data(),
            heldViews.size());
        json << ",\"metrics\":{\"coverage\":" << num(metrics.coverage)
             << ",\"coverageOfTriangleTexels\":"
             << num(metrics.coverageFractionOfTexelsInsideTriangles)
             << ",\"rectFillFraction\":" << num(metrics.rectFillFraction)
             << ",\"observedTexels\":" << metrics.observedTexels
             << ",\"triangleTexels\":" << metrics.triangleTexels
             << ",\"leakedTexels\":" << metrics.leakedTexels
             << ",\"leakedFromOcclusion\":" << metrics.leakedTexelsFromOcclusion
             << ",\"leakageFraction\":" << num(metrics.leakageFraction)
             << ",\"sharpnessRatio\":" << num(metrics.sharpnessRatio)
             << ",\"sharpnessPairs\":" << metrics.sharpnessPairs
             << ",\"seamErrorMean\":" << num(metrics.seamErrorMean)
             << ",\"seamSamples\":" << metrics.seamSamples
             << ",\"distortionMax\":" << num(metrics.chartDistortionMax)
             << ",\"distortionMean\":" << num(metrics.chartDistortionMean)
             << ",\"heldOutPixels\":" << metrics.heldOutPixels
             << ",\"heldOutPsnr\":" << num(metrics.heldOutPsnr)
             << ",\"heldOutSsim\":" << num(metrics.heldOutSsim)
             << ",\"heldOutMae\":" << num(metrics.heldOutMeanAbsError) << "}";

        // Native held-out evaluation: fixed analytic texture (cross-rasterizer)
        // and own raster-depth texture.
        const auto emitNative = [&](const char* key, const Texture& texture) {
            json << ",\"" << key << "\":[";
            for (std::size_t hi = 0; hi < heldFrames.size(); ++hi) {
                if (hi) json << ",";
                const NativeViewResult r =
                    nativeEvalView(mesh, layout, texture, heldFrames[hi], pattern, params);
                json << "{\"view\":" << hi << ",\"truthPixels\":" << r.truthPixels
                     << ",\"interiorPixels\":" << r.interiorPixels
                     << ",\"interiorMatched\":" << r.interiorMatched
                     << ",\"interiorHoles\":" << r.interiorHoles
                     << ",\"psnrInterior\":" << num(r.psnrInterior)
                     << ",\"maeInterior\":" << num(r.maeInterior)
                     << ",\"allMatched\":" << r.allMatched << ",\"psnrAll\":" << num(r.psnrAll)
                     << ",\"maeAll\":" << num(r.maeAll)
                     << ",\"compMatched\":[" << r.compMatched[0] << "," << r.compMatched[1]
                     << "," << r.compMatched[2] << "],\"compMae\":[" << num(r.compMae[0]) << ","
                     << num(r.compMae[1]) << "," << num(r.compMae[2]) << "]"
                     << ",\"occlusionBandPixels\":" << r.occlusionBandPixels
                     << ",\"occlusionBandMatched\":" << r.occlusionBandMatched
                     << ",\"occlusionBandMae\":" << num(r.occlusionBandMae) << "}";
            }
            json << "]";
        };
        emitNative("nativeFixed", textureAnalytic);
        emitNative("nativeOwn", textureMesh);

        // Actual production preserve export of the raster-depth bake.
        const std::filesystem::path glbPath =
            outdir / (std::string("w76_") + patternNames[pattern] + "_" + arm + ".glb");
        arcmesh::app::surface::GlbRequest request;
        request.output = glbPath;
        request.exportPolicy = "preserve";
        request.metricScale = false;
        for (const auto& camera : bakeCameras) request.textureSourceIds.push_back(camera.id);
        const auto exported =
            arcmesh::app::surface::exportGlbChecked(mesh, layout, textureMesh, request);
        require(exported.ok, "preserve export refused: " + exported.refusal);
        const arcmesh::GlbValidation validation = arcmesh::validateGlb(glbPath);
        const arcmesh::GlbGeometry geometry = arcmesh::readGlbGeometry(glbPath);
        std::uint64_t pngHash = fnvBytes(1469598103934665603ULL, geometry.png.data(), geometry.png.size());
        std::uint64_t posHash = 1469598103934665603ULL;
        for (const Vec3& p : geometry.positions) {
            posHash = fnvDouble(posHash, p.x); posHash = fnvDouble(posHash, p.y); posHash = fnvDouble(posHash, p.z);
        }
        std::uint64_t uvHash = 1469598103934665603ULL;
        for (const auto& uv : geometry.uvs) {
            uvHash = fnvFloat(uvHash, uv.u); uvHash = fnvFloat(uvHash, uv.v);
        }
        json << ",\"glb\":{\"path\":\"" << glbPath.generic_string() << "\""
             << ",\"bytes\":" << exported.report.bytes
             << ",\"vertices\":" << exported.report.vertices
             << ",\"triangles\":" << exported.report.triangles
             << ",\"textureWidth\":" << exported.report.textureWidth
             << ",\"textureHeight\":" << exported.report.textureHeight
             << ",\"pngBytes\":" << exported.report.pngBytes
             << ",\"pngHash\":" << pngHash << ",\"posHash\":" << posHash
             << ",\"uvHash\":" << uvHash << ",\"indicesCount\":" << geometry.indices.size()
             << ",\"indicesUint16\":" << (exported.report.indicesUint16 ? "true" : "false")
             << ",\"inferredFaces\":" << exported.report.inferredFaces
             << ",\"orientationFlips\":" << exported.orientation.flippedFaces
             << ",\"misorientedBefore\":" << exported.orientation.misorientedEdgesBefore
             << ",\"misorientedAfter\":" << exported.orientation.misorientedEdgesAfter
             << ",\"nonManifold\":" << exported.orientation.nonManifoldEdges
             << ",\"warnings\":[";
        for (std::size_t i = 0; i < exported.report.warnings.size(); ++i) {
            if (i) json << ",";
            json << "\"" << exported.report.warnings[i] << "\"";
        }
        json << "],\"validate\":{\"ok\":" << (validation.ok ? "true" : "false")
             << ",\"errors\":[";
        for (std::size_t i = 0; i < validation.errors.size(); ++i) {
            if (i) json << ",";
            json << "\"" << validation.errors[i] << "\"";
        }
        json << "],\"vertices\":" << validation.vertices
             << ",\"triangles\":" << validation.triangles
             << ",\"textureWidth\":" << validation.textureWidth
             << ",\"textureHeight\":" << validation.textureHeight
             << ",\"nonFiniteValues\":" << validation.nonFiniteValues
             << ",\"uvOutOfRange\":" << validation.uvOutOfRange
             << ",\"maxNormalError\":" << num(validation.maxNormalError)
             << ",\"hasFillPrimitive\":" << (validation.hasFillPrimitive ? "true" : "false")
             << "}}";
        json << "}"; // pattern
    }
    json << "}}\n";
    std::cout << json.str();
    return 0;
}
