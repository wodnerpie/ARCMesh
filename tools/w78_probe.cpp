// W78 paired source-kernel probe (evaluation only; never part of the
// product). The same probe is built twice: once against the production
// src/geometry/bake.cpp (bilinear level sampling) and once against the
// generated overlay (tools/w78_gen_overlay.py) that changes ONLY level-0
// source sampling to a separable Catmull-Rom 4x4 reconstruction with a
// bilinear border fallback. W78_CR selects the replication kernel so the
// evaluation-only replication in each binary matches its linked bake.
// Single production rasterizer (current src/geometry/raster.cpp).
//
// Scene (fresh, disjoint dev/prospective parameter tables): a curved main
// plate, a thin occluding bar in front of it, and a separated small plate.
// Bake-source RGB and held-out truth are generated here by an independent
// integer-centre analytic ray caster (own Newton undistortion, own
// Moller-Trumbore over the mesh triangles) -- never by the rasterizer.
// The production path is the production depth seam itself:
// renderUntextured(mesh, camera) -> SweepPixel depth maps (mirroring
// View::finalise in src/app/surface_stage.cpp), then bakeTexture, then the
// actual surface_export.cpp preserve export and validateGlb. Held-out
// cameras are never passed to any bake; oracle (analytic) depth/field inputs
// are used only for evaluation-only intermediate textures and diagnostics,
// never for the production bake or its export source ids.
//
// Crossed controls, one shared mesh/atlas/density/camera set throughout:
//   fields:  sine (band-limited, known per-channel frequency), fine cells,
//            smooth (low-frequency tones), edge (sharp contrasted step).
//   sources: point-sampled RGB, pixel-footprint-integrated RGB.
// The main plate is bent through >80 degrees of normal sweep so the
// production atlas splits it into multiple charts sharing vertices
// (meaningful seam pairs); a thin occluder in front carries the sharp
// occlusion edge (inverted contrast in fine/edge). One closeup bake view
// makes some texel footprints exceed sqrt(2) source px, so pyramid level
// >= 1 is exercised as the non-level-zero control (the overlay must leave
// those samples byte-identical).
// Intermediates per texel: analytic texel-centre value, per-view chosen-level
// and level-0 bilinear samples (replication validated against actual
// bakeTexture), best-view sample, replicated blend, actual production bake.
// Evaluation-only ideal textures (analytic value at texel centres, and
// texel-footprint-integrated) go through the same preserve exporter so the
// decoded-GLB comparison isolates representation/interpolation/quantization.
//
// Modes:
//   (default)        full diagnostic run: probe.json on stdout (one line),
//                    GLBs + texel binaries under --outdir.
//   --geometry-only  mesh/atlas/cameras + canonical ideal GLB + geometry.json
//                    under --outdir (for freezing matched-mask hashes before
//                    the single prospective evaluation; no bake, no scoring).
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
#include <fstream>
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

#ifndef W78_CR
#define W78_CR 0
#endif
constexpr bool kCrKernel = W78_CR != 0;
constexpr const char* kKernelName = kCrKernel ? "catmullrom-overlay" : "bilinear-prod";

[[noreturn]] void fail(const std::string& message)
{
    std::cerr << "w78_probe: " << message << '\n';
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
    double mainBendR = 2.3; // cylindrical bend radius (seam-forcing)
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
    // Sine field: per-channel single tone in world (x,y), cycles per world
    // unit, amplitude in linear light around 0.5 (no clipping at amp 0.32).
    double sineFx[3] = {1.5, 2.4, 3.2};
    double sineFy[3] = {1.0, 1.6, 2.2};
    double sinePhase[3] = {0.4, 1.1, -0.7};
    double sineAmp = 0.32;
    // Smooth field: low-frequency tones (pattern 2), cycles per world unit.
    double smoothFx[3] = {0.30, 0.42, 0.36};
    double smoothFy[3] = {0.22, 0.18, 0.40};
    double smoothPhase[3] = {0.2, 1.4, -0.5};
    double smoothAmp = 0.30;
    // Edge field (pattern 3): sharp step along x + edgeTilt*y = edgeOffset.
    double edgeTilt = 0.35;
    double edgeOffset = 0.15;
    double fineX = 21.0;
    double fineY = 17.0;
    std::uint32_t atlasTarget = 512;
    double texelsPerUnit = 80.0;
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
                const double bend = p.mainBendR * (1.0 - std::cos(xn * halfX / p.mainBendR));
                return p.mainZ0 + p.mainCurve * xn * xn + bend +
                       p.mainWave * std::sin(p.mainWaveFx * x) * std::cos(p.mainWaveFy * y);
            },
            [&](double x, double y) {
                const double xn = (x - midX) / halfX;
                return p.mainCurve * 2.0 * xn / halfX +
                       std::sin(xn * halfX / p.mainBendR) +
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

// pattern 0 = sine, 1 = fine. The sine field is a single known tone per
// channel in world (x, y) (no component inversion, so transfer regressions
// pool all components). The fine field is the W76-style discontinuous 3D
// cell hash; component 1 (thin occluder) is inverted there so a visibility
// leak against the contrasting background behind it is visible.
Vec3 fieldRgb(const Vec3& w, int component, int pattern, const SceneParams& p)
{
    Vec3 colour;
    if (pattern == 0) {
        constexpr double kTwoPi = 6.2831853071795864769;
        const double v[3] = {
            0.5 + p.sineAmp * std::sin(kTwoPi * (p.sineFx[0] * w.x + p.sineFy[0] * w.y) +
                                       p.sinePhase[0]),
            0.5 + p.sineAmp * std::sin(kTwoPi * (p.sineFx[1] * w.x + p.sineFy[1] * w.y) +
                                       p.sinePhase[1]),
            0.5 + p.sineAmp * std::sin(kTwoPi * (p.sineFx[2] * w.x + p.sineFy[2] * w.y) +
                                       p.sinePhase[2])};
        colour = Vec3{v[0], v[1], v[2]};
    } else if (pattern == 2) {
        constexpr double kTwoPi = 6.2831853071795864769;
        const double v[3] = {
            0.5 + p.smoothAmp * std::sin(kTwoPi * (p.smoothFx[0] * w.x + p.smoothFy[0] * w.y) +
                                         p.smoothPhase[0]),
            0.5 + p.smoothAmp * std::sin(kTwoPi * (p.smoothFx[1] * w.x + p.smoothFy[1] * w.y) +
                                         p.smoothPhase[1]),
            0.5 + p.smoothAmp * std::sin(kTwoPi * (p.smoothFx[2] * w.x + p.smoothFy[2] * w.y) +
                                         p.smoothPhase[2])};
        colour = Vec3{v[0], v[1], v[2]};
    } else if (pattern == 3) {
        // Sharp contrasted step: R/G complementary across one diagonal,
        // B across a second diagonal. Occluder (component 1) inverted below.
        const double d1 = w.x + p.edgeTilt * w.y - p.edgeOffset;
        const double d2 = w.y - 0.30 * w.x + 0.10;
        colour = Vec3{d1 > 0.0 ? 0.92 : 0.08, d1 > 0.0 ? 0.08 : 0.92,
                      d2 > 0.0 ? 0.85 : 0.15};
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
    if ((pattern == 1 || pattern == 3) && component == 1) {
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

// Pixel-footprint-integrated source image: the analytic field averaged over
// a 3x3 grid spanning the surface-mapped pixel footprint at each covered
// pixel centre. The footprint steps are the world differences to the
// right/below neighbour centre rays (zero when a neighbour is uncovered or
// on another component), so the control integrates over the tangent-plane
// pixel footprint without re-casting sub-rays. Point-sampled control above
// is the centre sample of the same grid.
LinearImage imageFromFrameIntegrated(const AnalyticFrame& frame, int pattern,
                                     const SceneParams& params)
{
    LinearImage image;
    image.width = frame.camera.width;
    image.height = frame.camera.height;
    image.rgba.assign(image.pixelCount() * 4, 0.0f);
    const std::uint32_t w = frame.camera.width;
    const std::uint32_t h = frame.camera.height;
    const double offs[3] = {-1.0 / 3.0, 0.0, 1.0 / 3.0};
    for (std::uint32_t y = 0; y < h; ++y) {
        for (std::uint32_t x = 0; x < w; ++x) {
            const std::size_t index = static_cast<std::size_t>(y) * w + x;
            if (!frame.covered[index]) continue;
            const Vec3 centre = frame.world[index];
            const int comp = frame.component[index];
            Vec3 stepX{};
            Vec3 stepY{};
            if (x + 1 < w) {
                const std::size_t n = index + 1;
                if (frame.covered[n] && frame.component[n] == comp) {
                    stepX = frame.world[n] - centre;
                }
            }
            if (y + 1 < h) {
                const std::size_t n = index + w;
                if (frame.covered[n] && frame.component[n] == comp) {
                    stepY = frame.world[n] - centre;
                }
            }
            Vec3 sum{};
            for (const double oy : offs) {
                for (const double ox : offs) {
                    sum = sum + fieldRgb(centre + stepX * ox + stepY * oy, comp, pattern,
                                         params);
                }
            }
            const Vec3 colour = sum * (1.0 / 9.0);
            float* pixel = image.pixel(x, y);
            pixel[0] = static_cast<float>(colour.x);
            pixel[1] = static_cast<float>(colour.y);
            pixel[2] = static_cast<float>(colour.z);
            pixel[3] = 1.0f;
        }
    }
    return image;
}

// Production depth seam, mirrored from View::finalise (surface_stage.cpp:103-110).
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

// --- texel map (evaluation intermediates; mirrors bakeTexture traversal) -----
// First atlas triangle slot wins, texel centres at ((x+0.5)/W, (y+0.5)/H),
// exactly the covered-texel rule bakeTexture applies. stepU/stepV are the
// world steps of one texel in u/v from the triangle's affine UV->world map.
struct TexelMap {
    std::vector<std::uint8_t> covered;
    std::vector<std::int32_t> component;
    std::vector<std::uint32_t> chart;
    std::vector<std::uint32_t> sourceTriangle;
    std::vector<Vec3> world;
    std::vector<Vec3> normal;
    std::vector<Vec3> stepU;
    std::vector<Vec3> stepV;
    std::size_t count = 0;
};

TexelMap buildTexelMap(const Mesh& mesh, const AtlasLayout& layout,
                       const std::vector<ComponentInfo>& components)
{
    TexelMap map;
    map.count = static_cast<std::size_t>(layout.width) * layout.height;
    map.covered.assign(map.count, 0);
    map.component.assign(map.count, -1);
    map.chart.assign(map.count, std::numeric_limits<std::uint32_t>::max());
    map.sourceTriangle.assign(map.count, 0);
    map.world.assign(map.count, Vec3{});
    map.normal.assign(map.count, Vec3{});
    map.stepU.assign(map.count, Vec3{});
    map.stepV.assign(map.count, Vec3{});
    for (std::size_t slot = 0; slot < layout.triangles.size(); ++slot) {
        const auto& uvTri = layout.triangles[slot];
        const auto& c0 = layout.vertices[uvTri[0]];
        const auto& c1 = layout.vertices[uvTri[1]];
        const auto& c2 = layout.vertices[uvTri[2]];
        const double ax = c0.uv.u, ay = c0.uv.v;
        const double bx = c1.uv.u, by = c1.uv.v;
        const double cx = c2.uv.u, cy = c2.uv.v;
        const double det = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay);
        if (!(std::fabs(det) > 0.0)) continue;
        const double invDet = 1.0 / det;
        const Vec3 p0 = mesh.vertices[c0.sourceVertex].position;
        const Vec3 p1 = mesh.vertices[c1.sourceVertex].position;
        const Vec3 p2 = mesh.vertices[c2.sourceVertex].position;
        const Vec3 n0 = mesh.vertices[c0.sourceVertex].normal;
        const Vec3 n1 = mesh.vertices[c1.sourceVertex].normal;
        const Vec3 n2 = mesh.vertices[c2.sourceVertex].normal;
        const Vec3 edge1 = p1 - p0;
        const Vec3 edge2 = p2 - p0;
        const auto worldStep = [&](double du, double dv) {
            const double baryB = (du * (cy - ay) - dv * (cx - ax)) * invDet;
            const double baryC = (dv * (bx - ax) - du * (by - ay)) * invDet;
            return edge1 * baryB + edge2 * baryC;
        };
        const Vec3 sU = worldStep(1.0 / static_cast<double>(layout.width), 0.0);
        const Vec3 sV = worldStep(0.0, 1.0 / static_cast<double>(layout.height));
        const std::uint32_t sourceTri =
            slot < layout.chartTriangles.size() ? layout.chartTriangles[slot] : 0;
        std::uint32_t chart = std::numeric_limits<std::uint32_t>::max();
        if (sourceTri < layout.sourceChart.size()) chart = layout.sourceChart[sourceTri];
        const auto firstX = std::max<std::int64_t>(
            0, static_cast<std::int64_t>(std::floor(std::min(ax, std::min(bx, cx)) *
                                                    static_cast<double>(layout.width) - 0.5)));
        const auto lastX = std::min<std::int64_t>(
            static_cast<std::int64_t>(layout.width) - 1,
            static_cast<std::int64_t>(std::ceil(std::max(ax, std::max(bx, cx)) *
                                                static_cast<double>(layout.width) - 0.5)));
        const auto firstY = std::max<std::int64_t>(
            0, static_cast<std::int64_t>(std::floor(std::min(ay, std::min(by, cy)) *
                                                    static_cast<double>(layout.height) - 0.5)));
        const auto lastY = std::min<std::int64_t>(
            static_cast<std::int64_t>(layout.height) - 1,
            static_cast<std::int64_t>(std::ceil(std::max(ay, std::max(by, cy)) *
                                                static_cast<double>(layout.height) - 0.5)));
        for (std::int64_t ty = firstY; ty <= lastY; ++ty) {
            const double v = (static_cast<double>(ty) + 0.5) / layout.height;
            for (std::int64_t tx = firstX; tx <= lastX; ++tx) {
                const double u = (static_cast<double>(tx) + 0.5) / layout.width;
                const double baryB = ((cy - ay) * (u - ax) - (cx - ax) * (v - ay)) * invDet;
                const double baryC = ((bx - ax) * (v - ay) - (by - ay) * (u - ax)) * invDet;
                const double baryA = 1.0 - baryB - baryC;
                if (!(baryA >= 0.0) || !(baryB >= 0.0) || !(baryC >= 0.0)) continue;
                const std::size_t texel =
                    static_cast<std::size_t>(ty) * layout.width +
                    static_cast<std::size_t>(tx);
                if (map.covered[texel]) continue;
                map.covered[texel] = 1;
                map.world[texel] = p0 * baryA + p1 * baryB + p2 * baryC;
                Vec3 n = n0 * baryA + n1 * baryB + n2 * baryC;
                if (arcmesh::norm(n) > 0.0) n = arcmesh::normalized(n);
                map.normal[texel] = n;
                map.stepU[texel] = sU;
                map.stepV[texel] = sV;
                map.sourceTriangle[texel] = sourceTri;
                map.chart[texel] = chart;
                map.component[texel] = componentOfTriangle(components, sourceTri);
            }
        }
    }
    return map;
}

// Evaluation-only gutter completion for ideal/best textures: dilate valid
// colours up to 4 texels outward (row-major first source wins, same-chart
// only, never over a covered texel), mirroring the production gutter rule so
// band pixels sample comparable padding in every variant. This is completion
// for evaluation textures only; the production texture keeps its own gutter.
void dilateEvaluationGutter(Texture& texture, const AtlasLayout& layout,
                            const TexelMap& map)
{
    const std::size_t count = texture.texelCount();
    if (count == 0 || layout.charts.empty()) return;
    const auto rectDistance = [&](const arcmesh::AtlasChart& chart, std::int64_t x,
                                  std::int64_t y) {
        const auto x0 = static_cast<std::int64_t>(chart.rect[0]);
        const auto y0 = static_cast<std::int64_t>(chart.rect[1]);
        const auto x1 = x0 + static_cast<std::int64_t>(chart.rect[2]) - 1;
        const auto y1 = y0 + static_cast<std::int64_t>(chart.rect[3]) - 1;
        const std::int64_t dx = x < x0 ? x0 - x : (x > x1 ? x - x1 : 0);
        const std::int64_t dy = y < y0 ? y0 - y : (y > y1 ? y1 - y : 0);
        return std::sqrt(static_cast<double>(dx * dx + dy * dy));
    };
    const std::uint32_t noChart = std::numeric_limits<std::uint32_t>::max();
    std::vector<std::uint32_t> owner(count, noChart);
    for (std::size_t chart = 0; chart < layout.charts.size(); ++chart) {
        const auto& rect = layout.charts[chart].rect;
        const auto x0 = std::max<std::int64_t>(static_cast<std::int64_t>(rect[0]) - 4, 0);
        const auto y0 = std::max<std::int64_t>(static_cast<std::int64_t>(rect[1]) - 4, 0);
        const auto x1 = std::min<std::int64_t>(
            static_cast<std::int64_t>(rect[0]) + static_cast<std::int64_t>(rect[2]) - 1 + 4,
            static_cast<std::int64_t>(layout.width) - 1);
        const auto y1 = std::min<std::int64_t>(
            static_cast<std::int64_t>(rect[1]) + static_cast<std::int64_t>(rect[3]) - 1 + 4,
            static_cast<std::int64_t>(layout.height) - 1);
        for (std::int64_t y = y0; y <= y1; ++y) {
            for (std::int64_t x = x0; x <= x1; ++x) {
                const double d = rectDistance(layout.charts[chart], x, y);
                if (d > 4.0) continue;
                const std::size_t t =
                    static_cast<std::size_t>(y) * layout.width + static_cast<std::size_t>(x);
                if (owner[t] == noChart || d < rectDistance(layout.charts[owner[t]], x, y)) {
                    owner[t] = static_cast<std::uint32_t>(chart);
                }
            }
        }
    }
    std::vector<std::uint8_t> filled(count, 0);
    std::vector<std::uint32_t> filledChart(count, noChart);
    struct Fill {
        std::size_t texel = 0;
        Vec3 colour;
        std::uint32_t chart = noChart;
    };
    for (std::uint32_t step = 0; step < 4; ++step) {
        std::vector<Fill> round;
        for (std::int64_t y = 0; y < static_cast<std::int64_t>(layout.height); ++y) {
            for (std::int64_t x = 0; x < static_cast<std::int64_t>(layout.width); ++x) {
                const std::size_t t =
                    static_cast<std::size_t>(y) * layout.width + static_cast<std::size_t>(x);
                if (texture.valid[t] != 0 || filled[t] != 0 || map.covered[t] != 0) continue;
                const std::uint32_t chart = owner[t];
                if (chart == noChart) continue;
                const float* source = nullptr;
                for (std::int64_t ny = std::max<std::int64_t>(y - 1, 0);
                     ny <= std::min<std::int64_t>(y + 1,
                                                  static_cast<std::int64_t>(layout.height) - 1);
                     ++ny) {
                    for (std::int64_t nx = std::max<std::int64_t>(x - 1, 0);
                         nx <= std::min<std::int64_t>(x + 1,
                                                      static_cast<std::int64_t>(layout.width) - 1);
                         ++nx) {
                        if (nx == x && ny == y) continue;
                        const std::size_t nb =
                            static_cast<std::size_t>(ny) * layout.width +
                            static_cast<std::size_t>(nx);
                        if (texture.valid[nb] != 0) {
                            if (map.chart[nb] != chart) continue;
                        } else if (filled[nb] != 0) {
                            if (filledChart[nb] != chart) continue;
                        } else {
                            continue;
                        }
                        if (source == nullptr) source = texture.rgb.data() + nb * 3;
                    }
                }
                if (source != nullptr) {
                    round.push_back({t, {source[0], source[1], source[2]}, chart});
                }
            }
        }
        if (round.empty()) break;
        for (const auto& fill : round) {
            float* pixel = texture.rgb.data() + fill.texel * 3;
            pixel[0] = static_cast<float>(fill.colour.x);
            pixel[1] = static_cast<float>(fill.colour.y);
            pixel[2] = static_cast<float>(fill.colour.z);
            texture.gutter[fill.texel] = 1;
            filled[fill.texel] = 1;
            filledChart[fill.texel] = fill.chart;
        }
    }
}

Texture idealTexture(const AtlasLayout& layout, const TexelMap& map, int pattern,
                     const SceneParams& params, bool texelIntegrated)
{
    Texture texture;
    texture.resize(layout.width, layout.height);
    for (std::size_t t = 0; t < map.count; ++t) {
        if (!map.covered[t]) continue;
        Vec3 colour;
        if (!texelIntegrated) {
            colour = fieldRgb(map.world[t], map.component[t], pattern, params);
        } else {
            Vec3 sum{};
            for (int j = 0; j < 4; ++j) {
                for (int i = 0; i < 4; ++i) {
                    const double ou =
                        (static_cast<double>(i) + 0.5) / 4.0 - 0.5;
                    const double ov =
                        (static_cast<double>(j) + 0.5) / 4.0 - 0.5;
                    sum = sum + fieldRgb(map.world[t] + map.stepU[t] * ou +
                                             map.stepV[t] * ov,
                                         map.component[t], pattern, params);
                }
            }
            colour = sum * (1.0 / 16.0);
        }
        float* pixel = texture.rgb.data() + t * 3;
        pixel[0] = static_cast<float>(colour.x);
        pixel[1] = static_cast<float>(colour.y);
        pixel[2] = static_cast<float>(colour.z);
        texture.valid[t] = 1;
    }
    return texture;
}

// --- per-view sampling replication (validated against actual bakeTexture) ----
// Mirrors bake.cpp evaluateView + footprint + choosePyramidLevel +
// sampleBilinear + candidate agreement/blend rules, using the public
// testVisibility for the visibility decision. Level-0 samples are recorded
// alongside chosen-level samples so the pyramid contribution is isolated at
// the same texels/views. Seam levelling is excluded here (the comparison
// bake runs with levelSeams=false); seam effect is measured separately.
bool sampleLevelBilinear(const LinearImage& image, double u, double v, Vec3& colour)
{
    constexpr double kEps = 1e-4;
    if (image.width == 0 || image.height == 0 || !std::isfinite(u) || !std::isfinite(v)) {
        return false;
    }
    const double maxX = static_cast<double>(image.width) - 1.0;
    const double maxY = static_cast<double>(image.height) - 1.0;
    if (u < -kEps || v < -kEps || u > maxX + kEps || v > maxY + kEps) return false;
    u = std::clamp(u, 0.0, maxX);
    v = std::clamp(v, 0.0, maxY);
    const auto x0 = static_cast<std::uint32_t>(std::floor(u));
    const auto y0 = static_cast<std::uint32_t>(std::floor(v));
    const auto x1 = std::min(x0 + 1, image.width - 1);
    const auto y1 = std::min(y0 + 1, image.height - 1);
    const double fx = u - static_cast<double>(x0);
    const double fy = v - static_cast<double>(y0);
    const float* p00 = image.pixel(x0, y0);
    const float* p01 = image.pixel(x1, y0);
    const float* p10 = image.pixel(x0, y1);
    const float* p11 = image.pixel(x1, y1);
    const double vals[3] = {
        (p00[0] * (1.0 - fx) + p01[0] * fx) * (1.0 - fy) +
            (p10[0] * (1.0 - fx) + p11[0] * fx) * fy,
        (p00[1] * (1.0 - fx) + p01[1] * fx) * (1.0 - fy) +
            (p10[1] * (1.0 - fx) + p11[1] * fx) * fy,
        (p00[2] * (1.0 - fx) + p01[2] * fx) * (1.0 - fy) +
            (p10[2] * (1.0 - fx) + p11[2] * fx) * fy};
    colour = Vec3{vals[0], vals[1], vals[2]};
    return true;
}

// Probe-side separable Catmull-Rom (a = -0.5), math-identical to the
// generated overlay's sampleCatmullRom (evaluation only; in the CR binary
// it reproduces the linked bake, validated against single-view bakes).
// Returns false out of domain; falls back to bilinear near borders exactly
// like the overlay. When stats is non-null and the 4x4 path ran, records
// overshoot of the RAW sample (before exposure/blend/packing/clipping)
// against the 4x4 neighbourhood range and against [0, 1].
struct CrStats {
    std::size_t samples = 0;
    std::size_t fallbacks = 0;
    std::size_t outside01 = 0;
    std::size_t belowNeigh = 0;
    std::size_t aboveNeigh = 0;
    double maxBelowNeigh = 0.0; // neighbourhood min - value, when positive
    double maxAboveNeigh = 0.0; // value - neighbourhood max, when positive
    double maxOutside01 = 0.0;  // distance outside [0,1], when positive
};

bool sampleCatmullRomProbe(const LinearImage& image, double u, double v, Vec3& colour,
                           CrStats* stats)
{
    constexpr double kEps = 1e-4;
    if (image.width == 0 || image.height == 0 || !std::isfinite(u) || !std::isfinite(v)) {
        return false;
    }
    const double maxX = static_cast<double>(image.width) - 1.0;
    const double maxY = static_cast<double>(image.height) - 1.0;
    if (u < -kEps || v < -kEps || u > maxX + kEps || v > maxY + kEps) return false;
    u = std::clamp(u, 0.0, maxX);
    v = std::clamp(v, 0.0, maxY);
    const auto x0 = static_cast<std::int64_t>(std::floor(u));
    const auto y0 = static_cast<std::int64_t>(std::floor(v));
    if (x0 < 1 || y0 < 1 || x0 + 2 > static_cast<std::int64_t>(image.width) - 1 ||
        y0 + 2 > static_cast<std::int64_t>(image.height) - 1) {
        if (stats != nullptr) ++stats->fallbacks;
        return sampleLevelBilinear(image, u, v, colour);
    }
    const double fx = u - static_cast<double>(x0);
    const double fy = v - static_cast<double>(y0);
    const auto cubic = [](double t, double p0, double p1, double p2, double p3) {
        const double t2 = t * t;
        const double t3 = t2 * t;
        return p0 * (-0.5 * t3 + t2 - 0.5 * t) + p1 * (1.5 * t3 - 2.5 * t2 + 1.0) +
               p2 * (-1.5 * t3 + 2.0 * t2 + 0.5 * t) + p3 * (0.5 * t3 - 0.5 * t2);
    };
    double rows[4][3] = {};
    double neighMin[3] = {1e300, 1e300, 1e300};
    double neighMax[3] = {-1e300, -1e300, -1e300};
    for (std::size_t row = 0; row < 4; ++row) {
        const auto yy = static_cast<std::uint32_t>(y0 - 1) + static_cast<std::uint32_t>(row);
        const float* p0 = image.pixel(static_cast<std::uint32_t>(x0 - 1), yy);
        const float* p1 = image.pixel(static_cast<std::uint32_t>(x0), yy);
        const float* p2 = image.pixel(static_cast<std::uint32_t>(x0 + 1), yy);
        const float* p3 = image.pixel(static_cast<std::uint32_t>(x0 + 2), yy);
        const float* ps[4] = {p0, p1, p2, p3};
        for (int k = 0; k < 4; ++k) {
            for (std::size_t c = 0; c < 3; ++c) {
                neighMin[c] = std::min(neighMin[c], static_cast<double>(ps[k][c]));
                neighMax[c] = std::max(neighMax[c], static_cast<double>(ps[k][c]));
            }
        }
        for (std::size_t channel = 0; channel < 3; ++channel) {
            rows[row][channel] = cubic(fx, p0[channel], p1[channel], p2[channel], p3[channel]);
        }
    }
    double vals[3];
    for (std::size_t channel = 0; channel < 3; ++channel) {
        vals[channel] = cubic(fy, rows[0][channel], rows[1][channel], rows[2][channel],
                              rows[3][channel]);
    }
    colour = Vec3{vals[0], vals[1], vals[2]};
    if (stats != nullptr) {
        ++stats->samples;
        bool outside = false, below = false, above = false;
        for (std::size_t c = 0; c < 3; ++c) {
            if (vals[c] < neighMin[c]) {
                below = true;
                stats->maxBelowNeigh = std::max(stats->maxBelowNeigh, neighMin[c] - vals[c]);
            }
            if (vals[c] > neighMax[c]) {
                above = true;
                stats->maxAboveNeigh = std::max(stats->maxAboveNeigh, vals[c] - neighMax[c]);
            }
            if (vals[c] < 0.0) {
                outside = true;
                stats->maxOutside01 = std::max(stats->maxOutside01, -vals[c]);
            } else if (vals[c] > 1.0) {
                outside = true;
                stats->maxOutside01 = std::max(stats->maxOutside01, vals[c] - 1.0);
            }
        }
        if (outside) ++stats->outside01;
        if (below) ++stats->belowNeigh;
        if (above) ++stats->aboveNeigh;
    }
    return true;
}

std::size_t chooseLevel(const arcmesh::Pyramid& pyramid, double footprint)
{
    const double target = std::max(footprint, 1e-6);
    std::size_t best = 0;
    double bestDistance = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < pyramid.levels.size(); ++i) {
        const double scale = pyramid.levels[i].scaleX;
        const auto& image = pyramid.levels[i].image;
        if (!(scale > 0.0) || image.width == 0 || image.height == 0) continue;
        const double distance = std::fabs(std::log(scale / target));
        if (distance < bestDistance) {
            bestDistance = distance;
            best = i;
        }
    }
    return best;
}

struct Replication {
    Texture blend;      // replicated blend, no seam levelling, no gutter
    Texture best;       // best-view chosen-level sample
    Texture l0best;     // best-view level-0 sample
    std::vector<float> footprintBest;
    std::vector<std::uint8_t> levelBest;
    std::vector<std::int32_t> bestView;
    std::vector<float> viewSamples; // views * count * 3, chosen-level (kernel)
    std::vector<float> viewSamplesL0Bil; // views * count * 3, level-0 bilinear
    std::vector<float> viewSamplesL0Cr;  // views * count * 3, level-0 Catmull-Rom
    std::vector<std::uint8_t> viewLevel; // views * count, chosen pyramid level
    std::vector<std::uint8_t> viewValid; // chosen-level sample valid
    CrStats crStats; // overshoot of raw level-0 CR samples (pre-exposure)
    std::array<std::size_t, 8> levelHistogram{};
    std::array<std::size_t, 4> footprintBins{}; // <0.5, 0.5-1, 1-2, >2 (best candidate)
    std::size_t candidates = 0;
    std::size_t disagreements = 0;
    std::size_t l0Failures = 0;
};

double linearLuminance(const Vec3& c)
{
    return 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
}

Replication replicateBake(const Mesh& mesh, const AtlasLayout& layout, const TexelMap& map,
                          const std::vector<BakeSourceView>& views,
                          const BakeOptions& options)
{
    Replication rep;
    const std::size_t count = map.count;
    rep.blend.resize(layout.width, layout.height);
    rep.best.resize(layout.width, layout.height);
    rep.l0best.resize(layout.width, layout.height);
    rep.footprintBest.assign(count, 0.0f);
    rep.levelBest.assign(count, 0);
    rep.bestView.assign(count, -1);
    rep.viewSamples.assign(views.size() * count * 3, 0.0f);
    rep.viewSamplesL0Bil.assign(views.size() * count * 3, 0.0f);
    rep.viewSamplesL0Cr.assign(views.size() * count * 3, 0.0f);
    rep.viewLevel.assign(views.size() * count, 0);
    rep.viewValid.assign(views.size() * count, 0);
    arcmesh::TriangleBvh bvh;
    bvh.build(mesh);
    struct Cand {
        std::size_t view = 0;
        double weight = 0.0;
        double footprint = 1.0;
        std::size_t level = 0;
        Vec3 colour;
        Vec3 colourL0;
        bool l0ok = false;
    };
    std::vector<Cand> cands;
    for (std::size_t t = 0; t < count; ++t) {
        if (!map.covered[t]) continue;
        const Vec3& world = map.world[t];
        const Vec3& normal = map.normal[t];
        cands.clear();
        for (std::size_t vi = 0; vi < views.size(); ++vi) {
            const auto& view = views[vi];
            arcmesh::VisibilityContext context;
            context.mesh = &bvh;
            context.surface = &mesh;
            context.skipTriangle = map.sourceTriangle[t];
            if (arcmesh::testVisibility(view, world, normal, options, &context) !=
                arcmesh::Visibility::visible) {
                continue;
            }
            const auto projected = arcmesh::project(view.camera, world);
            if (!projected.valid || projected.depth <= 0.0) continue;
            const Vec3 toCamera = view.camera.worldToCamera.center() - world;
            const double dist = arcmesh::norm(toCamera);
            const double nlen = arcmesh::norm(normal);
            if (!(dist > 0.0) || !(nlen > 0.0)) continue;
            const double incidence =
                arcmesh::dot(normal / nlen, toCamera / dist);
            const double weight = incidence; // confidence/exposure are 1 here
            if (weight < options.minViewWeight) continue;
            double footprint = 1.0;
            {
                double measured = 0.0;
                bool any = false;
                for (const Vec3* step : {&map.stepU[t], &map.stepV[t]}) {
                    const auto neighbour = arcmesh::project(view.camera, world + *step);
                    if (!neighbour.valid) continue;
                    const double du = neighbour.u - projected.u;
                    const double dv = neighbour.v - projected.v;
                    measured = std::max(measured, std::sqrt(du * du + dv * dv));
                    any = true;
                }
                if (any && measured > 0.0) footprint = measured;
            }
            const std::size_t level = chooseLevel(*view.pyramid, footprint);
            if (level < rep.levelHistogram.size()) rep.levelHistogram[level]++;
            else rep.levelHistogram[7]++;
            const auto& lvl = view.pyramid->levels[level];
            const double levelU = (projected.u + 0.5) / lvl.scaleX - 0.5;
            const double levelV = (projected.v + 0.5) / lvl.scaleY - 0.5;
            Vec3 colour;
            const bool chosenOk =
                (level == 0 && kCrKernel)
                    ? sampleCatmullRomProbe(lvl.image, levelU, levelV, colour, nullptr)
                    : sampleLevelBilinear(lvl.image, levelU, levelV, colour);
            if (!chosenOk) continue;
            colour = colour * view.exposureScale;
            // Paired level-0 samples under BOTH kernels, recorded regardless
            // of this binary's kernel (overshoot stats are on the raw CR
            // sample; exposureScale is 1 for every view in this probe).
            const auto& base = view.pyramid->levels.front();
            Vec3 colourL0Bil;
            Vec3 colourL0Cr;
            const bool l0BilOk = sampleLevelBilinear(base.image, projected.u, projected.v,
                                                     colourL0Bil);
            const bool l0CrOk = sampleCatmullRomProbe(base.image, projected.u, projected.v,
                                                      colourL0Cr, &rep.crStats);
            if (!l0BilOk) ++rep.l0Failures;
            else colourL0Bil = colourL0Bil * view.exposureScale;
            if (l0CrOk) colourL0Cr = colourL0Cr * view.exposureScale;
            const Vec3 colourL0 = kCrKernel ? colourL0Cr : colourL0Bil;
            const bool l0ok = kCrKernel ? l0CrOk : l0BilOk;
            if (l0BilOk) {
                float* s = &rep.viewSamplesL0Bil[(vi * count + t) * 3];
                s[0] = static_cast<float>(colourL0Bil.x);
                s[1] = static_cast<float>(colourL0Bil.y);
                s[2] = static_cast<float>(colourL0Bil.z);
            }
            if (l0CrOk) {
                float* s = &rep.viewSamplesL0Cr[(vi * count + t) * 3];
                s[0] = static_cast<float>(colourL0Cr.x);
                s[1] = static_cast<float>(colourL0Cr.y);
                s[2] = static_cast<float>(colourL0Cr.z);
            }
            rep.viewLevel[vi * count + t] = static_cast<std::uint8_t>(std::min<std::size_t>(level, 255));
            float* store = &rep.viewSamples[(vi * count + t) * 3];
            store[0] = static_cast<float>(colour.x);
            store[1] = static_cast<float>(colour.y);
            store[2] = static_cast<float>(colour.z);
            rep.viewValid[vi * count + t] = 1;
            cands.push_back({vi, weight, footprint, level, colour, colourL0, l0ok});
            ++rep.candidates;
        }
        if (cands.empty()) continue;
        std::size_t bestIndex = 0;
        for (std::size_t i = 1; i < cands.size(); ++i) {
            if (cands[i].weight > cands[bestIndex].weight) bestIndex = i;
        }
        const Cand& best = cands[bestIndex];
        rep.footprintBest[t] = static_cast<float>(best.footprint);
        rep.levelBest[t] = static_cast<std::uint8_t>(std::min<std::size_t>(best.level, 255));
        rep.bestView[t] = static_cast<std::int32_t>(best.view);
        const std::size_t bin = best.footprint < 0.5 ? 0 : best.footprint < 1.0 ? 1
                                : best.footprint < 2.0 ? 2 : 3;
        rep.footprintBins[bin]++;
        float* bp = rep.best.rgb.data() + t * 3;
        bp[0] = static_cast<float>(best.colour.x);
        bp[1] = static_cast<float>(best.colour.y);
        bp[2] = static_cast<float>(best.colour.z);
        rep.best.valid[t] = 1;
        if (best.l0ok) {
            float* lp = rep.l0best.rgb.data() + t * 3;
            lp[0] = static_cast<float>(best.colourL0.x);
            lp[1] = static_cast<float>(best.colourL0.y);
            lp[2] = static_cast<float>(best.colourL0.z);
            rep.l0best.valid[t] = 1;
        }
        const double bestLum = linearLuminance(best.colour);
        std::vector<Cand> accepted;
        accepted.push_back(best);
        for (std::size_t i = 0; i < cands.size(); ++i) {
            if (i == bestIndex) continue;
            if (std::fabs(linearLuminance(cands[i].colour) - bestLum) <=
                options.colourTolerance) {
                accepted.push_back(cands[i]);
            } else {
                ++rep.disagreements;
            }
        }
        if (accepted.size() > std::max<std::uint32_t>(options.maxViewsPerTexel, 1)) {
            std::stable_sort(accepted.begin() + 1, accepted.end(),
                             [](const Cand& a, const Cand& b) { return a.weight > b.weight; });
            accepted.resize(std::max<std::uint32_t>(options.maxViewsPerTexel, 1));
        }
        Vec3 blended{};
        double weightSum = 0.0;
        for (const auto& c : accepted) {
            blended = blended + c.colour * c.weight;
            weightSum += c.weight;
        }
        if (!(weightSum > 0.0)) continue;
        blended = blended / weightSum;
        float* pixel = rep.blend.rgb.data() + t * 3;
        pixel[0] = static_cast<float>(blended.x);
        pixel[1] = static_cast<float>(blended.y);
        pixel[2] = static_cast<float>(blended.z);
        rep.blend.valid[t] = 1;
        rep.blend.sourceView[t] = static_cast<std::int32_t>(accepted.front().view);
        rep.blend.sampleCount[t] =
            static_cast<std::uint8_t>(std::min<std::size_t>(accepted.size(), 255));
    }
    return rep;
}

void writeBinary(const std::filesystem::path& path, const void* data, std::size_t bytes)
{
    std::ofstream out(path, std::ios::binary);
    if (!out) fail("cannot write binary " + path.string());
    out.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
    if (!out) fail("write failed " + path.string());
}

template <typename T>
void writeVector(const std::filesystem::path& path, const std::vector<T>& values)
{
    writeBinary(path, values.data(), values.size() * sizeof(T));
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

// Sampling-density report: minimum source pixels per world unit over bake
// views (sampled covered texel worlds, world-x/world-y finite differences)
// and atlas texels per world unit from the texel steps. The sine gate uses
// these: a tone is below source Nyquist when its frequency magnitude is
// below 0.75 * (minSourcePxPerUnit / 2), and below atlas Nyquist likewise.
struct NyquistInfo {
    double minSourcePxPerUnit = 0.0;
    double atlasTexelsPerUnitMin = 0.0;
    double atlasTexelsPerUnitMean = 0.0;
    std::vector<double> perViewMinPxPerUnit;
};

NyquistInfo computeNyquist(const TexelMap& map, const std::vector<Camera>& bakeCameras)
{
    NyquistInfo info;
    double atlasMin = std::numeric_limits<double>::infinity();
    double atlasSum = 0.0;
    std::size_t atlasCount = 0;
    double sourceMin = std::numeric_limits<double>::infinity();
    std::vector<Vec3> samples;
    for (std::size_t t = 0; t < map.count; ++t) {
        if (!map.covered[t]) continue;
        const double su = arcmesh::norm(map.stepU[t]);
        const double sv = arcmesh::norm(map.stepV[t]);
        if (su > 0.0) {
            atlasMin = std::min(atlasMin, 1.0 / su);
            atlasSum += 1.0 / su;
            ++atlasCount;
        }
        if (sv > 0.0) {
            atlasMin = std::min(atlasMin, 1.0 / sv);
            atlasSum += 1.0 / sv;
            ++atlasCount;
        }
        if (t % 997 == 0) samples.push_back(map.world[t]);
    }
    info.atlasTexelsPerUnitMin = std::isfinite(atlasMin) ? atlasMin : 0.0;
    info.atlasTexelsPerUnitMean = atlasCount ? atlasSum / atlasCount : 0.0;
    constexpr double h = 0.001;
    for (const auto& camera : bakeCameras) {
        double viewMin = std::numeric_limits<double>::infinity();
        for (const Vec3& w : samples) {
            const auto base = arcmesh::project(camera, w);
            if (!base.valid) continue;
            const auto px = arcmesh::project(camera, w + Vec3{h, 0.0, 0.0});
            const auto py = arcmesh::project(camera, w + Vec3{0.0, h, 0.0});
            if (px.valid) {
                const double rate = std::sqrt((px.u - base.u) * (px.u - base.u) +
                                              (px.v - base.v) * (px.v - base.v)) / h;
                viewMin = std::min(viewMin, rate);
            }
            if (py.valid) {
                const double rate = std::sqrt((py.u - base.u) * (py.u - base.u) +
                                              (py.v - base.v) * (py.v - base.v)) / h;
                viewMin = std::min(viewMin, rate);
            }
        }
        if (std::isfinite(viewMin)) {
            info.perViewMinPxPerUnit.push_back(viewMin);
            sourceMin = std::min(sourceMin, viewMin);
        }
    }
    info.minSourcePxPerUnit = std::isfinite(sourceMin) ? sourceMin : 0.0;
    return info;
}

void nyquistJson(std::ostringstream& out, const NyquistInfo& info)
{
    out << "{\"minSourcePxPerUnit\":" << num(info.minSourcePxPerUnit)
        << ",\"atlasTexelsPerUnitMin\":" << num(info.atlasTexelsPerUnitMin)
        << ",\"atlasTexelsPerUnitMean\":" << num(info.atlasTexelsPerUnitMean)
        << ",\"perViewMinPxPerUnit\":[";
    for (std::size_t i = 0; i < info.perViewMinPxPerUnit.size(); ++i) {
        if (i) out << ",";
        out << num(info.perViewMinPxPerUnit[i]);
    }
    out << "]}";
}

// Actual preserve export + native validation for one texture variant.
std::string exportVariantJson(const Mesh& mesh, const AtlasLayout& layout,
                              const Texture& texture,
                              const std::vector<Camera>& bakeCameras,
                              const std::filesystem::path& path)
{
    arcmesh::app::surface::GlbRequest request;
    request.output = path;
    request.exportPolicy = "preserve";
    request.metricScale = false;
    for (const auto& camera : bakeCameras) request.textureSourceIds.push_back(camera.id);
    const auto exported = arcmesh::app::surface::exportGlbChecked(mesh, layout, texture, request);
    require(exported.ok, "preserve export refused for " + path.string() + ": " +
                             exported.refusal);
    const arcmesh::GlbValidation validation = arcmesh::validateGlb(path);
    const arcmesh::GlbGeometry geometry = arcmesh::readGlbGeometry(path);
    std::uint64_t pngHash =
        fnvBytes(1469598103934665603ULL, geometry.png.data(), geometry.png.size());
    std::ostringstream out;
    out << "{\"path\":\"" << path.generic_string() << "\",\"bytes\":" << exported.report.bytes
        << ",\"vertices\":" << exported.report.vertices
        << ",\"triangles\":" << exported.report.triangles
        << ",\"textureWidth\":" << exported.report.textureWidth
        << ",\"textureHeight\":" << exported.report.textureHeight
        << ",\"pngBytes\":" << exported.report.pngBytes << ",\"pngHash\":" << pngHash
        << ",\"inferredFaces\":" << exported.report.inferredFaces
        << ",\"warnings\":[";
    for (std::size_t i = 0; i < exported.report.warnings.size(); ++i) {
        if (i) out << ",";
        out << "\"" << exported.report.warnings[i] << "\"";
    }
    out << "],\"validate\":{\"ok\":" << (validation.ok ? "true" : "false")
        << ",\"errors\":[";
    for (std::size_t i = 0; i < validation.errors.size(); ++i) {
        if (i) out << ",";
        out << "\"" << validation.errors[i] << "\"";
    }
    out << "],\"uvOutOfRange\":" << validation.uvOutOfRange
        << ",\"nonFiniteValues\":" << validation.nonFiniteValues << "}}";
    return out.str();
}

int main(int argc, char** argv)
{
    std::string config = "prospective";
    bool geometryOnly = false;
    std::filesystem::path outdir;
    for (int i = 1; i + 1 < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--geometry-only") {
            geometryOnly = true;
            continue;
        }
        if (i + 1 >= argc) fail("missing value for " + key);
        if (key == "--config") config = argv[i + 1];
        else if (key == "--outdir") outdir = argv[i + 1];
        else fail("unknown argument " + key);
        ++i;
    }
    const bool prospective = config == "prospective";
    require(prospective || config == "dev", "unknown config");
    require(!outdir.empty(), "--outdir required");
    std::filesystem::create_directories(outdir);

    SceneParams params;
    std::vector<CamDef> bakeDefs;
    std::vector<CamDef> heldDefs;
    if (prospective) {
        params.mainNx = 26; params.mainNy = 18;
        params.mainX0 = -2.6; params.mainX1 = 2.6; params.mainY0 = -1.7; params.mainY1 = 1.7;
        params.mainCurve = 0.18; params.mainBendR = 2.3;
        params.mainWave = 0.13; params.mainWaveFx = 1.4; params.mainWaveFy = 1.1; params.mainZ0 = 0.42;
        params.occNx = 2; params.occNy = 22;
        params.occX0 = 0.42; params.occX1 = 0.64; params.occY0 = -2.0; params.occY1 = 2.0;
        params.occZ0 = -1.15; params.occSlopeY = 0.20; params.occSlopeX = 0.08;
        params.smallNx = 8; params.smallNy = 6;
        params.smallX0 = 2.75; params.smallX1 = 3.35; params.smallY0 = -1.25; params.smallY1 = -0.55;
        params.smallZ0 = 0.18; params.smallSlopeX = 0.20; params.smallSlopeY = -0.12;
        params.sineFx[0] = 1.4; params.sineFy[0] = 0.9;
        params.sineFx[1] = 2.2; params.sineFy[1] = 1.5;
        params.sineFx[2] = 2.8; params.sineFy[2] = 1.9;
        params.sinePhase[0] = 0.9; params.sinePhase[1] = -0.3; params.sinePhase[2] = 1.8;
        params.smoothFx[0] = 0.28; params.smoothFy[0] = 0.20;
        params.smoothFx[1] = 0.40; params.smoothFy[1] = 0.30;
        params.smoothFx[2] = 0.34; params.smoothFy[2] = 0.24;
        params.smoothPhase[0] = 0.7; params.smoothPhase[1] = -1.1; params.smoothPhase[2] = 0.3;
        params.edgeTilt = 0.42; params.edgeOffset = -0.10;
        params.fineX = 23.0; params.fineY = 18.5;
        params.atlasTarget = 512;
        params.texelsPerUnit = 76.0;
        bakeDefs = {
            {"bake0_front", 1, {-0.3, 0.4, -5.6}, {0.0, 0.0, 0.45}, 138, 102, 124.0, 112.0, 67.25, 49.75, {}, false},
            {"bake1_left_up", 2, {-3.1, -1.5, -4.7}, {0.0, 0.0, 0.4}, 130, 98, 110.0, 122.0, 63.5, 47.25, {}, false},
            {"bake2_right_radial", 3, {2.9, 1.9, -4.9}, {0.1, 0.0, 0.4}, 142, 102, 116.0, 108.0, 69.75, 50.5, {-0.065, 0.012, 0.0, 0.0}, true},
            {"bake3_up_tilt", 4, {1.2, -2.9, -4.5}, {0.0, 0.0, 0.5}, 126, 96, 126.0, 102.0, 61.25, 46.75, {}, false},
            {"bake4_left_low_radial", 5, {-2.7, 2.3, -5.1}, {-0.1, 0.0, 0.4}, 134, 100, 100.0, 114.0, 65.5, 48.5, {0.055, -0.006, 0.0, 0.0}, true},
            {"bake5_right_up", 6, {3.3, -1.7, -4.3}, {0.2, 0.0, 0.4}, 124, 94, 112.0, 128.0, 60.75, 45.25, {}, false},
            {"bake6_closeup", 7, {0.7, -0.5, -2.35}, {0.3, 0.1, 0.55}, 168, 124, 360.0, 290.0, 83.5, 61.5, {}, false},
        };
        heldDefs = {
            {"held0", 101, {-1.8, 1.3, -5.3}, {0.0, 0.0, 0.45}, 132, 100, 118.0, 110.0, 64.5, 48.25, {}, false},
            {"held1_radial", 102, {2.1, -2.4, -4.8}, {0.0, 0.0, 0.45}, 128, 96, 104.0, 120.0, 62.75, 46.5, {-0.05, 0.009, 0.0006, -0.0004}, true},
            {"held2", 103, {0.5, 2.7, -5.0}, {0.0, 0.0, 0.4}, 140, 102, 130.0, 106.0, 67.25, 49.75, {}, false},
        };
    } else {
        params.mainNx = 20; params.mainNy = 13;
        params.mainX0 = -2.1; params.mainX1 = 2.1; params.mainY0 = -1.4; params.mainY1 = 1.4;
        params.mainCurve = 0.15; params.mainBendR = 2.0;
        params.mainWave = 0.10; params.mainWaveFx = 1.7; params.mainWaveFy = 1.2; params.mainZ0 = 0.48;
        params.occNx = 2; params.occNy = 17;
        params.occX0 = -0.72; params.occX1 = -0.52; params.occY0 = -1.6; params.occY1 = 1.6;
        params.occZ0 = -0.90; params.occSlopeY = 0.14; params.occSlopeX = -0.07;
        params.smallNx = 6; params.smallNy = 7;
        params.smallX0 = -3.0; params.smallX1 = -2.45; params.smallY0 = 0.55; params.smallY1 = 1.15;
        params.smallZ0 = 0.08; params.smallSlopeX = 0.18; params.smallSlopeY = 0.10;
        params.sineFx[0] = 1.15; params.sineFy[0] = 0.75;
        params.sineFx[1] = 1.85; params.sineFy[1] = 1.25;
        params.sineFx[2] = 2.5; params.sineFy[2] = 1.7;
        params.sinePhase[0] = 0.1; params.sinePhase[1] = 1.9; params.sinePhase[2] = -1.2;
        params.smoothFx[0] = 0.35; params.smoothFy[0] = 0.25;
        params.smoothFx[1] = 0.25; params.smoothFy[1] = 0.38;
        params.smoothFx[2] = 0.45; params.smoothFy[2] = 0.20;
        params.smoothPhase[0] = -0.4; params.smoothPhase[1] = 0.9; params.smoothPhase[2] = 1.6;
        params.edgeTilt = 0.30; params.edgeOffset = 0.25;
        params.fineX = 17.0; params.fineY = 14.0;
        params.atlasTarget = 384;
        params.texelsPerUnit = 56.0;
        bakeDefs = {
            {"bake0_front", 1, {0.4, -0.3, -4.8}, {0.0, 0.0, 0.35}, 116, 88, 100.0, 94.0, 56.25, 42.75, {}, false},
            {"bake1_left", 2, {-2.4, 1.0, -4.0}, {0.0, 0.0, 0.3}, 112, 84, 92.0, 102.0, 54.5, 40.25, {}, false},
            {"bake2_right_radial", 3, {2.3, -1.2, -4.2}, {0.0, 0.0, 0.3}, 120, 88, 96.0, 90.0, 58.75, 42.5, {-0.055, 0.011, 0.0, 0.0}, true},
            {"bake3_up", 4, {-0.9, 2.2, -3.9}, {0.0, 0.0, 0.4}, 108, 82, 104.0, 88.0, 52.25, 39.75, {}, false},
            {"bake4_low_radial", 5, {2.0, -2.0, -4.4}, {0.1, 0.0, 0.3}, 124, 84, 88.0, 98.0, 60.5, 40.5, {0.045, -0.007, 0.0, 0.0}, true},
            {"bake5_right_up", 6, {2.6, 1.6, -3.8}, {0.1, 0.0, 0.3}, 106, 82, 94.0, 106.0, 51.75, 39.25, {}, false},
            {"bake6_closeup", 7, {-0.5, 0.4, -2.1}, {-0.2, 0.0, 0.4}, 150, 112, 300.0, 280.0, 74.5, 55.5, {}, false},
        };
        heldDefs = {
            {"held0", 101, {-1.3, -1.4, -4.5}, {0.0, 0.0, 0.35}, 112, 86, 98.0, 92.0, 54.5, 41.25, {}, false},
            {"held1_radial", 102, {1.6, 1.8, -4.1}, {0.0, 0.0, 0.35}, 108, 84, 88.0, 100.0, 52.75, 40.5, {-0.048, 0.007, 0.0005, -0.0003}, true},
            {"held2", 103, {-0.6, -2.1, -4.3}, {0.0, 0.0, 0.3}, 118, 88, 108.0, 90.0, 57.25, 42.75, {}, false},
        };
    }

    Mesh mesh;
    const std::vector<ComponentInfo> components = buildMesh(params, mesh);
    require(mesh.vertices.size() > 100 && mesh.triangles.size() > 100, "mesh built");

    // Shared fixed production atlas (density is fixed per config).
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
    // Cross-kernel equal-inputs evidence: one FNV hash over mesh geometry,
    // atlas layout and every camera (fields that must not depend on the
    // linked bake kernel). Source-image hashes are added per combo below.
    std::uint64_t inputHashValue = 1469598103934665603ULL;
    for (const auto& v : mesh.vertices) {
        inputHashValue = fnvDouble(inputHashValue, v.position.x);
        inputHashValue = fnvDouble(inputHashValue, v.position.y);
        inputHashValue = fnvDouble(inputHashValue, v.position.z);
        inputHashValue = fnvFloat(inputHashValue, v.normal.x);
        inputHashValue = fnvFloat(inputHashValue, v.normal.y);
        inputHashValue = fnvFloat(inputHashValue, v.normal.z);
    }
    for (const auto& t : mesh.triangles) {
        for (const auto idx : t) inputHashValue = fnvDouble(inputHashValue, static_cast<double>(idx));
    }
    inputHashValue = fnvDouble(inputHashValue, static_cast<double>(layoutHashValue));
    const auto hashCamera = [&inputHashValue](const Camera& c) {
        std::uint64_t h = inputHashValue;
        h = fnvDouble(h, static_cast<double>(c.id));
        h = fnvDouble(h, static_cast<double>(c.width));
        h = fnvDouble(h, static_cast<double>(c.height));
        h = fnvDouble(h, c.intrinsics.fx);
        h = fnvDouble(h, c.intrinsics.fy);
        h = fnvDouble(h, c.intrinsics.cx);
        h = fnvDouble(h, c.intrinsics.cy);
        h = fnvDouble(h, c.intrinsics.k1);
        h = fnvDouble(h, c.intrinsics.k2);
        h = fnvDouble(h, c.intrinsics.p1);
        h = fnvDouble(h, c.intrinsics.p2);
        for (int i = 0; i < 9; ++i) h = fnvDouble(h, c.worldToCamera.rotation.m[i]);
        h = fnvDouble(h, c.worldToCamera.translation.x);
        h = fnvDouble(h, c.worldToCamera.translation.y);
        h = fnvDouble(h, c.worldToCamera.translation.z);
        return h;
    };
    std::vector<Camera> bakeCameras;
    for (const auto& def : bakeDefs) bakeCameras.push_back(makeCamera(def));
    std::vector<Camera> heldCameras;
    for (const auto& def : heldDefs) heldCameras.push_back(makeCamera(def));
    for (const auto& c : bakeCameras) inputHashValue = hashCamera(c);
    for (const auto& c : heldCameras) inputHashValue = hashCamera(c);

    const TexelMap texelMap = buildTexelMap(mesh, layout, components);
    const NyquistInfo nyquist = computeNyquist(texelMap, bakeCameras);
    auto paramsJson = [&params](std::ostringstream& out) {
        out << "{\"sineFx\":[" << num(params.sineFx[0]) << "," << num(params.sineFx[1]) << ","
            << num(params.sineFx[2]) << "],\"sineFy\":[" << num(params.sineFy[0]) << ","
            << num(params.sineFy[1]) << "," << num(params.sineFy[2]) << "],\"sinePhase\":["
            << num(params.sinePhase[0]) << "," << num(params.sinePhase[1]) << ","
            << num(params.sinePhase[2]) << "],\"sineAmp\":" << num(params.sineAmp)
            << ",\"smoothFx\":[" << num(params.smoothFx[0]) << "," << num(params.smoothFx[1]) << ","
            << num(params.smoothFx[2]) << "],\"smoothFy\":[" << num(params.smoothFy[0]) << ","
            << num(params.smoothFy[1]) << "," << num(params.smoothFy[2]) << "],\"smoothPhase\":["
            << num(params.smoothPhase[0]) << "," << num(params.smoothPhase[1]) << ","
            << num(params.smoothPhase[2]) << "],\"smoothAmp\":" << num(params.smoothAmp)
            << ",\"edgeTilt\":" << num(params.edgeTilt) << ",\"edgeOffset\":" << num(params.edgeOffset)
            << ",\"mainBendR\":" << num(params.mainBendR)
            << ",\"fineX\":" << num(params.fineX) << ",\"fineY\":" << num(params.fineY)
            << ",\"atlasTarget\":" << params.atlasTarget
            << ",\"texelsPerUnit\":" << num(params.texelsPerUnit) << "}";
    };
    if (geometryOnly) {
        Texture canonical = idealTexture(layout, texelMap, 0, params, false);
        dilateEvaluationGutter(canonical, layout, texelMap);
        const std::filesystem::path glbPath = outdir / "canonical.glb";
        const std::string exportJson =
            exportVariantJson(mesh, layout, canonical, bakeCameras, glbPath);
        std::ostringstream json;
        json << "{\"config\":\"" << config << "\",\"geometryOnly\":true"
             << ",\"kernel\":\"" << kKernelName << "\",\"crMacro\":" << W78_CR
             << ",\"inputHash\":" << inputHashValue;
        json << ",\"params\":";
        paramsJson(json);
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
        json << ",\"atlas\":{\"width\":" << layout.width << ",\"height\":" << layout.height
             << ",\"requested\":" << layout.requestedAtlasSize
             << ",\"charts\":" << layout.charts.size() << ",\"texelsPerUnit\":"
             << num(layout.texelsPerUnit) << ",\"coverage\":" << num(layout.coverage)
             << ",\"maxDistortion\":" << num(layout.maxDistortion)
             << ",\"meanDistortion\":" << num(layout.meanDistortion)
             << ",\"flippedTriangles\":" << layout.flippedTriangles
             << ",\"hash\":" << layoutHashValue << ",\"chartingSeamEdges\":" << layout.charting.seamEdges
             << ",\"chartingSeamVertices\":" << layout.charting.seamVertices
             << ",\"chartingCharts\":" << layout.charting.charts
             << ",\"validateOk\":true}";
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
        json << "],\"nyquist\":";
        nyquistJson(json, nyquist);
        json << ",\"canonicalGlb\":" << exportJson << "}\n";
        std::ofstream out(outdir / "geometry.json");
        if (!out) fail("cannot write geometry.json");
        out << json.str();
        std::cout << json.str();
        return 0;
    }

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

    BakeOptions prodBakeOptions; // production defaults (gutterDilation set below)
    prodBakeOptions.gutterDilation = 4;

    std::ostringstream json;
    json << "{\"config\":\"" << config << "\""
         << ",\"kernel\":\"" << kKernelName << "\",\"crMacro\":" << W78_CR
         << ",\"inputHash\":" << inputHashValue;
    json << ",\"params\":";
    paramsJson(json);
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
    json << "],\"nyquist\":";
    nyquistJson(json, nyquist);
    // Truth samples for the external field-formula check (both patterns).
    {
        json << ",\"truthSamples\":[";
        bool first = true;
        const char* samplePatterns[4] = {"sine", "fine", "smooth", "edge"};
        for (int pat = 0; pat < 4; ++pat) {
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
                    const Vec3 truth =
                        fieldRgb(frame.world[index], frame.component[index], pat, params);
                    const Vec3& w = frame.world[index];
                    if (!first) json << ",";
                    first = false;
                    json << "{\"pattern\":\"" << samplePatterns[pat] << "\",\"view\":" << hi
                         << ",\"x\":" << xy[0] << ",\"y\":" << xy[1] << ",\"world\":["
                         << num(w.x) << "," << num(w.y) << "," << num(w.z)
                         << "],\"component\":" << frame.component[index] << ",\"rgb\":["
                         << num(truth.x) << "," << num(truth.y) << "," << num(truth.z) << "]}";
                }
            }
        }
        json << "]";
    }
    // Shared texel-map binaries (row-major atlas texels, little-endian).
    {
        const std::filesystem::path texDir = outdir / "texbin";
        std::filesystem::create_directories(texDir);
        // W78: texel worlds serialized as float64 bit-exact (W77 stored
        // float32, which flipped one fine-cell hash at a cell boundary).
        std::vector<double> worldFlat;
        worldFlat.reserve(texelMap.count * 3);
        std::vector<std::uint8_t> edge(texelMap.count, 0);
        for (std::size_t t = 0; t < texelMap.count; ++t) {
            worldFlat.push_back(texelMap.world[t].x);
            worldFlat.push_back(texelMap.world[t].y);
            worldFlat.push_back(texelMap.world[t].z);
            if (!texelMap.covered[t]) continue;
            const std::int64_t tx = static_cast<std::int64_t>(t % layout.width);
            const std::int64_t ty = static_cast<std::int64_t>(t / layout.width);
            const std::pair<std::int64_t, std::int64_t> nb4[4] = {
                {1, 0}, {-1, 0}, {0, 1}, {0, -1}};
            for (const auto& nb : nb4) {
                const std::int64_t nx = tx + nb.first;
                const std::int64_t ny = ty + nb.second;
                if (nx < 0 || ny < 0 || nx >= layout.width || ny >= layout.height) {
                    edge[t] = 1;
                    continue;
                }
                const std::size_t nt = static_cast<std::size_t>(ny) * layout.width +
                                       static_cast<std::size_t>(nx);
                if (!texelMap.covered[nt] ||
                    texelMap.component[nt] != texelMap.component[t]) {
                    edge[t] = 1;
                }
            }
        }
        writeVector(texDir / "texel_world.f64", worldFlat);
        writeVector(texDir / "texel_covered.u8", texelMap.covered);
        std::vector<std::int8_t> comp8;
        comp8.reserve(texelMap.count);
        for (const auto c : texelMap.component) comp8.push_back(static_cast<std::int8_t>(c));
        writeVector(texDir / "texel_component.i8", comp8);
        writeVector(texDir / "texel_edge.u8", edge);
    }

    // Patterns x source controls. Every combo shares mesh/atlas/cameras and
    // the production raster-depth seam; only the field and the source-image
    // sampling control differ.
    const char* patternNames[4] = {"sine", "fine", "smooth", "edge"};
    const char* sourceNames[2] = {"point", "int"};
    BakeOptions noSeamOptions = prodBakeOptions;
    noSeamOptions.levelSeams = false;
    const std::filesystem::path texDir = outdir / "texbin";
    json << ",\"patterns\":{";
    for (int pattern = 0; pattern < 4; ++pattern) {
        if (pattern) json << ",";
        const std::string patName = patternNames[pattern];
        json << "\"" << patName << "\":{";
        // Held-out truth images for production evaluateTexture metrics only.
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
        // Evaluation-only ideal textures from analytic texel centres.
        Texture idealPoint = idealTexture(layout, texelMap, pattern, params, false);
        dilateEvaluationGutter(idealPoint, layout, texelMap);
        Texture idealTexint = idealTexture(layout, texelMap, pattern, params, true);
        dilateEvaluationGutter(idealTexint, layout, texelMap);
        writeVector(texDir / (patName + "_ideal_point.f32"), idealPoint.rgb);
        writeVector(texDir / (patName + "_ideal_texint.f32"), idealTexint.rgb);
        writeVector(texDir / (patName + "_ideal_point_valid.u8"), idealPoint.valid);
        writeVector(texDir / (patName + "_ideal_point_gutter.u8"), idealPoint.gutter);
        writeVector(texDir / (patName + "_ideal_texint_valid.u8"), idealTexint.valid);
        writeVector(texDir / (patName + "_ideal_texint_gutter.u8"), idealTexint.gutter);
        json << "\"idealPointGlb\":" << exportVariantJson(
                    mesh, layout, idealPoint, bakeCameras,
                    outdir / ("w78_" + patName + "_idealpoint.glb"))
             << ",\"idealTexintGlb\":" << exportVariantJson(
                    mesh, layout, idealTexint, bakeCameras,
                    outdir / ("w78_" + patName + "_idealttexint.glb"))
             << ",\"sources\":{";
        for (int source = 0; source < 2; ++source) {
            if (source) json << ",";
            const std::string srcName = sourceNames[source];
            json << "\"" << srcName << "\":{";
            struct PatternView {
                arcmesh::Pyramid pyramid;
            };
            std::vector<PatternView> patternViews;
            std::vector<std::uint64_t> sourceViewHashes;
            for (std::size_t i = 0; i < prepared.size(); ++i) {
                PatternView entry;
                LinearImage image = source == 0
                                        ? imageFromFrame(bakeFrames[i], pattern, params)
                                        : imageFromFrameIntegrated(bakeFrames[i], pattern,
                                                                   params);
                sourceViewHashes.push_back(fnvBytes(1469598103934665603ULL, image.rgba.data(),
                                                    image.rgba.size() * sizeof(float)));
                entry.pyramid = arcmesh::buildPyramid(std::move(image), 32);
                patternViews.push_back(std::move(entry));
            }
            json << "\"sourceViewHashes\":[";
            for (std::size_t i = 0; i < sourceViewHashes.size(); ++i) {
                if (i) json << ",";
                json << sourceViewHashes[i];
            }
            json << "]";
            std::vector<BakeSourceView> views;
            for (std::size_t i = 0; i < prepared.size(); ++i) {
                BakeSourceView view;
                view.camera = prepared[i].camera;
                view.pyramid = &patternViews[i].pyramid;
                view.depthMap = prepared[i].rasterDepth.data();
                views.push_back(view);
            }
            BakeStats statsProd, statsNoSeam;
            const Texture texProd = arcmesh::bakeTexture(mesh, layout, views.data(),
                                                         views.size(), prodBakeOptions,
                                                         &statsProd);
            const Texture texNoSeam = arcmesh::bakeTexture(mesh, layout, views.data(),
                                                           views.size(), noSeamOptions,
                                                           &statsNoSeam);
            const Replication rep =
                replicateBake(mesh, layout, texelMap, views, prodBakeOptions);
            // Replication validation: blend vs actual no-seam bake.
            std::size_t blendValidDiff = 0, blendValidCount = 0;
            double blendMaxDiff = 0.0;
            for (std::size_t t = 0; t < texelMap.count; ++t) {
                const bool a = texNoSeam.valid[t] != 0;
                const bool b = rep.blend.valid[t] != 0;
                if (a || b) ++blendValidCount;
                if (a != b) {
                    ++blendValidDiff;
                    continue;
                }
                if (!a) continue;
                for (int c = 0; c < 3; ++c) {
                    blendMaxDiff = std::max(
                        blendMaxDiff,
                        static_cast<double>(std::fabs(texNoSeam.rgb[t * 3 + c] -
                                                      rep.blend.rgb[t * 3 + c])));
                }
            }
            // Replication validation: per-view samples vs actual single-view bakes.
            double singleMaxDiff = 0.0;
            std::size_t singleValidDiff = 0, singleChecked = 0;
            for (std::size_t v = 0; v < views.size(); ++v) {
                const Texture texSingle = arcmesh::bakeTexture(
                    mesh, layout, &views[v], 1, noSeamOptions, nullptr);
                for (std::size_t t = 0; t < texelMap.count; ++t) {
                    if (texSingle.valid[t] == 0) continue;
                    ++singleChecked;
                    if (rep.viewValid[v * texelMap.count + t] == 0) {
                        ++singleValidDiff;
                        continue;
                    }
                    for (int c = 0; c < 3; ++c) {
                        singleMaxDiff = std::max(
                            singleMaxDiff,
                            static_cast<double>(std::fabs(
                                texSingle.rgb[t * 3 + c] -
                                rep.viewSamples[(v * texelMap.count + t) * 3 + c])));
                    }
                }
            }
            // Seam-levelling effect: production bake vs its no-seam twin.
            std::size_t seamValidDiff = 0, seamDiffChannels = 0;
            double seamMaxDiff = 0.0;
            for (std::size_t t = 0; t < texelMap.count; ++t) {
                if ((texProd.valid[t] != 0) != (texNoSeam.valid[t] != 0)) {
                    ++seamValidDiff;
                    continue;
                }
                if (texProd.valid[t] == 0) continue;
                for (int c = 0; c < 3; ++c) {
                    const double d = static_cast<double>(
                        std::fabs(texProd.rgb[t * 3 + c] - texNoSeam.rgb[t * 3 + c]));
                    if (d > 0.0) ++seamDiffChannels;
                    seamMaxDiff = std::max(seamMaxDiff, d);
                }
            }
            const arcmesh::TextureMetrics metrics = arcmesh::evaluateTexture(
                mesh, layout, texProd, views.data(), views.size(), heldViews.data(),
                heldViews.size());
            Texture bestDil = rep.best;
            dilateEvaluationGutter(bestDil, layout, texelMap);
            Texture l0Dil = rep.l0best;
            dilateEvaluationGutter(l0Dil, layout, texelMap);
            const std::string prefix = patName + "_" + srcName;
            writeVector(texDir / (prefix + "_prod.f32"), texProd.rgb);
            writeVector(texDir / (prefix + "_prod_valid.u8"), texProd.valid);
            writeVector(texDir / (prefix + "_prod_gutter.u8"), texProd.gutter);
            writeVector(texDir / (prefix + "_prod_sourceview.i32"), texProd.sourceView);
            writeVector(texDir / (prefix + "_replblend.f32"), rep.blend.rgb);
            writeVector(texDir / (prefix + "_replblend_valid.u8"), rep.blend.valid);
            writeVector(texDir / (prefix + "_best.f32"), bestDil.rgb);
            writeVector(texDir / (prefix + "_best_valid.u8"), rep.best.valid);
            writeVector(texDir / (prefix + "_l0best.f32"), l0Dil.rgb);
            writeVector(texDir / (prefix + "_l0best_valid.u8"), rep.l0best.valid);
            writeVector(texDir / (prefix + "_footprint_best.f32"), rep.footprintBest);
            writeVector(texDir / (prefix + "_level_best.u8"), rep.levelBest);
            writeVector(texDir / (prefix + "_bestview.i32"), rep.bestView);
            writeVector(texDir / (prefix + "_samplecount.u8"), rep.blend.sampleCount);
            writeVector(texDir / (prefix + "_viewchosen.f32"), rep.viewSamples);
            writeVector(texDir / (prefix + "_viewl0bil.f32"), rep.viewSamplesL0Bil);
            writeVector(texDir / (prefix + "_viewl0cr.f32"), rep.viewSamplesL0Cr);
            writeVector(texDir / (prefix + "_viewlevel.u8"), rep.viewLevel);
            writeVector(texDir / (prefix + "_viewvalid.u8"), rep.viewValid);
            json << ",\"prodBakeStats\":";
            bakeStatsJson(json, statsProd);
            json << ",\"noSeamBakeStats\":";
            bakeStatsJson(json, statsNoSeam);
            json << ",\"seamEffect\":{\"validDiffTexels\":" << seamValidDiff
                 << ",\"rgbDiffChannels\":" << seamDiffChannels
                 << ",\"maxAbsDiff\":" << num(seamMaxDiff) << "}";
            json << ",\"replication\":{\"blendValidDiffTexels\":" << blendValidDiff
                 << ",\"blendMaxAbsDiff\":" << num(blendMaxDiff)
                 << ",\"blendValidCount\":" << blendValidCount
                 << ",\"singleViewMaxAbsDiff\":" << num(singleMaxDiff)
                 << ",\"singleViewValidDiffTexels\":" << singleValidDiff
                 << ",\"singleViewCheckedTexels\":" << singleChecked
                 << ",\"candidates\":" << rep.candidates
                 << ",\"disagreements\":" << rep.disagreements
                 << ",\"l0Failures\":" << rep.l0Failures << ",\"levelHistogram\":[";
            for (std::size_t i = 0; i < rep.levelHistogram.size(); ++i) {
                if (i) json << ",";
                json << rep.levelHistogram[i];
            }
            json << "],\"footprintBins\":[";
            for (std::size_t i = 0; i < rep.footprintBins.size(); ++i) {
                if (i) json << ",";
                json << rep.footprintBins[i];
            }
            json << "],\"crOvershoot\":{\"samples\":" << rep.crStats.samples
                 << ",\"fallbacks\":" << rep.crStats.fallbacks
                 << ",\"outside01\":" << rep.crStats.outside01
                 << ",\"belowNeigh\":" << rep.crStats.belowNeigh
                 << ",\"aboveNeigh\":" << rep.crStats.aboveNeigh
                 << ",\"maxBelowNeigh\":" << num(rep.crStats.maxBelowNeigh)
                 << ",\"maxAboveNeigh\":" << num(rep.crStats.maxAboveNeigh)
                 << ",\"maxOutside01\":" << num(rep.crStats.maxOutside01) << "}}";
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
            json << ",\"prodGlb\":" << exportVariantJson(
                        mesh, layout, texProd, bakeCameras,
                        outdir / ("w78_" + patName + "_" + srcName + "_prod.glb"))
                 << ",\"bestGlb\":" << exportVariantJson(
                        mesh, layout, bestDil, bakeCameras,
                        outdir / ("w78_" + patName + "_" + srcName + "_best.glb"))
                 << "}"; // source
        }
        json << "}"; // sources
        json << "}"; // pattern
    }
    json << "}}\n";
    std::cout << json.str();
    return 0;
}
