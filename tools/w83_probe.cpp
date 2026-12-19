// W83 targeted CPU stress-qualification probe (evaluation only; never part
// of the product), derived from tools/w82_probe.cpp (same production
// bake/export seam, field/mask/metric definitions). The same probe is built
// twice: against the production src/geometry/bake.cpp (kernel 0, bilinear)
// and against the FROZEN byte-verified W82 connectivity overlay generated
// by tools/w82_gen_overlay.py (kernel 3 in the inherited macro, the single
// candidate under test; no new sampler, no constant changes). Every binary
// records level-0 samples under bilinear, unconditional CR and the W82
// connectivity rule for paired comparisons. Both builds link the W82
// additive raster overlay (winner triangle IDs recorded beside depth;
// depth/coverage proven byte-identical to production raster by
// tools/w82_raster_check.cpp).
//
// W83 scene (fresh synthetic; see Docs/07_validation/w83_preregistration.md):
// nine tessellation panels of one planar and one curved-piecewise surface
// (exact 1-to-4 subdivision and a diagonal flip, identical geometry/atlas
// density), two slit-band pairs bridged away from the footprint by a few
// long triangles (subpixel and wide slit), a smooth same-component curl
// self-occlusion whose adjacent facets turn 39 degrees (< the frozen
// cos40 gate), and a disconnected overlapping pair. Component labels and
// part labels below are evaluation-only stratification; no label, truth,
// alpha or mask enters any bake decision.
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
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>
#include <chrono>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#endif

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

#ifndef W82_KERNEL
#define W82_KERNEL 0
#endif
static_assert(W82_KERNEL >= 0 && W82_KERNEL <= 3,
              "W82_KERNEL must be 0 (bilinear), 1 (W79 guarded CR), 2 (W81 plane CR) "
              "or 3 (W82 connectivity CR)");
constexpr int kKernelId = W82_KERNEL;
constexpr bool kGuardKernel = kKernelId == 1;
constexpr bool kPlaneKernel = kKernelId == 2;
constexpr bool kConnKernel = kKernelId == 3;
constexpr const char* kKernelName = kConnKernel    ? "connectivityguarded-catmullrom-overlay"
                                    : kPlaneKernel ? "planeguarded-catmullrom-overlay"
                                    : kGuardKernel ? "guarded-catmullrom-overlay"
                                                   : "bilinear-prod";
// Paired native bake timing (W82): one warmup + this many measured reps.
constexpr std::size_t kTimingWarmup = 1;
constexpr std::size_t kTimingReps = 7;

[[noreturn]] void fail(const std::string& message)
{
    std::cerr << "w83_probe: " << message << '\n';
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
    // W83 fields (retained W82 prospective values; see preregistration).
    double sineFx[3] = {1.20, 1.85, 2.35};
    double sineFy[3] = {0.95, 1.25, 1.45};
    double sinePhase[3] = {-0.6, 1.4, 0.3};
    double sineAmp = 0.32;
    double smoothFx[3] = {0.31, 0.39, 0.48};
    double smoothFy[3] = {0.27, 0.33, 0.24};
    double smoothPhase[3] = {0.9, -1.1, 0.2};
    double smoothAmp = 0.30;
    double edgeTilt = 1.05;
    double edgeOffset = -0.05;
    double fineX = 17.0;
    double fineY = 13.5;
    // Textured background plane (world z) behind the mesh.
    double bgPlaneZ = 2.5;
    std::uint32_t atlasTarget = 704;
    double texelsPerUnit = 64.0;
};


void addGrid(Mesh& mesh, std::vector<ComponentInfo>& components, const std::string& name,
             std::uint32_t nx, std::uint32_t ny, double x0, double x1, double y0, double y1,
             const std::function<double(double, double)>& zAt,
             const std::function<double(double, double)>& dzDx,
             const std::function<double(double, double)>& dzDy, bool flipDiag = false)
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
            if (!flipDiag) {
                mesh.triangles.push_back({a, c, b});
                mesh.triangles.push_back({a, d, c});
            } else {
                mesh.triangles.push_back({a, d, b});
                mesh.triangles.push_back({b, d, c});
            }
        }
    }
    info.vertexCount =
        static_cast<std::uint32_t>(mesh.vertices.size()) - info.vertexFirst;
    info.triCount = static_cast<std::uint32_t>(mesh.triangles.size()) - info.triFirst;
    components.push_back(info);
}

// W83 builders. Component build order is frozen (preregistration):
//   0 plane_n2, 1 plane_n8, 2 plane_n24_diagA, 3 plane_n24_diagB,
//   4 plane_n72, 5 curved_sub0, 6 curved_sub1, 7 curved_sub2,
//   8 curved_sub3, 9 slit_sub_upper, 10 slit_sub_bridge, 11 slit_sub_lower,
//   12 slit_wide_upper, 13 slit_wide_bridge, 14 slit_wide_lower,
//   15 curl_lower, 16 curl_facet1, 17 curl_facet2, 18 curl_upper,
//   19 disc_back, 20 disc_front.
// ComponentInfo vertex ranges are informational only (the slit bridge
// shares band vertices by construction); triangle ranges are exact and
// are the only ranges the evaluation labels use.

// Curved exact-subdivision panel: the base patch is a piecewise-planar
// 6x3 grid on the analytic heightfield below; each subdivision level
// splits every triangle 1-to-4 with edge-midpoint vertices ON the base
// triangle planes, so the geometric surface is identical at every level
// (only the dual-graph hop distances change). Vertex normals on new
// vertices are the analytic normals (stored attribute only).
void addCurvedPanel(Mesh& mesh, std::vector<ComponentInfo>& components,
                    const std::string& name, double cx, double cy, double w, double h,
                    std::uint32_t baseNx, std::uint32_t baseNy, int subdiv, bool flip)
{
    const double z0 = 0.35;
    const auto zAt = [&](double x, double y) {
        const double dx = x - cx, dy = y - cy;
        const double xn = dx / (0.5 * w);
        return z0 + 0.38 * xn * xn +
               0.10 * std::sin(1.3 * dx) * std::cos(1.1 * dy);
    };
    const auto dzDx = [&](double x, double y) {
        const double dx = x - cx, dy = y - cy;
        return 0.76 * dx / ((0.5 * w) * (0.5 * w)) +
               0.13 * std::cos(1.3 * dx) * std::cos(1.1 * dy);
    };
    const auto dzDy = [&](double x, double y) {
        const double dx = x - cx, dy = y - cy;
        return -0.11 * std::sin(1.3 * dx) * std::sin(1.1 * dy);
    };
    struct LV {
        Vec3 pos;
        Vec3 normal;
    };
    std::vector<LV> verts;
    for (std::uint32_t j = 0; j <= baseNy; ++j) {
        for (std::uint32_t i = 0; i <= baseNx; ++i) {
            const double x = cx - 0.5 * w + w * static_cast<double>(i) / baseNx;
            const double y = cy - 0.5 * h + h * static_cast<double>(j) / baseNy;
            verts.push_back({{x, y, zAt(x, y)},
                             arcmesh::normalized(Vec3{dzDx(x, y), dzDy(x, y), -1.0})});
        }
    }
    const auto at = [&](std::uint32_t i, std::uint32_t j) {
        return static_cast<std::uint32_t>(j * (baseNx + 1) + i);
    };
    std::vector<std::array<std::uint32_t, 3>> tris;
    for (std::uint32_t j = 0; j < baseNy; ++j) {
        for (std::uint32_t i = 0; i < baseNx; ++i) {
            const std::uint32_t a = at(i, j), b = at(i + 1, j);
            const std::uint32_t c = at(i + 1, j + 1), d = at(i, j + 1);
            if (!flip) {
                tris.push_back({a, c, b});
                tris.push_back({a, d, c});
            } else {
                tris.push_back({a, d, b});
                tris.push_back({b, d, c});
            }
        }
    }
    for (int s = 0; s < subdiv; ++s) {
        std::map<std::pair<std::uint32_t, std::uint32_t>, std::uint32_t> mid;
        const auto midpoint = [&](std::uint32_t i, std::uint32_t j) {
            const auto key = std::minmax(i, j);
            const auto found = mid.find(key);
            if (found != mid.end()) return found->second;
            LV v;
            v.pos = (verts[i].pos + verts[j].pos) * 0.5;
            Vec3 n = (verts[i].normal + verts[j].normal) * 0.5;
            v.normal = arcmesh::norm(n) > 0.0 ? arcmesh::normalized(n) : verts[i].normal;
            const auto idx = static_cast<std::uint32_t>(verts.size());
            verts.push_back(v);
            mid[key] = idx;
            return idx;
        };
        std::vector<std::array<std::uint32_t, 3>> next;
        next.reserve(tris.size() * 4);
        for (const auto& t : tris) {
            const std::uint32_t a = t[0], b = t[1], c = t[2];
            const std::uint32_t ab = midpoint(a, b);
            const std::uint32_t bc = midpoint(b, c);
            const std::uint32_t ca = midpoint(c, a);
            next.push_back({a, ab, ca});
            next.push_back({ab, b, bc});
            next.push_back({ca, bc, c});
            next.push_back({ab, bc, ca});
        }
        tris = std::move(next);
    }
    ComponentInfo info;
    info.name = name;
    info.vertexFirst = static_cast<std::uint32_t>(mesh.vertices.size());
    info.triFirst = static_cast<std::uint32_t>(mesh.triangles.size());
    for (const auto& v : verts) mesh.vertices.push_back({v.pos, v.normal, 1.0f});
    for (const auto& t : tris) mesh.triangles.push_back({t[0] + info.vertexFirst,
                                                         t[1] + info.vertexFirst,
                                                         t[2] + info.vertexFirst});
    info.vertexCount = static_cast<std::uint32_t>(verts.size());
    info.triCount = static_cast<std::uint32_t>(tris.size());
    components.push_back(info);
}

// Slit-band pair: two coplanar bands (3 long quads each along x, one row)
// separated by a narrow gap, joined at the west end by a single bridge
// quad filling the gap over the first column only. The bridge shares real
// vertices/edges with both bands, so the dual path from the middle band
// triangle to the other band runs through the (projected-distant) bridge
// in a few hops because every triangle is long. Component order pushed:
// upper, bridge, lower.
void addSlitPair(Mesh& mesh, std::vector<ComponentInfo>& components,
                 const std::string& upperName, const std::string& bridgeName,
                 const std::string& lowerName, double x0, double x1, double yU0,
                 double yU1, double yL0, double yL1, double z)
{
    const Vec3 n{0.0, 0.0, -1.0};
    const std::uint32_t vFirst = static_cast<std::uint32_t>(mesh.vertices.size());
    const std::uint32_t tFirst = static_cast<std::uint32_t>(mesh.triangles.size());
    // Upper vertices U[i][j], i=0..3 (x), j=0 top,1 bottom; then lower L.
    std::uint32_t U[4][2];
    std::uint32_t L[4][2];
    for (int i = 0; i < 4; ++i) {
        const double x = x0 + (x1 - x0) * static_cast<double>(i) / 3.0;
        U[i][0] = static_cast<std::uint32_t>(mesh.vertices.size());
        mesh.vertices.push_back({{x, yU0, z}, n, 1.0f});
        U[i][1] = static_cast<std::uint32_t>(mesh.vertices.size());
        mesh.vertices.push_back({{x, yU1, z}, n, 1.0f});
    }
    for (int i = 0; i < 4; ++i) {
        const double x = x0 + (x1 - x0) * static_cast<double>(i) / 3.0;
        L[i][0] = static_cast<std::uint32_t>(mesh.vertices.size());
        mesh.vertices.push_back({{x, yL0, z}, n, 1.0f});
        L[i][1] = static_cast<std::uint32_t>(mesh.vertices.size());
        mesh.vertices.push_back({{x, yL1, z}, n, 1.0f});
    }
    const auto quad = [&](std::uint32_t a, std::uint32_t b, std::uint32_t c,
                          std::uint32_t d) {
        // a top-left, b top-right, c bottom-right, d bottom-left.
        mesh.triangles.push_back({a, c, b});
        mesh.triangles.push_back({a, d, c});
    };
    for (int i = 0; i < 3; ++i) quad(U[i][0], U[i + 1][0], U[i + 1][1], U[i][1]);
    const std::uint32_t tBridge = static_cast<std::uint32_t>(mesh.triangles.size());
    // Bridge quad: top edge = west upper bottom segment (U[0][1]-U[1][1]),
    // bottom edge = west lower top segment (L[0][0]-L[1][0]).
    quad(U[0][1], U[1][1], L[1][0], L[0][0]);
    const std::uint32_t tLower = static_cast<std::uint32_t>(mesh.triangles.size());
    for (int i = 0; i < 3; ++i) quad(L[i][0], L[i + 1][0], L[i + 1][1], L[i][1]);
    ComponentInfo up{upperName, vFirst, 8, tFirst, 6};
    ComponentInfo br{bridgeName, U[0][1], 4, tBridge, 2};
    ComponentInfo lo{lowerName, vFirst + 8, 8, tLower, 6};
    components.push_back(up);
    components.push_back(br);
    components.push_back(lo);
}

// Smooth curl self-occlusion: one ribbon strip (stations along a path in
// the xz plane, extruded across y). Lower segment heads +x, then two
// facets turn 39 degrees each toward the cameras, and the flap heads at
// 117 degrees from the lower direction, folding back over the lower
// layer in projection. Every junction normal dot is cos(39deg) > the
// frozen cos(40deg) gate, so every edge on the path is walk-eligible;
// the flap is front-facing only from steep western views (by design).
void addCurl(Mesh& mesh, std::vector<ComponentInfo>& components, double y0, double y1,
             double xWest, double xBend, double zBack, double curlLen, double flapLen)
{
    const double kDeg = 3.14159265358979323846 / 180.0;
    const auto dirAt = [&](double deg) {
        const double a = deg * kDeg;
        return Vec3{std::cos(a), 0.0, -std::sin(a)}; // (x, z) station step
    };
    const auto nrmAt = [&](double deg) {
        const Vec3 d = dirAt(deg);
        return Vec3{d.z, 0.0, -d.x}; // front normal, rotates with direction
    };
    std::vector<Vec3> stations;
    stations.push_back(Vec3{xWest, 0.0, zBack});
    stations.push_back(Vec3{xBend, 0.0, zBack});
    stations.push_back(stations[1] + dirAt(35.0) * curlLen);
    stations.push_back(stations[2] + dirAt(70.0) * curlLen);
    stations.push_back(stations[3] + dirAt(105.0) * flapLen);
    const double segDeg[4] = {0.0, 35.0, 70.0, 105.0};
    ComponentInfo info;
    info.vertexFirst = static_cast<std::uint32_t>(mesh.vertices.size());
    info.triFirst = static_cast<std::uint32_t>(mesh.triangles.size());
    // Station vertex normals: bisectors at interior stations.
    std::uint32_t stationVert[5][2];
    for (int s = 0; s < 5; ++s) {
        Vec3 nv;
        if (s == 0) {
            nv = nrmAt(segDeg[0]);
        } else if (s == 4) {
            nv = nrmAt(segDeg[3]);
        } else {
            nv = arcmesh::normalized(nrmAt(segDeg[s - 1]) + nrmAt(segDeg[s]));
        }
        for (int side = 0; side < 2; ++side) {
            const double y = side == 0 ? y0 : y1;
            stationVert[s][side] = static_cast<std::uint32_t>(mesh.vertices.size());
            mesh.vertices.push_back(
                {{stations[s].x, y, stations[s].z}, nv, 1.0f});
        }
    }
    const char* segNames[4] = {"curl_lower", "curl_facet1", "curl_facet2",
                               "curl_upper"};
    for (int s = 0; s < 4; ++s) {
        ComponentInfo seg;
        seg.name = segNames[s];
        seg.vertexFirst = stationVert[s][0];
        seg.triFirst = static_cast<std::uint32_t>(mesh.triangles.size());
        // a=(S,y0) b=(S,y1) c=(S+1,y1) d=(S+1,y0): (a,c,d),(a,b,c) faces -z.
        const std::uint32_t a = stationVert[s][0], b = stationVert[s][1];
        const std::uint32_t c = stationVert[s + 1][1], d = stationVert[s + 1][0];
        mesh.triangles.push_back({a, c, d});
        mesh.triangles.push_back({a, b, c});
        seg.vertexCount = 4;
        seg.triCount = 2;
        components.push_back(seg);
    }
}

std::vector<ComponentInfo> buildMesh(const SceneParams& p, Mesh& mesh)
{
    (void)p;
    std::vector<ComponentInfo> components;
    const double pw = 1.50, ph = 0.85;
    const auto planePanel = [&](const std::string& name, double cx, double cy,
                                std::uint32_t nx, std::uint32_t ny, bool flip) {
        addGrid(mesh, components, name, nx, ny, cx - 0.5 * pw, cx + 0.5 * pw,
                cy - 0.5 * ph, cy + 0.5 * ph,
                [&](double x, double y) {
                    return 0.30 + 0.18 * (x - cx) - 0.10 * (y - cy);
                },
                [&](double, double) { return 0.18; },
                [&](double, double) { return -0.10; }, flip);
    };
    planePanel("plane_n2", -2.30, -2.05, 2, 2, false);
    planePanel("plane_n8", 0.0, -2.05, 8, 5, false);
    planePanel("plane_n24_diagA", 2.30, -2.05, 24, 14, false);
    planePanel("plane_n24_diagB", -2.30, -1.00, 24, 14, true);
    planePanel("plane_n72", 0.0, -1.00, 72, 41, false);
    addCurvedPanel(mesh, components, "curved_sub0", 2.30, -1.00, pw, ph, 6, 3, 0,
                   false);
    addCurvedPanel(mesh, components, "curved_sub1", -2.30, 0.05, pw, ph, 6, 3, 1,
                   false);
    addCurvedPanel(mesh, components, "curved_sub2", 0.0, 0.05, pw, ph, 6, 3, 2,
                   false);
    addCurvedPanel(mesh, components, "curved_sub3", 2.30, 0.05, pw, ph, 6, 3, 3,
                   false);
    addSlitPair(mesh, components, "slit_sub_upper", "slit_sub_bridge",
                "slit_sub_lower", -3.00, -0.55, 0.72, 1.04, 1.058, 1.378, 0.30);
    addSlitPair(mesh, components, "slit_wide_upper", "slit_wide_bridge",
                "slit_wide_lower", -0.25, 2.20, 0.72, 1.04, 1.18, 1.50, 0.30);
    addCurl(mesh, components, 1.78, 2.48, -2.95, -0.75, 0.50, 0.28, 1.55);
    addGrid(mesh, components, "disc_back", 4, 3, 0.35, 2.65, 1.78, 2.56,
            [&](double x, double y) { return 0.55 + 0.05 * (x - 1.5); },
            [&](double, double) { return 0.05; },
            [&](double, double) { return 0.0; }, false);
    addGrid(mesh, components, "disc_front", 4, 3, 1.35, 3.05, 1.86, 2.50,
            [&](double x, double y) {
                return -0.05 + 0.45 * (y - 2.18) + 0.05 * (x - 2.20);
            },
            [&](double, double) { return 0.05; },
            [&](double, double) { return 0.45; }, false);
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

// W83 flat-colour table (evaluation only; one constant per component so
// within-surface CR is exact and any flat loss is cross-part
// contamination). Slit pairs and the curl/disc pairs are strongly
// contrasting by construction.
Vec3 flatColourFor(int component)
{
    constexpr Vec3 kFlat[21] = {
        {0.72, 0.28, 0.45}, // 0 plane_n2
        {0.30, 0.70, 0.25}, // 1 plane_n8
        {0.85, 0.45, 0.15}, // 2 plane_n24_diagA
        {0.25, 0.45, 0.85}, // 3 plane_n24_diagB
        {0.55, 0.25, 0.75}, // 4 plane_n72
        {0.80, 0.65, 0.20}, // 5 curved_sub0
        {0.20, 0.80, 0.65}, // 6 curved_sub1
        {0.65, 0.30, 0.30}, // 7 curved_sub2
        {0.35, 0.55, 0.85}, // 8 curved_sub3
        {0.88, 0.12, 0.12}, // 9 slit_sub_upper (red)
        {0.55, 0.55, 0.55}, // 10 slit_sub_bridge
        {0.10, 0.18, 0.92}, // 11 slit_sub_lower (blue)
        {0.88, 0.35, 0.10}, // 12 slit_wide_upper
        {0.55, 0.55, 0.55}, // 13 slit_wide_bridge
        {0.12, 0.75, 0.85}, // 14 slit_wide_lower
        {0.92, 0.78, 0.12}, // 15 curl_lower (yellow)
        {0.75, 0.55, 0.30}, // 16 curl_facet1
        {0.55, 0.35, 0.55}, // 17 curl_facet2
        {0.68, 0.12, 0.78}, // 18 curl_upper (magenta)
        {0.15, 0.82, 0.35}, // 19 disc_back (green)
        {0.90, 0.38, 0.15}, // 20 disc_front (orange)
    };
    if (component < 0 || component >= 21) return Vec3{0.50, 0.50, 0.50};
    return kFlat[component];
}

// Evaluation-only surface-part label: components sharing a physical
// surface/segment group share a part (curl facets group with curl_lower;
// every other component is its own part). Used only to stratify
// diagnostics; never by any bake decision.
int partOfComponent(int component)
{
    switch (component) {
    case 16:
    case 17:
        return 15;
    default:
        return component;
    }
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
    } else if (pattern == 4) {
        // Matched flat-colour control: one constant colour per component
        // (no within-surface variation except across the curl facet
        // boundaries, which are within-surface steps), so flat losses on
        // the slit/disc/curl parts isolate cross-part contamination.
        colour = flatColourFor(component);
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
    return colour;
}

// Contrasting textured background on the plane z = bgPlaneZ (evaluation
// fixture only; the production bake just reads the resulting RGB). Checker
// in R, x-stripes in G, y-stripes in B, plus a small smooth gradient, all
// clamped into (0, 1) so leakage is visible against every field pattern.
Vec3 backgroundRgb(double wx, double wy)
{
    const auto par = [](double v) {
        const auto k = static_cast<long long>(std::floor(v));
        return static_cast<int>(((k % 2) + 2) % 2);
    };
    const double grad = 0.03 * std::sin(wx * 1.3) * std::cos(wy * 1.1);
    const double r = (par(wx * 2.2) ^ par(wy * 2.2)) ? 0.90 : 0.10;
    const double g = par(wx * 3.1 + 0.37) ? 0.86 : 0.16;
    const double b = par(wy * 2.7 - 0.21) ? 0.82 : 0.12;
    return Vec3{std::clamp(r + grad, 0.03, 0.97), std::clamp(g + grad, 0.03, 0.97),
                std::clamp(b - grad, 0.03, 0.97)};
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
    std::vector<Vec3> background; // textured background colour when uncovered
    std::vector<char> backgroundValid;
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
                            const Camera& camera, const Distortion& distortion, double bgPlaneZ,
                            const arcmesh::TriangleBvh& bvh)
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
    frame.background.assign(pixels, Vec3{0.5, 0.5, 0.5});
    frame.backgroundValid.assign(pixels, 0);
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
            // Independent ray direction/undistortion above; the first-hit
            // query itself uses the production BVH traversal (Moller-
            // Trumbore at the leaves, two-sided like the W82 brute-force
            // scan) purely as an accelerator over ~20k triangles. The
            // fully independent segment oracle lives in the evaluator.
            // Front-face only (matching the production rasteriser's
            // backface cull): skip hits whose geometric normal faces
            // away from the camera and continue to the next hit behind.
            arcmesh::RayHit hit;
            {
                double tMin = 1e-9;
                for (int attempt = 0; attempt < 8; ++attempt) {
                    hit = bvh.firstHit(origin, dirWorld, tMin,
                                       std::numeric_limits<double>::infinity());
                    if (!hit.hit) break;
                    const auto& tri = mesh.triangles[hit.triangle];
                    const Vec3 fn = arcmesh::cross(
                        mesh.vertices[tri[1]].position - mesh.vertices[tri[0]].position,
                        mesh.vertices[tri[2]].position - mesh.vertices[tri[0]].position);
                    if (arcmesh::dot(fn, dirWorld) < 0.0) break; // front-facing
                    tMin = hit.t + 1e-9;
                    hit.hit = false;
                }
            }
            double best = std::numeric_limits<double>::infinity();
            std::uint32_t bestTri = 0;
            double bestU = 0.0, bestV = 0.0;
            if (hit.hit) {
                best = hit.t;
                bestTri = hit.triangle;
                bestU = hit.u;
                bestV = hit.v;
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
            } else if (dirWorld.z > 1e-9) {
                const double t = (bgPlaneZ - origin.z) / dirWorld.z;
                if (t > 0.0) {
                    const Vec3 bp = origin + dirWorld * t;
                    frame.background[index] = backgroundRgb(bp.x, bp.y);
                    frame.backgroundValid[index] = 1;
                }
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
        float* pixel = image.pixel(static_cast<std::uint32_t>(i % image.width),
                                   static_cast<std::uint32_t>(i / image.width));
        // W80: alpha is forced opaque everywhere (the guard must not and does
        // not use alpha); uncovered pixels carry the contrasting textured
        // background, never black.
        pixel[3] = 1.0f;
        if (!frame.covered[i]) {
            const Vec3& bg = frame.background[i];
            pixel[0] = static_cast<float>(bg.x);
            pixel[1] = static_cast<float>(bg.y);
            pixel[2] = static_cast<float>(bg.z);
            continue;
        }
        const Vec3 colour = fieldRgb(frame.world[i], frame.component[i], pattern, params);
        pixel[0] = static_cast<float>(colour.x);
        pixel[1] = static_cast<float>(colour.y);
        pixel[2] = static_cast<float>(colour.z);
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
            float* pixel = image.pixel(x, y);
            pixel[3] = 1.0f; // W80: alpha opaque everywhere
            if (!frame.covered[index]) {
                const Vec3& bg = frame.background[index];
                pixel[0] = static_cast<float>(bg.x);
                pixel[1] = static_cast<float>(bg.y);
                pixel[2] = static_cast<float>(bg.z);
                continue;
            }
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
            pixel[0] = static_cast<float>(colour.x);
            pixel[1] = static_cast<float>(colour.y);
            pixel[2] = static_cast<float>(colour.z);
        }
    }
    return image;
}

// Production depth seam, mirrored from View::finalise (surface_stage.cpp:103-110),
// plus the W82 raster overlay's winner-triangle IDs recorded beside depth
// (RenderedView::triangleId, filled by the additive overlay raster; the
// depth/coverage values are the production rasteriser's, proven identical by
// tools/w82_raster_check.cpp).
std::vector<SweepPixel> rasterDepthMap(const Mesh& mesh, const Camera& camera,
                                       std::vector<std::uint32_t>* triangleIds = nullptr)
{
    const RenderedView depth = arcmesh::renderUntextured(mesh, camera);
    std::vector<SweepPixel> map(depth.depth.size());
    for (std::size_t pixel = 0; pixel < map.size(); ++pixel) {
        map[pixel].valid = depth.coverage[pixel] != 0;
        map[pixel].depth = depth.depth[pixel];
        map[pixel].inverseDepth =
            depth.depth[pixel] > 0.0 ? 1.0 / depth.depth[pixel] : 0.0;
    }
    if (triangleIds != nullptr) *triangleIds = depth.triangleId;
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
    // Current geometric triangle corners in bakeTexture's layout-corner order
    // (position0/1/2), so the plane replication performs identical arithmetic
    // to the overlay (W81).
    std::vector<Vec3> triP0;
    std::vector<Vec3> triP1;
    std::vector<Vec3> triP2;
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
    map.triP0.assign(map.count, Vec3{});
    map.triP1.assign(map.count, Vec3{});
    map.triP2.assign(map.count, Vec3{});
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
                map.triP0[texel] = p0;
                map.triP1[texel] = p1;
                map.triP2[texel] = p2;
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

// W80 depth guard (probe replication of the generated overlay's
// sampleGuardedCatmullRom; validated against the actual guarded bake by the
// replication checks). The depth source is ONLY the BakeSourceView depth map
// (production renderUntextured seam); projectedDepth is the sample's own
// camera-z depth and margin is BakeOptions::occlusionMarginRelative. Tap
// order is row-major over y0-1..y0+2 / x0-1..x0+2; the category is the first
// failing tap (invalid -> bad depth -> near -> far checked in that order per
// tap). Border is decided before the depth checks, exactly like the overlay.
enum class GuardCat : std::uint8_t {
    NotL0 = 0,
    Accept = 1,
    Border = 2,
    NoDepth = 3,
    TapInvalid = 4,
    TapBadDepth = 5,
    TapNear = 6,
    TapFar = 7,
    GuardInput = 8,
};

struct GuardStats {
    std::size_t l0 = 0;
    std::size_t accepted = 0;
    std::size_t border = 0;
    std::size_t noDepth = 0;
    std::size_t tapInvalid = 0;
    std::size_t tapBadDepth = 0;
    std::size_t tapNear = 0;
    std::size_t tapFar = 0;
    std::size_t guardInput = 0;
    double fallbackDiffVsBilMax = 0.0;
    double acceptedDiffVsCrMax = 0.0;
    std::size_t missingDepthChecked = 0;
    double missingDepthMaxDiff = 0.0;
    CrStats acceptedCrStats; // overshoot of raw CR on ACCEPTED reads only
};

// Per-component (texel component) guard exercise for accepted reads. The
// cross-surface fields are evaluation-only stratifications: source-frame
// component labels never feed the guard decision (which reads production
// depth only); they only record whether an ACCEPTED read's taps landed on a
// foreign surface or on uncovered (textured background) source pixels.
struct CompGuardStats {
    std::size_t l0 = 0;
    std::size_t accepted = 0;
    std::size_t border = 0;
    std::size_t noDepth = 0;
    std::size_t tapInvalid = 0;
    std::size_t tapBadDepth = 0;
    std::size_t tapNear = 0;
    std::size_t tapFar = 0;
    std::size_t guardInput = 0;
    std::size_t acceptedClean = 0;      // no foreign tap
    std::size_t acceptedCrossComp = 0;  // >=1 tap on another component
    std::size_t acceptedCrossBg = 0;    // >=1 tap uncovered in the source frame
    std::size_t acceptedCrossAny = 0;   // >=1 foreign tap of either kind
    std::size_t foreignTaps = 0;        // total foreign taps over accepted reads
    std::size_t overshootOutside01 = 0; // accepted reads outside [0,1] (any channel)
    double maxOutside01 = 0.0;
    double maxNeighOvershoot = 0.0;
};

GuardCat guardCategory(const LinearImage& image, double u, double v,
                       const SweepPixel* depthMap, std::uint32_t camW, std::uint32_t camH,
                       double projectedDepth, double marginRelative)
{
    constexpr double kEps = 1e-4;
    if (image.width == 0 || image.height == 0 || !std::isfinite(u) || !std::isfinite(v)) {
        return GuardCat::GuardInput;
    }
    const double maxX = static_cast<double>(image.width) - 1.0;
    const double maxY = static_cast<double>(image.height) - 1.0;
    if (u < -kEps || v < -kEps || u > maxX + kEps || v > maxY + kEps) {
        return GuardCat::GuardInput;
    }
    u = std::clamp(u, 0.0, maxX);
    v = std::clamp(v, 0.0, maxY);
    const auto x0 = static_cast<std::int64_t>(std::floor(u));
    const auto y0 = static_cast<std::int64_t>(std::floor(v));
    if (x0 < 1 || y0 < 1 || x0 + 2 > static_cast<std::int64_t>(image.width) - 1 ||
        y0 + 2 > static_cast<std::int64_t>(image.height) - 1) {
        return GuardCat::Border;
    }
    if (depthMap == nullptr) {
        return GuardCat::NoDepth;
    }
    if (camW != image.width || camH != image.height || !std::isfinite(projectedDepth) ||
        !(projectedDepth > 0.0) || !std::isfinite(marginRelative) || marginRelative < 0.0) {
        return GuardCat::GuardInput;
    }
    const double tolerance = marginRelative * projectedDepth;
    for (std::int64_t ty = y0 - 1; ty <= y0 + 2; ++ty) {
        for (std::int64_t tx = x0 - 1; tx <= x0 + 2; ++tx) {
            const SweepPixel& entry = depthMap[static_cast<std::size_t>(ty) * camW +
                                               static_cast<std::size_t>(tx)];
            if (!entry.valid) {
                return GuardCat::TapInvalid;
            }
            const double tapDepth = entry.depth;
            if (!std::isfinite(tapDepth) || !(tapDepth > 0.0)) {
                return GuardCat::TapBadDepth;
            }
            if (tapDepth < projectedDepth - tolerance) {
                return GuardCat::TapNear;
            }
            if (tapDepth > projectedDepth + tolerance) {
                return GuardCat::TapFar;
            }
        }
    }
    return GuardCat::Accept;
}

bool sampleGuardedProbe(const LinearImage& image, double u, double v,
                        const SweepPixel* depthMap, std::uint32_t camW, std::uint32_t camH,
                        double projectedDepth, double marginRelative, Vec3& colour,
                        GuardCat* catOut)
{
    const GuardCat cat = guardCategory(image, u, v, depthMap, camW, camH, projectedDepth,
                                       marginRelative);
    if (catOut != nullptr) *catOut = cat;
    if (cat == GuardCat::Accept) {
        return sampleCatmullRomProbe(image, u, v, colour, nullptr);
    }
    if (cat == GuardCat::GuardInput && (image.width == 0 || image.height == 0 ||
                                        !std::isfinite(u) || !std::isfinite(v))) {
        return false;
    }
    return sampleLevelBilinear(image, u, v, colour);
}

// W81 plane guard (probe replication of the generated overlay's
// samplePlaneGuardedCatmullRom; validated against the actual plane-guarded
// bake by the replication checks). For every 4x4 tap the production depth
// (BakeSourceView depth map ONLY) is compared with the camera-z depth
// predicted by intersecting the tap ray -- production unproject() through
// the integer tap centre -- with the CURRENT geometric triangle plane
// through the texel's source-triangle corners (never the smoothed
// interpolated normals in TexelMap). Fixed tolerance kPlaneTolRel = 2^-12
// (4096 float32 rounding units; derivation in tools/w81_gen_overlay.py and
// the W81 preregistration). Uncertain predictions (degenerate plane,
// near-parallel ray, invalid undistortion, non-finite/non-positive
// prediction) and every other failure fall back to exact bilinear. Tap order
// is row-major; the category is the first failing tap (invalid -> bad depth
// -> uncertain -> near -> far), with the overlay's whole-plane well-posedness
// probe at the sample point reported as Uncertain before the tap loop.
constexpr double kPlaneTolRel = 1.0 / 4096.0;
constexpr double kPlaneMinSinTriangle = 1e-3;
constexpr double kPlaneMinRayCos = 0.02;

bool planePredictedDepthProbe(const Camera& camera, double tapU, double tapV, const Vec3& p0,
                              const Vec3& p1, const Vec3& p2, double& depth)
{
    const Vec3 edge1 = p1 - p0;
    const Vec3 edge2 = p2 - p0;
    const Vec3 planeNormal = arcmesh::cross(edge1, edge2);
    const double edgeLengths = arcmesh::norm(edge1) * arcmesh::norm(edge2);
    const double normalLength = arcmesh::norm(planeNormal);
    if (!(edgeLengths > 0.0) || !(normalLength > 0.0) ||
        normalLength / edgeLengths < kPlaneMinSinTriangle) {
        return false;
    }
    if (!std::isfinite(tapU) || !std::isfinite(tapV)) {
        return false;
    }
    const arcmesh::UnprojectedPoint ray = arcmesh::unproject(camera, tapU, tapV, 1.0);
    if (!ray.valid) {
        return false;
    }
    const Vec3 origin = camera.worldToCamera.center();
    const Vec3 dirWorld = ray.world - origin;
    const double dirLength = arcmesh::norm(dirWorld);
    const double denominator = arcmesh::dot(planeNormal, dirWorld);
    if (!(dirLength > 0.0) ||
        !(std::fabs(denominator) >= kPlaneMinRayCos * normalLength * dirLength)) {
        return false;
    }
    const double t = arcmesh::dot(planeNormal, p0 - origin) / denominator;
    if (!std::isfinite(t) || !(t > 0.0)) {
        return false;
    }
    const Vec3 hit = camera.worldToCamera.apply(origin + dirWorld * t);
    if (!std::isfinite(hit.z) || !(hit.z > arcmesh::minimumCameraDepth)) {
        return false;
    }
    depth = hit.z;
    return true;
}

enum class PlaneCat : std::uint8_t {
    NotL0 = 0,
    Accept = 1,
    Border = 2,
    NoDepth = 3,
    TapInvalid = 4,
    TapBadDepth = 5,
    PlaneNear = 6,
    PlaneFar = 7,
    PlaneInput = 8,
    Uncertain = 9,
};

struct PlaneStats {
    std::size_t l0 = 0;
    std::size_t accepted = 0;
    std::size_t border = 0;
    std::size_t noDepth = 0;
    std::size_t tapInvalid = 0;
    std::size_t tapBadDepth = 0;
    std::size_t planeNear = 0;
    std::size_t planeFar = 0;
    std::size_t planeInput = 0;
    std::size_t uncertain = 0;
    double fallbackDiffVsBilMax = 0.0;
    double acceptedDiffVsCrMax = 0.0;
    std::size_t missingDepthChecked = 0;
    double missingDepthMaxDiff = 0.0;
    CrStats acceptedCrStats; // overshoot of raw CR on ACCEPTED reads only
};

struct CompPlaneStats {
    std::size_t l0 = 0;
    std::size_t accepted = 0;
    std::size_t border = 0;
    std::size_t noDepth = 0;
    std::size_t tapInvalid = 0;
    std::size_t tapBadDepth = 0;
    std::size_t planeNear = 0;
    std::size_t planeFar = 0;
    std::size_t planeInput = 0;
    std::size_t uncertain = 0;
    std::size_t acceptedClean = 0;
    std::size_t acceptedCrossComp = 0;
    std::size_t acceptedCrossBg = 0;
    std::size_t acceptedCrossAny = 0;
    std::size_t foreignTaps = 0;
    std::size_t overshootOutside01 = 0;
    double maxOutside01 = 0.0;
    double maxNeighOvershoot = 0.0;
};

PlaneCat planeCategory(const LinearImage& image, double u, double v,
                       const SweepPixel* depthMap, const Camera& camera, const Vec3& p0,
                       const Vec3& p1, const Vec3& p2)
{
    constexpr double kEps = 1e-4;
    if (image.width == 0 || image.height == 0 || !std::isfinite(u) || !std::isfinite(v)) {
        return PlaneCat::PlaneInput;
    }
    const double maxX = static_cast<double>(image.width) - 1.0;
    const double maxY = static_cast<double>(image.height) - 1.0;
    if (u < -kEps || v < -kEps || u > maxX + kEps || v > maxY + kEps) {
        return PlaneCat::PlaneInput;
    }
    u = std::clamp(u, 0.0, maxX);
    v = std::clamp(v, 0.0, maxY);
    const auto x0 = static_cast<std::int64_t>(std::floor(u));
    const auto y0 = static_cast<std::int64_t>(std::floor(v));
    if (x0 < 1 || y0 < 1 || x0 + 2 > static_cast<std::int64_t>(image.width) - 1 ||
        y0 + 2 > static_cast<std::int64_t>(image.height) - 1) {
        return PlaneCat::Border;
    }
    if (depthMap == nullptr) {
        return PlaneCat::NoDepth;
    }
    if (camera.width != image.width || camera.height != image.height) {
        return PlaneCat::PlaneInput;
    }
    double probeDepth = 0.0;
    if (!planePredictedDepthProbe(camera, u, v, p0, p1, p2, probeDepth)) {
        return PlaneCat::Uncertain;
    }
    for (std::int64_t ty = y0 - 1; ty <= y0 + 2; ++ty) {
        for (std::int64_t tx = x0 - 1; tx <= x0 + 2; ++tx) {
            const SweepPixel& entry =
                depthMap[static_cast<std::size_t>(ty) * camera.width +
                         static_cast<std::size_t>(tx)];
            if (!entry.valid) {
                return PlaneCat::TapInvalid;
            }
            const double tapDepth = entry.depth;
            if (!std::isfinite(tapDepth) || !(tapDepth > 0.0)) {
                return PlaneCat::TapBadDepth;
            }
            double predictedDepth = 0.0;
            if (!planePredictedDepthProbe(camera, static_cast<double>(tx),
                                          static_cast<double>(ty), p0, p1, p2,
                                          predictedDepth)) {
                return PlaneCat::Uncertain;
            }
            if (tapDepth < predictedDepth - kPlaneTolRel * predictedDepth) {
                return PlaneCat::PlaneNear;
            }
            if (tapDepth > predictedDepth + kPlaneTolRel * predictedDepth) {
                return PlaneCat::PlaneFar;
            }
        }
    }
    return PlaneCat::Accept;
}

bool samplePlaneProbe(const LinearImage& image, double u, double v,
                      const SweepPixel* depthMap, const Camera& camera, const Vec3& p0,
                      const Vec3& p1, const Vec3& p2, Vec3& colour, PlaneCat* catOut)
{
    const PlaneCat cat = planeCategory(image, u, v, depthMap, camera, p0, p1, p2);
    if (catOut != nullptr) *catOut = cat;
    if (cat == PlaneCat::Accept) {
        return sampleCatmullRomProbe(image, u, v, colour, nullptr);
    }
    if (cat == PlaneCat::PlaneInput && (image.width == 0 || image.height == 0 ||
                                        !std::isfinite(u) || !std::isfinite(v))) {
        return false;
    }
    return sampleLevelBilinear(image, u, v, colour);
}

// W82 connectivity guard (probe replication of the generated overlay's
// buildConnectivityAdjacency + sampleConnectivityGuardedCatmullRom; validated
// against the actual connectivity bake by the replication checks). The walk
// graph is built from the ACTUAL mesh triangles: an undirected vertex-pair
// edge is a step only when exactly two triangles share it (manifold), both
// are non-degenerate (sin >= 1e-3), and their geometric unit normals satisfy
// dot >= cos(40 deg). Boundary/non-manifold/folded edges are absent by
// construction. A tap links when its production raster winner triangle ID
// (recorded beside depth by the additive raster overlay) reaches the current
// baked sourceTriangle within kConnMaxHops steps. Fixed constants identical
// to the overlay (tools/w82_gen_overlay.py).
constexpr std::uint32_t kConnMaxHops = 6;
constexpr double kConnMinSinTriangle = 1e-3;
constexpr double kConnMinNormalDot = 0.7660444431189780364; // cos(40 degrees)

struct ConnAdjacency {
    std::vector<std::uint32_t> offsets;
    std::vector<std::uint32_t> neighbours;
    std::vector<std::uint8_t> usable;
    // Diagnostics (probe side only; do not affect the walk).
    std::size_t edgeGroups = 0;
    std::size_t manifoldSmoothEdges = 0;
    std::size_t manifoldFoldedEdges = 0;
    std::size_t boundaryEdges = 0;
    std::size_t nonmanifoldEdges = 0;
    double minManifoldNormalDot = 1.0; // smallest dot over usable manifold pairs
};

ConnAdjacency buildConnectivityAdjacency(const Mesh& mesh)
{
    ConnAdjacency adjacency;
    const std::size_t triCount = mesh.triangles.size();
    adjacency.offsets.assign(triCount + 1, 0);
    adjacency.usable.assign(triCount, 0);
    std::vector<Vec3> unitNormals(triCount);
    for (std::size_t t = 0; t < triCount; ++t) {
        const auto& tri = mesh.triangles[t];
        if (tri[0] >= mesh.vertices.size() || tri[1] >= mesh.vertices.size() ||
            tri[2] >= mesh.vertices.size()) {
            continue;
        }
        const Vec3 edge1 = mesh.vertices[tri[1]].position - mesh.vertices[tri[0]].position;
        const Vec3 edge2 = mesh.vertices[tri[2]].position - mesh.vertices[tri[0]].position;
        const Vec3 planeNormal = arcmesh::cross(edge1, edge2);
        const double edgeLengths = arcmesh::norm(edge1) * arcmesh::norm(edge2);
        const double normalLength = arcmesh::norm(planeNormal);
        if (!(edgeLengths > 0.0) || !(normalLength > 0.0) || !std::isfinite(normalLength) ||
            normalLength / edgeLengths < kConnMinSinTriangle) {
            continue;
        }
        adjacency.usable[t] = 1;
        unitNormals[t] = planeNormal / normalLength;
    }
    struct EdgeEntry {
        std::uint32_t lo = 0;
        std::uint32_t hi = 0;
        std::uint32_t tri = 0;
    };
    std::vector<EdgeEntry> edges;
    edges.reserve(triCount * 3);
    for (std::size_t t = 0; t < triCount; ++t) {
        const auto& tri = mesh.triangles[t];
        if (tri[0] >= mesh.vertices.size() || tri[1] >= mesh.vertices.size() ||
            tri[2] >= mesh.vertices.size()) {
            continue;
        }
        for (std::size_t corner = 0; corner < 3; ++corner) {
            const std::uint32_t a = tri[corner];
            const std::uint32_t b = tri[(corner + 1) % 3];
            if (a == b) continue;
            edges.push_back({std::min(a, b), std::max(a, b), static_cast<std::uint32_t>(t)});
        }
    }
    std::sort(edges.begin(), edges.end(), [](const EdgeEntry& lhs, const EdgeEntry& rhs) {
        if (lhs.lo != rhs.lo) return lhs.lo < rhs.lo;
        if (lhs.hi != rhs.hi) return lhs.hi < rhs.hi;
        return lhs.tri < rhs.tri;
    });
    std::vector<std::pair<std::uint32_t, std::uint32_t>> directed;
    for (std::size_t begin = 0; begin < edges.size();) {
        std::size_t end = begin + 1;
        while (end < edges.size() && edges[end].lo == edges[begin].lo &&
               edges[end].hi == edges[begin].hi) {
            ++end;
        }
        ++adjacency.edgeGroups;
        if (end - begin == 1) {
            ++adjacency.boundaryEdges;
        } else if (end - begin == 2) {
            const std::uint32_t i = edges[begin].tri;
            const std::uint32_t j = edges[begin + 1].tri;
            bool smooth = false;
            if (i != j && adjacency.usable[i] != 0 && adjacency.usable[j] != 0) {
                const double d = arcmesh::dot(unitNormals[i], unitNormals[j]);
                adjacency.minManifoldNormalDot = std::min(adjacency.minManifoldNormalDot, d);
                if (d >= kConnMinNormalDot) {
                    smooth = true;
                    ++adjacency.manifoldSmoothEdges;
                    directed.push_back({i, j});
                    directed.push_back({j, i});
                }
            }
            if (!smooth) ++adjacency.manifoldFoldedEdges;
        } else {
            ++adjacency.nonmanifoldEdges;
        }
        begin = end;
    }
    for (const auto& step : directed) {
        ++adjacency.offsets[step.first + 1];
    }
    for (std::size_t t = 0; t < triCount; ++t) {
        adjacency.offsets[t + 1] += adjacency.offsets[t];
    }
    adjacency.neighbours.assign(directed.size(), 0);
    std::vector<std::uint32_t> cursor(adjacency.offsets.begin(), adjacency.offsets.end() - 1);
    for (const auto& step : directed) {
        adjacency.neighbours[cursor[step.first]++] = step.second;
    }
    return adjacency;
}

bool connLocallyLinked(const ConnAdjacency& adjacency, std::uint32_t anchor,
                       std::uint32_t winner)
{
    if (anchor >= adjacency.usable.size() || winner >= adjacency.usable.size() ||
        adjacency.usable[anchor] == 0 || adjacency.usable[winner] == 0) {
        return false;
    }
    if (anchor == winner) return true;
    constexpr std::size_t kBuffer = 1024;
    std::uint32_t queue[kBuffer];
    std::uint32_t dist[kBuffer];
    std::size_t head = 0;
    std::size_t tail = 0;
    queue[tail] = anchor;
    dist[tail] = 0;
    ++tail;
    const auto seenBefore = [&](std::uint32_t value, std::size_t count) {
        for (std::size_t i = 0; i < count; ++i) {
            if (queue[i] == value) return true;
        }
        return false;
    };
    while (head < tail) {
        const std::uint32_t node = queue[head];
        const std::uint32_t nodeDist = dist[head];
        ++head;
        if (nodeDist >= kConnMaxHops) continue;
        for (std::uint32_t slot = adjacency.offsets[node]; slot < adjacency.offsets[node + 1];
             ++slot) {
            const std::uint32_t next = adjacency.neighbours[slot];
            if (next == winner) return true;
            if (seenBefore(next, tail)) continue;
            if (tail >= kBuffer) return false;
            queue[tail] = next;
            dist[tail] = nodeDist + 1;
            ++tail;
        }
    }
    return false;
}

// Probe-only capped distance (W83 diagnostics): identical walk rule to
// connLocallyLinked, returning the hop distance when within the cap and
// -1 otherwise (> cap hops or unreachable within the cap ball).
int connDistanceCapped(const ConnAdjacency& adjacency, std::uint32_t anchor,
                       std::uint32_t winner, std::uint32_t cap)
{
    if (anchor >= adjacency.usable.size() || winner >= adjacency.usable.size() ||
        adjacency.usable[anchor] == 0 || adjacency.usable[winner] == 0) {
        return -1;
    }
    if (anchor == winner) return 0;
    constexpr std::size_t kBuffer = 1024;
    std::uint32_t queue[kBuffer];
    std::uint32_t dist[kBuffer];
    std::size_t head = 0, tail = 0;
    queue[tail] = anchor;
    dist[tail] = 0;
    ++tail;
    const auto seenBefore = [&](std::uint32_t value, std::size_t count) {
        for (std::size_t i = 0; i < count; ++i) {
            if (queue[i] == value) return true;
        }
        return false;
    };
    while (head < tail) {
        const std::uint32_t node = queue[head];
        const std::uint32_t nodeDist = dist[head];
        ++head;
        if (nodeDist >= cap) continue;
        for (std::uint32_t slot = adjacency.offsets[node];
             slot < adjacency.offsets[node + 1]; ++slot) {
            const std::uint32_t next = adjacency.neighbours[slot];
            if (next == winner) return static_cast<int>(nodeDist + 1);
            if (seenBefore(next, tail)) continue;
            if (tail >= kBuffer) return -1;
            queue[tail] = next;
            dist[tail] = nodeDist + 1;
            ++tail;
        }
    }
    return -1;
}

// Probe-only bounded shortest path (W83 diagnostics): fills `path` with
// triangle ids anchor..winner when linked within cap hops.
bool connShortestPath(const ConnAdjacency& adjacency, std::uint32_t anchor,
                      std::uint32_t winner, std::uint32_t cap,
                      std::vector<std::uint32_t>& path)
{
    path.clear();
    if (anchor >= adjacency.usable.size() || winner >= adjacency.usable.size() ||
        adjacency.usable[anchor] == 0 || adjacency.usable[winner] == 0) {
        return false;
    }
    if (anchor == winner) {
        path.push_back(anchor);
        return true;
    }
    constexpr std::size_t kBuffer = 1024;
    std::uint32_t queue[kBuffer];
    std::uint32_t dist[kBuffer];
    std::int32_t parent[kBuffer];
    std::size_t head = 0, tail = 0;
    queue[tail] = anchor;
    dist[tail] = 0;
    parent[tail] = -1;
    ++tail;
    const auto seenBefore = [&](std::uint32_t value, std::size_t count) {
        for (std::size_t i = 0; i < count; ++i) {
            if (queue[i] == value) return true;
        }
        return false;
    };
    while (head < tail) {
        const std::uint32_t node = queue[head];
        const std::uint32_t nodeDist = dist[head];
        const std::size_t nodeSlot = head;
        ++head;
        if (nodeDist >= cap) continue;
        for (std::uint32_t slot = adjacency.offsets[node];
             slot < adjacency.offsets[node + 1]; ++slot) {
            const std::uint32_t next = adjacency.neighbours[slot];
            if (seenBefore(next, tail)) continue;
            if (tail >= kBuffer) return false;
            queue[tail] = next;
            dist[tail] = nodeDist + 1;
            parent[tail] = static_cast<std::int32_t>(nodeSlot);
            const std::size_t mySlot = tail;
            ++tail;
            if (next == winner) {
                std::vector<std::uint32_t> rev;
                for (std::int32_t s = static_cast<std::int32_t>(mySlot); s >= 0;
                     s = parent[s]) {
                    rev.push_back(queue[static_cast<std::size_t>(s)]);
                }
                path.assign(rev.rbegin(), rev.rend());
                return true;
            }
        }
    }
    return false;
}

// Probe-only unbounded smooth-walk distances (control fabrication/diagnostics;
// the guard itself uses the bounded walk above).
std::vector<std::int32_t> connSmoothDistances(const ConnAdjacency& adjacency,
                                              std::uint32_t anchor)
{
    std::vector<std::int32_t> dist(adjacency.usable.size(), -1);
    if (anchor >= dist.size()) return dist;
    std::vector<std::uint32_t> queue{anchor};
    dist[anchor] = 0;
    for (std::size_t head = 0; head < queue.size(); ++head) {
        const std::uint32_t node = queue[head];
        for (std::uint32_t slot = adjacency.offsets[node]; slot < adjacency.offsets[node + 1];
             ++slot) {
            const std::uint32_t next = adjacency.neighbours[slot];
            if (dist[next] < 0) {
                dist[next] = dist[node] + 1;
                queue.push_back(next);
            }
        }
    }
    return dist;
}

enum class ConnCat : std::uint8_t {
    NotL0 = 0,
    Accept = 1,
    Border = 2,
    NoDepth = 3,
    TapInvalid = 4,
    TapBadDepth = 5,
    TapInvalidId = 6,
    Disconnected = 7,
    ConnInput = 8,
};

struct ConnStats {
    std::size_t l0 = 0;
    std::size_t accepted = 0;
    std::size_t border = 0;
    std::size_t noDepth = 0;
    std::size_t tapInvalid = 0;
    std::size_t tapBadDepth = 0;
    std::size_t tapInvalidId = 0;
    std::size_t disconnected = 0;
    std::size_t connInput = 0;
    double fallbackDiffVsBilMax = 0.0;
    double acceptedDiffVsCrMax = 0.0;
    std::size_t missingIdChecked = 0;
    double missingIdMaxDiff = 0.0;
    CrStats acceptedCrStats;
};

struct CompConnStats {
    std::size_t l0 = 0;
    std::size_t accepted = 0;
    std::size_t border = 0;
    std::size_t noDepth = 0;
    std::size_t tapInvalid = 0;
    std::size_t tapBadDepth = 0;
    std::size_t tapInvalidId = 0;
    std::size_t disconnected = 0;
    std::size_t connInput = 0;
    std::size_t acceptedClean = 0;
    std::size_t acceptedCrossComp = 0;
    std::size_t acceptedCrossBg = 0;
    std::size_t acceptedCrossAny = 0;
    std::size_t foreignTaps = 0;
    std::size_t overshootOutside01 = 0;
    double maxOutside01 = 0.0;
    double maxNeighOvershoot = 0.0;
    // W83 diagnostics: accepted-candidate max tap hop distance histogram
    // (index = distance 0..6), first-failing-tap count for disconnected
    // candidates, and shortest-path-leaves-footprint counts (control
    // components only; centroid outside the 4x4 pixel-square footprint).
    std::array<std::size_t, 7> acceptedMaxDistHist{};
    std::size_t disconnectedFirstFail = 0;
    std::size_t acceptedPathLeaves = 0;
    double acceptedPathLeavesMaxOutsidePx = 0.0;
};

ConnCat connCategory(const LinearImage& image, double u, double v,
                     const SweepPixel* depthMap, const std::uint32_t* idMap,
                     std::uint32_t camW, std::uint32_t camH, std::uint32_t anchor,
                     const ConnAdjacency& adjacency)
{
    constexpr double kEps = 1e-4;
    if (image.width == 0 || image.height == 0 || !std::isfinite(u) || !std::isfinite(v)) {
        return ConnCat::ConnInput;
    }
    const double maxX = static_cast<double>(image.width) - 1.0;
    const double maxY = static_cast<double>(image.height) - 1.0;
    if (u < -kEps || v < -kEps || u > maxX + kEps || v > maxY + kEps) {
        return ConnCat::ConnInput;
    }
    u = std::clamp(u, 0.0, maxX);
    v = std::clamp(v, 0.0, maxY);
    const auto x0 = static_cast<std::int64_t>(std::floor(u));
    const auto y0 = static_cast<std::int64_t>(std::floor(v));
    if (x0 < 1 || y0 < 1 || x0 + 2 > static_cast<std::int64_t>(image.width) - 1 ||
        y0 + 2 > static_cast<std::int64_t>(image.height) - 1) {
        return ConnCat::Border;
    }
    if (depthMap == nullptr || idMap == nullptr) {
        return ConnCat::NoDepth;
    }
    if (camW != image.width || camH != image.height) {
        return ConnCat::ConnInput;
    }
    if (anchor >= adjacency.usable.size() || adjacency.usable[anchor] == 0) {
        return ConnCat::ConnInput;
    }
    for (std::int64_t ty = y0 - 1; ty <= y0 + 2; ++ty) {
        for (std::int64_t tx = x0 - 1; tx <= x0 + 2; ++tx) {
            const std::size_t tapIndex =
                static_cast<std::size_t>(ty) * camW + static_cast<std::size_t>(tx);
            const SweepPixel& entry = depthMap[tapIndex];
            if (!entry.valid) {
                return ConnCat::TapInvalid;
            }
            const double tapDepth = entry.depth;
            if (!std::isfinite(tapDepth) || !(tapDepth > 0.0)) {
                return ConnCat::TapBadDepth;
            }
            const std::uint32_t winner = idMap[tapIndex];
            if (winner == std::numeric_limits<std::uint32_t>::max() ||
                winner >= adjacency.usable.size() || adjacency.usable[winner] == 0) {
                return ConnCat::TapInvalidId;
            }
            if (!connLocallyLinked(adjacency, anchor, winner)) {
                return ConnCat::Disconnected;
            }
        }
    }
    return ConnCat::Accept;
}

bool sampleConnProbe(const LinearImage& image, double u, double v,
                     const SweepPixel* depthMap, const std::uint32_t* idMap,
                     std::uint32_t camW, std::uint32_t camH, std::uint32_t anchor,
                     const ConnAdjacency& adjacency, Vec3& colour, ConnCat* catOut)
{
    const ConnCat cat =
        connCategory(image, u, v, depthMap, idMap, camW, camH, anchor, adjacency);
    if (catOut != nullptr) *catOut = cat;
    if (cat == ConnCat::Accept) {
        return sampleCatmullRomProbe(image, u, v, colour, nullptr);
    }
    if (cat == ConnCat::ConnInput && (image.width == 0 || image.height == 0 ||
                                      !std::isfinite(u) || !std::isfinite(v))) {
        return false;
    }
    return sampleLevelBilinear(image, u, v, colour);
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
    std::vector<float> viewSamplesL0Guard; // views * count * 3, level-0 guarded CR
    std::vector<float> viewSamplesL0Plane; // views * count * 3, level-0 plane-guarded CR
    std::vector<float> viewSamplesL0Conn; // views * count * 3, level-0 connectivity-guarded CR
    std::vector<std::uint8_t> viewGuardCat; // views * count, GuardCat at level 0
    std::vector<std::uint8_t> viewPlaneCat; // views * count, PlaneCat at level 0
    std::vector<std::uint8_t> viewConnCat; // views * count, ConnCat at level 0
    std::vector<std::uint8_t> viewCross; // views * count, W79-guard accepted-tap bits: 1 accepted, +2 foreign component tap, +4 background tap
    std::vector<std::uint8_t> viewCrossPlane; // views * count, W81-plane accepted-tap bits (same encoding)
    std::vector<std::uint8_t> viewCrossConn; // views * count, W82-connectivity accepted-tap bits (same encoding)
    std::vector<std::uint8_t> viewLevel; // views * count, chosen pyramid level
    std::vector<std::uint8_t> viewValid; // chosen-level sample valid
    // W83 oracle records (covered texels only, in increasing texel index):
    // per (view, covered-texel) screen projection, conn category and the
    // sixteen 4x4 tap winner ids (UINT32_MAX where no in-bounds tap).
    std::size_t coveredCount = 0;
    std::vector<float> diagUV; // views * covered * 2
    std::vector<std::uint32_t> diagWinners; // views * covered * 16
    std::vector<std::uint8_t> diagCat; // views * covered
    std::vector<std::uint8_t> diagValid; // views * covered
    CrStats crStats; // overshoot of raw level-0 CR samples (pre-exposure)
    GuardStats guardStats; // W79/W80 guard categories + exactness aggregates
    PlaneStats planeStats; // W81 plane categories + exactness aggregates
    ConnStats connStats; // W82 connectivity categories + exactness aggregates
    std::array<CompGuardStats, 21> compGuard{}; // per-component guard exercise (W80)
    std::array<CompPlaneStats, 21> compPlane{}; // per-component plane exercise (W81)
    std::array<CompConnStats, 21> compConn{}; // per-component connectivity exercise (W82)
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
                          const BakeOptions& options,
                          const std::vector<AnalyticFrame>* sourceFrames)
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
    rep.viewSamplesL0Guard.assign(views.size() * count * 3, 0.0f);
    rep.viewSamplesL0Plane.assign(views.size() * count * 3, 0.0f);
    rep.viewSamplesL0Conn.assign(views.size() * count * 3, 0.0f);
    rep.viewGuardCat.assign(views.size() * count, 0);
    rep.viewPlaneCat.assign(views.size() * count, 0);
    rep.viewConnCat.assign(views.size() * count, 0);
    rep.viewCross.assign(views.size() * count, 0);
    rep.viewCrossPlane.assign(views.size() * count, 0);
    rep.viewCrossConn.assign(views.size() * count, 0);
    // W82 connectivity replay: same one-build-per-bake adjacency the overlay
    // builds inside bakeTexture (mesh only; no labels/truth enter).
    const ConnAdjacency connAdjacency = buildConnectivityAdjacency(mesh);
    // W83 diagnostics use this adjacency only; no decision reads it twice.
    rep.viewLevel.assign(views.size() * count, 0);
    rep.viewValid.assign(views.size() * count, 0);
    std::vector<std::int32_t> coveredOrdinal(count, -1);
    {
        std::size_t ord = 0;
        for (std::size_t t = 0; t < count; ++t) {
            if (!map.covered[t]) continue;
            coveredOrdinal[t] = static_cast<std::int32_t>(ord);
            ++ord;
        }
        rep.coveredCount = ord;
        rep.diagUV.assign(views.size() * ord * 2, 0.0f);
        rep.diagWinners.assign(views.size() * ord * 16,
                                std::numeric_limits<std::uint32_t>::max());
        rep.diagCat.assign(views.size() * ord, 0);
        rep.diagValid.assign(views.size() * ord, 0);
    }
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
            bool chosenOk = false;
            // Current geometric triangle corners in bakeTexture's order
            // (stored per texel by buildTexelMap), so replication arithmetic
            // matches the overlay exactly.
            const Vec3& triP0 = map.triP0[t];
            const Vec3& triP1 = map.triP1[t];
            const Vec3& triP2 = map.triP2[t];
            const bool triOk = arcmesh::norm(triP1 - triP0) > 0.0 &&
                               arcmesh::norm(triP2 - triP0) > 0.0;
            if (level == 0 && kConnKernel) {
                ConnCat ccat = ConnCat::NotL0;
                chosenOk = sampleConnProbe(lvl.image, levelU, levelV, view.depthMap,
                                           view.triangleIdMap, view.camera.width,
                                           view.camera.height, map.sourceTriangle[t],
                                           connAdjacency, colour, &ccat);
            } else if (level == 0 && kPlaneKernel && triOk) {
                PlaneCat pcat = PlaneCat::NotL0;
                chosenOk = samplePlaneProbe(lvl.image, levelU, levelV, view.depthMap,
                                            view.camera, triP0, triP1, triP2, colour, &pcat);
            } else if (level == 0 && kGuardKernel) {
                GuardCat gcat = GuardCat::NotL0;
                chosenOk = sampleGuardedProbe(lvl.image, levelU, levelV, view.depthMap,
                                              view.camera.width, view.camera.height,
                                              projected.depth,
                                              options.occlusionMarginRelative, colour, &gcat);
            } else {
                chosenOk = sampleLevelBilinear(lvl.image, levelU, levelV, colour);
            }
            if (!chosenOk) continue;
            colour = colour * view.exposureScale;
            // Paired level-0 samples under ALL THREE kernels, recorded
            // regardless of this binary's kernel (overshoot stats are on the
            // raw samples; exposureScale is 1 for every view in this probe).
            const auto& base = view.pyramid->levels.front();
            Vec3 colourL0Bil;
            Vec3 colourL0Cr;
            Vec3 colourL0Guard;
            const bool l0BilOk = sampleLevelBilinear(base.image, projected.u, projected.v,
                                                     colourL0Bil);
            const bool l0CrOk = sampleCatmullRomProbe(base.image, projected.u, projected.v,
                                                      colourL0Cr, &rep.crStats);
            const GuardCat guardCat = guardCategory(
                base.image, projected.u, projected.v, view.depthMap, view.camera.width,
                view.camera.height, projected.depth, options.occlusionMarginRelative);
            bool l0GuardOk = false;
            CrStats accStats;
            if (guardCat == GuardCat::Accept) {
                l0GuardOk = sampleCatmullRomProbe(base.image, projected.u, projected.v,
                                                  colourL0Guard, &accStats);
                rep.guardStats.acceptedCrStats.samples += accStats.samples;
                rep.guardStats.acceptedCrStats.fallbacks += accStats.fallbacks;
                rep.guardStats.acceptedCrStats.outside01 += accStats.outside01;
                rep.guardStats.acceptedCrStats.belowNeigh += accStats.belowNeigh;
                rep.guardStats.acceptedCrStats.aboveNeigh += accStats.aboveNeigh;
                rep.guardStats.acceptedCrStats.maxBelowNeigh =
                    std::max(rep.guardStats.acceptedCrStats.maxBelowNeigh, accStats.maxBelowNeigh);
                rep.guardStats.acceptedCrStats.maxAboveNeigh =
                    std::max(rep.guardStats.acceptedCrStats.maxAboveNeigh, accStats.maxAboveNeigh);
                rep.guardStats.acceptedCrStats.maxOutside01 =
                    std::max(rep.guardStats.acceptedCrStats.maxOutside01, accStats.maxOutside01);
            } else {
                l0GuardOk = sampleLevelBilinear(base.image, projected.u, projected.v,
                                                colourL0Guard);
            }
            ++rep.guardStats.l0;
            switch (guardCat) {
            case GuardCat::Accept: ++rep.guardStats.accepted; break;
            case GuardCat::Border: ++rep.guardStats.border; break;
            case GuardCat::NoDepth: ++rep.guardStats.noDepth; break;
            case GuardCat::TapInvalid: ++rep.guardStats.tapInvalid; break;
            case GuardCat::TapBadDepth: ++rep.guardStats.tapBadDepth; break;
            case GuardCat::TapNear: ++rep.guardStats.tapNear; break;
            case GuardCat::TapFar: ++rep.guardStats.tapFar; break;
            case GuardCat::GuardInput: ++rep.guardStats.guardInput; break;
            case GuardCat::NotL0: break;
            }
            {
                const int texelComp = map.component[t];
                if (texelComp >= 0 && texelComp < 21) {
                    CompGuardStats& cg = rep.compGuard[texelComp];
                    ++cg.l0;
                    switch (guardCat) {
                    case GuardCat::Accept: ++cg.accepted; break;
                    case GuardCat::Border: ++cg.border; break;
                    case GuardCat::NoDepth: ++cg.noDepth; break;
                    case GuardCat::TapInvalid: ++cg.tapInvalid; break;
                    case GuardCat::TapBadDepth: ++cg.tapBadDepth; break;
                    case GuardCat::TapNear: ++cg.tapNear; break;
                    case GuardCat::TapFar: ++cg.tapFar; break;
                    case GuardCat::GuardInput: ++cg.guardInput; break;
                    case GuardCat::NotL0: break;
                    }
                    if (guardCat == GuardCat::Accept) {
                        cg.overshootOutside01 += accStats.outside01;
                        cg.maxOutside01 = std::max(cg.maxOutside01, accStats.maxOutside01);
                        cg.maxNeighOvershoot = std::max(
                            cg.maxNeighOvershoot,
                            std::max(accStats.maxBelowNeigh, accStats.maxAboveNeigh));
                        std::uint8_t crossBits = 1;
                        bool anyComp = false;
                        bool anyBg = false;
                        if (sourceFrames != nullptr && vi < sourceFrames->size()) {
                            const AnalyticFrame& sf = (*sourceFrames)[vi];
                            const double cu = std::clamp(projected.u, 0.0,
                                                         static_cast<double>(base.image.width) - 1.0);
                            const double cv = std::clamp(projected.v, 0.0,
                                                         static_cast<double>(base.image.height) - 1.0);
                            const auto cx0 = static_cast<std::int64_t>(std::floor(cu));
                            const auto cy0 = static_cast<std::int64_t>(std::floor(cv));
                            for (std::int64_t ty = cy0 - 1; ty <= cy0 + 2; ++ty) {
                                for (std::int64_t tx = cx0 - 1; tx <= cx0 + 2; ++tx) {
                                    const std::size_t sidx =
                                        static_cast<std::size_t>(ty) * sf.camera.width +
                                        static_cast<std::size_t>(tx);
                                    if (!sf.covered[sidx]) {
                                        anyBg = true;
                                        ++cg.foreignTaps;
                                    } else if (partOfComponent(sf.component[sidx]) !=
                                               partOfComponent(texelComp)) {
                                        anyComp = true;
                                        ++cg.foreignTaps;
                                    }
                                }
                            }
                        }
                        if (anyComp) crossBits = static_cast<std::uint8_t>(crossBits | 2);
                        if (anyBg) crossBits = static_cast<std::uint8_t>(crossBits | 4);
                        rep.viewCross[vi * count + t] = crossBits;
                        if (anyComp) ++cg.acceptedCrossComp;
                        if (anyBg) ++cg.acceptedCrossBg;
                        if (anyComp || anyBg) ++cg.acceptedCrossAny;
                        else ++cg.acceptedClean;
                    }
                }
            }
            // W81 plane-guarded level-0 sample (recorded in every binary).
            const PlaneCat planeCat =
                triOk ? planeCategory(base.image, projected.u, projected.v, view.depthMap,
                                      view.camera, triP0, triP1, triP2)
                      : PlaneCat::PlaneInput;
            Vec3 colourL0Plane;
            bool l0PlaneOk = false;
            CrStats accPlaneStats;
            if (planeCat == PlaneCat::Accept) {
                l0PlaneOk = sampleCatmullRomProbe(base.image, projected.u, projected.v,
                                                  colourL0Plane, &accPlaneStats);
                rep.planeStats.acceptedCrStats.samples += accPlaneStats.samples;
                rep.planeStats.acceptedCrStats.fallbacks += accPlaneStats.fallbacks;
                rep.planeStats.acceptedCrStats.outside01 += accPlaneStats.outside01;
                rep.planeStats.acceptedCrStats.belowNeigh += accPlaneStats.belowNeigh;
                rep.planeStats.acceptedCrStats.aboveNeigh += accPlaneStats.aboveNeigh;
                rep.planeStats.acceptedCrStats.maxBelowNeigh =
                    std::max(rep.planeStats.acceptedCrStats.maxBelowNeigh,
                             accPlaneStats.maxBelowNeigh);
                rep.planeStats.acceptedCrStats.maxAboveNeigh =
                    std::max(rep.planeStats.acceptedCrStats.maxAboveNeigh,
                             accPlaneStats.maxAboveNeigh);
                rep.planeStats.acceptedCrStats.maxOutside01 =
                    std::max(rep.planeStats.acceptedCrStats.maxOutside01,
                             accPlaneStats.maxOutside01);
            } else {
                l0PlaneOk = sampleLevelBilinear(base.image, projected.u, projected.v,
                                                colourL0Plane);
            }
            ++rep.planeStats.l0;
            switch (planeCat) {
            case PlaneCat::Accept: ++rep.planeStats.accepted; break;
            case PlaneCat::Border: ++rep.planeStats.border; break;
            case PlaneCat::NoDepth: ++rep.planeStats.noDepth; break;
            case PlaneCat::TapInvalid: ++rep.planeStats.tapInvalid; break;
            case PlaneCat::TapBadDepth: ++rep.planeStats.tapBadDepth; break;
            case PlaneCat::PlaneNear: ++rep.planeStats.planeNear; break;
            case PlaneCat::PlaneFar: ++rep.planeStats.planeFar; break;
            case PlaneCat::PlaneInput: ++rep.planeStats.planeInput; break;
            case PlaneCat::Uncertain: ++rep.planeStats.uncertain; break;
            case PlaneCat::NotL0: break;
            }
            {
                const int texelComp = map.component[t];
                if (texelComp >= 0 && texelComp < 21) {
                    CompPlaneStats& cg = rep.compPlane[texelComp];
                    ++cg.l0;
                    switch (planeCat) {
                    case PlaneCat::Accept: ++cg.accepted; break;
                    case PlaneCat::Border: ++cg.border; break;
                    case PlaneCat::NoDepth: ++cg.noDepth; break;
                    case PlaneCat::TapInvalid: ++cg.tapInvalid; break;
                    case PlaneCat::TapBadDepth: ++cg.tapBadDepth; break;
                    case PlaneCat::PlaneNear: ++cg.planeNear; break;
                    case PlaneCat::PlaneFar: ++cg.planeFar; break;
                    case PlaneCat::PlaneInput: ++cg.planeInput; break;
                    case PlaneCat::Uncertain: ++cg.uncertain; break;
                    case PlaneCat::NotL0: break;
                    }
                    if (planeCat == PlaneCat::Accept) {
                        cg.overshootOutside01 += accPlaneStats.outside01;
                        cg.maxOutside01 = std::max(cg.maxOutside01, accPlaneStats.maxOutside01);
                        cg.maxNeighOvershoot = std::max(
                            cg.maxNeighOvershoot,
                            std::max(accPlaneStats.maxBelowNeigh, accPlaneStats.maxAboveNeigh));
                        std::uint8_t crossBits = 1;
                        bool anyComp = false;
                        bool anyBg = false;
                        if (sourceFrames != nullptr && vi < sourceFrames->size()) {
                            const AnalyticFrame& sf = (*sourceFrames)[vi];
                            const double cu = std::clamp(projected.u, 0.0,
                                                         static_cast<double>(base.image.width) - 1.0);
                            const double cv = std::clamp(projected.v, 0.0,
                                                         static_cast<double>(base.image.height) - 1.0);
                            const auto cx0 = static_cast<std::int64_t>(std::floor(cu));
                            const auto cy0 = static_cast<std::int64_t>(std::floor(cv));
                            for (std::int64_t ty = cy0 - 1; ty <= cy0 + 2; ++ty) {
                                for (std::int64_t tx = cx0 - 1; tx <= cx0 + 2; ++tx) {
                                    const std::size_t sidx =
                                        static_cast<std::size_t>(ty) * sf.camera.width +
                                        static_cast<std::size_t>(tx);
                                    if (!sf.covered[sidx]) {
                                        anyBg = true;
                                        ++cg.foreignTaps;
                                    } else if (partOfComponent(sf.component[sidx]) !=
                                               partOfComponent(texelComp)) {
                                        anyComp = true;
                                        ++cg.foreignTaps;
                                    }
                                }
                            }
                        }
                        if (anyComp) crossBits = static_cast<std::uint8_t>(crossBits | 2);
                        if (anyBg) crossBits = static_cast<std::uint8_t>(crossBits | 4);
                        rep.viewCrossPlane[vi * count + t] = crossBits;
                        if (anyComp) ++cg.acceptedCrossComp;
                        if (anyBg) ++cg.acceptedCrossBg;
                        if (anyComp || anyBg) ++cg.acceptedCrossAny;
                        else ++cg.acceptedClean;
                    }
                }
            }
            // W82 connectivity-guarded level-0 sample (recorded in every binary).
            const ConnCat connCat = connCategory(
                base.image, projected.u, projected.v, view.depthMap, view.triangleIdMap,
                view.camera.width, view.camera.height, map.sourceTriangle[t], connAdjacency);
            Vec3 colourL0Conn;
            bool l0ConnOk = false;
            CrStats accConnStats;
            if (connCat == ConnCat::Accept) {
                l0ConnOk = sampleCatmullRomProbe(base.image, projected.u, projected.v,
                                                 colourL0Conn, &accConnStats);
                rep.connStats.acceptedCrStats.samples += accConnStats.samples;
                rep.connStats.acceptedCrStats.fallbacks += accConnStats.fallbacks;
                rep.connStats.acceptedCrStats.outside01 += accConnStats.outside01;
                rep.connStats.acceptedCrStats.belowNeigh += accConnStats.belowNeigh;
                rep.connStats.acceptedCrStats.aboveNeigh += accConnStats.aboveNeigh;
                rep.connStats.acceptedCrStats.maxBelowNeigh =
                    std::max(rep.connStats.acceptedCrStats.maxBelowNeigh, accConnStats.maxBelowNeigh);
                rep.connStats.acceptedCrStats.maxAboveNeigh =
                    std::max(rep.connStats.acceptedCrStats.maxAboveNeigh, accConnStats.maxAboveNeigh);
                rep.connStats.acceptedCrStats.maxOutside01 =
                    std::max(rep.connStats.acceptedCrStats.maxOutside01, accConnStats.maxOutside01);
            } else {
                l0ConnOk = sampleLevelBilinear(base.image, projected.u, projected.v, colourL0Conn);
            }
            ++rep.connStats.l0;
            switch (connCat) {
            case ConnCat::Accept: ++rep.connStats.accepted; break;
            case ConnCat::Border: ++rep.connStats.border; break;
            case ConnCat::NoDepth: ++rep.connStats.noDepth; break;
            case ConnCat::TapInvalid: ++rep.connStats.tapInvalid; break;
            case ConnCat::TapBadDepth: ++rep.connStats.tapBadDepth; break;
            case ConnCat::TapInvalidId: ++rep.connStats.tapInvalidId; break;
            case ConnCat::Disconnected: ++rep.connStats.disconnected; break;
            case ConnCat::ConnInput: ++rep.connStats.connInput; break;
            case ConnCat::NotL0: break;
            }
            {
                const int texelComp = map.component[t];
                if (texelComp >= 0 && texelComp < 21) {
                    CompConnStats& cg = rep.compConn[texelComp];
                    ++cg.l0;
                    switch (connCat) {
                    case ConnCat::Accept: ++cg.accepted; break;
                    case ConnCat::Border: ++cg.border; break;
                    case ConnCat::NoDepth: ++cg.noDepth; break;
                    case ConnCat::TapInvalid: ++cg.tapInvalid; break;
                    case ConnCat::TapBadDepth: ++cg.tapBadDepth; break;
                    case ConnCat::TapInvalidId: ++cg.tapInvalidId; break;
                    case ConnCat::Disconnected: ++cg.disconnected; break;
                    case ConnCat::ConnInput: ++cg.connInput; break;
                    case ConnCat::NotL0: break;
                    }
                    // W83 hop/path diagnostics (evaluation only; the
                    // category above already decided accept/fallback).
                    if ((connCat == ConnCat::Accept ||
                         connCat == ConnCat::Disconnected) &&
                        view.triangleIdMap != nullptr) {
                        const double du = std::clamp(
                            projected.u, 0.0,
                            static_cast<double>(base.image.width) - 1.0);
                        const double dv = std::clamp(
                            projected.v, 0.0,
                            static_cast<double>(base.image.height) - 1.0);
                        const auto dx0 = static_cast<std::int64_t>(std::floor(du));
                        const auto dy0 = static_cast<std::int64_t>(std::floor(dv));
                        std::uint32_t memoWinner[16];
                        int memoDist[16];
                        std::size_t memoCount = 0;
                        int maxDist = 0;
                        bool sawFail = false;
                        bool pathLeaves = false;
                        double pathOutsideMax = 0.0;
                        const std::uint32_t anchorTri = map.sourceTriangle[t];
                        for (std::int64_t ty = dy0 - 1; ty <= dy0 + 2; ++ty) {
                            for (std::int64_t tx = dx0 - 1; tx <= dx0 + 2; ++tx) {
                                const std::size_t tapIndex =
                                    static_cast<std::size_t>(ty) * view.camera.width +
                                    static_cast<std::size_t>(tx);
                                const std::uint32_t winner =
                                    view.triangleIdMap[tapIndex];
                                int dist = -2;
                                for (std::size_t mi = 0; mi < memoCount; ++mi) {
                                    if (memoWinner[mi] == winner) {
                                        dist = memoDist[mi];
                                        break;
                                    }
                                }
                                if (dist == -2) {
                                    dist = connDistanceCapped(connAdjacency, anchorTri,
                                                              winner, kConnMaxHops);
                                    if (memoCount < 16) {
                                        memoWinner[memoCount] = winner;
                                        memoDist[memoCount] = dist;
                                        ++memoCount;
                                    }
                                }
                                if (dist < 0) {
                                    if (connCat == ConnCat::Disconnected && !sawFail) {
                                        ++cg.disconnectedFirstFail;
                                        sawFail = true;
                                    }
                                } else {
                                    maxDist = std::max(maxDist, dist);
                                }
                                if (connCat == ConnCat::Accept && texelComp >= 9 &&
                                    winner != anchorTri && dist > 1) {
                                    std::vector<std::uint32_t> path;
                                    if (connShortestPath(connAdjacency, anchorTri,
                                                         winner, kConnMaxHops, path) &&
                                        path.size() > 2) {
                                        const double rectMinX =
                                            static_cast<double>(dx0) - 1.5;
                                        const double rectMaxX =
                                            static_cast<double>(dx0) + 2.5;
                                        const double rectMinY =
                                            static_cast<double>(dy0) - 1.5;
                                        const double rectMaxY =
                                            static_cast<double>(dy0) + 2.5;
                                        for (std::size_t pi = 1; pi + 1 < path.size();
                                             ++pi) {
                                            const auto& tri =
                                                mesh.triangles[path[pi]];
                                            const Vec3 centroid =
                                                (mesh.vertices[tri[0]].position +
                                                 mesh.vertices[tri[1]].position +
                                                 mesh.vertices[tri[2]].position) *
                                                (1.0 / 3.0);
                                            const auto pr = arcmesh::project(
                                                view.camera, centroid);
                                            double outside = 1e9;
                                            if (pr.valid) {
                                                const double ox = std::max(
                                                    {rectMinX - pr.u, pr.u - rectMaxX,
                                                     0.0});
                                                const double oy = std::max(
                                                    {rectMinY - pr.v, pr.v - rectMaxY,
                                                     0.0});
                                                outside = std::sqrt(ox * ox + oy * oy);
                                            }
                                            if (outside > 0.0) pathLeaves = true;
                                            pathOutsideMax =
                                                std::max(pathOutsideMax, outside);
                                        }
                                    }
                                }
                            }
                        }
                        if (connCat == ConnCat::Accept && !sawFail) {
                            cg.acceptedMaxDistHist[std::min(maxDist, 6)]++;
                        }
                        if (pathLeaves) {
                            ++cg.acceptedPathLeaves;
                            cg.acceptedPathLeavesMaxOutsidePx = std::max(
                                cg.acceptedPathLeavesMaxOutsidePx, pathOutsideMax);
                        }
                    }
                    if (connCat == ConnCat::Accept) {
                        cg.overshootOutside01 += accConnStats.outside01;
                        cg.maxOutside01 = std::max(cg.maxOutside01, accConnStats.maxOutside01);
                        cg.maxNeighOvershoot = std::max(
                            cg.maxNeighOvershoot,
                            std::max(accConnStats.maxBelowNeigh, accConnStats.maxAboveNeigh));
                        std::uint8_t crossBits = 1;
                        bool anyComp = false;
                        bool anyBg = false;
                        if (sourceFrames != nullptr && vi < sourceFrames->size()) {
                            const AnalyticFrame& sf = (*sourceFrames)[vi];
                            const double cu = std::clamp(projected.u, 0.0,
                                                         static_cast<double>(base.image.width) - 1.0);
                            const double cv = std::clamp(projected.v, 0.0,
                                                         static_cast<double>(base.image.height) - 1.0);
                            const auto cx0 = static_cast<std::int64_t>(std::floor(cu));
                            const auto cy0 = static_cast<std::int64_t>(std::floor(cv));
                            for (std::int64_t ty = cy0 - 1; ty <= cy0 + 2; ++ty) {
                                for (std::int64_t tx = cx0 - 1; tx <= cx0 + 2; ++tx) {
                                    const std::size_t sidx =
                                        static_cast<std::size_t>(ty) * sf.camera.width +
                                        static_cast<std::size_t>(tx);
                                    if (!sf.covered[sidx]) {
                                        anyBg = true;
                                        ++cg.foreignTaps;
                                    } else if (partOfComponent(sf.component[sidx]) !=
                                               partOfComponent(texelComp)) {
                                        anyComp = true;
                                        ++cg.foreignTaps;
                                    }
                                }
                            }
                        }
                        if (anyComp) crossBits = static_cast<std::uint8_t>(crossBits | 2);
                        if (anyBg) crossBits = static_cast<std::uint8_t>(crossBits | 4);
                        rep.viewCrossConn[vi * count + t] = crossBits;
                        if (anyComp) ++cg.acceptedCrossComp;
                        if (anyBg) ++cg.acceptedCrossBg;
                        if (anyComp || anyBg) ++cg.acceptedCrossAny;
                        else ++cg.acceptedClean;
                    }
                }
            }
            // Exactness (raw, pre-exposure; exposure is 1 in this probe):
            // fallback reads must equal bilinear, accepted reads must equal
            // unconditional CR. The missing-depth control re-runs the guard
            // with a null depth map on this very candidate (the production
            // bake always carries a depth map, so this path is exercised
            // here, on real candidates, against the same bilinear reads).
            if (l0BilOk && l0GuardOk) {
                const double dBil = std::max({std::fabs(colourL0Guard.x - colourL0Bil.x),
                                              std::fabs(colourL0Guard.y - colourL0Bil.y),
                                              std::fabs(colourL0Guard.z - colourL0Bil.z)});
                if (guardCat == GuardCat::Accept) {
                    if (l0CrOk) {
                        rep.guardStats.acceptedDiffVsCrMax = std::max(
                            rep.guardStats.acceptedDiffVsCrMax,
                            std::max({std::fabs(colourL0Guard.x - colourL0Cr.x),
                                      std::fabs(colourL0Guard.y - colourL0Cr.y),
                                      std::fabs(colourL0Guard.z - colourL0Cr.z)}));
                    }
                } else {
                    rep.guardStats.fallbackDiffVsBilMax =
                        std::max(rep.guardStats.fallbackDiffVsBilMax, dBil);
                }
                Vec3 colourNull;
                GuardCat nullCat = GuardCat::NotL0;
                if (sampleGuardedProbe(base.image, projected.u, projected.v, nullptr,
                                       view.camera.width, view.camera.height, projected.depth,
                                       options.occlusionMarginRelative, colourNull,
                                       &nullCat)) {
                    ++rep.guardStats.missingDepthChecked;
                    rep.guardStats.missingDepthMaxDiff = std::max(
                        rep.guardStats.missingDepthMaxDiff,
                        std::max({std::fabs(colourNull.x - colourL0Bil.x),
                                  std::fabs(colourNull.y - colourL0Bil.y),
                                  std::fabs(colourNull.z - colourL0Bil.z)}));
                }
            }
            // Plane exactness: accepted == CR, every fallback category == bilinear,
            // and the null-depth-map control equals bilinear on this candidate.
            if (l0BilOk && l0PlaneOk) {
                const double dBilP = std::max({std::fabs(colourL0Plane.x - colourL0Bil.x),
                                               std::fabs(colourL0Plane.y - colourL0Bil.y),
                                               std::fabs(colourL0Plane.z - colourL0Bil.z)});
                if (planeCat == PlaneCat::Accept) {
                    if (l0CrOk) {
                        rep.planeStats.acceptedDiffVsCrMax = std::max(
                            rep.planeStats.acceptedDiffVsCrMax,
                            std::max({std::fabs(colourL0Plane.x - colourL0Cr.x),
                                      std::fabs(colourL0Plane.y - colourL0Cr.y),
                                      std::fabs(colourL0Plane.z - colourL0Cr.z)}));
                    }
                } else {
                    rep.planeStats.fallbackDiffVsBilMax =
                        std::max(rep.planeStats.fallbackDiffVsBilMax, dBilP);
                }
                Vec3 colourNullP;
                PlaneCat nullCatP = PlaneCat::NotL0;
                if (samplePlaneProbe(base.image, projected.u, projected.v, nullptr,
                                     view.camera, triP0, triP1, triP2, colourNullP,
                                     &nullCatP)) {
                    ++rep.planeStats.missingDepthChecked;
                    rep.planeStats.missingDepthMaxDiff = std::max(
                        rep.planeStats.missingDepthMaxDiff,
                        std::max({std::fabs(colourNullP.x - colourL0Bil.x),
                                  std::fabs(colourNullP.y - colourL0Bil.y),
                                  std::fabs(colourNullP.z - colourL0Bil.z)}));
                }
            }
            // Connectivity exactness: accepted == CR, every fallback == bilinear,
            // and the missing-ID-map control (null ID map, depth present) equals
            // bilinear on this candidate.
            if (l0BilOk && l0ConnOk) {
                const double dBilC = std::max({std::fabs(colourL0Conn.x - colourL0Bil.x),
                                               std::fabs(colourL0Conn.y - colourL0Bil.y),
                                               std::fabs(colourL0Conn.z - colourL0Bil.z)});
                if (connCat == ConnCat::Accept) {
                    if (l0CrOk) {
                        rep.connStats.acceptedDiffVsCrMax = std::max(
                            rep.connStats.acceptedDiffVsCrMax,
                            std::max({std::fabs(colourL0Conn.x - colourL0Cr.x),
                                      std::fabs(colourL0Conn.y - colourL0Cr.y),
                                      std::fabs(colourL0Conn.z - colourL0Cr.z)}));
                    }
                } else {
                    rep.connStats.fallbackDiffVsBilMax =
                        std::max(rep.connStats.fallbackDiffVsBilMax, dBilC);
                }
                Vec3 colourNullC;
                ConnCat nullCatC = ConnCat::NotL0;
                if (sampleConnProbe(base.image, projected.u, projected.v, view.depthMap,
                                    nullptr, view.camera.width, view.camera.height,
                                    map.sourceTriangle[t], connAdjacency, colourNullC,
                                    &nullCatC)) {
                    ++rep.connStats.missingIdChecked;
                    rep.connStats.missingIdMaxDiff = std::max(
                        rep.connStats.missingIdMaxDiff,
                        std::max({std::fabs(colourNullC.x - colourL0Bil.x),
                                  std::fabs(colourNullC.y - colourL0Bil.y),
                                  std::fabs(colourNullC.z - colourL0Bil.z)}));
                }
            }
            if (!l0BilOk) ++rep.l0Failures;
            else colourL0Bil = colourL0Bil * view.exposureScale;
            if (l0CrOk) colourL0Cr = colourL0Cr * view.exposureScale;
            if (l0GuardOk) colourL0Guard = colourL0Guard * view.exposureScale;
            if (l0PlaneOk) colourL0Plane = colourL0Plane * view.exposureScale;
            if (l0ConnOk) colourL0Conn = colourL0Conn * view.exposureScale;
            const Vec3 colourL0 = kConnKernel   ? colourL0Conn
                                  : kPlaneKernel ? colourL0Plane
                                  : kGuardKernel ? colourL0Guard
                                                 : colourL0Bil;
            const bool l0ok = kConnKernel   ? l0ConnOk
                              : kPlaneKernel ? l0PlaneOk
                              : kGuardKernel ? l0GuardOk
                                             : l0BilOk;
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
            if (l0GuardOk) {
                float* s = &rep.viewSamplesL0Guard[(vi * count + t) * 3];
                s[0] = static_cast<float>(colourL0Guard.x);
                s[1] = static_cast<float>(colourL0Guard.y);
                s[2] = static_cast<float>(colourL0Guard.z);
            }
            if (l0PlaneOk) {
                float* s = &rep.viewSamplesL0Plane[(vi * count + t) * 3];
                s[0] = static_cast<float>(colourL0Plane.x);
                s[1] = static_cast<float>(colourL0Plane.y);
                s[2] = static_cast<float>(colourL0Plane.z);
            }
            if (l0ConnOk) {
                float* s = &rep.viewSamplesL0Conn[(vi * count + t) * 3];
                s[0] = static_cast<float>(colourL0Conn.x);
                s[1] = static_cast<float>(colourL0Conn.y);
                s[2] = static_cast<float>(colourL0Conn.z);
            }
            rep.viewGuardCat[vi * count + t] = static_cast<std::uint8_t>(guardCat);
            rep.viewPlaneCat[vi * count + t] = static_cast<std::uint8_t>(planeCat);
            rep.viewConnCat[vi * count + t] = static_cast<std::uint8_t>(connCat);
            rep.viewLevel[vi * count + t] = static_cast<std::uint8_t>(std::min<std::size_t>(level, 255));
            float* store = &rep.viewSamples[(vi * count + t) * 3];
            store[0] = static_cast<float>(colour.x);
            store[1] = static_cast<float>(colour.y);
            store[2] = static_cast<float>(colour.z);
            rep.viewValid[vi * count + t] = 1;
            {
                const std::int32_t ord = coveredOrdinal[t];
                if (ord >= 0) {
                    const std::size_t diagBase = vi * rep.coveredCount +
                                             static_cast<std::size_t>(ord);
                    float* uvp = &rep.diagUV[diagBase * 2];
                    uvp[0] = static_cast<float>(projected.u);
                    uvp[1] = static_cast<float>(projected.v);
                    rep.diagCat[diagBase] = static_cast<std::uint8_t>(connCat);
                    rep.diagValid[diagBase] = 1;
                    if (view.triangleIdMap != nullptr) {
                        const double cu = std::clamp(
                            projected.u, 0.0,
                            static_cast<double>(base.image.width) - 1.0);
                        const double cv = std::clamp(
                            projected.v, 0.0,
                            static_cast<double>(base.image.height) - 1.0);
                        const auto cx0 =
                            static_cast<std::int64_t>(std::floor(cu));
                        const auto cy0 =
                            static_cast<std::int64_t>(std::floor(cv));
                        std::size_t tapSlot = 0;
                        for (std::int64_t ty = cy0 - 1; ty <= cy0 + 2; ++ty) {
                            for (std::int64_t tx = cx0 - 1; tx <= cx0 + 2; ++tx) {
                                if (tx >= 0 && ty >= 0 &&
                                    tx < static_cast<std::int64_t>(view.camera.width) &&
                                    ty < static_cast<std::int64_t>(view.camera.height)) {
                                    rep.diagWinners[diagBase * 16 + tapSlot] =
                                        view.triangleIdMap[
                                            static_cast<std::size_t>(ty) *
                                                view.camera.width +
                                            static_cast<std::size_t>(tx)];
                                }
                                ++tapSlot;
                            }
                        }
                    }
                }
            }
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
    bool timingOnly = false;
    std::filesystem::path outdir;
    for (int i = 1; i + 1 < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--geometry-only") {
            geometryOnly = true;
            continue;
        }
        if (key == "--timing-only") {
            timingOnly = true;
            continue;
        }
        if (i + 1 >= argc) fail("missing value for " + key);
        if (key == "--config") config = argv[i + 1];
        else if (key == "--outdir") outdir = argv[i + 1];
        else fail("unknown argument " + key);
        ++i;
    }
    const bool prospective = config == "prospective";
    require(prospective, "W83 has a single frozen configuration (prospective)");
    require(!(timingOnly && geometryOnly), "--timing-only and --geometry-only are exclusive");
    require(!outdir.empty(), "--outdir required");
    std::filesystem::create_directories(outdir);

    // SceneParams defaults are the frozen W83 prospective values.
    SceneParams params;
    std::vector<CamDef> bakeDefs = {
        {"bake0_front", 1, {0.3, -0.6, -6.6}, {0.0, 0.15, 0.3}, 168, 124, 132.0, 124.0, 83.25, 61.25, {}, false},
        {"bake1_weststeep", 2, {-5.0, -1.4, -3.8}, {-0.5, 0.25, 0.25}, 164, 122, 128.0, 120.0, 81.25, 60.25, {}, false},
        {"bake2_eaststeep_radial", 3, {3.1, -2.2, -5.6}, {-0.1, 0.1, 0.35}, 156, 116, 124.0, 126.0, 77.25, 57.25, {-0.040, 0.006, 0.0, 0.0}, true},
        {"bake3_up_radial", 4, {-1.7, -3.1, -5.4}, {0.1, 0.2, 0.35}, 152, 112, 120.0, 112.0, 75.25, 55.25, {0.035, -0.005, 0.0003, -0.0004}, true},
        {"bake4_low", 5, {2.2, 2.8, -5.8}, {0.0, -0.2, 0.35}, 160, 118, 126.0, 118.0, 79.25, 58.25, {}, false},
        {"bake6_closeup", 6, {-0.6, 0.7, -3.0}, {-0.4, -0.3, 0.45}, 190, 140, 300.0, 260.0, 94.25, 69.25, {}, false},
    };
    std::vector<CamDef> heldDefs = {
        {"held0", 101, {0.9, -0.9, -6.6}, {0.0, 0.1, 0.35}, 168, 126, 132.0, 124.0, 83.25, 62.25, {}, false},
        {"held1_radial", 102, {1.6, 1.2, -6.4}, {-0.1, 0.05, 0.35}, 160, 120, 124.0, 126.0, 79.25, 59.25, {-0.038, -0.005, 0.0002, -0.0003}, true},
        {"held2", 103, {-3.2, 2.2, -5.4}, {0.3, 0.3, 0.3}, 172, 128, 130.0, 120.0, 85.25, 63.25, {}, false},
    };

    Mesh mesh;
    const std::vector<ComponentInfo> components = buildMesh(params, mesh);
    require(mesh.vertices.size() > 100 && mesh.triangles.size() > 100, "mesh built");
    // W83: no image-mesh stress; source RGB comes from the nominal mesh.
    Mesh imageMesh = mesh;
    require(components.size() == 21, "twenty-one W83 components expected");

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
    for (const auto& v : imageMesh.vertices) {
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
            << ",\"fineX\":" << num(params.fineX) << ",\"fineY\":" << num(params.fineY)
            << ",\"atlasTarget\":" << params.atlasTarget
            << ",\"texelsPerUnit\":" << num(params.texelsPerUnit)
            << ",\"bgPlaneZ\":" << num(params.bgPlaneZ)
            << ",\"flatTable\":[";
        for (int c = 0; c < 21; ++c) {
            if (c) out << ",";
            const Vec3 f = flatColourFor(c);
            out << "[" << num(f.x) << "," << num(f.y) << "," << num(f.z) << "]";
        }
        out << "],\"partTable\":[";
        for (int c = 0; c < 21; ++c) {
            if (c) out << ",";
            out << partOfComponent(c);
        }
        out << "]}";
    };
    if (geometryOnly) {
        Texture canonical = idealTexture(layout, texelMap, 0, params, false);
        dilateEvaluationGutter(canonical, layout, texelMap);
        const std::filesystem::path glbPath = outdir / "canonical.glb";
        const std::string exportJson =
            exportVariantJson(mesh, layout, canonical, bakeCameras, glbPath);
        std::ostringstream json;
        json << "{\"config\":\"" << config << "\",\"geometryOnly\":true"
             << ",\"kernel\":\"" << kKernelName << "\",\"kernelId\":" << W82_KERNEL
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

    // Analytic frames for every camera, once (BVH-accelerated caster).
    arcmesh::TriangleBvh frameBvh;
    frameBvh.build(mesh);
    std::vector<AnalyticFrame> bakeFrames;
    for (std::size_t i = 0; i < bakeCameras.size(); ++i) {
        bakeFrames.push_back(analyticFrame(mesh, components, bakeCameras[i], bakeDefs[i].distortion, params.bgPlaneZ, frameBvh));
    }
    std::vector<AnalyticFrame> heldFrames;
    for (std::size_t i = 0; i < heldCameras.size(); ++i) {
        heldFrames.push_back(analyticFrame(mesh, components, heldCameras[i], heldDefs[i].distortion, params.bgPlaneZ, frameBvh));
    }
    // No image-mesh stress in W83: source frames are the bake frames.
    std::vector<AnalyticFrame> sourceFrames = bakeFrames;

    // Depth maps: arm raster (production seam) and analytic oracle.
    struct PreparedView {
        Camera camera;
        AnalyticFrame const* frame = nullptr;
        std::vector<SweepPixel> rasterDepth;
        std::vector<std::uint32_t> rasterIds;
        std::vector<SweepPixel> analyticDepth;
    };
    std::vector<PreparedView> prepared;
    double rasterPrepareSeconds = 0.0;
    for (std::size_t i = 0; i < bakeCameras.size(); ++i) {
        PreparedView entry;
        entry.camera = bakeCameras[i];
        entry.frame = &bakeFrames[i];
        const auto prepT0 = std::chrono::steady_clock::now();
        entry.rasterDepth = rasterDepthMap(mesh, bakeCameras[i], &entry.rasterIds);
        const auto prepT1 = std::chrono::steady_clock::now();
        rasterPrepareSeconds += std::chrono::duration<double>(prepT1 - prepT0).count();
        entry.analyticDepth = analyticDepthMap(bakeFrames[i]);
        prepared.push_back(std::move(entry));
    }

    if (timingOnly) {
        // Paired native timing (W80): the uninstrumented production
        // bakeTexture path only (sine/point sources, production options with
        // gutter 4), 1 warmup + kTimingReps measured repetitions. No
        // replication, export or scoring inside the timed region.
        BakeOptions timingOptions;
        timingOptions.gutterDilation = 4;
        struct TimingPatternView { arcmesh::Pyramid pyramid; };
        std::vector<TimingPatternView> timingViews;
        for (std::size_t i = 0; i < prepared.size(); ++i) {
            TimingPatternView entry;
            LinearImage image = imageFromFrame(sourceFrames[i], 0, params);
            entry.pyramid = arcmesh::buildPyramid(std::move(image), 32);
            timingViews.push_back(std::move(entry));
        }
        std::vector<BakeSourceView> views;
        for (std::size_t i = 0; i < prepared.size(); ++i) {
            BakeSourceView view;
            view.camera = prepared[i].camera;
            view.pyramid = &timingViews[i].pyramid;
            view.depthMap = prepared[i].rasterDepth.data();
            view.triangleIdMap = prepared[i].rasterIds.data();
            views.push_back(view);
        }
        // W82 accounting: standalone adjacency build (the connectivity bake
        // rebuilds the same graph inside every timed bakeTexture call) and
        // the resident ID-map bytes over the bake views.
        const auto adjT0 = std::chrono::steady_clock::now();
        const ConnAdjacency timingAdjacency = buildConnectivityAdjacency(mesh);
        const auto adjT1 = std::chrono::steady_clock::now();
        const double adjacencyBuildSeconds =
            std::chrono::duration<double>(adjT1 - adjT0).count();
        const std::size_t adjacencyBytes =
            (timingAdjacency.offsets.size() + timingAdjacency.neighbours.size()) * 4 +
            timingAdjacency.usable.size();
        const std::size_t adjacencyTempApproxBytes = mesh.triangles.size() * (3 * 12 + 24);
        std::size_t idMapBytes = 0;
        for (const auto& pv : prepared) idMapBytes += pv.rasterIds.size() * 4;
        BakeStats warmStats;
        const Texture warm = arcmesh::bakeTexture(mesh, layout, views.data(), views.size(),
                                                  timingOptions, &warmStats);
        (void)warm;
        std::vector<double> repSeconds;
        double checksum = 0.0;
        std::uint64_t peakWs = 0;
        for (std::size_t r = 0; r < kTimingReps; ++r) {
            BakeStats stats;
            const auto t0 = std::chrono::steady_clock::now();
            const Texture tex = arcmesh::bakeTexture(mesh, layout, views.data(), views.size(),
                                                     timingOptions, &stats);
            const auto t1 = std::chrono::steady_clock::now();
            repSeconds.push_back(std::chrono::duration<double>(t1 - t0).count());
            if (!tex.rgb.empty()) checksum += tex.rgb[0];
#ifdef _WIN32
            PROCESS_MEMORY_COUNTERS_EX pmc{};
            pmc.cb = sizeof(pmc);
            if (GetProcessMemoryInfo(GetCurrentProcess(),
                                     reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof(pmc))) {
                peakWs = std::max(peakWs, static_cast<std::uint64_t>(pmc.PeakWorkingSetSize));
            }
#endif
        }
        std::vector<double> sortedRep = repSeconds;
        std::sort(sortedRep.begin(), sortedRep.end());
        const double medianSec = sortedRep[sortedRep.size() / 2];
        double meanSec = 0.0;
        for (const double s : repSeconds) meanSec += s;
        meanSec /= static_cast<double>(repSeconds.size());
        std::ostringstream tout;
        tout << "{\"kernel\":\"" << kKernelName << "\",\"kernelId\":" << kKernelId
             << ",\"warmupReps\":" << kTimingWarmup << ",\"reps\":" << kTimingReps
             << ",\"seconds\":[";
        for (std::size_t r = 0; r < repSeconds.size(); ++r) {
            if (r) tout << ",";
            tout << num(repSeconds[r]);
        }
        tout << "],\"medianSeconds\":" << num(medianSec)
             << ",\"minSeconds\":" << num(sortedRep.front())
             << ",\"meanSeconds\":" << num(meanSec)
             << ",\"peakWorkingSetBytes\":" << peakWs
             << ",\"validTexelsWarmup\":" << warmStats.validTexels
             << ",\"rasterPrepareSeconds\":" << num(rasterPrepareSeconds)
             << ",\"adjacencyBuildSeconds\":" << num(adjacencyBuildSeconds)
             << ",\"adjacencyBytes\":" << adjacencyBytes
             << ",\"adjacencyTempApproxBytes\":" << adjacencyTempApproxBytes
             << ",\"idMapBytesBakeViews\":" << idMapBytes
             << ",\"triangles\":" << mesh.triangles.size()
             << ",\"checksum\":" << num(checksum) << "}\n";
        {
            std::ofstream out(outdir / "timing.json");
            if (!out) fail("cannot write timing.json");
            out << tout.str();
        }
        std::cout << tout.str();
        return 0;
    }

    // Depth diagnostics: raster depth vs analytic oracle per bake view.
    struct DepthDiag {
        std::size_t rasterCovered = 0, analyticCovered = 0, coverageDiff = 0, bothCovered = 0;
        std::size_t depthDiffPixels = 0;
        double maxRelBoth = 0.0;
        double maxRelNonBand = 0.0;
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
                double relBoth = 0.0;
                bool haveRel = false;
                if (rasterCov && analyticCov) {
                    ++d.bothCovered;
                    relBoth = std::fabs(prepared[v].rasterDepth[index].depth -
                                        frame.camDepth[index]) /
                              frame.camDepth[index];
                    haveRel = true;
                    d.maxRelBoth = std::max(d.maxRelBoth, relBoth);
                    depthDiff = relBoth > 1e-6;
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
                } else if (haveRel) {
                    d.maxRelNonBand = std::max(d.maxRelNonBand, relBoth);
                }
            }
        }
        depthDiags.push_back(d);
    }

    // W82 raster-ID diagnostics: the overlay raster winner IDs must be the
    // true production-raster winners -- covered pixels carry an in-range
    // triangle whose plane the tap ray meets at the stored depth (within the
    // frozen 2^-12 float32-storage tolerance), uncovered pixels carry the
    // sentinel. Evaluation-only verification; no decision reads this.
    struct RasterIdDiag {
        std::size_t covered = 0, uncovered = 0;
        std::size_t invalidIdCovered = 0, sentinelUncoveredElse = 0;
        std::size_t planeMismatchPixels = 0;
        std::size_t uncertainPixels = 0; // ill-posed plane prediction (near-parallel ray/degenerate)
        double maxRelPlane = 0.0;
    };
    std::vector<RasterIdDiag> rasterIdDiags;
    for (std::size_t v = 0; v < prepared.size(); ++v) {
        RasterIdDiag d;
        const auto& pv = prepared[v];
        const std::uint32_t w = pv.camera.width;
        const std::uint32_t h = pv.camera.height;
        require(pv.rasterIds.size() == static_cast<std::size_t>(w) * h,
                "raster ID map size mismatch");
        for (std::uint32_t y = 0; y < h; ++y) {
            for (std::uint32_t x = 0; x < w; ++x) {
                const std::size_t index = static_cast<std::size_t>(y) * w + x;
                const std::uint32_t winner = pv.rasterIds[index];
                if (!pv.rasterDepth[index].valid) {
                    ++d.uncovered;
                    if (winner != std::numeric_limits<std::uint32_t>::max()) {
                        ++d.sentinelUncoveredElse;
                    }
                    continue;
                }
                ++d.covered;
                if (winner == std::numeric_limits<std::uint32_t>::max() ||
                    winner >= mesh.triangles.size()) {
                    ++d.invalidIdCovered;
                    continue;
                }
                const auto& tri = mesh.triangles[winner];
                double predicted = 0.0;
                if (!planePredictedDepthProbe(pv.camera, static_cast<double>(x),
                                              static_cast<double>(y),
                                              mesh.vertices[tri[0]].position,
                                              mesh.vertices[tri[1]].position,
                                              mesh.vertices[tri[2]].position, predicted)) {
                    ++d.uncertainPixels;
                    continue;
                }
                const double rel = std::fabs(pv.rasterDepth[index].depth - predicted) / predicted;
                d.maxRelPlane = std::max(d.maxRelPlane, rel);
                if (rel > kPlaneTolRel) ++d.planeMismatchPixels;
            }
        }
        rasterIdDiags.push_back(d);
    }

    // W80 synthetic guard controls: one fabricated 8x8 image/depth pair per
    // category (the real bake never produces valid-but-bad tap depths or a
    // null depth map). Each scenario asserts its category and exact equality
    // with bilinear (fallback) or unconditional CR (accept) at the same tap.
    struct GuardControlResult {
        GuardCat cat = GuardCat::NotL0;
        double diffVsBil = 0.0;
        double diffVsCr = 0.0;
        bool ok = false;
    };
    const auto runGuardControl = [&](int mutateKind) {
        GuardControlResult res;
        LinearImage img;
        img.width = 8;
        img.height = 8;
        img.rgba.assign(64 * 4, 1.0f);
        for (std::uint32_t y = 0; y < 8; ++y) {
            for (std::uint32_t x = 0; x < 8; ++x) {
                float* p = img.pixel(x, y);
                p[0] = 0.08f * static_cast<float>(x) + 0.05f * static_cast<float>(y);
                p[1] = 0.30f + 0.06f * static_cast<float>(x) - 0.03f * static_cast<float>(y);
                p[2] = 0.75f - 0.05f * static_cast<float>(x) + 0.04f * static_cast<float>(y);
            }
        }
        std::vector<SweepPixel> dmap(64);
        for (auto& e : dmap) {
            e.valid = true;
            e.depth = 5.0f;
            e.inverseDepth = 0.2f;
        }
        const SweepPixel* dptr = dmap.data();
        double u = 3.4, v = 3.6;
        switch (mutateKind) {
        case 0: break; // accept: all taps consistent
        case 1: dmap[3 * 8 + 2].valid = false; break; // first tap invalid
        case 2: dmap[3 * 8 + 2].depth = -1.0f; break; // valid but non-positive
        case 3: dmap[3 * 8 + 2].depth = 4.0f; break; // nearer than margin
        case 4: dmap[3 * 8 + 2].depth = 6.5f; break; // farther than margin
        case 5: dptr = nullptr; break; // missing depth map
        case 6: u = 0.3; v = 3.4; break; // border neighbourhood
        case 7: dmap[3 * 8 + 2].depth = std::numeric_limits<float>::quiet_NaN(); break;
        default: break;
        }
        Vec3 guarded, bil, cr;
        const bool gOk = sampleGuardedProbe(img, u, v, dptr, 8, 8, 5.0, 0.02, guarded,
                                            &res.cat);
        const bool bOk = sampleLevelBilinear(img, u, v, bil);
        const bool cOk = sampleCatmullRomProbe(img, u, v, cr, nullptr);
        res.ok = gOk && bOk && cOk;
        if (gOk && bOk) {
            res.diffVsBil = std::max({std::fabs(guarded.x - bil.x), std::fabs(guarded.y - bil.y),
                                      std::fabs(guarded.z - bil.z)});
        }
        if (gOk && cOk) {
            res.diffVsCr = std::max({std::fabs(guarded.x - cr.x), std::fabs(guarded.y - cr.y),
                                     std::fabs(guarded.z - cr.z)});
        }
        return res;
    };
    const GuardControlResult ctlAccept = runGuardControl(0);
    const GuardControlResult ctlInvalid = runGuardControl(1);
    const GuardControlResult ctlBadDepth = runGuardControl(2);
    const GuardControlResult ctlNear = runGuardControl(3);
    const GuardControlResult ctlFar = runGuardControl(4);
    const GuardControlResult ctlNoDepth = runGuardControl(5);
    const GuardControlResult ctlBorder = runGuardControl(6);
    const GuardControlResult ctlNaN = runGuardControl(7);

    // W81 synthetic plane controls: fabricated pinhole camera (identity
    // rotation, centre at the origin looking down +z, fx=fy=8, cx=cy=3.5 on
    // an 8x8 grid) and a SLOPED plane z = 5 + 0.8x + 0.3y. Expected tap
    // depths are computed independently here in closed form (ray
    // (nx, ny, 1) meets the plane at t = 5 / (1 - 0.8 nx - 0.3 ny), and
    // camera-z depth is t), stored as float32 exactly like production
    // storage. Scenarios assert the plane category and exact equality with
    // CR (accept) or bilinear (every fallback) at the same tap.
    struct PlaneControlResult {
        PlaneCat cat = PlaneCat::NotL0;
        double diffVsBil = 0.0;
        double diffVsCr = 0.0;
        bool ok = false;
    };
    const auto runPlaneControl = [&](int mutateKind) {
        PlaneControlResult res;
        LinearImage img;
        img.width = 8;
        img.height = 8;
        img.rgba.assign(64 * 4, 1.0f);
        for (std::uint32_t y = 0; y < 8; ++y) {
            for (std::uint32_t x = 0; x < 8; ++x) {
                float* p = img.pixel(x, y);
                p[0] = 0.08f * static_cast<float>(x) + 0.05f * static_cast<float>(y);
                p[1] = 0.30f + 0.06f * static_cast<float>(x) - 0.03f * static_cast<float>(y);
                p[2] = 0.75f - 0.05f * static_cast<float>(x) + 0.04f * static_cast<float>(y);
            }
        }
        Camera cam;
        cam.id = 900;
        cam.width = 8;
        cam.height = 8;
        cam.intrinsics.model = arcmesh::CameraModel::pinhole;
        cam.intrinsics.fx = 8.0;
        cam.intrinsics.fy = 8.0;
        cam.intrinsics.cx = 3.5;
        cam.intrinsics.cy = 3.5;
        cam.worldToCamera.rotation = arcmesh::identity3();
        cam.worldToCamera.translation = Vec3{};
        // Sloped plane through these corners: z - 0.8x - 0.3y = 5.
        Vec3 pp0{-2.0, -2.0, 5.0 - 1.6 - 0.6};
        Vec3 pp1{2.0, -2.0, 5.0 + 1.6 - 0.6};
        Vec3 pp2{0.0, 2.0, 5.0 + 0.0 + 0.6};
        std::vector<SweepPixel> dmap(64);
        for (std::uint32_t y = 0; y < 8; ++y) {
            for (std::uint32_t x = 0; x < 8; ++x) {
                const double nx = (static_cast<double>(x) - 3.5) / 8.0;
                const double ny = (static_cast<double>(y) - 3.5) / 8.0;
                const double t = 5.0 / (1.0 - 0.8 * nx - 0.3 * ny);
                SweepPixel& e = dmap[y * 8 + x];
                e.valid = true;
                e.depth = static_cast<double>(static_cast<float>(t));
                e.inverseDepth = 1.0 / e.depth;
            }
        }
        const SweepPixel* dptr = dmap.data();
        double u = 3.4, v = 3.6;
        switch (mutateKind) {
        case 0: break; // accept sloped coplanar: tap depths follow the slope
        case 1: dmap[3 * 8 + 2].valid = false; break; // first tap invalid
        case 2: dmap[3 * 8 + 2].depth = std::numeric_limits<double>::quiet_NaN(); break;
        case 3: dmap[3 * 8 + 2].depth *= 0.99; break; // 1% nearer foreign plate
        case 4: dmap[3 * 8 + 2].depth *= 1.01; break; // 1% farther foreign plate
        case 5: dptr = nullptr; break; // missing depth map
        case 6: u = 0.3; v = 3.4; break; // border neighbourhood
        case 7: pp2 = pp0 + (pp1 - pp0) * 0.5; break; // degenerate (collinear) plane
        default: break;
        }
        Vec3 planeCol, bil, cr;
        const bool gOk = samplePlaneProbe(img, u, v, dptr, cam, pp0, pp1, pp2, planeCol,
                                          &res.cat);
        const bool bOk = sampleLevelBilinear(img, u, v, bil);
        const bool cOk = sampleCatmullRomProbe(img, u, v, cr, nullptr);
        res.ok = gOk && bOk && cOk;
        if (gOk && bOk) {
            res.diffVsBil = std::max({std::fabs(planeCol.x - bil.x),
                                      std::fabs(planeCol.y - bil.y),
                                      std::fabs(planeCol.z - bil.z)});
        }
        if (gOk && cOk) {
            res.diffVsCr = std::max({std::fabs(planeCol.x - cr.x),
                                     std::fabs(planeCol.y - cr.y),
                                     std::fabs(planeCol.z - cr.z)});
        }
        return res;
    };
    const PlaneControlResult pctlAccept = runPlaneControl(0);
    const PlaneControlResult pctlInvalid = runPlaneControl(1);
    const PlaneControlResult pctlNaN = runPlaneControl(2);
    const PlaneControlResult pctlNear = runPlaneControl(3);
    const PlaneControlResult pctlFar = runPlaneControl(4);
    const PlaneControlResult pctlNoDepth = runPlaneControl(5);
    const PlaneControlResult pctlBorder = runPlaneControl(6);
    const PlaneControlResult pctlDegenerate = runPlaneControl(7);

    // W82 synthetic connectivity controls: fabricated 8x8 image/depth/ID maps
    // over the FIXTURE mesh adjacency (anchor/winner triangle ids selected from
    // the built adjacency itself, never from evaluation labels). Scenarios:
    // accept same-triangle / smooth neighbour / two-hop curved neighbour;
    // reject folded-hinge winner (flap triangle sharing the hinge edge with a
    // main triangle, same mesh component), disconnected winner (separate thin
    // occluder), far-hop winner (smooth distance > kConnMaxHops), invalid ID,
    // missing ID map, invalid tap depth, border, NaN tap depth. Plus a tiny
    // fabricated non-manifold mesh proving a 3-triangle edge yields no walk
    // step. Each scenario asserts its category and exact CR/bilinear equality.
    struct ConnControlResult {
        ConnCat cat = ConnCat::NotL0;
        double diffVsBil = 0.0;
        double diffVsCr = 0.0;
        bool ok = false;
    };
    const ConnAdjacency fixtureAdjacency = buildConnectivityAdjacency(mesh);
    // Anchor on curved_sub1 (component 6, a smooth continuous panel).
    const std::uint32_t connAnchorMain =
        components[6].triFirst + components[6].triCount / 2;
    std::uint32_t connNeighbour = connAnchorMain;
    if (fixtureAdjacency.offsets[connAnchorMain + 1] > fixtureAdjacency.offsets[connAnchorMain]) {
        connNeighbour = fixtureAdjacency.neighbours[fixtureAdjacency.offsets[connAnchorMain]];
    }
    std::uint32_t connTwoHop = connAnchorMain;
    std::uint32_t connFarHop = connAnchorMain;
    {
        const std::vector<std::int32_t> dist = connSmoothDistances(fixtureAdjacency, connAnchorMain);
        for (std::size_t t = 0; t < dist.size(); ++t) {
            if (dist[t] == 2 && connTwoHop == connAnchorMain) connTwoHop = static_cast<std::uint32_t>(t);
            if (dist[t] > static_cast<std::int32_t>(kConnMaxHops) &&
                t >= components[6].triFirst &&
                t < components[6].triFirst + components[6].triCount &&
                connFarHop == connAnchorMain) {
                connFarHop = static_cast<std::uint32_t>(t);
            }
        }
    }
    require(connTwoHop != connAnchorMain && connFarHop != connAnchorMain,
            "curved-neighbour control triangles not found");
    // Fabricated folded-edge mesh for the rejectFolded control: two
    // triangles share edge A-B at 90 degrees, so the edge is absent from
    // the walk graph and winner=1 must be refused from anchor=0.
    Mesh foldMesh;
    foldMesh.vertices.push_back({{0.0, 0.0, 0.0}, Vec3{0.0, 0.0, -1.0}, 1.0f}); // A
    foldMesh.vertices.push_back({{1.0, 0.0, 0.0}, Vec3{0.0, 0.0, -1.0}, 1.0f}); // B
    foldMesh.vertices.push_back({{0.0, 1.0, 0.0}, Vec3{0.0, 0.0, -1.0}, 1.0f}); // C
    foldMesh.vertices.push_back({{1.0, 0.0, 1.0}, Vec3{1.0, 0.0, 0.0}, 1.0f});  // D
    foldMesh.triangles.push_back({0, 2, 1});
    foldMesh.triangles.push_back({0, 1, 3});
    const ConnAdjacency foldAdjacency = buildConnectivityAdjacency(foldMesh);
    require(foldAdjacency.usable.size() == 2 && foldAdjacency.manifoldFoldedEdges >= 1,
            "fabricated folded-edge mesh adjacency invalid");
    const auto runConnControl = [&](int kind) {
        ConnControlResult res;
        LinearImage img;
        img.width = 8;
        img.height = 8;
        img.rgba.assign(64 * 4, 1.0f);
        for (std::uint32_t y = 0; y < 8; ++y) {
            for (std::uint32_t x = 0; x < 8; ++x) {
                float* p = img.pixel(x, y);
                p[0] = 0.08f * static_cast<float>(x) + 0.05f * static_cast<float>(y);
                p[1] = 0.30f + 0.06f * static_cast<float>(x) - 0.03f * static_cast<float>(y);
                p[2] = 0.75f - 0.05f * static_cast<float>(x) + 0.04f * static_cast<float>(y);
            }
        }
        std::vector<SweepPixel> dmap(64);
        for (auto& e : dmap) {
            e.valid = true;
            e.depth = 5.0;
            e.inverseDepth = 0.2;
        }
        std::uint32_t anchor = connAnchorMain;
        std::uint32_t winner = connAnchorMain;
        const std::uint32_t* idPtr = nullptr;
        std::vector<std::uint32_t> ids(64, connAnchorMain);
        double u = 3.4, v = 3.6;
        switch (kind) {
        case 0: break; // accept same triangle
        case 1: winner = connNeighbour; break;
        case 2: winner = connTwoHop; break;
        case 3: anchor = 0; winner = 1; break; // fabricated folded edge (foldAdjacency)
        case 4: winner = components[20].triFirst; break; // disconnected disc_front
        case 5: winner = connFarHop; break; // beyond hop bound
        case 6: winner = std::numeric_limits<std::uint32_t>::max(); break; // invalid ID
        case 7: break; // missing ID map (idPtr stays null below)
        case 8: dmap[3 * 8 + 2].valid = false; break; // first tap invalid depth
        case 9: u = 0.3; break; // border neighbourhood
        case 10: dmap[3 * 8 + 2].depth = std::numeric_limits<double>::quiet_NaN(); break;
        default: break;
        }
        if (kind != 7) {
            for (auto& id : ids) id = winner;
            idPtr = ids.data();
        }
        Vec3 connCol, bil, cr;
        const bool gOk = sampleConnProbe(img, u, v, dmap.data(), idPtr, 8, 8, anchor,
                                         kind == 3 ? foldAdjacency : fixtureAdjacency,
                                         connCol, &res.cat);
        const bool bOk = sampleLevelBilinear(img, u, v, bil);
        const bool cOk = sampleCatmullRomProbe(img, u, v, cr, nullptr);
        res.ok = gOk && bOk && cOk;
        if (gOk && bOk) {
            res.diffVsBil = std::max(
                {std::fabs(connCol.x - bil.x), std::fabs(connCol.y - bil.y),
                 std::fabs(connCol.z - bil.z)});
        }
        if (gOk && cOk) {
            res.diffVsCr = std::max(
                {std::fabs(connCol.x - cr.x), std::fabs(connCol.y - cr.y),
                 std::fabs(connCol.z - cr.z)});
        }
        return res;
    };
    const ConnControlResult cctlAcceptSame = runConnControl(0);
    const ConnControlResult cctlAcceptNeighbour = runConnControl(1);
    const ConnControlResult cctlAcceptTwoHop = runConnControl(2);
    const ConnControlResult cctlRejectFolded = runConnControl(3);
    const ConnControlResult cctlRejectDisconnected = runConnControl(4);
    const ConnControlResult cctlRejectFarHop = runConnControl(5);
    const ConnControlResult cctlRejectInvalidId = runConnControl(6);
    const ConnControlResult cctlRejectNoId = runConnControl(7);
    const ConnControlResult cctlRejectTapInvalid = runConnControl(8);
    const ConnControlResult cctlRejectBorder = runConnControl(9);
    const ConnControlResult cctlRejectBadDepthNaN = runConnControl(10);
    bool connNonmanifoldEmpty = false;
    {
        Mesh nm;
        nm.vertices.push_back({{0.0, 0.0, 0.0}, Vec3{0.0, 0.0, -1.0}, 1.0f}); // A
        nm.vertices.push_back({{1.0, 0.0, 0.0}, Vec3{0.0, 0.0, -1.0}, 1.0f}); // B
        nm.vertices.push_back({{0.0, 1.0, 0.0}, Vec3{0.0, 0.0, -1.0}, 1.0f}); // C
        nm.vertices.push_back({{0.0, 0.0, 1.0}, Vec3{0.0, -1.0, 0.0}, 1.0f}); // D
        nm.vertices.push_back({{1.0, 1.0, 1.0}, Vec3{0.0, 0.0, -1.0}, 1.0f}); // E
        nm.triangles.push_back({0, 1, 2});
        nm.triangles.push_back({0, 1, 3});
        nm.triangles.push_back({0, 1, 4}); // edge A-B shared by three triangles
        const ConnAdjacency nmAdj = buildConnectivityAdjacency(nm);
        connNonmanifoldEmpty =
            nmAdj.offsets[1] == nmAdj.offsets[0] && nmAdj.nonmanifoldEdges >= 1;
    }

    BakeOptions prodBakeOptions; // production defaults (gutterDilation set below)
    prodBakeOptions.gutterDilation = 4;

    std::ostringstream json;
    json << "{\"config\":\"" << config << "\""
         << ",\"kernel\":\"" << kKernelName << "\",\"kernelId\":" << W82_KERNEL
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
             << ",\"maxRelNonBand\":" << num(d.maxRelNonBand)
             << ",\"bandPixels\":" << d.bandPixels
             << ",\"bandCoverageDiff\":" << d.bandCoverageDiff
             << ",\"bandDepthDiffPixels\":" << d.bandDepthDiff << "}";
    }
    json << "],\"rasterIdDiag\":[";
    for (std::size_t i = 0; i < rasterIdDiags.size(); ++i) {
        if (i) json << ",";
        const auto& d = rasterIdDiags[i];
        json << "{\"view\":" << i << ",\"covered\":" << d.covered
             << ",\"uncovered\":" << d.uncovered
             << ",\"invalidIdCovered\":" << d.invalidIdCovered
             << ",\"sentinelUncoveredElse\":" << d.sentinelUncoveredElse
             << ",\"planeMismatchPixels\":" << d.planeMismatchPixels
             << ",\"uncertainPixels\":" << d.uncertainPixels
             << ",\"maxRelPlane\":" << num(d.maxRelPlane) << "}";
    }
    json << "],\"nyquist\":";
    nyquistJson(json, nyquist);
    // Truth samples for the external field-formula check (both patterns).
    {
        json << ",\"truthSamples\":[";
        bool first = true;
        const char* samplePatterns[5] = {"sine", "fine", "smooth", "edge", "flat"};
        for (int pat = 0; pat < 5; ++pat) {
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
        // W80: texel worlds serialized as float64 bit-exact (W77 stored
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
    // W80 fixture evidence: textured-background coverage of the first source
    // frame and source-alpha opacity over every generated source image.
    std::size_t bgUncovered = 0;
    std::set<std::array<long long, 3>> bgDistinct;
    bool bgAllIn01 = true;
    for (std::size_t px = 0; px < sourceFrames[0].covered.size(); ++px) {
        if (sourceFrames[0].covered[px] || !sourceFrames[0].backgroundValid[px]) continue;
        ++bgUncovered;
        const Vec3& bg = sourceFrames[0].background[px];
        bgAllIn01 = bgAllIn01 && bg.x >= 0.0 && bg.x <= 1.0 && bg.y >= 0.0 && bg.y <= 1.0 &&
                    bg.z >= 0.0 && bg.z <= 1.0;
        bgDistinct.insert({std::llround(bg.x * 1000.0), std::llround(bg.y * 1000.0),
                           std::llround(bg.z * 1000.0)});
    }
    std::size_t alphaChecked = 0, alphaNonOpaque = 0;
    const char* patternNames[5] = {"sine", "fine", "smooth", "edge", "flat"};
    const char* sourceNames[2] = {"point", "int"};
    BakeOptions noSeamOptions = prodBakeOptions;
    noSeamOptions.levelSeams = false;
    const std::filesystem::path texDir = outdir / "texbin";
    json << ",\"patterns\":{";
    for (int pattern = 0; pattern < 5; ++pattern) {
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
                    outdir / ("w83_" + patName + "_idealpoint.glb"))
             << ",\"idealTexintGlb\":" << exportVariantJson(
                    mesh, layout, idealTexint, bakeCameras,
                    outdir / ("w83_" + patName + "_idealttexint.glb"))
             << ",\"sources\":{";
        for (int source = 0; source < 1; ++source) { // W83: point source only (frozen)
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
                                        ? imageFromFrame(sourceFrames[i], pattern, params)
                                        : imageFromFrameIntegrated(sourceFrames[i], pattern,
                                                                   params);
                sourceViewHashes.push_back(fnvBytes(1469598103934665603ULL, image.rgba.data(),
                                                    image.rgba.size() * sizeof(float)));
                for (std::size_t a = 3; a < image.rgba.size(); a += 4) {
                    ++alphaChecked;
                    if (image.rgba[a] != 1.0f) ++alphaNonOpaque;
                }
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
            view.triangleIdMap = prepared[i].rasterIds.data();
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
                replicateBake(mesh, layout, texelMap, views, prodBakeOptions, &sourceFrames);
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
            writeVector(texDir / (prefix + "_viewl0guard.f32"), rep.viewSamplesL0Guard);
            writeVector(texDir / (prefix + "_viewguardcat.u8"), rep.viewGuardCat);
            writeVector(texDir / (prefix + "_viewcross.u8"), rep.viewCross);
            writeVector(texDir / (prefix + "_viewl0plane.f32"), rep.viewSamplesL0Plane);
            writeVector(texDir / (prefix + "_viewplanecat.u8"), rep.viewPlaneCat);
            writeVector(texDir / (prefix + "_viewcrossplane.u8"), rep.viewCrossPlane);
            writeVector(texDir / (prefix + "_viewl0conn.f32"), rep.viewSamplesL0Conn);
            writeVector(texDir / (prefix + "_viewconncat.u8"), rep.viewConnCat);
            writeVector(texDir / (prefix + "_viewcrossconn.u8"), rep.viewCrossConn);
            writeVector(texDir / (prefix + "_viewlevel.u8"), rep.viewLevel);
            writeVector(texDir / (prefix + "_viewvalid.u8"), rep.viewValid);
            if (pattern == 0 && source == 0) {
                // W83 oracle records (sine/point combo only).
                std::vector<std::uint32_t> coveredIndex;
                std::vector<std::uint32_t> coveredAnchor;
                for (std::size_t t = 0; t < texelMap.count; ++t) {
                    if (!texelMap.covered[t]) continue;
                    coveredIndex.push_back(static_cast<std::uint32_t>(t));
                    coveredAnchor.push_back(texelMap.sourceTriangle[t]);
                }
                writeVector(texDir / "diag_covered_index.u32", coveredIndex);
                writeVector(texDir / "diag_anchor.u32", coveredAnchor);
                writeVector(texDir / "diag_uv.f32", rep.diagUV);
                writeVector(texDir / "diag_winners.u32", rep.diagWinners);
                writeVector(texDir / "diag_cat.u8", rep.diagCat);
                writeVector(texDir / "diag_valid.u8", rep.diagValid);
            }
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
                 << ",\"maxOutside01\":" << num(rep.crStats.maxOutside01) << "}"
             << ",\"guard\":{\"l0Candidates\":" << rep.guardStats.l0
             << ",\"accepted\":" << rep.guardStats.accepted
             << ",\"fallbackBorder\":" << rep.guardStats.border
             << ",\"fallbackNoDepth\":" << rep.guardStats.noDepth
             << ",\"fallbackTapInvalid\":" << rep.guardStats.tapInvalid
             << ",\"fallbackTapBadDepth\":" << rep.guardStats.tapBadDepth
             << ",\"fallbackTapNear\":" << rep.guardStats.tapNear
             << ",\"fallbackTapFar\":" << rep.guardStats.tapFar
             << ",\"fallbackGuardInput\":" << rep.guardStats.guardInput
             << ",\"fallbackDiffVsBilMax\":" << num(rep.guardStats.fallbackDiffVsBilMax)
             << ",\"acceptedDiffVsCrMax\":" << num(rep.guardStats.acceptedDiffVsCrMax)
             << ",\"missingDepthChecked\":" << rep.guardStats.missingDepthChecked
             << ",\"missingDepthMaxDiff\":" << num(rep.guardStats.missingDepthMaxDiff)
             << ",\"acceptedOvershoot\":{\"samples\":" << rep.guardStats.acceptedCrStats.samples
             << ",\"fallbacks\":" << rep.guardStats.acceptedCrStats.fallbacks
             << ",\"outside01\":" << rep.guardStats.acceptedCrStats.outside01
             << ",\"belowNeigh\":" << rep.guardStats.acceptedCrStats.belowNeigh
             << ",\"aboveNeigh\":" << rep.guardStats.acceptedCrStats.aboveNeigh
             << ",\"maxBelowNeigh\":" << num(rep.guardStats.acceptedCrStats.maxBelowNeigh)
             << ",\"maxAboveNeigh\":" << num(rep.guardStats.acceptedCrStats.maxAboveNeigh)
             << ",\"maxOutside01\":" << num(rep.guardStats.acceptedCrStats.maxOutside01)
             << "}}";
            json << ",\"guardByComponent\":[";
            for (std::size_t ci = 0; ci < rep.compGuard.size(); ++ci) {
                if (ci) json << ",";
                const CompGuardStats& cg = rep.compGuard[ci];
                json << "{\"component\":" << ci
                     << ",\"l0\":" << cg.l0 << ",\"accepted\":" << cg.accepted
                     << ",\"fallbackBorder\":" << cg.border << ",\"fallbackNoDepth\":" << cg.noDepth
                     << ",\"fallbackTapInvalid\":" << cg.tapInvalid << ",\"fallbackTapBadDepth\":" << cg.tapBadDepth
                     << ",\"fallbackTapNear\":" << cg.tapNear << ",\"fallbackTapFar\":" << cg.tapFar
                     << ",\"fallbackGuardInput\":" << cg.guardInput
                     << ",\"acceptedClean\":" << cg.acceptedClean
                     << ",\"acceptedCrossComp\":" << cg.acceptedCrossComp
                     << ",\"acceptedCrossBg\":" << cg.acceptedCrossBg
                     << ",\"acceptedCrossAny\":" << cg.acceptedCrossAny
                     << ",\"foreignTaps\":" << cg.foreignTaps
                     << ",\"overshootOutside01\":" << cg.overshootOutside01
                     << ",\"maxOutside01\":" << num(cg.maxOutside01)
                     << ",\"maxNeighOvershoot\":" << num(cg.maxNeighOvershoot) << "}";
            }
            json << "]";
            json << ",\"plane\":{\"l0Candidates\":" << rep.planeStats.l0
                 << ",\"accepted\":" << rep.planeStats.accepted
                 << ",\"fallbackBorder\":" << rep.planeStats.border
                 << ",\"fallbackNoDepth\":" << rep.planeStats.noDepth
                 << ",\"fallbackTapInvalid\":" << rep.planeStats.tapInvalid
                 << ",\"fallbackTapBadDepth\":" << rep.planeStats.tapBadDepth
                 << ",\"fallbackPlaneNear\":" << rep.planeStats.planeNear
                 << ",\"fallbackPlaneFar\":" << rep.planeStats.planeFar
                 << ",\"fallbackPlaneInput\":" << rep.planeStats.planeInput
                 << ",\"fallbackUncertain\":" << rep.planeStats.uncertain
                 << ",\"fallbackDiffVsBilMax\":" << num(rep.planeStats.fallbackDiffVsBilMax)
                 << ",\"acceptedDiffVsCrMax\":" << num(rep.planeStats.acceptedDiffVsCrMax)
                 << ",\"missingDepthChecked\":" << rep.planeStats.missingDepthChecked
                 << ",\"missingDepthMaxDiff\":" << num(rep.planeStats.missingDepthMaxDiff)
                 << ",\"acceptedOvershoot\":{\"samples\":" << rep.planeStats.acceptedCrStats.samples
                 << ",\"fallbacks\":" << rep.planeStats.acceptedCrStats.fallbacks
                 << ",\"outside01\":" << rep.planeStats.acceptedCrStats.outside01
                 << ",\"belowNeigh\":" << rep.planeStats.acceptedCrStats.belowNeigh
                 << ",\"aboveNeigh\":" << rep.planeStats.acceptedCrStats.aboveNeigh
                 << ",\"maxBelowNeigh\":" << num(rep.planeStats.acceptedCrStats.maxBelowNeigh)
                 << ",\"maxAboveNeigh\":" << num(rep.planeStats.acceptedCrStats.maxAboveNeigh)
                 << ",\"maxOutside01\":" << num(rep.planeStats.acceptedCrStats.maxOutside01)
                 << "}}";
            json << ",\"planeByComponent\":[";
            for (std::size_t ci = 0; ci < rep.compPlane.size(); ++ci) {
                if (ci) json << ",";
                const CompPlaneStats& cg = rep.compPlane[ci];
                json << "{\"component\":" << ci
                     << ",\"l0\":" << cg.l0 << ",\"accepted\":" << cg.accepted
                     << ",\"fallbackBorder\":" << cg.border << ",\"fallbackNoDepth\":" << cg.noDepth
                     << ",\"fallbackTapInvalid\":" << cg.tapInvalid
                     << ",\"fallbackTapBadDepth\":" << cg.tapBadDepth
                     << ",\"fallbackPlaneNear\":" << cg.planeNear
                     << ",\"fallbackPlaneFar\":" << cg.planeFar
                     << ",\"fallbackPlaneInput\":" << cg.planeInput
                     << ",\"fallbackUncertain\":" << cg.uncertain
                     << ",\"acceptedClean\":" << cg.acceptedClean
                     << ",\"acceptedCrossComp\":" << cg.acceptedCrossComp
                     << ",\"acceptedCrossBg\":" << cg.acceptedCrossBg
                     << ",\"acceptedCrossAny\":" << cg.acceptedCrossAny
                     << ",\"foreignTaps\":" << cg.foreignTaps
                     << ",\"overshootOutside01\":" << cg.overshootOutside01
                     << ",\"maxOutside01\":" << num(cg.maxOutside01)
                     << ",\"maxNeighOvershoot\":" << num(cg.maxNeighOvershoot) << "}";
            }
            json << "],\"conn\":{\"l0Candidates\":" << rep.connStats.l0
                 << ",\"accepted\":" << rep.connStats.accepted
                 << ",\"fallbackBorder\":" << rep.connStats.border
                 << ",\"fallbackNoDepth\":" << rep.connStats.noDepth
                 << ",\"fallbackTapInvalid\":" << rep.connStats.tapInvalid
                 << ",\"fallbackTapBadDepth\":" << rep.connStats.tapBadDepth
                 << ",\"fallbackTapInvalidId\":" << rep.connStats.tapInvalidId
                 << ",\"fallbackDisconnected\":" << rep.connStats.disconnected
                 << ",\"fallbackConnInput\":" << rep.connStats.connInput
                 << ",\"fallbackDiffVsBilMax\":" << num(rep.connStats.fallbackDiffVsBilMax)
                 << ",\"acceptedDiffVsCrMax\":" << num(rep.connStats.acceptedDiffVsCrMax)
                 << ",\"missingIdChecked\":" << rep.connStats.missingIdChecked
                 << ",\"missingIdMaxDiff\":" << num(rep.connStats.missingIdMaxDiff)
                 << ",\"acceptedOvershoot\":{\"samples\":" << rep.connStats.acceptedCrStats.samples
                 << ",\"fallbacks\":" << rep.connStats.acceptedCrStats.fallbacks
                 << ",\"outside01\":" << rep.connStats.acceptedCrStats.outside01
                 << ",\"belowNeigh\":" << rep.connStats.acceptedCrStats.belowNeigh
                 << ",\"aboveNeigh\":" << rep.connStats.acceptedCrStats.aboveNeigh
                 << ",\"maxBelowNeigh\":" << num(rep.connStats.acceptedCrStats.maxBelowNeigh)
                 << ",\"maxAboveNeigh\":" << num(rep.connStats.acceptedCrStats.maxAboveNeigh)
                 << ",\"maxOutside01\":" << num(rep.connStats.acceptedCrStats.maxOutside01)
                 << "}}";
            json << ",\"connByComponent\":[";
            for (std::size_t ci = 0; ci < rep.compConn.size(); ++ci) {
                if (ci) json << ",";
                const CompConnStats& cg = rep.compConn[ci];
                json << "{\"component\":" << ci
                     << ",\"l0\":" << cg.l0 << ",\"accepted\":" << cg.accepted
                     << ",\"fallbackBorder\":" << cg.border << ",\"fallbackNoDepth\":" << cg.noDepth
                     << ",\"fallbackTapInvalid\":" << cg.tapInvalid
                     << ",\"fallbackTapBadDepth\":" << cg.tapBadDepth
                     << ",\"fallbackTapInvalidId\":" << cg.tapInvalidId
                     << ",\"fallbackDisconnected\":" << cg.disconnected
                     << ",\"fallbackConnInput\":" << cg.connInput
                     << ",\"acceptedClean\":" << cg.acceptedClean
                     << ",\"acceptedCrossComp\":" << cg.acceptedCrossComp
                     << ",\"acceptedCrossBg\":" << cg.acceptedCrossBg
                     << ",\"acceptedCrossAny\":" << cg.acceptedCrossAny
                     << ",\"foreignTaps\":" << cg.foreignTaps
                     << ",\"overshootOutside01\":" << cg.overshootOutside01
                     << ",\"maxOutside01\":" << num(cg.maxOutside01)
                     << ",\"maxNeighOvershoot\":" << num(cg.maxNeighOvershoot)
                     << ",\"acceptedMaxDistHist\":[" << cg.acceptedMaxDistHist[0]
                     << "," << cg.acceptedMaxDistHist[1] << "," << cg.acceptedMaxDistHist[2]
                     << "," << cg.acceptedMaxDistHist[3] << "," << cg.acceptedMaxDistHist[4]
                     << "," << cg.acceptedMaxDistHist[5] << "," << cg.acceptedMaxDistHist[6]
                     << "],\"disconnectedFirstFail\":" << cg.disconnectedFirstFail
                     << ",\"acceptedPathLeaves\":" << cg.acceptedPathLeaves
                     << ",\"acceptedPathLeavesMaxOutsidePx\":"
                     << num(cg.acceptedPathLeavesMaxOutsidePx) << "}";
            }
            json << "]}";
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
                        outdir / ("w83_" + patName + "_" + srcName + "_prod.glb"))
                 << ",\"bestGlb\":" << exportVariantJson(
                        mesh, layout, bestDil, bakeCameras,
                        outdir / ("w83_" + patName + "_" + srcName + "_best.glb"))
                 << "}"; // source
        }
        json << "}"; // sources
        json << "}"; // pattern
    }
    json << "}"; // patterns
    json << ",\"background\":{\"planeZ\":" << num(params.bgPlaneZ)
         << ",\"uncoveredChecked\":" << bgUncovered
         << ",\"distinctQuantized\":" << bgDistinct.size()
         << ",\"allIn01\":" << (bgAllIn01 ? "true" : "false") << "}"
         << ",\"sourceAlpha\":{\"checked\":" << alphaChecked
         << ",\"nonOpaque\":" << alphaNonOpaque << "}"
         << ",\"stress\":{\"component\":-1,\"dx\":0,\"dy\":0,\"dz\":0}"
         << ",\"guardSpec\":{\"marginRelative\":" << num(prodBakeOptions.occlusionMarginRelative)
         << ",\"planeTolRel\":" << num(kPlaneTolRel)
         << ",\"planeMinSinTriangle\":" << num(kPlaneMinSinTriangle)
         << ",\"planeMinRayCos\":" << num(kPlaneMinRayCos)
         << ",\"connMaxHops\":" << kConnMaxHops
         << ",\"connMinNormalDot\":" << num(kConnMinNormalDot)
         << ",\"connMinSinTriangle\":" << num(kConnMinSinTriangle)
         << ",\"kernelId\":" << kKernelId << "}"
         << ",\"guardControls\":{"
         << "\"accept\":{\"cat\":" << static_cast<int>(ctlAccept.cat)
         << ",\"ok\":" << (ctlAccept.ok ? "true" : "false")
         << ",\"diffVsBil\":" << num(ctlAccept.diffVsBil)
         << ",\"diffVsCr\":" << num(ctlAccept.diffVsCr) << "},"
         << "\"tapInvalid\":{\"cat\":" << static_cast<int>(ctlInvalid.cat)
         << ",\"ok\":" << (ctlInvalid.ok ? "true" : "false")
         << ",\"diffVsBil\":" << num(ctlInvalid.diffVsBil) << "},"
         << "\"tapBadDepth\":{\"cat\":" << static_cast<int>(ctlBadDepth.cat)
         << ",\"ok\":" << (ctlBadDepth.ok ? "true" : "false")
         << ",\"diffVsBil\":" << num(ctlBadDepth.diffVsBil) << "},"
         << "\"tapBadDepthNaN\":{\"cat\":" << static_cast<int>(ctlNaN.cat)
         << ",\"ok\":" << (ctlNaN.ok ? "true" : "false")
         << ",\"diffVsBil\":" << num(ctlNaN.diffVsBil) << "},"
         << "\"tapNear\":{\"cat\":" << static_cast<int>(ctlNear.cat)
         << ",\"ok\":" << (ctlNear.ok ? "true" : "false")
         << ",\"diffVsBil\":" << num(ctlNear.diffVsBil) << "},"
         << "\"tapFar\":{\"cat\":" << static_cast<int>(ctlFar.cat)
         << ",\"ok\":" << (ctlFar.ok ? "true" : "false")
         << ",\"diffVsBil\":" << num(ctlFar.diffVsBil) << "},"
         << "\"noDepth\":{\"cat\":" << static_cast<int>(ctlNoDepth.cat)
         << ",\"ok\":" << (ctlNoDepth.ok ? "true" : "false")
         << ",\"diffVsBil\":" << num(ctlNoDepth.diffVsBil) << "},"
         << "\"border\":{\"cat\":" << static_cast<int>(ctlBorder.cat)
         << ",\"ok\":" << (ctlBorder.ok ? "true" : "false")
         << ",\"diffVsBil\":" << num(ctlBorder.diffVsBil) << "},"
         << "\"planeControls\":{"
         << "\"acceptSloped\":{\"cat\":" << static_cast<int>(pctlAccept.cat)
         << ",\"ok\":" << (pctlAccept.ok ? "true" : "false")
         << ",\"diffVsBil\":" << num(pctlAccept.diffVsBil)
         << ",\"diffVsCr\":" << num(pctlAccept.diffVsCr) << "},"
         << "\"tapInvalid\":{\"cat\":" << static_cast<int>(pctlInvalid.cat)
         << ",\"ok\":" << (pctlInvalid.ok ? "true" : "false")
         << ",\"diffVsBil\":" << num(pctlInvalid.diffVsBil) << "},"
         << "\"tapBadDepthNaN\":{\"cat\":" << static_cast<int>(pctlNaN.cat)
         << ",\"ok\":" << (pctlNaN.ok ? "true" : "false")
         << ",\"diffVsBil\":" << num(pctlNaN.diffVsBil) << "},"
         << "\"planeNear\":{\"cat\":" << static_cast<int>(pctlNear.cat)
         << ",\"ok\":" << (pctlNear.ok ? "true" : "false")
         << ",\"diffVsBil\":" << num(pctlNear.diffVsBil) << "},"
         << "\"planeFar\":{\"cat\":" << static_cast<int>(pctlFar.cat)
         << ",\"ok\":" << (pctlFar.ok ? "true" : "false")
         << ",\"diffVsBil\":" << num(pctlFar.diffVsBil) << "},"
         << "\"noDepth\":{\"cat\":" << static_cast<int>(pctlNoDepth.cat)
         << ",\"ok\":" << (pctlNoDepth.ok ? "true" : "false")
         << ",\"diffVsBil\":" << num(pctlNoDepth.diffVsBil) << "},"
         << "\"border\":{\"cat\":" << static_cast<int>(pctlBorder.cat)
         << ",\"ok\":" << (pctlBorder.ok ? "true" : "false")
         << ",\"diffVsBil\":" << num(pctlBorder.diffVsBil) << "},"
         << "\"uncertainDegenerate\":{\"cat\":" << static_cast<int>(pctlDegenerate.cat)
         << ",\"ok\":" << (pctlDegenerate.ok ? "true" : "false")
         << ",\"diffVsBil\":" << num(pctlDegenerate.diffVsBil) << "}}}";
    json << ",\"connectivity\":{\"maxHops\":" << kConnMaxHops
         << ",\"minNormalDot\":" << num(kConnMinNormalDot)
         << ",\"minSinTriangle\":" << num(kConnMinSinTriangle)
         << ",\"triangles\":" << fixtureAdjacency.usable.size()
         << ",\"usableTriangles\":" << static_cast<std::size_t>(
                std::count(fixtureAdjacency.usable.begin(), fixtureAdjacency.usable.end(), 1))
         << ",\"edgeGroups\":" << fixtureAdjacency.edgeGroups
         << ",\"manifoldSmoothEdges\":" << fixtureAdjacency.manifoldSmoothEdges
         << ",\"manifoldFoldedEdges\":" << fixtureAdjacency.manifoldFoldedEdges
         << ",\"boundaryEdges\":" << fixtureAdjacency.boundaryEdges
         << ",\"nonmanifoldEdges\":" << fixtureAdjacency.nonmanifoldEdges
         << ",\"minManifoldNormalDot\":" << num(fixtureAdjacency.minManifoldNormalDot)
         << ",\"csrDirectedEdges\":" << fixtureAdjacency.neighbours.size()
         << ",\"adjacencyBytes\":"
         << ((fixtureAdjacency.offsets.size() + fixtureAdjacency.neighbours.size()) * 4 +
             fixtureAdjacency.usable.size())
         << ",\"adjacencyTempApproxBytes\":" << (mesh.triangles.size() * (3 * 12 + 24))
         << ",\"idMapBytesBakeViews\":"
         << [&]() {
                std::size_t total = 0;
                for (const auto& pv : prepared) total += pv.rasterIds.size() * 4;
                return total;
            }()
         << "}"
         << ",\"connectivityControls\":{"
         << "\"acceptSame\":{\"cat\":" << static_cast<int>(cctlAcceptSame.cat)
         << ",\"ok\":" << (cctlAcceptSame.ok ? "true" : "false")
         << ",\"diffVsBil\":" << num(cctlAcceptSame.diffVsBil)
         << ",\"diffVsCr\":" << num(cctlAcceptSame.diffVsCr) << "},"
         << "\"acceptNeighbour\":{\"cat\":" << static_cast<int>(cctlAcceptNeighbour.cat)
         << ",\"ok\":" << (cctlAcceptNeighbour.ok ? "true" : "false")
         << ",\"diffVsBil\":" << num(cctlAcceptNeighbour.diffVsBil)
         << ",\"diffVsCr\":" << num(cctlAcceptNeighbour.diffVsCr) << "},"
         << "\"acceptTwoHop\":{\"cat\":" << static_cast<int>(cctlAcceptTwoHop.cat)
         << ",\"ok\":" << (cctlAcceptTwoHop.ok ? "true" : "false")
         << ",\"diffVsBil\":" << num(cctlAcceptTwoHop.diffVsBil)
         << ",\"diffVsCr\":" << num(cctlAcceptTwoHop.diffVsCr) << "},"
         << "\"rejectFolded\":{\"cat\":" << static_cast<int>(cctlRejectFolded.cat)
         << ",\"ok\":" << (cctlRejectFolded.ok ? "true" : "false")
         << ",\"diffVsBil\":" << num(cctlRejectFolded.diffVsBil) << "},"
         << "\"rejectDisconnected\":{\"cat\":" << static_cast<int>(cctlRejectDisconnected.cat)
         << ",\"ok\":" << (cctlRejectDisconnected.ok ? "true" : "false")
         << ",\"diffVsBil\":" << num(cctlRejectDisconnected.diffVsBil) << "},"
         << "\"rejectFarHop\":{\"cat\":" << static_cast<int>(cctlRejectFarHop.cat)
         << ",\"ok\":" << (cctlRejectFarHop.ok ? "true" : "false")
         << ",\"diffVsBil\":" << num(cctlRejectFarHop.diffVsBil) << "},"
         << "\"rejectInvalidId\":{\"cat\":" << static_cast<int>(cctlRejectInvalidId.cat)
         << ",\"ok\":" << (cctlRejectInvalidId.ok ? "true" : "false")
         << ",\"diffVsBil\":" << num(cctlRejectInvalidId.diffVsBil) << "},"
         << "\"rejectNoIdMap\":{\"cat\":" << static_cast<int>(cctlRejectNoId.cat)
         << ",\"ok\":" << (cctlRejectNoId.ok ? "true" : "false")
         << ",\"diffVsBil\":" << num(cctlRejectNoId.diffVsBil) << "},"
         << "\"rejectTapInvalid\":{\"cat\":" << static_cast<int>(cctlRejectTapInvalid.cat)
         << ",\"ok\":" << (cctlRejectTapInvalid.ok ? "true" : "false")
         << ",\"diffVsBil\":" << num(cctlRejectTapInvalid.diffVsBil) << "},"
         << "\"rejectBorder\":{\"cat\":" << static_cast<int>(cctlRejectBorder.cat)
         << ",\"ok\":" << (cctlRejectBorder.ok ? "true" : "false")
         << ",\"diffVsBil\":" << num(cctlRejectBorder.diffVsBil) << "},"
         << "\"rejectBadDepthNaN\":{\"cat\":" << static_cast<int>(cctlRejectBadDepthNaN.cat)
         << ",\"ok\":" << (cctlRejectBadDepthNaN.ok ? "true" : "false")
         << ",\"diffVsBil\":" << num(cctlRejectBadDepthNaN.diffVsBil) << "},"
         << "\"nonmanifoldAdjacencyEmpty\":" << (connNonmanifoldEmpty ? "true" : "false") << "}";
    json << "}\n";
    std::cout << json.str();
    return 0;
}
