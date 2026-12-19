// W74 pixel-convention probe (evaluation only, CPU).
//
// One source, two executables: the baseline links the production
// src/geometry/raster.cpp, the candidate links the generated integer-centre
// raster_candidate.cpp (tools/w74_make_candidate.py). The probe calls only
// the production arcmesh API, so the arm under test is exactly the linked
// rasteriser. All reference quantities come from the independent analytic
// caster in namespace `ind` below (own Brown-Conrady forward/inverse, own
// Moller-Trumbore traversal, closed-form plane cross-check); no reference
// image is ever produced by either raster arm.
//
// Usage: w74_probe --arm base|cand --config dev|prospective --work <dir> --out <json>
#include "colmap/model.h"
#include "geometry/bake.h"
#include "geometry/camera.h"
#include "geometry/marching_cubes.h"
#include "geometry/metrics.h"
#include "geometry/raster.h"
#include "geometry/texture.h"
#include "image/color.h"
#include "image/linear_image.h"
#include "image/pyramid.h"
#include "testkit/texture_scenes.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <vector>

namespace {

using arcmesh::Camera;
using arcmesh::LinearImage;
using arcmesh::Mesh;
using arcmesh::Pyramid;
using arcmesh::RenderedView;
using arcmesh::Texture;
using arcmesh::Vec3;

double dot3(const double a[3], const double b[3])
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
void cross3(const double a[3], const double b[3], double out[3])
{
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}
void sub3(const double a[3], const double b[3], double out[3])
{
    out[0] = a[0] - b[0];
    out[1] = a[1] - b[1];
    out[2] = a[2] - b[2];
}

// ---------------- independent analytic camera + ray caster -----------------
struct ICam {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    double fx = 1.0, fy = 1.0, cx = 0.0, cy = 0.0;
    double k1 = 0.0, k2 = 0.0, p1 = 0.0, p2 = 0.0, k3 = 0.0;
    bool distorted = false;
    double R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1}; // worldToCamera rotation, row-major
    double t[3] = {0, 0, 0};
};

ICam fromCamera(const Camera& c)
{
    ICam o;
    o.width = c.width;
    o.height = c.height;
    o.fx = c.intrinsics.fx;
    o.fy = c.intrinsics.fy;
    o.cx = c.intrinsics.cx;
    o.cy = c.intrinsics.cy;
    o.k1 = c.intrinsics.k1;
    o.k2 = c.intrinsics.k2;
    o.p1 = c.intrinsics.p1;
    o.p2 = c.intrinsics.p2;
    o.k3 = c.intrinsics.k3;
    o.distorted = c.intrinsics.model == arcmesh::CameraModel::radialTangential;
    for (int i = 0; i < 9; ++i) {
        o.R[i] = c.worldToCamera.rotation.m[i];
    }
    o.t[0] = c.worldToCamera.translation.x;
    o.t[1] = c.worldToCamera.translation.y;
    o.t[2] = c.worldToCamera.translation.z;
    return o;
}

void centreOf(const ICam& c, double out[3])
{
    // C = -R^T t
    for (int i = 0; i < 3; ++i) {
        out[i] = -(c.R[i] * c.t[0] + c.R[3 + i] * c.t[1] + c.R[6 + i] * c.t[2]);
    }
}

// World direction of the camera-space ray (nx, ny, 1): d = R^T (nx, ny, 1).
void dirOf(const ICam& c, double nx, double ny, double out[3])
{
    const double dc[3] = {nx, ny, 1.0};
    for (int i = 0; i < 3; ++i) {
        out[i] = c.R[i] * dc[0] + c.R[3 + i] * dc[1] + c.R[6 + i] * dc[2];
    }
}

void distortFwd(const ICam& c, double x, double y, double& xd, double& yd)
{
    if (!c.distorted) {
        xd = x;
        yd = y;
        return;
    }
    const double r2 = x * x + y * y;
    const double radial = 1.0 + c.k1 * r2 + c.k2 * r2 * r2 + c.k3 * r2 * r2 * r2;
    xd = x * radial + 2.0 * c.p1 * x * y + c.p2 * (r2 + 2.0 * x * x);
    yd = y * radial + c.p1 * (r2 + 2.0 * y * y) + 2.0 * c.p2 * x * y;
}

// Newton inversion with the analytic distorsion Jacobian (re-derived here;
// convergence gates mirror the production tolerances: step < 1e-14 within
// 60 iterations and final residual <= 1e-10 in normalised units).
bool undistortInd(const ICam& c, double xd, double yd, double& x, double& y)
{
    x = xd;
    y = yd;
    if (!c.distorted) {
        return std::isfinite(x) && std::isfinite(y);
    }
    bool converged = false;
    for (int it = 0; it < 60; ++it) {
        const double r2 = x * x + y * y;
        const double radial = 1.0 + c.k1 * r2 + c.k2 * r2 * r2 + c.k3 * r2 * r2 * r2;
        const double dRadial = c.k1 + 2.0 * c.k2 * r2 + 3.0 * c.k3 * r2 * r2;
        const double fx = x * radial + 2.0 * c.p1 * x * y + c.p2 * (r2 + 2.0 * x * x);
        const double fy = y * radial + c.p1 * (r2 + 2.0 * y * y) + 2.0 * c.p2 * x * y;
        const double j00 = radial + x * (2.0 * x * dRadial) + 2.0 * c.p1 * y + 6.0 * c.p2 * x;
        const double j01 = x * (2.0 * y * dRadial) + 2.0 * c.p1 * x + 2.0 * c.p2 * y;
        const double j10 = y * (2.0 * x * dRadial) + 2.0 * c.p1 * x + 2.0 * c.p2 * y;
        const double j11 = radial + y * (2.0 * y * dRadial) + 6.0 * c.p1 * y + 2.0 * c.p2 * x;
        const double rx = fx - xd;
        const double ry = fy - yd;
        const double det = j00 * j11 - j01 * j10;
        if (!std::isfinite(det) || std::fabs(det) < 1e-15) {
            return false;
        }
        const double sx = (rx * j11 - ry * j01) / det;
        const double sy = (ry * j00 - rx * j10) / det;
        x -= sx;
        y -= sy;
        if (!std::isfinite(x) || !std::isfinite(y)) {
            return false;
        }
        if (std::fabs(sx) + std::fabs(sy) < 1e-14) {
            converged = true;
            break;
        }
    }
    if (!converged) {
        return false;
    }
    double fx = 0.0, fy = 0.0;
    distortFwd(c, x, y, fx, fy);
    return std::fabs(fx - xd) + std::fabs(fy - yd) <= 1e-10;
}

struct RayHit {
    bool hit = false;
    bool rayValid = false;
    double depth = 0.0;      // camera-z (ray parameter s)
    double world[3] = {0, 0, 0};
    double bary[3] = {0, 0, 0};
    std::size_t tri = 0;
    double undistortResidual = 0.0;
};

// Nearest Moller-Trumbore hit of the ray through image coordinate (px, py).
// Pure traversal: no screen-space edges, no perspective interpolation.
RayHit castRay(const ICam& cam, double px, double py, const Mesh& mesh)
{
    RayHit best;
    const double dxd = (px - cam.cx) / cam.fx;
    const double dyd = (py - cam.cy) / cam.fy;
    double nx = dxd, ny = dyd;
    if (!undistortInd(cam, dxd, dyd, nx, ny)) {
        return best;
    }
    best.rayValid = true;
    double fx = 0.0, fy = 0.0;
    distortFwd(cam, nx, ny, fx, fy);
    best.undistortResidual = std::fabs(fx - dxd) + std::fabs(fy - dyd);
    double origin[3] = {0, 0, 0};
    double dir[3] = {0, 0, 0};
    centreOf(cam, origin);
    dirOf(cam, nx, ny, dir);
    double bestS = std::numeric_limits<double>::infinity();
    for (std::size_t ti = 0; ti < mesh.triangles.size(); ++ti) {
        double v0[3], v1[3], v2[3];
        for (int cIdx = 0; cIdx < 3; ++cIdx) {
            const Vec3& p = mesh.vertices[mesh.triangles[ti][cIdx]].position;
            double* dst = cIdx == 0 ? v0 : (cIdx == 1 ? v1 : v2);
            dst[0] = p.x;
            dst[1] = p.y;
            dst[2] = p.z;
        }
        double e1[3], e2[3], pvec[3], tvec[3], qvec[3];
        sub3(v1, v0, e1);
        sub3(v2, v0, e2);
        cross3(dir, e2, pvec);
        const double det = dot3(e1, pvec);
        if (std::fabs(det) < 1e-14) {
            continue;
        }
        const double invDet = 1.0 / det;
        sub3(origin, v0, tvec);
        const double u = dot3(tvec, pvec) * invDet;
        if (u < -1e-12 || u > 1.0 + 1e-12) {
            continue;
        }
        cross3(tvec, e1, qvec);
        const double v = dot3(dir, qvec) * invDet;
        if (v < -1e-12 || u + v > 1.0 + 1e-12) {
            continue;
        }
        const double s = dot3(e2, qvec) * invDet;
        if (!(s > 1e-6) || !(s < bestS)) {
            continue;
        }
        bestS = s;
        best.hit = true;
        best.depth = s;
        best.tri = ti;
        best.bary[0] = 1.0 - u - v;
        best.bary[1] = u;
        best.bary[2] = v;
        for (int i = 0; i < 3; ++i) {
            best.world[i] = origin[i] + dir[i] * s;
        }
    }
    return best;
}

// Closed-form s for the plane z = 4 + 0.5 x (world), used as a caster
// self-check on the slanted-plane scene (identity pose cameras).
double planeZ4HalfXClosedForm(const ICam& cam, double px, double py)
{
    const double dxd = (px - cam.cx) / cam.fx;
    const double dyd = (py - cam.cy) / cam.fy;
    double nx = dxd, ny = dyd;
    if (!undistortInd(cam, dxd, dyd, nx, ny)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    double origin[3] = {0, 0, 0};
    double dir[3] = {0, 0, 0};
    centreOf(cam, origin);
    dirOf(cam, nx, ny, dir);
    const double denom = dir[2] - 0.5 * dir[0];
    if (std::fabs(denom) < 1e-15) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return (4.0 + 0.5 * origin[0] - origin[2]) / denom;
}

// ---------------- probe-local textures / helpers ---------------------------
// Ramp texture identical in construction to tests/geometry/raster_tests.cpp:
// texel (i, j) holds ((i+0.5)/n, (j+0.5)/n, 0), so bilinear sampling
// reproduces the interpolated UV and the rendered colour decodes to UV.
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

// Per-mesh-triangle corner UVs resolved through the layout (same matching
// rule as the rasteriser's bindUvs, reimplemented for the analytic oracle).
std::vector<std::array<double, 6>> uvsByMeshTriangle(const Mesh& mesh,
                                                      const arcmesh::AtlasLayout& layout)
{
    std::vector<std::array<double, 6>> out(mesh.triangles.size(), {0, 0, 0, 0, 0, 0});
    std::vector<char> done(mesh.triangles.size(), 0);
    for (std::size_t slot = 0; slot < layout.triangles.size(); ++slot) {
        if (slot >= layout.chartTriangles.size()) {
            continue;
        }
        const std::uint32_t source = layout.chartTriangles[slot];
        if (source >= mesh.triangles.size() || done[source]) {
            continue;
        }
        const auto& atlasTri = layout.triangles[slot];
        const auto& srcTri = mesh.triangles[source];
        bool matched[3] = {false, false, false};
        bool complete = true;
        std::array<double, 6> uvs{};
        for (int corner = 0; corner < 3 && complete; ++corner) {
            if (atlasTri[corner] >= layout.vertices.size()) {
                complete = false;
                break;
            }
            const std::uint32_t vertex = layout.vertices[atlasTri[corner]].sourceVertex;
            std::size_t target = 3;
            for (int cand = 0; cand < 3; ++cand) {
                if (!matched[cand] && srcTri[cand] == vertex) {
                    target = static_cast<std::size_t>(cand);
                    break;
                }
            }
            if (target == 3) {
                complete = false;
                break;
            }
            matched[target] = true;
            uvs[target * 2] = layout.vertices[atlasTri[corner]].uv.u;
            uvs[target * 2 + 1] = layout.vertices[atlasTri[corner]].uv.v;
        }
        if (complete) {
            out[source] = uvs;
            done[source] = 1;
        }
    }
    return out;
}

struct SceneStats {
    long long nPixels = 0;
    long long nAnalytic = 0;
    long long nRender = 0;
    long long nBoth = 0;
    long long nArmOnly = 0;
    long long nAnalyticOnly = 0;
    double depthErrSum = 0.0;
    double depthErrMaxRel = 0.0;
    double uvErrSum = 0.0;
    double uvErrMax = 0.0;
    long long uvInteriorN = 0;
    double worldErrSum = 0.0;
    double worldErrMax = 0.0;
    double undistortResidMax = 0.0;
    double planeSelfCheckMax = 0.0; // slanted-plane scenes only
};

// Compare an arm render (textured ramp or untextured) against the analytic
// integer-centre caster. armOffset is the arm's camera-space ray offset
// (+0.5 production, 0 candidate) used only to reconstruct the arm ray's
// surface point for the world-error measure; the analytic reference itself
// is always at integer centres.
SceneStats compareRender(const Mesh& mesh, const arcmesh::AtlasLayout* layout,
                         const RenderedView& view, const Camera& camera,
                         bool rampUv, double armOffset, bool planeSelfCheck)
{
    SceneStats st;
    const ICam ic = fromCamera(camera);
    const auto triUv = (layout != nullptr) ? uvsByMeshTriangle(mesh, *layout)
                                           : std::vector<std::array<double, 6>>{};
    st.nPixels = static_cast<long long>(view.width) * view.height;
    for (std::uint32_t y = 0; y < view.height; ++y) {
        for (std::uint32_t x = 0; x < view.width; ++x) {
            const std::size_t idx = static_cast<std::size_t>(y) * view.width + x;
            const RayHit ah = castRay(ic, static_cast<double>(x), static_cast<double>(y), mesh);
            st.undistortResidMax = std::max(st.undistortResidMax, ah.undistortResidual);
            const bool analyticHit = ah.hit;
            const bool renderHit = view.coverage[idx] != 0;
            st.nAnalytic += analyticHit ? 1 : 0;
            st.nRender += renderHit ? 1 : 0;
            if (planeSelfCheck && analyticHit) {
                const double closed = planeZ4HalfXClosedForm(
                    ic, static_cast<double>(x), static_cast<double>(y));
                if (std::isfinite(closed)) {
                    st.planeSelfCheckMax =
                        std::max(st.planeSelfCheckMax, std::fabs(closed - ah.depth));
                }
            }
            if (analyticHit && renderHit) {
                ++st.nBoth;
                const double dErr = std::fabs(view.depth[idx] - ah.depth);
                st.depthErrSum += dErr;
                const double dRel = ah.depth > 0.0 ? dErr / ah.depth : dErr;
                st.depthErrMaxRel = std::max(st.depthErrMaxRel, dRel);
                if (rampUv && ah.tri < triUv.size()) {
                    const auto& uvs = triUv[ah.tri];
                    const double au = ah.bary[0] * uvs[0] + ah.bary[1] * uvs[2] + ah.bary[2] * uvs[4];
                    const double av = ah.bary[0] * uvs[1] + ah.bary[1] * uvs[3] + ah.bary[2] * uvs[5];
                    // Interior only (preregistered): barycentric margin >= 0.02
                    // and analytic UV inside [0.01, 0.99], so atlas-edge texel
                    // clamping at silhouettes cannot dominate the UV gate.
                    const double bmin = std::min({ah.bary[0], ah.bary[1], ah.bary[2]});
                    if (bmin >= 0.02 && au >= 0.01 && au <= 0.99 && av >= 0.01 && av <= 0.99) {
                        const double e0 = std::fabs(static_cast<double>(view.rgb[idx * 3 + 0]) - au);
                        const double e1 = std::fabs(static_cast<double>(view.rgb[idx * 3 + 1]) - av);
                        st.uvErrSum += e0 + e1;
                        st.uvErrMax = std::max(st.uvErrMax, std::max(e0, e1));
                        ++st.uvInteriorN;
                    }
                }
                // World point the arm ray actually sampled: the same
                // independent caster queried at the arm centre.
                const RayHit armHit = castRay(
                    ic, static_cast<double>(x) + armOffset, static_cast<double>(y) + armOffset, mesh);
                if (armHit.hit) {
                    double d2 = 0.0;
                    for (int i = 0; i < 3; ++i) {
                        const double d = armHit.world[i] - ah.world[i];
                        d2 += d * d;
                    }
                    const double wErr = std::sqrt(d2);
                    st.worldErrSum += wErr;
                    st.worldErrMax = std::max(st.worldErrMax, wErr);
                }
            } else if (renderHit) {
                ++st.nArmOnly;
            } else if (analyticHit) {
                ++st.nAnalyticOnly;
            }
        }
    }
    return st;
}

Camera makeCam(std::uint64_t id, std::uint32_t w, std::uint32_t h, double fx, double fy,
               double cx, double cy)
{
    Camera c;
    c.id = id;
    c.width = w;
    c.height = h;
    c.intrinsics.model = arcmesh::CameraModel::pinhole;
    c.intrinsics.fx = fx;
    c.intrinsics.fy = fy;
    c.intrinsics.cx = cx;
    c.intrinsics.cy = cy;
    return c;
}

Mesh tiltedPlane()
{
    // z = 4 + x/2 over x in [-2, 2], y in [-1, 1] (raster_tests rig shape).
    return arcmesh::testkit::quadMesh({-2.0, -1.0, 3.0}, {2.0, -1.0, 5.0}, {2.0, 1.0, 5.0},
                                      {-2.0, 1.0, 3.0}, arcmesh::normalized(Vec3{0.5, 0.0, -1.0}));
}

Mesh bigTiltedPlane()
{
    // z = 5 + x/2 over x in [-3, 3], y in [-2, 2].
    return arcmesh::testkit::quadMesh({-3.0, -2.0, 3.5}, {3.0, -2.0, 6.5}, {3.0, 2.0, 6.5},
                                      {-3.0, 2.0, 3.5}, arcmesh::normalized(Vec3{0.5, 0.0, -1.0}));
}

// Camera at eye looking at target, production rig frame convention
// (rows right/down/forward), computed with plain vector math.
Camera lookAtCam(std::uint64_t id, std::uint32_t w, std::uint32_t h, double fx, double fy,
                 double cx, double cy, const Vec3& eye, const Vec3& target)
{
    Camera c = makeCam(id, w, h, fx, fy, cx, cy);
    Vec3 fwd = target - eye;
    const double len = arcmesh::norm(fwd);
    fwd = fwd / len;
    Vec3 up{0.0, 1.0, 0.0};
    Vec3 right = arcmesh::cross(fwd, up);
    if (arcmesh::norm(right) < 1e-6) {
        right = arcmesh::cross(fwd, Vec3{1.0, 0.0, 0.0});
    }
    right = arcmesh::normalized(right);
    const Vec3 down = arcmesh::cross(fwd, right);
    c.worldToCamera.rotation = arcmesh::Mat3{{right.x, right.y, right.z, down.x, down.y, down.z,
                                              fwd.x, fwd.y, fwd.z}};
    c.worldToCamera.translation = -(c.worldToCamera.rotation * eye);
    return c;
}

// ---------------- albedo patterns (world-space truth) ----------------------
std::uint64_t splitmix64(std::uint64_t z)
{
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

void albedoAt(int pattern, double freq, const double w[3], double out[3])
{
    const double pi = 3.14159265358979323846;
    if (pattern == 0) { // smooth
        out[0] = 0.55 + 0.30 * std::sin(2.1 * w[0] + 1.3) * std::cos(1.7 * w[2] - 0.4);
        out[1] = 0.50 + 0.32 * std::sin(1.9 * w[1] - 0.7) * std::cos(2.3 * w[0] + 0.9);
        out[2] = 0.52 + 0.30 * std::sin(1.5 * w[2] + 2.0) * std::cos(2.0 * w[1] + 0.2);
    } else { // fine: smooth pedestal + world-cell hash + checker edge energy
        const double smooth[3] = {0.5 + 0.15 * std::sin(2.0 * w[0] + 0.5),
                                  0.5 + 0.15 * std::cos(2.0 * w[1] - 0.3),
                                  0.5 + 0.15 * std::sin(2.0 * w[2] + 1.0)};
        const std::int64_t cell[3] = {static_cast<std::int64_t>(std::floor(w[0] * freq)),
                                      static_cast<std::int64_t>(std::floor(w[1] * freq)),
                                      static_cast<std::int64_t>(std::floor(w[2] * freq))};
        std::uint64_t h = 0x573733C1D2B981ULL;
        for (int i = 0; i < 3; ++i) {
            h ^= splitmix64(static_cast<std::uint64_t>(cell[i]) + 0x9E3779B97F4A7C15ULL * static_cast<std::uint64_t>(i + 1));
        }
        const double checker = ((cell[0] + cell[1]) & 1) != 0 ? 0.18 : -0.18;
        for (int ch = 0; ch < 3; ++ch) {
            const std::uint64_t hc = splitmix64(h ^ (0x9E3779B9ULL * static_cast<std::uint64_t>(ch + 1)));
            const double hashed = 0.12 + 0.76 * static_cast<double>(hc >> 11) * (1.0 / 9007199254740992.0);
            const double v = (ch == 0 ? smooth[0] : (ch == 1 ? smooth[1] : smooth[2])) * 0.45
                             + hashed * 0.55 + checker * (ch == 1 ? 0.5 : 0.25);
            out[ch] = v < 0.02 ? 0.02 : (v > 0.98 ? 0.98 : v);
        }
    }
    (void)pi;
}

// Analytic truth image + depth map at integer pixel centres for one camera.
void analyticView(const Camera& camera, const Mesh& mesh, int pattern, double freq,
                  LinearImage& image, std::vector<arcmesh::SweepPixel>& depthMap)
{
    const ICam ic = fromCamera(camera);
    image.width = camera.width;
    image.height = camera.height;
    image.rgba.assign(image.pixelCount() * 4, 0.0f);
    depthMap.assign(image.pixelCount(), {});
    for (std::uint32_t y = 0; y < camera.height; ++y) {
        for (std::uint32_t x = 0; x < camera.width; ++x) {
            const RayHit h = castRay(ic, static_cast<double>(x), static_cast<double>(y), mesh);
            const std::size_t idx = static_cast<std::size_t>(y) * camera.width + x;
            if (!h.hit) {
                continue;
            }
            double alb[3] = {0, 0, 0};
            albedoAt(pattern, freq, h.world, alb);
            float* px = &image.rgba[idx * 4];
            px[0] = static_cast<float>(alb[0]);
            px[1] = static_cast<float>(alb[1]);
            px[2] = static_cast<float>(alb[2]);
            px[3] = 1.0f;
            depthMap[idx].valid = true;
            depthMap[idx].depth = static_cast<decltype(depthMap[idx].depth)>(h.depth);
            depthMap[idx].inverseDepth =
                static_cast<decltype(depthMap[idx].inverseDepth)>(h.depth > 0.0 ? 1.0 / h.depth : 0.0);
        }
    }
}

// Raster depth map exactly as production View::finalise builds it
// (surface_stage.cpp): renderUntextured depth -> SweepPixel per pixel.
std::vector<arcmesh::SweepPixel> rasterDepthMap(const Mesh& mesh, const Camera& camera)
{
    const RenderedView depth = arcmesh::renderUntextured(mesh, camera);
    std::vector<arcmesh::SweepPixel> map(depth.depth.size(), {});
    for (std::size_t i = 0; i < map.size(); ++i) {
        map[i].valid = depth.coverage[i] != 0;
        map[i].depth = static_cast<decltype(map[i].depth)>(depth.depth[i]);
        map[i].inverseDepth =
            static_cast<decltype(map[i].inverseDepth)>(depth.depth[i] > 0.0 ? 1.0 / depth.depth[i] : 0.0);
    }
    return map;
}

void forceAlphaOne(LinearImage& image)
{
    // Mirrors testkit::prepareSyntheticViews: bake reads rgb only.
    for (std::size_t i = 0; i < image.pixelCount(); ++i) {
        image.rgba[i * 4 + 3] = 1.0f;
    }
}

struct HeldStats {
    long long nTruth = 0;
    long long nRender = 0;
    long long nBoth = 0;
    long long holesRenderOnly = 0;
    long long holesTruthOnly = 0;
    double maeRgb = 0.0;
    double maeLum = 0.0;
    double psnrLumDb = 0.0;
    double ssimLum = 0.0;
    double sqSum = 0.0;
    double absSum = 0.0;
};

double lumOf(const float* rgb)
{
    return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
}
double encLumOf(const float* rgb)
{
    const double lin = std::min(1.0, std::max(0.0, lumOf(rgb)));
    return static_cast<double>(arcmesh::linearToSrgb(static_cast<float>(lin)));
}

// Masked held-out comparison replicating metrics.cpp conventions
// (sRGB-encoded luminance, global single-window SSIM, PSNR cap 100).
HeldStats heldCompare(const RenderedView& render, const LinearImage& truth)
{
    HeldStats st;
    double sq = 0.0, ab = 0.0, sr = 0.0, stSum = 0.0, srr = 0.0, stt = 0.0, spr = 0.0;
    double rgbAbs = 0.0;
    const std::size_t n = truth.pixelCount();
    for (std::size_t i = 0; i < n; ++i) {
        const bool truthCov = truth.rgba[i * 4 + 3] > 0.5f;
        const bool renderCov = render.coverage[i] != 0;
        st.nTruth += truthCov ? 1 : 0;
        st.nRender += renderCov ? 1 : 0;
        if (truthCov && !renderCov) {
            ++st.holesTruthOnly;
        } else if (renderCov && !truthCov) {
            ++st.holesRenderOnly;
        }
        if (!truthCov || !renderCov) {
            continue;
        }
        ++st.nBoth;
        const float* rp = &render.rgb[i * 3];
        const float* tp = &truth.rgba[i * 4];
        for (int ch = 0; ch < 3; ++ch) {
            rgbAbs += std::fabs(static_cast<double>(rp[ch]) - static_cast<double>(tp[ch]));
        }
        const double x = encLumOf(rp);
        const double y = encLumOf(tp);
        const double d = x - y;
        sq += d * d;
        ab += std::fabs(d);
        sr += x;
        stSum += y;
        srr += x * x;
        stt += y * y;
        spr += x * y;
    }
    st.sqSum = sq;
    st.absSum = ab;
    if (st.nBoth > 0) {
        st.maeRgb = rgbAbs / (3.0 * static_cast<double>(st.nBoth));
        st.maeLum = ab / static_cast<double>(st.nBoth);
        const double mse = sq / static_cast<double>(st.nBoth);
        st.psnrLumDb = mse > 0.0 ? std::min(100.0, 10.0 * std::log10(1.0 / mse)) : 100.0;
        const double cnt = static_cast<double>(st.nBoth);
        const double mr = sr / cnt, mt = stSum / cnt;
        const double vr = std::max(0.0, srr / cnt - mr * mr);
        const double vt = std::max(0.0, stt / cnt - mt * mt);
        const double cov = spr / cnt - mr * mt;
        constexpr double c1 = 0.01 * 0.01;
        constexpr double c2 = 0.03 * 0.03;
        const double num = (2.0 * mr * mt + c1) * (2.0 * cov + c2);
        // metrics.cpp maskedSsim denominator:
        // (meanR^2 + meanT^2 + C1) * (varR + varT + C2).
        const double den = (mr * mr + mt * mt + c1) * (vr + vt + c2);
        st.ssimLum = den > 0.0 ? num / den : 1.0;
    }
    return st;
}

// Per-pixel dump for matched-mask scoring by the evaluator:
// uint32le W, uint32le H, float32le rgb (W*H*3 or W*H*4 for truth RGBA),
// uint8 coverage/alpha (W*H). Written under the probe work dir.
bool dumpImage(const std::string& path, std::uint32_t w, std::uint32_t h,
               const float* rgb, std::size_t channels, const std::uint8_t* cov)
{
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        return false;
    }
    const std::uint32_t wh[2] = {w, h};
    out.write(reinterpret_cast<const char*>(wh), sizeof(wh));
    out.write(reinterpret_cast<const char*>(rgb),
              static_cast<std::streamsize>(static_cast<std::size_t>(w) * h * channels * sizeof(float)));
    if (cov != nullptr) {
        out.write(reinterpret_cast<const char*>(cov), static_cast<std::streamsize>(static_cast<std::size_t>(w) * h));
    }
    return static_cast<bool>(out);
}

std::uint64_t fnvBytes(const void* data, std::size_t bytes)
{
    const auto* p = static_cast<const unsigned char*>(data);
    std::uint64_t h = 1469598103934665603ULL;
    for (std::size_t i = 0; i < bytes; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

// ---------------- JSON writer (deterministic key order) --------------------
struct Json {
    std::string s;
    void raw(const char* t) { s += t; }
    void key(const char* k)
    {
        if (!s.empty() && s.back() != '{' && s.back() != '[' && s.back() != ',') {
            s += ',';
        }
        s += '"';
        s += k;
        s += "\":";
    }
    void num(const char* k, double v)
    {
        key(k);
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.17g", v);
        s += buf;
    }
    void numRaw(const char* k, const std::string& v)
    {
        key(k);
        s += v;
    }
    void integer(const char* k, long long v)
    {
        key(k);
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%lld", v);
        s += buf;
    }
    void boolean(const char* k, bool v)
    {
        key(k);
        s += v ? "true" : "false";
    }
    void str(const char* k, const std::string& v)
    {
        key(k);
        s += '"';
        for (char ch : v) {
            if (ch == '"' || ch == '\\') {
                s += '\\';
            }
            s += ch;
        }
        s += '"';
    }
    void beginObj(const char* k)
    {
        key(k);
        s += '{';
    }
    void endObj() { s += '}'; }
    void beginArr(const char* k)
    {
        key(k);
        s += '[';
    }
    void endArr() { s += ']' ; }
    void nextElem() { s += ','; }
};

void putStats(Json& j, const char* prefix, const SceneStats& st)
{
    char buf[128];
    auto k = [&](const char* name) {
        std::snprintf(buf, sizeof(buf), "%s_%s", prefix, name);
        return std::string(buf);
    };
    j.integer(k("nPixels").c_str(), st.nPixels);
    j.integer(k("nAnalytic").c_str(), st.nAnalytic);
    j.integer(k("nRender").c_str(), st.nRender);
    j.integer(k("nBoth").c_str(), st.nBoth);
    j.integer(k("nArmOnly").c_str(), st.nArmOnly);
    j.integer(k("nAnalyticOnly").c_str(), st.nAnalyticOnly);
    j.num(k("depthMAE").c_str(), st.nBoth > 0 ? st.depthErrSum / st.nBoth : 0.0);
    j.num(k("depthMaxRel").c_str(), st.depthErrMaxRel);
    j.num(k("uvMAE").c_str(), st.uvInteriorN > 0 ? st.uvErrSum / (2.0 * static_cast<double>(st.uvInteriorN)) : 0.0);
    j.integer(k("uvInteriorN").c_str(), st.uvInteriorN);
    j.num(k("uvMax").c_str(), st.uvErrMax);
    j.num(k("worldMAE").c_str(), st.nBoth > 0 ? st.worldErrSum / st.nBoth : 0.0);
    j.num(k("worldMax").c_str(), st.worldErrMax);
    j.num(k("undistortResidMax").c_str(), st.undistortResidMax);
    j.num(k("planeSelfCheckMax").c_str(), st.planeSelfCheckMax);
}

void putHeld(Json& j, const char* prefix, const HeldStats& st)
{
    char buf[128];
    auto k = [&](const char* name) {
        std::snprintf(buf, sizeof(buf), "%s_%s", prefix, name);
        return std::string(buf);
    };
    j.integer(k("nTruth").c_str(), st.nTruth);
    j.integer(k("nRender").c_str(), st.nRender);
    j.integer(k("nBoth").c_str(), st.nBoth);
    j.integer(k("holesRenderOnly").c_str(), st.holesRenderOnly);
    j.integer(k("holesTruthOnly").c_str(), st.holesTruthOnly);
    j.num(k("maeRgb").c_str(), st.maeRgb);
    j.num(k("maeLum").c_str(), st.maeLum);
    j.num(k("psnrLumDb").c_str(), st.psnrLumDb);
    j.num(k("ssimLum").c_str(), st.ssimLum);
}

// ---------------- configuration --------------------------------------------
struct Config {
    std::string name;
    // S1 slanted pinhole
    std::uint32_t s1w = 64, s1h = 64;
    double s1fx = 24.0, s1fy = 24.0, s1cx = 31.5, s1cy = 31.5;
    // S2 nonsquare off-axis
    std::uint32_t s2w = 96, s2h = 64;
    double s2fx = 61.25, s2fy = 43.5, s2cx = 40.75, s2cy = 20.5;
    // S7 bake/heldout
    std::uint32_t bw = 96, bh = 96;
    double bf = 70.0, hf = 85.0;
    double fineFreq = 18.0;
    // COLMAP roundtrip
    double colF = 412.75, colK1 = 0.0235, colK2 = -0.0041;
};

Config makeConfig(const std::string& name)
{
    Config c;
    c.name = name;
    if (name == "dev") {
        c.s1w = 48; c.s1h = 48; c.s1fx = 11.0; c.s1fy = 11.0; c.s1cx = 24.0; c.s1cy = 24.0;
        c.s2w = 80; c.s2h = 56; c.s2fx = 50.0; c.s2fy = 39.0; c.s2cx = 33.0; c.s2cy = 25.0;
        c.bw = 80; c.bh = 80; c.bf = 55.0; c.hf = 66.0; c.fineFreq = 14.0;
        c.colF = 300.0; c.colK1 = -0.05; c.colK2 = 0.01;
    }
    return c;
}

// Quaternion (qw,qx,qy,qz) from a rotation matrix (own conversion).
void quatFromR(const double R[9], double q[4])
{
    const double tr = R[0] + R[4] + R[8];
    if (tr > 0.0) {
        const double s = std::sqrt(tr + 1.0) * 2.0;
        q[0] = 0.25 * s;
        q[1] = (R[7] - R[5]) / s;
        q[2] = (R[2] - R[6]) / s;
        q[3] = (R[3] - R[1]) / s;
    } else if (R[0] > R[4] && R[0] > R[8]) {
        const double s = std::sqrt(1.0 + R[0] - R[4] - R[8]) * 2.0;
        q[0] = (R[7] - R[5]) / s;
        q[1] = 0.25 * s;
        q[2] = (R[1] + R[3]) / s;
        q[3] = (R[2] + R[6]) / s;
    } else if (R[4] > R[8]) {
        const double s = std::sqrt(1.0 + R[4] - R[0] - R[8]) * 2.0;
        q[0] = (R[2] - R[6]) / s;
        q[1] = (R[1] + R[3]) / s;
        q[2] = 0.25 * s;
        q[3] = (R[5] + R[7]) / s;
    } else {
        const double s = std::sqrt(1.0 + R[8] - R[0] - R[4]) * 2.0;
        q[0] = (R[3] - R[1]) / s;
        q[1] = (R[2] + R[6]) / s;
        q[2] = (R[5] + R[7]) / s;
        q[3] = 0.25 * s;
    }
    const double n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    for (int i = 0; i < 4; ++i) {
        q[i] /= n;
    }
}

} // namespace

int main(int argc, char** argv)
{
    std::string arm = "base";
    std::string configName = "prospective";
    std::string workDir;
    std::string outPath;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* flag) -> std::string {
            if (a == flag && i + 1 < argc) {
                return argv[++i];
            }
            return "";
        };
        if (!next("--arm").empty()) { arm = argv[i]; }
        else if (!next("--config").empty()) { configName = argv[i]; }
        else if (!next("--work").empty()) { workDir = argv[i]; }
        else if (!next("--out").empty()) { outPath = argv[i]; }
    }
    if (workDir.empty() || outPath.empty()) {
        std::cerr << "usage: --arm base|cand --config dev|prospective --work DIR --out FILE\n";
        return 2;
    }
    const double armOffset = (arm == "cand") ? 0.0 : 0.5;
    const Config cfg = makeConfig(configName);
    Json j;
    j.raw("{");
    j.str("arm", arm);
    j.str("config", configName);
    j.num("armOffset", armOffset);

    // ---- S1 slanted pinhole, textured ramp + untextured ----
    {
        const Mesh mesh = tiltedPlane();
        const auto layout = arcmesh::testkit::planarAtlas(mesh, 128);
        const Texture ramp = rampTexture(128);
        const Camera cam = makeCam(1, cfg.s1w, cfg.s1h, cfg.s1fx, cfg.s1fy, cfg.s1cx, cfg.s1cy);
        const RenderedView tex = arcmesh::renderTextured(mesh, layout, ramp, cam);
        const SceneStats st = compareRender(mesh, &layout, tex, cam, true, armOffset, true);
        j.beginObj("scene_s1_slanted_pinhole");
        putStats(j, "tex", st);
        j.endObj();
        const RenderedView unt = arcmesh::renderUntextured(mesh, cam);
        const SceneStats su = compareRender(mesh, nullptr, unt, cam, false, armOffset, true);
        j.beginObj("scene_s1_untextured");
        putStats(j, "unt", su);
        j.endObj();
    }
    // ---- S2 non-square off-axis ----
    {
        const Mesh mesh = tiltedPlane();
        const auto layout = arcmesh::testkit::planarAtlas(mesh, 128);
        const Texture ramp = rampTexture(128);
        const Camera cam = makeCam(1, cfg.s2w, cfg.s2h, cfg.s2fx, cfg.s2fy, cfg.s2cx, cfg.s2cy);
        const RenderedView tex = arcmesh::renderTextured(mesh, layout, ramp, cam);
        const SceneStats st = compareRender(mesh, &layout, tex, cam, true, armOffset, true);
        j.beginObj("scene_s2_nonsquare_offaxis");
        putStats(j, "tex", st);
        j.endObj();
    }
    // ---- S3 resized (production scaledIntrinsics) ----
    {
        const Mesh mesh = tiltedPlane();
        const auto layout = arcmesh::testkit::planarAtlas(mesh, 128);
        const Texture ramp = rampTexture(128);
        const Camera base = makeCam(1, cfg.s1w, cfg.s1h, cfg.s1fx, cfg.s1fy, cfg.s1cx, cfg.s1cy);
        for (const double scale : {0.5, 2.0}) {
            Camera cam = base;
            cam.intrinsics = arcmesh::scaledIntrinsics(base.intrinsics, scale);
            cam.width = static_cast<std::uint32_t>(std::lround(base.width * scale));
            cam.height = static_cast<std::uint32_t>(std::lround(base.height * scale));
            const RenderedView tex = arcmesh::renderTextured(mesh, layout, ramp, cam);
            const SceneStats st = compareRender(mesh, &layout, tex, cam, true, armOffset, true);
            char key[64];
            std::snprintf(key, sizeof(key), scale < 1.0 ? "scene_s3_resized_half" : "scene_s3_resized_double");
            j.beginObj(key);
            putStats(j, "tex", st);
            j.endObj();
        }
    }
    // ---- S4 distorted (+ zero-coefficient control) ----
    {
        const Mesh mesh = tiltedPlane();
        const auto layout = arcmesh::testkit::planarAtlas(mesh, 128);
        const Texture ramp = rampTexture(128);
        Camera cam = makeCam(1, cfg.s1w, cfg.s1h, cfg.s1fx, cfg.s1fy, cfg.s1cx, cfg.s1cy);
        cam.intrinsics.model = arcmesh::CameraModel::radialTangential;
        cam.intrinsics.k1 = -0.18;
        cam.intrinsics.k2 = 0.04;
        cam.intrinsics.p1 = 0.0015;
        cam.intrinsics.p2 = -0.001;
        const RenderedView tex = arcmesh::renderTextured(mesh, layout, ramp, cam);
        const SceneStats st = compareRender(mesh, &layout, tex, cam, true, armOffset, true);
        j.beginObj("scene_s4_distorted");
        putStats(j, "tex", st);
        j.endObj();
        Camera zero = makeCam(1, cfg.s1w, cfg.s1h, cfg.s1fx, cfg.s1fy, cfg.s1cx, cfg.s1cy);
        zero.intrinsics.model = arcmesh::CameraModel::radialTangential;
        const RenderedView ztex = arcmesh::renderTextured(mesh, layout, ramp, zero);
        Camera pin = makeCam(1, cfg.s1w, cfg.s1h, cfg.s1fx, cfg.s1fy, cfg.s1cx, cfg.s1cy);
        const RenderedView ptex = arcmesh::renderTextured(mesh, layout, ramp, pin);
        long long rgbMismatch = 0, depthMismatch = 0, covMismatch = 0;
        for (std::size_t i = 0; i < ztex.rgb.size(); ++i) {
            rgbMismatch += ztex.rgb[i] != ptex.rgb[i] ? 1 : 0;
        }
        for (std::size_t i = 0; i < ztex.depth.size(); ++i) {
            depthMismatch += ztex.depth[i] != ptex.depth[i] ? 1 : 0;
            covMismatch += ztex.coverage[i] != ptex.coverage[i] ? 1 : 0;
        }
        j.beginObj("scene_s4_zero_distortion_control");
        j.integer("rgbMismatchVsPinhole", rgbMismatch);
        j.integer("depthMismatchVsPinhole", depthMismatch);
        j.integer("covMismatchVsPinhole", covMismatch);
        j.endObj();
    }
    // ---- S5 shared edges / order independence ----
    {
        const Mesh base = arcmesh::testkit::quadMesh({0.0, 0.0, 1.0}, {8.0, 0.0, 1.0},
                                                     {8.0, 8.0, 1.0}, {0.0, 8.0, 1.0},
                                                     Vec3{0.0, 0.0, -1.0});
        const Texture flat = arcmesh::testkit::constantTexture(4, 0.4f, 0.3f, 0.2f);
        const Camera cam = makeCam(1, 8, 8, 1.0, 1.0, 0.0, 0.0);
        const auto layout = arcmesh::testkit::planarAtlas(base, 4);
        const RenderedView fwd = arcmesh::renderTextured(base, layout, flat, cam);
        Mesh rev = base;
        std::swap(rev.triangles[0], rev.triangles[1]);
        const auto rlayout = arcmesh::testkit::planarAtlas(rev, 4);
        const RenderedView bwd = arcmesh::renderTextured(rev, rlayout, flat, cam);
        long long rgbMm = 0, depMm = 0, covMm = 0, covered = 0;
        for (std::size_t i = 0; i < fwd.rgb.size(); ++i) {
            rgbMm += fwd.rgb[i] != bwd.rgb[i] ? 1 : 0;
        }
        for (std::size_t i = 0; i < fwd.depth.size(); ++i) {
            depMm += fwd.depth[i] != bwd.depth[i] ? 1 : 0;
            covMm += fwd.coverage[i] != bwd.coverage[i] ? 1 : 0;
            covered += fwd.coverage[i] != 0 ? 1 : 0;
        }
        // Integer-centre analytic coverage + centres exactly on the diagonal.
        const ICam ic = fromCamera(cam);
        long long analyticCov = 0, onDiag = 0;
        for (std::uint32_t y = 0; y < 8; ++y) {
            for (std::uint32_t x = 0; x < 8; ++x) {
                const RayHit h = castRay(ic, static_cast<double>(x), static_cast<double>(y), base);
                analyticCov += h.hit ? 1 : 0;
                onDiag += std::fabs(static_cast<double>(x) + static_cast<double>(y) - 8.0) < 1e-12 ? 1 : 0;
            }
        }
        j.beginObj("scene_s5_shared_edge");
        j.integer("covered", covered);
        j.integer("analyticIntegerCovered", analyticCov);
        j.integer("integerCentresOnDiagonal", onDiag);
        j.integer("rgbMismatch.Reversed", rgbMm);
        j.integer("depthMismatchReversed", depMm);
        j.integer("covMismatchReversed", covMm);
        j.endObj();
    }
    // ---- S6 occlusion ----
    {
        const Mesh nearQ = arcmesh::testkit::quadMesh({0.0, 0.0, 1.0}, {8.0, 0.0, 1.0},
                                                      {8.0, 8.0, 1.0}, {0.0, 8.0, 1.0},
                                                      Vec3{0.0, 0.0, -1.0});
        const Mesh farQ = arcmesh::testkit::quadMesh({0.0, 0.0, 3.0}, {24.0, 0.0, 3.0},
                                                     {24.0, 24.0, 3.0}, {0.0, 24.0, 3.0},
                                                     Vec3{0.0, 0.0, -1.0});
        Mesh both;
        arcmesh::testkit::appendMesh(both, farQ);
        arcmesh::testkit::appendMesh(both, nearQ);
        const Texture flat = arcmesh::testkit::constantTexture(4, 0.3f, 0.2f, 0.1f);
        const auto layout = arcmesh::testkit::planarAtlas(both, 4);
        const Camera cam = makeCam(1, 8, 8, 1.0, 1.0, 0.0, 0.0);
        const RenderedView view = arcmesh::renderTextured(both, layout, flat, cam);
        const SceneStats st = compareRender(both, nullptr, view, cam, false, armOffset, false);
        double deepest = 0.0;
        long long covered = 0;
        for (std::size_t i = 0; i < view.depth.size(); ++i) {
            deepest = std::max(deepest, static_cast<double>(view.depth[i]));
            covered += view.coverage[i] != 0 ? 1 : 0;
        }
        j.beginObj("scene_s6_occlusion");
        putStats(j, "tex", st);
        j.num("deepestVisibleDepth", deepest);
        j.integer("covered", covered);
        j.endObj();
    }
    // ---- S7/S8 held-out texture + bake/evaluate seams ----
    {
        struct PatternRun {
            const char* name;
            int pattern;
            double freq;
        };
        const PatternRun patterns[2] = {{"smooth", 0, 0.0}, {"fine", 1, cfg.fineFreq}};
        const Mesh mesh = bigTiltedPlane();
        const auto layout = arcmesh::testkit::planarAtlas(mesh, 128);
        const double cxB = (cfg.bw - 1) * 0.5;
        const double cyB = (cfg.bh - 1) * 0.5;
        const std::vector<Camera> bakeCams = {
            lookAtCam(1, cfg.bw, cfg.bh, cfg.bf, cfg.bf, cxB, cyB, Vec3{-2.0, -0.8, -4.5}, Vec3{0, 0, 5}),
            lookAtCam(2, cfg.bw, cfg.bh, cfg.bf, cfg.bf, cxB, cyB, Vec3{0.3, 0.2, -5.2}, Vec3{0, 0, 5}),
            lookAtCam(3, cfg.bw, cfg.bh, cfg.bf, cfg.bf, cxB, cyB, Vec3{2.2, 0.9, -4.2}, Vec3{0, 0, 5}),
        };
        const std::vector<Camera> heldCams = {
            lookAtCam(4, cfg.bw, cfg.bh, cfg.hf, cfg.hf, cxB, cyB, Vec3{-1.2, 1.4, -4.4}, Vec3{0, 0, 5}),
            lookAtCam(5, cfg.bw, cfg.bh, cfg.hf, cfg.hf, cxB, cyB, Vec3{1.5, -1.6, -4.8}, Vec3{0, 0, 5}),
        };
        j.beginObj("heldout_scenes");
        for (const auto& pr : patterns) {
            // Analytic source views (integer centres) + analytic depth maps.
            std::vector<Pyramid> pyramids;
            std::vector<std::vector<arcmesh::SweepPixel>> analyticDepths;
            std::vector<arcmesh::BakeSourceView> analyticSources;
            for (const Camera& bc : bakeCams) {
                LinearImage img;
                std::vector<arcmesh::SweepPixel> dm;
                analyticView(bc, mesh, pr.pattern, pr.freq, img, dm);
                forceAlphaOne(img);
                pyramids.push_back(arcmesh::buildPyramid(std::move(img), 32));
                analyticDepths.push_back(std::move(dm));
            }
            for (std::size_t i = 0; i < bakeCams.size(); ++i) {
                arcmesh::BakeSourceView src;
                src.camera = bakeCams[i];
                src.pyramid = &pyramids[i];
                src.depthMap = analyticDepths[i].data();
                src.exposureScale = 1.0;
                analyticSources.push_back(src);
            }
            // Bake A: analytic depth (fixed across arms).
            arcmesh::BakeStats statsA;
            const Texture texA = arcmesh::bakeTexture(mesh, layout, analyticSources.data(),
                                                      analyticSources.size(), {}, &statsA);
            // Bake B: production raster depth (per-arm depth maps).
            std::vector<std::vector<arcmesh::SweepPixel>> rasterDepths;
            std::vector<arcmesh::BakeSourceView> rasterSources;
            for (std::size_t i = 0; i < bakeCams.size(); ++i) {
                rasterDepths.push_back(rasterDepthMap(mesh, bakeCams[i]));
            }
            for (std::size_t i = 0; i < bakeCams.size(); ++i) {
                arcmesh::BakeSourceView src;
                src.camera = bakeCams[i];
                src.pyramid = &pyramids[i];
                src.depthMap = rasterDepths[i].data();
                src.exposureScale = 1.0;
                rasterSources.push_back(src);
            }
            arcmesh::BakeStats statsB;
            const Texture texB = arcmesh::bakeTexture(mesh, layout, rasterSources.data(),
                                                      rasterSources.size(), {}, &statsB);
            // Texel-wise bake A vs B difference.
            long long validA = 0, validB = 0, validDiff = 0;
            double texAbs = 0.0;
            const std::size_t texN = texA.rgb.size();
            for (std::size_t i = 0; i < texA.valid.size(); ++i) {
                validA += texA.valid[i] != 0 ? 1 : 0;
                validB += texB.valid[i] != 0 ? 1 : 0;
                validDiff += texA.valid[i] != texB.valid[i] ? 1 : 0;
            }
            for (std::size_t i = 0; i < texN; ++i) {
                texAbs += std::fabs(static_cast<double>(texA.rgb[i]) - static_cast<double>(texB.rgb[i]));
            }
            char pfx[64];
            std::snprintf(pfx, sizeof(pfx), "%s", pr.name);
            j.beginObj(pfx);
            j.integer("bakeAnalyticValid", validA);
            j.integer("bakeRasterDepthValid", validB);
            j.integer("bakeValidTexelDiff", validDiff);
            j.num("bakeTexelMAE_analyticVsRasterDepth", texN > 0 ? texAbs / static_cast<double>(texN) : 0.0);
            j.integer("bakeRejectedOccludedAnalytic", static_cast<long long>(statsA.rejectedOccluded));
            j.integer("bakeRejectedOccludedRaster", static_cast<long long>(statsB.rejectedOccluded));
            const std::uint64_t hashA = fnvBytes(texA.rgb.data(), texA.rgb.size() * sizeof(float));
            j.numRaw("texA_fnv", std::to_string(hashA));
            // Held-out truths (analytic, integer centres).
            std::vector<LinearImage> truths;
            for (const Camera& hc : heldCams) {
                LinearImage img;
                std::vector<arcmesh::SweepPixel> dm;
                analyticView(hc, mesh, pr.pattern, pr.freq, img, dm);
                truths.push_back(std::move(img));
            }
            // Fixed-texture comparison: bake A rendered by this arm.
            // Production-path comparison: bake B rendered by this arm.
            double pooledSq = 0.0, pooledAbs = 0.0, pooledSsimSum = 0.0;
            long long pooledN = 0;
            int pooledViews = 0;
            for (std::size_t hi = 0; hi < heldCams.size(); ++hi) {
                const RenderedView rendA =
                    arcmesh::renderTextured(mesh, layout, texA, heldCams[hi]);
                const HeldStats hA = heldCompare(rendA, truths[hi]);
                char hk[64];
                std::snprintf(hk, sizeof(hk), "fixedBake_h%d", static_cast<int>(hi));
                j.beginObj(hk);
                putHeld(j, "fixed", hA);
                j.endObj();
                const RenderedView rendB =
                    arcmesh::renderTextured(mesh, layout, texB, heldCams[hi]);
                const HeldStats hB = heldCompare(rendB, truths[hi]);
                std::snprintf(hk, sizeof(hk), "prodPath_h%d", static_cast<int>(hi));
                j.beginObj(hk);
                putHeld(j, "prod", hB);
                j.endObj();
                pooledSq += hA.sqSum;
                pooledAbs += hA.absSum;
                pooledN += hA.nBoth;
                if (hA.nBoth > 0) {
                    pooledSsimSum += hA.ssimLum;
                    ++pooledViews;
                }
                // Per-pixel dumps for matched-mask scoring (evaluator).
                const std::string base =
                    workDir + "/heldout_" + pr.name + "_h" + std::to_string(hi);
                dumpImage(base + "_fixed.bin", rendA.width, rendA.height, rendA.rgb.data(), 3,
                          rendA.coverage.data());
                dumpImage(base + "_prod.bin", rendB.width, rendB.height, rendB.rgb.data(), 3,
                          rendB.coverage.data());
                std::vector<std::uint8_t> truthCov(truths[hi].pixelCount(), 0);
                for (std::size_t pi = 0; pi < truthCov.size(); ++pi) {
                    truthCov[pi] = truths[hi].rgba[pi * 4 + 3] > 0.5f ? 1 : 0;
                }
                dumpImage(base + "_truth.bin", heldCams[hi].width, heldCams[hi].height,
                          truths[hi].rgba.data(), 4, truthCov.data());
            }
            j.beginObj("fixedPooled");
            j.integer("nBoth", pooledN);
            j.num("psnrLumDb",
                  pooledN > 0
                      ? (pooledSq > 0.0
                             ? std::min(100.0, 10.0 * std::log10(
                                                   static_cast<double>(pooledN) / pooledSq))
                             : 100.0)
                      : 0.0);
            j.num("maeLum", pooledN > 0 ? pooledAbs / static_cast<double>(pooledN) : 0.0);
            j.num("ssimLum", pooledViews > 0 ? pooledSsimSum / pooledViews : 0.0);
            j.endObj();
            // Production evaluateTexture seam on the fixed bake/texture.
            // Held-out views carry the analytic truths so the production
            // held-out numbers can be cross-checked against the probe
            // replication above (same arm rasteriser inside evaluateTexture).
            std::vector<arcmesh::HeldOutView> heldViews;
            for (std::size_t hi = 0; hi < heldCams.size(); ++hi) {
                heldViews.push_back(arcmesh::HeldOutView{heldCams[hi], &truths[hi]});
            }
            const arcmesh::TextureMetrics metrics = arcmesh::evaluateTexture(
                mesh, layout, texA, analyticSources.data(), analyticSources.size(),
                heldViews.data(), heldViews.size());
            j.beginObj("evaluate_fixed");
            j.num("coverage", metrics.coverage);
            j.num("coverageFractionOfTexelsInsideTriangles",
                  metrics.coverageFractionOfTexelsInsideTriangles);
            j.integer("observedTexels", static_cast<long long>(metrics.observedTexels));
            j.integer("triangleTexels", static_cast<long long>(metrics.triangleTexels));
            j.integer("leakedTexels", static_cast<long long>(metrics.leakedTexels));
            j.num("leakageFraction", metrics.leakageFraction);
            j.integer("seamSamples", static_cast<long long>(metrics.seamSamples));
            j.num("seamErrorMean", metrics.seamErrorMean);
            j.num("sharpnessRatio", metrics.sharpnessRatio);
            j.integer("heldOutPixels", static_cast<long long>(metrics.heldOutPixels));
            j.num("heldOutPsnr", metrics.heldOutPsnr);
            j.num("heldOutSsim", metrics.heldOutSsim);
            j.num("heldOutMeanAbsError", metrics.heldOutMeanAbsError);
            j.endObj();
            j.endObj(); // pattern
        }
        j.endObj(); // heldout_scenes
    }
    // ---- S9 calibrated COLMAP roundtrip ----
    {
        const std::string modelDir = workDir + "/colmap-model";
        // Images: 1 RADIAL, 2 PINHOLE. Poses from lookAt cameras (512x384).
        Camera radCam = lookAtCam(11, 512, 384, cfg.colF, cfg.colF, 255.5, 191.5,
                                  Vec3{-1.5, 0.8, -6.0}, Vec3{0, 0, 4});
        radCam.intrinsics.model = arcmesh::CameraModel::radialTangential;
        radCam.intrinsics.k1 = cfg.colK1;
        radCam.intrinsics.k2 = cfg.colK2;
        const Camera pinCam = lookAtCam(12, 512, 384, 388.5, 401.25, 243.25, 179.75,
                                        Vec3{1.8, -0.6, -5.5}, Vec3{0, 0, 4});
        (void)modelDir;
        const std::string dir = workDir; // loader reads cameras.txt etc. here
        {
            std::ofstream cams(dir + "/cameras.txt", std::ios::trunc);
            cams << std::setprecision(17);
            cams << "# Camera list\n# Number of cameras: 2\n";
            cams << "1 RADIAL 512 384 " << cfg.colF << " 256 192 " << cfg.colK1 << " " << cfg.colK2 << "\n";
            cams << "2 PINHOLE 512 384 388.5 401.25 243.75 180.25\n";
        }
        {
            std::ofstream imgs(dir + "/images.txt", std::ios::trunc);
            imgs << std::setprecision(17);
            imgs << "# Image list\n";
            const Camera* cams2[2] = {&radCam, &pinCam};
            for (int i = 0; i < 2; ++i) {
                const ICam ic = fromCamera(*cams2[i]);
                double q[4] = {0, 0, 0, 0};
                quatFromR(ic.R, q);
                imgs << (i + 1) << " " << q[0] << " " << q[1] << " " << q[2] << " " << q[3] << " "
                     << ic.t[0] << " " << ic.t[1] << " " << ic.t[2] << " " << (i + 1)
                     << " view-00" << (i + 1) << ".png\n\n";
            }
        }
        {
            std::ofstream pts(dir + "/points3D.txt", std::ios::trunc);
            pts << "# 3D points (none in W74 fixture)\n";
        }
        j.beginObj("colmap_roundtrip");
        try {
            const arcmesh::ColmapModel model = arcmesh::loadColmapTextModel(dir);
            double intrErr = 0.0, poseErr = 0.0;
            const Mesh mesh = tiltedPlane();
            const auto layout = arcmesh::testkit::planarAtlas(mesh, 128);
            const Texture ramp = rampTexture(128);
            const Camera* orig[2] = {&radCam, &pinCam};
            for (int i = 0; i < 2; ++i) {
                const auto& image = model.images.at(static_cast<std::uint64_t>(i + 1));
                const Camera reloaded = arcmesh::cameraForImage(model, image);
                intrErr = std::max(intrErr, std::fabs(reloaded.intrinsics.fx - orig[i]->intrinsics.fx));
                intrErr = std::max(intrErr, std::fabs(reloaded.intrinsics.fy - orig[i]->intrinsics.fy));
                intrErr = std::max(intrErr, std::fabs(reloaded.intrinsics.cx - orig[i]->intrinsics.cx));
                intrErr = std::max(intrErr, std::fabs(reloaded.intrinsics.cy - orig[i]->intrinsics.cy));
                intrErr = std::max(intrErr, std::fabs(reloaded.intrinsics.k1 - orig[i]->intrinsics.k1));
                intrErr = std::max(intrErr, std::fabs(reloaded.intrinsics.k2 - orig[i]->intrinsics.k2));
                for (int m = 0; m < 9; ++m) {
                    poseErr = std::max(poseErr, std::fabs(reloaded.worldToCamera.rotation.m[m] -
                                                          orig[i]->worldToCamera.rotation.m[m]));
                }
                poseErr = std::max(poseErr,
                                   std::fabs(reloaded.worldToCamera.translation.x -
                                             orig[i]->worldToCamera.translation.x));
                poseErr = std::max(poseErr,
                                   std::fabs(reloaded.worldToCamera.translation.y -
                                             orig[i]->worldToCamera.translation.y));
                poseErr = std::max(poseErr,
                                   std::fabs(reloaded.worldToCamera.translation.z -
                                             orig[i]->worldToCamera.translation.z));
                // Analytic ramp agreement through the reloaded camera.
                Camera small = reloaded;
                // Keep 512x384 intrinsics but render the ramp scene; the
                // quad covers a central patch. Full-frame compare is fine.
                const RenderedView view = arcmesh::renderTextured(mesh, layout, ramp, small);
                const SceneStats st = compareRender(mesh, &layout, view, small, true, armOffset, true);
                char key[64];
                std::snprintf(key, sizeof(key), i == 0 ? "reloaded_radial" : "reloaded_pinhole");
                j.beginObj(key);
                putStats(j, "tex", st);
                j.endObj();
            }
            j.num("intrinsicsErrMax", intrErr);
            j.num("poseErrMax", poseErr);
            j.boolean("ok", true);
        } catch (const std::exception& e) {
            j.boolean("ok", false);
            j.str("error", e.what());
        }
        j.endObj();
    }
    j.raw("}");
    std::ofstream out(outPath, std::ios::trunc);
    if (!out) {
        std::cerr << "cannot open output " << outPath << "\n";
        return 2;
    }
    out << j.s << "\n";
    std::cout << "w74_probe arm=" << arm << " config=" << configName << " -> " << outPath << "\n";
    return 0;
}
