// W102 CPU synthetic diagnostic (evaluation only): based on the W101
// probe source by copy, extended with strict-footprint tap counters
// (section A of the W102 preregistration). Four variant executables
// (W102_VARIANT: 0 = production bake.cpp, 1 = the W101 overlay linked
// by reference, 2/3 = the instrumentation-only copies of those two
// bakes under tools/w102_integration/instr_*/): paired baseline vs
// probe-only AW facing fallback, both through production bakeTexture.
//
// One launch:
//   readPly -> ONE fixed geometry-only atlas (texelsPerUnit =
//   sqrt(131072 / totalWorldArea), production buildAtlasCompact, cap
//   2048, gutter 4; identical for every rig/variant) -> fresh rig
//   (sphere Fibonacci / 12+12 doublecone / single, common azimuth phase
//   from --azimuth-phase-deg) -> INDEPENDENT own-BVH ray-rendered
//   procedural RGB images + depth maps (probe-owned traversal; the
//   procedural colour function is handed to the baker only as rendered
//   pixels) -> production buildPyramid -> this variant's bakeTexture
//   twice (levelSeams=false = pre-seam, defaults = seam bake) ->
//   probe census + candidate-replication parity for ALL covered texels.
//
// The census replicates the bake texel-centre/first-slot rule and, per
// covered texel, evaluates production testVisibility (interpolated,
// geometric and AW normals), independent ray clearance, paintable flags,
// the AW usability gate, W100-style shadow/tap tier inputs for
// FN_normal texels, and — for replica-predicted changed texels — tap
// support at the actual replica best view and weight-aggregated over
// replica accepted views. The AW gate/retry replica here is measurement
// code only; the baking decision lives solely in the overlay TU.
//
// Modes:
//   run      --ply P --rig sphere|doublecone|single --views N
//            [--elevation-deg D] [--azimuth-phase-deg D] [--dir x,y,z]
//            [--target-covered-texels N] [--image-size 512]
//            [--coverage-fraction 0.7] [--distance-factor 3]
//            [--atlas-cap 2048] [--gutter 4] [--brute-stride S]
//            --out J [--texel-csv C] [--texture-dump B]
//   selftest classifier/AW-gate/BVH/RGB/blend/rig tables.

#include "geometry/atlas.h"
#include "geometry/bake.h"
#include "geometry/bvh.h"
#include "geometry/camera.h"
#include "geometry/marching_cubes.h"
#include "geometry/ply.h"
#include "geometry/sweep.h"
#include "geometry/texture.h"
#include "image/linear_image.h"
#include "image/pyramid.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
using arcmesh::Vec3;

#ifndef W102_VARIANT
#define W102_VARIANT 0
#endif

constexpr const char* kVariantName =
    (W102_VARIANT == 1) ? "overlay"
    : (W102_VARIANT == 2) ? "base_instr"
    : (W102_VARIANT == 3) ? "overlay_instr"
                          : "base";
constexpr bool kOverlayLike = (W102_VARIANT == 1 || W102_VARIANT == 3);
constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr std::uint32_t kNoTri = std::numeric_limits<std::uint32_t>::max();

double secondsSince(const Clock::time_point& start)
{
    return std::chrono::duration<double>(Clock::now() - start).count();
}

std::string jsonNumber(double value)
{
    if (value == 0.0) {
        return "0";
    }
    std::ostringstream text;
    text << std::setprecision(15) << value;
    return text.str();
}

void writeJson(const std::string& path, const std::string& text)
{
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("cannot write JSON: " + path);
    }
    out << text;
    if (!out) {
        throw std::runtime_error("cannot write JSON: " + path);
    }
}

struct Args {
    std::string mode;
    std::map<std::string, std::string> options;
    [[nodiscard]] std::string need(const std::string& key) const
    {
        const auto it = options.find(key);
        if (it == options.end()) {
            throw std::runtime_error("missing --" + key);
        }
        return it->second;
    }
    [[nodiscard]] std::string get(const std::string& key, const std::string& fallback) const
    {
        const auto it = options.find(key);
        return it == options.end() ? fallback : it->second;
    }
};

Args parseArgs(int count, char* const args[])
{
    if (count < 2) {
        throw std::runtime_error("usage: w102_probe <run|selftest> ...");
    }
    Args parsed;
    parsed.mode = args[1];
    if (parsed.mode != "run" && parsed.mode != "selftest") {
        throw std::runtime_error("unknown mode: " + parsed.mode);
    }
    for (int i = 2; i < count; ++i) {
        const std::string flag = args[i];
        if (flag.rfind("--", 0) != 0 || i + 1 >= count) {
            throw std::runtime_error("bad option: " + flag);
        }
        parsed.options[flag.substr(2)] = args[++i];
    }
    return parsed;
}

Vec3 parseDir(const std::string& text)
{
    std::array<double, 3> vals{0, 0, 0};
    std::size_t start = 0;
    for (int i = 0; i < 3; ++i) {
        const std::size_t comma = text.find(',', start);
        const std::string part =
            text.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
        vals[static_cast<std::size_t>(i)] = std::stod(part);
        if (comma == std::string::npos) {
            break;
        }
        start = comma + 1;
    }
    return {vals[0], vals[1], vals[2]};
}

// ------------------------------------------------------------------ components
struct ComponentCensus {
    std::vector<std::uint32_t> faceCounts;
    std::vector<std::uint32_t> componentOfVertex;
    std::vector<std::uint32_t> componentOfFace;
};

ComponentCensus censusComponents(const arcmesh::Mesh& mesh)
{
    const std::size_t count = mesh.vertices.size();
    std::vector<std::uint32_t> parent(count);
    for (std::size_t i = 0; i < count; ++i) {
        parent[i] = static_cast<std::uint32_t>(i);
    }
    const std::function<std::uint32_t(std::uint32_t)> findRoot =
        [&](std::uint32_t value) {
            std::uint32_t root = value;
            while (parent[root] != root) {
                root = parent[root];
                parent[root] = parent[parent[root]];
                value = root;
            }
            return root;
        };
    for (const auto& tri : mesh.triangles) {
        if (tri[0] >= count || tri[1] >= count || tri[2] >= count) {
            continue;
        }
        const std::uint32_t a = findRoot(tri[0]);
        const std::uint32_t b = findRoot(tri[1]);
        const std::uint32_t c = findRoot(tri[2]);
        parent[a] = b;
        parent[c] = b;
    }
    ComponentCensus census;
    census.componentOfVertex.assign(count, 0);
    std::map<std::uint32_t, std::uint32_t> indexOfRoot;
    std::vector<std::uint32_t> facesPerComponent;
    for (std::size_t v = 0; v < count; ++v) {
        const std::uint32_t root = findRoot(static_cast<std::uint32_t>(v));
        auto [it, inserted] = indexOfRoot.try_emplace(root, 0);
        if (inserted) {
            it->second = static_cast<std::uint32_t>(facesPerComponent.size());
            facesPerComponent.push_back(0);
        }
        census.componentOfVertex[v] = it->second;
    }
    census.componentOfFace.assign(mesh.triangles.size(), 0);
    for (std::size_t f = 0; f < mesh.triangles.size(); ++f) {
        const auto& tri = mesh.triangles[f];
        std::uint32_t comp = 0;
        if (tri[0] < count) {
            comp = census.componentOfVertex[tri[0]];
        }
        census.componentOfFace[f] = comp;
        if (comp >= facesPerComponent.size()) {
            facesPerComponent.resize(static_cast<std::size_t>(comp) + 1, 0);
        }
        ++facesPerComponent[comp];
    }
    census.faceCounts = facesPerComponent;
    return census;
}

// ------------------------------------------------------------ own BVH ray cast
bool intersectTriOwn(const Vec3& origin, const Vec3& dir, const Vec3& a, const Vec3& b,
                     const Vec3& c, double tMin, double tMax, double& tOut)
{
    const Vec3 e1 = b - a;
    const Vec3 e2 = c - a;
    const Vec3 pvec = arcmesh::cross(dir, e2);
    const double det = arcmesh::dot(e1, pvec);
    if (det == 0.0 || !std::isfinite(det)) {
        return false;
    }
    const double inv = 1.0 / det;
    const Vec3 tvec = origin - a;
    const double u = arcmesh::dot(tvec, pvec) * inv;
    if (!(u >= 0.0 && u <= 1.0)) {
        return false;
    }
    const Vec3 qvec = arcmesh::cross(tvec, e1);
    const double v = arcmesh::dot(dir, qvec) * inv;
    if (!(v >= 0.0) || !(u + v <= 1.0)) {
        return false;
    }
    const double t = arcmesh::dot(e2, qvec) * inv;
    if (!(t > tMin && t < tMax)) {
        return false;
    }
    tOut = t;
    return true;
}

struct NearestHit {
    bool hit = false;
    double t = 0.0;
    std::uint32_t tri = kNoTri;
};

NearestHit bruteNearest(const arcmesh::Mesh& mesh, const Vec3& origin, const Vec3& dir,
                        double tMin, double tMax)
{
    NearestHit best;
    best.t = tMax;
    for (std::size_t ti = 0; ti < mesh.triangles.size(); ++ti) {
        const auto& tri = mesh.triangles[ti];
        if (tri[0] >= mesh.vertices.size() || tri[1] >= mesh.vertices.size() ||
            tri[2] >= mesh.vertices.size()) {
            continue;
        }
        double t = 0.0;
        if (intersectTriOwn(origin, dir, mesh.vertices[tri[0]].position,
                            mesh.vertices[tri[1]].position, mesh.vertices[tri[2]].position,
                            tMin, best.t, t)) {
            best.hit = true;
            best.t = t;
            best.tri = static_cast<std::uint32_t>(ti);
        }
    }
    return best;
}

class OwnBvh {
  public:
    void build(const arcmesh::Mesh& mesh)
    {
        tris_.clear();
        cents_.clear();
        triIds_.clear();
        for (std::size_t fi = 0; fi < mesh.triangles.size(); ++fi) {
            const auto& tri = mesh.triangles[fi];
            if (tri[0] >= mesh.vertices.size() || tri[1] >= mesh.vertices.size() ||
                tri[2] >= mesh.vertices.size()) {
                continue;
            }
            tris_.push_back(tri);
            triIds_.push_back(static_cast<std::uint32_t>(fi));
            const Vec3 cen = (mesh.vertices[tri[0]].position + mesh.vertices[tri[1]].position +
                              mesh.vertices[tri[2]].position) *
                             (1.0 / 3.0);
            cents_.push_back(cen);
        }
        pos_.clear();
        pos_.reserve(mesh.vertices.size());
        for (const auto& v : mesh.vertices) {
            pos_.push_back(v.position);
        }
        order_.resize(tris_.size());
        std::iota(order_.begin(), order_.end(), std::uint32_t{0});
        nodes_.clear();
        if (!tris_.empty()) {
            buildNode(0, static_cast<int>(tris_.size()));
        }
    }

    [[nodiscard]] bool clearExcept(const Vec3& origin, const Vec3& dir, double tMin,
                                   double tMax, std::uint32_t skipTriangle) const
    {
        if (nodes_.empty()) {
            return true;
        }
        std::vector<int> stack{0};
        while (!stack.empty()) {
            const int nodeIndex = stack.back();
            stack.pop_back();
            const Node& node = nodes_[static_cast<std::size_t>(nodeIndex)];
            if (!slabHit(node, origin, dir, tMin, tMax)) {
                continue;
            }
            if (node.count > 0) {
                for (int k = node.first; k < node.first + node.count; ++k) {
                    const std::uint32_t local = order_[static_cast<std::size_t>(k)];
                    if (triIds_[local] == skipTriangle) {
                        continue;
                    }
                    const auto& tri = tris_[local];
                    double t = 0.0;
                    if (intersectTriOwn(origin, dir, pos_[tri[0]], pos_[tri[1]], pos_[tri[2]],
                                        tMin, tMax, t)) {
                        return false;
                    }
                }
            } else {
                stack.push_back(node.left);
                stack.push_back(node.right);
            }
        }
        return true;
    }

    [[nodiscard]] NearestHit nearest(const Vec3& origin, const Vec3& dir, double tMin,
                                     double tMax) const
    {
        // Nearest hit; ties (within 1e-9 along the ray, e.g. coplanar
        // duplicate layers) resolve to the triangle whose geometric
        // normal best faces the ray origin, so tap classification on
        // duplicate-layer fixtures sees the front-facing layer. The
        // accepted t is unchanged within the tie tolerance.
        NearestHit best;
        best.t = tMax;
        double bestIncidence = -kInf;
        if (nodes_.empty()) {
            return best;
        }
        std::vector<int> stack{0};
        while (!stack.empty()) {
            const int nodeIndex = stack.back();
            stack.pop_back();
            const Node& node = nodes_[static_cast<std::size_t>(nodeIndex)];
            const double tLimit = best.hit ? best.t + 1e-9 : best.t;
            if (!slabHit(node, origin, dir, tMin, tLimit)) {
                continue;
            }
            if (node.count > 0) {
                for (int k = node.first; k < node.first + node.count; ++k) {
                    const std::uint32_t local = order_[static_cast<std::size_t>(k)];
                    const auto& tri = tris_[local];
                    double t = 0.0;
                    if (intersectTriOwn(origin, dir, pos_[tri[0]], pos_[tri[1]], pos_[tri[2]],
                                        tMin, tLimit, t)) {
                        double incidence = -kInf;
                        const Vec3 fv = arcmesh::cross(pos_[tri[1]] - pos_[tri[0]],
                                                       pos_[tri[2]] - pos_[tri[0]]);
                        const double flen = arcmesh::norm(fv);
                        if (flen > 0.0) {
                            incidence = arcmesh::dot(fv / flen, dir * -1.0);
                        }
                        if (!best.hit || t < best.t - 1e-9 ||
                            (std::fabs(t - best.t) <= 1e-9 && incidence > bestIncidence)) {
                            best.hit = true;
                            best.t = t;
                            best.tri = triIds_[local];
                            bestIncidence = incidence;
                        }
                    }
                }
            } else {
                stack.push_back(node.left);
                stack.push_back(node.right);
            }
        }
        return best;
    }

    // Debug: first node whose AABB contains the hit point but whose slab
    // test rejects the ray (diagnoses traversal pruning defects).
    void debugMiss(const Vec3& origin, const Vec3& dir, const Vec3& hitPoint) const
    {
        for (std::size_t ni = 0; ni < nodes_.size(); ++ni) {
            const Node& node = nodes_[ni];
            const bool inside =
                hitPoint.x >= node.lo.x - 1e-12 && hitPoint.x <= node.hi.x + 1e-12 &&
                hitPoint.y >= node.lo.y - 1e-12 && hitPoint.y <= node.hi.y + 1e-12 &&
                hitPoint.z >= node.lo.z - 1e-12 && hitPoint.z <= node.hi.z + 1e-12;
            if (inside && !slabHit(node, origin, dir, 1e-9, 1e30)) {
                std::cerr << "debugMiss node=" << ni << " count=" << node.count
                          << " dir=(" << dir.x << "," << dir.y << "," << dir.z << ")"
                          << " origin=(" << origin.x << "," << origin.y << "," << origin.z << ")"
                          << " hit=(" << hitPoint.x << "," << hitPoint.y << "," << hitPoint.z
                          << ") lo=(" << node.lo.x << "," << node.lo.y << "," << node.lo.z
                          << ") hi=(" << node.hi.x << "," << node.hi.y << "," << node.hi.z
                          << ")\n";
                const double o[3] = {origin.x, origin.y, origin.z};
                const double d[3] = {dir.x, dir.y, dir.z};
                const double mn[3] = {node.lo.x, node.lo.y, node.lo.z};
                const double mx[3] = {node.hi.x, node.hi.y, node.hi.z};
                double lo = 1e-9;
                double hi = 1e30;
                for (int axis = 0; axis < 3; ++axis) {
                    const double inv = 1.0 / d[axis];
                    double t1 = (mn[axis] - o[axis]) * inv;
                    double t2 = (mx[axis] - o[axis]) * inv;
                    std::cerr << " axis" << axis << " d=" << d[axis] << " t1=" << t1
                              << " t2=" << t2;
                    if (t1 > t2) {
                        std::swap(t1, t2);
                    }
                    lo = std::max(lo, t1);
                    hi = std::min(hi, t2);
                    std::cerr << " lo=" << lo << " hi=" << hi << "\n";
                }
                return;
            }
        }
        std::cerr << "debugMiss none found\n";
    }

  private:
    struct Node {
        Vec3 lo{0, 0, 0};
        Vec3 hi{0, 0, 0};
        int left = -1;
        int right = -1;
        int first = 0;
        int count = 0;
    };

    static bool slabHit(const Node& node, const Vec3& origin, const Vec3& dir, double tMin,
                        double tMax)
    {
        double lo = tMin;
        double hi = tMax;
        const double o[3] = {origin.x, origin.y, origin.z};
        const double d[3] = {dir.x, dir.y, dir.z};
        const double mn[3] = {node.lo.x, node.lo.y, node.lo.z};
        const double mx[3] = {node.hi.x, node.hi.y, node.hi.z};
        for (int axis = 0; axis < 3; ++axis) {
            if (std::fabs(d[axis]) < 1e-30) {
                if (o[axis] < mn[axis] || o[axis] > mx[axis]) {
                    return false;
                }
                continue;
            }
            const double inv = 1.0 / d[axis];
            double t1 = (mn[axis] - o[axis]) * inv;
            double t2 = (mx[axis] - o[axis]) * inv;
            if (t1 > t2) {
                std::swap(t1, t2);
            }
            lo = std::max(lo, t1);
            hi = std::min(hi, t2);
            if (lo > hi) {
                return false;
            }
        }
        return true;
    }

    int buildNode(int first, int count)
    {
        Node node;
        node.first = first;
        const Vec3 inf{kInf, kInf, kInf};
        node.lo = inf;
        node.hi = inf * -1.0;
        Vec3 cLo{kInf, kInf, kInf};
        Vec3 cHi{-kInf, -kInf, -kInf};
        for (int k = first; k < first + count; ++k) {
            const auto& tri = tris_[order_[static_cast<std::size_t>(k)]];
            for (int cn = 0; cn < 3; ++cn) {
                const Vec3& p = pos_[tri[static_cast<std::size_t>(cn)]];
                node.lo.x = std::min(node.lo.x, p.x);
                node.lo.y = std::min(node.lo.y, p.y);
                node.lo.z = std::min(node.lo.z, p.z);
                node.hi.x = std::max(node.hi.x, p.x);
                node.hi.y = std::max(node.hi.y, p.y);
                node.hi.z = std::max(node.hi.z, p.z);
            }
            const Vec3& cen = cents_[order_[static_cast<std::size_t>(k)]];
            cLo.x = std::min(cLo.x, cen.x);
            cLo.y = std::min(cLo.y, cen.y);
            cLo.z = std::min(cLo.z, cen.z);
            cHi.x = std::max(cHi.x, cen.x);
            cHi.y = std::max(cHi.y, cen.y);
            cHi.z = std::max(cHi.z, cen.z);
        }
        // Pad bounds by 1e-9 world units: a ray through a shared node
        // boundary of a zero-thickness plate has a single-point slab
        // interval that floating rounding would otherwise empty.
        node.lo = node.lo - Vec3{1e-9, 1e-9, 1e-9};
        node.hi = node.hi + Vec3{1e-9, 1e-9, 1e-9};
        const int myIndex = static_cast<int>(nodes_.size());
        nodes_.push_back(node);
        if (count <= 8) {
            nodes_[static_cast<std::size_t>(myIndex)].count = count;
            return myIndex;
        }
        const double ex = cHi.x - cLo.x;
        const double ey = cHi.y - cLo.y;
        const double ez = cHi.z - cLo.z;
        const int axis = (ex >= ey && ex >= ez) ? 0 : (ey >= ez ? 1 : 2);
        const int mid = first + count / 2;
        std::nth_element(order_.begin() + first, order_.begin() + mid, order_.begin() + first + count,
                         [&](std::uint32_t a, std::uint32_t b) {
                             const Vec3& ca = cents_[a];
                             const Vec3& cb = cents_[b];
                             const double va = axis == 0 ? ca.x : (axis == 1 ? ca.y : ca.z);
                             const double vb = axis == 0 ? cb.x : (axis == 1 ? cb.y : cb.z);
                             return va < vb;
                         });
        const int left = buildNode(first, mid - first);
        const int right = buildNode(mid, first + count - mid);
        nodes_[static_cast<std::size_t>(myIndex)].left = left;
        nodes_[static_cast<std::size_t>(myIndex)].right = right;
        nodes_[static_cast<std::size_t>(myIndex)].count = 0;
        return myIndex;
    }

    std::vector<Vec3> pos_;
    std::vector<std::array<std::uint32_t, 3>> tris_;
    std::vector<std::uint32_t> triIds_;
    std::vector<Vec3> cents_;
    std::vector<std::uint32_t> order_;
    std::vector<Node> nodes_;
};

// ------------------------------------------------------- normals (mesh-derived)
std::vector<Vec3> faceGeomUnits(const arcmesh::Mesh& mesh, std::vector<char>& zeroOut)
{
    std::vector<Vec3> units(mesh.triangles.size(), Vec3{});
    zeroOut.assign(mesh.triangles.size(), 1);
    for (std::size_t f = 0; f < mesh.triangles.size(); ++f) {
        const auto& tri = mesh.triangles[f];
        if (tri[0] >= mesh.vertices.size() || tri[1] >= mesh.vertices.size() ||
            tri[2] >= mesh.vertices.size()) {
            continue;
        }
        const Vec3 fv = arcmesh::cross(mesh.vertices[tri[1]].position -
                                           mesh.vertices[tri[0]].position,
                                       mesh.vertices[tri[2]].position -
                                           mesh.vertices[tri[0]].position);
        const double len = arcmesh::norm(fv);
        if (len > 0.0 && std::isfinite(len)) {
            units[f] = fv / len;
            zeroOut[f] = 0;
        }
    }
    return units;
}

struct AwVertices {
    std::vector<Vec3> unit; // zero vector when undefined
    std::vector<char> defined;
};

AwVertices computeAwUnits(const arcmesh::Mesh& mesh)
{
    AwVertices out;
    out.unit.assign(mesh.vertices.size(), Vec3{});
    out.defined.assign(mesh.vertices.size(), 0);
    std::vector<Vec3> sums(mesh.vertices.size(), Vec3{});
    for (const auto& tri : mesh.triangles) {
        if (tri[0] >= mesh.vertices.size() || tri[1] >= mesh.vertices.size() ||
            tri[2] >= mesh.vertices.size()) {
            continue;
        }
        const Vec3 fv = arcmesh::cross(mesh.vertices[tri[1]].position -
                                           mesh.vertices[tri[0]].position,
                                       mesh.vertices[tri[2]].position -
                                           mesh.vertices[tri[0]].position);
        for (const std::uint32_t index : tri) {
            sums[index] = sums[index] + fv;
        }
    }
    for (std::size_t i = 0; i < sums.size(); ++i) {
        const double len = arcmesh::norm(sums[i]);
        if (len > 0.0 && std::isfinite(len) && std::isfinite(sums[i].x) &&
            std::isfinite(sums[i].y) && std::isfinite(sums[i].z)) {
            out.unit[i] = sums[i] / len;
            out.defined[i] = 1;
        }
    }
    return out;
}

// AW usability gate (mirrors the overlay exactly; measurement replica).
// Reasons: 0 ok, 1 corner AW undefined, 2 interpolated AW zero, 3 geometric
// zero, 4 opposed orientation (dot <= 0), 5 non-finite.
struct AwGate {
    bool usable = false;
    int reason = 5;
    double awLen = 0.0;
    double dotAwGeom = -2.0;
    Vec3 awUnit;
};

AwGate awGate(const std::array<bool, 3>& cornerDefined, const Vec3& awRaw, const Vec3& geomRaw)
{
    AwGate gate;
    const double awLen = arcmesh::norm(awRaw);
    const double geomLen = arcmesh::norm(geomRaw);
    gate.awLen = awLen;
    const bool finite = std::isfinite(awLen) && std::isfinite(geomLen) &&
                        std::isfinite(awRaw.x) && std::isfinite(awRaw.y) &&
                        std::isfinite(awRaw.z) && std::isfinite(geomRaw.x) &&
                        std::isfinite(geomRaw.y) && std::isfinite(geomRaw.z);
    if (!finite) {
        gate.reason = 5;
        return gate;
    }
    if (!(geomLen > 0.0)) {
        gate.reason = 3;
        return gate;
    }
    if (!cornerDefined[0] || !cornerDefined[1] || !cornerDefined[2]) {
        gate.reason = 1;
        return gate;
    }
    if (!(awLen > 1e-12)) {
        gate.reason = 2;
        return gate;
    }
    gate.awUnit = awRaw / awLen;
    gate.dotAwGeom = arcmesh::dot(gate.awUnit, geomRaw / geomLen);
    if (!(gate.dotAwGeom > 0.0)) {
        gate.reason = 4;
        return gate;
    }
    gate.usable = true;
    gate.reason = 0;
    return gate;
}

// ------------------------------------------------------------- procedural RGB
Vec3 proceduralRgb(const Vec3& p)
{
    constexpr double kTwoPi = 6.2831853071795864769;
    const auto chan = [](double phase) {
        return 0.08 + 0.84 * (0.5 + 0.5 * std::sin(kTwoPi * phase));
    };
    return {chan(18.0 * p.x + 7.0 * p.y + 11.0 * p.z + 0.7 / kTwoPi),
            chan(5.0 * p.x + 21.0 * p.y + 13.0 * p.z + 2.1 / kTwoPi),
            chan(9.0 * p.x + 3.0 * p.y + 27.0 * p.z + 4.0 / kTwoPi)};
}

double rgbError(const Vec3& a, const Vec3& b)
{
    return (std::fabs(a.x - b.x) + std::fabs(a.y - b.y) + std::fabs(a.z - b.z)) / 3.0;
}

// ----------------------------------------------------------------------- rigs
struct RigFrame {
    Vec3 centre{0, 0, 0};
    double radius = 0.0;
};

RigFrame rigFrame(const arcmesh::Mesh& mesh)
{
    if (mesh.vertices.empty()) {
        throw std::runtime_error("rig needs vertices");
    }
    Vec3 lower = mesh.vertices.front().position;
    Vec3 upper = lower;
    for (const auto& v : mesh.vertices) {
        lower.x = std::min(lower.x, v.position.x);
        lower.y = std::min(lower.y, v.position.y);
        lower.z = std::min(lower.z, v.position.z);
        upper.x = std::max(upper.x, v.position.x);
        upper.y = std::max(upper.y, v.position.y);
        upper.z = std::max(upper.z, v.position.z);
    }
    RigFrame frame;
    frame.centre = (lower + upper) * 0.5;
    for (const auto& v : mesh.vertices) {
        frame.radius = std::max(frame.radius, arcmesh::norm(v.position - frame.centre));
    }
    if (!(frame.radius > 0.0)) {
        throw std::runtime_error("rig needs positive extent");
    }
    return frame;
}

arcmesh::Camera lookAtCamera(const Vec3& eye, const Vec3& centre, std::uint32_t width,
                             std::uint32_t height, double focal, std::uint64_t id)
{
    const Vec3 forward = arcmesh::normalized(centre - eye);
    Vec3 up{0.0, 1.0, 0.0};
    Vec3 right = arcmesh::cross(forward, up);
    if (arcmesh::norm(right) < 1e-6) {
        right = arcmesh::cross(forward, Vec3{1.0, 0.0, 0.0});
    }
    right = arcmesh::normalized(right);
    const Vec3 down = arcmesh::cross(forward, right);
    arcmesh::Camera camera;
    camera.id = id;
    camera.width = width;
    camera.height = height;
    camera.intrinsics.model = arcmesh::CameraModel::pinhole;
    camera.intrinsics.fx = focal;
    camera.intrinsics.fy = focal;
    camera.intrinsics.cx = 0.5 * static_cast<double>(width);
    camera.intrinsics.cy = 0.5 * static_cast<double>(height);
    camera.worldToCamera.rotation =
        arcmesh::Mat3{{right.x, right.y, right.z, down.x, down.y, down.z,
                       forward.x, forward.y, forward.z}};
    camera.worldToCamera.translation = -(camera.worldToCamera.rotation * eye);
    return camera;
}

std::vector<arcmesh::Camera> makeRig(const arcmesh::Mesh& mesh, const std::string& rig,
                                     std::uint32_t views, double elevationDeg,
                                     double azimuthPhaseDeg, const Vec3& singleDir,
                                     std::uint32_t imageSize, double coverageFraction,
                                     double distanceFactor)
{
    constexpr double kPi = 3.14159265358979323846;
    constexpr double kGoldenAngle = 2.39996322972865332;
    const RigFrame frame = rigFrame(mesh);
    const double distance = distanceFactor * frame.radius;
    const double silhouette =
        std::sqrt(distance * distance / (frame.radius * frame.radius) - 1.0);
    const double focal = coverageFraction *
                         (0.5 * static_cast<double>(imageSize)) * silhouette;
    const double phase = azimuthPhaseDeg * kPi / 180.0;
    std::vector<arcmesh::Camera> cameras;
    if (rig == "sphere") {
        if (views == 0) {
            throw std::runtime_error("sphere rig needs views");
        }
        cameras.reserve(views);
        for (std::uint32_t view = 0; view < views; ++view) {
            const double fraction =
                (static_cast<double>(view) + 0.5) / static_cast<double>(views);
            const double cosTheta = 1.0 - 2.0 * fraction;
            const double sinTheta =
                std::sqrt(std::max(0.0, 1.0 - cosTheta * cosTheta));
            const double phi = phase + static_cast<double>(view) * kGoldenAngle;
            const Vec3 direction{sinTheta * std::cos(phi), cosTheta,
                                 sinTheta * std::sin(phi)};
            cameras.push_back(lookAtCamera(frame.centre + direction * distance, frame.centre,
                                           imageSize, imageSize, focal, view + 1));
        }
        return cameras;
    }
    if (rig == "doublecone") {
        if (views == 0 || (views % 2u) != 0u) {
            throw std::runtime_error("doublecone rig needs a positive even view count");
        }
        const std::uint32_t perCone = views / 2u;
        const double el = elevationDeg * kPi / 180.0;
        for (std::uint32_t half = 0; half < 2u; ++half) {
            for (std::uint32_t i = 0; i < perCone; ++i) {
                const double az = phase + 2.0 * kPi * static_cast<double>(i) /
                                              static_cast<double>(perCone);
                const Vec3 dir = (half == 0u)
                                     ? Vec3{std::cos(el) * std::cos(az), std::sin(el),
                                            std::cos(el) * std::sin(az)}
                                     : Vec3{std::cos(el) * std::cos(az),
                                            std::cos(el) * std::sin(az), std::sin(el)};
                cameras.push_back(lookAtCamera(frame.centre + dir * distance, frame.centre,
                                               imageSize, imageSize, focal,
                                               half * perCone + i + 1u));
            }
        }
        return cameras;
    }
    if (rig == "single") {
        const Vec3 dir = arcmesh::normalized(singleDir);
        cameras.push_back(lookAtCamera(frame.centre + dir * distance, frame.centre, imageSize,
                                       imageSize, focal, 1));
        return cameras;
    }
    throw std::runtime_error("unknown rig: " + rig);
}

// ------------------------------------------- independent ray-rendered views
struct PreparedView {
    arcmesh::Camera camera;
    arcmesh::Pyramid pyramid;
    std::vector<arcmesh::SweepPixel> depthMap;
};

Vec3 pixelRayDir(const arcmesh::Camera& camera, double u, double v, Vec3& centreOut)
{
    const Vec3 centre = camera.worldToCamera.center();
    centreOut = centre;
    const auto point = arcmesh::unproject(camera, u, v, 1.0);
    return arcmesh::normalized(point.world - centre);
}

PreparedView rayRenderView(const arcmesh::Mesh& mesh, const OwnBvh& bvh,
                           const arcmesh::Camera& camera)
{
    PreparedView view;
    view.camera = camera;
    arcmesh::LinearImage image;
    image.width = camera.width;
    image.height = camera.height;
    image.rgba.assign(image.pixelCount() * 4, 0.0f);
    view.depthMap.assign(static_cast<std::size_t>(camera.width) * camera.height, {});
    const Vec3 centre = camera.worldToCamera.center();
    for (std::uint32_t y = 0; y < camera.height; ++y) {
        for (std::uint32_t x = 0; x < camera.width; ++x) {
            Vec3 c{};
            const Vec3 dir = pixelRayDir(camera, static_cast<double>(x), static_cast<double>(y), c);
            const NearestHit hit = bvh.nearest(centre, dir, 1e-9, 1e30);
            if (!hit.hit) {
                continue;
            }
            const Vec3 point = centre + dir * hit.t;
            const Vec3 colour = proceduralRgb(point);
            float* pixel = image.pixel(x, y);
            pixel[0] = static_cast<float>(colour.x);
            pixel[1] = static_cast<float>(colour.y);
            pixel[2] = static_cast<float>(colour.z);
            pixel[3] = 1.0f;
            const double camZ = camera.worldToCamera.apply(point).z;
            auto& entry = view.depthMap[static_cast<std::size_t>(y) * camera.width + x];
            entry.valid = camZ > 0.0;
            entry.depth = camZ;
            entry.inverseDepth = camZ > 0.0 ? 1.0 / camZ : 0.0;
        }
    }
    view.pyramid = arcmesh::buildPyramid(std::move(image), 32);
    (void)mesh;
    return view;
}

// ------------------------------------------------------- production replicas
bool sampleBilinearOwn(const arcmesh::LinearImage& image, double u, double v, Vec3& colour)
{
    constexpr double kEps = 1e-4;
    if (image.width == 0 || image.height == 0 || !std::isfinite(u) || !std::isfinite(v)) {
        return false;
    }
    const double maxX = static_cast<double>(image.width) - 1.0;
    const double maxY = static_cast<double>(image.height) - 1.0;
    if (u < -kEps || v < -kEps || u > maxX + kEps || v > maxY + kEps) {
        return false;
    }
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
    return true;
}

std::size_t chooseLevelOwn(const arcmesh::Pyramid& pyramid, double footprint)
{
    const double target = std::max(footprint, 1e-6);
    std::size_t best = 0;
    double bestDistance = kInf;
    for (std::size_t index = 0; index < pyramid.levels.size(); ++index) {
        const double scale = pyramid.levels[index].scaleX;
        const auto& image = pyramid.levels[index].image;
        if (!(scale > 0.0) || image.width == 0 || image.height == 0) {
            continue;
        }
        const double distance = std::fabs(std::log(scale / target));
        if (distance < bestDistance) {
            bestDistance = distance;
            best = index;
        }
    }
    return best;
}

double footprintFor(const arcmesh::Camera& camera, const Vec3& world, double u, double v,
                    const Vec3& stepU, const Vec3& stepV)
{
    double measured = 0.0;
    bool any = false;
    for (const Vec3* step : {&stepU, &stepV}) {
        const auto neighbour = arcmesh::project(camera, world + *step);
        if (!neighbour.valid) {
            continue;
        }
        const double du = neighbour.u - u;
        const double dv = neighbour.v - v;
        measured = std::max(measured, std::sqrt(du * du + dv * dv));
        any = true;
    }
    return any && measured > 0.0 ? measured : 1.0;
}

struct Candidate {
    std::uint32_t view = 0;
    double weight = 0.0;
    double incidence = 0.0;
    double footprint = 1.0;
    Vec3 colour;
};

double luminanceOf(const Vec3& c)
{
    return 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
}

// Production blend replication: best (first on ties), luminance-tolerance
// acceptance in view order, cap at maxViewsPerTexel by weight among the
// non-best. Returns false when no candidate / zero weight.
bool blendCandidates(const std::vector<Candidate>& candidates, const arcmesh::BakeOptions& options,
                     std::vector<Candidate>& acceptedOut, Vec3& blendedOut)
{
    acceptedOut.clear();
    if (candidates.empty()) {
        return false;
    }
    std::size_t bestIndex = 0;
    for (std::size_t i = 1; i < candidates.size(); ++i) {
        if (candidates[i].weight > candidates[bestIndex].weight) {
            bestIndex = i;
        }
    }
    const double bestLum = luminanceOf(candidates[bestIndex].colour);
    acceptedOut.push_back(candidates[bestIndex]);
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        if (i == bestIndex) {
            continue;
        }
        if (std::fabs(luminanceOf(candidates[i].colour) - bestLum) <= options.colourTolerance) {
            acceptedOut.push_back(candidates[i]);
        }
    }
    const std::uint32_t cap = std::max<std::uint32_t>(options.maxViewsPerTexel, 1);
    if (acceptedOut.size() > cap) {
        std::stable_sort(acceptedOut.begin() + 1, acceptedOut.end(),
                         [](const Candidate& a, const Candidate& b) { return a.weight > b.weight; });
        acceptedOut.resize(cap);
    }
    Vec3 blended{};
    double weightSum = 0.0;
    for (const auto& cand : acceptedOut) {
        blended = blended + cand.colour * cand.weight;
        weightSum += cand.weight;
    }
    if (!(weightSum > 0.0)) {
        return false;
    }
    blendedOut = blended / weightSum;
    return true;
}

// ---------------------------------------------------------------- tap support
enum class TapClass { ownTri, ownComp, foreign, none };

TapClass classifyTap(bool hit, std::uint32_t hitTri, std::uint32_t sourceTri,
                     std::uint32_t hitComp, std::uint32_t texelComp)
{
    if (!hit) {
        return TapClass::none;
    }
    if (hitTri == sourceTri) {
        return TapClass::ownTri;
    }
    if (hitComp == texelComp) {
        return TapClass::ownComp;
    }
    return TapClass::foreign;
}

struct TapSupport {
    double levelOwnTri = 0.0;
    double levelOwnComp = 0.0;
    double levelForeign = 0.0;
    double levelNone = 0.0;
    double levelBackside = 0.0;
    int baseOwnTri = 0;
    int baseOwnComp = 0;
    int baseForeign = 0;
    int baseNone = 0;
    int baseBackside = 0;
};

struct TapContext {
    const arcmesh::Mesh* mesh = nullptr;
    const OwnBvh* bvh = nullptr;
    const ComponentCensus* census = nullptr;
    const std::vector<Vec3>* faceGeomUnits = nullptr;
    const std::vector<char>* faceGeomZero = nullptr;
    const std::vector<PreparedView>* views = nullptr;
};

TapClass tapRay(const TapContext& ctx, const arcmesh::Camera& camera, double u, double v,
                std::uint32_t sourceTri, std::uint32_t texelComp, bool& backsideOut)
{
    backsideOut = false;
    Vec3 centre{};
    const Vec3 dir = pixelRayDir(camera, u, v, centre);
    const NearestHit hit = ctx.bvh->nearest(centre, dir, 1e-9, 1e30);
    std::uint32_t hitComp = kNoTri;
    if (hit.hit && ctx.census != nullptr && hit.tri < ctx.census->componentOfFace.size()) {
        hitComp = ctx.census->componentOfFace[hit.tri];
    }
    if (hit.hit && ctx.faceGeomUnits != nullptr && hit.tri < ctx.faceGeomUnits->size() &&
        !(*ctx.faceGeomZero)[hit.tri]) {
        const Vec3 point = centre + dir * hit.t;
        const Vec3 toCam = arcmesh::normalized(centre - point);
        if (arcmesh::dot((*ctx.faceGeomUnits)[hit.tri], toCam) < 0.15) {
            backsideOut = true;
        }
    }
    return classifyTap(hit.hit, hit.tri, sourceTri, hitComp, texelComp);
}

TapSupport computeTaps(const TapContext& ctx, const Vec3& world, std::uint32_t sourceTri,
                       std::uint32_t texelComp, std::size_t viewIndex, double footprint)
{
    TapSupport support;
    const PreparedView& view = (*ctx.views)[viewIndex];
    const auto& camera = view.camera;
    const auto proj = arcmesh::project(camera, world);
    if (!proj.valid) {
        support.levelNone = 1.0;
        support.baseNone = 4;
        return support;
    }
    // Level taps (bilinear weights).
    const auto& level = view.pyramid.levels[chooseLevelOwn(view.pyramid, footprint)];
    {
        const double levelU = (proj.u + 0.5) / level.scaleX - 0.5;
        const double levelV = (proj.v + 0.5) / level.scaleY - 0.5;
        const double maxX = static_cast<double>(level.image.width) - 1.0;
        const double maxY = static_cast<double>(level.image.height) - 1.0;
        const double cu = std::clamp(levelU, 0.0, maxX);
        const double cv = std::clamp(levelV, 0.0, maxY);
        const auto x0 = static_cast<std::uint32_t>(std::floor(cu));
        const auto y0 = static_cast<std::uint32_t>(std::floor(cv));
        const auto x1 = std::min(x0 + 1, level.image.width - 1);
        const auto y1 = std::min(y0 + 1, level.image.height - 1);
        const double fx = cu - static_cast<double>(x0);
        const double fy = cv - static_cast<double>(y0);
        struct Tap {
            std::uint32_t x;
            std::uint32_t y;
            double w;
        };
        const Tap taps[4] = {{x0, y0, (1.0 - fx) * (1.0 - fy)},
                             {x1, y0, fx * (1.0 - fy)},
                             {x0, y1, (1.0 - fx) * fy},
                             {x1, y1, fx * fy}};
        for (const auto& tap : taps) {
            if (!(tap.w > 0.0)) {
                continue;
            }
            const double baseU =
                (static_cast<double>(tap.x) + 0.5) * level.scaleX - 0.5;
            const double baseV =
                (static_cast<double>(tap.y) + 0.5) * level.scaleY - 0.5;
            bool backside = false;
            const TapClass cls = tapRay(ctx, camera, baseU, baseV, sourceTri, texelComp, backside);
            if (cls == TapClass::ownTri) {
                support.levelOwnTri += tap.w;
            } else if (cls == TapClass::ownComp) {
                support.levelOwnComp += tap.w;
            } else if (cls == TapClass::foreign) {
                support.levelForeign += tap.w;
            } else {
                support.levelNone += tap.w;
            }
            if (backside) {
                support.levelBackside += tap.w;
            }
        }
    }
    // Base taps (4 slots, counts).
    {
        const double maxX = static_cast<double>(camera.width) - 1.0;
        const double maxY = static_cast<double>(camera.height) - 1.0;
        const double cu = std::clamp(proj.u, 0.0, maxX);
        const double cv = std::clamp(proj.v, 0.0, maxY);
        const auto x0 = static_cast<std::uint32_t>(std::floor(cu));
        const auto y0 = static_cast<std::uint32_t>(std::floor(cv));
        const auto x1 = std::min(x0 + 1, camera.width - 1);
        const auto y1 = std::min(y0 + 1, camera.height - 1);
        const std::array<std::pair<std::uint32_t, std::uint32_t>, 4> taps{
            {{x0, y0}, {x1, y0}, {x0, y1}, {x1, y1}}};
        for (const auto& tap : taps) {
            bool backside = false;
            const TapClass cls = tapRay(ctx, camera, static_cast<double>(tap.first),
                                        static_cast<double>(tap.second), sourceTri, texelComp,
                                        backside);
            if (cls == TapClass::ownTri) {
                ++support.baseOwnTri;
            } else if (cls == TapClass::ownComp) {
                ++support.baseOwnComp;
            } else if (cls == TapClass::foreign) {
                ++support.baseForeign;
            } else {
                ++support.baseNone;
            }
            if (backside) {
                ++support.baseBackside;
            }
        }
    }
    return support;
}


// ------------------------------------------------------------- strict taps
// W102 section A counters (evaluation only). For replica-predicted
// additions: every active (positive bilinear weight) tap at the
// candidate's actual pyramid level, and every base pixel in that
// tap's pyramid block, classified by nearest-hit triangle/component
// and by hit-face incidence category. Zero-weight taps and views are
// counted and skipped, never active.
struct TapDetail {
    TapClass cls = TapClass::none;
    bool hit = false;
    bool incKnown = false;
    double incidence = 0.0; // valid only when incKnown
};

TapDetail tapRayDetail(const TapContext& ctx, const arcmesh::Camera& camera, double u, double v,
                       std::uint32_t sourceTri, std::uint32_t texelComp)
{
    TapDetail out;
    Vec3 centre{};
    const Vec3 dir = pixelRayDir(camera, u, v, centre);
    const NearestHit hit = ctx.bvh->nearest(centre, dir, 1e-9, 1e30);
    out.hit = hit.hit;
    std::uint32_t hitComp = kNoTri;
    if (hit.hit && ctx.census != nullptr && hit.tri < ctx.census->componentOfFace.size()) {
        hitComp = ctx.census->componentOfFace[hit.tri];
    }
    out.cls = classifyTap(hit.hit, hit.tri, sourceTri, hitComp, texelComp);
    if (hit.hit && ctx.faceGeomUnits != nullptr && hit.tri < ctx.faceGeomUnits->size() &&
        !(*ctx.faceGeomZero)[hit.tri]) {
        const Vec3 point = centre + dir * hit.t;
        const Vec3 toCam = arcmesh::normalized(centre - point);
        out.incKnown = true;
        out.incidence = arcmesh::dot((*ctx.faceGeomUnits)[hit.tri], toCam);
    }
    return out;
}

enum class IncCat { neg, grazing, front, unknown };

IncCat incidenceCategory(bool incKnown, double incidence)
{
    if (!incKnown) {
        return IncCat::unknown;
    }
    if (incidence < 0.0) {
        return IncCat::neg;
    }
    if (incidence < 0.15) {
        return IncCat::grazing;
    }
    return IncCat::front;
}

struct TapCounts {
    long long active = 0;
    long long ownTriFront = 0;
    long long ownTriGrazing = 0;
    long long ownTriNeg = 0;
    long long ownTriUnknownInc = 0;
    long long ownCompFront = 0;
    long long ownCompGrazing = 0;
    long long ownCompNeg = 0;
    long long ownCompUnknownInc = 0;
    long long foreignFront = 0;
    long long foreignGrazing = 0;
    long long foreignNeg = 0;
    long long foreignUnknownInc = 0;
    long long none = 0;
};

struct StrictCounters {
    TapCounts level;
    TapCounts expanded;
    long long zeroWeightTaps = 0;
    long long zeroWeightViews = 0;
    long long invalidViews = 0;
    int maxLevel = -1;
};

void addTapCount(TapCounts& counts, TapClass cls, IncCat cat)
{
    ++counts.active;
    if (cls == TapClass::none) {
        ++counts.none;
        return;
    }
    long long* slot = nullptr;
    if (cls == TapClass::ownTri) {
        slot = cat == IncCat::front    ? &counts.ownTriFront
               : cat == IncCat::grazing ? &counts.ownTriGrazing
               : cat == IncCat::neg     ? &counts.ownTriNeg
                                        : &counts.ownTriUnknownInc;
    } else if (cls == TapClass::ownComp) {
        slot = cat == IncCat::front    ? &counts.ownCompFront
               : cat == IncCat::grazing ? &counts.ownCompGrazing
               : cat == IncCat::neg     ? &counts.ownCompNeg
                                        : &counts.ownCompUnknownInc;
    } else {
        slot = cat == IncCat::front    ? &counts.foreignFront
               : cat == IncCat::grazing ? &counts.foreignGrazing
               : cat == IncCat::neg     ? &counts.foreignNeg
                                        : &counts.foreignUnknownInc;
    }
    ++(*slot);
}

void addStrictTap(StrictCounters& counters, bool expanded, TapClass cls, bool incKnown,
                  double incidence, double tapWeight)
{
    if (!(tapWeight > 0.0)) {
        ++counters.zeroWeightTaps;
        return;
    }
    addTapCount(expanded ? counters.expanded : counters.level, cls,
                incidenceCategory(incKnown, incidence));
}

// Base-pixel range covered by one level pixel: the block buildPyramid
// averaged into it (exact 2^L blocks for power-of-two images).
void pyramidBlockRange(std::uint32_t levelPixel, double scale, std::uint32_t baseSize,
                       std::uint32_t& first, std::uint32_t& last)
{
    const double step = (scale > 0.0 && std::isfinite(scale)) ? scale : 1.0;
    const double lo = std::floor(static_cast<double>(levelPixel) * step);
    const double hi = std::ceil(static_cast<double>(levelPixel + 1) * step) - 1.0;
    const double capped = baseSize == 0 ? 0.0 : static_cast<double>(baseSize - 1);
    first = static_cast<std::uint32_t>(std::clamp(lo, 0.0, capped));
    last = static_cast<std::uint32_t>(std::clamp(hi, 0.0, capped));
}

StrictCounters computeStrictTaps(const TapContext& ctx, const Vec3& world,
                                 std::uint32_t sourceTri, std::uint32_t texelComp,
                                 const std::vector<Candidate>& accepted)
{
    StrictCounters counters;
    for (const auto& cand : accepted) {
        if (!(cand.weight > 0.0)) {
            ++counters.zeroWeightViews;
            continue;
        }
        const PreparedView& view = (*ctx.views)[cand.view];
        const auto& camera = view.camera;
        const auto proj = arcmesh::project(camera, world);
        const std::size_t levelIndex = chooseLevelOwn(view.pyramid, cand.footprint);
        counters.maxLevel = std::max(counters.maxLevel, static_cast<int>(levelIndex));
        if (!proj.valid) {
            ++counters.invalidViews;
            continue;
        }
        const auto& level = view.pyramid.levels[levelIndex];
        const double levelU = (proj.u + 0.5) / level.scaleX - 0.5;
        const double levelV = (proj.v + 0.5) / level.scaleY - 0.5;
        const double maxX = static_cast<double>(level.image.width) - 1.0;
        const double maxY = static_cast<double>(level.image.height) - 1.0;
        const double cu = std::clamp(levelU, 0.0, maxX);
        const double cv = std::clamp(levelV, 0.0, maxY);
        const auto x0 = static_cast<std::uint32_t>(std::floor(cu));
        const auto y0 = static_cast<std::uint32_t>(std::floor(cv));
        const auto x1 = std::min(x0 + 1, level.image.width - 1);
        const auto y1 = std::min(y0 + 1, level.image.height - 1);
        const double fx = cu - static_cast<double>(x0);
        const double fy = cv - static_cast<double>(y0);
        struct Tap {
            std::uint32_t x;
            std::uint32_t y;
            double w;
        };
        const Tap taps[4] = {{x0, y0, (1.0 - fx) * (1.0 - fy)},
                             {x1, y0, fx * (1.0 - fy)},
                             {x0, y1, (1.0 - fx) * fy},
                             {x1, y1, fx * fy}};
        for (const auto& tap : taps) {
            if (!(tap.w > 0.0)) {
                ++counters.zeroWeightTaps;
                continue;
            }
            const double baseU =
                (static_cast<double>(tap.x) + 0.5) * level.scaleX - 0.5;
            const double baseV =
                (static_cast<double>(tap.y) + 0.5) * level.scaleY - 0.5;
            const TapDetail detail =
                tapRayDetail(ctx, camera, baseU, baseV, sourceTri, texelComp);
            addStrictTap(counters, false, detail.cls, detail.incKnown, detail.incidence, tap.w);
            std::uint32_t bx0 = 0, bx1 = 0, by0 = 0, by1 = 0;
            pyramidBlockRange(tap.x, level.scaleX, camera.width, bx0, bx1);
            pyramidBlockRange(tap.y, level.scaleY, camera.height, by0, by1);
            for (std::uint32_t by = by0; by <= by1; ++by) {
                for (std::uint32_t bx = bx0; bx <= bx1; ++bx) {
                    const TapDetail pixel = tapRayDetail(ctx, camera, static_cast<double>(bx),
                                                         static_cast<double>(by), sourceTri,
                                                         texelComp);
                    addStrictTap(counters, true, pixel.cls, pixel.incKnown, pixel.incidence,
                                 tap.w);
                }
            }
        }
    }
    return counters;
}

// ------------------------------------------------------------------- records
struct TexelRecord {
    std::int64_t x = 0;
    std::int64_t y = 0;
    std::size_t slot = 0;
    std::uint32_t sourceTri = 0;
    std::uint32_t chart = 0;
    std::uint32_t component = 0;
    double area = 0.0;
    Vec3 world;
    std::string attribution = "valid";
    int paintableGeom = 0;
    int paintableInterp = 0;
    int paintableAw = 0;
    double maxIncG = -2.0;
    double maxIncI = -2.0;
    double maxIncAw = -2.0;
    double dotNormals = -2.0;
    double dotAwGeom = -2.0;
    double awLen = 0.0;
    int awUsable = 0;
    int awFailReason = 5;
    int baseReplicaValid = 0;
    int awReplicaValid = 0;
    Vec3 truth;
    // Replica combined prediction (base path, else AW retry).
    int repValid = 0;
    std::int32_t repBestView = -1;
    int repSampleCount = 0;
    Vec3 repColour;
    std::string repAccepted; // "view:weight;..."
    int acceptedRayClear = 0;
    int acceptedCount = 0;
    // Shadow/tier inputs (FN_normal only; -1 sentinel elsewhere).
    int shadowCandidateViews = -1;
    int shadowBestCandidate = -1;
    int designatedView = -1;
    TapSupport designatedTaps;
    bool hasDesignatedTaps = false;
    // Predicted-changed measurement (sentinel when not predicted-changed).
    int predChanged = 0;
    TapSupport bestTaps;
    TapSupport aggTaps; // base counts stored as weighted means in double fields via separate below
    double aggBaseForeign = -1.0;
    double aggBaseNone = -1.0;
    double aggBaseBackside = -1.0;
    bool hasChangedTaps = false;
    StrictCounters strict;
    bool hasStrict = false;
};

double totalWorldAreaOf(const arcmesh::Mesh& mesh)
{
    double total = 0.0;
    for (const auto& tri : mesh.triangles) {
        if (tri[0] >= mesh.vertices.size() || tri[1] >= mesh.vertices.size() ||
            tri[2] >= mesh.vertices.size()) {
            continue;
        }
        const Vec3& a = mesh.vertices[tri[0]].position;
        const Vec3& b = mesh.vertices[tri[1]].position;
        const Vec3& c = mesh.vertices[tri[2]].position;
        total += 0.5 * arcmesh::norm(arcmesh::cross(b - a, c - a));
    }
    return total;
}

void writeTextureDump(const std::string& path, const arcmesh::Texture& texture)
{
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("cannot write texture dump: " + path);
    }
    const char magic[] = "W102TEX1\n";
    out.write(magic, static_cast<std::streamsize>(sizeof(magic) - 1));
    const std::uint32_t dims[2] = {texture.width, texture.height};
    out.write(reinterpret_cast<const char*>(dims), sizeof(dims));
    const std::size_t count = texture.texelCount();
    for (std::size_t i = 0; i < count; ++i) {
        const float* px = texture.rgb.data() + i * 3;
        out.write(reinterpret_cast<const char*>(px), 3 * sizeof(float));
        out.write(reinterpret_cast<const char*>(&texture.valid[i]), 1);
        out.write(reinterpret_cast<const char*>(&texture.gutter[i]), 1);
        out.write(reinterpret_cast<const char*>(&texture.sourceView[i]), sizeof(std::int32_t));
        out.write(reinterpret_cast<const char*>(&texture.sampleCount[i]), 1);
    }
    if (!out) {
        throw std::runtime_error("texture dump write failed: " + path);
    }
}

std::string bakeStatsJson(const arcmesh::BakeStats& s)
{
    std::ostringstream j;
    j << "{\"validTexels\":" << s.validTexels << ",\"gutterTexels\":" << s.gutterTexels
      << ",\"noViewTexels\":" << s.noViewTexels
      << ",\"rejectedBackface\":" << s.rejectedBackface
      << ",\"rejectedOccluded\":" << s.rejectedOccluded
      << ",\"rejectedDisagreement\":" << s.rejectedDisagreement
      << ",\"meanSampleCount\":" << jsonNumber(s.meanSampleCount)
      << ",\"seamPairs\":" << s.seamPairs
      << ",\"seamColourErrorBefore\":" << jsonNumber(s.seamColourErrorBefore)
      << ",\"seamColourError\":" << jsonNumber(s.seamColourError)
      << ",\"seconds\":" << jsonNumber(s.seconds) << "}";
    return j.str();
}

// ------------------------------------------------------------------ run mode
int runMain(const Args& args)
{
    double secRead = 0, secRender = 0, secAtlas = 0, secBake = 0, secCensus = 0, secValidate = 0;
    const auto totalStart = Clock::now();
    const std::string plyPath = args.need("ply");
    const std::string rig = args.need("rig");
    const std::uint32_t viewsReq = static_cast<std::uint32_t>(std::stoul(args.get("views", "0")));
    const double elevationDeg = std::stod(args.get("elevation-deg", "40"));
    const double azimuthPhaseDeg = std::stod(args.get("azimuth-phase-deg", "211"));
    const double targetCoveredTexels = std::stod(args.get("target-covered-texels", "131072"));
    const Vec3 singleDir = parseDir(args.get("dir", "0,0,1"));
    const std::uint32_t imageSize =
        static_cast<std::uint32_t>(std::stoul(args.get("image-size", "512")));
    const double coverageFraction = std::stod(args.get("coverage-fraction", "0.7"));
    const double distanceFactor = std::stod(args.get("distance-factor", "3"));
    const std::uint32_t atlasCap = static_cast<std::uint32_t>(std::stoul(args.get("atlas-cap", "2048")));
    const std::uint32_t gutter = static_cast<std::uint32_t>(std::stoul(args.get("gutter", "4")));
    const std::uint64_t bruteStride = std::stoull(args.get("brute-stride", "6311"));

    auto t0 = Clock::now();
    const arcmesh::PlyReadResult read = arcmesh::readPly(plyPath);
    const arcmesh::Mesh& mesh = read.mesh;
    const ComponentCensus census = censusComponents(mesh);
    std::vector<char> faceGeomZero;
    const std::vector<Vec3> faceGeomUnit = faceGeomUnits(mesh, faceGeomZero);
    const AwVertices awVerts = computeAwUnits(mesh);
    std::uint64_t awZeroVertices = 0;
    for (char d : awVerts.defined) {
        if (!d) {
            ++awZeroVertices;
        }
    }
    secRead = secondsSince(t0);

    t0 = Clock::now();
    OwnBvh ownBvh;
    ownBvh.build(mesh);
    const std::vector<arcmesh::Camera> cameras =
        makeRig(mesh, rig, viewsReq, elevationDeg, azimuthPhaseDeg, singleDir, imageSize,
                coverageFraction, distanceFactor);
    std::vector<PreparedView> views;
    views.reserve(cameras.size());
    for (const arcmesh::Camera& camera : cameras) {
        views.push_back(rayRenderView(mesh, ownBvh, camera));
    }
    secRender = secondsSince(t0);

    // Brute-force validation of the own BVH on a flattened pixel-ray sample.
    t0 = Clock::now();
    std::uint64_t validateRays = 0;
    std::uint64_t validateMismatches = 0;
    std::uint64_t validateHitMismatches = 0;
    std::uint64_t validateTriOnlyMismatches = 0;
    double validateMaxTDiff = 0.0;
    {
        const std::uint64_t perView = static_cast<std::uint64_t>(imageSize) * imageSize;
        const std::uint64_t total = perView * views.size();
        const std::uint64_t step = std::max<std::uint64_t>(bruteStride, 1);
        for (std::uint64_t flat = 0; flat < total; flat += step) {
            const std::size_t vi = static_cast<std::size_t>(flat / perView);
            const std::uint64_t px = flat % perView;
            const std::uint32_t x = static_cast<std::uint32_t>(px % imageSize);
            const std::uint32_t y = static_cast<std::uint32_t>(px / imageSize);
            Vec3 centre{};
            const Vec3 dir = pixelRayDir(views[vi].camera, static_cast<double>(x),
                                         static_cast<double>(y), centre);
            const NearestHit fast = ownBvh.nearest(centre, dir, 1e-9, 1e30);
            const NearestHit slow = bruteNearest(mesh, centre, dir, 1e-9, 1e30);
            ++validateRays;
            bool mismatch = false;
            if (fast.hit != slow.hit) {
                mismatch = true;
                ++validateHitMismatches;
            } else if (fast.hit) {
                const double tdiff = std::fabs(fast.t - slow.t);
                validateMaxTDiff = std::max(validateMaxTDiff, tdiff);
                if (tdiff > 1e-6 + 1e-9 * std::fabs(slow.t)) {
                    mismatch = true;
                } else if (fast.tri != slow.tri) {
                    ++validateTriOnlyMismatches;
                }
            }
            if (mismatch) {
                ++validateMismatches;
                if (validateMismatches <= 5) {
                    std::cerr << "brute mismatch view=" << vi << " x=" << x << " y=" << y
                              << " fastHit=" << fast.hit << " fastT=" << fast.t
                              << " fastTri=" << fast.tri << " slowHit=" << slow.hit
                              << " slowT=" << slow.t << " slowTri=" << slow.tri << "\n";
                    if (slow.hit) {
                        ownBvh.debugMiss(centre, dir, centre + dir * slow.t);
                    }
                }
            }
        }
    }
    secValidate = secondsSince(t0);

    const double meshWorldArea = totalWorldAreaOf(mesh);
    if (!(meshWorldArea > 0.0)) {
        throw std::runtime_error("mesh has zero world area");
    }
    const double texelsPerUnit = std::sqrt(targetCoveredTexels / meshWorldArea);

    t0 = Clock::now();
    arcmesh::AtlasOptions atlasOptions;
    atlasOptions.targetAtlasSize = atlasCap;
    atlasOptions.gutter = gutter;
    atlasOptions.texelsPerUnit = texelsPerUnit;
    const arcmesh::AtlasLayout layout = arcmesh::buildAtlasCompact(mesh, atlasOptions);
    std::string atlasError;
    if (!arcmesh::validateAtlas(layout, &atlasError)) {
        throw std::runtime_error("atlas invalid: " + atlasError);
    }
    secAtlas = secondsSince(t0);

    std::vector<arcmesh::BakeSourceView> sources;
    sources.reserve(views.size());
    for (const PreparedView& view : views) {
        arcmesh::BakeSourceView source;
        source.camera = view.camera;
        source.pyramid = &view.pyramid;
        source.depthMap = view.depthMap.empty() ? nullptr : view.depthMap.data();
        source.confidence = nullptr;
        source.exposureScale = 1.0;
        sources.push_back(source);
    }

    t0 = Clock::now();
    arcmesh::BakeOptions bakeOptionsPre;
    bakeOptionsPre.gutterDilation = gutter;
    bakeOptionsPre.levelSeams = false;
    arcmesh::BakeStats statsPre;
    const arcmesh::Texture texturePre = arcmesh::bakeTexture(
        mesh, layout, sources.data(), sources.size(), bakeOptionsPre, &statsPre);
    arcmesh::BakeOptions bakeOptionsSeam;
    bakeOptionsSeam.gutterDilation = gutter;
    bakeOptionsSeam.levelSeams = true;
    arcmesh::BakeStats statsSeam;
    const arcmesh::Texture textureSeam = arcmesh::bakeTexture(
        mesh, layout, sources.data(), sources.size(), bakeOptionsSeam, &statsSeam);
    secBake = secondsSince(t0);

    const std::string dumpPath = args.get("texture-dump", "");
    if (!dumpPath.empty()) {
        writeTextureDump(dumpPath, textureSeam);
    }

    // --------------------------------------------------------------- census
    t0 = Clock::now();
    arcmesh::TriangleBvh prodBvh;
    prodBvh.build(mesh);
    TapContext tapCtx;
    tapCtx.mesh = &mesh;
    tapCtx.bvh = &ownBvh;
    tapCtx.census = &census;
    tapCtx.faceGeomUnits = &faceGeomUnit;
    tapCtx.faceGeomZero = &faceGeomZero;
    tapCtx.views = &views;

    const arcmesh::BakeOptions replicaOptions; // production defaults
    const std::size_t viewCount = sources.size();
    std::vector<std::uint8_t> covered(static_cast<std::size_t>(layout.width) * layout.height, 0);
    std::vector<TexelRecord> records;
    records.reserve(140000);

    struct ViewEval {
        bool projValid = false;
        bool inImage = false;
        double u = 0.0;
        double v = 0.0;
        double depth = 0.0;
        double incG = -2.0;
        double incI = -2.0;
        double incAw = -2.0;
        arcmesh::Visibility reasonI = arcmesh::Visibility::backface;
        arcmesh::Visibility reasonG = arcmesh::Visibility::backface;
        arcmesh::Visibility reasonAw = arcmesh::Visibility::backface;
        bool rayClear = false;
        bool rayComputed = false;
        double footprint = 1.0;
        bool footprintDone = false;
    };

    for (std::size_t slot = 0; slot < layout.triangles.size(); ++slot) {
        const auto& uvTriangle = layout.triangles[slot];
        const auto& corner0 = layout.vertices[uvTriangle[0]];
        const auto& corner1 = layout.vertices[uvTriangle[1]];
        const auto& corner2 = layout.vertices[uvTriangle[2]];
        const double ax = corner0.uv.u;
        const double ay = corner0.uv.v;
        const double bx = corner1.uv.u;
        const double by = corner1.uv.v;
        const double cx = corner2.uv.u;
        const double cy = corner2.uv.v;
        const double determinant = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay);
        if (!(std::fabs(determinant) > 0.0)) {
            continue;
        }
        const double invDet = 1.0 / determinant;
        const Vec3 position0 = mesh.vertices[corner0.sourceVertex].position;
        const Vec3 position1 = mesh.vertices[corner1.sourceVertex].position;
        const Vec3 position2 = mesh.vertices[corner2.sourceVertex].position;
        const Vec3 normal0 = mesh.vertices[corner0.sourceVertex].normal;
        const Vec3 normal1 = mesh.vertices[corner1.sourceVertex].normal;
        const Vec3 normal2 = mesh.vertices[corner2.sourceVertex].normal;
        const Vec3 edge1 = position1 - position0;
        const Vec3 edge2 = position2 - position0;
        const Vec3 geometricNormal = arcmesh::cross(edge1, edge2);
        const double geomLen = arcmesh::norm(geometricNormal);
        const Vec3 geomUnit = geomLen > 0.0 ? geometricNormal / geomLen : Vec3{};
        const std::uint32_t sourceTri =
            slot < layout.chartTriangles.size() ? layout.chartTriangles[slot] : kNoTri;
        std::uint32_t chart = kNoTri;
        if (sourceTri != kNoTri && sourceTri < layout.sourceChart.size()) {
            chart = layout.sourceChart[sourceTri];
        }
        const auto worldStep = [&](double du, double dv) {
            const double baryB = (du * (cy - ay) - dv * (cx - ax)) * invDet;
            const double baryC = (dv * (bx - ax) - du * (by - ay)) * invDet;
            return edge1 * baryB + edge2 * baryC;
        };
        const Vec3 stepU = worldStep(1.0 / static_cast<double>(layout.width), 0.0);
        const Vec3 stepV = worldStep(0.0, 1.0 / static_cast<double>(layout.height));
        const double texelArea = arcmesh::norm(arcmesh::cross(stepU, stepV));

        const double minU = std::min(ax, std::min(bx, cx));
        const double maxU = std::max(ax, std::max(bx, cx));
        const double minV = std::min(ay, std::min(by, cy));
        const double maxV = std::max(ay, std::max(by, cy));
        const auto firstX = static_cast<std::int64_t>(
            std::floor(minU * static_cast<double>(layout.width) - 0.5));
        const auto lastX = static_cast<std::int64_t>(
            std::ceil(maxU * static_cast<double>(layout.width) - 0.5));
        const auto firstY = static_cast<std::int64_t>(
            std::floor(minV * static_cast<double>(layout.height) - 0.5));
        const auto lastY = static_cast<std::int64_t>(
            std::ceil(maxV * static_cast<double>(layout.height) - 0.5));

        for (std::int64_t y = std::max<std::int64_t>(firstY, 0);
             y <= std::min<std::int64_t>(lastY, static_cast<std::int64_t>(layout.height) - 1);
             ++y) {
            const double vCoord = (static_cast<double>(y) + 0.5) / static_cast<double>(layout.height);
            for (std::int64_t x = std::max<std::int64_t>(firstX, 0);
                 x <= std::min<std::int64_t>(lastX, static_cast<std::int64_t>(layout.width) - 1);
                 ++x) {
                const double uCoord =
                    (static_cast<double>(x) + 0.5) / static_cast<double>(layout.width);
                const double baryB = ((cy - ay) * (uCoord - ax) - (cx - ax) * (vCoord - ay)) * invDet;
                const double baryC = ((bx - ax) * (vCoord - ay) - (by - ay) * (uCoord - ax)) * invDet;
                const double baryA = 1.0 - baryB - baryC;
                if (!(baryA >= 0.0) || !(baryB >= 0.0) || !(baryC >= 0.0)) {
                    continue;
                }
                const std::size_t texel =
                    static_cast<std::size_t>(y) * layout.width + static_cast<std::size_t>(x);
                if (covered[texel] != 0) {
                    continue;
                }
                covered[texel] = 1;

                TexelRecord rec;
                rec.x = x;
                rec.y = y;
                rec.slot = slot;
                rec.sourceTri = sourceTri;
                rec.chart = chart;
                rec.component = (sourceTri != kNoTri && sourceTri < census.componentOfFace.size())
                                    ? census.componentOfFace[sourceTri]
                                    : 0;
                rec.area = texelArea;
                rec.world = position0 * baryA + position1 * baryB + position2 * baryC;

                Vec3 interpolated = normal0 * baryA + normal1 * baryB + normal2 * baryC;
                const double interpLen = arcmesh::norm(interpolated);
                if (interpLen > 0.0) {
                    interpolated = interpolated / interpLen;
                } else {
                    interpolated = geomUnit;
                }
                rec.dotNormals = (geomLen > 0.0 && interpLen > 0.0)
                                     ? arcmesh::dot(interpolated, geomUnit)
                                     : -2.0;

                const std::array<bool, 3> cornerDefined{
                    {awVerts.defined[corner0.sourceVertex] != 0,
                     awVerts.defined[corner1.sourceVertex] != 0,
                     awVerts.defined[corner2.sourceVertex] != 0}};
                const Vec3 awRaw = awVerts.unit[corner0.sourceVertex] * baryA +
                                   awVerts.unit[corner1.sourceVertex] * baryB +
                                   awVerts.unit[corner2.sourceVertex] * baryC;
                const AwGate gate = awGate(cornerDefined, awRaw, geometricNormal);
                rec.awLen = gate.awLen;
                rec.dotAwGeom = gate.dotAwGeom;
                rec.awUsable = gate.usable ? 1 : 0;
                rec.awFailReason = gate.reason;

                arcmesh::VisibilityContext context;
                context.mesh = &prodBvh;
                context.surface = &mesh;
                context.skipTriangle = sourceTri;

                std::vector<ViewEval> evals(viewCount);
                bool paintGeom = false;
                bool paintInterp = false;
                bool paintAw = false;
                bool anyFacingGeom = false;
                bool anyFacingGeomClear = false;
                for (std::size_t vi = 0; vi < viewCount; ++vi) {
                    ViewEval& ev = evals[vi];
                    const auto& view = views[vi];
                    const auto proj = arcmesh::project(view.camera, rec.world);
                    ev.projValid = proj.valid && proj.depth > 0.0;
                    ev.u = proj.u;
                    ev.v = proj.v;
                    ev.depth = proj.depth;
                    ev.inImage = ev.projValid && arcmesh::inImage(view.camera, proj.u, proj.v);
                    if (ev.inImage) {
                        const Vec3 toCam = view.camera.worldToCamera.center() - rec.world;
                        const double dist = arcmesh::norm(toCam);
                        if (dist > 0.0) {
                            const Vec3 toCamUnit = toCam / dist;
                            if (geomLen > 0.0) {
                                ev.incG = arcmesh::dot(geomUnit, toCamUnit);
                            }
                            if (interpLen > 0.0 || geomLen > 0.0) {
                                ev.incI = arcmesh::dot(interpolated, toCamUnit);
                            }
                            if (gate.awLen > 0.0) {
                                ev.incAw = arcmesh::dot(awRaw / gate.awLen, toCamUnit);
                            }
                            const bool wantRay = ev.incG >= 0.15 || ev.incI >= 0.15 ||
                                                 ev.incAw >= 0.15;
                            if (wantRay) {
                                ev.rayClear = ownBvh.clearExcept(
                                    rec.world, toCamUnit, 1e-6 * dist, dist, sourceTri);
                                ev.rayComputed = true;
                            }
                        }
                    }
                    ev.reasonI = arcmesh::testVisibility(sources[vi], rec.world, interpolated,
                                                         replicaOptions, &context);
                    ev.reasonG = arcmesh::testVisibility(sources[vi], rec.world, geomUnit,
                                                         replicaOptions, &context);
                    ev.reasonAw = gate.awLen > 0.0
                                      ? arcmesh::testVisibility(sources[vi], rec.world,
                                                              awRaw / gate.awLen, replicaOptions,
                                                              &context)
                                      : arcmesh::Visibility::backface;
                    if (ev.inImage && ev.rayComputed && ev.rayClear) {
                        if (ev.incG >= 0.15) {
                            paintGeom = true;
                        }
                        if (ev.incI >= 0.15) {
                            paintInterp = true;
                        }
                        if (gate.usable && ev.incAw >= 0.15) {
                            paintAw = true;
                        }
                    }
                    if (ev.inImage && ev.incG >= 0.15) {
                        anyFacingGeom = true;
                        if (ev.rayComputed && ev.rayClear) {
                            anyFacingGeomClear = true;
                        }
                    }
                    if (ev.incG > rec.maxIncG) {
                        rec.maxIncG = ev.incG;
                    }
                    if (ev.incI > rec.maxIncI) {
                        rec.maxIncI = ev.incI;
                    }
                    if (ev.incAw > rec.maxIncAw) {
                        rec.maxIncAw = ev.incAw;
                    }
                }
                rec.paintableGeom = paintGeom ? 1 : 0;
                rec.paintableInterp = paintInterp ? 1 : 0;
                rec.paintableAw = paintAw ? 1 : 0;

                const auto ensureFootprint = [&](std::size_t vi) {
                    ViewEval& ev = evals[vi];
                    if (!ev.footprintDone) {
                        ev.footprint = footprintFor(views[vi].camera, rec.world, ev.u, ev.v,
                                                    stepU, stepV);
                        ev.footprintDone = true;
                    }
                };
                const auto sampleAt = [&](std::size_t vi, Vec3& colourOut) {
                    ViewEval& ev = evals[vi];
                    ensureFootprint(vi);
                    const auto& pyramid = views[vi].pyramid;
                    const auto& level = pyramid.levels[chooseLevelOwn(pyramid, ev.footprint)];
                    const double levelU = (ev.u + 0.5) / level.scaleX - 0.5;
                    const double levelV = (ev.v + 0.5) / level.scaleY - 0.5;
                    return sampleBilinearOwn(level.image, levelU, levelV, colourOut);
                };

                // Baseline replica candidates.
                std::vector<Candidate> baseCands;
                for (std::size_t vi = 0; vi < viewCount; ++vi) {
                    const ViewEval& ev = evals[vi];
                    if (ev.reasonI != arcmesh::Visibility::visible) {
                        continue;
                    }
                    const double weight = ev.incI; // confidence is null in W101 views
                    if (!(weight >= replicaOptions.minViewWeight)) {
                        continue;
                    }
                    Vec3 colour;
                    if (!sampleAt(vi, colour)) {
                        continue;
                    }
                    baseCands.push_back(
                        {static_cast<std::uint32_t>(vi), weight, ev.incI, evals[vi].footprint,
                         colour * sources[vi].exposureScale});
                }
                std::vector<Candidate> baseAccepted;
                Vec3 baseBlended;
                const bool baseOk = blendCandidates(baseCands, replicaOptions, baseAccepted,
                                                    baseBlended);
                rec.baseReplicaValid = baseOk ? 1 : 0;

                // AW retry replica (only when baseline has no candidate).
                std::vector<Candidate> awCands;
                std::vector<Candidate> awAccepted;
                Vec3 awBlended;
                bool awOk = false;
                if (baseCands.empty() && gate.usable) {
                    for (std::size_t vi = 0; vi < viewCount; ++vi) {
                        const ViewEval& ev = evals[vi];
                        if (!ev.projValid || !ev.inImage) {
                            continue;
                        }
                        if (!(ev.incG >= replicaOptions.minIncidenceCos)) {
                            continue;
                        }
                        if (ev.reasonAw != arcmesh::Visibility::visible) {
                            continue;
                        }
                        const double weight = ev.incAw;
                        if (!(weight >= replicaOptions.minViewWeight)) {
                            continue;
                        }
                        Vec3 colour;
                        if (!sampleAt(vi, colour)) {
                            continue;
                        }
                        awCands.push_back({static_cast<std::uint32_t>(vi), weight, ev.incAw,
                                           evals[vi].footprint,
                                           colour * sources[vi].exposureScale});
                    }
                    awOk = blendCandidates(awCands, replicaOptions, awAccepted, awBlended);
                }
                rec.awReplicaValid = awOk ? 1 : 0;

                const bool combinedOk = baseOk || awOk;
                rec.repValid = combinedOk ? 1 : 0;
                const std::vector<Candidate>& combinedAccepted = baseOk ? baseAccepted : awAccepted;
                if (combinedOk) {
                    rec.repBestView = static_cast<std::int32_t>(combinedAccepted.front().view);
                    rec.repSampleCount = static_cast<int>(combinedAccepted.size());
                    rec.repColour = baseOk ? baseBlended : awBlended;
                    std::ostringstream accText;
                    accText << std::setprecision(9);
                    for (std::size_t i = 0; i < combinedAccepted.size(); ++i) {
                        if (i != 0) {
                            accText << ";";
                        }
                        accText << combinedAccepted[i].view << ":" << combinedAccepted[i].weight;
                    }
                    rec.repAccepted = accText.str();
                    rec.acceptedCount = static_cast<int>(combinedAccepted.size());
                    int clearCount = 0;
                    for (const auto& cand : combinedAccepted) {
                        const ViewEval& ev = evals[cand.view];
                        if (ev.rayComputed && ev.rayClear) {
                            ++clearCount;
                        }
                    }
                    rec.acceptedRayClear = clearCount;
                }

                // Attribution (baseline replica path; variant-independent).
                if (baseOk) {
                    rec.attribution = "valid";
                } else if (paintGeom && !paintInterp) {
                    rec.attribution = "FN_normal";
                } else if (!paintGeom) {
                    rec.attribution = anyFacingGeom && !anyFacingGeomClear
                                          ? "G_occluded_all_facing"
                                          : "G_facing_geom_all";
                } else {
                    rec.attribution = "FN_other";
                }

                // Tier inputs for FN_normal texels (W100 definitions).
                if (rec.attribution == "FN_normal") {
                    int shadowCands = 0;
                    int designated = -1;
                    double designatedInc = -2.0;
                    bool designatedIsShadow = false;
                    for (std::size_t vi = 0; vi < viewCount; ++vi) {
                        const ViewEval& ev = evals[vi];
                        const bool geomPaintable = ev.inImage && ev.rayComputed && ev.rayClear &&
                                                   ev.incG >= 0.15;
                        if (!geomPaintable) {
                            continue;
                        }
                        if (ev.incG > designatedInc) {
                            designatedInc = ev.incG;
                            designated = static_cast<int>(vi);
                        }
                        bool shadow = false;
                        if (ev.reasonG == arcmesh::Visibility::visible &&
                            ev.incG >= replicaOptions.minViewWeight) {
                            Vec3 colour;
                            shadow = sampleAt(vi, colour);
                        }
                        if (shadow) {
                            ++shadowCands;
                        }
                    }
                    rec.shadowCandidateViews = shadowCands;
                    rec.designatedView = designated;
                    if (designated >= 0) {
                        const ViewEval& dev = evals[static_cast<std::size_t>(designated)];
                        Vec3 colour;
                        designatedIsShadow =
                            dev.reasonG == arcmesh::Visibility::visible &&
                            dev.incG >= replicaOptions.minViewWeight && sampleAt(
                                static_cast<std::size_t>(designated), colour);
                        ensureFootprint(static_cast<std::size_t>(designated));
                        rec.designatedTaps = computeTaps(
                            tapCtx, rec.world, sourceTri, rec.component,
                            static_cast<std::size_t>(designated), dev.footprint);
                        rec.hasDesignatedTaps = true;
                    }
                    rec.shadowBestCandidate = designatedIsShadow ? 1 : 0;
                }

                // Predicted-changed tap measurement.
                rec.truth = proceduralRgb(rec.world);
                if (!baseOk && awOk) {
                    rec.predChanged = 1;
                    double weightSum = 0.0;
                    for (const auto& cand : awAccepted) {
                        weightSum += cand.weight;
                    }
                    TapSupport agg;
                    double aggBaseF = 0.0;
                    double aggBaseN = 0.0;
                    double aggBaseB = 0.0;
                    bool first = true;
                    for (const auto& cand : awAccepted) {
                        const TapSupport taps = computeTaps(tapCtx, rec.world, sourceTri,
                                                            rec.component, cand.view,
                                                            cand.footprint);
                        if (first) {
                            rec.bestTaps = taps;
                            first = false;
                        }
                        const double w = weightSum > 0.0 ? cand.weight / weightSum : 0.0;
                        agg.levelOwnTri += w * taps.levelOwnTri;
                        agg.levelOwnComp += w * taps.levelOwnComp;
                        agg.levelForeign += w * taps.levelForeign;
                        agg.levelNone += w * taps.levelNone;
                        agg.levelBackside += w * taps.levelBackside;
                        aggBaseF += w * static_cast<double>(taps.baseForeign);
                        aggBaseN += w * static_cast<double>(taps.baseNone);
                        aggBaseB += w * static_cast<double>(taps.baseBackside);
                    }
                    rec.aggTaps = agg;
                    rec.aggBaseForeign = aggBaseF;
                    rec.aggBaseNone = aggBaseN;
                    rec.aggBaseBackside = aggBaseB;
                    rec.hasChangedTaps = true;
                    rec.strict = computeStrictTaps(tapCtx, rec.world, sourceTri,
                                                   rec.component, awAccepted);
                    rec.hasStrict = true;
                }

                records.push_back(std::move(rec));
            }
        }
    }
    secCensus = secondsSince(t0);

    // ------------------------------------------------------------ CSV output
    const std::string csvPath = args.get("texel-csv", "");
    auto colourOf = [](const arcmesh::Texture& tex, std::size_t idx) {
        const float* px = tex.rgb.data() + idx * 3;
        return Vec3{px[0], px[1], px[2]};
    };
    std::uint64_t censusFn = 0, censusGFacing = 0, censusGOccluded = 0, censusFOther = 0;
    std::uint64_t censusPredChanged = 0, censusPredChangedFn = 0;
    std::uint64_t censusAwUnusableFn = 0;
    double areaCovered = 0.0;
    std::ofstream csv;
    if (!csvPath.empty()) {
        csv.open(csvPath, std::ios::binary | std::ios::trunc);
        if (!csv) {
            throw std::runtime_error("cannot write texel csv: " + csvPath);
        }
        csv << "x,y,slot,source_triangle,chart,component_id,area,world_x,world_y,world_z,"
               "attribution,paintable_geom,paintable_interp,paintable_aw,"
               "max_inc_g,max_inc_i,max_inc_aw,dot_normals,dot_aw_geom,aw_len,aw_usable,aw_fail_reason,"
               "base_replica_valid,aw_replica_valid,"
               "valid_pre,srcview_pre,samplecount_pre,r_pre,g_pre,b_pre,err_pre,"
               "valid_seam,srcview_seam,samplecount_seam,r_seam,g_seam,b_seam,err_seam,"
               "truth_r,truth_g,truth_b,"
               "shadow_candidate_views,shadow_best_candidate,designated_view,"
               "tapd_level_own_tri,tapd_level_own_comp,tapd_level_foreign,tapd_level_none,tapd_level_backside,"
               "tapd_base_own_tri,tapd_base_own_comp,tapd_base_foreign,tapd_base_none,tapd_base_backside,"
               "pred_changed,rep_best_view,rep_samplecount,rep_r,rep_g,rep_b,rep_accepted,"
               "accepted_rayclear_count,accepted_count,"
               "besttap_level_foreign,besttap_level_none,besttap_level_backside,besttap_level_own_tri,besttap_level_own_comp,"
               "besttap_base_foreign,besttap_base_none,besttap_base_backside,"
               "aggtap_level_foreign,aggtap_level_none,aggtap_level_backside,aggtap_level_own_tri,aggtap_level_own_comp,"
               "aggtap_base_foreign,aggtap_base_none,aggtap_base_backside,"
               "strict_active_level,strict_zero_weight_taps,strict_zero_weight_views,"
               "strict_invalid_views,strict_max_level,"
               "strict_level_owntri_front,strict_level_owntri_grazing,"
               "strict_level_owntri_neg,strict_level_owntri_unknowninc,"
               "strict_level_owncomp_front,strict_level_owncomp_grazing,"
               "strict_level_owncomp_neg,strict_level_owncomp_unknowninc,"
               "strict_level_foreign_front,strict_level_foreign_grazing,"
               "strict_level_foreign_neg,strict_level_foreign_unknowninc,"
               "strict_level_none,"
               "strict_expanded_active,strict_expanded_owntri_front,"
               "strict_expanded_owntri_grazing,strict_expanded_owntri_neg,"
               "strict_expanded_owntri_unknowninc,strict_expanded_owncomp_front,"
               "strict_expanded_owncomp_grazing,strict_expanded_owncomp_neg,"
               "strict_expanded_owncomp_unknowninc,strict_expanded_foreign_front,"
               "strict_expanded_foreign_grazing,strict_expanded_foreign_neg,"
               "strict_expanded_foreign_unknowninc,strict_expanded_none\n";
    }
    // Replica parity against this variant's actual pre-seam texture.
    std::uint64_t parityMismatchTexels = 0;
    std::uint64_t parityMismatchChanged = 0;
    std::uint64_t parityMismatchValid = 0;
    std::uint64_t parityMismatchSource = 0;
    std::uint64_t parityMismatchSample = 0;
    std::uint64_t parityMismatchColour = 0;
    for (const auto& rec : records) {
        const std::size_t idx =
            static_cast<std::size_t>(rec.y) * layout.width + static_cast<std::size_t>(rec.x);
        const Vec3 preColour = colourOf(texturePre, idx);
        const Vec3 seamColour = colourOf(textureSeam, idx);
        const int validPre = texturePre.valid[idx] != 0 ? 1 : 0;
        const int validSeam = textureSeam.valid[idx] != 0 ? 1 : 0;
        const double errPre = validPre ? rgbError(preColour, rec.truth) : -1.0;
        const double errSeam = validSeam ? rgbError(seamColour, rec.truth) : -1.0;

        // Predicted colour for THIS variant.
        const bool predictedValid = kOverlayLike ? (rec.repValid != 0)
                                                        : (rec.baseReplicaValid != 0);
        bool mismatch = false;
        if (predictedValid != (validPre != 0)) {
            ++parityMismatchValid;
            mismatch = true;
        } else if (predictedValid) {
            if (texturePre.sourceView[idx] != rec.repBestView && kOverlayLike) {
                ++parityMismatchSource;
                mismatch = true;
            }
            // For the base variant the combined replica may be the AW retry
            // prediction on texels the base bake leaves empty; source/colour
            // parity for base is checked against the base replica below via
            // valid flags only, plus rep fields recorded for base-valid rows.
            if (!kOverlayLike && rec.baseReplicaValid != 0) {
                // Base-valid rows: rep fields are the base blended result.
                if (texturePre.sourceView[idx] != rec.repBestView) {
                    ++parityMismatchSource;
                    mismatch = true;
                }
                if (texturePre.sampleCount[idx] != rec.repSampleCount) {
                    ++parityMismatchSample;
                    mismatch = true;
                }
                const double dc = rgbError(preColour, rec.repColour);
                if (dc > 1e-5) {
                    ++parityMismatchColour;
                    mismatch = true;
                }
            }
            if (kOverlayLike) {
                if (texturePre.sampleCount[idx] != rec.repSampleCount) {
                    ++parityMismatchSample;
                    mismatch = true;
                }
                const double dc = rgbError(preColour, rec.repColour);
                if (dc > 1e-5) {
                    ++parityMismatchColour;
                    mismatch = true;
                }
            }
        }
        if (mismatch) {
            ++parityMismatchTexels;
            if (rec.predChanged != 0) {
                ++parityMismatchChanged;
            }
        }

        if (rec.attribution == "FN_normal") {
            ++censusFn;
            if (rec.predChanged != 0) {
                ++censusPredChangedFn;
            }
            if (!rec.awUsable) {
                ++censusAwUnusableFn;
            }
        } else if (rec.attribution == "G_facing_geom_all") {
            ++censusGFacing;
        } else if (rec.attribution == "G_occluded_all_facing") {
            ++censusGOccluded;
        } else if (rec.attribution == "FN_other") {
            ++censusFOther;
        }
        if (rec.predChanged != 0) {
            ++censusPredChanged;
        }
        areaCovered += rec.area;

        if (csv) {
            csv << rec.x << "," << rec.y << "," << rec.slot << "," << rec.sourceTri << ","
                << rec.chart << "," << rec.component << "," << std::setprecision(12) << rec.area
                << "," << rec.world.x << "," << rec.world.y << "," << rec.world.z << ","
                << rec.attribution << "," << rec.paintableGeom << "," << rec.paintableInterp << ","
                << rec.paintableAw << "," << std::setprecision(10) << rec.maxIncG << ","
                << rec.maxIncI << "," << rec.maxIncAw << "," << rec.dotNormals << ","
                << rec.dotAwGeom << "," << rec.awLen << "," << rec.awUsable << ","
                << rec.awFailReason << "," << rec.baseReplicaValid << "," << rec.awReplicaValid
                << "," << validPre << "," << texturePre.sourceView[idx] << ","
                << static_cast<int>(texturePre.sampleCount[idx]) << "," << std::setprecision(9)
                << preColour.x << "," << preColour.y << "," << preColour.z << "," << errPre << ","
                << validSeam << "," << textureSeam.sourceView[idx] << ","
                << static_cast<int>(textureSeam.sampleCount[idx]) << "," << seamColour.x << ","
                << seamColour.y << "," << seamColour.z << "," << errSeam << "," << rec.truth.x
                << "," << rec.truth.y << "," << rec.truth.z << "," << rec.shadowCandidateViews
                << "," << rec.shadowBestCandidate << "," << rec.designatedView << ",";
            if (rec.hasDesignatedTaps) {
                csv << rec.designatedTaps.levelOwnTri << "," << rec.designatedTaps.levelOwnComp
                    << "," << rec.designatedTaps.levelForeign << "," << rec.designatedTaps.levelNone
                    << "," << rec.designatedTaps.levelBackside << "," << rec.designatedTaps.baseOwnTri
                    << "," << rec.designatedTaps.baseOwnComp << ","
                    << rec.designatedTaps.baseForeign << "," << rec.designatedTaps.baseNone << ","
                    << rec.designatedTaps.baseBackside << ",";
            } else {
                csv << "-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,";
            }
            csv << rec.predChanged << "," << rec.repBestView << "," << rec.repSampleCount << ","
                << rec.repColour.x << "," << rec.repColour.y << "," << rec.repColour.z << ","
                << rec.repAccepted << "," << rec.acceptedRayClear << "," << rec.acceptedCount
                << ",";
            if (rec.hasChangedTaps) {
                csv << rec.bestTaps.levelForeign << "," << rec.bestTaps.levelNone << ","
                    << rec.bestTaps.levelBackside << "," << rec.bestTaps.levelOwnTri << ","
                    << rec.bestTaps.levelOwnComp << "," << rec.bestTaps.baseForeign << ","
                    << rec.bestTaps.baseNone << "," << rec.bestTaps.baseBackside << ","
                    << rec.aggTaps.levelForeign << "," << rec.aggTaps.levelNone << ","
                    << rec.aggTaps.levelBackside << "," << rec.aggTaps.levelOwnTri << ","
                    << rec.aggTaps.levelOwnComp << "," << rec.aggBaseForeign << ","
                    << rec.aggBaseNone << "," << rec.aggBaseBackside;
            } else {
                csv << "-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1";
            }
            if (rec.hasStrict) {
                const StrictCounters& s = rec.strict;
                csv << "," << s.level.active << "," << s.zeroWeightTaps << ","
                    << s.zeroWeightViews << "," << s.invalidViews << "," << s.maxLevel << ","
                    << s.level.ownTriFront << "," << s.level.ownTriGrazing << ","
                    << s.level.ownTriNeg << "," << s.level.ownTriUnknownInc << ","
                    << s.level.ownCompFront << "," << s.level.ownCompGrazing << ","
                    << s.level.ownCompNeg << "," << s.level.ownCompUnknownInc << ","
                    << s.level.foreignFront << "," << s.level.foreignGrazing << ","
                    << s.level.foreignNeg << "," << s.level.foreignUnknownInc << ","
                    << s.level.none << ","
                    << s.expanded.active << "," << s.expanded.ownTriFront << ","
                    << s.expanded.ownTriGrazing << "," << s.expanded.ownTriNeg << ","
                    << s.expanded.ownTriUnknownInc << "," << s.expanded.ownCompFront << ","
                    << s.expanded.ownCompGrazing << "," << s.expanded.ownCompNeg << ","
                    << s.expanded.ownCompUnknownInc << "," << s.expanded.foreignFront << ","
                    << s.expanded.foreignGrazing << "," << s.expanded.foreignNeg << ","
                    << s.expanded.foreignUnknownInc << "," << s.expanded.none << "\n";
            } else {
                csv << ",-1,-1,-1,-1,-1"
                    << ",-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1\n";
            }
        }
    }
    if (csv) {
        csv.flush();
        if (!csv) {
            throw std::runtime_error("texel csv write failed: " + csvPath);
        }
    }

    const double totalSec = secondsSince(totalStart);
    Vec3 lo = mesh.vertices.empty() ? Vec3{} : mesh.vertices.front().position;
    Vec3 hi = lo;
    for (const auto& v : mesh.vertices) {
        lo.x = std::min(lo.x, v.position.x);
        lo.y = std::min(lo.y, v.position.y);
        lo.z = std::min(lo.z, v.position.z);
        hi.x = std::max(hi.x, v.position.x);
        hi.y = std::max(hi.y, v.position.y);
        hi.z = std::max(hi.z, v.position.z);
    }
    std::ostringstream charts;
    for (const auto& ch : layout.charts) {
        charts << "{\"rect\":[" << ch.rect[0] << "," << ch.rect[1] << "," << ch.rect[2] << ","
               << ch.rect[3] << "]},";
    }
    std::string chartsText = charts.str();
    if (!chartsText.empty()) {
        chartsText.pop_back();
    }
    std::ostringstream j;
    j << "{\"variant\":\"" << kVariantName << "\",\"rig\":\"" << rig << "\""
      << ",\"views\":" << viewCount << ",\"azimuthPhaseDeg\":" << jsonNumber(azimuthPhaseDeg)
      << ",\"elevationDeg\":" << jsonNumber(elevationDeg)
      << ",\"mesh\":{\"vertices\":" << mesh.vertices.size()
      << ",\"triangles\":" << mesh.triangles.size()
      << ",\"components\":" << census.faceCounts.size()
      << ",\"boundsMin\":[" << jsonNumber(lo.x) << "," << jsonNumber(lo.y) << ","
      << jsonNumber(lo.z) << "],\"boundsMax\":[" << jsonNumber(hi.x) << "," << jsonNumber(hi.y)
      << "," << jsonNumber(hi.z) << "]}"
      << ",\"awZeroVertices\":" << awZeroVertices
      << ",\"atlas\":{\"width\":" << layout.width << ",\"height\":" << layout.height
      << ",\"charts\":" << layout.charts.size()
      << ",\"texelsPerUnit\":" << jsonNumber(layout.texelsPerUnit)
      << ",\"coverage\":" << jsonNumber(layout.coverage)
      << ",\"maxDistortion\":" << jsonNumber(layout.maxDistortion)
      << ",\"flippedTriangles\":" << layout.flippedTriangles
      << ",\"chartRects\":[" << chartsText << "]}"
      << ",\"coveredTexels\":" << records.size()
      << ",\"areaCovered\":" << jsonNumber(areaCovered)
      << ",\"bakes\":{\"preSeam\":" << bakeStatsJson(statsPre)
      << ",\"seam\":" << bakeStatsJson(statsSeam) << "}"
      << ",\"replicaParity\":{\"mismatchTexels\":" << parityMismatchTexels
      << ",\"mismatchChangedTexels\":" << parityMismatchChanged
      << ",\"mismatchValid\":" << parityMismatchValid
      << ",\"mismatchSource\":" << parityMismatchSource
      << ",\"mismatchSample\":" << parityMismatchSample
      << ",\"mismatchColour\":" << parityMismatchColour << "}"
      << ",\"census\":{\"fnNormal\":" << censusFn << ",\"gFacingGeomAll\":" << censusGFacing
      << ",\"gOccludedAllFacing\":" << censusGOccluded << ",\"fnOther\":" << censusFOther
      << ",\"predChanged\":" << censusPredChanged
      << ",\"predChangedFn\":" << censusPredChangedFn
      << ",\"awUnusableFn\":" << censusAwUnusableFn << "}"
      << ",\"bruteValidation\":{\"rays\":" << validateRays
      << ",\"mismatches\":" << validateMismatches
      << ",\"hitMismatches\":" << validateHitMismatches
      << ",\"triOnlyMismatches\":" << validateTriOnlyMismatches
      << ",\"maxTDiff\":" << jsonNumber(validateMaxTDiff) << "}"
      << ",\"timings\":{\"readSec\":" << jsonNumber(secRead)
      << ",\"renderSec\":" << jsonNumber(secRender)
      << ",\"validateSec\":" << jsonNumber(secValidate)
      << ",\"atlasSec\":" << jsonNumber(secAtlas) << ",\"bakeSec\":" << jsonNumber(secBake)
      << ",\"censusSec\":" << jsonNumber(secCensus) << ",\"totalSec\":" << jsonNumber(totalSec)
      << "}}";
    writeJson(args.need("out"), j.str());
    std::cout << "w102 " << kVariantName << " run ok covered=" << records.size()
              << " parityMismatch=" << parityMismatchTexels
              << " bruteMismatch=" << validateMismatches << " totalSec=" << totalSec << "\n";
    return 0;
}

// ------------------------------------------------------------------ selftest
arcmesh::Mesh makeQuadMesh()
{
    arcmesh::Mesh mesh;
    const Vec3 p[4] = {{-1, -1, 0}, {1, -1, 0}, {1, 1, 0}, {-1, 1, 0}};
    for (const auto& v : p) {
        mesh.vertices.push_back({v, {0, 0, 1}, 0.0f});
    }
    mesh.triangles.push_back({0, 1, 2});
    mesh.triangles.push_back({0, 2, 3});
    return mesh;
}

int selftestMain()
{
    int failures = 0;
    const auto check = [&](bool ok, const std::string& name) {
        std::cout << (ok ? "PASS " : "FAIL ") << name << "\n";
        if (!ok) {
            ++failures;
        }
    };

    // Tap classification table.
    check(classifyTap(false, kNoTri, 3, 0, 0) == TapClass::none, "tap_none");
    check(classifyTap(true, 3, 3, 1, 0) == TapClass::ownTri, "tap_own_tri_beats_comp");
    check(classifyTap(true, 4, 3, 0, 0) == TapClass::ownComp, "tap_own_comp");
    check(classifyTap(true, 4, 3, 1, 0) == TapClass::foreign, "tap_foreign");

    // AW gate table.
    {
        const Vec3 geom{0, 0, 2};
        const auto clean = awGate({true, true, true}, Vec3{0, 0, 1}, geom);
        check(clean.usable && clean.reason == 0, "aw_gate_clean");
        const auto cornerZero = awGate({true, false, true}, Vec3{0, 0, 1}, geom);
        check(!cornerZero.usable && cornerZero.reason == 1, "aw_gate_corner_zero");
        const auto interpZero = awGate({true, true, true}, Vec3{0, 0, 0}, geom);
        check(!interpZero.usable && interpZero.reason == 2, "aw_gate_interp_zero");
        const auto geomZero = awGate({true, true, true}, Vec3{0, 0, 1}, Vec3{});
        check(!geomZero.usable && geomZero.reason == 3, "aw_gate_geom_zero");
        const auto opposed = awGate({true, true, true}, Vec3{0, 0, -1}, geom);
        check(!opposed.usable && opposed.reason == 4, "aw_gate_opposed");
        const auto nonfinite = awGate({true, true, true}, Vec3{kInf, 0, 0}, geom);
        check(!nonfinite.usable && nonfinite.reason == 5, "aw_gate_nonfinite");
    }

    // AW cancellation on a fold pair sharing the origin vertex.
    {
        arcmesh::Mesh fold;
        fold.vertices.push_back({{0, 0, 0}, {0, 0, 1}, 0.0f});
        fold.vertices.push_back({{1, 0, 0}, {0, 0, 1}, 0.0f});
        fold.vertices.push_back({{0, 1, 0}, {0, 0, 1}, 0.0f});
        fold.vertices.push_back({{0, 1, 0}, {0, 0, -1}, 0.0f});
        fold.vertices.push_back({{1, 0, 0}, {0, 0, -1}, 0.0f});
        fold.triangles.push_back({0, 1, 2}); // +Z
        fold.triangles.push_back({0, 3, 4}); // -Z, shares vertex 0
        const AwVertices aw = computeAwUnits(fold);
        check(!aw.defined[0], "aw_fold_cancellation_origin_undefined");
        check(aw.defined[1] && aw.unit[1].z > 0.99, "aw_fold_positive_arm");
        check(aw.defined[3] && aw.unit[3].z < -0.99, "aw_fold_negative_arm");
    }

    // Own BVH nearest vs brute on an occluder scene.
    {
        arcmesh::Mesh scene = makeQuadMesh(); // z=0 back quad (tris 0,1)
        const std::size_t base = scene.vertices.size();
        const Vec3 q[4] = {{-0.25, -0.25, 1}, {0.25, -0.25, 1}, {0.25, 0.25, 1}, {-0.25, 0.25, 1}};
        for (const auto& v : q) {
            scene.vertices.push_back({v, {0, 0, 1}, 0.0f});
        }
        scene.triangles.push_back({static_cast<std::uint32_t>(base + 0),
                                   static_cast<std::uint32_t>(base + 1),
                                   static_cast<std::uint32_t>(base + 2)});
        scene.triangles.push_back({static_cast<std::uint32_t>(base + 0),
                                   static_cast<std::uint32_t>(base + 2),
                                   static_cast<std::uint32_t>(base + 3)});
        OwnBvh bvh;
        bvh.build(scene);
        const Vec3 origin{0, 0, 3};
        const Vec3 dir{0, 0, -1};
        const NearestHit fast = bvh.nearest(origin, dir, 1e-9, 1e30);
        const NearestHit slow = bruteNearest(scene, origin, dir, 1e-9, 1e30);
        check(fast.hit && slow.hit && std::fabs(fast.t - slow.t) < 1e-9 &&
                  fast.tri == slow.tri && fast.tri >= 2,
              "bvh_nearest_occluder_matches_brute");
        check(bvh.clearExcept(Vec3{0.9, 0.9, 3}, Vec3{0, 0, -1}, 1e-9, 3.0, 0),
              "bvh_clear_outside_occluder");
        check(!bvh.clearExcept(origin, dir, 1e-9, 3.0, 0), "bvh_blocked_by_occluder");
    }

    // Procedural RGB determinism, range and channel separation.
    {
        const Vec3 a = proceduralRgb({0.13, 0.29, 0.71});
        const Vec3 b = proceduralRgb({0.13, 0.29, 0.71});
        check(a.x == b.x && a.y == b.y && a.z == b.z, "rgb_deterministic");
        bool inRange = true;
        bool separated = true;
        for (double x = -1.0; x <= 1.0; x += 0.17) {
            for (double y = -1.0; y <= 1.0; y += 0.19) {
                for (double z = -1.0; z <= 1.0; z += 0.23) {
                    const Vec3 c = proceduralRgb({x, y, z});
                    inRange = inRange && c.x >= 0.08 && c.x <= 0.92 && c.y >= 0.08 &&
                              c.y <= 0.92 && c.z >= 0.08 && c.z <= 0.92;
                }
            }
        }
        separated = std::fabs(a.x - a.y) > 0.03 || std::fabs(a.x - a.z) > 0.03;
        check(inRange, "rgb_range");
        check(separated, "rgb_channels_separated_at_probe_point");
        const Vec3 near1 = proceduralRgb({0.30, 0.40, 2.50});
        const Vec3 near2 = proceduralRgb({0.30, 0.40, 2.53});
        check(rgbError(near1, near2) > 0.02, "rgb_close_surface_separation");
    }

    // Blend replication table.
    {
        arcmesh::BakeOptions options;
        const std::vector<Candidate> cands{
            {5, 0.9, 0.9, 1.0, {0.5, 0.5, 0.5}},
            {2, 0.4, 0.4, 1.0, {0.52, 0.5, 0.5}},   // agrees with best
            {7, 0.8, 0.8, 1.0, {0.1, 0.1, 0.1}},    // disagrees -> dropped
            {9, 0.3, 0.3, 1.0, {0.5, 0.5, 0.5}},    // agrees
            {11, 0.2, 0.2, 1.0, {0.5, 0.5, 0.5}},   // agrees but over cap 3
        };
        std::vector<Candidate> accepted;
        Vec3 blended;
        const bool ok = blendCandidates(cands, options, accepted, blended);
        check(ok && accepted.size() == 3 && accepted[0].view == 5 && accepted[1].view == 2 &&
                  accepted[2].view == 9,
              "blend_best_tolerance_cap");
        const std::vector<Candidate> empty;
        check(!blendCandidates(empty, options, accepted, blended), "blend_empty_refused");
    }

    // Rig equality at phase 211 (sphere vs doublecone intrinsics, directions).
    {
        arcmesh::Mesh box = makeQuadMesh();
        const auto sphere = makeRig(box, "sphere", 24, 40.0, 211.0, {0, 0, 1}, 512, 0.7, 3.0);
        const auto cones = makeRig(box, "doublecone", 24, 40.0, 211.0, {0, 0, 1}, 512, 0.7, 3.0);
        check(sphere.size() == 24 && cones.size() == 24, "rig_counts");
        check(std::fabs(sphere[0].intrinsics.fx - cones[0].intrinsics.fx) < 1e-9 &&
                  std::fabs(sphere[0].intrinsics.fy - cones[0].intrinsics.fy) < 1e-9,
              "rig_equal_focal");
        const double dSphere = arcmesh::norm(sphere[0].worldToCamera.center() -
                                             sphere[1].worldToCamera.center());
        const double dCones = arcmesh::norm(cones[0].worldToCamera.center() -
                                            cones[1].worldToCamera.center());
        check(dSphere > 0.0 && dCones > 0.0, "rig_distinct_views");
        // First Y-cone direction at phase 211, elevation 40deg.
        const RigFrame frame = rigFrame(box);
        const Vec3 eye0 = cones[0].worldToCamera.center();
        const Vec3 dir0 = arcmesh::normalized(eye0 - frame.centre);
        const double el = 40.0 * 3.14159265358979323846 / 180.0;
        const double az = 211.0 * 3.14159265358979323846 / 180.0;
        const Vec3 expect0{std::cos(el) * std::cos(az), std::sin(el), std::cos(el) * std::sin(az)};
        check(arcmesh::norm(dir0 - expect0) < 1e-9, "rig_ycone_first_direction_phase211");
        const Vec3 eye12 = cones[12].worldToCamera.center();
        const Vec3 dir12 = arcmesh::normalized(eye12 - frame.centre);
        const Vec3 expect12{std::cos(el) * std::cos(az), std::cos(el) * std::sin(az), std::sin(el)};
        check(arcmesh::norm(dir12 - expect12) < 1e-9, "rig_zcone_first_direction_phase211");
        bool refused = false;
        try {
            (void)makeRig(box, "doublecone", 23, 40.0, 211.0, {0, 0, 1}, 512, 0.7, 3.0);
        } catch (const std::exception&) {
            refused = true;
        }
        check(refused, "rig_doublecone_odd_views_refused");
    }


    // W102 strict tap aggregation table.
    {
        check(incidenceCategory(false, 0.5) == IncCat::unknown, "inc_unknown");
        check(incidenceCategory(true, -0.25) == IncCat::neg, "inc_neg");
        check(incidenceCategory(true, 0.0) == IncCat::grazing, "inc_grazing_at_zero");
        check(incidenceCategory(true, 0.149) == IncCat::grazing, "inc_grazing_below_floor");
        check(incidenceCategory(true, 0.15) == IncCat::front, "inc_front_at_floor");
        check(incidenceCategory(true, 0.9) == IncCat::front, "inc_front");
        StrictCounters sc;
        for (int i = 0; i < 4; ++i) {
            addStrictTap(sc, false, TapClass::ownTri, true, 0.5, 0.25);
        }
        check(sc.level.active == 4 && sc.level.ownTriFront == 4, "strict_clean_owntri_front");
        addStrictTap(sc, false, TapClass::foreign, true, 0.5, 0.25);
        check(sc.level.foreignFront == 1, "strict_foreign_detected");
        addStrictTap(sc, false, TapClass::ownTri, true, 0.0, 0.25);
        addStrictTap(sc, false, TapClass::ownTri, true, 0.149, 0.25);
        check(sc.level.ownTriGrazing == 2 && sc.level.ownTriNeg == 0,
              "strict_grazing_detected_not_neg");
        addStrictTap(sc, false, TapClass::ownTri, true, -0.2, 0.25);
        check(sc.level.ownTriNeg == 1, "strict_neg_detected");
        addStrictTap(sc, false, TapClass::none, false, 0.0, 0.25);
        check(sc.level.none == 1, "strict_none_detected");
        addStrictTap(sc, false, TapClass::ownTri, false, 0.0, 0.25);
        check(sc.level.ownTriUnknownInc == 1, "strict_unknown_incidence_detected");
        const long long activeBefore = sc.level.active;
        addStrictTap(sc, false, TapClass::foreign, true, 0.5, 0.0);
        check(sc.level.active == activeBefore && sc.zeroWeightTaps == 1,
              "strict_zero_weight_tap_ignored");
        addStrictTap(sc, false, TapClass::ownComp, true, 0.5, 0.25);
        check(sc.level.ownCompFront == 1 && sc.level.ownTriFront == 4,
              "strict_owncomp_counted_apart");
        const StrictCounters empty;
        check(empty.level.active == 0 && empty.expanded.active == 0,
              "strict_empty_aggregation_refused");
        addStrictTap(sc, true, TapClass::ownTri, true, 0.5, 0.25);
        check(sc.expanded.active == 1 && sc.expanded.ownTriFront == 1 &&
                  sc.level.ownTriFront == 4,
              "strict_expanded_counted_apart");
        std::uint32_t first = 99, last = 99;
        pyramidBlockRange(5, 4.0, 512, first, last);
        check(first == 20 && last == 23, "pyramid_block_level2");
        pyramidBlockRange(7, 1.0, 512, first, last);
        check(first == 7 && last == 7, "pyramid_block_level0_identity");
        pyramidBlockRange(127, 4.0, 512, first, last);
        check(first == 508 && last == 511, "pyramid_block_clipped_at_edge");
    }

    // Atlas-area identity on the quad mesh (geometry density finite).
    {
        const double area = totalWorldAreaOf(makeQuadMesh());
        check(std::fabs(area - 4.0) < 1e-12, "quad_world_area");
    }

    std::cout << (failures == 0 ? "SELFTEST PASS " : "SELFTEST FAIL ") << "(" << kVariantName
              << ")\n";
    return failures == 0 ? 0 : 1;
}

} // namespace

int main(int count, char* args[])
{
    try {
        const Args parsed = parseArgs(count, args);
        if (parsed.mode == "selftest") {
            return selftestMain();
        }
        return runMain(parsed);
    } catch (const std::exception& error) {
        std::cerr << "w102_probe error: " << error.what() << "\n";
        return 1;
    }
}
