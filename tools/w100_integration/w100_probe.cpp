// W100 CPU synthetic coverage diagnosis (evaluation only).
//
// One run: readPly -> ONE fixed geometry-only atlas (texelsPerUnit =
// sqrt(targetCoveredTexels / totalWorldArea), production
// buildAtlasCompact, cap 2048, gutter 4; identical for every rig) ->
// fresh development rig (sphere Fibonacci replicated with a common
// azimuth phase; doublecone = 12 Y-cone + 12 Z-cone views at +40
// degrees with the same phase; yring/zring/single retained for
// controls) -> production syntheticViewImage colours (nonrepeating
// procedural albedo) -> View::finalise mirror (buildPyramid +
// renderUntextured depth) -> production bakeTexture on the fixed
// layout -> production evaluateTexture (no held-out views) -> W100
// texel census (W99 census reused by reference, extended).
//
// The census replicates the bake's texel-centre/first-slot-wins rule and,
// per covered texel, evaluates probe-owned independent predicates
// (own-BVH ray cast, geometric vs interpolated-normal facing, frustum)
// against production testVisibility variants, then assigns exactly one
// attribution bucket for not-valid texels (see
// Docs/07_validation/w100_preregistration.md). It also emits the full
// valid x geometric-paintable x interpolated-paintable cross-tab for
// ALL covered texels, plus per-texel raw vs oriented area-weighted
// normal traces, winding/component/fold descriptors, W95 slot
// predicates, and — for FN_normal texels only — a diagnostic shadow
// path (production depth/mesh/sample eligibility with only the facing
// normal replaced by the geometric normal) and tap-centre
// source-surface support at the designated best geometric view.
// Nothing is painted by the diagnostic.
// Instrumented parity re-predicts painted/not per texel from production
// testVisibility + replicated footprint/level/sample formulas.
//
// Modes:
//   run      --ply P --rig sphere|doublecone|yring|zring|single --views N
//            [--elevation-deg D] [--azimuth-phase-deg D]
//            [--target-covered-texels N] ... --out J [--texel-csv C]
//   selftest hand classifier tables + own-BVH vs brute ray checks,
//            geometry-density and rig-phase checks.

#include "geometry/atlas.h"
#include "geometry/bake.h"
#include "geometry/bvh.h"
#include "geometry/camera.h"
#include "geometry/marching_cubes.h"
#include "geometry/mesh_audit.h"
#include "geometry/metrics.h"
#include "geometry/ply.h"
#include "geometry/raster.h"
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
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
using arcmesh::Vec3;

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

std::string jsonString(const std::string& value)
{
    std::ostringstream text;
    text << '"';
    for (const char ch : value) {
        if (ch == '"' || ch == '\\') {
            text << '\\' << ch;
        } else if (ch == '\n') {
            text << "\\n";
        } else if (ch == '\r') {
            text << "\\r";
        } else if (ch == '\t') {
            text << "\\t";
        } else if (static_cast<unsigned char>(ch) < 0x20) {
            text << "?";
        } else {
            text << ch;
        }
    }
    text << '"';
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
        throw std::runtime_error(
            "usage: w100_probe_cand <run|selftest>\n"
            "  run --ply P --rig sphere|doublecone|yring|zring|single --views N [--elevation-deg D]\n"
            "      [--azimuth-phase-deg D] [--target-covered-texels 131072]\n"
            "      [--dir x,y,z] [--image-size 512] [--coverage-fraction 0.7]\n"
            "      [--distance-factor 3] [--cells-per-unit 8] [--atlas-cap 2048]\n"
            "      [--gutter 4] [--brute-stride 997] --out J [--texel-csv C]\n"
            "  selftest");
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

Vec3 unitOr(const Vec3& value, const Vec3& fallback)
{
    const double len = arcmesh::norm(value);
    return len > 0.0 ? value / len : fallback;
}

double coordOf(const Vec3& v, int axis)
{
    return axis == 0 ? v.x : (axis == 1 ? v.y : v.z);
}

// ---------------------------------------------------------------- components
struct ComponentCensus {
    std::vector<std::uint32_t> faceCounts; // per component id (first-vertex order)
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
            }
            while (parent[value] != root) {
                const std::uint32_t next = parent[value];
                parent[value] = root;
                value = next;
            }
            return root;
        };
    for (const auto& tri : mesh.triangles) {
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
        const std::uint32_t comp = census.componentOfVertex[mesh.triangles[f][0]];
        census.componentOfFace[f] = comp;
        ++facesPerComponent[comp];
    }
    census.faceCounts = facesPerComponent;
    return census;
}

// ------------------------------------------------------- independent ray cast
// Probe-owned Moller-Trumbore (double-sided) and median-split BVH. The
// geometry predicate mirrors the segment question ("anything between the
// sample and the camera, own triangle excluded") but no production BVH
// code is called for the independent verdict.
bool intersectTriOwn(const Vec3& origin, const Vec3& dir, const Vec3& a, const Vec3& b,
                     const Vec3& c, double tMin, double tMax, double& tOut)
{
    const Vec3 e1 = b - a;
    const Vec3 e2 = c - a;
    const Vec3 pvec = arcmesh::cross(dir, e2);
    const double det = arcmesh::dot(e1, pvec);
    if (det == 0.0) {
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

bool bruteClear(const arcmesh::Mesh& mesh, const Vec3& origin, const Vec3& dir, double tMin,
                double tMax, std::uint32_t skipTriangle)
{
    for (std::size_t ti = 0; ti < mesh.triangles.size(); ++ti) {
        if (ti == skipTriangle) {
            continue;
        }
        const auto& tri = mesh.triangles[ti];
        double t = 0.0;
        if (intersectTriOwn(origin, dir, mesh.vertices[tri[0]].position,
                            mesh.vertices[tri[1]].position, mesh.vertices[tri[2]].position,
                            tMin, tMax, t)) {
            return false;
        }
    }
    return true;
}

struct NearestHit {
    bool hit = false;
    double t = 0.0;
    std::uint32_t tri = std::numeric_limits<std::uint32_t>::max();
};

// Brute-force nearest hit (validation reference for OwnBvh::nearest).
NearestHit bruteNearest(const arcmesh::Mesh& mesh, const Vec3& origin, const Vec3& dir,
                        double tMin, double tMax)
{
    NearestHit best;
    best.t = tMax;
    for (std::size_t ti = 0; ti < mesh.triangles.size(); ++ti) {
        const auto& tri = mesh.triangles[ti];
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
        pos_.clear();
        pos_.reserve(mesh.vertices.size());
        for (const auto& v : mesh.vertices) {
            pos_.push_back(v.position);
        }
        tris_ = mesh.triangles;
        order_.resize(tris_.size());
        std::iota(order_.begin(), order_.end(), std::uint32_t{0});
        nodes_.clear();
        nodes_.reserve(tris_.empty() ? 1 : 2 * tris_.size());
        if (!tris_.empty()) {
            buildNode(0, static_cast<int>(tris_.size()));
        }
    }

    [[nodiscard]] bool clear(const Vec3& origin, const Vec3& dir, double tMin, double tMax,
                             std::uint32_t skipTriangle) const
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
                    const std::uint32_t ti = order_[static_cast<std::size_t>(k)];
                    if (ti == skipTriangle) {
                        continue;
                    }
                    const auto& tri = tris_[ti];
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

    // Nearest hit along the ray (any triangle; used for tap-centre
    // source-surface classification). Ties keep the first found.
    [[nodiscard]] NearestHit nearest(const Vec3& origin, const Vec3& dir, double tMin,
                                     double tMax) const
    {
        NearestHit best;
        best.t = tMax;
        if (nodes_.empty()) {
            return best;
        }
        std::vector<int> stack{0};
        while (!stack.empty()) {
            const int nodeIndex = stack.back();
            stack.pop_back();
            const Node& node = nodes_[static_cast<std::size_t>(nodeIndex)];
            if (!slabHit(node, origin, dir, tMin, best.t)) {
                continue;
            }
            if (node.count > 0) {
                for (int k = node.first; k < node.first + node.count; ++k) {
                    const std::uint32_t ti = order_[static_cast<std::size_t>(k)];
                    const auto& tri = tris_[ti];
                    double t = 0.0;
                    if (intersectTriOwn(origin, dir, pos_[tri[0]], pos_[tri[1]], pos_[tri[2]],
                                        tMin, best.t, t)) {
                        best.hit = true;
                        best.t = t;
                        best.tri = ti;
                    }
                }
            } else {
                stack.push_back(node.left);
                stack.push_back(node.right);
            }
        }
        return best;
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
        double tLo = tMin;
        double tHi = tMax;
        for (int axis = 0; axis < 3; ++axis) {
            const double o = coordOf(origin, axis);
            const double d = coordOf(dir, axis);
            const double lo = coordOf(node.lo, axis);
            const double hi = coordOf(node.hi, axis);
            if (d == 0.0) {
                if (o < lo || o > hi) {
                    return false;
                }
                continue;
            }
            double t1 = (lo - o) / d;
            double t2 = (hi - o) / d;
            if (t1 > t2) {
                std::swap(t1, t2);
            }
            tLo = std::max(tLo, t1);
            tHi = std::min(tHi, t2);
            if (tLo > tHi) {
                return false;
            }
        }
        return true;
    }

    void boundsOf(int first, int count, Vec3& lo, Vec3& hi, Vec3& cLo, Vec3& cHi) const
    {
        const double inf = std::numeric_limits<double>::infinity();
        lo = {inf, inf, inf};
        hi = {-inf, -inf, -inf};
        cLo = lo;
        cHi = hi;
        for (int k = first; k < first + count; ++k) {
            const auto& tri = tris_[order_[static_cast<std::size_t>(k)]];
            Vec3 cen{0, 0, 0};
            for (int c = 0; c < 3; ++c) {
                const Vec3& p = pos_[tri[static_cast<std::size_t>(c)]];
                lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
                hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
                cen = cen + p;
            }
            cen = cen * (1.0 / 3.0);
            cLo = {std::min(cLo.x, cen.x), std::min(cLo.y, cen.y), std::min(cLo.z, cen.z)};
            cHi = {std::max(cHi.x, cen.x), std::max(cHi.y, cen.y), std::max(cHi.z, cen.z)};
        }
    }

    int buildNode(int first, int count)
    {
        const int myIndex = static_cast<int>(nodes_.size());
        nodes_.push_back(Node{});
        Vec3 lo{};
        Vec3 hi{};
        Vec3 cLo{};
        Vec3 cHi{};
        boundsOf(first, count, lo, hi, cLo, cHi);
        nodes_[static_cast<std::size_t>(myIndex)].lo = lo;
        nodes_[static_cast<std::size_t>(myIndex)].hi = hi;
        constexpr int kLeafMax = 8;
        const double extX = cHi.x - cLo.x;
        const double extY = cHi.y - cLo.y;
        const double extZ = cHi.z - cLo.z;
        const double maxExt = std::max({extX, extY, extZ});
        if (count <= kLeafMax || !(maxExt > 0.0)) {
            nodes_[static_cast<std::size_t>(myIndex)].first = first;
            nodes_[static_cast<std::size_t>(myIndex)].count = count;
            return myIndex;
        }
        const int axis = (maxExt == extX) ? 0 : (maxExt == extY ? 1 : 2);
        const int mid = first + count / 2;
        std::nth_element(order_.begin() + first, order_.begin() + mid,
                         order_.begin() + first + count,
                         [&](std::uint32_t a, std::uint32_t b) {
                             const auto centroid = [&](std::uint32_t ti) {
                                 const auto& tri = tris_[ti];
                                 return (coordOf(pos_[tri[0]], axis) +
                                         coordOf(pos_[tri[1]], axis) +
                                         coordOf(pos_[tri[2]], axis)) *
                                        (1.0 / 3.0);
                             };
                             const double ca = centroid(a);
                             const double cb = centroid(b);
                             if (ca != cb) {
                                 return ca < cb;
                             }
                             return a < b;
                         });
        const int left = buildNode(first, mid - first);
        const int right = buildNode(mid, first + count - mid);
        nodes_[static_cast<std::size_t>(myIndex)].left = left;
        nodes_[static_cast<std::size_t>(myIndex)].right = right;
        return myIndex;
    }

    std::vector<Vec3> pos_;
    std::vector<std::array<std::uint32_t, 3>> tris_;
    std::vector<std::uint32_t> order_;
    std::vector<Node> nodes_;
};

// ---------------------------------------------------------------- classifier
enum class Attribution : int {
    G_behind_all = 0,
    G_frustum_all,
    G_facing_geom_all,
    G_occluded_all_facing,
    FN_normal,
    FN_depth,
    FN_meshray,
    FN_sampling,
    FN_other,
    kCount,
};

const std::array<const char*, static_cast<std::size_t>(Attribution::kCount)>& attributionNames()
{
    static const std::array<const char*, static_cast<std::size_t>(Attribution::kCount)> names{
        "G_behind_all", "G_frustum_all", "G_facing_geom_all", "G_occluded_all_facing",
        "FN_normal", "FN_depth", "FN_meshray", "FN_sampling", "FN_other"};
    return names;
}

struct ViewPred {
    bool behind = true;
    bool outside = false;
    double incG = -2.0; // -2 sentinel: geometric normal undefined/zero
    double incI = -2.0; // -2 sentinel: effective interpolated normal undefined/zero
    double incAW = -2.0; // -2 sentinel: effective AW normal undefined/zero
    bool rayKnown = false;
    bool rayClear = false;
    bool prodFullVisible = false;
    bool prodNoDepthVisible = false;
    bool prodNeitherVisible = false;
};

// Pure precedence classifier over filled predicates (preregistration).
// Caller must have filled rayClear for every !behind && !outside view with
// incG >= 0.15 or incI >= 0.15, and the prod* flags for every
// paintableInterp view of a not-valid texel.
[[nodiscard]] Attribution classifyAttribution(const std::vector<ViewPred>& preds)
{
    constexpr double kMinCos = 0.15;
    bool paintGeom = false;
    bool paintInterp = false;
    bool anyFront = false;
    bool anyInImage = false;
    bool anyFacingGeom = false;
    for (const ViewPred& p : preds) {
        if (p.behind) {
            continue;
        }
        anyFront = true;
        if (p.outside) {
            continue;
        }
        anyInImage = true;
        const bool facingG = p.incG >= kMinCos;
        const bool facingI = p.incI >= kMinCos;
        if (facingG) {
            anyFacingGeom = true;
        }
        if ((facingG || facingI) && p.rayKnown && p.rayClear) {
            if (facingG) {
                paintGeom = true;
            }
            if (facingI) {
                paintInterp = true;
            }
        }
    }
    if (paintGeom) {
        if (!paintInterp) {
            return Attribution::FN_normal;
        }
        bool anyFull = false;
        bool anyNoDepth = false;
        bool anyNeither = false;
        for (const ViewPred& p : preds) {
            if (p.behind || p.outside || !(p.incI >= kMinCos) || !(p.rayKnown && p.rayClear)) {
                continue;
            }
            anyFull = anyFull || p.prodFullVisible;
            anyNoDepth = anyNoDepth || p.prodNoDepthVisible;
            anyNeither = anyNeither || p.prodNeitherVisible;
        }
        if (anyFull) {
            return Attribution::FN_sampling;
        }
        if (anyNoDepth) {
            return Attribution::FN_depth;
        }
        if (anyNeither) {
            return Attribution::FN_meshray;
        }
        return Attribution::FN_other;
    }
    if (!anyFront) {
        return Attribution::G_behind_all;
    }
    if (!anyInImage) {
        return Attribution::G_frustum_all;
    }
    if (!anyFacingGeom) {
        return Attribution::G_facing_geom_all;
    }
    return Attribution::G_occluded_all_facing;
}

// ------------------------------------------------------- W100 normal traces
// Per-vertex raw (stored PLY) unit normal and oriented area-weighted
// unit normal (sum of incident face area vectors in stored winding).
struct VertexNormalDiag {
    Vec3 rawUnit{};
    Vec3 awUnit{};
    bool rawZero = true;
    bool awZero = true;
    double dotRawAw = -2.0; // -2 if either side is zero
};

std::vector<VertexNormalDiag> computeVertexNormalDiag(const arcmesh::Mesh& mesh)
{
    std::vector<Vec3> awSum(mesh.vertices.size(), Vec3{});
    for (const auto& tri : mesh.triangles) {
        if (tri[0] >= mesh.vertices.size() || tri[1] >= mesh.vertices.size() ||
            tri[2] >= mesh.vertices.size()) {
            continue;
        }
        const Vec3 fv = arcmesh::cross(mesh.vertices[tri[1]].position -
                                           mesh.vertices[tri[0]].position,
                                       mesh.vertices[tri[2]].position -
                                           mesh.vertices[tri[0]].position);
        for (int c = 0; c < 3; ++c) {
            awSum[tri[static_cast<std::size_t>(c)]] =
                awSum[tri[static_cast<std::size_t>(c)]] + fv;
        }
    }
    std::vector<VertexNormalDiag> diag(mesh.vertices.size());
    for (std::size_t i = 0; i < mesh.vertices.size(); ++i) {
        const Vec3 raw = mesh.vertices[i].normal;
        const double rawLen = arcmesh::norm(raw);
        if (rawLen > 0.0 && std::isfinite(rawLen)) {
            diag[i].rawUnit = raw / rawLen;
            diag[i].rawZero = false;
        }
        const double awLen = arcmesh::norm(awSum[i]);
        if (awLen > 0.0 && std::isfinite(awLen)) {
            diag[i].awUnit = awSum[i] / awLen;
            diag[i].awZero = false;
        }
        if (!diag[i].rawZero && !diag[i].awZero) {
            diag[i].dotRawAw = arcmesh::dot(diag[i].rawUnit, diag[i].awUnit);
        }
    }
    return diag;
}

// W95 packed slot predicates (descriptive overlap only): majority
// fail iff strictly-positive corners < 2; sum fail iff dot sum <= 0.
struct W95Pred {
    bool valid = false; // false if any corner dot undefined
    bool majorityFail = false;
    bool sumFail = false;
    bool anyFail = false;
    int nonpos = -1;
    double dotMin = -999.0;
    double dotSum = -999.0;
};

W95Pred w95Pred(const std::array<double, 3>& dots, const std::array<bool, 3>& defined)
{
    W95Pred out;
    if (!defined[0] || !defined[1] || !defined[2]) {
        return out;
    }
    int positive = 0;
    for (int c = 0; c < 3; ++c) {
        if (dots[static_cast<std::size_t>(c)] > 0.0) {
            ++positive;
        }
    }
    out.valid = true;
    out.nonpos = 3 - positive;
    out.dotMin = std::min(dots[0], std::min(dots[1], dots[2]));
    out.dotSum = dots[0] + dots[1] + dots[2];
    out.majorityFail = positive < 2;
    out.sumFail = !(out.dotSum > 0.0);
    out.anyFail = out.majorityFail || out.sumFail;
    return out;
}

// Tap-centre classification (pure): own triangle / own component /
// foreign component / no hit, plus the backside test on hit faces.
enum class TapClass : int { OwnTri = 0, OwnComp, Foreign, None };

TapClass classifyTap(bool hit, std::uint32_t hitTri, std::uint32_t ownTri,
                     std::int64_t hitComp, std::int64_t ownComp)
{
    if (!hit) {
        return TapClass::None;
    }
    if (hitTri == ownTri) {
        return TapClass::OwnTri;
    }
    if (ownComp >= 0 && hitComp == ownComp) {
        return TapClass::OwnComp;
    }
    return TapClass::Foreign;
}

bool tapBackside(bool hitGeomValid, double hitGeomIncidence)
{
    return hitGeomValid && hitGeomIncidence < 0.15;
}

// Per-component winding/normal descriptors (mesh winding; JSON only).
struct CompNormalDiag {
    double signedVolume = 0.0;
    double vectorAreaMag = 0.0;
    std::uint64_t faces = 0;
    std::uint64_t w95FailFaces = 0;
    std::uint64_t rawNegFaces = 0;
    std::uint64_t awNegFaces = 0;
    std::uint64_t flipCandidateFaces = 0;
    double meanDotRawGeom = 0.0; // area-weighted, invalid faces excluded
    double meanDotAwGeom = 0.0;
};

// ---------------------------------------------------------------- rigs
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

double rigFocal(const RigFrame& frame, std::uint32_t width, std::uint32_t height,
                double coverageFraction, double distanceFactor)
{
    const double distance = distanceFactor * frame.radius;
    const double silhouette =
        std::sqrt(distance * distance / (frame.radius * frame.radius) - 1.0);
    return coverageFraction *
           (0.5 * static_cast<double>(std::min(width, height))) * silhouette;
}

std::vector<arcmesh::Camera> makeRig(const arcmesh::Mesh& mesh, const std::string& rig,
                                     std::uint32_t views, double elevationDeg, double azimuthPhaseDeg,
                                     const Vec3& singleDir,
                                     std::uint32_t imageSize, double coverageFraction,
                                     double distanceFactor)
{
    constexpr double kPi = 3.14159265358979323846;
    constexpr double kGoldenAngle = 2.39996322972865332; // pi * (3 - sqrt(5))
    const RigFrame frame = rigFrame(mesh);
    const double distance = distanceFactor * frame.radius;
    const double focal =
        rigFocal(frame, imageSize, imageSize, coverageFraction, distanceFactor);
    const double phase = azimuthPhaseDeg * kPi / 180.0;
    std::vector<arcmesh::Camera> cameras;
    if (rig == "sphere") {
        // Production syntheticCameras Fibonacci sphere, replicated with the
        // common azimuth phase added to the golden-angle longitude. Same
        // centre/radius/distance/focal formulas as production.
        if (views == 0) {
            throw std::runtime_error("sphere rig needs views");
        }
        cameras.reserve(views);
        for (std::uint32_t view = 0; view < views; ++view) {
            const double fraction = (static_cast<double>(view) + 0.5) /
                                    static_cast<double>(views);
            const double cosTheta = 1.0 - 2.0 * fraction;
            const double sinTheta = std::sqrt(std::max(0.0, 1.0 - cosTheta * cosTheta));
            const double phi = phase + static_cast<double>(view) * kGoldenAngle;
            const Vec3 direction{sinTheta * std::cos(phi), cosTheta, sinTheta * std::sin(phi)};
            cameras.push_back(lookAtCamera(frame.centre + direction * distance, frame.centre,
                                           imageSize, imageSize, focal, view + 1));
        }
        return cameras;
    }
    if (rig == "yring" || rig == "zring") {
        // Y-ring: cone about +Y (production synthetic polar axis), elevation
        // above the XZ plane. Z-ring: cone about +Z, elevation above the XY
        // plane. Same elevation, phase, intrinsics, radius and view count.
        if (views == 0) {
            throw std::runtime_error("ring rig needs views");
        }
        const double el = elevationDeg * kPi / 180.0;
        for (std::uint32_t i = 0; i < views; ++i) {
            const double az = phase + 2.0 * kPi * static_cast<double>(i) /
                                          static_cast<double>(views);
            const Vec3 dir = (rig == "yring")
                                 ? Vec3{std::cos(el) * std::cos(az), std::sin(el),
                                        std::cos(el) * std::sin(az)}
                                 : Vec3{std::cos(el) * std::cos(az), std::cos(el) * std::sin(az),
                                        std::sin(el)};
            cameras.push_back(lookAtCamera(frame.centre + dir * distance, frame.centre,
                                           imageSize, imageSize, focal, i + 1));
        }
        return cameras;
    }
    if (rig == "doublecone") {
        // W100 paired acquisition rig: first half Y-cone, second half
        // Z-cone, each at the frozen elevation with the same common
        // azimuth phase and per-cone azimuth step 2*pi/(views/2).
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
                                     : Vec3{std::cos(el) * std::cos(az), std::cos(el) * std::sin(az),
                                            std::sin(el)};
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

// ------------------------------------------------------------- prepared views
struct PreparedView {
    arcmesh::Camera camera;
    arcmesh::Pyramid pyramid;
    std::vector<arcmesh::SweepPixel> depthMap;
};

void finaliseView(PreparedView& view, const arcmesh::Mesh& mesh, arcmesh::LinearImage image)
{
    view.pyramid = arcmesh::buildPyramid(std::move(image), 32);
    const arcmesh::RenderedView depth = arcmesh::renderUntextured(mesh, view.camera);
    view.depthMap.assign(depth.depth.size(), {});
    for (std::size_t pixel = 0; pixel < view.depthMap.size(); ++pixel) {
        view.depthMap[pixel].valid = depth.coverage[pixel] != 0;
        view.depthMap[pixel].depth = depth.depth[pixel];
        view.depthMap[pixel].inverseDepth =
            depth.depth[pixel] > 0.0 ? 1.0 / depth.depth[pixel] : 0.0;
    }
}

double derivedTexelsPerUnit(const std::vector<const PreparedView*>& views,
                            std::size_t& sampleCount)
{
    std::vector<double> densities;
    for (const PreparedView* viewPtr : views) {
        const PreparedView& view = *viewPtr;
        if (view.depthMap.empty() || view.camera.width == 0) {
            continue;
        }
        const double focal = 0.5 * (view.camera.intrinsics.fx + view.camera.intrinsics.fy);
        const std::uint32_t stride = std::max<std::uint32_t>(1, view.camera.width / 128);
        for (std::uint32_t y = 0; y < view.camera.height; y += stride) {
            for (std::uint32_t x = 0; x < view.camera.width; x += stride) {
                const arcmesh::SweepPixel& pixel =
                    view.depthMap[static_cast<std::size_t>(y) * view.camera.width + x];
                if (pixel.valid && pixel.depth > 0.0) {
                    densities.push_back(focal / pixel.depth);
                }
            }
        }
    }
    sampleCount = densities.size();
    if (densities.empty()) {
        return 0.0;
    }
    std::sort(densities.begin(), densities.end());
    const double position = 0.5 * static_cast<double>(densities.size() - 1);
    const auto lower = static_cast<std::size_t>(std::floor(position));
    const auto upper = std::min(lower + 1, densities.size() - 1);
    const double fraction = position - static_cast<double>(lower);
    return densities[lower] * (1.0 - fraction) + densities[upper] * fraction;
}

// ------------------------------------------------- geometry-only atlas density
// Fixed atlas resolution chosen from geometry alone, before any rig run:
// texelsPerUnit = sqrt(targetCoveredTexels / totalWorldArea). It uses no
// view, no depth sample and no rig, so the same mesh gives the same value
// (and the same layout) for every rig in a paired comparison.
double totalWorldAreaOf(const arcmesh::Mesh& mesh)
{
    double total = 0.0;
    for (const auto& tri : mesh.triangles) {
        const Vec3& a = mesh.vertices[tri[0]].position;
        const Vec3& b = mesh.vertices[tri[1]].position;
        const Vec3& c = mesh.vertices[tri[2]].position;
        total += 0.5 * arcmesh::norm(arcmesh::cross(b - a, c - a));
    }
    return total;
}

double geometryTexelsPerUnit(double totalArea, double targetCoveredTexels)
{
    if (!(totalArea > 0.0) || !(targetCoveredTexels > 0.0)) {
        return -1.0;
    }
    return std::sqrt(targetCoveredTexels / totalArea);
}

// Probe-owned replica of production farthestValidDepth (bake.cpp: farthest
// valid depth within occlusionMarginPixels of the projection). Used only
// to report the depth-gap diagnostic for FN_depth texels; the production
// predicate itself still decides classification via testVisibility.
bool farthestValidDepthOwn(const arcmesh::Camera& camera, const arcmesh::SweepPixel* depthMap,
                           double u, double v, double radius, double& depthOut)
{
    if (depthMap == nullptr || camera.width == 0 || camera.height == 0) {
        return false;
    }
    constexpr double kEps = 1e-4;
    const double maxX = static_cast<double>(camera.width) - 1.0;
    const double maxY = static_cast<double>(camera.height) - 1.0;
    if (!std::isfinite(u) || !std::isfinite(v) || u < -kEps || v < -kEps ||
        u > maxX + kEps || v > maxY + kEps) {
        return false;
    }
    u = std::clamp(u, 0.0, maxX);
    v = std::clamp(v, 0.0, maxY);
    const double reach = std::max(radius, 0.0);
    const auto lowX = std::max<std::int64_t>(static_cast<std::int64_t>(std::ceil(u - reach)), 0);
    const auto highX = std::min<std::int64_t>(
        static_cast<std::int64_t>(std::floor(u + reach)),
        static_cast<std::int64_t>(camera.width) - 1);
    const auto lowY = std::max<std::int64_t>(static_cast<std::int64_t>(std::ceil(v - reach)), 0);
    const auto highY = std::min<std::int64_t>(
        static_cast<std::int64_t>(std::floor(v + reach)),
        static_cast<std::int64_t>(camera.height) - 1);
    bool known = false;
    double farthest = 0.0;
    for (std::int64_t y = lowY; y <= highY; ++y) {
        for (std::int64_t x = lowX; x <= highX; ++x) {
            const double dx = static_cast<double>(x) - u;
            const double dy = static_cast<double>(y) - v;
            if (dx * dx + dy * dy > reach * reach) {
                continue;
            }
            const arcmesh::SweepPixel& entry =
                depthMap[static_cast<std::size_t>(y) * camera.width +
                         static_cast<std::size_t>(x)];
            if (!entry.valid) {
                continue;
            }
            if (!known || entry.depth > farthest) {
                farthest = entry.depth;
                known = true;
            }
        }
    }
    depthOut = farthest;
    return known;
}

// ------------------------------------------- instrumented sampling replication
// Formulas replicated from src/geometry/bake.cpp (choosePyramidLevel lines
// 139-157, sampleBilinear lines 97-133) for the parity predictor only.
bool sampleBilinearOwn(const arcmesh::LinearImage& image, double u, double v)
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
    return true;
}

std::size_t chooseLevelOwn(const arcmesh::Pyramid& pyramid, double footprint)
{
    const double target = std::max(footprint, 1e-6);
    std::size_t best = 0;
    double bestDistance = std::numeric_limits<double>::infinity();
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

// ---------------------------------------------------------------- aggregates
struct CategoryAgg {
    std::uint64_t count = 0;
    double area = 0.0;
};

struct ComponentPaint {
    std::uint32_t censusId = 0;
    std::uint32_t faces = 0;
    std::uint32_t vertices = 0;
    std::uint64_t covered = 0;
    std::uint64_t valid = 0;
    std::uint64_t gutterOnly = 0;
    std::uint64_t neither = 0;
    double areaCovered = 0.0;
    double areaNeither = 0.0;
    std::array<CategoryAgg, static_cast<std::size_t>(Attribution::kCount)> attribution{};
};

std::string meshJson(const arcmesh::Mesh& mesh, const arcmesh::PlyReadResult& read,
                     const arcmesh::MeshAudit& audit)
{
    std::ostringstream j;
    j << "{\"vertices\":" << mesh.vertices.size()
      << ",\"triangles\":" << mesh.triangles.size()
      << ",\"ply_boundary_edges\":" << read.boundaryEdges
      << ",\"ply_nonmanifold_edges\":" << read.nonManifoldEdges
      << ",\"ply_misoriented_edges\":" << read.misorientedEdges
      << ",\"audit_edges\":" << audit.edges
      << ",\"audit_boundary_edges\":" << audit.boundaryEdges
      << ",\"audit_nonmanifold_edges\":" << audit.nonManifoldEdges
      << ",\"audit_misoriented_edges\":" << audit.misorientedEdges
      << ",\"audit_euler\":" << audit.eulerCharacteristic
      << ",\"audit_signed_volume\":" << jsonNumber(audit.signedVolume)
      << ",\"audit_edge_components\":" << audit.components
      << ",\"audit_largest_component_faces\":" << audit.largestComponentFaces
      << ",\"audit_largest_component_fraction\":" << jsonNumber(audit.largestComponentFaceFraction)
      << ",\"audit_components_le8\":" << audit.componentsLe8Faces << "}";
    return j.str();
}

std::string boundsJson(const arcmesh::Mesh& mesh)
{
    std::array<double, 3> lo{std::numeric_limits<double>::infinity(),
                             std::numeric_limits<double>::infinity(),
                             std::numeric_limits<double>::infinity()};
    std::array<double, 3> hi{-std::numeric_limits<double>::infinity(),
                             -std::numeric_limits<double>::infinity(),
                             -std::numeric_limits<double>::infinity()};
    for (const auto& vertex : mesh.vertices) {
        const std::array<double, 3> p{vertex.position.x, vertex.position.y, vertex.position.z};
        for (std::size_t i = 0; i < 3; ++i) {
            lo[i] = std::min(lo[i], p[i]);
            hi[i] = std::max(hi[i], p[i]);
        }
    }
    std::ostringstream j;
    j << "{\"min\":[" << jsonNumber(lo[0]) << "," << jsonNumber(lo[1]) << "," << jsonNumber(lo[2])
      << "],\"max\":[" << jsonNumber(hi[0]) << "," << jsonNumber(hi[1]) << "," << jsonNumber(hi[2])
      << "]}";
    return j.str();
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

// ---------------------------------------------------------------- run mode
int runMain(const Args& args)
{
    double secRead = 0, secViews = 0, secAtlas = 0, secBake = 0, secEval = 0, secCensus = 0;
    const auto totalStart = Clock::now();
    const std::string plyPath = args.need("ply");
    const std::string rig = args.need("rig");
    const std::uint32_t viewsReq =
        static_cast<std::uint32_t>(std::stoul(args.get("views", "0")));
    const double elevationDeg = std::stod(args.get("elevation-deg", "40"));
    const double azimuthPhaseDeg = std::stod(args.get("azimuth-phase-deg", "37"));
    const double targetCoveredTexels = std::stod(args.get("target-covered-texels", "131072"));
    const Vec3 singleDir = parseDir(args.get("dir", "0,0,1"));
    const std::uint32_t imageSize =
        static_cast<std::uint32_t>(std::stoul(args.get("image-size", "512")));
    const double coverageFraction = std::stod(args.get("coverage-fraction", "0.7"));
    const double distanceFactor = std::stod(args.get("distance-factor", "3"));
    const double cellsPerUnit = std::stod(args.get("cells-per-unit", "8"));
    const std::uint32_t atlasCap =
        static_cast<std::uint32_t>(std::stoul(args.get("atlas-cap", "2048")));
    const std::uint32_t gutter = static_cast<std::uint32_t>(std::stoul(args.get("gutter", "4")));
    const std::uint64_t bruteStride = std::stoull(args.get("brute-stride", "997"));

    auto t0 = Clock::now();
    const arcmesh::PlyReadResult read = arcmesh::readPly(plyPath);
    const arcmesh::Mesh& mesh = read.mesh;
    const arcmesh::MeshAudit audit = arcmesh::auditMesh(mesh);
    const ComponentCensus census = censusComponents(mesh);
    secRead = secondsSince(t0);

    // W100 normal-trace precomputation (descriptive only; the bake and
    // the W99 census below consume stored normals exactly as before).
    const std::vector<VertexNormalDiag> vertexDiag = computeVertexNormalDiag(mesh);
    std::vector<Vec3> faceGeomUnit(mesh.triangles.size(), Vec3{});
    std::vector<char> faceGeomZero(mesh.triangles.size(), 1);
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
        if (len > 0.0) {
            faceGeomUnit[f] = fv / len;
            faceGeomZero[f] = 0;
        }
    }
    std::vector<std::vector<std::uint32_t>> faceNeighbours(mesh.triangles.size());
    {
        std::unordered_map<std::uint64_t, std::vector<std::uint32_t>> edgeFaces;
        edgeFaces.reserve(mesh.triangles.size() * 2u + 16u);
        for (std::size_t f = 0; f < mesh.triangles.size(); ++f) {
            const auto& tri = mesh.triangles[f];
            const std::array<std::array<std::uint32_t, 2>, 3> edges{
                {{tri[0], tri[1]}, {tri[1], tri[2]}, {tri[2], tri[0]}}};
            for (const auto& e : edges) {
                const std::uint64_t key =
                    (static_cast<std::uint64_t>(std::min(e[0], e[1])) << 32u) |
                    static_cast<std::uint64_t>(std::max(e[0], e[1]));
                edgeFaces[key].push_back(static_cast<std::uint32_t>(f));
            }
        }
        for (const auto& entry : edgeFaces) {
            const std::vector<std::uint32_t>& faces = entry.second;
            if (faces.size() < 2u) {
                continue;
            }
            for (const std::uint32_t f : faces) {
                for (const std::uint32_t g : faces) {
                    if (g == f) {
                        continue;
                    }
                    auto& nb = faceNeighbours[f];
                    if (std::find(nb.begin(), nb.end(), g) == nb.end()) {
                        nb.push_back(g);
                    }
                }
            }
        }
    }
    std::vector<CompNormalDiag> compNormalDiags(census.faceCounts.size());
    std::uint64_t globalW95MajorityFaces = 0;
    std::uint64_t globalW95SumFaces = 0;
    std::uint64_t globalW95FailFaces = 0;
    std::uint64_t globalFoldFaces = 0;
    {
        std::vector<Vec3> vecAreaSum(census.faceCounts.size(), Vec3{});
        std::vector<double> dotRawW(census.faceCounts.size(), 0.0);
        std::vector<double> dotAwW(census.faceCounts.size(), 0.0);
        std::vector<double> weightRaw(census.faceCounts.size(), 0.0);
        std::vector<double> weightAw(census.faceCounts.size(), 0.0);
        for (std::size_t f = 0; f < mesh.triangles.size(); ++f) {
            const auto& tri = mesh.triangles[f];
            if (tri[0] >= mesh.vertices.size() || tri[1] >= mesh.vertices.size() ||
                tri[2] >= mesh.vertices.size() || f >= census.componentOfFace.size()) {
                continue;
            }
            const std::uint32_t comp = census.componentOfFace[f];
            if (comp >= compNormalDiags.size()) {
                continue;
            }
            CompNormalDiag& cd = compNormalDiags[comp];
            ++cd.faces;
            const Vec3& pa = mesh.vertices[tri[0]].position;
            const Vec3& pb = mesh.vertices[tri[1]].position;
            const Vec3& pc = mesh.vertices[tri[2]].position;
            cd.signedVolume += arcmesh::dot(pa, arcmesh::cross(pb, pc)) / 6.0;
            const Vec3 fv = arcmesh::cross(pb - pa, pc - pa);
            vecAreaSum[comp] = vecAreaSum[comp] + fv * 0.5;
            const double area = 0.5 * arcmesh::norm(fv);
            if (!faceGeomZero[f]) {
                bool rawOk = true;
                bool awOk = true;
                std::array<double, 3> rawDots{0.0, 0.0, 0.0};
                std::array<double, 3> awDots{0.0, 0.0, 0.0};
                double meanRaw = 0.0;
                double meanAw = 0.0;
                for (int c = 0; c < 3; ++c) {
                    const VertexNormalDiag& vd =
                        vertexDiag[tri[static_cast<std::size_t>(c)]];
                    if (vd.rawZero) {
                        rawOk = false;
                    } else {
                        rawDots[static_cast<std::size_t>(c)] =
                            arcmesh::dot(vd.rawUnit, faceGeomUnit[f]);
                        meanRaw += rawDots[static_cast<std::size_t>(c)];
                    }
                    if (vd.awZero) {
                        awOk = false;
                    } else {
                        awDots[static_cast<std::size_t>(c)] =
                            arcmesh::dot(vd.awUnit, faceGeomUnit[f]);
                        meanAw += awDots[static_cast<std::size_t>(c)];
                    }
                }
                if (rawOk) {
                    meanRaw /= 3.0;
                    const W95Pred wp = w95Pred(rawDots, {true, true, true});
                    if (wp.majorityFail) {
                        ++globalW95MajorityFaces;
                    }
                    if (wp.sumFail) {
                        ++globalW95SumFaces;
                    }
                    if (wp.anyFail) {
                        ++cd.w95FailFaces;
                        ++globalW95FailFaces;
                    }
                    dotRawW[comp] += area * meanRaw;
                    weightRaw[comp] += area;
                    if (meanRaw < 0.0) {
                        ++cd.rawNegFaces;
                    }
                }
                if (awOk) {
                    meanAw /= 3.0;
                    dotAwW[comp] += area * meanAw;
                    weightAw[comp] += area;
                    if (meanAw < 0.0) {
                        ++cd.awNegFaces;
                    }
                    if (rawOk && meanRaw < 0.0 && meanAw > 0.0) {
                        ++cd.flipCandidateFaces;
                    }
                }
                bool fold = false;
                for (const std::uint32_t nb : faceNeighbours[f]) {
                    if (!faceGeomZero[nb] &&
                        arcmesh::dot(faceGeomUnit[f], faceGeomUnit[nb]) < 0.0) {
                        fold = true;
                        break;
                    }
                }
                if (fold) {
                    ++globalFoldFaces;
                }
            }
        }
        for (std::size_t c = 0; c < compNormalDiags.size(); ++c) {
            compNormalDiags[c].vectorAreaMag = arcmesh::norm(vecAreaSum[c]);
            compNormalDiags[c].meanDotRawGeom =
                weightRaw[c] > 0.0 ? dotRawW[c] / weightRaw[c] : 0.0;
            compNormalDiags[c].meanDotAwGeom =
                weightAw[c] > 0.0 ? dotAwW[c] / weightAw[c] : 0.0;
        }
    }

    t0 = Clock::now();
    const std::vector<arcmesh::Camera> cameras = makeRig(
        mesh, rig, viewsReq, elevationDeg, azimuthPhaseDeg, singleDir, imageSize,
        coverageFraction, distanceFactor);
    if (cameras.empty()) {
        throw std::runtime_error("rig produced no cameras");
    }
    arcmesh::SyntheticRigOptions colourOptions;
    colourOptions.cellsPerUnit = cellsPerUnit;
    colourOptions.nonrepeatingTexture = true;
    const std::array<std::uint8_t, 2> axes = arcmesh::syntheticAxes(mesh);
    std::vector<PreparedView> views;
    views.reserve(cameras.size());
    for (const arcmesh::Camera& camera : cameras) {
        PreparedView view;
        view.camera = camera;
        arcmesh::LinearImage image =
            arcmesh::syntheticViewImage(mesh, camera, axes, colourOptions);
        finaliseView(view, mesh, std::move(image));
        views.push_back(std::move(view));
    }
    std::vector<const PreparedView*> viewPtrs;
    for (const PreparedView& view : views) {
        viewPtrs.push_back(&view);
    }
    secViews = secondsSince(t0);

    std::size_t densitySamples = 0;
    const double derived = derivedTexelsPerUnit(viewPtrs, densitySamples);
    // W99 fixed atlas: geometry-only density, identical for every rig.
    // The depth-derived value above is recorded for reference only and
    // is NOT used to size the atlas (that was the W98 per-rig confound).
    const double meshWorldArea = totalWorldAreaOf(mesh);
    const double geometryTpu = geometryTexelsPerUnit(meshWorldArea, targetCoveredTexels);
    if (!(geometryTpu > 0.0)) {
        throw std::runtime_error("geometry-only atlas density undefined (zero world area)");
    }
    const double wanted = geometryTpu;

    t0 = Clock::now();
    arcmesh::AtlasOptions atlasOptions;
    atlasOptions.targetAtlasSize = atlasCap;
    atlasOptions.gutter = gutter;
    atlasOptions.texelsPerUnit = wanted;
    const arcmesh::AtlasLayout layout = arcmesh::buildAtlasCompact(mesh, atlasOptions);
    std::string atlasError;
    const bool atlasValid = arcmesh::validateAtlas(layout, &atlasError);
    secAtlas = secondsSince(t0);
    if (!atlasValid) {
        throw std::runtime_error("atlas invalid: " + atlasError);
    }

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
    arcmesh::BakeOptions bakeOptions;
    bakeOptions.gutterDilation = gutter;
    arcmesh::BakeStats bakeStats;
    const arcmesh::Texture texture =
        arcmesh::bakeTexture(mesh, layout, sources.data(), sources.size(), bakeOptions, &bakeStats);
    secBake = secondsSince(t0);

    t0 = Clock::now();
    const arcmesh::TextureMetrics metrics =
        arcmesh::evaluateTexture(mesh, layout, texture, sources.data(), sources.size(), nullptr, 0);
    secEval = secondsSince(t0);

    // ------------------------------------------------------------ census
    t0 = Clock::now();
    arcmesh::TriangleBvh prodBvh;
    prodBvh.build(mesh);
    OwnBvh ownBvh;
    ownBvh.build(mesh);
    const std::size_t viewCount = sources.size();
    std::vector<Vec3> camCentres(viewCount);
    for (std::size_t v = 0; v < viewCount; ++v) {
        camCentres[v] = sources[v].camera.worldToCamera.center();
    }

    std::ofstream csv;
    const std::string csvPath = args.get("texel-csv", "");
    if (!csvPath.empty()) {
        csv.open(csvPath, std::ios::binary | std::ios::trunc);
        if (!csv) {
            throw std::runtime_error("cannot write texel csv: " + csvPath);
        }
        csv << "x,y,slot,source_triangle,chart,component_id,area,world_x,world_y,world_z,"
               "status,attribution,valid,paintable_geom,paintable_interp,max_inc_g,max_inc_i,"
               "dot_normals,facing_geom_views,facing_interp_views,"
               "prod_visible_views,prod_depth_views,prod_mesh_views,depth_excess_min,"
               "dot_aw_geom,aw_len,aw_interp_zero,max_inc_aw,paintable_aw,"
               "vertex_dot_g_min,vertex_dot_g_max,vertex_spread_min_dot,raw_aw_dot_min,"
               "neigh_min_dot_geom,w95_fail_any,w95_nonpos_corners,w95_dot_min,w95_dot_sum,"
               "geom_only_views,interp_only_views,both_facing_views,"
               "shadow_geom_views,shadow_full_pass_views,shadow_depth_fail_views,shadow_mesh_fail_views,"
               "shadow_candidate_views,shadow_best_candidate,shadow_best_inc_g,shadow_excess_min,"
               "shadow_depth_ratio_nearest,"
               "tap_base_own_tri_count,tap_base_own_comp_count,tap_base_foreign_count,"
               "tap_base_none_count,tap_base_backside_count,"
               "tap_level_own_tri_weight,tap_level_own_comp_weight,tap_level_foreign_weight,"
               "tap_level_none_weight,tap_level_backside_weight\n";
    }

    std::vector<ComponentPaint> compPaints(census.faceCounts.size());
    for (std::size_t c = 0; c < compPaints.size(); ++c) {
        compPaints[c].censusId = static_cast<std::uint32_t>(c);
        compPaints[c].faces = census.faceCounts[c];
    }
    for (std::size_t v = 0; v < mesh.vertices.size(); ++v) {
        ++compPaints[census.componentOfVertex[v]].vertices;
    }

    CategoryAgg statusValid{};
    CategoryAgg statusGutter{};
    CategoryAgg statusNeither{};
    std::array<CategoryAgg, static_cast<std::size_t>(Attribution::kCount)> attributionAgg{};
    // Full valid x paintableGeom x paintableInterp cross-tab, ALL texels.
    // Cell index = (valid?4:0) | (geom?2:0) | (interp?1:0), counted
    // directly per texel (no identity is assumed anywhere).
    std::array<CategoryAgg, 8> crosstab{};
    std::vector<double> fnDepthExcessMin; // per FN_depth texel, min sample/mapped depth
    std::uint64_t covered = 0;
    std::uint64_t paintableGeomCovered = 0;
    std::uint64_t paintableInterpCovered = 0;
    std::uint64_t paintedNotGeom = 0;
    std::uint64_t paintedNotInterp = 0;
    std::uint64_t parityPredPainted = 0;
    std::uint64_t parityMismatchPredPaintedInvalid = 0;
    std::uint64_t parityMismatchPredUnpaintedValid = 0;
    std::uint64_t sourceNotVisible = 0;
    std::uint64_t zeroGeom = 0;
    std::uint64_t zeroRawInterp = 0;
    std::uint64_t dotNegative = 0;
    std::uint64_t dotLtHalf = 0;
    std::array<std::uint64_t, 10> dotHist{};
    std::array<std::uint64_t, 6> firstReasonUnpainted{}; // behind,frustum,backface,occDepth,occMesh,visible
    std::uint64_t raySampledTexels = 0;
    std::uint64_t rayComparisons = 0;
    std::uint64_t rayMismatches = 0;
    double paintGeomArea = 0.0;
    double paintInterpArea = 0.0;
    const auto srcValid = [&](std::uint32_t s) {
        return s != std::numeric_limits<std::uint32_t>::max() &&
               s < layout.sourceChart.size();
    };

    const std::size_t texelTotal = texture.texelCount();
    std::vector<std::uint8_t> seen(texelTotal, 0);
    std::vector<ViewPred> preds(viewCount);
    std::vector<double> projU(viewCount);
    std::vector<double> projV(viewCount);
    std::vector<double> projDepth(viewCount);
    std::vector<double> camDist(viewCount);
    std::vector<Vec3> toCamDir(viewCount);

    const double texelW = static_cast<double>(layout.width);
    const double texelH = static_cast<double>(layout.height);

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
        const double determinant =
            (bx - ax) * (cy - ay) - (cx - ax) * (by - ay);
        if (!(std::fabs(determinant) > 0.0)) {
            continue;
        }
        const double inverseDeterminant = 1.0 / determinant;
        const Vec3 position0 = mesh.vertices[corner0.sourceVertex].position;
        const Vec3 position1 = mesh.vertices[corner1.sourceVertex].position;
        const Vec3 position2 = mesh.vertices[corner2.sourceVertex].position;
        const Vec3 normal0 = mesh.vertices[corner0.sourceVertex].normal;
        const Vec3 normal1 = mesh.vertices[corner1.sourceVertex].normal;
        const Vec3 normal2 = mesh.vertices[corner2.sourceVertex].normal;
        const Vec3 edge1 = position1 - position0;
        const Vec3 edge2 = position2 - position0;
        const Vec3 geometricRaw = arcmesh::cross(edge1, edge2);
        const double geometricLen = arcmesh::norm(geometricRaw);
        const bool geomZero = !(geometricLen > 0.0);
        const Vec3 geomUnit = geomZero ? Vec3{} : geometricRaw / geometricLen;

        const std::uint32_t sourceTriangle =
            slot < layout.chartTriangles.size() ? layout.chartTriangles[slot]
                                                : std::numeric_limits<std::uint32_t>::max();
        std::uint32_t chart = std::numeric_limits<std::uint32_t>::max();
        if (srcValid(sourceTriangle)) {
            chart = layout.sourceChart[sourceTriangle];
        }
        const std::uint32_t compId =
            srcValid(sourceTriangle)
                ? census.componentOfFace[sourceTriangle]
                : std::numeric_limits<std::uint32_t>::max();

        // W100 per-slot normal constants (constant over the slot's texels).
        double slotVertexDotGMin = -2.0;
        double slotVertexDotGMax = -2.0;
        double slotSpreadMin = -2.0;
        double slotRawAwMin = -2.0;
        double slotNeighMinDot = geomZero ? -2.0 : 1.0;
        W95Pred slotW95;
        if (srcValid(sourceTriangle) && !geomZero) {
            const std::array<std::uint32_t, 3> cornerSrc{corner0.sourceVertex,
                                                         corner1.sourceVertex,
                                                         corner2.sourceVertex};
            std::array<double, 3> cornerDots{0.0, 0.0, 0.0};
            std::array<bool, 3> cornerDefined{false, false, false};
            bool allRaw = true;
            bool allRawAw = true;
            std::array<Vec3, 3> rawUnits{};
            for (int c = 0; c < 3; ++c) {
                const std::uint32_t vi = cornerSrc[static_cast<std::size_t>(c)];
                const VertexNormalDiag* vd =
                    vi < vertexDiag.size() ? &vertexDiag[vi] : nullptr;
                if (vd == nullptr || vd->rawZero) {
                    allRaw = false;
                    allRawAw = false;
                    continue;
                }
                rawUnits[static_cast<std::size_t>(c)] = vd->rawUnit;
                cornerDots[static_cast<std::size_t>(c)] =
                    arcmesh::dot(vd->rawUnit, geomUnit);
                cornerDefined[static_cast<std::size_t>(c)] = true;
                if (vd->awZero) {
                    allRawAw = false;
                }
            }
            slotW95 = w95Pred(cornerDots, cornerDefined);
            if (allRaw) {
                slotVertexDotGMin = std::min(cornerDots[0], std::min(cornerDots[1], cornerDots[2]));
                slotVertexDotGMax = std::max(cornerDots[0], std::max(cornerDots[1], cornerDots[2]));
                slotSpreadMin = std::min(
                    arcmesh::dot(rawUnits[0], rawUnits[1]),
                    std::min(arcmesh::dot(rawUnits[0], rawUnits[2]),
                             arcmesh::dot(rawUnits[1], rawUnits[2])));
                if (allRawAw) {
                    double m = 2.0;
                    for (int c = 0; c < 3; ++c) {
                        const VertexNormalDiag& vd =
                            vertexDiag[cornerSrc[static_cast<std::size_t>(c)]];
                        m = std::min(m, arcmesh::dot(vd.rawUnit, vd.awUnit));
                    }
                    slotRawAwMin = m;
                }
            }
            for (const std::uint32_t nb : faceNeighbours[sourceTriangle]) {
                if (!faceGeomZero[nb]) {
                    slotNeighMinDot =
                        std::min(slotNeighMinDot, arcmesh::dot(geomUnit, faceGeomUnit[nb]));
                }
            }
        }

        const auto worldStep = [&](double du, double dv) {
            const double baryB =
                (du * (cy - ay) - dv * (cx - ax)) * inverseDeterminant;
            const double baryC =
                (dv * (bx - ax) - du * (by - ay)) * inverseDeterminant;
            return edge1 * baryB + edge2 * baryC;
        };
        const Vec3 stepU = worldStep(1.0 / texelW, 0.0);
        const Vec3 stepV = worldStep(0.0, 1.0 / texelH);
        const double texelArea = arcmesh::norm(arcmesh::cross(stepU, stepV));

        const double minU = std::min(ax, std::min(bx, cx));
        const double maxU = std::max(ax, std::max(bx, cx));
        const double minV = std::min(ay, std::min(by, cy));
        const double maxV = std::max(ay, std::max(by, cy));
        const auto firstX = static_cast<std::int64_t>(std::floor(minU * texelW - 0.5));
        const auto lastX = static_cast<std::int64_t>(std::ceil(maxU * texelW - 0.5));
        const auto firstY = static_cast<std::int64_t>(std::floor(minV * texelH - 0.5));
        const auto lastY = static_cast<std::int64_t>(std::ceil(maxV * texelH - 0.5));

        for (std::int64_t y = std::max<std::int64_t>(firstY, 0);
             y <= std::min<std::int64_t>(lastY, static_cast<std::int64_t>(layout.height) - 1);
             ++y) {
            const double vcoord = (static_cast<double>(y) + 0.5) / texelH;
            for (std::int64_t x = std::max<std::int64_t>(firstX, 0);
                 x <= std::min<std::int64_t>(lastX, static_cast<std::int64_t>(layout.width) - 1);
                 ++x) {
                const double ucoord = (static_cast<double>(x) + 0.5) / texelW;
                const double baryB =
                    ((cy - ay) * (ucoord - ax) - (cx - ax) * (vcoord - ay)) *
                    inverseDeterminant;
                const double baryC =
                    ((bx - ax) * (vcoord - ay) - (by - ay) * (ucoord - ax)) *
                    inverseDeterminant;
                const double baryA = 1.0 - baryB - baryC;
                if (!(baryA >= 0.0) || !(baryB >= 0.0) || !(baryC >= 0.0)) {
                    continue;
                }
                const std::size_t texel = static_cast<std::size_t>(y) * layout.width +
                                          static_cast<std::size_t>(x);
                if (seen[texel] != 0) {
                    continue;
                }
                seen[texel] = 1;
                ++covered;

                const Vec3 world = position0 * baryA + position1 * baryB + position2 * baryC;
                Vec3 interpRaw = normal0 * baryA + normal1 * baryB + normal2 * baryC;
                const double interpLen = arcmesh::norm(interpRaw);
                const bool rawZero = !(interpLen > 0.0);
                Vec3 interpEff{};
                if (!rawZero) {
                    interpEff = interpRaw / interpLen;
                } else if (!geomZero) {
                    interpEff = geomUnit;
                }
                const bool effZero = rawZero && geomZero;
                const auto awOf = [&](std::uint32_t vi) {
                    return vi < vertexDiag.size() ? vertexDiag[vi].awUnit : Vec3{};
                };
                const Vec3 awRaw = awOf(corner0.sourceVertex) * baryA +
                                   awOf(corner1.sourceVertex) * baryB +
                                   awOf(corner2.sourceVertex) * baryC;
                const double awLen = arcmesh::norm(awRaw);
                const bool awZero = !(awLen > 0.0);
                Vec3 awEff{};
                if (!awZero) {
                    awEff = awRaw / awLen;
                } else if (!geomZero) {
                    awEff = geomUnit;
                }
                const bool awEffZero = awZero && geomZero;
                double dotAwGeom = -2.0;
                if (!awZero && !geomZero) {
                    dotAwGeom = arcmesh::dot(awRaw / awLen, geomUnit);
                }
                if (geomZero) {
                    ++zeroGeom;
                }
                if (rawZero) {
                    ++zeroRawInterp;
                }
                double dotNormals = -2.0;
                if (!rawZero && !geomZero) {
                    dotNormals = arcmesh::dot(interpRaw / interpLen, geomUnit);
                    int bin = static_cast<int>((dotNormals + 1.0) * 5.0);
                    bin = std::clamp(bin, 0, 9);
                    ++dotHist[static_cast<std::size_t>(bin)];
                    if (dotNormals < 0.0) {
                        ++dotNegative;
                    }
                    if (dotNormals < 0.5) {
                        ++dotLtHalf;
                    }
                }

                const bool isValid = texture.valid[texel] != 0;
                const bool isGutter = texture.gutter[texel] != 0;
                ComponentPaint* comp =
                    compId < compPaints.size() ? &compPaints[compId] : nullptr;
                if (comp != nullptr) {
                    ++comp->covered;
                    comp->areaCovered += texelArea;
                }
                if (isValid) {
                    ++statusValid.count;
                    statusValid.area += texelArea;
                    if (comp != nullptr) {
                        ++comp->valid;
                    }
                } else if (isGutter) {
                    ++statusGutter.count;
                    statusGutter.area += texelArea;
                    if (comp != nullptr) {
                        ++comp->gutterOnly;
                    }
                } else {
                    ++statusNeither.count;
                    statusNeither.area += texelArea;
                    if (comp != nullptr) {
                        ++comp->neither;
                        comp->areaNeither += texelArea;
                    }
                }

                // Per-view independent predicates.
                for (std::size_t vi = 0; vi < viewCount; ++vi) {
                    ViewPred& p = preds[vi];
                    p = ViewPred{};
                    const arcmesh::ProjectedPoint pp = arcmesh::project(sources[vi].camera, world);
                    projU[vi] = pp.u;
                    projV[vi] = pp.v;
                    projDepth[vi] = pp.depth;
                    p.behind = !pp.valid || pp.depth <= 0.0;
                    p.outside = p.behind ? false : !arcmesh::inImage(sources[vi].camera, pp.u, pp.v);
                    const Vec3 toCam = camCentres[vi] - world;
                    const double dist = arcmesh::norm(toCam);
                    camDist[vi] = dist;
                    toCamDir[vi] = dist > 0.0 ? toCam / dist : Vec3{};
                    p.incG = (geomZero || !(dist > 0.0)) ? -2.0 : arcmesh::dot(geomUnit, toCamDir[vi]);
                    p.incI = (effZero || !(dist > 0.0)) ? -2.0 : arcmesh::dot(interpEff, toCamDir[vi]);
                    p.incAW = (awEffZero || !(dist > 0.0)) ? -2.0 : arcmesh::dot(awEff, toCamDir[vi]);
                }

                const auto rayClearFor = [&](std::size_t vi) {
                    ViewPred& p = preds[vi];
                    if (!p.rayKnown) {
                        p.rayKnown = true;
                        if (camDist[vi] > 0.0) {
                            const double tMin = 1e-6 * camDist[vi];
                            p.rayClear = ownBvh.clear(world, toCamDir[vi], tMin, camDist[vi],
                                                      sourceTriangle);
                        } else {
                            p.rayClear = false;
                        }
                    }
                    return p.rayClear;
                };

                bool paintGeom = false;
                bool paintInterp = false;
                for (std::size_t vi = 0; vi < viewCount; ++vi) {
                    const ViewPred& p = preds[vi];
                    if (p.behind || p.outside) {
                        continue;
                    }
                    const bool facingG = p.incG >= 0.15;
                    const bool facingI = p.incI >= 0.15;
                    if (!facingG && !facingI) {
                        continue;
                    }
                    if (rayClearFor(vi)) {
                        if (facingG) {
                            paintGeom = true;
                        }
                        if (facingI) {
                            paintInterp = true;
                        }
                        if (paintGeom && paintInterp) {
                            break;
                        }
                    }
                }
                if (paintGeom) {
                    ++paintableGeomCovered;
                    paintGeomArea += texelArea;
                }
                if (paintInterp) {
                    ++paintableInterpCovered;
                    paintInterpArea += texelArea;
                }
                if (isValid) {
                    if (!paintGeom) {
                        ++paintedNotGeom;
                    }
                    if (!paintInterp) {
                        ++paintedNotInterp;
                    }
                }
                {
                    const std::size_t cell = (isValid ? 4u : 0u) | (paintGeom ? 2u : 0u) |
                                             (paintInterp ? 1u : 0u);
                    ++crosstab[cell].count;
                    crosstab[cell].area += texelArea;
                }
                std::uint64_t facingGeomViews = 0;
                std::uint64_t facingInterpViews = 0;
                double maxIncGAll = -2.0;
                double maxIncIAll = -2.0;
                double maxIncAWAll = -2.0;
                for (std::size_t vi = 0; vi < viewCount; ++vi) {
                    const ViewPred& p = preds[vi];
                    if (p.behind || p.outside) {
                        continue;
                    }
                    if (p.incG >= 0.15) {
                        ++facingGeomViews;
                    }
                    if (p.incI >= 0.15) {
                        ++facingInterpViews;
                    }
                    maxIncGAll = std::max(maxIncGAll, p.incG);
                    maxIncIAll = std::max(maxIncIAll, p.incI);
                    maxIncAWAll = std::max(maxIncAWAll, p.incAW);
                }

                // Independent-ray brute-force validation sample.
                if (bruteStride > 0 && (covered % bruteStride) == 0) {
                    ++raySampledTexels;
                    for (std::size_t vi = 0; vi < viewCount; ++vi) {
                        const ViewPred& p = preds[vi];
                        if (p.behind || p.outside) {
                            continue;
                        }
                        if (!(p.incG >= 0.15) && !(p.incI >= 0.15)) {
                            continue;
                        }
                        if (!(camDist[vi] > 0.0)) {
                            continue;
                        }
                        ++rayComparisons;
                        const double tMin = 1e-6 * camDist[vi];
                        const bool brute = bruteClear(mesh, world, toCamDir[vi], tMin,
                                                      camDist[vi], sourceTriangle);
                        const bool own = rayClearFor(vi);
                        if (brute != own) {
                            ++rayMismatches;
                        }
                    }
                }

                // Instrumented parity candidate test for one view.
                const auto candidateOk = [&](std::size_t vi) {
                    arcmesh::VisibilityContext ctx;
                    ctx.mesh = &prodBvh;
                    ctx.surface = &mesh;
                    ctx.skipTriangle = sourceTriangle;
                    const auto reason = arcmesh::testVisibility(sources[vi], world, interpEff,
                                                                bakeOptions, &ctx);
                    if (reason != arcmesh::Visibility::visible) {
                        return false;
                    }
                    if (!(preds[vi].incI >= bakeOptions.minViewWeight)) {
                        return false;
                    }
                    double footprint = 1.0;
                    {
                        double measured = 0.0;
                        bool any = false;
                        for (const Vec3* step : {&stepU, &stepV}) {
                            const auto neighbour =
                                arcmesh::project(sources[vi].camera, world + *step);
                            if (!neighbour.valid) {
                                continue;
                            }
                            const double du = neighbour.u - projU[vi];
                            const double dv = neighbour.v - projV[vi];
                            measured = std::max(measured, std::sqrt(du * du + dv * dv));
                            any = true;
                        }
                        footprint = any && measured > 0.0 ? measured : 1.0;
                    }
                    const arcmesh::Pyramid& pyramid = *sources[vi].pyramid;
                    const auto& level = pyramid.levels[chooseLevelOwn(pyramid, footprint)];
                    const double levelU = (projU[vi] + 0.5) / level.scaleX - 0.5;
                    const double levelV = (projV[vi] + 0.5) / level.scaleY - 0.5;
                    return sampleBilinearOwn(level.image, levelU, levelV);
                };

                bool predicted = false;
                // Per-texel production-reason diagnostics over paintInterp
                // views (not-valid texels only; -1 sentinel for valid).
                std::int64_t prodVisibleViews = -1;
                std::int64_t prodDepthViews = -1;
                std::int64_t prodMeshViews = -1;
                double depthExcessMin = -1.0;
                if (isValid) {
                    const std::int32_t src = texture.sourceView[texel];
                    bool srcVisible = false;
                    if (src >= 0 && static_cast<std::size_t>(src) < viewCount) {
                        arcmesh::VisibilityContext ctx;
                        ctx.mesh = &prodBvh;
                        ctx.surface = &mesh;
                        ctx.skipTriangle = sourceTriangle;
                        srcVisible = arcmesh::testVisibility(
                                         sources[static_cast<std::size_t>(src)], world, interpEff,
                                         bakeOptions, &ctx) == arcmesh::Visibility::visible;
                        if (!srcVisible) {
                            ++sourceNotVisible;
                        }
                        predicted = candidateOk(static_cast<std::size_t>(src));
                    }
                    if (!predicted) {
                        for (std::size_t vi = 0; vi < viewCount && !predicted; ++vi) {
                            if (src >= 0 && vi == static_cast<std::size_t>(src)) {
                                continue;
                            }
                            predicted = candidateOk(vi);
                        }
                    }
                } else {
                    prodVisibleViews = 0;
                    prodDepthViews = 0;
                    prodMeshViews = 0;
                    // Fill production variants for paintableInterp views and
                    // first-reason counts over all views (attribution needs).
                    for (std::size_t vi = 0; vi < viewCount; ++vi) {
                        arcmesh::VisibilityContext ctx;
                        ctx.mesh = &prodBvh;
                        ctx.surface = &mesh;
                        ctx.skipTriangle = sourceTriangle;
                        const auto reason = arcmesh::testVisibility(sources[vi], world, interpEff,
                                                                    bakeOptions, &ctx);
                        switch (reason) {
                        case arcmesh::Visibility::behindCamera:
                            ++firstReasonUnpainted[0];
                            break;
                        case arcmesh::Visibility::outsideFrustum:
                            ++firstReasonUnpainted[1];
                            break;
                        case arcmesh::Visibility::backface:
                            ++firstReasonUnpainted[2];
                            break;
                        case arcmesh::Visibility::occludedByDepth:
                            ++firstReasonUnpainted[3];
                            break;
                        case arcmesh::Visibility::occludedByMesh:
                            ++firstReasonUnpainted[4];
                            break;
                        case arcmesh::Visibility::visible:
                            ++firstReasonUnpainted[5];
                            break;
                        }
                        preds[vi].prodFullVisible = reason == arcmesh::Visibility::visible;
                        const ViewPred& p = preds[vi];
                        const bool paintInterpView =
                            !p.behind && !p.outside && p.incI >= 0.15 && rayClearFor(vi);
                        if (paintInterpView) {
                            if (reason == arcmesh::Visibility::visible) {
                                ++prodVisibleViews;
                            } else if (reason == arcmesh::Visibility::occludedByDepth) {
                                ++prodDepthViews;
                            } else if (reason == arcmesh::Visibility::occludedByMesh) {
                                ++prodMeshViews;
                            }
                            double mappedDepth = 0.0;
                            if (sources[vi].depthMap != nullptr &&
                                farthestValidDepthOwn(sources[vi].camera, sources[vi].depthMap,
                                                      projU[vi], projV[vi],
                                                      bakeOptions.occlusionMarginPixels,
                                                      mappedDepth) &&
                                mappedDepth > 0.0 && projDepth[vi] > 0.0) {
                                const double excess = projDepth[vi] / mappedDepth;
                                if (depthExcessMin < 0.0 || excess < depthExcessMin) {
                                    depthExcessMin = excess;
                                }
                            }
                            arcmesh::BakeSourceView noDepth = sources[vi];
                            noDepth.depthMap = nullptr;
                            preds[vi].prodNoDepthVisible =
                                arcmesh::testVisibility(noDepth, world, interpEff, bakeOptions,
                                                        &ctx) == arcmesh::Visibility::visible;
                            preds[vi].prodNeitherVisible =
                                arcmesh::testVisibility(noDepth, world, interpEff, bakeOptions,
                                                        nullptr) == arcmesh::Visibility::visible;
                        }
                        if (!predicted && reason == arcmesh::Visibility::visible &&
                            preds[vi].incI >= bakeOptions.minViewWeight && candidateOk(vi)) {
                            predicted = true;
                        }
                    }
                }
                if (predicted) {
                    ++parityPredPainted;
                }
                if (predicted && !isValid) {
                    ++parityMismatchPredPaintedInvalid;
                }
                if (!predicted && isValid) {
                    ++parityMismatchPredUnpaintedValid;
                }

                const char* attrName = "PAINTED";
                if (!isValid) {
                    const Attribution attr = classifyAttribution(preds);
                    const std::size_t ai = static_cast<std::size_t>(attr);
                    attrName = attributionNames()[ai];
                    ++attributionAgg[ai].count;
                    attributionAgg[ai].area += texelArea;
                    if (comp != nullptr) {
                        ++comp->attribution[ai].count;
                        comp->attribution[ai].area += texelArea;
                    }
                    if (attr == Attribution::FN_depth && depthExcessMin > 0.0) {
                        fnDepthExcessMin.push_back(depthExcessMin);
                    }
                }
                // ------------------------------------------------ W100 FN diag
                // Sentinels: -1 = not computed (valid texels for the
                // view/shadow/tap subset; non-FN texels for shadow/taps).
                std::int64_t paintableAw = -1;
                std::int64_t geomOnlyViews = -1;
                std::int64_t interpOnlyViews = -1;
                std::int64_t bothFacingViews = -1;
                std::int64_t shadowGeomViews = -1;
                std::int64_t shadowFullPassViews = -1;
                std::int64_t shadowDepthFailViews = -1;
                std::int64_t shadowMeshFailViews = -1;
                std::int64_t shadowCandidateViews = -1;
                std::int64_t shadowBestCandidate = -1;
                double shadowBestIncG = -1.0;
                double shadowExcessMin = -1.0;
                double shadowDepthRatioNearest = -1.0;
                std::int64_t tapBaseOwnTri = -1;
                std::int64_t tapBaseOwnComp = -1;
                std::int64_t tapBaseForeign = -1;
                std::int64_t tapBaseNone = -1;
                std::int64_t tapBaseBackside = -1;
                double tapLevelOwnTriW = -1.0;
                double tapLevelOwnCompW = -1.0;
                double tapLevelForeignW = -1.0;
                double tapLevelNoneW = -1.0;
                double tapLevelBacksideW = -1.0;
                if (!isValid) {
                    bool pAw = false;
                    std::int64_t gOnly = 0;
                    std::int64_t iOnly = 0;
                    std::int64_t bothF = 0;
                    for (std::size_t vi = 0; vi < viewCount; ++vi) {
                        const ViewPred& p = preds[vi];
                        if (p.behind || p.outside) {
                            continue;
                        }
                        const bool fG = p.incG >= 0.15;
                        const bool fI = p.incI >= 0.15;
                        const bool fA = p.incAW >= 0.15;
                        if (!fG && !fI && !fA) {
                            continue;
                        }
                        if (!rayClearFor(vi)) {
                            continue;
                        }
                        if (fA) {
                            pAw = true;
                        }
                        if (fG && fI) {
                            ++bothF;
                        } else if (fG) {
                            ++gOnly;
                        } else if (fI) {
                            ++iOnly;
                        }
                    }
                    paintableAw = pAw ? 1 : 0;
                    geomOnlyViews = gOnly;
                    interpOnlyViews = iOnly;
                    bothFacingViews = bothF;
                    if (paintGeom && !paintInterp) {
                        // FN_normal shadow path: geometric normal in place
                        // of the interpolated normal, everything else real.
                        const auto footprintFor = [&](std::size_t vi) {
                            double footprint = 1.0;
                            double measured = 0.0;
                            bool any = false;
                            for (const Vec3* step : {&stepU, &stepV}) {
                                const auto neighbour =
                                    arcmesh::project(sources[vi].camera, world + *step);
                                if (!neighbour.valid) {
                                    continue;
                                }
                                const double du = neighbour.u - projU[vi];
                                const double dv = neighbour.v - projV[vi];
                                measured = std::max(measured, std::sqrt(du * du + dv * dv));
                                any = true;
                            }
                            return any && measured > 0.0 ? measured : 1.0;
                        };
                        std::vector<std::size_t> geomViews;
                        for (std::size_t vi = 0; vi < viewCount; ++vi) {
                            const ViewPred& p = preds[vi];
                            if (!p.behind && !p.outside && p.incG >= 0.15 && rayClearFor(vi)) {
                                geomViews.push_back(vi);
                            }
                        }
                        shadowGeomViews = static_cast<std::int64_t>(geomViews.size());
                        std::int64_t bestIdx = -1;
                        double bestInc = -2.0;
                        for (const std::size_t vi : geomViews) {
                            if (preds[vi].incG > bestInc) {
                                bestInc = preds[vi].incG;
                                bestIdx = static_cast<std::int64_t>(vi);
                            }
                        }
                        std::vector<char> candByView(viewCount, 0);
                        std::int64_t fullPass = 0;
                        std::int64_t depthFail = 0;
                        std::int64_t meshFail = 0;
                        std::int64_t candCount = 0;
                        double excessMin = -1.0;
                        for (const std::size_t vi : geomViews) {
                            arcmesh::VisibilityContext ctx;
                            ctx.mesh = &prodBvh;
                            ctx.surface = &mesh;
                            ctx.skipTriangle = sourceTriangle;
                            const auto reason = arcmesh::testVisibility(sources[vi], world,
                                                                        geomUnit, bakeOptions,
                                                                        &ctx);
                            if (reason == arcmesh::Visibility::visible) {
                                ++fullPass;
                            } else if (reason == arcmesh::Visibility::occludedByDepth) {
                                ++depthFail;
                            } else if (reason == arcmesh::Visibility::occludedByMesh) {
                                ++meshFail;
                            }
                            double mappedDepth = 0.0;
                            if (sources[vi].depthMap != nullptr &&
                                farthestValidDepthOwn(sources[vi].camera, sources[vi].depthMap,
                                                      projU[vi], projV[vi],
                                                      bakeOptions.occlusionMarginPixels,
                                                      mappedDepth) &&
                                mappedDepth > 0.0 && projDepth[vi] > 0.0) {
                                const double excess = projDepth[vi] / mappedDepth;
                                if (excessMin < 0.0 || excess < excessMin) {
                                    excessMin = excess;
                                }
                            }
                            bool cand = false;
                            if (reason == arcmesh::Visibility::visible &&
                                preds[vi].incG >= bakeOptions.minViewWeight) {
                                const double footprint = footprintFor(vi);
                                const arcmesh::Pyramid& pyramid = *sources[vi].pyramid;
                                const auto& level =
                                    pyramid.levels[chooseLevelOwn(pyramid, footprint)];
                                const double levelU =
                                    (projU[vi] + 0.5) / level.scaleX - 0.5;
                                const double levelV =
                                    (projV[vi] + 0.5) / level.scaleY - 0.5;
                                cand = sampleBilinearOwn(level.image, levelU, levelV);
                            }
                            candByView[vi] = cand ? 1 : 0;
                            if (cand) {
                                ++candCount;
                            }
                        }
                        shadowFullPassViews = fullPass;
                        shadowDepthFailViews = depthFail;
                        shadowMeshFailViews = meshFail;
                        shadowCandidateViews = candCount;
                        shadowExcessMin = excessMin;
                        shadowBestCandidate = 0;
                        if (bestIdx >= 0) {
                            const std::size_t bi = static_cast<std::size_t>(bestIdx);
                            shadowBestIncG = preds[bi].incG;
                            shadowBestCandidate = candByView[bi] ? 1 : 0;
                            if (sources[bi].depthMap != nullptr &&
                                sources[bi].camera.width > 0 && sources[bi].camera.height > 0 &&
                                projDepth[bi] > 0.0) {
                                const auto px = static_cast<std::int64_t>(std::clamp(
                                    std::lround(projU[bi]), 0L,
                                    static_cast<long>(sources[bi].camera.width) - 1L));
                                const auto py = static_cast<std::int64_t>(std::clamp(
                                    std::lround(projV[bi]), 0L,
                                    static_cast<long>(sources[bi].camera.height) - 1L));
                                const arcmesh::SweepPixel& entry =
                                    sources[bi].depthMap[static_cast<std::size_t>(py) *
                                                             sources[bi].camera.width +
                                                         static_cast<std::size_t>(px)];
                                if (entry.valid && entry.depth > 0.0) {
                                    shadowDepthRatioNearest = entry.depth / projDepth[bi];
                                }
                            }
                            const auto classifyRay = [&](std::size_t vi, double bu, double bv,
                                                         TapClass& cls, bool& back) {
                                cls = TapClass::None;
                                back = false;
                                const auto unp =
                                    arcmesh::unproject(sources[vi].camera, bu, bv, 1.0);
                                if (!unp.valid) {
                                    return;
                                }
                                const Vec3 origin = camCentres[vi];
                                const Vec3 rayVec = unp.world - origin;
                                const double len = arcmesh::norm(rayVec);
                                if (!(len > 0.0)) {
                                    return;
                                }
                                const Vec3 dir = rayVec / len;
                                const NearestHit hit =
                                    ownBvh.nearest(origin, dir, 1e-9, 1e9);
                                if (!hit.hit) {
                                    return;
                                }
                                const std::int64_t ownComp =
                                    srcValid(sourceTriangle)
                                        ? static_cast<std::int64_t>(
                                              census.componentOfFace[sourceTriangle])
                                        : -1;
                                const std::int64_t hitComp =
                                    hit.tri < census.componentOfFace.size()
                                        ? static_cast<std::int64_t>(
                                              census.componentOfFace[hit.tri])
                                        : -1;
                                cls = classifyTap(true, hit.tri, sourceTriangle, hitComp,
                                                  ownComp);
                                if (hit.tri < faceGeomZero.size() && !faceGeomZero[hit.tri]) {
                                    const Vec3 hp = origin + dir * hit.t;
                                    const Vec3 toCam = origin - hp;
                                    const double d = arcmesh::norm(toCam);
                                    if (d > 0.0) {
                                        back = tapBackside(
                                            true,
                                            arcmesh::dot(faceGeomUnit[hit.tri], toCam / d));
                                    }
                                }
                            };
                            // Base-resolution taps around the projection.
                            {
                                const auto& cam = sources[bi].camera;
                                const double cu =
                                    std::clamp(projU[bi], 0.0,
                                               static_cast<double>(cam.width) - 1.0);
                                const double cv =
                                    std::clamp(projV[bi], 0.0,
                                               static_cast<double>(cam.height) - 1.0);
                                const auto bx0 = static_cast<std::int64_t>(std::floor(cu));
                                const auto by0 = static_cast<std::int64_t>(std::floor(cv));
                                const auto bx1 =
                                    std::min<std::int64_t>(bx0 + 1,
                                                           static_cast<std::int64_t>(cam.width) - 1);
                                const auto by1 = std::min<std::int64_t>(
                                    by0 + 1, static_cast<std::int64_t>(cam.height) - 1);
                                std::int64_t cOwnTri = 0;
                                std::int64_t cOwnComp = 0;
                                std::int64_t cForeign = 0;
                                std::int64_t cNone = 0;
                                std::int64_t cBack = 0;
                                const std::array<std::int64_t, 2> bxs{bx0, bx1};
                                const std::array<std::int64_t, 2> bys{by0, by1};
                                for (const std::int64_t tx : bxs) {
                                    for (const std::int64_t ty : bys) {
                                        TapClass cls = TapClass::None;
                                        bool back = false;
                                        classifyRay(bi, static_cast<double>(tx),
                                                    static_cast<double>(ty), cls, back);
                                        switch (cls) {
                                        case TapClass::OwnTri:
                                            ++cOwnTri;
                                            break;
                                        case TapClass::OwnComp:
                                            ++cOwnComp;
                                            break;
                                        case TapClass::Foreign:
                                            ++cForeign;
                                            break;
                                        case TapClass::None:
                                            ++cNone;
                                            break;
                                        }
                                        if (back) {
                                            ++cBack;
                                        }
                                    }
                                }
                                tapBaseOwnTri = cOwnTri;
                                tapBaseOwnComp = cOwnComp;
                                tapBaseForeign = cForeign;
                                tapBaseNone = cNone;
                                tapBaseBackside = cBack;
                            }
                            // Production level taps (bilinear-weighted).
                            {
                                const double footprint = footprintFor(bi);
                                const arcmesh::Pyramid& pyramid = *sources[bi].pyramid;
                                const auto& level =
                                    pyramid.levels[chooseLevelOwn(pyramid, footprint)];
                                constexpr double kEps = 1e-4;
                                const double maxLX =
                                    static_cast<double>(level.image.width) - 1.0;
                                const double maxLY =
                                    static_cast<double>(level.image.height) - 1.0;
                                double lvlU =
                                    (projU[bi] + 0.5) / level.scaleX - 0.5;
                                double lvlV =
                                    (projV[bi] + 0.5) / level.scaleY - 0.5;
                                lvlU = std::clamp(std::clamp(lvlU, -kEps, maxLX + kEps), 0.0,
                                                  maxLX);
                                lvlV = std::clamp(std::clamp(lvlV, -kEps, maxLY + kEps), 0.0,
                                                  maxLY);
                                const auto lx0 = static_cast<std::int64_t>(std::floor(lvlU));
                                const auto ly0 = static_cast<std::int64_t>(std::floor(lvlV));
                                const auto lx1 = std::min<std::int64_t>(
                                    lx0 + 1, static_cast<std::int64_t>(level.image.width) - 1);
                                const auto ly1 = std::min<std::int64_t>(
                                    ly0 + 1, static_cast<std::int64_t>(level.image.height) - 1);
                                const double fx = lvlU - static_cast<double>(lx0);
                                const double fy = lvlV - static_cast<double>(ly0);
                                struct TapW {
                                    std::int64_t x;
                                    std::int64_t y;
                                    double w;
                                };
                                const std::array<TapW, 4> taps{{
                                    {lx0, ly0, (1.0 - fx) * (1.0 - fy)},
                                    {lx1, ly0, fx * (1.0 - fy)},
                                    {lx0, ly1, (1.0 - fx) * fy},
                                    {lx1, ly1, fx * fy},
                                }};
                                double wOwnTri = 0.0;
                                double wOwnComp = 0.0;
                                double wForeign = 0.0;
                                double wNone = 0.0;
                                double wBack = 0.0;
                                for (const TapW& tap : taps) {
                                    const double bu =
                                        (static_cast<double>(tap.x) + 0.5) * level.scaleX - 0.5;
                                    const double bv =
                                        (static_cast<double>(tap.y) + 0.5) * level.scaleY - 0.5;
                                    TapClass cls = TapClass::None;
                                    bool back = false;
                                    classifyRay(bi, bu, bv, cls, back);
                                    switch (cls) {
                                    case TapClass::OwnTri:
                                        wOwnTri += tap.w;
                                        break;
                                    case TapClass::OwnComp:
                                        wOwnComp += tap.w;
                                        break;
                                    case TapClass::Foreign:
                                        wForeign += tap.w;
                                        break;
                                    case TapClass::None:
                                        wNone += tap.w;
                                        break;
                                    }
                                    if (back) {
                                        wBack += tap.w;
                                    }
                                }
                                tapLevelOwnTriW = wOwnTri;
                                tapLevelOwnCompW = wOwnComp;
                                tapLevelForeignW = wForeign;
                                tapLevelNoneW = wNone;
                                tapLevelBacksideW = wBack;
                            }
                        }
                    }
                }

                if (csv) {
                    csv << x << "," << y << "," << slot << ","
                        << (srcValid(sourceTriangle) ? sourceTriangle : 4294967295ULL) << ","
                        << (chart == std::numeric_limits<std::uint32_t>::max() ? 4294967295ULL
                                                                               : chart)
                        << "," << (compId == std::numeric_limits<std::uint32_t>::max()
                                       ? 4294967295ULL
                                       : compId)
                        << "," << std::setprecision(15) << texelArea << "," << world.x << ","
                        << world.y << "," << world.z << ","
                        << (isValid ? "valid" : (isGutter ? "gutter_only" : "neither")) << ","
                        << attrName << "," << (isValid ? 1 : 0) << "," << (paintGeom ? 1 : 0)
                        << "," << (paintInterp ? 1 : 0) << "," << maxIncGAll << ","
                        << maxIncIAll << "," << dotNormals << "," << facingGeomViews << ","
                        << facingInterpViews << "," << prodVisibleViews << "," << prodDepthViews
                        << "," << prodMeshViews << "," << depthExcessMin << ","
                        << dotAwGeom << "," << awLen << "," << (awZero ? 1 : 0) << ","
                        << maxIncAWAll << "," << paintableAw << ","
                        << slotVertexDotGMin << "," << slotVertexDotGMax << ","
                        << slotSpreadMin << "," << slotRawAwMin << ","
                        << slotNeighMinDot << ","
                        << (slotW95.valid ? (slotW95.anyFail ? 1 : 0) : -1) << ","
                        << slotW95.nonpos << "," << slotW95.dotMin << "," << slotW95.dotSum
                        << "," << geomOnlyViews << "," << interpOnlyViews << ","
                        << bothFacingViews << "," << shadowGeomViews << ","
                        << shadowFullPassViews << "," << shadowDepthFailViews << ","
                        << shadowMeshFailViews << "," << shadowCandidateViews << ","
                        << shadowBestCandidate << "," << shadowBestIncG << ","
                        << shadowExcessMin << "," << shadowDepthRatioNearest << ","
                        << tapBaseOwnTri << "," << tapBaseOwnComp << "," << tapBaseForeign
                        << "," << tapBaseNone << "," << tapBaseBackside << ","
                        << tapLevelOwnTriW << "," << tapLevelOwnCompW << ","
                        << tapLevelForeignW << "," << tapLevelNoneW << ","
                        << tapLevelBacksideW << "\n";
                }
            }
        }
    }
    if (csv) {
        csv.flush();
    }
    secCensus = secondsSince(t0);

    // Rank components by faces descending (ties: covered descending).
    std::vector<std::uint32_t> order(compPaints.size());
    std::iota(order.begin(), order.end(), std::uint32_t{0});
    std::sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) {
        if (compPaints[a].faces != compPaints[b].faces) {
            return compPaints[a].faces > compPaints[b].faces;
        }
        return compPaints[a].covered > compPaints[b].covered;
    });
    std::vector<std::uint64_t> unpaintedByRank;
    unpaintedByRank.reserve(order.size());
    for (const std::uint32_t id : order) {
        unpaintedByRank.push_back(compPaints[id].neither + compPaints[id].gutterOnly);
    }
    const auto rankShare = [&](std::size_t topN) {
        std::uint64_t sum = 0;
        for (std::size_t i = 0; i < std::min(topN, unpaintedByRank.size()); ++i) {
            sum += unpaintedByRank[i];
        }
        const std::uint64_t total = statusNeither.count + statusGutter.count;
        return total == 0 ? 0.0 : static_cast<double>(sum) / static_cast<double>(total);
    };
    std::uint64_t componentsCoveredGe16 = 0;
    std::uint64_t componentsFracGt1pctGe16 = 0;
    for (const ComponentPaint& paint : compPaints) {
        if (paint.covered >= 16) {
            ++componentsCoveredGe16;
            const double frac =
                static_cast<double>(paint.neither + paint.gutterOnly) /
                static_cast<double>(paint.covered);
            if (frac > 0.01) {
                ++componentsFracGt1pctGe16;
            }
        }
    }

    std::size_t texValidOnly = 0, texGutterOnly = 0, texBoth = 0, texNeither = 0;
    for (std::size_t i = 0; i < texture.texelCount(); ++i) {
        const bool valid = texture.valid[i] != 0;
        const bool gutterFlag = texture.gutter[i] != 0;
        if (valid && gutterFlag) {
            ++texBoth;
        } else if (valid) {
            ++texValidOnly;
        } else if (gutterFlag) {
            ++texGutterOnly;
        } else {
            ++texNeither;
        }
    }

    const double coveredArea = statusValid.area + statusGutter.area + statusNeither.area;
    const double unpaintedArea =
        statusNeither.area + statusGutter.area; // not-valid texels (gutter-only expected 0)
    const double geomPaintableArea = paintGeomArea;
    (void)paintInterpArea;

    std::ostringstream j;
    j << "{\"schema\":\"w100-run-v1\",\"mode\":\"run\""
      << ",\"inputs\":{\"ply\":" << jsonString(plyPath)
      << ",\"rig\":" << jsonString(rig) << ",\"views\":" << viewsReq
      << ",\"elevation_deg\":" << jsonNumber(elevationDeg)
      << ",\"azimuth_phase_deg\":" << jsonNumber(azimuthPhaseDeg)
      << ",\"target_covered_texels\":" << jsonNumber(targetCoveredTexels)
      << ",\"dir\":[" << jsonNumber(singleDir.x) << "," << jsonNumber(singleDir.y) << ","
      << jsonNumber(singleDir.z) << "]"
      << ",\"image_size\":" << imageSize
      << ",\"coverage_fraction\":" << jsonNumber(coverageFraction)
      << ",\"distance_factor\":" << jsonNumber(distanceFactor)
      << ",\"cells_per_unit\":" << jsonNumber(cellsPerUnit)
      << ",\"atlas_cap\":" << atlasCap << ",\"gutter\":" << gutter
      << ",\"brute_stride\":" << bruteStride << "}"
      << ",\"mesh\":" << meshJson(mesh, read, audit)
      << ",\"bounds\":" << boundsJson(mesh)
      << ",\"vertex_components\":{\"count\":" << census.faceCounts.size()
      << ",\"face_counts_sorted_desc\":[";
    {
        std::vector<std::uint32_t> sorted = census.faceCounts;
        std::sort(sorted.begin(), sorted.end(), [](std::uint32_t a, std::uint32_t b) {
            return a > b;
        });
        for (std::size_t i = 0; i < sorted.size(); ++i) {
            if (i != 0) {
                j << ",";
            }
            j << sorted[i];
        }
    }
    j << "]}"
      << ",\"views\":[";
    {
        bool first = true;
        for (const arcmesh::Camera& camera : cameras) {
            if (!first) {
                j << ",";
            }
            first = false;
            const Vec3 centre = camera.worldToCamera.center();
            j << "{\"id\":" << camera.id
              << ",\"centre\":[" << jsonNumber(centre.x) << "," << jsonNumber(centre.y) << ","
              << jsonNumber(centre.z) << "]"
              << ",\"fx\":" << jsonNumber(camera.intrinsics.fx)
              << ",\"fy\":" << jsonNumber(camera.intrinsics.fy)
              << ",\"cx\":" << jsonNumber(camera.intrinsics.cx)
              << ",\"cy\":" << jsonNumber(camera.intrinsics.cy)
              << ",\"model\":" << static_cast<std::uint32_t>(camera.intrinsics.model) << "}";
        }
    }
    j << "],\"density\":{\"derived_texels_per_unit_reference_only\":" << jsonNumber(derived)
      << ",\"wanted_texels_per_unit\":" << jsonNumber(wanted)
      << ",\"geometry_world_area\":" << jsonNumber(meshWorldArea)
      << ",\"geometry_texels_per_unit\":" << jsonNumber(geometryTpu)
      << ",\"samples\":" << densitySamples
      << ",\"atlas_texels_per_unit\":" << jsonNumber(layout.texelsPerUnit) << "}"
      << ",\"atlas\":{\"width\":" << layout.width << ",\"height\":" << layout.height
      << ",\"requested_width\":" << layout.requestedAtlasSize
      << ",\"charts\":" << layout.charts.size()
      << ",\"duplicate_vertices\":" << layout.duplicateVertices
      << ",\"coverage\":" << jsonNumber(layout.coverage)
      << ",\"max_distortion\":" << jsonNumber(layout.maxDistortion)
      << ",\"mean_distortion\":" << jsonNumber(layout.meanDistortion)
      << ",\"flipped_triangles\":" << layout.flippedTriangles
      << ",\"texels_per_unit\":" << jsonNumber(layout.texelsPerUnit)
      << ",\"valid\":" << (atlasValid ? "true" : "false")
      << ",\"charting\":{\"grown\":" << layout.charting.grown
      << ",\"sub_texel_triangles\":" << layout.charting.subTexelTriangles
      << ",\"degenerate_triangles\":" << layout.charting.degenerateTriangles << "}}"
      << ",\"bake\":{\"texels\":" << bakeStats.texels
      << ",\"valid_texels\":" << bakeStats.validTexels
      << ",\"gutter_texels\":" << bakeStats.gutterTexels
      << ",\"no_view_texels\":" << bakeStats.noViewTexels
      << ",\"rejected_frustum\":" << bakeStats.rejectedFrustum
      << ",\"rejected_behind_camera\":" << bakeStats.rejectedBehindCamera
      << ",\"rejected_backface\":" << bakeStats.rejectedBackface
      << ",\"rejected_occluded\":" << bakeStats.rejectedOccluded
      << ",\"rejected_disagreement\":" << bakeStats.rejectedDisagreement
      << ",\"mean_sample_count\":" << jsonNumber(bakeStats.meanSampleCount)
      << ",\"mean_texel_footprint\":" << jsonNumber(bakeStats.meanTexelFootprint)
      << ",\"seam_colour_error\":" << jsonNumber(bakeStats.seamColourError)
      << ",\"seam_colour_error_before\":" << jsonNumber(bakeStats.seamColourErrorBefore)
      << ",\"seam_pairs\":" << bakeStats.seamPairs
      << ",\"seconds\":" << jsonNumber(bakeStats.seconds) << "}"
      << ",\"texture_counts\":{\"valid_only\":" << texValidOnly
      << ",\"gutter_only\":" << texGutterOnly << ",\"both\":" << texBoth
      << ",\"neither\":" << texNeither << ",\"texels\":" << texture.texelCount() << "}"
      << ",\"metrics\":{\"coverage\":" << jsonNumber(metrics.coverage)
      << ",\"coverage_fraction_of_texels_inside_triangles\":"
      << jsonNumber(metrics.coverageFractionOfTexelsInsideTriangles)
      << ",\"rect_fill_fraction\":" << jsonNumber(metrics.rectFillFraction)
      << ",\"observed_texels\":" << metrics.observedTexels
      << ",\"triangle_texels\":" << metrics.triangleTexels
      << ",\"rectangle_texels\":" << metrics.rectangleTexels
      << ",\"leaked_texels\":" << metrics.leakedTexels
      << ",\"leaked_texels_from_occlusion\":" << metrics.leakedTexelsFromOcclusion
      << ",\"sharpness_ratio\":" << jsonNumber(metrics.sharpnessRatio)
      << ",\"seconds\":" << jsonNumber(metrics.seconds) << "}"
      << ",\"census\":{"
      << "\"covered_dedup\":" << covered
      << ",\"status\":{"
      << "\"valid\":{\"count\":" << statusValid.count << ",\"area\":" << jsonNumber(statusValid.area) << "}"
      << ",\"gutter_only\":{\"count\":" << statusGutter.count << ",\"area\":" << jsonNumber(statusGutter.area) << "}"
      << ",\"neither\":{\"count\":" << statusNeither.count << ",\"area\":" << jsonNumber(statusNeither.area) << "}}"
      << ",\"attribution\":{";
    {
        bool first = true;
        for (std::size_t i = 0; i < attributionNames().size(); ++i) {
            if (!first) {
                j << ",";
            }
            first = false;
            j << "\"" << attributionNames()[i]
              << "\":{\"count\":" << attributionAgg[i].count
              << ",\"area\":" << jsonNumber(attributionAgg[i].area) << "}";
        }
    }
    j << "},\"ceilings\":{"
      << "\"paintable_geom_covered\":" << paintableGeomCovered
      << ",\"paintable_interp_covered\":" << paintableInterpCovered
      << ",\"paintable_geom_fraction\":"
      << jsonNumber(covered == 0 ? 0.0
                                 : static_cast<double>(paintableGeomCovered) /
                                       static_cast<double>(covered))
      << ",\"paintable_interp_fraction\":"
      << jsonNumber(covered == 0 ? 0.0
                                 : static_cast<double>(paintableInterpCovered) /
                                       static_cast<double>(covered))
      << ",\"paintable_geom_area\":"
      << jsonNumber(coveredArea == 0.0 ? 0.0 : geomPaintableArea)
      << ",\"covered_area\":" << jsonNumber(coveredArea)
      << ",\"paintable_geom_area_fraction\":"
      << jsonNumber(coveredArea == 0.0 ? 0.0 : geomPaintableArea / coveredArea)
      << ",\"painted_but_not_geom\":" << paintedNotGeom
      << ",\"painted_but_not_interp\":" << paintedNotInterp << "}"
      << ",\"crosstab\":{";
    {
        static const std::array<const char*, 8> kCellNames{
            "notvalid_not_geom_not_interp", "notvalid_not_geom_interp",
            "notvalid_geom_not_interp",    "notvalid_geom_interp",
            "valid_not_geom_not_interp",   "valid_not_geom_interp",
            "valid_geom_not_interp",       "valid_geom_interp"};
        for (std::size_t i = 0; i < 8; ++i) {
            if (i != 0) {
                j << ",";
            }
            j << "\"" << kCellNames[i] << "\":{\"count\":" << crosstab[i].count
              << ",\"area\":" << jsonNumber(crosstab[i].area) << "}";
        }
    }
    {
        std::vector<double> sortedExcess = fnDepthExcessMin;
        std::sort(sortedExcess.begin(), sortedExcess.end());
        const auto atQuantile = [&](double q) {
            if (sortedExcess.empty()) {
                return 0.0;
            }
            const double pos = q * static_cast<double>(sortedExcess.size() - 1);
            const auto lo = static_cast<std::size_t>(std::floor(pos));
            const auto hi = std::min(lo + 1, sortedExcess.size() - 1);
            const double frac = pos - static_cast<double>(lo);
            return sortedExcess[lo] * (1.0 - frac) + sortedExcess[hi] * frac;
        };
        std::uint64_t exLe105 = 0, exLe110 = 0, exLe125 = 0, exGt125 = 0;
        for (const double e : sortedExcess) {
            if (e <= 1.05) {
                ++exLe105;
            } else if (e <= 1.10) {
                ++exLe110;
            } else if (e <= 1.25) {
                ++exLe125;
            } else {
                ++exGt125;
            }
        }
        j << "},\"fn_depth\":{\"texels\":" << fnDepthExcessMin.size()
          << ",\"excess_min_overall\":" << jsonNumber(sortedExcess.empty() ? 0.0 : sortedExcess.front())
          << ",\"excess_median\":" << jsonNumber(atQuantile(0.5))
          << ",\"excess_max\":" << jsonNumber(sortedExcess.empty() ? 0.0 : sortedExcess.back())
          << ",\"excess_le_1_05\":" << exLe105 << ",\"excess_1_05_1_10\":" << exLe110
          << ",\"excess_1_10_1_25\":" << exLe125 << ",\"excess_gt_1_25\":" << exGt125 << "}"
          << ",\"parity\":{";
    }
    j << "\"predicted_painted_covered\":" << parityPredPainted
      << ",\"mismatch_pred_painted_invalid\":" << parityMismatchPredPaintedInvalid
      << ",\"mismatch_pred_unpainted_valid\":" << parityMismatchPredUnpaintedValid
      << ",\"source_not_visible\":" << sourceNotVisible << "}"
      << ",\"normals\":{"
      << "\"zero_geom_covered\":" << zeroGeom
      << ",\"zero_raw_interp_covered\":" << zeroRawInterp
      << ",\"dot_negative_covered\":" << dotNegative
      << ",\"dot_lt_half_covered\":" << dotLtHalf
      << ",\"dot_hist_10\":[";
    for (int i = 0; i < 10; ++i) {
        if (i != 0) {
            j << ",";
        }
        j << dotHist[static_cast<std::size_t>(i)];
    }
    j << "]";
    {
        std::uint64_t rawZeroVertices = 0;
        std::uint64_t awZeroVertices = 0;
        for (const VertexNormalDiag& vd : vertexDiag) {
            if (vd.rawZero) {
                ++rawZeroVertices;
            }
            if (vd.awZero) {
                ++awZeroVertices;
            }
        }
        j << ",\"raw_zero_vertices\":" << rawZeroVertices
          << ",\"aw_zero_vertices\":" << awZeroVertices
          << ",\"vertices\":" << vertexDiag.size()
          << ",\"faces\":" << mesh.triangles.size()
          << ",\"w95_fail_faces\":" << globalW95FailFaces
          << ",\"w95_majority_fail_faces\":" << globalW95MajorityFaces
          << ",\"w95_sum_fail_faces\":" << globalW95SumFaces
          << ",\"fold_faces_neigh_negative\":" << globalFoldFaces;
    }
    j << "}"
      << ",\"first_reason_unpainted_per_view\":{"
      << "\"behind\":" << firstReasonUnpainted[0]
      << ",\"frustum\":" << firstReasonUnpainted[1]
      << ",\"backface\":" << firstReasonUnpainted[2]
      << ",\"occluded_by_depth\":" << firstReasonUnpainted[3]
      << ",\"occluded_by_mesh\":" << firstReasonUnpainted[4]
      << ",\"visible\":" << firstReasonUnpainted[5] << "}"
      << ",\"ray_validation\":{"
      << "\"sampled_texels\":" << raySampledTexels
      << ",\"comparisons\":" << rayComparisons
      << ",\"mismatches\":" << rayMismatches
      << ",\"brute_stride\":" << bruteStride << "}"
      << ",\"area_weighting\":{"
      << "\"covered_area\":" << jsonNumber(coveredArea)
      << ",\"not_valid_area\":" << jsonNumber(unpaintedArea)
      << ",\"area_weighted_not_valid_fraction\":"
      << jsonNumber(coveredArea == 0.0 ? 0.0 : unpaintedArea / coveredArea) << "}"
      << ",\"concentration\":{"
      << "\"unpainted_largest_component_share\":" << jsonNumber(rankShare(1))
      << ",\"unpainted_top3_share\":" << jsonNumber(rankShare(3))
      << ",\"unpainted_top5_share\":" << jsonNumber(rankShare(5))
      << ",\"components_covered_ge16\":" << componentsCoveredGe16
      << ",\"components_unpainted_frac_gt_0.01_ge16\":" << componentsFracGt1pctGe16 << "}"
      << ",\"components\":[";
    {
        bool first = true;
        for (const std::uint32_t id : order) {
            const ComponentPaint& paint = compPaints[id];
            if (!first) {
                j << ",";
            }
            first = false;
            j << "{\"census_id\":" << paint.censusId
              << ",\"faces\":" << paint.faces
              << ",\"vertices\":" << paint.vertices
              << ",\"covered\":" << paint.covered
              << ",\"valid\":" << paint.valid
              << ",\"gutter_only\":" << paint.gutterOnly
              << ",\"neither\":" << paint.neither
              << ",\"area_covered\":" << jsonNumber(paint.areaCovered)
              << ",\"area_neither\":" << jsonNumber(paint.areaNeither)
              << ",\"attribution\":{";
            bool firstAttr = true;
            for (std::size_t i = 0; i < attributionNames().size(); ++i) {
                if (!firstAttr) {
                    j << ",";
                }
                firstAttr = false;
                j << "\"" << attributionNames()[i]
                  << "\":{\"count\":" << paint.attribution[i].count
                  << ",\"area\":" << jsonNumber(paint.attribution[i].area) << "}";
            }
            {
                const CompNormalDiag& cd = compNormalDiags[id];
                j << "},\"normal_diag\":{"
                  << "\"signed_volume\":" << jsonNumber(cd.signedVolume)
                  << ",\"vector_area_mag\":" << jsonNumber(cd.vectorAreaMag)
                  << ",\"faces\":" << cd.faces
                  << ",\"w95_fail_faces\":" << cd.w95FailFaces
                  << ",\"raw_neg_faces\":" << cd.rawNegFaces
                  << ",\"aw_neg_faces\":" << cd.awNegFaces
                  << ",\"flip_candidate_faces\":" << cd.flipCandidateFaces
                  << ",\"mean_dot_raw_geom\":" << jsonNumber(cd.meanDotRawGeom)
                  << ",\"mean_dot_aw_geom\":" << jsonNumber(cd.meanDotAwGeom) << "}";
            }
            j << "}";
        }
    }
    j << "]}"
      << ",\"seconds\":{\"read\":" << jsonNumber(secRead)
      << ",\"views\":" << jsonNumber(secViews)
      << ",\"atlas\":" << jsonNumber(secAtlas)
      << ",\"bake\":" << jsonNumber(secBake)
      << ",\"eval\":" << jsonNumber(secEval)
      << ",\"census\":" << jsonNumber(secCensus)
      << ",\"total\":" << jsonNumber(secondsSince(totalStart)) << "}}\n";
    writeJson(args.need("out"), j.str());
    std::cout << "w100 run ok covered=" << covered << " valid=" << statusValid.count
              << " neither=" << statusNeither.count << "\n";
    return 0;
}

// ---------------------------------------------------------------- selftest
ViewPred mkPred(bool behind, bool outside, double incG, double incI, bool rayClear,
                bool prodFull, bool prodNoDepth, bool prodNeither)
{
    ViewPred p;
    p.behind = behind;
    p.outside = outside;
    p.incG = incG;
    p.incI = incI;
    p.rayKnown = true;
    p.rayClear = rayClear;
    p.prodFullVisible = prodFull;
    p.prodNoDepthVisible = prodNoDepth;
    p.prodNeitherVisible = prodNeither;
    return p;
}

int runSelftest()
{
    int failures = 0;
    const auto expect = [&](const char* name, Attribution got, Attribution want) {
        if (got != want) {
            std::cerr << "w100 selftest FAIL " << name << " got " << attributionNames()[static_cast<std::size_t>(got)]
                      << " want " << attributionNames()[static_cast<std::size_t>(want)] << "\n";
            ++failures;
        }
    };
    // FN_sampling: paintable both, production visible, yet unpainted.
    expect("fn_sampling",
           classifyAttribution({mkPred(false, false, 0.9, 0.9, true, true, true, true)}),
           Attribution::FN_sampling);
    // FN_depth: full rejects, no-depth accepts.
    expect("fn_depth",
           classifyAttribution({mkPred(false, false, 0.9, 0.9, true, false, true, true)}),
           Attribution::FN_depth);
    // FN_meshray: depth removal still rejects, neither accepts.
    expect("fn_meshray",
           classifyAttribution({mkPred(false, false, 0.9, 0.9, true, false, false, true)}),
           Attribution::FN_meshray);
    // FN_other: paintableInterp exists but even neither rejects (assertion bucket).
    expect("fn_other",
           classifyAttribution({mkPred(false, false, 0.9, 0.9, true, false, false, false)}),
           Attribution::FN_other);
    // FN_normal: geometric facing + clear, interpolated facing fails everywhere.
    expect("fn_normal",
           classifyAttribution({mkPred(false, false, 0.9, -0.9, true, false, false, false),
                                mkPred(false, false, 0.5, 0.1, true, false, false, false)}),
           Attribution::FN_normal);
    // G_behind_all: every view behind.
    expect("g_behind",
           classifyAttribution({mkPred(true, false, -2, -2, false, false, false, false),
                                mkPred(true, false, -2, -2, false, false, false, false)}),
           Attribution::G_behind_all);
    // G_frustum_all: in front but all outside.
    expect("g_frustum",
           classifyAttribution({mkPred(false, true, 0.9, 0.9, false, false, false, false)}),
           Attribution::G_frustum_all);
    // G_facing_geom_all: in image, ray clear, geometric facing below floor.
    expect("g_facing",
           classifyAttribution({mkPred(false, false, -0.9, -0.9, true, false, false, false),
                                mkPred(false, false, 0.05, 0.05, true, false, false, false)}),
           Attribution::G_facing_geom_all);
    // G_occluded_all_facing: facing views exist but every one is blocked;
    // a clear rear view (geometric backface) must not reclassify it.
    expect("g_occluded",
           classifyAttribution({mkPred(false, false, 0.9, 0.9, false, false, false, false),
                                mkPred(false, false, -0.9, -0.9, true, false, false, false)}),
           Attribution::G_occluded_all_facing);
    // Paintable via second view: FN_depth needs the paintableInterp view only.
    expect("fn_depth_second_view",
           classifyAttribution({mkPred(false, false, 0.9, -0.5, true, false, false, false),
                                mkPred(false, false, 0.8, 0.8, true, false, true, true)}),
           Attribution::FN_depth);
    // W98-omitted cell: paintableInterp WITHOUT paintableGeom must stay in
    // G_* (geometric ceiling fails), not leak into FN_*. Facing-geom absent.
    expect("g_facing_with_interp",
           classifyAttribution({mkPred(false, false, -0.9, 0.9, true, false, false, false),
                                mkPred(false, false, 0.05, 0.8, true, false, false, false)}),
           Attribution::G_facing_geom_all);
    // Same omission cell via occlusion: geometric facing exists but every
    // facing view is blocked, while an interp-facing view is clear.
    expect("g_occluded_with_interp",
           classifyAttribution({mkPred(false, false, 0.9, 0.9, false, false, false, false),
                                mkPred(false, false, -0.9, 0.9, true, false, false, false)}),
           Attribution::G_occluded_all_facing);
    // Geometry-only density: sqrt(target/area), zero area rejected.
    {
        const double tpu = geometryTexelsPerUnit(4.0, 131072.0);
        const double want = std::sqrt(131072.0 / 4.0);
        if (!(std::fabs(tpu - want) <= 1e-12 * want) || geometryTexelsPerUnit(0.0, 131072.0) > 0.0 ||
            geometryTexelsPerUnit(4.0, 0.0) > 0.0) {
            std::cerr << "w100 selftest FAIL geometry density tpu=" << tpu << "\n";
            ++failures;
        }
    }
    // Farthest-depth replica: nearest foreground within reach wins rejection;
    // a far own-surface pixel within reach must be the farthest.
    {
        arcmesh::Camera cam;
        cam.width = 5;
        cam.height = 5;
        std::vector<arcmesh::SweepPixel> dm(25);
        for (auto& px : dm) {
            px.valid = true;
            px.depth = 2.0;
        }
        dm[2 * 5 + 2].depth = 3.0; // centre pixel itself is deeper
        double far = 0.0;
        const bool known = farthestValidDepthOwn(cam, dm.data(), 2.0, 2.0, 1.5, far);
        if (!known || far != 3.0) {
            std::cerr << "w100 selftest FAIL farthest depth known=" << known << " far=" << far << "\n";
            ++failures;
        }
        const bool known2 = farthestValidDepthOwn(cam, dm.data(), 2.0, 2.0, 0.0, far);
        if (!known2 || far != 3.0) {
            std::cerr << "w100 selftest FAIL farthest depth r0 known=" << known2 << " far=" << far << "\n";
            ++failures;
        }
    }

    // Own-BVH vs brute on a known occluder.
    arcmesh::Mesh tiny;
    tiny.vertices = {{{0, 0, 0}, {0, 0, -1}, 0.0f}, {{2, 0, 0}, {0, 0, -1}, 0.0f},
                     {{0, 2, 0}, {0, 0, -1}, 0.0f}, {{0, 0, 1}, {0, 0, -1}, 0.0f},
                     {{2, 0, 1}, {0, 0, -1}, 0.0f}, {{0, 2, 1}, {0, 0, -1}, 0.0f}};
    tiny.triangles = {{0, 1, 2}, {3, 4, 5}};
    OwnBvh bvh;
    bvh.build(tiny);
    const Vec3 origin{0.5, 0.5, 0};
    const Vec3 dirFwd{0, 0, 1};
    const Vec3 dirBack{0, 0, -1};
    const bool ownBlocked = !bvh.clear(origin, dirFwd, 1e-9, 3.0, 0);
    const bool bruteBlocked = !bruteClear(tiny, origin, dirFwd, 1e-9, 3.0, 0);
    const bool ownFree = bvh.clear(origin, dirBack, 1e-9, 3.0, 0);
    const bool bruteFree = bruteClear(tiny, origin, dirBack, 1e-9, 3.0, 0);
    if (!ownBlocked || !bruteBlocked || !ownFree || !bruteFree) {
        std::cerr << "w100 selftest FAIL ray occluder ownBlocked=" << ownBlocked
                  << " bruteBlocked=" << bruteBlocked << " ownFree=" << ownFree
                  << " bruteFree=" << bruteFree << "\n";
        ++failures;
    }

    // Rig equality: same view count, distance, focal for sphere/yring/zring
    // at elevation 40 with a common azimuth phase of 37 degrees.
    {
        arcmesh::Mesh box;
        const Vec3 nrm{0, 0, 1};
        const float conf = 0.0f;
        box.vertices = {{{-1, -1, -1}, nrm, conf}, {{1, -1, -1}, nrm, conf},
                        {{1, 1, -1}, nrm, conf},  {{-1, 1, -1}, nrm, conf},
                        {{-1, -1, 1}, nrm, conf}, {{1, -1, 1}, nrm, conf},
                        {{1, 1, 1}, nrm, conf},  {{-1, 1, 1}, nrm, conf}};
        box.triangles = {{0, 1, 2}, {0, 2, 3}, {4, 6, 5}, {4, 7, 6}};
        const auto yr = makeRig(box, "yring", 24, 40.0, 37.0, Vec3{0, 0, 1}, 512, 0.7, 3.0);
        const auto zr = makeRig(box, "zring", 24, 40.0, 37.0, Vec3{0, 0, 1}, 512, 0.7, 3.0);
        const auto sp = makeRig(box, "sphere", 24, 40.0, 37.0, Vec3{0, 0, 1}, 512, 0.7, 3.0);
        const auto rigFail = [&](const char* what) {
            std::cerr << "w100 selftest FAIL rig equality: " << what << "\n";
            ++failures;
        };
        if (yr.size() != 24 || zr.size() != 24 || sp.size() != 24) {
            rigFail("view count");
        } else {
            const RigFrame fr = rigFrame(box);
            const double wantDist = 3.0 * fr.radius;
            const double wantFocal = rigFocal(fr, 512, 512, 0.7, 3.0);
            const auto checkRig = [&](const std::vector<arcmesh::Camera>& cams, const char* tag) {
                for (const auto& cam : cams) {
                    const Vec3 eye = cam.worldToCamera.center();
                    if (std::fabs(arcmesh::norm(eye - fr.centre) - wantDist) > 1e-9 * wantDist ||
                        std::fabs(cam.intrinsics.fx - wantFocal) > 1e-9 * wantFocal ||
                        std::fabs(cam.intrinsics.fy - wantFocal) > 1e-9 * wantFocal ||
                        cam.width != 512 || cam.height != 512) {
                        rigFail(tag);
                        return;
                    }
                }
            };
            checkRig(yr, "yring distance/focal");
            checkRig(zr, "zring distance/focal");
            checkRig(sp, "sphere distance/focal");
            // First-view directions pin the cone definitions and the phase.
            constexpr double kPiT = 3.14159265358979323846;
            const double el = 40.0 * kPiT / 180.0;
            const double ph = 37.0 * kPiT / 180.0;
            const Vec3 wantY{std::cos(el) * std::cos(ph), std::sin(el),
                             std::cos(el) * std::sin(ph)};
            const Vec3 wantZ{std::cos(el) * std::cos(ph), std::cos(el) * std::sin(ph),
                             std::sin(el)};
            const Vec3 gotY = arcmesh::normalized(yr[0].worldToCamera.center() - fr.centre);
            const Vec3 gotZ = arcmesh::normalized(zr[0].worldToCamera.center() - fr.centre);
            if (arcmesh::norm(gotY - wantY) > 1e-12 || arcmesh::norm(gotZ - wantZ) > 1e-12) {
                rigFail("first-view cone direction/phase");
            }
            // Sphere first view: phi = phase (golden angle * 0).
            const double frac0 = 0.5 / 24.0;
            const double cosT = 1.0 - 2.0 * frac0;
            const double sinT = std::sqrt(std::max(0.0, 1.0 - cosT * cosT));
            const Vec3 wantS{sinT * std::cos(ph), cosT, sinT * std::sin(ph)};
            const Vec3 gotS = arcmesh::normalized(sp[0].worldToCamera.center() - fr.centre);
            if (arcmesh::norm(gotS - wantS) > 1e-12) {
                rigFail("sphere first-view phase");
            }
        }
    }

    // W100: nearest-hit BVH vs brute on the same occluder mesh.
    {
        const NearestHit ownN = bvh.nearest(Vec3{0.5, 0.5, 3}, Vec3{0, 0, -1}, 1e-9, 100.0);
        const NearestHit bruteN =
            bruteNearest(tiny, Vec3{0.5, 0.5, 3}, Vec3{0, 0, -1}, 1e-9, 100.0);
        const NearestHit ownFree = bvh.nearest(Vec3{0.5, 0.5, 3}, Vec3{0, 0, 1}, 1e-9, 100.0);
        if (!ownN.hit || !bruteN.hit || ownN.tri != 1u || bruteN.tri != 1u ||
            std::fabs(ownN.t - 2.0) > 1e-12 || std::fabs(bruteN.t - 2.0) > 1e-12 ||
            ownFree.hit) {
            std::cerr << "w100 selftest FAIL nearest hit\n";
            ++failures;
        }
    }
    // W100: tap classification pure table.
    {
        const bool tapOk =
            classifyTap(true, 5u, 5u, 0, 0) == TapClass::OwnTri &&
            classifyTap(true, 7u, 5u, 0, 0) == TapClass::OwnComp &&
            classifyTap(true, 7u, 5u, 1, 0) == TapClass::Foreign &&
            classifyTap(false, 7u, 5u, 0, 0) == TapClass::None &&
            tapBackside(true, 0.1) && !tapBackside(true, 0.9) && !tapBackside(false, -1.0);
        if (!tapOk) {
            std::cerr << "w100 selftest FAIL tap classification\n";
            ++failures;
        }
    }
    // W100: W95 majority/sum predicate table.
    {
        const auto p1 = w95Pred({-1.0, -1.0, -1.0}, {true, true, true});
        const auto p2 = w95Pred({0.5, 0.5, -1.0}, {true, true, true});
        const auto p3 = w95Pred({0.5, 0.5, 0.1}, {true, true, true});
        const auto p4 = w95Pred({0.5, 0.5, 0.1}, {true, false, true});
        if (!p1.valid || !p1.majorityFail || !p1.sumFail || !p1.anyFail || p1.nonpos != 3 ||
            !p2.valid || p2.majorityFail || !p2.sumFail || p2.nonpos != 1 ||
            !p3.valid || p3.anyFail || p3.nonpos != 0 || p4.valid) {
            std::cerr << "w100 selftest FAIL w95 predicates\n";
            ++failures;
        }
    }
    // W100: AW cancellation at a fold-shared vertex (equal/opposite
    // incident face area vectors sum to zero).
    {
        arcmesh::Mesh fold;
        const Vec3 nrm{0, 0, 1};
        const float conf = 0.0f;
        fold.vertices = {{{0, 0, 0}, nrm, conf},
                         {{1, 0, 0}, nrm, conf},
                         {{0, 1, 0}, nrm, conf},
                         {{-1, 0, 0}, nrm, conf}};
        fold.triangles = {{0, 1, 2}, {0, 3, 2}};
        const auto fd = computeVertexNormalDiag(fold);
        if (!fd[0].awZero || fd[1].awZero || !fd[2].awZero || fd[3].awZero) {
            std::cerr << "w100 selftest FAIL aw fold cancellation\n";
            ++failures;
        }
    }
    // W100: doublecone rig equality at phase 83 (12 Y + 12 Z).
    {
        arcmesh::Mesh box;
        const Vec3 nrm{0, 0, 1};
        const float conf = 0.0f;
        box.vertices = {{{-1, -1, -1}, nrm, conf}, {{1, -1, -1}, nrm, conf},
                        {{1, 1, -1}, nrm, conf},  {{-1, 1, -1}, nrm, conf},
                        {{-1, -1, 1}, nrm, conf}, {{1, -1, 1}, nrm, conf},
                        {{1, 1, 1}, nrm, conf},  {{-1, 1, 1}, nrm, conf}};
        box.triangles = {{0, 1, 2}, {0, 2, 3}, {4, 6, 5}, {4, 7, 6}};
        const auto dc = makeRig(box, "doublecone", 24, 40.0, 83.0, Vec3{0, 0, 1}, 512, 0.7, 3.0);
        const auto sp = makeRig(box, "sphere", 24, 40.0, 83.0, Vec3{0, 0, 1}, 512, 0.7, 3.0);
        bool dcOk = dc.size() == 24u && sp.size() == 24u;
        if (dcOk) {
            const RigFrame fr = rigFrame(box);
            const double wantDist = 3.0 * fr.radius;
            const double wantFocal = rigFocal(fr, 512, 512, 0.7, 3.0);
            for (const auto& cam : dc) {
                const Vec3 eye = cam.worldToCamera.center();
                if (std::fabs(arcmesh::norm(eye - fr.centre) - wantDist) > 1e-9 * wantDist ||
                    std::fabs(cam.intrinsics.fx - wantFocal) > 1e-9 * wantFocal ||
                    cam.width != 512 || cam.height != 512) {
                    dcOk = false;
                    break;
                }
            }
            constexpr double kPiT = 3.14159265358979323846;
            const double el = 40.0 * kPiT / 180.0;
            const double ph = 83.0 * kPiT / 180.0;
            const Vec3 wantY{std::cos(el) * std::cos(ph), std::sin(el),
                             std::cos(el) * std::sin(ph)};
            const Vec3 wantZ{std::cos(el) * std::cos(ph), std::cos(el) * std::sin(ph),
                             std::sin(el)};
            const Vec3 gotY = arcmesh::normalized(dc[0].worldToCamera.center() - fr.centre);
            const Vec3 gotZ12 = arcmesh::normalized(dc[12].worldToCamera.center() - fr.centre);
            if (arcmesh::norm(gotY - wantY) > 1e-12 || arcmesh::norm(gotZ12 - wantZ) > 1e-12) {
                dcOk = false;
            }
            bool threw = false;
            try {
                (void)makeRig(box, "doublecone", 23, 40.0, 83.0, Vec3{0, 0, 1}, 512, 0.7, 3.0);
            } catch (const std::exception&) {
                threw = true;
            }
            if (!threw) {
                dcOk = false;
            }
        }
        if (!dcOk) {
            std::cerr << "w100 selftest FAIL doublecone rig\n";
            ++failures;
        }
    }

    if (failures > 0) {
        std::cerr << "w100 selftest FAILURES=" << failures << "\n";
        return 4;
    }
    std::cout << "w100 selftest ok\n";
    return 0;
}

} // namespace

int main(int count, char* args[])
{
    try {
        const Args parsed = parseArgs(count, args);
        if (parsed.mode == "selftest") {
            return runSelftest();
        }
        return runMain(parsed);
    } catch (const std::exception& error) {
        std::cerr << "w100_probe: " << error.what() << '\n';
        return 3;
    }
}
