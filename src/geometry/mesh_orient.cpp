#include "geometry/mesh_orient.h"

#include "geometry/bvh.h"
#include "geometry/math.h"
#include "geometry/mesh_audit.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <sstream>
#include <set>
#include <unordered_map>
#include <utility>

namespace arcmesh {

namespace {

struct EdgeIncident {
    std::uint32_t face = 0;
    bool forward = false; // true when the face traverses min -> max
};

// key = (min << 32) | max over the undirected vertex pair
[[nodiscard]] std::unordered_map<std::uint64_t, std::vector<EdgeIncident>> edgeMapOf(
    const Mesh& mesh)
{
    std::unordered_map<std::uint64_t, std::vector<EdgeIncident>> edges;
    edges.reserve(mesh.triangles.size() * 3);
    for (std::uint32_t face = 0; face < mesh.triangles.size(); ++face) {
        const auto& t = mesh.triangles[face];
        const std::uint32_t corners[3] = {t[0], t[1], t[2]};
        for (int e = 0; e < 3; ++e) {
            const std::uint32_t a = corners[e];
            const std::uint32_t b = corners[(e + 1) % 3];
            const std::uint64_t key =
                (static_cast<std::uint64_t>(std::min(a, b)) << 32) | std::max(a, b);
            edges[key].push_back({face, a < b});
        }
    }
    return edges;
}

[[nodiscard]] Vec3 faceNormal(const Mesh& mesh, const std::array<std::uint32_t, 3>& t)
{
    const Vec3& a = mesh.vertices[t[0]].position;
    const Vec3& b = mesh.vertices[t[1]].position;
    const Vec3& c = mesh.vertices[t[2]].position;
    return cross(b - a, c - a);
}

[[nodiscard]] std::size_t countMisoriented(const std::unordered_map<std::uint64_t,
                                                         std::vector<EdgeIncident>>& edges)
{
    std::size_t misoriented = 0;
    for (const auto& [key, incident] : edges) {
        (void)key;
        if (incident.size() == 2 && incident[0].forward == incident[1].forward) {
            ++misoriented;
        }
    }
    return misoriented;
}

// Plane of a triangle: unit normal and offset (dot(n, x) = off).
void planeOf(const Vec3& a, const Vec3& b, const Vec3& c, Vec3& n, double& off)
{
    n = cross(b - a, c - a);
    const double len = norm(n);
    if (len > 0.0) {
        n = n / len;
    }
    off = dot(n, a);
}

// 2D separating-axis overlap; true only for a fat (positive-area) overlap, so
// triangles merely touching along an edge or vertex do not count.
bool fatOverlap2D(const double a[3][2], const double b[3][2], double scale)
{
    const double eps = 1e-9 * scale * scale;
    for (int tri = 0; tri < 2; ++tri) {
        const double(*t)[2] = tri == 0 ? a : b;
        for (int e = 0; e < 3; ++e) {
            const double ex = t[(e + 1) % 3][0] - t[e][0];
            const double ey = t[(e + 1) % 3][1] - t[e][1];
            const double nx = -ey, ny = ex;
            double minA = 1e300, maxA = -1e300, minB = 1e300, maxB = -1e300;
            for (int i = 0; i < 3; ++i) {
                const double pa = a[i][0] * nx + a[i][1] * ny;
                const double pb = b[i][0] * nx + b[i][1] * ny;
                minA = std::min(minA, pa);
                maxA = std::max(maxA, pa);
                minB = std::min(minB, pb);
                maxB = std::max(maxB, pb);
            }
            if (maxA <= minB + eps || maxB <= minA + eps) {
                return false;
            }
        }
    }
    return true;
}

// Conservative triangle-triangle intersection: true when the triangles share
// interior points. Coplanar pairs are decided by the fat 2D overlap; non-coplanar
// pairs by positive-length overlap of the plane-intersection segments (point
// touches allowed).
bool triTriFat(const Vec3& p0, const Vec3& p1, const Vec3& p2, const Vec3& q0,
               const Vec3& q1, const Vec3& q2, double scale)
{
    Vec3 n1;
    double o1;
    planeOf(p0, p1, p2, n1, o1);
    Vec3 n2;
    double o2;
    planeOf(q0, q1, q2, n2, o2);
    const double d[3] = {dot(n2, p0 - q0), dot(n2, p1 - q0), dot(n2, p2 - q0)};
    const double e[3] = {dot(n1, q0 - p0), dot(n1, q1 - p0), dot(n1, q2 - p0)};
    const double eps = 1e-9 * std::max(1.0, scale);
    const bool allAbove = d[0] > eps && d[1] > eps && d[2] > eps;
    const bool allBelow = d[0] < -eps && d[1] < -eps && d[2] < -eps;
    const bool allAbove2 = e[0] > eps && e[1] > eps && e[2] > eps;
    const bool allBelow2 = e[0] < -eps && e[1] < -eps && e[2] < -eps;
    if (allAbove || allBelow || allAbove2 || allBelow2) {
        return false;
    }
    const bool coplanar = std::fabs(d[0]) <= eps && std::fabs(d[1]) <= eps &&
                          std::fabs(d[2]) <= eps;
    if (coplanar) {
        Vec3 ref = std::fabs(n1.z) < 0.9 ? Vec3{0.0, 0.0, 1.0} : Vec3{1.0, 0.0, 0.0};
        const Vec3 u = normalized(cross(ref, n1));
        const Vec3 v = cross(n1, u);
        double a[3][2] = {{dot(p0, u), dot(p0, v)},
                          {dot(p1, u), dot(p1, v)},
                          {dot(p2, u), dot(p2, v)}};
        double b[3][2] = {{dot(q0, u), dot(q0, v)},
                          {dot(q1, u), dot(q1, v)},
                          {dot(q2, u), dot(q2, v)}};
        return fatOverlap2D(a, b, scale);
    }
    const Vec3 dir = cross(n1, n2);
    const double dirLen = norm(dir);
    if (!(dirLen > 0.0)) {
        return false; // parallel distinct planes
    }
    const Vec3 axis = dir / dirLen;
    auto interval = [&](const Vec3* tri, const double* dist, const Vec3& planePoint) {
        double lo = 1e300, hi = -1e300;
        bool any = false;
        for (int i = 0; i < 3; ++i) {
            const int j = (i + 1) % 3;
            if ((dist[i] > eps && dist[j] < -eps) || (dist[i] < -eps && dist[j] > eps)) {
                const double t = dist[i] / (dist[i] - dist[j]);
                const Vec3 point = tri[i] + (tri[j] - tri[i]) * t;
                const double proj = dot(axis, point - planePoint);
                lo = std::min(lo, proj);
                hi = std::max(hi, proj);
                any = true;
            } else if (std::fabs(dist[i]) <= eps) {
                const double proj = dot(axis, tri[i] - planePoint);
                lo = std::min(lo, proj);
                hi = std::max(hi, proj);
                any = true;
            }
        }
        return std::pair<double, double>{any ? lo : 0.0, any ? hi : 0.0};
    };
    const Vec3 ptri[3] = {p0, p1, p2};
    const Vec3 qtri[3] = {q0, q1, q2};
    const auto i1 = interval(ptri, d, q0);
    const auto i2 = interval(qtri, e, p0);
    return std::max(i1.first, i2.first) < std::min(i1.second, i2.second) - eps;
}

// Observed-observed audit predicate: a pair is a violation only when the triangles
// overlap beyond the geometric feature they actually share. A shared vertex allows a
// point touch at that vertex; a shared edge additionally allows the edge itself - for
// two non-coplanar triangles sharing an edge the intersection is confined to the line
// of that edge by geometry, so only a coplanar positive-area overlap beyond the edge
// (fat 2D overlap) is a self-intersection. Pairs sharing no vertex get the plain
// conservative test: any positive-length crossing or positive-area coplanar overlap.
bool triTriBeyondSharedFeature(const Vec3 p[3], const Vec3 q[3], int shared, double scale)
{
    if (shared < 2) {
        return triTriFat(p[0], p[1], p[2], q[0], q[1], q[2], scale);
    }
    Vec3 n2;
    double o2;
    planeOf(q[0], q[1], q[2], n2, o2);
    const double eps = 1e-9 * std::max(1.0, scale);
    const bool coplanar = std::fabs(dot(n2, p[0] - q[0])) <= eps &&
                          std::fabs(dot(n2, p[1] - q[0])) <= eps &&
                          std::fabs(dot(n2, p[2] - q[0])) <= eps;
    if (!coplanar) {
        return false; // distinct planes through the shared edge: contact is the edge only
    }
    return triTriFat(p[0], p[1], p[2], q[0], q[1], q[2], scale);
}

double axisOf(const Vec3& p, int axis)
{
    return axis == 0 ? p.x : (axis == 1 ? p.y : p.z);
}

bool bboxOverlap(const Vec3& a0, const Vec3& a1, const Vec3& a2, const Vec3& b0,
                 const Vec3& b1, const Vec3& b2)
{
    const double eps = 1e-12;
    for (int axis = 0; axis < 3; ++axis) {
        const double aLo =
            std::min({axisOf(a0, axis), axisOf(a1, axis), axisOf(a2, axis)}) - eps;
        const double aHi =
            std::max({axisOf(a0, axis), axisOf(a1, axis), axisOf(a2, axis)}) + eps;
        const double bLo =
            std::min({axisOf(b0, axis), axisOf(b1, axis), axisOf(b2, axis)}) - eps;
        const double bHi =
            std::max({axisOf(b0, axis), axisOf(b1, axis), axisOf(b2, axis)}) + eps;
        if (aHi < bLo || bHi < aLo) {
            return false;
        }
    }
    return true;
}

// --- Bounding-volume hierarchy over triangle boxes -----------------------------------
//
// The all-pairs observed audit is exact but quadratic: on a real 100k-face
// reconstruction it cannot run, and refusing every such mesh is not a useful
// product. This tree enumerates only bbox-overlapping pairs, each unordered pair
// exactly once, so the same proof obligation is discharged in O(n log n + k)
// instead of O(n^2). Deterministic: median split on the widest centroid axis,
// ties by index.

struct TriBox {
    Vec3 lo;
    Vec3 hi;
};

struct BvhNode {
    Vec3 lo;
    Vec3 hi;
    std::uint32_t left = 0;  // interior: first child
    std::uint32_t right = 0; // interior: second child (NOT left + 1: the left
                             // subtree is emitted depth-first and spans several nodes)
    std::uint32_t first = 0; // leaf: first slot in order
    std::uint32_t count = 0; // 0 = interior
};

bool boxesOverlap(const Vec3& aLo, const Vec3& aHi, const Vec3& bLo, const Vec3& bHi)
{
    return aLo.x <= bHi.x && bLo.x <= aHi.x && aLo.y <= bHi.y && bLo.y <= aHi.y &&
           aLo.z <= bHi.z && bLo.z <= aHi.z;
}

class BoxTree {
public:
    using Triangle = std::array<std::uint32_t, 3>;

    void build(const std::vector<Vec3>& positions, const std::vector<Triangle>& triangles)
    {
        const std::size_t count = triangles.size();
        boxes_.resize(count);
        order_.resize(count);
        for (std::size_t i = 0; i < count; ++i) {
            const auto& t = triangles[i];
            const Vec3& a = positions[t[0]];
            const Vec3& b = positions[t[1]];
            const Vec3& c = positions[t[2]];
            boxes_[i].lo = Vec3{std::min({a.x, b.x, c.x}), std::min({a.y, b.y, c.y}),
                                std::min({a.z, b.z, c.z})};
            boxes_[i].hi = Vec3{std::max({a.x, b.x, c.x}), std::max({a.y, b.y, c.y}),
                                std::max({a.z, b.z, c.z})};
            order_[i] = static_cast<std::uint32_t>(i);
        }
        nodes_.clear();
        nodes_.reserve(count == 0 ? 1 : 2 * (count / kLeafSize + 1));
        if (count == 0) {
            return;
        }
        buildNode(0, static_cast<std::uint32_t>(count));
    }

    void build(const Mesh& mesh)
    {
        std::vector<Vec3> positions;
        positions.reserve(mesh.vertices.size());
        for (const auto& vertex : mesh.vertices) {
            positions.push_back(vertex.position);
        }
        build(positions, mesh.triangles);
    }

    template <typename Visit>
    void forEachOverlappingPair(Visit&& visit) const
    {
        if (nodes_.empty()) {
            return;
        }
        forEachPairRecursive(0, 0, visit);
    }

    [[nodiscard]] const TriBox& box(std::uint32_t triangle) const { return boxes_[triangle]; }

    template <typename Visit>
    void query(const Vec3& lo, const Vec3& hi, Visit&& visit) const
    {
        if (nodes_.empty()) {
            return;
        }
        std::vector<std::uint32_t> stack{0};
        while (!stack.empty()) {
            const std::uint32_t node = stack.back();
            stack.pop_back();
            const BvhNode& n = nodes_[node];
            if (!boxesOverlap(lo, hi, n.lo, n.hi)) {
                continue;
            }
            if (n.count == 0) {
                stack.push_back(n.left);
                stack.push_back(n.right);
                continue;
            }
            for (std::uint32_t slot = n.first; slot < n.first + n.count; ++slot) {
                visit(order_[slot]);
            }
        }
    }

private:
    static constexpr std::uint32_t kLeafSize = 8;

    [[nodiscard]] Vec3 centroid(std::uint32_t triangle) const
    {
        return (boxes_[triangle].lo + boxes_[triangle].hi) * 0.5;
    }

    std::uint32_t buildNode(std::uint32_t first, std::uint32_t count)
    {
        const std::uint32_t index = static_cast<std::uint32_t>(nodes_.size());
        nodes_.push_back({});
        Vec3 lo = boxes_[order_[first]].lo;
        Vec3 hi = boxes_[order_[first]].hi;
        Vec3 cLo = centroid(order_[first]);
        Vec3 cHi = cLo;
        for (std::uint32_t i = first + 1; i < first + count; ++i) {
            const TriBox& box = boxes_[order_[i]];
            lo = Vec3{std::min(lo.x, box.lo.x), std::min(lo.y, box.lo.y),
                      std::min(lo.z, box.lo.z)};
            hi = Vec3{std::max(hi.x, box.hi.x), std::max(hi.y, box.hi.y),
                      std::max(hi.z, box.hi.z)};
            const Vec3 c = centroid(order_[i]);
            cLo = Vec3{std::min(cLo.x, c.x), std::min(cLo.y, c.y), std::min(cLo.z, c.z)};
            cHi = Vec3{std::max(cHi.x, c.x), std::max(cHi.y, c.y), std::max(cHi.z, c.z)};
        }
        nodes_[index].lo = lo;
        nodes_[index].hi = hi;
        if (count <= kLeafSize) {
            nodes_[index].first = first;
            nodes_[index].count = count;
            return index;
        }
        const double dx = cHi.x - cLo.x;
        const double dy = cHi.y - cLo.y;
        const double dz = cHi.z - cLo.z;
        const int axis = dx >= dy && dx >= dz ? 0 : (dy >= dz ? 1 : 2);
        const std::uint32_t middle = first + count / 2;
        std::nth_element(order_.begin() + first, order_.begin() + middle,
                         order_.begin() + first + count, [&](std::uint32_t a, std::uint32_t b) {
                             const Vec3 ca = centroid(a);
                             const Vec3 cb = centroid(b);
                             const double va = axis == 0 ? ca.x : (axis == 1 ? ca.y : ca.z);
                             const double vb = axis == 0 ? cb.x : (axis == 1 ? cb.y : cb.z);
                             if (va != vb) {
                                 return va < vb;
                             }
                             return a < b;
                         });
        // Depth-first build: the left subtree consumes several node slots, so the right
        // child is recorded explicitly and must never be addressed as left + 1.
        const std::uint32_t left = buildNode(first, middle - first);
        const std::uint32_t right = buildNode(middle, first + count - middle);
        nodes_[index].left = left;
        nodes_[index].right = right;
        nodes_[index].count = 0;
        return index;
    }

    template <typename Visit>
    void forEachPairRecursive(std::uint32_t a, std::uint32_t b, Visit& visit) const
    {
        const BvhNode& na = nodes_[a];
        const BvhNode& nb = nodes_[b];
        if (!boxesOverlap(na.lo, na.hi, nb.lo, nb.hi)) {
            return;
        }
        const bool leafA = na.count != 0;
        const bool leafB = nb.count != 0;
        if (leafA && leafB) {
            if (a == b) {
                for (std::uint32_t i = na.first; i < na.first + na.count; ++i) {
                    for (std::uint32_t j = i + 1; j < na.first + na.count; ++j) {
                        visit(order_[i], order_[j]);
                    }
                }
            } else {
                for (std::uint32_t i = na.first; i < na.first + na.count; ++i) {
                    for (std::uint32_t j = nb.first; j < nb.first + nb.count; ++j) {
                        visit(order_[i], order_[j]);
                    }
                }
            }
            return;
        }
        // descend into the larger node; for a==b split both children against each other
        if (a == b) {
            const std::uint32_t left = na.left;
            const std::uint32_t right = na.right;
            forEachPairRecursive(left, left, visit);
            forEachPairRecursive(left, right, visit);
            forEachPairRecursive(right, right, visit);
            return;
        }
        const double volumeA = (na.hi.x - na.lo.x) * (na.hi.y - na.lo.y) * (na.hi.z - na.lo.z);
        const double volumeB = (nb.hi.x - nb.lo.x) * (nb.hi.y - nb.lo.y) * (nb.hi.z - nb.lo.z);
        if (!leafA && (leafB || volumeA >= volumeB)) {
            forEachPairRecursive(na.left, b, visit);
            forEachPairRecursive(na.right, b, visit);
        } else {
            forEachPairRecursive(a, nb.left, visit);
            forEachPairRecursive(a, nb.right, visit);
        }
    }

    std::vector<TriBox> boxes_;
    std::vector<BvhNode> nodes_;
    std::vector<std::uint32_t> order_;
};

// Penetration-depth-aware triangle-triangle violation test.
//
// `tol` is an absolute numerical band, not a licence: a pair is a violation only
// when the triangles interpenetrate by more than `tol`. Near-touching triangles
// that only share coordinates inside the band are treated as touching, because a
// float32 export cannot distinguish them anyway. For non-coplanar pairs the depth
// is the farthest vertex distance beyond the other plane; for coplanar pairs it is
// the 2D overlap width from the separating-axis intervals.
double convexOverlapDepth2D(const double a[3][2], const double b[3][2])
{
    double depth = 1e300;
    for (int tri = 0; tri < 2; ++tri) {
        const double(*t)[2] = tri == 0 ? a : b;
        for (int e = 0; e < 3; ++e) {
            const double ex = t[(e + 1) % 3][0] - t[e][0];
            const double ey = t[(e + 1) % 3][1] - t[e][1];
            const double len = std::sqrt(ex * ex + ey * ey);
            if (!(len > 0.0)) {
                return 0.0;
            }
            const double nx = -ey / len;
            const double ny = ex / len;
            double minA = 1e300, maxA = -1e300, minB = 1e300, maxB = -1e300;
            for (int i = 0; i < 3; ++i) {
                const double pa = a[i][0] * nx + a[i][1] * ny;
                const double pb = b[i][0] * nx + b[i][1] * ny;
                minA = std::min(minA, pa);
                maxA = std::max(maxA, pa);
                minB = std::min(minB, pb);
                maxB = std::max(maxB, pb);
            }
            const double overlap = std::min(maxA, maxB) - std::max(minA, minB);
            if (overlap <= 0.0) {
                return 0.0;
            }
            depth = std::min(depth, overlap);
        }
    }
    return depth;
}

enum class TriRelation { none, touch, cross };

// Classify a triangle pair. `touch` means the closed triangles meet only within the
// physical band (a point/sliver contact); `cross` means an overlap beyond the band.
// Shared features are allowed to touch; a nonincident touch is a violation at the caller.
TriRelation triTriRelation(const Vec3 p[3], const Vec3 q[3], int shared, double tol)
{
    Vec3 n1;
    double o1;
    planeOf(p[0], p[1], p[2], n1, o1);
    Vec3 n2;
    double o2;
    planeOf(q[0], q[1], q[2], n2, o2);
    const double d[3] = {dot(n2, p[0] - q[0]), dot(n2, p[1] - q[0]), dot(n2, p[2] - q[0])};
    const double e[3] = {dot(n1, q[0] - p[0]), dot(n1, q[1] - p[0]), dot(n1, q[2] - p[0])};
    const double band = std::max(tol, 1e-12);
    if ((d[0] > band && d[1] > band && d[2] > band) ||
        (d[0] < -band && d[1] < -band && d[2] < -band) ||
        (e[0] > band && e[1] > band && e[2] > band) ||
        (e[0] < -band && e[1] < -band && e[2] < -band)) {
        return TriRelation::none;
    }
    const double depth = std::max({std::fabs(d[0]), std::fabs(d[1]), std::fabs(d[2]),
                                   std::fabs(e[0]), std::fabs(e[1]), std::fabs(e[2])});
    const double numerical = std::max(1e-15, band * 1e-6);
    const bool coplanar = std::fabs(d[0]) <= band && std::fabs(d[1]) <= band &&
                          std::fabs(d[2]) <= band;
    if (coplanar) {
        Vec3 ref = std::fabs(n1.z) < 0.9 ? Vec3{0.0, 0.0, 1.0} : Vec3{1.0, 0.0, 0.0};
        const Vec3 u = normalized(cross(ref, n1));
        const Vec3 v = cross(n1, u);
        double a[3][2];
        double b[3][2];
        for (int i = 0; i < 3; ++i) {
            a[i][0] = dot(p[i], u);
            a[i][1] = dot(p[i], v);
            b[i][0] = dot(q[i], u);
            b[i][1] = dot(q[i], v);
        }
        const double overlapDepth = convexOverlapDepth2D(a, b);
        if (!(overlapDepth > numerical)) {
            return TriRelation::none;
        }
        return overlapDepth <= band ? TriRelation::touch : TriRelation::cross;
    }
    if (shared >= 2) {
        // Distinct planes through a shared edge can only meet along that edge.
        return TriRelation::none;
    }
    if (depth <= band) {
        // Near-coplanar but not within the coplanar branch; the contact distance check
        // handles the ambiguous case instead of manufacturing a crossing.
        return TriRelation::none;
    }
    const Vec3 dir = cross(n1, n2);
    const double dirLen = norm(dir);
    if (!(dirLen > 0.0)) {
        return TriRelation::none;
    }
    const Vec3 axis = dir / dirLen;
    // The interval must use only a tiny numeric epsilon for a vertex "on" the plane. Using
    // the physical contact band here injects near-plane vertices into the line interval;
    // for a shallow plane angle that projection lands far from the true intersection and
    // manufactures a crossing that exact arithmetic does not support.
    auto interval = [&](const Vec3* tri, const double* dist, const Vec3& planePoint) {
        double lo = 1e300, hi = -1e300;
        bool any = false;
        for (int i = 0; i < 3; ++i) {
            const int j = (i + 1) % 3;
            if ((dist[i] > numerical && dist[j] < -numerical) ||
                (dist[i] < -numerical && dist[j] > numerical)) {
                const double t = dist[i] / (dist[i] - dist[j]);
                const Vec3 point = tri[i] + (tri[j] - tri[i]) * t;
                const double proj = dot(axis, point - planePoint);
                lo = std::min(lo, proj);
                hi = std::max(hi, proj);
                any = true;
            } else if (std::fabs(dist[i]) <= numerical) {
                const double proj = dot(axis, tri[i] - planePoint);
                lo = std::min(lo, proj);
                hi = std::max(hi, proj);
                any = true;
            }
        }
        return std::pair<double, double>{any ? lo : 0.0, any ? hi : 0.0};
    };
    const Vec3 qt[3] = {q[0], q[1], q[2]};
    // Both intervals MUST be projected from the same origin. Projecting each triangle
    // from its own first vertex puts them in different frames and can turn a real
    // crossing into a zero-length overlap (false negative).
    const Vec3 origin = p[0];
    const auto i1 = interval(p, d, origin);
    const auto i2 = interval(qt, e, origin);
    const double overlap = std::min(i1.second, i2.second) - std::max(i1.first, i2.first);
    if (!(overlap > numerical)) {
        return TriRelation::none;
    }
    return overlap <= band ? TriRelation::touch : TriRelation::cross;
}


// Conservative nonincident contact test: a vertex of either closed triangle within `band`
// of the other closed triangle, or two edges within `band`. Used only for pairs that share
// no vertex, where any touch is an unlabelled self-contact rather than an adjacent feature.
double pointSegmentDistance(const Vec3& point, const Vec3& a, const Vec3& b)
{
    const Vec3 ab = b - a;
    const double lengthSq = dot(ab, ab);
    if (!(lengthSq > 0.0)) {
        return norm(point - a);
    }
    double t = dot(point - a, ab) / lengthSq;
    t = std::max(0.0, std::min(1.0, t));
    return norm(point - (a + ab * t));
}

double segmentSegmentDistance(const Vec3& p0, const Vec3& p1, const Vec3& q0, const Vec3& q1)
{
    const Vec3 u = p1 - p0;
    const Vec3 v = q1 - q0;
    const Vec3 w = p0 - q0;
    const double a = dot(u, u);
    const double b = dot(u, v);
    const double c = dot(v, v);
    const double d = dot(u, w);
    const double e = dot(v, w);
    const double denom = a * c - b * b;
    double s = 0.0;
    double t = 0.0;
    if (denom > 1e-18) {
        s = (b * e - c * d) / denom;
    } else if (a > 0.0) {
        s = -d / a;
    }
    s = std::max(0.0, std::min(1.0, s));
    if (c > 0.0) {
        t = (b * s + e) / c;
    }
    t = std::max(0.0, std::min(1.0, t));
    if (a > 0.0) {
        s = std::max(0.0, std::min(1.0, (b * t - d) / a));
    }
    return norm((p0 + u * s) - (q0 + v * t));
}

double pointTriangleDistance(const Vec3& x, const Vec3 p[3], double cutoff)
{
    Vec3 n;
    double off;
    planeOf(p[0], p[1], p[2], n, off);
    const double planeDistance = std::fabs(dot(n, x) - off);
    if (planeDistance > cutoff) {
        return planeDistance;
    }
    const Vec3 projected = x - n * (dot(n, x) - off);
    Vec3 ref = std::fabs(n.z) < 0.9 ? Vec3{0.0, 0.0, 1.0} : Vec3{1.0, 0.0, 0.0};
    const Vec3 u = normalized(cross(ref, n));
    const Vec3 v = cross(n, u);
    auto orient = [&](const Vec3& a, const Vec3& b, const Vec3& c) {
        const double ax = dot(a, u), ay = dot(a, v);
        const double bx = dot(b, u), by = dot(b, v);
        const double cx = dot(c, u), cy = dot(c, v);
        return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
    };
    const double o0 = orient(p[0], p[1], projected);
    const double o1 = orient(p[1], p[2], projected);
    const double o2 = orient(p[2], p[0], projected);
    const double areaEps =
        1e-12 * (norm(p[1] - p[0]) + norm(p[2] - p[1]) + norm(p[0] - p[2]));
    const bool inside = (o0 >= -areaEps && o1 >= -areaEps && o2 >= -areaEps) ||
                        (o0 <= areaEps && o1 <= areaEps && o2 <= areaEps);
    if (inside) {
        return planeDistance;
    }
    return std::min({pointSegmentDistance(x, p[0], p[1]),
                     pointSegmentDistance(x, p[1], p[2]),
                     pointSegmentDistance(x, p[2], p[0])});
}

double triTriContactDistance(const Vec3 p[3], const Vec3 q[3])
{
    double best = 1e300;
    for (int k = 0; k < 3; ++k) {
        best = std::min(best, pointTriangleDistance(p[k], q, 1e300));
        best = std::min(best, pointTriangleDistance(q[k], p, 1e300));
    }
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            best = std::min(best, segmentSegmentDistance(p[i], p[(i + 1) % 3], q[j],
                                                         q[(j + 1) % 3]));
        }
    }
    return best;
}

} // namespace

ObservedAudit auditObservedEmbedding(const Mesh& mesh, const FillOptions& options,
                                     bool bruteForce)
{
    ObservedAudit audit;
    if (mesh.triangles.empty()) {
        audit.complete = true;
        return audit;
    }
    for (const auto& t : mesh.triangles) {
        for (int k = 0; k < 3; ++k) {
            if (t[k] >= mesh.vertices.size()) {
                audit.invalidIndices = true;
                audit.complete = false;
                return audit;
            }
        }
    }
    Vec3 lo = mesh.vertices[mesh.triangles[0][0]].position;
    Vec3 hi = lo;
    for (const auto& vertex : mesh.vertices) {
        lo = Vec3{std::min(lo.x, vertex.position.x), std::min(lo.y, vertex.position.y),
                  std::min(lo.z, vertex.position.z)};
        hi = Vec3{std::max(hi.x, vertex.position.x), std::max(hi.y, vertex.position.y),
                  std::max(hi.z, vertex.position.z)};
    }
    const double diagonal = norm(hi - lo);
    audit.tolerance = options.geometricTolerance > 0.0 ? options.geometricTolerance
                                                       : 1e-6 * diagonal;
    BoxTree bvh;
    bvh.build(mesh);
    std::size_t tested = 0;
    bool complete = true;
    // One narrow-phase path used by both broadphases, so the brute-force oracle and the
    // tree cannot silently disagree.
    auto testPair = [&](std::uint32_t i, std::uint32_t j) {
        // The tree narrows to overlapping node boxes; only an overlapping individual
        // triangle box is a real candidate. This also makes the work count directly
        // comparable with the brute-force oracle.
        const TriBox& boxI = bvh.box(i);
        const TriBox& boxJ = bvh.box(j);
        if (!boxesOverlap(boxI.lo, boxI.hi, boxJ.lo, boxJ.hi)) {
            return;
        }
        if (tested >= options.maxCandidatePairs) {
            complete = false;
            return;
        }
        ++tested;
        const auto& ti = mesh.triangles[i];
        const auto& tj = mesh.triangles[j];
        int shared = 0;
        for (int a = 0; a < 3; ++a) {
            for (int b = 0; b < 3; ++b) {
                if (ti[a] == tj[b]) {
                    ++shared;
                }
            }
        }
        const Vec3 p[3] = {mesh.vertices[ti[0]].position, mesh.vertices[ti[1]].position,
                           mesh.vertices[ti[2]].position};
        const Vec3 q[3] = {mesh.vertices[tj[0]].position, mesh.vertices[tj[1]].position,
                           mesh.vertices[tj[2]].position};
        if (shared == 3) {
            // The same three vertices twice: a double-sided duplicate face, not a crossing.
            ++audit.duplicateFacePairs;
            ++audit.intersections;
            return;
        }
        const TriRelation relation = triTriRelation(p, q, shared, audit.tolerance);
        bool violation = false;
        bool contact = false;
        if (relation == TriRelation::cross) {
            violation = true;
        } else if (relation == TriRelation::touch) {
            // A shared vertex/edge may touch; a nonincident touch is a self-contact.
            violation = shared == 0;
            contact = violation;
        } else if (shared == 0) {
            const double gap = triTriContactDistance(p, q);
            if (gap <= audit.tolerance) {
                violation = true;
                contact = true;
                audit.maxContactGap = std::max(audit.maxContactGap, gap);
            }
        }
        if (!violation) {
            return;
        }
        ++audit.intersections;
        if (contact) {
            ++audit.nonincidentContacts;
            audit.maxContactGap =
                std::max(audit.maxContactGap, triTriContactDistance(p, q));
            if (audit.contactExamples.size() < 20) {
                audit.contactExamples.push_back(
                    {static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(j)});
            }
            return;
        }
        if (audit.crossingExamples.size() < 20) {
            audit.crossingExamples.push_back(
                {static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(j)});
        }
        Vec3 n1;
        double o1;
        Vec3 n2;
        double o2;
        planeOf(p[0], p[1], p[2], n1, o1);
        planeOf(q[0], q[1], q[2], n2, o2);
        double depth = 0.0;
        for (int k = 0; k < 3; ++k) {
            depth = std::max(depth, std::fabs(dot(n2, p[k] - q[0])));
            depth = std::max(depth, std::fabs(dot(n1, q[k] - p[0])));
        }
        audit.maxPenetration = std::max(audit.maxPenetration, depth);
    };
    if (bruteForce) {
        // Oracle: every unordered pair whose boxes overlap, exactly the set the tree must
        // enumerate. O(n^2), used only by tests and small evidence meshes.
        for (std::uint32_t i = 0; i < mesh.triangles.size(); ++i) {
            const TriBox& a = bvh.box(i);
            for (std::uint32_t j = i + 1; j < mesh.triangles.size(); ++j) {
                const TriBox& b = bvh.box(j);
                if (boxesOverlap(a.lo, a.hi, b.lo, b.hi)) {
                    testPair(i, j);
                }
            }
        }
    } else {
        bvh.forEachOverlappingPair(testPair);
    }
    audit.candidatePairs = tested;
    audit.testedPairs = tested;
    audit.complete = complete;
    return audit;
}

OrientationResult orientMeshConsistent(const Mesh& mesh)
{
    OrientationResult result;
    result.mesh = mesh;
    result.flippedFaceMask.assign(mesh.triangles.size(), 0);
    if (mesh.triangles.empty()) {
        return result;
    }
    for (const auto& t : mesh.triangles) {
        for (int k = 0; k < 3; ++k) {
            if (t[k] >= mesh.vertices.size()) {
                throw std::invalid_argument(
                    "mesh has a face corner outside the vertex array (index " +
                    std::to_string(t[k]) + " with " + std::to_string(mesh.vertices.size()) +
                    " vertices)");
            }
        }
    }
    const auto edges = edgeMapOf(mesh);
    result.misorientedEdgesBefore = countMisoriented(edges);
    result.nonManifoldEdges = 0;
    for (const auto& [key, incident] : edges) {
        (void)key;
        if (incident.size() > 2) {
            ++result.nonManifoldEdges;
        }
    }

    // Breadth-first over faces through manifold edges (exactly two incident faces): two
    // faces sharing an edge must traverse it in opposite directions, so a neighbour
    // reached over an edge traversed the same way is flipped relative to this face.
    const std::size_t faceCount = mesh.triangles.size();
    std::vector<std::int8_t> sign(faceCount, 0); // 0 = unvisited, +-1 = orientation
    std::vector<std::uint32_t> componentOf(faceCount, 0);
    std::vector<std::vector<std::uint32_t>> componentFaces;
    std::vector<std::uint32_t> stack;
    for (std::uint32_t seed = 0; seed < faceCount; ++seed) {
        if (sign[seed] != 0) {
            continue;
        }
        const std::uint32_t component = static_cast<std::uint32_t>(componentFaces.size());
        componentFaces.push_back({});
        sign[seed] = 1;
        componentOf[seed] = component;
        stack.push_back(seed);
        while (!stack.empty()) {
            const std::uint32_t face = stack.back();
            stack.pop_back();
            componentFaces.back().push_back(face);
            const auto& t = mesh.triangles[face];
            const std::uint32_t corners[3] = {t[0], t[1], t[2]};
            for (int e = 0; e < 3; ++e) {
                const std::uint32_t a = corners[e];
                const std::uint32_t b = corners[(e + 1) % 3];
                const std::uint64_t key =
                    (static_cast<std::uint64_t>(std::min(a, b)) << 32) | std::max(a, b);
                const auto it = edges.find(key);
                if (it == edges.end() || it->second.size() != 2) {
                    continue; // boundary or non-manifold: no orientation constraint
                }
                for (const EdgeIncident& incident : it->second) {
                    if (incident.face == face || sign[incident.face] != 0) {
                        continue;
                    }
                    // same traversal direction => opposite orientation
                    sign[incident.face] =
                        static_cast<std::int8_t>(sign[face] * (incident.forward == (a < b) ? -1 : 1));
                    componentOf[incident.face] = component;
                    stack.push_back(incident.face);
                }
            }
        }
    }
    result.components = componentFaces.size();

    // Per component, choose the global flip that agrees with the original (field-gradient)
    // vertex normals, so a closed component keeps its outward winding and an open one keeps
    // the orientation the extractor measured.
    for (const auto& component : componentFaces) {
        double agreement = 0.0;
        for (const std::uint32_t face : component) {
            const auto& t = mesh.triangles[face];
            const Vec3 geometric = faceNormal(mesh, t);
            const Vec3 vote = mesh.vertices[t[0]].normal + mesh.vertices[t[1]].normal +
                              mesh.vertices[t[2]].normal;
            agreement += dot(geometric, vote);
        }
        const bool flipComponent = agreement < 0.0;
        for (const std::uint32_t face : component) {
            std::int8_t effective = static_cast<std::int8_t>(sign[face] * (flipComponent ? -1 : 1));
            if (effective < 0) {
                std::swap(result.mesh.triangles[face][1], result.mesh.triangles[face][2]);
                result.flippedFaceMask[face] = 1;
                ++result.flippedFaces;
            }
        }
    }

    // Vertex normals as area-weighted face normals of the oriented copy: what a consumer
    // that smooths over the face graph will compute, so stored normals and winding agree
    // everywhere except across non-manifold edges.
    std::vector<Vec3> normals(mesh.vertices.size(), Vec3{0.0, 0.0, 0.0});
    for (const auto& t : result.mesh.triangles) {
        const Vec3 geometric = faceNormal(result.mesh, t);
        for (const std::uint32_t corner : t) {
            normals[corner] = normals[corner] + geometric;
        }
    }
    for (std::size_t v = 0; v < mesh.vertices.size(); ++v) {
        const double length = norm(normals[v]);
        if (length > 0.0) {
            result.mesh.vertices[v].normal = normals[v] / length;
        }
        // a zero-length sum (e.g. a vertex used only by cancelling slivers) keeps its
        // original gradient normal rather than becoming a zero vector
    }

    result.misorientedEdgesAfter = countMisoriented(edgeMapOf(result.mesh));
    return result;
}

FillResult fillBoundaryLoops(const Mesh& mesh, const FillOptions& options)
{
    FillResult result;
    result.mesh = mesh;
    result.inferred.assign(mesh.triangles.size(), 0);
    if (mesh.triangles.empty()) {
        result.ok = true;
        return result;
    }

    // A face corner outside the vertex array would make every later index read undefined;
    // refuse before touching any position, so a malformed mesh can never be certified.
    for (const auto& t : mesh.triangles) {
        for (int k = 0; k < 3; ++k) {
            if (t[k] >= mesh.vertices.size()) {
                result.ok = false;
                result.refusal = "the mesh has a face corner outside the vertex array (index " +
                                 std::to_string(t[k]) + " with " +
                                 std::to_string(mesh.vertices.size()) +
                                 " vertices); export with --export-policy preserve";
                return result;
            }
        }
    }
    // Finite and non-degenerate input is required even when no caps are added (an
    // already-closed mesh goes through these checks too, not just the cap branch).
    for (const auto& vertex : mesh.vertices) {
        if (!isFinite(vertex.position)) {
            result.ok = false;
            result.refusal = "the mesh has a non-finite vertex position; export with "
                             "--export-policy preserve";
            return result;
        }
    }
    for (const auto& t : mesh.triangles) {
        if (t[0] == t[1] || t[1] == t[2] || t[0] == t[2] ||
            norm(faceNormal(mesh, t)) == 0.0) {
            result.ok = false;
            result.refusal = "the mesh has a degenerate (repeated-index or zero-area) face; "
                             "export with --export-policy preserve";
            return result;
        }
    }

    const Mesh& observed = result.mesh;
    // The observed face list is captured before any cap is appended: `observed` is a
    // reference to result.mesh, whose triangle vector grows during cap construction.
    const std::vector<std::array<std::uint32_t, 3>> observedFaces = observed.triangles;
    const auto edges = edgeMapOf(observed);
    // Duplicate observed faces (same three vertices) are a double-sided sheet, not a
    // crossing; detect them directly so the diagnosis is actionable.
    {
        std::set<std::array<std::uint32_t, 3>> seenTriples;
        std::size_t duplicates = 0;
        for (const auto& t : observedFaces) {
            std::array<std::uint32_t, 3> sorted{t[0], t[1], t[2]};
            std::sort(sorted.begin(), sorted.end());
            if (!seenTriples.insert(sorted).second) {
                ++duplicates;
            }
        }
        if (duplicates > 0) {
            result.ok = false;
            result.refusal = "the mesh has " + std::to_string(duplicates) +
                             " duplicate faces (the same three vertices twice), which form a "
                             "double-sided sheet; export with --export-policy preserve";
            return result;
        }
    }
    result.nonManifoldEdges = 0;
    for (const auto& [key, incident] : edges) {
        (void)key;
        if (incident.size() > 2) {
            ++result.nonManifoldEdges;
        }
    }
    if (result.nonManifoldEdges > 0) {
        result.refusal = "mesh has " + std::to_string(result.nonManifoldEdges) +
                         " non-manifold edges, so boundary loops are ambiguous and no fill is "
                         "published; export with --export-policy preserve";
        return result;
    }

    // Observed-observed self-intersection audit through a BVH broadphase. Pairs sharing a
    // vertex are NOT skipped wholesale: only the actual shared feature (a point touch at a
    // shared vertex, the edge itself for a shared edge) is allowed, so an overlap beyond
    // that feature is still caught. A mesh that already intersects itself cannot be
    // certified as an embedded closed surface, no matter what the fill does. A mesh too
    // large for the bounded broadphase is refused, never partially audited.
    const ObservedAudit observedAudit = auditObservedEmbedding(observed, options);
    result.tolerance = observedAudit.tolerance;
    result.candidatePairs = observedAudit.candidatePairs;
    if (!observedAudit.complete) {
        result.ok = false;
        result.refusal = "the observed mesh exceeds the bounded intersection broadphase (" +
                         std::to_string(observedAudit.candidatePairs) +
                         " candidate pairs); export with --export-policy preserve";
        return result;
    }
    if (observedAudit.intersections > 0) {
        std::ostringstream message;
        const std::size_t crossings = observedAudit.intersections -
                                      observedAudit.nonincidentContacts -
                                      observedAudit.duplicateFacePairs;
        message << observedAudit.intersections
                << " observed face pairs are invalid ("
                << crossings << " crossings, deepest penetration " << observedAudit.maxPenetration
                << "; " << observedAudit.nonincidentContacts
                << " nonincident contacts within " << observedAudit.tolerance
                << ", largest gap " << observedAudit.maxContactGap << "; "
                << observedAudit.duplicateFacePairs
                << " duplicate faces); the observed surface is not an embedded manifold at this "
                   "tolerance, so no closed surface can be certified; export with "
                   "--export-policy preserve";
        result.ok = false;
        result.refusal = message.str();
        return result;
    }

    // --- Boundary graph -------------------------------------------------------------
    // Directed boundary edges as their single incident face traverses them. A manifold
    // boundary vertex has exactly one in and one out edge. A vertex with two of each is a
    // pinch: two surface fans meeting at one point. No cap can make that point manifold
    // without moving observed geometry (splitting the fans leaves two shells touching at
    // the same point), so a pinched boundary is refused, never welded or deleted.
    struct BoundaryEdge {
        std::uint32_t from = 0;
        std::uint32_t to = 0;
    };
    std::vector<BoundaryEdge> boundaryEdges;
    {
        std::vector<std::pair<std::uint64_t, std::vector<EdgeIncident>>> sortedEdges(
            edges.begin(), edges.end());
        std::sort(sortedEdges.begin(), sortedEdges.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        for (const auto& [key, incident] : sortedEdges) {
            if (incident.size() != 1) {
                continue;
            }
            const std::uint32_t maxV = static_cast<std::uint32_t>(key & 0xffffffffu);
            const std::uint32_t minV = static_cast<std::uint32_t>(key >> 32);
            const std::uint32_t from = incident[0].forward ? minV : maxV;
            const std::uint32_t to = incident[0].forward ? maxV : minV;
            boundaryEdges.push_back({from, to});
        }
    }
    std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> inEdges;
    std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> outEdges;
    for (std::uint32_t id = 0; id < boundaryEdges.size(); ++id) {
        outEdges[boundaryEdges[id].from].push_back(id);
        inEdges[boundaryEdges[id].to].push_back(id);
    }
    std::vector<std::uint32_t> boundaryVertices;
    {
        std::unordered_map<std::uint32_t, bool> seen;
        for (const auto& edge : boundaryEdges) {
            seen[edge.from] = true;
            seen[edge.to] = true;
        }
        for (const auto& [vertex, present] : seen) {
            (void)present;
            boundaryVertices.push_back(vertex);
        }
        std::sort(boundaryVertices.begin(), boundaryVertices.end());
    }
    std::unordered_map<std::uint32_t, std::uint32_t> nextEdge;
    std::vector<std::string> problems;
    std::string pinchExample;
    for (const std::uint32_t vertex : boundaryVertices) {
        const auto inIt = inEdges.find(vertex);
        const auto outIt = outEdges.find(vertex);
        const std::size_t inCount = inIt == inEdges.end() ? 0 : inIt->second.size();
        const std::size_t outCount = outIt == outEdges.end() ? 0 : outIt->second.size();
        if (inCount != 1 || outCount != 1) {
            ++result.ambiguousBoundaryVertices;
            if (inCount == 2 && outCount == 2) {
                ++result.pinchedBoundaryVertices;
            }
            if (pinchExample.empty()) {
                pinchExample = "boundary vertex " + std::to_string(vertex) + " has " +
                               std::to_string(inCount) + " in and " + std::to_string(outCount) +
                               " out boundary edges";
            }
            continue;
        }
        nextEdge[inIt->second.front()] = outIt->second.front();
    }
    if (!problems.empty() || result.pinchedBoundaryVertices > 0) {
        result.ok = false;
        std::ostringstream message;
        if (result.ambiguousBoundaryVertices > 0) {
            message << result.ambiguousBoundaryVertices
                    << " boundary vertices are not simple manifold boundary points";
            if (result.pinchedBoundaryVertices > 0) {
                message << " (" << result.pinchedBoundaryVertices
                        << " are two-fan pinches: two surface fans meet at one point";
                if (result.ambiguousBoundaryVertices > result.pinchedBoundaryVertices) {
                    message << "; the rest have 2 in/0 out or 0 in/2 out boundary edges, a "
                               "locally inconsistent orientation";
                }
                message << "; e.g. " << pinchExample << ")";
            }
            message << ". A cap cannot make those points manifold without moving observed "
                       "geometry, so no watertight surface is published";
        } else {
            message << problems.front();
        }
        message << "; export with --export-policy preserve";
        result.refusal = message.str();
        return result;
    }

    // Walk each boundary edge once into a directed loop using the pairing.
    std::vector<bool> used(boundaryEdges.size(), false);
    std::vector<std::vector<std::uint32_t>> loops;
    for (std::uint32_t start = 0; start < boundaryEdges.size(); ++start) {
        if (used[start]) {
            continue;
        }
        std::vector<std::uint32_t> loop;
        std::uint32_t edge = start;
        std::uint32_t vertex = boundaryEdges[edge].from;
        const std::uint32_t origin = vertex;
        bool closed = false;
        bool repeated = false;
        std::unordered_map<std::uint32_t, bool> seenVertex;
        while (true) {
            if (used[edge]) {
                break;
            }
            used[edge] = true;
            loop.push_back(vertex);
            if (seenVertex[vertex]) {
                repeated = true;
            }
            seenVertex[vertex] = true;
            vertex = boundaryEdges[edge].to;
            if (vertex == origin) {
                closed = true;
                break;
            }
            const auto next = nextEdge.find(edge);
            if (next == nextEdge.end()) {
                break;
            }
            edge = next->second;
        }
        ++result.boundaryLoops;
        if (!closed || repeated || loop.size() < 3) {
            problems.push_back("a boundary walk is not a simple closed loop (" +
                               std::to_string(loop.size()) + " vertices, closed=" +
                               (closed ? "yes" : "no") + ")");
            continue;
        }
        if (loop.size() > options.maxLoopEdges) {
            problems.push_back("boundary loop of " + std::to_string(loop.size()) +
                               " edges exceeds the fill bound of " +
                               std::to_string(options.maxLoopEdges));
            continue;
        }
        loops.push_back(std::move(loop));
    }
    if (!problems.empty()) {
        result.ok = false;
        result.refusal = problems.front() + "; export with --export-policy preserve";
        return result;
    }

    // --- Loop geometry: simple projection, ear clipping, optional tent -----------------
    const double tolerance =
        options.geometricTolerance > 0.0 ? options.geometricTolerance : observedAudit.tolerance;
    const double areaTolerance = tolerance * tolerance;
    auto orient2D = [](double ax, double ay, double bx, double by, double cx, double cy) {
        return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
    };

    struct LoopPlan {
        std::vector<std::uint32_t> vertices;
        std::vector<std::array<std::uint32_t, 3>> flatTriangles; // loop-index triples
        bool flatValid = false;
        bool tentValid = false;
        bool tent = false;
        Vec3 apex{};
        double diameter = 0.0;
        std::unordered_map<std::uint64_t, bool> loopEdgeKeys;
    };

    std::vector<LoopPlan> plans;
    plans.reserve(loops.size());
    for (const auto& loop : loops) {
        LoopPlan plan;
        plan.vertices = loop;
        for (std::size_t i = 0; i < loop.size(); ++i) {
            const std::uint32_t a = loop[i];
            const std::uint32_t b = loop[(i + 1) % loop.size()];
            plan.loopEdgeKeys[(static_cast<std::uint64_t>(std::min(a, b)) << 32) |
                              std::max(a, b)] = true;
        }
        Vec3 newell{0.0, 0.0, 0.0};
        Vec3 centroid{0.0, 0.0, 0.0};
        for (std::size_t i = 0; i < loop.size(); ++i) {
            const Vec3& a = observed.vertices[loop[i]].position;
            const Vec3& b = observed.vertices[loop[(i + 1) % loop.size()]].position;
            newell = newell + cross(a, b);
            centroid = centroid + a;
        }
        centroid = centroid / static_cast<double>(loop.size());
        const double newellLen = norm(newell);
        if (!(newellLen > 0.0)) {
            problems.push_back("a boundary loop has zero area (degenerate loop normal)");
            continue;
        }
        const Vec3 loopNormal = newell / newellLen;
        Vec3 ref = std::fabs(loopNormal.z) < 0.9 ? Vec3{0.0, 0.0, 1.0} : Vec3{1.0, 0.0, 0.0};
        const Vec3 u = normalized(cross(ref, loopNormal));
        const Vec3 v = cross(loopNormal, u);
        std::vector<double> px(loop.size()), py(loop.size());
        for (std::size_t i = 0; i < loop.size(); ++i) {
            const Vec3 p = observed.vertices[loop[i]].position - centroid;
            px[i] = dot(p, u);
            py[i] = dot(p, v);
        }
        for (std::size_t i = 0; i < loop.size(); ++i) {
            for (std::size_t j = i + 1; j < loop.size(); ++j) {
                plan.diameter = std::max(
                    plan.diameter, norm(observed.vertices[loop[i]].position -
                                        observed.vertices[loop[j]].position));
            }
        }
        if (!(plan.diameter > tolerance)) {
            problems.push_back("a boundary loop is smaller than the geometric tolerance");
            continue;
        }
        auto segmentsCross = [&](std::size_t i, std::size_t j) {
            const std::size_t i2 = (i + 1) % loop.size();
            const std::size_t j2 = (j + 1) % loop.size();
            const double d1 = orient2D(px[i], py[i], px[i2], py[i2], px[j], py[j]);
            const double d2 = orient2D(px[i], py[i], px[i2], py[i2], px[j2], py[j2]);
            const double d3 = orient2D(px[j], py[j], px[j2], py[j2], px[i], py[i]);
            const double d4 = orient2D(px[j], py[j], px[j2], py[j2], px[i2], py[i2]);
            return ((d1 > areaTolerance && d2 < -areaTolerance) ||
                    (d1 < -areaTolerance && d2 > areaTolerance)) &&
                   ((d3 > areaTolerance && d4 < -areaTolerance) ||
                    (d3 < -areaTolerance && d4 > areaTolerance));
        };
        bool simple = true;
        for (std::size_t i = 0; i < loop.size() && simple; ++i) {
            for (std::size_t j = i + 1; j < loop.size(); ++j) {
                if ((j + 1) % loop.size() == i || (i + 1) % loop.size() == j) {
                    continue;
                }
                if (segmentsCross(i, j)) {
                    simple = false;
                    break;
                }
            }
        }
        if (!simple) {
            problems.push_back("a boundary loop projects to a self-intersecting polygon");
            continue;
        }
        const auto isObservedEdge = [&](std::uint32_t a, std::uint32_t b) {
            const std::uint64_t key =
                (static_cast<std::uint64_t>(std::min(a, b)) << 32) | std::max(a, b);
            return edges.find(key) != edges.end();
        };
        const auto legalDiagonal = [&](std::uint32_t a, std::uint32_t b) {
            const std::uint64_t key =
                (static_cast<std::uint64_t>(std::min(a, b)) << 32) | std::max(a, b);
            if (plan.loopEdgeKeys.find(key) != plan.loopEdgeKeys.end()) {
                return true;
            }
            return !isObservedEdge(a, b);
        };
        const std::size_t count = loop.size();
        std::vector<std::uint32_t> polygon(count);
        for (std::size_t i = 0; i < count; ++i) {
            polygon[i] = static_cast<std::uint32_t>(i);
        }
        double signedArea = 0.0;
        for (std::size_t i = 0; i < count; ++i) {
            const std::size_t j = (i + 1) % count;
            signedArea += px[i] * py[j] - px[j] * py[i];
        }
        if (std::fabs(signedArea) <= areaTolerance) {
            problems.push_back("a boundary loop projects to a zero-area polygon");
            continue;
        }
        const double winding = signedArea >= 0.0 ? 1.0 : -1.0;
        auto pointStrictlyInside = [&](std::uint32_t a, std::uint32_t b, std::uint32_t c,
                                       std::uint32_t m) {
            const double d0 = orient2D(px[a], py[a], px[b], py[b], px[m], py[m]);
            const double d1 = orient2D(px[b], py[b], px[c], py[c], px[m], py[m]);
            const double d2 = orient2D(px[c], py[c], px[a], py[a], px[m], py[m]);
            return d0 * winding > areaTolerance && d1 * winding > areaTolerance &&
                   d2 * winding > areaTolerance;
        };
        std::vector<std::array<std::uint32_t, 3>> flat;
        bool clippedAll = true;
        std::size_t guard = 0;
        while (polygon.size() > 3) {
            if (++guard > count * count) {
                clippedAll = false;
                break;
            }
            bool clipped = false;
            for (std::size_t index = 0; index < polygon.size(); ++index) {
                const std::uint32_t previous =
                    polygon[(index + polygon.size() - 1) % polygon.size()];
                const std::uint32_t current = polygon[index];
                const std::uint32_t next = polygon[(index + 1) % polygon.size()];
                const double corner = orient2D(px[previous], py[previous], px[current],
                                               py[current], px[next], py[next]);
                if (corner * winding <= areaTolerance) {
                    continue;
                }
                const std::uint32_t a = loop[previous];
                const std::uint32_t b = loop[current];
                const std::uint32_t c = loop[next];
                if (!legalDiagonal(a, b) || !legalDiagonal(b, c) || !legalDiagonal(c, a)) {
                    continue;
                }
                bool contains = false;
                for (const std::uint32_t other : polygon) {
                    if (other == previous || other == current || other == next) {
                        continue;
                    }
                    if (pointStrictlyInside(previous, current, next, other)) {
                        contains = true;
                        break;
                    }
                }
                if (contains) {
                    continue;
                }
                flat.push_back({a, c, b});
                polygon.erase(polygon.begin() + static_cast<std::ptrdiff_t>(index));
                clipped = true;
                break;
            }
            if (!clipped) {
                clippedAll = false;
                break;
            }
        }
        if (clippedAll && polygon.size() == 3) {
            flat.push_back({loop[polygon[0]], loop[polygon[2]], loop[polygon[1]]});
        } else {
            clippedAll = false;
        }
        if (clippedAll) {
            bool degenerate = false;
            for (const auto& tri : flat) {
                const Vec3& a = observed.vertices[tri[0]].position;
                const Vec3& b = observed.vertices[tri[1]].position;
                const Vec3& c = observed.vertices[tri[2]].position;
                if (!(norm(cross(b - a, c - a)) > 0.0)) {
                    degenerate = true;
                    break;
                }
            }
            if (!degenerate) {
                plan.flatTriangles = std::move(flat);
                plan.flatValid = true;
            }
        }
        // Tent plan: an apex lifted outward from the loop centroid. Used when a flat cap
        // would coincide with observed geometry (a zero-volume pouch) or fails
        // certification. A fan is valid only if the projected centroid sees every edge.
        bool starShaped = true;
        double cx = 0.0;
        double cy = 0.0;
        for (std::size_t i = 0; i < count; ++i) {
            cx += px[i];
            cy += py[i];
        }
        cx /= static_cast<double>(count);
        cy /= static_cast<double>(count);
        for (std::size_t i = 0; i < count; ++i) {
            const std::size_t j = (i + 1) % count;
            const double side = orient2D(cx, cy, px[i], py[i], px[j], py[j]);
            if (side * winding <= areaTolerance) {
                starShaped = false;
                break;
            }
        }
        if (starShaped) {
            double lift = options.flatCapLiftFraction * plan.diameter;
            lift = std::max(lift, 10.0 * tolerance);
            lift = std::min(lift, 0.25 * plan.diameter);
            plan.apex = centroid - loopNormal * lift;
            plan.tentValid = true;
        }
        plans.push_back(std::move(plan));
    }
    if (!problems.empty()) {
        result.ok = false;
        result.refusal = problems.front() + "; export with --export-policy preserve";
        return result;
    }
    result.filledLoops = plans.size();

    // --- Build caps and certify -------------------------------------------------------
    const std::size_t observedCount = observedFaces.size();
    const std::size_t observedVertexCount = observed.vertices.size();
    std::vector<std::array<std::uint32_t, 3>> capTriangles;
    std::vector<std::uint32_t> capLoop;

    auto buildCaps = [&]() {
        result.mesh.vertices.resize(observedVertexCount);
        result.mesh.triangles.resize(observedCount);
        result.inferred.resize(observedCount);
        capTriangles.clear();
        capLoop.clear();
        for (std::uint32_t loopIndex = 0; loopIndex < plans.size(); ++loopIndex) {
            const LoopPlan& plan = plans[loopIndex];
            if (plan.tent) {
                MeshVertex apex;
                apex.position = plan.apex;
                apex.normal = Vec3{0.0, 0.0, 0.0};
                apex.confidence = 0.0f;
                const std::uint32_t apexIndex =
                    static_cast<std::uint32_t>(result.mesh.vertices.size());
                result.mesh.vertices.push_back(apex);
                for (std::size_t i = 0; i < plan.vertices.size(); ++i) {
                    const std::uint32_t a = plan.vertices[i];
                    const std::uint32_t b = plan.vertices[(i + 1) % plan.vertices.size()];
                    result.mesh.triangles.push_back({apexIndex, b, a});
                    result.inferred.push_back(1);
                    capTriangles.push_back({apexIndex, b, a});
                    capLoop.push_back(loopIndex);
                }
                for (const auto& tri : capTriangles) {
                    if (tri[0] != apexIndex) {
                        continue;
                    }
                    const Vec3& a = result.mesh.vertices[tri[0]].position;
                    const Vec3& b = result.mesh.vertices[tri[1]].position;
                    const Vec3& c = result.mesh.vertices[tri[2]].position;
                    Vec3& normal = result.mesh.vertices[tri[0]].normal;
                    normal = normal + cross(b - a, c - a);
                }
                const double length = norm(result.mesh.vertices[apexIndex].normal);
                if (length > 0.0) {
                    result.mesh.vertices[apexIndex].normal =
                        result.mesh.vertices[apexIndex].normal / length;
                }
            } else {
                for (const auto& tri : plan.flatTriangles) {
                    result.mesh.triangles.push_back(tri);
                    result.inferred.push_back(1);
                    capTriangles.push_back(tri);
                    capLoop.push_back(loopIndex);
                }
            }
        }
    };

    std::size_t capObservedViolations = 0;
    std::size_t capCapViolations = 0;
    auto certify = [&](std::size_t* violations, std::vector<std::uint32_t>* offendingLoops) {
        *violations = 0;
        capObservedViolations = 0;
        capCapViolations = 0;
        offendingLoops->clear();
        std::vector<Vec3> positions;
        positions.reserve(result.mesh.vertices.size());
        for (const auto& vertex : result.mesh.vertices) {
            positions.push_back(vertex.position);
        }
        BoxTree observedTree;
        observedTree.build(positions, observedFaces);
        auto sharedCount = [](const std::array<std::uint32_t, 3>& a,
                              const std::array<std::uint32_t, 3>& b) {
            int shared = 0;
            for (int x = 0; x < 3; ++x) {
                for (int y = 0; y < 3; ++y) {
                    if (a[x] == b[y]) {
                        ++shared;
                    }
                }
            }
            return shared;
        };
        auto trianglePositions = [&](const std::array<std::uint32_t, 3>& tri, Vec3 p[3]) {
            for (int k = 0; k < 3; ++k) {
                p[k] = positions[tri[k]];
            }
        };
        for (std::uint32_t cap = 0; cap < capTriangles.size(); ++cap) {
            const auto& tri = capTriangles[cap];
            const LoopPlan& plan = plans[capLoop[cap]];
            Vec3 p[3];
            trianglePositions(tri, p);
            Vec3 lo = p[0];
            Vec3 hi = p[0];
            for (int k = 1; k < 3; ++k) {
                lo = Vec3{std::min(lo.x, p[k].x), std::min(lo.y, p[k].y),
                          std::min(lo.z, p[k].z)};
                hi = Vec3{std::max(hi.x, p[k].x), std::max(hi.y, p[k].y),
                          std::max(hi.z, p[k].z)};
            }
            observedTree.query(lo, hi, [&](std::uint32_t observedFace) {
                const auto& other = observedFaces[observedFace];
                const int shared = sharedCount(tri, other);
                bool allowedEdge = false;
                if (shared >= 2) {
                    for (int x = 0; x < 3; ++x) {
                        for (int y = x + 1; y < 3; ++y) {
                            const std::uint64_t key =
                                (static_cast<std::uint64_t>(std::min(tri[x], tri[y])) << 32) |
                                std::max(tri[x], tri[y]);
                            if (tri[x] == tri[y]) {
                                continue;
                            }
                            const bool bothShared =
                                (other[0] == tri[x] || other[1] == tri[x] || other[2] == tri[x]) &&
                                (other[0] == tri[y] || other[1] == tri[y] || other[2] == tri[y]);
                            if (bothShared &&
                                plan.loopEdgeKeys.find(key) != plan.loopEdgeKeys.end()) {
                                allowedEdge = true;
                            }
                        }
                    }
                }
                Vec3 q[3];
                for (int k = 0; k < 3; ++k) {
                    q[k] = observed.vertices[other[k]].position;
                }
                if (shared >= 2 && !allowedEdge) {
                    // An edge that is not a loop boundary edge would acquire a third
                    // incident face: not a manifold closure.
                    ++*violations;
                    ++capObservedViolations;
                    offendingLoops->push_back(capLoop[cap]);
                    return;
                }
                const TriRelation relation = triTriRelation(p, q, shared, tolerance);
                const bool touches =
                    relation == TriRelation::cross ||
                    (relation == TriRelation::touch && shared == 0) ||
                    (relation == TriRelation::none && shared == 0 &&
                     triTriContactDistance(p, q) <= tolerance);
                if (touches) {
                    ++*violations;
                    ++capObservedViolations;
                    if (relation != TriRelation::cross) {
                        ++result.capContacts;
                    }
                    offendingLoops->push_back(capLoop[cap]);
                }
            });
        }
        BoxTree capTree;
        capTree.build(positions, capTriangles);
        for (std::uint32_t i = 0; i < capTriangles.size(); ++i) {
            const auto& tri = capTriangles[i];
            Vec3 p[3];
            trianglePositions(tri, p);
            Vec3 lo = p[0];
            Vec3 hi = p[0];
            for (int k = 1; k < 3; ++k) {
                lo = Vec3{std::min(lo.x, p[k].x), std::min(lo.y, p[k].y),
                          std::min(lo.z, p[k].z)};
                hi = Vec3{std::max(hi.x, p[k].x), std::max(hi.y, p[k].y),
                          std::max(hi.z, p[k].z)};
            }
            capTree.query(lo, hi, [&](std::uint32_t j) {
                if (j <= i) {
                    return;
                }
                const auto& other = capTriangles[j];
                const int shared = sharedCount(tri, other);
                Vec3 q[3];
                trianglePositions(other, q);
                if (capLoop[i] != capLoop[j] && shared >= 2) {
                    ++*violations;
                    ++capCapViolations;
                    offendingLoops->push_back(capLoop[i]);
                    offendingLoops->push_back(capLoop[j]);
                    return;
                }
                const TriRelation relation = triTriRelation(p, q, shared, tolerance);
                const bool touches =
                    relation == TriRelation::cross ||
                    (relation == TriRelation::touch && shared == 0) ||
                    (relation == TriRelation::none && shared == 0 &&
                     triTriContactDistance(p, q) <= tolerance);
                if (touches) {
                    ++*violations;
                    ++capCapViolations;
                    if (relation != TriRelation::cross) {
                        ++result.capContacts;
                    }
                    offendingLoops->push_back(capLoop[i]);
                    offendingLoops->push_back(capLoop[j]);
                }
            });
        }
    };

    // Round 1: flat caps where available, tents for loops whose flat triangulation failed.
    for (auto& plan : plans) {
        plan.tent = !plan.flatValid;
        if (plan.tent && (!options.allowLiftedCaps || !plan.tentValid)) {
            result.ok = false;
            result.refusal = "a boundary loop cannot be triangulated into a flat cap and is not "
                             "eligible for a lifted cap; export with --export-policy preserve";
            return result;
        }
    }
    buildCaps();
    std::size_t capViolations = 0;
    std::vector<std::uint32_t> offending;
    certify(&capViolations, &offending);
    if (capViolations > 0) {
        // A flat cap that coincides with observed geometry (a single-triangle shard or a
        // flat pouch) is not a valid closure; lift those loops into a shallow outward tent
        // and re-certify. Bounded: one retry, never an iterative search.
        bool liftedAny = false;
        for (const std::uint32_t loopIndex : offending) {
            LoopPlan& plan = plans[loopIndex];
            if (plan.tent) {
                continue;
            }
            if (!options.allowLiftedCaps || !plan.tentValid) {
                result.capIntersections = capViolations;
                result.ok = false;
                result.refusal = "a flat cap intersects observed geometry and the loop is not "
                                 "eligible for a lifted cap; export with --export-policy "
                                 "preserve";
                return result;
            }
            plan.tent = true;
            liftedAny = true;
        }
        if (liftedAny) {
            buildCaps();
            certify(&capViolations, &offending);
        }
        result.capIntersections = capViolations;
        if (capViolations > 0) {
            result.ok = false;
            result.refusal = std::to_string(capViolations) +
                             " cap intersections (" + std::to_string(capObservedViolations) +
                             " vs observed, " + std::to_string(capCapViolations) +
                             " vs other caps; positive-area coplanar overlaps or crossings); "
                             "the closed surface would not be embedded, so no fill is "
                             "published; export with --export-policy preserve";
            return result;
        }
    }
    result.inferredFaces = capTriangles.size();
    for (std::size_t face = observedCount; face < result.mesh.triangles.size(); ++face) {
        result.inferred[face] = 1;
    }
    for (const auto& tri : capTriangles) {
        const Vec3& a = result.mesh.vertices[tri[0]].position;
        const Vec3& b = result.mesh.vertices[tri[1]].position;
        const Vec3& c = result.mesh.vertices[tri[2]].position;
        result.inferredArea += 0.5 * norm(cross(b - a, c - a));
    }
    for (std::size_t face = 0; face < observedCount; ++face) {
        result.observedArea += 0.5 * norm(faceNormal(observed, observedFaces[face]));
    }
    result.liftedLoops = static_cast<std::size_t>(
        std::count_if(plans.begin(), plans.end(), [](const LoopPlan& plan) { return plan.tent; }));
    result.boundaryLoops = loops.size();
    result.filledLoops = plans.size();

    // --- Final validation: a closed, manifold, oriented embedded surface ---------------
    {
        const auto after = edgeMapOf(result.mesh);
        result.boundaryEdgesAfter = 0;
        result.nonManifoldEdges = 0;
        for (const auto& [key, incident] : after) {
            (void)key;
            if (incident.size() == 1) {
                ++result.boundaryEdgesAfter;
            } else if (incident.size() > 2) {
                ++result.nonManifoldEdges;
            }
        }
        if (result.boundaryEdgesAfter > 0) {
            result.ok = false;
            result.refusal = std::to_string(result.boundaryEdgesAfter) +
                             " boundary edges remain after filling; export with "
                             "--export-policy preserve";
            return result;
        }
        if (result.observedArea > 0.0 &&
            result.inferredArea > options.maxInferredAreaFraction * result.observedArea) {
            result.ok = false;
            result.refusal = "inferred fill area " + std::to_string(result.inferredArea) +
                             " exceeds " + std::to_string(options.maxInferredAreaFraction) +
                             " of the observed area " + std::to_string(result.observedArea) +
                             "; export with --export-policy preserve";
            return result;
        }
        if (result.inferredFaces > options.maxInferredFaces) {
            result.ok = false;
            result.refusal = "fill would add " + std::to_string(result.inferredFaces) +
                             " triangles, above the cap of " +
                             std::to_string(options.maxInferredFaces) +
                             "; export with --export-policy preserve";
            return result;
        }

        // Per-component signed volume over face-adjacency components. Every closed
        // component must be wound outward; multiple shells are allowed when they do not
        // intersect (the observed and cap certificates above cover all faces globally).
        std::unordered_map<std::uint64_t, std::vector<std::uint32_t>> adj;
        for (std::uint32_t f = 0; f < result.mesh.triangles.size(); ++f) {
            const auto& t = result.mesh.triangles[f];
            for (int e = 0; e < 3; ++e) {
                const std::uint32_t a = t[e];
                const std::uint32_t b = t[(e + 1) % 3];
                adj[(static_cast<std::uint64_t>(std::min(a, b)) << 32) | std::max(a, b)]
                    .push_back(f);
            }
        }
        std::vector<std::int32_t> comp(result.mesh.triangles.size(), -1);
        std::vector<double> compVolume;
        for (std::uint32_t seed = 0; seed < result.mesh.triangles.size(); ++seed) {
            if (comp[seed] != -1) {
                continue;
            }
            const std::int32_t id = static_cast<std::int32_t>(compVolume.size());
            compVolume.push_back(0.0);
            std::vector<std::uint32_t> stack{seed};
            comp[seed] = id;
            while (!stack.empty()) {
                const std::uint32_t f = stack.back();
                stack.pop_back();
                const auto& t = result.mesh.triangles[f];
                const Vec3& a = result.mesh.vertices[t[0]].position;
                const Vec3& b = result.mesh.vertices[t[1]].position;
                const Vec3& c = result.mesh.vertices[t[2]].position;
                compVolume[id] += dot(a, cross(b, c)) / 6.0;
                for (int e = 0; e < 3; ++e) {
                    const std::uint32_t x = t[e];
                    const std::uint32_t y = t[(e + 1) % 3];
                    const auto key =
                        (static_cast<std::uint64_t>(std::min(x, y)) << 32) | std::max(x, y);
                    for (const std::uint32_t g : adj[key]) {
                        if (g != f && comp[g] == -1) {
                            comp[g] = id;
                            stack.push_back(g);
                        }
                    }
                }
            }
        }
        for (std::size_t id = 0; id < compVolume.size(); ++id) {
            if (!(compVolume[id] > 0.0)) {
                result.ok = false;
                result.refusal = "closed component " + std::to_string(id) +
                                 " is not wound outward (signed volume " +
                                 std::to_string(compVolume[id]) +
                                 "); export with --export-policy preserve";
                return result;
            }
        }
        result.closedComponents = compVolume.size();
        // Vertex-link manifoldness: every vertex's incident faces must form one cycle.
        std::unordered_map<std::uint32_t,
                           std::vector<std::pair<std::uint32_t, std::uint32_t>>>
            links;
        for (const auto& t : result.mesh.triangles) {
            for (int k = 0; k < 3; ++k) {
                const std::uint32_t v = t[k];
                links[v].push_back({t[(k + 2) % 3], t[(k + 1) % 3]});
            }
        }
        for (const auto& [v, linkEdges] : links) {
            std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> linkAdj;
            for (const auto& edge : linkEdges) {
                linkAdj[edge.first].push_back(edge.second);
                linkAdj[edge.second].push_back(edge.first);
            }
            bool bad = false;
            for (const auto& [node, neighbours] : linkAdj) {
                (void)node;
                if (neighbours.size() != 2) {
                    bad = true;
                    break;
                }
            }
            if (!bad && !linkAdj.empty()) {
                const std::uint32_t start = linkAdj.begin()->first;
                std::uint32_t prev = start;
                std::uint32_t cur = linkAdj[start][0];
                std::size_t visited = 1;
                while (cur != start && visited <= linkAdj.size()) {
                    ++visited;
                    const std::uint32_t following =
                        linkAdj[cur][0] == prev ? linkAdj[cur][1] : linkAdj[cur][0];
                    prev = cur;
                    cur = following;
                }
                if (cur != start || visited != linkAdj.size()) {
                    bad = true;
                }
            }
            if (bad) {
                result.ok = false;
                result.refusal = "vertex " + std::to_string(v) +
                                 " has a pinched or non-manifold link (incident faces do not "
                                 "form a single cycle); export with --export-policy preserve";
                return result;
            }
        }
        const MeshAudit audit = auditMesh(result.mesh);
        result.boundaryEdgesAfter = audit.boundaryEdges;
        result.nonManifoldEdges = audit.nonManifoldEdges;
        result.misorientedEdgesAfter = audit.misorientedEdges;
        if (audit.boundaryEdges != 0 || audit.nonManifoldEdges != 0 ||
            audit.misorientedEdges != 0 || audit.repeatedIndexTriangles != 0) {
            result.ok = false;
            result.refusal = "the filled mesh is not a valid closed oriented surface (boundary " +
                             std::to_string(audit.boundaryEdges) + ", non-manifold " +
                             std::to_string(audit.nonManifoldEdges) + ", misoriented " +
                             std::to_string(audit.misorientedEdges) + ", repeated-index " +
                             std::to_string(audit.repeatedIndexTriangles) +
                             "); export with --export-policy preserve";
            return result;
        }
        // A cap that coincides with an observed face (same three vertices) would be a
        // double-sided sheet, not an embedded solid: refuse it. Tents cannot coincide;
        // this is a final guard for flat caps. The observed triples are hashed so the
        // guard stays O(faces) on a real mesh instead of O(caps * observed).
        std::set<std::array<std::uint32_t, 3>> observedTriples;
        auto sortedTriple = [](std::uint32_t a, std::uint32_t b, std::uint32_t c) {
            std::array<std::uint32_t, 3> sorted{a, b, c};
            std::sort(sorted.begin(), sorted.end());
            return sorted;
        };
        for (const auto& other : observedFaces) {
            observedTriples.insert(sortedTriple(other[0], other[1], other[2]));
        }
        for (const auto& cap : capTriangles) {
            if (observedTriples.find(sortedTriple(cap[0], cap[1], cap[2])) !=
                observedTriples.end()) {
                result.ok = false;
                result.refusal = "a fill cap coincides with an observed face; the result "
                                 "would be a double-sided sheet, not an embedded surface; "
                                 "export with --export-policy preserve";
                return result;
            }
        }
    }

    result.ok = true;
    return result;
}

} // namespace arcmesh
