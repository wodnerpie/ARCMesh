#include "geometry/bvh.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace arcmesh {
namespace {

// Centroid bins per split axis. Sixteen keeps the binned median close to the
// true median on real meshes while staying branch-light.
constexpr std::uint32_t kBins = 16;

// A leaf holds at most this many triangles. Halving counts above it makes every
// leaf hold 4 to 8 triangles, which is the usual cost/flatness trade: fewer,
// larger leaves test more triangles per traversal step, more, smaller leaves
// spend more time on boxes.
constexpr std::uint32_t kLeafSize = 8;

// Boxes are grown by this relative amount before being stored. The slab test and
// the triangle test round independently, so a box that exactly touches a ray can
// otherwise be culled while the triangle inside it is a true hit; the padding
// costs one addition per axis and cannot lose a hit.
constexpr double kBoundsPadding = 1e-9;

// Deepest tree the build may produce; the traversal stack is sized from it.
constexpr std::uint32_t kMaxDepth = 60;

constexpr std::uint32_t kNoTriangle = std::numeric_limits<std::uint32_t>::max();

struct TriangleInfo {
    double lower[3]{};
    double upper[3]{};
    double centroid[3]{};
};

[[nodiscard]] double component(const Vec3& value, std::size_t axis)
{
    return axis == 0 ? value.x : (axis == 1 ? value.y : value.z);
}

// Closed slab test: the entry and exit parameters of the box, unclamped by the
// caller's interval. Callers apply their own open interval, so a triangle at
// exactly tMin or tMax is filtered by the triangle test alone and not by a
// rounding-dependent box comparison.
[[nodiscard]] bool slabInterval(const double lower[3], const double upper[3], const Vec3& origin,
                                const Vec3& direction, double& tNear, double& tFar)
{
    constexpr double infinity = std::numeric_limits<double>::infinity();
    tNear = -infinity;
    tFar = infinity;
    for (std::size_t axis = 0; axis < 3; ++axis) {
        const double dir = component(direction, axis);
        const double org = component(origin, axis);
        if (dir == 0.0) {
            // Parallel to this slab: the origin is either inside it or the ray
            // can never enter. Handled explicitly because 0 * infinity is NaN
            // and every NaN comparison below would be a silent miss.
            if (org < lower[axis] || org > upper[axis]) {
                return false;
            }
            continue;
        }
        const double inverse = 1.0 / dir;
        double t0 = (lower[axis] - org) * inverse;
        double t1 = (upper[axis] - org) * inverse;
        if (t0 > t1) {
            std::swap(t0, t1);
        }
        if (t0 > tNear) {
            tNear = t0;
        }
        if (t1 < tFar) {
            tFar = t1;
        }
        if (tNear > tFar) {
            return false;
        }
    }
    return true;
}

// Möller-Trumbore, two sided. A triangle blocks a ray whichever face it turns
// towards the camera, because the question the bake asks is "is anything in the
// way", not "does the surface face me".
[[nodiscard]] bool intersectTriangle(const Vec3& origin, const Vec3& direction, const Vec3& a,
                                     const Vec3& b, const Vec3& c, double tMin, double tMax,
                                     double& t, double& u, double& v)
{
    const Vec3 edge1 = b - a;
    const Vec3 edge2 = c - a;
    const Vec3 pvec = cross(direction, edge2);
    const double determinant = dot(edge1, pvec);
    if (determinant == 0.0) {
        return false;
    }
    const double inverse = 1.0 / determinant;
    const Vec3 tvec = origin - a;
    const double baryU = dot(tvec, pvec) * inverse;
    if (!(baryU >= 0.0 && baryU <= 1.0)) {
        return false;
    }
    const Vec3 qvec = cross(tvec, edge1);
    const double baryV = dot(direction, qvec) * inverse;
    if (!(baryV >= 0.0) || !(baryU + baryV <= 1.0)) {
        return false;
    }
    const double hitT = dot(edge2, qvec) * inverse;
    if (!(hitT > tMin && hitT < tMax)) {
        return false;
    }
    t = hitT;
    u = baryU;
    v = baryV;
    return true;
}

void requireTriangleIndicesInRange(const std::vector<Vec3>& positions,
                                   const std::vector<std::array<std::uint32_t, 3>>& triangles)
{
    for (const auto& triangle : triangles) {
        for (const std::uint32_t index : triangle) {
            if (index >= positions.size()) {
                throw std::invalid_argument("BVH triangle index " + std::to_string(index) +
                                            " is outside a position array of " +
                                            std::to_string(positions.size()) + " vertices.");
            }
        }
    }
}

} // namespace

void TriangleBvh::build(const Mesh& mesh)
{
    std::vector<Vec3> positions;
    positions.reserve(mesh.vertices.size());
    for (const auto& vertex : mesh.vertices) {
        positions.push_back(vertex.position);
    }
    build(positions, mesh.triangles);
}

void TriangleBvh::build(const std::vector<Vec3>& positions,
                        const std::vector<std::array<std::uint32_t, 3>>& triangles)
{
    requireTriangleIndicesInRange(positions, triangles);

    positions_ = positions;
    triangles_ = triangles;
    order_.resize(triangles_.size());
    for (std::size_t index = 0; index < order_.size(); ++index) {
        order_[index] = static_cast<std::uint32_t>(index);
    }
    nodes_.clear();

    std::vector<TriangleInfo> info(triangles_.size());
    for (std::size_t index = 0; index < triangles_.size(); ++index) {
        const auto& triangle = triangles_[index];
        for (std::size_t axis = 0; axis < 3; ++axis) {
            const double a = component(positions_[triangle[0]], axis);
            const double b = component(positions_[triangle[1]], axis);
            const double c = component(positions_[triangle[2]], axis);
            info[index].lower[axis] = std::min(a, std::min(b, c));
            info[index].upper[axis] = std::max(a, std::max(b, c));
            info[index].centroid[axis] = (a + b + c) / 3.0;
        }
    }

    // Reorders the slots [begin, end) by a binned median of the centroids on the
    // widest axis and returns the first slot of the right child. Keying each
    // slot by (bin, triangle index) makes the order total, so the partition
    // cannot depend on the input order of equal centroids.
    const auto partition = [&info, this](std::uint32_t begin, std::uint32_t end) {
        const std::uint32_t count = end - begin;
        double centroidLower[3] = {info[order_[begin]].centroid[0],
                                   info[order_[begin]].centroid[1],
                                   info[order_[begin]].centroid[2]};
        double centroidUpper[3] = {centroidLower[0], centroidLower[1], centroidLower[2]};
        for (std::uint32_t slot = begin + 1; slot < end; ++slot) {
            for (std::size_t axis = 0; axis < 3; ++axis) {
                const double value = info[order_[slot]].centroid[axis];
                centroidLower[axis] = std::min(centroidLower[axis], value);
                centroidUpper[axis] = std::max(centroidUpper[axis], value);
            }
        }
        std::size_t widest = 0;
        double widestExtent = centroidUpper[0] - centroidLower[0];
        for (std::size_t axis = 1; axis < 3; ++axis) {
            const double extent = centroidUpper[axis] - centroidLower[axis];
            if (extent > widestExtent) {
                widestExtent = extent;
                widest = axis;
            }
        }

        std::vector<std::pair<std::uint32_t, std::uint32_t>> keyed(count);
        if (!(widestExtent > 0.0)) {
            // Coincident centroids cannot be separated by a plane: fall back to
            // an equal-count split in triangle-index order.
            for (std::uint32_t index = 0; index < count; ++index) {
                const std::uint32_t source = order_[begin + index];
                keyed[index] = {source, source};
            }
            std::sort(keyed.begin(), keyed.end());
            for (std::uint32_t index = 0; index < count; ++index) {
                order_[begin + index] = keyed[index].second;
            }
            return begin + count / 2;
        }

        const double scale = static_cast<double>(kBins) / widestExtent;
        std::array<std::uint32_t, kBins> binCounts{};
        for (std::uint32_t index = 0; index < count; ++index) {
            const std::uint32_t source = order_[begin + index];
            const double offset = info[source].centroid[widest] - centroidLower[widest];
            auto bin = static_cast<std::uint32_t>(offset * scale);
            bin = std::min(bin, kBins - 1);
            binCounts[bin] += 1;
            keyed[index] = {bin, source};
        }

        // Median split: the bin boundary whose two sides differ least in count.
        const std::uint32_t kNoSplit = std::numeric_limits<std::uint32_t>::max();
        std::uint32_t bestDifference = kNoSplit;
        std::uint32_t bestLeft = 0;
        std::uint32_t leftCount = 0;
        for (std::uint32_t bin = 1; bin < kBins; ++bin) {
            leftCount += binCounts[bin - 1];
            const std::uint32_t rightCount = count - leftCount;
            if (leftCount == 0 || rightCount == 0) {
                continue;
            }
            const std::uint32_t difference =
                leftCount > rightCount ? leftCount - rightCount : rightCount - leftCount;
            if (difference < bestDifference) {
                bestDifference = difference;
                bestLeft = leftCount;
            }
        }

        std::sort(keyed.begin(), keyed.end());
        for (std::uint32_t index = 0; index < count; ++index) {
            order_[begin + index] = keyed[index].second;
        }
        if (bestDifference == kNoSplit) {
            // Every centroid landed in one bin: split on the median slot.
            return begin + count / 2;
        }
        return begin + bestLeft;
    };

    const auto fillNode = [&](auto&& self, std::uint32_t index, std::uint32_t begin,
                              std::uint32_t end, std::uint32_t depth) -> void {
        if (depth > kMaxDepth) {
            throw std::runtime_error("BVH build exceeded its depth limit.");
        }
        double lower[3] = {info[order_[begin]].lower[0], info[order_[begin]].lower[1],
                           info[order_[begin]].lower[2]};
        double upper[3] = {info[order_[begin]].upper[0], info[order_[begin]].upper[1],
                           info[order_[begin]].upper[2]};
        for (std::uint32_t slot = begin + 1; slot < end; ++slot) {
            const auto& triangleInfo = info[order_[slot]];
            for (std::size_t axis = 0; axis < 3; ++axis) {
                lower[axis] = std::min(lower[axis], triangleInfo.lower[axis]);
                upper[axis] = std::max(upper[axis], triangleInfo.upper[axis]);
            }
        }
        for (std::size_t axis = 0; axis < 3; ++axis) {
            const double padding = kBoundsPadding * (1.0 + std::fabs(upper[axis] - lower[axis]));
            nodes_[index].lower[axis] = lower[axis] - padding;
            nodes_[index].upper[axis] = upper[axis] + padding;
        }

        const std::uint32_t count = end - begin;
        if (count <= kLeafSize) {
            nodes_[index].firstChild = begin;
            nodes_[index].count = count;
            return;
        }
        const std::uint32_t middle = partition(begin, end);
        // The two children are reserved as a pair, so an interior node reaches
        // both with firstChild and firstChild + 1 and needs no subtree size.
        const std::uint32_t left = static_cast<std::uint32_t>(nodes_.size());
        nodes_.push_back(Node{});
        nodes_.push_back(Node{});
        self(self, left, begin, middle, depth + 1);
        self(self, left + 1, middle, end, depth + 1);
        nodes_[index].firstChild = left;
        nodes_[index].count = 0;
    };

    if (!triangles_.empty()) {
        nodes_.reserve(triangles_.size() * 2 + 1);
        nodes_.push_back(Node{});
        fillNode(fillNode, 0, 0, static_cast<std::uint32_t>(triangles_.size()), 0);
    }
}

bool TriangleBvh::anyHit(const Vec3& origin, const Vec3& direction, double tMin, double tMax) const
{
    return anyHitExcept(origin, direction, tMin, tMax, kNoTriangle);
}

bool TriangleBvh::anyHitExcept(const Vec3& origin, const Vec3& direction, double tMin, double tMax,
                               std::uint32_t skipTriangle) const
{
    if (nodes_.empty() || !(tMax > tMin)) {
        return false;
    }
    std::array<std::uint32_t, kMaxDepth + 2> stack{};
    std::size_t stackSize = 1;
    stack[0] = 0;
    while (stackSize > 0) {
        const Node& node = nodes_[stack[--stackSize]];
        double tNear = 0.0;
        double tFar = 0.0;
        if (!slabInterval(node.lower, node.upper, origin, direction, tNear, tFar)) {
            continue;
        }
        if (tNear > tMax || tFar < tMin) {
            continue;
        }
        if (node.count == 0) {
            stack[stackSize++] = node.firstChild;
            stack[stackSize++] = node.firstChild + 1;
            continue;
        }
        for (std::uint32_t slot = node.firstChild; slot < node.firstChild + node.count; ++slot) {
            const std::uint32_t source = order_[slot];
            if (source == skipTriangle) {
                continue;
            }
            const auto& triangle = triangles_[source];
            double t = 0.0;
            double u = 0.0;
            double v = 0.0;
            if (intersectTriangle(origin, direction, positions_[triangle[0]],
                                  positions_[triangle[1]], positions_[triangle[2]], tMin, tMax,
                                  t, u, v)) {
                return true;
            }
        }
    }
    return false;
}

RayHit TriangleBvh::firstHit(const Vec3& origin, const Vec3& direction, double tMin,
                             double tMax) const
{
    RayHit best;
    if (nodes_.empty() || !(tMax > tMin)) {
        return best;
    }
    double bestT = tMax;
    // A later triangle that ties the current best must still be considered, so
    // the interval is opened upwards by one ulp once a hit exists.
    const auto limit = [&best, &bestT, tMax]() {
        return best.hit ? std::nextafter(bestT, std::numeric_limits<double>::infinity()) : tMax;
    };
    std::array<std::uint32_t, kMaxDepth + 2> stack{};
    std::size_t stackSize = 1;
    stack[0] = 0;
    while (stackSize > 0) {
        const Node& node = nodes_[stack[--stackSize]];
        double tNear = 0.0;
        double tFar = 0.0;
        if (!slabInterval(node.lower, node.upper, origin, direction, tNear, tFar)) {
            continue;
        }
        if (tNear > bestT || tFar < tMin) {
            continue;
        }
        if (node.count == 0) {
            stack[stackSize++] = node.firstChild;
            stack[stackSize++] = node.firstChild + 1;
            continue;
        }
        for (std::uint32_t slot = node.firstChild; slot < node.firstChild + node.count; ++slot) {
            const std::uint32_t source = order_[slot];
            const auto& triangle = triangles_[source];
            double t = 0.0;
            double u = 0.0;
            double v = 0.0;
            if (!intersectTriangle(origin, direction, positions_[triangle[0]],
                                   positions_[triangle[1]], positions_[triangle[2]], tMin,
                                   limit(), t, u, v)) {
                continue;
            }
            // Equal hits resolve to the lower triangle index, so a ray that
            // grazes a shared edge reports the same triangle as a brute-force
            // scan in index order.
            if (!best.hit || t < best.t || (t == best.t && source < best.triangle)) {
                best.hit = true;
                best.t = t;
                best.u = u;
                best.v = v;
                best.triangle = source;
                bestT = t;
            }
        }
    }
    return best;
}

} // namespace arcmesh
