#include "geometry/atlas.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace arcmesh {
namespace {

constexpr double kPi = 3.14159265358979323846;

// A triangle whose area is this small against the largest triangle of its chart has
// no stable normal. It stays in the layout - dropping it would open a hole - but its
// orientation is neither preserved nor checked, because there is nothing to preserve.
// The builder and the validator share this rule, so a layout the builder produced
// always passes.
constexpr double kOrientationAreaRatio = 1e-8;

// A triangle whose area is this small against the largest triangle of its chart has no
// stable normal either, and its distortion would only measure the noise in that
// normal. Such triangles keep their place and their orientation; they are left out of
// the distortion statistic in the builder and in the validator alike.
constexpr double kDistortionAreaRatio = 1e-4;

// Emitted UVs are float32, so a UV triangle that spans less than this has no
// measurable orientation however it is placed. Below the floor the flip test is not
// applied, in the builder and in the validator alike.
constexpr double kUvResolution = 1e-6;

// Chart refinement: the growth cone is narrowed while charts still exceed the
// distortion limit, down to a floor that leaves room for a chart of a few triangles.
constexpr double kConeShrink = 0.75;
constexpr double kMinConeDegrees = 5.0;
constexpr int kConeAttempts = 12;

// Density search: the requested density is lowered until the rectangles fit. The
// atlas only grows when even 1x1 rectangles do not fit, because a lower density is
// the honest answer to "there is not enough room for this density".
constexpr double kDensityShrink = 0.7;
constexpr int kDensityShrinkLevels = 96;
constexpr int kAtlasGrowthSteps = 16;

// Share of the usable atlas area a packing is expected to fill when the density is
// derived from targetAtlasSize. The rest is rectangle and gutter waste; the packing
// loop verifies the guess and lowers the density when it is wrong.
constexpr double kPackingEfficiency = 0.5;

// The split test keeps a margin below maxDistortion so the float32 UVs that are
// emitted afterwards stay inside the limit too.
constexpr double kDistortionMargin = 0.9;

// Positions beyond this magnitude overflow the cross products that measure area.
constexpr double kMaxPosition = 1e100;

// An edge shared by more triangles than this is a non-manifold fan; it is linked as a
// chain instead of as a clique so its neighbour list cannot grow quadratically.
constexpr std::size_t kMaxEdgeFan = 8;

constexpr std::uint32_t kNone = std::numeric_limits<std::uint32_t>::max();

struct TriangleInfo {
    Vec3 normal{0.0, 0.0, 1.0};
    double area = 0.0;
    float area32 = 0.0f;
    bool degenerate = true;
};

struct TriangleMap {
    bool defined = false;
    bool inverted = false;
    double distortion = 0.0;
};

// A chart while it is being decided: the source triangles plus the axis of the
// normal cone it was grown in, which its split children inherit.
struct RawChart {
    std::vector<std::uint32_t> triangles;
    Vec3 seedNormal{0.0, 0.0, 1.0};
};

// The plane a chart is projected onto and everything derived from it that does not
// depend on the texel density.
struct ChartPlane {
    Vec3 origin{0.0, 0.0, 0.0}; // area-weighted centroid
    Vec3 axisU{1.0, 0.0, 0.0};
    Vec3 axisV{0.0, 1.0, 0.0};
    Vec3 normal{0.0, 0.0, 1.0}; // area-weighted normal
    double worldArea = 0.0;
    double projectedArea = 0.0;
    double minU = 0.0;
    double minV = 0.0;
    double extentU = 0.0;
    double extentV = 0.0;
    double distortion = 0.0; // worst |s1 / s2 - 1| over the measured triangles
    bool usable = false;     // every oriented triangle projects with positive area
};

struct PackSlot {
    std::uint32_t chart = 0;
    std::uint32_t x = 0;
    std::uint32_t y = 0;
    std::uint32_t width = 1;
    std::uint32_t height = 1;
    double scale = 0.0; // texels per unit of the projected plane
};

[[nodiscard]] double clampAngle(double degrees)
{
    return std::clamp(degrees, 0.0, 180.0);
}

// Cosine of the half angle of the normal cone, the acceptance test of the growth.
[[nodiscard]] double coneCosine(double degrees)
{
    return std::cos(clampAngle(degrees) * kPi / 180.0);
}

[[nodiscard]] std::uint32_t atlasSide(std::uint32_t requested, std::uint32_t gutter)
{
    // An atlas that cannot hold one texel with its gutter on both sides has no
    // packing at all, so the smallest side that can is the floor.
    const std::uint64_t needed = 2ull * gutter + 1ull;
    const std::uint64_t side = std::max<std::uint64_t>(requested, needed);
    return static_cast<std::uint32_t>(std::min<std::uint64_t>(side, 1ull << 30));
}

// Ceiling of a texel count, tolerant of the last bit of a value that is integral in
// theory: a chart that needs exactly 100 texels must not claim 101.
[[nodiscard]] std::uint32_t texelCount(double value)
{
    if (!(value > 0.0)) {
        return 1;
    }
    const double rounded = std::ceil(value - 1e-9);
    if (!(rounded < 4.0e9)) {
        return std::numeric_limits<std::uint32_t>::max();
    }
    return static_cast<std::uint32_t>(std::max(1.0, rounded));
}

// Orthonormal basis of the projection plane. The reference axis is the world axis
// least aligned with the normal, so the basis depends on the normal alone and never
// on a previous chart, a container order or an address.
[[nodiscard]] std::array<Vec3, 2> planeBasis(const Vec3& normal)
{
    Vec3 reference{1.0, 0.0, 0.0};
    double best = std::fabs(normal.x);
    const double alongY = std::fabs(normal.y);
    if (alongY < best) {
        best = alongY;
        reference = {0.0, 1.0, 0.0};
    }
    const double alongZ = std::fabs(normal.z);
    if (alongZ < best) {
        reference = {0.0, 0.0, 1.0};
    }
    const Vec3 axisU = normalized(cross(normal, reference));
    return {axisU, cross(normal, axisU)};
}

// Singular values of the local UV Jacobian, measured in the triangle's own frame: e1
// runs along its first edge and e2 completes a right-handed frame with the geometric
// normal, so the world 2D area is positive and the sign of the UV area is the sign of
// the Jacobian determinant. Distortion is |s1 / s2 - 1|: 0 for a conformal map, 1 for
// a map that squashes one direction away.
[[nodiscard]] TriangleMap measureTriangle(const Vec3& p0, const Vec3& p1, const Vec3& p2,
                                          const Vec2& t0, const Vec2& t1, const Vec2& t2)
{
    TriangleMap map;
    const Vec3 first = p1 - p0;
    const Vec3 second = p2 - p0;
    const Vec3 crossProduct = cross(first, second);
    const double doubleArea = norm(crossProduct);
    if (!(doubleArea > 0.0) || !std::isfinite(doubleArea)) {
        return map; // no plane, so no orientation to measure
    }
    const double firstLength = norm(first);
    if (!(firstLength > 0.0) || !std::isfinite(firstLength)) {
        return map;
    }
    const Vec3 axis = first / firstLength;
    const Vec3 normal = crossProduct / doubleArea;
    const Vec3 lateral = cross(normal, axis);
    // Local corners: the first on the axis by construction, so the world 2x2 system
    // is M = [[a1, 0], [a2, b2]] with a positive determinant a1 * b2 = doubleArea.
    const double a1 = firstLength;
    const double a2 = dot(second, axis);
    const double b2 = dot(second, lateral);
    const double det = a1 * b2;
    if (!(det > 0.0)) {
        return map;
    }
    const double du1 = t1.x - t0.x;
    const double dv1 = t1.y - t0.y;
    const double du2 = t2.x - t0.x;
    const double dv2 = t2.y - t0.y;
    // K = M^-1 * N carries the singular values of the UV map up to a transpose, and
    // det(K) = (UV area) / (world area), so its sign is the sign of the UV area.
    const double k00 = (b2 * du1) / det;
    const double k01 = (b2 * dv1) / det;
    const double k10 = (a1 * du2 - a2 * du1) / det;
    const double k11 = (a1 * dv2 - a2 * dv1) / det;
    const double detK = k00 * k11 - k01 * k10;
    if (!std::isfinite(detK)) {
        return map;
    }
    map.defined = true;
    if (!(detK > 0.0)) {
        map.inverted = true;
        return map;
    }
    const double sum = k00 * k00 + k01 * k01 + k10 * k10 + k11 * k11;
    const double square = detK * detK;
    const double spread = std::sqrt(std::max(sum * sum - 4.0 * square, 0.0));
    const double s1Squared = 0.5 * (sum + spread);
    const double s2Squared = 0.5 * (sum - spread);
    if (!(s2Squared > 0.0)) {
        // The smaller singular value is below resolution: the map is a collapse, which
        // no split can improve, so it is reported as an inversion.
        map.inverted = true;
        return map;
    }
    const double distortion = std::sqrt(s1Squared / s2Squared) - 1.0;
    map.distortion = std::isfinite(distortion) ? distortion
                                               : std::numeric_limits<double>::infinity();
    return map;
}

// Orientation rule shared by the builder and the validator: a UV triangle only has to
// keep an orientation when its world triangle has an area against its chart and the
// emitted float32 UVs can express one at all.
[[nodiscard]] bool carriesOrientation(double worldArea, double chartMaxArea, const Uv (&uvs)[3])
{
    if (!(worldArea > kOrientationAreaRatio * chartMaxArea)) {
        return false;
    }
    double minU = uvs[0].u;
    double maxU = uvs[0].u;
    double minV = uvs[0].v;
    double maxV = uvs[0].v;
    for (int corner = 1; corner < 3; ++corner) {
        minU = std::min(minU, static_cast<double>(uvs[corner].u));
        maxU = std::max(maxU, static_cast<double>(uvs[corner].u));
        minV = std::min(minV, static_cast<double>(uvs[corner].v));
        maxV = std::max(maxV, static_cast<double>(uvs[corner].v));
    }
    return std::max(maxU - minU, maxV - minV) > kUvResolution;
}

[[nodiscard]] double signedUvArea(const Uv (&uvs)[3], double width, double height)
{
    const double u0 = static_cast<double>(uvs[0].u) * width;
    const double v0 = static_cast<double>(uvs[0].v) * height;
    const double u1 = static_cast<double>(uvs[1].u) * width;
    const double v1 = static_cast<double>(uvs[1].v) * height;
    const double u2 = static_cast<double>(uvs[2].u) * width;
    const double v2 = static_cast<double>(uvs[2].v) * height;
    return 0.5 * ((u1 - u0) * (v2 - v0) - (v1 - v0) * (u2 - u0));
}

void checkMesh(const Mesh& mesh)
{
    for (const auto& vertex : mesh.vertices) {
        const Vec3& position = vertex.position;
        if (!isFinite(position) || std::fabs(position.x) > kMaxPosition ||
            std::fabs(position.y) > kMaxPosition || std::fabs(position.z) > kMaxPosition) {
            throw std::invalid_argument(
                "atlas: vertex positions must be finite and within 1e100.");
        }
    }
    for (const auto& triangle : mesh.triangles) {
        for (const auto index : triangle) {
            if (index >= mesh.vertices.size()) {
                throw std::invalid_argument("atlas: a triangle index is out of range.");
            }
        }
    }
}

[[nodiscard]] std::vector<TriangleInfo> triangleInfos(const Mesh& mesh)
{
    std::vector<TriangleInfo> infos(mesh.triangles.size());
    for (std::size_t index = 0; index < mesh.triangles.size(); ++index) {
        const auto& corners = mesh.triangles[index];
        const Vec3& a = mesh.vertices[corners[0]].position;
        const Vec3& b = mesh.vertices[corners[1]].position;
        const Vec3& c = mesh.vertices[corners[2]].position;
        const Vec3 crossProduct = cross(b - a, c - a);
        const double doubleArea = norm(crossProduct);
        infos[index].area = 0.5 * doubleArea;
        infos[index].area32 = static_cast<float>(infos[index].area);
        if (doubleArea > 0.0 && std::isfinite(doubleArea)) {
            infos[index].normal = crossProduct / doubleArea;
            infos[index].degenerate = false;
        }
    }
    return infos;
}

// Two triangles are neighbours when they share an edge, which is connectivity in the
// index graph and therefore independent of where the vertices sit in space.
[[nodiscard]] std::vector<std::vector<std::uint32_t>> triangleAdjacency(const Mesh& mesh)
{
    struct EdgeRecord {
        std::uint32_t lower = 0;
        std::uint32_t upper = 0;
        std::uint32_t triangle = 0;
    };
    std::vector<EdgeRecord> edges;
    edges.reserve(mesh.triangles.size() * 3);
    for (std::size_t index = 0; index < mesh.triangles.size(); ++index) {
        const auto& corners = mesh.triangles[index];
        for (int side = 0; side < 3; ++side) {
            const std::uint32_t first = corners[static_cast<std::size_t>(side)];
            const std::uint32_t second = corners[static_cast<std::size_t>((side + 1) % 3)];
            if (first == second) {
                continue; // a repeated index carries no edge
            }
            edges.push_back({std::min(first, second), std::max(first, second),
                             static_cast<std::uint32_t>(index)});
        }
    }
    std::sort(edges.begin(), edges.end(), [](const EdgeRecord& a, const EdgeRecord& b) {
        if (a.lower != b.lower) {
            return a.lower < b.lower;
        }
        if (a.upper != b.upper) {
            return a.upper < b.upper;
        }
        return a.triangle < b.triangle;
    });
    std::vector<std::vector<std::uint32_t>> adjacency(mesh.triangles.size());
    for (std::size_t start = 0; start < edges.size();) {
        std::size_t end = start + 1;
        while (end < edges.size() && edges[end].lower == edges[start].lower &&
               edges[end].upper == edges[start].upper) {
            ++end;
        }
        const std::size_t fan = end - start;
        if (fan <= kMaxEdgeFan) {
            for (std::size_t first = start; first < end; ++first) {
                for (std::size_t second = start; second < end; ++second) {
                    if (first != second) {
                        adjacency[edges[first].triangle].push_back(edges[second].triangle);
                    }
                }
            }
        } else {
            // A non-manifold fan only has to stay connected: linking it as a chain plus
            // its first triangle keeps growth working without a quadratic neighbour list.
            for (std::size_t index = start + 1; index < end; ++index) {
                adjacency[edges[index].triangle].push_back(edges[start].triangle);
                adjacency[edges[start].triangle].push_back(edges[index].triangle);
                if (index > start + 1) {
                    adjacency[edges[index].triangle].push_back(edges[index - 1].triangle);
                    adjacency[edges[index - 1].triangle].push_back(edges[index].triangle);
                }
            }
        }
        start = end;
    }
    for (auto& neighbours : adjacency) {
        std::sort(neighbours.begin(), neighbours.end());
        neighbours.erase(std::unique(neighbours.begin(), neighbours.end()), neighbours.end());
    }
    return adjacency;
}

// Charts grown by connectivity inside a normal cone around the seed triangle's
// normal. Triangles are seeded and visited in source index order, so the chart set and
// every chart's triangle list are independent of the traversal order of the input.
[[nodiscard]] std::vector<RawChart> growCharts(const Mesh& mesh, const std::vector<TriangleInfo>& infos,
                                               const std::vector<std::vector<std::uint32_t>>& adjacency,
                                               double coneCosine)
{
    const std::size_t triangleCount = mesh.triangles.size();
    std::vector<char> visited(triangleCount, 0);
    std::vector<RawChart> charts;
    std::vector<std::uint32_t> queue;
    for (std::size_t seed = 0; seed < triangleCount; ++seed) {
        if (visited[seed] != 0) {
            continue;
        }
        RawChart chart;
        chart.seedNormal = infos[seed].degenerate ? Vec3{0.0, 0.0, 1.0} : infos[seed].normal;
        visited[seed] = 1;
        chart.triangles.push_back(static_cast<std::uint32_t>(seed));
        queue.assign(1, static_cast<std::uint32_t>(seed));
        for (std::size_t head = 0; head < queue.size(); ++head) {
            for (const auto neighbour : adjacency[queue[head]]) {
                if (visited[neighbour] != 0) {
                    continue;
                }
                // A triangle without a normal has no orientation that could leave the
                // cone; it is what keeps a chart connected across a degenerate band.
                if (!infos[neighbour].degenerate &&
                    dot(infos[neighbour].normal, chart.seedNormal) < coneCosine) {
                    continue;
                }
                visited[neighbour] = 1;
                chart.triangles.push_back(neighbour);
                queue.push_back(neighbour);
            }
        }
        std::sort(chart.triangles.begin(), chart.triangles.end());
        charts.push_back(std::move(chart));
    }
    return charts;
}

[[nodiscard]] ChartPlane fitChartPlane(const Mesh& mesh, const std::vector<TriangleInfo>& infos,
                                       const std::vector<std::uint32_t>& triangles,
                                       const Vec3& seedNormal)
{
    ChartPlane plane;
    plane.normal = seedNormal;
    Vec3 normalSum{0.0, 0.0, 0.0};
    Vec3 centroidSum{0.0, 0.0, 0.0};
    float maxArea32 = 0.0f;
    for (const auto triangle : triangles) {
        const TriangleInfo& info = infos[triangle];
        plane.worldArea += info.area;
        maxArea32 = std::max(maxArea32, info.area32);
        normalSum = normalSum + info.normal * info.area;
        const auto& corners = mesh.triangles[triangle];
        const Vec3 centroid =
            (mesh.vertices[corners[0]].position + mesh.vertices[corners[1]].position +
             mesh.vertices[corners[2]].position) /
            3.0;
        centroidSum = centroidSum + centroid * info.area;
    }
    if (!(plane.worldArea > 0.0)) {
        // Every triangle of the chart is degenerate: there is no plane, so the chart
        // is placed as one texel and its UVs collapse to that texel's centre.
        plane.origin = mesh.vertices[mesh.triangles[triangles.front()][0]].position;
        return plane;
    }
    plane.origin = centroidSum / plane.worldArea;
    const double normalLength = norm(normalSum);
    if (normalLength > 1e-12 * plane.worldArea) {
        plane.normal = normalSum / normalLength;
    }
    const std::array<Vec3, 2> basis = planeBasis(plane.normal);
    plane.axisU = basis[0];
    plane.axisV = basis[1];

    const double orientationLimit = kOrientationAreaRatio * static_cast<double>(maxArea32);
    const double distortionLimit = kDistortionAreaRatio * static_cast<double>(maxArea32);
    double minU = std::numeric_limits<double>::infinity();
    double maxU = -std::numeric_limits<double>::infinity();
    double minV = std::numeric_limits<double>::infinity();
    double maxV = -std::numeric_limits<double>::infinity();
    plane.usable = true;
    for (const auto triangle : triangles) {
        const auto& corners = mesh.triangles[triangle];
        Vec3 points[3];
        Vec2 projected[3];
        for (int corner = 0; corner < 3; ++corner) {
            points[corner] = mesh.vertices[corners[static_cast<std::size_t>(corner)]].position;
            projected[corner] = {dot(points[corner] - plane.origin, plane.axisU),
                                 dot(points[corner] - plane.origin, plane.axisV)};
            minU = std::min(minU, projected[corner].x);
            maxU = std::max(maxU, projected[corner].x);
            minV = std::min(minV, projected[corner].y);
            maxV = std::max(maxV, projected[corner].y);
        }
        const double twiceArea = (projected[1].x - projected[0].x) * (projected[2].y - projected[0].y) -
                                 (projected[1].y - projected[0].y) * (projected[2].x - projected[0].x);
        plane.projectedArea += 0.5 * twiceArea;
        const double area32 = static_cast<double>(infos[triangle].area32);
        if (!(area32 > orientationLimit)) {
            continue;
        }
        const TriangleMap map = measureTriangle(points[0], points[1], points[2], projected[0],
                                                projected[1], projected[2]);
        if (!map.defined || map.inverted || !(twiceArea > 0.0)) {
            plane.usable = false;
            continue;
        }
        if (area32 > distortionLimit) {
            plane.distortion = std::max(plane.distortion, map.distortion);
        }
    }
    plane.minU = minU;
    plane.minV = minV;
    plane.extentU = maxU - minU;
    plane.extentV = maxV - minV;
    if (!std::isfinite(plane.extentU) || !std::isfinite(plane.extentV) ||
        !std::isfinite(plane.projectedArea) || !std::isfinite(plane.worldArea)) {
        plane.usable = false;
    }
    if (!(plane.projectedArea > 0.0)) {
        plane.usable = false;
    }
    return plane;
}

// Dominant eigenvector of a symmetric 3x3 matrix by power iteration from three fixed
// starts, keeping the largest Rayleigh quotient. The result depends on the matrix
// alone, never on a random or address-dependent seed.
[[nodiscard]] Vec3 dominantDirection(const Mat3& covariance, const Vec3& fallback)
{
    static constexpr std::array<Vec3, 3> kStarts{{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}}};
    Vec3 best = fallback;
    double bestQuotient = 0.0;
    for (const Vec3& start : kStarts) {
        Vec3 current = start;
        for (int step = 0; step < 32; ++step) {
            const Vec3 next = covariance * current;
            const double length = norm(next);
            if (!(length > 1e-300) || !std::isfinite(length)) {
                break;
            }
            current = next / length;
        }
        const double quotient = dot(current, covariance * current);
        if (quotient > bestQuotient) {
            bestQuotient = quotient;
            best = current;
        }
    }
    if (!(bestQuotient > 0.0) || !isFinite(best)) {
        return fallback;
    }
    return best;
}

// Cuts a chart at its area-weighted median along `keys`, which gives two non-empty
// parts whenever the chart has at least two triangles.
[[nodiscard]] std::pair<std::vector<std::uint32_t>, std::vector<std::uint32_t>>
medianCut(const std::vector<TriangleInfo>& infos, const std::vector<std::uint32_t>& triangles,
          const std::vector<double>& keys)
{
    std::vector<std::pair<double, std::uint32_t>> order(keys.size());
    for (std::size_t index = 0; index < keys.size(); ++index) {
        order[index] = {keys[index], static_cast<std::uint32_t>(index)};
    }
    std::sort(order.begin(), order.end());
    double total = 0.0;
    for (const auto triangle : triangles) {
        total += infos[triangle].area32;
    }
    std::size_t cut = 0;
    double running = 0.0;
    while (cut < order.size() && running < 0.5 * total) {
        running += infos[triangles[order[cut].second]].area32;
        ++cut;
    }
    if (cut == 0 || cut >= order.size()) {
        cut = order.size() / 2; // the key did not separate the chart
    }
    std::vector<std::uint32_t> lower;
    std::vector<std::uint32_t> upper;
    lower.reserve(cut);
    upper.reserve(order.size() - cut);
    for (std::size_t index = 0; index < order.size(); ++index) {
        const auto triangle = triangles[order[index].second];
        (index < cut ? lower : upper).push_back(triangle);
    }
    std::sort(lower.begin(), lower.end());
    std::sort(upper.begin(), upper.end());
    return {std::move(lower), std::move(upper)};
}

// Splits a chart that failed the inversion or the distortion test. Two cuts are
// tried: through normal space, which peels a curved cap into concentric rings, and
// through the plane along the chart's longest extent, which separates the arms of an
// irregular region. The cut whose halves come out with the lower worst distortion is
// taken, and a chart of at least two triangles always ends up as two smaller charts,
// so the refinement terminates with at most one chart per triangle.
[[nodiscard]] std::pair<std::vector<std::uint32_t>, std::vector<std::uint32_t>>
splitChart(const Mesh& mesh, const std::vector<TriangleInfo>& infos,
           const std::vector<std::uint32_t>& triangles, const ChartPlane& plane)
{
    // Normal-space covariance: curvature against the chart's own plane.
    Mat3 normalCovariance{{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
    Mat3 spreadCovariance{{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
    for (const auto triangle : triangles) {
        const Vec3& normal = infos[triangle].normal;
        const double weight = infos[triangle].area32;
        const double components[3] = {normal.x, normal.y, normal.z};
        const auto& corners = mesh.triangles[triangle];
        const Vec3 centroid =
            (mesh.vertices[corners[0]].position + mesh.vertices[corners[1]].position +
             mesh.vertices[corners[2]].position) /
                3.0 -
            plane.origin;
        const double span[3] = {centroid.x, centroid.y, centroid.z};
        for (std::size_t row = 0; row < 3; ++row) {
            for (std::size_t column = 0; column < 3; ++column) {
                normalCovariance.at(row, column) += weight * components[row] * components[column];
                spreadCovariance.at(row, column) += weight * span[row] * span[column];
            }
        }
    }
    const Vec3 normalAxis = dominantDirection(normalCovariance, plane.normal);
    const Vec3 spreadAxis = dominantDirection(spreadCovariance, plane.axisU);

    std::vector<double> normalKeys(triangles.size());
    std::vector<double> spreadKeys(triangles.size());
    for (std::size_t index = 0; index < triangles.size(); ++index) {
        const auto triangle = triangles[index];
        normalKeys[index] = dot(infos[triangle].normal, normalAxis);
        const auto& corners = mesh.triangles[triangle];
        const Vec3 centroid =
            (mesh.vertices[corners[0]].position + mesh.vertices[corners[1]].position +
             mesh.vertices[corners[2]].position) /
            3.0;
        spreadKeys[index] = dot(centroid - plane.origin, spreadAxis);
    }

    struct Candidate {
        std::vector<std::uint32_t> lower;
        std::vector<std::uint32_t> upper;
        double score = std::numeric_limits<double>::infinity();
    };
    Candidate candidates[2];
    auto parts = medianCut(infos, triangles, normalKeys);
    candidates[0].lower = std::move(parts.first);
    candidates[0].upper = std::move(parts.second);
    parts = medianCut(infos, triangles, spreadKeys);
    candidates[1].lower = std::move(parts.first);
    candidates[1].upper = std::move(parts.second);
    for (Candidate& candidate : candidates) {
        for (const auto* part : {&candidate.lower, &candidate.upper}) {
            const ChartPlane fitted = fitChartPlane(mesh, infos, *part, plane.normal);
            candidate.score = std::max(candidate.score, fitted.usable
                                                           ? fitted.distortion
                                                           : std::numeric_limits<double>::infinity());
        }
    }
    Candidate& best = candidates[1].score < candidates[0].score ? candidates[1] : candidates[0];
    return {std::move(best.lower), std::move(best.upper)};
}

// Refines grown charts until every chart is invertible and inside the distortion
// limit. Each split has two non-empty parts, so the loop ends with at most one chart
// per triangle; a chart of one triangle is always accepted because it is projected
// onto its own plane, which is exactly conformal. `bisected` reports whether any chart
// had to be cut, which is the signal that the growth cone was too wide.
[[nodiscard]] std::vector<RawChart> refineCharts(const Mesh& mesh, const std::vector<TriangleInfo>& infos,
                                                 std::vector<RawChart> grown, double distortionLimit,
                                                 bool& bisected)
{
    std::vector<RawChart> pending;
    pending.reserve(grown.size());
    for (auto& chart : grown) {
        pending.push_back(std::move(chart));
    }
    std::reverse(pending.begin(), pending.end());
    std::vector<RawChart> accepted;
    bisected = false;
    while (!pending.empty()) {
        RawChart chart = std::move(pending.back());
        pending.pop_back();
        const ChartPlane plane = fitChartPlane(mesh, infos, chart.triangles, chart.seedNormal);
        if ((plane.usable && plane.distortion <= distortionLimit) || chart.triangles.size() <= 1) {
            accepted.push_back(std::move(chart));
            continue;
        }
        auto parts = splitChart(mesh, infos, chart.triangles, plane);
        bisected = true;
        pending.push_back({std::move(parts.second), chart.seedNormal});
        pending.push_back({std::move(parts.first), chart.seedNormal});
    }
    std::sort(accepted.begin(), accepted.end(), [](const RawChart& a, const RawChart& b) {
        return a.triangles.front() < b.triangles.front();
    });
    return accepted;
}

// Half of the usable atlas area is expected to end up in chart rectangles, the rest is
// bounding box and gutter waste. Zero when the atlas or the surface has no extent; the
// caller substitutes a finite density because a chart without area takes one texel
// whatever the density is.
[[nodiscard]] double derivedDensity(std::uint32_t side, std::uint32_t gutter, double worldArea)
{
    const double usable = static_cast<double>(side) - 2.0 * static_cast<double>(gutter);
    if (!(usable > 0.0) || !(worldArea > 0.0)) {
        return 0.0;
    }
    return std::sqrt(kPackingEfficiency * usable * usable / worldArea);
}

[[nodiscard]] std::vector<PackSlot> chartSlots(const std::vector<ChartPlane>& planes, double density)
{
    std::vector<PackSlot> slots(planes.size());
    for (std::size_t index = 0; index < planes.size(); ++index) {
        slots[index].chart = static_cast<std::uint32_t>(index);
        const ChartPlane& plane = planes[index];
        if (!plane.usable || !(density > 0.0)) {
            continue; // one texel, UVs at its centre
        }
        // One scale per chart, chosen so that the triangles keep the global density:
        // the projected footprint of the chart is projectedArea, and it must cover
        // worldArea * density^2 texels whatever the chart is tilted by.
        const double scale = density * std::sqrt(plane.worldArea / plane.projectedArea);
        if (!(scale > 0.0) || !std::isfinite(scale)) {
            continue;
        }
        slots[index].scale = scale;
        slots[index].width = texelCount(scale * plane.extentU);
        slots[index].height = texelCount(scale * plane.extentV);
    }
    return slots;
}

// Shelf packing in the given chart order. Rectangles run left to right in rows of equal
// height, each one a gutter away from its neighbours and from the atlas border, so two
// rectangles are never closer than the gutter.
[[nodiscard]] bool packShelves(std::vector<PackSlot>& slots, const std::vector<std::uint32_t>& order,
                              std::uint32_t side, std::uint32_t gutter)
{
    const std::uint64_t limit = side;
    const std::uint64_t margin = gutter;
    if (limit <= 2 * margin) {
        return false;
    }
    const std::uint64_t usable = limit - margin; // exclusive bound for x + width
    std::uint64_t x = margin;
    std::uint64_t y = margin;
    std::uint64_t rowHeight = 0;
    for (const auto chart : order) {
        PackSlot& slot = slots[chart];
        const std::uint64_t width = slot.width;
        const std::uint64_t height = slot.height;
        if (x + width > usable) {
            y += rowHeight + margin;
            x = margin;
            rowHeight = 0;
        }
        if (x + width > usable || y + height > usable) {
            return false;
        }
        slot.x = static_cast<std::uint32_t>(x);
        slot.y = static_cast<std::uint32_t>(y);
        x += width + margin;
        rowHeight = std::max(rowHeight, height);
    }
    return true;
}

[[nodiscard]] bool everyRectIsOneTexel(const std::vector<PackSlot>& slots)
{
    return std::all_of(slots.begin(), slots.end(),
                       [](const PackSlot& slot) { return slot.width == 1 && slot.height == 1; });
}

// Chart order for packing: tallest first, ties by chart index, which is derived from
// the chart order and therefore from the smallest source triangle index.
[[nodiscard]] std::vector<std::uint32_t> packingOrder(const std::vector<PackSlot>& slots)
{
    std::vector<std::uint32_t> order(slots.size());
    for (std::size_t index = 0; index < slots.size(); ++index) {
        order[index] = static_cast<std::uint32_t>(index);
    }
    std::sort(order.begin(), order.end(), [&slots](std::uint32_t a, std::uint32_t b) {
        if (slots[a].height != slots[b].height) {
            return slots[a].height > slots[b].height;
        }
        if (slots[a].width != slots[b].width) {
            return slots[a].width > slots[b].width;
        }
        return a < b;
    });
    return order;
}

[[nodiscard]] Uv chartUv(const ChartPlane& plane, const PackSlot& slot, const Vec3& position,
                         std::uint32_t side)
{
    if (!(slot.scale > 0.0)) {
        // A chart with no measurable area: all of its UVs sit on the texel centre, which
        // is exact in the (i + 0.5) / size convention.
        const double u = (static_cast<double>(slot.x) + 0.5 * static_cast<double>(slot.width)) /
                         static_cast<double>(side);
        const double v = (static_cast<double>(slot.y) + 0.5 * static_cast<double>(slot.height)) /
                         static_cast<double>(side);
        return {static_cast<float>(u), static_cast<float>(v)};
    }
    // The content is centred in its rectangle and never stretched: the rectangle was
    // rounded up, so this offset is what keeps one scale for all charts.
    const double offsetU = 0.5 * (static_cast<double>(slot.width) - slot.scale * plane.extentU);
    const double offsetV = 0.5 * (static_cast<double>(slot.height) - slot.scale * plane.extentV);
    const double projectedU = dot(position - plane.origin, plane.axisU) - plane.minU;
    const double projectedV = dot(position - plane.origin, plane.axisV) - plane.minV;
    const double u = (static_cast<double>(slot.x) + offsetU + projectedU * slot.scale) /
                     static_cast<double>(side);
    const double v = (static_cast<double>(slot.y) + offsetV + projectedV * slot.scale) /
                     static_cast<double>(side);
    return {static_cast<float>(u), static_cast<float>(v)};
}

} // namespace

AtlasLayout buildAtlas(const Mesh& mesh, const AtlasOptions& options)
{
    if (!std::isfinite(options.maxChartAngleDegrees) || !std::isfinite(options.texelsPerUnit) ||
        !std::isfinite(options.maxDistortion)) {
        throw std::invalid_argument("atlas: the options must be finite.");
    }
    checkMesh(mesh);

    AtlasLayout layout;
    if (mesh.triangles.empty()) {
        return layout; // nothing to unwrap: an atlas of no size and no charts
    }

    const std::uint32_t gutter = options.gutter;
    const std::uint32_t baseSide = atlasSide(options.targetAtlasSize, gutter);
    const std::uint32_t maxSide = std::max(options.maxAtlasSize, baseSide);

    const std::vector<TriangleInfo> infos = triangleInfos(mesh);
    const std::vector<std::vector<std::uint32_t>> adjacency = triangleAdjacency(mesh);
    const double splitLimit = std::max(options.maxDistortion, 0.0) * kDistortionMargin;

    // The cone that grows the charts also bounds their distortion, so charts that come
    // out too stretched are regrown with a narrower cone: that peels the surface into
    // cap-like regions instead of bisecting it into slivers. A chart that a cone cannot
    // help - a fold whose two sides share their normals - is bisected, and a triangle
    // that is still inverting becomes a chart of its own, which is exactly conformal.
    double coneDegrees = clampAngle(options.maxChartAngleDegrees);
    std::vector<RawChart> charts;
    for (int attempt = 0;; ++attempt) {
        bool bisected = false;
        charts = refineCharts(mesh, infos, growCharts(mesh, infos, adjacency, coneCosine(coneDegrees)),
                              splitLimit, bisected);
        if (!bisected || coneDegrees <= kMinConeDegrees || attempt >= kConeAttempts) {
            break;
        }
        coneDegrees = std::max(coneDegrees * kConeShrink, kMinConeDegrees);
    }

    std::vector<ChartPlane> planes(charts.size());
    double totalWorldArea = 0.0;
    for (std::size_t index = 0; index < charts.size(); ++index) {
        planes[index] = fitChartPlane(mesh, infos, charts[index].triangles, charts[index].seedNormal);
        totalWorldArea += planes[index].worldArea;
    }

    // Density search. The requested density (or the one derived from the target size)
    // is lowered until the rectangles fit; the atlas only grows when even 1x1
    // rectangles do not fit, and the achieved density is reported either way.
    std::uint32_t side = baseSide;
    double density = options.texelsPerUnit;
    std::vector<PackSlot> slots;
    std::vector<std::uint32_t> order;
    bool packed = false;
    for (int growth = 0; growth <= kAtlasGrowthSteps; ++growth) {
        const double baseDensity = options.texelsPerUnit > 0.0
                                       ? options.texelsPerUnit
                                       : derivedDensity(side, gutter, totalWorldArea);
        double candidate = baseDensity > 0.0 ? baseDensity : 1.0;
        for (int level = 0; level <= kDensityShrinkLevels; ++level) {
            std::vector<PackSlot> attempt = chartSlots(planes, candidate);
            order = packingOrder(attempt);
            if (packShelves(attempt, order, side, gutter)) {
                slots = std::move(attempt);
                density = candidate;
                packed = true;
                break;
            }
            if (everyRectIsOneTexel(attempt)) {
                break; // a lower density cannot make a chart smaller than one texel
            }
            candidate *= kDensityShrink;
        }
        if (packed) {
            break;
        }
        if (side >= maxSide) {
            break;
        }
        const std::uint64_t doubled = 2ull * side;
        side = static_cast<std::uint32_t>(std::min<std::uint64_t>(doubled, maxSide));
    }
    if (!packed) {
        throw std::runtime_error("atlas: " + std::to_string(charts.size()) +
                                 " charts do not fit in a " + std::to_string(side) + " x " +
                                 std::to_string(side) + " atlas with a gutter of " +
                                 std::to_string(gutter) + " texels.");
    }

    layout.width = side;
    layout.height = side;
    layout.gutter = gutter;
    layout.texelsPerUnit = density;
    layout.sourceChart.assign(mesh.triangles.size(), kNone);

    // Vertices are emitted chart by chart, ascending source index inside a chart, so a
    // vertex that lands on a seam appears once per chart and every copy keeps the
    // source index.
    std::vector<std::uint32_t> chartVertexScratch;
    for (std::size_t index = 0; index < charts.size(); ++index) {
        const RawChart& source = charts[index];
        const ChartPlane& plane = planes[index];
        const PackSlot& slot = slots[index];
        chartVertexScratch.clear();
        for (const auto triangle : source.triangles) {
            for (const auto corner : mesh.triangles[triangle]) {
                chartVertexScratch.push_back(corner);
            }
        }
        std::sort(chartVertexScratch.begin(), chartVertexScratch.end());
        chartVertexScratch.erase(std::unique(chartVertexScratch.begin(), chartVertexScratch.end()),
                                 chartVertexScratch.end());

        AtlasChart chart;
        chart.firstTriangle = static_cast<std::uint32_t>(layout.chartTriangles.size());
        chart.triangleCount = static_cast<std::uint32_t>(source.triangles.size());
        chart.rect = {slot.x, slot.y, slot.width, slot.height};
        chart.seedNormal = source.seedNormal;
        chart.worldArea = plane.worldArea;
        chart.texelArea = static_cast<double>(slot.width) * static_cast<double>(slot.height);
        const std::uint32_t base = static_cast<std::uint32_t>(layout.vertices.size());
        for (const auto vertex : chartVertexScratch) {
            layout.vertices.push_back(
                {vertex, chartUv(plane, slot, mesh.vertices[vertex].position, side)});
        }
        for (const auto triangle : source.triangles) {
            std::array<std::uint32_t, 3> corners{};
            for (std::size_t corner = 0; corner < 3; ++corner) {
                const auto position = std::lower_bound(chartVertexScratch.begin(),
                                                      chartVertexScratch.end(),
                                                      mesh.triangles[triangle][corner]);
                corners[corner] = base + static_cast<std::uint32_t>(
                                             position - chartVertexScratch.begin());
            }
            layout.triangles.push_back(corners);
            layout.chartTriangles.push_back(triangle);
            layout.triangleArea.push_back(infos[triangle].area32);
        }
        for (const auto triangle : source.triangles) {
            layout.sourceChart[triangle] = static_cast<std::uint32_t>(index);
        }
        layout.charts.push_back(chart);
    }

    // Statistics from the emitted float32 UVs, so the report describes the layout a
    // rasteriser sees rather than the intermediate doubles.
    double weightedDistortion = 0.0;
    double weight = 0.0;
    std::uint32_t flips = 0;
    double rectArea = 0.0;
    for (std::size_t index = 0; index < layout.charts.size(); ++index) {
        AtlasChart& chart = layout.charts[index];
        const std::uint32_t first = chart.firstTriangle;
        const std::uint32_t end = first + chart.triangleCount;
        float maxArea32 = 0.0f;
        for (std::uint32_t slot = first; slot < end; ++slot) {
            maxArea32 = std::max(maxArea32, layout.triangleArea[slot]);
        }
        double worst = 0.0;
        for (std::uint32_t slot = first; slot < end; ++slot) {
            const auto& corners = layout.triangles[slot];
            const Uv uvs[3] = {layout.vertices[corners[0]].uv, layout.vertices[corners[1]].uv,
                               layout.vertices[corners[2]].uv};
            const double worldArea = layout.triangleArea[slot];
            const bool oriented = carriesOrientation(worldArea, static_cast<double>(maxArea32), uvs);
            const bool measured = worldArea > kDistortionAreaRatio * static_cast<double>(maxArea32);
            if (!oriented && !measured) {
                continue; // no orientation to preserve and no distortion that means anything
            }
            const Vec3 points[3] = {
                mesh.vertices[layout.vertices[corners[0]].sourceVertex].position,
                mesh.vertices[layout.vertices[corners[1]].sourceVertex].position,
                mesh.vertices[layout.vertices[corners[2]].sourceVertex].position,
            };
            const Vec2 texels[3] = {{static_cast<double>(uvs[0].u) * side, static_cast<double>(uvs[0].v) * side},
                                    {static_cast<double>(uvs[1].u) * side, static_cast<double>(uvs[1].v) * side},
                                    {static_cast<double>(uvs[2].u) * side, static_cast<double>(uvs[2].v) * side}};
            const TriangleMap map =
                measureTriangle(points[0], points[1], points[2], texels[0], texels[1], texels[2]);
            if (oriented && (!map.defined || map.inverted || !(signedUvArea(uvs, side, side) > 0.0))) {
                ++flips;
                continue;
            }
            if (!measured || !map.defined || map.inverted) {
                continue;
            }
            worst = std::max(worst, map.distortion);
            weightedDistortion += map.distortion * worldArea;
            weight += worldArea;
        }
        chart.distortion = worst;
        layout.maxDistortion = std::max(layout.maxDistortion, worst);
        rectArea += chart.texelArea;
    }
    layout.meanDistortion = weight > 0.0 ? weightedDistortion / weight : 0.0;
    layout.flippedTriangles = flips;
    layout.coverage = rectArea / (static_cast<double>(side) * static_cast<double>(side));

    std::vector<std::uint32_t> sources(layout.vertices.size());
    for (std::size_t index = 0; index < layout.vertices.size(); ++index) {
        sources[index] = layout.vertices[index].sourceVertex;
    }
    std::sort(sources.begin(), sources.end());
    sources.erase(std::unique(sources.begin(), sources.end()), sources.end());
    layout.duplicateVertices = layout.vertices.size() - sources.size();
    return layout;
}

bool validateAtlas(const AtlasLayout& layout, std::string* error)
{
    const auto fail = [error](std::string message) {
        if (error != nullptr) {
            *error = std::move(message);
        }
        return false;
    };
    if (layout.charts.empty()) {
        if (!layout.vertices.empty() || !layout.triangles.empty() ||
            !layout.chartTriangles.empty() || !layout.triangleArea.empty() ||
            !layout.sourceChart.empty() || layout.flippedTriangles != 0) {
            return fail("an atlas without charts carries vertices or triangles");
        }
        return true;
    }
    if (layout.width == 0 || layout.height == 0) {
        return fail("the atlas has no size");
    }
    if (!(layout.texelsPerUnit > 0.0) || !std::isfinite(layout.texelsPerUnit)) {
        return fail("texelsPerUnit is " + std::to_string(layout.texelsPerUnit));
    }
    if (layout.triangles.size() != layout.chartTriangles.size() ||
        layout.triangles.size() != layout.triangleArea.size()) {
        return fail("triangle, chartTriangles and triangleArea lengths differ (" +
                    std::to_string(layout.triangles.size()) + ", " +
                    std::to_string(layout.chartTriangles.size()) + ", " +
                    std::to_string(layout.triangleArea.size()) + ")");
    }
    for (std::size_t index = 0; index < layout.vertices.size(); ++index) {
        const Uv uv = layout.vertices[index].uv;
        if (!std::isfinite(uv.u) || !std::isfinite(uv.v)) {
            return fail("vertex " + std::to_string(index) + " has a UV that is not finite");
        }
        if (uv.u < 0.0f || uv.u > 1.0f || uv.v < 0.0f || uv.v > 1.0f) {
            return fail("vertex " + std::to_string(index) + " has UV (" + std::to_string(uv.u) +
                        ", " + std::to_string(uv.v) + ") outside [0, 1]");
        }
    }

    // Chart slots partition the triangle list, and every source triangle is claimed
    // exactly once by the chart that owns its slot.
    std::uint32_t expectedSlot = 0;
    std::vector<std::uint32_t> chartOfSlot(layout.triangles.size(), kNone);
    std::vector<std::uint32_t> vertexChart(layout.vertices.size(), kNone);
    for (std::size_t index = 0; index < layout.charts.size(); ++index) {
        const AtlasChart& chart = layout.charts[index];
        if (chart.triangleCount == 0) {
            return fail("chart " + std::to_string(index) + " has no triangles");
        }
        if (chart.firstTriangle != expectedSlot) {
            return fail("chart " + std::to_string(index) + " starts at slot " +
                        std::to_string(chart.firstTriangle) + ", expected " +
                        std::to_string(expectedSlot));
        }
        if (static_cast<std::uint64_t>(chart.firstTriangle) + chart.triangleCount >
            layout.triangles.size()) {
            return fail("chart " + std::to_string(index) + " runs past the triangle list");
        }
        for (std::uint32_t slot = chart.firstTriangle;
             slot < chart.firstTriangle + chart.triangleCount; ++slot) {
            chartOfSlot[slot] = static_cast<std::uint32_t>(index);
        }
        expectedSlot = chart.firstTriangle + chart.triangleCount;
        if (!std::isfinite(chart.worldArea) || chart.worldArea < 0.0) {
            return fail("chart " + std::to_string(index) + " has world area " +
                        std::to_string(chart.worldArea));
        }
        const double rectArea = static_cast<double>(chart.rect[2]) * static_cast<double>(chart.rect[3]);
        if (chart.rect[2] == 0 || chart.rect[3] == 0) {
            return fail("chart " + std::to_string(index) + " has an empty rectangle");
        }
        if (std::fabs(chart.texelArea - rectArea) > 1e-6 * std::max(1.0, rectArea)) {
            return fail("chart " + std::to_string(index) + " reports texel area " +
                        std::to_string(chart.texelArea) + " for a " + std::to_string(chart.rect[2]) +
                        " x " + std::to_string(chart.rect[3]) + " rectangle");
        }
    }
    if (expectedSlot != layout.triangles.size()) {
        return fail("the charts cover " + std::to_string(expectedSlot) + " of " +
                    std::to_string(layout.triangles.size()) + " triangle slots");
    }

    std::vector<char> claimed(layout.chartTriangles.size(), 0);
    if (layout.sourceChart.size() != layout.chartTriangles.size()) {
        return fail("sourceChart covers " + std::to_string(layout.sourceChart.size()) +
                    " triangles, the layout has " + std::to_string(layout.chartTriangles.size()));
    }
    for (std::size_t slot = 0; slot < layout.triangles.size(); ++slot) {
        const std::uint32_t source = layout.chartTriangles[slot];
        if (source >= layout.chartTriangles.size()) {
            return fail("slot " + std::to_string(slot) + " names source triangle " +
                        std::to_string(source) + ", outside the source range");
        }
        if (claimed[source] != 0) {
            return fail("source triangle " + std::to_string(source) + " appears in two slots");
        }
        claimed[source] = 1;
        if (layout.sourceChart[source] != chartOfSlot[slot]) {
            return fail("source triangle " + std::to_string(source) + " is in chart " +
                        std::to_string(layout.sourceChart[source]) + " but occupies a slot of chart " +
                        std::to_string(chartOfSlot[slot]));
        }
    }

    // Rectangles stay inside the atlas with their gutter, and apart from each other.
    const std::uint64_t gutter = layout.gutter;
    const std::uint64_t width = layout.width;
    const std::uint64_t height = layout.height;
    for (std::size_t index = 0; index < layout.charts.size(); ++index) {
        const AtlasChart& chart = layout.charts[index];
        const std::uint64_t x = chart.rect[0];
        const std::uint64_t y = chart.rect[1];
        const std::uint64_t w = chart.rect[2];
        const std::uint64_t h = chart.rect[3];
        if (x < gutter || y < gutter || x + w + gutter > width || y + h + gutter > height) {
            return fail("chart " + std::to_string(index) + " rectangle [" + std::to_string(x) + ", " +
                        std::to_string(y) + "] " + std::to_string(w) + " x " + std::to_string(h) +
                        " leaves the " + std::to_string(width) + " x " + std::to_string(height) +
                        " atlas or its " + std::to_string(gutter) + " texel gutter");
        }
    }
    for (std::size_t a = 0; a < layout.charts.size(); ++a) {
        for (std::size_t b = a + 1; b < layout.charts.size(); ++b) {
            const AtlasChart& first = layout.charts[a];
            const AtlasChart& second = layout.charts[b];
            const std::int64_t gapX = std::max<std::int64_t>(
                static_cast<std::int64_t>(first.rect[0]) -
                    (static_cast<std::int64_t>(second.rect[0]) + second.rect[2]),
                static_cast<std::int64_t>(second.rect[0]) -
                    (static_cast<std::int64_t>(first.rect[0]) + first.rect[2]));
            const std::int64_t gapY = std::max<std::int64_t>(
                static_cast<std::int64_t>(first.rect[1]) -
                    (static_cast<std::int64_t>(second.rect[1]) + second.rect[3]),
                static_cast<std::int64_t>(second.rect[1]) -
                    (static_cast<std::int64_t>(first.rect[1]) + first.rect[3]));
            if (gapX < 0 && gapY < 0) {
                return fail("chart " + std::to_string(a) + " and chart " + std::to_string(b) +
                            " rectangles overlap");
            }
            const double gap = std::hypot(static_cast<double>(std::max<std::int64_t>(gapX, 0)),
                                          static_cast<double>(std::max<std::int64_t>(gapY, 0)));
            if (gap < static_cast<double>(gutter)) {
                return fail("chart " + std::to_string(a) + " and chart " + std::to_string(b) +
                            " rectangles are " + std::to_string(gap) + " texels apart, the gutter is " +
                            std::to_string(gutter));
            }
        }
    }

    // Triangle structure: indices in range, one chart per vertex, no inversion.
    for (std::size_t slot = 0; slot < layout.triangles.size(); ++slot) {
        const auto& corners = layout.triangles[slot];
        for (const auto corner : corners) {
            if (corner >= layout.vertices.size()) {
                return fail("slot " + std::to_string(slot) + " uses vertex " + std::to_string(corner) +
                            " of " + std::to_string(layout.vertices.size()));
            }
            if (vertexChart[corner] != kNone && vertexChart[corner] != chartOfSlot[slot]) {
                return fail("vertex " + std::to_string(corner) + " is shared by chart " +
                            std::to_string(vertexChart[corner]) + " and chart " +
                            std::to_string(chartOfSlot[slot]));
            }
            vertexChart[corner] = chartOfSlot[slot];
        }
    }
    for (std::size_t index = 0; index < vertexChart.size(); ++index) {
        if (vertexChart[index] == kNone) {
            return fail("vertex " + std::to_string(index) + " is not used by any triangle");
        }
    }

    double coverage = 0.0;
    double maxDistortion = 0.0;
    for (std::size_t index = 0; index < layout.charts.size(); ++index) {
        const AtlasChart& chart = layout.charts[index];
        const std::uint32_t first = chart.firstTriangle;
        const std::uint32_t end = first + chart.triangleCount;
        float maxArea32 = 0.0f;
        double worldArea = 0.0;
        for (std::uint32_t slot = first; slot < end; ++slot) {
            maxArea32 = std::max(maxArea32, layout.triangleArea[slot]);
            worldArea += layout.triangleArea[slot];
        }
        if (std::fabs(worldArea - chart.worldArea) > 1e-4 * std::max(1.0, chart.worldArea)) {
            return fail("chart " + std::to_string(index) + " reports world area " +
                        std::to_string(chart.worldArea) + " but its triangles sum to " +
                        std::to_string(worldArea));
        }
        double uvArea = 0.0;
        for (std::uint32_t slot = first; slot < end; ++slot) {
            const auto& corners = layout.triangles[slot];
            const Uv uvs[3] = {layout.vertices[corners[0]].uv, layout.vertices[corners[1]].uv,
                               layout.vertices[corners[2]].uv};
            const double area = signedUvArea(uvs, layout.width, layout.height);
            uvArea += area;
            if (!carriesOrientation(layout.triangleArea[slot], static_cast<double>(maxArea32), uvs)) {
                continue;
            }
            if (!(area > 0.0)) {
                return fail("chart " + std::to_string(index) + " slot " + std::to_string(slot) +
                            " is flipped: UV area " + std::to_string(area) + " for world area " +
                            std::to_string(layout.triangleArea[slot]));
            }
        }
        // One texelsPerUnit for every chart: a chart's UV footprint stands for
        // worldArea * texelsPerUnit^2 texels, whatever its shape or tilt.
        const double expected = chart.worldArea * layout.texelsPerUnit * layout.texelsPerUnit;
        if (std::fabs(uvArea - expected) > 1e-2 * expected + 1.0) {
            return fail("chart " + std::to_string(index) + " covers " + std::to_string(uvArea) +
                        " texels for a world area of " + std::to_string(chart.worldArea) +
                        ", which is not the atlas density " + std::to_string(layout.texelsPerUnit));
        }
        if (!(chart.distortion >= 0.0) || !std::isfinite(chart.distortion)) {
            return fail("chart " + std::to_string(index) + " reports distortion " +
                        std::to_string(chart.distortion));
        }
        maxDistortion = std::max(maxDistortion, chart.distortion);
        coverage += chart.texelArea;
    }
    // The loop above rejects the first flipped triangle, so a layout that reached this
    // point has none and cannot claim to have any.
    if (layout.flippedTriangles != 0) {
        return fail("flippedTriangles is " + std::to_string(layout.flippedTriangles) +
                    " but every UV triangle is positively oriented");
    }
    if (std::fabs(maxDistortion - layout.maxDistortion) > 1e-12) {
        return fail("maxDistortion is " + std::to_string(layout.maxDistortion) +
                    ", the worst chart is " + std::to_string(maxDistortion));
    }
    if (!(layout.meanDistortion >= 0.0) || !std::isfinite(layout.meanDistortion) ||
        layout.meanDistortion > layout.maxDistortion + 1e-9) {
        return fail("meanDistortion is " + std::to_string(layout.meanDistortion) +
                    " against a maximum of " + std::to_string(layout.maxDistortion));
    }
    coverage /= static_cast<double>(layout.width) * static_cast<double>(layout.height);
    if (std::fabs(coverage - layout.coverage) > 1e-9) {
        return fail("coverage is " + std::to_string(layout.coverage) + ", the rectangles cover " +
                    std::to_string(coverage));
    }

    std::vector<std::uint32_t> sources(layout.vertices.size());
    for (std::size_t index = 0; index < layout.vertices.size(); ++index) {
        sources[index] = layout.vertices[index].sourceVertex;
    }
    std::sort(sources.begin(), sources.end());
    sources.erase(std::unique(sources.begin(), sources.end()), sources.end());
    const std::size_t duplicates = layout.vertices.size() - sources.size();
    if (duplicates != layout.duplicateVertices) {
        return fail("duplicateVertices is " + std::to_string(layout.duplicateVertices) +
                    ", the layout has " + std::to_string(duplicates));
    }
    return true;
}

} // namespace arcmesh
