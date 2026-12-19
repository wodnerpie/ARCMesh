#include "geometry/marching_cubes.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace arcmesh {
namespace {

// Free space has no distance sample but is known empty, so it enters a cell as
// the maximum truncated value (+1 in units of mu) and never as zero.
constexpr float kFreeSpaceValue = 1.0f;

// A triangle whose doubled area is this small relative to voxelSize^2 has
// coincident corners; it is reported, not dropped (dropping would open a hole).
constexpr double kDegenerateAreaFactor = 1e-9;

// Corner index bits: bit 0 = x, bit 1 = y, bit 2 = z.
constexpr int kCornerX[8] = {0, 1, 0, 1, 0, 1, 0, 1};
constexpr int kCornerY[8] = {0, 0, 1, 1, 0, 0, 1, 1};
constexpr int kCornerZ[8] = {0, 0, 0, 0, 1, 1, 1, 1};

struct CubeEdge {
    std::uint8_t lower = 0;
    std::uint8_t upper = 0;
    std::uint8_t axis = 0;
};

// One entry per cube edge; the lower corner is the one whose axis bit is 0.
constexpr CubeEdge kCubeEdges[12] = {
    {0, 1, 0}, {2, 3, 0}, {4, 5, 0}, {6, 7, 0}, // +x edges
    {0, 2, 1}, {1, 3, 1}, {4, 6, 1}, {5, 7, 1}, // +y edges
    {0, 4, 2}, {1, 5, 2}, {2, 6, 2}, {3, 7, 2}, // +z edges
};

struct CubeFace {
    std::uint8_t corner[4];
};

[[nodiscard]] constexpr std::uint8_t cornerIndex(int x, int y, int z)
{
    return static_cast<std::uint8_t>(x | (y << 1) | (z << 2));
}

// Faces are numbered 2 * axis + side and list their corners in the cyclic order
// (0,0), (1,0), (1,1), (0,1) of the two other axes, anchored at the cell's lower
// corner on those axes. The two cells that share a face therefore see the same
// four global voxels in the same cyclic order, so their decider choice cannot
// differ - that is what keeps brick seams crack free.
constexpr auto kCubeFaces = [] {
    std::array<CubeFace, 6> faces{};
    for (int axis = 0; axis < 3; ++axis) {
        const int u = (axis + 1) % 3;
        const int v = (axis + 2) % 3;
        for (int side = 0; side < 2; ++side) {
            auto& face = faces[static_cast<std::size_t>(axis * 2 + side)];
            constexpr int du[4] = {0, 1, 1, 0};
            constexpr int dv[4] = {0, 0, 1, 1};
            for (int k = 0; k < 4; ++k) {
                int corner[3] = {0, 0, 0};
                corner[axis] = side;
                corner[u] = du[k];
                corner[v] = dv[k];
                face.corner[k] = cornerIndex(corner[0], corner[1], corner[2]);
            }
        }
    }
    return faces;
}();

// Cube edge between two corner indices, -1 when the corners are not neighbours.
constexpr auto kEdgeBetween = [] {
    std::array<std::array<std::int8_t, 8>, 8> table{};
    for (auto& row : table) {
        row.fill(-1);
    }
    for (std::int8_t edge = 0; edge < 12; ++edge) {
        table[kCubeEdges[edge].lower][kCubeEdges[edge].upper] = edge;
        table[kCubeEdges[edge].upper][kCubeEdges[edge].lower] = edge;
    }
    return table;
}();

// Face mask per cube edge: the two faces that contain the edge. A loop diagonal
// joining two crossings whose masks overlap lies on a shared cube face.
constexpr auto kEdgeFaceMask = [] {
    std::array<std::uint8_t, 12> masks{};
    for (int edge = 0; edge < 12; ++edge) {
        const int lo = kCubeEdges[edge].lower;
        const int hi = kCubeEdges[edge].upper;
        std::uint8_t mask = 0;
        for (int face = 0; face < 6; ++face) {
            const auto& corners = kCubeFaces[static_cast<std::size_t>(face)].corner;
            bool hasLo = false, hasHi = false;
            for (int corner : corners) {
                hasLo = hasLo || corner == lo;
                hasHi = hasHi || corner == hi;
            }
            if (hasLo && hasHi) {
                mask |= static_cast<std::uint8_t>(1u << face);
            }
        }
        masks[static_cast<std::size_t>(edge)] = mask;
    }
    return masks;
}();

struct CellRecord {
    std::int64_t x = 0;
    std::int64_t y = 0;
    std::int64_t z = 0;
    std::array<float, 8> value{};
};

struct Sample {
    float value = 0.0f;   // tsdf units
    float weight = 0.0f;  // integrated weight, 0 for known free space
    bool supported = false;
};

// One extraction pass over the sparse block grid: pass one classifies cells and
// keeps their eight sample values, pass two turns the cells into geometry in a
// canonical cell order. No global volume is allocated and neighbour voxels are
// reached through the sparse index.
class Extractor {
public:
    Extractor(const FusionResult& field, const MarchingCubesOptions& options)
        : field_(field), options_(options), blockSize_(static_cast<std::int64_t>(field.blockSize)),
          voxelSize_(field.voxelSize)
    {
    }

    [[nodiscard]] Mesh run();

private:
    [[nodiscard]] Sample sampleVoxel(std::int64_t vx, std::int64_t vy, std::int64_t vz) const;
    [[nodiscard]] Vec3 gradientAt(std::int64_t vx, std::int64_t vy, std::int64_t vz) const;
    [[nodiscard]] bool inside(float value) const
    {
        // A sample exactly at the iso level counts as inside, so a surface lying
        // exactly on a sample plane resolves onto that plane instead of vanishing.
        return static_cast<double>(value) <= options_.iso;
    }
    void extractCell(const CellRecord& cell);
    void linkArc(std::array<std::array<std::int8_t, 2>, 12>& partner, std::array<int, 12>& degree,
                 int first, int second);
    struct FanSide {
        int side = 0;   // 0 = lower offset / unsplit, 1 = upper offset
        bool split = false;
    };
    [[nodiscard]] FanSide edgeFanSide(const CellRecord& cell, const EdgeKey& key,
                                     int axis) const;
    [[nodiscard]] std::uint32_t vertexFor(const EdgeKey& key, FanSide fan);
    void emitTriangle(std::uint32_t a, std::uint32_t b, std::uint32_t c);

    // W53 conflict-local candidate: deferred loop records and joint resolution.
public:
    struct TriChoice {
        std::array<std::array<int, 3>, 10> tris{};
        int triCount = 0;
        void add(int a, int b, int c) { tris[static_cast<std::size_t>(triCount++)] = {a, b, c}; }
    };
    struct LoopRecord {
        std::array<std::int64_t, 3> cell{};
        std::vector<int> loopEdges;
        std::vector<std::uint32_t> verts;
        std::vector<EdgeKey> keys;
        TriChoice baseline;
        TriChoice chosen;
        bool conflict = false;
    };
    struct ScoredTri {
        TriChoice choice;
        int degenerate = 0;
        int sfCount = 0;
        int signBoundary = 0;
        int minorityFlips = 0;
        double minorityWeighted = 0.0;
        std::vector<std::pair<int, int>> diagPos;
        std::vector<std::pair<EdgeKey, EdgeKey>> sfKeys;
    };
private:
    [[nodiscard]] ScoredTri scoreChoice(const LoopRecord& record, const TriChoice& choice) const;
    [[nodiscard]] std::vector<ScoredTri> enumerateTriangulations(const LoopRecord& record,
                                                                   bool sfFreeOnly) const;
    [[nodiscard]] TriChoice baselineChoice(const std::vector<int>& loopEdges,
                                           bool& feasible) const;
    [[nodiscard]] static std::size_t changedTriangleCount(const LoopRecord& record,
                                                          const TriChoice& chosen,
                                                          const TriChoice& baseline);
    struct LoopEdgeOwner {
        int recordIdx = -1;
        int posA = -1;
        int posB = -1;
    };
    using LoopEdgeOwnerMap =
        std::map<std::pair<EdgeKey, EdgeKey>, std::vector<LoopEdgeOwner>>;
    [[nodiscard]] bool triangleFlip(const LoopRecord& record,
                                    const std::array<int, 3>& tri) const;
    [[nodiscard]] int incidentMisorientedCount(int recordIdx, const TriChoice& choice,
                                               const LoopEdgeOwnerMap& owners) const;
    void resolveStoredLoops();
    void emitStoredLoops();

    const FusionResult& field_;
    MarchingCubesOptions options_;
    std::int64_t blockSize_ = 1;
    double voxelSize_ = 1.0;
    MeshStats stats_;
    std::map<std::pair<EdgeKey, std::uint8_t>, std::uint32_t> vertexIds_;
    std::set<std::array<std::int64_t, 3>> extractedCells_;
    std::vector<LoopRecord> storedLoops_;
    std::vector<MeshVertex> vertices_;
    std::vector<std::array<std::uint32_t, 3>> triangles_;
};

Sample Extractor::sampleVoxel(std::int64_t vx, std::int64_t vy, std::int64_t vz) const
{
    const auto voxel = voxelAtCoord(field_, vx, vy, vz);
    if (!voxel.has_value()) {
        return {};
    }
    if (voxel->weight > 0.0f && voxel->weight >= options_.minWeight) {
        return {voxel->tsdf, voxel->weight, true};
    }
    if (options_.freeSpaceAsOutside && voxel->freeCount >= options_.minFreeCount) {
        return {kFreeSpaceValue, 0.0f, true};
    }
    return {};
}

Vec3 Extractor::gradientAt(std::int64_t vx, std::int64_t vy, std::int64_t vz) const
{
    const Sample center = sampleVoxel(vx, vy, vz);
    const std::int64_t coordinate[3] = {vx, vy, vz};
    double gradient[3] = {0.0, 0.0, 0.0};
    for (int axis = 0; axis < 3; ++axis) {
        std::int64_t plus[3] = {vx, vy, vz};
        std::int64_t minus[3] = {vx, vy, vz};
        plus[axis] += 1;
        minus[axis] -= 1;
        const Sample next = sampleVoxel(plus[0], plus[1], plus[2]);
        const Sample previous = sampleVoxel(minus[0], minus[1], minus[2]);
        if (next.supported && previous.supported) {
            gradient[axis] = (static_cast<double>(next.value) -
                              static_cast<double>(previous.value)) /
                             (2.0 * voxelSize_);
        } else if (next.supported) {
            gradient[axis] =
                (static_cast<double>(next.value) - static_cast<double>(center.value)) / voxelSize_;
        } else if (previous.supported) {
            gradient[axis] =
                (static_cast<double>(center.value) - static_cast<double>(previous.value)) /
                voxelSize_;
        }
    }
    return {gradient[0], gradient[1], gradient[2]};
}

Extractor::FanSide Extractor::edgeFanSide(const CellRecord& cell, const EdgeKey& key,
                                           int axis) const
{
    FanSide result;
    if (!options_.splitDiagonalEdgeFans) {
        return result;
    }
    const int u = (axis + 1) % 3;
    const int v = (axis + 2) % 3;
    const std::int64_t keyCoord[3] = {key.x, key.y, key.z};
    const std::int64_t cellCoord[3] = {cell.x, cell.y, cell.z};
    // The four cells around the edge, in cycle order (adjacent entries share a cube
    // face; opposite entries meet only at the edge).
    const int du[4] = {0, 1, 1, 0};
    const int dv[4] = {0, 0, 1, 1};
    bool present[4] = {false, false, false, false};
    int current = -1;
    int presentCount = 0;
    for (int i = 0; i < 4; ++i) {
        std::int64_t lower[3] = {keyCoord[0], keyCoord[1], keyCoord[2]};
        lower[u] -= du[i];
        lower[v] -= dv[i];
        present[i] = extractedCells_.find({lower[0], lower[1], lower[2]}) !=
                     extractedCells_.end();
        if (present[i]) {
            ++presentCount;
        }
        if (lower[u] == cellCoord[u] && lower[v] == cellCoord[v]) {
            current = i;
        }
    }
    if (presentCount < 2 || current < 0) {
        return result;
    }
    // Connected components of the present cells around the cycle.
    int component[4] = {-1, -1, -1, -1};
    int components = 0;
    for (int i = 0; i < 4; ++i) {
        if (!present[i] || component[i] >= 0) {
            continue;
        }
        const int id = components++;
        std::vector<int> stack{i};
        component[i] = id;
        while (!stack.empty()) {
            const int c = stack.back();
            stack.pop_back();
            for (const int next : {(c + 1) % 4, (c + 3) % 4}) {
                if (present[next] && component[next] < 0) {
                    component[next] = id;
                    stack.push_back(next);
                }
            }
        }
    }
    if (components != 2) {
        // Three or four contiguous cells are one surface sheet; a single cell is also
        // one sheet. Only two opposite sheets are a point pinch.
        return result;
    }
    int firstComponent = -1;
    for (int i = 0; i < 4; ++i) {
        if (present[i]) {
            firstComponent = component[i];
            break;
        }
    }
    result.split = true;
    result.side = component[current] == firstComponent ? 0 : 1;
    return result;
}

std::uint32_t Extractor::vertexFor(const EdgeKey& key, FanSide fan)
{
    const std::uint8_t side = fan.split ? static_cast<std::uint8_t>(fan.side) : 0;
    const auto mapKey = std::make_pair(key, side);
    const auto found = vertexIds_.find(mapKey);
    if (found != vertexIds_.end()) {
        return found->second;
    }
    // The crossing was created from a fully supported cell, so both endpoints
    // carry evidence; the values are re-read here rather than cached.
    const std::int64_t step[3] = {key.axis == 0 ? 1 : 0, key.axis == 1 ? 1 : 0,
                                  key.axis == 2 ? 1 : 0};
    const Sample lower = sampleVoxel(key.x, key.y, key.z);
    const Sample upper = sampleVoxel(key.x + step[0], key.y + step[1], key.z + step[2]);
    const double a0 = static_cast<double>(lower.value) - options_.iso;
    const double a1 = static_cast<double>(upper.value) - options_.iso;
    const double denominator = a0 - a1;
    // t = f0 / (f0 - f1) with the signs bracketing the iso level; the clamp only
    // absorbs rounding, never a wrong sign.
    double tField = denominator != 0.0 ? a0 / denominator : 0.5;
    tField = std::clamp(tField, 0.0, 1.0);
    double tVertex = tField;
    if (fan.split) {
        const double delta = std::clamp(options_.diagonalFanOffset, 1e-6, 0.25);
        double lowerT = std::max(0.0, tField - 0.5 * delta);
        double upperT = std::min(1.0, tField + 0.5 * delta);
        if (upperT - lowerT < 0.5 * delta) {
            // The crossing sits at an endpoint: push the pair into the edge.
            if (tField <= 0.5) {
                lowerT = 0.0;
                upperT = std::min(1.0, delta);
            } else {
                lowerT = std::max(0.0, 1.0 - delta);
                upperT = 1.0;
            }
        }
        tVertex = side == 0 ? lowerT : upperT;
    }

    double coordinate[3] = {static_cast<double>(key.x) + 0.5, static_cast<double>(key.y) + 0.5,
                            static_cast<double>(key.z) + 0.5};
    coordinate[key.axis] += tVertex;
    const Vec3 position{coordinate[0] * voxelSize_, coordinate[1] * voxelSize_,
                        coordinate[2] * voxelSize_};

    Vec3 lowerNormal = gradientAt(key.x, key.y, key.z);
    Vec3 upperNormal =
        gradientAt(key.x + step[0], key.y + step[1], key.z + step[2]);
    if (norm(lowerNormal) > 0.0) {
        lowerNormal = normalized(lowerNormal);
    }
    if (norm(upperNormal) > 0.0) {
        upperNormal = normalized(upperNormal);
    }
    const Vec3 blended = lowerNormal * (1.0 - tField) + upperNormal * tField;
    Vec3 normal;
    if (norm(blended) > 0.0) {
        normal = normalized(blended);
    } else if (norm(lowerNormal) > 0.0) {
        normal = lowerNormal;
    } else if (norm(upperNormal) > 0.0) {
        normal = upperNormal;
    } else {
        // Last resort (a flat or fully truncated stencil): the edge direction,
        // oriented from the inside sample towards the outside one.
        double direction[3] = {0.0, 0.0, 0.0};
        direction[key.axis] = a0 < 0.0 ? 1.0 : -1.0;
        normal = Vec3{direction[0], direction[1], direction[2]};
    }

    const double weight =
        static_cast<double>(lower.weight) * (1.0 - tField) + static_cast<double>(upper.weight) * tField;
    MeshVertex vertex;
    vertex.position = position;
    vertex.normal = normal;
    vertex.confidence = static_cast<float>(weight / (1.0 + weight));

    const auto id = static_cast<std::uint32_t>(vertices_.size());
    vertexIds_.emplace(mapKey, id);
    if (fan.split && fan.side == 1) {
        ++stats_.diagonalFanSplits;
    }
    vertices_.push_back(vertex);
    return id;
}

void Extractor::emitTriangle(std::uint32_t a, std::uint32_t b, std::uint32_t c)
{
    const Vec3& pa = vertices_[a].position;
    const Vec3& pb = vertices_[b].position;
    const Vec3& pc = vertices_[c].position;
    Vec3 geometric = cross(pb - pa, pc - pa);
    // Winding check against the field: the gradient normals point outward, so a
    // triangle is outward facing exactly when its geometric normal agrees with them.
    const Vec3 reference =
        vertices_[a].normal + vertices_[b].normal + vertices_[c].normal;
    if (dot(geometric, reference) < 0.0) {
        std::swap(b, c);
        geometric = -geometric;
    }
    if (norm(geometric) <= kDegenerateAreaFactor * voxelSize_ * voxelSize_) {
        ++stats_.degenerateTriangles;
    }
    triangles_.push_back({a, b, c});
}

void Extractor::linkArc(std::array<std::array<std::int8_t, 2>, 12>& partner,
                        std::array<int, 12>& degree, int first, int second)
{
    partner[static_cast<std::size_t>(first)][static_cast<std::size_t>(degree[first]++)] =
        static_cast<std::int8_t>(second);
    partner[static_cast<std::size_t>(second)][static_cast<std::size_t>(degree[second]++)] =
        static_cast<std::int8_t>(first);
}

void Extractor::extractCell(const CellRecord& cell)
{
    std::array<bool, 8> positive{};
    for (int corner = 0; corner < 8; ++corner) {
        positive[corner] = !inside(cell.value[corner]);
    }
    std::array<bool, 12> present{};
    std::array<EdgeKey, 12> keys{};
    int crossingCount = 0;
    for (int edge = 0; edge < 12; ++edge) {
        if (positive[kCubeEdges[edge].lower] == positive[kCubeEdges[edge].upper]) {
            continue;
        }
        const int lower = kCubeEdges[edge].lower;
        present[edge] = true;
        keys[edge] = {cell.x + kCornerX[lower], cell.y + kCornerY[lower], cell.z + kCornerZ[lower],
                      kCubeEdges[edge].axis};
        ++crossingCount;
    }
    if (crossingCount == 0) {
        return;
    }

    // Arcs. Every face pairs its own crossings: one arc for two crossings, and for
    // an alternating face (opposite corners share a sign) the asymptotic decider
    // picks which pair of corners the surface cuts off. Because the pairing depends
    // only on the four shared values, both cells on a face agree exactly.
    std::array<std::array<std::int8_t, 2>, 12> partner{};
    for (auto& slots : partner) {
        slots = {-1, -1};
    }
    std::array<int, 12> degree{};
    for (int face = 0; face < 6; ++face) {
        const auto& corners = kCubeFaces[static_cast<std::size_t>(face)].corner;
        std::array<int, 4> slot{};
        std::array<int, 4> crossed{};
        int count = 0;
        for (int k = 0; k < 4; ++k) {
            slot[k] = kEdgeBetween[corners[k]][corners[(k + 1) % 4]];
            if (present[static_cast<std::size_t>(slot[k])]) {
                crossed[static_cast<std::size_t>(count++)] = k;
            }
        }
        if (count == 0) {
            continue;
        }
        if (count == 2) {
            linkArc(partner, degree, slot[crossed[0]], slot[crossed[1]]);
            continue;
        }
        ++stats_.ambiguousFaces;
        bool positiveSide = false;
        if (options_.asymptoticDecider) {
            const double saddle =
                faceSaddleValue(cell.value[corners[0]], cell.value[corners[1]],
                                cell.value[corners[2]], cell.value[corners[3]]);
            positiveSide = saddle - options_.iso >= 0.0;
        } else {
            // Comparison variant: cut off the corner pair with the smaller total
            // magnitude instead of asking where the saddle lies.
            positiveSide = std::fabs(static_cast<double>(cell.value[corners[0]])) +
                               std::fabs(static_cast<double>(cell.value[corners[2]])) >=
                           std::fabs(static_cast<double>(cell.value[corners[1]])) +
                               std::fabs(static_cast<double>(cell.value[corners[3]]));
        }
        // The region on the saddle's side joins across the face, so the corners on
        // the other side are the isolated ones and their two edges are linked.
        for (int k = 0; k < 4; ++k) {
            const bool cornerPositive = !inside(cell.value[corners[k]]);
            if (cornerPositive == positiveSide) {
                continue;
            }
            linkArc(partner, degree, slot[(k + 3) % 4], slot[k]);
        }
    }

    // Walk the arcs. Each crossing lies on exactly two faces and both pair it, so
    // the twelve crossings fall into closed loops; starting each loop at its
    // smallest key and walking towards the smaller partner makes the result
    // independent of the block layout.
    std::array<int, 12> ordered{};
    int orderedCount = 0;
    for (int edge = 0; edge < 12; ++edge) {
        if (present[static_cast<std::size_t>(edge)]) {
            ordered[static_cast<std::size_t>(orderedCount++)] = edge;
        }
    }
    std::sort(ordered.begin(), ordered.begin() + orderedCount,
              [&keys](int a, int b) { return keys[a] < keys[b]; });
    std::array<bool, 12> visited{};
    std::array<std::uint32_t, 12> loop{};
    std::array<int, 12> loopEdges{};
    for (int index = 0; index < orderedCount; ++index) {
        const int first = ordered[static_cast<std::size_t>(index)];
        if (visited[static_cast<std::size_t>(first)]) {
            continue;
        }
        int length = 0;
        int current = first;
        int previous = -1;
        std::vector<int> loopEdgeVec;
        std::vector<std::uint32_t> loopVertVec;
        std::vector<EdgeKey> loopKeyVec;
        do {
            visited[static_cast<std::size_t>(current)] = true;
            loopEdges[static_cast<std::size_t>(length)] = current;
            loopVertVec.push_back(
                vertexFor(keys[current], edgeFanSide(cell, keys[current],
                                                     kCubeEdges[static_cast<std::size_t>(current)].axis)));
            loop[static_cast<std::size_t>(length)] = loopVertVec.back();
            loopEdgeVec.push_back(current);
            loopKeyVec.push_back(keys[current]);
            ++length;
            const int a = partner[static_cast<std::size_t>(current)][0];
            const int b = partner[static_cast<std::size_t>(current)][1];
            int next = -1;
            if (previous < 0) {
                next = a < 0 ? b : (b < 0 ? a : (keys[a] < keys[b] ? a : b));
            } else {
                next = a == previous ? b : a;
            }
            if (next < 0) {
                break; // both partners always exist; guard against a future bug
            }
            previous = current;
            current = next;
        } while (current != first && length < 12);
        ++stats_.crossingLoops;
        if (options_.conflictLocalTriangulation) {
            LoopRecord record;
            record.cell = {cell.x, cell.y, cell.z};
            record.loopEdges = loopEdgeVec;
            record.verts = loopVertVec;
            record.keys = loopKeyVec;
            bool feasible = true;
            record.baseline = baselineChoice(loopEdgeVec, feasible);
            record.chosen = record.baseline;
            record.conflict = !feasible && length > 3;
            if (record.conflict) {
                ++stats_.diagonalInfeasibleLoops;
                ++stats_.conflictLoops;
            }
            storedLoops_.push_back(std::move(record));
            continue;
        }
        if ((options_.forbidSharedFaceDiagonals || options_.strictNoSharedFaceDiagonals) &&
            length > 3) {
            // Complete bounded triangulation search. A loop diagonal joining two
            // crossings of the same cube face lies on a face shared with the
            // neighbouring cell, whose own triangulation can emit the same chord,
            // giving a non-manifold edge (incidence 4); such diagonals are illegal.
            // Interval DP over the cyclic loop: f(i,j) = exists k with edges (i,k),
            // (k,j) legal-or-loop-edges and f(i,k), f(k,j). length <= 12, so O(L^3).
            // Deterministic: smallest feasible k is chosen. Loops with no legal
            // triangulation fall back to the fan from loop[0] (counted), or throw in
            // strict mode with per-loop telemetry.
            const auto legalDiag = [&](int a, int b) {
                return (kEdgeFaceMask[static_cast<std::size_t>(a)] &
                        kEdgeFaceMask[static_cast<std::size_t>(b)]) == 0;
            };
            std::array<std::array<bool, 12>, 12> memo{};
            std::array<std::array<bool, 12>, 12> seen{};
            // ok(i,j): loop edge or legal diagonal between loop nodes i<j
            const auto ok = [&](int i, int j) {
                const int d = j - i;
                if (d <= 1 || d == length - 1) {
                    return true;
                }
                return legalDiag(loopEdges[static_cast<std::size_t>(i)],
                                 loopEdges[static_cast<std::size_t>(j)]);
            };
            std::function<bool(int, int)> feasible = [&](int i, int j) -> bool {
                if (seen[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)]) {
                    return memo[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
                }
                seen[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = true;
                bool result = false;
                if (j - i <= 2) {
                    result = true;
                } else {
                    for (int k = i + 1; k < j; ++k) {
                        if (ok(i, k) && ok(k, j) && feasible(i, k) && feasible(k, j)) {
                            result = true;
                            break;
                        }
                    }
                }
                memo[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = result;
                return result;
            };
            if (!feasible(0, length - 1)) {
                ++stats_.diagonalInfeasibleLoops;
                if (options_.strictNoSharedFaceDiagonals) {
                    std::ostringstream message;
                    message << "strictNoSharedFaceDiagonals: cell (" << cell.x << ',' << cell.y
                            << ',' << cell.z << ") loop length " << length
                            << " has no shared-face-diagonal-free triangulation; edges:";
                    for (int k = 0; k < length; ++k) {
                        message << ' ' << loopEdges[static_cast<std::size_t>(k)];
                    }
                    throw std::runtime_error(message.str());
                }
                ++stats_.sharedFaceFallbacks;
            }
            std::function<void(int, int)> emitDP = [&](int i, int j) {
                if (j - i < 2) {
                    return;
                }
                if (j - i == 2) {
                    emitTriangle(loop[static_cast<std::size_t>(i)],
                                 loop[static_cast<std::size_t>(i + 1)],
                                 loop[static_cast<std::size_t>(j)]);
                    return;
                }
                for (int k = i + 1; k < j; ++k) {
                    if (ok(i, k) && ok(k, j) && feasible(i, k) && feasible(k, j)) {
                        emitTriangle(loop[static_cast<std::size_t>(i)],
                                     loop[static_cast<std::size_t>(k)],
                                     loop[static_cast<std::size_t>(j)]);
                        emitDP(i, k);
                        emitDP(k, j);
                        return;
                    }
                }
                // Unreachable when feasible(0, length-1) holds; keep the fan as a guard.
                for (int k = 1; k + 1 < length; ++k) {
                    emitTriangle(loop[0], loop[static_cast<std::size_t>(k)],
                                 loop[static_cast<std::size_t>(k) + 1]);
                }
            };
            if (feasible(0, length - 1)) {
                emitDP(0, length - 1);
            } else {
                for (int k = 1; k + 1 < length; ++k) {
                    emitTriangle(loop[0], loop[static_cast<std::size_t>(k)],
                                 loop[static_cast<std::size_t>(k) + 1]);
                }
            }
        } else {
            for (int k = 1; k + 1 < length; ++k) {
                emitTriangle(loop[0], loop[static_cast<std::size_t>(k)],
                             loop[static_cast<std::size_t>(k) + 1]);
            }
        }
    }
}

Extractor::ScoredTri Extractor::scoreChoice(const LoopRecord& record,
                                            const TriChoice& choice) const
{
    ScoredTri scored;
    scored.choice = choice;
    const int n = static_cast<int>(record.verts.size());
    std::vector<int> flip(static_cast<std::size_t>(choice.triCount), 0);
    std::vector<double> weight(static_cast<std::size_t>(choice.triCount), 0.0);
    int flipCount = 0;
    double flipWeight = 0.0;
    double nonFlipWeight = 0.0;
    for (int t = 0; t < choice.triCount; ++t) {
        const auto& tri = choice.tris[static_cast<std::size_t>(t)];
        const Vec3& pa = vertices_[record.verts[static_cast<std::size_t>(tri[0])]].position;
        const Vec3& pb = vertices_[record.verts[static_cast<std::size_t>(tri[1])]].position;
        const Vec3& pc = vertices_[record.verts[static_cast<std::size_t>(tri[2])]].position;
        const Vec3 geometric = cross(pb - pa, pc - pa);
        const Vec3 reference = vertices_[record.verts[static_cast<std::size_t>(tri[0])]].normal +
                               vertices_[record.verts[static_cast<std::size_t>(tri[1])]].normal +
                               vertices_[record.verts[static_cast<std::size_t>(tri[2])]].normal;
        if (norm(geometric) <= kDegenerateAreaFactor * voxelSize_ * voxelSize_) {
            ++scored.degenerate;
        }
        const double alignment = dot(geometric, reference);
        flip[static_cast<std::size_t>(t)] = alignment < 0.0 ? 1 : 0;
        const double denom = norm(geometric) * norm(reference);
        weight[static_cast<std::size_t>(t)] = denom > 0.0 ? std::fabs(alignment) / denom : 1.0;
        if (flip[static_cast<std::size_t>(t)]) {
            ++flipCount;
            flipWeight += weight[static_cast<std::size_t>(t)];
        } else {
            nonFlipWeight += weight[static_cast<std::size_t>(t)];
        }
    }
    scored.minorityFlips = std::min(flipCount, choice.triCount - flipCount);
    if (flipCount < choice.triCount - flipCount) {
        scored.minorityWeighted = flipWeight;
    } else if (flipCount > choice.triCount - flipCount) {
        scored.minorityWeighted = nonFlipWeight;
    } else {
        scored.minorityWeighted = std::min(flipWeight, nonFlipWeight);
    }
    std::map<std::pair<int, int>, int> diagFirstTri;
    std::set<std::pair<int, int>> diagonals;
    for (int t = 0; t < choice.triCount; ++t) {
        const auto& tri = choice.tris[static_cast<std::size_t>(t)];
        for (int e = 0; e < 3; ++e) {
            int a = tri[static_cast<std::size_t>(e)];
            int b = tri[static_cast<std::size_t>((e + 1) % 3)];
            if (a > b) std::swap(a, b);
            const bool loopEdge = (b - a == 1) || (a == 0 && b == n - 1);
            if (loopEdge) continue;
            diagonals.insert({a, b});
            const auto found = diagFirstTri.find({a, b});
            if (found == diagFirstTri.end()) {
                diagFirstTri[{a, b}] = t;
            } else if (flip[static_cast<std::size_t>(t)] !=
                       flip[static_cast<std::size_t>(found->second)]) {
                ++scored.signBoundary;
            }
        }
    }
    scored.diagPos.assign(diagonals.begin(), diagonals.end());
    for (const auto& diag : diagonals) {
        const int ea = record.loopEdges[static_cast<std::size_t>(diag.first)];
        const int eb = record.loopEdges[static_cast<std::size_t>(diag.second)];
        if ((kEdgeFaceMask[static_cast<std::size_t>(ea)] &
             kEdgeFaceMask[static_cast<std::size_t>(eb)]) == 0) {
            continue;
        }
        ++scored.sfCount;
        EdgeKey k1 = record.keys[static_cast<std::size_t>(diag.first)];
        EdgeKey k2 = record.keys[static_cast<std::size_t>(diag.second)];
        if (k2 < k1) std::swap(k1, k2);
        scored.sfKeys.push_back({k1, k2});
    }
    return scored;
}

namespace {
bool scoredTupleLess(const Extractor::ScoredTri& a, const Extractor::ScoredTri& b)
{
    if (a.degenerate != b.degenerate) return a.degenerate < b.degenerate;
    if (a.sfCount != b.sfCount) return a.sfCount < b.sfCount;
    if (a.signBoundary != b.signBoundary) return a.signBoundary < b.signBoundary;
    if (a.minorityFlips != b.minorityFlips) return a.minorityFlips < b.minorityFlips;
    if (std::fabs(a.minorityWeighted - b.minorityWeighted) > 1e-12) {
        return a.minorityWeighted < b.minorityWeighted;
    }
    return false;
}

bool scoredLessFull(const Extractor::ScoredTri& a, const Extractor::ScoredTri& b)
{
    if (scoredTupleLess(a, b)) return true;
    if (scoredTupleLess(b, a)) return false;
    if (a.diagPos != b.diagPos) return a.diagPos < b.diagPos;
    return a.choice.tris < b.choice.tris;
}

struct CostTuple {
    int degenerate = 0;
    int sf = 0;
    int signBoundary = 0;
    int minority = 0;
    double weighted = 0.0;
};

bool costLess(const CostTuple& a, const CostTuple& b)
{
    if (a.degenerate != b.degenerate) return a.degenerate < b.degenerate;
    if (a.sf != b.sf) return a.sf < b.sf;
    if (a.signBoundary != b.signBoundary) return a.signBoundary < b.signBoundary;
    if (a.minority != b.minority) return a.minority < b.minority;
    if (std::fabs(a.weighted - b.weighted) > 1e-12) return a.weighted < b.weighted;
    return false;
}
} // namespace

std::vector<Extractor::ScoredTri> Extractor::enumerateTriangulations(
    const LoopRecord& record, bool sfFreeOnly) const
{
    std::vector<ScoredTri> results;
    const int n = static_cast<int>(record.verts.size());
    if (n < 3) return results;
    std::function<std::vector<TriChoice>(int, int)> gen =
        [&](int i, int j) -> std::vector<TriChoice> {
        std::vector<TriChoice> out;
        if (j - i < 2) {
            out.push_back(TriChoice{});
            return out;
        }
        if (j - i == 2) {
            TriChoice choice;
            choice.add(i, i + 1, j);
            out.push_back(choice);
            return out;
        }
        for (int k = i + 1; k < j; ++k) {
            const auto left = gen(i, k);
            const auto right = gen(k, j);
            for (const auto& l : left) {
                for (const auto& r : right) {
                    TriChoice choice;
                    choice.add(i, k, j);
                    for (int t = 0; t < l.triCount; ++t) {
                        const auto& tri = l.tris[static_cast<std::size_t>(t)];
                        choice.add(tri[0], tri[1], tri[2]);
                    }
                    for (int t = 0; t < r.triCount; ++t) {
                        const auto& tri = r.tris[static_cast<std::size_t>(t)];
                        choice.add(tri[0], tri[1], tri[2]);
                    }
                    out.push_back(choice);
                }
            }
        }
        return out;
    };
    for (const auto& choice : gen(0, n - 1)) {
        ScoredTri scored = scoreChoice(record, choice);
        if (sfFreeOnly && scored.sfCount > 0) continue;
        results.push_back(std::move(scored));
    }
    std::sort(results.begin(), results.end(), scoredLessFull);
    return results;
}

Extractor::TriChoice Extractor::baselineChoice(const std::vector<int>& loopEdges,
                                               bool& feasible) const
{
    TriChoice choice;
    const int length = static_cast<int>(loopEdges.size());
    feasible = true;
    if (length < 3) return choice;
    if (length == 3) {
        choice.add(0, 1, 2);
        return choice;
    }
    const auto legalDiag = [&](int a, int b) {
        return (kEdgeFaceMask[static_cast<std::size_t>(a)] &
                kEdgeFaceMask[static_cast<std::size_t>(b)]) == 0;
    };
    std::array<std::array<bool, 12>, 12> memo{};
    std::array<std::array<bool, 12>, 12> seen{};
    const auto ok = [&](int i, int j) {
        const int d = j - i;
        if (d <= 1 || d == length - 1) return true;
        return legalDiag(loopEdges[static_cast<std::size_t>(i)],
                         loopEdges[static_cast<std::size_t>(j)]);
    };
    std::function<bool(int, int)> feas = [&](int i, int j) -> bool {
        if (seen[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)]) {
            return memo[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
        }
        seen[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = true;
        bool result = false;
        if (j - i <= 2) {
            result = true;
        } else {
            for (int k = i + 1; k < j; ++k) {
                if (ok(i, k) && ok(k, j) && feas(i, k) && feas(k, j)) {
                    result = true;
                    break;
                }
            }
        }
        memo[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = result;
        return result;
    };
    feasible = feas(0, length - 1);
    if (feasible) {
        std::function<void(int, int)> collect = [&](int i, int j) {
            if (j - i < 2) return;
            if (j - i == 2) {
                choice.add(i, i + 1, j);
                return;
            }
            for (int k = i + 1; k < j; ++k) {
                if (ok(i, k) && ok(k, j) && feas(i, k) && feas(k, j)) {
                    choice.add(i, k, j);
                    collect(i, k);
                    collect(k, j);
                    return;
                }
            }
            for (int k = 1; k + 1 < length; ++k) choice.add(0, k, k + 1);
        };
        collect(0, length - 1);
        return choice;
    }
    for (int k = 1; k + 1 < length; ++k) choice.add(0, k, k + 1);
    return choice;
}

std::size_t Extractor::changedTriangleCount(const LoopRecord& record, const TriChoice& chosen,
                                            const TriChoice& baseline)
{
    std::set<std::array<std::uint32_t, 3>> base;
    for (int t = 0; t < baseline.triCount; ++t) {
        std::array<std::uint32_t, 3> tri;
        for (int e = 0; e < 3; ++e) {
            tri[static_cast<std::size_t>(e)] =
                record.verts[static_cast<std::size_t>(baseline.tris[static_cast<std::size_t>(t)][static_cast<std::size_t>(e)])];
        }
        std::sort(tri.begin(), tri.end());
        base.insert(tri);
    }
    std::size_t changed = 0;
    for (int t = 0; t < chosen.triCount; ++t) {
        std::array<std::uint32_t, 3> tri;
        for (int e = 0; e < 3; ++e) {
            tri[static_cast<std::size_t>(e)] =
                record.verts[static_cast<std::size_t>(chosen.tris[static_cast<std::size_t>(t)][static_cast<std::size_t>(e)])];
        }
        std::sort(tri.begin(), tri.end());
        if (!base.count(tri)) ++changed;
    }
    return changed;
}

bool Extractor::triangleFlip(const LoopRecord& record,
                             const std::array<int, 3>& tri) const
{
    const Vec3& pa = vertices_[record.verts[static_cast<std::size_t>(tri[0])]].position;
    const Vec3& pb = vertices_[record.verts[static_cast<std::size_t>(tri[1])]].position;
    const Vec3& pc = vertices_[record.verts[static_cast<std::size_t>(tri[2])]].position;
    const Vec3 geometric = cross(pb - pa, pc - pa);
    const Vec3 reference = vertices_[record.verts[static_cast<std::size_t>(tri[0])]].normal +
                           vertices_[record.verts[static_cast<std::size_t>(tri[1])]].normal +
                           vertices_[record.verts[static_cast<std::size_t>(tri[2])]].normal;
    return dot(geometric, reference) < 0.0;
}

int Extractor::incidentMisorientedCount(int recordIdx, const TriChoice& choice,
                                        const LoopEdgeOwnerMap& owners) const
{
    const LoopRecord& record = storedLoops_[static_cast<std::size_t>(recordIdx)];
    const int n = static_cast<int>(record.verts.size());
    int mis = scoreChoice(record, choice).signBoundary;
    const auto findIncident = [&choice](int a, int b) {
        for (int t = 0; t < choice.triCount; ++t) {
            const auto& tri = choice.tris[static_cast<std::size_t>(t)];
            bool hasA = false, hasB = false;
            for (int e = 0; e < 3; ++e) {
                hasA = hasA || tri[static_cast<std::size_t>(e)] == a;
                hasB = hasB || tri[static_cast<std::size_t>(e)] == b;
            }
            if (hasA && hasB) return t;
        }
        return -1;
    };
    for (int i = 0; i < n; ++i) {
        const int a = i;
        const int b = (i + 1) % n;
        const int t = findIncident(a, b);
        if (t < 0) continue;
        EdgeKey k1 = record.keys[static_cast<std::size_t>(a)];
        EdgeKey k2 = record.keys[static_cast<std::size_t>(b)];
        if (k2 < k1) std::swap(k1, k2);
        const auto found = owners.find({k1, k2});
        if (found == owners.end()) continue;
        const LoopEdgeOwner* other = nullptr;
        for (const auto& owner : found->second) {
            if (owner.recordIdx != recordIdx) { other = &owner; break; }
        }
        if (!other) continue;
        const LoopRecord& neighbour = storedLoops_[static_cast<std::size_t>(other->recordIdx)];
        const std::uint32_t va = record.verts[static_cast<std::size_t>(a)];
        const std::uint32_t vb = record.verts[static_cast<std::size_t>(b)];
        const std::uint32_t na = neighbour.verts[static_cast<std::size_t>(other->posA)];
        const std::uint32_t nb = neighbour.verts[static_cast<std::size_t>(other->posB)];
        if (!((va == na && vb == nb) || (va == nb && vb == na))) continue; // split fans: no shared mesh edge
        bool neighbourFound = false;
        bool neighbourFlip = false;
        for (int t2 = 0; t2 < neighbour.chosen.triCount; ++t2) {
            const auto& tri = neighbour.chosen.tris[static_cast<std::size_t>(t2)];
            bool hasA = false, hasB = false;
            for (int e = 0; e < 3; ++e) {
                hasA = hasA || tri[static_cast<std::size_t>(e)] == other->posA;
                hasB = hasB || tri[static_cast<std::size_t>(e)] == other->posB;
            }
            if (hasA && hasB) {
                neighbourFound = true;
                neighbourFlip = triangleFlip(neighbour, tri);
                break;
            }
        }
        if (!neighbourFound) continue;
        const bool candFlip = triangleFlip(record, choice.tris[static_cast<std::size_t>(t)]);
        const std::uint32_t candFrom = candFlip ? vb : va;
        const std::uint32_t candTo = candFlip ? va : vb;
        const std::uint32_t neighFrom = neighbourFlip ? nb : na;
        const std::uint32_t neighTo = neighbourFlip ? na : nb;
        if (candFrom == neighFrom && candTo == neighTo) ++mis;
    }
    return mis;
}

void Extractor::resolveStoredLoops()
{
    // Feasible loops: preserve the guarded DP triangulation unless a strictly
    // better (degenerate, shared-face, sign-boundary, minority) shared-face-free
    // triangulation exists.
    std::map<int, std::vector<ScoredTri>> refinementDomains;
    for (int ri = 0; ri < static_cast<int>(storedLoops_.size()); ++ri) {
        LoopRecord& record = storedLoops_[static_cast<std::size_t>(ri)];
        if (record.conflict || record.verts.size() <= 3) continue;
        const ScoredTri baseScore = scoreChoice(record, record.baseline);
        if (baseScore.degenerate == 0 && baseScore.signBoundary == 0 &&
            baseScore.sfCount == 0) {
            continue;
        }
        auto domain = enumerateTriangulations(record, true);
        if (domain.empty()) continue;
        if (scoredTupleLess(domain.front(), baseScore)) {
            record.chosen = domain.front().choice;
        }
        refinementDomains[ri] = std::move(domain);
    }

    // Conflict loops: enumerate every triangulation, cluster loops that can
    // contend for a shared-face diagonal, and solve each cluster jointly.
    std::vector<int> conflictIdx;
    for (int i = 0; i < static_cast<int>(storedLoops_.size()); ++i) {
        if (storedLoops_[static_cast<std::size_t>(i)].conflict) conflictIdx.push_back(i);
    }
    std::map<int, std::vector<ScoredTri>>& domains = refinementDomains;
    if (!conflictIdx.empty()) {
    std::map<int, std::set<std::pair<EdgeKey, EdgeKey>>> allSfKeys;
    for (int idx : conflictIdx) {
        auto domain = enumerateTriangulations(storedLoops_[static_cast<std::size_t>(idx)], false);
        std::set<std::pair<EdgeKey, EdgeKey>> keys;
        for (const auto& scored : domain) {
            keys.insert(scored.sfKeys.begin(), scored.sfKeys.end());
        }
        allSfKeys[idx] = keys;
        domains[idx] = std::move(domain);
    }
    std::map<int, int> parent;
    for (int idx : conflictIdx) parent[idx] = idx;
    std::function<int(int)> findRoot = [&](int x) {
        int root = x;
        while (parent[root] != root) root = parent[root];
        while (parent[x] != x) {
            const int next = parent[x];
            parent[x] = root;
            x = next;
        }
        return root;
    };
    for (std::size_t a = 0; a < conflictIdx.size(); ++a) {
        for (std::size_t b = a + 1; b < conflictIdx.size(); ++b) {
            const int ia = conflictIdx[a];
            const int ib = conflictIdx[b];
            bool share = false;
            for (const auto& key : allSfKeys[ia]) {
                if (allSfKeys[ib].count(key)) { share = true; break; }
            }
            if (!share) continue;
            const int ra = findRoot(ia);
            const int rb = findRoot(ib);
            if (ra != rb) parent[rb] = ra;
        }
    }
    std::map<int, std::vector<int>> clusters;
    std::vector<int> clusterOrder;
    for (int idx : conflictIdx) {
        const int root = findRoot(idx);
        if (!clusters.count(root)) clusterOrder.push_back(root);
        clusters[root].push_back(idx);
    }
    const auto describeRecord = [](const LoopRecord& record) {
        std::ostringstream message;
        message << "cell (" << record.cell[0] << ',' << record.cell[1] << ',' << record.cell[2]
                << ") len=" << record.loopEdges.size() << " cubeEdges:";
        for (int edge : record.loopEdges) message << ' ' << edge;
        message << " keys:";
        for (const auto& key : record.keys) {
            message << " (" << key.x << ',' << key.y << ',' << key.z << ',' << static_cast<int>(key.axis) << ')';
        }
        return message.str();
    };
    std::size_t clusterOrdinal = 0;
    for (int root : clusterOrder) {
        const auto& members = clusters[root];
        ++clusterOrdinal;
        ++stats_.conflictClusters;
        stats_.conflictMaxClusterLoops =
            std::max(stats_.conflictMaxClusterLoops, members.size());
        std::set<std::pair<EdgeKey, EdgeKey>> used;
        std::vector<TriChoice> current(members.size());
        CostTuple partial;
        CostTuple best;
        bool haveBest = false;
        bool budgetExceeded = false;
        std::vector<TriChoice> bestChoices;
        std::function<void(std::size_t)> dfs = [&](std::size_t pos) {
            if (budgetExceeded) return;
            ++stats_.conflictSearchNodes;
            if (stats_.conflictSearchNodes > options_.conflictSearchBudget) {
                budgetExceeded = true;
                return;
            }
            if (haveBest && !costLess(partial, best)) return;
            if (pos == members.size()) {
                best = partial;
                bestChoices = current;
                haveBest = true;
                return;
            }
            const int idx = members[pos];
            for (const auto& cand : domains[idx]) {
                bool bad = false;
                for (const auto& key : cand.sfKeys) {
                    if (used.count(key)) { bad = true; break; }
                }
                if (bad) continue;
                for (const auto& key : cand.sfKeys) used.insert(key);
                const CostTuple saved = partial;
                partial.degenerate += cand.degenerate;
                partial.sf += cand.sfCount;
                partial.signBoundary += cand.signBoundary;
                partial.minority += cand.minorityFlips;
                partial.weighted += cand.minorityWeighted;
                current[pos] = cand.choice;
                dfs(pos + 1);
                partial = saved;
                for (const auto& key : cand.sfKeys) used.erase(key);
                if (budgetExceeded) return;
            }
        };
        dfs(0);
        if (budgetExceeded || !haveBest) {
            std::ostringstream message;
            message << "w53 conflict-local: unresolved cluster " << clusterOrdinal
                    << " loops=" << members.size()
                    << (budgetExceeded ? " reason=search-budget-exceeded" : " reason=no-joint-assignment")
                    << " budget=" << options_.conflictSearchBudget
                    << " nodes=" << stats_.conflictSearchNodes << "; ";
            for (int idx : members) {
                message << describeRecord(storedLoops_[static_cast<std::size_t>(idx)]) << "; ";
            }
            message << "contested shared-face diagonals:";
            std::map<std::pair<EdgeKey, EdgeKey>, int> keyCounts;
            for (int idx : members) {
                for (const auto& key : allSfKeys[idx]) ++keyCounts[key];
            }
            for (const auto& entry : keyCounts) {
                if (entry.second < 2) continue;
                const auto& k1 = entry.first.first;
                const auto& k2 = entry.first.second;
                message << " (" << k1.x << ',' << k1.y << ',' << k1.z << ',' << static_cast<int>(k1.axis)
                        << ")-(" << k2.x << ',' << k2.y << ',' << k2.z << ',' << static_cast<int>(k2.axis) << ')';
            }
            throw std::runtime_error(message.str());
        }
        stats_.conflictSharedFaceDiagonals += static_cast<std::size_t>(best.sf);
        for (std::size_t m = 0; m < members.size(); ++m) {
            LoopRecord& record = storedLoops_[static_cast<std::size_t>(members[m])];
            record.chosen = bestChoices[m];
            ++stats_.conflictResolvedLoops;
        }
    }
    } // if (!conflictIdx.empty())

    // Neighbour-aware refinement (changed-candidate loops only): re-choose
    // each loop's triangulation minimising misoriented edges incident to the
    // loop (internal sign-boundaries plus shared loop edges against the
    // neighbours' current choices), subject to the conflict loops' joint
    // shared-face-diagonal exclusivity. Deterministic canonical order,
    // at most four passes, stops when a pass changes nothing. Preserved
    // loops are never touched.
    {
        LoopEdgeOwnerMap owners;
        for (int ri = 0; ri < static_cast<int>(storedLoops_.size()); ++ri) {
            const LoopRecord& record = storedLoops_[static_cast<std::size_t>(ri)];
            const int n = static_cast<int>(record.verts.size());
            for (int i = 0; i < n; ++i) {
                const int a = i;
                const int b = (i + 1) % n;
                EdgeKey k1 = record.keys[static_cast<std::size_t>(a)];
                EdgeKey k2 = record.keys[static_cast<std::size_t>(b)];
                if (k2 < k1) std::swap(k1, k2);
                owners[{k1, k2}].push_back({ri, a, b});
            }
        }
        struct RefineCost {
            int degenerate = 0;
            int sf = 0;
            int incidentMis = 0;
            int signBoundary = 0;
            int minority = 0;
            double weighted = 0.0;
            std::vector<std::pair<int, int>> diagPos;
        };
        const auto refineLess = [](const RefineCost& a, const RefineCost& b) {
            if (a.degenerate != b.degenerate) return a.degenerate < b.degenerate;
            if (a.sf != b.sf) return a.sf < b.sf;
            if (a.incidentMis != b.incidentMis) return a.incidentMis < b.incidentMis;
            if (a.signBoundary != b.signBoundary) return a.signBoundary < b.signBoundary;
            if (a.minority != b.minority) return a.minority < b.minority;
            if (std::fabs(a.weighted - b.weighted) > 1e-12) return a.weighted < b.weighted;
            return a.diagPos < b.diagPos;
        };
        std::vector<int> refineIdx;
        for (const auto& entry : refinementDomains) refineIdx.push_back(entry.first);
        for (int pass = 0; pass < 4; ++pass) {
            bool anyChange = false;
            for (int ri : refineIdx) {
                LoopRecord& record = storedLoops_[static_cast<std::size_t>(ri)];
                std::set<std::pair<EdgeKey, EdgeKey>> otherSf;
                if (record.conflict) {
                    for (int oi = 0; oi < static_cast<int>(storedLoops_.size()); ++oi) {
                        if (oi == ri || !storedLoops_[static_cast<std::size_t>(oi)].conflict) continue;
                        const auto otherScore = scoreChoice(
                            storedLoops_[static_cast<std::size_t>(oi)],
                            storedLoops_[static_cast<std::size_t>(oi)].chosen);
                        otherSf.insert(otherScore.sfKeys.begin(), otherScore.sfKeys.end());
                    }
                }
                const auto makeCost = [&](const ScoredTri& scored) {
                    RefineCost cost;
                    cost.degenerate = scored.degenerate;
                    cost.sf = scored.sfCount;
                    cost.incidentMis = incidentMisorientedCount(ri, scored.choice, owners);
                    cost.signBoundary = scored.signBoundary;
                    cost.minority = scored.minorityFlips;
                    cost.weighted = scored.minorityWeighted;
                    cost.diagPos = scored.diagPos;
                    return cost;
                };
                const ScoredTri currentScore = scoreChoice(record, record.chosen);
                const RefineCost currentCost = makeCost(currentScore);
                bool haveBest = false;
                RefineCost bestCost;
                TriChoice bestChoice;
                for (const auto& cand : refinementDomains[ri]) {
                    bool bad = false;
                    for (const auto& key : cand.sfKeys) {
                        if (otherSf.count(key)) { bad = true; break; }
                    }
                    if (bad) continue;
                    const RefineCost cost = makeCost(cand);
                    if (!haveBest || refineLess(cost, bestCost)) {
                        bestCost = cost;
                        bestChoice = cand.choice;
                        haveBest = true;
                    }
                }
                if (!haveBest) continue;
                if (refineLess(bestCost, currentCost) &&
                    changedTriangleCount(record, bestChoice, record.chosen) > 0) {
                    record.chosen = bestChoice;
                    anyChange = true;
                }
            }
            if (!anyChange) break;
        }
        // Changed-triangle accounting against the guarded baseline, after
        // all choices are final.
        for (const auto& record : storedLoops_) {
            const std::size_t changed =
                changedTriangleCount(record, record.chosen, record.baseline);
            stats_.conflictChangedTriangles += changed;
            if (changed > 0) {
                ++stats_.conflictChangedLoops;
                if (!record.conflict) ++stats_.conflictWindingLoops;
            }
        }
    }
}

void Extractor::emitStoredLoops()
{
    for (const auto& record : storedLoops_) {
        for (int t = 0; t < record.chosen.triCount; ++t) {
            const auto& tri = record.chosen.tris[static_cast<std::size_t>(t)];
            emitTriangle(record.verts[static_cast<std::size_t>(tri[0])],
                         record.verts[static_cast<std::size_t>(tri[1])],
                         record.verts[static_cast<std::size_t>(tri[2])]);
        }
    }
}

Mesh Extractor::run()
{
    const auto start = std::chrono::steady_clock::now();
    Mesh mesh;
    if (field_.blocks.empty() || field_.blockSize == 0 || !(field_.voxelSize > 0.0)) {
        return mesh;
    }
    stats_.blocks = field_.blocks.size();

    // Pass one: visit the cells owned by each block in key order and keep the ones
    // that are fully supported and bracket the iso level.
    std::vector<CellRecord> cells;
    for (const auto& block : field_.blocks) {
        const std::int64_t baseX = block.key.x * blockSize_;
        const std::int64_t baseY = block.key.y * blockSize_;
        const std::int64_t baseZ = block.key.z * blockSize_;
        for (std::uint32_t localZ = 0; localZ < field_.blockSize; ++localZ) {
            for (std::uint32_t localY = 0; localY < field_.blockSize; ++localY) {
                for (std::uint32_t localX = 0; localX < field_.blockSize; ++localX) {
                    CellRecord cell;
                    cell.x = baseX + localX;
                    cell.y = baseY + localY;
                    cell.z = baseZ + localZ;
                    ++stats_.cellsVisited;
                    bool supported = true;
                    bool anyInside = false;
                    bool anyOutside = false;
                    for (int corner = 0; corner < 8; ++corner) {
                        const Sample sample =
                            sampleVoxel(cell.x + kCornerX[corner], cell.y + kCornerY[corner],
                                        cell.z + kCornerZ[corner]);
                        if (!sample.supported) {
                            supported = false;
                            break;
                        }
                        cell.value[corner] = sample.value;
                        if (inside(sample.value)) {
                            anyInside = true;
                        } else {
                            anyOutside = true;
                        }
                    }
                    if (!supported) {
                        ++stats_.cellsUnsupported;
                        continue;
                    }
                    if (!anyInside || !anyOutside) {
                        continue;
                    }
                    cells.push_back(cell);
                    extractedCells_.insert({cell.x, cell.y, cell.z});
                }
            }
        }
    }

    // Pass two in a canonical cell order so that neither the vertex nor the
    // triangle order depends on the block layout.
    std::sort(cells.begin(), cells.end(), [](const CellRecord& a, const CellRecord& b) {
        if (a.x != b.x) {
            return a.x < b.x;
        }
        if (a.y != b.y) {
            return a.y < b.y;
        }
        return a.z < b.z;
    });
    for (const auto& cell : cells) {
        ++stats_.cellsExtracted;
        extractCell(cell);
    }
    if (options_.conflictLocalTriangulation) {
        resolveStoredLoops();
        emitStoredLoops();
    }

    // Sort/reduce/remap: vertices were created in cell order, so rebuild them in
    // canonical edge-key order and remap the triangle indices.
    std::vector<std::uint32_t> rank(vertices_.size());
    std::uint32_t next = 0;
    for (const auto& entry : vertexIds_) {
        rank[entry.second] = next++;
    }
    std::vector<MeshVertex> sorted(vertices_.size());
    for (std::size_t index = 0; index < vertices_.size(); ++index) {
        sorted[rank[index]] = vertices_[index];
    }
    for (auto& triangle : triangles_) {
        for (auto& index : triangle) {
            index = rank[index];
        }
    }

    mesh.vertices = std::move(sorted);
    mesh.triangles = std::move(triangles_);
    stats_.seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    mesh.stats = stats_;
    return mesh;
}

} // namespace

double faceSaddleValue(double f0, double f1, double f2, double f3)
{
    // Value of the bilinear interpolant at its stationary point, for corners in
    // cyclic order (Nielson and Hamann 1991). The denominator vanishes when the
    // stationary point runs off the face, where the decider is undefined; fall back
    // to the face mean, which keeps the choice deterministic.
    const double denominator = f0 + f2 - f1 - f3;
    if (denominator == 0.0) {
        return 0.25 * (f0 + f1 + f2 + f3);
    }
    return (f0 * f2 - f1 * f3) / denominator;
}

Mesh extractSurface(const FusionResult& field, const MarchingCubesOptions& options)
{
    if (!std::isfinite(options.iso)) {
        throw std::invalid_argument("iso must be finite.");
    }
    if (options.minFreeCount < 1) {
        throw std::invalid_argument("minFreeCount must be at least 1.");
    }
    if (options.splitDiagonalEdgeFans &&
        (!(options.diagonalFanOffset > 0.0) || options.diagonalFanOffset > 0.25)) {
        throw std::invalid_argument(
            "diagonalFanOffset must be in (0, 0.25] when splitDiagonalEdgeFans is on.");
    }
    if (options.conflictLocalTriangulation && options.strictNoSharedFaceDiagonals) {
        throw std::invalid_argument(
            "conflictLocalTriangulation and strictNoSharedFaceDiagonals are mutually exclusive.");
    }
    Extractor extractor(field, options);
    return extractor.run();
}

} // namespace arcmesh
