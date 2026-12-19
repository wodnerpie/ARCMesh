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

// Compact cell coordinate (pass-1 store). The eight sample values are
// recomputed in pass 2 from the field, exactly as pass 1 sampled them.
struct CellCoord {
    std::int64_t x = 0;
    std::int64_t y = 0;
    std::int64_t z = 0;
    bool operator<(const CellCoord& o) const
    {
        if (x != o.x) return x < o.x;
        if (y != o.y) return y < o.y;
        return z < o.z;
    }
    bool operator==(const CellCoord& o) const { return x == o.x && y == o.y && z == o.z; }
};

struct Sample {
    float value = 0.0f;
    float weight = 0.0f;
    bool supported = false;
};

// One crossing loop of a cell, in stack storage (no heap per loop).
struct LoopGeom {
    int len = 0;
    std::array<int, 12> edges{};
    std::array<EdgeKey, 12> keys{};
};

struct TriChoice {
    std::array<std::array<int, 3>, 10> tris{};
    int triCount = 0;
    void add(int a, int b, int c) { tris[static_cast<std::size_t>(triCount++)] = {a, b, c}; }
};

struct ScoreInfo {
    int degenerate = 0;
    int sfCount = 0;
    int signBoundary = 0;
    int minorityFlips = 0;
    double minorityWeighted = 0.0;
    std::array<std::uint8_t, 9> diag{}; // packed (a<<4)|b, sorted
    int diagCount = 0;
};

// Compact domain candidate: fixed-size, no heap vectors (the baseline
// ScoredTri carries two std::vector allocations per candidate).
struct CompactCand {
    std::array<std::array<std::uint8_t, 3>, 10> tris{};
    std::uint8_t triCount = 0;
    ScoreInfo score{};
};

// Conflict-local stream over the sparse block grid. Perfect loops are
// emitted in cell order during pass 2; only imperfect-feasible and
// conflict loops are retained (DeferredLoop below), with placeholder
// triangle slots already reserved in triangles_ so the final triangle
// order is byte-identical to the deferred-emission baseline.
class Extractor {
public:
    Extractor(const FusionResult& field, const MarchingCubesOptions& options)
        : field_(field), options_(options), blockSize_(static_cast<std::int64_t>(field.blockSize)),
          voxelSize_(field.voxelSize)
    {
    }

    [[nodiscard]] Mesh run();

private:
    struct FanSide {
        int side = 0;
        bool split = false;
    };
    struct DeferredLoop {
        std::array<std::int64_t, 3> cell{};
        std::uint64_t packedEdges = 0; // 4 bits per loop position
        std::uint8_t len = 0;
        bool conflict = false;
        std::uint32_t vertOff = 0;
        std::uint32_t triOff = 0;
        std::uint8_t triCount = 0;
        TriChoice chosen{};
        bool hasDomain = false;
        std::vector<CompactCand> domain;
        struct NCache {
            std::uint8_t kind = 0; // 0 unknown, 1 none, 2 deferred neighbour, 3 perfect neighbour
            std::uint8_t vertMatch = 0;
            std::uint8_t perfectFlip = 0;
            std::uint8_t hasPerfectFlip = 0;
            std::int32_t idx = -1;
            std::uint8_t posA = 0;
            std::uint8_t posB = 0;
            std::uint32_t na = 0;
            std::uint32_t nb = 0;
        };
        std::array<NCache, 12> ncache{};
    };
    struct CostTuple {
        int degenerate = 0;
        int sf = 0;
        int signBoundary = 0;
        int minority = 0;
        double weighted = 0.0;
    };

    [[nodiscard]] Sample sampleVoxel(std::int64_t vx, std::int64_t vy, std::int64_t vz) const;
    [[nodiscard]] Vec3 gradientAt(std::int64_t vx, std::int64_t vy, std::int64_t vz) const;
    [[nodiscard]] bool inside(float value) const
    {
        return static_cast<double>(value) <= options_.iso;
    }
    [[nodiscard]] bool cellValues(const CellCoord& cell, std::array<float, 8>& values) const;
    [[nodiscard]] static EdgeKey keyForEdge(const CellCoord& cell, int edge)
    {
        const int lower = kCubeEdges[static_cast<std::size_t>(edge)].lower;
        return {cell.x + kCornerX[lower], cell.y + kCornerY[lower], cell.z + kCornerZ[lower],
                kCubeEdges[static_cast<std::size_t>(edge)].axis};
    }
    void buildLoops(const CellCoord& cell, const std::array<float, 8>& values,
                    std::array<LoopGeom, 12>& out, int& outCount, bool countAmbiguous);
    void extractCell(const CellCoord& cell);
    void linkArc(std::array<std::array<std::int8_t, 2>, 12>& partner, std::array<int, 12>& degree,
                 int first, int second);
    [[nodiscard]] FanSide edgeFanSide(const CellCoord& cell, const EdgeKey& key, int axis) const;
    [[nodiscard]] std::uint32_t vertexFor(const EdgeKey& key, FanSide fan);
    void emitTriangle(std::uint32_t a, std::uint32_t b, std::uint32_t c);
    void emitSlot(std::size_t slot, std::uint32_t a, std::uint32_t b, std::uint32_t c);

    [[nodiscard]] TriChoice baselineChoice(const int* edges, int len, bool& feasible) const;
    void collectBaseline(int i, int j, const int* edges, int len, TriChoice& choice) const;
    [[nodiscard]] ScoreInfo scoreCore(const std::uint32_t* verts, int len, const int* edges,
                                      const std::uint8_t tris[][3], int triCount) const;
    [[nodiscard]] bool triFlip(const std::uint32_t* verts, const int triPos[3]) const;
    [[nodiscard]] std::vector<CompactCand> enumerateDomain(const std::uint32_t* verts, int len,
                                                           const int* edges, bool sfFreeOnly) const;
    [[nodiscard]] std::vector<CompactCand> reduceSearchDomain(
        const DeferredLoop& record, const int* edges,
        const std::vector<CompactCand>& domain) const;
    void deferLoop(const CellCoord& cell, const LoopGeom& loop, const std::uint32_t* verts,
                   const TriChoice& baseline, bool conflict);
    static void unpackEdges(const DeferredLoop& d, int* edges);
    [[nodiscard]] static std::uint64_t packEdges(const int* edges, int len);
    void keysFor(const std::array<std::int64_t, 3>& cell, const int* edges, int len,
                 EdgeKey* keys) const;
    int collectSfKeys(const std::array<std::int64_t, 3>& cell, const int* edges, int len,
                      const ScoreInfo& score,
                      std::pair<EdgeKey, EdgeKey>* out) const;
    int collectSfKeysChoice(const DeferredLoop& d, const TriChoice& choice,
                            std::pair<EdgeKey, EdgeKey>* out) const;
    [[nodiscard]] std::size_t changedCount(const std::uint32_t* verts, const TriChoice& chosen,
                                           const TriChoice& baseline) const;
    void resolveDeferred();
    void fillDeferredSlots();
    [[nodiscard]] int incidentMisoriented(int ri, const ScoreInfo& selfScore,
                                          const std::uint8_t tris[][3], int triCount);
    const DeferredLoop::NCache& ensureNeighbour(int ri, int pos);

    const FusionResult& field_;
    MarchingCubesOptions options_;
    std::int64_t blockSize_ = 1;
    double voxelSize_ = 1.0;
    MeshStats stats_;
    std::map<std::pair<EdgeKey, std::uint8_t>, std::uint32_t> vertexIds_;
    // Populated ONLY when splitDiagonalEdgeFans is on (the only reader is
    // edgeFanSide, which returns early otherwise). Membership for neighbour
    // recomputation uses the sorted cells_ vector instead.
    std::set<std::array<std::int64_t, 3>> extractedCells_;
    std::vector<CellCoord> cells_;
    std::vector<DeferredLoop> deferred_;
    std::vector<std::uint32_t> deferredVerts_;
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

bool Extractor::cellValues(const CellCoord& cell, std::array<float, 8>& values) const
{
    for (int corner = 0; corner < 8; ++corner) {
        const Sample sample = sampleVoxel(cell.x + kCornerX[corner], cell.y + kCornerY[corner],
                                          cell.z + kCornerZ[corner]);
        if (!sample.supported) {
            return false;
        }
        values[static_cast<std::size_t>(corner)] = sample.value;
    }
    return true;
}

Extractor::FanSide Extractor::edgeFanSide(const CellCoord& cell, const EdgeKey& key,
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
    const std::int64_t step[3] = {key.axis == 0 ? 1 : 0, key.axis == 1 ? 1 : 0,
                                  key.axis == 2 ? 1 : 0};
    const Sample lower = sampleVoxel(key.x, key.y, key.z);
    const Sample upper = sampleVoxel(key.x + step[0], key.y + step[1], key.z + step[2]);
    const double a0 = static_cast<double>(lower.value) - options_.iso;
    const double a1 = static_cast<double>(upper.value) - options_.iso;
    const double denominator = a0 - a1;
    double tField = denominator != 0.0 ? a0 / denominator : 0.5;
    tField = std::clamp(tField, 0.0, 1.0);
    double tVertex = tField;
    if (fan.split) {
        const double delta = std::clamp(options_.diagonalFanOffset, 1e-6, 0.25);
        double lowerT = std::max(0.0, tField - 0.5 * delta);
        double upperT = std::min(1.0, tField + 0.5 * delta);
        if (upperT - lowerT < 0.5 * delta) {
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

void Extractor::emitSlot(std::size_t slot, std::uint32_t a, std::uint32_t b, std::uint32_t c)
{
    const Vec3& pa = vertices_[a].position;
    const Vec3& pb = vertices_[b].position;
    const Vec3& pc = vertices_[c].position;
    Vec3 geometric = cross(pb - pa, pc - pa);
    const Vec3 reference =
        vertices_[a].normal + vertices_[b].normal + vertices_[c].normal;
    if (dot(geometric, reference) < 0.0) {
        std::swap(b, c);
        geometric = -geometric;
    }
    if (norm(geometric) <= kDegenerateAreaFactor * voxelSize_ * voxelSize_) {
        ++stats_.degenerateTriangles;
    }
    triangles_[slot] = {a, b, c};
}

void Extractor::linkArc(std::array<std::array<std::int8_t, 2>, 12>& partner,
                        std::array<int, 12>& degree, int first, int second)
{
    partner[static_cast<std::size_t>(first)][static_cast<std::size_t>(degree[first]++)] =
        static_cast<std::int8_t>(second);
    partner[static_cast<std::size_t>(second)][static_cast<std::size_t>(degree[second]++)] =
        static_cast<std::int8_t>(first);
}

void Extractor::buildLoops(const CellCoord& cell, const std::array<float, 8>& values,
                           std::array<LoopGeom, 12>& out, int& outCount, bool countAmbiguous)
{
    outCount = 0;
    std::array<bool, 8> positive{};
    for (int corner = 0; corner < 8; ++corner) {
        positive[corner] = !inside(values[static_cast<std::size_t>(corner)]);
    }
    std::array<bool, 12> present{};
    std::array<EdgeKey, 12> keys{};
    int crossingCount = 0;
    for (int edge = 0; edge < 12; ++edge) {
        if (positive[kCubeEdges[edge].lower] == positive[kCubeEdges[edge].upper]) {
            continue;
        }
        present[static_cast<std::size_t>(edge)] = true;
        keys[static_cast<std::size_t>(edge)] = keyForEdge(cell, edge);
        ++crossingCount;
    }
    if (crossingCount == 0) {
        return;
    }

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
        if (countAmbiguous) {
            ++stats_.ambiguousFaces;
        }
        bool positiveSide = false;
        if (options_.asymptoticDecider) {
            const double saddle =
                faceSaddleValue(values[corners[0]], values[corners[1]],
                                values[corners[2]], values[corners[3]]);
            positiveSide = saddle - options_.iso >= 0.0;
        } else {
            positiveSide = std::fabs(static_cast<double>(values[corners[0]])) +
                               std::fabs(static_cast<double>(values[corners[2]])) >=
                           std::fabs(static_cast<double>(values[corners[1]])) +
                               std::fabs(static_cast<double>(values[corners[3]]));
        }
        for (int k = 0; k < 4; ++k) {
            const bool cornerPositive = !inside(values[corners[k]]);
            if (cornerPositive == positiveSide) {
                continue;
            }
            linkArc(partner, degree, slot[(k + 3) % 4], slot[k]);
        }
    }

    std::array<int, 12> ordered{};
    int orderedCount = 0;
    for (int edge = 0; edge < 12; ++edge) {
        if (present[static_cast<std::size_t>(edge)]) {
            ordered[static_cast<std::size_t>(orderedCount++)] = edge;
        }
    }
    std::sort(ordered.begin(), ordered.begin() + orderedCount,
              [&keys](int a, int b) { return keys[static_cast<std::size_t>(a)] < keys[static_cast<std::size_t>(b)]; });
    std::array<bool, 12> visited{};
    for (int index = 0; index < orderedCount; ++index) {
        const int first = ordered[static_cast<std::size_t>(index)];
        if (visited[static_cast<std::size_t>(first)]) {
            continue;
        }
        LoopGeom loop;
        int length = 0;
        int current = first;
        int previous = -1;
        do {
            visited[static_cast<std::size_t>(current)] = true;
            loop.edges[static_cast<std::size_t>(length)] = current;
            loop.keys[static_cast<std::size_t>(length)] = keys[static_cast<std::size_t>(current)];
            ++length;
            const int a = partner[static_cast<std::size_t>(current)][0];
            const int b = partner[static_cast<std::size_t>(current)][1];
            int next = -1;
            if (previous < 0) {
                next = a < 0 ? b : (b < 0 ? a : (keys[static_cast<std::size_t>(a)] < keys[static_cast<std::size_t>(b)] ? a : b));
            } else {
                next = a == previous ? b : a;
            }
            if (next < 0) {
                break;
            }
            previous = current;
            current = next;
        } while (current != first && length < 12);
        loop.len = length;
        out[static_cast<std::size_t>(outCount++)] = loop;
    }
}

void Extractor::collectBaseline(int i, int j, const int* edges, int len, TriChoice& choice) const
{
    if (j - i < 2) return;
    if (j - i == 2) {
        choice.add(i, i + 1, j);
        return;
    }
    const auto legalDiag = [&](int a, int b) {
        return (kEdgeFaceMask[static_cast<std::size_t>(a)] &
                kEdgeFaceMask[static_cast<std::size_t>(b)]) == 0;
    };
    const auto ok = [&](int a, int b) {
        const int d = b - a;
        if (d <= 1 || d == len - 1) return true;
        return legalDiag(edges[static_cast<std::size_t>(a)], edges[static_cast<std::size_t>(b)]);
    };
    // Feasibility table recomputed locally (len <= 12, stack only).
    std::array<std::array<bool, 12>, 12> feas{};
    for (int span = 0; span < len; ++span) {
        for (int a = 0; a + span < len && a + span < 12; ++a) {
            const int b = a + span;
            if (span <= 2) {
                feas[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)] = true;
                continue;
            }
            bool okFeas = false;
            for (int k = a + 1; k < b; ++k) {
                if (ok(a, k) && ok(k, b) &&
                    feas[static_cast<std::size_t>(a)][static_cast<std::size_t>(k)] &&
                    feas[static_cast<std::size_t>(k)][static_cast<std::size_t>(b)]) {
                    okFeas = true;
                    break;
                }
            }
            feas[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)] = okFeas;
        }
    }
    for (int k = i + 1; k < j; ++k) {
        if (ok(i, k) && ok(k, j) &&
            feas[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)] &&
            feas[static_cast<std::size_t>(k)][static_cast<std::size_t>(j)]) {
            choice.add(i, k, j);
            collectBaseline(i, k, edges, len, choice);
            collectBaseline(k, j, edges, len, choice);
            return;
        }
    }
    for (int k = 1; k + 1 < len; ++k) choice.add(0, k, k + 1);
}

TriChoice Extractor::baselineChoice(const int* edges, int len, bool& feasible) const
{
    TriChoice choice;
    feasible = true;
    if (len < 3) return choice;
    if (len == 3) {
        choice.add(0, 1, 2);
        return choice;
    }
    const auto legalDiag = [&](int a, int b) {
        return (kEdgeFaceMask[static_cast<std::size_t>(a)] &
                kEdgeFaceMask[static_cast<std::size_t>(b)]) == 0;
    };
    const auto ok = [&](int a, int b) {
        const int d = b - a;
        if (d <= 1 || d == len - 1) return true;
        return legalDiag(edges[static_cast<std::size_t>(a)], edges[static_cast<std::size_t>(b)]);
    };
    std::array<std::array<bool, 12>, 12> feas{};
    for (int span = 0; span < len; ++span) {
        for (int a = 0; a + span < len; ++a) {
            const int b = a + span;
            if (span <= 2) {
                feas[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)] = true;
                continue;
            }
            bool okFeas = false;
            for (int k = a + 1; k < b; ++k) {
                if (ok(a, k) && ok(k, b) &&
                    feas[static_cast<std::size_t>(a)][static_cast<std::size_t>(k)] &&
                    feas[static_cast<std::size_t>(k)][static_cast<std::size_t>(b)]) {
                    okFeas = true;
                    break;
                }
            }
            feas[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)] = okFeas;
        }
    }
    feasible = feas[0][static_cast<std::size_t>(len - 1)];
    if (feasible) {
        collectBaseline(0, len - 1, edges, len, choice);
        return choice;
    }
    for (int k = 1; k + 1 < len; ++k) choice.add(0, k, k + 1);
    return choice;
}

ScoreInfo Extractor::scoreCore(const std::uint32_t* verts, int len, const int* edges,
                               const std::uint8_t tris[][3], int triCount) const
{
    ScoreInfo scored;
    std::array<int, 10> flip{};
    std::array<double, 10> weight{};
    int flipCount = 0;
    double flipWeight = 0.0;
    double nonFlipWeight = 0.0;
    for (int t = 0; t < triCount; ++t) {
        const auto& tri = tris[static_cast<std::size_t>(t)];
        const Vec3& pa = vertices_[verts[tri[0]]].position;
        const Vec3& pb = vertices_[verts[tri[1]]].position;
        const Vec3& pc = vertices_[verts[tri[2]]].position;
        const Vec3 geometric = cross(pb - pa, pc - pa);
        const Vec3 reference = vertices_[verts[tri[0]]].normal +
                               vertices_[verts[tri[1]]].normal +
                               vertices_[verts[tri[2]]].normal;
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
    scored.minorityFlips = std::min(flipCount, triCount - flipCount);
    if (flipCount < triCount - flipCount) {
        scored.minorityWeighted = flipWeight;
    } else if (flipCount > triCount - flipCount) {
        scored.minorityWeighted = nonFlipWeight;
    } else {
        scored.minorityWeighted = std::min(flipWeight, nonFlipWeight);
    }
    // Diagonals: small sorted stack arrays (unique <= len-3 <= 9).
    std::array<std::pair<int, int>, 9> uniq{};
    std::array<int, 9> firstTri{};
    int uniqCount = 0;
    for (int t = 0; t < triCount; ++t) {
        const auto& tri = tris[static_cast<std::size_t>(t)];
        for (int e = 0; e < 3; ++e) {
            int a = tri[static_cast<std::size_t>(e)];
            int b = tri[static_cast<std::size_t>((e + 1) % 3)];
            if (a > b) std::swap(a, b);
            const bool loopEdge = (b - a == 1) || (a == 0 && b == len - 1);
            if (loopEdge) continue;
            int foundAt = -1;
            for (int u = 0; u < uniqCount; ++u) {
                if (uniq[static_cast<std::size_t>(u)] == std::make_pair(a, b)) { foundAt = u; break; }
            }
            if (foundAt < 0) {
                uniq[static_cast<std::size_t>(uniqCount)] = {a, b};
                firstTri[static_cast<std::size_t>(uniqCount)] = t;
                ++uniqCount;
            } else if (flip[static_cast<std::size_t>(t)] !=
                       flip[static_cast<std::size_t>(firstTri[static_cast<std::size_t>(foundAt)])]) {
                ++scored.signBoundary;
            }
        }
    }
    // Sort packed diagonals ascending (insertion sort, <=9).
    std::array<std::uint8_t, 9> packed{};
    for (int u = 0; u < uniqCount; ++u) {
        packed[static_cast<std::size_t>(u)] =
            static_cast<std::uint8_t>((uniq[static_cast<std::size_t>(u)].first << 4) |
                                      uniq[static_cast<std::size_t>(u)].second);
    }
    std::sort(packed.begin(), packed.begin() + uniqCount);
    scored.diag = packed;
    scored.diagCount = uniqCount;
    for (int u = 0; u < uniqCount; ++u) {
        const int a = uniq[static_cast<std::size_t>(u)].first;
        const int b = uniq[static_cast<std::size_t>(u)].second;
        const int ea = edges[static_cast<std::size_t>(a)];
        const int eb = edges[static_cast<std::size_t>(b)];
        if ((kEdgeFaceMask[static_cast<std::size_t>(ea)] &
             kEdgeFaceMask[static_cast<std::size_t>(eb)]) != 0) {
            ++scored.sfCount;
        }
    }
    return scored;
}

bool Extractor::triFlip(const std::uint32_t* verts, const int triPos[3]) const
{
    const Vec3& pa = vertices_[verts[triPos[0]]].position;
    const Vec3& pb = vertices_[verts[triPos[1]]].position;
    const Vec3& pc = vertices_[verts[triPos[2]]].position;
    const Vec3 geometric = cross(pb - pa, pc - pa);
    const Vec3 reference = vertices_[verts[triPos[0]]].normal +
                           vertices_[verts[triPos[1]]].normal +
                           vertices_[verts[triPos[2]]].normal;
    return dot(geometric, reference) < 0.0;
}

namespace {
bool tupleLessScore(const ScoreInfo& a, const ScoreInfo& b)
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
bool diagLexLess(const ScoreInfo& a, const ScoreInfo& b)
{
    const int n = std::min(a.diagCount, b.diagCount);
    for (int i = 0; i < n; ++i) {
        if (a.diag[static_cast<std::size_t>(i)] != b.diag[static_cast<std::size_t>(i)]) {
            return a.diag[static_cast<std::size_t>(i)] < b.diag[static_cast<std::size_t>(i)];
        }
    }
    return a.diagCount < b.diagCount;
}
bool candLessFull(const CompactCand& a, const CompactCand& b)
{
    if (tupleLessScore(a.score, b.score)) return true;
    if (tupleLessScore(b.score, a.score)) return false;
    if (diagLexLess(a.score, b.score)) return true;
    if (diagLexLess(b.score, a.score)) return false;
    // Full tris array, zero padded (matches TriChoice array comparison).
    std::array<std::uint8_t, 30> ta{}, tb{};
    for (int t = 0; t < 10; ++t)
        for (int e = 0; e < 3; ++e) {
            ta[static_cast<std::size_t>(t * 3 + e)] = a.tris[static_cast<std::size_t>(t)][static_cast<std::size_t>(e)];
            tb[static_cast<std::size_t>(t * 3 + e)] = b.tris[static_cast<std::size_t>(t)][static_cast<std::size_t>(e)];
        }
    return ta < tb;
}
} // namespace

std::vector<CompactCand> Extractor::enumerateDomain(const std::uint32_t* verts, int len,
                                                    const int* edges, bool sfFreeOnly) const
{
    struct Raw {
        std::array<std::array<std::uint8_t, 3>, 10> tris{};
        std::uint8_t count = 0;
    };
    std::function<std::vector<Raw>(int, int)> gen = [&](int i, int j) -> std::vector<Raw> {
        std::vector<Raw> out;
        if (j - i < 2) {
            out.push_back(Raw{});
            return out;
        }
        if (j - i == 2) {
            Raw raw;
            raw.tris[0] = {static_cast<std::uint8_t>(i), static_cast<std::uint8_t>(i + 1),
                           static_cast<std::uint8_t>(j)};
            raw.count = 1;
            out.push_back(raw);
            return out;
        }
        for (int k = i + 1; k < j; ++k) {
            const auto left = gen(i, k);
            const auto right = gen(k, j);
            for (const auto& l : left) {
                for (const auto& r : right) {
                    Raw raw;
                    raw.tris[0] = {static_cast<std::uint8_t>(i), static_cast<std::uint8_t>(k),
                                   static_cast<std::uint8_t>(j)};
                    raw.count = 1;
                    for (int t = 0; t < l.count; ++t) raw.tris[raw.count++] = l.tris[static_cast<std::size_t>(t)];
                    for (int t = 0; t < r.count; ++t) raw.tris[raw.count++] = r.tris[static_cast<std::size_t>(t)];
                    out.push_back(raw);
                }
            }
        }
        return out;
    };
    std::vector<CompactCand> results;
    if (len >= 3) {
        for (const auto& raw : gen(0, len - 1)) {
            CompactCand cand;
            cand.tris = raw.tris;
            cand.triCount = raw.count;
            cand.score = scoreCore(verts, len, edges, reinterpret_cast<const std::uint8_t (*)[3]>(cand.tris.data()),
                                   cand.triCount);
            if (sfFreeOnly && cand.score.sfCount > 0) continue;
            results.push_back(cand);
        }
    }
    std::sort(results.begin(), results.end(), candLessFull);
    return results;
}

// Exact dominance reduction for the joint conflict search. The joint objective
// is lexicographic and additive, and a candidate's only cross-loop constraint
// is the set of shared-face diagonal keys it uses. Candidates entering the
// search are already ordered by the deterministic cost/diagonal/triangle order,
// so an earlier candidate whose key set is a subset of a later one's has no
// worse cost tuple and is no more restrictive: the later one can never produce
// a better joint assignment and is dropped. The full domain is kept for the
// neighbour-aware refinement pass, so this changes search cost only.
std::vector<CompactCand> Extractor::reduceSearchDomain(
    const DeferredLoop& record, const int* edges,
    const std::vector<CompactCand>& domain) const
{
    using Key = std::pair<EdgeKey, EdgeKey>;
    struct Keyed {
        const CompactCand* candidate = nullptr;
        std::vector<Key> keys;
    };
    auto subsetOf = [](const std::vector<Key>& a, const std::vector<Key>& b) {
        if (a.size() > b.size()) return false;
        return std::includes(b.begin(), b.end(), a.begin(), a.end());
    };
    std::vector<Keyed> kept;
    kept.reserve(domain.size());
    for (const CompactCand& candidate : domain) {
        std::pair<EdgeKey, EdgeKey> buffer[10];
        const int count =
            collectSfKeys(record.cell, edges, record.len, candidate.score, buffer);
        std::vector<Key> keys(buffer, buffer + count);
        std::sort(keys.begin(), keys.end());
        bool dominated = false;
        for (const Keyed& previous : kept) {
            if (subsetOf(previous.keys, keys)) {
                dominated = true;
                break;
            }
        }
        if (!dominated) {
            kept.push_back({&candidate, std::move(keys)});
        }
    }
    std::vector<CompactCand> reduced;
    reduced.reserve(kept.size());
    for (const Keyed& entry : kept) {
        reduced.push_back(*entry.candidate);
    }
    return reduced;
}

void Extractor::deferLoop(const CellCoord& cell, const LoopGeom& loop, const std::uint32_t* verts,
                          const TriChoice& baseline, bool conflict)
{
    DeferredLoop d;
    d.cell = {cell.x, cell.y, cell.z};
    d.packedEdges = packEdges(loop.edges.data(), loop.len);
    d.len = static_cast<std::uint8_t>(loop.len);
    d.conflict = conflict;
    d.vertOff = static_cast<std::uint32_t>(deferredVerts_.size());
    for (int i = 0; i < loop.len; ++i) deferredVerts_.push_back(verts[i]);
    d.triOff = static_cast<std::uint32_t>(triangles_.size());
    d.triCount = static_cast<std::uint8_t>(baseline.triCount);
    for (int t = 0; t < baseline.triCount; ++t) triangles_.push_back({0, 0, 0});
    d.chosen = baseline;
    deferred_.push_back(std::move(d));
    ++stats_.deferredLoops;
    stats_.deferredVerts += static_cast<std::size_t>(loop.len);
    stats_.placeholderTriangles += static_cast<std::size_t>(baseline.triCount);
}

void Extractor::unpackEdges(const DeferredLoop& d, int* edges)
{
    for (int i = 0; i < d.len; ++i) {
        edges[i] = static_cast<int>((d.packedEdges >> (4 * i)) & 0xFULL);
    }
}

std::uint64_t Extractor::packEdges(const int* edges, int len)
{
    std::uint64_t packed = 0;
    for (int i = 0; i < len; ++i) {
        packed |= static_cast<std::uint64_t>(edges[i] & 0xF) << (4 * i);
    }
    return packed;
}

void Extractor::keysFor(const std::array<std::int64_t, 3>& cell, const int* edges, int len,
                        EdgeKey* keys) const
{
    const CellCoord c{cell[0], cell[1], cell[2]};
    for (int i = 0; i < len; ++i) keys[i] = keyForEdge(c, edges[i]);
}

int Extractor::collectSfKeys(const std::array<std::int64_t, 3>& cell, const int* edges, int len,
                             const ScoreInfo& score, std::pair<EdgeKey, EdgeKey>* out) const
{
    EdgeKey keys[12];
    keysFor(cell, edges, len, keys);
    int count = 0;
    for (int u = 0; u < score.diagCount; ++u) {
        const std::uint8_t packed = score.diag[static_cast<std::size_t>(u)];
        const int a = packed >> 4;
        const int b = packed & 0xF;
        const int ea = edges[a];
        const int eb = edges[b];
        if ((kEdgeFaceMask[static_cast<std::size_t>(ea)] &
             kEdgeFaceMask[static_cast<std::size_t>(eb)]) == 0) {
            continue;
        }
        EdgeKey k1 = keys[a];
        EdgeKey k2 = keys[b];
        if (k2 < k1) std::swap(k1, k2);
        out[count++] = {k1, k2};
    }
    return count;
}

int Extractor::collectSfKeysChoice(const DeferredLoop& d, const TriChoice& choice,
                                   std::pair<EdgeKey, EdgeKey>* out) const
{
    int edges[12];
    unpackEdges(d, edges);
    std::uint8_t tris[10][3]{};
    for (int t = 0; t < choice.triCount; ++t) {
        for (int e = 0; e < 3; ++e) {
            tris[t][e] = static_cast<std::uint8_t>(choice.tris[static_cast<std::size_t>(t)][static_cast<std::size_t>(e)]);
        }
    }
    const ScoreInfo score = scoreCore(&deferredVerts_[d.vertOff], d.len, edges, tris, choice.triCount);
    return collectSfKeys(d.cell, edges, d.len, score, out);
}

std::size_t Extractor::changedCount(const std::uint32_t* verts, const TriChoice& chosen,
                                    const TriChoice& baseline) const
{
    std::array<std::array<std::uint32_t, 3>, 10> base{};
    for (int t = 0; t < baseline.triCount; ++t) {
        std::array<std::uint32_t, 3> tri;
        for (int e = 0; e < 3; ++e) {
            tri[static_cast<std::size_t>(e)] =
                verts[baseline.tris[static_cast<std::size_t>(t)][static_cast<std::size_t>(e)]];
        }
        std::sort(tri.begin(), tri.end());
        base[static_cast<std::size_t>(t)] = tri;
    }
    std::size_t changed = 0;
    for (int t = 0; t < chosen.triCount; ++t) {
        std::array<std::uint32_t, 3> tri;
        for (int e = 0; e < 3; ++e) {
            tri[static_cast<std::size_t>(e)] =
                verts[chosen.tris[static_cast<std::size_t>(t)][static_cast<std::size_t>(e)]];
        }
        std::sort(tri.begin(), tri.end());
        bool inBase = false;
        for (int bt = 0; bt < baseline.triCount; ++bt) {
            if (base[static_cast<std::size_t>(bt)] == tri) { inBase = true; break; }
        }
        if (!inBase) ++changed;
    }
    return changed;
}

void Extractor::extractCell(const CellCoord& cell)
{
    std::array<float, 8> values{};
    if (!cellValues(cell, values)) {
        return; // pass 1 classified this cell supported; deterministic resample
    }
    std::array<LoopGeom, 12> loops{};
    int loopCount = 0;
    buildLoops(cell, values, loops, loopCount, true);
    for (int li = 0; li < loopCount; ++li) {
        const LoopGeom& loop = loops[static_cast<std::size_t>(li)];
        ++stats_.crossingLoops;
        std::array<std::uint32_t, 12> vertsArr{};
        for (int p = 0; p < loop.len; ++p) {
            const int edge = loop.edges[static_cast<std::size_t>(p)];
            vertsArr[static_cast<std::size_t>(p)] =
                vertexFor(loop.keys[static_cast<std::size_t>(p)],
                          edgeFanSide(cell, loop.keys[static_cast<std::size_t>(p)],
                                      kCubeEdges[static_cast<std::size_t>(edge)].axis));
        }
        const int* edges = loop.edges.data();
        const int len = loop.len;
        if (!options_.conflictLocalTriangulation) {
            if ((options_.forbidSharedFaceDiagonals || options_.strictNoSharedFaceDiagonals) &&
                len > 3) {
                bool feasible = true;
                const TriChoice choice = baselineChoice(edges, len, feasible);
                if (!feasible) {
                    ++stats_.diagonalInfeasibleLoops;
                    if (options_.strictNoSharedFaceDiagonals) {
                        std::ostringstream message;
                        message << "strictNoSharedFaceDiagonals: cell (" << cell.x << ',' << cell.y
                                << ',' << cell.z << ") loop length " << len
                                << " has no shared-face-diagonal-free triangulation; edges:";
                        for (int k = 0; k < len; ++k) message << ' ' << edges[k];
                        throw std::runtime_error(message.str());
                    }
                    ++stats_.sharedFaceFallbacks;
                }
                for (int t = 0; t < choice.triCount; ++t) {
                    const auto& tri = choice.tris[static_cast<std::size_t>(t)];
                    emitTriangle(vertsArr[static_cast<std::size_t>(tri[0])],
                                 vertsArr[static_cast<std::size_t>(tri[1])],
                                 vertsArr[static_cast<std::size_t>(tri[2])]);
                }
            } else {
                for (int k = 1; k + 1 < len; ++k) {
                    emitTriangle(vertsArr[0], vertsArr[static_cast<std::size_t>(k)],
                                 vertsArr[static_cast<std::size_t>(k + 1)]);
                }
            }
            continue;
        }
        // Conflict-local mode (stream perfect loops, defer the rest).
        bool feasible = true;
        const TriChoice baseline = baselineChoice(edges, len, feasible);
        const bool conflict = !feasible && len > 3;
        if (conflict) {
            ++stats_.diagonalInfeasibleLoops;
            ++stats_.conflictLoops;
            deferLoop(cell, loop, vertsArr.data(), baseline, true);
            continue;
        }
        if (len <= 3) {
            for (int t = 0; t < baseline.triCount; ++t) {
                const auto& tri = baseline.tris[static_cast<std::size_t>(t)];
                emitTriangle(vertsArr[static_cast<std::size_t>(tri[0])],
                             vertsArr[static_cast<std::size_t>(tri[1])],
                             vertsArr[static_cast<std::size_t>(tri[2])]);
            }
            ++stats_.streamedPerfectLoops;
            continue;
        }
        std::uint8_t trisU8[10][3]{};
        for (int t = 0; t < baseline.triCount; ++t) {
            for (int e = 0; e < 3; ++e) {
                trisU8[t][e] = static_cast<std::uint8_t>(
                    baseline.tris[static_cast<std::size_t>(t)][static_cast<std::size_t>(e)]);
            }
        }
        const ScoreInfo baseScore = scoreCore(vertsArr.data(), len, edges, trisU8, baseline.triCount);
        if (baseScore.degenerate == 0 && baseScore.signBoundary == 0 && baseScore.sfCount == 0) {
            for (int t = 0; t < baseline.triCount; ++t) {
                const auto& tri = baseline.tris[static_cast<std::size_t>(t)];
                emitTriangle(vertsArr[static_cast<std::size_t>(tri[0])],
                             vertsArr[static_cast<std::size_t>(tri[1])],
                             vertsArr[static_cast<std::size_t>(tri[2])]);
            }
            ++stats_.streamedPerfectLoops;
        } else {
            deferLoop(cell, loop, vertsArr.data(), baseline, false);
        }
    }
}

const Extractor::DeferredLoop::NCache& Extractor::ensureNeighbour(int ri, int pos)
{
    DeferredLoop& d = deferred_[static_cast<std::size_t>(ri)];
    DeferredLoop::NCache& cache = d.ncache[static_cast<std::size_t>(pos)];
    if (cache.kind != 0) {
        return cache;
    }
    ++stats_.neighbourRecomputations;
    const int len = d.len;
    const int nextPos = (pos + 1) % len;
    int edges[12];
    unpackEdges(d, edges);
    EdgeKey keys[12];
    keysFor(d.cell, edges, len, keys);
    const EdgeKey ka = keys[pos];
    const EdgeKey kb = keys[nextPos];
    EdgeKey lo = ka, hi = kb;
    if (hi < lo) std::swap(lo, hi);

    const std::uint32_t va = deferredVerts_[d.vertOff + static_cast<std::uint32_t>(pos)];
    const std::uint32_t vb = deferredVerts_[d.vertOff + static_cast<std::uint32_t>(nextPos)];

    bool found = false;
    CellCoord ncell{};
    LoopGeom nloop{};
    int nposA = -1, nposB = -1;
    const std::uint8_t faceMask = static_cast<std::uint8_t>(
        kEdgeFaceMask[static_cast<std::size_t>(edges[pos])] &
        kEdgeFaceMask[static_cast<std::size_t>(edges[nextPos])]);
    for (int face = 0; face < 6 && !found; ++face) {
        if ((faceMask & static_cast<std::uint8_t>(1u << face)) == 0) continue;
        const int axis = face / 2;
        const int side = face % 2;
        CellCoord cand{d.cell[0], d.cell[1], d.cell[2]};
        if (axis == 0) cand.x += side ? 1 : -1;
        if (axis == 1) cand.y += side ? 1 : -1;
        if (axis == 2) cand.z += side ? 1 : -1;
        if (!std::binary_search(cells_.begin(), cells_.end(), cand)) continue;
        std::array<float, 8> nvalues{};
        if (!cellValues(cand, nvalues)) continue;
        std::array<LoopGeom, 12> nloops{};
        int nloopCount = 0;
        buildLoops(cand, nvalues, nloops, nloopCount, false);
        for (int li = 0; li < nloopCount && !found; ++li) {
            const LoopGeom& nl = nloops[static_cast<std::size_t>(li)];
            for (int p = 0; p < nl.len; ++p) {
                const int q = (p + 1) % nl.len;
                EdgeKey a = nl.keys[static_cast<std::size_t>(p)];
                EdgeKey b = nl.keys[static_cast<std::size_t>(q)];
                if (b < a) std::swap(a, b);
                if (a == lo && b == hi) {
                    found = true;
                    ncell = cand;
                    nloop = nl;
                    nposA = p;
                    nposB = q;
                    break;
                }
            }
        }
    }
    if (!found) {
        cache.kind = 1;
        return cache;
    }
    // Neighbour vertex ids for every position (lookup only; created in pass 2).
    std::array<std::uint32_t, 12> nverts{};
    for (int p = 0; p < nloop.len; ++p) {
        const int edge = nloop.edges[static_cast<std::size_t>(p)];
        const FanSide fan = edgeFanSide(ncell, nloop.keys[static_cast<std::size_t>(p)],
                                        kCubeEdges[static_cast<std::size_t>(edge)].axis);
        const std::uint8_t sideByte = fan.split ? static_cast<std::uint8_t>(fan.side) : 0;
        const auto it = vertexIds_.find({nloop.keys[static_cast<std::size_t>(p)], sideByte});
        if (it == vertexIds_.end()) {
            cache.kind = 1;
            return cache;
        }
        nverts[static_cast<std::size_t>(p)] = it->second;
    }
    const std::uint32_t na = nverts[static_cast<std::size_t>(nposA)];
    const std::uint32_t nb = nverts[static_cast<std::size_t>(nposB)];
    cache.posA = static_cast<std::uint8_t>(nposA);
    cache.posB = static_cast<std::uint8_t>(nposB);
    cache.na = na;
    cache.nb = nb;
    cache.vertMatch = ((va == na && vb == nb) || (va == nb && vb == na)) ? 1 : 0;

    const std::uint64_t nPacked = packEdges(nloop.edges.data(), nloop.len);
    for (int dj = 0; dj < static_cast<int>(deferred_.size()); ++dj) {
        const DeferredLoop& nd = deferred_[static_cast<std::size_t>(dj)];
        if (nd.cell == std::array<std::int64_t, 3>{ncell.x, ncell.y, ncell.z} &&
            nd.len == nloop.len && nd.packedEdges == nPacked) {
            cache.kind = 2;
            cache.idx = dj;
            return cache;
        }
    }
    // Perfect neighbour: its chosen triangulation is the baseline, forever.
    bool feasN = true;
    const TriChoice baseN = baselineChoice(nloop.edges.data(), nloop.len, feasN);
    if (!feasN) {
        // A conflict neighbour that could not be matched deferred above
        // cannot occur for a deterministic walk; fail safe as "none"
        // rather than silently assuming the fan.
        cache.kind = 1;
        return cache;
    }
    cache.kind = 3;
    for (int t = 0; t < baseN.triCount; ++t) {
        const auto& tri = baseN.tris[static_cast<std::size_t>(t)];
        bool hasA = false, hasB = false;
        for (int e = 0; e < 3; ++e) {
            hasA = hasA || tri[static_cast<std::size_t>(e)] == nposA;
            hasB = hasB || tri[static_cast<std::size_t>(e)] == nposB;
        }
        if (hasA && hasB) {
            const int tp[3] = {tri[0], tri[1], tri[2]};
            cache.perfectFlip = triFlip(nverts.data(), tp) ? 1 : 0;
            cache.hasPerfectFlip = 1;
            break;
        }
    }
    return cache;
}

int Extractor::incidentMisoriented(int ri, const ScoreInfo& selfScore,
                                   const std::uint8_t tris[][3], int triCount)
{
    const DeferredLoop& d = deferred_[static_cast<std::size_t>(ri)];
    const int len = d.len;
    const std::uint32_t* verts = &deferredVerts_[d.vertOff];
    int mis = selfScore.signBoundary;
    for (int i = 0; i < len; ++i) {
        const int a = i;
        const int b = (i + 1) % len;
        int tFound = -1;
        for (int t = 0; t < triCount; ++t) {
            bool hasA = false, hasB = false;
            for (int e = 0; e < 3; ++e) {
                hasA = hasA || tris[t][e] == a;
                hasB = hasB || tris[t][e] == b;
            }
            if (hasA && hasB) { tFound = t; break; }
        }
        if (tFound < 0) continue;
        const DeferredLoop::NCache& cache = ensureNeighbour(ri, i);
        // ensureNeighbour may have updated deferred_[ri]'s cache in place;
        // d/verts pointers stay valid (no deferred_ growth here).
        if (cache.kind == 1) continue;
        if (!cache.vertMatch) continue;
        const std::uint32_t va = verts[a];
        const std::uint32_t vb = verts[b];
        bool neighbourFlip = false;
        if (cache.kind == 2) {
            const DeferredLoop& nd = deferred_[static_cast<std::size_t>(cache.idx)];
            const std::uint32_t* nverts = &deferredVerts_[nd.vertOff];
            bool foundN = false;
            for (int t2 = 0; t2 < nd.chosen.triCount; ++t2) {
                const auto& tri = nd.chosen.tris[static_cast<std::size_t>(t2)];
                bool hasA = false, hasB = false;
                for (int e = 0; e < 3; ++e) {
                    hasA = hasA || tri[static_cast<std::size_t>(e)] == cache.posA;
                    hasB = hasB || tri[static_cast<std::size_t>(e)] == cache.posB;
                }
                if (hasA && hasB) {
                    const int tp[3] = {tri[0], tri[1], tri[2]};
                    neighbourFlip = triFlip(nverts, tp);
                    foundN = true;
                    break;
                }
            }
            if (!foundN) continue;
        } else {
            if (!cache.hasPerfectFlip) continue;
            neighbourFlip = cache.perfectFlip != 0;
        }
        const int candTriPos[3] = {tris[tFound][0], tris[tFound][1], tris[tFound][2]};
        const bool candFlip = triFlip(verts, candTriPos);
        const std::uint32_t candFrom = candFlip ? vb : va;
        const std::uint32_t candTo = candFlip ? va : vb;
        const std::uint32_t neighFrom = neighbourFlip ? cache.nb : cache.na;
        const std::uint32_t neighTo = neighbourFlip ? cache.na : cache.nb;
        if (candFrom == neighFrom && candTo == neighTo) ++mis;
    }
    return mis;
}

void Extractor::resolveDeferred()
{
    const auto costLess = [](const CostTuple& a, const CostTuple& b) {
        if (a.degenerate != b.degenerate) return a.degenerate < b.degenerate;
        if (a.sf != b.sf) return a.sf < b.sf;
        if (a.signBoundary != b.signBoundary) return a.signBoundary < b.signBoundary;
        if (a.minority != b.minority) return a.minority < b.minority;
        if (std::fabs(a.weighted - b.weighted) > 1e-12) return a.weighted < b.weighted;
        return false;
    };

    // Feasible imperfect loops: keep the guarded baseline unless a strictly
    // better shared-face-free triangulation exists (same cost tuple as the guarded baseline).
    for (int ri = 0; ri < static_cast<int>(deferred_.size()); ++ri) {
        DeferredLoop& d = deferred_[static_cast<std::size_t>(ri)];
        if (d.conflict || d.len <= 3) continue;
        int edges[12];
        unpackEdges(d, edges);
        const std::uint32_t* verts = &deferredVerts_[d.vertOff];
        bool feasBase = true;
        const TriChoice baseChoice = baselineChoice(edges, d.len, feasBase);
        std::uint8_t baseTris[10][3]{};
        for (int t = 0; t < baseChoice.triCount; ++t)
            for (int e = 0; e < 3; ++e)
                baseTris[t][e] = static_cast<std::uint8_t>(baseChoice.tris[static_cast<std::size_t>(t)][static_cast<std::size_t>(e)]);
        const ScoreInfo baseScore = scoreCore(verts, d.len, edges, baseTris, baseChoice.triCount);
        auto domain = enumerateDomain(verts, d.len, edges, true);
        if (domain.empty()) continue;
        stats_.domainCandidates += domain.size();
        if (tupleLessScore(domain.front().score, baseScore)) {
            TriChoice choice;
            const CompactCand& front = domain.front();
            choice.triCount = front.triCount;
            for (int t = 0; t < front.triCount; ++t)
                for (int e = 0; e < 3; ++e)
                    choice.tris[static_cast<std::size_t>(t)][static_cast<std::size_t>(e)] = front.tris[static_cast<std::size_t>(t)][static_cast<std::size_t>(e)];
            d.chosen = choice;
        }
        d.domain = std::move(domain);
        d.hasDomain = true;
    }

    // Conflict loops: enumerate, cluster by contended SF keys, solve jointly.
    std::vector<int> conflictIdx;
    for (int i = 0; i < static_cast<int>(deferred_.size()); ++i) {
        if (deferred_[static_cast<std::size_t>(i)].conflict) conflictIdx.push_back(i);
    }
    if (!conflictIdx.empty()) {
        std::map<int, std::set<std::pair<EdgeKey, EdgeKey>>> allSfKeys;
        for (int idx : conflictIdx) {
            DeferredLoop& d = deferred_[static_cast<std::size_t>(idx)];
            int edges[12];
            unpackEdges(d, edges);
            auto domain = enumerateDomain(&deferredVerts_[d.vertOff], d.len, edges, false);
            stats_.domainCandidates += domain.size();
            std::set<std::pair<EdgeKey, EdgeKey>> keys;
            std::pair<EdgeKey, EdgeKey> sfBuf[10];
            for (const auto& cand : domain) {
                const int n = collectSfKeys(d.cell, edges, d.len, cand.score, sfBuf);
                for (int s = 0; s < n; ++s) keys.insert(sfBuf[s]);
            }
            allSfKeys[idx] = keys;
            d.domain = std::move(domain);
            d.hasDomain = true;
        }
        // Exact dominance-pruned search domains for the joint backtracking; the
        // full domains stay on the deferred records for neighbour refinement.
        std::map<int, std::vector<CompactCand>> searchDomains;
        for (int idx : conflictIdx) {
            const DeferredLoop& record = deferred_[static_cast<std::size_t>(idx)];
            int recEdges[12];
            unpackEdges(record, recEdges);
            searchDomains[idx] =
                reduceSearchDomain(record, recEdges, record.domain);
            stats_.searchCandidates += searchDomains[idx].size();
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
        const auto describeRecord = [this](const DeferredLoop& record) {
            int edges[12];
            unpackEdges(record, edges);
            EdgeKey keys[12];
            keysFor(record.cell, edges, record.len, keys);
            std::ostringstream message;
            message << "cell (" << record.cell[0] << ',' << record.cell[1] << ',' << record.cell[2]
                    << ") len=" << static_cast<int>(record.len) << " cubeEdges:";
            for (int p = 0; p < record.len; ++p) message << ' ' << edges[p];
            message << " keys:";
            for (int p = 0; p < record.len; ++p) {
                const auto& k = keys[p];
                message << " (" << k.x << ',' << k.y << ',' << k.z << ',' << static_cast<int>(k.axis) << ')';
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
                const DeferredLoop& rec = deferred_[static_cast<std::size_t>(idx)];
                int recEdges[12];
                unpackEdges(rec, recEdges);
                for (const auto& cand : searchDomains.at(idx)) {
                    std::pair<EdgeKey, EdgeKey> sfBuf[10];
                    const int sfN = collectSfKeys(rec.cell, recEdges, rec.len, cand.score, sfBuf);
                    bool bad = false;
                    for (int s = 0; s < sfN; ++s) {
                        if (used.count(sfBuf[s])) { bad = true; break; }
                    }
                    if (bad) continue;
                    for (int s = 0; s < sfN; ++s) used.insert(sfBuf[s]);
                    const CostTuple saved = partial;
                    partial.degenerate += cand.score.degenerate;
                    partial.sf += cand.score.sfCount;
                    partial.signBoundary += cand.score.signBoundary;
                    partial.minority += cand.score.minorityFlips;
                    partial.weighted += cand.score.minorityWeighted;
                    TriChoice choice;
                    choice.triCount = cand.triCount;
                    for (int t = 0; t < cand.triCount; ++t)
                        for (int e = 0; e < 3; ++e)
                            choice.tris[static_cast<std::size_t>(t)][static_cast<std::size_t>(e)] =
                                cand.tris[static_cast<std::size_t>(t)][static_cast<std::size_t>(e)];
                    current[pos] = choice;
                    dfs(pos + 1);
                    partial = saved;
                    for (int s = 0; s < sfN; ++s) used.erase(sfBuf[s]);
                    if (budgetExceeded) return;
                }
            };
            dfs(0);
            if (budgetExceeded || !haveBest) {
                std::ostringstream message;
                message << "conflict-local triangulation: unresolved cluster " << clusterOrdinal
                        << " loops=" << members.size()
                        << (budgetExceeded ? " reason=search-budget-exceeded" : " reason=no-joint-assignment")
                        << " budget=" << options_.conflictSearchBudget
                        << " nodes=" << stats_.conflictSearchNodes << "; ";
                for (int idx : members) {
                    message << describeRecord(deferred_[static_cast<std::size_t>(idx)]) << "; ";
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
                DeferredLoop& record = deferred_[static_cast<std::size_t>(members[m])];
                record.chosen = bestChoices[m];
                ++stats_.conflictResolvedLoops;
            }
        }
    }

    // Neighbour-aware refinement over deferred loops only. Neighbour facts
    // are recomputed geometrically on demand (ensureNeighbour); perfect
    // neighbours never change, deferred neighbours are read live.
    {
        struct RefineCost {
            int degenerate = 0;
            int sf = 0;
            int incidentMis = 0;
            int signBoundary = 0;
            int minority = 0;
            double weighted = 0.0;
            ScoreInfo score{};
        };
        const auto refineLess = [](const RefineCost& a, const RefineCost& b) {
            if (a.degenerate != b.degenerate) return a.degenerate < b.degenerate;
            if (a.sf != b.sf) return a.sf < b.sf;
            if (a.incidentMis != b.incidentMis) return a.incidentMis < b.incidentMis;
            if (a.signBoundary != b.signBoundary) return a.signBoundary < b.signBoundary;
            if (a.minority != b.minority) return a.minority < b.minority;
            if (std::fabs(a.weighted - b.weighted) > 1e-12) return a.weighted < b.weighted;
            return diagLexLess(a.score, b.score);
        };
        std::vector<int> refineIdx;
        for (int ri = 0; ri < static_cast<int>(deferred_.size()); ++ri) {
            if (deferred_[static_cast<std::size_t>(ri)].hasDomain) refineIdx.push_back(ri);
        }
        for (int pass = 0; pass < 4; ++pass) {
            bool anyChange = false;
            for (int ri : refineIdx) {
                DeferredLoop& record = deferred_[static_cast<std::size_t>(ri)];
                int recEdges[12];
                unpackEdges(record, recEdges);
                const std::uint32_t* verts = &deferredVerts_[record.vertOff];
                std::set<std::pair<EdgeKey, EdgeKey>> otherSf;
                if (record.conflict) {
                    std::pair<EdgeKey, EdgeKey> sfBuf[10];
                    for (int oi = 0; oi < static_cast<int>(deferred_.size()); ++oi) {
                        if (oi == ri || !deferred_[static_cast<std::size_t>(oi)].conflict) continue;
                        const DeferredLoop& other = deferred_[static_cast<std::size_t>(oi)];
                        const int n = collectSfKeysChoice(other, other.chosen, sfBuf);
                        for (int s = 0; s < n; ++s) otherSf.insert(sfBuf[s]);
                    }
                }
                const auto makeCost = [&](const ScoreInfo& scored, const std::uint8_t tris[][3],
                                          int triCount) {
                    RefineCost cost;
                    cost.degenerate = scored.degenerate;
                    cost.sf = scored.sfCount;
                    cost.incidentMis = incidentMisoriented(ri, scored, tris, triCount);
                    cost.signBoundary = scored.signBoundary;
                    cost.minority = scored.minorityFlips;
                    cost.weighted = scored.minorityWeighted;
                    cost.score = scored;
                    return cost;
                };
                std::uint8_t curTris[10][3]{};
                for (int t = 0; t < record.chosen.triCount; ++t)
                    for (int e = 0; e < 3; ++e)
                        curTris[t][e] = static_cast<std::uint8_t>(
                            record.chosen.tris[static_cast<std::size_t>(t)][static_cast<std::size_t>(e)]);
                const ScoreInfo currentScore =
                    scoreCore(verts, record.len, recEdges, curTris, record.chosen.triCount);
                const RefineCost currentCost = makeCost(currentScore, curTris, record.chosen.triCount);
                bool haveBest = false;
                RefineCost bestCost;
                TriChoice bestChoice;
                for (const auto& cand : record.domain) {
                    if (record.conflict) {
                        std::pair<EdgeKey, EdgeKey> sfBuf[10];
                        const int sfN = collectSfKeys(record.cell, recEdges, record.len, cand.score, sfBuf);
                        bool bad = false;
                        for (int s = 0; s < sfN; ++s) {
                            if (otherSf.count(sfBuf[s])) { bad = true; break; }
                        }
                        if (bad) continue;
                    }
                    const RefineCost cost = makeCost(cand.score,
                                                     reinterpret_cast<const std::uint8_t (*)[3]>(cand.tris.data()),
                                                     cand.triCount);
                    if (!haveBest || refineLess(cost, bestCost)) {
                        bestCost = cost;
                        bestChoice.triCount = cand.triCount;
                        for (int t = 0; t < cand.triCount; ++t)
                            for (int e = 0; e < 3; ++e)
                                bestChoice.tris[static_cast<std::size_t>(t)][static_cast<std::size_t>(e)] =
                                    cand.tris[static_cast<std::size_t>(t)][static_cast<std::size_t>(e)];
                        haveBest = true;
                    }
                }
                if (!haveBest) continue;
                // record reference stays valid: no deferred_ growth in refinement.
                DeferredLoop& recNow = deferred_[static_cast<std::size_t>(ri)];
                if (refineLess(bestCost, currentCost) &&
                    changedCount(&deferredVerts_[recNow.vertOff], bestChoice, recNow.chosen) > 0) {
                    recNow.chosen = bestChoice;
                    anyChange = true;
                }
            }
            if (!anyChange) break;
        }
    }

    // Changed-triangle accounting against the guarded baseline (deferred
    // loops only; streamed loops are baseline by construction).
    for (const auto& record : deferred_) {
        int edges[12];
        unpackEdges(record, edges);
        bool feasBase = true;
        const TriChoice baseChoice = baselineChoice(edges, record.len, feasBase);
        const std::size_t changed =
            changedCount(&deferredVerts_[record.vertOff], record.chosen, baseChoice);
        stats_.conflictChangedTriangles += changed;
        if (changed > 0) {
            ++stats_.conflictChangedLoops;
            if (!record.conflict) ++stats_.conflictWindingLoops;
        }
    }
}

void Extractor::fillDeferredSlots()
{
    for (const auto& record : deferred_) {
        const std::uint32_t* verts = &deferredVerts_[record.vertOff];
        for (int t = 0; t < record.chosen.triCount; ++t) {
            const auto& tri = record.chosen.tris[static_cast<std::size_t>(t)];
            emitSlot(record.triOff + static_cast<std::size_t>(t),
                     verts[tri[0]], verts[tri[1]], verts[tri[2]]);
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

    // Pass one: classify cells, keep only their coordinates.
    cells_.clear();
    for (const auto& block : field_.blocks) {
        const std::int64_t baseX = block.key.x * blockSize_;
        const std::int64_t baseY = block.key.y * blockSize_;
        const std::int64_t baseZ = block.key.z * blockSize_;
        for (std::uint32_t localZ = 0; localZ < field_.blockSize; ++localZ) {
            for (std::uint32_t localY = 0; localY < field_.blockSize; ++localY) {
                for (std::uint32_t localX = 0; localX < field_.blockSize; ++localX) {
                    CellCoord cell{baseX + static_cast<std::int64_t>(localX),
                                   baseY + static_cast<std::int64_t>(localY),
                                   baseZ + static_cast<std::int64_t>(localZ)};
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
                    cells_.push_back(cell);
                    if (options_.splitDiagonalEdgeFans) {
                        extractedCells_.insert({cell.x, cell.y, cell.z});
                    }
                }
            }
        }
    }

    std::sort(cells_.begin(), cells_.end());
    for (const auto& cell : cells_) {
        ++stats_.cellsExtracted;
        extractCell(cell);
    }
    if (options_.conflictLocalTriangulation) {
        resolveDeferred();
        fillDeferredSlots();
    }

    // Sort/reduce/remap (unchanged from the baseline extractor).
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
