#include "geometry/marching_cubes.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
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
    [[nodiscard]] std::uint32_t vertexFor(const EdgeKey& key);
    void emitTriangle(std::uint32_t a, std::uint32_t b, std::uint32_t c);

    const FusionResult& field_;
    MarchingCubesOptions options_;
    std::int64_t blockSize_ = 1;
    double voxelSize_ = 1.0;
    MeshStats stats_;
    std::map<EdgeKey, std::uint32_t> vertexIds_;
    std::vector<MeshVertex> vertices_;
    std::vector<std::array<std::uint32_t, 3>> triangles_;
};

Sample Extractor::sampleVoxel(std::int64_t vx, std::int64_t vy, std::int64_t vz) const
{
    const auto voxel = voxelAtCoord(field_, vx, vy, vz);
    if (!voxel.has_value()) {
        return {};
    }
    if (voxel->weight > 0.0f) {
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

std::uint32_t Extractor::vertexFor(const EdgeKey& key)
{
    const auto found = vertexIds_.find(key);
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
    double t = denominator != 0.0 ? a0 / denominator : 0.5;
    t = std::clamp(t, 0.0, 1.0);

    double coordinate[3] = {static_cast<double>(key.x) + 0.5, static_cast<double>(key.y) + 0.5,
                            static_cast<double>(key.z) + 0.5};
    coordinate[key.axis] += t;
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
    const Vec3 blended = lowerNormal * (1.0 - t) + upperNormal * t;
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
        static_cast<double>(lower.weight) * (1.0 - t) + static_cast<double>(upper.weight) * t;
    MeshVertex vertex;
    vertex.position = position;
    vertex.normal = normal;
    vertex.confidence = static_cast<float>(weight / (1.0 + weight));

    const auto id = static_cast<std::uint32_t>(vertices_.size());
    vertexIds_.emplace(key, id);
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
    for (int index = 0; index < orderedCount; ++index) {
        const int first = ordered[static_cast<std::size_t>(index)];
        if (visited[static_cast<std::size_t>(first)]) {
            continue;
        }
        int length = 0;
        int current = first;
        int previous = -1;
        do {
            visited[static_cast<std::size_t>(current)] = true;
            loop[static_cast<std::size_t>(length++)] = vertexFor(keys[current]);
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
        for (int k = 1; k + 1 < length; ++k) {
            emitTriangle(loop[0], loop[static_cast<std::size_t>(k)],
                         loop[static_cast<std::size_t>(k) + 1]);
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
    Extractor extractor(field, options);
    return extractor.run();
}

} // namespace arcmesh
