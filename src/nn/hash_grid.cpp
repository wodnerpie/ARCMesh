#include "nn/hash_grid.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace arcmesh::nn {
namespace {

constexpr const char* kOperation = "HashGridEncoder::encode";

// Splitmix-style seed mix: each level's table is independent of the previous one, and
// the same (seed, level) always gives the same table. Same construction as the T031 and
// T032 parameter initialisers.
[[nodiscard]] std::uint32_t mixSeed(std::uint32_t seed, std::uint32_t level)
{
    std::uint32_t value = seed + level * 0x9e3779b9u;
    value ^= value >> 16u;
    value *= 0x7feb352du;
    value ^= value >> 15u;
    value *= 0x846ca68bu;
    value ^= value >> 16u;
    return value;
}

// The bit-exact spatial hash from the header: three prime multiplies, XOR-combined,
// then a murmur-style avalanche. Unsigned 32-bit wraparound only.
[[nodiscard]] std::uint32_t hashVertex(std::uint32_t x, std::uint32_t y, std::uint32_t z)
{
    std::uint32_t hash = x * 0x8da6b343u;
    hash ^= y * 0xd8163841u;
    hash ^= z * 0xcb1ab31fu;
    hash ^= hash >> 16u;
    hash *= 0x7feb352du;
    hash ^= hash >> 15u;
    hash *= 0x846ca68bu;
    hash ^= hash >> 16u;
    return hash;
}

// A level's cell and fraction, computed the same way in the forward and the backward
// pass so the two cannot disagree. The integer cell is floor(g) clamped to R - 1, which
// is what makes p = 1 use the last cell with fraction 1.
struct CellCoordinates {
    std::int64_t cell[3];
    float fraction[3];
};

// NaN-safe clamp into [0, upper]: encode() has already rejected anything outside the
// closed box, but the backward pass re-reads the point tensor, and a leaf mutated to NaN
// after the forward pass must not reach an integer cast.
[[nodiscard]] float clampToBox(float value, float upper)
{
    if (!(value > 0.0f)) {
        return 0.0f;
    }
    return value < upper ? value : upper;
}

[[nodiscard]] CellCoordinates locateCell(const float* point, std::int64_t resolution)
{
    const auto scale = static_cast<float>(resolution);
    CellCoordinates coordinates{};
    for (std::int64_t axis = 0; axis < 3; ++axis) {
        const float grid = clampToBox(point[axis] * scale, scale);
        const auto truncated = static_cast<std::int64_t>(grid);
        coordinates.cell[axis] = std::min<std::int64_t>(truncated, resolution - 1);
        coordinates.fraction[axis] = grid - static_cast<float>(coordinates.cell[axis]);
    }
    return coordinates;
}

// Trilinear weight of one corner: the fraction on the high side of each axis, one minus
// the fraction on the low side.
[[nodiscard]] float cornerWeight(const CellCoordinates& coordinates, std::int64_t dx,
                                 std::int64_t dy, std::int64_t dz)
{
    return (dx ? coordinates.fraction[0] : 1.0f - coordinates.fraction[0]) *
           (dy ? coordinates.fraction[1] : 1.0f - coordinates.fraction[1]) *
           (dz ? coordinates.fraction[2] : 1.0f - coordinates.fraction[2]);
}

// Seeded, exactly representable, tiny: the top 24 RNG bits mapped to [-scale, scale), so
// the value never depends on a library distribution implementation.
void fillUniformScaled(Tensor& table, std::uint32_t seed)
{
    std::mt19937 engine(seed);
    float* values = table.data();
    for (std::int64_t index = 0; index < table.numel(); ++index) {
        const auto unit = static_cast<float>(engine() >> 8) * (1.0f / 16777216.0f);
        values[index] = HashGridEncoder::kInitialFeatureScale * (2.0f * unit - 1.0f);
    }
}

} // namespace

HashGridEncoder::HashGridEncoder(const HashGridOptions& options, std::uint32_t seed)
    : featuresPerLevel_(options.featuresPerLevel)
{
    if (options.resolutions.empty()) {
        throw std::invalid_argument("HashGridEncoder: at least one resolution is required.");
    }
    if (static_cast<std::int64_t>(options.resolutions.size()) > kMaximumLevels) {
        throw std::invalid_argument("HashGridEncoder: at most " + std::to_string(kMaximumLevels) +
                                    " levels are supported, got " +
                                    std::to_string(options.resolutions.size()) + '.');
    }
    if (featuresPerLevel_ < 1 || featuresPerLevel_ > kMaximumFeatures) {
        throw std::invalid_argument(
            "HashGridEncoder: featuresPerLevel must be 1.." + std::to_string(kMaximumFeatures) +
            ", got " + std::to_string(featuresPerLevel_) + '.');
    }
    if (options.maxSlotsPerLevel < 1 || options.maxSlotsPerLevel > kMaximumSlots) {
        throw std::invalid_argument(
            "HashGridEncoder: maxSlotsPerLevel must be 1.." + std::to_string(kMaximumSlots) +
            ", got " + std::to_string(options.maxSlotsPerLevel) + '.');
    }
    // Strictly increasing resolutions are what make the levels a multiresolution
    // hierarchy; a flat or decreasing list would spend slots on the same lattice twice.
    std::int64_t previous = 0;
    for (const std::int64_t resolution : options.resolutions) {
        if (resolution < 1 || resolution > kMaximumResolution) {
            throw std::invalid_argument(
                "HashGridEncoder: every resolution must be 1.." +
                std::to_string(kMaximumResolution) + ", got " + std::to_string(resolution) + '.');
        }
        if (resolution <= previous) {
            throw std::invalid_argument(
                "HashGridEncoder: resolutions must be strictly increasing, got " +
                std::to_string(previous) + " then " + std::to_string(resolution) + '.');
        }
        previous = resolution;
        const std::int64_t verticesPerAxis = resolution + 1;
        const std::int64_t vertices =
            verticesPerAxis * verticesPerAxis * verticesPerAxis;
        const bool dense = vertices <= options.maxSlotsPerLevel;
        levels_.push_back(HashGridLevel{resolution, verticesPerAxis,
                                        dense ? vertices : options.maxSlotsPerLevel, dense});
    }
    tables_.reserve(levels_.size());
    for (std::size_t index = 0; index < levels_.size(); ++index) {
        Tensor table = Tensor::zeros({levels_[index].slots, featuresPerLevel_}, true);
        fillUniformScaled(table, mixSeed(seed, static_cast<std::uint32_t>(index + 1)));
        tables_.push_back(std::move(table));
    }
}

std::vector<Tensor*> HashGridEncoder::parameters()
{
    std::vector<Tensor*> parameters;
    parameters.reserve(tables_.size());
    for (Tensor& table : tables_) {
        parameters.push_back(&table);
    }
    return parameters;
}

std::int64_t HashGridEncoder::vertexSlot(const HashGridLevel& level, std::int64_t x,
                                        std::int64_t y, std::int64_t z)
{
    if (level.dense) {
        return x + level.verticesPerAxis * (y + level.verticesPerAxis * z);
    }
    if (level.slots < 1) {
        throw std::invalid_argument("HashGridEncoder::vertexSlot: slots must be positive.");
    }
    const std::uint32_t hash = hashVertex(static_cast<std::uint32_t>(x),
                                          static_cast<std::uint32_t>(y),
                                          static_cast<std::uint32_t>(z));
    return static_cast<std::int64_t>(hash % static_cast<std::uint32_t>(level.slots));
}

Tensor HashGridEncoder::encode(const Tensor& normalizedPoints) const
{
    if (!normalizedPoints.valid() || normalizedPoints.rank() != 2 ||
        normalizedPoints.size(1) != 3) {
        throw std::invalid_argument(
            std::string(kOperation) + " expects (N, 3) normalized positions, got " +
            detail::shapeTextFor(normalizedPoints.valid() ? normalizedPoints.shape() : Shape{}));
    }
    const std::int64_t count = normalizedPoints.size(0);
    if (count < 1) {
        throw std::invalid_argument(std::string(kOperation) +
                                    ": at least one position is required, got " +
                                    std::to_string(count) + '.');
    }
    if (count > kMaximumPoints) {
        throw std::invalid_argument(std::string(kOperation) + ": at most " +
                                    std::to_string(kMaximumPoints) +
                                    " positions per call, got " + std::to_string(count) + '.');
    }
    detail::requireFinite(normalizedPoints, kOperation);
    const float* positions = normalizedPoints.data();
    for (std::size_t index = 0; index < static_cast<std::size_t>(normalizedPoints.numel());
         ++index) {
        if (positions[index] < 0.0f || positions[index] > 1.0f) {
            throw std::invalid_argument(
                std::string(kOperation) + ": normalized position at element " +
                std::to_string(index) + " is outside the closed unit box [0, 1], got " +
                std::to_string(positions[index]) + '.');
        }
    }

    const std::int64_t width = static_cast<std::int64_t>(levels_.size()) * featuresPerLevel_;
    // The tables are exposed as mutable handles, so a caller can replace one between
    // calls. Check each against the layout the addressing below indexes before any raw
    // pointer is read: a smaller or undefined table has to fail here, not read past its
    // storage.
    for (std::size_t levelIndex = 0; levelIndex < tables_.size(); ++levelIndex) {
        const HashGridLevel& level = levels_[levelIndex];
        const Tensor& table = tables_[levelIndex];
        if (!table.valid() || table.shape() != Shape{level.slots, featuresPerLevel_}) {
            throw std::invalid_argument(
                std::string(kOperation) + ": level " + std::to_string(levelIndex) +
                " table must be " +
                detail::shapeTextFor(Shape{level.slots, featuresPerLevel_}) + ", got " +
                detail::shapeTextFor(table.valid() ? table.shape() : Shape{}) + '.');
        }
    }
    if (count > std::numeric_limits<std::int64_t>::max() / width) {
        throw std::overflow_error(std::string(kOperation) +
                                  ": the (N, L * F) result size would overflow.");
    }
    const std::size_t outputCount =
        static_cast<std::size_t>(count) * static_cast<std::size_t>(width);
    std::vector<float> values(outputCount, 0.0f);

    // Forward: trilinear interpolation of the eight addressed vertices, level major.
    for (std::int64_t sample = 0; sample < count; ++sample) {
        const float* point = positions + sample * 3;
        for (std::size_t levelIndex = 0; levelIndex < levels_.size(); ++levelIndex) {
            const HashGridLevel& level = levels_[levelIndex];
            const float* table = tables_[levelIndex].data();
            const CellCoordinates coordinates = locateCell(point, level.resolution);
            float* destination = values.data() +
                                 sample * width +
                                 static_cast<std::int64_t>(levelIndex) * featuresPerLevel_;
            for (std::int64_t corner = 0; corner < 8; ++corner) {
                const std::int64_t dx = corner & 1;
                const std::int64_t dy = (corner >> 1) & 1;
                const std::int64_t dz = (corner >> 2) & 1;
                const float weight = cornerWeight(coordinates, dx, dy, dz);
                const std::int64_t slot =
                    vertexSlot(level, coordinates.cell[0] + dx, coordinates.cell[1] + dy,
                               coordinates.cell[2] + dz);
                const float* feature = table + slot * featuresPerLevel_;
                for (std::int64_t index = 0; index < featuresPerLevel_; ++index) {
                    destination[index] += weight * feature[index];
                }
            }
            // A non-finite feature comes from a table entry the caller wrote; report which
            // level and sample, instead of returning NaNs that only surface inside a loss.
            for (std::int64_t index = 0; index < featuresPerLevel_; ++index) {
                if (!std::isfinite(destination[index])) {
                    throw std::domain_error(
                        std::string(kOperation) + ": level " + std::to_string(levelIndex) +
                        " feature " + std::to_string(index) + " of sample " +
                        std::to_string(sample) +
                        " is not finite; check the level's table for non-finite values.");
                }
            }
        }
    }

    std::vector<Tensor> inputs;
    inputs.reserve(1 + tables_.size());
    inputs.push_back(normalizedPoints);
    for (const Tensor& table : tables_) {
        inputs.push_back(table);
    }
    const Tensor points = normalizedPoints;
    const std::vector<Tensor> tables = tables_;
    const std::vector<HashGridLevel> levels = levels_;
    const std::int64_t features = featuresPerLevel_;
    return Tensor(detail::makeNode(
        Shape{count, width}, std::move(values), std::move(inputs),
        [points, tables, levels, features, count, width](const std::vector<float>& gradOut) {
            // One gradient row per level, gathered from the tables' accumulated gradient
            // buffers. A frozen table is left alone, so no buffer is allocated for it.
            std::vector<std::vector<float>*> tableGradients;
            tableGradients.reserve(tables.size());
            for (const Tensor& table : tables) {
                tableGradients.push_back(table.requiresGrad()
                                             ? &detail::mutableGrad(*table.node())
                                             : nullptr);
            }
            std::vector<float>* pointGradients =
                points.requiresGrad() ? &detail::mutableGrad(*points.node()) : nullptr;
            const float* positions = points.data();
            for (std::int64_t sample = 0; sample < count; ++sample) {
                const float* point = positions + sample * 3;
                float* pointGradient =
                    pointGradients ? pointGradients->data() + sample * 3 : nullptr;
                for (std::size_t levelIndex = 0; levelIndex < levels.size(); ++levelIndex) {
                    const HashGridLevel& level = levels[levelIndex];
                    const float* table = tables[levelIndex].data();
                    std::vector<float>* tableGradient = tableGradients[levelIndex];
                    const float* gradient =
                        gradOut.data() + sample * width +
                        static_cast<std::int64_t>(levelIndex) * features;
                    const CellCoordinates coordinates = locateCell(point, level.resolution);
                    float dX = 0.0f;
                    float dY = 0.0f;
                    float dZ = 0.0f;
                    for (std::int64_t corner = 0; corner < 8; ++corner) {
                        const std::int64_t dx = corner & 1;
                        const std::int64_t dy = (corner >> 1) & 1;
                        const std::int64_t dz = (corner >> 2) & 1;
                        const float wx =
                            dx ? coordinates.fraction[0] : 1.0f - coordinates.fraction[0];
                        const float wy =
                            dy ? coordinates.fraction[1] : 1.0f - coordinates.fraction[1];
                        const float wz =
                            dz ? coordinates.fraction[2] : 1.0f - coordinates.fraction[2];
                        const std::int64_t slot =
                            vertexSlot(level, coordinates.cell[0] + dx,
                                       coordinates.cell[1] + dy, coordinates.cell[2] + dz);
                        const std::int64_t offset = slot * features;
                        if (tableGradient != nullptr) {
                            // Additive: collisions and repeated corners accumulate into
                            // the same row, which is the accepted approximation.
                            std::vector<float>& target = *tableGradient;
                            const float weight = wx * wy * wz;
                            for (std::int64_t index = 0; index < features; ++index) {
                                target[static_cast<std::size_t>(offset + index)] +=
                                    weight * gradient[index];
                            }
                        }
                        if (pointGradient != nullptr) {
                            // d/dfrac of the trilinear form in this corner: the corner's
                            // own feature dot the output gradient, weighted by the other
                            // two axes and signed by this one.
                            float alignment = 0.0f;
                            for (std::int64_t index = 0; index < features; ++index) {
                                alignment += gradient[index] * table[offset + index];
                            }
                            dX += (dx ? 1.0f : -1.0f) * wy * wz * alignment;
                            dY += (dy ? 1.0f : -1.0f) * wx * wz * alignment;
                            dZ += (dz ? 1.0f : -1.0f) * wx * wy * alignment;
                        }
                    }
                    if (pointGradient != nullptr) {
                        // dfrac/dp = resolution, and every level adds into the same point.
                        const float scale = static_cast<float>(level.resolution);
                        pointGradient[0] += scale * dX;
                        pointGradient[1] += scale * dY;
                        pointGradient[2] += scale * dZ;
                    }
                }
            }
        }));
}

} // namespace arcmesh::nn
