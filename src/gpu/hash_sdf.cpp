#include "gpu/hash_sdf.h"

#include "nn/hash_grid.h"
#include "nn/hash_sdf.h"
#include "nn/tensor.h"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace arcmesh {
namespace {

using nn::HashGridLevel;
using nn::HashSdf;

constexpr const char* kOperation = "evaluateHashSdfGpu";
constexpr const char* kGradientOperation = "accumulateHashSdfGradientsGpu";
constexpr std::int32_t kMaximumLevels =
    static_cast<std::int32_t>(nn::HashGridEncoder::kMaximumLevels);
constexpr std::int32_t kMaximumFeatures =
    static_cast<std::int32_t>(nn::HashGridEncoder::kMaximumFeatures);
// The residual width is fixed by the CPU class; the kernel has exactly that many hidden
// units, which is the one shape this slice hardcodes.
constexpr std::int32_t kHiddenWidth = static_cast<std::int32_t>(HashSdf::kHiddenWidth);
static_assert(HashSdf::kHiddenWidth == 16,
              "the device residual has one hidden width, the fixed one the CPU class documents");
constexpr std::int32_t kMaximumPilotPoints = static_cast<std::int32_t>(kMaxHashSdfBatch);
constexpr std::int32_t kMaximumGradientPoints =
    static_cast<std::int32_t>(kMaxHashSdfGradientBatch);
constexpr std::int32_t kPointsPerDispatch = 512;
constexpr std::int32_t kMaximumPendingDispatches = 2;
static_assert(kMaxHashSdfGradientBatch <= kPointsPerDispatch,
              "a backward batch is meant to be one dispatch, not a paced sequence");

// One level as the kernel addresses it: the CPU metadata plus where its table starts in
// the packed parameter buffer.
struct LevelParameters {
    std::int32_t resolution;
    std::int32_t verticesPerAxis;
    std::int32_t slots;
    std::int32_t dense;
    std::int32_t tableOffset;
};

// Everything the kernel needs beyond the point and the buffer, kept trivially copyable so
// it travels as one kernel argument. The level array is fixed size because a device
// kernel cannot take a host vector.
struct FieldParameters {
    std::int32_t levels;
    std::int32_t features;
    std::int32_t featureCount;
    std::int32_t featureWeightOffset;
    std::int32_t pointWeightOffset;
    std::int32_t hiddenBiasOffset;
    std::int32_t outputWeightOffset;
    std::int32_t outputBiasOffset;
    LevelParameters level[kMaximumLevels];
};

// --- device side: no exceptions, no host containers, FP32 only ---

// Bit-identical to the hash in nn/hash_grid.cpp: three prime multiplies, XOR-combined,
// then a murmur-style avalanche, all 32-bit unsigned with wraparound.
[[nodiscard]] inline std::uint32_t hashVertex(std::uint32_t x, std::uint32_t y, std::uint32_t z)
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

// Dense bijection or hash modulo the slot count, exactly as HashGridEncoder::vertexSlot.
[[nodiscard]] inline std::int32_t vertexSlot(const LevelParameters& level, std::int32_t x,
                                             std::int32_t y, std::int32_t z)
{
    if (level.dense != 0) {
        return x + level.verticesPerAxis * (y + level.verticesPerAxis * z);
    }
    const std::uint32_t hash = hashVertex(static_cast<std::uint32_t>(x),
                                          static_cast<std::uint32_t>(y),
                                          static_cast<std::uint32_t>(z));
    return static_cast<std::int32_t>(hash % static_cast<std::uint32_t>(level.slots));
}

// NaN-safe clamp into [0, upper], the same rule the CPU encoder applies to a coordinate.
[[nodiscard]] inline float clampToBox(float value, float upper)
{
    if (!(value > 0.0f)) {
        return 0.0f;
    }
    return value < upper ? value : upper;
}

// A point's cell and trilinear fraction on one level, computed once and shared by the
// forward gather and the backward scatter so the two cannot address different vertices.
struct CellAddress {
    std::int32_t cell[3];
    float fraction[3];
};

[[nodiscard]] inline CellAddress locateCell(const float* point, const LevelParameters& level)
{
    const float scale = static_cast<float>(level.resolution);
    CellAddress address{};
    for (std::int32_t axis = 0; axis < 3; ++axis) {
        const float grid = clampToBox(point[axis] * scale, scale);
        const auto truncated = static_cast<std::int32_t>(grid);
        address.cell[axis] = truncated < level.resolution ? truncated : level.resolution - 1;
        address.fraction[axis] = grid - static_cast<float>(address.cell[axis]);
    }
    return address;
}

// Trilinear weight of one corner: the fraction on the high side of each axis, one minus
// the fraction on the low side.
[[nodiscard]] inline float cornerWeight(const CellAddress& address, std::int32_t dx,
                                        std::int32_t dy, std::int32_t dz)
{
    return (dx != 0 ? address.fraction[0] : 1.0f - address.fraction[0]) *
           (dy != 0 ? address.fraction[1] : 1.0f - address.fraction[1]) *
           (dz != 0 ? address.fraction[2] : 1.0f - address.fraction[2]);
}

// Level-major [L * F] trilinear features of one point. The only gather in this file: the
// forward value and the backward activations both call it, so a feature cannot be
// interpolated one way for the value and another way for the gradient.
inline void gatherFeatures(const float* point, const float* parameters,
                           const FieldParameters& shape, float* features)
{
    for (std::int32_t index = 0; index < shape.featureCount; ++index) {
        features[index] = 0.0f;
    }
    for (std::int32_t levelIndex = 0; levelIndex < shape.levels; ++levelIndex) {
        const LevelParameters& level = shape.level[levelIndex];
        const CellAddress address = locateCell(point, level);
        float* destination = features + levelIndex * shape.features;
        for (std::int32_t corner = 0; corner < 8; ++corner) {
            const std::int32_t dxStep = corner & 1;
            const std::int32_t dyStep = (corner >> 1) & 1;
            const std::int32_t dzStep = (corner >> 2) & 1;
            const std::int32_t slot = vertexSlot(level, address.cell[0] + dxStep,
                                                 address.cell[1] + dyStep,
                                                 address.cell[2] + dzStep);
            const float* feature = parameters + level.tableOffset + slot * shape.features;
            const float weight = cornerWeight(address, dxStep, dyStep, dzStep);
            for (std::int32_t index = 0; index < shape.features; ++index) {
                destination[index] += weight * feature[index];
            }
        }
    }
}

// The fixed tanh residual's hidden units: tanh(Wf * features + Wp * point + b1).
inline void evaluateHidden(const float* point, const float* parameters,
                           const FieldParameters& shape, const float* features, float* hidden)
{
    for (std::int32_t unit = 0; unit < kHiddenWidth; ++unit) {
        float total = 0.0f;
        for (std::int32_t index = 0; index < shape.featureCount; ++index) {
            total += features[index] *
                     parameters[shape.featureWeightOffset + index * kHiddenWidth + unit];
        }
        for (std::int32_t axis = 0; axis < 3; ++axis) {
            total += point[axis] *
                     parameters[shape.pointWeightOffset + axis * kHiddenWidth + unit];
        }
        hidden[unit] = sycl::tanh(total + parameters[shape.hiddenBiasOffset + unit]);
    }
}

// The field at one point: sphere base plus the fixed tanh residual, in the CPU's order.
[[nodiscard]] inline float signedDistance(const float* point, const float* parameters,
                                          const FieldParameters& shape)
{
    const float dx = point[0] - HashSdf::kCenter;
    const float dy = point[1] - HashSdf::kCenter;
    const float dz = point[2] - HashSdf::kCenter;
    const float squared = dx * dx + dy * dy + dz * dz;
    // The CPU writes the root as exp(0.5 * log(...)); a single sqrt differs by rounding
    // only, which the parity bound covers.
    float value = sycl::sqrt(squared + HashSdf::kNormEpsilon) - HashSdf::kRadius;

    float features[kMaximumLevels * kMaximumFeatures];
    gatherFeatures(point, parameters, shape, features);
    float hidden[kHiddenWidth];
    evaluateHidden(point, parameters, shape, features, hidden);

    float residual = parameters[shape.outputBiasOffset];
    for (std::int32_t unit = 0; unit < kHiddenWidth; ++unit) {
        residual += hidden[unit] * parameters[shape.outputWeightOffset + unit];
    }
    return value + residual;
}

// One float32 add into a packed gradient buffer. Relaxed device scope is enough: the
// buffers are disjoint from every other kernel, and nothing reads them until the queue is
// drained for the read-back.
inline void atomicAdd(float* address, float value)
{
    sycl::atomic_ref<float, sycl::memory_order::relaxed, sycl::memory_scope::device,
                     sycl::access::address_space::global_space>
        target(*address);
    target.fetch_add(value, sycl::memory_order::relaxed);
}

// The reverse pass of one point, with `cotangent` the external d(loss)/d(sdf) there.
// The sphere term is a constant of the function, so this scatters into the tables and the
// five residual parameters only; the position has no gradient in this entry point.
inline void accumulatePointGradients(const float* point, float cotangent,
                                     const float* parameters, float* gradients,
                                     const FieldParameters& shape)
{
    float features[kMaximumLevels * kMaximumFeatures];
    gatherFeatures(point, parameters, shape, features);
    float hidden[kHiddenWidth];
    evaluateHidden(point, parameters, shape, features, hidden);

    // d/d(pre-activation) of one hidden unit, through the linear output projection and
    // the tanh derivative. This is the only place the chain rule enters; the rest are
    // products with forward values.
    float hiddenGradient[kHiddenWidth];
    for (std::int32_t unit = 0; unit < kHiddenWidth; ++unit) {
        const float value = hidden[unit];
        hiddenGradient[unit] = cotangent * parameters[shape.outputWeightOffset + unit] *
                               (1.0f - value * value);
    }

    atomicAdd(gradients + shape.outputBiasOffset, cotangent);
    for (std::int32_t unit = 0; unit < kHiddenWidth; ++unit) {
        const float gradient = hiddenGradient[unit];
        atomicAdd(gradients + shape.outputWeightOffset + unit, cotangent * hidden[unit]);
        atomicAdd(gradients + shape.hiddenBiasOffset + unit, gradient);
        for (std::int32_t axis = 0; axis < 3; ++axis) {
            atomicAdd(gradients + shape.pointWeightOffset + axis * kHiddenWidth + unit,
                      gradient * point[axis]);
        }
    }
    // One row at a time: the feature index is the outer loop and the 16 columns are one
    // contiguous run, which is also the layout the CPU accumulates per row. Keeping the
    // feature index outside the hidden-unit loop also matters for correctness: with the
    // feature loop innermost, IGC 2026.1 bounded it by featuresPerLevel instead of the
    // feature count and silently dropped the rows past the first level (measured: every
    // featureWeight gradient after row 1 read back as zero, while the table, pointWeight,
    // hiddenBias, outputWeight and outputBias blocks were exact, which is what identified
    // the loop nest rather than the addressing as the cause).
    for (std::int32_t index = 0; index < shape.featureCount; ++index) {
        const float feature = features[index];
        float* row = gradients + shape.featureWeightOffset + index * kHiddenWidth;
        for (std::int32_t unit = 0; unit < kHiddenWidth; ++unit) {
            atomicAdd(row + unit, hiddenGradient[unit] * feature);
        }
    }

    // d/d(feature) of the residual, then the trilinear scatter of that into the addressed
    // table rows. Collided vertices land on the same row and add, which is the correct
    // gradient for a shared row.
    float featureGradient[kMaximumLevels * kMaximumFeatures];
    for (std::int32_t index = 0; index < shape.featureCount; ++index) {
        float total = 0.0f;
        for (std::int32_t unit = 0; unit < kHiddenWidth; ++unit) {
            total += hiddenGradient[unit] *
                     parameters[shape.featureWeightOffset + index * kHiddenWidth + unit];
        }
        featureGradient[index] = total;
    }
    for (std::int32_t levelIndex = 0; levelIndex < shape.levels; ++levelIndex) {
        const LevelParameters& level = shape.level[levelIndex];
        const CellAddress address = locateCell(point, level);
        const float* levelGradient = featureGradient + levelIndex * shape.features;
        for (std::int32_t corner = 0; corner < 8; ++corner) {
            const std::int32_t dxStep = corner & 1;
            const std::int32_t dyStep = (corner >> 1) & 1;
            const std::int32_t dzStep = (corner >> 2) & 1;
            const std::int32_t slot = vertexSlot(level, address.cell[0] + dxStep,
                                                 address.cell[1] + dyStep,
                                                 address.cell[2] + dzStep);
            float* destination = gradients + level.tableOffset + slot * shape.features;
            const float weight = cornerWeight(address, dxStep, dyStep, dzStep);
            for (std::int32_t index = 0; index < shape.features; ++index) {
                atomicAdd(destination + index, weight * levelGradient[index]);
            }
        }
    }
}

// --- host side ---

void requireFiniteValues(const std::vector<float>& values, const char* message)
{
    for (const float value : values) {
        if (!std::isfinite(value)) {
            throw std::domain_error(message);
        }
    }
}

struct FieldPlan {
    FieldParameters shape{};
    std::vector<float> packed;
    // Where each parameter starts in `packed`, in parameters() order, so the backward
    // pass can slice one read-back buffer back onto the tensors.
    std::vector<std::int32_t> offsets;
};

[[nodiscard]] std::string shapeText(const nn::Tensor& tensor)
{
    return nn::detail::shapeTextFor(tensor.valid() ? tensor.shape() : nn::Shape{});
}

// The CPU parameter order, checked against the field's own metadata before anything is
// copied: the tables are exposed as mutable handles, so a replaced one has to fail here
// rather than index past the packed buffer in a kernel.
[[nodiscard]] FieldPlan requireField(HashSdf& field)
{
    const nn::HashGridEncoder& encoder = field.encoder();
    const std::vector<HashGridLevel>& levels = encoder.levels();
    const std::int64_t features = encoder.featuresPerLevel();
    if (levels.empty() || static_cast<std::int32_t>(levels.size()) > kMaximumLevels) {
        throw std::invalid_argument(std::string(kOperation) + ": the field has " +
                                    std::to_string(levels.size()) + " levels, expected 1.." +
                                    std::to_string(kMaximumLevels) + '.');
    }
    if (features < 1 || features > kMaximumFeatures) {
        throw std::invalid_argument(std::string(kOperation) + ": the field has " +
                                    std::to_string(features) + " features per level, expected 1.." +
                                    std::to_string(kMaximumFeatures) + '.');
    }
    const auto parameters = field.parameters();
    if (parameters.size() != levels.size() + 5) {
        throw std::invalid_argument(std::string(kOperation) +
                                    ": HashSdf parameter layout changed.");
    }

    FieldPlan plan;
    plan.shape.levels = static_cast<std::int32_t>(levels.size());
    plan.shape.features = static_cast<std::int32_t>(features);
    plan.shape.featureCount = plan.shape.levels * plan.shape.features;
    plan.offsets.reserve(parameters.size());
    std::int32_t offset = 0;
    for (std::size_t index = 0; index < levels.size(); ++index) {
        const HashGridLevel& level = levels[index];
        const nn::Tensor& table = *parameters[index];
        if (!table.valid() || table.shape() != nn::Shape{level.slots, features}) {
            throw std::invalid_argument(
                std::string(kOperation) + ": level " + std::to_string(index) + " table must be " +
                nn::detail::shapeTextFor(nn::Shape{level.slots, features}) + ", got " +
                shapeText(table) + '.');
        }
        nn::detail::requireFinite(table, kOperation);
        plan.shape.level[index] = {static_cast<std::int32_t>(level.resolution),
                                   static_cast<std::int32_t>(level.verticesPerAxis),
                                   static_cast<std::int32_t>(level.slots),
                                   level.dense ? 1 : 0, offset};
        plan.offsets.push_back(offset);
        plan.packed.insert(plan.packed.end(), table.data(), table.data() + table.numel());
        offset += static_cast<std::int32_t>(table.numel());
    }
    const nn::Shape shapes[] = {{plan.shape.featureCount, kHiddenWidth},
                                {3, kHiddenWidth},
                                {kHiddenWidth},
                                {kHiddenWidth, 1},
                                {1}};
    std::int32_t* const offsets[] = {&plan.shape.featureWeightOffset,
                                     &plan.shape.pointWeightOffset,
                                     &plan.shape.hiddenBiasOffset,
                                     &plan.shape.outputWeightOffset,
                                     &plan.shape.outputBiasOffset};
    for (int index = 0; index < 5; ++index) {
        const nn::Tensor& parameter = *parameters[levels.size() + static_cast<std::size_t>(index)];
        if (!parameter.valid() || parameter.shape() != shapes[index]) {
            throw std::invalid_argument(std::string(kOperation) + ": parameter " +
                                        std::to_string(levels.size() + index) + " must be " +
                                        nn::detail::shapeTextFor(shapes[index]) + ", got " +
                                        shapeText(parameter) + '.');
        }
        nn::detail::requireFinite(parameter, kOperation);
        *offsets[index] = offset;
        plan.offsets.push_back(offset);
        plan.packed.insert(plan.packed.end(), parameter.data(),
                           parameter.data() + parameter.numel());
        offset += static_cast<std::int32_t>(parameter.numel());
    }
    return plan;
}

// Shared position contract: (N, 3), 1..maximum, finite, closed unit box. The messages name
// the calling entry point, so the forward and the backward pass report their own batch cap.
void requirePositions(const nn::Tensor& normalizedPoints, std::int64_t maximum,
                      const char* operation)
{
    if (!normalizedPoints.valid() || normalizedPoints.rank() != 2 ||
        normalizedPoints.size(1) != 3) {
        throw std::invalid_argument(std::string(operation) +
                                    " expects (N, 3) normalized positions, got " +
                                    shapeText(normalizedPoints));
    }
    const std::int64_t count = normalizedPoints.size(0);
    if (count < 1 || count > maximum) {
        throw std::invalid_argument(std::string(operation) + " expects 1.." +
                                    std::to_string(maximum) + " positions per call, got " +
                                    std::to_string(count) + '.');
    }
    nn::detail::requireFinite(normalizedPoints, operation);
    const float* source = normalizedPoints.data();
    for (std::size_t index = 0; index < static_cast<std::size_t>(normalizedPoints.numel());
         ++index) {
        if (source[index] < 0.0f || source[index] > 1.0f) {
            throw std::invalid_argument(
                std::string(operation) + ": normalized position at element " +
                std::to_string(index) + " is outside the closed unit box [0, 1], got " +
                std::to_string(source[index]) + '.');
        }
    }
}

[[nodiscard]] std::vector<float> readBack(DeviceContext& context, Buffer<float>& source)
{
    std::vector<float> values(source.size());
    context.wait(context.submit(
        [&](sycl::handler& command, const float* device) {
            command.copy(device, values.data(), values.size());
        },
        source));
    return values;
}

} // namespace

nn::Tensor evaluateHashSdfGpu(DeviceContext& context, HashSdf& field,
                              const nn::Tensor& normalizedPoints)
{
    requirePositions(normalizedPoints, kMaximumPilotPoints, kOperation);
    const std::int64_t count = normalizedPoints.size(0);

    const FieldPlan plan = requireField(field);
    auto devicePoints = context.allocate<float>(static_cast<std::size_t>(count) * 3);
    auto deviceParameters = context.allocate<float>(plan.packed.size());
    auto deviceDistances = context.allocate<float>(static_cast<std::size_t>(count));
    context.wait(context.submit([&](sycl::handler& command, float* target) {
        command.copy(normalizedPoints.data(), target, static_cast<std::size_t>(count) * 3);
    }, devicePoints));
    context.wait(context.submit([&](sycl::handler& command, float* target) {
        command.copy(plan.packed.data(), target, plan.packed.size());
    }, deviceParameters));

    // Bounded dispatches: one work item per point, at most two in flight, drained before
    // anything waits on the host.
    const auto total = static_cast<std::int32_t>(count);
    const FieldParameters shape = plan.shape;
    std::size_t pending = 0;
    for (std::int32_t first = 0; first < total; first += kPointsPerDispatch) {
        const std::int32_t chunk = std::min(kPointsPerDispatch, total - first);
        const auto event = context.submit(
            [=](sycl::handler& command, const float* pointBuffer,
                const float* parameterBuffer, float* distanceBuffer) {
                command.parallel_for(
                    sycl::range<1>{static_cast<std::size_t>(chunk)}, [=](sycl::id<1> item) {
                        const auto index = first + static_cast<std::int32_t>(item[0]);
                        const float value =
                            signedDistance(pointBuffer + index * 3, parameterBuffer, shape);
                        distanceBuffer[index] =
                            sycl::isfinite(value) ? value
                                                  : std::numeric_limits<float>::quiet_NaN();
                    });
            },
            devicePoints, deviceParameters, deviceDistances);
        if (++pending == kMaximumPendingDispatches || first + chunk == total) {
            // The queue is in order, so waiting for the last event drains this batch.
            context.wait(event);
            pending = 0;
        }
    }

    std::vector<float> distances = readBack(context, deviceDistances);
    requireFiniteValues(distances, "Non-finite A770 signed distance.");
    return nn::Tensor::fromData({count, 1}, std::move(distances));
}

void accumulateHashSdfGradientsGpu(DeviceContext& context, HashSdf& field,
                                   const nn::Tensor& normalizedPoints, const nn::Tensor& dSdf)
{
    requirePositions(normalizedPoints, kMaximumGradientPoints, kGradientOperation);
    const std::int64_t count = normalizedPoints.size(0);
    if (!dSdf.valid() || dSdf.rank() != 2 || dSdf.size(0) != count || dSdf.size(1) != 1) {
        throw std::invalid_argument(std::string(kGradientOperation) +
                                    " expects a (N, 1) cotangent matching the positions, got " +
                                    shapeText(dSdf) + " for " + std::to_string(count) +
                                    " positions.");
    }
    nn::detail::requireFinite(dSdf, kGradientOperation);

    const FieldPlan plan = requireField(field);
    auto devicePoints = context.allocate<float>(static_cast<std::size_t>(count) * 3);
    auto deviceCotangents = context.allocate<float>(static_cast<std::size_t>(count));
    auto deviceParameters = context.allocate<float>(plan.packed.size());
    auto deviceGradients = context.allocate<float>(plan.packed.size());
    // The scatter is additive, so every gradient slot starts at zero. These are at most a
    // few thousand floats, and the initial values are host data like the parameters.
    const std::vector<float> zeros(plan.packed.size(), 0.0f);
    context.wait(context.submit([&](sycl::handler& command, float* target) {
        command.copy(normalizedPoints.data(), target, static_cast<std::size_t>(count) * 3);
    }, devicePoints));
    context.wait(context.submit([&](sycl::handler& command, float* target) {
        command.copy(dSdf.data(), target, static_cast<std::size_t>(count));
    }, deviceCotangents));
    context.wait(context.submit([&](sycl::handler& command, float* target) {
        command.copy(plan.packed.data(), target, plan.packed.size());
    }, deviceParameters));
    context.wait(context.submit([&](sycl::handler& command, float* target) {
        command.copy(zeros.data(), target, zeros.size());
    }, deviceGradients));

    // One dispatch for the whole bounded batch: one work item per point recomputes its
    // forward activations from the tested gather and MLP, then atomically scatters its
    // contribution. The queue is drained before the read-back.
    const auto total = static_cast<std::int32_t>(count);
    const FieldParameters shape = plan.shape;
    context.wait(context.submit(
        [=](sycl::handler& command, const float* pointBuffer, const float* cotangentBuffer,
            const float* parameterBuffer, float* gradientBuffer) {
            command.parallel_for(
                sycl::range<1>{static_cast<std::size_t>(total)}, [=](sycl::id<1> item) {
                    const auto index = static_cast<std::int32_t>(item[0]);
                    accumulatePointGradients(pointBuffer + index * 3, cotangentBuffer[index],
                                             parameterBuffer, gradientBuffer, shape);
                });
        },
        devicePoints, deviceCotangents, deviceParameters, deviceGradients));

    const std::vector<float> gradients = readBack(context, deviceGradients);
    requireFiniteValues(gradients, "Non-finite A770 parameter gradient.");

    // Only now, with a finite read-back in hand, is anything added to the parameters. The
    // packed order is parameters() order, so each slice lands on its own tensor.
    const auto parameters = field.parameters();
    for (std::size_t index = 0; index < parameters.size(); ++index) {
        nn::Tensor& parameter = *parameters[index];
        if (!parameter.requiresGrad()) {
            continue;
        }
        const auto start = static_cast<std::size_t>(plan.offsets[index]);
        const auto length = static_cast<std::size_t>(parameter.numel());
        parameter.accumulateGrad(
            std::vector<float>(gradients.begin() + static_cast<std::ptrdiff_t>(start),
                               gradients.begin() +
                                   static_cast<std::ptrdiff_t>(start + length)));
    }
}

} // namespace arcmesh
