#include "gpu/conv_stage.h"
#include "gpu/descriptor.h"

#include "nn/descriptor.h"
#include "nn/tensor.h"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace arcmesh {
namespace {

using nn::RgbPatchEncoder;

constexpr std::int32_t kInputChannels =
    static_cast<std::int32_t>(RgbPatchEncoder::kInputChannels);
constexpr std::int32_t kHiddenChannels =
    static_cast<std::int32_t>(RgbPatchEncoder::kHiddenChannels);
constexpr std::int32_t kDescriptorWidth =
    static_cast<std::int32_t>(RgbPatchEncoder::kDescriptorWidth);
constexpr std::int32_t kKernelExtent = static_cast<std::int32_t>(RgbPatchEncoder::kKernelExtent);
constexpr std::int32_t kPadding = static_cast<std::int32_t>(RgbPatchEncoder::kPadding);
constexpr std::int32_t kKernelArea = kKernelExtent * kKernelExtent;
constexpr float kNormalizationEpsilon = RgbPatchEncoder::kNormalizationEpsilon;

constexpr std::size_t kFirstBias = kHiddenChannels * kInputChannels * kKernelExtent * kKernelExtent;
constexpr std::size_t kSecondWeight = kFirstBias + kHiddenChannels;
constexpr std::size_t kSecondBias =
    kSecondWeight + kDescriptorWidth * kHiddenChannels * kKernelExtent * kKernelExtent;
constexpr std::size_t kParameterCount = kSecondBias + kDescriptorWidth;

// The shared stages take their window geometry from gpu/conv_stage.h, so the encoder
// constants above must describe the same 3x3/pad-1 cross-correlation.
static_assert(kKernelExtent == gpu_detail::kConvKernelExtent &&
              kPadding == gpu_detail::kConvPadding && kKernelArea == gpu_detail::kConvKernelArea);

// One patch batch as the stages see it. `samples` is 2N for a paired step.
struct PatchShape {
    std::int32_t samples;
    std::int32_t height;
    std::int32_t width;
};

[[nodiscard]] PatchShape requirePatches(const nn::Tensor& patches, const char* operation)
{
    if (!patches.valid() || patches.rank() != 4 || patches.size(1) != kInputChannels ||
        patches.size(0) < 1 || patches.size(0) > kMaxGpuPatchCount || patches.size(2) < 1 ||
        patches.size(2) > kMaxGpuPatchExtent || patches.size(3) < 1 ||
        patches.size(3) > kMaxGpuPatchExtent) {
        throw std::invalid_argument(std::string(operation) +
                                    " expects (N, 3, H, W) with 1 <= N <= 32 and 1 <= H, W <= 11.");
    }
    nn::detail::requireFinite(patches, operation);
    return {static_cast<std::int32_t>(patches.size(0)), static_cast<std::int32_t>(patches.size(2)),
            static_cast<std::int32_t>(patches.size(3))};
}

// The four trainable tensors in forward order, packed into the single device buffer
// the stages read. Throws before any device work if the encoder's layout or values
// are not the ones the kernels index.
[[nodiscard]] std::vector<float> requireParameters(RgbPatchEncoder& encoder, const char* operation)
{
    const nn::Shape shapes[] = {{kHiddenChannels, kInputChannels, kKernelExtent, kKernelExtent},
                                {kHiddenChannels},
                                {kDescriptorWidth, kHiddenChannels, kKernelExtent, kKernelExtent},
                                {kDescriptorWidth}};
    std::vector<float> packed;
    packed.reserve(kParameterCount);
    const auto parameters = encoder.parameters();
    if (parameters.size() != std::size(shapes)) {
        throw std::invalid_argument("RgbPatchEncoder parameter layout changed.");
    }
    for (std::size_t i = 0; i < parameters.size(); ++i) {
        const nn::Tensor& parameter = *parameters[i];
        if (!parameter.valid() || parameter.shape() != shapes[i]) {
            throw std::invalid_argument("RgbPatchEncoder parameter shape changed.");
        }
        nn::detail::requireFinite(parameter, operation);
        packed.insert(packed.end(), parameter.data(), parameter.data() + parameter.numel());
    }
    return packed;
}

void requireFiniteValues(const std::vector<float>& values, const char* message)
{
    for (const float value : values) {
        if (!std::isfinite(value)) {
            throw std::domain_error(message);
        }
    }
}


inline float poolAndNorm(const float* sampleFeatures, std::int32_t planes, float* pooled)
{
    const float scale = 1.0f / static_cast<float>(planes);
    float energy = 0.0f;
    for (std::int32_t channel = 0; channel < kDescriptorWidth; ++channel) {
        const float* plane = sampleFeatures + channel * planes;
        float total = 0.0f;
        for (std::int32_t index = 0; index < planes; ++index) {
            total += plane[index];
        }
        pooled[channel] = total * scale;
        energy += pooled[channel] * pooled[channel];
    }
    return sycl::sqrt(energy + kNormalizationEpsilon);
}

inline void poolRow(const float* features, std::int32_t sample, std::int32_t planes,
                    float* descriptor)
{
    float pooled[kDescriptorWidth];
    const float root = poolAndNorm(features + sample * kDescriptorWidth * planes, planes, pooled);
    for (std::int32_t channel = 0; channel < kDescriptorWidth; ++channel) {
        descriptor[channel] = pooled[channel] / root;
    }
}

// The conv stages are shared with the T032 refiner; see gpu/conv_stage.h. The alias
// and the using-declarations keep every call site below reading as it did.
using StageShape = gpu_detail::ConvStageShape;
using gpu_detail::runConvInputGradient;
using gpu_detail::runConvParameterGradients;
using gpu_detail::runConvStage;


void runPoolStage(DeviceContext& context, std::int32_t samples, std::int32_t planes,
                  Buffer<float>& features, Buffer<float>& descriptors)
{
    context.wait(context.submit(
        [=](sycl::handler& command, const float* source, float* destination) {
            command.parallel_for(sycl::range<1>{static_cast<std::size_t>(samples)}, [=](sycl::id<1> item) {
                const auto sample = static_cast<std::int32_t>(item[0]);
                poolRow(source, sample, planes, destination + sample * kDescriptorWidth);
            });
        },
        features, descriptors));
}

// Keep forward activations on device for the backward pass.
struct ForwardState {
    Buffer<float> patches;
    Buffer<float> parameters;
    Buffer<float> hidden;
    Buffer<float> features;
    Buffer<float> descriptors;
};

ForwardState runForward(DeviceContext& context, const nn::Tensor& patches,
                        const std::vector<float>& packedParameters, PatchShape shape)
{
    const std::int32_t planes = shape.height * shape.width;
    const std::size_t inputCount =
        static_cast<std::size_t>(shape.samples) * kInputChannels * planes;
    const std::size_t hiddenCount = static_cast<std::size_t>(shape.samples) * kHiddenChannels * planes;
    const std::size_t featureCount =
        static_cast<std::size_t>(shape.samples) * kDescriptorWidth * planes;
    const std::size_t descriptorCount = static_cast<std::size_t>(shape.samples) * kDescriptorWidth;

    ForwardState state{context.allocate<float>(inputCount),
                       context.allocate<float>(packedParameters.size()),
                       context.allocate<float>(hiddenCount), context.allocate<float>(featureCount),
                       context.allocate<float>(descriptorCount)};

    context.submit([&](sycl::handler& command, float* target) {
        command.copy(patches.data(), target, inputCount);
    }, state.patches);
    context.wait(context.submit([&](sycl::handler& command, float* target) {
        command.copy(packedParameters.data(), target, packedParameters.size());
    }, state.parameters));

    runConvStage(context, {shape.samples, kInputChannels, kHiddenChannels, shape.height, shape.width},
                 state.patches, state.parameters, 0, kFirstBias, state.hidden);
    runConvStage(context, {shape.samples, kHiddenChannels, kDescriptorWidth, shape.height, shape.width},
                 state.hidden, state.parameters, kSecondWeight, kSecondBias, state.features);
    runPoolStage(context, shape.samples, planes, state.features, state.descriptors);
    return state;
}

std::vector<float> readBack(DeviceContext& context, Buffer<float>& source)
{
    std::vector<float> values(source.size());
    context.wait(context.submit(
        [&](sycl::handler& command, const float* device) {
            command.copy(device, values.data(), values.size());
        },
        source));
    return values;
}

// dPooled = (dDescriptor - descriptor * dot(dDescriptor, descriptor)) / norm.
// Divide again by the spatial size when broadcasting through the mean.
inline void poolRowBackward(const float* features, const float* dDescriptor, std::int32_t sample,
                            std::int32_t planes, float* dFeatures)
{
    const float* sampleFeatures = features + sample * kDescriptorWidth * planes;
    const float* sampleGradient = dDescriptor + sample * kDescriptorWidth;
    const float scale = 1.0f / static_cast<float>(planes);
    float pooled[kDescriptorWidth];
    const float root = poolAndNorm(sampleFeatures, planes, pooled);
    float alignment = 0.0f;
    for (std::int32_t channel = 0; channel < kDescriptorWidth; ++channel) {
        alignment += sampleGradient[channel] * (pooled[channel] / root);
    }
    float* sampleFeaturesGradient = dFeatures + sample * kDescriptorWidth * planes;
    for (std::int32_t channel = 0; channel < kDescriptorWidth; ++channel) {
        const float broadcast =
            ((sampleGradient[channel] - (pooled[channel] / root) * alignment) / root) * scale;
        float* plane = sampleFeaturesGradient + channel * planes;
        for (std::int32_t index = 0; index < planes; ++index) {
            plane[index] = broadcast;
        }
    }
}

void runPoolBackward(DeviceContext& context, std::int32_t samples, std::int32_t planes,
                     Buffer<float>& features, Buffer<float>& dDescriptors,
                     Buffer<float>& dFeatures)
{
    context.wait(context.submit(
        [=](sycl::handler& command, const float* source, const float* gradient,
            float* destination) {
            command.parallel_for(sycl::range<1>{static_cast<std::size_t>(samples)},
                                 [=](sycl::id<1> item) {
                                     const auto sample = static_cast<std::int32_t>(item[0]);
                                     poolRowBackward(source, gradient, sample, planes, destination);
                                 });
        },
        features, dDescriptors, dFeatures));
}

} // namespace

namespace gpu_detail {

// Slice bounds: one submission covers at most this many output items, and at most two
// submissions are in flight before the queue is drained. See gpu/runtime.h for why a
// drained launch is the unit that starves the desktop.
constexpr std::size_t kMaxItemsPerLaunch = 16384;
constexpr std::size_t kMaxPendingLaunches = 2;

inline float convolvePixel(const float* input, std::int32_t sample, std::int32_t inChannels,
                           std::int32_t height, std::int32_t width, const float* weight,
                           std::int32_t outChannel, std::int32_t y, std::int32_t x, float bias)
{
    const std::int32_t planes = height * width;
    const float* sampleInput = input + sample * inChannels * planes;
    const float* filter = weight + outChannel * inChannels * kConvKernelExtent * kConvKernelExtent;
    float total = bias;
    for (std::int32_t channel = 0; channel < inChannels; ++channel) {
        const float* plane = sampleInput + channel * planes;
        const float* filterPlane = filter + channel * kConvKernelExtent * kConvKernelExtent;
        for (std::int32_t ky = 0; ky < kConvKernelExtent; ++ky) {
            const std::int32_t iy = y + ky - kConvPadding;
            if (iy < 0 || iy >= height) {
                continue;
            }
            for (std::int32_t kx = 0; kx < kConvKernelExtent; ++kx) {
                const std::int32_t ix = x + kx - kConvPadding;
                if (ix < 0 || ix >= width) {
                    continue;
                }
                total += plane[iy * width + ix] * filterPlane[ky * kConvKernelExtent + kx];
            }
        }
    }
    return total;
}

void runConvStage(DeviceContext& context, ConvStageShape shape, Buffer<float>& input,
                  Buffer<float>& parameters, std::size_t weightOffset, std::size_t biasOffset,
                  Buffer<float>& output, bool activation)
{
    const std::int32_t planes = shape.height * shape.width;
    const std::size_t items =
        static_cast<std::size_t>(shape.samples) * shape.outChannels * planes;
    std::size_t pending = 0;
    for (std::size_t first = 0; first < items; first += kMaxItemsPerLaunch) {
        const std::size_t count = std::min(kMaxItemsPerLaunch, items - first);
        const auto offset = static_cast<std::int32_t>(first);
        const auto event = context.submit(
            [=](sycl::handler& command, const float* source, const float* packed, float* destination) {
                command.parallel_for(sycl::range<1>{count}, [=](sycl::id<1> item) {
                    const auto index = offset + static_cast<std::int32_t>(item[0]);
                    const std::int32_t channelSize = shape.outChannels * planes;
                    const std::int32_t sample = index / channelSize;
                    const std::int32_t within = index % channelSize;
                    const std::int32_t channel = within / planes;
                    const std::int32_t position = within % planes;
                    const float value = convolvePixel(source, sample, shape.inChannels, shape.height,
                                                      shape.width, packed + weightOffset, channel,
                                                      position / shape.width, position % shape.width,
                                                      packed[biasOffset + channel]);
                    destination[index] = sycl::isfinite(value)
                                             ? (activation ? sycl::tanh(value) : value)
                                             : std::numeric_limits<float>::quiet_NaN();
                });
            },
            input, parameters, output);
        if (++pending == kMaxPendingLaunches || first + count == items) {
            // The queue is in order; waiting for the last event drains this batch.
            context.wait(event);
            pending = 0;
        }
    }
}

// The tanh derivative is folded into every kernel that reads a layer's output, so
// neither layer needs a separate pre-activation gradient buffer. A linear output layer
// passes activation = false and every one of these reductions is the identity.
inline float tanhGradient(float value, float gradient, bool activation)
{
    return activation ? gradient * (1.0f - value * value) : gradient;
}

// The input gradient uses transposed taps: a contribution to (y, x) comes from
// output (y + padding - ky, x + padding - kx).
void runConvInputGradient(DeviceContext& context, ConvStageShape shape, Buffer<float>& layerOutput,
                          Buffer<float>& dActivation, Buffer<float>& parameters,
                          std::size_t weightOffset, Buffer<float>& dInput, bool activation)
{
    const std::int32_t planes = shape.height * shape.width;
    const std::int32_t outSampleStride = shape.outChannels * planes;
    const std::int32_t inSampleStride = shape.inChannels * planes;
    const std::size_t inputItems = static_cast<std::size_t>(shape.samples) * inSampleStride;
    std::size_t pending = 0;
    for (std::size_t first = 0; first < inputItems; first += kMaxItemsPerLaunch) {
        const std::size_t count = std::min(kMaxItemsPerLaunch, inputItems - first);
        const auto offset = static_cast<std::int32_t>(first);
        const auto event = context.submit(
            [=](sycl::handler& command, const float* dOutput, const float* output,
                const float* packed, float* destination) {
                command.parallel_for(sycl::range<1>{count}, [=](sycl::id<1> item) {
                    const auto index = offset + static_cast<std::int32_t>(item[0]);
                    const std::int32_t sample = index / inSampleStride;
                    const std::int32_t within = index % inSampleStride;
                    const std::int32_t channel = within / planes;
                    const std::int32_t position = within % planes;
                    const std::int32_t y = position / shape.width;
                    const std::int32_t x = position % shape.width;
                    float total = 0.0f;
                    for (std::int32_t outChannel = 0; outChannel < shape.outChannels; ++outChannel) {
                        const std::int32_t planeOffset = sample * outSampleStride + outChannel * planes;
                        const float* dPlane = dOutput + planeOffset;
                        const float* plane = output + planeOffset;
                        const float* filter =
                            packed + weightOffset + (outChannel * shape.inChannels + channel) * kConvKernelArea;
                        for (std::int32_t ky = 0; ky < kConvKernelExtent; ++ky) {
                            const std::int32_t iy = y + kConvPadding - ky;
                            if (iy < 0 || iy >= shape.height) {
                                continue;
                            }
                            for (std::int32_t kx = 0; kx < kConvKernelExtent; ++kx) {
                                const std::int32_t ix = x + kConvPadding - kx;
                                if (ix < 0 || ix >= shape.width) {
                                    continue;
                                }
                                const std::int32_t tap = iy * shape.width + ix;
                                total += tanhGradient(plane[tap], dPlane[tap], activation) *
                                         filter[ky * kConvKernelExtent + kx];
                            }
                        }
                    }
                    destination[index] = total;
                });
            },
            dActivation, layerOutput, parameters, dInput);
        if (++pending == kMaxPendingLaunches || first + count == inputItems) {
            context.wait(event);
            pending = 0;
        }
    }
}

// Each item reduces one weight or bias over the batch without atomics.
void runConvParameterGradients(DeviceContext& context, ConvStageShape shape, Buffer<float>& input,
                               Buffer<float>& layerOutput, Buffer<float>& dActivation,
                               Buffer<float>& parameterGradients, std::size_t weightOffset,
                               std::size_t biasOffset, bool activation)
{
    const std::int32_t planes = shape.height * shape.width;
    const std::int32_t outSampleStride = shape.outChannels * planes;
    const std::int32_t inSampleStride = shape.inChannels * planes;
    const std::size_t weightItems =
        static_cast<std::size_t>(shape.outChannels) * shape.inChannels * kConvKernelArea;
    const std::size_t gradientItems = weightItems + static_cast<std::size_t>(shape.outChannels);
    context.wait(context.submit(
        [=](sycl::handler& command, const float* dOutput, const float* output,
            const float* layerInput, float* packed) {
            command.parallel_for(sycl::range<1>{gradientItems}, [=](sycl::id<1> item) {
                const auto index = static_cast<std::int32_t>(item[0]);
                float total = 0.0f;
                if (static_cast<std::size_t>(index) < weightItems) {
                    const std::int32_t outChannel = index / (shape.inChannels * kConvKernelArea);
                    const std::int32_t residual = index % (shape.inChannels * kConvKernelArea);
                    const std::int32_t channel = residual / kConvKernelArea;
                    const std::int32_t ky = (residual % kConvKernelArea) / kConvKernelExtent;
                    const std::int32_t kx = residual % kConvKernelExtent;
                    for (std::int32_t sample = 0; sample < shape.samples; ++sample) {
                        const std::int32_t planeOffset = sample * outSampleStride + outChannel * planes;
                        const float* dPlane = dOutput + planeOffset;
                        const float* plane = output + planeOffset;
                        const float* inPlane = layerInput + sample * inSampleStride + channel * planes;
                        for (std::int32_t y = 0; y < shape.height; ++y) {
                            const std::int32_t iy = y + ky - kConvPadding;
                            if (iy < 0 || iy >= shape.height) {
                                continue;
                            }
                            for (std::int32_t x = 0; x < shape.width; ++x) {
                                const std::int32_t ix = x + kx - kConvPadding;
                                if (ix < 0 || ix >= shape.width) {
                                    continue;
                                }
                                total += tanhGradient(plane[y * shape.width + x],
                                                      dPlane[y * shape.width + x], activation) *
                                         inPlane[iy * shape.width + ix];
                            }
                        }
                    }
                    packed[weightOffset + static_cast<std::size_t>(index)] = total;
                } else {
                    const std::int32_t outChannel = static_cast<std::int32_t>(
                        static_cast<std::size_t>(index) - weightItems);
                    for (std::int32_t sample = 0; sample < shape.samples; ++sample) {
                        const std::int32_t planeOffset = sample * outSampleStride + outChannel * planes;
                        const float* dPlane = dOutput + planeOffset;
                        const float* plane = output + planeOffset;
                        for (std::int32_t tap = 0; tap < planes; ++tap) {
                            total += tanhGradient(plane[tap], dPlane[tap], activation);
                        }
                    }
                    packed[biasOffset + static_cast<std::size_t>(outChannel)] = total;
                }
            });
        },
        dActivation, layerOutput, input, parameterGradients));
}

} // namespace gpu_detail

nn::Tensor encodeRgbPatchesGpu(DeviceContext& context, const nn::Tensor& patches,
                               nn::RgbPatchEncoder& encoder)
{
    const PatchShape shape = requirePatches(patches, "encodeRgbPatchesGpu");
    const std::vector<float> packed = requireParameters(encoder, "encodeRgbPatchesGpu");
    auto state = runForward(context, patches, packed, shape);

    const auto result = nn::Tensor::fromData(
        {shape.samples, kDescriptorWidth}, readBack(context, state.descriptors));
    nn::detail::requireFinite(result, "encodeRgbPatchesGpu");
    return result;
}

float differentiateRgbPatchPairsGpu(DeviceContext& context, const nn::Tensor& first,
                                    const nn::Tensor& second, nn::RgbPatchEncoder& encoder,
                                    float temperature)
{
    constexpr const char* kOperation = "differentiateRgbPatchPairsGpu";
    if (!std::isfinite(temperature) || temperature <= 0.0f) {
        throw std::invalid_argument(std::string(kOperation) +
                                    ": temperature must be finite and positive.");
    }
    const PatchShape firstShape = requirePatches(first, kOperation);
    const PatchShape secondShape = requirePatches(second, kOperation);
    if (firstShape.samples != secondShape.samples || firstShape.height != secondShape.height ||
        firstShape.width != secondShape.width) {
        throw std::invalid_argument(std::string(kOperation) +
                                    ": both batches must have the same shape.");
    }
    if (firstShape.samples < 2 || firstShape.samples > kMaxGpuPairCount) {
        throw std::invalid_argument(std::string(kOperation) + " expects 2 <= pairs <= " +
                                    std::to_string(kMaxGpuPairCount) + '.');
    }
    const std::vector<float> packed = requireParameters(encoder, kOperation);

    // One forward over both views: the host concatenates them, so the descriptors
    // arrive as 2N rows and the loss below needs no second set of activations.
    const std::int32_t planes = firstShape.height * firstShape.width;
    const std::size_t patchValues = static_cast<std::size_t>(kInputChannels) * planes;
    const std::size_t pairValues = static_cast<std::size_t>(firstShape.samples) * patchValues;
    std::vector<float> combined(2 * pairValues);
    std::copy_n(first.data(), pairValues, combined.data());
    std::copy_n(second.data(), pairValues, combined.data() + pairValues);
    const PatchShape shape{2 * firstShape.samples, firstShape.height, firstShape.width};
    const nn::Tensor batch = nn::Tensor::fromData(
        {shape.samples, kInputChannels, shape.height, shape.width}, std::move(combined));
    auto state = runForward(context, batch, packed, shape);

    std::vector<float> descriptors = readBack(context, state.descriptors);
    requireFiniteValues(descriptors, "Non-finite A770 descriptor.");

    // Reuse T030 for the small contrastive loss and its descriptor gradients.
    const std::size_t descriptorCount =
        static_cast<std::size_t>(firstShape.samples) * kDescriptorWidth;
    nn::Tensor firstLeaf = nn::Tensor::fromData(
        {firstShape.samples, kDescriptorWidth},
        std::vector<float>(descriptors.data(), descriptors.data() + descriptorCount), true);
    nn::Tensor secondLeaf = nn::Tensor::fromData(
        {firstShape.samples, kDescriptorWidth},
        std::vector<float>(descriptors.data() + descriptorCount, descriptors.data() + 2 * descriptorCount),
        true);
    nn::Tensor loss = nn::symmetricInfoNce(firstLeaf, secondLeaf, temperature);
    const float value = loss.item();
    if (!std::isfinite(value)) {
        throw std::domain_error(std::string(kOperation) + ": non-finite loss.");
    }
    loss.backward();
    std::vector<float> descriptorGradients(2 * descriptorCount);
    std::copy_n(firstLeaf.grad().data(), descriptorCount, descriptorGradients.data());
    std::copy_n(secondLeaf.grad().data(), descriptorCount,
                descriptorGradients.data() + descriptorCount);
    requireFiniteValues(descriptorGradients, "Non-finite gradient from the descriptor loss.");

    auto deviceDescriptorGradients = context.allocate<float>(descriptorGradients.size());
    auto deviceFeatureGradients = context.allocate<float>(
        static_cast<std::size_t>(shape.samples) * kDescriptorWidth * planes);
    auto deviceHiddenGradients = context.allocate<float>(
        static_cast<std::size_t>(shape.samples) * kHiddenChannels * planes);
    auto deviceParameterGradients = context.allocate<float>(kParameterCount);

    context.wait(context.submit([&](sycl::handler& command, float* target) {
        command.copy(descriptorGradients.data(), target, descriptorGradients.size());
    }, deviceDescriptorGradients));

    runPoolBackward(context, shape.samples, planes, state.features, deviceDescriptorGradients,
                    deviceFeatureGradients);
    const StageShape secondLayer{shape.samples, kHiddenChannels, kDescriptorWidth, shape.height, shape.width};
    runConvInputGradient(context, secondLayer, state.features, deviceFeatureGradients,
                         state.parameters, kSecondWeight, deviceHiddenGradients);
    runConvParameterGradients(context, secondLayer, state.hidden, state.features,
                              deviceFeatureGradients, deviceParameterGradients, kSecondWeight, kSecondBias);
    const StageShape firstLayer{shape.samples, kInputChannels, kHiddenChannels, shape.height, shape.width};
    runConvParameterGradients(context, firstLayer, state.patches, state.hidden, deviceHiddenGradients,
                              deviceParameterGradients, 0, kFirstBias);

    const std::vector<float> parameterGradients = readBack(context, deviceParameterGradients);
    requireFiniteValues(parameterGradients, "Non-finite A770 parameter gradient.");
    const std::size_t gradientOffsets[] = {0, kFirstBias, kSecondWeight, kSecondBias};
    const auto parameters = encoder.parameters();
    for (std::size_t i = 0; i < parameters.size(); ++i) {
        const std::size_t count = static_cast<std::size_t>(parameters[i]->numel());
        const float* start = parameterGradients.data() + gradientOffsets[i];
        parameters[i]->accumulateGrad(std::vector<float>(start, start + count));
    }
    return value;
}

} // namespace arcmesh
