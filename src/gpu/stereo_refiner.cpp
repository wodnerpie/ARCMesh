#include "gpu/stereo_refiner.h"

#include "gpu/conv_stage.h"
#include "nn/stereo_refiner.h"
#include "nn/tensor.h"

#include <sycl/sycl.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace arcmesh {
namespace {

using nn::StereoRefiner;

constexpr std::int32_t kEvidenceChannels =
    static_cast<std::int32_t>(StereoRefiner::kEvidenceChannels);
constexpr std::int32_t kHiddenChannels = static_cast<std::int32_t>(StereoRefiner::kHiddenChannels);
constexpr std::int32_t kMaximumExtent = static_cast<std::int32_t>(StereoRefiner::kMaximumExtent);
constexpr std::int32_t kKernelArea = gpu_detail::kConvKernelArea;

// Packed layout of the four trainable tensors in forward order: evidence weight
// (8, 6, 3, 3), evidence bias (8), update weight (1, 8, 3, 3), update bias (1). The
// parameter-gradient stages write at the same offsets, so one device buffer holds both
// the weights the forward reads and the gradients the backward produces.
constexpr std::size_t kEvidenceWeight = 0;
constexpr std::size_t kEvidenceBias = kHiddenChannels * kEvidenceChannels * kKernelArea;
constexpr std::size_t kUpdateWeight = kEvidenceBias + kHiddenChannels;
constexpr std::size_t kUpdateBias = kUpdateWeight + kHiddenChannels * kKernelArea;
constexpr std::size_t kParameterCount = kUpdateBias + 1;

// One reference grid as the stages see it. A step covers a single tile, so the batch
// axis of every stage is 1.
struct Grid {
    std::int32_t height;
    std::int32_t width;
};

// Both inputs are checked here, before any device work, against the contract the CPU
// reference publishes. The initial depth's projectability is left to applyUpdate, which
// already owns that rule.
[[nodiscard]] Grid requireGrid(const nn::Tensor& evidence, const nn::Tensor& initialDepth,
                               const char* operation)
{
    if (!evidence.valid() || evidence.rank() != 3 ||
        evidence.size(0) != StereoRefiner::kEvidenceChannels || evidence.size(1) < 1 ||
        evidence.size(1) > kMaximumExtent || evidence.size(2) < 1 ||
        evidence.size(2) > kMaximumExtent) {
        throw std::invalid_argument(
            std::string(operation) + " expects (6, H, W) with 1 <= H, W <= " +
            std::to_string(kMaximumExtent) + ", got " +
            nn::detail::shapeTextFor(evidence.valid() ? evidence.shape() : nn::Shape{}));
    }
    nn::detail::requireFinite(evidence, operation);
    const auto height = static_cast<std::int32_t>(evidence.size(1));
    const auto width = static_cast<std::int32_t>(evidence.size(2));
    if (!initialDepth.valid() || initialDepth.rank() != 2 ||
        initialDepth.shape() != nn::Shape{height, width}) {
        throw std::invalid_argument(
            std::string(operation) + " expects the (H, W) grid " +
            nn::detail::shapeTextFor(nn::Shape{height, width}) + ", got " +
            nn::detail::shapeTextFor(initialDepth.valid() ? initialDepth.shape() : nn::Shape{}));
    }
    nn::detail::requireFinite(initialDepth, operation);
    return {height, width};
}

// The four trainable tensors in one host buffer, after checking that the refiner is
// still laid out exactly as the kernels index it.
[[nodiscard]] std::vector<float> requireParameters(StereoRefiner& refiner, const char* operation)
{
    const nn::Shape shapes[] = {
        {kHiddenChannels, kEvidenceChannels, gpu_detail::kConvKernelExtent,
         gpu_detail::kConvKernelExtent},
        {kHiddenChannels},
        {1, kHiddenChannels, gpu_detail::kConvKernelExtent, gpu_detail::kConvKernelExtent},
        {1}};
    std::vector<float> packed;
    packed.reserve(kParameterCount);
    const auto parameters = refiner.parameters();
    if (parameters.size() != std::size(shapes)) {
        throw std::invalid_argument("StereoRefiner parameter layout changed.");
    }
    for (std::size_t i = 0; i < parameters.size(); ++i) {
        const nn::Tensor& parameter = *parameters[i];
        if (!parameter.valid() || parameter.shape() != shapes[i]) {
            throw std::invalid_argument("StereoRefiner parameter shape changed.");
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

// Keep the two activations on device for the backward pass: the hidden planes feed the
// evidence weight gradient, and the linear signal feeds the update layer's two stages.
struct ForwardState {
    Buffer<float> evidence;
    Buffer<float> parameters;
    Buffer<float> hidden;
    Buffer<float> signal;
};

[[nodiscard]] ForwardState runForward(DeviceContext& context, const nn::Tensor& evidence,
                                      const std::vector<float>& packed, Grid grid)
{
    const std::int32_t planes = grid.height * grid.width;
    const std::size_t evidenceCount = static_cast<std::size_t>(kEvidenceChannels) * planes;
    const std::size_t hiddenCount = static_cast<std::size_t>(kHiddenChannels) * planes;

    ForwardState state{context.allocate<float>(evidenceCount),
                       context.allocate<float>(packed.size()),
                       context.allocate<float>(hiddenCount), context.allocate<float>(planes)};

    // Singular copies, each drained before the next submission: the two buffers are a
    // few kilobytes, so a queue two deep could not pay for itself.
    context.wait(context.submit([&](sycl::handler& command, float* target) {
        command.copy(evidence.data(), target, evidenceCount);
    }, state.evidence));
    context.wait(context.submit([&](sycl::handler& command, float* target) {
        command.copy(packed.data(), target, packed.size());
    }, state.parameters));

    gpu_detail::runConvStage(context,
                             {1, kEvidenceChannels, kHiddenChannels, grid.height, grid.width},
                             state.evidence, state.parameters, kEvidenceWeight, kEvidenceBias,
                             state.hidden);
    // The update projection is linear: its output is the log-depth signal itself, so a
    // tanh here would change the recurrence the CPU reference applies.
    gpu_detail::runConvStage(context, {1, kHiddenChannels, 1, grid.height, grid.width},
                             state.hidden, state.parameters, kUpdateWeight, kUpdateBias,
                             state.signal, false);
    return state;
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

// The device signal as a host tensor. Training asks for a leaf the objective's gradient
// can land on; inference leaves it a value with no graph.
[[nodiscard]] nn::Tensor makeSignal(std::vector<float> values, Grid grid, bool requiresGrad)
{
    nn::Tensor signal =
        nn::Tensor::fromData({grid.height, grid.width}, std::move(values), requiresGrad);
    nn::detail::requireFinite(signal, "A770 stereo signal");
    return signal;
}

} // namespace

nn::Tensor refineStereoGpu(DeviceContext& context, const nn::Tensor& evidence,
                           const nn::Tensor& initialDepth, StereoRefiner& refiner)
{
    constexpr const char* kOperation = "refineStereoGpu";
    const Grid grid = requireGrid(evidence, initialDepth, kOperation);
    const std::vector<float> packed = requireParameters(refiner, kOperation);
    auto state = runForward(context, evidence, packed, grid);

    std::vector<float> signal = readBack(context, state.signal);
    requireFiniteValues(signal, "Non-finite A770 stereo signal.");
    // The same recurrence as the CPU reference, with no tape: the signal is a plain
    // value, so the returned depth is detached from the refiner's parameters.
    const nn::Tensor constantDepth =
        initialDepth.requiresGrad() ? initialDepth.detach() : initialDepth;
    const nn::Tensor refined =
        StereoRefiner::applyUpdate(makeSignal(std::move(signal), grid, false), constantDepth);
    return refined.detach();
}

float differentiateStereoGpu(
    DeviceContext& context, const nn::Tensor& evidence, const nn::Tensor& initialDepth,
    StereoRefiner& refiner, const std::function<nn::Tensor(const nn::Tensor&)>& objective)
{
    constexpr const char* kOperation = "differentiateStereoGpu";
    if (!objective) {
        throw std::invalid_argument(std::string(kOperation) + ": the objective is empty.");
    }
    const Grid grid = requireGrid(evidence, initialDepth, kOperation);
    const std::vector<float> packed = requireParameters(refiner, kOperation);
    auto state = runForward(context, evidence, packed, grid);

    std::vector<float> signal = readBack(context, state.signal);
    requireFiniteValues(signal, "Non-finite A770 stereo signal.");

    // One grad-enabled leaf from the device signal, then the shared host recurrence and
    // the caller's objective. The recurrence and the objective are the CPU reference's own
    // host arithmetic; only the two convolutions and their gradients are device code.
    nn::Tensor signalLeaf = makeSignal(std::move(signal), grid, true);
    const nn::Tensor constantDepth =
        initialDepth.requiresGrad() ? initialDepth.detach() : initialDepth;
    const nn::Tensor refined = StereoRefiner::applyUpdate(signalLeaf, constantDepth);
    nn::Tensor loss = objective(refined);
    if (!loss.valid() || loss.numel() != 1) {
        throw std::invalid_argument(std::string(kOperation) +
                                    ": the objective must return a one-element tensor.");
    }
    const float value = loss.item();
    if (!std::isfinite(value)) {
        throw std::domain_error(std::string(kOperation) + ": non-finite loss.");
    }
    loss.backward();
    const std::size_t planes = static_cast<std::size_t>(grid.height) * grid.width;
    if (!signalLeaf.hasGrad() || signalLeaf.grad().size() != planes) {
        throw std::invalid_argument(std::string(kOperation) +
                                    ": the objective left no signal gradient.");
    }
    const std::vector<float> signalGradients(signalLeaf.grad());
    requireFiniteValues(signalGradients, "Non-finite gradient from the stereo objective.");

    auto deviceSignalGradients = context.allocate<float>(planes);
    auto deviceHiddenGradients = context.allocate<float>(
        static_cast<std::size_t>(kHiddenChannels) * planes);
    auto deviceParameterGradients = context.allocate<float>(kParameterCount);
    context.wait(context.submit([&](sycl::handler& command, float* target) {
        command.copy(signalGradients.data(), target, signalGradients.size());
    }, deviceSignalGradients));

    // Linear update layer: the hidden gradient and both parameter gradients, with no
    // tanh derivative. The evidence layer is activated, so its parameter gradients fold
    // tanh' of the hidden planes. The evidence stack is a constant here, which is why no
    // evidence input gradient is submitted.
    const gpu_detail::ConvStageShape updateLayer{1, kHiddenChannels, 1, grid.height, grid.width};
    gpu_detail::runConvInputGradient(context, updateLayer, state.signal, deviceSignalGradients,
                                     state.parameters, kUpdateWeight, deviceHiddenGradients, false);
    gpu_detail::runConvParameterGradients(context, updateLayer, state.hidden, state.signal,
                                          deviceSignalGradients, deviceParameterGradients,
                                          kUpdateWeight, kUpdateBias, false);
    const gpu_detail::ConvStageShape evidenceLayer{1, kEvidenceChannels, kHiddenChannels,
                                                   grid.height, grid.width};
    gpu_detail::runConvParameterGradients(context, evidenceLayer, state.evidence, state.hidden,
                                          deviceHiddenGradients, deviceParameterGradients,
                                          kEvidenceWeight, kEvidenceBias);

    const std::vector<float> parameterGradients = readBack(context, deviceParameterGradients);
    requireFiniteValues(parameterGradients, "Non-finite A770 parameter gradient.");
    const std::size_t offsets[] = {kEvidenceWeight, kEvidenceBias, kUpdateWeight, kUpdateBias};
    const auto parameters = refiner.parameters();
    for (std::size_t i = 0; i < parameters.size(); ++i) {
        const std::size_t count = static_cast<std::size_t>(parameters[i]->numel());
        const float* start = parameterGradients.data() + offsets[i];
        // Added, not assigned: the caller's zeroGrad and optimizer step stay in charge,
        // and a second step accumulates like the T031 paired step.
        parameters[i]->accumulateGrad(std::vector<float>(start, start + count));
    }
    return value;
}

} // namespace arcmesh
