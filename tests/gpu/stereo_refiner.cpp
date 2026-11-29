#include "gpu/runtime.h"
#include "gpu/stereo_refiner.h"
#include "nn/ops.h"
#include "nn/stereo_refiner.h"
#include "nn/tensor.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using arcmesh::DeviceContext;
using arcmesh::nn::StereoRefiner;
using arcmesh::nn::Tensor;

// Both paths sum the same float32 taps in a different order, so the device result is
// expected to agree to a few units in the last place rather than to a loose bound.
constexpr float kOutputTolerance = 2e-5f;

// The backward pass multiplies the forward error by the taps of two reductions and then
// feeds the host recurrence, so it gets its own bound: generous for float32 accumulation
// order, tight enough that a missing term (a tanh derivative, a transposed tap, the
// linear second layer) cannot pass. Measured worst parameter-gradient step on the A770:
// 1.4e-7 (5x7) and 3.8e-6 (32x32) in Debug, 2.1e-7 and 1.5e-5 in RelWithDebInfo, against
// host gradients whose largest magnitude is 136, so the absolute bound holds without a
// relative term in either preset. A tanh applied where the reference is linear was
// 3.65e-3 on the refined depth, and a dropped tanh derivative 7.97e-2 on the gradient.
constexpr float kGradientTolerance = 3e-5f;

void require(bool condition, std::string_view message)
{
    if (!condition) {
        throw std::runtime_error(std::string(message));
    }
}

template <class Error, class Action>
void expectThrow(Action action, std::string_view message)
{
    try {
        action();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error(std::string(message));
}

// Deterministic (6, H, W) evidence and an (H, W) strictly positive camera-z field: the
// same LCG on every platform, so a tolerance breach is a real difference and not fixture
// drift. Both fixtures stand in for a caller-extracted cost volume; no cost extraction,
// no image decoding and no pseudo-label filtering is exercised here.
Tensor makeEvidence(std::int64_t height, std::int64_t width, std::uint32_t seed)
{
    std::vector<float> values(
        static_cast<std::size_t>(StereoRefiner::kEvidenceChannels * height * width));
    std::uint32_t state = seed;
    for (float& value : values) {
        state = state * 1664525u + 1013904223u;
        value = 2.0f * (static_cast<float>(state >> 8) * (1.0f / 16777216.0f)) - 1.0f;
    }
    return Tensor::fromData({StereoRefiner::kEvidenceChannels, height, width}, std::move(values));
}

Tensor makeDepth(std::int64_t height, std::int64_t width, std::uint32_t seed)
{
    std::vector<float> values(static_cast<std::size_t>(height * width));
    std::uint32_t state = seed;
    for (float& value : values) {
        state = state * 1664525u + 1013904223u;
        const float unit = static_cast<float>(state >> 8) * (1.0f / 16777216.0f);
        value = 0.5f + 1.5f * unit;
    }
    return Tensor::fromData({height, width}, std::move(values));
}

// A nontrivial scalar objective: the quadratic pull plus a log barrier, so the gradient
// at a pixel is depth - 1/depth and the loss is not the identity the class documents.
// The barrier also refuses a non-positive depth, which is another check on the
// recurrence's output rather than on the loss.
Tensor stereoLoss(const Tensor& depth)
{
    return arcmesh::nn::sum(depth * depth) * 0.5f - arcmesh::nn::sum(arcmesh::nn::log(depth));
}

float maxDifference(const Tensor& expected, const Tensor& actual)
{
    require(expected.valid() && actual.valid(), "Both refined depths must be valid tensors.");
    require(expected.shape() == actual.shape(),
            "CPU and A770 refined depths have different shapes.");
    float worst = 0.0f;
    for (std::int64_t index = 0; index < expected.numel(); ++index) {
        const float cpu = expected.data()[index];
        const float gpu = actual.data()[index];
        require(std::isfinite(cpu) && std::isfinite(gpu), "A refined depth is not finite.");
        worst = std::max(worst, std::fabs(cpu - gpu));
    }
    return worst;
}

struct GradientDifference {
    float worst = 0.0f;
    float scale = 0.0f;
};

// Compares the gradients the two paths left in the parameter tensors. The values of the
// parameters are identical by construction (same seed, and neither path updates a
// weight), so this is a comparison of the derivatives only.
GradientDifference gradientDifference(const Tensor& expected, const Tensor& actual,
                                      std::string_view what)
{
    require(expected.hasGrad() && actual.hasGrad(), std::string(what) + " gradient is missing.");
    const std::vector<float>& cpu = expected.grad();
    const std::vector<float>& gpu = actual.grad();
    require(cpu.size() == gpu.size(), std::string(what) + " gradient sizes differ.");
    GradientDifference result;
    for (std::size_t index = 0; index < cpu.size(); ++index) {
        require(std::isfinite(cpu[index]) && std::isfinite(gpu[index]),
                std::string(what) + " contains a non-finite gradient.");
        result.worst = std::max(result.worst, std::fabs(cpu[index] - gpu[index]));
        result.scale = std::max(result.scale, std::fabs(cpu[index]));
    }
    return result;
}

double gradientEnergy(const std::vector<Tensor*>& parameters)
{
    double total = 0.0;
    for (const Tensor* parameter : parameters) {
        for (const float value : parameter->grad()) {
            total += static_cast<double>(value) * value;
        }
    }
    return total;
}

std::vector<std::vector<float>> parameterValues(const std::vector<Tensor*>& parameters)
{
    std::vector<std::vector<float>> values;
    values.reserve(parameters.size());
    for (const Tensor* parameter : parameters) {
        values.emplace_back(parameter->data(), parameter->data() + parameter->numel());
    }
    return values;
}

void requireUnchanged(const std::vector<Tensor*>& parameters,
                      const std::vector<std::vector<float>>& before)
{
    require(parameters.size() == before.size(), "A refiner parameter list changed size.");
    for (std::size_t i = 0; i < parameters.size(); ++i) {
        require(parameters[i]->numel() == static_cast<std::int64_t>(before[i].size()),
                "A refiner parameter changed shape.");
        for (std::int64_t j = 0; j < parameters[i]->numel(); ++j) {
            require(parameters[i]->data()[j] == before[i][static_cast<std::size_t>(j)],
                    "The A770 step changed a weight; it must only accumulate gradients.");
        }
    }
}

void requireNoTrackedMemory(const DeviceContext& context)
{
    require(context.memoryStats().ownedBytes == 0,
            "The A770 stereo refiner left tracked device memory behind.");
}

// One forward parity case: the CPU class and the device stages must produce the same
// depth from the same evidence and initial depth, with the same weights.
void runForwardCase(DeviceContext& context, std::int64_t height, std::int64_t width,
                    std::uint32_t seed)
{
    StereoRefiner cpuRefiner(seed);
    StereoRefiner gpuRefiner(seed);
    const Tensor evidence = makeEvidence(height, width, seed ^ 0x5a5au);
    const Tensor depth = makeDepth(height, width, seed ^ 0xa5a5u);

    const Tensor expected = cpuRefiner.refine(evidence, depth);
    const Tensor actual = arcmesh::refineStereoGpu(context, evidence, depth, gpuRefiner);
    require(actual.shape() == arcmesh::nn::Shape{height, width},
            "The A770 refined depth must be the (H, W) grid.");
    require(!actual.requiresGrad() && !actual.hasGrad(),
            "The A770 refined depth must be detached: inference builds no tape.");
    const float worst = maxDifference(expected, actual);
    require(worst <= kOutputTolerance,
            "The A770 refined depth differs from the CPU reference by " + std::to_string(worst));
    requireUnchanged(gpuRefiner.parameters(), parameterValues(cpuRefiner.parameters()));
    requireNoTrackedMemory(context);
    std::cout << "  (" << height << "x" << width << ") max |CPU - A770| depth = " << worst << '\n';
}

// One training parity case: the same objective on the same recurrence, with the two
// convolutions on the device, has to leave the same four parameter gradients as the CPU
// graph.
void runGradientCase(DeviceContext& context, std::int64_t height, std::int64_t width,
                     std::uint32_t seed)
{
    StereoRefiner cpuRefiner(seed);
    StereoRefiner gpuRefiner(seed);
    const Tensor evidence = makeEvidence(height, width, seed ^ 0x1234u);
    const Tensor depth = makeDepth(height, width, seed ^ 0x4321u);

    const auto cpuParameters = cpuRefiner.parameters();
    const auto gpuParameters = gpuRefiner.parameters();
    require(cpuParameters.size() == 4 && gpuParameters.size() == 4,
            "The refiner must expose four trainable tensors.");

    arcmesh::nn::zeroGrad(cpuParameters);
    Tensor cpuLoss = stereoLoss(cpuRefiner.refine(evidence, depth));
    const float expectedLoss = cpuLoss.item();
    cpuLoss.backward();

    // The device step adds into whatever gradient is there, so the caller's zeroGrad is
    // what makes this an unambiguous comparison.
    arcmesh::nn::zeroGrad(gpuParameters);
    std::vector<Tensor*> mutableParameters = gpuRefiner.parameters();
    const std::vector<std::vector<float>> weightsBefore = parameterValues(mutableParameters);
    const float actualLoss =
        arcmesh::differentiateStereoGpu(context, evidence, depth, gpuRefiner, stereoLoss);
    require(std::isfinite(actualLoss), "The A770 loss is not finite.");
    requireUnchanged(mutableParameters, weightsBefore);

    const float lossStep = std::fabs(expectedLoss - actualLoss);
    require(std::fabs(expectedLoss) > 0.0f,
            "The host reference loss is zero; the fixture is degenerate.");
    require(lossStep <= kGradientTolerance * std::fabs(expectedLoss),
            "The A770 loss differs from the host loss by " + std::to_string(lossStep));

    float worst = 0.0f;
    float scale = 0.0f;
    const char* const names[] = {"evidence weight", "evidence bias", "update weight",
                                 "update bias"};
    for (std::size_t i = 0; i < cpuParameters.size(); ++i) {
        const GradientDifference difference =
            gradientDifference(*cpuParameters[i], *gpuParameters[i], names[i]);
        worst = std::max(worst, difference.worst);
        scale = std::max(scale, difference.scale);
    }
    require(worst <= kGradientTolerance,
            "An A770 parameter gradient differs from the host gradient by " +
                std::to_string(worst) + " (largest host magnitude " + std::to_string(scale) + ')');
    // A gradient of zeros would match a reference that is also zero, so most of the host
    // gradient's energy has to be there.
    const double cpuEnergy = gradientEnergy(cpuParameters);
    const double gpuEnergy = gradientEnergy(gpuParameters);
    require(cpuEnergy > 0.0, "The host reference gradient is zero; the fixture is degenerate.");
    require(gpuEnergy > 0.25 * cpuEnergy,
            "The A770 parameter gradients hold " + std::to_string(gpuEnergy) +
                " of the host gradient's " + std::to_string(cpuEnergy) + " energy.");
    requireNoTrackedMemory(context);
    std::cout << "  (" << height << "x" << width << ") max |loss| step = " << lossStep
              << " (loss " << expectedLoss << "), max |gradient| step = " << worst
              << " (worst host magnitude " << scale << "), energy ratio "
              << (gpuEnergy / cpuEnergy) << '\n';
}

// The device step adds into the refiner's existing gradients, which is what lets the
// caller own zeroGrad and the optimizer step.
void testGradientAccumulation(DeviceContext& context)
{
    StereoRefiner refiner(0x7a3u);
    const Tensor evidence = makeEvidence(3, 5, 0x11u);
    const Tensor depth = makeDepth(3, 5, 0x22u);
    std::vector<Tensor*> parameters = refiner.parameters();
    arcmesh::nn::zeroGrad(parameters);
    (void)arcmesh::differentiateStereoGpu(context, evidence, depth, refiner, stereoLoss);
    std::vector<std::vector<float>> once;
    once.reserve(parameters.size());
    for (const Tensor* parameter : parameters) {
        once.push_back(parameter->grad());
    }
    require(gradientEnergy(parameters) > 0.0, "The first A770 step left no gradient.");
    (void)arcmesh::differentiateStereoGpu(context, evidence, depth, refiner, stereoLoss);
    for (std::size_t i = 0; i < parameters.size(); ++i) {
        const std::vector<float>& twice = parameters[i]->grad();
        require(twice.size() == once[i].size(),
                "An A770 gradient changed size on a second step.");
        for (std::size_t j = 0; j < twice.size(); ++j) {
            require(std::fabs(twice[j] - 2.0f * once[i][j]) <= kGradientTolerance,
                    "A second A770 step did not add into the existing parameter gradient.");
        }
    }
    requireNoTrackedMemory(context);
    std::cout << "  second step doubled all four parameter gradients\n";
}

// The initial depth arrives as a validated constant, so a grad-enabled caller tensor must
// come back untouched: the step differentiates the evidence path only.
void testDepthIsAConstant(DeviceContext& context)
{
    StereoRefiner refiner(0x41u);
    const Tensor evidence = makeEvidence(3, 4, 0x55u);
    Tensor depth = makeDepth(3, 4, 0x66u);
    depth.setRequiresGrad(true);
    arcmesh::nn::zeroGrad(refiner.parameters());
    const float loss =
        arcmesh::differentiateStereoGpu(context, evidence, depth, refiner, stereoLoss);
    require(std::isfinite(loss), "The loss through a grad-enabled initial depth is not finite.");
    require(!depth.hasGrad(), "The device step must not write into the caller's initial depth.");
    require(gradientEnergy(refiner.parameters()) > 0.0,
            "The device step must still fill the four parameter gradients.");
    requireNoTrackedMemory(context);
    std::cout << "  grad-enabled initial depth left untouched, four gradients still filled\n";
}

// Contract rejections. The shape and finiteness cases are refused before any device
// work; the objective cases are refused before its backward pass is used.
void testRejections(DeviceContext& context)
{
    StereoRefiner refiner(0x31u);
    const Tensor evidence = makeEvidence(2, 3, 0x99u);
    const Tensor depth = makeDepth(2, 3, 0x77u);

    expectThrow<std::invalid_argument>(
        [&] { (void)arcmesh::refineStereoGpu(context, Tensor(), depth, refiner); },
        "An undefined evidence tensor must be rejected.");
    expectThrow<std::invalid_argument>(
        [&] { (void)arcmesh::refineStereoGpu(context, Tensor::zeros({6, 3}), depth, refiner); },
        "Rank-2 evidence must be rejected.");
    expectThrow<std::invalid_argument>(
        [&] { (void)arcmesh::refineStereoGpu(context, Tensor::zeros({5, 2, 3}), depth, refiner); },
        "Five evidence channels must be rejected.");
    expectThrow<std::invalid_argument>(
        [&] {
            (void)arcmesh::refineStereoGpu(
                context, Tensor::zeros({6, StereoRefiner::kMaximumExtent + 1, 3}),
                Tensor::full({StereoRefiner::kMaximumExtent + 1, 3}, 1.0f), refiner);
        },
        "An evidence extent above 32 must be rejected.");
    expectThrow<std::invalid_argument>(
        [&] { (void)arcmesh::refineStereoGpu(context, Tensor::zeros({6, 2, 0}), depth, refiner); },
        "An empty evidence extent must be rejected.");
    expectThrow<std::invalid_argument>(
        [&] {
            (void)arcmesh::refineStereoGpu(context, evidence, Tensor::full({2, 4}, 1.0f), refiner);
        },
        "An initial depth that is not the evidence grid must be rejected.");
    expectThrow<std::invalid_argument>(
        [&] {
            (void)arcmesh::refineStereoGpu(context, evidence, Tensor::full({1, 2, 3}, 1.0f), refiner);
        },
        "A rank-3 initial depth must be rejected.");
    expectThrow<std::invalid_argument>(
        [&] {
            (void)arcmesh::refineStereoGpu(context, evidence, Tensor::full({2, 3}, 0.0f), refiner);
        },
        "A zero initial depth must be rejected by the shared recurrence.");

    Tensor nonFiniteEvidence = evidence.detach();
    nonFiniteEvidence.atMutable({0, 0, 0}) = std::numeric_limits<float>::quiet_NaN();
    expectThrow<std::domain_error>(
        [&] { (void)arcmesh::refineStereoGpu(context, nonFiniteEvidence, depth, refiner); },
        "Non-finite evidence must be rejected.");
    expectThrow<std::domain_error>(
        [&] {
            (void)arcmesh::refineStereoGpu(
                context, evidence, Tensor::full({2, 3}, std::numeric_limits<float>::infinity()),
                refiner);
        },
        "A non-finite initial depth must be rejected.");
    StereoRefiner nonFiniteWeights(0x35u);
    nonFiniteWeights.parameters()[0]->atMutableLinear(0) = std::numeric_limits<float>::infinity();
    expectThrow<std::domain_error>(
        [&] { (void)arcmesh::refineStereoGpu(context, evidence, depth, nonFiniteWeights); },
        "A non-finite weight must be rejected.");

    // The objective is host code, so its contract is checked before the backward pass.
    expectThrow<std::invalid_argument>(
        [&] {
            (void)arcmesh::differentiateStereoGpu(
                context, evidence, depth, refiner, std::function<Tensor(const Tensor&)>());
        },
        "An empty objective must be rejected.");
    expectThrow<std::invalid_argument>(
        [&] {
            (void)arcmesh::differentiateStereoGpu(
                context, evidence, depth, refiner,
                [](const Tensor& signal) { return arcmesh::nn::sum(signal, 0); });
        },
        "An objective that returns a shape other than one element must be rejected.");
    expectThrow<std::invalid_argument>(
        [&] {
            (void)arcmesh::differentiateStereoGpu(
                context, evidence, depth, refiner,
                [](const Tensor&) { return Tensor::scalar(1.0f, true); });
        },
        "An objective that ignores its argument leaves no signal gradient and must be rejected.");
    expectThrow<std::domain_error>(
        [&] {
            (void)arcmesh::differentiateStereoGpu(
                context, evidence, depth, refiner, [](const Tensor& signal) {
                    return arcmesh::nn::sum(signal) * std::numeric_limits<float>::quiet_NaN();
                });
        },
        "A non-finite loss must be rejected.");
    requireNoTrackedMemory(context);
    std::cout << "  malformed shapes, non-finite values and objective contract refused\n";
}

template <class Action>
void run(std::string_view name, Action action)
{
    action();
    std::cout << "PASS " << name << '\n';
}

} // namespace

int main()
{
    try {
        // Strict discovery: exactly one selected device, which DeviceContext accepts only
        // as the Arc A770 16 GiB on Level Zero.
        const auto discovery = arcmesh::discoverArcDevices();
        if (!discovery.selected || discovery.ambiguous) {
            throw std::runtime_error("GPU stereo refiner tests require the selected Arc A770.");
        }
        DeviceContext context(discovery.selected->device);
        std::cout << "Device: " << discovery.devices[discovery.selected->index].name << '\n';
        run("A770 forward parity", [&] {
            // Odd and non-square: the padding of a 3x3 window is asymmetric at the edges,
            // and 5x7 is not a multiple of anything the stages assume.
            runForwardCase(context, 5, 7, 0x5eed1234u);
        });
        run("A770 forward parity at the maximum extent", [&] {
            runForwardCase(context, StereoRefiner::kMaximumExtent, StereoRefiner::kMaximumExtent,
                           0x5eed5678u);
        });
        run("A770 gradient parity", [&] { runGradientCase(context, 5, 7, 0x7a11u); });
        run("A770 gradient parity at the maximum extent", [&] {
            runGradientCase(context, StereoRefiner::kMaximumExtent, StereoRefiner::kMaximumExtent,
                            0x7a22u);
        });
        run("A770 gradient accumulation", [&] { testGradientAccumulation(context); });
        run("initial depth stays a constant", [&] { testDepthIsAConstant(context); });
        run("refiner contract rejections", [&] { testRejections(context); });
        require(context.memoryStats().ownedBytes == 0,
                "GPU stereo refiner tests leaked tracked device memory.");
        std::cout << "All GPU stereo refiner tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "GPU stereo refiner test failed: " << error.what() << '\n';
        return 1;
    }
}
