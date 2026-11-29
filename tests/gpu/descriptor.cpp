#include "gpu/descriptor.h"
#include "gpu/runtime.h"
#include "nn/descriptor.h"
#include "nn/tensor.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using arcmesh::DeviceContext;
using arcmesh::nn::RgbPatchEncoder;
using arcmesh::nn::Tensor;

// Both paths sum the same float32 taps in the same order, so the device result is
// expected to agree to a few units in the last place rather than to a loose bound.
constexpr float kParityTolerance = 1e-5f;

// The backward pass multiplies the parity error of the forward by the number of taps
// in a reduction and then feeds the host InfoNCE step, so it gets an absolute bound
// instead: generous for a few units in the last place, tight enough that a missing
// term (a tanh derivative, a transposed tap, the normalization coupling) cannot pass.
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

// Deterministic NCHW fixture with values of both signs: the same LCG on every
// platform, so a tolerance breach is a real difference and not fixture drift. The
// second seed gives the paired tests two independent views of the same shapes.
Tensor makeFixture(std::int64_t samples, std::int64_t height, std::int64_t width,
                   std::uint32_t seed = 0x9e3779b9u)
{
    const std::int64_t count = samples * RgbPatchEncoder::kInputChannels * height * width;
    std::vector<float> values(static_cast<std::size_t>(count));
    std::uint32_t state = seed;
    for (float& value : values) {
        state = state * 1664525u + 1013904223u;
        const float unit = static_cast<float>(state >> 8) * (1.0f / 16777216.0f);
        value = 2.0f * unit - 1.0f;
    }
    return Tensor::fromData({samples, RgbPatchEncoder::kInputChannels, height, width},
                            std::move(values));
}

float maxDifference(const Tensor& expected, const Tensor& actual)
{
    require(expected.valid() && actual.valid(), "Both descriptors must be valid tensors.");
    require(expected.shape() == actual.shape(), "CPU and A770 descriptor shapes differ.");
    require(actual.rank() == 2 && actual.size(1) == RgbPatchEncoder::kDescriptorWidth,
            "A descriptor row must be 16 wide.");
    float worst = 0.0f;
    for (std::int64_t index = 0; index < expected.numel(); ++index) {
        const float cpu = expected.data()[index];
        const float gpu = actual.data()[index];
        require(std::isfinite(cpu) && std::isfinite(gpu), "A descriptor value is not finite.");
        worst = std::max(worst, std::fabs(cpu - gpu));
    }
    return worst;
}

float gradientDifference(const Tensor& expected, const Tensor& actual, std::string_view what)
{
    require(expected.hasGrad() && actual.hasGrad(), std::string(what) + " gradient is missing.");
    const auto& cpu = expected.grad();
    const auto& gpu = actual.grad();
    require(cpu.size() == gpu.size(), std::string(what) + " gradient sizes differ.");
    float worst = 0.0f;
    for (std::size_t index = 0; index < cpu.size(); ++index) {
        require(std::isfinite(cpu[index]) && std::isfinite(gpu[index]),
                std::string(what) + " contains a non-finite gradient.");
        worst = std::max(worst, std::fabs(cpu[index] - gpu[index]));
    }
    return worst;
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

void testForwardParity(DeviceContext& context)
{
    RgbPatchEncoder encoder(0x5eed1234u);
    // Odd, non-square, two samples: the padding of a 3x5 patch is not symmetric.
    const Tensor patches = makeFixture(2, 3, 5);
    const Tensor expected = encoder.encode(patches);
    const Tensor actual = arcmesh::encodeRgbPatchesGpu(context, patches, encoder);
    require(actual.shape() == arcmesh::nn::Shape{2, RgbPatchEncoder::kDescriptorWidth},
            "The A770 descriptor must be (N, 16).");
    require(!actual.requiresGrad() && !actual.hasGrad(), "The A770 descriptor must be detached.");
    const float worst = maxDifference(expected, actual);
    require(worst <= kParityTolerance,
            "A770 descriptor differs from the CPU reference by " + std::to_string(worst));
    // Unit-length rows prove the device ran the normalization, not just the convs.
    for (std::int64_t row = 0; row < actual.size(0); ++row) {
        float energy = 0.0f;
        for (std::int64_t column = 0; column < actual.size(1); ++column) {
            const float value = actual.at({row, column});
            energy += value * value;
        }
        require(std::fabs(energy - 1.0f) <= 1e-3f, "An A770 descriptor row is not unit length.");
    }
    std::cout << "  (2, 3, 3, 5) max |CPU - A770| = " << worst << '\n';
}

void testBoundary(DeviceContext& context)
{
    RgbPatchEncoder encoder(0x31u);
    // Zero input at the smallest shape: every conv output is the zero bias, so both
    // paths must produce exactly zero, not merely a small number.
    const Tensor zeros = Tensor::zeros({1, RgbPatchEncoder::kInputChannels, 1, 1});
    const Tensor zeroExpected = encoder.encode(zeros);
    const Tensor zeroActual = arcmesh::encodeRgbPatchesGpu(context, zeros, encoder);
    require(maxDifference(zeroExpected, zeroActual) == 0.0f,
            "An all-zero 1x1 patch must map to an exact zero descriptor.");

    // The largest accepted batch exercises the split dispatches and padding.
    const Tensor wide =
        makeFixture(arcmesh::kMaxGpuPatchCount, arcmesh::kMaxGpuPatchExtent, arcmesh::kMaxGpuPatchExtent);
    const float wideWorst =
        maxDifference(encoder.encode(wide), arcmesh::encodeRgbPatchesGpu(context, wide, encoder));
    require(wideWorst <= kParityTolerance,
            "An 11x11 patch differs from the CPU reference by " + std::to_string(wideWorst));
    std::cout << "  (32, 3, 11, 11) max |CPU - A770| = " << wideWorst << '\n';

    // Contract rejections, all before any device work.
    expectThrow<std::invalid_argument>(
        [&] { (void)arcmesh::encodeRgbPatchesGpu(context, Tensor(), encoder); },
        "An undefined tensor must be rejected.");
    expectThrow<std::invalid_argument>(
        [&] { (void)arcmesh::encodeRgbPatchesGpu(context, makeFixture(0, 3, 3), encoder); },
        "N = 0 must be rejected.");
    expectThrow<std::invalid_argument>(
        [&] {
            (void)arcmesh::encodeRgbPatchesGpu(
                context, makeFixture(arcmesh::kMaxGpuPatchCount + 1, 3, 3), encoder);
        },
        "N = 33 must be rejected.");
    expectThrow<std::invalid_argument>(
        [&] {
            (void)arcmesh::encodeRgbPatchesGpu(
                context, makeFixture(1, arcmesh::kMaxGpuPatchExtent + 1, 3), encoder);
        },
        "H = 12 must be rejected.");
    expectThrow<std::invalid_argument>(
        [&] {
            (void)arcmesh::encodeRgbPatchesGpu(context, Tensor::zeros({1, 4, 3, 3}), encoder);
        },
        "Four channels must be rejected.");
    Tensor nonFinitePatch = makeFixture(1, 3, 3);
    nonFinitePatch.atMutableLinear(4) = std::numeric_limits<float>::quiet_NaN();
    expectThrow<std::domain_error>(
        [&] { (void)arcmesh::encodeRgbPatchesGpu(context, nonFinitePatch, encoder); },
        "A non-finite patch must be rejected.");
    RgbPatchEncoder nonFiniteWeights(0x99u);
    nonFiniteWeights.parameters()[0]->atMutableLinear(0) =
        std::numeric_limits<float>::infinity();
    expectThrow<std::domain_error>(
        [&] {
            (void)arcmesh::encodeRgbPatchesGpu(context, makeFixture(1, 3, 3), nonFiniteWeights);
        },
        "A non-finite weight must be rejected.");
}

// The host oracle for the A770 training step is the CPU encoder's own autograd, so a
// breach here is a device backward that disagrees with T030, not with a second copy of
// the same arithmetic. Two views, one shape, per case.
void runPairedCase(DeviceContext& context, std::int64_t pairs, std::int64_t height,
                   std::int64_t width, float temperature)
{
    // One seed for both encoders: identical weights, so only the arithmetic differs.
    RgbPatchEncoder cpuEncoder(0x7a11u);
    RgbPatchEncoder gpuEncoder(0x7a11u);
    const Tensor first = makeFixture(pairs, height, width, 0x1234u);
    const Tensor second = makeFixture(pairs, height, width, 0xabcdu);
    require(first.atLinear(0) != second.atLinear(0),
            "The paired fixture must give two different views.");

    auto cpuParameters = cpuEncoder.parameters();
    auto gpuParameters = gpuEncoder.parameters();
    arcmesh::nn::zeroGrad(cpuParameters);
    Tensor loss = arcmesh::nn::symmetricInfoNce(cpuEncoder.encode(first),
                                                cpuEncoder.encode(second), temperature);
    const float expectedLoss = loss.item();
    loss.backward();

    arcmesh::nn::zeroGrad(gpuParameters);
    const float actualLoss =
        arcmesh::differentiateRgbPatchPairsGpu(context, first, second, gpuEncoder, temperature);
    require(std::isfinite(actualLoss), "The A770 loss is not finite.");
    const float lossStep = std::fabs(expectedLoss - actualLoss);
    require(lossStep <= kGradientTolerance,
            "The A770 loss differs from the host loss by " + std::to_string(lossStep));

    // Every trainable tensor, not just the last layer's.
    float worst = 0.0f;
    const char* const names[] = {"first weight", "first bias", "second weight", "second bias"};
    require(gpuParameters.size() == std::size(names), "The encoder must own four tensors.");
    for (std::size_t i = 0; i < gpuParameters.size(); ++i) {
        worst = std::max(worst, gradientDifference(*cpuParameters[i], *gpuParameters[i], names[i]));
    }
    require(worst <= kGradientTolerance,
            "An A770 parameter gradient differs from the host gradient by " + std::to_string(worst));
    // A gradient of zeros would match a reference that is also zero, so most of the
    // host gradient's energy has to be there.
    const double cpuEnergy = gradientEnergy(cpuParameters);
    const double gpuEnergy = gradientEnergy(gpuParameters);
    require(cpuEnergy > 0.0, "The host reference gradient is zero; the fixture is degenerate.");
    require(gpuEnergy > 0.25 * cpuEnergy,
            "The A770 parameter gradients hold " + std::to_string(gpuEnergy) +
                " of the host gradient's " + std::to_string(cpuEnergy) + " energy.");
    std::cout << "  (" << pairs << ", 3, " << height << ", " << width
              << ") max |loss| step = " << lossStep << ", max |gradient| step = " << worst << '\n';
}

void testPairedGradients(DeviceContext& context)
{
    // The pilot's temperature, on a non-square patch: padding and tap transposition
    // are asymmetric, and 5x3 is not a multiple of anything the kernels assume.
    runPairedCase(context, 4, 5, 3, 0.15f);
    // The shape the pilot trains on: 16 pairs of 9x9 patches.
    runPairedCase(context, 16, 9, 9, 0.15f);
}

// The device step adds into the encoder's existing gradients, which is what lets the
// caller own zeroGrad and the optimizer step.
void testPairedAccumulation(DeviceContext& context)
{
    RgbPatchEncoder encoder(0x51u);
    auto parameters = encoder.parameters();
    const Tensor first = makeFixture(2, 5, 3, 0x11u);
    const Tensor second = makeFixture(2, 5, 3, 0x22u);
    arcmesh::nn::zeroGrad(parameters);
    (void)arcmesh::differentiateRgbPatchPairsGpu(context, first, second, encoder, 0.3f);
    std::vector<std::vector<float>> once;
    once.reserve(parameters.size());
    for (const Tensor* parameter : parameters) {
        once.push_back(parameter->grad());
    }
    (void)arcmesh::differentiateRgbPatchPairsGpu(context, first, second, encoder, 0.3f);
    for (std::size_t i = 0; i < parameters.size(); ++i) {
        const std::vector<float>& twice = parameters[i]->grad();
        require(twice.size() == once[i].size(), "An A770 gradient changed size on a second step.");
        for (std::size_t j = 0; j < twice.size(); ++j) {
            require(std::fabs(twice[j] - 2.0f * once[i][j]) <= kGradientTolerance,
                    "A second A770 step did not add into the existing parameter gradient.");
        }
    }
}

// Contract rejections, all before any device work.
void testPairedBoundary(DeviceContext& context)
{
    RgbPatchEncoder encoder(0x71u);
    const Tensor pair = makeFixture(2, 3, 3);
    expectThrow<std::invalid_argument>(
        [&] { (void)arcmesh::differentiateRgbPatchPairsGpu(context, pair, pair, encoder, 0.0f); },
        "A temperature that is not positive must be rejected.");
    expectThrow<std::invalid_argument>(
        [&] {
            (void)arcmesh::differentiateRgbPatchPairsGpu(context, pair, pair, encoder,
                                                         std::numeric_limits<float>::quiet_NaN());
        },
        "A non-finite temperature must be rejected.");
    expectThrow<std::invalid_argument>(
        [&] {
            (void)arcmesh::differentiateRgbPatchPairsGpu(context, makeFixture(1, 3, 3),
                                                         makeFixture(1, 3, 3), encoder, 0.15f);
        },
        "One pair must be rejected: the loss needs a negative.");
    expectThrow<std::invalid_argument>(
        [&] {
            (void)arcmesh::differentiateRgbPatchPairsGpu(
                context, makeFixture(arcmesh::kMaxGpuPairCount + 1, 3, 3),
                makeFixture(arcmesh::kMaxGpuPairCount + 1, 3, 3), encoder, 0.15f);
        },
        "Seventeen pairs must be rejected.");
    expectThrow<std::invalid_argument>(
        [&] {
            (void)arcmesh::differentiateRgbPatchPairsGpu(context, makeFixture(2, 3, 3),
                                                         makeFixture(2, 3, 4), encoder, 0.15f);
        },
        "Mismatched batch shapes must be rejected.");
    Tensor nonFinitePatch = makeFixture(2, 3, 3);
    nonFinitePatch.atMutableLinear(7) = std::numeric_limits<float>::infinity();
    expectThrow<std::domain_error>(
        [&] {
            (void)arcmesh::differentiateRgbPatchPairsGpu(context, nonFinitePatch, pair, encoder,
                                                         0.15f);
        },
        "A non-finite patch must be rejected.");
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
        // Strict discovery: exactly one selected device, which DeviceContext accepts
        // only as the Arc A770 16 GiB on Level Zero.
        const auto discovery = arcmesh::discoverArcDevices();
        if (!discovery.selected || discovery.ambiguous) {
            throw std::runtime_error("GPU descriptor tests require the selected Arc A770.");
        }
        DeviceContext context(discovery.selected->device);
        run("A770 forward parity", [&] { testForwardParity(context); });
        run("zero and shape boundary", [&] { testBoundary(context); });
        run("A770 paired gradient parity", [&] { testPairedGradients(context); });
        run("A770 paired gradient accumulation", [&] { testPairedAccumulation(context); });
        run("paired contract boundary", [&] { testPairedBoundary(context); });
        require(context.memoryStats().ownedBytes == 0,
                "GPU descriptor tests leaked tracked device memory.");
        std::cout << "All GPU descriptor tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "GPU descriptor test failed: " << error.what() << '\n';
        return 1;
    }
}
