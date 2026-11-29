#include "nn/harness.h"
#include "nn/ops.h"
#include "nn/stereo_refiner.h"
#include "nn/tensor.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using arcmesh::nn::Shape;
using arcmesh::nn::StereoRefiner;
using arcmesh::nn::Tensor;
using arcmesh::testkit::CounterRng;
using arcmesh::testkit::expectThrow;
using arcmesh::testkit::fillRandom;
using arcmesh::testkit::require;
using arcmesh::testkit::requireNear;

// Central-difference step, quoted in every message below: the forward passes are
// float32, so h = 5e-3 keeps the cancellation term of a loss near 10 below 1e-3
// relative for the parameters checked here.
constexpr float kStep = 5e-3f;

// The recurrence the class documents, re-derived here in double so the expected
// value and its derivative do not come from the implementation.
constexpr double kStepScale = 0.1;
constexpr double kSaturatedSignal = 20.0;
constexpr int kUpdateSteps = 2;

[[nodiscard]] double recurrenceValue(double signal)
{
    double residual = 0.0;
    for (int step = 0; step < kUpdateSteps; ++step) {
        residual += kStepScale * std::tanh(signal - residual);
    }
    return residual;
}

// d residual / d signal for r' = r + 0.1 tanh(s - r) applied twice.
[[nodiscard]] double recurrenceDerivative(double signal)
{
    double residual = 0.0;
    double derivative = 0.0;
    for (int step = 0; step < kUpdateSteps; ++step) {
        const double tanhValue = std::tanh(signal - residual);
        const double slope = kStepScale * (1.0 - tanhValue * tanhValue);
        derivative = (1.0 - slope) * derivative + slope;
        residual += kStepScale * tanhValue;
    }
    return derivative;
}

struct Fixture {
    Tensor evidence;
    Tensor depth;
};

// Deterministic finite evidence standing in for a caller-extracted cost volume, and
// a strictly positive camera-z field. No cost extraction is exercised here.
[[nodiscard]] Fixture makeFixture(std::int64_t height, std::int64_t width, std::uint32_t seed)
{
    CounterRng rng(seed);
    Tensor evidence = Tensor::zeros(Shape{6, height, width});
    fillRandom(evidence, rng, -1.0f, 1.0f);
    Tensor depth = Tensor::zeros(Shape{height, width});
    fillRandom(depth, rng, 0.5f, 2.0f);
    return Fixture{evidence, depth};
}

void setConstant(Tensor& tensor, float value)
{
    float* values = tensor.data();
    for (std::int64_t index = 0; index < tensor.numel(); ++index) {
        values[index] = value;
    }
}

[[nodiscard]] double maxAbs(const std::vector<float>& values)
{
    double largest = 0.0;
    for (float entry : values) {
        largest = std::max(largest, std::fabs(static_cast<double>(entry)));
    }
    return largest;
}

// The component a single central difference is taken at: the largest-magnitude one,
// so the measurement is not a comparison of two rounded zeros.
[[nodiscard]] std::int64_t largestComponent(const Tensor& parameter)
{
    std::int64_t chosen = 0;
    double largest = -1.0;
    const std::vector<float>& gradient = parameter.grad();
    for (std::int64_t index = 0; index < parameter.numel(); ++index) {
        const double magnitude =
            std::fabs(static_cast<double>(gradient[static_cast<std::size_t>(index)]));
        if (magnitude > largest) {
            largest = magnitude;
            chosen = index;
        }
    }
    return chosen;
}

[[nodiscard]] Tensor depthSum(const StereoRefiner& refiner, const Fixture& fixture)
{
    return arcmesh::nn::sum(refiner.refine(fixture.evidence, fixture.depth));
}

void testSeededDeterminismAndRatioBound()
{
    const Fixture fixture = makeFixture(4, 5, 20250612u);
    const StereoRefiner reference(20250612u);
    const StereoRefiner sameSeed(20250612u);
    const StereoRefiner otherSeed(20250613u);

    const Tensor refined = reference.refine(fixture.evidence, fixture.depth);
    const Tensor repeated = sameSeed.refine(fixture.evidence, fixture.depth);
    const Tensor different = otherSeed.refine(fixture.evidence, fixture.depth);
    require(refined.shape() == Shape{4, 5}, "the refiner returns the rank-2 (H, W) depth grid");

    // The permitted ratio is the formula's bound, [exp(-0.2), exp(0.2)], with no
    // hidden scale to guess; the slack below only covers float rounding of 0.1f.
    requireNear(StereoRefiner::kMaximumLogResidual, 0.2, 1e-6,
                "the published log-depth bound is 0.2");
    const double lowRatio = std::exp(-0.2);
    const double highRatio = std::exp(0.2);
    bool seedChangesOutput = false;
    for (std::int64_t index = 0; index < refined.numel(); ++index) {
        const float value = refined.atLinear(index);
        require(value == repeated.atLinear(index),
                "the same seed reproduces the same depth bit for bit");
        seedChangesOutput = seedChangesOutput || value != different.atLinear(index);
        require(std::isfinite(value) && value > 0.0f,
                "refined depth " + arcmesh::testkit::describe(value) + " is finite and positive");
        const double ratio =
            static_cast<double>(value) / static_cast<double>(fixture.depth.atLinear(index));
        require(ratio >= lowRatio * (1.0 - 1e-6) && ratio <= highRatio * (1.0 + 1e-6),
                "depth ratio " + std::to_string(ratio) + " at element " +
                    std::to_string(index) + " lies outside exp(+-0.2)");
    }
    require(seedChangesOutput, "a different seed produces different parameters");
}

void testKnownRecurrenceValue()
{
    // A zero update projection makes the pixel-wise recurrence a scalar, so the
    // expected depth follows from the documented formula rather than from the
    // implementation: this pins the zero initial residual, the 0.1 step scale and the
    // second, tied application.
    const Fixture fixture = makeFixture(3, 4, 20250614u);
    StereoRefiner refiner(20250614u);
    std::vector<Tensor*> parameters = refiner.parameters();
    constexpr float kSignal = 0.35f;
    setConstant(*parameters[2], 0.0f);

    setConstant(*parameters[3], 0.0f);
    const Tensor identity = refiner.refine(fixture.evidence, fixture.depth);
    for (std::int64_t index = 0; index < identity.numel(); ++index) {
        require(identity.atLinear(index) == fixture.depth.atLinear(index),
                "a zero signal leaves the depth untouched, so there is no hidden scale");
    }

    setConstant(*parameters[3], kSignal);
    const Tensor refined = refiner.refine(fixture.evidence, fixture.depth);
    const double residual = recurrenceValue(static_cast<double>(kSignal));
    for (std::int64_t index = 0; index < refined.numel(); ++index) {
        const double expected =
            static_cast<double>(fixture.depth.atLinear(index)) * std::exp(residual);
        requireNear(refined.atLinear(index), expected, 1e-6 * expected,
                    "two-step recurrence at element " + std::to_string(index));
    }

    // A saturated signal attains the permitted ratio, so the bound is the formula's
    // and not a value the initial weights happen to stay under.
    setConstant(*parameters[3], static_cast<float>(kSaturatedSignal));
    const Tensor saturated = refiner.refine(fixture.evidence, fixture.depth);
    for (std::int64_t index = 0; index < saturated.numel(); ++index) {
        const double ratio = static_cast<double>(saturated.atLinear(index)) /
                             static_cast<double>(fixture.depth.atLinear(index));
        requireNear(ratio, std::exp(0.2), 1e-5, "a saturated update reaches exp(0.2)");
    }
}

void testGradientsThroughBothLayers()
{
    const Fixture fixture = makeFixture(3, 4, 20250615u);
    StereoRefiner refiner(20250615u);
    std::vector<Tensor*> parameters = refiner.parameters();
    require(parameters.size() == 4, "the refiner exposes four trainable tensors");
    require(parameters[0]->shape() == Shape{8, 6, 3, 3}, "the evidence weight is (8, 6, 3, 3)");
    require(parameters[1]->shape() == Shape{8}, "the evidence bias is (8)");
    require(parameters[2]->shape() == Shape{1, 8, 3, 3}, "the update weight is (1, 8, 3, 3)");
    require(parameters[3]->shape() == Shape{1}, "the update bias is (1)");
    require(parameters[3]->item() == 0.0f, "the update bias starts at zero");

    const std::vector<float> updateWeights(parameters[2]->data(),
                                           parameters[2]->data() + parameters[2]->numel());
    const double largestUpdateWeight = maxAbs(updateWeights);
    require(largestUpdateWeight > 0.0 && largestUpdateWeight <= 0.15,
            "the update weights start small and non-zero, so both layers are reachable on the "
            "first backward (largest " + std::to_string(largestUpdateWeight) + ")");

    for (Tensor* parameter : parameters) {
        parameter->zeroGrad();
    }
    depthSum(refiner, fixture).backward();
    const std::vector<std::string> names{"evidence weight", "evidence bias", "update weight",
                                         "update bias"};
    for (std::size_t index = 0; index < parameters.size(); ++index) {
        require(parameters[index]->hasGrad(), names[index] + " receives a gradient");
        require(maxAbs(parameters[index]->grad()) > 0.0,
                names[index] + " receives a non-zero gradient");
    }

    // One central difference for a chosen parameter: the largest-magnitude entry of the
    // update projection, which is the tensor that also carries the gradient into the
    // evidence filters.
    const std::int64_t chosen = largestComponent(*parameters[2]);
    const double analytic =
        static_cast<double>(parameters[2]->grad().at(static_cast<std::size_t>(chosen)));
    const float original = parameters[2]->atLinear(chosen);
    parameters[2]->atMutableLinear(chosen) = original + kStep;
    const double plus = static_cast<double>(depthSum(refiner, fixture).item());
    parameters[2]->atMutableLinear(chosen) = original - kStep;
    const double minus = static_cast<double>(depthSum(refiner, fixture).item());
    parameters[2]->atMutableLinear(chosen) = original;
    const double numeric = (plus - minus) / (2.0 * static_cast<double>(kStep));
    const double relative =
        std::fabs(analytic - numeric) / std::max(1e-6, std::fabs(analytic) + std::fabs(numeric));
    std::cout << "      update weight element " << chosen << ": analytic " << analytic
              << ", central difference " << numeric << ", step " << kStep
              << ", relative error " << relative << '\n';
    require(relative <= 2e-2, "one central difference agrees with the update weight gradient");
}

void testScalarRecurrenceDerivative()
{
    // With the update projection zeroed, the signal is the update bias and the whole
    // graph collapses onto the scalar recurrence, so its derivative has a closed form
    // in the test instead of a numeric reference.
    const Fixture fixture = makeFixture(2, 3, 20250616u);
    StereoRefiner refiner(20250616u);
    std::vector<Tensor*> parameters = refiner.parameters();
    constexpr float kBias = 0.35f;
    setConstant(*parameters[2], 0.0f);
    setConstant(*parameters[3], kBias);

    for (Tensor* parameter : parameters) {
        parameter->zeroGrad();
    }
    depthSum(refiner, fixture).backward();
    const double analytic = static_cast<double>(parameters[3]->grad().at(0));

    const double residual = recurrenceValue(kBias);
    const double derivative = recurrenceDerivative(kBias);
    double expected = 0.0;
    for (std::int64_t index = 0; index < fixture.depth.numel(); ++index) {
        expected += static_cast<double>(fixture.depth.atLinear(index)) * std::exp(residual) *
                    derivative;
    }
    requireNear(analytic, expected, 1e-5 * std::fabs(expected),
                "d(sum depth)/d(update bias) matches the differentiated recurrence");

    parameters[3]->atMutableLinear(0) = kBias + kStep;
    const double plus = static_cast<double>(depthSum(refiner, fixture).item());
    parameters[3]->atMutableLinear(0) = kBias - kStep;
    const double minus = static_cast<double>(depthSum(refiner, fixture).item());
    parameters[3]->atMutableLinear(0) = kBias;
    requireNear((plus - minus) / (2.0 * static_cast<double>(kStep)), expected,
                1e-3 * std::fabs(expected), "central difference of the update bias");
}

void testRejectionPaths()
{
    const Fixture fixture = makeFixture(2, 3, 20250617u);
    const StereoRefiner refiner(20250617u);
    const Shape grid{2, 3};

    expectThrow<std::invalid_argument>(
        [&] { return refiner.refine(Tensor::zeros(Shape{2, 3}), fixture.depth); },
        "rank-2 evidence must be refused");
    expectThrow<std::invalid_argument>(
        [&] { return refiner.refine(Tensor::zeros(Shape{5, 2, 3}), fixture.depth); },
        "evidence with five channels must be refused");
    expectThrow<std::invalid_argument>(
        [&] {
            return refiner.refine(Tensor::zeros(Shape{6, 33, 3}), Tensor::full(Shape{33, 3}, 1.0f));
        },
        "an evidence extent above 32 must be refused");
    expectThrow<std::invalid_argument>(
        [&] { return refiner.refine(Tensor::zeros(Shape{6, 2, 0}), Tensor::zeros(Shape{2, 0})); },
        "an empty evidence extent must be refused");
    expectThrow<std::invalid_argument>(
        [&] { return refiner.refine(fixture.evidence, Tensor::full(Shape{2, 4}, 1.0f)); },
        "initial depth that is not the evidence grid must be refused");
    expectThrow<std::invalid_argument>(
        [&] { return refiner.refine(fixture.evidence, Tensor::full(Shape{1, 2, 3}, 1.0f)); },
        "rank-3 initial depth must be refused");
    expectThrow<std::invalid_argument>(
        [&] { return refiner.refine(fixture.evidence, Tensor::full(grid, 0.0f)); },
        "zero depth must be refused");
    expectThrow<std::invalid_argument>(
        [&] { return refiner.refine(fixture.evidence, Tensor::full(grid, -0.5f)); },
        "negative depth must be refused");
    expectThrow<std::invalid_argument>(
        [&] { return refiner.refine(fixture.evidence, Tensor::full(grid, 1e-7f)); },
        "depth below minimumCameraDepth must be refused");

    Tensor notFinite = fixture.evidence.detach();
    notFinite.atMutable({0, 0, 0}) = std::numeric_limits<float>::quiet_NaN();
    expectThrow<std::domain_error>([&] { return refiner.refine(notFinite, fixture.depth); },
                                   "non-finite evidence must be refused");
    expectThrow<std::domain_error>(
        [&] {
            return refiner.refine(
                fixture.evidence,
                Tensor::full(grid, std::numeric_limits<float>::infinity()));
        },
        "non-finite initial depth must be refused");

    // The bounded update cannot represent every finite product. A representable one is
    // returned; the product that is not is refused instead of becoming an inf.
    StereoRefiner saturated(20250617u);
    std::vector<Tensor*> parameters = saturated.parameters();
    setConstant(*parameters[2], 0.0f);
    setConstant(*parameters[3], static_cast<float>(kSaturatedSignal));
    const Tensor representable =
        saturated.refine(fixture.evidence, Tensor::full(grid, 1e38f));
    requireNear(static_cast<double>(representable.atLinear(0)) / 1e38, std::exp(0.2), 1e-5,
                "a representable refined depth is returned");
    expectThrow<std::overflow_error>(
        [&] { return saturated.refine(fixture.evidence, Tensor::full(grid, 3e38f)); },
        "a refined depth that overflows must be refused");
}

} // namespace

namespace arcmesh::testkit {

void runStereoRefinerTests()
{
    testSeededDeterminismAndRatioBound();
    std::cout << "PASS refiner determinism, rank-2 grid and the exp(+-0.2) depth ratio bound\n";
    testKnownRecurrenceValue();
    std::cout << "PASS closed-form two-step recurrence, identity at zero signal, saturated ratio\n";
    testGradientsThroughBothLayers();
    std::cout << "PASS non-zero gradients on four parameters and one central difference\n";
    testScalarRecurrenceDerivative();
    std::cout << "PASS scalar recurrence derivative against the graph and one central difference\n";
    testRejectionPaths();
    std::cout << "PASS malformed shape, invalid depth and output overflow rejections\n";
}

} // namespace arcmesh::testkit
