#include "nn/harness.h"
#include "nn/optim.h"
#include "nn/ops.h"
#include "nn/tensor.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

using arcmesh::nn::AdamW;
using arcmesh::nn::AdamWOptions;
using arcmesh::nn::Sgd;
using arcmesh::nn::SgdOptions;
using arcmesh::nn::Tensor;
using arcmesh::testkit::expectThrow;
using arcmesh::testkit::require;
using arcmesh::testkit::requireNear;

// One AdamW step of the header's formula, in double, written independently:
//   m = b1 m + (1 - b1) g;  v = b2 v + (1 - b2) g^2
//   bias1 = 1 - b1^t; bias2 = 1 - b2^t
//   w = (1 - lr * wd) w - lr * (m / bias1) / (sqrt(v / bias2) + eps)
void referenceAdamW(std::vector<double>& weight, std::vector<double>& first,
                    std::vector<double>& second, const std::vector<double>& gradient,
                    const AdamWOptions& options, const int step)
{
    const double beta1 = options.beta1;
    const double beta2 = options.beta2;
    const double bias1 = 1.0 - std::pow(beta1, step);
    const double bias2 = 1.0 - std::pow(beta2, step);
    for (std::size_t index = 0; index < weight.size(); ++index) {
        const double g = gradient[index];
        first[index] = beta1 * first[index] + (1.0 - beta1) * g;
        second[index] = beta2 * second[index] + (1.0 - beta2) * g * g;
        const double firstHat = first[index] / bias1;
        const double secondHat = second[index] / bias2;
        double value = weight[index];
        value *= 1.0 - static_cast<double>(options.learningRate) *
                          static_cast<double>(options.weightDecay);
        value -= static_cast<double>(options.learningRate) * firstHat /
                 (std::sqrt(secondHat) + static_cast<double>(options.epsilon));
        weight[index] = value;
    }
}

void testAdamWHandComputed()
{
    AdamWOptions options;
    options.learningRate = 0.01f;
    options.beta1 = 0.9f;
    options.beta2 = 0.999f;
    options.epsilon = 1e-8f;
    options.weightDecay = 0.01f;
    AdamW optimizer(options);
    Tensor weight = Tensor::fromData({2}, {0.5f, -1.0f}, true);
    const std::vector<Tensor*> parameters{&weight};
    const std::vector<double> gradient{0.1, -0.2};

    std::vector<double> expected{0.5, -1.0};
    std::vector<double> first{0.0, 0.0};
    std::vector<double> second{0.0, 0.0};
    double worstDeviation = 0.0;
    for (int step = 1; step <= 3; ++step) {
        weight.zeroGrad();
        weight.accumulateGrad({static_cast<float>(gradient[0]), static_cast<float>(gradient[1])});
        optimizer.step(parameters);
        require(optimizer.steps() == static_cast<std::uint64_t>(step),
                "AdamW counts one step per update");
        referenceAdamW(expected, first, second, gradient, options, step);
        for (std::size_t index = 0; index < expected.size(); ++index) {
            const double actual = weight.atLinear(static_cast<std::int64_t>(index));
            worstDeviation = std::max(worstDeviation, std::fabs(actual - expected[index]));
            requireNear(actual, expected[index], 5e-6,
                        "AdamW against the hand-computed reference");
        }
    }
    std::cout << "      AdamW 3 steps, lr " << options.learningRate << ", beta1 "
              << options.beta1 << ", beta2 " << options.beta2 << ", eps " << options.epsilon
              << ", weight decay " << options.weightDecay << ": worst deviation from the double "
              << "reference " << worstDeviation << " (bound 5e-6)" << std::endl;
}

void testAdamWDecayIsDecoupled()
{
    // A zero gradient leaves m and v at zero, so the adaptive term is exactly zero and
    // the only change is the decoupled decay: w <- (1 - lr * wd) w.
    AdamWOptions options;
    options.learningRate = 0.1f;
    options.weightDecay = 0.5f;
    options.epsilon = 1e-8f;
    AdamW optimizer(options);
    Tensor weight = Tensor::fromData({1}, {2.0f}, true);
    const std::vector<Tensor*> parameters{&weight};
    for (int step = 1; step <= 3; ++step) {
        weight.zeroGrad();
        weight.accumulateGrad({0.0f});
        optimizer.step(parameters);
    }
    const double factor = 1.0 - 0.1 * 0.5;
    requireNear(weight.atLinear(0), 2.0 * factor * factor * factor, 1e-6,
                "AdamW decays the weight independently of the gradient");
}

void testSgdHandComputed()
{
    SgdOptions options;
    options.learningRate = 0.05f;
    options.momentum = 0.9f;
    options.weightDecay = 0.1f;
    Sgd optimizer(options);
    Tensor weight = Tensor::fromData({2}, {1.0f, -2.0f}, true);
    const std::vector<Tensor*> parameters{&weight};
    const std::vector<double> gradient{0.2, -0.4};

    std::vector<double> expected{1.0, -2.0};
    std::vector<double> velocity{0.0, 0.0};
    double worstDeviation = 0.0;
    for (int step = 1; step <= 3; ++step) {
        weight.zeroGrad();
        weight.accumulateGrad({0.2f, -0.4f});
        optimizer.step(parameters);
        require(optimizer.steps() == static_cast<std::uint64_t>(step),
                "SGD counts one step per update");
        for (std::size_t index = 0; index < expected.size(); ++index) {
            const double g = gradient[index] + static_cast<double>(options.weightDecay) *
                                                   expected[index];
            velocity[index] = static_cast<double>(options.momentum) * velocity[index] + g;
            expected[index] -= static_cast<double>(options.learningRate) * velocity[index];
            const double actual = weight.atLinear(static_cast<std::int64_t>(index));
            worstDeviation = std::max(worstDeviation, std::fabs(actual - expected[index]));
            requireNear(actual, expected[index], 1e-6,
                        "SGD with momentum and coupled weight decay against the reference");
        }
    }
    std::cout << "      SGD 3 steps, lr " << options.learningRate << ", momentum "
              << options.momentum << ", coupled weight decay " << options.weightDecay
              << ": worst deviation " << worstDeviation << " (bound 1e-6)" << std::endl;
}

void testFrozenAndGradientlessParameters()
{
    AdamW optimizer(AdamWOptions{});
    Tensor active = Tensor::fromData({1}, {1.0f}, true);
    Tensor gradientless = Tensor::fromData({1}, {1.0f}, true);
    Tensor frozen = Tensor::fromData({1}, {1.0f}, false);
    const std::vector<Tensor*> parameters{&active, &gradientless, &frozen};
    active.zeroGrad();
    active.accumulateGrad({0.5f});
    optimizer.step(parameters);
    require(active.atLinear(0) != 1.0f, "the active parameter moved");
    require(gradientless.atLinear(0) == 1.0f, "a parameter without a gradient is untouched");
    require(frozen.atLinear(0) == 1.0f, "a frozen parameter is untouched");

    // A step with nothing to update does not advance the counter, so bias correction
    // still refers to the number of updates that actually happened.
    const auto before = optimizer.steps();
    gradientless.zeroGrad();
    optimizer.step({&gradientless});
    require(optimizer.steps() == before, "a step with no gradient does not count");
}

void testNonFiniteRefusal()
{
    AdamW optimizer(AdamWOptions{});
    Tensor weight = Tensor::fromData({2}, {1.0f, 2.0f}, true);
    const std::vector<Tensor*> parameters{&weight};
    weight.zeroGrad();
    weight.accumulateGrad({0.25f, 0.25f});
    optimizer.step(parameters);
    const float afterFirstStep0 = weight.atLinear(0);
    const float afterFirstStep1 = weight.atLinear(1);
    const auto stepsAfterFirst = optimizer.steps();

    weight.zeroGrad();
    weight.accumulateGrad({std::nanf(""), 0.25f});
    expectThrow<std::runtime_error>([&] { optimizer.step(parameters); },
                                    "a NaN gradient must abort the update");
    require(weight.atLinear(0) == afterFirstStep0 && weight.atLinear(1) == afterFirstStep1,
            "a refused update leaves every weight untouched");
    require(optimizer.steps() == stepsAfterFirst,
            "a refused update does not advance the step counter");

    // An infinite parameter is refused as well, before any arithmetic.
    Tensor broken = Tensor::fromData({1}, {std::numeric_limits<float>::infinity()}, true);
    broken.zeroGrad();
    broken.accumulateGrad({1.0f});
    expectThrow<std::runtime_error>([&] { Sgd(SgdOptions{}).step({&broken}); },
                                    "a non-finite parameter must abort the update");
}

void testOptimizerDeterminism()
{
    // Two optimizers on identical weights fed identical gradients: bit-for-bit equal
    // weights after every step. The update is a fixed sequence of scalar operations,
    // not a reduction over a container, so this is a property and not a coincidence.
    AdamWOptions options;
    options.learningRate = 3e-3f;
    options.weightDecay = 1e-2f;
    AdamW left(options);
    AdamW right(options);
    Tensor leftWeight = Tensor::fromData({4}, {0.1f, 0.2f, 0.3f, 0.4f}, true);
    Tensor rightWeight = Tensor::fromData({4}, {0.1f, 0.2f, 0.3f, 0.4f}, true);
    for (int step = 0; step < 5; ++step) {
        const float scale = static_cast<float>(step + 1) * 0.05f;
        leftWeight.zeroGrad();
        rightWeight.zeroGrad();
        leftWeight.accumulateGrad({scale, -scale, 0.5f * scale, -0.5f * scale});
        rightWeight.accumulateGrad({scale, -scale, 0.5f * scale, -0.5f * scale});
        left.step({&leftWeight});
        right.step({&rightWeight});
        require(std::memcmp(leftWeight.data(), rightWeight.data(), sizeof(float) * 4) == 0,
                "AdamW is deterministic");
    }
}

void testZeroGradList()
{
    Tensor first = Tensor::fromData({1}, {1.0f}, true);
    Tensor second = Tensor::fromData({2}, {1.0f, 1.0f}, true);
    first.accumulateGrad({1.0f});
    second.accumulateGrad({1.0f, 1.0f});
    require(first.hasGrad() && second.hasGrad(), "gradients are present before zeroGrad");
    arcmesh::nn::zeroGrad({&first, &second});
    require(!first.hasGrad() && !second.hasGrad(), "zeroGrad clears a parameter list");
}

} // namespace

namespace arcmesh::testkit {

void runOptimizerTests()
{
    testAdamWHandComputed();
    std::cout << "PASS AdamW matches three hand-computed steps\n";
    testAdamWDecayIsDecoupled();
    std::cout << "PASS AdamW weight decay is decoupled\n";
    testSgdHandComputed();
    std::cout << "PASS SGD momentum and coupled decay match the reference\n";
    testFrozenAndGradientlessParameters();
    std::cout << "PASS frozen and gradientless parameters are skipped\n";
    testNonFiniteRefusal();
    std::cout << "PASS non-finite gradients abort the update\n";
    testOptimizerDeterminism();
    std::cout << "PASS optimizers are deterministic\n";
    testZeroGradList();
    std::cout << "PASS zeroGrad over a parameter list\n";
}

} // namespace arcmesh::testkit
