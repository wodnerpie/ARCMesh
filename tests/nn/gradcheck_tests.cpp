#include "nn/conv.h"
#include "nn/harness.h"
#include "nn/ops.h"
#include "nn/tensor.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using arcmesh::nn::Conv2dOptions;
using arcmesh::nn::Shape;
using arcmesh::nn::Tensor;
using arcmesh::testkit::checkGradients;
using arcmesh::testkit::CounterRng;
using arcmesh::testkit::fillRandom;
using arcmesh::testkit::require;
using arcmesh::testkit::requireGradientBound;
using arcmesh::testkit::requireNear;

using namespace arcmesh::nn;

// Central-difference step and bound, quoted in the log of every check below: the
// forward passes are float32, so h = 5e-3 keeps the cancellation term near 1e-5 and
// the truncation term below it for the smooth ops.
constexpr float kStep = 5e-3f;
constexpr double kBound = 1e-2;

template <class Build>
void check(const char* name, std::vector<Tensor*> parameters, Build build)
{
    const auto error = checkGradients(parameters, build, kStep);
    requireGradientBound(error, kBound, name);
}

// A fixed random weighting gives a scalar loss whose gradient is that weighting
// against the op's own gradient: the adjoint check the docs ask for.
[[nodiscard]] Tensor weightedSum(const Tensor& value, const Tensor& weights)
{
    return sum(mul(value, weights));
}

// The case a naive per-op autograd implementation gets wrong: one tensor consumed
// twice in the same expression must receive the sum of both contributions.
void testUsedTwice()
{
    std::vector<float> values{0.5f, -1.5f, 2.0f};
    Tensor x = Tensor::fromData({3}, values, true);

    // y = sum(x * x); dy/dx = 2x.
    x.zeroGrad();
    sum(mul(x, x)).backward();
    for (std::size_t index = 0; index < values.size(); ++index) {
        requireNear(x.grad()[index], 2.0 * static_cast<double>(values[index]), 1e-6,
                    "d/dx sum(x * x) = 2x");
    }

    // y = sum(x * x * x); dy/dx = 3x^2.
    x.zeroGrad();
    sum(mul(mul(x, x), x)).backward();
    for (std::size_t index = 0; index < values.size(); ++index) {
        const double expected = 3.0 * static_cast<double>(values[index]) *
                                static_cast<double>(values[index]);
        requireNear(x.grad()[index], expected, 1e-5, "d/dx sum(x * x * x) = 3x^2");
    }

    // y = sum(x * x + x * x); dy/dx = 4x. Two separate uses of x through two paths.
    x.zeroGrad();
    sum(add(mul(x, x), mul(x, x))).backward();
    for (std::size_t index = 0; index < values.size(); ++index) {
        requireNear(x.grad()[index], 4.0 * static_cast<double>(values[index]), 1e-5,
                    "d/dx sum(x * x + x * x) = 4x");
    }

    // Two different consumers with different weights: dy/dx = w1 + w2.
    Tensor w1 = Tensor::fromData({3}, {1.0f, 2.0f, 3.0f});
    Tensor w2 = Tensor::fromData({3}, {-0.5f, 0.5f, 1.5f});
    x.zeroGrad();
    sum(add(mul(x, w1), mul(x, w2))).backward();
    for (std::size_t index = 0; index < values.size(); ++index) {
        requireNear(x.grad()[index],
                    static_cast<double>(w1.atLinear(static_cast<std::int64_t>(index))) +
                        static_cast<double>(w2.atLinear(static_cast<std::int64_t>(index))),
                    1e-6, "two consumers accumulate");
    }

    // A diamond through a view: y = sum(x + transpose(x)) for a square x gives 2 per
    // element, because the transpose's backward shares the same node.
    Tensor square = Tensor::fromData({2, 2}, {0.25f, -0.5f, 1.25f, 2.5f}, true);
    square.zeroGrad();
    sum(add(square, transpose(square, 0, 1))).backward();
    for (std::int64_t index = 0; index < 4; ++index) {
        requireNear(square.grad()[static_cast<std::size_t>(index)], 2.0, 1e-6,
                    "a tensor used through a view accumulates twice");
    }

    // And the same fan-out on a nonlinear path, against the closed form
    // d/dx sum(tanh(x)^2) = 2 tanh(x) (1 - tanh(x)^2).
    square.zeroGrad();
    Tensor activation = tanh(square);
    sum(mul(activation, activation)).backward();
    for (std::int64_t index = 0; index < 4; ++index) {
        const double t = std::tanh(static_cast<double>(square.atLinear(index)));
        requireNear(square.grad()[static_cast<std::size_t>(index)],
                    2.0 * t * (1.0 - t * t), 1e-5,
                    "d/dx sum(tanh(x)^2) = 2 tanh(x) (1 - tanh(x)^2)");
    }
}

void testElementwiseGradients()
{
    CounterRng rng(0xa11ce);
    Tensor a = Tensor::zeros({2, 3}, true);
    Tensor b = Tensor::zeros({1, 3}, true);
    Tensor same = Tensor::zeros({2, 3}, true);
    fillRandom(a, rng, 0.4f, 1.2f);
    fillRandom(b, rng, 0.4f, 1.2f);
    fillRandom(same, rng, 0.4f, 1.2f);
    Tensor weights = Tensor::zeros({2, 3});
    fillRandom(weights, rng, -1.0f, 1.0f);
    Tensor broadcastWeights = Tensor::zeros({1, 3});
    fillRandom(broadcastWeights, rng, -1.0f, 1.0f);

    check("add(broadcast)", {&a, &b}, [&] { return weightedSum(add(a, b), weights); });
    check("sub", {&a, &same}, [&] { return weightedSum(sub(a, same), weights); });
    check("mul(broadcast)", {&a, &b}, [&] { return weightedSum(mul(a, b), weights); });
    check("div(broadcast)", {&a, &b}, [&] { return weightedSum(div(a, b), weights); });
    check("add(scalar)", {&a}, [&] { return weightedSum(add(a, 0.75f), weights); });
    check("sub(scalar)", {&a}, [&] { return weightedSum(sub(a, 0.75f), weights); });
    check("mul(scalar)", {&a}, [&] { return weightedSum(mul(a, -1.5f), weights); });
    check("div(scalar)", {&a}, [&] { return weightedSum(div(a, 1.25f), weights); });
    check("neg", {&a}, [&] { return weightedSum(neg(a), weights); });
    // A broadcast operand must receive the *sum* of the gradient over the stretched
    // axis; this is the check that catches a reduction over the wrong axis.
    check("add(broadcast, right operand)", {&same, &b},
          [&] { return weightedSum(add(same, b), weights); });
    check("mul(broadcast, right operand)", {&same, &b},
          [&] { return weightedSum(mul(same, b), weights); });
    check("sum of a broadcast product", {&a, &b}, [&] {
        return sum(mul(sum(mul(a, b), 0, true), broadcastWeights));
    });
}

void testUnaryGradients()
{
    CounterRng rng(0xbeef);
    Tensor x = Tensor::zeros({2, 3}, true);
    fillRandom(x, rng, 0.4f, 1.2f);
    Tensor weights = Tensor::zeros({2, 3});
    fillRandom(weights, rng, -1.0f, 1.0f);

    check("relu", {&x}, [&] { return weightedSum(relu(x), weights); });
    check("sigmoid", {&x}, [&] { return weightedSum(sigmoid(x), weights); });
    check("tanh", {&x}, [&] { return weightedSum(tanh(x), weights); });
    check("exp", {&x}, [&] { return weightedSum(exp(x), weights); });
    check("log", {&x}, [&] { return weightedSum(log(x), weights); });
}

void testMatmulGradients()
{
    CounterRng rng(0xfeed);
    Tensor left = Tensor::zeros({3, 4}, true);
    Tensor right = Tensor::zeros({4, 2}, true);
    fillRandom(left, rng, -1.0f, 1.0f);
    fillRandom(right, rng, -1.0f, 1.0f);
    Tensor weights = Tensor::zeros({3, 2});
    fillRandom(weights, rng, -1.0f, 1.0f);
    check("matmul 2-D", {&left, &right},
          [&] { return weightedSum(matmul(left, right), weights); });

    Tensor batchLeft = Tensor::zeros({2, 3, 4}, true);
    Tensor batchRight = Tensor::zeros({2, 4, 2}, true);
    fillRandom(batchLeft, rng, -1.0f, 1.0f);
    fillRandom(batchRight, rng, -1.0f, 1.0f);
    Tensor batchWeights = Tensor::zeros({2, 3, 2});
    fillRandom(batchWeights, rng, -1.0f, 1.0f);
    check("matmul batched", {&batchLeft, &batchRight}, [&] {
        return weightedSum(matmul(batchLeft, batchRight), batchWeights);
    });

    // A weight matrix used twice (a shared layer) must sum both contributions.
    left.zeroGrad();
    right.zeroGrad();
    sum(add(matmul(left, right), matmul(left, right))).backward();
    const std::vector<float> grad = right.grad();
    right.zeroGrad();
    sum(matmul(left, right)).backward();
    const std::vector<float> single = right.grad();
    require(grad.size() == single.size(), "shared matmul gradient size");
    for (std::size_t index = 0; index < grad.size(); ++index) {
        requireNear(grad[index], 2.0 * static_cast<double>(single[index]), 1e-6,
                    "a weight used in two matmuls accumulates twice");
    }
}

void testReductionGradients()
{
    CounterRng rng(0x5eed);
    Tensor x = Tensor::zeros({2, 3, 2}, true);
    fillRandom(x, rng, -1.0f, 1.0f);
    Tensor weights30 = Tensor::zeros({3, 2});
    fillRandom(weights30, rng, -1.0f, 1.0f);
    Tensor weights3 = Tensor::zeros({3});
    fillRandom(weights3, rng, -1.0f, 1.0f);
    Tensor weights23 = Tensor::zeros({2, 3});
    fillRandom(weights23, rng, -1.0f, 1.0f);
    Tensor weights2x1x2 = Tensor::zeros({2, 1, 2});
    fillRandom(weights2x1x2, rng, -1.0f, 1.0f);

    check("sum(axis 0)", {&x}, [&] { return weightedSum(sum(x, 0), weights30); });
    check("sum(axis 1 keepDim)", {&x}, [&] { return weightedSum(sum(x, 1, true), weights2x1x2); });
    check("sum(full)", {&x}, [&] { return mul(sum(x), 1.5f); });
    check("mean(axis -1)", {&x}, [&] { return weightedSum(mean(x, -1), weights23); });
    check("mean(axes {0, 2})", {&x}, [&] { return weightedSum(mean(x, {0, 2}), weights3); });
    check("mean(full)", {&x},
          [&] { return mul(mean(x), 2.0f); });
}

void testSoftmaxGradients()
{
    CounterRng rng(0x50f7);
    Tensor x = Tensor::zeros({2, 4}, true);
    fillRandom(x, rng, -2.0f, 2.0f);
    Tensor weights = Tensor::zeros({2, 4});
    fillRandom(weights, rng, -1.0f, 1.0f);
    check("softmax(axis 1)", {&x}, [&] { return weightedSum(softmax(x, 1), weights); });
    check("softmax(axis 0)", {&x}, [&] { return weightedSum(softmax(x, 0), weights); });
    check("logSoftmax(axis 1)", {&x}, [&] { return weightedSum(logSoftmax(x, 1), weights); });

    // A (2, 2, 3) tensor softmaxed over the middle axis exercises inner > 1.
    Tensor cube = Tensor::zeros({2, 2, 3}, true);
    fillRandom(cube, rng, -2.0f, 2.0f);
    Tensor cubeWeights = Tensor::zeros({2, 2, 3});
    fillRandom(cubeWeights, rng, -1.0f, 1.0f);
    check("softmax(axis 1 of a cube)", {&cube},
          [&] { return weightedSum(softmax(cube, 1), cubeWeights); });
    check("logSoftmax(axis 1 of a cube)", {&cube},
          [&] { return weightedSum(logSoftmax(cube, 1), cubeWeights); });
}

void testLayerNormGradients()
{
    CounterRng rng(0x1a7e);
    Tensor x = Tensor::zeros({3, 4}, true);
    Tensor gamma = Tensor::zeros({4}, true);
    Tensor beta = Tensor::zeros({4}, true);
    fillRandom(x, rng, -2.0f, 2.0f);
    fillRandom(gamma, rng, 0.5f, 1.5f);
    fillRandom(beta, rng, -0.5f, 0.5f);
    Tensor weights = Tensor::zeros({3, 4});
    fillRandom(weights, rng, -1.0f, 1.0f);

    check("layerNorm(x, gamma, beta)", {&x, &gamma, &beta},
          [&] { return weightedSum(layerNorm(x, gamma, beta, 1e-5f), weights); });
    check("layerNorm(x, gamma)", {&x, &gamma},
          [&] { return weightedSum(layerNorm(x, gamma, 1e-4f), weights); });
    check("layerNorm(x)", {&x}, [&] { return weightedSum(layerNorm(x, 1e-4f), weights); });
}

void testViewGradients()
{
    CounterRng rng(0x71e5);
    Tensor x = Tensor::zeros({2, 3}, true);
    fillRandom(x, rng, -1.0f, 1.0f);
    Tensor weights6 = Tensor::zeros({6});
    fillRandom(weights6, rng, -1.0f, 1.0f);
    Tensor weights32 = Tensor::zeros({3, 2});
    fillRandom(weights32, rng, -1.0f, 1.0f);
    Tensor weights22 = Tensor::zeros({2, 2});
    fillRandom(weights22, rng, -1.0f, 1.0f);

    check("reshape", {&x}, [&] { return weightedSum(reshape(x, {3, 2}), weights32); });
    check("flatten", {&x}, [&] { return weightedSum(flatten(x), weights6); });
    check("transpose", {&x}, [&] { return weightedSum(transpose(x, 0, 1), weights32); });
    check("slice", {&x}, [&] { return weightedSum(slice(x, 1, 1, 2), weights22); });

    // Slice drops what it does not keep: the gradient outside the window is exactly
    // zero, not an uninitialised value.
    x.zeroGrad();
    sum(slice(x, 1, 1, 2)).backward();
    for (std::int64_t row = 0; row < 2; ++row) {
        require(x.grad()[static_cast<std::size_t>(row * 3)] == 0.0f,
                "the gradient outside a slice window is zero");
        require(x.grad()[static_cast<std::size_t>(row * 3 + 1)] == 1.0f,
                "the gradient inside a slice window is one");
        require(x.grad()[static_cast<std::size_t>(row * 3 + 2)] == 1.0f,
                "the gradient inside a slice window is one");
    }
}

void testConvGradients()
{
    CounterRng rng(0xc0a7);
    Tensor input = Tensor::zeros({1, 2, 3, 3}, true);
    Tensor weight = Tensor::zeros({2, 2, 2, 2}, true);
    Tensor bias = Tensor::zeros({2}, true);
    fillRandom(input, rng, -1.0f, 1.0f);
    fillRandom(weight, rng, -1.0f, 1.0f);
    fillRandom(bias, rng, -1.0f, 1.0f);
    Tensor weights = Tensor::zeros({1, 2, 4, 4});  // stride 1, pad 1 gives 4x4
    fillRandom(weights, rng, -1.0f, 1.0f);
    Tensor smallWeights = Tensor::zeros({1, 2, 2, 2});  // stride 1, pad 0 gives 2x2
    fillRandom(smallWeights, rng, -1.0f, 1.0f);

    check("conv2d(input, weight, bias) stride 1 pad 1", {&input, &weight, &bias}, [&] {
        return weightedSum(conv2d(input, weight, bias, Conv2dOptions{1, 1, 1}), weights);
    });
    check("conv2d(input, weight) stride 1 pad 0", {&input, &weight}, [&] {
        return weightedSum(conv2d(input, weight, Conv2dOptions{1, 0, 1}), smallWeights);
    });

    // im2col's own gradient: overlapping patches must accumulate, which is exactly
    // the scatter its backward closure performs. Both im2col cases below land on a
    // (1, C * KH * KW, 4) column matrix, so one weighting serves both.
    Tensor columnWeights = Tensor::zeros({1, 8, 4});
    fillRandom(columnWeights, rng, -1.0f, 1.0f);
    check("im2col stride 1 pad 0", {&input}, [&] {
        return weightedSum(im2col(input, 2, 2, Conv2dOptions{1, 0, 1}), columnWeights);
    });
    check("im2col stride 2 pad 1 dilation 2", {&input}, [&] {
        return weightedSum(im2col(input, 2, 2, Conv2dOptions{2, 1, 2}), columnWeights);
    });
}

} // namespace

namespace arcmesh::testkit {

void runGradientCheckTests()
{
    std::cout << "  central differences, step " << kStep << ", relative bound " << kBound << '\n';
    testUsedTwice();
    std::cout << "PASS a tensor used twice accumulates its gradient\n";
    testElementwiseGradients();
    std::cout << "PASS elementwise gradients\n";
    testUnaryGradients();
    std::cout << "PASS activation gradients\n";
    testMatmulGradients();
    std::cout << "PASS matmul gradients\n";
    testReductionGradients();
    std::cout << "PASS reduction gradients\n";
    testSoftmaxGradients();
    std::cout << "PASS softmax gradients\n";
    testLayerNormGradients();
    std::cout << "PASS layer norm gradients\n";
    testViewGradients();
    std::cout << "PASS view gradients\n";
    testConvGradients();
    std::cout << "PASS convolution and patch gradients\n";
}

} // namespace arcmesh::testkit
