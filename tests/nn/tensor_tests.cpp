#include "nn/conv.h"
#include "nn/ops.h"
#include "nn/tensor.h"
#include "nn/harness.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using arcmesh::nn::Conv2dOptions;
using arcmesh::nn::Shape;
using arcmesh::nn::Tensor;
using arcmesh::testkit::CounterRng;
using arcmesh::testkit::expectThrow;
using arcmesh::testkit::require;
using arcmesh::testkit::requireNear;

using namespace arcmesh::nn;

// ---- reference formulas, written independently of the implementation ----

double referenceSoftmax(const std::vector<double>& logits, std::vector<double>& output)
{
    const double maximum = *std::max_element(logits.begin(), logits.end());
    double total = 0.0;
    output.assign(logits.size(), 0.0);
    for (std::size_t index = 0; index < logits.size(); ++index) {
        output[index] = std::exp(logits[index] - maximum);
        total += output[index];
    }
    for (double& value : output) {
        value /= total;
    }
    return total;
}

// Row-wise layer norm over the last axis, biased variance, epsilon inside the root.
void referenceLayerNorm(const std::vector<double>& input, std::size_t columns,
                        const std::vector<double>& gamma, const std::vector<double>& beta,
                        double epsilon, std::vector<double>& output)
{
    output.assign(input.size(), 0.0);
    const std::size_t rows = input.size() / columns;
    for (std::size_t row = 0; row < rows; ++row) {
        double mean = 0.0;
        for (std::size_t column = 0; column < columns; ++column) {
            mean += input[row * columns + column];
        }
        mean /= static_cast<double>(columns);
        double variance = 0.0;
        for (std::size_t column = 0; column < columns; ++column) {
            const double delta = input[row * columns + column] - mean;
            variance += delta * delta;
        }
        variance /= static_cast<double>(columns);
        const double inverse = 1.0 / std::sqrt(variance + epsilon);
        for (std::size_t column = 0; column < columns; ++column) {
            output[row * columns + column] =
                gamma[column] * (input[row * columns + column] - mean) * inverse + beta[column];
        }
    }
}

// Naive cross-correlation, straight from the documented formula, in double.
[[nodiscard]] std::vector<double> referenceConv(const std::vector<double>& input,
                                                const std::vector<double>& weight,
                                                const std::vector<double>& bias,
                                                std::int64_t batches, std::int64_t channels,
                                                std::int64_t height, std::int64_t width,
                                                std::int64_t outChannels,
                                                std::int64_t kernelHeight,
                                                std::int64_t kernelWidth,
                                                const Conv2dOptions& options)
{
    const std::int64_t outHeight =
        (height + 2 * options.padding - options.dilation * (kernelHeight - 1) - 1) /
            options.stride +
        1;
    const std::int64_t outWidth =
        (width + 2 * options.padding - options.dilation * (kernelWidth - 1) - 1) /
            options.stride +
        1;
    std::vector<double> output(
        static_cast<std::size_t>(batches * outChannels * outHeight * outWidth), 0.0);
    for (std::int64_t n = 0; n < batches; ++n) {
        for (std::int64_t o = 0; o < outChannels; ++o) {
            for (std::int64_t y = 0; y < outHeight; ++y) {
                for (std::int64_t x = 0; x < outWidth; ++x) {
                    double total = bias.empty() ? 0.0 : bias[static_cast<std::size_t>(o)];
                    for (std::int64_t c = 0; c < channels; ++c) {
                        for (std::int64_t ky = 0; ky < kernelHeight; ++ky) {
                            for (std::int64_t kx = 0; kx < kernelWidth; ++kx) {
                                const std::int64_t iy = y * options.stride +
                                                        ky * options.dilation - options.padding;
                                const std::int64_t ix = x * options.stride +
                                                        kx * options.dilation - options.padding;
                                if (iy < 0 || iy >= height || ix < 0 || ix >= width) {
                                    continue;
                                }
                                const double sample = input[static_cast<std::size_t>(
                                    ((n * channels + c) * height + iy) * width + ix)];
                                const double filter = weight[static_cast<std::size_t>(
                                    ((o * channels + c) * kernelHeight + ky) * kernelWidth + kx)];
                                total += sample * filter;
                            }
                        }
                    }
                    output[static_cast<std::size_t>(
                        ((n * outChannels + o) * outHeight + y) * outWidth + x)] = total;
                }
            }
        }
    }
    return output;
}

[[nodiscard]] std::vector<double> toDouble(const Tensor& tensor)
{
    const float* values = tensor.data();
    return std::vector<double>(values, values + tensor.numel());
}

// ---- storage, layout and access ----

void testLayoutAndAccess()
{
    Tensor data = Tensor::fromData({2, 3}, {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f});
    require(data.shape() == Shape{2, 3}, "fromData keeps the shape");
    require(data.strides() == Shape{3, 1}, "row-major strides of (2, 3) are (3, 1)");
    require(data.numel() == 6, "numel of (2, 3) is 6");
    require(data.rank() == 2, "rank of (2, 3) is 2");
    require(data.size(0) == 2 && data.size(1) == 3, "size per axis");
    require(data.size(-1) == 3, "a negative axis counts from the last");
    require(data.at({1, 2}) == 5.0f, "at({1, 2}) of a (2, 3) tensor is element 5");
    require(data.at({0, 1}) == 1.0f, "at({0, 1}) is element 1");
    require(data.atLinear(4) == 4.0f, "atLinear(4) is element 4");
    require(data.atLinear(2) == data.at({0, 2}), "atLinear and at agree");

    Tensor flat = Tensor::fromData({6}, {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f});
    require(flat.strides() == Shape{1}, "1-D strides are (1,)");

    Tensor arange = Tensor::arange(5, 1.0f, 2.0f);
    require(arange.shape() == Shape{5}, "arange is 1-D");
    for (std::int64_t index = 0; index < 5; ++index) {
        requireNear(arange.atLinear(index), 1.0 + 2.0 * static_cast<double>(index), 1e-6,
                    "arange value");
    }

    Tensor scalar = Tensor::scalar(2.5f);
    require(scalar.shape().empty(), "a scalar tensor has rank 0");
    require(scalar.numel() == 1, "a scalar tensor has one element");
    requireNear(scalar.item(), 2.5, 0.0, "scalar item");

    Tensor zeros = Tensor::zeros({2, 2});
    require(zeros.at({0, 0}) == 0.0f && zeros.at({1, 1}) == 0.0f, "zeros is zero");
    Tensor filled = Tensor::full({2, 2}, -3.5f);
    require(filled.at({1, 0}) == -3.5f, "full fills every element");

    // A leaf is writable; that is how a parameter is perturbed.
    filled.atMutable({0, 1}) = 7.5f;
    require(filled.at({0, 1}) == 7.5f, "a leaf element is writable");
    filled.atMutableLinear(3) = -1.0f;
    require(filled.atLinear(3) == -1.0f, "a leaf element is writable in linear order");

    // Gradients start absent, then accumulate.
    Tensor parameter = Tensor::zeros({2}, true);
    require(parameter.requiresGrad(), "requiresGrad is kept");
    require(!parameter.hasGrad(), "a fresh parameter has no gradient buffer");
    parameter.accumulateGrad({1.0f, 2.0f});
    requireNear(parameter.grad()[1], 2.0, 0.0, "accumulateGrad sets the gradient");
    parameter.accumulateGrad({0.5f, 0.5f});
    requireNear(parameter.grad()[0], 1.5, 0.0, "accumulateGrad adds rather than replaces");
    parameter.zeroGrad();
    require(!parameter.hasGrad(), "zeroGrad clears the gradient");
}

void testViews()
{
    const std::vector<float> values{0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
    Tensor input = Tensor::fromData({2, 3}, values, true);

    Tensor reshaped = reshape(input, {3, 2});
    require(reshaped.shape() == Shape{3, 2}, "reshape changes the shape");
    for (std::int64_t index = 0; index < 6; ++index) {
        require(reshaped.atLinear(index) == values[static_cast<std::size_t>(index)],
                "reshape keeps the linear order");
    }
    Tensor flattened = flatten(input);
    require(flattened.shape() == Shape{6}, "flatten gives one axis");

    Tensor transposed = transpose(input, 0, 1);
    require(transposed.shape() == Shape{3, 2}, "transpose swaps the axes");
    for (std::int64_t row = 0; row < 2; ++row) {
        for (std::int64_t column = 0; column < 3; ++column) {
            require(transposed.at({column, row}) == input.at({row, column}),
                    "transpose maps (i, j) to (j, i)");
        }
    }
    Tensor cube = Tensor::fromData({2, 3, 2}, [&] {
        std::vector<float> data(12);
        for (std::int64_t index = 0; index < 12; ++index) {
            data[static_cast<std::size_t>(index)] = static_cast<float>(index);
        }
        return data;
    }());
    Tensor swapped = transpose(cube, 0, 2);
    require(swapped.shape() == Shape{2, 3, 2}, "transpose of a cube keeps the shape");
    for (std::int64_t a = 0; a < 2; ++a) {
        for (std::int64_t b = 0; b < 3; ++b) {
            for (std::int64_t c = 0; c < 2; ++c) {
                require(swapped.at({c, b, a}) == cube.at({a, b, c}),
                        "transpose(cube, 0, 2) maps (a, b, c) to (c, b, a)");
            }
        }
    }

    Tensor sliced = slice(Tensor::fromData({3, 4}, [&] {
        std::vector<float> data(12);
        for (std::int64_t index = 0; index < 12; ++index) {
            data[static_cast<std::size_t>(index)] = static_cast<float>(index);
        }
        return data;
    }()),
                          1, 1, 2);
    require(sliced.shape() == Shape{3, 2}, "slice reduces one axis");
    for (std::int64_t row = 0; row < 3; ++row) {
        for (std::int64_t column = 0; column < 2; ++column) {
            require(sliced.at({row, column}) ==
                        static_cast<float>(row * 4 + column + 1),
                    "slice keeps the selected window");
        }
    }

    // A view is a new contiguous block: writing one does not write the other, and a
    // result of an op refuses writes because its backward closure saved the values.
    expectThrow<std::logic_error>([&] { reshaped.atMutableLinear(0) = 1.0f; },
                                 "writing an op result is refused");
}

void testBroadcastForward()
{
    // (2, 1, 3) + (1, 4, 1) -> (2, 4, 3)
    Tensor left = Tensor::fromData({2, 1, 3}, {1.0f, 2.0f, 3.0f, 10.0f, 20.0f, 30.0f});
    Tensor right = Tensor::fromData({1, 4, 1}, {0.5f, 1.5f, 2.5f, 3.5f});
    Tensor sum3d = add(left, right);
    require(sum3d.shape() == Shape{2, 4, 3}, "(2, 1, 3) + (1, 4, 1) broadcasts to (2, 4, 3)");
    requireNear(sum3d.at({0, 0, 0}), 1.5, 0.0, "broadcast add, first plane");
    requireNear(sum3d.at({0, 3, 2}), 6.5, 0.0, "broadcast add, last row of the first plane");
    requireNear(sum3d.at({1, 2, 1}), 22.5, 0.0, "broadcast add, second plane");

    Tensor column = Tensor::fromData({2, 1}, {1.0f, 2.0f});
    Tensor row = Tensor::fromData({1, 3}, {10.0f, 20.0f, 30.0f});
    Tensor outer = mul(column, row);
    require(outer.shape() == Shape{2, 3}, "(2, 1) * (1, 3) broadcasts to (2, 3)");
    requireNear(outer.at({1, 2}), 60.0, 0.0, "outer product value");

    Tensor scalar = Tensor::scalar(4.0f);
    Tensor scaled = mul(left, scalar);
    require(scaled.shape() == left.shape(), "a rank-0 operand does not change the shape");
    requireNear(scaled.at({0, 0, 2}), 12.0, 0.0, "rank-0 broadcast value");

    Tensor vector = Tensor::fromData({3}, {1.0f, 10.0f, 100.0f});
    Tensor shifted = add(mul(left, 2.0f), vector);
    require(shifted.shape() == Shape{2, 1, 3}, "trailing-axis broadcast keeps the shape");
    requireNear(shifted.at({1, 0, 2}), 2.0 * 30.0 + 100.0, 1e-5, "trailing broadcast value");

    expectThrow<std::invalid_argument>([] {
        (void)add(Tensor::zeros({2, 3}), Tensor::zeros({4}));
    }, "(2, 3) and (4,) do not broadcast");
    expectThrow<std::invalid_argument>([] {
        (void)mul(Tensor::zeros({2, 3}), Tensor::zeros({3, 2}));
    }, "(2, 3) and (3, 2) do not broadcast");
}

void testMatmulAgainstLoops()
{
    CounterRng rng(0x51dec0deu);
    const std::int64_t rows = 3;
    const std::int64_t inner = 4;
    const std::int64_t outside = 2;
    Tensor left = Tensor::zeros({rows, inner}, true);
    Tensor right = Tensor::zeros({inner, outside}, true);
    arcmesh::testkit::fillRandom(left, rng, -1.0f, 1.0f);
    arcmesh::testkit::fillRandom(right, rng, -1.0f, 1.0f);
    Tensor product = matmul(left, right);
    require(product.shape() == Shape{rows, outside}, "matmul shape is (M, N)");
    for (std::int64_t row = 0; row < rows; ++row) {
        for (std::int64_t column = 0; column < outside; ++column) {
            double total = 0.0;
            for (std::int64_t k = 0; k < inner; ++k) {
                total += static_cast<double>(left.at({row, k})) *
                         static_cast<double>(right.at({k, column}));
            }
            requireNear(product.at({row, column}), total, 1e-6, "matmul against a triple loop");
        }
    }

    // Batched: (2, 2, 4) x (2, 4, 3).
    const std::int64_t batches = 2;
    Tensor batchedLeft = Tensor::zeros({batches, 2, 4}, true);
    Tensor batchedRight = Tensor::zeros({batches, 4, 3}, true);
    arcmesh::testkit::fillRandom(batchedLeft, rng, -1.0f, 1.0f);
    arcmesh::testkit::fillRandom(batchedRight, rng, -1.0f, 1.0f);
    Tensor batched = matmul(batchedLeft, batchedRight);
    require(batched.shape() == Shape{batches, 2, 3}, "batched matmul keeps the leading axes");
    for (std::int64_t batch = 0; batch < batches; ++batch) {
        for (std::int64_t row = 0; row < 2; ++row) {
            for (std::int64_t column = 0; column < 3; ++column) {
                double total = 0.0;
                for (std::int64_t k = 0; k < 4; ++k) {
                    total += static_cast<double>(batchedLeft.at({batch, row, k})) *
                             static_cast<double>(batchedRight.at({batch, k, column}));
                }
                requireNear(batched.at({batch, row, column}), total, 1e-6,
                            "batched matmul against a triple loop");
            }
        }
    }

    // A 1 x 1 product is a product, not a special case.
    Tensor one = matmul(Tensor::fromData({1, 1}, {3.0f}), Tensor::fromData({1, 1}, {-2.0f}));
    require(one.shape() == Shape{1, 1}, "1x1 matmul keeps the shape");
    requireNear(one.at({0, 0}), -6.0, 0.0, "1x1 matmul value");

    expectThrow<std::invalid_argument>([] {
        (void)matmul(Tensor::zeros({2, 3}), Tensor::zeros({4, 2}));
    }, "inner dimensions must match");
    expectThrow<std::invalid_argument>([] {
        (void)matmul(Tensor::zeros({3}), Tensor::zeros({3, 1}));
    }, "a 1-D left operand is rejected");
    expectThrow<std::invalid_argument>([] {
        (void)matmul(Tensor::zeros({2, 2, 3}), Tensor::zeros({3, 3, 2}));
    }, "differing leading axes are rejected rather than broadcast");
}

void testUnaryForward()
{
    const std::vector<float> values{-2.0f, -0.5f, 0.0f, 0.5f, 2.0f};
    Tensor input = Tensor::fromData({5}, values, true);
    Tensor activated = relu(input);
    Tensor sigmoided = sigmoid(input);
    Tensor hyperbolic = tanh(input);
    Tensor exponentials = exp(input);
    Tensor logarithms = log(Tensor::fromData({5}, {0.25f, 0.5f, 1.0f, 2.0f, 4.0f}));
    for (std::size_t index = 0; index < values.size(); ++index) {
        const auto x = static_cast<double>(values[index]);
        requireNear(activated.atLinear(static_cast<std::int64_t>(index)),
                    x > 0.0 ? x : 0.0, 0.0, "relu value");
        requireNear(sigmoided.atLinear(static_cast<std::int64_t>(index)),
                    1.0 / (1.0 + std::exp(-x)), 1e-7, "sigmoid value");
        requireNear(hyperbolic.atLinear(static_cast<std::int64_t>(index)), std::tanh(x), 1e-7,
                    "tanh value");
        requireNear(exponentials.atLinear(static_cast<std::int64_t>(index)), std::exp(x), 1e-6,
                    "exp value");
    }
    const std::vector<double> logs{0.25, 0.5, 1.0, 2.0, 4.0};
    for (std::size_t index = 0; index < logs.size(); ++index) {
        requireNear(logarithms.atLinear(static_cast<std::int64_t>(index)), std::log(logs[index]),
                    1e-7, "log value");
    }
    requireNear(neg(input).atLinear(0), 2.0, 0.0, "neg flips the sign");

    // The edges of the float range live in testExtremeValues(), which states the
    // policy per op; a threshold inside the subnormal range cannot be asserted here
    // because an optimised build may flush denormals (testExtremeValues says why).
}

void testSoftmaxForward()
{
    // Axis 1 of a (2, 3) matrix: one row each.
    Tensor logits = Tensor::fromData({2, 3}, {1.0f, 2.0f, 3.0f, -1.0f, 0.0f, 1.0f}, true);
    Tensor probabilities = softmax(logits, 1);
    require(probabilities.shape() == logits.shape(), "softmax keeps the shape");
    for (std::int64_t row = 0; row < 2; ++row) {
        std::vector<double> rowLogits(3);
        for (std::int64_t column = 0; column < 3; ++column) {
            rowLogits[static_cast<std::size_t>(column)] =
                static_cast<double>(logits.at({row, column}));
        }
        std::vector<double> expected;
        referenceSoftmax(rowLogits, expected);
        double total = 0.0;
        for (std::int64_t column = 0; column < 3; ++column) {
            requireNear(probabilities.at({row, column}),
                        expected[static_cast<std::size_t>(column)], 1e-6,
                        "softmax against the reference formula");
            total += probabilities.at({row, column});
        }
        requireNear(total, 1.0, 1e-6, "softmax row sums to one");
    }

    // Axis 0 of a (2, 3) matrix: each column is a distribution, which is a different
    // memory pattern from the last axis.
    Tensor columns = softmax(logits, 0);
    for (std::int64_t column = 0; column < 3; ++column) {
        std::vector<double> columnLogits(2);
        for (std::int64_t row = 0; row < 2; ++row) {
            columnLogits[static_cast<std::size_t>(row)] = logits.at({row, column});
        }
        std::vector<double> expected;
        referenceSoftmax(columnLogits, expected);
        requireNear(columns.at({0, column}), expected[0], 1e-6, "softmax along axis 0");
        requireNear(columns.at({1, column}), expected[1], 1e-6, "softmax along axis 0");
    }

    // Large logits: subtracting the maximum is what keeps exp finite.
    Tensor large = Tensor::fromData({3}, {1000.0f, 1001.0f, 999.0f});
    Tensor largeProbabilities = softmax(large, 0);
    std::vector<double> expected;
    referenceSoftmax({1000.0, 1001.0, 999.0}, expected);
    for (std::int64_t index = 0; index < 3; ++index) {
        requireNear(largeProbabilities.atLinear(index), expected[static_cast<std::size_t>(index)],
                    1e-6, "softmax of logits near 1000");
    }

    // logSoftmax: matches log(softmax), stays finite where softmax underflows, and
    // exponentiates back to a distribution.
    Tensor logProbabilities = logSoftmax(logits, 1);
    for (std::int64_t index = 0; index < 6; ++index) {
        requireNear(logProbabilities.atLinear(index), std::log(probabilities.atLinear(index)),
                    1e-5, "logSoftmax against log(softmax)");
    }
    Tensor separated = Tensor::fromData({2}, {0.0f, -1000.0f});
    Tensor separatedLog = logSoftmax(separated, 0);
    require(std::isfinite(separatedLog.atLinear(1)), "logSoftmax of -1000 is finite");
    requireNear(separatedLog.atLinear(1), -1000.0, 1e-3, "logSoftmax of -1000 is -1000");
    requireNear(std::exp(separatedLog.atLinear(0)) + std::exp(separatedLog.atLinear(1)), 1.0,
                1e-6, "exp(logSoftmax) sums to one");
    // ... where softmax itself would underflow to zero.
    require(softmax(separated, 0).atLinear(1) == 0.0f, "softmax underflows at -1000");

    expectThrow<std::out_of_range>([] { (void)softmax(Tensor::zeros({2, 2}), 2); },
                                   "softmax axis out of range");
    expectThrow<std::invalid_argument>([] { (void)logSoftmax(Tensor::zeros({0, 2}), 0); },
                                       "logSoftmax over an empty axis");
}

void testLayerNormForward()
{
    std::vector<float> input(8);
    for (std::size_t index = 0; index < input.size(); ++index) {
        input[index] = static_cast<float>(index) * 0.37f - 1.0f;
    }
    Tensor values = Tensor::fromData({2, 4}, input, true);
    Tensor gamma = Tensor::fromData({4}, {1.0f, 0.5f, 2.0f, -1.0f}, true);
    Tensor beta = Tensor::fromData({4}, {0.1f, -0.2f, 0.0f, 0.3f}, true);
    const float epsilon = 1e-5f;
    Tensor normalized = layerNorm(values, gamma, beta, epsilon);
    require(normalized.shape() == values.shape(), "layer norm keeps the shape");

    std::vector<double> doubleInput = toDouble(values);
    std::vector<double> reference;
    referenceLayerNorm(doubleInput, 4, toDouble(gamma), toDouble(beta),
                       static_cast<double>(epsilon), reference);
    for (std::int64_t index = 0; index < 8; ++index) {
        requireNear(normalized.atLinear(index), reference[static_cast<std::size_t>(index)], 2e-6,
                    "layer norm against the reference formula");
    }

    // Without affine parameters every row has mean 0 and variance 1 (biased).
    Tensor plain = layerNorm(values, epsilon);
    for (std::int64_t row = 0; row < 2; ++row) {
        double mean = 0.0;
        double variance = 0.0;
        for (std::int64_t column = 0; column < 4; ++column) {
            mean += plain.at({row, column});
        }
        mean /= 4.0;
        for (std::int64_t column = 0; column < 4; ++column) {
            variance += (plain.at({row, column}) - mean) * (plain.at({row, column}) - mean);
        }
        variance /= 4.0;
        requireNear(mean, 0.0, 1e-6, "layer norm output row mean is 0");
        requireNear(variance, 1.0, 2e-3, "layer norm output row variance is 1 (bias by eps)");
    }

    // A 3-D input normalises over the last axis only, so rows of a plane are separate.
    Tensor cube = Tensor::fromData({2, 2, 3},
                            {1.0f, 2.0f, 3.0f, -1.0f, 0.0f, 1.0f, 4.0f, 5.0f, 6.0f, 2.0f,
                             2.0f, 2.0f});
    Tensor cubeNormalized = layerNorm(cube, 1e-5f);
    require(cubeNormalized.shape() == Shape{2, 2, 3}, "layer norm keeps a 3-D shape");
    for (std::int64_t index = 0; index < 3; ++index) {
        // A constant row normalises to exactly zero: no NaN from a zero variance.
        requireNear(cubeNormalized.at({1, 1, index}), 0.0, 1e-6,
                    "a constant row normalises to zero");
    }

    expectThrow<std::invalid_argument>([&] {
        (void)layerNorm(values, Tensor::fromData({3}, {1.0f, 1.0f, 1.0f}), beta, epsilon);
    }, "gamma of the wrong size is rejected");
}

void testReductions()
{
    std::vector<float> values(12);
    for (std::size_t index = 0; index < values.size(); ++index) {
        values[index] = static_cast<float>(index) - 5.0f;
    }
    Tensor tensor = Tensor::fromData({2, 3, 2}, values, true);
    double total = 0.0;
    for (const float value : values) {
        total += value;
    }
    requireNear(sum(tensor).item(), total, 1e-5, "full sum");
    requireNear(mean(tensor).item(), total / 12.0, 1e-6, "full mean");
    require(sum(tensor).shape().empty(), "a full reduction is rank 0");

    Tensor axis0 = sum(tensor, 0);
    require(axis0.shape() == Shape{3, 2}, "sum over axis 0 removes it");
    for (std::int64_t row = 0; row < 3; ++row) {
        for (std::int64_t column = 0; column < 2; ++column) {
            const double expected = static_cast<double>(tensor.at({0, row, column})) +
                                    static_cast<double>(tensor.at({1, row, column}));
            requireNear(axis0.at({row, column}), expected, 1e-6, "sum over axis 0");
        }
    }

    Tensor kept = sum(tensor, 1, true);
    require(kept.shape() == Shape{2, 1, 2}, "keepDim leaves a 1 on the reduced axis");
    for (std::int64_t plane = 0; plane < 2; ++plane) {
        for (std::int64_t column = 0; column < 2; ++column) {
            double expected = 0.0;
            for (std::int64_t row = 0; row < 3; ++row) {
                expected += tensor.at({plane, row, column});
            }
            requireNear(kept.at({plane, 0, column}), expected, 1e-6, "sum with keepDim");
        }
    }

    Tensor middle = mean(tensor, {0, 2});
    require(middle.shape() == Shape{3}, "mean over two axes keeps the remaining axis");
    for (std::int64_t row = 0; row < 3; ++row) {
        double expected = 0.0;
        for (std::int64_t plane = 0; plane < 2; ++plane) {
            for (std::int64_t column = 0; column < 2; ++column) {
                expected += tensor.at({plane, row, column});
            }
        }
        requireNear(middle.atLinear(row), expected / 4.0, 1e-6, "mean over axes 0 and 2");
    }

    requireNear(sum(tensor, -1).at({1, 2}), tensor.at({1, 2, 0}) + tensor.at({1, 2, 1}), 1e-6,
                "a negative axis reduces the last axis");

    expectThrow<std::out_of_range>([] { (void)sum(Tensor::zeros({2, 2}), 2); },
                                   "reduction axis out of range");
    expectThrow<std::invalid_argument>([] { (void)sum(Tensor::zeros({2, 2}), {0, 0}); },
                                       "a duplicate axis is rejected");
    expectThrow<std::invalid_argument>([] { (void)mean(Tensor::zeros({0, 2}), 0); },
                                       "mean over zero elements is rejected");
}

void testConvForward()
{
    CounterRng rng(0xc0ffeeu);
    const std::int64_t batches = 1;
    const std::int64_t channels = 2;
    const std::int64_t height = 4;
    const std::int64_t width = 5;
    const std::int64_t outChannels = 3;
    const std::int64_t kernelHeight = 2;
    const std::int64_t kernelWidth = 3;
    Tensor input = Tensor::zeros({batches, channels, height, width}, true);
    Tensor weight = Tensor::zeros({outChannels, channels, kernelHeight, kernelWidth}, true);
    Tensor bias = Tensor::zeros({outChannels}, true);
    arcmesh::testkit::fillRandom(input, rng, -1.0f, 1.0f);
    arcmesh::testkit::fillRandom(weight, rng, -1.0f, 1.0f);
    arcmesh::testkit::fillRandom(bias, rng, -1.0f, 1.0f);

    struct Case {
        Conv2dOptions options;
        const char* name;
    };
    const Case cases[] = {{{1, 0, 1}, "stride 1, no padding"},
                          {{2, 1, 1}, "stride 2, padding 1"},
                          {{2, 1, 2}, "stride 2, padding 1, dilation 2"}};
    for (const Case& testCase : cases) {
        Tensor output = conv2d(input, weight, bias, testCase.options);
        const std::vector<double> reference =
            referenceConv(toDouble(input), toDouble(weight), toDouble(bias), batches, channels,
                          height, width, outChannels, kernelHeight, kernelWidth,
                          testCase.options);
        require(output.numel() == static_cast<std::int64_t>(reference.size()),
                "conv2d output size matches the reference");
        require(output.shape() ==
                    Shape{batches, outChannels,
                          arcmesh::nn::convOutputExtent(height, kernelHeight, testCase.options,
                                                        "test"),
                          arcmesh::nn::convOutputExtent(width, kernelWidth, testCase.options,
                                                        "test")},
                "conv2d output shape");
        for (std::int64_t index = 0; index < output.numel(); ++index) {
            requireNear(output.atLinear(index), reference[static_cast<std::size_t>(index)],
                        1e-5 * std::max(1.0, std::fabs(reference[static_cast<std::size_t>(index)])),
                        testCase.name);
        }
    }

    require(arcmesh::nn::convOutputExtent(4, 2, {2, 1, 2}, "test") == 2,
            "convOutputExtent with dilation: (4 + 2 - 2 * 1 - 1) / 2 + 1 = 2");
    require(arcmesh::nn::convOutputExtent(5, 3, {1, 0, 1}, "test") == 3,
            "convOutputExtent classic: 5 - 3 + 1 = 3");
    expectThrow<std::invalid_argument>([] {
        (void)arcmesh::nn::convOutputExtent(2, 5, {1, 0, 1}, "test");
    }, "a kernel larger than the input is rejected");
    expectThrow<std::invalid_argument>([&] {
        (void)conv2d(input, Tensor::zeros({3, 3, 2, 2}));
    }, "weight with the wrong input channel count is rejected");

    // im2col: (N, C * KH * KW, OH * OW) and the column matrix times the flattened
    // weight reproduces the convolution exactly (this is the T032 correlation path).
    Tensor columns = im2col(input, kernelHeight, kernelWidth, {2, 1, 2});
    const std::int64_t outHeight = arcmesh::nn::convOutputExtent(height, kernelHeight, {2, 1, 2}, "test");
    const std::int64_t outWidth = arcmesh::nn::convOutputExtent(width, kernelWidth, {2, 1, 2}, "test");
    require(columns.shape() ==
                Shape{batches, channels * kernelHeight * kernelWidth, outHeight * outWidth},
            "im2col shape");
    // One batch axis on both sides: matmul does not broadcast a batch axis, and a
    // silent broadcast here would hide exactly the shape mistake this checks.
    Tensor flatWeight =
        reshape(weight, {1, outChannels, channels * kernelHeight * kernelWidth});
    Tensor throughColumns = matmul(flatWeight, columns);
    Tensor direct = conv2d(input, weight, bias, {2, 1, 2});
    for (std::int64_t outChannel = 0; outChannel < outChannels; ++outChannel) {
        for (std::int64_t y = 0; y < outHeight; ++y) {
            for (std::int64_t x = 0; x < outWidth; ++x) {
                requireNear(throughColumns.at({0, outChannel, y * outWidth + x}) +
                                bias.atLinear(outChannel),
                            direct.at({0, outChannel, y, x}), 1e-5,
                            "im2col columns times weight equals conv2d");
            }
        }
    }
    // Zero padding really is zero: the first column of the padded window at the
    // top-left corner of the output is a padded row.
    for (std::int64_t k = 0; k < channels * kernelHeight * kernelWidth; ++k) {
        const std::int64_t ky = (k / kernelWidth) % kernelHeight;
        if (ky != 0) {
            continue; // ky == 0 is the only kernel row outside the input at y = 0
        }
        require(columns.at({0, k, 0}) == 0.0f, "padding leaves zero in the column matrix");
    }
}

// ---- the edges of the float range ----
//
// Measured on this machine, the two presets do not agree in the subnormal range:
// sigmoid(-100) is the subnormal 0x0000001b in Debug and exactly 0x00000000 in
// RelWithDebInfo, because the optimised build flushes denormals (FTZ/DAZ). Every
// assertion below is therefore "finite and inside the mathematically valid range",
// with thresholds in the normal range, and never a comparison against a denormal
// literal - the previous version of this suite used 1e-40f as a threshold and was
// the only thing that failed in the release build.
void testExtremeValues()
{
    const float largest = std::numeric_limits<float>::max();
    const float smallestNormal = std::numeric_limits<float>::min();

    // sigmoid and tanh: a result in [0, 1] and [-1, 1] for any finite input, and a
    // derivative that is a product of two bounded factors.
    Tensor inputs = Tensor::fromData({5}, {-largest, -100.0f, 0.0f, 100.0f, largest}, true);
    {
        Tensor values = sigmoid(inputs);
        for (std::int64_t index = 0; index < 5; ++index) {
            const float value = values.atLinear(index);
            require(std::isfinite(value) && value >= 0.0f && value <= 1.0f,
                    "sigmoid stays in [0, 1], got " + arcmesh::testkit::describe(value));
        }
        require(values.atLinear(0) == 0.0f, "sigmoid(-FLT_MAX) is exactly 0");
        require(values.atLinear(2) == 0.5f, "sigmoid(0) is exactly 0.5");
        require(values.atLinear(4) == 1.0f, "sigmoid(FLT_MAX) is exactly 1");
        require(values.atLinear(1) < 1e-30f,
                "sigmoid(-100) is below 1e-30, got " +
                    arcmesh::testkit::describe(values.atLinear(1)));
        requireNear(values.atLinear(3), 1.0, 1e-30, "sigmoid(100) is 1 to 1e-30");
    }
    {
        Tensor values = tanh(inputs);
        for (std::int64_t index = 0; index < 5; ++index) {
            const float value = values.atLinear(index);
            require(std::isfinite(value) && value >= -1.0f && value <= 1.0f,
                    "tanh stays in [-1, 1], got " + arcmesh::testkit::describe(value));
        }
        require(values.atLinear(0) == -1.0f && values.atLinear(4) == 1.0f,
                "tanh(+-FLT_MAX) is exactly +-1");
        require(values.atLinear(2) == 0.0f, "tanh(0) is exactly 0");
        requireNear(values.atLinear(1), std::tanh(-100.0), 1e-7, "tanh(-100)");
    }
    {
        // Gradients at the same inputs: sigmoid' = s(1-s) and tanh' = 1 - t^2 are both
        // bounded, so saturation cannot produce an inf gradient.
        inputs.zeroGrad();
        sum(add(sigmoid(inputs), tanh(inputs))).backward();
        for (std::int64_t index = 0; index < 5; ++index) {
            const float gradient = inputs.grad()[static_cast<std::size_t>(index)];
            require(std::isfinite(gradient), "sigmoid/tanh gradient is finite at " +
                                                 std::to_string(inputs.atLinear(index)) +
                                                 ", got " + arcmesh::testkit::describe(gradient));
            require(gradient >= 0.0f && gradient <= 2.0f,
                    "sigmoid' + tanh' stays in [0, 2], got " +
                        arcmesh::testkit::describe(gradient));
        }
        // At 0 the two analytic derivatives are 0.25 and 1.
        requireNear(inputs.grad()[2], 1.25, 1e-6, "sigmoid'(0) + tanh'(0) = 0.25 + 1");
        // At +-FLT_MAX both are saturated flat.
        require(inputs.grad()[0] == 0.0f && inputs.grad()[4] == 0.0f,
                "sigmoid' and tanh' are exactly 0 at +-FLT_MAX");
    }

    // softmax and logSoftmax on rows that span the whole float range.
    Tensor logits =
        Tensor::fromData({2, 3}, {-largest, 0.0f, largest, 100.0f, 0.0f, -100.0f}, true);
    {
        Tensor probabilities = softmax(logits, 1);
        for (std::int64_t row = 0; row < 2; ++row) {
            double total = 0.0;
            for (std::int64_t column = 0; column < 3; ++column) {
                const float value = probabilities.at({row, column});
                require(std::isfinite(value) && value >= 0.0f && value <= 1.0f,
                        "softmax stays in [0, 1], got " + arcmesh::testkit::describe(value));
                total += value;
            }
            requireNear(total, 1.0, 1e-6, "softmax row sums to 1 at the extremes");
        }
        require(probabilities.at({0, 2}) == 1.0f, "softmax gives 1 to the largest logit");
        require(probabilities.at({0, 0}) == 0.0f, "softmax gives 0 to -FLT_MAX");
    }
    {
        Tensor values = logSoftmax(logits, 1);
        for (std::int64_t row = 0; row < 2; ++row) {
            for (std::int64_t column = 0; column < 3; ++column) {
                const float value = values.at({row, column});
                require(std::isfinite(value) && value <= 0.0f,
                        "logSoftmax is finite and non-positive, got " +
                            arcmesh::testkit::describe(value));
            }
        }
        // Row 1 is {100, 0, -100}: the maximum satisfies logSoftmax = 0, and each
        // other logit keeps its gap to the maximum.
        requireNear(values.at({1, 0}), 0.0, 1e-6, "logSoftmax of the maximum is 0");
        requireNear(values.at({1, 1}), -100.0, 1e-4, "logSoftmax keeps the gap to the maximum");
        requireNear(values.at({1, 2}), -200.0, 1e-3, "logSoftmax keeps the gap to the maximum");
        requireNear(std::exp(static_cast<double>(values.at({0, 2}))), 1.0, 1e-6,
                    "exp(logSoftmax) is 1 for the largest logit");
    }
    {
        // Both softmax paths in one loss, so the fan-out is exercised at the edges.
        logits.zeroGrad();
        sum(add(softmax(logits, 1), logSoftmax(logits, 1))).backward();
        for (std::int64_t index = 0; index < 6; ++index) {
            const float gradient = logits.grad()[static_cast<std::size_t>(index)];
            require(std::isfinite(gradient),
                    "softmax/logSoftmax gradient is finite at " +
                        arcmesh::testkit::describe(logits.atLinear(index)) + ", got " +
                        arcmesh::testkit::describe(gradient));
        }
    }

    // layerNorm over rows that hold +-FLT_MAX, a constant extreme row, and 0.
    Tensor rows = Tensor::fromData({3, 4},
                                    {-largest, 0.0f, largest, 100.0f,
                                     100.0f, -100.0f, 0.0f, 50.0f,
                                     largest, largest, largest, largest},
                                    true);
    Tensor gamma = Tensor::fromData({4}, {1.0f, 2.0f, 0.5f, -1.0f}, true);
    Tensor beta = Tensor::fromData({4}, {0.25f, -0.5f, 0.0f, 1.0f}, true);
    const float epsilon = 1e-5f;
    Tensor normalized = layerNorm(rows, gamma, beta, epsilon);
    for (std::int64_t index = 0; index < 12; ++index) {
        const float value = normalized.atLinear(index);
        require(std::isfinite(value), "layerNorm output is finite at element " +
                                          std::to_string(index) + ", got " +
                                          arcmesh::testkit::describe(value));
    }
    {
        // Row 0 recomputed here in double, which is the precision the op uses.
        double total = 0.0;
        for (std::int64_t column = 0; column < 4; ++column) {
            total += static_cast<double>(rows.at({0, column}));
        }
        const double mean = total / 4.0;
        double squared = 0.0;
        for (std::int64_t column = 0; column < 4; ++column) {
            const double delta = static_cast<double>(rows.at({0, column})) - mean;
            squared += delta * delta;
        }
        const double inverse = 1.0 / std::sqrt(squared / 4.0 + static_cast<double>(epsilon));
        for (std::int64_t column = 0; column < 4; ++column) {
            const double expected =
                static_cast<double>(gamma.atLinear(column)) *
                    (static_cast<double>(rows.at({0, column})) - mean) * inverse +
                static_cast<double>(beta.atLinear(column));
            requireNear(normalized.at({0, column}), expected, 1e-5,
                        "layerNorm matches the double reference at +-FLT_MAX");
        }
        // A constant row has zero variance, so only epsilon keeps the root positive
        // and the normalised values are exactly zero.
        for (std::int64_t column = 0; column < 4; ++column) {
            requireNear(normalized.at({2, column}), beta.atLinear(column), 1e-6,
                        "a constant extreme row normalises to beta");
        }
    }
    {
        rows.zeroGrad();
        gamma.zeroGrad();
        beta.zeroGrad();
        sum(normalized).backward();
        for (std::int64_t index = 0; index < 12; ++index) {
            require(std::isfinite(rows.grad()[static_cast<std::size_t>(index)]),
                    "layerNorm input gradient is finite at element " + std::to_string(index) +
                        ", got " + arcmesh::testkit::describe(
                                       rows.grad()[static_cast<std::size_t>(index)]));
        }
        for (std::int64_t column = 0; column < 4; ++column) {
            require(std::isfinite(gamma.grad()[static_cast<std::size_t>(column)]),
                    "layerNorm gamma gradient is finite");
            require(std::isfinite(beta.grad()[static_cast<std::size_t>(column)]),
                    "layerNorm beta gradient is finite");
        }
    }

    // exp saturates at the largest finite float instead of overflowing to inf, and
    // its derivative is the same saturated function.
    Tensor shifts = Tensor::fromData({4}, {-100.0f, 0.0f, 88.0f, 100.0f}, true);
    {
        Tensor values = exp(shifts);
        for (std::int64_t index = 0; index < 4; ++index) {
            require(std::isfinite(values.atLinear(index)),
                    "exp is finite for any finite input, got " +
                        arcmesh::testkit::describe(values.atLinear(index)));
        }
        requireNear(values.atLinear(1), 1.0, 1e-7, "exp(0) is 1");
        require(values.atLinear(3) == largest, "exp(100) saturates at the largest finite float");
        require(values.atLinear(0) < 1e-30f, "exp(-100) underflows to below 1e-30, got " +
                                                 arcmesh::testkit::describe(values.atLinear(0)));
        shifts.zeroGrad();
        sum(values).backward();
        for (std::int64_t index = 0; index < 4; ++index) {
            require(std::isfinite(shifts.grad()[static_cast<std::size_t>(index)]),
                    "exp gradient is finite at the saturation point, got " +
                        arcmesh::testkit::describe(shifts.grad()[static_cast<std::size_t>(index)]));
        }
        require(shifts.grad()[3] == largest,
                "the saturated exp derivative is the saturated value");
    }

    // log refuses a non-positive argument instead of returning -inf or NaN, and stays
    // finite just inside the range.
    expectThrow<std::domain_error>([] { (void)log(Tensor::fromData({1}, {0.0f})); },
                                    "log(0) is refused");
    expectThrow<std::domain_error>([] { (void)log(Tensor::fromData({1}, {-1.0f})); },
                                    "log of a negative value is refused");
    requireNear(log(Tensor::fromData({1}, {smallestNormal})).atLinear(0),
                std::log(static_cast<double>(smallestNormal)), 1e-4,
                "log of the smallest normal float is finite");

    // Division by exact zero is refused; a tiny non-zero divisor is a product
    // overflow, which the optimizer catches.
    expectThrow<std::domain_error>([] {
        (void)div(Tensor::fromData({1}, {1.0f}), Tensor::fromData({1}, {0.0f}));
    }, "division by zero is refused");
    expectThrow<std::domain_error>([] {
        (void)div(Tensor::zeros({2, 2}), Tensor::fromData({1, 2}, {1.0f, 0.0f}));
    }, "a zero inside a broadcast divisor is refused");
}

void testErrorPaths()
{
    // Non-finite input: caught at the op that received it, naming the op.
    Tensor notANumber = Tensor::fromData({2}, {1.0f, std::nanf("")});
    expectThrow<std::domain_error>([&] { (void)add(notANumber, notANumber); },
                                   "NaN into add is rejected");
    expectThrow<std::domain_error>([&] { (void)exp(notANumber); }, "NaN into exp is rejected");
    expectThrow<std::domain_error>([&] { (void)matmul(notANumber, notANumber); },
                                   "NaN into matmul is rejected");
    expectThrow<std::domain_error>([&] { (void)softmax(notANumber, 0); },
                                   "NaN into softmax is rejected");
    expectThrow<std::domain_error>([&] { (void)layerNorm(notANumber, 1e-5f); },
                                   "NaN into layerNorm is rejected");
    expectThrow<std::domain_error>([&] { (void)sum(notANumber); }, "NaN into sum is rejected");
    Tensor infinite = Tensor::fromData({1}, {std::numeric_limits<float>::infinity()});
    expectThrow<std::domain_error>([&] { (void)mul(infinite, 2.0f); },
                                   "inf into mul is rejected");
    Tensor image = Tensor::zeros({1, 1, 3, 3});
    Tensor filter = Tensor::zeros({1, 1, 2, 2});
    Tensor withNaN = Tensor::fromData({1, 1, 3, 3},
                                      {0.0f, 0.0f, 0.0f, 0.0f, std::nanf(""), 0.0f, 0.0f, 0.0f,
                                       0.0f});
    expectThrow<std::domain_error>([&] { (void)conv2d(withNaN, filter); },
                                   "NaN into conv2d is rejected");
    expectThrow<std::domain_error>([&] { (void)im2col(withNaN, 2, 2); },
                                   "NaN into im2col is rejected");

    // Shapes.
    expectThrow<std::invalid_argument>([] { (void)Tensor::fromData({2, 2}, {1.0f, 2.0f}); },
                                       "fromData with the wrong element count");
    expectThrow<std::invalid_argument>([] { (void)reshape(Tensor::zeros({6}), {4}); },
                                       "reshape cannot change the element count");
    expectThrow<std::invalid_argument>([] { (void)reshape(Tensor::zeros({6}), {-1}); },
                                       "a negative axis is rejected");
    expectThrow<std::out_of_range>([] {
        (void)slice(Tensor::zeros({3, 4}), 1, 2, 3);
    }, "a slice past the end is rejected");
    expectThrow<std::out_of_range>([] { (void)slice(Tensor::zeros({3, 4}), 2, 0, 1); },
                                   "a slice axis out of range is rejected");
    expectThrow<std::out_of_range>([] { (void)Tensor::zeros({2, 2}).at({0}); },
                                   "at() with too few indices");
    expectThrow<std::out_of_range>([] { (void)Tensor::zeros({2, 2}).at({0, 2}); },
                                   "at() out of bounds");

    // Graph misuse.
    expectThrow<std::invalid_argument>([] { Tensor::zeros({2}).backward(); },
                                       "backward needs a one-element output");
    expectThrow<std::logic_error>([] { (void)Tensor::zeros({2}).grad(); },
                                  "grad() without a gradient");
    expectThrow<std::invalid_argument>([] { Tensor::zeros({2}, true).accumulateGrad({1.0f}); },
                                       "accumulateGrad with the wrong size");
    Tensor leaf = Tensor::zeros({2}, true);
    Tensor result = mul(leaf, 2.0f);
    expectThrow<std::logic_error>([&] { result.atMutableLinear(0) = 1.0f; },
                                  "an op result refuses writes");
    expectThrow<std::logic_error>([&] { (void)result.data(); }, "an op result refuses data()");
}

void testDeterminism()
{
    // Same input, same graph, bit-for-bit identical output and gradient. The ops use
    // one fixed loop order and never accumulate over a hash container, so this is a
    // property of the implementation rather than luck.
    CounterRng rng(0x1d0e7a11u);
    Tensor left = Tensor::zeros({2, 2, 3}, true);
    Tensor right = Tensor::zeros({2, 3, 4}, true);
    Tensor filters = Tensor::zeros({3, 2, 2, 2}, true);
    Tensor image = Tensor::zeros({2, 2, 4, 4}, true);
    arcmesh::testkit::fillRandom(left, rng, -1.0f, 1.0f);
    arcmesh::testkit::fillRandom(right, rng, -1.0f, 1.0f);
    arcmesh::testkit::fillRandom(filters, rng, -1.0f, 1.0f);
    arcmesh::testkit::fillRandom(image, rng, -1.0f, 1.0f);

    const auto chain = [&] {
        Tensor product = matmul(left, right);
        Tensor pooled = sum(product, 2);
        Tensor convolved = conv2d(image, filters);
        Tensor flattened = reshape(convolved, {2, 27});
        Tensor joined = matmul(pooled, flattened);
        Tensor probabilities = softmax(joined, 1);
        Tensor normalized = layerNorm(probabilities, 1e-5f);
        return sum(tanh(transpose(normalized, 0, 1)));
    };
    left.zeroGrad();
    right.zeroGrad();
    filters.zeroGrad();
    image.zeroGrad();
    Tensor first = chain();
    first.backward();
    const std::vector<float> firstGrad = left.grad();
    const std::vector<float> firstFilterGrad = filters.grad();
    const float firstValue = first.item();

    left.zeroGrad();
    right.zeroGrad();
    filters.zeroGrad();
    image.zeroGrad();
    Tensor second = chain();
    second.backward();
    const std::vector<float> secondGrad = left.grad();
    const std::vector<float> secondFilterGrad = filters.grad();
    const float secondValue = second.item();

    require(std::memcmp(&firstValue, &secondValue, sizeof(float)) == 0,
            "the same graph evaluates to the same bits");
    require(firstGrad.size() == secondGrad.size() &&
                std::memcmp(firstGrad.data(), secondGrad.data(), firstGrad.size() * sizeof(float)) == 0,
            "the same graph backpropagates to the same bits");
    require(std::memcmp(firstFilterGrad.data(), secondFilterGrad.data(),
                        firstFilterGrad.size() * sizeof(float)) == 0,
            "a conv weight gradient is reproducible bit for bit");

    // Two identical training-free handles share the graph, as documented: they are the
    // same node, so neither is a copy of the values.
    Tensor copy = left;
    require(copy.node() == left.node(), "copying a Tensor shares the node");
    Tensor detached = left.detach();
    require(detached.node() != left.node(), "detach gives a separate node");
    require(!detached.requiresGrad(), "detach drops the gradient");
    require(detached.atLinear(0) == left.atLinear(0), "detach copies the values");
}

} // namespace

int main()
{
    try {
        arcmesh::testkit::reportAssertionsToStderr();
        std::cout << "T030 tensor and autograd tests" << std::endl;
        const auto run = [](const char* name, void (*action)()) {
            action();
            std::cout << "PASS " << name << std::endl;
        };
        run("layout and element access", testLayoutAndAccess);
        run("views", testViews);
        run("broadcasting", testBroadcastForward);
        run("matmul against triple loops", testMatmulAgainstLoops);
        run("unary forward", testUnaryForward);
        run("extreme values and their gradients", testExtremeValues);
        run("softmax and logSoftmax", testSoftmaxForward);
        run("layer norm", testLayerNormForward);
        run("reductions", testReductions);
        run("conv2d and im2col", testConvForward);
        run("error paths", testErrorPaths);
        run("determinism", testDeterminism);
        arcmesh::testkit::runGradientCheckTests();
        arcmesh::testkit::runOptimizerTests();
        arcmesh::testkit::runTrainingTests();
        arcmesh::testkit::runWarpTests();
        arcmesh::testkit::runStereoCostTests();
        arcmesh::testkit::runStereoRefinerTests();
        arcmesh::testkit::runStereoEvidenceTests();
        arcmesh::testkit::runHashGridTests();
        arcmesh::testkit::runHashSdfTests();
        std::cout << "All T030 tests passed." << std::endl;
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Tensor test failed: " << error.what() << std::endl;
        return 1;
    }
}
