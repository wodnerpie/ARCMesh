#include "nn/harness.h"
#include "nn/descriptor.h"
#include "nn/optim.h"
#include "nn/ops.h"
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
#include <utility>
#include <vector>

namespace {

using arcmesh::nn::AdamW;
using arcmesh::nn::AdamWOptions;
using arcmesh::nn::RgbPatchEncoder;
using arcmesh::nn::Shape;
using arcmesh::nn::Tensor;
using arcmesh::testkit::CounterRng;
using arcmesh::testkit::expectThrow;
using arcmesh::testkit::require;
using arcmesh::testkit::requireNear;

using namespace arcmesh::nn;

// One linear layer: y = x W + b, initialised Xavier-uniform from the counter RNG so
// the whole run is reproducible from one seed.
struct Layer {
    Tensor weight;
    Tensor bias;
};

[[nodiscard]] Layer makeLayer(std::int64_t inputs, std::int64_t outputs, CounterRng& rng)
{
    Layer layer;
    layer.weight = Tensor::zeros({inputs, outputs}, true);
    layer.bias = Tensor::zeros({outputs}, true);
    const auto limit = static_cast<float>(std::sqrt(6.0 / static_cast<double>(inputs + outputs)));
    float* values = layer.weight.data();
    for (std::int64_t index = 0; index < layer.weight.numel(); ++index) {
        values[index] = rng.uniform(-limit, limit);
    }
    return layer;
}

[[nodiscard]] Tensor apply(const Layer& layer, const Tensor& input)
{
    return add(matmul(input, layer.weight), layer.bias);
}

// Small two-hidden-layer MLP, tanh activations, linear output. Enough capacity for
// the two targets below and small enough that a training step costs microseconds.
struct Mlp {
    Layer first;
    Layer second;
    Layer output;

    [[nodiscard]] Tensor forward(const Tensor& input) const
    {
        const Tensor hidden1 = tanh(apply(first, input));
        const Tensor hidden2 = tanh(apply(second, hidden1));
        return apply(output, hidden2);
    }

    [[nodiscard]] std::vector<Tensor*> parameters()
    {
        return {&first.weight, &first.bias, &second.weight, &second.bias, &output.weight,
                &output.bias};
    }
};

[[nodiscard]] Mlp makeMlp(std::int64_t inputs, std::int64_t width, std::int64_t outputs,
                          CounterRng& rng)
{
    Mlp network;
    network.first = makeLayer(inputs, width, rng);
    network.second = makeLayer(width, width, rng);
    network.output = makeLayer(width, outputs, rng);
    return network;
}

// ---- regression on a smooth 1-D function ----
//
// The point is that forward, backward and AdamW together reduce a real loss on a
// function a small MLP can represent, not that the fit is good. Thresholds are
// stated in the test output next to the measured loss.
constexpr int kRegressionSteps = 1500;
constexpr int kRegressionPoints = 48;
constexpr float kRegressionThreshold = 1e-3f;

[[nodiscard]] float trainRegression(bool printCurve)
{
    CounterRng rng(0x4d1f1e7u);
    std::vector<float> inputValues(static_cast<std::size_t>(kRegressionPoints));
    std::vector<float> targetValues(static_cast<std::size_t>(kRegressionPoints));
    for (int index = 0; index < kRegressionPoints; ++index) {
        const auto x = static_cast<float>(-1.0 + 2.0 * static_cast<double>(index) /
                                                    static_cast<double>(kRegressionPoints - 1));
        inputValues[static_cast<std::size_t>(index)] = x;
        targetValues[static_cast<std::size_t>(index)] =
            0.5f * static_cast<float>(std::sin(3.0 * static_cast<double>(x)));
    }
    const Tensor input =
        Tensor::fromData({kRegressionPoints, 1}, std::move(inputValues));
    const Tensor target =
        Tensor::fromData({kRegressionPoints, 1}, std::move(targetValues));

    Mlp network = makeMlp(1, 16, 1, rng);
    AdamWOptions options;
    options.learningRate = 5e-3f;
    options.weightDecay = 0.0f;
    AdamW optimizer(options);

    float loss = 0.0f;
    for (int step = 0; step <= kRegressionSteps; ++step) {
        if (step == kRegressionSteps) {
            break;
        }
        std::vector<Tensor*> parameters = network.parameters();
        zeroGrad(parameters);
        Tensor prediction = network.forward(input);
        Tensor residual = sub(prediction, target);
        Tensor objective = mean(mul(residual, residual));
        objective.backward();
        loss = objective.item();
        optimizer.step(parameters);
        if (printCurve && (step % 100 == 0 || step == kRegressionSteps - 1)) {
            std::cout << "      regression step " << step << " loss " << loss << '\n';
        }
    }
    if (printCurve) {
        std::cout << "      regression final loss " << loss << " (threshold "
                  << kRegressionThreshold << ", " << kRegressionSteps << " steps, AdamW lr "
                  << options.learningRate << ")\n";
    }
    return loss;
}

void testMlpRegression()
{
    const float loss = trainRegression(true);
    require(loss < kRegressionThreshold, "the MLP must fit the smooth 1-D function");
    // Same seed, same run: the loss is reproducible bit for bit, which is what makes
    // the loss curve above a measurement rather than a sample.
    const float repeated = trainRegression(false);
    require(loss == repeated, "the training regression is reproducible bit for bit");
}

// ---- classification: inside or outside a circle ----
//
// Two classes separated by a curve a linear model cannot express, so the run has to
// use both hidden layers. Labels come from the analytic boundary, not from a model.
constexpr int kClassificationSteps = 400;
constexpr int kClassificationPoints = 64;
constexpr float kClassificationLossThreshold = 0.02f;

struct ClassificationResult {
    float loss = 0.0f;
    int correct = 0;
};

[[nodiscard]] ClassificationResult trainClassification(bool printCurve)
{
    CounterRng rng(0x9c1a55u);
    std::vector<float> inputs;
    inputs.reserve(static_cast<std::size_t>(kClassificationPoints) * 2);
    std::vector<float> labels;
    labels.reserve(static_cast<std::size_t>(kClassificationPoints) * 2);
    int positives = 0;
    for (int index = 0; index < kClassificationPoints; ++index) {
        const float x = rng.uniform(-1.0f, 1.0f);
        const float y = rng.uniform(-1.0f, 1.0f);
        const bool inside = x * x + y * y < 0.36f;
        positives += inside ? 1 : 0;
        inputs.push_back(x);
        inputs.push_back(y);
        labels.push_back(inside ? 0.0f : 1.0f);
        labels.push_back(inside ? 1.0f : 0.0f);
    }
    require(positives > 8 && positives < kClassificationPoints - 8,
            "the sample must contain both classes");

    const Tensor input =
        Tensor::fromData({kClassificationPoints, 2}, std::move(inputs));
    const Tensor oneHot =
        Tensor::fromData({kClassificationPoints, 2}, std::move(labels));

    Mlp network = makeMlp(2, 16, 2, rng);
    AdamWOptions options;
    options.learningRate = 5e-3f;
    options.weightDecay = 0.0f;
    AdamW optimizer(options);

    ClassificationResult result;
    for (int step = 0; step < kClassificationSteps; ++step) {
        std::vector<Tensor*> parameters = network.parameters();
        zeroGrad(parameters);
        Tensor logits = network.forward(input);
        // Cross entropy from the stable log-softmax: -mean(sum(oneHot * logSoftmax)).
        Tensor logProbabilities = logSoftmax(logits, 1);
        Tensor objective =
            mul(sum(mul(logProbabilities, oneHot)), -1.0f / static_cast<float>(kClassificationPoints));
        objective.backward();
        result.loss = objective.item();
        optimizer.step(parameters);
        if (printCurve && (step % 50 == 0 || step == kClassificationSteps - 1)) {
            std::cout << "      classification step " << step << " loss " << result.loss << '\n';
        }
    }

    const Tensor logits = network.forward(input);
    result.correct = 0;
    for (int row = 0; row < kClassificationPoints; ++row) {
        const bool predicted = logits.at({row, 1}) > logits.at({row, 0});
        const bool expected = oneHot.at({row, 1}) > 0.5f;
        result.correct += predicted == expected ? 1 : 0;
    }
    if (printCurve) {
        std::cout << "      classification final loss " << result.loss << " (threshold "
                  << kClassificationLossThreshold << "), accuracy "
                  << static_cast<double>(result.correct) / kClassificationPoints << " over "
                  << kClassificationPoints << " points, " << kClassificationSteps
                  << " steps, AdamW lr " << options.learningRate << '\n';
    }
    return result;
}

void testClassification()
{
    const ClassificationResult result = trainClassification(true);
    require(result.loss < kClassificationLossThreshold,
            "the classifier must fit the two-class sample");
    require(result.correct == kClassificationPoints,
            "every training point must be classified correctly after the run");
    const ClassificationResult repeated = trainClassification(false);
    require(result.loss == repeated.loss && result.correct == repeated.correct,
            "the classification run is reproducible bit for bit");
}

// ---- gradients reach every parameter through a real loss ----
//
// A global-norm style check: after one backward pass of the regression loss, every
// parameter of the network has a non-zero, finite gradient. A silently detached
// branch (the failure mode the docs warn about) shows up as a parameter with an
// exactly zero gradient here.
void testEveryParameterReceivesGradient()
{
    CounterRng rng(0x6d1a7u);
    std::vector<float> inputs(8);
    std::vector<float> targets(8);
    for (int index = 0; index < 8; ++index) {
        const float x = -1.0f + 0.25f * static_cast<float>(index);
        inputs[static_cast<std::size_t>(index)] = x;
        targets[static_cast<std::size_t>(index)] = x * x - 0.5f;
    }
    const Tensor input = Tensor::fromData({8, 1}, std::move(inputs));
    const Tensor target = Tensor::fromData({8, 1}, std::move(targets));
    Mlp network = makeMlp(1, 8, 1, rng);
    std::vector<Tensor*> parameters = network.parameters();
    zeroGrad(parameters);
    const Tensor residual = sub(network.forward(input), target);
    mean(mul(residual, residual)).backward();
    double totalSquared = 0.0;
    for (Tensor* parameter : parameters) {
        require(parameter->hasGrad(), "every parameter receives a gradient");
        double squared = 0.0;
        for (const float value : parameter->grad()) {
            require(std::isfinite(value), "every gradient element is finite");
            squared += static_cast<double>(value) * static_cast<double>(value);
        }
        require(squared > 0.0, "every parameter gradient is non-zero");
        totalSquared += squared;
    }
    require(std::isfinite(totalSquared), "the global gradient norm is finite");
}

// ---- T031 descriptor: the CPU numerical reference ----
//
// Give each track a different patch, and shift the pattern between views.
[[nodiscard]] Tensor patchFixture(std::int64_t batches, std::int64_t extent, float phase)
{
    std::vector<float> values(static_cast<std::size_t>(batches * 3 * extent * extent), 0.0f);
    for (std::int64_t batch = 0; batch < batches; ++batch) {
        for (std::int64_t channel = 0; channel < 3; ++channel) {
            for (std::int64_t y = 0; y < extent; ++y) {
                for (std::int64_t x = 0; x < extent; ++x) {
                    const auto index = static_cast<std::size_t>(
                        ((batch * 3 + channel) * extent + y) * extent + x);
                    const double value =
                        0.5 + 0.35 * std::sin(0.9 * static_cast<double>(x) +
                                              0.6 * static_cast<double>(y) +
                                              static_cast<double>(phase) +
                                              0.4 * static_cast<double>(channel) +
                                              0.75 * static_cast<double>(batch));
                    values[index] = static_cast<float>(value);
                }
            }
        }
    }
    return Tensor::fromData({batches, 3, extent, extent}, std::move(values));
}

void testDescriptorKnownLoss()
{
    const Tensor identity = Tensor::fromData({2, 2}, {1.0f, 0.0f, 0.0f, 1.0f});
    for (const float temperature : {0.1f, 0.5f, 1.0f, 2.0f}) {
        const Tensor loss = symmetricInfoNce(identity, identity, temperature);
        require(loss.numel() == 1, "the InfoNCE loss is a one-element tensor");
        const double expected = std::log1p(std::exp(-1.0 / static_cast<double>(temperature)));
        requireNear(static_cast<double>(loss.item()), expected, 1e-6,
                    "the 2x2 unit-basis loss is log1p(exp(-1 / temperature))");
    }
    // The off-diagonal scores differ, so the row and column losses differ.
    const Tensor second = Tensor::fromData({2, 2}, {1.0f, 0.0f, 0.6f, 0.8f});
    const auto penalty = [](double margin) { return std::log1p(std::exp(-margin)); };
    const double expected = (penalty(0.4) + penalty(0.8) + penalty(1.0) + penalty(0.2)) / 4.0;
    requireNear(symmetricInfoNce(identity, second, 1.0f).item(), expected, 1e-6,
                "InfoNCE averages both directions on asymmetric scores");
}

void testDescriptorShapesAndGradientFlow()
{
    RgbPatchEncoder encoder(0x51d3u);
    const auto parameters = encoder.parameters();
    require(parameters.size() == 4, "the encoder exposes four trainable tensors");
    require(parameters[0]->shape() == Shape{8, 3, 3, 3} && parameters[1]->shape() == Shape{8} &&
                parameters[2]->shape() == Shape{16, 8, 3, 3} && parameters[3]->shape() == Shape{16},
            "encoder parameter order and shapes");
    for (const Tensor* bias : {parameters[1], parameters[3]}) {
        for (std::int64_t index = 0; index < bias->numel(); ++index) {
            require(bias->atLinear(index) == 0.0f, "both biases start at exactly zero");
        }
    }

    const Tensor patches = patchFixture(3, 5, 0.3f);
    const Tensor descriptors = encoder.encode(patches);
    require(descriptors.shape() == Shape{3, RgbPatchEncoder::kDescriptorWidth},
            "encode returns (N, 16)");
    double minimumNorm = std::numeric_limits<double>::infinity();
    for (std::int64_t row = 0; row < descriptors.size(0); ++row) {
        double energy = 0.0;
        for (std::int64_t column = 0; column < descriptors.size(1); ++column) {
            const double value = static_cast<double>(descriptors.at({row, column}));
            require(std::isfinite(value), "every descriptor element is finite");
            energy += value * value;
        }
        const double norm = std::sqrt(energy);
        minimumNorm = std::min(minimumNorm, norm);
        requireNear(norm, 1.0, 1e-4, "every descriptor row has unit L2 norm");
    }
    std::cout << "      descriptor row norm: min " << minimumNorm << " over "
              << descriptors.size(0) << " rows\n";

    // An all-zero patch is the case the epsilon exists for: zero descriptor, no NaN.
    const Tensor degenerate = encoder.encode(Tensor::zeros({1, 3, 2, 2}));
    for (std::int64_t index = 0; index < degenerate.numel(); ++index) {
        require(degenerate.atLinear(index) == 0.0f,
                "an all-zero patch gives an exactly zero descriptor, not a NaN");
    }

    const Tensor reproduced = RgbPatchEncoder(0x51d3u).encode(patches);
    for (std::int64_t index = 0; index < descriptors.numel(); ++index) {
        require(descriptors.atLinear(index) == reproduced.atLinear(index),
                "the same seed reproduces the descriptor bit for bit");
    }
    const Tensor second = encoder.encode(patchFixture(3, 5, 1.7f));
    symmetricInfoNce(descriptors, second, 0.2f).backward();
    for (const Tensor* parameter : parameters) {
        require(parameter->hasGrad(), "every encoder parameter receives a gradient");
        require(parameter->grad().size() == static_cast<std::size_t>(parameter->numel()),
                "every gradient buffer has the parameter's shape");
        double squared = 0.0;
        for (const float value : parameter->grad()) {
            require(std::isfinite(value), "every encoder gradient element is finite");
            squared += static_cast<double>(value) * static_cast<double>(value);
        }
        require(squared > 0.0, "every encoder parameter gradient is non-zero");
    }
}

void testDescriptorGradientCheck()
{
    RgbPatchEncoder encoder(0x2b17u);
    const Tensor first = patchFixture(3, 4, 0.0f);
    const Tensor second = patchFixture(3, 4, 1.3f);
    const auto build = [&] {
        return symmetricInfoNce(encoder.encode(first), encoder.encode(second), 0.1f);
    };

    build().backward();
    constexpr float step = 5e-3f;
    double maxRelative = 0.0;
    for (Tensor* parameter : encoder.parameters()) {
        // Check the strongest derivative in each block so the difference is resolvable.
        const auto& gradient = parameter->grad();
        const auto best = std::max_element(gradient.begin(), gradient.end(), [](float a, float b) {
            return std::fabs(a) < std::fabs(b);
        });
        const double analytic = *best;
        require(std::fabs(analytic) > 1e-3,
                 "the selected component carries a gradient the difference can resolve");
        float& weight = parameter->atMutableLinear(best - gradient.begin());
        const float original = weight;
        weight = original + step;
        const double plus = build().item();
        weight = original - step;
        const double minus = build().item();
        weight = original;
        const double numeric = (plus - minus) / (2.0 * step);
        const double error = std::fabs(analytic - numeric) / (std::fabs(analytic) + std::fabs(numeric));
        require(error <= 5e-2, "the analytic descriptor gradient matches central differences");
        maxRelative = std::max(maxRelative, error);
    }
    std::cout << "      descriptor selected gradient: max relative error " << maxRelative << '\n';
}

void testDescriptorRejection()
{
    RgbPatchEncoder encoder(0x1f27u);
    // encode() and symmetricInfoNce() are nodiscard and the calls below must throw, so the
    // discarded result is named rather than left implicit.
    expectThrow<std::invalid_argument>(
        [&encoder] { static_cast<void>(encoder.encode(Tensor::zeros({3, 4, 4}))); },
        "encode rejects a rank-3 input");
    expectThrow<std::invalid_argument>(
        [&encoder] { static_cast<void>(encoder.encode(Tensor::zeros({1, 1, 4, 4}))); },
        "encode rejects a non-RGB channel count");
    expectThrow<std::invalid_argument>(
        [&encoder] { static_cast<void>(encoder.encode(Tensor::zeros({1, 3, 0, 4}))); },
        "encode rejects a zero patch height");
    expectThrow<std::invalid_argument>(
        [&encoder] { static_cast<void>(encoder.encode(Tensor::zeros({0, 3, 4, 4}))); },
        "encode rejects an empty batch");
    expectThrow<std::domain_error>(
        [&encoder] {
            static_cast<void>(
                encoder.encode(Tensor::full({1, 3, 2, 2}, std::numeric_limits<float>::infinity())));
        },
        "the T030 ops refuse a non-finite patch");

    const Tensor pair = Tensor::zeros({2, 4});
    expectThrow<std::invalid_argument>(
        [] {
            static_cast<void>(symmetricInfoNce(Tensor::zeros({2, 4}), Tensor::zeros({3, 4}), 0.5f));
        },
        "InfoNCE rejects mismatched pair counts");
    expectThrow<std::invalid_argument>(
        [] {
            static_cast<void>(symmetricInfoNce(Tensor::zeros({2, 4}), Tensor::zeros({2, 5}), 0.5f));
        },
        "InfoNCE rejects mismatched descriptor widths");
    expectThrow<std::invalid_argument>(
        [&pair] { static_cast<void>(symmetricInfoNce(Tensor::zeros({2}), pair, 0.5f)); },
        "InfoNCE rejects a rank-1 descriptor");
    expectThrow<std::invalid_argument>(
        [] {
            static_cast<void>(symmetricInfoNce(Tensor::zeros({1, 4}), Tensor::zeros({1, 4}), 0.5f));
        },
        "InfoNCE rejects a single pair, where no negative exists");
    expectThrow<std::invalid_argument>(
        [] {
            static_cast<void>(symmetricInfoNce(Tensor::zeros({2, 0}), Tensor::zeros({2, 0}), 0.5f));
        },
        "InfoNCE rejects an empty descriptor");
    for (const float temperature : {0.0f, -0.0f, -0.25f, -1.0f}) {
        expectThrow<std::invalid_argument>(
            [&pair, temperature] {
                static_cast<void>(symmetricInfoNce(pair, pair, temperature));
            },
            "InfoNCE rejects a non-positive temperature");
    }
    expectThrow<std::invalid_argument>(
        [&pair] {
            static_cast<void>(
                symmetricInfoNce(pair, pair, std::numeric_limits<float>::infinity()));
        },
        "InfoNCE rejects an infinite temperature");
    expectThrow<std::invalid_argument>(
        [&pair] {
            static_cast<void>(
                symmetricInfoNce(pair, pair, std::numeric_limits<float>::quiet_NaN()));
        },
        "InfoNCE rejects a NaN temperature");
}

} // namespace

namespace arcmesh::testkit {

void runTrainingTests()
{
    testEveryParameterReceivesGradient();
    std::cout << "PASS every parameter receives a non-zero finite gradient\n";
    testMlpRegression();
    std::cout << "PASS MLP regression on a smooth 1-D function\n";
    testClassification();
    std::cout << "PASS two-class classification\n";
    testDescriptorKnownLoss();
    std::cout << "PASS symmetric descriptor InfoNCE matches closed-form values\n";
    testDescriptorShapesAndGradientFlow();
    std::cout << "PASS descriptor shape, unit row norm, seed and gradient flow through both "
                 "convolutions\n";
    testDescriptorGradientCheck();
    std::cout << "PASS descriptor gradient check on selected components\n";
    testDescriptorRejection();
    std::cout << "PASS descriptor rejects invalid shapes and temperatures\n";
}

} // namespace arcmesh::testkit
