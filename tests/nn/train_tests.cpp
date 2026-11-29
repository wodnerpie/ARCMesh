#include "nn/harness.h"
#include "nn/optim.h"
#include "nn/ops.h"
#include "nn/tensor.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

using arcmesh::nn::AdamW;
using arcmesh::nn::AdamWOptions;
using arcmesh::nn::Shape;
using arcmesh::nn::Tensor;
using arcmesh::testkit::CounterRng;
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
}

} // namespace arcmesh::testkit
