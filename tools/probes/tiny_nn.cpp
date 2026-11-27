#include "gpu/runtime.h"

#include <SwiftNetMLP.h>
#include <encoding.h>
#include <grid.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>
#include <span>
#include <string_view>

namespace {

using Half = sycl::half;
constexpr int width = 16;
constexpr int batch = 32;
constexpr int hiddenLayers = 1;

template<class T>
std::vector<T> values(std::size_t count, int salt, float scale)
{
    std::vector<T> result(count);
    for (std::size_t i = 0; i < count; ++i) {
        result[i] = static_cast<T>((static_cast<int>((i * 13 + i / 5 + salt) % 17) - 8) * scale);
    }
    return result;
}

void check(std::string_view name, double actual, double expected, double tolerance)
{
    const double error = std::abs(actual - expected);
    std::cout << name << ": actual=" << actual << " expected=" << expected
              << " abs_error=" << error << '\n';
    if (!std::isfinite(actual) || error > tolerance) {
        throw std::runtime_error(std::string(name) + " disagrees with reference.");
    }
}

template<class T>
std::vector<double> toDouble(std::span<const T> input)
{
    return {input.begin(), input.end()};
}

double dot(std::span<const double> a, std::span<const double> b)
{
    return std::inner_product(a.begin(), a.end(), b.begin(), 0.0);
}

std::vector<double> mlpReference(std::span<const double> x, std::span<const double> w)
{
    std::vector<double> hidden(batch * width), output(hidden.size());
    for (int row = 0; row < batch; ++row) {
        for (int col = 0; col < width; ++col) {
            for (int k = 0; k < width; ++k) {
                hidden[row * width + col] += x[row * width + k] * w[k * width + col];
            }
        }
        for (int col = 0; col < width; ++col) {
            for (int k = 0; k < width; ++k) {
                output[row * width + col] += hidden[row * width + k] * w[width * width + k * width + col];
            }
        }
    }
    return output;
}

template<class Loss>
double finiteDifference(std::vector<double> base, std::span<const double> direction, Loss loss)
{
    constexpr double step = 1e-4;
    auto minus = base;
    for (std::size_t i = 0; i < base.size(); ++i) {
        base[i] += step * direction[i];
        minus[i] -= step * direction[i];
    }
    return (loss(base) - loss(minus)) / (2 * step);
}

void auditMlp(sycl::queue& queue)
{
    using Model = SwiftNetMLP<Half, width>;
    Model model(queue, width, width, hiddenLayers, Activation::None, Activation::None);
    DeviceMatrix<Half> x(batch, width, queue), dy(batch, width, queue), dx(batch, width, queue);
    DeviceMatrices<Half> forward(hiddenLayers + 2, batch, width, batch, width, batch, width, queue);
    DeviceMatrices<Half> backward(hiddenLayers + 1, batch, width, batch, width, batch, width, queue);
    DeviceMatrices<Half> dw(hiddenLayers + 1, width, width, width, width, width, width, queue);
    forward.fill(Half{0}).wait();
    backward.fill(Half{0}).wait();
    dw.fill(Half{0}).wait();
    dx.fill(Half{0}).wait();

    const auto inputs = values<Half>(batch * width, 3, 1.0f / 16);
    const auto weights = values<Half>(2 * width * width, 7, 1.0f / 64);
    const auto upstream = values<Half>(batch * width, 11, 1.0f / 32);
    const auto hostX = toDouble<Half>(inputs);
    const auto hostW = toDouble<Half>(weights);
    const auto hostDy = toDouble<Half>(upstream);
    x.copy_from_host(inputs).wait();
    dy.copy_from_host(upstream).wait();
    model.set_weights_matrices(weights, false);
    model.forward_pass(x, forward, {});
    queue.wait_and_throw();
    const auto allOutputs = forward.copy_to_host();
    const auto actual = toDouble<Half>(std::span(allOutputs).last(batch * width));
    const auto expected = mlpReference(hostX, hostW);
    double maxError = 0;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        if (!std::isfinite(actual[i])) {
            throw std::runtime_error("Tiny MLP forward produced a non-finite value.");
        }
        maxError = std::max(maxError, std::abs(actual[i] - expected[i]));
    }
    check("mlp.forward.max_abs", maxError, 0, 1e-4);

    auto dxView = dx.GetView();
    model.backward_pass(dy, dw, backward, forward, {}, &dxView);
    queue.wait_and_throw();
    const auto xDirection = values<double>(hostX.size(), 1, 1.0f / 16);
    const auto wDirection = values<double>(hostW.size(), 14, 1.0f / 16);
    const auto expectedDx = finiteDifference(hostX, xDirection, [&](const auto& perturbed) {
        return dot(mlpReference(perturbed, hostW), hostDy);
    });
    const auto expectedDw = finiteDifference(hostW, wDirection, [&](const auto& perturbed) {
        return dot(mlpReference(hostX, perturbed), hostDy);
    });
    check("mlp.input_gradient.direction", dot(toDouble<Half>(dx.copy_to_host()), xDirection), expectedDx, 1e-3);
    const auto rawDw = toDouble<Half>(dw.copy_to_host());
    // The native backward GEMM writes dY^T * X (output-major);
    // set_weights_matrices(..., false) takes input-major weights.
    std::vector<double> inputMajorDw(rawDw.size());
    for (int layer = 0; layer < hiddenLayers + 1; ++layer) {
        const int offset = layer * width * width;
        for (int in = 0; in < width; ++in) {
            for (int out = 0; out < width; ++out) {
                inputMajorDw[offset + in * width + out] = rawDw[offset + out * width + in];
            }
        }
    }
    check("mlp.weight_gradient.direction", dot(inputMajorDw, wDirection), expectedDw, 1e-3);

    const auto saved = model.get_weights_matrices().copy_to_host();
    Model restored(queue, width, width, hiddenLayers, Activation::None, Activation::None);
    restored.set_weights_matrices(saved, true);
    forward.fill(Half{42}).wait();
    restored.forward_pass(x, forward, {});
    queue.wait_and_throw();
    const auto restoredOutputs = forward.copy_to_host();
    if (!std::ranges::equal(std::span(restoredOutputs).last(batch * width),
                            std::span(allOutputs).last(batch * width))) {
        throw std::runtime_error("Restored MLP weights did not reproduce the forward pass.");
    }
    std::cout << "mlp.weight_snapshot_restore: exact\n";
}

void auditGrid(sycl::queue& queue)
{
    constexpr int points = 4, dimensions = 3, features = 2, paddedFeatures = 4;
    using Grid = tinydpcppnn::encodings::grid::GridEncodingTemplated<float>;
    Grid encoding(paddedFeatures, features, 3, 8, 2.0f, false,
                  InterpolationType::Linear, GridType::Hash, queue);
    const std::vector<float> coordinates{
        .125f, .25f, .5f, .125f, .25f, .5f, .75f, .375f, .25f, .5f, .625f, .875f};
    const std::vector<float> upstream{1, 2, 0, 0, 2, -1, 0, 0, 3, 1, 0, 0, -1, 1, 0, 0};
    DeviceMatrix<float> input(points, dimensions, queue), output(points, paddedFeatures, queue);
    DeviceMatrix<float> dy(points, paddedFeatures, queue);
    DeviceMatrix<float> gradients(encoding.get_n_params(), 1, queue);
    auto inputView = input.GetView();
    auto outputView = output.GetView();
    auto gradientView = gradients.GetView();
    input.copy_from_host(coordinates).wait();
    dy.copy_from_host(upstream).wait();
    const auto params = values<float>(encoding.get_n_params(), 4, 1.0f / 32);
    const auto direction = values<double>(params.size(), 7, 1.0f / 8);
    const auto hostDy = toDouble<float>(upstream);
    const auto reference = [&](const std::vector<double>& weights) {
        // One level: 8 vertices on each axis, hashed into 8 slots.
        constexpr std::array<std::uint32_t, dimensions> primes{1, 2654435761U, 805459861U};
        std::vector<double> result(points * paddedFeatures, 0);
        for (int point = 0; point < points; ++point) {
            std::array<std::uint32_t, dimensions> cell{};
            std::array<double, dimensions> fraction{};
            for (int axis = 0; axis < dimensions; ++axis) {
                const double position = 7.0 * coordinates[point * dimensions + axis] + 0.5;
                cell[axis] = static_cast<std::uint32_t>(std::floor(position));
                fraction[axis] = position - cell[axis];
            }
            for (int corner = 0; corner < (1 << dimensions); ++corner) {
                double weight = 1;
                std::uint32_t hash = 0;
                for (int axis = 0; axis < dimensions; ++axis) {
                    const bool upper = (corner & (1 << axis)) != 0;
                    weight *= upper ? fraction[axis] : 1.0 - fraction[axis];
                    hash ^= (cell[axis] + upper) * primes[axis];
                }
                for (int channel = 0; channel < features; ++channel) {
                    result[point * paddedFeatures + channel] += weight * weights[(hash % 8) * features + channel];
                }
            }
        }
        return result;
    };
    const auto hostParams = toDouble<float>(params);
    const auto expected = finiteDifference(hostParams, direction, [&](const auto& perturbed) {
        return dot(reference(perturbed), hostDy);
    });
    if (!std::isfinite(expected) || std::abs(expected) < 1e-3) {
        throw std::runtime_error("The hash-grid reference derivative was non-finite or degenerate.");
    }
    encoding.get_params()->copy_from_host(params).wait();
    encoding.forward_impl(inputView, &outputView);
    queue.wait_and_throw();
    const auto actual = output.copy_to_host();
    const auto expectedOutput = reference(hostParams);
    double maxError = 0;
    for (std::size_t index = 0; index < actual.size(); ++index) {
        if (!std::isfinite(actual[index])) {
            throw std::runtime_error("Tiny hash grid produced a non-finite value.");
        }
        maxError = std::max(maxError, std::abs(actual[index] - expectedOutput[index]));
    }
    check("hash_grid.forward.max_abs", maxError, 0, 1e-6);
    // Parameter backward does not use the forward context. Forward returns
    // null in this revision, so never dereference its result.
    Context context;
    encoding.backward_impl(context, inputView, dy.GetView(), &gradientView);
    queue.wait_and_throw();
    const auto analytic = toDouble<float>(gradients.copy_to_host());
    check("hash_grid.parameter_gradient.direction", dot(analytic, direction), expected, 2e-3);
    encoding.backward_impl(context, inputView, dy.GetView(), &gradientView, nullptr,
                           false, GradientMode::Accumulate);
    queue.wait_and_throw();
    const auto accumulated = toDouble<float>(gradients.copy_to_host());
    for (std::size_t i = 0; i < analytic.size(); ++i) {
        if (!std::isfinite(accumulated[i]) || std::abs(accumulated[i] - 2 * analytic[i]) > 1e-6) {
            throw std::runtime_error("Hash-grid accumulation did not double the gradients.");
        }
    }
    std::cout << "hash_grid.parameter_gradient.accumulate: passed\n";

    try {
        encoding.forward_impl(inputView, &outputView, false, true);
    } catch (const std::invalid_argument& error) {
        if (std::string_view(error.what()) != "Can't prepare input gradients") {
            throw;
        }
        std::cout << "hash_grid.coordinate_gradient: unsupported (" << error.what() << ")\n";
        return;
    }
    throw std::runtime_error("Hash-grid coordinate gradient behavior changed; audit it explicitly.");
}

} // namespace

int main()
{
    try {
        const auto inventory = arcmesh::discoverArcDevices();
        if (!inventory.selected) {
            throw std::runtime_error("The tiny-dpcpp-nn probe requires one visible Arc A770 on Level Zero.");
        }
        const auto& device = inventory.devices[inventory.selected->index];
        std::cout << "tiny-dpcpp-nn: device=" << device.name << "; backend=" << device.backend << '\n';
        bool passed = true;
        for (const auto& [name, audit] : {std::pair{"mlp", &auditMlp}, std::pair{"hash_grid", &auditGrid}}) {
            try {
                sycl::queue queue(inventory.selected->device, [](sycl::exception_list errors) {
                    if (errors.begin() != errors.end()) {
                        std::rethrow_exception(*errors.begin());
                    }
                }, sycl::property::queue::in_order{});
                audit(queue);
                queue.wait_and_throw();
            } catch (const std::exception& error) {
                std::cerr << name << ": " << error.what() << '\n';
                passed = false;
            }
        }
        return passed ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
