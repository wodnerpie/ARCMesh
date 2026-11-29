#pragma once

// Harness for the T030 tensor tests: assertions, a counter RNG that is bit-for-bit
// reproducible across standard libraries, and the central-difference gradient
// checker that every differentiable op has to pass.
//
// Gradient check contract, stated once so a report can quote it: for a scalar loss
// L built by `build()` from the parameters, for every element w_i of every
// parameter, with all other values held fixed,
//     numeric_i = (L(w_i + h) - L(w_i - h)) / (2h)
// and the analytic value a_i comes from one backward() pass over the freshly built
// graph. The comparison uses
//     rel_i = |a_i - numeric_i| / max(|a_i| + |numeric_i|, 1e-6)
// and the reported maxRelative is the worst rel_i over all components. The step h
// is passed by the caller and printed, because a bound without a step is not a
// check. Accuracy floor: the forward passes are float32, so a difference of two
// losses near 1 costs about 6e-8 / h in the numerator; with h = 5e-3 that is
// ~1e-5, which is why the suite asks for 1e-2 relative and not 1e-5.

#include "nn/conv.h"
#include "nn/ops.h"
#include "nn/optim.h"
#include "nn/tensor.h"

#if defined(_WIN32)
#include <crtdbg.h>
#endif

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace arcmesh::testkit {

inline void require(bool condition, std::string_view message)
{
    if (!condition) {
        throw std::runtime_error(std::string(message));
    }
}

inline void requireNear(double actual, double expected, double tolerance, std::string_view message)
{
    if (!(std::fabs(actual - expected) <= tolerance)) {
        throw std::runtime_error(std::string(message) + " (actual " + std::to_string(actual) +
                                 ", expected " + std::to_string(expected) + ", tolerance " +
                                 std::to_string(tolerance) + ")");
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

// xorshift32. A test that claims determinism cannot borrow <random>'s distributions,
// which differ between standard libraries.
class CounterRng {
public:
    explicit CounterRng(std::uint32_t seed) : state_(seed == 0 ? 0x9e3779b9u : seed) {}

    [[nodiscard]] std::uint32_t next()
    {
        state_ ^= state_ << 13u;
        state_ ^= state_ >> 17u;
        state_ ^= state_ << 5u;
        return state_;
    }

    // Uniform in [low, high).
    [[nodiscard]] float uniform(float low, float high)
    {
        const auto unit = static_cast<float>(next() >> 8) / 16777216.0f;
        return low + (high - low) * unit;
    }

    // Symmetric in (-scale, scale): the difference of two uniforms has a triangular
    // density with more mass near zero, which is a fine initialiser weight.
    [[nodiscard]] float symmetric(float scale)
    {
        return uniform(-scale, scale) + uniform(-scale, scale);
    }

private:
    std::uint32_t state_;
};

// A float with its value and its raw bits: a failure inside the subnormal range or a
// signed zero is unreadable through std::to_string, and the bit pattern says exactly
// which of the two the op produced.
[[nodiscard]] inline std::string describe(float value)
{
    std::ostringstream text;
    text << std::scientific << std::setprecision(9) << value;
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    text << " (0x" << std::hex << std::setw(8) << std::setfill('0') << bits << ')';
    return text.str();
}

struct GradientError {
    double maxAbsolute = 0.0;
    double maxRelative = 0.0;
    double worstAnalytic = 0.0;
    double worstNumeric = 0.0;
    std::int64_t components = 0;
    float step = 0.0f;
};

// `build` must rebuild the graph from the parameters' current values and return a
// one-element loss, but must not call backward().
template <class Build>
GradientError checkGradients(const std::vector<arcmesh::nn::Tensor*>& parameters, Build build,
                             float step)
{
    using arcmesh::nn::Tensor;
    if (!(step > 0.0f)) {
        throw std::runtime_error("gradient check needs a positive step");
    }
    for (Tensor* parameter : parameters) {
        parameter->zeroGrad();
    }
    Tensor loss = build();
    loss.backward();
    std::vector<std::vector<float>> analytic;
    analytic.reserve(parameters.size());
    for (Tensor* parameter : parameters) {
        analytic.push_back(parameter->grad());
    }
    GradientError error;
    error.step = step;
    for (std::size_t parameterIndex = 0; parameterIndex < parameters.size(); ++parameterIndex) {
        Tensor& parameter = *parameters[parameterIndex];
        for (std::int64_t element = 0; element < parameter.numel(); ++element) {
            const float original = parameter.atMutableLinear(element);
            parameter.atMutableLinear(element) = original + step;
            const auto plus = static_cast<double>(build().item());
            parameter.atMutableLinear(element) = original - step;
            const auto minus = static_cast<double>(build().item());
            parameter.atMutableLinear(element) = original;
            const double numeric = (plus - minus) / (2.0 * static_cast<double>(step));
            const double exact = static_cast<double>(analytic[parameterIndex][
                static_cast<std::size_t>(element)]);
            const double absolute = std::fabs(exact - numeric);
            const double relative = absolute / std::max(1e-6, std::fabs(exact) + std::fabs(numeric));
            if (relative > error.maxRelative) {
                error.maxRelative = relative;
                error.worstAnalytic = exact;
                error.worstNumeric = numeric;
            }
            error.maxAbsolute = std::max(error.maxAbsolute, absolute);
            ++error.components;
        }
    }
    return error;
}

// Prints the measurement and throws when the bound is exceeded, so a passing test
// leaves the number it measured in the log.
inline void requireGradientBound(const GradientError& error, double bound,
                                 std::string_view what)
{
    std::cout << "      " << what << ": " << error.components << " components, step "
              << error.step << ", max relative error " << error.maxRelative << ", max absolute "
              << error.maxAbsolute << '\n';
    if (!(error.maxRelative <= bound)) {
        throw std::runtime_error(std::string(what) + ": relative gradient error " +
                                 std::to_string(error.maxRelative) + " exceeds " +
                                 std::to_string(bound) + " (analytic " +
                                 std::to_string(error.worstAnalytic) + " vs numeric " +
                                 std::to_string(error.worstNumeric) + ")");
    }
}

// In a Debug build the MSVC C runtime reports a container or parameter violation
// as a modal dialog, which a CTest run cannot answer: it waits for the click until
// the timeout. Route the report to stderr instead, so a broken invariant fails the
// test with a message rather than hanging the machine.
inline void reportAssertionsToStderr()
{
#if defined(_WIN32)
    _CrtSetReportMode(_CRT_ASSERT, _CRTDBG_MODE_FILE);
    _CrtSetReportFile(_CRT_ASSERT, _CRTDBG_FILE_STDERR);
    _CrtSetReportMode(_CRT_ERROR, _CRTDBG_MODE_FILE);
    _CrtSetReportFile(_CRT_ERROR, _CRTDBG_FILE_STDERR);
#endif
}

// Suites that live in their own translation unit; main() runs them in order.
void runGradientCheckTests();
void runOptimizerTests();
void runTrainingTests();
void runWarpTests();
void runStereoCostTests();
void runStereoRefinerTests();
void runStereoEvidenceTests();
void runHashGridTests();
void runHashSdfTests();

// Fills a leaf with values from a counter RNG; a leaf is the only writable tensor.
inline void fillRandom(arcmesh::nn::Tensor& tensor, CounterRng& rng, float low, float high)
{
    float* values = tensor.data();
    for (std::int64_t index = 0; index < tensor.numel(); ++index) {
        values[index] = rng.uniform(low, high);
    }
}

} // namespace arcmesh::testkit
