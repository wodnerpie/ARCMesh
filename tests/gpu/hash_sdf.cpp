#include "gpu/hash_sdf.h"
#include "gpu/runtime.h"
#include "nn/hash_grid.h"
#include "nn/hash_sdf.h"
#include "nn/ops.h"
#include "nn/tensor.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace nn = arcmesh::nn;

using arcmesh::DeviceContext;
using arcmesh::nn::HashGridOptions;
using arcmesh::nn::HashSdf;
using arcmesh::nn::Tensor;

// The device path evaluates the same float32 arithmetic in a different order (a single
// sqrt instead of exp(0.5 * log(...)), the MLP sums in kernel order), so the bound is a
// few units in the last place of a field whose scale is about one.
constexpr float kTolerance = 2e-5f;

// Fixture strengthening, chosen before any measurement: lifting the tables and the
// output projection makes the residual dominate the sphere, so a wrong slot, hash or
// feature order moves the value by far more than the bound instead of hiding in the last
// bits of a near-zero residual.
constexpr float kTableScale = 8.0f;
constexpr float kOutputScale = 8.0f;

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

// Deterministic points in the closed box: random interiors plus every corner and a set of
// faces and edges, so the closed-box rules at 0 and 1 are compared, not only interiors.
Tensor makePoints(std::int64_t count, std::uint32_t seed)
{
    std::vector<float> values(static_cast<std::size_t>(count * 3));
    std::uint32_t state = seed;
    for (float& value : values) {
        state = state * 1664525u + 1013904223u;
        value = static_cast<float>(state >> 8) * (1.0f / 16777216.0f);
    }
    const float corners[8][3] = {{0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f},
                                 {0.0f, 0.0f, 1.0f}, {1.0f, 1.0f, 0.0f}, {1.0f, 0.0f, 1.0f},
                                 {0.0f, 1.0f, 1.0f}, {1.0f, 1.0f, 1.0f}};
    require(count > 14, "the fixture needs room for the eight corners and six faces");
    for (std::int64_t corner = 0; corner < 8; ++corner) {
        for (std::int64_t axis = 0; axis < 3; ++axis) {
            values[static_cast<std::size_t>(corner * 3 + axis)] = corners[corner][axis];
        }
    }
    // Faces and edges: one coordinate pinned to 0 or 1, the others interior.
    const float faces[6][3] = {{0.0f, 0.5f, 0.5f}, {1.0f, 0.5f, 0.5f}, {0.5f, 0.0f, 0.5f},
                               {0.5f, 1.0f, 0.5f}, {0.5f, 0.5f, 0.0f}, {0.5f, 0.5f, 1.0f}};
    for (std::int64_t face = 0; face < 6; ++face) {
        for (std::int64_t axis = 0; axis < 3; ++axis) {
            values[static_cast<std::size_t>((8 + face) * 3 + axis)] = faces[face][axis];
        }
    }
    return Tensor::fromData({count, 3}, std::move(values));
}

void scaleTensor(Tensor& tensor, float scale)
{
    for (std::int64_t index = 0; index < tensor.numel(); ++index) {
        tensor.atMutableLinear(index) *= scale;
    }
}

// Tables by kTableScale and the output projection by kOutputScale; the hidden and point
// weights keep their initial values, so the tanh stays in its informative range.
void strengthen(HashSdf& field)
{
    std::vector<Tensor*> parameters = field.parameters();
    for (std::size_t index = 0; index + 5 < parameters.size(); ++index) {
        scaleTensor(*parameters[index], kTableScale);
    }
    scaleTensor(*parameters[parameters.size() - 2], kOutputScale);
}

// The analytic sphere of the CPU field, so the strengthened fixture can prove its residual
// is not tiny without reading any weight.
[[nodiscard]] double sphere(const Tensor& points, std::int64_t sample)
{
    double squared = 0.0;
    for (std::int64_t axis = 0; axis < 3; ++axis) {
        const double offset =
            static_cast<double>(points.at({sample, axis})) - static_cast<double>(HashSdf::kCenter);
        squared += offset * offset;
    }
    return std::sqrt(squared + static_cast<double>(HashSdf::kNormEpsilon)) -
           static_cast<double>(HashSdf::kRadius);
}

float maxDifference(const Tensor& expected, const Tensor& actual)
{
    require(expected.valid() && actual.valid(), "Both signed distances must be valid tensors.");
    require(expected.shape() == actual.shape(), "CPU and A770 signed distances differ in shape.");
    float worst = 0.0f;
    for (std::int64_t index = 0; index < expected.numel(); ++index) {
        const float cpu = expected.data()[index];
        const float gpu = actual.data()[index];
        require(std::isfinite(cpu) && std::isfinite(gpu), "A signed distance is not finite.");
        worst = std::max(worst, std::fabs(cpu - gpu));
    }
    return worst;
}

float maxMagnitude(const Tensor& values)
{
    float largest = 0.0f;
    for (std::int64_t index = 0; index < values.numel(); ++index) {
        largest = std::max(largest, std::fabs(values.data()[index]));
    }
    return largest;
}

void requireNoTrackedMemory(const DeviceContext& context)
{
    require(context.memoryStats().ownedBytes == 0,
            "The A770 hash SDF slice left tracked device memory behind.");
}

// One default-options case: the dense level and both hashed levels, interiors, corners and
// faces. The untrained residual is tiny here, so this case checks the wiring and the
// sphere term; the strengthened case below is the one that exposes a wrong slot.
void runParityCase(DeviceContext& context, HashSdf& field, const Tensor& points,
                   std::string_view label, bool requireResidual)
{
    const Tensor expected = field.evaluate(points);
    const Tensor actual = arcmesh::evaluateHashSdfGpu(context, field, points);
    require(actual.shape() == nn::Shape{points.size(0), 1}, "the result is (N, 1)");
    require(!actual.requiresGrad() && !actual.hasGrad(), "the result must be detached");
    const float worst = maxDifference(expected, actual);
    require(worst <= kTolerance,
            std::string(label) + ": A770 signed distance differs by " + std::to_string(worst));
    if (requireResidual) {
        // Independent observable: the residual, not the sphere, has to carry the value, so
        // the comparison is not a comparison of two sphere evaluations.
        double residual = 0.0;
        for (std::int64_t sample = 0; sample < points.size(0); ++sample) {
            residual = std::max(residual, std::fabs(static_cast<double>(expected.at({sample, 0})) -
                                                    sphere(points, sample)));
        }
        require(residual > 1e-3,
                std::string(label) + ": the strengthened residual is only " +
                    std::to_string(residual) + ", the fixture would not show a wrong slot");
        std::cout << "  " << label << ": " << points.size(0) << " points, max |CPU - A770| = "
                  << worst << ", max |value - sphere| = " << residual << '\n';
        return;
    }
    std::cout << "  " << label << ": " << points.size(0) << " points, max |CPU - A770| = "
              << worst << ", max |value| = " << maxMagnitude(expected) << '\n';
}

// Gradient bound, derived from the fan-in rather than picked to fit a measurement. One
// table row receives up to N * 8 = 4096 float32 atomic adds (the pilot cap is 512 * 8 =
// 4096, the same number), and every residual block sums N terms; the terms are of order
// 1e-2 and the sums of order 1. Rounding a float32 sum of M terms is bounded by
// M * eps * sum|terms| in the adversarial case and grows like sqrt(M) * eps * sum|terms|
// when the roundings do not align, so with eps = 1.2e-7 and M = 4096 the two regimes are
// about 5e-4 and 8e-6 relative. An absolute floor covers a row whose sum nearly cancels,
// and 3e-5 relative covers the random regime; a missing, doubled or misaddressed term is
// order 1 relative, which no rounding story explains. Measured maxima are printed.
constexpr float kGradientAbsolute = 3e-5f;
constexpr float kGradientRelative = 3e-5f;

// Rows repeated to force the same lattice vertices to be addressed twice from different
// samples, so the scatter has to add instead of overwrite.
constexpr std::int64_t kRepeatedRows = 4;

// Signed, non-uniform cotangents in [-1, 1): a pass that ignored the sign, used |dSdf| or
// applied a constant would not match a CPU autograd pass on the same values.
Tensor makeCotangents(std::int64_t count, std::uint32_t seed)
{
    std::vector<float> values(static_cast<std::size_t>(count));
    std::uint32_t state = seed;
    for (float& value : values) {
        state = state * 1664525u + 1013904223u;
        value = static_cast<float>(state >> 8) * (1.0f / 8388608.0f) - 1.0f;
    }
    return Tensor::fromData({count, 1}, std::move(values));
}

void repeatRows(Tensor& points, std::int64_t copies)
{
    const std::int64_t count = points.size(0);
    require(copies > 0 && copies < count, "the fixture needs room for the repeated rows");
    for (std::int64_t copy = 0; copy < copies; ++copy) {
        for (std::int64_t axis = 0; axis < 3; ++axis) {
            points.atMutable({count - copies + copy, axis}) = points.at({copy, axis});
        }
    }
}

struct GradientError {
    float absolute = 0.0f;  // max |A770 - CPU|
    float violation = 0.0f; // max |A770 - CPU| / bound, so <= 1 passes
    float magnitude = 0.0f; // max |CPU|, to show the block is not trivially zero
};

GradientError compareGradients(const Tensor& parameter, const std::vector<float>& expected)
{
    require(parameter.hasGrad(), "an accumulated parameter has no gradient buffer");
    // .grad() is read explicitly: the weights are never compared, only the gradients the
    // backward pass produced.
    const std::vector<float>& actual = parameter.grad();
    require(actual.size() == expected.size(),
            "the A770 and CPU gradient blocks differ in size");
    GradientError error;
    for (std::size_t index = 0; index < expected.size(); ++index) {
        const float cpu = expected[index];
        const float gpu = actual[index];
        require(std::isfinite(cpu) && std::isfinite(gpu), "a gradient is not finite");
        const float difference = std::fabs(cpu - gpu);
        error.absolute = std::max(error.absolute, difference);
        error.violation = std::max(
            error.violation,
            difference / (kGradientAbsolute + kGradientRelative * std::fabs(cpu)));
        error.magnitude = std::max(error.magnitude, std::fabs(cpu));
    }
    return error;
}

// One parity case: the CPU autograd reference of the same scalar loss, then all parameter
// blocks of the A770 pass, then the same call again to prove the accumulation is additive.
void runGradientCase(DeviceContext& context, const HashGridOptions& options, std::uint32_t seed,
                     std::int64_t count, std::string_view label)
{
    HashSdf hostField(options, seed);
    HashSdf deviceField(options, seed);
    Tensor points = makePoints(count, seed * 7u + 1u);
    repeatRows(points, kRepeatedRows);
    const Tensor cotangents = makeCotangents(count, seed * 13u + 5u);

    std::vector<Tensor*> hostParameters = hostField.parameters();
    nn::zeroGrad(hostParameters);
    nn::sum(hostField.evaluate(points) * cotangents).backward();
    std::vector<std::vector<float>> expected;
    expected.reserve(hostParameters.size());
    for (const Tensor* parameter : hostParameters) {
        require(parameter->hasGrad(), "the CPU reference must produce every gradient block");
        expected.push_back(parameter->grad());
    }

    std::vector<Tensor*> deviceParameters = deviceField.parameters();
    nn::zeroGrad(deviceParameters);
    const auto start = std::chrono::steady_clock::now();
    arcmesh::accumulateHashSdfGradientsGpu(context, deviceField, points, cotangents);
    const double elapsed =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
            .count();
    requireNoTrackedMemory(context);

    std::vector<GradientError> errors;
    errors.reserve(expected.size());
    GradientError worst;
    for (std::size_t index = 0; index < expected.size(); ++index) {
        const GradientError error = compareGradients(*deviceParameters[index], expected[index]);
        errors.push_back(error);
        worst.absolute = std::max(worst.absolute, error.absolute);
        worst.violation = std::max(worst.violation, error.violation);
        worst.magnitude = std::max(worst.magnitude, error.magnitude);
    }
    for (std::size_t index = 0; index < errors.size(); ++index) {
        require(errors[index].violation <= 1.0f,
                std::string(label) + ": parameter " + std::to_string(index) +
                    " gradient differs by " + std::to_string(errors[index].absolute) + " (bound " +
                    std::to_string(kGradientAbsolute +
                                   kGradientRelative * errors[index].magnitude) +
                    ")");
    }
    require(worst.magnitude > 1e-3f,
            std::string(label) + ": the largest reference gradient is only " +
                std::to_string(worst.magnitude) + ", the case would pass on zeros");

    // Additive second call: the entry point accumulates, so two calls have to leave twice
    // the single-call gradient in the same buffers.
    arcmesh::accumulateHashSdfGradientsGpu(context, deviceField, points, cotangents);
    requireNoTrackedMemory(context);
    for (std::size_t index = 0; index < expected.size(); ++index) {
        std::vector<float> doubled = expected[index];
        for (float& value : doubled) {
            value *= 2.0f;
        }
        const GradientError error = compareGradients(*deviceParameters[index], doubled);
        require(error.violation <= 1.0f,
                std::string(label) + ": the second call is not additive on parameter " +
                    std::to_string(index) + ", difference " + std::to_string(error.absolute));
    }

    std::cout << "  " << label << ": " << count << " points, "
              << expected.size() << " blocks, max |A770 - CPU| = " << worst.absolute
              << ", max |CPU| = " << worst.magnitude << ", bound use "
              << worst.violation << ", call " << elapsed << " ms\n";
}

void testDefaultGradients(DeviceContext& context)
{
    runGradientCase(context, HashGridOptions{}, 0x9a17u, 64, "default field gradients");
}

// One slot for a 33^3 lattice: every corner of every cell collides into one row per feature,
// so the scatter is exercised where an overwrite would be visibly wrong.
void testCollidedGradients(DeviceContext& context)
{
    HashGridOptions options;
    options.resolutions = {32};
    options.featuresPerLevel = 2;
    options.maxSlotsPerLevel = 1;
    runGradientCase(context, options, 0x44u, 40, "collided-table gradients");
}

void testGradientRejections(DeviceContext& context)
{
    HashSdf field(HashGridOptions{}, 0x77u);
    const Tensor points = makePoints(16, 0x61u);
    const Tensor cotangents = makeCotangents(16, 0x62u);
    const std::int64_t count = points.size(0);
    expectThrow<std::invalid_argument>(
        [&] {
            arcmesh::accumulateHashSdfGradientsGpu(context, field, points,
                                                   Tensor::zeros({count, 2}));
        },
        "a two-column cotangent must be refused");
    expectThrow<std::invalid_argument>(
        [&] {
            arcmesh::accumulateHashSdfGradientsGpu(context, field, points,
                                                   Tensor::zeros({count}));
        },
        "a rank-1 cotangent must be refused");
    expectThrow<std::invalid_argument>(
        [&] {
            arcmesh::accumulateHashSdfGradientsGpu(context, field, points,
                                                   Tensor::zeros({count - 1, 1}));
        },
        "a cotangent of the wrong length must be refused");
    expectThrow<std::invalid_argument>(
        [&] {
            arcmesh::accumulateHashSdfGradientsGpu(context, field, points, Tensor::zeros({0, 1}));
        },
        "an empty cotangent must be refused");
    expectThrow<std::invalid_argument>(
        [&] {
            (void)arcmesh::accumulateHashSdfGradientsGpu(
                context, field, Tensor::zeros({arcmesh::kMaxHashSdfGradientBatch + 1, 3}),
                Tensor::zeros({arcmesh::kMaxHashSdfGradientBatch + 1, 1}));
        },
        "a backward batch above the pilot cap must be refused");
    // A non-finite cotangent is refused before any device work, so nothing reaches the
    // parameters: the buffers of this field stay empty.
    expectThrow<std::domain_error>(
        [&] {
            const std::vector<float> values(cotangents.data(),
                                            cotangents.data() + cotangents.numel());
            Tensor poisoned = Tensor::fromData({count, 1}, values);
            poisoned.atMutableLinear(3) = std::numeric_limits<float>::quiet_NaN();
            arcmesh::accumulateHashSdfGradientsGpu(context, field, points, poisoned);
        },
        "a non-finite cotangent must be refused");
    require(!field.parameters()[0]->hasGrad(),
            "a refused call must not touch the parameter gradients");
    requireNoTrackedMemory(context);
}

void testDefaultParity(DeviceContext& context)
{
    HashSdf field(HashGridOptions{}, 0x5eed1234u);
    require(field.encoder().levels().size() == 3, "the defaults have three levels");
    require(field.encoder().levels()[0].dense && !field.encoder().levels()[1].dense,
            "the defaults mix a dense coarse level with hashed fine levels");
    const Tensor points = makePoints(64, 0x1234u);
    runParityCase(context, field, points, "default field", false);
    requireNoTrackedMemory(context);
}

void testStrengthenedParity(DeviceContext& context)
{
    HashSdf field(HashGridOptions{}, 0x7a11u);
    strengthen(field);
    const Tensor points = makePoints(96, 0xabcdu);
    runParityCase(context, field, points, "strengthened field", true);
    requireNoTrackedMemory(context);
}

// One slot for a 33^3 lattice: every corner of every cell collides, so the hashed address
// and its modulo are exercised directly, and the strengthened table makes a wrong slot
// visible in the value.
void testForcedCollision(DeviceContext& context)
{
    HashGridOptions options;
    options.resolutions = {32};
    options.featuresPerLevel = 2;
    options.maxSlotsPerLevel = 1;
    HashSdf field(options, 0x33u);
    require(!field.encoder().levels()[0].dense && field.encoder().levels()[0].slots == 1,
            "the collision fixture must hash a 33^3 lattice into one row");
    strengthen(field);
    const Tensor points = makePoints(32, 0x51u);
    runParityCase(context, field, points, "forced collision", true);
    requireNoTrackedMemory(context);
}

// The capacity batch: more points than one dispatch covers, so the chunking and the
// drain-at-the-end of each pair are on the tested path.
void testCapacityBatch(DeviceContext& context)
{
    HashSdf field(HashGridOptions{}, 0x2468u);
    strengthen(field);
    const Tensor points = makePoints(arcmesh::kMaxHashSdfBatch, 0x99u);
    const Tensor expected = field.evaluate(points);
    const auto start = std::chrono::steady_clock::now();
    const Tensor actual = arcmesh::evaluateHashSdfGpu(context, field, points);
    const auto elapsed = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - start)
                             .count();
    const float worst = maxDifference(expected, actual);
    require(worst <= kTolerance,
            "capacity batch: A770 signed distance differs by " + std::to_string(worst));
    std::cout << "  capacity batch: " << points.size(0) << " points, max |CPU - A770| = "
              << worst << ", device call " << elapsed << " ms\n";
    requireNoTrackedMemory(context);
}

void testRejections(DeviceContext& context)
{
    HashSdf field(HashGridOptions{}, 0x31u);
    const Tensor points = Tensor::fromData({1, 3}, {0.25f, 0.5f, 0.75f});
    expectThrow<std::invalid_argument>(
        [&] { (void)arcmesh::evaluateHashSdfGpu(context, field, Tensor()); },
        "an undefined position tensor must be refused");
    expectThrow<std::invalid_argument>(
        [&] { (void)arcmesh::evaluateHashSdfGpu(context, field, Tensor::zeros({3})); },
        "rank-1 positions must be refused");
    expectThrow<std::invalid_argument>(
        [&] { (void)arcmesh::evaluateHashSdfGpu(context, field, Tensor::zeros({2, 4})); },
        "four coordinates must be refused");
    expectThrow<std::invalid_argument>(
        [&] { (void)arcmesh::evaluateHashSdfGpu(context, field, Tensor::zeros({0, 3})); },
        "zero positions must be refused");
    expectThrow<std::invalid_argument>(
        [&] {
            (void)arcmesh::evaluateHashSdfGpu(
                context, field, Tensor::zeros({arcmesh::kMaxHashSdfBatch + 1, 3}));
        },
        "a batch above the pilot cap must be refused");
    expectThrow<std::invalid_argument>(
        [&] {
            (void)arcmesh::evaluateHashSdfGpu(
                context, field, Tensor::fromData({1, 3}, {1.5f, 0.5f, 0.5f}));
        },
        "a coordinate above the unit box must be refused");
    expectThrow<std::invalid_argument>(
        [&] {
            (void)arcmesh::evaluateHashSdfGpu(
                context, field, Tensor::fromData({1, 3}, {0.5f, -0.25f, 0.5f}));
        },
        "a negative coordinate must be refused");
    expectThrow<std::domain_error>(
        [&] {
            (void)arcmesh::evaluateHashSdfGpu(
                context, field,
                Tensor::fromData({1, 3}, {std::numeric_limits<float>::quiet_NaN(), 0.5f, 0.5f}));
        },
        "a non-finite coordinate must be refused");

    // The tables are handed out as mutable handles: a replaced table must fail the shape
    // check before any device work, and a non-finite one must be reported.
    *field.parameters()[0] = Tensor::zeros({4, 2});
    expectThrow<std::invalid_argument>(
        [&] { (void)arcmesh::evaluateHashSdfGpu(context, field, points); },
        "a table replaced by a smaller tensor must be refused");
    HashSdf nonFinite(HashGridOptions{}, 0x32u);
    nonFinite.parameters()[0]->atMutableLinear(0) = std::numeric_limits<float>::infinity();
    expectThrow<std::domain_error>(
        [&] { (void)arcmesh::evaluateHashSdfGpu(context, nonFinite, points); },
        "a non-finite table entry must be refused");
    requireNoTrackedMemory(context);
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
            throw std::runtime_error("GPU hash SDF tests require the selected Arc A770.");
        }
        DeviceContext context(discovery.selected->device);
        std::cout << "Device: " << discovery.devices[discovery.selected->index].name << '\n';
        run("A770 default field parity", [&] { testDefaultParity(context); });
        run("A770 strengthened field parity", [&] { testStrengthenedParity(context); });
        run("A770 forced collision parity", [&] { testForcedCollision(context); });
        run("A770 capacity batch", [&] { testCapacityBatch(context); });
        run("hash SDF contract rejections", [&] { testRejections(context); });
        run("A770 default field gradients", [&] { testDefaultGradients(context); });
        run("A770 collided-table gradients", [&] { testCollidedGradients(context); });
        run("hash SDF backward rejections", [&] { testGradientRejections(context); });
        require(context.memoryStats().ownedBytes == 0,
                "GPU hash SDF tests leaked tracked device memory.");
        std::cout << "All GPU hash SDF tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "GPU hash SDF test failed: " << error.what() << '\n';
        return 1;
    }
}
