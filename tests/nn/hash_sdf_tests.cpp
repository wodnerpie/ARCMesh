#include "geometry/analytic_field.h"
#include "geometry/marching_cubes.h"
#include "geometry/mesh_audit.h"
#include "nn/harness.h"
#include "nn/hash_grid.h"
#include "nn/hash_sdf.h"
#include "nn/ops.h"
#include "nn/tensor.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

namespace nn = arcmesh::nn;

using arcmesh::nn::HashGridOptions;
using arcmesh::nn::HashSdf;
using arcmesh::nn::Shape;
using arcmesh::nn::Tensor;
using arcmesh::testkit::expectThrow;
using arcmesh::testkit::require;
using arcmesh::testkit::requireNear;

constexpr std::uint32_t kSeed = 0x51f5eedu;
constexpr double kEpsilon = static_cast<double>(HashSdf::kNormEpsilon);
constexpr double kRadius = static_cast<double>(HashSdf::kRadius);

[[nodiscard]] Tensor pointsFrom(const std::vector<float>& values)
{
    return Tensor::fromData(Shape{static_cast<std::int64_t>(values.size() / 3), 3}, values);
}

// The analytic base at radial distance d from the centre, in double so a comparison is
// limited by the float field and not by the expectation.
[[nodiscard]] double sphereValue(double distance)
{
    return std::sqrt(distance * distance + kEpsilon) - kRadius;
}

[[nodiscard]] double lengthOf(const float* point)
{
    const double x = static_cast<double>(point[0]) - static_cast<double>(HashSdf::kCenter);
    const double y = static_cast<double>(point[1]) - static_cast<double>(HashSdf::kCenter);
    const double z = static_cast<double>(point[2]) - static_cast<double>(HashSdf::kCenter);
    return std::sqrt(x * x + y * y + z * z);
}

// Positions clear of the faces and of the 1e-4 regularisation shell, so the base term is a
// meaningful distance at every one of them.
[[nodiscard]] std::vector<float> probePoints()
{
    return {0.5f,  0.5f,  0.7f,  0.2f,  0.5f,  0.5f,  0.5f,  0.6f,  0.45f,
            0.2f,  0.3f,  0.4f,  0.8f,  0.7f,  0.6f,  0.15f, 0.85f, 0.5f};
}

// Leaves only the analytic sphere: the residual's output projection is the last two
// parameters, so zeroing it zeroes the residual without touching the tables or the hidden
// layer, and `restore` puts the exact float values back.
[[nodiscard]] std::vector<Tensor> zeroOutputProjection(HashSdf& sdf)
{
    std::vector<Tensor*> parameters = sdf.parameters();
    require(parameters.size() >= 2, "the field exposes its output projection last");
    std::vector<Tensor> saved{*parameters[parameters.size() - 2], *parameters.back()};
    *parameters[parameters.size() - 2] = Tensor::zeros(Shape{HashSdf::kHiddenWidth, 1}, true);
    *parameters.back() = Tensor::zeros(Shape{1}, true);
    return saved;
}

void restoreOutputProjection(HashSdf& sdf, const std::vector<Tensor>& saved)
{
    std::vector<Tensor*> parameters = sdf.parameters();
    *parameters[parameters.size() - 2] = saved[0];
    *parameters.back() = saved[1];
}

void testDeterministicField()
{
    const std::vector<float> values = probePoints();
    const auto count = static_cast<std::int64_t>(values.size() / 3);
    const Tensor points = pointsFrom(values);
    const HashSdf first{HashGridOptions{}, kSeed};
    const HashSdf second{HashGridOptions{}, kSeed};
    const Tensor a = first.evaluate(points);
    const Tensor b = second.evaluate(points);
    require(a.shape() == Shape{count, 1}, "evaluate returns one signed distance per position");
    require(b.shape() == a.shape(), "the same seed gives the same shape");
    double deviation = 0.0;
    for (std::int64_t index = 0; index < count; ++index) {
        require(a.atLinear(index) == b.atLinear(index),
                "the same (options, seed) reproduces the field bit for bit");
        require(std::isfinite(a.atLinear(index)), "the field is finite on the probe set");
        const double residual =
            std::fabs(static_cast<double>(a.atLinear(index)) -
                      sphereValue(lengthOf(values.data() + index * 3)));
        deviation = residual > deviation ? residual : deviation;
    }
    // A different seed has to move the residual, otherwise the tables and the MLP would be
    // reproducing the sphere by accident.
    const HashSdf other{HashGridOptions{}, kSeed + 1u};
    const Tensor c = other.evaluate(points);
    double moved = 0.0;
    for (std::int64_t index = 0; index < count; ++index) {
        const double difference = std::fabs(static_cast<double>(a.atLinear(index)) -
                                            static_cast<double>(c.atLinear(index)));
        moved = difference > moved ? difference : moved;
    }
    require(moved > 1e-6, "a different seed gives a different residual");
    std::cout << "      initial residual: max |sdf - sphere| = " << deviation << " over " << count
              << " probes, seed spread = " << moved << " (construction bound 0.8)\n";
    require(deviation < 0.8, "the initial residual stays inside its construction bound");
}

void testSphereSignAndRadialGradient()
{
    HashSdf sdf{HashGridOptions{}, kSeed};
    const std::vector<Tensor> saved = zeroOutputProjection(sdf);

    // Unit directions and radii that keep every sample inside the box; the radii straddle
    // the radius-0.25 surface and stay above the 1e-4 shell. Rows are radius-major, so the
    // sample at (radius r, direction d) is r * kDirectionCount + d.
    constexpr std::int64_t kDirectionCount = 5;
    constexpr std::int64_t kRadiusCount = 4;
    const double directions[kDirectionCount][3] = {
        {1.0, 0.0, 0.0},
        {0.0, -1.0, 0.0},
        {0.0, 0.0, 1.0},
        {0.57735026918962576, -0.57735026918962576, 0.57735026918962576},
        {0.6, 0.8, 0.0}};
    const double radii[kRadiusCount] = {0.05, 0.1, 0.2, 0.3};

    std::vector<float> values;
    std::vector<double> expected;
    for (const double radius : radii) {
        for (const auto& direction : directions) {
            for (std::int64_t axis = 0; axis < 3; ++axis) {
                values.push_back(
                    static_cast<float>(static_cast<double>(HashSdf::kCenter) +
                                       radius * direction[axis]));
            }
            expected.push_back(sphereValue(radius));
        }
    }
    const Tensor points = pointsFrom(values);
    const Tensor field = sdf.evaluate(points);
    require(field.shape() == Shape{kDirectionCount * kRadiusCount, 1},
            "one signed distance per sample");
    for (std::int64_t index = 0; index < field.numel(); ++index) {
        requireNear(static_cast<double>(field.atLinear(index)), expected[index], 1e-5,
                    "with the residual zeroed the field is the analytic sphere");
    }
    require(field.atLinear((kRadiusCount - 1) * kDirectionCount) > 0.0f,
            "a point outside radius 0.25 is positive free space");
    require(field.atLinear(2 * kDirectionCount + 1) < 0.0f,
            "a point inside radius 0.25 is negative");

    // The radial gradient is the outward unit direction, times d / sqrt(d^2 + eps) which is
    // within 2e-6 of one at these radii.
    const float step = 5e-4f;
    const Tensor gradient = sdf.spatialGradient(points, step);
    require(gradient.shape() == Shape{points.size(0), 3}, "the gradient is (N, 3)");
    double worst = 0.0;
    for (std::int64_t index = 0; index < points.size(0); ++index) {
        const std::int64_t direction = index % kDirectionCount;
        for (std::int64_t axis = 0; axis < 3; ++axis) {
            const double error = std::fabs(
                static_cast<double>(gradient.at({index, axis})) - directions[direction][axis]);
            worst = error > worst ? error : worst;
        }
    }
    std::cout << "      sphere radial gradient: max component error " << worst << " with step "
              << step << " over " << gradient.numel() << " components\n";
    require(worst < 1e-3, "the radial gradient matches the analytic outward direction");

    restoreOutputProjection(sdf, saved);
    require(sdf.evaluate(points).atLinear(0) != field.atLinear(0),
            "restoring the projection restores the residual");
}

// The value-level check the slice is for: one direction, the field's gradient along it, and
// a finite difference of evaluate() along the same direction with an independent probe step.
void testDirectionalGradientThroughTableAndMlp()
{
    HashSdf sdf{HashGridOptions{}, kSeed};
    const std::vector<float> point{0.42f, 0.57f, 0.61f};
    const double unit[3] = {0.4242640687119285, 0.5656854249492380, 0.7071067811865476};
    const float step = 5e-4f;
    const double probe = 1e-3;

    const Tensor gradient = sdf.spatialGradient(pointsFrom(point), step);
    const double analytic = static_cast<double>(gradient.atLinear(0)) * unit[0] +
                            static_cast<double>(gradient.atLinear(1)) * unit[1] +
                            static_cast<double>(gradient.atLinear(2)) * unit[2];
    std::vector<float> plus{point[0], point[1], point[2]};
    std::vector<float> minus{point[0], point[1], point[2]};
    for (std::int64_t axis = 0; axis < 3; ++axis) {
        plus[static_cast<std::size_t>(axis)] += static_cast<float>(probe * unit[axis]);
        minus[static_cast<std::size_t>(axis)] -= static_cast<float>(probe * unit[axis]);
    }
    const double numeric = (static_cast<double>(sdf.evaluate(pointsFrom(plus)).item()) -
                            static_cast<double>(sdf.evaluate(pointsFrom(minus)).item())) /
                           (2.0 * probe);
    std::cout << "      directional derivative: gradient " << analytic << " vs finite difference "
              << numeric << " (probe step " << probe << ", gradient step " << step << ")\n";
    requireNear(analytic, numeric, 1e-3,
                "the numeric spatial gradient matches a finite difference of evaluate");
    require(std::fabs(analytic) > 1e-3, "the probe direction is not tangent to the field");

    const Tensor field = sdf.evaluate(pointsFrom(point));
    const std::vector<Tensor> saved = zeroOutputProjection(sdf);
    const Tensor baseGradient = sdf.spatialGradient(pointsFrom(point), step);
    const double base = static_cast<double>(baseGradient.atLinear(0)) * unit[0] +
                        static_cast<double>(baseGradient.atLinear(1)) * unit[1] +
                        static_cast<double>(baseGradient.atLinear(2)) * unit[2];
    restoreOutputProjection(sdf, saved);
    require(std::fabs(analytic - base) > 1e-4,
            "the MLP changes the spatial gradient, so it is not a constant offset");

    // The table feeds the same hidden layer, so zeroing every table has to move the field.
    std::vector<Tensor*> parameters = sdf.parameters();
    std::vector<Tensor> savedTables;
    for (std::size_t index = 0; index < sdf.encoder().levels().size(); ++index) {
        savedTables.push_back(*parameters[index]);
        *parameters[index] = Tensor::zeros(savedTables.back().shape(), true);
    }
    const Tensor zeroed = sdf.evaluate(pointsFrom(point));
    for (std::size_t index = 0; index < savedTables.size(); ++index) {
        *parameters[index] = savedTables[index];
    }
    const double moved =
        std::fabs(static_cast<double>(zeroed.item()) - static_cast<double>(field.item()));
    std::cout << "      residual contribution: field moves by " << moved
              << " when every table is zeroed and the directional derivative by "
              << std::fabs(analytic - base) << " when the output projection is zeroed\n";
    require(moved > 1e-6, "the tables reach the field, so their gradient path is live");
}

void testParameterGradientFlow()
{
    HashSdf sdf{HashGridOptions{}, kSeed};
    std::vector<Tensor*> parameters = sdf.parameters();
    const auto expected = static_cast<std::size_t>(sdf.encoder().levels().size()) + 5;
    require(parameters.size() == expected,
            "the parameter list is the encoder's tables followed by the five residual tensors");
    require(parameters[0]->shape() ==
                Shape{sdf.encoder().levels()[0].slots, sdf.encoder().featuresPerLevel()},
            "the first parameter is the coarsest table");
    require(parameters[parameters.size() - 2]->shape() == Shape{HashSdf::kHiddenWidth, 1},
            "the output weight is the fixed 16-wide projection");
    require(parameters.back()->shape() == Shape{1}, "the output bias is one value");

    for (Tensor* parameter : parameters) {
        parameter->zeroGrad();
    }
    nn::sum(sdf.evaluate(pointsFrom(probePoints()))).backward();
    double smallest = std::numeric_limits<double>::infinity();
    for (const Tensor* parameter : parameters) {
        require(parameter->hasGrad(), "every parameter receives a gradient on the first step");
        const std::vector<float>& values = parameter->grad();
        double magnitude = 0.0;
        for (const float value : values) {
            require(std::isfinite(value), "every parameter gradient is finite");
            const double size = std::fabs(static_cast<double>(value));
            magnitude = size > magnitude ? size : magnitude;
        }
        require(magnitude > 0.0,
                "every parameter gradient is nonzero, tables and MLP alike, so nothing is "
                "detached from the first step");
        smallest = magnitude < smallest ? magnitude : smallest;
    }
    require(smallest > 0.0, "the weakest parameter still moves");
    std::cout << "      parameter gradient flow: " << parameters.size()
              << " tensors, smallest max |grad| = " << smallest << '\n';
}

// The point of the field: the frozen, zero-residual state is an exact sphere, so the existing
// sampler and extractor must turn it into one closed sphere. Initialization and extraction
// only - no training, no optimizer, no data - and the analytic sphere is used solely to score
// the mesh that came out.
void testSphereExtraction()
{
    HashSdf sdf{HashGridOptions{}, kSeed};
    // Zero the residual's output projection and freeze every leaf: the field is the analytic
    // sphere and evaluate() builds no backward closure at all.
    std::vector<Tensor*> parameters = sdf.parameters();
    *parameters[parameters.size() - 2] = Tensor::zeros(Shape{HashSdf::kHiddenWidth, 1}, true);
    *parameters.back() = Tensor::zeros(Shape{1}, true);
    for (Tensor* parameter : parameters) {
        parameter->setRequiresGrad(false);
    }

    const std::int64_t samplesPerAxis = 24;
    const std::uint32_t blockSize = 8;
    const double voxelSize = 1.0 / static_cast<double>(samplesPerAxis);
    const auto voxelCount =
        static_cast<std::size_t>(samplesPerAxis * samplesPerAxis * samplesPerAxis);

    // One batched evaluation over the 24^3 voxel centers of the unit box.
    std::vector<float> centers(voxelCount * 3, 0.0f);
    for (std::int64_t k = 0; k < samplesPerAxis; ++k) {
        for (std::int64_t j = 0; j < samplesPerAxis; ++j) {
            for (std::int64_t i = 0; i < samplesPerAxis; ++i) {
                const auto slot = static_cast<std::size_t>(
                    i + samplesPerAxis * (j + samplesPerAxis * k));
                centers[slot * 3 + 0] =
                    static_cast<float>((static_cast<double>(i) + 0.5) * voxelSize);
                centers[slot * 3 + 1] =
                    static_cast<float>((static_cast<double>(j) + 0.5) * voxelSize);
                centers[slot * 3 + 2] =
                    static_cast<float>((static_cast<double>(k) + 0.5) * voxelSize);
            }
        }
    }
    const Tensor samples = sdf.evaluate(
        Tensor::fromData(Shape{static_cast<std::int64_t>(voxelCount), 3}, centers));
    require(samples.shape() == Shape{static_cast<std::int64_t>(voxelCount), 1},
            "the batched field returns one signed distance per voxel centre");
    require(!parameters[0]->requiresGrad() && !parameters.back()->requiresGrad(),
            "the frozen leaves carry no gradient");

    // The batch layout is checked against the analytic sphere at every centre and against a
    // single-point evaluate() on a stride of centres, so a transposed or shifted index cannot
    // reach the extraction.
    double worstSample = 0.0;
    for (std::size_t slot = 0; slot < voxelCount; ++slot) {
        const double value =
            static_cast<double>(samples.atLinear(static_cast<std::int64_t>(slot)));
        const double error = std::fabs(value - sphereValue(lengthOf(centers.data() + slot * 3)));
        worstSample = error > worstSample ? error : worstSample;
    }
    require(worstSample <= 1e-6, "every voxel centre holds the analytic sphere value");
    for (std::int64_t slot = 0; slot < static_cast<std::int64_t>(voxelCount); slot += 997) {
        const auto begin = centers.begin() + slot * 3;
        requireNear(
            static_cast<double>(sdf.evaluate(pointsFrom({begin[0], begin[1], begin[2]})).item()),
            static_cast<double>(samples.atLinear(slot)), 1e-6,
            "the batch and a single-point evaluate agree at the same centre");
    }

    // sampleField() asks for a world-space field; the batch is already evaluated, so the bridge
    // is a lookup. The voxel index is rebuilt from the coordinate sampleField passes and the
    // rebuilt centre is compared with it, so a shifted window or a swapped axis cannot pass, and
    // every evaluated centre has to be consumed exactly once.
    std::vector<unsigned char> visited(voxelCount, 0);
    std::size_t lookups = 0;
    const arcmesh::FieldFunction bridged =
        [&samples, &visited, &lookups, samplesPerAxis, voxelSize](double x, double y, double z) {
            const double coordinates[3] = {x, y, z};
            std::int64_t index[3] = {0, 0, 0};
            for (std::int64_t axis = 0; axis < 3; ++axis) {
                index[axis] =
                    static_cast<std::int64_t>(std::floor(coordinates[axis] / voxelSize));
                if (index[axis] < 0 || index[axis] >= samplesPerAxis) {
                    throw std::runtime_error("a sample coordinate is outside the evaluated box");
                }
                const double centre = (static_cast<double>(index[axis]) + 0.5) * voxelSize;
                if (std::fabs(centre - coordinates[axis]) > 1e-12) {
                    throw std::runtime_error(
                        "a sample coordinate is not a voxel centre of the window");
                }
            }
            const auto slot = static_cast<std::size_t>(
                index[0] + samplesPerAxis * (index[1] + samplesPerAxis * index[2]));
            if (visited[slot] != 0) {
                throw std::runtime_error("a voxel centre was sampled twice");
            }
            visited[slot] = 1;
            ++lookups;
            return static_cast<double>(samples.atLinear(static_cast<std::int64_t>(slot)));
        };

    arcmesh::FieldWindow window;
    window.count[0] = static_cast<std::uint32_t>(samplesPerAxis);
    window.count[1] = window.count[0];
    window.count[2] = window.count[0];
    arcmesh::SampleOptions options;
    options.voxelSize = voxelSize;
    options.blockSize = blockSize;
    options.truncationVoxels = 2.0;
    options.mode = arcmesh::SamplingMode::signedDistance;

    const arcmesh::FusionResult field = arcmesh::sampleField(bridged, window, options);
    require(lookups == voxelCount, "sampleField consumed every evaluated centre exactly once");
    require(field.stats.integratedVoxels == voxelCount,
            "every voxel of the closed box carries a sample");
    require(!field.blocks.empty(), "the sampled box allocated blocks");

    const arcmesh::Mesh mesh = arcmesh::extractSurface(field);
    const arcmesh::MeshAudit audit = arcmesh::auditMesh(mesh);
    require(!mesh.triangles.empty(), "the extraction produced triangles");
    require(audit.boundaryEdges == 0, "the sphere mesh has no boundary edge");
    require(audit.nonManifoldEdges == 0, "the sphere mesh has no non-manifold edge");
    require(audit.misorientedEdges == 0, "the sphere mesh is consistently wound");
    require(audit.repeatedIndexTriangles == 0, "no triangle repeats a vertex index");
    require(audit.components == 1, "the sphere extracts as one connected component");
    require(audit.eulerCharacteristic == 2, "a closed sphere has Euler characteristic 2");
    require(audit.signedVolume > 0.0, "outward winding gives a positive signed volume");

    double worstRadius = 0.0;
    for (const arcmesh::MeshVertex& vertex : mesh.vertices) {
        const double x =
            static_cast<double>(vertex.position.x) - static_cast<double>(HashSdf::kCenter);
        const double y =
            static_cast<double>(vertex.position.y) - static_cast<double>(HashSdf::kCenter);
        const double z =
            static_cast<double>(vertex.position.z) - static_cast<double>(HashSdf::kCenter);
        const double error = std::fabs(std::sqrt(x * x + y * y + z * z) - kRadius);
        worstRadius = error > worstRadius ? error : worstRadius;
    }
    const double analyticVolume = 4.0 / 3.0 * std::acos(-1.0) * kRadius * kRadius * kRadius;
    const double volumeError = std::fabs(audit.signedVolume - analyticVolume) / analyticVolume;
    std::cout << "      sphere extraction: " << mesh.vertices.size() << " vertices, "
              << mesh.triangles.size() << " triangles, " << audit.components << " component, Euler "
              << audit.eulerCharacteristic << ", " << audit.boundaryEdges << " boundary edges\n"
              << "      radius max error " << worstRadius << " (bound 0.004), volume "
              << audit.signedVolume << " vs analytic " << analyticVolume << " ("
              << 100.0 * volumeError << "%, bound 6%)\n";
    require(worstRadius <= 0.004, "every vertex is within 0.004 of the analytic radius");
    require(volumeError <= 0.06, "the extracted volume is within 6% of the analytic sphere");
}

void testRejections()
{
    HashSdf sdf{HashGridOptions{}, kSeed};
    const float infinity = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();

    expectThrow<std::domain_error>(
        [&sdf, nan] {
            (void)sdf.spatialGradient(pointsFrom({0.4f, nan, 0.6f}), 1e-3f);
        },
        "a non-finite position is refused before it is shifted");
    expectThrow<std::domain_error>(
        [&sdf, infinity] { (void)sdf.evaluate(pointsFrom({0.4f, 0.5f, infinity})); },
        "a non-finite position is refused by evaluate as well");

    for (const float step : {0.0f, -1e-3f, infinity, nan}) {
        expectThrow<std::invalid_argument>(
            [&sdf, step] { (void)sdf.spatialGradient(pointsFrom({0.4f, 0.5f, 0.6f}), step); },
            "the finite difference step must be finite and positive");
    }

    // A step that rounds away in float32 must be refused instead of returning a zero
    // derivative: the spacing at 0.5 is 2^-24, so 1e-8 is below half an ulp on both sides and
    // both samples land back on the coordinate. The refusal comes from x = 0.5; 0.48 has a
    // finer spacing and would still move, which is why the fixture starts at 0.5.
    expectThrow<std::invalid_argument>(
        [&sdf] { (void)sdf.spatialGradient(pointsFrom({0.5f, 0.52f, 0.48f}), 1e-8f); },
        "an unrepresentably small step is refused, not reported as a zero derivative");
    require(0.5f + 1e-8f == 0.5f && 0.5f - 1e-8f == 0.5f,
            "the refused step really is below the coordinate's resolution");
    require(0.5f + 1e-7f != 0.5f && 0.5f - 1e-7f != 0.5f,
            "one decade wider the samples are distinct float32 numbers");

    // Just above that resolution the call is accepted, so the rejection is about the sampling
    // and not a magic lower bound on the step.
    const Tensor nudged = sdf.spatialGradient(pointsFrom({0.5f, 0.52f, 0.48f}), 1e-7f);
    require(nudged.shape() == Shape{1, 3}, "the accepted small step returns (N, 3)");
    double largest = 0.0;
    for (std::int64_t index = 0; index < nudged.numel(); ++index) {
        require(std::isfinite(nudged.atLinear(index)),
                "the accepted small step gives finite components");
        const double size = std::fabs(static_cast<double>(nudged.atLinear(index)));
        largest = size > largest ? size : largest;
    }
    require(largest > 1e-3, "the accepted small step resolves the field, not zero");
    std::cout << "      smallest accepted step: 1e-07 at 0.5, largest |component| " << largest
              << '\n';

    // The two samples have to stay inside the box: a face-adjacent position with a step that
    // straddles the origin, the upper face exactly, and a step too large for any point.
    expectThrow<std::invalid_argument>(
        [&sdf] { (void)sdf.spatialGradient(pointsFrom({0.0005f, 0.5f, 0.5f}), 1e-3f); },
        "a lower-face position with a straddling step is refused, not clipped");
    expectThrow<std::invalid_argument>(
        [&sdf] { (void)sdf.spatialGradient(pointsFrom({0.5f, 0.5f, 1.0f}), 1e-2f); },
        "an upper-face position is refused");
    expectThrow<std::invalid_argument>(
        [&sdf] { (void)sdf.spatialGradient(pointsFrom({0.5f, 0.5f, 0.5f}), 0.5001f); },
        "a step larger than half the box is refused at the centre");

    // The box, shape and size contract belongs to the encoder, so these come through unchanged.
    expectThrow<std::invalid_argument>(
        [&sdf] { (void)sdf.spatialGradient(pointsFrom({0.2f, 0.5f, 0.5f}), 1.0f); },
        "a position whose samples leave the box is refused");
    expectThrow<std::invalid_argument>(
        [&sdf] { (void)sdf.evaluate(pointsFrom({1.2f, 0.5f, 0.5f})); },
        "a position outside the closed box is refused");
    expectThrow<std::invalid_argument>(
        [&sdf] {
            (void)sdf.evaluate(Tensor::fromData(Shape{2, 2}, {0.5f, 0.5f, 0.5f, 0.5f}));
        },
        "a (N, 2) position tensor is refused");
    expectThrow<std::invalid_argument>([&sdf] { (void)sdf.evaluate(Tensor::zeros(Shape{0, 3})); },
                                       "an empty position tensor is refused");
}

} // namespace

namespace arcmesh::testkit {

void runHashSdfTests()
{
    testDeterministicField();
    std::cout << "PASS seeded sphere-plus-residual field, shape, determinism and finite probes\n";
    testSphereSignAndRadialGradient();
    std::cout << "PASS zero residual reproduces the sphere sign and the outward radial gradient\n";
    testDirectionalGradientThroughTableAndMlp();
    std::cout << "PASS numeric spatial gradient against a finite difference, table and MLP live\n";
    testParameterGradientFlow();
    std::cout << "PASS first-step gradient reaches every table and every MLP tensor\n";
    testSphereExtraction();
    std::cout << "PASS exact sphere warm start extracts one closed watertight component, Euler 2\n";
    testRejections();
    std::cout << "PASS non-finite, step and out-of-box derivative rejections\n";
}

} // namespace arcmesh::testkit
