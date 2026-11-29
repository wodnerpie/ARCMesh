#include "nn/harness.h"
#include "nn/hash_grid.h"
#include "nn/ops.h"
#include "nn/tensor.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace nn = arcmesh::nn;

using arcmesh::nn::HashGridEncoder;
using arcmesh::nn::HashGridLevel;
using arcmesh::nn::HashGridOptions;
using arcmesh::nn::Shape;
using arcmesh::nn::Tensor;
using arcmesh::testkit::expectThrow;
using arcmesh::testkit::require;
using arcmesh::testkit::requireNear;

// A vertex table that is affine in the integer grid coordinates:
//     table[v][f] = a_f + bx_f * x + by_f * y + bz_f * z
// Trilinear interpolation reproduces that family exactly at every point of the closed
// box, so the expected forward value and its coordinate derivative are closed form and
// do not come from the encoder.
struct AffineTable {
    std::vector<float> a;
    std::vector<float> bx;
    std::vector<float> by;
    std::vector<float> bz;
};

[[nodiscard]] AffineTable affineFixture()
{
    return AffineTable{{1.0f, -0.5f}, {0.25f, -0.125f}, {-0.5f, 0.75f}, {0.75f, 0.25f}};
}

// Writes the dense layout by hand, x + (R+1) * (y + (R+1) * z), deliberately not through
// HashGridEncoder::vertexSlot: the layout is part of what the test checks.
void fillAffine(Tensor& table, std::int64_t resolution, const AffineTable& coefficients)
{
    const auto features = static_cast<std::int64_t>(coefficients.a.size());
    const std::int64_t vertices = resolution + 1;
    require(table.size(0) == vertices * vertices * vertices,
            "a dense level has one row per lattice vertex");
    require(table.size(1) == features, "the table width is featuresPerLevel");
    float* values = table.data();
    for (std::int64_t z = 0; z < vertices; ++z) {
        for (std::int64_t y = 0; y < vertices; ++y) {
            for (std::int64_t x = 0; x < vertices; ++x) {
                const std::int64_t slot = x + vertices * (y + vertices * z);
                for (std::int64_t feature = 0; feature < features; ++feature) {
                    const auto f = static_cast<std::size_t>(feature);
                    values[slot * features + feature] =
                        coefficients.a[f] + coefficients.bx[f] * static_cast<float>(x) +
                        coefficients.by[f] * static_cast<float>(y) +
                        coefficients.bz[f] * static_cast<float>(z);
                }
            }
        }
    }
}

// The affine table evaluated at the grid coordinate g = resolution * p.
[[nodiscard]] double affineAt(const AffineTable& coefficients, std::int64_t feature,
                              double gridX, double gridY, double gridZ)
{
    const auto f = static_cast<std::size_t>(feature);
    return coefficients.a[f] + coefficients.bx[f] * gridX + coefficients.by[f] * gridY +
           coefficients.bz[f] * gridZ;
}

[[nodiscard]] std::vector<float> flatten(const std::vector<std::vector<float>>& rows)
{
    std::vector<float> values;
    values.reserve(rows.size() * 3);
    for (const std::vector<float>& row : rows) {
        values.insert(values.end(), row.begin(), row.end());
    }
    return values;
}

void testDenseAffineInterpolation()
{
    HashGridOptions options;
    options.resolutions = {4};
    options.featuresPerLevel = 2;
    options.maxSlotsPerLevel = 256;
    HashGridEncoder encoder(options, 0x51u);
    require(encoder.levels().size() == 1, "one level was requested");
    require(encoder.featuresPerLevel() == 2, "two features were requested");
    const HashGridLevel& level = encoder.levels()[0];
    require(level.resolution == 4 && level.verticesPerAxis == 5,
            "(4 + 1) vertices per axis on the first level");
    require(level.dense, "5^3 vertices fit the slot cap, so the level is dense");
    require(level.slots == 125, "a dense level has one slot per lattice vertex");
    const auto tables = encoder.parameters();
    require(tables.size() == 1, "one table per level");
    require(tables[0]->shape() == Shape{125, 2}, "the table is (slots, features)");

    const AffineTable coefficients = affineFixture();
    fillAffine(*tables[0], level.resolution, coefficients);

    // Corners, upper faces and interior: the closed box has to be reproduced exactly
    // everywhere, including p = 1, which uses the last cell with fraction 1.
    const std::vector<std::vector<float>> points{
        {0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f},
        {1.0f, 1.0f, 1.0f}, {1.0f, 0.5f, 0.25f}, {0.5f, 1.0f, 0.75f}, {0.3f, 0.6f, 0.9f}};
    Tensor positions =
        Tensor::fromData({static_cast<std::int64_t>(points.size()), 3}, flatten(points));
    const Tensor features = encoder.encode(positions);
    require(features.shape() == Shape{8, 2}, "the encoder returns (N, L * F)");
    const auto resolution = static_cast<double>(level.resolution);
    for (std::size_t sample = 0; sample < points.size(); ++sample) {
        for (std::int64_t feature = 0; feature < 2; ++feature) {
            const std::vector<float>& point = points[sample];
            const double expected =
                affineAt(coefficients, feature, resolution * static_cast<double>(point[0]),
                         resolution * static_cast<double>(point[1]),
                         resolution * static_cast<double>(point[2]));
            requireNear(features.at({static_cast<std::int64_t>(sample), feature}), expected, 1e-5,
                        "affine table at sample " + std::to_string(sample) + " feature " +
                            std::to_string(feature));
        }
    }
}

// The coordinate derivative of an affine table is the same at every interior point:
// d/dp_j of sum_f w_f * (a_f + b_f * R * p_j) is R * sum_f w_f * b_f, so this pins the
// analytic backward pass without a finite difference.
void testAffineCoordinateGradient()
{
    HashGridOptions options;
    options.resolutions = {4};
    options.featuresPerLevel = 2;
    options.maxSlotsPerLevel = 256;
    HashGridEncoder encoder(options, 0x52u);
    const AffineTable coefficients = affineFixture();
    fillAffine(*encoder.parameters()[0], 4, coefficients);

    // A non-uniform linear functional: the two features are weighted with opposite signs,
    // so a lost feature or a swapped level cannot pass.
    const std::vector<float> weights{1.0f, -2.5f};
    Tensor positions = Tensor::fromData({1, 3}, {0.37f, 0.52f, 0.81f}, true);
    const Tensor column = Tensor::fromData({2, 1}, weights);
    Tensor loss = nn::sum(nn::matmul(encoder.encode(positions), column));
    loss.backward();
    require(positions.hasGrad(), "a trainable position receives a gradient");

    const double resolution = 4.0;
    const auto slope = [&weights](const std::vector<float>& slopePerFeature) {
        return static_cast<double>(weights[0]) * static_cast<double>(slopePerFeature[0]) +
               static_cast<double>(weights[1]) * static_cast<double>(slopePerFeature[1]);
    };
    const std::vector<double> expected{resolution * slope(coefficients.bx),
                                       resolution * slope(coefficients.by),
                                       resolution * slope(coefficients.bz)};
    for (std::int64_t axis = 0; axis < 3; ++axis) {
        requireNear(positions.grad()[static_cast<std::size_t>(axis)],
                    expected[static_cast<std::size_t>(axis)], 1e-5,
                    "analytic coordinate gradient on axis " + std::to_string(axis));
    }
}

// One slot for a 33^3 lattice: every corner of every cell collides with every other, so
// the eight corner contributions and both samples have to add into the same row, and the
// coordinate derivative has to cancel because all corners carry the same feature vector.
void testForcedCollision()
{
    HashGridOptions options;
    options.resolutions = {32};
    options.featuresPerLevel = 2;
    options.maxSlotsPerLevel = 1;
    HashGridEncoder encoder(options, 0x33u);
    const HashGridLevel& level = encoder.levels()[0];
    require(!level.dense, "33^3 vertices do not fit one slot, so the level must hash");
    require(level.slots == 1, "one slot was requested");
    const auto tables = encoder.parameters();
    require(tables[0]->shape() == Shape{1, 2}, "the hashed table is (1, features)");

    // Two points in the same cell, both with all eight weights non-zero: (16.5, 16.5, 16.5)
    // and (16.25, 16.75, 16.5) in grid coordinates, i.e. fraction 0.5 and (0.25, 0.75, 0.5).
    Tensor positions = Tensor::fromData({2, 3},
                                        {16.5f / 32.0f, 16.5f / 32.0f, 16.5f / 32.0f,
                                         16.25f / 32.0f, 16.75f / 32.0f, 16.5f / 32.0f},
                                        true);
    Tensor loss = nn::sum(encoder.encode(positions));
    loss.backward();

    // Each sample contributes the sum of its eight weights, which is 1, per feature.
    const std::vector<float>& tableGradient = tables[0]->grad();
    require(tableGradient.size() == 2, "the collided table gradient has one row");
    requireNear(tableGradient[0], 2.0, 1e-5, "both samples add into slot 0, feature 0");
    requireNear(tableGradient[1], 2.0, 1e-5, "both samples add into slot 0, feature 1");

    require(positions.hasGrad(), "a trainable position receives a gradient");
    for (std::int64_t index = 0; index < positions.numel(); ++index) {
        requireNear(positions.grad()[static_cast<std::size_t>(index)], 0.0, 1e-5,
                    "the coordinate derivative vanishes when every corner collides, element " +
                        std::to_string(index));
    }
}

// A textured (seeded random) table with a non-uniform functional, checked against central
// differences on three position components and the three largest table-gradient
// components. The step keeps every point inside its cell, so the analytic value is the
// cell's interior derivative.
void testCentralDifferences()
{
    HashGridEncoder encoder(HashGridOptions{}, 0x7cu);
    const auto tables = encoder.parameters();
    require(encoder.levels().size() == 3, "the default options have three levels");
    require(encoder.levels()[0].dense && !encoder.levels()[1].dense &&
                !encoder.levels()[2].dense,
            "the coarse level is dense and both fine levels hash");
    require(encoder.levels()[0].slots == 125 && encoder.levels()[1].slots == 256,
            "dense levels use one slot per vertex, hashed levels the cap");

    Tensor positions = Tensor::fromData({1, 3}, {0.37f, 0.61f, 0.83f}, true);
    const Tensor column = Tensor::fromData({6, 1}, {1.0f, -0.5f, 0.75f, -1.25f, 0.5f, 1.5f});
    const auto buildLoss = [&]() {
        return nn::sum(nn::matmul(encoder.encode(positions), column));
    };
    const double value = static_cast<double>(buildLoss().item());
    require(std::isfinite(value), "the loss is finite");

    Tensor loss = buildLoss();
    loss.backward();

    const float step = 1e-3f;
    const auto centralDifference = [&](const auto& perturb) {
        perturb(+step);
        const double plus = static_cast<double>(buildLoss().item());
        perturb(-step);
        const double minus = static_cast<double>(buildLoss().item());
        perturb(0.0f);
        return (plus - minus) / (2.0 * static_cast<double>(step));
    };
    double worst = 0.0;
    for (std::int64_t axis = 0; axis < 3; ++axis) {
        const float original = positions.atLinear(axis);
        const double numeric = centralDifference([&](float offset) {
            positions.atMutableLinear(axis) = original + offset;
        });
        const auto analytic = static_cast<double>(positions.grad()[static_cast<std::size_t>(axis)]);
        worst = std::max(worst, std::fabs(analytic - numeric));
        requireNear(analytic, numeric, 1e-3,
                    "central difference of the position on axis " + std::to_string(axis));
    }

    // The largest table-gradient components are the ones a sign or weight error shows up
    // in first, and they are not compared against weight changes.
    struct Entry {
        double magnitude;
        std::size_t level;
        std::int64_t index;
    };
    std::vector<Entry> largest;
    for (std::size_t level = 0; level < tables.size(); ++level) {
        require(tables[level]->hasGrad(),
                "level " + std::to_string(level) + " receives a table gradient");
        const std::vector<float>& gradient = tables[level]->grad();
        for (std::int64_t index = 0; index < tables[level]->numel(); ++index) {
            const auto component = static_cast<std::size_t>(index);
            largest.push_back(
                {std::fabs(static_cast<double>(gradient[component])), level, index});
        }
    }
    std::sort(largest.begin(), largest.end(),
              [](const Entry& a, const Entry& b) { return a.magnitude > b.magnitude; });
    require(!largest.empty() && largest.front().magnitude > 0.0,
            "the table gradient of a textured table is non-zero");
    for (std::size_t chosen = 0; chosen < 3; ++chosen) {
        const Entry entry = largest[chosen];
        Tensor& table = *tables[entry.level];
        const float original = table.atLinear(entry.index);
        const double numeric = centralDifference([&](float offset) {
            table.atMutableLinear(entry.index) = original + offset;
        });
        const auto analytic =
            static_cast<double>(table.grad()[static_cast<std::size_t>(entry.index)]);
        worst = std::max(worst, std::fabs(analytic - numeric));
        requireNear(analytic, numeric, 1e-3,
                    "central difference of table entry " + std::to_string(entry.index) +
                        " on level " + std::to_string(entry.level));
    }
    std::cout << "      central differences, step " << step
              << ", worst |analytic - numeric| " << worst << '\n';
}

void testMetadataDeterminismAndFreezing()
{
    HashGridEncoder first(HashGridOptions{}, 0x91u);
    HashGridEncoder sameSeed(HashGridOptions{}, 0x91u);
    HashGridEncoder otherSeed(HashGridOptions{}, 0x92u);
    require(first.levels().size() == 3, "the defaults have three levels");
    require(first.featuresPerLevel() == 2, "the defaults have two features");
    const std::vector<HashGridLevel>& levels = first.levels();
    const std::int64_t expectedResolutions[] = {4, 8, 16};
    const std::int64_t expectedVertices[] = {5, 9, 17};
    const std::int64_t expectedSlots[] = {125, 256, 256};
    const bool expectedDense[] = {true, false, false};
    for (std::size_t level = 0; level < levels.size(); ++level) {
        require(levels[level].resolution == expectedResolutions[level],
                "resolution of level " + std::to_string(level));
        require(levels[level].verticesPerAxis == expectedVertices[level],
                "lattice width of level " + std::to_string(level));
        require(levels[level].slots == expectedSlots[level],
                "slot count of level " + std::to_string(level));
        require(levels[level].dense == expectedDense[level],
                "address mode of level " + std::to_string(level));
    }

    // The address function is the metadata a device port has to copy: a dense level must
    // match the hand-written bijection, and a hashed level must stay inside its table for
    // every vertex of the lattice.
    const HashGridLevel& denseLevel = levels[0];
    for (std::int64_t z = 0; z < denseLevel.verticesPerAxis; ++z) {
        for (std::int64_t y = 0; y < denseLevel.verticesPerAxis; ++y) {
            for (std::int64_t x = 0; x < denseLevel.verticesPerAxis; ++x) {
                const std::int64_t expected =
                    x + denseLevel.verticesPerAxis * (y + denseLevel.verticesPerAxis * z);
                require(HashGridEncoder::vertexSlot(denseLevel, x, y, z) == expected,
                        "the dense address is the documented bijection");
            }
        }
    }
    for (std::size_t level = 1; level < levels.size(); ++level) {
        const HashGridLevel& hashedLevel = levels[level];
        for (std::int64_t z = 0; z <= hashedLevel.resolution; ++z) {
            for (std::int64_t y = 0; y <= hashedLevel.resolution; ++y) {
                for (std::int64_t x = 0; x <= hashedLevel.resolution; ++x) {
                    const std::int64_t slot = HashGridEncoder::vertexSlot(hashedLevel, x, y, z);
                    require(slot >= 0 && slot < hashedLevel.slots,
                            "a hashed address stays inside the level's table");
                }
            }
        }
    }

    const auto tables = first.parameters();
    require(tables.size() == 3, "one table per level");
    for (std::size_t level = 0; level < tables.size(); ++level) {
        require(tables[level]->shape() == Shape{levels[level].slots, 2},
                "table shape of level " + std::to_string(level));
        require(tables[level]->requiresGrad(), "every table is trainable");
        float largest = 0.0f;
        bool negative = false;
        bool positive = false;
        for (std::int64_t index = 0; index < tables[level]->numel(); ++index) {
            const float entry = tables[level]->atLinear(index);
            largest = std::max(largest, std::fabs(entry));
            negative = negative || entry < 0.0f;
            positive = positive || entry > 0.0f;
        }
        require(largest <= HashGridEncoder::kInitialFeatureScale,
                "the initialisation stays inside the documented scale");
        require(negative && positive, "the initialisation has both signs");
    }

    for (std::size_t level = 0; level < tables.size(); ++level) {
        const Tensor* repeated = sameSeed.parameters()[level];
        const Tensor* different = otherSeed.parameters()[level];
        bool seedChangesTable = false;
        for (std::int64_t index = 0; index < tables[level]->numel(); ++index) {
            require(tables[level]->atLinear(index) == repeated->atLinear(index),
                    "the same seed reproduces a level bit for bit");
            seedChangesTable =
                seedChangesTable || tables[level]->atLinear(index) != different->atLinear(index);
        }
        require(seedChangesTable, "a different seed changes a level");
    }

    // A frozen input is left alone: no gradient buffer is allocated for it.
    Tensor frozen = Tensor::fromData({1, 3}, {0.25f, 0.5f, 0.75f});
    require(!frozen.requiresGrad(), "the fixture point is frozen");
    nn::zeroGrad(tables);
    nn::sum(first.encode(frozen)).backward();
    require(!frozen.hasGrad(), "a frozen input receives no gradient");
    for (const Tensor* table : tables) {
        require(table->hasGrad(), "every trainable table receives a gradient");
    }

    // A frozen table is skipped while the other levels keep their gradient.
    nn::zeroGrad(tables);
    tables[1]->setRequiresGrad(false);
    Tensor trainable = Tensor::fromData({1, 3}, {0.25f, 0.5f, 0.75f}, true);
    nn::sum(first.encode(trainable)).backward();
    require(!tables[1]->hasGrad(), "a frozen table receives no gradient");
    require(tables[0]->hasGrad() && tables[2]->hasGrad(),
            "the unfrozen tables keep their gradient");
    require(trainable.hasGrad(), "a trainable input receives a gradient");
}

[[nodiscard]] HashGridOptions optionsWith(std::vector<std::int64_t> resolutions,
                                          std::int64_t features, std::int64_t slots)
{
    HashGridOptions options;
    options.resolutions = std::move(resolutions);
    options.featuresPerLevel = features;
    options.maxSlotsPerLevel = slots;
    return options;
}

void testRejections()
{
    expectThrow<std::invalid_argument>(
        [] { (void)HashGridEncoder(optionsWith({}, 2, 256), 0x1u); },
        "an empty resolution list must be refused");
    expectThrow<std::invalid_argument>(
        [] { (void)HashGridEncoder(optionsWith({4, 4}, 2, 256), 0x1u); },
        "a repeated resolution must be refused");
    expectThrow<std::invalid_argument>(
        [] { (void)HashGridEncoder(optionsWith({8, 4}, 2, 256), 0x1u); },
        "a decreasing resolution must be refused");
    expectThrow<std::invalid_argument>(
        [] { (void)HashGridEncoder(optionsWith({0, 4}, 2, 256), 0x1u); },
        "a zero resolution must be refused");
    expectThrow<std::invalid_argument>(
        [] { (void)HashGridEncoder(optionsWith({4, 257}, 2, 256), 0x1u); },
        "a resolution above 256 must be refused");
    expectThrow<std::invalid_argument>(
        [] { (void)HashGridEncoder(optionsWith({1, 2, 3, 4, 5, 6, 7, 8, 9}, 2, 256), 0x1u); },
        "nine levels must be refused");
    expectThrow<std::invalid_argument>(
        [] { (void)HashGridEncoder(optionsWith({4}, 0, 256), 0x1u); },
        "zero features must be refused");
    expectThrow<std::invalid_argument>(
        [] { (void)HashGridEncoder(optionsWith({4}, 5, 256), 0x1u); },
        "five features must be refused");
    expectThrow<std::invalid_argument>(
        [] { (void)HashGridEncoder(optionsWith({4}, 2, 0), 0x1u); },
        "zero slots must be refused");
    expectThrow<std::invalid_argument>(
        [] { (void)HashGridEncoder(optionsWith({4}, 2, 4097), 0x1u); },
        "slots above 4096 must be refused");

    HashGridEncoder encoder(HashGridOptions{}, 0x2u);
    expectThrow<std::invalid_argument>([&encoder] { (void)encoder.encode(Tensor()); },
                                       "an undefined position tensor must be refused");
    expectThrow<std::invalid_argument>(
        [&encoder] { (void)encoder.encode(Tensor::zeros(Shape{3})); },
        "rank-1 positions must be refused");
    expectThrow<std::invalid_argument>(
        [&encoder] { (void)encoder.encode(Tensor::zeros(Shape{2, 4})); },
        "four coordinates must be refused");
    expectThrow<std::invalid_argument>(
        [&encoder] { (void)encoder.encode(Tensor::zeros(Shape{0, 3})); },
        "zero positions must be refused");
    expectThrow<std::invalid_argument>(
        [&encoder] {
            (void)encoder.encode(Tensor::fromData({1, 3}, {1.5f, 0.5f, 0.5f}));
        },
        "a coordinate above the unit box must be refused");
    expectThrow<std::invalid_argument>(
        [&encoder] {
            (void)encoder.encode(Tensor::fromData({1, 3}, {0.5f, -0.25f, 0.5f}));
        },
        "a negative coordinate must be refused");
    expectThrow<std::domain_error>(
        [&encoder] {
            (void)encoder.encode(Tensor::fromData(
                {1, 3}, {std::numeric_limits<float>::quiet_NaN(), 0.5f, 0.5f}));
        },
        "a non-finite coordinate must be refused");
    expectThrow<std::domain_error>(
        [&encoder] {
            (void)encoder.encode(Tensor::fromData(
                {1, 3}, {0.5f, std::numeric_limits<float>::infinity(), 0.5f}));
        },
        "an infinite coordinate must be refused");
}

// The parameter handles are public and mutable, so the encoder has to re-check each table
// against its layout before it indexes a raw pointer, and it has to report a non-finite
// feature instead of returning it.
void testMalformedState()
{
    HashGridEncoder encoder(HashGridOptions{}, 0x61u);
    std::vector<Tensor*> tables = encoder.parameters();
    const Tensor points = Tensor::fromData({1, 3}, {0.5f, 0.5f, 0.5f});

    *tables[1] = Tensor::zeros(Shape{4, 2});
    expectThrow<std::invalid_argument>(
        [&encoder, &points] { (void)encoder.encode(points); },
        "a table replaced by a smaller tensor must be refused");
    *tables[1] = Tensor();
    expectThrow<std::invalid_argument>(
        [&encoder, &points] { (void)encoder.encode(points); },
        "an undefined table must be refused");
    *tables[1] = Tensor::zeros(Shape{256, 2}, true);

    // (0.5, 0.5, 0.5) on the 4-cell dense level selects vertex (2, 2, 2), dense row 62,
    // which starts at flat index 62 * featuresPerLevel = 124.
    require(tables[0]->shape() == Shape{125, 2}, "the dense table is unchanged");
    tables[0]->atMutableLinear(124) = std::numeric_limits<float>::infinity();
    expectThrow<std::domain_error>(
        [&encoder, &points] { (void)encoder.encode(points); },
        "a non-finite sampled feature must be refused, not returned");
}

} // namespace

namespace arcmesh::testkit {

void runHashGridTests()
{
    testDenseAffineInterpolation();
    std::cout << "PASS dense trilinear interpolation of an affine table, corners and upper face\n";
    testAffineCoordinateGradient();
    std::cout << "PASS analytic coordinate derivative of the affine table\n";
    testForcedCollision();
    std::cout << "PASS forced collision adds eight corners and cancels the coordinate gradient\n";
    testCentralDifferences();
    std::cout << "PASS central differences for the position and the table on a random table\n";
    testMetadataDeterminismAndFreezing();
    std::cout << "PASS level metadata, seeded init, frozen input and frozen table\n";
    testRejections();
    std::cout << "PASS option caps, shape, size and closed-box range rejections\n";
    testMalformedState();
    std::cout << "PASS replaced or undefined tables and non-finite features are refused\n";
}

} // namespace arcmesh::testkit
