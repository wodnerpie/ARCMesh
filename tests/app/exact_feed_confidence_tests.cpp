// Exact-feed fusion confidence (surface-completeness workstream):
// applyExactSupportConfidence derives per-pixel fusion weights from the
// exact-consensus per-pixel support, so the fused field follows the
// multi-view-agreeing surface. This test locks the derivation rule, the
// invalid-pixel floor, the storage wiring and the input validation at the
// exact seam the fuse stage calls.
#include "exact_feed_confidence.h"

#include "geometry/camera.h"
#include "geometry/sweep.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using arcmesh::Camera;
using arcmesh::SweepPixel;
using arcmesh::app::applyExactSupportConfidence;
using arcmesh::app::surface::DepthMap;

void require(bool condition, std::string_view message)
{
    if (!condition) {
        throw std::runtime_error(std::string(message));
    }
}

void requireNear(double actual, double expected, double tolerance, std::string_view message)
{
    if (!(std::fabs(actual - expected) <= tolerance)) {
        throw std::runtime_error(std::string(message) + " (actual " + std::to_string(actual) +
                                 ", expected " + std::to_string(expected) + ")");
    }
}

Camera camera()
{
    Camera camera;
    camera.width = 2;
    camera.height = 1;
    camera.intrinsics.fx = 1.0;
    camera.intrinsics.fy = 1.0;
    camera.intrinsics.cx = 0.5;
    camera.intrinsics.cy = 0.5;
    return camera;
}

std::vector<SweepPixel> pixels(std::uint32_t supportA, std::uint32_t supportB,
                               bool invalidB)
{
    std::vector<SweepPixel> pixels(2);
    pixels[0].depth = 2.0;
    pixels[0].valid = true;
    pixels[0].support = supportA;
    pixels[1].depth = 0.0;
    pixels[1].valid = !invalidB;
    pixels[1].support = supportB;
    return pixels;
}

void testDerivationAndWiring()
{
    std::vector<SweepPixel> p0 = pixels(6, 2, false);
    std::vector<SweepPixel> p1 = pixels(8, 0, true);
    std::vector<DepthMap> maps;
    maps.push_back(DepthMap{camera(), p0.data(), p0.size(), nullptr});
    maps.push_back(DepthMap{camera(), p1.data(), p1.size(), nullptr});
    std::vector<std::vector<float>> storage;
    applyExactSupportConfidence(maps, storage, 10);

    require(storage.size() == 2, "one confidence array per depth map");
    require(storage[0].size() == 2 && storage[1].size() == 2, "confidence covers every pixel");
    require(maps[0].confidence == storage[0].data(), "map 0 confidence is wired");
    require(maps[1].confidence == storage[1].data(), "map 1 confidence is wired");
    // support / viewCount for valid pixels, 0 for invalid ones.
    requireNear(storage[0][0], 0.6, 1e-6, "support 6 of 10 views");
    requireNear(storage[0][1], 0.2, 1e-6, "support 2 of 10 views");
    requireNear(storage[1][0], 0.8, 1e-6, "support 8 of 10 views");
    requireNear(storage[1][1], 0.0, 1e-9, "invalid pixel gets zero confidence");
    // The depth arrays themselves are untouched.
    require(p0[0].support == 6 && p0[1].support == 2, "support values preserved");
    require(p1[1].valid == false, "validity preserved");
}

void testZeroSupportValidPixel()
{
    // A valid pixel that zero views agreed on still derives (zero weight) -
    // the rule is support/viewCount, not a floor.
    std::vector<SweepPixel> p = pixels(0, 3, false);
    std::vector<DepthMap> maps;
    maps.push_back(DepthMap{camera(), p.data(), p.size(), nullptr});
    std::vector<std::vector<float>> storage;
    applyExactSupportConfidence(maps, storage, 4);
    requireNear(storage[0][0], 0.0, 1e-9, "zero support is zero confidence");
    requireNear(storage[0][1], 0.75, 1e-6, "other pixel still derived");
}

void testSingleViewRun()
{
    std::vector<SweepPixel> p = pixels(1, 1, false);
    std::vector<DepthMap> maps;
    maps.push_back(DepthMap{camera(), p.data(), p.size(), nullptr});
    std::vector<std::vector<float>> storage;
    applyExactSupportConfidence(maps, storage, 1);
    requireNear(storage[0][0], 1.0, 1e-6, "sole view's support fraction is 1");
}

void testEmptyInputRefused()
{
    std::vector<DepthMap> maps;
    std::vector<std::vector<float>> storage;
    bool threw = false;
    try {
        applyExactSupportConfidence(maps, storage, 0);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, "zero viewCount refuses instead of fusing nonsense");
    require(maps.empty() && storage.empty(), "refusal leaves inputs untouched");
}

void testNullDepthRefused()
{
    std::vector<DepthMap> maps;
    maps.push_back(DepthMap{camera(), nullptr, 2, nullptr});
    std::vector<std::vector<float>> storage;
    bool threw = false;
    try {
        applyExactSupportConfidence(maps, storage, 4);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, "a map without pixels refuses");
}

} // namespace

int main()
{
    try {
        testDerivationAndWiring();
        testZeroSupportValidPixel();
        testSingleViewRun();
        testEmptyInputRefused();
        testNullDepthRefused();
    } catch (const std::exception& error) {
        std::cerr << "exact_feed_confidence_tests: " << error.what() << '\n';
        return 1;
    }
    std::cout << "exact_feed_confidence_tests: all passed\n";
    return 0;
}
