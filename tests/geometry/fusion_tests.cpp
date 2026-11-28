#include "geometry/fusion.h"
#include "geometry/synthetic.h"
#include "testkit/fusion_scene.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using arcmesh::Camera;
using arcmesh::FusionOptions;
using arcmesh::FusionResult;
using arcmesh::FusionView;
using arcmesh::FusionVoxel;
using arcmesh::VoxelClass;
using arcmesh::Vec3;
using namespace arcmesh::testkit;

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

FusionOptions baseOptions()
{
    FusionOptions options;
    options.voxelSize = 0.02;
    options.blockSize = 8;
    options.truncationVoxels = 3.0; // mu = 0.06
    return options;
}

// Single fronto-parallel plane at z = 2: sign convention (positive in front /
// free, negative behind / inside), free-space evidence, unknown cells outside
// the band, and classification stats.
void testPlaneSignsFreeSpaceUnknown()
{
    const Camera cam0 = testCamera(0, 0.0);
    const std::vector<Surface> surfaces{{{0.0, 0.0, 1.0}, 2.0}};
    const auto map = analyticDepthMap(cam0, surfaces);
    const auto options = baseOptions();
    const FusionResult result = arcmesh::fuseViews({fusionView(cam0, map)}, options);
    const double mu = options.truncationVoxels * options.voxelSize;

    require(result.stats.activeBlocks > 0, "Blocks must be allocated along the surface.");
    require(result.stats.depthPixelsUsed == static_cast<std::size_t>(kWidth) * kHeight,
            "All depth pixels used at stride 1.");

    // Sign convention at the plane: voxel centers just in front (s > 0) get
    // positive tsdf, just behind get negative.
    const auto front = arcmesh::voxelAt(result, 0.0, 0.0, 2.0 - 0.5 * mu);
    const auto back = arcmesh::voxelAt(result, 0.0, 0.0, 2.0 + 0.5 * mu);
    const auto onPlane = arcmesh::voxelAt(result, 0.0, 0.0, 2.0);
    require(front.has_value() && back.has_value() && onPlane.has_value(),
            "Band voxels must be allocated.");
    require(front->weight > 0.0f && front->tsdf > 0.0f,
            "Voxel in front of the plane must be integrated with positive tsdf.");
    require(back->weight > 0.0f && back->tsdf < 0.0f,
            "Voxel behind the plane must be integrated with negative tsdf (inside).");
    require(onPlane->weight > 0.0f && std::fabs(onPlane->tsdf) <= 0.5f,
            "Voxel on the plane must be surface-class.");
    const auto frontClass = arcmesh::classifyVoxel(*front, options.surfaceBand, 1);
    const auto backClass = arcmesh::classifyVoxel(*back, options.surfaceBand, 1);
    require(frontClass == VoxelClass::outside || frontClass == VoxelClass::surface,
            "Front voxel is outside/surface.");
    require(backClass == VoxelClass::inside || backClass == VoxelClass::surface,
            "Back voxel is inside/surface.");

    // Free space well in front of the plane: no integration, but free-space
    // evidence from the view's rays.
    const auto freeVoxel = arcmesh::voxelAt(result, 0.0, 0.0, 2.0 - 3.0 * mu);
    require(freeVoxel.has_value(), "Near-front voxel must be allocated (neighbor blocks).");
    require(freeVoxel->weight == 0.0f && freeVoxel->freeCount >= 1,
            "Free-space voxel: no integration weight, but free-space votes.");
    require(arcmesh::classifyVoxel(*freeVoxel, options.surfaceBand, 1) == VoxelClass::free,
            "Free-space voxel classifies free.");

    // Unknown: allocated (neighbor block) but behind the band edge — no
    // integration, no free-space votes.
    const auto unknownVoxel = arcmesh::voxelAt(result, 0.0, 0.0, 2.0 + 3.5 * mu);
    require(unknownVoxel.has_value(), "Behind-band voxel must be allocated.");
    require(unknownVoxel->weight == 0.0f && unknownVoxel->freeCount == 0,
            "Behind-band voxel has no evidence.");
    require(arcmesh::classifyVoxel(*unknownVoxel, options.surfaceBand, 1) == VoxelClass::unknown,
            "Unevidenced voxel must classify unknown, not inside/outside.");

    // Unallocated region: lookup returns nullopt.
    require(!arcmesh::voxelAt(result, 0.0, 0.0, 5.0).has_value(),
            "Far-behind region must not be allocated.");

    require(result.stats.surfaceVoxels > 0, "Surface voxels exist.");
    require(result.stats.freeVoxels > 0, "Free voxels exist.");
    require(result.stats.insideVoxels > 0, "Inside voxels exist.");
    require(result.stats.outsideVoxels > 0, "Outside voxels exist.");
    require(result.stats.unknownVoxels > 0, "Unknown voxels exist.");
    require(result.stats.integratedVoxels > 0 && result.stats.integratedSamples > 0,
            "Integration happened.");
    require(result.stats.freeSpaceSamples > 0, "Free-space evidence recorded.");
    require(result.stats.surfaceVoxels + result.stats.insideVoxels + result.stats.outsideVoxels ==
                result.stats.integratedVoxels,
            "Integrated voxels partition into surface/inside/outside.");
    std::cout << "  plane: blocks " << result.stats.activeBlocks << ", voxels "
              << result.stats.totalVoxels << " (surface " << result.stats.surfaceVoxels
              << ", inside " << result.stats.insideVoxels << ", outside "
              << result.stats.outsideVoxels << ", free " << result.stats.freeVoxels << ", unknown "
              << result.stats.unknownVoxels << "), samples " << result.stats.integratedSamples
              << " + free " << result.stats.freeSpaceSamples << ", " << result.stats.seconds
              << " s\n";
}

// Single-view exactness: one integration per voxel gives T == t and W == w
// exactly; the weight cap min(W + w, Wmax) applies to the effective history
// with a consistent denominator; confidence scales the weight.
void testWeightsCapAndConfidence()
{
    const Camera cam0 = testCamera(0, 0.0);
    const std::vector<Surface> surfaces{{{0.0, 0.0, 1.0}, 2.0}};
    const auto map = analyticDepthMap(cam0, surfaces);
    auto options = baseOptions();
    const double mu = options.truncationVoxels * options.voxelSize;

    // Voxel (0,0,100): center (0.01, 0.01, 2.01), projecting slightly off the
    // principal point, so incidence = z / |center| < 1.
    const double zCenter = 2.0 + 0.5 * options.voxelSize;
    const double xCenter = 0.5 * options.voxelSize;
    const double yCenter = 0.5 * options.voxelSize;
    const double expectedIncidence =
        zCenter / std::sqrt(xCenter * xCenter + yCenter * yCenter + zCenter * zCenter);
    const auto voxel = arcmesh::voxelAt(arcmesh::fuseViews({fusionView(cam0, map)}, options),
                                        0.0, 0.0, zCenter);
    require(voxel.has_value() && voxel->weight > 0.0f, "Voxel integrated.");
    const double expectedT = (2.0 - zCenter) / mu; // s = D - z, t = s/mu
    requireNear(voxel->tsdf, expectedT, 1e-4, "Single-view tsdf equals t exactly.");
    requireNear(voxel->weight, expectedIncidence, 1e-5,
                "Single-view weight is confidence*incidence.");

    // Confidence 0.5 halves the weight.
    std::vector<float> conf(static_cast<std::size_t>(kWidth) * kHeight, 0.5f);
    const FusionView viewConf{cam0, map.data(), conf.data()};
    const auto voxelConf = arcmesh::voxelAt(arcmesh::fuseViews({viewConf}, options), 0.0, 0.0,
                                            zCenter);
    require(voxelConf.has_value(), "Confidence voxel present.");
    requireNear(voxelConf->weight, 0.5 * expectedIncidence, 1e-5, "Confidence scales the weight.");
    requireNear(voxelConf->tsdf, expectedT, 1e-4, "Confidence does not change tsdf.");

    // Weight cap: fuse the same view three times with maxWeight 2. Updates with
    // w = expectedIncidence: W: 0 -> w -> 2w -> min(2w + w, 2) = 2 (w ~ 1);
    // T after the third update: (2w t + w t) / 2 = 1.5 w t.
    auto capped = options;
    capped.maxWeight = 2.0;
    const FusionView view = fusionView(cam0, map);
    const auto voxelCapped =
        arcmesh::voxelAt(arcmesh::fuseViews({view, view, view}, capped), 0.0, 0.0, zCenter);
    require(voxelCapped.has_value(), "Capped voxel present.");
    requireNear(voxelCapped->weight, 2.0, 1e-5, "Weight capped at Wmax.");
    requireNear(voxelCapped->tsdf, 1.5 * expectedIncidence * expectedT, 1e-3,
                "Capped update uses the capped denominator (effective history).");
    std::cout << "  weights: single T " << voxel->tsdf << " W " << voxel->weight << " (incidence "
              << expectedIncidence << "), conf W " << voxelConf->weight << ", capped W "
              << voxelCapped->weight << " T " << voxelCapped->tsdf << '\n';
}

// Determinism: identical inputs give bit-identical fused state.
void testDeterminism()
{
    const Camera cam0 = testCamera(0, 0.0);
    const Camera cam1 = testCamera(1, 0.4);
    const std::vector<Surface> surfaces{{{0.0, 0.0, 1.0}, 2.0}};
    const auto map0 = analyticDepthMap(cam0, surfaces);
    const auto map1 = analyticDepthMap(cam1, surfaces);
    const auto options = baseOptions();
    const FusionResult a = arcmesh::fuseViews({fusionView(cam0, map0), fusionView(cam1, map1)},
                                               options);
    const FusionResult b = arcmesh::fuseViews({fusionView(cam0, map0), fusionView(cam1, map1)},
                                               options);
    require(a.blocks.size() == b.blocks.size(), "Same block count.");
    for (std::size_t i = 0; i < a.blocks.size(); ++i) {
        require(a.blocks[i].key.x == b.blocks[i].key.x && a.blocks[i].key.y == b.blocks[i].key.y &&
                    a.blocks[i].key.z == b.blocks[i].key.z,
                "Block order deterministic.");
        require(a.blocks[i].voxels.size() == b.blocks[i].voxels.size(), "Same voxel count.");
        for (std::size_t v = 0; v < a.blocks[i].voxels.size(); ++v) {
            const auto& x = a.blocks[i].voxels[v];
            const auto& y = b.blocks[i].voxels[v];
            require(x.tsdf == y.tsdf && x.weight == y.weight && x.freeCount == y.freeCount,
                    "Fusion must be bit-deterministic.");
        }
    }
    std::cout << "  determinism: " << a.blocks.size() << " blocks bit-identical\n";
}

// Input validation.
void testInvalidInputs()
{
    const Camera cam0 = testCamera(0, 0.0);
    const std::vector<Surface> surfaces{{{0.0, 0.0, 1.0}, 2.0}};
    const auto map = analyticDepthMap(cam0, surfaces);
    const auto options = baseOptions();
    const FusionView view = fusionView(cam0, map);

    expectThrow<std::invalid_argument>(
        [&] { (void)arcmesh::fuseViews({}, options); }, "Empty views must throw.");
    expectThrow<std::invalid_argument>(
        [&] { (void)arcmesh::fuseViews({{cam0, nullptr, nullptr}}, options); },
        "Null depth map must throw.");
    expectThrow<std::invalid_argument>(
        [&] {
            auto bad = options;
            bad.voxelSize = 0.0;
            (void)arcmesh::fuseViews({view}, bad);
        },
        "voxelSize <= 0 must throw.");
    expectThrow<std::invalid_argument>(
        [&] {
            auto bad = options;
            bad.blockSize = 0;
            (void)arcmesh::fuseViews({view}, bad);
        },
        "blockSize 0 must throw.");
    expectThrow<std::invalid_argument>(
        [&] {
            auto bad = options;
            bad.truncationVoxels = 9.0; // > blockSize 8
            (void)arcmesh::fuseViews({view}, bad);
        },
        "truncationVoxels > blockSize must throw.");
    expectThrow<std::invalid_argument>(
        [&] {
            auto bad = options;
            bad.maxWeight = -1.0;
            (void)arcmesh::fuseViews({view}, bad);
        },
        "maxWeight <= 0 must throw.");
    expectThrow<std::invalid_argument>(
        [&] {
            auto bad = options;
            bad.minIncidence = 2.0;
            (void)arcmesh::fuseViews({view}, bad);
        },
        "minIncidence > 1 must throw.");
    expectThrow<std::invalid_argument>(
        [&] {
            auto bad = options;
            bad.pixelStride = 0;
            (void)arcmesh::fuseViews({view}, bad);
        },
        "pixelStride 0 must throw.");
    expectThrow<std::invalid_argument>(
        [&] {
            Camera bad = cam0;
            bad.worldToCamera.rotation.at(0, 0) = 2.0;
            (void)arcmesh::fuseViews({{bad, map.data(), nullptr}}, options);
        },
        "Non-rotation pose must throw.");
    expectThrow<std::out_of_range>(
        [&] {
            auto bad = options;
            bad.voxelSize = 1e-10; // voxel coords overflow int32
            (void)arcmesh::fuseViews({view}, bad);
        },
        "Voxel coordinate overflow must throw out_of_range.");
}

// Thin rod (radius 1.5 voxels) seen from two views: the rod's voxels must
// survive fusion (integrated, not averaged away), free space in front gets
// evidence, and the unseen back side stays unknown — not inside.
void testThinRodSurvives()
{
    const Camera cam0 = testCamera(0, 0.0);
    const Camera cam1 = testCamera(1, 0.4);
    const double radius = 1.5 * 0.02; // 0.03 world units
    const auto map0 = rodDepthMap(cam0, 0.0, 2.0, radius);
    const auto map1 = rodDepthMap(cam1, 0.0, 2.0, radius);
    const auto options = baseOptions();
    const double mu = options.truncationVoxels * options.voxelSize;
    const FusionResult result =
        arcmesh::fuseViews({fusionView(cam0, map0), fusionView(cam1, map1)}, options);

    // Rod center voxel: behind the rod's front surface along both rays, but
    // inside the truncation band, so both views integrate it.
    const auto center = arcmesh::voxelAt(result, 0.0, 0.0, 2.0);
    require(center.has_value(), "Rod center voxel allocated.");
    require(center->weight > 1.0f,
            "Rod center must be integrated by both views (not erased), W=" +
                std::to_string(center->weight));
    require(center->tsdf < 0.0f, "Rod center is behind the front surface: negative tsdf.");
    const auto centerClass = arcmesh::classifyVoxel(*center, options.surfaceBand, 1);
    require(centerClass == VoxelClass::inside || centerClass == VoxelClass::surface,
            "Rod center is inside/surface.");

    // Free space in front of the rod along a hitting ray.
    const auto freeVoxel = arcmesh::voxelAt(result, 0.0, 0.0, 1.8);
    require(freeVoxel.has_value(), "Front voxel allocated.");
    require(freeVoxel->weight == 0.0f && freeVoxel->freeCount >= 1,
            "Front-of-rod voxel is free with free-space votes, got freeCount " +
                std::to_string(freeVoxel->freeCount));
    require(arcmesh::classifyVoxel(*freeVoxel, options.surfaceBand, 1) == VoxelClass::free,
            "Front-of-rod voxel classifies free.");

    // Behind the rod: no view measures anything there (band edge), so unknown.
    const auto behind = arcmesh::voxelAt(result, 0.0, 0.0, 2.0 + 3.5 * mu);
    require(behind.has_value(), "Behind-rod voxel allocated via neighbor blocks.");
    require(behind->weight == 0.0f && behind->freeCount == 0,
            "Behind-rod voxel has no evidence.");
    require(arcmesh::classifyVoxel(*behind, options.surfaceBand, 1) == VoxelClass::unknown,
            "Unseen back side must stay unknown, not inside.");
    std::cout << "  thin rod: center W " << center->weight << " T " << center->tsdf
              << ", front freeCount " << freeVoxel->freeCount << ", behind unknown\n";
}

// Two planes (near z=1 covering x<0.05, far z=2) from two cameras: the far
// plane in the near plane's shadow still fuses from the other view, and the
// shadowed gap is free space from that view's rays.
void testTwoViewOcclusion()
{
    const Camera cam0 = testCamera(0, 0.0);
    const Camera cam1 = testCamera(1, 0.4);
    const std::vector<Surface> surfaces{{{0.0, 0.0, 1.0}, 1.0, -std::numeric_limits<double>::infinity(), 0.05},
                                        {{0.0, 0.0, 1.0}, 2.0}};
    const auto map0 = analyticDepthMap(cam0, surfaces);
    const auto map1 = analyticDepthMap(cam1, surfaces);
    const auto options = baseOptions();
    const FusionResult result =
        arcmesh::fuseViews({fusionView(cam0, map0), fusionView(cam1, map1)}, options);

    // Far-plane voxel in cam0's occlusion shadow (world x < 0.1 at z = 2):
    // cam0 measures the near plane there (s < -mu, no evidence), cam1 sees the
    // far plane and integrates it.
    const auto farShadow = arcmesh::voxelAt(result, 0.04, 0.0, 2.0);
    require(farShadow.has_value(), "Far shadow voxel allocated.");
    require(farShadow->weight > 0.0f, "Far shadow voxel integrated via cam1.");
    require(std::fabs(farShadow->tsdf) <= 0.6f,
            "Far shadow voxel near zero tsdf, got " + std::to_string(farShadow->tsdf));
    require(arcmesh::classifyVoxel(*farShadow, options.surfaceBand, 1) == VoxelClass::surface,
            "Far shadow voxel is surface.");

    // Near-plane voxel away from the coverage straddle (x = -0.04): both
    // views integrate it.
    const auto near = arcmesh::voxelAt(result, -0.04, 0.0, 1.0);
    require(near.has_value() && near->weight >= 1.5f,
            "Near voxel integrated by both views, W=" + std::to_string(near->weight));
    require(arcmesh::classifyVoxel(*near, options.surfaceBand, 1) == VoxelClass::surface,
            "Near voxel is surface.");

    // Gap voxel in the shadow band but allocated via the far plane's neighbor
    // blocks (z = 1.84): behind cam0's near plane (no evidence), in front of
    // cam1's far plane -> free-space evidence from cam1.
    const auto gap = arcmesh::voxelAt(result, 0.04, 0.0, 1.84);
    require(gap.has_value(), "Gap voxel allocated.");
    require(gap->weight == 0.0f && gap->freeCount >= 1,
            "Occlusion-shadow gap is free space from cam1, not surface/inside.");
    require(arcmesh::classifyVoxel(*gap, options.surfaceBand, 1) == VoxelClass::free,
            "Gap classifies free.");
    std::cout << "  occlusion: far shadow W " << farShadow->weight << " T " << farShadow->tsdf
              << ", near W " << near->weight << ", gap freeCount " << gap->freeCount << '\n';
}

// Tie into the T011 synthetic fixture: fusing the scene's two cameras must
// integrate every grid point's voxel near zero.
void testSyntheticSceneFixture()
{
    arcmesh::TwoCameraOptions sceneOptions;
    sceneOptions.width = kWidth;
    sceneOptions.height = kHeight;
    sceneOptions.focal = kFocal;
    sceneOptions.baseline = 0.2;
    sceneOptions.distance = 2.0;
    sceneOptions.gridX = 9;
    sceneOptions.gridY = 7;
    const auto scene = arcmesh::makeTwoCameraPlaneScene(sceneOptions);
    const std::vector<Surface> surfaces{{{0.0, 0.0, 1.0}, 2.0}};
    const auto map0 = analyticDepthMap(scene.cameras[0], surfaces);
    const auto map1 = analyticDepthMap(scene.cameras[1], surfaces);
    const auto options = baseOptions();
    const FusionResult result = arcmesh::fuseViews(
        {fusionView(scene.cameras[0], map0), fusionView(scene.cameras[1], map1)}, options);
    std::size_t checked = 0;
    for (const auto& point : scene.points) {
        const auto voxel = arcmesh::voxelAt(result, point.x, point.y, point.z);
        require(voxel.has_value(), "Scene point voxel must be allocated.");
        require(voxel->weight > 0.0f, "Scene point voxel must be integrated.");
        require(std::fabs(voxel->tsdf) <= 1.0f,
                "Scene point tsdf within the truncated band, got " +
                    std::to_string(voxel->tsdf));
        ++checked;
    }
    require(checked == scene.points.size(), "All scene points checked.");
    std::cout << "  synthetic fixture: " << checked << " scene points fused near zero\n";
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
        run("plane signs, free space, unknown", testPlaneSignsFreeSpaceUnknown);
        run("weights, cap, confidence", testWeightsCapAndConfidence);
        run("determinism", testDeterminism);
        run("thin rod survives", testThinRodSurvives);
        run("two-view occlusion", testTwoViewOcclusion);
        run("T011 synthetic fixture", testSyntheticSceneFixture);
        run("invalid inputs", testInvalidInputs);
        std::cout << "All fusion tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Fusion test failed: " << error.what() << '\n';
        return 1;
    }
}
