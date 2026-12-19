#include "geometry/analytic_field.h"
#include "geometry/camera.h"
#include "geometry/exact_consensus.h"
#include "geometry/marching_cubes.h"
#include "geometry/raster.h"
#include "geometry/sweep.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using arcmesh::Camera;
using arcmesh::ExactConsensusOptions;
using arcmesh::ExactViewInput;
using arcmesh::Mesh;
using arcmesh::SweepImage;
using arcmesh::Vec3;

void require(bool condition, std::string_view message)
{
    if (!condition) {
        throw std::runtime_error(std::string(message));
    }
}

template <class Error, class Action>
void expectThrow(Action action, std::string_view message)
{
    bool thrown = false;
    try {
        action();
    } catch (const Error&) {
        thrown = true;
    }
    require(thrown, message);
}

// Unit sphere mesh from the analytic field, the way the texture command builds it.
[[nodiscard]] Mesh sphereMesh(std::uint32_t resolution)
{
    constexpr double kHalfSize = 1.0;
    constexpr std::uint32_t kPaddingVoxels = 2;
    const double voxelSize = 2.0 * kHalfSize /
                             (static_cast<double>(resolution) -
                              2.0 * static_cast<double>(kPaddingVoxels));
    arcmesh::SampleOptions sample;
    sample.voxelSize = voxelSize;
    sample.blockSize = 8;
    sample.truncationVoxels = 2.0;
    const arcmesh::FieldWindow window =
        arcmesh::centeredWindow({0.0, 0.0, 0.0}, resolution, voxelSize);
    const arcmesh::FusionResult field =
        arcmesh::sampleField(arcmesh::sphereField({0.0, 0.0, 0.0}, kHalfSize), window, sample);
    return arcmesh::extractSurface(field);
}

struct Scene {
    std::vector<Camera> cameras;
    std::vector<std::vector<float>> rgbs; // per view, 3 floats per pixel
    std::vector<ExactViewInput> inputs;
};

[[nodiscard]] Scene makeScene()
{
    const Mesh mesh = sphereMesh(48);
    arcmesh::SyntheticRigOptions rig;
    rig.viewCount = 8;
    rig.width = 192;
    rig.height = 192;
    rig.nonrepeatingTexture = true;
    rig.cellsPerUnit = 8.0;
    const auto axes = arcmesh::syntheticAxes(mesh);
    Scene scene;
    scene.cameras = arcmesh::syntheticCameras(mesh, rig);
    for (const Camera& camera : scene.cameras) {
        const arcmesh::LinearImage image = arcmesh::syntheticViewImage(mesh, camera, axes, rig);
        std::vector<float> rgb(static_cast<std::size_t>(image.width) * image.height * 3);
        for (std::size_t i = 0; i < static_cast<std::size_t>(image.width) * image.height; ++i) {
            const float* px = image.pixel(static_cast<std::uint32_t>(i % image.width),
                                          static_cast<std::uint32_t>(i / image.width));
            rgb[i * 3 + 0] = px[0];
            rgb[i * 3 + 1] = px[1];
            rgb[i * 3 + 2] = px[2];
        }
        scene.rgbs.push_back(std::move(rgb));
    }
    for (std::size_t i = 0; i < scene.cameras.size(); ++i) {
        ExactViewInput input;
        input.camera = scene.cameras[i];
        input.image = SweepImage{scene.rgbs[i].data(), scene.cameras[i].width,
                                 scene.cameras[i].height};
        input.minDepth = 1.65;
        input.maxDepth = 4.35;
        scene.inputs.push_back(input);
    }
    return scene;
}

// Analytic camera-z depth of the unit sphere along a pixel ray; NaN when missed.
[[nodiscard]] double truthDepth(const Camera& camera, std::uint32_t x, std::uint32_t y)
{
    const arcmesh::UnprojectedPoint up = arcmesh::unproject(
        camera, static_cast<double>(x), static_cast<double>(y), 1.0);
    if (!up.valid) {
        return std::nan("");
    }
    const Vec3 centre = camera.worldToCamera.center();
    const Vec3 dir = up.world - centre;
    const double a = arcmesh::dot(dir, dir);
    const double b = 2.0 * arcmesh::dot(dir, centre);
    const double c = arcmesh::dot(centre, centre) - 1.0;
    const double disc = b * b - 4.0 * a * c;
    if (disc < 0.0 || a <= 0.0) {
        return std::nan("");
    }
    const double t = (-b - std::sqrt(disc)) / (2.0 * a);
    return t > 0.0 ? t : std::nan("");
}

struct Metrics {
    double coverage = 0.0;    // valid fraction of in-silhouette pixels
    double precision = 0.0;   // valid in-silhouette pixels within 0.1
    double overall = 0.0;     // in-silhouette pixels (valid or not) within 0.1
    double bgValid = 0.0;     // valid fraction outside the silhouette
};

[[nodiscard]] Metrics evaluate(const Scene& scene, const ExactConsensusOptions& options)
{
    const arcmesh::ExactConsensusResult result = arcmesh::runExactConsensus(scene.inputs, options);
    require(result.views.size() == scene.cameras.size(), "one result per view");
    std::size_t silhouette = 0, validSilhouette = 0, correctValid = 0, correctAny = 0;
    std::size_t background = 0, validBackground = 0;
    for (std::size_t v = 0; v < scene.cameras.size(); ++v) {
        const Camera& camera = scene.cameras[v];
        const auto& view = result.views[v];
        require(view.width == camera.width && view.height == camera.height, "result dims");
        for (std::uint32_t y = 0; y < camera.height; ++y) {
            for (std::uint32_t x = 0; x < camera.width; ++x) {
                const double truth = truthDepth(camera, x, y);
                const auto& px = view.pixels[static_cast<std::size_t>(y) * camera.width + x];
                if (std::isfinite(truth)) {
                    ++silhouette;
                    if (px.valid) {
                        ++validSilhouette;
                        if (std::fabs(px.depth - truth) <= 0.1) {
                            ++correctValid;
                        }
                    }
                    if (px.valid && std::fabs(px.depth - truth) <= 0.1) {
                        ++correctAny;
                    }
                } else {
                    ++background;
                    if (px.valid) {
                        ++validBackground;
                    }
                }
            }
        }
    }
    Metrics m;
    m.coverage = silhouette ? static_cast<double>(validSilhouette) / silhouette : 0.0;
    m.precision = validSilhouette
                      ? static_cast<double>(correctValid) / static_cast<double>(validSilhouette)
                      : 0.0;
    m.overall = silhouette ? static_cast<double>(correctAny) / silhouette : 0.0;
    m.bgValid = background ? static_cast<double>(validBackground) / background : 0.0;
    return m;
}

void testExactConsensusOnSphere()
{
    Scene scene = makeScene();
    ExactConsensusOptions options;
    options.planeCount = 128;
    const Metrics m = evaluate(scene, options);
    std::cout << "  exact sphere: coverage " << m.coverage << ", precision " << m.precision
              << ", overall " << m.overall << ", bgValid " << m.bgValid << "\n";
    require(m.coverage >= 0.60, "exact consensus must cover most of the silhouette");
    require(m.precision >= 0.85,
            "exact consensus valid pixels must be mostly within 0.1 of the true depth");
    require(m.bgValid <= 0.03, "background must stay (almost) entirely invalid");
}

void testToleranceMutationsCollapse()
{
    Scene scene = makeScene();
    ExactConsensusOptions options;
    options.planeCount = 128;
    const Metrics baseline = evaluate(scene, options);
    options.tolerance = 0.5; // every colour "agrees": the vote carries no identity
    const Metrics mutated = evaluate(scene, options);
    std::cout << "  tolerance mutation: precision " << baseline.precision << " -> "
              << mutated.precision << "\n";
    require(mutated.precision < baseline.precision - 0.15,
            "widening the tolerance past colour identity must collapse precision");
}

// Lit colour sphere: albedo is a per-channel world-space hash colour, a fixed
// world light shades each point (view-invariant), and every view additionally
// carries its own exposure scalar (auto-exposure/flash variation in real
// captures). The same surface point then has different luminance in different
// views but identical chromaticity (a scalar cancels in normalisation).
// Luminance voting must degrade; chromaticity voting must not.
[[nodiscard]] std::uint64_t splitmix64(std::uint64_t x)
{
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

[[nodiscard]] Scene makeLitColourScene()
{
    const Mesh mesh = sphereMesh(48);
    arcmesh::SyntheticRigOptions rig;
    rig.viewCount = 8;
    rig.width = 192;
    rig.height = 192;
    rig.nonrepeatingTexture = true;
    rig.cellsPerUnit = 8.0;
    Scene scene;
    scene.cameras = arcmesh::syntheticCameras(mesh, rig);
    const Vec3 light = arcmesh::normalized(Vec3{0.5, 0.8, 0.4});
    const double exposure[8] = {1.0, 0.78, 1.18, 0.85, 1.12, 0.90, 1.20, 0.72};
    std::size_t viewIndex = 0;
    for (const Camera& camera : scene.cameras) {
        const double viewExposure = exposure[viewIndex++ % 8];
        std::vector<float> rgb(static_cast<std::size_t>(camera.width) * camera.height * 3, 0.0F);
        for (std::uint32_t y = 0; y < camera.height; ++y) {
            for (std::uint32_t x = 0; x < camera.width; ++x) {
                const double truth = truthDepth(camera, x, y);
                if (!std::isfinite(truth)) {
                    continue;
                }
                const arcmesh::UnprojectedPoint up =
                    arcmesh::unproject(camera, static_cast<double>(x), static_cast<double>(y), truth);
                if (!up.valid) {
                    continue;
                }
                const Vec3 n = arcmesh::normalized(up.world);
                const double shade =
                    0.30 + 0.70 * std::max(0.0, arcmesh::dot(n, light));
                std::uint64_t h = 0x1234567ULL;
                const double cell[3] = {std::floor(up.world.x * 6.0), std::floor(up.world.y * 6.0),
                                        std::floor(up.world.z * 6.0)};
                for (int ax = 0; ax < 3; ++ax) {
                    h = splitmix64(h ^ splitmix64(static_cast<std::uint64_t>(
                        static_cast<std::int64_t>(cell[ax]) + ax * 1000003LL)));
                }
                const std::size_t p = (static_cast<std::size_t>(y) * camera.width + x) * 3;
                std::uint64_t hh = h;
                for (int c = 0; c < 3; ++c) {
                    hh = splitmix64(hh + static_cast<std::uint64_t>(0x1234567 + c * 0x9E3779B9));
                    const double albedo =
                        0.15 + 0.65 * static_cast<double>(hh >> 11) * (1.0 / 9007199254740992.0);
                    rgb[p + static_cast<std::size_t>(c)] =
                        static_cast<float>(std::min(1.0, albedo * shade * viewExposure));
                }
            }
        }
        scene.rgbs.push_back(std::move(rgb));
    }
    for (std::size_t i = 0; i < scene.cameras.size(); ++i) {
        ExactViewInput input;
        input.camera = scene.cameras[i];
        input.image = SweepImage{scene.rgbs[i].data(), scene.cameras[i].width,
                                 scene.cameras[i].height};
        input.minDepth = 1.65;
        input.maxDepth = 4.35;
        scene.inputs.push_back(input);
    }
    return scene;
}

void testChromaOnLitSphere()
{
    Scene scene = makeLitColourScene();
    ExactConsensusOptions lum;
    lum.planeCount = 128;
    const Metrics mL = evaluate(scene, lum);
    ExactConsensusOptions chr;
    chr.planeCount = 128;
    chr.agreementMode = arcmesh::ExactAgreementMode::Chromaticity;
    const Metrics mC = evaluate(scene, chr);
    std::cout << "  lit sphere luminance: coverage " << mL.coverage << ", precision " << mL.precision
              << ", bgValid " << mL.bgValid << "\n";
    std::cout << "  lit sphere chromaticity: coverage " << mC.coverage << ", precision " << mC.precision
              << ", bgValid " << mC.bgValid << "\n";
    require(mC.precision >= 0.80,
            "chromaticity valid pixels on the lit sphere must be mostly within 0.1");
    require(mC.coverage >= 0.50, "chromaticity must cover at least half the silhouette");
    require(mC.bgValid <= 0.03, "chromaticity background must stay (almost) entirely invalid");
    require(mC.precision > mL.precision + 0.20,
            "chromaticity must beat luminance decisively under per-view shading");
}

void testRefusals()
{
    Scene scene = makeScene();
    ExactConsensusOptions options;
    expectThrow<std::invalid_argument>(
        [&] {
            (void)arcmesh::runExactConsensus(
                std::vector<ExactViewInput>{scene.inputs.front()}, options);
        },
        "one view must be refused");
    {
        std::vector<ExactViewInput> bad = scene.inputs;
        bad[0].image.width -= 1;
        expectThrow<std::invalid_argument>(
            [&] { (void)arcmesh::runExactConsensus(bad, options); },
            "image/camera size mismatch must be refused");
    }
    {
        std::vector<ExactViewInput> bad = scene.inputs;
        bad[0].minDepth = 0.0;
        expectThrow<std::invalid_argument>(
            [&] { (void)arcmesh::runExactConsensus(bad, options); },
            "a zero depth range bound must be refused");
    }
}

} // namespace

int main()
{
    try {
        testExactConsensusOnSphere();
        testToleranceMutationsCollapse();
        testChromaOnLitSphere();
        testRefusals();
    } catch (const std::exception& error) {
        std::cerr << "exact_consensus_tests: " << error.what() << '\n';
        return 1;
    }
    std::cout << "exact_consensus_tests: ok\n";
    return 0;
}
