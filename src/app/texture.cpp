#include "colmap/model.h"
#include "dense_common.h"
#include "geometry/analytic_field.h"
#include "geometry/atlas.h"
#include "geometry/bake.h"
#include "geometry/fusion.h"
#include "geometry/glb.h"
#include "geometry/marching_cubes.h"
#include "geometry/metrics.h"
#include "geometry/raster.h"
#include "geometry/sweep.h"
#include "image/pyramid.h"
#include "json_escape.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kPaddingVoxels = 4.0;
constexpr std::uint32_t kMinimumPyramidSize = 32;
// A derived density outside this band is a measurement failure, not a choice: one texel
// per world unit is unusably coarse and a hundred thousand is beyond any source image.
constexpr double kMinimumTexelsPerUnit = 1.0;
constexpr double kMaximumTexelsPerUnit = 100000.0;
// Below this side an atlas is not worth searching under: a chart plus its gutter already
// needs more room than the canvas has, and every probe would lower the density.
constexpr std::uint32_t kMinimumAtlasSide = 64;

struct Options {
    // Analytic input.
    std::string shape;
    std::uint32_t resolution = 64;
    std::uint32_t block = 8;
    // Reconstruction input.
    std::filesystem::path model;
    std::filesystem::path images;
    std::uint64_t reference = 0;
    std::vector<std::uint64_t> sources;
    std::uint32_t planes = 64;
    std::uint32_t patch = 2;
    std::uint32_t minSupport = 1;
    double scale = 0.25;
    double voxel = 0.0;
    double depthMin = 0.0;
    double depthMax = 0.0;
    bool denseGiven = false; // a dense-stereo flag was set, which analytic mode cannot use
    // Synthetic rig for the analytic mode.
    std::uint32_t syntheticViews = 8;
    bool syntheticGiven = false;
    // Atlas and texture. --atlas is the maximum canvas side; --texels-per-unit zero
    // derives the density from the views.
    std::uint32_t atlas = 2048;
    std::uint32_t gutter = 4;
    double texelsPerUnit = 0.0;
    std::filesystem::path output = "texture.glb";
    std::string device = "cpu";
    bool json = false;
};

std::uint64_t parseId(std::wstring_view text, const wchar_t* flag)
{
    try {
        std::size_t used = 0;
        const auto value = std::stoull(std::wstring(text), &used);
        if (used != text.size() || value == 0) {
            throw std::invalid_argument("bad id");
        }
        return value;
    } catch (...) {
        std::wstring message = std::wstring(L"Invalid positive image id for ") + flag;
        throw std::invalid_argument(std::string(message.begin(), message.end()));
    }
}

// A numeric option has to say which option it could not read: the exception std::stoul
// throws on its own names nothing, and a negative count would wrap into a huge value
// instead of being refused.
std::uint32_t parseCount(std::wstring_view flag, const wchar_t* text)
{
    try {
        const std::wstring value(text);
        std::size_t used = 0;
        const auto parsed = std::stoull(value, &used);
        if (used != value.size() || parsed > 0xffffffffull) {
            throw std::invalid_argument("bad count");
        }
        return static_cast<std::uint32_t>(parsed);
    } catch (...) {
        std::wstring message = std::wstring(flag) +
                               L" wants a non-negative integer, got " + std::wstring(text);
        throw std::invalid_argument(std::string(message.begin(), message.end()));
    }
}

double parseNumber(std::wstring_view flag, const wchar_t* text)
{
    try {
        const std::wstring value(text);
        std::size_t used = 0;
        const double parsed = std::stod(value, &used);
        if (used != value.size()) {
            throw std::invalid_argument("bad number");
        }
        return parsed;
    } catch (...) {
        std::wstring message = std::wstring(flag) +
                               L" wants a number, got " + std::wstring(text);
        throw std::invalid_argument(std::string(message.begin(), message.end()));
    }
}

Options parse(int count, wchar_t* const args[])
{
    Options options;
    auto needValue = [&](int& index) -> const wchar_t* {
        if (++index == count) {
            throw std::invalid_argument("Texture option missing its value.");
        }
        return args[index];
    };
    for (int index = 0; index < count; ++index) {
        const std::wstring_view flag = args[index];
        if (flag == L"--json") {
            options.json = true;
        } else if (flag == L"--shape") {
            const std::wstring text = needValue(index);
            options.shape = std::string(text.begin(), text.end());
        } else if (flag == L"--resolution") {
            options.resolution = parseCount(flag, needValue(index));
        } else if (flag == L"--block") {
            options.block = parseCount(flag, needValue(index));
        } else if (flag == L"--model") {
            options.model = needValue(index);
        } else if (flag == L"--images") {
            options.images = needValue(index);
        } else if (flag == L"--reference") {
            options.reference = parseId(needValue(index), L"--reference");
        } else if (flag == L"--sources") {
            const std::wstring text = needValue(index);
            std::size_t start = 0;
            while (start <= text.size()) {
                const auto comma = text.find(L',', start);
                const auto part = text.substr(start, comma == std::wstring::npos
                                                           ? std::wstring::npos
                                                           : comma - start);
                if (!part.empty()) {
                    options.sources.push_back(parseId(part, L"--sources"));
                }
                if (comma == std::wstring::npos) {
                    break;
                }
                start = comma + 1;
            }
        } else if (flag == L"--planes") {
            options.planes = parseCount(flag, needValue(index));
            options.denseGiven = true;
        } else if (flag == L"--patch") {
            options.patch = parseCount(flag, needValue(index));
            options.denseGiven = true;
        } else if (flag == L"--min-support") {
            options.minSupport = parseCount(flag, needValue(index));
            options.denseGiven = true;
        } else if (flag == L"--scale") {
            options.scale = parseNumber(flag, needValue(index));
            options.denseGiven = true;
        } else if (flag == L"--voxel") {
            options.voxel = parseNumber(flag, needValue(index));
            options.denseGiven = true;
        } else if (flag == L"--depth-min") {
            options.depthMin = parseNumber(flag, needValue(index));
            options.denseGiven = true;
        } else if (flag == L"--depth-max") {
            options.depthMax = parseNumber(flag, needValue(index));
            options.denseGiven = true;
        } else if (flag == L"--views") {
            const std::wstring text = needValue(index);
            const std::string value(text.begin(), text.end());
            if (value == "all") {
                throw std::invalid_argument(
                    "--views all is refused: bakeTexture keeps every source view and its "
                    "pyramid resident, so loading every image of a 128-view model is tens of "
                    "gigabytes. Name the views you need with --sources ID[,ID].");
            }
            throw std::invalid_argument(
                "--views accepts only 'all', and that is refused; name the views with "
                "--sources ID[,ID].");
        } else if (flag == L"--atlas") {
            options.atlas = parseCount(flag, needValue(index));
        } else if (flag == L"--gutter") {
            options.gutter = parseCount(flag, needValue(index));
        } else if (flag == L"--texels-per-unit") {
            options.texelsPerUnit = parseNumber(flag, needValue(index));
        } else if (flag == L"--synthetic-views") {
            options.syntheticViews = parseCount(flag, needValue(index));
            options.syntheticGiven = true;
        } else if (flag == L"--output") {
            options.output = needValue(index);
        } else if (flag == L"--device") {
            const std::wstring text = needValue(index);
            options.device = std::string(text.begin(), text.end());
        } else {
            throw std::invalid_argument("Unknown texture option.");
        }
    }

    const bool analytic = !options.shape.empty();
    const bool reconstruction = !options.model.empty() || !options.images.empty() ||
                               options.reference != 0 || !options.sources.empty();
    if (analytic && reconstruction) {
        throw std::invalid_argument(
            "Texture takes one input mode, not both: --shape sphere|box|torus --resolution N or "
            "--model DIR --images DIR --reference ID [--sources ID[,ID]].");
    }
    if (!analytic && !reconstruction) {
        throw std::invalid_argument(
            "Texture requires --shape sphere|box|torus --resolution N [--block N] "
            "[--synthetic-views N] or "
            "--model DIR --images DIRECTORY --reference ID [--sources ID[,ID]] [--planes N] "
            "[--patch N] [--scale S] [--voxel V], with [--atlas N] [--gutter N] "
            "[--texels-per-unit D] [--output PATH.glb] [--json].");
    }
    if (analytic) {
        if (options.shape != "sphere" && options.shape != "box" && options.shape != "torus") {
            throw std::invalid_argument("--shape must be sphere, box or torus.");
        }
        if (options.resolution <= 2 * kPaddingVoxels + 8.0) {
            throw std::invalid_argument("--resolution must be at least 24.");
        }
        if (options.block < 1) {
            throw std::invalid_argument("--block must be at least 1.");
        }
        if (options.denseGiven) {
            throw std::invalid_argument(
                "--planes, --patch, --min-support, --scale, --voxel, --depth-min and --depth-max "
                "describe a reconstruction; the analytic mode has no views.");
        }
        if (options.syntheticViews < 1 || options.syntheticViews > 64) {
            throw std::invalid_argument("--synthetic-views must be between 1 and 64.");
        }
    } else {
        if (options.model.empty() || options.images.empty() || options.reference == 0) {
            throw std::invalid_argument(
                "Texture reconstruction requires --model DIRECTORY --images DIRECTORY "
                "--reference ID.");
        }
        if (std::find(options.sources.begin(), options.sources.end(), options.reference) !=
            options.sources.end()) {
            throw std::invalid_argument(
                "--sources must not repeat the reference id: the reference is loaded on its own "
                "and is held out of the bake so the texture can be measured against it.");
        }
        if (options.planes < 2) {
            throw std::invalid_argument("--planes must be at least 2.");
        }
        if (options.patch > 8) {
            throw std::invalid_argument("--patch must be at most 8.");
        }
        if (!(options.scale > 0.0) || options.scale > 1.0) {
            throw std::invalid_argument("--scale must be in (0, 1].");
        }
        if (options.voxel < 0.0) {
            throw std::invalid_argument("--voxel must be positive or zero (zero derives it).");
        }
        if (options.syntheticGiven) {
            throw std::invalid_argument(
                "--synthetic-views belongs to the analytic mode; a reconstruction bakes from the "
                "images named by --reference and --sources.");
        }
    }
    if (options.atlas < 64 || options.atlas > 8192) {
        throw std::invalid_argument("--atlas must be between 64 and 8192 texels.");
    }
    if (options.gutter > 64) {
        throw std::invalid_argument("--gutter must be at most 64 texels.");
    }
    if (options.texelsPerUnit < 0.0) {
        throw std::invalid_argument(
            "--texels-per-unit must be positive, or zero to derive it from the views.");
    }
    // The occlusion depth map is indexed with the bake view's own camera grid, so it is
    // always rendered on the pyramid base grid: the view's working scale is the only
    // resolution at which the bake can read it, and a separately scaled depth map would
    // describe the view at a resolution it never uses.
    if (options.output.empty()) {
        throw std::invalid_argument("--output must name a GLB file.");
    }
    if (options.device != "cpu") {
        throw std::invalid_argument(
            "--device must be cpu: the texture command runs the CPU sweep so that the bake and "
            "its evaluation stay on one deterministic path.");
    }
    return options;
}

struct ShapeSpec {
    arcmesh::FieldFunction value;
    double halfSize = 1.0;
    double analyticVolume = 0.0;
    std::string parameters;
};

ShapeSpec makeShape(const std::string& name)
{
    if (name == "sphere") {
        const double radius = 1.0;
        return {arcmesh::sphereField({0.0, 0.0, 0.0}, radius), radius,
                4.0 / 3.0 * kPi * radius * radius * radius, "radius 1"};
    }
    if (name == "box") {
        const arcmesh::Vec3 halfExtents{0.8, 0.8, 0.8};
        return {arcmesh::boxField({0.0, 0.0, 0.0}, halfExtents), halfExtents.x,
                8.0 * halfExtents.x * halfExtents.y * halfExtents.z, "half extents 0.8 0.8 0.8"};
    }
    const double major = 0.9;
    const double minor = 0.35;
    return {arcmesh::torusField({0.0, 0.0, 0.0}, major, minor), major + minor,
            2.0 * kPi * kPi * major * minor * minor, "major 0.9 minor 0.35"};
}

// One source view: the pyramid the bake samples and the camera-z depth map the
// occlusion test (and therefore the leakage metric) reads. Both live in the camera
// frame of the working scale, which is the only frame the bake can index. A view is
// either loaded from the model or synthesised by the analytic rig, and everything
// downstream treats them the same.
struct ViewStage {
    arcmesh::Camera camera;
    std::uint64_t id = 0;
    std::vector<float> rgb; // working-scale linear light, released by finalise
    arcmesh::Pyramid pyramid;
    std::vector<arcmesh::SweepPixel> depthMap;
    std::size_t pyramidBytes = 0;

    [[nodiscard]] arcmesh::SweepImage image() const
    {
        return {rgb.data(), camera.width, camera.height};
    }

    // Converts the loaded image into pyramid level zero and renders the depth map.
    // The three-channel buffer is released first so the decoded image and its level
    // zero are never resident together.
    void finalise(const arcmesh::Mesh& mesh)
    {
        std::vector<float> source = std::move(rgb);
        rgb.clear();
        arcmesh::LinearImage base;
        base.width = camera.width;
        base.height = camera.height;
        base.rgba.resize(base.pixelCount() * 4);
        for (std::size_t pixel = 0; pixel < base.pixelCount(); ++pixel) {
            base.rgba[pixel * 4 + 0] = source[pixel * 3 + 0];
            base.rgba[pixel * 4 + 1] = source[pixel * 3 + 1];
            base.rgba[pixel * 4 + 2] = source[pixel * 3 + 2];
            base.rgba[pixel * 4 + 3] = 1.0f;
        }
        std::vector<float>().swap(source);
        pyramid = arcmesh::buildPyramid(std::move(base), kMinimumPyramidSize);
        pyramidBytes = 0;
        for (const auto& entry : pyramid.levels) {
            pyramidBytes += entry.image.rgba.size() * sizeof(float);
        }
        const arcmesh::RenderedView depth = arcmesh::renderUntextured(mesh, camera);
        depthMap.assign(depth.depth.size(), {});
        for (std::size_t pixel = 0; pixel < depthMap.size(); ++pixel) {
            depthMap[pixel].valid = depth.coverage[pixel] != 0;
            depthMap[pixel].depth = depth.depth[pixel];
            depthMap[pixel].inverseDepth =
                depth.depth[pixel] > 0.0 ? 1.0 / depth.depth[pixel] : 0.0;
        }
    }
};

struct Timings {
    double load = 0.0;
    double sweep = 0.0;
    double fusion = 0.0;
    double extract = 0.0;
    double atlas = 0.0;
    double bake = 0.0;
    double evaluate = 0.0;
    double total = 0.0;
};

struct Run {
    Options options;
    std::string mode;
    std::string parameters;
    double voxelSize = 0.0;
    arcmesh::Mesh mesh;
    arcmesh::AtlasLayout layout;
    arcmesh::Texture texture;
    arcmesh::BakeStats bake;
    arcmesh::TextureMetrics metrics;
    std::vector<arcmesh::ViewVisibilityStats> perView;
    std::size_t visibilityStride = 1;
    std::vector<std::uint64_t> viewIds;
    std::vector<std::uint64_t> bakeViewIds;
    std::size_t pyramidBytes = 0;
    std::size_t depthMapPixels = 0;
    std::optional<std::uint64_t> heldOutView;
    std::size_t depthPoints = 0;
    std::size_t syntheticViews = 0;
    bool densityDerived = false;
    double wantedTexelsPerUnit = 0.0;
    double texelsPerUnit = 0.0;
    std::size_t densitySamples = 0;
    double wastedFraction = 0.0;
    std::size_t renderViewId = 0;
    std::size_t renderedPixels = 0;
    std::size_t holePixels = 0;
    std::uint32_t syntheticWidth = 0;
    std::uint32_t syntheticHeight = 0;
    double syntheticCellsPerUnit = 0.0;
    arcmesh::GlbReport glb;
    Timings times;
};

double secondsSince(const std::chrono::steady_clock::time_point& start)
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

ViewStage loadStage(const arcmesh::ColmapModel& model, const arcmesh::ColmapImage& image,
                    const std::filesystem::path& imagesDir, double scale)
{
    arcmesh::app::dense::LevelView level =
        arcmesh::app::dense::loadLevelView(model, image, imagesDir, scale);
    ViewStage stage;
    stage.camera = level.camera;
    stage.id = level.id;
    stage.rgb = std::move(level.rgb);
    return stage;
}

// One synthesised view: the analytic rig's camera plus the albedo image it sees. The
// image is converted to the three-channel working form so that the rest of the pipeline
// cannot tell a synthetic view from a decoded one.
ViewStage syntheticStage(const arcmesh::Mesh& mesh, const arcmesh::Camera& camera,
                         std::array<std::uint8_t, 2> axes,
                         const arcmesh::SyntheticRigOptions& rig)
{
    const arcmesh::LinearImage albedo = arcmesh::syntheticViewImage(mesh, camera, axes, rig);
    ViewStage stage;
    stage.camera = camera;
    stage.id = camera.id;
    stage.rgb.resize(static_cast<std::size_t>(camera.width) * camera.height * 3);
    for (std::size_t pixel = 0; pixel < albedo.pixelCount(); ++pixel) {
        const float* source = albedo.rgba.data() + pixel * 4;
        stage.rgb[pixel * 3 + 0] = source[0];
        stage.rgb[pixel * 3 + 1] = source[1];
        stage.rgb[pixel * 3 + 2] = source[2];
    }
    return stage;
}

arcmesh::Mesh buildAnalyticMesh(const Options& options, double& voxelSize, std::string& parameters,
                                Timings& times)
{
    const ShapeSpec shape = makeShape(options.shape);
    parameters = shape.parameters;
    const double resolution = static_cast<double>(options.resolution);
    voxelSize = 2.0 * shape.halfSize / (resolution - 2.0 * kPaddingVoxels);
    arcmesh::SampleOptions sample;
    sample.voxelSize = voxelSize;
    sample.blockSize = options.block;
    sample.truncationVoxels = 2.0;
    const arcmesh::FieldWindow window =
        arcmesh::centeredWindow({0.0, 0.0, 0.0}, options.resolution, voxelSize);
    const auto start = std::chrono::steady_clock::now();
    const arcmesh::FusionResult field = arcmesh::sampleField(shape.value, window, sample);
    arcmesh::Mesh mesh = arcmesh::extractSurface(field);
    times.extract = secondsSince(start);
    if (mesh.triangles.empty()) {
        throw std::runtime_error("Extraction produced no triangles.");
    }
    return mesh;
}

arcmesh::Mesh buildReconstructionMesh(const Options& options, std::vector<ViewStage>& stages,
                                      const arcmesh::ColmapModel& model,
                                      const arcmesh::ColmapImage& referenceImage,
                                      double& voxelSize, std::size_t& depthPoints,
                                      Timings& times)
{
    // The sweep and the fusion describe the reference view, so its depth map is the
    // geometry input; the colour of the reference is deliberately not baked.
    arcmesh::SweepOptions sweepOptions;
    sweepOptions.planeCount = options.planes;
    sweepOptions.patchRadius = options.patch;
    sweepOptions.minSupport = options.minSupport;
    bool rangeFromSparse = false;
    const arcmesh::DepthRange range = arcmesh::app::dense::resolveDepthRange(
        model, referenceImage, options.depthMin, options.depthMax, rangeFromSparse);
    sweepOptions.minDepth = range.minDepth;
    sweepOptions.maxDepth = range.maxDepth;
    std::vector<arcmesh::SweepSourceView> sweepSources;
    for (std::size_t index = 1; index < stages.size(); ++index) {
        arcmesh::SweepSourceView source;
        source.camera = stages[index].camera;
        source.image = stages[index].image();
        source.occlusionDepth = nullptr;
        sweepSources.push_back(source);
    }
    if (sweepSources.empty()) {
        throw std::runtime_error(
            "The sweep needs at least one source view; pass --sources ID[,ID] with ids other "
            "than the reference.");
    }
    const auto sweepStart = std::chrono::steady_clock::now();
    const arcmesh::SweepResult sweep = arcmesh::sweepPlanes(
        stages.front().camera, stages.front().image(), sweepSources, sweepOptions);
    times.sweep = secondsSince(sweepStart);
    if (sweep.stats.validCount == 0) {
        throw std::runtime_error(
            "The sweep produced no valid depth pixels, so there is no surface to texture.");
    }

    const double focal = 0.5 * (stages.front().camera.intrinsics.fx +
                                stages.front().camera.intrinsics.fy);
    voxelSize = options.voxel;
    if (voxelSize <= 0.0) {
        // Two source pixels at the mean depth of the sweep range, which is the finest
        // voxel that the reference view can still support.
        voxelSize = 2.0 * 0.5 * (range.minDepth + range.maxDepth) / std::max(1.0, focal);
    }
    arcmesh::FusionOptions fusionOptions;
    fusionOptions.voxelSize = voxelSize;
    const arcmesh::FusionView fusionView{stages.front().camera, sweep.pixels.data(), nullptr};
    const auto fusionStart = std::chrono::steady_clock::now();
    const arcmesh::FusionResult field = arcmesh::fuseViews({fusionView}, fusionOptions);
    times.fusion = secondsSince(fusionStart);
    depthPoints = sweep.stats.validCount;

    const auto extractStart = std::chrono::steady_clock::now();
    arcmesh::Mesh mesh = arcmesh::extractSurface(field);
    times.extract = secondsSince(extractStart);
    if (mesh.triangles.empty()) {
        throw std::runtime_error("Marching cubes produced no triangles from the fused volume.");
    }
    return mesh;
}

// Texel density the loaded views can support: the median over the surface they actually
// see of focal / camera-z depth, which is source pixels per world unit at the working
// scale. Sampling the occlusion depth maps means the measurement covers the surface the
// bake will sample, not the whole mesh including whatever is hidden. A density above this
// bakes texels that can only interpolate between source pixels.
[[nodiscard]] double derivedTexelsPerUnit(const std::vector<ViewStage>& stages,
                                          std::size_t& sampleCount)
{
    std::vector<double> densities;
    for (const auto& stage : stages) {
        if (stage.depthMap.empty() || stage.camera.width == 0) {
            continue;
        }
        const double focal = 0.5 * (stage.camera.intrinsics.fx + stage.camera.intrinsics.fy);
        const std::uint32_t stride = std::max<std::uint32_t>(1, stage.camera.width / 128);
        for (std::uint32_t y = 0; y < stage.camera.height; y += stride) {
            for (std::uint32_t x = 0; x < stage.camera.width; x += stride) {
                const arcmesh::SweepPixel& pixel =
                    stage.depthMap[static_cast<std::size_t>(y) * stage.camera.width + x];
                if (pixel.valid && pixel.depth > 0.0) {
                    densities.push_back(focal / pixel.depth);
                }
            }
        }
    }
    sampleCount = densities.size();
    if (densities.empty()) {
        return 0.0;
    }
    std::sort(densities.begin(), densities.end());
    const double position = 0.5 * static_cast<double>(densities.size() - 1);
    const auto lower = static_cast<std::size_t>(std::floor(position));
    const auto upper = std::min(lower + 1, densities.size() - 1);
    const double fraction = position - static_cast<double>(lower);
    return densities[lower] * (1.0 - fraction) + densities[upper] * fraction;
}

std::vector<uint64_t> collectViewIds(const std::vector<ViewStage>& stages)
{
    std::vector<uint64_t> ids;
    ids.reserve(stages.size());
    for (const auto& stage : stages) {
        ids.push_back(stage.id);
    }
    return ids;
}

std::vector<arcmesh::BakeSourceView> makeSourceViews(const std::vector<ViewStage>& stages,
                                                    std::size_t first)
{
    std::vector<arcmesh::BakeSourceView> views;
    views.reserve(stages.size() - std::min(first, stages.size()));
    for (std::size_t index = first; index < stages.size(); ++index) {
        const ViewStage& stage = stages[index];
        arcmesh::BakeSourceView view;
        view.camera = stage.camera;
        view.pyramid = &stage.pyramid;
        view.depthMap = stage.depthMap.empty() ? nullptr : stage.depthMap.data();
        view.confidence = nullptr;
        view.exposureScale = 1.0;
        views.push_back(view);
    }
    return views;
}

void writeText(const Run& run)
{
    const Options& options = run.options;
    std::cout << "Texture (CPU): " << run.mode << " input";
    if (run.mode == "analytic") {
        std::cout << ", shape " << options.shape << " (" << run.parameters << ") at resolution "
                  << options.resolution;
    } else {
        std::cout << ", model " << options.model.string() << ", images " << options.images.string()
                  << ", reference image " << options.reference;
    }
    std::cout << "\n  Working scale " << options.scale << " (voxel size " << run.voxelSize << ")";
    if (run.syntheticViews != 0) {
        std::cout << "\n  Synthetic rig: " << run.syntheticViews << " views of "
                  << run.syntheticWidth << 'x' << run.syntheticHeight << ", "
                  << run.syntheticCellsPerUnit << " checkerboard cells per world unit";
    }
    std::cout << "\n  Mesh: vertices " << run.mesh.vertices.size() << ", triangles "
              << run.mesh.triangles.size() << "\n"
              << "  Atlas: " << run.layout.width << 'x' << run.layout.height << " texels, "
              << run.layout.charts.size() << " charts, " << run.layout.duplicateVertices
              << " duplicated vertices, gutter " << run.layout.gutter << ", coverage "
              << run.layout.coverage << ", distortion max " << run.layout.maxDistortion
              << " mean " << run.layout.meanDistortion << "\n"
              << "  Density: " << run.texelsPerUnit << " texels per world unit ("
              << (run.densityDerived ? "derived from " + std::to_string(run.densitySamples) +
                                           " surface samples"
                                     : "given by --texels-per-unit")
              << ", asked " << run.wantedTexelsPerUnit << "), wasted atlas fraction "
              << run.wastedFraction << "\n"
              << "  Charting: " << arcmesh::describeCharting(run.layout) << "\n"
              << "  Source views: " << run.viewIds.size() << " loaded";
    for (const auto id : run.viewIds) {
        std::cout << ' ' << id;
    }
    std::cout << " (" << run.pyramidBytes / (1024.0 * 1024.0) << " MiB of pyramids, "
              << run.depthMapPixels << " occlusion depth pixels on the pyramid base grid), "
              << run.bakeViewIds.size()
              << " baked the atlas";
    if (run.heldOutView.has_value()) {
        std::cout << ", " << *run.heldOutView << " held out";
    }
    std::cout << '\n'
              << "  Bake: texels " << run.bake.texels << ", valid " << run.bake.validTexels
              << ", gutter " << run.bake.gutterTexels << ", no view " << run.bake.noViewTexels
              << ", rejected frustum " << run.bake.rejectedFrustum << ", backface "
              << run.bake.rejectedBackface << ", occluded " << run.bake.rejectedOccluded
              << ", disagreement " << run.bake.rejectedDisagreement << ", seam error "
              << run.bake.seamColourErrorBefore << " -> " << run.bake.seamColourError << "\n"
              << "  Evaluation: coverage of triangle texels "
              << run.metrics.coverageFractionOfTexelsInsideTriangles << " ("
              << run.metrics.observedTexels << " of " << run.metrics.triangleTexels
              << "), rect fill " << run.metrics.rectFillFraction << " ("
              << run.metrics.rectangleTexels << " rect texels, " << run.metrics.observedTexels
              << " observed, atlas coverage " << run.metrics.coverage
              << "), samples/texel " << run.metrics.meanSampleCount
              << ", footprint " << run.metrics.meanTexelFootprint << " source px/texel, "
                 "distortion max "
              << run.metrics.chartDistortionMax << " mean " << run.metrics.chartDistortionMean
              << " over the measured triangles (" << run.metrics.distortionExcludedTriangles
              << " under one square texel excluded)\n"
              << "  Seams: " << run.metrics.seamSamples << " pairs, error mean "
              << run.metrics.seamErrorMean << ", p95 " << run.metrics.seamErrorP95 << ", max "
              << run.metrics.seamErrorMax << "; leakage " << run.metrics.leakedTexels << " ("
              << run.metrics.leakedTexelsFromOcclusion << " from occlusion, "
              << 100.0 * run.metrics.leakageFraction << "% of observed texels); sharpness ratio "
              << run.metrics.sharpnessRatio << " over " << run.metrics.sharpnessPairs
              << " texel pairs\n";
    if (run.heldOutView.has_value()) {
        std::cout << "  Held-out image " << *run.heldOutView << ": " << run.metrics.heldOutPixels
                  << " pixels, PSNR " << run.metrics.heldOutPsnr << " dB (sRGB luminance), SSIM "
                  << run.metrics.heldOutSsim << ", mean absolute error "
                  << run.metrics.heldOutMeanAbsError << "\n";
    } else {
        std::cout << "  Held-out image: none (no image was kept out of the bake)\n";
    }
    std::cout << "  Render check from view " << run.renderViewId << ": " << run.renderedPixels
              << " covered pixels, " << run.holePixels
              << " magenta (a hole a consumer would see)\n";
    std::cout << "  Per-view visibility ("
              << (run.visibilityStride == 1
                      ? std::string("every texel centre")
                      : "every " + std::to_string(run.visibilityStride) + "th texel centre")
              << "):";
    for (const auto& view : run.perView) {
        std::cout << "\n    view " << view.viewId << ": tested " << view.tested << ", accepted "
                  << view.accepted << ", frustum " << view.rejectedFrustum << ", backface "
                  << view.rejectedBackface << ", occluded-depth "
                  << view.rejectedOccludedByDepth << ", occluded-mesh "
                  << view.rejectedOccludedByMesh << ", chosen " << view.chosenByBake
                  << ", chosen-but-hidden " << view.chosenButHidden;
    }
    std::cout << "\n  GLB: " << options.output.string() << " (" << run.glb.bytes << " bytes, "
              << run.glb.vertices << " vertices, " << run.glb.triangles << " triangles, texture "
              << run.glb.textureWidth << 'x' << run.glb.textureHeight << ", PNG "
              << run.glb.pngBytes << " bytes, "
              << (run.glb.indicesUint16 ? "uint16" : "uint32") << " indices)";
    const std::string atlasGrowth = arcmesh::describeAtlasGrowth(run.layout);
    if (!atlasGrowth.empty()) {
        std::cout << "\n    warning: " << atlasGrowth;
    }
    // A triangle under one texel is not resolved by the atlas: the bake averages it into a
    // neighbour, and its distortion cannot be measured. Half the surface at that resolution
    // means the atlas size, not the charting, is what limits the result.
    const std::uint32_t subTexel = run.layout.charting.subTexelTriangles;
    if (subTexel > 0 && 2u * subTexel > run.layout.triangles.size()) {
        std::cout << "\n    warning: " << subTexel << " of " << run.layout.triangles.size()
                  << " triangles are under one texel at " << run.layout.width << 'x'
                  << run.layout.height << " (" << run.layout.texelsPerUnit
                  << " texels per unit); the atlas cannot resolve this surface, so a larger "
                     "--atlas is what this reconstruction needs";
    }
    for (const auto& warning : run.glb.warnings) {
        std::cout << "\n    warning: " << warning;
    }
    std::cout << "\n  Time: load " << run.times.load << " s, sweep " << run.times.sweep
              << " s, fusion " << run.times.fusion << " s, extraction " << run.times.extract
              << " s, atlas " << run.times.atlas << " s, bake " << run.times.bake
              << " s, evaluation " << run.times.evaluate << " s, total " << run.times.total
              << " s\n"
              << std::flush;
}

void writeJson(const Run& run)
{
    using arcmesh::app::writeJsonText;
    const Options& options = run.options;
    std::cout << "{\"schema_version\":1,\"stage\":\"t022_texture\",\"mode\":";
    writeJsonText(std::cout, run.mode);
    std::cout << ",\"compiler\":";
    writeJsonText(std::cout, ARCMESH_COMPILER);
    std::cout << ",\"build_type\":";
    writeJsonText(std::cout, ARCMESH_BUILD_TYPE);
    std::cout << ",\"input\":{";
    if (run.mode == "analytic") {
        std::cout << "\"shape\":";
        writeJsonText(std::cout, options.shape);
        std::cout << ",\"parameters\":";
        writeJsonText(std::cout, run.parameters);
        std::cout << ",\"resolution\":" << options.resolution << ",\"block\":" << options.block;
    } else {
        std::cout << "\"model\":";
        writeJsonText(std::cout, options.model.string());
        std::cout << ",\"images\":";
        writeJsonText(std::cout, options.images.string());
        std::cout << ",\"reference\":" << options.reference << ",\"sources\":[";
        for (std::size_t index = 0; index < options.sources.size(); ++index) {
            if (index != 0) {
                std::cout << ',';
            }
            std::cout << options.sources[index];
        }
        std::cout << "],\"planes\":" << options.planes << ",\"patch\":" << options.patch
                  << ",\"min_support\":" << options.minSupport
                  << ",\"depth_pixels\":" << run.depthPoints;
    }
    std::cout << ",\"scale\":" << options.scale << ",\"voxel_size\":" << run.voxelSize
              << ",\"synthetic_views\":" << run.syntheticViews
              << ",\"synthetic\":{\"width\":" << run.syntheticWidth
              << ",\"height\":" << run.syntheticHeight
              << ",\"cells_per_unit\":" << run.syntheticCellsPerUnit << "}}"
              << ",\"options\":{\"atlas\":" << options.atlas << ",\"gutter\":" << options.gutter
              << ",\"device\":";
    writeJsonText(std::cout, options.device);
    std::cout << "},\"mesh\":{\"vertices\":" << run.mesh.vertices.size() << ",\"triangles\":"
              << run.mesh.triangles.size() << "},\"atlas\":{\"width\":" << run.layout.width
              << ",\"height\":" << run.layout.height << ",\"charts\":" << run.layout.charts.size()
              << ",\"duplicate_vertices\":" << run.layout.duplicateVertices
              << ",\"gutter\":" << run.layout.gutter << ",\"coverage\":" << run.layout.coverage
              << ",\"texels_per_unit\":" << run.layout.texelsPerUnit
              << ",\"density_derived\":" << (run.densityDerived ? "true" : "false")
              << ",\"wanted_texels_per_unit\":" << run.wantedTexelsPerUnit
              << ",\"density_samples\":" << run.densitySamples
              << ",\"atlas_cap\":" << options.atlas
              << ",\"wasted_fraction\":" << run.wastedFraction
              << ",\"max_distortion\":" << run.layout.maxDistortion
              << ",\"mean_distortion\":" << run.layout.meanDistortion
              << ",\"flipped_triangles\":" << run.layout.flippedTriangles
              << ",\"requested_width\":" << run.layout.requestedAtlasSize
              << ",\"grew\":" << (run.layout.width > run.layout.requestedAtlasSize ? "true" : "false")
              << ",\"charting\":{\"grown\":" << run.layout.charting.grown
              << ",\"merged\":" << run.layout.charting.merged
              << ",\"cone_degrees\":" << run.layout.charting.coneDegrees
              << ",\"cone_refusals\":" << run.layout.charting.coneRefusals
              << ",\"taken_refusals\":" << run.layout.charting.takenRefusals
              << ",\"nonmanifold_edges\":" << run.layout.charting.nonManifoldEdges
              << ",\"cone_splits\":" << run.layout.charting.coneSplits
              << ",\"distortion_splits\":" << run.layout.charting.distortionSplits
              << ",\"inversion_splits\":" << run.layout.charting.inversionSplits
              << ",\"topology_splits\":" << run.layout.charting.topologySplits
              << ",\"max_chart_triangles\":" << run.layout.charting.maxChartTriangles
              << ",\"mean_chart_triangles\":" << run.layout.charting.meanChartTriangles
              << ",\"seam_edges\":" << run.layout.charting.seamEdges
              << ",\"seam_vertices\":" << run.layout.charting.seamVertices
              << ",\"sub_texel_triangles\":" << run.layout.charting.subTexelTriangles
              << ",\"degenerate_triangles\":" << run.layout.charting.degenerateTriangles
              << ",\"text\":";
    const std::string chartingText = arcmesh::describeCharting(run.layout);
    writeJsonText(std::cout, chartingText);
    std::cout << "}"
              << "}"
              << ",\"views\":{\"loaded\":" << run.viewIds.size() << ",\"ids\":[";
    for (std::size_t index = 0; index < run.viewIds.size(); ++index) {
        if (index != 0) {
            std::cout << ',';
        }
        std::cout << run.viewIds[index];
    }
    std::cout << "],\"baked\":" << run.bakeViewIds.size() << ",\"bake_ids\":[";
    for (std::size_t index = 0; index < run.bakeViewIds.size(); ++index) {
        if (index != 0) {
            std::cout << ',';
        }
        std::cout << run.bakeViewIds[index];
    }
    std::cout << "],\"pyramid_bytes\":" << run.pyramidBytes
              << ",\"depth_map_pixels\":" << run.depthMapPixels << ",\"visibility_stride\":"
              << run.visibilityStride << "},\"bake\":{\"texels\":" << run.bake.texels
              << ",\"valid_texels\":" << run.bake.validTexels
              << ",\"gutter_texels\":" << run.bake.gutterTexels
              << ",\"no_view_texels\":" << run.bake.noViewTexels
              << ",\"rejected_frustum\":" << run.bake.rejectedFrustum
              << ",\"rejected_backface\":" << run.bake.rejectedBackface
              << ",\"rejected_occluded\":" << run.bake.rejectedOccluded
              << ",\"rejected_disagreement\":" << run.bake.rejectedDisagreement
              << ",\"mean_sample_count\":" << run.bake.meanSampleCount
              << ",\"mean_texel_footprint\":" << run.bake.meanTexelFootprint
              << ",\"seam_colour_error\":" << run.bake.seamColourError
              << ",\"seam_colour_error_before\":" << run.bake.seamColourErrorBefore
              << ",\"seconds\":" << run.bake.seconds << '}'
              << ",\"per_view\":[";
    for (std::size_t index = 0; index < run.perView.size(); ++index) {
        const auto& view = run.perView[index];
        if (index != 0) {
            std::cout << ',';
        }
        std::cout << "{\"id\":" << view.viewId << ",\"tested\":" << view.tested
                  << ",\"accepted\":" << view.accepted
                  << ",\"rejected_frustum\":" << view.rejectedFrustum
                  << ",\"rejected_backface\":" << view.rejectedBackface
                  << ",\"rejected_occluded_by_depth\":" << view.rejectedOccludedByDepth
                  << ",\"rejected_occluded_by_mesh\":" << view.rejectedOccludedByMesh
                  << ",\"chosen_by_bake\":" << view.chosenByBake
                  << ",\"disagreement\":" << view.chosenButHidden << '}';
    }
    std::cout << "],\"metrics\":{\"coverage\":" << run.metrics.coverage
              << ",\"triangle_coverage_fraction\":"
              << run.metrics.coverageFractionOfTexelsInsideTriangles
              << ",\"rect_fill_fraction\":" << run.metrics.rectFillFraction
              << ",\"observed_texels\":" << run.metrics.observedTexels
              << ",\"triangle_texels\":" << run.metrics.triangleTexels
              << ",\"rect_texels\":" << run.metrics.rectangleTexels
              << ",\"mean_sample_count\":" << run.metrics.meanSampleCount
              << ",\"mean_texel_footprint\":" << run.metrics.meanTexelFootprint
              << ",\"chart_distortion_max\":" << run.metrics.chartDistortionMax
              << ",\"chart_distortion_mean\":" << run.metrics.chartDistortionMean
              << ",\"chart_distortion_excluded_triangles\":"
              << run.metrics.distortionExcludedTriangles
              << ",\"seam_samples\":" << run.metrics.seamSamples
              << ",\"seam_error_mean\":" << run.metrics.seamErrorMean
              << ",\"seam_error_p95\":" << run.metrics.seamErrorP95
              << ",\"seam_error_max\":" << run.metrics.seamErrorMax
              << ",\"leaked_texels\":" << run.metrics.leakedTexels
              << ",\"leaked_texels_from_occlusion\":" << run.metrics.leakedTexelsFromOcclusion
              << ",\"leakage_fraction\":" << run.metrics.leakageFraction
              << ",\"sharpness_ratio\":" << run.metrics.sharpnessRatio
              << ",\"sharpness_pairs\":" << run.metrics.sharpnessPairs
              << ",\"seconds\":" << run.metrics.seconds << '}'
              << ",\"held_out\":";
    if (run.heldOutView.has_value()) {
        std::cout << "{\"view\":" << *run.heldOutView << ",\"pixels\":" << run.metrics.heldOutPixels
                  << ",\"psnr\":" << run.metrics.heldOutPsnr
                  << ",\"ssim\":" << run.metrics.heldOutSsim
                  << ",\"mean_abs_error\":" << run.metrics.heldOutMeanAbsError
                  << ",\"space\":\"sRGB-encoded luminance\"}";
    } else {
        std::cout << "null";
    }
    std::cout << ",\"render_check\":{\"view\":" << run.renderViewId
              << ",\"covered_pixels\":" << run.renderedPixels
              << ",\"hole_pixels\":" << run.holePixels << '}';
    std::cout << ",\"glb\":{\"path\":";
    writeJsonText(std::cout, options.output.string());
    std::cout << ",\"bytes\":" << run.glb.bytes << ",\"vertices\":" << run.glb.vertices
              << ",\"triangles\":" << run.glb.triangles
              << ",\"texture_width\":" << run.glb.textureWidth
              << ",\"texture_height\":" << run.glb.textureHeight
              << ",\"png_bytes\":" << run.glb.pngBytes << ",\"indices_uint16\":"
              << (run.glb.indicesUint16 ? "true" : "false") << ",\"warnings\":[";
    for (std::size_t index = 0; index < run.glb.warnings.size(); ++index) {
        if (index != 0) {
            std::cout << ',';
        }
        writeJsonText(std::cout, run.glb.warnings[index]);
    }
    std::cout << "]},\"seconds\":{\"load\":" << run.times.load << ",\"sweep\":" << run.times.sweep
              << ",\"fusion\":" << run.times.fusion << ",\"extraction\":" << run.times.extract
              << ",\"atlas\":" << run.times.atlas << ",\"bake\":" << run.times.bake
              << ",\"evaluation\":" << run.times.evaluate << ",\"total\":" << run.times.total
              << "}}\n"
              << std::flush;
    if (!std::cout) {
        throw std::runtime_error("Could not write the texture diagnostic.");
    }
}

Run execute(const Options& options)
{
    Run run;
    run.options = options;
    const auto totalStart = std::chrono::steady_clock::now();
    std::vector<ViewStage> stages;
    std::optional<arcmesh::ColmapModel> model;
    std::optional<arcmesh::ColmapImage> referenceImage;
    if (!options.shape.empty()) {
        run.mode = "analytic";
        run.mesh = buildAnalyticMesh(options, run.voxelSize, run.parameters, run.times);
        // The analytic shapes come from a field, not from images, so the rig supplies the
        // cameras and a world-space albedo. A view's occlusion depth map is rendered from
        // the same camera by finalise(), which is why the rig only has to produce colours.
        const auto rigStart = std::chrono::steady_clock::now();
        arcmesh::SyntheticRigOptions rig;
        rig.viewCount = options.syntheticViews;
        const auto axes = arcmesh::syntheticAxes(run.mesh);
        const auto cameras = arcmesh::syntheticCameras(run.mesh, rig);
        for (const auto& camera : cameras) {
            stages.push_back(syntheticStage(run.mesh, camera, axes, rig));
        }
        run.syntheticViews = cameras.size();
        run.syntheticWidth = rig.width;
        run.syntheticHeight = rig.height;
        run.syntheticCellsPerUnit = rig.cellsPerUnit;
        run.times.load += secondsSince(rigStart);
    } else {
        run.mode = "reconstruction";
        run.parameters = "colmap";
        const auto loadStart = std::chrono::steady_clock::now();
        model = arcmesh::loadColmapTextModel(options.model);
        const auto referenceIt = model->images.find(options.reference);
        if (referenceIt == model->images.end()) {
            throw std::runtime_error("The model has no image with the reference id.");
        }
        referenceImage = referenceIt->second;
        std::vector<std::uint64_t> loadOrder;
        loadOrder.push_back(options.reference);
        for (const auto id : options.sources) {
            const auto it = model->images.find(id);
            if (it == model->images.end()) {
                throw std::runtime_error("The model has no image with source id " +
                                         std::to_string(id) + ".");
            }
            loadOrder.push_back(id);
        }
        stages.reserve(loadOrder.size());
        for (const auto id : loadOrder) {
            stages.push_back(loadStage(*model, model->images.at(id), options.images, options.scale));
        }
        run.times.load = secondsSince(loadStart);
        run.mesh = buildReconstructionMesh(options, stages, *model, *referenceImage, run.voxelSize,
                                           run.depthPoints, run.times);
    }

    // From here on the mesh is frozen: the atlas parametrises it and every view renders
    // its occlusion depth map from it.
    const auto loadRestStart = std::chrono::steady_clock::now();
    for (auto& stage : stages) {
        stage.finalise(run.mesh);
        run.pyramidBytes += stage.pyramidBytes;
        run.depthMapPixels += stage.depthMap.size();
    }
    run.times.load += secondsSince(loadRestStart);
    run.viewIds = collectViewIds(stages);
    // In a reconstruction with at least one source view the reference is held out: it
    // fixes the geometry and the held-out comparison but never contributes colour to the
    // atlas. With no source view it is the only view and has to bake the atlas itself.
    // The analytic rig has no held-out view: every synthetic camera bakes, which is what
    // makes the exported board checkable from every side.
    const std::size_t firstBakeView =
        run.mode == "reconstruction" && stages.size() > 1 ? 1 : 0;
    const std::vector<arcmesh::BakeSourceView> views = makeSourceViews(stages, firstBakeView);
    for (std::size_t index = firstBakeView; index < run.viewIds.size(); ++index) {
        run.bakeViewIds.push_back(run.viewIds[index]);
    }

    const auto atlasStart = std::chrono::steady_clock::now();
    arcmesh::AtlasOptions atlasOptions;
    // --atlas is a maximum, not a request: an atlas sized from the canvas alone gives the
    // charts a density the source images cannot support, and the bake then spends its time
    // interpolating texels that carry no detail.
    atlasOptions.targetAtlasSize = options.atlas;
    atlasOptions.gutter = options.gutter;
    run.densityDerived = options.texelsPerUnit <= 0.0;
    run.wantedTexelsPerUnit = options.texelsPerUnit;
    if (run.densityDerived) {
        run.wantedTexelsPerUnit = derivedTexelsPerUnit(stages, run.densitySamples);
    }
    run.wantedTexelsPerUnit = std::clamp(run.wantedTexelsPerUnit, kMinimumTexelsPerUnit,
                                        kMaximumTexelsPerUnit);
    atlasOptions.texelsPerUnit = run.wantedTexelsPerUnit;
    run.layout = arcmesh::buildAtlas(run.mesh, atlasOptions);
    if (run.layout.width > kMinimumAtlasSide && run.wantedTexelsPerUnit > 0.0) {
        // The canvas was only an upper bound. A side the charts do not fill exports a PNG
        // that is mostly empty space, so the smallest canvas that still packs them at the
        // requested density is the one worth writing. It is found by asking the packer
        // rather than by estimating: the packing efficiency depends on how many charts the
        // mesh splits into, and the packer is the only thing that knows it. The packer
        // lowers the density when the charts do not fit, so "still holds the density" is a
        // monotone test and a bisection finds the side exactly.
        std::uint32_t tooSmall = kMinimumAtlasSide;
        std::uint32_t fits = run.layout.width;
        while (tooSmall + 1 < fits) {
            const auto middle = tooSmall + (fits - tooSmall) / 2;
            atlasOptions.targetAtlasSize = middle;
            const arcmesh::AtlasLayout probe = arcmesh::buildAtlas(run.mesh, atlasOptions);
            if (probe.texelsPerUnit >= 0.99 * run.wantedTexelsPerUnit) {
                fits = middle;
            } else {
                tooSmall = middle;
            }
        }
        if (fits < run.layout.width) {
            atlasOptions.targetAtlasSize = fits;
            run.layout = arcmesh::buildAtlas(run.mesh, atlasOptions);
        }
    }
    // The bake and the exporter both trust the layout, so it is checked where it is made:
    // an invalid layout must stop the pipeline here, not become wrong texels.
    std::string atlasError;
    if (!arcmesh::validateAtlas(run.layout, &atlasError)) {
        throw std::runtime_error("atlas: " + atlasError);
    }
    run.texelsPerUnit = run.layout.texelsPerUnit;
    run.times.atlas = secondsSince(atlasStart);

    arcmesh::BakeOptions bakeOptions;
    bakeOptions.gutterDilation = options.gutter;
    const auto bakeStart = std::chrono::steady_clock::now();
    run.texture = arcmesh::bakeTexture(run.mesh, run.layout, views.data(), views.size(),
                                       bakeOptions, &run.bake);
    run.times.bake = secondsSince(bakeStart);

    // The reference image is the held-out view whenever it was not a bake source, which
    // is the case whenever --sources names other images. It still fixes the geometry, so
    // the comparison measures the texture and nothing else.
    arcmesh::HeldOutView heldOut;
    if (firstBakeView == 1) {
        run.heldOutView = stages.front().id;
        heldOut.camera = stages.front().camera;
        heldOut.image = stages.front().pyramid.levels.empty()
                            ? nullptr
                            : &stages.front().pyramid.levels.front().image;
    }
    const auto evaluateStart = std::chrono::steady_clock::now();
    run.metrics = arcmesh::evaluateTexture(
        run.mesh, run.layout, run.texture, views.empty() ? nullptr : views.data(), views.size(),
        run.heldOutView.has_value() ? &heldOut : nullptr, run.heldOutView.has_value() ? 1 : 0);
    if (!views.empty()) {
        run.perView = arcmesh::measureViewVisibility(run.mesh, run.layout, run.texture, views.data(),
                                                     views.size(), 4000000,
                                                     &run.visibilityStride);
    }
    run.times.evaluate = secondsSince(evaluateStart);
    const auto atlasTexels = static_cast<double>(run.layout.width) * run.layout.height;
    run.wastedFraction =
        atlasTexels > 0.0
            ? 1.0 - static_cast<double>(run.metrics.triangleTexels) / atlasTexels
            : 0.0;

    // A render from the reference camera, which is not one of the bake sources: a texel
    // that is neither observed nor gutter padding paints magenta, so this is the number
    // of pixels where the exported texture has a hole a consumer would see. Magenta is
    // the renderer's own literal, so the comparison is exact.
    if (!stages.empty()) {
        const arcmesh::RenderedView check =
            arcmesh::renderTextured(run.mesh, run.layout, run.texture, stages.front().camera);
        run.renderViewId = stages.front().id;
        for (std::size_t pixel = 0; pixel < check.coverage.size(); ++pixel) {
            if (check.coverage[pixel] == 0) {
                continue;
            }
            ++run.renderedPixels;
            const bool isHole = check.rgb[pixel * 3 + 0] == 1.0f &&
                                check.rgb[pixel * 3 + 1] == 0.0f &&
                                check.rgb[pixel * 3 + 2] == 1.0f;
            run.holePixels += isHole ? 1 : 0;
        }
    }

    arcmesh::GlbExportOptions glbOptions;
    glbOptions.generator = "ARCMesh";
    // A COLMAP model without a metric calibration is unitless, and the analytic shapes
    // are synthetic, so the export never claims metres.
    glbOptions.metricScale = false;
    glbOptions.sRGBTexture = true;
    for (const auto id : run.bakeViewIds) {
        glbOptions.textureSourceIds.push_back(std::to_string(id));
    }
    arcmesh::writeGlb(options.output, run.mesh, run.layout, run.texture, glbOptions, &run.glb);

    run.times.total = secondsSince(totalStart);
    return run;
}

} // namespace

int runTexture(int count, wchar_t* const args[])
{
    try {
        const Options options = parse(count, args);
        const Run run = execute(options);
        std::cout << std::setprecision(9);
        if (options.json) {
            writeJson(run);
        } else {
            writeText(run);
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Texture: " << error.what() << '\n';
        return 1;
    }
}
