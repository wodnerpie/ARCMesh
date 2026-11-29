#include "colmap/model.h"
#include "json_escape.h"
#include "surface_stage.h"

#include <algorithm>
#include <chrono>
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
        if (options.resolution <= 2.0 * arcmesh::app::surface::analyticPaddingVoxels + 8.0) {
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

Run execute(const Options& options)
{
    using arcmesh::app::surface::AtlasRequest;
    using arcmesh::app::surface::AtlasResult;
    using arcmesh::app::surface::BakeRequest;
    using arcmesh::app::surface::BakeResult;
    using arcmesh::app::surface::DepthMap;
    using arcmesh::app::surface::DepthSweep;
    using arcmesh::app::surface::Evaluation;
    using arcmesh::app::surface::EvaluationRequest;
    using arcmesh::app::surface::GlbRequest;
    using arcmesh::app::surface::RenderCheck;
    using arcmesh::app::surface::SweepOptions;
    using arcmesh::app::surface::View;
    Run run;
    run.options = options;
    const auto totalStart = std::chrono::steady_clock::now();
    std::vector<View> views;
    std::optional<arcmesh::ColmapModel> model;
    std::optional<arcmesh::ColmapImage> referenceImage;
    if (!options.shape.empty()) {
        run.mode = "analytic";
        arcmesh::app::surface::AnalyticMesh analytic = arcmesh::app::surface::buildAnalyticMesh(
            options.shape, options.resolution, options.block);
        run.mesh = std::move(analytic.mesh);
        run.voxelSize = analytic.voxelSize;
        run.parameters = analytic.parameters;
        run.times.extract = analytic.seconds;
        // The analytic shapes come from a field, not from images, so the rig supplies the
        // cameras and a world-space albedo. A view's occlusion depth map is rendered from the
        // same camera by finalise(), which is why the rig only has to produce colours.
        const auto rigStart = std::chrono::steady_clock::now();
        arcmesh::SyntheticRigOptions rig;
        rig.viewCount = options.syntheticViews;
        const auto axes = arcmesh::syntheticAxes(run.mesh);
        const auto cameras = arcmesh::syntheticCameras(run.mesh, rig);
        for (const auto& camera : cameras) {
            views.push_back(arcmesh::app::surface::syntheticView(run.mesh, camera, axes, rig));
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
        views.reserve(loadOrder.size());
        for (const auto id : loadOrder) {
            views.push_back(arcmesh::app::surface::loadView(*model, model->images.at(id),
                                                           options.images, options.scale));
        }
        run.times.load = secondsSince(loadStart);

        // The sweep and the fusion describe the reference view, so its depth map is the
        // geometry input; the colour of the reference is deliberately not baked.
        SweepOptions sweep;
        sweep.planes = options.planes;
        sweep.patch = options.patch;
        sweep.minSupport = options.minSupport;
        sweep.depthMin = options.depthMin;
        sweep.depthMax = options.depthMax;
        std::vector<const View*> sources;
        for (std::size_t index = 1; index < views.size(); ++index) {
            sources.push_back(&views[index]);
        }
        const DepthSweep depth = arcmesh::app::surface::sweepViewDepth(
            *model, *referenceImage, views.front(), sources, sweep);
        run.times.sweep = depth.seconds;
        run.depthPoints = depth.sweep.stats.validCount;
        const double focal = 0.5 * (views.front().camera.intrinsics.fx +
                                    views.front().camera.intrinsics.fy);
        run.voxelSize = options.voxel;
        if (run.voxelSize <= 0.0) {
            run.voxelSize = arcmesh::app::surface::deriveVoxelSize(focal, depth.range.minDepth,
                                                                  depth.range.maxDepth);
        }
        const auto fusionStart = std::chrono::steady_clock::now();
        const arcmesh::FusionResult field = arcmesh::app::surface::fuseDepthMaps(
            {DepthMap{views.front().camera, depth.sweep.pixels.data(), depth.sweep.pixels.size()}},
            run.voxelSize);
        run.times.fusion = secondsSince(fusionStart);

        const auto extractStart = std::chrono::steady_clock::now();
        run.mesh = arcmesh::app::surface::extractSurface(field);
        run.times.extract = secondsSince(extractStart);
    }

    // From here on the mesh is frozen: the atlas parametrises it and every view renders its
    // occlusion depth map from it.
    const auto loadRestStart = std::chrono::steady_clock::now();
    for (auto& view : views) {
        view.finalise(run.mesh);
        run.pyramidBytes += view.pyramidBytes;
        run.depthMapPixels += view.depthMap.size();
    }
    run.times.load += secondsSince(loadRestStart);
    for (const View& view : views) {
        run.viewIds.push_back(view.id);
    }
    // In a reconstruction with at least one source view the reference is held out: it fixes
    // the geometry and the held-out comparison but never contributes colour to the atlas. With
    // no source view it is the only view and has to bake the atlas itself. The analytic rig has
    // no held-out view: every synthetic camera bakes, which is what makes the exported board
    // checkable from every side.
    const std::size_t firstBakeView = run.mode == "reconstruction" && views.size() > 1 ? 1 : 0;
    for (std::size_t index = firstBakeView; index < run.viewIds.size(); ++index) {
        run.bakeViewIds.push_back(run.viewIds[index]);
    }

    AtlasRequest atlasRequest;
    atlasRequest.atlas = options.atlas;
    atlasRequest.gutter = options.gutter;
    atlasRequest.texelsPerUnit = options.texelsPerUnit;
    if (options.texelsPerUnit <= 0.0) {
        atlasRequest.derivedTexelsPerUnit = arcmesh::app::surface::derivedTexelsPerUnit(
            arcmesh::app::surface::depthMapsOf(views), run.densitySamples);
    }
    const AtlasResult atlas = arcmesh::app::surface::buildAtlasForMesh(run.mesh, atlasRequest);
    run.layout = atlas.layout;
    run.densityDerived = atlas.densityDerived;
    run.wantedTexelsPerUnit = atlas.wantedTexelsPerUnit;
    run.texelsPerUnit = run.layout.texelsPerUnit;
    run.times.atlas = atlas.seconds;

    BakeRequest bakeRequest;
    bakeRequest.gutter = options.gutter;
    bakeRequest.firstView = firstBakeView;
    const BakeResult bake =
        arcmesh::app::surface::bakeAtlas(run.mesh, run.layout, views, bakeRequest);
    run.texture = bake.texture;
    run.bake = bake.stats;
    run.times.bake = bake.seconds;

    // The reference image is the held-out view whenever it was not a bake source, which is the
    // case whenever --sources names other images. It still fixes the geometry, so the
    // comparison measures the texture and nothing else.
    arcmesh::HeldOutView heldOut;
    if (firstBakeView == 1) {
        run.heldOutView = views.front().id;
        heldOut.camera = views.front().camera;
        heldOut.image = views.front().pyramid.levels.empty()
                            ? nullptr
                            : &views.front().pyramid.levels.front().image;
    }
    EvaluationRequest evaluationRequest;
    evaluationRequest.heldOut = run.heldOutView.has_value() ? &heldOut : nullptr;
    evaluationRequest.heldOutCount = run.heldOutView.has_value() ? 1 : 0;
    const Evaluation evaluation = arcmesh::app::surface::evaluateAtlas(
        run.mesh, run.layout, run.texture, bake.sources, evaluationRequest);
    run.metrics = evaluation.metrics;
    run.perView = evaluation.perView;
    run.visibilityStride = evaluation.visibilityStride;
    run.times.evaluate = evaluation.seconds;
    run.wastedFraction = arcmesh::app::surface::wastedAtlasFraction(run.layout, run.metrics);

    // A render from the reference camera, which is not one of the bake sources: a texel that is
    // neither observed nor gutter padding paints magenta, so this is the number of pixels where
    // the exported texture has a hole a consumer would see.
    if (!views.empty()) {
        const RenderCheck check = arcmesh::app::surface::renderCheck(
            run.mesh, run.layout, run.texture, views.front().camera, views.front().id);
        run.renderViewId = check.viewId;
        run.renderedPixels = check.coveredPixels;
        run.holePixels = check.holePixels;
    }

    GlbRequest glbRequest;
    glbRequest.output = options.output;
    glbRequest.textureSourceIds = run.bakeViewIds;
    // A COLMAP model without a metric calibration is unitless, and the analytic shapes are
    // synthetic, so the export never claims metres.
    glbRequest.metricScale = false;
    run.glb = arcmesh::app::surface::exportGlb(run.mesh, run.layout, run.texture, glbRequest);

    run.times.total = secondsSince(totalStart);
    return run;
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
