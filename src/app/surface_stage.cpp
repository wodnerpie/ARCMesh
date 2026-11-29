#include "surface_stage.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace arcmesh::app::surface {

namespace {

constexpr double kPi = 3.14159265358979323846;
// A derived density outside this band is a measurement failure, not a choice: one texel per
// world unit is unusably coarse and a hundred thousand is beyond any source image.
constexpr double kMinimumTexelsPerUnit = 1.0;
constexpr double kMaximumTexelsPerUnit = 100000.0;
// Below this side an atlas is not worth searching under: a chart plus its gutter already
// needs more room than the canvas has, and every probe would lower the density.
constexpr std::uint32_t kMinimumAtlasSide = 64;
// The bake's footprint selection needs a pyramid of at least this many pixels per side to
// choose a level from.
constexpr std::uint32_t kMinimumPyramidSize = 32;

[[nodiscard]] double secondsSince(const std::chrono::steady_clock::time_point& start)
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

struct ShapeSpec {
    arcmesh::FieldFunction value;
    double halfSize = 1.0;
    double analyticVolume = 0.0;
    std::string parameters;
};

[[nodiscard]] ShapeSpec makeShape(const std::string& name)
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

// The bake sources a stage contributes, starting at `first`. A view whose pyramid was never
// built is unusable for colour, so the caller is expected to have finalised the views.
[[nodiscard]] std::vector<arcmesh::BakeSourceView> makeSourceViews(const std::vector<View>& views,
                                                                  std::size_t first)
{
    std::vector<arcmesh::BakeSourceView> sources;
    sources.reserve(views.size() - std::min(first, views.size()));
    for (std::size_t index = first; index < views.size(); ++index) {
        const View& view = views[index];
        arcmesh::BakeSourceView source;
        source.camera = view.camera;
        source.pyramid = &view.pyramid;
        source.depthMap = view.depthMap.empty() ? nullptr : view.depthMap.data();
        source.confidence = nullptr;
        source.exposureScale = 1.0;
        sources.push_back(source);
    }
    return sources;
}

} // namespace

void View::finalise(const arcmesh::Mesh& mesh)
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
    // The three-channel working copy is released before the pyramid's level zero exists, so
    // the two never have to be resident at the same time.
    std::vector<float>().swap(source);
    pyramid = arcmesh::buildPyramid(std::move(base), kMinimumPyramidSize);
    pyramidBytes = 0;
    for (const auto& level : pyramid.levels) {
        pyramidBytes += level.image.rgba.size() * sizeof(float);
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

View loadView(const arcmesh::ColmapModel& model, const arcmesh::ColmapImage& image,
              const std::filesystem::path& imagesDir, double scale)
{
    arcmesh::app::dense::LevelView level =
        arcmesh::app::dense::loadLevelView(model, image, imagesDir, scale);
    View view;
    view.camera = level.camera;
    view.id = level.id;
    view.name = level.name;
    view.sha256 = level.sha256;
    view.scale = level.scale;
    view.rgb = std::move(level.rgb);
    return view;
}

View syntheticView(const arcmesh::Mesh& mesh, const arcmesh::Camera& camera,
                   std::array<std::uint8_t, 2> axes, const arcmesh::SyntheticRigOptions& rig)
{
    const arcmesh::LinearImage albedo = arcmesh::syntheticViewImage(mesh, camera, axes, rig);
    View view;
    view.camera = camera;
    view.id = camera.id;
    view.name = "synthetic-" + std::to_string(camera.id);
    view.scale = 1.0;
    view.rgb.resize(static_cast<std::size_t>(camera.width) * camera.height * 3);
    for (std::size_t pixel = 0; pixel < albedo.pixelCount(); ++pixel) {
        const float* source = albedo.rgba.data() + pixel * 4;
        view.rgb[pixel * 3 + 0] = source[0];
        view.rgb[pixel * 3 + 1] = source[1];
        view.rgb[pixel * 3 + 2] = source[2];
    }
    return view;
}

DepthSweep sweepViewDepth(const arcmesh::ColmapModel& model,
                          const arcmesh::ColmapImage& referenceImage, const View& reference,
                          const std::vector<const View*>& sources, const SweepOptions& options)
{
    if (sources.empty()) {
        throw std::runtime_error("The sweep needs at least one source view; a single view has "
                                 "no depth to measure.");
    }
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
    sweepSources.reserve(sources.size());
    for (const View* source : sources) {
        arcmesh::SweepSourceView entry;
        entry.camera = source->camera;
        entry.image = source->image();
        entry.occlusionDepth = nullptr;
        sweepSources.push_back(entry);
    }

    DepthSweep result;
    const auto start = std::chrono::steady_clock::now();
    result.sweep = arcmesh::sweepPlanes(reference.camera, reference.image(), sweepSources,
                                        sweepOptions);
    result.seconds = secondsSince(start);
    result.range = range;
    result.rangeFromSparse = rangeFromSparse;
    if (result.sweep.stats.validCount == 0) {
        throw std::runtime_error(
            "The sweep produced no valid depth pixels, so there is no surface to build.");
    }
    // The sparse check is the only cheap, independent evidence that the depth is where the
    // structure from motion says the surface is; it belongs with the sweep, not with the log.
    const arcmesh::Camera full = arcmesh::cameraForImage(model, referenceImage);
    result.sparse = arcmesh::app::dense::checkAgainstSparsePoints(
        model, referenceImage, full, reference.scale, reference.camera.width,
        reference.camera.height, result.sweep.pixels);
    return result;
}

double deriveVoxelSize(double focal, double minDepth, double maxDepth)
{
    return 2.0 * 0.5 * (minDepth + maxDepth) / std::max(1.0, focal);
}

arcmesh::FusionResult fuseDepthMaps(const std::vector<DepthMap>& depthMaps, double voxelSize)
{
    if (depthMaps.empty()) {
        throw std::runtime_error("Fusion needs at least one depth map.");
    }
    if (!(voxelSize > 0.0)) {
        throw std::runtime_error("Fusion needs a positive voxel size.");
    }
    std::vector<arcmesh::FusionView> views;
    views.reserve(depthMaps.size());
    for (const DepthMap& map : depthMaps) {
        if (map.depth == nullptr ||
            map.pixels != static_cast<std::size_t>(map.camera.width) * map.camera.height) {
            throw std::runtime_error("A depth map does not cover its camera's pixel grid.");
        }
        views.push_back(arcmesh::FusionView{map.camera, map.depth, nullptr});
    }
    arcmesh::FusionOptions fusionOptions;
    fusionOptions.voxelSize = voxelSize;
    return arcmesh::fuseViews(views, fusionOptions);
}

arcmesh::Mesh extractSurface(const arcmesh::FusionResult& field)
{
    arcmesh::Mesh mesh = arcmesh::extractSurface(field);
    if (mesh.triangles.empty()) {
        throw std::runtime_error("Marching cubes produced no triangles from the fused volume.");
    }
    return mesh;
}

std::vector<DepthMap> depthMapsOf(const std::vector<View>& views)
{
    std::vector<DepthMap> maps;
    maps.reserve(views.size());
    for (const View& view : views) {
        maps.push_back(DepthMap{view.camera, view.depthMap.data(), view.depthMap.size()});
    }
    return maps;
}

double derivedTexelsPerUnit(const std::vector<DepthMap>& depthMaps, std::size_t& sampleCount)
{
    std::vector<double> densities;
    for (const DepthMap& map : depthMaps) {
        if (map.depth == nullptr || map.camera.width == 0) {
            continue;
        }
        const double focal = 0.5 * (map.camera.intrinsics.fx + map.camera.intrinsics.fy);
        const std::uint32_t stride = std::max<std::uint32_t>(1, map.camera.width / 128);
        for (std::uint32_t y = 0; y < map.camera.height; y += stride) {
            for (std::uint32_t x = 0; x < map.camera.width; x += stride) {
                const arcmesh::SweepPixel& pixel =
                    map.depth[static_cast<std::size_t>(y) * map.camera.width + x];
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

AnalyticMesh buildAnalyticMesh(const std::string& shape, std::uint32_t resolution,
                               std::uint32_t block)
{
    const ShapeSpec spec = makeShape(shape);
    AnalyticMesh result;
    result.parameters = spec.parameters;
    const double samples = static_cast<double>(resolution);
    result.voxelSize = 2.0 * spec.halfSize / (samples - 2.0 * analyticPaddingVoxels);
    arcmesh::SampleOptions sample;
    sample.voxelSize = result.voxelSize;
    sample.blockSize = block;
    sample.truncationVoxels = 2.0;
    const arcmesh::FieldWindow window =
        arcmesh::centeredWindow({0.0, 0.0, 0.0}, resolution, result.voxelSize);
    const auto start = std::chrono::steady_clock::now();
    const arcmesh::FusionResult field = arcmesh::sampleField(spec.value, window, sample);
    result.mesh = arcmesh::extractSurface(field);
    result.seconds = secondsSince(start);
    if (result.mesh.triangles.empty()) {
        throw std::runtime_error("Extraction produced no triangles.");
    }
    return result;
}

AtlasResult buildAtlasForMesh(const arcmesh::Mesh& mesh, const AtlasRequest& request)
{
    AtlasResult result;
    const auto start = std::chrono::steady_clock::now();
    arcmesh::AtlasOptions atlasOptions;
    // --atlas is a maximum, not a request: an atlas sized from the canvas alone gives the
    // charts a density the source images cannot support, and the bake then spends its time
    // interpolating texels that carry no detail.
    atlasOptions.targetAtlasSize = request.atlas;
    atlasOptions.gutter = request.gutter;
    result.densityDerived = request.texelsPerUnit <= 0.0;
    result.wantedTexelsPerUnit =
        result.densityDerived ? request.derivedTexelsPerUnit : request.texelsPerUnit;
    result.wantedTexelsPerUnit = std::clamp(result.wantedTexelsPerUnit, kMinimumTexelsPerUnit,
                                            kMaximumTexelsPerUnit);
    atlasOptions.texelsPerUnit = result.wantedTexelsPerUnit;
    result.layout = arcmesh::buildAtlas(mesh, atlasOptions);
    if (result.layout.width > kMinimumAtlasSide && result.wantedTexelsPerUnit > 0.0) {
        // The canvas was only an upper bound. A side the charts do not fill exports a PNG
        // that is mostly empty space, so the smallest canvas that still packs them at the
        // requested density is the one worth writing. It is found by asking the packer
        // rather than by estimating: the packing efficiency depends on how many charts the
        // mesh splits into, and the packer is the only thing that knows it. The packer
        // lowers the density when the charts do not fit, so "still holds the density" is a
        // monotone test and a bisection finds the side exactly.
        std::uint32_t tooSmall = kMinimumAtlasSide;
        std::uint32_t fits = result.layout.width;
        while (tooSmall + 1 < fits) {
            const auto middle = tooSmall + (fits - tooSmall) / 2;
            atlasOptions.targetAtlasSize = middle;
            const arcmesh::AtlasLayout probe = arcmesh::buildAtlas(mesh, atlasOptions);
            if (probe.texelsPerUnit >= 0.99 * result.wantedTexelsPerUnit) {
                fits = middle;
            } else {
                tooSmall = middle;
            }
        }
        if (fits < result.layout.width) {
            atlasOptions.targetAtlasSize = fits;
            result.layout = arcmesh::buildAtlas(mesh, atlasOptions);
        }
    }
    // The bake and the exporter both trust the layout, so it is checked where it is made: an
    // invalid layout must stop the stage here, not become wrong texels.
    std::string atlasError;
    if (!arcmesh::validateAtlas(result.layout, &atlasError)) {
        throw std::runtime_error("atlas: " + atlasError);
    }
    result.seconds = secondsSince(start);
    return result;
}

BakeResult bakeAtlas(const arcmesh::Mesh& mesh, const arcmesh::AtlasLayout& layout,
                     const std::vector<View>& views, const BakeRequest& request)
{
    BakeResult result;
    result.sources = makeSourceViews(views, request.firstView);
    arcmesh::BakeOptions bakeOptions;
    bakeOptions.gutterDilation = request.gutter;
    const auto start = std::chrono::steady_clock::now();
    result.texture = arcmesh::bakeTexture(mesh, layout, result.sources.data(),
                                         result.sources.size(), bakeOptions, &result.stats);
    result.seconds = secondsSince(start);
    return result;
}

Evaluation evaluateAtlas(const arcmesh::Mesh& mesh, const arcmesh::AtlasLayout& layout,
                         const arcmesh::Texture& texture,
                         const std::vector<arcmesh::BakeSourceView>& sources,
                         const EvaluationRequest& request)
{
    Evaluation result;
    const auto start = std::chrono::steady_clock::now();
    result.metrics = arcmesh::evaluateTexture(mesh, layout, texture, sources.data(),
                                             sources.size(), request.heldOut,
                                             request.heldOutCount);
    if (!sources.empty()) {
        result.perView = arcmesh::measureViewVisibility(mesh, layout, texture, sources.data(),
                                                       sources.size(), 4000000,
                                                       &result.visibilityStride);
    }
    result.seconds = secondsSince(start);
    return result;
}

RenderCheck renderCheck(const arcmesh::Mesh& mesh, const arcmesh::AtlasLayout& layout,
                        const arcmesh::Texture& texture, const arcmesh::Camera& camera,
                        std::uint64_t viewId)
{
    RenderCheck check;
    check.viewId = viewId;
    const arcmesh::RenderedView rendered = arcmesh::renderTextured(mesh, layout, texture, camera);
    for (std::size_t pixel = 0; pixel < rendered.coverage.size(); ++pixel) {
        if (rendered.coverage[pixel] == 0) {
            continue;
        }
        ++check.coveredPixels;
        // Magenta is the renderer's own literal for a texel that is neither observed nor
        // gutter padding, so the comparison is exact.
        const bool isHole = rendered.rgb[pixel * 3 + 0] == 1.0f &&
                            rendered.rgb[pixel * 3 + 1] == 0.0f &&
                            rendered.rgb[pixel * 3 + 2] == 1.0f;
        if (isHole) {
            ++check.holePixels;
        }
    }
    return check;
}

arcmesh::GlbReport exportGlb(const arcmesh::Mesh& mesh, const arcmesh::AtlasLayout& layout,
                             const arcmesh::Texture& texture, const GlbRequest& request)
{
    arcmesh::GlbExportOptions options;
    options.generator = "ARCMesh";
    options.metricScale = request.metricScale;
    options.sRGBTexture = true;
    for (const std::uint64_t id : request.textureSourceIds) {
        options.textureSourceIds.push_back(std::to_string(id));
    }
    arcmesh::GlbReport report;
    arcmesh::writeGlb(request.output, mesh, layout, texture, options, &report);
    return report;
}

} // namespace arcmesh::app::surface
