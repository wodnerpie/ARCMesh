#include "surface_stage.h"

#include "gpu/fusion.h"
#include "gpu/runtime.h"
#include "gpu/sweep.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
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

// Host-side view of a GPU sweep result in CPU result shape, for the artifact and the
// sparse check: the same conversion the standalone `sweep --device both` diagnostic uses.
[[nodiscard]] arcmesh::SweepResult asSweepResult(const arcmesh::GpuSweepResult& gpu)
{
    arcmesh::SweepResult result;
    result.width = gpu.width;
    result.height = gpu.height;
    result.planeDepths = gpu.planeDepths;
    result.planeInverseDepths = gpu.planeInverseDepths;
    result.stats = {};
    result.stats.pixelCount = gpu.stats.pixelCount;
    result.stats.validCount = gpu.stats.validCount;
    result.stats.flatCount = gpu.stats.flatCount;
    result.stats.lowSupportCount = gpu.stats.lowSupportCount;
    result.stats.borderCount = gpu.stats.borderCount;
    result.stats.maxPlaneStep = gpu.stats.maxPlaneStep;
    result.stats.meanCost = gpu.stats.meanCost;
    result.stats.meanSupport = gpu.stats.meanSupport;
    result.pixels.resize(gpu.pixels.size());
    for (std::size_t index = 0; index < gpu.pixels.size(); ++index) {
        const auto& g = gpu.pixels[index];
        auto& c = result.pixels[index];
        c.depth = g.depth;
        c.inverseDepth = g.inverseDepth;
        c.cost = g.cost;
        c.secondCost = g.secondCost;
        c.planeIndex = g.planeIndex;
        c.support = g.support;
        c.valid = g.valid != 0;
    }
    return result;
}

DepthSweep sweepViewDepth(const arcmesh::ColmapModel& model,
                          const arcmesh::ColmapImage& referenceImage, const View& reference,
                          const std::vector<const View*>& sources, const SweepOptions& options,
                          DeviceBackend backend, arcmesh::DeviceContext* gpu,
                          const std::string& gpuDeviceName)
{
    if (sources.empty()) {
        throw std::runtime_error("The sweep needs at least one source view; a single view has "
                                 "no depth to measure.");
    }
    arcmesh::SweepOptions sweepOptions;
    sweepOptions.planeCount = options.planes;
    sweepOptions.patchRadius = options.patch;
    sweepOptions.minSupport = options.minSupport;
    sweepOptions.planeFacingCheck = options.facing;
    bool rangeFromSparse = false;
    arcmesh::DepthRange range;
    if (options.rangePlan != nullptr) {
        const arcmesh::app::dense::ViewSparseRange* viewPlan =
            options.rangePlan->find(referenceImage.id);
        if (viewPlan == nullptr) {
            throw std::runtime_error("The robust sparse-depth plan has no range for view " +
                                     std::to_string(referenceImage.id) + ".");
        }
        range = viewPlan->robust.range;
        range.sampleCount = viewPlan->summary.samples;
        rangeFromSparse = true;
    } else {
        range = arcmesh::app::dense::resolveDepthRange(
            model, referenceImage, options.depthMin, options.depthMax, rangeFromSparse,
            options.depthRangeCloud ? arcmesh::app::dense::DepthRangePolicy::CloudQuantile
                                    : arcmesh::app::dense::DepthRangePolicy::SparseQuantile);
    }
    sweepOptions.minDepth = range.minDepth;
    sweepOptions.maxDepth = range.maxDepth;

    DepthSweep result;
    result.range = range;
    result.rangeFromSparse = rangeFromSparse;
    result.rangeGlobalMin = options.rangePlan != nullptr
                                ? options.rangePlan->consensus.globalMin
                                : range.minDepth;
    result.rangeGlobalMax = options.rangePlan != nullptr
                                ? options.rangePlan->consensus.globalMax
                                : range.maxDepth;
    if (options.rangePlan != nullptr) {
        const arcmesh::app::dense::ViewSparseRange* viewPlan =
            options.rangePlan->find(referenceImage.id);
        result.rangeSource = viewPlan->source;
        result.rangeSamples = viewPlan->summary.samples;
        result.rangeUsed = viewPlan->robust.used;
        result.rangeRejectedOutside = viewPlan->robust.rejectedOutside;
        result.rangeRejectedNonFinite = viewPlan->rejectedNonFinite;
        result.rangeRejectedNonPositive = viewPlan->rejectedNonPositive;
        result.rangeRejectedProjection = viewPlan->rejectedProjection;
        result.rangeRejectedOutOfImage = viewPlan->rejectedOutOfImage;
        result.rangeCoverage = viewPlan->robust.coverage;
    } else {
        result.rangeSource = rangeFromSparse
                                 ? (options.depthRangeCloud ? "sparse-cloud-v1"
                                                            : "sparse-quantiles")
                                 : "explicit";
        result.rangeSamples = range.sampleCount;
        result.rangeUsed = range.sampleCount;
        result.rangeCoverage = range.sampleCount > 0 ? 1.0 : 0.0;
    }
    result.backend = backend;
    const auto start = std::chrono::steady_clock::now();
    if (backend == DeviceBackend::Gpu) {
        // No silent fallback: a GPU request without a live context is a failure.
        if (gpu == nullptr) {
            throw std::runtime_error("--device gpu needs a shared DeviceContext on the Arc A770; "
                                     "none exists, and the CPU reference is not a fallback.");
        }
        arcmesh::GpuSweepOptions gpuOptions;
        gpuOptions.minDepth = sweepOptions.minDepth;
        gpuOptions.maxDepth = sweepOptions.maxDepth;
        gpuOptions.planeCount = sweepOptions.planeCount;
        gpuOptions.patchRadius = sweepOptions.patchRadius;
        gpuOptions.minSupport = sweepOptions.minSupport;
        gpuOptions.flatVarianceEpsilon = sweepOptions.flatVarianceEpsilon;
        gpuOptions.occlusionCheck = sweepOptions.occlusionCheck;
        gpuOptions.occlusionMargin = sweepOptions.occlusionMargin;
        std::vector<arcmesh::GpuSweepSource> gpuSources;
        gpuSources.reserve(sources.size());
        for (const View* source : sources) {
            gpuSources.push_back({source->camera,
                                  {source->rgb.data(), source->camera.width,
                                   source->camera.height},
                                  nullptr});
        }
        const arcmesh::GpuSweepResult gpuResult = arcmesh::sweepPlanesGpu(
            *gpu, reference.camera,
            {reference.rgb.data(), reference.camera.width, reference.camera.height}, gpuSources,
            gpuOptions);
        result.sweep = asSweepResult(gpuResult);
        result.seconds = secondsSince(start);
        result.gpuSeconds = gpuResult.stats.seconds;
        result.gpuPeakBytes = gpuResult.stats.peakOwnedBytes;
        result.gpuDevice = gpuDeviceName;
        result.gpuTelemetry = gpuResult.stats.telemetry;
    } else {
        std::vector<arcmesh::SweepSourceView> sweepSources;
        sweepSources.reserve(sources.size());
        for (const View* source : sources) {
            arcmesh::SweepSourceView entry;
            entry.camera = source->camera;
            entry.image = source->image();
            entry.occlusionDepth = nullptr;
            sweepSources.push_back(entry);
        }
        result.sweep = arcmesh::sweepPlanes(reference.camera, reference.image(), sweepSources,
                                            sweepOptions);
        result.seconds = secondsSince(start);
    }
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
        views.push_back(arcmesh::FusionView{map.camera, map.depth, map.confidence});
    }
    arcmesh::FusionOptions fusionOptions;
    fusionOptions.voxelSize = voxelSize;
    return arcmesh::fuseViews(views, fusionOptions);
}

namespace {

[[nodiscard]] std::int64_t floorDivI64(std::int64_t value, std::int64_t divisor)
{
    const std::int64_t quotient = value / divisor;
    if (value % divisor != 0 && (value < 0) != (divisor < 0)) {
        return quotient - 1;
    }
    return quotient;
}

// Regroup the GPU flat voxel list (key-sorted blocks, voxel-major within a block, the
// same order tests/gpu/fusion.cpp flattens the CPU result to) into the FusionResult
// blocks the CPU reference produces, so extraction and every downstream stage read one
// shape regardless of backend.
[[nodiscard]] arcmesh::FusionResult blocksFromGpu(const arcmesh::GpuFusionResult& gpu,
                                                   double surfaceBand,
                                                   std::uint32_t minFreeCount)
{
    arcmesh::FusionResult result;
    result.voxelSize = gpu.voxelSize;
    result.blockSize = gpu.blockSize;
    result.truncation = gpu.truncation;
    const std::int64_t block = static_cast<std::int64_t>(gpu.blockSize);
    const std::size_t voxelsPerBlock =
        static_cast<std::size_t>(gpu.blockSize) * gpu.blockSize * gpu.blockSize;
    const std::size_t total = gpu.stats.totalVoxels;
    result.blocks.reserve(gpu.stats.activeBlocks);
    std::size_t index = 0;
    while (index < total) {
        const std::int64_t keyX = floorDivI64(gpu.coords[index * 3 + 0], block);
        const std::int64_t keyY = floorDivI64(gpu.coords[index * 3 + 1], block);
        const std::int64_t keyZ = floorDivI64(gpu.coords[index * 3 + 2], block);
        arcmesh::FusionBlock blockOut;
        blockOut.key = {keyX, keyY, keyZ};
        blockOut.voxels.assign(voxelsPerBlock, arcmesh::FusionVoxel{});
        while (index < total) {
            const std::int64_t vx = gpu.coords[index * 3 + 0];
            const std::int64_t vy = gpu.coords[index * 3 + 1];
            const std::int64_t vz = gpu.coords[index * 3 + 2];
            if (floorDivI64(vx, block) != keyX || floorDivI64(vy, block) != keyY ||
                floorDivI64(vz, block) != keyZ) {
                break;
            }
            const std::size_t local =
                static_cast<std::size_t>(vz - keyZ * block) * gpu.blockSize * gpu.blockSize +
                static_cast<std::size_t>(vy - keyY * block) * gpu.blockSize +
                static_cast<std::size_t>(vx - keyX * block);
            blockOut.voxels[local] = {gpu.tsdf[index], gpu.weight[index], gpu.freeCount[index]};
            ++index;
        }
        result.blocks.push_back(std::move(blockOut));
    }
    result.stats.activeBlocks = result.blocks.size();
    result.stats.totalVoxels = result.blocks.size() * voxelsPerBlock;
    result.stats.bytesPerBlock = static_cast<double>(voxelsPerBlock * sizeof(arcmesh::FusionVoxel) +
                                                      sizeof(arcmesh::FusionBlockKey));
    result.stats.depthPixelsUsed = gpu.stats.depthPixelsUsed;
    result.stats.integratedSamples = gpu.stats.integratedSamples;
    result.stats.freeSpaceSamples = gpu.stats.freeSpaceSamples;
    for (const auto& blockOut : result.blocks) {
        for (const auto& voxel : blockOut.voxels) {
            const arcmesh::VoxelClass voxelClass =
                arcmesh::classifyVoxel(voxel, surfaceBand, minFreeCount);
            switch (voxelClass) {
            case arcmesh::VoxelClass::free: ++result.stats.freeVoxels; break;
            case arcmesh::VoxelClass::surface: ++result.stats.surfaceVoxels; break;
            case arcmesh::VoxelClass::inside: ++result.stats.insideVoxels; break;
            case arcmesh::VoxelClass::outside: ++result.stats.outsideVoxels; break;
            default: ++result.stats.unknownVoxels; break;
            }
            if (voxel.weight > 0.0f) {
                ++result.stats.integratedVoxels;
            }
        }
    }
    result.stats.seconds = gpu.stats.seconds;
    return result;
}

[[nodiscard]] std::uint64_t allocatedFieldBytes(const arcmesh::FusionResult& field)
{
    std::uint64_t bytes = static_cast<std::uint64_t>(field.blocks.capacity()) *
                          sizeof(arcmesh::FusionBlock);
    for (const arcmesh::FusionBlock& block : field.blocks) {
        bytes += static_cast<std::uint64_t>(block.voxels.capacity()) *
                 sizeof(arcmesh::FusionVoxel);
    }
    return bytes;
}

} // namespace

FuseRun fuseDepthMapsDevice(const std::vector<DepthMap>& depthMaps, double voxelSize,
                            DeviceBackend backend, arcmesh::DeviceContext* gpu,
                            const std::string& gpuDeviceName, std::uint64_t budgetBytes)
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
        views.push_back(arcmesh::FusionView{map.camera, map.depth, map.confidence});
    }
    arcmesh::FusionOptions fusionOptions;
    fusionOptions.voxelSize = voxelSize;
    fusionOptions.budgetBytes = budgetBytes;
    FuseRun run;
    run.backend = backend;
    if (backend == DeviceBackend::Gpu && gpu == nullptr) {
        throw std::runtime_error("--device gpu needs a shared DeviceContext on the Arc A770; "
                                 "none exists, and the CPU reference is not a fallback.");
    }
    // The admission census is also the backend's census. Keeping it alive and
    // passing it down removes the duplicate scan without copying the key vector.
    arcmesh::SurfaceBlockCensus admissionCensus;
    bool haveCensus = false;
    if (budgetBytes != 0) {
        // Admission: measure the sparse census under the budget, then require the
        // field, its serialization copy and (on GPU) the actual conversion overlap
        // to fit before any backend is entered. This is the first allocation in
        // production and it cannot cross the cap.
        arcmesh::FusionOptions admissionOptions = fusionOptions;
        admissionCensus = arcmesh::censusSurfaceBlocks(views, admissionOptions);
        haveCensus = true;
        const std::uint64_t blocks = admissionCensus.keys.size();
        const std::uint64_t censusBytes = admissionCensus.peakBytes;
        const std::uint64_t publicationBytes =
            arcmesh::fusionPublicationPeakBytes(blocks, admissionOptions.blockSize);
        std::uint64_t required = std::max(censusBytes, publicationBytes);
        arcmesh::GpuHostConversionPlan conversion;
        if (backend == DeviceBackend::Gpu) {
            conversion = arcmesh::planGpuHostConversion(blocks, admissionOptions.blockSize);
            required = std::max(required, conversion.peakBytes);
        }
        run.hostPeakBytes = required;
        if (required > budgetBytes) {
            throw std::length_error(
                "Fusion working peak " + std::to_string(required) + " bytes (census " +
                std::to_string(censusBytes) + ", publication " +
                std::to_string(publicationBytes) +
                (backend == DeviceBackend::Gpu ? ", GPU conversion " +
                                                     std::to_string(conversion.peakBytes)
                                               : std::string()) +
                "), " + std::to_string(blocks) + " sparse blocks and " +
                std::to_string(views.size()) + " views, exceeds the fusion working budget of " +
                std::to_string(budgetBytes) + " bytes.");
        }
    }
    if (backend == DeviceBackend::Gpu) {
        arcmesh::GpuFusionOptions gpuOptions;
        gpuOptions.voxelSize = fusionOptions.voxelSize;
        gpuOptions.blockSize = fusionOptions.blockSize;
        gpuOptions.truncationVoxels = fusionOptions.truncationVoxels;
        gpuOptions.maxWeight = fusionOptions.maxWeight;
        gpuOptions.minIncidence = fusionOptions.minIncidence;
        gpuOptions.surfaceBand = fusionOptions.surfaceBand;
        gpuOptions.minFreeCount = fusionOptions.minFreeCount;
        gpuOptions.pixelStride = fusionOptions.pixelStride;
        if (budgetBytes != 0) {
            // Host scratch and device USM are separate pools; the working budget
            // applies to each, and the GPU preflight refuses before the first
            // allocation in either pool crosses it.
            gpuOptions.hostBudgetBytes = budgetBytes;
            gpuOptions.deviceBudgetBytes = budgetBytes;
        }
        const arcmesh::GpuFusionResult gpuResult =
            arcmesh::fuseViewsGpu(*gpu, views, gpuOptions, haveCensus ? &admissionCensus : nullptr);
        // This is the actual overlap: the flat result arrays are still resident
        // while blocksFromGpu allocates the converted field. The fusion call's
        // historical peak included scratch that is already gone.
        const arcmesh::GpuHostConversionPlan conversion =
            arcmesh::planGpuHostConversion(gpuResult);
        if (budgetBytes != 0 && conversion.peakBytes > budgetBytes) {
            throw std::length_error(
                "GPU fusion conversion peak " + std::to_string(conversion.peakBytes) +
                " bytes (resident result " + std::to_string(conversion.residentBytes) +
                ", converted field " + std::to_string(conversion.fieldBytes) +
                ") exceeds the fusion working budget of " + std::to_string(budgetBytes) +
                " bytes; conversion was refused before allocating the field.");
        }
        run.field = blocksFromGpu(gpuResult, gpuOptions.surfaceBand, gpuOptions.minFreeCount);
        const std::uint64_t actualOverlap =
            conversion.residentBytes + allocatedFieldBytes(run.field);
        if (budgetBytes != 0 && actualOverlap > budgetBytes) {
            throw std::length_error(
                "GPU fusion conversion overlap " + std::to_string(actualOverlap) +
                " bytes exceeds the fusion working budget of " + std::to_string(budgetBytes) +
                " bytes; no field or mesh was published.");
        }
        run.hostPeakBytes = std::max({run.hostPeakBytes, conversion.peakBytes, actualOverlap});
        run.gpuSeconds = gpuResult.stats.seconds;
        run.gpuPeakBytes = gpuResult.stats.peakOwnedBytes;
        run.gpuDevice = gpuDeviceName;
        run.gpuTelemetry = gpuResult.stats.telemetry;
    } else {
        run.field = arcmesh::fuseViews(views, fusionOptions,
                                       haveCensus ? &admissionCensus : nullptr);
        run.hostPeakBytes = std::max(run.hostPeakBytes, run.field.stats.peakHostBytes);
    }
    run.hostPeakBytes = std::max(
        run.hostPeakBytes,
        arcmesh::fusionPublicationPeakBytes(run.field.blocks.size(), run.field.blockSize));
    if (budgetBytes != 0 && run.hostPeakBytes > budgetBytes) {
        throw std::length_error(
            "Fusion publication peak " + std::to_string(run.hostPeakBytes) +
            " bytes exceeds the fusion working budget of " + std::to_string(budgetBytes) +
            " bytes; no field or mesh was published.");
    }
    return run;
}

arcmesh::Mesh extractSurface(const arcmesh::FusionResult& field,
                             const arcmesh::MarchingCubesOptions& options)
{
    arcmesh::Mesh mesh = arcmesh::extractSurface(field, options);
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
    // One call runs the whole canvas search: chart preparation once, then packing per
    // probed side (buildAtlasCompact) - byte-identical to probing with the one-shot
    // buildAtlas per side.
    result.layout = arcmesh::buildAtlasCompact(mesh, atlasOptions);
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
    if (request.maxViewsPerTexel > 0) {
        bakeOptions.maxViewsPerTexel = request.maxViewsPerTexel;
    }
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

} // namespace arcmesh::app::surface
