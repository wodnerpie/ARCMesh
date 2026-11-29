#include "gpu/fusion.h"

#include "gpu/device_math.h"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace arcmesh {
namespace {

using arcmesh::CameraFloat;
using gpu::detail::OccF;
using gpu::detail::SourceMetaF;
using gpu::detail::finiteF;
using gpu::detail::kInfF;
using gpu::detail::kSampleEdgeEpsilonF;
using gpu::detail::projectDevice;
using gpu::detail::unprojectDevice;

// Packed per-view depth map entry: camera-z depth plus valid flag.
struct DepthF {
    float depth = 0.0f;
    std::uint32_t valid = 0;
};
static_assert(std::is_trivially_copyable_v<DepthF>);

struct ViewMetaF {
    CameraFloat camera;
    std::uint32_t depthOffset = 0;      // DepthF offset into the packed depth buffer
    std::uint32_t confidenceOffset = 0xFFFFFFFFu; // float offset, or all-ones for none
};
static_assert(std::is_trivially_copyable_v<ViewMetaF>);

struct FusionParams {
    float voxelSize = 0.02f;
    float mu = 0.06f;
    float maxWeight = 64.0f;
    float minIncidence = 0.2f;
    std::uint32_t viewCount = 0;
};
static_assert(std::is_trivially_copyable_v<FusionParams>);

// Bilinear camera-z over the valid entries of a packed depth map.
float depthBilinear(const DepthF* depthMap, std::uint32_t width, std::uint32_t height,
                    float u, float v, bool& known)
{
    known = false;
    if (!finiteF(u) || !finiteF(v)) {
        return 0.0f;
    }
    const float maxX = static_cast<float>(width - 1);
    const float maxY = static_cast<float>(height - 1);
    if (u < -kSampleEdgeEpsilonF || v < -kSampleEdgeEpsilonF || u > maxX + kSampleEdgeEpsilonF ||
        v > maxY + kSampleEdgeEpsilonF) {
        return 0.0f;
    }
    u = sycl::clamp(u, 0.0f, maxX);
    v = sycl::clamp(v, 0.0f, maxY);
    const auto x0 = static_cast<std::uint32_t>(sycl::floor(u));
    const auto y0 = static_cast<std::uint32_t>(sycl::floor(v));
    const auto x1 = sycl::min(x0 + 1, width - 1);
    const auto y1 = sycl::min(y0 + 1, height - 1);
    const float fx = u - static_cast<float>(x0);
    const float fy = v - static_cast<float>(y0);
    const std::uint32_t corners[4][2] = {{x0, y0}, {x1, y0}, {x0, y1}, {x1, y1}};
    const float weights[4] = {(1.0f - fx) * (1.0f - fy), fx * (1.0f - fy),
                              (1.0f - fx) * fy, fx * fy};
    float sum = 0.0f;
    float weight = 0.0f;
    for (int corner = 0; corner < 4; ++corner) {
        const auto& entry = depthMap[static_cast<std::size_t>(corners[corner][1]) * width +
                                      corners[corner][0]];
        if (entry.valid != 0 && weights[corner] > 0.0f) {
            sum += weights[corner] * entry.depth;
            weight += weights[corner];
        }
    }
    if (weight <= 0.0f) {
        return 0.0f;
    }
    known = true;
    return sum / weight;
}

float confidenceBilinear(const float* confidence, std::uint32_t width, std::uint32_t height,
                         float u, float v)
{
    if (confidence == nullptr) {
        return 1.0f;
    }
    const float maxX = static_cast<float>(width - 1);
    const float maxY = static_cast<float>(height - 1);
    if (u < -kSampleEdgeEpsilonF || v < -kSampleEdgeEpsilonF || u > maxX + kSampleEdgeEpsilonF ||
        v > maxY + kSampleEdgeEpsilonF) {
        return 0.0f;
    }
    u = sycl::clamp(u, 0.0f, maxX);
    v = sycl::clamp(v, 0.0f, maxY);
    const auto x0 = static_cast<std::uint32_t>(sycl::floor(u));
    const auto y0 = static_cast<std::uint32_t>(sycl::floor(v));
    const auto x1 = sycl::min(x0 + 1, width - 1);
    const auto y1 = sycl::min(y0 + 1, height - 1);
    const float fx = u - static_cast<float>(x0);
    const float fy = v - static_cast<float>(y0);
    const std::uint32_t corners[4][2] = {{x0, y0}, {x1, y0}, {x0, y1}, {x1, y1}};
    const float weights[4] = {(1.0f - fx) * (1.0f - fy), fx * (1.0f - fy),
                              (1.0f - fx) * fy, fx * fy};
    float sum = 0.0f;
    for (int corner = 0; corner < 4; ++corner) {
        sum += weights[corner] *
               confidence[static_cast<std::size_t>(corners[corner][1]) * width + corners[corner][0]];
    }
    return sycl::clamp(sum, 0.0f, 1.0f);
}

struct F3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};
inline float dotF(const F3& a, const F3& b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
inline F3 crossF(const F3& a, const F3& b)
{
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline F3 operator-(const F3& a, const F3& b)
{
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
inline F3 operator*(const F3& a, float s)
{
    return {a.x * s, a.y * s, a.z * s};
}
inline float normF(const F3& a)
{
    return sycl::sqrt(dotF(a, a));
}
inline F3 normalizedF(const F3& a)
{
    return a * (1.0f / normF(a));
}

// Surface normal of a view's depth map at (u, v), oriented toward the camera.
F3 depthNormalDevice(const CameraFloat& camera, const DepthF* depthMap, std::uint32_t width,
                     std::uint32_t height, float u, float v)
{
    bool k0 = false;
    const float d0 = depthBilinear(depthMap, width, height, u, v, k0);
    bool kx = false;
    const float dx = depthBilinear(depthMap, width, height, u + 1.0f, v, kx);
    bool ky = false;
    const float dy = depthBilinear(depthMap, width, height, u, v + 1.0f, ky);
    if (!k0 || !kx || !ky) {
        return {0.0f, 0.0f, 0.0f};
    }
    float wx0 = 0.0f;
    float wy0 = 0.0f;
    float wz0 = 0.0f;
    float wxx = 0.0f;
    float wxy = 0.0f;
    float wxz = 0.0f;
    float wyx = 0.0f;
    float wyy = 0.0f;
    float wyz = 0.0f;
    if (!unprojectDevice(camera, u, v, d0, wx0, wy0, wz0) ||
        !unprojectDevice(camera, u + 1.0f, v, dx, wxx, wxy, wxz) ||
        !unprojectDevice(camera, u, v + 1.0f, dy, wyx, wyy, wyz)) {
        return {0.0f, 0.0f, 0.0f};
    }
    const F3 p0{wx0, wy0, wz0};
    const F3 px{wxx, wxy, wxz};
    const F3 py{wyx, wyy, wyz};
    F3 n = normalizedF(crossF(px - p0, py - p0));
    // Camera center in world: -R^T t.
    const auto& r = camera.rotation;
    const F3 center{-r[0] * camera.translation[0] - r[3] * camera.translation[1] -
                        r[6] * camera.translation[2],
                    -r[1] * camera.translation[0] - r[4] * camera.translation[1] -
                        r[7] * camera.translation[2],
                    -r[2] * camera.translation[0] - r[5] * camera.translation[1] -
                        r[8] * camera.translation[2]};
    if (dotF(n, center - p0) < 0.0f) {
        n = n * -1.0f;
    }
    return n;
}

void validateGpuFusionInputs(const std::vector<FusionView>& views, const GpuFusionOptions& options)
{
    if (views.empty()) {
        throw std::invalid_argument("At least one view is required.");
    }
    if (views.size() > 8) {
        throw std::invalid_argument("At most 8 views are supported.");
    }
    FusionOptions cpuOptions;
    cpuOptions.voxelSize = options.voxelSize;
    cpuOptions.blockSize = options.blockSize;
    cpuOptions.truncationVoxels = options.truncationVoxels;
    cpuOptions.maxWeight = options.maxWeight;
    cpuOptions.minIncidence = options.minIncidence;
    cpuOptions.surfaceBand = options.surfaceBand;
    cpuOptions.minFreeCount = options.minFreeCount;
    cpuOptions.pixelStride = options.pixelStride;
    // Reuses the CPU validator for the shared fields (throws invalid_argument).
    std::size_t unused = 0;
    (void)allocateSurfaceBlocks(views, cpuOptions, unused);
    if (options.pacing.maximumSlices == 0 || options.pacing.target.count() <= 0) {
        throw std::invalid_argument("Fusion pacing needs a positive target and slice budget.");
    }
}

// Fixed work-group size for every integration launch: 256 is a whole number of
// each sub-group width this device offers (8, 16, 32) and inside its 1024 limit.
// Declaring it on the kernel too keeps the launch shape out of the pacer's
// hands, so a different split can only change the work-group count.
constexpr std::size_t fusionWorkGroupSize = 256;

} // namespace

GpuFusionResult fuseViewsGpu(DeviceContext& context, const std::vector<FusionView>& views,
                             const GpuFusionOptions& options)
{
    validateGpuFusionInputs(views, options);
    const auto start = std::chrono::steady_clock::now();

    GpuFusionResult result;
    result.voxelSize = options.voxelSize;
    result.blockSize = options.blockSize;
    result.truncation = options.truncationVoxels * options.voxelSize;

    // Host-side sparse allocation, shared with the CPU path.
    FusionOptions cpuOptions;
    cpuOptions.voxelSize = options.voxelSize;
    cpuOptions.blockSize = options.blockSize;
    cpuOptions.truncationVoxels = options.truncationVoxels;
    cpuOptions.maxWeight = options.maxWeight;
    cpuOptions.minIncidence = options.minIncidence;
    cpuOptions.surfaceBand = options.surfaceBand;
    cpuOptions.minFreeCount = options.minFreeCount;
    cpuOptions.pixelStride = options.pixelStride;
    std::size_t depthPixelsUsed = 0;
    const std::vector<FusionBlockKey> keys = allocateSurfaceBlocks(views, cpuOptions, depthPixelsUsed);
    result.stats.depthPixelsUsed = depthPixelsUsed;
    result.stats.activeBlocks = keys.size();

    // Flatten blocks to a voxel list: key-sorted blocks, voxel-major within.
    const std::uint32_t blockSize = options.blockSize;
    const std::size_t voxelsPerBlock =
        static_cast<std::size_t>(blockSize) * blockSize * blockSize;
    const std::size_t voxelCount = keys.size() * voxelsPerBlock;
    result.stats.totalVoxels = voxelCount;
    result.coords.resize(voxelCount * 3);
    {
        std::size_t v = 0;
        for (const auto& key : keys) {
            const std::int64_t baseX = key.x * blockSize;
            const std::int64_t baseY = key.y * blockSize;
            const std::int64_t baseZ = key.z * blockSize;
            for (std::uint32_t vz = 0; vz < blockSize; ++vz) {
                for (std::uint32_t vy = 0; vy < blockSize; ++vy) {
                    for (std::uint32_t vx = 0; vx < blockSize; ++vx) {
                        result.coords[v * 3 + 0] = static_cast<std::int32_t>(baseX + vx);
                        result.coords[v * 3 + 1] = static_cast<std::int32_t>(baseY + vy);
                        result.coords[v * 3 + 2] = static_cast<std::int32_t>(baseZ + vz);
                        ++v;
                    }
                }
            }
        }
    }

    // Pack per-view depth maps, confidences and metadata.
    std::vector<DepthF> packedDepth;
    std::vector<float> packedConfidence;
    std::vector<ViewMetaF> metas(views.size());
    for (std::size_t s = 0; s < views.size(); ++s) {
        const auto& view = views[s];
        metas[s].camera = toFloatCamera(view.camera);
        metas[s].depthOffset = static_cast<std::uint32_t>(packedDepth.size());
        const std::size_t pixels =
            static_cast<std::size_t>(view.camera.width) * view.camera.height;
        packedDepth.reserve(packedDepth.size() + pixels);
        for (std::size_t p = 0; p < pixels; ++p) {
            packedDepth.push_back({static_cast<float>(view.depthMap[p].depth),
                                   view.depthMap[p].valid ? 1u : 0u});
        }
        if (view.confidence != nullptr) {
            metas[s].confidenceOffset = static_cast<std::uint32_t>(packedConfidence.size());
            packedConfidence.insert(packedConfidence.end(), view.confidence,
                                    view.confidence + pixels);
        }
    }
    if (packedConfidence.empty()) {
        packedConfidence.push_back(0.0f);
    }

    FusionParams params;
    params.voxelSize = static_cast<float>(options.voxelSize);
    params.mu = static_cast<float>(result.truncation);
    params.maxWeight = static_cast<float>(options.maxWeight);
    params.minIncidence = static_cast<float>(options.minIncidence);
    params.viewCount = static_cast<std::uint32_t>(views.size());

    auto deviceCoords = context.allocate<std::int32_t>(voxelCount * 3);
    auto deviceDepth = context.allocate<DepthF>(packedDepth.size());
    auto deviceConf = context.allocate<float>(packedConfidence.size());
    auto deviceMetas = context.allocate<ViewMetaF>(metas.size());
    auto deviceTsdf = context.allocate<float>(voxelCount);
    auto deviceWeight = context.allocate<float>(voxelCount);
    auto deviceFree = context.allocate<std::uint32_t>(voxelCount);
    auto deviceSamples = context.allocate<std::uint32_t>(voxelCount);

    context.wait(context.submit([&](sycl::handler& command, std::int32_t* destination) {
        command.copy(result.coords.data(), destination, result.coords.size());
    }, deviceCoords));
    context.wait(context.submit([&](sycl::handler& command, DepthF* destination) {
        command.copy(packedDepth.data(), destination, packedDepth.size());
    }, deviceDepth));
    context.wait(context.submit([&](sycl::handler& command, float* destination) {
        command.copy(packedConfidence.data(), destination, packedConfidence.size());
    }, deviceConf));
    context.wait(context.submit([&](sycl::handler& command, ViewMetaF* destination) {
        command.copy(metas.data(), destination, metas.size());
    }, deviceMetas));

    // One work item per voxel; the view loop and all accumulation happen in
    // registers, and each voxel writes its own state exactly once. Voxels are
    // independent, so the pass is launched in slices short enough for WDDM to
    // service the display and other clients between them.
    //
    // The launch shape is fixed, and the split decides only how many work-groups
    // a slice has. A bare parallel_for over the slice range is not enough: the
    // runtime then derives the work-group size from the range, and a range that
    // is not a multiple of the sub-group width it picked (16 of this device's
    // 8/16/32) does not agree bit for bit with an aligned one. Measured on this
    // A770 with the same 451584-voxel input: aligned ranges of 105472, 225792
    // and 451584 gave identical output, while a two-launch plan whose first
    // launch was 225794 moved 1768 tsdf and 273 weight values by up to 2.1e-6,
    // and the 1 ms pacing moved 175 of the voxels its unaligned final slice
    // covered. Padding each slice up to a whole work-group and masking the
    // surplus work-items here keeps one code path, so the split cannot change
    // the arithmetic; tests/gpu/fusion.cpp holds the three-pacing guarantee.
    LaunchPacer pacer(voxelCount, options.pacing);
    while (const auto slice = pacer.next()) {
        const std::size_t sliceFirst = slice->first;
        const std::size_t sliceCount = slice->count;
        const std::size_t padded = ((sliceCount + fusionWorkGroupSize - 1) / fusionWorkGroupSize) *
                                   fusionWorkGroupSize;
        pacer.complete(context, context.submit(
            [=](sycl::handler& command, const std::int32_t* coords, const DepthF* depthMaps,
                const float* confidences, const ViewMetaF* metas, float* tsdf, float* weight,
                std::uint32_t* freeCount, std::uint32_t* samples) {
                command.parallel_for(
                    sycl::nd_range<1>{padded, fusionWorkGroupSize},
                    [=](sycl::nd_item<1> item) [[sycl::reqd_work_group_size(fusionWorkGroupSize)]] {
                        const std::size_t offset = item.get_global_id(0);
                        // The pacer never hands out more than the remaining voxels,
                        // so the only surplus work-items are this padding.
                        if (offset >= sliceCount) {
                            return;
                        }
                        const std::size_t index = offset + sliceFirst;
                        const float vx = static_cast<float>(coords[index * 3 + 0]);
                        const float vy = static_cast<float>(coords[index * 3 + 1]);
                        const float vz = static_cast<float>(coords[index * 3 + 2]);
                        const F3 center{(vx + 0.5f) * params.voxelSize, (vy + 0.5f) * params.voxelSize,
                                        (vz + 0.5f) * params.voxelSize};
                        float localT = 0.0f;
                        float localW = 0.0f;
                        std::uint32_t localFree = 0;
                        std::uint32_t sampleCount = 0;
                        for (std::uint32_t s = 0; s < params.viewCount; ++s) {
                            const ViewMetaF& meta = metas[s];
                            float u = 0.0f;
                            float v = 0.0f;
                            float cameraZ = 0.0f;
                            if (!projectDevice(meta.camera, center.x, center.y, center.z, u, v, cameraZ)) {
                                continue;
                            }
                            const std::uint32_t sw = meta.camera.width;
                            const std::uint32_t sh = meta.camera.height;
                            if (u < 0.0f || v < 0.0f || u > static_cast<float>(sw - 1) ||
                                v > static_cast<float>(sh - 1)) {
                                continue;
                            }
                            const DepthF* depthMap = depthMaps + meta.depthOffset;
                            bool known = false;
                            const float mapDepth = depthBilinear(depthMap, sw, sh, u, v, known);
                            if (!known) {
                                continue;
                            }
                            const float sdist = mapDepth - cameraZ;
                            if (sdist > params.mu) {
                                ++localFree;
                                continue;
                            }
                            if (sdist < -params.mu) {
                                continue;
                            }
                            const float t = sycl::clamp(sdist / params.mu, -1.0f, 1.0f);
                            const F3 normal = depthNormalDevice(meta.camera, depthMap, sw, sh, u, v);
                            const auto& r = meta.camera.rotation;
                            const F3 camCenter{
                                -r[0] * meta.camera.translation[0] - r[3] * meta.camera.translation[1] -
                                    r[6] * meta.camera.translation[2],
                                -r[1] * meta.camera.translation[0] - r[4] * meta.camera.translation[1] -
                                    r[7] * meta.camera.translation[2],
                                -r[2] * meta.camera.translation[0] - r[5] * meta.camera.translation[1] -
                                    r[8] * meta.camera.translation[2]};
                            const F3 rayDir = normalizedF(center - camCenter);
                            const float incidence = dotF(normal * -1.0f, rayDir);
                            if (incidence < params.minIncidence) {
                                continue;
                            }
                            float confidence = 1.0f;
                            if (meta.confidenceOffset != 0xFFFFFFFFu) {
                                confidence = confidenceBilinear(confidences + meta.confidenceOffset, sw, sh,
                                                                u, v);
                            }
                            const float w = confidence * incidence;
                            if (w <= 0.0f) {
                                continue;
                            }
                            const float newWeight = sycl::min(localW + w, params.maxWeight);
                            localT = (localW * localT + w * t) / newWeight;
                            localW = newWeight;
                            ++sampleCount;
                        }
                        tsdf[index] = localT;
                        weight[index] = localW;
                        freeCount[index] = localFree;
                        samples[index] = sampleCount;
                    });
            },
            deviceCoords, deviceDepth, deviceConf, deviceMetas, deviceTsdf, deviceWeight, deviceFree,
            deviceSamples));
    }
    pacer.drain(context);

    result.stats.peakOwnedBytes = context.memoryStats().ownedBytes;

    result.tsdf.resize(voxelCount);
    result.weight.resize(voxelCount);
    result.freeCount.resize(voxelCount);
    context.wait(context.submit([&](sycl::handler& command, const float* source) {
        command.copy(source, result.tsdf.data(), result.tsdf.size());
    }, deviceTsdf));
    context.wait(context.submit([&](sycl::handler& command, const float* source) {
        command.copy(source, result.weight.data(), result.weight.size());
    }, deviceWeight));
    context.wait(context.submit([&](sycl::handler& command, const std::uint32_t* source) {
        command.copy(source, result.freeCount.data(), result.freeCount.size());
    }, deviceFree));
    std::vector<std::uint32_t> sampleCounts(voxelCount);
    context.wait(context.submit([&](sycl::handler& command, const std::uint32_t* source) {
        command.copy(source, sampleCounts.data(), sampleCounts.size());
    }, deviceSamples));
    context.checkpoint();

    result.stats.seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

    for (std::size_t i = 0; i < voxelCount; ++i) {
        const FusionVoxel voxel{result.tsdf[i], result.weight[i], result.freeCount[i]};
        result.stats.integratedSamples += sampleCounts[i];
        result.stats.freeSpaceSamples += result.freeCount[i];
        if (voxel.weight > 0.0f) {
            ++result.stats.integratedVoxels;
        }
        const VoxelClass cls = classifyVoxel(voxel, options.surfaceBand, options.minFreeCount);
        switch (cls) {
        case VoxelClass::free:
            ++result.stats.freeVoxels;
            break;
        case VoxelClass::surface:
            ++result.stats.surfaceVoxels;
            break;
        case VoxelClass::inside:
            ++result.stats.insideVoxels;
            break;
        case VoxelClass::outside:
            ++result.stats.outsideVoxels;
            break;
        case VoxelClass::unknown:
            ++result.stats.unknownVoxels;
            break;
        }
    }
    return result;
}

} // namespace arcmesh
