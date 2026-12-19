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

// The packed offset fields are 32-bit; the all-ones confidence offset means
// "no confidence map". A real confidence map may never start at the sentinel,
// and every packed range must stay representable end-to-end.
constexpr std::uint32_t kNoConfidenceOffset = 0xFFFFFFFFu;

[[nodiscard]] std::uint64_t checkedAdd(std::uint64_t left, std::uint64_t right,
                                       const char* what)
{
    if (left > std::numeric_limits<std::uint64_t>::max() - right) {
        throw std::overflow_error(std::string("GPU fusion ") + what + " overflows uint64.");
    }
    return left + right;
}

[[nodiscard]] std::uint64_t checkedMul(std::uint64_t left, std::uint64_t right,
                                       const char* what)
{
    if (left != 0 && right > std::numeric_limits<std::uint64_t>::max() / left) {
        throw std::overflow_error(std::string("GPU fusion ") + what + " overflows uint64.");
    }
    return left * right;
}

[[nodiscard]] std::size_t checkedSize(std::uint64_t value, const char* what)
{
    if (value > std::numeric_limits<std::size_t>::max()) {
        throw std::overflow_error(std::string("GPU fusion ") + what + " exceeds size_t.");
    }
    return static_cast<std::size_t>(value);
}

struct PackedPlan {
    std::vector<std::uint32_t> depthOffsets;
    std::vector<std::uint32_t> confidenceOffsets;
    std::uint64_t depthEntries = 0;
    std::uint64_t confidenceEntries = 0;
};

// Validate every packed range before allocating or touching any view pixel.
// Confidence is checked first so a sentinel collision is reported even when the
// same view set would also exceed the depth-offset range.
[[nodiscard]] PackedPlan planPackedViews(const std::vector<FusionView>& views)
{
    PackedPlan plan;
    plan.depthOffsets.resize(views.size());
    plan.confidenceOffsets.resize(views.size());
    std::uint64_t depthEntries = 0;
    std::uint64_t confidenceEntries = 0;
    for (std::size_t s = 0; s < views.size(); ++s) {
        const FusionView& view = views[s];
        const std::uint64_t pixels =
            checkedMul(view.camera.width, view.camera.height, "view pixel count");
        if (pixels == 0) {
            throw std::invalid_argument("Fusion view has zero pixels.");
        }
        if (view.confidence != nullptr) {
            if (confidenceEntries >= kNoConfidenceOffset) {
                throw std::overflow_error(
                    "GPU fusion packed confidence offset reaches the no-confidence sentinel ("
                    + std::to_string(confidenceEntries) + ").");
            }
            if (pixels > static_cast<std::uint64_t>(kNoConfidenceOffset) - confidenceEntries) {
                throw std::overflow_error(
                    "GPU fusion packed confidence offset range overflows uint32 (base "
                    + std::to_string(confidenceEntries) + ", pixels " + std::to_string(pixels) +
                    ").");
            }
            plan.confidenceOffsets[s] = static_cast<std::uint32_t>(confidenceEntries);
            confidenceEntries += pixels;
        } else {
            plan.confidenceOffsets[s] = kNoConfidenceOffset;
        }
        if (depthEntries >
            static_cast<std::uint64_t>(kNoConfidenceOffset) - pixels) {
            throw std::overflow_error(
                "GPU fusion packed depth offset range overflows uint32 (base " +
                std::to_string(depthEntries) + ", pixels " + std::to_string(pixels) + ").");
        }
        plan.depthOffsets[s] = static_cast<std::uint32_t>(depthEntries);
        depthEntries += pixels;
    }
    plan.depthEntries = depthEntries;
    plan.confidenceEntries = confidenceEntries;
    return plan;
}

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
    if (views.size() > kMaxGpuFusionViews) {
        throw std::invalid_argument(
            "At most " + std::to_string(kMaxGpuFusionViews) +
            " views are supported by GPU fusion (requested " + std::to_string(views.size()) + ").");
    }
    for (const FusionView& view : views) {
        if (view.depthMap == nullptr) {
            throw std::invalid_argument("Each view needs a depth map.");
        }
    }
    if (options.hostBudgetBytes == 0) {
        throw std::invalid_argument("GPU fusion hostBudgetBytes must be positive.");
    }
    if (options.pacing.maximumSlices == 0 || options.pacing.target.count() <= 0) {
        throw std::invalid_argument("Fusion pacing needs a positive target and slice budget.");
    }
    // Shared camera/option validation and the CPU block allocation are done once
    // in fuseViewsGpu, after the packed-offset and budget preflight, so a refused
    // or over-budget job never allocates any fusion scratch.
}

// Fixed work-group size for every integration launch: 256 is a whole number of
// each sub-group width this device offers (8, 16, 32) and inside its 1024 limit.
// Declaring it on the kernel too keeps the launch shape out of the pacer's
// hands, so a different split can only change the work-group count.
constexpr std::size_t fusionWorkGroupSize = 256;

} // namespace

GpuFusionResult fuseViewsGpu(DeviceContext& context, const std::vector<FusionView>& views,
                             const GpuFusionOptions& options, const SurfaceBlockCensus* census)
{
    validateGpuFusionInputs(views, options);
    const PackedPlan packedPlan = planPackedViews(views);
    const auto start = std::chrono::steady_clock::now();
    KernelTelemetry telemetry;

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
    // The census is the first allocation this call makes. Giving it the same host
    // budget the exact footprint is later checked against means an over-budget job
    // is stopped while the sparse keys are being built, not after they exist.
    cpuOptions.budgetBytes = options.hostBudgetBytes;
    SurfaceBlockCensus localCensus;
    const SurfaceBlockCensus* active = census;
    if (active == nullptr) {
        localCensus = censusSurfaceBlocks(views, cpuOptions);
        active = &localCensus;
    }
    const std::uint64_t censusBytes = active->peakBytes;
    result.stats.depthPixelsUsed = active->depthPixelsUsed;
    result.stats.activeBlocks = active->keys.size();
    const std::vector<FusionBlockKey>& keys = active->keys;

    // Flatten blocks to a voxel list: key-sorted blocks, voxel-major within.
    const std::uint32_t blockSize = options.blockSize;
    const std::uint64_t voxelsPerBlock64 =
        checkedMul(checkedMul(blockSize, blockSize, "voxels per block"), blockSize,
                   "voxels per block");
    const std::size_t voxelsPerBlock = checkedSize(voxelsPerBlock64, "voxels per block");
    if (voxelsPerBlock != 0 && keys.size() > std::numeric_limits<std::size_t>::max() / voxelsPerBlock) {
        throw std::overflow_error("GPU fusion voxel count overflows size_t.");
    }
    const std::size_t voxelCount = keys.size() * voxelsPerBlock;
    const std::size_t coordinateCount = checkedSize(
        checkedMul(voxelCount, 3, "coordinate count"), "coordinate count");
    result.stats.totalVoxels = voxelCount;

    // Exact host and device footprint of this call. The device budget is checked
    // before any USM allocation, so an over-budget job cannot allocate a prefix of
    // its buffers and fail late. Host scratch is checked before packing/resizing.
    const std::uint64_t packedDepthCount = packedPlan.depthEntries;
    const std::uint64_t packedConfidenceCount =
        std::max<std::uint64_t>(packedPlan.confidenceEntries, 1);
    std::uint64_t hostBytes =
        checkedMul(keys.capacity(), sizeof(FusionBlockKey), "host block keys");
    auto addHost = [&](std::uint64_t count, std::uint64_t element, const char* what) {
        hostBytes = checkedAdd(
            hostBytes, checkedMul(count, element, what), what);
    };
    addHost(coordinateCount, sizeof(std::int32_t), "host coordinates");
    addHost(voxelCount, sizeof(float), "host tsdf");
    addHost(voxelCount, sizeof(float), "host weight");
    addHost(voxelCount, sizeof(std::uint32_t), "host free count");
    addHost(voxelCount, sizeof(std::uint32_t), "host sample count");
    addHost(packedDepthCount, sizeof(DepthF), "host packed depth");
    addHost(packedConfidenceCount, sizeof(float), "host packed confidence");
    addHost(views.size(), sizeof(ViewMetaF), "host view metadata");
    addHost(views.size(), 2 * sizeof(std::uint32_t), "host packed offsets");

    std::uint64_t deviceBytes = 0;
    auto addDevice = [&](std::uint64_t count, std::uint64_t element, const char* what) {
        deviceBytes = checkedAdd(
            deviceBytes, checkedMul(count, element, what), what);
    };
    addDevice(coordinateCount, sizeof(std::int32_t), "device coordinates");
    addDevice(packedDepthCount, sizeof(DepthF), "device packed depth");
    addDevice(packedConfidenceCount, sizeof(float), "device packed confidence");
    addDevice(views.size(), sizeof(ViewMetaF), "device view metadata");
    addDevice(voxelCount, sizeof(float), "device tsdf");
    addDevice(voxelCount, sizeof(float), "device weight");
    addDevice(voxelCount, sizeof(std::uint32_t), "device free count");
    addDevice(voxelCount, sizeof(std::uint32_t), "device sample count");

    const std::uint64_t peakHostBytes = std::max(hostBytes, censusBytes);
    if (peakHostBytes > options.hostBudgetBytes) {
        throw std::length_error(
            "GPU fusion host peak " + std::to_string(peakHostBytes) +
            " bytes (field arrays " + std::to_string(hostBytes) + ", census " +
            std::to_string(censusBytes) + ") exceeds hostBudgetBytes " +
            std::to_string(options.hostBudgetBytes) + ".");
    }
    // Reusable grow-only workspace slots (0x3000+), shared across fusion calls
    // on this context. Every buffer is fully rewritten before it is read
    // (uploads below; the kernel writes each voxel's state in registers), as
    // with fresh allocations. The preflight credits bytes this call will
    // reuse from a retained slot so retained workspace is not charged twice;
    // on a first call every credit is zero and the check is unchanged.
    constexpr std::uint64_t kCoordsSlot = 0x3000;
    constexpr std::uint64_t kDepthSlot = 0x3001;
    constexpr std::uint64_t kConfSlot = 0x3002;
    constexpr std::uint64_t kMetasSlot = 0x3003;
    constexpr std::uint64_t kTsdfSlot = 0x3004;
    constexpr std::uint64_t kWeightSlot = 0x3005;
    constexpr std::uint64_t kFreeSlot = 0x3006;
    constexpr std::uint64_t kSamplesSlot = 0x3007;
    const auto reusableBytes = [&context](std::uint64_t slot, std::uint64_t need) {
        return std::min<std::uint64_t>(context.workspaceSlotBytes(slot), need);
    };
    const std::uint64_t reusedDeviceBytes =
        reusableBytes(kCoordsSlot,
                      static_cast<std::uint64_t>(coordinateCount) * sizeof(std::int32_t)) +
        reusableBytes(kDepthSlot, packedDepthCount * sizeof(DepthF)) +
        reusableBytes(kConfSlot, packedConfidenceCount * sizeof(float)) +
        reusableBytes(kMetasSlot,
                      static_cast<std::uint64_t>(views.size()) * sizeof(ViewMetaF)) +
        reusableBytes(kTsdfSlot, static_cast<std::uint64_t>(voxelCount) * sizeof(float)) +
        reusableBytes(kWeightSlot, static_cast<std::uint64_t>(voxelCount) * sizeof(float)) +
        reusableBytes(kFreeSlot,
                      static_cast<std::uint64_t>(voxelCount) * sizeof(std::uint32_t)) +
        reusableBytes(kSamplesSlot,
                      static_cast<std::uint64_t>(voxelCount) * sizeof(std::uint32_t));

    const MemoryStats memory = context.memoryStats();
    std::uint64_t deviceBudget = memory.availableBytes + reusedDeviceBytes;
    if (options.deviceBudgetBytes > 0 && options.deviceBudgetBytes < deviceBudget) {
        deviceBudget = options.deviceBudgetBytes;
    }
    result.stats.requiredHostBytes = hostBytes;
    result.stats.peakHostBytes = peakHostBytes;
    result.stats.requiredDeviceBytes = deviceBytes;
    result.stats.deviceBudgetBytes = deviceBudget;
    if (deviceBytes > deviceBudget) {
        throw GpuError(GpuErrorCode::outOfBudget,
                       "GPU fusion needs " + std::to_string(deviceBytes) +
                           " device bytes, budget is " + std::to_string(deviceBudget) +
                           " (available " + std::to_string(memory.availableBytes) +
                           ", option " + std::to_string(options.deviceBudgetBytes) + ").");
    }

    result.coords.resize(coordinateCount);
    {
        std::size_t v = 0;
        for (const auto& key : keys) {
            const std::int64_t baseX = key.x * blockSize;
            const std::int64_t baseY = key.y * blockSize;
            const std::int64_t baseZ = key.z * blockSize;
            const std::int64_t lastX = baseX + static_cast<std::int64_t>(blockSize) - 1;
            const std::int64_t lastY = baseY + static_cast<std::int64_t>(blockSize) - 1;
            const std::int64_t lastZ = baseZ + static_cast<std::int64_t>(blockSize) - 1;
            if (baseX < std::numeric_limits<std::int32_t>::min() ||
                lastX > std::numeric_limits<std::int32_t>::max() ||
                baseY < std::numeric_limits<std::int32_t>::min() ||
                lastY > std::numeric_limits<std::int32_t>::max() ||
                baseZ < std::numeric_limits<std::int32_t>::min() ||
                lastZ > std::numeric_limits<std::int32_t>::max()) {
                throw std::out_of_range(
                    "GPU fusion block extends outside the int32 voxel coordinate range.");
            }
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

    // Pack per-view depth maps, confidences and metadata with the validated
    // 32-bit offsets. The buffers are sized once, so packing cannot reallocate or
    // touch device state.
    std::vector<DepthF> packedDepth(
        checkedSize(packedDepthCount, "packed depth count"));
    std::vector<float> packedConfidence(
        checkedSize(packedPlan.confidenceEntries, "packed confidence count"));
    std::vector<ViewMetaF> metas(views.size());
    std::size_t depthCursor = 0;
    std::size_t confidenceCursor = 0;
    for (std::size_t s = 0; s < views.size(); ++s) {
        const auto& view = views[s];
        metas[s].camera = toFloatCamera(view.camera);
        metas[s].depthOffset = packedPlan.depthOffsets[s];
        metas[s].confidenceOffset = packedPlan.confidenceOffsets[s];
        const std::size_t pixels = checkedSize(
            checkedMul(view.camera.width, view.camera.height, "view pixel count"),
            "view pixel count");
        for (std::size_t p = 0; p < pixels; ++p) {
            packedDepth[depthCursor++] = {static_cast<float>(view.depthMap[p].depth),
                                          view.depthMap[p].valid ? 1u : 0u};
        }
        if (view.confidence != nullptr) {
            for (std::size_t p = 0; p < pixels; ++p) {
                packedConfidence[confidenceCursor++] = view.confidence[p];
            }
        }
    }
    if (depthCursor != packedDepth.size() ||
        confidenceCursor != packedPlan.confidenceEntries) {
        throw std::logic_error("GPU fusion packing plan and packed data disagree.");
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

    auto deviceCoords = context.workspace<std::int32_t>(kCoordsSlot, voxelCount * 3);
    auto deviceDepth = context.workspace<DepthF>(kDepthSlot, packedDepth.size());
    auto deviceConf = context.workspace<float>(kConfSlot, packedConfidence.size());
    auto deviceMetas = context.workspace<ViewMetaF>(kMetasSlot, metas.size());
    auto deviceTsdf = context.workspace<float>(kTsdfSlot, voxelCount);
    auto deviceWeight = context.workspace<float>(kWeightSlot, voxelCount);
    auto deviceFree = context.workspace<std::uint32_t>(kFreeSlot, voxelCount);
    auto deviceSamples = context.workspace<std::uint32_t>(kSamplesSlot, voxelCount);

    // Queue every upload, then wait each in order (see the sweep): copies
    // pipeline on the in-order queue while checkpoints keep the per-copy
    // failure/cancellation behaviour before any kernel launches.
    const auto uploadCoords = context.submit(
        [&](sycl::handler& command, std::int32_t* destination) {
            command.copy(result.coords.data(), destination, result.coords.size());
        },
        deviceCoords);
    const auto uploadDepth = context.submit(
        [&](sycl::handler& command, DepthF* destination) {
            command.copy(packedDepth.data(), destination, packedDepth.size());
        },
        deviceDepth);
    const auto uploadConf = context.submit(
        [&](sycl::handler& command, float* destination) {
            command.copy(packedConfidence.data(), destination, packedConfidence.size());
        },
        deviceConf);
    const auto uploadMetas = context.submit(
        [&](sycl::handler& command, ViewMetaF* destination) {
            command.copy(metas.data(), destination, metas.size());
        },
        deviceMetas);
    context.waitRecorded(uploadCoords, telemetry, TransferDirection::upload);
    context.waitRecorded(uploadDepth, telemetry, TransferDirection::upload);
    context.waitRecorded(uploadConf, telemetry, TransferDirection::upload);
    context.waitRecorded(uploadMetas, telemetry, TransferDirection::upload);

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
    pacer.setTelemetry(&telemetry);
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

    result.stats.peakOwnedBytes = deviceBytes;

    result.tsdf.resize(voxelCount);
    result.weight.resize(voxelCount);
    result.freeCount.resize(voxelCount);
    std::vector<std::uint32_t> sampleCounts(voxelCount);
    // Queue every download, then wait each in order, as for the uploads.
    const auto downloadTsdf = context.submit(
        [&](sycl::handler& command, const float* source) {
            command.copy(source, result.tsdf.data(), result.tsdf.size());
        },
        deviceTsdf);
    const auto downloadWeight = context.submit(
        [&](sycl::handler& command, const float* source) {
            command.copy(source, result.weight.data(), result.weight.size());
        },
        deviceWeight);
    const auto downloadFree = context.submit(
        [&](sycl::handler& command, const std::uint32_t* source) {
            command.copy(source, result.freeCount.data(), result.freeCount.size());
        },
        deviceFree);
    const auto downloadSamples = context.submit(
        [&](sycl::handler& command, const std::uint32_t* source) {
            command.copy(source, sampleCounts.data(), sampleCounts.size());
        },
        deviceSamples);
    context.waitRecorded(downloadTsdf, telemetry, TransferDirection::download);
    context.waitRecorded(downloadWeight, telemetry, TransferDirection::download);
    context.waitRecorded(downloadFree, telemetry, TransferDirection::download);
    context.waitRecorded(downloadSamples, telemetry, TransferDirection::download);
    context.checkpoint();

    result.stats.seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    result.stats.telemetry = telemetry.snapshot();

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

std::uint64_t gpuFusionResidentHostBytes(const GpuFusionResult& result)
{
    std::uint64_t bytes = 0;
    auto add = [&](std::size_t capacity, std::uint64_t element, const char* what) {
        bytes = checkedAdd(bytes,
                           checkedMul(static_cast<std::uint64_t>(capacity), element, what), what);
    };
    add(result.coords.capacity(), sizeof(std::int32_t), "conversion resident coords");
    add(result.tsdf.capacity(), sizeof(float), "conversion resident tsdf");
    add(result.weight.capacity(), sizeof(float), "conversion resident weight");
    add(result.freeCount.capacity(), sizeof(std::uint32_t), "conversion resident free count");
    return bytes;
}

GpuHostConversionPlan planGpuHostConversion(std::uint64_t blocks, std::uint64_t voxels,
                                            std::uint32_t blockSize)
{
    if (blockSize == 0) {
        throw std::invalid_argument("GPU conversion needs a positive block size.");
    }
    const std::uint64_t voxelsPerBlock =
        checkedMul(checkedMul(blockSize, blockSize, "conversion voxels per block"), blockSize,
                   "conversion voxels per block");
    const std::uint64_t expected = checkedMul(blocks, voxelsPerBlock, "conversion voxels");
    if (voxels != expected) {
        throw std::invalid_argument(
            "GPU conversion voxel count " + std::to_string(voxels) + " does not match " +
            std::to_string(blocks) + " blocks of " + std::to_string(blockSize) + "^3.");
    }
    GpuHostConversionPlan plan;
    // The returned flat arrays: coords (3 int32), tsdf, weight, freeCount.
    constexpr std::uint64_t residentPerVoxel =
        3 * sizeof(std::int32_t) + 2 * sizeof(float) + sizeof(std::uint32_t);
    plan.residentBytes = checkedMul(voxels, residentPerVoxel, "conversion resident arrays");
    plan.fieldBytes = fusionConvertedFieldBytes(blocks, voxels, blockSize);
    plan.peakBytes = checkedAdd(plan.residentBytes, plan.fieldBytes, "conversion peak");
    return plan;
}

GpuHostConversionPlan planGpuHostConversion(std::uint64_t blocks, std::uint32_t blockSize)
{
    if (blockSize == 0) {
        throw std::invalid_argument("GPU conversion needs a positive block size.");
    }
    const std::uint64_t voxelsPerBlock =
        checkedMul(checkedMul(blockSize, blockSize, "conversion voxels per block"), blockSize,
                   "conversion voxels per block");
    return planGpuHostConversion(blocks,
                                 checkedMul(blocks, voxelsPerBlock, "conversion voxels"),
                                 blockSize);
}

GpuHostConversionPlan planGpuHostConversion(const GpuFusionResult& result)
{
    const std::uint64_t blocks = result.stats.activeBlocks;
    const std::uint64_t voxels = result.stats.totalVoxels;
    GpuHostConversionPlan plan = planGpuHostConversion(blocks, voxels, result.blockSize);
    const std::uint64_t coordsNeeded = checkedMul(voxels, 3, "conversion coordinate count");
    if (static_cast<std::uint64_t>(result.coords.size()) < coordsNeeded ||
        static_cast<std::uint64_t>(result.tsdf.size()) < voxels ||
        static_cast<std::uint64_t>(result.weight.size()) < voxels ||
        static_cast<std::uint64_t>(result.freeCount.size()) < voxels) {
        throw std::invalid_argument(
            "GPU conversion result vectors do not cover " + std::to_string(voxels) +
            " voxels (coords " + std::to_string(result.coords.size()) + ", tsdf " +
            std::to_string(result.tsdf.size()) + ", weight " +
            std::to_string(result.weight.size()) + ", free " +
            std::to_string(result.freeCount.size()) + ").");
    }
    plan.residentBytes = gpuFusionResidentHostBytes(result);
    plan.peakBytes = checkedAdd(plan.residentBytes, plan.fieldBytes, "conversion peak");
    return plan;
}

void enforceGpuHostConversionBudget(const GpuFusionResult& result, std::uint64_t budgetBytes)
{
    const GpuHostConversionPlan plan = planGpuHostConversion(result);
    if (budgetBytes != 0 && plan.peakBytes > budgetBytes) {
        throw std::length_error(
            "GPU fusion conversion peak " + std::to_string(plan.peakBytes) +
            " bytes (resident result " + std::to_string(plan.residentBytes) + ", converted field " +
            std::to_string(plan.fieldBytes) + ") exceeds the fusion working budget of " +
            std::to_string(budgetBytes) + " bytes.");
    }
}

} // namespace arcmesh
