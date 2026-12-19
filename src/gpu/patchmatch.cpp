#include "gpu/patchmatch.h"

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

using gpu::detail::OccF;
using gpu::detail::SourceMetaF;
using gpu::detail::finiteF;
using gpu::detail::kInfF;
using gpu::detail::luminanceAt;
using gpu::detail::luminanceBilinear;
using gpu::detail::occlusionBilinear;
using gpu::detail::projectDevice;
using gpu::detail::uniform01Device;
using gpu::detail::unprojectDevice;

// Per-pixel working state in the ping-pong buffers. aux: 0 = usable
// (interior, non-flat), 1 = border, 2 = flat, 3 = ray invalid (low support).
struct PmStateF {
    float nx = 0.0f;
    float ny = 0.0f;
    float nz = 1.0f;
    float d = 1.0f;
    float cost = kInfF;
    float secondCost = kInfF;
    float meanA = 0.0f;
    float varA = 0.0f;
    std::uint32_t support = 0;
    std::uint32_t aux = 1;
};
static_assert(std::is_trivially_copyable_v<PmStateF>);

struct PriorF {
    float depth = 0.0f;
    std::uint32_t valid = 0;
};
static_assert(std::is_trivially_copyable_v<PriorF>);

// Kernel parameters, captured by value.
struct PmParams {
    CameraFloat refCamera;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::uint32_t radius = 0;
    std::uint32_t sourceCount = 0;
    std::uint32_t minSupport = 1;
    float rhoMin = 0.0f;
    float rhoMax = 1.0f;
    float minDepth = 0.5f;
    float maxDepth = 8.0f;
    float flatEps = 1e-8f;
    float occMargin = 0.02f;
    float consistencyEps = 0.02f;
    std::uint32_t minConsistentViews = 1;
    bool occlusionCheck = true;
    bool geometryCheck = true;
    bool trimWorst = false;
    bool hasPrior = false;
    std::uint64_t seed = 0;
    float seedTilt = 0.8f;
    float pertDepth = 0.2f;
    float pertAngle = 0.35f;
    float decayPow = 1.0f;
    float globalFrac = 0.25f;
    float ambigFrac = 0.02f;
    std::uint32_t iteration = 0;
    std::uint32_t color = 0;
};
static_assert(std::is_trivially_copyable_v<PmParams>);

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
inline F3 operator+(const F3& a, const F3& b)
{
    return {a.x + b.x, a.y + b.y, a.z + b.z};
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

// Rodrigues rotation of n around a unit axis by theta.
inline F3 rotateAroundF(const F3& n, const F3& axis, float theta)
{
    const float c = sycl::cos(theta);
    const float s = sycl::sin(theta);
    return normalizedF(n * c + crossF(axis, n) * s + axis * (dotF(axis, n) * (1.0f - c)));
}

// Plane-warped multi-view ZNCC of one hypothesis (n . X = d in the reference
// camera frame) at reference pixel (x, y), mirroring the CPU
// scorePlaneHypothesis: each patch offset is unprojected at the plane depth
// there and projected into every source at its own warped position.
void scorePlaneDevice(const PmParams& p, const float* refImage, const float* sourceImages,
                      const SourceMetaF* metas, const OccF* occ, float x, float y, float meanA,
                      float varA, const F3& n, float d, float& cost, std::uint32_t& support)
{
    cost = kInfF;
    support = 0;
    if (!finiteF(d) || d <= 0.0f || !finiteF(n.x) || !finiteF(n.y) || !finiteF(n.z)) {
        return;
    }
    const std::size_t patchN =
        static_cast<std::size_t>(2 * p.radius + 1) * (2 * p.radius + 1);
    float costSum = 0.0f;
    float worstCost = 0.0f;
    std::uint32_t supportCount = 0;
    for (std::uint32_t s = 0; s < p.sourceCount; ++s) {
        const SourceMetaF& meta = metas[s];
        const float* sourceImage = sourceImages + meta.imageOffset;
        const std::uint32_t sw = meta.camera.width;
        const std::uint32_t sh = meta.camera.height;
        float sumB = 0.0f;
        float sumsqB = 0.0f;
        float sumAB = 0.0f;
        bool patchOk = true;
        for (std::int32_t dy = -static_cast<std::int32_t>(p.radius);
             dy <= static_cast<std::int32_t>(p.radius) && patchOk; ++dy) {
            for (std::int32_t dx = -static_cast<std::int32_t>(p.radius);
                 dx <= static_cast<std::int32_t>(p.radius); ++dx) {
                const float ox = x + static_cast<float>(dx);
                const float oy = y + static_cast<float>(dy);
                float rx = 0.0f;
                float ry = 0.0f;
                float rz = 0.0f;
                if (!unprojectDevice(p.refCamera, ox, oy, 1.0f, rx, ry, rz)) {
                    patchOk = false;
                    break;
                }
                const F3 ray{rx, ry, rz};
                const float denominator = dotF(n, ray);
                if (!(denominator > 1e-9f)) {
                    patchOk = false;
                    break;
                }
                const float offsetDepth = d / denominator;
                float wx = 0.0f;
                float wy = 0.0f;
                float wz = 0.0f;
                if (!unprojectDevice(p.refCamera, ox, oy, offsetDepth, wx, wy, wz)) {
                    patchOk = false;
                    break;
                }
                float u = 0.0f;
                float v = 0.0f;
                float cameraZ = 0.0f;
                if (!projectDevice(meta.camera, wx, wy, wz, u, v, cameraZ)) {
                    patchOk = false;
                    break;
                }
                if (u < 0.0f || v < 0.0f || u > static_cast<float>(sw - 1) ||
                    v > static_cast<float>(sh - 1)) {
                    patchOk = false;
                    break;
                }
                if (p.occlusionCheck && meta.occlusionOffset != 0xFFFFFFFFu) {
                    bool known = false;
                    const float occDepth = occlusionBilinear(occ + meta.occlusionOffset, sw, sh,
                                                             u, v, known);
                    if (known && occDepth < cameraZ * (1.0f - p.occMargin)) {
                        patchOk = false;
                        break;
                    }
                }
                bool ok = false;
                const float b = luminanceBilinear(sourceImage, sw, sh, u, v, ok);
                if (!ok) {
                    patchOk = false;
                    break;
                }
                const float a = luminanceAt(refImage, p.width, p.height,
                                            static_cast<std::uint32_t>(x + dx),
                                            static_cast<std::uint32_t>(y + dy));
                sumB += b;
                sumsqB += b * b;
                sumAB += a * b;
            }
        }
        if (!patchOk) {
            continue;
        }
        const float meanB = sumB / static_cast<float>(patchN);
        const float varB = sumsqB / static_cast<float>(patchN) - meanB * meanB;
        if (varB < p.flatEps) {
            continue;
        }
        const float cross = sumAB / static_cast<float>(patchN) - meanA * meanB;
        const float ncc = sycl::clamp(cross / sycl::sqrt(varA * varB), -1.0f, 1.0f);
        const float cost = 1.0f - ncc;
        costSum += cost;
        worstCost = sycl::max(worstCost, cost);
        ++supportCount;
    }
    if (supportCount == 0) {
        return;
    }
    cost = p.trimWorst && supportCount >= 3
               ? (costSum - worstCost) / static_cast<float>(supportCount - 1)
               : costSum / static_cast<float>(supportCount);
    support = supportCount;
}

void validateGpuPatchMatchInputs(const Camera& reference, const GpuSweepImage& referenceImage,
                                 const std::vector<GpuPatchMatchSource>& sources,
                                 const GpuPatchMatchOptions& options, const SweepResult* prior)
{
    auto checkImage = [](const Camera& camera, const GpuSweepImage& image, const char* what) {
        if (image.pixels == nullptr) {
            throw std::invalid_argument(std::string(what) + " image has no pixels.");
        }
        if (image.width != camera.width || image.height != camera.height) {
            throw std::invalid_argument(std::string(what) +
                                        " image dimensions must match its camera.");
        }
    };
    requireValidCamera(reference);
    checkImage(reference, referenceImage, "Reference");
    if (sources.empty()) {
        throw std::invalid_argument("At least one source view is required.");
    }
    if (sources.size() > 8) {
        throw std::invalid_argument("At most 8 source views are supported.");
    }
    for (const auto& source : sources) {
        requireValidCamera(source.camera);
        checkImage(source.camera, source.image, "Source");
    }
    if (!std::isfinite(options.minDepth) || options.minDepth <= 0.0) {
        throw std::invalid_argument("minDepth must be finite and positive.");
    }
    if (!std::isfinite(options.maxDepth) || options.maxDepth <= options.minDepth) {
        throw std::invalid_argument("maxDepth must be finite and greater than minDepth.");
    }
    if (options.patchRadius < 1 || options.patchRadius > 8) {
        throw std::invalid_argument("patchRadius must be in [1, 8].");
    }
    if (options.minSupport < 1) {
        throw std::invalid_argument("minSupport must be at least 1.");
    }
    if (options.iterations < 1) {
        throw std::invalid_argument("iterations must be at least 1.");
    }
    if (!std::isfinite(options.flatVarianceEpsilon) || options.flatVarianceEpsilon < 0.0) {
        throw std::invalid_argument("flatVarianceEpsilon must be finite and non-negative.");
    }
    if (!std::isfinite(options.occlusionMargin) || options.occlusionMargin < 0.0 ||
        options.occlusionMargin >= 1.0) {
        throw std::invalid_argument("occlusionMargin must be finite and in [0, 1).");
    }
    if (!std::isfinite(options.seedNormalTilt) || options.seedNormalTilt < 0.0) {
        throw std::invalid_argument("seedNormalTilt must be finite and non-negative.");
    }
    if (!std::isfinite(options.perturbationInverseDepth) || options.perturbationInverseDepth < 0.0 ||
        options.perturbationInverseDepth > 1.0) {
        throw std::invalid_argument("perturbationInverseDepth must be finite and in [0, 1].");
    }
    if (!std::isfinite(options.perturbationNormalAngle) || options.perturbationNormalAngle < 0.0) {
        throw std::invalid_argument("perturbationNormalAngle must be finite and non-negative.");
    }
    if (!std::isfinite(options.perturbationDecay) || options.perturbationDecay <= 0.0 ||
        options.perturbationDecay > 1.0) {
        throw std::invalid_argument("perturbationDecay must be finite and in (0, 1].");
    }
    if (!std::isfinite(options.globalProposalFraction) || options.globalProposalFraction < 0.0 ||
        options.globalProposalFraction > 1.0) {
        throw std::invalid_argument("globalProposalFraction must be finite and in [0, 1].");
    }
    if (!std::isfinite(options.ambiguityDepthFraction) || options.ambiguityDepthFraction <= 0.0 ||
        options.ambiguityDepthFraction > 1.0) {
        throw std::invalid_argument("ambiguityDepthFraction must be finite and in (0, 1].");
    }
    if (!std::isfinite(options.consistencyEpsilon) || options.consistencyEpsilon <= 0.0) {
        throw std::invalid_argument("consistencyEpsilon must be finite and positive.");
    }
    if (options.minConsistentViews < 1) {
        throw std::invalid_argument("minConsistentViews must be at least 1.");
    }
    if (options.pacing.maximumSlices == 0 || options.pacing.target.count() <= 0) {
        throw std::invalid_argument("Launch pacing needs a positive target and slice budget.");
    }
    if (prior != nullptr) {
        if (prior->width != reference.width || prior->height != reference.height ||
            prior->pixels.size() != static_cast<std::size_t>(reference.width) * reference.height) {
            throw std::invalid_argument("sweepPrior dimensions must match the reference view.");
        }
    }
}

} // namespace

GpuPatchMatchResult patchMatchGpu(DeviceContext& context, const Camera& reference,
                                  const GpuSweepImage& referenceImage,
                                  const std::vector<GpuPatchMatchSource>& sources,
                                  const GpuPatchMatchOptions& options, const SweepResult* prior)
{
    validateGpuPatchMatchInputs(reference, referenceImage, sources, options, prior);
    const auto start = std::chrono::steady_clock::now();
    KernelTelemetry telemetry;

    GpuPatchMatchResult result;
    result.width = reference.width;
    result.height = reference.height;
    result.stats.pixelCount = static_cast<std::size_t>(reference.width) * reference.height;

    // Pack source images, occlusion maps and metadata like the GPU sweep.
    std::vector<float> packedSources;
    std::vector<OccF> packedOcclusion;
    std::vector<SourceMetaF> metas(sources.size());
    for (std::size_t s = 0; s < sources.size(); ++s) {
        const auto& source = sources[s];
        metas[s].camera = toFloatCamera(source.camera);
        metas[s].imageOffset = static_cast<std::uint32_t>(packedSources.size());
        const std::size_t count =
            static_cast<std::size_t>(source.image.width) * source.image.height * 3;
        packedSources.insert(packedSources.end(), source.image.pixels,
                             source.image.pixels + count);
        if (source.occlusionDepth != nullptr) {
            metas[s].occlusionOffset = static_cast<std::uint32_t>(packedOcclusion.size());
            const std::size_t pixels =
                static_cast<std::size_t>(source.image.width) * source.image.height;
            packedOcclusion.reserve(packedOcclusion.size() + pixels);
            for (std::size_t p = 0; p < pixels; ++p) {
                packedOcclusion.push_back({static_cast<float>(source.occlusionDepth[p].depth),
                                           source.occlusionDepth[p].valid ? 1u : 0u});
            }
        }
    }
    if (packedOcclusion.empty()) {
        packedOcclusion.push_back({});
    }
    std::vector<PriorF> priorData(1, PriorF{});
    if (prior != nullptr) {
        priorData.resize(prior->pixels.size());
        for (std::size_t p = 0; p < prior->pixels.size(); ++p) {
            priorData[p] = {static_cast<float>(prior->pixels[p].depth),
                            prior->pixels[p].valid ? 1u : 0u};
        }
    }

    PmParams params;
    params.refCamera = toFloatCamera(reference);
    params.width = reference.width;
    params.height = reference.height;
    params.radius = options.patchRadius;
    params.sourceCount = static_cast<std::uint32_t>(sources.size());
    params.trimWorst = options.trimWorstSource;
    params.minSupport = options.minSupport;
    params.rhoMin = static_cast<float>(1.0 / options.maxDepth);
    params.rhoMax = static_cast<float>(1.0 / options.minDepth);
    params.minDepth = static_cast<float>(options.minDepth);
    params.maxDepth = static_cast<float>(options.maxDepth);
    params.flatEps = static_cast<float>(options.flatVarianceEpsilon);
    params.occMargin = static_cast<float>(options.occlusionMargin);
    params.consistencyEps = static_cast<float>(options.consistencyEpsilon);
    params.minConsistentViews = options.minConsistentViews;
    params.occlusionCheck = options.occlusionCheck;
    params.geometryCheck = options.geometryCheck;
    params.hasPrior = prior != nullptr;
    params.seed = options.seed;
    params.seedTilt = static_cast<float>(options.seedNormalTilt);
    params.pertDepth = static_cast<float>(options.perturbationInverseDepth);
    params.pertAngle = static_cast<float>(options.perturbationNormalAngle);
    params.globalFrac = static_cast<float>(options.globalProposalFraction);
    params.ambigFrac = static_cast<float>(options.ambiguityDepthFraction);

    const std::uint32_t width = reference.width;
    const std::uint32_t height = reference.height;
    const std::uint32_t radius = options.patchRadius;
    const std::size_t pixelCount = static_cast<std::size_t>(width) * height;
    const std::size_t refFloats = pixelCount * 3;
    // Reference pixels are independent inside one pass, so each launch covers
    // only a slice of pixels: WDDM schedules between dispatches, and one pass
    // over the whole image would stall the display for its entire duration.
    const std::size_t patchN = static_cast<std::size_t>(2 * radius + 1) * (2 * radius + 1);

    // Reusable grow-only workspace (slots 0x2000+) instead of eight cold USM
    // allocations per view. State A is fully written by the init pass, state B
    // by the first checkerboard pass (copy-through of the opposite color) and
    // the output by the final pass, so retained contents are never read, as
    // with fresh allocations. callDeviceBytes preserves the historical
    // peakOwnedBytes meaning (this call's buffers).
    constexpr std::uint64_t kRefSlot = 0x2000;
    constexpr std::uint64_t kSourcesSlot = 0x2001;
    constexpr std::uint64_t kOccSlot = 0x2002;
    constexpr std::uint64_t kMetasSlot = 0x2003;
    constexpr std::uint64_t kPriorSlot = 0x2004;
    constexpr std::uint64_t kStateASlot = 0x2005;
    constexpr std::uint64_t kStateBSlot = 0x2006;
    constexpr std::uint64_t kOutSlot = 0x2007;
    auto deviceRef = context.workspace<float>(kRefSlot, refFloats);
    auto deviceSources = context.workspace<float>(kSourcesSlot, packedSources.size());
    auto deviceOcc = context.workspace<OccF>(kOccSlot, packedOcclusion.size());
    auto deviceMetas = context.workspace<SourceMetaF>(kMetasSlot, metas.size());
    auto devicePrior = context.workspace<PriorF>(kPriorSlot, priorData.size());
    auto deviceStateA = context.workspace<PmStateF>(kStateASlot, pixelCount);
    auto deviceStateB = context.workspace<PmStateF>(kStateBSlot, pixelCount);
    auto deviceOut = context.workspace<GpuPatchMatchPixel>(kOutSlot, pixelCount);
    const std::uint64_t callDeviceBytes =
        static_cast<std::uint64_t>(refFloats) * sizeof(float) +
        static_cast<std::uint64_t>(packedSources.size()) * sizeof(float) +
        static_cast<std::uint64_t>(packedOcclusion.size()) * sizeof(OccF) +
        static_cast<std::uint64_t>(metas.size()) * sizeof(SourceMetaF) +
        static_cast<std::uint64_t>(priorData.size()) * sizeof(PriorF) +
        static_cast<std::uint64_t>(pixelCount) * sizeof(PmStateF) * 2 +
        static_cast<std::uint64_t>(pixelCount) * sizeof(GpuPatchMatchPixel);

    // Queue every upload, then wait each in order (see the sweep): copies
    // pipeline on the in-order queue while checkpoints keep the per-copy
    // failure/cancellation behaviour before any kernel launches.
    const auto uploadRef = context.submit(
        [&](sycl::handler& command, float* destination) {
            command.copy(referenceImage.pixels, destination, refFloats);
        },
        deviceRef);
    const auto uploadSources = context.submit(
        [&](sycl::handler& command, float* destination) {
            command.copy(packedSources.data(), destination, packedSources.size());
        },
        deviceSources);
    const auto uploadOcc = context.submit(
        [&](sycl::handler& command, OccF* destination) {
            command.copy(packedOcclusion.data(), destination, packedOcclusion.size());
        },
        deviceOcc);
    const auto uploadMetas = context.submit(
        [&](sycl::handler& command, SourceMetaF* destination) {
            command.copy(metas.data(), destination, metas.size());
        },
        deviceMetas);
    const auto uploadPrior = context.submit(
        [&](sycl::handler& command, PriorF* destination) {
            command.copy(priorData.data(), destination, priorData.size());
        },
        devicePrior);
    context.waitRecorded(uploadRef, telemetry, TransferDirection::upload);
    context.waitRecorded(uploadSources, telemetry, TransferDirection::upload);
    context.waitRecorded(uploadOcc, telemetry, TransferDirection::upload);
    context.waitRecorded(uploadMetas, telemetry, TransferDirection::upload);
    context.waitRecorded(uploadPrior, telemetry, TransferDirection::upload);

    // Init kernel: patch statistics, border/flat classification, seed
    // hypothesis (prior or counter-RNG random) and its initial score.
    LaunchPacer pacer(height, options.pacing, context.sliceSeed(2, height).value_or(0));
    pacer.setTelemetry(&telemetry);
    while (const auto slice = pacer.next()) {
        const auto sliceFirst = static_cast<std::uint32_t>(slice->first);
        const auto sliceCount = static_cast<std::uint32_t>(slice->count);
        pacer.complete(context, context.submit(
            [=](sycl::handler& command, const float* refImage, const float* sourceImages,
                const OccF* occ, const SourceMetaF* metas, const PriorF* prior, PmStateF* stateA,
                PmStateF* stateB, GpuPatchMatchPixel* out) {
                command.parallel_for(
                    sycl::range<2>{width, sliceCount}, [=](sycl::id<2> id) {
                                         const std::uint32_t x =
                                             static_cast<std::uint32_t>(id[0]);
                                         const std::uint32_t y =
                                             sliceFirst + static_cast<std::uint32_t>(id[1]);
                                         if (x >= width || y >= height) {
                                             return;
                                         }
                                         const auto index = static_cast<std::size_t>(y) * width + x;
                                         PmStateF st;
                                         if (x < radius || x >= width - radius || y < radius ||
                                             y >= height - radius) {
                                             st.aux = 1;
                                             stateA[index] = st;
                                             return;
                                         }
                                         float sumA = 0.0f;
                                         for (std::int32_t dy = -static_cast<std::int32_t>(radius);
                                              dy <= static_cast<std::int32_t>(radius); ++dy) {
                                             for (std::int32_t dx = -static_cast<std::int32_t>(radius);
                                                  dx <= static_cast<std::int32_t>(radius); ++dx) {
                                                 sumA += luminanceAt(refImage, width, height,
                                                                     x + dx, y + dy);
                                             }
                                         }
                                         const float meanA = sumA / static_cast<float>(patchN);
                                         float varA = 0.0f;
                                         for (std::int32_t dy = -static_cast<std::int32_t>(radius);
                                              dy <= static_cast<std::int32_t>(radius); ++dy) {
                                             for (std::int32_t dx = -static_cast<std::int32_t>(radius);
                                                  dx <= static_cast<std::int32_t>(radius); ++dx) {
                                                 const float delta =
                                                     luminanceAt(refImage, width, height, x + dx,
                                                                 y + dy) -
                                                     meanA;
                                                 varA += delta * delta;
                                             }
                                         }
                                         varA /= static_cast<float>(patchN);
                                         if (varA < params.flatEps) {
                                             st.aux = 2;
                                             stateA[index] = st;
                                             return;
                                         }
                                         float rx = 0.0f;
                                         float ry = 0.0f;
                                         float rz = 0.0f;
                                         if (!unprojectDevice(params.refCamera, static_cast<float>(x),
                                                              static_cast<float>(y), 1.0f, rx, ry, rz)) {
                                             st.aux = 3;
                                             stateA[index] = st;
                                             return;
                                         }
                                         const F3 ray{rx, ry, rz};
                                         st.aux = 0;
                                         st.meanA = meanA;
                                         st.varA = varA;
                                         F3 n{0.0f, 0.0f, 1.0f};
                                         float d = 1.0f;
                                         if (params.hasPrior && prior[index].valid != 0) {
                                             n = {0.0f, 0.0f, 1.0f};
                                             d = sycl::clamp(prior[index].depth, params.minDepth,
                                                             params.maxDepth);
                                         } else {
                                             const float u0 =
                                                 uniform01Device(params.seed, index, 0, 0);
                                             const float u1 =
                                                 uniform01Device(params.seed, index, 0, 1);
                                             const float u2 =
                                                 uniform01Device(params.seed, index, 0, 2);
                                             const float rho = params.rhoMin +
                                                               (params.rhoMax - params.rhoMin) * u0;
                                             const float a = 2.0f * u1 - 1.0f;
                                             const float b = 2.0f * u2 - 1.0f;
                                             const F3 nd{ray.x + params.seedTilt * a,
                                                         ray.y + params.seedTilt * b, ray.z};
                                             n = normalizedF(nd);
                                             d = dotF(n, ray) / rho;
                                         }
                                         st.nx = n.x;
                                         st.ny = n.y;
                                         st.nz = n.z;
                                         st.d = d;
                                         float cost = kInfF;
                                         std::uint32_t support = 0;
                                         scorePlaneDevice(params, refImage, sourceImages, metas, occ,
                                                          static_cast<float>(x), static_cast<float>(y),
                                                          meanA, varA, n, d, cost, support);
                                         st.cost = cost;
                                         st.support = support;
                                         st.secondCost = kInfF;
                                         stateA[index] = st;
                                     });
            },
            deviceRef, deviceSources, deviceOcc, deviceMetas, devicePrior, deviceStateA, deviceStateB,
            deviceOut));
    }
    pacer.drain(context);
    context.recordSliceSeed(2, height, pacer.sliceSize());

    // Checkerboard update passes with ping-pong buffers: each pass reads the
    // source buffer and writes the destination buffer for ALL pixels (copying
    // the opposite color unchanged), so the 8-neighborhood read is race-free.
    // One pacer serves every pass so the learned slice size carries over.
    LaunchPacer iterationPacer(height, options.pacing,
                               context.sliceSeed(3, height).value_or(0));
    iterationPacer.setTelemetry(&telemetry);
    for (std::uint32_t iteration = 0; iteration < options.iterations; ++iteration) {
        params.iteration = iteration;
        params.decayPow =
            static_cast<float>(std::pow(options.perturbationDecay, static_cast<double>(iteration)));
        for (std::uint32_t color = 0; color < 2; ++color) {
            params.color = color;
            const bool aToB = (color == 0);
            auto& src = aToB ? deviceStateA : deviceStateB;
            auto& dst = aToB ? deviceStateB : deviceStateA;
            iterationPacer.reset();
            while (const auto slice = iterationPacer.next()) {
                const auto sliceFirst = static_cast<std::uint32_t>(slice->first);
                const auto sliceCount = static_cast<std::uint32_t>(slice->count);
                iterationPacer.complete(context, context.submit(
                    [=](sycl::handler& command, const float* refImage, const float* sourceImages,
                        const OccF* occ, const SourceMetaF* metas, const PriorF* prior,
                        PmStateF* stateA, PmStateF* stateB, GpuPatchMatchPixel* out) {
                        command.parallel_for(
                            sycl::range<2>{width, sliceCount}, [=](sycl::id<2> id) {
                                const std::uint32_t x = static_cast<std::uint32_t>(id[0]);
                                const std::uint32_t y =
                                    sliceFirst + static_cast<std::uint32_t>(id[1]);
                                if (x >= width || y >= height) {
                                    return;
                                }
                                const auto index = static_cast<std::size_t>(y) * width + x;
                                const PmStateF* srcBuf = aToB ? stateA : stateB;
                                PmStateF* dstBuf = aToB ? stateB : stateA;
                                PmStateF st = srcBuf[index];
                                if ((x + y) % 2 != params.color || st.aux != 0) {
                                    dstBuf[index] = st;
                                    return;
                                }
                                float rx = 0.0f;
                                float ry = 0.0f;
                                float rz = 0.0f;
                                if (!unprojectDevice(params.refCamera, static_cast<float>(x),
                                                     static_cast<float>(y), 1.0f, rx, ry, rz)) {
                                    dstBuf[index] = st;
                                    return;
                                }
                                const F3 ray{rx, ry, rz};
                                const F3 n{st.nx, st.ny, st.nz};
                                const float d = st.d;
                                const float rhoCurrent = dotF(n, ray) / d;

                                struct Cand {
                                    F3 n;
                                    float d;
                                };
                                // Current plane, eight propagated neighbours, two
                                // perturbation depths, one random normal and one
                                // global proposal: capacity must cover all of them.
                                constexpr int kCandidateCapacity = 13;
                                Cand cands[kCandidateCapacity];
                                float candRho[kCandidateCapacity];
                                float candCost[kCandidateCapacity];
                                std::uint32_t candSupport[kCandidateCapacity];
                                bool candOk[kCandidateCapacity];
                                int nc = 0;
                                cands[nc] = {n, d};
                                candRho[nc] = rhoCurrent;
                                ++nc;
                                static const std::int32_t offsets[8][2] = {
                                    {1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, 1}, {-1, 1}, {1, -1}, {-1, -1}};
                                for (const auto& offset : offsets) {
                                    const std::int64_t nx =
                                        static_cast<std::int64_t>(x) + offset[0];
                                    const std::int64_t ny =
                                        static_cast<std::int64_t>(y) + offset[1];
                                    if (nx < 0 || ny < 0 || nx >= static_cast<std::int64_t>(width) ||
                                        ny >= static_cast<std::int64_t>(height)) {
                                        continue;
                                    }
                                    const PmStateF& nb =
                                        srcBuf[static_cast<std::size_t>(ny) * width +
                                               static_cast<std::size_t>(nx)];
                                    if (nb.aux != 0) {
                                        continue;
                                    }
                                    const F3 nn{nb.nx, nb.ny, nb.nz};
                                    const float denominator = dotF(nn, ray);
                                    if (!(denominator > 1e-9f)) {
                                        continue;
                                    }
                                    const float rho = denominator / nb.d;
                                    if (rho < params.rhoMin || rho > params.rhoMax) {
                                        continue;
                                    }
                                    cands[nc] = {nn, nb.d};
                                    candRho[nc] = rho;
                                    ++nc;
                                }
                                std::uint32_t slot = 10;
                                const float delta = params.pertDepth * params.decayPow;
                                const float alpha = params.pertAngle * params.decayPow;
                                for (int sign = -1; sign <= 1; sign += 2) {
                                    const float rho = sycl::clamp(
                                        rhoCurrent * (1.0f + static_cast<float>(sign) * delta),
                                        params.rhoMin, params.rhoMax);
                                    cands[nc] = {n, dotF(n, ray) / rho};
                                    candRho[nc] = rho;
                                    ++nc;
                                    ++slot;
                                }
                                {
                                    const float ax = 2.0f * uniform01Device(params.seed, index,
                                                                            params.iteration, slot++) -
                                                     1.0f;
                                    const float ay = 2.0f * uniform01Device(params.seed, index,
                                                                            params.iteration, slot++) -
                                                     1.0f;
                                    const float az = 2.0f * uniform01Device(params.seed, index,
                                                                            params.iteration, slot++) -
                                                     1.0f;
                                    const float theta =
                                        (2.0f * uniform01Device(params.seed, index, params.iteration,
                                                                slot++) -
                                         1.0f) * alpha;
                                    const F3 axis{ax, ay, az};
                                    if (normF(axis) > 1e-6f) {
                                        const F3 perturbed =
                                            rotateAroundF(n, normalizedF(axis), theta);
                                        if (nc < kCandidateCapacity &&
                                            dotF(perturbed, ray) > 0.05f) {
                                            cands[nc] = {perturbed, dotF(perturbed, ray) / rhoCurrent};
                                            candRho[nc] = rhoCurrent;
                                            ++nc;
                                        }
                                    }
                                }
                                if (nc < kCandidateCapacity &&
                                    uniform01Device(params.seed, index, params.iteration, slot++) <
                                        params.globalFrac) {
                                    const float rho =
                                        params.rhoMin +
                                        (params.rhoMax - params.rhoMin) *
                                            uniform01Device(params.seed, index, params.iteration,
                                                            slot++);
                                    const float a = 2.0f * uniform01Device(params.seed, index,
                                                                           params.iteration, slot++) -
                                                    1.0f;
                                    const float b = 2.0f * uniform01Device(params.seed, index,
                                                                           params.iteration, slot++) -
                                                    1.0f;
                                    const F3 gn = normalizedF(
                                        F3{ray.x + params.seedTilt * a, ray.y + params.seedTilt * b,
                                           ray.z});
                                    cands[nc] = {gn, dotF(gn, ray) / rho};
                                    candRho[nc] = rho;
                                    ++nc;
                                }
                                // Score all candidates once.
                                for (int i = 0; i < nc; ++i) {
                                    const float denominator = dotF(cands[i].n, ray);
                                    bool ok = denominator > 1e-9f;
                                    float depth = 0.0f;
                                    if (ok) {
                                        depth = cands[i].d / denominator;
                                        ok = finiteF(depth) && depth > 1e-6f;
                                    }
                                    candOk[i] = ok;
                                    candCost[i] = kInfF;
                                    candSupport[i] = 0;
                                    if (ok) {
                                        scorePlaneDevice(params, refImage, sourceImages, metas, occ,
                                                         static_cast<float>(x), static_cast<float>(y),
                                                         st.meanA, st.varA, cands[i].n, cands[i].d,
                                                         candCost[i], candSupport[i]);
                                        if (candSupport[i] == 0) {
                                            candCost[i] = kInfF;
                                        }
                                    }
                                }
                                float bestCost = st.cost;
                                float bestRho = rhoCurrent;
                                int bestIdx = -1;
                                std::uint32_t bestSupport = st.support;
                                for (int i = 0; i < nc; ++i) {
                                    if (candOk[i] && candCost[i] < bestCost) {
                                        bestCost = candCost[i];
                                        bestRho = candRho[i];
                                        bestIdx = i;
                                        bestSupport = candSupport[i];
                                    }
                                }
                                const float separation =
                                    params.ambigFrac * sycl::max(bestRho, 1e-12f);
                                float second = kInfF;
                                for (int i = 0; i < nc; ++i) {
                                    if (candOk[i] && sycl::fabs(candRho[i] - bestRho) > separation &&
                                        candCost[i] < second) {
                                        second = candCost[i];
                                    }
                                }
                                if (bestIdx >= 0 && bestCost < st.cost) {
                                    st.nx = cands[bestIdx].n.x;
                                    st.ny = cands[bestIdx].n.y;
                                    st.nz = cands[bestIdx].n.z;
                                    st.d = cands[bestIdx].d;
                                    st.cost = bestCost;
                                    st.support = bestSupport;
                                }
                                if (sycl::isfinite(second)) {
                                    st.secondCost = sycl::fmin(st.secondCost, second);
                                }
                                dstBuf[index] = st;
                            });
                    },
                    deviceRef, deviceSources, deviceOcc, deviceMetas, devicePrior, deviceStateA,
                    deviceStateB, deviceOut));
            }
            iterationPacer.drain(context);
        }
    }
    context.recordSliceSeed(3, height, iterationPacer.sliceSize());

    // Final pass: camera-z depth from the winning plane, validity, forward/
    // reverse geometry-consistency votes and confidence.
    LaunchPacer finalPacer(height, options.pacing, context.sliceSeed(4, height).value_or(0));
    finalPacer.setTelemetry(&telemetry);
    while (const auto slice = finalPacer.next()) {
        const auto sliceFirst = static_cast<std::uint32_t>(slice->first);
        const auto sliceCount = static_cast<std::uint32_t>(slice->count);
        finalPacer.complete(context, context.submit(
            [=](sycl::handler& command, const float* refImage, const float* sourceImages,
                const OccF* occ, const SourceMetaF* metas, const PriorF* prior, PmStateF* stateA,
                PmStateF* stateB, GpuPatchMatchPixel* out) {
                command.parallel_for(
                    sycl::range<2>{width, sliceCount}, [=](sycl::id<2> id) {
                                         const std::uint32_t x =
                                             static_cast<std::uint32_t>(id[0]);
                                         const std::uint32_t y =
                                             sliceFirst + static_cast<std::uint32_t>(id[1]);
                                         if (x >= width || y >= height) {
                                             return;
                                         }
                                         const auto index = static_cast<std::size_t>(y) * width + x;
                                         const PmStateF st = stateA[index];
                                         GpuPatchMatchPixel pixel;
                                         if (st.aux == 1) {
                                             pixel.reason = static_cast<std::uint32_t>(
                                                 GpuSweepReason::border);
                                             out[index] = pixel;
                                             return;
                                         }
                                         if (st.aux == 2) {
                                             pixel.reason =
                                                 static_cast<std::uint32_t>(GpuSweepReason::flat);
                                             out[index] = pixel;
                                             return;
                                         }
                                         float rx = 0.0f;
                                         float ry = 0.0f;
                                         float rz = 0.0f;
                                         const bool rayOk = unprojectDevice(
                                             params.refCamera, static_cast<float>(x),
                                             static_cast<float>(y), 1.0f, rx, ry, rz);
                                         const F3 ray{rx, ry, rz};
                                         const F3 n{st.nx, st.ny, st.nz};
                                         const float denominator = dotF(n, ray);
                                         const float depth =
                                             rayOk && denominator > 1e-9f ? st.d / denominator : 0.0f;
                                         if (!rayOk || !finiteF(depth) || depth < params.minDepth ||
                                             depth > params.maxDepth ||
                                             st.support < params.minSupport) {
                                             pixel.reason = static_cast<std::uint32_t>(
                                                 GpuSweepReason::lowSupport);
                                             out[index] = pixel;
                                             return;
                                         }
                                         pixel.valid = 1;
                                         pixel.reason =
                                             static_cast<std::uint32_t>(GpuSweepReason::valid);
                                         pixel.depth = depth;
                                         pixel.inverseDepth = 1.0f / depth;
                                         pixel.normal[0] = n.x;
                                         pixel.normal[1] = n.y;
                                         pixel.normal[2] = n.z;
                                         pixel.cost = st.cost;
                                         pixel.secondCost = st.secondCost;
                                         pixel.support = st.support;

                                         std::uint32_t consistentViews = 0;
                                         std::uint32_t viewsWithMaps = 0;
                                         if (params.geometryCheck) {
                                             float wx = 0.0f;
                                             float wy = 0.0f;
                                             float wz = 0.0f;
                                             if (unprojectDevice(params.refCamera,
                                                                 static_cast<float>(x),
                                                                 static_cast<float>(y), depth, wx, wy,
                                                                 wz)) {
                                                 for (std::uint32_t s = 0; s < params.sourceCount;
                                                      ++s) {
                                                     const SourceMetaF& meta = metas[s];
                                                     if (meta.occlusionOffset == 0xFFFFFFFFu) {
                                                         continue;
                                                     }
                                                     ++viewsWithMaps;
                                                     const std::uint32_t sw = meta.camera.width;
                                                     const std::uint32_t sh = meta.camera.height;
                                                     float u = 0.0f;
                                                     float v = 0.0f;
                                                     float cameraZ = 0.0f;
                                                     if (!projectDevice(meta.camera, wx, wy, wz, u,
                                                                        v, cameraZ)) {
                                                         continue;
                                                     }
                                                     if (u < 0.0f || v < 0.0f ||
                                                         u > static_cast<float>(sw - 1) ||
                                                         v > static_cast<float>(sh - 1)) {
                                                         continue;
                                                     }
                                                     bool known = false;
                                                     const float mapDepth = occlusionBilinear(
                                                         occ + meta.occlusionOffset, sw, sh, u, v,
                                                         known);
                                                     if (!known) {
                                                         continue;
                                                     }
                                                     const bool forward =
                                                         sycl::fabs(mapDepth - cameraZ) <=
                                                         params.consistencyEps * cameraZ;
                                                     bool reverse = false;
                                                     float wx2 = 0.0f;
                                                     float wy2 = 0.0f;
                                                     float wz2 = 0.0f;
                                                     if (unprojectDevice(meta.camera, u, v,
                                                                         mapDepth, wx2, wy2,
                                                                         wz2)) {
                                                         float u2 = 0.0f;
                                                         float v2 = 0.0f;
                                                         float z2 = 0.0f;
                                                         if (projectDevice(params.refCamera, wx2,
                                                                           wy2, wz2, u2, v2,
                                                                           z2)) {
                                                             reverse = sycl::fabs(z2 - depth) <=
                                                                       params.consistencyEps *
                                                                           depth;
                                                         }
                                                     }
                                                     if (forward && reverse) {
                                                         ++consistentViews;
                                                     }
                                                 }
                                             }
                                         }
                                         const bool consistent =
                                             !params.geometryCheck || viewsWithMaps == 0 ||
                                             consistentViews >= params.minConsistentViews;
                                         const float photo = sycl::clamp(1.0f - st.cost / 2.0f, 0.0f, 1.0f);
                                         const float ambiguity =
                                             sycl::isfinite(st.secondCost)
                                                 ? sycl::clamp((st.secondCost - st.cost) /
                                                                   (st.secondCost + 1e-12f),
                                                               0.0f, 1.0f)
                                                 : 1.0f;
                                         const float supportFactor = sycl::clamp(
                                             static_cast<float>(st.support) /
                                                 static_cast<float>(params.minSupport),
                                             0.0f, 1.0f);
                                         const float consistencyFactor =
                                             params.geometryCheck && viewsWithMaps > 0
                                                 ? sycl::clamp(
                                                       static_cast<float>(consistentViews) /
                                                           static_cast<float>(viewsWithMaps),
                                                       0.0f, 1.0f)
                                                 : 1.0f;
                                         pixel.consistentViews = consistentViews;
                                         pixel.confidence = photo * (0.5f + 0.5f * ambiguity) *
                                                            supportFactor * consistencyFactor;
                                         pixel.consistent = consistent ? 1u : 0u;
                                         out[index] = pixel;
                                     });
            },
            deviceRef, deviceSources, deviceOcc, deviceMetas, devicePrior, deviceStateA, deviceStateB,
            deviceOut));
    }
    finalPacer.drain(context);
    context.recordSliceSeed(4, height, finalPacer.sliceSize());

    result.stats.peakOwnedBytes = callDeviceBytes;

    result.pixels.resize(pixelCount);
    context.waitRecorded(context.submit([&](sycl::handler& command, const GpuPatchMatchPixel* source) {
        command.copy(source, result.pixels.data(), result.pixels.size());
    }, deviceOut), telemetry, TransferDirection::download);
    context.checkpoint();

    const auto stop = std::chrono::steady_clock::now();
    result.stats.seconds = std::chrono::duration<double>(stop - start).count();
    result.stats.telemetry = telemetry.snapshot();
    result.stats.iterationsRun = options.iterations;

    for (const auto& pixel : result.pixels) {
        switch (static_cast<GpuSweepReason>(pixel.reason)) {
        case GpuSweepReason::valid:
            ++result.stats.validCount;
            result.stats.meanCost += pixel.cost;
            result.stats.meanSupport += static_cast<double>(pixel.support);
            result.stats.meanConfidence += pixel.confidence;
            if (pixel.consistent == 0) {
                ++result.stats.inconsistentCount;
            }
            if (pixel.confidence < 0.5f) {
                ++result.stats.lowConfidenceCount;
            }
            break;
        case GpuSweepReason::border:
            ++result.stats.borderCount;
            break;
        case GpuSweepReason::flat:
            ++result.stats.flatCount;
            break;
        case GpuSweepReason::lowSupport:
            ++result.stats.lowSupportCount;
            break;
        }
    }
    if (result.stats.validCount > 0) {
        result.stats.meanCost /= static_cast<double>(result.stats.validCount);
        result.stats.meanSupport /= static_cast<double>(result.stats.validCount);
        result.stats.meanConfidence /= static_cast<double>(result.stats.validCount);
    }
    return result;
}

} // namespace arcmesh
