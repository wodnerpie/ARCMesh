#include "gpu/sweep.h"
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
using gpu::detail::kSampleEdgeEpsilonF;
using gpu::detail::luminanceAt;
using gpu::detail::luminanceBilinear;
using gpu::detail::occlusionBilinear;
using gpu::detail::projectDevice;
using gpu::detail::unprojectDevice;

constexpr float kInf = gpu::detail::kInfF;

void validateGpuSweepInputs(const Camera& reference, const GpuSweepImage& referenceImage,
                            const std::vector<GpuSweepSource>& sources,
                            const GpuSweepOptions& options)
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
    if (options.planeCount < 2) {
        throw std::invalid_argument("planeCount must be at least 2.");
    }
    if (options.patchRadius < 1 || options.patchRadius > 8) {
        throw std::invalid_argument("patchRadius must be in [1, 8].");
    }
    if (options.minSupport < 1) {
        throw std::invalid_argument("minSupport must be at least 1.");
    }
    if (!std::isfinite(options.flatVarianceEpsilon) || options.flatVarianceEpsilon < 0.0) {
        throw std::invalid_argument("flatVarianceEpsilon must be finite and non-negative.");
    }
    if (!std::isfinite(options.occlusionMargin) || options.occlusionMargin < 0.0 ||
        options.occlusionMargin >= 1.0) {
        throw std::invalid_argument("occlusionMargin must be finite and in [0, 1).");
    }
    if (options.pacing.maximumSlices == 0 || options.pacing.target.count() <= 0) {
        throw std::invalid_argument("Launch pacing needs a positive target and slice budget.");
    }
}

} // namespace

GpuSweepResult sweepPlanesGpu(DeviceContext& context, const Camera& reference,
                              const GpuSweepImage& referenceImage,
                              const std::vector<GpuSweepSource>& sources,
                              const GpuSweepOptions& options)
{
    validateGpuSweepInputs(reference, referenceImage, sources, options);
    const auto start = std::chrono::steady_clock::now();
    KernelTelemetry telemetry;

    GpuSweepResult result;
    result.width = reference.width;
    result.height = reference.height;
    result.stats.pixelCount = static_cast<std::size_t>(reference.width) * reference.height;

    // Plane table identical to the CPU sweep: uniform in inverse depth,
    // camera-z depths ascending from minDepth to maxDepth.
    const double rhoMin = 1.0 / options.maxDepth;
    const double rhoMax = 1.0 / options.minDepth;
    result.planeInverseDepths.resize(options.planeCount);
    result.planeDepths.resize(options.planeCount);
    for (std::uint32_t k = 0; k < options.planeCount; ++k) {
        const double fraction =
            static_cast<double>(k) / static_cast<double>(options.planeCount - 1);
        const double rho = rhoMax - (rhoMax - rhoMin) * fraction;
        result.planeInverseDepths[k] = rho;
        result.planeDepths[k] = 1.0 / rho;
        if (k > 0) {
            result.stats.maxPlaneStep =
                std::max(result.stats.maxPlaneStep, result.planeDepths[k] - result.planeDepths[k - 1]);
        }
    }

    // Pack all source images and occlusion maps into single buffers.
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

    std::vector<float> planeDepthsF(options.planeCount);
    for (std::uint32_t k = 0; k < options.planeCount; ++k) {
        planeDepthsF[k] = static_cast<float>(result.planeDepths[k]);
    }

    const std::size_t refCount =
        static_cast<std::size_t>(reference.width) * reference.height * 3;
    // Reusable grow-only workspace (slots 0x1000+) instead of six cold USM
    // allocations per view; every buffer is fully rewritten (copies/output
    // below) before it is read, as with fresh allocations. callDeviceBytes
    // preserves the historical peakOwnedBytes meaning (this call's buffers).
    constexpr std::uint64_t kRefSlot = 0x1000;
    constexpr std::uint64_t kSourcesSlot = 0x1001;
    constexpr std::uint64_t kOccSlot = 0x1002;
    constexpr std::uint64_t kPlanesSlot = 0x1003;
    constexpr std::uint64_t kMetasSlot = 0x1004;
    constexpr std::uint64_t kOutSlot = 0x1005;
    auto deviceRef = context.workspace<float>(kRefSlot, refCount);
    auto deviceSources = context.workspace<float>(kSourcesSlot, packedSources.size());
    auto deviceOcc = context.workspace<OccF>(kOccSlot, packedOcclusion.size());
    auto devicePlanes = context.workspace<float>(kPlanesSlot, options.planeCount);
    auto deviceMetas = context.workspace<SourceMetaF>(kMetasSlot, metas.size());
    auto deviceOut = context.workspace<GpuSweepPixel>(
        kOutSlot, static_cast<std::size_t>(reference.width) * reference.height);
    const std::uint64_t callDeviceBytes =
        static_cast<std::uint64_t>(refCount) * sizeof(float) +
        static_cast<std::uint64_t>(packedSources.size()) * sizeof(float) +
        static_cast<std::uint64_t>(packedOcclusion.size()) * sizeof(OccF) +
        static_cast<std::uint64_t>(options.planeCount) * sizeof(float) +
        static_cast<std::uint64_t>(metas.size()) * sizeof(SourceMetaF) +
        static_cast<std::uint64_t>(reference.width) * reference.height * sizeof(GpuSweepPixel);

    // Queue every upload on the in-order queue, then wait each in order: the
    // copies pipeline behind one another instead of draining the queue after
    // each one, while submit/wait checkpoints keep the per-copy failure and
    // cancellation behaviour (an error or cancel still stops the call before
    // any kernel is launched).
    const auto uploadRef = context.submit(
        [&](sycl::handler& command, float* destination) {
            command.copy(referenceImage.pixels, destination, refCount);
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
    const auto uploadPlanes = context.submit(
        [&](sycl::handler& command, float* destination) {
            command.copy(planeDepthsF.data(), destination, planeDepthsF.size());
        },
        devicePlanes);
    const auto uploadMetas = context.submit(
        [&](sycl::handler& command, SourceMetaF* destination) {
            command.copy(metas.data(), destination, metas.size());
        },
        deviceMetas);
    context.waitRecorded(uploadRef, telemetry, TransferDirection::upload);
    context.waitRecorded(uploadSources, telemetry, TransferDirection::upload);
    context.waitRecorded(uploadOcc, telemetry, TransferDirection::upload);
    context.waitRecorded(uploadPlanes, telemetry, TransferDirection::upload);
    context.waitRecorded(uploadMetas, telemetry, TransferDirection::upload);

    const CameraFloat refCamera = toFloatCamera(reference);
    const std::uint32_t width = reference.width;
    const std::uint32_t height = reference.height;
    const std::uint32_t radius = options.patchRadius;
    const std::uint32_t planeCount = options.planeCount;
    const std::uint32_t minSupport = options.minSupport;
    const float flatEpsilon = static_cast<float>(options.flatVarianceEpsilon);
    const bool occlusionCheck = options.occlusionCheck;
    const float occlusionMargin = static_cast<float>(options.occlusionMargin);
    const std::uint32_t bestSources = options.bestSources;
    const bool planeFacingCheck = options.planeFacingCheck;
    const std::uint32_t sourceCount = static_cast<std::uint32_t>(sources.size());
    const std::size_t patchN = static_cast<std::size_t>(2 * radius + 1) * (2 * radius + 1);

    // Reference pixels are independent, so the plane sweep is launched in
    // pixel slices: WDDM can only schedule between dispatches, and one pass over
    // the whole image would stall every other GPU client for its whole duration
    // (see Docs/02_platform/kernel_design.md).
    LaunchPacer pacer(height, options.pacing, context.sliceSeed(1, height).value_or(0));
    pacer.setTelemetry(&telemetry);
    while (const auto slice = pacer.next()) {
        const auto sliceFirst = static_cast<std::uint32_t>(slice->first);
        const auto sliceCount = static_cast<std::uint32_t>(slice->count);
        pacer.complete(context, context.submit(
            [=](sycl::handler& command, const float* refImage, const float* sourceImages,
                const OccF* occlusion, const float* planes, const SourceMetaF* metas,
                GpuSweepPixel* out) {
                command.parallel_for(
                    sycl::range<2>{width, sliceCount}, [=](sycl::id<2> id) {
                        const std::uint32_t x = static_cast<std::uint32_t>(id[0]);
                        const std::uint32_t y = sliceFirst + static_cast<std::uint32_t>(id[1]);
                        if (x >= width || y >= height) {
                            return;
                        }
                        const auto index = static_cast<std::size_t>(y) * width + x;
                        GpuSweepPixel pixel;
                        if (x < radius || x >= width - radius || y < radius || y >= height - radius) {
                            pixel.reason = static_cast<std::uint32_t>(GpuSweepReason::border);
                            out[index] = pixel;
                            return;
                        }
                        // Reference patch mean and variance (two-pass).
                        float sumA = 0.0f;
                        for (std::int32_t dy = -static_cast<std::int32_t>(radius);
                             dy <= static_cast<std::int32_t>(radius); ++dy) {
                            for (std::int32_t dx = -static_cast<std::int32_t>(radius);
                                 dx <= static_cast<std::int32_t>(radius); ++dx) {
                                sumA += luminanceAt(refImage, width, height, x + dx, y + dy);
                            }
                        }
                        const float meanA = sumA / static_cast<float>(patchN);
                        float varA = 0.0f;
                        for (std::int32_t dy = -static_cast<std::int32_t>(radius);
                             dy <= static_cast<std::int32_t>(radius); ++dy) {
                            for (std::int32_t dx = -static_cast<std::int32_t>(radius);
                                 dx <= static_cast<std::int32_t>(radius); ++dx) {
                                const float delta =
                                    luminanceAt(refImage, width, height, x + dx, y + dy) - meanA;
                                varA += delta * delta;
                            }
                        }
                        varA /= static_cast<float>(patchN);
                        if (varA < flatEpsilon) {
                            pixel.reason = static_cast<std::uint32_t>(GpuSweepReason::flat);
                            out[index] = pixel;
                            return;
                        }

                        float best = kInf;
                        float second = kInf;
                        std::uint32_t bestK = 0;
                        std::uint32_t bestSupport = 0;
                        for (std::uint32_t k = 0; k < planeCount; ++k) {
                            const float depth = planes[k];
                            float wx = 0.0f;
                            float wy = 0.0f;
                            float wz = 0.0f;
                            if (!unprojectDevice(refCamera, static_cast<float>(x),
                                                 static_cast<float>(y), depth, wx, wy, wz)) {
                                continue;
                            }
                            float costSum = 0.0f;
                            float sourceCosts[8] = {};
                            std::uint32_t support = 0;
                            for (std::uint32_t s = 0; s < sourceCount; ++s) {
                                const auto& meta = metas[s];
                                float u = 0.0f;
                                float v = 0.0f;
                                float cameraZ = 0.0f;
                                if (!projectDevice(meta.camera, wx, wy, wz, u, v, cameraZ)) {
                                    continue;
                                }
                                const std::uint32_t sw = meta.camera.width;
                                const std::uint32_t sh = meta.camera.height;
                                if (u < 0.0f || v < 0.0f || u > static_cast<float>(sw - 1) ||
                                    v > static_cast<float>(sh - 1)) {
                                    continue;
                                }
                                if (planeFacingCheck) {
                                    // Centre-only facing test, as in
                                    // scoreDepthHypothesis: the fronto plane's
                                    // outward normal is -z of the reference
                                    // frame in world coordinates, and a source
                                    // on the far side of the plane cannot see it.
                                    const auto& rr = refCamera.rotation;
                                    const auto& rs = meta.camera.rotation;
                                    const auto& ts = meta.camera.translation;
                                    const float centreX =
                                        -(rs[0] * ts[0] + rs[3] * ts[1] + rs[6] * ts[2]);
                                    const float centreY =
                                        -(rs[1] * ts[0] + rs[4] * ts[1] + rs[7] * ts[2]);
                                    const float centreZ =
                                        -(rs[2] * ts[0] + rs[5] * ts[1] + rs[8] * ts[2]);
                                    const float facing = -rr[6] * (centreX - wx) -
                                                         rr[7] * (centreY - wy) -
                                                         rr[8] * (centreZ - wz);
                                    if (!(facing > 0.0f)) {
                                        continue;
                                    }
                                }
                                if (occlusionCheck && meta.occlusionOffset != 0xFFFFFFFFu) {
                                    bool known = false;
                                    const float occDepth =
                                        occlusionBilinear(occlusion + meta.occlusionOffset, sw, sh,
                                                          u, v, known);
                                    if (known && occDepth < cameraZ * (1.0f - occlusionMargin)) {
                                        continue; // occluded in this source
                                    }
                                }
                                const float* sourceImage = sourceImages + meta.imageOffset;
                                // Warped sampling on the fronto-parallel plane
                                // at this depth, matching scoreDepthHypothesis:
                                // each offset pixel is unprojected on its own
                                // ray at camera-z = depth and projected into
                                // the source, so the source patch is the
                                // plane-induced homography image of the
                                // reference patch. Sampling a translated patch
                                // around the projected centre (u+dx, v+dy)
                                // coincides with this only for parallel-axis
                                // cameras; under a rotated source it samples
                                // the wrong neighbourhood.
                                // Statistics are the shifted one-pass form:
                                // subtracting the first sample keeps the
                                // variance clear of the cancellation in
                                // E[b^2] - E[b]^2 for bright near-flat patches,
                                // and centring a on meanA makes the cross term
                                // the same covariance the CPU two-pass form
                                // computes, up to float rounding.
                                float shift = 0.0f;
                                float sumShifted = 0.0f;
                                float sumSqShifted = 0.0f;
                                float sumCrossShifted = 0.0f;
                                bool patchOk = true;
                                bool firstSample = true;
                                for (std::int32_t dy = -static_cast<std::int32_t>(radius);
                                     dy <= static_cast<std::int32_t>(radius) && patchOk; ++dy) {
                                    for (std::int32_t dx = -static_cast<std::int32_t>(radius);
                                         dx <= static_cast<std::int32_t>(radius); ++dx) {
                                        float ox = 0.0f;
                                        float oy = 0.0f;
                                        float oz = 0.0f;
                                        if (!unprojectDevice(refCamera,
                                                             static_cast<float>(x + dx),
                                                             static_cast<float>(y + dy), depth, ox,
                                                             oy, oz)) {
                                            patchOk = false;
                                            break;
                                        }
                                        float su = 0.0f;
                                        float sv = 0.0f;
                                        float sourceZ = 0.0f;
                                        if (!projectDevice(meta.camera, ox, oy, oz, su, sv,
                                                           sourceZ)) {
                                            patchOk = false;
                                            break;
                                        }
                                        // No strict per-offset bounds gate: an offset landing
                                        // exactly on the image boundary (e.g. the top patch row
                                        // of the first interior row, sv==0 at every plane) uses
                                        // the bilinear sample's edge-epsilon domain below,
                                        // matching legacy GPU boundary sampling. A strict float
                                        // gate flips validity on device rounding at the boundary
                                        // and rejects the true plane (A770 E5V1 evidence).
                                        bool ok = false;
                                        const float b = luminanceBilinear(sourceImage, sw, sh, su,
                                                                          sv, ok);
                                        if (!ok) {
                                            patchOk = false;
                                            break;
                                        }
                                        const float a = luminanceAt(refImage, width, height,
                                                                    x + dx, y + dy);
                                        if (firstSample) {
                                            shift = b;
                                            firstSample = false;
                                        }
                                        const float shifted = b - shift;
                                        sumShifted += shifted;
                                        sumSqShifted += shifted * shifted;
                                        sumCrossShifted += (a - meanA) * shifted;
                                    }
                                }
                                if (!patchOk) {
                                    continue;
                                }
                                const float meanShifted = sumShifted / static_cast<float>(patchN);
                                float varB = sumSqShifted / static_cast<float>(patchN) -
                                             meanShifted * meanShifted;
                                if (varB < 0.0f) {
                                    varB = 0.0f;
                                }
                                if (varB < flatEpsilon) {
                                    continue;
                                }
                                if (!(varA > 0.0f) || !(varB > 0.0f)) {
                                    continue;
                                }
                                const float cross = sumCrossShifted / static_cast<float>(patchN);
                                const float denom = sycl::sqrt(varA * varB);
                                if (!(denom > 0.0f) || !sycl::isfinite(denom)) {
                                    continue;
                                }
                                const float ncc =
                                    sycl::clamp(cross / denom, -1.0f, 1.0f);
                                if (!sycl::isfinite(ncc)) {
                                    continue;
                                }
                                const float cost = 1.0f - ncc;
                                costSum += cost;
                                if (support < 8) {
                                    sourceCosts[support] = cost;
                                }
                                ++support;
                            }
                            if (support == 0) {
                                continue;
                            }
                            float meanCost = costSum / static_cast<float>(support);
                            if (bestSources > 1 && support > bestSources) {
                                // Robust aggregation as on the CPU: mean of
                                // the smallest bestSources costs (sources are
                                // at most 8, so insertion sort is enough).
                                for (std::uint32_t a = 1; a < support; ++a) {
                                    const float value = sourceCosts[a];
                                    std::uint32_t b = a;
                                    while (b > 0 && sourceCosts[b - 1] > value) {
                                        sourceCosts[b] = sourceCosts[b - 1];
                                        --b;
                                    }
                                    sourceCosts[b] = value;
                                }
                                float kept = 0.0f;
                                for (std::uint32_t keptIndex = 0; keptIndex < bestSources;
                                     ++keptIndex) {
                                    kept += sourceCosts[keptIndex];
                                }
                                meanCost = kept / static_cast<float>(bestSources);
                            }
                            if (meanCost < best) {
                                second = best;
                                best = meanCost;
                                bestK = k;
                                bestSupport = support;
                            } else if (meanCost < second) {
                                second = meanCost;
                            }
                        }
                        if (bestSupport == 0 || bestSupport < minSupport) {
                            pixel.reason = static_cast<std::uint32_t>(GpuSweepReason::lowSupport);
                            out[index] = pixel;
                            return;
                        }
                        pixel.valid = 1;
                        pixel.reason = static_cast<std::uint32_t>(GpuSweepReason::valid);
                        pixel.planeIndex = bestK;
                        pixel.depth = planes[bestK];
                        pixel.inverseDepth = 1.0f / planes[bestK];
                        pixel.cost = best;
                        pixel.secondCost = sycl::isfinite(second) ? second : best;
                        pixel.support = bestSupport;
                        out[index] = pixel;
                    });
            },
            deviceRef, deviceSources, deviceOcc, devicePlanes, deviceMetas, deviceOut));
    }
    pacer.drain(context);
    context.recordSliceSeed(1, height, pacer.sliceSize());

    result.stats.peakOwnedBytes = callDeviceBytes;

    result.pixels.resize(static_cast<std::size_t>(reference.width) * reference.height);
    context.waitRecorded(context.submit([&](sycl::handler& command, const GpuSweepPixel* source) {
                              command.copy(source, result.pixels.data(), result.pixels.size());
                          }, deviceOut),
                          telemetry, TransferDirection::download);
    context.checkpoint();

    const auto stop = std::chrono::steady_clock::now();
    result.stats.seconds = std::chrono::duration<double>(stop - start).count();
    result.stats.telemetry = telemetry.snapshot();

    for (const auto& pixel : result.pixels) {
        switch (static_cast<GpuSweepReason>(pixel.reason)) {
        case GpuSweepReason::valid:
            ++result.stats.validCount;
            result.stats.meanCost += pixel.cost;
            result.stats.meanSupport += static_cast<double>(pixel.support);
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
    }
    return result;
}

} // namespace arcmesh
