#include "gpu/sweep.h"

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

constexpr float kInf = std::numeric_limits<float>::infinity();

struct OccF {
    float depth = 0.0f;
    std::uint32_t valid = 0;
};

struct SourceMetaF {
    CameraFloat camera;
    std::uint32_t imageOffset = 0;      // float offset into the packed source image
    std::uint32_t occlusionOffset = 0xFFFFFFFFu; // OccF offset, or all-ones for none
};
static_assert(std::is_trivially_copyable_v<OccF>);
static_assert(std::is_trivially_copyable_v<SourceMetaF>);

bool finiteF(float value)
{
    return sycl::fabs(value) <= 3.402823466e38f;
}

// Samples within this many pixels of the inclusive domain boundary are
// clamped, matching the CPU sweep's edge epsilon so float-vs-double rounding
// cannot flip sample validity.
constexpr float kSampleEdgeEpsilonF = 1e-4f;

// Luminance of the bilinear sample at pixel-center coordinates (u, v); the
// inclusive valid domain is [0, width-1] x [0, height-1].
float luminanceBilinear(const float* image, std::uint32_t width, std::uint32_t height,
                        float u, float v, bool& ok)
{
    ok = false;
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
    const auto base = static_cast<std::size_t>(y0) * width + x0;
    const auto baseX1 = static_cast<std::size_t>(y0) * width + x1;
    const auto baseY1 = static_cast<std::size_t>(y1) * width + x0;
    const auto baseY1X1 = static_cast<std::size_t>(y1) * width + x1;
    const auto lum = [&](std::size_t offset) {
        const float* p = image + offset * 3;
        return 0.2126f * p[0] + 0.7152f * p[1] + 0.0722f * p[2];
    };
    const float top = lum(base) * (1.0f - fx) + lum(baseX1) * fx;
    const float bottom = lum(baseY1) * (1.0f - fx) + lum(baseY1X1) * fx;
    ok = true;
    return top * (1.0f - fy) + bottom * fy;
}

float luminanceAt(const float* image, std::uint32_t width, std::uint32_t height,
                  std::uint32_t x, std::uint32_t y)
{
    const float* p = image + (static_cast<std::size_t>(y) * width + x) * 3;
    return 0.2126f * p[0] + 0.7152f * p[1] + 0.0722f * p[2];
}

// World-to-camera, distortion and projection; mirrors the CPU project().
bool projectDevice(const CameraFloat& camera, float wx, float wy, float wz,
                   float& u, float& v, float& cameraZ)
{
    const auto& r = camera.rotation;
    const float cx = r[0] * wx + r[1] * wy + r[2] * wz + camera.translation[0];
    const float cy = r[3] * wx + r[4] * wy + r[5] * wz + camera.translation[1];
    const float cz = r[6] * wx + r[7] * wy + r[8] * wz + camera.translation[2];
    cameraZ = cz;
    if (!(cz > 1e-6f) || !finiteF(cx) || !finiteF(cy) || !finiteF(cz)) {
        return false;
    }
    const float x = cx / cz;
    const float y = cy / cz;
    float dx = x;
    float dy = y;
    if (camera.model == 1) {
        const float r2 = x * x + y * y;
        const float radial = 1.0f + camera.k1 * r2 + camera.k2 * r2 * r2 +
                             camera.k3 * r2 * r2 * r2;
        dx = x * radial + 2.0f * camera.p1 * x * y + camera.p2 * (r2 + 2.0f * x * x);
        dy = y * radial + camera.p1 * (r2 + 2.0f * y * y) + 2.0f * camera.p2 * x * y;
    }
    u = camera.fx * dx + camera.cx;
    v = camera.fy * dy + camera.cy;
    return finiteF(u) && finiteF(v);
}

// Pixel + camera-z depth to world, with damped Newton undistortion for the
// radial-tangential model; mirrors the CPU unproject().
bool unprojectDevice(const CameraFloat& camera, float u, float v, float depth,
                     float& wx, float& wy, float& wz)
{
    if (!(depth > 1e-6f) || !finiteF(u) || !finiteF(v) || camera.fx == 0.0f ||
        camera.fy == 0.0f) {
        return false;
    }
    const float distortedX = (u - camera.cx) / camera.fx;
    const float distortedY = (v - camera.cy) / camera.fy;
    float x = distortedX;
    float y = distortedY;
    if (camera.model == 1) {
        bool converged = false;
        for (int iteration = 0; iteration < 20; ++iteration) {
            const float r2 = x * x + y * y;
            const float radial = 1.0f + camera.k1 * r2 + camera.k2 * r2 * r2 +
                                 camera.k3 * r2 * r2 * r2;
            const float radialX = 2.0f * x * (camera.k1 + 2.0f * camera.k2 * r2 +
                                              3.0f * camera.k3 * r2 * r2);
            const float radialY = 2.0f * y * (camera.k1 + 2.0f * camera.k2 * r2 +
                                              3.0f * camera.k3 * r2 * r2);
            const float currentX = x * radial + 2.0f * camera.p1 * x * y +
                                   camera.p2 * (r2 + 2.0f * x * x);
            const float currentY = y * radial + camera.p1 * (r2 + 2.0f * y * y) +
                                   2.0f * camera.p2 * x * y;
            const float residualX = currentX - distortedX;
            const float residualY = currentY - distortedY;
            const float j00 = radial + x * radialX + 2.0f * camera.p1 * y +
                              6.0f * camera.p2 * x;
            const float j01 = x * radialY + 2.0f * camera.p1 * x + 2.0f * camera.p2 * y;
            const float j10 = y * radialX + 2.0f * camera.p1 * x + 2.0f * camera.p2 * y;
            const float j11 = radial + y * radialY + 6.0f * camera.p1 * y +
                              2.0f * camera.p2 * x;
            const float determinant = j00 * j11 - j01 * j10;
            if (!finiteF(determinant) || sycl::fabs(determinant) < 1e-12f) {
                return false;
            }
            const float stepX = (residualX * j11 - residualY * j01) / determinant;
            const float stepY = (residualY * j00 - residualX * j10) / determinant;
            x -= stepX;
            y -= stepY;
            if (!finiteF(x) || !finiteF(y)) {
                return false;
            }
            if (sycl::fabs(stepX) + sycl::fabs(stepY) < 1e-5f) {
                converged = true;
                break;
            }
        }
        if (!converged) {
            return false;
        }
    }
    const float cameraX = x * depth;
    const float cameraY = y * depth;
    const float cameraZ = depth;
    const auto& r = camera.rotation;
    const float tx = cameraX - camera.translation[0];
    const float ty = cameraY - camera.translation[1];
    const float tz = cameraZ - camera.translation[2];
    wx = r[0] * tx + r[3] * ty + r[6] * tz;
    wy = r[1] * tx + r[4] * ty + r[7] * tz;
    wz = r[2] * tx + r[5] * ty + r[8] * tz;
    return finiteF(wx) && finiteF(wy) && finiteF(wz);
}

// Bilinear depth over the valid entries of an occlusion map.
float occlusionBilinear(const OccF* occ, std::uint32_t width, std::uint32_t height,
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
        const auto& entry =
            occ[static_cast<std::size_t>(corners[corner][1]) * width + corners[corner][0]];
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
    if (options.tileWidth == 0 || options.tileHeight == 0) {
        throw std::invalid_argument("Tile dimensions must be positive.");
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
    auto deviceRef = context.allocate<float>(refCount);
    auto deviceSources = context.allocate<float>(packedSources.size());
    auto deviceOcc = context.allocate<OccF>(packedOcclusion.size());
    auto devicePlanes = context.allocate<float>(options.planeCount);
    auto deviceMetas = context.allocate<SourceMetaF>(metas.size());
    auto deviceOut =
        context.allocate<GpuSweepPixel>(static_cast<std::size_t>(reference.width) * reference.height);

    context.wait(context.submit([&](sycl::handler& command, float* destination) {
        command.copy(referenceImage.pixels, destination, refCount);
    }, deviceRef));
    context.wait(context.submit([&](sycl::handler& command, float* destination) {
        command.copy(packedSources.data(), destination, packedSources.size());
    }, deviceSources));
    context.wait(context.submit([&](sycl::handler& command, OccF* destination) {
        command.copy(packedOcclusion.data(), destination, packedOcclusion.size());
    }, deviceOcc));
    context.wait(context.submit([&](sycl::handler& command, float* destination) {
        command.copy(planeDepthsF.data(), destination, planeDepthsF.size());
    }, devicePlanes));
    context.wait(context.submit([&](sycl::handler& command, SourceMetaF* destination) {
        command.copy(metas.data(), destination, metas.size());
    }, deviceMetas));

    const CameraFloat refCamera = toFloatCamera(reference);
    const std::uint32_t width = reference.width;
    const std::uint32_t height = reference.height;
    const std::uint32_t radius = options.patchRadius;
    const std::uint32_t planeCount = options.planeCount;
    const std::uint32_t minSupport = options.minSupport;
    const float flatEpsilon = static_cast<float>(options.flatVarianceEpsilon);
    const bool occlusionCheck = options.occlusionCheck;
    const float occlusionMargin = static_cast<float>(options.occlusionMargin);
    const std::uint32_t sourceCount = static_cast<std::uint32_t>(sources.size());
    const std::uint32_t tileW = options.tileWidth;
    const std::uint32_t tileH = options.tileHeight;
    const std::size_t patchN = static_cast<std::size_t>(2 * radius + 1) * (2 * radius + 1);

    const std::uint32_t groupsX = (width + tileW - 1) / tileW;
    const std::uint32_t groupsY = (height + tileH - 1) / tileH;
    context.wait(context.submit(
        [=](sycl::handler& command, const float* refImage, const float* sourceImages,
            const OccF* occlusion, const float* planes, const SourceMetaF* metas,
            GpuSweepPixel* out) {
            command.parallel_for(
                sycl::range<2>{groupsX * tileW, groupsY * tileH}, [=](sycl::id<2> id) {
                    const std::uint32_t x = static_cast<std::uint32_t>(id[0]);
                    const std::uint32_t y = static_cast<std::uint32_t>(id[1]);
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
                            float sumB = 0.0f;
                            float sumsqB = 0.0f;
                            float sumAB = 0.0f;
                            bool patchOk = true;
                            for (std::int32_t dy = -static_cast<std::int32_t>(radius);
                                 dy <= static_cast<std::int32_t>(radius) && patchOk; ++dy) {
                                for (std::int32_t dx = -static_cast<std::int32_t>(radius);
                                     dx <= static_cast<std::int32_t>(radius); ++dx) {
                                    bool ok = false;
                                    const float b =
                                        luminanceBilinear(sourceImage, sw, sh, u + dx, v + dy, ok);
                                    if (!ok) {
                                        patchOk = false;
                                        break;
                                    }
                                    const float a = luminanceAt(refImage, width, height,
                                                                x + dx, y + dy);
                                    sumB += b;
                                    sumsqB += b * b;
                                    sumAB += a * b;
                                }
                            }
                            if (!patchOk) {
                                continue;
                            }
                            const float meanB = sumB / static_cast<float>(patchN);
                            const float varB =
                                sumsqB / static_cast<float>(patchN) - meanB * meanB;
                            if (varB < flatEpsilon) {
                                continue;
                            }
                            const float cross =
                                sumAB / static_cast<float>(patchN) - meanA * meanB;
                            const float ncc = sycl::clamp(
                                cross / sycl::sqrt(varA * varB), -1.0f, 1.0f);
                            costSum += 1.0f - ncc;
                            ++support;
                        }
                        if (support == 0) {
                            continue;
                        }
                        const float meanCost = costSum / static_cast<float>(support);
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

    result.stats.peakOwnedBytes = context.memoryStats().ownedBytes;

    result.pixels.resize(static_cast<std::size_t>(reference.width) * reference.height);
    context.wait(context.submit([&](sycl::handler& command, const GpuSweepPixel* source) {
        command.copy(source, result.pixels.data(), result.pixels.size());
    }, deviceOut));
    context.checkpoint();

    const auto stop = std::chrono::steady_clock::now();
    result.stats.seconds = std::chrono::duration<double>(stop - start).count();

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
