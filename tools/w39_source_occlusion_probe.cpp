// W39 evaluation-only source-side occlusion rejection probe. Diagnostic only.
//
// Three arms on identical selected pixels:
//   base : actual native arcmesh::scoreDepthHypothesis (src/geometry/sweep.cpp)
//   w38  : masked ZNCC over the frozen W38 centre-connected RGB support
//          (centre-anchored v2, D:/ARCMesh/W38-boundary-sweep-20261212/)
//   w39  : the same W38 masked scorer, plus per-sample source-side
//          rejection. For each component sample and source, the sample's
//          own 3D point at the hypothesis depth is projected into the
//          source; an RGB-derived source depth estimated at that rounded
//          source pixel is compared with the hypothesis source-z. The
//          sample is dropped for that source iff the estimated depth is
//          known and closer than hypZ * (1 - margin). Unknown estimates
//          (border/flat/no-winner/out-of-bounds) never drop a sample.
//          Source depths come from the actual native sweep scorer run at
//          the required projected pixels only (cached per trace run):
//          target source view as reference, native unmasked scoring
//          against every other view, identical plane table/patch/min
//          support. The estimator is not the masked/W39 scorer, so no
//          candidate-score feedback enters the depth estimate. Scoring
//          inputs are RGB and cameras only; evaluation-side arrays are
//          never read by this program.
//
// Modes:
//   w39_probe --selftest
//   w39_probe --trace <input.bin> <output.bin> <source_dump.bin>
//
// Trace binary input (little-endian POD, written by the Python driver):
//   magic "W39P", u32 version=1, u32 nViews
//   per view: u64 id, u32 w, u32 h, u32 model, f64 fx fy cx cy k1 k2 p1 p2 k3,
//             f64 R[9], f64 t[3], float32 w*h*3 linear RGB
//   u32 nPixels
//   per pixel: u64 refId, u32 x, u32 y, u32 nSrc, u64 srcIds[nSrc],
//              f64 minDepth, f64 maxDepth, u32 planeCount, u32 patchRadius,
//              u32 minSupport, f64 flatEps
// Output binary:
//   magic "W39O", u32 version=1, u32 nPixels,
//   u64 cacheLookups, cacheHits, cacheMisses, estimatorCalls, validEntries,
//   invalidBorderFlat, invalidNoWinner, oobLookups, f64 estimatorSeconds
//   per pixel: u64 refId, u32 x, u32 y,
//     per arm (base, w38, w39): u8 status, u32 plane, f64 cost, second, depth,
//     u32 support,
//     f64 patchMean, patchVariance, u32 componentSize, u8 usedFallback,
//     f64 componentVariance,
//     u64 w39Examined, w39Dropped, w39Known, w39Lookups, w39OobLookups,
//     u32 w39SourcesLost, u64 w39DropsAtWinner, w39ExaminedAtWinner
// Source dump binary:
//   magic "W39S", u32 version=1, u32 nEntries,
//   u64 cacheLookups, cacheHits, cacheMisses, estimatorCalls
//   per entry (sorted by viewId,row,col): u64 viewId, u32 x, u32 y,
//     u8 valid, f64 depth

#include "geometry/sweep.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

[[noreturn]] void die(const std::string& msg)
{
    std::cerr << "w39_probe: " << msg << "\n";
    std::exit(2);
}

template <class T>
void readPod(std::ifstream& in, T& value)
{
    if (!in.read(reinterpret_cast<char*>(&value), sizeof(T)))
        die("unexpected EOF in trace input");
}

template <class T>
void writePod(std::ofstream& out, const T& value)
{
    out.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

// Frozen W38 constants (PREREGISTRATION.json v1 + AMENDMENT-v2) plus the
// production occlusion margin of SweepOptions (sweep.h). Not tuned.
constexpr double kTauStepRgb = 0.30;
constexpr std::uint32_t kMinComponentSamples = 5;
constexpr double kMinComponentVariance = 1e-4;
constexpr std::uint32_t kMinKeptSamples = 5;
constexpr double kMinKeptRefVariance = 1e-4;
constexpr double kOcclusionMargin = 0.02; // == SweepOptions default / W38 probe setting
constexpr double kSampleEdgeEpsilon = 1e-4; // same clamp as native sweep.cpp
constexpr double kLumR = 0.2126;
constexpr double kLumG = 0.7152;
constexpr double kLumB = 0.0722;

[[nodiscard]] double luminanceOf(const float* rgb)
{
    return kLumR * rgb[0] + kLumG * rgb[1] + kLumB * rgb[2];
}

// Bilinear luminance sampler mirroring sweep.cpp sampleLuminance exactly.
[[nodiscard]] bool sampleLuminanceLocal(const arcmesh::SweepImage& image, double u, double v,
                                        double& out)
{
    if (!std::isfinite(u) || !std::isfinite(v)) return false;
    const double maxX = static_cast<double>(image.width - 1);
    const double maxY = static_cast<double>(image.height - 1);
    if (u < -kSampleEdgeEpsilon || v < -kSampleEdgeEpsilon || u > maxX + kSampleEdgeEpsilon ||
        v > maxY + kSampleEdgeEpsilon)
        return false;
    u = std::clamp(u, 0.0, maxX);
    v = std::clamp(v, 0.0, maxY);
    const auto x0 = static_cast<std::uint32_t>(std::floor(u));
    const auto y0 = static_cast<std::uint32_t>(std::floor(v));
    const auto x1 = std::min(x0 + 1, image.width - 1);
    const auto y1 = std::min(y0 + 1, image.height - 1);
    const double fx = u - static_cast<double>(x0);
    const double fy = v - static_cast<double>(y0);
    const float* p00 = image.pixels + (static_cast<std::size_t>(y0) * image.width + x0) * 3;
    const float* p01 = image.pixels + (static_cast<std::size_t>(y0) * image.width + x1) * 3;
    const float* p10 = image.pixels + (static_cast<std::size_t>(y1) * image.width + x0) * 3;
    const float* p11 = image.pixels + (static_cast<std::size_t>(y1) * image.width + x1) * 3;
    const double top = luminanceOf(p00) * (1.0 - fx) + luminanceOf(p01) * fx;
    const double bottom = luminanceOf(p10) * (1.0 - fx) + luminanceOf(p11) * fx;
    out = top * (1.0 - fy) + bottom * fy;
    return true;
}

struct MaskInfo {
    std::vector<char> effectiveMask;
    std::vector<char> componentMask;
    std::uint32_t componentSize = 0;
    double componentVariance = 0.0;
    bool fallback = true;
    double mean = 0.0;
    double variance = 0.0;
};

// Frozen W38 v2 mask, reproduced verbatim in logic from the W38 probe.
[[nodiscard]] MaskInfo buildMask(const arcmesh::ReferencePatch& patch,
                                 const arcmesh::SweepImage& referenceImage)
{
    MaskInfo info;
    const std::uint32_t radius = patch.radius;
    const std::uint32_t side = 2 * radius + 1;
    const std::size_t n = static_cast<std::size_t>(side) * side;
    info.componentMask.assign(n, 0);
    info.effectiveMask.assign(n, 1);
    const auto rgbAt = [&](std::int32_t dx, std::int32_t dy) -> const float* {
        const std::uint32_t x = static_cast<std::uint32_t>(
            static_cast<std::int64_t>(patch.x) + dx);
        const std::uint32_t y = static_cast<std::uint32_t>(
            static_cast<std::int64_t>(patch.y) + dy);
        return referenceImage.pixels + (static_cast<std::size_t>(y) * referenceImage.width + x) * 3;
    };
    const auto indexOf = [&](std::int32_t dx, std::int32_t dy) -> std::size_t {
        return static_cast<std::size_t>(dy + static_cast<std::int32_t>(radius)) * side +
               static_cast<std::size_t>(dx + static_cast<std::int32_t>(radius));
    };
    const float* centreRgb = rgbAt(0, 0);
    std::queue<std::pair<std::int32_t, std::int32_t>> queue;
    queue.push({0, 0});
    info.componentMask[indexOf(0, 0)] = 1;
    const std::int32_t step[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
    while (!queue.empty()) {
        const auto [cx, cy] = queue.front();
        queue.pop();
        const float* a = rgbAt(cx, cy);
        for (const auto& s : step) {
            const std::int32_t nx = cx + s[0];
            const std::int32_t ny = cy + s[1];
            if (nx < -static_cast<std::int32_t>(radius) ||
                nx > static_cast<std::int32_t>(radius) ||
                ny < -static_cast<std::int32_t>(radius) ||
                ny > static_cast<std::int32_t>(radius))
                continue;
            const std::size_t idx = indexOf(nx, ny);
            if (info.componentMask[idx]) continue;
            const float* b = rgbAt(nx, ny);
            const double dr = static_cast<double>(a[0]) - b[0];
            const double dg = static_cast<double>(a[1]) - b[1];
            const double db = static_cast<double>(a[2]) - b[2];
            const double cr = static_cast<double>(centreRgb[0]) - b[0];
            const double cg = static_cast<double>(centreRgb[1]) - b[1];
            const double cb = static_cast<double>(centreRgb[2]) - b[2];
            if (std::sqrt(dr * dr + dg * dg + db * db) <= kTauStepRgb &&
                std::sqrt(cr * cr + cg * cg + cb * cb) <= kTauStepRgb) {
                info.componentMask[idx] = 1;
                queue.push({nx, ny});
            }
        }
    }
    double sum = 0.0;
    std::uint32_t count = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (info.componentMask[i]) {
            sum += patch.samples[i];
            ++count;
        }
    }
    info.componentSize = count;
    const double compMean = count ? sum / static_cast<double>(count) : 0.0;
    double var = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        if (info.componentMask[i]) {
            const double d = patch.samples[i] - compMean;
            var += d * d;
        }
    }
    info.componentVariance = count ? var / static_cast<double>(count) : 0.0;
    info.fallback = count < kMinComponentSamples || info.componentVariance < kMinComponentVariance;
    if (info.fallback) {
        info.effectiveMask.assign(n, 1);
        info.mean = patch.mean;
        info.variance = patch.variance;
    } else {
        info.effectiveMask = info.componentMask;
        info.mean = compMean;
        info.variance = info.componentVariance;
    }
    return info;
}

// Frozen W38 masked scorer, reproduced verbatim in logic from the W38 probe.
[[nodiscard]] arcmesh::HypothesisScore scoreMasked(const arcmesh::Camera& reference,
                                                   const arcmesh::ReferencePatch& patch,
                                                   const MaskInfo& mask,
                                                   const std::vector<arcmesh::SweepSourceView>& sources,
                                                   const arcmesh::SweepOptions& options, double depth)
{
    arcmesh::HypothesisScore score;
    const auto unprojected =
        arcmesh::unproject(reference, static_cast<double>(patch.x), static_cast<double>(patch.y), depth);
    if (!unprojected.valid) return score;
    const std::uint32_t radius = patch.radius;
    const std::size_t patchSize = patch.samples.size();
    std::vector<double> sourcePatch(patchSize, 0.0);
    const double meanA = mask.mean;
    const double varA = mask.variance;
    double costSum = 0.0;
    std::uint32_t support = 0;
    std::uint32_t occluded = 0;
    for (const auto& source : sources) {
        const arcmesh::Vec3 cameraPoint = source.camera.worldToCamera.apply(unprojected.world);
        const auto projected = arcmesh::projectCamera(source.camera, cameraPoint);
        if (!projected.valid || !arcmesh::inImage(source.camera, projected.u, projected.v)) continue;
        if (options.occlusionCheck && source.occlusionDepth != nullptr) {
            bool known = false;
            const double occlusionDepth =
                arcmesh::sampleSourceDepth(source, projected.u, projected.v, known);
            if (known && occlusionDepth < cameraPoint.z * (1.0 - options.occlusionMargin)) {
                ++occluded;
                continue;
            }
        }
        double sourceSum = 0.0;
        bool patchOk = true;
        std::uint32_t maskedCount = 0;
        for (std::int32_t dy = -static_cast<std::int32_t>(radius);
             dy <= static_cast<std::int32_t>(radius) && patchOk; ++dy) {
            for (std::int32_t dx = -static_cast<std::int32_t>(radius);
                 dx <= static_cast<std::int32_t>(radius); ++dx) {
                const auto index =
                    static_cast<std::size_t>(dy + static_cast<std::int32_t>(radius)) *
                        (2 * radius + 1) +
                    static_cast<std::size_t>(dx + static_cast<std::int32_t>(radius));
                if (!mask.effectiveMask[index]) continue;
                double value = 0.0;
                if (!sampleLuminanceLocal(source.image, projected.u + dx, projected.v + dy, value)) {
                    patchOk = false;
                    break;
                }
                sourcePatch[index] = value;
                sourceSum += value;
                ++maskedCount;
            }
        }
        if (!patchOk || maskedCount == 0) continue;
        const double meanB = sourceSum / static_cast<double>(maskedCount);
        double varB = 0.0;
        double cross = 0.0;
        for (std::size_t index = 0; index < patchSize; ++index) {
            if (!mask.effectiveMask[index]) continue;
            const double deltaB = sourcePatch[index] - meanB;
            varB += deltaB * deltaB;
            cross += (patch.samples[index] - meanA) * deltaB;
        }
        varB /= static_cast<double>(maskedCount);
        cross /= static_cast<double>(maskedCount);
        if (varB < options.flatVarianceEpsilon) continue;
        const double ncc = std::clamp(cross / std::sqrt(varA * varB), -1.0, 1.0);
        costSum += 1.0 - ncc;
        ++support;
    }
    if (support == 0) return score;
    score.cost = costSum / static_cast<double>(support);
    score.support = support;
    score.occluded = occluded;
    return score;
}

// --- W39 source-side per-sample occlusion rejection -------------------------

using SourceDepthProvider =
    std::function<bool(std::uint64_t viewId, std::int32_t ix, std::int32_t iy, double& depthOut)>;

[[nodiscard]] bool isOccludedSample(bool known, double estimatedZ, double hypothesisZ, double margin)
{
    return known && std::isfinite(estimatedZ) && std::isfinite(hypothesisZ) &&
           estimatedZ < hypothesisZ * (1.0 - margin);
}

struct W39Counters {
    std::uint64_t examined = 0;
    std::uint64_t dropped = 0;
    std::uint64_t known = 0;
    std::uint64_t lookups = 0;
    std::uint64_t oobLookups = 0;
    std::uint32_t sourcesLost = 0; // kept < kMinKeptSamples after >=1 drop
};

struct W39Score {
    arcmesh::HypothesisScore score;
    W39Counters counters;
};

// Masked ZNCC identical to scoreMasked, except per source and per sample an
// RGB-derived estimated source depth may drop that sample (see header).
// Reference/source statistics are recomputed over the kept samples only.
// A source votes iff kept >= kMinKeptSamples, kept reference variance
// >= kMinKeptRefVariance and kept source variance >= flatVarianceEpsilon.
// With an unknown-always provider this reduces exactly to scoreMasked.
[[nodiscard]] W39Score scoreMaskedSourceOccluded(
    const arcmesh::Camera& reference, const arcmesh::ReferencePatch& patch, const MaskInfo& mask,
    const std::vector<arcmesh::SweepSourceView>& sources, const arcmesh::SweepOptions& options,
    double depth, const SourceDepthProvider& provider)
{
    W39Score out;
    const auto unprojected =
        arcmesh::unproject(reference, static_cast<double>(patch.x), static_cast<double>(patch.y), depth);
    if (!unprojected.valid) return out;
    const std::uint32_t radius = patch.radius;
    const std::size_t patchSize = patch.samples.size();
    std::vector<double> sourcePatch(patchSize, 0.0);
    std::vector<char> kept(patchSize, 0);
    double costSum = 0.0;
    std::uint32_t support = 0;
    for (const auto& source : sources) {
        const arcmesh::Vec3 cameraPoint = source.camera.worldToCamera.apply(unprojected.world);
        const auto projected = arcmesh::projectCamera(source.camera, cameraPoint);
        if (!projected.valid || !arcmesh::inImage(source.camera, projected.u, projected.v)) continue;
        std::fill(kept.begin(), kept.end(), 0);
        double sourceSum = 0.0;
        bool patchOk = true;
        std::uint32_t keptCount = 0;
        std::uint32_t droppedHere = 0;
        for (std::int32_t dy = -static_cast<std::int32_t>(radius);
             dy <= static_cast<std::int32_t>(radius) && patchOk; ++dy) {
            for (std::int32_t dx = -static_cast<std::int32_t>(radius);
                 dx <= static_cast<std::int32_t>(radius); ++dx) {
                const auto index =
                    static_cast<std::size_t>(dy + static_cast<std::int32_t>(radius)) *
                        (2 * radius + 1) +
                    static_cast<std::size_t>(dx + static_cast<std::int32_t>(radius));
                if (!mask.effectiveMask[index]) continue;
                ++out.counters.examined;
                const double su = projected.u + dx;
                const double sv = projected.v + dy;
                const auto samplePoint = arcmesh::unproject(
                    reference, static_cast<double>(patch.x) + dx, static_cast<double>(patch.y) + dy, depth);
                if (!samplePoint.valid) {
                    patchOk = false;
                    break;
                }
                const arcmesh::Vec3 sampleSourceCam =
                    source.camera.worldToCamera.apply(samplePoint.world);
                const double hypothesisZ = sampleSourceCam.z;
                if (!std::isfinite(hypothesisZ) || hypothesisZ <= 0.0) {
                    patchOk = false;
                    break;
                }
                bool known = false;
                double estimatedZ = 0.0;
                const auto ix = static_cast<std::int32_t>(std::floor(su + 0.5));
                const auto iy = static_cast<std::int32_t>(std::floor(sv + 0.5));
                if (ix < 0 || iy < 0 || ix >= static_cast<std::int32_t>(source.camera.width) ||
                    iy >= static_cast<std::int32_t>(source.camera.height)) {
                    ++out.counters.oobLookups;
                } else {
                    ++out.counters.lookups;
                    if (provider) known = provider(source.camera.id, ix, iy, estimatedZ);
                    if (known && std::isfinite(estimatedZ)) {
                        ++out.counters.known;
                    } else {
                        known = false;
                    }
                }
                if (isOccludedSample(known, estimatedZ, hypothesisZ, options.occlusionMargin)) {
                    ++out.counters.dropped;
                    ++droppedHere;
                    continue;
                }
                double value = 0.0;
                if (!sampleLuminanceLocal(source.image, su, sv, value)) {
                    patchOk = false;
                    break;
                }
                sourcePatch[index] = value;
                kept[index] = 1;
                sourceSum += value;
                ++keptCount;
            }
        }
        if (!patchOk || keptCount == 0) continue;
        if (keptCount < kMinKeptSamples) {
            if (droppedHere > 0) ++out.counters.sourcesLost;
            continue;
        }
        double refSum = 0.0;
        for (std::size_t index = 0; index < patchSize; ++index) {
            if (kept[index]) refSum += patch.samples[index];
        }
        const double meanA = refSum / static_cast<double>(keptCount);
        double varA = 0.0;
        for (std::size_t index = 0; index < patchSize; ++index) {
            if (kept[index]) {
                const double d = patch.samples[index] - meanA;
                varA += d * d;
            }
        }
        varA /= static_cast<double>(keptCount);
        if (varA < kMinKeptRefVariance) {
            if (droppedHere > 0) ++out.counters.sourcesLost;
            continue;
        }
        const double meanB = sourceSum / static_cast<double>(keptCount);
        double varB = 0.0;
        double cross = 0.0;
        for (std::size_t index = 0; index < patchSize; ++index) {
            if (!kept[index]) continue;
            const double deltaB = sourcePatch[index] - meanB;
            varB += deltaB * deltaB;
            cross += (patch.samples[index] - meanA) * deltaB;
        }
        varB /= static_cast<double>(keptCount);
        cross /= static_cast<double>(keptCount);
        if (varB < options.flatVarianceEpsilon) continue;
        const double ncc = std::clamp(cross / std::sqrt(varA * varB), -1.0, 1.0);
        costSum += 1.0 - ncc;
        ++support;
    }
    if (support == 0) return out;
    out.score.cost = costSum / static_cast<double>(support);
    out.score.support = support;
    return out;
}

struct Winner {
    std::uint8_t status = 3;
    std::uint32_t plane = std::numeric_limits<std::uint32_t>::max();
    double cost = std::numeric_limits<double>::quiet_NaN();
    double second = std::numeric_limits<double>::quiet_NaN();
    double depth = 0.0;
    std::uint32_t support = 0;
};

struct PixelThree {
    Winner base;
    Winner w38;
    Winner w39;
    double patchMean = 0.0;
    double patchVariance = 0.0;
    MaskInfo mask;
    bool hasMask = false;
    W39Counters counters;
    std::uint64_t dropsAtWinner = 0;
    std::uint64_t examinedAtWinner = 0;
};

[[nodiscard]] PixelThree selectPixelThree(const arcmesh::Camera& reference,
                                          const arcmesh::SweepImage& referenceImage,
                                          const std::vector<arcmesh::SweepSourceView>& sources,
                                          const arcmesh::SweepOptions& options, std::uint32_t x,
                                          std::uint32_t y, bool computeCandidates,
                                          const SourceDepthProvider& provider)
{
    PixelThree out;
    const double rhoMin = 1.0 / options.maxDepth;
    const double rhoMax = 1.0 / options.minDepth;
    std::vector<double> planeDepths(options.planeCount);
    for (std::uint32_t k = 0; k < options.planeCount; ++k) {
        const double fraction =
            static_cast<double>(k) / static_cast<double>(options.planeCount - 1);
        const double rho = rhoMax - (rhoMax - rhoMin) * fraction;
        planeDepths[k] = 1.0 / rho;
    }

    arcmesh::ReferencePatch patch = arcmesh::makeReferencePatch(
        reference, referenceImage, options.patchRadius, options.flatVarianceEpsilon, x, y);
    if (patch.border) {
        out.base.status = 0;
        out.w38.status = 0;
        out.w39.status = 0;
        return out;
    }
    if (patch.flat) {
        out.base.status = 1;
        out.w38.status = 1;
        out.w39.status = 1;
        out.patchMean = patch.mean;
        out.patchVariance = patch.variance;
        return out;
    }
    out.patchMean = patch.mean;
    out.patchVariance = patch.variance;
    out.mask = buildMask(patch, referenceImage);
    out.hasMask = true;

    double bestBase = std::numeric_limits<double>::infinity();
    double secondBase = std::numeric_limits<double>::infinity();
    double bestW38 = std::numeric_limits<double>::infinity();
    double secondW38 = std::numeric_limits<double>::infinity();
    double bestW39 = std::numeric_limits<double>::infinity();
    double secondW39 = std::numeric_limits<double>::infinity();
    std::uint32_t bestBaseIdx = 0, bestBaseSup = 0, bestW38Idx = 0, bestW38Sup = 0, bestW39Idx = 0,
                  bestW39Sup = 0;
    std::uint64_t bestW39Dropped = 0, bestW39Examined = 0;
    for (std::uint32_t k = 0; k < options.planeCount; ++k) {
        const arcmesh::HypothesisScore bs =
            arcmesh::scoreDepthHypothesis(reference, patch, sources, options, planeDepths[k]);
        if (bs.support) {
            if (bs.cost < bestBase) {
                secondBase = bestBase; bestBase = bs.cost; bestBaseIdx = k; bestBaseSup = bs.support;
            } else if (bs.cost < secondBase) {
                secondBase = bs.cost;
            }
        }
        if (computeCandidates) {
            const arcmesh::HypothesisScore cs =
                scoreMasked(reference, patch, out.mask, sources, options, planeDepths[k]);
            if (cs.support) {
                if (cs.cost < bestW38) {
                    secondW38 = bestW38; bestW38 = cs.cost; bestW38Idx = k; bestW38Sup = cs.support;
                } else if (cs.cost < secondW38) {
                    secondW38 = cs.cost;
                }
            }
            const W39Score ws = scoreMaskedSourceOccluded(reference, patch, out.mask, sources,
                                                          options, planeDepths[k], provider);
            out.counters.examined += ws.counters.examined;
            out.counters.dropped += ws.counters.dropped;
            out.counters.known += ws.counters.known;
            out.counters.lookups += ws.counters.lookups;
            out.counters.oobLookups += ws.counters.oobLookups;
            out.counters.sourcesLost += ws.counters.sourcesLost;
            if (ws.score.support) {
                if (ws.score.cost < bestW39) {
                    secondW39 = bestW39; bestW39 = ws.score.cost; bestW39Idx = k;
                    bestW39Sup = ws.score.support;
                    bestW39Dropped = ws.counters.dropped;
                    bestW39Examined = ws.counters.examined;
                } else if (ws.score.cost < secondW39) {
                    secondW39 = ws.score.cost;
                }
            }
        }
    }
    if (!(bestBaseSup == 0 || bestBaseSup < options.minSupport)) {
        out.base = {2, bestBaseIdx, bestBase, std::isfinite(secondBase) ? secondBase : bestBase,
                    planeDepths[bestBaseIdx], bestBaseSup};
    }
    if (computeCandidates && !(bestW38Sup == 0 || bestW38Sup < options.minSupport)) {
        out.w38 = {2, bestW38Idx, bestW38, std::isfinite(secondW38) ? secondW38 : bestW38,
                   planeDepths[bestW38Idx], bestW38Sup};
    }
    if (computeCandidates && !(bestW39Sup == 0 || bestW39Sup < options.minSupport)) {
        out.w39 = {2, bestW39Idx, bestW39, std::isfinite(secondW39) ? secondW39 : bestW39,
                   planeDepths[bestW39Idx], bestW39Sup};
        out.dropsAtWinner = bestW39Dropped;
        out.examinedAtWinner = bestW39Examined;
    }
    return out;
}

struct ViewData {
    std::uint64_t id = 0;
    arcmesh::Camera camera;
    std::vector<float> rgb;
    arcmesh::SweepImage image() const { return {rgb.data(), camera.width, camera.height}; }
};

// On-demand RGB-derived source depth estimator with cache. A miss runs the
// actual native sweep scorer for that single source pixel (target view as
// reference, every other view as a native source). No masked/W39 scoring
// and no evaluation-side arrays participate.
class SourceDepthCache {
  public:
    struct Entry {
        std::uint64_t viewId = 0;
        std::uint32_t x = 0;
        std::uint32_t y = 0;
        bool valid = false;
        double depth = 0.0;
    };

    SourceDepthCache(std::vector<ViewData>* views, std::vector<std::uint64_t> order)
        : views_(views), order_(std::move(order))
    {
    }

    [[nodiscard]] bool lookup(std::uint64_t viewId, std::int32_t ix, std::int32_t iy,
                              const arcmesh::SweepOptions& options, double& depthOut)
    {
        const ViewData* target = find(viewId);
        if (target == nullptr || ix < 0 || iy < 0 ||
            ix >= static_cast<std::int32_t>(target->camera.width) ||
            iy >= static_cast<std::int32_t>(target->camera.height)) {
            ++oobLookups_;
            return false;
        }
        ++lookups_;
        const std::uint64_t key = makeKey(viewId, ix, iy);
        const auto it = cache_.find(key);
        if (it != cache_.end()) {
            ++hits_;
            if (it->second.valid) depthOut = it->second.depth;
            return it->second.valid;
        }
        ++misses_;
        const auto t0 = std::chrono::steady_clock::now();
        Entry entry;
        entry.viewId = viewId;
        entry.x = static_cast<std::uint32_t>(ix);
        entry.y = static_cast<std::uint32_t>(iy);
        std::vector<arcmesh::SweepSourceView> estimatorSources;
        for (const std::uint64_t otherId : order_) {
            if (otherId == viewId) continue;
            const ViewData* other = find(otherId);
            if (other == nullptr) continue;
            estimatorSources.push_back({other->camera, other->image(), nullptr});
        }
        arcmesh::ReferencePatch patch = arcmesh::makeReferencePatch(
            target->camera, target->image(), options.patchRadius, options.flatVarianceEpsilon,
            static_cast<std::uint32_t>(ix), static_cast<std::uint32_t>(iy));
        if (patch.border || patch.flat || estimatorSources.empty()) {
            ++invalidBorderFlat_;
            cache_.emplace(key, entry);
            estimatorSeconds_ += std::chrono::duration<double>(
                                     std::chrono::steady_clock::now() - t0)
                                     .count();
            return false;
        }
        ++estimatorCalls_;
        arcmesh::SweepOptions estOptions = options;
        estOptions.widePatchFallback = false;
        estOptions.occlusionCheck = false;
        const double rhoMin = 1.0 / estOptions.maxDepth;
        const double rhoMax = 1.0 / estOptions.minDepth;
        double best = std::numeric_limits<double>::infinity();
        std::uint32_t bestSup = 0;
        double bestDepth = 0.0;
        for (std::uint32_t k = 0; k < estOptions.planeCount; ++k) {
            const double fraction =
                static_cast<double>(k) / static_cast<double>(estOptions.planeCount - 1);
            const double rho = rhoMax - (rhoMax - rhoMin) * fraction;
            const double planeDepth = 1.0 / rho;
            const arcmesh::HypothesisScore s = arcmesh::scoreDepthHypothesis(
                target->camera, patch, estimatorSources, estOptions, planeDepth);
            if (s.support && s.cost < best) {
                best = s.cost;
                bestSup = s.support;
                bestDepth = planeDepth;
            }
        }
        if (bestSup >= estOptions.minSupport && bestSup > 0) {
            entry.valid = true;
            entry.depth = bestDepth;
            ++validEntries_;
        } else {
            ++invalidNoWinner_;
        }
        cache_.emplace(key, entry);
        estimatorSeconds_ +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (entry.valid) depthOut = entry.depth;
        return entry.valid;
    }

    [[nodiscard]] std::uint64_t lookups() const { return lookups_; }
    [[nodiscard]] std::uint64_t hits() const { return hits_; }
    [[nodiscard]] std::uint64_t misses() const { return misses_; }
    [[nodiscard]] std::uint64_t estimatorCalls() const { return estimatorCalls_; }
    [[nodiscard]] std::uint64_t validEntries() const { return validEntries_; }
    [[nodiscard]] std::uint64_t invalidBorderFlat() const { return invalidBorderFlat_; }
    [[nodiscard]] std::uint64_t invalidNoWinner() const { return invalidNoWinner_; }
    [[nodiscard]] std::uint64_t oobLookups() const { return oobLookups_; }
    [[nodiscard]] double estimatorSeconds() const { return estimatorSeconds_; }

    [[nodiscard]] std::vector<Entry> sortedEntries() const
    {
        std::vector<Entry> entries;
        entries.reserve(cache_.size());
        for (const auto& kv : cache_) entries.push_back(kv.second);
        std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
            if (a.viewId != b.viewId) return a.viewId < b.viewId;
            if (a.y != b.y) return a.y < b.y;
            return a.x < b.x;
        });
        return entries;
    }

  private:
    static std::uint64_t makeKey(std::uint64_t viewId, std::int32_t ix, std::int32_t iy)
    {
        return (viewId << 42) | (static_cast<std::uint64_t>(static_cast<std::uint32_t>(iy)) << 21) |
               static_cast<std::uint32_t>(ix);
    }

    [[nodiscard]] const ViewData* find(std::uint64_t viewId) const
    {
        for (const auto& v : *views_) {
            if (v.id == viewId) return &v;
        }
        return nullptr;
    }

    std::vector<ViewData>* views_ = nullptr;
    std::vector<std::uint64_t> order_;
    std::unordered_map<std::uint64_t, Entry> cache_;
    std::uint64_t lookups_ = 0;
    std::uint64_t hits_ = 0;
    std::uint64_t misses_ = 0;
    std::uint64_t estimatorCalls_ = 0;
    std::uint64_t validEntries_ = 0;
    std::uint64_t invalidBorderFlat_ = 0;
    std::uint64_t invalidNoWinner_ = 0;
    std::uint64_t oobLookups_ = 0;
    double estimatorSeconds_ = 0.0;
};

int traceMode(const char* inPath, const char* outPath, const char* sourceDumpPath)
{
    std::ifstream in(inPath, std::ios::binary);
    if (!in) die(std::string("cannot open input ") + inPath);
    char magic[4] = {};
    in.read(magic, 4);
    if (std::memcmp(magic, "W39P", 4) != 0) die("bad input magic");
    std::uint32_t version = 0;
    readPod(in, version);
    if (version != 1) die("unsupported input version");
    std::uint32_t nViews = 0;
    readPod(in, nViews);
    std::vector<ViewData> views;
    views.reserve(nViews);
    std::vector<std::uint64_t> viewOrder;
    std::unordered_map<std::uint64_t, std::size_t> indexById;
    for (std::uint32_t i = 0; i < nViews; ++i) {
        ViewData view;
        readPod(in, view.id);
        std::uint32_t w = 0, h = 0, model = 0;
        readPod(in, w); readPod(in, h); readPod(in, model);
        double params[9] = {};
        for (double& p : params) readPod(in, p);
        double rot[9] = {};
        for (double& r : rot) readPod(in, r);
        double trans[3] = {};
        for (double& t : trans) readPod(in, t);
        view.camera.id = view.id;
        view.camera.width = w;
        view.camera.height = h;
        view.camera.intrinsics.model =
            model == 1 ? arcmesh::CameraModel::radialTangential : arcmesh::CameraModel::pinhole;
        view.camera.intrinsics.fx = params[0];
        view.camera.intrinsics.fy = params[1];
        view.camera.intrinsics.cx = params[2];
        view.camera.intrinsics.cy = params[3];
        view.camera.intrinsics.k1 = params[4];
        view.camera.intrinsics.k2 = params[5];
        view.camera.intrinsics.p1 = params[6];
        view.camera.intrinsics.p2 = params[7];
        view.camera.intrinsics.k3 = params[8];
        std::memcpy(view.camera.worldToCamera.rotation.m, rot, sizeof(rot));
        view.camera.worldToCamera.translation = {trans[0], trans[1], trans[2]};
        view.rgb.resize(static_cast<std::size_t>(w) * h * 3);
        if (!in.read(reinterpret_cast<char*>(view.rgb.data()),
                     static_cast<std::streamsize>(view.rgb.size() * sizeof(float))))
            die("unexpected EOF in view pixels");
        indexById[view.id] = views.size();
        viewOrder.push_back(view.id);
        views.push_back(std::move(view));
    }
    std::uint32_t nPixels = 0;
    readPod(in, nPixels);

    // Rebuild per-pixel records first so header counters are final before writing.
    // The pixel records are read and scored in input order; results are kept
    // in memory (selected-pixel experiment sizes only).
    struct PendingPixel {
        std::uint64_t refId = 0;
        std::uint32_t x = 0;
        std::uint32_t y = 0;
        PixelThree result;
    };
    std::vector<PendingPixel> pending;
    pending.reserve(nPixels);
    SourceDepthCache cache(&views, viewOrder);

    for (std::uint32_t pi = 0; pi < nPixels; ++pi) {
        std::uint64_t refId = 0;
        readPod(in, refId);
        std::uint32_t x = 0, y = 0, nSrc = 0;
        readPod(in, x); readPod(in, y); readPod(in, nSrc);
        std::vector<std::uint64_t> srcIds(nSrc);
        for (auto& s : srcIds) readPod(in, s);
        double minD = 0, maxD = 0, flatEps = 0;
        std::uint32_t planeCount = 0, patchRadius = 0, minSupport = 0;
        readPod(in, minD); readPod(in, maxD);
        readPod(in, planeCount); readPod(in, patchRadius); readPod(in, minSupport);
        readPod(in, flatEps);

        const auto refIt = indexById.find(refId);
        if (refIt == indexById.end()) die("unknown reference view in pixel record");
        std::vector<arcmesh::SweepSourceView> sources;
        for (const std::uint64_t sid : srcIds) {
            const auto it = indexById.find(sid);
            if (it == indexById.end()) die("unknown source view in pixel record");
            arcmesh::SweepSourceView entry;
            entry.camera = views[it->second].camera;
            entry.image = views[it->second].image();
            entry.occlusionDepth = nullptr;
            sources.push_back(entry);
        }
        arcmesh::SweepOptions options;
        options.minDepth = minD;
        options.maxDepth = maxD;
        options.planeCount = planeCount;
        options.patchRadius = patchRadius;
        options.minSupport = minSupport;
        options.flatVarianceEpsilon = flatEps;
        options.widePatchFallback = false;
        options.occlusionCheck = true;
        options.occlusionMargin = kOcclusionMargin;

        const SourceDepthProvider provider =
            [&cache, &options](std::uint64_t viewId, std::int32_t ix, std::int32_t iy,
                               double& depthOut) {
                return cache.lookup(viewId, ix, iy, options, depthOut);
            };
        const PixelThree res = selectPixelThree(views[refIt->second].camera,
                                                views[refIt->second].image(), sources, options, x, y,
                                                true, provider);
        pending.push_back({refId, x, y, res});
    }

    std::ofstream out(outPath, std::ios::binary);
    if (!out) die(std::string("cannot open output ") + outPath);
    out.write("W39O", 4);
    writePod<std::uint32_t>(out, 1);
    writePod(out, nPixels);
    writePod(out, cache.lookups());
    writePod(out, cache.hits());
    writePod(out, cache.misses());
    writePod(out, cache.estimatorCalls());
    writePod(out, cache.validEntries());
    writePod(out, cache.invalidBorderFlat());
    writePod(out, cache.invalidNoWinner());
    writePod(out, cache.oobLookups());
    writePod(out, cache.estimatorSeconds());

    const auto writeWinner = [&out](const Winner& w) {
        writePod(out, w.status);
        writePod(out, w.plane);
        writePod(out, w.cost);
        writePod(out, w.second);
        writePod(out, w.depth);
        writePod(out, w.support);
    };
    for (const auto& pp : pending) {
        writePod(out, pp.refId);
        writePod(out, pp.x);
        writePod(out, pp.y);
        writeWinner(pp.result.base);
        writeWinner(pp.result.w38);
        writeWinner(pp.result.w39);
        writePod(out, pp.result.patchMean);
        writePod(out, pp.result.patchVariance);
        writePod(out, pp.result.hasMask ? pp.result.mask.componentSize : std::uint32_t{0});
        writePod(out, static_cast<std::uint8_t>(pp.result.hasMask && pp.result.mask.fallback ? 1 : 0));
        writePod(out, pp.result.hasMask ? pp.result.mask.componentVariance : 0.0);
        writePod(out, pp.result.counters.examined);
        writePod(out, pp.result.counters.dropped);
        writePod(out, pp.result.counters.known);
        writePod(out, pp.result.counters.lookups);
        writePod(out, pp.result.counters.oobLookups);
        writePod(out, pp.result.counters.sourcesLost);
        writePod(out, pp.result.dropsAtWinner);
        writePod(out, pp.result.examinedAtWinner);
    }
    out.flush();
    if (!out) die("failed writing trace output");

    const std::vector<SourceDepthCache::Entry> entries = cache.sortedEntries();
    std::ofstream dump(sourceDumpPath, std::ios::binary);
    if (!dump) die(std::string("cannot open source dump ") + sourceDumpPath);
    dump.write("W39S", 4);
    writePod<std::uint32_t>(dump, 1);
    writePod<std::uint32_t>(dump, static_cast<std::uint32_t>(entries.size()));
    writePod(dump, cache.lookups());
    writePod(dump, cache.hits());
    writePod(dump, cache.misses());
    writePod(dump, cache.estimatorCalls());
    for (const auto& e : entries) {
        writePod(dump, e.viewId);
        writePod(dump, e.x);
        writePod(dump, e.y);
        writePod(dump, static_cast<std::uint8_t>(e.valid ? 1 : 0));
        writePod(dump, e.depth);
    }
    dump.flush();
    if (!dump) die("failed writing source dump");

    std::cout << "w39_probe trace: " << nPixels << " pixels, " << nViews << " views"
              << " lookups=" << cache.lookups() << " hits=" << cache.hits()
              << " misses=" << cache.misses() << " estimatorCalls=" << cache.estimatorCalls()
              << " validEntries=" << cache.validEntries()
              << " invalidBorderFlat=" << cache.invalidBorderFlat()
              << " invalidNoWinner=" << cache.invalidNoWinner()
              << " oobLookups=" << cache.oobLookups()
              << " estimatorSeconds=" << cache.estimatorSeconds() << "\n";
    return 0;
}

// ---------------------------------------------------------------------------
// Selftest fixtures
// ---------------------------------------------------------------------------

arcmesh::Camera testCam(std::uint64_t id, double centerX, std::uint32_t w = 128, std::uint32_t h = 96)
{
    arcmesh::Camera camera;
    camera.id = id;
    camera.width = w;
    camera.height = h;
    camera.intrinsics.model = arcmesh::CameraModel::pinhole;
    camera.intrinsics.fx = 100.0;
    camera.intrinsics.fy = 100.0;
    camera.intrinsics.cx = 63.5;
    camera.intrinsics.cy = 47.5;
    camera.worldToCamera.translation = {-centerX, 0.0, 0.0};
    return camera;
}

arcmesh::Vec3 wallpaper(const arcmesh::Vec3& point)
{
    return {0.5 + 0.5 * std::sin(80.0 * point.x + 1.3) * std::sin(0.79 * 80.0 * point.y + 0.7),
            0.5 + 0.5 * std::sin(0.89 * 80.0 * point.x + 2.1) * std::cos(0.74 * 80.0 * point.y + 1.9),
            0.5 + 0.5 * std::cos(0.84 * 80.0 * point.x + 0.3) * std::sin(0.96 * 80.0 * point.y + 2.9)};
}

std::vector<float> renderPlane(const arcmesh::Camera& camera, const arcmesh::Vec3& normal, double d)
{
    std::vector<float> image(static_cast<std::size_t>(camera.width) * camera.height * 3, 0.0f);
    const arcmesh::Vec3 center = camera.worldToCamera.center();
    for (std::uint32_t y = 0; y < camera.height; ++y) {
        for (std::uint32_t x = 0; x < camera.width; ++x) {
            const arcmesh::Vec3 dir{(static_cast<double>(x) - camera.intrinsics.cx) / camera.intrinsics.fx,
                                    (static_cast<double>(y) - camera.intrinsics.cy) / camera.intrinsics.fy, 1.0};
            const double denom = arcmesh::dot(normal, dir);
            if (std::fabs(denom) < 1e-12) continue;
            const double t = (d - arcmesh::dot(normal, center)) / denom;
            if (t <= 1e-9) continue;
            const arcmesh::Vec3 point = center + dir * t;
            const arcmesh::Vec3 color = wallpaper(point);
            float* pixel = image.data() + (static_cast<std::size_t>(y) * camera.width + x) * 3;
            pixel[0] = static_cast<float>(color.x);
            pixel[1] = static_cast<float>(color.y);
            pixel[2] = static_cast<float>(color.z);
        }
    }
    return image;
}

arcmesh::SweepOptions selfOptions()
{
    arcmesh::SweepOptions options;
    options.minDepth = 1.6;
    options.maxDepth = 2.4;
    options.planeCount = 11;
    options.patchRadius = 2;
    options.minSupport = 1;
    options.flatVarianceEpsilon = 1e-8;
    options.widePatchFallback = false;
    options.occlusionCheck = true;
    options.occlusionMargin = kOcclusionMargin;
    return options;
}

std::size_t baselineParity(const arcmesh::Camera& refCam, const std::vector<float>& refImg,
                           const arcmesh::Camera& srcCam, const std::vector<float>& srcImg,
                           const arcmesh::SweepOptions& options)
{
    const std::vector<arcmesh::SweepSourceView> sources{
        {srcCam, {srcImg.data(), srcCam.width, srcCam.height}, nullptr}};
    const arcmesh::SweepImage refImage{refImg.data(), refCam.width, refCam.height};
    const arcmesh::SweepResult full = arcmesh::sweepPlanes(refCam, refImage, sources, options);
    const SourceDepthProvider noProvider;
    std::size_t mismatches = 0;
    for (std::uint32_t y = 0; y < refCam.height; ++y) {
        for (std::uint32_t x = 0; x < refCam.width; ++x) {
            const PixelThree sel = selectPixelThree(refCam, refImage, sources, options, x, y, false,
                                                    noProvider);
            const arcmesh::SweepPixel& px = full.pixels[static_cast<std::size_t>(y) * refCam.width + x];
            bool ok = true;
            if (px.valid) {
                ok = sel.base.status == 2 && sel.base.plane == px.planeIndex &&
                     sel.base.support == px.support && sel.base.depth == px.depth &&
                     sel.base.cost == px.cost && sel.base.second == px.secondCost;
            } else {
                ok = sel.base.status != 2;
            }
            if (!ok) ++mismatches;
        }
    }
    return mismatches;
}

int selftest()
{
    int failures = 0;
    auto report = [&failures](const char* name, bool ok, const std::string& extra) {
        std::cout << "SELFTEST " << name << (ok ? " ok" : " FAIL") << " " << extra << "\n";
        if (!ok) ++failures;
    };
    const arcmesh::SweepOptions options = selfOptions();
    const arcmesh::Camera ref = testCam(1, 0.0);
    const arcmesh::Camera srcA = testCam(2, 0.4);
    const arcmesh::Camera srcB = testCam(3, -0.35);

    const SourceDepthProvider unknownProvider =
        [](std::uint64_t, std::int32_t, std::int32_t, double&) { return false; };

    // 1) Baseline replication vs sweepPlanes (fronto / slanted / flat ref).
    {
        const auto refImg = renderPlane(ref, {0, 0, 1}, 2.0);
        const auto imgA = renderPlane(srcA, {0, 0, 1}, 2.0);
        const std::size_t m = baselineParity(ref, refImg, srcA, imgA, options);
        report("baseline_vs_sweepPlanes_fronto", m == 0, "mismatches=" + std::to_string(m));
    }
    {
        const arcmesh::Vec3 n = arcmesh::normalized(arcmesh::Vec3{-0.3, 0.12, 1.0});
        const auto refImg = renderPlane(ref, n, 1.9);
        const auto imgA = renderPlane(srcA, n, 1.9);
        const std::size_t m = baselineParity(ref, refImg, srcA, imgA, options);
        report("baseline_vs_sweepPlanes_slanted", m == 0, "mismatches=" + std::to_string(m));
    }
    {
        const std::vector<float> flatRef(static_cast<std::size_t>(ref.width) * ref.height * 3, 0.5f);
        const auto imgA = renderPlane(srcA, {0, 0, 1}, 2.0);
        const std::size_t m = baselineParity(ref, flatRef, srcA, imgA, options);
        report("baseline_vs_sweepPlanes_flatref", m == 0, "mismatches=" + std::to_string(m));
        // Flat negative: W39 must also be invalid (status 1) on a flat patch.
        const std::vector<arcmesh::SweepSourceView> sources{
            {srcA, {imgA.data(), srcA.width, srcA.height}, nullptr}};
        const arcmesh::SweepImage refImage{flatRef.data(), ref.width, ref.height};
        const PixelThree sel = selectPixelThree(ref, refImage, sources, options, 64, 48, true,
                                                unknownProvider);
        report("w39_flat_negative_invalid", sel.w39.status == 1 && sel.w38.status == 1,
               "w39Status=" + std::to_string(sel.w39.status));
    }

    // 2) W39 with unknown depths == frozen W38 masked scorer exactly.
    {
        const auto refImg = renderPlane(ref, {0, 0, 1}, 2.0);
        const auto imgA = renderPlane(srcA, {0, 0, 1}, 2.0);
        const auto imgB = renderPlane(srcB, {0, 0, 1}, 2.0);
        const std::vector<arcmesh::SweepSourceView> sources{
            {srcA, {imgA.data(), srcA.width, srcA.height}, nullptr},
            {srcB, {imgB.data(), srcB.width, srcB.height}, nullptr}};
        const arcmesh::SweepImage refImage{refImg.data(), ref.width, ref.height};
        std::size_t checked = 0;
        double maxDiff = 0.0;
        std::size_t supportMismatch = 0;
        const double depths[4] = {1.7, 1.9, 2.0, 2.2};
        for (std::uint32_t y = 3; y + 3 < ref.height; y += 7) {
            for (std::uint32_t x = 3; x + 3 < ref.width; x += 7) {
                arcmesh::ReferencePatch patch = arcmesh::makeReferencePatch(
                    ref, refImage, options.patchRadius, options.flatVarianceEpsilon, x, y);
                if (patch.border || patch.flat) continue;
                const MaskInfo mask = buildMask(patch, refImage);
                for (double depth : depths) {
                    const auto w38 = scoreMasked(ref, patch, mask, sources, options, depth);
                    const auto w39 = scoreMaskedSourceOccluded(ref, patch, mask, sources, options,
                                                               depth, unknownProvider);
                    ++checked;
                    if (w38.support != w39.score.support) {
                        ++supportMismatch;
                    } else if (w38.support) {
                        maxDiff = std::max(maxDiff, std::fabs(w38.cost - w39.score.cost));
                    }
                    if (w39.counters.dropped != 0 || w39.counters.known != 0) ++supportMismatch;
                }
            }
        }
        report("w39_unknown_depths_eq_w38_masked",
               checked > 0 && maxDiff <= 1e-12 && supportMismatch == 0,
               "checked=" + std::to_string(checked) +
                   " maxAbsCostDiff=" + std::to_string(maxDiff) +
                   " mismatches=" + std::to_string(supportMismatch));
    }

    // 3) Occlusion decision unit checks (known-closer drops; unknown keeps).
    {
        const bool closer = isOccludedSample(true, 1.90, 2.00, kOcclusionMargin);
        const bool withinMargin = isOccludedSample(true, 1.97, 2.00, kOcclusionMargin);
        const bool boundary = isOccludedSample(true, 2.00 * (1.0 - kOcclusionMargin), 2.00,
                                               kOcclusionMargin);
        const bool farther = isOccludedSample(true, 2.10, 2.00, kOcclusionMargin);
        const bool unknownCloser = isOccludedSample(false, 1.00, 2.00, kOcclusionMargin);
        const bool ok = closer && !withinMargin && !boundary && !farther && !unknownCloser;
        report("occlusion_decision_known_vs_unknown", ok,
               "closer=" + std::to_string(closer) + " unknownCloser=" + std::to_string(unknownCloser));
    }

    // 4) Estimator at required pixels: native sweep one pixel, cache reuse,
    //    border/flat unknown.
    {
        const auto refImg = renderPlane(ref, {0, 0, 1}, 2.0);
        const auto imgA = renderPlane(srcA, {0, 0, 1}, 2.0);
        const auto imgB = renderPlane(srcB, {0, 0, 1}, 2.0);
        std::vector<ViewData> views(3);
        views[0].id = 1; views[0].camera = ref; views[0].rgb = refImg;
        views[1].id = 2; views[1].camera = srcA; views[1].rgb = imgA;
        views[2].id = 3; views[2].camera = srcB; views[2].rgb = imgB;
        SourceDepthCache cache(&views, {1, 2, 3});
        double depth = 0.0;
        const bool known = cache.lookup(2, 64, 48, options, depth);
        const bool missOk = known && std::fabs(depth - 2.0) < 1e-9 && cache.misses() == 1 &&
                            cache.estimatorCalls() == 1;
        double depth2 = 0.0;
        const bool known2 = cache.lookup(2, 64, 48, options, depth2);
        const bool hitOk = known2 && depth2 == depth && cache.hits() == 1 && cache.misses() == 1;
        report("estimator_native_sweep_at_pixel_and_cache", missOk && hitOk,
               "depth=" + std::to_string(depth) + " misses=" + std::to_string(cache.misses()) +
                   " hits=" + std::to_string(cache.hits()));
        double ignored = 0.0;
        const bool borderKnown = cache.lookup(2, 0, 0, options, ignored);
        report("estimator_border_unknown", !borderKnown,
               "borderFlatInvalid=" + std::to_string(cache.invalidBorderFlat()));
        std::vector<ViewData> flatViews(3);
        const std::vector<float> flatImg(static_cast<std::size_t>(srcA.width) * srcA.height * 3, 0.5f);
        flatViews[0] = views[0];
        flatViews[1].id = 2; flatViews[1].camera = srcA; flatViews[1].rgb = flatImg;
        flatViews[2] = views[2];
        SourceDepthCache flatCache(&flatViews, {1, 2, 3});
        const bool flatKnown = flatCache.lookup(2, 64, 48, options, ignored);
        report("estimator_flat_source_unknown", !flatKnown,
               "borderFlatInvalid=" + std::to_string(flatCache.invalidBorderFlat()));
    }

    // 5) Synthetic provider: full occlusion of one source, partial support.
    {
        const auto refImg = renderPlane(ref, {0, 0, 1}, 2.0);
        const auto imgA = renderPlane(srcA, {0, 0, 1}, 2.0);
        const auto imgB = renderPlane(srcB, {0, 0, 1}, 2.0);
        const std::vector<arcmesh::SweepSourceView> sources{
            {srcA, {imgA.data(), srcA.width, srcA.height}, nullptr},
            {srcB, {imgB.data(), srcB.width, srcB.height}, nullptr}};
        const arcmesh::SweepImage refImage{refImg.data(), ref.width, ref.height};
        arcmesh::ReferencePatch patch = arcmesh::makeReferencePatch(ref, refImage, 2, 1e-8, 64, 48);
        const MaskInfo mask = buildMask(patch, refImage);
        const auto w38 = scoreMasked(ref, patch, mask, sources, options, 2.0);

        const SourceDepthProvider occludeA = [](std::uint64_t viewId, std::int32_t, std::int32_t,
                                                double& out) {
            if (viewId == 2) {
                out = 1.0;
                return true;
            }
            return false;
        };
        const auto w39full = scoreMaskedSourceOccluded(ref, patch, mask, sources, options, 2.0,
                                                       occludeA);
        report("w39_synthetic_occluder_drops_source_samples",
               w38.support == 2 && w39full.score.support == 1 && w39full.counters.dropped == 25 &&
                   w39full.counters.known == 25,
               "w38Support=" + std::to_string(w38.support) +
                   " w39Support=" + std::to_string(w39full.score.support) +
                   " dropped=" + std::to_string(w39full.counters.dropped));

        // Partial: occlude left half in source A (kept >= min) -> still votes.
        const auto centre = arcmesh::projectCamera(
            srcA, srcA.worldToCamera.apply(arcmesh::unproject(ref, 64.0, 48.0, 2.0).world));
        const auto centreIx = static_cast<std::int32_t>(std::floor(centre.u + 0.5));
        const SourceDepthProvider occludeLeftHalf =
            [centreIx](std::uint64_t viewId, std::int32_t ix, std::int32_t, double& out) {
                if (viewId == 2 && ix < centreIx) {
                    out = 1.0;
                    return true;
                }
                return false;
            };
        const auto w39partial = scoreMaskedSourceOccluded(ref, patch, mask, sources, options, 2.0,
                                                          occludeLeftHalf);
        const std::uint64_t keptA = 25 - w39partial.counters.dropped;
        // B contributes 25 examined with no drops; dropped are all from A.
        report("w39_partial_support_still_votes_when_enough_kept",
               w39partial.score.support == 2 && w39partial.counters.dropped > 0 &&
                   w39partial.counters.dropped < 25 && keptA >= kMinKeptSamples,
               "support=" + std::to_string(w39partial.score.support) +
                   " dropped=" + std::to_string(w39partial.counters.dropped));

        // Sparse kept: occlude everything in A except the centre sample.
        const auto centreIy = static_cast<std::int32_t>(std::floor(centre.v + 0.5));
        const SourceDepthProvider occludeAllButCentre =
            [centreIx, centreIy](std::uint64_t viewId, std::int32_t ix, std::int32_t iy,
                                 double& out) {
                if (viewId == 2 && !(ix == centreIx && iy == centreIy)) {
                    out = 1.0;
                    return true;
                }
                return false;
            };
        const auto w39sparse = scoreMaskedSourceOccluded(ref, patch, mask, sources, options, 2.0,
                                                         occludeAllButCentre);
        report("w39_partial_support_lost_below_min_kept",
               w39sparse.score.support == 1 && w39sparse.counters.dropped == 24 &&
                   w39sparse.counters.sourcesLost == 1,
               "support=" + std::to_string(w39sparse.score.support) +
                   " dropped=" + std::to_string(w39sparse.counters.dropped) +
                   " sourcesLost=" + std::to_string(w39sparse.counters.sourcesLost));
    }

    // 6) Texture-edge / single-plane control: real estimator drops nothing at
    //    the true plane and W39 winner == W38 winner on a sampled grid.
    {
        const auto refImg = renderPlane(ref, {0, 0, 1}, 2.0);
        const auto imgA = renderPlane(srcA, {0, 0, 1}, 2.0);
        const auto imgB = renderPlane(srcB, {0, 0, 1}, 2.0);
        std::vector<ViewData> views(3);
        views[0].id = 1; views[0].camera = ref; views[0].rgb = refImg;
        views[1].id = 2; views[1].camera = srcA; views[1].rgb = imgA;
        views[2].id = 3; views[2].camera = srcB; views[2].rgb = imgB;
        SourceDepthCache cache(&views, {1, 2, 3});
        const std::vector<arcmesh::SweepSourceView> sources{
            {srcA, {imgA.data(), srcA.width, srcA.height}, nullptr},
            {srcB, {imgB.data(), srcB.width, srcB.height}, nullptr}};
        const arcmesh::SweepImage refImage{refImg.data(), ref.width, ref.height};
        const SourceDepthProvider provider = [&cache, &options](std::uint64_t viewId,
                                                                 std::int32_t ix, std::int32_t iy,
                                                                 double& out) {
            return cache.lookup(viewId, ix, iy, options, out);
        };
        std::size_t compared = 0;
        std::size_t mismatches = 0;
        std::uint64_t droppedAtTrue = 0;
        for (std::uint32_t y = 8; y + 8 < ref.height; y += 11) {
            for (std::uint32_t x = 8; x + 8 < ref.width; x += 11) {
                const PixelThree sel = selectPixelThree(ref, refImage, sources, options, x, y, true,
                                                        provider);
                if (sel.w38.status != 2) continue;
                ++compared;
                if (sel.w39.status != 2 || sel.w39.plane != sel.w38.plane) ++mismatches;
                arcmesh::ReferencePatch patch = arcmesh::makeReferencePatch(
                    ref, refImage, options.patchRadius, options.flatVarianceEpsilon, x, y);
                const MaskInfo mask = buildMask(patch, refImage);
                const auto atTrue = scoreMaskedSourceOccluded(ref, patch, mask, sources, options,
                                                              2.0, provider);
                droppedAtTrue += atTrue.counters.dropped;
            }
        }
        report("w39_single_plane_controls_preserved_with_estimator",
               compared > 0 && mismatches == 0 && droppedAtTrue == 0,
               "compared=" + std::to_string(compared) +
                   " mismatches=" + std::to_string(mismatches) +
                   " droppedAtTruePlane=" + std::to_string(droppedAtTrue));
    }

    std::cout << "SELFTEST_RESULT failures=" << failures << "\n";
    return failures == 0 ? 0 : 1;
}

} // namespace

int main(int argc, char** argv)
{
    try {
        if (argc == 2 && std::strcmp(argv[1], "--selftest") == 0) return selftest();
        if (argc == 5 && std::strcmp(argv[1], "--trace") == 0)
            return traceMode(argv[2], argv[3], argv[4]);
        std::cerr << "usage: w39_probe --selftest | --trace <in.bin> <out.bin> <src.bin>\n";
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "w39_probe exception: " << e.what() << "\n";
        return 2;
    }
}
