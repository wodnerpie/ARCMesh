// W38 evaluation-only boundary-aware patch scoring probe. Diagnostic only.
//
// Baseline path calls the ACTUAL native arcmesh::scoreDepthHypothesis /
// makeReferencePatch (src/geometry/sweep.cpp), unmodified. The candidate
// path is the single preregistered hypothesis in
// D:/ARCMesh/W38-boundary-sweep-20261212/PREREGISTRATION.json:
// masked ZNCC over the centre-connected RGB photometric support of the
// reference patch (4-connected BFS from centre; neighbours joined iff
// linear-RGB step <= 0.30 AND distance to the centre pixel <= 0.30;
// v2 centre-anchored rule, see AMENDMENT-v2.md), with fallback to the full patch
// when the component has <5 samples or luminance variance < 1e-4.
// When the mask is the full patch the masked scorer is required (and
// self-tested) to reproduce scoreDepthHypothesis exactly.
//
// Modes:
//   w38_probe --selftest
//   w38_probe --trace <input.bin> <output.bin>
//
// Trace binary input (little-endian POD, written by the Python driver):
//   magic "W38P", u32 version=1, u32 nViews
//   per view: u64 id, u32 w, u32 h, u32 model, f64 fx fy cx cy k1 k2 p1 p2 k3,
//             f64 R[9], f64 t[3], float32 w*h*3 linear RGB
//   u32 nPixels
//   per pixel: u64 refId, u32 x, u32 y, u32 nSrc, u64 srcIds[nSrc],
//              f64 minDepth, f64 maxDepth, u32 planeCount, u32 patchRadius,
//              u32 minSupport, f64 flatEps
// Output binary:
//   magic "W38O", u32 version=1, u32 nPixels
//   per pixel: u64 refId, u32 x, u32 y,
//     u8 baseStatus (0 border,1 flat,2 winner,3 no-winner), u32 basePlane,
//     f64 baseCost, baseSecond, baseDepth, u32 baseSupport,
//     u8 candStatus, u32 candPlane, f64 candCost, candSecond, candDepth,
//     u32 candSupport, f64 patchMean, patchVariance,
//     u32 componentSize, u8 usedFallback, f64 componentVariance,
//     u32 planeCount,
//     per plane: f64 depth, f64 baseCost(NaN if support==0), u32 baseSupport,
//                f64 candCost(NaN if support==0), u32 candSupport

#include "geometry/sweep.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

[[noreturn]] void die(const std::string& msg)
{
    std::cerr << "w38_probe: " << msg << "\n";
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

// Preregistered candidate constants (PREREGISTRATION.json). Not tuned.
constexpr double kTauStepRgb = 0.30;
constexpr std::uint32_t kMinComponentSamples = 5;
constexpr double kMinComponentVariance = 1e-4;
constexpr double kSampleEdgeEpsilon = 1e-4; // same clamp as native sweep.cpp
constexpr double kLumR = 0.2126;
constexpr double kLumG = 0.7152;
constexpr double kLumB = 0.0722;

[[nodiscard]] double luminanceOf(const float* rgb)
{
    return kLumR * rgb[0] + kLumG * rgb[1] + kLumB * rgb[2];
}

// Bilinear luminance sampler mirroring sweep.cpp sampleLuminance exactly
// (same domain, clamp and arithmetic order), needed by the masked scorer.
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
    std::vector<char> effectiveMask; // patchSize entries, used for scoring
    std::vector<char> componentMask; // raw centre-connected component
    std::uint32_t componentSize = 0;
    double componentVariance = 0.0;
    bool fallback = true;
    double mean = 0.0;
    double variance = 0.0;
};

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

// Masked ZNCC scorer. With an all-true mask and patch.mean/variance this
// reproduces arcmesh::scoreDepthHypothesis (same sampling, same order).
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

struct Winner {
    std::uint8_t status = 3;
    std::uint32_t plane = std::numeric_limits<std::uint32_t>::max();
    double cost = std::numeric_limits<double>::quiet_NaN();
    double second = std::numeric_limits<double>::quiet_NaN();
    double depth = 0.0;
    std::uint32_t support = 0;
};

struct PixelBoth {
    Winner base;
    Winner cand;
    std::vector<double> planeDepths;
    struct PlanePair { double baseCost; std::uint32_t baseSupport; double candCost; std::uint32_t candSupport; };
    std::vector<PlanePair> planes;
    double patchMean = 0.0;
    double patchVariance = 0.0;
    MaskInfo mask;
    bool hasMask = false;
};

PixelBoth selectPixelBoth(const arcmesh::Camera& reference, const arcmesh::SweepImage& referenceImage,
                          const std::vector<arcmesh::SweepSourceView>& sources,
                          const arcmesh::SweepOptions& options, std::uint32_t x, std::uint32_t y,
                          bool computeCandidate)
{
    PixelBoth out;
    const double rhoMin = 1.0 / options.maxDepth;
    const double rhoMax = 1.0 / options.minDepth;
    out.planeDepths.resize(options.planeCount);
    for (std::uint32_t k = 0; k < options.planeCount; ++k) {
        const double fraction =
            static_cast<double>(k) / static_cast<double>(options.planeCount - 1);
        const double rho = rhoMax - (rhoMax - rhoMin) * fraction;
        out.planeDepths[k] = 1.0 / rho;
    }
    const double nan = std::numeric_limits<double>::quiet_NaN();
    out.planes.assign(options.planeCount, {nan, 0, nan, 0});

    arcmesh::ReferencePatch patch = arcmesh::makeReferencePatch(
        reference, referenceImage, options.patchRadius, options.flatVarianceEpsilon, x, y);
    if (patch.border) {
        out.base.status = 0;
        out.cand.status = 0;
        return out;
    }
    if (patch.flat) {
        out.base.status = 1;
        out.cand.status = 1;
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
    double bestCand = std::numeric_limits<double>::infinity();
    double secondCand = std::numeric_limits<double>::infinity();
    std::uint32_t bestBaseIdx = 0, bestBaseSup = 0, bestCandIdx = 0, bestCandSup = 0;
    for (std::uint32_t k = 0; k < options.planeCount; ++k) {
        const arcmesh::HypothesisScore bs =
            arcmesh::scoreDepthHypothesis(reference, patch, sources, options, out.planeDepths[k]);
        out.planes[k].baseCost = bs.support ? bs.cost : nan;
        out.planes[k].baseSupport = bs.support;
        if (bs.support) {
            if (bs.cost < bestBase) {
                secondBase = bestBase; bestBase = bs.cost; bestBaseIdx = k; bestBaseSup = bs.support;
            } else if (bs.cost < secondBase) {
                secondBase = bs.cost;
            }
        }
        if (computeCandidate) {
            const arcmesh::HypothesisScore cs =
                scoreMasked(reference, patch, out.mask, sources, options, out.planeDepths[k]);
            out.planes[k].candCost = cs.support ? cs.cost : nan;
            out.planes[k].candSupport = cs.support;
            if (cs.support) {
                if (cs.cost < bestCand) {
                    secondCand = bestCand; bestCand = cs.cost; bestCandIdx = k; bestCandSup = cs.support;
                } else if (cs.cost < secondCand) {
                    secondCand = cs.cost;
                }
            }
        }
    }
    if (!(bestBaseSup == 0 || bestBaseSup < options.minSupport)) {
        out.base = {2, bestBaseIdx, bestBase, std::isfinite(secondBase) ? secondBase : bestBase,
                    out.planeDepths[bestBaseIdx], bestBaseSup};
    }
    if (computeCandidate && !(bestCandSup == 0 || bestCandSup < options.minSupport)) {
        out.cand = {2, bestCandIdx, bestCand, std::isfinite(secondCand) ? secondCand : bestCand,
                    out.planeDepths[bestCandIdx], bestCandSup};
    }
    return out;
}

struct ViewData {
    std::uint64_t id = 0;
    arcmesh::Camera camera;
    std::vector<float> rgb;
    arcmesh::SweepImage image() const { return {rgb.data(), camera.width, camera.height}; }
};

int traceMode(const char* inPath, const char* outPath)
{
    std::ifstream in(inPath, std::ios::binary);
    if (!in) die(std::string("cannot open input ") + inPath);
    char magic[4] = {};
    in.read(magic, 4);
    if (std::memcmp(magic, "W38P", 4) != 0) die("bad input magic");
    std::uint32_t version = 0;
    readPod(in, version);
    if (version != 1) die("unsupported input version");
    std::uint32_t nViews = 0;
    readPod(in, nViews);
    std::unordered_map<std::uint64_t, ViewData> views;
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
        views[view.id] = std::move(view);
    }
    std::uint32_t nPixels = 0;
    readPod(in, nPixels);

    std::ofstream out(outPath, std::ios::binary);
    if (!out) die(std::string("cannot open output ") + outPath);
    out.write("W38O", 4);
    writePod<std::uint32_t>(out, 1);
    writePod(out, nPixels);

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

        const auto refIt = views.find(refId);
        if (refIt == views.end()) die("unknown reference view in pixel record");
        std::vector<arcmesh::SweepSourceView> sources;
        for (const std::uint64_t sid : srcIds) {
            const auto it = views.find(sid);
            if (it == views.end()) die("unknown source view in pixel record");
            arcmesh::SweepSourceView entry;
            entry.camera = it->second.camera;
            entry.image = it->second.image();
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
        options.occlusionMargin = 0.02;

        const PixelBoth res = selectPixelBoth(refIt->second.camera, refIt->second.image(), sources,
                                              options, x, y, true);
        const double nan = std::numeric_limits<double>::quiet_NaN();
        writePod(out, refId);
        writePod(out, x);
        writePod(out, y);
        writePod(out, res.base.status);
        writePod(out, res.base.plane);
        writePod(out, res.base.cost);
        writePod(out, res.base.second);
        writePod(out, res.base.depth);
        writePod(out, res.base.support);
        writePod(out, res.cand.status);
        writePod(out, res.cand.plane);
        writePod(out, res.cand.cost);
        writePod(out, res.cand.second);
        writePod(out, res.cand.depth);
        writePod(out, res.cand.support);
        writePod(out, res.patchMean);
        writePod(out, res.patchVariance);
        writePod(out, res.hasMask ? res.mask.componentSize : std::uint32_t{0});
        writePod(out, static_cast<std::uint8_t>(res.hasMask && res.mask.fallback ? 1 : 0));
        writePod(out, res.hasMask ? res.mask.componentVariance : 0.0);
        writePod<std::uint32_t>(out, static_cast<std::uint32_t>(res.planes.size()));
        (void)nan;
        for (std::size_t k = 0; k < res.planes.size(); ++k) {
            writePod(out, res.planeDepths[k]);
            writePod(out, res.planes[k].baseCost);
            writePod(out, res.planes[k].baseSupport);
            writePod(out, res.planes[k].candCost);
            writePod(out, res.planes[k].candSupport);
        }
    }
    std::cout << "w38_probe trace: " << nPixels << " pixels, " << nViews << " views\n";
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
    return options;
}

std::size_t baselineParity(const arcmesh::Camera& refCam, const std::vector<float>& refImg,
                           const std::vector<arcmesh::Camera>& srcCams,
                           const std::vector<std::vector<float>>& srcImgs,
                           const arcmesh::SweepOptions& options)
{
    std::vector<arcmesh::SweepSourceView> sources;
    for (std::size_t i = 0; i < srcCams.size(); ++i)
        sources.push_back({srcCams[i], {srcImgs[i].data(), srcCams[i].width, srcCams[i].height}, nullptr});
    const arcmesh::SweepImage refImage{refImg.data(), refCam.width, refCam.height};
    const arcmesh::SweepResult full = arcmesh::sweepPlanes(refCam, refImage, sources, options);
    std::size_t mismatches = 0;
    for (std::uint32_t y = 0; y < refCam.height; ++y) {
        for (std::uint32_t x = 0; x < refCam.width; ++x) {
            const PixelBoth sel = selectPixelBoth(refCam, refImage, sources, options, x, y, false);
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

// Full-mask masked scorer vs native scorer over sampled pixels/depths.
void maskedFullParity(const arcmesh::Camera& refCam, const std::vector<float>& refImg,
                      const std::vector<arcmesh::Camera>& srcCams,
                      const std::vector<std::vector<float>>& srcImgs,
                      const arcmesh::SweepOptions& options, std::size_t& checked, double& maxDiff)
{
    std::vector<arcmesh::SweepSourceView> sources;
    for (std::size_t i = 0; i < srcCams.size(); ++i)
        sources.push_back({srcCams[i], {srcImgs[i].data(), srcCams[i].width, srcCams[i].height}, nullptr});
    const arcmesh::SweepImage refImage{refImg.data(), refCam.width, refCam.height};
    MaskInfo full;
    const double depths[4] = {1.7, 1.9, 2.0, 2.2};
    for (std::uint32_t y = 3; y + 3 < refCam.height; y += 7) {
        for (std::uint32_t x = 3; x + 3 < refCam.width; x += 7) {
            arcmesh::ReferencePatch patch = arcmesh::makeReferencePatch(
                refCam, refImage, options.patchRadius, options.flatVarianceEpsilon, x, y);
            if (patch.border || patch.flat) continue;
            full.effectiveMask.assign(patch.samples.size(), 1);
            full.mean = patch.mean;
            full.variance = patch.variance;
            for (double depth : depths) {
                const auto native = arcmesh::scoreDepthHypothesis(refCam, patch, sources, options, depth);
                const auto masked = scoreMasked(refCam, patch, full, sources, options, depth);
                ++checked;
                if (native.support != masked.support) {
                    maxDiff = std::max(maxDiff, 1e9);
                } else if (native.support) {
                    maxDiff = std::max(maxDiff, std::fabs(native.cost - masked.cost));
                }
            }
        }
    }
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

    {
        const auto refImg = renderPlane(ref, {0, 0, 1}, 2.0);
        const auto imgA = renderPlane(srcA, {0, 0, 1}, 2.0);
        const auto imgB = renderPlane(srcB, {0, 0, 1}, 2.0);
        const std::size_t m = baselineParity(ref, refImg, {srcA}, {imgA}, options);
        report("baseline_vs_sweepPlanes_fronto", m == 0, "mismatches=" + std::to_string(m));
        std::size_t checked = 0;
        double maxDiff = 0.0;
        maskedFullParity(ref, refImg, {srcA, srcB}, {imgA, imgB}, options, checked, maxDiff);
        report("masked_full_vs_native_scorer_fronto",
               checked > 0 && maxDiff <= 1e-12,
               "checked=" + std::to_string(checked) + " maxAbsCostDiff=" + std::to_string(maxDiff));
    }
    {
        const arcmesh::Vec3 n = arcmesh::normalized(arcmesh::Vec3{-0.3, 0.12, 1.0});
        const double d = 1.9;
        const auto refImg = renderPlane(ref, n, d);
        const auto imgA = renderPlane(srcA, n, d);
        const std::size_t m = baselineParity(ref, refImg, {srcA}, {imgA}, options);
        report("baseline_vs_sweepPlanes_slanted", m == 0, "mismatches=" + std::to_string(m));
        std::size_t checked = 0;
        double maxDiff = 0.0;
        maskedFullParity(ref, refImg, {srcA}, {imgA}, options, checked, maxDiff);
        report("masked_full_vs_native_scorer_slanted",
               checked > 0 && maxDiff <= 1e-12,
               "checked=" + std::to_string(checked) + " maxAbsCostDiff=" + std::to_string(maxDiff));
    }
    {
        const std::vector<float> flatRef(static_cast<std::size_t>(ref.width) * ref.height * 3, 0.5f);
        const auto imgA = renderPlane(srcA, {0, 0, 1}, 2.0);
        const std::size_t m = baselineParity(ref, flatRef, {srcA}, {imgA}, options);
        report("baseline_vs_sweepPlanes_flatref", m == 0, "mismatches=" + std::to_string(m));
    }
    // Mask unit checks on a synthetic half/half reference image.
    {
        const std::uint32_t w = 24, h = 24;
        std::vector<float> img(static_cast<std::size_t>(w) * h * 3, 0.0f);
        auto setPx = [&](std::uint32_t x, std::uint32_t y, float r, float g, float b) {
            float* p = img.data() + (static_cast<std::size_t>(y) * w + x) * 3;
            p[0] = r; p[1] = g; p[2] = b;
        };
        for (std::uint32_t y = 0; y < h; ++y) {
            for (std::uint32_t x = 0; x < w; ++x) {
                const float tex = 0.05f * static_cast<float>(std::sin(0.7 * x + 0.3 * y));
                if (x < 12) setPx(x, y, 0.20f + tex, 0.30f + tex, 0.40f + tex);
                else setPx(x, y, 0.85f, 0.80f, 0.75f);
            }
        }
        const arcmesh::SweepImage sim{img.data(), w, h};
        arcmesh::ReferencePatch patch = arcmesh::makeReferencePatch(ref, sim, 2, 1e-8, 11, 12);
        const MaskInfo mi = buildMask(patch, sim);
        auto compAt = [&](std::int32_t dx, std::int32_t dy) {
            return mi.componentMask[static_cast<std::size_t>(dy + 2) * 5 +
                                     static_cast<std::size_t>(dx + 2)] != 0;
        };
        const bool cutOk = compAt(0, 0) && compAt(-1, 0) && compAt(-2, 2) && !compAt(1, 0) &&
                           !compAt(2, -1) && mi.componentSize == 15;
        report("mask_cuts_at_strong_rgb_edge", cutOk,
               "componentSize=" + std::to_string(mi.componentSize));
        // Isolated centre pixel -> tiny component -> fallback.
        setPx(12, 12, 0.0f, 1.0f, 0.0f);
        arcmesh::ReferencePatch patch2 = arcmesh::makeReferencePatch(ref, sim, 2, 1e-8, 12, 12);
        const MaskInfo mi2 = buildMask(patch2, sim);
        report("mask_tiny_component_fallback", mi2.componentSize == 1 && mi2.fallback,
               "componentSize=" + std::to_string(mi2.componentSize));
        // Uniform component -> variance safeguard -> fallback.
        for (std::uint32_t y = 0; y < h; ++y)
            for (std::uint32_t x = 0; x < 12; ++x) setPx(x, y, 0.20f, 0.30f, 0.40f);
        setPx(12, 12, 0.85f, 0.80f, 0.75f);
        arcmesh::ReferencePatch patch3 = arcmesh::makeReferencePatch(ref, sim, 2, 1e-8, 11, 12);
        const MaskInfo mi3 = buildMask(patch3, sim);
        report("mask_flat_component_fallback", mi3.componentSize == 15 && mi3.fallback,
               "componentSize=" + std::to_string(mi3.componentSize) +
                   " componentVariance=" + std::to_string(mi3.componentVariance));
    }
    std::cout << "SELFTEST_RESULT failures=" << failures << "\n";
    return failures == 0 ? 0 : 1;
}

} // namespace

int main(int argc, char** argv)
{
    try {
        if (argc == 2 && std::strcmp(argv[1], "--selftest") == 0) return selftest();
        if (argc == 4 && std::strcmp(argv[1], "--trace") == 0) return traceMode(argv[2], argv[3]);
        std::cerr << "usage: w38_probe --selftest | --trace <in.bin> <out.bin>\n";
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "w38_probe exception: " << e.what() << "\n";
        return 2;
    }
}
