// W41 evaluation-only projective-warp patch scoring probe. Diagnostic only.
//
// Three arms on identical selected pixels:
//   base : actual native arcmesh::scoreDepthHypothesis (src/geometry/sweep.cpp)
//   w38  : masked ZNCC over the frozen W38 centre-connected RGB support
//          (centre-anchored v2), patch translated at the projected centre
//   w41  : the same W38 mask and ZNCC, but every masked reference sample is
//          projected through the hypothesis plane (constant reference
//          camera-z = hypothesis depth) into each source view before
//          sampling -- the ONE change under test. No source-depth estimate
//          and no evaluation-side input participate in any arm.
//
// Reuse: this translation unit includes tools/w38_boundary_sweep_probe.cpp
// (its main renamed by macro) to reuse, unchanged, the frozen W38 mask,
// masked scorer, selection loop and selftest fixtures/helpers. Only the
// W41 scorer/selection/trace below is new. The existing native projective
// scorer arcmesh::scorePlaneHypothesis already warps per-sample through a
// general plane n.X=d; with n=(0,0,1), d=depth it is the unmasked analogue
// of W41, and the selftest asserts exact parity between the full-mask W41
// scorer and scorePlaneHypothesis (occlusion maps are null in every probe
// run, so the centre-only vs per-sample occlusion-test difference between
// the W38-family scorers and scorePlaneHypothesis never triggers; W41
// deliberately keeps the W38 centre-only semantics to isolate the warp).
//
// Negative control (mathematical): with equal intrinsics, parallel optical
// axes and coplanar centres, per-sample projection through a constant-z
// plane is exactly centre-projection-plus-offset, so W41 == W38 == native.
// The selftest asserts this equivalence exactly; the eval fixtures use
// nonparallel orbit cameras where the warp is nonzero (measured in the
// trace header displacement histogram).
//
// Modes:
//   w41_probe --selftest
//   w41_probe --trace <input.bin> <output.bin>
//
// Trace binary input (little-endian POD, written by the Python driver):
//   magic "W41P", u32 version=1, u32 nViews
//   per view: u64 id, u32 w, u32 h, u32 model, f64 fx fy cx cy k1 k2 p1 p2 k3,
//             f64 R[9], f64 t[3], float32 w*h*3 linear RGB
//   u32 nPixels
//   per pixel: u64 refId, u32 x, u32 y, u32 nSrc, u64 srcIds[nSrc],
//              f64 minDepth, f64 maxDepth, u32 planeCount, u32 patchRadius,
//              u32 minSupport, f64 flatEps
// Output binary "W41O" v1:
//   u32 version=1, u32 nPixels,
//   u64 warpCount, u64 warpBins[7] (px: [0,.01) [.01,.05) [.05,.1) [.1,.25)
//     [.25,.5) [.5,1) [1,inf)), u64 warpFailures,
//   f64 warpSumAbs, warpSumSq, warpMaxDisp,
//   f64 baseSeconds, w38Seconds, w41Seconds (accumulated scorer wall time)
//   per pixel: u64 refId, u32 x, u32 y,
//     per arm (base, w38, w41): u8 status, u32 plane, f64 cost, second, depth,
//     u32 support,
//     f64 patchMean, patchVariance, u32 componentSize, u8 usedFallback,
//     f64 componentVariance,
//     u64 warpCountAtWinner, f64 warpMeanAtWinner, warpMaxAtWinner
//   Warp displacement of a sample = warped source UV minus the W38
//   translated UV (centre projection + offset); counted per masked sample
//   whose warp projects validly in-image, over all planes/sources scored.

#define main w38_probe_unused_main
#include "w38_boundary_sweep_probe.cpp"
#undef main

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

// Projected source UV of one reference sample through the hypothesis plane
// (constant reference camera-z = depth). False when the unprojection or the
// source projection is invalid (non-positive source z included).
[[nodiscard]] bool warpSourceUV(const arcmesh::Camera& reference,
                                const arcmesh::Camera& sourceCamera, double refU, double refV,
                                double depth, double& outU, double& outV)
{
    const auto point = arcmesh::unproject(reference, refU, refV, depth);
    if (!point.valid) return false;
    const arcmesh::Vec3 cameraPoint = sourceCamera.worldToCamera.apply(point.world);
    const auto projected = arcmesh::projectCamera(sourceCamera, cameraPoint);
    if (!projected.valid) return false;
    outU = projected.u;
    outV = projected.v;
    return true;
}

struct WarpStats {
    std::uint64_t count = 0;      // samples warped validly in-image
    std::uint64_t failures = 0;   // masked samples whose warp failed/OOB
    std::uint64_t bins[7] = {};   // displacement magnitude histogram (px)
    double sumAbs = 0.0;
    double sumSq = 0.0;
    double maxDisp = 0.0;
};

void recordWarp(WarpStats& stats, double du, double dv)
{
    const double disp = std::sqrt(du * du + dv * dv);
    ++stats.count;
    stats.sumAbs += disp;
    stats.sumSq += disp * disp;
    stats.maxDisp = std::max(stats.maxDisp, disp);
    std::size_t bin = 6;
    if (disp < 0.01) bin = 0;
    else if (disp < 0.05) bin = 1;
    else if (disp < 0.10) bin = 2;
    else if (disp < 0.25) bin = 3;
    else if (disp < 0.50) bin = 4;
    else if (disp < 1.00) bin = 5;
    ++stats.bins[bin];
}

void accumulateWarp(WarpStats& dst, const WarpStats& src)
{
    dst.count += src.count;
    dst.failures += src.failures;
    for (std::size_t i = 0; i < 7; ++i) dst.bins[i] += src.bins[i];
    dst.sumAbs += src.sumAbs;
    dst.sumSq += src.sumSq;
    dst.maxDisp = std::max(dst.maxDisp, src.maxDisp);
}

struct W41Score {
    arcmesh::HypothesisScore score;
    WarpStats warp;
};

// Masked ZNCC identical to scoreMasked (frozen W38), except each masked
// sample is sampled at its own projective warp through the constant-z
// hypothesis plane instead of centre-projection-plus-offset. Centre gating
// (centre in-image + centre occlusion test) is byte-identical to W38. With
// parallel equal-intrinsics coplanar cameras this reduces exactly to W38.
[[nodiscard]] W41Score scoreProjectiveMasked(
    const arcmesh::Camera& reference, const arcmesh::ReferencePatch& patch, const MaskInfo& mask,
    const std::vector<arcmesh::SweepSourceView>& sources, const arcmesh::SweepOptions& options,
    double depth)
{
    W41Score out;
    const auto unprojected =
        arcmesh::unproject(reference, static_cast<double>(patch.x), static_cast<double>(patch.y),
                           depth);
    if (!unprojected.valid) return out;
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
        if (!projected.valid || !arcmesh::inImage(source.camera, projected.u, projected.v))
            continue;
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
                double su = 0.0;
                double sv = 0.0;
                const bool warped = warpSourceUV(
                    reference, source.camera, static_cast<double>(patch.x) + dx,
                    static_cast<double>(patch.y) + dy, depth, su, sv);
                if (!warped || !arcmesh::inImage(source.camera, su, sv)) {
                    ++out.warp.failures;
                    patchOk = false;
                    break;
                }
                recordWarp(out.warp, su - (projected.u + dx), sv - (projected.v + dy));
                double value = 0.0;
                if (!sampleLuminanceLocal(source.image, su, sv, value)) {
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
    if (support == 0) return out;
    out.score.cost = costSum / static_cast<double>(support);
    out.score.support = support;
    out.score.occluded = occluded;
    return out;
}

struct ArmTimers {
    double baseSeconds = 0.0;
    double w38Seconds = 0.0;
    double w41Seconds = 0.0;
};

struct PixelThree41 {
    Winner base;
    Winner w38;
    Winner w41;
    double patchMean = 0.0;
    double patchVariance = 0.0;
    MaskInfo mask;
    bool hasMask = false;
    WarpStats warpTotal;
    WarpStats warpAtW41; // stats restricted to the W41 winner plane
};

[[nodiscard]] PixelThree41 selectPixelThree41(const arcmesh::Camera& reference,
                                              const arcmesh::SweepImage& referenceImage,
                                              const std::vector<arcmesh::SweepSourceView>& sources,
                                              const arcmesh::SweepOptions& options, std::uint32_t x,
                                              std::uint32_t y, bool computeCandidates,
                                              ArmTimers* timers)
{
    PixelThree41 out;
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
        out.w41.status = 0;
        return out;
    }
    if (patch.flat) {
        out.base.status = 1;
        out.w38.status = 1;
        out.w41.status = 1;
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
    double bestW41 = std::numeric_limits<double>::infinity();
    double secondW41 = std::numeric_limits<double>::infinity();
    std::uint32_t bestBaseIdx = 0, bestBaseSup = 0, bestW38Idx = 0, bestW38Sup = 0, bestW41Idx = 0,
                  bestW41Sup = 0;
    std::vector<WarpStats> warpByPlane(options.planeCount);
    for (std::uint32_t k = 0; k < options.planeCount; ++k) {
        const auto t0 = std::chrono::steady_clock::now();
        const arcmesh::HypothesisScore bs =
            arcmesh::scoreDepthHypothesis(reference, patch, sources, options, planeDepths[k]);
        if (timers != nullptr)
            timers->baseSeconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (bs.support) {
            if (bs.cost < bestBase) {
                secondBase = bestBase; bestBase = bs.cost; bestBaseIdx = k; bestBaseSup = bs.support;
            } else if (bs.cost < secondBase) {
                secondBase = bs.cost;
            }
        }
        if (computeCandidates) {
            const auto t1 = std::chrono::steady_clock::now();
            const arcmesh::HypothesisScore cs =
                scoreMasked(reference, patch, out.mask, sources, options, planeDepths[k]);
            if (timers != nullptr)
                timers->w38Seconds +=
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
            if (cs.support) {
                if (cs.cost < bestW38) {
                    secondW38 = bestW38; bestW38 = cs.cost; bestW38Idx = k; bestW38Sup = cs.support;
                } else if (cs.cost < secondW38) {
                    secondW38 = cs.cost;
                }
            }
            const auto t2 = std::chrono::steady_clock::now();
            const W41Score ws = scoreProjectiveMasked(reference, patch, out.mask, sources, options,
                                                      planeDepths[k]);
            if (timers != nullptr)
                timers->w41Seconds +=
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t2).count();
            warpByPlane[k] = ws.warp;
            accumulateWarp(out.warpTotal, ws.warp);
            if (ws.score.support) {
                if (ws.score.cost < bestW41) {
                    secondW41 = bestW41; bestW41 = ws.score.cost; bestW41Idx = k;
                    bestW41Sup = ws.score.support;
                } else if (ws.score.cost < secondW41) {
                    secondW41 = ws.score.cost;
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
    if (computeCandidates && !(bestW41Sup == 0 || bestW41Sup < options.minSupport)) {
        out.w41 = {2, bestW41Idx, bestW41, std::isfinite(secondW41) ? secondW41 : bestW41,
                   planeDepths[bestW41Idx], bestW41Sup};
        out.warpAtW41 = warpByPlane[bestW41Idx];
    }
    return out;
}

int traceMode41(const char* inPath, const char* outPath)
{
    std::ifstream in(inPath, std::ios::binary);
    if (!in) die(std::string("cannot open input ") + inPath);
    char magic[4] = {};
    in.read(magic, 4);
    if (std::memcmp(magic, "W41P", 4) != 0) die("bad input magic");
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

    struct PendingPixel {
        std::uint64_t refId = 0;
        std::uint32_t x = 0;
        std::uint32_t y = 0;
        PixelThree41 result;
    };
    std::vector<PendingPixel> pending;
    pending.reserve(nPixels);
    WarpStats warpAll;
    ArmTimers timers;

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

        const PixelThree41 res = selectPixelThree41(refIt->second.camera, refIt->second.image(),
                                                    sources, options, x, y, true, &timers);
        accumulateWarp(warpAll, res.warpTotal);
        pending.push_back({refId, x, y, res});
    }

    std::ofstream out(outPath, std::ios::binary);
    if (!out) die(std::string("cannot open output ") + outPath);
    out.write("W41O", 4);
    writePod<std::uint32_t>(out, 1);
    writePod(out, nPixels);
    writePod(out, warpAll.count);
    for (std::size_t b = 0; b < 7; ++b) writePod(out, warpAll.bins[b]);
    writePod(out, warpAll.failures);
    writePod(out, warpAll.sumAbs);
    writePod(out, warpAll.sumSq);
    writePod(out, warpAll.maxDisp);
    writePod(out, timers.baseSeconds);
    writePod(out, timers.w38Seconds);
    writePod(out, timers.w41Seconds);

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
        writeWinner(pp.result.w41);
        writePod(out, pp.result.patchMean);
        writePod(out, pp.result.patchVariance);
        writePod(out, pp.result.hasMask ? pp.result.mask.componentSize : std::uint32_t{0});
        writePod(out, static_cast<std::uint8_t>(pp.result.hasMask && pp.result.mask.fallback ? 1 : 0));
        writePod(out, pp.result.hasMask ? pp.result.mask.componentVariance : 0.0);
        const WarpStats& wa = pp.result.warpAtW41;
        writePod(out, wa.count);
        writePod(out, wa.count ? wa.sumAbs / static_cast<double>(wa.count) : 0.0);
        writePod(out, wa.maxDisp);
    }
    out.flush();
    if (!out) die("failed writing trace output");
    std::cout << "w41_probe trace: " << nPixels << " pixels, " << nViews << " views"
              << " warpCount=" << warpAll.count << " warpFailures=" << warpAll.failures
              << " warpMaxDisp=" << warpAll.maxDisp
              << " baseSeconds=" << timers.baseSeconds
              << " w38Seconds=" << timers.w38Seconds
              << " w41Seconds=" << timers.w41Seconds << "\n";
    return 0;
}

// ---------------------------------------------------------------------------
// W41 selftest additions (the reused W38 selftest runs first from main).
// ---------------------------------------------------------------------------

// Look-at orbit camera for selftests: centre given, optical axis toward
// target, camera y roughly world +Y (down), x right-handed completion.
arcmesh::Camera makeOrbitCam(std::uint64_t id, const arcmesh::Vec3& centre,
                             const arcmesh::Vec3& target, std::uint32_t w = 128,
                             std::uint32_t h = 96)
{
    arcmesh::Camera camera;
    camera.id = id;
    camera.width = w;
    camera.height = h;
    camera.intrinsics.model = arcmesh::CameraModel::pinhole;
    camera.intrinsics.fx = 100.0;
    camera.intrinsics.fy = 100.0;
    camera.intrinsics.cx = (static_cast<double>(w) - 1.0) / 2.0;
    camera.intrinsics.cy = (static_cast<double>(h) - 1.0) / 2.0;
    const arcmesh::Vec3 fwd = arcmesh::normalized(target - centre);
    const arcmesh::Vec3 xAxis = arcmesh::normalized(arcmesh::cross(arcmesh::Vec3{0, 1, 0}, fwd));
    const arcmesh::Vec3 yAxis = arcmesh::cross(fwd, xAxis);
    const arcmesh::Mat3 rot{{xAxis.x, xAxis.y, xAxis.z, yAxis.x, yAxis.y, yAxis.z, fwd.x, fwd.y,
                             fwd.z}};
    camera.worldToCamera.rotation = rot;
    camera.worldToCamera.translation = {-arcmesh::dot(xAxis, centre), -arcmesh::dot(yAxis, centre),
                                        -arcmesh::dot(fwd, centre)};
    return camera;
}

// Plane renderer for arbitrary rotation (dir_world = R^T dir_cam).
std::vector<float> renderPlaneGeneral(const arcmesh::Camera& camera, const arcmesh::Vec3& normal,
                                      double d)
{
    std::vector<float> image(static_cast<std::size_t>(camera.width) * camera.height * 3, 0.0f);
    const arcmesh::Vec3 centre = camera.worldToCamera.center();
    const arcmesh::Mat3 rotT = arcmesh::transpose(camera.worldToCamera.rotation);
    for (std::uint32_t y = 0; y < camera.height; ++y) {
        for (std::uint32_t x = 0; x < camera.width; ++x) {
            const arcmesh::Vec3 dirCam{(static_cast<double>(x) - camera.intrinsics.cx) /
                                           camera.intrinsics.fx,
                                       (static_cast<double>(y) - camera.intrinsics.cy) /
                                           camera.intrinsics.fy,
                                       1.0};
            const arcmesh::Vec3 dir = rotT * dirCam;
            const double denom = arcmesh::dot(normal, dir);
            if (std::fabs(denom) < 1e-12) continue;
            const double t = (d - arcmesh::dot(normal, centre)) / denom;
            if (t <= 1e-9) continue;
            const arcmesh::Vec3 point = centre + dir * t;
            const arcmesh::Vec3 color = wallpaper(point);
            float* pixel = image.data() + (static_cast<std::size_t>(y) * camera.width + x) * 3;
            pixel[0] = static_cast<float>(color.x);
            pixel[1] = static_cast<float>(color.y);
            pixel[2] = static_cast<float>(color.z);
        }
    }
    return image;
}

std::size_t baselineParity41(const arcmesh::Camera& refCam, const std::vector<float>& refImg,
                             const arcmesh::Camera& srcCam, const std::vector<float>& srcImg,
                             const arcmesh::SweepOptions& options)
{
    const std::vector<arcmesh::SweepSourceView> sources{
        {srcCam, {srcImg.data(), srcCam.width, srcCam.height}, nullptr}};
    const arcmesh::SweepImage refImage{refImg.data(), refCam.width, refCam.height};
    const arcmesh::SweepResult full = arcmesh::sweepPlanes(refCam, refImage, sources, options);
    std::size_t mismatches = 0;
    for (std::uint32_t y = 0; y < refCam.height; ++y) {
        for (std::uint32_t x = 0; x < refCam.width; ++x) {
            const PixelThree41 sel =
                selectPixelThree41(refCam, refImage, sources, options, x, y, false, nullptr);
            const arcmesh::SweepPixel& px =
                full.pixels[static_cast<std::size_t>(y) * refCam.width + x];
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

int selftestW41Additions()
{
    int failures = 0;
    auto report = [&failures](const char* name, bool ok, const std::string& extra) {
        std::cout << "W41SELFTEST " << name << (ok ? " ok" : " FAIL") << " " << extra << "\n";
        if (!ok) ++failures;
    };
    const arcmesh::SweepOptions options = selfOptions();
    const arcmesh::Camera ref = testCam(1, 0.0);   // identity rotation, centre origin
    const arcmesh::Camera parA = testCam(2, 0.4);  // parallel, coplanar (tz=0)
    const arcmesh::Camera parB = testCam(3, -0.35);
    const arcmesh::Camera orbA = makeOrbitCam(4, {0.53, -0.19, 0.07}, {0, 0, 2.2});
    const arcmesh::Camera orbB = makeOrbitCam(5, {-0.53, 0.15, 0.07}, {0, 0, 2.2});

    // 1) Geometry unit, parallel negative control: warp == translation.
    {
        double maxErr = 0.0;
        const double depths[3] = {1.7, 2.0, 2.3};
        for (double depth : depths) {
            double cu = 0.0, cv = 0.0;
            const bool centreOk = warpSourceUV(ref, parA, 64.0, 48.0, depth, cu, cv);
            if (!centreOk) { maxErr = 1e9; break; }
            for (std::int32_t dy = -2; dy <= 2; ++dy) {
                for (std::int32_t dx = -2; dx <= 2; ++dx) {
                    double su = 0.0, sv = 0.0;
                    const bool ok = warpSourceUV(ref, parA, 64.0 + dx, 48.0 + dy, depth, su, sv);
                    if (!ok) { maxErr = 1e9; continue; }
                    maxErr = std::max(maxErr, std::fabs(su - (cu + dx)));
                    maxErr = std::max(maxErr, std::fabs(sv - (cv + dy)));
                }
            }
        }
        report("warp_parallel_equal_intrinsics_is_exact_translation", maxErr <= 1e-9,
               "maxAbsErrPx=" + std::to_string(maxErr));
    }

    // 2) Geometry unit, nonparallel orbit: centre warp == centre projection,
    //    independent manual recomputation agrees, offsets warp nonzero.
    {
        double maxManualErr = 0.0;
        double sumSq = 0.0;
        double maxDisp = 0.0;
        std::size_t n = 0;
        const double depths[3] = {1.7, 2.0, 2.3};
        for (double depth : depths) {
            double cu = 0.0, cv = 0.0;
            const bool centreOk = warpSourceUV(ref, orbA, 64.0, 48.0, depth, cu, cv);
            if (!centreOk) { maxManualErr = 1e9; break; }
            // Manual centre: reference camera point -> world -> source camera.
            const arcmesh::Vec3 refPt{(64.0 - ref.intrinsics.cx) / ref.intrinsics.fx * depth,
                                      (48.0 - ref.intrinsics.cy) / ref.intrinsics.fy * depth, depth};
            const arcmesh::Vec3 world = ref.worldToCamera.applyInverse(refPt);
            const arcmesh::Vec3 srcPt = orbA.worldToCamera.apply(world);
            const double mu = orbA.intrinsics.fx * srcPt.x / srcPt.z + orbA.intrinsics.cx;
            const double mv = orbA.intrinsics.fy * srcPt.y / srcPt.z + orbA.intrinsics.cy;
            maxManualErr = std::max(maxManualErr, std::fabs(cu - mu));
            maxManualErr = std::max(maxManualErr, std::fabs(cv - mv));
            for (std::int32_t dy = -2; dy <= 2; ++dy) {
                for (std::int32_t dx = -2; dx <= 2; ++dx) {
                    double su = 0.0, sv = 0.0;
                    if (!warpSourceUV(ref, orbA, 64.0 + dx, 48.0 + dy, depth, su, sv)) continue;
                    const double du = su - (cu + dx);
                    const double dv = sv - (cv + dy);
                    sumSq += du * du + dv * dv;
                    maxDisp = std::max(maxDisp, std::sqrt(du * du + dv * dv));
                    ++n;
                }
            }
        }
        const double rms = n ? std::sqrt(sumSq / static_cast<double>(n)) : 0.0;
        report("warp_nonparallel_centre_and_manual_match_offsets_nonzero",
               maxManualErr <= 1e-9 && n > 0 && rms > 0.02 && maxDisp > 0.10,
               "maxManualErr=" + std::to_string(maxManualErr) +
                   " rmsDispPx=" + std::to_string(rms) + " maxDispPx=" + std::to_string(maxDisp) +
                   " n=" + std::to_string(n));
    }

    // 3) Parity, parallel: full-mask W41 == native == scorePlaneHypothesis.
    {
        const auto refImg = renderPlane(ref, {0, 0, 1}, 2.0);
        const auto imgA = renderPlane(parA, {0, 0, 1}, 2.0);
        const auto imgB = renderPlane(parB, {0, 0, 1}, 2.0);
        const std::vector<arcmesh::SweepSourceView> sources{
            {parA, {imgA.data(), parA.width, parA.height}, nullptr},
            {parB, {imgB.data(), parB.width, parB.height}, nullptr}};
        const arcmesh::SweepImage refImage{refImg.data(), ref.width, ref.height};
        MaskInfo full;
        std::size_t checked = 0;
        double maxDiffNative = 0.0;
        double maxDiffPlane = 0.0;
        std::size_t mismatches = 0;
        const double depths[4] = {1.7, 1.9, 2.0, 2.2};
        for (std::uint32_t y = 3; y + 3 < ref.height; y += 7) {
            for (std::uint32_t x = 3; x + 3 < ref.width; x += 7) {
                arcmesh::ReferencePatch patch = arcmesh::makeReferencePatch(
                    ref, refImage, options.patchRadius, options.flatVarianceEpsilon, x, y);
                if (patch.border || patch.flat) continue;
                full.effectiveMask.assign(patch.samples.size(), 1);
                full.mean = patch.mean;
                full.variance = patch.variance;
                for (double depth : depths) {
                    const auto native =
                        arcmesh::scoreDepthHypothesis(ref, patch, sources, options, depth);
                    const auto planeS = arcmesh::scorePlaneHypothesis(
                        ref, patch, sources, options, arcmesh::Vec3{0, 0, 1}, depth, false);
                    const auto w41 = scoreProjectiveMasked(ref, patch, full, sources, options, depth);
                    ++checked;
                    if (w41.score.support != native.support ||
                        w41.score.support != planeS.support) {
                        ++mismatches;
                    } else if (w41.score.support) {
                        maxDiffNative =
                            std::max(maxDiffNative, std::fabs(w41.score.cost - native.cost));
                        maxDiffPlane =
                            std::max(maxDiffPlane, std::fabs(w41.score.cost - planeS.cost));
                    }
                    if (w41.warp.maxDisp > 1e-9) ++mismatches;
                }
            }
        }
        report("w41_fullmask_parallel_eq_native_and_plane_scorer",
               checked > 0 && maxDiffNative <= 1e-12 && maxDiffPlane <= 1e-12 && mismatches == 0,
               "checked=" + std::to_string(checked) +
                   " maxDiffNative=" + std::to_string(maxDiffNative) +
                   " maxDiffPlane=" + std::to_string(maxDiffPlane) +
                   " mismatches=" + std::to_string(mismatches));
    }

    // 4) Parity, nonparallel: full-mask W41 == scorePlaneHypothesis(n=z)
    //    exactly, and W41 != W38 somewhere (warp changes sampled values).
    {
        const auto refImg = renderPlaneGeneral(ref, {0, 0, 1}, 2.0);
        const auto imgA = renderPlaneGeneral(orbA, {0, 0, 1}, 2.0);
        const auto imgB = renderPlaneGeneral(orbB, {0, 0, 1}, 2.0);
        const std::vector<arcmesh::SweepSourceView> sources{
            {orbA, {imgA.data(), orbA.width, orbA.height}, nullptr},
            {orbB, {imgB.data(), orbB.width, orbB.height}, nullptr}};
        const arcmesh::SweepImage refImage{refImg.data(), ref.width, ref.height};
        MaskInfo full;
        std::size_t checked = 0;
        double maxDiffPlane = 0.0;
        double maxDiffW38 = 0.0;
        std::size_t mismatches = 0;
        const double depths[4] = {1.7, 1.9, 2.0, 2.2};
        for (std::uint32_t y = 3; y + 3 < ref.height; y += 7) {
            for (std::uint32_t x = 3; x + 3 < ref.width; x += 7) {
                arcmesh::ReferencePatch patch = arcmesh::makeReferencePatch(
                    ref, refImage, options.patchRadius, options.flatVarianceEpsilon, x, y);
                if (patch.border || patch.flat) continue;
                full.effectiveMask.assign(patch.samples.size(), 1);
                full.mean = patch.mean;
                full.variance = patch.variance;
                for (double depth : depths) {
                    const auto planeS = arcmesh::scorePlaneHypothesis(
                        ref, patch, sources, options, arcmesh::Vec3{0, 0, 1}, depth, false);
                    const auto w41 = scoreProjectiveMasked(ref, patch, full, sources, options, depth);
                    const auto w38 = scoreMasked(ref, patch, full, sources, options, depth);
                    ++checked;
                    if (w41.score.support != planeS.support) {
                        ++mismatches;
                    } else if (w41.score.support) {
                        maxDiffPlane =
                            std::max(maxDiffPlane, std::fabs(w41.score.cost - planeS.cost));
                    }
                    if (w41.score.support && w38.support &&
                        w41.score.support == w38.support) {
                        maxDiffW38 =
                            std::max(maxDiffW38, std::fabs(w41.score.cost - w38.cost));
                    }
                }
            }
        }
        report("w41_fullmask_nonparallel_eq_plane_scorer_and_differs_from_w38",
               checked > 0 && maxDiffPlane <= 1e-12 && mismatches == 0 && maxDiffW38 > 1e-9,
               "checked=" + std::to_string(checked) +
                   " maxDiffPlane=" + std::to_string(maxDiffPlane) +
                   " maxDiffVsW38=" + std::to_string(maxDiffW38) +
                   " mismatches=" + std::to_string(mismatches));
    }

    // 5) Fronto plane at its true depth, nonparallel source: warp aligns the
    //    patch, so W41 cost at the true depth beats W38 translation cost.
    {
        const auto refImg = renderPlaneGeneral(ref, {0, 0, 1}, 2.0);
        const auto imgA = renderPlaneGeneral(orbA, {0, 0, 1}, 2.0);
        const std::vector<arcmesh::SweepSourceView> sources{
            {orbA, {imgA.data(), orbA.width, orbA.height}, nullptr}};
        const arcmesh::SweepImage refImage{refImg.data(), ref.width, ref.height};
        arcmesh::ReferencePatch patch = arcmesh::makeReferencePatch(ref, refImage, 2, 1e-8, 64, 48);
        const MaskInfo mask = buildMask(patch, refImage);
        const auto w38 = scoreMasked(ref, patch, mask, sources, options, 2.0);
        const auto w41 = scoreProjectiveMasked(ref, patch, mask, sources, options, 2.0);
        const bool ok = w38.support == 1 && w41.score.support == 1 &&
                        w41.score.cost < w38.cost && w41.warp.maxDisp > 0.05 &&
                        w41.warp.count == 25;
        report("w41_fronto_true_depth_beats_translation_nonparallel", ok,
               "w38Cost=" + std::to_string(w38.cost) +
                   " w41Cost=" + std::to_string(w41.score.cost) +
                   " warpMaxDisp=" + std::to_string(w41.warp.maxDisp) +
                   " warpCount=" + std::to_string(w41.warp.count));
    }

    // 6) Baseline replication vs sweepPlanes through the W41 selection path.
    {
        const auto refImg = renderPlane(ref, {0, 0, 1}, 2.0);
        const auto imgA = renderPlane(parA, {0, 0, 1}, 2.0);
        const std::size_t m = baselineParity41(ref, refImg, parA, imgA, options);
        report("baseline_vs_sweepPlanes_via_w41_selection", m == 0,
               "mismatches=" + std::to_string(m));
    }

    // 7) Flat negative stays invalid under all three arms.
    {
        const auto refImg = renderPlane(ref, {0, 0, 1}, 2.0);
        const auto imgA = renderPlane(parA, {0, 0, 1}, 2.0);
        const std::vector<arcmesh::SweepSourceView> sources{
            {parA, {imgA.data(), parA.width, parA.height}, nullptr}};
        const std::vector<float> flatRef(static_cast<std::size_t>(ref.width) * ref.height * 3,
                                         0.5f);
        const arcmesh::SweepImage flatImage{flatRef.data(), ref.width, ref.height};
        const PixelThree41 sel =
            selectPixelThree41(ref, flatImage, sources, options, 64, 48, true, nullptr);
        report("w41_flat_negative_invalid",
               sel.w41.status == 1 && sel.w38.status == 1 && sel.base.status == 1,
               "w41Status=" + std::to_string(sel.w41.status));
    }

    std::cout << "W41SELFTEST_RESULT failures=" << failures << "\n";
    return failures;
}

} // namespace

int main(int argc, char** argv)
{
    try {
        if (argc == 2 && std::strcmp(argv[1], "--selftest") == 0) {
            const int reused = selftest(); // W38 selftest: parity/mask checks
            const int added = selftestW41Additions();
            const int total = reused + added;
            std::cout << "SELFTEST_TOTAL failures=" << total << "\n";
            return total == 0 ? 0 : 1;
        }
        if (argc == 4 && std::strcmp(argv[1], "--trace") == 0)
            return traceMode41(argv[2], argv[3]);
        std::cerr << "usage: w41_probe --selftest | --trace <in.bin> <out.bin>\n";
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "w41_probe exception: " << e.what() << "\n";
        return 2;
    }
}
