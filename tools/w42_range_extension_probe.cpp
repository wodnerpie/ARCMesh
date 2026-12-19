// W42 evaluation-only bounded inverse-depth range-extension probe.
//
// Diagnostic only. Three arms on identical selected pixels:
//   base    : actual native arcmesh::scoreDepthHypothesis over the
//             ORIGINAL inverse-depth table (sweepPlanes formula), winner
//             selection replicated exactly;
//   ext     : the SAME fixed native scorer over ONE extended table --
//             original planes preserved bit-identically (same values,
//             same relative order) with a bounded number of added planes
//             on BOTH sides at the original inverse-depth spacing. The
//             added budget is derived in code from the original table
//             geometry only (extPerSideFor);
//   w38ext  : frozen W38 masked ZNCC (paired diagnostic only, reused by
//             inclusion) over the same extended table.
// No evaluation-side value of any kind enters any arm: the probe input
// carries only images, cameras and the original range/plane count.
//
// Tie priority (preregistered): winner selection scans in depth order
// for scoring, but ties are resolved original planes first (in original
// order), then near-added planes closest to the original edge first,
// then far-added planes closest to the original edge first. A strictly
// lower cost always wins regardless of class. Reported ext plane index
// is the position in the depth-ascending extended table.
//
// Reuse: includes tools/w38_boundary_sweep_probe.cpp (main renamed) for
// the frozen mask, masked scorer and selftest fixtures/helpers unchanged.
//
// Modes:
//   w42_probe --selftest
//   w42_probe --trace <input.bin> <output.bin>
//
// Trace binary input (little-endian POD, written by the Python driver):
//   magic "W42P", u32 version=1, u32 nViews
//   per view: u64 id, u32 w, u32 h, u32 model, f64 fx fy cx cy k1 k2 p1 p2 k3,
//             f64 R[9], f64 t[3], float32 w*h*3 linear RGB
//   u32 nPixels
//   per pixel: u64 refId, u32 x, u32 y, u32 nSrc, u64 srcIds[nSrc],
//              f64 minDepth, f64 maxDepth, u32 planeCount, u32 patchRadius,
//              u32 minSupport, f64 flatEps
// Output binary "W42O" v1:
//   u32 version=1, u32 nPixels, u32 extPerSide, u32 extCount,
//   f64 baseSeconds, extSeconds, w38Seconds (accumulated scorer wall time)
//   per pixel: u64 refId, u32 x, u32 y,
//     per arm (base, ext, w38ext): u8 status, u32 plane, f64 cost, second,
//     depth, u32 support,
//     f64 patchMean, patchVariance, u32 componentSize, u8 usedFallback,
//     f64 componentVariance,
//     u32 basePlaneCount, per base plane: f64 depth, f64 cost(NaN if no
//     support), u32 support,
//     u32 extPlaneCount, per ext plane: f64 depth, f64 extCost, u32
//     extSupport, f64 w38Cost, u32 w38Support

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

// Bounded extension budget derived from the original table geometry
// only: ceil(0.25 * (planeCount - 1)) added planes on EACH side, at the
// original inverse-depth step. 0.25 is the single preregistered budget
// fraction (total table 48 -> 72 planes at the frozen settings); it is
// a function of planeCount alone, never of any scene quantity.
[[nodiscard]] std::uint32_t extPerSideFor(std::uint32_t planeCount)
{
    const std::uint32_t intervals = planeCount - 1;
    return (intervals + 3) / 4; // ceil(intervals / 4) == ceil(0.25*intervals)
}

struct PlaneInfo {
    double depth = 0.0;
    std::uint32_t extIndex = 0;      // position in depth-ascending table
    int kind = 1;                    // 0 near-added, 1 original, 2 far-added
    int originalIndex = -1;          // valid iff kind == 1
};

// Original segment computed with the exact sweepPlanes formula/order so
// every original depth value is bit-identical to the baseline table.
// Added planes step inverse depth by the original step from the
// original edges outward. Depth-ascending order overall.
[[nodiscard]] std::vector<PlaneInfo> buildExtendedPlanes(std::uint32_t planeCount, double minDepth,
                                                         double maxDepth)
{
    const double rhoMin = 1.0 / maxDepth;
    const double rhoMax = 1.0 / minDepth;
    const double step = (rhoMax - rhoMin) / static_cast<double>(planeCount - 1);
    const std::uint32_t e = extPerSideFor(planeCount);
    std::vector<PlaneInfo> planes;
    planes.reserve(planeCount + 2 * e);
    for (std::uint32_t j = e; j >= 1; --j) {
        const double rho = rhoMax + static_cast<double>(j) * step;
        if (!(rho > 0.0) || !std::isfinite(rho)) die("extended near inverse depth not positive");
        planes.push_back({1.0 / rho, static_cast<std::uint32_t>(planes.size()), 0, -1});
    }
    for (std::uint32_t k = 0; k < planeCount; ++k) {
        const double fraction = static_cast<double>(k) / static_cast<double>(planeCount - 1);
        const double rho = rhoMax - (rhoMax - rhoMin) * fraction;
        planes.push_back(
            {1.0 / rho, static_cast<std::uint32_t>(planes.size()), 1, static_cast<int>(k)});
    }
    for (std::uint32_t j = 1; j <= e; ++j) {
        const double rho = rhoMin - static_cast<double>(j) * step;
        if (!(rho > 0.0) || !std::isfinite(rho)) die("extended far inverse depth not positive");
        planes.push_back({1.0 / rho, static_cast<std::uint32_t>(planes.size()), 2, -1});
    }
    return planes;
}

// Winner-selection priority order over extended indices: originals in
// original order, then near-added closest-to-original-edge first, then
// far-added closest-to-original-edge first. Strict cost improvement
// only, so an added plane must strictly beat every original to win.
[[nodiscard]] std::vector<std::uint32_t> priorityOrder(const std::vector<PlaneInfo>& planes)
{
    std::vector<std::uint32_t> order;
    order.reserve(planes.size());
    for (const auto& p : planes)
        if (p.kind == 1) order.push_back(p.extIndex);
    for (std::size_t i = planes.size(); i-- > 0;) {
        const PlaneInfo& p = planes[i];
        if (p.kind == 0) order.push_back(p.extIndex); // descending depth
    }
    for (const auto& p : planes)
        if (p.kind == 2) order.push_back(p.extIndex); // ascending depth
    return order;
}

struct ScoredPlane {
    double cost = std::numeric_limits<double>::quiet_NaN();
    std::uint32_t support = 0;
};

[[nodiscard]] Winner pickWinner(const std::vector<PlaneInfo>& planes,
                                const std::vector<ScoredPlane>& scores,
                                const std::vector<std::uint32_t>& order, std::uint32_t minSupport)
{
    Winner out; // status 3 (no winner) unless set below
    double best = std::numeric_limits<double>::infinity();
    std::uint32_t bestIdx = 0;
    std::uint32_t bestSup = 0;
    for (const std::uint32_t idx : order) {
        const ScoredPlane& s = scores[idx];
        if (s.support && s.cost < best) {
            best = s.cost;
            bestIdx = idx;
            bestSup = s.support;
        }
    }
    if (bestIdx == 0 && (scores.empty() || scores[0].support == 0 || best == std::numeric_limits<double>::infinity())) {
        if (!(best < std::numeric_limits<double>::infinity())) return out;
    }
    if (bestSup == 0 || bestSup < minSupport) return out;
    double second = std::numeric_limits<double>::infinity();
    for (std::uint32_t i = 0; i < scores.size(); ++i) {
        if (i != bestIdx && scores[i].support) second = std::min(second, scores[i].cost);
    }
    out.status = 2;
    out.plane = planes[bestIdx].extIndex;
    out.cost = best;
    out.second = std::isfinite(second) ? second : best;
    out.depth = planes[bestIdx].depth;
    out.support = bestSup;
    return out;
}

struct ArmTimers {
    double baseSeconds = 0.0;
    double extSeconds = 0.0;
    double w38Seconds = 0.0;
};

struct Pixel42 {
    Winner base;
    Winner ext;
    Winner w38ext;
    double patchMean = 0.0;
    double patchVariance = 0.0;
    MaskInfo mask;
    bool hasMask = false;
    std::vector<PlaneInfo> planes; // extended, depth-ascending
    std::vector<ScoredPlane> baseScores;   // original order, size planeCount
    std::vector<ScoredPlane> extScores;    // extended order
    std::vector<ScoredPlane> w38Scores;    // extended order (diagnostic)
    std::vector<double> baseDepths;        // original order
};

[[nodiscard]] Pixel42 selectPixel42(const arcmesh::Camera& reference,
                                    const arcmesh::SweepImage& referenceImage,
                                    const std::vector<arcmesh::SweepSourceView>& sources,
                                    const arcmesh::SweepOptions& options, std::uint32_t x,
                                    std::uint32_t y, bool computeW38, ArmTimers* timers)
{
    Pixel42 out;
    out.planes = buildExtendedPlanes(options.planeCount, options.minDepth, options.maxDepth);
    const std::uint32_t e = extPerSideFor(options.planeCount);
    out.baseDepths.reserve(options.planeCount);
    for (const auto& p : out.planes)
        if (p.kind == 1) out.baseDepths.push_back(p.depth);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    (void)nan;

    arcmesh::ReferencePatch patch = arcmesh::makeReferencePatch(
        reference, referenceImage, options.patchRadius, options.flatVarianceEpsilon, x, y);
    if (patch.border || patch.flat) {
        // Fill per-plane score arrays so trace serialization has a fixed
        // shape for every pixel (border/flat included).
        out.baseScores.assign(options.planeCount, {nan, 0});
        out.extScores.assign(out.planes.size(), {nan, 0});
        out.w38Scores.assign(out.planes.size(), {nan, 0});
    }
    if (patch.border) {
        out.base.status = 0;
        out.ext.status = 0;
        out.w38ext.status = 0;
        return out;
    }
    if (patch.flat) {
        out.base.status = 1;
        out.ext.status = 1;
        out.w38ext.status = 1;
        out.patchMean = patch.mean;
        out.patchVariance = patch.variance;
        return out;
    }
    out.patchMean = patch.mean;
    out.patchVariance = patch.variance;
    out.mask = buildMask(patch, referenceImage);
    out.hasMask = true;

    // Base arm: original table, native winner update (bit-exact replica).
    out.baseScores.assign(options.planeCount, {});
    double bestBase = std::numeric_limits<double>::infinity();
    double secondBase = std::numeric_limits<double>::infinity();
    std::uint32_t bestBaseIdx = 0;
    std::uint32_t bestBaseSup = 0;
    for (std::uint32_t k = 0; k < options.planeCount; ++k) {
        const auto t0 = std::chrono::steady_clock::now();
        const arcmesh::HypothesisScore bs =
            arcmesh::scoreDepthHypothesis(reference, patch, sources, options, out.baseDepths[k]);
        if (timers != nullptr)
            timers->baseSeconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        out.baseScores[k] = {bs.support ? bs.cost : nan, bs.support};
        if (bs.support) {
            if (bs.cost < bestBase) {
                secondBase = bestBase; bestBase = bs.cost; bestBaseIdx = k; bestBaseSup = bs.support;
            } else if (bs.cost < secondBase) {
                secondBase = bs.cost;
            }
        }
    }
    if (!(bestBaseSup == 0 || bestBaseSup < options.minSupport)) {
        out.base = {2, bestBaseIdx, bestBase, std::isfinite(secondBase) ? secondBase : bestBase,
                    out.baseDepths[bestBaseIdx], bestBaseSup};
    }

    // Extended arm: same native scorer at every extended depth.
    out.extScores.assign(out.planes.size(), {});
    for (const auto& p : out.planes) {
        const auto t0 = std::chrono::steady_clock::now();
        const arcmesh::HypothesisScore es =
            arcmesh::scoreDepthHypothesis(reference, patch, sources, options, p.depth);
        if (timers != nullptr)
            timers->extSeconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        out.extScores[p.extIndex] = {es.support ? es.cost : nan, es.support};
    }
    const std::vector<std::uint32_t> order = priorityOrder(out.planes);
    out.ext = pickWinner(out.planes, out.extScores, order, options.minSupport);

    // Paired diagnostic: frozen W38 masked scorer over the same table.
    if (computeW38) {
        out.w38Scores.assign(out.planes.size(), {});
        for (const auto& p : out.planes) {
            const auto t0 = std::chrono::steady_clock::now();
            const arcmesh::HypothesisScore cs =
                scoreMasked(reference, patch, out.mask, sources, options, p.depth);
            if (timers != nullptr)
                timers->w38Seconds +=
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            out.w38Scores[p.extIndex] = {cs.support ? cs.cost : nan, cs.support};
        }
        out.w38ext = pickWinner(out.planes, out.w38Scores, order, options.minSupport);
    }
    (void)e;
    return out;
}

int traceMode42(const char* inPath, const char* outPath)
{
    std::ifstream in(inPath, std::ios::binary);
    if (!in) die(std::string("cannot open input ") + inPath);
    char magic[4] = {};
    in.read(magic, 4);
    if (std::memcmp(magic, "W42P", 4) != 0) die("bad input magic");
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
        Pixel42 result;
    };
    std::vector<PendingPixel> pending;
    pending.reserve(nPixels);
    ArmTimers timers;
    std::uint32_t extPerSide = 0;
    std::uint32_t extCount = 0;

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

        const Pixel42 res = selectPixel42(refIt->second.camera, refIt->second.image(), sources,
                                          options, x, y, true, &timers);
        extPerSide = extPerSideFor(planeCount);
        extCount = static_cast<std::uint32_t>(res.planes.size());
        pending.push_back({refId, x, y, res});
    }

    std::ofstream out(outPath, std::ios::binary);
    if (!out) die(std::string("cannot open output ") + outPath);
    out.write("W42O", 4);
    writePod<std::uint32_t>(out, 1);
    writePod(out, nPixels);
    writePod(out, extPerSide);
    writePod(out, extCount);
    writePod(out, timers.baseSeconds);
    writePod(out, timers.extSeconds);
    writePod(out, timers.w38Seconds);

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
        writeWinner(pp.result.ext);
        writeWinner(pp.result.w38ext);
        writePod(out, pp.result.patchMean);
        writePod(out, pp.result.patchVariance);
        writePod(out, pp.result.hasMask ? pp.result.mask.componentSize : std::uint32_t{0});
        writePod(out, static_cast<std::uint8_t>(pp.result.hasMask && pp.result.mask.fallback ? 1 : 0));
        writePod(out, pp.result.hasMask ? pp.result.mask.componentVariance : 0.0);
        writePod<std::uint32_t>(out, static_cast<std::uint32_t>(pp.result.baseDepths.size()));
        for (std::size_t k = 0; k < pp.result.baseScores.size(); ++k) {
            writePod(out, pp.result.baseDepths[k]);
            writePod(out, pp.result.baseScores[k].cost);
            writePod(out, pp.result.baseScores[k].support);
        }
        writePod<std::uint32_t>(out, static_cast<std::uint32_t>(pp.result.planes.size()));
        for (const auto& p : pp.result.planes) {
            writePod(out, p.depth);
            writePod(out, pp.result.extScores[p.extIndex].cost);
            writePod(out, pp.result.extScores[p.extIndex].support);
            if (!pp.result.w38Scores.empty()) {
                writePod(out, pp.result.w38Scores[p.extIndex].cost);
                writePod(out, pp.result.w38Scores[p.extIndex].support);
            } else {
                writePod(out, std::numeric_limits<double>::quiet_NaN());
                writePod<std::uint32_t>(out, 0);
            }
        }
    }
    out.flush();
    if (!out) die("failed writing trace output");
    std::cout << "w42_probe trace: " << nPixels << " pixels, " << nViews << " views"
              << " extPerSide=" << extPerSide << " extCount=" << extCount
              << " baseSeconds=" << timers.baseSeconds
              << " extSeconds=" << timers.extSeconds
              << " w38Seconds=" << timers.w38Seconds << "\n";
    return 0;
}

// ---------------------------------------------------------------------------
// W42 selftest additions (reused W38 selftest runs first from main).
// ---------------------------------------------------------------------------

std::size_t baselineParity42(const arcmesh::Camera& refCam, const std::vector<float>& refImg,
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
            const Pixel42 sel =
                selectPixel42(refCam, refImage, sources, options, x, y, false, nullptr);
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

int selftestW42Additions()
{
    int failures = 0;
    auto report = [&failures](const char* name, bool ok, const std::string& extra) {
        std::cout << "W42SELFTEST " << name << (ok ? " ok" : " FAIL") << " " << extra << "\n";
        if (!ok) ++failures;
    };
    const arcmesh::SweepOptions options = selfOptions(); // 11 planes, 1.6..2.4
    const arcmesh::Camera ref = testCam(1, 0.0);
    const arcmesh::Camera parA = testCam(2, 0.4);

    // 1) Table geometry at frozen settings: 48 -> 72, E=12, ascending,
    //    original segment bit-identical to the native formula.
    {
        const auto planes = buildExtendedPlanes(48, 1.55, 2.90);
        const std::uint32_t e = extPerSideFor(48);
        bool ok = e == 12 && planes.size() == 72;
        for (std::size_t i = 1; i < planes.size() && ok; ++i)
            ok = planes[i].depth > planes[i - 1].depth;
        const double rhoMin = 1.0 / 2.90;
        const double rhoMax = 1.0 / 1.55;
        for (std::uint32_t k = 0; k < 48 && ok; ++k) {
            const double fraction = static_cast<double>(k) / 47.0;
            const double expected = 1.0 / (rhoMax - (rhoMax - rhoMin) * fraction);
            const PlaneInfo& p = planes[e + k];
            ok = p.kind == 1 && p.originalIndex == static_cast<int>(k) && p.depth == expected;
        }
        const double step = (rhoMax - rhoMin) / 47.0;
        const double expectedNearRho = rhoMax + 12.0 * step;
        const double expectedFarRho = rhoMin - 12.0 * step;
        ok = ok && planes.front().kind == 0 && planes.back().kind == 2 &&
             std::fabs(1.0 / planes.front().depth - expectedNearRho) <= 1e-12 &&
             std::fabs(1.0 / planes.back().depth - expectedFarRho) <= 1e-12;
        report("table_48_to_72_original_segment_bit_identical", ok,
               "extPerSide=" + std::to_string(e) + " total=" + std::to_string(planes.size()) +
                   " extMinDepth=" + std::to_string(planes.front().depth) +
                   " extMaxDepth=" + std::to_string(planes.back().depth));
    }

    // 2) Original segment equals sweepPlanes planeDepths (11-plane options).
    {
        const auto refImg = renderPlane(ref, {0, 0, 1}, 2.0);
        const auto imgA = renderPlane(parA, {0, 0, 1}, 2.0);
        const std::vector<arcmesh::SweepSourceView> sources{
            {parA, {imgA.data(), parA.width, parA.height}, nullptr}};
        const arcmesh::SweepImage refImage{refImg.data(), ref.width, ref.height};
        const arcmesh::SweepResult full = arcmesh::sweepPlanes(ref, refImage, sources, options);
        const auto planes = buildExtendedPlanes(options.planeCount, options.minDepth,
                                                options.maxDepth);
        const std::uint32_t e = extPerSideFor(options.planeCount);
        bool ok = e == 3 && planes.size() == 17 && full.planeDepths.size() == 11;
        for (std::uint32_t k = 0; k < 11 && ok; ++k)
            ok = planes[e + k].depth == full.planeDepths[k];
        report("table_original_segment_eq_sweepPlanes_depths", ok,
               "extPerSide=" + std::to_string(e));
    }

    // 3) Picker tie priority with fabricated scores (pure unit).
    {
        const auto planes = buildExtendedPlanes(11, 1.6, 2.4);
        const auto order = priorityOrder(planes);
        auto pick = [&](const std::vector<ScoredPlane>& s) {
            return pickWinner(planes, s, order, 1);
        };
        std::vector<ScoredPlane> all(planes.size(), {1.0, 1});
        const Winner tieAll = pick(all);
        std::vector<ScoredPlane> nearWin = all;
        nearWin[0].cost = 0.9;
        const Winner nearStrict = pick(nearWin);
        std::vector<ScoredPlane> origWin = all;
        origWin[3].cost = 0.5; // first original strictly below near-added
        nearWin[0].cost = 0.9;
        origWin[0].cost = 0.9;
        const Winner origStrict = pick(origWin);
        std::vector<ScoredPlane> farWin = all;
        farWin.back().cost = 0.1;
        const Winner farStrict = pick(farWin);
        std::vector<ScoredPlane> none = all;
        for (auto& s : none) s.support = 0;
        const Winner noSupport = pick(none);
        const bool ok = tieAll.status == 2 && tieAll.plane == 3 && nearStrict.plane == 0 &&
                        origStrict.plane == 3 && farStrict.plane == planes.size() - 1 &&
                        noSupport.status != 2;
        report("picker_tie_priority_original_first_strict_wins", ok,
               "tiePlane=" + std::to_string(tieAll.plane) +
                   " nearStrictPlane=" + std::to_string(nearStrict.plane) +
                   " origStrictPlane=" + std::to_string(origStrict.plane) +
                   " farStrictPlane=" + std::to_string(farStrict.plane));
    }

    // 4) Baseline parity via W42 selection, fronto (parities counted).
    {
        const auto refImg = renderPlane(ref, {0, 0, 1}, 2.0);
        const auto imgA = renderPlane(parA, {0, 0, 1}, 2.0);
        const std::size_t m = baselineParity42(ref, refImg, parA, imgA, options);
        report("baseline_vs_sweepPlanes_via_w42_selection_fronto", m == 0,
               "mismatches=" + std::to_string(m));
    }

    // 5) Baseline parity, slanted + flat reference.
    {
        const arcmesh::Vec3 n = arcmesh::normalized(arcmesh::Vec3{-0.3, 0.12, 1.0});
        const auto refImg = renderPlane(ref, n, 1.9);
        const auto imgA = renderPlane(parA, n, 1.9);
        const std::size_t m1 = baselineParity42(ref, refImg, parA, imgA, options);
        const std::vector<float> flatRef(static_cast<std::size_t>(ref.width) * ref.height * 3, 0.5f);
        const std::size_t m2 = baselineParity42(ref, flatRef, parA, imgA, options);
        report("baseline_vs_sweepPlanes_via_w42_selection_slanted_flat",
               m1 == 0 && m2 == 0,
               "slantedMismatches=" + std::to_string(m1) +
                   " flatMismatches=" + std::to_string(m2));
    }

    // 6) Bit-identical original per-plane scores/winner on a fronto
    //    fixture: base plane k vs ext plane E+k (exact equality), and
    //    ext winner stays on the base plane (added planes do not win).
    {
        const auto refImg = renderPlane(ref, {0, 0, 1}, 2.0);
        const auto imgA = renderPlane(parA, {0, 0, 1}, 2.0);
        const std::vector<arcmesh::SweepSourceView> sources{
            {parA, {imgA.data(), parA.width, parA.height}, nullptr}};
        const arcmesh::SweepImage refImage{refImg.data(), ref.width, ref.height};
        const std::uint32_t e = extPerSideFor(options.planeCount);
        std::size_t mismatches = 0;
        std::size_t checked = 0;
        std::size_t winnerDiffs = 0;
        for (std::uint32_t y = 3; y + 3 < ref.height; y += 5) {
            for (std::uint32_t x = 3; x + 3 < ref.width; x += 5) {
                const Pixel42 sel = selectPixel42(ref, refImage, sources, options, x, y, false, nullptr);
                if (sel.base.status != 2) continue;
                ++checked;
                for (std::uint32_t k = 0; k < options.planeCount; ++k) {
                    const ScoredPlane& b = sel.baseScores[k];
                    const ScoredPlane& t = sel.extScores[e + k];
                    bool planeOk = b.support == t.support && sel.baseDepths[k] == sel.planes[e + k].depth;
                    if (b.support) planeOk = planeOk && b.cost == t.cost;
                    if (!planeOk) ++mismatches;
                }
                if (sel.ext.status != 2 || sel.ext.plane != e + sel.base.plane) ++winnerDiffs;
            }
        }
        report("original_perplane_scores_bit_identical_and_ext_winner_unchanged_fronto",
               checked > 0 && mismatches == 0 && winnerDiffs == 0,
               "checkedPixels=" + std::to_string(checked) +
                   " planeMismatches=" + std::to_string(mismatches) +
                   " winnerDiffs=" + std::to_string(winnerDiffs));
    }

    // 7) Analytic recovery at added planes: fronto planes rendered at
    //    the nearest-added and farthest-added depths (11-plane options)
    //    must win at the centre pixel under the extended arm.
    {
        const auto planes = buildExtendedPlanes(options.planeCount, options.minDepth,
                                                options.maxDepth);
        const double nearDepth = planes.front().depth;
        const double farDepth = planes.back().depth;
        const std::uint32_t e = extPerSideFor(options.planeCount);
        auto centreWinner = [&](double d, std::uint32_t& extPlane, std::uint32_t& basePlane,
                                std::uint32_t& extStatus, std::uint32_t& baseStatus) {
            const auto refImg = renderPlane(ref, {0, 0, 1}, d);
            const auto imgA = renderPlane(parA, {0, 0, 1}, d);
            const std::vector<arcmesh::SweepSourceView> sources{
                {parA, {imgA.data(), parA.width, parA.height}, nullptr}};
            const arcmesh::SweepImage refImage{refImg.data(), ref.width, ref.height};
            const Pixel42 sel = selectPixel42(ref, refImage, sources, options, 64, 48, false, nullptr);
            extPlane = sel.ext.plane;
            basePlane = sel.base.plane;
            extStatus = sel.ext.status;
            baseStatus = sel.base.status;
        };
        std::uint32_t ep = 0, bp = 0, es = 0, bs = 0;
        centreWinner(nearDepth, ep, bp, es, bs);
        const bool nearOk = es == 2 && ep == 0 && bs == 2;
        const std::string nearDetail = "nearEp=" + std::to_string(ep) + " nearBp=" + std::to_string(bp) +
                                       " nearEs=" + std::to_string(es) + " nearBs=" + std::to_string(bs);
        centreWinner(farDepth, ep, bp, es, bs);
        const bool farOk = es == 2 && ep == planes.size() - 1 && bs == 2;
        const std::string farDetail = " farEp=" + std::to_string(ep) + " farBp=" + std::to_string(bp) +
                                      " farEs=" + std::to_string(es) + " farBs=" + std::to_string(bs);
        centreWinner(2.0, ep, bp, es, bs);
        const bool midOk = es == 2 && ep >= e && ep < e + options.planeCount;
        report("ext_arm_recovers_added_near_and_far_plane_depths_centre",
               nearOk && farOk && midOk,
               "nearDepth=" + std::to_string(nearDepth) + " farDepth=" + std::to_string(farDepth) +
                   " nearOk=" + std::to_string(nearOk) + " farOk=" + std::to_string(farOk) +
                   " midOk=" + std::to_string(midOk) + " " + nearDetail + farDetail);
    }

    // 8) Flat reference stays invalid under all arms.
    {
        const auto imgA = renderPlane(parA, {0, 0, 1}, 2.0);
        const std::vector<arcmesh::SweepSourceView> sources{
            {parA, {imgA.data(), parA.width, parA.height}, nullptr}};
        const std::vector<float> flatRef(static_cast<std::size_t>(ref.width) * ref.height * 3, 0.5f);
        const arcmesh::SweepImage flatImage{flatRef.data(), ref.width, ref.height};
        const Pixel42 sel = selectPixel42(ref, flatImage, sources, options, 64, 48, true, nullptr);
        report("w42_flat_negative_invalid_all_arms",
               sel.base.status == 1 && sel.ext.status == 1 && sel.w38ext.status == 1,
               "extStatus=" + std::to_string(sel.ext.status));
    }

    std::cout << "W42SELFTEST_RESULT failures=" << failures << "\n";
    return failures;
}

} // namespace

int main(int argc, char** argv)
{
    try {
        if (argc == 2 && std::strcmp(argv[1], "--selftest") == 0) {
            const int reused = selftest(); // W38 selftest: parity/mask checks
            const int added = selftestW42Additions();
            const int total = reused + added;
            std::cout << "SELFTEST_TOTAL failures=" << total << "\n";
            return total == 0 ? 0 : 1;
        }
        if (argc == 4 && std::strcmp(argv[1], "--trace") == 0)
            return traceMode42(argv[2], argv[3]);
        std::cerr << "usage: w42_probe --selftest | --trace <in.bin> <out.bin>\n";
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "w42_probe exception: " << e.what() << "\n";
        return 2;
    }
}
