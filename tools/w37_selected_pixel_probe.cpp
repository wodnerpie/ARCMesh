// W37 evaluation-only selected-pixel probe.
//
// Calls the ACTUAL native CPU sweep scoring (arcmesh::makeReferencePatch and
// arcmesh::scoreDepthHypothesis from src/geometry/sweep.cpp). It never
// reimplements photometric scoring; the only replicated logic is the
// winner-selection loop of sweepPlanes (ascending planes, strict <, flat/
// border rejection, minSupport gate, second-best tracking), which the
// --selftest mode verifies pixel-for-pixel against arcmesh::sweepPlanes on
// tiny analytic fixtures.
//
// Modes:
//   w37_probe --selftest
//   w37_probe --trace <input.bin> <output.bin>
//
// Trace binary format (little-endian POD, written by the Python driver):
//   magic "W37P", u32 version=1, u32 nViews
//   per view: u64 id, u32 w, u32 h, u32 model, f64 fx fy cx cy k1 k2 p1 p2 k3,
//             f64 R[9], f64 t[3], float32 w*h*3 linear RGB
//   u32 nPixels
//   per pixel: u64 refId, u32 x, u32 y, u32 nSrc, u64 srcIds[nSrc],
//              f64 minDepth, f64 maxDepth, u32 planeCount, u32 patchRadius,
//              u32 minSupport, f64 flatEps, f64 exactDepthEval (NaN = none)
// Output binary:
//   magic "W37O", u32 version=1, u32 nPixels
//   per pixel: u64 refId, u32 x, u32 y, u8 status (0 border,1 flat,
//     2 winner,3 no-winner), u32 winnerPlane, f64 winnerCost,
//     f64 winnerSecondCost, f64 winnerDepth, u32 winnerSupport,
//     f64 patchMean, f64 patchVariance, u32 planeCount,
//     per plane: f64 depth, f64 cost(NaN if support==0), u32 support, u32 occluded
//     u32 nSrc, per source per plane: f64 cost, u32 support, u32 occluded
//     u8 hasExact, if 1: f64 cost, u32 support, u32 occluded,
//       per source: f64 cost, u32 support, u32 occluded

#include "geometry/sweep.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

[[noreturn]] void die(const std::string& msg)
{
    std::cerr << "w37_probe: " << msg << "\n";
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

struct ViewData {
    std::uint64_t id = 0;
    arcmesh::Camera camera;
    std::vector<float> rgb;
    arcmesh::SweepImage image() const { return {rgb.data(), camera.width, camera.height}; }
};

struct PixelResult {
    std::uint8_t status = 3; // 0 border, 1 flat, 2 winner, 3 no-winner
    std::uint32_t winnerPlane = std::numeric_limits<std::uint32_t>::max();
    double winnerCost = std::numeric_limits<double>::quiet_NaN();
    double winnerSecondCost = std::numeric_limits<double>::quiet_NaN();
    double winnerDepth = 0.0;
    std::uint32_t winnerSupport = 0;
    double patchMean = 0.0;
    double patchVariance = 0.0;
    std::vector<double> planeDepths;
    struct PlaneScore { double cost = std::numeric_limits<double>::quiet_NaN(); std::uint32_t support = 0; std::uint32_t occluded = 0; };
    std::vector<PlaneScore> planes;
    std::vector<std::vector<PlaneScore>> perSource; // [source][plane]
    bool hasExact = false;
    PlaneScore exact;
    std::vector<PlaneScore> exactPerSource;
};

// Selected-pixel replication of sweepPlanes' per-pixel winner selection.
// Photometric scoring itself is the native scoreDepthHypothesis.
PixelResult selectPixel(const arcmesh::Camera& reference, const arcmesh::SweepImage& referenceImage,
                        const std::vector<arcmesh::SweepSourceView>& sources,
                        const arcmesh::SweepOptions& options, std::uint32_t x, std::uint32_t y,
                        bool wantPerSource, bool hasExactDepth, double exactDepth)
{
    PixelResult out;
    const double rhoMin = 1.0 / options.maxDepth;
    const double rhoMax = 1.0 / options.minDepth;
    out.planeDepths.resize(options.planeCount);
    for (std::uint32_t k = 0; k < options.planeCount; ++k) {
        const double fraction =
            static_cast<double>(k) / static_cast<double>(options.planeCount - 1);
        const double rho = rhoMax - (rhoMax - rhoMin) * fraction;
        out.planeDepths[k] = 1.0 / rho;
    }

    arcmesh::ReferencePatch patch = arcmesh::makeReferencePatch(
        reference, referenceImage, options.patchRadius, options.flatVarianceEpsilon, x, y);
    if (patch.border) {
        out.status = 0;
        return out;
    }
    if (patch.flat) {
        if (options.widePatchFallback) {
            const std::uint32_t wideRadius = std::min<std::uint32_t>(
                8, std::max<std::uint32_t>(options.patchRadius * 2, options.patchRadius + 2));
            arcmesh::ReferencePatch wide = arcmesh::makeReferencePatch(
                reference, referenceImage, wideRadius, options.flatVarianceEpsilon, x, y);
            if (!wide.border && !wide.flat) {
                patch = std::move(wide);
            } else {
                out.status = 1;
                out.patchMean = patch.mean;
                out.patchVariance = patch.variance;
                return out;
            }
        } else {
            out.status = 1;
            out.patchMean = patch.mean;
            out.patchVariance = patch.variance;
            return out;
        }
    }
    out.patchMean = patch.mean;
    out.patchVariance = patch.variance;

    out.planes.resize(options.planeCount);
    if (wantPerSource) {
        out.perSource.assign(sources.size(), std::vector<PixelResult::PlaneScore>(options.planeCount));
    }
    double bestCost = std::numeric_limits<double>::infinity();
    double secondCost = std::numeric_limits<double>::infinity();
    std::uint32_t bestIndex = 0;
    std::uint32_t bestSupport = 0;
    for (std::uint32_t k = 0; k < options.planeCount; ++k) {
        const arcmesh::HypothesisScore score =
            arcmesh::scoreDepthHypothesis(reference, patch, sources, options, out.planeDepths[k]);
        out.planes[k] = {score.support ? score.cost : std::numeric_limits<double>::quiet_NaN(),
                         score.support, score.occluded};
        if (wantPerSource) {
            for (std::size_t s = 0; s < sources.size(); ++s) {
                const std::vector<arcmesh::SweepSourceView> single{sources[s]};
                const arcmesh::HypothesisScore ss =
                    arcmesh::scoreDepthHypothesis(reference, patch, single, options, out.planeDepths[k]);
                out.perSource[s][k] = {ss.support ? ss.cost : std::numeric_limits<double>::quiet_NaN(),
                                       ss.support, ss.occluded};
            }
        }
        if (score.support == 0) {
            continue;
        }
        const double meanCost = score.cost;
        if (meanCost < bestCost) {
            secondCost = bestCost;
            bestCost = meanCost;
            bestIndex = k;
            bestSupport = score.support;
        } else if (meanCost < secondCost) {
            secondCost = meanCost;
        }
    }
    if (bestSupport == 0 || bestSupport < options.minSupport) {
        out.status = 3;
        return out;
    }
    out.status = 2;
    out.winnerPlane = bestIndex;
    out.winnerCost = bestCost;
    out.winnerSecondCost = std::isfinite(secondCost) ? secondCost : bestCost;
    out.winnerDepth = out.planeDepths[bestIndex];
    out.winnerSupport = bestSupport;

    if (hasExactDepth && std::isfinite(exactDepth) && exactDepth > 0.0) {
        out.hasExact = true;
        const arcmesh::HypothesisScore es =
            arcmesh::scoreDepthHypothesis(reference, patch, sources, options, exactDepth);
        out.exact = {es.support ? es.cost : std::numeric_limits<double>::quiet_NaN(), es.support, es.occluded};
        if (wantPerSource) {
            for (const auto& source : sources) {
                const std::vector<arcmesh::SweepSourceView> single{source};
                const arcmesh::HypothesisScore ss =
                    arcmesh::scoreDepthHypothesis(reference, patch, single, options, exactDepth);
                out.exactPerSource.push_back({ss.support ? ss.cost : std::numeric_limits<double>::quiet_NaN(),
                                              ss.support, ss.occluded});
            }
        }
    }
    return out;
}

int traceMode(const char* inPath, const char* outPath)
{
    std::ifstream in(inPath, std::ios::binary);
    if (!in) die(std::string("cannot open input ") + inPath);
    char magic[4] = {};
    in.read(magic, 4);
    if (std::memcmp(magic, "W37P", 4) != 0) die("bad input magic");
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
    out.write("W37O", 4);
    writePod<std::uint32_t>(out, 1);
    writePod(out, nPixels);

    for (std::uint32_t pi = 0; pi < nPixels; ++pi) {
        std::uint64_t refId = 0;
        readPod(in, refId);
        std::uint32_t x = 0, y = 0, nSrc = 0;
        readPod(in, x); readPod(in, y); readPod(in, nSrc);
        std::vector<std::uint64_t> srcIds(nSrc);
        for (auto& s : srcIds) readPod(in, s);
        double minD = 0, maxD = 0, flatEps = 0, exactDepth = 0;
        std::uint32_t planeCount = 0, patchRadius = 0, minSupport = 0;
        readPod(in, minD); readPod(in, maxD);
        readPod(in, planeCount); readPod(in, patchRadius); readPod(in, minSupport);
        readPod(in, flatEps); readPod(in, exactDepth);

        const auto refIt = views.find(refId);
        if (refIt == views.end()) die("unknown reference view in pixel record");
        std::vector<arcmesh::SweepSourceView> sources;
        for (const std::uint64_t sid : srcIds) {
            const auto it = views.find(sid);
            if (it == views.end()) die("unknown source view in pixel record");
            arcmesh::SweepSourceView entry;
            entry.camera = it->second.camera;
            entry.image = it->second.image();
            entry.occlusionDepth = nullptr; // production sweepViewDepth passes nullptr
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

        const bool hasExact = !std::isnan(exactDepth);
        const PixelResult res = selectPixel(refIt->second.camera, refIt->second.image(), sources,
                                            options, x, y, true, hasExact, exactDepth);

        writePod(out, refId);
        writePod(out, x);
        writePod(out, y);
        writePod(out, res.status);
        writePod(out, res.winnerPlane);
        writePod(out, res.winnerCost);
        writePod(out, res.winnerSecondCost);
        writePod(out, res.winnerDepth);
        writePod(out, res.winnerSupport);
        writePod(out, res.patchMean);
        writePod(out, res.patchVariance);
        writePod<std::uint32_t>(out, static_cast<std::uint32_t>(res.planes.size()));
        for (const auto& p : res.planes) {
            writePod(out, res.planeDepths[static_cast<std::size_t>(&p - res.planes.data())]);
            writePod(out, p.cost);
            writePod(out, p.support);
            writePod(out, p.occluded);
        }
        writePod<std::uint32_t>(out, static_cast<std::uint32_t>(res.perSource.size()));
        for (const auto& per : res.perSource) {
            for (const auto& p : per) {
                writePod(out, p.cost);
                writePod(out, p.support);
                writePod(out, p.occluded);
            }
        }
        writePod(out, static_cast<std::uint8_t>(res.hasExact ? 1 : 0));
        if (res.hasExact) {
            writePod(out, res.exact.cost);
            writePod(out, res.exact.support);
            writePod(out, res.exact.occluded);
            for (const auto& p : res.exactPerSource) {
                writePod(out, p.cost);
                writePod(out, p.support);
                writePod(out, p.occluded);
            }
        }
    }
    std::cout << "w37_probe trace: " << nPixels << " pixels, " << nViews << " views\n";
    return 0;
}

// ---------------------------------------------------------------------------
// Selftest fixtures (tiny analytic scenes, in-process)
// ---------------------------------------------------------------------------

arcmesh::Camera testCam(std::uint64_t id, double centerX, std::uint32_t w = 160, std::uint32_t h = 120)
{
    arcmesh::Camera camera;
    camera.id = id;
    camera.width = w;
    camera.height = h;
    camera.intrinsics.model = arcmesh::CameraModel::pinhole;
    camera.intrinsics.fx = 130.0;
    camera.intrinsics.fy = 130.0;
    camera.intrinsics.cx = 80.0;
    camera.intrinsics.cy = 60.0;
    camera.worldToCamera.translation = {-centerX, 0.0, 0.0};
    return camera;
}

arcmesh::Vec3 wallpaper(const arcmesh::Vec3& point)
{
    return {0.5 + 0.5 * std::sin(80.0 * point.x + 1.3) * std::sin(0.79 * 80.0 * point.y + 0.7),
            0.5 + 0.5 * std::sin(0.89 * 80.0 * point.x + 2.1) * std::cos(0.74 * 80.0 * point.y + 1.9),
            0.5 + 0.5 * std::cos(0.84 * 80.0 * point.x + 0.3) * std::sin(0.96 * 80.0 * point.y + 2.9)};
}

// Nearest ray/plane render for identity-rotation cameras (testCam).
std::vector<float> renderPlane(const arcmesh::Camera& camera, const arcmesh::Vec3& normal, double d,
                               int mode)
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
            arcmesh::Vec3 color;
            if (mode == 2) { // x-invariant (tie fixture): depends only on world y
                const double v = 0.5 + 0.5 * std::sin(63.0 * point.y + 0.4);
                color = {v, 0.5 + 0.5 * std::sin(41.0 * point.y + 2.0), 0.5 + 0.5 * std::cos(53.0 * point.y + 1.0)};
            } else {
                color = wallpaper(point);
            }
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
    return options;
}

// Returns mismatch count between sweepPlanes and the selected-pixel replication.
std::size_t parityCount(const arcmesh::Camera& refCam, const std::vector<float>& refImg,
                        const std::vector<arcmesh::Camera>& srcCams,
                        const std::vector<std::vector<float>>& srcImgs,
                        const arcmesh::SweepOptions& options, double costTol,
                        std::size_t* tieOrFlatSeen = nullptr)
{
    std::vector<arcmesh::SweepSourceView> sources;
    for (std::size_t i = 0; i < srcCams.size(); ++i)
        sources.push_back({srcCams[i], {srcImgs[i].data(), srcCams[i].width, srcCams[i].height}, nullptr});
    const arcmesh::SweepImage refImage{refImg.data(), refCam.width, refCam.height};
    const arcmesh::SweepResult full = arcmesh::sweepPlanes(refCam, refImage, sources, options);
    std::size_t mismatches = 0;
    for (std::uint32_t y = 0; y < refCam.height; ++y) {
        for (std::uint32_t x = 0; x < refCam.width; ++x) {
            const PixelResult sel = selectPixel(refCam, refImage, sources, options, x, y, false, false, 0.0);
            const arcmesh::SweepPixel& px = full.pixels[static_cast<std::size_t>(y) * refCam.width + x];
            bool ok = true;
            if (px.valid) {
                ok = sel.status == 2 && sel.winnerPlane == px.planeIndex && sel.winnerSupport == px.support &&
                     sel.winnerDepth == px.depth &&
                     std::fabs(sel.winnerCost - px.cost) <= costTol &&
                     std::fabs(sel.winnerSecondCost - px.secondCost) <= costTol;
            } else {
                ok = sel.status != 2;
            }
            if (!ok) ++mismatches;
            if (tieOrFlatSeen != nullptr && sel.status == 2 &&
                std::fabs(sel.winnerSecondCost - sel.winnerCost) <= 1e-12)
                ++*tieOrFlatSeen;
        }
    }
    return mismatches;
}

int selftest()
{
    int failures = 0;
    auto report = [&failures](const char* name, std::size_t mismatches, const std::string& extra) {
        std::cout << "SELFTEST " << name << " mismatches=" << mismatches << " " << extra << "\n";
        if (mismatches != 0) ++failures;
    };
    const arcmesh::SweepOptions options = selfOptions();
    const arcmesh::Camera ref = testCam(1, 0.0);
    const arcmesh::Camera srcA = testCam(2, 0.4);
    const arcmesh::Camera srcB = testCam(3, -0.35);

    // Case A: fronto-parallel plane z=2 (exact plane k=6), correct source order.
    {
        const arcmesh::Vec3 n{0, 0, 1};
        const auto refImg = renderPlane(ref, n, 2.0, 0);
        const auto imgA = renderPlane(srcA, n, 2.0, 0);
        const auto imgB = renderPlane(srcB, n, 2.0, 0);
        std::size_t m = parityCount(ref, refImg, {srcA}, {imgA}, options, 0.0);
        report("fronto_single_source_order", m, "(pixel-exact vs sweepPlanes)");
        // reversed-source-order invariance with two sources (winner plane exact, cost tol)
        std::vector<arcmesh::SweepSourceView> ab{{srcA, {imgA.data(), srcA.width, srcA.height}, nullptr},
                                                 {srcB, {imgB.data(), srcB.width, srcB.height}, nullptr}};
        std::vector<arcmesh::SweepSourceView> ba{ab[1], ab[0]};
        const arcmesh::SweepImage refS{refImg.data(), ref.width, ref.height};
        const auto fullAB = arcmesh::sweepPlanes(ref, refS, ab, options);
        const auto fullBA = arcmesh::sweepPlanes(ref, refS, ba, options);
        std::size_t orderMismatch = 0;
        std::size_t validCount = 0;
        for (std::size_t i = 0; i < fullAB.pixels.size(); ++i) {
            const auto& p = fullAB.pixels[i];
            const auto& q = fullBA.pixels[i];
            if (p.valid) ++validCount;
            if (p.valid != q.valid || (p.valid && (p.planeIndex != q.planeIndex ||
                std::fabs(p.cost - q.cost) > 1e-12 || p.support != q.support)))
                ++orderMismatch;
        }
        report("reversed_source_order", orderMismatch,
               "valid=" + std::to_string(validCount) + " cost_tol=1e-12");
        // exact-truth scoring through the native scorer at z=2 must beat neighbours
        arcmesh::ReferencePatch patch = arcmesh::makeReferencePatch(ref, refS, 2, 1e-8, 80, 60);
        const auto exact = arcmesh::scoreDepthHypothesis(ref, patch, ab, options, 2.0);
        const auto exactNeighbour = arcmesh::scoreDepthHypothesis(ref, patch, ab, options, 1.85);
        const bool exactOk = exact.support == 2 && exact.cost <= 1e-3 &&
                             exact.cost < exactNeighbour.cost;
        std::cout << "SELFTEST exact_truth_z2 support=" << exact.support << " cost=" << exact.cost
                  << (exactOk ? " ok" : " FAIL") << "\n";
        if (!exactOk) ++failures;
    }
    // Case B: slanted plane (camera-z semantics off-axis) + border coverage.
    {
        arcmesh::Vec3 n = arcmesh::normalized(arcmesh::Vec3{-0.3, 0.12, 1.0});
        const double d = 1.9;
        const auto refImg = renderPlane(ref, n, d, 0);
        const auto imgA = renderPlane(srcA, n, d, 0);
        std::size_t m = parityCount(ref, refImg, {srcA}, {imgA}, options, 0.0);
        report("slanted_plane_cameraz_border", m, "(includes border pixels x<2 etc.)");
        // camera-z check at an off-axis interior pixel: analytic z vs sweep depth plane
        std::vector<arcmesh::SweepSourceView> sources{{srcA, {imgA.data(), srcA.width, srcA.height}, nullptr}};
        const arcmesh::SweepImage refS{refImg.data(), ref.width, ref.height};
        const auto full = arcmesh::sweepPlanes(ref, refS, sources, options);
        const std::uint32_t px = 130, py = 25;
        const arcmesh::SweepPixel& sp = full.pixels[static_cast<std::size_t>(py) * ref.width + px];
        const arcmesh::Vec3 dir{(static_cast<double>(px) - ref.intrinsics.cx) / ref.intrinsics.fx,
                                (static_cast<double>(py) - ref.intrinsics.cy) / ref.intrinsics.fy, 1.0};
        const double analyticZ = d / arcmesh::dot(n, dir);
        const double rayLen = analyticZ * arcmesh::norm(dir);
        const double step = full.stats.maxPlaneStep;
        const bool zOk = sp.valid && std::fabs(sp.depth - analyticZ) <= step &&
                         std::fabs(sp.depth - rayLen) > 1.5 * step;
        std::cout << "SELFTEST cameraz_offaxis depth=" << sp.depth << " analytic_z=" << analyticZ
                  << " ray_len=" << rayLen << (zOk ? " ok(cameraz!=raylen)" : " FAIL") << "\n";
        if (!zOk) ++failures;
    }
    // Case C: flat reference (constant images) -> flat rejection parity.
    {
        const std::vector<float> flatRef(static_cast<std::size_t>(ref.width) * ref.height * 3, 0.5f);
        const auto imgA = renderPlane(srcA, {0, 0, 1}, 2.0, 0);
        std::size_t m = parityCount(ref, flatRef, {srcA}, {imgA}, options, 0.0);
        report("flat_reference", m, "");
        const arcmesh::SweepImage refS{flatRef.data(), ref.width, ref.height};
        std::vector<arcmesh::SweepSourceView> sources{{srcA, {imgA.data(), srcA.width, srcA.height}, nullptr}};
        const auto full = arcmesh::sweepPlanes(ref, refS, sources, options);
        std::cout << "SELFTEST flat_reference valid=" << full.stats.validCount
                  << " flat=" << full.stats.flatCount << "\n";
        if (full.stats.validCount != 0) ++failures;
    }
    // Case D: flat source patch -> no support parity.
    {
        const auto refImg = renderPlane(ref, {0, 0, 1}, 2.0, 0);
        const std::vector<float> flatSrc(static_cast<std::size_t>(srcA.width) * srcA.height * 3, 0.25f);
        std::size_t m = parityCount(ref, refImg, {srcA}, {flatSrc}, options, 0.0);
        report("flat_source_no_support", m, "");
    }
    // Case E: no-support (source behind / projections out of image).
    {
        arcmesh::Camera away = testCam(9, 50.0); // centre 50 units away: projections leave the image
        const auto refImg = renderPlane(ref, {0, 0, 1}, 2.0, 0);
        const auto imgAway = renderPlane(away, {0, 0, 1}, 2.0, 0);
        std::size_t m = parityCount(ref, refImg, {away}, {imgAway}, options, 0.0);
        report("no_support_out_of_image_source", m, "");
    }
    // Case F: exact tie across planes (x-invariant texture, x-baseline):
    // every plane scores identically where in bounds; winner must be the
    // first (lowest-depth) achieving plane in both implementations.
    {
        const auto refImg = renderPlane(ref, {0, 0, 1}, 2.0, 2);
        const auto imgA = renderPlane(srcA, {0, 0, 1}, 2.0, 2);
        std::size_t ties = 0;
        std::size_t m = parityCount(ref, refImg, {srcA}, {imgA}, options, 0.0, &ties);
        report("tie_x_invariant_texture", m, "tie_pixels(second==best)=" + std::to_string(ties));
        if (ties == 0) {
            std::cout << "SELFTEST tie fixture produced no ties (fixture invalid)\n";
            ++failures;
        }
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
        std::cerr << "usage: w37_probe --selftest | --trace <in.bin> <out.bin>\n";
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "w37_probe exception: " << e.what() << "\n";
        return 2;
    }
}
