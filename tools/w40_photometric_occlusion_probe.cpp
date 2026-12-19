// W40 evaluation-only photometrically-corroborated source occlusion probe.
//
// Diagnostic only. Four arms on identical selected pixels:
//   base : actual native arcmesh::scoreDepthHypothesis (src/geometry/sweep.cpp)
//   w38  : masked ZNCC over the frozen W38 centre-connected RGB support
//   w39  : W38 plus per-sample source-side rejection on RGB-derived native
//          sweep source depths alone (closer by the 2% production margin)
//   w40  : W39 rejection corroborated by independent local photometric
//          evidence (the ONE change under test; see below)
//
// W40 drop rule (formulated once, frozen in the W40 preregistration before
// any fixture scoring; no sweep of its constants). For a component sample
// at a hypothesis, let D = depth candidate: the native-sweep estimated
// source depth at the rounded projected source pixel is known and closer
// than the hypothesis source-z by the 2% margin (exactly W39). The sample
// is dropped for that source iff D holds AND photometric evidence holds:
//   * Anchors A = component samples of this source/hypothesis that are NOT
//     depth candidates. Candidates never enter the photometric model, so a
//     sample cannot influence its own expected value: the fit is leave-
//     candidates-out, stronger than leave-one-out.
//   * Least-squares affine map r = a*s + b (reference luminance from source
//     luminance) over A absorbs per-source brightness gain/offset, so the
//     test is invariant to affine brightness changes (selftested).
//   * Model admissible iff |A| >= 5, var_ref(A) >= 1e-4, var_src(A) >= flat
//     epsilon, a > 0, and rms_A <= 0.5*sqrt(var_ref(A)) (the anchors already
//     explain each other at this hypothesis). Otherwise NO sample of this
//     source is dropped at this hypothesis (fail closed).
//   * Evidence for candidate i: |r_i - (a*s_i + b)| > max(4*rms_A, 0.04).
//     The 0.04 floor is derived before eval from the frozen fixture noise
//     (per-channel sigma 0.008 -> luminance sigma ~0.0060 per view ->
//     ~0.0085 for a reference/source residual; 0.04 is ~4.7x that), and the
//     4*rms_A term scales the threshold with the anchors' own misfit at
//     this hypothesis (slant/foreshortening warp error included).
// Anti-circularity: a wrong hypothesis that makes most samples depth
// candidates leaves <5 anchors (or a poor anchor fit), so it cannot earn
// corroborated drops and delete its own residuals; a wrong hypothesis
// whose samples are depth-consistent keeps them all, as in W38. This is
// tested explicitly in the selftest (wrong-hypothesis and false-closer
// scenarios) and on the eval fixtures via the veto/drop counters.
//
// Reuse: this translation unit includes tools/w39_source_occlusion_probe.cpp
// (its main renamed by macro) to reuse, unchanged, the frozen W38 mask,
// masked scorer, W39 scorer, native-sweep source-depth cache and their
// selftest fixtures/helpers. Only the W40 scorer/selection/trace below is
// new. Scoring inputs are RGB and cameras only; no evaluation-side array
// is read anywhere in this program.
//
// Modes:
//   w40_probe --selftest
//   w40_probe --trace <input.bin> <output.bin> <source_dump.bin>
//
// Trace input: identical POD layout to W39P v1 except magic "W40P".
// Output binary "W40O" v1:
//   u32 version=1, u32 nPixels,
//   u64 cacheLookups, cacheHits, cacheMisses, estimatorCalls, validEntries,
//   invalidBorderFlat, invalidNoWinner, oobLookups, f64 estimatorSeconds
//   per pixel: u64 refId, u32 x, u32 y,
//     per arm (base, w38, w39, w40): u8 status, u32 plane, f64 cost, second,
//       depth, u32 support,
//     f64 patchMean, patchVariance, u32 componentSize, u8 usedFallback,
//     f64 componentVariance,
//     W39 counters: u64 examined, dropped, known, lookups, oobLookups,
//       u32 sourcesLost, u64 dropsAtWinner, examinedAtWinner,
//     W40 counters (all planes): u64 examined, depthCandidates, dropped,
//       vetoed, photoTested, noEvidence, known, lookups, oobLookups,
//       u32 sourcesLost,
//     W40 counters at W40 winner / W38 winner / base winner planes:
//       per plane: u64 dropped, vetoed, depthCandidates, examined
// Source dump: identical to W39S v1 except magic "W40S".

#define main w39_probe_unused_main
#include "w39_source_occlusion_probe.cpp"
#undef main

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace {

// Frozen W40 photometric constants (see header; preregistered, not tuned).
constexpr double kPhotoFloorAbs = 0.04;
constexpr double kPhotoSigma = 4.0;
constexpr double kAnchorMaxRmsFraction = 0.5;

struct PhotoModel {
    bool ok = false;
    double a = 0.0;
    double b = 0.0;
    double rms = 0.0;
    double threshold = 0.0;
    std::uint32_t anchors = 0;
    double varRef = 0.0;
    double varSrc = 0.0;
};

// Affine model over anchors only. `ok` implements every admissibility gate.
[[nodiscard]] PhotoModel fitPhotoModel(const std::vector<double>& anchorRef,
                                       const std::vector<double>& anchorSrc,
                                       double flatEpsilon)
{
    PhotoModel model;
    model.anchors = static_cast<std::uint32_t>(anchorRef.size());
    if (anchorRef.size() != anchorSrc.size() || anchorRef.size() < kMinKeptSamples)
        return model;
    const double n = static_cast<double>(anchorRef.size());
    double sumR = 0.0, sumS = 0.0;
    for (std::size_t i = 0; i < anchorRef.size(); ++i) {
        sumR += anchorRef[i];
        sumS += anchorSrc[i];
    }
    const double meanR = sumR / n;
    const double meanS = sumS / n;
    double varR = 0.0, varS = 0.0, cov = 0.0;
    for (std::size_t i = 0; i < anchorRef.size(); ++i) {
        const double dr = anchorRef[i] - meanR;
        const double ds = anchorSrc[i] - meanS;
        varR += dr * dr;
        varS += ds * ds;
        cov += dr * ds;
    }
    varR /= n;
    varS /= n;
    cov /= n;
    model.varRef = varR;
    model.varSrc = varS;
    if (varR < kMinKeptRefVariance || varS < flatEpsilon || !(varS > 0.0)) return model;
    const double a = cov / varS;
    const double b = meanR - a * meanS;
    double sq = 0.0;
    for (std::size_t i = 0; i < anchorRef.size(); ++i) {
        const double d = anchorRef[i] - (a * anchorSrc[i] + b);
        sq += d * d;
    }
    const double rms = std::sqrt(sq / n);
    model.a = a;
    model.b = b;
    model.rms = rms;
    model.threshold = std::max(kPhotoSigma * rms, kPhotoFloorAbs);
    model.ok = a > 0.0 && std::isfinite(a) && std::isfinite(b) &&
               rms <= kAnchorMaxRmsFraction * std::sqrt(varR);
    return model;
}

[[nodiscard]] bool photoEvidence(const PhotoModel& model, double refValue, double srcValue)
{
    if (!model.ok) return false;
    return std::fabs(refValue - (model.a * srcValue + model.b)) > model.threshold;
}

struct W40Counters {
    std::uint64_t examined = 0;
    std::uint64_t depthCandidates = 0;
    std::uint64_t known = 0;
    std::uint64_t lookups = 0;
    std::uint64_t oobLookups = 0;
    std::uint64_t dropped = 0;      // depth candidate + photometric evidence
    std::uint64_t vetoed = 0;       // depth candidate kept by photometric veto/no model
    std::uint64_t photoTested = 0;  // depth candidates with an admissible model
    std::uint64_t noEvidence = 0;   // depth candidates with no admissible model
    std::uint32_t sourcesLost = 0;  // kept < min after >=1 drop (W39 parity)
};

struct W40Score {
    arcmesh::HypothesisScore score;
    W40Counters counters;
};

// W38 masked ZNCC with W40 corroborated per-sample rejection. With an
// unknown-always provider, or when no admissible anchor model exists for a
// source, this reduces exactly to scoreMasked for that source.
[[nodiscard]] W40Score scoreMaskedPhotoOccluded(
    const arcmesh::Camera& reference, const arcmesh::ReferencePatch& patch, const MaskInfo& mask,
    const std::vector<arcmesh::SweepSourceView>& sources, const arcmesh::SweepOptions& options,
    double depth, const SourceDepthProvider& provider)
{
    W40Score out;
    const auto unprojected =
        arcmesh::unproject(reference, static_cast<double>(patch.x), static_cast<double>(patch.y),
                           depth);
    if (!unprojected.valid) return out;
    const std::uint32_t radius = patch.radius;
    const std::size_t patchSize = patch.samples.size();
    std::vector<double> sourcePatch(patchSize, 0.0);
    std::vector<char> kept(patchSize, 0);
    std::vector<char> depthCand(patchSize, 0);
    double costSum = 0.0;
    std::uint32_t support = 0;
    for (const auto& source : sources) {
        const arcmesh::Vec3 cameraPoint = source.camera.worldToCamera.apply(unprojected.world);
        const auto projected = arcmesh::projectCamera(source.camera, cameraPoint);
        if (!projected.valid || !arcmesh::inImage(source.camera, projected.u, projected.v))
            continue;
        std::fill(kept.begin(), kept.end(), 0);
        std::fill(depthCand.begin(), depthCand.end(), 0);
        bool patchOk = true;
        std::uint32_t sampledCount = 0;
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
                    reference, static_cast<double>(patch.x) + dx,
                    static_cast<double>(patch.y) + dy, depth);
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
                const bool cand =
                    isOccludedSample(known, estimatedZ, hypothesisZ, options.occlusionMargin);
                if (cand) ++out.counters.depthCandidates;
                // Photometric evidence needs the sampled source value for
                // candidates too; if it cannot be sampled the source fails
                // closed exactly as in W38 (patchOk=false below).
                double value = 0.0;
                if (!sampleLuminanceLocal(source.image, su, sv, value)) {
                    patchOk = false;
                    break;
                }
                sourcePatch[index] = value;
                depthCand[index] = cand ? 1 : 0;
                ++sampledCount;
            }
        }
        if (!patchOk || sampledCount == 0) continue;

        std::vector<double> anchorRef;
        std::vector<double> anchorSrc;
        for (std::size_t index = 0; index < patchSize; ++index) {
            if (mask.effectiveMask[index] && !depthCand[index]) {
                anchorRef.push_back(patch.samples[index]);
                anchorSrc.push_back(sourcePatch[index]);
            }
        }
        const PhotoModel model =
            fitPhotoModel(anchorRef, anchorSrc, options.flatVarianceEpsilon);

        std::uint32_t keptCount = 0;
        std::uint32_t droppedHere = 0;
        double sourceSum = 0.0;
        for (std::size_t index = 0; index < patchSize; ++index) {
            if (!mask.effectiveMask[index]) continue;
            bool keep = true;
            if (depthCand[index]) {
                if (!model.ok) {
                    ++out.counters.noEvidence;
                    ++out.counters.vetoed;
                } else {
                    ++out.counters.photoTested;
                    if (photoEvidence(model, patch.samples[index], sourcePatch[index])) {
                        keep = false;
                        ++out.counters.dropped;
                        ++droppedHere;
                    } else {
                        ++out.counters.vetoed;
                    }
                }
            }
            if (keep) {
                kept[index] = 1;
                sourceSum += sourcePatch[index];
                ++keptCount;
            }
        }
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

struct PixelFour {
    Winner base;
    Winner w38;
    Winner w39;
    Winner w40;
    double patchMean = 0.0;
    double patchVariance = 0.0;
    MaskInfo mask;
    bool hasMask = false;
    W39Counters c39;
    W40Counters c40;
    std::uint64_t w39DropsAtWinner = 0;
    std::uint64_t w39ExaminedAtWinner = 0;
    // W40 counters at the w40 / w38 / base winner planes (0 when no winner).
    W40Counters c40AtW40 = {};
    W40Counters c40AtW38 = {};
    W40Counters c40AtBase = {};
};

[[nodiscard]] PixelFour selectPixelFour(const arcmesh::Camera& reference,
                                        const arcmesh::SweepImage& referenceImage,
                                        const std::vector<arcmesh::SweepSourceView>& sources,
                                        const arcmesh::SweepOptions& options, std::uint32_t x,
                                        std::uint32_t y, bool computeCandidates,
                                        const SourceDepthProvider& provider)
{
    PixelFour out;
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
        out.w40.status = 0;
        return out;
    }
    if (patch.flat) {
        out.base.status = 1;
        out.w38.status = 1;
        out.w39.status = 1;
        out.w40.status = 1;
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
    double bestW40 = std::numeric_limits<double>::infinity();
    double secondW40 = std::numeric_limits<double>::infinity();
    std::uint32_t bestBaseIdx = 0, bestBaseSup = 0, bestW38Idx = 0, bestW38Sup = 0, bestW39Idx = 0,
                  bestW39Sup = 0, bestW40Idx = 0, bestW40Sup = 0;
    std::vector<W40Counters> w40ByPlane(options.planeCount);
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
            out.c39.examined += ws.counters.examined;
            out.c39.dropped += ws.counters.dropped;
            out.c39.known += ws.counters.known;
            out.c39.lookups += ws.counters.lookups;
            out.c39.oobLookups += ws.counters.oobLookups;
            out.c39.sourcesLost += ws.counters.sourcesLost;
            if (ws.score.support) {
                if (ws.score.cost < bestW39) {
                    secondW39 = bestW39; bestW39 = ws.score.cost; bestW39Idx = k;
                    bestW39Sup = ws.score.support;
                    out.w39DropsAtWinner = ws.counters.dropped;
                    out.w39ExaminedAtWinner = ws.counters.examined;
                } else if (ws.score.cost < secondW39) {
                    secondW39 = ws.score.cost;
                }
            }
            const W40Score os = scoreMaskedPhotoOccluded(reference, patch, out.mask, sources,
                                                         options, planeDepths[k], provider);
            w40ByPlane[k] = os.counters;
            out.c40.examined += os.counters.examined;
            out.c40.depthCandidates += os.counters.depthCandidates;
            out.c40.known += os.counters.known;
            out.c40.lookups += os.counters.lookups;
            out.c40.oobLookups += os.counters.oobLookups;
            out.c40.dropped += os.counters.dropped;
            out.c40.vetoed += os.counters.vetoed;
            out.c40.photoTested += os.counters.photoTested;
            out.c40.noEvidence += os.counters.noEvidence;
            out.c40.sourcesLost += os.counters.sourcesLost;
            if (os.score.support) {
                if (os.score.cost < bestW40) {
                    secondW40 = bestW40; bestW40 = os.score.cost; bestW40Idx = k;
                    bestW40Sup = os.score.support;
                } else if (os.score.cost < secondW40) {
                    secondW40 = os.score.cost;
                }
            }
        }
    }
    if (!(bestBaseSup == 0 || bestBaseSup < options.minSupport)) {
        out.base = {2, bestBaseIdx, bestBase, std::isfinite(secondBase) ? secondBase : bestBase,
                    planeDepths[bestBaseIdx], bestBaseSup};
        if (computeCandidates) out.c40AtBase = w40ByPlane[bestBaseIdx];
    }
    if (computeCandidates && !(bestW38Sup == 0 || bestW38Sup < options.minSupport)) {
        out.w38 = {2, bestW38Idx, bestW38, std::isfinite(secondW38) ? secondW38 : bestW38,
                   planeDepths[bestW38Idx], bestW38Sup};
        out.c40AtW38 = w40ByPlane[bestW38Idx];
    }
    if (computeCandidates && !(bestW39Sup == 0 || bestW39Sup < options.minSupport)) {
        out.w39 = {2, bestW39Idx, bestW39, std::isfinite(secondW39) ? secondW39 : bestW39,
                   planeDepths[bestW39Idx], bestW39Sup};
    }
    if (computeCandidates && !(bestW40Sup == 0 || bestW40Sup < options.minSupport)) {
        out.w40 = {2, bestW40Idx, bestW40, std::isfinite(secondW40) ? secondW40 : bestW40,
                   planeDepths[bestW40Idx], bestW40Sup};
        out.c40AtW40 = w40ByPlane[bestW40Idx];
    }
    return out;
}

int traceMode40(const char* inPath, const char* outPath, const char* sourceDumpPath)
{
    std::ifstream in(inPath, std::ios::binary);
    if (!in) die(std::string("cannot open input ") + inPath);
    char magic[4] = {};
    in.read(magic, 4);
    if (std::memcmp(magic, "W40P", 4) != 0) die("bad input magic");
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

    struct PendingPixel {
        std::uint64_t refId = 0;
        std::uint32_t x = 0;
        std::uint32_t y = 0;
        PixelFour result;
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
        const PixelFour res = selectPixelFour(views[refIt->second].camera,
                                              views[refIt->second].image(), sources, options, x, y,
                                              true, provider);
        pending.push_back({refId, x, y, res});
    }

    std::ofstream out(outPath, std::ios::binary);
    if (!out) die(std::string("cannot open output ") + outPath);
    out.write("W40O", 4);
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
    const auto writeW40At = [&out](const W40Counters& c) {
        writePod(out, c.dropped);
        writePod(out, c.vetoed);
        writePod(out, c.depthCandidates);
        writePod(out, c.examined);
    };
    for (const auto& pp : pending) {
        writePod(out, pp.refId);
        writePod(out, pp.x);
        writePod(out, pp.y);
        writeWinner(pp.result.base);
        writeWinner(pp.result.w38);
        writeWinner(pp.result.w39);
        writeWinner(pp.result.w40);
        writePod(out, pp.result.patchMean);
        writePod(out, pp.result.patchVariance);
        writePod(out, pp.result.hasMask ? pp.result.mask.componentSize : std::uint32_t{0});
        writePod(out, static_cast<std::uint8_t>(pp.result.hasMask && pp.result.mask.fallback ? 1 : 0));
        writePod(out, pp.result.hasMask ? pp.result.mask.componentVariance : 0.0);
        writePod(out, pp.result.c39.examined);
        writePod(out, pp.result.c39.dropped);
        writePod(out, pp.result.c39.known);
        writePod(out, pp.result.c39.lookups);
        writePod(out, pp.result.c39.oobLookups);
        writePod(out, pp.result.c39.sourcesLost);
        writePod(out, pp.result.w39DropsAtWinner);
        writePod(out, pp.result.w39ExaminedAtWinner);
        writePod(out, pp.result.c40.examined);
        writePod(out, pp.result.c40.depthCandidates);
        writePod(out, pp.result.c40.dropped);
        writePod(out, pp.result.c40.vetoed);
        writePod(out, pp.result.c40.photoTested);
        writePod(out, pp.result.c40.noEvidence);
        writePod(out, pp.result.c40.known);
        writePod(out, pp.result.c40.lookups);
        writePod(out, pp.result.c40.oobLookups);
        writePod(out, pp.result.c40.sourcesLost);
        writeW40At(pp.result.c40AtW40);
        writeW40At(pp.result.c40AtW38);
        writeW40At(pp.result.c40AtBase);
    }
    out.flush();
    if (!out) die("failed writing trace output");

    const std::vector<SourceDepthCache::Entry> entries = cache.sortedEntries();
    std::ofstream dump(sourceDumpPath, std::ios::binary);
    if (!dump) die(std::string("cannot open source dump ") + sourceDumpPath);
    dump.write("W40S", 4);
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

    std::cout << "w40_probe trace: " << nPixels << " pixels, " << nViews << " views"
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
// W40 selftest additions (the reused W39 selftest runs first from main).
// ---------------------------------------------------------------------------

int selftestW40Additions()
{
    int failures = 0;
    auto report = [&failures](const char* name, bool ok, const std::string& extra) {
        std::cout << "W40SELFTEST " << name << (ok ? " ok" : " FAIL") << " " << extra << "\n";
        if (!ok) ++failures;
    };
    const arcmesh::SweepOptions options = selfOptions();
    const arcmesh::Camera ref = testCam(1, 0.0);
    const arcmesh::Camera srcA = testCam(2, 0.4);
    const arcmesh::Camera srcB = testCam(3, -0.35);
    const SourceDepthProvider unknownProvider =
        [](std::uint64_t, std::int32_t, std::int32_t, double&) { return false; };

    // 1) Photometric unit: anchors fit identity; matching candidate kept,
    //    mismatching dropped; candidate value cannot change the model.
    {
        const std::vector<double> ar{0.1, 0.3, 0.5, 0.7, 0.9, 0.25};
        const std::vector<double> as{0.1, 0.3, 0.5, 0.7, 0.9, 0.25};
        const PhotoModel m = fitPhotoModel(ar, as, 1e-8);
        const bool keep = !photoEvidence(m, 0.5, 0.5);
        const bool drop = photoEvidence(m, 0.5, 0.95);
        const PhotoModel m2 = fitPhotoModel(ar, as, 1e-8);
        const bool sameModel = m.a == m2.a && m.b == m2.b && m.rms == m2.rms;
        report("photo_unit_match_keep_mismatch_drop_model_stable",
               m.ok && keep && drop && sameModel,
               "a=" + std::to_string(m.a) + " b=" + std::to_string(m.b) +
                   " rms=" + std::to_string(m.rms) +
                   " thr=" + std::to_string(m.threshold));
    }
    // 2) Brightness invariance: affine-changed source values give identical
    //    decisions (gain 0.6, offset +0.2 on the source side).
    {
        const std::vector<double> ar{0.1, 0.3, 0.5, 0.7, 0.9, 0.25};
        std::vector<double> as;
        for (double v : ar) as.push_back(0.6 * v + 0.2);
        const PhotoModel m = fitPhotoModel(ar, as, 1e-8);
        const bool keep = !photoEvidence(m, 0.5, 0.6 * 0.5 + 0.2);
        const bool drop = photoEvidence(m, 0.5, 0.6 * 0.95 + 0.2);
        report("photo_unit_affine_brightness_invariant", m.ok && keep && drop,
               "a=" + std::to_string(m.a) + " b=" + std::to_string(m.b));
    }
    // 3) Anchor gates fail closed: too few anchors, uncorrelated anchors,
    //    negative gain.
    {
        const PhotoModel few = fitPhotoModel({0.1, 0.5, 0.9}, {0.1, 0.5, 0.9}, 1e-8);
        const PhotoModel uncorr =
            fitPhotoModel({0.1, 0.9, 0.2, 0.8, 0.3, 0.7}, {0.7, 0.2, 0.9, 0.1, 0.8, 0.3}, 1e-8);
        const PhotoModel neg =
            fitPhotoModel({0.1, 0.3, 0.5, 0.7, 0.9, 0.25}, {0.9, 0.7, 0.5, 0.3, 0.1, 0.75}, 1e-8);
        report("photo_unit_anchor_gates_fail_closed",
               !few.ok && !uncorr.ok && !neg.ok && !photoEvidence(few, 0.0, 1.0) &&
                   !photoEvidence(uncorr, 0.0, 1.0),
               "fewOk=" + std::to_string(few.ok) + " uncorrOk=" + std::to_string(uncorr.ok) +
                   " negOk=" + std::to_string(neg.ok));
    }

    const auto refImg = renderPlane(ref, {0, 0, 1}, 2.0);
    const auto imgA = renderPlane(srcA, {0, 0, 1}, 2.0);
    const auto imgB = renderPlane(srcB, {0, 0, 1}, 2.0);
    const std::vector<arcmesh::SweepSourceView> sources{
        {srcA, {imgA.data(), srcA.width, srcA.height}, nullptr},
        {srcB, {imgB.data(), srcB.width, srcB.height}, nullptr}};
    const arcmesh::SweepImage refImage{refImg.data(), ref.width, ref.height};
    arcmesh::ReferencePatch patch = arcmesh::makeReferencePatch(ref, refImage, 2, 1e-8, 64, 48);
    const MaskInfo mask = buildMask(patch, refImage);
    const auto centreProj = arcmesh::projectCamera(
        srcA, srcA.worldToCamera.apply(arcmesh::unproject(ref, 64.0, 48.0, 2.0).world));
    const auto centreIx = static_cast<std::int32_t>(std::floor(centreProj.u + 0.5));

    // 4) Unknown depths: W40 == W38 exactly over a grid/depths.
    {
        std::size_t checked = 0;
        std::size_t mismatches = 0;
        double maxDiff = 0.0;
        const double depths[4] = {1.7, 1.9, 2.0, 2.2};
        for (std::uint32_t y = 3; y + 3 < ref.height; y += 7) {
            for (std::uint32_t x = 3; x + 3 < ref.width; x += 7) {
                arcmesh::ReferencePatch p = arcmesh::makeReferencePatch(
                    ref, refImage, options.patchRadius, options.flatVarianceEpsilon, x, y);
                if (p.border || p.flat) continue;
                const MaskInfo mk = buildMask(p, refImage);
                for (double d : depths) {
                    const auto a = scoreMasked(ref, p, mk, sources, options, d);
                    const auto b = scoreMaskedPhotoOccluded(ref, p, mk, sources, options, d,
                                                            unknownProvider);
                    ++checked;
                    if (a.support != b.score.support) {
                        ++mismatches;
                    } else if (a.support) {
                        maxDiff = std::max(maxDiff, std::fabs(a.cost - b.score.cost));
                    }
                    if (b.counters.dropped != 0 || b.counters.depthCandidates != 0) ++mismatches;
                }
            }
        }
        report("w40_unknown_depths_eq_w38_masked",
               checked > 0 && maxDiff <= 1e-12 && mismatches == 0,
               "checked=" + std::to_string(checked) +
                   " maxAbsCostDiff=" + std::to_string(maxDiff) +
                   " mismatches=" + std::to_string(mismatches));
    }

    // 5) False-closer estimator for ALL of source A at the true plane:
    //    W39 drops the whole source; W40 has no anchors and vetoes all.
    {
        const auto allCloserA = [](std::uint64_t viewId, std::int32_t, std::int32_t, double& out) {
            if (viewId == 2) {
                out = 1.0;
                return true;
            }
            return false;
        };
        const auto w38 = scoreMasked(ref, patch, mask, sources, options, 2.0);
        const auto w39 = scoreMaskedSourceOccluded(ref, patch, mask, sources, options, 2.0,
                                                   allCloserA);
        const auto w40 = scoreMaskedPhotoOccluded(ref, patch, mask, sources, options, 2.0,
                                                  allCloserA);
        const bool ok = w38.support == 2 && w39.counters.dropped == 25 &&
                        w40.score.support == 2 && w40.counters.dropped == 0 &&
                        w40.counters.vetoed == 25 && w40.counters.noEvidence == 25 &&
                        std::fabs(w40.score.cost - w38.cost) <= 1e-12;
        report("w40_false_closer_all_vetoed_no_anchors", ok,
               "w39Dropped=" + std::to_string(w39.counters.dropped) +
                   " w40Dropped=" + std::to_string(w40.counters.dropped) +
                   " w40Vetoed=" + std::to_string(w40.counters.vetoed) +
                   " w40Support=" + std::to_string(w40.score.support));
    }

    // 6) True occlusion corroborated: source A left region replaced by a
    //    constant bright occluder; provider reports it closer there. At the
    //    true plane W40 drops some of those samples and improves on W38.
    {
        std::vector<float> occA = imgA;
        for (std::uint32_t yy = 0; yy < srcA.height; ++yy) {
            for (std::int32_t xx = 0; xx <= centreIx; ++xx) {
                float* px = occA.data() + (static_cast<std::size_t>(yy) * srcA.width + xx) * 3;
                px[0] = px[1] = px[2] = 0.95f;
            }
        }
        const std::vector<arcmesh::SweepSourceView> occSources{
            {srcA, {occA.data(), srcA.width, srcA.height}, nullptr},
            {srcB, {imgB.data(), srcB.width, srcB.height}, nullptr}};
        const auto occProvider = [centreIx](std::uint64_t viewId, std::int32_t ix, std::int32_t,
                                            double& out) {
            if (viewId == 2 && ix <= centreIx) {
                out = 1.0;
                return true;
            }
            return false;
        };
        const auto w38 = scoreMasked(ref, patch, mask, occSources, options, 2.0);
        const auto w40 = scoreMaskedPhotoOccluded(ref, patch, mask, occSources, options, 2.0,
                                                  occProvider);
        const bool ok = w40.counters.dropped > 0 && w40.counters.dropped < 25 &&
                        w40.score.support >= 1 && w38.support >= 1 &&
                        w40.score.cost < w38.cost;
        report("w40_true_occlusion_corroborated_drop_improves_cost", ok,
               "dropped=" + std::to_string(w40.counters.dropped) +
                   " vetoed=" + std::to_string(w40.counters.vetoed) +
                   " w38Cost=" + std::to_string(w38.cost) +
                   " w40Cost=" + std::to_string(w40.score.cost));
    }

    // 7) Brightness-changed correct surface: source A gain 0.6 offset +0.2;
    //    false-closer provider on the left half. Raw mismatch is large but
    //    affine anchors predict the samples, so W40 vetoes every drop.
    {
        std::vector<float> gainA(imgA.size());
        for (std::size_t i = 0; i < imgA.size(); ++i) gainA[i] = 0.6f * imgA[i] + 0.2f;
        const std::vector<arcmesh::SweepSourceView> gainSources{
            {srcA, {gainA.data(), srcA.width, srcA.height}, nullptr},
            {srcB, {imgB.data(), srcB.width, srcB.height}, nullptr}};
        const auto leftCloser = [centreIx](std::uint64_t viewId, std::int32_t ix, std::int32_t,
                                           double& out) {
            if (viewId == 2 && ix < centreIx) {
                out = 1.0;
                return true;
            }
            return false;
        };
        const auto w38 = scoreMasked(ref, patch, mask, gainSources, options, 2.0);
        const auto w40 = scoreMaskedPhotoOccluded(ref, patch, mask, gainSources, options, 2.0,
                                                  leftCloser);
        const bool ok = w40.counters.depthCandidates > 0 && w40.counters.dropped == 0 &&
                        w40.counters.vetoed == w40.counters.depthCandidates &&
                        w40.score.support == w38.support &&
                        std::fabs(w40.score.cost - w38.cost) <= 1e-12;
        report("w40_brightness_change_correct_surface_vetoed", ok,
               "candidates=" + std::to_string(w40.counters.depthCandidates) +
                   " dropped=" + std::to_string(w40.counters.dropped) +
                   " vetoed=" + std::to_string(w40.counters.vetoed));
    }

    // 8) Anti-circular wrong hypothesis: at a far wrong plane, a provider
    //    claims the left half of A is closer. W39 deletes them (rewarding
    //    the wrong plane); W40 must delete none (anchors fit poorly or are
    //    too few), so its cost stays the W38 cost at that plane.
    {
        const double wrongDepth = 2.35;
        const auto wrongCentre = arcmesh::projectCamera(
            srcA, srcA.worldToCamera.apply(arcmesh::unproject(ref, 64.0, 48.0, wrongDepth).world));
        const auto wrongCentreIx =
            static_cast<std::int32_t>(std::floor(wrongCentre.u + 0.5));
        const auto leftCloser = [wrongCentreIx](std::uint64_t viewId, std::int32_t ix,
                                                std::int32_t, double& out) {
            if (viewId == 2 && ix < wrongCentreIx) {
                out = 1.0;
                return true;
            }
            return false;
        };
        const auto w38 = scoreMasked(ref, patch, mask, sources, options, wrongDepth);
        const auto w39 = scoreMaskedSourceOccluded(ref, patch, mask, sources, options, wrongDepth,
                                                   leftCloser);
        const auto w40 =
            scoreMaskedPhotoOccluded(ref, patch, mask, sources, options, wrongDepth, leftCloser);
        const bool ok = w39.counters.dropped > 0 && w40.counters.dropped == 0 &&
                        w40.score.support == w38.support &&
                        (!w38.support || std::fabs(w40.score.cost - w38.cost) <= 1e-12);
        report("w40_wrong_hypothesis_cannot_delete_own_residuals", ok,
               "w39Dropped=" + std::to_string(w39.counters.dropped) +
                   " w40Dropped=" + std::to_string(w40.counters.dropped) +
                   " w40Vetoed=" + std::to_string(w40.counters.vetoed) +
                   " w40NoEvidence=" + std::to_string(w40.counters.noEvidence) +
                   " w40PhotoTested=" + std::to_string(w40.counters.photoTested));
    }

    // 9) Real estimator on a single plane: W40 winner == W38 winner on a
    //    grid and nothing is dropped at the true plane (protection binds
    //    wherever the estimator falsely claims closer at the true plane).
    {
        std::vector<ViewData> views(3);
        views[0].id = 1; views[0].camera = ref; views[0].rgb = refImg;
        views[1].id = 2; views[1].camera = srcA; views[1].rgb = imgA;
        views[2].id = 3; views[2].camera = srcB; views[2].rgb = imgB;
        SourceDepthCache cache(&views, {1, 2, 3});
        const SourceDepthProvider provider = [&cache, &options](std::uint64_t viewId,
                                                                 std::int32_t ix, std::int32_t iy,
                                                                 double& out) {
            return cache.lookup(viewId, ix, iy, options, out);
        };
        std::size_t compared = 0;
        std::size_t mismatches = 0;
        std::uint64_t droppedAtTrue = 0;
        std::uint64_t vetoedAtTrue = 0;
        for (std::uint32_t y = 8; y + 8 < ref.height; y += 11) {
            for (std::uint32_t x = 8; x + 8 < ref.width; x += 11) {
                const PixelFour sel = selectPixelFour(ref, refImage, sources, options, x, y, true,
                                                      provider);
                if (sel.w38.status != 2) continue;
                ++compared;
                if (sel.w40.status != 2 || sel.w40.plane != sel.w38.plane) ++mismatches;
                arcmesh::ReferencePatch p = arcmesh::makeReferencePatch(
                    ref, refImage, options.patchRadius, options.flatVarianceEpsilon, x, y);
                const MaskInfo mk = buildMask(p, refImage);
                const auto atTrue =
                    scoreMaskedPhotoOccluded(ref, p, mk, sources, options, 2.0, provider);
                droppedAtTrue += atTrue.counters.dropped;
                vetoedAtTrue += atTrue.counters.vetoed;
            }
        }
        report("w40_single_plane_controls_preserved_with_estimator",
               compared > 0 && mismatches == 0 && droppedAtTrue == 0,
               "compared=" + std::to_string(compared) +
                   " mismatches=" + std::to_string(mismatches) +
                   " droppedAtTruePlane=" + std::to_string(droppedAtTrue) +
                   " vetoedAtTruePlane=" + std::to_string(vetoedAtTrue));
    }

    // 10) Flat negative stays invalid under all four arms.
    {
        const std::vector<float> flatRef(static_cast<std::size_t>(ref.width) * ref.height * 3,
                                         0.5f);
        const arcmesh::SweepImage flatImage{flatRef.data(), ref.width, ref.height};
        const PixelFour sel =
            selectPixelFour(ref, flatImage, sources, options, 64, 48, true, unknownProvider);
        report("w40_flat_negative_invalid",
               sel.w40.status == 1 && sel.w39.status == 1 && sel.w38.status == 1 &&
                   sel.base.status == 1,
               "w40Status=" + std::to_string(sel.w40.status));
    }

    std::cout << "W40SELFTEST_RESULT failures=" << failures << "\n";
    return failures;
}

} // namespace

int main(int argc, char** argv)
{
    try {
        if (argc == 2 && std::strcmp(argv[1], "--selftest") == 0) {
            const int reused = selftest(); // W39 selftest: parity/mock checks
            const int added = selftestW40Additions();
            const int total = reused + added;
            std::cout << "SELFTEST_TOTAL failures=" << total << "\n";
            return total == 0 ? 0 : 1;
        }
        if (argc == 5 && std::strcmp(argv[1], "--trace") == 0)
            return traceMode40(argv[2], argv[3], argv[4]);
        std::cerr << "usage: w40_probe --selftest | --trace <in.bin> <out.bin> <src.bin>\n";
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "w40_probe exception: " << e.what() << "\n";
        return 2;
    }
}
