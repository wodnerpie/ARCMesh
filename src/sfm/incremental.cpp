#include "sfm/incremental.h"

#include "geometry/se3.h"
#include "sfm/linalg.h"
#include "sfm/refit_accept.h"
#include "sfm/verify_opencv.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iomanip>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace arcmesh::sfm {
namespace {

using Clock = std::chrono::steady_clock;

[[nodiscard]] double secondsSince(Clock::time_point start)
{
    return std::chrono::duration<double>(Clock::now() - start).count();
}

// RAII whole-driver wall anchor: on every exit path (including exceptions) records
// driverSeconds and the residual otherSeconds = driverSeconds - accounted buckets
// (matching + shared verification + candidate totals + final + post), clamped at 0.
// The app layer merges these fields across an auto-policy retry by summation.
struct DriverRunTimer {
    Clock::time_point start = Clock::now();
    AlignReport* report = nullptr;
    ~DriverRunTimer()
    {
        if (report == nullptr) {
            return;
        }
        report->driverSeconds = secondsSince(start);
        const double accounted = report->matchingSeconds + report->sharedVerificationSeconds +
                                 report->candidateSecondsTotal + report->finalRefinementSeconds +
                                 report->postCandidateSeconds;
        report->otherSeconds = std::max(0.0, report->driverSeconds - accounted);
    }
};

[[nodiscard]] double relativeRotationDegrees(const Mat3& first, const Mat3& second)
{
    const double cosine = (first.at(0, 0) * second.at(0, 0) + first.at(0, 1) * second.at(0, 1) +
                           first.at(0, 2) * second.at(0, 2) + first.at(1, 0) * second.at(1, 0) +
                           first.at(1, 1) * second.at(1, 1) + first.at(1, 2) * second.at(1, 2) +
                           first.at(2, 0) * second.at(2, 0) + first.at(2, 1) * second.at(2, 1) +
                           first.at(2, 2) * second.at(2, 2) - 1.0) / 2.0;
    return std::acos(std::max(-1.0, std::min(1.0, cosine))) * 180.0 /
           3.14159265358979323846;
}

// Opt-in stderr trace (ARCMESH_ALIGN_TRACE=1): where a long align spends its time.
[[nodiscard]] bool traceEnabled()
{
    static const bool on = std::getenv("ARCMESH_ALIGN_TRACE") != nullptr;
    return on;
}

// Per-thread capture state for the parallel focal-candidate evaluation below.
// A candidate worker redirects its trace/debug lines into its own slot and
// caps nested pair pools to its share of the affinity budget, so the
// reassembled diagnostics and every arithmetic result are exactly those of
// the serial candidate loop.
struct CapturedDiagnosticLine {
    bool trace = false;
    std::string text;
};
thread_local std::vector<CapturedDiagnosticLine>* diagnosticCapture = nullptr;
thread_local std::size_t innerParallelCap = 0; // 0 = no override

void trace(const char* what, std::size_t a = 0, std::size_t b = 0, double seconds = -1.0)
{
    if (!traceEnabled()) {
        return;
    }
    char buffer[256];
    const int length = std::snprintf(buffer, sizeof(buffer), "[trace] %s %zu %zu %.3f\n", what, a, b,
                                     seconds);
    if (diagnosticCapture != nullptr) {
        const std::size_t count = length > 0
                                      ? std::min(static_cast<std::size_t>(length), sizeof(buffer) - 1)
                                      : 0;
        diagnosticCapture->push_back({true, std::string(buffer, count)});
        return;
    }
    std::fprintf(stderr, "%s", buffer);
    std::fflush(stderr);
}

// Routes one opt-in debug line (options.debugLog) through the per-candidate
// capture when a parallel candidate worker installed one; otherwise calls the
// sink directly, exactly as the serial loop did.
void emitDebugLine(const AlignOptions& options, std::string line)
{
    if (diagnosticCapture != nullptr) {
        diagnosticCapture->push_back({false, std::move(line)});
        return;
    }
    if (options.debugLog != nullptr) {
        (*options.debugLog)(line);
    }
}

// Opt-in diagnostic dump of the verified two-view edges (ARCMESH_PAIR_DUMP=<prefix>).
// This is evaluator input only: it is written after verification and is never read back
// by inference or by the model writer.
void writePairDump(const std::string& path, const std::vector<SfmImage>& images,
                   const std::vector<ImageFeatures>& features,
                   const std::vector<VerifiedPair>& pairs)
{
    std::ofstream out(path);
    if (!out) {
        std::fprintf(stderr, "[pairs] cannot write %s\n", path.c_str());
        return;
    }
    out << std::setprecision(17);
    out << "ARCMESH_PAIR_DUMP 1\n";
    out << "images " << images.size() << "\n";
    for (std::size_t index = 0; index < images.size(); ++index) {
        const Camera& camera = images[index].camera;
        const Intrinsics& k = camera.intrinsics;
        out << "image " << index << ' ' << images[index].name << ' ' << camera.width << ' '
            << camera.height << ' ' << k.fx << ' ' << k.fy << ' ' << k.cx << ' ' << k.cy
            << ' ' << static_cast<int>(k.model) << ' ' << k.k1 << ' ' << k.k2 << ' '
            << k.p1 << ' ' << k.p2 << ' ' << k.k3 << "\n";
        out << "keypoints " << index << ' ' << features[index].keypoints.size() << "\n";
        for (const FeaturePoint& point : features[index].keypoints) {
            out << point.x << ' ' << point.y << "\n";
        }
    }
    out << "pairs " << pairs.size() << "\n";
    for (const VerifiedPair& pair : pairs) {
        out << "pair " << pair.first << ' ' << pair.second << ' ' << pair.inlierCount << ' '
            << pair.meanSampsonError << "\n";
        for (int row = 0; row < 3; ++row) {
            for (int col = 0; col < 3; ++col) {
                out << pair.worldToCameraSecond.rotation.at(
                           static_cast<std::size_t>(row),
                           static_cast<std::size_t>(col))
                    << ' ';
            }
        }
        out << pair.worldToCameraSecond.translation.x << ' '
            << pair.worldToCameraSecond.translation.y << ' '
            << pair.worldToCameraSecond.translation.z << "\n";
        out << pair.firstIndices.size() << "\n";
        for (std::size_t index = 0; index < pair.firstIndices.size(); ++index) {
            out << pair.firstIndices[index] << ' ' << pair.secondIndices[index] << "\n";
        }
    }
    out << "end\n";
}

// Union-find over (image index, keypoint index) pairs flattened into one id space.
struct UnionFind {
    std::vector<std::size_t> parent;

    explicit UnionFind(std::size_t count) : parent(count)
    {
        std::iota(parent.begin(), parent.end(), std::size_t{0});
    }

    [[nodiscard]] std::size_t find(std::size_t index)
    {
        while (parent[index] != index) {
            parent[index] = parent[parent[index]];
            index = parent[index];
        }
        return index;
    }

    void unite(std::size_t a, std::size_t b)
    {
        parent[find(a)] = find(b);
    }
};

// Worker count for a pool capped at `cap`, honoring the process affinity mask when the
// OS provides one (hardware_concurrency alone ignores affinity, which oversubscribes
// affinity-restricted runs). Results never depend on the count: every pool reassembles
// in index order.
[[nodiscard]] std::size_t poolWorkerCount(std::size_t cap)
{
    unsigned hardware = std::thread::hardware_concurrency();
    std::size_t available = hardware != 0 ? static_cast<std::size_t>(hardware) : std::size_t{1};
#ifdef _WIN32
    DWORD_PTR processMask = 0;
    DWORD_PTR systemMask = 0;
    if (GetProcessAffinityMask(GetCurrentProcess(), &processMask, &systemMask) != 0 &&
        processMask != 0) {
        std::size_t count = 0;
        for (DWORD_PTR bit = processMask; bit != 0; bit &= bit - 1) {
            ++count;
        }
        if (count > 0) {
            available = count;
        }
    }
#endif
    return std::max<std::size_t>(1, std::min(cap, available));
}

// Independent pair computations write disjoint slots. jthread joins already launched
// workers even if a later launch throws; all captures outlive the join. Propagate
// worker failures on the caller in the same order as a serial traversal.
template <class Work>
void runParallelIndexed(std::size_t count, const Work& work, std::size_t cap = 8)
{
    std::size_t workers = std::min(count, poolWorkerCount(cap));
    if (innerParallelCap != 0) {
        // A parallel focal-candidate worker already owns its share of the
        // affinity budget; nested pair pools must not oversubscribe it.
        workers = std::min(workers, innerParallelCap);
    }
    if (workers < 2) {
        for (std::size_t i = 0; i < count; ++i) {
            work(i);
        }
        return;
    }
    std::vector<std::exception_ptr> errors(count);
    std::atomic<std::size_t> next{0};
    auto worker = [&]() {
        for (;;) {
            const std::size_t i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= count) {
                return;
            }
            try {
                work(i);
            } catch (...) {
                errors[i] = std::current_exception();
            }
        }
    };
    {
        std::vector<std::jthread> threads;
        threads.reserve(workers - 1);
        for (std::size_t i = 1; i < workers; ++i) {
            threads.emplace_back(worker);
        }
        worker();
    }
    for (const auto& error : errors) {
        if (error) {
            std::rethrow_exception(error);
        }
    }
}

} // namespace

std::uint64_t featureContentKey(const ImageFeatures& feature)
{
    std::uint64_t hash = 1469598103934665603ull;
    auto mix = [&hash](const void* data, std::size_t size) {
        const auto* bytes = static_cast<const std::uint8_t*>(data);
        for (std::size_t i = 0; i < size; ++i) {
            hash ^= bytes[i];
            hash *= 1099511628211ull;
        }
    };
    mix(&feature.width, sizeof(feature.width));
    mix(&feature.height, sizeof(feature.height));
    const std::size_t keypointCount = feature.keypoints.size();
    mix(&keypointCount, sizeof(std::size_t));
    // Full keypoint and descriptor blocks: the key must distinguish any two distinct
    // images, not just the first descriptor bytes.
    mix(feature.keypoints.data(), keypointCount * sizeof(FeaturePoint));
    mix(feature.descriptors.data(), feature.descriptors.size() * sizeof(float));
    return hash;
}

Intrinsics priorIntrinsics(std::uint32_t width, std::uint32_t height, double focalFactor)
{
    Intrinsics intrinsics;
    intrinsics.model = CameraModel::pinhole;
    const double size = static_cast<double>(std::max(width, height));
    intrinsics.fx = focalFactor * size;
    intrinsics.fy = focalFactor * size;
    intrinsics.cx = (static_cast<double>(width) - 1.0) * 0.5;
    intrinsics.cy = (static_cast<double>(height) - 1.0) * 0.5;
    return intrinsics;
}

// The opt-in guard is the only policy that uses the grouped, robust held-out check.
// Report-only --camera-qualification and paired model comparison keep the historical
// plain, leave-one-camera-out behavior so existing reports remain comparable.
[[nodiscard]] CameraQualificationOptions cameraGuardQualificationOptions(bool guard)
{
    CameraQualificationOptions qualificationOptions;
    qualificationOptions.requireBaselineAdmission = guard;
    if (guard) {
        qualificationOptions.groupedFolds = true;
        qualificationOptions.poseLocalOptimization = true;
        qualificationOptions.poseDiagnosePlainRefit = true;
        qualificationOptions.poseRefitCostImprovementPx = 0.15;
        qualificationOptions.poseRefitCostImprovementFraction = 0.10;
        qualificationOptions.maximumAmbiguousPoseFraction = 0.25;
    }
    return qualificationOptions;
}

AlignOutput alignFeatures(DeviceContext* gpu, std::vector<ImageFeatures> features,
                          const AlignOptions& options)
{
    AlignOutput output;
    output.features = features;
    if (options.pairRefitMultiview) {
        throw std::invalid_argument(
            "pairRefitMultiview is closed for this release: the third-view+common-score "
            "acceptance rule did not transfer on the independent dragon32 capture; use "
            "camera qualification instead");
    }
    if (options.twoView.refitOnInliers && options.verifier != PairVerifier::OpenCV) {
        throw std::invalid_argument(
            "TwoViewOptions::refitOnInliers requires the OpenCV verifier");
    }
    if (options.pairRefitMultiview) {
        if (options.verifier != PairVerifier::OpenCV) {
            throw std::invalid_argument(
                "pairRefitMultiview requires the OpenCV verifier");
        }
        if (options.twoView.refitOnInliers) {
            throw std::invalid_argument(
                "pairRefitMultiview and the legacy verifier refit are mutually exclusive");
        }
    }
    AlignReport& report = output.report;
    DriverRunTimer driverTimer;
    driverTimer.report = &report;
    if (options.subjectMode == SubjectMode::Off) {
        report.subject.decisionName = "disabled";
    }
    if (static_cast<int>(features.size()) > options.maximumImages) {
        throw std::invalid_argument("alignFeatures: " + std::to_string(features.size()) +
                                    " images exceeds the exhaustive-pair cap of " +
                                    std::to_string(options.maximumImages) +
                                    "; retrieval-based candidate selection is not implemented yet");
    }
    if (features.size() < 2) {
        report.failure = "at least two images are required, got " + std::to_string(features.size());
        return output;
    }
    // Deterministic order independent of the input order AND of the file names: by
    // content key (image bytes only), then by id. Every downstream index, tie-break and
    // RANSAC sample therefore depends on image content, not on pathnames.
    std::sort(output.features.begin(), output.features.end(),
              [](const ImageFeatures& a, const ImageFeatures& b) {
                  const std::uint64_t ka = featureContentKey(a);
                  const std::uint64_t kb = featureContentKey(b);
                  if (ka != kb) {
                      return ka < kb;
                  }
                  return a.imageId < b.imageId;
              });
    const std::size_t imageCount = output.features.size();
    std::vector<std::size_t> offsets(imageCount + 1, 0);
    for (std::size_t i = 0; i < imageCount; ++i) {
        offsets[i + 1] = offsets[i] + output.features[i].keypoints.size();
    }
    const auto flatIndex = [&](std::size_t image, std::size_t keypoint) {
        return offsets[image] + keypoint;
    };
    report.imagesFound = static_cast<int>(imageCount);
    report.imagesUsed = static_cast<int>(imageCount);

    std::vector<SfmImage> imageTemplate(imageCount);
    for (std::size_t index = 0; index < imageCount; ++index) {
        SfmImage& image = imageTemplate[index];
        image.id = output.features[index].imageId;
        image.name = output.features[index].name;
        image.camera.id = 1;
        image.camera.width = output.features[index].width;
        image.camera.height = output.features[index].height;
        image.registered = false;
    }

    // --- candidate pairs: exhaustive, matched once on the A770 when a context is given ---
    using RawPair = ImagePairMatches;
    // Canonical pair direction from image content, not from file names: a cheap FNV-1a key
    // over the feature block decides which endpoint is "first", so renaming or reordering
    // the input files cannot change the direction in which a pair is matched or verified
    // (the ratio test is directional), while the feature order itself stays name-sorted.
    std::vector<std::uint64_t> contentKey(imageCount, 0);
    for (std::size_t index = 0; index < imageCount; ++index) {
        contentKey[index] = featureContentKey(output.features[index]);
    }
    std::vector<RawPair> rawPairs;
    std::vector<RawPair> rawPairsWide; // ratio-only retry set for pairs that fail strict
    if (options.injectedMatches != nullptr) {
        // Offline evaluation seam (tools/sfm_ablation.cpp): verify the given pairs as they
        // are, skipping descriptor matching entirely. Production align never sets this.
        for (const InjectedPair& injected : *options.injectedMatches) {
            ++report.pairsConsidered;
            if (injected.first >= imageCount || injected.second >= imageCount) {
                throw std::invalid_argument("injectedMatches: pair index out of range");
            }
            if (injected.matches.empty()) {
                continue;
            }
            rawPairs.push_back({injected.first, injected.second, injected.matches});
        }
    } else if (gpu != nullptr || traceEnabled()) {
        for (std::size_t first = 0; first < imageCount; ++first) {
            for (std::size_t second = first + 1; second < imageCount; ++second) {
                ++report.pairsConsidered;
                // Canonical direction by content key (see above).
                const std::size_t lo = contentKey[first] <= contentKey[second] ? first : second;
                const std::size_t hi = contentKey[first] <= contentKey[second] ? second : first;
                const auto matchStart = Clock::now();
                trace("pair-begin", lo, hi);
                // One descriptor sweep, two filters: the wide (ratio-only, no mutual
                // best) retry set comes from the same top-1/top-2 lists, so the pair is
                // matched once on the GPU instead of twice (bit-identical results).
                MatchOptions wideOptions = options.match;
                wideOptions.requireMutualBest = false;
                auto [matches, wideMatches] = matchImagePairBoth(
                    gpu, output.features[lo], output.features[hi], options.match, wideOptions);
                report.matchingSeconds += secondsSince(matchStart);
                trace("pair-strict", matches.size(), output.features[lo].keypoints.size(),
                      secondsSince(matchStart));
                trace("pair-wide", wideMatches.size(), output.features[hi].keypoints.size(),
                      secondsSince(matchStart));
                if (matches.empty()) {
                    continue;
                }
                rawPairs.push_back({lo, hi, std::move(matches)});
                if (!wideMatches.empty()) {
                    rawPairsWide.push_back({lo, hi, std::move(wideMatches)});
                }
            }
        }
    } else {
        // Bound temporary storage to a single row; publish in canonical pair order.
        MatchOptions wideOptions = options.match;
        wideOptions.requireMutualBest = false;
        using Matches = std::vector<std::pair<std::uint32_t, std::uint32_t>>;
        for (std::size_t first = 0; first + 1 < imageCount; ++first) {
            const auto start = Clock::now();
            std::vector<std::pair<Matches, Matches>> row(imageCount - first - 1);
            // Features are already sorted by content key, including the first-on-tie rule.
            runParallelIndexed(row.size(), [&](std::size_t i) {
                row[i] = matchImagePairBoth(nullptr, output.features[first],
                                            output.features[first + 1 + i], options.match,
                                            wideOptions);
            });
            report.matchingSeconds += secondsSince(start);
            report.pairsConsidered += static_cast<int>(row.size());
            for (std::size_t i = 0; i < row.size(); ++i) {
                auto& [matches, wide] = row[i];
                if (!matches.empty()) {
                    rawPairs.push_back({first, first + 1 + i, std::move(matches)});
                    if (!wide.empty()) {
                        rawPairsWide.push_back({first, first + 1 + i, std::move(wide)});
                    }
                }
            }
        }
    }
    for (const RawPair& raw : rawPairs) {
        report.rawMatches += static_cast<int>(raw.matches.size());
    }
    // --- subject-aware pre-solve ---
    // The exhaustive candidate set can be dominated by a large textured plane. Analyze a
    // union of the strict and wide match sets (the wider list catches small subject
    // surfaces the mutual-best filter drops), then either keep the ordinary single-scene
    // path, filter to a compact non-plane subject, or refuse an ambiguous/unsupported
    // subject. The analysis is focal-free and uses only image keypoints and matches.
    bool subjectApplied = false;
    if (options.subjectMode != SubjectMode::Off) {
        std::vector<RawPair> analysisPairs = rawPairs;
        std::unordered_map<std::uint64_t, std::size_t> analysisIndex;
        analysisIndex.reserve(rawPairs.size() + rawPairsWide.size());
        for (std::size_t index = 0; index < analysisPairs.size(); ++index) {
            analysisIndex[(static_cast<std::uint64_t>(analysisPairs[index].first) << 32) |
                          static_cast<std::uint64_t>(analysisPairs[index].second)] = index;
        }
        for (const RawPair& wide : rawPairsWide) {
            const std::uint64_t key =
                (static_cast<std::uint64_t>(wide.first) << 32) |
                static_cast<std::uint64_t>(wide.second);
            const auto found = analysisIndex.find(key);
            if (found == analysisIndex.end()) {
                analysisIndex[key] = analysisPairs.size();
                analysisPairs.push_back(wide);
            } else if (wide.matches.size() > analysisPairs[found->second].matches.size()) {
                analysisPairs[found->second].matches = wide.matches;
            }
        }
        std::sort(analysisPairs.begin(), analysisPairs.end(),
                  [](const RawPair& a, const RawPair& b) {
                      if (a.first != b.first) {
                          return a.first < b.first;
                      }
                      return a.second < b.second;
                  });
        SubjectAnalysis subject = analyzeSubjectMotion(
            output.features, analysisPairs, options.subjectMode, options.subject);
        report.subject = subject.report;
        if (subject.decision == SubjectDecision::Ambiguous) {
            report.subject.abstain = true;
            report.failure = "ambiguous subject motion: " + subject.report.reason;
            return output;
        }
        if (subject.decision == SubjectDecision::Subject) {
            if (subject.pairs.empty()) {
                report.failure = "subject layer selected but no pair matches survived";
                return output;
            }
            rawPairs = std::move(subject.pairs);
            rawPairsWide.clear();
            subjectApplied = true;
            report.subject.selectedPairs = static_cast<int>(rawPairs.size());
        } else if (options.subjectMode == SubjectMode::Require) {
            report.failure = std::string("subject required but not selected: ") +
                             subject.report.decisionName + " (" + subject.report.reason + ")";
            return output;
        } else if (subject.decision == SubjectDecision::Insufficient) {
            report.subject.abstain = true;
        }
    }
    (void)subjectApplied;
    // Fixed held-out match identities for candidate comparison, built once from the final
    // tentative pairs: every 5th match per pair, identical for every focal candidate.
    std::vector<RawMatchPair> rawMatchPairs;
    rawMatchPairs.reserve(rawPairs.size());
    for (const RawPair& raw : rawPairs) {
        rawMatchPairs.push_back({raw.first, raw.second, raw.matches});
    }
    const CommonMatchSet commonSet = makeCommonMatchSet(rawMatchPairs, 5);

    // --- focal-free RANSAC over the essential matrix, once per pair ---
    // The RANSAC fundamental matrix lives in Hartley-normalized pixel coordinates and does
    // not depend on the focal hypothesis at all, so it is computed once and shared by every
    // focal candidate below; only the intrinsics-dependent pose/cheirality pass repeats.
    // One focal-free fundamental RANSAC per pair, shared by every focal candidate and by
    // both verifier backends (the OpenCV backend recovers the pose from E = K2^T F K1).
    // The native verifier shares one focal-free fundamental RANSAC per pair across all
    // focal candidates; the OpenCV verifier runs its own per-candidate essential RANSAC,
    // so the shared pass is native-only.
    const bool nativeVerifier = options.verifier != PairVerifier::OpenCV;
    // Shared focal-free fundamental RANSAC time. This used to be added into
    // report.verificationSeconds and then overwritten by the winning candidate's
    // verification time at report fill, making the shared pass invisible in every
    // downstream report. It now accumulates in its own whole-search bucket.
    double sharedVerificationSeconds = 0.0;
    std::vector<FundamentalEstimate> fundamentals(rawPairs.size());
    auto estimatePairs = [&](const std::vector<RawPair>& input,
                             std::vector<FundamentalEstimate>& estimates) {
        const auto start = Clock::now();
        runParallelIndexed(input.size(), [&](std::size_t i) {
            const RawPair& raw = input[i];
            estimates[i] = estimateFundamentalRansac(
                output.features[raw.first].keypoints, output.features[raw.second].keypoints,
                raw.matches, options.twoView);
        });
        sharedVerificationSeconds += secondsSince(start);
    };
    if (nativeVerifier) {
        estimatePairs(rawPairs, fundamentals);
    }
    // Wide (ratio-only) retry set for ANY pair that fails strict verification below: a
    // pair with enough raw matches can still fail pose support, and the wider candidate
    // set is legitimate input-derived evidence for the same gates.
    std::vector<FundamentalEstimate> fundamentalsWide(rawPairsWide.size());
    // (first,second) -> wide index, first emission wins (the previous nested scan's
    // break semantics); identical mapping, O(1) lookup instead of O(pairs^2) build.
    std::unordered_map<std::uint64_t, std::size_t> wideIndexOf;
    wideIndexOf.reserve(rawPairsWide.size() * 2 + 1);
    for (std::size_t w = 0; w < rawPairsWide.size(); ++w) {
        wideIndexOf.emplace((static_cast<std::uint64_t>(rawPairsWide[w].first) << 32) |
                                static_cast<std::uint64_t>(rawPairsWide[w].second),
                            w);
    }

    // A wide pair is only emitted alongside its strict pair; subject replacement
    // clears the entire wide list and injected matches never populate it.
    if (nativeVerifier) {
        estimatePairs(rawPairsWide, fundamentalsWide);
    }

    // --- bounded focal bootstrap ---
    // The intrinsics prior is only a hypothesis: the focal factor of a real lens is not
    // known from the images alone, and a wrong focal silently breaks pose recovery and PnP.
    // So the driver runs the whole bounded reconstruction (verification, seed, tracks,
    // triangulation, PnP registration, BA) once per candidate factor and keeps the result
    // with the most registered cameras, then the lowest residual — all evidence derived
    // from the input images. Descriptor matching runs once and is shared by all candidates.
    struct CandidateRun {
        double focalFactor = 0.0;
        SfmModel model;
        int imagesRegistered = 0;
        int points = 0;
        int pairsVerified = 0;
        int pairsRejected = 0;
        int verifiedSupport = 0;
        int seedUsablePoints = 0;
        double meanReprojection = 0.0;
        double medianReprojection = 0.0;
        // Matched validation surface across focal candidates: support-weighted mean Sampson
        // error of the verified two-view inliers at this candidate's intrinsics. The match
        // set is the same verified graph for every candidate, so this is comparable across
        // candidates (unlike the track reprojection, which is measured on different track
        // sets per candidate). RGB-only evidence; no reference data.
        double matchedSampson = 0.0;
        // Common validation score on the FIXED held-out match identities (see
        // scoreCommonValidation): robust (median/p90) and penalized so the denominator is the
        // fixed set size. In-sample identities - labeled as such in the report.
        CommonValidationScore commonScore;
        double heldOutTrackPx = 1e30; // track-level held-out capped mean (rank-common only)
        std::string seedPair;
        int mergedSubmaps = 0;
        std::string failure;
        std::vector<std::string> skippedImages;
        std::vector<std::string> rejectedPairs;
        double verificationSeconds = 0.0;
        double registrationSeconds = 0.0;
        double bundleSeconds = 0.0;
        // Verified two-view relative poses of this candidate, retained for the opt-in
        // pose-graph initialization. These are RGB-only and independent of the 3D points.
        std::vector<VerifiedPair> verifiedPairs;
        GlobalSfmReport globalSfm;
        IslandBridgeReport islandBridge;
        CameraQualificationReport qualification;
        bool qualificationComputed = false;
        double qualificationSeconds = 0.0;
    };

    struct RefitProposalPair {
        bool available = false;
        bool gatePasses = false;
        PairRefitGate gate;
        VerifiedPair pair; // proposal pose and its own supported inlier set
        std::string rejection;
    };

    struct VerificationRun {
        std::vector<VerifiedPair> pairs;
        std::vector<RefitProposalPair> proposals; // parallel to pairs; proposal pass only
        int pairsRejected = 0;
        std::vector<std::string> rejectedPairs;
        double verificationSeconds = 0.0;
    };

    // Verifies every raw pair at the current intrinsics. In the bootstrap the verifier's
    // normal result is used (the legacy refit contract is unchanged). With
    // `wantProposals`, the original pose is always the verified pair and the raw refit is
    // returned separately, so multi-view admission can compare both without letting the
    // support-first refit choice erase the baseline.
    auto verifyAtFocal = [&](const std::vector<SfmImage>& images,
                             bool wantProposals,
                             const std::unordered_set<std::uint64_t>* onlyPairKeys = nullptr)
        -> VerificationRun {
        VerificationRun run;
        struct PairOutcome {
            bool ok = false;
            std::string rejection;
            VerifiedPair pair;
            RefitProposalPair proposal;
        };
        std::vector<PairOutcome> outcomes(rawPairs.size());
        const auto verificationBlockStart = Clock::now();
        auto verifyMatchSet = [&](const RawPair& matchPair,
                                  const FundamentalEstimate* shared,
                                  PairRefitProposal* proposal) -> TwoViewResult {
            if (proposal != nullptr) {
                *proposal = {};
            }
            if (nativeVerifier) {
                TwoViewResult nativeResult;
                if (shared != nullptr) {
                    nativeResult = verifyPairWithFundamental(
                        images[matchPair.first].camera.intrinsics,
                        images[matchPair.second].camera.intrinsics,
                        output.features[matchPair.first].keypoints,
                        output.features[matchPair.second].keypoints, matchPair.matches,
                        options.twoView, *shared);
                } else {
                    nativeResult = verifyPair(
                        images[matchPair.first].camera.intrinsics,
                        images[matchPair.second].camera.intrinsics,
                        output.features[matchPair.first].keypoints,
                        output.features[matchPair.second].keypoints, matchPair.matches,
                        options.twoView);
                }
                if (!nativeResult.ok && options.calibratedPairFallback &&
                    opencvVerifierAvailable()) {
                    TwoViewResult fallback = verifyPairOpencv(
                        images[matchPair.first].camera.intrinsics,
                        images[matchPair.second].camera.intrinsics,
                        output.features[matchPair.first].keypoints,
                        output.features[matchPair.second].keypoints, matchPair.matches,
                        options.twoView, nullptr);
                    if (fallback.ok) {
                        return fallback;
                    }
                }
                return nativeResult;
            }
            if (!wantProposals) {
                return verifyPairOpencv(
                    images[matchPair.first].camera.intrinsics,
                    images[matchPair.second].camera.intrinsics,
                    output.features[matchPair.first].keypoints,
                    output.features[matchPair.second].keypoints, matchPair.matches,
                    options.twoView, shared);
            }
            TwoViewOptions originalOptions = options.twoView;
            originalOptions.refitOnInliers = false;
            TwoViewResult original = verifyPairOpencv(
                images[matchPair.first].camera.intrinsics,
                images[matchPair.second].camera.intrinsics,
                output.features[matchPair.first].keypoints,
                output.features[matchPair.second].keypoints, matchPair.matches,
                originalOptions, shared);
            PairRefitProposal candidate;
            TwoViewOptions refitOptions = options.twoView;
            refitOptions.refitOnInliers = true;
            (void)verifyPairOpencv(
                images[matchPair.first].camera.intrinsics,
                images[matchPair.second].camera.intrinsics,
                output.features[matchPair.first].keypoints,
                output.features[matchPair.second].keypoints, matchPair.matches,
                refitOptions, shared, &candidate);
            if (proposal != nullptr) {
                *proposal = std::move(candidate);
            }
            return original;
        };
        auto makePair = [&](const RawPair& matchPair, const TwoViewResult& verification,
                            bool subjectOnly) {
            VerifiedPair pair;
            pair.first = matchPair.first;
            pair.second = matchPair.second;
            pair.worldToCameraSecond = verification.relativePose;
            pair.meanSampsonError = verification.meanSampsonError;
            for (std::size_t index = 0; index < matchPair.matches.size(); ++index) {
                if (verification.inliers[index] == 0) {
                    continue;
                }
                if (subjectOnly && !matchPair.subject.empty() && matchPair.subject[index] == 0) {
                    continue;
                }
                pair.firstIndices.push_back(matchPair.matches[index].first);
                pair.secondIndices.push_back(matchPair.matches[index].second);
            }
            pair.inlierCount = static_cast<int>(pair.firstIndices.size());
            return pair;
        };
        auto makeProposalPair = [&](const RawPair& matchPair,
                                    const PairRefitProposal& proposal) {
            VerifiedPair pair;
            pair.first = matchPair.first;
            pair.second = matchPair.second;
            pair.worldToCameraSecond = proposal.relativePose;
            pair.meanSampsonError = proposal.meanSampsonError;
            for (std::size_t index = 0; index < matchPair.matches.size(); ++index) {
                if (proposal.inliers[index] != 0) {
                    pair.firstIndices.push_back(matchPair.matches[index].first);
                    pair.secondIndices.push_back(matchPair.matches[index].second);
                }
            }
            pair.inlierCount = static_cast<int>(pair.firstIndices.size());
            return pair;
        };
        auto verifyOne = [&](std::size_t rawIndex) {
            const RawPair& raw = rawPairs[rawIndex];
            if (onlyPairKeys != nullptr) {
                const std::uint64_t key =
                    (static_cast<std::uint64_t>(raw.first) << 32) |
                    static_cast<std::uint64_t>(raw.second);
                if (onlyPairKeys->find(key) == onlyPairKeys->end()) {
                    return;
                }
            }
            PairRefitProposal rawProposal;
            TwoViewResult verification = verifyMatchSet(
                raw, nativeVerifier ? &fundamentals[rawIndex] : nullptr,
                wantProposals ? &rawProposal : nullptr);
            const RawPair* usedRaw = &raw;
            bool subjectOnly = false;
            RawPair subjectRaw;
            if (!raw.subject.empty()) {
                // Subject row: verify the all-in-box hypothesis for a robust pose, and the
                // subject-only hypothesis for competing own motion. Keep the pose with more
                // subject inliers, then publish only subject inliers into the track graph.
                subjectRaw.first = raw.first;
                subjectRaw.second = raw.second;
                subjectRaw.matches.reserve(raw.matches.size());
                subjectRaw.subject.reserve(raw.matches.size());
                int allSubjectInliers = 0;
                for (std::size_t index = 0; index < raw.matches.size(); ++index) {
                    if (raw.subject[index] != 0) {
                        subjectRaw.matches.push_back(raw.matches[index]);
                        subjectRaw.subject.push_back(1);
                        if (verification.ok && verification.inliers[index] != 0) {
                            ++allSubjectInliers;
                        }
                    }
                }
                TwoViewResult subjectVerification;
                int subjectInliers = 0;
                if (static_cast<int>(subjectRaw.matches.size()) >=
                    options.twoView.minimumInliers) {
                    subjectVerification = verifyMatchSet(subjectRaw, nullptr, nullptr);
                    if (subjectVerification.ok) {
                        for (const char inlier : subjectVerification.inliers) {
                            subjectInliers += inlier != 0 ? 1 : 0;
                        }
                    }
                }
                bool useSubject = false;
                if (subjectVerification.ok && verification.ok) {
                    const double agreement = relativeRotationDegrees(
                        verification.relativePose.rotation,
                        subjectVerification.relativePose.rotation);
                    // Consistent rotations mean one camera motion; the all-in-box support
                    // is safe. A disagreement means the subject has competing apparent
                    // motion and only subject inliers may be published.
                    if (agreement > options.subject.motionAgreementDeg) {
                        useSubject = true;
                        subjectOnly = true;
                    } else {
                        // One camera motion: keep the robust all-in-box pose but publish only
                        // subject inliers, so the sparse model (and its dense depth range)
                        // contains the object, not the background support used to stabilize
                        // the pose.
                        subjectOnly = true;
                    }
                } else if (subjectVerification.ok) {
                    useSubject = true;
                    subjectOnly = true;
                }
                if (useSubject) {
                    verification = subjectVerification;
                    usedRaw = &subjectRaw;
                }
                if (!verification.ok) {
                    outcomes[rawIndex].ok = false;
                    outcomes[rawIndex].rejection = subjectVerification.ok
                                                       ? subjectVerification.rejection
                                                       : verification.rejection;
                    return;
                }
                const int chosenSubject = useSubject ? subjectInliers : allSubjectInliers;
                if (subjectOnly && chosenSubject < options.twoView.minimumInliers) {
                    if (!useSubject && subjectVerification.ok &&
                        subjectInliers >= options.twoView.minimumInliers) {
                        verification = subjectVerification;
                        usedRaw = &subjectRaw;
                        subjectOnly = true;
                    } else {
                        outcomes[rawIndex].ok = false;
                        outcomes[rawIndex].rejection =
                            "subject-supported two-view inliers below the minimum";
                        return;
                    }
                }
            } else if (!verification.ok) {
                // Retry with the wide (ratio-only) candidate set when the strict set
                // could not reach the inlier bar; LO-RANSAC handles the extra outliers.
                const auto wideIt = wideIndexOf.find(
                    (static_cast<std::uint64_t>(raw.first) << 32) |
                    static_cast<std::uint64_t>(raw.second));
                if (wideIt != wideIndexOf.end() &&
                    (nativeVerifier ? fundamentalsWide[wideIt->second].ok : true)) {
                    const RawPair& wide = rawPairsWide[wideIt->second];
                    PairRefitProposal wideProposal;
                    const TwoViewResult wideVerification = verifyMatchSet(
                        wide,
                        nativeVerifier ? &fundamentalsWide[wideIt->second] : nullptr,
                        wantProposals ? &wideProposal : nullptr);
                    if (wideVerification.ok) {
                        verification = wideVerification;
                        usedRaw = &wide;
                        rawProposal = std::move(wideProposal);
                    }
                }
            }
            if (!verification.ok) {
                outcomes[rawIndex].ok = false;
                outcomes[rawIndex].rejection = verification.rejection;
                return;
            }
            outcomes[rawIndex].ok = true;
            outcomes[rawIndex].pair = makePair(*usedRaw, verification, subjectOnly);
            if (wantProposals) {
                RefitProposalPair& out = outcomes[rawIndex].proposal;
                out.available = rawProposal.available;
                out.gatePasses = rawProposal.gatePasses;
                out.gate = rawProposal.gate;
                out.rejection = std::move(rawProposal.rejection);
                if (rawProposal.available) {
                    out.pair = makeProposalPair(*usedRaw, rawProposal);
                }
            }
        };
        runParallelIndexed(rawPairs.size(), verifyOne);
        run.verificationSeconds = secondsSince(verificationBlockStart);
        // Deterministic reassembly in rawPairs order.
        for (std::size_t rawIndex = 0; rawIndex < rawPairs.size(); ++rawIndex) {
            PairOutcome& outcome = outcomes[rawIndex];
            if (!outcome.ok) {
                ++run.pairsRejected;
                run.rejectedPairs.push_back(output.features[rawPairs[rawIndex].first].name + "-" +
                                            output.features[rawPairs[rawIndex].second].name + ": " +
                                            outcome.rejection);
                continue;
            }
            run.pairs.push_back(std::move(outcome.pair));
            if (wantProposals) {
                run.proposals.push_back(std::move(outcome.proposal));
            }
        }
        return run;
    };

    auto runCandidate = [&](double focalFactor,
                            const std::vector<VerifiedPair>* injectedPairs = nullptr,
                            int injectedPairsRejected = 0,
                            std::vector<std::string> injectedRejectedPairs = {},
                            double injectedVerificationSeconds = 0.0) {
        const auto candidateStart = Clock::now();
        trace("candidate-begin", static_cast<std::size_t>(focalFactor * 1000), rawPairs.size());
        CandidateRun run;
        run.focalFactor = focalFactor;
        int registrationCounter = 2; // seed pair took sequences 0 and 1
        std::vector<SfmImage> images = imageTemplate;
        for (SfmImage& image : images) {
            image.camera.intrinsics =
                priorIntrinsics(image.camera.width, image.camera.height, focalFactor);
        }

        // Baseline verification at this focal. The legacy refit option still uses the
        // verifier's support-first choice; multi-view admission never enables it here.
        VerificationRun verified;
        if (injectedPairs != nullptr) {
            verified.pairs = *injectedPairs;
            verified.pairsRejected = injectedPairsRejected;
            verified.rejectedPairs = std::move(injectedRejectedPairs);
            verified.verificationSeconds = injectedVerificationSeconds;
        } else {
            verified = verifyAtFocal(images, false);
        }
        std::vector<VerifiedPair> pairs = std::move(verified.pairs);
        const int pairsRejected = verified.pairsRejected;
        std::vector<std::string> rejectedPairs = std::move(verified.rejectedPairs);
        run.verificationSeconds += verified.verificationSeconds;
        run.pairsRejected = pairsRejected;
        run.pairsVerified = static_cast<int>(pairs.size());
        run.verifiedSupport = 0;
        for (const VerifiedPair& pair : pairs) {
            run.verifiedSupport += pair.inlierCount;
        }

        trace("verification-done", pairs.size(), rawPairs.size(), secondsSince(candidateStart));
        if (const char* pairDump = std::getenv("ARCMESH_PAIR_DUMP")) {
            const std::string pairPath =
                std::string(pairDump) + "-" +
                std::to_string(static_cast<int>(std::lround(focalFactor * 1000.0))) + ".txt";
            writePairDump(pairPath, images, output.features, pairs);
        }
        if (options.globalInit) {
            SfmModel globalModel;
            GlobalSfmReport globalReport;
            std::vector<Camera> globalCameras;
            globalCameras.reserve(images.size());
            for (const SfmImage& image : images) globalCameras.push_back(image.camera);
            const bool globalOk = initializeGlobalSfm(
                output.features, pairs, globalCameras, options.globalSfm, globalModel,
                globalReport);
            run.globalSfm = globalReport;
            if (!globalOk) {
                run.failure = "global init: " + globalReport.decision;
                run.model.images = images;
                return run;
            }
            run.model = std::move(globalModel);
            run.imagesRegistered = globalReport.views;
            run.points = globalReport.points;
            run.pairsVerified = static_cast<int>(pairs.size());
            for (const VerifiedPair& pair : pairs) run.verifiedSupport += pair.inlierCount;
            run.seedPair = "global";
            run.seedUsablePoints = globalReport.points;
            run.meanReprojection = globalReport.meanReprojection;
            run.medianReprojection = globalReport.medianReprojection;
            run.verifiedPairs = pairs;
            run.failure.clear();
            trace("global-init-done", static_cast<std::size_t>(globalReport.views),
                  static_cast<std::size_t>(globalReport.points), secondsSince(candidateStart));
            return run;
        }
        SfmModel model;
        model.images = images;
        if (pairs.empty()) {
            run.failure = "no image pair passed geometric verification";
            run.model = model;
            return run;
        }

        // Ranked evidence order: strongest verified pair first, so a weak or conflicting
        // match never decides a track merge.
        std::vector<std::size_t> pairRank(pairs.size());
        std::iota(pairRank.begin(), pairRank.end(), std::size_t{0});
        std::sort(pairRank.begin(), pairRank.end(), [&pairs](std::size_t a, std::size_t b) {
            if (pairs[a].inlierCount != pairs[b].inlierCount) {
                return pairs[a].inlierCount > pairs[b].inlierCount;
            }
            return a < b;
        });

        // --- seed pair: try several nondegenerate verified seeds, keep the best ---
        // A single seed can strand views whose tracks only connect through another part
        // of the verified graph; the top few strongest pairs are all legitimate
        // input-derived seeds and the run keeps the one that registers the most cameras.
        // Image id -> index, built once per candidate (ids/order are fixed for the
        // candidate; first occurrence wins, exactly like the previous linear search).
        // buildObservations runs before every BA, so this replaces an O(images) scan
        // per observation with one hash lookup. No result depends on the lookup path.
        std::unordered_map<std::uint64_t, std::size_t> imageIndexById;
        imageIndexById.reserve(model.images.size() * 2 + 1);
        for (std::size_t i = 0; i < model.images.size(); ++i) {
            imageIndexById.emplace(model.images[i].id, i);
        }
        auto buildObservations = [&]() {
            std::vector<BaObservation> observations;
            for (std::size_t pointIndex = 0; pointIndex < model.points.size(); ++pointIndex) {
                for (const TrackObservation& observation : model.points[pointIndex].observations) {
                    const auto imageFound = imageIndexById.find(observation.imageId);
                    if (imageFound == imageIndexById.end()) {
                        continue;
                    }
                    const std::size_t imageIndex = imageFound->second;
                    const FeaturePoint& keypoint =
                        output.features[imageIndex].keypoints[observation.keypointIndex];
                    observations.push_back({imageIndex, pointIndex, {keypoint.x, keypoint.y}});
                }
            }
            return observations;
        };


        const std::size_t seedTries = std::min<std::size_t>(8, pairRank.size());
        SfmModel bestModel;
        std::vector<std::size_t> bestSupport;
        std::vector<int> bestPointOfTrack;
        std::vector<char> bestTrackCulled;
        int bestRegistered = -1;
        int bestSeedUsable = -1;
        std::string bestSeedPair;
        // One grown submap per seed attempt, plus the seed-independent track structures
        // (identical across seeds: they are built from the verified graph before seeding).
        struct SeedResult {
            SfmModel model;
            std::vector<int> pointOfTrack;
            std::vector<char> trackCulled;
        };
        std::vector<SeedResult> seedResults;
        struct SharedTracks {
            std::vector<std::vector<std::pair<std::size_t, std::uint32_t>>> trackList;
            std::vector<int> trackOfFlat;
            std::unordered_map<std::size_t, std::size_t> trackByRoot;
            UnionFind unionFind{0};
        } sharedTracks;
        // The ranked verified graph and observation order are fixed for this focal.
        // Build once, retaining the original serial seed and registration order.
        {
        // Tracks over all verified inlier matches. Merging is conflict-aware and in ranked
        // evidence order: two components that already observe the same image are never
        // united, so every track keeps at most one observation per image and a keypoint can
        // never land in two tracks of one image.
        UnionFind unionFind(std::accumulate(output.features.begin(), output.features.end(),
                                            std::size_t{0},
                                            [](std::size_t sum, const ImageFeatures& feature) {
                                                return sum + feature.keypoints.size();
                                            }));
        // Full root image membership as a bitmask (the image count is bounded by
        // maximumImages): two roots are only united when they share no image at all, so a
        // conflicting common third image blocks the merge just like an endpoint conflict.
        std::unordered_map<std::size_t, std::uint64_t> imagesMaskOfRoot;
        for (const std::size_t pairIndex : pairRank) {
            const VerifiedPair& pair = pairs[pairIndex];
            for (std::size_t index = 0; index < pair.firstIndices.size(); ++index) {
                const std::size_t a =
                    flatIndex(pair.first, pair.firstIndices[index]);
                const std::size_t b =
                    flatIndex(pair.second, pair.secondIndices[index]);
                const std::size_t rootA = unionFind.find(a);
                const std::size_t rootB = unionFind.find(b);
                if (rootA == rootB) {
                    continue;
                }
                const std::uint64_t maskA = imagesMaskOfRoot[rootA];
                const std::uint64_t maskB = imagesMaskOfRoot[rootB];
                if ((maskA & maskB) != 0) {
                    continue; // any shared image between the two roots is conflicting evidence
                }
                unionFind.unite(a, b);
                const std::size_t root = unionFind.find(a);
                imagesMaskOfRoot.erase(rootA);
                imagesMaskOfRoot.erase(rootB);
                imagesMaskOfRoot[root] = maskA | maskB | (std::uint64_t{1} << pair.first) |
                                         (std::uint64_t{1} << pair.second);
            }
        }
        // Group the keypoints by track root.
        std::unordered_map<std::size_t, std::vector<std::pair<std::size_t, std::uint32_t>>>
            tracks;
        for (std::size_t imageIndex = 0; imageIndex < imageCount; ++imageIndex) {
            for (std::size_t keypoint = 0;
                 keypoint < output.features[imageIndex].keypoints.size(); ++keypoint) {
                tracks[unionFind.find(flatIndex(imageIndex, keypoint))].push_back(
                    {imageIndex, static_cast<std::uint32_t>(keypoint)});
            }
        }

        std::vector<std::vector<std::pair<std::size_t, std::uint32_t>>> trackList;
        for (auto& entry : tracks) {
            if (entry.second.size() < 2) {
                continue;
            }
            // Deterministic order, then at most one observation per image: the
            // conflict-aware merge above already guarantees uniqueness, this keeps the
            // first as a safeguard.
            std::sort(entry.second.begin(), entry.second.end());
            std::vector<std::pair<std::size_t, std::uint32_t>> observations;
            std::size_t lastImage = std::numeric_limits<std::size_t>::max();
            for (const auto& observation : entry.second) {
                if (observation.first == lastImage) {
                    continue;
                }
                observations.push_back(observation);
                lastImage = observation.first;
            }
            if (observations.size() < 2) {
                continue;
            }
            trackList.push_back(std::move(observations));
        }
        const std::size_t trackCount = trackList.size();
        // Flat keypoint id -> track index, so a track is found from any verified pair quickly.
        const std::size_t totalKeypoints = unionFind.parent.size();
        std::vector<int> trackOfFlat(totalKeypoints, -1);
        for (std::size_t track = 0; track < trackCount; ++track) {
            for (const auto& observation : trackList[track]) {
                trackOfFlat[flatIndex(observation.first, observation.second)] =
                    static_cast<int>(track);
            }
        }
        // Full flat -> track map: EVERY keypoint whose union-find root is a track root
        // resolves to that track (-1 otherwise). This is exactly what the registration
        // loops' previous `trackByRoot[unionFind.find(flat)]` lookup computed, including
        // for keypoints dropped from trackList by the per-image dedup (trackOfFlat alone
        // is -1 for those, so it is NOT a substitute here). Roots are seed-invariant:
        // after track building, find() only path-compresses, never re-roots.
        std::vector<int> trackOfFlatFull(totalKeypoints, -1);
        {
            std::unordered_map<std::size_t, std::size_t> rootToTrack;
            rootToTrack.reserve(trackCount * 2 + 1);
            for (std::size_t track = 0; track < trackCount; ++track) {
                rootToTrack.emplace(
                    unionFind.find(flatIndex(trackList[track][0].first,
                                             trackList[track][0].second)),
                    track);
            }
            for (std::size_t flat = 0; flat < totalKeypoints; ++flat) {
                const auto found = rootToTrack.find(unionFind.find(flat));
                if (found != rootToTrack.end()) {
                    trackOfFlatFull[flat] = static_cast<int>(found->second);
                }
            }
        }

        // Ordered flat index of verified matches whose two endpoints belong to the same
        // track. Membership depends only on trackOfFlat/pairRank, which are fixed for
        // the whole candidate, so the index is built ONCE here and shared by every seed
        // attempt (previously rebuilt identically per seed). The registered/exclude
        // filters and the eight-accepted-candidate cap stay dynamic in triangulateTrack.
        struct TrackCandidateIndex {
            std::vector<std::uint32_t> pairIndex;
            std::vector<std::uint32_t> matchIndex;
            std::vector<std::size_t> offset; // trackCount + 1
        };
        TrackCandidateIndex triIndex;
        {
            std::vector<std::size_t> counts(trackCount, 0);
            for (const std::size_t pairIndex : pairRank) {
                const VerifiedPair& pair = pairs[pairIndex];
                for (std::size_t index = 0; index < pair.firstIndices.size(); ++index) {
                    const int firstTrack = trackOfFlat[
                        flatIndex(pair.first, pair.firstIndices[index])];
                    const int secondTrack = trackOfFlat[
                        flatIndex(pair.second, pair.secondIndices[index])];
                    if (firstTrack >= 0 && firstTrack == secondTrack) {
                        ++counts[static_cast<std::size_t>(firstTrack)];
                    }
                }
            }
            triIndex.offset.assign(trackCount + 1, 0);
            for (std::size_t track = 0; track < trackCount; ++track) {
                triIndex.offset[track + 1] = triIndex.offset[track] + counts[track];
            }
            const std::size_t total = triIndex.offset[trackCount];
            triIndex.pairIndex.resize(total);
            triIndex.matchIndex.resize(total);
            std::vector<std::size_t> cursor(triIndex.offset.begin(),
                                            triIndex.offset.end() - 1);
            for (const std::size_t pairIndex : pairRank) {
                const VerifiedPair& pair = pairs[pairIndex];
                for (std::size_t index = 0; index < pair.firstIndices.size(); ++index) {
                    const int firstTrack = trackOfFlat[
                        flatIndex(pair.first, pair.firstIndices[index])];
                    const int secondTrack = trackOfFlat[
                        flatIndex(pair.second, pair.secondIndices[index])];
                    if (firstTrack >= 0 && firstTrack == secondTrack) {
                        const std::size_t track = static_cast<std::size_t>(firstTrack);
                        const std::size_t position = cursor[track]++;
                        triIndex.pairIndex[position] =
                            static_cast<std::uint32_t>(pairIndex);
                        triIndex.matchIndex[position] =
                            static_cast<std::uint32_t>(index);
                    }
                }
            }
        }

        for (std::size_t seedTry = 0; seedTry < seedTries; ++seedTry) {
        model.points.clear();
        for (SfmImage& image : model.images) {
            image.registered = false;
        }
        const std::size_t seed = pairRank[seedTry];
        const VerifiedPair& seedPair = pairs[seed];
        model.images[seedPair.first].registered = true;
        model.images[seedPair.first].registrationSequence = 0;
        model.images[seedPair.first].camera.worldToCamera = Rigid3{identity3(), {0.0, 0.0, 0.0}};
        model.images[seedPair.second].registered = true;
        model.images[seedPair.second].registrationSequence = 1;
        model.images[seedPair.second].camera.worldToCamera = seedPair.worldToCameraSecond;

        std::vector<int> pointOfTrack(trackCount, -1);
        std::vector<char> trackCulled(trackCount, 0); // set when BA culls the track's point
        // A point may only be seeded by a directly verified pair whose two images are both
        // registered, and only when the triangulated point is in front of both cameras and
        // reprojects inside the two-view inlier threshold in both views.
        const double maxSeedReprojectionPx = 2.0 * options.twoView.inlierPixelThreshold;
        // triIndex (built once per candidate above) is shared by every seed attempt.
        auto triangulateTrack = [&](std::size_t trackIndex,
                                     std::size_t excludeImage = static_cast<std::size_t>(-1)) {
            if (pointOfTrack[trackIndex] >= 0 || trackCulled[trackIndex] != 0) {
                return;
            }
            // Candidate (pair, match) pairs with both views registered, strongest first; the
            // track is triangulated from the BEST-CONDITIONED one (largest triangulation
            // angle among candidates passing the same chirality/reprojection gates), so a
            // single weakly-conditioned or wrong verified edge cannot poison the point.
            struct Candidate {
                std::size_t pairIndex;
                std::size_t matchIndex;
                Vec3 world;
                double angleDeg;
            };
            std::vector<Candidate> candidates;
            auto tryCandidate = [&](std::size_t pairIndex, const VerifiedPair& pair,
                                    std::size_t index) {
                const SfmImage& firstImage = model.images[pair.first];
                const SfmImage& secondImage = model.images[pair.second];
                const FeaturePoint& firstPoint =
                    output.features[pair.first].keypoints[pair.firstIndices[index]];
                const FeaturePoint& secondPoint =
                    output.features[pair.second].keypoints[pair.secondIndices[index]];
                Vec3 world;
                if (!triangulatePoint(firstImage.camera.intrinsics,
                                      firstImage.camera.worldToCamera,
                                      secondImage.camera.intrinsics,
                                      secondImage.camera.worldToCamera, {firstPoint.x, firstPoint.y},
                                      {secondPoint.x, secondPoint.y}, world)) {
                    return false;
                }
                const Vec3 inFirst = firstImage.camera.worldToCamera.apply(world);
                const Vec3 inSecond = secondImage.camera.worldToCamera.apply(world);
                if (inFirst.z <= 1e-6 || inSecond.z <= 1e-6) {
                    return false;
                }
                const ProjectedPoint projectedFirst = project(firstImage.camera, world);
                const ProjectedPoint projectedSecond = project(secondImage.camera, world);
                if (!projectedFirst.valid || !projectedSecond.valid) {
                    return false;
                }
                const double errorFirst = std::hypot(projectedFirst.u - firstPoint.x,
                                                     projectedFirst.v - firstPoint.y);
                const double errorSecond = std::hypot(projectedSecond.u - secondPoint.x,
                                                      projectedSecond.v - secondPoint.y);
                if (errorFirst > maxSeedReprojectionPx || errorSecond > maxSeedReprojectionPx) {
                    return false;
                }
                const Vec3 secondCenter =
                    transpose(secondImage.camera.worldToCamera.rotation) *
                    (-1.0 * secondImage.camera.worldToCamera.translation);
                const Vec3 rayFirst = normalized(world);
                const Vec3 raySecond = normalized(world - secondCenter);
                const double cosine =
                    std::min(1.0, std::max(-1.0, dot(rayFirst, raySecond)));
                candidates.push_back({pairIndex, index, world,
                                      std::acos(cosine) * 180.0 / 3.14159265358979323846});
                return true;
            };
            auto collectCandidates = [&](bool excludeNewImage) {
                // Ordered index path: the entries are exactly the matches whose
                // two endpoints map to this track, in pairRank and in-pair match order.
                // No pre-cap; the same pair-level filters and eight-accepted cap apply.
                std::size_t position = triIndex.offset[trackIndex];
                const std::size_t end = triIndex.offset[trackIndex + 1];
                while (position < end) {
                    if (candidates.size() >= 8) {
                        break;
                    }
                    const std::size_t pairIndex = triIndex.pairIndex[position];
                    const VerifiedPair& pair = pairs[pairIndex];
                    if (!model.images[pair.first].registered ||
                        !model.images[pair.second].registered) {
                        while (position < end && triIndex.pairIndex[position] == pairIndex) {
                            ++position;
                        }
                        continue;
                    }
                    if (excludeNewImage && excludeImage != static_cast<std::size_t>(-1) &&
                        (pair.first == excludeImage || pair.second == excludeImage)) {
                        while (position < end && triIndex.pairIndex[position] == pairIndex) {
                            ++position;
                        }
                        continue;
                    }
                    while (position < end && triIndex.pairIndex[position] == pairIndex) {
                        const std::size_t index = triIndex.matchIndex[position];
                        const bool accepted = tryCandidate(pairIndex, pair, index);
                        ++position;
                        if (accepted && candidates.size() >= 8) {
                            break;
                        }
                    }
                }
            };
            collectCandidates(true);
            if (candidates.empty()) {
                collectCandidates(false); // fallback: no established pair exists for this track
            }
            std::size_t bestCandidate = 0;
            for (std::size_t c = 1; c < candidates.size(); ++c) {
                if (candidates[c].angleDeg > candidates[bestCandidate].angleDeg) {
                    bestCandidate = c;
                }
            }
            if (!candidates.empty()) {
                const Candidate& chosen = candidates[bestCandidate];
                const VerifiedPair& pair = pairs[chosen.pairIndex];
                const std::size_t index = chosen.matchIndex;
                {
                    const SfmImage& firstImage = model.images[pair.first];
                    const SfmImage& secondImage = model.images[pair.second];
                    const FeaturePoint& firstPoint =
                        output.features[pair.first].keypoints[pair.firstIndices[index]];
                    const FeaturePoint& secondPoint =
                        output.features[pair.second].keypoints[pair.secondIndices[index]];
                    (void)firstPoint;
                    (void)secondPoint;
                    SfmPoint point;
                    point.position = chosen.world;
                    for (const auto& observation : trackList[trackIndex]) {
                        if (!model.images[observation.first].registered) {
                            continue;
                        }
                        // A third view only joins the point when it actually reprojects onto
                        // its own keypoint; invalid observations are not added.
                        const SfmImage& observer = model.images[observation.first];
                        const FeaturePoint& keypoint =
                            output.features[observation.first].keypoints[observation.second];
                        const ProjectedPoint projected = project(observer.camera, chosen.world);
                        if (!projected.valid) {
                            continue;
                        }
                        if (std::hypot(projected.u - keypoint.x, projected.v - keypoint.y) >
                            maxSeedReprojectionPx) {
                            continue;
                        }
                        point.observations.push_back({observer.id, observation.second});
                    }
                    if (point.observations.size() >= 2) {
                        pointOfTrack[trackIndex] = static_cast<int>(model.points.size());
                        model.points.push_back(std::move(point));
                        return;
                    }
                }
            }
        };

        // triIndex was built once per candidate before the seed loop (see above);
        // per-seed builders previously recomputed the identical index for every seed.
        for (std::size_t track = 0; track < trackCount; ++track) {
            triangulateTrack(track);
        }
        run.seedPair = output.features[seedPair.first].name + "-" +
                       output.features[seedPair.second].name;
        for (std::size_t track = 0; track < trackCount; ++track) {
            if (pointOfTrack[track] >= 0) {
                ++run.seedUsablePoints;
            }
        }
        if (run.seedUsablePoints == 0) {
            // No meaningful seed support from this seed: try the next one.
            continue;
        }

        auto runBundle = [&]() {
            const auto start = Clock::now();
            const BaResult result =
                bundleAdjust(model.images, model.points, buildObservations(), options.ba);
            run.bundleSeconds += secondsSince(start);
            return result;
        };
        // Point culling after BA: a track merged through a wrong two-view edge produces a
        // 3D point whose reprojection error stays high no matter how the poses move. Such
        // points are marked unusable (pointOfTrack = -1) so PnP and the support counts never
        // consume them; they stay in the model for the record but cannot corrupt registration.
        auto cullBadPoints = [&](double maxMeanReprojectionPx) {
            for (std::size_t track = 0; track < trackCount; ++track) {
                const int pointIndex = pointOfTrack[track];
                if (pointIndex < 0) {
                    continue;
                }
                const SfmPoint& point = model.points[static_cast<std::size_t>(pointIndex)];
                double sum = 0.0;
                std::size_t counted = 0;
                for (const TrackObservation& observation : point.observations) {
                    const auto imageFound = imageIndexById.find(observation.imageId);
                    if (imageFound == imageIndexById.end()) {
                        continue;
                    }
                    const std::size_t imageIndex = imageFound->second;
                    if (!model.images[imageIndex].registered) {
                        continue;
                    }
                    const FeaturePoint& keypoint =
                        output.features[imageIndex].keypoints[observation.keypointIndex];
                    const ProjectedPoint projected =
                        project(model.images[imageIndex].camera, point.position);
                    if (!projected.valid) {
                        continue;
                    }
                    const double dx = projected.u - keypoint.x;
                    const double dy = projected.v - keypoint.y;
                    sum += std::sqrt(dx * dx + dy * dy);
                    ++counted;
                }
                if (counted >= 2 && sum / static_cast<double>(counted) > maxMeanReprojectionPx) {
                    pointOfTrack[track] = -1;
                    trackCulled[track] = 1;
                }
            }
        };

        runBundle();
        cullBadPoints(6.0);

        // --- register the remaining views ---
        const auto registrationStart = Clock::now();
        std::unordered_map<std::size_t, std::size_t> trackByRoot;
        for (std::size_t track = 0; track < trackCount; ++track) {
            const std::size_t root = unionFind.find(
                flatIndex(trackList[track][0].first, trackList[track][0].second));
            trackByRoot[root] = track;
        }
        // 2D-3D correspondence count of every unregistered view, so each round tries the
        // best-supported view first (input-derived ordering, deterministic).
        // Local keypoint ids matched to a REGISTERED view by a directly verified pair.
        // Rebuilt each round because the registered set grows.
        // Adjacency form of the same scan: pairsByImage[image] lists exactly the pairs
        // involving that image, in pairs order, so directFlatsOf sets identical flags
        // without scanning every pair for every image in every round.
        std::vector<std::vector<const VerifiedPair*>> pairsByImage(imageCount);
        for (const VerifiedPair& pair : pairs) {
            pairsByImage[pair.first].push_back(&pair);
            pairsByImage[pair.second].push_back(&pair);
        }
        auto directFlatsOf = [&](std::size_t imageIndex) {
            std::vector<char> direct(output.features[imageIndex].keypoints.size(), 0);

            for (const VerifiedPair* pairPtr : pairsByImage[imageIndex]) {
                const VerifiedPair& pair = *pairPtr;
                const bool first = pair.first == imageIndex;
                if (!model.images[first ? pair.second : pair.first].registered) {
                    continue;
                }
                const auto& indices = first ? pair.firstIndices : pair.secondIndices;
                for (const auto keypoint : indices) {
                    direct[keypoint] = 1;
                }
            }
            return direct;
        };
        // Generation-stamped point claims replacing per-call unordered_set allocations:
        // claimPoint(pointIndex) returns true exactly once per generation, in the same
        // keypoint order as the previous insert-into-set checks. Generations are bounded
        // by (rounds x images x candidates x seeds), far below INT_MAX; the stamp vector
        // only grows to the largest point index claimed.
        std::vector<int> pointSeen;
        int pointSeenGeneration = 0;
        auto claimPoint = [&](int pointIndex) {
            const int generation = pointSeenGeneration;
            if (static_cast<std::size_t>(pointIndex) >= pointSeen.size()) {
                pointSeen.resize(static_cast<std::size_t>(pointIndex) + 1, 0);
            }
            int& seen = pointSeen[static_cast<std::size_t>(pointIndex)];
            if (seen == generation) {
                return false;
            }
            seen = generation;
            return true;
        };
        // Number of OTHER registered observers of one track (multi-view corroboration).
        auto otherRegisteredObservers = [&](std::size_t track, std::size_t candidate) {
            int count = 0;
            for (const auto& observation : trackList[track]) {
                if (observation.first != candidate &&
                    model.images[observation.first].registered) {
                    ++count;
                }
            }
            return count;
        };
        auto correspondenceCount = [&](std::size_t imageIndex) {
            const auto direct = directFlatsOf(imageIndex);
            std::size_t count = 0;
            ++pointSeenGeneration;
            // trackOfFlatFull[flat] is exactly the track the previous
            // trackByRoot[find(flat)] lookup resolved to (or -1): same gate, no find/hash.
            for (std::size_t keypoint = 0;
                 keypoint < output.features[imageIndex].keypoints.size(); ++keypoint) {
                if (direct[keypoint] == 0) {
                    continue;
                }
                const int track = trackOfFlatFull[flatIndex(imageIndex, keypoint)];
                if (track < 0) {
                    continue;
                }
                if (trackCulled[static_cast<std::size_t>(track)] != 0) {
                    continue;
                }
                if (options.pnpRequireMultiviewSupport &&
                    otherRegisteredObservers(static_cast<std::size_t>(track), imageIndex) <
                        options.pnpMinCorroboratingViews) {
                    continue;
                }
                const int pointIndex = pointOfTrack[static_cast<std::size_t>(track)];
                if (pointIndex < 0 || !claimPoint(pointIndex)) {
                    continue;
                }
                ++count;
            }
            return count;
        };
        for (int round = 0; round < options.maximumRegistrationRounds; ++round) {
            trace("round-begin", static_cast<std::size_t>(round), imageCount);
            bool registeredAny = false;
            std::vector<std::pair<std::size_t, std::size_t>> pending; // (support, image)
            for (std::size_t imageIndex = 0; imageIndex < imageCount; ++imageIndex) {
                if (model.images[imageIndex].registered) {
                    continue;
                }
                pending.push_back({correspondenceCount(imageIndex), imageIndex});
            }
            std::sort(pending.begin(), pending.end(),
                      [](const std::pair<std::size_t, std::size_t>& a,
                         const std::pair<std::size_t, std::size_t>& b) {
                          if (a.first != b.first) {
                              return a.first > b.first;
                          }
                          return a.second < b.second;
                      });
            for (const auto& entry : pending) {
                const std::size_t imageIndex = entry.second;
                if (model.images[imageIndex].registered) {
                    continue;
                }
                if (entry.first < static_cast<std::size_t>(options.pnp.minimumInliers)) {
                    continue;
                }
                // 2D-3D correspondences: keypoints of this image matched into tracks. Each 3D
                // point is used at most once, so a conflicted root cannot duplicate a support
                // point in the PnP input.
                std::vector<Vec3> pointCloud;
                std::vector<Vec2> pixels;
                std::vector<std::uint32_t> keypointOfCorrespondence;
                std::vector<int> pointOfCorrespondence;
                ++pointSeenGeneration;
                const auto direct = directFlatsOf(imageIndex);
                for (std::size_t keypoint = 0;
                     keypoint < output.features[imageIndex].keypoints.size(); ++keypoint) {
                    if (direct[keypoint] == 0) {
                        continue;
                    }
                    // trackOfFlatFull resolves the same track as the previous
                    // trackByRoot[find(flat)] lookup (see correspondenceCount).
                    const int track = trackOfFlatFull[flatIndex(imageIndex, keypoint)];
                    if (track < 0) {
                        continue;
                    }
                    if (trackCulled[static_cast<std::size_t>(track)] != 0) {
                        continue;
                    }
                    if (options.pnpRequireMultiviewSupport &&
                        otherRegisteredObservers(static_cast<std::size_t>(track), imageIndex) <
                            options.pnpMinCorroboratingViews) {
                        continue;
                    }
                    const int pointIndex = pointOfTrack[static_cast<std::size_t>(track)];
                    if (pointIndex < 0) {
                        continue;
                    }
                    if (!claimPoint(pointIndex)) {
                        continue;
                    }
                    const FeaturePoint& feature =
                        output.features[imageIndex].keypoints[keypoint];
                    pointCloud.push_back(
                        model.points[static_cast<std::size_t>(pointIndex)].position);
                    pixels.push_back({feature.x, feature.y});
                    keypointOfCorrespondence.push_back(static_cast<std::uint32_t>(keypoint));
                    pointOfCorrespondence.push_back(pointIndex);
                }
                if (pointCloud.size() < static_cast<std::size_t>(options.pnp.minimumInliers)) {
                    continue;
                }
                const PnpResult pnp =
                    options.pnpSolver == PnpSolver::OpenCVMinimal
                        ? solvePnPRobustOpencv(model.images[imageIndex].camera.intrinsics,
                                               pointCloud, pixels, options.pnp)
                        : solvePnP(model.images[imageIndex].camera.intrinsics, pointCloud, pixels,
                                   options.pnp);
                if (options.debugLog != nullptr) {
                    std::size_t inliers = 0;
                    for (const char flag : pnp.inliers) {
                        if (flag != 0) {
                            ++inliers;
                        }
                    }
                    emitDebugLine(options, "pnp focal " + std::to_string(focalFactor) + " " +
                                        model.images[imageIndex].name + " corr " +
                                        std::to_string(pointCloud.size()) + " ok " +
                                        (pnp.ok ? "1" : "0") + " inliers " +
                                        std::to_string(inliers) + " " + pnp.rejection);
                }
                if (!pnp.ok) {
                    run.skippedImages.push_back(model.images[imageIndex].name + ": " +
                                                pnp.rejection);
                    continue;
                }
                // Transactional acceptance: apply the trial registration (pose, appended
                // inlier observations, newly triangulated tracks), then run the bundle
                // adjustment. If BA rejects the trial (e.g. a model point ends up behind
                // the new camera), roll back to the last accepted state - the dubious
                // trial must never contaminate accepted tracks or crash the run.
                const std::size_t pointsBefore = model.points.size();
                std::vector<std::pair<int, std::size_t>> appendedObservations;
                std::vector<int> newlyTriangulated;
                model.images[imageIndex].registered = true;
                model.images[imageIndex].registrationSequence = registrationCounter++;
                model.images[imageIndex].camera.worldToCamera = pnp.pose;
                // Append the PnP inliers to the existing tracks, so later triangulation, the
                // bundle adjustment and the export all see the new observations.
                for (std::size_t correspondence = 0;
                     correspondence < pointOfCorrespondence.size(); ++correspondence) {
                    if (correspondence >= pnp.inliers.size() || pnp.inliers[correspondence] == 0) {
                        continue;
                    }
                    SfmPoint& point =
                        model.points[static_cast<std::size_t>(pointOfCorrespondence[correspondence])];
                    const std::uint64_t imageId = model.images[imageIndex].id;
                    bool present = false;
                    for (const TrackObservation& observation : point.observations) {
                        if (observation.imageId == imageId) {
                            present = true;
                            break;
                        }
                    }
                    if (!present) {
                        appendedObservations.push_back(
                            {pointOfCorrespondence[correspondence], point.observations.size()});
                        point.observations.push_back(
                            {imageId, keypointOfCorrespondence[correspondence]});
                    }
                }
                // Triangulate the tracks that now have a second registered observation.
                for (std::size_t track = 0; track < trackCount; ++track) {
                    if (pointOfTrack[track] >= 0) {
                        continue;
                    }
                    bool hasNew = false;
                    for (const auto& observation : trackList[track]) {
                        if (observation.first == imageIndex) {
                            hasNew = true;
                        }
                    }
                    if (hasNew) {
                        newlyTriangulated.push_back(static_cast<int>(track));
                        // Deferred influence (opt-in): triangulate the new track without the
                        // freshly registered camera when an established pair exists.
                        triangulateTrack(
                            track, options.deferredTriangulation ? imageIndex
                                                                 : static_cast<std::size_t>(-1));
                    }
                }
                bool trialAccepted = true;
                try {
                    runBundle();
                } catch (const std::exception& error) {
                    trialAccepted = false;
                    run.skippedImages.push_back(model.images[imageIndex].name +
                                                ": bundle adjustment rejected the trial pose (" +
                                                error.what() + "), rolled back");
                }
                if (!trialAccepted) {
                    for (const auto& entry : appendedObservations) {
                        model.points[static_cast<std::size_t>(entry.first)].observations.resize(
                            entry.second);
                    }
                    for (const int track : newlyTriangulated) {
                        pointOfTrack[static_cast<std::size_t>(track)] = -1;
                    }
                    model.points.resize(pointsBefore);
                    model.images[imageIndex].registered = false;
                    continue;
                }
                registeredAny = true;
                cullBadPoints(6.0);
            }
            if (!registeredAny) {
                break;
            }
        }
        run.registrationSeconds += secondsSince(registrationStart);

        runBundle();
        {
            int registeredNow = 0;
            for (const SfmImage& image : model.images) {
                if (image.registered) {
                    ++registeredNow;
                }
            }
            if (registeredNow > bestRegistered ||
                (registeredNow == bestRegistered &&
                 static_cast<int>(model.points.size()) > bestSeedUsable)) {
                bestRegistered = registeredNow;
                bestSeedUsable = static_cast<int>(model.points.size());
                bestModel = model;
                bestSeedPair = run.seedPair;
                bestPointOfTrack = pointOfTrack;
                bestTrackCulled = trackCulled;
                bestSupport.assign(imageCount, 0);
                for (std::size_t i = 0; i < imageCount; ++i) {
                    bestSupport[i] = correspondenceCount(i);
                }
            }
        }
        seedResults.push_back({model, pointOfTrack, trackCulled});
        if (seedTry == 0) {
            sharedTracks.trackList = trackList;
            sharedTracks.trackOfFlat = trackOfFlat;
            sharedTracks.trackByRoot = trackByRoot;
            sharedTracks.unionFind = unionFind;
        }
        } // seedTry loop
        } // focal track storage
        model = bestModel;
        run.seedPair = bestSeedPair;
        std::vector<int> pointOfTrack = bestPointOfTrack;
        std::vector<char> trackCulled = bestTrackCulled;
        // --- merge overlapping seed submaps (robust camera growth) ---
        // Each seed grew its own connected submap from the same verified graph. Two seeds
        // whose live tracks overlap in shared triangulated 3D points are aligned by a
        // similarity (Horn + RANSAC) estimated from those shared observations ONLY - the
        // scale comes from input-derived evidence, never from composing unit-baseline
        // translations - and the second submap's cameras and points are joined into the
        // first, followed by a full bundle adjustment. A merge is rejected (fail-closed)
        // when the shared support is too small, the similarity is degenerate, or a newly
        // added view has fewer consistent 2D-3D observations than the PnP gate after BA.
        if (seedResults.size() > 1 && !sharedTracks.trackList.empty()) {
            const std::size_t trackCountS = sharedTracks.trackList.size();
            std::unordered_map<std::uint64_t, std::size_t> imageIndexOfId;
            for (std::size_t i = 0; i < model.images.size(); ++i) {
                imageIndexOfId[model.images[i].id] = i;
            }
            auto registeredOf = [](const SfmModel& m) {
                int count = 0;
                for (const SfmImage& image : m.images) {
                    if (image.registered) {
                        ++count;
                    }
                }
                return count;
            };
            auto observationsOf = [&](const SfmModel& m) {
                std::vector<BaObservation> observations;
                for (std::size_t pointIndex = 0; pointIndex < m.points.size(); ++pointIndex) {
                    for (const TrackObservation& observation : m.points[pointIndex].observations) {
                        const auto found = imageIndexOfId.find(observation.imageId);
                        if (found == imageIndexOfId.end()) {
                            continue;
                        }
                        const FeaturePoint& keypoint =
                            output.features[found->second].keypoints[observation.keypointIndex];
                        observations.push_back({found->second, pointIndex, {keypoint.x, keypoint.y}});
                    }
                }
                return observations;
            };
            // Direct verified matches to a registered view, resolved to live 3D points.
            auto supportOf = [&](const SfmModel& m, const std::vector<int>& pot,
                                 const std::vector<char>& culled, std::size_t imageIndex) {
                std::unordered_set<std::size_t> direct;
                for (const VerifiedPair& pair : pairs) {
                    const bool firstIsX = pair.first == imageIndex;
                    const bool secondIsX = pair.second == imageIndex;
                    if (!firstIsX && !secondIsX) {
                        continue;
                    }
                    const std::size_t partner = firstIsX ? pair.second : pair.first;
                    if (!m.images[partner].registered) {
                        continue;
                    }
                    for (std::size_t k = 0; k < pair.firstIndices.size(); ++k) {
                        if (firstIsX) {
                            direct.insert(flatIndex(pair.first, pair.firstIndices[k]));
                        } else {
                            direct.insert(flatIndex(pair.second, pair.secondIndices[k]));
                        }
                    }
                }
                std::size_t count = 0;
                std::unordered_set<int> usedPoints;
                for (std::size_t keypoint = 0;
                     keypoint < output.features[imageIndex].keypoints.size(); ++keypoint) {
                    if (direct.count(flatIndex(imageIndex, keypoint)) == 0) {
                        continue;
                    }
                    const std::size_t root = sharedTracks.unionFind.find(
                        flatIndex(imageIndex, keypoint));
                    const auto found = sharedTracks.trackByRoot.find(root);
                    if (found == sharedTracks.trackByRoot.end()) {
                        continue;
                    }
                    const std::size_t track = found->second;
                    if (culled[track] != 0) {
                        continue;
                    }
                    const int pointIndex = pot[track];
                    if (pointIndex < 0 || !usedPoints.insert(pointIndex).second) {
                        continue;
                    }
                    ++count;
                }
                return count;
            };
            std::vector<std::size_t> order(seedResults.size());
            std::iota(order.begin(), order.end(), std::size_t{0});
            std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
                const int ra = registeredOf(seedResults[a].model);
                const int rb = registeredOf(seedResults[b].model);
                if (ra != rb) {
                    return ra > rb;
                }
                return a < b;
            });
            for (const std::size_t seedIndex : order) {
                const SeedResult& other = seedResults[seedIndex];
                if (registeredOf(other.model) <= 0) {
                    continue;
                }
                // Shared live tracks give 3D-3D correspondences (other seed -> this model).
                std::vector<Vec3> src, dst;
                for (std::size_t t = 0; t < trackCountS; ++t) {
                    const int pa = pointOfTrack[t];
                    const int pb = other.pointOfTrack[t];
                    if (pa < 0 || pb < 0) {
                        continue;
                    }
                    if (trackCulled[t] != 0 || other.trackCulled[t] != 0) {
                        continue;
                    }
                    src.push_back(other.model.points[static_cast<std::size_t>(pb)].position);
                    dst.push_back(model.points[static_cast<std::size_t>(pa)].position);
                }
                if (options.debugLog != nullptr) {
                    emitDebugLine(options, "submap merge seed " + std::to_string(seedIndex) +
                                        " shared live tracks " + std::to_string(src.size()) +
                                        " (min " +
                                        std::to_string(options.submapMergeMinSharedTracks) + ")");
                }
                if (static_cast<int>(src.size()) < options.submapMergeMinSharedTracks) {
                    continue;
                }
                Vec3 centroid{0.0, 0.0, 0.0};
                for (const Vec3& p : dst) {
                    centroid = centroid + p;
                }
                centroid = centroid * (1.0 / static_cast<double>(dst.size()));
                double spread = 0.0;
                for (const Vec3& p : dst) {
                    spread += dot(p - centroid, p - centroid);
                }
                spread = std::sqrt(spread / static_cast<double>(dst.size()));
                const double threshold = std::max(1e-9, 0.05 * spread);
                Similarity3 sim;
                std::vector<char> simInliers;
                if (!estimateSimilarity3(src, dst, threshold,
                                         std::max(20, static_cast<int>(src.size()) / 2), 512,
                                         sim, simInliers)) {
                    if (options.debugLog != nullptr) {
                        emitDebugLine(options, "submap merge seed " + std::to_string(seedIndex) +
                                            " similarity estimation failed");
                    }
                    continue;
                }
                if (!(sim.scale > 0.25 && sim.scale < 4.0)) {
                    if (options.debugLog != nullptr) {
                        emitDebugLine(options, "submap merge seed " + std::to_string(seedIndex) +
                                            " similarity scale out of range " +
                                            std::to_string(sim.scale));
                    }
                    continue;
                }
                SfmModel merged = model;
                std::vector<int> mergedPOT = pointOfTrack;
                std::vector<char> mergedCulled = trackCulled;
                std::vector<std::size_t> addedImages;
                for (std::size_t i = 0; i < merged.images.size(); ++i) {
                    if (merged.images[i].registered || !other.model.images[i].registered) {
                        continue;
                    }
                    // p_merged = s R p_other + t, so x = R_o p_other + t_o becomes
                    // x = (R_o R^T) p_merged + t_o - (R_o R^T) (t / s).
                    const Rigid3& otherPose = other.model.images[i].camera.worldToCamera;
                    Rigid3 pose;
                    pose.rotation = otherPose.rotation * transpose(sim.rotation);
                    pose.translation =
                        otherPose.translation - pose.rotation * (sim.translation * (1.0 / sim.scale));
                    merged.images[i].registered = true;
                    merged.images[i].camera.worldToCamera = pose;
                    addedImages.push_back(i);
                }
                if (addedImages.empty()) {
                    if (options.debugLog != nullptr) {
                        emitDebugLine(options, "submap merge seed " + std::to_string(seedIndex) +
                                            " adds no new views (other registered " +
                                            std::to_string(registeredOf(other.model)) + ")");
                    }
                    continue;
                }
                for (std::size_t t = 0; t < trackCountS; ++t) {
                    if (mergedPOT[t] >= 0) {
                        continue;
                    }
                    const int pb = other.pointOfTrack[t];
                    if (pb < 0 || other.trackCulled[t] != 0) {
                        continue;
                    }
                    SfmPoint point = other.model.points[static_cast<std::size_t>(pb)];
                    point.position = sim.scale * (sim.rotation * point.position) + sim.translation;
                    std::vector<TrackObservation> keep;
                    for (const TrackObservation& observation : point.observations) {
                        const auto found = imageIndexOfId.find(observation.imageId);
                        if (found != imageIndexOfId.end() && merged.images[found->second].registered) {
                            keep.push_back(observation);
                        }
                    }
                    if (keep.size() < 2) {
                        continue;
                    }
                    point.observations = std::move(keep);
                    mergedPOT[t] = static_cast<int>(merged.points.size());
                    merged.points.push_back(std::move(point));
                }
                (void)bundleAdjust(merged.images, merged.points, observationsOf(merged), options.ba);
                // Fail-closed validation: every newly added view must keep at least the
                // PnP-gate number of consistent 2D-3D observations in the merged frame.
                bool accepted = true;
                for (const std::size_t imageIndex : addedImages) {
                    std::size_t consistent = 0;
                    for (std::size_t pi = 0; pi < merged.points.size(); ++pi) {
                        const SfmPoint& point = merged.points[pi];
                        for (const TrackObservation& observation : point.observations) {
                            const auto found = imageIndexOfId.find(observation.imageId);
                            if (found == imageIndexOfId.end() || found->second != imageIndex) {
                                continue;
                            }
                            const FeaturePoint& keypoint =
                                output.features[imageIndex].keypoints[observation.keypointIndex];
                            const ProjectedPoint projected =
                                project(merged.images[imageIndex].camera, point.position);
                            if (projected.valid &&
                                std::hypot(projected.u - keypoint.x, projected.v - keypoint.y) <=
                                    options.pnp.inlierPixelThreshold) {
                                ++consistent;
                            }
                        }
                    }
                    if (consistent < static_cast<std::size_t>(options.pnp.minimumInliers)) {
                        accepted = false;
                        break;
                    }
                }
                if (!accepted) {
                    if (options.debugLog != nullptr) {
                        emitDebugLine(options, "submap merge seed " + std::to_string(seedIndex) +
                                            " rejected: added view support below the PnP gate");
                    }
                    continue;
                }
                model = std::move(merged);
                pointOfTrack = std::move(mergedPOT);
                trackCulled = std::move(mergedCulled);
                ++run.mergedSubmaps;
                if (options.debugLog != nullptr) {
                    emitDebugLine(options, "submap merge seed " + std::to_string(seedIndex) +
                                        " accepted: registered " + std::to_string(registeredOf(model)));
                }
            }
            if (run.mergedSubmaps > 0) {
                bestSupport.assign(imageCount, 0);
                for (std::size_t i = 0; i < imageCount; ++i) {
                    bestSupport[i] = supportOf(model, pointOfTrack, trackCulled, i);
                }
            }
        }

        // --- opt-in verified same-focal island bridge ---
        // Any block still unregistered after the ordinary seed growth/merge is bootstrapped
        // locally at this same focal and attached only when independent held-out track
        // prediction validates the overlap. The stage is fail-closed and leaves the model
        // untouched on any insufficiency or ambiguity.
        if (options.islandBridge && !sharedTracks.trackList.empty()) {
            const auto bridgeStart = Clock::now();
            run.islandBridge = bridgeUnregisteredIslands(
                model, pointOfTrack, trackCulled, output.features, pairs,
                sharedTracks.trackList, options);
            run.islandBridge.seconds = secondsSince(bridgeStart);
            if (options.debugLog != nullptr) {
                emitDebugLine(options, "island-bridge: " + run.islandBridge.decision);
                for (const std::string& detail : run.islandBridge.details) {
                    emitDebugLine(options, "island-bridge: " + detail);
                }
            }
            if (run.islandBridge.islandsAccepted > 0) {
                auto supportOfModel = [&](std::size_t imageIndex) {
                    std::unordered_set<std::size_t> direct;
                    for (const VerifiedPair& pair : pairs) {
                        const bool firstIsX = pair.first == imageIndex;
                        const bool secondIsX = pair.second == imageIndex;
                        if (!firstIsX && !secondIsX) {
                            continue;
                        }
                        const std::size_t partner = firstIsX ? pair.second : pair.first;
                        if (!model.images[partner].registered) {
                            continue;
                        }
                        if (firstIsX) {
                            for (const std::uint32_t keypoint : pair.firstIndices) {
                                direct.insert(
                                    flatIndex(imageIndex, keypoint));
                            }
                        } else {
                            for (const std::uint32_t keypoint : pair.secondIndices) {
                                direct.insert(
                                    flatIndex(imageIndex, keypoint));
                            }
                        }
                    }
                    std::unordered_set<int> usedPoints;
                    std::size_t count = 0;
                    for (std::size_t keypoint = 0;
                         keypoint < output.features[imageIndex].keypoints.size(); ++keypoint) {
                        if (direct.count(flatIndex(imageIndex, keypoint)) ==
                            0) {
                            continue;
                        }
                        const std::size_t root = sharedTracks.unionFind.find(
                            flatIndex(imageIndex, keypoint));
                        const auto found = sharedTracks.trackByRoot.find(root);
                        if (found == sharedTracks.trackByRoot.end()) {
                            continue;
                        }
                        const std::size_t track = found->second;
                        if (trackCulled[track] != 0) {
                            continue;
                        }
                        const int pointIndex = pointOfTrack[track];
                        if (pointIndex < 0 || !usedPoints.insert(pointIndex).second) {
                            continue;
                        }
                        ++count;
                    }
                    return count;
                };
                bestSupport.assign(imageCount, 0);
                for (std::size_t i = 0; i < imageCount; ++i) {
                    bestSupport[i] = supportOfModel(i);
                }
            }
        }

        if (bestRegistered < 2) {
            run.failure = "every seed pair produced no usable triangulated points (raw matches " +
                          std::to_string(report.rawMatches) + ", verified support " +
                          std::to_string(run.verifiedSupport) + ")";
            run.model = model;
            return run;
        }
        run.seedUsablePoints = bestSeedUsable;

        // --- per-candidate report ---
        model.pairs = pairs;
        model.registeredCount = 0;
        for (std::size_t imageIndex = 0; imageIndex < model.images.size(); ++imageIndex) {
            const SfmImage& image = model.images[imageIndex];
            if (image.registered) {
                ++model.registeredCount;
            } else {
                run.skippedImages.push_back(
                    image.name + ": not registered (2D-3D support " +
                    std::to_string(imageIndex < bestSupport.size() ? bestSupport[imageIndex] : 0) + " < pnp minimum " +
                    std::to_string(options.pnp.minimumInliers) + ")");
            }
        }
        const BaResult stats = reprojectionStats(model.images, model.points, buildObservations());
        model.meanReprojectionError = stats.meanReprojectionError;
        model.medianReprojectionError = stats.medianReprojectionError;
        run.points = static_cast<int>(model.points.size());
        run.imagesRegistered = static_cast<int>(model.registeredCount);
        run.meanReprojection = stats.meanReprojectionError;
        run.medianReprojection = stats.medianReprojectionError;
        {
            double weighted = 0.0;
            double totalSupport = 0.0;
            for (const VerifiedPair& pair : pairs) {
                weighted += static_cast<double>(pair.inlierCount) * pair.meanSampsonError;
                totalSupport += static_cast<double>(pair.inlierCount);
            }
            run.matchedSampson = totalSupport > 0.0 ? weighted / totalSupport : 0.0;
        }
        run.commonScore = scoreCommonValidation(model, output.features, commonSet, 4.0);
        if (options.rankByCommonScore) {
            // Fixed held-out partition of the track observations (every 5th by fixed order);
            // a short BA refit on the train part only, then score the withheld part. This is
            // a post-bootstrap check (bootstrap saw all observations), labeled as such.
            const std::vector<BaObservation> observations = buildObservations();
            std::vector<BaObservation> train;
            std::vector<BaObservation> held;
            for (std::size_t index = 0; index < observations.size(); ++index) {
                if (index % 5 == 0) {
                    held.push_back(observations[index]);
                } else {
                    train.push_back(observations[index]);
                }
            }
            SfmModel trial = model;
            BaOptions quick = options.ba;
            quick.maxIterations = 50;
            (void)bundleAdjust(trial.images, trial.points, train, quick);
            double sum = 0.0;
            for (const BaObservation& observation : held) {
                if (observation.imageIndex >= trial.images.size() ||
                    !trial.images[observation.imageIndex].registered ||
                    observation.pointIndex >= trial.points.size()) {
                    sum += 4.0;
                    continue;
                }
                const ProjectedPoint projected =
                    project(trial.images[observation.imageIndex].camera,
                            trial.points[observation.pointIndex].position);
                double error = 4.0;
                if (projected.valid && projected.depth > minimumCameraDepth) {
                    error = std::min(4.0, std::hypot(projected.u - observation.pixel.x,
                                                    projected.v - observation.pixel.y));
                }
                sum += error;
            }
            run.heldOutTrackPx =
                held.empty() ? 1e30 : sum / static_cast<double>(held.size());
        }
        // Per-point mean reprojection errors for the exported model.
        for (SfmPoint& point : model.points) {
            double sum = 0.0;
            std::size_t counted = 0;
            for (const TrackObservation& observation : point.observations) {
                std::size_t imageIndex = 0;
                for (; imageIndex < model.images.size(); ++imageIndex) {
                    if (model.images[imageIndex].id == observation.imageId) {
                        break;
                    }
                }
                if (imageIndex == model.images.size() || !model.images[imageIndex].registered) {
                    continue;
                }
                const FeaturePoint& keypoint =
                    output.features[imageIndex].keypoints[observation.keypointIndex];
                const ProjectedPoint projected =
                    project(model.images[imageIndex].camera, point.position);
                if (!projected.valid) {
                    continue;
                }
                const double dx = projected.u - keypoint.x;
                const double dy = projected.v - keypoint.y;
                sum += std::sqrt(dx * dx + dy * dy);
                ++counted;
            }
            point.meanReprojectionError = counted > 0 ? sum / static_cast<double>(counted) : 0.0;
        }
        if (model.registeredCount < 2) {
            run.failure = "fewer than two images registered";
        } else if (static_cast<double>(model.registeredCount) <
                   options.minimumRegisteredFraction * static_cast<double>(imageCount)) {
            run.failure = "partial registration: " + std::to_string(model.registeredCount) + " of " +
                          std::to_string(imageCount) + " images";
        }
        run.model = model;
        run.verifiedPairs = pairs;
        trace("candidate-end", static_cast<std::size_t>(model.registeredCount),
              model.points.size(), secondsSince(candidateStart));
        return run;
    };

    // Candidate factors: the configured list (the prior factor is always included); with a
    // single entry the bootstrap degenerates to one run at the prior factor.
    std::vector<double> candidates = options.focalCandidates;
    if (candidates.empty()) {
        candidates.push_back(options.focalPriorFactor);
    }
    if (std::find(candidates.begin(), candidates.end(), options.focalPriorFactor) ==
        candidates.end()) {
        candidates.push_back(options.focalPriorFactor);
    }
    std::sort(candidates.begin(), candidates.end());
    candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());

    CandidateRun best;
    bool haveBest = false;
    std::string firstCandidateException;
    bool anyCandidateCompleted = false;
    // Whole-search accumulators: every evaluated candidate contributes, winner or not.
    // Category totals are sums of per-candidate work; candidatesTotalSeconds is the
    // WALL time of the whole candidate phase (assigned after the loop), because the
    // candidates now evaluate concurrently (see below).
    double candidatesVerificationSeconds = 0.0;
    double candidatesRegistrationSeconds = 0.0;
    double candidatesBundleSeconds = 0.0;
    double candidatesTotalSeconds = 0.0;
    double postCandidateSeconds = 0.0;
    // Per-candidate isolation: each focal hypothesis is an independent run over
    // the same verified graph, so a degenerate candidate that throws in BA/PnP
    // (e.g. a domain error from a behind-camera Jacobian point) must not abort
    // the remaining hypotheses or lose their diagnostics. The failed candidate
    // is recorded with its exception as its failure; if EVERY candidate throws,
    // the first exception is rethrown after the loop (legacy fail-closed abort).
    //
    // The hypotheses are independent: runCandidate reads only const shared
    // inputs (read-only features, raw pairs, shared fundamentals and options)
    // and writes only its own result, and every source of randomness it can
    // reach is a locally seeded generator re-created per call. Evaluating the
    // candidates on a bounded, affinity-aware pool (cap 4 hypotheses, honoring
    // the process affinity mask) therefore returns every CandidateRun
    // bit-identical to the serial loop; qualification, scoring, ranking and
    // diagnostic flushing below stay on this thread in the original candidate
    // order. Nested pair pools inside a candidate share the same budget
    // (innerParallelCap = budget / candidate workers, at least 1), so total
    // threads stay bounded by this pool while a single-candidate configuration
    // keeps its full nested verification parallelism. Each candidate's opt-in
    // trace/debug lines are captured per slot and flushed in candidate order
    // during reassembly, preserving the serial log order.
    struct CandidateSlot {
        CandidateRun run;
        std::string exception;
        bool threw = false;
        double elapsedSeconds = 0.0; // runCandidate wall, excl. qualification
        std::vector<CapturedDiagnosticLine> diagnosticLines;
    };
    std::vector<CandidateSlot> candidateSlots(candidates.size());
    const std::size_t candidateBudget = poolWorkerCount(4);
    const std::size_t candidateWorkers =
        std::min(candidates.size(), candidateBudget);
    const std::size_t innerCap =
        std::max<std::size_t>(1, candidateBudget / std::max<std::size_t>(1, candidateWorkers));
    const auto candidatesPhaseStart = Clock::now();
    runParallelIndexed(
        candidates.size(),
        [&](std::size_t slotIndex) {
            CandidateSlot& slot = candidateSlots[slotIndex];
            struct ThreadStateGuard {
                ~ThreadStateGuard()
                {
                    innerParallelCap = 0;
                    diagnosticCapture = nullptr;
                }
            } guard;
            (void)guard;
            if (traceEnabled() || options.debugLog != nullptr) {
                diagnosticCapture = &slot.diagnosticLines;
            }
            innerParallelCap = innerCap;
            const auto candidateTimerStart = Clock::now();
            try {
                slot.run = runCandidate(candidates[slotIndex]);
            } catch (const std::exception& error) {
                slot.run.focalFactor = candidates[slotIndex];
                slot.run.failure = std::string("candidate threw: ") + error.what();
                slot.exception = error.what();
                slot.threw = true;
            }
            slot.elapsedSeconds = secondsSince(candidateTimerStart);
        },
        4);
    for (std::size_t slotIndex = 0; slotIndex < candidates.size(); ++slotIndex) {
        const double candidate = candidates[slotIndex];
        CandidateSlot& slot = candidateSlots[slotIndex];
        CandidateRun run = std::move(slot.run);
        const double candidateElapsedSeconds = slot.elapsedSeconds;
        if (!slot.threw) {
            anyCandidateCompleted = true;
        } else if (firstCandidateException.empty()) {
            firstCandidateException = slot.exception;
        }
        // Flush this candidate's captured diagnostics in the serial order
        // (trace and debug lines interleaved exactly as emitted).
        for (const CapturedDiagnosticLine& line : slot.diagnosticLines) {
            if (line.trace) {
                std::fprintf(stderr, "%s", line.text.c_str());
                std::fflush(stderr);
            } else if (options.debugLog != nullptr) {
                (*options.debugLog)(line.text);
            }
        }
        if (slot.threw && options.debugLog != nullptr) {
            (*options.debugLog)("focal candidate " + std::to_string(candidate) + " threw: " +
                                slot.exception);
        }
        // Optional whole-camera physical check inside the bounded bootstrap. It is
        // RGB-only (leave-one-camera-out retriangulation and held-out prediction) and is
        // never given reference poses, focal data or truth.
        if ((options.cameraQualifiedSelection || options.cameraQualification ||
             options.cameraQualificationGuard) &&
            run.imagesRegistered >= 3 && run.failure.empty()) {
            const auto qualificationStart = Clock::now();
            const CameraQualificationOptions qualificationOptions =
                cameraGuardQualificationOptions(options.cameraQualificationGuard);
            run.qualification = qualifyCameraModel(
                makeQualificationModel(run.model, output.features),
                qualificationOptions);
            run.qualificationComputed = true;
            run.qualificationSeconds = secondsSince(qualificationStart);
        }
        report.focalCandidateScores.push_back(
            std::to_string(candidate) + ": registered " + std::to_string(run.imagesRegistered) +
            ", pairs " + std::to_string(run.pairsVerified) + ", support " +
            std::to_string(run.verifiedSupport) + ", points " + std::to_string(run.points) +
            ", mean_reproj_px " + std::to_string(run.meanReprojection) +
            ", common_in_sample_med_px " + std::to_string(run.commonScore.medianPx) +
            ", common_p90_px " + std::to_string(run.commonScore.p90Px) +
            ", common_capped_mean_px " + std::to_string(run.commonScore.cappedMeanPx) +
            ", common_penalized " + std::to_string(run.commonScore.penalized) + "/" +
            std::to_string(run.commonScore.total) + ", heldout_track_px " +
            std::to_string(run.heldOutTrackPx) +
            (run.qualificationComputed
                 ? ", qual_pass " + std::to_string(run.qualification.pass ? 1 : 0) +
                       ", qual_failing " + std::to_string(run.qualification.failingFolds) +
                       ", qual_rot_worst " +
                       std::to_string(run.qualification.poseRotationWorstDeg) +
                       ", qual_center_worst " +
                       std::to_string(run.qualification.poseCenterWorstRel)
                 : "") +
            (run.failure.empty() ? "" : ", failure \"" + run.failure + "\""));
        // Ranking is a checkable decision via candidateRankBetter; with
        // --rank-common the fixed-identity common score decides at equal coverage, and
        // with --camera-qualified-select the whole-camera physical check comes first.
        CandidateRankKey runKey;
        runKey.imagesRegistered = run.imagesRegistered;
        runKey.failed = !run.failure.empty();
        runKey.points = run.points;
        runKey.verifiedSupport = run.verifiedSupport;
        runKey.meanReprojection = run.meanReprojection;
        runKey.matchedSampson = run.matchedSampson;
        runKey.commonCappedMeanPx = run.commonScore.cappedMeanPx;
        runKey.commonPenalized = run.commonScore.penalized;
        runKey.heldOutTrackPx = run.heldOutTrackPx;
        runKey.focalFactor = candidate;
        runKey.focalPriorFactor = options.focalPriorFactor;
        runKey.qualificationComputed = run.qualificationComputed;
        runKey.qualificationPass = run.qualification.pass;
        runKey.qualificationAbstain = run.qualificationComputed ? run.qualification.abstain
                                                                : true;
        runKey.qualificationFailingFolds = run.qualification.failingFolds;
        runKey.qualificationWorstRotationDeg =
            run.qualificationComputed ? run.qualification.poseRotationWorstDeg : 1e30;
        runKey.qualificationWorstCenterRel =
            run.qualificationComputed ? run.qualification.poseCenterWorstRel : 1e30;
        runKey.qualificationProjectionP90Px =
            run.qualificationComputed ? run.qualification.projectionP90Px : 1e30;
        CandidateRankKey bestKey;
        bestKey.imagesRegistered = best.imagesRegistered;
        bestKey.failed = !best.failure.empty();
        bestKey.points = best.points;
        bestKey.verifiedSupport = best.verifiedSupport;
        bestKey.meanReprojection = best.meanReprojection;
        bestKey.matchedSampson = best.matchedSampson;
        bestKey.commonCappedMeanPx = best.commonScore.cappedMeanPx;
        bestKey.commonPenalized = best.commonScore.penalized;
        bestKey.heldOutTrackPx = best.heldOutTrackPx;
        bestKey.focalFactor = best.focalFactor;
        bestKey.focalPriorFactor = options.focalPriorFactor;
        bestKey.qualificationComputed = best.qualificationComputed;
        bestKey.qualificationPass = best.qualification.pass;
        bestKey.qualificationAbstain = best.qualificationComputed ? best.qualification.abstain
                                                                  : true;
        bestKey.qualificationFailingFolds = best.qualification.failingFolds;
        bestKey.qualificationWorstRotationDeg =
            best.qualificationComputed ? best.qualification.poseRotationWorstDeg : 1e30;
        bestKey.qualificationWorstCenterRel =
            best.qualificationComputed ? best.qualification.poseCenterWorstRel : 1e30;
        bestKey.qualificationProjectionP90Px =
            best.qualificationComputed ? best.qualification.projectionP90Px : 1e30;
        const bool better = !haveBest || candidateRankBetter(
                                             runKey, bestKey,
                                             options.rankByCommonScore ||
                                                 options.cameraQualifiedSelection,
                                             options.cameraQualifiedSelection,
                                             options.rankByReprojection);
        // Whole-search accounting: record this candidate (winner, loser or thrown)
        // before the ranking move below can discard it.
        {
            FocalCandidateTiming timing;
            timing.focalFactor = candidate;
            timing.verificationSeconds = run.verificationSeconds;
            timing.registrationSeconds = run.registrationSeconds;
            timing.bundleSeconds = run.bundleSeconds;
            timing.qualificationSeconds = run.qualificationSeconds;
            // Per-candidate wall (its own elapsed time; under concurrency the
            // entries sum to total candidate WORK, not phase wall).
            timing.totalSeconds = candidateElapsedSeconds + run.qualificationSeconds;
            timing.imagesRegistered = run.imagesRegistered;
            timing.failed = !run.failure.empty();
            timing.failure = run.failure;
            candidatesVerificationSeconds += timing.verificationSeconds;
            candidatesRegistrationSeconds += timing.registrationSeconds;
            candidatesBundleSeconds += timing.bundleSeconds;
            report.focalCandidateTimings.push_back(std::move(timing));
        }
        if (better) {
            best = std::move(run);
            haveBest = true;
        }
    }
    // Candidate phase wall (concurrent evaluation + in-order reassembly). The
    // pair-refit rebuild below adds its own wall to this total.
    candidatesTotalSeconds = secondsSince(candidatesPhaseStart);
    if (!anyCandidateCompleted && !firstCandidateException.empty()) {
        // Every focal hypothesis threw: preserve the legacy fail-closed abort
        // (no model, exception surfaced by the app layer) instead of publishing
        // an empty synthesized candidate.
        throw std::runtime_error(firstCandidateException);
    }

    // --- opt-in RGB-only multi-view pair-refit acceptance ---
    // The bootstrap deliberately kept the verified baseline poses. The raw refit proposals
    // are now scored against independent third-view tracks on the winning model, and only
    // accepted proposals are rebuilt through the SAME incremental path. The rebuilt model
    // must also pass a whole-model guard; otherwise the verified baseline is retained.
    if (options.pairRefitMultiview && haveBest && best.imagesRegistered >= 3 &&
        best.failure.empty()) {
        const auto multiviewStart = Clock::now();
        PairRefitMultiviewReport& refitReport = report.pairRefitMultiview;
        refitReport.enabled = true;
        refitReport.baselineRegistered = best.imagesRegistered;
        refitReport.baselineCommonCappedMeanPx = best.commonScore.cappedMeanPx;
        refitReport.baselineCommonPenalized = best.commonScore.penalized;

        std::vector<SfmImage> proposalImages = best.model.images;
        std::unordered_set<std::uint64_t> verifiedPairKeys;
        verifiedPairKeys.reserve(best.verifiedPairs.size());
        for (const VerifiedPair& pair : best.verifiedPairs) {
            verifiedPairKeys.insert((static_cast<std::uint64_t>(pair.first) << 32) |
                                    static_cast<std::uint64_t>(pair.second));
        }
        VerificationRun proposalRun =
            verifyAtFocal(proposalImages, true, &verifiedPairKeys);
        // Map endpoints to the bootstrap's verified pair order. The proposal pass uses the
        // same deterministic raw-match order and the same verifier, so every proposed pair
        // that the bootstrap accepted has a matching endpoint key.
        auto pairKey = [](std::size_t first, std::size_t second) {
            return (static_cast<std::uint64_t>(first) << 32) |
                   static_cast<std::uint64_t>(second);
        };
        std::unordered_map<std::uint64_t, std::size_t> bestPairByEndpoints;
        bestPairByEndpoints.reserve(best.verifiedPairs.size());
        for (std::size_t index = 0; index < best.verifiedPairs.size(); ++index) {
            const VerifiedPair& pair = best.verifiedPairs[index];
            bestPairByEndpoints[pairKey(pair.first, pair.second)] = index;
        }

        RefitMultiViewOptions refitOptions;
        std::vector<VerifiedPair> selectedPairs = best.verifiedPairs;
        int accepted = 0;
        int rejected = 0;
        int insufficient = 0;
        int gatePassing = 0;
        int proposals = 0;
        int independentTracks = 0;
        int improvedTracks = 0;
        int worsenedTracks = 0;
        double medianImprovement = 0.0;
        int medianImprovementCount = 0;
        for (const RefitProposalPair& proposal : proposalRun.proposals) {
            if (!proposal.available) {
                continue;
            }
            ++proposals;
            if (proposal.gatePasses) {
                ++gatePassing;
            }
            const auto found =
                bestPairByEndpoints.find(pairKey(proposal.pair.first, proposal.pair.second));
            if (found == bestPairByEndpoints.end()) {
                continue;
            }
            const VerifiedPair& baselinePair = best.verifiedPairs[found->second];
            const VerifiedPair scaledProposal = scalePairToModel(best.model, proposal.pair);
            std::vector<RefitTrackEvidence> tracks;
            const RefitEvidenceSummary summary = evaluateRefitTracks(
                best.model, baselinePair, scaledProposal, output.features, refitOptions,
                &tracks);
            const RefitDecision decision =
                decideRefit(proposal.gatePasses, tracks, refitOptions);
            if (decision.accepted) {
                ++accepted;
                selectedPairs[found->second] = scaledProposal;
            } else if (summary.tracks < refitOptions.minimumTracks) {
                ++insufficient;
            } else {
                ++rejected;
            }
            independentTracks += summary.tracks;
            improvedTracks += summary.improved;
            worsenedTracks += summary.worsened;
            medianImprovement +=
                summary.baselineMedianPx - summary.refitMedianPx;
            ++medianImprovementCount;
            refitReport.details.push_back(
                output.features[proposal.pair.first].name + "-" +
                output.features[proposal.pair.second].name + ": " + decision.reason +
                ", pair support " + std::to_string(baselinePair.inlierCount) + " -> " +
                std::to_string(proposal.pair.inlierCount));
        }
        refitReport.proposals = proposals;
        refitReport.gatePassing = gatePassing;
        refitReport.accepted = accepted;
        refitReport.rejected = rejected;
        refitReport.insufficient = insufficient;
        refitReport.independentTracks = independentTracks;
        refitReport.improvedTracks = improvedTracks;
        refitReport.worsenedTracks = worsenedTracks;
        refitReport.medianImprovementPx =
            medianImprovementCount > 0
                ? medianImprovement / static_cast<double>(medianImprovementCount)
                : 0.0;

        const double evidenceSeconds = secondsSince(multiviewStart);
        if (accepted > 0) {
            const auto rebuildStart = Clock::now();
            CandidateRun refitRun =
                runCandidate(best.focalFactor, &selectedPairs, best.pairsRejected,
                             std::vector<std::string>(best.rejectedPairs),
                             best.verificationSeconds + evidenceSeconds);
            refitReport.rebuilt = true;
            refitReport.rebuildSeconds = secondsSince(rebuildStart);
            // The rebuild is one more evaluated candidate: record it in the
            // whole-search timings (its verification field excludes the proposal
            // evidence time, which is counted once in postCandidateSeconds below).
            {
                FocalCandidateTiming timing;
                timing.focalFactor = refitRun.focalFactor;
                timing.label = "pair-refit-rebuild";
                timing.verificationSeconds =
                    std::max(0.0, refitRun.verificationSeconds - evidenceSeconds);
                timing.registrationSeconds = refitRun.registrationSeconds;
                timing.bundleSeconds = refitRun.bundleSeconds;
                timing.totalSeconds = refitReport.rebuildSeconds;
                timing.imagesRegistered = refitRun.imagesRegistered;
                timing.failed = !refitRun.failure.empty();
                timing.failure = refitRun.failure;
                candidatesVerificationSeconds += timing.verificationSeconds;
                candidatesRegistrationSeconds += timing.registrationSeconds;
                candidatesBundleSeconds += timing.bundleSeconds;
                candidatesTotalSeconds += timing.totalSeconds;
                report.focalCandidateTimings.push_back(std::move(timing));
            }
            refitReport.refitRegistered = refitRun.imagesRegistered;
            refitReport.refitCommonCappedMeanPx = refitRun.commonScore.cappedMeanPx;
            refitReport.refitCommonPenalized = refitRun.commonScore.penalized;

            RefitModelScore baselineScore;
            baselineScore.failed = !best.failure.empty();
            baselineScore.imagesRegistered = best.imagesRegistered;
            baselineScore.commonCappedMeanPx = best.commonScore.cappedMeanPx;
            baselineScore.commonPenalized = best.commonScore.penalized;
            baselineScore.meanReprojectionPx = best.meanReprojection;
            RefitModelScore refitScore;
            refitScore.failed = !refitRun.failure.empty();
            refitScore.imagesRegistered = refitRun.imagesRegistered;
            refitScore.commonCappedMeanPx = refitRun.commonScore.cappedMeanPx;
            refitScore.commonPenalized = refitRun.commonScore.penalized;
            refitScore.meanReprojectionPx = refitRun.meanReprojection;
            const RefitModelDecision guard =
                decideRefitModel(baselineScore, refitScore);
            refitReport.modelAccepted = guard.accepted;
            refitReport.decision = guard.reason;
            if (guard.accepted) {
                best = std::move(refitRun);
            }
            report.focalCandidateScores.push_back(
                "pair-refit-multiview: proposals " + std::to_string(proposals) +
                ", gate_passing " + std::to_string(gatePassing) + ", accepted " +
                std::to_string(accepted) + ", rejected " + std::to_string(rejected) +
                ", insufficient " + std::to_string(insufficient) + ", rebuilt 1, model " +
                (guard.accepted ? "accepted" : "baseline_retained") + ", " + guard.reason);
        } else {
            refitReport.decision = "no pair passed multi-view admission; baseline retained";
            report.focalCandidateScores.push_back(
                "pair-refit-multiview: proposals " + std::to_string(proposals) +
                ", gate_passing " + std::to_string(gatePassing) + ", accepted 0, rejected " +
                std::to_string(rejected) + ", insufficient " + std::to_string(insufficient) +
                ", rebuilt 0, baseline retained");
        }
        refitReport.proposalSeconds = evidenceSeconds;
        postCandidateSeconds += evidenceSeconds; // proposal evidence wall (rebuild is a candidate)
    }

    // --- final shared-intrinsics refinement on the winning candidate ---
    // The bootstrap runs at a fixed pinhole focal; a real lens (with radial distortion)
    // biases the poses systematically. Re-run bundle adjustment on the winner with the
    // shared (f, k1) free (analytic Jacobians in bundleAdjust), so the published camera
    // record is measured from the input tracks alone. No reference intrinsics involved.
    double finalRefinementSeconds = 0.0;
    {
        const auto finalRefinementStart = Clock::now();
        const bool finalRefinementRan = haveBest && best.imagesRegistered >= 2;
    if (finalRefinementRan) {
        SfmModel& model = best.model;
        auto observationsOf = [&]() {
            std::vector<BaObservation> observations;
            for (std::size_t pointIndex = 0; pointIndex < model.points.size(); ++pointIndex) {
                for (const TrackObservation& observation : model.points[pointIndex].observations) {
                    std::size_t imageIndex = 0;
                    for (; imageIndex < model.images.size(); ++imageIndex) {
                        if (model.images[imageIndex].id == observation.imageId) {
                            break;
                        }
                    }
                    if (imageIndex == model.images.size()) {
                        continue;
                    }
                    const FeaturePoint& keypoint =
                        output.features[imageIndex].keypoints[observation.keypointIndex];
                    observations.push_back({imageIndex, pointIndex, {keypoint.x, keypoint.y}});
                }
            }
            return observations;
        };
        // The LM landscape over (f, k1) is not unimodal from a pinhole start, so the
        // final refinement tries a small grid of radial initializations and keeps the
        // one with the lowest reprojection residual. All evidence is input-derived.
        BaOptions intrinsicsBa = options.ba;
        intrinsicsBa.refineSharedIntrinsics = true;
        intrinsicsBa.refineSharedK2 = options.jointCalibrationK2;
        intrinsicsBa.refineSharedPrincipalPoint = options.jointCalibrationPP;
        if (options.jointCalibrationPP && options.jointCalibrationPPGuard) {
            // Opt-in RGB-only guard: compare the centered incumbent against a free-pp
            // refit from matched state on split-half withheld observations; accept only
            // when both folds' fits succeed and improve. Rollback = centered incumbent,
            // byte-identical to the flag-off path.
            const GuardReport guard = guardPrincipalPoint(model.images, model.points,
                                                          observationsOf(), options.jointCalibrationK2);
            intrinsicsBa.refineSharedPrincipalPoint = guard.accept;
            report.focalCandidateScores.push_back(
                "pp-guard: accept " + std::to_string(guard.accept ? 1 : 0) +
                ", order_invariant " + std::to_string(guard.orderInvariant ? 1 : 0) +
                ", fold0 centered " + std::to_string(guard.centeredMean[0]) + " pp " +
                std::to_string(guard.ppMean[0]) + " eligible " +
                std::to_string(guard.foldEligible[0] ? 1 : 0) +
                ", fold1 centered " + std::to_string(guard.centeredMean[1]) + " pp " +
                std::to_string(guard.ppMean[1]) + " eligible " +
                std::to_string(guard.foldEligible[1] ? 1 : 0) +
                ", eval " + std::to_string(guard.evalN[0]) + "/" + std::to_string(guard.evalN[1]) +
                ", unsupported " + std::to_string(guard.unsupportedN[0]) + "/" +
                std::to_string(guard.unsupportedN[1]));
        }
        intrinsicsBa.maxIterations = options.jointCalibrationK2 ? 400 : 100;
        const double k1Inits[] = {0.0, -0.03, -0.06, 0.03};
        const SfmModel startModel = model; // every trial starts from the SAME state
        // Fail closed: the starting (pre-refinement) model is the incumbent - a radial trial
        // that does not beat it is rejected, so the final BA can never make the model worse.
        const BaResult startStats = reprojectionStats(model.images, model.points, observationsOf());
        SfmModel bestIntrModel = model;
        double bestIntrError = startStats.ok ? startStats.meanReprojectionError
                                             : std::numeric_limits<double>::max();
        int bestIntrAcceptedSteps = 0;
        for (const double k1Init : k1Inits) {
            model = startModel; // reset: do not chain trials through the previous end state
            for (SfmImage& image : model.images) {
                image.camera.intrinsics.model = CameraModel::radialTangential;
                image.camera.intrinsics.k1 = k1Init;
            }
            const int reps = options.jointCalibrationK2 ? 4 : 2;
            int acceptedSteps = 0;
            for (int rep = 0; rep < reps; ++rep) {
                const BaResult fit =
                    bundleAdjust(model.images, model.points, observationsOf(), intrinsicsBa);
                acceptedSteps += fit.iterations;
            }
            const BaResult stats = reprojectionStats(model.images, model.points, observationsOf());
            if (stats.ok && stats.meanReprojectionError < bestIntrError) {
                bestIntrError = stats.meanReprojectionError;
                bestIntrModel = model;
                bestIntrAcceptedSteps = acceptedSteps;
            }
        }
        model = bestIntrModel;
        const BaResult stats = reprojectionStats(model.images, model.points, observationsOf());
        best.meanReprojection = stats.meanReprojectionError;
        best.medianReprojection = stats.medianReprojectionError;
        model.meanReprojectionError = stats.meanReprojectionError;
        model.medianReprojectionError = stats.medianReprojectionError;
        const Intrinsics& refined = model.images.front().camera.intrinsics;
        report.refinedFocalPx = refined.fx;
        report.refinedK1 = refined.k1;
        report.focalCandidateScores.push_back(
            "intrinsics-ba: focal_px " + std::to_string(refined.fx) + ", k1 " +
            std::to_string(refined.k1) + ", k2 " + std::to_string(refined.k2) +
            ", mean_reproj_px " + std::to_string(best.meanReprojection) +
            ", ba_accepted_steps " + std::to_string(bestIntrAcceptedSteps));
    }
        if (finalRefinementRan) {
            finalRefinementSeconds = secondsSince(finalRefinementStart);
        }
    }

    const auto postCandidateStart = Clock::now(); // cv/polish/long/pose/profile/guard/final-qual span

    // --- cross-validated calibration refinement on the winning candidate (opt-in) ---
    // Block-coordinate BA judged on a fixed held-out RGB partition: distinguishes focal/radial
    // observability from pose/track bias without any reference data. Fail-closed.
    if (haveBest && best.imagesRegistered >= 3 && options.cvRefineIterations > 0) {
        const CvRefineReport cv =
            cvRefineCalibration(best.model, output.features, options, options.cvRefineIterations);
        report.focalCandidateScores.push_back(
            "cv-refine: iters " + std::to_string(cv.iterations) + ", held_out " +
            std::to_string(cv.heldOutBefore) + " -> " + std::to_string(cv.heldOutAfter) +
            ", train " + std::to_string(cv.trainBefore) + " -> " +
            std::to_string(cv.trainAfter) + ", f " + std::to_string(cv.focalBefore) + " -> " +
            std::to_string(cv.focalAfter) + ", k1 " + std::to_string(cv.k1After) +
            ", cx " + std::to_string(cv.cxAfter) + ", cy " + std::to_string(cv.cyAfter) +
            (cv.accepted ? " accepted" : " fail-closed"));
    }

    // --- leave-one-camera-out pose polishing on the winning candidate (opt-in) ---
    // Runs AFTER the shared-intrinsics refinement so the LOO resection sees the refined
    // camera model. Detects and repairs globally inconsistent poses using only RGB-derived
    // support: mature tracks observed by other registered views act as independently
    // supported geometry, and the accepted state is preserved on rejection (transactional).
    if (haveBest && best.imagesRegistered >= 3 && options.cameraPolishRounds > 0) {
        const CameraPolishReport polish =
            polishRegisteredCameras(best.model, output.features, options,
                                    options.cameraPolishRounds);
        report.focalCandidateScores.push_back(
            "camera-polish: checked " + std::to_string(polish.camerasChecked) + ", repaired " +
            std::to_string(polish.camerasRepaired) + ", rejected " +
            std::to_string(polish.camerasRejected));
        for (const std::string& detail : polish.details) {
            report.focalCandidateScores.push_back(detail);
        }
    }

    // --- opt-in global long-track geometry refinement ---
    // The long tracks are the independent, loop-spanning evidence. The function is
    // fail-closed on the all-observation mean and uses no reference data.
    if (options.longTrackBa && haveBest && best.imagesRegistered >= 3) {
        SfmModel& model = best.model;
        std::vector<BaObservation> longTrackObservations;
        for (std::size_t pointIndex = 0; pointIndex < model.points.size(); ++pointIndex) {
            for (const TrackObservation& observation : model.points[pointIndex].observations) {
                std::size_t imageIndex = 0;
                for (; imageIndex < model.images.size(); ++imageIndex) {
                    if (model.images[imageIndex].id == observation.imageId) {
                        break;
                    }
                }
                if (imageIndex == model.images.size() ||
                    observation.keypointIndex >= output.features[imageIndex].keypoints.size()) {
                    continue;
                }
                const FeaturePoint& keypoint =
                    output.features[imageIndex].keypoints[observation.keypointIndex];
                longTrackObservations.push_back(
                    {imageIndex, pointIndex, {keypoint.x, keypoint.y}});
            }
        }
        report.longTrackBa =
            refineWithLongTracks(model, longTrackObservations, options);
        report.focalCandidateScores.push_back(
            "long-track-ba: " + report.longTrackBa.decision + ", points " +
            std::to_string(report.longTrackBa.longTrackPoints) + ", observations " +
            std::to_string(report.longTrackBa.longTrackObservations) + ", all " +
            std::to_string(report.longTrackBa.beforeAllMean) + " -> " +
            std::to_string(report.longTrackBa.afterAllMean) + ", long " +
            std::to_string(report.longTrackBa.beforeLongMean) + " -> " +
            std::to_string(report.longTrackBa.afterLongMean) + ", accepted " +
            std::to_string(report.longTrackBa.accepted ? 1 : 0));
        const BaResult stats =
            reprojectionStats(model.images, model.points, longTrackObservations);
        if (stats.ok) {
            best.meanReprojection = stats.meanReprojectionError;
            best.medianReprojection = stats.medianReprojectionError;
            model.meanReprojectionError = stats.meanReprojectionError;
            model.medianReprojectionError = stats.medianReprojectionError;
        }
    }

    // --- opt-in verified-pair pose-graph initialization ---
    // The verified two-view relative poses are RGB-only and independent of the incremental
    // 3D points; rotation and translation averaging can move the global gauge before the
    // final BA. Fail-closed on the all-observation mean.
    if (options.poseGraph && haveBest && best.imagesRegistered >= 3) {
        SfmModel& model = best.model;
        std::vector<BaObservation> allObservations;
        for (std::size_t pointIndex = 0; pointIndex < model.points.size(); ++pointIndex) {
            for (const TrackObservation& observation : model.points[pointIndex].observations) {
                std::size_t imageIndex = 0;
                for (; imageIndex < model.images.size(); ++imageIndex) {
                    if (model.images[imageIndex].id == observation.imageId) {
                        break;
                    }
                }
                if (imageIndex == model.images.size() ||
                    observation.keypointIndex >= output.features[imageIndex].keypoints.size()) {
                    continue;
                }
                const FeaturePoint& keypoint =
                    output.features[imageIndex].keypoints[observation.keypointIndex];
                allObservations.push_back(
                    {imageIndex, pointIndex, {keypoint.x, keypoint.y}});
            }
        }
        report.poseGraph = refineWithPoseGraph(
            model, best.verifiedPairs, allObservations, options);
        report.focalCandidateScores.push_back(
            "pose-graph: " + report.poseGraph.decision + ", pairs " +
            std::to_string(report.poseGraph.pairs) + ", cameras " +
            std::to_string(report.poseGraph.cameras) + ", all " +
            std::to_string(report.poseGraph.beforeAllMean) + " -> " +
            std::to_string(report.poseGraph.afterAllMean) + ", long " +
            std::to_string(report.poseGraph.beforeLongMean) + " -> " +
            std::to_string(report.poseGraph.afterLongMean) + ", accepted " +
            std::to_string(report.poseGraph.accepted ? 1 : 0));
        const BaResult stats =
            reprojectionStats(model.images, model.points, allObservations);
        if (stats.ok) {
            best.meanReprojection = stats.meanReprojectionError;
            best.medianReprojection = stats.medianReprojectionError;
            model.meanReprojectionError = stats.meanReprojectionError;
            model.medianReprojectionError = stats.medianReprojectionError;
        }
    }

    // --- opt-in profiled self-calibration: focal cost with poses/points re-optimized ---
    // The profile is evaluated on the cached RGB tracks represented by the model; no
    // publisher focal, GT or reference intrinsics enter. A recovered model is used only
    // when the held-out profile is interior, sharp, motion-diverse and not local-minimum
    // ambiguous; otherwise the driver fails closed.
    if (options.focalProfile && haveBest && best.imagesRegistered >= 3) {
        std::vector<BaObservation> profileObservations;
        for (std::size_t pointIndex = 0; pointIndex < best.model.points.size();
             ++pointIndex) {
            for (const TrackObservation& observation :
                 best.model.points[pointIndex].observations) {
                std::size_t imageIndex = 0;
                for (; imageIndex < best.model.images.size(); ++imageIndex) {
                    if (best.model.images[imageIndex].id == observation.imageId) {
                        break;
                    }
                }
                if (imageIndex == best.model.images.size() ||
                    observation.keypointIndex >= output.features[imageIndex].keypoints.size()) {
                    continue;
                }
                const FeaturePoint& pixel =
                    output.features[imageIndex].keypoints[observation.keypointIndex];
                profileObservations.push_back(
                    {imageIndex, pointIndex, {pixel.x, pixel.y}});
            }
        }
        report.focalProfile =
            profileFocalObservability(best.model, profileObservations, options);
        report.focalCandidateScores.push_back(
            "focal-profile: " + report.focalProfile.decision + ", model " +
            report.focalProfile.modelSelected + ", best_focal_px " +
            std::to_string(report.focalProfile.bestFocalPx) + ", uncertainty_pct " +
            std::to_string(report.focalProfile.uncertaintyPct) + ", radial_spread " +
            std::to_string(report.focalProfile.radialSpreadP10) + "/" +
            std::to_string(report.focalProfile.radialSpreadP90) + ", motion_deg " +
            std::to_string(report.focalProfile.motionSpanDeg) + ", local_minima " +
            std::to_string(report.focalProfile.localMinima ? 1 : 0));
        if (!report.focalProfile.abstain) {
            best.model = report.focalProfile.recoveredModel;
            const BaResult recovered = reprojectionStats(
                best.model.images, best.model.points, profileObservations);
            if (recovered.ok) {
                best.meanReprojection = recovered.meanReprojectionError;
                best.medianReprojection = recovered.medianReprojectionError;
                best.model.meanReprojectionError = recovered.meanReprojectionError;
                best.model.medianReprojectionError = recovered.medianReprojectionError;
            }
            report.refinedFocalPx = best.model.images.front().camera.intrinsics.fx;
            report.refinedK1 = best.model.images.front().camera.intrinsics.k1;
        }
    }

    // --- opt-in focal/distortion observability admission ---
    // Runs on the final RGB-only model, before the driver publishes it. The guard never
    // changes the model; an abstention is reported so the align driver can fail closed and
    // keep a bound-saturated / unsupported calibration out of the dense pipeline.
    if (options.focalObservabilityGuard && haveBest && best.imagesRegistered >= 2) {
        report.focalGuard = evaluateFocalObservabilityGuard(best.model, output.features, options);
        report.focalCandidateScores.push_back(
            "focal-guard: " + report.focalGuard.decision + ", focal_px " +
            std::to_string(report.focalGuard.focalPx) + ", k1 " +
            std::to_string(report.focalGuard.k1) + ", k2 " +
            std::to_string(report.focalGuard.k2) + ", points " +
            std::to_string(report.focalGuard.points) + ", held_out " +
            std::to_string(report.focalGuard.heldOutBefore) + " -> " +
            std::to_string(report.focalGuard.heldOutAfter));
    }

    // --- opt-in native RGB-only whole-camera qualification ---
    // Leave-one-camera-out structure is fitted from the other registered views and the
    // held-out camera is predicted on its untouched observations. The check is report-only
    // by default; --camera-qualification-guard turns fail/abstain into a driver failure.
    if ((options.cameraQualification || options.cameraQualificationGuard ||
         options.cameraQualifiedSelection) &&
        haveBest && best.imagesRegistered >= 3 && best.failure.empty()) {
        if (best.qualificationComputed) {
            report.cameraQualification = best.qualification;
            report.cameraQualificationSeconds = best.qualificationSeconds;
        } else {
            const auto qualificationStart = Clock::now();
            const QualificationModel qualification =
                makeQualificationModel(best.model, output.features);
            const CameraQualificationOptions qualificationOptions =
                cameraGuardQualificationOptions(options.cameraQualificationGuard);
            report.cameraQualification =
                qualifyCameraModel(qualification, qualificationOptions);
            report.cameraQualificationSeconds = secondsSince(qualificationStart);
        }
        report.focalCandidateScores.push_back(
            "camera-qualification: " + report.cameraQualification.decision +
            ", scored_folds " + std::to_string(report.cameraQualification.scoredFolds) +
            "/" + std::to_string(report.cameraQualification.folds) + ", failing_folds " +
            std::to_string(report.cameraQualification.failingFolds) +
            ", projection_median_px " +
            std::to_string(report.cameraQualification.projectionMedianPx) +
            ", pose_rotation_median_deg " +
            std::to_string(report.cameraQualification.poseRotationMedianDeg) +
            ", pose_center_median_rel " +
            std::to_string(report.cameraQualification.poseCenterMedianRel));
        if ((options.cameraQualificationGuard || options.cameraQualifiedSelection) &&
            (report.cameraQualification.abstain || !report.cameraQualification.pass)) {
            report.failure = "camera qualification: " + report.cameraQualification.decision;
        }
    }

    // --- fill the report from the winning candidate ---
    report.focalFactorUsed = best.focalFactor;
    report.globalSfm = best.globalSfm;
    report.islandBridge = best.islandBridge;
    report.imagesRegistered = best.imagesRegistered;
    report.pairsVerified = best.pairsVerified;
    report.pairsRejected = best.pairsRejected;
    report.verifiedSupport = best.verifiedSupport;
    report.points = best.points;
    report.seedUsablePoints = best.seedUsablePoints;
    report.seedPair = best.seedPair;
    report.mergedSubmaps = best.mergedSubmaps;
    report.meanReprojectionError = best.meanReprojection;
    report.medianReprojectionError = best.medianReprojection;
    report.skippedImages = best.skippedImages;
    report.rejectedPairs = best.rejectedPairs;
    report.failure = best.failure;
    if (options.cameraQualificationGuard && report.cameraQualification.enabled &&
        (report.cameraQualification.abstain || !report.cameraQualification.pass) &&
        report.failure.empty()) {
        report.failure = "camera qualification: " + report.cameraQualification.decision;
    }
    // The opt-in whole-camera guard and qualified candidate selection are
    // publication admission policies, not only per-camera scores: a model that
    // silently dropped part of the found image set must not be published under
    // either.  The historical non-policy path keeps the minimumRegisteredFraction
    // rule unchanged; qualification is still scored on the registered subset, so
    // this check is separate from its pass/fail.
    if ((options.cameraQualificationGuard || options.cameraQualifiedSelection) &&
        report.imagesFound > 0 && report.imagesRegistered < report.imagesFound &&
        report.failure.empty()) {
        report.failure = "camera qualification guard: incomplete registration: " +
                         std::to_string(report.imagesRegistered) + " of " +
                         std::to_string(report.imagesFound) + " images";
    }
    report.verificationSeconds = best.verificationSeconds;
    report.registrationSeconds = best.registrationSeconds;
    report.bundleSeconds = best.bundleSeconds;
    // Whole-search totals (see AlignReport): shared pass + every candidate, winner or
    // not, plus the timed final/post spans. otherSeconds is derived by DriverRunTimer.
    postCandidateSeconds += secondsSince(postCandidateStart);
    report.sharedVerificationSeconds = sharedVerificationSeconds;
    report.verificationSecondsTotal = sharedVerificationSeconds + candidatesVerificationSeconds;
    report.registrationSecondsTotal = candidatesRegistrationSeconds;
    report.bundleSecondsTotal = candidatesBundleSeconds + finalRefinementSeconds;
    report.candidateSecondsTotal = candidatesTotalSeconds;
    report.finalRefinementSeconds = finalRefinementSeconds;
    report.postCandidateSeconds = postCandidateSeconds;
    output.model = best.model;
    // Subject-mode dense handoff: after a clear subject is selected, remove a substantial
    // far depth mode (the background plane) from the sparse model and record the per-image
    // subject hull.  Cameras and registration are untouched; the optional align
    // --subject-images output masks outside the hull for the normal dense stage.
    if (options.subjectMode != SubjectMode::Off &&
        report.subject.decision == SubjectDecision::Subject && !output.model.points.empty()) {
        refineSubjectModel(output.model, report.subject);
        report.points = static_cast<int>(output.model.points.size());
    }
    return output;
}

CommonMatchSet makeCommonMatchSet(const std::vector<RawMatchPair>& rawPairs, int stride)
{
    CommonMatchSet set;
    set.stride = stride;
    for (const RawMatchPair& raw : rawPairs) {
        CommonMatchSet::Pair pair;
        pair.first = raw.first;
        pair.second = raw.second;
        for (std::size_t index = 0; index < raw.matches.size(); ++index) {
            if (static_cast<int>(index % static_cast<std::size_t>(stride)) == 0) {
                pair.matches.push_back(raw.matches[index]);
            }
        }
        set.total += static_cast<int>(pair.matches.size());
        set.pairs.push_back(std::move(pair));
    }
    return set;
}

CommonValidationScore scoreCommonValidation(const SfmModel& model,
                                            const std::vector<ImageFeatures>& features,
                                            const CommonMatchSet& set, double capPx)
{
    CommonValidationScore score;
    score.total = set.total;
    std::vector<double> errors;
    errors.reserve(set.total);
    for (const CommonMatchSet::Pair& pair : set.pairs) {
        const bool bothRegistered = pair.first < model.images.size() &&
                                    pair.second < model.images.size() &&
                                    model.images[pair.first].registered &&
                                    model.images[pair.second].registered;
        for (const auto& match : pair.matches) {
            double error = capPx; // default: penalized (unregistered/degenerate/behind camera)
            if (bothRegistered) {
                const SfmImage& firstImage = model.images[pair.first];
                const SfmImage& secondImage = model.images[pair.second];
                const FeaturePoint& firstPoint = features[pair.first].keypoints[match.first];
                const FeaturePoint& secondPoint = features[pair.second].keypoints[match.second];
                Vec3 world;
                if (triangulatePoint(firstImage.camera.intrinsics,
                                     firstImage.camera.worldToCamera,
                                     secondImage.camera.intrinsics,
                                     secondImage.camera.worldToCamera,
                                     {firstPoint.x, firstPoint.y},
                                     {secondPoint.x, secondPoint.y}, world)) {
                    const Vec3 inFirst = firstImage.camera.worldToCamera.apply(world);
                    const Vec3 inSecond = secondImage.camera.worldToCamera.apply(world);
                    const ProjectedPoint projectedFirst = project(firstImage.camera, world);
                    const ProjectedPoint projectedSecond = project(secondImage.camera, world);
                    if (inFirst.z > 1e-6 && inSecond.z > 1e-6 && projectedFirst.valid &&
                        projectedSecond.valid) {
                        const double e1 = std::hypot(projectedFirst.u - firstPoint.x,
                                                     projectedFirst.v - firstPoint.y);
                        const double e2 = std::hypot(projectedSecond.u - secondPoint.x,
                                                     projectedSecond.v - secondPoint.y);
                        error = std::min(capPx, std::max(e1, e2));
                    }
                }
            }
            if (error >= capPx) {
                ++score.penalized;
            }
            errors.push_back(error);
        }
    }
    std::sort(errors.begin(), errors.end());
    const auto percentile = [&](double fraction) {
        if (errors.empty()) {
            return 0.0;
        }
        const std::size_t index = static_cast<std::size_t>(
            fraction * static_cast<double>(errors.size() - 1));
        return errors[index];
    };
    score.medianPx = percentile(0.5);
    score.p90Px = percentile(0.9);
    double sum = 0.0;
    for (const double error : errors) {
        sum += error;
    }
    score.cappedMeanPx = errors.empty() ? 0.0 : sum / static_cast<double>(errors.size());
    return score;
}


bool autoPolicyShouldAdopt(const int firstRegistered, const bool firstFailed,
                           const int policyRegistered, const bool policyFailed)
{
    if (policyFailed || policyRegistered < 2) {
        return false; // a failed retry never replaces the default result
    }
    if (firstFailed) {
        return true; // publishable retry over an unpublished default
    }
    return policyRegistered > firstRegistered;
}

bool candidateRankBetter(const CandidateRankKey& run, const CandidateRankKey& best,
                         bool rankByCommonScore, bool rankByCameraQualification,
                         bool rankByReprojection)
{
    if (run.imagesRegistered != best.imagesRegistered) {
        return run.imagesRegistered > best.imagesRegistered;
    }
    if (run.failed != best.failed) {
        return !run.failed;
    }
    if (rankByReprojection && run.meanReprojection != best.meanReprojection) {
        // Focal-bootstrap geometry selection: at equal coverage the model whose fitted
        // tracks have the lower mean reprojection error wins before the short held-out
        // refit/common tie-breaks. This is computed from each candidate's own optimised
        // model (RGB-only) and prevents a wrong focal branch with opportunistic
        // held-out tracks from displacing a geometrically consistent solution.
        return run.meanReprojection < best.meanReprojection;
    }
    if (rankByCommonScore) {
        // RGB-only general rule: held-out track residual (fixed partition, excluded from a
        // short refit) decides before any point-count/support tally; the raw-match common
        // score is the second signal (post-bootstrap, labeled as such).
        if (run.heldOutTrackPx != best.heldOutTrackPx) {
            return run.heldOutTrackPx < best.heldOutTrackPx;
        }
        if (run.commonCappedMeanPx != best.commonCappedMeanPx) {
            return run.commonCappedMeanPx < best.commonCappedMeanPx;
        }
        if (run.commonPenalized != best.commonPenalized) {
            return run.commonPenalized < best.commonPenalized;
        }
    }
    if (rankByCameraQualification) {
        // Qualification is a fail-closed admission guard on the image-only winner, not a
        // coverage/focal selector: swapping to an internally consistent but physically
        // wrong focal would be worse than abstaining. At equal image-only evidence the
        // cleaner whole-camera prediction is the last tie-break.
        if (run.qualificationComputed != best.qualificationComputed) {
            return run.qualificationComputed;
        }
        if (run.qualificationComputed && best.qualificationComputed) {
            if (run.qualificationPass != best.qualificationPass) {
                return run.qualificationPass;
            }
            if (run.qualificationFailingFolds != best.qualificationFailingFolds) {
                return run.qualificationFailingFolds < best.qualificationFailingFolds;
            }
            if (run.qualificationWorstRotationDeg != best.qualificationWorstRotationDeg) {
                return run.qualificationWorstRotationDeg < best.qualificationWorstRotationDeg;
            }
            if (run.qualificationWorstCenterRel != best.qualificationWorstCenterRel) {
                return run.qualificationWorstCenterRel < best.qualificationWorstCenterRel;
            }
        }
    }
    if (run.points != best.points) {
        return run.points > best.points;
    }
    if (run.verifiedSupport != best.verifiedSupport) {
        return run.verifiedSupport > best.verifiedSupport;
    }
    if (run.meanReprojection != best.meanReprojection) {
        return run.meanReprojection < best.meanReprojection;
    }
    if (run.matchedSampson != best.matchedSampson) {
        return run.matchedSampson < best.matchedSampson;
    }
    return std::fabs(run.focalFactor - run.focalPriorFactor) <
           std::fabs(best.focalFactor - best.focalPriorFactor);
}

CvRefineReport cvRefineCalibration(SfmModel& model,
                                   const std::vector<ImageFeatures>& features,
                                   const AlignOptions& options, int maxIterations)
{
    CvRefineReport report;
    if (maxIterations <= 0 || model.images.empty() ||
        features.size() != model.images.size()) {
        return report;
    }
    constexpr double kCapPx = 4.0;
    auto imageIndexOf = [&](std::uint64_t imageId) -> std::size_t {
        for (std::size_t index = 0; index < model.images.size(); ++index) {
            if (model.images[index].id == imageId) {
                return index;
            }
        }
        return model.images.size();
    };
    std::vector<BaObservation> all;
    for (std::size_t pointIndex = 0; pointIndex < model.points.size(); ++pointIndex) {
        for (const TrackObservation& observation : model.points[pointIndex].observations) {
            const std::size_t imageIndex = imageIndexOf(observation.imageId);
            if (imageIndex == model.images.size()) {
                continue;
            }
            const FeaturePoint& keypoint =
                features[imageIndex].keypoints[observation.keypointIndex];
            all.push_back({imageIndex, pointIndex, {keypoint.x, keypoint.y}});
        }
    }
    // Fixed partition: every 5th observation (by the fixed order above) is held out.
    std::vector<char> heldOut(all.size(), 0);
    std::vector<BaObservation> train;
    for (std::size_t index = 0; index < all.size(); ++index) {
        if (index % 5 == 0) {
            heldOut[index] = 1;
        } else {
            train.push_back(all[index]);
        }
    }
    auto heldOutScore = [&](const SfmModel& m) {
        double sum = 0.0;
        std::size_t n = 0;
        for (std::size_t index = 0; index < all.size(); ++index) {
            if (!heldOut[index]) {
                continue;
            }
            const BaObservation& observation = all[index];
            double error = kCapPx;
            if (observation.imageIndex < m.images.size() &&
                m.images[observation.imageIndex].registered &&
                observation.pointIndex < m.points.size()) {
                const ProjectedPoint projected =
                    project(m.images[observation.imageIndex].camera,
                            m.points[observation.pointIndex].position);
                if (projected.valid && projected.depth > minimumCameraDepth) {
                    error = std::min(kCapPx, std::hypot(projected.u - observation.pixel.x,
                                                        projected.v - observation.pixel.y));
                }
            }
            sum += error;
            ++n;
        }
        return n > 0 ? sum / static_cast<double>(n) : 1e30;
    };
    for (SfmImage& image : model.images) {
        image.camera.intrinsics.model = CameraModel::radialTangential;
    }
    report.heldOutBefore = heldOutScore(model);
    report.trainBefore =
        reprojectionStats(model.images, model.points, train).meanReprojectionError;
    report.focalBefore = model.images.front().camera.intrinsics.fx;
    SfmModel incumbent = model;
    double bestHeld = report.heldOutBefore;
    int structureRebuilt = 0;
    for (int iteration = 0; iteration < maxIterations; ++iteration) {
        SfmModel trial = incumbent;
        // Structure quarantine (opt-in): re-triangulate every track from all its registered
        // observers EXCEPT the youngest one, so no camera's pose initializes the landmarks it
        // observes. This is the native version of the matched counterfactual that removed
        // wide30's 14.7% center outlier. Accepted only via the held-out guard below.
        if (options.structureQuarantine) {
            for (SfmPoint& point : trial.points) {
                struct Observer { int sequence; std::size_t imageIndex; Vec2 pixel; };
                std::vector<Observer> observers;
                for (const TrackObservation& observation : point.observations) {
                    const std::size_t observer = imageIndexOf(observation.imageId);
                    if (observer == trial.images.size() || !trial.images[observer].registered) {
                        continue;
                    }
                    const FeaturePoint& keypoint =
                        features[observer].keypoints[observation.keypointIndex];
                    observers.push_back({trial.images[observer].registrationSequence, observer,
                                         {keypoint.x, keypoint.y}});
                }
                if (observers.size() < 3) {
                    continue;
                }
                int youngest = -1;
                for (const Observer& observer : observers) {
                    youngest = std::max(youngest, observer.sequence);
                }
                if (youngest < 0) {
                    continue;
                }
                std::vector<Observer> established;
                for (const Observer& observer : observers) {
                    if (observer.sequence < youngest) {
                        established.push_back(observer);
                    }
                }
                if (established.size() < 2) {
                    continue;
                }
                // Largest-baseline pair among the established observers.
                std::size_t bestA = 0;
                std::size_t bestB = 1;
                double bestBaseline = -1.0;
                for (std::size_t a = 0; a < established.size(); ++a) {
                    const Vec3 centerA =
                        trial.images[established[a].imageIndex].camera.worldToCamera.applyInverse(
                            {0.0, 0.0, 0.0});
                    for (std::size_t b = a + 1; b < established.size(); ++b) {
                        const Vec3 centerB =
                            trial.images[established[b].imageIndex].camera.worldToCamera
                                .applyInverse({0.0, 0.0, 0.0});
                        const double baseline = norm(centerA - centerB);
                        if (baseline > bestBaseline) {
                            bestBaseline = baseline;
                            bestA = a;
                            bestB = b;
                        }
                    }
                }
                Vec3 world;
                bool ok = bestBaseline > 1e-9 &&
                          triangulatePoint(
                              trial.images[established[bestA].imageIndex].camera.intrinsics,
                              trial.images[established[bestA].imageIndex].camera.worldToCamera,
                              trial.images[established[bestB].imageIndex].camera.intrinsics,
                              trial.images[established[bestB].imageIndex].camera.worldToCamera,
                              established[bestA].pixel, established[bestB].pixel, world);
                if (ok) {
                    for (const Observer& observer : established) {
                        const SfmImage& image = trial.images[observer.imageIndex];
                        const Vec3 inCamera = image.camera.worldToCamera.apply(world);
                        const ProjectedPoint projected = project(image.camera, world);
                        if (inCamera.z <= minimumCameraDepth || !projected.valid) {
                            ok = false;
                            break;
                        }
                        const double dx = projected.u - observer.pixel.x;
                        const double dy = projected.v - observer.pixel.y;
                        if (dx * dx + dy * dy > 36.0) {
                            ok = false;
                            break;
                        }
                    }
                }
                if (ok) {
                    point.position = world;
                    ++structureRebuilt;
                }
            }
        }
        // Block B FIRST: shared intrinsics free, poses + points frozen (train partition
        // only). Fitting calibration before geometry prevents poses/points from absorbing
        // the radial signal (the coupling that stalls joint LM).
        BaOptions blockB = options.ba;
        blockB.refineSharedIntrinsics = true;
        blockB.refineSharedPrincipalPoint = options.cvRefinePrincipalPoint;
        blockB.refineSharedK2 = options.jointCalibrationK2;
        blockB.refinePoses = false;
        blockB.refinePoints = false;
        blockB.maxIterations = 100;
        (void)bundleAdjust(trial.images, trial.points, train, blockB);
        // Block A: poses + points free, intrinsics frozen at the new calibration.
        BaOptions blockA = options.ba;
        blockA.refineSharedIntrinsics = false;
        (void)bundleAdjust(trial.images, trial.points, train, blockA);
        const double held = heldOutScore(trial);
        ++report.iterations;
        report.focalTrace.push_back(trial.images.front().camera.intrinsics.fx);
        report.heldTrace.push_back(held);
        if (held < bestHeld - 1e-9) {
            bestHeld = held;
            incumbent = trial;
            report.accepted = true;
        } else {
            break; // no held-out improvement: fail closed, keep the incumbent
        }
    }
    model = incumbent;
    report.structureRebuilt = structureRebuilt;
    report.heldOutAfter = bestHeld;
    report.trainAfter =
        reprojectionStats(model.images, model.points, train).meanReprojectionError;
    report.focalAfter = model.images.front().camera.intrinsics.fx;
    report.k1After = model.images.front().camera.intrinsics.k1;
    report.cxAfter = model.images.front().camera.intrinsics.cx;
    report.cyAfter = model.images.front().camera.intrinsics.cy;
    return report;
}

CameraPolishReport polishRegisteredCameras(SfmModel& model,
                                           const std::vector<ImageFeatures>& features,
                                           const AlignOptions& options, int rounds)
{
    CameraPolishReport report;
    if (rounds <= 0 || model.images.empty() || features.size() != model.images.size()) {
        return report;
    }
    constexpr double kPi = 3.14159265358979323846;
    const double gatePx = options.pnp.inlierPixelThreshold; // inlier gate, original pixels
    const double capPx = 4.0; // withheld-residual cap, original pixels
    const std::size_t minInliers =
        static_cast<std::size_t>(std::max(6, options.pnp.minimumInliers));
    auto imageIndexOf = [&](std::uint64_t imageId) -> std::size_t {
        for (std::size_t index = 0; index < model.images.size(); ++index) {
            if (model.images[index].id == imageId) {
                return index;
            }
        }
        return model.images.size();
    };
    auto observationsOf = [&]() {
        std::vector<BaObservation> observations;
        for (std::size_t pointIndex = 0; pointIndex < model.points.size(); ++pointIndex) {
            for (const TrackObservation& observation : model.points[pointIndex].observations) {
                const std::size_t imageIndex = imageIndexOf(observation.imageId);
                if (imageIndex == model.images.size()) {
                    continue;
                }
                const FeaturePoint& keypoint =
                    features[imageIndex].keypoints[observation.keypointIndex];
                observations.push_back({imageIndex, pointIndex, {keypoint.x, keypoint.y}});
            }
        }
        return observations;
    };
    auto rotationAngle = [](const Mat3& a, const Mat3& b) {
        const Mat3 relative = transpose(a) * b;
        double cosine = (relative.m[0] + relative.m[4] + relative.m[8] - 1.0) * 0.5;
        cosine = std::min(1.0, std::max(-1.0, cosine));
        return std::acos(cosine);
    };
    // Scene scale = diameter of the registered camera centers; it makes the center-shift
    // threshold scale-invariant under the (arbitrary) SfM gauge.
    double sceneScale = 0.0;
    {
        std::vector<Vec3> centers;
        for (const SfmImage& image : model.images) {
            if (image.registered) {
                centers.push_back(image.camera.worldToCamera.applyInverse({0.0, 0.0, 0.0}));
            }
        }
        for (std::size_t a = 0; a < centers.size(); ++a) {
            for (std::size_t b = a + 1; b < centers.size(); ++b) {
                sceneScale = std::max(sceneScale, norm(centers[a] - centers[b]));
            }
        }
        if (!(sceneScale > 1e-12)) {
            sceneScale = 1.0;
        }
    }
    // Withheld score over a FIXED denominator: every candidate track contributes, and tracks
    // whose independent re-triangulation failed are charged the cap (never skipped). Residuals
    // are in pixels, so they are scale-invariant.
    auto withheldScore = [&](const Camera& camera, const Rigid3& pose,
                             const std::vector<Vec3>& cloud, const std::vector<Vec2>& pixels,
                             const std::vector<char>& valid, std::size_t& inliersOut) {
        Camera view = camera;
        view.worldToCamera = pose;
        double sum = 0.0;
        std::size_t inliers = 0;
        for (std::size_t index = 0; index < cloud.size(); ++index) {
            double residual = capPx;
            if (valid[index]) {
                const ProjectedPoint projected = project(view, cloud[index]);
                if (projected.valid && projected.depth > minimumCameraDepth) {
                    const double dx = projected.u - pixels[index].x;
                    const double dy = projected.v - pixels[index].y;
                    residual = std::min(capPx, std::sqrt(dx * dx + dy * dy));
                    if (residual <= gatePx) {
                        ++inliers;
                    }
                }
            }
            sum += residual;
        }
        inliersOut = inliers;
        return cloud.empty() ? 1e30 : sum / static_cast<double>(cloud.size());
    };
    for (int round = 0; round < rounds; ++round) {
        const SfmModel saved = model; // transactional: a rejected round restores this state
        const BaResult before = reprojectionStats(model.images, model.points, observationsOf());
        int repairedThisRound = 0;
        for (std::size_t imageIndex = 0; imageIndex < model.images.size(); ++imageIndex) {
            SfmImage& image = model.images[imageIndex];
            if (!image.registered) {
                continue;
            }
            ++report.camerasChecked;
            // Candidate tracks: the tested camera observes the point AND at least two OTHER
            // registered views do. Each point is RE-TRIANGULATED from those other views only
            // (largest-baseline pair, positive depth + reprojection consensus in every other
            // observer), so the tested camera never contaminates its own 3D evidence.
            std::vector<Vec3> cloud;
            std::vector<Vec2> pixels;
            std::vector<char> valid;
            std::vector<char> fitHalf; // deterministic split: even index -> fit, odd -> withheld
            for (std::size_t pointIndex = 0; pointIndex < model.points.size(); ++pointIndex) {
                const SfmPoint& point = model.points[pointIndex];
                const TrackObservation* own = nullptr;
                std::vector<std::pair<std::size_t, Vec2>> others; // (imageIndex, pixel)
                for (const TrackObservation& observation : point.observations) {
                    const std::size_t observer = imageIndexOf(observation.imageId);
                    if (observer == model.images.size() ||
                        !model.images[observer].registered) {
                        continue;
                    }
                    const FeaturePoint& keypoint =
                        features[observer].keypoints[observation.keypointIndex];
                    if (observer == imageIndex) {
                        own = &observation;
                    } else {
                        others.push_back({observer, {keypoint.x, keypoint.y}});
                    }
                }
                if (own == nullptr || others.size() < 2) {
                    continue;
                }
                const FeaturePoint& ownKeypoint =
                    features[imageIndex].keypoints[own->keypointIndex];
                // Largest-baseline pair among the other observers.
                std::size_t bestA = 0;
                std::size_t bestB = 1;
                double bestBaseline = -1.0;
                for (std::size_t a = 0; a < others.size(); ++a) {
                    const Vec3 centerA =
                        model.images[others[a].first].camera.worldToCamera.applyInverse(
                            {0.0, 0.0, 0.0});
                    for (std::size_t b = a + 1; b < others.size(); ++b) {
                        const Vec3 centerB =
                            model.images[others[b].first].camera.worldToCamera.applyInverse(
                                {0.0, 0.0, 0.0});
                        const double baseline = norm(centerA - centerB);
                        if (baseline > bestBaseline) {
                            bestBaseline = baseline;
                            bestA = a;
                            bestB = b;
                        }
                    }
                }
                Vec3 world = point.position; // placeholder; only used when flagged invalid
                bool ok = bestBaseline > 1e-9 &&
                          triangulatePoint(
                              model.images[others[bestA].first].camera.intrinsics,
                              model.images[others[bestA].first].camera.worldToCamera,
                              model.images[others[bestB].first].camera.intrinsics,
                              model.images[others[bestB].first].camera.worldToCamera,
                              others[bestA].second, others[bestB].second, world);
                if (ok) {
                    // Positive depth and reprojection consensus in EVERY other observer.
                    for (const auto& other : others) {
                        const SfmImage& observer = model.images[other.first];
                        const Vec3 inCamera = observer.camera.worldToCamera.apply(world);
                        const ProjectedPoint projected = project(observer.camera, world);
                        if (inCamera.z <= minimumCameraDepth || !projected.valid) {
                            ok = false;
                            break;
                        }
                        const double dx = projected.u - other.second.x;
                        const double dy = projected.v - other.second.y;
                        if (dx * dx + dy * dy > 36.0) { // 6 px consensus gate
                            ok = false;
                            break;
                        }
                    }
                }
                cloud.push_back(world);
                pixels.push_back({ownKeypoint.x, ownKeypoint.y});
                valid.push_back(ok ? 1 : 0);
                fitHalf.push_back(cloud.size() % 2 == 1 ? 1 : 0);
            }
            // Fit the LOO pose on the fit half (re-triangulated points), score BOTH poses on
            // the withheld half only: a genuine held-out validation of the camera pose.
            std::vector<Vec3> fitCloud;
            std::vector<Vec2> fitPixels;
            std::vector<Vec3> valCloud;
            std::vector<Vec2> valPixels;
            std::vector<char> valValid;
            for (std::size_t index = 0; index < cloud.size(); ++index) {
                if (fitHalf[index]) {
                    fitCloud.push_back(cloud[index]);
                    fitPixels.push_back(pixels[index]);
                } else {
                    valCloud.push_back(cloud[index]);
                    valPixels.push_back(pixels[index]);
                    valValid.push_back(valid[index]);
                }
            }
            if (valCloud.size() < minInliers || fitCloud.size() < 6) {
                if (options.cameraPolishVerbose) {
                    report.details.push_back(
                        "polish " + image.name + ": fit " + std::to_string(fitCloud.size()) +
                        ", withheld " + std::to_string(valCloud.size()) + " -> keep (insufficient)");
                }
                continue;
            }
            const PnpResult loo =
                solvePnP(image.camera.intrinsics, fitCloud, fitPixels, options.pnp);
            std::size_t acceptedInliers = 0;
            const double acceptedVal =
                withheldScore(image.camera, image.camera.worldToCamera, valCloud, valPixels,
                              valValid, acceptedInliers);
            std::size_t looInliers = 0;
            const double looVal =
                loo.ok ? withheldScore(image.camera, loo.pose, valCloud, valPixels, valValid,
                                       looInliers)
                       : 1e30;
            const double angle =
                rotationAngle(image.camera.worldToCamera.rotation, loo.ok ? loo.pose.rotation
                                                                          : image.camera.worldToCamera.rotation);
            const Vec3 centerAccepted = image.camera.worldToCamera.applyInverse({0.0, 0.0, 0.0});
            const Vec3 centerLoo =
                loo.ok ? loo.pose.applyInverse({0.0, 0.0, 0.0}) : centerAccepted;
            const double shiftRel = norm(centerAccepted - centerLoo) / sceneScale;
            const bool differs = angle > 0.05 * kPi / 180.0 || shiftRel > 5e-4;
            // Repair only when the WITHHELD evidence prefers the LOO pose, the LOO pose has
            // enough valid withheld support, and the two poses actually differ (idempotence).
            const bool repair =
                loo.ok && looInliers >= minInliers && looVal + 0.05 < acceptedVal && differs;
            if (options.cameraPolishVerbose) {
                report.details.push_back(
                    "polish " + image.name + ": withheld " + std::to_string(valCloud.size()) +
                    ", acc capped " + std::to_string(acceptedVal) + " in " +
                    std::to_string(acceptedInliers) + ", loo_ok " + (loo.ok ? "1" : "0") +
                    ", loo capped " + std::to_string(looVal) + " in " +
                    std::to_string(looInliers) + ", angle_deg " +
                    std::to_string(angle * 180.0 / kPi) + ", shift_rel " +
                    std::to_string(shiftRel) + (repair ? " -> repair" : " -> keep"));
            }
            if (repair) {
                image.camera.worldToCamera = loo.pose;
                ++report.camerasRepaired;
                ++repairedThisRound;
            } else {
                ++report.camerasRejected;
            }
        }
        if (repairedThisRound == 0) {
            break;
        }
        (void)bundleAdjust(model.images, model.points, observationsOf(), options.ba);
        const BaResult after = reprojectionStats(model.images, model.points, observationsOf());
        if (!after.ok ||
            (before.ok && after.meanReprojectionError > before.meanReprojectionError + 1e-12)) {
            model = saved; // fail closed: the accepted state is preserved
            report.camerasRepaired -= repairedThisRound;
            report.camerasRejected += repairedThisRound;
        }
    }
    return report;
}

LongTrackBaReport refineWithLongTracks(SfmModel& model,
                                       const std::vector<BaObservation>& observations,
                                       const AlignOptions& options)
{
    LongTrackBaReport report;
    report.enabled = options.longTrackBa;
    if (!options.longTrackBa || model.points.empty() || observations.empty()) {
        report.decision = "disabled";
        return report;
    }
    std::vector<std::size_t> observationsPerPoint(model.points.size(), 0);
    for (const BaObservation& observation : observations) {
        if (observation.pointIndex < observationsPerPoint.size()) {
            ++observationsPerPoint[observation.pointIndex];
        }
    }
    std::vector<char> isLong(model.points.size(), 0);
    for (std::size_t point = 0; point < model.points.size(); ++point) {
        if (observationsPerPoint[point] >=
            static_cast<std::size_t>(std::max(3, options.longTrackMinObservations))) {
            isLong[point] = 1;
            ++report.longTrackPoints;
        }
    }
    std::vector<BaObservation> longObservations;
    longObservations.reserve(observations.size());
    for (const BaObservation& observation : observations) {
        if (observation.pointIndex < isLong.size() && isLong[observation.pointIndex]) {
            longObservations.push_back(observation);
        }
    }
    report.longTrackObservations = static_cast<int>(longObservations.size());
    if (report.longTrackPoints < 30 || longObservations.size() < 200) {
        report.decision = "insufficient_long_tracks";
        return report;
    }
    const BaResult beforeAll = reprojectionStats(model.images, model.points, observations);
    const BaResult beforeLong = reprojectionStats(model.images, model.points, longObservations);
    if (!beforeAll.ok || !beforeLong.ok) {
        report.decision = "stats_failed";
        return report;
    }
    report.beforeAllMean = beforeAll.meanReprojectionError;
    report.beforeLongMean = beforeLong.meanReprojectionError;

    BaOptions longBa = options.ba;
    longBa.refineSharedIntrinsics = false;
    longBa.refineSharedPrincipalPoint = false;
    longBa.refineSharedK2 = false;
    longBa.refinePoses = true;
    longBa.refinePoints = true;
    longBa.maxIterations = 200;
    longBa.initialDamping = 1e-4;
    longBa.convergenceRatio = 1e-9;

    const SfmModel start = model;
    SfmModel candidate = model;
    (void)bundleAdjust(candidate.images, candidate.points, longObservations, longBa);
    const BaResult afterLong = reprojectionStats(candidate.images, candidate.points, longObservations);
    const BaResult afterAllLong = reprojectionStats(candidate.images, candidate.points, observations);
    const bool longImproved = afterLong.ok && afterLong.meanReprojectionError <
                                                 beforeLong.meanReprojectionError - 1e-6;
    const bool allClose = afterAllLong.ok &&
                          afterAllLong.meanReprojectionError <=
                              beforeAll.meanReprojectionError + 0.05;
    if (longImproved && allClose) {
        model = std::move(candidate);
        report.afterAllMean = afterAllLong.meanReprojectionError;
        report.afterLongMean = afterLong.meanReprojectionError;
        report.accepted = true;
        report.decision = "accepted_long_only";
        return report;
    }

    // If the long-only state is too far from the all-observation optimum, allow one
    // full-observation BA from it; accept only if the long tracks stay improved and the
    // all-observation mean does not regress beyond 0.01 px.
    SfmModel full = candidate;
    BaOptions allBa = longBa;
    allBa.maxIterations = 80;
    (void)bundleAdjust(full.images, full.points, observations, allBa);
    const BaResult afterLongFull = reprojectionStats(full.images, full.points, longObservations);
    const BaResult afterAllFull = reprojectionStats(full.images, full.points, observations);
    if (afterLongFull.ok && afterAllFull.ok &&
        afterLongFull.meanReprojectionError < beforeLong.meanReprojectionError - 1e-6 &&
        afterAllFull.meanReprojectionError <= beforeAll.meanReprojectionError + 0.01) {
        model = std::move(full);
        report.afterAllMean = afterAllFull.meanReprojectionError;
        report.afterLongMean = afterLongFull.meanReprojectionError;
        report.accepted = true;
        report.decision = "accepted_full_after_long";
        return report;
    }
    model = start;
    report.afterAllMean = beforeAll.meanReprojectionError;
    report.afterLongMean = beforeLong.meanReprojectionError;
    report.accepted = false;
    report.decision = "rejected_all_observation_regression";
    return report;
}

namespace {

Mat3 orthonormalizeRotation(const Mat3& matrix, const Mat3& fallback)
{
    Vec3 c0{matrix.m[0], matrix.m[3], matrix.m[6]};
    Vec3 c1{matrix.m[1], matrix.m[4], matrix.m[7]};
    if (norm(c0) < 1e-12) {
        return fallback;
    }
    c0 = normalized(c0);
    c1 = c1 - c0 * dot(c1, c0);
    if (norm(c1) < 1e-12) {
        return fallback;
    }
    c1 = normalized(c1);
    const Vec3 c2 = cross(c0, c1);
    Mat3 out;
    out.m[0] = c0.x; out.m[1] = c1.x; out.m[2] = c2.x;
    out.m[3] = c0.y; out.m[4] = c1.y; out.m[5] = c2.y;
    out.m[6] = c0.z; out.m[7] = c1.z; out.m[8] = c2.z;
    return out;
}

} // namespace

PoseGraphReport refineWithPoseGraph(SfmModel& model, const std::vector<VerifiedPair>& pairs,
                                    const std::vector<BaObservation>& observations,
                                    const AlignOptions& options)
{
    PoseGraphReport report;
    report.enabled = options.poseGraph;
    if (!options.poseGraph || pairs.empty() || observations.empty()) {
        report.decision = "disabled_or_no_pairs";
        return report;
    }
    const std::size_t cameraCount = model.images.size();
    std::vector<Mat3> rotations(cameraCount);
    std::vector<Mat3> originalRotations(cameraCount);
    std::vector<Vec3> centers(cameraCount);
    std::vector<char> registered(cameraCount, 0);
    for (std::size_t index = 0; index < cameraCount; ++index) {
        const SfmImage& image = model.images[index];
        originalRotations[index] = transpose(image.camera.worldToCamera.rotation);
        rotations[index] = originalRotations[index];
        centers[index] = image.camera.worldToCamera.applyInverse({0.0, 0.0, 0.0});
        registered[index] = image.registered ? 1 : 0;
    }
    int usedPairs = 0;
    for (const VerifiedPair& pair : pairs) {
        if (pair.first < cameraCount && pair.second < cameraCount &&
            registered[pair.first] && registered[pair.second] && pair.inlierCount > 0) {
            ++usedPairs;
        }
    }
    report.pairs = usedPairs;
    report.cameras = static_cast<int>(std::count(registered.begin(), registered.end(), 1));
    if (usedPairs < 6) {
        report.decision = "insufficient_verified_pairs";
        return report;
    }

    // Rotation averaging: each verified pair contributes the predicted camera-to-world
    // rotation of both endpoints; the current rotation is a weak gauge prior.
    for (int iteration = 0; iteration < 12; ++iteration) {
        std::vector<Mat3> next = rotations;
        std::vector<double> weight(cameraCount, 1.0);
        std::vector<Mat3> sums(cameraCount);
        for (std::size_t index = 0; index < cameraCount; ++index) {
            for (double& value : sums[index].m) value = 0.0;
            for (int k = 0; k < 9; ++k) sums[index].m[k] = rotations[index].m[k];
        }
        for (const VerifiedPair& pair : pairs) {
            if (pair.first >= cameraCount || pair.second >= cameraCount ||
                !registered[pair.first] || !registered[pair.second] || pair.inlierCount <= 0) {
                continue;
            }
            const std::size_t first = static_cast<std::size_t>(pair.first);
            const std::size_t second = static_cast<std::size_t>(pair.second);
            const Mat3 relative = pair.worldToCameraSecond.rotation; // first -> second camera
            const Mat3 predictedSecond = rotations[first] * transpose(relative);
            const Mat3 predictedFirst = rotations[second] * relative;
            const double pairWeight = 1.0;
            for (int k = 0; k < 9; ++k) {
                sums[second].m[k] += predictedSecond.m[k] * pairWeight;
                sums[first].m[k] += predictedFirst.m[k] * pairWeight;
            }
            weight[second] += pairWeight;
            weight[first] += pairWeight;
        }
        for (std::size_t index = 0; index < cameraCount; ++index) {
            if (!registered[index]) continue;
            for (int k = 0; k < 9; ++k) sums[index].m[k] /= weight[index];
            next[index] = orthonormalizeRotation(sums[index], rotations[index]);
        }
        rotations.swap(next);
    }
    // Remove the global rotation gauge drift relative to the input model.
    Mat3 gaugeSum;
    for (double& value : gaugeSum.m) value = 0.0;
    int gaugeCount = 0;
    for (std::size_t index = 0; index < cameraCount; ++index) {
        if (!registered[index]) continue;
        const Mat3 delta = rotations[index] * transpose(originalRotations[index]);
        for (int k = 0; k < 9; ++k) gaugeSum.m[k] += delta.m[k];
        ++gaugeCount;
    }
    if (gaugeCount > 0) {
        for (int k = 0; k < 9; ++k) gaugeSum.m[k] /= static_cast<double>(gaugeCount);
        const Mat3 gauge = orthonormalizeRotation(gaugeSum, identity3());
        for (std::size_t index = 0; index < cameraCount; ++index) {
            if (registered[index]) rotations[index] = transpose(gauge) * rotations[index];
        }
    }

    // Translation averaging: pair directions from the verified relative poses, pair scales
    // from the current model. The current center of camera 0 fixes the gauge.
    const std::size_t dimension = 3 * cameraCount;
    std::vector<std::vector<double>> normal(dimension, std::vector<double>(dimension, 0.0));
    std::vector<double> rhs(dimension, 0.0);
    const double priorWeight = 1e3;
    for (std::size_t index = 0; index < cameraCount; ++index) {
        if (!registered[index]) continue;
        for (int row = 0; row < 3; ++row) {
            normal[3 * index + row][3 * index + row] += priorWeight;
            rhs[3 * index + row] += priorWeight *
                (row == 0 ? centers[index].x : row == 1 ? centers[index].y : centers[index].z);
        }
    }
    int translationPairs = 0;
    for (const VerifiedPair& pair : pairs) {
        if (pair.first >= cameraCount || pair.second >= cameraCount ||
            !registered[pair.first] || !registered[pair.second] || pair.inlierCount <= 0) {
            continue;
        }
        const std::size_t first = static_cast<std::size_t>(pair.first);
        const std::size_t second = static_cast<std::size_t>(pair.second);
        const Mat3 relative = pair.worldToCameraSecond.rotation;
        const Vec3 relativeTranslation = pair.worldToCameraSecond.translation;
        Vec3 direction = rotations[first] * (transpose(relative) * relativeTranslation);
        direction = -direction;
        if (norm(direction) < 1e-12) continue;
        direction = normalized(direction);
        const double baseline = norm(centers[second] - centers[first]);
        if (!(baseline > 1e-12)) continue;
        const Vec3 target = direction * baseline;
        const double weight = 1.0;
        for (int row = 0; row < 3; ++row) {
            const std::size_t a = 3 * first + row;
            const std::size_t b = 3 * second + row;
            normal[a][a] += weight;
            normal[b][b] += weight;
            normal[a][b] -= weight;
            normal[b][a] -= weight;
            rhs[a] -= weight * (row == 0 ? target.x : row == 1 ? target.y : target.z);
            rhs[b] += weight * (row == 0 ? target.x : row == 1 ? target.y : target.z);
        }
        ++translationPairs;
    }
    std::vector<double> solution;
    if (translationPairs < 6 || !choleskySolve(normal, rhs, solution)) {
        report.decision = "translation_average_failed";
        return report;
    }
    SfmModel candidate = model;
    for (std::size_t index = 0; index < cameraCount; ++index) {
        if (!registered[index]) continue;
        const Vec3 center{solution[3 * index + 0], solution[3 * index + 1],
                          solution[3 * index + 2]};
        candidate.images[index].camera.worldToCamera.translation =
            -(candidate.images[index].camera.worldToCamera.rotation * center);
    }

    const BaResult beforeAll = reprojectionStats(model.images, model.points, observations);
    BaOptions graphBa = options.ba;
    graphBa.refineSharedIntrinsics = false;
    graphBa.refineSharedPrincipalPoint = false;
    graphBa.refineSharedK2 = false;
    graphBa.maxIterations = 120;
    (void)bundleAdjust(candidate.images, candidate.points, observations, graphBa);
    const BaResult afterAll = reprojectionStats(candidate.images, candidate.points, observations);
    std::vector<BaObservation> longObservations;
    std::vector<std::size_t> perPoint(model.points.size(), 0);
    for (const BaObservation& observation : observations) {
        if (observation.pointIndex < perPoint.size()) ++perPoint[observation.pointIndex];
    }
    for (const BaObservation& observation : observations) {
        if (observation.pointIndex < perPoint.size() &&
            perPoint[observation.pointIndex] >=
                static_cast<std::size_t>(std::max(3, options.longTrackMinObservations))) {
            longObservations.push_back(observation);
        }
    }
    const BaResult beforeLong = reprojectionStats(model.images, model.points, longObservations);
    const BaResult afterLong = reprojectionStats(candidate.images, candidate.points, longObservations);
    report.beforeAllMean = beforeAll.meanReprojectionError;
    report.afterAllMean = afterAll.meanReprojectionError;
    report.beforeLongMean = beforeLong.meanReprojectionError;
    report.afterLongMean = afterLong.meanReprojectionError;
    if (beforeAll.ok && afterAll.ok && beforeLong.ok && afterLong.ok &&
        afterAll.meanReprojectionError <= beforeAll.meanReprojectionError + 0.01 &&
        afterLong.meanReprojectionError < beforeLong.meanReprojectionError - 1e-6) {
        model = std::move(candidate);
        report.accepted = true;
        report.decision = "accepted_pose_graph";
    } else {
        report.accepted = false;
        report.decision = "rejected_pose_graph_regression";
    }
    return report;
}

FocalGuardReport evaluateFocalObservabilityGuard(
    const SfmModel& model, const std::vector<ImageFeatures>& features, const AlignOptions& options)
{
    FocalGuardReport report;
    report.enabled = true;
    report.points = static_cast<int>(model.points.size());
    for (const SfmImage& image : model.images) {
        if (image.registered) {
            ++report.imagesRegistered;
        }
    }
    if (!model.images.empty()) {
        const Intrinsics& intrinsics = model.images.front().camera.intrinsics;
        report.focalPx = intrinsics.fx;
        report.k1 = intrinsics.k1;
        report.k2 = intrinsics.k2;
    }
    report.enoughSupport = report.points >= 20 && report.imagesRegistered >= 2;
    constexpr double kBound = 2.0;
    constexpr double kBoundEpsilon = 1e-6;
    report.k1AtBound = std::fabs(report.k1) >= kBound - kBoundEpsilon;
    report.k2AtBound = std::fabs(report.k2) >= kBound - kBoundEpsilon;

    if (!report.enoughSupport) {
        report.decision = "insufficient_tracks";
    } else if (report.k1AtBound || report.k2AtBound) {
        report.decision = "distortion_at_solver_bound";
    } else {
        // Diagnostic only: run the existing fixed held-out calibration refinement on a
        // copy. The guard never applies it; an interior model is published unchanged.
        SfmModel trial = model;
        const CvRefineReport cv = cvRefineCalibration(trial, features, options, 2);
        report.calibrationAccepted = cv.accepted;
        report.heldOutBefore = cv.heldOutBefore;
        report.heldOutAfter = cv.heldOutAfter;
        report.focalAfter = cv.focalAfter;
        report.k1After = cv.k1After;
        report.decision = cv.accepted ? "interior_calibration_held_out_improved"
                                      : "interior_calibration_held_out_stable";
    }

    report.identifiable = report.enoughSupport && !report.k1AtBound && !report.k2AtBound;
    report.abstain = !report.identifiable;
    if (report.abstain) {
        report.decision += "_abstain";
    }
    return report;
}

namespace {

double profileRobustSse(const SfmModel& model, const std::vector<BaObservation>& observations)
{
    double sum = 0.0;
    for (const BaObservation& observation : observations) {
        double error = 4.0;
        if (observation.imageIndex < model.images.size() &&
            observation.pointIndex < model.points.size() &&
            model.images[observation.imageIndex].registered) {
            const ProjectedPoint projected =
                project(model.images[observation.imageIndex].camera,
                        model.points[observation.pointIndex].position);
            if (projected.valid && projected.depth > minimumCameraDepth) {
                error = std::min(4.0, std::hypot(projected.u - observation.pixel.x,
                                                 projected.v - observation.pixel.y));
            }
        }
        sum += error * error;
    }
    return sum;
}

void setProfileIntrinsics(SfmModel& model, double focal, bool radial, double k1, double k2)
{
    for (SfmImage& image : model.images) {
        image.camera.intrinsics.model =
            radial ? CameraModel::radialTangential : CameraModel::pinhole;
        image.camera.intrinsics.fx = focal;
        image.camera.intrinsics.fy = focal;
        image.camera.intrinsics.k1 = radial ? k1 : 0.0;
        image.camera.intrinsics.k2 = radial ? k2 : 0.0;
        image.camera.intrinsics.p1 = 0.0;
        image.camera.intrinsics.p2 = 0.0;
        image.camera.intrinsics.k3 = 0.0;
    }
}

double profileMotionSpanDeg(const SfmModel& model)
{
    std::vector<Vec3> centers;
    for (const SfmImage& image : model.images) {
        if (image.registered) {
            centers.push_back(image.camera.worldToCamera.applyInverse({0.0, 0.0, 0.0}));
        }
    }
    if (centers.size() < 2) {
        return 0.0;
    }
    Vec3 centroid;
    for (const Vec3& center : centers) {
        centroid = centroid + center;
    }
    centroid = centroid * (1.0 / static_cast<double>(centers.size()));
    double maxAngle = 0.0;
    for (std::size_t a = 0; a < centers.size(); ++a) {
        const Vec3 ua = centers[a] - centroid;
        const double la = norm(ua);
        if (la <= 1e-12) {
            continue;
        }
        for (std::size_t b = a + 1; b < centers.size(); ++b) {
            const Vec3 ub = centers[b] - centroid;
            const double lb = norm(ub);
            if (lb <= 1e-12) {
                continue;
            }
            const double cosine = std::clamp(dot(ua, ub) / (la * lb), -1.0, 1.0);
            maxAngle = std::max(maxAngle, std::acos(cosine) * 180.0 / 3.14159265358979323846);
        }
    }
    return maxAngle;
}

} // namespace

FocalProfileReport profileFocalObservability(
    const SfmModel& model, const std::vector<BaObservation>& observations,
    const AlignOptions& options)
{
    FocalProfileReport report;
    report.enabled = true;
    report.observations = static_cast<int>(observations.size());
    report.points = static_cast<int>(model.points.size());
    for (const SfmImage& image : model.images) {
        if (image.registered) {
            ++report.images;
        }
    }
    if (!model.images.empty()) {
        report.currentFocalPx = model.images.front().camera.intrinsics.fx;
    }
    if (report.observations < 200 || report.points < 30 || report.images < 3 ||
        !(report.currentFocalPx > 0.0)) {
        report.decision = "insufficient_tracks";
        return report;
    }

    std::vector<char> heldMask(observations.size(), 0);
    std::vector<BaObservation> train;
    std::vector<BaObservation> held;
    for (std::size_t index = 0; index < observations.size(); ++index) {
        if (index % 5 == 0) {
            heldMask[index] = 1;
            held.push_back(observations[index]);
        } else {
            train.push_back(observations[index]);
        }
    }
    if (train.size() < 100 || held.size() < 20) {
        report.decision = "insufficient_held_out";
        return report;
    }

    const Intrinsics& baseIntrinsics = model.images.front().camera.intrinsics;
    const double k1 = baseIntrinsics.k1;
    const double k2 = baseIntrinsics.k2;
    report.radialAtBound =
        std::fabs(k1) >= 2.0 - 1e-6 || std::fabs(k2) >= 2.0 - 1e-6;
    const bool currentRadial =
        baseIntrinsics.model == CameraModel::radialTangential ||
        std::fabs(k1) > 1e-12 || std::fabs(k2) > 1e-12;

    // Radial observability needs tracks at meaningfully different image radii.
    std::vector<double> radii;
    for (const BaObservation& observation : observations) {
        if (observation.imageIndex >= model.images.size()) {
            continue;
        }
        const Camera& camera = model.images[observation.imageIndex].camera;
        const double focal = camera.intrinsics.fx;
        if (!(focal > 0.0)) {
            continue;
        }
        radii.push_back(std::hypot(observation.pixel.x - camera.intrinsics.cx,
                                   observation.pixel.y - camera.intrinsics.cy) /
                        focal);
    }
    if (!radii.empty()) {
        std::sort(radii.begin(), radii.end());
        report.radialSpreadP10 = radii[radii.size() * 10 / 100];
        report.radialSpreadP90 = radii[radii.size() * 90 / 100];
    }
    report.motionSpanDeg = profileMotionSpanDeg(model);
    report.radialSupported =
        report.radialSpreadP90 >= 0.20 &&
        (report.radialSpreadP10 <= 1e-12 ||
         report.radialSpreadP90 >= 1.35 * report.radialSpreadP10);

    const double baseFocal = report.currentFocalPx;
    const double scales[] = {0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15};
    BaOptions ba = options.ba;
    ba.refineSharedIntrinsics = false;
    ba.refineSharedPrincipalPoint = false;
    ba.refineSharedK2 = false;
    ba.refinePoses = true;
    ba.refinePoints = true;
    ba.maxIterations = 30;
    ba.initialDamping = 1e-3;
    ba.convergenceRatio = 1e-7;

    auto runModel = [&](bool radial) {
        std::vector<FocalProfileSample> samples;
        SfmModel previous = model;
        bool havePrevious = false;
        bool local = false;
        for (const double scale : scales) {
            const double focal = baseFocal * scale;
            auto fitStart = [&](const SfmModel& start) {
                SfmModel trial = start;
                setProfileIntrinsics(trial, focal, radial, k1, k2);
                const BaResult fit =
                    bundleAdjust(trial.images, trial.points, train, ba);
                const double trainSse = profileRobustSse(trial, train);
                const double heldSse = profileRobustSse(trial, held);
                return std::tuple<SfmModel, double, double, bool>(
                    std::move(trial), trainSse, heldSse, fit.ok);
            };
            auto [baseTrial, baseTrain, baseHeld, baseOk] = fitStart(model);
            SfmModel bestTrial = std::move(baseTrial);
            double bestTrain = baseTrain;
            double bestHeld = baseHeld;
            bool bestOk = baseOk;
            if (havePrevious) {
                auto [contTrial, contTrain, contHeld, contOk] = fitStart(previous);
                if (contOk && (!bestOk || contTrain < bestTrain)) {
                    if (bestOk && baseTrain > 0.0 &&
                        std::fabs(contTrain - baseTrain) / baseTrain > 0.10) {
                        local = true;
                    }
                    bestTrial = std::move(contTrial);
                    bestTrain = contTrain;
                    bestHeld = contHeld;
                    bestOk = contOk;
                }
            }
            FocalProfileSample sample;
            sample.scale = scale;
            sample.focalPx = focal;
            sample.trainSse = bestTrain;
            sample.heldOutSse = bestHeld;
            sample.ok = bestOk;
            samples.push_back(sample);
            previous = bestTrial;
            havePrevious = bestOk;
        }
        // The final RGB-only model is itself the scale-1.0 candidate for its own camera
        // model. Using it prevents a train-only BA from making the profile look worse than
        // the model that was actually accepted on all observations.
        if ((radial && currentRadial) || (!radial && !currentRadial)) {
            for (FocalProfileSample& sample : samples) {
                if (std::fabs(sample.scale - 1.0) <= 1e-12) {
                    sample.focalPx = report.currentFocalPx;
                    sample.trainSse = profileRobustSse(model, train);
                    sample.heldOutSse = profileRobustSse(model, held);
                    sample.ok = true;
                }
            }
        }
        return std::pair<std::vector<FocalProfileSample>, bool>(std::move(samples), local);
    };

    auto [pinholeSamples, pinholeLocal] = runModel(false);
    auto [radialSamples, radialLocal] = runModel(true);
    report.pinhole = pinholeSamples;
    report.radial = radialSamples;
    report.startDisagreement = pinholeLocal || radialLocal;
    auto heldLocalMinima = [](const std::vector<FocalProfileSample>& samples,
                              std::vector<double>& minima) {
        for (std::size_t i = 1; i + 1 < samples.size(); ++i) {
            if (!samples[i - 1].ok || !samples[i].ok || !samples[i + 1].ok) {
                continue;
            }
            if (samples[i].heldOutSse < samples[i - 1].heldOutSse &&
                samples[i].heldOutSse < samples[i + 1].heldOutSse) {
                minima.push_back(samples[i].heldOutSse);
            }
        }
    };
    std::vector<double> minimaValues;
    heldLocalMinima(pinholeSamples, minimaValues);
    heldLocalMinima(radialSamples, minimaValues);
    std::sort(minimaValues.begin(), minimaValues.end());
    report.localMinima = minimaValues.size() > 1 &&
                         minimaValues[1] < minimaValues[0] * 1.25;

    auto bestOf = [&](const std::vector<FocalProfileSample>& samples)
        -> const FocalProfileSample* {
        const FocalProfileSample* best = nullptr;
        for (const FocalProfileSample& sample : samples) {
            if (sample.ok && (best == nullptr || sample.heldOutSse < best->heldOutSse)) {
                best = &sample;
            }
        }
        return best;
    };
    const FocalProfileSample* pinholeBest = bestOf(pinholeSamples);
    const FocalProfileSample* radialBest = bestOf(radialSamples);
    if (pinholeBest == nullptr || radialBest == nullptr) {
        report.decision = "profile_failed";
        return report;
    }

    const bool radialEligible =
        !report.radialAtBound && report.radialSupported &&
        radialBest->heldOutSse < pinholeBest->heldOutSse * 0.99;
    report.modelSelected = radialEligible ? "radial" : "pinhole";
    const FocalProfileSample* best = radialEligible ? radialBest : pinholeBest;
    report.bestFocalPx = best->focalPx;
    report.bestHeldSse = best->heldOutSse;
    report.currentHeldSse = profileRobustSse(model, held);

    // Profile curvature / focal uncertainty from the held-out robust SSE.
    double uncertainty = 1e9;
    const std::vector<FocalProfileSample>& chosen = radialEligible ? radialSamples : pinholeSamples;
    std::size_t bestIndex = 0;
    for (std::size_t index = 0; index < chosen.size(); ++index) {
        if (&chosen[index] == best) {
            bestIndex = index;
            break;
        }
    }
    const bool bestInterior = bestIndex > 0 && bestIndex + 1 < chosen.size();
    if (bestInterior && chosen[bestIndex - 1].ok && chosen[bestIndex + 1].ok) {
        const double s0 = chosen[bestIndex - 1].scale;
        const double s1 = chosen[bestIndex].scale;
        const double s2 = chosen[bestIndex + 1].scale;
        const double y0 = chosen[bestIndex - 1].heldOutSse;
        const double y1 = chosen[bestIndex].heldOutSse;
        const double y2 = chosen[bestIndex + 1].heldOutSse;
        const double denominator = (s0 - s1) * (s0 - s2) * (s1 - s2);
        if (std::fabs(denominator) > 1e-18) {
            const double a =
                (s2 * (y1 - y0) + s1 * (y0 - y2) + s0 * (y2 - y1)) / denominator;
            if (a > 1e-12) {
                uncertainty = std::sqrt(std::max(0.0, best->heldOutSse) /
                                        (std::max<std::size_t>(1, held.size()) * a));
            }
        }
    }
    report.uncertaintyPct = 100.0 * uncertainty;

    const bool stableCurrent =
        radialEligible && currentRadial &&
        std::fabs(best->scale - 1.0) <= 0.020 &&
        report.currentHeldSse <= best->heldOutSse * 1.02;
    report.stableCurrent = stableCurrent;

    const bool profileWorseThanCurrent =
        best->heldOutSse > report.currentHeldSse * 1.05;
    const bool motionEnough = report.motionSpanDeg >= 20.0;
    const bool sharp = bestInterior && std::isfinite(uncertainty) && uncertainty <= 0.02;
    const bool acceptable =
        !profileWorseThanCurrent && motionEnough && sharp && !report.localMinima;

    if (stableCurrent && acceptable) {
        report.identifiable = true;
        report.abstain = false;
        report.recoveredModel = model;
        report.decision = "stable_current_radial";
    } else if (acceptable && !stableCurrent && radialEligible) {
        report.identifiable = true;
        report.abstain = false;
        SfmModel recovered = model;
        setProfileIntrinsics(recovered, best->focalPx, true, k1, k2);
        const BaResult fit = bundleAdjust(recovered.images, recovered.points, train, ba);
        (void)fit;
        report.recoveredModel = std::move(recovered);
        report.decision = "recovered_radial";
    } else {
        report.identifiable = false;
        report.abstain = true;
        if (!radialEligible) {
            // The pinhole curve can be sharp around the current focal, but a pinhole model
            // is not an admissible explanation when the radial model is at its bound or
            // lacks radial support. This is a model-admissibility no-go, not a statement
            // that the pinhole focal objective has no minimum.
            report.decision = "no_admissible_radial_model_abstain";
        } else if (profileWorseThanCurrent) {
            report.decision = "profile_worse_than_current_abstain";
        } else if (!motionEnough) {
            report.decision = "low_motion_abstain";
        } else if (!sharp) {
            report.decision = report.localMinima ? "local_minima_abstain"
                                                 : "ambiguous_profile_abstain";
        } else {
            report.decision = "profile_abstain";
        }
    }
    return report;
}

} // namespace arcmesh::sfm
