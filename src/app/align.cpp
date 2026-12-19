// W1 `arcmesh align`: an unordered RGB directory to cameras and a sparse track model in
// the classic COLMAP text format, which `arcmesh colmap`, `arcmesh sweep` and
// `arcmesh reconstruct --model` already consume. No poses, masks or calibration are
// required: the intrinsics prior is a fixed focal factor with the principal point at the
// image center. Feature extraction is the classical CPU SIFT reference; descriptor
// matching runs on the A770 by default (`--device cpu` selects the CPU reference and is
// reported in the JSON).
//
// Diagnostics are explicit: images that cannot be decoded or extracted are listed with a
// reason, pairs that fail verification are listed, and a run that registers too few
// images exits non-zero with a failure reason instead of writing a model that looks
// complete.

#include "app/json.h"
#include "gpu/matching.h"
#include "gpu/runtime.h"
#include "image/decode.h"
#include "sfm/extract_opencv.h"
#include "sfm/verify_opencv.h"
#include "sfm/features.h"
#include "sfm/background_separation.h"
#include "sfm/incremental.h"
#include "sfm/subject_handoff.h"
#include "sfm/model.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace {

// Draft (instrumentation tranche, not built): explicit QPC reads for the
// align invocation span. 0 = unavailable on non-Windows builds.
#if defined(_WIN32)
[[nodiscard]] std::int64_t alignQpcNow() noexcept
{
    LARGE_INTEGER value{};
    QueryPerformanceCounter(&value);
    return static_cast<std::int64_t>(value.QuadPart);
}

[[nodiscard]] std::int64_t alignQpcFrequency() noexcept
{
    static const std::int64_t frequency = [] {
        LARGE_INTEGER value{};
        return QueryPerformanceFrequency(&value)
                   ? static_cast<std::int64_t>(value.QuadPart)
                   : std::int64_t{0};
    }();
    return frequency;
}
#else
[[nodiscard]] std::int64_t alignQpcNow() noexcept { return 0; }
[[nodiscard]] std::int64_t alignQpcFrequency() noexcept { return 0; }
#endif

[[nodiscard]] std::string narrow(std::wstring_view value)
{
    std::string result;
    result.reserve(value.size());
    for (const wchar_t character : value) {
        result.push_back(static_cast<char>(character));
    }
    return result;
}

struct Options {
    std::filesystem::path images;
    std::filesystem::path output;
    bool json = false;
    bool gpu = true;
    int maxImages = 64;
    bool densePacing = false; // opt-in: dense-capture launch pacing on the gpu matcher
    arcmesh::sfm::PnpSolver pnpSolver = arcmesh::sfm::PnpSolver::Dlt;
    bool pnpDirectOnly = true; // matches the AlignOptions default (validated direct-edge path)
    bool pnpMultiviewSupport = false; // opt-in: require 2 independent registered observers per track
    int cameraPolishRounds = 0; // opt-in LOO pose-polish rounds (0 = byte-reproducible default)
    int cvRefineIterations = 0; // opt-in cross-validated calibration refinement (0 = default)
    bool deferredTriangulation = false; // opt-in: new cameras don't initialize their tracks
    bool structureQuarantine = false;   // opt-in: cv-refine re-triangulates w/o youngest observer
    bool jointCalibrationK2 = false;    // opt-in: joint shared (f, k1, k2) BA
    bool jointCalibrationPP = false;    // opt-in: joint shared (f, k1, k2, cx, cy) BA
    bool jointCalibrationPPGuard = false; // opt-in: pp only if the RGB-only guard accepts
    bool rankByCommonScore = false;     // opt-in: rank focal candidates by the common score
    bool rankByReprojection = false;    // opt-in: prefer lower mean reprojection at equal coverage
    bool focalGuard = false;            // opt-in: bound/saturation refusal
    bool focalProfile = false;          // opt-in: profiled focal/model self-calibration
    bool cameraPolishVerbose = false; // per-camera polish diagnostics in the JSON report
    bool longTrackBa = false;         // opt-in global long-track BA
    int longTrackMinObservations = 5; // track length treated as independent/loop-spanning
    bool poseGraph = false;           // opt-in verified-pair pose-graph initialization
    bool globalInit = false;          // opt-in independent global SfM initialization
    bool pairRefit = false;           // opt-in two-view refit on the verified inlier set
    bool pairRefitMultiview = false;  // closed: retained only for frozen evidence
    bool refineDegeneratePose = false; // opt-in focal-free-F pose fallback for near-planar pairs
    bool calibratedPairFallback = false; // opt-in 5-point rescue only for failed native pairs
    bool pnpLocalOptimization = false; // opt-in LO-RANSAC resection on the native DLT path
    bool calibratedEssentialRefit = false; // opt-in calibrated E refit at the verifier seam
    bool cameraQualification = false; // opt-in native whole-camera held-out check
    bool cameraQualificationGuard = false; // fail closed on check fail/abstain
    bool cameraQualifiedSelect = false; // opt-in: rank-common winner + fail-closed whole-camera admission
    bool islandBridge = false; // opt-in same-focal verified island bridge
    bool guidedFrontierPnp = false; // opt-in descriptor-guided frontier PnP (v9 candidate only)
    // Opt-in. The production default stays Off so existing align runs are byte-reproducible;
    // subject-aware alignment is requested with --subject-mode auto|require.
    arcmesh::sfm::SubjectMode subjectMode = arcmesh::sfm::SubjectMode::Off;
    bool subjectHandoff = false; // opt-in: publish a model + upright PNG handoff
    bool subjectHandoffIfSelected = false; // publish handoff only when a subject was selected
    double subjectImageMargin = 3.0; // hull dilation in pixels for the handoff images
    std::vector<double> focalList; // empty = the default candidate list
    bool featureContrast = false; // opt-in local-contrast SIFT preconditioner
    int featureContrastThreshold = 250; // raw median keypoints below this trigger it
    bool featureContrastApplied = false; // recorded: enhanced extraction actually used
    bool backgroundIsolation = false; // opt-in RGB-only camera-fixed background separation
    int pnpMinInliers = 12;       // opt-in PnP inlier floor (default 12 unchanged)
    int twoViewMinInliers = 24;   // opt-in two-view inlier floor (default 24 unchanged)
    bool verifierExplicit = false; // --verifier was given: deliberate arm, auto-policy off.
    bool autoPolicyExplicit = false; // --auto-policy: explicitly enable the CPU retry.
    bool autoPolicyDisabled = false; // --no-auto-policy: explicitly disable the CPU retry.
#ifdef ARCMESH_HAVE_OPENCV
    std::string extractor = "opencv"; // Pinned in-process cv::SIFT by default.
    std::string verifier = "native"; // Native FP64 two-view solver by default.
#else
    std::string extractor = "native";
    std::string verifier = "native";
#endif
};

Options parse(int count, wchar_t* const args[])
{
    Options options;
    for (int index = 0; index < count; ++index) {
        const std::wstring_view flag = args[index];
        if (flag == L"--json") {
            options.json = true;
            continue;
        }
        if (flag == L"--auto-policy") {
            options.autoPolicyExplicit = true;
            options.autoPolicyDisabled = false;
            continue;
        }
        if (flag == L"--no-auto-policy") {
            options.autoPolicyDisabled = true;
            options.autoPolicyExplicit = false;
            continue;
        }
        if (flag == L"--dense-pacing") {
            // opt-in dense-capture pacing for the GPU descriptor matcher (tighter
            // bursts, longer drain); default off, production pacing unchanged
            options.densePacing = true;
            continue;
        }
        if (flag == L"--device") {
            if (++index == count) {
                throw std::invalid_argument("--device needs cpu or gpu");
            }
            const std::wstring_view value = args[index];
            if (value == L"cpu") {
                options.gpu = false;
            } else if (value == L"gpu") {
                options.gpu = true;
            } else {
                throw std::invalid_argument("--device needs cpu or gpu, got " +
                                            narrow(value));
            }
            continue;
        }
        if (flag == L"--max-images") {
            if (++index == count) {
                throw std::invalid_argument("--max-images needs a number");
            }
            try {
                options.maxImages = std::stoi(narrow(args[index]));
            } catch (const std::exception&) {
                throw std::invalid_argument("--max-images needs an integer, got " +
                                            narrow(args[index]));
            }
            if (options.maxImages < 2 || options.maxImages > 64) {
                throw std::invalid_argument("--max-images must be 2..64, got " +
                                            std::to_string(options.maxImages));
            }
            continue;
        }
        if (flag == L"--extractor") {
            if (++index == count) {
                throw std::invalid_argument("--extractor needs opencv or native");
            }
            const std::wstring_view value = args[index];
            if (value == L"opencv" || value == L"native") {
                options.extractor = narrow(value);
            } else {
                throw std::invalid_argument("--extractor needs opencv or native, got " +
                                            narrow(value));
            }
            continue;
        }
        if (flag == L"--pnp-solver") {
            if (++index == count) {
                throw std::invalid_argument("--pnp-solver needs dlt or opencv");
            }
            const std::string value = narrow(args[index]);
            if (value == "dlt") {
                options.pnpSolver = arcmesh::sfm::PnpSolver::Dlt;
            } else if (value == "opencv") {
                options.pnpSolver = arcmesh::sfm::PnpSolver::OpenCVMinimal;
            } else {
                throw std::invalid_argument("--pnp-solver needs dlt or opencv, got " + value);
            }
            continue;
        }
        if (flag == L"--focal-list") {
            if (++index == count) {
                throw std::invalid_argument("--focal-list needs a,b,c");
            }
            const std::string value = narrow(args[index]);
            std::string item;
            for (const char letter : value) {
                if (letter == ',') {
                    if (!item.empty()) {
                        options.focalList.push_back(std::stod(item));
                        item.clear();
                    }
                } else {
                    item += letter;
                }
            }
            if (!item.empty()) {
                options.focalList.push_back(std::stod(item));
            }
            for (const double factor : options.focalList) {
                if (!(factor > 0.05 && factor < 10.0)) {
                    throw std::invalid_argument("--focal-list factors must be in (0.05, 10)");
                }
            }
            continue;
        }
        if (flag == L"--pnp-direct-only") {
            options.pnpDirectOnly = true;
            continue;
        }
        if (flag == L"--pnp-multiview-support") {
            options.pnpMultiviewSupport = true;
            continue;
        }
        if (flag == L"--feature-contrast") {
            options.featureContrast = true;
            continue;
        }
        if (flag == L"--feature-contrast-threshold") {
            if (++index == count) {
                throw std::invalid_argument("--feature-contrast-threshold needs N");
            }
            try {
                options.featureContrastThreshold = std::stoi(narrow(args[index]));
            } catch (const std::exception&) {
                throw std::invalid_argument("--feature-contrast-threshold needs an integer, got " +
                                            narrow(args[index]));
            }
            if (options.featureContrastThreshold < 1 ||
                options.featureContrastThreshold > 100000) {
                throw std::invalid_argument(
                    "--feature-contrast-threshold must be 1..100000, got " +
                    std::to_string(options.featureContrastThreshold));
            }
            continue;
        }
        if (flag == L"--background-isolation") {
            options.backgroundIsolation = true;
            continue;
        }
        if (flag == L"--two-view-min-inliers") {
            if (++index == count) {
                throw std::invalid_argument("--two-view-min-inliers needs N");
            }
            try {
                options.twoViewMinInliers = std::stoi(narrow(args[index]));
            } catch (const std::exception&) {
                throw std::invalid_argument("--two-view-min-inliers needs an integer, got " +
                                            narrow(args[index]));
            }
            if (options.twoViewMinInliers < 6 || options.twoViewMinInliers > 64) {
                throw std::invalid_argument("--two-view-min-inliers must be 6..64, got " +
                                            std::to_string(options.twoViewMinInliers));
            }
            continue;
        }
        if (flag == L"--pnp-min-inliers") {
            if (++index == count) {
                throw std::invalid_argument("--pnp-min-inliers needs N");
            }
            try {
                options.pnpMinInliers = std::stoi(narrow(args[index]));
            } catch (const std::exception&) {
                throw std::invalid_argument("--pnp-min-inliers needs an integer, got " +
                                            narrow(args[index]));
            }
            if (options.pnpMinInliers < 6 || options.pnpMinInliers > 64) {
                throw std::invalid_argument("--pnp-min-inliers must be 6..64, got " +
                                            std::to_string(options.pnpMinInliers));
            }
            continue;
        }
        if (flag == L"--deferred-triangulation") {
            options.deferredTriangulation = true;
            continue;
        }
        if (flag == L"--structure-quarantine") {
            options.structureQuarantine = true;
            continue;
        }
        if (flag == L"--joint-calib") {
            options.jointCalibrationK2 = true;
            continue;
        }
        if (flag == L"--joint-calib-pp") {
            options.jointCalibrationPP = true;
            continue;
        }
        if (flag == L"--joint-calib-pp-guard") {
            options.jointCalibrationPP = true;
            options.jointCalibrationPPGuard = true;
            continue;
        }
        if (flag == L"--rank-common") {
            options.rankByCommonScore = true;
            continue;
        }
        if (flag == L"--rank-reproj") {
            options.rankByReprojection = true;
            continue;
        }
        if (flag == L"--focal-guard") {
            options.focalGuard = true;
            continue;
        }
        if (flag == L"--focal-profile") {
            options.focalProfile = true;
            continue;
        }
        if (flag == L"--cv-refine") {
            if (++index == count) {
                throw std::invalid_argument("--cv-refine needs N");
            }
            options.cvRefineIterations = std::stoi(narrow(args[index]));
            if (options.cvRefineIterations < 0 || options.cvRefineIterations > 8) {
                throw std::invalid_argument("--cv-refine must be 0..8, got " +
                                            std::to_string(options.cvRefineIterations));
            }
            continue;
        }
        if (flag == L"--camera-polish-verbose") {
            options.cameraPolishVerbose = true;
            continue;
        }
        if (flag == L"--long-track-ba") {
            options.longTrackBa = true;
            continue;
        }
        if (flag == L"--pose-graph") {
            options.poseGraph = true;
            continue;
        }
        if (flag == L"--global-init") {
            options.globalInit = true;
            continue;
        }
        if (flag == L"--native-pose-refine") {
            // Opt-in: recover a calibrated pose from the same matches when the focal-free F
            // has no cheirality-consistent decomposition. Default off (byte-reproducible).
            options.refineDegeneratePose = true;
            continue;
        }
        if (flag == L"--calibrated-pair-fallback") {
            // Opt-in: only pairs that fail the native verifier are retried with the pinned
            // in-process 5-point solver; the same native support gates still decide.
            options.calibratedPairFallback = true;
            continue;
        }
        if (flag == L"--pnp-local") {
            // Opt-in LO-RANSAC resection: refine each DLT hypothesis on its minimal sample
            // (signed-depth LM) before scoring, then the best strict set. Default off.
            options.pnpLocalOptimization = true;
            continue;
        }
        if (flag == L"--calibrated-essential-refit") {
            // Opt-in calibrated essential refit at the verifier seam (project-owned
            // normalized 8-point E on the focal-free F inliers). Default off.
            options.calibratedEssentialRefit = true;
            continue;
        }
        if (flag == L"--pair-refit") {
            throw std::invalid_argument(
                "--pair-refit is closed for this release: automatic refit selection is not "
                "shipped; the whole-camera check abstains on the independent dragon32 "
                "regression and is available as --camera-qualification instead");
        }
        if (flag == L"--pair-refit-multiview") {
            throw std::invalid_argument(
                "--pair-refit-multiview is closed for this release: the third-view+"
                "common-score acceptance rule did not transfer on dragon32; use "
                "--camera-qualification");
        }
        if (flag == L"--camera-qualification") {
            options.cameraQualification = true;
            continue;
        }
        if (flag == L"--camera-qualification-guard") {
            options.cameraQualification = true;
            options.cameraQualificationGuard = true;
            continue;
        }
        if (flag == L"--camera-qualified-select") {
            options.cameraQualifiedSelect = true;
            continue;
        }
        if (flag == L"--island-bridge") {
            options.islandBridge = true;
            continue;
        }
        if (flag == L"--guided-frontier-pnp") {
            options.guidedFrontierPnp = true;
            continue;
        }
        if (flag == L"--subject-mode") {
            if (++index == count) {
                throw std::invalid_argument("--subject-mode needs auto, off or require");
            }
            const std::wstring_view value = args[index];
            if (value == L"auto") {
                options.subjectMode = arcmesh::sfm::SubjectMode::Auto;
            } else if (value == L"off") {
                options.subjectMode = arcmesh::sfm::SubjectMode::Off;
            } else if (value == L"require") {
                options.subjectMode = arcmesh::sfm::SubjectMode::Require;
            } else {
                throw std::invalid_argument("--subject-mode needs auto, off or require, got " +
                                            narrow(value));
            }
            continue;
        }
        if (flag == L"--subject-handoff") {
            options.subjectHandoff = true;
            continue;
        }
        if (flag == L"--subject-handoff-if-selected") {
            options.subjectHandoffIfSelected = true;
            continue;
        }
        if (flag == L"--subject-images") {
            throw std::invalid_argument(
                "--subject-images was replaced by --subject-handoff, which publishes a copied "
                "model and upright PNG images in subject-handoff/");
        }
        if (flag == L"--subject-image-margin") {
            if (++index == count) {
                throw std::invalid_argument("--subject-image-margin needs pixels");
            }
            options.subjectImageMargin = std::stod(narrow(args[index]));
            if (!(options.subjectImageMargin >= 0.0) || options.subjectImageMargin > 64.0) {
                throw std::invalid_argument("--subject-image-margin must be 0..64 px");
            }
            continue;
        }
        if (flag == L"--long-track-min") {
            if (++index == count) {
                throw std::invalid_argument("--long-track-min needs N");
            }
            options.longTrackMinObservations = std::stoi(narrow(args[index]));
            if (options.longTrackMinObservations < 3 ||
                options.longTrackMinObservations > 16) {
                throw std::invalid_argument("--long-track-min must be 3..16, got " +
                                            std::to_string(options.longTrackMinObservations));
            }
            continue;
        }
        if (flag == L"--camera-polish-rounds") {
            if (++index == count) {
                throw std::invalid_argument("--camera-polish-rounds needs N");
            }
            options.cameraPolishRounds = std::stoi(narrow(args[index]));
            if (options.cameraPolishRounds < 0 || options.cameraPolishRounds > 8) {
                throw std::invalid_argument("--camera-polish-rounds must be 0..8, got " +
                                            std::to_string(options.cameraPolishRounds));
            }
            continue;
        }
        if (flag == L"--verifier") {
            if (++index == count) {
                throw std::invalid_argument("--verifier needs opencv or native");
            }
            const std::wstring_view value = args[index];
            if (value == L"opencv" || value == L"native") {
                options.verifier = narrow(value);
                options.verifierExplicit = true;
            } else {
                throw std::invalid_argument("--verifier needs opencv or native, got " +
                                            narrow(value));
            }
            continue;
        }
        if ((flag != L"--images" && flag != L"--output") || ++index == count) {
            throw std::invalid_argument(
                "align requires --images DIRECTORY --output DIRECTORY [--device cpu|gpu] "
                "[--extractor opencv|native] [--verifier opencv|native] [--native-pose-refine] [--calibrated-pair-fallback] [--pnp-solver dlt|opencv] "
                "[--pnp-direct-only] [--pnp-multiview-support] [--pnp-min-inliers N] [--two-view-min-inliers N] [--feature-contrast] [--background-isolation] [--camera-polish-rounds N] [--long-track-ba [--long-track-min N]] [--pose-graph] [--global-init] [--camera-qualification [--camera-qualification-guard]] [--camera-qualified-select] [--island-bridge] [--guided-frontier-pnp] [--subject-mode auto|off|require] [--subject-handoff [--subject-image-margin PX]] [--subject-handoff-if-selected] [--cv-refine N] [--focal-guard] [--focal-profile] [--deferred-triangulation] [--structure-quarantine] [--joint-calib] [--joint-calib-pp] [--joint-calib-pp-guard] [--rank-common] [--rank-reproj] [--feature-contrast-threshold N] [--focal-list a,b,c] [--max-images N] [--dense-pacing] [--json]");
        }
        if (flag == L"--images") {
            options.images = args[index];
        } else {
            options.output = args[index];
        }
    }
    if (options.images.empty() || options.output.empty()) {
        throw std::invalid_argument(
            "align requires --images DIRECTORY --output DIRECTORY [--device cpu|gpu] "
            "[--max-images N] [--dense-pacing] [--json]");
    }
    if (options.densePacing && !options.gpu) {
        throw std::invalid_argument(
            "--dense-pacing requires --device gpu: the CPU path has no launch pacing");
    }
    return options;
}

bool hasImageExtension(const std::filesystem::path& path)
{
    std::string extension = path.extension().string();
    std::transform(extension.begin(), extension.end(), extension.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return extension == ".jpg" || extension == ".jpeg" || extension == ".png" ||
           extension == ".tif" || extension == ".tiff" || extension == ".bmp";
}

void writeJson(const Options& options, const arcmesh::sfm::AlignReport& report,
               const std::string& deviceName, double totalSeconds)
{
    using arcmesh::app::writeJsonString;
    std::cout << "{\"schema_version\":1,\"images\":";
    writeJsonString(std::cout, options.images.string());
    std::cout << ",\"output\":";
    writeJsonString(std::cout, options.output.string());
    std::cout << ",\"device\":";
    writeJsonString(std::cout, deviceName);
    std::cout << ",\"extractor\":";
    writeJsonString(std::cout, options.extractor);
    std::cout << ",\"verifier\":";
    writeJsonString(std::cout, options.verifier);
    std::cout << ",\"feature_contrast\":" << (options.featureContrast ? "true" : "false")
              << ",\"feature_contrast_applied\":"
              << (options.featureContrastApplied ? "true" : "false");
    if (options.featureContrastThreshold != 250) {
        std::cout << ",\"feature_contrast_threshold\":" << options.featureContrastThreshold;
    }
    if (options.rankByReprojection) {
        std::cout << ",\"rank_reproj\":true";
    }
    std::cout
              << ",\"background_isolation\":{\"enabled\":"
              << (report.backgroundIsolation.enabled ? "true" : "false")
              << ",\"detected\":" << (report.backgroundIsolation.detected ? "true" : "false")
              << ",\"applied\":" << (report.backgroundIsolation.applied ? "true" : "false")
              << ",\"static_fraction\":" << report.backgroundIsolation.staticFraction
              << ",\"foreground_fraction_median\":"
              << report.backgroundIsolation.foregroundFractionMedian
              << ",\"gain_min\":" << report.backgroundIsolation.gainMin
              << ",\"gain_max\":" << report.backgroundIsolation.gainMax
              << ",\"raw_median_keypoints\":"
              << report.backgroundIsolation.rawMedianKeypoints
              << ",\"reason\":";
    writeJsonString(std::cout, report.backgroundIsolation.reason);
    std::cout << "},\"handoff_mask_source\":";
    writeJsonString(std::cout, report.handoffMaskSource);
    std::cout << ",\"pnp_min_inliers\":" << options.pnpMinInliers
              << ",\"two_view_min_inliers\":" << options.twoViewMinInliers
              << ",\"images_found\":" << report.imagesFound
              << ",\"images_used\":" << report.imagesUsed
              << ",\"images_registered\":" << report.imagesRegistered
              << ",\"pairs_considered\":" << report.pairsConsidered
              << ",\"pairs_verified\":" << report.pairsVerified
              << ",\"pairs_rejected\":" << report.pairsRejected
              << ",\"points\":" << report.points
              << ",\"raw_matches\":" << report.rawMatches
              << ",\"verified_support\":" << report.verifiedSupport
              << ",\"seed_pair\":";
    writeJsonString(std::cout, report.seedPair);
    std::cout << ",\"seed_usable_points\":" << report.seedUsablePoints
              << ",\"merged_submaps\":" << report.mergedSubmaps
              << ",\"subject\":{\"enabled\":" << (report.subject.enabled ? "true" : "false")
              << ",\"abstain\":" << (report.subject.abstain ? "true" : "false")
              << ",\"decision\":";
    writeJsonString(std::cout, report.subject.decisionName);
    std::cout << ",\"reason\":";
    writeJsonString(std::cout, report.subject.reason);
    std::cout << ",\"images\":" << report.subject.images
              << ",\"analyzed_pairs\":" << report.subject.analyzedPairs
              << ",\"plane_pairs\":" << report.subject.planePairs
              << ",\"secondary_pairs\":" << report.subject.secondaryPairs
              << ",\"secondary_background_pairs\":"
              << report.subject.secondaryBackgroundPairs
              << ",\"plane_pair_fraction\":" << report.subject.planePairFraction
              << ",\"candidate_tracks\":" << report.subject.candidateTracks
              << ",\"subject_tracks\":" << report.subject.subjectTracks
              << ",\"subject_views\":" << report.subject.subjectViews
              << ",\"density_peak_tracks\":" << report.subject.densityPeakTracks
              << ",\"density_peak_x\":" << report.subject.densityPeakX
              << ",\"density_peak_y\":" << report.subject.densityPeakY
              << ",\"selected_pairs\":" << report.subject.selectedPairs
              << ",\"selected_matches\":" << report.subject.selectedMatches
              << ",\"median_box_area_fraction\":" << report.subject.medianBoxAreaFraction
              << ",\"ambiguity_separation\":" << report.subject.ambiguitySeparation
              << ",\"depth_refined\":" << (report.subject.depthRefined ? "true" : "false")
              << ",\"depth_cut\":" << report.subject.depthCut
              << ",\"depth_removed\":" << report.subject.depthRemoved
              << ",\"depth_kept\":" << report.subject.depthKept
              << ",\"handoff_images\":" << report.subject.handoffImages
              << ",\"handoff_directory\":";
    writeJsonString(std::cout, report.subject.handoffDirectory);
    std::cout << ",\"boxes\":[";
    for (std::size_t index = 0; index < report.subject.boxes.size(); ++index) {
        if (index != 0) {
            std::cout << ',';
        }
        const auto& box = report.subject.boxes[index];
        std::cout << "{\"valid\":" << (box.valid ? "true" : "false")
                  << ",\"x0\":" << box.x0 << ",\"y0\":" << box.y0
                  << ",\"x1\":" << box.x1 << ",\"y1\":" << box.y1 << '}';
    }
    std::cout << "],\"hulls\":[";
    for (std::size_t index = 0; index < report.subject.hulls.size(); ++index) {
        if (index != 0) {
            std::cout << ',';
        }
        const auto& hull = report.subject.hulls[index];
        std::cout << "{\"image\":";
        writeJsonString(std::cout, hull.image);
        std::cout << ",\"points\":[";
        for (std::size_t pointIndex = 0; pointIndex < hull.points.size(); ++pointIndex) {
            if (pointIndex != 0) {
                std::cout << ',';
            }
            std::cout << '[' << hull.points[pointIndex].first << ','
                      << hull.points[pointIndex].second << ']';
        }
        std::cout << "]}";
    }
    std::cout << "]}"
              << ",\"focal_factor_used\":" << report.focalFactorUsed
              << ",\"refined_focal_px\":" << report.refinedFocalPx
              << ",\"refined_k1\":" << report.refinedK1
              << ",\"auto_policy\":{\"triggered\":"
              << (report.autoPolicyTriggered ? "true" : "false")
              << ",\"used\":" << (report.autoPolicyUsed ? "true" : "false")
              << ",\"first_registered\":" << report.autoPolicyFirstRegistered
              << ",\"policy_registered\":" << report.autoPolicyPolicyRegistered
              << ",\"seconds\":" << report.autoPolicySeconds << '}'
              << ",\"focal_candidates\":[";
    for (std::size_t index = 0; index < report.focalCandidateScores.size(); ++index) {
        if (index != 0) {
            std::cout << ',';
        }
        writeJsonString(std::cout, report.focalCandidateScores[index]);
    }
    std::cout << ']'
              << ",\"focal_guard\":{\"enabled\":" << (report.focalGuard.enabled ? "true" : "false")
              << ",\"identifiable\":" << (report.focalGuard.identifiable ? "true" : "false")
              << ",\"abstain\":" << (report.focalGuard.abstain ? "true" : "false")
              << ",\"enough_support\":" << (report.focalGuard.enoughSupport ? "true" : "false")
              << ",\"k1_at_bound\":" << (report.focalGuard.k1AtBound ? "true" : "false")
              << ",\"k2_at_bound\":" << (report.focalGuard.k2AtBound ? "true" : "false")
              << ",\"calibration_accepted\":" << (report.focalGuard.calibrationAccepted ? "true" : "false")
              << ",\"points\":" << report.focalGuard.points
              << ",\"images_registered\":" << report.focalGuard.imagesRegistered
              << ",\"focal_px\":" << report.focalGuard.focalPx
              << ",\"k1\":" << report.focalGuard.k1
              << ",\"k2\":" << report.focalGuard.k2
              << ",\"k1_bound\":" << report.focalGuard.k1Bound
              << ",\"k2_bound\":" << report.focalGuard.k2Bound
              << ",\"held_out_before\":" << report.focalGuard.heldOutBefore
              << ",\"held_out_after\":" << report.focalGuard.heldOutAfter
              << ",\"focal_after\":" << report.focalGuard.focalAfter
              << ",\"k1_after\":" << report.focalGuard.k1After
              << ",\"decision\":";
    writeJsonString(std::cout, report.focalGuard.decision);
    std::cout << "},\"focal_profile\":{\"enabled\":"
              << (report.focalProfile.enabled ? "true" : "false")
              << ",\"identifiable\":" << (report.focalProfile.identifiable ? "true" : "false")
              << ",\"abstain\":" << (report.focalProfile.abstain ? "true" : "false")
              << ",\"stable_current\":" << (report.focalProfile.stableCurrent ? "true" : "false")
              << ",\"local_minima\":" << (report.focalProfile.localMinima ? "true" : "false")
              << ",\"start_disagreement\":" << (report.focalProfile.startDisagreement ? "true" : "false")
              << ",\"radial_supported\":" << (report.focalProfile.radialSupported ? "true" : "false")
              << ",\"radial_at_bound\":" << (report.focalProfile.radialAtBound ? "true" : "false")
              << ",\"model_selected\":";
    writeJsonString(std::cout, report.focalProfile.modelSelected);
    std::cout << ",\"observations\":" << report.focalProfile.observations
              << ",\"points\":" << report.focalProfile.points
              << ",\"images\":" << report.focalProfile.images
              << ",\"current_focal_px\":" << report.focalProfile.currentFocalPx
              << ",\"best_focal_px\":" << report.focalProfile.bestFocalPx
              << ",\"uncertainty_pct\":" << report.focalProfile.uncertaintyPct
              << ",\"radial_p10\":" << report.focalProfile.radialSpreadP10
              << ",\"radial_p90\":" << report.focalProfile.radialSpreadP90
              << ",\"motion_deg\":" << report.focalProfile.motionSpanDeg
              << ",\"current_held_sse\":" << report.focalProfile.currentHeldSse
              << ",\"best_held_sse\":" << report.focalProfile.bestHeldSse
              << ",\"pinhole\":[";
    for (std::size_t index = 0; index < report.focalProfile.pinhole.size(); ++index) {
        if (index != 0) std::cout << ',';
        const auto& sample = report.focalProfile.pinhole[index];
        std::cout << "{\"scale\":" << sample.scale << ",\"focal_px\":" << sample.focalPx
                  << ",\"train_sse\":" << sample.trainSse
                  << ",\"held_out_sse\":" << sample.heldOutSse
                  << ",\"ok\":" << (sample.ok ? "true" : "false") << '}';
    }
    std::cout << "],\"radial\":[";
    for (std::size_t index = 0; index < report.focalProfile.radial.size(); ++index) {
        if (index != 0) std::cout << ',';
        const auto& sample = report.focalProfile.radial[index];
        std::cout << "{\"scale\":" << sample.scale << ",\"focal_px\":" << sample.focalPx
                  << ",\"train_sse\":" << sample.trainSse
                  << ",\"held_out_sse\":" << sample.heldOutSse
                  << ",\"ok\":" << (sample.ok ? "true" : "false") << '}';
    }
    std::cout << "],\"decision\":";
    writeJsonString(std::cout, report.focalProfile.decision);
    std::cout << "},\"global_init\":{\"ok\":" << (report.globalSfm.ok ? "true" : "false")
              << ",\"decision\":";
    writeJsonString(std::cout, report.globalSfm.decision);
    std::cout << ",\"views\":" << report.globalSfm.views
              << ",\"edges\":" << report.globalSfm.edges
              << ",\"fit_edges\":" << report.globalSfm.fitEdges
              << ",\"held_out_edges\":" << report.globalSfm.heldOutEdges
              << ",\"inlier_edges\":" << report.globalSfm.inlierEdges
              << ",\"tracks\":" << report.globalSfm.tracks
              << ",\"points\":" << report.globalSfm.points
              << ",\"rotation_rms_deg\":" << report.globalSfm.rotationRmsDeg
              << ",\"rotation_p90_deg\":" << report.globalSfm.rotationP90Deg
              << ",\"rotation_max_deg\":" << report.globalSfm.rotationMaxDeg
              << ",\"rotation_sigma_deg\":" << report.globalSfm.rotationSigmaDeg
              << ",\"rotation_fit_rms_deg\":" << report.globalSfm.rotationFitRmsDeg
              << ",\"rotation_fit_inlier_edges\":" << report.globalSfm.rotationFitInlierEdges
              << ",\"rotation_held_out_mean_deg\":"
              << report.globalSfm.rotationHeldOutMeanDeg
              << ",\"rotation_held_out_median_deg\":"
              << report.globalSfm.rotationHeldOutMedianDeg
              << ",\"rotation_held_out_p90_deg\":"
              << report.globalSfm.rotationHeldOutP90Deg
              << ",\"rotation_held_out_inlier_fraction\":"
              << report.globalSfm.rotationHeldOutInlierFraction
              << ",\"rotation_restarts_used\":" << report.globalSfm.rotationRestartsUsed
              << ",\"edges_removed\":" << report.globalSfm.edgesRemoved
              << ",\"translation_rms\":" << report.globalSfm.translationRms
              << ",\"translation_min_eigenvalue\":"
              << report.globalSfm.translationMinEigenvalue
              << ",\"translation_max_eigenvalue\":"
              << report.globalSfm.translationMaxEigenvalue
              << ",\"translation_condition\":" << report.globalSfm.translationCondition
              << ",\"translation_nullity\":" << report.globalSfm.translationNullity
              << ",\"translation_negative_scale_fraction\":"
              << report.globalSfm.translationNegativeScaleFraction
              << ",\"fit_mean_reprojection_px\":"
              << report.globalSfm.fitMeanReprojection
              << ",\"fit_median_reprojection_px\":"
              << report.globalSfm.fitMedianReprojection
              << ",\"held_out_tracks\":" << report.globalSfm.heldOutTracks
              << ",\"held_out_mean_reprojection_px\":"
              << report.globalSfm.heldOutMeanReprojection
              << ",\"held_out_p90_reprojection_px\":"
              << report.globalSfm.heldOutP90Reprojection
              << ",\"held_out_pass_fraction\":"
              << report.globalSfm.heldOutPassFraction
              << ",\"mean_reprojection_px\":" << report.globalSfm.meanReprojection
              << ",\"median_reprojection_px\":" << report.globalSfm.medianReprojection
              << "},\"island_bridge\":{\"enabled\":"
              << (report.islandBridge.enabled ? "true" : "false")
              << ",\"islands_detected\":" << report.islandBridge.islandsDetected
              << ",\"islands_attempted\":" << report.islandBridge.islandsAttempted
              << ",\"islands_bootstrapped\":" << report.islandBridge.islandsBootstrapped
              << ",\"islands_accepted\":" << report.islandBridge.islandsAccepted
              << ",\"added_views\":" << report.islandBridge.addedViews
              << ",\"bridge_tracks\":" << report.islandBridge.bridgeTracks
              << ",\"fit_tracks\":" << report.islandBridge.fitTracks
              << ",\"held_out_tracks\":" << report.islandBridge.heldOutTracks
              << ",\"strong_insertions\":" << report.islandBridge.strongInsertions
              << ",\"weak_insertions\":" << report.islandBridge.weakInsertions
              << ",\"pnp_growth_views\":" << report.islandBridge.pnpGrowthViews
              << ",\"strict_held_out_inliers\":"
              << report.islandBridge.strictHeldOutInliers
              << ",\"strict_held_out_median_px\":"
              << report.islandBridge.strictHeldOutMedianPx
              << ",\"strict_held_out_p90_px\":"
              << report.islandBridge.strictHeldOutP90Px
              << ",\"post_ba_held_out_inliers\":"
              << report.islandBridge.postBaHeldOutInliers
              << ",\"post_ba_held_out_median_px\":"
              << report.islandBridge.postBaHeldOutMedianPx
              << ",\"post_ba_held_out_p90_px\":"
              << report.islandBridge.postBaHeldOutP90Px
              << ",\"held_out_inliers\":" << report.islandBridge.heldOutInliers
              << ",\"held_out_stage\":";
    writeJsonString(std::cout, report.islandBridge.heldOutStage);
    std::cout << ",\"scale\":" << report.islandBridge.scale
              << ",\"held_out_median_px\":" << report.islandBridge.heldOutMedianPx
              << ",\"held_out_p90_px\":" << report.islandBridge.heldOutP90Px
              << ",\"parallax_median_deg\":" << report.islandBridge.parallaxMedianDeg
              << ",\"seconds\":" << report.islandBridge.seconds
              << ",\"decision\":";
    writeJsonString(std::cout, report.islandBridge.decision);
    std::cout << ",\"details\":[";
    for (std::size_t index = 0; index < report.islandBridge.details.size(); ++index) {
        if (index != 0) {
            std::cout << ',';
        }
        writeJsonString(std::cout, report.islandBridge.details[index]);
    }
    std::cout << "]}"
              << ",\"mean_reprojection_error_px\":" << report.meanReprojectionError
              << ",\"median_reprojection_error_px\":" << report.medianReprojectionError
              << ",\"pair_refit_multiview\":{\"enabled\":"
              << (report.pairRefitMultiview.enabled ? "true" : "false")
              << ",\"proposals\":" << report.pairRefitMultiview.proposals
              << ",\"gate_passing\":" << report.pairRefitMultiview.gatePassing
              << ",\"accepted\":" << report.pairRefitMultiview.accepted
              << ",\"rejected\":" << report.pairRefitMultiview.rejected
              << ",\"insufficient\":" << report.pairRefitMultiview.insufficient
              << ",\"independent_tracks\":" << report.pairRefitMultiview.independentTracks
              << ",\"improved_tracks\":" << report.pairRefitMultiview.improvedTracks
              << ",\"worsened_tracks\":" << report.pairRefitMultiview.worsenedTracks
              << ",\"median_improvement_px\":"
              << report.pairRefitMultiview.medianImprovementPx
              << ",\"rebuilt\":" << (report.pairRefitMultiview.rebuilt ? "true" : "false")
              << ",\"model_accepted\":"
              << (report.pairRefitMultiview.modelAccepted ? "true" : "false")
              << ",\"baseline_registered\":"
              << report.pairRefitMultiview.baselineRegistered
              << ",\"refit_registered\":" << report.pairRefitMultiview.refitRegistered
              << ",\"baseline_common_capped_mean_px\":"
              << report.pairRefitMultiview.baselineCommonCappedMeanPx
              << ",\"baseline_common_penalized\":"
              << report.pairRefitMultiview.baselineCommonPenalized
              << ",\"refit_common_capped_mean_px\":"
              << report.pairRefitMultiview.refitCommonCappedMeanPx
              << ",\"refit_common_penalized\":"
              << report.pairRefitMultiview.refitCommonPenalized
              << ",\"proposal_seconds\":" << report.pairRefitMultiview.proposalSeconds
              << ",\"rebuild_seconds\":" << report.pairRefitMultiview.rebuildSeconds
              << ",\"decision\":";
    writeJsonString(std::cout, report.pairRefitMultiview.decision);
    std::cout << ",\"details\":[";
    for (std::size_t index = 0; index < report.pairRefitMultiview.details.size(); ++index) {
        if (index != 0) {
            std::cout << ',';
        }
        writeJsonString(std::cout, report.pairRefitMultiview.details[index]);
    }
    std::cout << "]}"
              << ",\"camera_qualification\":{\"enabled\":"
              << (report.cameraQualification.enabled ? "true" : "false")
              << ",\"cameras\":" << report.cameraQualification.cameras
              << ",\"folds\":" << report.cameraQualification.folds
              << ",\"groups\":" << report.cameraQualification.groups
              << ",\"scored_groups\":" << report.cameraQualification.scoredGroups
              << ",\"abstained_groups\":" << report.cameraQualification.abstainedGroups
              << ",\"scored_cameras\":" << report.cameraQualification.scoredCameras
              << ",\"pose_scored_cameras\":"
              << report.cameraQualification.poseScoredCameras
              << ",\"ambiguous_pose_cameras\":"
              << report.cameraQualification.ambiguousPoseCameras
              << ",\"ambiguous_pose_folds\":"
              << report.cameraQualification.ambiguousPoseFolds
              << ",\"ambiguous_pose_fraction\":"
              << report.cameraQualification.ambiguousPoseFraction
              << ",\"scored_folds\":" << report.cameraQualification.scoredFolds
              << ",\"abstained_folds\":" << report.cameraQualification.abstainedFolds
              << ",\"failing_folds\":" << report.cameraQualification.failingFolds
              << ",\"coverage\":" << report.cameraQualification.coverage
              << ",\"group_coverage\":"
              << report.cameraQualification.groupCoverage
              << ",\"grouped_folds\":"
              << (report.cameraQualification.groupedFolds ? "true" : "false")
              << ",\"pose_local_optimization\":"
              << (report.cameraQualification.poseLocalOptimization ? "true" : "false")
              << ",\"pose_diagnose_plain_refit\":"
              << (report.cameraQualification.poseDiagnosePlainRefit ? "true" : "false")
              << ",\"pose_refit_cost_improvement_px\":"
              << report.cameraQualification.poseRefitCostImprovementPx
              << ",\"pose_refit_cost_improvement_fraction\":"
              << report.cameraQualification.poseRefitCostImprovementFraction
              << ",\"maximum_ambiguous_pose_fraction\":"
              << report.cameraQualification.maximumAmbiguousPoseFraction
              << ",\"minimum_scored_groups\":"
              << report.cameraQualification.minimumScoredGroups
              << ",\"minimum_group_coverage\":"
              << report.cameraQualification.minimumGroupCoverage
              << ",\"group_direction_separation_deg\":"
              << report.cameraQualification.groupDirectionSeparationDeg
              << ",\"group_center_separation_rel\":"
              << report.cameraQualification.groupCenterSeparationRel
              << ",\"minimum_training_cameras_per_group\":"
              << report.cameraQualification.minimumTrainingCamerasPerGroup
              << ",\"median_missing_fraction\":"
              << report.cameraQualification.medianMissingFraction
              << ",\"projection_median_px\":"
              << report.cameraQualification.projectionMedianPx
              << ",\"projection_p90_px\":"
              << report.cameraQualification.projectionP90Px
              << ",\"projection_worst_px\":"
              << report.cameraQualification.projectionWorstPx
              << ",\"pose_rotation_median_deg\":"
              << report.cameraQualification.poseRotationMedianDeg
              << ",\"pose_rotation_p90_deg\":"
              << report.cameraQualification.poseRotationP90Deg
              << ",\"pose_rotation_worst_deg\":"
              << report.cameraQualification.poseRotationWorstDeg
              << ",\"pose_center_median_rel\":"
              << report.cameraQualification.poseCenterMedianRel
              << ",\"pose_center_p90_rel\":"
              << report.cameraQualification.poseCenterP90Rel
              << ",\"pose_center_worst_rel\":"
              << report.cameraQualification.poseCenterWorstRel
              << ",\"baseline_required\":"
              << (report.cameraQualification.baselineRequired ? "true" : "false")
              << ",\"baseline_admission\":{\"enabled\":"
              << (report.cameraQualification.baseline.enabled ? "true" : "false")
              << ",\"required\":"
              << (report.cameraQualification.baselineRequired ? "true" : "false")
              << ",\"tracks_considered\":"
              << report.cameraQualification.baseline.tracksConsidered
              << ",\"eligible_tracks\":"
              << report.cameraQualification.baseline.eligibleTracks
              << ",\"supported_tracks\":"
              << report.cameraQualification.baseline.supportedTracks
              << ",\"coverage\":"
              << report.cameraQualification.baseline.coverage
              << ",\"median_max_baseline_ratio\":"
              << report.cameraQualification.baseline.medianMaxBaselineRatio
              << ",\"median_max_parallax_deg\":"
              << report.cameraQualification.baseline.medianMaxParallaxDeg
              << ",\"p25_max_baseline_ratio\":"
              << report.cameraQualification.baseline.p25MaxBaselineRatio
              << ",\"camera_center_diameter\":"
              << report.cameraQualification.baseline.cameraCenterDiameter
              << ",\"median_point_depth\":"
              << report.cameraQualification.baseline.medianPointDepth
              << ",\"camera_to_depth_ratio\":"
              << report.cameraQualification.baseline.cameraToDepthRatio
              << ",\"camera_to_depth_pass\":"
              << (report.cameraQualification.baseline.cameraToDepthPass ? "true" : "false")
              << ",\"pairs_evaluated\":"
              << report.cameraQualification.baseline.pairsEvaluated
              << ",\"rotation_only_pairs\":"
              << report.cameraQualification.baseline.rotationOnlyPairs
              << ",\"translation_pairs\":"
              << report.cameraQualification.baseline.translationPairs
              << ",\"translation_pair_fraction\":"
              << report.cameraQualification.baseline.translationPairFraction
              << ",\"rotation_only_residual_px\":"
              << report.cameraQualification.baseline.rotationOnlyResidualPx
              << ",\"minimum_translation_pair_fraction\":"
              << report.cameraQualification.baseline.minimumTranslationPairFraction
              << ",\"translation_parallax_pass\":"
              << (report.cameraQualification.baseline.translationParallaxPass ? "true" : "false")
              << ",\"structure_planarity_ratio\":"
              << report.cameraQualification.baseline.structurePlanarityRatio
              << ",\"low_baseline_planarity_threshold\":"
              << report.cameraQualification.baseline.lowBaselinePlanarityThreshold
              << ",\"minimum_structure_planarity_ratio\":"
              << report.cameraQualification.baseline.minimumStructurePlanarityRatio
              << ",\"low_baseline_planarity_pass\":"
              << (report.cameraQualification.baseline.lowBaselinePlanarityPass ? "true" : "false")
              << ",\"minimum_baseline_ratio\":"
              << report.cameraQualification.baseline.minimumBaselineRatio
              << ",\"minimum_parallax_deg\":"
              << report.cameraQualification.baseline.minimumParallaxDeg
              << ",\"minimum_coverage\":"
              << report.cameraQualification.baseline.minimumCoverage
              << ",\"minimum_tracks\":"
              << report.cameraQualification.baseline.minimumTracks
              << ",\"enough_tracks\":"
              << (report.cameraQualification.baseline.enoughTracks ? "true" : "false")
              << ",\"pass\":"
              << (report.cameraQualification.baseline.pass ? "true" : "false")
              << ",\"abstain\":"
              << (report.cameraQualification.baseline.abstain ? "true" : "false")
              << ",\"reason\":";
    writeJsonString(std::cout, report.cameraQualification.baseline.reason);
    std::cout << "}"
              << ",\"pass\":"
              << (report.cameraQualification.pass ? "true" : "false")
              << ",\"abstain\":"
              << (report.cameraQualification.abstain ? "true" : "false")
              << ",\"seconds\":" << report.cameraQualificationSeconds
              << ",\"decision\":";
    writeJsonString(std::cout, report.cameraQualification.decision);
    std::cout << ",\"fold_results\":[";
    for (std::size_t index = 0; index < report.cameraQualification.foldResults.size();
         ++index) {
        if (index != 0) {
            std::cout << ',';
        }
        const auto& fold = report.cameraQualification.foldResults[index];
        std::cout << "{\"held_out\":";
        writeJsonString(std::cout, fold.name);
        std::cout << ",\"grouped\":" << (fold.grouped ? "true" : "false")
                  << ",\"group_index\":" << fold.groupIndex
                  << ",\"member_count\":"
                  << static_cast<int>(fold.memberNames.size())
                  << ",\"members\":[";
        for (std::size_t member = 0; member < fold.memberNames.size(); ++member) {
            if (member != 0) {
                std::cout << ',';
            }
            writeJsonString(std::cout, fold.memberNames[member]);
        }
        std::cout << "],\"training_cameras\":" << fold.trainingCameras
                  << ",\"buffered_cameras\":" << fold.bufferedCameras
                  << ",\"group_span_direction_deg\":"
                  << fold.groupSpanDirectionDeg
                  << ",\"minimum_training_direction_separation_deg\":"
                  << fold.minimumTrainingDirectionSeparationDeg
                  << ",\"minimum_training_center_separation_rel\":"
                  << fold.minimumTrainingCenterSeparationRel
                  << ",\"scored\":" << (fold.scored ? "true" : "false")
                  << ",\"abstained\":" << (fold.abstained ? "true" : "false")
                  << ",\"reason\":";
        writeJsonString(std::cout, fold.reason);
        std::cout << ",\"expected_tracks\":" << fold.expectedTracks
                  << ",\"scorable_tracks\":" << fold.scorableTracks
                  << ",\"missing_tracks\":" << fold.missingTracks
                  << ",\"missing_fraction\":" << fold.missingFraction
                  << ",\"median_triangulation_angle_deg\":"
                  << fold.medianTriangulationAngleDeg
                  << ",\"projection_median_px\":" << fold.projectionMedianPx
                  << ",\"projection_p90_px\":" << fold.projectionP90Px
                  << ",\"projection_capped_mean_px\":"
                  << fold.projectionCappedMeanPx
                  << ",\"pose_scored\":" << (fold.poseScored ? "true" : "false")
                  << ",\"pose_points\":" << fold.posePoints
                  << ",\"pose_inliers\":" << fold.poseInliers
                  << ",\"pose_inlier_fraction\":" << fold.poseInlierFraction
                  << ",\"pose_reprojection_px\":" << fold.poseReprojectionPx
                  << ",\"pose_rotation_median_deg\":"
                  << fold.poseRotationMedianDeg
                  << ",\"pose_rotation_error_deg\":" << fold.poseRotationErrorDeg
                  << ",\"pose_center_median_rel\":" << fold.poseCenterMedianRel
                  << ",\"pose_center_error_rel\":" << fold.poseCenterErrorRel
                  << ",\"point_spread_ratio\":" << fold.pointSpreadRatio
                  << ",\"pose_ambiguous\":"
                  << (fold.poseAmbiguous ? "true" : "false")
                  << ",\"cameras\":[";
        for (std::size_t cameraIndex = 0;
             cameraIndex < fold.cameraResults.size(); ++cameraIndex) {
            if (cameraIndex != 0) {
                std::cout << ',';
            }
            const auto& camera = fold.cameraResults[cameraIndex];
            std::cout << "{\"camera\":";
            writeJsonString(std::cout, camera.name);
            std::cout << ",\"camera_index\":" << camera.cameraIndex
                      << ",\"projected\":"
                      << (camera.projected ? "true" : "false")
                      << ",\"expected_tracks\":" << camera.expectedTracks
                      << ",\"scorable_tracks\":" << camera.scorableTracks
                      << ",\"missing_tracks\":" << camera.missingTracks
                      << ",\"missing_fraction\":" << camera.missingFraction
                      << ",\"projection_median_px\":"
                      << camera.projectionMedianPx
                      << ",\"projection_p90_px\":" << camera.projectionP90Px
                      << ",\"projection_capped_mean_px\":"
                      << camera.projectionCappedMeanPx
                      << ",\"pose_scored\":"
                      << (camera.poseScored ? "true" : "false")
                      << ",\"pose_points\":" << camera.posePoints
                      << ",\"pose_inliers\":" << camera.poseInliers
                      << ",\"pose_inlier_fraction\":"
                      << camera.poseInlierFraction
                      << ",\"pose_reprojection_px\":"
                      << camera.poseReprojectionPx
                      << ",\"pose_rotation_error_deg\":"
                      << camera.poseRotationErrorDeg
                      << ",\"pose_center_error_rel\":"
                      << camera.poseCenterErrorRel
                      << ",\"point_spread_ratio\":"
                      << camera.pointSpreadRatio
                      << ",\"plain_pose_scored\":"
                      << (camera.plainPoseScored ? "true" : "false")
                      << ",\"plain_pose_inliers\":"
                      << camera.plainPoseInliers
                      << ",\"plain_pose_inlier_fraction\":"
                      << camera.plainPoseInlierFraction
                      << ",\"plain_pose_reprojection_px\":"
                      << camera.plainPoseReprojectionPx
                      << ",\"plain_pose_rotation_error_deg\":"
                      << camera.plainPoseRotationErrorDeg
                      << ",\"plain_pose_center_error_rel\":"
                      << camera.plainPoseCenterErrorRel
                      << ",\"candidate_pose_cost_px\":"
                      << camera.candidatePoseCostPx
                      << ",\"refit_pose_cost_px\":"
                      << camera.refitPoseCostPx
                      << ",\"pose_cost_improvement_px\":"
                      << camera.poseCostImprovementPx
                      << ",\"pose_cost_improvement_fraction\":"
                      << camera.poseCostImprovementFraction
                      << ",\"pose_ambiguous\":"
                      << (camera.poseAmbiguous ? "true" : "false")
                      << ",\"pose_cost_fails\":"
                      << (camera.poseCostFails ? "true" : "false")
                      << ",\"pose_decision\":";
            writeJsonString(std::cout, camera.poseDecision);
            std::cout << '}';
        }
        std::cout << "]}";
    }
    std::cout << "]}"
              << ",\"seconds\":{\"total\":" << totalSeconds
              << ",\"extraction\":" << report.extractionSeconds
              << ",\"matching\":" << report.matchingSeconds
              << ",\"verification\":" << report.verificationSeconds
              << ",\"registration\":" << report.registrationSeconds
              << ",\"bundle\":" << report.bundleSeconds
              // Whole-search accounting (see AlignReport): the legacy keys above are
              // winner-only; these totals cover every candidate and every attempt.
              << ",\"shared_verification\":" << report.sharedVerificationSeconds
              << ",\"verification_total\":" << report.verificationSecondsTotal
              << ",\"registration_total\":" << report.registrationSecondsTotal
              << ",\"bundle_total\":" << report.bundleSecondsTotal
              << ",\"candidate_total\":" << report.candidateSecondsTotal
              << ",\"final_refinement\":" << report.finalRefinementSeconds
              << ",\"post_candidate\":" << report.postCandidateSeconds
              << ",\"driver\":" << report.driverSeconds
              << ",\"other\":" << report.otherSeconds
              << ",\"auto_policy_seconds\":" << report.autoPolicySeconds << '}';
    // Draft: the span end is sampled here, at report emission, so every
    // exit path (success/rejected/caught) carries the same definition:
    // align invocation begin -> JSON report emission. printHuman paths
    // never reach this writer and emit no qpc object (collector reads the
    // JSON report only, which is the monitored shape).
    std::cout << ",\"qpc\":{\"begin\":" << report.qpcBegin << ",\"end\":" << alignQpcNow()
              << ",\"frequency_hz\":" << report.qpcFrequencyHz << '}';
    std::cout << ",\"focal_candidate_timings\":[";
    for (std::size_t index = 0; index < report.focalCandidateTimings.size(); ++index) {
        const auto& timing = report.focalCandidateTimings[index];
        if (index != 0) {
            std::cout << ',';
        }
        std::cout << "{\"attempt\":" << timing.attempt << ",\"label\":";
        writeJsonString(std::cout, timing.label);
        std::cout << ",\"focal_factor\":" << timing.focalFactor
                  << ",\"total_seconds\":" << timing.totalSeconds
                  << ",\"verification_seconds\":" << timing.verificationSeconds
                  << ",\"registration_seconds\":" << timing.registrationSeconds
                  << ",\"bundle_seconds\":" << timing.bundleSeconds
                  << ",\"qualification_seconds\":" << timing.qualificationSeconds
                  << ",\"images_registered\":" << timing.imagesRegistered
                  << ",\"failed\":" << (timing.failed ? "true" : "false") << ",\"failure\":";
        writeJsonString(std::cout, timing.failure);
        std::cout << '}';
    }
    std::cout << ']';
    std::cout << ",\"skipped_images\":[";
    for (std::size_t index = 0; index < report.skippedImages.size(); ++index) {
        if (index != 0) {
            std::cout << ',';
        }
        writeJsonString(std::cout, report.skippedImages[index]);
    }
    std::cout << "],\"rejected_pairs\":[";
    for (std::size_t index = 0; index < report.rejectedPairs.size(); ++index) {
        if (index != 0) {
            std::cout << ',';
        }
        writeJsonString(std::cout, report.rejectedPairs[index]);
    }
    std::cout << "],\"failure\":";
    writeJsonString(std::cout, report.failure);
    std::cout << "}\n";
}

void printHuman(const Options& options, const arcmesh::sfm::AlignReport& report,
                const std::string& deviceName, double totalSeconds)
{
    std::cout << "device: " << deviceName << ", extractor: " << options.extractor << '\n'
              << "images: " << report.imagesFound << " found, " << report.imagesUsed
              << " used, " << report.imagesRegistered << " registered, " << report.points
              << " points\n"
              << "pairs: " << report.pairsConsidered << " considered, " << report.pairsVerified
              << " verified, " << report.pairsRejected << " rejected\n"
              << "reprojection: mean " << report.meanReprojectionError << " px, median "
              << report.medianReprojectionError << " px\n";
    if (report.autoPolicyTriggered) {
        std::cout << "auto policy: triggered " << report.autoPolicyFirstRegistered
                  << " registered by default, policy run registered "
                  << report.autoPolicyPolicyRegistered << ", used "
                  << (report.autoPolicyUsed ? 1 : 0) << '\n';
    }
    if (report.focalGuard.enabled) {
        std::cout << "focal guard: identifiable " << (report.focalGuard.identifiable ? 1 : 0)
                  << ", abstain " << (report.focalGuard.abstain ? 1 : 0) << ", focal_px "
                  << report.focalGuard.focalPx << ", k1 " << report.focalGuard.k1 << ", k2 "
                  << report.focalGuard.k2 << ", decision " << report.focalGuard.decision << '\n';
    }
    if (!report.globalSfm.decision.empty()) {
        std::cout << "global init: ok " << (report.globalSfm.ok ? 1 : 0) << ", decision "
                  << report.globalSfm.decision << ", views " << report.globalSfm.views
                  << ", edges " << report.globalSfm.edges << ", points "
                  << report.globalSfm.points << ", rotation_rms_deg "
                  << report.globalSfm.rotationRmsDeg << ", translation_rms "
                  << report.globalSfm.translationRms << '\n';
    }
    if (report.focalProfile.enabled) {
        std::cout << "focal profile: identifiable "
                  << (report.focalProfile.identifiable ? 1 : 0) << ", abstain "
                  << (report.focalProfile.abstain ? 1 : 0) << ", model "
                  << report.focalProfile.modelSelected << ", current_focal_px "
                  << report.focalProfile.currentFocalPx << ", best_focal_px "
                  << report.focalProfile.bestFocalPx << ", uncertainty_pct "
                  << report.focalProfile.uncertaintyPct << ", start_disagreement "
                  << (report.focalProfile.startDisagreement ? 1 : 0) << ", decision "
                  << report.focalProfile.decision << '\n';
    }
    if (report.pairRefitMultiview.enabled) {
        std::cout << "pair-refit multiview: proposals "
                  << report.pairRefitMultiview.proposals << ", gate_passing "
                  << report.pairRefitMultiview.gatePassing << ", accepted "
                  << report.pairRefitMultiview.accepted << ", rejected "
                  << report.pairRefitMultiview.rejected << ", insufficient "
                  << report.pairRefitMultiview.insufficient << ", independent_tracks "
                  << report.pairRefitMultiview.independentTracks << ", rebuilt "
                  << (report.pairRefitMultiview.rebuilt ? 1 : 0) << ", model_accepted "
                  << (report.pairRefitMultiview.modelAccepted ? 1 : 0) << ", decision "
                  << report.pairRefitMultiview.decision << '\n';
    }
    if (report.cameraQualification.enabled) {
        std::cout << "camera qualification: " << report.cameraQualification.decision
                  << ", scored_folds " << report.cameraQualification.scoredFolds << "/"
                  << report.cameraQualification.folds << ", failing_folds "
                  << report.cameraQualification.failingFolds << ", projection_median_px "
                  << report.cameraQualification.projectionMedianPx
                  << ", pose_rotation_median_deg "
                  << report.cameraQualification.poseRotationMedianDeg
                  << ", pose_center_median_rel "
                  << report.cameraQualification.poseCenterMedianRel
                  << ", baseline_required "
                  << (report.cameraQualification.baselineRequired ? 1 : 0)
                  << ", baseline_ratio "
                  << report.cameraQualification.baseline.medianMaxBaselineRatio
                  << " (min " << report.cameraQualification.baseline.minimumBaselineRatio
                  << "), camera_to_depth "
                  << report.cameraQualification.baseline.cameraToDepthRatio
                  << " (min " << report.cameraQualification.baseline.minimumBaselineRatio
                  << "), translation_pairs "
                  << report.cameraQualification.baseline.translationPairs << "/"
                  << report.cameraQualification.baseline.pairsEvaluated
                  << " (min "
                  << report.cameraQualification.baseline.minimumTranslationPairFraction
                  << "), structure_planarity "
                  << report.cameraQualification.baseline.structurePlanarityRatio
                  << " (min "
                  << report.cameraQualification.baseline.minimumStructurePlanarityRatio
                  << " below "
                  << report.cameraQualification.baseline.lowBaselinePlanarityThreshold
                  << "), baseline_parallax_deg "
                  << report.cameraQualification.baseline.medianMaxParallaxDeg
                  << " (min " << report.cameraQualification.baseline.minimumParallaxDeg
                  << "), baseline_coverage "
                  << report.cameraQualification.baseline.coverage
                  << " (min " << report.cameraQualification.baseline.minimumCoverage
                  << "), baseline_pass "
                  << (report.cameraQualification.baseline.pass ? 1 : 0) << '\n';
    }
    if (report.islandBridge.enabled) {
        std::cout << "island bridge: " << report.islandBridge.decision
                  << ", detected " << report.islandBridge.islandsDetected
                  << ", attempted " << report.islandBridge.islandsAttempted
                  << ", bootstrapped " << report.islandBridge.islandsBootstrapped
                  << ", accepted " << report.islandBridge.islandsAccepted
                  << ", added " << report.islandBridge.addedViews
                  << ", strong " << report.islandBridge.strongInsertions
                  << ", weak " << report.islandBridge.weakInsertions
                  << ", pnp_growth " << report.islandBridge.pnpGrowthViews
                  << ", bridge_tracks " << report.islandBridge.bridgeTracks
                  << ", held_out " << report.islandBridge.heldOutTracks
                  << ", strict_px " << report.islandBridge.strictHeldOutMedianPx
                  << "/" << report.islandBridge.strictHeldOutP90Px
                  << ", post_ba_px " << report.islandBridge.postBaHeldOutMedianPx
                  << "/" << report.islandBridge.postBaHeldOutP90Px
                  << ", parallax_median_deg " << report.islandBridge.parallaxMedianDeg
                  << '\n';
    }
    std::cout
              << "seconds: total " << totalSeconds << ", extraction " << report.extractionSeconds
              << ", matching " << report.matchingSeconds << ", verification "
              << report.verificationSeconds << ", registration "
              << report.registrationSeconds << ", bundle " << report.bundleSeconds << '\n'
              << "seconds whole-search: verification_total " << report.verificationSecondsTotal
              << " (shared " << report.sharedVerificationSeconds << "), registration_total "
              << report.registrationSecondsTotal << ", bundle_total " << report.bundleSecondsTotal
              << ", candidate_total " << report.candidateSecondsTotal << " over "
              << report.focalCandidateTimings.size() << " candidates, final_refinement "
              << report.finalRefinementSeconds << ", post_candidate " << report.postCandidateSeconds
              << ", driver " << report.driverSeconds << ", other " << report.otherSeconds << '\n'
              << "model: " << options.output.string() << '\n';
    for (const std::string& entry : report.skippedImages) {
        std::cout << "skipped: " << entry << '\n';
    }
    for (const std::string& entry : report.rejectedPairs) {
        std::cout << "rejected pair: " << entry << '\n';
    }
    if (!report.failure.empty()) {
        std::cout << "failure: " << report.failure << '\n';
    }
}

} // namespace

int runAlign(int count, wchar_t* const args[])
{
    using namespace arcmesh;
    using namespace arcmesh::sfm;
    const auto started = std::chrono::steady_clock::now();
    bool jsonRequested = false;
    for (int index = 0; index < count; ++index) {
        if (std::wstring_view(args[index]) == L"--json") {
            jsonRequested = true;
        }
    }
    Options options;
    std::string deviceName = "cpu";
    AlignReport report; // Carries diagnostics out of the catch block on early failures.
    report.qpcBegin = alignQpcNow();
    report.qpcFrequencyHz = alignQpcFrequency();
    try {
        options = parse(count, args);
        // Never overwrite or delete a caller path: refuse a pre-existing destination up front.
        std::error_code existsEc;
        if (std::filesystem::exists(options.output, existsEc)) {
            throw std::runtime_error("output path already exists, refusing to overwrite: " +
                                     options.output.string());
        }
        if (existsEc) {
            throw std::runtime_error("cannot inspect output path " + options.output.string() +
                                     ": " + existsEc.message());
        }
        std::vector<std::filesystem::path> files;
        for (const auto& entry : std::filesystem::directory_iterator(options.images)) {
            if (entry.is_regular_file() && hasImageExtension(entry.path())) {
                files.push_back(entry.path());
            }
        }
        std::sort(files.begin(), files.end());
        if (files.size() < 2) {
            throw std::runtime_error("align needs at least two images in " +
                                     options.images.string() + ", found " +
                                     std::to_string(files.size()));
        }
        if (static_cast<int>(files.size()) > options.maxImages) {
            throw std::runtime_error("align found " + std::to_string(files.size()) +
                                     " images, above --max-images " +
                                     std::to_string(options.maxImages) +
                                     "; raise --max-images explicitly, no frame is dropped silently");
        }
        report.imagesFound = static_cast<int>(files.size());
        if (options.extractor == "opencv" && !opencvExtractorAvailable()) {
            throw std::runtime_error(
                "align --extractor opencv requires a build with the pinned OpenCV pack "
                "(ARCMESH_HAVE_OPENCV); use --extractor native");
        }

        std::vector<ImageFeatures> features;
        std::vector<std::vector<std::uint8_t>> featureMasks; // parallel to features before sort
        const auto extractionStart = std::chrono::steady_clock::now();
        // One extraction pass over all decoded images. When `normalized` is set, the
        // OpenCV SIFT preconditioner (sub-pixel Gaussian + CLAHE local contrast) is used
        // with a lower contrast threshold and a 2000-keypoint cap to keep CPU matching
        // bounded on noisy/JPEG captures.
        const auto extractPass = [&](bool normalized, double contrastThreshold,
                                     int maxKeypoints, std::vector<std::string>* errors) {
            std::vector<ImageFeatures> extracted;
            extracted.reserve(files.size());
            for (std::size_t index = 0; index < files.size(); ++index) {
                const std::string name = files[index].filename().string();
                try {
                    const DecodedImage decoded = decodeImage(files[index]);
                    FeatureOptions featureOptions;
                    featureOptions.maxKeypoints = maxKeypoints;
                    featureOptions.contrastThreshold = contrastThreshold;
                    featureOptions.localContrast = normalized;
                    extracted.push_back(options.extractor == "opencv"
                                            ? extractFeaturesOpencv(decoded.pixels, index + 1, name,
                                                                    featureOptions)
                                            : extractFeatures(decoded.pixels, index + 1, name,
                                                              featureOptions));
                } catch (const std::exception& error) {
                    if (errors != nullptr) {
                        errors->push_back(name + ": " + error.what());
                    }
                }
            }
            return extracted;
        };
        // Object captures keep the full raw SIFT set (8000 cap): the contrast threshold is
        // lower than the SIFT paper default because these captures are softly lit
        // (measured: 0.04 -> ~300-1000 kps/image). The opt-in `--feature-contrast`
        // preconditioner is applied to the whole capture only when the raw extractor finds
        // a sparse image set (median < 250 keypoints/image): soft-lit/matte/JPEG captures
        // then gain repeatable local-contrast keypoints, while ordinary high-contrast
        // captures keep the historical extraction cost and descriptors byte-identical.
        bool isolationApplied = false;
        if (options.backgroundIsolation) {
            report.backgroundIsolation.enabled = true;
            struct DecodedInput {
                std::string name;
                LinearImage image;
            };
            std::vector<DecodedInput> decodedInputs;
            std::vector<std::string> decodeErrors;
            decodedInputs.reserve(files.size());
            for (std::size_t index = 0; index < files.size(); ++index) {
                const std::string name = files[index].filename().string();
                try {
                    DecodedImage decoded = decodeImage(files[index]);
                    decodedInputs.push_back({name, std::move(decoded.pixels)});
                } catch (const std::exception& error) {
                    decodeErrors.push_back(name + ": " + error.what());
                }
            }
            if (decodedInputs.size() >= 3) {
                std::vector<LinearImage> rawImages;
                rawImages.reserve(decodedInputs.size());
                for (const DecodedInput& input : decodedInputs) {
                    rawImages.push_back(input.image);
                }
                const arcmesh::sfm::BackgroundSeparation separation =
                    arcmesh::sfm::analyzeStaticBackground(rawImages);
                report.backgroundIsolation.detected = separation.detected;
                report.backgroundIsolation.staticFraction = separation.staticFraction;
                report.backgroundIsolation.foregroundFractionMedian =
                    separation.foregroundFractionMedian;
                report.backgroundIsolation.gainMin = separation.gainMin;
                report.backgroundIsolation.gainMax = separation.gainMax;
                report.backgroundIsolation.reason = separation.reason;
                if (separation.detected) {
                    if (options.extractor != "opencv") {
                        throw std::runtime_error(
                            "align --background-isolation requires --extractor opencv: the "
                            "native extractor cannot apply the RGB foreground detection mask");
                    }
                    isolationApplied = true;
                    // Exposure/white-balance-normalised copies are used only for feature
                    // extraction; the handoff copies the original source bytes.
                    std::vector<LinearImage> normalizedImages(decodedInputs.size());
                    for (std::size_t index = 0; index < decodedInputs.size(); ++index) {
                        normalizedImages[index] = decodedInputs[index].image;
                        auto& rgba = normalizedImages[index].rgba;
                        for (std::size_t pixel = 0;
                             pixel < decodedInputs[index].image.pixelCount(); ++pixel) {
                            for (int channel = 0; channel < 3; ++channel) {
                                rgba[pixel * 4 + static_cast<std::size_t>(channel)] =
                                    static_cast<float>(
                                        rgba[pixel * 4 + static_cast<std::size_t>(channel)] /
                                        std::max(1e-9, separation.gains[index]
                                                           [static_cast<std::size_t>(channel)]));
                            }
                        }
                    }
                    const auto extractMasked =
                        [&](bool normalizedContrast, double contrastThreshold, int maxKeypoints,
                            std::vector<std::string>* errors) {
                            std::vector<ImageFeatures> outFeatures;
                            std::vector<std::vector<std::uint8_t>> outMasks;
                            outFeatures.reserve(decodedInputs.size());
                            outMasks.reserve(decodedInputs.size());
                            for (std::size_t index = 0; index < decodedInputs.size(); ++index) {
                                try {
                                    FeatureOptions featureOptions;
                                    featureOptions.maxKeypoints = maxKeypoints;
                                    featureOptions.contrastThreshold = contrastThreshold;
                                    featureOptions.localContrast = normalizedContrast;
                                    featureOptions.detectionMask =
                                        &separation.foregroundMasks[index];
                                    ImageFeatures item = extractFeaturesOpencv(
                                        normalizedImages[index], index + 1,
                                        decodedInputs[index].name, featureOptions);
                                    outFeatures.push_back(std::move(item));
                                    outMasks.push_back(separation.foregroundMasks[index]);
                                } catch (const std::exception& error) {
                                    if (errors != nullptr) {
                                        errors->push_back(decodedInputs[index].name + ": " +
                                                          error.what());
                                    }
                                }
                            }
                            return std::make_pair(std::move(outFeatures), std::move(outMasks));
                        };
                    std::vector<std::string> rawErrors = decodeErrors;
                    auto [rawFeatures, rawMasks] =
                        extractMasked(false, 0.02, 8000, &rawErrors);
                    std::vector<std::size_t> counts;
                    counts.reserve(rawFeatures.size());
                    for (const ImageFeatures& item : rawFeatures) {
                        counts.push_back(item.keypoints.size());
                    }
                    std::size_t rawMedianCount = 0;
                    if (!counts.empty()) {
                        std::sort(counts.begin(), counts.end());
                        rawMedianCount = counts[counts.size() / 2];
                    }
                    report.backgroundIsolation.rawMedianKeypoints =
                        static_cast<int>(rawMedianCount);
                    // Foreground-masked raw SIFT support is measured on the subject only;
                    // below ~500 keypoints/image the sparse graph can leave focal
                    // selection ambiguous even when it registers every view, so the local
                    // contrast pass is triggered earlier than the whole-image legacy 250.
                    if (options.featureContrast && rawMedianCount < 500) {
                        std::vector<std::string> normalizedErrors = decodeErrors;
                        auto [enhancedFeatures, enhancedMasks] =
                            extractMasked(true, 0.01, 2000, &normalizedErrors);
                        if (enhancedFeatures.size() >= 2 || rawFeatures.size() < 2) {
                            features = std::move(enhancedFeatures);
                            featureMasks = std::move(enhancedMasks);
                            report.skippedImages = std::move(normalizedErrors);
                            options.featureContrastApplied = true;
                        } else {
                            features = std::move(rawFeatures);
                            featureMasks = std::move(rawMasks);
                            report.skippedImages = std::move(rawErrors);
                            options.featureContrastApplied = false;
                        }
                    } else {
                        features = std::move(rawFeatures);
                        featureMasks = std::move(rawMasks);
                        report.skippedImages = std::move(rawErrors);
                        options.featureContrastApplied = false;
                    }
                    report.backgroundIsolation.applied = true;
                }
            } else {
                report.backgroundIsolation.reason =
                    "fewer than three images decoded; static-background analysis skipped";
            }
        }
        if (!isolationApplied) {
            std::vector<std::string> rawErrors;
            std::vector<ImageFeatures> rawFeatures =
                extractPass(false, 0.02, 8000, &rawErrors);
            if (options.featureContrast) {
                std::vector<std::size_t> counts;
                counts.reserve(rawFeatures.size());
                for (const ImageFeatures& item : rawFeatures) {
                    counts.push_back(item.keypoints.size());
                }
                std::size_t medianCount = 0;
                if (!counts.empty()) {
                    std::sort(counts.begin(), counts.end());
                    medianCount = counts[counts.size() / 2];
                }
                if (medianCount < static_cast<std::size_t>(options.featureContrastThreshold)) {
                    if (options.extractor != "opencv") {
                        throw std::runtime_error(
                            "align --feature-contrast requires --extractor opencv when the "
                            "capture has sparse raw SIFT support (median " +
                            std::to_string(medianCount) + " keypoints/image < 250)");
                    }
                    std::vector<std::string> normalizedErrors;
                    features = extractPass(true, 0.01, 2000, &normalizedErrors);
                    report.skippedImages = std::move(normalizedErrors);
                    options.featureContrastApplied = true;
                } else {
                    features = std::move(rawFeatures);
                    report.skippedImages = std::move(rawErrors);
                    options.featureContrastApplied = false;
                }
            } else {
                features = std::move(rawFeatures);
                report.skippedImages = std::move(rawErrors);
            }
        }
        report.extractionSeconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - extractionStart)
                .count();
        report.imagesUsed = static_cast<int>(features.size());
        if (features.size() < 2) {
            throw std::runtime_error("fewer than two images could be decoded and extracted: " +
                                     std::to_string(features.size()));
        }

        std::optional<DeviceContext> context;
        DeviceContext* contextPointer = nullptr;
        if (options.gpu) {
            const auto discovery = discoverArcDevices();
            if (!discovery.selected || discovery.ambiguous) {
                throw std::runtime_error(
                    "align --device gpu requires the selected Arc A770; use --device cpu for the "
                    "CPU reference");
            }
            context.emplace(discovery.selected->device);
            context->setDensePacing(options.densePacing);
            contextPointer = &*context;
            deviceName = discovery.devices[discovery.selected->index].name;
            if (std::getenv("ARCMESH_ALIGN_TRACE") != nullptr) {
                std::fprintf(stderr, "[trace] gpu context ready: %s\n", deviceName.c_str());
                std::fflush(stderr);
            }
        }

        if (options.verifier == "opencv" && !opencvVerifierAvailable()) {
            throw std::runtime_error(
                "align --verifier opencv requires a build with the pinned OpenCV pack "
                "(ARCMESH_HAVE_OPENCV); use --verifier native");
        }
        // Assign image ids in content-key order so the exported model is invariant under
        // file renaming/reordering, not just the internal processing. Keep any parallel
        // foreground masks attached to their feature records through the same permutation.
        {
            std::vector<std::size_t> order(features.size());
            for (std::size_t index = 0; index < order.size(); ++index) {
                order[index] = index;
            }
            std::stable_sort(order.begin(), order.end(), [&](std::size_t first, std::size_t second) {
                const std::uint64_t keyFirst = featureContentKey(features[first]);
                const std::uint64_t keySecond = featureContentKey(features[second]);
                if (keyFirst != keySecond) {
                    return keyFirst < keySecond;
                }
                return features[first].imageId < features[second].imageId;
            });
            std::vector<ImageFeatures> reordered;
            reordered.reserve(features.size());
            const bool hasMasks = featureMasks.size() == features.size();
            std::vector<std::vector<std::uint8_t>> reorderedMasks;
            if (hasMasks) {
                reorderedMasks.reserve(featureMasks.size());
            }
            for (const std::size_t position : order) {
                reordered.push_back(std::move(features[position]));
                if (hasMasks) {
                    reorderedMasks.push_back(std::move(featureMasks[position]));
                }
            }
            features = std::move(reordered);
            if (hasMasks) {
                featureMasks = std::move(reorderedMasks);
            }
        }
        for (std::size_t index = 0; index < features.size(); ++index) {
            features[index].imageId = index + 1;
        }
        // Preserve the RGB foreground masks by image name before the feature vector is
        // consumed by alignFeatures, then re-align them with output.features for handoff.
        std::vector<std::pair<std::string, std::vector<std::uint8_t>>> savedFeatureMasks;
        if (isolationApplied && featureMasks.size() == features.size()) {
            savedFeatureMasks.reserve(features.size());
            for (std::size_t index = 0; index < features.size(); ++index) {
                savedFeatureMasks.emplace_back(features[index].name, std::move(featureMasks[index]));
            }
            featureMasks.clear();
        }

        AlignOptions alignOptions;
        alignOptions.maximumImages = options.maxImages;
        alignOptions.verifier = options.verifier == "opencv" ? PairVerifier::OpenCV
                                                              : PairVerifier::Native;
        alignOptions.pnpSolver = options.pnpSolver;
        alignOptions.pnp.minimumInliers = options.pnpMinInliers;
        alignOptions.pnpRequireDirectVerifiedEdge = options.pnpDirectOnly;
        alignOptions.pnpRequireMultiviewSupport = options.pnpMultiviewSupport;
        alignOptions.cameraPolishRounds = options.cameraPolishRounds;
        alignOptions.cvRefineIterations = options.cvRefineIterations;
        alignOptions.deferredTriangulation = options.deferredTriangulation;
        alignOptions.structureQuarantine = options.structureQuarantine;
        alignOptions.jointCalibrationK2 = options.jointCalibrationK2;
        alignOptions.jointCalibrationPP = options.jointCalibrationPP;
        alignOptions.jointCalibrationPPGuard = options.jointCalibrationPPGuard;
        alignOptions.rankByCommonScore = options.rankByCommonScore;
        alignOptions.rankByReprojection = options.rankByReprojection;
        alignOptions.focalObservabilityGuard = options.focalGuard;
        alignOptions.focalProfile = options.focalProfile;
        if (alignOptions.structureQuarantine && alignOptions.cvRefineIterations <= 0) {
            throw std::invalid_argument(
                "--structure-quarantine requires --cv-refine N (its held-out guard); the "
                "standalone combination is rejected because its scoring partition is not "
                "excluded from bootstrap, so it is not an independent validation");
        }
        alignOptions.cameraPolishVerbose = options.cameraPolishVerbose;
        alignOptions.longTrackBa = options.longTrackBa;
        alignOptions.longTrackMinObservations = options.longTrackMinObservations;
        alignOptions.poseGraph = options.poseGraph;
        alignOptions.globalInit = options.globalInit;
        alignOptions.twoView.refineDegeneratePose = options.refineDegeneratePose;
        alignOptions.twoView.calibratedEssentialRefit = options.calibratedEssentialRefit;
        alignOptions.twoView.minimumInliers = options.twoViewMinInliers;
        alignOptions.pnp.localOptimization = options.pnpLocalOptimization;
        alignOptions.calibratedPairFallback = options.calibratedPairFallback;
        alignOptions.cameraQualification = options.cameraQualification;
        alignOptions.cameraQualificationGuard = options.cameraQualificationGuard;
        alignOptions.cameraQualifiedSelection = options.cameraQualifiedSelect;
        alignOptions.islandBridge = options.islandBridge;
        alignOptions.guidedFrontierPnp = options.guidedFrontierPnp;
        if (options.islandBridge && options.globalInit) {
            throw std::invalid_argument(
                "--island-bridge repairs incremental registration growth and cannot be "
                "combined with --global-init, which bypasses that growth path");
        }
        alignOptions.subjectMode = options.subjectMode;
        if (options.pairRefit && options.verifier != "opencv") {
            throw std::invalid_argument(
                "--pair-refit requires --verifier opencv; the refit is implemented in the "
                "OpenCV verifier");
        }
        if (options.pairRefitMultiview && options.verifier != "opencv") {
            throw std::invalid_argument(
                "--pair-refit-multiview requires --verifier opencv; the refit proposal is "
                "implemented in the OpenCV verifier");
        }
        if (options.pairRefitMultiview && options.pairRefit) {
            throw std::invalid_argument(
                "--pair-refit-multiview is the admitted successor path and cannot be combined "
                "with the legacy --pair-refit; choose one");
        }
        alignOptions.twoView.refitOnInliers = options.pairRefit;
        alignOptions.pairRefitMultiview = options.pairRefitMultiview;
        if (!options.focalList.empty()) {
            // Explicit override: evaluate EXACTLY the listed hypotheses. Setting the prior
            // factor to the first listed entry makes the driver's always-append-prior logic a
            // no-op, so no undeclared hypothesis is evaluated or exported.
            alignOptions.focalCandidates = options.focalList;
            alignOptions.focalPriorFactor = options.focalList.front();
        }
        if (std::getenv("ARCMESH_ALIGN_TRACE") != nullptr) {
            std::fprintf(stderr, "[trace] alignFeatures begin, images=%zu\n", features.size());
            std::fflush(stderr);
        }
        // Opt-in diagnostic sink (ARCMESH_ALIGN_DEBUG=1): per-camera PnP and submap-merge
        // lines from the incremental driver. Evaluation-only; no inference path reads it.
        std::function<void(const std::string&)> debugSink;
        if (std::getenv("ARCMESH_ALIGN_DEBUG") != nullptr) {
            debugSink = [](const std::string& line) {
                std::fprintf(stderr, "[align-debug] %s\n", line.c_str());
                std::fflush(stderr);
            };
            alignOptions.debugLog = &debugSink;
        }
        // CPU auto-policy eligibility (release decision 2026-12-14): DEMOTED to
        // opt-in. Two frozen confirmations (camera-recovery-auto K1-K4 and
        // camera-recovery-release L1-L4) showed the retry policy registers ring
        // captures unreliably across seeds (24/24, 17/24, 13/24, 11/24-failed on
        // box/sphere rings), so the plain shipped default keeps legacy behavior
        // exactly and the retry runs only on explicit `--auto-policy`. The GPU
        // path never retries. When requested and the first run is incomplete,
        // the same extracted features are retried once with the measured policy
        // (OpenCV verifier when available, LO-RANSAC PnP, common-score focal
        // ranking, island bridge); adoption follows the unit-tested
        // autoPolicyShouldAdopt rule - publishable-and-better only, so a failed
        // retry preserves the first run's model and failure diagnostics exactly.
        bool autoEligible = !options.gpu && !options.autoPolicyDisabled &&
                            options.autoPolicyExplicit;
        if (autoEligible && options.autoPolicyExplicit && options.verifier == "opencv" &&
            options.pnpLocalOptimization && options.rankByCommonScore &&
            options.islandBridge) {
            // Explicit flags already constitute the full retry policy: a second
            // identical run would only repeat the deliberate arm, so skip it.
            autoEligible = false;
        }
        std::vector<ImageFeatures> featuresForAuto;
        if (autoEligible) {
            featuresForAuto = features;
        }
        const arcmesh::sfm::BackgroundIsolationReport isolationReport =
            report.backgroundIsolation;
        AlignOutput output = alignFeatures(contextPointer, std::move(features), alignOptions);
        if (std::getenv("ARCMESH_ALIGN_TRACE") != nullptr) {
            if (contextPointer != nullptr) {
                const auto memory = contextPointer->memoryStats();
                std::fprintf(stderr, "[trace] matching peak_owned_bytes=%llu\n",
                             static_cast<unsigned long long>(memory.peakOwnedBytes));
            }
            std::fprintf(stderr, "[trace] alignFeatures done\n");
            std::fflush(stderr);
        }
        const double extractionSeconds = report.extractionSeconds;
        report = output.report;
        report.extractionSeconds = extractionSeconds; // alignFeatures does not time extraction
        report.backgroundIsolation = isolationReport;
        if (autoEligible &&
            (report.imagesRegistered < report.imagesUsed || !report.failure.empty())) {
            report.autoPolicyTriggered = true;
            report.autoPolicyFirstRegistered = report.imagesRegistered;
            AlignOptions policyOptions = alignOptions;
            if (opencvVerifierAvailable()) {
                policyOptions.verifier = PairVerifier::OpenCV;
            }
            policyOptions.pnp.localOptimization = true;
            policyOptions.rankByCommonScore = true;
            policyOptions.islandBridge = true;
            // Whole-search accounting across attempts: the retry's times are merged
            // into the final report whether adopted or not, so totalSeconds can be
            // reconciled with both searches instead of only the reported one.
            const AlignReport firstTimingReport = report;
            const auto mergeTimingTotals = [](AlignReport& dst, const AlignReport& src,
                                              int attempt) {
                dst.matchingSeconds += src.matchingSeconds;
                dst.sharedVerificationSeconds += src.sharedVerificationSeconds;
                dst.verificationSecondsTotal += src.verificationSecondsTotal;
                dst.registrationSecondsTotal += src.registrationSecondsTotal;
                dst.bundleSecondsTotal += src.bundleSecondsTotal;
                dst.candidateSecondsTotal += src.candidateSecondsTotal;
                dst.finalRefinementSeconds += src.finalRefinementSeconds;
                dst.postCandidateSeconds += src.postCandidateSeconds;
                dst.otherSeconds += src.otherSeconds;
                dst.driverSeconds += src.driverSeconds;
                for (auto timing : src.focalCandidateTimings) {
                    timing.attempt = attempt;
                    dst.focalCandidateTimings.push_back(std::move(timing));
                }
            };
            const auto policyStart = std::chrono::steady_clock::now();
            try {
                AlignOutput policyOutput =
                    alignFeatures(nullptr, std::move(featuresForAuto), policyOptions);
                const double policyWall = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - policyStart).count();
                report.autoPolicyPolicyRegistered = policyOutput.report.imagesRegistered;
                // Evidence-qualified adoption (unit-tested rule): only a
                // publishable retry may replace the default; a failed retry
                // leaves the default model and failure diagnostics untouched,
                // whatever its registered count.
                const bool policyBetter = autoPolicyShouldAdopt(
                    report.imagesRegistered, !report.failure.empty(),
                    policyOutput.report.imagesRegistered,
                    !policyOutput.report.failure.empty());
                if (policyBetter) {
                    const int firstRegistered = report.autoPolicyFirstRegistered;
                    const int policyRegistered = report.autoPolicyPolicyRegistered;
                    output = std::move(policyOutput);
                    report = output.report;
                    report.extractionSeconds = extractionSeconds;
                    report.backgroundIsolation = isolationReport;
                    report.autoPolicyTriggered = true;
                    report.autoPolicyUsed = true;
                    report.autoPolicyFirstRegistered = firstRegistered;
                    report.autoPolicyPolicyRegistered = policyRegistered;
                    report.autoPolicySeconds = policyWall;
                    // Merge the first attempt's accounting back in (attempt 0 first,
                    // then the adopted attempt's entries stamped 1).
                    auto adoptedTimings = report.focalCandidateTimings;
                    report.focalCandidateTimings.clear();
                    mergeTimingTotals(report, firstTimingReport, 0);
                    for (auto& timing : adoptedTimings) {
                        timing.attempt = 1;
                        report.focalCandidateTimings.push_back(std::move(timing));
                    }
                    if (policyOptions.verifier == PairVerifier::OpenCV) {
                        options.verifier = "opencv";
                    }
                } else {
                    // Not adopted: the default model/diagnostics stand, but the
                    // retry's elapsed search is still accounted.
                    mergeTimingTotals(report, policyOutput.report, 1);
                    report.autoPolicySeconds = policyWall;
                }
            } catch (const std::exception&) {
                // Policy retry failed internally: keep the default run's diagnostics
                // and refusal exactly as a legacy invocation would report them. The
                // thrown attempt's internal stage times are lost with its output;
                // its wall time is still recorded.
                report.autoPolicyPolicyRegistered = 0;
                report.autoPolicySeconds = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - policyStart).count();
            }
        }
        // Re-align saved RGB foreground masks with the features the driver kept.
        std::vector<std::vector<std::uint8_t>> masksForOutput;
        bool foregroundHandoffAvailable = false;
        if (isolationApplied && !savedFeatureMasks.empty()) {
            masksForOutput.resize(output.features.size());
            bool allFound = !output.features.empty();
            for (std::size_t index = 0; index < output.features.size(); ++index) {
                bool foundMask = false;
                for (const auto& entry : savedFeatureMasks) {
                    if (entry.first == output.features[index].name &&
                        entry.second.size() ==
                            static_cast<std::size_t>(output.features[index].width) *
                                output.features[index].height) {
                        masksForOutput[index] = entry.second;
                        foundMask = true;
                        break;
                    }
                }
                if (!foundMask) {
                    allFound = false;
                    break;
                }
            }
            foregroundHandoffAvailable = allFound;
        }
        const double totalSeconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        if (report.imagesRegistered < 2 || !report.failure.empty()) {
            // Rejected run: structured diagnostics (skipped/unregistered cameras, phase times),
            // exit non-zero, and no model is written.
            if (options.json) {
                writeJson(options, report, deviceName, totalSeconds);
            } else {
                printHuman(options, report, deviceName, totalSeconds);
            }
            std::cerr << "align failed: registered "
                      << std::to_string(report.imagesRegistered) << " of "
                      << std::to_string(report.imagesUsed) << " images: " << report.failure
                      << '\n';
            return 1;
        }
        if (options.focalGuard && report.focalGuard.enabled && report.focalGuard.abstain) {
            // Fail closed before publishing a model: a bound-saturated or unsupported
            // calibration is not identifiable from the RGB tracks and must not bias a
            // dense mesh. The JSON report carries the guard evidence.
            if (options.json) {
                writeJson(options, report, deviceName, totalSeconds);
            } else {
                printHuman(options, report, deviceName, totalSeconds);
            }
            std::cerr << "align abstained: focal/distortion observability guard: "
                      << report.focalGuard.decision << '\n';
            return 3;
        }
        if (options.focalProfile && report.focalProfile.enabled &&
            report.focalProfile.abstain) {
            if (options.json) {
                writeJson(options, report, deviceName, totalSeconds);
            } else {
                printHuman(options, report, deviceName, totalSeconds);
            }
            std::cerr << "align abstained: focal profile: "
                      << report.focalProfile.decision << '\n';
            return 3;
        }
        // Publish through a unique owned staging sibling created with exclusive creation. Only
        // this staging directory is ever removed; the destination is never deleted.
        std::filesystem::path staging;
        for (int attempt = 0; attempt < 64; ++attempt) {
            const std::filesystem::path candidate =
                options.output.string() + ".partial-" +
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
                "-" + std::to_string(attempt);
            std::error_code createEc;
            if (std::filesystem::create_directory(candidate, createEc)) {
                staging = candidate;
                break;
            }
            if (createEc) {
                throw std::runtime_error("cannot create staging directory " +
                                         candidate.string() + ": " + createEc.message());
            }
        }
        if (staging.empty()) {
            throw std::runtime_error("cannot create a unique staging directory next to " +
                                     options.output.string());
        }
        try {
            (void)writeColmapTextModel(output.model, output.features, staging);
            const bool motionSubject =
                report.subject.decision == arcmesh::sfm::SubjectDecision::Subject &&
                !report.subject.hulls.empty();
            const bool foregroundSubject = foregroundHandoffAvailable;
            const bool selectedSubject = motionSubject || foregroundSubject;
            if (options.subjectHandoff && !selectedSubject) {
                throw std::runtime_error(
                    "--subject-handoff requires a selected subject; no handoff was published");
            }
            if ((options.subjectHandoff || options.subjectHandoffIfSelected) && selectedSubject) {
                if (foregroundSubject) {
                    const auto handoff = arcmesh::sfm::writeSubjectHandoff(
                        output.model, output.features, report.subject.hulls, options.images,
                        staging / "subject-handoff", options.subjectImageMargin, &masksForOutput);
                    report.handoffMaskSource = "foreground_mask";
                    report.subject.handoffImages = static_cast<int>(handoff.images);
                    report.subject.handoffDirectory = "subject-handoff";
                } else {
                    const auto handoff = arcmesh::sfm::writeSubjectHandoff(
                        output.model, output.features, report.subject.hulls, options.images,
                        staging / "subject-handoff", options.subjectImageMargin);
                    report.handoffMaskSource = "subject_hull";
                    report.subject.handoffImages = static_cast<int>(handoff.images);
                    report.subject.handoffDirectory = "subject-handoff";
                }
            }
            std::error_code appearedEc;
            if (std::filesystem::exists(options.output, appearedEc)) {
                throw std::runtime_error("output path appeared during the run, refusing to "
                                         "overwrite: " + options.output.string());
            }
            std::error_code renameEc;
            std::filesystem::rename(staging, options.output, renameEc);
            if (renameEc) {
                throw std::runtime_error("cannot publish model to " + options.output.string() +
                                         ": " + renameEc.message());
            }
        } catch (...) {
            std::error_code cleanupEc;
            std::filesystem::remove_all(staging, cleanupEc); // Only our own staging directory.
            throw;
        }
        if (options.json) {
            writeJson(options, report, deviceName, totalSeconds);
        } else {
            printHuman(options, report, deviceName, totalSeconds);
        }
        return 0;
    } catch (const std::exception& error) {
        const double totalSeconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        if (report.failure.empty()) {
            report.failure = error.what();
        }
        if (jsonRequested) {
            writeJson(options, report, deviceName, totalSeconds);
        }
        std::cerr << "align failed: " << error.what() << '\n';
        return 1;
    }
}
