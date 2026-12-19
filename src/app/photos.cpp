#include "app/dense_backend.h"
#include "app/json_escape.h"
#include "app/json_read.h"
#include "app/photos_publication.h"
#include "colmap/model.h"
#include "geometry/capture_envelope.h"
#include "image/decode.h"
#include "image/encode.h"
#include "sfm/background_separation.h"
#include "sfm/photometric_normalization.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

int runAlign(int count, wchar_t* const args[]);
int runReconstruct(int count, wchar_t* const args[]);

namespace {

namespace fs = std::filesystem;
namespace json = arcmesh::app::json_parse;
namespace dense_backend = arcmesh::app::dense_backend;

struct Options {
    fs::path images;
    fs::path output;
    std::string device = "cpu";
    bool json = false;
    // Opt-in experimental candidate from photos-textured-subject confirmation (failed
    // qualification on the c2 surface-quality non-manifold clause; kept experimental).
    bool experimentalSubjectIsolation = false;
    // Opt-in experimental candidate from the lighting/exposure robustness workstream:
    // RGB-only photometric normalisation before alignment and dense reconstruction.
    bool experimentalLightingRobustness = false;
    // Opt-in exported-texture/colour fidelity candidate: keeps the photos-v6
    // normalisation for registration and dense geometry, then recovers albedo-level
    // colours from the original captures at the bake seam (all-view photometric fit).
    bool experimentalTextureFidelity = false;
    // Opt-in reliable-geometry candidate (photos-v9): the texture-fidelity bake
    // plus a hardened shared recovery path — island-bridge registration with
    // descriptor-guided frontier PnP, a fail-closed focal-profile admission in
    // alignment, and a dense/sparse agreement clause at publication. The
    // qualified photos-v6 default is unchanged unless a frozen confirmation
    // passes every preregistered criterion.
    bool experimentalReliableGeometry = false;
    // Opt-in unqualified GPU dense path (dense_backend.h): alignment -
    // including the --auto-policy retry - always stays on the CPU reference;
    // only the reconstruct child is routed to --device gpu, with every
    // existing photos dense setting (128 planes, refine 8 occlusion-aware,
    // consistency 2, cloud range, voxel scale, debris cleanup, preserve
    // export) unchanged. Off by default; --device gpu without this flag is
    // refused so GPU can never be reached accidentally.
    bool experimentalGpuDense = false;
    bool deviceExplicit = false; // true only when --device appears on the line
};

[[nodiscard]] std::string utf8Of(const fs::path& path)
{
    const std::u8string text = path.u8string();
    return std::string(reinterpret_cast<const char*>(text.data()), text.size());
}

[[nodiscard]] std::string readText(const fs::path& path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return {};
    }
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

void writeText(const fs::path& path, const std::string& text)
{
    std::error_code error;
    fs::create_directories(path.parent_path(), error);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("cannot write " + path.generic_string());
    }
    out << text;
    out.close();
    if (!out) {
        throw std::runtime_error("cannot finish writing " + path.generic_string());
    }
}

[[nodiscard]] const json::JsonValue* member(const json::JsonValue& value, std::string_view name)
{
    if (value.kind != json::JsonValue::Kind::object) {
        return nullptr;
    }
    return value.member(name);
}

[[nodiscard]] double numberMember(const json::JsonValue& value, std::string_view name,
                                  double fallback)
{
    const json::JsonValue* item = member(value, name);
    return item != nullptr && item->kind == json::JsonValue::Kind::number ? item->number
                                                                         : fallback;
}

[[nodiscard]] bool boolMember(const json::JsonValue& value, std::string_view name,
                              bool fallback)
{
    const json::JsonValue* item = member(value, name);
    return item != nullptr && item->kind == json::JsonValue::Kind::boolean ? item->boolean
                                                                          : fallback;
}

[[nodiscard]] std::string stringMember(const json::JsonValue& value, std::string_view name)
{
    const json::JsonValue* item = member(value, name);
    return item != nullptr && item->kind == json::JsonValue::Kind::string ? item->text
                                                                         : std::string();
}

[[nodiscard]] bool parseCaptured(const std::string& text, json::JsonValue& value)
{
    // The child commands write one JSON object with --json; on a refusal the
    // align command also prints a human line after it on some paths. Take the
    // first object span rather than requiring the rest of the stream to be
    // whitespace.
    const std::size_t first = text.find('{');
    const std::size_t last = text.rfind('}');
    if (first == std::string::npos || last == std::string::npos || last < first) {
        return false;
    }
    json::JsonReader reader(std::string_view(text).substr(first, last - first + 1));
    if (!reader.parse(value) || value.kind != json::JsonValue::Kind::object) {
        return false;
    }
    return true;
}

struct CapturedRun {
    int rc = 1;
    std::string out;
    std::string err;
};

[[nodiscard]] CapturedRun runCaptured(const std::function<int()>& body)
{
    CapturedRun captured;
    std::ostringstream out;
    std::ostringstream err;
    std::streambuf* oldOut = std::cout.rdbuf(out.rdbuf());
    std::streambuf* oldErr = std::cerr.rdbuf(err.rdbuf());
    try {
        captured.rc = body();
    } catch (...) {
        std::cout.rdbuf(oldOut);
        std::cerr.rdbuf(oldErr);
        throw;
    }
    std::cout.rdbuf(oldOut);
    std::cerr.rdbuf(oldErr);
    captured.out = out.str();
    captured.err = err.str();
    return captured;
}

[[nodiscard]] Options parse(int count, wchar_t* const args[])
{
    Options options;
    auto needValue = [&](int& index) -> const wchar_t* {
        if (++index == count) {
            throw std::invalid_argument("photos option missing its value.");
        }
        return args[index];
    };
    for (int index = 0; index < count; ++index) {
        const std::wstring_view flag = args[index];
        if (flag == L"--json") {
            options.json = true;
        } else if (flag == L"--experimental-subject-isolation") {
            options.experimentalSubjectIsolation = true;
        } else if (flag == L"--experimental-lighting-robustness") {
            options.experimentalLightingRobustness = true;
        } else if (flag == L"--experimental-texture-fidelity") {
            options.experimentalTextureFidelity = true;
        } else if (flag == L"--experimental-reliable-geometry") {
            options.experimentalReliableGeometry = true;
            options.experimentalTextureFidelity = true; // v9 includes the v8 bake
        } else if (flag == L"--experimental-gpu-dense") {
            options.experimentalGpuDense = true;
        } else if (flag == L"--images") {
            options.images = needValue(index);
        } else if (flag == L"--output") {
            options.output = needValue(index);
        } else if (flag == L"--device") {
            const std::wstring value(needValue(index));
            if (options.deviceExplicit) {
                throw std::invalid_argument(dense_backend::kRepeatedDeviceRefusal);
            }
            if (value != L"cpu" && value != L"gpu") {
                throw std::invalid_argument("--device must be cpu or gpu.");
            }
            options.deviceExplicit = true;
            options.device = std::string(value.begin(), value.end());
        } else {
            throw std::invalid_argument("Unknown photos option.");
        }
    }
    // Fail-closed device admission (dense_backend.h), decided here in
    // parsing - before any output directory, alignment or device discovery.
    {
        const auto decision = dense_backend::validatePhotosDevice(
            options.device, options.deviceExplicit, options.experimentalGpuDense);
        if (!decision.accepted) {
            throw std::invalid_argument(decision.error);
        }
        options.device = decision.effectiveDevice;
    }
    if (options.images.empty() || options.output.empty()) {
        throw std::invalid_argument(
            "photos requires --images DIRECTORY --output DIRECTORY [--device cpu|gpu] [--json] "
            "[--experimental-subject-isolation] [--experimental-lighting-robustness] "
            "[--experimental-texture-fidelity] [--experimental-reliable-geometry] "
            "[--experimental-gpu-dense].");
    }
    return options;
}

[[nodiscard]] std::vector<arcmesh::Vec3> cameraCentres(const arcmesh::ColmapModel& model)
{
    std::vector<arcmesh::Vec3> centres;
    centres.reserve(model.images.size());
    for (const auto& [id, image] : model.images) {
        static_cast<void>(id);
        centres.push_back(image.worldToCamera.applyInverse({0.0, 0.0, 0.0}));
    }
    return centres;
}

[[nodiscard]] std::vector<arcmesh::Vec3> sparsePoints(const arcmesh::ColmapModel& model)
{
    std::vector<arcmesh::Vec3> points;
    points.reserve(model.points.size());
    for (const auto& [id, point] : model.points) {
        static_cast<void>(id);
        points.push_back(point.position);
    }
    return points;
}

struct ArtifactRecord {
    bool exists = false;
    std::uintmax_t bytes = 0;
    std::string sha256;
};

[[nodiscard]] ArtifactRecord artifactOf(const fs::path& path)
{
    ArtifactRecord record;
    std::error_code error;
    record.exists = fs::is_regular_file(path, error);
    if (record.exists) {
        record.bytes = fs::file_size(path, error);
        record.sha256 = arcmesh::sha256FileHex(path);
    }
    return record;
}

void writeArtifact(std::ostream& out, const ArtifactRecord& artifact)
{
    out << "{\"exists\":" << (artifact.exists ? "true" : "false")
        << ",\"bytes\":" << artifact.bytes << ",\"sha256\":";
    arcmesh::app::writeJsonText(out, artifact.sha256);
    out << '}';
}

[[nodiscard]] bool hasImageExtension(const fs::path& path)
{
    std::string extension = path.extension().string();
    std::transform(extension.begin(), extension.end(), extension.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return extension == ".jpg" || extension == ".jpeg" || extension == ".png" ||
           extension == ".tif" || extension == ".tiff" || extension == ".bmp";
}

using arcmesh::app::photos::SurfaceQuality;

[[nodiscard]] std::string jsonReport(const Options& options, bool ok,
                                     std::string_view failedStage,
                                     std::string_view reason, const CapturedRun& align,
                                     const json::JsonValue& alignReport,
                                     const arcmesh::CaptureEnvelopeMetrics& metrics,
                                     bool envelopePass,
                                     const std::string& envelopeReason,
                                     const CapturedRun& reconstruct,
                                     const json::JsonValue& reconstructReport,
                                     const fs::path& model,
                                     const fs::path& run,
                                     const std::vector<std::pair<std::string, fs::path>>& artifacts,
                                     const fs::path& reconstructModel = fs::path{},
                                     const SurfaceQuality& surface = SurfaceQuality{},
                                     const fs::path& rejectedRun = fs::path{},
                                     bool subjectHandoffUsed = false,
                                     const arcmesh::sfm::PhotometricNormalizationReport* photometric = nullptr,
                                     const std::string& normalizedImages = std::string())
{
    using arcmesh::app::writeJsonText;
    const bool experimental = options.experimentalSubjectIsolation;
    // Promoted default: photos-v6 lighting/exposure robustness applies to every
    // non-subject-isolation photos run; --experimental-lighting-robustness remains
    // an accepted explicit alias. photos-v4 subject isolation stays experimental.
    const bool lighting = !experimental;
    // A GPU-dense run must never read as the qualified CPU policy: its
    // policy name carries the opt-in suffix in-band, while every CPU run
    // keeps the historical policy string byte-for-byte.
    std::string policyName =
        experimental ? "photos-v4"
                     : (options.experimentalReliableGeometry
                            ? "photos-v9"
                            : (options.experimentalTextureFidelity ? "photos-v8" : "photos-v6"));
    if (options.device == "gpu") {
        policyName += "+experimental-gpu-dense-unqualified";
    }
    // Requested dense provenance. photos always runs the same dense policy
    // (refine 8 with --refine-occ), so the token is pass1-v1 on CPU and
    // pass1-gpu-v1 on the GPU path. The sweep/refine/fuse fields below are
    // the *requested* backends for this attempt; what actually executed is
    // carried separately as executed_device (from the reconstruct child's
    // own report when it ran, else null) so an early failure can never
    // misstate a backend that did not run. An experimental policy
    // (v4/v8/v9) is never reported qualified, even on CPU.
    const bool experimentalPolicy = experimental || options.experimentalTextureFidelity ||
                                    options.experimentalReliableGeometry;
    const auto denseProvenance = dense_backend::provenanceForPhotos(
        options.device, true, true, experimentalPolicy);
    const json::JsonValue* reconstructConfiguration = member(reconstructReport, "configuration");
    const json::JsonValue* reconstructBackend =
        reconstructConfiguration != nullptr
            ? member(*reconstructConfiguration, "dense_backend")
            : nullptr;
    const json::JsonValue* reconstructExecuted =
        reconstructBackend != nullptr ? member(*reconstructBackend, "executed_device")
                                      : nullptr;
    const bool reconstructExecutedKnown = reconstructBackend != nullptr;
    std::ostringstream out;
    out << std::setprecision(12);
    out << "{\"schema_version\":1,\"command\":\"photos\",\"policy\":\""
        << policyName
        << "\",\"publication_policy\":\"surface-quality-v1\","
        << "\"ok\":" << (ok ? "true" : "false") << ",\"failed_stage\":";
    writeJsonText(out, failedStage);
    out << ",\"reason\":";
    writeJsonText(out, reason);
    out << ",\"images\":";
    writeJsonText(out, utf8Of(options.images));
    out << ",\"output\":";
    writeJsonText(out, utf8Of(options.output));
    out << ",\"device\":";
    writeJsonText(out, options.device);
    out << ",\"dense_backend\":{\"align\":\"cpu\",\"opt_in\":"
        << (options.experimentalGpuDense ? "true" : "false")
        << ",\"requested_device\":";
    writeJsonText(out, denseProvenance.requestedDevice);
    out << ",\"sweep\":";
    writeJsonText(out, denseProvenance.sweep);
    out << ",\"refine\":";
    writeJsonText(out, denseProvenance.refine);
    out << ",\"fuse\":";
    writeJsonText(out, denseProvenance.fuse);
    out << ",\"refine_occlusion\":true,\"refine_occlusion_token\":";
    writeJsonText(out, denseProvenance.refineOcclusionToken);
    out << ",\"qualified\":" << (denseProvenance.qualified ? "true" : "false")
        << ",\"qualification\":";
    writeJsonText(out, denseProvenance.qualification);
    out << ",\"reconstruct_executed\":" << (reconstructExecutedKnown ? "true" : "false")
        << ",\"executed_device\":";
    if (reconstructExecuted != nullptr &&
        reconstructExecuted->kind == json::JsonValue::Kind::string) {
        writeJsonText(out, reconstructExecuted->text);
    } else {
        out << "null";
    }
    out << "},\"inference_input\":\"unordered RGB images only\","
        << "\"truth_used\":false,\"reference_calibration_used\":false,"
        << "\"masks_used\":false,\"fixture_metadata_used\":false";
    if (lighting) {
        const arcmesh::sfm::PhotometricNormalizationReport emptyReport;
        const arcmesh::sfm::PhotometricNormalizationReport& p =
            photometric != nullptr ? *photometric : emptyReport;
        out << ",\"photometric_normalization\":{\"enabled\":true,\"version\":\"photometric-v1\","
            << "\"applied\":" << (p.applied ? "true" : "false")
            << ",\"reason\":";
        writeJsonText(out, p.reason);
        out << ",\"foreground_mask_used\":" << (p.foreground_mask_used ? "true" : "false")
            << ",\"background_separation_detected\":"
            << (p.background_separation_detected ? "true" : "false")
            << ",\"static_fraction\":" << p.static_fraction
            << ",\"foreground_fraction_median\":" << p.foreground_fraction_median
            << ",\"gain_min\":" << p.gain_min << ",\"gain_max\":" << p.gain_max
            << ",\"target_luminance\":" << p.target_luminance
            << ",\"sigma_pixels\":" << p.sigma_pixels
            << ",\"grid_factor\":" << p.grid_factor
            << ",\"clamped_channel_values\":" << p.clamped_channel_values
            << ",\"normalized_images\":";
        writeJsonText(out, normalizedImages);
        out << ",\"source_manifest\":";
        writeJsonText(out, utf8Of(options.output / "photometric" / "manifest.json"));
        out << '}';
    }
    if (!experimental && options.experimentalTextureFidelity) {
        std::string fitText;
        for (const char* relative : {"run/photometric-fit.json",
                                     "rejected-run/photometric-fit.json",
                                     "run-candidate/photometric-fit.json"}) {
            const std::string text = readText(options.output / relative);
            if (!text.empty()) {
                fitText = text;
                break;
            }
        }
        while (!fitText.empty() && std::isspace(static_cast<unsigned char>(fitText.back()))) {
            fitText.pop_back();
        }
        out << ",\"texture_fidelity\":{\"enabled\":true,\"version\":\"albedo-recovery-v2\","
               "\"bake_images\":";
        writeJsonText(out, utf8Of(options.images));
        out << ",\"fit\":";
        if (!fitText.empty() && fitText.front() == '{') {
            out << fitText;
        } else {
            out << "null";
        }
        out << '}';
    }
    if (!experimental && options.experimentalReliableGeometry) {
        out << ",\"reliable_geometry\":{\"enabled\":true,\"version\":\"reliable-geometry-v1\""
            << ",\"align_mean_reprojection_px\":"
            << numberMember(alignReport, "mean_reprojection_error_px", 0.0)
            << ",\"align_median_reprojection_px\":"
            << numberMember(alignReport, "median_reprojection_error_px", 0.0)
            << ",\"focal_profile\":";
        const json::JsonValue* focalProfile = member(alignReport, "focal_profile");
        if (focalProfile != nullptr && focalProfile->kind == json::JsonValue::Kind::object) {
            out << "{\"enabled\":" << (boolMember(*focalProfile, "enabled", false) ? "true" : "false")
                << ",\"identifiable\":" << (boolMember(*focalProfile, "identifiable", false) ? "true" : "false")
                << ",\"abstain\":" << (boolMember(*focalProfile, "abstain", false) ? "true" : "false")
                << ",\"best_focal_px\":" << numberMember(*focalProfile, "best_focal_px", 0.0)
                << ",\"uncertainty_pct\":" << numberMember(*focalProfile, "uncertainty_pct", 0.0)
                << ",\"decision\":";
            writeJsonText(out, stringMember(*focalProfile, "decision"));
            out << '}';
        } else {
            out << "null";
        }
        out << '}';
    }
    const bool featureContrastApplied =
        boolMember(alignReport, "feature_contrast_applied", false);
    const bool featureContrastEnabled =
        boolMember(alignReport, "feature_contrast", !experimental);
    const int featureContrastThreshold =
        static_cast<int>(numberMember(alignReport, "feature_contrast_threshold",
                                      experimental ? 250 : 400));
    const bool rankReprojection =
        boolMember(alignReport, "rank_reproj", !experimental);
    const int alignTwoViewMinInliers = static_cast<int>(
        numberMember(alignReport, "two_view_min_inliers", experimental ? 12 : 12));
    const int alignPnpMinInliers = static_cast<int>(
        numberMember(alignReport, "pnp_min_inliers", experimental ? 8 : 8));
    const json::JsonValue* subjectReport = member(alignReport, "subject");
    const std::string subjectDecision =
        subjectReport != nullptr && subjectReport->kind == json::JsonValue::Kind::object
            ? stringMember(*subjectReport, "decision")
            : std::string();
    if (experimental) {
        out << ",\"feature_contrast\":true,\"feature_contrast_applied\":"
            << (featureContrastApplied ? "true" : "false")
            << ",\"subject_mode\":\"auto\",\"subject_decision\":";
        writeJsonText(out, subjectDecision);
        out << ",\"subject_handoff_used\":" << (subjectHandoffUsed ? "true" : "false")
            << ",\"two_view_min_inliers\":12,\"pnp_min_inliers\":8";
        const json::JsonValue* isolation = member(alignReport, "background_isolation");
        out << ",\"background_isolation\":";
        if (isolation != nullptr && isolation->kind == json::JsonValue::Kind::object) {
            out << "{\"enabled\":" << (boolMember(*isolation, "enabled", false) ? "true" : "false")
                << ",\"detected\":" << (boolMember(*isolation, "detected", false) ? "true" : "false")
                << ",\"applied\":" << (boolMember(*isolation, "applied", false) ? "true" : "false")
                << ",\"static_fraction\":" << numberMember(*isolation, "static_fraction", 0.0)
                << ",\"foreground_fraction_median\":"
                << numberMember(*isolation, "foreground_fraction_median", 0.0)
                << ",\"gain_min\":" << numberMember(*isolation, "gain_min", 1.0)
                << ",\"gain_max\":" << numberMember(*isolation, "gain_max", 1.0)
                << ",\"raw_median_keypoints\":"
                << static_cast<std::int64_t>(numberMember(*isolation, "raw_median_keypoints", 0.0))
                << ",\"reason\":";
            writeJsonText(out, stringMember(*isolation, "reason"));
            out << '}';
        } else {
            out << "null";
        }
        out << ",\"handoff_mask_source\":";
        writeJsonText(out, stringMember(alignReport, "handoff_mask_source"));
    } else {
        out << ",\"feature_contrast\":" << (featureContrastEnabled ? "true" : "false")
            << ",\"feature_contrast_applied\":"
            << (featureContrastApplied ? "true" : "false")
            << ",\"feature_contrast_threshold\":" << featureContrastThreshold
            << ",\"rank_reproj\":" << (rankReprojection ? "true" : "false")
            << ",\"subject_mode\":\"off\",\"subject_decision\":";
        writeJsonText(out, subjectDecision);
        out << ",\"subject_handoff_used\":false"
            << ",\"two_view_min_inliers\":" << alignTwoViewMinInliers
            << ",\"pnp_min_inliers\":" << alignPnpMinInliers;
    }
    out << ",\"align\":{\"rc\":" << align.rc << ",\"used\":"
        << static_cast<std::int64_t>(numberMember(alignReport, "images_used", 0.0))
        << ",\"registered\":"
        << static_cast<std::int64_t>(numberMember(alignReport, "images_registered", 0.0))
        << ",\"failure\":";
    writeJsonText(out, stringMember(alignReport, "failure"));
    out << ",\"auto_policy\":";
    const json::JsonValue* autoPolicy = alignReport.kind == json::JsonValue::Kind::object
                                            ? alignReport.member("auto_policy")
                                            : nullptr;
    if (autoPolicy != nullptr && autoPolicy->kind == json::JsonValue::Kind::object) {
        out << "{\"triggered\":" << (boolMember(*autoPolicy, "triggered", false) ? "true" : "false")
            << ",\"used\":" << (boolMember(*autoPolicy, "used", false) ? "true" : "false")
            << ",\"first_registered\":"
            << static_cast<std::int64_t>(numberMember(*autoPolicy, "first_registered", 0.0))
            << ",\"policy_registered\":"
            << static_cast<std::int64_t>(numberMember(*autoPolicy, "policy_registered", 0.0))
            << '}';
    } else {
        out << "null";
    }
    out << "},\"capture_envelope\":{\"passed\":" << (envelopePass ? "true" : "false")
        << ",\"views\":" << metrics.views
        << ",\"nearest_neighbor_max_deg\":" << metrics.nearestNeighborMaxDeg
        << ",\"covering_radius_deg\":" << metrics.coveringRadiusDeg
        << ",\"minimum_views\":24,\"maximum_nearest_neighbor_deg\":35,"
           "\"maximum_covering_radius_deg\":35,\"reason\":";
    writeJsonText(out, envelopeReason);
    out << "},\"reconstruct\":{\"rc\":" << reconstruct.rc << ",\"ok\":"
        << (boolMember(reconstructReport, "ok", false) ? "true" : "false")
        << ",\"failure\":";
    writeJsonText(out, stringMember(reconstructReport, "failure_reason"));
    out << ",\"dense_device\":";
    writeJsonText(out, options.device);
    out << ",\"scale\":0.5,\"planes\":128,\"refine\":8,\"refine_occ\":true,"
           "\"consistency\":2,\"depth_range\":\"cloud-v1\","
           "\"extract_min_weight\":0.1,\"voxel_scale\":1.75,"
           "\"debris_cleanup\":\"debris-v1\",\"keep_largest_component\":false,"
           "\"export_policy\":\"preserve\"";
    if (!reconstructModel.empty()) {
        out << ",\"model_used\":";
        writeJsonText(out, utf8Of(reconstructModel));
    }
    out << "}";
    if (surface.checked) {
        out << ",\"surface_quality\":{\"checked\":true,\"passed\":"
            << (surface.passed ? "true" : "false")
            << ",\"components\":" << surface.components
            << ",\"largest_component_face_fraction\":" << surface.largestFraction
            << ",\"boundary_edges\":" << surface.boundaryEdges
            << ",\"non_manifold_edges\":" << surface.nonManifoldEdges
            << ",\"triangles\":" << surface.triangles;
        if (surface.reliableChecked) {
            out << ",\"sparse_check_views\":" << surface.sparseCheckViews
                << ",\"sparse_check_median_mean_relative\":" << surface.sparseMedianMeanRelative
                << ",\"sparse_check_p90_mean_relative\":" << surface.sparseP90MeanRelative;
        }
        out << ",\"reason\":";
        writeJsonText(out, surface.reason);
        out << '}';
    } else {
        out << ",\"surface_quality\":null";
    }
    out << ",\"artifacts\":{";
    for (std::size_t index = 0; index < artifacts.size(); ++index) {
        if (index != 0) {
            out << ',';
        }
        writeJsonText(out, artifacts[index].first);
        out << ':';
        writeArtifact(out, artifactOf(artifacts[index].second));
    }
    out << "},\"paths\":{\"model\":";
    writeJsonText(out, utf8Of(model));
    out << ",\"run\":";
    writeJsonText(out, utf8Of(run));
    if (!rejectedRun.empty()) {
        out << ",\"rejected_run\":";
        writeJsonText(out, utf8Of(rejectedRun));
    }
    out << "},\"logs\":{\"align_stdout\":";
    writeJsonText(out, utf8Of(options.output / "logs" / "align.stdout.log"));
    out << ",\"align_stderr\":";
    writeJsonText(out, utf8Of(options.output / "logs" / "align.stderr.log"));
    out << ",\"reconstruct_stdout\":";
    writeJsonText(out, utf8Of(options.output / "logs" / "reconstruct.stdout.log"));
    out << ",\"reconstruct_stderr\":";
    writeJsonText(out, utf8Of(options.output / "logs" / "reconstruct.stderr.log"));
    out << "}}\n";
    return out.str();
}

} // namespace

int runPhotos(int count, wchar_t* const args[])
{
    try {
        const Options options = parse(count, args);
        std::error_code error;
        if (!fs::is_directory(options.images, error)) {
            throw std::invalid_argument("photos --images is not a directory: " +
                                        options.images.generic_string());
        }
        if (fs::exists(options.output, error)) {
            throw std::runtime_error(
                "photos refuses an existing --output (" + options.output.generic_string() +
                "); choose a fresh directory so existing captures and artifacts are never "
                "mixed with a new attempt.");
        }
        if (!fs::create_directories(options.output, error)) {
            throw std::runtime_error("cannot create " + options.output.generic_string() + ": " +
                                     error.message());
        }
        const fs::path model = options.output / "model";
        const fs::path run = options.output / "run";
        const bool experimental = options.experimentalSubjectIsolation;
        const bool lighting = !experimental;
        if (options.experimentalSubjectIsolation && options.experimentalLightingRobustness) {
            throw std::invalid_argument(
                "photos accepts at most one experimental branch: choose "
                "--experimental-subject-isolation or --experimental-lighting-robustness.");
        }
        if (options.experimentalSubjectIsolation && options.experimentalTextureFidelity) {
            throw std::invalid_argument(
                "photos accepts at most one experimental branch: choose "
                "--experimental-subject-isolation or --experimental-texture-fidelity.");
        }
        if (options.experimentalSubjectIsolation && options.experimentalReliableGeometry) {
            throw std::invalid_argument(
                "photos accepts at most one experimental branch: choose "
                "--experimental-subject-isolation or --experimental-reliable-geometry.");
        }
        fs::path alignImages = options.images;
        fs::path denseInputImages = options.images;
        fs::path normalizedImagesDir;
        arcmesh::sfm::PhotometricNormalizationReport photometric;
        if (lighting) {
            const fs::path photometricRoot = options.output / "photometric";
            normalizedImagesDir = photometricRoot / "images";
            try {
                std::vector<fs::path> sourceFiles;
                for (const auto& entry : fs::directory_iterator(options.images, error)) {
                    if (entry.is_regular_file() && hasImageExtension(entry.path())) {
                        sourceFiles.push_back(entry.path());
                    }
                }
                std::sort(sourceFiles.begin(), sourceFiles.end());
                if (sourceFiles.size() < 3) {
                    throw std::runtime_error("photometric normalisation needs at least three "
                                             "decodable images, found " +
                                             std::to_string(sourceFiles.size()));
                }
                std::vector<arcmesh::LinearImage> decoded;
                std::vector<std::string> sourceNames;
                std::vector<std::string> sourceHashes;
                decoded.reserve(sourceFiles.size());
                for (const fs::path& source : sourceFiles) {
                    const arcmesh::DecodedImage item = arcmesh::decodeImage(source);
                    decoded.push_back(item.pixels);
                    sourceNames.push_back(source.filename().string());
                    sourceHashes.push_back(arcmesh::sha256FileHex(source));
                }
                arcmesh::sfm::PhotometricNormalizationOptions normalizationOptions;
                std::vector<arcmesh::LinearImage> normalized =
                    arcmesh::sfm::normalizePhotometric(decoded, normalizationOptions, &photometric);
                if (!photometric.applied) {
                    throw std::runtime_error(photometric.reason.empty()
                                                 ? "photometric normalisation was not applied"
                                                 : photometric.reason);
                }
                if (!fs::create_directories(normalizedImagesDir, error) && error) {
                    throw std::runtime_error("cannot create " + normalizedImagesDir.generic_string() +
                                             ": " + error.message());
                }
                std::ostringstream manifest;
                manifest << std::setprecision(12);
                manifest << "{\"schema_version\":1,\"command\":\"photos\","
                         << "\"photometric_policy\":\"photometric-v1\",\"applied\":true,"
                         << "\"inference_input\":\"unordered RGB images only\","
                         << "\"foreground_mask_used\":"
                         << (photometric.foreground_mask_used ? "true" : "false")
                         << ",\"background_separation_detected\":"
                         << (photometric.background_separation_detected ? "true" : "false")
                         << ",\"static_fraction\":" << photometric.static_fraction
                         << ",\"foreground_fraction_median\":"
                         << photometric.foreground_fraction_median
                         << ",\"gain_min\":" << photometric.gain_min
                         << ",\"gain_max\":" << photometric.gain_max
                         << ",\"target_luminance\":" << photometric.target_luminance
                         << ",\"sigma_pixels\":" << photometric.sigma_pixels
                         << ",\"grid_factor\":" << photometric.grid_factor
                         << ",\"images\":[";
                std::vector<std::string> usedNames;
                for (std::size_t index = 0; index < normalized.size(); ++index) {
                    std::string name = sourceFiles[index].stem().string() + ".png";
                    if (std::find(usedNames.begin(), usedNames.end(), name) != usedNames.end()) {
                        name = sourceFiles[index].stem().string() + "_" +
                               std::to_string(index) + ".png";
                    }
                    usedNames.push_back(name);
                    const fs::path target = normalizedImagesDir / name;
                    std::size_t clamped = 0;
                    arcmesh::writePng(target, normalized[index], arcmesh::PngTransfer::sRGB,
                                      &clamped);
                    photometric.clamped_channel_values += clamped;
                    if (index != 0) {
                        manifest << ',';
                    }
                    manifest << "{\"source\":";
                    arcmesh::app::writeJsonText(manifest, sourceNames[index]);
                    manifest << ",\"normalized\":";
                    arcmesh::app::writeJsonText(manifest, name);
                    manifest << ",\"source_sha256\":";
                    arcmesh::app::writeJsonText(manifest, sourceHashes[index]);
                    manifest << ",\"normalized_sha256\":";
                    arcmesh::app::writeJsonText(manifest, arcmesh::sha256FileHex(target));
                    manifest << ",\"gains\":[" << photometric.gains[index * 3 + 0] << ','
                             << photometric.gains[index * 3 + 1] << ','
                             << photometric.gains[index * 3 + 2] << "]}";
                }
                manifest << "],\"clamped_channel_values\":"
                         << photometric.clamped_channel_values << "}\n";
                writeText(photometricRoot / "manifest.json", manifest.str());
                alignImages = normalizedImagesDir;
                denseInputImages = normalizedImagesDir;
            } catch (const std::exception& failure) {
                photometric.applied = false;
                photometric.reason = std::string("photometric normalisation failed: ") +
                                     failure.what();
                alignImages = options.images;
                denseInputImages = options.images;
            }
        }

        // The camera-recovery release decision keeps plain `align` on the legacy
        // default. This command is the explicit, named opt-in to the measured auto
        // policy, so it is never a silent default change.
        // Alignment - including the --auto-policy retry below - always runs
        // on the CPU reference, whatever the dense opt-in says. Only the
        // reconstruct child further down honours --experimental-gpu-dense.
        std::vector<std::wstring> alignArgs{
            L"--images", alignImages.wstring(), L"--output", model.wstring(),
            L"--device", L"cpu", L"--auto-policy", L"--json"};
        if (options.experimentalSubjectIsolation) {
            const std::vector<std::wstring> experimentFlags{
                L"--subject-mode", L"auto", L"--feature-contrast", L"--background-isolation",
                L"--subject-handoff-if-selected", L"--two-view-min-inliers", L"12",
                L"--pnp-min-inliers", L"8"};
            alignArgs.insert(alignArgs.end(), experimentFlags.begin(), experimentFlags.end());
        } else {
            // photos-v5 camera recovery: keep the explicit auto-policy retry, but give its
            // feature extraction and pair/PnP support floors the measured dense-capture
            // settings for sparse texture and cross-band overlap, and rank focal bootstrap
            // candidates by fitted reprojection before the held-out/common tie-breaks.
            // Plain align and --auto-policy without these flags keep their defaults.
            // The lighting-robustness candidate always applies the measured local-contrast
            // SIFT preconditioner on the photometrically normalised images: residual
            // shading/specular variation still depresses raw keypoint repeatability, while
            // the cleaned images plus CLAHE raise track support and camera accuracy. The
            // shipped photos-v5 path keeps its 400-keypoint adaptive trigger unchanged.
            const std::wstring contrastThreshold = lighting ? L"99999" : L"400";
            std::vector<std::wstring> recoveryFlags{
                L"--feature-contrast", L"--feature-contrast-threshold", contrastThreshold,
                L"--two-view-min-inliers", L"12", L"--pnp-min-inliers", L"8",
                L"--rank-reproj"};
            if (options.experimentalReliableGeometry) {
                // Candidate shared-path hardening: frontier island bridging in the
                // first attempt as well as the auto-policy retry, and a fail-closed
                // focal-profile admission (an unidentifiable/wrong-branch focal
                // abstains instead of feeding a distorted dense reconstruction).
                recoveryFlags.push_back(L"--island-bridge");
                recoveryFlags.push_back(L"--guided-frontier-pnp");
                recoveryFlags.push_back(L"--focal-profile");
            }
            alignArgs.insert(alignArgs.end(), recoveryFlags.begin(), recoveryFlags.end());
        }
        std::vector<wchar_t*> alignPointers;
        alignPointers.reserve(alignArgs.size());
        for (std::wstring& argument : alignArgs) {
            alignPointers.push_back(argument.data());
        }
        const CapturedRun align = runCaptured([&] {
            return runAlign(static_cast<int>(alignPointers.size()), alignPointers.data());
        });
        writeText(options.output / "logs" / "align.stdout.log", align.out);
        writeText(options.output / "logs" / "align.stderr.log", align.err);
        json::JsonValue alignReport;
        const bool alignParsed = parseCaptured(align.out, alignReport);
        const double used = alignParsed ? numberMember(alignReport, "images_used", 0.0) : 0.0;
        const double registered =
            alignParsed ? numberMember(alignReport, "images_registered", 0.0) : 0.0;
        const std::string alignFailure =
            alignParsed ? stringMember(alignReport, "failure") : "no JSON report";
        const arcmesh::CaptureEnvelopeMetrics emptyMetrics;
        if (align.rc != 0 || !alignParsed || registered <= 0.0) {
            std::string alignReason = alignFailure.empty() ? "align failed" : alignFailure;
            if (options.experimentalReliableGeometry && alignParsed) {
                const json::JsonValue* focalProfile = member(alignReport, "focal_profile");
                if (focalProfile != nullptr &&
                    focalProfile->kind == json::JsonValue::Kind::object &&
                    boolMember(*focalProfile, "abstain", false)) {
                    std::ostringstream abstain;
                    abstain << std::setprecision(12)
                            << "align abstained: focal profile " 
                            << stringMember(*focalProfile, "decision")
                            << " (best focal " << numberMember(*focalProfile, "best_focal_px", 0.0)
                            << " px, uncertainty "
                            << numberMember(*focalProfile, "uncertainty_pct", 0.0)
                            << "%); the focal is not identifiable from the RGB tracks, so no "
                               "dense reconstruction was attempted";
                    alignReason = abstain.str();
                }
            }
            const std::string report = jsonReport(
                options, false, "align", alignReason,
                align, alignReport, emptyMetrics, false,
                "alignment did not produce a complete model", CapturedRun{}, json::JsonValue{},
                model, run, {}, fs::path{}, SurfaceQuality{}, fs::path{}, false,
                lighting ? &photometric : nullptr,
                lighting ? utf8Of(denseInputImages) : std::string());
            writeText(options.output / "photos.json", report);
            std::cout << report;
            return 1;
        }
        if (registered != used) {
            const std::string reason =
                "partial registration: " + std::to_string(static_cast<std::int64_t>(registered)) +
                " of " + std::to_string(static_cast<std::int64_t>(used)) +
                " views. The photos workflow requires every view: a 360-degree object capture "
                "whose cameras are only partly solved cannot be assessed for completeness.";
            const std::string report = jsonReport(
                options, false, "align", reason, align, alignReport, emptyMetrics, false, reason,
                CapturedRun{}, json::JsonValue{}, model, run, {}, fs::path{}, SurfaceQuality{},
                fs::path{}, false, lighting ? &photometric : nullptr,
                lighting ? utf8Of(denseInputImages) : std::string());
            writeText(options.output / "photos.json", report);
            std::cout << report;
            return 1;
        }

        // Coverage is measured from the inferred cameras and the inferred sparse
        // cloud only. It is a refusal gate, not a reconstruction input.
        const arcmesh::ColmapModel solved = arcmesh::loadColmapTextModel(model);
        const std::vector<arcmesh::Vec3> centres = cameraCentres(solved);
        if (centres.size() != static_cast<std::size_t>(used)) {
            const std::string reason =
                "the published model holds " + std::to_string(centres.size()) +
                " cameras but alignment reported " +
                std::to_string(static_cast<std::int64_t>(used)) +
                " used views; the photos workflow refuses an ambiguous model.";
            const std::string report = jsonReport(
                options, false, "align", reason, align, alignReport, emptyMetrics, false, reason,
                CapturedRun{}, json::JsonValue{}, model, run, {}, fs::path{}, SurfaceQuality{},
                fs::path{}, false, lighting ? &photometric : nullptr,
                lighting ? utf8Of(denseInputImages) : std::string());
            writeText(options.output / "photos.json", report);
            std::cout << report;
            return 1;
        }
        std::vector<arcmesh::Vec3> points = sparsePoints(solved);
        arcmesh::Vec3 objectCentre = arcmesh::medianPoint(points);
        if (points.empty()) {
            objectCentre = arcmesh::medianPoint(centres);
        }
        const arcmesh::CaptureEnvelopeMetrics metrics =
            arcmesh::measureCaptureCoverage(centres, objectCentre, 4096);
        arcmesh::CaptureEnvelopeOptions envelope;
        std::string envelopeReason;
        const bool envelopePass =
            arcmesh::captureEnvelopePasses(metrics, envelope, &envelopeReason);
        if (!envelopePass) {
            const std::string reason =
                "capture is outside the photos envelope: " + envelopeReason +
                ". Capture the whole object from at least three elevation bands (or a uniform "
                "sphere) with no gap wider than 35 degrees and a nearest-neighbour spacing of "
                "at most 35 degrees; the measured boundary is in "
                "Docs/07_validation/photos-surface-envelope/.";
            const std::string report = jsonReport(
                options, false, "capture-envelope", reason, align, alignReport, metrics, false,
                envelopeReason, CapturedRun{}, json::JsonValue{}, model, run, {}, fs::path{},
                SurfaceQuality{}, fs::path{}, false, lighting ? &photometric : nullptr,
                lighting ? utf8Of(denseInputImages) : std::string());
            writeText(options.output / "photos.json", report);
            std::cout << report;
            return 1;
        }

        // Fixed measured dense policy. It is part of this command's contract; the
        // reconstruct command's own defaults are untouched. Preserve export keeps
        // gaps as measured and never writes inferred fill. The dense stage writes to a
        // staging directory so an unusable surface (below the frozen topology clauses)
        // is refused instead of being published at run/.
        const fs::path handoffDirectory = model / "subject-handoff";
        const bool subjectHandoffUsed =
            options.experimentalSubjectIsolation &&
            fs::is_regular_file(handoffDirectory / "images.txt", error) &&
            fs::is_directory(handoffDirectory / "images", error);
        // Experimental path only: fail closed before the dense stage when no RGB-derived
        // subject handoff was published. The shipped photos-v2 path keeps its original
        // behavior and dense inputs.
        if (options.experimentalSubjectIsolation && !subjectHandoffUsed) {
            const std::string reason =
                "no RGB-derived subject handoff was published (neither a camera-fixed "
                "static background mask nor a selected subject layer); dense reconstruction "
                "would include uncertified surroundings instead of the object";
            const std::string report = jsonReport(
                options, false, "subject-isolation", reason, align, alignReport, metrics,
                envelopePass, envelopeReason, CapturedRun{}, json::JsonValue{}, model, run, {},
                fs::path{}, SurfaceQuality{}, fs::path{}, false,
                lighting ? &photometric : nullptr,
                lighting ? utf8Of(denseInputImages) : std::string());
            writeText(options.output / "photos.json", report);
            std::cout << report;
            return 1;
        }
        const fs::path denseModel =
            options.experimentalSubjectIsolation ? handoffDirectory : model;
        const fs::path denseReconstructImages = options.experimentalSubjectIsolation
                                                    ? handoffDirectory / "images"
                                                    : denseInputImages;
        const fs::path runStaging = options.output / "run-candidate";
        // The sole place the opt-in takes effect: the dense child's device.
        // Every other dense setting below is the frozen photos policy and is
        // identical on both backends, --refine-occ included (wired in the
        // GPU refine stage, dense_backend.h). There is no fallback: if the
        // GPU device cannot be ensured, the reconstruct child fails and
        // this command refuses publication instead of substituting CPU.
        const std::wstring denseDevice =
            options.device == "gpu" ? L"gpu" : L"cpu";
        std::vector<std::wstring> reconstructArgs{
            L"--model", denseModel.wstring(), L"--images", denseReconstructImages.wstring(),
            L"--run", runStaging.wstring(), L"--device", denseDevice, L"--json",
            L"--scale", L"0.5", L"--planes", L"128", L"--refine", L"8",
            L"--refine-occ", L"--consistency", L"2", L"--depth-range", L"cloud",
            L"--extract-min-weight", L"0.1", L"--voxel-scale", L"1.75",
            L"--extract-debris-cleanup",
            L"--export-policy", L"preserve"};
        if (options.experimentalTextureFidelity) {
            // The dense stages above read the normalised working images; the bake
            // stage reads the original linear-light captures to recover albedo-level
            // texture colours across clean and uneven illumination.
            reconstructArgs.insert(reconstructArgs.end(),
                                   {L"--bake-images", options.images.wstring(),
                                    L"--albedo-recovery"});
        }
        std::vector<wchar_t*> reconstructPointers;
        reconstructPointers.reserve(reconstructArgs.size());
        for (std::wstring& argument : reconstructArgs) {
            reconstructPointers.push_back(argument.data());
        }
        const CapturedRun reconstruct = runCaptured([&] {
            return runReconstruct(static_cast<int>(reconstructPointers.size()),
                                  reconstructPointers.data());
        });
        writeText(options.output / "logs" / "reconstruct.stdout.log", reconstruct.out);
        writeText(options.output / "logs" / "reconstruct.stderr.log", reconstruct.err);
        json::JsonValue reconstructReport;
        const bool reconstructParsed = parseCaptured(reconstruct.out, reconstructReport);
        const bool reconstructOk =
            reconstruct.rc == 0 && reconstructParsed &&
            boolMember(reconstructReport, "ok", false);

        const std::vector<std::pair<std::string, fs::path>> stagingArtifacts{
            {"mesh.ply", runStaging / "mesh.ply"},
            {"model.glb", runStaging / "model.glb"},
            {"audit.json", runStaging / "audit.json"},
            {"export.json", runStaging / "export.json"},
            {"extract-debris.json", runStaging / "extract-debris.json"}};
        bool artifactsPresent = true;
        for (const auto& [name, path] : stagingArtifacts) {
            static_cast<void>(name);
            if (!fs::is_regular_file(path, error) || fs::file_size(path, error) == 0 || error) {
                artifactsPresent = false;
            }
        }
        SurfaceQuality surface;
        if (reconstructOk && artifactsPresent) {
            surface = arcmesh::app::photos::assess(readText(runStaging / "audit.json"));
            if (options.experimentalReliableGeometry && surface.checked) {
                const auto sparse =
                    arcmesh::app::photos::parseSparseCheck(readText(runStaging / "manifest.json"));
                surface.reliableChecked = sparse.views > 0;
                surface.sparseCheckViews = sparse.views;
                surface.sparseMedianMeanRelative = sparse.medianMeanRelative;
                surface.sparseP90MeanRelative = sparse.p90MeanRelative;
                if (arcmesh::app::photos::sparseCheckUnreliable(sparse)) {
                    std::ostringstream clause;
                    clause << std::setprecision(12)
                           << "dense/sparse agreement unreliable: median mean-relative "
                           << sparse.medianMeanRelative << " (joint limit: median > 0.06 and "
                           << "p90 > 0.16), p90 " << sparse.p90MeanRelative << " over "
                           << sparse.views << " views";
                    if (surface.passed) {
                        surface.passed = false;
                        surface.reason = "surface rejected: " + clause.str();
                    } else if (!surface.reason.empty()) {
                        surface.reason += "; " + clause.str();
                    } else {
                        surface.reason = "surface rejected: " + clause.str();
                    }
                }
            }
        }
        const std::vector<std::pair<std::string, fs::path>> artifacts{
            {"mesh.ply", run / "mesh.ply"},
            {"model.glb", run / "model.glb"},
            {"audit.json", run / "audit.json"},
            {"export.json", run / "export.json"},
            {"extract-debris.json", run / "extract-debris.json"}};
        fs::path rejectedRun;
        std::string failedStage;
        std::string reason;
        bool ok = false;
        if (!reconstructOk) {
            failedStage = "reconstruct";
            reason = reconstructParsed ? stringMember(reconstructReport, "failure_reason")
                                       : "reconstruct did not produce a JSON report";
            if (reason.empty()) {
                reason = "reconstruct failed";
            }
        } else if (!artifactsPresent) {
            failedStage = "reconstruct";
            reason = "the reconstruct report succeeded but a published artifact is missing";
        } else if (!surface.passed) {
            failedStage = "surface-quality";
            reason = surface.reason;
        } else {
            ok = true;
        }
        if (fs::is_directory(runStaging, error)) {
            try {
                const auto destination = arcmesh::app::photos::finish(
                    runStaging, reconstructOk, artifactsPresent, surface);
                if (!ok) {
                    rejectedRun = destination;
                }
            } catch (const std::exception& e) {
                ok = false;
                failedStage = "publication";
                reason = e.what();
                rejectedRun = runStaging;
            }
        } else if (ok) {
            ok = false;
            failedStage = "publication";
            reason = "missing staged reconstruction";
        }
        const std::string report = jsonReport(
            options, ok, failedStage, reason, align, alignReport, metrics, envelopePass,
            envelopeReason, reconstruct, reconstructReport, model, run, artifacts,
            denseModel, surface, rejectedRun, subjectHandoffUsed,
            lighting ? &photometric : nullptr,
            lighting ? utf8Of(denseInputImages) : std::string());
        writeText(options.output / "photos.json", report);
        std::cout << report;
        return ok ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "Photos: " << error.what() << '\n';
        return 1;
    }
}
