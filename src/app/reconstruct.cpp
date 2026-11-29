// T023 `arcmesh reconstruct`: RGB images and a COLMAP model to a textured mesh, through a
// stage graph that checkpoints, resumes and stops on budget.
//
// The runner in pipeline.cpp knows nothing about geometry; this file assembles the concrete
// stages and writes their artifacts. The stage bodies themselves are the shared surface stage
// (surface_stage.cpp), the same code `arcmesh texture` runs in one pass, so a change to how a
// view is loaded or a texel is chosen reaches both commands.
//
// Stage graph, in declaration order (the declaration order is the execution order):
//
//   load-model   model.json                    the resolved view set and its input digests
//   depth-<id>   depth/<id>.depth             one plane sweep per view, so a resume redoes one
//   fuse         field.tsdf                   every depth map into one sparse TSDF
//   extract      mesh.ply                     marching cubes over that field
//   atlas        atlas.json                   charts and packing, with the density search
//   bake         texture.amtex, texture.json  visibility-aware colour
//   export       model.glb                    glTF 2.0 with the embedded PNG
//   audit        audit.json                   mesh topology and volume statistics
//
// One stage per view is the point of the graph: a sweep is the expensive part on real data, and
// a run that fails in fusion must not redo the sweeps.

#include "colmap/model.h"
#include "geometry/mesh_audit.h"
#include "geometry/ply.h"
#include "json_escape.h"
#include "json_read.h"
#include "pipeline.h"
#include "stage_artifacts.h"
#include "surface_stage.h"

// The shared stage bodies are their own translation unit (src/app/surface_stage.cpp,
// registered on the arcmesh target), so this file only needs the declarations.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using arcmesh::app::PipelineOptions;
using arcmesh::app::PipelineResult;
using arcmesh::app::Stage;
using arcmesh::app::StageContext;
using arcmesh::app::StageOutcome;
using arcmesh::app::StageRecord;
using arcmesh::app::StageStatus;
namespace artifacts = arcmesh::app::artifacts;
namespace json = arcmesh::app::json_parse;
namespace surface = arcmesh::app::surface;

constexpr std::uint32_t kMinimumAtlas = 64;
constexpr std::uint32_t kMaximumAtlas = 8192;
constexpr std::uint32_t kRecordSchemaVersion = 1;

struct Options {
    std::filesystem::path model;
    std::filesystem::path images;
    std::filesystem::path run;
    std::vector<std::uint64_t> views; // empty: every model image whose file exists
    std::uint32_t sourcesPerView = 2;
    std::uint32_t planes = 64;
    std::uint32_t patch = 2;
    std::uint32_t minSupport = 1;
    double depthMin = 0.0;
    double depthMax = 0.0;
    double scale = 0.25;
    double voxel = 0.0;
    std::uint32_t atlas = 2048;
    std::uint32_t gutter = 4;
    double texelsPerUnit = 0.0;
    bool resume = true;
    std::optional<double> budgetSeconds;
    std::uint64_t budgetBytes = 0;
    std::optional<std::filesystem::path> freeze;
    bool json = false;
};

double secondsSince(const std::chrono::steady_clock::time_point& start)
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

std::uint64_t parseId(std::wstring_view text, const wchar_t* flag)
{
    try {
        std::size_t used = 0;
        const auto value = std::stoull(std::wstring(text), &used);
        if (used != text.size() || value == 0) {
            throw std::invalid_argument("bad id");
        }
        return value;
    } catch (...) {
        std::wstring message = std::wstring(L"Invalid positive image id for ") + flag;
        throw std::invalid_argument(std::string(message.begin(), message.end()));
    }
}

std::uint32_t parseCount(std::wstring_view flag, const wchar_t* text)
{
    try {
        const std::wstring value(text);
        std::size_t used = 0;
        const auto parsed = std::stoull(value, &used);
        if (used != value.size() || parsed > 0xffffffffull) {
            throw std::invalid_argument("bad count");
        }
        return static_cast<std::uint32_t>(parsed);
    } catch (...) {
        std::wstring message =
            std::wstring(flag) + L" wants a non-negative integer, got " + std::wstring(text);
        throw std::invalid_argument(std::string(message.begin(), message.end()));
    }
}

double parseNumber(std::wstring_view flag, const wchar_t* text)
{
    try {
        const std::wstring value(text);
        std::size_t used = 0;
        const double parsed = std::stod(value, &used);
        if (used != value.size() || !std::isfinite(parsed)) {
            throw std::invalid_argument("bad number");
        }
        return parsed;
    } catch (...) {
        std::wstring message = std::wstring(flag) + L" wants a number, got " + std::wstring(text);
        throw std::invalid_argument(std::string(message.begin(), message.end()));
    }
}

std::vector<std::uint64_t> parseIdList(const wchar_t* text)
{
    const std::wstring value(text);
    std::vector<std::uint64_t> ids;
    std::size_t start = 0;
    while (start <= value.size()) {
        const auto comma = value.find(L',', start);
        const auto part = value.substr(start, comma == std::wstring::npos ? std::wstring::npos
                                                                         : comma - start);
        if (!part.empty()) {
            const std::uint64_t id = parseId(part, L"--views");
            if (std::find(ids.begin(), ids.end(), id) != ids.end()) {
                throw std::invalid_argument(
                    "--views names image id " + std::to_string(id) +
                    " twice: a view contributes once, and its depth and colour both come from "
                    "that one entry");
            }
            ids.push_back(id);
        }
        if (comma == std::wstring::npos) {
            break;
        }
        start = comma + 1;
    }
    return ids;
}

Options parse(int count, wchar_t* const args[])
{
    Options options;
    auto needValue = [&](int& index) -> const wchar_t* {
        if (++index == count) {
            throw std::invalid_argument("Reconstruct option missing its value.");
        }
        return args[index];
    };
    for (int index = 0; index < count; ++index) {
        const std::wstring_view flag = args[index];
        if (flag == L"--json") {
            options.json = true;
        } else if (flag == L"--model") {
            options.model = needValue(index);
        } else if (flag == L"--images") {
            options.images = needValue(index);
        } else if (flag == L"--run") {
            options.run = needValue(index);
        } else if (flag == L"--views") {
            options.views = parseIdList(needValue(index));
        } else if (flag == L"--sources-per-view") {
            options.sourcesPerView = parseCount(flag, needValue(index));
        } else if (flag == L"--planes") {
            options.planes = parseCount(flag, needValue(index));
        } else if (flag == L"--patch") {
            options.patch = parseCount(flag, needValue(index));
        } else if (flag == L"--min-support") {
            options.minSupport = parseCount(flag, needValue(index));
        } else if (flag == L"--depth-min") {
            options.depthMin = parseNumber(flag, needValue(index));
        } else if (flag == L"--depth-max") {
            options.depthMax = parseNumber(flag, needValue(index));
        } else if (flag == L"--scale") {
            options.scale = parseNumber(flag, needValue(index));
        } else if (flag == L"--voxel") {
            options.voxel = parseNumber(flag, needValue(index));
        } else if (flag == L"--atlas") {
            options.atlas = parseCount(flag, needValue(index));
        } else if (flag == L"--gutter") {
            options.gutter = parseCount(flag, needValue(index));
        } else if (flag == L"--texels-per-unit") {
            options.texelsPerUnit = parseNumber(flag, needValue(index));
        } else if (flag == L"--resume") {
            options.resume = true;
        } else if (flag == L"--budget-seconds") {
            options.budgetSeconds = parseNumber(flag, needValue(index));
        } else if (flag == L"--budget-memory-mib") {
            options.budgetBytes =
                static_cast<std::uint64_t>(parseNumber(flag, needValue(index))) * 1024ull * 1024ull;
        } else if (flag == L"--freeze") {
            options.freeze = needValue(index);
        } else {
            throw std::invalid_argument("Unknown reconstruct option.");
        }
    }

    if (options.model.empty() || options.images.empty() || options.run.empty()) {
        throw std::invalid_argument(
            "Reconstruct requires --model DIRECTORY --images DIRECTORY --run DIRECTORY. "
            "Optional: [--views ID[,ID]] [--sources-per-view N] [--planes N] [--patch N] "
            "[--min-support N] [--depth-min D] [--depth-max D] [--scale S] [--voxel V] "
            "[--atlas N] [--gutter N] [--texels-per-unit D] [--resume] [--budget-seconds S] "
            "[--budget-memory-mib M] [--freeze PATH] [--json].");
    }
    if (options.planes < 2) {
        throw std::invalid_argument("--planes must be at least 2.");
    }
    if (options.patch > 8) {
        throw std::invalid_argument("--patch must be at most 8.");
    }
    if (!(options.scale > 0.0) || options.scale > 1.0) {
        throw std::invalid_argument("--scale must be in (0, 1]: it is the fraction of the source "
                                    "resolution every stage works at.");
    }
    if (options.voxel < 0.0) {
        throw std::invalid_argument("--voxel must be positive, or zero to derive it from the "
                                    "depth range.");
    }
    if (options.atlas < kMinimumAtlas || options.atlas > kMaximumAtlas) {
        throw std::invalid_argument("--atlas must be between 64 and 8192 texels.");
    }
    if (options.gutter > 64) {
        throw std::invalid_argument("--gutter must be at most 64 texels.");
    }
    if (options.texelsPerUnit < 0.0) {
        throw std::invalid_argument(
            "--texels-per-unit must be positive, or zero to derive it from the depth maps.");
    }
    if (options.sourcesPerView < 1 || options.sourcesPerView > 8) {
        throw std::invalid_argument("--sources-per-view must be between 1 and 8.");
    }
    if (options.budgetSeconds.has_value() && !(*options.budgetSeconds > 0.0)) {
        throw std::invalid_argument("--budget-seconds must be positive.");
    }
    if (options.depthMax > 0.0 && options.depthMin > 0.0 &&
        options.depthMax <= options.depthMin) {
        throw std::invalid_argument("--depth-max must be greater than --depth-min.");
    }
    return options;
}

// The options, in the groups the stages actually read. Each group is a stage fingerprint's
// text, so a command line that changes one group re-runs the stages that read that group and
// only those: changing --voxel after a four-minute sweep must not throw the sweeps away,
// because a sweep does not read the voxel size.
std::string sweepConfiguration(const Options& options)
{
    std::ostringstream text;
    text << std::setprecision(12);
    text << "planes=" << options.planes << ";patch=" << options.patch
         << ";min_support=" << options.minSupport << ";depth_min=" << options.depthMin
         << ";depth_max=" << options.depthMax << ";scale=" << options.scale
         << ";sources_per_view=" << options.sourcesPerView;
    return text.str();
}

std::string geometryConfiguration(const Options& options)
{
    std::ostringstream text;
    text << std::setprecision(12);
    text << sweepConfiguration(options) << ";voxel=" << options.voxel;
    return text.str();
}

std::string atlasConfiguration(const Options& options)
{
    std::ostringstream text;
    text << std::setprecision(12);
    text << "atlas=" << options.atlas << ";gutter=" << options.gutter
         << ";texels_per_unit=" << options.texelsPerUnit;
    return text.str();
}

// The one string the report and the baseline print: every group, in one line.
std::string describeConfiguration(const Options& options)
{
    return geometryConfiguration(options) + ";" + atlasConfiguration(options);
}

// ---------------------------------------------------------------------------------------
// Preflight: the model, the resolved view set and the input digests.
//
// The runner needs every stage's fingerprint before the first stage runs, and a fingerprint
// cannot be computed from an artifact that does not exist yet. So the command resolves the view
// set and hashes its inputs once, up front; `load-model` records that preflight as its artifact
// instead of repeating the work. This is also where a bad model, or an image that is not where
// the model says it is, fails: before a run directory exists and before a stage has run.
// ---------------------------------------------------------------------------------------

struct ViewFacts {
    std::uint64_t id = 0;
    std::string name;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::string sha256;
    std::uint64_t cameraId = 0;
    double focal = 0.0;
    double cx = 0.0;
    double cy = 0.0;
};

struct Preflight {
    arcmesh::ColmapModel model;
    std::vector<ViewFacts> views;
    std::string digest; // hex64 over the model files, the poses and the image bytes
    std::uint64_t sourceBytes = 0;
};

[[nodiscard]] std::string cameraDigest(const arcmesh::Camera& camera)
{
    std::ostringstream text;
    text << std::setprecision(17) << camera.id << ':' << camera.width << 'x' << camera.height
         << ':' << camera.intrinsics.fx << ',' << camera.intrinsics.fy << ','
         << camera.intrinsics.cx << ',' << camera.intrinsics.cy << ',' << camera.intrinsics.k1
         << ',' << camera.intrinsics.k2 << ',' << camera.intrinsics.p1 << ','
         << camera.intrinsics.p2 << ',' << camera.intrinsics.k3 << ':';
    for (const double value : camera.worldToCamera.rotation.m) {
        text << value << ',';
    }
    text << camera.worldToCamera.translation.x << ',' << camera.worldToCamera.translation.y << ','
         << camera.worldToCamera.translation.z;
    return text.str();
}

[[nodiscard]] Preflight preflight(const Options& options)
{
    Preflight facts;
    facts.model = arcmesh::loadColmapTextModel(options.model);

    std::vector<std::uint64_t> selected = options.views;
    if (selected.empty()) {
        // Default view set: every model image whose file is where the model says it is. The
        // images directory of a real dataset usually holds more than one reconstruction, so the
        // selection is "what exists", sorted, and never extended past the model.
        for (const auto& entry : facts.model.images) {
            const std::filesystem::path path =
                arcmesh::resolveImagePath(options.images, entry.second.name);
            std::error_code error;
            if (std::filesystem::is_regular_file(path, error) && !error) {
                selected.push_back(entry.first);
            }
        }
        std::sort(selected.begin(), selected.end());
        if (selected.size() < 2) {
            throw std::invalid_argument(
                "Reconstruct found " + std::to_string(selected.size()) +
                " image file(s) for the model in " + options.images.generic_string() +
                ". A sweep needs at least two views: copy the images next to the model, or name "
                "them with --views ID[,ID].");
        }
    }
    if (selected.size() < 2) {
        throw std::invalid_argument("--views must name at least two views: a plane sweep needs a "
                                    "second view to compare against.");
    }

    std::ostringstream digest;
    digest << std::setprecision(17) << "model=" << options.model.generic_string()
           << ";images=" << options.images.generic_string() << ';';
    for (const char* file : {"cameras.txt", "images.txt", "points3D.txt"}) {
        const std::filesystem::path path = options.model / file;
        std::error_code error;
        if (!std::filesystem::is_regular_file(path, error) || error) {
            throw std::invalid_argument("the model directory has no " + std::string(file));
        }
        digest << file << '=' << artifacts::fileSha256(path) << ';';
    }
    for (const std::uint64_t id : selected) {
        const auto imageIt = facts.model.images.find(id);
        if (imageIt == facts.model.images.end()) {
            throw std::invalid_argument("The model has no image with id " + std::to_string(id) +
                                        ".");
        }
        const arcmesh::ColmapImage& image = imageIt->second;
        const std::filesystem::path path = arcmesh::resolveImagePath(options.images, image.name);
        std::error_code error;
        if (!std::filesystem::is_regular_file(path, error) || error) {
            throw std::invalid_argument("missing image file " + path.generic_string() +
                                        " for view " + std::to_string(id));
        }
        const arcmesh::ImageProbe probe = arcmesh::probeImage(path);
        const arcmesh::Camera camera = arcmesh::cameraForImage(facts.model, image);
        ViewFacts view;
        view.id = id;
        view.name = image.name;
        view.width = probe.width;
        view.height = probe.height;
        view.sha256 = artifacts::fileSha256(path);
        view.cameraId = image.cameraId;
        view.focal = 0.5 * (camera.intrinsics.fx + camera.intrinsics.fy);
        view.cx = camera.intrinsics.cx;
        view.cy = camera.intrinsics.cy;
        facts.sourceBytes += artifacts::fileBytes(path);
        digest << id << ':' << image.name << ':' << view.sha256 << ':' << cameraDigest(camera)
               << ';';
        facts.views.push_back(std::move(view));
    }
    facts.digest = artifacts::hex64(artifacts::fnv1a(digest.str()));
    return facts;
}

// Sources for one view's sweep: the nearest other selected views by camera centre, ties broken
// by id. The sweep has no overlap model, so proximity is the cheap, deterministic, honest proxy
// for "sees the same surface"; the choice is written into the stage detail, so a reader can
// judge it instead of guessing it.
[[nodiscard]] std::vector<std::uint64_t> sourcesFor(const Preflight& facts, std::uint64_t viewId,
                                                    std::uint32_t count)
{
    const auto centre = [&facts](std::uint64_t id) {
        const auto imageIt = facts.model.images.find(id);
        if (imageIt == facts.model.images.end()) {
            throw std::invalid_argument("The model has no image with id " + std::to_string(id));
        }
        const arcmesh::Camera camera = arcmesh::cameraForImage(facts.model, imageIt->second);
        return camera.worldToCamera.applyInverse({0.0, 0.0, 0.0});
    };
    const arcmesh::Vec3 reference = centre(viewId);
    std::vector<std::pair<double, std::uint64_t>> candidates;
    for (const ViewFacts& view : facts.views) {
        if (view.id == viewId) {
            continue;
        }
        const arcmesh::Vec3 other = centre(view.id);
        const double dx = other.x - reference.x;
        const double dy = other.y - reference.y;
        const double dz = other.z - reference.z;
        candidates.emplace_back(std::sqrt(dx * dx + dy * dy + dz * dz), view.id);
    }
    std::sort(candidates.begin(), candidates.end());
    std::vector<std::uint64_t> sources;
    for (const auto& candidate : candidates) {
        if (sources.size() == count) {
            break;
        }
        sources.push_back(candidate.second);
    }
    return sources;
}

[[nodiscard]] std::string joinIds(const std::vector<std::uint64_t>& ids)
{
    std::string text;
    for (std::size_t index = 0; index < ids.size(); ++index) {
        if (index != 0) {
            text += ',';
        }
        text += std::to_string(ids[index]);
    }
    return text;
}

// ---------------------------------------------------------------------------------------
// Stage artifacts that are JSON: the model summary, the atlas record, the texture summary, the
// mesh audit and the baseline. They are small, and they are meant to be read both by a person
// and by the next stage, which is why they are JSON and not another binary format.
// ---------------------------------------------------------------------------------------

void writeTextFile(const std::filesystem::path& path, const std::string& text)
{
    if (!path.parent_path().empty()) {
        std::error_code error;
        std::filesystem::create_directories(path.parent_path(), error);
        if (error) {
            throw std::runtime_error("cannot create " + path.parent_path().generic_string() +
                                     ": " + error.message());
        }
    }
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("cannot write " + path.generic_string());
    }
    out << text;
    out.flush();
    if (!out) {
        throw std::runtime_error("cannot write " + path.generic_string());
    }
}

[[nodiscard]] std::string modelSummary(const Options& options, const Preflight& facts)
{
    std::ostringstream out;
    out << std::setprecision(12);
    out << "{\"schema_version\":" << kRecordSchemaVersion << ",\"stage\":\"load-model\","
        << "\"model\":";
    arcmesh::app::writeJsonText(out, options.model.generic_string());
    out << ",\"images\":";
    arcmesh::app::writeJsonText(out, options.images.generic_string());
    out << ",\"digest\":";
    arcmesh::app::writeJsonText(out, facts.digest);
    out << ",\"source_bytes\":" << facts.sourceBytes << ",\"counts\":{\"cameras\":"
        << facts.model.cameras.size() << ",\"model_images\":" << facts.model.images.size()
        << ",\"points3D\":" << facts.model.points.size() << "},\"views\":[";
    for (std::size_t index = 0; index < facts.views.size(); ++index) {
        const ViewFacts& view = facts.views[index];
        if (index != 0) {
            out << ',';
        }
        out << "{\"id\":" << view.id << ",\"name\":";
        arcmesh::app::writeJsonText(out, view.name);
        out << ",\"width\":" << view.width << ",\"height\":" << view.height << ",\"sha256\":";
        arcmesh::app::writeJsonText(out, view.sha256);
        out << ",\"camera\":" << view.cameraId << ",\"focal\":" << view.focal << ",\"principal\":["
            << view.cx << ',' << view.cy << "]}";
    }
    out << "]}";
    return out.str();
}

// What the bake and the export need to rebuild the very same layout. Recording the *requested*
// density rather than the achieved one matters: the packer may lower the density to make the
// charts fit, and rebuilding from the lowered value would not reproduce the layout.
struct AtlasRecord {
    std::uint32_t atlas = 0;
    std::uint32_t gutter = 0;
    double texelsPerUnit = 0.0;         // the requested density, 0 when it was derived
    double derivedTexelsPerUnit = 0.0;  // what the measurement gave, 0 when it was requested
    double wantedTexelsPerUnit = 0.0;
    std::uint64_t digest = 0;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::size_t charts = 0;
};

[[nodiscard]] std::string atlasDocument(const surface::AtlasRequest& request,
                                        const surface::AtlasResult& atlas,
                                        const arcmesh::Mesh& mesh)
{
    std::ostringstream out;
    out << std::setprecision(12);
    out << "{\"schema_version\":" << kRecordSchemaVersion << ",\"stage\":\"atlas\",\"request\":{"
        << "\"atlas\":" << request.atlas << ",\"gutter\":" << request.gutter
        << ",\"texels_per_unit\":" << request.texelsPerUnit
        << ",\"derived_texels_per_unit\":" << request.derivedTexelsPerUnit
        << ",\"density_samples\":" << request.densitySamples << "},\"layout\":{\"width\":"
        << atlas.layout.width << ",\"height\":" << atlas.layout.height
        << ",\"requested_size\":" << atlas.layout.requestedAtlasSize
        << ",\"texels_per_unit\":" << atlas.layout.texelsPerUnit
        << ",\"wanted_texels_per_unit\":" << atlas.wantedTexelsPerUnit
        << ",\"density_derived\":" << (atlas.densityDerived ? "true" : "false")
        << ",\"charts\":" << atlas.layout.charts.size()
        << ",\"triangles\":" << atlas.layout.triangles.size()
        << ",\"duplicate_vertices\":" << atlas.layout.duplicateVertices
        << ",\"coverage\":" << atlas.layout.coverage
        << ",\"max_distortion\":" << atlas.layout.maxDistortion
        << ",\"mean_distortion\":" << atlas.layout.meanDistortion
        << ",\"flipped_triangles\":" << atlas.layout.flippedTriangles
        << ",\"mesh_triangles\":" << mesh.triangles.size()
        << ",\"mesh_vertices\":" << mesh.vertices.size() << "},\"digest\":";
    arcmesh::app::writeJsonText(out, artifacts::hex64(artifacts::layoutDigest(atlas.layout)));
    out << ",\"charting\":";
    arcmesh::app::writeJsonText(out, arcmesh::describeCharting(atlas.layout));
    // No duration in the file: this record is an artifact, and an artifact whose bytes change
    // with the clock says nothing when a later run compares hashes. The charting time belongs
    // in the manifest's stage detail, which is the ledger, not in the artifact.
    out << '}';
    return out.str();
}

[[nodiscard]] AtlasRecord readAtlasRecord(const std::filesystem::path& path)
{
    json::JsonValue document;
    if (!arcmesh::app::readJsonFile(path, document) ||
        document.kind != json::JsonValue::Kind::object) {
        throw std::runtime_error("cannot read the atlas record " + path.generic_string());
    }
    if (arcmesh::app::jsonNumber(document.member("schema_version")) !=
        static_cast<double>(kRecordSchemaVersion)) {
        throw std::runtime_error("the atlas record " + path.generic_string() +
                                 " is not schema version " +
                                 std::to_string(kRecordSchemaVersion) +
                                 "; delete the run directory and start again");
    }
    const json::JsonValue* request = document.member("request");
    const json::JsonValue* layout = document.member("layout");
    if (request == nullptr || layout == nullptr) {
        throw std::runtime_error("the atlas record " + path.generic_string() +
                                 " has no request or layout object");
    }
    AtlasRecord record;
    record.atlas = static_cast<std::uint32_t>(
        arcmesh::app::jsonNumber(request->member("atlas")));
    record.gutter = static_cast<std::uint32_t>(
        arcmesh::app::jsonNumber(request->member("gutter")));
    record.texelsPerUnit = arcmesh::app::jsonNumber(request->member("texels_per_unit"));
    record.derivedTexelsPerUnit =
        arcmesh::app::jsonNumber(request->member("derived_texels_per_unit"));
    record.wantedTexelsPerUnit =
        arcmesh::app::jsonNumber(layout->member("wanted_texels_per_unit"));
    record.width = static_cast<std::uint32_t>(arcmesh::app::jsonNumber(layout->member("width")));
    record.height = static_cast<std::uint32_t>(arcmesh::app::jsonNumber(layout->member("height")));
    record.charts = static_cast<std::size_t>(arcmesh::app::jsonNumber(layout->member("charts")));
    const std::string digest = arcmesh::app::jsonText(document.member("digest"));
    char* end = nullptr;
    record.digest = std::strtoull(digest.c_str(), &end, 16);
    if (record.atlas == 0 || record.width == 0 || record.height == 0 || digest.empty() ||
        end == nullptr || *end != '\0') {
        throw std::runtime_error("the atlas record " + path.generic_string() + " is incomplete");
    }
    return record;
}

// Rebuilds the layout an atlas record describes and refuses to continue when it is not the one
// that was recorded: the bake and the export both need the layout, and a layout that differs
// from the recorded one would colour or export UVs nobody measured. Rebuilding it is also the
// check that charting the same mesh twice gives the same atlas.
[[nodiscard]] arcmesh::AtlasLayout rebuildAtlas(const std::filesystem::path& path,
                                                const arcmesh::Mesh& mesh, AtlasRecord& record)
{
    record = readAtlasRecord(path);
    surface::AtlasRequest request;
    request.atlas = record.atlas;
    request.gutter = record.gutter;
    request.texelsPerUnit = record.texelsPerUnit;
    // A derived density has to come back in as the measured value: rebuilding with zero would
    // chart the mesh at one texel per unit and produce a different atlas every time.
    request.derivedTexelsPerUnit = record.derivedTexelsPerUnit;
    const surface::AtlasResult rebuilt = surface::buildAtlasForMesh(mesh, request);
    const std::uint64_t digest = artifacts::layoutDigest(rebuilt.layout);
    if (digest != record.digest) {
        throw std::runtime_error(
            "the atlas rebuilt from " + path.generic_string() + " is " +
            std::to_string(rebuilt.layout.width) + "x" + std::to_string(rebuilt.layout.height) +
            " with digest " + artifacts::hex64(digest) + ", the recorded one is " +
            std::to_string(record.width) + "x" + std::to_string(record.height) + " with digest " +
            artifacts::hex64(record.digest) +
            "; charting is not reproducible here, so the texture cannot be trusted");
    }
    return rebuilt.layout;
}

[[nodiscard]] StageOutcome failure(std::string message, std::string nextStep)
{
    StageOutcome outcome;
    outcome.ok = false;
    outcome.message = std::move(message);
    outcome.nextStep = std::move(nextStep);
    return outcome;
}

[[nodiscard]] StageOutcome success(StageContext& context, std::uint64_t peakBytes,
                                  std::string detail)
{
    // The counters go to the context, which the runner copies into the manifest record: an
    // outcome says whether the stage worked, not what it measured.
    context.detail = std::move(detail);
    StageOutcome outcome;
    outcome.ok = true;
    outcome.peakBytes = peakBytes;
    return outcome;
}

[[nodiscard]] std::string depthStageName(std::uint64_t viewId)
{
    return "depth-" + std::to_string(viewId);
}

[[nodiscard]] std::string depthArtifactPath(std::uint64_t viewId)
{
    return "depth/" + std::to_string(viewId) + ".depth";
}

// Loads views at the working scale. The images are decoded, not persisted: at the working scale
// a decode costs a fraction of a second, while the pyramid set of a real model is tens of
// gigabytes (the same reason `texture` refuses `--views all`). The depth map, which takes
// minutes, is what the depth stage persists.
[[nodiscard]] std::vector<surface::View> loadViews(const arcmesh::ColmapModel& model,
                                                   const std::filesystem::path& imagesDir,
                                                   const std::vector<std::uint64_t>& ids,
                                                   double scale)
{
    std::vector<surface::View> views;
    views.reserve(ids.size());
    for (const std::uint64_t id : ids) {
        const auto imageIt = model.images.find(id);
        if (imageIt == model.images.end()) {
            throw std::invalid_argument("The model has no image with id " + std::to_string(id));
        }
        views.push_back(surface::loadView(model, imageIt->second, imagesDir, scale));
    }
    return views;
}

// The depth artifacts of a completed set of depth stages, with the numbers the voxel-size rule
// and the density measurement read. `maps` points into `artifacts`, so the two travel together.
struct DepthSet {
    std::vector<artifacts::DepthArtifact> artifacts;
    std::vector<surface::DepthMap> maps;
    double minDepth = 0.0;
    double maxDepth = 0.0;
    double focal = 0.0;
};

[[nodiscard]] DepthSet readDepthSet(const std::filesystem::path& runDirectory,
                                    const Preflight& facts)
{
    DepthSet set;
    set.artifacts.reserve(facts.views.size());
    for (const ViewFacts& view : facts.views) {
        set.artifacts.push_back(artifacts::readDepth(runDirectory / depthArtifactPath(view.id)));
    }
    set.maps.reserve(set.artifacts.size());
    set.minDepth = set.artifacts.front().minDepth;
    set.maxDepth = set.artifacts.front().maxDepth;
    for (const artifacts::DepthArtifact& depth : set.artifacts) {
        set.maps.push_back(
            surface::DepthMap{depth.camera, depth.pixels.data(), depth.pixels.size()});
        set.minDepth = std::min(set.minDepth, depth.minDepth);
        set.maxDepth = std::max(set.maxDepth, depth.maxDepth);
    }
    set.focal =
        0.5 * (set.maps.front().camera.intrinsics.fx + set.maps.front().camera.intrinsics.fy);
    return set;
}

// `voxel.json`: the voxel-size decision of a run, as the fuse stage made it. It is a declared
// artifact for two reasons. A resume skips `fuse`, and the report and the baseline still have to
// state the size the field was fused at - reading this record is free where recomputing the plan
// would mean measuring every depth map again for a line of text. And it is the one place a reader
// can see the derived size, the used size and the block counts that chose between them.
[[nodiscard]] std::string voxelDocument(const surface::VoxelPlan& plan)
{
    std::ostringstream out;
    out << std::setprecision(17);
    out << "{\"schema_version\":" << kRecordSchemaVersion << ",\"stage\":\"fuse\""
        << ",\"requested\":" << plan.requested << ",\"derived\":" << plan.derived
        << ",\"used\":" << plan.voxelSize << ",\"blocks\":" << plan.blocks
        << ",\"blocks_at_derived\":" << plan.blocksAtDerived << ",\"ceiling\":" << plan.ceiling
        << ",\"coarsened\":" << (plan.coarsened ? "true" : "false") << ",\"warning\":";
    arcmesh::app::writeJsonText(out, plan.warning);
    out << "}\n";
    return out.str();
}

[[nodiscard]] std::optional<surface::VoxelPlan> readVoxelPlan(const std::filesystem::path& path)
{
    json::JsonValue root;
    if (!arcmesh::app::readJsonFile(path, root) || root.kind != json::JsonValue::Kind::object) {
        return std::nullopt;
    }
    surface::VoxelPlan plan;
    plan.requested = arcmesh::app::jsonNumber(root.member("requested"));
    plan.derived = arcmesh::app::jsonNumber(root.member("derived"));
    plan.voxelSize = arcmesh::app::jsonNumber(root.member("used"));
    plan.blocks = static_cast<std::uint64_t>(arcmesh::app::jsonNumber(root.member("blocks")));
    plan.blocksAtDerived =
        static_cast<std::uint64_t>(arcmesh::app::jsonNumber(root.member("blocks_at_derived")));
    plan.ceiling = static_cast<std::uint64_t>(arcmesh::app::jsonNumber(
        root.member("ceiling"), static_cast<double>(surface::defaultBlockCeiling)));
    const json::JsonValue* coarsened = root.member("coarsened");
    plan.coarsened = coarsened != nullptr && coarsened->boolean;
    plan.warning = arcmesh::app::jsonText(root.member("warning"));
    if (!(plan.voxelSize > 0.0)) {
        return std::nullopt; // a record without a size is not a plan
    }
    return plan;
}

// ---------------------------------------------------------------------------------------
// Stage assembly.
//
// Every stage declares the artifacts it writes, depends on the stages whose artifacts it
// reads, and carries a fingerprint of everything its output depends on. The fingerprint
// includes the preflight digest, so a changed image or a moved camera re-runs the stages that
// used it, without anybody having to delete files by hand.
// ---------------------------------------------------------------------------------------

// `voxelPlan` is an output: the fuse stage is where the voxel size is decided (the two-pixel
// rule needs the depth maps, which do not exist before the run), and the report has to print the
// decision, so the stage hands the plan back here instead of the report parsing its own record.
[[nodiscard]] std::vector<Stage> buildStages(const Options& options, const Preflight& facts,
                                             std::optional<surface::VoxelPlan>& voxelPlan)
{
    std::vector<Stage> stages;
    const std::string sweepConfig = sweepConfiguration(options);
    const std::string geometryConfig = geometryConfiguration(options);
    const std::string atlasConfig = atlasConfiguration(options);

    // load-model: the preflight this command already ran, recorded so the manifest states what
    // the run was based on.
    {
        Stage stage;
        stage.name = "load-model";
        stage.artifacts = {"model.json"};
        stage.fingerprint =
            "model:" + facts.digest + ";" + sweepConfig + ";atlas:" + atlasConfig;
        stage.body = [&options, &facts](StageContext& context) {
            writeTextFile(context.runDirectory / "model.json", modelSummary(options, facts));
            std::ostringstream detail;
            detail << facts.views.size() << " views, " << facts.model.cameras.size()
                   << " camera(s), " << facts.model.points.size() << " sparse points, "
                   << facts.sourceBytes << " source bytes, digest " << facts.digest;
            return success(context, 0, detail.str());
        };
        stages.push_back(std::move(stage));
    }

    // One depth stage per view.
    for (const ViewFacts& view : facts.views) {
        const std::vector<std::uint64_t> viewSources =
            sourcesFor(facts, view.id, options.sourcesPerView);
        Stage stage;
        stage.name = depthStageName(view.id);
        stage.dependsOn = {"load-model"};
        stage.artifacts = {depthArtifactPath(view.id)};
        stage.fingerprint = "sweep:" + facts.digest + ";reference=" + std::to_string(view.id) +
                            ";sources=" + joinIds(viewSources) + ";" + sweepConfig;
        const std::uint64_t viewId = view.id;
        const std::vector<std::uint64_t> stageSources = viewSources;
        stage.body = [&options, viewId, stageSources](StageContext& context) {
            const auto start = std::chrono::steady_clock::now();
            const arcmesh::ColmapModel model = arcmesh::loadColmapTextModel(options.model);
            const auto imageIt = model.images.find(viewId);
            if (imageIt == model.images.end()) {
                return failure("the model has no image with id " + std::to_string(viewId),
                               "the model changed under the run: check --model and run again");
            }
            const arcmesh::ColmapImage referenceImage = imageIt->second;
            std::vector<std::uint64_t> ordered;
            ordered.push_back(viewId);
            ordered.insert(ordered.end(), stageSources.begin(), stageSources.end());
            std::vector<surface::View> views =
                loadViews(model, options.images, ordered, options.scale);
            surface::SweepOptions sweepOptions;
            sweepOptions.planes = options.planes;
            sweepOptions.patch = options.patch;
            sweepOptions.minSupport = options.minSupport;
            sweepOptions.depthMin = options.depthMin;
            sweepOptions.depthMax = options.depthMax;
            std::vector<const surface::View*> sourceViews;
            for (std::size_t index = 1; index < views.size(); ++index) {
                sourceViews.push_back(&views[index]);
            }
            const surface::DepthSweep depth =
                surface::sweepViewDepth(model, referenceImage, views.front(), sourceViews,
                                        sweepOptions);
            artifacts::DepthArtifact artifact;
            artifact.viewId = viewId;
            artifact.camera = views.front().camera;
            artifact.scale = views.front().scale;
            artifact.minDepth = depth.range.minDepth;
            artifact.maxDepth = depth.range.maxDepth;
            artifact.rangeFromSparse = depth.rangeFromSparse;
            artifact.pixels = depth.sweep.pixels;
            artifacts::writeDepth(context.runDirectory / depthArtifactPath(viewId), artifact);
            std::ostringstream detail;
            detail << std::setprecision(9) << "reference " << viewId << ", sources "
                   << joinIds(stageSources) << ", " << depth.sweep.stats.validCount << " of "
                   << depth.sweep.pixels.size() << " pixels valid, range ["
                   << depth.range.minDepth << ", " << depth.range.maxDepth << "]"
                   << (depth.rangeFromSparse ? " from sparse tracks" : " from the command line")
                   << ", sweep " << depth.seconds << " s";
            if (depth.sparse.count != 0) {
                detail << ", sparse check on " << depth.sparse.count << " points: median "
                       << depth.sparse.median << ", p95 " << depth.sparse.p95
                       << ", mean relative " << depth.sparse.meanRelative;
            }
            detail << ", total " << secondsSince(start) << " s";
            return success(context, depth.sweep.pixels.size() * sizeof(arcmesh::SweepPixel), detail.str());
        };
        stages.push_back(std::move(stage));
    }

    std::vector<std::string> depthStages;
    for (const ViewFacts& view : facts.views) {
        depthStages.push_back(depthStageName(view.id));
    }

    // fuse: every depth map into one sparse field, in one place, so the voxel size used is the
    // size recorded.
    //
    // The size itself is a decision this stage has to explain, not just apply: the two-pixel
    // rule follows the depth range, so on fine views it can ask for a field larger than memory.
    // `planVoxelSize` measures the derived size against a block ceiling, coarsens it when it
    // does not fit, and hands back the warning that ends up in the record and in --json. The
    // ceiling is part of the fingerprint because it changes the field: raising it must re-fuse
    // rather than resume a field built under the old limit.
    {
        Stage stage;
        stage.name = "fuse";
        stage.dependsOn = depthStages;
        stage.artifacts = {"field.tsdf", "voxel.json"};
        stage.fingerprint = "fuse:" + facts.digest + ";" + geometryConfig +
                            ";ceiling=" + std::to_string(surface::defaultBlockCeiling);
        stage.body = [&options, &facts, &voxelPlan](StageContext& context) {
            const auto start = std::chrono::steady_clock::now();
            const DepthSet depths = readDepthSet(context.runDirectory, facts);
            const surface::VoxelPlan plan = surface::planVoxelSize(
                depths.maps, depths.focal, depths.minDepth, depths.maxDepth, options.voxel);
            const arcmesh::FusionResult field =
                surface::fuseDepthMaps(depths.maps, plan.voxelSize);
            // The field is the exact answer for the block count at the size that was used, so the
            // record takes it from there instead of paying for a second measuring pass.
            voxelPlan = plan;
            voxelPlan->blocks = static_cast<std::uint64_t>(field.blocks.size());
            writeTextFile(context.runDirectory / "voxel.json", voxelDocument(*voxelPlan));
            artifacts::writeField(context.runDirectory / "field.tsdf", field);
            std::uint64_t bytes = 0;
            for (const arcmesh::FusionBlock& block : field.blocks) {
                bytes += block.voxels.size() * sizeof(arcmesh::FusionVoxel);
            }
            std::ostringstream detail;
            detail << std::setprecision(9) << "voxel " << plan.voxelSize
                   << (plan.requested > 0.0 ? " requested" : " derived") << ", "
                   << field.blocks.size() << " blocks in the field (two-pixel " << plan.derived
                   << ", which would need " << plan.blocksAtDerived << " blocks; ceiling "
                   << plan.ceiling
                   << (plan.coarsened ? ", coarsened to fit)" : ", not reached)")
                   << ", " << field.stats.totalVoxels << " voxels, "
                   << field.stats.integratedVoxels << " integrated, " << field.stats.surfaceVoxels
                   << " surface, " << field.stats.freeVoxels << " free, " << field.stats.seconds
                   << " s of fusion, total " << secondsSince(start) << " s";
            return success(context, bytes, detail.str());
        };
        stages.push_back(std::move(stage));
    }

    // extract: the field to a triangle mesh.
    {
        Stage stage;
        stage.name = "extract";
        stage.dependsOn = {"fuse"};
        stage.artifacts = {"mesh.ply"};
        stage.fingerprint = "extract:" + facts.digest + ";" + geometryConfig;
        stage.body = [](StageContext& context) {
            const auto start = std::chrono::steady_clock::now();
            const arcmesh::FusionResult field =
                artifacts::readField(context.runDirectory / "field.tsdf");
            const arcmesh::Mesh mesh = surface::extractSurface(field);
            arcmesh::writePly(context.runDirectory / "mesh.ply", mesh);
            std::ostringstream detail;
            detail << std::setprecision(9) << mesh.vertices.size() << " vertices, "
                   << mesh.triangles.size() << " triangles, " << mesh.stats.cellsExtracted
                   << " cells extracted of " << mesh.stats.cellsVisited << ", "
                   << mesh.stats.cellsUnsupported << " unsupported, "
                   << mesh.stats.ambiguousFaces << " ambiguous faces resolved, "
                   << mesh.stats.seconds << " s of extraction, total " << secondsSince(start)
                   << " s";
            return success(context, mesh.vertices.size() * sizeof(arcmesh::MeshVertex) +
                               mesh.triangles.size() * sizeof(mesh.triangles.front()),
                           detail.str());
        };
        stages.push_back(std::move(stage));
    }

    // atlas: charts and packing. The density is measured on the depth maps this run already
    // produced, so this stage does not decode the images again.
    //
    // This is deliberately not what `texture` measures. That command runs no sweep, so the only
    // depth it ever holds is the one it renders from its frozen mesh, and it derives density
    // from that. Here the sweep depth maps came first and are the evidence the mesh was built
    // from, so they are what the density is measured on - and reading them keeps a checkpointed
    // run from decoding every image a second time. Same unit, same median rule, different depth.
    // Neither number estimates the other, so the same mesh may legitimately get a different
    // derived density from the two commands, and a `texture` atlas and a `reconstruct` atlas of
    // that mesh are allowed to differ because of it.
    std::vector<std::string> atlasDependencies = depthStages;
    atlasDependencies.push_back("extract");
    {
        Stage stage;
        stage.name = "atlas";
        stage.dependsOn = atlasDependencies;
        stage.artifacts = {"atlas.json"};
        stage.fingerprint = "atlas:" + facts.digest + ";" + atlasConfig;
        stage.body = [&options, &facts](StageContext& context) {
            const auto start = std::chrono::steady_clock::now();
            const arcmesh::Mesh mesh = arcmesh::readPly(context.runDirectory / "mesh.ply").mesh;
            surface::AtlasRequest request;
            request.atlas = options.atlas;
            request.gutter = options.gutter;
            request.texelsPerUnit = options.texelsPerUnit;
            if (options.texelsPerUnit <= 0.0) {
                const DepthSet depths = readDepthSet(context.runDirectory, facts);
                request.derivedTexelsPerUnit =
                    surface::derivedTexelsPerUnit(depths.maps, request.densitySamples);
            }
            const surface::AtlasResult atlas = surface::buildAtlasForMesh(mesh, request);
            writeTextFile(context.runDirectory / "atlas.json", atlasDocument(request, atlas, mesh));
            std::ostringstream detail;
            detail << std::setprecision(9) << atlas.layout.width << 'x' << atlas.layout.height
                   << ", " << atlas.layout.charts.size() << " charts, density "
                   << atlas.layout.texelsPerUnit << " texels per unit ("
                   << (atlas.densityDerived ? "derived from " : "given as ")
                   << atlas.wantedTexelsPerUnit << "), coverage " << atlas.layout.coverage
                   << ", distortion max " << atlas.layout.maxDistortion << " mean "
                   << atlas.layout.meanDistortion << ", digest "
                   << artifacts::hex64(artifacts::layoutDigest(atlas.layout)) << ", "
                   << atlas.seconds << " s of charting, total " << secondsSince(start) << " s";
            return success(context, atlas.layout.vertices.size() * sizeof(arcmesh::AtlasVertex),
                           detail.str());
        };
        stages.push_back(std::move(stage));
    }

    // bake: colour, from every selected view. No view is held out: every view also contributed
    // depth, so holding one out here would say nothing the `texture` command's held-out
    // comparison does not already say.
    {
        Stage stage;
        stage.name = "bake";
        stage.dependsOn = {"atlas"};
        stage.artifacts = {"texture.amtex", "texture.json"};
        stage.fingerprint = "bake:" + facts.digest + ";" + atlasConfig + ";scale=" +
                            std::to_string(options.scale);
        stage.body = [&options, &facts](StageContext& context) {
            const auto start = std::chrono::steady_clock::now();
            const arcmesh::Mesh mesh = arcmesh::readPly(context.runDirectory / "mesh.ply").mesh;
            AtlasRecord record;
            const arcmesh::AtlasLayout layout =
                rebuildAtlas(context.runDirectory / "atlas.json", mesh, record);
            std::vector<std::uint64_t> ids;
            for (const ViewFacts& view : facts.views) {
                ids.push_back(view.id);
            }
            std::vector<surface::View> views = loadViews(
                arcmesh::loadColmapTextModel(options.model), options.images, ids, options.scale);
            std::uint64_t pyramidBytes = 0;
            for (surface::View& view : views) {
                view.finalise(mesh);
                pyramidBytes += view.pyramidBytes +
                                view.depthMap.size() * sizeof(arcmesh::SweepPixel);
            }
            surface::BakeRequest bakeRequest;
            bakeRequest.gutter = options.gutter;
            bakeRequest.firstView = 0;
            const surface::BakeResult bake = surface::bakeAtlas(mesh, layout, views, bakeRequest);
            const surface::EvaluationRequest evaluationRequest;
            const surface::Evaluation evaluation = surface::evaluateAtlas(
                mesh, layout, bake.texture, bake.sources, evaluationRequest);
            artifacts::writeTexture(context.runDirectory / "texture.amtex", bake.texture);

            std::ostringstream out;
            out << std::setprecision(12);
            out << "{\"schema_version\":" << kRecordSchemaVersion
                << ",\"stage\":\"bake\",\"atlas_digest\":";
            arcmesh::app::writeJsonText(out, artifacts::hex64(artifacts::layoutDigest(layout)));
            out << ",\"texture\":{\"width\":" << bake.texture.width
                << ",\"height\":" << bake.texture.height << ",\"atlas_wanted_texels_per_unit\":"
                << record.wantedTexelsPerUnit << "},\"bake\":{\"texels\":" << bake.stats.texels
                << ",\"valid_texels\":" << bake.stats.validTexels
                << ",\"gutter_texels\":" << bake.stats.gutterTexels
                << ",\"no_view_texels\":" << bake.stats.noViewTexels
                << ",\"rejected_frustum\":" << bake.stats.rejectedFrustum
                << ",\"rejected_backface\":" << bake.stats.rejectedBackface
                << ",\"rejected_occluded\":" << bake.stats.rejectedOccluded
                << ",\"rejected_disagreement\":" << bake.stats.rejectedDisagreement
                << ",\"mean_sample_count\":" << bake.stats.meanSampleCount
                << ",\"mean_texel_footprint\":" << bake.stats.meanTexelFootprint
                << ",\"seam_colour_error\":" << bake.stats.seamColourError
                << ",\"seam_colour_error_before\":" << bake.stats.seamColourErrorBefore
                << "},\"metrics\":{\"coverage\":"
                << evaluation.metrics.coverage << ",\"triangle_coverage_fraction\":"
                << evaluation.metrics.coverageFractionOfTexelsInsideTriangles
                << ",\"rect_fill_fraction\":" << evaluation.metrics.rectFillFraction
                << ",\"observed_texels\":" << evaluation.metrics.observedTexels
                << ",\"triangle_texels\":" << evaluation.metrics.triangleTexels
                << ",\"mean_sample_count\":" << evaluation.metrics.meanSampleCount
                << ",\"mean_texel_footprint\":" << evaluation.metrics.meanTexelFootprint
                << ",\"chart_distortion_max\":" << evaluation.metrics.chartDistortionMax
                << ",\"chart_distortion_mean\":" << evaluation.metrics.chartDistortionMean
                << ",\"seam_samples\":" << evaluation.metrics.seamSamples
                << ",\"seam_error_mean\":" << evaluation.metrics.seamErrorMean
                << ",\"seam_error_p95\":" << evaluation.metrics.seamErrorP95
                << ",\"seam_error_max\":" << evaluation.metrics.seamErrorMax
                << ",\"leaked_texels\":" << evaluation.metrics.leakedTexels
                << ",\"leakage_fraction\":" << evaluation.metrics.leakageFraction
                << ",\"sharpness_ratio\":" << evaluation.metrics.sharpnessRatio
                << ",\"sharpness_pairs\":" << evaluation.metrics.sharpnessPairs
                << "},\"views\":{\"count\":"
                << views.size() << ",\"visibility_stride\":" << evaluation.visibilityStride
                << "}}";
            writeTextFile(context.runDirectory / "texture.json", out.str());

            std::ostringstream detail;
            detail << std::setprecision(9) << bake.texture.width << 'x' << bake.texture.height
                   << " texels, " << bake.stats.validTexels << " observed, "
                   << bake.stats.gutterTexels << " gutter, " << bake.stats.noViewTexels
                   << " with no view, triangle coverage "
                   << evaluation.metrics.coverageFractionOfTexelsInsideTriangles
                   << ", seam error " << evaluation.metrics.seamErrorMean << " over "
                   << evaluation.metrics.seamSamples << " pairs, leakage "
                   << evaluation.metrics.leakedTexels << ", sharpness "
                   << evaluation.metrics.sharpnessRatio << ", total " << secondsSince(start)
                   << " s";
            return success(context, pyramidBytes + bake.texture.rgb.size() * sizeof(float), detail.str());
        };
        stages.push_back(std::move(stage));
    }

    // export: the GLB.
    {
        Stage stage;
        stage.name = "export";
        stage.dependsOn = {"bake"};
        stage.artifacts = {"model.glb"};
        stage.fingerprint = "export:" + facts.digest + ";" + atlasConfig + ";gutter=" +
                                    std::to_string(options.gutter);
        stage.body = [&facts](StageContext& context) {
            const arcmesh::Mesh mesh = arcmesh::readPly(context.runDirectory / "mesh.ply").mesh;
            AtlasRecord record;
            const arcmesh::AtlasLayout layout =
                rebuildAtlas(context.runDirectory / "atlas.json", mesh, record);
            const arcmesh::Texture texture =
                artifacts::readTexture(context.runDirectory / "texture.amtex");
            surface::GlbRequest request;
            request.output = context.runDirectory / "model.glb";
            // Nothing here is metric: a COLMAP model without a calibration is unitless, so the
            // export must not claim metres.
            request.metricScale = false;
            for (const ViewFacts& view : facts.views) {
                request.textureSourceIds.push_back(view.id);
            }
            const arcmesh::GlbReport report = surface::exportGlb(mesh, layout, texture, request);
            std::ostringstream detail;
            detail << report.bytes << " bytes, " << report.vertices << " vertices, "
                   << report.triangles << " triangles, PNG " << report.pngBytes << " bytes, "
                   << (report.indicesUint16 ? "uint16" : "uint32") << " indices";
            for (const std::string& warning : report.warnings) {
                detail << "; warning: " << warning;
            }
            return success(context, report.bytes, detail.str());
        };
        stages.push_back(std::move(stage));
    }

    // audit: what the geometry is, in numbers a later change can be compared against.
    {
        Stage stage;
        stage.name = "audit";
        stage.dependsOn = {"extract"};
        stage.artifacts = {"audit.json"};
        stage.fingerprint = "audit:" + facts.digest + ";v1";
        stage.body = [](StageContext& context) {
            const arcmesh::Mesh mesh = arcmesh::readPly(context.runDirectory / "mesh.ply").mesh;
            if (mesh.vertices.empty()) {
                return failure("mesh.ply holds no vertices",
                               "the extract stage produced an empty mesh: check the fuse detail "
                               "and run again with a larger --voxel");
            }
            const arcmesh::MeshAudit audit = arcmesh::auditMesh(mesh);
            arcmesh::Vec3 minimum = mesh.vertices.front().position;
            arcmesh::Vec3 maximum = minimum;
            for (const arcmesh::MeshVertex& vertex : mesh.vertices) {
                minimum.x = std::min(minimum.x, vertex.position.x);
                minimum.y = std::min(minimum.y, vertex.position.y);
                minimum.z = std::min(minimum.z, vertex.position.z);
                maximum.x = std::max(maximum.x, vertex.position.x);
                maximum.y = std::max(maximum.y, vertex.position.y);
                maximum.z = std::max(maximum.z, vertex.position.z);
            }
            std::ostringstream out;
            out << std::setprecision(12);
            out << "{\"schema_version\":" << kRecordSchemaVersion << ",\"stage\":\"audit\","
                << "\"vertices\":" << audit.vertices << ",\"triangles\":" << audit.triangles
                << ",\"edges\":" << audit.edges << ",\"boundary_edges\":" << audit.boundaryEdges
                << ",\"non_manifold_edges\":" << audit.nonManifoldEdges
                << ",\"misoriented_edges\":" << audit.misorientedEdges
                << ",\"repeated_index_triangles\":" << audit.repeatedIndexTriangles
                << ",\"euler_characteristic\":" << audit.eulerCharacteristic
                << ",\"components\":" << audit.components << ",\"signed_volume\":"
                << audit.signedVolume << ",\"watertight\":"
                << (audit.boundaryEdges == 0 && audit.nonManifoldEdges == 0 ? "true" : "false")
                << ",\"bounds\":{\"min\":[" << minimum.x << ',' << minimum.y << ',' << minimum.z
                << "],\"max\":[" << maximum.x << ',' << maximum.y << ',' << maximum.z
                << "],\"size\":[" << (maximum.x - minimum.x) << ',' << (maximum.y - minimum.y)
                << ',' << (maximum.z - minimum.z) << "]}}";
            writeTextFile(context.runDirectory / "audit.json", out.str());
            std::ostringstream detail;
            detail << std::setprecision(9) << audit.vertices << " vertices, " << audit.triangles
                   << " triangles, " << audit.components << " components, " << audit.boundaryEdges
                   << " boundary edges, " << audit.nonManifoldEdges << " non-manifold, euler "
                   << audit.eulerCharacteristic << ", signed volume " << audit.signedVolume
                   << ", size [" << (maximum.x - minimum.x) << ", " << (maximum.y - minimum.y)
                   << ", " << (maximum.z - minimum.z) << ']';
            return success(context, 0, detail.str());
        };
        stages.push_back(std::move(stage));
    }
    return stages;
}

// ---------------------------------------------------------------------------------------
// The geometry-only baseline.
//
// A baseline is only useful if a later reader can tell whether a change in the mesh hash is a
// change in the code or a change in the inputs, so the record carries a `comparability` block:
// every field there has to be equal for two baselines to be comparable. It covers the model
// files, the selected views and their image bytes, the options that reach the geometry, and the
// compiler and build type. When the comparability fields are equal and the mesh hash differs,
// the geometry changed; when they differ, the hash differs for a reason nobody can attribute.
// ---------------------------------------------------------------------------------------

[[nodiscard]] std::filesystem::path writeBaseline(const Options& options, const Preflight& facts,
                                                  const std::filesystem::path& runDirectory,
                                                  const std::optional<surface::VoxelPlan>& voxelPlan)
{
    const std::filesystem::path meshPath = runDirectory / "mesh.ply";
    const std::filesystem::path auditPath = runDirectory / "audit.json";
    if (!std::filesystem::is_regular_file(meshPath) ||
        !std::filesystem::is_regular_file(auditPath)) {
        throw std::runtime_error(
            "cannot freeze a baseline: the run left no mesh.ply or audit.json");
    }
    const arcmesh::Mesh mesh = arcmesh::readPly(meshPath).mesh;
    json::JsonValue audit;
    if (!arcmesh::app::readJsonFile(auditPath, audit) ||
        audit.kind != json::JsonValue::Kind::object) {
        throw std::runtime_error("cannot freeze a baseline: audit.json is unreadable");
    }
    std::ostringstream out;
    out << std::setprecision(17);
    out << "{\"schema_version\":" << kRecordSchemaVersion
        << ",\"kind\":\"arcmesh_geometry_baseline\",\"stage\":\"t023_reconstruct\","
        << "\"compiler\":";
    arcmesh::app::writeJsonText(out, ARCMESH_COMPILER);
    out << ",\"build_type\":";
    arcmesh::app::writeJsonText(out, ARCMESH_BUILD_TYPE);
    out << ",\"configuration\":{\"model\":";
    arcmesh::app::writeJsonText(out, options.model.generic_string());
    out << ",\"images\":";
    arcmesh::app::writeJsonText(out, options.images.generic_string());
    out << ",\"config\":";
    arcmesh::app::writeJsonText(out, describeConfiguration(options));
    out << ",\"views\":[";
    for (std::size_t index = 0; index < facts.views.size(); ++index) {
        if (index != 0) {
            out << ',';
        }
        out << facts.views[index].id;
    }
    out << "]},\"comparability\":{\"model_digest\":";
    arcmesh::app::writeJsonText(out, facts.digest);
    out << ",\"views\":[";
    for (std::size_t index = 0; index < facts.views.size(); ++index) {
        if (index != 0) {
            out << ',';
        }
        out << "{\"id\":" << facts.views[index].id << ",\"sha256\":";
        arcmesh::app::writeJsonText(out, facts.views[index].sha256);
        out << '}';
    }
    out << "],\"config\":";
    arcmesh::app::writeJsonText(out, describeConfiguration(options));
    // The field the mesh came out of is the baseline's input, and a coarsened voxel size changes
    // it while the command line stays the same, so the decision is part of comparability.
    out << ",\"voxel\":";
    if (voxelPlan.has_value()) {
        const surface::VoxelPlan& plan = *voxelPlan;
        out << "{\"used\":" << plan.voxelSize << ",\"derived\":" << plan.derived
            << ",\"blocks\":" << plan.blocks << ",\"blocks_at_derived\":" << plan.blocksAtDerived
            << ",\"ceiling\":" << plan.ceiling
            << ",\"coarsened\":" << (plan.coarsened ? "true" : "false") << '}';
    } else {
        out << "null";
    }
    out << ",\"compiler\":";
    arcmesh::app::writeJsonText(out, ARCMESH_COMPILER);
    out << ",\"build_type\":";
    arcmesh::app::writeJsonText(out, ARCMESH_BUILD_TYPE);
    out << ",\"rule\":";
    arcmesh::app::writeJsonText(
        out,
        "Two geometry baselines are comparable only when every field of this block is equal: "
        "the same model files (model_digest), the same selected views and image bytes, the same "
        "geometry options (config), the same voxel plan (voxel: the size fusion used and the "
        "block ceiling that allowed it, which a changed ceiling can move while the command line "
        "stays the same), and the same compiler and build type, because an "
        "optimisation level can change floating-point contraction. With equal comparability "
        "fields, an equal mesh sha256 means the geometry did not change and a different one "
        "means it did. With unequal fields the hash difference cannot be attributed.");
    out << "},\"mesh\":{\"artifact\":\"mesh.ply\",\"sha256\":";
    arcmesh::app::writeJsonText(out, artifacts::fileSha256(meshPath));
    out << ",\"bytes\":" << artifacts::fileBytes(meshPath) << ",\"vertices\":"
        << mesh.vertices.size() << ",\"triangles\":" << mesh.triangles.size()
        << "},\"audit\":{";
    const char* keys[] = {"vertices",          "triangles",
                          "edges",             "boundary_edges",
                          "non_manifold_edges", "misoriented_edges",
                          "euler_characteristic", "components",
                          "signed_volume",     "watertight"};
    for (std::size_t index = 0; index < sizeof(keys) / sizeof(keys[0]); ++index) {
        const json::JsonValue* value = audit.member(keys[index]);
        if (value == nullptr) {
            throw std::runtime_error(std::string("cannot freeze a baseline: audit.json has no ") +
                                     keys[index]);
        }
        if (index != 0) {
            out << ',';
        }
        out << '"' << keys[index] << "\":";
        if (value->kind == json::JsonValue::Kind::number) {
            out << value->number;
        } else if (value->kind == json::JsonValue::Kind::boolean) {
            out << (value->boolean ? "true" : "false");
        } else {
            arcmesh::app::writeJsonText(out, value->text);
        }
    }
    out << "}}\n";
    const std::filesystem::path path = *options.freeze;
    writeTextFile(path, out.str());
    return path;
}

// ---------------------------------------------------------------------------------------
// Reporting.
// ---------------------------------------------------------------------------------------

struct ArtifactLine {
    std::string path;
    std::uint64_t bytes = 0;
    std::string sha256;
};

[[nodiscard]] std::vector<ArtifactLine> describeArtifacts(const std::filesystem::path& runDirectory,
                                                         const StageRecord& record)
{
    std::vector<ArtifactLine> lines;
    for (const std::filesystem::path& artifact : record.artifacts) {
        const std::filesystem::path path = runDirectory / artifact;
        std::error_code error;
        if (!std::filesystem::is_regular_file(path, error) || error) {
            lines.push_back({artifact.generic_string(), 0, ""});
            continue;
        }
        lines.push_back(
            {artifact.generic_string(), artifacts::fileBytes(path), artifacts::fileSha256(path)});
    }
    return lines;
}

void writeJsonReport(const Options& options, const Preflight& facts, const PipelineResult& result,
                     const std::optional<std::filesystem::path>& freezePath,
                     const std::optional<surface::VoxelPlan>& voxelPlan)
{
    using arcmesh::app::writeJsonText;
    std::ostringstream out;
    out << std::setprecision(12);
    out << "{\"schema_version\":1,\"stage\":\"t023_reconstruct\",\"compiler\":";
    writeJsonText(out, ARCMESH_COMPILER);
    out << ",\"build_type\":";
    writeJsonText(out, ARCMESH_BUILD_TYPE);
    out << ",\"run\":";
    writeJsonText(out, options.run.generic_string());
    out << ",\"ok\":" << (result.ok ? "true" : "false") << ",\"seconds\":" << result.seconds
        << ",\"budget_exhausted\":" << (result.budgetExhausted ? "true" : "false")
        << ",\"failed_stage\":";
    writeJsonText(out, result.failedStage);
    out << ",\"failure_reason\":";
    writeJsonText(out, result.failureReason);
    out << ",\"next_step\":";
    writeJsonText(out, result.nextStep);
    out << ",\"configuration\":{\"model\":";
    writeJsonText(out, options.model.generic_string());
    out << ",\"images\":";
    writeJsonText(out, options.images.generic_string());
    out << ",\"views\":[";
    for (std::size_t index = 0; index < facts.views.size(); ++index) {
        if (index != 0) {
            out << ',';
        }
        out << facts.views[index].id;
    }
    out << "],\"config\":";
    writeJsonText(out, describeConfiguration(options));
    out << ",\"model_digest\":";
    writeJsonText(out, facts.digest);
    // Both voxel numbers, because the run has to be able to explain why it fused at the size it
    // did: the two-pixel rule's answer and the size the block ceiling allowed are different
    // facts, and only the second one shaped the mesh.
    out << "},\"voxel\":";
    if (voxelPlan.has_value()) {
        const surface::VoxelPlan& plan = *voxelPlan;
        out << "{\"requested\":" << plan.requested << ",\"derived\":" << plan.derived
            << ",\"used\":" << plan.voxelSize << ",\"blocks\":" << plan.blocks
            << ",\"blocks_at_derived\":" << plan.blocksAtDerived << ",\"ceiling\":"
            << plan.ceiling << ",\"coarsened\":" << (plan.coarsened ? "true" : "false")
            << ",\"warning\":";
        writeJsonText(out, plan.warning);
        out << '}';
    } else {
        out << "null"; // the run stopped before the fuse stage, so no size was chosen
    }
    out << ",\"stages\":[";
    std::size_t ran = 0;
    std::size_t skipped = 0;
    for (std::size_t index = 0; index < result.records.size(); ++index) {
        const StageRecord& record = result.records[index];
        ran += record.status == StageStatus::succeeded ? 1 : 0;
        skipped += record.status == StageStatus::skipped ? 1 : 0;
        if (index != 0) {
            out << ',';
        }
        out << "{\"name\":";
        writeJsonText(out, record.name);
        out << ",\"status\":";
        writeJsonText(out, arcmesh::app::stageStatusName(record.status));
        out << ",\"seconds\":" << record.seconds << ",\"peak_bytes\":" << record.peakBytes
            << ",\"message\":";
        writeJsonText(out, record.message);
        out << ",\"detail\":";
        writeJsonText(out, record.detail);
        out << ",\"artifacts\":[";
        const std::vector<ArtifactLine> lines = describeArtifacts(options.run, record);
        for (std::size_t artifact = 0; artifact < lines.size(); ++artifact) {
            if (artifact != 0) {
                out << ',';
            }
            out << "{\"path\":";
            writeJsonText(out, lines[artifact].path);
            out << ",\"bytes\":" << lines[artifact].bytes << ",\"sha256\":";
            writeJsonText(out, lines[artifact].sha256);
            out << '}';
        }
        out << "]}";
    }
    out << "],\"totals\":{\"stages\":" << result.records.size() << ",\"ran\":" << ran
        << ",\"skipped\":" << skipped << "},\"freeze\":";
    if (freezePath.has_value()) {
        writeJsonText(out, freezePath->generic_string());
    } else {
        out << "null";
    }
    out << "}\n";
    std::cout << out.str() << std::flush;
}

void writeTextReport(const Options& options, const Preflight& facts, const PipelineResult& result,
                     const std::optional<std::filesystem::path>& freezePath,
                     const std::optional<surface::VoxelPlan>& voxelPlan)
{
    std::cout << std::setprecision(9);
    std::cout << "Reconstruct: model " << options.model.generic_string() << ", images "
              << options.images.generic_string() << "\n  Working scale " << options.scale << ", "
              << options.planes << " planes, atlas cap " << options.atlas << ", voxel "
              << (options.voxel > 0.0 ? std::to_string(options.voxel) : "derived") << "\n  Views ("
              << facts.views.size() << "):";
    for (const ViewFacts& view : facts.views) {
        std::cout << ' ' << view.id;
    }
    std::cout << "\n  Model digest " << facts.digest << ", run " << options.run.generic_string()
              << "\n";
    if (voxelPlan.has_value()) {
        const surface::VoxelPlan& plan = *voxelPlan;
        std::cout << "  Voxel " << plan.voxelSize
                  << (plan.requested > 0.0 ? " requested" : " derived") << ", " << plan.blocks
                  << " blocks (ceiling " << plan.ceiling << "; the two-pixel rule asks for "
                  << plan.derived << ", which would need " << plan.blocksAtDerived << ")\n";
        if (!plan.warning.empty()) {
            std::cout << "  Warning: " << plan.warning << '\n';
        }
    }
    for (const StageRecord& record : result.records) {
        std::cout << "  " << std::left << std::setw(14) << record.name << std::right << ' '
                  << std::setw(11) << arcmesh::app::stageStatusName(record.status) << ' '
                  << std::setw(9) << record.seconds << " s";
        if (!record.artifacts.empty()) {
            std::cout << "  " << record.artifacts.front().generic_string();
        }
        std::cout << '\n';
        if (record.status != StageStatus::succeeded && !record.message.empty()) {
            std::cout << "      " << record.message << '\n';
            if (!record.nextStep.empty()) {
                std::cout << "      next: " << record.nextStep << '\n';
            }
        }
    }
    std::size_t ran = 0;
    std::size_t skipped = 0;
    for (const StageRecord& record : result.records) {
        ran += record.status == StageStatus::succeeded ? 1 : 0;
        skipped += record.status == StageStatus::skipped ? 1 : 0;
    }
    std::cout << "  Time " << result.seconds << " s (" << ran << " stages ran, " << skipped
              << " skipped)\n";
    const StageRecord* fuse = result.find("fuse");
    if (fuse != nullptr && !fuse->detail.empty()) {
        std::cout << "  Fuse: " << fuse->detail << '\n';
    }
    const StageRecord* audit = result.find("audit");
    if (audit != nullptr && !audit->detail.empty()) {
        std::cout << "  Mesh: " << audit->detail << '\n';
    }
    const StageRecord* exportStage = result.find("export");
    if (exportStage != nullptr && !exportStage->detail.empty()) {
        std::cout << "  Export: " << exportStage->detail << '\n';
    }
    if (!result.ok) {
        std::cout << "  Failed: " << result.failedStage << ": " << result.failureReason << '\n';
        if (!result.nextStep.empty()) {
            std::cout << "  Next: " << result.nextStep << '\n';
        }
    }
    if (freezePath.has_value()) {
        std::cout << "  Baseline written to " << freezePath->generic_string() << '\n';
    }
    std::cout << std::flush;
}

} // namespace

int runReconstruct(int count, wchar_t* const args[])
{
    try {
        const Options options = parse(count, args);
        // The stage fingerprints and the view set come from the preflight, and a fingerprint has
        // to exist before the first stage runs, so a bad model or a missing image fails here -
        // before a run directory is created and before any stage can record a start.
        const Preflight facts = preflight(options);
        // The fuse stage fills this in: the voxel size is only known once the depth maps exist,
        // and the report and the baseline both have to state it.
        std::optional<surface::VoxelPlan> voxelPlan;
        const std::vector<Stage> stages = buildStages(options, facts, voxelPlan);
        PipelineOptions pipelineOptions;
        pipelineOptions.runDirectory = options.run;
        pipelineOptions.resume = options.resume;
        pipelineOptions.budgetSeconds = options.budgetSeconds;
        pipelineOptions.budgetBytes = options.budgetBytes;
        pipelineOptions.verbose = !options.json;
        const PipelineResult result = arcmesh::app::runPipeline(stages, pipelineOptions);
        // A resumed run skips `fuse`, so the stage does not hand the plan back. The report and the
        // baseline still have to state the size the field was fused at, and reading the record the
        // fuse stage wrote states it exactly; recomputing it would measure every depth map again
        // (about forty seconds here) to print one line, and a resume that costs as much as a run
        // is not a resume.
        if (!voxelPlan.has_value() && result.ok) {
            voxelPlan = readVoxelPlan(options.run / "voxel.json");
        }
        std::optional<std::filesystem::path> freezePath;
        if (result.ok && options.freeze.has_value()) {
            freezePath = writeBaseline(options, facts, options.run, voxelPlan);
        }
        if (options.json) {
            writeJsonReport(options, facts, result, freezePath, voxelPlan);
        } else {
            writeTextReport(options, facts, result, freezePath, voxelPlan);
        }
        return result.ok ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "Reconstruct: " << error.what() << '\n';
        return 1;
    }
}
