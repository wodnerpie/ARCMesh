// Checkpoint reuse across a byte-identical copy/relocation, through the shipped
// `arcmesh reconstruct` CLI. Content identity must ignore directory names while
// still failing closed on changed image/model bytes and changed stage artifacts.
// The source run is never modified; every copied run is regenerated from it.

#include "app/json_read.h"
#include "app/stage_artifacts.h"
#include "geometry/marching_cubes.h"
#include "geometry/ply.h"

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace fs = std::filesystem;
using arcmesh::app::json_parse::JsonReader;
using arcmesh::app::json_parse::JsonValue;

void require(bool condition, std::string_view message)
{
    if (!condition) {
        throw std::runtime_error(std::string(message));
    }
}

[[nodiscard]] std::string quote(const std::string& text)
{
    return "\"" + text + "\"";
}

[[nodiscard]] std::string number(double value)
{
    std::ostringstream text;
    text.precision(17);
    text << value;
    return text.str();
}

[[nodiscard]] std::string readFile(const fs::path& path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("cannot read " + path.generic_string());
    }
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

void writeFile(const fs::path& path, std::string_view bytes)
{
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("cannot write " + path.generic_string());
    }
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    if (!out) {
        throw std::runtime_error("cannot write " + path.generic_string());
    }
}

[[nodiscard]] bool fileExists(const fs::path& path)
{
    std::error_code error;
    return fs::is_regular_file(path, error) && !error;
}

struct CliResult {
    int exitCode = -1;
    JsonValue json;
    std::string log;
};

[[nodiscard]] CliResult runCliRaw(const fs::path& executable,
                                  const std::vector<std::string>& args,
                                  const fs::path& logPath)
{
    std::string command = "\"\"" + executable.string() + "\"";
    for (const std::string& arg : args) {
        command += " ";
        command += quote(arg);
    }
    command += " > " + quote(logPath.string()) + " 2>&1\"";
    CliResult result;
    result.exitCode = std::system(command.c_str());
    result.log = readFile(logPath);
    return result;
}

[[nodiscard]] CliResult runCli(const fs::path& executable, const std::vector<std::string>& args,
                               const fs::path& logPath)
{
    CliResult result = runCliRaw(executable, args, logPath);
    std::istringstream lines(result.log);
    std::string line;
    std::string document;
    while (std::getline(lines, line)) {
        if (!line.empty() && line.front() == '{') {
            document = line;
        }
    }
    require(!document.empty(), "the CLI did not print JSON; log: " +
                                   result.log.substr(0, 600));
    JsonReader reader(document);
    require(reader.parse(result.json), "the CLI JSON did not parse");
    return result;
}

[[nodiscard]] const JsonValue* member(const JsonValue* object, const char* name)
{
    return object != nullptr && object->kind == JsonValue::Kind::object ? object->member(name)
                                                                        : nullptr;
}

[[nodiscard]] const JsonValue* stage(const JsonValue& result, const std::string& name)
{
    const JsonValue* stages = member(&result, "stages");
    if (stages == nullptr || stages->kind != JsonValue::Kind::array) {
        return nullptr;
    }
    for (const JsonValue& item : stages->items) {
        if (arcmesh::app::jsonText(member(&item, "name")) == name) {
            return &item;
        }
    }
    return nullptr;
}

[[nodiscard]] std::string text(const JsonValue* object, const char* name)
{
    return arcmesh::app::jsonText(member(object, name));
}

[[nodiscard]] bool boolean(const JsonValue* object, const char* name)
{
    const JsonValue* value = member(object, name);
    return value != nullptr && value->kind == JsonValue::Kind::boolean && value->boolean;
}

[[nodiscard]] std::uint64_t integer(const JsonValue* object, const char* name)
{
    const double value = arcmesh::app::jsonNumber(member(object, name), -1.0);
    return value < 0.0 ? 0 : static_cast<std::uint64_t>(value);
}

void copyTree(const fs::path& from, const fs::path& to)
{
    std::error_code error;
    fs::remove_all(to, error);
    fs::create_directories(to.parent_path(), error);
    if (error) {
        throw std::runtime_error("cannot create " + to.parent_path().generic_string() + ": " +
                                 error.message());
    }
    fs::copy(from, to, fs::copy_options::recursive | fs::copy_options::overwrite_existing,
             error);
    if (error) {
        throw std::runtime_error("cannot copy " + from.generic_string() + " to " +
                                 to.generic_string() + ": " + error.message());
    }
}

void copyFile(const fs::path& from, const fs::path& to)
{
    std::error_code error;
    fs::copy_file(from, to, fs::copy_options::overwrite_existing, error);
    if (error) {
        throw std::runtime_error("cannot copy " + from.generic_string() + ": " +
                                 error.message());
    }
}

[[nodiscard]] std::uint64_t fnv1a64(std::string_view text)
{
    std::uint64_t hash = 14695981039346656037ULL;
    for (const char character : text) {
        hash ^= static_cast<std::uint8_t>(character);
        hash *= 1099511628211ULL;
    }
    return hash;
}

[[nodiscard]] std::string hex16(std::uint64_t value)
{
    constexpr char digits[] = "0123456789abcdef";
    std::string text(16, '0');
    for (int index = 15; index >= 0; --index) {
        text[static_cast<std::size_t>(index)] = digits[value & 0xf];
        value >>= 4;
    }
    return text;
}

[[nodiscard]] std::string jsonQuote(const std::string& text)
{
    return "\"" + text + "\"";
}

// Reconstruct the pre-content path-inclusive digest from the new model.json's
// stored model files and per-view camera identity. This lets the test create a
// genuine legacy fixture without an old binary.
[[nodiscard]] std::string legacyDigestFromModel(const JsonValue& model,
                                                const std::string& modelPath,
                                                const std::string& imagesPath)
{
    std::ostringstream builder;
    builder << std::setprecision(17) << "model=" << modelPath << ";images=" << imagesPath << ';';
    const JsonValue* files = member(&model, "model_files");
    require(files != nullptr && files->kind == JsonValue::Kind::array,
            "the new model.json records model files");
    for (const JsonValue& file : files->items) {
        builder << text(&file, "name") << '=' << text(&file, "sha256") << ';';
    }
    const JsonValue* views = member(&model, "views");
    require(views != nullptr && views->kind == JsonValue::Kind::array,
            "the new model.json records views");
    for (const JsonValue& view : views->items) {
        builder << integer(&view, "id") << ':' << text(&view, "name") << ':'
                << text(&view, "sha256") << ':' << text(&view, "camera_identity") << ';';
    }
    return hex16(fnv1a64(builder.str()));
}

void replaceAll(std::string& text, const std::string& from, const std::string& to)
{
    if (from.empty()) {
        return;
    }
    for (std::size_t at = text.find(from); at != std::string::npos;
         at = text.find(from, at + to.size())) {
        text.replace(at, from.size(), to);
    }
}

struct Capture {
    fs::path root;
    fs::path model;
    fs::path images;
    double depthMin = 0.0;
    double depthMax = 0.0;
};

[[nodiscard]] Capture makeCapture(const fs::path& executable, const fs::path& scratch)
{
    Capture capture;
    capture.root = scratch / "source";
    capture.model = capture.root / "model";
    capture.images = capture.root / "images";
    const CliResult created = runCli(
        executable,
        {"synth-capture", "--out", capture.root.string(), "--shape", "sphere", "--views", "8",
         "--width", "64", "--height", "64", "--resolution", "32", "--block", "8",
         "--cells-per-unit", "8", "--texture", "hash", "--json"},
        scratch / "synth.log");
    require(created.exitCode == 0, "synth-capture failed: " + created.log.substr(0, 500));
    JsonValue truth;
    require(arcmesh::app::readJsonFile(capture.root / "truth.json", truth),
            "synth-capture wrote no truth.json");
    const JsonValue* bounds = member(&truth, "declared_depth_bounds");
    capture.depthMin = arcmesh::app::jsonNumber(member(bounds, "min"));
    capture.depthMax = arcmesh::app::jsonNumber(member(bounds, "max"));
    require(capture.depthMin > 0.0 && capture.depthMax > capture.depthMin,
            "synth-capture declared no usable depth bounds");
    return capture;
}

[[nodiscard]] std::vector<std::string> reconstructArgs(const Capture& capture,
                                                       const fs::path& run,
                                                       std::uint64_t planes,
                                                       double voxel,
                                                       bool resume)
{
    std::vector<std::string> args{
        "reconstruct", "--model", capture.model.string(), "--images", capture.images.string(),
        "--run", run.string(), "--planes", std::to_string(planes), "--patch", "1",
        "--min-support", "1", "--sources-per-view", "1", "--scale", "1", "--depth-min",
        number(capture.depthMin), "--depth-max", number(capture.depthMax), "--geometry-only",
        "--voxel", number(voxel), "--budget-memory-mib", "64", "--json"};
    if (resume) {
        args.insert(args.end(), "--resume");
    }
    return args;
}

[[nodiscard]] CliResult reconstruct(const fs::path& executable, const Capture& capture,
                                    const fs::path& run, std::uint64_t planes, double voxel,
                                    bool resume, const fs::path& logPath)
{
    return runCli(executable, reconstructArgs(capture, run, planes, voxel, resume), logPath);
}

[[nodiscard]] std::string output(const fs::path& run, const char* relative)
{
    return readFile(run / relative);
}

[[nodiscard]] std::string manifestWithoutHashes(const fs::path& run)
{
    std::string text = readFile(run / "manifest.json");
    const std::string schema = "\"schema_version\":2";
    const std::size_t schemaAt = text.find(schema);
    require(schemaAt != std::string::npos, "the manifest has the hashed schema");
    text.replace(schemaAt, schema.size(), "\"schema_version\":1");
    for (;;) {
        const std::string marker = ",\"artifact_sha256\":[";
        const std::size_t at = text.find(marker);
        if (at == std::string::npos) {
            break;
        }
        const std::size_t end = text.find(']', at);
        require(end != std::string::npos, "the manifest artifact hash array is closed");
        text.erase(at, end - at + 1);
    }
    return text;
}

void seedDeviceTag(const fs::path& run)
{
    std::string text = readFile(run / "manifest.json");
    const std::size_t name = text.find("\"name\":\"depth-1\"");
    require(name != std::string::npos, "depth-1 is in the manifest");
    const std::size_t fingerprint = text.find("\"fingerprint\":\"", name);
    require(fingerprint != std::string::npos, "depth-1 has a fingerprint");
    const std::size_t value = fingerprint + std::string("\"fingerprint\":\"").size();
    const std::size_t end = text.find('"', value);
    require(end != std::string::npos, "depth-1 fingerprint is closed");
    text.insert(end, ";device=gpu");
    writeFile(run / "manifest.json", text);
}

// Removes one descriptive revision token (including its leading ';') from a
// stage's recorded fingerprint, simulating a run directory written by a
// build that predates that algorithm revision. The token must be present:
// a missing token means the binary under test does not bind it at all.
void stripFingerprintToken(const fs::path& run, const char* stageName, const char* token)
{
    std::string text = readFile(run / "manifest.json");
    const std::string nameTag = std::string("\"name\":\"") + stageName + "\"";
    const std::size_t name = text.find(nameTag);
    require(name != std::string::npos, std::string(stageName) + " is in the manifest");
    const std::size_t fingerprint = text.find("\"fingerprint\":\"", name);
    require(fingerprint != std::string::npos, std::string(stageName) + " has a fingerprint");
    const std::size_t value = fingerprint + std::string("\"fingerprint\":\"").size();
    const std::size_t end = text.find('"', value);
    require(end != std::string::npos, "the fingerprint is closed");
    const std::string recorded = text.substr(value, end - value);
    const std::size_t at = recorded.find(token);
    require(at != std::string::npos,
            std::string("the recorded ") + stageName + " fingerprint binds '" + token +
                "'; got: " + recorded);
    text.erase(value + at, std::string(token).size());
    writeFile(run / "manifest.json", text);
}

[[nodiscard]] std::vector<std::string> withReplacedFlagValue(std::vector<std::string> args,
                                                            const char* flag,
                                                            const std::string& value)
{
    for (std::size_t index = 0; index + 1 < args.size(); ++index) {
        if (args[index] == flag) {
            args[index + 1] = value;
            return args;
        }
    }
    throw std::runtime_error(std::string("flag not present: ") + flag);
}

[[nodiscard]] std::vector<std::string> withoutFlag(std::vector<std::string> args,
                                                   const char* flag)
{
    for (std::size_t index = 0; index < args.size(); ++index) {
        if (args[index] == flag) {
            args.erase(args.begin() + static_cast<std::ptrdiff_t>(index));
            return args;
        }
    }
    throw std::runtime_error(std::string("flag not present: ") + flag);
}

void testPathOnlyCopyResume(const fs::path& executable, const fs::path& scratch,
                            const Capture& capture)
{
    const fs::path sourceRun = scratch / "run-source";
    const CliResult source =
        reconstruct(executable, capture, sourceRun, 8, 0.2, false, scratch / "source.log");
    require(source.exitCode == 0 && boolean(&source.json, "ok"), "the source run succeeds");
    require(integer(member(&source.json, "totals"), "ran") == 12,
            "the source run executes all 12 stages");

    const CliResult same =
        reconstruct(executable, capture, sourceRun, 8, 0.2, true, scratch / "same.log");
    require(same.exitCode == 0 && boolean(&same.json, "ok"), "the same-path resume succeeds");
    require(integer(member(&same.json, "totals"), "ran") == 0 &&
                integer(member(&same.json, "totals"), "skipped") == 12,
            "the same-path resume skips every stage");

    const fs::path copiedRoot = scratch / "copied-input";
    copyTree(capture.model, copiedRoot / "model");
    copyTree(capture.images, copiedRoot / "images");
    const fs::path copiedRun = scratch / "run-copied";
    copyTree(sourceRun, copiedRun);
    Capture copied = capture;
    copied.model = copiedRoot / "model";
    copied.images = copiedRoot / "images";

    const std::string depthBefore = output(copiedRun, "depth/1.depth");
    const std::string fieldBefore = output(copiedRun, "field.tsdf");
    const std::string meshBefore = output(copiedRun, "mesh.ply");
    const CliResult relocated =
        reconstruct(executable, copied, copiedRun, 8, 0.2, true, scratch / "relocated.log");
    require(relocated.exitCode == 0 && boolean(&relocated.json, "ok"),
            "the copied/relocated run succeeds");
    require(integer(member(&relocated.json, "totals"), "ran") == 0 &&
                integer(member(&relocated.json, "totals"), "skipped") == 12,
            "a byte-identical copied run reuses every depth and geometry stage");
    require(output(copiedRun, "depth/1.depth") == depthBefore &&
                output(copiedRun, "field.tsdf") == fieldBefore &&
                output(copiedRun, "mesh.ply") == meshBefore,
            "a copied resume leaves the verified artifacts byte-identical");
    const JsonValue* configuration = member(&relocated.json, "configuration");
    require(text(configuration, "identity") == "content",
            "the copied run uses content identity");
    JsonValue provenance;
    require(arcmesh::app::readJsonFile(copiedRun / "run-provenance.json", provenance),
            "the copied run records provenance");
    require(text(&provenance, "model") == copied.model.generic_string(),
            "provenance records the copied model path");
    require(text(&provenance, "content_digest") == text(configuration, "content_digest"),
            "provenance records the content digest used by the stages");
    std::cout << "  path-only copy: 12/12 stages reused; original bytes unchanged\n";
}

void testTamperedStageArtifact(const fs::path& executable, const fs::path& scratch,
                               const Capture& capture)
{
    const fs::path sourceRun = scratch / "run-source";
    const fs::path copiedRun = scratch / "run-tampered-stage";
    copyTree(sourceRun, copiedRun);
    writeFile(copiedRun / "depth/1.depth", "tampered");

    const CliResult resumed =
        reconstruct(executable, capture, copiedRun, 8, 0.2, true, scratch / "tampered-stage.log");
    require(resumed.exitCode == 0 && boolean(&resumed.json, "ok"),
            "a run with one tampered artifact can repair itself");
    const JsonValue* depths = stage(resumed.json, "depth-1");
    require(depths != nullptr && text(depths, "status") == "succeeded",
            "the tampered depth stage reruns");
    require(text(depths, "detail").find("changed since") != std::string::npos,
            "the record names the changed artifact");
    require(text(stage(resumed.json, "depth-2"), "status") == "skipped",
            "an intact sibling depth stage is still skipped");
    require(text(stage(resumed.json, "fuse"), "status") == "succeeded",
            "the downstream fuse stage reruns");
    std::cout << "  tampered stage artifact: one depth reran, siblings skipped\n";
}

void testChangedInputAndModel(const fs::path& executable, const fs::path& scratch,
                              const Capture& capture)
{
    const fs::path sourceRun = scratch / "run-source";

    const fs::path imageInput = scratch / "changed-image-input";
    copyTree(capture.model, imageInput / "model");
    copyTree(capture.images, imageInput / "images");
    copyFile(imageInput / "images/view-002.png", imageInput / "images/view-001.png");
    const fs::path imageRun = scratch / "run-changed-image";
    copyTree(sourceRun, imageRun);
    Capture changed = capture;
    changed.model = imageInput / "model";
    changed.images = imageInput / "images";
    const CliResult image =
        reconstruct(executable, changed, imageRun, 8, 0.2, true, scratch / "changed-image.log");
    require(image.exitCode == 0 && boolean(&image.json, "ok"), "a changed image run succeeds");
    require(integer(member(&image.json, "totals"), "ran") == 12,
            "changed image bytes invalidate every stage");
    require(text(member(&image.json, "configuration"), "identity") == "content",
            "a changed image keeps content identity");

    const fs::path modelInput = scratch / "changed-model-input";
    copyTree(capture.model, modelInput / "model");
    copyTree(capture.images, modelInput / "images");
    const fs::path cameras = modelInput / "model/cameras.txt";
    std::string cameraText = readFile(cameras);
    bool changedFocal = false;
    {
        std::istringstream lines(cameraText);
        std::ostringstream updated;
        std::string line;
        while (std::getline(lines, line)) {
            if (!line.empty() && line.front() != '#') {
                std::istringstream parts(line);
                std::vector<std::string> fields;
                std::string field;
                while (parts >> field) {
                    fields.push_back(field);
                }
                require(fields.size() >= 5, "the synthetic camera line has a focal");
                fields[4] = std::to_string(std::stod(fields[4]) + 1.0);
                line.clear();
                for (std::size_t index = 0; index < fields.size(); ++index) {
                    if (index != 0) {
                        line += ' ';
                    }
                    line += fields[index];
                }
                changedFocal = true;
            }
            updated << line << '\n';
        }
        cameraText = updated.str();
    }
    require(changedFocal, "the synthetic camera file has a focal");
    writeFile(cameras, cameraText);
    const fs::path modelRun = scratch / "run-changed-model";
    copyTree(sourceRun, modelRun);
    Capture modelChanged = capture;
    modelChanged.model = modelInput / "model";
    modelChanged.images = modelInput / "images";
    const CliResult model =
        reconstruct(executable, modelChanged, modelRun, 8, 0.2, true, scratch / "changed-model.log");
    require(model.exitCode == 0 && boolean(&model.json, "ok"), "a changed model run succeeds");
    require(integer(member(&model.json, "totals"), "ran") == 12,
            "changed model bytes invalidate every stage");

    const fs::path brokenInput = scratch / "broken-model-input";
    copyTree(capture.model, brokenInput / "model");
    copyTree(capture.images, brokenInput / "images");
    std::error_code error;
    fs::rename(brokenInput / "model/cameras.txt", brokenInput / "model/cameras.txt.bak", error);
    require(!error, "the broken model fixture can be staged");
    const fs::path brokenRun = scratch / "run-broken-model";
    copyTree(sourceRun, brokenRun);
    const std::string depthBefore = output(brokenRun, "depth/1.depth");
    Capture broken = capture;
    broken.model = brokenInput / "model";
    broken.images = brokenInput / "images";
    const CliResult failed =
        runCliRaw(executable, reconstructArgs(broken, brokenRun, 8, 0.2, true),
                  scratch / "broken-model.log");
    require(failed.exitCode != 0, "a missing model file fails closed");
    require(failed.log.find("cameras.txt") != std::string::npos,
            "the failure names the missing model file");
    require(output(brokenRun, "depth/1.depth") == depthBefore,
            "a preflight failure does not touch the prior run artifacts");
    std::cout << "  changed image/model: all stages rerun; broken model fails closed\n";
}

void testChangedFlagsAndSeededDevice(const fs::path& executable, const fs::path& scratch,
                                     const Capture& capture)
{
    const fs::path sourceRun = scratch / "run-source";

    const fs::path voxelRun = scratch / "run-changed-voxel";
    copyTree(sourceRun, voxelRun);
    const CliResult voxel =
        reconstruct(executable, capture, voxelRun, 8, 0.25, true, scratch / "changed-voxel.log");
    require(voxel.exitCode == 0 && boolean(&voxel.json, "ok"), "a changed voxel run succeeds");
    require(integer(member(&voxel.json, "totals"), "ran") == 3 &&
                integer(member(&voxel.json, "totals"), "skipped") == 9,
            "a changed voxel reruns only fuse/extract/audit");
    require(text(stage(voxel.json, "depth-1"), "status") == "skipped",
            "a changed voxel keeps the depth stages");

    const fs::path planesRun = scratch / "run-changed-planes";
    copyTree(sourceRun, planesRun);
    const CliResult planes =
        reconstruct(executable, capture, planesRun, 7, 0.2, true, scratch / "changed-planes.log");
    require(planes.exitCode == 0 && boolean(&planes.json, "ok"), "a changed planes run succeeds");
    require(integer(member(&planes.json, "totals"), "ran") == 12,
            "a changed sweep setting invalidates every stage");

    const fs::path deviceRun = scratch / "run-seeded-device";
    copyTree(sourceRun, deviceRun);
    seedDeviceTag(deviceRun);
    const CliResult device =
        reconstruct(executable, capture, deviceRun, 8, 0.2, true, scratch / "seeded-device.log");
    require(device.exitCode == 0 && boolean(&device.json, "ok"),
            "a CPU run seeded with a GPU-recorded depth stage succeeds");
    require(text(stage(device.json, "depth-1"), "status") == "succeeded",
            "a backend identity change reruns the affected depth stage");
    require(text(stage(device.json, "depth-2"), "status") == "skipped",
            "an unaffected depth stage stays skipped");
    require(text(stage(device.json, "fuse"), "status") == "succeeded",
            "the downstream fuse stage reruns");
    std::cout << "  changed flags: voxel 3/12, planes 12/12; seeded device depth reran\n";
}

void testLegacyPathDigestRelocation(const fs::path& executable, const fs::path& scratch,
                                    const Capture& capture)
{
    const fs::path sourceRun = scratch / "run-source";
    JsonValue sourceModel;
    require(arcmesh::app::readJsonFile(sourceRun / "model.json", sourceModel),
            "the source run has model.json");
    const std::string sourceModelPath = text(&sourceModel, "model");
    const std::string sourceImagesPath = text(&sourceModel, "images");
    const std::string legacyDigest =
        legacyDigestFromModel(sourceModel, sourceModelPath, sourceImagesPath);
    const std::string contentDigest = text(&sourceModel, "content_digest");
    require(contentDigest.size() == 64 && legacyDigest.size() == 16,
            "the synthetic legacy fixture has both identities");

    const fs::path run = scratch / "run-legacy-path";
    copyTree(sourceRun, run);
    std::string manifest = manifestWithoutHashes(run);
    replaceAll(manifest, contentDigest, legacyDigest);
    writeFile(run / "manifest.json", manifest);
    {
        std::ostringstream legacyModel;
        legacyModel << "{\"schema_version\":1,\"stage\":\"load-model\",\"model\":"
                    << jsonQuote(sourceModelPath) << ",\"images\":"
                    << jsonQuote(sourceImagesPath) << ",\"digest\":"
                    << jsonQuote(legacyDigest) << ",\"views\":[";
        const JsonValue* views = member(&sourceModel, "views");
        for (std::size_t index = 0; index < views->items.size(); ++index) {
            const JsonValue& view = views->items[index];
            if (index != 0) {
                legacyModel << ',';
            }
            legacyModel << "{\"id\":" << integer(&view, "id") << ",\"name\":"
                        << jsonQuote(text(&view, "name")) << ",\"sha256\":"
                        << jsonQuote(text(&view, "sha256")) << '}';
        }
        legacyModel << "]}";
        writeFile(run / "model.json", legacyModel.str());
    }

    const fs::path movedInputs = scratch / "legacy-relocated-input";
    copyTree(capture.model, movedInputs / "model");
    copyTree(capture.images, movedInputs / "images");
    Capture moved = capture;
    moved.model = movedInputs / "model";
    moved.images = movedInputs / "images";
    const std::string depthBefore = output(run, "depth/1.depth");
    const std::string fieldBefore = output(run, "field.tsdf");
    const std::string meshBefore = output(run, "mesh.ply");
    const CliResult resumed =
        reconstruct(executable, moved, run, 8, 0.2, true, scratch / "legacy-path.log");
    require(resumed.exitCode == 0 && boolean(&resumed.json, "ok"),
            "a copied pre-content run resumes after relocation");
    require(integer(member(&resumed.json, "totals"), "ran") == 12 &&
                integer(member(&resumed.json, "totals"), "skipped") == 0,
            "a schema-1 run copied to a new run root recomputes every stage");
    const JsonValue* configuration = member(&resumed.json, "configuration");
    require(text(configuration, "identity") == "legacy" &&
                text(configuration, "model_digest") == legacyDigest &&
                text(configuration, "content_digest") == contentDigest,
            "the legacy recomputation keeps the verified path digest and records content identity");
    require(output(run, "depth/1.depth") == depthBefore &&
                output(run, "field.tsdf") == fieldBefore &&
                output(run, "mesh.ply") == meshBefore,
            "recomputation with unchanged inputs reproduces byte-identical artifacts");
    const std::string upgraded = readFile(run / "manifest.json");
    require(upgraded.find("\"schema_version\":2") != std::string::npos &&
                upgraded.find("\"artifact_sha256\"") != std::string::npos &&
                upgraded.find("\"artifact_hash_origin\":\"producer\"") != std::string::npos,
            "the recomputed manifest records producer-verified artifact hashes");
    require(text(stage(resumed.json, "load-model"), "detail").find("moved") !=
                std::string::npos,
            "the cross-path legacy reason is recorded");
    std::cout << "  legacy path digest: relocated copy recomputed 12/12; no existence-only "
                 "reuse\n";
}

void testLegacyManifestAndAdopt(const fs::path& executable, const fs::path& scratch,
                                const Capture& capture)
{
    const fs::path sourceRun = scratch / "run-source";
    const fs::path legacyRun = scratch / "run-legacy-manifest";
    copyTree(sourceRun, legacyRun);
    std::string legacyManifest = manifestWithoutHashes(legacyRun);
    replaceAll(legacyManifest, sourceRun.generic_string(), legacyRun.generic_string());
    writeFile(legacyRun / "manifest.json", legacyManifest);
    const CliResult legacy =
        reconstruct(executable, capture, legacyRun, 8, 0.2, true, scratch / "legacy-manifest.log");
    require(legacy.exitCode == 0 && boolean(&legacy.json, "ok"),
            "a schema-1 manifest resumes");
    require(integer(member(&legacy.json, "totals"), "ran") == 0 &&
                integer(member(&legacy.json, "totals"), "skipped") == 12,
            "a same-path schema-1 manifest with intact artifacts skips every stage");
    const std::string upgraded = readFile(legacyRun / "manifest.json");
    require(upgraded.find("\"schema_version\":2") != std::string::npos &&
                upgraded.find("\"artifact_sha256\"") != std::string::npos &&
                upgraded.find("\"artifact_hash_origin\":\"legacy-existence\"") !=
                    std::string::npos,
            "the same-path legacy resume marks its hashes existence-only");

    const fs::path baseline = scratch / "baseline.json";
    const CliResult frozen =
        runCli(executable,
               [&] {
                   std::vector<std::string> args = reconstructArgs(capture, sourceRun, 8, 0.2, true);
                   args.insert(args.end(), {"--freeze", baseline.string()});
                   return args;
               }(),
               scratch / "freeze.log");
    require(frozen.exitCode == 0 && boolean(&frozen.json, "ok"), "freezing a baseline succeeds");

    const fs::path adoptInput = scratch / "adopt-input";
    copyTree(capture.model, adoptInput / "model");
    copyTree(capture.images, adoptInput / "images");
    const CliResult adopted =
        runCli(executable,
               {"reconstruct", "--model", (adoptInput / "model").string(), "--images",
                (adoptInput / "images").string(), "--run", (scratch / "run-adopt").string(),
                "--adopt-geometry", sourceRun.string(), "--adopt-baseline", baseline.string(),
                "--texels-per-unit", "200", "--atlas", "64", "--gutter", "2", "--device", "cpu",
                "--json"},
               scratch / "adopt.log");
    require(adopted.exitCode == 0 && boolean(&adopted.json, "ok"),
            "adopting a content baseline after relocation succeeds");
    require(text(stage(adopted.json, "adopt-geometry"), "status") == "succeeded",
            "the adopt-geometry stage runs");
    JsonValue geometrySource;
    require(arcmesh::app::readJsonFile(scratch / "run-adopt/geometry_source.json", geometrySource),
            "the adopt run records geometry_source.json");
    require(text(&geometrySource, "content_digest").size() == 64,
            "the adopted geometry records the content digest");
    std::cout << "  legacy manifest upgraded; content baseline adopted after relocation\n";
}

// A run directory recorded by a build whose sweep scorer semantics predate
// the warped fronto-parallel revision must not be trusted by this binary:
// depth-1 reruns (its sibling stays skipped) and fuse follows. The same
// applies to the fuse census-budget binding.
void testStaleSweepAndFuseFingerprints(const fs::path& executable, const fs::path& scratch,
                                       const Capture& capture)
{
    const fs::path sourceRun = scratch / "run-source";

    const fs::path sweepRun = scratch / "run-stale-sweep";
    copyTree(sourceRun, sweepRun);
    stripFingerprintToken(sweepRun, "depth-1", ";scorer=warped-fronto-v2");
    const CliResult sweep =
        reconstruct(executable, capture, sweepRun, 8, 0.2, true, scratch / "stale-sweep.log");
    require(sweep.exitCode == 0 && boolean(&sweep.json, "ok"),
            "resuming a pre-revision sweep record succeeds by rerunning it");
    require(text(stage(sweep.json, "depth-1"), "status") == "succeeded",
            "a depth stage recorded without the scorer revision reruns");
    require(text(stage(sweep.json, "depth-2"), "status") == "skipped",
            "an unaffected sibling depth stage stays skipped");
    require(text(stage(sweep.json, "fuse"), "status") == "succeeded",
            "fuse follows the rerun depth stage");

    const fs::path fuseRun = scratch / "run-stale-fuse";
    copyTree(sweepRun, fuseRun);
    stripFingerprintToken(fuseRun, "fuse", ";census-budget=");
    const CliResult fuse =
        reconstruct(executable, capture, fuseRun, 8, 0.2, true, scratch / "stale-fuse.log");
    require(fuse.exitCode == 0 && boolean(&fuse.json, "ok"),
            "resuming a pre-revision fuse record succeeds by rerunning it");
    require(text(stage(fuse.json, "depth-1"), "status") == "skipped",
            "the depth stages are not disturbed by a fuse-only revision");
    require(text(stage(fuse.json, "fuse"), "status") == "succeeded",
            "a fuse stage recorded without the census-budget binding reruns");
    require(text(stage(fuse.json, "extract"), "status") == "succeeded",
            "extract follows the rerun fuse stage");
    std::cout << "  stale sweep/fuse fingerprints: affected stages reran\n";
}

// The atlas overlap-elimination and bake evaluator revisions changed the
// atlas layout and the texture metrics with no fingerprint change. A
// recorded atlas (or bake) without those tokens must rerun exactly that
// stage and its dependants on a full (textured) run.
void testStaleAtlasAndBakeFingerprints(const fs::path& executable, const fs::path& scratch,
                                       const Capture& capture)
{
    const fs::path fullRun = scratch / "run-full-stale";
    std::vector<std::string> fullArgs =
        withoutFlag(reconstructArgs(capture, fullRun, 8, 0.2, false), "--geometry-only");
    fullArgs.insert(fullArgs.end(), {"--atlas", "64", "--gutter", "2", "--texels-per-unit", "100"});
    const CliResult full = runCli(executable, fullArgs, scratch / "full-stale-source.log");
    require(full.exitCode == 0 && boolean(&full.json, "ok"),
            "the full source run succeeds: " + full.log.substr(0, 400));
    require(integer(member(&full.json, "totals"), "ran") == 15,
            "the full source run executes all 15 stages");

    const fs::path atlasRun = scratch / "run-stale-atlas";
    copyTree(fullRun, atlasRun);
    stripFingerprintToken(atlasRun, "atlas", ";overlap=positive-area-rejected-v1");
    std::vector<std::string> atlasArgs =
        withoutFlag(reconstructArgs(capture, atlasRun, 8, 0.2, true), "--geometry-only");
    atlasArgs.insert(atlasArgs.end(),
                     {"--atlas", "64", "--gutter", "2", "--texels-per-unit", "100"});
    const CliResult atlas = runCli(executable, atlasArgs, scratch / "stale-atlas.log");
    require(atlas.exitCode == 0 && boolean(&atlas.json, "ok"),
            "resuming a pre-revision atlas record succeeds by rerunning it");
    require(text(stage(atlas.json, "depth-1"), "status") == "skipped" &&
                text(stage(atlas.json, "fuse"), "status") == "skipped" &&
                text(stage(atlas.json, "extract"), "status") == "skipped",
            "geometry stages are not disturbed by an atlas-only revision");
    require(text(stage(atlas.json, "atlas"), "status") == "succeeded" &&
                text(stage(atlas.json, "bake"), "status") == "succeeded" &&
                text(stage(atlas.json, "export"), "status") == "succeeded",
            "atlas, bake and export rerun after an atlas revision change");

    const fs::path bakeRun = scratch / "run-stale-bake";
    copyTree(atlasRun, bakeRun);
    stripFingerprintToken(bakeRun, "bake", ";evaluator=zero-blend-geometric-v1");
    std::vector<std::string> bakeArgs =
        withoutFlag(reconstructArgs(capture, bakeRun, 8, 0.2, true), "--geometry-only");
    bakeArgs.insert(bakeArgs.end(),
                    {"--atlas", "64", "--gutter", "2", "--texels-per-unit", "100"});
    const CliResult bake = runCli(executable, bakeArgs, scratch / "stale-bake.log");
    require(bake.exitCode == 0 && boolean(&bake.json, "ok"),
            "resuming a pre-revision bake record succeeds by rerunning it");
    require(text(stage(bake.json, "atlas"), "status") == "skipped",
            "the atlas stage is not disturbed by a bake-only revision");
    require(text(stage(bake.json, "bake"), "status") == "succeeded" &&
                text(stage(bake.json, "export"), "status") == "succeeded",
            "bake and export rerun after a bake revision change");
    std::cout << "  stale atlas/bake fingerprints: affected stages reran\n";
}

// The consistency vote tolerance is twice the voxel plan, so changing
// --voxel changes what the consistency stage computes. Its fingerprint
// must bind the voxel value; otherwise a resume keeps depths filtered
// under the old tolerance while fuse integrates them at the new size.
void testConsistencyVoxelChangeReruns(const fs::path& executable, const fs::path& scratch,
                                      const Capture& capture)
{
    const fs::path run = scratch / "run-consistency-voxel";
    std::vector<std::string> args = reconstructArgs(capture, run, 8, 0.2, false);
    args.insert(args.end(), {"--consistency", "1"});
    const CliResult source = runCli(executable, args, scratch / "consistency-source.log");
    require(source.exitCode == 0 && boolean(&source.json, "ok"),
            "the consistency source run succeeds: " + source.log.substr(0, 400));

    std::vector<std::string> changed =
        withReplacedFlagValue(args, "--voxel", "0.3");
    // The source invocation had no --resume; the changed one resumes.
    changed.insert(changed.end(), "--resume");
    const CliResult resumed = runCli(executable, changed, scratch / "consistency-voxel.log");
    require(resumed.exitCode == 0 && boolean(&resumed.json, "ok"),
            "the voxel-changed consistency resume succeeds");
    require(text(stage(resumed.json, "depth-1"), "status") == "skipped",
            "depth stages do not read the voxel size and stay skipped");
    require(text(stage(resumed.json, "consistency"), "status") == "succeeded",
            "the consistency stage reruns when --voxel changes its tolerance");
    require(text(stage(resumed.json, "fuse"), "status") == "succeeded",
            "fuse follows the rerun consistency stage");
    std::cout << "  consistency + voxel change: consistency stage reran\n";
}

// --voxel-scale multiplies the derived two-pixel voxel size. Its token is
// bound into consistency/fuse/extract fingerprints so a resume recomputes the
// field and mesh at the new voxel size while depth and refine stages stay
// reusable. Invalid scales are refused with a named message.
void testVoxelScaleResume(const fs::path& executable, const fs::path& scratch,
                          const Capture& capture)
{
    const fs::path run = scratch / "run-voxel-scale";
    std::vector<std::string> args = reconstructArgs(capture, run, 8, 0.0, false);
    // Drop the explicit --voxel 0 pair so the derived size (and its scale) is used.
    for (std::size_t index = 0; index + 1 < args.size(); ++index) {
        if (args[index] == "--voxel") {
            args.erase(args.begin() + static_cast<std::ptrdiff_t>(index),
                       args.begin() + static_cast<std::ptrdiff_t>(index + 2));
            break;
        }
    }
    args.insert(args.end(), {"--voxel-scale", "1.75", "--consistency", "1"});
    const CliResult source = runCli(executable, args, scratch / "voxel-scale-source.log");
    require(source.exitCode == 0 && boolean(&source.json, "ok"),
            "the voxel-scale source run succeeds: " + source.log.substr(0, 400));
    JsonValue voxelJson;
    require(arcmesh::app::readJsonFile(run / "voxel.json", voxelJson),
            "the voxel-scale run publishes voxel.json");
    const double derived = arcmesh::app::jsonNumber(member(&voxelJson, "derived"));
    const double used = arcmesh::app::jsonNumber(member(&voxelJson, "used"));
    const double scale = arcmesh::app::jsonNumber(member(&voxelJson, "derived_scale"));
    require(derived > 0.0 && std::abs(used - derived) <= 1e-9 * used &&
                std::abs(scale - 1.75) <= 1e-12,
            "voxel.json records derived_scale 1.75 and used = derived");

    std::vector<std::string> changed =
        withReplacedFlagValue(args, "--voxel-scale", "1.5");
    changed.push_back("--resume");
    const CliResult resumed = runCli(executable, changed, scratch / "voxel-scale-resume.log");
    require(resumed.exitCode == 0 && boolean(&resumed.json, "ok"),
            "the voxel-scale resume succeeds: " + resumed.log.substr(0, 400));
    require(text(stage(resumed.json, "depth-1"), "status") == "skipped",
            "voxel-scale keeps depth stages reusable");
    require(text(stage(resumed.json, "consistency"), "status") == "succeeded" &&
                text(stage(resumed.json, "fuse"), "status") == "succeeded" &&
                text(stage(resumed.json, "extract"), "status") == "succeeded",
            "voxel-scale reruns consistency, fuse and extract");
    JsonValue voxelAfter;
    require(arcmesh::app::readJsonFile(run / "voxel.json", voxelAfter),
            "the resumed run publishes voxel.json");
    const double usedAfter = arcmesh::app::jsonNumber(member(&voxelAfter, "used"));
    const double scaleAfter = arcmesh::app::jsonNumber(member(&voxelAfter, "derived_scale"));
    require(std::abs(scaleAfter - 1.5) <= 1e-12 &&
                std::abs(usedAfter * 1.75 - used * 1.5) <= 1e-9 * usedAfter * 1.75,
            "the resumed voxel.json records the new voxel scale and scales the used size");

    const CliResult refused = runCliRaw(
        executable,
        {"reconstruct", "--model", capture.model.string(), "--images", capture.images.string(),
         "--run", (scratch / "run-voxel-scale-bad").string(), "--voxel-scale", "0.1",
         "--geometry-only", "--json"},
        scratch / "voxel-scale-bad.log");
    require(refused.exitCode != 0 && refused.log.find("voxel-scale") != std::string::npos,
            "an out-of-range --voxel-scale is refused by name");
    std::cout << "  voxel-scale: derived*scale, resume reruns consistency/fuse/extract, invalid refused\n";
}

// An image whose decoded dimensions disagree with its camera's declared
// dimensions describes pixels the intrinsics do not describe. Preflight
// must refuse (naming view, file and sizes) before any run artifact.
void testDimensionMismatchRefused(const fs::path& executable, const fs::path& scratch,
                                  const Capture& capture)
{
    // synth-capture's minimum width is 64 (the capture itself), so the
    // mismatched image is generated larger, at 128x128.
    const fs::path smallRoot = scratch / "small-capture";
    const CliResult created = runCli(
        executable,
        {"synth-capture", "--out", smallRoot.string(), "--shape", "sphere", "--views", "8",
         "--width", "128", "--height", "128", "--resolution", "32", "--block", "8",
         "--cells-per-unit", "8", "--texture", "hash", "--json"},
        scratch / "synth-small.log");
    require(created.exitCode == 0, "the small synth-capture failed: " + created.log.substr(0, 300));

    const fs::path input = scratch / "dimension-input";
    copyTree(capture.model, input / "model");
    copyTree(capture.images, input / "images");
    copyFile(smallRoot / "images/view-001.png", input / "images/view-001.png");
    Capture mismatched = capture;
    mismatched.model = input / "model";
    mismatched.images = input / "images";

    const fs::path run = scratch / "run-dimension-mismatch";
    const CliResult refused =
        runCliRaw(executable, reconstructArgs(mismatched, run, 8, 0.2, false),
                  scratch / "dimension-mismatch.log");
    require(refused.exitCode != 0, "a dimension-mismatched image must be refused");
    require(refused.log.find("view-001.png") != std::string::npos &&
                refused.log.find("64x64") != std::string::npos &&
                refused.log.find("128x128") != std::string::npos,
            "the refusal names the file and both sizes; got: " + refused.log.substr(0, 400));
    require(!fs::exists(run / "manifest.json"),
            "preflight refusal leaves no run manifest");
    std::cout << "  dimension mismatch: refused in preflight, no run published\n";
}

// A synth-capture model has no sparse points, so a reconstruct without
// --depth-min/--depth-max is an expected user refusal at the first depth
// stage. It must be reported as that stage's actionable failure, not as an
// exception that escaped the stage outcome contract.
void testMissingDepthRangeIsActionableStageFailure(const fs::path& executable,
                                                   const fs::path& scratch,
                                                   const Capture& capture)
{
    const CliResult result = runCli(
        executable,
        {"reconstruct", "--model", capture.model.string(), "--images", capture.images.string(),
         "--run", (scratch / "run-no-depth-range").string(), "--device", "cpu",
         "--geometry-only", "--json"},
        scratch / "no-depth-range.log");
    require(result.exitCode != 0, "missing depth range must fail the run");
    require(!boolean(&result.json, "ok"), "the run must report ok:false");
    require(text(&result.json, "failed_stage") == "depth-1",
            "the depth stage must own the refusal");
    require(text(&result.json, "failure_reason").find("No sparse point") != std::string::npos,
            "the failure reason must keep the sweep refusal");
    const std::string nextStep = text(&result.json, "next_step");
    require(nextStep.find("--depth-min/--depth-max") != std::string::npos &&
                nextStep.find("escaped") == std::string::npos &&
                nextStep.find("defect") == std::string::npos,
            "the next step must be actionable, not an escaped-exception defect note; got: " +
                nextStep);
    std::cout << "  missing depth range is an actionable depth-1 stage failure\n";
}

// The --refine2 round (seeded by round-1 output, facing check on) is a real
// stage-graph member with its own fingerprint binding: a fresh run succeeds
// and writes depth-refined2 artifacts, an identical resume skips every
// stage, and stripping the round-2 prior token from refine2-1's recorded
// fingerprint (simulating a pre-refine2 build's record) reruns exactly
// refine2-1 and its dependants, restoring byte-identical output.
void testRefine2FacingReuse(const fs::path& executable, const fs::path& scratch,
                            const Capture& capture)
{
    const fs::path run = scratch / "run-refine2";
    std::vector<std::string> args = reconstructArgs(capture, run, 8, 0.2, false);
    args.insert(args.end(), {"--refine", "2", "--refine2", "2", "--refine-facing"});
    const CliResult first = runCli(executable, args, scratch / "refine2-first.log");
    require(boolean(&first.json, "ok"), "the refine2 run must succeed: " + first.log.substr(0, 400));
    require(text(stage(first.json, "refine2-1"), "status") == "succeeded",
            "refine2-1 must run in a fresh refine2 run");
    require(fileExists(run / "depth-refined2" / "1.depth"),
            "refine2-1 must write its round-2 depth artifact");
    const std::string mesh = output(run, "mesh.ply");

    const CliResult second = runCli(executable, args, scratch / "refine2-second.log");
    require(boolean(&second.json, "ok"), "the identical refine2 resume must succeed");
    require(text(stage(second.json, "refine2-1"), "status") == "skipped",
            "an identical resume must skip refine2-1");
    require(text(stage(second.json, "refine-1"), "status") == "skipped",
            "an identical resume must skip refine-1");

    stripFingerprintToken(run, "refine2-1", ";prior=refine1-v1");
    const CliResult seeded = runCli(executable, args, scratch / "refine2-seeded.log");
    require(boolean(&seeded.json, "ok"), "the seeded-refine2 resume must succeed");
    require(text(stage(seeded.json, "refine2-1"), "status") == "succeeded",
            "a stale refine2-1 fingerprint must rerun refine2-1");
    require(text(stage(seeded.json, "refine-1"), "status") == "skipped",
            "round 1 is unaffected by the round-2 token and stays skipped");
    require(output(run, "mesh.ply") == mesh,
            "the rerun must restore the byte-identical mesh");
    std::cout << "  refine2+facing: fresh run, identical skip, seeded-token rerun\n";
}

// The unqualified research extractor must neither replace the fan nor poison
// reuse of qualified records. Check actual connectivity, not just policy text.
void testProductionExtraction(const fs::path& executable, const fs::path& scratch,
                                 const Capture& capture)
{
    const fs::path run = scratch / "run-extract-topology";
    const CliResult first =
        reconstruct(executable, capture, run, 8, 0.2, false, scratch / "topology-first.log");
    require(boolean(&first.json, "ok"), "the topology run must succeed: " + first.log.substr(0, 400));
    require(text(stage(first.json, "extract"), "status") == "succeeded",
            "extract must run in a fresh topology run");
    const auto field = arcmesh::app::artifacts::readField(run / "field.tsdf");
    arcmesh::MarchingCubesOptions options;
    options.conflictLocalTriangulation = false;
    arcmesh::writePly(scratch / "fan.ply", arcmesh::extractSurface(field, options));
    options.conflictLocalTriangulation = true;
    arcmesh::writePly(scratch / "research.ply", arcmesh::extractSurface(field, options));
    const std::string mesh = output(run, "mesh.ply");
    require(output(scratch, "fan.ply") != output(scratch, "research.ply"),
            "fixture must distinguish fan and conflict-local extraction");
    require(mesh == output(scratch, "fan.ply"), "production must emit the qualified fan mesh");
    std::string manifest = readFile(run / "manifest.json");
    require(manifest.find("conflict-local") == std::string::npos &&
                text(member(&first.json, "configuration"), "config").find("extract_topology=") ==
                    std::string::npos,
            "production must preserve the qualified fingerprint and baseline configuration");
    const CliResult repeat =
        reconstruct(executable, capture, run, 8, 0.2, true, scratch / "topology-repeat.log");
    require(boolean(&repeat.json, "ok") && text(stage(repeat.json, "extract"), "status") == "skipped" &&
                text(stage(repeat.json, "audit"), "status") == "skipped",
            "a qualified record must reuse extract and audit");
    const auto start = manifest.find("\"fingerprint\":\"extract:");
    require(start != std::string::npos, "extract fingerprint present");
    const auto end = manifest.find('"', start + std::string("\"fingerprint\":\"").size());
    manifest.insert(end, ";topology=conflict-local-v1");
    writeFile(run / "manifest.json", manifest);
    const CliResult resumed =
        reconstruct(executable, capture, run, 8, 0.2, true, scratch / "topology-resume.log");
    require(boolean(&resumed.json, "ok"),
            "resuming a research record must succeed");
    require(text(stage(resumed.json, "depth-1"), "status") == "skipped" &&
                text(stage(resumed.json, "fuse"), "status") == "skipped",
            "a topology revision reruns extract without disturbing depth or fuse");
    require(text(stage(resumed.json, "extract"), "status") == "succeeded" &&
                text(stage(resumed.json, "audit"), "status") == "succeeded",
            "a stale extract fingerprint reruns extract and its audit dependant");
    require(output(run, "mesh.ply") == mesh,
            "the rerun restores the byte-identical extracted mesh");
    std::cout << "  qualified fan reused; research fingerprint reruns extract/audit\n";
}

} // namespace

int main(int argc, char* argv[])
{
    try {
        require(argc >= 2, "usage: reconstruct_reuse_tests <arcmesh executable>");
        const fs::path executable = fs::absolute(argv[1]);
        require(fileExists(executable), "the arcmesh executable does not exist");
        const fs::path scratch = fs::current_path() / "reconstruct_reuse_scratch";
        std::error_code error;
        fs::remove_all(scratch, error);
        fs::create_directories(scratch);
        const Capture capture = makeCapture(executable, scratch);
        testPathOnlyCopyResume(executable, scratch, capture);
        testTamperedStageArtifact(executable, scratch, capture);
        testChangedInputAndModel(executable, scratch, capture);
        testChangedFlagsAndSeededDevice(executable, scratch, capture);
        testStaleSweepAndFuseFingerprints(executable, scratch, capture);
        testStaleAtlasAndBakeFingerprints(executable, scratch, capture);
        testConsistencyVoxelChangeReruns(executable, scratch, capture);
        testVoxelScaleResume(executable, scratch, capture);
        testDimensionMismatchRefused(executable, scratch, capture);
        testLegacyPathDigestRelocation(executable, scratch, capture);
        testLegacyManifestAndAdopt(executable, scratch, capture);
        testMissingDepthRangeIsActionableStageFailure(executable, scratch, capture);
        testRefine2FacingReuse(executable, scratch, capture);
        testProductionExtraction(executable, scratch, capture);
        std::cout << "All reconstruct reuse tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Reconstruct reuse test failed: " << error.what() << '\n';
        return 1;
    }
}
