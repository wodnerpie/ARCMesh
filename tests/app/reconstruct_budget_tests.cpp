// Production-entry tests for bounded fusion and the failure/publication contract.
//
// These drive the shipped `arcmesh reconstruct` binary, not a reimplementation of
// its admission logic: a deterministic 33-view analytic capture (synth-capture),
// a cold over-budget run, the same run resumed under a valid budget, and a
// verified coarse run that is later refused at a finer voxel while its published
// field and mesh stay byte-identical. CPU only by construction.
//
// The budget is the production `--budget-memory-mib`; the refusal must happen in
// the fuse stage before `field.tsdf`/`voxel.json`/`mesh.ply` are written, and a
// resume must skip the cached depth stages and publish exactly once.

#include "app/json_read.h"

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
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
    // cmd.exe strips the first and last quote of a /c command, so a command
    // starting with a quoted executable needs one extra outer pair.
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
    // --json prints one document; earlier lines (if any) are diagnostics.
    std::istringstream lines(result.log);
    std::string line;
    std::string document;
    while (std::getline(lines, line)) {
        if (!line.empty() && line.front() == '{') {
            document = line;
        }
    }
    require(!document.empty(), "the CLI did not print a JSON result; log: " +
                                   result.log.substr(0, 600));
    JsonReader reader(document);
    require(reader.parse(result.json), "the CLI JSON result did not parse");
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
        const JsonValue* recordName = member(&item, "name");
        if (recordName != nullptr && recordName->kind == JsonValue::Kind::string &&
            recordName->text == name) {
            return &item;
        }
    }
    return nullptr;
}

[[nodiscard]] std::string text(const JsonValue* object, const char* name)
{
    const JsonValue* value = member(object, name);
    return value != nullptr && value->kind == JsonValue::Kind::string ? value->text : std::string();
}

[[nodiscard]] double numeric(const JsonValue* object, const char* name, double fallback = -1.0)
{
    const JsonValue* value = member(object, name);
    return value != nullptr && value->kind == JsonValue::Kind::number ? value->number : fallback;
}

[[nodiscard]] std::uint64_t integer(const JsonValue* object, const char* name,
                                    std::uint64_t fallback = 0)
{
    const double value = numeric(object, name, static_cast<double>(fallback));
    return value < 0.0 ? fallback : static_cast<std::uint64_t>(value);
}

[[nodiscard]] bool boolean(const JsonValue* object, const char* name, bool fallback = false)
{
    const JsonValue* value = member(object, name);
    return value != nullptr && value->kind == JsonValue::Kind::boolean ? value->boolean : fallback;
}

struct Capture {
    fs::path root;
    fs::path model;
    fs::path images;
    double depthMin = 0.0;
    double depthMax = 0.0;
};

[[nodiscard]] Capture makeCaptureViewCount(const fs::path& executable, const fs::path& scratch,
                                           const std::string& name, std::uint32_t views,
                                           std::uint32_t resolution)
{
    Capture capture;
    capture.root = scratch / name;
    capture.model = capture.root / "model";
    capture.images = capture.root / "images";
    const CliResult created = runCli(
        executable,
        {"synth-capture", "--out", capture.root.string(), "--shape", "sphere", "--views",
         std::to_string(views), "--width", "64", "--height", "64", "--resolution",
         std::to_string(resolution), "--block", "8", "--cells-per-unit", "8", "--texture",
         "hash", "--json"},
        scratch / (name + ".log"));
    require(created.exitCode == 0, "synth-capture failed; log: " + created.log.substr(0, 600));

    JsonValue truth;
    require(arcmesh::app::readJsonFile(capture.root / "truth.json", truth),
            "synth-capture did not write truth.json");
    const JsonValue* bounds = member(&truth, "declared_depth_bounds");
    capture.depthMin = numeric(bounds, "min");
    capture.depthMax = numeric(bounds, "max");
    require(capture.depthMin > 0.0 && capture.depthMax > capture.depthMin,
            "synth-capture did not declare usable depth bounds");
    return capture;
}

[[nodiscard]] Capture makeCapture(const fs::path& executable, const fs::path& scratch)
{
    return makeCaptureViewCount(executable, scratch, "fixture33", 33, 32);
}

// Synth-capture caps at 64 views. Duplicate the last pose/image to get the 65th
// view; preflight then sees a 65-view GPU request without needing a depth stage.
[[nodiscard]] Capture makeCapture65(const fs::path& executable, const fs::path& scratch)
{
    Capture capture = makeCaptureViewCount(executable, scratch, "fixture64", 64, 24);
    const fs::path sourceImage = capture.images / "view-064.png";
    const fs::path duplicateImage = capture.images / "view-065.png";
    std::error_code error;
    fs::copy_file(sourceImage, duplicateImage, fs::copy_options::overwrite_existing, error);
    require(!error, "could not duplicate the 64th synthetic image: " + error.message());

    const fs::path imagesPath = capture.model / "images.txt";
    const std::string text = readFile(imagesPath);
    std::istringstream lines(text);
    std::string line;
    std::string lastPose;
    while (std::getline(lines, line)) {
        if (line.rfind("64 ", 0) == 0) {
            lastPose = line;
        }
    }
    require(!lastPose.empty(), "the 64-view synthetic model has no image 64 pose");
    lastPose.replace(0, 2, "65");
    const std::string oldName = "view-064.png";
    const std::size_t nameAt = lastPose.find(oldName);
    require(nameAt != std::string::npos, "the 64th pose does not name view-064.png");
    lastPose.replace(nameAt, oldName.size(), "view-065.png");
    {
        std::ofstream out(imagesPath, std::ios::binary | std::ios::app);
        require(static_cast<bool>(out), "cannot append the 65th synthetic view");
        out << lastPose << "\n\n";
    }
    return capture;
}

[[nodiscard]] std::vector<std::string> reconstructArgs(const Capture& capture,
                                                       const fs::path& run,
                                                       std::uint64_t budgetMiB, double voxel,
                                                       const std::string& device)
{
    std::vector<std::string> args{
        "reconstruct", "--model", capture.model.string(), "--images", capture.images.string(),
        "--run", run.string(), "--planes", "16", "--patch", "1", "--min-support", "1",
        "--scale", "1", "--depth-min", number(capture.depthMin), "--depth-max",
        number(capture.depthMax), "--geometry-only", "--device", device,
        "--budget-memory-mib", std::to_string(budgetMiB), "--json"};
    if (voxel > 0.0) {
        args.insert(args.end(), {"--voxel", number(voxel)});
    }
    return args;
}

[[nodiscard]] CliResult reconstruct(const fs::path& executable, const Capture& capture,
                                    const fs::path& run, std::uint64_t budgetMiB, double voxel,
                                    const fs::path& logPath)
{
    return runCli(executable, reconstructArgs(capture, run, budgetMiB, voxel, "cpu"), logPath);
}

void testColdRefusalThenResume(const fs::path& executable, const Capture& capture,
                               const fs::path& scratch)
{
    const fs::path run = scratch / "run-refused";
    const std::uint64_t budgetMiB = 1;

    // Cold run: every stage has to run, and the fuse stage is the first one that
    // can see the field. Its admission must refuse before allocating/publishing.
    const CliResult refused =
        reconstruct(executable, capture, run, budgetMiB, 0.0, scratch / "refused.log");
    require(refused.exitCode != 0, "an over-budget cold run must fail");
    require(!boolean(&refused.json, "ok"), "the over-budget report must not say ok");
    require(boolean(&refused.json, "budget_exhausted"),
            "a stage-level refusal must mark the run as budget-exhausted");
    require(text(&refused.json, "failed_stage") == "fuse",
            "the over-budget run must name the fuse stage");
    const std::string reason = text(&refused.json, "failure_reason");
    require(reason.find("fusion budget refusal") != std::string::npos,
            "the failure reason must identify the fusion budget refusal");
    require(reason.find("exceeds the fusion working budget") != std::string::npos,
            "the failure reason must state that the fusion working budget was exceeded");

    const JsonValue* refusedFuse = stage(refused.json, "fuse");
    require(refusedFuse != nullptr, "the refused run has a fuse record");
    require(text(refusedFuse, "status") == "failed",
            "the fuse body must have run and refused; a prediction-only refusal would be "
            "'not_started'");
    require(!fileExists(run / "field.tsdf"), "a refused attempt must not publish field.tsdf");
    require(!fileExists(run / "voxel.json"), "a refused attempt must not publish voxel.json");
    require(!fileExists(run / "mesh.ply"), "a refused attempt must not publish mesh.ply");
    require(fileExists(run / "depth" / "1.depth"),
            "depth stages that fit are kept for the resume");
    JsonValue refusedManifest;
    require(arcmesh::app::readJsonFile(run / "manifest.json", refusedManifest),
            "the refused run must leave a readable manifest");
    const JsonValue* manifestFuse = stage(refusedManifest, "fuse");
    require(manifestFuse != nullptr && text(manifestFuse, "status") == "failed",
            "the on-disk manifest records the fuse refusal, not a success");

    // Resume under a valid budget: the 33 cached depth stages and load-model are
    // skipped, exactly fuse/extract/audit run, and the recorded peak fits.
    const std::uint64_t validMiB = 64;
    const CliResult resumed =
        reconstruct(executable, capture, run, validMiB, 0.0, scratch / "resumed.log");
    require(resumed.exitCode == 0, "the resumed bounded run must succeed");
    require(boolean(&resumed.json, "ok"), "the resumed bounded report must say ok");
    require(!boolean(&resumed.json, "budget_exhausted"),
            "a successful bounded resume must not claim the budget was exhausted");
    const JsonValue* totals = member(&resumed.json, "totals");
    require(integer(totals, "ran") == 3, "resume must run exactly fuse/extract/audit");
    require(integer(totals, "skipped") == 34, "resume must skip load-model and 33 depth stages");
    const JsonValue* fuse = stage(resumed.json, "fuse");
    require(fuse != nullptr, "the resumed run has a fuse record");
    require(text(fuse, "status") == "succeeded", "the resumed fuse must succeed");
    const std::uint64_t peak = integer(fuse, "peak_bytes");
    require(peak > 0, "the fuse record must carry the accounted host peak");
    require(peak <= validMiB * 1024ull * 1024ull,
            "the recorded fuse peak must fit the fusion working budget");
    require(text(fuse, "detail").find("33 views") != std::string::npos,
            "the fuse detail must record that all 33 views were fused");
    require(text(fuse, "detail").find("accounted host peak") != std::string::npos,
            "the fuse detail must record the accounted host peak");
    require(fileExists(run / "field.tsdf") && fileExists(run / "voxel.json") &&
                fileExists(run / "mesh.ply"),
            "the successful bounded resume publishes field, voxel record and mesh");
    std::cout << "  cold refusal: fuse failed before publication; resume ran 3, skipped 34, "
                 "peak "
              << peak << " B <= " << validMiB << " MiB\n";
}

void testEarlyGpuViewRefusal(const fs::path& executable, const fs::path& scratch)
{
    const Capture capture65 = makeCapture65(executable, scratch);
    const fs::path run = scratch / "run-65";
    const CliResult refused =
        runCliRaw(executable, reconstructArgs(capture65, run, 64, 0.0, "gpu"),
                  scratch / "run-65.log");
    require(refused.exitCode != 0, "a 65-view --device gpu run must fail");
    require(refused.log.find("at most 64 views") != std::string::npos &&
                refused.log.find("before any depth stage") != std::string::npos,
            "the 65-view refusal must name the GPU cap and the early preflight");
    require(!fileExists(run / "depth" / "1.depth"),
            "the 65-view refusal must happen before any depth stage");
    require(!fileExists(run / "manifest.json"),
            "the 65-view refusal must not claim a run or write a manifest");
    std::cout << "  early GPU cap: 65 views refused before depth/census; no run artifacts\n";
}

void testRefusalPreservesVerifiedPrior(const fs::path& executable, const Capture& capture,
                                       const fs::path& scratch)
{
    const fs::path run = scratch / "run-prior";
    const std::uint64_t validMiB = 64;
    const CliResult coarse =
        reconstruct(executable, capture, run, validMiB, 0.2, scratch / "prior-coarse.log");
    require(coarse.exitCode == 0, "the coarse prior run must succeed");
    const JsonValue* coarseFuse = stage(coarse.json, "fuse");
    require(coarseFuse != nullptr && text(coarseFuse, "status") == "succeeded",
            "the coarse prior fuse must succeed");
    const std::string fieldBefore = readFile(run / "field.tsdf");
    const std::string voxelBefore = readFile(run / "voxel.json");
    const std::string meshBefore = readFile(run / "mesh.ply");
    require(!fieldBefore.empty() && !voxelBefore.empty() && !meshBefore.empty(),
            "the prior run published field, voxel record and mesh");
    const std::uint64_t priorPeak = integer(coarseFuse, "peak_bytes");
    require(priorPeak > 0, "the prior fuse recorded a peak");

    // The finer requested voxel changes the fuse fingerprint. The new job's
    // budget is above the prior measured peak, so the runner lets the fuse body
    // start; the body's own admission then refuses the much larger field.
    const std::uint64_t refusedMiB = 4;
    require(priorPeak < refusedMiB * 1024ull * 1024ull,
            "the fixture needs the prior peak below the refusing budget to reach the body");
    const CliResult refused =
        reconstruct(executable, capture, run, refusedMiB, 0.05, scratch / "prior-refused.log");
    require(refused.exitCode != 0, "the finer over-budget run must fail");
    require(!boolean(&refused.json, "ok"), "the refused finer run must not say ok");
    require(boolean(&refused.json, "budget_exhausted"),
            "the finer refusal must mark the run as budget-exhausted");
    require(text(&refused.json, "failed_stage") == "fuse",
            "the refused finer run must name fusion");
    require(text(&refused.json, "failure_reason").find("fusion budget refusal") !=
                std::string::npos,
            "the finer run must be refused by fusion admission");
    const JsonValue* refusedFuse = stage(refused.json, "fuse");
    require(refusedFuse != nullptr && text(refusedFuse, "status") == "failed",
            "the finer run must reach the fuse body and refuse there");
    require(readFile(run / "field.tsdf") == fieldBefore,
            "a refused attempt must keep the prior field.tsdf byte-identical");
    require(readFile(run / "voxel.json") == voxelBefore,
            "a refused attempt must keep the prior voxel.json byte-identical");
    require(readFile(run / "mesh.ply") == meshBefore,
            "a refused attempt must keep the prior mesh.ply byte-identical");

    // Resume the finer job with a valid budget: the cached depth maps are reused,
    // fusion publishes the new field/mesh, and the old bytes are replaced only by
    // a successful publication.
    const CliResult resumed =
        reconstruct(executable, capture, run, validMiB, 0.05, scratch / "prior-resumed.log");
    require(resumed.exitCode == 0, "the finer resumed run must succeed");
    require(!boolean(&resumed.json, "budget_exhausted"),
            "a successful finer resume must not claim the budget was exhausted");
    const JsonValue* totals = member(&resumed.json, "totals");
    require(integer(totals, "ran") == 3, "the finer resume must run exactly three stages");
    require(integer(totals, "skipped") == 34, "the finer resume must reuse the cached depth maps");
    const JsonValue* fuse = stage(resumed.json, "fuse");
    require(fuse != nullptr && text(fuse, "status") == "succeeded",
            "the finer resumed fuse must succeed");
    require(integer(fuse, "peak_bytes") > priorPeak,
            "the finer field must record its larger accounted peak");
    require(readFile(run / "field.tsdf") != fieldBefore,
            "a successful resume publishes the new field");
    require(readFile(run / "mesh.ply") != meshBefore,
            "a successful resume publishes the new mesh");
    std::cout << "  prior preserved: " << priorPeak << " B coarse field survived a "
              << refusedMiB << " MiB refusal at voxel 0.05; resume published "
              << integer(fuse, "peak_bytes") << " B\n";
}

} // namespace

int main(int argc, char* argv[])
{
    try {
        require(argc >= 2, "usage: reconstruct_budget_tests <arcmesh executable>");
        const fs::path executable = fs::absolute(argv[1]);
        require(fileExists(executable), "the arcmesh executable does not exist");

        const fs::path scratch = fs::current_path() / "reconstruct_budget_scratch";
        std::error_code error;
        fs::remove_all(scratch, error);
        fs::create_directories(scratch);
        const Capture capture = makeCapture(executable, scratch);
        testColdRefusalThenResume(executable, capture, scratch);
        testRefusalPreservesVerifiedPrior(executable, capture, scratch);
        testEarlyGpuViewRefusal(executable, scratch);
        std::cout << "All reconstruct budget tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Reconstruct budget test failed: " << error.what() << '\n';
        return 1;
    }
}
