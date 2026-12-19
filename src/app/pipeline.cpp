#include "pipeline.h"

#include "image/decode.h"
#include "json_escape.h"
#include "json_read.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace arcmesh::app {

namespace {

constexpr std::string_view kManifestName = "manifest.json";
// A reader that does not know this number must not guess: an unknown schema is read as
// "nothing has been done yet", which re-runs work instead of trusting fields it may have
// misinterpreted. Schema 2 adds per-artifact SHA-256; schema 1 is read as a legacy
// manifest and upgraded after its first successful skip.
constexpr int kManifestSchema = 2;
constexpr int kLegacyManifestSchema = 1;

using Clock = std::chrono::steady_clock;

[[nodiscard]] double secondsSince(Clock::time_point start)
{
    return std::chrono::duration<double>(Clock::now() - start).count();
}

// Draft (instrumentation tranche, not built): explicit QPC reads for stage
// windows. steady_clock ticks are deliberately NOT reinterpreted (their
// epoch/scale are implementation-defined); QueryPerformanceCounter shares
// the sampler's scheduled_qpc clock on this host. Non-Windows: 0 =
// unavailable, serialized explicitly so absence is never silent.
#if defined(_WIN32)
[[nodiscard]] std::int64_t qpcNow() noexcept
{
    LARGE_INTEGER value{};
    QueryPerformanceCounter(&value);
    return static_cast<std::int64_t>(value.QuadPart);
}

[[nodiscard]] std::int64_t qpcFrequency() noexcept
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
[[nodiscard]] std::int64_t qpcNow() noexcept { return 0; }
[[nodiscard]] std::int64_t qpcFrequency() noexcept { return 0; }
#endif

// Bounded worker count for parallel stage groups: affinity-aware where the
// platform offers it, always capped by the caller (memory-bounded groups).
[[nodiscard]] std::size_t parallelWorkerCount(std::size_t cap)
{
    std::size_t available = 1;
#if defined(_WIN32)
    DWORD_PTR processMask = 0;
    DWORD_PTR systemMask = 0;
    if (::GetProcessAffinityMask(::GetCurrentProcess(), &processMask, &systemMask) &&
        processMask != 0) {
        std::size_t bits = 0;
        for (DWORD_PTR mask = processMask; mask != 0; mask &= (mask - 1)) {
            ++bits;
        }
        available = bits;
    } else {
        const unsigned hardware = std::thread::hardware_concurrency();
        available = hardware == 0 ? 1 : hardware;
    }
#else
    const unsigned hardware = std::thread::hardware_concurrency();
    available = hardware == 0 ? 1 : hardware;
#endif
    return std::max<std::size_t>(1, std::min(cap, available));
}

[[nodiscard]] StageStatus parseStatus(const std::string& text);

// Preflight (verifyExportPair in reconstruct.cpp) invalidates a recorded export pair
// non-destructively by writing export_invalidated.json naming the stage. A finished
// prior stage with such a marker must not be skipped: the recorded success cannot be
// verified, so the stage re-runs and replaces its output atomically.
[[nodiscard]] bool stageInvalidatedByMarker(const std::filesystem::path& runDirectory,
                                            const std::string& stageName)
{
    json_parse::JsonValue document;
    if (!readJsonFile(runDirectory / "export_invalidated.json", document)) {
        return false;
    }
    if (document.kind != json_parse::JsonValue::Kind::object) {
        return false;
    }
    return jsonText(document.member("stage")) == stageName;
}

} // namespace

std::string_view stageStatusName(StageStatus status)
{
    switch (status) {
    case StageStatus::pending:
        return "pending";
    case StageStatus::skipped:
        return "skipped";
    case StageStatus::succeeded:
        return "succeeded";
    case StageStatus::failed:
        return "failed";
    case StageStatus::notStarted:
        return "not_started";
    }
    return "pending";
}

namespace {

[[nodiscard]] StageStatus parseStatus(const std::string& text)
{
    if (text == "skipped") {
        return StageStatus::skipped;
    }
    if (text == "succeeded") {
        return StageStatus::succeeded;
    }
    if (text == "failed") {
        return StageStatus::failed;
    }
    if (text == "not_started") {
        return StageStatus::notStarted;
    }
    return StageStatus::pending;
}

// Only a stage that finished its work may be skipped. `failed` and `not_started` mean the
// stage has to run again, and `pending` means an earlier process died before recording it.
[[nodiscard]] bool isFinished(StageStatus status)
{
    return status == StageStatus::succeeded || status == StageStatus::skipped;
}

[[nodiscard]] std::string number(double value)
{
    std::ostringstream text;
    text << std::setprecision(4) << value;
    return text.str();
}

[[nodiscard]] std::string mib(std::uint64_t bytes)
{
    return number(static_cast<double>(bytes) / (1024.0 * 1024.0)) + " MiB";
}

} // namespace

// ---------------------------------------------------------------------------------------

namespace {

// ---------------------------------------------------------------------------------------
// Graph validation. The declaration order is the execution order, so a dependency that is
// declared later is either a cycle or a stage list that was not kept in topological order;
// both are refused before a stage runs, because a run that starts and then discovers the
// graph is wrong has already written artifacts nobody can attribute.
// ---------------------------------------------------------------------------------------

struct GraphCheck {
    bool ok = false;
    std::string reason;
    std::string nextStep;
    std::string culprit; // stage the report should name
};

[[nodiscard]] GraphCheck validateGraph(const std::vector<Stage>& stages)
{
    GraphCheck check;
    std::unordered_map<std::string, std::size_t> position;
    for (std::size_t index = 0; index < stages.size(); ++index) {
        const std::string& name = stages[index].name;
        if (name.empty()) {
            check.reason = "stage " + std::to_string(index) + " has no name";
            check.nextStep = "give every stage a unique, non-empty name";
            return check;
        }
        if (!position.emplace(name, index).second) {
            check.reason = "two stages are named '" + name + "'";
            check.culprit = name;
            check.nextStep = "name the stages uniquely: the manifest records work by name, so "
                             "duplicates cannot be told apart on resume";
            return check;
        }
    }
    for (std::size_t index = 0; index < stages.size(); ++index) {
        const std::string& name = stages[index].name;
        for (const std::string& dependency : stages[index].dependsOn) {
            const auto found = position.find(dependency);
            if (found == position.end()) {
                check.reason = "stage '" + name + "' depends on '" + dependency +
                               "', which is not declared";
                check.culprit = name;
                check.nextStep = "declare '" + dependency +
                                  "' in the stage list, or correct the dependency name";
                return check;
            }
            (void)found;
        }
    }

    // Depth-first search over the declared dependencies. `grey` frames are the current
    // path, so an edge back into them is exactly a cycle, and the path from that frame
    // spells the cycle out.
    enum class Colour : std::uint8_t { white, grey, black };
    struct Frame {
        std::size_t stage = 0;
        std::size_t dependency = 0;
    };
    std::vector<Colour> colour(stages.size(), Colour::white);
    std::vector<Frame> path;
    for (std::size_t root = 0; root < stages.size(); ++root) {
        if (colour[root] != Colour::white) {
            continue;
        }
        path.clear();
        colour[root] = Colour::grey;
        path.push_back({root, 0});
        while (!path.empty()) {
            Frame& frame = path.back();
            const auto& dependencies = stages[frame.stage].dependsOn;
            if (frame.dependency == dependencies.size()) {
                colour[frame.stage] = Colour::black;
                path.pop_back();
                continue;
            }
            const std::size_t child = position.at(dependencies[frame.dependency]);
            ++frame.dependency;
            if (colour[child] == Colour::black) {
                continue;
            }
            if (colour[child] == Colour::grey) {
                std::string cycle;
                bool inside = false;
                for (const Frame& entry : path) {
                    if (entry.stage == child) {
                        inside = true;
                    }
                    if (inside) {
                        cycle += stages[entry.stage].name + " -> ";
                    }
                }
                cycle += stages[child].name;
                check.reason = "the stage dependencies contain a cycle: " + cycle;
                check.culprit = stages[child].name;
                check.nextStep = "break the cycle: one of these stages has to stop depending "
                                 "on the one that follows it";
                return check;
            }
            colour[child] = Colour::grey;
            path.push_back({child, 0});
        }
    }

    for (std::size_t index = 0; index < stages.size(); ++index) {
        for (const std::string& dependency : stages[index].dependsOn) {
            const std::size_t dependencyIndex = position.at(dependency);
            if (dependencyIndex > index) {
                check.reason = "stage '" + stages[index].name + "' is declared before its "
                               "dependency '" + dependency + "'";
                check.culprit = stages[index].name;
                check.nextStep = "declare '" + dependency + "' before '" + stages[index].name +
                                 "': the declaration order is the execution order";
                return check;
            }
        }
    }
    check.ok = true;
    return check;
}

// ---------------------------------------------------------------------------------------
// Budget. The runner cannot know what a stage costs before it runs, so it uses the number
// a previous run of the same stage measured, and the caller's estimate only for a stage
// that has never run in this directory.
// ---------------------------------------------------------------------------------------

struct Prediction {
    double seconds = 0.0;
    std::uint64_t bytes = 0;
    bool secondsKnown = false;
    bool bytesKnown = false;
};

[[nodiscard]] Prediction predict(const Stage& stage,
                                 const std::map<std::string, StageRecord>& prior)
{
    Prediction prediction;
    const auto found = prior.find(stage.name);
    if (found != prior.end()) {
        if (found->second.seconds > 0.0) {
            prediction.seconds = found->second.seconds;
            prediction.secondsKnown = true;
        }
        if (found->second.peakBytes > 0) {
            prediction.bytes = found->second.peakBytes;
            prediction.bytesKnown = true;
        }
    }
    if (!prediction.secondsKnown && stage.estimatedSeconds > 0.0) {
        prediction.seconds = stage.estimatedSeconds;
        prediction.secondsKnown = true;
    }
    if (!prediction.bytesKnown && stage.estimatedBytes > 0) {
        prediction.bytes = stage.estimatedBytes;
        prediction.bytesKnown = true;
    }
    return prediction;
}

// ---------------------------------------------------------------------------------------
// Manifest I/O.
// ---------------------------------------------------------------------------------------

[[nodiscard]] std::string manifestDocument(const PipelineResult& result,
                                           const PipelineOptions& options)
{
    std::ostringstream out;
    // A recorded duration comes back as the next run's budget prediction, so it is written
    // with enough digits to be the same number, not a rounded one.
    // Exact round-trip for every double: a resumed run must reuse the measured
    // duration/peak, not a rounded copy that fails the "same number" contract.
    out << std::setprecision(std::numeric_limits<double>::max_digits10);
    out << "{\"schema_version\":" << kManifestSchema << ",\"generator\":\"arcmesh pipeline\"";
    out << ",\"run\":{\"directory\":";
    {
        // Anchor the record to an absolute path: a relative --run value would be
        // reinterpreted against whatever directory a later invocation uses, so a
        // whole-tree copy could masquerade as the original same-path run. The
        // directory exists by the time this is written.
        std::error_code absoluteError;
        const std::filesystem::path absoluteRun =
            std::filesystem::absolute(options.runDirectory, absoluteError);
        writeJsonText(out, absoluteError
                               ? options.runDirectory.generic_string()
                               : absoluteRun.lexically_normal().generic_string());
    }
    out << ",\"resume\":" << (options.resume ? "true" : "false") << ",\"budget_seconds\":";
    if (options.budgetSeconds.has_value()) {
        out << *options.budgetSeconds;
    } else {
        out << "null";
    }
    out << ",\"budget_bytes\":" << options.budgetBytes << ",\"seconds\":" << result.seconds
        << ",\"ok\":" << (result.ok ? "true" : "false")
        << ",\"budget_exhausted\":" << (result.budgetExhausted ? "true" : "false")
        << ",\"failed_stage\":";
    writeJsonText(out, result.failedStage);
    out << ",\"failure_reason\":";
    writeJsonText(out, result.failureReason);
    out << ",\"next_step\":";
    writeJsonText(out, result.nextStep);
    out << ",\"qpc_frequency_hz\":" << qpcFrequency() << '}';

    std::size_t succeeded = 0;
    std::size_t skipped = 0;
    std::size_t failed = 0;
    std::size_t notStarted = 0;
    std::size_t pending = 0;
    std::uint64_t peakBytes = 0;
    for (const StageRecord& record : result.records) {
        switch (record.status) {
        case StageStatus::succeeded:
            ++succeeded;
            break;
        case StageStatus::skipped:
            ++skipped;
            break;
        case StageStatus::failed:
            ++failed;
            break;
        case StageStatus::notStarted:
            ++notStarted;
            break;
        case StageStatus::pending:
            ++pending;
            break;
        }
        peakBytes = std::max(peakBytes, record.peakBytes);
    }
    out << ",\"totals\":{\"stages\":" << result.records.size() << ",\"succeeded\":" << succeeded
        << ",\"skipped\":" << skipped << ",\"failed\":" << failed
        << ",\"not_started\":" << notStarted << ",\"pending\":" << pending
        << ",\"peak_bytes\":" << peakBytes << '}';
    out << ",\"stages\":[";
    for (std::size_t index = 0; index < result.records.size(); ++index) {
        const StageRecord& record = result.records[index];
        if (index != 0) {
            out << ',';
        }
        out << "{\"name\":";
        writeJsonText(out, record.name);
        out << ",\"status\":";
        writeJsonText(out, stageStatusName(record.status));
        out << ",\"seconds\":" << record.seconds << ",\"peak_bytes\":" << record.peakBytes
            << ",\"fingerprint\":";
        writeJsonText(out, record.fingerprint);
        out << ",\"message\":";
        writeJsonText(out, record.message);
        out << ",\"next_step\":";
        writeJsonText(out, record.nextStep);
        out << ",\"detail\":";
        writeJsonText(out, record.detail);
        out << ",\"artifacts\":[";
        for (std::size_t artifact = 0; artifact < record.artifacts.size(); ++artifact) {
            if (artifact != 0) {
                out << ',';
            }
            writeJsonText(out, record.artifacts[artifact].generic_string());
        }
        out << "],\"artifact_sha256\":[";
        for (std::size_t artifact = 0; artifact < record.artifacts.size(); ++artifact) {
            if (artifact != 0) {
                out << ',';
            }
            const std::string hash = artifact < record.artifactSha256.size()
                                         ? record.artifactSha256[artifact]
                                         : std::string();
            writeJsonText(out, hash);
        }
        out << "],\"artifact_hash_origin\":";
        writeJsonText(out, record.artifactHashOrigin.empty()
                               ? std::string("unknown")
                               : record.artifactHashOrigin);
        out << ",\"parallel_group\":";
        writeJsonText(out, record.parallelGroup);
        out << ",\"group_wall_seconds\":" << record.groupWallSeconds
            << ",\"group_workers\":" << record.groupWorkers;
        out << ",\"qpc_begin\":" << record.qpcBegin << ",\"qpc_end\":" << record.qpcEnd;
        out << "}";
    }
    out << "]}";
    return out.str();
}

void writeAtomically(const std::filesystem::path& path, const std::string& text)
{
    std::filesystem::path temporary = path;
    temporary += ".tmp";
    {
        std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
        if (!out) {
            throw std::runtime_error("cannot write " + temporary.generic_string());
        }
        out << text;
        out.flush();
        if (!out) {
            throw std::runtime_error("cannot write " + temporary.generic_string());
        }
    }
    // Windows refuses the replacement while another process holds the destination open,
    // and a virus scan or the indexer holds a just-written file for a moment, so a
    // transient refusal is retried instead of losing the record of a finished stage.
    for (int attempt = 0;; ++attempt) {
        std::error_code error;
        std::filesystem::rename(temporary, path, error);
        if (!error) {
            return;
        }
        if (attempt == 4) {
            throw std::runtime_error("cannot replace " + path.generic_string() + ": " +
                                     error.message());
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
}


[[nodiscard]] std::vector<std::filesystem::path> jsonPaths(const json_parse::JsonValue* value)
{
    std::vector<std::filesystem::path> paths;
    if (value == nullptr || value->kind != json_parse::JsonValue::Kind::array) {
        return paths;
    }
    for (const json_parse::JsonValue& item : value->items) {
        if (item.kind == json_parse::JsonValue::Kind::string) {
            paths.emplace_back(item.text);
        }
    }
    return paths;
}

[[nodiscard]] bool sameArtifactList(const std::vector<std::filesystem::path>& left,
                                    const std::vector<std::filesystem::path>& right)
{
    if (left.size() != right.size()) {
        return false;
    }
    for (std::size_t index = 0; index < left.size(); ++index) {
        if (left[index].generic_string() != right[index].generic_string()) {
            return false;
        }
    }
    return true;
}

// A legacy manifest has no producer artifact hashes. Existence-only reuse is
// therefore allowed only when the recorded run directory and this invocation's
// run directory are the same filesystem object. A copied run root is relocated.
[[nodiscard]] bool sameRunDirectory(const std::string& recorded,
                                    const std::filesystem::path& current)
{
    if (recorded.empty()) {
        return false;
    }
    const std::filesystem::path prior(recorded);
    std::error_code error;
    if (!std::filesystem::exists(prior, error) || error) {
        return false;
    }
    if (!std::filesystem::exists(current, error) || error) {
        return false;
    }
    return std::filesystem::equivalent(prior, current, error) && !error;
}

[[nodiscard]] bool isSha256Hex(const std::string& text)
{
    if (text.size() != 64) {
        return false;
    }
    return std::all_of(text.begin(), text.end(), [](char ch) {
        return (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f');
    });
}

// Hash every declared artifact. Missing files and I/O failures are a failed
// integrity check, not an exception: the run either reruns the stage or stops
// with a record that names what could not be verified.
[[nodiscard]] bool computeArtifactHashes(const std::vector<std::filesystem::path>& artifacts,
                                         const std::filesystem::path& runDirectory,
                                         std::vector<std::string>& hashes,
                                         std::string& reason)
{
    hashes.clear();
    hashes.reserve(artifacts.size());
    for (const std::filesystem::path& artifact : artifacts) {
        const std::filesystem::path path = runDirectory / artifact;
        std::error_code error;
        if (!std::filesystem::is_regular_file(path, error) || error) {
            reason = "the artifact '" + artifact.generic_string() + "' is missing";
            return false;
        }
        try {
            hashes.push_back(arcmesh::sha256FileHex(path));
        } catch (const std::exception& errorText) {
            reason = "the artifact '" + artifact.generic_string() +
                     "' cannot be read for integrity verification: " + errorText.what();
            hashes.clear();
            return false;
        }
    }
    return true;
}

// Schema 2 requires the recorded byte hashes and checks them. Schema 1 (legacy)
// had no hashes, so it keeps the old existence check and the caller upgrades the
// record with freshly computed hashes before writing the next manifest.
[[nodiscard]] bool artifactsIntact(const StageRecord& prior,
                                   const std::filesystem::path& runDirectory,
                                   bool sameRunPath,
                                   std::vector<std::string>& upgradedHashes,
                                   std::string& hashOrigin,
                                   std::string& reason)
{
    if (prior.artifacts.empty()) {
        hashOrigin = "producer";
        return true;
    }
    if (prior.manifestSchema >= kManifestSchema) {
        if (prior.artifactSha256.size() != prior.artifacts.size()) {
            reason = "the recorded manifest has no complete artifact hashes";
            return false;
        }
        for (const std::string& hash : prior.artifactSha256) {
            if (!isSha256Hex(hash)) {
                reason = "the recorded manifest has a malformed artifact hash";
                return false;
            }
        }
        std::vector<std::string> current;
        if (!computeArtifactHashes(prior.artifacts, runDirectory, current, reason)) {
            return false;
        }
        for (std::size_t index = 0; index < current.size(); ++index) {
            if (current[index] != prior.artifactSha256[index]) {
                reason = "the artifact '" + prior.artifacts[index].generic_string() +
                         "' changed since the recorded run";
                return false;
            }
        }
        const std::string origin = prior.artifactHashOrigin.empty()
                                       ? std::string("unknown")
                                       : prior.artifactHashOrigin;
        if (origin == "producer") {
            hashOrigin = "producer";
            upgradedHashes = std::move(current);
            return true;
        }
        if (origin == "legacy-existence" || origin == "unknown") {
            if (!sameRunPath) {
                reason = "the recorded artifact hashes are not producer-verified and the "
                         "run directory moved; cross-path reuse needs original producer "
                         "evidence or recomputation";
                return false;
            }
            hashOrigin = "legacy-existence";
            upgradedHashes = std::move(current);
            return true;
        }
        reason = "the recorded artifact hash origin is not recognized";
        return false;
    }
    if (!sameRunPath) {
        reason = "the schema-1 manifest has no producer artifact hashes and the run "
                 "directory moved; cross-path reuse needs recomputation";
        return false;
    }
    if (!computeArtifactHashes(prior.artifacts, runDirectory, upgradedHashes, reason)) {
        return false;
    }
    hashOrigin = "legacy-existence";
    return true;
}

} // namespace

const StageRecord* PipelineResult::find(const std::string& name) const
{
    for (const StageRecord& record : records) {
        if (record.name == name) {
            return &record;
        }
    }
    return nullptr;
}

PipelineResult runPipeline(const std::vector<Stage>& stages, const PipelineOptions& options)
{
    PipelineResult result;
    const Clock::time_point started = Clock::now();

    const GraphCheck check = validateGraph(stages);
    if (!check.ok) {
        // Nothing ran and nothing was written: a rejected graph must not leave a run
        // directory that a later resume would read as partial progress.
        result.ok = false;
        result.failedStage = check.culprit;
        result.failureReason = check.reason;
        result.nextStep = check.nextStep;
        return result;
    }

    result.records.resize(stages.size());
    for (std::size_t index = 0; index < stages.size(); ++index) {
        StageRecord& record = result.records[index];
        record.name = stages[index].name;
        record.status = StageStatus::pending;
        record.fingerprint = stages[index].fingerprint;
        record.artifacts = stages[index].artifacts;
        record.parallelGroup = stages[index].parallelGroup;
    }

    std::error_code directoryError;
    std::filesystem::create_directories(options.runDirectory, directoryError);
    if (directoryError) {
        result.ok = false;
        result.failureReason = "cannot create the run directory " +
                               options.runDirectory.generic_string() + ": " +
                               directoryError.message();
        result.nextStep = "check the path and the permissions, then run again";
        return result;
    }

    std::map<std::string, StageRecord> prior;
    if (options.resume) {
        for (const StageRecord& record : readManifest(options.runDirectory)) {
            prior.emplace(record.name, record);
        }
    }

    // Stages whose work happened in this process. Everything downstream of one of them has
    // to run again too: the artifact on disk is from an older input even if its own record
    // says it succeeded.
    std::set<std::string> fresh;
    bool stop = false;
    std::string stopReason;
    std::string stopNextStep;

    const auto failRun = [&result](const std::string& stage, const std::string& reason,
                                   const std::string& nextStep) {
        result.ok = false;
        result.failedStage = stage;
        result.failureReason = reason;
        result.nextStep = nextStep;
    };

    for (std::size_t index = 0; index < stages.size(); ++index) {
        const Stage& stage = stages[index];
        StageRecord& record = result.records[index];

        if (stop) {
            record.status = StageStatus::notStarted;
            record.message = "not started: " + stopReason;
            // The next step belongs to the stop, not to the stage: telling a reader to "fix"
            // a stage that was refused for budget would send them looking for a defect.
            record.nextStep = stopNextStep.empty()
                                  ? "fix '" + result.failedStage + "' and run again with --resume"
                                  : stopNextStep;
            continue;
        }

        // Dependency gate. The declaration order already guarantees the dependencies ran;
        // this checks that they *succeeded*, so a stage is never given a hole where its
        // input should be.
        bool blocked = false;
        for (const std::string& dependency : stage.dependsOn) {
            for (std::size_t earlier = 0; earlier < index; ++earlier) {
                if (result.records[earlier].name != dependency) {
                    continue;
                }
                if (!isFinished(result.records[earlier].status)) {
                    blocked = true;
                    record.message = "not started: the dependency '" + dependency +
                                     "' did not succeed (" +
                                     std::string(stageStatusName(result.records[earlier].status)) +
                                     ')';
                    record.nextStep = "fix '" + dependency + "' and run again with --resume";
                }
                break;
            }
            if (blocked) {
                break;
            }
        }
        if (blocked) {
            record.status = StageStatus::notStarted;
            continue;
        }

        // Resume. A finished stage is skipped only when its inputs are the ones recorded,
        // its artifact list has not changed and every artifact is still on disk. A stage
        // with no recorded success is simply work still to do, so it is not explained.
        bool skip = false;
        std::string rerunReason;
        std::vector<std::string> verifiedHashes;
        std::string verifiedOrigin;
        if (options.resume) {
            const auto found = prior.find(stage.name);
            const bool finishedBefore = found != prior.end() && isFinished(found->second.status);
            if (finishedBefore) {
                if (found->second.fingerprint != stage.fingerprint) {
                    rerunReason = "the stage inputs changed since the recorded run";
                } else if (!sameArtifactList(found->second.artifacts, stage.artifacts)) {
                    rerunReason = "the stage's declared artifacts changed";
                } else {
                    std::string integrityReason;
                    const bool priorSameRun =
                        sameRunDirectory(found->second.manifestRunDirectory,
                                         options.runDirectory);
                    if (!artifactsIntact(found->second, options.runDirectory, priorSameRun,
                                         verifiedHashes, verifiedOrigin, integrityReason)) {
                        rerunReason = integrityReason;
                    } else if (stageInvalidatedByMarker(options.runDirectory, stage.name)) {
                        rerunReason = "preflight invalidated the recorded pair (export_invalidated.json); "
                                      "the last export files were kept but cannot be trusted";
                    } else {
                        skip = true;
                    }
                }
            }
            for (const std::string& dependency : stage.dependsOn) {
                if (fresh.count(dependency) != 0) {
                    skip = false;
                    if (finishedBefore) {
                        rerunReason = "the dependency '" + dependency + "' ran in this run";
                    }
                    break;
                }
            }
        }
        if (skip) {
            const StageRecord& previous = prior.at(stage.name);
            record.status = StageStatus::skipped;
            // The measured numbers travel with the record: a manifest whose skipped stages
            // report zero seconds would make the next budget decision wrong.
            record.seconds = previous.seconds;
            record.peakBytes = previous.peakBytes;
            record.artifactSha256 = std::move(verifiedHashes);
            record.artifactHashOrigin = std::move(verifiedOrigin);
            // Draft: skipped stages carry no QPC window (previous values are
            // boot-relative and must not survive into this run's record).
            record.qpcBegin = 0;
            record.qpcEnd = 0;
            record.manifestSchema = kManifestSchema;
            record.message = "skipped: recorded by an earlier run with matching inputs";
            record.detail = previous.detail;
            if (previous.manifestSchema < kManifestSchema && !record.artifacts.empty()) {
                record.detail += "; legacy manifest artifact hashes recorded";
            }
            continue;
        }
        if (!rerunReason.empty()) {
            record.detail = rerunReason;
        }

        // Budget, before the stage starts: a stage that cannot fit is refused and the
        // decision is recorded, because a run that quietly truncated its work would look
        // like a run that finished.
        const Prediction prediction = predict(stage, prior);
        if (options.budgetSeconds.has_value()) {
            const double elapsed = secondsSince(started);
            const double remaining = *options.budgetSeconds - elapsed;
            std::string reason;
            if (remaining <= 0.0) {
                reason = "the run budget of " + number(*options.budgetSeconds) +
                         " s is spent (" + number(elapsed) + " s used)";
            } else if (prediction.secondsKnown && prediction.seconds > remaining) {
                reason = "the stage is predicted to need " + number(prediction.seconds) +
                         " s and only " + number(remaining) + " s of the " +
                         number(*options.budgetSeconds) + " s run budget remain";
            }
            if (!reason.empty()) {
                record.status = StageStatus::notStarted;
                record.message = "budget: " + reason;
                record.nextStep = "raise --budget-seconds, or run again with --resume once the "
                                  "earlier stages are on disk: they are kept";
                result.budgetExhausted = true;
                failRun(stage.name, record.message, record.nextStep);
                stop = true;
                stopReason = "the run stopped at '" + stage.name + "' because of the budget";
                stopNextStep = "raise --budget-seconds and run again with --resume: the stages "
                               "that finished are kept";
                continue;
            }
        }
        if (options.budgetBytes > 0 && prediction.bytesKnown &&
            prediction.bytes > options.budgetBytes) {
            record.status = StageStatus::notStarted;
            record.message = "budget: the stage is predicted to peak at " +
                             mib(prediction.bytes) + ", above the " +
                             mib(options.budgetBytes) + " memory ceiling";
            record.nextStep = "raise --budget-memory-mib, or reduce the workload (fewer views, "
                              "a coarser --voxel, a larger --scale divisor)";
            result.budgetExhausted = true;
            failRun(stage.name, record.message, record.nextStep);
            stop = true;
            stopReason = "the run stopped at '" + stage.name + "' because of the memory budget";
            stopNextStep = "raise --budget-memory-mib and run again with --resume: the stages "
                           "that finished are kept";
            continue;
        }

        // Parallel group: consecutive stages sharing a non-empty
        // parallelGroup may run concurrently when they are independent, no
        // budget ceilings are in force (budgets keep exact serial semantics),
        // the leader would run serially anyway (not a resume re-run), and no
        // member depends on a fellow member. Outcomes are still processed in
        // declaration order below, with the serial record/failure semantics:
        // the first failure in declaration order stops the run, and any later
        // group member is recorded notStarted even though its body ran (its
        // artifacts are unrecorded, so a resume re-runs it). Stage seconds
        // remain per-body elapsed times (their sum is total work, not wall).
        if (!stage.parallelGroup.empty() && rerunReason.empty() &&
            !options.budgetSeconds.has_value() && options.budgetBytes == 0) {
            const std::string groupName = stage.parallelGroup;
            std::vector<std::size_t> groupIndices{index};
            std::set<std::string> groupNames{stage.name};
            for (std::size_t look = index + 1; look < stages.size(); ++look) {
                const Stage& candidate = stages[look];
                if (candidate.parallelGroup != groupName) {
                    break;
                }
                bool eligible = true;
                for (const std::string& dependency : candidate.dependsOn) {
                    if (groupNames.count(dependency) != 0) {
                        eligible = false;
                        break;
                    }
                    bool dependencyFinished = false;
                    for (std::size_t earlier = 0; earlier < look; ++earlier) {
                        if (result.records[earlier].name == dependency &&
                            isFinished(result.records[earlier].status)) {
                            dependencyFinished = true;
                            break;
                        }
                    }
                    if (!dependencyFinished) {
                        eligible = false;
                        break;
                    }
                }
                if (!eligible) {
                    break;
                }
                if (options.resume) {
                    const auto found = prior.find(candidate.name);
                    if (found != prior.end() && isFinished(found->second.status)) {
                        break;
                    }
                }
                groupIndices.push_back(look);
                groupNames.insert(candidate.name);
            }
            const std::size_t workers = parallelWorkerCount(4);
            if (groupIndices.size() >= 2 && workers >= 2) {
                struct Slot {
                    StageContext context;
                    StageOutcome outcome;
                    double seconds = 0.0;
                    Clock::time_point startedAt{};
                    Clock::time_point finishedAt{};
                    std::int64_t qpcBegin = 0;
                    std::int64_t qpcEnd = 0;
                };
                std::vector<Slot> slots(groupIndices.size());
                for (std::size_t slotIndex = 0; slotIndex < groupIndices.size(); ++slotIndex) {
                    slots[slotIndex].context.runDirectory = options.runDirectory;
                    slots[slotIndex].context.options = &options;
                    slots[slotIndex].context.artifacts = stages[groupIndices[slotIndex]].artifacts;
                }
                std::atomic<std::size_t> nextSlot{0};
                const auto runSlot = [&]() {
                    for (;;) {
                        const std::size_t slotIndex = nextSlot.fetch_add(1);
                        if (slotIndex >= slots.size()) {
                            return;
                        }
                        Slot& slot = slots[slotIndex];
                        const Stage& groupStage = stages[groupIndices[slotIndex]];
                        const Clock::time_point slotStart = Clock::now();
                        slot.startedAt = slotStart;
                        slot.qpcBegin = qpcNow();
                        try {
                            if (!groupStage.body) {
                                slot.outcome.ok = false;
                                slot.outcome.message = "the stage has no body";
                                slot.outcome.nextStep =
                                    "this is a declaration bug: register a body for the stage";
                            } else {
                                slot.outcome = groupStage.body(slot.context);
                            }
                        } catch (const std::exception& error) {
                            slot.outcome.ok = false;
                            slot.outcome.message = std::string("threw: ") + error.what();
                            slot.outcome.nextStep =
                                "the stage reports the failure through StageOutcome; an "
                                "exception escaped it, so treat this as a defect";
                        } catch (...) {
                            slot.outcome.ok = false;
                            slot.outcome.message =
                                "threw an exception that is not a std::exception";
                            slot.outcome.nextStep =
                                "treat this as a defect: the stage escaped its outcome contract";
                        }
                        slot.seconds = secondsSince(slotStart);
                        slot.qpcEnd = qpcNow();
                        slot.finishedAt = Clock::now();
                    }
                };
                std::vector<std::thread> pool;
                for (std::size_t threadIndex = 1; threadIndex < workers; ++threadIndex) {
                    pool.emplace_back(runSlot);
                }
                runSlot();
                for (std::thread& thread : pool) {
                    thread.join();
                }
                Clock::time_point groupEarliest = slots.front().startedAt;
                Clock::time_point groupLatest = slots.front().finishedAt;
                for (const Slot& slot : slots) {
                    groupEarliest = std::min(groupEarliest, slot.startedAt);
                    groupLatest = std::max(groupLatest, slot.finishedAt);
                }
                const double groupWallSeconds =
                    std::chrono::duration<double>(groupLatest - groupEarliest).count();
                bool groupFailed = false;
                for (std::size_t slotIndex = 0; slotIndex < groupIndices.size(); ++slotIndex) {
                    const Stage& groupStage = stages[groupIndices[slotIndex]];
                    StageRecord& groupRecord = result.records[groupIndices[slotIndex]];
                    Slot& slot = slots[slotIndex];
                    if (groupFailed) {
                        groupRecord.status = StageStatus::notStarted;
                        groupRecord.message = "not started: " + stopReason;
                        groupRecord.nextStep = stopNextStep.empty()
                            ? "fix '" + result.failedStage + "' and run again with --resume"
                            : stopNextStep;
                        continue;
                    }
                    groupRecord.seconds = slot.seconds;
                    groupRecord.qpcBegin = slot.qpcBegin;
                    groupRecord.qpcEnd = slot.qpcEnd;
                    groupRecord.peakBytes = slot.outcome.peakBytes;
                    groupRecord.detail = slot.context.detail;
                    groupRecord.groupWallSeconds = groupWallSeconds;
                    groupRecord.groupWorkers = workers;
                    groupRecord.artifacts = slot.context.artifacts;
                    StageOutcome outcome = slot.outcome;
                    if (outcome.ok) {
                        std::string hashReason;
                        if (!computeArtifactHashes(groupRecord.artifacts, options.runDirectory,
                                                   groupRecord.artifactSha256, hashReason)) {
                            outcome.ok = false;
                            outcome.message = "the stage succeeded but its artifacts cannot be verified: " +
                                              hashReason;
                            outcome.nextStep =
                                "the stage contract requires every declared artifact; fix the "
                                "stage or the run directory and run again with --resume";
                        }
                    }
                    if (outcome.ok) {
                        groupRecord.status = StageStatus::succeeded;
                        groupRecord.manifestSchema = kManifestSchema;
                        groupRecord.artifactHashOrigin = "producer";
                        groupRecord.message = outcome.message;
                        fresh.insert(groupStage.name);
                    } else {
                        groupRecord.status = StageStatus::failed;
                        groupRecord.message = outcome.message.empty()
                            ? "the stage reported failure without a reason"
                            : outcome.message;
                        groupRecord.nextStep = outcome.nextStep.empty()
                            ? "read the stage message, fix the input it names, then run "
                              "again with --resume"
                            : outcome.nextStep;
                        result.budgetExhausted =
                            result.budgetExhausted || outcome.budgetExhausted;
                        failRun(groupStage.name, groupRecord.message, groupRecord.nextStep);
                        stop = true;
                        stopReason = "the run stopped at '" + groupStage.name +
                                     "' because it failed";
                        groupFailed = true;
                    }
                }
                try {
                    (void)writeManifest(result, options);
                } catch (const std::exception& error) {
                    const std::string& lastName = stages[groupIndices.back()].name;
                    failRun(lastName, std::string("could not write the manifest: ") + error.what(),
                            "check free space and permissions on the run directory, then run again "
                            "with --resume");
                    stop = true;
                    stopReason = "the run stopped at '" + lastName +
                                 "' because the manifest could not be written";
                }
                index = groupIndices.back();
                continue;
            }
        }

        StageContext context;
        context.runDirectory = options.runDirectory;
        context.options = &options;
        context.artifacts = stage.artifacts;
        StageOutcome outcome;
        const Clock::time_point stageStart = Clock::now();
        record.qpcBegin = qpcNow();
        try {
            if (!stage.body) {
                outcome.ok = false;
                outcome.message = "the stage has no body";
                outcome.nextStep = "this is a declaration bug: register a body for the stage";
            } else {
                outcome = stage.body(context);
            }
        } catch (const std::exception& error) {
            outcome.ok = false;
            outcome.message = std::string("threw: ") + error.what();
            outcome.nextStep = "the stage reports the failure through StageOutcome; an "
                               "exception escaped it, so treat this as a defect";
        } catch (...) {
            outcome.ok = false;
            outcome.message = "threw an exception that is not a std::exception";
            outcome.nextStep = "treat this as a defect: the stage escaped its outcome contract";
        }
        record.seconds = secondsSince(stageStart);
        record.qpcEnd = qpcNow();
        record.peakBytes = outcome.peakBytes;
        record.detail = context.detail;
        if (!rerunReason.empty()) {
            // Why a finished stage was run again is part of the record: without it a
            // resumed run that redid an hour of work looks like a resume that failed.
            record.detail = record.detail.empty() ? rerunReason : rerunReason + "; " + record.detail;
        }
        // Whatever the stage announced plus anything it added while running: the manifest
        // has to name every file the stage owns, or a resume cannot check it.
        record.artifacts = context.artifacts;
        if (outcome.ok) {
            std::string hashReason;
            if (!computeArtifactHashes(record.artifacts, options.runDirectory,
                                       record.artifactSha256, hashReason)) {
                outcome.ok = false;
                outcome.message = "the stage succeeded but its artifacts cannot be verified: " +
                                  hashReason;
                outcome.nextStep = "the stage contract requires every declared artifact; fix the "
                                   "stage or the run directory and run again with --resume";
            }
        }

        if (outcome.ok) {
            record.status = StageStatus::succeeded;
            record.manifestSchema = kManifestSchema;
            record.artifactHashOrigin = "producer";
            record.message = outcome.message;
            fresh.insert(stage.name);
        } else {
            record.status = StageStatus::failed;
            record.message = outcome.message.empty() ? "the stage reported failure without a "
                                                       "reason"
                                                     : outcome.message;
            record.nextStep = outcome.nextStep.empty()
                                  ? "read the stage message, fix the input it names, then run "
                                    "again with --resume"
                                  : outcome.nextStep;
            // A stage that refused its own over-budget job is a budget stop, not an
            // unexplained defect: keep the run flag truthful for the report.
            result.budgetExhausted = result.budgetExhausted || outcome.budgetExhausted;
            failRun(stage.name, record.message, record.nextStep);
            stop = true;
            stopReason = "the run stopped at '" + stage.name + "' because it failed";
        }

        // Checkpoint: one write per stage, so a killed process loses at most the stage it
        // was in. A write failure is a run failure, not a warning - without the record the
        // finished work cannot be resumed.
        try {
            // The runner has no use for the path back; the manifest is the file a resume reads.
            (void)writeManifest(result, options);
        } catch (const std::exception& error) {
            failRun(stage.name, std::string("could not write the manifest: ") + error.what(),
                    "check free space and permissions on the run directory, then run again "
                    "with --resume");
            stop = true;
            stopReason = "the run stopped at '" + stage.name +
                         "' because the manifest could not be written";
        }

        // A measured overrun is a stop too: the ceiling has already been broken, and the
        // next stage would break it further.
        if (!stop && options.budgetBytes > 0 && record.peakBytes > options.budgetBytes) {
            result.budgetExhausted = true;
            failRun(stage.name,
                    "budget: the stage peaked at " + mib(record.peakBytes) + ", above the " +
                        mib(options.budgetBytes) + " memory ceiling",
                    "raise --budget-memory-mib, or reduce the workload");
            stop = true;
            stopReason = "the run stopped at '" + stage.name +
                         "' because it used more memory than the budget allows";
        }
        if (!stop && options.budgetSeconds.has_value() &&
            secondsSince(started) > *options.budgetSeconds) {
            // The ceiling is measured, not predicted: the stage that broke it has already
            // run. Failing work that finished would be a lie, so the run records that it is
            // over budget and the next stage is refused by the pre-check above.
            result.budgetExhausted = true;
        }
    }

    result.seconds = secondsSince(started);
    if (!stop) {
        result.ok = true;
    }
    try {
        (void)writeManifest(result, options);
    } catch (const std::exception& error) {
        failRun(result.failedStage, std::string("could not write the manifest: ") + error.what(),
                "check free space and permissions on the run directory, then run again with "
                "--resume");
    }
    return result;
}

std::filesystem::path writeManifest(const PipelineResult& result, const PipelineOptions& options)
{
    std::error_code directoryError;
    std::filesystem::create_directories(options.runDirectory, directoryError);
    if (directoryError) {
        throw std::runtime_error("cannot create the run directory " +
                                 options.runDirectory.generic_string() + ": " +
                                 directoryError.message());
    }
    const std::filesystem::path path = options.runDirectory / kManifestName;
    writeAtomically(path, manifestDocument(result, options));
    return path;
}

std::vector<StageRecord> readManifest(const std::filesystem::path& runDirectory)
{
    std::vector<StageRecord> records;
    json_parse::JsonValue document;
    const std::filesystem::path path = runDirectory / kManifestName;
    if (!readJsonFile(path, document)) {
        return records;
    }
    if (document.kind != json_parse::JsonValue::Kind::object) {
        return records;
    }
    const double schema = jsonNumber(document.member("schema_version"), 0.0);
    if (schema != static_cast<double>(kManifestSchema) &&
        schema != static_cast<double>(kLegacyManifestSchema)) {
        return records;
    }
    const int manifestSchema = static_cast<int>(schema);
    const json_parse::JsonValue* stages = document.member("stages");
    if (stages == nullptr || stages->kind != json_parse::JsonValue::Kind::array) {
        return records;
    }
    const json_parse::JsonValue* runBlock = document.member("run");
    const std::string manifestRunDirectory =
        runBlock != nullptr && runBlock->kind == json_parse::JsonValue::Kind::object
            ? jsonText(runBlock->member("directory"))
            : std::string();
    for (const json_parse::JsonValue& entry : stages->items) {
        if (entry.kind != json_parse::JsonValue::Kind::object) {
            continue;
        }
        const std::string name = jsonText(entry.member("name"));
        if (name.empty()) {
            continue;
        }
        StageRecord record;
        record.name = name;
        record.status = parseStatus(jsonText(entry.member("status")));
        record.seconds = jsonNumber(entry.member("seconds"), 0.0);
        const double peak = jsonNumber(entry.member("peak_bytes"), 0.0);
        record.peakBytes = peak > 0.0 ? static_cast<std::uint64_t>(peak) : 0;
        record.fingerprint = jsonText(entry.member("fingerprint"));
        record.message = jsonText(entry.member("message"));
        record.nextStep = jsonText(entry.member("next_step"));
        record.detail = jsonText(entry.member("detail"));
        record.artifacts = jsonPaths(entry.member("artifacts"));
        record.manifestSchema = manifestSchema;
        record.manifestRunDirectory = manifestRunDirectory;
        record.artifactHashOrigin = jsonText(entry.member("artifact_hash_origin"));
        record.parallelGroup = jsonText(entry.member("parallel_group"));
        record.groupWallSeconds = jsonNumber(entry.member("group_wall_seconds"), 0.0);
        {
            const double groupWorkers = jsonNumber(entry.member("group_workers"), 0.0);
            record.groupWorkers =
                groupWorkers > 0.0 ? static_cast<std::size_t>(groupWorkers) : 0;
        }
        // Draft: optional in legacy manifests (absent -> 0 = unavailable).
        // QPC counts at 10 MHz stay below 2^53 for ~28 years of uptime, so
        // the double round trip through jsonNumber is exact on this host.
        record.qpcBegin =
            static_cast<std::int64_t>(jsonNumber(entry.member("qpc_begin"), 0.0));
        record.qpcEnd =
            static_cast<std::int64_t>(jsonNumber(entry.member("qpc_end"), 0.0));
        if (manifestSchema >= kManifestSchema && record.artifactHashOrigin.empty()) {
            record.artifactHashOrigin = "unknown";
        }
        const json_parse::JsonValue* hashes = entry.member("artifact_sha256");
        if (hashes != nullptr && hashes->kind == json_parse::JsonValue::Kind::array) {
            for (const json_parse::JsonValue& hash : hashes->items) {
                record.artifactSha256.push_back(jsonText(&hash));
            }
        }
        records.push_back(std::move(record));
    }
    return records;
}

void writeExportAttemptRecord(const std::filesystem::path& runDirectory,
                              const std::string& recordJson)
{
    // Same atomic tmp + rename as the manifest and the GLB: a killed process leaves at
    // most the .tmp, which no reader treats as a record.
    writeAtomically(runDirectory / kExportAttemptName, recordJson);
}

} // namespace arcmesh::app
