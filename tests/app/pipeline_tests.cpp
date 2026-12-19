// T023 stage-runner tests.
//
// The runner is the part of this milestone that can be checked without geometry: every
// stage here finishes in microseconds and writes a byte or two, so the assertions are
// about ordering, skipping, budget refusals and what the manifest says afterwards - the
// bookkeeping a real reconstruction depends on being right.

// The stage runner is linked as the arcmesh_pipeline static library, so this test
// drives the code that ships rather than a copy of it.
#include "app/pipeline.h"
// The voxel-sizing policy the fuse stage applies. It lives in surface_stage.h as inline code so
// the ceiling can be driven from here without a sweep, an image or a real field - the block
// count it reasons about is the allocator's own answer, so depth maps are all it needs.
#include "app/surface_stage.h"
// artifacts::fileSha256, so a test can publish a pair whose sidecar hash really matches.
#include "app/stage_artifacts.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

namespace surface = arcmesh::app::surface;

using arcmesh::app::PipelineOptions;
using arcmesh::app::PipelineResult;
using arcmesh::app::Stage;
using arcmesh::app::StageBody;
using arcmesh::app::StageContext;
using arcmesh::app::StageOutcome;
using arcmesh::app::StageRecord;
using arcmesh::app::StageStatus;

void require(bool condition, std::string_view message)
{
    if (!condition) {
        throw std::runtime_error(std::string(message));
    }
}

[[nodiscard]] std::string requireText(bool condition, std::string_view message)
{
    require(condition, message);
    return {};
}

[[nodiscard]] const std::filesystem::path& scratchRoot()
{
    static const std::filesystem::path root = [] {
        const std::filesystem::path path = std::filesystem::current_path() / "pipeline_scratch";
        std::filesystem::create_directories(path);
        return path;
    }();
    return root;
}

// A run directory that starts empty, so "was this stage skipped" is decided by the manifest
// this test wrote and not by whatever a previous scenario left behind.
[[nodiscard]] std::filesystem::path freshRun(std::string_view name)
{
    const std::filesystem::path path = scratchRoot() / std::string(name);
    std::error_code error;
    std::filesystem::remove_all(path, error);
    std::filesystem::create_directories(path);
    return path;
}

void writeFile(const std::filesystem::path& path, std::string_view text)
{
    std::error_code error;
    if (!path.parent_path().empty()) {
        std::filesystem::create_directories(path.parent_path(), error);
    }
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << text;
    out.flush();
    if (!out) {
        throw std::runtime_error("cannot write " + path.generic_string());
    }
}

[[nodiscard]] bool fileExists(const std::filesystem::path& path)
{
    std::error_code error;
    return std::filesystem::is_regular_file(path, error) && !error;
}

[[nodiscard]] std::string readFile(const std::filesystem::path& path)
{
    std::ifstream in(path, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

void removeFile(const std::filesystem::path& path)
{
    std::error_code error;
    std::filesystem::remove(path, error);
}

[[nodiscard]] const StageRecord& requireRecord(const PipelineResult& result,
                                               std::string_view name)
{
    for (const StageRecord& record : result.records) {
        if (record.name == name) {
            return record;
        }
    }
    throw std::runtime_error("the result has no record named " + std::string(name));
}

[[nodiscard]] const StageRecord& requireManifestRecord(const std::filesystem::path& run,
                                                       std::string_view name)
{
    static std::vector<StageRecord> records;
    records = arcmesh::app::readManifest(run);
    for (const StageRecord& record : records) {
        if (record.name == name) {
            return record;
        }
    }
    throw std::runtime_error("the manifest has no record named " + std::string(name));
}

[[nodiscard]] bool contains(std::string_view text, std::string_view what)
{
    return text.find(what) != std::string_view::npos;
}

// One test case: a fresh run directory, the log of stage bodies that actually ran, and the
// options the runner is called with.
struct Fixture {
    std::filesystem::path run;
    std::vector<std::string> log;
    PipelineOptions options;

    explicit Fixture(std::string_view name) : run(freshRun(name))
    {
        options.runDirectory = run;
        options.resume = true;
    }

    // A stage that succeeds, appends itself to the log and writes every artifact it
    // declared - which is what the runner's skip rule inspects on the next run.
    [[nodiscard]] Stage stage(std::string name, std::vector<std::string> dependencies,
                             std::vector<std::filesystem::path> artifacts)
    {
        const std::string stageName = name;
        StageBody body = [this, stageName, artifacts](StageContext& context) {
            log.push_back(stageName);
            for (const std::filesystem::path& artifact : artifacts) {
                writeFile(context.runDirectory / artifact, stageName);
            }
            context.detail = "ran " + stageName;
            StageOutcome outcome;
            outcome.ok = true;
            return outcome;
        };
        Stage entry;
        entry.name = name;
        entry.dependsOn = std::move(dependencies);
        entry.artifacts = std::move(artifacts);
        entry.fingerprint = name + ":v1";
        entry.body = std::move(body);
        return entry;
    }
};

// ---------------------------------------------------------------------------------------

void testDependencyOrder()
{
    Fixture fixture("order");
    std::vector<Stage> stages;
    stages.push_back(fixture.stage("load", {}, {"load.json"}));
    stages.push_back(fixture.stage("depth", {"load"}, {"depth.bin"}));
    stages.push_back(fixture.stage("fuse", {"depth"}, {"field.bin"}));
    stages.push_back(fixture.stage("mesh", {"fuse", "load"}, {"mesh.ply"}));

    const PipelineResult result = arcmesh::app::runPipeline(stages, fixture.options);
    require(result.ok, "a graph in topological order has to run");
    require(fixture.log.size() == 4, "all four stages have to run");
    require(fixture.log[0] == "load" && fixture.log[1] == "depth" && fixture.log[2] == "fuse" &&
                fixture.log[3] == "mesh",
            "stages have to run in declaration order, after their dependencies");
    require(result.records.size() == 4, "one record per stage");
    for (const StageRecord& record : result.records) {
        require(record.status == StageStatus::succeeded, "every stage has to report success");
        require(record.seconds >= 0.0, "a record carries its measured duration");
    }
    require(result.find("fuse") != nullptr, "a record can be found by name");
    require(result.find("missing") == nullptr, "an unknown name finds nothing");
}

void testUndeclaredDependency()
{
    Fixture fixture("undeclared");
    std::vector<Stage> stages;
    stages.push_back(fixture.stage("load", {}, {"load.json"}));
    stages.push_back(fixture.stage("depth", {"load", "images"}, {"depth.bin"}));

    const PipelineResult result = arcmesh::app::runPipeline(stages, fixture.options);
    require(!result.ok, "a dependency on an undeclared stage has to be rejected");
    require(contains(result.failureReason, "images"), "the reason has to name the missing stage");
    require(contains(result.failureReason, "depth"), "the reason has to name the dependent stage");
    require(!result.nextStep.empty(), "a rejection has to say what to do about it");
    require(fixture.log.empty(), "nothing may run when the graph is rejected");
    require(!fileExists(fixture.run / "manifest.json"),
            "a rejected graph must not write a manifest a later resume would trust");
}

void testCycle()
{
    Fixture fixture("cycle");
    std::vector<Stage> stages;
    stages.push_back(fixture.stage("a", {"c"}, {"a.bin"}));
    stages.push_back(fixture.stage("b", {"a"}, {"b.bin"}));
    stages.push_back(fixture.stage("c", {"b"}, {"c.bin"}));

    const PipelineResult result = arcmesh::app::runPipeline(stages, fixture.options);
    require(!result.ok, "a cycle has to be rejected");
    require(contains(result.failureReason, "cycle"), "the reason has to call the cycle a cycle");
    require(contains(result.failureReason, "a -> c -> b -> a") ||
                contains(result.failureReason, "->"),
            "the reason has to spell the cycle out");
    require(fixture.log.empty(), "nothing may run when the graph has a cycle");
}

void testOrderError()
{
    Fixture fixture("outoforder");
    std::vector<Stage> stages;
    stages.push_back(fixture.stage("mesh", {"extract"}, {"mesh.ply"}));
    stages.push_back(fixture.stage("extract", {}, {"field.bin"}));

    const PipelineResult result = arcmesh::app::runPipeline(stages, fixture.options);
    require(!result.ok, "a dependency declared after its dependent has to be rejected");
    require(contains(result.failureReason, "declared before its dependency"),
            "the reason has to say that the declaration order is wrong");
    require(fixture.log.empty(), "nothing may run when the order is wrong");
}

void testFailureStopsRunAndKeepsArtifacts()
{
    Fixture fixture("failure");
    std::vector<Stage> stages;
    stages.push_back(fixture.stage("load", {}, {"load.json"}));
    Stage failing = fixture.stage("fuse", {"load"}, {"field.bin"});
    failing.body = [&fixture](StageContext&) {
        fixture.log.push_back("fuse");
        StageOutcome outcome;
        outcome.ok = false;
        outcome.message = "the fused volume is empty";
        outcome.nextStep = "raise --planes or widen the depth range";
        return outcome;
    };
    stages.push_back(std::move(failing));
    stages.push_back(fixture.stage("export", {"fuse"}, {"model.glb"}));

    const PipelineResult result = arcmesh::app::runPipeline(stages, fixture.options);
    require(!result.ok, "a failed stage fails the run");
    require(result.failedStage == "fuse", "the report names the stage that failed");
    require(result.failureReason == "the fused volume is empty", "the reason is the stage's own");
    require(result.nextStep == "raise --planes or widen the depth range",
            "the next step is the one the failing stage gave");
    require(fileExists(fixture.run / "load.json"), "an artifact written before the failure is kept");
    require(!fileExists(fixture.run / "field.bin"), "the failing stage wrote nothing");
    require(!fileExists(fixture.run / "model.glb"), "a stage after the failure did not run");
    require(fixture.log.size() == 2, "exactly the stages up to the failure ran");
    require(requireRecord(result, "load").status == StageStatus::succeeded, "load succeeded");
    require(requireRecord(result, "fuse").status == StageStatus::failed, "fuse failed");
    require(requireRecord(result, "export").status == StageStatus::notStarted,
            "the stage after the failure is recorded as not started");
    require(contains(requireRecord(result, "export").message, "fuse"),
            "a not-started stage says which stage stopped it");
    require(requireManifestRecord(fixture.run, "fuse").status == StageStatus::failed,
            "the manifest records the failure");
    require(requireManifestRecord(fixture.run, "export").status == StageStatus::notStarted,
            "the manifest records the stage that never started");
}

void testExceptionIsReported()
{
    Fixture fixture("exception");
    std::vector<Stage> stages;
    stages.push_back(fixture.stage("load", {}, {"load.json"}));
    Stage throwing = fixture.stage("depth", {"load"}, {"depth.bin"});
    throwing.body = [](StageContext&) -> StageOutcome {
        throw std::runtime_error("the decoder refused the image");
    };
    stages.push_back(std::move(throwing));

    const PipelineResult result = arcmesh::app::runPipeline(stages, fixture.options);
    require(!result.ok, "an escaping exception fails the run");
    require(contains(result.failureReason, "the decoder refused the image"),
            "the exception text is in the failure report");
    require(requireRecord(result, "depth").status == StageStatus::failed,
            "the throwing stage is recorded as failed");
}

void testResumeSkipsFinishedStages()
{
    Fixture fixture("resume");
    std::vector<Stage> stages;
    stages.push_back(fixture.stage("load", {}, {"load.json"}));
    stages.push_back(fixture.stage("depth", {"load"}, {"depth.bin"}));
    stages.push_back(fixture.stage("fuse", {"depth"}, {"field.bin"}));

    const PipelineResult first = arcmesh::app::runPipeline(stages, fixture.options);
    require(first.ok, "the first run has to finish");
    require(fixture.log.size() == 3, "the first run runs every stage");

    const PipelineResult second = arcmesh::app::runPipeline(stages, fixture.options);
    require(second.ok, "a fully finished run resumed has to succeed");
    require(fixture.log.size() == 3, "a resumed run must not run a finished stage again");
    for (const StageRecord& record : second.records) {
        require(record.status == StageStatus::skipped, "a finished stage is recorded as skipped");
        require(!record.artifacts.empty(), "a skipped stage still names its artifacts");
        require(record.seconds >= 0.0, "a skipped stage keeps the measured duration");
    }
    require(requireManifestRecord(fixture.run, "fuse").status == StageStatus::skipped,
            "the manifest of the resumed run records the skip");
}

void testResumeRerunsDeletedArtifact()
{
    Fixture fixture("resume-deleted");
    std::vector<Stage> stages;
    stages.push_back(fixture.stage("load", {}, {"load.json"}));
    stages.push_back(fixture.stage("depth", {"load"}, {"depth.bin"}));
    stages.push_back(fixture.stage("fuse", {"depth"}, {"field.bin"}));

    require(arcmesh::app::runPipeline(stages, fixture.options).ok, "the first run has to finish");
    fixture.log.clear();
    removeFile(fixture.run / "depth.bin");

    const PipelineResult second = arcmesh::app::runPipeline(stages, fixture.options);
    require(second.ok, "the repaired run has to finish");
    require(requireRecord(second, "load").status == StageStatus::skipped,
            "the stage whose artifact still exists stays skipped");
    require(requireRecord(second, "depth").status == StageStatus::succeeded,
            "the stage whose artifact was deleted has to run again");
    require(requireRecord(second, "fuse").status == StageStatus::succeeded,
            "a stage downstream of re-run work has to run again too");
    require(fixture.log.size() == 2, "only the two stages that had to run ran");
    require(contains(requireRecord(second, "depth").detail, "missing"),
            "the record says why the finished stage was run again");
    require(fileExists(fixture.run / "depth.bin"), "the artifact is back on disk");
}

void testResumeRerunsTamperedArtifact()
{
    Fixture fixture("resume-tampered");
    std::vector<Stage> stages;
    stages.push_back(fixture.stage("load", {}, {"load.json"}));
    stages.push_back(fixture.stage("depth", {"load"}, {"depth.bin"}));
    stages.push_back(fixture.stage("fuse", {"depth"}, {"field.bin"}));

    require(arcmesh::app::runPipeline(stages, fixture.options).ok, "the first run has to finish");
    fixture.log.clear();
    writeFile(fixture.run / "depth.bin", "tampered bytes");

    const PipelineResult second = arcmesh::app::runPipeline(stages, fixture.options);
    require(second.ok, "the repaired run has to finish");
    require(requireRecord(second, "load").status == StageStatus::skipped,
            "the intact upstream stage stays skipped");
    require(requireRecord(second, "depth").status == StageStatus::succeeded,
            "a stage whose artifact bytes changed has to run again");
    require(requireRecord(second, "fuse").status == StageStatus::succeeded,
            "a stage downstream of the changed artifact has to run again");
    require(contains(requireRecord(second, "depth").detail, "changed since"),
            "the record says the artifact bytes changed");
    require(readFile(fixture.run / "depth.bin") == "depth",
            "the rerun replaced the tampered artifact");
}

void testLegacyManifestUpgradesArtifactHashes()
{
    Fixture fixture("resume-legacy");
    std::vector<Stage> stages;
    stages.push_back(fixture.stage("load", {}, {"load.json"}));
    stages.push_back(fixture.stage("depth", {"load"}, {"depth.bin"}));
    stages.push_back(fixture.stage("fuse", {"depth"}, {"field.bin"}));

    require(arcmesh::app::runPipeline(stages, fixture.options).ok, "the first run has to finish");
    writeFile(fixture.run / "manifest.json",
              "{\"schema_version\":1,\"run\":{\"directory\":\"" +
                  fixture.run.generic_string() +
                  "\"},\"stages\":["
                  "{\"name\":\"load\",\"status\":\"succeeded\",\"fingerprint\":\"load:v1\","
                  "\"artifacts\":[\"load.json\"]},"
                  "{\"name\":\"depth\",\"status\":\"succeeded\",\"fingerprint\":\"depth:v1\","
                  "\"artifacts\":[\"depth.bin\"]},"
                  "{\"name\":\"fuse\",\"status\":\"succeeded\",\"fingerprint\":\"fuse:v1\","
                  "\"artifacts\":[\"field.bin\"]}]}");
    fixture.log.clear();

    const PipelineResult resumed = arcmesh::app::runPipeline(stages, fixture.options);
    require(resumed.ok, "a legacy manifest resumes");
    require(fixture.log.empty(), "a legacy manifest with intact artifacts skips the stages");
    for (const StageRecord& record : resumed.records) {
        require(record.status == StageStatus::skipped, "legacy stages are skipped");
        require(record.artifactSha256.size() == record.artifacts.size(),
                "a legacy skip records the missing artifact hashes");
        require(record.artifactHashOrigin == "legacy-existence",
                "a same-path legacy skip is marked existence-only, not producer-verified");
    }
    const std::string upgraded = readFile(fixture.run / "manifest.json");
    require(contains(upgraded, "\"schema_version\":2"),
            "the first legacy resume upgrades the manifest schema");
    require(contains(upgraded, "\"artifact_sha256\""),
            "the first legacy resume records artifact hashes");
    require(contains(upgraded, "\"artifact_hash_origin\":\"legacy-existence\""),
            "the upgraded manifest distinguishes existence-only hashes");
    require(contains(upgraded, "legacy manifest artifact hashes recorded"),
            "the record explains the one-time hash upgrade");
}

void testLegacyRelocationRejectsExistenceOnly()
{
    Fixture fixture("legacy-relocation-refused");
    std::vector<Stage> stages;
    stages.push_back(fixture.stage("load", {}, {"load.json"}));
    stages.push_back(fixture.stage("depth", {"load"}, {"depth.bin"}));
    stages.push_back(fixture.stage("fuse", {"depth"}, {"field.bin"}));
    require(arcmesh::app::runPipeline(stages, fixture.options).ok, "the first run has to finish");
    writeFile(fixture.run / "depth.bin", "valid-looking-tampered-depth");
    writeFile(fixture.run / "manifest.json",
              "{\"schema_version\":1,\"run\":{\"directory\":\"" +
                  (fixture.run.parent_path() / "different-run-root").generic_string() +
                  "\"},\"stages\":["
                  "{\"name\":\"load\",\"status\":\"succeeded\",\"fingerprint\":\"load:v1\","
                  "\"artifacts\":[\"load.json\"]},"
                  "{\"name\":\"depth\",\"status\":\"succeeded\",\"fingerprint\":\"depth:v1\","
                  "\"artifacts\":[\"depth.bin\"]},"
                  "{\"name\":\"fuse\",\"status\":\"succeeded\",\"fingerprint\":\"fuse:v1\","
                  "\"artifacts\":[\"field.bin\"]}]}");
    fixture.log.clear();

    const PipelineResult resumed = arcmesh::app::runPipeline(stages, fixture.options);
    require(resumed.ok, "the relocated legacy run recomputes successfully");
    require(fixture.log.size() == 3, "a moved schema-1 run cannot skip existence-only stages");
    require(requireRecord(resumed, "depth").status == StageStatus::succeeded,
            "the depth stage recomputes instead of accepting the tampered legacy artifact");
    require(contains(requireRecord(resumed, "load").detail, "moved"),
            "the first stage records the cross-path legacy limitation");
    require(readFile(fixture.run / "depth.bin") == "depth",
            "the recomputed artifact replaces the tampered bytes");
    require(requireManifestRecord(fixture.run, "depth").artifactHashOrigin == "producer",
            "recomputed artifacts are producer-verified");
}

void testLegacySamePathStampCannotLaunderRelocation()
{
    Fixture fixture("legacy-same-path-then-moved");
    std::vector<Stage> stages;
    stages.push_back(fixture.stage("load", {}, {"load.json"}));
    stages.push_back(fixture.stage("depth", {"load"}, {"depth.bin"}));
    stages.push_back(fixture.stage("fuse", {"depth"}, {"field.bin"}));
    require(arcmesh::app::runPipeline(stages, fixture.options).ok, "the first run has to finish");
    writeFile(fixture.run / "depth.bin", "tampered-before-first-legacy-resume");
    writeFile(fixture.run / "manifest.json",
              "{\"schema_version\":1,\"run\":{\"directory\":\"" +
                  fixture.run.generic_string() +
                  "\"},\"stages\":["
                  "{\"name\":\"load\",\"status\":\"succeeded\",\"fingerprint\":\"load:v1\","
                  "\"artifacts\":[\"load.json\"]},"
                  "{\"name\":\"depth\",\"status\":\"succeeded\",\"fingerprint\":\"depth:v1\","
                  "\"artifacts\":[\"depth.bin\"]},"
                  "{\"name\":\"fuse\",\"status\":\"succeeded\",\"fingerprint\":\"fuse:v1\","
                  "\"artifacts\":[\"field.bin\"]}]}");
    fixture.log.clear();
    const PipelineResult same = arcmesh::app::runPipeline(stages, fixture.options);
    require(same.ok && fixture.log.empty(), "same-path legacy existence reuse is preserved");
    const StageRecord& stamped = requireManifestRecord(fixture.run, "depth");
    require(stamped.artifactHashOrigin == "legacy-existence",
            "the first legacy skip stamps hashes as existence-only, not producer");
    require(std::filesystem::path(stamped.manifestRunDirectory).is_absolute(),
            "the upgraded manifest anchors the run directory instead of a relative name");
    {
        std::error_code anchorError;
        require(std::filesystem::equivalent(stamped.manifestRunDirectory, fixture.run, anchorError) &&
                    !anchorError,
                "the anchored run directory names the same filesystem object");
    }

    const std::filesystem::path movedRun = fixture.run.parent_path() / "legacy-moved-run";
    std::error_code error;
    std::filesystem::remove_all(movedRun, error);
    std::filesystem::create_directories(movedRun, error);
    std::filesystem::copy(fixture.run, movedRun,
                          std::filesystem::copy_options::recursive |
                              std::filesystem::copy_options::overwrite_existing,
                          error);
    require(!error, "the legacy run can be copied");
    PipelineOptions movedOptions = fixture.options;
    movedOptions.runDirectory = movedRun;
    fixture.log.clear();
    const PipelineResult moved = arcmesh::app::runPipeline(stages, movedOptions);
    require(moved.ok, "the copied legacy run recomputes successfully");
    require(fixture.log.size() == 3,
            "existence-only hashes cannot be used for cross-path reuse");
    require(requireRecord(moved, "depth").status == StageStatus::succeeded,
            "the copied legacy depth stage recomputes");
    require(contains(requireRecord(moved, "load").detail, "not producer-verified"),
            "the first stage distinguishes existence-only provenance");
    require(readFile(movedRun / "depth.bin") == "depth",
            "the copied run's tampered depth is replaced by a producer run");
}

void testResumeRerunsChangedFingerprint()
{
    Fixture fixture("resume-fingerprint");
    std::vector<Stage> stages;
    stages.push_back(fixture.stage("load", {}, {"load.json"}));
    stages.push_back(fixture.stage("depth", {"load"}, {"depth.bin"}));

    require(arcmesh::app::runPipeline(stages, fixture.options).ok, "the first run has to finish");
    fixture.log.clear();
    stages[1].fingerprint = "depth:v2";

    const PipelineResult second = arcmesh::app::runPipeline(stages, fixture.options);
    require(second.ok, "the re-tuned run has to finish");
    require(requireRecord(second, "load").status == StageStatus::skipped, "load is untouched");
    require(requireRecord(second, "depth").status == StageStatus::succeeded,
            "a stage whose inputs changed has to run again");
    require(contains(requireRecord(second, "depth").detail, "inputs changed"),
            "the record says the inputs changed");
    require(fixture.log.size() == 1, "only the stage with new inputs ran");
}

void testResumeDisabled()
{
    Fixture fixture("no-resume");
    std::vector<Stage> stages;
    stages.push_back(fixture.stage("load", {}, {"load.json"}));
    stages.push_back(fixture.stage("depth", {"load"}, {"depth.bin"}));

    require(arcmesh::app::runPipeline(stages, fixture.options).ok, "the first run has to finish");
    fixture.log.clear();
    fixture.options.resume = false;

    const PipelineResult second = arcmesh::app::runPipeline(stages, fixture.options);
    require(second.ok, "the second run has to finish");
    require(fixture.log.size() == 2, "without resume every stage runs again");
    require(requireRecord(second, "load").status == StageStatus::succeeded,
            "nothing is skipped when resume is off");
}

void testBudgetRefusesStageThatWouldExceedIt()
{
    Fixture fixture("budget-seconds");
    fixture.options.budgetSeconds = 0.2;

    std::vector<Stage> stages;
    Stage cheap = fixture.stage("load", {}, {"load.json"});
    cheap.estimatedSeconds = 0.001;
    stages.push_back(std::move(cheap));
    Stage expensive = fixture.stage("depth", {"load"}, {"depth.bin"});
    expensive.estimatedSeconds = 600.0;
    stages.push_back(std::move(expensive));
    stages.push_back(fixture.stage("fuse", {"depth"}, {"field.bin"}));

    const PipelineResult result = arcmesh::app::runPipeline(stages, fixture.options);
    require(!result.ok, "a run that could not start a stage did not succeed");
    require(result.budgetExhausted, "the report says the budget stopped the run");
    require(result.failedStage == "depth", "the report names the stage that was refused");
    require(contains(result.failureReason, "budget"), "the reason says it was the budget");
    require(contains(result.failureReason, "600"), "the reason quotes the predicted cost");
    require(contains(result.nextStep, "--budget-seconds"), "the next step says how to raise it");
    require(requireRecord(result, "load").status == StageStatus::succeeded,
            "the stage that fit ran");
    require(requireRecord(result, "depth").status == StageStatus::notStarted,
            "the stage that would have broken the budget did not start");
    require(requireRecord(result, "fuse").status == StageStatus::notStarted,
            "the stage after it is not started either");
    require(fixture.log.size() == 1, "the expensive body never ran");
    require(!fileExists(fixture.run / "depth.bin"), "the refused stage wrote nothing");

    // The decision has to be in the manifest: a run that stops for budget and leaves no
    // record of why looks like a run that crashed.
    const StageRecord recorded = requireManifestRecord(fixture.run, "depth");
    require(recorded.status == StageStatus::notStarted, "the manifest records the refusal");
    require(contains(recorded.message, "budget"), "the manifest records the budget reason");
    require(contains(readFile(fixture.run / "manifest.json"), "\"budget_exhausted\":true"),
            "the manifest's run block records the exhausted budget");
}

void testMemoryBudget()
{
    {
        Fixture fixture("budget-memory-predicted");
        fixture.options.budgetBytes = 1u * 1024u * 1024u;
        std::vector<Stage> stages;
        Stage cheap = fixture.stage("load", {}, {"load.json"});
        cheap.estimatedBytes = 64u * 1024u;
        stages.push_back(std::move(cheap));
        Stage heavy = fixture.stage("depth", {"load"}, {"depth.bin"});
        heavy.estimatedBytes = 8u * 1024u * 1024u;
        stages.push_back(std::move(heavy));

        const PipelineResult result = arcmesh::app::runPipeline(stages, fixture.options);
        require(!result.ok, "a stage over the memory ceiling is refused");
        require(result.budgetExhausted, "the report says the budget stopped the run");
        require(contains(result.failureReason, "memory ceiling"),
                "the reason names the memory ceiling");
        require(requireRecord(result, "depth").status == StageStatus::notStarted,
                "the heavy stage did not start");
        require(fixture.log.size() == 1, "the heavy body never ran");
    }
    {
        // A measured overrun stops the run after the stage that broke it: the ceiling has
        // already been passed, and the next stage would pass it further.
        Fixture fixture("budget-memory-measured");
        fixture.options.budgetBytes = 1u * 1024u * 1024u;
        std::vector<Stage> stages;
        Stage heavy = fixture.stage("load", {}, {"load.json"});
        heavy.body = [&fixture](StageContext& context) {
            fixture.log.push_back("load");
            writeFile(context.runDirectory / "load.json", "load");
            StageOutcome outcome;
            outcome.ok = true;
            outcome.peakBytes = 4u * 1024u * 1024u;
            return outcome;
        };
        stages.push_back(std::move(heavy));
        stages.push_back(fixture.stage("depth", {"load"}, {"depth.bin"}));

        const PipelineResult result = arcmesh::app::runPipeline(stages, fixture.options);
        require(!result.ok, "a measured overrun fails the run");
        require(result.budgetExhausted, "the report says the budget stopped the run");
        require(requireRecord(result, "load").status == StageStatus::succeeded,
                "the stage that ran is still recorded as having run");
        require(requireRecord(result, "depth").status == StageStatus::notStarted,
                "the next stage is not started");
        require(fileExists(fixture.run / "load.json"), "the artifact of the run stage is kept");
    }
}

void testManifestRoundTrip()
{
    Fixture fixture("roundtrip");
    std::vector<Stage> stages;
    Stage first = fixture.stage("load", {}, {"model.json"});
    first.fingerprint = "model:sha256=abc";
    stages.push_back(std::move(first));
    Stage second = fixture.stage("depth", {"load"}, {"depth/1.depth", "depth/2.depth"});
    second.fingerprint = "";
    second.body = [&fixture](StageContext& context) {
        fixture.log.push_back("depth");
        for (const std::filesystem::path& artifact : context.artifacts) {
            writeFile(context.runDirectory / artifact, "depth");
        }
        context.detail = "q=0.9";
        StageOutcome outcome;
        outcome.ok = true;
        outcome.peakBytes = 123456;
        return outcome;
    };
    stages.push_back(std::move(second));

    const PipelineResult result = arcmesh::app::runPipeline(stages, fixture.options);
    require(result.ok, "the run has to finish before its manifest is read");

    const std::vector<StageRecord> records = arcmesh::app::readManifest(fixture.run);
    require(records.size() == 2, "both records come back");
    require(records[0].name == "load", "names come back in order");
    require(records[0].status == StageStatus::succeeded, "status comes back");
    require(records[0].fingerprint == "model:sha256=abc", "the fingerprint comes back");
    require(records[0].artifacts.size() == 1 &&
                records[0].artifacts[0] == std::filesystem::path("model.json"),
            "artifact paths come back");
    require(records[1].fingerprint.empty(), "an empty fingerprint stays empty");
    require(records[1].artifacts.size() == 2, "a nested artifact list comes back whole");
    require(records[1].detail == "q=0.9", "the stage detail comes back");
    require(records[1].peakBytes == 123456, "the measured peak comes back");
    require(records[1].seconds > 0.0, "the measured duration comes back");
    require(records[0].artifactSha256.size() == 1 &&
                records[0].artifactSha256[0].size() == 64,
            "artifact hashes come back for the model artifact");
    require(records[0].artifactSha256[0] ==
                arcmesh::app::artifacts::fileSha256(fixture.run / "model.json"),
            "the streaming artifact hash agrees with the whole-file hash");
    require(records[1].artifactSha256.size() == 2,
            "a nested artifact list comes back with both hashes");
    require(records[1].manifestSchema == 2, "the hashed manifest schema comes back");
    require(contains(readFile(fixture.run / "manifest.json"), "\"schema_version\":2"),
            "the manifest states its schema version");
    require(contains(readFile(fixture.run / "manifest.json"), "\"artifact_sha256\""),
            "the manifest records artifact hashes");

    // Malformed input is not an error: it means nothing has been done.
    writeFile(fixture.run / "manifest.json", "{ \"schema_version\": 1, \"stages\": [");
    require(arcmesh::app::readManifest(fixture.run).empty(),
            "a truncated manifest means nothing has been done");
    writeFile(fixture.run / "manifest.json", "{\"schema_version\":99,\"stages\":[]}");
    require(arcmesh::app::readManifest(fixture.run).empty(),
            "a manifest from a newer schema is refused rather than guessed at");
    removeFile(fixture.run / "manifest.json");
    require(arcmesh::app::readManifest(fixture.run).empty(),
            "a missing manifest means nothing has been done");
    require(arcmesh::app::readManifest(fixture.run / "does-not-exist").empty(),
            "a missing run directory means nothing has been done");
}

void testSkippedRecordsKeepTheirNumbers()
{
    Fixture fixture("skip-numbers");
    std::vector<Stage> stages;
    stages.push_back(fixture.stage("load", {}, {"load.json"}));
    stages.push_back(fixture.stage("depth", {"load"}, {"depth.bin"}));

    const PipelineResult first = arcmesh::app::runPipeline(stages, fixture.options);
    require(first.ok, "the first run has to finish");
    const double firstSeconds = requireRecord(first, "depth").seconds;
    require(firstSeconds > 0.0, "the first run measured a duration");

    const PipelineResult second = arcmesh::app::runPipeline(stages, fixture.options);
    require(second.ok, "the resumed run has to finish");
    require(requireRecord(second, "depth").status == StageStatus::skipped, "depth is skipped");
    require(requireRecord(second, "depth").seconds == firstSeconds,
            "a skipped stage keeps the duration it took the first time");

    const std::vector<StageRecord> records = arcmesh::app::readManifest(fixture.run);
    require(records.size() == 2, "the manifest of the resumed run still holds both records");
    require(records[1].seconds == firstSeconds, "the manifest keeps the measured duration");
    const std::string text = readFile(fixture.run / "manifest.json");
    require(contains(text, "\"skipped\":2"), "the totals count the skipped stages");
    require(contains(text, "\"ok\":true"), "the run block records that the run is complete");
}

// ---------------------------------------------------------------------------------------
// Voxel sizing: the two-pixel rule, and the block ceiling that can override it.
// ---------------------------------------------------------------------------------------

// A pinhole camera at the origin looking down +z: 100 pixels per unit at unit depth.
[[nodiscard]] arcmesh::Camera planeCamera()
{
    arcmesh::Camera camera;
    camera.width = 128;
    camera.height = 96;
    camera.intrinsics.fx = 100.0;
    camera.intrinsics.fy = 100.0;
    camera.intrinsics.cx = 64.0;
    camera.intrinsics.cy = 48.0;
    return camera;
}

// Depth maps of a flat 0.64 x 0.64 plane at depth 1: one surface, seen straight on, so the
// block count is a function of the voxel size and the plane's area alone.
[[nodiscard]] std::vector<arcmesh::SweepPixel> planePixels(const arcmesh::Camera& camera)
{
    std::vector<arcmesh::SweepPixel> pixels(static_cast<std::size_t>(camera.width) * camera.height);
    for (std::uint32_t y = 16; y < 80; ++y) {
        for (std::uint32_t x = 32; x < 96; ++x) {
            arcmesh::SweepPixel& pixel = pixels[static_cast<std::size_t>(y) * camera.width + x];
            pixel.depth = 1.0;
            pixel.inverseDepth = 1.0;
            pixel.valid = true;
        }
    }
    return pixels;
}

// A number as the warning prints it, so the assertion is about the text a reader sees.
[[nodiscard]] std::string shown(double value)
{
    std::ostringstream text;
    text << std::setprecision(9) << value;
    return text.str();
}

void testSupportedResolutionScale()
{
    // The supported working grid is 512x512; auto spends source resolution up to it
    // and never below the explicit 0.25 default.
    require(surface::supportedResolutionScale(512, 512) == 1.0,
            "a 512px source is already on the supported grid");
    require(surface::supportedResolutionScale(256, 256) == 1.0,
            "auto does not upsample a smaller source");
    require(std::abs(surface::supportedResolutionScale(1024, 1024) - 0.5) < 1e-12,
            "a 1024px source resolves to half the linear resolution");
    require(std::abs(surface::supportedResolutionScale(1024, 512) -
                     std::sqrt(0.5)) < 1e-12,
            "the policy uses the source area, so non-square sources scale on area");
    require(surface::supportedResolutionScale(2048, 2048) == 0.25,
            "a 2048px source hits the explicit floor");
    require(surface::supportedResolutionScale(4096, 4096) == 0.25,
            "auto never goes below the explicit default");
    require(surface::supportedResolutionScale(0, 0) == 1.0,
            "a missing source size falls back to the source resolution, never zero");
    require(surface::supportedResolutionScale(1024, 1024) ==
                surface::supportedResolutionScale(1024, 1024),
            "the policy is deterministic");
}

void testVoxelCeiling()
{
    const arcmesh::Camera camera = planeCamera();
    const std::vector<arcmesh::SweepPixel> pixels = planePixels(camera);
    const std::vector<surface::DepthMap> maps{
        surface::DepthMap{camera, pixels.data(), pixels.size()}};
    const double focal = 0.5 * (camera.intrinsics.fx + camera.intrinsics.fy);

    // The rule: two source pixels at the mean depth of the range.
    const double derived = surface::deriveVoxelSize(focal, 1.0, 1.0);
    require(std::abs(derived - 0.02) < 1e-12, "two pixels at unit depth with focal 100");
    const std::uint64_t atDerived = surface::surfaceBlockCount(maps, derived);
    require(atDerived > 1, "the plane allocates blocks at the derived size");
    require(atDerived < surface::defaultBlockCeiling,
            "the fixture sits under the production ceiling, so its own ceiling is the one that trips");

    // Boundary case, one block below the derived count: the derived size has to be coarsened.
    const std::uint64_t tightCeiling = atDerived - 1;
    const surface::VoxelPlan tight =
        surface::planVoxelSize(maps, focal, 1.0, 1.0, 0.0, tightCeiling);
    require(tight.coarsened, "a derived size over the ceiling is coarsened");
    require(tight.derived == derived, "the plan reports the size the rule asked for");
    require(tight.blocksAtDerived == atDerived, "the plan reports the count at the derived size");
    require(tight.blocksAtDerived > tight.ceiling, "the fixture really did trip the ceiling");
    require(tight.ceiling == tightCeiling, "the plan states the ceiling it enforced");
    require(tight.voxelSize > tight.derived, "coarsening means a larger voxel");
    require(tight.blocks <= tight.ceiling, "the planned size fits under the ceiling");
    require(surface::surfaceBlockCount(maps, tight.voxelSize) == tight.blocks,
            "the reported count is the allocator's, not a formula");

    // The warning has to carry the four numbers a reader needs to check the decision.
    require(!tight.warning.empty(), "a coarsened size is not silent");
    require(contains(tight.warning, "ceiling"), "the warning names the reason");
    require(contains(tight.warning, std::to_string(tightCeiling)), "the warning names the ceiling");
    require(contains(tight.warning, std::to_string(atDerived)),
            "the warning names the count at the derived size");
    require(contains(tight.warning, std::to_string(tight.blocks)),
            "the warning names the count it fits under");
    require(contains(tight.warning, shown(derived)), "the warning names the derived size");
    require(contains(tight.warning, shown(tight.voxelSize)), "the warning names the size it uses");
    require(contains(tight.warning, "--voxel"), "the warning says how to choose a size instead");

    // Same depth maps, same ceiling, same answer: a resume must fuse at the size the cold run did.
    const surface::VoxelPlan again =
        surface::planVoxelSize(maps, focal, 1.0, 1.0, 0.0, tightCeiling);
    require(again.voxelSize == tight.voxelSize, "the coarsened size is deterministic");
    require(again.warning == tight.warning, "the warning text is deterministic");

    // Just under the ceiling: the derived size stands, and nothing is said about it.
    const surface::VoxelPlan fits = surface::planVoxelSize(maps, focal, 1.0, 1.0, 0.0, atDerived);
    require(!fits.coarsened, "a ceiling exactly at the derived count does not coarsen");
    require(fits.warning.empty(), "an untouched size has no warning");
    require(fits.voxelSize == fits.derived, "the derived size is used as it stands");
    require(fits.blocks == atDerived, "the count is the one the allocator gave");

    // The production ceiling leaves the same depth maps alone, which is the path real runs take.
    const surface::VoxelPlan production = surface::planVoxelSize(maps, focal, 1.0, 1.0);
    require(production.ceiling == surface::defaultBlockCeiling,
            "the default ceiling is the production one");
    require(!production.coarsened && production.voxelSize == production.derived,
            "a small field keeps the derived size");

    // An explicit request is honoured even above the ceiling: the operator named that size.
    const surface::VoxelPlan requested = surface::planVoxelSize(maps, focal, 1.0, 1.0, 0.05, 1);
    require(requested.voxelSize == 0.05, "an explicit --voxel is used as given");
    require(!requested.coarsened, "an explicit --voxel is not called a coarsening");
    require(requested.warning.empty(), "an explicit --voxel needs no warning");
    require(requested.blocks == 0,
            "an explicit size is not measured here: the field it fuses reports its own count");
    require(requested.blocksAtDerived == atDerived,
            "the derived size is still measured, because the ceiling question is still asked");
}

// W30 fast deterministic regression: the robust sparse-depth range decides
// the automatic voxel size (`deriveVoxelSize` is two pixels at the mean
// range depth), so a poisoned range poisons the field before any sweep runs.
// Isolated far outliers in a minority of views must be fenced out of the
// global range (and therefore out of the voxel), while a far layer seen by
// every view is supported depth extent and must survive into both.
void testRobustRangeVoxelEffect()
{
    const double focal = 512.0; // the W29 reserved capture's mean focal
    const auto summarize = [](const std::vector<double>& depths) {
        return arcmesh::summarizeDepths(depths);
    };
    const auto legacyRange = [](const arcmesh::DepthSummary& summary) {
        const double span = summary.q95 - summary.q05;
        return std::pair<double, double>{
            std::max(summary.q05 - 0.1 * span, arcmesh::minimumCameraDepth),
            summary.q95 + 0.1 * span};
    };

    // W29 shape: a 6.47-6.53 core plus a >5% near-degenerate far tail, in
    // views 8 and 9 of 32; the other thirty views are the clean object core.
    std::vector<double> contaminated;
    for (int i = 0; i < 100; ++i) {
        contaminated.push_back(6.47 + 0.06 * static_cast<double>(i) / 99.0);
    }
    for (int i = 0; i < 73; ++i) {
        contaminated.push_back(10.0 + 90.0 * static_cast<double>(i) / 72.0);
    }
    for (int i = 0; i < 38; ++i) {
        contaminated.push_back(1000.0 + 2764.0 * static_cast<double>(i) / 37.0);
    }
    const arcmesh::DepthSummary contaminatedSummary = summarize(contaminated);
    require(contaminatedSummary.q95 > 1000.0, "the isolated tail must reach q95");

    std::vector<arcmesh::DepthSummary> isolated;
    for (int view = 0; view < 32; ++view) {
        if (view == 7 || view == 8) {
            isolated.push_back(contaminatedSummary);
            continue;
        }
        std::vector<double> depths;
        for (int i = 0; i < 40; ++i) {
            depths.push_back(6.4 + 0.8 * static_cast<double>(i) / 39.0);
        }
        isolated.push_back(summarize(depths));
    }
    const arcmesh::DepthConsensus consensus = arcmesh::depthConsensus(isolated);
    require(!consensus.weak, "thirty clean views carry the consensus");
    require(consensus.retainedHighViews == 30,
            "only the two isolated-outlier views leave the high pool");
    require(consensus.globalMax < 10.0, "the far tail must not set the global max");

    const auto [legacyMin, legacyMax] = legacyRange(contaminatedSummary);
    const double legacyVoxel = surface::deriveVoxelSize(focal, legacyMin, legacyMax);
    const double robustVoxel =
        surface::deriveVoxelSize(focal, consensus.globalMin, consensus.globalMax);
    require(legacyVoxel > 5.0, "the legacy range derives the W29-scale voxel");
    require(robustVoxel < 0.05, "the robust range keeps the voxel at object scale");
    require(legacyVoxel > 100.0 * robustVoxel,
            "isolated outliers must not inflate the automatic voxel size");
    require(arcmesh::depthConsensus(isolated).globalMax == consensus.globalMax,
            "the consensus is deterministic");

    // Supported layer: every view sees the same far surface, so the high
    // pool is legitimately far and the fence must keep it.
    const auto layeredSummaries = [&summarize](bool withLayer) {
        std::vector<arcmesh::DepthSummary> summaries;
        for (int view = 0; view < 6; ++view) {
            std::vector<double> depths;
            for (int i = 0; i < 50; ++i) {
                depths.push_back(6.5 + 0.4 * static_cast<double>(i) / 49.0);
            }
            if (withLayer) {
                for (int i = 0; i < 8; ++i) {
                    depths.push_back(50.0);
                }
            }
            summaries.push_back(summarize(depths));
        }
        return summaries;
    };
    const arcmesh::DepthConsensus layered =
        arcmesh::depthConsensus(layeredSummaries(true));
    const arcmesh::DepthConsensus objectOnly =
        arcmesh::depthConsensus(layeredSummaries(false));
    require(!layered.weak && layered.globalMax >= 45.0,
            "a far layer seen by every view survives the fence");
    require(objectOnly.globalMax < 10.0, "the object-only control stays near");
    const double layeredVoxel =
        surface::deriveVoxelSize(focal, layered.globalMin, layered.globalMax);
    const double objectVoxel =
        surface::deriveVoxelSize(focal, objectOnly.globalMin, objectOnly.globalMax);
    require(layeredVoxel > 3.0 * objectVoxel,
            "supported far extent widens the automatic voxel; pruning it would not");
}

template <class Action>
void run(std::string_view name, Action action)
{
    action();
    std::cout << "PASS " << name << '\n';
}

} // namespace

void testConsistencyVotes()
{
    using surface::ConsistencyVote;
    using surface::classifyConsistencyVote;
    const double tol = 3.4760938241;
    // agreement within tolerance, both directions
    require(classifyConsistencyVote(600.0, 601.0, tol) == ConsistencyVote::Agreement,
            "within tol is agreement");
    require(classifyConsistencyVote(600.0, 600.0 - tol, tol) == ConsistencyVote::Agreement,
            "lower edge of tol is agreement");
    // nearer sample: possible occlusion, never agreement
    require(classifyConsistencyVote(600.0, 590.0, tol) == ConsistencyVote::Occluded,
            "significantly nearer neighbor is possible occlusion");
    // farther sample: visible depth mismatch (true contradiction)
    require(classifyConsistencyVote(600.0, 610.0, tol) == ConsistencyVote::Mismatch,
            "significantly farther neighbor is a visible mismatch");
    // boundary: exactly one tol apart is agreement, just beyond is not
    require(classifyConsistencyVote(600.0, 600.0 + tol, tol) == ConsistencyVote::Agreement,
            "exactly tol apart is agreement");
    require(classifyConsistencyVote(600.0, 600.0 + tol + 1e-9, tol) == ConsistencyVote::Mismatch,
            "just beyond tol farther is mismatch");

    // local plane-spacing allowance: max(fallback, z^2 * (1/zmin - 1/zmax) / (planes-1))
    using surface::consistencyLocalPlaneTol;
    const double fb = 3.4760938241;
    // z=600, range [345.06, 909.70], 64 planes -> spacing ~10.28 mm > fallback
    const double near = consistencyLocalPlaneTol(600.0, 345.0597039263788, 909.7028558059077, 64, fb);
    require(std::abs(near - 10.27879520325963) < 1e-6, "local spacing at z=600 is ~10.28 mm");
    // near the near bound the spacing is below the fallback -> fallback wins
    const double nearMin = consistencyLocalPlaneTol(345.06, 345.0597039263788, 909.7028558059077, 64, fb);
    require(nearMin == fb, "spacing under fallback returns the fallback");
    // degenerate / invalid inputs never inflate the tolerance
    require(consistencyLocalPlaneTol(600.0, 0.0, 909.7, 64, fb) == fb, "zero zmin falls back");
    require(consistencyLocalPlaneTol(600.0, 909.7, 345.06, 64, fb) == fb, "inverted range falls back");
    require(consistencyLocalPlaneTol(600.0, 100.0, 100.0, 64, fb) == fb, "empty range falls back");
    require(consistencyLocalPlaneTol(600.0, 100.0, 200.0, 1, fb) == fb, "planes<2 falls back");
    require(consistencyLocalPlaneTol(-5.0, 100.0, 200.0, 64, fb) == fb, "non-positive z falls back");
    require(consistencyLocalPlaneTol(NAN, 100.0, 200.0, 64, fb) == fb, "NaN z falls back");
    require(consistencyLocalPlaneTol(600.0, NAN, 200.0, 64, fb) == fb, "NaN range falls back");
}

void testConsistencyCovisible()
{
    // W33 denominator-aware candidate through the actual voting seam.
    // Reference centre at the origin; centreTol = 2 (2x voxel in the same
    // native units). Distinct centres below are far apart relative to tol.
    using surface::ConsistencyDecisionReason;
    using surface::ConsistencyVote;
    using surface::ConsistencyVoteRecord;
    using surface::decideConsistencyVotes;
    const arcmesh::Vec3 ref{0.0, 0.0, 0.0};
    const arcmesh::Vec3 a{100.0, 0.0, 0.0};
    const arcmesh::Vec3 b{0.0, 100.0, 0.0};
    const arcmesh::Vec3 c{0.0, 0.0, 100.0};
    const arcmesh::Vec3 dd{100.0, 100.0, 100.0};
    const arcmesh::Vec3 e{-100.0, 100.0, 0.0};
    const arcmesh::Vec3 f{-100.0, -100.0, 0.0};
    const double centreTol = 2.0;
    const std::uint64_t minAgree = 3;
    auto decide = [&](const std::vector<ConsistencyVoteRecord>& votes) {
        return decideConsistencyVotes(votes, ref, centreTol, minAgree);
    };
    auto rec = [](ConsistencyVote vote, const arcmesh::Vec3& centre) {
        return ConsistencyVoteRecord{vote, centre};
    };
    auto sameDecision = [](const auto& left, const auto& right) {
        return left.keep == right.keep && left.legacyKeep == right.legacyKeep &&
               left.admittedByCandidate == right.admittedByCandidate &&
               left.reason == right.reason && left.agreeViews == right.agreeViews &&
               left.mismatchViews == right.mismatchViews &&
               left.agreeCentres == right.agreeCentres &&
               left.mismatchCentres == right.mismatchCentres &&
               left.decisiveCentres == right.decisiveCentres &&
               left.supportingCentresInclRef == right.supportingCentresInclRef &&
               left.supportingCentresExclRef == right.supportingCentresExclRef;
    };

    // Baseline semantics preserved: legacy keeps are never stripped, even
    // with outnumbered distinct-centre mismatches.
    {
        const auto d = decide({rec(ConsistencyVote::Agreement, a),
                               rec(ConsistencyVote::Agreement, b),
                               rec(ConsistencyVote::Agreement, c),
                               rec(ConsistencyVote::Mismatch, dd),
                               rec(ConsistencyVote::Mismatch, e)});
        require(d.legacyKeep && d.keep && !d.admittedByCandidate &&
                    d.reason == ConsistencyDecisionReason::LegacyKeep,
                "legacy keep preserved with outnumbered mismatches");
        require(d.agreeCentres == 3 && d.mismatchCentres == 2 &&
                    d.supportingCentresInclRef == 4 && d.supportingCentresExclRef == 3,
                "legacy fixture centre counts");
    }
    {
        const auto d = decide({rec(ConsistencyVote::Agreement, a),
                               rec(ConsistencyVote::Agreement, b),
                               rec(ConsistencyVote::Agreement, c),
                               rec(ConsistencyVote::Mismatch, dd),
                               rec(ConsistencyVote::Mismatch, e),
                               rec(ConsistencyVote::Mismatch, f)});
        require(!d.legacyKeep && !d.keep &&
                    d.reason == ConsistencyDecisionReason::RejectMismatchVeto,
                "agree not greater than mismatch is rejected and vetoed");
    }

    // Scarce co-visibility: one decisive agreeing centre among many
    // missing/occluded/discontinuous neighbours (None/Occluded abstain).
    {
        const auto d = decide({rec(ConsistencyVote::Agreement, a),
                               rec(ConsistencyVote::Occluded, b),
                               rec(ConsistencyVote::Occluded, c),
                               rec(ConsistencyVote::None, dd),
                               rec(ConsistencyVote::None, e),
                               rec(ConsistencyVote::None, f)});
        require(!d.legacyKeep && d.keep && d.admittedByCandidate &&
                    d.reason == ConsistencyDecisionReason::CandidateAdmit,
                "scarce unanimous corroboration is admitted");
        require(d.agreeCentres == 1 && d.mismatchCentres == 0 && d.decisiveCentres == 1 &&
                    d.supportingCentresInclRef == 2 && d.supportingCentresExclRef == 1 &&
                    d.decisiveAgreementFraction == 1.0,
                "scarce fixture denominator and support counts (incl/excl reference)");
    }
    // Two agreeing centres, still below the legacy view floor.
    {
        const auto d = decide({rec(ConsistencyVote::Agreement, a),
                               rec(ConsistencyVote::Agreement, b),
                               rec(ConsistencyVote::None, c)});
        require(d.keep && d.admittedByCandidate && d.agreeCentres == 2 &&
                    d.supportingCentresInclRef == 3,
                "two distinct agreeing centres admitted");
    }

    // Abundant contradictions veto a new admission.
    {
        const auto d = decide({rec(ConsistencyVote::Agreement, a),
                               rec(ConsistencyVote::Agreement, b),
                               rec(ConsistencyVote::Mismatch, c),
                               rec(ConsistencyVote::Mismatch, dd),
                               rec(ConsistencyVote::Mismatch, e)});
        require(!d.keep && d.reason == ConsistencyDecisionReason::RejectMismatchVeto &&
                    d.decisiveCentres == 5,
                "distinct-centre mismatch vetoes new admission");
    }

    // Missing data fabricates nothing: no decisive vote, no admission.
    {
        const auto d = decide({rec(ConsistencyVote::Occluded, a),
                               rec(ConsistencyVote::None, b),
                               rec(ConsistencyVote::None, c)});
        require(!d.keep && d.decisiveCentres == 0 &&
                    d.reason == ConsistencyDecisionReason::RejectNoSupport,
                "abstentions alone never support");
        const auto empty = decide({});
        require(!empty.keep && empty.supportingCentresInclRef == 1 &&
                    empty.reason == ConsistencyDecisionReason::RejectNoSupport,
                "isolated candidate with no other views is rejected");
    }

    // Repeated centres: revisits of one centre count once; revisits of the
    // reference centre are not independent support at all.
    {
        const auto d = decide({rec(ConsistencyVote::Agreement, a),
                               rec(ConsistencyVote::Agreement, a),
                               rec(ConsistencyVote::None, b)});
        require(d.keep && d.admittedByCandidate && d.agreeViews == 2 && d.agreeCentres == 1 &&
                    d.supportingCentresInclRef == 2,
                "repeated agreeing centre counts once (ref + that centre = 2)");
        const auto refRevisit = decide({rec(ConsistencyVote::Agreement, ref),
                                        rec(ConsistencyVote::Agreement, ref),
                                        rec(ConsistencyVote::None, a)});
        require(!refRevisit.keep && refRevisit.agreeCentres == 0 &&
                    refRevisit.supportingCentresInclRef == 1 &&
                    refRevisit.reason == ConsistencyDecisionReason::RejectNoSupport,
                "reference-centre revisits are not independent support");
    }
    // Same centre disagreeing with itself: centre counts as mismatch
    // (Mismatch > Agreement priority), in either vote order.
    {
        const std::vector<ConsistencyVoteRecord> votes{
            rec(ConsistencyVote::Agreement, a), rec(ConsistencyVote::Mismatch, a),
            rec(ConsistencyVote::Agreement, b)};
        const auto d = decide(votes);
        require(!d.keep && d.agreeCentres == 1 && d.mismatchCentres == 1 &&
                    d.reason == ConsistencyDecisionReason::RejectMismatchVeto,
                "same-centre conflict counts as a centre mismatch");
        std::vector<ConsistencyVoteRecord> reversed(votes.rbegin(), votes.rend());
        require(sameDecision(d, decide(reversed)), "same-centre conflict is order independent");
    }

    // Ordering: permuting the other views changes nothing.
    {
        const std::vector<ConsistencyVoteRecord> votes{
            rec(ConsistencyVote::Agreement, a), rec(ConsistencyVote::Agreement, b),
            rec(ConsistencyVote::Occluded, c), rec(ConsistencyVote::None, dd),
            rec(ConsistencyVote::None, e)};
        const auto forward = decide(votes);
        std::vector<ConsistencyVoteRecord> reversed(votes.rbegin(), votes.rend());
        require(sameDecision(forward, decide(reversed)), "vote order does not change the decision");
        require(forward.keep && forward.admittedByCandidate && forward.agreeCentres == 2,
                "ordering fixture admits on two distinct centres");
    }

    // Scale: uniform scaling of centres and tolerance changes nothing.
    {
        const std::vector<ConsistencyVoteRecord> votes{
            rec(ConsistencyVote::Agreement, a), rec(ConsistencyVote::Occluded, b),
            rec(ConsistencyVote::None, c)};
        const auto base = decide(votes);
        std::vector<ConsistencyVoteRecord> scaled;
        for (const auto& vote : votes) {
            scaled.push_back(rec(vote.vote, vote.centre * 1000.0));
        }
        const auto d = decideConsistencyVotes(scaled, ref * 1000.0, centreTol * 1000.0, minAgree);
        require(sameDecision(base, d), "uniform scale does not change the decision");
    }

    // CentreTol boundary: a centre exactly tol from the reference is the
    // reference centre; just beyond tol it is independent.
    {
        const arcmesh::Vec3 atTol{centreTol, 0.0, 0.0};
        const arcmesh::Vec3 beyondTol{centreTol + 1e-6, 0.0, 0.0};
        require(!decide({rec(ConsistencyVote::Agreement, atTol)}).keep,
                "centre at tol from reference is not independent");
        const auto d = decide({rec(ConsistencyVote::Agreement, beyondTol)});
        require(d.keep && d.admittedByCandidate, "centre beyond tol is independent support");
    }

    // False surface: a lone agreeing view contradicted by another centre,
    // and a lone agreeing view with a non-finite centre, never admit.
    {
        const auto contradicted = decide({rec(ConsistencyVote::Agreement, a),
                                          rec(ConsistencyVote::Mismatch, b)});
        require(!contradicted.keep &&
                    contradicted.reason == ConsistencyDecisionReason::RejectMismatchVeto,
                "contradicted single agreement is not support");
        const auto nanCentre = decide(
            {ConsistencyVoteRecord{ConsistencyVote::Agreement, {NAN, 0.0, 0.0}}});
        require(!nanCentre.keep && nanCentre.agreeCentres == 0 &&
                    nanCentre.reason == ConsistencyDecisionReason::RejectNoSupport,
                "non-finite centre never provides candidate support");
    }
}

void testConsistencyGeometricIndependence()
{
    // W34 geometric-independence candidate through the actual voting seam.
    // Reference centre at the origin, candidate point P on +Z at distance
    // 600 (native units), voxel 2.5 (the two-pixel rule at mean depth 600
    // with focal 480), centreTol = 2*voxel = 5. Expected half-widths below
    // are closed-form literals (0.5*D/focal)/sin(theta), asserted against
    // the seam, not recomputed by the rule under test.
    using surface::ConsistencyVote;
    using surface::decideConsistencyVotes;
    using surface::decideGeometricConsistencyVotes;
    using surface::geometricConditioningHalfWidth;
    using surface::GeometricConsistencyDecisionReason;
    using surface::GeometricConsistencyVoteRecord;
    const arcmesh::Vec3 ref{0.0, 0.0, 0.0};
    const arcmesh::Vec3 point{0.0, 0.0, 600.0};
    const double voxel = 2.5;
    const double centreTol = 5.0;
    const std::uint64_t minAgree = 3;
    const double focal = 480.0;
    auto centreAt = [&](double thetaDeg, double azimuthDeg) {
        const double theta = thetaDeg * 3.14159265358979323846 / 180.0;
        const double azimuth = azimuthDeg * 3.14159265358979323846 / 180.0;
        const arcmesh::Vec3 sightline{std::sin(theta) * std::cos(azimuth),
                                      std::sin(theta) * std::sin(azimuth), std::cos(theta)};
        return point - sightline * 600.0;
    };
    auto grecord = [](ConsistencyVote vote, const arcmesh::Vec3& centre, double f) {
        return GeometricConsistencyVoteRecord{vote, centre, f};
    };
    auto decide = [&](const std::vector<GeometricConsistencyVoteRecord>& votes) {
        return decideGeometricConsistencyVotes(votes, ref, point, centreTol, voxel, minAgree);
    };
    auto abstentions = [&]() {
        return std::vector<GeometricConsistencyVoteRecord>{
            grecord(ConsistencyVote::None, centreAt(80.0, 120.0), focal),
            grecord(ConsistencyVote::Occluded, centreAt(70.0, 200.0), focal),
            grecord(ConsistencyVote::None, centreAt(60.0, 300.0), focal)};
    };
    auto withAbstentions = [&](GeometricConsistencyVoteRecord first) {
        std::vector<GeometricConsistencyVoteRecord> votes{first};
        for (const auto& vote : abstentions()) {
            votes.push_back(vote);
        }
        return votes;
    };
    auto w33Admits = [&](const std::vector<GeometricConsistencyVoteRecord>& votes) {
        std::vector<surface::ConsistencyVoteRecord> plain;
        for (const auto& vote : votes) {
            plain.push_back({vote.vote, vote.centre});
        }
        return decideConsistencyVotes(plain, ref, centreTol, minAgree).admittedByCandidate;
    };

    // Closed-form conditioning literals.
    require(std::abs(geometricConditioningHalfWidth(point, ref, centreAt(45.0, 0.0), focal) -
                     0.8838834764831844) < 1e-12,
            "wide 45deg half-width is (0.5*600/480)/sin45");
    require(std::abs(geometricConditioningHalfWidth(point, ref, centreAt(90.0, 0.0), focal) - 0.625) <
                1e-12,
            "side 90deg half-width is half a pixel at D=600");
    require(std::abs(geometricConditioningHalfWidth(point, ref, centreAt(1.146, 0.0), focal) -
                     31.249781835065946) < 1e-6,
            "narrow 1.146deg half-width is ~31.25 (25x the 2*voxel budget/2.5 ratio scale)");
    require(!std::isfinite(geometricConditioningHalfWidth(point, ref, {0.0, 0.0, 1200.0}, focal)),
            "collinear opposite sightline has infinite half-width");

    // Narrow-baseline revisit: W33 admits the lone agreeing neighbour, the
    // geometric rule rejects it as not conditioned.
    {
        const auto votes = withAbstentions(grecord(ConsistencyVote::Agreement, centreAt(1.146, 0.0), focal));
        require(w33Admits(votes), "W33 admits lone narrow-baseline agreement (regression baseline)");
        const auto d = decide(votes);
        require(!d.keep && !d.legacyKeep && d.agreeCentres == 1 && d.conditionedCentres == 0 &&
                    d.reason == GeometricConsistencyDecisionReason::RejectNotConditioned,
                "narrow-baseline agreement is not independent corroboration");
        require(std::abs(d.bestRatio - 6.249956367013189) < 1e-6, "narrow best ratio literal");
    }
    // Two narrow agreeing views: still not conditioned.
    {
        std::vector<GeometricConsistencyVoteRecord> votes{
            grecord(ConsistencyVote::Agreement, centreAt(1.146, 0.0), focal),
            grecord(ConsistencyVote::Agreement, centreAt(2.0, 40.0), focal)};
        for (const auto& vote : abstentions()) {
            votes.push_back(vote);
        }
        require(w33Admits(votes), "W33 admits two narrow agreements");
        const auto d = decide(votes);
        require(!d.keep && d.conditionedCentres == 0 &&
                    d.reason == GeometricConsistencyDecisionReason::RejectNotConditioned,
                "two narrow agreements remain unconditioned");
    }
    // Coarse sampling: wide angle but a 60px focal cannot localize to 2 voxels.
    {
        const auto votes = withAbstentions(grecord(ConsistencyVote::Agreement, centreAt(45.0, 0.0), 60.0));
        require(w33Admits(votes), "W33 admits coarse wide agreement");
        const auto d = decide(votes);
        require(!d.keep && d.reason == GeometricConsistencyDecisionReason::RejectNotConditioned &&
                    std::abs(d.bestRatio - 1.4142135623730951) < 1e-9,
                "coarse-sampling wide agreement exceeds the 2*voxel localization budget");
    }
    // Collinear opposite sightline: distinct centre, degenerate triangulation.
    {
        const auto votes = withAbstentions(grecord(ConsistencyVote::Agreement, {0.0, 0.0, 1200.0}, focal));
        require(w33Admits(votes), "W33 admits collinear opposite agreement");
        const auto d = decide(votes);
        require(!d.keep && d.conditionedCentres == 0, "collinear sightline cannot corroborate");
    }
    // Valid scarce thin geometry: one moderate/wide/side agreeing neighbour
    // among abstentions is admitted (legacy rejects: one agreeing view).
    for (const double theta : {11.25, 45.0, 90.0}) {
        const auto votes = withAbstentions(grecord(ConsistencyVote::Agreement, centreAt(theta, 0.0), focal));
        const auto d = decide(votes);
        require(d.keep && d.admittedByCandidate && !d.legacyKeep && d.conditionedCentres == 1 &&
                    d.reason == GeometricConsistencyDecisionReason::CandidateAdmit,
                "scarce well-conditioned agreement admits");
    }
    // Mismatch veto and occlusion abstention.
    {
        std::vector<GeometricConsistencyVoteRecord> votes{
            grecord(ConsistencyVote::Agreement, centreAt(45.0, 0.0), focal),
            grecord(ConsistencyVote::Mismatch, centreAt(30.0, 90.0), focal)};
        for (const auto& vote : abstentions()) {
            votes.push_back(vote);
        }
        const auto d = decide(votes);
        require(!d.keep && d.mismatchCentres == 1 &&
                    d.reason == GeometricConsistencyDecisionReason::RejectMismatchVeto,
                "distinct-centre mismatch vetoes a conditioned admission");
        const auto occludedOnly = decide({grecord(ConsistencyVote::Occluded, centreAt(45.0, 0.0), focal),
                                          grecord(ConsistencyVote::None, centreAt(11.25, 0.0), focal)});
        require(!occludedOnly.keep &&
                    occludedOnly.reason == GeometricConsistencyDecisionReason::RejectNoSupport,
                "occluded/none views never fabricate support");
    }
    // Reference revisits are not independent; legacy keeps are never stripped.
    {
        const auto revisit = decide({grecord(ConsistencyVote::Agreement, ref, focal),
                                     grecord(ConsistencyVote::Agreement, ref, focal),
                                     grecord(ConsistencyVote::None, centreAt(45.0, 0.0), focal)});
        require(!revisit.keep && revisit.agreeCentres == 0 &&
                    revisit.reason == GeometricConsistencyDecisionReason::RejectNoSupport,
                "reference-centre revisits are not independent support");
        const auto legacy = decide({grecord(ConsistencyVote::Agreement, centreAt(1.146, 0.0), focal),
                                    grecord(ConsistencyVote::Agreement, centreAt(1.5, 30.0), focal),
                                    grecord(ConsistencyVote::Agreement, centreAt(2.5, 80.0), focal)});
        require(legacy.legacyKeep && legacy.keep && !legacy.admittedByCandidate &&
                    legacy.reason == GeometricConsistencyDecisionReason::LegacyKeep,
                "legacy keep preserved even when no neighbour is conditioned");
    }
    // Degenerate inputs never condition: non-finite point, zero focal, centre at P.
    {
        const auto votes = withAbstentions(grecord(ConsistencyVote::Agreement, centreAt(45.0, 0.0), focal));
        const auto nanPoint = decideGeometricConsistencyVotes(votes, ref, {NAN, 0.0, 600.0},
                                                              centreTol, voxel, minAgree);
        require(!nanPoint.keep, "non-finite candidate point never admits");
        const auto zeroFocal = decide(withAbstentions(grecord(ConsistencyVote::Agreement, centreAt(45.0, 0.0), 0.0)));
        require(!zeroFocal.keep && zeroFocal.conditionedCentres == 0, "zero focal never conditions");
        const auto atPoint = decide(withAbstentions(grecord(ConsistencyVote::Agreement, point, focal)));
        require(!atPoint.keep && atPoint.conditionedCentres == 0, "centre at the candidate point never conditions");
    }
    // Scale (x37, focal unchanged) and permutation invariance.
    {
        const auto votes = withAbstentions(grecord(ConsistencyVote::Agreement, centreAt(45.0, 0.0), focal));
        const auto base = decide(votes);
        std::vector<GeometricConsistencyVoteRecord> scaled;
        for (const auto& vote : votes) {
            scaled.push_back(grecord(vote.vote, vote.centre * 37.0, vote.focalPx));
        }
        const auto d = decideGeometricConsistencyVotes(scaled, ref * 37.0, point * 37.0,
                                                       centreTol * 37.0, voxel * 37.0, minAgree);
        require(d.keep == base.keep && d.admittedByCandidate == base.admittedByCandidate &&
                    std::abs(d.bestRatio - base.bestRatio) < 1e-12,
                "uniform scale does not change the geometric decision");
        std::vector<GeometricConsistencyVoteRecord> reversed(votes.rbegin(), votes.rend());
        const auto p = decide(reversed);
        require(p.keep == base.keep && p.admittedByCandidate == base.admittedByCandidate &&
                    p.conditionedCentres == base.conditionedCentres &&
                    std::abs(p.bestRatio - base.bestRatio) < 1e-15,
                "vote order does not change the geometric decision");
    }
}

void testExtractMinWeight()
{
    // A tiny field with one surface plane of voxels at weight w: with minWeight 0 any
    // positive weight extracts; with minWeight above w nothing extracts; free-space
    // corners still count as outside so the cell brackets the iso level.
    using arcmesh::FusionBlock;
    using arcmesh::FusionResult;
    using arcmesh::FusionVoxel;
    auto fieldWithWeight = [](float w) {
        FusionResult field;
        field.voxelSize = 1.0;
        field.blockSize = 8;
        field.truncation = 3.0;
        FusionBlock block;
        block.key = {0, 0, 0};
        block.voxels.assign(8 * 8 * 8, FusionVoxel{});
        auto at = [&](std::int64_t x, std::int64_t y, std::int64_t z) -> FusionVoxel& {
            return block.voxels[static_cast<std::size_t>(z * 64 + y * 8 + x)];
        };
        for (std::int64_t z = 0; z < 8; ++z) {
            for (std::int64_t y = 0; y < 8; ++y) {
                for (std::int64_t x = 0; x < 8; ++x) {
                    FusionVoxel& v = at(x, y, z);
                    v.weight = w;
                    v.tsdf = z < 4 ? -1.0f : 1.0f; // surface between z=3 and z=4
                }
            }
        }
        field.blocks.push_back(std::move(block));
        return field;
    };
    arcmesh::MarchingCubesOptions options;
    options.minWeight = 0.0f;
    require(!arcmesh::extractSurface(fieldWithWeight(0.5f), options).triangles.empty(),
            "default minWeight=0 extracts any positive weight");
    options.minWeight = 1.0f;
    require(arcmesh::extractSurface(fieldWithWeight(0.5f), options).triangles.empty(),
            "minWeight above the voxel weight suppresses the surface");
    require(!arcmesh::extractSurface(fieldWithWeight(2.0f), options).triangles.empty(),
            "weight above minWeight extracts again");
}

// ---------------------------------------------------------------------------------------
// Export publication records. export.json is the authoritative sidecar of a PUBLISHED
// SUCCESSFUL pair (model.glb + matching glb_sha256); the last attempt, refusal included,
// is recorded separately in the export_attempt.json sidecar, written atomically, so a
// refusal never overwrites the last successful pair and never looks like a success.

[[nodiscard]] Stage exportStage(std::string fingerprint, StageBody body)
{
    Stage stage;
    stage.name = "export";
    stage.artifacts = {"model.glb", "export.json"};
    stage.fingerprint = std::move(fingerprint);
    stage.body = std::move(body);
    return stage;
}

void publishPair(const std::filesystem::path& run, std::string_view glbBytes,
                 const std::string& policy)
{
    writeFile(run / "model.glb", glbBytes);
    const std::string sha = arcmesh::app::artifacts::fileSha256(run / "model.glb");
    writeFile(run / "export.json",
              "{\"schema_version\":1,\"export_revision\":3,\"stage\":\"export\",\"policy\":\"" +
                  policy + "\",\"ok\":true,\"glb_sha256\":\"" + sha +
                  "\",\"inferred_faces\":0}");
}

[[nodiscard]] std::string refusalRecord(const std::string& policy, const std::string& refusal)
{
    return "{\"schema_version\":1,\"export_revision\":3,\"stage\":\"export\",\"policy\":\"" +
           policy + "\",\"ok\":false,\"refusal\":\"" + refusal + "\"}";
}

[[nodiscard]] StageOutcome refusedOutcome(const std::string& reason)
{
    StageOutcome outcome;
    outcome.ok = false;
    outcome.message = "export failed: " + reason;
    outcome.nextStep = "run again with --resume, or export with --export-policy preserve";
    return outcome;
}

void testRefusalKeepsLastSuccessfulPair()
{
    Fixture fixture("export-refusal-keeps-pair");
    // First run: a successful preserve export publishes the pair (and mirrors the attempt).
    std::vector<Stage> stages;
    stages.push_back(exportStage("export:d;policy=preserve;v3", [&](StageContext& context) {
        publishPair(context.runDirectory, "GLB-PRESERVE-BYTES", "preserve");
        arcmesh::app::writeExportAttemptRecord(context.runDirectory,
                                               readFile(context.runDirectory / "export.json"));
        StageOutcome outcome;
        outcome.ok = true;
        return outcome;
    }));
    const PipelineResult first = arcmesh::app::runPipeline(stages, fixture.options);
    require(first.ok, "the preserve export has to succeed");
    const std::string glbBefore = readFile(fixture.run / "model.glb");
    const std::string sidecarBefore = readFile(fixture.run / "export.json");

    // Second run, same run dir, watertight policy: the fingerprint differs, so exactly the
    // export stage re-runs - and refuses.
    std::vector<Stage> refused;
    refused.push_back(exportStage("export:d;policy=watertight;v3", [&](StageContext& context) {
        arcmesh::app::writeExportAttemptRecord(
            context.runDirectory, refusalRecord("watertight", "mesh has 8 non-manifold edges"));
        return refusedOutcome("mesh has 8 non-manifold edges");
    }));
    const PipelineResult second = arcmesh::app::runPipeline(refused, fixture.options);
    require(!second.ok, "a refused export fails the run");
    require(second.failedStage == "export", "the failed stage is the export");
    require(contains(second.failureReason, "non-manifold"),
            "the public failure/exit reason stays usable");
    require(readFile(fixture.run / "model.glb") == glbBefore, "a refusal keeps the GLB bytes");
    require(readFile(fixture.run / "export.json") == sidecarBefore,
            "a refusal keeps the last successful export.json sidecar byte-identical");
    require(!fileExists(fixture.run / "model.glb.tmp"), "a refusal leaves no GLB temp behind");
    const std::string attempt = readFile(fixture.run / arcmesh::app::kExportAttemptName);
    require(contains(attempt, "\"ok\":false") && contains(attempt, "non-manifold") &&
                contains(attempt, "\"policy\":\"watertight\""),
            "the attempt sidecar records the refusal, its policy and its reason");
    require(requireManifestRecord(fixture.run, "export").status == StageStatus::failed,
            "the manifest records the export as failed, not succeeded");

    // A resume of the refused stage re-runs it (failed is not finished) and refuses again,
    // still without touching the published pair.
    const PipelineResult third = arcmesh::app::runPipeline(refused, fixture.options);
    require(!third.ok, "the repeated refusal fails again");
    require(readFile(fixture.run / "export.json") == sidecarBefore &&
                readFile(fixture.run / "model.glb") == glbBefore,
            "a repeated refusal still keeps the pair intact");
}

void testFirstEverRefusalPublishesNoSuccessSidecar()
{
    Fixture fixture("export-first-refusal");
    int runs = 0;
    std::vector<Stage> stages;
    stages.push_back(exportStage("export:d;policy=watertight;v3", [&](StageContext& context) {
        ++runs;
        arcmesh::app::writeExportAttemptRecord(context.runDirectory,
                                               refusalRecord("watertight", "refused"));
        return refusedOutcome("refused");
    }));
    const PipelineResult first = arcmesh::app::runPipeline(stages, fixture.options);
    require(!first.ok, "the first-ever refusal fails the run");
    require(!fileExists(fixture.run / "export.json"),
            "a refusal with no prior success creates no export.json");
    require(!fileExists(fixture.run / "model.glb"), "a refusal publishes no GLB");
    require(fileExists(fixture.run / arcmesh::app::kExportAttemptName),
            "the attempt sidecar exists");
    require(contains(readFile(fixture.run / arcmesh::app::kExportAttemptName), "\"ok\":false"),
            "the attempt sidecar records ok:false, so nothing advertises a watertight success");

    const PipelineResult second = arcmesh::app::runPipeline(stages, fixture.options);
    require(!second.ok, "the resumed refusal fails again");
    require(runs == 2, "the failed export re-runs on resume (failed is not finished)");
    require(!fileExists(fixture.run / "export.json"), "still no success sidecar after the repeat");
}

void testAttemptRecordIsAtomicAndSuccessPublishesPair()
{
    Fixture fixture("export-attempt-atomic");
    // A temp left by a killed write must not survive a new record and is never read as one.
    writeFile(fixture.run / (std::string(arcmesh::app::kExportAttemptName) + ".tmp"),
              "partial garbage");
    arcmesh::app::writeExportAttemptRecord(fixture.run, refusalRecord("watertight", "refused"));
    require(!fileExists(fixture.run / (std::string(arcmesh::app::kExportAttemptName) + ".tmp")),
            "the atomic write renames the temp away");
    require(contains(readFile(fixture.run / arcmesh::app::kExportAttemptName), "\"ok\":false"),
            "the record on disk is complete after the rename");

    // A successful export publishes the pair and mirrors the attempt record.
    std::vector<Stage> stages;
    stages.push_back(exportStage("export:d;policy=preserve;v3", [&](StageContext& context) {
        publishPair(context.runDirectory, "GLB-SUCCESS", "preserve");
        arcmesh::app::writeExportAttemptRecord(context.runDirectory,
                                               readFile(context.runDirectory / "export.json"));
        StageOutcome outcome;
        outcome.ok = true;
        return outcome;
    }));
    const PipelineResult result = arcmesh::app::runPipeline(stages, fixture.options);
    require(result.ok, "the export run succeeds");
    const std::string sidecar = readFile(fixture.run / "export.json");
    require(contains(sidecar, "\"ok\":true"), "the sidecar records success");
    const std::string sha = arcmesh::app::artifacts::fileSha256(fixture.run / "model.glb");
    require(contains(sidecar, sha), "the sidecar glb_sha256 matches the GLB bytes on disk");
    require(readFile(fixture.run / arcmesh::app::kExportAttemptName) == sidecar,
            "the attempt sidecar mirrors the successful attempt");

    // Resume with the same fingerprint and intact artifacts: the published pair is trusted.
    const PipelineResult resumed = arcmesh::app::runPipeline(stages, fixture.options);
    require(resumed.ok && requireRecord(resumed, "export").status == StageStatus::skipped,
            "a verified published pair is skipped on resume");
}

void testParallelGroupRunsConcurrentlyInOrder()
{
    Fixture fixture("parallel-group");
    std::atomic<int> inFlight{0};
    std::atomic<int> maxInFlight{0};
    const auto groupStage = [&](const std::string& name, const std::string& artifact) {
        Stage entry;
        entry.name = name;
        entry.dependsOn = {"load"};
        entry.artifacts = {artifact};
        entry.fingerprint = name + ":v1";
        entry.parallelGroup = "views";
        entry.body = [&, name, artifact](StageContext& context) {
            const int now = ++inFlight;
            int previous = maxInFlight.load();
            while (now > previous &&
                   !maxInFlight.compare_exchange_weak(previous, now)) {
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            writeFile(context.runDirectory / artifact, name);
            --inFlight;
            context.detail = "ran " + name;
            StageOutcome outcome;
            outcome.ok = true;
            return outcome;
        };
        return entry;
    };
    std::vector<Stage> stages;
    stages.push_back(fixture.stage("load", {}, {"load.json"}));
    stages.push_back(groupStage("view-a", "a.bin"));
    stages.push_back(groupStage("view-b", "b.bin"));
    stages.push_back(groupStage("view-c", "c.bin"));
    stages.push_back(groupStage("view-d", "d.bin"));
    stages.push_back(fixture.stage("tail", {"view-d"}, {"tail.bin"}));

    const PipelineResult result = arcmesh::app::runPipeline(stages, fixture.options);
    require(result.ok, "a parallel group graph has to run");
    require(maxInFlight.load() >= 2, "group bodies have to overlap in time");
    require(result.records.size() == 6, "one record per stage");
    const char* expected[] = {"load", "view-a", "view-b", "view-c", "view-d", "tail"};
    for (std::size_t i = 0; i < 6; ++i) {
        require(result.records[i].name == expected[i],
                "records stay in declaration order under parallel execution");
        require(result.records[i].status == StageStatus::succeeded,
                "every stage has to report success");
    }
    require(readFile(fixture.run / "a.bin") == "view-a" &&
                readFile(fixture.run / "d.bin") == "view-d",
            "each group body writes its own artifact");
}

void testParallelGroupFailureKeepsDeclarationOrderSemantics()
{
    Fixture fixture("parallel-group-failure");
    const auto groupStage = [&](const std::string& name, bool shouldFail) {
        Stage entry;
        entry.name = name;
        entry.dependsOn = {"load"};
        entry.artifacts = {name + ".bin"};
        entry.fingerprint = name + ":v1";
        entry.parallelGroup = "views";
        const std::string artifact = name + ".bin";
        entry.body = [&, name, artifact, shouldFail](StageContext& context) {
            writeFile(context.runDirectory / artifact, name);
            StageOutcome outcome;
            outcome.ok = !shouldFail;
            if (shouldFail) {
                outcome.message = "boom";
                outcome.nextStep = "fix it";
            }
            return outcome;
        };
        return entry;
    };
    std::vector<Stage> stages;
    stages.push_back(fixture.stage("load", {}, {"load.json"}));
    stages.push_back(groupStage("view-a", false));
    stages.push_back(groupStage("view-b", true));
    stages.push_back(groupStage("view-c", false));
    stages.push_back(fixture.stage("tail", {"view-c"}, {"tail.bin"}));

    const PipelineResult result = arcmesh::app::runPipeline(stages, fixture.options);
    require(!result.ok, "a failing group member fails the run");
    require(result.failedStage == "view-b",
            "the first failure in declaration order is the failed stage");
    require(requireRecord(result, "view-a").status == StageStatus::succeeded,
            "stages before the failure keep their success");
    require(requireRecord(result, "view-b").status == StageStatus::failed,
            "the failing member is recorded failed");
    require(requireRecord(result, "view-c").status == StageStatus::notStarted,
            "members after the failure are recorded notStarted, as serially");
    require(requireRecord(result, "tail").status == StageStatus::notStarted,
            "downstream stages do not start after a group failure");
}

void testParallelGroupInstrumentation()
{
    const auto makeStages = [](Fixture& fixture) {
        std::vector<Stage> stages;
        stages.push_back(fixture.stage("load", {}, {"load.json"}));
        for (const char* name : {"view-a", "view-b", "view-c", "view-d"}) {
            Stage entry;
            entry.name = name;
            entry.dependsOn = {"load"};
            entry.artifacts = {std::string(name) + ".bin"};
            entry.fingerprint = std::string(name) + ":v1";
            entry.parallelGroup = "views";
            const std::string artifact = std::string(name) + ".bin";
            entry.body = [artifact, name](StageContext& context) {
                std::this_thread::sleep_for(std::chrono::milliseconds(30));
                writeFile(context.runDirectory / artifact, name);
                StageOutcome outcome;
                outcome.ok = true;
                return outcome;
            };
            stages.push_back(std::move(entry));
        }
        return stages;
    };

    // Executed group: identical wall/workers on every member, anti-gaming
    // bounds max(member) <= group_wall <= sum(members), manifest round trip.
    {
        Fixture fixture("parallel-group-instrumentation");
        const PipelineResult result =
            arcmesh::app::runPipeline(makeStages(fixture), fixture.options);
        require(result.ok, "the instrumented group run has to succeed");
        double wall = -1.0;
        double memberMax = 0.0;
        double memberSum = 0.0;
        for (const char* name : {"view-a", "view-b", "view-c", "view-d"}) {
            const StageRecord& record = requireRecord(result, name);
            require(record.parallelGroup == "views", "the member carries its group name");
            require(record.groupWorkers >= 2 && record.groupWorkers <= 4,
                    "the member records the bounded worker count actually used");
            if (wall < 0.0) {
                wall = record.groupWallSeconds;
            }
            require(record.groupWallSeconds == wall,
                    "every executed member carries the identical group wall");
            memberMax = std::max(memberMax, record.seconds);
            memberSum += record.seconds;
        }
        require(wall > 0.0, "an executed group records a positive wall");
        require(memberMax <= wall, "group wall covers the longest member");
        require(wall <= memberSum, "group wall does not exceed summed member work");
        const StageRecord& load = requireRecord(result, "load");
        require(load.parallelGroup.empty() && load.groupWallSeconds == 0.0 &&
                    load.groupWorkers == 0,
                "non-group stages carry zero group instrumentation");
        const std::vector<StageRecord> manifest =
            arcmesh::app::readManifest(fixture.run);
        bool roundTripped = false;
        for (const StageRecord& record : manifest) {
            if (record.name == "view-a") {
                roundTripped = record.parallelGroup == "views" &&
                               record.groupWallSeconds == wall &&
                               record.groupWorkers >= 2;
            }
        }
        require(roundTripped, "the manifest round trip preserves group instrumentation");
    }

    // Serial fallback (budget ceiling disables grouping): records keep the
    // declared group name but zero wall/workers.
    {
        Fixture fixture("parallel-group-serial-fallback");
        fixture.options.budgetSeconds = 1000.0;
        const PipelineResult result =
            arcmesh::app::runPipeline(makeStages(fixture), fixture.options);
        require(result.ok, "the serial-fallback run has to succeed");
        for (const char* name : {"view-a", "view-b", "view-c", "view-d"}) {
            const StageRecord& record = requireRecord(result, name);
            require(record.parallelGroup == "views",
                    "the declared group is still recorded under serial fallback");
            require(record.groupWallSeconds == 0.0 && record.groupWorkers == 0,
                    "serial-fallback records carry zero group instrumentation");
        }
    }
}

int main()
{
    try {
        run("dependency order", testDependencyOrder);
        run("dependency on an undeclared stage", testUndeclaredDependency);
        run("cycle", testCycle);
        run("dependency declared after its dependent", testOrderError);
        run("failure stops the run and keeps earlier artifacts", testFailureStopsRunAndKeepsArtifacts);
        run("exception is reported", testExceptionIsReported);
        run("resume skips finished stages", testResumeSkipsFinishedStages);
        run("resume re-runs a stage whose artifact was deleted", testResumeRerunsDeletedArtifact);
        run("resume re-runs a tampered artifact", testResumeRerunsTamperedArtifact);
        run("legacy manifest upgrades artifact hashes", testLegacyManifestUpgradesArtifactHashes);
        run("legacy relocation rejects existence-only reuse",
            testLegacyRelocationRejectsExistenceOnly);
        run("legacy same-path stamp cannot launder relocation",
            testLegacySamePathStampCannotLaunderRelocation);
        run("resume re-runs a stage whose inputs changed", testResumeRerunsChangedFingerprint);
        run("resume disabled", testResumeDisabled);
        run("budget refuses a stage that would exceed it", testBudgetRefusesStageThatWouldExceedIt);
        run("memory budget", testMemoryBudget);
        run("manifest round trip", testManifestRoundTrip);
        run("export refusal keeps the last successful pair", testRefusalKeepsLastSuccessfulPair);
        run("first-ever export refusal publishes no success sidecar",
            testFirstEverRefusalPublishesNoSuccessSidecar);
        run("attempt record is atomic and success publishes the pair",
            testAttemptRecordIsAtomicAndSuccessPublishesPair);
        run("skipped records keep their numbers", testSkippedRecordsKeepTheirNumbers);
        run("voxel ceiling", testVoxelCeiling);
        run("robust range voxel effect", testRobustRangeVoxelEffect);
        run("supported resolution scale", testSupportedResolutionScale);
        run("consistency votes", testConsistencyVotes); // incl. local plane-spacing allowance cases
        run("consistency covisible", testConsistencyCovisible); // W33 denominator-aware candidate seam
        run("consistency geometric independence", testConsistencyGeometricIndependence); // W34 candidate seam
        run("extract min weight", testExtractMinWeight);
        run("parallel group runs concurrently in order", testParallelGroupRunsConcurrentlyInOrder);
        run("parallel group failure keeps declaration-order semantics",
            testParallelGroupFailureKeepsDeclarationOrderSemantics);
        run("parallel group instrumentation bounds and serial fallback",
            testParallelGroupInstrumentation);
        std::cout << "All pipeline tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Pipeline test failed: " << error.what() << '\n';
        return 1;
    }
}
