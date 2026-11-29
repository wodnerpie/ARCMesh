// T023 stage-runner tests.
//
// The runner is the part of this milestone that can be checked without geometry: every
// stage here finishes in microseconds and writes a byte or two, so the assertions are
// about ordering, skipping, budget refusals and what the manifest says afterwards - the
// bookkeeping a real reconstruction depends on being right.

// The runner is one translation unit of the arcmesh executable (src/app/pipeline.cpp).
// This test target links arcmesh_geometry only, so it compiles the runner's own source
// here: the assertions then cover the code that ships, not a copy of it. If the runner
// is ever registered as a library, delete this include and link that library.
#include "../src/app/pipeline.cpp"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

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
    require(contains(readFile(fixture.run / "manifest.json"), "\"schema_version\":1"),
            "the manifest states its schema version");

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

template <class Action>
void run(std::string_view name, Action action)
{
    action();
    std::cout << "PASS " << name << '\n';
}

} // namespace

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
        run("resume re-runs a stage whose inputs changed", testResumeRerunsChangedFingerprint);
        run("resume disabled", testResumeDisabled);
        run("budget refuses a stage that would exceed it", testBudgetRefusesStageThatWouldExceedIt);
        run("memory budget", testMemoryBudget);
        run("manifest round trip", testManifestRoundTrip);
        run("skipped records keep their numbers", testSkippedRecordsKeepTheirNumbers);
        std::cout << "All pipeline tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Pipeline test failed: " << error.what() << '\n';
        return 1;
    }
}
