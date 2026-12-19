#pragma once

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace arcmesh::app {

// T023 stage runner.
//
// The point of this file is that the part worth testing is not the reconstruction
// itself: it is the bookkeeping around it. A reconstruction is a graph of stages
// that cost minutes each, that must not be redone when one of them fails, that has
// to stop when it runs out of time or money, and that has to say afterwards what
// it did and what it could not do. That logic is written once, here, with no
// geometry in it, so a test can drive it with stages that take microseconds.
//
// The contract:
//  - a stage runs only after all of its dependencies succeeded;
//  - a stage that succeeded is not run again when the run is resumed from its
//    manifest, provided its recorded input fingerprint still matches;
//  - a stage that fails stops the run, keeps every artifact already written, and
//    produces a failure record naming the stage and the reason;
//  - a run that would exceed the budget does not start the stage that would break
//    it, and records that decision instead of silently truncating work.
struct PipelineOptions {
    std::filesystem::path runDirectory;   // artifacts and the manifest live here
    bool resume = true;                   // read manifest.json and skip finished stages
    std::optional<double> budgetSeconds;  // wall-clock ceiling for the whole run
    std::uint64_t budgetBytes = 0;        // 0 = no ceiling on recorded peak memory
    bool verbose = false;
};

// What a stage may look at and where it writes. `artifacts` is prefilled with the
// paths the stage declared, so a stage writes exactly what it announced.
struct StageContext {
    std::filesystem::path runDirectory;
    const PipelineOptions* options = nullptr;
    std::vector<std::filesystem::path> artifacts;
    // Free-form counters the stage wants in the manifest (counts, durations of
    // internal steps, anything a reader would otherwise have to guess).
    std::string detail;
};

struct StageOutcome {
    bool ok = false;
    std::string message;         // why it failed, empty on success
    std::uint64_t peakBytes = 0; // peak resident allocation the stage measured
    std::string nextStep;        // what a human should do if this failed
    // A stage-level budget refusal is still a budget-exhausted run even when the
    // stage was already running (the runner's prediction did not know the field
    // size). The manifest/report uses this flag for both kinds of refusal.
    bool budgetExhausted = false;
};

using StageBody = std::function<StageOutcome(StageContext&)>;

struct Stage {
    std::string name;
    std::vector<std::string> dependsOn;
    std::vector<std::filesystem::path> artifacts; // relative to the run directory
    // Everything the stage's output depends on that is not one of its declared
    // artifacts: input files, options, thresholds, the code path. A resume skips a
    // finished stage only when the fingerprint recorded with it still equals this
    // string, because an artifact that exists is not evidence that it was built from
    // today's inputs. Empty means the caller describes nothing, and a resume then
    // trusts the artifacts alone.
    std::string fingerprint;
    // Optional concurrency group: consecutive stages sharing a non-empty group
    // name may execute concurrently (bounded by the runner) when their bodies
    // are independent. Empty (the default) keeps strict serial execution.
    // Group execution never reorders records: outcomes are processed in
    // declaration order exactly as in the serial loop.
    std::string parallelGroup;
    // Expected cost of one run of the stage, used by the budget before the stage has
    // ever run here. Zero means unknown. Unknown cannot be refused up front - there is
    // nothing to compare - so an unknown stage is only stopped once the budget is
    // already spent; a duration or peak recorded by an earlier run of the same stage
    // takes precedence, because a measurement beats an estimate.
    double estimatedSeconds = 0.0;
    std::uint64_t estimatedBytes = 0;
    StageBody body;
};

enum class StageStatus : std::uint8_t {
    pending = 0,
    skipped = 1,  // already done according to the manifest
    succeeded = 2,
    failed = 3,
    notStarted = 4, // the budget or an earlier failure stopped the run before it
};

struct StageRecord {
    std::string name = {};
    StageStatus status = StageStatus::pending;
    double seconds = 0.0;
    std::uint64_t peakBytes = 0;
    std::string message;
    std::string nextStep;
    std::string detail;
    std::vector<std::filesystem::path> artifacts;
    // SHA-256 of each artifact, parallel to `artifacts`. Schema 2 manifests write
    // and require these; schema 1 manifests (legacy) leave them empty and are
    // upgraded on the first successful skip after their bytes are re-hashed.
    std::vector<std::string> artifactSha256;
    // "producer" = hashes recorded when the stage actually ran;
    // "legacy-existence" = hashes first observed during a legacy existence-only
    // skip (they do not authenticate the original producer bytes);
    // "unknown" = schema 2 record created before the origin field existed.
    std::string artifactHashOrigin;
    // Recorded top-level run directory, used to distinguish same-path legacy
    // existence reuse from cross-path relocation.
    std::string manifestRunDirectory;
    // 1 = legacy manifest without artifact hashes; 2 = hashed manifest.
    int manifestSchema = 0;
    // The fingerprint the stage was run or skipped with; a later resume compares it
    // against the declared one, so it has to survive the manifest round trip.
    std::string fingerprint;
    // Parallel-group execution record (successor-comparator schema): the
    // declared group (empty = none), identical on every member of an executed
    // group. groupWallSeconds is the executed group's wall (earliest member
    // body start to latest member body end) and is > 0 only on members that
    // were processed in declaration order after a parallel execution;
    // groupWorkers is the bounded worker pool size actually used (> 0 under
    // the same condition). Serial, skipped, blocked, budget-refused, and
    // post-failure notStarted records carry the declared group name with
    // groupWallSeconds == groupWorkers == 0, so consumers can distinguish
    // executed groups from declarations and reconstruct wall time as
    // serial seconds + sum of distinct executed group walls.
    std::string parallelGroup;
    double groupWallSeconds = 0.0;
    std::size_t groupWorkers = 0;
    // Draft (instrumentation tranche, not built): QueryPerformanceCounter
    // bounds of the stage BODY execution in this process (same boot epoch
    // and frequency as the desktop sampler's scheduled_qpc, so sampler
    // spikes can be attributed to stage windows after the fact). 0/0 means
    // unavailable: skipped, not-started, budget-refused, legacy manifest,
    // or a non-Windows build. QPC counts are boot-relative: a skipped
    // stage deliberately does NOT carry its previous run's values across
    // invocations (a reboot would silently re-epoch them).
    std::int64_t qpcBegin = 0;
    std::int64_t qpcEnd = 0;
};

struct PipelineResult {
    bool ok = false;
    bool budgetExhausted = false;
    std::string failedStage;   // empty when nothing failed
    std::string failureReason; // human-readable
    std::string nextStep;
    double seconds = 0.0;
    std::vector<StageRecord> records;

    [[nodiscard]] const StageRecord* find(const std::string& name) const;
};

// Runs the graph. The order is the order stages are declared in, which must be a
// topological order of dependsOn; a dependency on a stage that is not declared,
// or a cycle, is rejected before anything runs.
[[nodiscard]] PipelineResult runPipeline(const std::vector<Stage>& stages,
                                         const PipelineOptions& options);

// Name of a status as the manifest spells it ("succeeded", "skipped", "not_started", ...). One
// spelling for the manifest, the text report and any JSON a caller prints: a status a log calls
// one thing and a reader calls another is two statuses for one decision.
[[nodiscard]] std::string_view stageStatusName(StageStatus status);

// Writes the manifest (one record per stage plus the options and totals) and
// returns the path. `runPipeline` calls it; a caller may also write it after a
// partial run of its own.
[[nodiscard]] std::filesystem::path writeManifest(const PipelineResult& result,
                                                  const PipelineOptions& options);

// Reads a manifest back into records, for resume. A missing or malformed manifest
// is not an error: it means "nothing has been done yet".
[[nodiscard]] std::vector<StageRecord> readManifest(const std::filesystem::path& runDirectory);

// Export publication records (written by the reconstruct export stage, read by the
// workbench). export.json is the authoritative sidecar of a PUBLISHED SUCCESSFUL export:
// model.glb plus an export.json whose glb_sha256 matches the bytes on disk, verified by
// verifyExportPair before a resume trusts it. The last export attempt - success or
// refusal - is recorded separately in export_attempt.json, so a refused or failed
// attempt never overwrites the last successful pair, and a refusal stays readable as
// the last attempt without being mistaken for a published result.
constexpr std::string_view kExportAttemptName = "export_attempt.json";

// Writes the last-attempt record atomically (tmp + rename, the same mechanism as the
// manifest and the GLB): a killed process leaves at most the .tmp, which no reader
// treats as a record, so an interrupted write can never advertise an attempt that
// did not finish.
void writeExportAttemptRecord(const std::filesystem::path& runDirectory,
                              const std::string& recordJson);

} // namespace arcmesh::app
