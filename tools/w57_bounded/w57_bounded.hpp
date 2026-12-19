// W57 bounded native CPU runner core (evaluation only, isolated).
//
// Hard whole-path memory cap for the W56 combined candidate path
// (W53 conflict-local extraction -> W56 serialized-geometry gates ->
// W54 parity orientation -> atomic PLY serialization), enforced with a
// Windows Job Object (JOB_OBJECT_LIMIT_JOB_MEMORY |
// JOB_OBJECT_LIMIT_PROCESS_MEMORY) created and assigned to the worker
// process itself. The OS refuses further committed-private allocations
// past the limit; C++ allocation failure (std::bad_alloc and friends)
// is caught per stage and mapped to a stage-specific refusal code.
// This CONTAINS memory; it does not reduce the algorithm's working set
// (W53 deferred loop records and the W56 mesh copy in orientInMemory
// still allocate exactly as unbounded when the cap is sufficient --
// the prospective gates prove byte-parity and peak-parity against the
// unbounded arm, and this header claims no algorithmic reduction).
//
// Stage model (every allocation in the candidate path is under some
// stage): load -> extract -> validate -> orient -> serialize.
// Cap policies (applied by the worker via hooks at stage boundaries):
//   none    : no job limit (unbounded baseline; peaks still recorded)
//   whole   : absolute byte limit for the entire run
//   extract : limit = privateAfterLoad + delta during extract+validate,
//             raised before orient (forced extraction-stage failure)
//   orient  : limit = privateAfterExtract + delta during
//             orient+serialize (forced orientation-stage failure)
//
// Fail-closed semantics inherited unchanged from W56: the phase
// composition calls w56::validateBlocks, w56::validateGeometrySerialized
// and w56::orientInMemory (the frozen seam functions) in the same
// order and with the same config checks as w56::combine. Non-memory
// failures keep their exact W56 codes. Memory failures get W57 codes.
// Exhausting a job cap can fault inside STL allocation paths on this
// toolchain (observed intermittent 0xC0000005 during orientation-stage
// allocation failure). The worker therefore invokes this composition
// behind an SEH shield (w57_runner.cpp) that converts hardware faults
// and escaping exceptions into the same stage refusals, and all failure
// paths here avoid allocation (fixed exception buffers; the worker
// formats messages only after raising the limit).
//
// On ANY failure the returned mesh is empty and no serialization is
// attempted by combineBounded; writeMeshAtomicBounded validates before
// creating its temp file, so a refused mesh never touches the
// destination (a pre-existing sentinel survives byte-identical) and
// creates no temp file. A failure DURING writePly leaves the partial
// temp in place for inspection (nothing is deleted anywhere in W57).
#pragma once

#include "w56_adapter.hpp"
#include "geometry/mesh_audit.h"

#define NOMINMAX
#include <windows.h>
#include <psapi.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <malloc.h>
#include <new>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace w57 {

inline constexpr const char* kOk = "W57_OK";
inline constexpr const char* kOkDisabled = "W57_OK_DISABLED";
inline constexpr const char* kFailInputHash = "W57_FAIL_INPUT_HASH";
inline constexpr const char* kFailJobUnavailable = "W57_FAIL_JOB_UNAVAILABLE";
inline constexpr const char* kFailCapLoad = "W57_FAIL_MEMORY_CAP_LOAD";
inline constexpr const char* kFailCapExtract = "W57_FAIL_MEMORY_CAP_EXTRACT";
inline constexpr const char* kFailCapValidate = "W57_FAIL_MEMORY_CAP_VALIDATE";
inline constexpr const char* kFailCapOrient = "W57_FAIL_MEMORY_CAP_ORIENT";
inline constexpr const char* kFailCapSerialize = "W57_FAIL_MEMORY_CAP_SERIALIZE";
inline constexpr const char* kFailBadAlloc = "W57_FAIL_BAD_ALLOC";
inline constexpr const char* kFailPhaseException = "W57_FAIL_PHASE_EXCEPTION";
inline constexpr const char* kFailWrite = "W57_FAIL_WRITE";

// Generous ceiling used to "raise" a job limit between stages / before
// reporting. Far above any candidate working set in this evaluation.
inline constexpr std::uint64_t kGenerousLimitBytes = 8ull << 30; // 8 GiB
inline constexpr std::uint64_t kNoLimit = std::numeric_limits<std::uint64_t>::max();

enum class Stage : int { Load = 0, Extract = 1, Validate = 2, Orient = 3, Serialize = 4, Count = 5 };

inline const char* stageName(Stage s)
{
    switch (s) {
        case Stage::Load: return "load";
        case Stage::Extract: return "extract";
        case Stage::Validate: return "validate";
        case Stage::Orient: return "orient";
        case Stage::Serialize: return "serialize";
        default: return "none";
    }
}

inline bool isAllocationFailure(const std::exception& e)
{
    // std::bad_alloc is the precise type; length_error from a vector
    // growth that the OS refused surfaces as bad_alloc in MSVC/STL.
    return dynamic_cast<const std::bad_alloc*>(&e) != nullptr;
}

// ---- Process memory snapshot ------------------------------------------------

struct MemSnapshot {
    std::uint64_t privateBytes = 0;       // PrivateUsage (committed private)
    std::uint64_t peakPrivateBytes = 0;   // PeakPrivateUsage (process lifetime)
    std::uint64_t workingSetBytes = 0;    // current working set
    std::uint64_t peakWorkingSetBytes = 0;
    bool ok = false;
};

// Return unused heap pages to the OS so a subsequent PrivateUsage
// snapshot reflects the live set (free-list pages otherwise count as
// committed and would let a relative job cap pass without new commits).
// Used only at forced-cap stage boundaries to make the relative limit
// deterministic; it does not change any algorithm allocation pattern.
inline void shrinkHeapToLive()
{
    (void)_heapmin();
}

inline MemSnapshot snapshotMemory()
{
    MemSnapshot s;
    PROCESS_MEMORY_COUNTERS_EX c{};
    c.cb = sizeof(c);
    if (!GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&c),
                              sizeof(c))) {
        return s;
    }
    s.ok = true;
    s.privateBytes = static_cast<std::uint64_t>(c.PrivateUsage);
    // No PeakPrivateUsage field exists in PROCESS_MEMORY_COUNTERS_EX;
    // PeakPagefileUsage is the peak committed-private (pagefile) charge,
    // the quantity job memory limits bound. Reported as peakPrivate.
    s.peakPrivateBytes = static_cast<std::uint64_t>(c.PeakPagefileUsage);
    s.workingSetBytes = static_cast<std::uint64_t>(c.WorkingSetSize);
    s.peakWorkingSetBytes = static_cast<std::uint64_t>(c.PeakWorkingSetSize);
    return s;
}

// ---- Job Object cap ---------------------------------------------------------

class JobCap {
public:
    JobCap() = default;
    JobCap(const JobCap&) = delete;
    JobCap& operator=(const JobCap&) = delete;
    ~JobCap()
    {
        if (job_ != nullptr) ::CloseHandle(job_);
    }

    // Create a job and assign the current process to it. Returns false
    // with `error` set (gle included) if either step fails; callers that
    // require a cap must refuse fail-closed (W57_FAIL_JOB_UNAVAILABLE).
    bool init(std::string& error)
    {
        job_ = ::CreateJobObjectW(nullptr, nullptr);
        if (job_ == nullptr) {
            error = "CreateJobObjectW failed gle=" + std::to_string(::GetLastError());
            return false;
        }
        if (!::AssignProcessToJobObject(job_, ::GetCurrentProcess())) {
            error = "AssignProcessToJobObject(self) failed gle=" + std::to_string(::GetLastError());
            ::CloseHandle(job_);
            job_ = nullptr;
            return false;
        }
        active_ = true;
        return true;
    }

    bool setLimit(std::uint64_t bytes, std::string& error)
    {
        if (!active_) { error = "job not active"; return false; }
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION info{};
        info.BasicLimitInformation.LimitFlags =
            JOB_OBJECT_LIMIT_JOB_MEMORY | JOB_OBJECT_LIMIT_PROCESS_MEMORY;
        info.ProcessMemoryLimit = static_cast<SIZE_T>(bytes);
        info.JobMemoryLimit = static_cast<SIZE_T>(bytes);
        if (!::SetInformationJobObject(job_, JobObjectExtendedLimitInformation, &info, sizeof(info))) {
            error = "SetInformationJobObject(JobMemoryLimit=" + std::to_string(bytes) +
                    ") failed gle=" + std::to_string(::GetLastError());
            return false;
        }
        limit_ = bytes;
        return true;
    }

    bool active() const { return active_; }
    std::uint64_t limit() const { return limit_; }
    HANDLE handle() const { return job_; }

    std::uint64_t currentPrivateBytes() const { return snapshotMemory().privateBytes; }

private:
    HANDLE job_ = nullptr;
    bool active_ = false;
    std::uint64_t limit_ = kNoLimit;
};

// ---- Memory sampler ---------------------------------------------------------
// Polls PrivateUsage/WorkingSetSize and tracks per-stage maxima. The
// sampler thread is started before any cap is applied in capped modes.

class MemorySampler {
public:
    MemorySampler() = default;
    MemorySampler(const MemorySampler&) = delete;
    MemorySampler& operator=(const MemorySampler&) = delete;
    ~MemorySampler() { stop(); }

    void start()
    {
        if (running_) return;
        stop_.store(false);
        stage_.store(static_cast<int>(Stage::Load));
        thread_ = std::thread([this] { loop(); });
        running_ = true;
    }

    void stop()
    {
        if (!running_) return;
        stop_.store(true);
        if (thread_.joinable()) thread_.join();
        running_ = false;
    }

    void setStage(Stage s) { stage_.store(static_cast<int>(s)); }
    Stage currentStage() const
    {
        const int idx = stage_.load();
        if (idx < 0 || idx >= static_cast<int>(Stage::Count)) return Stage::Load;
        return static_cast<Stage>(idx);
    }

    std::uint64_t peakPrivate() const { return peakPrivate_.load(); }
    std::uint64_t peakWorkingSet() const { return peakWorkingSet_.load(); }
    std::uint64_t samples() const { return samples_.load(); }
    std::uint64_t stagePeakPrivate(Stage s) const
    {
        return stagePeak_[static_cast<std::size_t>(s)].load();
    }
    std::uint64_t stagePeakWorkingSet(Stage s) const
    {
        return stagePeakWs_[static_cast<std::size_t>(s)].load();
    }

private:
    static void raiseMax(std::atomic<std::uint64_t>& target, std::uint64_t v)
    {
        std::uint64_t cur = target.load();
        while (v > cur && !target.compare_exchange_weak(cur, v)) {
        }
    }

    void loop()
    {
        while (!stop_.load()) {
            const MemSnapshot s = snapshotMemory();
            if (s.ok) {
                raiseMax(peakPrivate_, s.privateBytes);
                raiseMax(peakWorkingSet_, s.workingSetBytes);
                // Process-lifetime peaks are also recorded (monotonic).
                raiseMax(peakPrivate_, s.peakPrivateBytes);
                raiseMax(peakWorkingSet_, s.peakWorkingSetBytes);
                const int idx = stage_.load();
                if (idx >= 0 && idx < static_cast<int>(Stage::Count)) {
                    raiseMax(stagePeak_[static_cast<std::size_t>(idx)], s.privateBytes);
                    raiseMax(stagePeakWs_[static_cast<std::size_t>(idx)], s.workingSetBytes);
                }
                samples_.fetch_add(1);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    }

    std::thread thread_;
    bool running_ = false;
    std::atomic<bool> stop_{true};
    std::atomic<int> stage_{0};
    std::atomic<std::uint64_t> peakPrivate_{0};
    std::atomic<std::uint64_t> peakWorkingSet_{0};
    std::atomic<std::uint64_t> samples_{0};
    std::array<std::atomic<std::uint64_t>, static_cast<std::size_t>(Stage::Count)> stagePeak_{};
    std::array<std::atomic<std::uint64_t>, static_cast<std::size_t>(Stage::Count)> stagePeakWs_{};
};

// ---- Telemetry --------------------------------------------------------------

struct Telemetry {
    std::uint64_t privateAtStageStart[static_cast<std::size_t>(Stage::Count)] = {};
    std::uint64_t privateAtStageEnd[static_cast<std::size_t>(Stage::Count)] = {};
    std::uint64_t limitInStage[static_cast<std::size_t>(Stage::Count)] =
        {kNoLimit, kNoLimit, kNoLimit, kNoLimit, kNoLimit};
    bool capActive = false;
    std::string capPolicy; // none|whole|extract|orient
    std::uint64_t capBytes = 0;   // whole: absolute; extract/orient: delta
    std::uint64_t peakPrivateSampler = 0;
    std::uint64_t peakWorkingSetSampler = 0;
    std::uint64_t stagePeakPrivate[static_cast<std::size_t>(Stage::Count)] = {};
    std::uint64_t stagePeakWorkingSet[static_cast<std::size_t>(Stage::Count)] = {};
    std::uint64_t samples = 0;
    double stageSeconds[static_cast<std::size_t>(Stage::Count)] = {};
};

struct BoundedResult {
    bool ok = false;
    std::string code;
    std::string message;
    std::string failedStage; // empty on success
    bool memoryFailure = false;
    arcmesh::Mesh mesh; // empty unless ok
    bool oriented = false;
    w54::Diag diag;
    w56::GeometryValidation geometry;
    std::uint64_t budgetEstimateUpperBound = 0;
    std::uint64_t orientExtraBytesBudget = 0;
    // Extraction telemetry carried for reporting (valid when extraction ran).
    std::size_t extractedVertices = 0;
    std::size_t extractedFaces = 0;
    long long misorientedBefore = -1; // auditMesh on the raw extraction
    long long boundaryBefore = -1;
    long long nonManifoldBefore = -1;
    arcmesh::MeshStats extractStats;
    bool extractStatsValid = false;
    // Fixed buffer for exception text captured WHILE a cap may be
    // exhausted (no allocation on the failure path). The worker formats
    // `message` from this only after raising the job limit, so building
    // diagnostic strings can never itself throw under the cap.
    char exceptionWhat[192] = {};
    unsigned long sehCode = 0; // nonzero when contained by the SEH shield
};

struct Hooks {
    // Invoked immediately BEFORE each stage (except Load, handled by the
    // worker before field acquisition). May adjust the job limit.
    std::function<void(Stage)> beforeStage;
};

// Allocation-free stage->cap-code mapping (no std::string construction;
// safe to call with the heap exhausted).
inline const char* capCodeFor(Stage s)
{
    switch (s) {
        case Stage::Load: return kFailCapLoad;
        case Stage::Extract: return kFailCapExtract;
        case Stage::Validate: return kFailCapValidate;
        case Stage::Orient: return kFailCapOrient;
        case Stage::Serialize: return kFailCapSerialize;
        default: return kFailCapExtract;
    }
}

inline void storeExceptionWhat(char* dst, std::size_t dstSize, const char* what)
{
    if (dst == nullptr || dstSize == 0) return;
    std::snprintf(dst, dstSize, "%s", what != nullptr ? what : "(null)");
}

// ---- Bounded composition (mirrors w56::combine, with stage hooks) ----------
// `cappedInStage` tells the mapper whether a job limit is in effect for
// the stage (maintained by the worker hooks through `limitNow`).
[[nodiscard]] inline BoundedResult combineBounded(const arcmesh::FusionResult& field,
                                                  const w56::Options& options,
                                                  JobCap* job, MemorySampler* sampler,
                                                  Telemetry& telem, const Hooks& hooks,
                                                  const std::function<bool(Stage)>& cappedInStage)
{
    BoundedResult res;
    res.orientExtraBytesBudget = options.orientExtraBytesBudget;
    auto capped = [&](Stage s) { return cappedInStage && cappedInStage(s); };
    std::array<std::chrono::steady_clock::time_point, static_cast<std::size_t>(Stage::Count)> stageStart{};
    auto beginStage = [&](Stage s) {
        stageStart[static_cast<std::size_t>(s)] = std::chrono::steady_clock::now();
        telem.limitInStage[static_cast<std::size_t>(s)] =
            (job != nullptr && job->active()) ? job->limit() : kNoLimit;
        if (sampler != nullptr) sampler->setStage(s);
        telem.privateAtStageStart[static_cast<std::size_t>(s)] = snapshotMemory().privateBytes;
        if (hooks.beforeStage) hooks.beforeStage(s);
        // Re-read limit after the hook (hooks may have changed it).
        telem.limitInStage[static_cast<std::size_t>(s)] =
            (job != nullptr && job->active()) ? job->limit() : kNoLimit;
    };
    auto endStage = [&](Stage s) {
        telem.privateAtStageEnd[static_cast<std::size_t>(s)] = snapshotMemory().privateBytes;
        telem.stageSeconds[static_cast<std::size_t>(s)] = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - stageStart[static_cast<std::size_t>(s)]).count();
    };
    auto failMemory = [&](Stage s, const std::exception& e) {
        res.ok = false;
        res.memoryFailure = true;
        res.failedStage = stageName(s);
        res.code = capped(s) ? capCodeFor(s) : kFailBadAlloc;
        storeExceptionWhat(res.exceptionWhat, sizeof(res.exceptionWhat), e.what());
        res.mesh = arcmesh::Mesh{};
        endStage(s);
        return res;
    };

    // Config checks: identical to w56::combine.
    if (options.orientEnabled && !options.extract.conflictLocalTriangulation) {
        res.code = w56::kFailInvalidConfig;
        res.message = "orientEnabled requires conflictLocalTriangulation (W53 candidate extraction)";
        res.failedStage = "validate";
        return res;
    }
    if (options.extract.conflictLocalTriangulation && options.extract.strictNoSharedFaceDiagonals) {
        res.code = w56::kFailInvalidConfig;
        res.message = "conflictLocalTriangulation + strictNoSharedFaceDiagonals is invalid";
        res.failedStage = "validate";
        return res;
    }

    // Stage: extract (block validation is part of extraction input
    // validation in w56::combine; kept allocation-light and first).
    beginStage(Stage::Extract);
    arcmesh::Mesh extracted;
    try {
        const w56::BlockValidation blocks = w56::validateBlocks(field);
        if (!blocks.ok) {
            res.code = blocks.code;
            res.message = blocks.message;
            res.failedStage = "extract";
            endStage(Stage::Extract);
            return res;
        }
        extracted = arcmesh::extractSurface(field, options.extract);
    } catch (const std::exception& e) {
        if (isAllocationFailure(e)) return failMemory(Stage::Extract, e);
        res.ok = false;
        res.code = w56::kFailExtraction;
        res.message = e.what();
        res.failedStage = "extract";
        endStage(Stage::Extract);
        return res;
    } catch (...) {
        res.ok = false;
        res.code = kFailPhaseException;
        storeExceptionWhat(res.exceptionWhat, sizeof(res.exceptionWhat),
                           "unknown exception during extract stage");
        res.failedStage = "extract";
        endStage(Stage::Extract);
        return res;
    }
    res.extractedVertices = extracted.vertices.size();
    res.extractedFaces = extracted.triangles.size();
    res.extractStats = extracted.stats;
    res.extractStatsValid = true;
    try {
        const arcmesh::MeshAudit before = arcmesh::auditMesh(extracted);
        res.misorientedBefore = static_cast<long long>(before.misorientedEdges);
        res.boundaryBefore = static_cast<long long>(before.boundaryEdges);
        res.nonManifoldBefore = static_cast<long long>(before.nonManifoldEdges);
    } catch (const std::exception& e) {
        if (isAllocationFailure(e)) return failMemory(Stage::Extract, e);
        // Audit failure is descriptive only; the W56 seam below is authoritative.
        res.misorientedBefore = -1;
    }
    endStage(Stage::Extract);

    // Stage: validate (serialized-precision geometry gate, as in W56).
    beginStage(Stage::Validate);
    try {
        res.geometry = w56::validateGeometrySerialized(extracted);
    } catch (const std::exception& e) {
        if (isAllocationFailure(e)) return failMemory(Stage::Validate, e);
        res.ok = false;
        res.code = kFailPhaseException;
        storeExceptionWhat(res.exceptionWhat, sizeof(res.exceptionWhat), e.what());
        res.failedStage = "validate";
        endStage(Stage::Validate);
        return res;
    }
    if (!res.geometry.ok) {
        res.code = res.geometry.code;
        res.message = res.geometry.message;
        res.failedStage = "validate";
        endStage(Stage::Validate);
        return res;
    }
    endStage(Stage::Validate);

    if (!options.orientEnabled) {
        res.ok = true;
        res.code = kOkDisabled;
        res.message = "extraction only (orientation disabled); parity with direct extractSurface";
        res.mesh = std::move(extracted);
        res.oriented = false;
        return res;
    }

    // Stage: orient (W56 seam: budget preflight + solver + final gate).
    beginStage(Stage::Orient);
    w56::Result oriented;
    try {
        oriented = w56::orientInMemory(extracted, options.orientExtraBytesBudget);
    } catch (const std::exception& e) {
        if (isAllocationFailure(e)) return failMemory(Stage::Orient, e);
        res.ok = false;
        res.code = kFailPhaseException;
        storeExceptionWhat(res.exceptionWhat, sizeof(res.exceptionWhat), e.what());
        res.failedStage = "orient";
        endStage(Stage::Orient);
        return res;
    } catch (...) {
        res.ok = false;
        res.code = kFailPhaseException;
        storeExceptionWhat(res.exceptionWhat, sizeof(res.exceptionWhat),
                           "unknown exception during orient stage");
        res.failedStage = "orient";
        endStage(Stage::Orient);
        return res;
    }
    res.diag = oriented.diag;
    res.geometry = oriented.geometry;
    res.budgetEstimateUpperBound = oriented.budgetEstimateUpperBound;
    if (!oriented.ok) {
        res.code = oriented.code; // exact W56 code preserved
        res.message = oriented.message;
        res.failedStage = "orient";
        endStage(Stage::Orient);
        return res;
    }
    endStage(Stage::Orient);

    oriented.mesh.stats = extracted.stats;
    res.ok = true;
    res.code = kOk;
    res.message = oriented.message;
    res.mesh = std::move(oriented.mesh);
    res.oriented = true;
    return res;
}

// ---- Bounded atomic serialization -------------------------------------------

struct WriteResult {
    bool ok = false;
    std::string code; // W57_OK / W56 geometry code / W57 cap code / W57_FAIL_WRITE
    std::string message;
    bool memoryFailure = false;
    bool tempCreated = false;
    std::filesystem::path tempPath;
    char exceptionWhat[192] = {};
    unsigned long sehCode = 0;
};

// Same contract as w56::writeMeshAtomic (validate before creating any
// file; sibling temp + MoveFileExW), with the W57 temp suffix and
// allocation-failure mapping for the serialize stage. A failure during
// writePly leaves the partial temp in place (by design; nothing in W57
// deletes artifacts).
[[nodiscard]] inline WriteResult writeMeshAtomicBounded(const std::filesystem::path& destination,
                                                        const arcmesh::Mesh& mesh,
                                                        MemorySampler* sampler, bool cappedHere)
{
    WriteResult out;
    if (sampler != nullptr) sampler->setStage(Stage::Serialize);
    w56::GeometryValidation geom;
    try {
        geom = w56::validateGeometrySerialized(mesh);
    } catch (const std::exception& e) {
        if (isAllocationFailure(e)) {
            out.memoryFailure = true;
            out.code = cappedHere ? capCodeFor(Stage::Serialize) : kFailBadAlloc;
            storeExceptionWhat(out.exceptionWhat, sizeof(out.exceptionWhat), e.what());
            return out;
        }
        out.code = kFailPhaseException;
        storeExceptionWhat(out.exceptionWhat, sizeof(out.exceptionWhat), e.what());
        return out;
    }
    if (!geom.ok) {
        out.code = geom.code;
        out.message = geom.message;
        return out;
    }
    const std::filesystem::path temp(destination.string() + ".w57tmp");
    out.tempPath = temp;
    try {
        arcmesh::writePly(temp, mesh);
    } catch (const std::exception& e) {
        out.tempCreated = std::filesystem::exists(temp);
        if (isAllocationFailure(e)) {
            out.memoryFailure = true;
            out.code = cappedHere ? capCodeFor(Stage::Serialize) : kFailBadAlloc;
            storeExceptionWhat(out.exceptionWhat, sizeof(out.exceptionWhat), e.what());
            return out;
        }
        out.code = kFailWrite;
        storeExceptionWhat(out.exceptionWhat, sizeof(out.exceptionWhat), e.what());
        return out;
    }
    out.tempCreated = true; // until successfully moved
    if (!::MoveFileExW(temp.wstring().c_str(), destination.wstring().c_str(),
                       MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        out.code = kFailWrite;
        out.message = "MoveFileExW failed gle=" + std::to_string(::GetLastError()) +
                      " temp=" + temp.string() + " dest=" + destination.string();
        return out;
    }
    out.tempCreated = false; // moved onto destination
    out.ok = true;
    out.code = kOk;
    return out;
}

inline void fillSamplerTelemetry(Telemetry& telem, const MemorySampler* sampler)
{
    if (sampler == nullptr) return;
    telem.peakPrivateSampler = sampler->peakPrivate();
    telem.peakWorkingSetSampler = sampler->peakWorkingSet();
    telem.samples = sampler->samples();
    for (std::size_t i = 0; i < static_cast<std::size_t>(Stage::Count); ++i) {
        const Stage s = static_cast<Stage>(static_cast<int>(i));
        telem.stagePeakPrivate[i] = sampler->stagePeakPrivate(s);
        telem.stagePeakWorkingSet[i] = sampler->stagePeakWorkingSet(s);
    }
}

} // namespace w57
