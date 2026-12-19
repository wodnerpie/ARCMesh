// W59 bounded native CPU runner core (evaluation only, isolated successor
// to W58). Retains the W58 stack-precommit, demand-preflight, fault
// classification and mesh-parity semantics (below) and fixes the W58
// owned-Job accounting gap: W58 accepted jobActiveProcessesAfterWait==1
// (maxDuring-1) without identifying the residual member, and its
// worker-owned stage arms were never queried after exit. W59 diagnosis
// (tools/w59_probe.cpp) proved the residual member is conhost.exe, a
// console helper the OS creates for a console child (parent == worker),
// which inherits Job membership and exits shortly after the worker;
// the launcher/creator is never a member (IsProcessInJob==false, never
// in the PID list). W59 therefore (a) creates workers DETACHED_PROCESS
// so no conhost joins the Job, (b) makes every capped path launcher-
// owned (inherited handle adopted by the worker; a capped direct worker
// refuses), and (c) requires affirmative accounting-zero AND empty
// PID list while the launcher's Job handle is still open before the
// staged PLY may be published (decidePublication).
//
// Fixes two W57 failures (diagnosed in tools/w59_diag/, see
// Docs/07_validation/w58_bounded_runner.md):
//
//  1. W57 forced-cap tests asserted that a relative delta (+4MiB extract,
//     +256KiB orient) over a live-private snapshot MUST refuse. That is not
//     a contract: a Job Object limits *committed* private bytes, and in a
//     warmed process extraction allocations are largely served from
//     already-committed free heap segments, so incremental commit can be
//     far below allocation demand and a stage can legitimately succeed
//     inside the budget. (Cold, the small-sphere extract transient commit
//     peak is ~exactly +4MiB, which is why the W57 assertion was razor-edge
//     and flipped with heap state / sampler-thread presence.)
//     W59 therefore refuses *before* a stage when a rigorous lower bound
//     on that stage's simultaneous live allocation demand, plus a fixed
//     reporting reserve, exceeds the stage budget. The lower bounds below
//     count allocation bytes that provably coexist at a known point in a
//     successful stage run (subset cells / mesh copies / solver vectors /
//     PLY body reserve), computed allocation-free from the field/mesh.
//     A delta below lower-bound+reserve refuses deterministically, cold
//     or warm; a delta above it may succeed or fail at the hard Job cap,
//     and success inside the budget is correct behaviour, not a failure.
//
//  2. W57's SEH shield converted ANY hardware fault under a cap into the
//     stage cap code, counting STATUS_STACK_OVERFLOW (0xC00000FD) as a
//     graceful CAP_ORIENT refusal. Diagnosis: when committed memory is at
//     the Job limit, a main-thread stack-growth commit (guard-page
//     expansion) fails and the OS delivers 0xC00000FD instead of growing
//     the stack; the fault address sits at RSP on the stack guard page
//     ~20KiB below the initial stack top regardless of stack reserve
//     size (1MiB and 8MiB reserves fault identically), and precommitting
//     stack pages before any cap is applied converts the fault to a
//     clean std::bad_alloc. W59 (a) precommits ~1.6MiB of main-thread
//     stack before any Job limit exists (binaries are linked with a 4MiB
//     stack reserve; reserve alone does not commit pages), (b) refuses
//     by preflight before exhausting commit, leaving kReserveBytes
//     untouched for exception/report paths, (c) never raises a cap to
//     write the report or the output (stage-policy transitions happen
//     only at stage boundaries after a capped stage has completed), and
//     (d) classifies every hardware fault as the distinct code
//     W59_FAIL_HARDWARE_FAULT -- never as a cap refusal and never as an
//     acceptable outcome. std::bad_alloc under an active cap is the only
//     allocation-failure path mapped to a cap code.
//
// Stage model: load -> extract -> validate -> orient -> serialize, over
// the unchanged W56 seam (validateBlocks, validateGeometrySerialized,
// orientInMemory, same config checks/codes). Non-memory failures keep
// their exact W56 codes. The hard Job cap (JOB_OBJECT_LIMIT_JOB_MEMORY |
// JOB_OBJECT_LIMIT_PROCESS_MEMORY) remains the OS backstop inside every
// stage and, for every capped policy, is owned by the launcher and held
// through load, write and exit (whole: fixed at launch; stage policies:
// adjusted by the worker at stage boundaries on the inherited handle).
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
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <map>
#include <malloc.h>
#include <new>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace w59 {

inline constexpr const char* kOk = "W59_OK";
inline constexpr const char* kOkDisabled = "W59_OK_DISABLED";
inline constexpr const char* kFailInputHash = "W59_FAIL_INPUT_HASH";
inline constexpr const char* kFailJobUnavailable = "W59_FAIL_JOB_UNAVAILABLE";
inline constexpr const char* kFailCapLoad = "W59_FAIL_MEMORY_CAP_LOAD";
inline constexpr const char* kFailCapExtract = "W59_FAIL_MEMORY_CAP_EXTRACT";
inline constexpr const char* kFailCapValidate = "W59_FAIL_MEMORY_CAP_VALIDATE";
inline constexpr const char* kFailCapOrient = "W59_FAIL_MEMORY_CAP_ORIENT";
inline constexpr const char* kFailCapSerialize = "W59_FAIL_MEMORY_CAP_SERIALIZE";
inline constexpr const char* kFailBadAlloc = "W59_FAIL_BAD_ALLOC";
inline constexpr const char* kFailPhaseException = "W59_FAIL_PHASE_EXCEPTION";
inline constexpr const char* kFailHardwareFault = "W59_FAIL_HARDWARE_FAULT";
inline constexpr const char* kFailWrite = "W59_FAIL_WRITE";

// Bytes kept below every hard cap for exception handling, report
// formatting and stream buffers. Stage preflight refuses before payload
// allocations can consume this reserve, and no code path raises a cap to
// recover it.
inline constexpr std::uint64_t kReserveBytes = 1ull << 21; // 2 MiB
inline constexpr std::uint64_t kGenerousLimitBytes = 8ull << 30; // 8 GiB
inline constexpr std::uint64_t kNoLimit = std::numeric_limits<std::uint64_t>::max();
// Stack frames precommitted before any cap (each frame touches a 4KiB
// buffer). Requires a >= 4MiB stack reserve at link time (build bats
// pass /link /STACK:4194304); committing is what matters, not reserving.
inline constexpr int kStackPrecommitFrames = 384;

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
    return dynamic_cast<const std::bad_alloc*>(&e) != nullptr;
}

inline void storeExceptionWhat(char* dst, std::size_t dstSize, const char* what)
{
    if (dst == nullptr || dstSize == 0) return;
    std::snprintf(dst, dstSize, "%s", what != nullptr ? what : "(null)");
}

// Allocation-free shield classification. Hardware faults are ALWAYS the
// distinct hardware-fault code, capped or not (the W57 blanket mapping
// shield-SEH + capped -> cap code is the bug being fixed).
enum ShieldStatus : int {
    ShieldOk = 0, ShieldBadAlloc = 1, ShieldException = 2, ShieldUnknown = 3, ShieldSeh = 4
};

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

inline const char* classifyShieldCode(int status, bool cappedHere, Stage stage)
{
    if (status == ShieldSeh) return kFailHardwareFault;
    if (status == ShieldBadAlloc) return cappedHere ? capCodeFor(stage) : kFailBadAlloc;
    return kFailPhaseException;
}

inline bool isHardwareFaultStatus(int status) { return status == ShieldSeh; }

// ---- Stack precommit ---------------------------------------------------------

namespace detail59 {
volatile char* stackSink = nullptr;
__declspec(noinline) int touchStackRec(int frames)
{
    char buf[4096];
    std::memset(buf, 1, sizeof(buf));
    stackSink = buf; // buf address escapes: frame cannot be elided
    volatile char s = buf[2048];
    if (frames <= 1) return static_cast<int>(s);
    return touchStackRec(frames - 1) + static_cast<int>(s) + buf[0];
}
} // namespace detail59

// Commit main-thread stack pages down to a deep watermark while no Job
// limit is in effect. Committed stack pages stay committed after the
// frames pop, so later deep call chains (solver, exception unwinding)
// reuse them instead of needing a commit that a saturated Job cap would
// refuse -- the exact conversion diagnosed between 0xC00000FD (no
// precommit) and clean std::bad_alloc (precommit >= 4 frames; 384 used).
inline void precommitStack()
{
    volatile int r = detail59::touchStackRec(kStackPrecommitFrames);
    (void)r;
}

// ---- SEH capture (scalars only; safe inside a filter expression) -------------

struct SehCapture {
    unsigned long code = 0;
    unsigned long long faultAddr = 0;
    unsigned long long faultInfo0 = 0;
    unsigned long long rspAtFault = 0;
    unsigned long long faultRip = 0;
};

__declspec(noinline) inline long sehCaptureFilter(const EXCEPTION_POINTERS* ep, SehCapture* a)
{
    if (ep && ep->ExceptionRecord) {
        a->code = ep->ExceptionRecord->ExceptionCode;
        a->faultInfo0 = ep->ExceptionRecord->NumberParameters > 0
                            ? static_cast<unsigned long long>(ep->ExceptionRecord->ExceptionInformation[0]) : 0;
        a->faultAddr = ep->ExceptionRecord->NumberParameters > 1
                           ? static_cast<unsigned long long>(ep->ExceptionRecord->ExceptionInformation[1]) : 0;
    }
    if (ep && ep->ContextRecord) {
#ifdef _M_X64
        a->rspAtFault = ep->ContextRecord->Rsp;
        a->faultRip = ep->ContextRecord->Rip;
#endif
    }
    return EXCEPTION_EXECUTE_HANDLER;
}

// ---- Saturating arithmetic ---------------------------------------------------

inline bool mulSatU64(std::uint64_t a, std::uint64_t b, std::uint64_t& out)
{
    if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) {
        out = std::numeric_limits<std::uint64_t>::max();
        return false;
    }
    out = a * b;
    return true;
}
inline std::uint64_t addSatU64(std::uint64_t a, std::uint64_t b)
{
    const std::uint64_t s = a + b;
    return s < a ? std::numeric_limits<std::uint64_t>::max() : s;
}

// ---- Process memory snapshot -------------------------------------------------

struct MemSnapshot {
    std::uint64_t privateBytes = 0;
    std::uint64_t peakPrivateBytes = 0; // PeakPagefileUsage (monotonic commit peak)
    std::uint64_t workingSetBytes = 0;
    std::uint64_t peakWorkingSetBytes = 0;
    bool ok = false;
};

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
    s.peakPrivateBytes = static_cast<std::uint64_t>(c.PeakPagefileUsage);
    s.workingSetBytes = static_cast<std::uint64_t>(c.WorkingSetSize);
    s.peakWorkingSetBytes = static_cast<std::uint64_t>(c.PeakWorkingSetSize);
    return s;
}

// Retained for diagnostics/tests only. W59 policy baselines are current
// committed private at stage entry; _heapmin was measured to return 0
// with private unchanged (fragmented free segments are not released),
// so no W59 limit depends on it.
inline void shrinkHeapToLive() { (void)_heapmin(); }

// ---- Job Object cap ----------------------------------------------------------
// W59: the shipped runner paths are parent-owned. The launcher creates the
// Job, assigns the suspended worker, sets the initial limit, and passes an
// inheritable duplicate handle to the worker, which adopts it
// (adoptInherited) and only adjusts limits at stage boundaries on that same
// object. The launcher's own handle stays open through exit and drain, so
// it can affirmatively query zero members before any publication.
// init() (create + self-assign) is retained ONLY as an in-process test seam
// for w59_tests; no runner worker path calls it for a capped run (a capped
// direct worker refuses, see w59_runner.cpp). No limit ever sets
// JOB_OBJECT_LIMIT_BREAKAWAY_OK or SILENT_BREAKAWAY_OK, so descendants of
// the worker inherit membership and cannot escape the Job.

class JobCap {
public:
    JobCap() = default;
    JobCap(const JobCap&) = delete;
    JobCap& operator=(const JobCap&) = delete;
    ~JobCap()
    {
        if (job_ != nullptr) ::CloseHandle(job_);
    }

    // Test seam only (in-process unit tests); runner workers must use
    // adoptInherited so every capped path stays parent-visible.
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

    // Adopt the launcher-owned Job handle inherited at worker creation.
    // Verifies this process is actually a member (IsProcessInJob) and that
    // the handle answers an extended-limit query; takes ownership of the
    // inherited handle value (closed in the destructor; the launcher's own
    // handle keeps the Job alive regardless).
    bool adoptInherited(HANDLE inherited, std::string& error)
    {
        if (inherited == nullptr || inherited == INVALID_HANDLE_VALUE) {
            error = "adoptInherited: null/invalid handle";
            return false;
        }
        BOOL inJob = FALSE;
        if (!::IsProcessInJob(::GetCurrentProcess(), inherited, &inJob) || !inJob) {
            error = "adoptInherited: IsProcessInJob(self) not a member gle=" +
                    std::to_string(::GetLastError());
            return false;
        }
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION info{};
        if (!::QueryInformationJobObject(inherited, JobObjectExtendedLimitInformation,
                                         &info, sizeof(info), nullptr)) {
            error = "adoptInherited: QueryInformationJobObject(extended) gle=" +
                    std::to_string(::GetLastError());
            return false;
        }
        job_ = inherited;
        active_ = true;
        limit_ = static_cast<std::uint64_t>(info.JobMemoryLimit != 0
                                                ? info.JobMemoryLimit
                                                : kNoLimit);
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

// ---- Job accounting / PID-list queries (parent side) -------------------------
// The zero-member proof requires BOTH queries to affirmatively report empty
// while the Job handle is still open: accounting ActiveProcesses==0 AND
// JobObjectBasicProcessIdList assigned==0 with an empty list. A query
// failure is never a pass (ok==false). The PID-list query grows its buffer
// on ERROR_MORE_DATA / ERROR_INSUFFICIENT_BUFFER and also treats a
// "successful" truncated snapshot (in-list < assigned) as insufficient and
// retries, because the member set can change between calls; it is bounded
// (<=4096 entries) and reports ok==false if it cannot get a complete list.

struct JobAccounting {
    bool ok = false;
    unsigned long gle = 0;
    unsigned long active = 0;
    unsigned long total = 0;
    unsigned long terminated = 0;
};

inline JobAccounting queryJobAccounting(HANDLE hJob)
{
    JobAccounting r;
    if (hJob == nullptr || hJob == INVALID_HANDLE_VALUE) { r.gle = ERROR_INVALID_HANDLE; return r; }
    JOBOBJECT_BASIC_ACCOUNTING_INFORMATION acc{};
    ::SetLastError(0);
    const BOOL ok = ::QueryInformationJobObject(hJob, JobObjectBasicAccountingInformation,
                                                &acc, sizeof(acc), nullptr);
    r.gle = ::GetLastError();
    r.ok = ok != FALSE;
    if (ok) {
        r.active = acc.ActiveProcesses;
        r.total = acc.TotalProcesses;
        r.terminated = acc.TotalTerminatedProcesses;
    }
    return r;
}

struct JobPidList {
    bool ok = false;
    unsigned long gle = 0;
    unsigned long assigned = 0;
    std::vector<unsigned long> pids;
    int attempts = 0;
};

inline JobPidList queryJobProcessIdList(HANDLE hJob, std::size_t initialCap = 8)
{
    JobPidList r;
    if (hJob == nullptr || hJob == INVALID_HANDLE_VALUE) { r.gle = ERROR_INVALID_HANDLE; return r; }
    std::size_t cap = initialCap == 0 ? 8 : initialCap;
    for (int attempt = 0; attempt < 16; ++attempt) {
        ++r.attempts;
        const std::size_t bytes =
            offsetof(JOBOBJECT_BASIC_PROCESS_ID_LIST, ProcessIdList[0]) + cap * sizeof(ULONG_PTR);
        std::vector<char> raw(bytes, 0);
        auto* buf = reinterpret_cast<JOBOBJECT_BASIC_PROCESS_ID_LIST*>(raw.data());
        ::SetLastError(0);
        const BOOL ok = ::QueryInformationJobObject(hJob, JobObjectBasicProcessIdList,
                                                    buf, static_cast<DWORD>(bytes), nullptr);
        r.gle = ::GetLastError();
        if (ok) {
            r.assigned = buf->NumberOfAssignedProcesses;
            const unsigned long listed = buf->NumberOfProcessIdsInList;
            if (listed < r.assigned) {
                // Truncated snapshot despite success: grow and retry so a
                // pass is never based on a partial list.
                std::size_t need = static_cast<std::size_t>(r.assigned) + 4;
                if (need <= cap) need = cap * 2;
                if (need > 4096) return r;
                cap = need;
                continue;
            }
            r.pids.clear();
            for (unsigned long i = 0; i < listed; ++i)
                r.pids.push_back(static_cast<unsigned long>(buf->ProcessIdList[i]));
            r.ok = true;
            return r;
        }
        r.assigned = buf->NumberOfAssignedProcesses;
        if (r.gle == ERROR_MORE_DATA || r.gle == ERROR_INSUFFICIENT_BUFFER) {
            std::size_t need = cap * 2;
            if (buf->NumberOfAssignedProcesses > need) need = buf->NumberOfAssignedProcesses + 4;
            if (buf->NumberOfProcessIdsInList > need) need = buf->NumberOfProcessIdsInList + 4;
            if (need > 4096) return r;
            cap = need;
            continue;
        }
        return r; // ok==false with gle recorded: never a pass
    }
    r.gle = ERROR_MORE_DATA;
    return r;
}

inline bool processInJob(HANDLE hProcess, HANDLE hJob, unsigned long& gleOut)
{
    BOOL inJob = FALSE;
    ::SetLastError(0);
    const BOOL ok = ::IsProcessInJob(hProcess, hJob, &inJob);
    gleOut = ::GetLastError();
    return ok != FALSE && inJob != FALSE;
}

// A PID from this Job's own list may be terminated by the launcher only if
// it cannot be the launcher itself, idle, or System. The launcher further
// re-verifies IsProcessInJob on an opened handle before terminating.
inline bool pidSafeForOwnedTermination(unsigned long pid, unsigned long launcherPid)
{
    return pid != 0 && pid != 4 && pid != launcherPid;
}

// Publication decision (single testable seam): the staged PLY may be moved
// to its final destination only when the worker succeeded, exited cleanly
// (no timed-out, no member outlived it, no owned process had to be
// terminated), and the final affirmative zero proof holds (accounting zero
// AND PID list empty, queried successfully while the Job handle was open).
// Any query failure, drain timeout, injected query failure, or telemetry
// failure blocks publication.
struct PublicationInputs {
    bool workerExitZero = false;
    bool timedOut = false;
    bool cleanExitVerified = false;
    bool finalZeroVerified = false;
    bool finalQueryOk = false;
    bool queryFailureInjected = false;
    bool countersOk = false;
};

inline bool decidePublication(const PublicationInputs& in)
{
    return in.workerExitZero && !in.timedOut && in.cleanExitVerified && in.finalZeroVerified &&
           in.finalQueryOk && !in.queryFailureInjected && in.countersOk;
}

// ---- Memory sampler ----------------------------------------------------------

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
    std::uint64_t stagePeakPrivate(Stage s) const { return stagePeak_[static_cast<std::size_t>(s)].load(); }
    std::uint64_t stagePeakWorkingSet(Stage s) const { return stagePeakWs_[static_cast<std::size_t>(s)].load(); }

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

// ---- Stage control / telemetry -----------------------------------------------

struct StageControl {
    std::uint64_t limit[static_cast<std::size_t>(Stage::Count)] = {kNoLimit, kNoLimit, kNoLimit, kNoLimit, kNoLimit};
    bool active[static_cast<std::size_t>(Stage::Count)] = {false, false, false, false, false};
    std::uint64_t reserveBytes = kReserveBytes;
};

struct Telemetry {
    std::uint64_t privateAtStageStart[static_cast<std::size_t>(Stage::Count)] = {};
    std::uint64_t privateAtStageEnd[static_cast<std::size_t>(Stage::Count)] = {};
    std::uint64_t peakAtStageStart[static_cast<std::size_t>(Stage::Count)] = {};
    std::uint64_t peakAtStageEnd[static_cast<std::size_t>(Stage::Count)] = {};
    std::uint64_t limitInStage[static_cast<std::size_t>(Stage::Count)] =
        {kNoLimit, kNoLimit, kNoLimit, kNoLimit, kNoLimit};
    std::uint64_t lowerBoundInStage[static_cast<std::size_t>(Stage::Count)] = {};
    bool capActive = false;
    std::string capPolicy; // none|whole|extract|orient|serialize
    std::uint64_t capBytes = 0;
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
    std::string failedStage;
    bool memoryFailure = false;
    bool hardwareFault = false;
    char refusalKind[16] = {};      // preflight|allocation|hardware|phase|none
    char codeFixed[64] = {};        // shield-synthesised codes (no allocation)
    bool codeFixedSet = false;
    arcmesh::Mesh mesh;
    bool oriented = false;
    w54::Diag diag;
    w56::GeometryValidation geometry;
    std::uint64_t budgetEstimateUpperBound = 0;
    std::uint64_t orientExtraBytesBudget = 0;
    std::size_t extractedVertices = 0;
    std::size_t extractedFaces = 0;
    long long misorientedBefore = -1;
    long long boundaryBefore = -1;
    long long nonManifoldBefore = -1;
    arcmesh::MeshStats extractStats;
    bool extractStatsValid = false;
    char exceptionWhat[192] = {};
    unsigned long sehCode = 0;
};

inline const char* effectiveCode(const BoundedResult& r)
{
    return r.codeFixedSet ? r.codeFixed : r.code.c_str();
}

struct Hooks {
    std::function<void(Stage)> beforeStage;
};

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

// ---- Rigorous allocation-demand lower bounds (allocation-free) ---------------
// Each bound counts bytes of allocations that provably coexist at one
// point in a successful run of the stage. They are lower bounds on live
// allocation demand, deliberately ignoring container growth over-allocation,
// allocator rounding, map/set node overhead beyond the stored value, and
// every allocation not enumerated -- all of which only increase demand.

// Replica of the extractor's CellRecord layout (marching_cubes.cpp).
struct CellRecordReplica {
    std::int64_t x = 0, y = 0, z = 0;
    std::array<float, 8> value{};
};

inline std::uint64_t extractLowerBoundBytes(const arcmesh::FusionResult& field,
                                            const arcmesh::MarchingCubesOptions& options,
                                            std::uint64_t* outSubsetCells = nullptr)
{
    const std::uint64_t satMax = std::numeric_limits<std::uint64_t>::max();
    if (outSubsetCells) *outSubsetCells = 0;
    if (field.blockSize == 0 || field.blocks.empty()) return 0;
    constexpr int kCornerX[8] = {0, 1, 0, 1, 0, 1, 0, 1};
    constexpr int kCornerY[8] = {0, 0, 1, 1, 0, 0, 1, 1};
    constexpr int kCornerZ[8] = {0, 0, 0, 0, 1, 1, 1, 1};
    std::uint64_t subset = 0;
    for (const auto& block : field.blocks) {
        const std::int64_t baseX = block.key.x * static_cast<std::int64_t>(field.blockSize);
        const std::int64_t baseY = block.key.y * static_cast<std::int64_t>(field.blockSize);
        const std::int64_t baseZ = block.key.z * static_cast<std::int64_t>(field.blockSize);
        for (std::uint32_t lz = 0; lz < field.blockSize; ++lz)
            for (std::uint32_t ly = 0; ly < field.blockSize; ++ly)
                for (std::uint32_t lx = 0; lx < field.blockSize; ++lx) {
                    const std::int64_t cx = baseX + lx, cy = baseY + ly, cz = baseZ + lz;
                    bool supported = true, anyIn = false, anyOut = false;
                    for (int c = 0; c < 8; ++c) {
                        const auto vox = arcmesh::voxelAtCoord(field, cx + kCornerX[c], cy + kCornerY[c], cz + kCornerZ[c]);
                        if (!vox.has_value() || !(vox->weight > 0.0f) || vox->weight < options.minWeight) {
                            supported = false;
                            break;
                        }
                        if (static_cast<double>(vox->tsdf) <= options.iso) anyIn = true; else anyOut = true;
                    }
                    if (supported && anyIn && anyOut) ++subset;
                }
    }
    if (outSubsetCells) *outSubsetCells = subset;
    if (subset == 0) return 0;
    // Unique crossing edges >= ceil(3*subset/4): every bracketing cube has
    // >= 3 crossing edges and each grid edge belongs to <= 4 cells.
    std::uint64_t vLb = 0;
    if (!mulSatU64(subset, 3, vLb)) return satMax;
    vLb = (vLb + 3) / 4;
    using VertexIdMap = std::map<std::pair<arcmesh::EdgeKey, std::uint8_t>, std::uint32_t>;
    using CellSet = std::set<std::array<std::int64_t, 3>>;
    const std::uint64_t perCell =
        sizeof(CellRecordReplica) +
        (3 * sizeof(int) + 3 * sizeof(std::uint32_t) + 3 * sizeof(arcmesh::EdgeKey)) + // loop inner vectors, >= 1 loop/cell
        (3 * sizeof(std::array<std::uint32_t, 3>)) +                                     // >= 1 triangle/cell
        sizeof(CellSet::value_type);                                                     // extractedCells_ node value
    const std::uint64_t perVertex =
        2 * sizeof(arcmesh::MeshVertex) + sizeof(std::uint32_t) + sizeof(VertexIdMap::value_type);
    std::uint64_t a = 0, b = 0;
    if (!mulSatU64(subset, perCell, a) || !mulSatU64(vLb, perVertex, b)) return satMax;
    return addSatU64(a, b);
}

// validateGeometrySerialized allocates fpos+fnrm (24V) up front and holds
// both for the whole call.
inline std::uint64_t validateLowerBoundBytes(std::size_t vertexCount)
{
    std::uint64_t out = 0;
    if (!mulSatU64(static_cast<std::uint64_t>(vertexCount), 24, out))
        return std::numeric_limits<std::uint64_t>::max();
    return out;
}

// Successful orient run (guaranteed to reach the solver: the caller has
// just passed the identical validateGeometrySerialized gate). Simultaneous
// phases: (A) float mesh + duplicate-check sorted vector; (B) float mesh +
// faceKeys + canonical order/rank vectors; (D) float mesh + output mesh
// copy + flip vector. Bound = max phase.
inline std::uint64_t orientLowerBoundBytes(std::size_t vertexCount, std::size_t faceCount)
{
    const std::uint64_t satMax = std::numeric_limits<std::uint64_t>::max();
    const std::uint64_t V = vertexCount, F = faceCount;
    std::uint64_t fm = 0, a = 0, b = 0, d = 0, t = 0;
    const std::uint64_t perEl = sizeof(std::pair<std::array<std::uint32_t, 3>, int>);
    if (!mulSatU64(V, 2 * sizeof(std::array<float, 3>), fm)) return satMax;
    if (!mulSatU64(F, sizeof(std::array<std::uint32_t, 3>), t)) return satMax;
    fm = addSatU64(fm, t);
    // A
    if (!mulSatU64(F, perEl, t)) return satMax;
    a = addSatU64(fm, t);
    // B
    if (!mulSatU64(F, sizeof(w54::detail::FaceKey) + 2 * sizeof(int), t)) return satMax;
    b = addSatU64(fm, t);
    // D
    if (!mulSatU64(V, sizeof(arcmesh::MeshVertex), t)) return satMax;
    d = addSatU64(fm, t);
    if (!mulSatU64(F, sizeof(std::array<std::uint32_t, 3>) + sizeof(std::uint8_t), t)) return satMax;
    d = addSatU64(d, t);
    std::uint64_t m = a > b ? a : b;
    return d > m ? d : m;
}

// writePly reserves F*13 + V*28 bytes for the body vector in one request.
inline std::uint64_t serializeLowerBoundBytes(std::size_t vertexCount, std::size_t faceCount)
{
    std::uint64_t a = 0, b = 0;
    if (!mulSatU64(static_cast<std::uint64_t>(vertexCount), 28, a) ||
        !mulSatU64(static_cast<std::uint64_t>(faceCount), 13, b)) {
        return std::numeric_limits<std::uint64_t>::max();
    }
    const std::uint64_t v = validateLowerBoundBytes(vertexCount);
    const std::uint64_t s = addSatU64(a, b);
    return s > v ? s : v;
}

// True iff baseline + lowerBound + reserve would exceed limit (saturating).
inline bool preflightRefuses(std::uint64_t baseline, std::uint64_t limit,
                             std::uint64_t lowerBound, std::uint64_t reserve)
{
    return addSatU64(addSatU64(baseline, lowerBound), reserve) > limit;
}

// ---- Bounded composition -----------------------------------------------------

[[nodiscard]] inline BoundedResult combineBounded(const arcmesh::FusionResult& field,
                                                  const w56::Options& options,
                                                  JobCap* job, MemorySampler* sampler,
                                                  Telemetry& telem, const Hooks& hooks,
                                                  StageControl* control)
{
    BoundedResult res;
    res.orientExtraBytesBudget = options.orientExtraBytesBudget;
    std::snprintf(res.refusalKind, sizeof(res.refusalKind), "none");
    StageControl localControl;
    StageControl* ctrl = control != nullptr ? control : &localControl;
    std::array<std::chrono::steady_clock::time_point, static_cast<std::size_t>(Stage::Count)> stageStart{};
    auto beginStage = [&](Stage s) {
        stageStart[static_cast<std::size_t>(s)] = std::chrono::steady_clock::now();
        const MemSnapshot snap = snapshotMemory();
        telem.privateAtStageStart[static_cast<std::size_t>(s)] = snap.privateBytes;
        telem.peakAtStageStart[static_cast<std::size_t>(s)] = snap.peakPrivateBytes;
        if (sampler != nullptr) sampler->setStage(s);
        if (hooks.beforeStage) hooks.beforeStage(s);
        const std::size_t i = static_cast<std::size_t>(s);
        telem.limitInStage[i] = ctrl->active[i] ? ctrl->limit[i]
                                : (job != nullptr && job->active() ? job->limit() : kNoLimit);
        if (!ctrl->active[i] && telem.limitInStage[i] == kNoLimit) {
            // no payload cap in effect for this stage
        }
        // Refresh baseline after the hook: hooks snapshot for their own
        // limit computation but must not allocate payload; current private
        // here is the preflight baseline (hook allocations, if any, are
        // honestly included).
        const MemSnapshot snap2 = snapshotMemory();
        telem.privateAtStageStart[i] = snap2.privateBytes;
        telem.peakAtStageStart[i] = snap2.peakPrivateBytes;
        if (ctrl->active[i]) {
            // Re-derive a hook-set relative limit from refreshed baseline is
            // the worker hook's job (it receives telem by reference); here
            // we only trust ctrl->limit as set by the hook.
        }
    };
    auto endStage = [&](Stage s) {
        const MemSnapshot snap = snapshotMemory();
        telem.privateAtStageEnd[static_cast<std::size_t>(s)] = snap.privateBytes;
        telem.peakAtStageEnd[static_cast<std::size_t>(s)] = snap.peakPrivateBytes;
        telem.stageSeconds[static_cast<std::size_t>(s)] = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - stageStart[static_cast<std::size_t>(s)]).count();
    };
    auto capped = [&](Stage s) { return ctrl->active[static_cast<std::size_t>(s)]; };
    auto failMemory = [&](Stage s, const std::exception& e) {
        res.ok = false;
        res.memoryFailure = true;
        std::snprintf(res.refusalKind, sizeof(res.refusalKind), "allocation");
        res.failedStage = stageName(s);
        res.code = capped(s) ? capCodeFor(s) : kFailBadAlloc;
        storeExceptionWhat(res.exceptionWhat, sizeof(res.exceptionWhat), e.what());
        res.mesh = arcmesh::Mesh{};
        endStage(s);
        return res;
    };
    auto failPreflight = [&](Stage s, std::uint64_t lowerBound) {
        const std::size_t i = static_cast<std::size_t>(s);
        telem.lowerBoundInStage[i] = lowerBound;
        res.ok = false;
        res.memoryFailure = true;
        std::snprintf(res.refusalKind, sizeof(res.refusalKind), "preflight");
        res.failedStage = stageName(s);
        res.code = capCodeFor(s);
        char buf[192];
        std::snprintf(buf, sizeof(buf),
                      "preflight refusal at stage %s: baseline=%llu lowerBound=%llu reserve=%llu limit=%llu",
                      stageName(s),
                      static_cast<unsigned long long>(telem.privateAtStageStart[i]),
                      static_cast<unsigned long long>(lowerBound),
                      static_cast<unsigned long long>(ctrl->reserveBytes),
                      static_cast<unsigned long long>(ctrl->limit[i]));
        storeExceptionWhat(res.exceptionWhat, sizeof(res.exceptionWhat), buf);
        res.mesh = arcmesh::Mesh{};
        endStage(s);
        return res;
    };
    auto preflight = [&](Stage s, std::uint64_t lowerBound) {
        const std::size_t i = static_cast<std::size_t>(s);
        telem.lowerBoundInStage[i] = lowerBound;
        if (!ctrl->active[i]) return false;
        return preflightRefuses(telem.privateAtStageStart[i], ctrl->limit[i], lowerBound, ctrl->reserveBytes);
    };

    // Config checks identical to w56::combine.
    if (options.orientEnabled && !options.extract.conflictLocalTriangulation) {
        res.code = w56::kFailInvalidConfig;
        res.message = "orientEnabled requires conflictLocalTriangulation (W53 candidate extraction)";
        res.failedStage = "validate";
        std::snprintf(res.refusalKind, sizeof(res.refusalKind), "phase");
        return res;
    }
    if (options.extract.conflictLocalTriangulation && options.extract.strictNoSharedFaceDiagonals) {
        res.code = w56::kFailInvalidConfig;
        res.message = "conflictLocalTriangulation + strictNoSharedFaceDiagonals is invalid";
        res.failedStage = "validate";
        std::snprintf(res.refusalKind, sizeof(res.refusalKind), "phase");
        return res;
    }

    // Stage: extract (block validation first, allocation-light).
    beginStage(Stage::Extract);
    arcmesh::Mesh extracted;
    try {
        const w56::BlockValidation blocks = w56::validateBlocks(field);
        if (!blocks.ok) {
            res.code = blocks.code;
            res.message = blocks.message;
            res.failedStage = "extract";
            std::snprintf(res.refusalKind, sizeof(res.refusalKind), "phase");
            endStage(Stage::Extract);
            return res;
        }
        const std::uint64_t lb = extractLowerBoundBytes(field, options.extract);
        if (preflight(Stage::Extract, lb)) return failPreflight(Stage::Extract, lb);
        extracted = arcmesh::extractSurface(field, options.extract);
    } catch (const std::exception& e) {
        if (isAllocationFailure(e)) return failMemory(Stage::Extract, e);
        res.ok = false;
        res.code = w56::kFailExtraction;
        res.message = e.what();
        res.failedStage = "extract";
        std::snprintf(res.refusalKind, sizeof(res.refusalKind), "phase");
        endStage(Stage::Extract);
        return res;
    } catch (...) {
        res.ok = false;
        res.code = kFailPhaseException;
        storeExceptionWhat(res.exceptionWhat, sizeof(res.exceptionWhat),
                           "unknown exception during extract stage");
        res.failedStage = "extract";
        std::snprintf(res.refusalKind, sizeof(res.refusalKind), "phase");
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
        res.misorientedBefore = -1;
    }
    endStage(Stage::Extract);

    // Stage: validate.
    beginStage(Stage::Validate);
    {
        const std::uint64_t lb = validateLowerBoundBytes(extracted.vertices.size());
        if (preflight(Stage::Validate, lb)) return failPreflight(Stage::Validate, lb);
    }
    try {
        res.geometry = w56::validateGeometrySerialized(extracted);
    } catch (const std::exception& e) {
        if (isAllocationFailure(e)) return failMemory(Stage::Validate, e);
        res.ok = false;
        res.code = kFailPhaseException;
        storeExceptionWhat(res.exceptionWhat, sizeof(res.exceptionWhat), e.what());
        res.failedStage = "validate";
        std::snprintf(res.refusalKind, sizeof(res.refusalKind), "phase");
        endStage(Stage::Validate);
        return res;
    }
    if (!res.geometry.ok) {
        res.code = res.geometry.code;
        res.message = res.geometry.message;
        res.failedStage = "validate";
        std::snprintf(res.refusalKind, sizeof(res.refusalKind), "phase");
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
        std::snprintf(res.refusalKind, sizeof(res.refusalKind), "none");
        return res;
    }

    // Stage: orient.
    beginStage(Stage::Orient);
    {
        const std::uint64_t lb = orientLowerBoundBytes(extracted.vertices.size(), extracted.triangles.size());
        if (preflight(Stage::Orient, lb)) return failPreflight(Stage::Orient, lb);
    }
    w56::Result oriented;
    try {
        oriented = w56::orientInMemory(extracted, options.orientExtraBytesBudget);
    } catch (const std::exception& e) {
        if (isAllocationFailure(e)) return failMemory(Stage::Orient, e);
        res.ok = false;
        res.code = kFailPhaseException;
        storeExceptionWhat(res.exceptionWhat, sizeof(res.exceptionWhat), e.what());
        res.failedStage = "orient";
        std::snprintf(res.refusalKind, sizeof(res.refusalKind), "phase");
        endStage(Stage::Orient);
        return res;
    } catch (...) {
        res.ok = false;
        res.code = kFailPhaseException;
        storeExceptionWhat(res.exceptionWhat, sizeof(res.exceptionWhat),
                           "unknown exception during orient stage");
        res.failedStage = "orient";
        std::snprintf(res.refusalKind, sizeof(res.refusalKind), "phase");
        endStage(Stage::Orient);
        return res;
    }
    res.diag = oriented.diag;
    res.geometry = oriented.geometry;
    res.budgetEstimateUpperBound = oriented.budgetEstimateUpperBound;
    if (!oriented.ok) {
        res.code = oriented.code;
        res.message = oriented.message;
        res.failedStage = "orient";
        std::snprintf(res.refusalKind, sizeof(res.refusalKind), "phase");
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
    std::snprintf(res.refusalKind, sizeof(res.refusalKind), "none");
    return res;
}

// ---- Bounded atomic serialization --------------------------------------------

struct WriteResult {
    bool ok = false;
    std::string code;
    std::string message;
    bool memoryFailure = false;
    bool hardwareFault = false;
    char refusalKind[16] = {};
    bool tempCreated = false;
    std::filesystem::path tempPath;
    char exceptionWhat[192] = {};
    unsigned long sehCode = 0;
    WriteResult() { std::snprintf(refusalKind, sizeof(refusalKind), "none"); }
};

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
            std::snprintf(out.refusalKind, sizeof(out.refusalKind), "allocation");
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
    const std::filesystem::path temp(destination.string() + ".w59tmp");
    out.tempPath = temp;
    try {
        arcmesh::writePly(temp, mesh);
    } catch (const std::exception& e) {
        out.tempCreated = std::filesystem::exists(temp);
        if (isAllocationFailure(e)) {
            out.memoryFailure = true;
            std::snprintf(out.refusalKind, sizeof(out.refusalKind), "allocation");
            out.code = cappedHere ? capCodeFor(Stage::Serialize) : kFailBadAlloc;
            storeExceptionWhat(out.exceptionWhat, sizeof(out.exceptionWhat), e.what());
            return out;
        }
        out.code = kFailWrite;
        std::snprintf(out.refusalKind, sizeof(out.refusalKind), "phase");
        storeExceptionWhat(out.exceptionWhat, sizeof(out.exceptionWhat), e.what());
        return out;
    }
    out.tempCreated = true;
    if (!::MoveFileExW(temp.wstring().c_str(), destination.wstring().c_str(),
                       MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        out.code = kFailWrite;
        out.message = "MoveFileExW failed gle=" + std::to_string(::GetLastError()) +
                      " temp=" + temp.string() + " dest=" + destination.string();
        std::snprintf(out.refusalKind, sizeof(out.refusalKind), "phase");
        return out;
    }
    out.tempCreated = false;
    out.ok = true;
    out.code = kOk;
    return out;
}

} // namespace w59
