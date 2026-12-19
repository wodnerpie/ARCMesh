// W59 diagnostic probe (evaluation only, isolated native C++).
// Question: W58 launcher-owned runs reported JobObjectBasicAccountingInformation
// ActiveProcesses=2 while running and 1 after the worker exit+handle close,
// TotalProcesses=2. W58 assumed the residual 1 is the creator without
// identifying it. This probe identifies every member by PID at each stage.
//
// Modes:
//   w59_probe sleeper <ms>                  harmless owned sleeper child
//   w59_probe spawner <exe> <grandchildMs>  child that creates a sleeper grandchild, prints its PID, exits immediately (grandchild outlives it)
//   w59_probe run <base|nolimit|nosuspend> <exe> <sleepMs>
//   w59_probe run-grandchild <exe> <grandchildMs>
// Run mode prints one [W59-PROBE] line per stage with accounting, the actual
// JobObjectBasicProcessIdList (insufficient-buffer handled by growing),
// and IsProcessInJob for launcher (self) and child (by handle while open,
// and by PID-open after). Only PIDs this probe created are ever named.
#define NOMINMAX
#include <windows.h>
#include <tlhelp32.h>

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

std::string pidListStr(const std::vector<unsigned long>& pids)
{
    std::string s = "[";
    for (std::size_t i = 0; i < pids.size(); ++i) {
        if (i) s += ",";
        s += std::to_string(pids[i]);
    }
    s += "]";
    return s;
}

struct PidListResult {
    bool ok = false;
    unsigned long gle = 0;
    unsigned long assigned = 0;
    std::vector<unsigned long> pids;
    int attempts = 0;
    unsigned long firstGle = 0;      // gle from deliberately small first call
    unsigned long firstAssigned = 0; // fields from that call
    unsigned long firstInList = 0;
    bool firstOk = false;
};

// Query JobObjectBasicProcessIdList. First a deliberately 1-entry buffer
// (records insufficient-buffer behaviour), then grow geometrically until
// success or a non-MORE_DATA error. A successful call is a snapshot: the
// member set can change between calls, so callers re-query accounting
// alongside and, for the zero gate, require both in the same drain loop.
PidListResult queryPidList(HANDLE hJob)
{
    PidListResult r;
    auto call = [&](std::size_t cap, JOBOBJECT_BASIC_PROCESS_ID_LIST* buf,
                    std::size_t bytes, unsigned long& gleOut) -> BOOL {
        std::memset(buf, 0, bytes);
        SetLastError(0);
        BOOL ok = QueryInformationJobObject(hJob, JobObjectBasicProcessIdList, buf,
                                            static_cast<DWORD>(bytes), nullptr);
        gleOut = GetLastError();
        (void)cap;
        return ok;
    };
    // Deliberate small-buffer probe.
    {
        std::vector<char> raw(sizeof(JOBOBJECT_BASIC_PROCESS_ID_LIST) + sizeof(ULONG_PTR));
        auto* buf = reinterpret_cast<JOBOBJECT_BASIC_PROCESS_ID_LIST*>(raw.data());
        unsigned long gle = 0;
        BOOL ok = call(1, buf, raw.size(), gle);
        r.firstOk = ok != FALSE;
        r.firstGle = gle;
        r.firstAssigned = buf->NumberOfAssignedProcesses;
        r.firstInList = buf->NumberOfProcessIdsInList;
    }
    std::size_t cap = 4;
    for (int attempt = 0; attempt < 12; ++attempt) {
        r.attempts++;
        const std::size_t bytes = offsetof(JOBOBJECT_BASIC_PROCESS_ID_LIST, ProcessIdList[0]) +
                                  cap * sizeof(ULONG_PTR);
        std::vector<char> raw(bytes);
        auto* buf = reinterpret_cast<JOBOBJECT_BASIC_PROCESS_ID_LIST*>(raw.data());
        unsigned long gle = 0;
        BOOL ok = call(cap, buf, bytes, gle);
        r.gle = gle;
        if (ok) {
            r.ok = true;
            r.assigned = buf->NumberOfAssignedProcesses;
            const unsigned long n = buf->NumberOfProcessIdsInList;
            r.pids.clear();
            for (unsigned long i = 0; i < n && i < cap; ++i)
                r.pids.push_back(static_cast<unsigned long>(buf->ProcessIdList[i]));
            return r;
        }
        r.assigned = buf->NumberOfAssignedProcesses;
        if (gle == ERROR_MORE_DATA || gle == ERROR_INSUFFICIENT_BUFFER) {
            // Grow past reported need if given, else double. Bound the loop:
            // the set can grow concurrently (race); give up >4096 entries.
            std::size_t need = cap * 2;
            if (buf->NumberOfProcessIdsInList > need) need = buf->NumberOfProcessIdsInList + 4;
            if (buf->NumberOfAssignedProcesses > need) need = buf->NumberOfAssignedProcesses + 4;
            if (need > 4096) { r.gle = gle; return r; }
            cap = need;
            continue;
        }
        return r;
    }
    return r;
}

struct AccResult {
    bool ok = false;
    unsigned long gle = 0;
    unsigned long active = 0, total = 0, terminated = 0;
};

AccResult queryAcc(HANDLE hJob)
{
    AccResult r;
    JOBOBJECT_BASIC_ACCOUNTING_INFORMATION acc{};
    SetLastError(0);
    BOOL ok = QueryInformationJobObject(hJob, JobObjectBasicAccountingInformation,
                                        &acc, sizeof(acc), nullptr);
    r.gle = GetLastError();
    r.ok = ok != FALSE;
    if (ok) {
        r.active = acc.ActiveProcesses;
        r.total = acc.TotalProcesses;
        r.terminated = acc.TotalTerminatedProcesses;
    }
    return r;
}

// IsProcessInJob by process handle. Returns gle; inJob set only on success.
unsigned long inJob(HANDLE hJob, HANDLE hProc, bool& inOut, bool& okOut)
{
    BOOL b = FALSE;
    SetLastError(0);
    BOOL ok = IsProcessInJob(hProc, hJob, &b);
    const unsigned long gle = GetLastError();
    okOut = ok != FALSE;
    inOut = ok && b != FALSE;
    return gle;
}

// Identify one candidate owned PID only: image name + parent pid (snapshot
// filtered to this PID; no other PID is recorded or touched).
void describePid(unsigned long pid, const char* tag)
{
    HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
    char image[512] = {};
    DWORD exitCode = 0;
    bool haveExit = false;
    if (h != nullptr) {
        DWORD len = 511;
        QueryFullProcessImageNameA(h, 0, image, &len);
        DWORD ec = 0;
        if (GetExitCodeProcess(h, &ec)) { exitCode = ec; haveExit = true; }
        CloseHandle(h);
    }
    unsigned long parentPid = 0;
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (snap != INVALID_HANDLE_VALUE) {
        PROCESSENTRY32W pe{};
        pe.dwSize = sizeof(pe);
        if (Process32FirstW(snap, &pe)) {
            do {
                if (pe.th32ProcessID == pid) { parentPid = pe.th32ParentProcessID; break; }
            } while (Process32NextW(snap, &pe));
        }
        CloseHandle(snap);
    }
    std::printf("[W59-PROBE] describe stage=%s pid=%lu parentPid=%lu image=%s exitCodeKnown=%d exitCode=%lu gle=%lu\n",
                tag, pid, parentPid, image[0] ? image : "(none)", haveExit ? 1 : 0,
                exitCode, GetLastError());
    std::fflush(stdout);
}

void stage(const char* tag, HANDLE hJob, unsigned long launcherPid,
           unsigned long childPid, HANDLE childHandleOrNull)
{
    const AccResult acc = queryAcc(hJob);
    const PidListResult pl = queryPidList(hJob);
    bool selfIn = false, selfOk = false;
    const unsigned long selfGle = inJob(hJob, GetCurrentProcess(), selfIn, selfOk);
    bool childIn = false, childOk = false;
    unsigned long childGle = 0;
    if (childHandleOrNull != nullptr) childGle = inJob(hJob, childHandleOrNull, childIn, childOk);
    std::printf("[W59-PROBE] stage=%s launcherPid=%lu childPid=%lu "
                "accOk=%d accGle=%lu active=%lu total=%lu terminated=%lu "
                "pidListOk=%d pidListGle=%lu assigned=%lu pids=%s smallFirst ok=%d gle=%lu assigned=%lu inList=%lu "
                "launcherInJob ok=%d gle=%lu in=%d childInJob ok=%d gle=%lu in=%d\n",
                tag, launcherPid, childPid,
                acc.ok ? 1 : 0, acc.gle, acc.active, acc.total, acc.terminated,
                pl.ok ? 1 : 0, pl.gle, pl.assigned, pidListStr(pl.pids).c_str(),
                pl.firstOk ? 1 : 0, pl.firstGle, pl.firstAssigned, pl.firstInList,
                selfOk ? 1 : 0, selfGle, selfIn ? 1 : 0,
                childOk ? 1 : 0, childGle, childIn ? 1 : 0);
    std::fflush(stdout);
    for (unsigned long pid : pl.pids) {
        if (pid != launcherPid && pid != childPid) describePid(pid, tag);
    }
}

std::wstring widen(const std::string& s)
{
    return std::wstring(s.begin(), s.end()); // evaluation paths are ASCII
}

int runOne(const std::string& variant, const std::string& exe, unsigned long sleepMs,
           bool grandchildMode)
{
    const unsigned long launcherPid = GetCurrentProcessId();
    HANDLE hJob = CreateJobObjectW(nullptr, nullptr);
    std::printf("[W59-PROBE] createJob handle=%p gle=%lu launcherPid=%lu variant=%s\n",
                (void*)hJob, GetLastError(), launcherPid, variant.c_str());
    if (hJob == nullptr) return 3;

    std::string cmd;
    if (grandchildMode)
        cmd = "\"" + exe + "\" spawner \"" + exe + "\" 1200";
    else if (variant == "quiet")
        cmd = "\"" + exe + "\" sleeper-quiet " + std::to_string(sleepMs);
    else
        cmd = "\"" + exe + "\" sleeper " + std::to_string(sleepMs);
    const bool suspended = variant != "nosuspend";
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    HANDLE redirectFile = nullptr;
    BOOL inheritHandles = FALSE;
    DWORD createFlags = CREATE_NO_WINDOW | (suspended ? CREATE_SUSPENDED : 0);
    if (variant == "detached") createFlags = DETACHED_PROCESS | CREATE_SUSPENDED;
    if (variant == "redirect") {
        // Child std handles redirected to a file owned by this probe.
        std::string path = exe;
        const std::size_t slash = path.find_last_of("/\\");
        path = (slash == std::string::npos ? std::string(".") : path.substr(0, slash)) +
               "/probe-redirect-child.log";
        redirectFile = CreateFileA(path.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                   nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        si.dwFlags = STARTF_USESTDHANDLES;
        si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
        si.hStdOutput = redirectFile;
        si.hStdError = redirectFile;
        inheritHandles = TRUE;
    }
    PROCESS_INFORMATION pi{};
    std::wstring cmdW = widen(cmd);
    SetLastError(0);
    BOOL created = CreateProcessW(nullptr, cmdW.data(), nullptr, nullptr, inheritHandles,
                                  createFlags,
                                  nullptr, nullptr, &si, &pi);
    if (variant == "redirect" && redirectFile != nullptr) CloseHandle(redirectFile);
    std::printf("[W59-PROBE] createProcess ok=%d gle=%lu childPid=%lu variant=%s\n",
                (int)created, GetLastError(), pi.dwProcessId, variant.c_str());
    if (!created) { CloseHandle(hJob); return 3; }

    stage("after-create-before-assign", hJob, launcherPid, pi.dwProcessId, pi.hProcess);

    BOOL assigned = AssignProcessToJobObject(hJob, pi.hProcess);
    std::printf("[W59-PROBE] assign ok=%d gle=%lu\n", (int)assigned, GetLastError());
    stage("after-assign", hJob, launcherPid, pi.dwProcessId, pi.hProcess);

    if (variant == "base" || variant == "grandchild" || variant == "detached" ||
        variant == "quiet" || variant == "redirect") {
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION info{};
        info.BasicLimitInformation.LimitFlags =
            JOB_OBJECT_LIMIT_JOB_MEMORY | JOB_OBJECT_LIMIT_PROCESS_MEMORY;
        info.ProcessMemoryLimit = 512ull * 1024 * 1024;
        info.JobMemoryLimit = 512ull * 1024 * 1024;
        BOOL lim = SetInformationJobObject(hJob, JobObjectExtendedLimitInformation,
                                           &info, sizeof(info));
        std::printf("[W59-PROBE] setLimit ok=%d gle=%lu\n", (int)lim, GetLastError());
        stage("after-setlimit", hJob, launcherPid, pi.dwProcessId, pi.hProcess);
    }

    HANDLE extraProcHandle = nullptr;
    if (variant == "base") {
        // Deliberately hold an extra duplicated process handle across exit
        // to test whether handle retention keeps a zombie member counted.
        DuplicateHandle(GetCurrentProcess(), pi.hProcess, GetCurrentProcess(), &extraProcHandle,
                        PROCESS_QUERY_LIMITED_INFORMATION, FALSE, 0);
        std::printf("[W59-PROBE] duplicatedExtraProcHandle=%p gle=%lu\n",
                    (void*)extraProcHandle, GetLastError());
    }

    if (suspended) {
        ResumeThread(pi.hThread);
        stage("after-resume", hJob, launcherPid, pi.dwProcessId, pi.hProcess);
    } else {
        stage("running-nosuspend", hJob, launcherPid, pi.dwProcessId, pi.hProcess);
    }

    // Poll during run (bounded).
    for (int i = 0; i < 40; ++i) {
        const DWORD wr = WaitForSingleObject(pi.hProcess, 50);
        if (wr == WAIT_OBJECT_0) break;
        if (i == 2 || i == 6) stage("during", hJob, launcherPid, pi.dwProcessId, pi.hProcess);
    }
    DWORD ec = 0;
    GetExitCodeProcess(pi.hProcess, &ec);
    std::printf("[W59-PROBE] childWaitDone exitCode=%lu\n", ec);
    stage("after-wait-handles-open", hJob, launcherPid, pi.dwProcessId, pi.hProcess);
    CloseHandle(pi.hThread);
    stage("after-close-thread-only", hJob, launcherPid, pi.dwProcessId, pi.hProcess);
    CloseHandle(pi.hProcess);
    stage("after-close-process", hJob, launcherPid, pi.dwProcessId, nullptr);

    if (extraProcHandle != nullptr) {
        stage("after-close-main-handles-extra-held", hJob, launcherPid, pi.dwProcessId, extraProcHandle);
        CloseHandle(extraProcHandle);
        stage("after-close-extra-handle", hJob, launcherPid, pi.dwProcessId, nullptr);
    }

    // Bounded drain observation: sample until (active==0 && pidlist empty)
    // for 3 consecutive samples or 2s elapse; print transitions only.
    {
        unsigned long lastActive = 999999;
        long lastCount = -1;
        int zeroStreak = 0;
        const DWORD t0 = GetTickCount64();
        for (int i = 0; i < 80; ++i) {
            const AccResult acc = queryAcc(hJob);
            const PidListResult pl = queryPidList(hJob);
            const long cnt = pl.ok ? static_cast<long>(pl.pids.size()) : -2;
            const DWORD elapsed = static_cast<DWORD>(GetTickCount64() - t0);
            if (!acc.ok || acc.active != lastActive || cnt != lastCount) {
                std::printf("[W59-PROBE] stage=drain tMs=%lu accOk=%d gle=%lu active=%lu total=%lu "
                            "pidListOk=%d assigned=%lu pids=%s\n",
                            elapsed, acc.ok ? 1 : 0, acc.gle, acc.active, acc.total,
                            pl.ok ? 1 : 0, pl.assigned, pidListStr(pl.pids).c_str());
                std::fflush(stdout);
            }
            lastActive = acc.active;
            lastCount = cnt;
            if (acc.ok && acc.active == 0 && pl.ok && pl.pids.empty() && pl.assigned == 0) {
                if (++zeroStreak >= 3) {
                    std::printf("[W59-PROBE] stage=drain-zero tMs=%lu streak=3\n", elapsed);
                    break;
                }
            } else {
                zeroStreak = 0;
            }
            Sleep(25);
            if (i == 79)
                std::printf("[W59-PROBE] stage=drain-timeout tMs=%lu active=%lu pids=%s\n",
                            elapsed, lastActive, pidListStr(pl.pids).c_str());
        }
    }
    stage("final-before-job-close", hJob, launcherPid, pi.dwProcessId, nullptr);
    CloseHandle(hJob);
    std::printf("[W59-PROBE] done\n");
    return 0;
}

} // namespace

int main(int argc, char** argv)
{
    if (argc < 2) {
        std::fprintf(stderr, "usage: w59_probe <sleeper|spawner|run|run-grandchild> ...\n");
        return 2;
    }
    const std::string mode = argv[1];
    if (mode == "sleeper") {
        const unsigned long ms = argc > 2 ? std::strtoul(argv[2], nullptr, 10) : 500;
        std::printf("[W59-PROBE] sleeper pid=%lu sleepMs=%lu\n", GetCurrentProcessId(), ms);
        std::fflush(stdout);
        Sleep(ms);
        return 0;
    }
    if (mode == "sleeper-quiet") {
        const unsigned long ms = argc > 2 ? std::strtoul(argv[2], nullptr, 10) : 500;
        Sleep(ms); // no console IO at all
        return 0;
    }
    if (mode == "spawner") {
        // argv: spawner <exe> <grandchildMs>. Creates grandchild sleeper,
        // prints its PID, closes its own handles to it, exits at once.
        if (argc < 4) return 2;
        const std::string exe = argv[2];
        const std::string cmd = "\"" + exe + "\" sleeper " + argv[3];
        STARTUPINFOW si{};
        si.cb = sizeof(si);
        PROCESS_INFORMATION pi{};
        std::wstring cmdW = widen(cmd);
        BOOL ok = CreateProcessW(nullptr, cmdW.data(), nullptr, nullptr, FALSE,
                                 CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
        std::printf("[W59-PROBE] spawner pid=%lu grandchildPid=%lu createOk=%d gle=%lu\n",
                    GetCurrentProcessId(), pi.dwProcessId, (int)ok, GetLastError());
        std::fflush(stdout);
        if (ok) {
            CloseHandle(pi.hThread);
            CloseHandle(pi.hProcess);
        }
        return 0; // grandchild outlives spawner if it inherited job membership
    }
    if (mode == "run" && argc >= 5) {
        return runOne(argv[2], argv[3], std::strtoul(argv[4], nullptr, 10), false);
    }
    if (mode == "run-grandchild" && argc >= 4) {
        return runOne("grandchild", argv[2], std::strtoul(argv[3], nullptr, 10), true);
    }
    std::fprintf(stderr, "bad probe args\n");
    return 2;
}
