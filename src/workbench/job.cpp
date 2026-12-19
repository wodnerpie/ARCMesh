// W4 desktop workbench: owned CLI worker. One job at a time, off the UI
// thread, output retained to a log file, cancellation scoped to the child
// process this runner created (and no other process).

#include "workbench.h"

#include <algorithm>
#include <fstream>
#include <sstream>

namespace wb {

JobRunner::~JobRunner()
{
    if (running_.load()) {
        cancel();
    }
    if (thread_.joinable()) {
        thread_.join();
    }
    if (child_) {
        CloseHandle(child_);
    }
    if (pipeRead_) {
        CloseHandle(pipeRead_);
    }
    if (job_) {
        CloseHandle(job_); // kill-on-close terminates the owned tree if still alive
    }
}

// Member count of this runner's Job Object (kill-on-close), from Job Object
// accounting (ActiveProcesses) — not from a global process-name count. A
// failed query returns -1: accounting failure is NEVER reported as zero.
int JobRunner::jobObjectMemberCount() const
{
    if (!job_) {
        return -1;
    }
    JOBOBJECT_BASIC_ACCOUNTING_INFORMATION acct{};
    if (!QueryInformationJobObject(job_, JobObjectBasicAccountingInformation, &acct,
                                   sizeof(acct), nullptr)) {
        return -1; // fail closed: unknown is not zero
    }
    return static_cast<int>(acct.ActiveProcesses);
}

namespace {

// Makes the owned worker's runtime startup explicit and portable: prepend the
// pinned oneAPI runtime bin dir to this process's PATH (inherited by the
// child) so arcmesh.exe can load sycl9.dll. Process-local only — no
// machine-global or registry change. Mirrors .tools/run.cmd's oneapi-vars.
void ensureRuntimePath()
{
    const std::filesystem::path oneApiBin = L"C:/Program Files (x86)/Intel/oneAPI/2026.1/bin";
    if (!std::filesystem::exists(oneApiBin / "sycl9.dll")) {
        return;
    }
    wchar_t current[32767];
    const DWORD len = GetEnvironmentVariableW(L"PATH", current, 32767);
    const std::wstring path = len ? std::wstring(current, len) : L"";
    if (path.find(oneApiBin.wstring()) != std::wstring::npos) {
        return;
    }
    SetEnvironmentVariableW(L"PATH", (oneApiBin.wstring() + L";" + path).c_str());
}

} // namespace

bool JobRunner::start(HWND notify, const std::filesystem::path& cliExe,
                      const std::vector<std::wstring>& args,
                      const std::filesystem::path& logPath, const std::wstring& label)
{
    if (running_.load()) {
        lastError_ = 1; return false; // duplicate active job refused
    }
    if (!std::filesystem::exists(cliExe)) {
        lastError_ = 2; return false;
    }
    if (thread_.joinable()) {
        thread_.join(); // previous worker thread always finished (running_ false)
    }
    childPid_ = 0;
    if (job_) {
        CloseHandle(job_); // kill-on-close: previous job's tree is gone with it
        job_ = nullptr;
    }
    ensureRuntimePath();

    notify_ = notify;
    cliExe_ = cliExe;
    args_ = args;
    logPath_ = logPath;
    label_ = label;
    cancelRequested_.store(false);

    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;
    HANDLE pipeWrite = nullptr;
    if (!CreatePipe(&pipeRead_, &pipeWrite, &sa, 0)) {
        lastError_ = GetLastError(); return false; // CreatePipe failed
    }
    SetHandleInformation(pipeRead_, HANDLE_FLAG_INHERIT, 0);

    std::wstring commandLine = L"\"" + cliExe.wstring() + L"\"";
    for (const auto& arg : args_) {
        commandLine += L" \"";
        // Quote-escape embedded quotes conservatively.
        for (const wchar_t ch : arg) {
            if (ch == L'"') {
                commandLine += L"\\\"";
            } else {
                commandLine += ch;
            }
        }
        commandLine += L"\"";
    }

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = pipeWrite;
    si.hStdError = pipeWrite;
    si.hStdInput = nullptr;

    PROCESS_INFORMATION pi{};
    std::vector<wchar_t> cmd(commandLine.begin(), commandLine.end());
    cmd.push_back(L'\0');
    // Inherit this process's environment; ensureRuntimePath() above already
    // put the pinned oneAPI runtime on PATH for the child. CREATE_SUSPENDED:
    // the child does not run until the Job Object is assigned, so no owned
    // process can escape the job between create and assignment.
    const BOOL ok = CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, TRUE,
                                   CREATE_NO_WINDOW | CREATE_SUSPENDED, nullptr, nullptr,
                                   &si, &pi);
    CloseHandle(pipeWrite);
    if (!ok) {
        CloseHandle(pipeRead_);
        pipeRead_ = nullptr;
        lastError_ = GetLastError(); return false; // CreateProcess failed
    }
    child_ = pi.hProcess;
    childPid_ = pi.dwProcessId;

    // Job Object with kill-on-close, assigned BEFORE the child resumes.
    // Assignment failure stops the job: the suspended child is killed and
    // start fails — an unowned monitored worker is never allowed to run.
    job_ = CreateJobObjectW(nullptr, nullptr);
    bool assigned = false;
    if (job_) {
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION jeli{};
        jeli.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if (SetInformationJobObject(job_, JobObjectExtendedLimitInformation, &jeli,
                                    sizeof(jeli))) {
            assigned = AssignProcessToJobObject(job_, child_) != FALSE;
        }
    }
    if (assigned) {
        BOOL inJob = FALSE;
        if (!IsProcessInJob(child_, job_, &inJob) || !inJob) {
            assigned = false;
            lastError_ = 4; // assignment returned success but membership is not proven
        }
    }
    if (!assigned) {
        if (lastError_ != 4) {
            lastError_ = 3; // job assignment failed
        }
        TerminateProcess(child_, 1);
        WaitForSingleObject(child_, 5000);
        CloseHandle(child_);
        child_ = nullptr;
        childPid_ = 0;
        if (job_) {
            CloseHandle(job_);
            job_ = nullptr;
        }
        CloseHandle(pi.hThread);
        CloseHandle(pipeRead_);
        pipeRead_ = nullptr;
        return false;
    }
    const DWORD resumed = ResumeThread(pi.hThread);
    if (resumed == static_cast<DWORD>(-1)) {
        lastError_ = 5; // child is owned but never allowed to execute
        TerminateJobObject(job_, 1);
        WaitForSingleObject(child_, 5000);
        CloseHandle(child_);
        child_ = nullptr;
        childPid_ = 0;
        if (job_) {
            CloseHandle(job_);
            job_ = nullptr;
        }
        CloseHandle(pi.hThread);
        CloseHandle(pipeRead_);
        pipeRead_ = nullptr;
        return false;
    }
    CloseHandle(pi.hThread);

    running_.store(true);
    thread_ = std::thread([this] { threadMain(); });
    return true;
}

void JobRunner::cancel()
{
    cancelRequested_.store(true);
    if (job_) {
        // Terminate the whole owned job tree (worker + any spawned children that
        // inherited the pipe), never unrelated processes.
        TerminateJobObject(job_, 0xFFFFFFFFu);
    } else if (child_) {
        TerminateProcess(child_, 0xFFFFFFFFu);
    }
}

void JobRunner::waitForExit()
{
    if (thread_.joinable()) {
        thread_.join();
    }
}

void JobRunner::threadMain()
{
    std::ofstream log(logPath_, std::ios::binary | std::ios::trunc);
    std::string pending;
    char buffer[4096];
    DWORD bytesRead = 0;
    for (;;) {
        const BOOL ok = ReadFile(pipeRead_, buffer, sizeof(buffer), &bytesRead, nullptr);
        if (!ok || bytesRead == 0) {
            break;
        }
        if (log.is_open()) {
            log.write(buffer, static_cast<std::streamsize>(bytesRead));
            log.flush();
        }
        pending.append(buffer, bytesRead);
        std::size_t pos = 0;
        while ((pos = pending.find('\n')) != std::string::npos) {
            std::string line = pending.substr(0, pos);
            pending.erase(0, pos + 1);
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            if (line.empty()) {
                continue;
            }
            auto* copy = new std::wstring(toWide(line));
            PostMessageW(notify_, WM_WB_JOB_LINE, 0, reinterpret_cast<LPARAM>(copy));
        }
    }
    if (!pending.empty() && notify_) {
        auto* copy = new std::wstring(toWide(pending));
        PostMessageW(notify_, WM_WB_JOB_LINE, 0, reinterpret_cast<LPARAM>(copy));
    }

    WaitForSingleObject(child_, INFINITE);
    DWORD exitCode = 0;
    GetExitCodeProcess(child_, &exitCode);
    const bool cancelled = cancelRequested_.load();
    running_.store(false);
    if (notify_) {
        auto* result = new JobResult{static_cast<int>(exitCode), cancelled, label_};
        PostMessageW(notify_, WM_WB_JOB_DONE, 0, reinterpret_cast<LPARAM>(result));
    }
}

} // namespace wb
