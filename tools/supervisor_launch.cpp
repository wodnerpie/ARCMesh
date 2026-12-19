// arcmesh_supervisor_launch: one native monitored attempt.
//
// Modes:
//   monitor  launches the accepted run_desktop_probe.ps1 under a kill-on-close Job,
//            holds the named lease for the whole attempt, validates its summary.
//   fixture  launches a harmless fixture under the same ownership rules; used by
//            the focused supervisor tests and useful for adapter bring-up.
//
// Ownership is established before user code: CreateProcessW(CREATE_SUSPENDED) ->
// CreateJobObject(kill-on-close) -> AssignProcessToJobObject -> IsProcessInJob ->
// ResumeThread. Any failure terminates the suspended child and never resumes it.

#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include "app/json_read.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <ctime>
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

constexpr wchar_t kDefaultLease[] = L"Global\\ARCMeshW4MonitoredJobLease";
constexpr wchar_t kPowerShell[] = L"C:/Windows/System32/WindowsPowerShell/v1.0/powershell.exe";

struct Options {
    std::wstring mode = L"monitor";
    std::filesystem::path monitorScript;
    std::filesystem::path buildDir;
    std::filesystem::path runRoot;
    std::wstring workload = L"Reconstruct";
    std::wstring workloadArgs;
    std::filesystem::path fixtureExe;
    std::vector<std::wstring> fixtureArgs;
    std::filesystem::path fixtureEvidence;
    bool requireNested = false;
    bool injectAssignmentFailure = false;
    bool injectResumeFailure = false;
    std::filesystem::path receipt;
    std::filesystem::path log;
    std::filesystem::path runtimeDir;
    std::wstring leaseName = kDefaultLease;
    std::vector<std::wstring> requireLanes = {L"ui", L"graphics"};
    int timeoutSeconds = 120;
};

struct Lease {
    HANDLE handle = nullptr;
    std::wstring name;
    bool acquired = false;
    bool recovered = false;
    bool released = false;
    std::wstring error;
};

struct JobState {
    HANDLE handle = nullptr;
    bool created = false;
    bool assigned = false;
    bool inJobBeforeResume = false;
    bool resumeOk = false;
    unsigned long activePeak = 0;
    unsigned long totalProcesses = 0;
    unsigned long activeAfter = 0;
    bool ownedZero = false;
    bool pidQueryOk = true;
    std::vector<unsigned long> observedPids;
};

struct Launch {
    PROCESS_INFORMATION process{};
    HANDLE log = INVALID_HANDLE_VALUE;
    std::wstring commandLine;
    std::wstring executable;
    std::vector<std::wstring> args;
    bool started = false;
    bool timedOut = false;
    DWORD exitCode = 0;
    DWORD resumeSuspendedCount = 0;
    double elapsedSeconds = 0.0;
};

struct MonitorAcceptance {
    bool present = false;
    bool parsed = false;
    bool ok = false;
    std::filesystem::path summary;
    std::vector<std::string> reasons;
    std::string workerExit;
    std::string workerTimedOut;
    std::string samplerExit;
    std::string samplerTimedOut;
    std::vector<std::string> phases;
    struct Lane {
        std::string phase;
        std::string lane;
        double samples = 0.0;
        double timeouts = 0.0;
        double errors = 0.0;
        bool sufficient = false;
    };
    std::vector<Lane> lanes;
};

struct FixtureAcceptance {
    bool firstActionPresent = false;
    bool firstActionInJob = false;
    bool nestedFirstActionPresent = false;
    bool nestedInJob = false;
    bool fullEvidencePresent = false;
    bool argsRoundtrip = false;
    std::vector<std::string> reasons;
};

struct Receipt {
    std::wstring schema = L"arcmesh-supervisor-launch-v1";
    std::wstring decision = L"refuse";
    std::wstring failureCode;
    std::wstring failureReason;
    std::string startedUtc;
    double elapsedSeconds = 0.0;
    Lease lease;
    JobState job;
    Launch launch;
    MonitorAcceptance monitor;
    FixtureAcceptance fixture;
    bool testSeam = false;
    bool benchmarkRealExecution = false;
};

[[nodiscard]] std::string toUtf8(std::wstring_view value)
{
    if (value.empty()) {
        return {};
    }
    const int size = WideCharToMultiByte(CP_UTF8, 0, value.data(),
                                         static_cast<int>(value.size()), nullptr, 0, nullptr,
                                         nullptr);
    if (size <= 0) {
        return {};
    }
    std::string result(static_cast<std::size_t>(size), '\0');
    WideCharToMultiByte(CP_UTF8, 0, value.data(), static_cast<int>(value.size()), result.data(),
                        size, nullptr, nullptr);
    return result;
}

[[nodiscard]] std::wstring toWide(std::string_view value)
{
    if (value.empty()) {
        return {};
    }
    const int size = MultiByteToWideChar(CP_UTF8, 0, value.data(), static_cast<int>(value.size()),
                                         nullptr, 0);
    if (size <= 0) {
        return {};
    }
    std::wstring result(static_cast<std::size_t>(size), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, value.data(), static_cast<int>(value.size()), result.data(),
                        size);
    return result;
}

[[nodiscard]] std::string jsonString(std::string_view value)
{
    std::string out;
    out.reserve(value.size() + 2);
    out.push_back('"');
    for (const char character : value) {
        const unsigned char byte = static_cast<unsigned char>(character);
        switch (character) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (byte < 0x20) {
                char escaped[7]{};
                std::snprintf(escaped, sizeof(escaped), "\\u%04x", static_cast<unsigned>(byte));
                out += escaped;
            } else {
                out.push_back(character);
            }
            break;
        }
    }
    out.push_back('"');
    return out;
}

[[nodiscard]] std::string isoNow()
{
    const std::time_t now = std::time(nullptr);
    std::tm utc{};
    gmtime_s(&utc, &now);
    char text[32]{};
    std::strftime(text, sizeof(text), "%Y-%m-%dT%H:%M:%SZ", &utc);
    return text;
}

[[nodiscard]] std::wstring quoteArgument(std::wstring_view argument)
{
    const bool quote = argument.empty() ||
                       argument.find_first_of(L" \t\n\v\"") != std::wstring_view::npos;
    if (!quote) {
        return std::wstring(argument);
    }
    std::wstring result;
    result.push_back(L'"');
    std::size_t backslashes = 0;
    for (const wchar_t character : argument) {
        if (character == L'\\') {
            ++backslashes;
            continue;
        }
        if (character == L'"') {
            result.append(backslashes * 2 + 1, L'\\');
            result.push_back(L'"');
            backslashes = 0;
            continue;
        }
        result.append(backslashes, L'\\');
        backslashes = 0;
        result.push_back(character);
    }
    result.append(backslashes * 2, L'\\');
    result.push_back(L'"');
    return result;
}

[[nodiscard]] std::wstring buildCommandLine(const std::filesystem::path& executable,
                                            const std::vector<std::wstring>& args)
{
    std::wstring line = quoteArgument(executable.wstring());
    for (const std::wstring& arg : args) {
        line.push_back(L' ');
        line += quoteArgument(arg);
    }
    return line;
}

[[nodiscard]] bool fileExists(const std::filesystem::path& path)
{
    std::error_code ec;
    return std::filesystem::is_regular_file(path, ec);
}

[[nodiscard]] std::string readText(const std::filesystem::path& path)
{
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        return {};
    }
    return std::string(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
}

[[nodiscard]] const arcmesh::app::json_parse::JsonValue* member(
    const arcmesh::app::json_parse::JsonValue& value, std::string_view name)
{
    return value.kind == arcmesh::app::json_parse::JsonValue::Kind::object
               ? value.member(name)
               : nullptr;
}

[[nodiscard]] bool boolMember(const arcmesh::app::json_parse::JsonValue& value,
                              std::string_view name, bool fallback = false)
{
    const auto* found = member(value, name);
    return found != nullptr && found->kind == arcmesh::app::json_parse::JsonValue::Kind::boolean
               ? found->boolean
               : fallback;
}

[[nodiscard]] double numberMember(const arcmesh::app::json_parse::JsonValue& value,
                                  std::string_view name, double fallback = 0.0)
{
    const auto* found = member(value, name);
    return found != nullptr && found->kind == arcmesh::app::json_parse::JsonValue::Kind::number
               ? found->number
               : fallback;
}

[[nodiscard]] std::string stringMember(const arcmesh::app::json_parse::JsonValue& value,
                                       std::string_view name)
{
    const auto* found = member(value, name);
    return found != nullptr && found->kind == arcmesh::app::json_parse::JsonValue::Kind::string
               ? found->text
               : std::string();
}

[[nodiscard]] bool parseJsonFile(const std::filesystem::path& path,
                                 arcmesh::app::json_parse::JsonValue& value)
{
    std::string text = readText(path);
    if (text.size() >= 3 && static_cast<unsigned char>(text[0]) == 0xEF &&
        static_cast<unsigned char>(text[1]) == 0xBB &&
        static_cast<unsigned char>(text[2]) == 0xBF) {
        text.erase(0, 3); // PowerShell Set-Content UTF8 writes a BOM.
    }
    if (text.empty()) {
        return false;
    }
    arcmesh::app::json_parse::JsonReader reader(text);
    return reader.parse(value);
}

[[nodiscard]] bool ensureParent(const std::filesystem::path& path, std::wstring& error)
{
    std::error_code ec;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    if (ec) {
        error = L"cannot create directory " + path.parent_path().wstring() + L": " +
                toWide(ec.message());
        return false;
    }
    return true;
}

[[nodiscard]] Lease acquireLease(const std::wstring& name)
{
    Lease lease;
    lease.name = name;
    HANDLE handle = CreateMutexW(nullptr, TRUE, name.c_str());
    if (handle == nullptr) {
        lease.error = L"CreateMutexW failed: " + std::to_wstring(GetLastError());
        return lease;
    }
    if (GetLastError() == ERROR_ALREADY_EXISTS) {
        const DWORD wait = WaitForSingleObject(handle, 0);
        if (wait == WAIT_TIMEOUT) {
            CloseHandle(handle);
            lease.error = L"lease busy: " + name;
            return lease;
        }
        if (wait == WAIT_OBJECT_0 || wait == WAIT_ABANDONED) {
            lease.recovered = wait == WAIT_ABANDONED;
        } else {
            CloseHandle(handle);
            lease.error = L"WaitForSingleObject(lease) failed: " +
                          std::to_wstring(GetLastError());
            return lease;
        }
    }
    lease.handle = handle;
    lease.acquired = true;
    return lease;
}

void releaseLease(Lease& lease)
{
    if (lease.handle != nullptr) {
        lease.released = ReleaseMutex(lease.handle) != FALSE;
        CloseHandle(lease.handle);
        lease.handle = nullptr;
    }
}

[[nodiscard]] unsigned long jobActive(HANDLE job, bool& ok)
{
    JOBOBJECT_BASIC_ACCOUNTING_INFORMATION accounting{};
    ok = QueryInformationJobObject(job, JobObjectBasicAccountingInformation, &accounting,
                                   sizeof(accounting), nullptr) != FALSE;
    return ok ? static_cast<unsigned long>(accounting.ActiveProcesses) : 0;
}

void sampleJob(HANDLE job, JobState& state)
{
    bool ok = false;
    const unsigned long active = jobActive(job, ok);
    if (ok) {
        state.activePeak = std::max(state.activePeak, active);
    }
    JOBOBJECT_BASIC_ACCOUNTING_INFORMATION accounting{};
    if (QueryInformationJobObject(job, JobObjectBasicAccountingInformation, &accounting,
                                  sizeof(accounting), nullptr)) {
        state.totalProcesses =
            std::max(state.totalProcesses, static_cast<unsigned long>(accounting.TotalProcesses));
    }
    constexpr unsigned long kMaxPids = 256;
    std::vector<unsigned char> buffer(
        sizeof(JOBOBJECT_BASIC_PROCESS_ID_LIST) + (kMaxPids - 1) * sizeof(ULONG_PTR));
    auto* list = reinterpret_cast<JOBOBJECT_BASIC_PROCESS_ID_LIST*>(buffer.data());
    list->NumberOfAssignedProcesses = kMaxPids;
    if (QueryInformationJobObject(job, JobObjectBasicProcessIdList, list,
                                  static_cast<DWORD>(buffer.size()), nullptr)) {
        for (DWORD index = 0; index < list->NumberOfProcessIdsInList; ++index) {
            const auto pid = static_cast<unsigned long>(list->ProcessIdList[index]);
            if (std::find(state.observedPids.begin(), state.observedPids.end(), pid) ==
                state.observedPids.end()) {
                state.observedPids.push_back(pid);
            }
        }
    } else {
        state.pidQueryOk = false;
    }
}

[[nodiscard]] std::filesystem::path findSummary(const std::filesystem::path& runRoot)
{
    std::filesystem::path best;
    std::filesystem::file_time_type bestTime{};
    std::error_code ec;
    if (!std::filesystem::is_directory(runRoot, ec)) {
        return best;
    }
    for (const auto& entry : std::filesystem::directory_iterator(runRoot, ec)) {
        if (!entry.is_directory()) {
            continue;
        }
        const auto candidate = entry.path() / "summary.json";
        if (!fileExists(candidate)) {
            continue;
        }
        const auto time = std::filesystem::last_write_time(candidate, ec);
        if (best.empty() || (!ec && time > bestTime)) {
            best = candidate;
            bestTime = time;
        }
    }
    return best;
}

void validateMonitor(const std::filesystem::path& runRoot,
                     const std::vector<std::wstring>& requiredLanes, MonitorAcceptance& monitor)
{
    monitor.summary = findSummary(runRoot);
    monitor.present = !monitor.summary.empty();
    if (!monitor.present) {
        monitor.reasons.push_back("summary_missing");
        return;
    }
    arcmesh::app::json_parse::JsonValue root;
    if (!parseJsonFile(monitor.summary, root)) {
        monitor.reasons.push_back("summary_unreadable");
        return;
    }
    monitor.parsed = true;
    const auto* worker = member(root, "worker");
    if (worker == nullptr || worker->kind != arcmesh::app::json_parse::JsonValue::Kind::object) {
        monitor.reasons.push_back("worker_missing");
    } else {
        monitor.workerExit = std::to_string(static_cast<long long>(numberMember(*worker, "exit_code", -1)));
        monitor.workerTimedOut = boolMember(*worker, "timed_out", true) ? "true" : "false";
        if (numberMember(*worker, "exit_code", -1) != 0) {
            monitor.reasons.push_back("worker_failed");
        }
        if (boolMember(*worker, "timed_out", true)) {
            monitor.reasons.push_back("worker_timed_out");
        }
    }
    monitor.samplerExit = std::to_string(static_cast<long long>(numberMember(root, "sampler_exit_code", -1)));
    monitor.samplerTimedOut = boolMember(root, "sampler_timed_out", true) ? "true" : "false";
    if (numberMember(root, "sampler_exit_code", -1) != 0) {
        monitor.reasons.push_back("sampler_failed");
    }
    if (boolMember(root, "sampler_timed_out", true)) {
        monitor.reasons.push_back("sampler_timed_out");
    }
    const auto* phases = member(root, "phases");
    if (phases != nullptr && phases->kind == arcmesh::app::json_parse::JsonValue::Kind::array) {
        for (const auto& phase : phases->items) {
            monitor.phases.push_back(stringMember(phase, "name"));
        }
    }
    for (const char* required : {"idle", "load", "recovery"}) {
        if (std::find(monitor.phases.begin(), monitor.phases.end(), required) ==
            monitor.phases.end()) {
            monitor.reasons.push_back(std::string("phase_missing:") + required);
        }
    }
    const auto* stats = member(root, "stats");
    if (stats == nullptr || stats->kind != arcmesh::app::json_parse::JsonValue::Kind::array) {
        monitor.reasons.push_back("stats_missing");
    } else {
        for (const auto& row : stats->items) {
            MonitorAcceptance::Lane lane;
            lane.phase = stringMember(row, "phase");
            lane.lane = stringMember(row, "lane");
            lane.samples = numberMember(row, "samples", 0.0);
            lane.timeouts = numberMember(row, "timeouts", 0.0);
            lane.errors = numberMember(row, "errors", 0.0);
            lane.sufficient = boolMember(row, "sufficient_coverage", false);
            monitor.lanes.push_back(lane);
        }
        for (const char* phase : {"idle", "load", "recovery"}) {
            for (const std::wstring& laneName : requiredLanes) {
                const std::string laneText = toUtf8(laneName);
                const auto found = std::find_if(
                    monitor.lanes.begin(), monitor.lanes.end(), [&](const auto& lane) {
                        return lane.phase == phase && lane.lane == laneText;
                    });
                if (found == monitor.lanes.end()) {
                    monitor.reasons.push_back(std::string("lane_missing:") + phase + ":" + laneText);
                } else if (!found->sufficient || found->timeouts != 0.0 || found->errors != 0.0) {
                    monitor.reasons.push_back(std::string("lane_degraded:") + phase + ":" + laneText);
                }
            }
        }
    }
    monitor.ok = monitor.reasons.empty();
}

void validateFixture(const Options& options, const std::vector<std::wstring>& expectedArgs,
                     FixtureAcceptance& fixture)
{
    const std::filesystem::path first = options.fixtureEvidence.wstring() + L".first.json";
    const std::filesystem::path nestedFirst =
        options.fixtureEvidence.wstring() + L".nested.first.json";
    const std::filesystem::path full = options.fixtureEvidence;
    fixture.firstActionPresent = fileExists(first);
    fixture.nestedFirstActionPresent = fileExists(nestedFirst);
    fixture.fullEvidencePresent = fileExists(full);
    arcmesh::app::json_parse::JsonValue firstValue;
    if (fixture.firstActionPresent && parseJsonFile(first, firstValue)) {
        fixture.firstActionInJob = boolMember(firstValue, "in_job", false);
    } else if (fixture.firstActionPresent) {
        fixture.reasons.push_back("first_action_unreadable");
    } else {
        fixture.reasons.push_back("first_action_missing");
    }
    if (!fixture.firstActionInJob) {
        fixture.reasons.push_back("first_action_not_in_job");
    }
    if (fixture.nestedFirstActionPresent) {
        arcmesh::app::json_parse::JsonValue nested;
        if (parseJsonFile(nestedFirst, nested)) {
            fixture.nestedInJob = boolMember(nested, "in_job", false);
        }
    }
    if (options.requireNested) {
        if (!fixture.nestedFirstActionPresent) {
            fixture.reasons.push_back("nested_first_action_missing");
        }
        if (!fixture.nestedInJob) {
            fixture.reasons.push_back("nested_not_in_job");
        }
    }
    if (fixture.fullEvidencePresent) {
        arcmesh::app::json_parse::JsonValue fullValue;
        if (!parseJsonFile(full, fullValue)) {
            fixture.reasons.push_back("full_evidence_unreadable");
        } else {
            const auto* args = member(fullValue, "args");
            if (args == nullptr || args->kind != arcmesh::app::json_parse::JsonValue::Kind::array) {
                fixture.reasons.push_back("evidence_args_missing");
            } else {
                bool same = args->items.size() == expectedArgs.size();
                for (std::size_t index = 0; same && index < args->items.size(); ++index) {
                    same = args->items[index].kind == arcmesh::app::json_parse::JsonValue::Kind::string &&
                           args->items[index].text == toUtf8(expectedArgs[index]);
                }
                fixture.argsRoundtrip = same;
                if (!same) {
                    fixture.reasons.push_back("args_roundtrip_mismatch");
                }
            }
        }
    }
}

[[nodiscard]] std::wstring buildFixtureChildEvidence(const Options& options)
{
    return options.fixtureEvidence.wstring() + L".nested";
}

[[nodiscard]] bool launchOwned(const Options& options, const std::wstring& executable,
                               const std::vector<std::wstring>& args, Launch& launch,
                               JobState& job, std::wstring& error)
{
    launch.executable = executable;
    launch.args = args;
    launch.commandLine = buildCommandLine(executable, args);

    launch.log = CreateFileW(options.log.c_str(), GENERIC_WRITE,
                             FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, CREATE_NEW,
                             FILE_ATTRIBUTE_NORMAL, nullptr);
    if (launch.log == INVALID_HANDLE_VALUE) {
        error = L"cannot create launch log: " + std::to_wstring(GetLastError());
        return false;
    }
    SetHandleInformation(launch.log, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT);

    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = launch.log;
    si.hStdError = launch.log;
    si.hStdInput = nullptr;

    std::vector<wchar_t> command(launch.commandLine.begin(), launch.commandLine.end());
    command.push_back(L'\0');
    PROCESS_INFORMATION pi{};
    const BOOL created = CreateProcessW(nullptr, command.data(), nullptr, nullptr, TRUE,
                                        CREATE_NO_WINDOW | CREATE_SUSPENDED, nullptr, nullptr,
                                        &si, &pi);
    if (!created) {
        error = L"CreateProcessW failed: " + std::to_wstring(GetLastError());
        CloseHandle(launch.log);
        launch.log = INVALID_HANDLE_VALUE;
        return false;
    }
    launch.process = pi;
    launch.started = true;

    job.handle = CreateJobObjectW(nullptr, nullptr);
    if (job.handle == nullptr) {
        error = L"CreateJobObjectW failed: " + std::to_wstring(GetLastError());
        TerminateProcess(pi.hProcess, 1);
        WaitForSingleObject(pi.hProcess, 5000);
        return false;
    }
    job.created = true;
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (!SetInformationJobObject(job.handle, JobObjectExtendedLimitInformation, &limits,
                                 sizeof(limits))) {
        error = L"SetInformationJobObject failed: " + std::to_wstring(GetLastError());
        TerminateProcess(pi.hProcess, 1);
        WaitForSingleObject(pi.hProcess, 5000);
        return false;
    }

    if (options.injectAssignmentFailure) {
        error = L"assignment failure injected; child remains suspended and unowned";
        TerminateProcess(pi.hProcess, 1);
        WaitForSingleObject(pi.hProcess, 5000);
        return false;
    }
    if (!AssignProcessToJobObject(job.handle, pi.hProcess)) {
        error = L"AssignProcessToJobObject failed: " + std::to_wstring(GetLastError());
        TerminateProcess(pi.hProcess, 1);
        WaitForSingleObject(pi.hProcess, 5000);
        return false;
    }
    job.assigned = true;
    BOOL inJob = FALSE;
    if (!IsProcessInJob(pi.hProcess, job.handle, &inJob) || !inJob) {
        error = L"child is not in the assigned Job before resume";
        TerminateProcess(pi.hProcess, 1);
        WaitForSingleObject(pi.hProcess, 5000);
        return false;
    }
    job.inJobBeforeResume = true;

    if (!options.injectResumeFailure) {
        const DWORD suspended = ResumeThread(pi.hThread);
        if (suspended == static_cast<DWORD>(-1)) {
            error = L"ResumeThread failed: " + std::to_wstring(GetLastError());
            TerminateJobObject(job.handle, 1);
            WaitForSingleObject(pi.hProcess, 5000);
            return false;
        }
        launch.resumeSuspendedCount = suspended;
        job.resumeOk = true;
    } else {
        error = L"resume failure injected; child remains suspended";
        TerminateJobObject(job.handle, 1);
        WaitForSingleObject(pi.hProcess, 5000);
        return false;
    }
    return true;
}

[[nodiscard]] std::wstring joinLanes(const std::vector<std::wstring>& lanes)
{
    std::wstring result;
    for (const auto& lane : lanes) {
        if (!result.empty()) {
            result += L",";
        }
        result += lane;
    }
    return result;
}

[[nodiscard]] std::vector<std::wstring> splitLanes(const std::wstring& value)
{
    std::vector<std::wstring> result;
    std::size_t start = 0;
    while (start <= value.size()) {
        const std::size_t comma = value.find(L',', start);
        const std::wstring part =
            value.substr(start, comma == std::wstring::npos ? std::wstring::npos : comma - start);
        if (!part.empty()) {
            result.push_back(part);
        }
        if (comma == std::wstring::npos) {
            break;
        }
        start = comma + 1;
    }
    return result;
}

void writeReceipt(const std::filesystem::path& path, const Receipt& receipt)
{
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("cannot write receipt " + path.string());
    }
    out << "{\"schema\":" << jsonString(toUtf8(receipt.schema))
        << ",\"decision\":" << jsonString(toUtf8(receipt.decision))
        << ",\"failure_code\":" << jsonString(toUtf8(receipt.failureCode))
        << ",\"failure_reason\":" << jsonString(toUtf8(receipt.failureReason))
        << ",\"started_utc\":" << jsonString(receipt.startedUtc)
        << ",\"elapsed_seconds\":" << receipt.elapsedSeconds
        << ",\"lease\":{\"name\":" << jsonString(toUtf8(receipt.lease.name))
        << ",\"acquired\":" << (receipt.lease.acquired ? "true" : "false")
        << ",\"recovered_abandoned\":" << (receipt.lease.recovered ? "true" : "false")
        << ",\"released\":" << (receipt.lease.released ? "true" : "false")
        << ",\"released_after_owned_zero\":"
        << ((receipt.lease.released && receipt.job.ownedZero) ? "true" : "false")
        << ",\"error\":" << jsonString(toUtf8(receipt.lease.error)) << "}"
        << ",\"job\":{\"created\":" << (receipt.job.created ? "true" : "false")
        << ",\"assigned_before_resume\":" << (receipt.job.assigned ? "true" : "false")
        << ",\"is_process_in_job_before_resume\":"
        << (receipt.job.inJobBeforeResume ? "true" : "false")
        << ",\"resume_thread_ok\":" << (receipt.job.resumeOk ? "true" : "false")
        << ",\"active_processes_peak\":" << receipt.job.activePeak
        << ",\"total_processes\":" << receipt.job.totalProcesses
        << ",\"active_processes_after\":" << receipt.job.activeAfter
        << ",\"owned_zero\":" << (receipt.job.ownedZero ? "true" : "false")
        << ",\"pid_query_ok\":" << (receipt.job.pidQueryOk ? "true" : "false")
        << ",\"observed_pids\":[";
    for (std::size_t index = 0; index < receipt.job.observedPids.size(); ++index) {
        if (index != 0) {
            out << ',';
        }
        out << receipt.job.observedPids[index];
    }
    out << "]}"
        << ",\"launch\":{\"executable\":" << jsonString(toUtf8(receipt.launch.executable))
        << ",\"args\":[";
    for (std::size_t index = 0; index < receipt.launch.args.size(); ++index) {
        if (index != 0) {
            out << ',';
        }
        out << jsonString(toUtf8(receipt.launch.args[index]));
    }
    out << "],\"command_line\":" << jsonString(toUtf8(receipt.launch.commandLine))
        << ",\"pid\":" << receipt.launch.process.dwProcessId
        << ",\"exit_code\":" << receipt.launch.exitCode
        << ",\"timed_out\":" << (receipt.launch.timedOut ? "true" : "false")
        << ",\"started\":" << (receipt.launch.started ? "true" : "false") << "}";
    out << ",\"monitor\":{\"present\":" << (receipt.monitor.present ? "true" : "false")
        << ",\"parsed\":" << (receipt.monitor.parsed ? "true" : "false")
        << ",\"ok\":" << (receipt.monitor.ok ? "true" : "false")
        << ",\"summary\":" << jsonString(toUtf8(receipt.monitor.summary.wstring()))
        << ",\"worker_exit\":" << jsonString(receipt.monitor.workerExit)
        << ",\"worker_timed_out\":" << jsonString(receipt.monitor.workerTimedOut)
        << ",\"sampler_exit\":" << jsonString(receipt.monitor.samplerExit)
        << ",\"sampler_timed_out\":" << jsonString(receipt.monitor.samplerTimedOut)
        << ",\"phases\":[";
    for (std::size_t index = 0; index < receipt.monitor.phases.size(); ++index) {
        if (index != 0) {
            out << ',';
        }
        out << jsonString(receipt.monitor.phases[index]);
    }
    out << "],\"lanes\":[";
    for (std::size_t index = 0; index < receipt.monitor.lanes.size(); ++index) {
        if (index != 0) {
            out << ',';
        }
        const auto& lane = receipt.monitor.lanes[index];
        out << "{\"phase\":" << jsonString(lane.phase) << ",\"lane\":" << jsonString(lane.lane)
            << ",\"samples\":" << lane.samples << ",\"timeouts\":" << lane.timeouts
            << ",\"errors\":" << lane.errors
            << ",\"sufficient_coverage\":" << (lane.sufficient ? "true" : "false") << '}';
    }
    out << "],\"reasons\":[";
    for (std::size_t index = 0; index < receipt.monitor.reasons.size(); ++index) {
        if (index != 0) {
            out << ',';
        }
        out << jsonString(receipt.monitor.reasons[index]);
    }
    out << "]}"
        << ",\"fixture\":{\"first_action_present\":"
        << (receipt.fixture.firstActionPresent ? "true" : "false")
        << ",\"first_action_in_job\":" << (receipt.fixture.firstActionInJob ? "true" : "false")
        << ",\"nested_first_action_present\":"
        << (receipt.fixture.nestedFirstActionPresent ? "true" : "false")
        << ",\"nested_in_job\":" << (receipt.fixture.nestedInJob ? "true" : "false")
        << ",\"full_evidence_present\":"
        << (receipt.fixture.fullEvidencePresent ? "true" : "false")
        << ",\"args_roundtrip\":" << (receipt.fixture.argsRoundtrip ? "true" : "false")
        << ",\"reasons\":[";
    for (std::size_t index = 0; index < receipt.fixture.reasons.size(); ++index) {
        if (index != 0) {
            out << ',';
        }
        out << jsonString(receipt.fixture.reasons[index]);
    }
    out << "]}"
        << ",\"test_seam\":" << (receipt.testSeam ? "true" : "false")
        << ",\"benchmark\":{\"real_execution_enabled\":"
        << (receipt.benchmarkRealExecution ? "true" : "false") << "}}\n";
    if (!out) {
        throw std::runtime_error("receipt write failed: " + path.string());
    }
}

[[nodiscard]] bool parseOptions(int count, wchar_t** argv, Options& options)
{
    for (int index = 1; index < count; ++index) {
        const std::wstring_view flag = argv[index];
        auto next = [&](std::wstring& value) {
            if (++index >= count) {
                throw std::invalid_argument("missing value for " + toUtf8(flag));
            }
            value = argv[index];
        };
        if (flag == L"--help" || flag == L"-h") {
            return false;
        }
        if (flag == L"--mode") {
            next(options.mode);
        } else if (flag == L"--monitor-script") {
            std::wstring value;
            next(value);
            options.monitorScript = value;
        } else if (flag == L"--build-dir") {
            std::wstring value;
            next(value);
            options.buildDir = value;
        } else if (flag == L"--run-root") {
            std::wstring value;
            next(value);
            options.runRoot = value;
        } else if (flag == L"--workload") {
            next(options.workload);
        } else if (flag == L"--workload-args") {
            next(options.workloadArgs);
        } else if (flag == L"--fixture-exe") {
            std::wstring value;
            next(value);
            options.fixtureExe = value;
        } else if (flag == L"--fixture-arg") {
            std::wstring value;
            next(value);
            options.fixtureArgs.push_back(value);
        } else if (flag == L"--fixture-evidence") {
            std::wstring value;
            next(value);
            options.fixtureEvidence = value;
        } else if (flag == L"--require-nested") {
            options.requireNested = true;
        } else if (flag == L"--test-inject-assignment-failure") {
            options.injectAssignmentFailure = true;
        } else if (flag == L"--test-inject-resume-failure") {
            options.injectResumeFailure = true;
        } else if (flag == L"--timeout-seconds") {
            std::wstring value;
            next(value);
            options.timeoutSeconds = std::stoi(value);
        } else if (flag == L"--receipt") {
            std::wstring value;
            next(value);
            options.receipt = value;
        } else if (flag == L"--log") {
            std::wstring value;
            next(value);
            options.log = value;
        } else if (flag == L"--runtime-dir") {
            std::wstring value;
            next(value);
            options.runtimeDir = value;
        } else if (flag == L"--lease-name") {
            next(options.leaseName);
        } else if (flag == L"--require-lanes") {
            std::wstring value;
            next(value);
            options.requireLanes = splitLanes(value);
        } else {
            throw std::invalid_argument("unknown argument: " + toUtf8(flag));
        }
    }
    if (options.receipt.empty()) {
        throw std::invalid_argument("--receipt is required");
    }
    if (options.timeoutSeconds < 1 || options.timeoutSeconds > 7200) {
        throw std::invalid_argument("--timeout-seconds must be 1..7200");
    }
    if (options.mode == L"monitor") {
        if (options.monitorScript.empty() || options.buildDir.empty() || options.runRoot.empty()) {
            throw std::invalid_argument(
                "monitor mode requires --monitor-script, --build-dir and --run-root");
        }
        if (options.workload.empty()) {
            throw std::invalid_argument("monitor mode requires --workload");
        }
    } else if (options.mode == L"fixture") {
        if (options.fixtureExe.empty()) {
            throw std::invalid_argument("fixture mode requires --fixture-exe");
        }
        if (options.fixtureEvidence.empty()) {
            options.fixtureEvidence = options.receipt.wstring() + L".fixture.json";
        }
        for (const auto& arg : options.fixtureArgs) {
            if (arg == L"--evidence" || arg == L"--child-evidence") {
                throw std::invalid_argument(
                    "fixture args must not override --evidence/--child-evidence");
            }
        }
    } else {
        throw std::invalid_argument("--mode must be monitor or fixture");
    }
    return true;
}

void printUsage()
{
    std::cout
        << "usage:\n"
        << "  arcmesh_supervisor_launch --mode monitor --monitor-script PATH --build-dir DIR\n"
        << "      --run-root DIR --workload NAME [--workload-args ARGS] --timeout-seconds N\n"
        << "      --receipt PATH [--log PATH] [--require-lanes ui,graphics]\n"
        << "  arcmesh_supervisor_launch --mode fixture --fixture-exe PATH\n"
        << "      [--fixture-arg ARG ...] [--require-nested] --timeout-seconds N --receipt PATH\n"
        << "      [--test-inject-assignment-failure] [--test-inject-resume-failure]\n";
}

} // namespace

int wmain(int argc, wchar_t** argv)
{
    Options options;
    try {
        if (!parseOptions(argc, argv, options)) {
            printUsage();
            return 0;
        }
    } catch (const std::exception& error) {
        std::cerr << "arcmesh_supervisor_launch: " << error.what() << '\n';
        printUsage();
        return 2;
    }
    if (fileExists(options.receipt)) {
        std::cerr << "arcmesh_supervisor_launch: receipt already exists: "
                  << options.receipt.string() << '\n';
        return 2;
    }
    std::wstring error;
    if (!ensureParent(options.receipt, error)) {
        std::cerr << "arcmesh_supervisor_launch: " << toUtf8(error) << '\n';
        return 2;
    }
    if (!options.log.empty() && !ensureParent(options.log, error)) {
        std::cerr << "arcmesh_supervisor_launch: " << toUtf8(error) << '\n';
        return 2;
    }
    if (!options.fixtureEvidence.empty() && !ensureParent(options.fixtureEvidence, error)) {
        std::cerr << "arcmesh_supervisor_launch: " << toUtf8(error) << '\n';
        return 2;
    }

    Receipt receipt;
    receipt.startedUtc = isoNow();
    receipt.testSeam = options.injectAssignmentFailure || options.injectResumeFailure;
    receipt.benchmarkRealExecution = false;
    const auto started = std::chrono::steady_clock::now();

    // Inherited oneAPI runtime for the monitor's CPU worker; process-local only.
    if (!options.runtimeDir.empty()) {
        wchar_t current[32767]{};
        const DWORD length = GetEnvironmentVariableW(L"PATH", current, 32767);
        const std::wstring path = (options.runtimeDir.wstring() + L";" +
                                   (length != 0 ? std::wstring(current, length) : L""));
        SetEnvironmentVariableW(L"PATH", path.c_str());
    }

    receipt.lease = acquireLease(options.leaseName);
    if (!receipt.lease.acquired) {
        receipt.failureCode = L"lease_busy";
        receipt.failureReason = receipt.lease.error;
        receipt.job.ownedZero = true; // no Job was created
        receipt.launch.exitCode = 2;
        try {
            writeReceipt(options.receipt, receipt);
        } catch (const std::exception& writeError) {
            std::cerr << "arcmesh_supervisor_launch: " << writeError.what() << '\n';
            return 1;
        }
        std::cout << "{\"decision\":\"refuse\",\"code\":\"lease_busy\"}\n";
        return 2;
    }

    if (options.mode == L"monitor") {
        std::error_code runRootEc;
        if (std::filesystem::exists(options.runRoot, runRootEc)) {
            if (runRootEc || !std::filesystem::is_directory(options.runRoot, runRootEc) ||
                !std::filesystem::is_empty(options.runRoot, runRootEc)) {
                receipt.failureCode = L"run_root_not_fresh";
                receipt.failureReason =
                    L"monitor run-root must be empty and fresh: " + options.runRoot.wstring();
                releaseLease(receipt.lease);
                receipt.job.ownedZero = true;
                receipt.launch.exitCode = 2;
                try {
                    writeReceipt(options.receipt, receipt);
                } catch (const std::exception& writeError) {
                    std::cerr << "arcmesh_supervisor_launch: " << writeError.what() << '\n';
                    return 1;
                }
                std::cout << "{\"decision\":\"refuse\",\"code\":"
                          << jsonString(toUtf8(receipt.failureCode)) << "}\n";
                return 2;
            }
        } else {
            std::filesystem::create_directories(options.runRoot, runRootEc);
            if (runRootEc) {
                receipt.failureCode = L"run_root_create_failed";
                receipt.failureReason = L"cannot create monitor run-root: " + options.runRoot.wstring();
                releaseLease(receipt.lease);
                receipt.job.ownedZero = true;
                receipt.launch.exitCode = 2;
                try {
                    writeReceipt(options.receipt, receipt);
                } catch (const std::exception& writeError) {
                    std::cerr << "arcmesh_supervisor_launch: " << writeError.what() << '\n';
                    return 1;
                }
                std::cout << "{\"decision\":\"refuse\",\"code\":"
                          << jsonString(toUtf8(receipt.failureCode)) << "}\n";
                return 2;
            }
        }
    }
    std::wstring executable;
    std::vector<std::wstring> args;
    if (options.mode == L"monitor") {
        executable = kPowerShell;
        args = {L"-NoProfile", L"-NonInteractive", L"-ExecutionPolicy", L"Bypass",
                L"-File", options.monitorScript.wstring(), L"-BuildDir",
                options.buildDir.wstring(), L"-RunRoot", options.runRoot.wstring()};
        if (options.workload == L"none") {
            args.push_back(L"-NoWorkload");
        } else {
            args.push_back(L"-Workload");
            args.push_back(options.workload);
            if (!options.workloadArgs.empty()) {
                args.push_back(L"-" + options.workload + L"Args");
                args.push_back(options.workloadArgs);
            }
        }
        args.push_back(L"-WorkerTimeoutSeconds");
        args.push_back(std::to_wstring(options.timeoutSeconds));
    } else {
        executable = options.fixtureExe.wstring();
        args = options.fixtureArgs;
        const std::wstring childEvidence = buildFixtureChildEvidence(options);
        args.push_back(L"--evidence");
        args.push_back(options.fixtureEvidence.wstring());
        args.push_back(L"--child-evidence");
        args.push_back(childEvidence);
    }

    if (!launchOwned(options, executable, args, receipt.launch, receipt.job, error)) {
        receipt.failureCode = options.injectAssignmentFailure
                                  ? L"assignment_failure_injected"
                                  : options.injectResumeFailure ? L"resume_failure_injected"
                                                                 : L"launch_failed";
        receipt.failureReason = error;
        receipt.launch.exitCode = 2;
        receipt.job.activeAfter = 0;
        receipt.job.ownedZero = true; // child was terminated while suspended
        if (receipt.job.handle != nullptr) {
            CloseHandle(receipt.job.handle);
            receipt.job.handle = nullptr;
        }
        if (receipt.launch.process.hThread != nullptr) {
            CloseHandle(receipt.launch.process.hThread);
            receipt.launch.process.hThread = nullptr;
        }
        if (receipt.launch.process.hProcess != nullptr) {
            CloseHandle(receipt.launch.process.hProcess);
            receipt.launch.process.hProcess = nullptr;
        }
        if (receipt.launch.log != INVALID_HANDLE_VALUE) {
            CloseHandle(receipt.launch.log);
            receipt.launch.log = INVALID_HANDLE_VALUE;
        }
        releaseLease(receipt.lease);
        receipt.elapsedSeconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        try {
            writeReceipt(options.receipt, receipt);
        } catch (const std::exception& writeError) {
            std::cerr << "arcmesh_supervisor_launch: " << writeError.what() << '\n';
            return 1;
        }
        std::cout << "{\"decision\":\"refuse\",\"code\":"
                  << jsonString(toUtf8(receipt.failureCode)) << "}\n";
        return 2;
    }

    CloseHandle(receipt.launch.process.hThread);
    receipt.launch.process.hThread = nullptr;
    const auto deadline =
        started + std::chrono::seconds(options.timeoutSeconds);
    bool complete = false;
    while (true) {
        const DWORD waited = WaitForSingleObject(receipt.launch.process.hProcess, 50);
        sampleJob(receipt.job.handle, receipt.job);
        if (waited == WAIT_OBJECT_0) {
            complete = true;
            break;
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            break;
        }
    }
    if (!complete) {
        receipt.launch.timedOut = true;
        TerminateJobObject(receipt.job.handle, 124);
        WaitForSingleObject(receipt.launch.process.hProcess, 5000);
    }
    GetExitCodeProcess(receipt.launch.process.hProcess, &receipt.launch.exitCode);
    sampleJob(receipt.job.handle, receipt.job);

    // Straggler cleanup: the kill-on-close Job owns any descendant that outlived the
    // launcher. Prove zero, terminating and re-querying if necessary.
    bool activeOk = false;
    receipt.job.activeAfter = jobActive(receipt.job.handle, activeOk);
    if (!activeOk || receipt.job.activeAfter != 0) {
        TerminateJobObject(receipt.job.handle, 125);
        WaitForSingleObject(receipt.launch.process.hProcess, 2000);
        Sleep(200);
        receipt.job.activeAfter = jobActive(receipt.job.handle, activeOk);
    }
    receipt.job.ownedZero = activeOk && receipt.job.activeAfter == 0;
    if (!receipt.job.ownedZero) {
        receipt.failureCode = L"owned_members_remaining";
        receipt.failureReason = L"owned Job still reports active processes after termination";
    }
    CloseHandle(receipt.job.handle);
    receipt.job.handle = nullptr;
    CloseHandle(receipt.launch.process.hProcess);
    receipt.launch.process.hProcess = nullptr;
    if (receipt.launch.log != INVALID_HANDLE_VALUE) {
        CloseHandle(receipt.launch.log);
        receipt.launch.log = INVALID_HANDLE_VALUE;
    }
    releaseLease(receipt.lease);
    receipt.elapsedSeconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();

    if (options.mode == L"monitor") {
        validateMonitor(options.runRoot, options.requireLanes, receipt.monitor);
    } else {
        std::vector<std::wstring> expectedArgs = options.fixtureArgs;
        expectedArgs.push_back(L"--evidence");
        expectedArgs.push_back(options.fixtureEvidence.wstring());
        expectedArgs.push_back(L"--child-evidence");
        expectedArgs.push_back(buildFixtureChildEvidence(options));
        validateFixture(options, expectedArgs, receipt.fixture);
    }

    const bool launchOk = receipt.launch.started && !receipt.launch.timedOut &&
                          receipt.launch.exitCode == 0 && receipt.job.assigned &&
                          receipt.job.inJobBeforeResume && receipt.job.resumeOk;
    const bool payloadOk = options.mode == L"monitor" ? receipt.monitor.ok : receipt.fixture.reasons.empty();
    if (receipt.failureCode.empty()) {
        if (!launchOk) {
            receipt.failureCode = receipt.launch.timedOut ? L"timeout" : L"workload_failed";
            receipt.failureReason = L"launch did not complete successfully";
        } else if (!payloadOk) {
            receipt.failureCode = options.mode == L"monitor" ? L"monitor_rejected"
                                                             : L"fixture_rejected";
            receipt.failureReason = options.mode == L"monitor"
                                        ? L"monitor summary did not prove the required lanes"
                                        : L"fixture evidence did not prove Job membership";
        } else if (!receipt.job.ownedZero) {
            receipt.failureCode = L"owned_members_remaining";
        }
    }
    receipt.decision = receipt.failureCode.empty() ? L"pass" : L"refuse";
    try {
        writeReceipt(options.receipt, receipt);
    } catch (const std::exception& writeError) {
        std::cerr << "arcmesh_supervisor_launch: " << writeError.what() << '\n';
        return 1;
    }
    std::cout << "{\"decision\":" << jsonString(toUtf8(receipt.decision))
              << ",\"code\":" << jsonString(toUtf8(receipt.failureCode))
              << ",\"receipt\":" << jsonString(toUtf8(options.receipt.wstring())) << "}\n";
    return receipt.decision == L"pass" ? 0 : 3;
}
