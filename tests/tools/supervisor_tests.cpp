// Focused end-to-end tests for arcmesh_supervisor_launch.
//
// Each case runs the real launcher and fixture on this Windows host and inspects the
// machine-readable receipt. The fixture writes its first-action proof before sleeping or
// spawning a child, so an assignment/resume failure that leaves no proof is observable.

#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include "app/json_read.h"

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

namespace {

using arcmesh::app::json_parse::JsonReader;
using arcmesh::app::json_parse::JsonValue;

int failures = 0;

void check(bool condition, const std::string& message)
{
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

[[nodiscard]] std::wstring quoteArgument(std::wstring_view argument)
{
    if (!argument.empty() && argument.find_first_of(L" \t\n\v\"") == std::wstring_view::npos) {
        return std::wstring(argument);
    }
    std::wstring result = L"\"";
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

[[nodiscard]] std::wstring commandLine(const std::filesystem::path& exe,
                                       const std::vector<std::wstring>& args)
{
    std::wstring line = quoteArgument(exe.wstring());
    for (const auto& arg : args) {
        line.push_back(L' ');
        line += quoteArgument(arg);
    }
    return line;
}

struct ProcessResult {
    DWORD exitCode = 0;
    bool timedOut = false;
};

[[nodiscard]] ProcessResult runProcess(const std::filesystem::path& exe,
                                       const std::vector<std::wstring>& args,
                                       DWORD timeoutMs = 30000)
{
    ProcessResult result;
    std::wstring line = commandLine(exe, args);
    std::vector<wchar_t> mutableLine(line.begin(), line.end());
    mutableLine.push_back(L'\0');
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    if (!CreateProcessW(nullptr, mutableLine.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW,
                        nullptr, nullptr, &si, &pi)) {
        result.exitCode = 0xFFFFFFFFu;
        return result;
    }
    const DWORD wait = WaitForSingleObject(pi.hProcess, timeoutMs);
    if (wait == WAIT_TIMEOUT) {
        result.timedOut = true;
        TerminateProcess(pi.hProcess, 124);
        WaitForSingleObject(pi.hProcess, 5000);
    }
    GetExitCodeProcess(pi.hProcess, &result.exitCode);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return result;
}

[[nodiscard]] ProcessResult runProcessInJob(const std::filesystem::path& exe,
                                              const std::vector<std::wstring>& args, HANDLE job,
                                              DWORD timeoutMs = 30000)
{
    ProcessResult result;
    std::wstring line = commandLine(exe, args);
    std::vector<wchar_t> mutableLine(line.begin(), line.end());
    mutableLine.push_back(L'\0');
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    if (!CreateProcessW(nullptr, mutableLine.data(), nullptr, nullptr, FALSE,
                        CREATE_NO_WINDOW | CREATE_SUSPENDED, nullptr, nullptr, &si, &pi)) {
        result.exitCode = 0xFFFFFFFFu;
        return result;
    }
    if (!AssignProcessToJobObject(job, pi.hProcess)) {
        TerminateProcess(pi.hProcess, 1);
        WaitForSingleObject(pi.hProcess, 5000);
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
        result.exitCode = 0xFFFFFFFEu;
        return result;
    }
    BOOL inJob = FALSE;
    if (!IsProcessInJob(pi.hProcess, job, &inJob) || !inJob ||
        ResumeThread(pi.hThread) == static_cast<DWORD>(-1)) {
        TerminateJobObject(job, 1);
        WaitForSingleObject(pi.hProcess, 5000);
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
        result.exitCode = 0xFFFFFFFDu;
        return result;
    }
    const DWORD wait = WaitForSingleObject(pi.hProcess, timeoutMs);
    if (wait == WAIT_TIMEOUT) {
        result.timedOut = true;
        TerminateJobObject(job, 124);
        WaitForSingleObject(pi.hProcess, 5000);
    }
    GetExitCodeProcess(pi.hProcess, &result.exitCode);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return result;
}

[[nodiscard]] bool readReceipt(const std::filesystem::path& path, JsonValue& value)
{
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        return false;
    }
    const std::string text{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
    JsonReader reader(text);
    return reader.parse(value);
}

[[nodiscard]] bool boolField(const JsonValue& value, std::string_view name, bool fallback = false)
{
    const auto* found = value.member(name);
    return found != nullptr && found->kind == JsonValue::Kind::boolean ? found->boolean : fallback;
}

[[nodiscard]] double numberField(const JsonValue& value, std::string_view name,
                                 double fallback = 0.0)
{
    const auto* found = value.member(name);
    return found != nullptr && found->kind == JsonValue::Kind::number ? found->number : fallback;
}

[[nodiscard]] std::string stringField(const JsonValue& value, std::string_view name)
{
    const auto* found = value.member(name);
    return found != nullptr && found->kind == JsonValue::Kind::string ? found->text : std::string();
}

[[nodiscard]] const JsonValue* objectField(const JsonValue& value, std::string_view name)
{
    const auto* found = value.member(name);
    return found != nullptr && found->kind == JsonValue::Kind::object ? found : nullptr;
}

void runFixtureCase(const std::filesystem::path& supervisor,
                    const std::filesystem::path& fixture,
                    const std::filesystem::path& root, const std::string& name,
                    const std::vector<std::wstring>& fixtureArguments, DWORD expectExit,
                    const std::string& expectCode, bool expectTimedOut, bool expectFirstAction,
                    bool expectNested)
{
    const auto receipt = root / (name + ".json");
    std::vector<std::wstring> args = {L"--mode", L"fixture", L"--fixture-exe",
                                      fixture.wstring()};
    for (const auto& argument : fixtureArguments) {
        if (argument.rfind(L"--test-inject-", 0) == 0) {
            args.push_back(argument);
        } else {
            args.push_back(L"--fixture-arg");
            args.push_back(argument);
        }
    }
    args.push_back(L"--timeout-seconds");
    args.push_back(name == "timeout" ? L"1" : L"10");
    args.push_back(L"--receipt");
    args.push_back(receipt.wstring());
    args.push_back(L"--log");
    args.push_back(receipt.wstring() + L".log");
    const ProcessResult process = runProcess(supervisor, args, 30000);
    check(!process.timedOut, "supervisor test process did not time out: " + name);
    check(process.exitCode == expectExit, "exit code for " + name);

    JsonValue value;
    check(readReceipt(receipt, value), "receipt readable for " + name);
    if (value.kind != JsonValue::Kind::object) {
        return;
    }
    check(stringField(value, "decision") == (expectCode.empty() ? "pass" : "refuse"),
          "decision for " + name);
    check(stringField(value, "failure_code") == expectCode, "failure code for " + name);
    const auto* job = objectField(value, "job");
    check(job != nullptr, "job object");
    if (job != nullptr) {
        const bool assignmentFailure = expectCode == "assignment_failure_injected";
        const bool resumeFailure = expectCode == "resume_failure_injected";
        check(boolField(*job, "assigned_before_resume", false) == !assignmentFailure,
              "assigned-before-resume state");
        check(boolField(*job, "is_process_in_job_before_resume", false) == !assignmentFailure,
              "membership-before-resume state");
        check(boolField(*job, "resume_thread_ok", false) == (!assignmentFailure && !resumeFailure),
              "resume state");
        check(boolField(*job, "owned_zero", false), "owned zero");
        check(numberField(*job, "active_processes_after", -1) == 0, "active after zero");
        if (expectNested) {
            check(numberField(*job, "active_processes_peak", 0) >= 2, "nested peak members");
        }
    }
    const auto* launch = objectField(value, "launch");
    check(launch != nullptr && boolField(*launch, "timed_out", true) == expectTimedOut,
          "timeout flag");
    const auto* fixtureValue = objectField(value, "fixture");
    check(fixtureValue != nullptr, "fixture object");
    if (fixtureValue != nullptr) {
        check(boolField(*fixtureValue, "first_action_present", false) == expectFirstAction,
              "first action presence");
        if (expectFirstAction) {
            check(boolField(*fixtureValue, "first_action_in_job", false), "first action in Job");
        }
        if (expectNested) {
            check(boolField(*fixtureValue, "nested_in_job", false), "nested in Job");
            check(boolField(*fixtureValue, "args_roundtrip", false), "quoted args round-trip");
        }
    }
}

} // namespace

int wmain(int argc, wchar_t** argv)
{
    if (argc < 3) {
        std::cerr << "usage: supervisor_tests SUPERVISOR FIXTURE\n";
        return 2;
    }
    const std::filesystem::path supervisor = argv[1];
    const std::filesystem::path fixture = argv[2];
    const auto root = std::filesystem::temp_directory_path() /
                      ("arcmesh_supervisor_tests_" +
                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(root);

    const std::wstring tricky = L"trail\\";
    runFixtureCase(supervisor, fixture, root, "happy",
                   {L"--nested", L"--sleep-ms", L"300", L"--child-sleep-ms", L"100",
                    L"--probe-arg", L"alpha beta", L"--probe-arg", L"quote\"inside",
                    L"--probe-arg", tricky},
                   0, "", false, true, true);
    // Nested supervisor Job: the supervisor itself is assigned to a parent Job before
    // resume, then creates its own kill-on-close Job for the fixture. The child Job is
    // nested; ownership must still be proven and released with zero members.
    HANDLE parentJob = CreateJobObjectW(nullptr, nullptr);
    if (parentJob == nullptr) {
        std::cerr << "FAIL: parent CreateJobObjectW\n";
        ++failures;
    } else {
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        SetInformationJobObject(parentJob, JobObjectExtendedLimitInformation, &limits,
                                sizeof(limits));
        const auto receipt = root / L"nested-parent.json";
        std::vector<std::wstring> args = {
            L"--mode", L"fixture", L"--fixture-exe", fixture.wstring(),
            L"--fixture-arg", L"--nested", L"--fixture-arg", L"--sleep-ms",
            L"--fixture-arg", L"200", L"--fixture-arg", L"--child-sleep-ms",
            L"--fixture-arg", L"50", L"--timeout-seconds", L"10", L"--receipt",
            receipt.wstring(), L"--log", receipt.wstring() + L".log"};
        const ProcessResult process = runProcessInJob(supervisor, args, parentJob, 30000);
        check(process.exitCode == 0, "nested parent supervisor exit");
        JsonValue value;
        check(readReceipt(receipt, value), "nested parent receipt");
        check(stringField(value, "decision") == "pass", "nested parent decision");
        const auto* job = objectField(value, "job");
        check(job != nullptr && boolField(*job, "owned_zero", false), "nested parent owned zero");
        TerminateJobObject(parentJob, 0);
        CloseHandle(parentJob);
    }

    const auto missingReceipt = root / L"missing-exe.json";
    std::vector<std::wstring> missingArgs = {
        L"--mode", L"fixture", L"--fixture-exe", (root / L"no-such-fixture.exe").wstring(),
        L"--timeout-seconds", L"5", L"--receipt", missingReceipt.wstring(),
        L"--log", missingReceipt.wstring() + L".log"};
    const ProcessResult missing = runProcess(supervisor, missingArgs, 30000);
    check(missing.exitCode == 2, "missing fixture exit");
    JsonValue missingValue;
    check(readReceipt(missingReceipt, missingValue), "missing fixture receipt");
    check(stringField(missingValue, "failure_code") == "launch_failed", "missing fixture code");
    const auto* missingLease = objectField(missingValue, "lease");
    check(missingLease != nullptr && boolField(*missingLease, "released", false),
          "missing fixture lease released");

    runFixtureCase(supervisor, fixture, root, "timeout", {L"--sleep-ms", L"5000"}, 3,
                   "timeout", true, true, false);
    runFixtureCase(supervisor, fixture, root, "fault", {L"--exit-code", L"7"}, 3,
                   "workload_failed", false, true, false);
    runFixtureCase(supervisor, fixture, root, "assignfail",
                   {L"--sleep-ms", L"1000", L"--test-inject-assignment-failure"}, 2,
                   "assignment_failure_injected", false, false, false);
    runFixtureCase(supervisor, fixture, root, "resumefail",
                   {L"--sleep-ms", L"1000", L"--test-inject-resume-failure"}, 2,
                   "resume_failure_injected", false, false, false);

    HANDLE lease = CreateMutexW(nullptr, TRUE, L"Global\\ARCMeshW4MonitoredJobLease");
    if (lease == nullptr) {
        std::cerr << "FAIL: CreateMutexW\n";
        ++failures;
    } else {
        const auto receipt = root / "lease.json";
        std::vector<std::wstring> args = {
            L"--mode", L"fixture", L"--fixture-exe", fixture.wstring(),
            L"--fixture-arg", L"--sleep-ms", L"--fixture-arg", L"100",
            L"--timeout-seconds", L"5", L"--receipt", receipt.wstring(),
            L"--log", receipt.wstring() + L".log"};
        const ProcessResult process = runProcess(supervisor, args, 30000);
        JsonValue value;
        check(process.exitCode == 2, "lease contention exit");
        check(readReceipt(receipt, value), "lease receipt");
        check(stringField(value, "failure_code") == "lease_busy", "lease busy code");
        const auto* leaseObject = objectField(value, "lease");
        check(leaseObject != nullptr && !boolField(*leaseObject, "acquired", true),
              "lease not acquired");
        ReleaseMutex(lease);
        CloseHandle(lease);
    }

    std::error_code cleanupEc;
    std::filesystem::remove_all(root, cleanupEc);
    if (failures == 0) {
        std::cout << "supervisor tests passed\n";
    }
    return failures == 0 ? 0 : 1;
}
