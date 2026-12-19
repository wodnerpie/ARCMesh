// supervised fixture: proves Job membership at first action, optional nested child.
//
// This is a harmless CPU test process. It writes <evidence>.first.json before any sleep
// or child launch, so an assignment/resume failure leaves no user-action proof. The full
// <evidence> file records exact argv for the quoted-argument check.

#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <thread>
#include <vector>

namespace {

struct Options {
    std::filesystem::path evidence;
    std::filesystem::path childEvidence;
    bool nested = false;
    int sleepMs = 0;
    int childSleepMs = 100;
    int exitCode = 0;
    std::vector<std::wstring> probeArgs;
};

[[nodiscard]] std::string toUtf8(std::wstring_view value)
{
    if (value.empty()) {
        return {};
    }
    const int size = WideCharToMultiByte(CP_UTF8, 0, value.data(),
                                         static_cast<int>(value.size()), nullptr, 0, nullptr,
                                         nullptr);
    std::string result(static_cast<std::size_t>(size), '\0');
    WideCharToMultiByte(CP_UTF8, 0, value.data(), static_cast<int>(value.size()), result.data(),
                        size, nullptr, nullptr);
    return result;
}

[[nodiscard]] std::string jsonString(std::string_view value)
{
    std::string out;
    out.push_back('"');
    for (const char character : value) {
        const unsigned char byte = static_cast<unsigned char>(character);
        switch (character) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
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

void ensureParent(const std::filesystem::path& path)
{
    std::error_code ec;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
    }
}

void writeJsonArray(std::ofstream& out, const std::vector<std::wstring>& values)
{
    out << '[';
    for (std::size_t index = 0; index < values.size(); ++index) {
        if (index != 0) {
            out << ',';
        }
        out << jsonString(toUtf8(values[index]));
    }
    out << ']';
}

void writeFirst(const std::filesystem::path& path, bool inJob, const std::wstring& arguments,
                const std::vector<std::wstring>& argv)
{
    ensureParent(path);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << "{\"in_job\":" << (inJob ? "true" : "false")
        << ",\"pid\":" << GetCurrentProcessId()
        << ",\"command_line\":" << jsonString(toUtf8(arguments))
        << ",\"args\":";
    writeJsonArray(out, argv);
    out << "}\n";
}

[[nodiscard]] bool parse(int count, wchar_t** argv, Options& options)
{
    for (int index = 1; index < count; ++index) {
        const std::wstring_view flag = argv[index];
        auto next = [&](std::wstring& value) -> bool {
            if (++index >= count) {
                return false;
            }
            value = argv[index];
            return true;
        };
        std::wstring value;
        if (flag == L"--evidence") {
            if (!next(value)) return false;
            options.evidence = value;
        } else if (flag == L"--child-evidence") {
            if (!next(value)) return false;
            options.childEvidence = value;
        } else if (flag == L"--nested") {
            options.nested = true;
        } else if (flag == L"--sleep-ms") {
            if (!next(value)) return false;
            options.sleepMs = std::stoi(value);
        } else if (flag == L"--child-sleep-ms") {
            if (!next(value)) return false;
            options.childSleepMs = std::stoi(value);
        } else if (flag == L"--exit-code") {
            if (!next(value)) return false;
            options.exitCode = std::stoi(value);
        } else if (flag == L"--probe-arg") {
            if (!next(value)) return false;
            options.probeArgs.push_back(value);
        } else {
            std::cerr << "supervisor_fixture: unknown argument " << toUtf8(flag) << '\n';
            return false;
        }
    }
    return !options.evidence.empty();
}

} // namespace

int wmain(int argc, wchar_t** argv)
{
    Options options;
    if (!parse(argc, argv, options)) {
        std::cerr << "usage: supervisor_fixture --evidence PATH [--nested] [--sleep-ms N]\n";
        return 2;
    }
    const std::wstring arguments = GetCommandLineW();
    std::vector<std::wstring> allArgs;
    for (int index = 1; index < argc; ++index) {
        allArgs.emplace_back(argv[index]);
    }

    BOOL inJob = FALSE;
    IsProcessInJob(GetCurrentProcess(), nullptr, &inJob);
    // First user action: prove ownership before sleep, child launch or output.
    const std::filesystem::path first = options.evidence.wstring() + L".first.json";
    writeFirst(first, inJob != FALSE, arguments, allArgs);

    DWORD childPid = 0;
    DWORD childExit = 0;
    if (options.nested) {
        std::filesystem::path childEvidence = options.childEvidence;
        if (childEvidence.empty()) {
            childEvidence = options.evidence.wstring() + L".nested";
        }
        std::vector<std::wstring> childArgs = {
            L"--evidence", childEvidence.wstring(), L"--sleep-ms",
            std::to_wstring(options.childSleepMs)};
        for (const auto& probe : options.probeArgs) {
            childArgs.push_back(L"--probe-arg");
            childArgs.push_back(probe);
        }
        std::wstring line = commandLine(argv[0], childArgs);
        std::vector<wchar_t> mutableLine(line.begin(), line.end());
        mutableLine.push_back(L'\0');
        STARTUPINFOW si{};
        si.cb = sizeof(si);
        PROCESS_INFORMATION pi{};
        if (!CreateProcessW(nullptr, mutableLine.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW,
                            nullptr, nullptr, &si, &pi)) {
            std::cerr << "supervisor_fixture: nested CreateProcessW failed: " << GetLastError()
                      << '\n';
            return 3;
        }
        childPid = pi.dwProcessId;
        WaitForSingleObject(pi.hProcess, INFINITE);
        GetExitCodeProcess(pi.hProcess, &childExit);
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
    }

    if (options.sleepMs > 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(options.sleepMs));
    }
    ensureParent(options.evidence);
    std::ofstream out(options.evidence, std::ios::binary | std::ios::trunc);
    out << "{\"in_job\":" << (inJob != FALSE ? "true" : "false")
        << ",\"pid\":" << GetCurrentProcessId()
        << ",\"nested_pid\":" << childPid << ",\"nested_exit\":" << childExit
        << ",\"command_line\":" << jsonString(toUtf8(arguments)) << ",\"args\":";
    writeJsonArray(out, allArgs);
    out << ",\"probe_args\":";
    writeJsonArray(out, options.probeArgs);
    out << "}\n";
    if (!out) {
        return 4;
    }
    if (childExit != 0) {
        return static_cast<int>(childExit);
    }
    return options.exitCode;
}
