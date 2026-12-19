#define NOMINMAX
#include <windows.h>
#include <cstdio>
int main()
{
    HANDLE hj = ::CreateJobObjectW(nullptr, nullptr);
    std::printf("job=%p gle=%lu\n", (void*)hj, ::GetLastError());
    STARTUPINFOW si{}; si.cb = sizeof(si); PROCESS_INFORMATION pi{};
    wchar_t cmd[] = L"D:\\ARCMesh\\W58-diag-20261212\\build-jobprobe\\w58_sleeper.exe";
    BOOL ok = ::CreateProcessW(nullptr, cmd, nullptr, nullptr, FALSE, CREATE_NO_WINDOW | CREATE_SUSPENDED, nullptr, nullptr, &si, &pi);
    std::printf("create ok=%d gle=%lu pid=%lu\n", (int)ok, ::GetLastError(), pi.dwProcessId);
    BOOL a = ::AssignProcessToJobObject(hj, pi.hProcess);
    std::printf("assign=%d gle=%lu\n", (int)a, ::GetLastError());
    auto q = [&](const char* tag) {
        JOBOBJECT_BASIC_ACCOUNTING_INFORMATION acc{};
        BOOL r = ::QueryInformationJobObject(hj, JobObjectBasicAccountingInformation, &acc, sizeof(acc), nullptr);
        std::printf("%s q=%d gle=%lu sizeof=%zu Active=%lu Total=%lu Terminated=%lu PageFaults=%lu\n",
                    tag, (int)r, ::GetLastError(), sizeof(acc),
                    (unsigned long)acc.ActiveProcesses, (unsigned long)acc.TotalProcesses,
                    (unsigned long)acc.TotalTerminatedProcesses, (unsigned long)acc.TotalPageFaultCount);
    };
    q("after-assign-suspended");
    ::ResumeThread(pi.hThread);
    for (int i = 0; i < 6; ++i) { ::Sleep(300); q("poll"); }
    ::WaitForSingleObject(pi.hProcess, 5000);
    q("after-wait-handles-open");
    ::CloseHandle(pi.hThread); ::CloseHandle(pi.hProcess);
    q("after-close-handles");
    ::CloseHandle(hj);
    return 0;
}
