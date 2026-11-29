// arcmesh_desktop_probe: two independent latency lanes, one CSV row per attempt.
//
//   ui       FindWindowW(Shell_TrayWnd) + SendMessageTimeoutW(WM_NULL): the
//            shell's message round trip, not a frame or input latency.
//   graphics One 1920x1080 D3D11 copy + D3D11_QUERY_EVENT round trip on the Arc
//            A770: queue progress only, no swap chain, nothing presented.
//
// No args: both lanes until a line or EOF on stdin. --self-test: a hidden
// probe-owned window with a slow WM_NULL, sampled by the same function. A
// blocked driver call may hang shutdown; the caller supplies a process timeout.
// CSV to stdout, flushed per row; diagnostics to stderr.

#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <d3d11.h>
#include <dxgi1_4.h>
#include <wrl/client.h>

#include <atomic>
#include <cstdio>
#include <cstring>
#include <cwchar>
#include <fcntl.h>
#include <io.h>
#include <mutex>
#include <thread>

using Microsoft::WRL::ComPtr;

namespace {

constexpr double kIntervalMs = 100.0;
constexpr UINT kSendTimeoutMs = 200;
constexpr UINT kGraphicsPollMs = 200;
constexpr DWORD kSelfTestDelayMs = 400;
constexpr SIZE_T kA770MinVram = 12ull * 1024 * 1024 * 1024;  // 16 GB SKU, not 8 GB

enum class Status { Ok, Timeout, Unavailable, Error };
const char* const kStatusNames[] = {"ok", "timeout", "unavailable", "error"};
const char* statusName(Status status) { return kStatusNames[static_cast<int>(status)]; }

LARGE_INTEGER g_frequency{};
std::atomic<bool> g_stop{false};
std::mutex g_outputMutex;

LONGLONG qpc()
{
    LARGE_INTEGER counter;
    QueryPerformanceCounter(&counter);
    return counter.QuadPart;
}

LONGLONG ticks(double milliseconds)
{
    return static_cast<LONGLONG>(milliseconds * static_cast<double>(g_frequency.QuadPart) / 1000.0);
}

void emit(const char* lane, LONGLONG scheduled, LONGLONG begin, LONGLONG end, Status status,
          long detail)
{
    const std::lock_guard<std::mutex> lock(g_outputMutex);
    std::printf("%s,%lld,%lld,%lld,%s,%ld\n", lane, static_cast<long long>(scheduled),
                static_cast<long long>(begin), static_cast<long long>(end), statusName(status),
                detail);
    std::fflush(stdout);
}

void note(const char* text)
{
    const std::lock_guard<std::mutex> lock(g_outputMutex);
    std::fprintf(stderr, "arcmesh_desktop_probe: %s\n", text);
}

// One pacer per lane. The slot is fixed before the wait, so begin_qpc minus
// scheduled_qpc is scheduling jitter, not sample duration.
struct Pacer
{
    LONGLONG slot = 0, next = qpc();

    bool wait()
    {
        for (;;) {
            if (g_stop.load(std::memory_order_relaxed)) { return false; }
            const LONGLONG remaining = next - qpc();
            if (remaining <= 0) { break; }
            const double ms = static_cast<double>(remaining) * 1000.0 /
                              static_cast<double>(g_frequency.QuadPart);
            Sleep(ms > 2.0 ? static_cast<DWORD>(ms - 1.0) : 1);
        }
        slot = next;
        return true;
    }

    void advance()
    {
        const LONGLONG now = qpc(), step = ticks(kIntervalMs);
        do {
            next += step;
        } while (next < now);  // skip missed slots rather than burst
    }
};

struct SampleResult
{
    Status status = Status::Ok;
    long detail = 0;
};

// Shared by the ui lane and the self-test: same call, same 200 ms timeout.
// ERROR_TIMEOUT is a timeout; any other failure is an error. SMTO_ERRORONEXIT
// turns a dead window into an error instead of a hang.
SampleResult sampleWindow(HWND window)
{
    if (window == nullptr) { return {Status::Unavailable, 0}; }
    DWORD_PTR answer = 0;
    SetLastError(ERROR_SUCCESS);
    if (SendMessageTimeoutW(window, WM_NULL, 0, 0, SMTO_BLOCK | SMTO_ERRORONEXIT, kSendTimeoutMs,
                            &answer) != 0) {
        return {};
    }
    const DWORD error = GetLastError();
    return {error == ERROR_TIMEOUT ? Status::Timeout : Status::Error, static_cast<long>(error)};
}

void runUiLane()
{
    Pacer pacer;
    while (pacer.wait()) {
        const LONGLONG begin = qpc();
        const SampleResult result = sampleWindow(FindWindowW(L"Shell_TrayWnd", nullptr));
        const LONGLONG end = qpc();
        emit("ui", pacer.slot, begin, end, result.status, result.detail);
        pacer.advance();
    }
}

struct Graphics
{
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    ComPtr<ID3D11Texture2D> source, destination;
    ComPtr<ID3D11Query> query;
};

// The lane must measure the A770, not whatever adapter is first, so a different
// GPU is reported unavailable instead of being sampled silently.
SampleResult initGraphics(Graphics& gfx)
{
    ComPtr<IDXGIFactory1> factory;
    HRESULT hr = CreateDXGIFactory1(IID_PPV_ARGS(factory.GetAddressOf()));
    if (FAILED(hr)) {
        note("CreateDXGIFactory1 failed");
        return {Status::Unavailable, hr};
    }

    ComPtr<IDXGIAdapter1> adapter;
    for (UINT index = 0; factory->EnumAdapters1(index, adapter.ReleaseAndGetAddressOf()) == S_OK;
         ++index) {
        DXGI_ADAPTER_DESC1 description{};
        if (SUCCEEDED(adapter->GetDesc1(&description)) &&
            (description.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) == 0 && description.VendorId == 0x8086 &&
            description.DeviceId == 0x56a0 && description.DedicatedVideoMemory >= kA770MinVram) {
            break;
        }
        adapter.Reset();
    }
    if (!adapter) {
        note("no Intel Arc A770 16 GB (8086:56a0) adapter");
        return {Status::Unavailable, 0};
    }

    const D3D_FEATURE_LEVEL levels[] = {D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0};
    hr = D3D11CreateDevice(adapter.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0, levels,
                           ARRAYSIZE(levels), D3D11_SDK_VERSION, gfx.device.GetAddressOf(),
                           nullptr, gfx.context.GetAddressOf());
    if (FAILED(hr)) {
        note("D3D11CreateDevice failed");
        return {Status::Unavailable, hr};
    }

    const D3D11_TEXTURE2D_DESC texture{.Width = 1920, .Height = 1080, .MipLevels = 1,
                                       .ArraySize = 1, .Format = DXGI_FORMAT_B8G8R8A8_UNORM,
                                       .SampleDesc = {1, 0}, .Usage = D3D11_USAGE_DEFAULT};
    hr = gfx.device->CreateTexture2D(&texture, nullptr, gfx.source.GetAddressOf());
    if (SUCCEEDED(hr)) {
        hr = gfx.device->CreateTexture2D(&texture, nullptr, gfx.destination.GetAddressOf());
    }
    if (SUCCEEDED(hr)) {
        const D3D11_QUERY_DESC query{.Query = D3D11_QUERY_EVENT};
        hr = gfx.device->CreateQuery(&query, gfx.query.GetAddressOf());
    }
    if (FAILED(hr)) {
        note("graphics resources failed");
        return {Status::Unavailable, hr};
    }
    return {};
}

void runGraphicsLane()
{
    Graphics gfx;
    const SampleResult ready = initGraphics(gfx);
    if (ready.status != Status::Ok) {
        const LONGLONG now = qpc();
        emit("graphics", now, now, now, ready.status, ready.detail);
        return;
    }

    Pacer pacer;
    while (pacer.wait()) {
        const LONGLONG begin = qpc();
        gfx.context->CopyResource(gfx.destination.Get(), gfx.source.Get());
        gfx.context->End(gfx.query.Get());
        gfx.context->Flush();  // one flush; the query is the completion signal
        const LONGLONG deadline = begin + ticks(kGraphicsPollMs);

        HRESULT data = S_FALSE;
        for (;;) {
            data = gfx.context->GetData(gfx.query.Get(), nullptr, 0,
                                        D3D11_ASYNC_GETDATA_DONOTFLUSH);
            if (data != S_FALSE || qpc() >= deadline) { break; }
            Sleep(1);
        }
        const LONGLONG end = qpc();

        if (data == S_OK) {
            emit("graphics", pacer.slot, begin, end, Status::Ok, 0);
            pacer.advance();
            continue;
        }
        // Never queue behind an outstanding sample: report it and stop the lane.
        const bool timedOut = data == S_FALSE;
        note(timedOut ? "graphics sample timed out; stopping the graphics lane"
                      : "graphics query failed; stopping the graphics lane");
        emit("graphics", pacer.slot, begin, end, timedOut ? Status::Timeout : Status::Error,
             timedOut ? 0 : data);
        return;
    }
}

// Self-test only: a hidden, probe-owned window on its own thread. WM_NULL sleeps
// past the sampling timeout, so sampleWindow must report a timeout.
constexpr wchar_t kControlClass[] = L"ArcMeshDesktopProbeSelfTest";

LRESULT CALLBACK controlWindowProc(HWND window, UINT message, WPARAM wParam, LPARAM lParam)
{
    if (message == WM_NULL) {
        Sleep(kSelfTestDelayMs);
        return 0;
    }
    if (message == WM_DESTROY) {
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcW(window, message, wParam, lParam);
}

int selfTest()
{
    const WNDCLASSW windowClass{.lpfnWndProc = controlWindowProc,
                               .hInstance = GetModuleHandleW(nullptr),
                               .lpszClassName = kControlClass};
    if (RegisterClassW(&windowClass) == 0) {
        note("could not register the control window class");
        return 1;
    }
    const HWND window = CreateWindowExW(0, kControlClass, L"", 0, 0, 0, 0, 0, HWND_MESSAGE,
                                        nullptr, windowClass.hInstance, nullptr);
    if (window == nullptr) {
        note("could not create the control window");
        return 1;
    }

    bool detected = false;
    std::thread sample([&] {
        const LONGLONG begin = qpc();
        const SampleResult result = sampleWindow(window);
        emit("control", begin, begin, qpc(), result.status, result.detail);
        detected = result.status == Status::Timeout;
        PostMessageW(window, WM_CLOSE, 0, 0);
    });
    MSG message;
    while (GetMessageW(&message, nullptr, 0, 0) > 0) {
        DispatchMessageW(&message);
    }
    sample.join();
    UnregisterClassW(kControlClass, windowClass.hInstance);
    if (!detected) {
        note("self-test failed: slow WM_NULL was not reported as timeout");
        return 1;
    }
    return 0;
}

void runLanes()
{
    std::thread ui(runUiLane);
    std::thread graphics(runGraphicsLane);

    // Stop on one line or EOF; the line's content is irrelevant.
    const HANDLE input = GetStdHandle(STD_INPUT_HANDLE);
    const bool usable = input != nullptr && input != INVALID_HANDLE_VALUE;
    char buffer[128];
    DWORD read = 0;
    while (usable && ReadFile(input, buffer, sizeof buffer, &read, nullptr) && read > 0 &&
           std::memchr(buffer, '\n', read) == nullptr) {
    }
    g_stop.store(true, std::memory_order_relaxed);

    ui.join();
    graphics.join();
}

}  // namespace

int wmain(int argc, wchar_t** argv)
{
    const bool selfTestMode = argc == 2 && std::wcscmp(argv[1], L"--self-test") == 0;
    if (!selfTestMode && argc != 1) {
        std::fputs("usage: arcmesh_desktop_probe.exe [--self-test]\n", stderr);
        return 2;
    }
    // Byte-exact LF rows on a pipe as well as on a console.
    _setmode(_fileno(stdout), _O_BINARY);
    if (!QueryPerformanceFrequency(&g_frequency)) {
        note("QPC clock unavailable");
        return 1;
    }
    std::fputs("lane,scheduled_qpc,begin_qpc,end_qpc,status,detail\n", stdout);
    std::fflush(stdout);
    if (selfTestMode) { return selfTest(); }
    runLanes();
    return 0;
}
