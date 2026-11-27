#define NOMINMAX
#include "runtime.h"

#include <dxgi1_4.h>
#include <wrl/client.h>

#include <algorithm>
#include <bit>
#include <exception>
#include <mutex>
#include <sstream>

namespace arcmesh {
namespace {

constexpr std::uint32_t intelVendorId = 0x8086;
constexpr std::uint32_t a770DeviceId = 0x56a0;
// Allow for memory reserved by the driver; reject the 8 GiB variant.
constexpr std::uint64_t minimumGlobalMemory = 15ULL << 30;

DeviceInfo describe(const sycl::device& device)
{
    namespace info = sycl::info;
    namespace intel = sycl::ext::intel::info::device;

    std::ostringstream backend;
    if (device.get_backend() == sycl::backend::ext_oneapi_level_zero) {
        backend << "level_zero";
    } else {
        backend << device.get_backend();
    }

    DeviceInfo result{
        .name = device.get_info<info::device::name>(),
        .platform = device.get_platform().get_info<info::platform::name>(),
        .backend = backend.str(),
        .driver = device.get_info<info::device::driver_version>(),
        .pciAddress = {},
        .vendorId = device.get_info<info::device::vendor_id>(),
        .deviceId = std::nullopt,
        .globalMemoryBytes = device.get_info<info::device::global_mem_size>(),
        .gpu = device.is_gpu(),
    };
    if (device.has(sycl::aspect::ext_intel_device_id)) {
        result.deviceId = device.get_info<intel::device_id>();
    }
    if (device.has(sycl::aspect::ext_intel_pci_address)) {
        result.pciAddress = device.get_info<intel::pci_address>();
    }
    return result;
}

bool isTarget(const DeviceInfo& device)
{
    return device.gpu && device.backend == "level_zero" &&
           device.vendorId == intelVendorId && device.deviceId == a770DeviceId &&
           !device.pciAddress.empty() && device.globalMemoryBytes >= minimumGlobalMemory;
}

void checkDxgi(HRESULT result, const char* operation)
{
    if (FAILED(result)) {
        std::ostringstream message;
        message << operation << " failed (HRESULT 0x" << std::hex
                << static_cast<std::uint32_t>(result) << ").";
        throw GpuError(GpuErrorCode::deviceFailed, message.str());
    }
}

Microsoft::WRL::ComPtr<IDXGIAdapter3> findAdapter(const sycl::device& device)
{
    if (!device.has(sycl::aspect::ext_intel_device_info_luid)) {
        throw GpuError(GpuErrorCode::deviceFailed, "Level Zero did not expose a Windows adapter LUID.");
    }
    const auto luid = std::bit_cast<LUID>(
        device.get_info<sycl::ext::intel::info::device::luid>());
    Microsoft::WRL::ComPtr<IDXGIFactory4> factory;
    checkDxgi(CreateDXGIFactory1(IID_PPV_ARGS(factory.GetAddressOf())), "CreateDXGIFactory1");

    Microsoft::WRL::ComPtr<IDXGIAdapter3> adapter;
    checkDxgi(factory->EnumAdapterByLuid(luid, IID_PPV_ARGS(adapter.GetAddressOf())),
              "DXGI lookup of the Level Zero device");
    return adapter;
}

std::uint64_t subtractFloor(std::uint64_t amount, std::uint64_t used)
{
    return amount > used ? amount - used : 0;
}

[[noreturn]] void throwDeviceFailure(const std::exception_ptr& error)
{
    try {
        std::rethrow_exception(error);
    } catch (const std::exception& failure) {
        throw GpuError(GpuErrorCode::deviceFailed, failure.what());
    } catch (...) {
        throw GpuError(GpuErrorCode::deviceFailed, "Unknown GPU runtime failure.");
    }
}

struct AsyncFailure {
    std::mutex mutex;
    std::exception_ptr error;

    void record(std::exception_ptr latest) noexcept
    {
        const std::lock_guard lock(mutex);
        if (!error) {
            error = std::move(latest);
        }
    }

    void check()
    {
        std::exception_ptr first;
        {
            const std::lock_guard lock(mutex);
            first = error;
        }
        if (first) {
            throwDeviceFailure(first);
        }
    }
};

} // namespace

namespace detail {

struct GpuState {
    GpuState(const sycl::device& device, MemoryLimits limits, std::stop_token stop)
        : limits(limits), stop(std::move(stop)), adapter(findAdapter(device)),
          maxAllocationBytes(device.get_info<sycl::info::device::max_mem_alloc_size>()),
          queue(device, [errors = failure](sycl::exception_list pending) {
              for (const auto& error : pending) {
                  errors->record(error);
              }
          }, {sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}})
    {}

    MemoryStats stats() const
    {
        DXGI_QUERY_VIDEO_MEMORY_INFO memory{};
        checkDxgi(adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &memory),
                  "QueryVideoMemoryInfo");
        const auto budgetAfterMargin = subtractFloor(memory.Budget, limits.wddmMarginBytes);
        // Windows may lag recently committed allocations. Count at least the
        // bytes we own without counting them twice when Windows includes them.
        const auto accountedUsage = std::max<std::uint64_t>(memory.CurrentUsage, ownedBytes);
        return {limits.ownedBytes, limits.wddmMarginBytes, ownedBytes, peakOwnedBytes,
                memory.Budget, memory.CurrentUsage,
                std::min(limits.ownedBytes - ownedBytes,
                         subtractFloor(budgetAfterMargin, accountedUsage))};
    }

    void checkpoint()
    {
        try {
            queue.throw_asynchronous();
        } catch (const sycl::exception&) {
            failure->record(std::current_exception());
        }
        failure->check();
        if (stop.stop_requested()) {
            throw GpuError(GpuErrorCode::cancelled, "GPU work was cancelled.");
        }
    }

    MemoryLimits limits;
    std::stop_token stop;
    Microsoft::WRL::ComPtr<IDXGIAdapter3> adapter;
    std::uint64_t maxAllocationBytes;
    std::mutex mutex; // Serializes submission and allocation accounting.
    std::uint64_t ownedBytes = 0;
    std::uint64_t peakOwnedBytes = 0;
    bool submissionUncertain = false;
    std::shared_ptr<AsyncFailure> failure = std::make_shared<AsyncFailure>();
    sycl::queue queue;
};

DeviceAllocation::~DeviceAllocation() noexcept
{
    if (!address) {
        return;
    }
    try {
        bool drainQueue;
        {
            const std::lock_guard lock(state->mutex);
            drainQueue = state->submissionUncertain;
        }
        if (drainQueue) {
            state->queue.wait();
        } else if (lastUse) {
            lastUse->wait();
        }
        sycl::free(address, state->queue);
        const std::lock_guard lock(state->mutex);
        state->ownedBytes -= bytes;
    } catch (...) {
        // When completion/free cannot be established, poison the context and
        // leave the allocation charged for the rest of this worker's lifetime.
        state->failure->record(std::current_exception());
    }
}

} // namespace detail

DeviceDiscovery discoverArcDevices()
{
    DeviceDiscovery result;
    for (const auto& device : sycl::device::get_devices()) {
        result.devices.push_back(describe(device));
        if (!result.ambiguous && isTarget(result.devices.back())) {
            if (result.selected) {
                result.selected.reset();
                result.ambiguous = true;
            } else {
                result.selected.emplace(SelectedDevice{device, result.devices.size() - 1});
            }
        }
    }
    return result;
}

DeviceContext::DeviceContext(const sycl::device& device, MemoryLimits limits, std::stop_token stop)
{
    if (!isTarget(describe(device))) {
        throw std::invalid_argument("DeviceContext requires the Arc A770 16 GiB on Level Zero.");
    }
    if (!device.has(sycl::aspect::queue_profiling) ||
        !device.has(sycl::aspect::usm_device_allocations)) {
        throw GpuError(GpuErrorCode::deviceFailed, "The A770 needs queue profiling and device USM.");
    }
    state_ = std::make_shared<detail::GpuState>(device, limits, std::move(stop));
}

std::unique_ptr<detail::DeviceAllocation> DeviceContext::allocateBytes(std::size_t bytes,
                                                                       std::size_t alignment)
{
    auto allocation = std::make_unique<detail::DeviceAllocation>(state_);
    const std::lock_guard lock(state_->mutex);
    state_->checkpoint();
    const auto stats = state_->stats();
    if (bytes > stats.availableBytes || bytes > state_->maxAllocationBytes) {
        throw GpuError(GpuErrorCode::outOfBudget, "GPU allocation exceeds the available budget "
                       "or the device's maximum single allocation.");
    }

    try {
        allocation->address = sycl::aligned_alloc_device(alignment, bytes, state_->queue);
    } catch (const sycl::exception& failure) {
        if (failure.code() == sycl::errc::memory_allocation) {
            throw GpuError(GpuErrorCode::allocationFailed, failure.what());
        }
        state_->failure->record(std::current_exception());
        throw GpuError(GpuErrorCode::deviceFailed, failure.what());
    }
    if (!allocation->address) {
        throw GpuError(GpuErrorCode::allocationFailed, "Device USM allocation failed.");
    }
    allocation->bytes = bytes;
    state_->ownedBytes += bytes;
    state_->peakOwnedBytes = std::max(state_->ownedBytes, state_->peakOwnedBytes);
    return allocation;
}

sycl::event DeviceContext::enqueue(std::span<detail::DeviceAllocation* const> allocations,
                                   const std::function<void(sycl::handler&)>& command)
{
    static_assert(std::is_nothrow_copy_constructible_v<sycl::event> &&
                  std::is_nothrow_copy_assignable_v<sycl::event>);
    const std::lock_guard lock(state_->mutex);
    state_->checkpoint();
    for (const auto* allocation : allocations) {
        if (!allocation || allocation->state != state_) {
            throw std::invalid_argument("GPU command received an empty or foreign buffer.");
        }
    }

    try {
        auto event = state_->queue.submit(command);
        // On this in-order queue the newest event covers all earlier uses.
        for (auto* allocation : allocations) {
            allocation->lastUse = event;
        }
        return event;
    } catch (...) {
        state_->submissionUncertain = true;
        const auto error = std::current_exception();
        state_->failure->record(error);
        throwDeviceFailure(error);
    }
}

void DeviceContext::wait(sycl::event event) const
{
    try {
        event.wait_and_throw();
    } catch (const sycl::exception&) {
        state_->failure->record(std::current_exception());
    }
    checkpoint();
}

void DeviceContext::checkpoint() const
{
    state_->checkpoint();
}

MemoryStats DeviceContext::memoryStats() const
{
    const std::lock_guard lock(state_->mutex);
    return state_->stats();
}

} // namespace arcmesh
