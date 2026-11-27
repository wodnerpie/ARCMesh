#pragma once

#include "device_info.h"

#include <sycl/sycl.hpp>

#include <array>
#include <cstddef>
#include <functional>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <stop_token>
#include <type_traits>
#include <utility>
#include <vector>

namespace arcmesh {

struct SelectedDevice {
    sycl::device device;
    std::size_t index;
};

struct DeviceDiscovery {
    std::vector<DeviceInfo> devices;
    std::optional<SelectedDevice> selected;
    bool ambiguous = false;
};

DeviceDiscovery discoverArcDevices();

enum class GpuErrorCode {
    outOfBudget,
    allocationFailed,
    cancelled,
    deviceFailed,
};

class GpuError : public std::runtime_error {
public:
    GpuError(GpuErrorCode code, const std::string& message)
        : std::runtime_error(message), code_(code) {}

    [[nodiscard]] GpuErrorCode code() const noexcept { return code_; }

private:
    GpuErrorCode code_;
};

struct MemoryLimits {
    std::uint64_t ownedBytes = 21ULL << 29; // 10.5 GiB
    std::uint64_t wddmMarginBytes = 3ULL << 29; // 1.5 GiB
};

namespace detail {

struct GpuState;

struct DeviceAllocation {
    explicit DeviceAllocation(std::shared_ptr<GpuState> owner) : state(std::move(owner)) {}
    ~DeviceAllocation() noexcept;
    DeviceAllocation(const DeviceAllocation&) = delete;
    DeviceAllocation& operator=(const DeviceAllocation&) = delete;

    std::shared_ptr<GpuState> state;
    void* address = nullptr;
    std::size_t bytes = 0;
    std::optional<sycl::event> lastUse;
};

} // namespace detail

class DeviceContext;

template<class T>
class Buffer {
    static_assert(std::is_trivially_copyable_v<T> && !std::is_const_v<T> &&
                  !std::is_volatile_v<T>);

public:
    Buffer(Buffer&&) noexcept = default;
    Buffer& operator=(Buffer&&) noexcept = default;

    [[nodiscard]] std::size_t size() const noexcept
    {
        return allocation_ ? allocation_->bytes / sizeof(T) : 0;
    }

private:
    friend class DeviceContext;

    explicit Buffer(std::unique_ptr<detail::DeviceAllocation> allocation)
        : allocation_(std::move(allocation)) {}

    std::unique_ptr<detail::DeviceAllocation> allocation_;
};

class DeviceContext {
public:
    explicit DeviceContext(const sycl::device& device, MemoryLimits limits = {},
                           std::stop_token stop = {});
    DeviceContext(const DeviceContext&) = delete;
    DeviceContext& operator=(const DeviceContext&) = delete;

    template<class T>
    [[nodiscard]] Buffer<T> allocate(std::size_t count)
    {
        if (count == 0) {
            throw std::invalid_argument("Cannot allocate a zero-length GPU buffer.");
        }
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw std::overflow_error("GPU buffer size in bytes would overflow.");
        }
        return Buffer<T>(allocateBytes(count * sizeof(T), alignof(T)));
    }

    // Declare every device buffer touched by the command. The callback builds
    // one command group and must not call back into this context. Do not retain
    // its device pointers on the host. Keep borrowed host memory alive until
    // completion and synchronize buffer moves/destruction with submit calls.
    template<class Command, class... T>
    sycl::event submit(Command&& command, Buffer<T>&... buffers)
    {
        const std::array<detail::DeviceAllocation*, sizeof...(T)> allocations{
            buffers.allocation_.get()...
        };
        return enqueue(allocations, [&](sycl::handler& handler) {
            std::invoke(command, handler, static_cast<T*>(buffers.allocation_->address)...);
        });
    }

    // Finish the work before checking cancellation. GPU failure takes priority.
    void wait(sycl::event event) const;
    void checkpoint() const;
    [[nodiscard]] MemoryStats memoryStats() const;

private:
    std::unique_ptr<detail::DeviceAllocation> allocateBytes(std::size_t bytes,
                                                            std::size_t alignment);
    sycl::event enqueue(std::span<detail::DeviceAllocation* const> allocations,
                        const std::function<void(sycl::handler&)>& command);

    std::shared_ptr<detail::GpuState> state_;
};

} // namespace arcmesh
