#pragma once

#include "device_info.h"

#include <sycl/sycl.hpp>

#include <array>
#include <chrono>
#include <cstddef>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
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

// WDDM schedules between commands, never inside one, so a single multi-second
// dispatch stalls every other GPU client on the machine. Measured here: while an
// unpaced Debug PatchMatch ran, a trivial 256x256 clear issued by another process
// waited 274 ms at the median and 2.1 s at the tail, which is what made the
// desktop unusable. Independent work is therefore split into slices and each
// batch of slices is drained before the next is submitted.
//
// A drained launch also costs this driver ~5 ms of fixed time whatever its size,
// so slices are submitted `maxInflight` at a time and sized from the profiling
// timestamps of the batch, which report device time rather than host round trip.
struct LaunchPacing {
    // 20 ms keeps a dispatch inside a couple of display frames, which is what the
    // desktop needs; the slice budget bounds the launch count when a build is slow
    // enough that even one row of pixels exceeds the target.
    std::chrono::microseconds target{20000};
    std::size_t minimumSlice = 1;
    std::size_t maximumSlices = 8192;
    // Slices submitted before the queue is drained. Waiting after every launch
    // costs the driver round trip (measured 5 ms) per slice, which both wastes
    // time and hides the real work time; a small batch amortises it. Two, not
    // four: what the desktop waits for is not one dispatch but the whole queue
    // in front of its next packet, and a full suite in a Debug build still showed
    // 77 to 120 ms frame gaps with four slices queued. Two slices bound that
    // queue to roughly 40 ms at the 20 ms target.
    std::size_t maxInflight = 2;
    // Idle time inserted after each drained batch. WDDM on this machine does not
    // give the desktop and other applications enough of the device while a
    // background process keeps submitting, so the pass deliberately leaves the
    // GPU idle for a moment instead of running it flat out. 1.5 ms against a
    // 40 ms batch costs under 4% of throughput and buys the compositor a
    // scheduling slot it reliably gets.
    std::chrono::microseconds yieldPerBatch{1500};
};

struct LaunchPacingStats {
    std::size_t launches = 0;
    std::chrono::nanoseconds longestLaunch{0};
    std::chrono::nanoseconds deviceTime{0};
    // Smallest launch time seen on this device: the fixed submit/complete cost.
    std::chrono::nanoseconds launchFloor{0};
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
    // Cumulative dispatch-length statistics for every launch this context drove.
    [[nodiscard]] LaunchPacingStats pacingStats() const;
    void resetPacingStats() const;
    void checkpoint() const;
    [[nodiscard]] MemoryStats memoryStats() const;

private:
    std::unique_ptr<detail::DeviceAllocation> allocateBytes(std::size_t bytes,
                                                            std::size_t alignment);
    sycl::event enqueue(std::span<detail::DeviceAllocation* const> allocations,
                        const std::function<void(sycl::handler&)>& command);
    friend class LaunchPacer;
    void recordLaunch(std::chrono::nanoseconds duration) const;

    std::shared_ptr<detail::GpuState> state_;
};

// A contiguous range of independent work items handed out by LaunchPacer.
struct LaunchSlice {
    std::size_t first = 0;
    std::size_t count = 0;
};

// Hands out disjoint slices of independent work items and adapts the slice size
// from the measured device time, so every dispatch stays near the pacing target.
// Slices are retired when they are handed out, which is what makes the pass
// terminate: the caller cannot submit the same slice twice.
//
//   LaunchPacer pacer(height, options.pacing);
//   while (const auto slice = pacer.next()) {
//       pacer.complete(context, context.submit(command, slice->first, slice->count));
//   }
//   pacer.drain(context);
class LaunchPacer {
public:
    explicit LaunchPacer(std::size_t totalItems, LaunchPacing pacing = {});

    // Next disjoint slice, or nullopt once every item has been handed out.
    [[nodiscard]] std::optional<LaunchSlice> next() noexcept;
    [[nodiscard]] bool finished() const noexcept { return cursor_ >= total_; }
    [[nodiscard]] std::size_t slices() const noexcept { return slices_; }
    [[nodiscard]] std::size_t sliceSize() const noexcept { return slice_; }
    // Start a new pass over the same kind of work, keeping the learned slice size.
    void reset() noexcept
    {
        cursor_ = 0;
        calibrated_ = false;
    }

    // Takes the event of the slice just handed out, so the pass never leaves more
    // than maxInflight launches queued: the oldest is released once the batch is
    // full, and its device time sizes the following slices.
    void complete(const DeviceContext& context, sycl::event event);
    // Release whatever is still queued; call once every slice is submitted.
    void drain(const DeviceContext& context);
    // Resize the next slice from the device time of `items` work items. Public so
    // the policy is testable without a device.
    void advance(std::chrono::nanoseconds duration, std::size_t items);

private:
    struct PendingSlice {
        sycl::event event;
        std::size_t items = 0;
    };

    std::chrono::nanoseconds measure(const sycl::event& event) const;

    std::size_t total_;
    std::size_t cursor_ = 0;
    std::size_t slice_;
    std::size_t floorSlice_;
    std::size_t slices_ = 0;
    std::size_t batch_ = 1;
    std::size_t lastItems_ = 0;
    std::chrono::microseconds yield_{0};
    bool calibrated_ = false;
    std::vector<PendingSlice> pending_;
    std::chrono::microseconds target_;
};

} // namespace arcmesh
