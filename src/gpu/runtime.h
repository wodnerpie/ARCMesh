#pragma once

#include "device_info.h"
#include "kernel_telemetry.h"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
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

// Long dispatches can delay other clients on the display GPU, depending on
// driver and hardware preemption. During an unpaced Debug PatchMatch run, a
// graphics command from another process waited 274 ms at the median and 2.1 s
// at the tail. Independent work is split into slices to limit that contention.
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
    // Host pause after the entire batch completes. The gap in this pass's
    // submissions gives competing graphics work an opportunity to run.
    std::chrono::microseconds yieldPerBatch{1500};
    // Opt-in (matching only): subtract the smallest profiled launch time (the
    // fixed per-launch cost) before sizing the next slice, so overhead-dominated
    // small slices still grow. Default off: W2 callers (PatchMatch/Sweep/fusion)
    // keep their established pacing behavior unchanged.
    bool subtractLaunchFloor = false;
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

namespace detail {

// Packed top-1/top-2 result row for one query descriptor: a single read-back buffer
// replaces three separate device->host copies per direction.
struct PackedMatchOut {
    std::int32_t index = -1;
    float best = -2.0f;
    float second = -2.0f;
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

    Buffer() noexcept = default;
    explicit Buffer(std::unique_ptr<detail::DeviceAllocation> allocation)
        : allocation_(std::move(allocation)) {}
    // Shared ownership lets DeviceContext retain a workspace allocation
    // while a kernel call holds its own Buffer reference to the same
    // storage; the device allocation is freed when the last reference
    // (kernel-local or retained) goes away, exactly as the previous
    // unique ownership freed it when the sole reference went away.
    explicit Buffer(std::shared_ptr<detail::DeviceAllocation> allocation)
        : allocation_(std::move(allocation)) {}

    std::shared_ptr<detail::DeviceAllocation> allocation_;
};

// Learned LaunchPacer slice sizes, carried across calls on one context so a
// repeated pass over the same item count does not restart calibration from
// the one-item floor (a handful of overhead-only launches per pass). Keyed by
// (caller tag, total items): the optimum depends on both the kernel pass and
// the image size, so a seed is never applied to a different shape. Pure host
// arithmetic, testable without a device.
struct SliceSeedStore {
    void record(std::uint32_t tag, std::size_t total, std::size_t slice)
    {
        if (slice == 0) {
            return;
        }
        const std::lock_guard lock(mutex);
        seeds[{tag, total}] = slice;
    }

    [[nodiscard]] std::optional<std::size_t> seed(std::uint32_t tag, std::size_t total) const
    {
        const std::lock_guard lock(mutex);
        const auto it = seeds.find({tag, total});
        return it == seeds.end() ? std::nullopt : std::optional<std::size_t>(it->second);
    }

    mutable std::mutex mutex;
    std::map<std::pair<std::uint32_t, std::size_t>, std::size_t> seeds;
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

    // Grow-only reusable device workspace for the sequential dense kernels.
    // `slot` identifies the buffer role for the lifetime of this context (each
    // kernel owns a private slot range with one element type per slot); a
    // buffer at least `count` elements is returned, allocating only when the
    // retained slot is absent or too small. Contents are never preserved:
    // every slot is fully rewritten by its kernel before it is read, exactly
    // as with a fresh allocation. Retaining the allocation removes the
    // per-call USM allocate/free pair (and the completion wait each free
    // performs) from the dense calls; the retained bytes stay charged to
    // ownedBytes, so the MemoryLimits budget still bounds total device
    // memory and allocateBytes still refuses beyond it. Callers must not
    // retain a returned Buffer across calls or use slots concurrently: the
    // dense stages run sequentially on this context's single in-order queue,
    // and retaining a stale reference past the next acquire of the same slot
    // would keep the old allocation charged while the new one is allocated.
    template<class T>
    [[nodiscard]] Buffer<T> workspace(std::uint64_t slot, std::size_t count)
    {
        if (count == 0) {
            throw std::invalid_argument("Cannot allocate a zero-length GPU buffer.");
        }
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw std::overflow_error("GPU buffer size in bytes would overflow.");
        }
        const std::size_t bytes = count * sizeof(T);
        const std::lock_guard lock(workspaceMutex_);
        const auto existing = workspaceSlots_.find(slot);
        if (existing != workspaceSlots_.end() && existing->second.bytes >= bytes) {
            return Buffer<T>(existing->second.allocation);
        }
        // Drop the retained reference before allocating the larger buffer so
        // the replaced allocation is freed first and the budget check never
        // transiently double-counts it. Any kernel-local reference from the
        // previous (completed) call is already gone by the contract above.
        if (existing != workspaceSlots_.end()) {
            workspaceSlots_.erase(existing);
        }
        std::shared_ptr<detail::DeviceAllocation> allocation = allocateBytes(bytes, alignof(T));
        workspaceSlots_[slot] = WorkspaceSlot{allocation, bytes};
        return Buffer<T>(std::move(allocation));
    }

    // Bytes currently retained for `slot` (0 when never acquired). Lets a
    // caller credit already-owned workspace against its own preflight budget
    // instead of charging the retained bytes twice.
    [[nodiscard]] std::size_t workspaceSlotBytes(std::uint64_t slot) const;

    // Total bytes currently retained in workspace slots (actual allocation
    // sizes). Leak audits compare ownedBytes against this: retained pool
    // bytes are owned-by-design, anything beyond them is a genuine leak.
    [[nodiscard]] std::size_t workspaceRetainedBytes() const
    {
        const std::lock_guard lock(workspaceMutex_);
        std::size_t total = 0;
        for (const auto& [slot, entry] : workspaceSlots_) {
            (void)slot;
            total += entry.allocation ? entry.allocation->bytes : 0;
        }
        return total;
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

    // --- Foreign-runtime interop seam (bounded T036 oneDNN lane) ------------
    // A copy of this context's single in-order queue handle (sycl::queue is a
    // cheap shared handle: the copy is the same underlying queue, not a new
    // one), exposed only so a bound oneDNN engine/stream can be constructed on
    // this context's device and queue. Never submit raw work on it: borrow
    // buffers through submitInterop so allocation accounting, sticky errors
    // and last-use events stay intact, and no device pointer is handed out
    // except inside a submitInterop callback.
    [[nodiscard]] sycl::queue interopQueue() const;

    // Runs `op` with the context's queue and the borrowed device pointers of
    // the named buffers, the interop counterpart of submit. `op(queue,
    // dependencies, pointers...)` must submit its work on that queue itself
    // (oneDNN's sycl_interop::execute takes the dependencies and returns the
    // event marking its work), must return that event, must not retain the
    // pointers, and must not call back into this context. `dependencies` must
    // be events of this context. The returned event is recorded as the last
    // use of every borrowed buffer, so buffer destruction keeps waiting on it.
    template<class Op, class... T>
    sycl::event submitInterop(Op&& op, std::span<const sycl::event> dependencies,
                              Buffer<T>&... buffers)
    {
        const std::array<detail::DeviceAllocation*, sizeof...(T)> allocations{
            buffers.allocation_.get()...
        };
        return enqueueInterop(allocations, dependencies,
            [&](sycl::queue& queue, std::span<const sycl::event> deps) {
                return std::invoke(op, queue, deps,
                                   static_cast<T*>(buffers.allocation_->address)...);
            });
    }

    // Grow-only reusable workspace for descriptor matching. Reusing device buffers
    // across calls removes the per-pair allocation storm (the old path allocated five
    // buffers and synchronized five times per direction, per pair).
    Buffer<float>& matchWorkspaceRows(std::size_t elements)
    {
        if (elements > matchWs_.rows.size()) {
            matchWs_.rows = allocate<float>(elements);
        }
        return matchWs_.rows;
    }
    Buffer<float>& matchWorkspaceCandidates(std::size_t elements)
    {
        if (elements > matchWs_.candidates.size()) {
            matchWs_.candidates = allocate<float>(elements);
        }
        return matchWs_.candidates;
    }
    Buffer<detail::PackedMatchOut>& matchWorkspaceOut(std::size_t count)
    {
        if (count > matchWs_.out.size()) {
            matchWs_.out = allocate<detail::PackedMatchOut>(count);
        }
        return matchWs_.out;
    }

    // Finish the work before checking cancellation. GPU failure takes priority.
    void wait(sycl::event event) const;
    // Device duration of an event from its profiling timestamps, or nothing
    // when the reading is unavailable/empty. Telemetry-only: a failed read
    // degrades to unmeasured instead of failing the caller.
    [[nodiscard]] std::optional<std::chrono::nanoseconds> eventDuration(
        const sycl::event& event) const;
    // wait() plus attribution into `telemetry`: wall time blocked in the
    // wait and the copy's device duration. Errors and cancellation from
    // wait() propagate exactly as wait(); on success the transfer is
    // recorded (unmeasured when no usable timestamps). Dense-kernel copies
    // only; unmeasured paths keep plain wait() and pay no clock reads.
    void waitRecorded(sycl::event event, KernelTelemetry& telemetry,
                      TransferDirection direction) const;
    // Cumulative dispatch-length statistics for every launch this context drove.
    [[nodiscard]] LaunchPacingStats pacingStats() const;
    void resetPacingStats() const;
    // Learned pacer slice for (tag, total), if a previous pass recorded one.
    [[nodiscard]] std::optional<std::size_t> sliceSeed(std::uint32_t tag,
                                                       std::size_t total) const
    {
        return sliceSeeds_.seed(tag, total);
    }
    void recordSliceSeed(std::uint32_t tag, std::size_t total, std::size_t slice)
    {
        sliceSeeds_.record(tag, total, slice);
    }
    void checkpoint() const;
    [[nodiscard]] MemoryStats memoryStats() const;

    // Opt-in dense-capture pacing for the descriptor matcher (align --dense-pacing):
    // tighter bursts (maximumSlices 8) and a longer positive drain (yieldPerBatch
    // 16 ms) at the same maxInflight 1 / 10 ms target / no floor subtraction, so a
    // dense multi-view align stays inside the strict desktop responsiveness gate.
    // Default off: the production constants apply and behavior is unchanged.
    void setDensePacing(bool enabled) noexcept { densePacing_ = enabled; }
    [[nodiscard]] bool densePacing() const noexcept { return densePacing_; }

private:
    struct MatchWorkspace {
        Buffer<float> rows;         // query matrix rows (count x dim)
        Buffer<float> candidates;   // candidate matrix rows
        Buffer<detail::PackedMatchOut> out; // packed results, both directions
    };
    MatchWorkspace matchWs_;

    struct WorkspaceSlot {
        std::shared_ptr<detail::DeviceAllocation> allocation;
        std::size_t bytes = 0; // requested bytes of the retained allocation
    };
    mutable std::mutex workspaceMutex_;
    std::map<std::uint64_t, WorkspaceSlot> workspaceSlots_;
    SliceSeedStore sliceSeeds_;

    std::unique_ptr<detail::DeviceAllocation> allocateBytes(std::size_t bytes,
                                                            std::size_t alignment);
    sycl::event enqueue(std::span<detail::DeviceAllocation* const> allocations,
                        const std::function<void(sycl::handler&)>& command);
    sycl::event enqueueInterop(std::span<detail::DeviceAllocation* const> allocations,
                               std::span<const sycl::event> dependencies,
                               const std::function<sycl::event(sycl::queue&,
                                                               std::span<const sycl::event>)>& op);
    friend class LaunchPacer;
    void recordLaunch(std::chrono::nanoseconds duration) const;

    std::shared_ptr<detail::GpuState> state_;
    bool densePacing_ = false;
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
    // `seedSlice` (0 = none, the historical start) begins the pass at a slice
    // size learned by an earlier pass over the same item count on this
    // device, clamped to the same floor/total bounds as a calibrated size.
    // It changes only launch partitioning, never the per-item arithmetic, and
    // the first batch still drains and recalibrates as before.
    explicit LaunchPacer(std::size_t totalItems, LaunchPacing pacing = {},
                         std::size_t seedSlice = 0);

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
    // than maxInflight launches queued. Once the batch is full, a positive
    // yieldPerBatch retires the whole batch in submission order and only then
    // sleeps; with no yield, the oldest launch alone is released. Either way the
    // released device times size the following slices.
    void complete(const DeviceContext& context, sycl::event event);
    // Release whatever is still queued; call once every slice is submitted.
    void drain(const DeviceContext& context);
    // Resize the next slice from the device time of `items` work items. Public so
    // the policy is testable without a device.
    void advance(std::chrono::nanoseconds duration, std::size_t items);
    // Attach a per-call telemetry sink (non-owning; it must outlive this
    // pacer). Null, the default, records nothing and reads no extra clocks,
    // which is what unmeasured callers (descriptor matching) keep. With a
    // sink, the device durations already measured for pacing, the wall time
    // blocked in complete()/drain() waits and the yield sleeps are also
    // accumulated; pacing decisions use the same measured values either way.
    void setTelemetry(KernelTelemetry* telemetry) noexcept { telemetry_ = telemetry; }

private:
    struct PendingSlice {
        sycl::event event;
        std::size_t items = 0;
    };

    std::chrono::nanoseconds measure(const sycl::event& event) const;
    // measure() without conflating "no usable timestamps" with a measured
    // zero, so a telemetry sink can count incomplete readings. Pacing sees
    // the same value as before via measure().
    std::optional<std::chrono::nanoseconds> measureDetailed(const sycl::event& event) const;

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
    bool subtractFloor_ = false;
    KernelTelemetry* telemetry_ = nullptr;
};

} // namespace arcmesh
