#define NOMINMAX
#include "runtime.h"

#include <dxgi1_4.h>
#include <wrl/client.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <thread>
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

// Wall nanoseconds since `start`, clamped at zero. Only called on the
// measured (telemetry sink attached / waitRecorded) paths.
std::uint64_t elapsedNanoseconds(std::chrono::steady_clock::time_point start) noexcept
{
    const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - start);
    return elapsed.count() > 0 ? static_cast<std::uint64_t>(elapsed.count()) : 0;
}

std::optional<std::uint64_t> toNanoseconds(
    const std::optional<std::chrono::nanoseconds>& duration) noexcept
{
    if (!duration || duration->count() <= 0) {
        return std::nullopt;
    }
    return static_cast<std::uint64_t>(duration->count());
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
          // The A770 also drives the display. A low-priority command queue lets
          // the driver schedule the desktop's own submissions ahead of ours
          // instead of interleaving them at equal priority.
          queue(device, [errors = failure](sycl::exception_list pending) {
              for (const auto& error : pending) {
                  errors->record(error);
              }
          }, {sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{},
              sycl::ext::oneapi::property::queue::priority_low{}})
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
    mutable std::mutex pacingMutex;
    LaunchPacingStats pacing;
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

sycl::queue DeviceContext::interopQueue() const
{
    return state_->queue;
}

sycl::event DeviceContext::enqueueInterop(std::span<detail::DeviceAllocation* const> allocations,
                                          std::span<const sycl::event> dependencies,
                                          const std::function<sycl::event(sycl::queue&,
                                                                          std::span<const sycl::event>)>& op)
{
    const std::lock_guard lock(state_->mutex);
    state_->checkpoint();
    for (const auto* allocation : allocations) {
        if (!allocation || allocation->state != state_) {
            throw std::invalid_argument("GPU interop command received an empty or foreign buffer.");
        }
    }

    try {
        // The op submits on this in-order queue itself and returns the event
        // marking its work; `dependencies` are forwarded to it (oneDNN attaches
        // them explicitly), and queue order covers them regardless.
        auto event = op(state_->queue, dependencies);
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

std::optional<std::chrono::nanoseconds> DeviceContext::eventDuration(
    const sycl::event& event) const
{
    try {
        const auto start = event.get_profiling_info<sycl::info::event_profiling::command_start>();
        const auto finish = event.get_profiling_info<sycl::info::event_profiling::command_end>();
        const auto duration = measuredDurationNs(
            true, static_cast<std::uint64_t>(start), static_cast<std::uint64_t>(finish));
        if (!duration) {
            return std::nullopt;
        }
        return std::chrono::nanoseconds(static_cast<std::chrono::nanoseconds::rep>(*duration));
    } catch (const sycl::exception&) {
        // Profiling is unavailable for this event; report it unmeasured
        // rather than failing work that already completed successfully.
        return std::nullopt;
    }
}

void DeviceContext::waitRecorded(sycl::event event, KernelTelemetry& telemetry,
                                 TransferDirection direction) const
{
    const auto waitStart = std::chrono::steady_clock::now();
    wait(event);
    telemetry.addHostWaitNs(elapsedNanoseconds(waitStart));
    telemetry.recordTransfer(direction, toNanoseconds(eventDuration(event)));
}

void DeviceContext::checkpoint() const
{
    state_->checkpoint();
}

void DeviceContext::recordLaunch(std::chrono::nanoseconds duration) const
{
    const std::lock_guard lock(state_->pacingMutex);
    ++state_->pacing.launches;
    state_->pacing.deviceTime += duration;
    state_->pacing.longestLaunch = std::max(state_->pacing.longestLaunch, duration);
    if (duration.count() > 0 &&
        (state_->pacing.launchFloor.count() == 0 || duration < state_->pacing.launchFloor)) {
        state_->pacing.launchFloor = duration;
    }
}

LaunchPacingStats DeviceContext::pacingStats() const
{
    const std::lock_guard lock(state_->pacingMutex);
    return state_->pacing;
}

void DeviceContext::resetPacingStats() const
{
    const std::lock_guard lock(state_->pacingMutex);
    state_->pacing = LaunchPacingStats{};
}

std::size_t DeviceContext::workspaceSlotBytes(std::uint64_t slot) const
{
    const std::lock_guard lock(workspaceMutex_);
    const auto it = workspaceSlots_.find(slot);
    return it == workspaceSlots_.end() ? 0 : it->second.bytes;
}

LaunchPacer::LaunchPacer(std::size_t totalItems, LaunchPacing pacing, std::size_t seedSlice)
    : total_(totalItems), batch_(std::max<std::size_t>(1, pacing.maxInflight)),
      yield_(pacing.yieldPerBatch), target_(pacing.target),
      subtractFloor_(pacing.subtractLaunchFloor)
{
    const std::size_t wantedSlices = std::max<std::size_t>(1, pacing.maximumSlices);
    const std::size_t sliceFloor = std::max<std::size_t>(1, pacing.minimumSlice);
    floorSlice_ = std::min(total_, std::max(sliceFloor, total_ / wantedSlices));
    floorSlice_ = std::max<std::size_t>(floorSlice_, 1);
    // Start at the floor so the first launch cannot stall the display, then grow
    // towards the target from the measured duration. A learned seed replaces
    // the floor start (still clamped to the floor/total bounds): it was sized
    // by measured device time for this same pass shape moments earlier, and
    // the first batch still drains fully and recalibrates before the pass
    // trusts it further.
    slice_ = total_ == 0 ? 0 : floorSlice_;
    if (seedSlice > 0 && total_ > 0) {
        slice_ = std::clamp(seedSlice, floorSlice_, std::max<std::size_t>(floorSlice_, total_));
    }
    pending_.reserve(batch_);
}

std::optional<LaunchSlice> LaunchPacer::next() noexcept
{
    if (cursor_ >= total_) {
        return std::nullopt;
    }
    // Retire the range here: the caller can only ever submit each item once, so
    // the pass terminates no matter how the batch is drained.
    const std::size_t count = std::min(total_ - cursor_, std::max<std::size_t>(slice_, 1));
    const LaunchSlice slice{cursor_, count};
    cursor_ += count;
    lastItems_ = count;
    ++slices_;
    return slice;
}

std::optional<std::chrono::nanoseconds> LaunchPacer::measureDetailed(
    const sycl::event& event) const
{
    try {
        const auto start = event.get_profiling_info<sycl::info::event_profiling::command_start>();
        const auto finish = event.get_profiling_info<sycl::info::event_profiling::command_end>();
        const auto duration = measuredDurationNs(
            true, static_cast<std::uint64_t>(start), static_cast<std::uint64_t>(finish));
        if (!duration) {
            return std::nullopt;
        }
        return std::chrono::nanoseconds(static_cast<std::chrono::nanoseconds::rep>(*duration));
    } catch (const sycl::exception&) {
        // Profiling is unavailable for this launch; keep the current slice size.
        return std::nullopt;
    }
}

std::chrono::nanoseconds LaunchPacer::measure(const sycl::event& event) const
{
    return measureDetailed(event).value_or(std::chrono::nanoseconds{0});
}

// Device time with the fixed per-launch cost removed: when a launch is
// overhead-dominated (small matching slices), the variable part is what should
// drive slice growth, otherwise the pacer mistakes the floor for real work and
// never grows past it.
std::chrono::nanoseconds variablePart(std::chrono::nanoseconds duration,
                                       std::chrono::nanoseconds floor)
{
    if (floor.count() > 0 && duration > floor) {
        return duration - floor;
    }
    return duration;
}

void LaunchPacer::complete(const DeviceContext& context, sycl::event event)
{
    pending_.push_back(PendingSlice{std::move(event), lastItems_});
    if (pending_.size() < batch_) {
        return;
    }
    if (calibrated_ && yield_.count() <= 0) {
        // With no yield, wait only for the oldest slice so the remaining
        // queued work can overlap the next submission.
        const PendingSlice oldest = std::move(pending_.front());
        pending_.erase(pending_.begin());
        const auto measuredDetailed = measureDetailed(oldest.event);
        const auto measured = measuredDetailed.value_or(std::chrono::nanoseconds{0});
        const auto waitStart =
            telemetry_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        context.wait(oldest.event);
        if (telemetry_) {
            telemetry_->addHostWaitNs(elapsedNanoseconds(waitStart));
            telemetry_->recordCompute(toNanoseconds(measuredDetailed));
        }
        context.recordLaunch(measured);
        if (measured.count() > 0) {
            advance(subtractFloor_ ? variablePart(measured, context.pacingStats().launchFloor)
                                   : measured,
                    oldest.items);
        }
        return;
    }
    // Calibrate the first batch; with a yield, always wait for the whole batch
    // so the pause gives other work a chance to run.
    drain(context);
}

void LaunchPacer::drain(const DeviceContext& context)
{
    if (pending_.empty()) {
        return;
    }
    const auto waitStart =
        telemetry_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    context.wait(pending_.back().event);
    if (telemetry_) {
        // Draft: one elapsed reading feeds both the existing host-wait sum
        // and the new batch-wait count/max. No extra clock read, no
        // control-flow change; sink-null path unchanged.
        const auto waitedNs = elapsedNanoseconds(waitStart);
        telemetry_->addHostWaitNs(waitedNs);
        telemetry_->addBatchWaitNs(waitedNs);
    }
    const auto floor = context.pacingStats().launchFloor;
    std::chrono::nanoseconds total{0};
    std::size_t items = 0;
    std::size_t measured = 0;
    for (const auto& slice : pending_) {
        const auto durationDetailed = measureDetailed(slice.event);
        const auto duration = durationDetailed.value_or(std::chrono::nanoseconds{0});
        context.recordLaunch(duration);
        if (telemetry_) {
            telemetry_->recordCompute(toNanoseconds(durationDetailed));
        }
        if (duration.count() > 0) {
            total += subtractFloor_ ? variablePart(duration, floor) : duration;
            items += slice.items;
            ++measured;
        }
    }
    const std::size_t count = pending_.size();
    pending_.clear();
    if (measured == count && items > 0) {
        advance(total, items);
    }
    calibrated_ = true;
    if (yield_.count() > 0) {
        const auto yieldStart = telemetry_ ? std::chrono::steady_clock::now()
                                           : std::chrono::steady_clock::time_point{};
        std::this_thread::sleep_for(yield_);
        if (telemetry_) {
            telemetry_->addPacedYieldNs(elapsedNanoseconds(yieldStart));
        }
    }
}

void LaunchPacer::advance(std::chrono::nanoseconds duration, std::size_t items)
{
    if (items == 0) {
        return;
    }
    // Sized from the measured device time of the slice itself: with a batch of
    // launches in flight the profiling timestamps report kernel time, so there is
    // no fixed round trip to subtract. Moving at most 4x per step keeps one noisy
    // measurement from collapsing or exploding the slice.
    const double measured = std::max(1.0, static_cast<double>(duration.count()));
    const double targetNanoseconds =
        static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(target_).count());
    const double ratio = std::clamp(targetNanoseconds / measured, 0.25, 4.0);
    const auto scaled = static_cast<double>(items) * ratio;
    const auto next = static_cast<std::size_t>(std::llround(scaled));
    slice_ = std::clamp<std::size_t>(next, floorSlice_, std::max<std::size_t>(floorSlice_, total_));
}

MemoryStats DeviceContext::memoryStats() const
{
    const std::lock_guard lock(state_->mutex);
    return state_->stats();
}

} // namespace arcmesh
