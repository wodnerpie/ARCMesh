#pragma once

// Per-call device/host time attribution for the dense GPU kernels (sweep,
// PatchMatch, fusion). The historical per-call `seconds` stat is the whole
// call's wall time from entry (after input validation) to the final
// read-back checkpoint: host packing and allocation, host<->device copies,
// kernel launches, pacing waits/yields and checkpointing all sit inside it,
// so calling it device time overstates the device share whenever the queue
// drains or the host is busy. This header adds the missing split without
// moving `seconds` or touching any computation:
//
//   deviceComputeSeconds  sum of kernel-event durations (profiling
//                         timestamps, command_start..command_end)
//   deviceUploadSeconds   sum of host->device copy-event durations
//   deviceDownloadSeconds sum of device->host copy-event durations
//   hostWaitSeconds       wall time the host spent blocked in wait() for
//                         copy and paced-kernel completions
//   pacedYieldSeconds     wall time in the pacer's deliberate post-batch
//                         sleep, while the device is idle by design
//
// The buckets measure different resources and overlap in wall time: while
// the host waits, the device computes. They are therefore not a partition
// of `seconds`. What does partition the window is
//   hostBusyRest = seconds - hostWaitSeconds - pacedYieldSeconds
// (packing, allocation, submission, checkpointing and submission gaps),
// and on the single in-order queue the device sums above are busy time, so
//   deviceCompute + uploads + downloads <= the queue's active span,
// with the remainder of the span spent waiting for the host to submit.
// A bucket is a lower bound whenever its measured count trails its event
// count (see KernelTimeStats::complete): profiling timestamps can be
// unavailable for an event, which degrades that event to unmeasured rather
// than failing the call. Telemetry is returned only on the success path,
// exactly like the pixel/voxel results; a cancelled or failed call throws
// as before and discards it.
//
// Pure host arithmetic with no SYCL dependency, so the accumulation and
// incomplete-timestamp behaviour are testable without a device. Durations
// are integer nanoseconds in the accumulator; doubles appear only in the
// snapshot copied into the existing stats structs.

#include <cstdint>
#include <limits>
#include <optional>

namespace arcmesh {

enum class TransferDirection { upload, download };

// Saturating addition for nanosecond accumulators (elapsed times cannot
// approach uint64 overflow in practice; saturation keeps the arithmetic
// total and noexcept).
[[nodiscard]] inline std::uint64_t addNanosecondsSaturating(std::uint64_t total,
                                                            std::uint64_t delta) noexcept
{
    return delta > std::numeric_limits<std::uint64_t>::max() - total
               ? std::numeric_limits<std::uint64_t>::max()
               : total + delta;
}

// Device duration from one event's profiling timestamps, or nothing when
// the reading is unavailable (`available == false` models the profiling
// query throwing) or the interval is empty/reversed. This mirrors
// LaunchPacer::measure: a zero-length reading is treated as unmeasured,
// never as a measured zero, and never as a negative duration.
[[nodiscard]] inline std::optional<std::uint64_t> measuredDurationNs(bool available,
                                                                     std::uint64_t start,
                                                                     std::uint64_t finish) noexcept
{
    if (!available || finish <= start) {
        return std::nullopt;
    }
    return finish - start;
}

// Snapshot of one dense call's attribution, appended to the existing stats
// structs (GpuSweepStats/GpuPatchMatchStats/GpuFusionStats) so every
// pre-existing field keeps its offset and meaning; `seconds` in particular
// is unchanged. Counts are the attempted vs successfully timestamped
// events per bucket: measured < events means the matching seconds field
// is a lower bound over the unmeasured events.
struct KernelTimeStats {
    double deviceComputeSeconds = 0.0;
    double deviceUploadSeconds = 0.0;
    double deviceDownloadSeconds = 0.0;
    double hostWaitSeconds = 0.0;
    double pacedYieldSeconds = 0.0;
    // Draft (instrumentation tranche, not built): decomposition counts for
    // the yield total. yieldSleeps counts pacer sleeps (one per drained
    // batch with a positive yield); mean sleep = pacedYieldSeconds /
    // yieldSleeps when yieldSleeps > 0. batchWaits/batchWaitMaxSeconds are
    // drain waits (whole-batch retirements in LaunchPacer::drain).
    std::uint64_t yieldSleeps = 0;
    double yieldSleepMaxSeconds = 0.0;
    std::uint64_t batchWaits = 0;
    double batchWaitMaxSeconds = 0.0;
    std::uint64_t computeEvents = 0;
    std::uint64_t computeMeasuredEvents = 0;
    std::uint64_t uploadEvents = 0;
    std::uint64_t uploadMeasuredEvents = 0;
    std::uint64_t downloadEvents = 0;
    std::uint64_t downloadMeasuredEvents = 0;

    [[nodiscard]] double deviceTransferSeconds() const noexcept
    {
        return deviceUploadSeconds + deviceDownloadSeconds;
    }
    // Total wall time the host was blocked (waiting on completions plus
    // pacing sleeps). Excludes host-busy work inside the `seconds` window.
    [[nodiscard]] double hostBlockedSeconds() const noexcept
    {
        return hostWaitSeconds + pacedYieldSeconds;
    }
    // True when every attempted event produced a usable duration. A bucket
    // with no events (e.g. an empty fusion voxel list) is vacuously
    // complete.
    [[nodiscard]] bool complete() const noexcept
    {
        return computeMeasuredEvents == computeEvents &&
               uploadMeasuredEvents == uploadEvents &&
               downloadMeasuredEvents == downloadEvents;
    }
};

// Per-call accumulator owned by the dense kernel entry point and fed by
// LaunchPacer (compute) and DeviceContext::waitRecorded (copies). Every
// operation is noexcept integer arithmetic: recording can never throw,
// allocate, or change pacing/cancellation/error behaviour. A null sink
// (the default for unmeasured LaunchPacer callers such as descriptor
// matching) skips recording and its clock reads entirely.
struct KernelTelemetry {
    void recordCompute(std::optional<std::uint64_t> durationNs) noexcept
    {
        ++computeEvents_;
        if (durationNs) {
            ++computeMeasuredEvents_;
            computeNs_ = addNanosecondsSaturating(computeNs_, *durationNs);
        }
    }

    void recordTransfer(TransferDirection direction,
                        std::optional<std::uint64_t> durationNs) noexcept
    {
        std::uint64_t& events = direction == TransferDirection::upload ? uploadEvents_
                                                                        : downloadEvents_;
        std::uint64_t& measured = direction == TransferDirection::upload
                                      ? uploadMeasuredEvents_
                                      : downloadMeasuredEvents_;
        std::uint64_t& totalNs = direction == TransferDirection::upload ? uploadNs_ : downloadNs_;
        ++events;
        if (durationNs) {
            ++measured;
            totalNs = addNanosecondsSaturating(totalNs, *durationNs);
        }
    }

    void addHostWaitNs(std::uint64_t elapsedNs) noexcept
    {
        hostWaitNs_ = addNanosecondsSaturating(hostWaitNs_, elapsedNs);
    }

    void addPacedYieldNs(std::uint64_t elapsedNs) noexcept
    {
        pacedYieldNs_ = addNanosecondsSaturating(pacedYieldNs_, elapsedNs);
        // Draft: one call site per pacer sleep (LaunchPacer::drain), so the
        // call count is the sleep count. Saturating-free plain increments:
        // wrap needs 2^64 sleeps, unreachable in any run.
        ++yieldSleeps_;
        if (elapsedNs > yieldSleepMaxNs_) { yieldSleepMaxNs_ = elapsedNs; }
    }

    // Draft: one call per whole-batch drain wait (LaunchPacer::drain).
    // Same noexcept/single-owner contract as the other add* methods.
    void addBatchWaitNs(std::uint64_t elapsedNs) noexcept
    {
        ++batchWaits_;
        if (elapsedNs > batchWaitMaxNs_) { batchWaitMaxNs_ = elapsedNs; }
    }

    [[nodiscard]] KernelTimeStats snapshot() const noexcept
    {
        constexpr double kNsToSeconds = 1e-9;
        KernelTimeStats stats;
        stats.deviceComputeSeconds = static_cast<double>(computeNs_) * kNsToSeconds;
        stats.deviceUploadSeconds = static_cast<double>(uploadNs_) * kNsToSeconds;
        stats.deviceDownloadSeconds = static_cast<double>(downloadNs_) * kNsToSeconds;
        stats.hostWaitSeconds = static_cast<double>(hostWaitNs_) * kNsToSeconds;
        stats.pacedYieldSeconds = static_cast<double>(pacedYieldNs_) * kNsToSeconds;
        stats.yieldSleeps = yieldSleeps_;
        stats.yieldSleepMaxSeconds = static_cast<double>(yieldSleepMaxNs_) * kNsToSeconds;
        stats.batchWaits = batchWaits_;
        stats.batchWaitMaxSeconds = static_cast<double>(batchWaitMaxNs_) * kNsToSeconds;
        stats.computeEvents = computeEvents_;
        stats.computeMeasuredEvents = computeMeasuredEvents_;
        stats.uploadEvents = uploadEvents_;
        stats.uploadMeasuredEvents = uploadMeasuredEvents_;
        stats.downloadEvents = downloadEvents_;
        stats.downloadMeasuredEvents = downloadMeasuredEvents_;
        return stats;
    }

private:
    std::uint64_t computeNs_ = 0;
    std::uint64_t uploadNs_ = 0;
    std::uint64_t downloadNs_ = 0;
    std::uint64_t hostWaitNs_ = 0;
    std::uint64_t pacedYieldNs_ = 0;
    std::uint64_t yieldSleeps_ = 0;
    std::uint64_t yieldSleepMaxNs_ = 0;
    std::uint64_t batchWaits_ = 0;
    std::uint64_t batchWaitMaxNs_ = 0;
    std::uint64_t computeEvents_ = 0;
    std::uint64_t computeMeasuredEvents_ = 0;
    std::uint64_t uploadEvents_ = 0;
    std::uint64_t uploadMeasuredEvents_ = 0;
    std::uint64_t downloadEvents_ = 0;
    std::uint64_t downloadMeasuredEvents_ = 0;
};

} // namespace arcmesh
