// Host-only checks for the dense-kernel telemetry accumulator
// (src/gpu/kernel_telemetry.h). No device, no SYCL runtime: the profiling
// read is modelled as (available, start, finish) triples plus a throwing
// reader, matching how DeviceContext::eventDuration and
// LaunchPacer::measureDetailed degrade failed timestamp reads to
// "unmeasured" without propagating an error into pacing or the call.
#include "gpu/kernel_telemetry.h"

#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

using namespace arcmesh;

namespace {

int failures = 0;

void require(bool condition, const std::string& message)
{
    if (!condition) {
        ++failures;
        std::cerr << "FAIL: " << message << '\n';
    }
}

bool near(double actual, double expected)
{
    return std::fabs(actual - expected) < 1e-12;
}

void run(const std::string& name, const std::function<void()>& test)
{
    const int before = failures;
    try {
        test();
    } catch (const std::exception& error) {
        ++failures;
        std::cerr << "FAIL: " << name << " threw: " << error.what() << '\n';
    }
    std::cout << (failures == before ? "PASS " : "FAIL ") << name << '\n';
}

// Models one profiling read: throws when `readerFails`, otherwise returns
// the measured interval. The catch mirrors eventDuration/measureDetailed:
// a failed read becomes nullopt (unmeasured), never an escaping error.
std::optional<std::uint64_t> simulatedRead(bool readerFails, std::uint64_t start,
                                           std::uint64_t finish)
{
    try {
        if (readerFails) {
            throw std::runtime_error("simulated profiling failure");
        }
        return measuredDurationNs(true, start, finish);
    } catch (...) {
        return std::nullopt;
    }
}

void testMeasuredDuration()
{
    require(measuredDurationNs(true, 100, 250) == std::optional<std::uint64_t>{150},
            "normal interval must measure finish-start");
    require(measuredDurationNs(true, 0, 1) == std::optional<std::uint64_t>{1},
            "one-nanosecond interval must measure");
    require(!measuredDurationNs(true, 100, 100).has_value(),
            "empty interval (finish == start) must be unmeasured, as in LaunchPacer::measure");
    require(!measuredDurationNs(true, 250, 100).has_value(),
            "reversed interval must be unmeasured, never negative");
    require(!measuredDurationNs(false, 100, 250).has_value(),
            "unavailable reading must be unmeasured even with a valid interval");
    require(!measuredDurationNs(false, 100, 100).has_value(),
            "unavailable empty reading must be unmeasured");
    const std::uint64_t top = std::numeric_limits<std::uint64_t>::max();
    require(measuredDurationNs(true, top - 10, top) == std::optional<std::uint64_t>{10},
            "interval at the top of the uint64 range must measure");
}

void testSaturatingAdd()
{
    const std::uint64_t top = std::numeric_limits<std::uint64_t>::max();
    require(addNanosecondsSaturating(5, 7) == 12, "ordinary addition must add");
    require(addNanosecondsSaturating(top, 0) == top, "adding zero at the top must stay");
    require(addNanosecondsSaturating(top, 1) == top, "overflow must saturate, not wrap");
    require(addNanosecondsSaturating(top - 3, 10) == top, "overflow must saturate exactly");
}

void testRecordingAndSnapshot()
{
    KernelTelemetry telemetry;
    const auto empty = telemetry.snapshot();
    require(empty.deviceComputeSeconds == 0.0 && empty.deviceTransferSeconds() == 0.0 &&
                empty.hostBlockedSeconds() == 0.0,
            "fresh telemetry must snapshot to zero");
    require(empty.complete(), "no events attempted must be vacuously complete");
    require(empty.computeEvents == 0 && empty.uploadEvents == 0 && empty.downloadEvents == 0,
            "fresh telemetry must have no events");

    telemetry.recordCompute(std::optional<std::uint64_t>{2'000'000});
    telemetry.recordCompute(std::optional<std::uint64_t>{3'000'000});
    telemetry.recordTransfer(TransferDirection::upload, std::optional<std::uint64_t>{500'000});
    telemetry.recordTransfer(TransferDirection::download, std::optional<std::uint64_t>{250'000});
    telemetry.addHostWaitNs(4'000'000);
    telemetry.addPacedYieldNs(1'500'000);

    const auto stats = telemetry.snapshot();
    require(near(stats.deviceComputeSeconds, 0.005), "compute sum must convert ns to seconds");
    require(near(stats.deviceUploadSeconds, 0.0005), "upload sum must convert ns to seconds");
    require(near(stats.deviceDownloadSeconds, 0.00025),
            "download sum must convert ns to seconds");
    require(near(stats.deviceTransferSeconds(), 0.00075), "transfer total must sum both ways");
    require(near(stats.hostWaitSeconds, 0.004), "host wait must accumulate");
    require(near(stats.pacedYieldSeconds, 0.0015), "paced yield must accumulate");
    require(near(stats.hostBlockedSeconds(), 0.0055), "host blocked must sum wait plus yield");
    require(stats.computeEvents == 2 && stats.computeMeasuredEvents == 2,
            "compute counts must record both events measured");
    require(stats.uploadEvents == 1 && stats.uploadMeasuredEvents == 1,
            "upload counts must record the measured event");
    require(stats.downloadEvents == 1 && stats.downloadMeasuredEvents == 1,
            "download counts must record the measured event");
    require(stats.complete(), "all events measured must be complete");
}

void testIncompleteReadings()
{
    KernelTelemetry telemetry;
    telemetry.recordCompute(simulatedRead(true, 100, 200));
    require(telemetry.snapshot().computeEvents == 1, "failed read must still count attempted");
    require(telemetry.snapshot().computeMeasuredEvents == 0,
            "failed read must count as unmeasured");
    require(telemetry.snapshot().deviceComputeSeconds == 0.0,
            "failed read must add no device time");
    require(!telemetry.snapshot().complete(), "an unmeasured event must break completeness");

    telemetry.recordCompute(simulatedRead(false, 100, 100));
    telemetry.recordTransfer(TransferDirection::upload, simulatedRead(false, 500, 400));
    telemetry.recordTransfer(TransferDirection::download, std::nullopt);
    telemetry.recordCompute(std::optional<std::uint64_t>{1'000'000});

    const auto stats = telemetry.snapshot();
    require(stats.computeEvents == 3 && stats.computeMeasuredEvents == 1,
            "mixed readings must keep per-bucket attempted/measured counts");
    require(stats.uploadEvents == 1 && stats.uploadMeasuredEvents == 0,
            "reversed upload timestamps must be unmeasured");
    require(stats.downloadEvents == 1 && stats.downloadMeasuredEvents == 0,
            "missing download timestamps must be unmeasured");
    require(near(stats.deviceComputeSeconds, 0.001),
            "only the measured compute reading may contribute time");
    require(!stats.complete(), "any unmeasured bucket must break completeness");

    // Recording must be noexcept: telemetry can never fail a completed call.
    static_assert(noexcept(telemetry.recordCompute(std::nullopt)),
                  "recordCompute must be noexcept");
    static_assert(noexcept(telemetry.recordTransfer(TransferDirection::upload, std::nullopt)),
                  "recordTransfer must be noexcept");
    static_assert(noexcept(telemetry.addHostWaitNs(1)), "addHostWaitNs must be noexcept");
    static_assert(noexcept(telemetry.addPacedYieldNs(1)), "addPacedYieldNs must be noexcept");
    static_assert(noexcept(telemetry.snapshot()), "snapshot must be noexcept");
}

void testSaturationThroughAccumulator()
{
    KernelTelemetry telemetry;
    const std::uint64_t top = std::numeric_limits<std::uint64_t>::max();
    telemetry.recordCompute(std::optional<std::uint64_t>{top});
    telemetry.recordCompute(std::optional<std::uint64_t>{top});
    const auto stats = telemetry.snapshot();
    require(stats.computeEvents == 2 && stats.computeMeasuredEvents == 2,
            "saturated readings must still count");
    require(std::isfinite(stats.deviceComputeSeconds) && stats.deviceComputeSeconds > 1e10,
            "saturated sum must stay finite and large-positive, never wrap to small");
}

} // namespace

int main()
{
    run("measured duration from timestamps", testMeasuredDuration);
    run("saturating nanosecond addition", testSaturatingAdd);
    run("recording and snapshot", testRecordingAndSnapshot);
    run("incomplete timestamps and error degradation", testIncompleteReadings);
    run("accumulator saturation", testSaturationThroughAccumulator);
    if (failures != 0) {
        std::cerr << failures << " kernel telemetry check(s) failed.\n";
        return 1;
    }
    std::cout << "All kernel telemetry host tests passed.\n";
    return 0;
}
