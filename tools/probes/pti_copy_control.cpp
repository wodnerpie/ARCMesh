// Bounded positive control for the PTI View copy tracer (T036 hidden-copy
// evidence). Strict A770 Level Zero context; exactly one known 1 MiB H2D, one
// 1 MiB D2D and one 1 MiB D2H through a SYCL queue; the tracer (pti_trace.h,
// reused here) must report exactly those counts/bytes in the known phases.
// Compile-only until the parent grants the A770 lease. No driver-internal
// migration is claimed from these records.
//
// Build (single file, no project build):
//   icx-cl /TP /EHsc /O2 -fsycl -I<probes dir> pti_copy_control.cpp pti_view.lib

#include "pti_trace.h"

#include <sycl/sycl.hpp>

#include <cstdint>
#include <cstring>
#include <iostream>

namespace {

constexpr std::size_t kKnownBytes = 1u << 20; // exactly 1 MiB per control copy

// Strict A770-on-Level-Zero selection, same rule as arcmesh::discoverArcDevices.
sycl::device selectStrictA770()
{
    for (const auto& device : sycl::device::get_devices()) {
        if (!device.is_gpu() || device.get_backend() != sycl::backend::ext_oneapi_level_zero) {
            continue;
        }
        if (device.get_info<sycl::info::device::vendor_id>() != 0x8086) {
            continue;
        }
        if (device.has(sycl::aspect::ext_intel_device_id) &&
            device.get_info<sycl::ext::intel::info::device::device_id>() != 0x56a0) {
            continue;
        }
        return device;
    }
    throw std::runtime_error("No strict 8086:56a0 Level Zero GPU visible.");
}

} // namespace

int main()
{
    // Unbuffered stdout so redirected capture (monitor workload.log) keeps every line.
    std::cout << std::unitbuf;
    try {
        const sycl::device device = selectStrictA770();
        std::cout << "device=" << device.get_info<sycl::info::device::name>() << '\n';

        arcmesh::probe::PtiCopyTracer tracer;
        if (!tracer.enabled()) {
            std::cerr << "PTI View mem-copy could not be enabled\n";
            return 1;
        }

        sycl::queue queue(device, sycl::property::queue::in_order{});
        auto* host = sycl::malloc_host<float>(kKnownBytes / sizeof(float), queue);
        auto* devA = sycl::malloc_device<float>(kKnownBytes / sizeof(float), queue);
        auto* devB = sycl::malloc_device<float>(kKnownBytes / sizeof(float), queue);
        std::memset(host, 0xAB, kKnownBytes);

        tracer.beginPhase("known-upload", false);
        queue.memcpy(devA, host, kKnownBytes); // known H2D
        queue.wait_and_throw();
        tracer.flush(); // deliver the H2D record into known-upload before the next phase

        tracer.beginPhase("known-d2d", true); // device-internal only expected here
        queue.memcpy(devB, devA, kKnownBytes); // known D2D
        queue.wait_and_throw();
        tracer.flush(); // deliver the D2D record into known-d2d before the next phase

        tracer.beginPhase("known-readback", false);
        queue.memcpy(host, devB, kKnownBytes); // known D2H
        queue.wait_and_throw();
        tracer.flush();
        tracer.print("pti_control");

        const auto total = tracer.total();
        std::cout << "total: h2d=" << total.h2dRecords << "/" << total.h2dBytes << "B"
                  << " d2h=" << total.d2hRecords << "/" << total.d2hBytes << "B"
                  << " d2d=" << total.d2dRecords << "/" << total.d2dBytes << "B"
                  << " failures=" << total.failures << '\n';
        // Positive validation with exact counts: one H2D, one D2D, one D2H, each
        // exactly 1 MiB, and no evidence failures anywhere.
        if (total.h2dRecords != 1 || total.h2dBytes != kKnownBytes ||
            total.d2dRecords != 1 || total.d2dBytes != kKnownBytes ||
            total.d2hRecords != 1 || total.d2hBytes != kKnownBytes ||
            total.failures != 0) {
            std::cerr << "PTI copy control FAILED validation (exact counts/bytes/failures)\n";
            sycl::free(host, queue);
            sycl::free(devA, queue);
            sycl::free(devB, queue);
            return 1;
        }
        sycl::free(host, queue);
        sycl::free(devA, queue);
        sycl::free(devB, queue);
        std::cout << "PTI COPY CONTROL PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
    }
    return 1;
}
