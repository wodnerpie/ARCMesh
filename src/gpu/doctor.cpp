#include "doctor.h"

#include <sycl/sycl.hpp>

#include <exception>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>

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

KernelProbe runKernel(const sycl::device& device)
{
    if (!device.has(sycl::aspect::queue_profiling) ||
        !device.has(sycl::aspect::usm_device_allocations)) {
        throw std::runtime_error("The selected A770 needs queue profiling and device USM.");
    }

    std::mutex errorMutex;
    std::exception_ptr asyncError;
    sycl::queue queue(
        device,
        [&](sycl::exception_list errors) {
            const std::lock_guard lock(errorMutex);
            if (!asyncError && errors.begin() != errors.end()) {
                asyncError = *errors.begin();
            }
        },
        sycl::property::queue::enable_profiling{});
    const auto checkAsyncError = [&] {
        const std::lock_guard lock(errorMutex);
        if (asyncError) {
            std::rethrow_exception(asyncError);
        }
    };

    const auto freeOnError = [&queue](int* pointer) noexcept {
        try {
            sycl::free(pointer, queue);
        } catch (const sycl::exception&) {
            // Preserve the original probe failure; the queue is destroyed next.
        }
    };
    std::unique_ptr<int, decltype(freeOnError)> value(sycl::malloc_device<int>(1, queue), freeOnError);
    if (!value) {
        throw std::runtime_error("Could not allocate device USM for the probe.");
    }

    constexpr int expected = 12345;
    int actual = 0;
    int* const address = value.get();
    // Finish each submission before starting the next so the allocation and
    // host destination outlive every use, including on an asynchronous error.
    auto kernel = queue.submit([=](sycl::handler& commands) {
        commands.single_task([=] { *address = expected; });
    });
    kernel.wait_and_throw();
    checkAsyncError();
    queue.memcpy(&actual, address, sizeof(actual)).wait_and_throw();
    checkAsyncError();

    const auto start = kernel.get_profiling_info<sycl::info::event_profiling::command_start>();
    const auto end = kernel.get_profiling_info<sycl::info::event_profiling::command_end>();
    if (end <= start) {
        throw std::runtime_error("The kernel did not return a positive profiling interval.");
    }
    sycl::free(value.release(), queue);
    return {expected, actual, end - start};
}

} // namespace

DoctorReport probeArcDevice()
{
    DoctorReport report;
    try {
        const auto devices = sycl::device::get_devices();
        for (const auto& device : devices) {
            report.devices.push_back(describe(device));
        }

        for (std::size_t index = 0; index < report.devices.size(); ++index) {
            if (!isTarget(report.devices[index])) {
                continue;
            }
            if (report.selectedDevice) {
                report.selectedDevice.reset();
                report.status = DoctorStatus::ambiguousTargetDevice;
                report.error = "Multiple Arc A770 16 GiB Level Zero devices match. "
                               "Narrow visibility with ONEAPI_DEVICE_SELECTOR.";
                return report;
            }
            report.selectedDevice = index;
        }

        if (!report.selectedDevice) {
            report.status = DoctorStatus::noTargetDevice;
            report.error = "No visible Arc A770 16 GiB matches the Level Zero and PCI requirements. "
                           "Check the Arc driver and ONEAPI_DEVICE_SELECTOR.";
            return report;
        }

        report.probe = runKernel(devices[*report.selectedDevice]);
        if (report.probe->actualValue != report.probe->expectedValue) {
            report.error = "The device-to-host copy did not return the expected value.";
            return report;
        }
        report.status = DoctorStatus::ok;
    } catch (const std::exception& error) {
        report.error = error.what();
    }
    return report;
}

} // namespace arcmesh
