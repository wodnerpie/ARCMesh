#include "doctor.h"
#include "runtime.h"

namespace arcmesh {
namespace {

KernelProbe runKernel(DeviceContext& context)
{
    constexpr int expected = 12345;
    int actual = 0;
    auto value = context.allocate<int>(1);
    auto kernel = context.submit([](sycl::handler& commands, int* address) {
        commands.single_task([=] { *address = expected; });
    }, value);
    auto readback = context.submit([&](sycl::handler& commands, const int* address) {
        commands.memcpy(&actual, address, sizeof(actual));
    }, value);
    context.wait(readback);

    const auto start = kernel.get_profiling_info<sycl::info::event_profiling::command_start>();
    const auto end = kernel.get_profiling_info<sycl::info::event_profiling::command_end>();
    if (end <= start) {
        throw std::runtime_error("The kernel did not return a positive profiling interval.");
    }
    return {expected, actual, end - start};
}

} // namespace

DoctorReport probeArcDevice()
{
    DoctorReport report;
    try {
        auto inventory = discoverArcDevices();
        report.devices = std::move(inventory.devices);
        if (inventory.ambiguous) {
            report.status = DoctorStatus::ambiguousTargetDevice;
            report.error = "Multiple Arc A770 16 GiB Level Zero devices match. "
                           "Narrow visibility with ONEAPI_DEVICE_SELECTOR.";
            return report;
        }
        if (!inventory.selected) {
            report.status = DoctorStatus::noTargetDevice;
            report.error = "No visible Arc A770 16 GiB matches the Level Zero and PCI requirements. "
                           "Check the Arc driver and ONEAPI_DEVICE_SELECTOR.";
            return report;
        }

        report.selectedDevice = inventory.selected->index;
        DeviceContext context(inventory.selected->device);
        report.probe = runKernel(context);
        context.checkpoint();
        report.memory = context.memoryStats();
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
