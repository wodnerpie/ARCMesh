#pragma once

#include "device_info.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace arcmesh {

struct KernelProbe {
    int expectedValue;
    int actualValue;
    std::uint64_t kernelNanoseconds;
};

enum class DoctorStatus {
    ok,
    noTargetDevice,
    ambiguousTargetDevice,
    probeFailed,
};

struct DoctorReport {
    DoctorStatus status = DoctorStatus::probeFailed;
    std::vector<DeviceInfo> devices;
    std::optional<std::size_t> selectedDevice;
    std::optional<KernelProbe> probe;
    std::optional<MemoryStats> memory;
    std::string error;
};

DoctorReport probeArcDevice();

} // namespace arcmesh
