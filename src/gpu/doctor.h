#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace arcmesh {

struct DeviceInfo {
    std::string name;
    std::string platform;
    std::string backend;
    std::string driver;
    std::string pciAddress;
    std::uint32_t vendorId;
    std::optional<std::uint32_t> deviceId;
    std::uint64_t globalMemoryBytes;
    bool gpu;
};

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
    std::string error;
};

DoctorReport probeArcDevice();

} // namespace arcmesh
