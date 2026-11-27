#pragma once

#include <cstdint>
#include <optional>
#include <string>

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

struct MemoryStats {
    std::uint64_t limitBytes;
    std::uint64_t marginBytes;
    std::uint64_t ownedBytes;
    std::uint64_t peakOwnedBytes;
    std::uint64_t wddmBudgetBytes;
    std::uint64_t wddmUsageBytes;
    std::uint64_t availableBytes;
};

} // namespace arcmesh
