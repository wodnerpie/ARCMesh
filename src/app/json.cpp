#include "json.h"
#include "gpu/device_info.h"

#include <ostream>

namespace arcmesh::app {

void writeJsonString(std::ostream& out, std::string_view text)
{
    constexpr std::string_view hex = "0123456789abcdef";
    out << '"';
    for (unsigned char character : text) {
        if (character == '"' || character == '\\') {
            out << '\\' << static_cast<char>(character);
        } else if (character < 0x20) {
            out << "\\u00" << hex[character >> 4] << hex[character & 0x0f];
        } else {
            out << static_cast<char>(character);
        }
    }
    out << '"';
}

void writeJsonDevice(std::ostream& out, const DeviceInfo& device)
{
    out << "{\"name\": ";
    writeJsonString(out, device.name);
    out << ", \"platform\": ";
    writeJsonString(out, device.platform);
    out << ", \"backend\": ";
    writeJsonString(out, device.backend);
    out << ", \"driver\": ";
    writeJsonString(out, device.driver);
    out << ", \"pci_address\": ";
    if (device.pciAddress.empty()) {
        out << "null";
    } else {
        writeJsonString(out, device.pciAddress);
    }
    out << ", \"vendor_id\": " << device.vendorId << ", \"device_id\": ";
    if (device.deviceId) {
        out << *device.deviceId;
    } else {
        out << "null";
    }
    out << ", \"global_memory_bytes\": " << device.globalMemoryBytes
        << ", \"gpu\": " << (device.gpu ? "true" : "false") << '}';
}

void writeJsonMemory(std::ostream& out, const MemoryStats& memory)
{
    out << "{\"limit_bytes\": " << memory.limitBytes
        << ", \"margin_bytes\": " << memory.marginBytes
        << ", \"owned_bytes\": " << memory.ownedBytes
        << ", \"peak_owned_bytes\": " << memory.peakOwnedBytes
        << ", \"wddm_budget_bytes\": " << memory.wddmBudgetBytes
        << ", \"wddm_usage_bytes\": " << memory.wddmUsageBytes
        << ", \"available_bytes\": " << memory.availableBytes << '}';
}

} // namespace arcmesh::app
