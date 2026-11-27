#include "../gpu/doctor.h"

#include <iostream>
#include <string_view>

namespace {

std::string_view statusName(arcmesh::DoctorStatus status)
{
    using enum arcmesh::DoctorStatus;
    switch (status) {
    case ok: return "ok";
    case noTargetDevice: return "no_target_device";
    case ambiguousTargetDevice: return "ambiguous_target_device";
    case probeFailed: return "probe_failed";
    }
    return "probe_failed";
}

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

void writeJsonReport(std::ostream& out, const arcmesh::DoctorReport& report)
{
    out << "{\n  \"schema_version\": 1,\n  \"arcmesh_version\": \"" ARCMESH_VERSION "\",\n"
        << "  \"status\": \"" << statusName(report.status) << "\",\n"
        << "  \"devices\": [";
    for (std::size_t index = 0; index < report.devices.size(); ++index) {
        const auto& device = report.devices[index];
        out << (index == 0 ? "\n" : ",\n") << "    {\"name\": ";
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
    out << (report.devices.empty() ? "],\n" : "\n  ],\n") << "  \"selected_device\": ";
    if (report.selectedDevice) {
        out << *report.selectedDevice;
    } else {
        out << "null";
    }
    out << ",\n  \"probe\": ";
    if (report.probe) {
        out << "{\"expected_value\": " << report.probe->expectedValue
            << ", \"actual_value\": " << report.probe->actualValue
            << ", \"kernel_ns\": " << report.probe->kernelNanoseconds << '}';
    } else {
        out << "null";
    }
    out << ",\n  \"memory\": ";
    if (report.memory) {
        const auto& memory = *report.memory;
        out << "{\"limit_bytes\": " << memory.limitBytes
            << ", \"margin_bytes\": " << memory.marginBytes
            << ", \"owned_bytes\": " << memory.ownedBytes
            << ", \"peak_owned_bytes\": " << memory.peakOwnedBytes
            << ", \"wddm_budget_bytes\": " << memory.wddmBudgetBytes
            << ", \"wddm_usage_bytes\": " << memory.wddmUsageBytes
            << ", \"available_bytes\": " << memory.availableBytes << '}';
    } else {
        out << "null";
    }
    out << ",\n  \"error\": ";
    if (report.error.empty()) {
        out << "null";
    } else {
        writeJsonString(out, report.error);
    }
    out << "\n}\n";
}

void writeTextReport(std::ostream& out, const arcmesh::DoctorReport& report)
{
    out << "ARC Mesh doctor: " << statusName(report.status) << '\n';
    for (std::size_t index = 0; index < report.devices.size(); ++index) {
        const auto& device = report.devices[index];
        out << (report.selectedDevice == index ? "* " : "  ") << '[' << device.backend
            << "] " << device.name << " (driver " << device.driver;
        if (!device.pciAddress.empty()) {
            out << ", PCI " << device.pciAddress;
        }
        out << ")\n";
    }
    if (report.probe) {
        out << "Device-to-host result: " << report.probe->actualValue
            << " (expected " << report.probe->expectedValue
            << "); kernel time: " << report.probe->kernelNanoseconds << " ns\n";
    }
    if (report.memory) {
        out << "WDDM local budget: " << report.memory->wddmBudgetBytes
            << " bytes; process usage: " << report.memory->wddmUsageBytes
            << " bytes; ARC Mesh peak owned: " << report.memory->peakOwnedBytes << " bytes\n";
    }
    if (!report.error.empty()) {
        out << report.error << '\n';
    }
}

} // namespace

int runDoctor(bool json)
{
    const auto report = arcmesh::probeArcDevice();
    if (json) {
        writeJsonReport(std::cout, report);
    } else {
        writeTextReport(std::cout, report);
    }
    std::cout.flush();
    return report.status == arcmesh::DoctorStatus::ok && std::cout ? 0 : 1;
}
