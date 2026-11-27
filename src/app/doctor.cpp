#include "../gpu/doctor.h"
#include "json.h"

#include <iostream>
#include <string_view>

namespace {

using namespace arcmesh::app;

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

void writeJsonReport(std::ostream& out, const arcmesh::DoctorReport& report)
{
    out << "{\n  \"schema_version\": 1,\n  \"arcmesh_version\": \"" ARCMESH_VERSION "\",\n"
        << "  \"status\": \"" << statusName(report.status) << "\",\n"
        << "  \"devices\": [";
    for (std::size_t index = 0; index < report.devices.size(); ++index) {
        out << (index == 0 ? "\n" : ",\n") << "    ";
        writeJsonDevice(out, report.devices[index]);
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
        writeJsonMemory(out, *report.memory);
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
