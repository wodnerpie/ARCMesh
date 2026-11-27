#include "gpu/bench.h"
#include "json.h"

#include <algorithm>
#include <iostream>
#include <span>

namespace {

using namespace arcmesh::app;

struct Percentiles {
    std::uint64_t p50 = 0;
    std::uint64_t p95 = 0;
};

Percentiles percentiles(const arcmesh::BenchCase& result,
                        std::uint64_t arcmesh::BenchTiming::*metric)
{
    std::vector<std::uint64_t> sorted;
    for (const auto& sample : result.samples) {
        sorted.push_back(sample.*metric);
    }
    if (sorted.empty()) {
        return {};
    }
    std::ranges::sort(sorted);
    return {sorted[(sorted.size() + 1) / 2 - 1], sorted[(sorted.size() * 95 + 99) / 100 - 1]};
}

void writeShape(std::ostream& out, std::span<const std::size_t> shape)
{
    out << '[';
    for (std::size_t i = 0; i < shape.size(); ++i) {
        out << (i == 0 ? "" : ", ") << shape[i];
    }
    out << ']';
}

void writeCase(std::ostream& out, const arcmesh::BenchCase& result)
{
    const auto device = percentiles(result, &arcmesh::BenchTiming::deviceNs);
    const auto wall = percentiles(result, &arcmesh::BenchTiming::wallNs);
    out << "{\"name\": ";
    writeJsonString(out, result.name);
    out << ", \"implementation\": ";
    writeJsonString(out, result.implementation);
    out << ", \"shape\": ";
    writeShape(out, result.shape);
    out << ", \"bytes_moved\": " << result.bytesMoved
        << ", \"operations\": " << result.operations
        << ", \"checked_values\": " << result.checkedValues
        << ", \"max_abs_error\": " << result.maxAbsError
        << ", \"passed\": " << (result.passed ? "true" : "false")
        << ", \"device_p50_ns\": " << device.p50 << ", \"device_p95_ns\": " << device.p95
        << ", \"wall_p50_ns\": " << wall.p50 << ", \"wall_p95_ns\": " << wall.p95
        << ", \"samples\": [";
    for (std::size_t i = 0; i < result.samples.size(); ++i) {
        const auto& sample = result.samples[i];
        out << (i == 0 ? "" : ", ") << "{\"device_ns\": " << sample.deviceNs
            << ", \"wall_ns\": " << sample.wallNs << '}';
    }
    out << "]}";
}

void writeJsonReport(std::ostream& out, const arcmesh::BenchReport& report)
{
    out << "{\n  \"schema_version\": 1,\n  \"suite\": \"gpu_kernels\",\n"
        << "  \"arcmesh_version\": \"" ARCMESH_VERSION "\",\n"
        << "  \"compiler\": \"" ARCMESH_COMPILER "\",\n"
        << "  \"build_type\": \"" ARCMESH_BUILD_TYPE "\",\n"
        << "  \"status\": \"" << (report.error.empty() ? "ok" : "failed") << "\",\n"
        << "  \"warmups\": " << arcmesh::benchWarmups
        << ",\n  \"samples_per_case\": " << arcmesh::benchSamples << ",\n  \"device\": ";
    if (report.device) {
        writeJsonDevice(out, *report.device);
    } else {
        out << "null";
    }
    out << ",\n  \"memory\": ";
    if (report.memory) {
        writeJsonMemory(out, *report.memory);
    } else {
        out << "null";
    }
    out << ",\n  \"matrix_combinations\": [";
    for (std::size_t i = 0; i < report.matrixCombinations.size(); ++i) {
        const auto& combination = report.matrixCombinations[i];
        out << (i == 0 ? "\n" : ",\n") << "    {\"shape\": ";
        writeShape(out, combination.shape);
        out << ", \"max_shape\": ";
        writeShape(out, combination.maxShape);
        out << ", \"types_abcd\": [";
        for (std::size_t type = 0; type < combination.types.size(); ++type) {
            out << (type == 0 ? "" : ", ");
            writeJsonString(out, combination.types[type]);
        }
        out << "]}";
    }
    out << (report.matrixCombinations.empty() ? "],\n" : "\n  ],\n") << "  \"cases\": [";
    for (std::size_t i = 0; i < report.cases.size(); ++i) {
        out << (i == 0 ? "\n" : ",\n") << "    ";
        writeCase(out, report.cases[i]);
    }
    out << (report.cases.empty() ? "],\n" : "\n  ],\n") << "  \"error\": ";
    if (report.error.empty()) {
        out << "null";
    } else {
        writeJsonString(out, report.error);
    }
    out << "\n}\n";
}

} // namespace

int runGpuBench(bool json)
{
    const auto report = arcmesh::runGpuBenchmarks();
    if (json) {
        writeJsonReport(std::cout, report);
    } else {
        for (const auto& result : report.cases) {
            const auto device = percentiles(result, &arcmesh::BenchTiming::deviceNs);
            std::cout << result.name << " (" << result.implementation << "): "
                      << (result.passed ? "passed" : "failed")
                      << "; device p50 " << device.p50 << " ns, p95 " << device.p95 << " ns\n";
        }
        if (!report.error.empty()) {
            std::cerr << report.error << '\n';
        }
    }
    std::cout.flush();
    return report.error.empty() && std::cout ? 0 : 1;
}
