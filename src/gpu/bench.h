#pragma once

#include "device_info.h"

#include <array>
#include <cstddef>
#include <string>
#include <vector>

namespace arcmesh {

struct BenchTiming {
    std::uint64_t deviceNs;
    std::uint64_t wallNs;
};

struct BenchCase {
    const char* name;
    const char* implementation;
    std::vector<std::size_t> shape;
    std::uint64_t bytesMoved;
    std::uint64_t operations;
    std::vector<BenchTiming> samples;
    std::size_t checkedValues = 0;
    double maxAbsError = 0;
    bool passed = false;
};

struct MatrixCombination {
    std::array<std::size_t, 3> shape;
    std::array<std::size_t, 3> maxShape;
    std::array<const char*, 4> types;
};

struct BenchReport {
    std::optional<DeviceInfo> device;
    std::optional<MemoryStats> memory;
    std::vector<MatrixCombination> matrixCombinations;
    std::vector<BenchCase> cases;
    std::string error;
};

inline constexpr int benchWarmups = 3;
inline constexpr int benchSamples = 12;

BenchReport runGpuBenchmarks();

} // namespace arcmesh
