#pragma once

#include "device_info.h"

#include <memory>

namespace arcmesh {

struct SoakWork {
    std::uint64_t digest;
    MemoryStats memory;
};

class SoakGpu {
public:
    SoakGpu();
    ~SoakGpu();
    SoakGpu(const SoakGpu&) = delete;
    SoakGpu& operator=(const SoakGpu&) = delete;
    SoakWork step(std::uint32_t index, std::uint64_t digest);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace arcmesh
