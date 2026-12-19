#pragma once

#include "geometry/camera.h"
#include "geometry/sweep.h"
#include "gpu/runtime.h"
#include "gpu/sweep.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace arcmesh {

struct GpuPatchMatchSource {
    Camera camera;
    GpuSweepImage image;
    // Optional per-pixel camera-z depth map of this source (CPU sweep output);
    // drives occlusion rejection during scoring and the geometry-consistency
    // votes in the final pass.
    const SweepPixel* occlusionDepth = nullptr;
};

struct GpuPatchMatchOptions {
    double minDepth = 0.5;  // reference camera-z range, inclusive
    double maxDepth = 8.0;
    std::uint32_t patchRadius = 2;
    std::uint32_t minSupport = 1;
    std::uint32_t iterations = 8; // checkerboard rounds (red + black per round)
    std::uint64_t seed = 0x9E3779B97F4A7C15ULL;
    double seedNormalTilt = 0.8;
    double perturbationInverseDepth = 0.2;
    double perturbationNormalAngle = 0.35;
    double perturbationDecay = 0.5;
    double globalProposalFraction = 0.25;
    double ambiguityDepthFraction = 0.02;
    double flatVarianceEpsilon = 1e-8;
    bool occlusionCheck = true;
    double occlusionMargin = 0.02;
    bool geometryCheck = true;
    double consistencyEpsilon = 0.02;
    std::uint32_t minConsistentViews = 1;
    bool trimWorstSource = false;
    // How each pass is split into device launches. A pass reads the ping-pong
    // source buffer and writes the destination buffer, and the 2D launch keeps
    // its shape whatever the slice count, so row slices are bit-identical to a
    // single launch while keeping the display responsive (see
    // Docs/02_platform/kernel_design.md). tests/gpu/patchmatch.cpp holds that
    // over ragged first launches of every pass, 1 to 95 rows of 96, at 160 and at
    // 150 pixels wide, where a row is not a multiple of the sub-group width.
    LaunchPacing pacing{};
};

// Invalid-reason codes in GpuPatchMatchPixel::reason reuse GpuSweepReason.
struct GpuPatchMatchPixel {
    float depth = 0.0f;        // reference camera-z of the best plane (float)
    float inverseDepth = 0.0f;
    float normal[3] = {0.0f, 0.0f, 1.0f}; // reference camera frame
    float cost = 0.0f;
    float secondCost = 0.0f;   // best distinct runner-up (float infinity if none)
    std::uint32_t support = 0;
    std::uint32_t consistentViews = 0;
    float confidence = 0.0f;
    std::uint32_t valid = 0;
    std::uint32_t consistent = 0;
    std::uint32_t reason = static_cast<std::uint32_t>(GpuSweepReason::lowSupport);
};

struct GpuPatchMatchStats {
    std::size_t pixelCount = 0;
    std::size_t validCount = 0;
    std::size_t flatCount = 0;
    std::size_t lowSupportCount = 0;
    std::size_t borderCount = 0;
    std::size_t inconsistentCount = 0;
    std::size_t lowConfidenceCount = 0;
    double meanCost = 0.0;
    double meanSupport = 0.0;
    double meanConfidence = 0.0;
    std::uint32_t iterationsRun = 0; // always == iterations on GPU (no early stop)
    std::uint64_t peakOwnedBytes = 0;
    double seconds = 0.0;
    // Device/host breakdown of the same call window as `seconds` (which is
    // unchanged whole-call wall time, not device time). Appended last so
    // every field above keeps its offset; see gpu/kernel_telemetry.h.
    KernelTimeStats telemetry;
};

struct GpuPatchMatchResult {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::vector<GpuPatchMatchPixel> pixels; // row-major, width * height
    GpuPatchMatchStats stats;
};

// SYCL PatchMatch (T016): ping-pong per-pixel plane state in O(W*H) device
// memory (two state buffers + output, never a cost volume), one kernel launch
// per checkerboard color pass, identical counter RNG and candidate schedule as
// the CPU patchMatch, plane-warped ZNCC scoring in-kernel, and a final pass
// computing camera-z depth, geometry-consistency votes and confidence.
// Math is float32; compare against patchMatch with the parity tolerances used
// in tests/gpu/patchmatch.cpp. The GPU runs all `iterations` rounds (the CPU
// early-stop is host-side and would break tile-shape bit-exactness).
[[nodiscard]] GpuPatchMatchResult patchMatchGpu(DeviceContext& context,
                                                const Camera& reference,
                                                const GpuSweepImage& referenceImage,
                                                const std::vector<GpuPatchMatchSource>& sources,
                                                const GpuPatchMatchOptions& options,
                                                const SweepResult* sweepPrior = nullptr);

} // namespace arcmesh
