#pragma once

// This kernel implements the projected-patch (plane-warped) scorer: every
// patch offset is unprojected on the fronto-parallel hypothesis plane and
// projected into the source, matching scoreDepthHypothesis. The dense app
// keys its GPU cache/fingerprint pairing off this macro (see
// ARCMESH_GPU_SWEEP_PROJECTED_PATCHES consumers in the app): define it when
// and only when the sweep below uses projected patches, never for the legacy
// translated-patch sampling it replaced.
#define ARCMESH_GPU_SWEEP_PROJECTED_PATCHES 1

#include "geometry/camera.h"
#include "geometry/sweep.h"
#include "runtime.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace arcmesh {

// Host-side linear-light float RGB image for the GPU sweep (same layout as
// SweepImage: row-major, three floats per pixel).
struct GpuSweepImage {
    const float* pixels = nullptr;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
};

struct GpuSweepSource {
    Camera camera;
    GpuSweepImage image;
    // Optional per-pixel camera-z depth map of this source (CPU sweep output),
    // same row-major layout as the source image.
    const SweepPixel* occlusionDepth = nullptr;
};

struct GpuSweepOptions {
    double minDepth = 0.5;
    double maxDepth = 8.0;
    std::uint32_t planeCount = 64;
    std::uint32_t patchRadius = 2;
    std::uint32_t minSupport = 1;
    double flatVarianceEpsilon = 1e-8;
    bool occlusionCheck = true;
    double occlusionMargin = 0.02;
    // How the pass is split into device launches. Pixels are independent, and the
    // 2D launch keeps its shape whatever the slice count, so any policy gives
    // bit-identical results; short slices keep the display and other GPU clients
    // responsive (see Docs/02_platform/kernel_design.md). tests/gpu/sweep.cpp
    // holds that over ragged first launches, 1 to 95 rows of 96, at 160 and at
    // 150 pixels wide, where a row is not a multiple of the sub-group width.
    LaunchPacing pacing{};
    // Remaining CPU SweepOptions scoring semantics, mirroring
    // scoreDepthHypothesis. Defaults preserve the historical GPU behaviour
    // exactly (mean over every supporting source, no facing test), so
    // existing callers are unaffected. Wide-patch fallback is not offered:
    // flat patches are always rejected as on the CPU default path.
    std::uint32_t bestSources = 0; // >1: cost is the mean of the smallest bestSources source costs
    bool planeFacingCheck = false; // centre-only fronto-plane facing test per source
};

// Invalid-reason codes stored in GpuSweepPixel::reason.
enum class GpuSweepReason : std::uint32_t {
    valid = 0,
    border = 1,
    flat = 2,
    lowSupport = 3,
};

struct GpuSweepPixel {
    float depth = 0.0f;        // reference camera-z of the best plane (float)
    float inverseDepth = 0.0f;
    float cost = 0.0f;
    float secondCost = 0.0f;
    std::uint32_t planeIndex = 0;
    std::uint32_t support = 0;
    std::uint32_t valid = 0;
    std::uint32_t reason = static_cast<std::uint32_t>(GpuSweepReason::lowSupport);
};

struct GpuSweepStats {
    std::size_t pixelCount = 0;
    std::size_t validCount = 0;
    std::size_t flatCount = 0;
    std::size_t lowSupportCount = 0;
    std::size_t borderCount = 0;
    double meanCost = 0.0;
    double meanSupport = 0.0;
    double maxPlaneStep = 0.0;
    std::uint64_t peakOwnedBytes = 0; // DeviceContext owned bytes while running
    double seconds = 0.0;
    // Device/host breakdown of the same call window as `seconds` (which is
    // unchanged whole-call wall time, not device time). Appended last so
    // every field above keeps its offset; see gpu/kernel_telemetry.h.
    KernelTimeStats telemetry;
};

struct GpuSweepResult {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::vector<double> planeDepths;        // same table as the CPU sweep
    std::vector<double> planeInverseDepths;
    std::vector<GpuSweepPixel> pixels;      // row-major, width * height
    GpuSweepStats stats;
};

// SYCL streamed plane sweep: one kernel launch over work-group tiles; each
// work item sweeps all planes for one reference pixel and reduces to
// best/second cost, support and plane index. Device memory is O(W*H) state
// plus the images — never a D*H*W cost volume. Depth conventions match the
// CPU sweep (reference camera-z, planes uniform in inverse depth), and patch
// sampling is the same plane-warped sampling as scoreDepthHypothesis: every
// patch offset is unprojected on the fronto-parallel plane at the hypothesis
// depth and projected into each source, including camera distortion on both
// sides. The math is float32, so compare against sweepPlanes with the parity
// tolerances used in tests/gpu/sweep.cpp.
[[nodiscard]] GpuSweepResult sweepPlanesGpu(DeviceContext& context,
                                            const Camera& reference,
                                            const GpuSweepImage& referenceImage,
                                            const std::vector<GpuSweepSource>& sources,
                                            const GpuSweepOptions& options);

} // namespace arcmesh
