#pragma once

// Host-only dense-backend admission and provenance policy for the opt-in GPU
// dense path. This header is deliberately free of SYCL and device-discovery
// includes: every rule here is decided from the parsed command line alone, so
// it can be unit-tested (and refused) on a machine with no GPU present, and a
// refusal can never be preceded by device enumeration.
//
// Trust model:
//  - CPU stays the default and the qualified reference everywhere. Nothing in
//    this header makes GPU the default, and no GPU result is ever reported as
//    the qualified CPU policy.
//  - Alignment (including the photos auto-policy retry) is never routed
//    through this policy: `photos` always aligns on CPU. Only the dense
//    stages (sweep, PatchMatch refinement, TSDF fusion) honour the opt-in.
//  - Any dense feature the SYCL kernels do not implement fails closed here,
//    before any device is touched. There is no silent CPU fallback and no
//    silent feature dropping: an unsupported combination is a refusal, not a
//    degraded run.
//  - Fingerprint tokens minted here are part of the resume contract. The CPU
//    occlusion token is byte-identical to the historical one, so records
//    written by earlier CPU builds still skip; the GPU occlusion token is new
//    because no GPU+occlusion record could exist before this wiring (the
//    combination was refused), and its float32 SYCL semantics must never be
//    trusted as if they were the CPU double-precision scorer's.

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace arcmesh::app::dense_backend {

enum class Backend { Cpu, Gpu };

[[nodiscard]] inline const char* backendName(Backend backend)
{
    return backend == Backend::Gpu ? "gpu" : "cpu";
}

// The dense backend a `--device` value selects. Callers validate the string
// first (both commands only accept "cpu"/"gpu"); anything that is not "gpu"
// is the CPU reference.
[[nodiscard]] inline Backend backendForDevice(std::string_view device)
{
    return device == "gpu" ? Backend::Gpu : Backend::Cpu;
}

// ---------------------------------------------------------------------------
// photos admission
// ---------------------------------------------------------------------------

// Validates the photos device selection and returns the effective dense
// device ("cpu" or "gpu"). The opt-in is explicit and fail-closed:
//
//  - no flag, no --device (or --device cpu): the qualified CPU workflow;
//  - --experimental-gpu-dense (with --device gpu or no --device): the
//    unqualified experimental GPU dense path; alignment stays on CPU;
//  - --device gpu without the flag: refused, so GPU can never be reached by
//    a stray or scripted default change;
//  - --experimental-gpu-dense with --device cpu: refused as contradictory
//    rather than guessing which instruction the operator meant.
struct PhotosDeviceDecision {
    bool accepted = false;
    std::string effectiveDevice; // cpu | gpu, valid only when accepted
    std::string error;           // refusal message, valid only when refused
};

[[nodiscard]] inline PhotosDeviceDecision validatePhotosDevice(
    std::string_view device, bool deviceExplicit, bool experimentalGpuDense)
{
    if (device != "cpu" && device != "gpu") {
        return {false, {}, "--device must be cpu or gpu."};
    }
    if (experimentalGpuDense) {
        if (deviceExplicit && device == "cpu") {
            return {false, {},
                    "photos --experimental-gpu-dense contradicts --device cpu: pass "
                    "--device gpu (or omit --device) for the opt-in GPU dense path, or "
                    "drop --experimental-gpu-dense for the qualified CPU workflow."};
        }
        return {true, "gpu", {}};
    }
    if (deviceExplicit && device == "gpu") {
        return {false, {},
                "photos --device gpu requires the explicit opt-in "
                "--experimental-gpu-dense: the GPU dense path is unqualified and "
                "experimental, alignment always stays on the CPU reference "
                "(including its auto-policy retry), and the CPU workflow remains "
                "the default."};
    }
    return {true, "cpu", {}};
}

// ---------------------------------------------------------------------------
// reconstruct admission
// ---------------------------------------------------------------------------

struct ReconstructCombo {
    std::string device = "cpu"; // cpu (reference, default) | gpu (SYCL, opt-in)
    std::uint32_t refineBestSources = 0;
    bool refineFacing = false;
    bool sweepFacing = false;
    std::uint32_t refine2 = 0;
    bool exactConsensus = false;
};

// The GPU-incompatible dense features. Returns the refusal message, or
// nothing when the combination may proceed to preflight. `--refine-occ` is
// deliberately absent: the SYCL PatchMatch kernel packs and applies the
// first-pass occlusion maps, and the reconstruct refine stage now wires them
// (validated identically for both backends), so occlusion-aware refinement
// is preserved on the GPU path instead of being dropped or refused.
//
// Every other CPU-only feature keeps its historical refusal wording and
// fails here, in option parsing, before any device discovery.
[[nodiscard]] inline std::optional<std::string> validateReconstructCombo(
    const ReconstructCombo& combo)
{
    if (combo.device != "gpu") {
        return std::nullopt;
    }
    if (combo.refineBestSources > 0) {
        return std::string(
            "--refine-best-sources requires --device cpu: best-k aggregation exists only in "
            "the CPU scorers (the GPU refine path is unchanged).");
    }
    if (combo.refineFacing) {
        return std::string(
            "--refine-facing requires --device cpu: the facing check exists only in the "
            "CPU refine stage (the GPU refine path is unchanged).");
    }
    if (combo.sweepFacing) {
        return std::string(
            "--sweep-facing requires --device cpu: the facing check exists only in the "
            "CPU sweep scorer (the GPU sweep path is unchanged).");
    }
    if (combo.refine2 > 0) {
        return std::string(
            "--refine2 requires --device cpu: the second refine round is wired only in the "
            "CPU refine stage (the GPU refine path is unchanged).");
    }
    if (combo.exactConsensus) {
        return std::string(
            "--exact-consensus requires --device cpu: the exact-agreement estimator exists "
            "only on the CPU path (the GPU sweep/fusion path is unchanged).");
    }
    return std::nullopt;
}

// ---------------------------------------------------------------------------
// Fingerprint tokens
// ---------------------------------------------------------------------------

// Sweep scorer revisions (PENDING PAIRING for the GPU corrected token).
//
// The CPU scorer and the legacy SYCL sweep do NOT compute the same thing:
// the CPU scorer projects each patch offset onto the fronto-parallel
// hypothesis plane (geometry/sweep.cpp), while the legacy GPU kernel
// samples the source at the projected centre plus a translated integer
// offset (gpu/sweep.cpp). Historical CPU and GPU fingerprints already
// differed by their device tag (";device=gpu"); what they could NOT
// distinguish was GPU history itself: a legacy-translated GPU record and
// a future corrected-projected GPU record would both have carried
// "warped-fronto-v2;device=gpu". The split below separates old GPU from
// new GPU histories, leaving CPU identity untouched:
//
//  - CPU keeps "warped-fronto-v2" byte-for-byte (existing CPU records
//    still skip; CPU identity is preserved exactly);
//  - a GPU build WITHOUT the corrected kernel is labelled
//    "warped-fronto-v2+legacy-translated-patches" - a token no historical
//    GPU record carries, so no legacy GPU result is trusted by it;
//  - a GPU build paired with the corrected projected-offset kernel is
//    labelled "warped-fronto-gpu-v2" (also carried by no legacy record).
//
// Pairing is compile-time and explicit: the corrected-kernel patch (separate
// owner, src/gpu/sweep*) must define ARCMESH_GPU_SWEEP_PROJECTED_PATCHES in
// src/gpu/sweep.h. reconstruct.cpp maps that macro to the `paired` flag
// below. Until that patch is handed over and integrated, `paired` is false
// everywhere, the corrected token is minted by nothing, and no pilot may
// run the GPU sweep from this app lineage (see the v4 README/manifest).
inline constexpr const char* kCpuSweepScorerRevision = "warped-fronto-v3";
inline constexpr const char* kGpuSweepScorerRevisionCorrected = "warped-fronto-gpu-v2";
inline constexpr const char* kGpuSweepScorerRevisionLegacy =
    "warped-fronto-v2+legacy-translated-patches";

[[nodiscard]] inline std::string sweepScorerRevision(bool gpu, bool projectedKernelPaired)
{
    if (!gpu) {
        return kCpuSweepScorerRevision;
    }
    return projectedKernelPaired ? kGpuSweepScorerRevisionCorrected
                                 : kGpuSweepScorerRevisionLegacy;
}

// The sweep-<id> fingerprint suffix. The CPU string is byte-identical to
// the historical ";scorer=warped-fronto-v2"; both GPU strings differ from
// the historical ";scorer=warped-fronto-v2;device=gpu" and from each other
// (old GPU history vs new GPU history; CPU was never part of this split).
[[nodiscard]] inline std::string sweepScorerFingerprintSuffix(bool gpu,
                                                              bool projectedKernelPaired)
{
    return ";scorer=" + sweepScorerRevision(gpu, projectedKernelPaired) +
           (gpu ? ";device=gpu" : "");
}

// Binding suffix for downstream stages whose own fingerprints already carry
// the device field exactly once (the refine fingerprint contains
// ";device=<backend>"). This binds ONLY the scorer generation - never a
// second device tag. Empty on CPU, so CPU downstream fingerprints are
// byte-identical to their historical strings.
[[nodiscard]] inline std::string sweepScorerBindingSuffix(bool gpu, bool projectedKernelPaired)
{
    return gpu ? ";sweep_scorer=" + sweepScorerRevision(true, projectedKernelPaired) : "";
}

// Honest executed-device claim for report provenance. Creating/discovering
// a DeviceContext is not device work: the device name may be asserted only
// when this invocation both ensured the context AND completed device work
// (a kernel call returned). Context-created-but-failed-before-work and
// fully-skipped resumes therefore report no executed device.
[[nodiscard]] inline std::optional<std::string> executedDeviceName(bool contextEnsured,
                                                                   bool deviceWorkCompleted,
                                                                   std::string_view deviceName)
{
    if (!contextEnsured || !deviceWorkCompleted || deviceName.empty()) {
        return std::nullopt;
    }
    return std::string(deviceName);
}

// Occlusion suffix bound into the refine-<id> fingerprint. The CPU token is
// the historical "pass1-v1" byte-for-byte, so existing CPU records still
// skip. The GPU token is a distinct "pass1-gpu-v1": a resumed GPU run must
// never trust maps scored occlusion-blind, and a CPU run must never trust
// maps scored by the float32 SYCL kernel.
[[nodiscard]] inline std::string refineOcclusionFingerprintSuffix(bool gpu,
                                                                   bool refineOcclusion)
{
    if (!refineOcclusion) {
        return {};
    }
    return gpu ? ";occ=pass1-gpu-v1" : ";occ=pass1-v1";
}

// The provenance token recorded in reports for the same fact (no leading
// ';'), or "none" when refinement runs occlusion-blind.
[[nodiscard]] inline std::string refineOcclusionToken(bool gpu, bool refineOcclusion)
{
    if (!refineOcclusion) {
        return "none";
    }
    return gpu ? "pass1-gpu-v1" : "pass1-v1";
}

// ---------------------------------------------------------------------------
// Provenance
// ---------------------------------------------------------------------------

// What a report may honestly claim about which backend produced the dense
// artifacts. `qualified` is false for every GPU selection: the GPU path is
// an unqualified experiment until hardware evidence says otherwise, and the
// reports must say so in-band rather than letting a reader infer CPU
// qualification from a successful exit code.
struct Provenance {
    std::string requestedDevice; // --device as parsed: cpu | gpu
    std::string sweep;           // cpu | gpu
    std::string sweepScorer;     // scorer revision the sweep fingerprint binds (see above)
    std::string refine;          // cpu | gpu | none (no refine stage declared)
    std::string fuse;            // cpu | gpu
    bool refineOcclusion = false;
    std::string refineOcclusionToken = "none";
    bool qualified = true; // false iff any dense stage ran/was requested on GPU
    std::string qualification; // cpu-reference | unqualified-experimental-gpu
};

[[nodiscard]] inline Provenance provenanceFor(std::string_view device, bool refineEnabled,
                                              bool refineOcclusion,
                                              bool gpuSweepKernelPaired = false)
{
    const Backend backend = backendForDevice(device);
    const bool gpu = backend == Backend::Gpu;
    Provenance provenance;
    provenance.requestedDevice = std::string(device);
    provenance.sweep = backendName(backend);
    provenance.sweepScorer = sweepScorerRevision(gpu, gpuSweepKernelPaired);
    provenance.refine = refineEnabled ? backendName(backend) : "none";
    provenance.fuse = backendName(backend);
    provenance.refineOcclusion = refineOcclusion;
    provenance.refineOcclusionToken =
        refineOcclusionToken(gpu, refineOcclusion);
    provenance.qualified = !gpu;
    provenance.qualification =
        gpu ? "unqualified-experimental-gpu" : "cpu-reference";
    return provenance;
}

// Photos-policy variant: an experimental photos policy (subject isolation,
// texture fidelity, reliable geometry) must never read as a qualified
// product claim merely because its dense backend ran on CPU. Backend
// qualification and policy qualification are therefore reported together:
// `qualified` is true only for the CPU reference under the standard
// (non-experimental) photos policy.
[[nodiscard]] inline Provenance provenanceForPhotos(std::string_view device, bool refineEnabled,
                                                    bool refineOcclusion, bool experimentalPolicy)
{
    Provenance provenance = provenanceFor(device, refineEnabled, refineOcclusion);
    if (provenance.qualified && experimentalPolicy) {
        provenance.qualified = false;
        provenance.qualification = "cpu-reference-experimental-policy";
    }
    return provenance;
}

// A repeated `--device` argument is contradictory input (last-wins would
// let `--device cpu --device gpu` smuggle a GPU run past an operator who
// pinned CPU, and vice versa). Both commands refuse it in parsing with
// this message; the policy above never has to guess which word was meant.
inline constexpr const char* kRepeatedDeviceRefusal =
    "--device may appear at most once: repeated --device arguments are "
    "contradictory and refused; pass a single --device cpu|gpu.";

} // namespace arcmesh::app::dense_backend
