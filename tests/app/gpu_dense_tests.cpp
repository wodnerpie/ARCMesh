// Host-only contract tests for the opt-in GPU dense path (compliant
// revision: this file intentionally contains no fixture generation, reads
// no generated data of any kind, and never clears or reuses a directory).
//
// Safety by construction:
//  - the admission policy in dense_backend.h is pure host logic, tested
//    directly without any process or device;
//  - every CLI case below points --model/--images/--output at paths that
//    do not exist, so each case is refused in option parsing (or, for the
//    one admitted GPU combination and the CPU default, in the next
//    preflight gate) before any stage runs and before any device could
//    be ensured - the harness asserts the device-discovery refusal text
//    never appears in any log;
//  - all logs go to a fresh unique directory created for this invocation;
//    nothing is removed, cleared, or reused, on success or failure.
//
// Numerical GPU parity and GPU speed are explicitly NOT claimed here.
// Pairing (separate owner, src/gpu/sweep*): the corrected kernel defines
// ARCMESH_GPU_SWEEP_PROJECTED_PATCHES in src/gpu/sweep.h; the sweep-token
// checks below pin the app-side cache invalidation for both pairing
// states (historical CPU/GPU already differed by device tag - the split
// separates old GPU history from new GPU history).

#include "app/dense_backend.h"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace dense_backend = arcmesh::app::dense_backend;

void require(bool condition, std::string_view message)
{
    if (!condition) {
        throw std::runtime_error(std::string(message));
    }
}

[[nodiscard]] bool contains(const std::string& text, std::string_view needle)
{
    return text.find(needle) != std::string::npos;
}

// ---------------------------------------------------------------------------
// Header-level admission policy
// ---------------------------------------------------------------------------

void testPhotosAdmission()
{
    const auto plain = dense_backend::validatePhotosDevice("cpu", false, false);
    require(plain.accepted && plain.effectiveDevice == "cpu",
            "the default photos device stays the qualified CPU workflow");

    const auto nakedGpu = dense_backend::validatePhotosDevice("gpu", true, false);
    require(!nakedGpu.accepted &&
                contains(nakedGpu.error, "requires the explicit opt-in") &&
                contains(nakedGpu.error, "--experimental-gpu-dense"),
            "--device gpu without the opt-in flag must refuse in parsing");

    const auto optInAlone = dense_backend::validatePhotosDevice("cpu", false, true);
    require(optInAlone.accepted && optInAlone.effectiveDevice == "gpu",
            "the opt-in flag alone selects the GPU dense device");

    const auto optInExplicit = dense_backend::validatePhotosDevice("gpu", true, true);
    require(optInExplicit.accepted && optInExplicit.effectiveDevice == "gpu",
            "flag plus --device gpu selects the GPU dense device");

    const auto contradictory = dense_backend::validatePhotosDevice("cpu", true, true);
    require(!contradictory.accepted && contains(contradictory.error, "contradicts"),
            "flag plus --device cpu is contradictory and must refuse");

    const auto bogus = dense_backend::validatePhotosDevice("tpu", true, true);
    require(!bogus.accepted, "an unknown device string must refuse");
    std::cout << "  photos admission: cpu default, gpu only behind the explicit opt-in\n";
}

void testReconstructAdmission()
{
    dense_backend::ReconstructCombo combo;
    require(!dense_backend::validateReconstructCombo(combo).has_value(),
            "the CPU default combination is admitted");

    combo.device = "gpu";
    require(!dense_backend::validateReconstructCombo(combo).has_value(),
            "plain --device gpu is admitted to preflight");

    combo.refineBestSources = 2;
    auto refusal = dense_backend::validateReconstructCombo(combo);
    require(refusal.has_value() && contains(*refusal, "--refine-best-sources") &&
                contains(*refusal, "requires --device cpu"),
            "GPU best-k aggregation refuses closed");
    combo.refineBestSources = 0;
    combo.refineFacing = true;
    refusal = dense_backend::validateReconstructCombo(combo);
    require(refusal.has_value() && contains(*refusal, "--refine-facing"),
            "GPU refine facing refuses closed");
    combo.refineFacing = false;
    combo.sweepFacing = true;
    refusal = dense_backend::validateReconstructCombo(combo);
    require(refusal.has_value() && contains(*refusal, "--sweep-facing"),
            "GPU sweep facing refuses closed");
    combo.sweepFacing = false;
    combo.refine2 = 1;
    refusal = dense_backend::validateReconstructCombo(combo);
    require(refusal.has_value() && contains(*refusal, "--refine2"),
            "GPU refine2 refuses closed");
    combo.refine2 = 0;
    combo.exactConsensus = true;
    refusal = dense_backend::validateReconstructCombo(combo);
    require(refusal.has_value() && contains(*refusal, "--exact-consensus"),
            "GPU exact consensus refuses closed");
    std::cout << "  reconstruct admission: GPU features fail closed in parsing\n";
}

void testTokensAndProvenance()
{
    require(dense_backend::refineOcclusionFingerprintSuffix(false, true) == ";occ=pass1-v1",
            "the CPU occlusion fingerprint token stays byte-identical");
    require(dense_backend::refineOcclusionFingerprintSuffix(true, true) ==
                ";occ=pass1-gpu-v1",
            "the GPU occlusion fingerprint token is distinct from CPU");
    require(dense_backend::refineOcclusionFingerprintSuffix(false, false).empty() &&
                dense_backend::refineOcclusionFingerprintSuffix(true, false).empty(),
            "no occlusion, no token, on either backend");

    const auto cpu = dense_backend::provenanceFor("cpu", true, true);
    require(cpu.sweep == "cpu" && cpu.refine == "cpu" && cpu.fuse == "cpu" &&
                cpu.refineOcclusionToken == "pass1-v1" && cpu.qualified &&
                cpu.qualification == "cpu-reference",
            "CPU provenance is the qualified reference with the pass1-v1 token");

    const auto gpu = dense_backend::provenanceFor("gpu", true, true);
    require(gpu.sweep == "gpu" && gpu.refine == "gpu" && gpu.fuse == "gpu" &&
                gpu.refineOcclusionToken == "pass1-gpu-v1" && !gpu.qualified &&
                gpu.qualification == "unqualified-experimental-gpu",
            "GPU provenance is unqualified and never claims CPU qualification");

    const auto noRefine = dense_backend::provenanceFor("gpu", false, false);
    require(noRefine.refine == "none" && noRefine.refineOcclusionToken == "none",
            "a run without refinement reports refine none, not a backend");

    // An experimental photos policy must never read as qualified, even
    // when its dense backend is the CPU reference.
    const auto cpuExperimental = dense_backend::provenanceForPhotos("cpu", true, true, true);
    require(!cpuExperimental.qualified &&
                cpuExperimental.qualification == "cpu-reference-experimental-policy" &&
                cpuExperimental.sweep == "cpu",
            "an experimental policy on CPU stays unqualified as a product claim");
    const auto cpuStandard = dense_backend::provenanceForPhotos("cpu", true, true, false);
    require(cpuStandard.qualified && cpuStandard.qualification == "cpu-reference",
            "the standard CPU policy keeps the qualified reference claim");
    const auto gpuExperimental = dense_backend::provenanceForPhotos("gpu", true, true, true);
    require(!gpuExperimental.qualified &&
                gpuExperimental.qualification == "unqualified-experimental-gpu",
            "GPU stays unqualified-experimental under any policy");

    require(contains(dense_backend::kRepeatedDeviceRefusal, "at most once"),
            "the repeated-device refusal names the rule");

    // Sweep scorer cache invalidation (PENDING PAIRING with the corrected
    // SYCL sweep kernel, owned separately): CPU identity is preserved
    // byte-for-byte, and BOTH GPU labels differ from the historical shared
    // token and from each other, so no legacy GPU sweep record can be
    // trusted by either a legacy-labelled or a corrected build. The
    // corrected label is minted only when the pairing macro is present;
    // that flip is exercised at integration time, not here.
    require(dense_backend::sweepScorerFingerprintSuffix(false, false) ==
                ";scorer=warped-fronto-v3" &&
                dense_backend::sweepScorerFingerprintSuffix(false, true) ==
                    ";scorer=warped-fronto-v3",
            "the CPU sweep fingerprint suffix is byte-identical for both pairing states");
    const std::string cpuSuffix = dense_backend::sweepScorerFingerprintSuffix(false, false);
    const std::string gpuUnpaired = dense_backend::sweepScorerFingerprintSuffix(true, false);
    const std::string gpuPaired = dense_backend::sweepScorerFingerprintSuffix(true, true);
    require(gpuUnpaired == ";scorer=warped-fronto-v2+legacy-translated-patches;device=gpu" &&
                gpuPaired == ";scorer=warped-fronto-gpu-v2;device=gpu",
            "GPU sweep labels name the legacy and corrected scorers distinctly");
    require(gpuUnpaired != cpuSuffix && gpuPaired != cpuSuffix && gpuUnpaired != gpuPaired,
            "no legacy GPU record is trusted by an unpaired or corrected build");
    require(dense_backend::sweepScorerRevision(false, false) ==
                    dense_backend::kCpuSweepScorerRevision &&
                dense_backend::sweepScorerRevision(true, false) ==
                    dense_backend::kGpuSweepScorerRevisionLegacy &&
                dense_backend::sweepScorerRevision(true, true) ==
                    dense_backend::kGpuSweepScorerRevisionCorrected,
            "sweep scorer revisions: cpu historical, gpu legacy, gpu corrected");
    require(dense_backend::provenanceFor("cpu", true, true).sweepScorer ==
                "warped-fronto-v3" &&
            dense_backend::provenanceFor("gpu", true, true).sweepScorer ==
                dense_backend::kGpuSweepScorerRevisionLegacy &&
            dense_backend::provenanceFor("gpu", true, true, true).sweepScorer ==
                dense_backend::kGpuSweepScorerRevisionCorrected,
            "provenance names the sweep scorer each backend actually binds");

    // Downstream binding carries the scorer generation exactly once and
    // never repeats the device tag (the refine fingerprint already has
    // its single ";device=<backend>" field).
    require(dense_backend::sweepScorerBindingSuffix(false, false).empty() &&
                dense_backend::sweepScorerBindingSuffix(false, true).empty(),
            "CPU downstream fingerprints gain no scorer suffix");
    require(dense_backend::sweepScorerBindingSuffix(true, false) ==
                ";sweep_scorer=warped-fronto-v2+legacy-translated-patches" &&
            dense_backend::sweepScorerBindingSuffix(true, true) ==
                ";sweep_scorer=warped-fronto-gpu-v2" &&
            !contains(dense_backend::sweepScorerBindingSuffix(true, true), "device="),
            "GPU downstream binding names the scorer once, with no device tag");

    // Executed-device honesty: context creation alone asserts nothing.
    require(!dense_backend::executedDeviceName(false, false, "Arc").has_value() &&
                !dense_backend::executedDeviceName(true, false, "Arc").has_value() &&
                !dense_backend::executedDeviceName(false, true, "Arc").has_value() &&
                !dense_backend::executedDeviceName(true, true, "").has_value(),
            "only ensured-plus-completed-work may assert an executed device");
    require(dense_backend::executedDeviceName(true, true, "Arc").value() == "Arc",
            "completed device work asserts the ensured device name");
    std::cout << "  tokens/provenance: cpu pass1-v1 qualified; gpu pass1-gpu-v1 unqualified; "
                 "experimental policies never qualified\n";
}

// ---------------------------------------------------------------------------
// CLI-level refusals on nonexistent paths (before any device discovery)
// ---------------------------------------------------------------------------

[[nodiscard]] std::string readFile(const fs::path& path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return {};
    }
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

struct CliResult {
    int exitCode = -1;
    std::string log;
};

[[nodiscard]] std::string quote(const std::string& text)
{
    return "\"" + text + "\"";
}

[[nodiscard]] CliResult runCliRaw(const fs::path& executable,
                                  const std::vector<std::string>& args,
                                  const fs::path& logPath)
{
    std::string command = "\"\"" + executable.string() + "\"";
    for (const std::string& arg : args) {
        command += " ";
        command += quote(arg);
    }
    command += " > " + quote(logPath.string()) + " 2>&1\"";
    CliResult result;
    result.exitCode = std::system(command.c_str());
    result.log = readFile(logPath);
    require(!contains(result.log, "discovery found no suitable device"),
            "a host-only case reached device discovery; log: " + result.log.substr(0, 400));
    require(!contains(result.log, "discoverArcDevices"),
            "a host-only case reached device enumeration; log: " + result.log.substr(0, 400));
    return result;
}

void testPhotosCliRefusals(const fs::path& executable, const fs::path& scratch)
{
    const fs::path images = scratch / "no-images";
    const fs::path output = scratch / "photos-out";

    const CliResult naked = runCliRaw(
        executable, {"photos", "--images", images.string(), "--output", output.string(),
                     "--device", "gpu", "--json"},
        scratch / "photos-naked.log");
    require(naked.exitCode != 0 && contains(naked.log, "--experimental-gpu-dense"),
            "photos --device gpu without the opt-in must refuse by name; log: " +
                naked.log.substr(0, 400));
    require(!fs::exists(output), "a parsing refusal creates no output directory");

    const CliResult contradictory = runCliRaw(
        executable, {"photos", "--images", images.string(), "--output", output.string(),
                     "--device", "cpu", "--experimental-gpu-dense", "--json"},
        scratch / "photos-contradictory.log");
    require(contradictory.exitCode != 0 && contains(contradictory.log, "contradicts"),
            "photos flag plus --device cpu must refuse as contradictory; log: " +
                contradictory.log.substr(0, 400));
    require(!fs::exists(output), "a contradictory refusal creates no output directory");

    // Repeated --device is contradictory in either order and even when
    // both words agree: never last-wins.
    const std::vector<std::vector<std::string>> repeated{
        {"--device", "cpu", "--device", "gpu"},
        {"--device", "gpu", "--device", "cpu"},
        {"--device", "gpu", "--device", "gpu"},
        {"--device", "cpu", "--device", "cpu"},
    };
    int index = 0;
    for (const auto& devices : repeated) {
        std::vector<std::string> args{"photos", "--images", images.string(), "--output",
                                      output.string(), "--experimental-gpu-dense", "--json"};
        args.insert(args.end(), devices.begin(), devices.end());
        const CliResult refused = runCliRaw(
            executable, args, scratch / ("photos-repeated-" + std::to_string(index++) + ".log"));
        require(refused.exitCode != 0 && contains(refused.log, "at most once"),
                "a repeated --device must refuse in parsing; log: " +
                    refused.log.substr(0, 400));
        require(!fs::exists(output), "a repeated-device refusal creates no output directory");
    }

    // The admitted combination passes device admission and is then refused
    // by the next gate (images directory) - still with no device touched.
    const CliResult admitted = runCliRaw(
        executable, {"photos", "--images", images.string(), "--output", output.string(),
                     "--device", "gpu", "--experimental-gpu-dense", "--json"},
        scratch / "photos-admitted.log");
    require(admitted.exitCode != 0 && contains(admitted.log, "is not a directory") &&
                !contains(admitted.log, "requires the explicit opt-in"),
            "the admitted GPU combination proceeds past device admission; log: " +
                admitted.log.substr(0, 400));
    require(!fs::exists(output), "the images refusal happens before output creation");
    std::cout << "  photos CLI: naked gpu, contradictory cpu, repeated device refused\n";
}

void expectReconstructRefusal(const fs::path& executable, const fs::path& scratch,
                              const std::string& name,
                              const std::vector<std::string>& extra, std::string_view needle)
{
    const fs::path run = scratch / ("run-" + name);
    std::vector<std::string> args{
        "reconstruct",
        "--model", (scratch / "no-model").string(),
        "--images", (scratch / "no-images").string(),
        "--run", run.string(),
        "--geometry-only",
        "--json"};
    args.insert(args.end(), extra.begin(), extra.end());
    const CliResult refused = runCliRaw(executable, args, scratch / (name + ".log"));
    require(refused.exitCode != 0 && contains(refused.log, needle),
            "the " + name + " combination must refuse with '" + std::string(needle) +
                "'; log: " + refused.log.substr(0, 400));
    require(!fs::exists(run / "manifest.json"),
            "the " + name + " refusal happens before any run is published");
}

void testReconstructCliRefusals(const fs::path& executable, const fs::path& scratch)
{
    expectReconstructRefusal(executable, scratch, "gpu-best",
                             {"--device", "gpu", "--refine", "2", "--refine-best-sources", "2"},
                             "best-k aggregation");
    expectReconstructRefusal(executable, scratch, "gpu-refine-facing",
                             {"--device", "gpu", "--refine", "2", "--refine-facing"},
                             "CPU refine stage");
    expectReconstructRefusal(executable, scratch, "gpu-sweep-facing",
                             {"--device", "gpu", "--sweep-facing"}, "CPU sweep scorer");
    expectReconstructRefusal(executable, scratch, "gpu-refine2",
                             {"--device", "gpu", "--refine", "2", "--refine2", "1"},
                             "second refine round");
    expectReconstructRefusal(executable, scratch, "gpu-exact",
                             {"--device", "gpu", "--exact-consensus"},
                             "exact-agreement estimator");
    expectReconstructRefusal(executable, scratch, "gpu-occ-norefine",
                             {"--device", "gpu", "--refine-occ"},
                             "--refine-occ requires --refine N");
    expectReconstructRefusal(executable, scratch, "repeated-cpu-gpu",
                             {"--device", "cpu", "--device", "gpu", "--refine", "2",
                              "--refine-occ"},
                             "at most once");
    expectReconstructRefusal(executable, scratch, "repeated-gpu-gpu",
                             {"--device", "gpu", "--device", "gpu"}, "at most once");
    expectReconstructRefusal(executable, scratch, "repeated-gpu-cpu",
                             {"--device", "gpu", "--device", "cpu"}, "at most once");

    // The admitted GPU combination (occlusion-aware refinement) and the
    // CPU default both get past parsing and fail in preflight on the
    // nonexistent paths - never at a device refusal, and (asserted in
    // runCliRaw) never at device discovery.
    const CliResult admittedGpu = runCliRaw(
        executable,
        {"reconstruct", "--model", (scratch / "no-model").string(), "--images",
         (scratch / "no-images").string(), "--run", (scratch / "run-gpu-occ").string(),
         "--geometry-only", "--device", "gpu", "--refine", "2", "--refine-occ", "--json"},
        scratch / "gpu-occ-admitted.log");
    require(admittedGpu.exitCode != 0 &&
                !contains(admittedGpu.log, "requires --device cpu") &&
                !contains(admittedGpu.log, "occlusion-map wiring") &&
                !contains(admittedGpu.log, "at most once"),
            "GPU + --refine-occ is admitted past parsing (preflight owns the bogus "
            "paths); log: " +
                admittedGpu.log.substr(0, 400));

    const CliResult admittedCpu = runCliRaw(
        executable,
        {"reconstruct", "--model", (scratch / "no-model").string(), "--images",
         (scratch / "no-images").string(), "--run", (scratch / "run-cpu").string(),
         "--geometry-only", "--device", "cpu", "--refine", "2", "--refine-occ", "--json"},
        scratch / "cpu-admitted.log");
    require(admittedCpu.exitCode != 0 && !contains(admittedCpu.log, "at most once"),
            "the CPU default combination is admitted past parsing; log: " +
                admittedCpu.log.substr(0, 400));
    std::cout << "  reconstruct CLI: unsupported GPU combos and repeated device refuse; "
                 "GPU+occ and CPU admitted to preflight\n";
}

// A fresh directory for this invocation only: pick a name that does not
// exist, create it, and leave everything in place afterwards.
[[nodiscard]] fs::path makeFreshScratch()
{
    std::random_device entropy;
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    for (int attempt = 0; attempt < 16; ++attempt) {
        const fs::path candidate =
            fs::current_path() /
            ("gpu_dense_scratch_" + std::to_string(stamp) + "_" +
             std::to_string(entropy()) + "_" + std::to_string(attempt));
        std::error_code error;
        if (!fs::exists(candidate, error) && !error) {
            require(fs::create_directories(candidate, error) && !error,
                    "cannot create the fresh test directory");
            return candidate;
        }
    }
    throw std::runtime_error("could not find an unused fresh test directory name");
}

} // namespace

int main(int argc, char* argv[])
{
    try {
        require(argc >= 2, "usage: gpu_dense_tests <arcmesh executable>");
        const fs::path executable = fs::absolute(argv[1]);
        require(fs::is_regular_file(executable), "the arcmesh executable does not exist");

        testPhotosAdmission();
        testReconstructAdmission();
        testTokensAndProvenance();

        const fs::path scratch = makeFreshScratch();
        std::cout << "  scratch (fresh, left in place): " << scratch.generic_string() << '\n';
        testPhotosCliRefusals(executable, scratch);
        testReconstructCliRefusals(executable, scratch);
        std::cout << "All GPU-dense host tests passed (no device was touched).\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "GPU dense host test failed: " << error.what() << '\n';
        return 1;
    }
}
