#include <iostream>
#include <string_view>

int runDoctor(bool json);
int runGpuBench(bool json);
int runGpuSoak(int count, wchar_t* const args[]);
int runImage(int count, wchar_t* const args[]);
int runColmap(int count, wchar_t* const args[]);
int runAlign(int count, wchar_t* const args[]);
int runFocalProfile(int count, wchar_t* const args[]);
int runSweep(int count, wchar_t* const args[]);
int runPatchMatch(int count, wchar_t* const args[]);
int runExtract(int count, wchar_t* const args[]);
int runTexture(int count, wchar_t* const args[]);
int runReconstruct(int count, wchar_t* const args[]);
int runReadiness(int count, wchar_t* const args[]);
int runSynthCapture(int count, wchar_t* const args[]);
int runPhotos(int count, wchar_t* const args[]);

int wmain(int argc, wchar_t* argv[])
{
    const std::wstring_view command = argc > 1 ? argv[1] : L"";

    if (argc == 1 || (argc == 2 && command == L"--help")) {
        std::cout << "Usage: arcmesh [--help | --version | doctor [--json] | "
                     "bench --suite gpu_kernels [--json]]\n"
                     "       arcmesh soak --run DIRECTORY --steps N "
                     "[--checkpoint-every N] [--stop-after N] [--resume]\n"
                     "       arcmesh image --input PATH [--json]\n"
                     "       arcmesh colmap --model DIRECTORY [--images DIRECTORY] [--json]\n"
                     "       arcmesh align --images DIRECTORY --output DIRECTORY [--device cpu|gpu]\n"
                     "           [--extractor opencv|native] [--max-images N] [--dense-pacing] [--json]\n"
                     "           With --auto-policy on --device cpu, an incomplete first run is\n"
                     "           retried once with the measured policy (OpenCV verifier, LO-RANSAC\n"
                     "           PnP, common-score ranking, island bridge) and adopted only if\n"
                     "           publishable and better; reported as auto_policy. Default off.\n"
                     "           --feature-contrast-threshold N (default 250) and --rank-reproj\n"
                     "           are opt-in recovery knobs; defaults keep legacy behavior.\n"
                     "       arcmesh focal-profile --model DIRECTORY [--output PATH]\n"
                     "           [--perturb-focal-pct D]\n"
                     "       arcmesh sweep --model DIRECTORY --images DIRECTORY --reference ID\n"
                     "           --sources ID[,ID] [--planes N] [--patch N] [--min-support N]\n"
                     "           [--scale S] [--depth-min D] [--depth-max D] [--device cpu|gpu|both]\n"
                     "           [--json]\n"
                     "       arcmesh patchmatch --model DIRECTORY --images DIRECTORY --reference ID\n"
                     "           --sources ID[,ID] [--planes N] [--patch N] [--min-support N]\n"
                     "           [--iterations N] [--seed N] [--scale S] [--depth-min D] [--depth-max D]\n"
                     "           [--consistency sweep|none] [--device cpu|gpu|both] [--json]\n"
                     "       arcmesh extract --shape sphere|box|torus --resolution N [--block N]\n"
                     "           --output PATH.ply [--json]\n"
                     "       arcmesh texture --shape sphere|box|torus --resolution N [--block N]\n"
                     "           [--synthetic-views N] [--atlas N] [--gutter N] [--texels-per-unit D]\n"
                     "           [--device cpu]\n"
                     "           [--output PATH.glb] [--json]\n"
                     "       arcmesh texture --model DIRECTORY --images DIRECTORY --reference ID\n"
                     "           [--sources ID[,ID]] [--planes N] [--patch N] [--min-support N]\n"
                     "           [--scale S] [--voxel V] [--depth-min D --depth-max D]\n"
                     "           [--atlas N] [--gutter N] [--texels-per-unit D] [--device cpu] [--output PATH.glb] [--json]\n"
                     "       arcmesh synth-capture --out DIRECTORY --shape sphere [--resolution N]\n"
                     "           [--block N] [--views N] [--width N] [--height N] [--cells-per-unit D]\n"
                     "           [--json]   (refuses an existing --out; writes images/, model/, truth.json)\n"
                     "       arcmesh reconstruct --model DIRECTORY --images DIRECTORY --run DIRECTORY\n"
                     "           [--views ID[,ID]] [--sources-per-view N] [--planes N] [--patch N]\n"
                     "           [--min-support N] [--scale S] [--voxel V] [--atlas N] [--gutter N]\n"
                     "           [--extract-min-weight W] [--extract-seed-weight W] [--extract-debris-cleanup]\n"
                     "           [--extract-keep-largest]\n"
                     "           [--consistency-soft-abstain-weight W]\n"
                     "           [--texels-per-unit D] [--depth-min D] [--depth-max D] [--resume]\n"
                     "           [--geometry-only] [--device cpu|gpu] [--bake-images DIR [--albedo-recovery]]\n"
                     "           [--export-policy preserve|watertight]\n"
                     "           [--budget-seconds S] [--budget-memory-mib M] [--freeze PATH]\n"
                     "           [--adopt-geometry SRC_RUN [--adopt-baseline PATH]] [--json]\n"
                     "       Without --views, every image in the model whose file exists under\n"
                     "       --images is used, sorted by image id; fewer than two is refused.\n"
                     "       Without --voxel, the size comes from the two-pixel rule, coarsened\n"
                     "       when it would need more than 2000000 fusion blocks (a warning says so).\n"
                     "       --budget-memory-mib bounds the fusion/stage working set, not process\n"
                     "       RSS; depth artifacts already loaded for fusion are not charged to it.\n"
                     "       arcmesh photos --images DIRECTORY --output DIRECTORY [--device cpu|gpu] [--json]\n"
                     "           [--experimental-subject-isolation] [--experimental-lighting-robustness]\n"
                     "           [--experimental-texture-fidelity]\n"
                      "           [--experimental-reliable-geometry] [--experimental-gpu-dense]\n"
                      "           --experimental-gpu-dense (with --device gpu or no --device) routes\n"
                      "           only the dense reconstruct stages to SYCL (unqualified,\n"
                      "           fail-closed, occlusion-aware refine included); alignment and\n"
                      "           its auto-policy retry always stay on CPU. Default is CPU.\n"
                      "           CPU photos-v6: RGB-only exposure/WB gain equalisation,\n"
                     "           masked log-luminance flat-field and canonical albedo scale\n"
                     "           before alignment, so realistic lighting/exposure-drift\n"
                     "           captures reconstruct; clean static captures stay qualified.\n"
                     "           Align with --auto-policy plus dense-capture recovery floors\n"
                     "           (forced local-contrast SIFT, two-view 12, PnP 8, fitted\n"
                     "           reprojection focal ranking); require all views and full coverage;\n"
                     "           reconstruct with the dense policy (cloud depth range, 128 planes,\n"
                     "           refine 8 occlusion-aware, consistency 2, min-weight 0.1, voxel\n"
                     "           scale 1.75, debris cleanup, preserve\n"
                     "           export); refuse a surface that fails the frozen completeness\n"
                     "           clauses at surface-quality (retained under rejected-run/). The\n"
                     "           output contains model/, run/, logs/ and photos.json.\n"
                     "           --experimental-subject-isolation selects the unqualified\n"
                     "           photos-v4 candidate (RGB foreground masks, adaptive masked\n"
                     "           contrast, subject handoff); experimental only.\n"
                     "           --experimental-lighting-robustness is retained as an\n"
                     "           explicit alias for the default photos-v6 lighting-robustness\n"
                     "           path (photometric normalization manifest included).\n"
                     "           --experimental-texture-fidelity selects the photos-v8\n"
                     "           candidate: the same v6 alignment/dense path, then an\n"
                     "           all-view photometric fit on the original captures at the\n"
                     "           texture bake seam (albedo-level colour, exposure/WB/\n"
                     "           vignette/shading recovery); mutually exclusive with the\n"
                     "           experimental subject-isolation branch.\n"
                      "           --experimental-reliable-geometry selects the photos-v9\n"
                      "           candidate: the v8 bake plus hardened shared recovery\n"
                      "           (island-bridge frontier registration with guided PnP,\n"
                      "           fail-closed focal-profile admission, and a\n"
                      "           dense/sparse agreement publication clause); experimental\n"
                      "           only, mutually exclusive with subject isolation.\n"
                     "       arcmesh readiness --model DIRECTORY --images DIRECTORY [--out PATH]\n"
                     "           [--views N] [--sources N] [--scale S] [--planes N] [--patch N]\n"
                     "           [--depth-min D --depth-max D] [--json]\n"
                     "       Samples actual multi-view depth observability from an ordinarily\n"
                     "       solved model and reports proceed/warn/inconclusive before a long\n"
                     "       dense run. Advisory only: every status exits 0.\n";
        return 0;
    }

    if (argc == 2 && command == L"--version") {
        std::cout << "ARC Mesh " << ARCMESH_VERSION << '\n';
        return 0;
    }

    if (command == L"doctor") {
        if (argc == 2) {
            return runDoctor(false);
        }
        if (argc == 3 && std::wstring_view(argv[2]) == L"--json") {
            return runDoctor(true);
        }
    }

    if (command == L"bench" && (argc == 4 || argc == 5) &&
        std::wstring_view(argv[2]) == L"--suite" && std::wstring_view(argv[3]) == L"gpu_kernels") {
        if (argc == 4) {
            return runGpuBench(false);
        }
        if (std::wstring_view(argv[4]) == L"--json") {
            return runGpuBench(true);
        }
    }
    if (command == L"soak") {
        return runGpuSoak(argc - 2, argv + 2);
    }
    if (command == L"image") {
        return runImage(argc - 2, argv + 2);
    }
    if (command == L"colmap") {
        return runColmap(argc - 2, argv + 2);
    }
    if (command == L"align") {
        return runAlign(argc - 2, argv + 2);
    }
    if (command == L"focal-profile") {
        return runFocalProfile(argc - 2, argv + 2);
    }
    if (command == L"sweep") {
        return runSweep(argc - 2, argv + 2);
    }
    if (command == L"patchmatch") {
        return runPatchMatch(argc - 2, argv + 2);
    }
    if (command == L"extract") {
        return runExtract(argc - 2, argv + 2);
    }
    if (command == L"texture") {
        return runTexture(argc - 2, argv + 2);
    }
    if (command == L"reconstruct") {
        return runReconstruct(argc - 2, argv + 2);
    }
    if (command == L"photos") {
        return runPhotos(argc - 2, argv + 2);
    }
    if (command == L"readiness") {
        return runReadiness(argc - 2, argv + 2);
    }
    if (command == L"synth-capture") {
        return runSynthCapture(argc - 2, argv + 2);
    }

    std::cerr << "Invalid arguments. Run arcmesh --help for usage.\n";
    return 1;
}
