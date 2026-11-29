#include <iostream>
#include <string_view>

int runDoctor(bool json);
int runGpuBench(bool json);
int runGpuSoak(int count, wchar_t* const args[]);
int runImage(int count, wchar_t* const args[]);
int runColmap(int count, wchar_t* const args[]);
int runSweep(int count, wchar_t* const args[]);
int runPatchMatch(int count, wchar_t* const args[]);
int runExtract(int count, wchar_t* const args[]);
int runTexture(int count, wchar_t* const args[]);
int runReconstruct(int count, wchar_t* const args[]);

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
                     "       arcmesh texture --shape sphere|box|torus --resolution N [--synthetic-views N]\n"
                     "           [--atlas N] [--gutter N] [--output PATH.glb] [--json]\n"
                     "       arcmesh texture --model DIRECTORY --images DIRECTORY --reference ID\n"
                     "           [--sources ID[,ID]] [--planes N] [--patch N] [--scale S] [--voxel V]\n"
                     "           [--atlas N] [--gutter N] [--output PATH.glb] [--json]\n"
                     "       arcmesh reconstruct --model DIRECTORY --images DIRECTORY --run DIRECTORY\n"
                     "           [--views ID[,ID]] [--sources-per-view N] [--planes N] [--patch N]\n"
                     "           [--min-support N] [--scale S] [--voxel V] [--atlas N] [--gutter N]\n"
                     "           [--texels-per-unit D] [--depth-min D] [--depth-max D] [--resume]\n"
                     "           [--budget-seconds S] [--budget-memory-mib M] [--freeze PATH] [--json]\n"
                     "       Without --views, every image in the model whose file exists under\n"
                     "       --images is used, sorted by image id; fewer than two is refused.\n"
                     "       Without --voxel, the size comes from the two-pixel rule, coarsened\n"
                     "       when it would need more than 2000000 fusion blocks (a warning says so).\n";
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

    std::cerr << "Invalid arguments. Run arcmesh --help for usage.\n";
    return 1;
}
