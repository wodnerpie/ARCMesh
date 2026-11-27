#include <iostream>
#include <string_view>

int runDoctor(bool json);
int runGpuBench(bool json);

int main(int argc, char* argv[])
{
    const std::string_view command = argc > 1 ? argv[1] : "";

    if (argc == 1 || (argc == 2 && command == "--help")) {
        std::cout << "Usage: arcmesh [--help | --version | doctor [--json] | "
                     "bench --suite gpu_kernels [--json]]\n";
        return 0;
    }

    if (argc == 2 && command == "--version") {
        std::cout << "ARC Mesh " << ARCMESH_VERSION << '\n';
        return 0;
    }

    if (command == "doctor") {
        if (argc == 2) {
            return runDoctor(false);
        }
        if (argc == 3 && std::string_view(argv[2]) == "--json") {
            return runDoctor(true);
        }
    }

    if (command == "bench" && (argc == 4 || argc == 5) &&
        std::string_view(argv[2]) == "--suite" && std::string_view(argv[3]) == "gpu_kernels") {
        if (argc == 4) {
            return runGpuBench(false);
        }
        if (std::string_view(argv[4]) == "--json") {
            return runGpuBench(true);
        }
    }

    std::cerr << "Invalid arguments. Run arcmesh --help for usage.\n";
    return 1;
}
