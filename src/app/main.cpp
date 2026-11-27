#include <iostream>
#include <string_view>

int runDoctor(bool json);

int main(int argc, char* argv[])
{
    const std::string_view command = argc > 1 ? argv[1] : "";

    if (argc == 1 || (argc == 2 && command == "--help")) {
        std::cout << "Usage: arcmesh [--help | --version | doctor [--json]]\n";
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

    std::cerr << "Invalid arguments. Run arcmesh --help for usage.\n";
    return 1;
}
