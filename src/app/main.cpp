#include <iostream>
#include <string_view>

int main(int argc, char* argv[])
{
    const std::string_view command = argc > 1 ? argv[1] : "";

    if (argc == 1 || (argc == 2 && command == "--help")) {
        std::cout << "Usage: arcmesh [--help | --version]\n";
        return 0;
    }

    if (argc == 2 && command == "--version") {
        std::cout << "ARC Mesh " << ARCMESH_VERSION << '\n';
        return 0;
    }

    std::cerr << "Invalid arguments. Run arcmesh --help for usage.\n";
    return 1;
}
