#include "sfm/global_sfm.h"

#include <iostream>
#include <string>

int main()
{
    std::string detail;
    const bool ok = arcmesh::sfm::globalSfmSelfTest(detail);
    std::cout << "{\"self_test\":" << (ok ? "true" : "false") << ",\"cases\":[" << detail << "]}\n";
    return ok ? 0 : 1;
}
