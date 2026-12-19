// W65 header/ABI consistency probe (evaluation only). Compiled and linked
// separately against the candidate and baseline geometry libraries; every
// TU in one library sees the same marching_cubes.h because CMake puts the
// variant's overlay include directory first for the whole library. This
// probe prints the layout facts the evaluator freezes/gates on. Mixing the
// candidate header in one TU with the baseline header in another TU of the
// same binary would be an ODR violation (MeshStats/MarchingCubesOptions
// gain the W53/W61 telemetry fields); the CMake layout prevents it by
// construction, and the marker macro below proves which header this TU saw.
#include "geometry/fusion.h"
#include "geometry/marching_cubes.h"
#include "geometry/mesh_audit.h"

#include <cstddef>
#include <iostream>

int main()
{
#ifdef W61_LOW_MEMORY_EXTRACTOR
    constexpr int kMarker = 1;
#else
    constexpr int kMarker = 0;
#endif
    std::cout << "w61HeaderMarker=" << kMarker
              << " sizeofMeshStats=" << sizeof(arcmesh::MeshStats)
              << " sizeofMarchingCubesOptions=" << sizeof(arcmesh::MarchingCubesOptions)
              << " sizeofFusionVoxel=" << sizeof(arcmesh::FusionVoxel)
              << " sizeofMeshVertex=" << sizeof(arcmesh::MeshVertex)
              << " sizeofMeshAudit=" << sizeof(arcmesh::MeshAudit)
              << " sizeofMesh=" << sizeof(arcmesh::Mesh) << "\n";
    return 0;
}
