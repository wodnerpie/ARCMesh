// W65: compile the ACTUAL production audit TU (src/geometry/mesh_audit.cpp)
// under a renamed entry point so the differential test can link it alongside
// the W64 compact TU (tools/w64_mesh_audit.cpp) in one executable without a
// duplicate-symbol clash. The macro only renames the auditMesh token; every
// other byte of the included file is the production source verbatim (its
// SHA-256 is frozen in the W65 preregistration). No transcription is used.
#define auditMesh auditMeshProdImpl
#include "../../src/geometry/mesh_audit.cpp"
#undef auditMesh
