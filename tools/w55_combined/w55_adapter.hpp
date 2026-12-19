// W55 combined extraction+orientation adapter (evaluation only, isolated).
//
// Opt-in in-memory composition of the W53 conflict-local extractor
// (tools/w53_conflict_local/overlay/geometry/marching_cubes.{h,cpp}) and
// the W54 parity orienter (tools/w54_orientation_fix/w54_orient.hpp).
// There is NO PLY roundtrip between the stages: extraction yields an
// arcmesh::Mesh, a float32 view of its positions/normals (exactly the
// values writePly would serialise) is handed to the parity solver, and
// the returned flip bits are applied to the Mesh triangles in place.
// Vertex attributes (position/normal/confidence doubles) are never
// modified by orientation; unoriented triangle identities are preserved.
//
// Canonical result vocabulary (single source; mirrored by w55_contract.py
// and checked against it by w55_contract_tests.py):
//   W55_OK, W55_OK_DISABLED,
//   W55_FAIL_INVALID_CONFIG, W55_FAIL_EXTRACTION,
//   W55_FAIL_BUDGET_BEFORE_ALLOC,
//   W55_FAIL_ORIENTATION_EMPTY, W55_FAIL_ORIENTATION_INDEX_RANGE,
//   W55_FAIL_ORIENTATION_NONFINITE, W55_FAIL_ORIENTATION_REPEATED_INDEX,
//   W55_FAIL_ORIENTATION_DUPLICATE_TRIANGLE,
//   W55_FAIL_ORIENTATION_INCIDENCE_GT2,
//   W55_FAIL_ORIENTATION_NONORIENTABLE_CONFLICT,
//   W55_FAIL_ORIENTATION_ZERO_EVIDENCE, W55_FAIL_ORIENTATION_UNKNOWN.
// The historical tokens "success" (W54 fixture-generator manifest) and
// "W54_OK" (W54 solver code) are NOT in this vocabulary; the W55 fixture
// contract rejects them as malformed (see w55_contract.py).
//
// Fail-closed / atomic output contract:
//  * combine()/orientInMemory() return ok=false with an empty mesh on any
//    failure (extraction throw, budget refusal, orientation conflict).
//    Callers must not serialise a failed result.
//  * writeMeshAtomic() writes a sibling temp file first and then moves it
//    over the destination (MoveFileExW, replace-existing, write-through),
//    so the destination is never partially written and a pre-existing
//    destination survives a failed write untouched. On failure the temp
//    file is left in place for inspection (nothing is deleted).
//
// Budget contract: before the parity solver allocates anything, an upper
// bound on its extra allocation is computed with checked arithmetic from
// the face count alone (E <= 3F). If the bound exceeds the caller's byte
// budget (or overflows), the call refuses with
// W55_FAIL_BUDGET_BEFORE_ALLOC and the solver is never invoked. A budget
// of 0 means "unlimited" for orientInMemory()/combine() (documented;
// prospective arms pass explicit budgets). The solver's own logical
// extra-bytes estimate (w54::Diag) is reported in the result and must be
// <= the preflight upper bound.
//
// Known inherited limitation (reported, not fixed here): W53 candidate-on
// extraction stores every loop record (deferred loops) instead of the
// legacy streamed path, so peak memory roughly doubles at thin-gap scale
// (W53 report: 118 MB vs 60 MB process peak). W55 does not stream; the
// orientation stage adds its own bounded ~O(F+E) structures on top.
#pragma once

#include "geometry/marching_cubes.h"
#include "geometry/ply.h"

#include "w54_orient.hpp"

#define NOMINMAX
#include <windows.h>

#include <array>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace w55 {

// Canonical vocabulary (keep in sync with w55_contract.py ALLOWED_TOKENS).
inline constexpr const char* kOk = "W55_OK";
inline constexpr const char* kOkDisabled = "W55_OK_DISABLED";
inline constexpr const char* kFailInvalidConfig = "W55_FAIL_INVALID_CONFIG";
inline constexpr const char* kFailExtraction = "W55_FAIL_EXTRACTION";
inline constexpr const char* kFailBudget = "W55_FAIL_BUDGET_BEFORE_ALLOC";
inline constexpr const char* kFailOrientationEmpty = "W55_FAIL_ORIENTATION_EMPTY";
inline constexpr const char* kFailOrientationIndexRange = "W55_FAIL_ORIENTATION_INDEX_RANGE";
inline constexpr const char* kFailOrientationNonfinite = "W55_FAIL_ORIENTATION_NONFINITE";
inline constexpr const char* kFailOrientationRepeatedIndex = "W55_FAIL_ORIENTATION_REPEATED_INDEX";
inline constexpr const char* kFailOrientationDuplicateTriangle = "W55_FAIL_ORIENTATION_DUPLICATE_TRIANGLE";
inline constexpr const char* kFailOrientationIncidenceGt2 = "W55_FAIL_ORIENTATION_INCIDENCE_GT2";
inline constexpr const char* kFailOrientationNonorientable = "W55_FAIL_ORIENTATION_NONORIENTABLE_CONFLICT";
inline constexpr const char* kFailOrientationZeroEvidence = "W55_FAIL_ORIENTATION_ZERO_EVIDENCE";
inline constexpr const char* kFailOrientationUnknown = "W55_FAIL_ORIENTATION_UNKNOWN";

struct Options {
    arcmesh::MarchingCubesOptions extract;
    bool orientEnabled = false; // opt-in; default off = extraction parity
    // Byte budget for the orientation stage's extra allocation. 0 = unlimited.
    std::uint64_t orientExtraBytesBudget = 0;
};

struct Result {
    bool ok = false;
    std::string code; // one canonical token above
    std::string message;
    arcmesh::Mesh mesh; // empty unless ok
    bool oriented = false;
    w54::Diag diag; // valid when oriented==true (solver ran)
    std::uint64_t budgetEstimateUpperBound = 0; // preflight bound (0 when solver never ran / unlimited without faces)
    std::uint64_t orientExtraBytesBudget = 0;
};

inline std::optional<std::uint64_t> checkedMulU64(std::uint64_t a, std::uint64_t b)
{
    if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) return std::nullopt;
    return a * b;
}

inline std::optional<std::uint64_t> checkedAddU64(std::uint64_t a, std::uint64_t b)
{
    if (b > std::numeric_limits<std::uint64_t>::max() - a) return std::nullopt;
    return a + b;
}

// Upper bound on the W54 solver's extra allocation given only the face
// count F, mirroring w54_orient.hpp's logical estimate with the worst
// case E = 3F (every face side a distinct edge):
//   F*(72+4+4+4+8+24+1+1) + F*24 + (2E)*8 + E*32  =  286F bytes.
// Returns nullopt on overflow or F beyond the solver's int face range.
[[nodiscard]] inline std::optional<std::uint64_t> orientExtraUpperBound(std::size_t faceCount)
{
    if (faceCount > static_cast<std::size_t>(std::numeric_limits<int>::max())) return std::nullopt;
    const auto perFace = checkedMulU64(static_cast<std::uint64_t>(faceCount), 286ULL);
    if (!perFace) return std::nullopt;
    return perFace;
}

// Float32 view of a Mesh, exactly as writePly would serialise it. This is
// the in-memory hand-off between extraction and orientation (no PLY file).
[[nodiscard]] inline w54::InputMesh toFloatMesh(const arcmesh::Mesh& mesh)
{
    w54::InputMesh out;
    out.pos.reserve(mesh.vertices.size());
    out.nrm.reserve(mesh.vertices.size());
    for (const auto& v : mesh.vertices) {
        out.pos.push_back({static_cast<float>(v.position.x), static_cast<float>(v.position.y),
                           static_cast<float>(v.position.z)});
        out.nrm.push_back({static_cast<float>(v.normal.x), static_cast<float>(v.normal.y),
                           static_cast<float>(v.normal.z)});
    }
    out.hasNormals = true;
    out.tris = mesh.triangles;
    return out;
}

[[nodiscard]] inline std::string mapOrientationCode(const std::string& w54code)
{
    if (w54code == "W54_FAIL_EMPTY") return kFailOrientationEmpty;
    if (w54code == "W54_FAIL_INDEX_RANGE") return kFailOrientationIndexRange;
    if (w54code == "W54_FAIL_NONFINITE") return kFailOrientationNonfinite;
    if (w54code == "W54_FAIL_REPEATED_INDEX") return kFailOrientationRepeatedIndex;
    if (w54code == "W54_FAIL_DUPLICATE_TRIANGLE") return kFailOrientationDuplicateTriangle;
    if (w54code == "W54_FAIL_INCIDENCE_GT2") return kFailOrientationIncidenceGt2;
    if (w54code == "W54_FAIL_NONORIENTABLE_CONFLICT") return kFailOrientationNonorientable;
    if (w54code == "W54_FAIL_ZERO_EVIDENCE") return kFailOrientationZeroEvidence;
    return kFailOrientationUnknown;
}

// Orient a copy of `input` in memory. On failure returns ok=false, a
// canonical W55_FAIL_* code and an empty mesh (no partial orientation).
[[nodiscard]] inline Result orientInMemory(const arcmesh::Mesh& input,
                                           std::uint64_t orientExtraBytesBudget)
{
    Result res;
    res.orientExtraBytesBudget = orientExtraBytesBudget;
    // Budget preflight BEFORE any solver allocation (checked arithmetic).
    const auto upper = orientExtraUpperBound(input.triangles.size());
    if (!upper) {
        res.code = kFailBudget;
        res.message = "orientation preflight overflow / face count out of range faces=" +
                      std::to_string(input.triangles.size());
        return res;
    }
    res.budgetEstimateUpperBound = *upper;
    if (orientExtraBytesBudget != 0 && *upper > orientExtraBytesBudget) {
        res.code = kFailBudget;
        res.message = "orientation extra-bytes upper bound " + std::to_string(*upper) +
                      " exceeds budget " + std::to_string(orientExtraBytesBudget) +
                      " faces=" + std::to_string(input.triangles.size());
        return res;
    }
    const w54::InputMesh fm = toFloatMesh(input);
    w54::SolveResult solved = w54::solveOrientation(fm);
    res.diag = solved.diag;
    if (!solved.ok) {
        res.code = mapOrientationCode(solved.code);
        res.message = solved.message + " [solver code " + solved.code + "]";
        res.mesh = arcmesh::Mesh{};
        return res;
    }
    // Solver estimate must respect the preflight upper bound.
    if (solved.diag.extraBytesEstimate < 0 ||
        static_cast<std::uint64_t>(solved.diag.extraBytesEstimate) > *upper) {
        res.code = kFailBudget;
        res.message = "solver extra-bytes estimate exceeds preflight upper bound";
        res.mesh = arcmesh::Mesh{};
        return res;
    }
    if (solved.flip.size() != input.triangles.size()) {
        res.code = kFailOrientationUnknown;
        res.message = "solver flip vector size mismatch";
        res.mesh = arcmesh::Mesh{};
        return res;
    }
    arcmesh::Mesh out = input; // vertices/attributes copied untouched
    for (std::size_t f = 0; f < out.triangles.size(); ++f) {
        if (solved.flip[f]) std::swap(out.triangles[f][1], out.triangles[f][2]);
    }
    res.ok = true;
    res.code = kOk;
    res.message = solved.message;
    res.mesh = std::move(out);
    res.oriented = true;
    return res;
}

// Combined extraction + (opt-in) orientation, in memory, before any
// serialisation. Disabled: pure extraction parity (options passed through).
// Enabled: requires the W53 conflict-local extractor; refuses with
// W55_FAIL_INVALID_CONFIG when asked to orient a legacy/guarded extraction,
// when candidate+strict are combined, or on invalid split parameters
// (left to the extractor's own validation, mapped to INVALID_CONFIG).
[[nodiscard]] inline Result combine(const arcmesh::FusionResult& field, const Options& options)
{
    Result res;
    res.orientExtraBytesBudget = options.orientExtraBytesBudget;
    if (options.orientEnabled && !options.extract.conflictLocalTriangulation) {
        res.code = kFailInvalidConfig;
        res.message = "orientEnabled requires conflictLocalTriangulation (W53 candidate extraction)";
        return res;
    }
    if (options.extract.conflictLocalTriangulation && options.extract.strictNoSharedFaceDiagonals) {
        res.code = kFailInvalidConfig;
        res.message = "conflictLocalTriangulation + strictNoSharedFaceDiagonals is invalid";
        return res;
    }
    arcmesh::Mesh extracted;
    try {
        extracted = arcmesh::extractSurface(field, options.extract);
    } catch (const std::exception& error) {
        res.code = kFailExtraction;
        res.message = error.what();
        return res;
    }
    if (!options.orientEnabled) {
        res.ok = true;
        res.code = kOkDisabled;
        res.message = "extraction only (orientation disabled); parity with direct extractSurface";
        res.mesh = std::move(extracted);
        res.oriented = false;
        return res;
    }
    Result oriented = orientInMemory(extracted, options.orientExtraBytesBudget);
    oriented.mesh.stats = extracted.stats; // keep extraction telemetry through orientation
    if (!oriented.ok) {
        Result fail;
        fail.code = oriented.code;
        fail.message = oriented.message;
        fail.diag = std::move(oriented.diag);
        fail.budgetEstimateUpperBound = oriented.budgetEstimateUpperBound;
        fail.orientExtraBytesBudget = options.orientExtraBytesBudget;
        return fail; // empty mesh: fail closed
    }
    oriented.mesh.stats = extracted.stats;
    return oriented;
}

// Atomic serialisation: write sibling temp, then move over destination.
// Returns false (temp left in place, destination untouched) on any failure.
[[nodiscard]] inline bool writeMeshAtomic(const std::filesystem::path& destination,
                                          const arcmesh::Mesh& mesh, std::string& error)
{
    const std::filesystem::path temp(destination.string() + ".w55tmp");
    try {
        arcmesh::writePly(temp, mesh);
    } catch (const std::exception& e) {
        error = e.what();
        return false;
    }
    if (!MoveFileExW(temp.wstring().c_str(), destination.wstring().c_str(),
                     MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        error = "MoveFileExW failed gle=" + std::to_string(GetLastError()) +
                " temp=" + temp.string() + " dest=" + destination.string();
        return false;
    }
    return true;
}

} // namespace w55
