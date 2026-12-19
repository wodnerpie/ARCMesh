// W56 hardened extraction+orientation adapter (evaluation only, isolated).
//
// Derived from the W55 combined adapter (tools/w55_combined/w55_adapter.hpp,
// preserved untouched) with fail-closed hardening at the two seams that
// stopped W55 at 155/180:
//
//  1. BLOCK PRECONDITION (before any voxel lookup). FusionResult.blocks is
//     documented key-sorted, and voxelAtCoord (src/geometry/fusion.cpp)
//     binary-searches it with std::lower_bound. Unsorted or duplicated
//     block keys therefore silently corrupt lookup (W55 q7). combine()
//     now validates, BEFORE extraction/lookup: blockSize >= 1, finite
//     positive voxelSize, every block's voxel count == blockSize^3, and
//     block keys STRICTLY increasing. The first offender is reported with
//     its index and both keys (W56_FAIL_BLOCKS_UNSORTED / _DUPLICATE /
//     _INVALID). Nothing is sorted silently: callers must supply canonical
//     order (the positive permutation case shuffles then sorts explicitly
//     in construction, then passes the sorted field).
//
//  2. SERIALIZED-PRECISION GEOMETRY GATE (before publication). writePly
//     serializes positions/normals as float32. Extraction stores double
//     positions; two distinct double vertices can collapse to one float32
//     point (the W55 q2 torus: analytic distance -2^-54 at a sample centre,
//     crossing parameters within 2e-15 of endpoints, double positions
//     distinct, float32 positions identical -> 8 zero-area faces in the
//     published PLY). This gate converts every vertex exactly as writePly
//     does and refuses BEFORE any file is created when: a double/float
//     component is non-finite (including double values that overflow
//     float32), a triangle index is out of range, or a triangle has
//     EXACTLY zero area in float32 arithmetic. "Exactly zero" is decided
//     with exact multi-precision integer arithmetic
//     (see detail::certifiedCrossZero): float32 coordinates decompose
//     into mantissa*2^q integers, differences and cross-product terms are
//     formed as arbitrary-precision integers (base 2^32 limbs), and the
//     two products are compared after exponent alignment. Because
//     float32 exponents are bounded (q in [-149,104]), every float32
//     triangle is certifiable (aligned products stay below ~1100 bits);
//     a generous 16384-bit safety cap backs the
//     W56_FAIL_GEOMETRY_PRECISION_UNCERTIFIED refusal, which valid
//     float32 inputs cannot reach. There is NO epsilon, perturbation,
//     face removal or welding anywhere: rejecting geometry is not
//     repairing it.
//
// Composition (unchanged from W55): opt-in in-memory extraction
// (W53 conflict-local overlay) -> float32 view -> W54 parity solver ->
// flips on Mesh triangles only -> atomic serialisation (sibling temp +
// MoveFileExW). Disabled parity is byte-identical to direct extraction
// on geometry-valid fields; on geometry-invalid fields BOTH arms refuse
// (deliberate hardening difference from W55, whose disabled arm published
// the degenerate q2 mesh).
//
// Canonical vocabulary (single source; mirrored by w56_contract.py):
//   W56_OK, W56_OK_DISABLED, W56_FAIL_INVALID_CONFIG,
//   W56_FAIL_BLOCKS_INVALID, W56_FAIL_BLOCKS_UNSORTED,
//   W56_FAIL_BLOCKS_DUPLICATE, W56_FAIL_EXTRACTION,
//   W56_FAIL_BUDGET_BEFORE_ALLOC, W56_FAIL_GEOMETRY_NONFINITE,
//   W56_FAIL_GEOMETRY_INDEX_RANGE, W56_FAIL_GEOMETRY_ZERO_AREA,
//   W56_FAIL_GEOMETRY_PRECISION_UNCERTIFIED,
//   W56_FAIL_ORIENTATION_EMPTY, W56_FAIL_ORIENTATION_INDEX_RANGE,
//   W56_FAIL_ORIENTATION_NONFINITE, W56_FAIL_ORIENTATION_REPEATED_INDEX,
//   W56_FAIL_ORIENTATION_DUPLICATE_TRIANGLE,
//   W56_FAIL_ORIENTATION_INCIDENCE_GT2,
//   W56_FAIL_ORIENTATION_NONORIENTABLE_CONFLICT,
//   W56_FAIL_ORIENTATION_ZERO_EVIDENCE, W56_FAIL_ORIENTATION_UNKNOWN.
// Historical tokens "success"/"W54_OK" and all W55_* tokens are NOT valid
// here; the W56 contract rejects them as malformed.
//
// Fail-closed contract: any failure returns ok=false with an EMPTY mesh.
// writeMeshAtomic() validates geometry before creating any file, so a
// refused mesh never touches the destination (and creates no temp); a
// pre-existing destination sentinel survives every refusal untouched.
#pragma once

#include "geometry/marching_cubes.h"
#include "geometry/ply.h"

#include "w54_orient.hpp"

#define NOMINMAX
#include <windows.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace w56 {

inline constexpr const char* kOk = "W56_OK";
inline constexpr const char* kOkDisabled = "W56_OK_DISABLED";
inline constexpr const char* kFailInvalidConfig = "W56_FAIL_INVALID_CONFIG";
inline constexpr const char* kFailBlocksInvalid = "W56_FAIL_BLOCKS_INVALID";
inline constexpr const char* kFailBlocksUnsorted = "W56_FAIL_BLOCKS_UNSORTED";
inline constexpr const char* kFailBlocksDuplicate = "W56_FAIL_BLOCKS_DUPLICATE";
inline constexpr const char* kFailExtraction = "W56_FAIL_EXTRACTION";
inline constexpr const char* kFailBudget = "W56_FAIL_BUDGET_BEFORE_ALLOC";
inline constexpr const char* kFailGeometryNonfinite = "W56_FAIL_GEOMETRY_NONFINITE";
inline constexpr const char* kFailGeometryIndexRange = "W56_FAIL_GEOMETRY_INDEX_RANGE";
inline constexpr const char* kFailGeometryZeroArea = "W56_FAIL_GEOMETRY_ZERO_AREA";
inline constexpr const char* kFailGeometryUncertified = "W56_FAIL_GEOMETRY_PRECISION_UNCERTIFIED";
inline constexpr const char* kFailOrientationEmpty = "W56_FAIL_ORIENTATION_EMPTY";
inline constexpr const char* kFailOrientationIndexRange = "W56_FAIL_ORIENTATION_INDEX_RANGE";
inline constexpr const char* kFailOrientationNonfinite = "W56_FAIL_ORIENTATION_NONFINITE";
inline constexpr const char* kFailOrientationRepeatedIndex = "W56_FAIL_ORIENTATION_REPEATED_INDEX";
inline constexpr const char* kFailOrientationDuplicateTriangle = "W56_FAIL_ORIENTATION_DUPLICATE_TRIANGLE";
inline constexpr const char* kFailOrientationIncidenceGt2 = "W56_FAIL_ORIENTATION_INCIDENCE_GT2";
inline constexpr const char* kFailOrientationNonorientable = "W56_FAIL_ORIENTATION_NONORIENTABLE_CONFLICT";
inline constexpr const char* kFailOrientationZeroEvidence = "W56_FAIL_ORIENTATION_ZERO_EVIDENCE";
inline constexpr const char* kFailOrientationUnknown = "W56_FAIL_ORIENTATION_UNKNOWN";

struct Options {
    arcmesh::MarchingCubesOptions extract;
    bool orientEnabled = false; // opt-in; default off = extraction parity
    std::uint64_t orientExtraBytesBudget = 0; // 0 = unlimited
};

// ---- Block precondition validation (before any lookup) ---------------------

struct BlockValidation {
    bool ok = false;
    std::string code;    // W56_OK or a W56_FAIL_BLOCKS_* code
    std::string message;
    std::size_t badIndex = SIZE_MAX; // first offending block index, when applicable
};

inline std::string fmtBlockKey(const arcmesh::FusionBlockKey& k)
{
    char buf[128];
    std::snprintf(buf, sizeof(buf), "(%lld,%lld,%lld)", static_cast<long long>(k.x),
                  static_cast<long long>(k.y), static_cast<long long>(k.z));
    return buf;
}

// Strictly-sorted-unique block keys, blockSize >= 1, finite positive
// voxelSize, and voxels.size() == blockSize^3 for every block (voxelAtCoord
// indexes voxels[local] without a bounds check, so a short vector is UB,
// not a miss). Checked arithmetic for blockSize^3. O(blocks).
[[nodiscard]] inline BlockValidation validateBlocks(const arcmesh::FusionResult& field)
{
    BlockValidation out;
    auto fail = [&](const char* code, std::string msg, std::size_t idx) {
        out.ok = false;
        out.code = code;
        out.message = std::move(msg);
        out.badIndex = idx;
        return out;
    };
    if (field.blockSize == 0) {
        return fail(kFailBlocksInvalid, "blockSize is 0 (voxel lookup divides by blockSize)", SIZE_MAX);
    }
    if (!std::isfinite(field.voxelSize) || field.voxelSize <= 0.0) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "voxelSize must be finite and positive, got %.17g", field.voxelSize);
        return fail(kFailBlocksInvalid, buf, SIZE_MAX);
    }
    const std::uint64_t bs = field.blockSize;
    std::uint64_t expected = bs;
    if (bs != 0 && expected > std::numeric_limits<std::uint64_t>::max() / bs)
        return fail(kFailBlocksInvalid, "blockSize^3 overflows uint64", SIZE_MAX);
    expected *= bs;
    if (bs != 0 && expected > std::numeric_limits<std::uint64_t>::max() / bs)
        return fail(kFailBlocksInvalid, "blockSize^3 overflows uint64", SIZE_MAX);
    expected *= bs;
    for (std::size_t i = 0; i < field.blocks.size(); ++i) {
        const auto& block = field.blocks[i];
        if (static_cast<std::uint64_t>(block.voxels.size()) != expected) {
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                          "block %zu key=%s voxels.size()=%zu expected blockSize^3=%llu",
                          i, fmtBlockKey(block.key).c_str(), block.voxels.size(),
                          static_cast<unsigned long long>(expected));
            return fail(kFailBlocksInvalid, buf, i);
        }
    }
    for (std::size_t i = 1; i < field.blocks.size(); ++i) {
        const auto& prev = field.blocks[i - 1].key;
        const auto& cur = field.blocks[i].key;
        if (prev < cur) continue;
        if (cur < prev) {
            char buf[320];
            std::snprintf(buf, sizeof(buf),
                          "blocks not strictly sorted: index %zu key=%s is not > index %zu key=%s "
                          "(voxelAtCoord binary search requires key-sorted order)",
                          i, fmtBlockKey(cur).c_str(), i - 1, fmtBlockKey(prev).c_str());
            return fail(kFailBlocksUnsorted, buf, i);
        }
        char buf[320];
        std::snprintf(buf, sizeof(buf),
                      "duplicate block key at indices %zu,%zu key=%s (keys must be unique)",
                      i - 1, i, fmtBlockKey(cur).c_str());
        return fail(kFailBlocksDuplicate, buf, i);
    }
    out.ok = true;
    out.code = kOk;
    out.message = "blocks strictly sorted and unique; blockSize/voxelSize/voxel counts valid";
    return out;
}

// ---- Serialized-precision geometry validation ------------------------------

struct GeometryValidation {
    bool ok = false;
    std::string code; // W56_OK or a W56_FAIL_GEOMETRY_* code
    std::string message;
    std::size_t zeroAreaFaces = 0;          // exact float32 zero-area count
    std::size_t duplicatePositionGroups = 0; // float32-identical vertex groups, size>1
    std::size_t duplicateExtraVertices = 0;  // sum(groupSize-1) over such groups
    std::vector<std::size_t> firstZeroFaces;    // up to 8, in face order
    long double minNonzeroCrossNorm = 0.0L;     // descriptive (long double); 0 if none/failure
    bool hasNonzeroCross = false;
};

namespace detail {

inline std::uint32_t floatBits(float v)
{
    std::uint32_t b = 0;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

// float32 decomposition: value = sign * mant * 2^q (sign in {-1,0,1}).
struct FloatDec {
    int sign = 0;
    std::uint32_t mant = 0;
    int q = 0;
};

inline FloatDec decomposeFloat(float v)
{
    const std::uint32_t b = floatBits(v);
    const std::uint32_t exp = (b >> 23) & 0xFFu;
    const std::uint32_t frac = b & 0x7FFFFFu;
    FloatDec d;
    if (exp == 0) { d.mant = frac; d.q = -149; }
    else { d.mant = frac | 0x800000u; d.q = static_cast<int>(exp) - 150; }
    d.sign = d.mant == 0 ? 0 : ((b >> 31) ? -1 : 1);
    return d;
}

// Exact multi-precision unsigned integers (base 2^32 limbs, little-endian,
// normalized: no trailing zero limbs; zero == empty vector). Sizes here are
// bounded by the float32 format (aligned products < ~1100 bits); a generous
// 512-limb (16384-bit) cap backs the uncertified refusal.
using Big = std::vector<std::uint32_t>;
inline constexpr std::size_t kBigMaxLimbs = 512;

inline void normalizeBig(Big& a)
{
    while (!a.empty() && a.back() == 0) a.pop_back();
}

inline int cmpBig(const Big& a, const Big& b)
{
    if (a.size() != b.size()) return a.size() < b.size() ? -1 : 1;
    for (std::size_t i = a.size(); i-- > 0;) {
        if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
    }
    return 0;
}

inline Big addBig(const Big& a, const Big& b)
{
    Big out(std::max(a.size(), b.size()) + 1, 0);
    std::uint64_t carry = 0;
    for (std::size_t i = 0; i < out.size(); ++i) {
        const std::uint64_t s = carry + (i < a.size() ? a[i] : 0u) + (i < b.size() ? b[i] : 0u);
        out[i] = static_cast<std::uint32_t>(s);
        carry = s >> 32;
    }
    normalizeBig(out);
    return out;
}

// a - b, requires a >= b.
inline Big subBig(const Big& a, const Big& b)
{
    Big out(a.size(), 0);
    std::int64_t borrow = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        std::int64_t d = static_cast<std::int64_t>(a[i]) - borrow -
                         (i < b.size() ? static_cast<std::int64_t>(b[i]) : 0);
        if (d < 0) { d += (std::int64_t{1} << 32); borrow = 1; }
        else { borrow = 0; }
        out[i] = static_cast<std::uint32_t>(d);
    }
    normalizeBig(out);
    return out;
}

inline Big mulBig(const Big& a, const Big& b)
{
    if (a.empty() || b.empty()) return {};
    Big out(a.size() + b.size() + 1, 0);
    for (std::size_t i = 0; i < a.size(); ++i) {
        std::uint64_t carry = 0;
        for (std::size_t j = 0; j < b.size(); ++j) {
            const std::uint64_t t = out[i + j] + static_cast<std::uint64_t>(a[i]) * b[j] + carry;
            out[i + j] = static_cast<std::uint32_t>(t);
            carry = t >> 32;
        }
        std::size_t k = i + b.size();
        while (carry != 0) {
            const std::uint64_t t = static_cast<std::uint64_t>(out[k]) + carry;
            out[k] = static_cast<std::uint32_t>(t);
            carry = t >> 32;
            ++k;
        }
    }
    normalizeBig(out);
    return out;
}

inline Big shlBig(const Big& a, std::size_t bits)
{
    if (a.empty()) return {};
    const std::size_t limbShift = bits / 32;
    const unsigned bitShift = static_cast<unsigned>(bits % 32);
    Big out(limbShift + a.size() + 1, 0);
    for (std::size_t i = 0; i < a.size(); ++i) {
        const std::uint64_t v = static_cast<std::uint64_t>(a[i]) << bitShift;
        out[limbShift + i] |= static_cast<std::uint32_t>(v);
        out[limbShift + i + 1] |= static_cast<std::uint32_t>(v >> 32);
    }
    normalizeBig(out);
    return out;
}

inline Big fromMantShift(std::uint32_t mant, std::size_t shift)
{
    if (mant == 0) return {};
    const std::size_t limbShift = shift / 32;
    const unsigned bitShift = static_cast<unsigned>(shift % 32);
    Big out(limbShift + 2, 0);
    const std::uint64_t v = static_cast<std::uint64_t>(mant) << bitShift;
    out[limbShift] = static_cast<std::uint32_t>(v);
    out[limbShift + 1] = static_cast<std::uint32_t>(v >> 32);
    normalizeBig(out);
    return out;
}

// Exact integer difference: value = sign * mag * 2^q.
struct IntScaled {
    int sign = 0;
    Big mag;
    int q = 0;
};

// a - b exactly over arbitrary-precision integers (float32 exponent spreads
// are bounded, so this always certifies within the limb cap).
inline IntScaled diffDec(const FloatDec& a, const FloatDec& b, bool& certified)
{
    IntScaled out;
    if (a.mant == 0) { out.sign = -b.sign; out.mag = fromMantShift(b.mant, 0); out.q = b.q; return out; }
    if (b.mant == 0) { out.sign = a.sign; out.mag = fromMantShift(a.mant, 0); out.q = a.q; return out; }
    const int qmin = std::min(a.q, b.q);
    const Big A = fromMantShift(a.mant, static_cast<std::size_t>(a.q - qmin));
    const Big B = fromMantShift(b.mant, static_cast<std::size_t>(b.q - qmin));
    if (A.size() > kBigMaxLimbs || B.size() > kBigMaxLimbs) { certified = false; return out; }
    out.q = qmin;
    if (a.sign == b.sign) {
        const int c = cmpBig(A, B);
        if (c == 0) return out; // zero
        if (c > 0) { out.sign = a.sign; out.mag = subBig(A, B); }
        else { out.sign = -a.sign; out.mag = subBig(B, A); }
        return out;
    }
    out.sign = a.sign;
    out.mag = addBig(A, B);
    return out;
}

// One cross component: d1*f2 - d2*f1 == 0, exact. Terms are compared as
// aligned arbitrary-precision integers (value = sign*mag*2^(q1+q2)).
inline bool crossComponentZero(const IntScaled& d1, const IntScaled& f2,
                               const IntScaled& d2, const IntScaled& f1, bool& certified)
{
    const int s1 = d1.sign * f2.sign;
    const int s2 = d2.sign * f1.sign;
    const bool z1 = d1.mag.empty() || f2.mag.empty();
    const bool z2 = d2.mag.empty() || f1.mag.empty();
    if (z1 && z2) return true;
    if (z1 || z2) return false; // exactly one nonzero term: cross != 0
    if (s1 != s2) return false;
    const int qp1 = d1.q + f2.q;
    const int qp2 = d2.q + f1.q;
    const int qmin = std::min(qp1, qp2);
    const Big m1 = mulBig(d1.mag, f2.mag);
    const Big m2 = mulBig(d2.mag, f1.mag);
    const Big a1 = shlBig(m1, static_cast<std::size_t>(qp1 - qmin));
    const Big a2 = shlBig(m2, static_cast<std::size_t>(qp2 - qmin));
    if (a1.size() > kBigMaxLimbs || a2.size() > kBigMaxLimbs) { certified = false; return false; }
    return a1 == a2;
}

// Exact zero-area test for float32 triangle (a,b,c). certified is false only
// if the 16384-bit safety cap is exceeded (unreachable for float32 inputs:
// exponent spreads bound aligned products to ~1100 bits); the caller must
// refuse rather than guess in that case.
inline bool certifiedCrossZero(const std::array<FloatDec, 3>& A,
                               const std::array<FloatDec, 3>& B,
                               const std::array<FloatDec, 3>& C, bool& certified)
{
    certified = true;
    IntScaled dx1 = diffDec(B[0], A[0], certified), dx2 = diffDec(C[0], A[0], certified);
    IntScaled dy1 = diffDec(B[1], A[1], certified), dy2 = diffDec(C[1], A[1], certified);
    IntScaled dz1 = diffDec(B[2], A[2], certified), dz2 = diffDec(C[2], A[2], certified);
    if (!certified) return false;
    const bool zx = crossComponentZero(dy1, dz2, dy2, dz1, certified);
    const bool zy = crossComponentZero(dz1, dx2, dz2, dx1, certified);
    const bool zz = crossComponentZero(dx1, dy2, dx2, dy1, certified);
    return zx && zy && zz;
}

inline std::string fmtF(float v)
{
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.9g", static_cast<double>(v));
    return buf;
}

inline std::string fmtPosF(const std::array<float, 3>& p)
{
    return "(" + fmtF(p[0]) + "," + fmtF(p[1]) + "," + fmtF(p[2]) + ")";
}

} // namespace detail

// Validate a mesh exactly as it would be serialized by writePly (float32
// positions/normals): finite double AND float32 components (float overflow
// refused), in-range indices, and no exactly-zero-area triangle in float32
// arithmetic. Duplicate float32 positions are counted/reported; a face is
// refused only when its exact float32 cross product is (0,0,0) (coincident
// float vertices or exactly collinear distinct float vertices). No epsilon.
[[nodiscard]] inline GeometryValidation validateGeometrySerialized(const arcmesh::Mesh& mesh)
{
    using namespace detail;
    GeometryValidation out;
    const std::size_t V = mesh.vertices.size();
    std::vector<std::array<float, 3>> fpos(V), fnrm(V);
    const double floatMax = static_cast<double>(std::numeric_limits<float>::max());
    auto nonfinite = [&](const std::string& msg) {
        out.ok = false;
        out.code = kFailGeometryNonfinite;
        out.message = msg;
        return out;
    };
    for (std::size_t i = 0; i < V; ++i) {
        const auto& v = mesh.vertices[i];
        const double pc[3] = {v.position.x, v.position.y, v.position.z};
        const double nc[3] = {v.normal.x, v.normal.y, v.normal.z};
        const char* names[3] = {"x", "y", "z"};
        for (int k = 0; k < 3; ++k) {
            if (!std::isfinite(pc[k]))
                return nonfinite("vertex " + std::to_string(i) + " position." + names[k] + " is non-finite");
            if (!std::isfinite(nc[k]))
                return nonfinite("vertex " + std::to_string(i) + " normal." + names[k] + " is non-finite");
            if (std::fabs(pc[k]) > floatMax)
                return nonfinite("vertex " + std::to_string(i) + " position." + names[k] +
                                 " overflows float32 serialization");
            if (std::fabs(nc[k]) > floatMax)
                return nonfinite("vertex " + std::to_string(i) + " normal." + names[k] +
                                 " overflows float32 serialization");
        }
        fpos[i] = {static_cast<float>(pc[0]), static_cast<float>(pc[1]), static_cast<float>(pc[2])};
        fnrm[i] = {static_cast<float>(nc[0]), static_cast<float>(nc[1]), static_cast<float>(nc[2])};
        for (int k = 0; k < 3; ++k) {
            if (!std::isfinite(fpos[i][static_cast<std::size_t>(k)]) ||
                !std::isfinite(fnrm[i][static_cast<std::size_t>(k)]))
                return nonfinite("vertex " + std::to_string(i) + " component " + std::to_string(k) +
                                 " is non-finite after float32 conversion");
        }
    }
    // Duplicate float32 positions (exact bits, -0.0 canonicalised).
    {
        std::map<std::array<std::uint32_t, 3>, std::size_t> counts;
        for (std::size_t i = 0; i < V; ++i) {
            auto bits = std::array<std::uint32_t, 3>{floatBits(fpos[i][0]), floatBits(fpos[i][1]),
                                                     floatBits(fpos[i][2])};
            for (auto& b : bits) if (b == 0x80000000u) b = 0u;
            ++counts[bits];
        }
        for (const auto& [bits, n] : counts) {
            if (n > 1) {
                ++out.duplicatePositionGroups;
                out.duplicateExtraVertices += n - 1;
            }
        }
    }
    // Per-face exact zero-area test.
    std::string firstKind;
    for (std::size_t f = 0; f < mesh.triangles.size(); ++f) {
        const auto& t = mesh.triangles[f];
        for (int k = 0; k < 3; ++k) {
            if (t[static_cast<std::size_t>(k)] >= V) {
                out.ok = false;
                out.code = kFailGeometryIndexRange;
                char buf[256];
                std::snprintf(buf, sizeof(buf), "face %zu references vertex %u out of range (V=%zu)",
                              f, static_cast<unsigned>(t[static_cast<std::size_t>(k)]), V);
                out.message = buf;
                return out;
            }
        }
        const auto& pa = fpos[t[0]];
        const auto& pb = fpos[t[1]];
        const auto& pcv = fpos[t[2]];
        const std::array<FloatDec, 3> A{decomposeFloat(pa[0]), decomposeFloat(pa[1]), decomposeFloat(pa[2])};
        const std::array<FloatDec, 3> B{decomposeFloat(pb[0]), decomposeFloat(pb[1]), decomposeFloat(pb[2])};
        const std::array<FloatDec, 3> C{decomposeFloat(pcv[0]), decomposeFloat(pcv[1]), decomposeFloat(pcv[2])};
        bool certified = true;
        const bool zero = certifiedCrossZero(A, B, C, certified);
        if (!certified) {
            out.ok = false;
            out.code = kFailGeometryUncertified;
            out.message = "face " + std::to_string(f) +
                          " float32 coordinates exceed certified-exact range; refusing instead of "
                          "approximating area: " +
                          fmtPosF(pa) + fmtPosF(pb) + fmtPosF(pcv);
            return out;
        }
        if (zero) {
            ++out.zeroAreaFaces;
            if (out.firstZeroFaces.size() < 8) out.firstZeroFaces.push_back(f);
            if (firstKind.empty()) {
                const bool repIdx = (t[0] == t[1] || t[1] == t[2] || t[0] == t[2]);
                const bool coinc = (pa == pb || pb == pcv || pa == pcv);
                firstKind = repIdx ? "repeated-vertex-index"
                          : coinc  ? "coincident-float32-vertices"
                                   : "exactly-collinear-distinct-float32-vertices";
                char buf[640];
                std::snprintf(buf, sizeof(buf),
                              "face %zu tri=(%u,%u,%u) kind=%s float32 positions %s%s%s",
                              f, static_cast<unsigned>(t[0]), static_cast<unsigned>(t[1]),
                              static_cast<unsigned>(t[2]), firstKind.c_str(), fmtPosF(pa).c_str(),
                              fmtPosF(pb).c_str(), fmtPosF(pcv).c_str());
                out.message = buf;
            }
            continue;
        }
        // Descriptive minimum (long double; never used for the verdict).
        const long double ux = static_cast<long double>(pb[0]) - pa[0];
        const long double uy = static_cast<long double>(pb[1]) - pa[1];
        const long double uz = static_cast<long double>(pb[2]) - pa[2];
        const long double vx = static_cast<long double>(pcv[0]) - pa[0];
        const long double vy = static_cast<long double>(pcv[1]) - pa[1];
        const long double vz = static_cast<long double>(pcv[2]) - pa[2];
        const long double cx = uy * vz - uz * vy, cy = uz * vx - ux * vz, cz = ux * vy - uy * vx;
        const long double nrm = std::sqrt(cx * cx + cy * cy + cz * cz);
        if (!out.hasNonzeroCross || nrm < out.minNonzeroCrossNorm) {
            out.minNonzeroCrossNorm = nrm;
            out.hasNonzeroCross = true;
        }
    }
    if (out.zeroAreaFaces > 0) {
        out.ok = false;
        out.code = kFailGeometryZeroArea;
        out.message = "zero-area faces in serialized float32 precision: count=" +
                      std::to_string(out.zeroAreaFaces) + " first: " + out.message;
        return out;
    }
    out.ok = true;
    out.code = kOk;
    out.message = "serialized float32 geometry finite; no exactly-zero-area faces";
    return out;
}

// ---- W55 composition, hardened ---------------------------------------------

inline std::optional<std::uint64_t> checkedMulU64(std::uint64_t a, std::uint64_t b)
{
    if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) return std::nullopt;
    return a * b;
}

// Upper bound 286 bytes/face (E <= 3F), as frozen in W55.
[[nodiscard]] inline std::optional<std::uint64_t> orientExtraUpperBound(std::size_t faceCount)
{
    if (faceCount > static_cast<std::size_t>(std::numeric_limits<int>::max())) return std::nullopt;
    return checkedMulU64(static_cast<std::uint64_t>(faceCount), 286ULL);
}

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

struct Result {
    bool ok = false;
    std::string code;
    std::string message;
    arcmesh::Mesh mesh; // empty unless ok
    bool oriented = false;
    w54::Diag diag; // valid when oriented==true (solver ran)
    GeometryValidation geometry; // serialized-precision gate outcome (last run)
    std::uint64_t budgetEstimateUpperBound = 0;
    std::uint64_t orientExtraBytesBudget = 0;
};

// Orient a copy of `input` in memory: serialized-geometry gate first, then
// the W55 budget preflight, then the W54 parity solver, then a final
// geometry re-validation of the oriented output before returning ok.
[[nodiscard]] inline Result orientInMemory(const arcmesh::Mesh& input,
                                           std::uint64_t orientExtraBytesBudget)
{
    Result res;
    res.orientExtraBytesBudget = orientExtraBytesBudget;
    res.geometry = validateGeometrySerialized(input);
    if (!res.geometry.ok) {
        res.code = res.geometry.code;
        res.message = res.geometry.message;
        return res;
    }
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
    // Final serialized-precision re-validation BEFORE the caller may publish.
    GeometryValidation finalGeom = validateGeometrySerialized(out);
    res.geometry = finalGeom;
    if (!finalGeom.ok) {
        res.code = finalGeom.code;
        res.message = "post-orientation geometry validation: " + finalGeom.message;
        res.mesh = arcmesh::Mesh{};
        return res;
    }
    res.ok = true;
    res.code = kOk;
    res.message = solved.message;
    res.mesh = std::move(out);
    res.oriented = true;
    return res;
}

// Combined path: config -> BLOCK validation (before any lookup) ->
// extraction -> serialized-geometry gate -> optional orientation.
// Both arms refuse geometry-invalid extractions (hardening vs W55).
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
    const BlockValidation blocks = validateBlocks(field);
    if (!blocks.ok) {
        res.code = blocks.code;
        res.message = blocks.message;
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
    res.geometry = validateGeometrySerialized(extracted);
    if (!res.geometry.ok) {
        res.code = res.geometry.code;
        res.message = res.geometry.message;
        res.mesh = arcmesh::Mesh{};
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
    if (!oriented.ok) {
        Result fail;
        fail.code = oriented.code;
        fail.message = oriented.message;
        fail.diag = std::move(oriented.diag);
        fail.geometry = std::move(oriented.geometry);
        fail.budgetEstimateUpperBound = oriented.budgetEstimateUpperBound;
        fail.orientExtraBytesBudget = options.orientExtraBytesBudget;
        return fail; // empty mesh: fail closed
    }
    oriented.mesh.stats = extracted.stats;
    return oriented;
}

// Atomic serialisation with the serialized-geometry gate BEFORE any file
// creation: a refused mesh creates no temp file and never touches the
// destination. On a write/move failure the temp file is left in place for
// inspection (nothing is deleted).
[[nodiscard]] inline bool writeMeshAtomic(const std::filesystem::path& destination,
                                          const arcmesh::Mesh& mesh, std::string& error)
{
    const GeometryValidation geom = validateGeometrySerialized(mesh);
    if (!geom.ok) {
        error = geom.code + ": " + geom.message;
        return false;
    }
    const std::filesystem::path temp(destination.string() + ".w56tmp");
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

} // namespace w56
