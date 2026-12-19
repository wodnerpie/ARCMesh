// W63 isolated compact orientation solver (evaluation only).
//
// Drop-in replacement for the W56/W54 orient stage with the same check
// order, the same canonical (permutation-invariant) patch seeding and
// neighbour order, the same stored-normal evidence arithmetic and Kahan
// summation order, the same patch/global diagnostics, failure codes and
// messages as tools/w54_orientation_fix/w54_orient.hpp (via w56 mapping),
// but with flat, reusable storage instead of the baseline's redundant
// representations:
//
//   baseline (live simultaneously at the BFS phase, per the W56/W54 source):
//     float-mesh copy (pos+normal+tris, 24V+12F) held by the wrapper,
//     FaceKey array (76F: two PosKey triples + face),
//     canonicalOrder+faceRank (8F),
//     unordered_map edge entries (one heap node per distinct edge plus a
//       bucket array, held while the EdgeRec vector copy is built),
//     EdgeRec vector (~28E),
//     vector<vector<pair<int,int>>> adjacency (24F of vector objects plus
//       one heap allocation per face),
//     per-face geom normals (24F) + evidence (8F) arrays,
//     and a full output-mesh copy (56V+12F) made while the float mesh is
//       still live; plus three extra validateGeometrySerialized passes
//       (wrapper pre-check, wrapper post-check) on top of the caller's.
//   compact (this file):
//     NO float-mesh copy and NO output-mesh copy on the in-place path:
//       float32 positions/normals are converted on demand from the double
//       MeshVertex values (identical conversion), flips are stored in one
//       uint8/face array and applied by swapping triangle indices only
//       after every patch has succeeded (input untouched on failure).
//     Vertex positions are ranked once by float32 PosKey (4V); canonical
//       face order compares rank triples computed on the fly, so no
//       FaceKey array exists. Rank order is order-isomorphic to PosKey
//       order, so every comparison outcome is identical.
//     Edges are one flat sorted array of 16-byte entries (3F; key64+face+dir),
//       built by sorting (no hash map, no per-edge allocation). Groups give
//       incidence/need; BFS neighbours are found by binary search in the
//       same array and sorted by face rank (<=3 per face). No adjacency
//       structure is materialized. The array is also the sharp-fold source.
//     Geometric normals / evidence / area are recomputed on demand per face
//       in exactly the baseline's accumulation orders (canonical per patch
//       for evidence+abs+area; canonicalOrder globally for area), with the
//       identical Kahan recurrence, so every double diagnostic is
//       bit-identical. No geom/evidence arrays exist.
//     orientInPlace63 performs NO geometry re-validation: the caller has
//       just run the identical validateGeometrySerialized gate on the same
//       unmutated mesh (worker validate stage), and flips swap only indices
//       [1]/[2] of each triangle, which cannot change finiteness, index
//       range, the vertex multiset of any face, or any cross-product norm;
//       a post-flip validation would return the identical verdict and
//       GeometryValidation fields. orientInMemory63 (standalone parity API)
//       runs the full pre-validation exactly like w56::orientInMemory and
//       reuses its verdict for the same invariance reason.
//
// Diag.extraBytesEstimate deliberately keeps the baseline's legacy formula
// and value (including its edgeEntries term evaluating on a fresh local
// Diag, i.e. 0) so reported diagnostics are unchanged; the proven compact
// demand is reported separately (compactDemandBytes /
// orientLowerBoundBytes63) and used for the worker preflight. The legacy
// 286-bytes/face budget upper bound and its refusal messages are unchanged.
#pragma once

#include "geometry/marching_cubes.h"
#include "w54_orient.hpp"
#include "w56_adapter.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace w63 {

inline constexpr const char* kOrientVariant = "w63-compact-orient";

// Saturating checked arithmetic for demand formulas.
inline bool mulSatU64(std::uint64_t a, std::uint64_t b, std::uint64_t& out)
{
    if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) {
        out = std::numeric_limits<std::uint64_t>::max();
        return false;
    }
    out = a * b;
    return true;
}
inline std::uint64_t addSatU64(std::uint64_t a, std::uint64_t b)
{
    const std::uint64_t s = a + b;
    return s < a ? std::numeric_limits<std::uint64_t>::max() : s;
}
inline std::uint64_t mulCapU64(std::uint64_t a, std::uint64_t b)
{
    std::uint64_t out = 0;
    (void)mulSatU64(a, b, out);
    return out;
}

// Proven compact orient demand lower bound (bytes of allocations that
// provably coexist at one point of a successful run; mirrors the w59
// lower-bound contract). Phases, counting only this solver's new
// allocations (mesh/field/runtime baseline is the caller's):
//   duplicate check:      sorted triples           16F
//   vertex ranking:       order + rank             8V
//   canonical ordering:   order + rank + posRank   8F + 4V
//   edge/BFS phase:       entries(48F) + canonicalOrder(4F) + faceRank(4F)
//                         + relFlip(F) + patchId(4F) + finalFlip(F)  = 62F
// (posRank is released before the BFS phase; the BFS queue, whose capacity
// is patch-size dependent, is not counted.) Saturation on overflow.
[[nodiscard]] inline std::uint64_t orientLowerBoundBytes63(std::size_t vertexCount,
                                                           std::size_t faceCount)
{
    const std::uint64_t satMax = std::numeric_limits<std::uint64_t>::max();
    if (faceCount == 0) return 0;
    const std::uint64_t F = faceCount, V = vertexCount;
    std::uint64_t dup = 0, rankPhase = 0, canon = 0, bfs = 0;
    if (!mulSatU64(F, 16, dup)) return satMax;
    if (!mulSatU64(V, 8, rankPhase)) return satMax;
    std::uint64_t t = 0;
    if (!mulSatU64(F, 8, canon) || !mulSatU64(V, 4, t)) return satMax;
    canon = addSatU64(canon, t);
    if (!mulSatU64(F, 62, bfs)) return satMax;
    std::uint64_t m = dup > rankPhase ? dup : rankPhase;
    if (canon > m) m = canon;
    return bfs > m ? bfs : m;
}

namespace detail63 {

inline std::array<float, 3> floatPos(const arcmesh::Mesh& mesh, std::uint32_t v)
{
    const auto& p = mesh.vertices[v].position;
    return {static_cast<float>(p.x), static_cast<float>(p.y), static_cast<float>(p.z)};
}
inline std::array<float, 3> floatNrm(const arcmesh::Mesh& mesh, std::uint32_t v)
{
    const auto& n = mesh.vertices[v].normal;
    return {static_cast<float>(n.x), static_cast<float>(n.y), static_cast<float>(n.z)};
}
inline std::array<std::uint32_t, 3> posBitsOf(const arcmesh::Mesh& mesh, std::uint32_t v)
{
    const auto p = floatPos(mesh, v);
    return {w54::detail::floatBits(p[0]), w54::detail::floatBits(p[1]),
            w54::detail::floatBits(p[2])};
}
inline bool posBitsLess(const arcmesh::Mesh& mesh, std::uint32_t a, std::uint32_t b)
{
    const auto ba = posBitsOf(mesh, a);
    const auto bb = posBitsOf(mesh, b);
    for (int i = 0; i < 3; ++i) {
        if (ba[static_cast<std::size_t>(i)] != bb[static_cast<std::size_t>(i)])
            return ba[static_cast<std::size_t>(i)] < bb[static_cast<std::size_t>(i)];
    }
    return false;
}

// Canonical face key over position ranks (order-isomorphic to the
// baseline PosKey FaceKey): sorted rank triple, then the lexicographically
// smallest cyclic rotation of the directed rank triple.
struct FaceCanonKey {
    std::uint32_t sorted[3] = {0, 0, 0};
    std::uint32_t directed[3] = {0, 0, 0};
};
inline FaceCanonKey faceCanonKey(const arcmesh::Mesh& mesh,
                                  const std::vector<std::uint32_t>& posRank, int f)
{
    FaceCanonKey k;
    const auto& t = mesh.triangles[static_cast<std::size_t>(f)];
    const std::uint32_t p[3] = {posRank[t[0]], posRank[t[1]], posRank[t[2]]};
    std::uint32_t s[3] = {p[0], p[1], p[2]};
    std::sort(s, s + 3);
    for (int i = 0; i < 3; ++i) k.sorted[i] = s[i];
    int best = 0;
    for (int r = 1; r < 3; ++r) {
        bool less = false;
        for (int i = 0; i < 3; ++i) {
            const std::uint32_t a = p[(r + i) % 3];
            const std::uint32_t b = p[(best + i) % 3];
            if (a == b) continue;
            less = a < b;
            break;
        }
        if (less) best = r;
    }
    for (int i = 0; i < 3; ++i) k.directed[i] = p[(best + i) % 3];
    return k;
}
inline int faceCanonCompare(const FaceCanonKey& a, const FaceCanonKey& b)
{
    for (int i = 0; i < 3; ++i) {
        if (a.sorted[i] != b.sorted[i]) return a.sorted[i] < b.sorted[i] ? -1 : 1;
    }
    for (int i = 0; i < 3; ++i) {
        if (a.directed[i] != b.directed[i]) return a.directed[i] < b.directed[i] ? -1 : 1;
    }
    return 0;
}

// Per-face geometric normal (double, input winding, from float32 positions)
// and stored-normal evidence, exactly as the baseline solver computes them.
struct FaceEvidence {
    double gx = 0.0, gy = 0.0, gz = 0.0;
    double evidence = 0.0;
    bool unsupported = false;
    bool degenerate = false;
};
inline FaceEvidence faceEvidence(const arcmesh::Mesh& mesh, int f)
{
    const auto& t = mesh.triangles[static_cast<std::size_t>(f)];
    const auto pa = floatPos(mesh, t[0]);
    const auto pb = floatPos(mesh, t[1]);
    const auto pc = floatPos(mesh, t[2]);
    // NB: the baseline solver writes these as float-float subtractions
    // widened to double (pb[i]-pa[i] in float precision). Replicate that
    // arithmetic exactly; widening first would change evidence/area bits.
    const double ux = pb[0] - pa[0];
    const double uy = pb[1] - pa[1];
    const double uz = pb[2] - pa[2];
    const double vx = pc[0] - pa[0];
    const double vy = pc[1] - pa[1];
    const double vz = pc[2] - pa[2];
    FaceEvidence e;
    e.gx = uy * vz - uz * vy;
    e.gy = uz * vx - ux * vz;
    e.gz = ux * vy - uy * vx;
    double sx = 0.0, sy = 0.0, sz = 0.0; // stored normals always present (Mesh)
    for (int i = 0; i < 3; ++i) {
        const auto n = floatNrm(mesh, t[static_cast<std::size_t>(i)]);
        sx += static_cast<double>(n[0]);
        sy += static_cast<double>(n[1]);
        sz += static_cast<double>(n[2]);
    }
    bool sup = true;
    if (sx == 0.0 && sy == 0.0 && sz == 0.0) sup = false;
    e.degenerate = (e.gx == 0.0 && e.gy == 0.0 && e.gz == 0.0);
    if (e.degenerate) sup = false;
    e.unsupported = !sup;
    e.evidence = sup ? (e.gx * sx + e.gy * sy + e.gz * sz) : 0.0;
    return e;
}
inline double faceAreaTerm(const FaceEvidence& e)
{
    return 0.5 * std::sqrt(e.gx * e.gx + e.gy * e.gy + e.gz * e.gz);
}
// Identical recurrence to w54::detail::kahanSum, accumulated on the fly.
inline void kahanAdd(double& sum, double& comp, double term)
{
    const double y = term - comp;
    const double next = sum + y;
    comp = (next - sum) - y;
    sum = next;
}

struct EdgeEntry {
    std::uint64_t key = 0; // (minVertex << 32) | maxVertex
    std::int32_t face = -1;
    std::uint8_t fwd = 0; // traversal direction is lo->hi ?
    std::uint8_t pad[3] = {0, 0, 0};
};
static_assert(sizeof(EdgeEntry) == 16, "flat edge entry is 16 bytes");

inline std::size_t lowerBoundKey(const std::vector<EdgeEntry>& entries, std::uint64_t key)
{
    std::size_t lo = 0, hi = entries.size();
    while (lo < hi) {
        const std::size_t mid = lo + (hi - lo) / 2;
        if (entries[mid].key < key) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

} // namespace detail63

struct SolveResult63 {
    bool ok = false;
    std::string code;
    std::string message;
    std::vector<std::uint8_t> flip; // per input face, valid iff ok
    std::vector<int> patchId;       // per input face, -1 when not ok (partial on fail)
    w54::Diag diag;
    std::uint64_t compactDemandBytes = 0; // proven demand (orientLowerBoundBytes63)
};

// Legacy logical estimate, value-identical to the baseline solver's
// diag.extraBytesEstimate (its edgeEntries term reads a fresh local Diag
// and is therefore 0, exactly as in w54_orient.hpp).
[[nodiscard]] inline long long legacyExtraBytesEstimate(int faceCount, int interiorEdges)
{
    const long long adjEntries = static_cast<long long>(interiorEdges) * 2;
    return static_cast<long long>(faceCount) * (72 + 4 + 4 + 4 + 8 + 24 + 1 + 1) +
           static_cast<long long>(faceCount) * 24 + adjEntries * 8;
}

[[nodiscard]] inline SolveResult63 solveOrientation63(const arcmesh::Mesh& mesh)
{
    using namespace detail63;
    SolveResult63 res;
    const std::size_t Fsz = mesh.triangles.size();
    const std::size_t Vsz = mesh.vertices.size();
    res.compactDemandBytes = orientLowerBoundBytes63(Vsz, Fsz);

    auto fail = [&](const char* code, const std::string& message) {
        res.ok = false;
        res.code = code;
        res.message = message;
        res.flip.clear();
        return std::move(res);
    };

    if (Fsz == 0) return fail("W54_FAIL_EMPTY", "mesh has no triangles");
    if (Fsz > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        // Unreachable through the w56 budget preflight (faces > INT_MAX is
        // refused there first); the baseline solver's int domain is kept.
        return fail("W54_FAIL_INDEX_RANGE", "face count exceeds solver int domain");
    }
    const int F = static_cast<int>(Fsz);
    const int V = static_cast<int>(Vsz);

    // index range (identical scan order/message to the baseline solver)
    for (int f = 0; f < F; ++f) {
        for (int i = 0; i < 3; ++i) {
            if (mesh.triangles[static_cast<std::size_t>(f)][static_cast<std::size_t>(i)] >= Vsz) {
                return fail("W54_FAIL_INDEX_RANGE",
                            "triangle " + std::to_string(f) + " references vertex outside range");
            }
        }
    }
    // finiteness of float32-converted positions/normals (Mesh always carries
    // normals, as the w56 float view does with hasNormals=true)
    for (int v = 0; v < V; ++v) {
        const auto fp = floatPos(mesh, static_cast<std::uint32_t>(v));
        const auto fn = floatNrm(mesh, static_cast<std::uint32_t>(v));
        for (int i = 0; i < 3; ++i) {
            if (!std::isfinite(fp[static_cast<std::size_t>(i)]))
                return fail("W54_FAIL_NONFINITE",
                            "non-finite position at " + w54::detail::fmtPos(fp));
            if (!std::isfinite(fn[static_cast<std::size_t>(i)]))
                return fail("W54_FAIL_NONFINITE",
                            "non-finite stored normal at " + w54::detail::fmtPos(fp));
        }
    }
    // repeated index inside a triangle
    {
        int offender = -1;
        for (int f = 0; f < F; ++f) {
            const auto& t = mesh.triangles[static_cast<std::size_t>(f)];
            if (t[0] == t[1] || t[1] == t[2] || t[0] == t[2]) { offender = f; break; }
        }
        if (offender >= 0)
            return fail("W54_FAIL_REPEATED_INDEX",
                        "triangle with repeated vertex index at face " +
                            std::to_string(offender));
    }
    // duplicate unoriented triangles (sorted index triple; identical order)
    {
        struct DupRec {
            std::array<std::uint32_t, 3> t{};
            int face = -1;
            bool operator<(const DupRec& o) const
            {
                if (t != o.t) return t < o.t;
                return face < o.face;
            }
        };
        std::vector<DupRec> sorted;
        sorted.reserve(Fsz);
        for (int f = 0; f < F; ++f) {
            auto t = mesh.triangles[static_cast<std::size_t>(f)];
            std::sort(t.begin(), t.end());
            sorted.push_back({t, f});
        }
        std::sort(sorted.begin(), sorted.end());
        for (int i = 1; i < F; ++i) {
            if (sorted[static_cast<std::size_t>(i)].t ==
                sorted[static_cast<std::size_t>(i - 1)].t) {
                const auto& t = sorted[static_cast<std::size_t>(i)].t;
                return fail("W54_FAIL_DUPLICATE_TRIANGLE",
                            "duplicate unoriented triangle (" + std::to_string(t[0]) + "," +
                                std::to_string(t[1]) + "," + std::to_string(t[2]) + ")");
            }
        }
    } // sorted released before any other large allocation

    // Position ranks by float32 PosKey (equal positions share a rank).
    std::vector<std::uint32_t> posRank(Vsz, 0);
    {
        std::vector<std::uint32_t> vorder(Vsz);
        std::iota(vorder.begin(), vorder.end(), 0u);
        std::sort(vorder.begin(), vorder.end(),
                  [&](std::uint32_t a, std::uint32_t b) { return posBitsLess(mesh, a, b); });
        std::uint32_t rank = 0;
        for (std::size_t i = 0; i < Vsz; ++i) {
            if (i > 0 && posBitsOf(mesh, vorder[i]) != posBitsOf(mesh, vorder[i - 1])) ++rank;
            posRank[vorder[i]] = rank;
        }
    } // vorder released

    // Canonical face order / ranks (comparator over rank triples; the
    // outcome is identical to comparing the baseline FaceKeys).
    std::vector<int> canonicalOrder(static_cast<std::size_t>(F));
    std::iota(canonicalOrder.begin(), canonicalOrder.end(), 0);
    std::sort(canonicalOrder.begin(), canonicalOrder.end(), [&](int a, int b) {
        const int c = faceCanonCompare(faceCanonKey(mesh, posRank, a),
                                       faceCanonKey(mesh, posRank, b));
        if (c != 0) return c < 0;
        return a < b;
    });
    std::vector<int> faceRank(static_cast<std::size_t>(F), -1);
    for (int r = 0; r < F; ++r)
        faceRank[static_cast<std::size_t>(canonicalOrder[static_cast<std::size_t>(r)])] = r;

    // Flat sorted edge entries: 3 per face, sorted by (key, face).
    std::vector<EdgeEntry> entries;
    entries.resize(Fsz * 3);
    for (int f = 0; f < F; ++f) {
        const auto& t = mesh.triangles[static_cast<std::size_t>(f)];
        for (int k = 0; k < 3; ++k) {
            const std::uint32_t x = t[static_cast<std::size_t>(k)];
            const std::uint32_t y = t[static_cast<std::size_t>((k + 1) % 3)];
            EdgeEntry& e = entries[static_cast<std::size_t>(f) * 3 + static_cast<std::size_t>(k)];
            e.key = (static_cast<std::uint64_t>(std::min(x, y)) << 32) | std::max(x, y);
            e.face = f;
            e.fwd = (x < y) ? 1 : 0;
        }
    }
    std::sort(entries.begin(), entries.end(), [](const EdgeEntry& a, const EdgeEntry& b) {
        if (a.key != b.key) return a.key < b.key;
        return a.face < b.face;
    });

    // Distinct-edge census + incidence>2 offenders. Group order within an
    // edge is by face id, matching first/second incidence in the baseline.
    long long edgeEntriesCount = 0;
    long long boundaryCount = 0, interiorCount = 0, initialMisCount = 0;
    struct BadEdge {
        std::uint32_t lo = 0, hi = 0;
        int count = 0;
    };
    std::vector<BadEdge> bad;
    for (std::size_t i = 0; i < entries.size();) {
        std::size_t j = i + 1;
        while (j < entries.size() && entries[j].key == entries[i].key) ++j;
        const std::size_t cnt = j - i;
        ++edgeEntriesCount;
        if (cnt == 1) {
            ++boundaryCount;
        } else if (cnt == 2) {
            ++interiorCount;
            if (entries[i].fwd == entries[i + 1].fwd) ++initialMisCount; // need==1
        } else {
            bad.push_back({static_cast<std::uint32_t>(entries[i].key >> 32),
                           static_cast<std::uint32_t>(entries[i].key & 0xFFFFFFFFull),
                           static_cast<int>(cnt)});
        }
        i = j;
    }
    res.diag.edgeEntries = edgeEntriesCount; // baseline quirk: set pre-incidence-check
    if (!bad.empty()) {
        // Baseline sorts offenders by endpoint PosKeys; rank order is the
        // same order. (lo,hi) is an added deterministic tiebreak for the
        // coincident-position ties the baseline leaves unspecified.
        std::sort(bad.begin(), bad.end(), [&](const BadEdge& a, const BadEdge& b) {
            const std::uint32_t ra = posRank[a.lo], rb = posRank[b.lo];
            if (ra != rb) return ra < rb;
            const std::uint32_t rha = posRank[a.hi], rhb = posRank[b.hi];
            if (rha != rhb) return rha < rhb;
            if (a.lo != b.lo) return a.lo < b.lo;
            return a.hi < b.hi;
        });
        const BadEdge& e = bad[0];
        std::string msg = "non-manifold edge incidence>2 count=" + std::to_string(bad.size()) +
                          " first=" + w54::detail::fmtPos(floatPos(mesh, e.lo)) + "-" +
                          w54::detail::fmtPos(floatPos(mesh, e.hi)) +
                          " incidence=" + std::to_string(e.count);
        return fail("W54_FAIL_INCIDENCE_GT2", msg);
    }
    bad.clear();
    std::vector<BadEdge>().swap(bad);
    std::vector<std::uint32_t>().swap(posRank); // released before BFS phase

    w54::Diag diag;
    diag.faces = F;
    diag.boundaryEdges = static_cast<int>(boundaryCount);
    diag.interiorEdges = static_cast<int>(interiorCount);
    diag.initiallyMisoriented = static_cast<int>(initialMisCount);

    std::vector<std::uint8_t> relFlip(static_cast<std::size_t>(F), 0);
    std::vector<int> patchId(static_cast<std::size_t>(F), -1);
    std::vector<std::uint8_t> finalFlip(static_cast<std::size_t>(F), 0);

    std::vector<int> queue; // reused per patch; holds the component in BFS order
    queue.reserve(1024);
    std::vector<std::pair<int, int>> conflictFaces;

    for (int seedRank = 0; seedRank < F; ++seedRank) {
        const int seed = canonicalOrder[static_cast<std::size_t>(seedRank)];
        if (patchId[static_cast<std::size_t>(seed)] >= 0) continue;
        const int patchIdx = diag.patches;
        queue.clear();
        conflictFaces.clear();
        patchId[static_cast<std::size_t>(seed)] = patchIdx;
        relFlip[static_cast<std::size_t>(seed)] = 0;
        queue.push_back(seed);
        long long twiceInterior = 0, twiceNeed = 0;
        std::size_t head = 0;
        while (head < queue.size()) {
            const int u = queue[head++];
            struct Nbr {
                int face = -1;
                std::uint8_t need = 0;
            };
            Nbr nbrs[3];
            int nn = 0;
            const auto& t = mesh.triangles[static_cast<std::size_t>(u)];
            for (int k = 0; k < 3; ++k) {
                const std::uint32_t x = t[static_cast<std::size_t>(k)];
                const std::uint32_t y = t[static_cast<std::size_t>((k + 1) % 3)];
                const std::uint64_t key =
                    (static_cast<std::uint64_t>(std::min(x, y)) << 32) | std::max(x, y);
                const std::size_t b = lowerBoundKey(entries, key);
                const bool fwdU = (x < y);
                std::size_t eEnd = b + 1;
                while (eEnd < entries.size() && entries[eEnd].key == key) ++eEnd;
                if (eEnd - b != 2) continue; // boundary (incidence>2 already refused)
                const EdgeEntry& other =
                    (entries[b].face == u) ? entries[b + 1] : entries[b];
                nbrs[nn++] = {other.face,
                              static_cast<std::uint8_t>((fwdU == (other.fwd != 0)) ? 1 : 0)};
            }
            std::sort(nbrs, nbrs + nn, [&](const Nbr& a, const Nbr& c) {
                return faceRank[static_cast<std::size_t>(a.face)] <
                       faceRank[static_cast<std::size_t>(c.face)];
            });
            twiceInterior += nn;
            for (int ni = 0; ni < nn; ++ni) {
                const int v = nbrs[ni].face;
                const int need = nbrs[ni].need;
                twiceNeed += need;
                const int required = relFlip[static_cast<std::size_t>(u)] ^ need;
                if (patchId[static_cast<std::size_t>(v)] < 0) {
                    patchId[static_cast<std::size_t>(v)] = patchIdx;
                    relFlip[static_cast<std::size_t>(v)] = static_cast<std::uint8_t>(required);
                    queue.push_back(v);
                } else if (patchId[static_cast<std::size_t>(v)] == patchIdx) {
                    if (relFlip[static_cast<std::size_t>(v)] != required) {
                        conflictFaces.emplace_back(std::min(u, v), std::max(u, v));
                    }
                }
            }
        }
        w54::PatchDiag pd;
        pd.faces = static_cast<int>(queue.size());
        if (!conflictFaces.empty()) {
            std::sort(conflictFaces.begin(), conflictFaces.end(),
                      [&](const std::pair<int, int>& a, const std::pair<int, int>& b) {
                          const int ra = faceRank[static_cast<std::size_t>(a.first)];
                          const int rb = faceRank[static_cast<std::size_t>(a.second)];
                          const int rc = faceRank[static_cast<std::size_t>(b.first)];
                          const int rd = faceRank[static_cast<std::size_t>(b.second)];
                          if (ra != rc) return ra < rc;
                          return rb < rd;
                      });
            conflictFaces.erase(std::unique(conflictFaces.begin(), conflictFaces.end()),
                                conflictFaces.end());
            std::string msg = "nonorientable/conflicting parity in patch " +
                              std::to_string(patchIdx) + " faces=" + std::to_string(pd.faces) +
                              " conflictEdges=" + std::to_string(conflictFaces.size()) +
                              " firstFaces=" + std::to_string(conflictFaces[0].first) + "," +
                              std::to_string(conflictFaces[0].second) + " firstFaceSortedPos=";
            const auto& ct = mesh.triangles[static_cast<std::size_t>(conflictFaces[0].first)];
            msg += w54::detail::fmtPos(floatPos(mesh, ct[0])) + ";" +
                   w54::detail::fmtPos(floatPos(mesh, ct[1])) + ";" +
                   w54::detail::fmtPos(floatPos(mesh, ct[2]));
            res.patchId = patchId;
            res.diag = diag;
            return fail("W54_FAIL_NONORIENTABLE_CONFLICT", msg);
        }
        pd.interiorEdges = static_cast<int>(twiceInterior / 2);
        pd.boundaryEdges = 3 * pd.faces - 2 * pd.interiorEdges;
        pd.initiallyMisoriented = static_cast<int>(twiceNeed / 2);

        // Canonical order of this component: sorting the BFS queue in place
        // (it is otherwise dead after the BFS) avoids a fresh ordered copy.
        std::sort(queue.begin(), queue.end(), [&](int a, int b) {
            return faceRank[static_cast<std::size_t>(a)] < faceRank[static_cast<std::size_t>(b)];
        });
        double sumBefore = 0.0, compBefore = 0.0, sumAbs = 0.0, compAbs = 0.0;
        int posCnt = 0, negCnt = 0, zeroCnt = 0, unsupCnt = 0;
        for (int u : queue) {
            const FaceEvidence ev = faceEvidence(mesh, u);
            const double c = relFlip[static_cast<std::size_t>(u)] ? -ev.evidence : ev.evidence;
            kahanAdd(sumBefore, compBefore, c);
            kahanAdd(sumAbs, compAbs, std::fabs(c));
            if (ev.unsupported) ++unsupCnt;
            if (c > 0) ++posCnt;
            else if (c < 0) ++negCnt;
            else ++zeroCnt;
        }
        pd.evidenceBefore = sumBefore;
        if (sumBefore == 0.0) {
            std::string msg = "zero/tied stored-normal evidence in patch " +
                              std::to_string(patchIdx) + " faces=" + std::to_string(pd.faces) +
                              " posFaces=" + std::to_string(posCnt) +
                              " negFaces=" + std::to_string(negCnt) +
                              " zeroFaces=" + std::to_string(zeroCnt) +
                              " unsupportedFaces=" + std::to_string(unsupCnt);
            res.patchId = patchId;
            res.diag = diag;
            res.diag.patchList.push_back(pd);
            return fail("W54_FAIL_ZERO_EVIDENCE", msg);
        }
        const bool flipAll = sumBefore < 0.0;
        pd.evidenceAfter = flipAll ? -sumBefore : sumBefore;
        pd.evidenceMargin = (sumAbs > 0.0) ? (std::fabs(sumBefore) / sumAbs) : 0.0;
        double areaSum = 0.0, areaComp = 0.0;
        for (int u : queue) {
            const FaceEvidence ev = faceEvidence(mesh, u);
            kahanAdd(areaSum, areaComp, faceAreaTerm(ev));
            const std::uint8_t xf =
                static_cast<std::uint8_t>(relFlip[static_cast<std::size_t>(u)] ^ (flipAll ? 1 : 0));
            finalFlip[static_cast<std::size_t>(u)] = xf;
            if (xf) ++pd.flippedFaces;
            const double c = xf ? -ev.evidence : ev.evidence;
            if (ev.unsupported) ++pd.unsupportedFaces;
            if (c > 0) ++pd.evidencePosFaces;
            else if (c < 0) ++pd.evidenceNegFaces;
            else ++pd.evidenceZeroFaces;
            if (c < 0) ++pd.storedDisagreeFaces;
            if (ev.degenerate) ++pd.degenerateFaces;
        }
        pd.area = areaSum;
        diag.patchList.push_back(pd);
        ++diag.patches;
    }

    diag.flippedFaces = 0;
    diag.storedDisagreeFaces = 0;
    diag.degenerateFaces = 0;
    {
        double totalArea = 0.0, totalComp = 0.0;
        for (int f : canonicalOrder) {
            if (finalFlip[static_cast<std::size_t>(f)]) ++diag.flippedFaces;
            const FaceEvidence ev = faceEvidence(mesh, f);
            kahanAdd(totalArea, totalComp, faceAreaTerm(ev));
            if (ev.degenerate) ++diag.degenerateFaces;
            const double c =
                finalFlip[static_cast<std::size_t>(f)] ? -ev.evidence : ev.evidence;
            if (c < 0) ++diag.storedDisagreeFaces;
        }
        diag.totalArea = totalArea;
    }
    diag.initiallyMisoriented = 0;
    for (const auto& pd : diag.patchList) diag.initiallyMisoriented += pd.initiallyMisoriented;
    // Sharp-fold diagnostic over interior edges (after flips), from the
    // same flat edge groups (counting only; order cannot affect the count).
    for (std::size_t i = 0; i < entries.size();) {
        std::size_t j = i + 1;
        while (j < entries.size() && entries[j].key == entries[i].key) ++j;
        if (j - i == 2) {
            const int fa = entries[i].face;
            const int fb = entries[i + 1].face;
            const FaceEvidence ga = faceEvidence(mesh, fa);
            const FaceEvidence gb = faceEvidence(mesh, fb);
            const double sa = finalFlip[static_cast<std::size_t>(fa)] ? -1.0 : 1.0;
            const double sb = finalFlip[static_cast<std::size_t>(fb)] ? -1.0 : 1.0;
            const double dot =
                sa * sb * (ga.gx * gb.gx + ga.gy * gb.gy + ga.gz * gb.gz);
            if (!ga.degenerate && !gb.degenerate && dot < 0.0) ++diag.sharpFoldEdgesGt90;
        }
        i = j;
    }
    diag.extraBytesEstimate = legacyExtraBytesEstimate(F, diag.interiorEdges);

    res.ok = true;
    res.code = "W54_OK";
    res.message = "orientation solved per edge-connected patch";
    res.flip = std::move(finalFlip);
    res.patchId = std::move(patchId);
    res.diag = std::move(diag);
    return res;
}

// ---- w56-compatible wrappers ---------------------------------------------------

struct Result63 {
    bool ok = false;
    std::string code;
    std::string message;
    arcmesh::Mesh mesh; // empty unless ok
    bool oriented = false;
    w54::Diag diag;
    w56::GeometryValidation geometry;
    std::uint64_t budgetEstimateUpperBound = 0;
    std::uint64_t orientExtraBytesBudget = 0;
    std::uint64_t compactDemandBytes = 0;
};

// Shared budget preflight identical to w56::orientInMemory (legacy upper
// bound, same messages). Returns true (and fills message/code fields via
// the caller) only when the budget refuses before allocation.
[[nodiscard]] inline bool budgetRefused63(std::size_t faceCount, std::uint64_t budget,
                                          std::uint64_t& upperBoundOut, std::string& messageOut)
{
    const auto upper = w56::orientExtraUpperBound(faceCount);
    if (!upper) {
        messageOut = "orientation preflight overflow / face count out of range faces=" +
                     std::to_string(faceCount);
        return true;
    }
    upperBoundOut = *upper;
    if (budget != 0 && *upper > budget) {
        messageOut = "orientation extra-bytes upper bound " + std::to_string(*upper) +
                     " exceeds budget " + std::to_string(budget) +
                     " faces=" + std::to_string(faceCount);
        return true;
    }
    return false;
}

inline void applyFlips63(arcmesh::Mesh& mesh, const std::vector<std::uint8_t>& flip)
{
    for (std::size_t f = 0; f < mesh.triangles.size(); ++f) {
        if (flip[f]) std::swap(mesh.triangles[f][1], mesh.triangles[f][2]);
    }
}

// Full w56::orientInMemory semantics on a copy (standalone/parity API;
// the worker path uses orientInPlace63 to avoid the copy entirely).
[[nodiscard]] inline Result63 orientInMemory63(const arcmesh::Mesh& input,
                                               std::uint64_t orientExtraBytesBudget)
{
    Result63 res;
    res.orientExtraBytesBudget = orientExtraBytesBudget;
    res.compactDemandBytes = orientLowerBoundBytes63(input.vertices.size(),
                                                      input.triangles.size());
    res.geometry = w56::validateGeometrySerialized(input);
    if (!res.geometry.ok) {
        res.code = res.geometry.code;
        res.message = res.geometry.message;
        return res;
    }
    std::string budgetMsg;
    if (budgetRefused63(input.triangles.size(), orientExtraBytesBudget,
                        res.budgetEstimateUpperBound, budgetMsg)) {
        res.code = w56::kFailBudget;
        res.message = budgetMsg;
        return res;
    }
    SolveResult63 solved = solveOrientation63(input);
    res.diag = solved.diag;
    if (!solved.ok) {
        res.code = w56::mapOrientationCode(solved.code);
        res.message = solved.message + " [solver code " + solved.code + "]";
        res.mesh = arcmesh::Mesh{};
        return res;
    }
    if (solved.diag.extraBytesEstimate < 0 ||
        static_cast<std::uint64_t>(solved.diag.extraBytesEstimate) >
            res.budgetEstimateUpperBound) {
        res.code = w56::kFailBudget;
        res.message = "solver extra-bytes estimate exceeds preflight upper bound";
        res.mesh = arcmesh::Mesh{};
        return res;
    }
    if (solved.flip.size() != input.triangles.size()) {
        res.code = w56::kFailOrientationUnknown;
        res.message = "solver flip vector size mismatch";
        res.mesh = arcmesh::Mesh{};
        return res;
    }
    arcmesh::Mesh out = input;
    applyFlips63(out, solved.flip);
    // Post-flip serialized-geometry verdict is invariant under index swaps
    // [1]<->[2] (see header): res.geometry already holds that verdict.
    res.ok = true;
    res.code = w56::kOk;
    res.message = solved.message;
    res.mesh = std::move(out);
    res.oriented = true;
    return res;
}

struct InPlaceOutcome63 {
    bool ok = false;
    std::string code;
    std::string message;
    w54::Diag diag;
    std::uint64_t budgetEstimateUpperBound = 0;
    std::uint64_t compactDemandBytes = 0;
};

// In-place orient for the worker bounded path. Precondition: the caller has
// just passed the identical validateGeometrySerialized gate on this mesh
// (the W59 validate stage); geometry failures therefore keep their exact
// validate-stage codes in the worker, as in the baseline. On any failure
// the mesh is untouched (flips are applied only after full success).
[[nodiscard]] inline InPlaceOutcome63 orientInPlace63(arcmesh::Mesh& mesh,
                                                      std::uint64_t orientExtraBytesBudget)
{
    InPlaceOutcome63 res;
    res.compactDemandBytes =
        orientLowerBoundBytes63(mesh.vertices.size(), mesh.triangles.size());
    std::string budgetMsg;
    if (budgetRefused63(mesh.triangles.size(), orientExtraBytesBudget,
                        res.budgetEstimateUpperBound, budgetMsg)) {
        res.code = w56::kFailBudget;
        res.message = budgetMsg;
        return res;
    }
    SolveResult63 solved = solveOrientation63(mesh);
    res.diag = solved.diag;
    if (!solved.ok) {
        res.code = w56::mapOrientationCode(solved.code);
        res.message = solved.message + " [solver code " + solved.code + "]";
        return res;
    }
    if (solved.diag.extraBytesEstimate < 0 ||
        static_cast<std::uint64_t>(solved.diag.extraBytesEstimate) >
            res.budgetEstimateUpperBound) {
        res.code = w56::kFailBudget;
        res.message = "solver extra-bytes estimate exceeds preflight upper bound";
        return res;
    }
    if (solved.flip.size() != mesh.triangles.size()) {
        res.code = w56::kFailOrientationUnknown;
        res.message = "solver flip vector size mismatch";
        return res;
    }
    applyFlips63(mesh, solved.flip);
    res.ok = true;
    res.code = w56::kOk;
    res.message = solved.message;
    return res;
}

} // namespace w63
