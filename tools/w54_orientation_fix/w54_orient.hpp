// W54 orientation-only repair library (evaluation only, isolated).
//
// Given an unoriented triangle mesh (positions, optional stored vertex
// normals, triangle vertex indices), find per-face flip bits x_f such that
// every interior edge (incidence exactly 2) becomes consistently directed:
// its two incident faces traverse it in opposite directions after flips.
//
// For each interior edge e=(f,g) with input directions d_f,d_g relative to
// the canonical (minVertex -> maxVertex) direction, consistency requires
//     (d_f xor x_f) != (d_g xor x_g)   <=>   x_f xor x_g = d_f xor d_g xor 1.
// This is a signed parity system on the face-adjacency (dual) graph. For
// each edge-connected patch the solution is unique up to one global flip;
// sign is chosen ONLY by supported stored-normal evidence
//     e_f = dot(geometricNormal_f, storedFaceNormal_f),
// summed over the patch under the relative assignment. Sum > 0 keeps the
// assignment, sum < 0 flips the whole patch, sum == 0 fails closed
// (zero-evidence / exact tie: no silent fallback, no output).
//
// Fail-closed diagnostics (SolveResult.ok == false, no flip output):
//   W54_FAIL_EMPTY, W54_FAIL_INDEX_RANGE, W54_FAIL_NONFINITE,
//   W54_FAIL_REPEATED_INDEX, W54_FAIL_DUPLICATE_TRIANGLE,
//   W54_FAIL_INCIDENCE_GT2, W54_FAIL_NONORIENTABLE_CONFLICT,
//   W54_FAIL_ZERO_EVIDENCE.  Check order is exactly that list order
//   (parity conflicts before evidence, per patch in canonical order).
//
// Boundary edges (incidence 1) impose no constraint. Positions, normals,
// attributes and unoriented triangle identities are never modified by this
// library; it only returns flip bits. Geometric disagreement / foldover /
// degenerate diagnostics are reported separately and never repaired.
//
// Determinism: patches are seeded from the canonically smallest face,
// adjacency is traversed in canonical neighbour order, evidence and area
// sums accumulate in canonical face order (sorted by vertex positions).
// Permuting vertex indices and/or face order (and cyclically rotating
// triangle indices) yields the identical per-face orientation map.
// Memory is O(V + F + E); see Diag.extraBytesEstimate.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace w54 {

struct InputMesh {
    std::vector<std::array<float, 3>> pos;
    std::vector<std::array<float, 3>> nrm; // empty iff !hasNormals
    bool hasNormals = false;
    std::vector<std::array<std::uint32_t, 3>> tris;
};

struct PatchDiag {
    int faces = 0;
    int interiorEdges = 0;
    int boundaryEdges = 0;
    int initiallyMisoriented = 0;
    int flippedFaces = 0;
    int evidencePosFaces = 0; // after final sign: contribution > 0
    int evidenceNegFaces = 0; // after final sign: contribution < 0
    int evidenceZeroFaces = 0; // after final sign: contribution == 0
    int unsupportedFaces = 0; // no stored normals / zero geometric / zero stored sum
    int storedDisagreeFaces = 0; // after final sign: contribution < 0
    int degenerateFaces = 0; // zero-area (geometric normal exactly zero)
    double evidenceBefore = 0.0; // patch evidence sum under relative assignment
    double evidenceAfter = 0.0; // after global sign (>= 0 on success)
    double evidenceMargin = 0.0; // |evidenceAfter| / sum|c_f|, 0 if denominator 0
    double area = 0.0;
};

struct Diag {
    int patches = 0;
    int faces = 0;
    int interiorEdges = 0;
    int boundaryEdges = 0;
    int initiallyMisoriented = 0;
    int flippedFaces = 0;
    int storedDisagreeFaces = 0;
    int degenerateFaces = 0;
    // Diagnostic only (never gated as winding): interior edges whose two
    // adjacent geometric normals (after flips) have dot < 0, i.e. the
    // surface bends by more than 90 degrees across the edge. Winding
    // consistency does not repair such foldovers.
    int sharpFoldEdgesGt90 = 0;
    double totalArea = 0.0;
    long long edgeEntries = 0;
    long long extraBytesEstimate = 0;
    std::vector<PatchDiag> patchList;
};

struct SolveResult {
    bool ok = false;
    std::string code; // "W54_OK" or a W54_FAIL_* code
    std::string message;
    std::vector<std::uint8_t> flip; // per input face, valid iff ok
    std::vector<int> patchId; // per input face, -1 when not ok (partial on fail)
    Diag diag;
};

namespace detail {

inline std::uint32_t floatBits(float v)
{
    float f = (v == 0.0f) ? 0.0f : v; // canonicalise -0.0
    std::uint32_t b = 0;
    std::memcpy(&b, &f, sizeof(b));
    return b;
}

struct PosKey {
    std::uint32_t b[3] = {0, 0, 0};
    bool operator<(const PosKey& o) const
    {
        for (int i = 0; i < 3; ++i) {
            if (b[i] != o.b[i]) return b[i] < o.b[i];
        }
        return false;
    }
    bool operator==(const PosKey& o) const { return b[0] == o.b[0] && b[1] == o.b[1] && b[2] == o.b[2]; }
};

inline PosKey posKeyOf(const std::array<float, 3>& p)
{
    return PosKey{{floatBits(p[0]), floatBits(p[1]), floatBits(p[2])}};
}

// Canonical, permutation-invariant ordering key for a face.
struct FaceKey {
    PosKey sortedPos[3]; // vertex positions sorted ascending
    PosKey directed[3]; // lexicographically smallest cyclic rotation of input winding
    int face = -1;
    bool operator<(const FaceKey& o) const
    {
        for (int i = 0; i < 3; ++i) {
            if (!(sortedPos[i] == o.sortedPos[i])) return sortedPos[i] < o.sortedPos[i];
        }
        for (int i = 0; i < 3; ++i) {
            if (!(directed[i] == o.directed[i])) return directed[i] < o.directed[i];
        }
        return face < o.face;
    }
};

inline FaceKey makeFaceKey(const InputMesh& m, int f)
{
    FaceKey k;
    k.face = f;
    PosKey p[3];
    for (int i = 0; i < 3; ++i) p[i] = posKeyOf(m.pos[m.tris[static_cast<std::size_t>(f)][static_cast<std::size_t>(i)]]);
    PosKey s[3] = {p[0], p[1], p[2]};
    std::sort(s, s + 3);
    for (int i = 0; i < 3; ++i) k.sortedPos[i] = s[i];
    // smallest cyclic rotation of (p0,p1,p2)
    int best = 0;
    for (int r = 1; r < 3; ++r) {
        bool less = false, greater = false;
        for (int i = 0; i < 3; ++i) {
            const PosKey& a = p[(r + i) % 3];
            const PosKey& b = p[(best + i) % 3];
            if (a == b) continue;
            less = a < b;
            greater = b < a;
            break;
        }
        if (less && !greater) best = r;
    }
    for (int i = 0; i < 3; ++i) k.directed[i] = p[(best + i) % 3];
    return k;
}

inline double kahanSum(const std::vector<double>& terms)
{
    double sum = 0.0, comp = 0.0;
    for (double t : terms) {
        const double y = t - comp;
        const double next = sum + y;
        comp = (next - sum) - y;
        sum = next;
    }
    return sum;
}

struct EdgeKeyPos {
    PosKey lo, hi;
    bool operator<(const EdgeKeyPos& o) const
    {
        if (!(lo == o.lo)) return lo < o.lo;
        return hi < o.hi;
    }
};

inline std::string fmtPos(const std::array<float, 3>& p)
{
    char buf[128];
    std::snprintf(buf, sizeof(buf), "(%.9g,%.9g,%.9g)", static_cast<double>(p[0]),
                  static_cast<double>(p[1]), static_cast<double>(p[2]));
    return std::string(buf);
}

} // namespace detail

inline SolveResult solveOrientation(const InputMesh& mesh)
{
    using namespace detail;
    SolveResult res;
    const int F = static_cast<int>(mesh.tris.size());
    const int V = static_cast<int>(mesh.pos.size());

    auto fail = [&](const char* code, const std::string& message) {
        res.ok = false;
        res.code = code;
        res.message = message;
        res.flip.clear();
        return res;
    };

    if (F == 0) return fail("W54_FAIL_EMPTY", "mesh has no triangles");
    if (mesh.hasNormals && mesh.nrm.size() != mesh.pos.size())
        return fail("W54_FAIL_NONFINITE", "stored normals count does not match vertices");

    // index range
    for (int f = 0; f < F; ++f) {
        for (int i = 0; i < 3; ++i) {
            if (mesh.tris[static_cast<std::size_t>(f)][static_cast<std::size_t>(i)] >=
                static_cast<std::uint32_t>(V))
                return fail("W54_FAIL_INDEX_RANGE",
                            "triangle " + std::to_string(f) + " references vertex outside range");
        }
    }
    // finiteness (positions, and normals when present)
    for (int v = 0; v < V; ++v) {
        for (int i = 0; i < 3; ++i) {
            if (!std::isfinite(mesh.pos[static_cast<std::size_t>(v)][static_cast<std::size_t>(i)]))
                return fail("W54_FAIL_NONFINITE",
                            "non-finite position at " + fmtPos(mesh.pos[static_cast<std::size_t>(v)]));
            if (mesh.hasNormals &&
                !std::isfinite(mesh.nrm[static_cast<std::size_t>(v)][static_cast<std::size_t>(i)]))
                return fail("W54_FAIL_NONFINITE",
                            "non-finite stored normal at " + fmtPos(mesh.pos[static_cast<std::size_t>(v)]));
        }
    }
    // repeated index inside a triangle
    {
        int offender = -1;
        for (int f = 0; f < F; ++f) {
            const auto& t = mesh.tris[static_cast<std::size_t>(f)];
            if (t[0] == t[1] || t[1] == t[2] || t[0] == t[2]) { offender = f; break; }
        }
        if (offender >= 0)
            return fail("W54_FAIL_REPEATED_INDEX",
                        "triangle with repeated vertex index at face " + std::to_string(offender));
    }
    // duplicate unoriented triangles (sorted index triple)
    {
        std::vector<std::pair<std::array<std::uint32_t, 3>, int>> sorted;
        sorted.reserve(static_cast<std::size_t>(F));
        for (int f = 0; f < F; ++f) {
            auto t = mesh.tris[static_cast<std::size_t>(f)];
            std::sort(t.begin(), t.end());
            sorted.emplace_back(t, f);
        }
        std::sort(sorted.begin(), sorted.end());
        for (int i = 1; i < F; ++i) {
            if (sorted[static_cast<std::size_t>(i)].first == sorted[static_cast<std::size_t>(i - 1)].first) {
                const auto& t = sorted[static_cast<std::size_t>(i)].first;
                return fail("W54_FAIL_DUPLICATE_TRIANGLE",
                            "duplicate unoriented triangle (" + std::to_string(t[0]) + "," +
                                std::to_string(t[1]) + "," + std::to_string(t[2]) + ")");
            }
        }
    }

    // Canonical face order / ranks.
    std::vector<FaceKey> faceKeys;
    faceKeys.reserve(static_cast<std::size_t>(F));
    for (int f = 0; f < F; ++f) faceKeys.push_back(makeFaceKey(mesh, f));
    std::vector<int> canonicalOrder(static_cast<std::size_t>(F));
    std::iota(canonicalOrder.begin(), canonicalOrder.end(), 0);
    std::sort(canonicalOrder.begin(), canonicalOrder.end(),
              [&](int a, int b) { return faceKeys[static_cast<std::size_t>(a)] < faceKeys[static_cast<std::size_t>(b)]; });
    std::vector<int> faceRank(static_cast<std::size_t>(F), -1);
    for (int r = 0; r < F; ++r) faceRank[static_cast<std::size_t>(canonicalOrder[static_cast<std::size_t>(r)])] = r;

    // Edge incidence.
    struct EdgeRec {
        std::uint32_t lo = 0, hi = 0;
        int faceA = -1, faceB = -1, faceC = -1; // first three incident faces
        bool dirA = false, dirB = false; // dirX: traversal lo->hi ?
        int count = 0;
    };
    std::unordered_map<std::uint64_t, EdgeRec> edgeMap;
    edgeMap.reserve(static_cast<std::size_t>(F) * 2);
    for (int f = 0; f < F; ++f) {
        const auto& t = mesh.tris[static_cast<std::size_t>(f)];
        for (int k = 0; k < 3; ++k) {
            const std::uint32_t x = t[static_cast<std::size_t>(k)];
            const std::uint32_t y = t[static_cast<std::size_t>((k + 1) % 3)];
            const std::uint32_t lo = std::min(x, y), hi = std::max(x, y);
            const std::uint64_t key = (static_cast<std::uint64_t>(lo) << 32) | hi;
            auto [it, inserted] = edgeMap.try_emplace(key);
            EdgeRec& e = it->second;
            if (inserted) { e.lo = lo; e.hi = hi; }
            const bool fwd = (x < y);
            if (e.count == 0) { e.faceA = f; e.dirA = fwd; }
            else if (e.count == 1) { e.faceB = f; e.dirB = fwd; }
            else if (e.count == 2) { e.faceC = f; }
            ++e.count;
        }
    }
    std::vector<EdgeRec> edges;
    edges.reserve(edgeMap.size());
    for (auto& kv : edgeMap) edges.push_back(kv.second);
    edgeMap.clear();
    edgeMap.rehash(0);
    res.diag.edgeEntries = static_cast<long long>(edges.size());

    // incidence > 2: fail closed, canonically sorted offenders.
    {
        std::vector<const EdgeRec*> bad;
        for (const auto& e : edges) if (e.count > 2) bad.push_back(&e);
        if (!bad.empty()) {
            std::sort(bad.begin(), bad.end(), [&](const EdgeRec* a, const EdgeRec* b) {
                const EdgeKeyPos ka{posKeyOf(mesh.pos[a->lo]), posKeyOf(mesh.pos[a->hi])};
                const EdgeKeyPos kb{posKeyOf(mesh.pos[b->lo]), posKeyOf(mesh.pos[b->hi])};
                return ka < kb;
            });
            std::string msg = "non-manifold edge incidence>2 count=" + std::to_string(bad.size()) + " first=";
            const EdgeRec* e = bad[0];
            msg += fmtPos(mesh.pos[e->lo]) + "-" + fmtPos(mesh.pos[e->hi]) +
                   " incidence=" + std::to_string(e->count);
            return fail("W54_FAIL_INCIDENCE_GT2", msg);
        }
    }

    // Sort edges canonically (endpoint positions, then face ranks).
    std::sort(edges.begin(), edges.end(), [&](const EdgeRec& a, const EdgeRec& b) {
        const EdgeKeyPos ka{posKeyOf(mesh.pos[a.lo]), posKeyOf(mesh.pos[a.hi])};
        const EdgeKeyPos kb{posKeyOf(mesh.pos[b.lo]), posKeyOf(mesh.pos[b.hi])};
        if (ka < kb) return true;
        if (kb < ka) return false;
        const int ra = (a.faceB >= 0) ? faceRank[static_cast<std::size_t>(a.faceB)] : -1;
        const int rb = (b.faceB >= 0) ? faceRank[static_cast<std::size_t>(b.faceB)] : -1;
        return ra < rb;
    });

    // Face adjacency from interior edges only.
    std::vector<std::vector<std::pair<int, int>>> adj(static_cast<std::size_t>(F));
    std::vector<std::uint8_t> relFlip(static_cast<std::size_t>(F), 0);
    std::vector<int> patchId(static_cast<std::size_t>(F), -1);
    Diag diag;
    diag.faces = F;

    // Per-face geometric normal (double, input winding) and evidence.
    std::vector<std::array<double, 3>> geom(static_cast<std::size_t>(F));
    std::vector<double> evidence(static_cast<std::size_t>(F), 0.0);
    std::vector<std::uint8_t> unsupported(static_cast<std::size_t>(F), 0);
    for (int f = 0; f < F; ++f) {
        const auto& t = mesh.tris[static_cast<std::size_t>(f)];
        const auto& pa = mesh.pos[t[0]];
        const auto& pb = mesh.pos[t[1]];
        const auto& pc = mesh.pos[t[2]];
        const double ux = pb[0] - pa[0], uy = pb[1] - pa[1], uz = pb[2] - pa[2];
        const double vx = pc[0] - pa[0], vy = pc[1] - pa[1], vz = pc[2] - pa[2];
        geom[static_cast<std::size_t>(f)] = {uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx};
        bool sup = true;
        if (!mesh.hasNormals) sup = false;
        double sx = 0, sy = 0, sz = 0;
        if (mesh.hasNormals) {
            for (int i = 0; i < 3; ++i) {
                sx += mesh.nrm[t[static_cast<std::size_t>(i)]][0];
                sy += mesh.nrm[t[static_cast<std::size_t>(i)]][1];
                sz += mesh.nrm[t[static_cast<std::size_t>(i)]][2];
            }
            if (sx == 0.0 && sy == 0.0 && sz == 0.0) sup = false;
        }
        const auto& g = geom[static_cast<std::size_t>(f)];
        if (g[0] == 0.0 && g[1] == 0.0 && g[2] == 0.0) sup = false;
        unsupported[static_cast<std::size_t>(f)] = sup ? 0 : 1;
        evidence[static_cast<std::size_t>(f)] = sup ? (g[0] * sx + g[1] * sy + g[2] * sz) : 0.0;
    }

    // Build adjacency; count boundary/interior and initial misorientation.
    for (const auto& e : edges) {
        if (e.count == 1) { ++diag.boundaryEdges; continue; }
        // count == 2 here ( >2 already failed )
        ++diag.interiorEdges;
        const int need = (e.dirA == e.dirB) ? 1 : 0; // xA xor xB
        if (need == 1) ++diag.initiallyMisoriented;
        adj[static_cast<std::size_t>(e.faceA)].emplace_back(e.faceB, need);
        adj[static_cast<std::size_t>(e.faceB)].emplace_back(e.faceA, need);
    }
    for (int f = 0; f < F; ++f) {
        auto& nbrs = adj[static_cast<std::size_t>(f)];
        std::sort(nbrs.begin(), nbrs.end(), [&](const std::pair<int,int>& a, const std::pair<int,int>& b) {
            return faceRank[static_cast<std::size_t>(a.first)] < faceRank[static_cast<std::size_t>(b.first)];
        });
    }

    std::vector<std::uint8_t> finalFlip(static_cast<std::size_t>(F), 0);
    std::vector<int> component;
    component.reserve(1024);
    std::vector<int> stack;

    for (int seedRank = 0; seedRank < F; ++seedRank) {
        const int seed = canonicalOrder[static_cast<std::size_t>(seedRank)];
        if (patchId[static_cast<std::size_t>(seed)] >= 0) continue;
        const int patchIdx = diag.patches;
        component.clear();
        stack.clear();
        stack.push_back(seed);
        patchId[static_cast<std::size_t>(seed)] = patchIdx;
        relFlip[static_cast<std::size_t>(seed)] = 0;
        std::vector<int> conflictEdges; // edge index into edges[] is not kept; store face pairs
        std::vector<std::pair<int,int>> conflictFaces;
        // BFS with canonical neighbour order (adjacency pre-sorted).
        std::size_t head = 0;
        // Use stack as queue in discovery order for determinism.
        std::vector<int> queue;
        queue.push_back(seed);
        while (head < queue.size()) {
            const int u = queue[head++];
            component.push_back(u);
            for (const auto& [v, need] : adj[static_cast<std::size_t>(u)]) {
                const int required = relFlip[static_cast<std::size_t>(u)] ^ need;
                if (patchId[static_cast<std::size_t>(v)] < 0) {
                    patchId[static_cast<std::size_t>(v)] = patchIdx;
                    relFlip[static_cast<std::size_t>(v)] = static_cast<std::uint8_t>(required);
                    queue.push_back(v);
                } else if (patchId[static_cast<std::size_t>(v)] == patchIdx) {
                    if (relFlip[static_cast<std::size_t>(v)] != required) {
                        int a = std::min(u, v), b = std::max(u, v);
                        conflictFaces.emplace_back(a, b);
                    }
                }
            }
        }
        PatchDiag pd;
        pd.faces = static_cast<int>(component.size());
        (void)stack;
        if (!conflictFaces.empty()) {
            std::sort(conflictFaces.begin(), conflictFaces.end(), [&](const std::pair<int,int>& a, const std::pair<int,int>& b){
                const int ra = faceRank[static_cast<std::size_t>(a.first)], rb = faceRank[static_cast<std::size_t>(a.second)];
                const int rc = faceRank[static_cast<std::size_t>(b.first)], rd = faceRank[static_cast<std::size_t>(b.second)];
                if (ra != rc) return ra < rc;
                return rb < rd;
            });
            conflictFaces.erase(std::unique(conflictFaces.begin(), conflictFaces.end()), conflictFaces.end());
            std::string msg = "nonorientable/conflicting parity in patch " + std::to_string(patchIdx) +
                              " faces=" + std::to_string(pd.faces) +
                              " conflictEdges=" + std::to_string(conflictFaces.size()) + " firstFaces=" +
                              std::to_string(conflictFaces[0].first) + "," + std::to_string(conflictFaces[0].second) +
                              " firstFaceSortedPos=";
            const auto& fk = faceKeys[static_cast<std::size_t>(conflictFaces[0].first)];
            // report positions of the first conflict face (sorted triple, as floats via mesh)
            const auto& t = mesh.tris[static_cast<std::size_t>(conflictFaces[0].first)];
            (void)fk;
            msg += fmtPos(mesh.pos[t[0]]) + ";" + fmtPos(mesh.pos[t[1]]) + ";" + fmtPos(mesh.pos[t[2]]);
            res.patchId = patchId;
            res.diag = diag;
            return fail("W54_FAIL_NONORIENTABLE_CONFLICT", msg);
        }

        // Patch edge counts (each interior edge counted once via face sum/2).
        long long twiceInterior = 0;
        for (int u : component) twiceInterior += static_cast<long long>(adj[static_cast<std::size_t>(u)].size());
        pd.interiorEdges = static_cast<int>(twiceInterior / 2);
        // boundary edges: patch faces' edges with count 1.
        {
            // Count via component faces and edge map would need the map; edges
            // vector is sorted canonically, not indexed by face. Recompute by
            // scanning faces' sides against a hash set is O(F log F) overall
            // if done per patch naively over all edges; instead count boundary
            // sides per face using adjacency degree: sides = 3*faces, interior
            // sides = 2*interiorEdges, boundary = sides - interior sides.
            pd.boundaryEdges = 3 * pd.faces - 2 * pd.interiorEdges;
        }
        // initially misoriented inside patch: sum over faces of incident need==1 / 2.
        {
            long long twice = 0;
            for (int u : component)
                for (const auto& pr : adj[static_cast<std::size_t>(u)]) twice += pr.second;
            pd.initiallyMisoriented = static_cast<int>(twice / 2);
        }

        // Evidence under relative assignment, summed in canonical face order.
        std::vector<int> ordered = component;
        std::sort(ordered.begin(), ordered.end(), [&](int a, int b){
            return faceRank[static_cast<std::size_t>(a)] < faceRank[static_cast<std::size_t>(b)];
        });
        std::vector<double> terms;
        terms.reserve(ordered.size());
        std::vector<double> absTerms;
        absTerms.reserve(ordered.size());
        for (int u : ordered) {
            const double c = relFlip[static_cast<std::size_t>(u)] ? -evidence[static_cast<std::size_t>(u)] : evidence[static_cast<std::size_t>(u)];
            terms.push_back(c);
            absTerms.push_back(std::fabs(c));
        }
        const double sumBefore = kahanSum(terms);
        const double sumAbs = kahanSum(absTerms);
        pd.evidenceBefore = sumBefore;
        if (sumBefore == 0.0) {
            int pos = 0, neg = 0, zero = 0, unsup = 0;
            for (int u : ordered) {
                const double c = relFlip[static_cast<std::size_t>(u)] ? -evidence[static_cast<std::size_t>(u)] : evidence[static_cast<std::size_t>(u)];
                if (unsupported[static_cast<std::size_t>(u)]) ++unsup;
                if (c > 0) ++pos; else if (c < 0) ++neg; else ++zero;
            }
            std::string msg = "zero/tied stored-normal evidence in patch " + std::to_string(patchIdx) +
                              " faces=" + std::to_string(pd.faces) +
                              " posFaces=" + std::to_string(pos) +
                              " negFaces=" + std::to_string(neg) +
                              " zeroFaces=" + std::to_string(zero) +
                              " unsupportedFaces=" + std::to_string(unsup) +
                              (mesh.hasNormals ? "" : " (mesh has no stored normals)") ;
            res.patchId = patchId;
            res.diag = diag;
            res.diag.patchList.push_back(pd);
            return fail("W54_FAIL_ZERO_EVIDENCE", msg);
        }
        const bool flipAll = sumBefore < 0.0;
        pd.evidenceAfter = flipAll ? -sumBefore : sumBefore;
        pd.evidenceMargin = (sumAbs > 0.0) ? (std::fabs(sumBefore) / sumAbs) : 0.0;
        // Canonical-order area sum.
        {
            std::vector<double> areas;
            areas.reserve(ordered.size());
            for (int u : ordered) {
                const auto& g = geom[static_cast<std::size_t>(u)];
                areas.push_back(0.5 * std::sqrt(g[0]*g[0] + g[1]*g[1] + g[2]*g[2]));
            }
            pd.area = kahanSum(areas);
        }
        for (int u : ordered) {
            const std::uint8_t xf = static_cast<std::uint8_t>(relFlip[static_cast<std::size_t>(u)] ^ (flipAll ? 1 : 0));
            finalFlip[static_cast<std::size_t>(u)] = xf;
            if (xf) ++pd.flippedFaces;
            const double c = xf ? -evidence[static_cast<std::size_t>(u)] : evidence[static_cast<std::size_t>(u)];
            if (unsupported[static_cast<std::size_t>(u)]) ++pd.unsupportedFaces;
            if (c > 0) ++pd.evidencePosFaces;
            else if (c < 0) ++pd.evidenceNegFaces;
            else ++pd.evidenceZeroFaces;
            if (c < 0) ++pd.storedDisagreeFaces;
            const auto& g = geom[static_cast<std::size_t>(u)];
            if (g[0] == 0.0 && g[1] == 0.0 && g[2] == 0.0) ++pd.degenerateFaces;
        }
        diag.patchList.push_back(pd);
        ++diag.patches;
    }

    diag.flippedFaces = 0;
    diag.storedDisagreeFaces = 0;
    diag.degenerateFaces = 0;
    {
        std::vector<double> areas;
        areas.reserve(canonicalOrder.size());
        for (int f : canonicalOrder) {
            if (finalFlip[static_cast<std::size_t>(f)]) ++diag.flippedFaces;
            const auto& pd = diag.patchList[static_cast<std::size_t>(patchId[static_cast<std::size_t>(f)])];
            (void)pd;
            const auto& g = geom[static_cast<std::size_t>(f)];
            areas.push_back(0.5 * std::sqrt(g[0]*g[0] + g[1]*g[1] + g[2]*g[2]));
            if (g[0] == 0.0 && g[1] == 0.0 && g[2] == 0.0) ++diag.degenerateFaces;
            const double c = finalFlip[static_cast<std::size_t>(f)] ? -evidence[static_cast<std::size_t>(f)] : evidence[static_cast<std::size_t>(f)];
            if (c < 0) ++diag.storedDisagreeFaces;
        }
        diag.totalArea = kahanSum(areas);
    }
    diag.initiallyMisoriented = 0;
    for (const auto& pd : diag.patchList) diag.initiallyMisoriented += pd.initiallyMisoriented;
    // Sharp-fold diagnostic over interior edges (after flips).
    for (const auto& e : edges) {
        if (e.count != 2) continue;
        const auto& ga = geom[static_cast<std::size_t>(e.faceA)];
        const auto& gb = geom[static_cast<std::size_t>(e.faceB)];
        const double sa = finalFlip[static_cast<std::size_t>(e.faceA)] ? -1.0 : 1.0;
        const double sb = finalFlip[static_cast<std::size_t>(e.faceB)] ? -1.0 : 1.0;
        const double dot = sa * sb * (ga[0]*gb[0] + ga[1]*gb[1] + ga[2]*gb[2]);
        const bool aDeg = (ga[0] == 0.0 && ga[1] == 0.0 && ga[2] == 0.0);
        const bool bDeg = (gb[0] == 0.0 && gb[1] == 0.0 && gb[2] == 0.0);
        if (!aDeg && !bDeg && dot < 0.0) ++diag.sharpFoldEdgesGt90;
    }

    // Logical extra-bytes estimate (bounded O(F+E) structures retained
    // during the solve): face keys 72 B/face, ranks/order/patch/evidence/
    // geometry/flip arrays, adjacency vectors + entries, edge records.
    const long long adjEntries = static_cast<long long>(diag.interiorEdges) * 2;
    diag.extraBytesEstimate =
        static_cast<long long>(F) * (72 + 4 + 4 + 4 + 8 + 24 + 1 + 1) // keys,rank,order,patchId,evidence(double),geom norm(3*8),flip,unsupported(approx combined)
        + static_cast<long long>(F) * 24 // vector<...> adjacency object per face
        + adjEntries * 8 // (int,int) entries
        + diag.edgeEntries * 32; // edge records (padded estimate)

    res.ok = true;
    res.code = "W54_OK";
    res.message = "orientation solved per edge-connected patch";
    res.flip = std::move(finalFlip);
    res.patchId = patchId;
    res.diag = std::move(diag);
    return res;
}

} // namespace w54
