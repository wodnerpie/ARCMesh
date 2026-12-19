// W54 analytic tests (evaluation only). Exit 0 iff all checks pass.
#include "w54_orient.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace {

int failures = 0;
int checks = 0;
void check(bool ok, const std::string& label)
{
    ++checks;
    std::cout << (ok ? "PASS " : "FAIL ") << label << "\n";
    if (!ok) ++failures;
}

using Tri = std::array<std::uint32_t, 3>;
using V3 = std::array<float, 3>;

std::array<double, 3> sub3(const V3& a, const V3& b)
{
    return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}
std::array<double, 3> cross3(const std::array<double, 3>& a, const std::array<double, 3>& b)
{
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
double dot3(const std::array<double, 3>& a, const std::array<double, 3>& b)
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

void flipFace(w54::InputMesh& m, int f)
{
    std::swap(m.tris[static_cast<std::size_t>(f)][1], m.tris[static_cast<std::size_t>(f)][2]);
}
void scramble(w54::InputMesh& m, const std::vector<int>& faces)
{
    for (int f : faces) flipFace(m, f);
}

// directed cyclic-normalised triple (smallest index first) as a set member
Tri canonDir(Tri t)
{
    int best = 0;
    for (int i = 1; i < 3; ++i) if (t[static_cast<std::size_t>(i)] < t[static_cast<std::size_t>(best)]) best = i;
    return {t[static_cast<std::size_t>(best)], t[static_cast<std::size_t>((best + 1) % 3)], t[static_cast<std::size_t>((best + 2) % 3)]};
}

std::set<Tri> directedSet(const std::vector<Tri>& tris)
{
    std::set<Tri> s;
    for (auto t : tris) s.insert(canonDir(t));
    return s;
}

std::vector<Tri> applied(const w54::InputMesh& m, const std::vector<std::uint8_t>& flips)
{
    std::vector<Tri> out = m.tris;
    for (std::size_t i = 0; i < out.size(); ++i)
        if (flips[i]) std::swap(out[i][1], out[i][2]);
    return out;
}

int misorientedCount(const std::vector<Tri>& tris)
{
    std::map<std::pair<std::uint32_t, std::uint32_t>, std::vector<bool>> inc;
    for (auto& t : tris) {
        for (int k = 0; k < 3; ++k) {
            std::uint32_t x = t[static_cast<std::size_t>(k)], y = t[static_cast<std::size_t>((k + 1) % 3)];
            inc[{std::min(x, y), std::max(x, y)}].push_back(x < y);
        }
    }
    int n = 0;
    for (auto& kv : inc) {
        const auto& v = kv.second;
        if (v.size() == 2 && v[0] == v[1]) ++n;
    }
    return n;
}

// Octahedron template (outward). Vertices: +X,-X,+Y,-Y,+Z,-Z.
struct Octa {
    w54::InputMesh mesh;
    std::vector<Tri> expected; // outward template, local indices
};
Octa makeOcta(const V3& center, float r, bool inwardNormals)
{
    Octa o;
    const float dirs[6][3] = {{1,0,0},{-1,0,0},{0,1,0},{0,-1,0},{0,0,1},{0,0,-1}};
    for (auto& d : dirs) {
        o.mesh.pos.push_back({center[0] + r * d[0], center[1] + r * d[1], center[2] + r * d[2]});
        const float s = inwardNormals ? -1.0f : 1.0f;
        o.mesh.nrm.push_back({s * d[0], s * d[1], s * d[2]});
    }
    o.mesh.hasNormals = true;
    o.expected = {{0,2,4},{2,1,4},{1,3,4},{3,0,4},{0,5,2},{2,5,1},{1,5,3},{3,5,0}};
    o.mesh.tris = o.expected;
    return o;
}

w54::InputMesh combine(const w54::InputMesh& a, const w54::InputMesh& b, bool /*unused*/)
{
    w54::InputMesh m;
    m.pos = a.pos; m.pos.insert(m.pos.end(), b.pos.begin(), b.pos.end());
    m.nrm = a.nrm; m.nrm.insert(m.nrm.end(), b.nrm.begin(), b.nrm.end());
    m.hasNormals = a.hasNormals && b.hasNormals;
    m.tris = a.tris;
    const std::uint32_t off = static_cast<std::uint32_t>(a.pos.size());
    for (auto t : b.tris) m.tris.push_back({t[0] + off, t[1] + off, t[2] + off});
    return m;
}

std::vector<Tri> offsetTris(const std::vector<Tri>& in, std::uint32_t off, bool reverse)
{
    std::vector<Tri> out;
    for (auto t : in) {
        Tri u{t[0] + off, t[1] + off, t[2] + off};
        if (reverse) std::swap(u[1], u[2]);
        out.push_back(u);
    }
    return out;
}

bool matchesExpected(const w54::InputMesh& scrambled, const w54::SolveResult& r, const std::vector<Tri>& expected)
{
    if (!r.ok) return false;
    return directedSet(applied(scrambled, r.flip)) == directedSet(expected);
}

std::array<double, 3> geomNormal(const w54::InputMesh& m, const Tri& t)
{
    return cross3(sub3(m.pos[t[1]], m.pos[t[0]]), sub3(m.pos[t[2]], m.pos[t[0]]));
}

void setNormalsFromGeometry(w54::InputMesh& m)
{
    m.nrm.assign(m.pos.size(), {0, 0, 0});
    for (auto& t : m.tris) {
        auto g = geomNormal(m, t);
        for (int i = 0; i < 3; ++i) {
            auto& n = m.nrm[t[static_cast<std::size_t>(i)]];
            n[0] += static_cast<float>(g[0]); n[1] += static_cast<float>(g[1]); n[2] += static_cast<float>(g[2]);
        }
    }
    for (auto& n : m.nrm) {
        const double len = std::sqrt(n[0]*n[0] + n[1]*n[1] + n[2]*n[2]);
        if (len > 0) { n[0] = static_cast<float>(n[0]/len); n[1] = static_cast<float>(n[1]/len); n[2] = static_cast<float>(n[2]/len); }
    }
    m.hasNormals = true;
}

std::string posStr(const V3& p)
{
    char buf[96];
    std::snprintf(buf, sizeof(buf), "%.9g,%.9g,%.9g", p[0], p[1], p[2]);
    return buf;
}
} // namespace

int main()
{
    // T1 closed octahedron, scrambled -> outward restored, 0 misoriented.
    {
        auto o = makeOcta({0,0,0}, 1.0f, false);
        auto scrambled = o.mesh;
        scramble(scrambled, {0, 2, 5, 7});
        auto r = w54::solveOrientation(scrambled);
        std::cout << "T1 code=" << r.code << " misBefore=" << r.diag.initiallyMisoriented
                  << " flips=" << r.diag.flippedFaces << " patches=" << r.diag.patches << "\n";
        check(r.ok && matchesExpected(scrambled, r, o.expected), "T1 octahedron restored outward");
        check(r.ok && misorientedCount(applied(scrambled, r.flip)) == 0, "T1 zero misoriented after fix");
        check(r.ok && r.diag.patches == 1 && r.diag.boundaryEdges == 0, "T1 single closed patch, no boundary");
    }

    // T2 inner cavity: outer outward + inner inward, independent signs.
    {
        auto outer = makeOcta({0,0,0}, 2.0f, false);
        auto inner = makeOcta({0,0,0}, 1.0f, true); // normals inward; expected = reversed
        auto mesh = combine(outer.mesh, inner.mesh, false);
        mesh.tris = outer.mesh.tris;
        const std::uint32_t off = static_cast<std::uint32_t>(outer.mesh.pos.size());
        for (auto t : inner.mesh.tris) mesh.tris.push_back({t[0]+off, t[1]+off, t[2]+off});
        std::vector<Tri> expected = outer.expected;
        auto innerExp = offsetTris(inner.expected, off, true);
        expected.insert(expected.end(), innerExp.begin(), innerExp.end());
        auto scrambled = mesh;
        scramble(scrambled, {1, 4, 9, 12, 14});
        auto r = w54::solveOrientation(scrambled);
        std::cout << "T2 code=" << r.code << " patches=" << r.diag.patches << "\n";
        check(r.ok && r.diag.patches == 2, "T2 cavity: two patches");
        check(matchesExpected(scrambled, r, expected), "T2 cavity: outer outward, inner inward restored");
        // Independent analytic check: gradient of shell field.
        bool analytic = false;
        if (r.ok) {
            analytic = true;
            auto out = applied(scrambled, r.flip);
            for (auto& t : out) {
                double cen[3] = {0,0,0};
                for (int i = 0; i < 3; ++i) for (int k = 0; k < 3; ++k) cen[k] += scrambled.pos[t[static_cast<std::size_t>(i)]][static_cast<std::size_t>(k)] / 3.0;
                const double rad = std::sqrt(cen[0]*cen[0]+cen[1]*cen[1]+cen[2]*cen[2]);
                const double s = rad > 0.85 ? 1.0 : -1.0; // outer centroid radius ~1.155, inner ~0.577
                auto g = geomNormal(scrambled, t);
                const double d = s * (g[0]*cen[0] + g[1]*cen[1] + g[2]*cen[2]);
                if (!(d > 0)) analytic = false;
            }
        }
        check(analytic, "T2 cavity: analytic gradient sign correct on every face");
    }

    // T3 disconnected pieces with opposite base assignments.
    {
        auto a = makeOcta({-3,0,0}, 1.0f, false);
        auto b = makeOcta({3,0,0}, 0.5f, false);
        auto mesh = combine(a.mesh, b.mesh, false);
        std::vector<Tri> expected = a.expected;
        auto be = offsetTris(b.expected, 6, false);
        expected.insert(expected.end(), be.begin(), be.end());
        auto scrambled = mesh;
        // Flip ALL of piece B (globally inverted base) plus some of A.
        scramble(scrambled, {8,9,10,11,12,13,14,15, 0, 3});
        auto r = w54::solveOrientation(scrambled);
        std::cout << "T3 code=" << r.code << " patches=" << r.diag.patches << "\n";
        check(r.ok && r.diag.patches == 2 && matchesExpected(scrambled, r, expected),
              "T3 disconnected pieces: per-patch signs independent, both outward");
    }

    // T4 open sheet: boundary preserved, upward restored.
    {
        w54::InputMesh m;
        const int GN = 4;
        for (int j = 0; j < GN; ++j)
            for (int i = 0; i < GN; ++i) {
                m.pos.push_back({static_cast<float>(i) * 0.5f, static_cast<float>(j) * 0.5f, 0.0f});
                m.nrm.push_back({0, 0, 1});
            }
        m.hasNormals = true;
        auto idx = [&](int i, int j){ return static_cast<std::uint32_t>(j * GN + i); };
        std::vector<Tri> expected;
        for (int j = 0; j < GN - 1; ++j)
            for (int i = 0; i < GN - 1; ++i) {
                expected.push_back({idx(i,j), idx(i+1,j), idx(i+1,j+1)});
                expected.push_back({idx(i,j), idx(i+1,j+1), idx(i,j+1)});
            }
        m.tris = expected;
        auto scrambled = m;
        scramble(scrambled, {0, 5, 11, 17});
        // boundary edge set of input template
        auto boundarySet = [](const std::vector<Tri>& tris) {
            std::map<std::pair<std::uint32_t,std::uint32_t>, int> cnt;
            for (auto& t : tris) for (int k = 0; k < 3; ++k) {
                std::uint32_t x = t[static_cast<std::size_t>(k)], y = t[static_cast<std::size_t>((k+1)%3)];
                cnt[{std::min(x,y), std::max(x,y)}]++;
            }
            std::set<std::pair<std::uint32_t,std::uint32_t>> s;
            for (auto& kv : cnt) if (kv.second == 1) s.insert(kv.first);
            return s;
        };
        auto r = w54::solveOrientation(scrambled);
        std::cout << "T4 code=" << r.code << " boundary=" << r.diag.boundaryEdges << " patches=" << r.diag.patches << "\n";
        check(r.ok && matchesExpected(scrambled, r, expected), "T4 open sheet restored upward");
        check(r.ok && r.diag.boundaryEdges == 12, "T4 open sheet: 12 boundary edges (4x4 grid perimeter)");
        check(r.ok && boundarySet(applied(scrambled, r.flip)) == boundarySet(expected),
              "T4 open sheet: boundary edge set exactly preserved");
        check(r.ok && misorientedCount(applied(scrambled, r.flip)) == 0, "T4 zero misoriented");
    }

    // T5 mixed local normals: minority of vertex normals flipped inward.
    {
        auto o = makeOcta({0,0,0}, 1.0f, false);
        // Flip stored normals of vertices 0 (+X) and 4 (+Z) inward.
        o.mesh.nrm[0] = {-1, 0, 0};
        o.mesh.nrm[4] = {0, 0, -1};
        auto scrambled = o.mesh;
        scramble(scrambled, {1, 6});
        auto r = w54::solveOrientation(scrambled);
        std::cout << "T5 code=" << r.code << " disagree=" << r.diag.storedDisagreeFaces
                  << " margin=" << (r.diag.patchList.empty() ? -1.0 : r.diag.patchList[0].evidenceMargin) << "\n";
        check(r.ok && matchesExpected(scrambled, r, o.expected), "T5 mixed normals: majority evidence still picks outward");
        check(r.ok && r.diag.storedDisagreeFaces > 0, "T5 mixed normals: disagreement reported separately (>0)");
    }

    // T6 pinch: two octahedra sharing exactly one vertex index.
    {
        auto a = makeOcta({-1.5f,0,0}, 1.5f, false);
        auto b = makeOcta({1.5f,0,0}, 1.5f, false);
        // A vertex 0 (+X) at origin; B vertex 1 (-X) at origin. Merge B1 -> A0.
        w54::InputMesh m;
        m.pos = a.mesh.pos; m.nrm = a.mesh.nrm;
        m.nrm[0] = {0,0,0}; // shared vertex: neutral evidence
        m.hasNormals = true;
        const std::uint32_t aOff = 0;
        (void)aOff;
        // B vertices except index1 appended; map oldB -> new index
        std::map<std::uint32_t, std::uint32_t> bmap;
        bmap[1] = 0; // shared
        for (std::uint32_t i = 0; i < 6; ++i) {
            if (i == 1) continue;
            bmap[i] = static_cast<std::uint32_t>(m.pos.size());
            m.pos.push_back(b.mesh.pos[i]);
            m.nrm.push_back(b.mesh.nrm[i]);
        }
        m.tris = a.expected;
        std::vector<Tri> expected = a.expected;
        for (auto t : b.expected) {
            Tri u{bmap[t[0]], bmap[t[1]], bmap[t[2]]};
            m.tris.push_back(u);
            expected.push_back(u);
        }
        auto scrambled = m;
        scramble(scrambled, {2, 10, 13});
        auto r = w54::solveOrientation(scrambled);
        std::cout << "T6 code=" << r.code << " patches=" << r.diag.patches << "\n";
        check(r.ok && r.diag.patches == 2, "T6 pinch: vertex-sharing pieces are two edge-patches");
        check(matchesExpected(scrambled, r, expected), "T6 pinch: both pieces restored outward independently");
    }

    // T7 Moebius strip: nonorientable -> fail closed.
    {
        w54::InputMesh m;
        const int N = 16;
        const double PI = 3.14159265358979323846;
        for (int i = 0; i < N; ++i) {
            const double u = 2 * PI * i / N;
            const double cu = std::cos(u), su = std::sin(u);
            const double hu = u / 2;
            const double dx = std::cos(hu) * cu, dy = std::cos(hu) * su, dz = std::sin(hu);
            const double cx = cu, cy = su;
            m.pos.push_back({static_cast<float>(cx - 0.3 * dx), static_cast<float>(cy - 0.3 * dy), static_cast<float>(-0.3 * dz)});
            m.pos.push_back({static_cast<float>(cx + 0.3 * dx), static_cast<float>(cy + 0.3 * dy), static_cast<float>(0.3 * dz)});
            m.nrm.push_back({static_cast<float>(dx), static_cast<float>(dy), static_cast<float>(dz)});
            m.nrm.push_back({static_cast<float>(dx), static_cast<float>(dy), static_cast<float>(dz)});
        }
        m.hasNormals = true;
        auto A = [&](int i){ return static_cast<std::uint32_t>(2 * i); };
        auto B = [&](int i){ return static_cast<std::uint32_t>(2 * i + 1); };
        for (int i = 0; i < N - 1; ++i) {
            m.tris.push_back({A(i), B(i), B(i+1)});
            m.tris.push_back({A(i), B(i+1), A(i+1)});
        }
        // closing quad with twist: corners (A_last, B_last, A_0, B_0);
        // the B rail continues into A_0 (half-twist identification).
        m.tris.push_back({A(N-1), B(N-1), A(0)});
        m.tris.push_back({A(N-1), A(0), B(0)});
        auto scrambled = m;
        scramble(scrambled, {0, 5});
        auto r = w54::solveOrientation(scrambled);
        std::cout << "T7 code=" << r.code << " msg=" << r.message << "\n";
        check(!r.ok && r.code == "W54_FAIL_NONORIENTABLE_CONFLICT" && r.flip.empty(),
              "T7 Moebius: fail-closed NONORIENTABLE, no flips emitted");
    }

    // T8 incidence > 2 -> fail closed.
    {
        w54::InputMesh m;
        m.pos = {{0,0,0},{1,0,0},{0,1,0},{0,0,1},{1,1,1}};
        m.nrm.assign(5, {0,0,1});
        m.hasNormals = true;
        m.tris = {{0,1,2},{1,0,3},{0,1,4}};
        auto r = w54::solveOrientation(m);
        std::cout << "T8 code=" << r.code << "\n";
        check(!r.ok && r.code == "W54_FAIL_INCIDENCE_GT2", "T8 incidence>2 fail-closed");
    }

    // T9 zero evidence (all-zero normals; and no-normals variant).
    {
        auto o = makeOcta({0,0,0}, 1.0f, false);
        auto m1 = o.mesh;
        for (auto& n : m1.nrm) n = {0,0,0};
        auto r1 = w54::solveOrientation(m1);
        w54::InputMesh m2;
        m2.pos = o.mesh.pos; m2.tris = o.mesh.tris; m2.hasNormals = false;
        auto r2 = w54::solveOrientation(m2);
        std::cout << "T9 codes=" << r1.code << "," << r2.code << "\n";
        check(!r1.ok && r1.code == "W54_FAIL_ZERO_EVIDENCE", "T9 all-zero normals fail-closed ZERO_EVIDENCE");
        check(!r2.ok && r2.code == "W54_FAIL_ZERO_EVIDENCE", "T9 missing normals fail-closed ZERO_EVIDENCE");
    }

    // T10 permutation determinism on the cavity mesh.
    {
        auto outer = makeOcta({0,0,0}, 2.0f, false);
        auto inner = makeOcta({0,0,0}, 1.0f, true);
        auto mesh = combine(outer.mesh, inner.mesh, false);
        mesh.tris = outer.mesh.tris;
        const std::uint32_t off = 6;
        for (auto t : inner.mesh.tris) mesh.tris.push_back({t[0]+off, t[1]+off, t[2]+off});
        auto scrambled = mesh;
        scramble(scrambled, {1, 4, 9, 12});
        auto r1 = w54::solveOrientation(scrambled);

        // Permute vertices, shuffle faces, rotate triangle indices.
        w54::InputMesh pm;
        const int V = static_cast<int>(scrambled.pos.size());
        std::vector<int> vperm(static_cast<std::size_t>(V));
        for (int i = 0; i < V; ++i) vperm[static_cast<std::size_t>(i)] = (i * 5 + 3) % V; // permutation of 0..V-1? V=12, gcd(5,12)=1 yes
        std::vector<int> vinv(static_cast<std::size_t>(V));
        for (int i = 0; i < V; ++i) vinv[static_cast<std::size_t>(vperm[static_cast<std::size_t>(i)])] = i;
        // pm vertex j holds old vertex vperm[j]
        for (int j = 0; j < V; ++j) {
            pm.pos.push_back(scrambled.pos[static_cast<std::size_t>(vperm[static_cast<std::size_t>(j)])]);
            pm.nrm.push_back(scrambled.nrm[static_cast<std::size_t>(vperm[static_cast<std::size_t>(j)])]);
        }
        pm.hasNormals = true;
        const int F = static_cast<int>(scrambled.tris.size());
        std::vector<int> forder(static_cast<std::size_t>(F));
        for (int i = 0; i < F; ++i) forder[static_cast<std::size_t>(i)] = (i * 7 + 2) % F; // gcd(7,16)=1
        for (int nf = 0; nf < F; ++nf) {
            const int of = forder[static_cast<std::size_t>(nf)];
            auto t = scrambled.tris[static_cast<std::size_t>(of)];
            Tri u{static_cast<std::uint32_t>(vinv[t[0]]), static_cast<std::uint32_t>(vinv[t[1]]), static_cast<std::uint32_t>(vinv[t[2]])};
            const int rot = of % 3;
            Tri w{u[static_cast<std::size_t>(rot)], u[static_cast<std::size_t>((rot+1)%3)], u[static_cast<std::size_t>((rot+2)%3)]};
            pm.tris.push_back(w);
        }
        auto r2 = w54::solveOrientation(pm);
        auto orientMap = [](const w54::InputMesh& m, const std::vector<std::uint8_t>& flips) {
            std::map<std::string, std::string> mp;
            auto out = applied(m, flips);
            for (auto& t : out) {
                std::array<V3, 3> ps = {m.pos[t[0]], m.pos[t[1]], m.pos[t[2]]};
                std::array<V3, 3> sp = ps;
                std::sort(sp.begin(), sp.end());
                std::string key = posStr(sp[0]) + ";" + posStr(sp[1]) + ";" + posStr(sp[2]);
                // normalised directed: rotate so lexicographically smallest position first
                int best = 0;
                for (int i = 1; i < 3; ++i) if (posStr(ps[static_cast<std::size_t>(i)]) < posStr(ps[static_cast<std::size_t>(best)])) best = i;
                std::string val = posStr(ps[static_cast<std::size_t>(best)]) + ";" +
                                  posStr(ps[static_cast<std::size_t>((best+1)%3)]) + ";" +
                                  posStr(ps[static_cast<std::size_t>((best+2)%3)]);
                mp[key] = val;
            }
            return mp;
        };
        bool same = r1.ok && r2.ok && orientMap(scrambled, r1.flip) == orientMap(pm, r2.flip) &&
                    r1.diag.flippedFaces == r2.diag.flippedFaces;
        std::cout << "T10 ok1=" << r1.ok << " ok2=" << r2.ok << " flips=" << r1.diag.flippedFaces << "/" << r2.diag.flippedFaces << "\n";
        check(same, "T10 permutation determinism: identical orientation map under vertex/face permutation");
    }

    // T11 degenerate face reported separately; winding still solved.
    {
        w54::InputMesh m;
        m.pos = {{0,0,0},{1,0,0},{2,0,0},{1,1,0}};
        m.nrm.assign(4, {0,0,1});
        m.hasNormals = true;
        m.tris = {{0,1,2},{0,2,3}}; // first degenerate (collinear), shared edge 0-2
        auto scrambled = m;
        flipFace(scrambled, 1);
        auto r = w54::solveOrientation(scrambled);
        std::cout << "T11 code=" << r.code << " degenerate=" << r.diag.degenerateFaces << "\n";
        check(r.ok && r.diag.degenerateFaces == 1, "T11 degenerate face counted, solve still succeeds");
        check(r.ok && misorientedCount(applied(scrambled, r.flip)) == 0, "T11 zero misoriented");
    }

    // T12 bent strip: sharp-fold diagnostic >0 while winding is consistent.
    {
        w54::InputMesh m;
        // hinge along Y at x=0; left point (-1,y,0); right point folded back-up.
        const float xs[3] = {-1.0f, 0.0f, -0.5f};
        const float zs[3] = {0.0f, 0.0f, 0.8660254f};
        for (int j = 0; j < 2; ++j)
            for (int i = 0; i < 3; ++i) m.pos.push_back({xs[i], static_cast<float>(j), zs[i]});
        auto idx = [&](int i, int j){ return static_cast<std::uint32_t>(j * 3 + i); };
        m.tris = {{idx(0,0), idx(1,0), idx(1,1)}, {idx(0,0), idx(1,1), idx(0,1)},
                  {idx(1,0), idx(2,0), idx(2,1)}, {idx(1,0), idx(2,1), idx(1,1)}};
        setNormalsFromGeometry(m);
        auto scrambled = m;
        flipFace(scrambled, 2);
        auto r = w54::solveOrientation(scrambled);
        std::cout << "T12 code=" << r.code << " sharpFold=" << r.diag.sharpFoldEdgesGt90 << "\n";
        check(r.ok && misorientedCount(applied(scrambled, r.flip)) == 0, "T12 bent strip winding solved");
        check(r.ok && r.diag.sharpFoldEdgesGt90 > 0, "T12 foldover/sharp-edge diagnostic reported (>0), not repaired");
    }

    // T13 duplicate and repeated-index fail-closed.
    {
        auto o = makeOcta({0,0,0}, 1.0f, false);
        auto dup = o.mesh;
        dup.tris.push_back(dup.tris[0]);
        auto rd = w54::solveOrientation(dup);
        auto rep = o.mesh;
        rep.tris[0] = {0, 0, 4};
        auto rr = w54::solveOrientation(rep);
        std::cout << "T13 codes=" << rd.code << "," << rr.code << "\n";
        check(!rd.ok && rd.code == "W54_FAIL_DUPLICATE_TRIANGLE", "T13 duplicate triangle fail-closed");
        check(!rr.ok && rr.code == "W54_FAIL_REPEATED_INDEX", "T13 repeated index fail-closed");
    }

    std::cout << "checks=" << checks << " failures=" << failures << "\n";
    std::cout << (failures == 0 ? "ALL PASS\n" : "FAILURES\n");
    return failures == 0 ? 0 : 1;
}
