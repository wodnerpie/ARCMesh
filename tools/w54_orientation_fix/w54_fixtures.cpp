// W54 fresh analytic fixture generator (evaluation only).
// Usage: w54_fixtures <outDir>
// Writes PLY fixtures (binary_little_endian, x y z nx ny nz confidence)
// with deterministic pseudo-random winding scrambles, plus manifest.txt.
// Analytic fields (also independently reimplemented in w54_audit.py):
//  f1_sphere        unit sphere at origin (icosphere, subdiv 2)
//  f2_two_spheres   spheres c=(-1.3,0,0) r=0.7 and c=(1.2,0.2,0) r=0.35
//  f3_cavity        outer sphere r=1.2 outward + inner sphere r=0.6 cavity
//                   (stored normals inward, expected winding inward)
//  f4_open_sheet    paraboloid z=0.25(x^2+y^2) grid on [-1,1]^2, field
//                   F=z-0.25(x^2+y^2), gradient (-0.5x,-0.5y,1)
//  f5_torus         torus R=0.8 r=0.3
//  f6_mobius_fail   Moebius strip (expect W54_FAIL_NONORIENTABLE_CONFLICT)
//  f7_incidence_fail three triangles sharing one edge (expect INCIDENCE_GT2)
//  f8_zero_fail     octahedron with all-zero stored normals (expect ZERO_EVIDENCE)
//  f9_mixed_sphere  unit sphere, stored normals negated for vertices x>0.7
//  f10_pinch        two octahedra (r=1.5, centres x=-/+1.5) sharing one vertex
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace {
using V3 = std::array<float, 3>;
using Tri = std::array<std::uint32_t, 3>;
struct Mesh {
    std::vector<V3> pos;
    std::vector<V3> nrm;
    std::vector<Tri> tris;
};

double len3(const std::array<double,3>& a) { return std::sqrt(a[0]*a[0]+a[1]*a[1]+a[2]*a[2]); }

struct Lcg {
    std::uint64_t s;
    explicit Lcg(std::uint64_t seed) : s(seed) {}
    std::uint32_t next() { s = s * 6364136223846793005ULL + 1442695040888963407ULL; return static_cast<std::uint32_t>(s >> 33); }
};

void scramble(Mesh& m, std::uint64_t seed)
{
    Lcg rng(seed);
    bool any = false;
    for (std::size_t i = 0; i < m.tris.size(); ++i) {
        if (rng.next() % 100 < 35) { std::swap(m.tris[i][1], m.tris[i][2]); any = true; }
    }
    if (!any && !m.tris.empty()) std::swap(m.tris[0][1], m.tris[0][2]);
}

bool writePly(const std::string& path, const Mesh& m)
{
    std::ofstream os(path, std::ios::binary);
    if (!os) return false;
    char hdr[1024];
    const int hn = std::snprintf(hdr, sizeof(hdr),
        "ply\nformat binary_little_endian 1.0\ncomment W54 analytic fixture\n"
        "element vertex %zu\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float nx\nproperty float ny\nproperty float nz\n"
        "property float confidence\n"
        "element face %zu\n"
        "property list uchar uint vertex_indices\nend_header\n",
        m.pos.size(), m.tris.size());
    os.write(hdr, hn);
    const float conf = 1.0f;
    for (std::size_t i = 0; i < m.pos.size(); ++i) {
        const float rec[7] = {m.pos[i][0], m.pos[i][1], m.pos[i][2], m.nrm[i][0], m.nrm[i][1], m.nrm[i][2], conf};
        os.write(reinterpret_cast<const char*>(rec), sizeof(rec));
    }
    for (auto& t : m.tris) {
        const unsigned char cnt = 3;
        os.write(reinterpret_cast<const char*>(&cnt), 1);
        os.write(reinterpret_cast<const char*>(t.data()), 12);
    }
    return static_cast<bool>(os);
}

void appendMesh(Mesh& dst, const Mesh& src)
{
    const std::uint32_t off = static_cast<std::uint32_t>(dst.pos.size());
    dst.pos.insert(dst.pos.end(), src.pos.begin(), src.pos.end());
    dst.nrm.insert(dst.nrm.end(), src.nrm.begin(), src.nrm.end());
    for (auto t : src.tris) dst.tris.push_back({t[0]+off, t[1]+off, t[2]+off});
}

// Icosphere via brute-force convex triples, then midpoint subdivision.
Mesh icosphere(const std::array<double,3>& center, double radius, int subdiv, bool inwardNormals, bool inwardWinding)
{
    const double t = (1.0 + std::sqrt(5.0)) / 2.0;
    std::vector<std::array<double,3>> raw = {
        {-1,t,0},{1,t,0},{-1,-t,0},{1,-t,0},{0,-1,t},{0,1,t},
        {0,-1,-t},{0,1,-t},{t,0,-1},{t,0,1},{-t,0,-1},{-t,0,1}};
    for (auto& p : raw) {
        const double l = len3(p);
        p = {p[0]/l, p[1]/l, p[2]/l};
    }
    std::vector<Tri> faces;
    const int n = 12;
    for (int i = 0; i < n; ++i) for (int j = i+1; j < n; ++j) for (int k = j+1; k < n; ++k) {
        std::array<double,3> a = raw[static_cast<std::size_t>(i)], b = raw[static_cast<std::size_t>(j)], c = raw[static_cast<std::size_t>(k)];
        std::array<double,3> u = {b[0]-a[0], b[1]-a[1], b[2]-a[2]};
        std::array<double,3> v = {c[0]-a[0], c[1]-a[1], c[2]-a[2]};
        std::array<double,3> nn = {u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0]};
        std::array<double,3> cen = {(a[0]+b[0]+c[0])/3, (a[1]+b[1]+c[1])/3, (a[2]+b[2]+c[2])/3};
        int jj = j, kk = k;
        if (nn[0]*cen[0] + nn[1]*cen[1] + nn[2]*cen[2] < 0) {
            std::swap(jj, kk);
            nn = {-nn[0], -nn[1], -nn[2]};
        }
        bool hull = true;
        for (int q = 0; q < n; ++q) {
            if (q == i || q == j || q == k) continue;
            const auto& p = raw[static_cast<std::size_t>(q)];
            const double d = nn[0]*(p[0]-a[0]) + nn[1]*(p[1]-a[1]) + nn[2]*(p[2]-a[2]);
            if (d > 1e-9) { hull = false; break; }
        }
        if (hull) faces.push_back({static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(jj), static_cast<std::uint32_t>(kk)});
    }
    std::vector<std::array<double,3>> verts = raw;
    for (int s = 0; s < subdiv; ++s) {
        std::map<std::pair<std::uint32_t,std::uint32_t>, std::uint32_t> mid;
        auto midpoint = [&](std::uint32_t a, std::uint32_t b) {
            const auto key = std::make_pair(std::min(a,b), std::max(a,b));
            auto it = mid.find(key);
            if (it != mid.end()) return it->second;
            const auto& pa = verts[a]; const auto& pb = verts[b];
            std::array<double,3> mp = {(pa[0]+pb[0])/2, (pa[1]+pb[1])/2, (pa[2]+pb[2])/2};
            const double l = len3(mp);
            mp = {mp[0]/l, mp[1]/l, mp[2]/l};
            const std::uint32_t id = static_cast<std::uint32_t>(verts.size());
            verts.push_back(mp);
            mid[key] = id;
            return id;
        };
        std::vector<Tri> nf;
        for (auto& f : faces) {
            const std::uint32_t a = f[0], b = f[1], c = f[2];
            const std::uint32_t ab = midpoint(a,b), bc = midpoint(b,c), ca = midpoint(c,a);
            nf.push_back({a, ab, ca});
            nf.push_back({b, bc, ab});
            nf.push_back({c, ca, bc});
            nf.push_back({ab, bc, ca});
        }
        faces = std::move(nf);
    }
    Mesh m;
    const double sgn = inwardNormals ? -1.0 : 1.0;
    for (auto& p : verts) {
        m.pos.push_back({static_cast<float>(center[0] + radius * p[0]),
                         static_cast<float>(center[1] + radius * p[1]),
                         static_cast<float>(center[2] + radius * p[2])});
        m.nrm.push_back({static_cast<float>(sgn * p[0]), static_cast<float>(sgn * p[1]), static_cast<float>(sgn * p[2])});
    }
    for (auto f : faces) {
        if (inwardWinding) std::swap(f[1], f[2]);
        m.tris.push_back(f);
    }
    return m;
}

Mesh octaMesh(const std::array<float,3>& center, float r)
{
    Mesh m;
    const float dirs[6][3] = {{1,0,0},{-1,0,0},{0,1,0},{0,-1,0},{0,0,1},{0,0,-1}};
    for (auto& d : dirs) {
        m.pos.push_back({center[0] + r*d[0], center[1] + r*d[1], center[2] + r*d[2]});
        m.nrm.push_back({d[0], d[1], d[2]});
    }
    m.tris = {{0,2,4},{2,1,4},{1,3,4},{3,0,4},{0,5,2},{2,5,1},{1,5,3},{3,5,0}};
    return m;
}

int emit(const std::string& dir, const std::string& name, Mesh m, std::uint64_t seed, bool doScramble)
{
    if (doScramble) scramble(m, seed);
    const std::string path = dir + "/" + name + ".ply";
    const bool ok = writePly(path, m);
    std::cout << "FIXTURE name=" << name << " file=" << path << " V=" << m.pos.size() << " F=" << m.tris.size()
              << " wrote=" << (ok ? 1 : 0) << "\n";
    return ok ? 0 : 1;
}

} // namespace

int main(int argc, char** argv)
{
    if (argc != 2) { std::cerr << "usage: w54_fixtures <outDir>\n"; return 2; }
    const std::string dir = argv[1];
    int rc = 0;

    rc |= emit(dir, "f1_sphere", icosphere({0,0,0}, 1.0, 2, false, false), 12345, true);
    {
        Mesh m;
        appendMesh(m, icosphere({-1.3,0,0}, 0.7, 2, false, false));
        appendMesh(m, icosphere({1.2,0.2,0}, 0.35, 2, false, false));
        rc |= emit(dir, "f2_two_spheres", std::move(m), 22222, true);
    }
    {
        Mesh m;
        appendMesh(m, icosphere({0,0,0}, 1.2, 2, false, false));
        appendMesh(m, icosphere({0,0,0}, 0.6, 2, true, true));
        rc |= emit(dir, "f3_cavity", std::move(m), 33333, true);
    }
    {
        Mesh m;
        const int GN = 13;
        for (int j = 0; j < GN; ++j)
            for (int i = 0; i < GN; ++i) {
                const double x = -1.0 + 2.0 * i / (GN - 1);
                const double y = -1.0 + 2.0 * j / (GN - 1);
                const double z = 0.25 * (x*x + y*y);
                m.pos.push_back({static_cast<float>(x), static_cast<float>(y), static_cast<float>(z)});
                const double gx = -0.5 * x, gy = -0.5 * y, gz = 1.0;
                const double l = std::sqrt(gx*gx+gy*gy+gz*gz);
                m.nrm.push_back({static_cast<float>(gx/l), static_cast<float>(gy/l), static_cast<float>(gz/l)});
            }
        auto idx = [&](int i, int j){ return static_cast<std::uint32_t>(j * GN + i); };
        for (int j = 0; j < GN - 1; ++j)
            for (int i = 0; i < GN - 1; ++i) {
                m.tris.push_back({idx(i,j), idx(i+1,j), idx(i+1,j+1)});
                m.tris.push_back({idx(i,j), idx(i+1,j+1), idx(i,j+1)});
            }
        rc |= emit(dir, "f4_open_sheet", std::move(m), 44444, true);
    }
    {
        Mesh m;
        const double R = 0.8, rr = 0.3;
        const int NU = 28, NV = 14;
        const double PI = 3.14159265358979323846;
        for (int i = 0; i < NU; ++i) {
            const double u = 2 * PI * i / NU;
            for (int j = 0; j < NV; ++j) {
                const double v = 2 * PI * j / NV;
                const double cx = (R + rr * std::cos(v)) * std::cos(u);
                const double cy = (R + rr * std::cos(v)) * std::sin(u);
                const double cz = rr * std::sin(v);
                m.pos.push_back({static_cast<float>(cx), static_cast<float>(cy), static_cast<float>(cz)});
                m.nrm.push_back({static_cast<float>(std::cos(v)*std::cos(u)), static_cast<float>(std::cos(v)*std::sin(u)), static_cast<float>(std::sin(v))});
            }
        }
        auto P = [&](int i, int j){ return static_cast<std::uint32_t>(((i % NU + NU) % NU) * NV + ((j % NV + NV) % NV)); };
        for (int i = 0; i < NU; ++i)
            for (int j = 0; j < NV; ++j) {
                const std::uint32_t a = P(i,j), b = P(i+1,j), c = P(i+1,j+1), d = P(i,j+1);
                m.tris.push_back({a, b, c});
                m.tris.push_back({a, c, d});
            }
        rc |= emit(dir, "f5_torus", std::move(m), 55555, true);
    }
    {
        Mesh m;
        const int N = 20;
        const double PI = 3.14159265358979323846;
        for (int i = 0; i < N; ++i) {
            const double u = 2 * PI * i / N;
            const double cu = std::cos(u), su = std::sin(u), hu = u / 2;
            const double dx = std::cos(hu) * cu, dy = std::cos(hu) * su, dz = std::sin(hu);
            m.pos.push_back({static_cast<float>(cu - 0.3*dx), static_cast<float>(su - 0.3*dy), static_cast<float>(-0.3*dz)});
            m.pos.push_back({static_cast<float>(cu + 0.3*dx), static_cast<float>(su + 0.3*dy), static_cast<float>(0.3*dz)});
            m.nrm.push_back({static_cast<float>(dx), static_cast<float>(dy), static_cast<float>(dz)});
            m.nrm.push_back({static_cast<float>(dx), static_cast<float>(dy), static_cast<float>(dz)});
        }
        auto A = [&](int i){ return static_cast<std::uint32_t>(2*i); };
        auto B = [&](int i){ return static_cast<std::uint32_t>(2*i+1); };
        for (int i = 0; i < N - 1; ++i) {
            m.tris.push_back({A(i), B(i), B(i+1)});
            m.tris.push_back({A(i), B(i+1), A(i+1)});
        }
        m.tris.push_back({A(N-1), B(N-1), A(0)});
        m.tris.push_back({A(N-1), A(0), B(0)});
        rc |= emit(dir, "f6_mobius_fail", std::move(m), 66666, true);
    }
    {
        Mesh m;
        m.pos = {{0,0,0},{1,0,0},{0,1,0},{0,0,1},{1,1,1}};
        m.nrm.assign(5, {0,0,1});
        m.tris = {{0,1,2},{1,0,3},{0,1,4}};
        rc |= emit(dir, "f7_incidence_fail", std::move(m), 77777, false);
    }
    {
        Mesh m = octaMesh({0,0,0}, 1.0f);
        for (auto& n : m.nrm) n = {0,0,0};
        rc |= emit(dir, "f8_zero_fail", std::move(m), 88888, true);
    }
    {
        Mesh m = icosphere({0,0,0}, 1.0, 2, false, false);
        for (std::size_t i = 0; i < m.pos.size(); ++i) {
            if (m.pos[i][0] > 0.7f) { m.nrm[i] = {-m.nrm[i][0], -m.nrm[i][1], -m.nrm[i][2]}; }
        }
        rc |= emit(dir, "f9_mixed_sphere", std::move(m), 99999, true);
    }
    {
        Mesh a = octaMesh({-1.5f,0,0}, 1.5f);
        Mesh b = octaMesh({1.5f,0,0}, 1.5f);
        Mesh m;
        m.pos = a.pos; m.nrm = a.nrm; m.nrm[0] = {0,0,0};
        std::map<std::uint32_t, std::uint32_t> bmap;
        bmap[1] = 0;
        for (std::uint32_t i = 0; i < 6; ++i) {
            if (i == 1) continue;
            bmap[i] = static_cast<std::uint32_t>(m.pos.size());
            m.pos.push_back(b.pos[i]);
            m.nrm.push_back(b.nrm[i]);
        }
        m.tris = a.tris;
        for (auto t : b.tris) m.tris.push_back({bmap[t[0]], bmap[t[1]], bmap[t[2]]});
        rc |= emit(dir, "f10_pinch", std::move(m), 101010, true);
    }

    std::ofstream man(dir + "/manifest.txt");
    man << "f1_sphere success\nf2_two_spheres success\nf3_cavity success\nf4_open_sheet success\n"
           "f5_torus success\nf6_mobius_fail W54_FAIL_NONORIENTABLE_CONFLICT\n"
           "f7_incidence_fail W54_FAIL_INCIDENCE_GT2\nf8_zero_fail W54_FAIL_ZERO_EVIDENCE\n"
           "f9_mixed_sphere success\nf10_pinch success\n";
    std::cout << "FIXTURES DONE rc=" << rc << "\n";
    return rc == 0 ? 0 : 1;
}
