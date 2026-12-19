// W56 diagnostic probe (evaluation only, isolated; read-only w.r.t. W55).
//
// Modes:
//   w56_probe q2trace   Rebuilds the frozen W55 q2 torus field exactly
//                       (centre (-0.05,0.08,0), R=0.58, r=0.23, voxel 0.048,
//                       n=62, default SampleOptions) and traces the collapse
//                       stage by stage: analytic double distance at sample
//                       centres -> stored float32 TSDF -> inside classification
//                       (value <= iso) -> crossing parameter t -> double vertex
//                       position -> float32 serialized position -> exact
//                       zero-area test. Prints aggregates over every crossing
//                       edge plus full detail for edges incident to the two
//                       suspect sample voxels (2,5,-9) and (2,5,8).
//   w56_probe fliphunt  Searches fresh scalar fields (candidate extraction)
//                       for one whose extracted mesh is misoriented before
//                       orientation and therefore needs >0 solver flips.
//                       Reports flips/misorientation per field; the scrambled
//                       analytic octahedron is included as mechanism control.
//
// No file writes except stdout (the caller redirects under D:/ARCMesh/W56-*).
#include "geometry/analytic_field.h"
#include "geometry/marching_cubes.h"
#include "geometry/mesh_audit.h"
#include "w54_orient.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace {

std::uint64_t dblBits(double v) { std::uint64_t b = 0; std::memcpy(&b, &v, sizeof(b)); return b; }
std::uint32_t fltBits(float v) { std::uint32_t b = 0; std::memcpy(&b, &v, sizeof(b)); return b; }

std::string fmtD(double v)
{
    char buf[80];
    std::snprintf(buf, sizeof(buf), "%.17g[0x%016llx]", v,
                  static_cast<unsigned long long>(dblBits(v)));
    return buf;
}
std::string fmtF(float v)
{
    char buf[80];
    std::snprintf(buf, sizeof(buf), "%.9g[0x%08x]", static_cast<double>(v),
                  static_cast<unsigned>(fltBits(v)));
    return buf;
}

// Long-double cross of float32 coordinates (probe scale: coordinates O(1);
// the production gate in w56_adapter.hpp uses a certified-exact variant).
std::array<long double, 3> crossLD(const std::array<float, 3>& a,
                                   const std::array<float, 3>& b,
                                   const std::array<float, 3>& c)
{
    const long double ux = static_cast<long double>(b[0]) - a[0];
    const long double uy = static_cast<long double>(b[1]) - a[1];
    const long double uz = static_cast<long double>(b[2]) - a[2];
    const long double vx = static_cast<long double>(c[0]) - a[0];
    const long double vy = static_cast<long double>(c[1]) - a[1];
    const long double vz = static_cast<long double>(c[2]) - a[2];
    return {uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx};
}

std::array<float, 3> toFloatPos(const arcmesh::Vec3& p)
{
    return {static_cast<float>(p.x), static_cast<float>(p.y), static_cast<float>(p.z)};
}

long long floorDivLL(long long v, long long d)
{
    long long q = v / d;
    if ((v % d != 0) && ((v < 0) != (d < 0))) --q;
    return q;
}

struct VoxelValue { std::int64_t x, y, z; double v; };

arcmesh::FusionResult buildField(const std::vector<VoxelValue>& voxels, int blockSize)
{
    arcmesh::FusionResult field;
    field.voxelSize = 1.0;
    field.blockSize = static_cast<std::uint32_t>(blockSize);
    field.truncation = 3.0;
    std::map<std::array<std::int64_t, 3>, arcmesh::FusionBlock> blocks;
    const std::int64_t b = blockSize;
    for (const auto& voxel : voxels) {
        const std::array<std::int64_t, 3> key{floorDivLL(voxel.x, b), floorDivLL(voxel.y, b),
                                              floorDivLL(voxel.z, b)};
        auto [it, inserted] = blocks.try_emplace(key);
        if (inserted) {
            it->second.key = {key[0], key[1], key[2]};
            it->second.voxels.assign(static_cast<std::size_t>(b * b * b), arcmesh::FusionVoxel{});
        }
        const std::size_t index = static_cast<std::size_t>(
            (voxel.z - key[2] * b) * b * b + (voxel.y - key[1] * b) * b + (voxel.x - key[0] * b));
        it->second.voxels[index].tsdf = static_cast<float>(voxel.v);
        it->second.voxels[index].weight = 1.0f;
    }
    for (auto& [key, block] : blocks) field.blocks.push_back(std::move(block));
    return field;
}

double tsdfAt(const arcmesh::FusionResult& field, std::int64_t vx, std::int64_t vy,
              std::int64_t vz, float& raw)
{
    const auto v = arcmesh::voxelAtCoord(field, vx, vy, vz);
    if (!v || !(v->weight > 0.0f)) { raw = 0.0f; return 0.0; }
    raw = v->tsdf;
    return static_cast<double>(v->tsdf);
}

int q2trace()
{
    const arcmesh::Vec3 centre{-0.05, 0.08, 0.0};
    const double R = 0.58, r = 0.23, vox = 0.048;
    const auto fieldFn = arcmesh::torusField(centre, R, r);
    arcmesh::SampleOptions so;
    so.voxelSize = vox; // blockSize 8, truncationVoxels 2.0 (W55 defaults)
    const auto window = arcmesh::centeredWindow(centre, 62, vox);
    const auto field = arcmesh::sampleField(fieldFn, window, so);
    const double mu = field.truncation;
    std::printf("q2trace window origin=(%lld,%lld,%lld) count=(%u,%u,%u) mu=%.17g blocks=%zu\n",
                (long long)window.origin[0], (long long)window.origin[1], (long long)window.origin[2],
                window.count[0], window.count[1], window.count[2], mu, field.blocks.size());

    const std::int64_t suspects[2][3] = {{2, 5, -9}, {2, 5, 8}};
    for (const auto& s : suspects) {
        const double cx = (static_cast<double>(s[0]) + 0.5) * vox;
        const double cy = (static_cast<double>(s[1]) + 0.5) * vox;
        const double cz = (static_cast<double>(s[2]) + 0.5) * vox;
        const double f = fieldFn(cx, cy, cz);
        float raw = 0.0f;
        const double stored = tsdfAt(field, s[0], s[1], s[2], raw);
        std::printf("SUSPECT voxel=(%lld,%lld,%lld) centre=(%.17g,%.17g,%.17g)\n",
                    (long long)s[0], (long long)s[1], (long long)s[2], cx, cy, cz);
        std::printf("  analytic_f_double=%s f_over_mu=%.17g stored_tsdf_float=%s stored_as_double=%.17g\n",
                    fmtD(f).c_str(), f / mu, fmtF(raw).c_str(), stored);
        // Incident crossing edges: suspect as lower (+axis) and as upper (-axis).
        struct Inc { std::int64_t kx, ky, kz; int axis; bool suspectIsLower; };
        std::vector<Inc> inc;
        for (int a = 0; a < 3; ++a) {
            inc.push_back({s[0], s[1], s[2], a, true});
            std::int64_t k[3] = {s[0], s[1], s[2]};
            k[a] -= 1;
            inc.push_back({k[0], k[1], k[2], a, false});
        }
        for (const auto& e : inc) {
            std::int64_t lo[3] = {e.kx, e.ky, e.kz};
            std::int64_t hi[3] = {e.kx, e.ky, e.kz};
            hi[e.axis] += 1;
            float rawLo = 0, rawHi = 0;
            const double a0 = tsdfAt(field, lo[0], lo[1], lo[2], rawLo); // iso = 0
            const double a1 = tsdfAt(field, hi[0], hi[1], hi[2], rawHi);
            const bool inLo = a0 <= 0.0, inHi = a1 <= 0.0;
            if (inLo == inHi) {
                std::printf("  edge key=(%lld,%lld,%lld,axis%d) NO-CROSSING lo=%s hi=%s\n",
                            (long long)e.kx, (long long)e.ky, (long long)e.kz, e.axis,
                            fmtF(rawLo).c_str(), fmtF(rawHi).c_str());
                continue;
            }
            const double den = a0 - a1;
            double t = den != 0.0 ? a0 / den : 0.5;
            const double tBefore = t;
            t = std::clamp(t, 0.0, 1.0);
            double coord[3] = {static_cast<double>(e.kx) + 0.5, static_cast<double>(e.ky) + 0.5,
                               static_cast<double>(e.kz) + 0.5};
            coord[e.axis] += t;
            const double px = coord[0] * vox, py = coord[1] * vox, pz = coord[2] * vox;
            std::printf("  edge key=(%lld,%lld,%lld,axis%d) suspectIsLower=%d lo_tsdf=%s hi_tsdf=%s t_raw=%.17g t=%s dbl_pos=(%.17g,%.17g,%.17g) flt_pos=(%s,%s,%s)\n",
                        (long long)e.kx, (long long)e.ky, (long long)e.kz, e.axis,
                        e.suspectIsLower ? 1 : 0, fmtF(rawLo).c_str(), fmtF(rawHi).c_str(), tBefore,
                        fmtD(t).c_str(), px, py, pz,
                        fmtF(static_cast<float>(px)).c_str(), fmtF(static_cast<float>(py)).c_str(),
                        fmtF(static_cast<float>(pz)).c_str());
        }
    }

    // Global crossing-edge aggregates over the window (replicates vertexFor math).
    // Only pairs where BOTH voxels carry evidence (weight > 0) count: unsupported
    // neighbours read as the default 0.0f in tsdfAt and would fake boundary edges.
    auto supportedTsdf = [&](std::int64_t vx, std::int64_t vy, std::int64_t vz, double& out) -> bool {
        const auto v = arcmesh::voxelAtCoord(field, vx, vy, vz);
        if (!v || !(v->weight > 0.0f)) return false;
        out = static_cast<double>(v->tsdf);
        return true;
    };
    long long crossings = 0, tZero = 0, tOne = 0, tTinyLo = 0, tTinyHi = 0;
    double minPosT = 1.0, maxPosTLow = 0.0; // smallest t in (0,1), largest t in (0,1) below etc.
    long long zeroTsdfVoxels = 0;
    for (std::uint32_t iz = 0; iz < window.count[2]; ++iz)
        for (std::uint32_t iy = 0; iy < window.count[1]; ++iy)
            for (std::uint32_t ix = 0; ix < window.count[0]; ++ix) {
                const std::int64_t vx = window.origin[0] + ix, vy = window.origin[1] + iy,
                                   vz = window.origin[2] + iz;
                double v = 0.0;
                if (!supportedTsdf(vx, vy, vz, v)) continue;
                if (v == 0.0) ++zeroTsdfVoxels;
                for (int a = 0; a < 3; ++a) {
                    std::int64_t up[3] = {vx, vy, vz};
                    up[a] += 1;
                    double vUp = 0.0;
                    if (!supportedTsdf(up[0], up[1], up[2], vUp)) continue;
                    const bool inA = v <= 0.0, inB = vUp <= 0.0;
                    if (inA == inB) continue;
                    ++crossings;
                    const double den = v - vUp;
                    double t = den != 0.0 ? v / den : 0.5;
                    t = std::clamp(t, 0.0, 1.0);
                    if (t == 0.0) ++tZero;
                    else if (t == 1.0) ++tOne;
                    else {
                        if (t < minPosT) minPosT = t;
                        if (t < 1e-9) ++tTinyLo;
                        if (1.0 - t < 1e-9) ++tTinyHi;
                        if (t > maxPosTLow && t < 1.0) maxPosTLow = t;
                    }
                }
            }
    std::printf("AGG crossings=%lld t_eq_0=%lld t_eq_1=%lld t_in_(0,1e-9)=%lld t_in_(1-1e-9,1)=%lld min_positive_t=%.17g zero_tsdf_voxels_in_window=%lld\n",
                crossings, tZero, tOne, tTinyLo, tTinyHi, minPosT, zeroTsdfVoxels);

    // Extracted mesh (W53 candidate overlay) stage trace.
    arcmesh::MarchingCubesOptions cand;
    cand.conflictLocalTriangulation = true;
    const arcmesh::Mesh mesh = arcmesh::extractSurface(field, cand);
    std::printf("MESH V=%zu F=%zu stats_degenerate=%zu conflictLoops=%zu resolved=%zu\n",
                mesh.vertices.size(), mesh.triangles.size(), mesh.stats.degenerateTriangles,
                mesh.stats.conflictLoops, mesh.stats.conflictResolvedLoops);
    // Duplicate groups: double-exact and float32-exact.
    std::map<std::array<std::uint64_t, 3>, std::vector<int>> byDouble;
    std::map<std::array<std::uint32_t, 3>, std::vector<int>> byFloat;
    for (int i = 0; i < static_cast<int>(mesh.vertices.size()); ++i) {
        const auto& p = mesh.vertices[static_cast<std::size_t>(i)].position;
        byDouble[{dblBits(p.x), dblBits(p.y), dblBits(p.z)}].push_back(i);
        const auto fp = toFloatPos(p);
        auto bits = std::array<std::uint32_t, 3>{fltBits(fp[0]), fltBits(fp[1]), fltBits(fp[2])};
        for (auto& b : bits) if (b == 0x80000000u) b = 0u; // canonicalise -0
        byFloat[bits].push_back(i);
    }
    int dblGroups = 0, fltGroups = 0;
    for (const auto& [k, idxs] : byDouble) if (idxs.size() > 1) {
        ++dblGroups;
        std::printf(" DUPDOUBLE verts=");
        for (int i : idxs) std::printf("%d,", i);
        const auto& p = mesh.vertices[static_cast<std::size_t>(idxs[0])].position;
        std::printf(" pos=(%.17g,%.17g,%.17g)\n", p.x, p.y, p.z);
    }
    for (const auto& [k, idxs] : byFloat) if (idxs.size() > 1) {
        ++fltGroups;
        std::printf(" DUPFLOAT verts=");
        for (int i : idxs) std::printf("%d,", i);
        const auto& p = mesh.vertices[static_cast<std::size_t>(idxs[0])].position;
        std::printf(" dblpos0=(%.17g,%.17g,%.17g) flt=(%s,%s,%s)\n", p.x, p.y, p.z,
                    fmtF(static_cast<float>(p.x)).c_str(), fmtF(static_cast<float>(p.y)).c_str(),
                    fmtF(static_cast<float>(p.z)).c_str());
    }
    std::printf("DUPGROUPS double=%d float=%d\n", dblGroups, fltGroups);
    // Zero-area faces in double (exact long-double cross) and in float32 coords.
    int zeroDbl = 0, zeroFlt = 0;
    for (int f = 0; f < static_cast<int>(mesh.triangles.size()); ++f) {
        const auto& t = mesh.triangles[static_cast<std::size_t>(f)];
        const auto& pa = mesh.vertices[t[0]].position;
        const auto& pb = mesh.vertices[t[1]].position;
        const auto& pc = mesh.vertices[t[2]].position;
        const long double ux = pb.x - pa.x, uy = pb.y - pa.y, uz = pb.z - pa.z;
        const long double vx = pc.x - pa.x, vy = pc.y - pa.y, vz = pc.z - pa.z;
        const long double cx = uy * vz - uz * vy, cy = uz * vx - ux * vz, cz = ux * vy - uy * vx;
        const bool zD = (cx == 0.0L && cy == 0.0L && cz == 0.0L);
        const auto fa = toFloatPos(pa), fb = toFloatPos(pb), fc = toFloatPos(pc);
        const auto cf = crossLD(fa, fb, fc);
        const bool zF = (cf[0] == 0.0L && cf[1] == 0.0L && cf[2] == 0.0L);
        if (zD) ++zeroDbl;
        if (zF) ++zeroFlt;
        if (zD || zF) {
            std::printf(" ZEROFACE face=%d tri=(%u,%u,%u) zeroDouble=%d zeroFloat=%d dbl=(%.17g,%.17g,%.17g)|(%.17g,%.17g,%.17g)|(%.17g,%.17g,%.17g)\n",
                        f, t[0], t[1], t[2], zD ? 1 : 0, zF ? 1 : 0,
                        pa.x, pa.y, pa.z, pb.x, pb.y, pb.z, pc.x, pc.y, pc.z);
        }
    }
    std::printf("ZEROFACES double=%d float=%d\n", zeroDbl, zeroFlt);
    return 0;
}

// ---- fliphunt helpers -------------------------------------------------------

arcmesh::Mesh octaMesh(bool scramble)
{
    arcmesh::Mesh m;
    const float dirs[6][3] = {{1,0,0},{-1,0,0},{0,1,0},{0,-1,0},{0,0,1},{0,0,-1}};
    for (auto& d : dirs) m.vertices.push_back({{d[0], d[1], d[2]}, {d[0], d[1], d[2]}, 1.0f});
    m.triangles = {{0,2,4},{2,1,4},{1,3,4},{3,0,4},{0,5,2},{2,5,1},{1,5,3},{3,5,0}};
    if (scramble) for (int f : {1, 4, 6}) std::swap(m.triangles[static_cast<std::size_t>(f)][1], m.triangles[static_cast<std::size_t>(f)][2]);
    return m;
}

w54::InputMesh toFloatMesh(const arcmesh::Mesh& mesh)
{
    w54::InputMesh out;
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

void huntField(const char* name, const arcmesh::FusionResult& field, bool candidate)
{
    arcmesh::MarchingCubesOptions opt;
    opt.conflictLocalTriangulation = candidate;
    arcmesh::Mesh mesh;
    try { mesh = arcmesh::extractSurface(field, opt); }
    catch (const std::exception& e) {
        std::printf("HUNT %s cand=%d THROW %s\n", name, candidate ? 1 : 0, e.what());
        return;
    }
    const auto audit = arcmesh::auditMesh(mesh);
    const auto solved = w54::solveOrientation(toFloatMesh(mesh));
    std::printf("HUNT %s cand=%d V=%zu F=%zu misBefore=%zu boundary=%zu nonman=%zu degenStats=%zu solverOk=%d code=%s flips=%d storedDisagree=%d degenFaces=%d patches=%d\n",
                name, candidate ? 1 : 0, mesh.vertices.size(), mesh.triangles.size(),
                audit.misorientedEdges, audit.boundaryEdges, audit.nonManifoldEdges,
                mesh.stats.degenerateTriangles, solved.ok ? 1 : 0, solved.code.c_str(),
                solved.ok ? solved.diag.flippedFaces : -1,
                solved.ok ? solved.diag.storedDisagreeFaces : -1,
                solved.ok ? solved.diag.degenerateFaces : -1,
                solved.ok ? solved.diag.patches : -1);
}

int fliphunt()
{
    // Mechanism control: scrambled octahedron (analytic mesh seam).
    {
        const auto m = octaMesh(true);
        const auto s = w54::solveOrientation(toFloatMesh(m));
        std::printf("HUNT analytic_scrambled_octa solverOk=%d flips=%d\n", s.ok ? 1 : 0,
                    s.ok ? s.diag.flippedFaces : -1);
    }
    auto mkOpts = [](double vox) { arcmesh::SampleOptions so; so.voxelSize = vox; return so; };
    // Coarse spheres.
    huntField("sphere_coarse_.12", arcmesh::sampleField(arcmesh::sphereField({0,0,0}, 0.82),
                    arcmesh::centeredWindow({0,0,0}, 20, 0.12), mkOpts(0.12)), true);
    huntField("sphere_coarse_.20", arcmesh::sampleField(arcmesh::sphereField({0,0,0}, 0.5),
                    arcmesh::centeredWindow({0,0,0}, 12, 0.20), mkOpts(0.20)), true);
    huntField("sphere_coarse_.20_legacy", arcmesh::sampleField(arcmesh::sphereField({0,0,0}, 0.5),
                    arcmesh::centeredWindow({0,0,0}, 12, 0.20), mkOpts(0.20)), false);
    // Boxes.
    huntField("box_.08", arcmesh::sampleField(arcmesh::boxField({0,0,0}, {0.5,0.42,0.38}),
                    arcmesh::centeredWindow({0,0,0}, 20, 0.08), mkOpts(0.08)), true);
    huntField("box_.13", arcmesh::sampleField(arcmesh::boxField({0,0,0}, {0.5,0.42,0.38}),
                    arcmesh::centeredWindow({0,0,0}, 16, 0.13), mkOpts(0.13)), true);
    // Rotated box (coordinate rotation inside the field lambda).
    {
        const double th = 0.6, cth = std::cos(th), sth = std::sin(th);
        auto rotBox = [cth, sth](double x, double y, double z) {
            const double u = cth * x + sth * y, v = -sth * x + cth * y;
            const double qx = std::fabs(u) - 0.5, qy = std::fabs(v) - 0.42, qz = std::fabs(z) - 0.38;
            const double ox = std::max(qx, 0.0), oy = std::max(qy, 0.0), oz = std::max(qz, 0.0);
            return std::sqrt(ox*ox + oy*oy + oz*oz) + std::min(std::max(qx, std::max(qy, qz)), 0.0);
        };
        huntField("rotbox_.09_cand", arcmesh::sampleField(rotBox,
                        arcmesh::centeredWindow({0,0,0}, 22, 0.09), mkOpts(0.09)), true);
        huntField("rotbox_.09_legacy", arcmesh::sampleField(rotBox,
                        arcmesh::centeredWindow({0,0,0}, 22, 0.09), mkOpts(0.09)), false);
    }
    // Cavity coarse.
    {
        auto shell = [](double x, double y, double z) {
            const double r = std::sqrt(x*x + y*y + z*z);
            return std::max(r - 0.88, 0.42 - r);
        };
        huntField("cavity_.09", arcmesh::sampleField(shell,
                        arcmesh::centeredWindow({0,0,0}, 26, 0.09), mkOpts(0.09)), true);
    }
    // Torus coarse.
    huntField("torus_.09", arcmesh::sampleField(arcmesh::torusField({0,0,0}, 0.58, 0.23),
                    arcmesh::centeredWindow({0,0,0}, 28, 0.09), mkOpts(0.09)), true);
    // Gyroid-like tri-sine level set (many ambiguous faces).
    {
        auto gyr = [](double x, double y, double z) {
            return std::sin(3.0*x) + std::sin(3.0*y) + std::sin(3.0*z);
        };
        huntField("trisine_.07_cand", arcmesh::sampleField(gyr,
                        arcmesh::centeredWindow({0,0,0}, 30, 0.07), mkOpts(0.07)), true);
        huntField("trisine_.07_legacy", arcmesh::sampleField(gyr,
                        arcmesh::centeredWindow({0,0,0}, 30, 0.07), mkOpts(0.07)), false);
    }
    // Inverted sphere (inside positive).
    {
        auto inv = [](double x, double y, double z) {
            return 0.6 - std::sqrt(x*x + y*y + z*z);
        };
        huntField("sphere_inverted_.06", arcmesh::sampleField(inv,
                        arcmesh::centeredWindow({0,0,0}, 30, 0.06), mkOpts(0.06)), true);
    }
    // Adjacent-infeasible pair (manual voxels), candidate and legacy.
    {
        const std::vector<VoxelValue> vox = {
            {0,0,0,1.4777194847734136},{0,0,1,-1.1085268928267542},
            {0,1,0,-1.238831655217267},{0,1,1,-1.3881434650124307},
            {1,0,0,-0.6731226289419825},{1,0,1,1.3837750688784998},
            {1,1,0,0.6498807813298736},{1,1,1,-1.4434618250757174},
            {2,0,0,0.836152279707909},{2,0,1,-0.9792525998701621},
            {2,1,0,-0.06415935254932915},{2,1,1,-0.542148126319999}};
        huntField("adjacent_pair_cand", buildField(vox, 4), true);
        huntField("adjacent_pair_legacy", buildField(vox, 4), false);
    }
    // Two close spheres (gap comparable to voxel).
    {
        auto two = [](double x, double y, double z) {
            const double d1 = std::sqrt((x+0.35)*(x+0.35) + y*y + z*z) - 0.3;
            const double d2 = std::sqrt((x-0.35)*(x-0.35) + y*y + z*z) - 0.3;
            return d1 < d2 ? d1 : d2;
        };
        huntField("two_close_spheres_.05", arcmesh::sampleField(two,
                        arcmesh::centeredWindow({0,0,0}, 34, 0.05), mkOpts(0.05)), true);
    }
    // Sphere with asymptotic decider off (via manual options in huntField? no: direct).
    {
        const auto f = arcmesh::sampleField(arcmesh::sphereField({0,0,0}, 0.6),
                        arcmesh::centeredWindow({0,0,0}, 18, 0.1), mkOpts(0.1));
        arcmesh::MarchingCubesOptions opt;
        opt.conflictLocalTriangulation = true;
        opt.asymptoticDecider = false;
        const arcmesh::Mesh mesh = arcmesh::extractSurface(f, opt);
        const auto audit = arcmesh::auditMesh(mesh);
        const auto s = w54::solveOrientation(toFloatMesh(mesh));
        std::printf("HUNT sphere_nodecider_cand V=%zu F=%zu misBefore=%zu solverOk=%d flips=%d degen=%d\n",
                    mesh.vertices.size(), mesh.triangles.size(), audit.misorientedEdges,
                    s.ok ? 1 : 0, s.ok ? s.diag.flippedFaces : -1, s.ok ? s.diag.degenerateFaces : -1);
    }
    return 0;
}

int fliphunt2()
{
    auto mkOpts = [](double vox) { arcmesh::SampleOptions so; so.voxelSize = vox; return so; };
    // Tiny sphere (radius ~1.3 voxels): blended normals nearly cancel.
    huntField("tiny_sphere_cand", arcmesh::sampleField(arcmesh::sphereField({0,0,0}, 0.06),
                    arcmesh::centeredWindow({0,0,0}, 10, 0.045), mkOpts(0.045)), true);
    // Thin shell (thickness ~1 voxel).
    {
        auto shell = [](double x, double y, double z) {
            const double r = std::sqrt(x*x + y*y + z*z);
            return std::max(r - 0.62, 0.55 - r);
        };
        huntField("thin_shell_cand", arcmesh::sampleField(shell,
                        arcmesh::centeredWindow({0,0,0}, 24, 0.07), mkOpts(0.07)), true);
    }
    // Observed-mode sphere (free/unknown support boundary).
    {
        arcmesh::SampleOptions so;
        so.voxelSize = 0.06;
        so.mode = arcmesh::SamplingMode::observed;
        huntField("sphere_observed_cand", arcmesh::sampleField(arcmesh::sphereField({0,0,0}, 0.6),
                        arcmesh::centeredWindow({0,0,0}, 28, 0.06), so), true);
    }
    // Sparse striped support mask over a sphere.
    {
        auto known = [](double x, double, double) {
            const long long k = static_cast<long long>(std::floor((x + 2.0) / 0.11));
            return (k % 3) != 0;
        };
        huntField("sphere_striped_mask_cand", arcmesh::sampleField(arcmesh::sphereField({0,0,0}, 0.6),
                        arcmesh::centeredWindow({0,0,0}, 28, 0.06), mkOpts(0.06), known), true);
    }
    // Hyperboloid saddle level set.
    {
        auto hyp = [](double x, double y, double z) { return x*x + y*y - z*z - 0.08; };
        huntField("hyperboloid_cand", arcmesh::sampleField(hyp,
                        arcmesh::centeredWindow({0,0,0}, 30, 0.07), mkOpts(0.07)), true);
        huntField("hyperboloid_legacy", arcmesh::sampleField(hyp,
                        arcmesh::centeredWindow({0,0,0}, 30, 0.07), mkOpts(0.07)), false);
    }
    // Cubic-flattened sphere (gradient vanishes at the surface).
    {
        auto cub = [](double x, double y, double z) {
            const double d = std::sqrt(x*x + y*y + z*z) - 0.6;
            return (d >= 0 ? 1.0 : -1.0) * d * d * d * 8.0;
        };
        huntField("sphere_cubic_cand", arcmesh::sampleField(cub,
                        arcmesh::centeredWindow({0,0,0}, 28, 0.06), mkOpts(0.06)), true);
    }
    // Thin torus (minor radius ~1 voxel).
    huntField("thin_torus_cand", arcmesh::sampleField(arcmesh::torusField({0,0,0}, 0.5, 0.07),
                    arcmesh::centeredWindow({0,0,0}, 24, 0.06), mkOpts(0.06)), true);
    // Two spheres with a sub-voxel gap, diagonal-fan split on.
    {
        auto two = [](double x, double y, double z) {
            const double d1 = std::sqrt((x+0.31)*(x+0.31) + y*y + z*z) - 0.3;
            const double d2 = std::sqrt((x-0.31)*(x-0.31) + y*y + z*z) - 0.3;
            return d1 < d2 ? d1 : d2;
        };
        const auto f = arcmesh::sampleField(two, arcmesh::centeredWindow({0,0,0}, 30, 0.05), mkOpts(0.05));
        arcmesh::MarchingCubesOptions opt;
        opt.conflictLocalTriangulation = true;
        opt.splitDiagonalEdgeFans = true;
        const arcmesh::Mesh mesh = arcmesh::extractSurface(f, opt);
        const auto audit = arcmesh::auditMesh(mesh);
        const auto s = w54::solveOrientation(toFloatMesh(mesh));
        std::printf("HUNT gap02_split_cand V=%zu F=%zu misBefore=%zu boundary=%zu nonman=%zu solverOk=%d flips=%d\n",
                    mesh.vertices.size(), mesh.triangles.size(), audit.misorientedEdges,
                    audit.boundaryEdges, audit.nonManifoldEdges, s.ok ? 1 : 0,
                    s.ok ? s.diag.flippedFaces : -1);
        huntField("gap02_cand", f, true);
    }
    // Scrambled extracted sphere through the orientation seam (mechanism):
    // flips must restore the pre-scramble directed triangles exactly.
    {
        const auto f = arcmesh::sampleField(arcmesh::sphereField({0.05,-0.02,0.01}, 0.55),
                        arcmesh::centeredWindow({0.05,-0.02,0.01}, 26, 0.055), mkOpts(0.055));
        arcmesh::MarchingCubesOptions opt;
        opt.conflictLocalTriangulation = true;
        arcmesh::Mesh mesh = arcmesh::extractSurface(f, opt);
        const auto orig = mesh.triangles;
        int scrambled = 0;
        for (std::size_t i = 0; i < mesh.triangles.size(); ++i) {
            if ((i * 2654435761u) % 5u < 2u) { std::swap(mesh.triangles[i][1], mesh.triangles[i][2]); ++scrambled; }
        }
        const auto audit = arcmesh::auditMesh(mesh);
        const auto s = w54::solveOrientation(toFloatMesh(mesh));
        const bool restored = s.ok && [&] {
            arcmesh::Mesh out = mesh;
            for (std::size_t i = 0; i < out.triangles.size(); ++i)
                if (s.flip[i]) std::swap(out.triangles[i][1], out.triangles[i][2]);
            return out.triangles == orig;
        }();
        std::printf("HUNT scrambled_extracted_sphere scrambled=%d misBefore=%zu solverOk=%d flips=%d restored=%d\n",
                    scrambled, audit.misorientedEdges, s.ok ? 1 : 0,
                    s.ok ? s.diag.flippedFaces : -1, restored ? 1 : 0);
    }
    return 0;
}

} // namespace

int main(int argc, char** argv)
{
    if (argc != 2) { std::fprintf(stderr, "usage: w56_probe <q2trace|fliphunt|fliphunt2>\n"); return 2; }
    if (std::strcmp(argv[1], "q2trace") == 0) return q2trace();
    if (std::strcmp(argv[1], "fliphunt") == 0) return fliphunt();
    if (std::strcmp(argv[1], "fliphunt2") == 0) return fliphunt2();
    std::fprintf(stderr, "bad mode\n");
    return 2;
}
