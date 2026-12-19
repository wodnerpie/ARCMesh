// W64 isolated audit probe (evaluation only).
//
// Generates fresh synthetic meshes (dev w64d* pre-freeze, prospective
// w64p* only in the single frozen prospective run) and measures
// arcmesh::auditMesh (the TU linked into this binary: baseline
// src/geometry/mesh_audit.cpp in stage-1 dev, tools/w64_mesh_audit.cpp
// in the prospective build) against an embedded renamed transcription
// of the baseline algorithm (w64ref::auditMeshRef, identical logic).
// A counting global operator new records requested-byte live peaks
// inside a snapshot window around each audit call (audit-only peak).
// Whole-process PeakPrivateUsage is reported separately.
// Modes:
//   w64_probe audit <spec> <base|cand|both> <reps>
//   w64_probe genfield <spec> --gen-out <path>  (AMTS v1, CREATE_NEW)
#include "geometry/analytic_field.h"
#include "geometry/marching_cubes.h"
#include "geometry/mesh_audit.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <map>
#include <new>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#define NOMINMAX
#include <windows.h>
#include <psapi.h>

// ---- Counting global operator new (requested bytes) -------------------------
namespace {
long long g_liveBytes = 0;
long long g_windowBase = 0;
long long g_windowPeakDelta = 0;
bool g_windowActive = false;

void allocNote(std::size_t n)
{
    g_liveBytes += static_cast<long long>(n);
    if (g_windowActive) {
        const long long d = g_liveBytes - g_windowBase;
        if (d > g_windowPeakDelta) g_windowPeakDelta = d;
    }
}
void allocForget(std::size_t n) { g_liveBytes -= static_cast<long long>(n); }
} // namespace

void* operator new(std::size_t n)
{
    constexpr std::size_t kHeader = 16;
    const std::size_t want = n == 0 ? 1 : n;
    void* raw = std::malloc(want + kHeader);
    if (raw == nullptr) throw std::bad_alloc();
    *static_cast<std::size_t*>(raw) = n;
    allocNote(n);
    return static_cast<char*>(raw) + kHeader;
}
void* operator new[](std::size_t n) { return operator new(n); }
void operator delete(void* p) noexcept
{
    if (p == nullptr) return;
    void* raw = static_cast<char*>(p) - 16;
    allocForget(*static_cast<const std::size_t*>(raw));
    std::free(raw);
}
void operator delete[](void* p) noexcept { operator delete(p); }
void operator delete(void* p, std::size_t) noexcept { operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { operator delete(p); }

namespace {

void windowBegin()
{
    g_windowBase = g_liveBytes;
    g_windowPeakDelta = 0;
    g_windowActive = true;
}
void windowEnd(long long& peakDelta, long long& afterDelta)
{
    peakDelta = g_windowPeakDelta;
    afterDelta = g_liveBytes - g_windowBase;
    g_windowActive = false;
}

std::pair<std::size_t, std::size_t> memoryUsage()
{
    PROCESS_MEMORY_COUNTERS_EX counters{};
    counters.cb = sizeof(counters);
    if (!GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&counters),
                              sizeof(counters))) {
        return {0, 0};
    }
    return {static_cast<std::size_t>(counters.PeakPagefileUsage),
            static_cast<std::size_t>(counters.PeakWorkingSetSize)};
}

std::uint64_t fnvMix(std::uint64_t h, std::uint64_t v)
{
    for (int i = 0; i < 8; ++i) {
        h ^= static_cast<std::uint8_t>(v & 0xffu);
        h *= 1099511628211ull;
        v >>= 8;
    }
    return h;
}

// ---- Embedded baseline oracle (renamed verbatim baseline logic) -------------
namespace w64ref {
class DisjointSets {
public:
    explicit DisjointSets(std::size_t count) : parent_(count), rank_(count, 0)
    {
        for (std::size_t index = 0; index < count; ++index) {
            parent_[index] = static_cast<std::uint32_t>(index);
        }
    }
    [[nodiscard]] std::uint32_t find(std::uint32_t value)
    {
        while (parent_[value] != value) {
            parent_[value] = parent_[parent_[value]];
            value = parent_[value];
        }
        return value;
    }
    void join(std::uint32_t a, std::uint32_t b)
    {
        a = find(a);
        b = find(b);
        if (a == b) return;
        if (rank_[a] < rank_[b]) std::swap(a, b);
        parent_[b] = a;
        if (rank_[a] == rank_[b]) ++rank_[a];
    }
private:
    std::vector<std::uint32_t> parent_;
    std::vector<std::uint32_t> rank_;
};
struct EdgeIncidence {
    std::uint32_t forward = 0;
    std::uint32_t backward = 0;
};
} // namespace w64ref

arcmesh::MeshAudit auditMeshRef(const arcmesh::Mesh& mesh)
{
    using namespace arcmesh;
    MeshAudit audit;
    audit.vertices = mesh.vertices.size();
    audit.triangles = mesh.triangles.size();
    if (mesh.vertices.empty()) {
        return audit;
    }
    std::map<std::pair<std::uint32_t, std::uint32_t>, w64ref::EdgeIncidence> edges;
    w64ref::DisjointSets sets(mesh.vertices.size());
    double sixTimesVolume = 0.0;
    for (const auto& triangle : mesh.triangles) {
        if (triangle[0] == triangle[1] || triangle[1] == triangle[2] ||
            triangle[0] == triangle[2]) {
            ++audit.repeatedIndexTriangles;
            continue;
        }
        for (int k = 0; k < 3; ++k) {
            const std::uint32_t a = triangle[static_cast<std::size_t>(k)];
            const std::uint32_t b = triangle[static_cast<std::size_t>((k + 1) % 3)];
            const auto key = a < b ? std::make_pair(a, b) : std::make_pair(b, a);
            auto& incidence = edges[key];
            if (a < b) {
                ++incidence.forward;
            } else {
                ++incidence.backward;
            }
            sets.join(a, b);
        }
        const Vec3& pa = mesh.vertices[triangle[0]].position;
        const Vec3& pb = mesh.vertices[triangle[1]].position;
        const Vec3& pc = mesh.vertices[triangle[2]].position;
        sixTimesVolume += dot(pa, cross(pb, pc));
    }
    audit.edges = edges.size();
    for (const auto& entry : edges) {
        const auto total = entry.second.forward + entry.second.backward;
        if (total == 1) {
            ++audit.boundaryEdges;
            audit.boundaryEdgeList.push_back({entry.first.first, entry.first.second});
        } else if (total == 2) {
            if (entry.second.forward == 2 || entry.second.backward == 2) {
                ++audit.misorientedEdges;
            }
        } else {
            ++audit.nonManifoldEdges;
        }
    }
    std::size_t used = 0;
    std::vector<bool> seen(mesh.vertices.size(), false);
    for (const auto& triangle : mesh.triangles) {
        if (triangle[0] == triangle[1] || triangle[1] == triangle[2] ||
            triangle[0] == triangle[2]) {
            continue;
        }
        for (const auto index : triangle) {
            if (!seen[index]) {
                seen[index] = true;
                ++used;
            }
        }
    }
    std::vector<std::uint32_t> roots;
    for (std::size_t index = 0; index < mesh.vertices.size(); ++index) {
        if (seen[index]) {
            roots.push_back(sets.find(static_cast<std::uint32_t>(index)));
        }
    }
    std::sort(roots.begin(), roots.end());
    roots.erase(std::unique(roots.begin(), roots.end()), roots.end());
    audit.components = roots.size();
    std::map<std::uint32_t, std::size_t> componentFaces;
    for (const auto& triangle : mesh.triangles) {
        if (triangle[0] == triangle[1] || triangle[1] == triangle[2] ||
            triangle[0] == triangle[2]) {
            continue;
        }
        ++componentFaces[sets.find(triangle[0])];
    }
    for (const auto& entry : componentFaces) {
        audit.largestComponentFaces = std::max(audit.largestComponentFaces, entry.second);
        if (entry.second <= 8) {
            ++audit.componentsLe8Faces;
        }
    }
    audit.largestComponentFaceFraction =
        mesh.triangles.empty()
            ? 0.0
            : static_cast<double>(audit.largestComponentFaces) /
                  static_cast<double>(mesh.triangles.size());
    audit.eulerCharacteristic =
        static_cast<long long>(used) - static_cast<long long>(edges.size()) +
        static_cast<long long>(mesh.triangles.size() - audit.repeatedIndexTriangles);
    audit.signedVolume = sixTimesVolume / 6.0;
    return audit;
}

// ---- Synthetic mesh generators ------------------------------------------------
arcmesh::MeshVertex vert(double x, double y, double z)
{
    arcmesh::MeshVertex v;
    v.position = {x, y, z};
    v.normal = {0.0, 0.0, 0.0};
    v.confidence = 0.0f;
    return v;
}

arcmesh::Mesh makeIcosphere(int subdiv, const std::array<double, 9>& xf, double perturbSeed)
{
    const double t = (1.0 + std::sqrt(5.0)) / 2.0;
    std::vector<std::array<double, 3>> p = {
        {-1, t, 0}, {1, t, 0}, {-1, -t, 0}, {1, -t, 0}, {0, -1, t},
        {0, 1, t},  {0, -1, -t}, {0, 1, -t}, {t, 0, -1}, {t, 0, 1},
        {-t, 0, -1}, {-t, 0, 1}};
    for (auto& a : p) {
        const double n = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
        a = {a[0] / n, a[1] / n, a[2] / n};
    }
    std::vector<std::array<std::uint32_t, 3>> f = {
        {0,11,5},{0,5,1},{0,1,7},{0,7,10},{0,10,11},
        {1,5,9},{5,11,4},{11,10,2},{10,7,6},{7,1,8},
        {3,9,4},{3,4,2},{3,2,6},{3,6,8},{3,8,9},
        {4,9,5},{2,4,11},{6,2,10},{8,6,7},{9,8,1}};
    for (int s = 0; s < subdiv; ++s) {
        std::map<std::pair<std::uint32_t, std::uint32_t>, std::uint32_t> cache;
        std::vector<std::array<std::uint32_t, 3>> nf;
        nf.reserve(f.size() * 4);
        auto mid = [&](std::uint32_t a, std::uint32_t b) {
            auto key = a < b ? std::make_pair(a, b) : std::make_pair(b, a);
            auto it = cache.find(key);
            if (it != cache.end()) return it->second;
            std::array<double, 3> m = {(p[a][0] + p[b][0]) * 0.5, (p[a][1] + p[b][1]) * 0.5,
                                       (p[a][2] + p[b][2]) * 0.5};
            const double n = std::sqrt(m[0] * m[0] + m[1] * m[1] + m[2] * m[2]);
            m = {m[0] / n, m[1] / n, m[2] / n};
            const auto idx = static_cast<std::uint32_t>(p.size());
            p.push_back(m);
            cache.emplace(key, idx);
            return idx;
        };
        for (const auto& tri : f) {
            const std::uint32_t a = mid(tri[0], tri[1]);
            const std::uint32_t b = mid(tri[1], tri[2]);
            const std::uint32_t c = mid(tri[2], tri[0]);
            nf.push_back({tri[0], a, c});
            nf.push_back({tri[1], b, a});
            nf.push_back({tri[2], c, b});
            nf.push_back({a, b, c});
        }
        f = std::move(nf);
    }
    arcmesh::Mesh mesh;
    mesh.vertices.reserve(p.size());
    for (const auto& a : p) {
        const double r = perturbSeed == 0.0
                             ? 1.0
                             : 1.0 + 0.02 * std::sin(perturbSeed * a[0] + 3.0 * a[1]) *
                                         std::cos(perturbSeed * 0.7 * a[2] - a[0]);
        const double x = a[0] * r, y = a[1] * r, z = a[2] * r;
        mesh.vertices.push_back(vert(xf[0] * x + xf[1] * y + xf[2] * z,
                                     xf[3] * x + xf[4] * y + xf[5] * z,
                                     xf[6] * x + xf[7] * y + xf[8] * z));
    }
    mesh.triangles = std::move(f);
    return mesh;
}

arcmesh::Mesh makeTorus(int nu, int nv)
{
    arcmesh::Mesh mesh;
    const double R = 2.0, r = 0.7;
    mesh.vertices.reserve(static_cast<std::size_t>(nu) * static_cast<std::size_t>(nv));
    for (int i = 0; i < nu; ++i) {
        const double u = 2.0 * 3.14159265358979323846 * i / nu;
        for (int j = 0; j < nv; ++j) {
            const double v = 2.0 * 3.14159265358979323846 * j / nv;
            mesh.vertices.push_back(vert((R + r * std::cos(v)) * std::cos(u),
                                         (R + r * std::cos(v)) * std::sin(u),
                                         r * std::sin(v)));
        }
    }
    auto at = [&](int i, int j) {
        const int ii = ((i % nu) + nu) % nu;
        const int jj = ((j % nv) + nv) % nv;
        return static_cast<std::uint32_t>(ii * nv + jj);
    };
    for (int i = 0; i < nu; ++i) {
        for (int j = 0; j < nv; ++j) {
            const std::uint32_t a = at(i, j), b = at(i + 1, j), c = at(i + 1, j + 1), d = at(i, j + 1);
            mesh.triangles.push_back({a, b, c});
            mesh.triangles.push_back({a, c, d});
        }
    }
    return mesh;
}

arcmesh::Mesh makeUvSphere(int nLat, int nLon)
{
    arcmesh::Mesh mesh;
    mesh.vertices.push_back(vert(0.0, 0.0, 1.5));
    mesh.vertices.push_back(vert(0.0, 0.0, -1.5));
    const double pi = 3.14159265358979323846;
    for (int i = 1; i < nLat; ++i) {
        const double phi = pi * i / nLat;
        for (int j = 0; j < nLon; ++j) {
            const double th = 2.0 * pi * j / nLon;
            mesh.vertices.push_back(vert(1.5 * std::sin(phi) * std::cos(th),
                                         1.5 * std::sin(phi) * std::sin(th),
                                         1.5 * std::cos(phi)));
        }
    }
    auto ring = [&](int i, int j) {
        const int jj = ((j % nLon) + nLon) % nLon;
        return static_cast<std::uint32_t>(2 + (i - 1) * nLon + jj);
    };
    for (int j = 0; j < nLon; ++j) {
        mesh.triangles.push_back({0, ring(1, j), ring(1, j + 1)});
        mesh.triangles.push_back({1, ring(nLat - 1, j + 1), ring(nLat - 1, j)});
    }
    for (int i = 1; i < nLat - 1; ++i) {
        for (int j = 0; j < nLon; ++j) {
            const std::uint32_t a = ring(i, j), b = ring(i, j + 1), c = ring(i + 1, j + 1), d = ring(i + 1, j);
            mesh.triangles.push_back({a, c, b});
            mesh.triangles.push_back({a, d, c});
        }
    }
    return mesh;
}

arcmesh::Mesh makeSheet(int nx, int ny)
{
    arcmesh::Mesh mesh;
    mesh.vertices.reserve(static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny));
    for (int i = 0; i < ny; ++i) {
        for (int j = 0; j < nx; ++j) {
            mesh.vertices.push_back(vert(j * 0.01, i * 0.01,
                                         0.05 * std::sin(j * 0.11) * std::cos(i * 0.09)));
        }
    }
    auto at = [&](int i, int j) { return static_cast<std::uint32_t>(i * nx + j); };
    for (int i = 0; i + 1 < ny; ++i) {
        for (int j = 0; j + 1 < nx; ++j) {
            mesh.triangles.push_back({at(i, j), at(i, j + 1), at(i + 1, j + 1)});
            mesh.triangles.push_back({at(i, j), at(i + 1, j + 1), at(i + 1, j)});
        }
    }
    return mesh;
}

bool makeSpec(const std::string& name, arcmesh::Mesh& out)
{
    const std::array<double, 9> ident = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    // Dev series (pre-freeze diagnostics only).
    if (name == "w64dico6") { out = makeIcosphere(6, ident, 0.0); return true; }
    if (name == "w64dico7") { out = makeIcosphere(7, ident, 0.0); return true; }
    if (name == "w64dtorus") { out = makeTorus(288, 144); return true; }
    if (name == "w64duv") { out = makeUvSphere(180, 360); return true; }
    if (name == "w64dsheet") { out = makeSheet(320, 320); return true; }
    // Prospective series (generated ONLY by the frozen prospective suite).
    if (name == "w64pico7") {
        const std::array<double, 9> xf = {0, 0, 2.1, 0.7, 0, 0, 0, 1.3, 0};
        out = makeIcosphere(7, xf, 0.0);
        return true;
    }
    if (name == "w64pico6") {
        const std::array<double, 9> xf = {1.4, 0.2, 0, -0.3, 0.9, 0.1, 0, 0, 1.8};
        out = makeIcosphere(6, xf, 17.0);
        return true;
    }
    if (name == "w64ptorus") { out = makeTorus(320, 192); return true; }
    if (name == "w64puv") { out = makeUvSphere(240, 480); return true; }
    if (name == "w64psheet") { out = makeSheet(352, 352); return true; }
    return false;
}

std::uint64_t meshHash(const arcmesh::Mesh& mesh)
{
    std::uint64_t h = 14695981039346656037ull;
    h = fnvMix(h, mesh.vertices.size());
    h = fnvMix(h, mesh.triangles.size());
    for (const auto& v : mesh.vertices) {
        std::uint64_t xb = 0, yb = 0, zb = 0;
        std::memcpy(&xb, &v.position.x, 8);
        std::memcpy(&yb, &v.position.y, 8);
        std::memcpy(&zb, &v.position.z, 8);
        h = fnvMix(h, xb);
        h = fnvMix(h, yb);
        h = fnvMix(h, zb);
    }
    for (const auto& t : mesh.triangles) {
        h = fnvMix(h, t[0]);
        h = fnvMix(h, t[1]);
        h = fnvMix(h, t[2]);
    }
    return h;
}

std::uint64_t boundaryHash(const arcmesh::MeshAudit& a)
{
    std::uint64_t h = 14695981039346656037ull;
    h = fnvMix(h, a.boundaryEdgeList.size());
    for (const auto& e : a.boundaryEdgeList) {
        h = fnvMix(h, e[0]);
        h = fnvMix(h, e[1]);
    }
    return h;
}

std::uint64_t doubleBits(double v)
{
    std::uint64_t b = 0;
    std::memcpy(&b, &v, 8);
    return b;
}

std::string resultLine(const char* arm, int rep, const arcmesh::MeshAudit& a)
{
    std::ostringstream os;
    os << "RESULT arm=" << arm << " rep=" << rep
       << " vertices=" << a.vertices << " triangles=" << a.triangles
       << " edges=" << a.edges << " boundaryEdges=" << a.boundaryEdges
       << " nonManifoldEdges=" << a.nonManifoldEdges
       << " misorientedEdges=" << a.misorientedEdges
       << " repeatedIndexTriangles=" << a.repeatedIndexTriangles
       << " euler=" << a.eulerCharacteristic << " components=" << a.components
       << " largestComponentFaces=" << a.largestComponentFaces
       << " largestFaceFractionBits=0x" << std::hex << doubleBits(a.largestComponentFaceFraction)
       << " componentsLe8Faces=" << a.componentsLe8Faces
       << " signedVolumeBits=0x" << doubleBits(a.signedVolume)
       << " boundaryListSize=" << std::dec << a.boundaryEdgeList.size()
       << " boundaryHash=0x" << std::hex << boundaryHash(a) << std::dec;
    return os.str();
}

struct ArmStats {
    std::vector<double> ms;
    std::vector<long long> peaks;
    std::vector<long long> afters;
};

long long medianLL(std::vector<long long> v)
{
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}
double medianD(std::vector<double> v)
{
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// ---- Synthetic AMTS field specs (for the worker pipeline) -------------------
struct FieldSpec {
    arcmesh::Vec3 centre;
    double radius;
    double voxel;
    int n;
    int kind = 0; // 0 sphere, 1 perturbed sphere, 3 sparse-band sphere
};

bool fieldSpec(const std::string& name, FieldSpec& out)
{
    // W64 dev series (pre-freeze diagnostics only).
    if (name == "w64d1") { out = {{-0.23, 0.11, 0.17}, 0.59, 0.040, 60, 0}; return true; }
    if (name == "w64d2") { out = {{0.21, -0.19, 0.09}, 0.63, 0.028, 88, 0}; return true; }
    if (name == "w64ddense") { out = {{-0.13, 0.17, -0.21}, 0.61, 0.012, 172, 0}; return true; }
    if (name == "w64dsparse") { out = {{0.19, -0.13, 0.15}, 0.64, 0.0105, 192, 3}; return true; }
    if (name == "w64dpert") { out = {{0.05, -0.03, 0.11}, 0.57, 0.020, 116, 1}; return true; }
    // W64 prospective series (generated ONLY by the frozen prospective suite).
    if (name == "w64p1") { out = {{0.17, -0.23, 0.11}, 0.57, 0.042, 64, 0}; return true; }
    if (name == "w64p2") { out = {{-0.25, 0.19, -0.17}, 0.65, 0.029, 84, 0}; return true; }
    if (name == "w64pdense") { out = {{0.11, 0.15, -0.17}, 0.62, 0.0125, 168, 0}; return true; }
    if (name == "w64psparse") { out = {{-0.15, -0.21, 0.23}, 0.64, 0.010, 192, 3}; return true; }
    if (name == "w64ppert") { out = {{-0.03, 0.05, -0.07}, 0.59, 0.019, 120, 1}; return true; }
    return false;
}

std::uint64_t fnv1a64(const std::uint8_t* data, std::size_t size)
{
    std::uint64_t hash = 14695981039346656037ull;
    for (std::size_t i = 0; i < size; ++i) {
        hash ^= data[i];
        hash *= 1099511628211ull;
    }
    return hash;
}

template <class T>
void appendPod(std::vector<std::uint8_t>& bytes, const T& value)
{
    const auto* raw = reinterpret_cast<const std::uint8_t*>(&value);
    bytes.insert(bytes.end(), raw, raw + sizeof(T));
}

arcmesh::FusionResult synthField64(const FieldSpec& spec)
{
    arcmesh::SampleOptions so;
    so.voxelSize = spec.voxel;
    arcmesh::FieldFunction fn;
    if (spec.kind == 1) {
        const arcmesh::Vec3 c = spec.centre;
        const double r = spec.radius;
        fn = [c, r](double x, double y, double z) {
            const double dx = x - c.x, dy = y - c.y, dz = z - c.z;
            const double d = std::sqrt(dx * dx + dy * dy + dz * dz) - r;
            return d + 0.035 * std::sin(31.0 * x + 1.7) * std::sin(29.0 * y - 0.6) *
                           std::sin(27.0 * z + 2.3);
        };
    } else {
        fn = arcmesh::sphereField(spec.centre, spec.radius);
    }
    arcmesh::MaskFunction known;
    if (spec.kind == 3) {
        so.mode = arcmesh::SamplingMode::observed;
        const arcmesh::Vec3 c = spec.centre;
        const double r = spec.radius;
        const double band = 5.0 * spec.voxel;
        known = [c, r, band](double x, double y, double z) {
            const double dx = x - c.x, dy = y - c.y, dz = z - c.z;
            return std::fabs(std::sqrt(dx * dx + dy * dy + dz * dz) - r) <= band;
        };
    }
    arcmesh::FusionResult field = arcmesh::sampleField(
        fn, arcmesh::centeredWindow(spec.centre, static_cast<std::uint32_t>(spec.n), spec.voxel), so,
        known);
    for (auto& block : field.blocks) {
        for (auto& voxel : block.voxels) {
            if (voxel.weight > 0.0f) voxel.weight *= 2.0f;
        }
    }
    return field;
}

int runGenfield(const std::string& name, const std::filesystem::path& outPath)
{
    FieldSpec spec{};
    if (!fieldSpec(name, spec)) {
        std::cerr << "genfield: unknown spec '" << name << "'\n";
        return 2;
    }
    arcmesh::FusionResult field = synthField64(spec);
    std::vector<std::uint8_t> bytes;
    const char magic[4] = {'A', 'M', 'T', 'S'};
    bytes.insert(bytes.end(), magic, magic + 4);
    appendPod<std::uint32_t>(bytes, 1u);
    appendPod<double>(bytes, field.voxelSize);
    appendPod<std::uint32_t>(bytes, field.blockSize);
    appendPod<double>(bytes, field.truncation);
    appendPod<std::uint64_t>(bytes, static_cast<std::uint64_t>(field.blocks.size()));
    const std::size_t payloadBegin = bytes.size();
    for (const auto& block : field.blocks) {
        appendPod<std::int64_t>(bytes, block.key.x);
        appendPod<std::int64_t>(bytes, block.key.y);
        appendPod<std::int64_t>(bytes, block.key.z);
        for (const auto& voxel : block.voxels) {
            appendPod<float>(bytes, voxel.tsdf);
            appendPod<float>(bytes, voxel.weight);
            appendPod<std::uint32_t>(bytes, voxel.freeCount);
        }
    }
    appendPod<std::uint64_t>(bytes, fnv1a64(bytes.data() + payloadBegin, bytes.size() - payloadBegin));
    HANDLE h = ::CreateFileW(outPath.wstring().c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                             FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        std::cerr << "genfield: cannot create-new " << outPath.string() << " gle="
                  << ::GetLastError() << "\n";
        return 3;
    }
    const char* data = reinterpret_cast<const char*>(bytes.data());
    std::size_t left = bytes.size();
    while (left > 0) {
        DWORD wrote = 0;
        if (!::WriteFile(h, data, static_cast<DWORD>(left), &wrote, nullptr) || wrote == 0) {
            std::cerr << "genfield: write failed gle=" << ::GetLastError() << "\n";
            ::CloseHandle(h);
            return 3;
        }
        data += wrote;
        left -= wrote;
    }
    ::CloseHandle(h);
    std::cout << "GENFIELDW64 name=" << name << " size=" << bytes.size()
              << " blocks=" << field.blocks.size() << " voxel=" << field.voxelSize << "\n";
    return 0;
}

} // namespace

int main(int argc, char** argv)
{
    if (argc >= 2 && std::string(argv[1]) == "genfield") {
        if (argc != 5 || std::string(argv[3]) != "--gen-out") {
            std::cerr << "usage: w64_probe genfield <spec> --gen-out <path>\n";
            return 2;
        }
        try {
            return runGenfield(argv[2], argv[4]);
        } catch (const std::exception& e) {
            std::cerr << "genfield threw: " << e.what() << "\n";
            return 3;
        }
    }
    if (argc < 5 || std::string(argv[1]) != "audit") {
        std::cerr << "usage: w64_probe audit <spec> <base|cand|both> <reps>\n";
        return 2;
    }
    const std::string spec = argv[2];
    const std::string arm = argv[3];
    const int reps = std::atoi(argv[4]);
    if (arm != "base" && arm != "cand" && arm != "both") return 2;
    if (reps < 1 || reps > 9) return 2;
    arcmesh::Mesh mesh;
    if (!makeSpec(spec, mesh)) {
        std::cerr << "unknown spec " << spec << "\n";
        return 2;
    }
    std::cout << "SPEC name=" << spec << " vertices=" << mesh.vertices.size()
              << " triangles=" << mesh.triangles.size()
              << " meshHash=0x" << std::hex << meshHash(mesh) << std::dec << "\n";
    const auto procBefore = memoryUsage();
    std::cout << "PROCSTART peakPrivate=" << procBefore.first
              << " peakWorkingSet=" << procBefore.second << "\n";

    ArmStats baseStats, candStats;
    auto runArm = [&](const char* label, bool useRef, ArmStats& st, int rep) {
        long long peak = 0, after = 0;
        double ms = 0.0;
        std::string line;
        {
            windowBegin();
            const auto t0 = std::chrono::steady_clock::now();
            arcmesh::MeshAudit a = useRef ? auditMeshRef(mesh) : arcmesh::auditMesh(mesh);
            const auto t1 = std::chrono::steady_clock::now();
            ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            windowEnd(peak, after);
            // Result (incl. retained boundary list) still alive here.
            line = resultLine(label, rep, a);
        }
        st.ms.push_back(ms);
        st.peaks.push_back(peak);
        st.afters.push_back(after);
        std::cout << line << "\n";
        std::cout << "MEASURE arm=" << label << " rep=" << rep << " ms=" << std::fixed
                  << std::setprecision(3) << ms << std::defaultfloat
                  << " livePeakDelta=" << peak << " liveAfterCallDelta=" << after << "\n";
    };

    try {
        for (int r = 0; r < reps; ++r) {
            if (arm == "base" || arm == "both") runArm("base", true, baseStats, r);
            if (arm == "cand" || arm == "both") runArm("cand", false, candStats, r);
        }
    } catch (const std::exception& e) {
        std::cout << "THREW what=" << e.what() << "\n";
        return 3;
    }
    auto summary = [&](const char* label, const ArmStats& st) {
        if (st.ms.empty()) return;
        std::cout << "SUMMARY spec=" << spec << " arm=" << label
                  << " medianMs=" << std::fixed << std::setprecision(3) << medianD(st.ms)
                  << std::defaultfloat
                  << " peakLiveMedianDelta=" << medianLL(st.peaks)
                  << " peakLiveMaxDelta=" << *std::max_element(st.peaks.begin(), st.peaks.end())
                  << " afterMedianDelta=" << medianLL(st.afters) << "\n";
    };
    summary("base", baseStats);
    summary("cand", candStats);
    const auto procAfter = memoryUsage();
    std::cout << "PROCEND peakPrivate=" << procAfter.first
              << " peakWorkingSet=" << procAfter.second
              << " peakPrivateDeltaFromStart=" << static_cast<long long>(procAfter.first) -
                                                     static_cast<long long>(procBefore.first)
              << "\n";
    return 0;
}
