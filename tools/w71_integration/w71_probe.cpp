// W71 probe (evaluation only, new file).
//
// One mode:
//
//   w71_probe run <w71d1|w71p1> <out-dir> <json-out>
//
// Builds six fresh deterministic synthetic ORIGINAL textured surfaces
// in C++ (subdivided icospheres; disjoint w71d1 dev / w71p1
// prospective parameters), charts each with the production atlas,
// fills a deterministic UV-space texture, and exports every case
// through the ACTUAL application export
// arcmesh::app::surface::exportGlbChecked (src/app/surface_export.cpp,
// linked -- see CMakeLists.txt) under BOTH policies, paired on the
// identical caller inputs:
//   closed            closed icosphere (watertight adds nothing)
//   hole_small        small vertex-star hole, surrounding atlas seams,
//                     some reversed observed faces (watertight fills)
//   separated         two separated spheres, one holed (watertight
//                     fills only that hole; no bridge is possible)
//   large_hole_refuse hemisphere-sized hole (watertight must refuse)
//   nonmanifold_refuse closed sphere plus one fin sharing a manifold
//                     edge (watertight must refuse)
//   intersecting_refuse two intersecting closed spheres (watertight
//                     must refuse)
// Refusal cases are attempted onto a pre-written sentinel file (and,
// for the non-manifold case, a second absent path) which must remain
// byte-unchanged / absent. Caller mesh/layout/texture hashes are
// taken before and after every export. Raw mesh and layout dumps are
// written for the independent Python oracle (tools/w71_oracle.py).
// No real, closed-off, reserved, W5 or blind input is involved; the
// surfaces are synthetic geometry with an original UV pattern.
#include "surface_export.h"

#include "geometry/atlas.h"
#include "geometry/glb.h"
#include "geometry/marching_cubes.h"
#include "geometry/math.h"
#include "geometry/mesh_audit.h"
#include "geometry/mesh_orient.h"
#include "geometry/texture.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;

struct Spec {
    const char* name = "";
    int subdiv = 3;
    arcmesh::Vec3 closedC{0, 0, 0};
    double closedR = 0.5;
    arcmesh::Vec3 holeC{0, 0, 0};
    double holeR = 0.5;
    arcmesh::Vec3 holeDir{0, 0, 1};
    arcmesh::Vec3 sepAC{0, 0, 0};
    double sepAR = 0.45;
    arcmesh::Vec3 sepHoleDir{0, 1, 0};
    arcmesh::Vec3 sepBC{0, 0, 0};
    double sepBR = 0.34;
    arcmesh::Vec3 largeC{0, 0, 0};
    double largeR = 0.55;
    arcmesh::Vec3 largeDir{0, 0, 1};
    arcmesh::Vec3 nonmanC{0, 0, 0};
    double nonmanR = 0.5;
    arcmesh::Vec3 finDir{0, 0, 1};
    arcmesh::Vec3 interAC{0, 0, 0};
    double interAR = 0.55;
    arcmesh::Vec3 interBC{0, 0, 0};
    double interBR = 0.48;
    std::size_t flipStride = 173;
    std::size_t flipOffset = 41;
    double phaseR = 0.0;
    double phaseG = 0.0;
    double phaseB = 0.0;
};

Spec makeSpec(const std::string& name)
{
    Spec s;
    if (name == "w71d1") {
        s.name = "w71d1";
        s.closedC = {-0.42, 0.31, 0.18};
        s.closedR = 0.54;
        s.holeC = {0.38, -0.24, -0.30};
        s.holeR = 0.62;
        s.holeDir = arcmesh::normalized(arcmesh::Vec3{0.45, 0.78, 0.44});
        s.sepAC = {-0.85, 0.42, -0.36};
        s.sepAR = 0.46;
        s.sepHoleDir = arcmesh::normalized(arcmesh::Vec3{-0.30, 0.88, 0.37});
        s.sepBC = {0.78, -0.48, 0.44};
        s.sepBR = 0.34;
        s.largeC = {0.10, 0.52, -0.55};
        s.largeR = 0.58;
        s.largeDir = arcmesh::normalized(arcmesh::Vec3{0.20, 0.35, 1.00});
        s.nonmanC = {-0.15, -0.62, 0.48};
        s.nonmanR = 0.52;
        s.finDir = arcmesh::normalized(arcmesh::Vec3{0.55, 0.45, 0.70});
        s.interAC = {-0.38, 0.10, 0.22};
        s.interAR = 0.55;
        s.interBC = {0.42, -0.18, -0.14};
        s.interBR = 0.48;
        s.flipStride = 173;
        s.flipOffset = 41;
        s.phaseR = 0.7;
        s.phaseG = 2.1;
        s.phaseB = 4.0;
        return s;
    }
    if (name == "w71p1") {
        s.name = "w71p1";
        s.closedC = {0.47, -0.36, -0.14};
        s.closedR = 0.50;
        s.holeC = {-0.34, 0.28, 0.41};
        s.holeR = 0.57;
        s.holeDir = arcmesh::normalized(arcmesh::Vec3{-0.62, 0.41, 0.67});
        s.sepAC = {0.82, 0.38, 0.30};
        s.sepAR = 0.43;
        s.sepHoleDir = arcmesh::normalized(arcmesh::Vec3{0.52, -0.74, 0.44});
        s.sepBC = {-0.76, -0.44, -0.40};
        s.sepBR = 0.37;
        s.largeC = {-0.08, -0.48, 0.52};
        s.largeR = 0.53;
        s.largeDir = arcmesh::normalized(arcmesh::Vec3{-0.31, 0.18, 1.00});
        s.nonmanC = {0.18, 0.60, -0.44};
        s.nonmanR = 0.48;
        s.finDir = arcmesh::normalized(arcmesh::Vec3{-0.48, 0.62, 0.61});
        s.interAC = {0.36, -0.12, -0.20};
        s.interAR = 0.51;
        s.interBC = {-0.44, 0.20, 0.16};
        s.interBR = 0.45;
        s.flipStride = 149;
        s.flipOffset = 97;
        s.phaseR = 2.9;
        s.phaseG = 0.4;
        s.phaseB = 1.3;
        return s;
    }
    throw std::runtime_error("unknown spec '" + name + "'");
}

std::uint64_t fnv1a(const std::uint8_t* data, std::size_t size)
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

std::string hex64(std::uint64_t value)
{
    std::ostringstream text;
    text << std::hex << std::setfill('0') << std::setw(16) << value;
    return text.str();
}

std::string meshHashFull(const arcmesh::Mesh& mesh)
{
    std::vector<std::uint8_t> bytes;
    bytes.reserve(mesh.vertices.size() * 56 + mesh.triangles.size() * 12);
    for (const auto& v : mesh.vertices) {
        appendPod<double>(bytes, v.position.x);
        appendPod<double>(bytes, v.position.y);
        appendPod<double>(bytes, v.position.z);
        appendPod<double>(bytes, v.normal.x);
        appendPod<double>(bytes, v.normal.y);
        appendPod<double>(bytes, v.normal.z);
        appendPod<float>(bytes, v.confidence);
    }
    for (const auto& t : mesh.triangles) {
        for (const std::uint32_t corner : t) {
            appendPod<std::uint32_t>(bytes, corner);
        }
    }
    return hex64(fnv1a(bytes.data(), bytes.size()));
}

std::string layoutHash(const arcmesh::AtlasLayout& layout)
{
    std::vector<std::uint8_t> bytes;
    appendPod<std::uint32_t>(bytes, layout.width);
    appendPod<std::uint32_t>(bytes, layout.height);
    for (const auto& av : layout.vertices) {
        appendPod<std::uint32_t>(bytes, av.sourceVertex);
        appendPod<float>(bytes, av.uv.u);
        appendPod<float>(bytes, av.uv.v);
    }
    for (const auto& t : layout.triangles) {
        for (const std::uint32_t corner : t) {
            appendPod<std::uint32_t>(bytes, corner);
        }
    }
    for (const std::uint32_t src : layout.chartTriangles) {
        appendPod<std::uint32_t>(bytes, src);
    }
    return hex64(fnv1a(bytes.data(), bytes.size()));
}

std::string textureHash(const arcmesh::Texture& texture)
{
    std::vector<std::uint8_t> bytes;
    appendPod<std::uint32_t>(bytes, texture.width);
    appendPod<std::uint32_t>(bytes, texture.height);
    for (const float v : texture.rgb) {
        appendPod<float>(bytes, v);
    }
    bytes.insert(bytes.end(), texture.valid.begin(), texture.valid.end());
    bytes.insert(bytes.end(), texture.gutter.begin(), texture.gutter.end());
    return hex64(fnv1a(bytes.data(), bytes.size()));
}

std::string fileHashHex(const std::filesystem::path& path)
{
    std::ifstream in(path, std::ios::binary);
    std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(in)),
                                    std::istreambuf_iterator<char>());
    return hex64(fnv1a(bytes.data(), bytes.size()));
}

std::string jsonEscape(const std::string& text)
{
    std::string out;
    for (const unsigned char c : text) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out += static_cast<char>(c);
                }
        }
    }
    return out;
}

std::string jsonNumber(double value)
{
    if (!std::isfinite(value)) {
        return "0";
    }
    std::ostringstream text;
    text.imbue(std::locale::classic());
    text << std::setprecision(10) << value;
    return text.str();
}

std::string jsonFloat32(float value)
{
    std::ostringstream text;
    text.imbue(std::locale::classic());
    text << std::setprecision(9) << value;
    return text.str();
}

double secondsSince(const std::chrono::steady_clock::time_point& start)
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

std::uint32_t floatBits(float value)
{
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

double signedVolumeOf(const arcmesh::Mesh& mesh)
{
    double volume = 0.0;
    for (const auto& t : mesh.triangles) {
        const auto& a = mesh.vertices[t[0]].position;
        const auto& b = mesh.vertices[t[1]].position;
        const auto& c = mesh.vertices[t[2]].position;
        volume += arcmesh::dot(a, arcmesh::cross(b, c)) / 6.0;
    }
    return volume;
}

// Deterministic subdivided icosphere, outward winding, radial normals.
arcmesh::Mesh makeIcosphere(const arcmesh::Vec3& centre, double radius, int subdiv)
{
    const double t = (1.0 + std::sqrt(5.0)) / 2.0;
    const std::array<arcmesh::Vec3, 12> dirs{{
        {-1, t, 0}, {1, t, 0}, {-1, -t, 0}, {1, -t, 0}, {0, -1, t}, {0, 1, t},
        {0, -1, -t}, {0, 1, -t}, {t, 0, -1}, {t, 0, 1}, {-t, 0, -1}, {-t, 0, 1},
    }};
    arcmesh::Mesh mesh;
    for (const auto& d : dirs) {
        const arcmesh::Vec3 n = arcmesh::normalized(d);
        arcmesh::MeshVertex v;
        v.position = centre + n * radius;
        v.normal = n;
        v.confidence = 1.0f;
        mesh.vertices.push_back(v);
    }
    mesh.triangles = {{0, 11, 5}, {0, 5, 1}, {0, 1, 7}, {0, 7, 10}, {0, 10, 11},
                      {1, 5, 9}, {5, 11, 4}, {11, 10, 2}, {10, 7, 6}, {7, 1, 8},
                      {3, 9, 4}, {3, 4, 2}, {3, 2, 6}, {3, 6, 8}, {3, 8, 9},
                      {4, 9, 5}, {2, 4, 11}, {6, 2, 10}, {8, 6, 7}, {9, 8, 1}};
    for (int level = 0; level < subdiv; ++level) {
        std::unordered_map<std::uint64_t, std::uint32_t> cache;
        std::vector<std::array<std::uint32_t, 3>> next;
        next.reserve(mesh.triangles.size() * 4);
        const auto midpoint = [&](std::uint32_t a, std::uint32_t b) {
            const std::uint64_t key =
                (static_cast<std::uint64_t>(std::min(a, b)) << 32) | std::max(a, b);
            const auto it = cache.find(key);
            if (it != cache.end()) {
                return it->second;
            }
            const arcmesh::Vec3 mid = (mesh.vertices[a].position +
                                       mesh.vertices[b].position) * 0.5;
            const arcmesh::Vec3 n = arcmesh::normalized(mid - centre);
            arcmesh::MeshVertex v;
            v.position = centre + n * radius;
            v.normal = n;
            v.confidence = 1.0f;
            const auto index = static_cast<std::uint32_t>(mesh.vertices.size());
            mesh.vertices.push_back(v);
            cache.emplace(key, index);
            return index;
        };
        for (const auto& tri : mesh.triangles) {
            const std::uint32_t a = tri[0], b = tri[1], c = tri[2];
            const std::uint32_t ab = midpoint(a, b);
            const std::uint32_t bc = midpoint(b, c);
            const std::uint32_t ca = midpoint(c, a);
            next.push_back({a, ab, ca});
            next.push_back({b, bc, ab});
            next.push_back({c, ca, bc});
            next.push_back({ab, bc, ca});
        }
        mesh.triangles = std::move(next);
    }
    if (signedVolumeOf(mesh) < 0.0) {
        for (auto& tri : mesh.triangles) {
            std::swap(tri[1], tri[2]);
        }
    }
    return mesh;
}

std::uint32_t closestVertexToDir(const arcmesh::Mesh& mesh, const arcmesh::Vec3& centre,
                                 const arcmesh::Vec3& dir)
{
    std::uint32_t best = 0;
    double bestDot = -1e300;
    for (std::size_t i = 0; i < mesh.vertices.size(); ++i) {
        const double d = arcmesh::dot(
            arcmesh::normalized(mesh.vertices[i].position - centre), dir);
        if (d > bestDot) {
            bestDot = d;
            best = static_cast<std::uint32_t>(i);
        }
    }
    return best;
}

void removeIncidentFaces(arcmesh::Mesh& mesh, std::uint32_t vertex)
{
    std::vector<std::array<std::uint32_t, 3>> kept;
    kept.reserve(mesh.triangles.size());
    for (const auto& t : mesh.triangles) {
        if (t[0] != vertex && t[1] != vertex && t[2] != vertex) {
            kept.push_back(t);
        }
    }
    mesh.triangles = std::move(kept);
}

std::vector<std::uint32_t> boundaryVertexList(const arcmesh::Mesh& mesh)
{
    std::map<std::pair<std::uint32_t, std::uint32_t>, std::size_t> edges;
    for (const auto& t : mesh.triangles) {
        for (int e = 0; e < 3; ++e) {
            const std::uint32_t a = t[e];
            const std::uint32_t b = t[(e + 1) % 3];
            ++edges[{std::min(a, b), std::max(a, b)}];
        }
    }
    std::vector<std::uint32_t> out;
    std::vector<char> seen(mesh.vertices.size(), 0);
    for (const auto& entry : edges) {
        if (entry.second != 1) {
            continue;
        }
        for (const std::uint32_t v : {entry.first.first, entry.first.second}) {
            if (!seen[v]) {
                seen[v] = 1;
                out.push_back(v);
            }
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

struct BuiltCase {
    arcmesh::Mesh mesh;
    std::vector<int> componentOfVertex;
    std::vector<std::uint32_t> flippedFaces;
    int holeCentreVertex = -1;
};

void appendSphere(BuiltCase& built, const arcmesh::Mesh& sphere, int component)
{
    const std::uint32_t offset = static_cast<std::uint32_t>(built.mesh.vertices.size());
    for (const auto& v : sphere.vertices) {
        built.mesh.vertices.push_back(v);
        built.componentOfVertex.push_back(component);
    }
    for (const auto& t : sphere.triangles) {
        built.mesh.triangles.push_back({t[0] + offset, t[1] + offset, t[2] + offset});
    }
}

BuiltCase buildCase(const std::string& name, const Spec& spec)
{
    BuiltCase built;
    if (name == "closed") {
        appendSphere(built, makeIcosphere(spec.closedC, spec.closedR, spec.subdiv), 0);
    } else if (name == "hole_small") {
        arcmesh::Mesh sphere = makeIcosphere(spec.holeC, spec.holeR, spec.subdiv);
        const std::uint32_t centre = closestVertexToDir(sphere, spec.holeC, spec.holeDir);
        built.holeCentreVertex = static_cast<int>(centre);
        removeIncidentFaces(sphere, centre);
        appendSphere(built, sphere, 0);
        for (std::size_t f = 0; f < built.mesh.triangles.size(); ++f) {
            if (f % spec.flipStride == spec.flipOffset) {
                std::swap(built.mesh.triangles[f][1], built.mesh.triangles[f][2]);
                built.flippedFaces.push_back(static_cast<std::uint32_t>(f));
            }
        }
    } else if (name == "separated") {
        arcmesh::Mesh a = makeIcosphere(spec.sepAC, spec.sepAR, spec.subdiv);
        const std::uint32_t centre = closestVertexToDir(a, spec.sepAC, spec.sepHoleDir);
        built.holeCentreVertex = static_cast<int>(centre);
        removeIncidentFaces(a, centre);
        appendSphere(built, a, 0);
        appendSphere(built, makeIcosphere(spec.sepBC, spec.sepBR, spec.subdiv), 1);
    } else if (name == "large_hole_refuse") {
        arcmesh::Mesh sphere = makeIcosphere(spec.largeC, spec.largeR, spec.subdiv);
        std::vector<std::array<std::uint32_t, 3>> kept;
        for (const auto& t : sphere.triangles) {
            arcmesh::Vec3 centroid{0, 0, 0};
            for (const std::uint32_t c : t) {
                centroid = centroid + sphere.vertices[c].position;
            }
            centroid = centroid * (1.0 / 3.0);
            const double d = arcmesh::dot(
                arcmesh::normalized(centroid - spec.largeC), spec.largeDir);
            if (!(d > 0.0)) {
                kept.push_back(t);
            }
        }
        sphere.triangles = std::move(kept);
        appendSphere(built, sphere, 0);
    } else if (name == "nonmanifold_refuse") {
        arcmesh::Mesh sphere = makeIcosphere(spec.nonmanC, spec.nonmanR, spec.subdiv);
        // Face closest to finDir; fin shares its longest edge.
        std::size_t face = 0;
        double bestDot = -1e300;
        for (std::size_t f = 0; f < sphere.triangles.size(); ++f) {
            arcmesh::Vec3 centroid{0, 0, 0};
            for (const std::uint32_t c : sphere.triangles[f]) {
                centroid = centroid + sphere.vertices[c].position;
            }
            centroid = centroid * (1.0 / 3.0);
            const double d = arcmesh::dot(
                arcmesh::normalized(centroid - spec.nonmanC), spec.finDir);
            if (d > bestDot) {
                bestDot = d;
                face = f;
            }
        }
        const auto tri = sphere.triangles[face];
        std::uint32_t ea = tri[0], eb = tri[1];
        double bestLen = -1.0;
        for (int e = 0; e < 3; ++e) {
            const std::uint32_t a = tri[e];
            const std::uint32_t b = tri[(e + 1) % 3];
            const arcmesh::Vec3 diff =
                sphere.vertices[a].position - sphere.vertices[b].position;
            const double len = arcmesh::dot(diff, diff);
            if (len > bestLen) {
                bestLen = len;
                ea = a;
                eb = b;
            }
        }
        const arcmesh::Vec3 mid =
            (sphere.vertices[ea].position + sphere.vertices[eb].position) * 0.5;
        const arcmesh::Vec3 radial = arcmesh::normalized(mid - spec.nonmanC);
        const arcmesh::Vec3 ref = std::fabs(radial.z) < 0.9
                                      ? arcmesh::Vec3{0, 0, 1}
                                      : arcmesh::Vec3{1, 0, 0};
        const arcmesh::Vec3 tangent = arcmesh::normalized(arcmesh::cross(radial, ref));
        const arcmesh::Vec3 apexPos = mid + radial * (0.38 * spec.nonmanR) +
                                      tangent * (0.18 * spec.nonmanR);
        arcmesh::MeshVertex apex;
        apex.position = apexPos;
        apex.normal = arcmesh::normalized(apexPos - spec.nonmanC);
        apex.confidence = 1.0f;
        const std::uint32_t apexIndex = static_cast<std::uint32_t>(sphere.vertices.size());
        sphere.vertices.push_back(apex);
        const arcmesh::Vec3 vote = sphere.vertices[ea].normal +
                                    sphere.vertices[eb].normal + apex.normal;
        arcmesh::Vec3 g = arcmesh::cross(sphere.vertices[eb].position -
                                             sphere.vertices[ea].position,
                                         apexPos - sphere.vertices[ea].position);
        if (arcmesh::dot(g, vote) < 0.0) {
            sphere.triangles.push_back({eb, ea, apexIndex});
        } else {
            sphere.triangles.push_back({ea, eb, apexIndex});
        }
        appendSphere(built, sphere, 0);
    } else if (name == "intersecting_refuse") {
        appendSphere(built, makeIcosphere(spec.interAC, spec.interAR, spec.subdiv), 0);
        appendSphere(built, makeIcosphere(spec.interBC, spec.interBR, spec.subdiv), 1);
    } else {
        throw std::runtime_error("unknown case '" + name + "'");
    }
    return built;
}

std::array<double, 3> patternUV(const Spec& spec, double u, double v)
{
    double r = 0.24 + 0.46 * u +
               0.13 * std::sin(2.0 * kPi * (1.25 * u + 0.65 * v) + spec.phaseR);
    double g = 0.22 + 0.42 * v +
               0.12 * std::cos(2.0 * kPi * (0.85 * u - 1.45 * v) + spec.phaseG);
    double b = 0.80 - 0.40 * u * v +
               0.11 * std::sin(2.0 * kPi * (1.90 * v - 0.35 * u) + spec.phaseB);
    const auto clamp01 = [](double x) { return std::min(0.97, std::max(0.03, x)); };
    return {clamp01(r), clamp01(g), clamp01(b)};
}

struct Attempt {
    bool threw = false;
    std::string exception;
    arcmesh::app::surface::ExportResult result;
    arcmesh::GlbValidation validation;
    std::size_t posUvMismatch = 0;
    std::size_t triMismatch = 0;
    std::size_t prim0Vertices = 0;
    std::size_t prim0Indices = 0;
    std::size_t pngBytes = 0;
    double seconds = 0.0;
};

Attempt runExport(const arcmesh::Mesh& mesh, const arcmesh::AtlasLayout& layout,
                  const arcmesh::Texture& texture, const std::string& policy,
                  const std::filesystem::path& path)
{
    Attempt attempt;
    const auto start = std::chrono::steady_clock::now();
    arcmesh::app::surface::GlbRequest request;
    request.output = path;
    request.metricScale = false;
    request.exportPolicy = policy;
    request.textureSourceIds = {7101, 7102};
    try {
        attempt.result = arcmesh::app::surface::exportGlbChecked(mesh, layout, texture, request);
    } catch (const std::exception& error) {
        attempt.threw = true;
        attempt.exception = error.what();
        attempt.seconds = secondsSince(start);
        return attempt;
    }
    if (attempt.result.ok) {
        attempt.validation = arcmesh::validateGlb(path);
        try {
            const arcmesh::GlbGeometry geo = arcmesh::readGlbGeometry(path);
            attempt.prim0Vertices = geo.positions.size();
            attempt.prim0Indices = geo.indices.size();
            attempt.pngBytes = geo.png.size();
            using PosUvKey = std::array<std::uint32_t, 5>;
            using PosTriKey = std::array<std::uint32_t, 9>;
            const auto& oriented = attempt.result.orientation.mesh;
            if (geo.positions.size() == layout.vertices.size() &&
                geo.uvs.size() == layout.vertices.size() &&
                geo.indices.size() == 3 * layout.triangles.size() &&
                oriented.triangles.size() == mesh.triangles.size()) {
                std::map<PosUvKey, long long> expectedPosUv, actualPosUv;
                for (const auto& av : layout.vertices) {
                    const auto& p = mesh.vertices[av.sourceVertex].position;
                    ++expectedPosUv[PosUvKey{floatBits(static_cast<float>(p.x)),
                                               floatBits(static_cast<float>(p.y)),
                                               floatBits(static_cast<float>(p.z)),
                                               floatBits(av.uv.u), floatBits(av.uv.v)}];
                }
                for (std::size_t i = 0; i < geo.positions.size(); ++i) {
                    ++actualPosUv[PosUvKey{floatBits(static_cast<float>(geo.positions[i].x)),
                                            floatBits(static_cast<float>(geo.positions[i].y)),
                                            floatBits(static_cast<float>(geo.positions[i].z)),
                                            floatBits(geo.uvs[i].u), floatBits(geo.uvs[i].v)}];
                }
                const auto scan = [&](const std::map<PosUvKey, long long>& a,
                                      const std::map<PosUvKey, long long>& b) {
                    std::size_t mismatches = 0;
                    for (const auto& entry : a) {
                        const auto it = b.find(entry.first);
                        const long long other = it == b.end() ? 0 : it->second;
                        if (other != entry.second) {
                            mismatches += static_cast<std::size_t>(
                                std::llabs(entry.second - other));
                        }
                    }
                    return mismatches;
                };
                attempt.posUvMismatch = scan(expectedPosUv, actualPosUv);
                if (attempt.posUvMismatch == 0) {
                    attempt.posUvMismatch = scan(actualPosUv, expectedPosUv);
                }
                std::map<PosTriKey, long long> expectedTri, actualTri;
                for (const auto& tri : oriented.triangles) {
                    PosTriKey key{};
                    for (std::size_t c = 0; c < 3; ++c) {
                        const auto& p = oriented.vertices[tri[c]].position;
                        key[c * 3 + 0] = floatBits(static_cast<float>(p.x));
                        key[c * 3 + 1] = floatBits(static_cast<float>(p.y));
                        key[c * 3 + 2] = floatBits(static_cast<float>(p.z));
                    }
                    ++expectedTri[key];
                }
                for (std::size_t t = 0; t + 2 < geo.indices.size(); t += 3) {
                    PosTriKey key{};
                    for (std::size_t c = 0; c < 3; ++c) {
                        const auto& p = geo.positions[geo.indices[t + c]];
                        key[c * 3 + 0] = floatBits(static_cast<float>(p.x));
                        key[c * 3 + 1] = floatBits(static_cast<float>(p.y));
                        key[c * 3 + 2] = floatBits(static_cast<float>(p.z));
                    }
                    ++actualTri[key];
                }
                const auto scanTri = [&](const std::map<PosTriKey, long long>& a,
                                         const std::map<PosTriKey, long long>& b) {
                    std::size_t mismatches = 0;
                    for (const auto& entry : a) {
                        const auto it = b.find(entry.first);
                        const long long other = it == b.end() ? 0 : it->second;
                        if (other != entry.second) {
                            mismatches += static_cast<std::size_t>(
                                std::llabs(entry.second - other));
                        }
                    }
                    return mismatches;
                };
                attempt.triMismatch = scanTri(expectedTri, actualTri);
                if (attempt.triMismatch == 0) {
                    attempt.triMismatch = scanTri(actualTri, expectedTri);
                }
            } else {
                attempt.posUvMismatch = 1 + layout.vertices.size();
                attempt.triMismatch = 1 + layout.triangles.size();
            }
        } catch (const std::exception& error) {
            attempt.posUvMismatch = 1 + layout.vertices.size();
            attempt.triMismatch = 1 + layout.triangles.size();
            attempt.validation.errors.push_back(std::string("readGlbGeometry threw: ") +
                                                error.what());
            attempt.validation.ok = false;
        }
    }
    attempt.seconds = secondsSince(start);
    return attempt;
}

std::string exportBlockJson(const Attempt& attempt)
{
    const auto& result = attempt.result;
    const auto& o = result.orientation;
    const auto& f = result.fill;
    const auto& rep = result.report;
    const auto& val = attempt.validation;
    std::size_t flippedMask = 0;
    std::size_t inferredFlags = 0;
    for (const std::uint8_t flag : o.flippedFaceMask) {
        if (flag != 0) {
            ++flippedMask;
        }
    }
    for (const std::uint8_t flag : f.inferred) {
        if (flag != 0) {
            ++inferredFlags;
        }
    }
    std::ostringstream j;
    j << "{\"ok\":" << (result.ok ? "true" : "false")
      << ",\"threw\":" << (attempt.threw ? "true" : "false")
      << ",\"exception\":\"" << jsonEscape(attempt.exception) << "\""
      << ",\"policy\":\"" << jsonEscape(result.policy) << "\""
      << ",\"refusal\":\"" << jsonEscape(result.refusal) << "\""
      << ",\"orientation\":{\"flippedFaces\":" << o.flippedFaces
      << ",\"flippedMaskCount\":" << flippedMask
      << ",\"misorientedEdgesBefore\":" << o.misorientedEdgesBefore
      << ",\"misorientedEdgesAfter\":" << o.misorientedEdgesAfter
      << ",\"nonManifoldEdges\":" << o.nonManifoldEdges
      << ",\"components\":" << o.components << "}"
      << ",\"fill\":{\"ok\":" << (f.ok ? "true" : "false")
      << ",\"refusal\":\"" << jsonEscape(f.refusal) << "\""
      << ",\"boundaryLoops\":" << f.boundaryLoops
      << ",\"filledLoops\":" << f.filledLoops
      << ",\"inferredFaces\":" << f.inferredFaces
      << ",\"inferredFlagCount\":" << inferredFlags
      << ",\"inferredArea\":" << jsonNumber(f.inferredArea)
      << ",\"observedArea\":" << jsonNumber(f.observedArea)
      << ",\"boundaryEdgesAfter\":" << f.boundaryEdgesAfter
      << ",\"nonManifoldEdges\":" << f.nonManifoldEdges
      << ",\"misorientedEdgesAfter\":" << f.misorientedEdgesAfter
      << ",\"capIntersections\":" << f.capIntersections
      << ",\"capContacts\":" << f.capContacts
      << ",\"liftedLoops\":" << f.liftedLoops
      << ",\"closedComponents\":" << f.closedComponents
      << ",\"tolerance\":" << jsonNumber(f.tolerance)
      << ",\"candidatePairs\":" << f.candidatePairs << "}"
      << ",\"report\":{\"bytes\":" << rep.bytes
      << ",\"vertices\":" << rep.vertices
      << ",\"triangles\":" << rep.triangles
      << ",\"textureWidth\":" << rep.textureWidth
      << ",\"textureHeight\":" << rep.textureHeight
      << ",\"pngBytes\":" << rep.pngBytes
      << ",\"indicesUint16\":" << (rep.indicesUint16 ? "true" : "false")
      << ",\"inferredFaces\":" << rep.inferredFaces << ",\"warnings\":[";
    for (std::size_t i = 0; i < rep.warnings.size(); ++i) {
        j << (i == 0 ? "" : ",") << "\"" << jsonEscape(rep.warnings[i]) << "\"";
    }
    j << "]},\"validation\":{\"ok\":" << (val.ok ? "true" : "false")
      << ",\"errors\":[";
    for (std::size_t i = 0; i < val.errors.size(); ++i) {
        j << (i == 0 ? "" : ",") << "\"" << jsonEscape(val.errors[i]) << "\"";
    }
    j << "],\"vertices\":" << val.vertices
      << ",\"triangles\":" << val.triangles
      << ",\"textureWidth\":" << val.textureWidth
      << ",\"textureHeight\":" << val.textureHeight
      << ",\"nonFiniteValues\":" << val.nonFiniteValues
      << ",\"uvOutOfRange\":" << val.uvOutOfRange
      << ",\"maxNormalError\":" << jsonNumber(val.maxNormalError)
      << ",\"hasFillPrimitive\":" << (val.hasFillPrimitive ? "true" : "false")
      << ",\"fillVertices\":" << val.fillVertices
      << ",\"fillTriangles\":" << val.fillTriangles
      << ",\"fillIndexOutOfRange\":" << val.fillIndexOutOfRange << "}"
      << ",\"roundtrip\":{\"positionUvMultisetMismatches\":" << attempt.posUvMismatch
      << ",\"triangleVsOrientedMismatches\":" << attempt.triMismatch
      << ",\"prim0Vertices\":" << attempt.prim0Vertices
      << ",\"prim0Indices\":" << attempt.prim0Indices
      << ",\"pngBytes\":" << attempt.pngBytes << "}"
      << ",\"seconds\":" << jsonNumber(attempt.seconds) << "}";
    return j.str();
}

bool writeTextFile(const std::filesystem::path& path, const std::string& text)
{
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        return false;
    }
    out << text;
    out.close();
    return static_cast<bool>(out);
}

struct CaseDef {
    const char* name;
    bool expectedWatertightOk;
    const char* refusalNeedle;
    bool expectInferredPositive;
};

int runCases(const std::string& specName, const std::filesystem::path& outDir,
             const std::filesystem::path& jsonPath)
{
    const Spec spec = makeSpec(specName);
    std::error_code ec;
    std::filesystem::create_directories(outDir, ec);
    if (ec) {
        std::cerr << "run: cannot create out dir " << outDir << "\n";
        return 3;
    }
    const std::vector<CaseDef> cases{
        {"closed", true, "", false},
        {"hole_small", true, "", true},
        {"separated", true, "", true},
        {"large_hole_refuse", false, "inferred fill area", false},
        {"nonmanifold_refuse", false, "not a valid orientable surface", false},
        {"intersecting_refuse", false, "observed face pairs are invalid", false},
    };
    std::ostringstream all;
    all << "{\"schema\":\"w71-probe-v1\",\"spec\":\"" << spec.name << "\",\"cases\":[";
    bool allStructural = true;
    bool firstCase = true;
    for (const CaseDef& def : cases) {
        const auto caseStart = std::chrono::steady_clock::now();
        BuiltCase built = buildCase(def.name, spec);
        const arcmesh::Mesh& mesh = built.mesh;
        const arcmesh::MeshAudit audit = arcmesh::auditMesh(mesh);
        const std::string rawHashBefore = meshHashFull(mesh);
        const std::vector<std::uint32_t> loopVerts = boundaryVertexList(mesh);

        const auto atlasStart = std::chrono::steady_clock::now();
        arcmesh::AtlasOptions atlasOptions;
        atlasOptions.targetAtlasSize = 512;
        atlasOptions.gutter = 4;
        atlasOptions.texelsPerUnit = 150.0;
        atlasOptions.maxChartAngleDegrees = 54.0;
        const arcmesh::AtlasLayout layout = arcmesh::buildAtlasCompact(mesh, atlasOptions);
        std::string atlasError;
        const bool atlasValid = arcmesh::validateAtlas(layout, &atlasError);
        const double secAtlas = secondsSince(atlasStart);
        const std::string layoutHashBefore = layoutHash(layout);

        arcmesh::Texture texture;
        texture.resize(layout.width, layout.height);
        for (std::uint32_t y = 0; y < layout.height; ++y) {
            for (std::uint32_t x = 0; x < layout.width; ++x) {
                const double u = (static_cast<double>(x) + 0.5) /
                                 static_cast<double>(layout.width);
                const double v = (static_cast<double>(y) + 0.5) /
                                 static_cast<double>(layout.height);
                const std::array<double, 3> rgb = patternUV(spec, u, v);
                float* px = texture.pixel(x, y);
                px[0] = static_cast<float>(rgb[0]);
                px[1] = static_cast<float>(rgb[1]);
                px[2] = static_cast<float>(rgb[2]);
                const std::size_t index = texture.index(x, y);
                texture.valid[index] = 1;
                texture.gutter[index] = 0;
                texture.sourceView[index] = 0;
                texture.sampleCount[index] = 1;
            }
        }
        const std::string textureHashBefore = textureHash(texture);

        // Seam duplication around the boundary loop (layout copies).
        std::map<std::uint32_t, std::size_t> sourceCounts;
        for (const auto& av : layout.vertices) {
            ++sourceCounts[av.sourceVertex];
        }
        std::size_t loopSeamVertices = 0;
        for (const std::uint32_t v : loopVerts) {
            if (sourceCounts[v] >= 2) {
                ++loopSeamVertices;
            }
        }

        // Dumps for the independent oracle (float32-exact decimals).
        std::ostringstream rawJson;
        rawJson << "{\"positions\":[";
        for (std::size_t i = 0; i < mesh.vertices.size(); ++i) {
            const auto& p = mesh.vertices[i].position;
            rawJson << (i == 0 ? "" : ",") << "[" << jsonFloat32(static_cast<float>(p.x))
                    << "," << jsonFloat32(static_cast<float>(p.y)) << ","
                    << jsonFloat32(static_cast<float>(p.z)) << "]";
        }
        rawJson << "],\"componentOfVertex\":[";
        for (std::size_t i = 0; i < built.componentOfVertex.size(); ++i) {
            rawJson << (i == 0 ? "" : ",") << built.componentOfVertex[i];
        }
        rawJson << "],\"triangles\":[";
        for (std::size_t i = 0; i < mesh.triangles.size(); ++i) {
            rawJson << (i == 0 ? "" : ",") << "[" << mesh.triangles[i][0] << ","
                    << mesh.triangles[i][1] << "," << mesh.triangles[i][2] << "]";
        }
        rawJson << "]}\n";
        const bool rawDumpOk =
            writeTextFile(outDir / (std::string(def.name) + "_raw.json"), rawJson.str());

        std::ostringstream layoutJson;
        layoutJson << "{\"width\":" << layout.width << ",\"height\":" << layout.height
                   << ",\"vertices\":[";
        for (std::size_t i = 0; i < layout.vertices.size(); ++i) {
            const auto& av = layout.vertices[i];
            layoutJson << (i == 0 ? "" : ",") << "[" << av.sourceVertex << ","
                       << jsonFloat32(av.uv.u) << "," << jsonFloat32(av.uv.v) << "]";
        }
        layoutJson << "],\"triangles\":[";
        for (std::size_t i = 0; i < layout.triangles.size(); ++i) {
            layoutJson << (i == 0 ? "" : ",") << "[" << layout.triangles[i][0] << ","
                       << layout.triangles[i][1] << "," << layout.triangles[i][2] << "]";
        }
        layoutJson << "],\"chartTriangles\":[";
        for (std::size_t i = 0; i < layout.chartTriangles.size(); ++i) {
            layoutJson << (i == 0 ? "" : ",") << layout.chartTriangles[i];
        }
        layoutJson << "]}\n";
        const bool layoutDumpOk =
            writeTextFile(outDir / (std::string(def.name) + "_layout.json"), layoutJson.str());

        // Paired exports on identical caller inputs.
        const std::filesystem::path preservePath =
            outDir / (std::string(def.name) + "_preserve.glb");
        const Attempt preserve =
            runExport(mesh, layout, texture, "preserve", preservePath);
        const std::string rawHashAfterPreserve = meshHashFull(mesh);

        const std::filesystem::path watertightPath =
            outDir / (std::string(def.name) + "_watertight.glb");
        std::string sentinelBeforeHash;
        std::string sentinelContent;
        if (!def.expectedWatertightOk) {
            sentinelContent = std::string("W71-SENTINEL-") + def.name + "-" + spec.name + "\n";
            writeTextFile(watertightPath, sentinelContent);
            sentinelBeforeHash = fileHashHex(watertightPath);
        }
        const Attempt watertight =
            runExport(mesh, layout, texture, "watertight", watertightPath);
        std::string sentinelAfterHash;
        bool sentinelUnchanged = false;
        if (!def.expectedWatertightOk) {
            sentinelAfterHash = fileHashHex(watertightPath);
            std::ifstream in(watertightPath, std::ios::binary);
            const std::string after((std::istreambuf_iterator<char>(in)),
                                    std::istreambuf_iterator<char>());
            sentinelUnchanged = after == sentinelContent;
        }
        bool absentChecked = false;
        bool absentStill = false;
        if (std::string(def.name) == "nonmanifold_refuse") {
            const std::filesystem::path absentPath =
                outDir / (std::string(def.name) + "_watertight_absent.glb");
            (void)runExport(mesh, layout, texture, "watertight", absentPath);
            absentChecked = true;
            absentStill = !std::filesystem::exists(absentPath);
        }
        const std::string rawHashAfterWatertight = meshHashFull(mesh);
        const std::string layoutHashAfter = layoutHash(layout);
        const std::string textureHashAfter = textureHash(texture);
        const bool rawUnmodified = rawHashBefore == rawHashAfterPreserve &&
                                   rawHashBefore == rawHashAfterWatertight;
        const bool inputsUnmodified = rawUnmodified &&
                                      layoutHashBefore == layoutHashAfter &&
                                      textureHashBefore == textureHashAfter;

        const bool atlasOk = atlasValid && atlasError.empty() &&
                             layout.triangles.size() == mesh.triangles.size();
        const bool preserveOk = !preserve.threw && preserve.result.ok &&
                                preserve.result.policy == "preserve" &&
                                preserve.result.report.inferredFaces == 0 &&
                                preserve.validation.ok && preserve.validation.errors.empty() &&
                                !preserve.validation.hasFillPrimitive &&
                                preserve.posUvMismatch == 0 && preserve.triMismatch == 0;
        const bool flipsOk =
            preserve.result.orientation.flippedFaces == built.flippedFaces.size() &&
            watertight.result.orientation.flippedFaces == built.flippedFaces.size();
        const bool seamOk = !(std::string(def.name) == "hole_small" ||
                              std::string(def.name) == "separated") ||
                            (loopSeamVertices >= 1 && layout.duplicateVertices > 0);
        bool watertightVerdictOk = false;
        if (def.expectedWatertightOk) {
            const bool inferredOk = def.expectInferredPositive
                                        ? (watertight.result.fill.inferredFaces > 0 &&
                                           watertight.result.report.inferredFaces > 0)
                                        : (watertight.result.fill.inferredFaces == 0 &&
                                           watertight.result.report.inferredFaces == 0);
            watertightVerdictOk =
                !watertight.threw && watertight.result.ok &&
                watertight.result.policy == "watertight" &&
                watertight.result.refusal.empty() && watertight.result.fill.ok &&
                watertight.result.fill.boundaryEdgesAfter == 0 &&
                watertight.result.fill.nonManifoldEdges == 0 &&
                watertight.result.fill.misorientedEdgesAfter == 0 &&
                watertight.result.report.inferredFaces ==
                    watertight.result.fill.inferredFaces &&
                watertight.validation.ok && watertight.validation.errors.empty() &&
                watertight.validation.hasFillPrimitive ==
                    (watertight.result.fill.inferredFaces > 0) &&
                watertight.validation.fillTriangles ==
                    watertight.result.fill.inferredFaces &&
                watertight.posUvMismatch == 0 && watertight.triMismatch == 0 && inferredOk;
        } else {
            watertightVerdictOk =
                !watertight.threw && !watertight.result.ok &&
                watertight.result.policy == "watertight" &&
                watertight.result.refusal.find(def.refusalNeedle) != std::string::npos &&
                !watertight.result.fill.ok &&
                watertight.result.report.bytes == 0 &&
                watertight.result.report.inferredFaces == 0 && sentinelUnchanged &&
                sentinelBeforeHash == sentinelAfterHash &&
                (!absentChecked || absentStill);
        }
        const bool structuralOk = atlasOk && preserveOk && flipsOk && seamOk &&
                                  watertightVerdictOk && inputsUnmodified && rawDumpOk &&
                                  layoutDumpOk;
        allStructural = allStructural && structuralOk;

        std::vector<std::size_t> compCounts;
        for (const int c : built.componentOfVertex) {
            if (static_cast<std::size_t>(c) >= compCounts.size()) {
                compCounts.resize(static_cast<std::size_t>(c) + 1, 0);
            }
            ++compCounts[static_cast<std::size_t>(c)];
        }
        if (!firstCase) {
            all << ",";
        }
        firstCase = false;
        all << "{\"name\":\"" << def.name << "\""
            << ",\"expectedWatertightOk\":" << (def.expectedWatertightOk ? "true" : "false")
            << ",\"expectedRefusalNeedle\":\"" << jsonEscape(def.refusalNeedle) << "\""
            << ",\"expectInferredPositive\":" << (def.expectInferredPositive ? "true" : "false")
            << ",\"raw\":{\"vertices\":" << mesh.vertices.size()
            << ",\"triangles\":" << mesh.triangles.size()
            << ",\"hashBefore\":\"" << rawHashBefore << "\""
            << ",\"hashAfterPreserve\":\"" << rawHashAfterPreserve << "\""
            << ",\"hashAfterWatertight\":\"" << rawHashAfterWatertight << "\""
            << ",\"unmodified\":" << (rawUnmodified ? "true" : "false")
            << ",\"flippedFaceIndices\":[";
        for (std::size_t i = 0; i < built.flippedFaces.size(); ++i) {
            all << (i == 0 ? "" : ",") << built.flippedFaces[i];
        }
        all << "],\"flippedFaceCount\":" << built.flippedFaces.size()
            << ",\"holeCentreVertex\":" << built.holeCentreVertex
            << ",\"componentVertexCounts\":[";
        for (std::size_t i = 0; i < compCounts.size(); ++i) {
            all << (i == 0 ? "" : ",") << compCounts[i];
        }
        all << "],\"boundaryVertexIndices\":[";
        for (std::size_t i = 0; i < loopVerts.size(); ++i) {
            all << (i == 0 ? "" : ",") << loopVerts[i];
        }
        all << "],\"boundaryVertexCount\":" << loopVerts.size()
            << ",\"audit\":{\"boundaryEdges\":" << audit.boundaryEdges
            << ",\"nonManifoldEdges\":" << audit.nonManifoldEdges
            << ",\"misorientedEdges\":" << audit.misorientedEdges
            << ",\"repeatedIndexTriangles\":" << audit.repeatedIndexTriangles
            << ",\"edges\":" << audit.edges
            << ",\"components\":" << audit.components
            << ",\"largestComponentFaces\":" << audit.largestComponentFaces
            << ",\"largestComponentFaceFraction\":"
            << jsonNumber(audit.largestComponentFaceFraction)
            << ",\"eulerCharacteristic\":" << audit.eulerCharacteristic
            << ",\"signedVolume\":" << jsonNumber(audit.signedVolume) << "}}"
            << ",\"atlas\":{\"valid\":" << (atlasValid ? "true" : "false")
            << ",\"error\":\"" << jsonEscape(atlasError) << "\""
            << ",\"width\":" << layout.width << ",\"height\":" << layout.height
            << ",\"requestedAtlasSize\":" << layout.requestedAtlasSize
            << ",\"vertices\":" << layout.vertices.size()
            << ",\"triangles\":" << layout.triangles.size()
            << ",\"duplicateVertices\":" << layout.duplicateVertices
            << ",\"charts\":" << layout.charts.size()
            << ",\"seamEdges\":" << layout.charting.seamEdges
            << ",\"seamVertices\":" << layout.charting.seamVertices
            << ",\"flippedTriangles\":" << layout.flippedTriangles
            << ",\"maxDistortion\":" << jsonNumber(layout.maxDistortion)
            << ",\"coverage\":" << jsonNumber(layout.coverage)
            << ",\"texelsPerUnit\":" << jsonNumber(layout.texelsPerUnit)
            << ",\"holeLoopSeamVertexCount\":" << loopSeamVertices
            << ",\"hashBefore\":\"" << layoutHashBefore << "\""
            << ",\"hashAfter\":\"" << layoutHashAfter << "\""
            << ",\"unchanged\":" << (layoutHashBefore == layoutHashAfter ? "true" : "false")
            << "}"
            << ",\"texture\":{\"width\":" << texture.width
            << ",\"height\":" << texture.height
            << ",\"hashBefore\":\"" << textureHashBefore << "\""
            << ",\"hashAfter\":\"" << textureHashAfter << "\""
            << ",\"unchanged\":"
            << (textureHashBefore == textureHashAfter ? "true" : "false") << "}"
            << ",\"preserve\":" << exportBlockJson(preserve)
            << ",\"watertight\":" << exportBlockJson(watertight)
            << ",\"sentinel\":{\"checked\":"
            << (!def.expectedWatertightOk ? "true" : "false")
            << ",\"beforeHash\":\"" << sentinelBeforeHash << "\""
            << ",\"afterHash\":\"" << sentinelAfterHash << "\""
            << ",\"unchanged\":" << (sentinelUnchanged ? "true" : "false") << "}"
            << ",\"absentAttempt\":{\"checked\":" << (absentChecked ? "true" : "false")
            << ",\"stillAbsent\":" << (absentStill ? "true" : "false") << "}"
            << ",\"structuralOk\":" << (structuralOk ? "true" : "false")
            << ",\"seconds\":{\"atlas\":" << jsonNumber(secAtlas)
            << ",\"preserve\":" << jsonNumber(preserve.seconds)
            << ",\"watertight\":" << jsonNumber(watertight.seconds)
            << ",\"total\":" << jsonNumber(secondsSince(caseStart)) << "}}";
        std::cout << "CASEW71 spec=" << spec.name << " case=" << def.name
                  << " raw=" << mesh.vertices.size() << "x" << mesh.triangles.size()
                  << " preserveOk=" << (preserve.result.ok ? 1 : 0)
                  << " watertightOk=" << (watertight.result.ok ? 1 : 0)
                  << " inferred=" << watertight.result.fill.inferredFaces
                  << " structuralOk=" << (structuralOk ? 1 : 0) << "\n";
    }
    all << "],\"structuralOkAll\":" << (allStructural ? "true" : "false") << "}\n";
    if (!writeTextFile(jsonPath, all.str())) {
        std::cerr << "run: cannot write json " << jsonPath << "\n";
        return 3;
    }
    return allStructural ? 0 : 1;
}

} // namespace

int main(int argc, char** argv)
{
    try {
        if (argc >= 2 && std::string(argv[1]) == "run") {
            if (argc != 5) {
                std::cerr << "usage: w71_probe run <spec> <out-dir> <json-out>\n";
                return 2;
            }
            return runCases(argv[2], argv[3], argv[4]);
        }
        std::cerr << "usage: w71_probe run <spec> <out-dir> <json-out>\n";
        return 2;
    } catch (const std::exception& error) {
        std::cerr << "w71_probe failed: " << error.what() << "\n";
        return 3;
    }
}
