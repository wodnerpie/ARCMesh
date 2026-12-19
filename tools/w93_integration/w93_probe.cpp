// W93 CPU-only export qualification probe (evaluation only).
//
// The same source is compiled twice:
//   W93_CANDIDATE=0  w93_probe_prod: production glb TU (via the unchanged
//                    W65 geom base library). Baseline exports go through the
//                    actual production exportGlbChecked (preserve/watertight)
//                    and validation through production validateGlb.
//   W93_CANDIDATE=1  w93_probe_cand: generated W93 glb overlay TU (referenced-
//                    maximum writer width + reserved-value validator). The
//                    candidate replicates exportGlbChecked's exact steps
//                    (orientMeshConsistent, the flipped-face slot swap of
//                    surface_export.cpp:27-35, fillBoundaryLoops for
//                    watertight) then applies the unchanged W92 overlay
//                    (tools/w92_integration/w92_overlay.cpp, by reference)
//                    on copies, then the patched writeGlb. For watertight
//                    the overlay runs on the FILL mesh: it appends split
//                    vertices and repoints only observed atlas slots, so
//                    fill triangles/indices are never rewritten and the
//                    inferred flags keep their original meaning.
//
// Modes: export (--spec --policy --glb --out), validate (--glb --out),
// corrupt (--work-dir --out). Fixtures arrive as W93 binary specs written
// by tools/w93_make_controls.py; no PLY/atlas building happens here.

#include "surface_export.h"
#include "w92_overlay.h"

#include "geometry/atlas.h"
#include "geometry/glb.h"
#include "geometry/mesh_orient.h"
#include "geometry/texture.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifndef W93_CANDIDATE
#define W93_CANDIDATE 0
#endif

namespace {

using Clock = std::chrono::steady_clock;

std::string num(double value)
{
    if (value == 0.0) {
        return "0";
    }
    std::ostringstream text;
    text << std::setprecision(17) << value;
    return text.str();
}

std::string jsonString(const std::string& value)
{
    std::ostringstream text;
    text << '"';
    for (const char ch : value) {
        if (ch == '"' || ch == '\\') {
            text << '\\' << ch;
        } else if (static_cast<unsigned char>(ch) < 0x20) {
            text << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                 << static_cast<int>(static_cast<unsigned char>(ch))
                 << std::dec << std::setfill(' ');
        } else {
            text << ch;
        }
    }
    text << '"';
    return text.str();
}

struct Args {
    std::map<std::string, std::string> options;
    [[nodiscard]] std::string need(const std::string& key) const
    {
        const auto it = options.find(key);
        if (it == options.end()) {
            throw std::runtime_error("missing --" + key);
        }
        return it->second;
    }
    [[nodiscard]] std::string get(const std::string& key, const std::string& fallback) const
    {
        const auto it = options.find(key);
        return it == options.end() ? fallback : it->second;
    }
};

Args parseArgs(int count, char* const args[])
{
    Args parsed;
    for (int i = 1; i < count; ++i) {
        const std::string flag = args[i];
        if (flag.rfind("--", 0) != 0 || i + 1 >= count) {
            throw std::runtime_error("bad option: " + flag);
        }
        parsed.options[flag.substr(2)] = args[++i];
    }
    return parsed;
}

std::uint64_t fnvBytes(std::uint64_t hash, const void* data, std::size_t size)
{
    const auto* bytes = static_cast<const std::uint8_t*>(data);
    for (std::size_t i = 0; i < size; ++i) {
        hash ^= bytes[i];
        hash *= 1099511628211ULL;
    }
    return hash;
}

std::string hex64(std::uint64_t value)
{
    std::ostringstream text;
    text << std::hex << std::setw(16) << std::setfill('0') << value;
    return text.str();
}

std::string meshChecksum(const arcmesh::Mesh& mesh)
{
    std::uint64_t hash = 1469598103934665603ULL;
    const auto mixD = [&hash](double v) { hash = fnvBytes(hash, &v, sizeof(v)); };
    const auto mixF = [&hash](float v) { hash = fnvBytes(hash, &v, sizeof(v)); };
    const auto mixU = [&hash](std::uint64_t v) { hash = fnvBytes(hash, &v, sizeof(v)); };
    mixU(mesh.vertices.size());
    for (const auto& v : mesh.vertices) {
        mixD(v.position.x);
        mixD(v.position.y);
        mixD(v.position.z);
        mixD(v.normal.x);
        mixD(v.normal.y);
        mixD(v.normal.z);
        mixF(v.confidence);
    }
    mixU(mesh.triangles.size());
    for (const auto& t : mesh.triangles) {
        for (const auto c : t) {
            mixU(c);
        }
    }
    return hex64(hash);
}

std::string layoutChecksum(const arcmesh::AtlasLayout& layout)
{
    std::uint64_t hash = 1469598103934665603ULL;
    const auto mixF = [&hash](float v) { hash = fnvBytes(hash, &v, sizeof(v)); };
    const auto mixU = [&hash](std::uint64_t v) { hash = fnvBytes(hash, &v, sizeof(v)); };
    mixU(layout.vertices.size());
    for (const auto& v : layout.vertices) {
        mixU(v.sourceVertex);
        mixF(v.uv.u);
        mixF(v.uv.v);
    }
    mixU(layout.triangles.size());
    for (const auto& t : layout.triangles) {
        for (const auto c : t) {
            mixU(c);
        }
    }
    mixU(layout.chartTriangles.size());
    for (const auto c : layout.chartTriangles) {
        mixU(c);
    }
    mixU(layout.width);
    mixU(layout.height);
    return hex64(hash);
}

std::string textureChecksum(const arcmesh::Texture& texture)
{
    std::uint64_t hash = 1469598103934665603ULL;
    const auto mixU = [&hash](std::uint64_t v) { hash = fnvBytes(hash, &v, sizeof(v)); };
    mixU(texture.width);
    mixU(texture.height);
    hash = fnvBytes(hash, texture.rgb.data(), texture.rgb.size() * sizeof(float));
    hash = fnvBytes(hash, texture.valid.data(), texture.valid.size());
    hash = fnvBytes(hash, texture.gutter.data(), texture.gutter.size());
    return hex64(hash);
}

void reportJson(const arcmesh::GlbReport& report, bool present, std::string& out)
{
    out += "{";
    out += "\"present\":" + std::string(present ? "true" : "false");
    if (present) {
        out += ",\"bytes\":" + std::to_string(report.bytes);
        out += ",\"vertices\":" + std::to_string(report.vertices);
        out += ",\"triangles\":" + std::to_string(report.triangles);
        out += ",\"textureWidth\":" + std::to_string(report.textureWidth);
        out += ",\"textureHeight\":" + std::to_string(report.textureHeight);
        out += ",\"pngBytes\":" + std::to_string(report.pngBytes);
        out += ",\"indicesUint16\":" + std::string(report.indicesUint16 ? "true" : "false");
        out += ",\"inferredFaces\":" + std::to_string(report.inferredFaces);
        out += ",\"warnings\":[";
        for (std::size_t i = 0; i < report.warnings.size(); ++i) {
            if (i != 0) {
                out += ",";
            }
            out += jsonString(report.warnings[i]);
        }
        out += "]";
    }
    out += "}";
}

void validationJson(const arcmesh::GlbValidation& validation, bool present, std::string& out)
{
    out += "{";
    out += "\"present\":" + std::string(present ? "true" : "false");
    if (present) {
        out += ",\"ok\":" + std::string(validation.ok ? "true" : "false");
        out += ",\"vertices\":" + std::to_string(validation.vertices);
        out += ",\"triangles\":" + std::to_string(validation.triangles);
        out += ",\"maxNormalError\":" + num(validation.maxNormalError);
        out += ",\"uvOutOfRange\":" + std::to_string(validation.uvOutOfRange);
        out += ",\"nonFiniteValues\":" + std::to_string(validation.nonFiniteValues);
        out += ",\"textureWidth\":" + std::to_string(validation.textureWidth);
        out += ",\"textureHeight\":" + std::to_string(validation.textureHeight);
        out += ",\"hasFillPrimitive\":" + std::string(validation.hasFillPrimitive ? "true" : "false");
        out += ",\"fillVertices\":" + std::to_string(validation.fillVertices);
        out += ",\"fillTriangles\":" + std::to_string(validation.fillTriangles);
        out += ",\"fillIndexOutOfRange\":" + std::to_string(validation.fillIndexOutOfRange);
        out += ",\"errors\":[";
        for (std::size_t i = 0; i < validation.errors.size(); ++i) {
            if (i != 0) {
                out += ",";
            }
            out += jsonString(validation.errors[i]);
        }
        out += "]";
    }
    out += "}";
}

std::string fileJson(const std::filesystem::path& path, bool threw, const std::string& message,
                     const arcmesh::GlbReport& report, bool reportPresent,
                     const arcmesh::GlbValidation& validation, bool validationPresent)
{
    std::error_code ec;
    const bool exists = std::filesystem::exists(path, ec);
    const std::uint64_t size = exists ? std::filesystem::file_size(path, ec) : 0;
    std::string out = "{";
    out += "\"path\":" + jsonString(path.string());
    out += ",\"threw\":" + std::string(threw ? "true" : "false");
    out += ",\"message\":" + jsonString(message);
    out += ",\"exists\":" + std::string(exists ? "true" : "false");
    out += ",\"fileBytes\":" + std::to_string(size);
    out += ",\"report\":";
    reportJson(report, reportPresent, out);
    out += ",\"validation\":";
    validationJson(validation, validationPresent, out);
    out += "}";
    return out;
}

// ------------------------------------------------------------ spec loading

struct SpecData {
    arcmesh::Mesh mesh;
    arcmesh::AtlasLayout layout;
    arcmesh::Texture texture;
};

template <typename T>
void readPod(std::ifstream& in, T& value)
{
    in.read(reinterpret_cast<char*>(&value), sizeof(T));
    if (!in) {
        throw std::runtime_error("truncated W93 spec");
    }
}

SpecData loadSpec(const std::filesystem::path& path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("could not open spec " + path.string());
    }
    char magic[8] = {};
    in.read(magic, 8);
    if (!in || std::string(magic, 8) != "W93SPEC1") {
        throw std::runtime_error("bad W93 spec magic");
    }
    std::uint32_t version = 0, nv = 0, nt = 0, nav = 0, nat = 0, tw = 0, th = 0;
    readPod(in, version);
    readPod(in, nv);
    readPod(in, nt);
    readPod(in, nav);
    readPod(in, nat);
    readPod(in, tw);
    readPod(in, th);
    if (version != 1 || nv > 20000000u || nt > 20000000u || nav > 20000000u ||
        nat > 20000000u || tw == 0 || th == 0) {
        throw std::runtime_error("implausible W93 spec header");
    }
    SpecData spec;
    spec.mesh.vertices.reserve(nv);
    for (std::uint32_t i = 0; i < nv; ++i) {
        arcmesh::MeshVertex v;
        readPod(in, v.position.x);
        readPod(in, v.position.y);
        readPod(in, v.position.z);
        readPod(in, v.normal.x);
        readPod(in, v.normal.y);
        readPod(in, v.normal.z);
        readPod(in, v.confidence);
        spec.mesh.vertices.push_back(v);
    }
    spec.mesh.triangles.reserve(nt);
    for (std::uint32_t i = 0; i < nt; ++i) {
        std::array<std::uint32_t, 3> t{};
        for (auto& c : t) {
            readPod(in, c);
        }
        spec.mesh.triangles.push_back(t);
    }
    spec.layout.vertices.reserve(nav);
    for (std::uint32_t i = 0; i < nav; ++i) {
        arcmesh::AtlasVertex av;
        readPod(in, av.sourceVertex);
        readPod(in, av.uv.u);
        readPod(in, av.uv.v);
        spec.layout.vertices.push_back(av);
    }
    spec.layout.triangles.reserve(nat);
    for (std::uint32_t i = 0; i < nat; ++i) {
        std::array<std::uint32_t, 3> t{};
        for (auto& c : t) {
            readPod(in, c);
        }
        spec.layout.triangles.push_back(t);
    }
    spec.layout.chartTriangles.reserve(nat);
    for (std::uint32_t i = 0; i < nat; ++i) {
        std::uint32_t c = 0;
        readPod(in, c);
        spec.layout.chartTriangles.push_back(c);
    }
    spec.layout.width = tw;
    spec.layout.height = th;
    spec.layout.requestedAtlasSize = tw;
    spec.layout.gutter = 0;
    {
        // duplicateVertices = vertices - distinct sources (production definition)
        std::vector<std::uint32_t> sources;
        sources.reserve(spec.layout.vertices.size());
        for (const auto& v : spec.layout.vertices) {
            sources.push_back(v.sourceVertex);
        }
        std::sort(sources.begin(), sources.end());
        sources.erase(std::unique(sources.begin(), sources.end()), sources.end());
        spec.layout.duplicateVertices = spec.layout.vertices.size() - sources.size();
    }
    spec.texture.resize(tw, th);
    for (std::uint32_t y = 0; y < th; ++y) {
        for (std::uint32_t x = 0; x < tw; ++x) {
            const std::size_t idx = spec.texture.index(x, y);
            const double fx = tw > 1 ? static_cast<double>(x) / static_cast<double>(tw - 1) : 0.0;
            const double fy = th > 1 ? static_cast<double>(y) / static_cast<double>(th - 1) : 0.0;
            spec.texture.rgb[idx * 3 + 0] = static_cast<float>(fx);
            spec.texture.rgb[idx * 3 + 1] = static_cast<float>(fy);
            spec.texture.rgb[idx * 3 + 2] = static_cast<float>((fx + fy) * 0.5);
            spec.texture.valid[idx] = 1;
            spec.texture.gutter[idx] = 0;
            spec.texture.sourceView[idx] = -1;
        }
    }
    return spec;
}

std::uint32_t referencedMax(const arcmesh::AtlasLayout& layout)
{
    std::uint32_t mx = 0;
    for (const auto& t : layout.triangles) {
        for (const auto c : t) {
            mx = std::max(mx, c);
        }
    }
    return mx;
}

// ------------------------------------------------------------ export mode

int exportMain(const Args& parsed)
{
    const std::filesystem::path specPath = parsed.need("spec");
    const std::string policy = parsed.need("policy");
    const std::filesystem::path glbPath = parsed.need("glb");
    const std::filesystem::path outPath = parsed.need("out");
    SpecData spec = loadSpec(specPath);
    const std::string meshBefore = meshChecksum(spec.mesh);
    const std::string layoutBefore = layoutChecksum(spec.layout);
    const std::string textureBefore = textureChecksum(spec.texture);
    const std::uint32_t inputMaxRef = referencedMax(spec.layout);

    arcmesh::GlbReport report;
    arcmesh::GlbValidation validation;
    bool threw = false;
    bool reportPresent = false;
    bool validationPresent = false;
    bool refused = false;
    std::string message;
    std::string phase;
    // provenance recorded for both variants
    std::size_t orientFlipped = 0;
    std::size_t orientNonManifold = 0;
    std::size_t orientMisAfter = 0;
    std::size_t fillFaces = 0;
    std::size_t fillLoops = 0;
    std::size_t fillMeshTris = 0;
    std::size_t fillMeshVerts = 0;
    std::size_t inferredFlagCount = 0;
    // candidate-only overlay record
    bool haveOverlay = false;
    arcmesh::w92::OverlayResult overlay;
    std::uint32_t overlayMaxRef = 0;

    const auto t0 = Clock::now();
    try {
#if W93_CANDIDATE
        phase = "orient";
        const arcmesh::OrientationResult orient = arcmesh::orientMeshConsistent(spec.mesh);
        orientFlipped = orient.flippedFaces;
        orientNonManifold = orient.nonManifoldEdges;
        orientMisAfter = orient.misorientedEdgesAfter;
        arcmesh::AtlasLayout orientedLayout = spec.layout;
        for (std::size_t slot = 0; slot < orientedLayout.triangles.size() &&
                                    slot < orientedLayout.chartTriangles.size();
             ++slot) {
            const std::uint32_t source = orientedLayout.chartTriangles[slot];
            if (source < orient.flippedFaceMask.size() &&
                orient.flippedFaceMask[source] != 0) {
                std::swap(orientedLayout.triangles[slot][1], orientedLayout.triangles[slot][2]);
            }
        }
        const arcmesh::Mesh* exportMesh = &orient.mesh;
        const std::vector<std::uint8_t>* inferred = nullptr;
        arcmesh::FillResult fill;
        bool haveFill = false;
        if (policy == "watertight") {
            if (orient.nonManifoldEdges != 0 || orient.misorientedEdgesAfter != 0) {
                refused = true;
                message = "the oriented mesh is not a valid orientable surface (non-manifold " +
                          std::to_string(orient.nonManifoldEdges) + ", misoriented " +
                          std::to_string(orient.misorientedEdgesAfter) +
                          " edges); export with --export-policy preserve";
                phase = "watertight-refusal";
            } else {
                phase = "fill";
                fill = arcmesh::fillBoundaryLoops(orient.mesh);
                haveFill = true;
                if (!fill.ok) {
                    refused = true;
                    message = fill.refusal;
                    phase = "watertight-refusal";
                } else {
                    exportMesh = &fill.mesh;
                    inferred = &fill.inferred;
                }
            }
        } else if (policy != "preserve") {
            throw std::invalid_argument("policy must be preserve or watertight, got '" + policy + "'");
        }
        if (!refused) {
            if (haveFill) {
                fillFaces = fill.inferredFaces;
                fillLoops = fill.boundaryLoops;
                fillMeshTris = fill.mesh.triangles.size();
                fillMeshVerts = fill.mesh.vertices.size();
                inferredFlagCount = static_cast<std::size_t>(
                    std::count(fill.inferred.begin(), fill.inferred.end(), 1));
            }
            phase = "overlay";
            overlay = arcmesh::w92::prepareOverlayCandidate(*exportMesh, orientedLayout);
            haveOverlay = true;
            overlayMaxRef = referencedMax(overlay.layout);
            phase = "writeGlb";
            arcmesh::GlbExportOptions options;
            options.generator = "ARCMesh";
            options.metricScale = false;
            options.sRGBTexture = true;
            options.inferredFaces = inferred;
            arcmesh::writeGlb(glbPath, overlay.mesh, overlay.layout, spec.texture, options, &report);
            reportPresent = true;
            phase = "validateGlb";
            validation = arcmesh::validateGlb(glbPath);
            validationPresent = true;
            phase = "";
        }
#else
        phase = "exportGlbChecked";
        arcmesh::app::surface::GlbRequest request;
        request.output = glbPath;
        request.metricScale = false;
        request.exportPolicy = policy;
        const arcmesh::app::surface::ExportResult exported =
            arcmesh::app::surface::exportGlbChecked(spec.mesh, spec.layout, spec.texture, request);
        orientFlipped = exported.orientation.flippedFaces;
        orientNonManifold = exported.orientation.nonManifoldEdges;
        orientMisAfter = exported.orientation.misorientedEdgesAfter;
        if (policy == "watertight" && exported.fill.inferredFaces != 0) {
            fillFaces = exported.fill.inferredFaces;
        }
        if (policy == "watertight") {
            fillLoops = exported.fill.boundaryLoops;
            fillMeshTris = exported.fill.mesh.triangles.size();
            fillMeshVerts = exported.fill.mesh.vertices.size();
            inferredFlagCount = static_cast<std::size_t>(
                std::count(exported.fill.inferred.begin(), exported.fill.inferred.end(), 1));
        }
        if (!exported.ok) {
            refused = true;
            message = exported.refusal;
            phase = "watertight-refusal";
        } else {
            report = exported.report;
            reportPresent = true;
            phase = "validateGlb";
            validation = arcmesh::validateGlb(glbPath);
            validationPresent = true;
            phase = "";
        }
#endif
    } catch (const std::exception& exc) {
        threw = true;
        message = exc.what();
    }
    const double wall = std::chrono::duration<double>(Clock::now() - t0).count();

    const std::string meshAfter = meshChecksum(spec.mesh);
    const std::string layoutAfter = layoutChecksum(spec.layout);
    const std::string textureAfter = textureChecksum(spec.texture);

    std::string out = "{\n";
    out += "\"variant\":" + jsonString(std::string(W93_CANDIDATE ? "cand" : "prod")) + ",\n";
    out += "\"spec\":" + jsonString(specPath.string()) + ",\n";
    out += "\"policy\":" + jsonString(policy) + ",\n";
    out += "\"input\":{";
    out += "\"meshVertices\":" + std::to_string(spec.mesh.vertices.size());
    out += ",\"meshTriangles\":" + std::to_string(spec.mesh.triangles.size());
    out += ",\"atlasVertices\":" + std::to_string(spec.layout.vertices.size());
    out += ",\"atlasTriangles\":" + std::to_string(spec.layout.triangles.size());
    out += ",\"maxReferenced\":" + std::to_string(inputMaxRef);
    out += ",\"textureWidth\":" + std::to_string(spec.texture.width);
    out += ",\"textureHeight\":" + std::to_string(spec.texture.height);
    out += "},\n";
    out += "\"orientation\":{";
    out += "\"flippedFaces\":" + std::to_string(orientFlipped);
    out += ",\"nonManifoldEdges\":" + std::to_string(orientNonManifold);
    out += ",\"misorientedEdgesAfter\":" + std::to_string(orientMisAfter);
    out += "},\n";
    out += "\"fill\":{";
    out += "\"inferredFaces\":" + std::to_string(fillFaces);
    out += ",\"boundaryLoops\":" + std::to_string(fillLoops);
    out += ",\"fillMeshTriangles\":" + std::to_string(fillMeshTris);
    out += ",\"fillMeshVertices\":" + std::to_string(fillMeshVerts);
    out += ",\"inferredFlagCount\":" + std::to_string(inferredFlagCount);
    out += "},\n";
    out += "\"result\":";
    out += fileJson(glbPath, threw, message, report, reportPresent, validation, validationPresent);
    out += ",\n\"refused\":" + std::string(refused ? "true" : "false");
    out += ",\"phase\":" + jsonString(phase);
    out += ",\n\"overlay\":{";
    out += "\"present\":" + std::string(haveOverlay ? "true" : "false");
    if (haveOverlay) {
        out += ",\"slotsTotal\":" + std::to_string(overlay.slotsTotal);
        out += ",\"degenerateSlots\":" + std::to_string(overlay.degenerateSlots);
        out += ",\"invalidSlots\":" + std::to_string(overlay.invalidSlots);
        out += ",\"failingSlots\":" + std::to_string(overlay.failingSlots);
        out += ",\"failingMajority\":" + std::to_string(overlay.failingMajority);
        out += ",\"failingSum\":" + std::to_string(overlay.failingSum);
        out += ",\"splitsCount\":" + std::to_string(overlay.splits.size());
        out += ",\"candidateMeshVertices\":" + std::to_string(overlay.mesh.vertices.size());
        out += ",\"candidateMeshTriangles\":" + std::to_string(overlay.mesh.triangles.size());
        out += ",\"candidateAtlasVertices\":" + std::to_string(overlay.layout.vertices.size());
        out += ",\"candidateMaxReferenced\":" + std::to_string(overlayMaxRef);
        out += ",\"splits\":[";
        bool first = true;
        for (const auto& s : overlay.splits) {
            if (!first) {
                out += ",";
            }
            first = false;
            out += "{";
            out += "\"slot\":" + std::to_string(s.slot);
            out += ",\"corner\":" + std::to_string(s.corner);
            out += ",\"sourceFace\":" + std::to_string(s.sourceFace);
            out += ",\"originalAtlasVertex\":" + std::to_string(s.originalAtlasVertex);
            out += ",\"newAtlasVertex\":" + std::to_string(s.newAtlasVertex);
            out += ",\"originalSourceVertex\":" + std::to_string(s.originalSourceVertex);
            out += ",\"newSourceVertex\":" + std::to_string(s.newSourceVertex);
            out += ",\"originalDot\":" + num(s.originalDot);
            out += ",\"geoUnit\":[" + num(s.geoUnit[0]) + "," + num(s.geoUnit[1]) + "," +
                   num(s.geoUnit[2]) + "]";
            out += "}";
        }
        out += "]";
    }
    out += "},\n";
    out += "\"callerUnchanged\":{";
    out += "\"meshEqual\":" + std::string(meshBefore == meshAfter ? "true" : "false");
    out += ",\"layoutEqual\":" + std::string(layoutBefore == layoutAfter ? "true" : "false");
    out += ",\"textureEqual\":" + std::string(textureBefore == textureAfter ? "true" : "false");
    out += ",\"meshChecksumBefore\":" + jsonString(meshBefore);
    out += ",\"layoutChecksumBefore\":" + jsonString(layoutBefore);
    out += ",\"textureChecksumBefore\":" + jsonString(textureBefore);
    out += "},\n";
    out += "\"wallSeconds\":" + num(wall) + "\n}\n";

    std::ofstream fout(outPath, std::ios::trunc);
    if (!fout) {
        throw std::runtime_error("could not open output JSON: " + outPath.string());
    }
    fout << out;
    fout.close();
    if (!fout) {
        throw std::runtime_error("failed writing output JSON");
    }
    std::cout << "W93PROBE export variant=" << (W93_CANDIDATE ? "cand" : "prod")
              << " policy=" << policy << " threw=" << (threw ? "true" : "false")
              << " refused=" << (refused ? "true" : "false")
              << " splits=" << (haveOverlay ? std::to_string(overlay.splits.size()) : std::string("n/a"))
              << " wall=" << wall << "\n";
    return threw ? 1 : 0;
}

// ------------------------------------------------------------ validate mode

int validateMain(const Args& parsed)
{
    const std::filesystem::path glbPath = parsed.need("glb");
    const std::filesystem::path outPath = parsed.need("out");
    const arcmesh::GlbValidation validation = arcmesh::validateGlb(glbPath);
    std::string out = "{\n";
    out += "\"variant\":" + jsonString(std::string(W93_CANDIDATE ? "cand" : "prod")) + ",\n";
    out += "\"glb\":" + jsonString(glbPath.string()) + ",\n";
    out += "\"validation\":";
    validationJson(validation, true, out);
    out += "\n}\n";
    std::ofstream fout(outPath, std::ios::trunc);
    if (!fout) {
        throw std::runtime_error("could not open output JSON: " + outPath.string());
    }
    fout << out;
    fout.close();
    std::cout << "W93PROBE validate variant=" << (W93_CANDIDATE ? "cand" : "prod")
              << " ok=" << (validation.ok ? "true" : "false") << "\n";
    return 0;
}

// ------------------------------------------------------------ corrupt mode

arcmesh::Texture makeTexture4()
{
    arcmesh::Texture texture;
    texture.resize(4, 4);
    for (std::uint32_t y = 0; y < 4; ++y) {
        for (std::uint32_t x = 0; x < 4; ++x) {
            const std::size_t idx = texture.index(x, y);
            texture.rgb[idx * 3 + 0] = static_cast<float>(x) / 3.0F;
            texture.rgb[idx * 3 + 1] = static_cast<float>(y) / 3.0F;
            texture.rgb[idx * 3 + 2] = 0.5F;
            texture.valid[idx] = 1;
            texture.gutter[idx] = 0;
            texture.sourceView[idx] = -1;
        }
    }
    return texture;
}

void makeBase(arcmesh::Mesh& mesh, arcmesh::AtlasLayout& layout)
{
    mesh.vertices = {{{0.0, 0.0, 0.0}, {0.0, 0.0, 1.0}, 0.0F},
                     {{1.0, 0.0, 0.0}, {0.0, 0.0, 1.0}, 0.0F},
                     {{1.0, 1.0, 0.0}, {0.0, 0.0, 1.0}, 0.0F},
                     {{0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}, 0.0F}};
    mesh.triangles = {{{0, 1, 2}, {0, 2, 3}}};
    layout.width = 4;
    layout.height = 4;
    layout.requestedAtlasSize = 4;
    layout.vertices = {{0, {0.0F, 0.0F}}, {1, {1.0F, 0.0F}}, {2, {1.0F, 1.0F}}, {3, {0.0F, 1.0F}}};
    layout.triangles = {{{0, 1, 2}, {0, 2, 3}}};
    layout.triangleArea = {0.5F, 0.5F};
    layout.chartTriangles = {0, 1};
    layout.sourceChart = {0, 0};
    layout.gutter = 0;
    layout.duplicateVertices = 0;
}

int corruptMain(const Args& parsed)
{
    const std::filesystem::path outPath = parsed.need("out");
    const std::filesystem::path workDir = parsed.need("work-dir");
    std::filesystem::create_directories(workDir);

    struct CaseDef {
        std::string name;
        bool expectThrow;
        std::function<void(arcmesh::Mesh&, arcmesh::AtlasLayout&, arcmesh::Texture&)> apply;
        std::vector<std::uint8_t> inferred; // empty = no inferred pointer
        bool useInferred = false;
    };
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();

    std::vector<CaseDef> cases;
    cases.push_back({"valid_control", false, nullptr, {}, false});
    cases.push_back({"valid_failing", false,
                     [](arcmesh::Mesh& m, arcmesh::AtlasLayout&, arcmesh::Texture&) {
                         m.vertices[0].normal = {0.0, 0.0, -1.0};
                         m.vertices[1].normal = {0.0, 0.0, -1.0};
                     }, {}, false});
    cases.push_back({"degenerate_opposed", false,
                     [](arcmesh::Mesh& m, arcmesh::AtlasLayout&, arcmesh::Texture&) {
                         m.vertices[1].position = {1.0, 0.0, 0.0};
                         m.vertices[2].position = {2.0, 0.0, 0.0};
                         for (auto& v : m.vertices) {
                             v.normal = {0.0, 0.0, -1.0};
                         }
                     }, {}, false});
    cases.push_back({"zero_normal", true,
                     [](arcmesh::Mesh& m, arcmesh::AtlasLayout&, arcmesh::Texture&) {
                         m.vertices[1].normal = {0.0, 0.0, 0.0};
                     }, {}, false});
    cases.push_back({"zero_normal_failing_face", true,
                     [](arcmesh::Mesh& m, arcmesh::AtlasLayout&, arcmesh::Texture&) {
                         m.vertices[0].normal = {0.0, 0.0, 0.0};
                         m.vertices[1].normal = {0.0, 0.0, 0.0};
                     }, {}, false});
    cases.push_back({"nonfinite_position", true,
                     [inf](arcmesh::Mesh& m, arcmesh::AtlasLayout&, arcmesh::Texture&) {
                         m.vertices[2].position.x = inf;
                     }, {}, false});
    cases.push_back({"nonfinite_normal", true,
                     [nan](arcmesh::Mesh& m, arcmesh::AtlasLayout&, arcmesh::Texture&) {
                         m.vertices[1].normal.y = nan;
                     }, {}, false});
    cases.push_back({"source_oob", true,
                     [](arcmesh::Mesh&, arcmesh::AtlasLayout& l, arcmesh::Texture&) {
                         l.vertices[1].sourceVertex = 999;
                     }, {}, false});
    cases.push_back({"uv_oob_high", true,
                     [](arcmesh::Mesh&, arcmesh::AtlasLayout& l, arcmesh::Texture&) {
                         l.vertices[2].uv.u = 1.5F;
                     }, {}, false});
    cases.push_back({"uv_oob_low", true,
                     [](arcmesh::Mesh&, arcmesh::AtlasLayout& l, arcmesh::Texture&) {
                         l.vertices[0].uv.v = -0.25F;
                     }, {}, false});
    cases.push_back({"triangle_index_oob", true,
                     [](arcmesh::Mesh&, arcmesh::AtlasLayout& l, arcmesh::Texture&) {
                         l.triangles[0][1] = 999;
                     }, {}, false});
    cases.push_back({"texture_size_mismatch", true,
                     [](arcmesh::Mesh&, arcmesh::AtlasLayout&, arcmesh::Texture& t) {
                         t = makeTexture4();
                         t.resize(2, 2);
                         for (auto& v : t.valid) {
                             v = 1;
                         }
                     }, {}, false});
    cases.push_back({"empty_atlas_vertices", true,
                     [](arcmesh::Mesh&, arcmesh::AtlasLayout& l, arcmesh::Texture&) {
                         l.vertices.clear();
                         l.triangles.clear();
                     }, {}, false});
    cases.push_back({"inferred_valid", false, nullptr, {1, 0}, true});
    cases.push_back({"inferred_size_mismatch", true, nullptr, {1}, true});

    std::string buffer;
    buffer += "{\n\"mode\":\"corrupt\",\"variant\":";
    buffer += jsonString(std::string(W93_CANDIDATE ? "cand" : "prod"));
    buffer += ",\"cases\":[";
    bool first = true;
    for (const auto& def : cases) {
        arcmesh::Mesh mesh;
        arcmesh::AtlasLayout layout;
        arcmesh::Texture texture = makeTexture4();
        makeBase(mesh, layout);
        if (def.apply != nullptr) {
            def.apply(mesh, layout, texture);
        }
        const std::filesystem::path dir = workDir / def.name;
        std::filesystem::create_directories(dir);
        const std::filesystem::path glbPath = dir / "out.glb";

        arcmesh::GlbExportOptions options;
        options.generator = "ARCMesh";
        options.metricScale = false;
        options.sRGBTexture = true;
        options.inferredFaces = def.useInferred ? &def.inferred : nullptr;

        arcmesh::GlbReport report;
        arcmesh::GlbValidation validation;
        bool threw = false;
        bool reportPresent = false;
        bool validationPresent = false;
        std::string message;
        std::string phase;
        arcmesh::w92::OverlayResult overlay;
        bool haveOverlay = false;
        try {
#if W93_CANDIDATE
            phase = "overlay";
            overlay = arcmesh::w92::prepareOverlayCandidate(mesh, layout);
            haveOverlay = true;
            phase = "writeGlb";
            arcmesh::writeGlb(glbPath, overlay.mesh, overlay.layout, texture, options, &report);
#else
            phase = "writeGlb";
            arcmesh::writeGlb(glbPath, mesh, layout, texture, options, &report);
#endif
            reportPresent = true;
            phase = "validateGlb";
            validation = arcmesh::validateGlb(glbPath);
            validationPresent = true;
            phase = "";
        } catch (const std::exception& exc) {
            threw = true;
            message = exc.what();
        }

        if (!first) {
            buffer += ",";
        }
        first = false;
        buffer += "{";
        buffer += "\"name\":" + jsonString(def.name);
        buffer += ",\"expectThrow\":" + std::string(def.expectThrow ? "true" : "false");
        buffer += ",\"result\":";
        buffer += fileJson(glbPath, threw, message, report, reportPresent, validation,
                           validationPresent);
        buffer += ",\"candidatePhase\":" + jsonString(phase);
        buffer += ",\"overlay\":{";
        buffer += "\"present\":" + std::string(haveOverlay ? "true" : "false");
        if (haveOverlay) {
            buffer += ",\"slotsTotal\":" + std::to_string(overlay.slotsTotal);
            buffer += ",\"degenerateSlots\":" + std::to_string(overlay.degenerateSlots);
            buffer += ",\"invalidSlots\":" + std::to_string(overlay.invalidSlots);
            buffer += ",\"failingSlots\":" + std::to_string(overlay.failingSlots);
            buffer += ",\"splitsCount\":" + std::to_string(overlay.splits.size());
        }
        buffer += "}}";
    }
    buffer += "]}\n";
    std::ofstream fout(outPath, std::ios::trunc);
    if (!fout) {
        throw std::runtime_error("could not open output JSON: " + outPath.string());
    }
    fout << buffer;
    fout.close();
    std::cout << "W93PROBE corrupt variant=" << (W93_CANDIDATE ? "cand" : "prod")
              << " cases=" << cases.size() << "\n";
    return 0;
}

} // namespace

int main(int count, char* const args[])
{
    try {
        const Args parsed = parseArgs(count, args);
        const std::string mode = parsed.get("mode", "export");
        if (mode == "corrupt") {
            return corruptMain(parsed);
        }
        if (mode == "validate") {
            return validateMain(parsed);
        }
        return exportMain(parsed);
    } catch (const std::exception& exc) {
        std::cerr << "W93PROBE failed: " << exc.what() << '\n';
        return 1;
    }
}
