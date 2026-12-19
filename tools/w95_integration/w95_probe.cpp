// W95 CPU-only production-path probe (evaluation only).
//
// The same source is linked twice: w95_probe_base against the preserved
// pre-W95 src/app/surface_export.cpp, w95_probe_cand against the current
// production src/app/surface_export.cpp. Both variants call the real
// exportGlbChecked seam (no overlay anywhere); the only difference is the
// localized normal repair inside the candidate TU. Geometry/image libraries
// are the current production TUs in both links.
//
// Modes: export (--spec --policy --glb --out), export-ply (--ply --glb
// --out), corrupt (--work-dir --out), validate (--glb --out).

#include "surface_export.h"

#include "geometry/atlas.h"
#include "geometry/glb.h"
#include "geometry/ply.h"
#include "geometry/texture.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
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

#ifndef W95_CANDIDATE
#define W95_CANDIDATE 0
#endif

namespace {

using Clock = std::chrono::steady_clock;

const char* variantName()
{
    return W95_CANDIDATE ? "cand" : "base";
}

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
                 << static_cast<unsigned int>(static_cast<unsigned char>(ch)) << std::dec
                 << std::setfill(' ');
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

void writeOut(const std::filesystem::path& outPath, const std::string& text)
{
    std::ofstream fout(outPath, std::ios::trunc);
    if (!fout) {
        throw std::runtime_error("could not open output JSON: " + outPath.string());
    }
    fout << text;
    fout.close();
    if (!fout) {
        throw std::runtime_error("failed writing output JSON");
    }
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
        throw std::runtime_error("truncated W95 spec");
    }
}

arcmesh::Texture makeProceduralTexture(std::uint32_t tw, std::uint32_t th)
{
    arcmesh::Texture texture;
    texture.resize(tw, th);
    for (std::uint32_t y = 0; y < th; ++y) {
        for (std::uint32_t x = 0; x < tw; ++x) {
            const std::size_t idx = texture.index(x, y);
            const double fx = tw > 1 ? static_cast<double>(x) / static_cast<double>(tw - 1) : 0.0;
            const double fy = th > 1 ? static_cast<double>(y) / static_cast<double>(th - 1) : 0.0;
            texture.rgb[idx * 3 + 0] = static_cast<float>(fx);
            texture.rgb[idx * 3 + 1] = static_cast<float>(fy);
            texture.rgb[idx * 3 + 2] = static_cast<float>((fx + fy) * 0.5);
            texture.valid[idx] = 1;
            texture.gutter[idx] = 0;
            texture.sourceView[idx] = -1;
            texture.sampleCount[idx] = 1;
        }
    }
    return texture;
}

SpecData loadSpec(const std::filesystem::path& path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("could not open spec " + path.string());
    }
    char magic[8] = {};
    in.read(magic, 8);
    if (!in || std::string(magic, 8) != "W95SPEC1") {
        throw std::runtime_error("bad W95 spec magic");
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
        throw std::runtime_error("implausible W95 spec header");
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
        std::vector<std::uint32_t> sources;
        sources.reserve(spec.layout.vertices.size());
        for (const auto& v : spec.layout.vertices) {
            sources.push_back(v.sourceVertex);
        }
        std::sort(sources.begin(), sources.end());
        sources.erase(std::unique(sources.begin(), sources.end()), sources.end());
        spec.layout.duplicateVertices = spec.layout.vertices.size() - sources.size();
    }
    spec.texture = makeProceduralTexture(tw, th);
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

struct ExportRun {
    bool threw = false;
    bool refused = false;
    std::string message;
    std::string phase;
    arcmesh::GlbReport report;
    bool reportPresent = false;
    arcmesh::GlbValidation validation;
    bool validationPresent = false;
    arcmesh::app::surface::ExportResult exported;
    bool haveExported = false;
};

ExportRun runExport(const arcmesh::Mesh& mesh, const arcmesh::AtlasLayout& layout,
                    const arcmesh::Texture& texture, const std::filesystem::path& glbPath,
                    const std::string& policy)
{
    ExportRun run;
    try {
        run.phase = "exportGlbChecked";
        arcmesh::app::surface::GlbRequest request;
        request.output = glbPath;
        request.metricScale = false;
        request.exportPolicy = policy;
        run.exported = arcmesh::app::surface::exportGlbChecked(mesh, layout, texture, request);
        run.haveExported = true;
        if (!run.exported.ok) {
            run.refused = true;
            run.message = run.exported.refusal;
            run.phase = "refusal";
            return run;
        }
        run.report = run.exported.report;
        run.reportPresent = true;
        run.phase = "validateGlb";
        run.validation = arcmesh::validateGlb(glbPath);
        run.validationPresent = true;
        run.phase = "";
    } catch (const std::exception& error) {
        run.threw = true;
        run.message = error.what();
    }
    return run;
}

std::string callerJson(const std::string& meshBefore, const std::string& layoutBefore,
                       const std::string& textureBefore, const arcmesh::Mesh& mesh,
                       const arcmesh::AtlasLayout& layout, const arcmesh::Texture& texture)
{
    const std::string meshAfter = meshChecksum(mesh);
    const std::string layoutAfter = layoutChecksum(layout);
    const std::string textureAfter = textureChecksum(texture);
    std::string out = "{";
    out += "\"meshEqual\":" + std::string(meshBefore == meshAfter ? "true" : "false");
    out += ",\"layoutEqual\":" + std::string(layoutBefore == layoutAfter ? "true" : "false");
    out += ",\"textureEqual\":" + std::string(textureBefore == textureAfter ? "true" : "false");
    out += ",\"meshChecksumBefore\":" + jsonString(meshBefore);
    out += ",\"layoutChecksumBefore\":" + jsonString(layoutBefore);
    out += ",\"textureChecksumBefore\":" + jsonString(textureBefore);
    out += "}";
    return out;
}

// ------------------------------------------------------------ export mode

int exportSpecMain(const Args& parsed)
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

    const auto t0 = Clock::now();
    const ExportRun run = runExport(spec.mesh, spec.layout, spec.texture, glbPath, policy);
    const double wall = std::chrono::duration<double>(Clock::now() - t0).count();

    std::size_t orientFlipped = 0;
    std::size_t orientNonManifold = 0;
    std::size_t orientMisAfter = 0;
    std::size_t fillFaces = 0;
    std::size_t fillLoops = 0;
    std::size_t fillMeshTris = 0;
    std::size_t fillMeshVerts = 0;
    std::size_t inferredFlagCount = 0;
    if (run.haveExported) {
        orientFlipped = run.exported.orientation.flippedFaces;
        orientNonManifold = run.exported.orientation.nonManifoldEdges;
        orientMisAfter = run.exported.orientation.misorientedEdgesAfter;
        if (policy == "watertight") {
            fillFaces = run.exported.fill.inferredFaces;
            fillLoops = run.exported.fill.boundaryLoops;
            fillMeshTris = run.exported.fill.mesh.triangles.size();
            fillMeshVerts = run.exported.fill.mesh.vertices.size();
            inferredFlagCount = static_cast<std::size_t>(
                std::count(run.exported.fill.inferred.begin(), run.exported.fill.inferred.end(), 1));
        }
    }

    std::string out = "{\n";
    out += "\"variant\":" + jsonString(variantName()) + ",\n";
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
    out += fileJson(glbPath, run.threw, run.message, run.report, run.reportPresent, run.validation,
                    run.validationPresent);
    out += ",\n\"refused\":" + std::string(run.refused ? "true" : "false");
    out += ",\"phase\":" + jsonString(run.phase);
    out += ",\n\"callerUnchanged\":";
    out += callerJson(meshBefore, layoutBefore, textureBefore, spec.mesh, spec.layout, spec.texture);
    out += ",\n\"wallSeconds\":" + num(wall) + "\n}\n";
    writeOut(outPath, out);
    std::cout << "W95PROBE export variant=" << variantName() << " policy=" << policy
              << " threw=" << (run.threw ? "true" : "false")
              << " refused=" << (run.refused ? "true" : "false") << " wall=" << wall << "\n";
    return run.threw ? 1 : 0;
}

// ------------------------------------------------------------ export-ply mode

int exportPlyMain(const Args& parsed)
{
    const std::filesystem::path plyPath = parsed.need("ply");
    const std::filesystem::path glbPath = parsed.need("glb");
    const std::filesystem::path outPath = parsed.need("out");
    const std::uint32_t atlasCap = static_cast<std::uint32_t>(std::stoul(parsed.get("atlas-cap", "512")));
    const std::uint32_t gutter = static_cast<std::uint32_t>(std::stoul(parsed.get("gutter", "4")));

    const auto t0 = Clock::now();
    const arcmesh::PlyReadResult read = arcmesh::readPly(plyPath);
    const arcmesh::Mesh& mesh = read.mesh;
    arcmesh::AtlasOptions atlasOptions;
    atlasOptions.targetAtlasSize = atlasCap;
    atlasOptions.gutter = gutter;
    atlasOptions.texelsPerUnit = 0.0;
    atlasOptions.minChartTriangles = 0;
    const arcmesh::AtlasLayout layout = arcmesh::buildAtlasCompact(mesh, atlasOptions);
    std::string atlasError;
    const bool atlasValid = arcmesh::validateAtlas(layout, &atlasError);
    if (layout.vertices.empty() || layout.triangles.empty() || layout.width == 0 || layout.height == 0) {
        throw std::runtime_error("atlas layout is empty");
    }
    const arcmesh::Texture texture = makeProceduralTexture(layout.width, layout.height);
    const std::string meshBefore = meshChecksum(mesh);
    const std::string layoutBefore = layoutChecksum(layout);
    const std::string textureBefore = textureChecksum(texture);
    const std::uint32_t inputMaxRef = referencedMax(layout);

    const ExportRun run = runExport(mesh, layout, texture, glbPath, "preserve");
    const double wall = std::chrono::duration<double>(Clock::now() - t0).count();

    std::string out = "{\n";
    out += "\"variant\":" + jsonString(variantName()) + ",\n";
    out += "\"ply\":" + jsonString(plyPath.string()) + ",\n";
    out += "\"policy\":\"preserve\",\n";
    out += "\"input\":{";
    out += "\"meshVertices\":" + std::to_string(mesh.vertices.size());
    out += ",\"meshTriangles\":" + std::to_string(mesh.triangles.size());
    out += ",\"atlasVertices\":" + std::to_string(layout.vertices.size());
    out += ",\"atlasTriangles\":" + std::to_string(layout.triangles.size());
    out += ",\"maxReferenced\":" + std::to_string(inputMaxRef);
    out += ",\"textureWidth\":" + std::to_string(texture.width);
    out += ",\"textureHeight\":" + std::to_string(texture.height);
    out += ",\"boundaryEdges\":" + std::to_string(read.boundaryEdges);
    out += ",\"nonManifoldEdges\":" + std::to_string(read.nonManifoldEdges);
    out += ",\"misorientedEdges\":" + std::to_string(read.misorientedEdges);
    out += "},\n";
    out += "\"atlas\":{";
    out += "\"width\":" + std::to_string(layout.width);
    out += ",\"height\":" + std::to_string(layout.height);
    out += ",\"requestedAtlasSize\":" + std::to_string(layout.requestedAtlasSize);
    out += ",\"vertices\":" + std::to_string(layout.vertices.size());
    out += ",\"triangles\":" + std::to_string(layout.triangles.size());
    out += ",\"duplicateVertices\":" + std::to_string(layout.duplicateVertices);
    out += ",\"charts\":" + std::to_string(layout.charts.size());
    out += ",\"gutter\":" + std::to_string(layout.gutter);
    out += ",\"valid\":" + std::string(atlasValid ? "true" : "false");
    out += ",\"error\":" + jsonString(atlasError);
    out += "},\n";
    out += "\"orientation\":{";
    out += "\"flippedFaces\":" +
           std::to_string(run.haveExported ? run.exported.orientation.flippedFaces : 0);
    out += ",\"nonManifoldEdges\":" +
           std::to_string(run.haveExported ? run.exported.orientation.nonManifoldEdges : 0);
    out += ",\"misorientedEdgesAfter\":" +
           std::to_string(run.haveExported ? run.exported.orientation.misorientedEdgesAfter : 0);
    out += "},\n";
    out += "\"fill\":{\"inferredFaces\":0,\"boundaryLoops\":0,\"fillMeshTriangles\":0,"
           "\"fillMeshVertices\":0,\"inferredFlagCount\":0},\n";
    out += "\"result\":";
    out += fileJson(glbPath, run.threw, run.message, run.report, run.reportPresent, run.validation,
                    run.validationPresent);
    out += ",\n\"refused\":" + std::string(run.refused ? "true" : "false");
    out += ",\"phase\":" + jsonString(run.phase);
    out += ",\n\"callerUnchanged\":";
    out += callerJson(meshBefore, layoutBefore, textureBefore, mesh, layout, texture);
    out += ",\n\"wallSeconds\":" + num(wall) + "\n}\n";
    writeOut(outPath, out);
    std::cout << "W95PROBE export-ply variant=" << variantName()
              << " threw=" << (run.threw ? "true" : "false") << " wall=" << wall << "\n";
    return run.threw ? 1 : 0;
}

// ------------------------------------------------------------ validate mode

int validateMain(const Args& parsed)
{
    const std::filesystem::path glbPath = parsed.need("glb");
    const std::filesystem::path outPath = parsed.need("out");
    const arcmesh::GlbValidation validation = arcmesh::validateGlb(glbPath);
    std::string out = "{\n";
    out += "\"variant\":" + jsonString(variantName()) + ",\n";
    out += "\"glb\":" + jsonString(glbPath.string()) + ",\n";
    out += "\"validation\":";
    validationJson(validation, true, out);
    out += "\n}\n";
    writeOut(outPath, out);
    std::cout << "W95PROBE validate variant=" << variantName() << " ok=" << (validation.ok ? "true" : "false")
              << "\n";
    return 0;
}

// ------------------------------------------------------------ corrupt mode
//
// Cases run through the production exportGlbChecked seam. The base mesh has
// no mesh triangles, so orientMeshConsistent preserves the hand-set vertex
// normals and the writer's own refusals are reachable exactly as written.

arcmesh::Texture makeTexture4()
{
    return makeProceduralTexture(4, 4);
}

void makeBase(arcmesh::Mesh& mesh, arcmesh::AtlasLayout& layout)
{
    mesh.vertices = {{{0.0, 0.0, 0.0}, {0.0, 0.0, 1.0}, 0.0F},
                     {{1.0, 0.0, 0.0}, {0.0, 0.0, 1.0}, 0.0F},
                     {{1.0, 1.0, 0.0}, {0.0, 0.0, 1.0}, 0.0F},
                     {{0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}, 0.0F}};
    mesh.triangles.clear();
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
    };
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();

    std::vector<CaseDef> cases;
    cases.push_back({"valid_control", false, nullptr});
    cases.push_back({"valid_failing", false,
                     [](arcmesh::Mesh& m, arcmesh::AtlasLayout&, arcmesh::Texture&) {
                         m.vertices[0].normal = {0.0, 0.0, -1.0};
                         m.vertices[1].normal = {0.0, 0.0, -1.0};
                     }});
    cases.push_back({"degenerate_opposed", false,
                     [](arcmesh::Mesh& m, arcmesh::AtlasLayout&, arcmesh::Texture&) {
                         m.vertices[2].position = {2.0, 0.0, 0.0};
                         for (auto& v : m.vertices) {
                             v.normal = {0.0, 0.0, -1.0};
                         }
                     }});
    cases.push_back({"zero_normal", true,
                     [](arcmesh::Mesh& m, arcmesh::AtlasLayout&, arcmesh::Texture&) {
                         m.vertices[1].normal = {0.0, 0.0, 0.0};
                     }});
    cases.push_back({"zero_normal_failing", true,
                     [](arcmesh::Mesh& m, arcmesh::AtlasLayout&, arcmesh::Texture&) {
                         m.vertices[0].normal = {0.0, 0.0, 0.0};
                         m.vertices[1].normal = {0.0, 0.0, 0.0};
                     }});
    cases.push_back({"nonfinite_position", true,
                     [inf](arcmesh::Mesh& m, arcmesh::AtlasLayout&, arcmesh::Texture&) {
                         m.vertices[2].position.x = inf;
                     }});
    cases.push_back({"nonfinite_normal", true,
                     [nan](arcmesh::Mesh& m, arcmesh::AtlasLayout&, arcmesh::Texture&) {
                         m.vertices[1].normal.y = nan;
                     }});
    cases.push_back({"source_oob_launder", true,
                     [](arcmesh::Mesh& m, arcmesh::AtlasLayout& l, arcmesh::Texture&) {
                         m.vertices[0].normal = {0.0, 0.0, -1.0};
                         m.vertices[1].normal = {0.0, 0.0, -1.0};
                         l.vertices.push_back(arcmesh::AtlasVertex{4u, arcmesh::Uv{0.25F, 0.25F}});
                     }});
    cases.push_back({"uv_oob_high", true,
                     [](arcmesh::Mesh&, arcmesh::AtlasLayout& l, arcmesh::Texture&) {
                         l.vertices[2].uv.u = 1.5F;
                     }});
    cases.push_back({"uv_oob_low", true,
                     [](arcmesh::Mesh&, arcmesh::AtlasLayout& l, arcmesh::Texture&) {
                         l.vertices[0].uv.v = -0.25F;
                     }});
    cases.push_back({"triangle_oob_launder", true,
                     [](arcmesh::Mesh& m, arcmesh::AtlasLayout& l, arcmesh::Texture&) {
                         m.vertices[0].normal = {0.0, 0.0, -1.0};
                         m.vertices[1].normal = {0.0, 0.0, -1.0};
                         l.triangles[1][1] = 4;
                     }});
    cases.push_back({"texture_size_mismatch", true,
                     [](arcmesh::Mesh&, arcmesh::AtlasLayout&, arcmesh::Texture& t) {
                         t = makeTexture4();
                         t.resize(2, 2);
                         for (auto& v : t.valid) {
                             v = 1;
                         }
                     }});
    cases.push_back({"empty_atlas_vertices", true,
                     [](arcmesh::Mesh&, arcmesh::AtlasLayout& l, arcmesh::Texture&) {
                         l.vertices.clear();
                         l.triangles.clear();
                         l.chartTriangles.clear();
                     }});

    std::string buffer;
    buffer += "{\n\"mode\":\"corrupt\",\"variant\":";
    buffer += jsonString(variantName());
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
        const ExportRun run = runExport(mesh, layout, texture, glbPath, "preserve");
        if (!first) {
            buffer += ",";
        }
        first = false;
        buffer += "{";
        buffer += "\"name\":" + jsonString(def.name);
        buffer += ",\"expectThrow\":" + std::string(def.expectThrow ? "true" : "false");
        buffer += ",\"result\":";
        buffer += fileJson(glbPath, run.threw, run.message, run.report, run.reportPresent,
                           run.validation, run.validationPresent);
        buffer += ",\"candidatePhase\":" + jsonString(run.phase);
        buffer += "}";
    }
    buffer += "]}\n";
    writeOut(outPath, buffer);
    std::cout << "W95PROBE corrupt variant=" << variantName() << " cases=" << cases.size() << "\n";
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
        if (mode == "export-ply") {
            return exportPlyMain(parsed);
        }
        return exportSpecMain(parsed);
    } catch (const std::exception& exc) {
        std::cerr << "W95PROBE failed: " << exc.what() << '\n';
        return 1;
    }
}
