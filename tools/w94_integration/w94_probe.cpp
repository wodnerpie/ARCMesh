// W94 CPU-only production GLB index confirmation probe (evaluation only).
//
// Single production variant, no overlay: exports go through the actual
// production arcmesh::app::surface::exportGlbChecked (preserve/watertight)
// linked from the unmodified src/app/surface_export.cpp, and validation /
// reading through the production validateGlb / readGlbGeometry in
// src/geometry/glb.cpp. Fixtures arrive as W94 binary specs written by
// tools/w94_make_controls.py; no PLY/atlas building happens here.
//
// Modes: export (--spec --policy --glb --out), validate (--glb --out).
// Both modes record the validator result AND a readGlbGeometry attempt
// (threw/message/index count/max/FNV-1a hash) so the evaluator can check
// validator/reader agreement on the same file.

#include "surface_export.h"

#include "geometry/atlas.h"
#include "geometry/glb.h"
#include "geometry/texture.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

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

std::string hex64(std::uint64_t value)
{
    std::ostringstream text;
    text << std::hex << std::setw(16) << std::setfill('0') << value;
    return text.str();
}

// FNV-1a 64 over every index as four little-endian bytes (endian-explicit).
std::string indexHash(const std::vector<std::uint32_t>& indices)
{
    std::uint64_t hash = 1469598103934665603ULL;
    for (const auto value : indices) {
        for (int byte = 0; byte < 4; ++byte) {
            hash ^= static_cast<std::uint8_t>((value >> (8 * byte)) & 0xFFu);
            hash *= 1099511628211ULL;
        }
    }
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
        out += ",\"hasFillPrimitive\":" + std::string(validation.hasFillPrimitive ? "true" : "false");
        out += ",\"fillVertices\":" + std::to_string(validation.fillVertices);
        out += ",\"fillTriangles\":" + std::to_string(validation.fillTriangles);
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

struct ReaderOutcome {
    bool threw = false;
    std::string message;
    std::size_t vertexCount = 0;
    std::size_t indexCount = 0;
    std::uint32_t indexMax = 0;
    std::string hash;
};

ReaderOutcome tryRead(const std::filesystem::path& path)
{
    ReaderOutcome outcome;
    try {
        const arcmesh::GlbGeometry geometry = arcmesh::readGlbGeometry(path);
        outcome.vertexCount = geometry.positions.size();
        outcome.indexCount = geometry.indices.size();
        outcome.indexMax = geometry.indices.empty()
                               ? 0u
                               : *std::max_element(geometry.indices.begin(), geometry.indices.end());
        outcome.hash = indexHash(geometry.indices);
    } catch (const std::exception& error) {
        outcome.threw = true;
        outcome.message = error.what();
    }
    return outcome;
}

void readerJson(const ReaderOutcome& reader, std::string& out)
{
    out += "{";
    out += "\"threw\":" + std::string(reader.threw ? "true" : "false");
    out += ",\"message\":" + jsonString(reader.message);
    out += ",\"vertexCount\":" + std::to_string(reader.vertexCount);
    out += ",\"indexCount\":" + std::to_string(reader.indexCount);
    out += ",\"indexMax\":" + std::to_string(reader.indexMax);
    out += ",\"indexHash\":" + jsonString(reader.hash);
    out += "}";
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
        throw std::runtime_error("truncated W94 spec");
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
    if (!in || std::string(magic, 8) != "W94SPEC1") {
        throw std::runtime_error("bad W94 spec magic");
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
        throw std::runtime_error("implausible W94 spec header");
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

// ------------------------------------------------------------ export mode

int exportMain(const Args& parsed)
{
    const std::filesystem::path specPath = parsed.need("spec");
    const std::string policy = parsed.need("policy");
    const std::filesystem::path glbPath = parsed.need("glb");
    const std::filesystem::path outPath = parsed.need("out");
    SpecData spec = loadSpec(specPath);
    const std::uint32_t inputMaxRef = referencedMax(spec.layout);

    arcmesh::GlbReport report;
    arcmesh::GlbValidation validation;
    bool threw = false;
    bool reportPresent = false;
    bool validationPresent = false;
    bool refused = false;
    std::string message;
    ReaderOutcome reader;

    const auto t0 = Clock::now();
    try {
        arcmesh::app::surface::GlbRequest request;
        request.output = glbPath;
        request.metricScale = false;
        request.exportPolicy = policy;
        const arcmesh::app::surface::ExportResult exported =
            arcmesh::app::surface::exportGlbChecked(spec.mesh, spec.layout, spec.texture, request);
        if (!exported.ok) {
            refused = true;
            message = exported.refusal;
        } else {
            report = exported.report;
            reportPresent = true;
            validation = arcmesh::validateGlb(glbPath);
            validationPresent = true;
            reader = tryRead(glbPath);
        }
    } catch (const std::exception& exc) {
        threw = true;
        message = exc.what();
    }
    const double wall = std::chrono::duration<double>(Clock::now() - t0).count();

    std::error_code ec;
    const bool exists = std::filesystem::exists(glbPath, ec);
    const std::uint64_t size = exists ? std::filesystem::file_size(glbPath, ec) : 0;

    std::string out = "{\n";
    out += "\"variant\":\"prod\",\n";
    out += "\"spec\":" + jsonString(specPath.string()) + ",\n";
    out += "\"policy\":" + jsonString(policy) + ",\n";
    out += "\"input\":{";
    out += "\"meshVertices\":" + std::to_string(spec.mesh.vertices.size());
    out += ",\"meshTriangles\":" + std::to_string(spec.mesh.triangles.size());
    out += ",\"atlasVertices\":" + std::to_string(spec.layout.vertices.size());
    out += ",\"atlasTriangles\":" + std::to_string(spec.layout.triangles.size());
    out += ",\"maxReferenced\":" + std::to_string(inputMaxRef);
    out += "},\n";
    out += "\"result\":{";
    out += "\"path\":" + jsonString(glbPath.string());
    out += ",\"threw\":" + std::string(threw ? "true" : "false");
    out += ",\"message\":" + jsonString(message);
    out += ",\"exists\":" + std::string(exists ? "true" : "false");
    out += ",\"fileBytes\":" + std::to_string(size);
    out += ",\"report\":";
    reportJson(report, reportPresent, out);
    out += ",\"validation\":";
    validationJson(validation, validationPresent, out);
    out += "},\n";
    out += "\"refused\":" + std::string(refused ? "true" : "false") + ",\n";
    out += "\"reader\":";
    readerJson(reader, out);
    out += ",\n\"wallSeconds\":" + num(wall) + "\n}\n";
    writeOut(outPath, out);
    std::cout << "W94PROBE export policy=" << policy << " threw=" << (threw ? "true" : "false")
              << " refused=" << (refused ? "true" : "false") << " wall=" << wall << "\n";
    return 0;
}

// ------------------------------------------------------------ validate mode

int validateMain(const Args& parsed)
{
    const std::filesystem::path glbPath = parsed.need("glb");
    const std::filesystem::path outPath = parsed.need("out");
    const arcmesh::GlbValidation validation = arcmesh::validateGlb(glbPath);
    const ReaderOutcome reader = tryRead(glbPath);
    std::string out = "{\n";
    out += "\"variant\":\"prod\",\n";
    out += "\"glb\":" + jsonString(glbPath.string()) + ",\n";
    out += "\"validation\":";
    validationJson(validation, true, out);
    out += ",\n\"reader\":";
    readerJson(reader, out);
    out += "\n}\n";
    writeOut(outPath, out);
    std::cout << "W94PROBE validate ok=" << (validation.ok ? "true" : "false")
              << " readerThrew=" << (reader.threw ? "true" : "false") << "\n";
    return 0;
}

} // namespace

int main(int count, char* const args[])
{
    try {
        const Args parsed = parseArgs(count, args);
        const std::string mode = parsed.get("mode", "export");
        if (mode == "validate") {
            return validateMain(parsed);
        }
        return exportMain(parsed);
    } catch (const std::exception& exc) {
        std::cerr << "W94PROBE failed: " << exc.what() << '\n';
        return 1;
    }
}
