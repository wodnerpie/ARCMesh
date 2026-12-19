// W96 CPU-only production-path probe (evaluation only).
//
// The same source is linked twice: w96_probe_base against the preserved
// pre-W96 (W95) src/app/surface_export.cpp, w96_probe_cand against the
// current production src/app/surface_export.cpp. Both drive the real
// exportGlbChecked seam. The geometry library (including glb.cpp) is the
// current production TU list in both links: writeGlb is unchanged by W96
// and validateGlb is the new full-scan validator in both binaries, so
// the pre-W96 validator expectation is supplied independently by the
// python oracle (tools/w96_analyze.py), never by the base binary.
//
// Modes:
//   export    (--spec --policy preserve|watertight --glb --out)
//   raw       (--spec --glb --out)        writeGlb directly, no repair
//   validate  (--glb --out)               validateGlb + readGlbGeometry
//   capacity  (--out)                     cand only: print the detail
//                                         splitCapacityFits table results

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
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifndef W96_CANDIDATE
#define W96_CANDIDATE 0
#endif

namespace {

using Clock = std::chrono::steady_clock;

const char* variantName()
{
    return W96_CANDIDATE ? "cand" : "base";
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
    const auto* digits = "0123456789abcdef";
    std::string out(16, '0');
    for (int i = 15; i >= 0; --i) {
        out[static_cast<std::size_t>(i)] = digits[value & 0xFULL];
        value >>= 4;
    }
    return out;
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
        out += ",\"majorityOnlyTriangles\":" + std::to_string(validation.majorityOnlyTriangles);
        out += ",\"maxNormalError\":" + num(validation.maxNormalError);
        out += ",\"uvOutOfRange\":" + std::to_string(validation.uvOutOfRange);
        out += ",\"nonFiniteValues\":" + std::to_string(validation.nonFiniteValues);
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
        throw std::runtime_error("truncated W96 spec");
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
    if (!in || std::string(magic, 8) != "W96SPEC1") {
        throw std::runtime_error("bad W96 spec magic");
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
        throw std::runtime_error("implausible W96 spec header");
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
    spec.layout.triangleArea.assign(spec.layout.triangles.size(), 0.5f);
    spec.layout.sourceChart.assign(spec.layout.triangles.size(), 0u);
    spec.texture = makeProceduralTexture(tw, th);
    return spec;
}

// ------------------------------------------------------------ export mode

int exportMain(const Args& parsed)
{
    const std::filesystem::path specPath = parsed.need("spec");
    const std::string policy = parsed.need("policy");
    const std::filesystem::path glbPath = parsed.need("glb");
    const std::filesystem::path outPath = parsed.need("out");
    const bool raw = parsed.get("raw", "0") == "1";
    SpecData spec = loadSpec(specPath);
    const std::string meshBefore = meshChecksum(spec.mesh);
    const std::string layoutBefore = layoutChecksum(spec.layout);
    const std::string textureBefore = textureChecksum(spec.texture);

    bool threw = false;
    bool refused = false;
    std::string message;
    arcmesh::GlbReport report;
    bool reportPresent = false;
    arcmesh::GlbValidation validation;
    bool validationPresent = false;
    std::size_t fillFaces = 0;
    const auto t0 = Clock::now();
    try {
        if (raw) {
            arcmesh::GlbReport rawReport;
            arcmesh::writeGlb(glbPath, spec.mesh, spec.layout, spec.texture, {}, &rawReport);
            report = rawReport;
            reportPresent = true;
        } else {
            arcmesh::app::surface::GlbRequest request;
            request.output = glbPath;
            request.metricScale = false;
            request.exportPolicy = policy;
            const arcmesh::app::surface::ExportResult exported =
                arcmesh::app::surface::exportGlbChecked(spec.mesh, spec.layout, spec.texture,
                                                        request);
            if (!exported.ok) {
                refused = true;
                message = exported.refusal;
            } else {
                report = exported.report;
                reportPresent = true;
                if (policy == "watertight") {
                    fillFaces = exported.fill.inferredFaces;
                }
            }
        }
        if (!refused) {
            validation = arcmesh::validateGlb(glbPath);
            validationPresent = true;
        }
    } catch (const std::exception& error) {
        threw = true;
        message = error.what();
    }
    const double wall = std::chrono::duration<double>(Clock::now() - t0).count();
    std::error_code ec;
    const bool exists = std::filesystem::exists(glbPath, ec);

    std::string out = "{\n";
    out += "\"variant\":" + jsonString(variantName()) + ",\n";
    out += "\"raw\":" + std::string(raw ? "true" : "false") + ",\n";
    out += "\"policy\":" + jsonString(policy) + ",\n";
    out += "\"threw\":" + std::string(threw ? "true" : "false") + ",\n";
    out += "\"refused\":" + std::string(refused ? "true" : "false") + ",\n";
    out += "\"message\":" + jsonString(message) + ",\n";
    out += "\"exists\":" + std::string(exists ? "true" : "false") + ",\n";
    out += "\"fillInferredFaces\":" + std::to_string(fillFaces) + ",\n";
    out += "\"report\":";
    reportJson(report, reportPresent, out);
    out += ",\n\"validation\":";
    validationJson(validation, validationPresent, out);
    out += ",\n\"callerUnchanged\":{";
    out += "\"meshEqual\":" +
           std::string(meshBefore == meshChecksum(spec.mesh) ? "true" : "false");
    out += ",\"layoutEqual\":" +
           std::string(layoutBefore == layoutChecksum(spec.layout) ? "true" : "false");
    out += ",\"textureEqual\":" +
           std::string(textureBefore == textureChecksum(spec.texture) ? "true" : "false");
    out += "},\n\"wallSeconds\":" + num(wall) + "\n}\n";
    writeOut(outPath, out);
    std::cout << "W96PROBE export variant=" << variantName() << " raw=" << (raw ? "1" : "0")
              << " threw=" << (threw ? "true" : "false") << " wall=" << wall << "\n";
    return threw ? 1 : 0;
}

// ------------------------------------------------------------ validate mode

int validateMain(const Args& parsed)
{
    const std::filesystem::path glbPath = parsed.need("glb");
    const std::filesystem::path outPath = parsed.need("out");
    const arcmesh::GlbValidation validation = arcmesh::validateGlb(glbPath);
    bool readerThrew = false;
    std::string readerMessage;
    std::size_t readerIndices = 0;
    std::size_t readerPositions = 0;
    try {
        const arcmesh::GlbGeometry geometry = arcmesh::readGlbGeometry(glbPath);
        readerIndices = geometry.indices.size();
        readerPositions = geometry.positions.size();
    } catch (const std::exception& error) {
        readerThrew = true;
        readerMessage = error.what();
    }
    std::string out = "{\n";
    out += "\"variant\":" + jsonString(variantName()) + ",\n";
    out += "\"glb\":" + jsonString(glbPath.string()) + ",\n";
    out += "\"validation\":";
    validationJson(validation, true, out);
    out += ",\n\"reader\":{\"threw\":" + std::string(readerThrew ? "true" : "false");
    out += ",\"message\":" + jsonString(readerMessage);
    out += ",\"indices\":" + std::to_string(readerIndices);
    out += ",\"positions\":" + std::to_string(readerPositions) + "}\n}\n";
    writeOut(outPath, out);
    std::cout << "W96PROBE validate variant=" << variantName()
              << " ok=" << (validation.ok ? "true" : "false")
              << " readerThrew=" << (readerThrew ? "true" : "false") << "\n";
    return 0;
}

// ------------------------------------------------------------ capacity mode

} // namespace

#if W96_CANDIDATE
namespace arcmesh::app::surface::detail {
[[nodiscard]] bool splitCapacityFits(std::size_t meshVertexCount, std::size_t atlasVertexCount,
                                     std::size_t splitCount);
} // namespace arcmesh::app::surface::detail
#endif

namespace {

int capacityMain(const Args& parsed)
{
    const std::filesystem::path outPath = parsed.need("out");
    std::string out = "{\n\"variant\":" + jsonString(variantName()) + ",\n\"cases\":[";
#if W96_CANDIDATE
    constexpr std::size_t limit = std::numeric_limits<std::uint32_t>::max();
    struct Case {
        std::size_t mesh;
        std::size_t atlas;
        std::size_t splits;
    };
    const std::vector<Case> cases{{0, 0, 0},
                                  {3, 3, 2},
                                  {limit, limit, 0},
                                  {limit, limit, 1},
                                  {limit, 0, 1},
                                  {0, limit, 1},
                                  {limit - 1, limit - 1, 1},
                                  {limit - 1, limit - 1, 2},
                                  {limit - 2, limit - 1, 1},
                                  {limit - 2, limit, 1},
                                  {limit - 3, 0, 3},
                                  {limit - 3, 0, 4},
                                  {limit + 1, 0, 0},
                                  {0, limit + 1, 0}};
    bool first = true;
    for (const auto& c : cases) {
        if (!first) {
            out += ",";
        }
        first = false;
        out += "{\"mesh\":" + std::to_string(c.mesh) + ",\"atlas\":" + std::to_string(c.atlas) +
               ",\"splits\":" + std::to_string(c.splits) + ",\"fits\":" +
               std::string(arcmesh::app::surface::detail::splitCapacityFits(c.mesh, c.atlas,
                                                                             c.splits)
                               ? "true"
                               : "false") +
               "}";
    }
#else
    out += "{\"present\":false}";
#endif
    out += "]}\n";
    writeOut(outPath, out);
    std::cout << "W96PROBE capacity variant=" << variantName() << "\n";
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
        if (mode == "capacity") {
            return capacityMain(parsed);
        }
        if (mode == "raw") {
            // --raw 1 is passed explicitly by the evaluator together with a
            // dummy --policy preserve (the raw path ignores the policy).
            return exportMain(parsed);
        }
        return exportMain(parsed);
    } catch (const std::exception& exc) {
        std::cerr << "W96PROBE failed: " << exc.what() << '\n';
        return 1;
    }
}
