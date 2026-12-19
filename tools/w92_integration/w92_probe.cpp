// W92 CPU-only baseline-vs-candidate probe (evaluation only).
//
// Mode export (default):
//   readPly -> buildAtlasCompact -> procedural texture ->
//   (a) baseline: production exportGlbChecked("preserve")
//       (src/app/surface_export.cpp, unmodified) -> validateGlb
//   (b) candidate: orientMeshConsistent + the exact slot swap of
//       surface_export.cpp:27-35, then the isolated w92 overlay
//       (tools/w92_integration/w92_overlay.cpp) on copies, then the
//       unchanged low-level writeGlb with the same options -> validateGlb
// Mode corrupt:
//   in-memory writer-corruption cases run through raw writeGlb vs
//   overlay+writeGlb; the writer's refusal messages must be identical.

#include "surface_export.h"
#include "w92_overlay.h"

#include "geometry/atlas.h"
#include "geometry/glb.h"
#include "geometry/mesh_orient.h"
#include "geometry/ply.h"
#include "geometry/texture.h"

#include <algorithm>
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

namespace {

using Clock = std::chrono::steady_clock;

double secondsSince(const Clock::time_point& start)
{
    return std::chrono::duration<double>(Clock::now() - start).count();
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

void vec3Json(const arcmesh::Vec3& v, std::string& out)
{
    out += '[';
    out += num(v.x);
    out += ',';
    out += num(v.y);
    out += ',';
    out += num(v.z);
    out += ']';
}

// FNV-1a over bit patterns; only equality before/after matters.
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
    std::string out;
    std::error_code ec;
    const bool exists = std::filesystem::exists(path, ec);
    const std::uint64_t size = exists ? std::filesystem::file_size(path, ec) : 0;
    out += "{";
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

int exportMain(const Args& parsed)
{
    const std::string plyPath = parsed.need("ply");
    const std::string baselinePath = parsed.get("baseline-glb", parsed.get("glb", ""));
    const std::string candidatePath = parsed.need("candidate-glb");
    const std::string outPath = parsed.need("out");
    if (baselinePath.empty()) {
        throw std::runtime_error("missing --baseline-glb (or --glb)");
    }
    const std::uint32_t atlasCap =
        static_cast<std::uint32_t>(std::stoul(parsed.get("atlas-cap", "512")));
    const std::uint32_t gutter = static_cast<std::uint32_t>(std::stoul(parsed.get("gutter", "4")));
    const double texelsPerUnit = std::stod(parsed.get("texels-per-unit", "0"));
    const std::uint32_t minChartTriangles =
        static_cast<std::uint32_t>(std::stoul(parsed.get("min-chart-triangles", "0")));

    auto t0 = Clock::now();
    const arcmesh::PlyReadResult read = arcmesh::readPly(plyPath);
    const arcmesh::Mesh& mesh = read.mesh;
    const double secRead = secondsSince(t0);

    t0 = Clock::now();
    const arcmesh::OrientationResult orientation = arcmesh::orientMeshConsistent(mesh);
    const double secOrient = secondsSince(t0);

    t0 = Clock::now();
    arcmesh::AtlasOptions atlasOptions;
    atlasOptions.targetAtlasSize = atlasCap;
    atlasOptions.gutter = gutter;
    atlasOptions.texelsPerUnit = texelsPerUnit;
    atlasOptions.minChartTriangles = minChartTriangles;
    const arcmesh::AtlasLayout layout = arcmesh::buildAtlasCompact(mesh, atlasOptions);
    std::string atlasError;
    const bool atlasValid = arcmesh::validateAtlas(layout, &atlasError);
    const double secAtlas = secondsSince(t0);
    if (layout.vertices.empty() || layout.triangles.empty() || layout.width == 0 ||
        layout.height == 0) {
        throw std::runtime_error("atlas layout is empty");
    }

    arcmesh::Texture texture;
    texture.resize(layout.width, layout.height);
    for (std::uint32_t y = 0; y < layout.height; ++y) {
        for (std::uint32_t x = 0; x < layout.width; ++x) {
            const std::size_t idx = texture.index(x, y);
            const double fx = layout.width > 1
                                  ? static_cast<double>(x) / static_cast<double>(layout.width - 1)
                                  : 0.0;
            const double fy = layout.height > 1 ? static_cast<double>(y) /
                                                       static_cast<double>(layout.height - 1)
                                                : 0.0;
            texture.rgb[idx * 3 + 0] = static_cast<float>(fx);
            texture.rgb[idx * 3 + 1] = static_cast<float>(fy);
            texture.rgb[idx * 3 + 2] = static_cast<float>((fx + fy) * 0.5);
            texture.valid[idx] = 1;
            texture.gutter[idx] = 0;
            texture.sourceView[idx] = -1;
        }
    }
    const std::string textureChecksumBefore = textureChecksum(texture);
    const std::string callerMeshChecksumBefore = meshChecksum(mesh);
    const std::string callerLayoutChecksumBefore = layoutChecksum(layout);

    // ---- baseline: the real production application export, unmodified.
    arcmesh::GlbReport baselineReport;
    arcmesh::GlbValidation baselineValidation;
    bool baselineThrew = false;
    bool baselineReportPresent = false;
    bool baselineValidationPresent = false;
    std::string baselineMessage;
    bool orientationMatchesExport = false;
    double maxOriNormalDiff = 0.0;
    std::size_t triMismatch = 0;
    arcmesh::app::surface::ExportResult exported;
    bool haveExported = false;
    t0 = Clock::now();
    try {
        arcmesh::app::surface::GlbRequest glbRequest;
        glbRequest.output = baselinePath;
        glbRequest.metricScale = false;
        glbRequest.exportPolicy = "preserve";
        exported = arcmesh::app::surface::exportGlbChecked(mesh, layout, texture, glbRequest);
        haveExported = true;
        if (!exported.ok) {
            baselineThrew = true;
            baselineMessage = "exportGlbChecked refused preserve: " + exported.refusal;
        } else {
            baselineReport = exported.report;
            baselineReportPresent = true;
        }
    } catch (const std::exception& exc) {
        baselineThrew = true;
        baselineMessage = exc.what();
    }
    const double secBaseline = secondsSince(t0);
    if (!baselineThrew) {
        t0 = Clock::now();
        baselineValidation = arcmesh::validateGlb(baselinePath);
        baselineValidationPresent = true;
        const double secValidateBase = secondsSince(t0);
        orientationMatchesExport = exported.orientation.flippedFaces == orientation.flippedFaces &&
                                   exported.orientation.mesh.triangles.size() ==
                                       orientation.mesh.triangles.size() &&
                                   exported.orientation.mesh.vertices.size() ==
                                       orientation.mesh.vertices.size();
        if (orientationMatchesExport) {
            for (std::size_t i = 0; i < orientation.mesh.vertices.size(); ++i) {
                const auto& a = orientation.mesh.vertices[i].normal;
                const auto& b = exported.orientation.mesh.vertices[i].normal;
                maxOriNormalDiff = std::max({maxOriNormalDiff, std::fabs(a.x - b.x),
                                             std::fabs(a.y - b.y), std::fabs(a.z - b.z)});
            }
            for (std::size_t i = 0; i < mesh.triangles.size(); ++i) {
                if (orientation.mesh.triangles[i] != exported.orientation.mesh.triangles[i]) {
                    ++triMismatch;
                }
            }
            orientationMatchesExport = maxOriNormalDiff == 0.0 && triMismatch == 0;
        }
        (void)secValidateBase;
    }

    // ---- candidate: orient + exact surface_export slot swap, then overlay.
    arcmesh::GlbReport candidateReport;
    arcmesh::GlbValidation candidateValidation;
    bool candidateThrew = false;
    bool candidateReportPresent = false;
    bool candidateValidationPresent = false;
    std::string candidateMessage;
    std::string candidatePhase;
    arcmesh::w92::OverlayResult overlay;
    bool haveOverlay = false;
    double secCandidatePrepare = 0.0;
    double secCandidate = 0.0;
    t0 = Clock::now();
    try {
        const arcmesh::OrientationResult candOrientation = arcmesh::orientMeshConsistent(mesh);
        arcmesh::AtlasLayout orientedLayout = layout;
        for (std::size_t slot = 0; slot < orientedLayout.triangles.size() &&
                                    slot < orientedLayout.chartTriangles.size();
             ++slot) {
            const std::uint32_t source = orientedLayout.chartTriangles[slot];
            if (source < candOrientation.flippedFaceMask.size() &&
                candOrientation.flippedFaceMask[source] != 0) {
                std::swap(orientedLayout.triangles[slot][1], orientedLayout.triangles[slot][2]);
            }
        }
        const auto tPrep = Clock::now();
        candidatePhase = "overlay";
        overlay = arcmesh::w92::prepareOverlayCandidate(candOrientation.mesh, orientedLayout);
        haveOverlay = true;
        secCandidatePrepare = secondsSince(tPrep);
        candidatePhase = "writeGlb";
        arcmesh::GlbExportOptions options;
        options.generator = "ARCMesh";
        options.metricScale = false;
        options.sRGBTexture = true;
        options.inferredFaces = nullptr;
        arcmesh::writeGlb(candidatePath, overlay.mesh, overlay.layout, texture, options,
                          &candidateReport);
        candidateReportPresent = true;
        candidatePhase = "validateGlb";
        candidateValidation = arcmesh::validateGlb(candidatePath);
        candidateValidationPresent = true;
        candidatePhase = "";
    } catch (const std::exception& exc) {
        candidateThrew = true;
        candidateMessage = exc.what();
    }
    secCandidate = secondsSince(t0);

    const std::string textureChecksumAfter = textureChecksum(texture);
    const std::string callerMeshChecksumAfter = meshChecksum(mesh);
    const std::string callerLayoutChecksumAfter = layoutChecksum(layout);

    std::ofstream out(outPath, std::ios::trunc);
    if (!out) {
        throw std::runtime_error("could not open output JSON: " + outPath);
    }
    std::string buffer;
    buffer.reserve(1 << 20);
    const auto append = [&out, &buffer](const std::string& text) {
        buffer += text;
        if (buffer.size() > (1u << 20)) {
            out << buffer;
            buffer.clear();
        }
    };
    append("{\n");
    append("\"mode\":\"export\",\n");
    append("\"ply\":");
    append(jsonString(plyPath));
    append(",\n\"baselineGlb\":");
    append(jsonString(baselinePath));
    append(",\n\"candidateGlb\":");
    append(jsonString(candidatePath));
    append(",\n\"options\":{");
    append("\"atlasCap\":" + std::to_string(atlasCap));
    append(",\"gutter\":" + std::to_string(gutter));
    append(",\"texelsPerUnit\":" + num(texelsPerUnit));
    append(",\"minChartTriangles\":" + std::to_string(minChartTriangles));
    append("},\n");
    append("\"raw\":{\"vertices\":" + std::to_string(mesh.vertices.size()));
    append(",\"triangles\":" + std::to_string(mesh.triangles.size()));
    append(",\"boundaryEdges\":" + std::to_string(read.boundaryEdges));
    append(",\"nonManifoldEdges\":" + std::to_string(read.nonManifoldEdges));
    append(",\"misorientedEdges\":" + std::to_string(read.misorientedEdges));
    append("},\n");
    append("\"orientation\":{");
    append("\"flippedFaces\":" + std::to_string(orientation.flippedFaces));
    append(",\"misorientedEdgesBefore\":" + std::to_string(orientation.misorientedEdgesBefore));
    append(",\"misorientedEdgesAfter\":" + std::to_string(orientation.misorientedEdgesAfter));
    append(",\"nonManifoldEdges\":" + std::to_string(orientation.nonManifoldEdges));
    append(",\"components\":" + std::to_string(orientation.components));
    append(",\"matchesExport\":" + std::string(orientationMatchesExport ? "true" : "false"));
    append(",\"maxNormalDiffVsExport\":" + num(maxOriNormalDiff));
    append(",\"triangleMismatchVsExport\":" + std::to_string(triMismatch));
    append("},\n");
    append("\"atlas\":{");
    append("\"width\":" + std::to_string(layout.width));
    append(",\"height\":" + std::to_string(layout.height));
    append(",\"requestedAtlasSize\":" + std::to_string(layout.requestedAtlasSize));
    append(",\"vertices\":" + std::to_string(layout.vertices.size()));
    append(",\"triangles\":" + std::to_string(layout.triangles.size()));
    append(",\"duplicateVertices\":" + std::to_string(layout.duplicateVertices));
    append(",\"charts\":" + std::to_string(layout.charts.size()));
    append(",\"gutter\":" + std::to_string(layout.gutter));
    append(",\"texelsPerUnit\":" + num(layout.texelsPerUnit));
    append(",\"coverage\":" + num(layout.coverage));
    append(",\"maxDistortion\":" + num(layout.maxDistortion));
    append(",\"meanDistortion\":" + num(layout.meanDistortion));
    append(",\"flippedTriangles\":" + std::to_string(layout.flippedTriangles));
    append(",\"valid\":" + std::string(atlasValid ? "true" : "false"));
    append(",\"error\":");
    append(jsonString(atlasError));
    append(",\"charting\":{");
    append("\"charts\":" + std::to_string(layout.charting.charts));
    append(",\"nonManifoldEdges\":" + std::to_string(layout.charting.nonManifoldEdges));
    append(",\"seamEdges\":" + std::to_string(layout.charting.seamEdges));
    append(",\"seamVertices\":" + std::to_string(layout.charting.seamVertices));
    append(",\"subTexelTriangles\":" + std::to_string(layout.charting.subTexelTriangles));
    append(",\"degenerateTriangles\":" + std::to_string(layout.charting.degenerateTriangles));
    append(",\"coneDegrees\":" + num(layout.charting.coneDegrees));
    append("}},\n");
    // Baseline aliases kept named as in W91 (export/validation = baseline).
    append("\"export\":");
    append(fileJson(baselinePath, baselineThrew, baselineMessage, baselineReport,
                    baselineReportPresent, baselineValidation, baselineValidationPresent));
    append(",\n\"baseline\":");
    append(fileJson(baselinePath, baselineThrew, baselineMessage, baselineReport,
                    baselineReportPresent, baselineValidation, baselineValidationPresent));
    append(",\n\"validation\":");
    {
        std::string v;
        validationJson(baselineValidation, baselineValidationPresent, v);
        // W91-shaped validation object (present wrapper stripped by analyzer
        // reading probe["validation"] directly through the baseline section).
        append(v);
    }
    append(",\n\"baselineOutcome\":{");
    append("\"policy\":");
    append(jsonString(haveExported ? exported.policy : std::string("")));
    append(",\"ok\":" + std::string(!baselineThrew && haveExported && exported.ok ? "true" : "false"));
    append(",\"refusal\":");
    append(jsonString(haveExported ? exported.refusal : std::string("")));
    append("},\n");
    append("\"candidate\":");
    append(fileJson(candidatePath, candidateThrew, candidateMessage, candidateReport,
                    candidateReportPresent, candidateValidation, candidateValidationPresent));
    append(",\n\"candidateOutcome\":{");
    append("\"threw\":" + std::string(candidateThrew ? "true" : "false"));
    append(",\"phase\":" + jsonString(candidatePhase));
    append(",\"message\":" + jsonString(candidateMessage));
    append("},\n");
    append("\"overlay\":{");
    append("\"present\":" + std::string(haveOverlay ? "true" : "false"));
    if (haveOverlay) {
        append(",\"slotsTotal\":" + std::to_string(overlay.slotsTotal));
        append(",\"degenerateSlots\":" + std::to_string(overlay.degenerateSlots));
        append(",\"invalidSlots\":" + std::to_string(overlay.invalidSlots));
        append(",\"failingSlots\":" + std::to_string(overlay.failingSlots));
        append(",\"failingMajority\":" + std::to_string(overlay.failingMajority));
        append(",\"failingSum\":" + std::to_string(overlay.failingSum));
        append(",\"failingBoth\":" + std::to_string(overlay.failingBoth));
        append(",\"failingMajorityOnly\":" + std::to_string(overlay.failingMajorityOnly));
        append(",\"failingSumOnly\":" + std::to_string(overlay.failingSumOnly));
        append(",\"splitsCount\":" + std::to_string(overlay.splits.size()));
        append(",\"candidateMeshVertices\":" + std::to_string(overlay.mesh.vertices.size()));
        append(",\"candidateAtlasVertices\":" + std::to_string(overlay.layout.vertices.size()));
        append(",\"candidateDuplicateVertices\":" +
               std::to_string(overlay.layout.duplicateVertices));
        append(",\"invalidReasons\":[");
        for (std::size_t i = 0; i < overlay.invalidReasons.size(); ++i) {
            if (i != 0) {
                append(",");
            }
            append(jsonString(overlay.invalidReasons[i]));
        }
        append("],\"splits\":[");
        for (const auto& split : overlay.splits) {
            append("{");
            append("\"slot\":" + std::to_string(split.slot));
            append(",\"corner\":" + std::to_string(split.corner));
            append(",\"sourceFace\":" + std::to_string(split.sourceFace));
            append(",\"originalAtlasVertex\":" + std::to_string(split.originalAtlasVertex));
            append(",\"newAtlasVertex\":" + std::to_string(split.newAtlasVertex));
            append(",\"originalSourceVertex\":" + std::to_string(split.originalSourceVertex));
            append(",\"newSourceVertex\":" + std::to_string(split.newSourceVertex));
            append(",\"originalDot\":" + num(split.originalDot));
            append(",\"geoUnit\":[" + num(split.geoUnit[0]) + "," + num(split.geoUnit[1]) + "," +
                   num(split.geoUnit[2]) + "]");
            append("},");
        }
        if (!overlay.splits.empty()) {
            buffer.pop_back();
        }
        append("]");
    }
    append("},\n");
    append("\"callerUnchanged\":{");
    append("\"meshChecksumBefore\":" + jsonString(callerMeshChecksumBefore));
    append(",\"meshChecksumAfter\":" + jsonString(callerMeshChecksumAfter));
    append(",\"meshEqual\":" +
           std::string(callerMeshChecksumBefore == callerMeshChecksumAfter ? "true" : "false"));
    append(",\"layoutChecksumBefore\":" + jsonString(callerLayoutChecksumBefore));
    append(",\"layoutChecksumAfter\":" + jsonString(callerLayoutChecksumAfter));
    append(",\"layoutEqual\":" +
           std::string(callerLayoutChecksumBefore == callerLayoutChecksumAfter ? "true" : "false"));
    append(",\"textureChecksumBefore\":" + jsonString(textureChecksumBefore));
    append(",\"textureChecksumAfter\":" + jsonString(textureChecksumAfter));
    append(",\"textureEqual\":" +
           std::string(textureChecksumBefore == textureChecksumAfter ? "true" : "false"));
    append("},\n");
    append("\"timings\":{");
    append("\"readPly\":" + num(secRead));
    append(",\"orient\":" + num(secOrient));
    append(",\"atlas\":" + num(secAtlas));
    append(",\"baselineExport\":" + num(secBaseline));
    append(",\"candidatePrepare\":" + num(secCandidatePrepare));
    append(",\"candidateExport\":" + num(secCandidate));
    append("},\n");
    append("\"vertices\":[");
    for (std::size_t i = 0; i < mesh.vertices.size(); ++i) {
        if (i != 0) {
            append(",");
        }
        append("{\"p\":");
        vec3Json(mesh.vertices[i].position, buffer);
        append(",\"rawN\":");
        vec3Json(mesh.vertices[i].normal, buffer);
        append(",\"oriN\":");
        vec3Json(orientation.mesh.vertices[i].normal, buffer);
        append("}");
    }
    append("],\n");
    append("\"faces\":[");
    for (std::size_t i = 0; i < mesh.triangles.size(); ++i) {
        if (i != 0) {
            append(",");
        }
        const auto& raw = mesh.triangles[i];
        const auto& ori = orientation.mesh.triangles[i];
        append("{\"raw\":[");
        append(std::to_string(raw[0]));
        append(",");
        append(std::to_string(raw[1]));
        append(",");
        append(std::to_string(raw[2]));
        append("],\"ori\":[");
        append(std::to_string(ori[0]));
        append(",");
        append(std::to_string(ori[1]));
        append(",");
        append(std::to_string(ori[2]));
        append("],\"flipped\":");
        append(orientation.flippedFaceMask.size() > i && orientation.flippedFaceMask[i] != 0 ? "1"
                                                                                              : "0");
        append("}");
    }
    append("],\n");
    append("\"atlasVertices\":[");
    for (std::size_t i = 0; i < layout.vertices.size(); ++i) {
        if (i != 0) {
            append(",");
        }
        append("{\"src\":");
        append(std::to_string(layout.vertices[i].sourceVertex));
        append(",\"uv\":[");
        append(num(static_cast<double>(layout.vertices[i].uv.u)));
        append(",");
        append(num(static_cast<double>(layout.vertices[i].uv.v)));
        append("]}");
    }
    append("],\n");
    append("\"atlasTriangles\":[");
    for (std::size_t i = 0; i < layout.triangles.size(); ++i) {
        if (i != 0) {
            append(",");
        }
        append("[");
        append(std::to_string(layout.triangles[i][0]));
        append(",");
        append(std::to_string(layout.triangles[i][1]));
        append(",");
        append(std::to_string(layout.triangles[i][2]));
        append("]");
    }
    append("],\n");
    append("\"chartTriangles\":[");
    for (std::size_t i = 0; i < layout.chartTriangles.size(); ++i) {
        if (i != 0) {
            append(",");
        }
        append(std::to_string(layout.chartTriangles[i]));
    }
    append("]\n}\n");
    out << buffer;
    out.close();
    if (!out) {
        throw std::runtime_error("failed writing output JSON");
    }
    std::cout << "W92PROBE ok vertices=" << mesh.vertices.size()
              << " triangles=" << mesh.triangles.size()
              << " flipped=" << orientation.flippedFaces
              << " baselineThrew=" << (baselineThrew ? "true" : "false")
              << " candidateThrew=" << (candidateThrew ? "true" : "false")
              << " splits=" << (haveOverlay ? std::to_string(overlay.splits.size())
                                             : std::string("n/a"))
              << '\n';
    return 0;
}

// ---------------------------------------------------------------- corrupt mode

struct CorruptCase {
    std::string name;
    bool expectThrow = true;
};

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
    const std::string outPath = parsed.need("out");
    const std::filesystem::path workDir = parsed.need("work-dir");
    std::filesystem::create_directories(workDir);

    struct CaseDef {
        std::string name;
        bool expectThrow;
        std::function<void(arcmesh::Mesh&, arcmesh::AtlasLayout&, arcmesh::Texture&)> apply;
    };
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    (void)inf;
    (void)nan;

    std::vector<CaseDef> cases;
    cases.push_back({"valid_control", false, nullptr});
    cases.push_back({"valid_failing", false,
                     [](arcmesh::Mesh& m, arcmesh::AtlasLayout&, arcmesh::Texture&) {
                         m.vertices[0].normal = {0.0, 0.0, -1.0};
                         m.vertices[1].normal = {0.0, 0.0, -1.0};
                     }});
    cases.push_back({"degenerate_opposed", false,
                     [](arcmesh::Mesh& m, arcmesh::AtlasLayout&, arcmesh::Texture&) {
                         m.vertices[1].position = {1.0, 0.0, 0.0};
                         m.vertices[2].position = {2.0, 0.0, 0.0};
                         // tri1 (0,2,3) also changes; normals all opposed there too
                         for (auto& v : m.vertices) {
                             v.normal = {0.0, 0.0, -1.0};
                         }
                     }});
    cases.push_back({"zero_normal", true,
                     [](arcmesh::Mesh& m, arcmesh::AtlasLayout&, arcmesh::Texture&) {
                         m.vertices[1].normal = {0.0, 0.0, 0.0};
                     }});
    cases.push_back({"zero_normal_failing_face", true,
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
    cases.push_back({"source_oob", true,
                     [](arcmesh::Mesh&, arcmesh::AtlasLayout& l, arcmesh::Texture&) {
                         l.vertices[1].sourceVertex = 999;
                     }});
    cases.push_back({"uv_oob_high", true,
                     [](arcmesh::Mesh&, arcmesh::AtlasLayout& l, arcmesh::Texture&) {
                         l.vertices[2].uv.u = 1.5F;
                     }});
    cases.push_back({"uv_oob_low", true,
                     [](arcmesh::Mesh&, arcmesh::AtlasLayout& l, arcmesh::Texture&) {
                         l.vertices[0].uv.v = -0.25F;
                     }});
    cases.push_back({"triangle_index_oob", true,
                     [](arcmesh::Mesh&, arcmesh::AtlasLayout& l, arcmesh::Texture&) {
                         l.triangles[0][1] = 999;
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
                     }});

    std::string buffer;
    buffer += "{\n\"mode\":\"corrupt\",\"cases\":[";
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
        const std::filesystem::path baselinePath = dir / "baseline.glb";
        const std::filesystem::path candidatePath = dir / "candidate.glb";

        arcmesh::GlbExportOptions options;
        options.generator = "ARCMesh";
        options.metricScale = false;
        options.sRGBTexture = true;

        arcmesh::GlbReport baseReport;
        arcmesh::GlbValidation baseValidation;
        bool baseThrew = false;
        bool baseReportPresent = false;
        bool baseValidationPresent = false;
        std::string baseMessage;
        try {
            arcmesh::writeGlb(baselinePath, mesh, layout, texture, options, &baseReport);
            baseReportPresent = true;
            baseValidation = arcmesh::validateGlb(baselinePath);
            baseValidationPresent = true;
        } catch (const std::exception& exc) {
            baseThrew = true;
            baseMessage = exc.what();
        }

        arcmesh::GlbReport candReport;
        arcmesh::GlbValidation candValidation;
        bool candThrew = false;
        bool candReportPresent = false;
        bool candValidationPresent = false;
        std::string candMessage;
        std::string candPhase;
        arcmesh::w92::OverlayResult overlay;
        bool haveOverlay = false;
        try {
            candPhase = "overlay";
            overlay = arcmesh::w92::prepareOverlayCandidate(mesh, layout);
            haveOverlay = true;
            candPhase = "writeGlb";
            arcmesh::writeGlb(candidatePath, overlay.mesh, overlay.layout, texture, options,
                              &candReport);
            candReportPresent = true;
            candPhase = "validateGlb";
            candValidation = arcmesh::validateGlb(candidatePath);
            candValidationPresent = true;
            candPhase = "";
        } catch (const std::exception& exc) {
            candThrew = true;
            candMessage = exc.what();
        }

        if (!first) {
            buffer += ",";
        }
        first = false;
        buffer += "{";
        buffer += "\"name\":" + jsonString(def.name);
        buffer += ",\"expectThrow\":" + std::string(def.expectThrow ? "true" : "false");
        buffer += ",\"baseline\":";
        buffer += fileJson(baselinePath, baseThrew, baseMessage, baseReport, baseReportPresent,
                           baseValidation, baseValidationPresent);
        buffer += ",\"candidate\":";
        buffer += fileJson(candidatePath, candThrew, candMessage, candReport, candReportPresent,
                           candValidation, candValidationPresent);
        buffer += ",\"candidatePhase\":" + jsonString(candPhase);
        buffer += ",\"overlay\":{";
        buffer += "\"present\":" + std::string(haveOverlay ? "true" : "false");
        if (haveOverlay) {
            buffer += ",\"slotsTotal\":" + std::to_string(overlay.slotsTotal);
            buffer += ",\"degenerateSlots\":" + std::to_string(overlay.degenerateSlots);
            buffer += ",\"invalidSlots\":" + std::to_string(overlay.invalidSlots);
            buffer += ",\"failingSlots\":" + std::to_string(overlay.failingSlots);
            buffer += ",\"splitsCount\":" + std::to_string(overlay.splits.size());
            buffer += ",\"invalidReasons\":[";
            for (std::size_t i = 0; i < overlay.invalidReasons.size(); ++i) {
                if (i != 0) {
                    buffer += ",";
                }
                buffer += jsonString(overlay.invalidReasons[i]);
            }
            buffer += "]";
        }
        buffer += "}}";
    }
    buffer += "]}\n";
    std::ofstream out(outPath, std::ios::trunc);
    if (!out) {
        throw std::runtime_error("could not open output JSON: " + outPath);
    }
    out << buffer;
    out.close();
    if (!out) {
        throw std::runtime_error("failed writing output JSON");
    }
    std::cout << "W92PROBE corrupt cases=" << cases.size() << '\n';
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
        return exportMain(parsed);
    } catch (const std::exception& exc) {
        std::cerr << "W92PROBE failed: " << exc.what() << '\n';
        return 1;
    }
}
