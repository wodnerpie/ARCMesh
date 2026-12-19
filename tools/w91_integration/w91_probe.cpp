// W91 CPU-only GLB normal attribution probe (evaluation only).
//
// One run: readPly (production) -> buildAtlasCompact (production) ->
// procedural diagnostic texture (sized to the atlas, all texels valid) ->
// exportGlbChecked("preserve") (production src/app/surface_export.cpp) ->
// validateGlb (production). The oriented-double facts are dumped from a
// direct production orientMeshConsistent call on the same raw mesh (the
// identical function exportGlbChecked uses internally; the probe records
// whether the export's own orientation result matches it exactly).
// Nothing is baked from images, no cameras are read, no GPU work happens.
//
// Usage:
//   w91_probe --ply P --glb OUT.glb --out J.json
//             [--atlas-cap 512] [--gutter 4] [--texels-per-unit 0]
//             [--min-chart-triangles 0]
//
// JSON numbers are printed at 17 significant digits so float64 oriented
// normals round-trip exactly; float32 inputs round-trip with 9 digits.

#include "surface_export.h"

#include "geometry/atlas.h"
#include "geometry/glb.h"
#include "geometry/mesh_orient.h"
#include "geometry/ply.h"
#include "geometry/texture.h"

#include <algorithm>
#include <chrono>
#include <cmath>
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

} // namespace

int main(int count, char* const args[])
{
    try {
        const Args parsed = parseArgs(count, args);
        const std::string plyPath = parsed.need("ply");
        const std::string glbPath = parsed.need("glb");
        const std::string outPath = parsed.need("out");
        const std::uint32_t atlasCap =
            static_cast<std::uint32_t>(std::stoul(parsed.get("atlas-cap", "512")));
        const std::uint32_t gutter =
            static_cast<std::uint32_t>(std::stoul(parsed.get("gutter", "4")));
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
        if (layout.vertices.empty() || layout.triangles.empty() ||
            layout.width == 0 || layout.height == 0) {
            throw std::runtime_error("atlas layout is empty");
        }

        // Procedural diagnostic texture only: deterministic gradient, every
        // texel valid, so the GLB exporter paints no hole black and no
        // gutter logic engages. Sized exactly to the production atlas.
        arcmesh::Texture texture;
        texture.resize(layout.width, layout.height);
        for (std::uint32_t y = 0; y < layout.height; ++y) {
            for (std::uint32_t x = 0; x < layout.width; ++x) {
                const std::size_t idx = texture.index(x, y);
                const double fx = layout.width > 1 ? static_cast<double>(x) /
                                                       static_cast<double>(layout.width - 1)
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

        t0 = Clock::now();
        arcmesh::app::surface::GlbRequest glbRequest;
        glbRequest.output = glbPath;
        glbRequest.metricScale = false;
        glbRequest.exportPolicy = "preserve";
        const arcmesh::app::surface::ExportResult exported =
            arcmesh::app::surface::exportGlbChecked(mesh, layout, texture, glbRequest);
        const double secExport = secondsSince(t0);
        if (!exported.ok) {
            throw std::runtime_error("exportGlbChecked refused preserve: " + exported.refusal);
        }

        t0 = Clock::now();
        const arcmesh::GlbValidation validation = arcmesh::validateGlb(glbPath);
        const arcmesh::GlbGeometry geo = arcmesh::readGlbGeometry(glbPath);
        const double secValidate = secondsSince(t0);

        // The export's own orientation must be the direct-call orientation:
        // same flipped mask, same triangles, same normals (bit-exact doubles
        // are expected from the same deterministic code on the same input).
        bool orientationMatchesExport = exported.orientation.flippedFaces ==
                                        orientation.flippedFaces &&
                                        exported.orientation.mesh.triangles.size() ==
                                            orientation.mesh.triangles.size() &&
                                        exported.orientation.mesh.vertices.size() ==
                                            orientation.mesh.vertices.size();
        double maxOriNormalDiff = 0.0;
        std::size_t triMismatch = 0;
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
        append("\"ply\":");
        append(jsonString(plyPath));
        append(",\n\"glb\":");
        append(jsonString(glbPath));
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
        append(",\"misorientedEdgesBefore\":" +
               std::to_string(orientation.misorientedEdgesBefore));
        append(",\"misorientedEdgesAfter\":" +
               std::to_string(orientation.misorientedEdgesAfter));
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
        append(",\"degenerateTriangles\":" +
               std::to_string(layout.charting.degenerateTriangles));
        append(",\"coneDegrees\":" + num(layout.charting.coneDegrees));
        append("}},\n");
        append("\"export\":{");
        append("\"ok\":true,\"policy\":");
        append(jsonString(exported.policy));
        append(",\"bytes\":" + std::to_string(exported.report.bytes));
        append(",\"vertices\":" + std::to_string(exported.report.vertices));
        append(",\"triangles\":" + std::to_string(exported.report.triangles));
        append(",\"textureWidth\":" + std::to_string(exported.report.textureWidth));
        append(",\"textureHeight\":" + std::to_string(exported.report.textureHeight));
        append(",\"pngBytes\":" + std::to_string(exported.report.pngBytes));
        append(",\"indicesUint16\":" +
               std::string(exported.report.indicesUint16 ? "true" : "false"));
        append(",\"inferredFaces\":" + std::to_string(exported.report.inferredFaces));
        append(",\"warnings\":[");
        for (std::size_t i = 0; i < exported.report.warnings.size(); ++i) {
            if (i != 0) {
                append(",");
            }
            append(jsonString(exported.report.warnings[i]));
        }
        append("]},\n");
        append("\"validation\":{");
        append("\"ok\":" + std::string(validation.ok ? "true" : "false"));
        append(",\"vertices\":" + std::to_string(validation.vertices));
        append(",\"triangles\":" + std::to_string(validation.triangles));
        append(",\"maxNormalError\":" + num(validation.maxNormalError));
        append(",\"uvOutOfRange\":" + std::to_string(validation.uvOutOfRange));
        append(",\"nonFiniteValues\":" + std::to_string(validation.nonFiniteValues));
        append(",\"readGlbVertices\":" + std::to_string(geo.positions.size()));
        append(",\"readGlbIndices\":" + std::to_string(geo.indices.size()));
        append(",\"errors\":[");
        for (std::size_t i = 0; i < validation.errors.size(); ++i) {
            if (i != 0) {
                append(",");
            }
            append(jsonString(validation.errors[i]));
        }
        append("]},\n");
        append("\"timings\":{");
        append("\"readPly\":" + num(secRead));
        append(",\"orient\":" + num(secOrient));
        append(",\"atlas\":" + num(secAtlas));
        append(",\"export\":" + num(secExport));
        append(",\"validate\":" + num(secValidate));
        append("},\n");

        // Per-vertex facts: position (double widened from float32 PLY),
        // raw PLY normal, oriented recomputed normal. Positions are never
        // moved by orientMeshConsistent; the analyzer verifies the raw and
        // oriented triangles against the same vertex array.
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
            append(orientation.flippedFaceMask.size() > i &&
                           orientation.flippedFaceMask[i] != 0
                       ? "1"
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
        std::cout << "W91PROBE ok vertices=" << mesh.vertices.size()
                  << " triangles=" << mesh.triangles.size()
                  << " flipped=" << orientation.flippedFaces
                  << " atlasValid=" << (atlasValid ? "true" : "false") << '\n';
        return 0;
    } catch (const std::exception& exc) {
        std::cerr << "W91PROBE failed: " << exc.what() << '\n';
        return 1;
    }
}
