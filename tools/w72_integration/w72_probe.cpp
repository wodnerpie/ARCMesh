// W72 isolated CPU qualification of the real pipeline handoff on retained
// synthetic reconstructed meshes (evaluation only).
//
// Modes:
//   denominators --ply P --model M --images I --scale S --heldout a,b,c --out J
//       Geometry-only freeze support. Reads the PLY and the production COLMAP
//       model, reports the mesh/component census and, per held-out view, the
//       covered-pixel denominator of the production held-out comparison:
//       renderUntextured coverage at the working camera (cameraForImage +
//       scaledIntrinsics). No image is decoded, nothing is baked, no GLB.
//   run --ply P --model M --images I --scale S --atlas-cap N --gutter G
//       --heldout a,b,c --glb OUT.glb --out J
//       The actual application path on a frozen mesh:
//         readPly -> loadLevelView (production, src/app/dense_common.h) ->
//         finalise -> derived density -> buildAtlasCompact -> bakeTexture ->
//         evaluateTexture (+ held-out) -> exportGlbChecked("preserve") from
//         the production TU src/app/surface_export.cpp -> validateGlb +
//         readGlbGeometry round-trip multiset checks.
//       Bake and held-out views are disjoint by image name (frozen by the
//       caller). The held-out views are finalised exactly like bake views
//       (production texture.cpp convention: the held-out image is the
//       finalised pyramid level 0, alpha opaque), they only never enter
//       BakeSourceView and never contribute to the derived density either.
//
// Stage wrappers mirrored from src/app/surface_stage.cpp (that TU also holds
// the GPU sweep/fusion paths and is therefore not linked into this CPU probe,
// exactly as in W70): View::finalise (lines 81-111), derivedTexelsPerUnit
// (562-591), buildAtlasForMesh atlas options/clamp/validate (617-645) and
// bakeAtlas options (647-659). Each mirror calls the same production
// geometry/image APIs as the original; no camera, distortion, sampling or
// export logic is reimplemented here.

#include "colmap/model.h"
#include "dense_common.h"
#include "surface_export.h"

#include "geometry/atlas.h"
#include "geometry/bake.h"
#include "geometry/camera.h"
#include "geometry/glb.h"
#include "geometry/marching_cubes.h"
#include "geometry/mesh_audit.h"
#include "geometry/metrics.h"
#include "geometry/ply.h"
#include "geometry/raster.h"
#include "geometry/texture.h"
#include "image/color.h"
#include "image/linear_image.h"
#include "image/pyramid.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <set>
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

std::string jsonNumber(double value)
{
    if (value == 0.0) {
        return "0";
    }
    std::ostringstream text;
    text << std::setprecision(9) << value;
    return text.str();
}

std::string jsonString(const std::string& value)
{
    std::ostringstream text;
    text << '"';
    for (const char ch : value) {
        if (ch == '"' || ch == '\\') {
            text << '\\' << ch;
        } else if (ch == '\n') {
            text << "\\n";
        } else if (ch == '\r') {
            text << "\\r";
        } else if (ch == '\t') {
            text << "\\t";
        } else if (static_cast<unsigned char>(ch) < 0x20) {
            text << "?";
        } else {
            text << ch;
        }
    }
    text << '"';
    return text.str();
}

struct Args {
    std::string mode;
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
    if (count < 2) {
        throw std::runtime_error(
            "usage: w72_probe_cand <denominators|run> --ply P --model M --images I "
            "--scale S --heldout a,b,c [--atlas-cap N] [--gutter G] [--glb OUT] --out J");
    }
    Args parsed;
    parsed.mode = args[1];
    if (parsed.mode != "denominators" && parsed.mode != "run") {
        throw std::runtime_error("unknown mode: " + parsed.mode);
    }
    for (int i = 2; i < count; ++i) {
        const std::string flag = args[i];
        if (flag.rfind("--", 0) != 0 || i + 1 >= count) {
            throw std::runtime_error("bad option: " + flag);
        }
        parsed.options[flag.substr(2)] = args[++i];
    }
    return parsed;
}

std::vector<std::string> splitNames(const std::string& text)
{
    std::vector<std::string> names;
    std::size_t start = 0;
    while (start <= text.size()) {
        const std::size_t comma = text.find(',', start);
        const std::string part = text.substr(
            start, comma == std::string::npos ? std::string::npos : comma - start);
        if (!part.empty()) {
            names.push_back(part);
        }
        if (comma == std::string::npos) {
            break;
        }
        start = comma + 1;
    }
    return names;
}

// ---- vertex-connected components (the W29/W66 census definition) ----------
struct ComponentCensus {
    std::vector<std::uint32_t> faceCounts; // sorted descending
    std::vector<std::uint32_t> componentOfVertex;
    std::vector<std::uint32_t> componentOfFace;
    double largestFraction = 0.0;
};

ComponentCensus censusComponents(const arcmesh::Mesh& mesh)
{
    const std::size_t count = mesh.vertices.size();
    std::vector<std::uint32_t> parent(count);
    for (std::size_t i = 0; i < count; ++i) {
        parent[i] = static_cast<std::uint32_t>(i);
    }
    const auto findRoot = [&parent](std::uint32_t value) {
        std::uint32_t root = value;
        while (parent[root] != root) {
            root = parent[root];
        }
        while (parent[value] != root) {
            const std::uint32_t next = parent[value];
            parent[value] = root;
            value = next;
        }
        return root;
    };
    for (const auto& tri : mesh.triangles) {
        const std::uint32_t a = findRoot(tri[0]);
        const std::uint32_t b = findRoot(tri[1]);
        const std::uint32_t c = findRoot(tri[2]);
        parent[a] = b;
        parent[c] = b;
    }
    ComponentCensus census;
    census.componentOfVertex.assign(count, 0);
    std::map<std::uint32_t, std::uint32_t> indexOfRoot;
    std::vector<std::uint32_t> facesPerComponent;
    for (std::size_t v = 0; v < count; ++v) {
        const std::uint32_t root = findRoot(static_cast<std::uint32_t>(v));
        auto [it, inserted] = indexOfRoot.try_emplace(root, 0);
        if (inserted) {
            it->second = static_cast<std::uint32_t>(facesPerComponent.size());
            facesPerComponent.push_back(0);
        }
        census.componentOfVertex[v] = it->second;
    }
    census.componentOfFace.assign(mesh.triangles.size(), 0);
    for (std::size_t f = 0; f < mesh.triangles.size(); ++f) {
        const std::uint32_t comp = census.componentOfVertex[mesh.triangles[f][0]];
        census.componentOfFace[f] = comp;
        ++facesPerComponent[comp];
    }
    census.faceCounts = facesPerComponent;
    std::sort(census.faceCounts.begin(), census.faceCounts.end(),
              [](std::uint32_t a, std::uint32_t b) { return a > b; });
    if (!mesh.triangles.empty()) {
        census.largestFraction = static_cast<double>(census.faceCounts.front()) /
                                 static_cast<double>(mesh.triangles.size());
    }
    return census;
}

std::uint64_t meshHash(const arcmesh::Mesh& mesh)
{
    std::uint64_t hash = 1469598103934665603ull;
    const auto mix = [&hash](const void* data, std::size_t bytes) {
        const auto* bytesPtr = static_cast<const unsigned char*>(data);
        for (std::size_t i = 0; i < bytes; ++i) {
            hash ^= bytesPtr[i];
            hash *= 1099511628211ull;
        }
    };
    for (const auto& vertex : mesh.vertices) {
        mix(&vertex.position, sizeof(vertex.position));
        mix(&vertex.normal, sizeof(vertex.normal));
    }
    for (const auto& tri : mesh.triangles) {
        mix(tri.data(), sizeof(tri));
    }
    return hash;
}

std::string hex64(std::uint64_t value)
{
    std::ostringstream text;
    text << std::hex << std::setw(16) << std::setfill('0') << value;
    return text.str();
}

void writeJson(const std::string& path, const std::string& text)
{
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("cannot write JSON: " + path);
    }
    out << text;
    if (!out) {
        throw std::runtime_error("cannot write JSON: " + path);
    }
}

// ---- finalise mirror (surface_stage.cpp View::finalise, verbatim logic) ---
struct PreparedView {
    arcmesh::Camera camera;
    std::uint64_t id = 0;
    std::string name;
    std::string sha256;
    double scale = 1.0;
    arcmesh::Pyramid pyramid;
    std::vector<arcmesh::SweepPixel> depthMap;
    std::size_t pyramidBytes = 0;
    bool heldOut = false;
};

void finaliseView(PreparedView& view, const arcmesh::Mesh& mesh,
                  std::vector<float> rgb)
{
    arcmesh::LinearImage base;
    base.width = view.camera.width;
    base.height = view.camera.height;
    base.rgba.resize(base.pixelCount() * 4);
    for (std::size_t pixel = 0; pixel < base.pixelCount(); ++pixel) {
        base.rgba[pixel * 4 + 0] = rgb[pixel * 3 + 0];
        base.rgba[pixel * 4 + 1] = rgb[pixel * 3 + 1];
        base.rgba[pixel * 4 + 2] = rgb[pixel * 3 + 2];
        base.rgba[pixel * 4 + 3] = 1.0f;
    }
    std::vector<float>().swap(rgb);
    view.pyramid = arcmesh::buildPyramid(std::move(base), 32);
    view.pyramidBytes = 0;
    for (const auto& level : view.pyramid.levels) {
        view.pyramidBytes += level.image.rgba.size() * sizeof(float);
    }
    const arcmesh::RenderedView depth = arcmesh::renderUntextured(mesh, view.camera);
    view.depthMap.assign(depth.depth.size(), {});
    for (std::size_t pixel = 0; pixel < view.depthMap.size(); ++pixel) {
        view.depthMap[pixel].valid = depth.coverage[pixel] != 0;
        view.depthMap[pixel].depth = depth.depth[pixel];
        view.depthMap[pixel].inverseDepth =
            depth.depth[pixel] > 0.0 ? 1.0 / depth.depth[pixel] : 0.0;
    }
}

// ---- derived density mirror (surface_stage.cpp, verbatim logic) -----------
double derivedTexelsPerUnit(const std::vector<const PreparedView*>& views,
                            std::size_t& sampleCount)
{
    std::vector<double> densities;
    for (const PreparedView* viewPtr : views) {
        const PreparedView& view = *viewPtr;
        if (view.depthMap.empty() || view.camera.width == 0) {
            continue;
        }
        const double focal =
            0.5 * (view.camera.intrinsics.fx + view.camera.intrinsics.fy);
        const std::uint32_t stride = std::max<std::uint32_t>(1, view.camera.width / 128);
        for (std::uint32_t y = 0; y < view.camera.height; y += stride) {
            for (std::uint32_t x = 0; x < view.camera.width; x += stride) {
                const arcmesh::SweepPixel& pixel =
                    view.depthMap[static_cast<std::size_t>(y) * view.camera.width + x];
                if (pixel.valid && pixel.depth > 0.0) {
                    densities.push_back(focal / pixel.depth);
                }
            }
        }
    }
    sampleCount = densities.size();
    if (densities.empty()) {
        return 0.0;
    }
    std::sort(densities.begin(), densities.end());
    const double position = 0.5 * static_cast<double>(densities.size() - 1);
    const auto lower = static_cast<std::size_t>(std::floor(position));
    const auto upper = std::min(lower + 1, densities.size() - 1);
    const double fraction = position - static_cast<double>(lower);
    return densities[lower] * (1.0 - fraction) + densities[upper] * fraction;
}

// Texel-centre rasterisation of the layout's UV triangles, counted per source
// vertex-component: how many texel centres lie inside the component's UV
// triangles, and of those how many are observed (valid), gutter, or neither
// (unpainted). Same texel-centre convention as the atlas (texture.h).
struct ComponentPaint {
    std::uint32_t faces = 0;
    std::uint32_t vertices = 0;
    std::size_t coveredTexels = 0;
    std::size_t validTexels = 0;
    std::size_t gutterTexels = 0;
    std::size_t unpaintedTexels = 0;
};

std::vector<ComponentPaint> perComponentPaint(const arcmesh::Mesh& mesh,
                                              const arcmesh::AtlasLayout& layout,
                                              const arcmesh::Texture& texture,
                                              const ComponentCensus& censusDesc,
                                              double& largestFractionOut)
{
    // censusDesc component ids are in first-vertex order; re-rank by faces.
    const std::uint32_t compCount = static_cast<std::uint32_t>(censusDesc.faceCounts.size());
    std::vector<ComponentPaint> paints(compCount);
    for (std::size_t v = 0; v < mesh.vertices.size(); ++v) {
        ++paints[censusDesc.componentOfVertex[v]].vertices;
    }
    for (std::size_t f = 0; f < mesh.triangles.size(); ++f) {
        ++paints[censusDesc.componentOfFace[f]].faces;
    }
    const double W = static_cast<double>(layout.width);
    const double H = static_cast<double>(layout.height);
    for (std::size_t slot = 0; slot < layout.triangles.size(); ++slot) {
        const std::uint32_t source = layout.chartTriangles[slot];
        ComponentPaint& paint = paints[censusDesc.componentOfFace[source]];
        std::array<std::pair<double, double>, 3> uv{};
        for (std::size_t corner = 0; corner < 3; ++corner) {
            const arcmesh::Uv& point = layout.vertices[layout.triangles[slot][corner]].uv;
            uv[corner] = {point.u, point.v};
        }
        const double minU = std::min({uv[0].first, uv[1].first, uv[2].first});
        const double maxU = std::max({uv[0].first, uv[1].first, uv[2].first});
        const double minV = std::min({uv[0].second, uv[1].second, uv[2].second});
        const double maxV = std::max({uv[0].second, uv[1].second, uv[2].second});
        const long long x0 = std::max<long long>(0, static_cast<long long>(std::floor(minU * W - 0.5)));
        const long long x1 = std::min<long long>(static_cast<long long>(layout.width) - 1,
                                                 static_cast<long long>(std::ceil(maxU * W - 0.5)));
        const long long y0 = std::max<long long>(0, static_cast<long long>(std::floor(minV * H - 0.5)));
        const long long y1 = std::min<long long>(static_cast<long long>(layout.height) - 1,
                                                 static_cast<long long>(std::ceil(maxV * H - 0.5)));
        const double denom = (uv[1].second - uv[2].second) * (uv[0].first - uv[2].first) +
                             (uv[2].first - uv[1].first) * (uv[0].second - uv[2].second);
        if (denom == 0.0) {
            continue;
        }
        for (long long y = y0; y <= y1; ++y) {
            for (long long x = x0; x <= x1; ++x) {
                const double px = (static_cast<double>(x) + 0.5) / W;
                const double py = (static_cast<double>(y) + 0.5) / H;
                const double a = ((uv[1].second - uv[2].second) * (px - uv[2].first) +
                                  (uv[2].first - uv[1].first) * (py - uv[2].second)) / denom;
                const double b = ((uv[2].second - uv[0].second) * (px - uv[2].first) +
                                  (uv[0].first - uv[2].first) * (py - uv[2].second)) / denom;
                const double c = 1.0 - a - b;
                if (a < -1e-12 || b < -1e-12 || c < -1e-12) {
                    continue;
                }
                ++paint.coveredTexels;
                const std::size_t index = texture.index(static_cast<std::uint32_t>(x),
                                                        static_cast<std::uint32_t>(y));
                const bool valid = texture.valid[index] != 0;
                const bool gutter = texture.gutter[index] != 0;
                if (valid) {
                    ++paint.validTexels;
                } else if (gutter) {
                    ++paint.gutterTexels;
                } else {
                    ++paint.unpaintedTexels;
                }
            }
        }
    }
    // Rank by face count descending (ties: covered texels descending).
    std::vector<std::uint32_t> order(compCount);
    for (std::uint32_t i = 0; i < compCount; ++i) {
        order[i] = i;
    }
    std::sort(order.begin(), order.end(), [&paints](std::uint32_t a, std::uint32_t b) {
        if (paints[a].faces != paints[b].faces) {
            return paints[a].faces > paints[b].faces;
        }
        return paints[a].coveredTexels > paints[b].coveredTexels;
    });
    std::vector<ComponentPaint> ranked;
    ranked.reserve(compCount);
    for (const std::uint32_t id : order) {
        ranked.push_back(paints[id]);
    }
    largestFractionOut = mesh.triangles.empty()
        ? 0.0
        : static_cast<double>(ranked.front().faces) / static_cast<double>(mesh.triangles.size());
    return ranked;
}

std::string meshJson(const arcmesh::Mesh& mesh, const arcmesh::PlyReadResult& read,
                     const arcmesh::MeshAudit& audit)
{
    std::ostringstream j;
    j << "{\"vertices\":" << mesh.vertices.size()
      << ",\"triangles\":" << mesh.triangles.size()
      << ",\"ply_boundary_edges\":" << read.boundaryEdges
      << ",\"ply_nonmanifold_edges\":" << read.nonManifoldEdges
      << ",\"ply_misoriented_edges\":" << read.misorientedEdges
      << ",\"audit_edges\":" << audit.edges
      << ",\"audit_boundary_edges\":" << audit.boundaryEdges
      << ",\"audit_nonmanifold_edges\":" << audit.nonManifoldEdges
      << ",\"audit_misoriented_edges\":" << audit.misorientedEdges
      << ",\"audit_euler\":" << audit.eulerCharacteristic
      << ",\"audit_signed_volume\":" << jsonNumber(audit.signedVolume)
      << ",\"audit_edge_components\":" << audit.components
      << ",\"audit_largest_component_faces\":" << audit.largestComponentFaces
      << ",\"audit_largest_component_fraction\":" << jsonNumber(audit.largestComponentFaceFraction)
      << ",\"audit_components_le8\":" << audit.componentsLe8Faces << "}";
    return j.str();
}

std::string boundsJson(const arcmesh::Mesh& mesh)
{
    std::array<double, 3> lo{std::numeric_limits<double>::infinity(),
                             std::numeric_limits<double>::infinity(),
                             std::numeric_limits<double>::infinity()};
    std::array<double, 3> hi{-std::numeric_limits<double>::infinity(),
                             -std::numeric_limits<double>::infinity(),
                             -std::numeric_limits<double>::infinity()};
    for (const auto& vertex : mesh.vertices) {
        const std::array<double, 3> p{vertex.position.x, vertex.position.y, vertex.position.z};
        for (std::size_t i = 0; i < 3; ++i) {
            lo[i] = std::min(lo[i], p[i]);
            hi[i] = std::max(hi[i], p[i]);
        }
    }
    std::ostringstream j;
    j << "{\"min\":[" << jsonNumber(lo[0]) << "," << jsonNumber(lo[1]) << "," << jsonNumber(lo[2])
      << "],\"max\":[" << jsonNumber(hi[0]) << "," << jsonNumber(hi[1]) << "," << jsonNumber(hi[2])
      << "]}";
    return j.str();
}

// ---- denominators mode -------------------------------------------------------
int runDenominators(const Args& args)
{
    const auto totalStart = Clock::now();
    const std::string plyPath = args.need("ply");
    const std::string modelDir = args.need("model");
    const double scale = std::stod(args.need("scale"));
    const std::vector<std::string> heldNames = splitNames(args.need("heldout"));
    if (heldNames.empty()) {
        throw std::runtime_error("denominators needs at least one held-out view");
    }

    const arcmesh::PlyReadResult read = arcmesh::readPly(plyPath);
    const arcmesh::Mesh& mesh = read.mesh;
    const arcmesh::MeshAudit audit = arcmesh::auditMesh(mesh);
    const ComponentCensus census = censusComponents(mesh);
    const arcmesh::ColmapModel model = arcmesh::loadColmapTextModel(modelDir);

    std::vector<const arcmesh::ColmapImage*> images;
    for (const auto& [id, image] : model.images) {
        (void)id;
        images.push_back(&image);
    }
    std::sort(images.begin(), images.end(),
              [](const arcmesh::ColmapImage* a, const arcmesh::ColmapImage* b) {
                  return a->name < b->name;
              });

    std::ostringstream j;
    j << "{\"schema\":\"w72-denominators-v1\",\"mode\":\"denominators\""
      << ",\"ply\":" << jsonString(plyPath)
      << ",\"model\":" << jsonString(modelDir)
      << ",\"scale\":" << jsonNumber(scale)
      << ",\"mesh\":" << meshJson(mesh, read, audit)
      << ",\"bounds\":" << boundsJson(mesh)
      << ",\"vertex_components\":{"
      << "\"count\":" << census.faceCounts.size()
      << ",\"largest_fraction\":" << jsonNumber(census.largestFraction)
      << ",\"face_counts_sorted_desc\":[";
    for (std::size_t i = 0; i < census.faceCounts.size(); ++i) {
        if (i != 0) {
            j << ",";
        }
        j << census.faceCounts[i];
    }
    j << "]},\"views\":[";
    bool first = true;
    for (const arcmesh::ColmapImage* image : images) {
        const arcmesh::ColmapCamera& colmapCamera = model.cameras.at(image->cameraId);
        const arcmesh::Camera camera = arcmesh::cameraForImage(model, *image);
        const arcmesh::Vec3 centre = camera.worldToCamera.applyInverse({0.0, 0.0, 0.0});
        if (!first) {
            j << ",";
        }
        first = false;
        j << "{\"id\":" << image->id
          << ",\"name\":" << jsonString(image->name)
          << ",\"camera_id\":" << image->cameraId
          << ",\"camera_model\":" << jsonString(colmapCamera.model)
          << ",\"width\":" << colmapCamera.width
          << ",\"height\":" << colmapCamera.height
          << ",\"fx\":" << jsonNumber(colmapCamera.intrinsics.fx)
          << ",\"fy\":" << jsonNumber(colmapCamera.intrinsics.fy)
          << ",\"cx\":" << jsonNumber(colmapCamera.intrinsics.cx)
          << ",\"cy\":" << jsonNumber(colmapCamera.intrinsics.cy)
          << ",\"k1\":" << jsonNumber(colmapCamera.intrinsics.k1)
          << ",\"k2\":" << jsonNumber(colmapCamera.intrinsics.k2)
          << ",\"centre\":[" << jsonNumber(centre.x) << "," << jsonNumber(centre.y)
          << "," << jsonNumber(centre.z) << "]}";
    }
    j << "],\"held_out\":[";
    first = true;
    for (const std::string& name : heldNames) {
        const arcmesh::ColmapImage* found = nullptr;
        for (const arcmesh::ColmapImage* image : images) {
            if (image->name == name) {
                found = image;
            }
        }
        if (found == nullptr) {
            throw std::runtime_error("held-out view not in model: " + name);
        }
        arcmesh::Camera camera = arcmesh::cameraForImage(model, *found);
        camera.intrinsics = arcmesh::scaledIntrinsics(camera.intrinsics, scale);
        camera.width = static_cast<std::uint32_t>(std::lround(
            static_cast<double>(model.cameras.at(found->cameraId).width) * scale));
        camera.height = static_cast<std::uint32_t>(std::lround(
            static_cast<double>(model.cameras.at(found->cameraId).height) * scale));
        const arcmesh::RenderedView rendered = arcmesh::renderUntextured(mesh, camera);
        std::size_t covered = 0;
        for (const std::uint8_t flag : rendered.coverage) {
            if (flag != 0) {
                ++covered;
            }
        }
        if (!first) {
            j << ",";
        }
        first = false;
        j << "{\"name\":" << jsonString(name)
          << ",\"id\":" << found->id
          << ",\"width\":" << camera.width
          << ",\"height\":" << camera.height
          << ",\"covered_pixels\":" << covered << "}";
    }
    j << "],\"seconds\":" << jsonNumber(secondsSince(totalStart)) << "}\n";
    writeJson(args.need("out"), j.str());
    std::cout << "w72 denominators ok\n";
    return 0;
}

// ---- run mode ------------------------------------------------------------------
std::uint32_t floatBits(float value)
{
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

using PosUvKey = std::array<std::uint32_t, 5>;
using PosTriKey = std::array<std::uint32_t, 9>;

int runMain(const Args& args)
{
    double secRead = 0, secViews = 0, secAtlas = 0, secBake = 0, secEval = 0,
           secExport = 0, secRound = 0, secPaint = 0;
    const auto totalStart = Clock::now();
    const std::string plyPath = args.need("ply");
    const std::string modelDir = args.need("model");
    const std::string imagesDir = args.need("images");
    const std::string glbPath = args.need("glb");
    const double scale = std::stod(args.need("scale"));
    const std::uint32_t atlasCap = static_cast<std::uint32_t>(std::stoul(args.need("atlas-cap")));
    const std::uint32_t gutter = static_cast<std::uint32_t>(std::stoul(args.need("gutter")));
    const std::vector<std::string> heldNames = splitNames(args.need("heldout"));
    if (heldNames.empty()) {
        throw std::runtime_error("run needs at least one held-out view");
    }
    const std::set<std::string> heldSet(heldNames.begin(), heldNames.end());
    if (heldSet.size() != heldNames.size()) {
        throw std::runtime_error("held-out names repeat");
    }

    auto t0 = Clock::now();
    const arcmesh::PlyReadResult read = arcmesh::readPly(plyPath);
    const arcmesh::Mesh& mesh = read.mesh;
    const arcmesh::MeshAudit audit = arcmesh::auditMesh(mesh);
    const ComponentCensus census = censusComponents(mesh);
    const std::string rawHashBefore = hex64(meshHash(mesh));
    secRead = secondsSince(t0);

    // Views: production load (decode + pyramid-level selection + scaled
    // intrinsics incl. distortion), ordered by image name. Bake set excludes
    // the held-out names; held-out views are finalised the same way but never
    // bake, never measure density.
    t0 = Clock::now();
    const arcmesh::ColmapModel model = arcmesh::loadColmapTextModel(modelDir);
    std::vector<const arcmesh::ColmapImage*> images;
    for (const auto& [id, image] : model.images) {
        (void)id;
        images.push_back(&image);
    }
    std::sort(images.begin(), images.end(),
              [](const arcmesh::ColmapImage* a, const arcmesh::ColmapImage* b) {
                  return a->name < b->name;
              });
    std::vector<PreparedView> views;
    std::vector<const PreparedView*> bakePtrs;
    std::vector<const PreparedView*> heldPtrs;
    std::set<std::string> seenNames;
    for (const arcmesh::ColmapImage* image : images) {
        if (!seenNames.insert(image->name).second) {
            throw std::runtime_error("duplicate image name in model: " + image->name);
        }
        arcmesh::app::dense::LevelView level =
            arcmesh::app::dense::loadLevelView(model, *image, imagesDir, scale);
        PreparedView view;
        view.camera = level.camera;
        view.id = level.id;
        view.name = level.name;
        view.sha256 = level.sha256;
        view.scale = level.scale;
        view.heldOut = heldSet.count(level.name) != 0;
        finaliseView(view, mesh, std::move(level.rgb));
        views.push_back(std::move(view));
    }
    // Pointers must be taken after the vector is complete (no reallocation).
    for (const PreparedView& view : views) {
        (view.heldOut ? heldPtrs : bakePtrs).push_back(&view);
    }
    if (bakePtrs.empty()) {
        throw std::runtime_error("no bake views left after holding out");
    }
    if (heldPtrs.size() != heldNames.size()) {
        throw std::runtime_error("held-out count mismatch: model has fewer matching names");
    }
    secViews = secondsSince(t0);

    // Density from the bake views' depth maps only (disjoint principle),
    // clamped exactly as buildAtlasForMesh clamps.
    std::size_t densitySamples = 0;
    double derived = derivedTexelsPerUnit(bakePtrs, densitySamples);
    constexpr double kMinimumTexelsPerUnit = 1.0;
    constexpr double kMaximumTexelsPerUnit = 100000.0;
    const double wanted = std::clamp(derived, kMinimumTexelsPerUnit, kMaximumTexelsPerUnit);

    t0 = Clock::now();
    arcmesh::AtlasOptions atlasOptions;
    atlasOptions.targetAtlasSize = atlasCap;
    atlasOptions.gutter = gutter;
    atlasOptions.texelsPerUnit = wanted;
    const arcmesh::AtlasLayout layout = arcmesh::buildAtlasCompact(mesh, atlasOptions);
    std::string atlasError;
    const bool atlasValid = arcmesh::validateAtlas(layout, &atlasError);
    secAtlas = secondsSince(t0);
    if (!atlasValid) {
        throw std::runtime_error("atlas invalid: " + atlasError);
    }

    std::vector<arcmesh::BakeSourceView> sources;
    sources.reserve(bakePtrs.size());
    for (const PreparedView* view : bakePtrs) {
        arcmesh::BakeSourceView source;
        source.camera = view->camera;
        source.pyramid = &view->pyramid;
        source.depthMap = view->depthMap.empty() ? nullptr : view->depthMap.data();
        source.confidence = nullptr;
        source.exposureScale = 1.0;
        sources.push_back(source);
    }

    t0 = Clock::now();
    arcmesh::BakeOptions bakeOptions;
    bakeOptions.gutterDilation = gutter;
    arcmesh::BakeStats bakeStats;
    const arcmesh::Texture texture =
        arcmesh::bakeTexture(mesh, layout, sources.data(), sources.size(), bakeOptions, &bakeStats);
    secBake = secondsSince(t0);

    t0 = Clock::now();
    std::vector<arcmesh::HeldOutView> heldViews;
    for (const PreparedView* view : heldPtrs) {
        arcmesh::HeldOutView held;
        held.camera = view->camera;
        held.image = view->pyramid.levels.empty() ? nullptr : &view->pyramid.levels.front().image;
        heldViews.push_back(held);
    }
    const arcmesh::TextureMetrics metrics = arcmesh::evaluateTexture(
        mesh, layout, texture, sources.data(), sources.size(), heldViews.data(),
        heldViews.size());
    std::size_t visibilityStride = 1;
    const std::vector<arcmesh::ViewVisibilityStats> perView = arcmesh::measureViewVisibility(
        mesh, layout, texture, sources.data(), sources.size(), 4000000, &visibilityStride);
    struct HeldRender {
        std::string name;
        std::uint64_t id = 0;
        std::size_t covered = 0;
        std::size_t holes = 0;
        std::size_t coveredOnBlack = 0;
        double psnr = 0.0;
        double mae = 0.0;
        std::uint32_t width = 0;
        std::uint32_t height = 0;
    };
    const auto encodedLuminance = [](const float* rgb) {
        const double linear = std::clamp(
            0.2126 * static_cast<double>(rgb[0]) + 0.7152 * static_cast<double>(rgb[1]) +
                0.0722 * static_cast<double>(rgb[2]),
            0.0, 1.0);
        return static_cast<double>(arcmesh::linearToSrgb(static_cast<float>(linear)));
    };
    std::vector<HeldRender> heldRenders;
    for (const PreparedView* view : heldPtrs) {
        const arcmesh::RenderedView rendered =
            arcmesh::renderTextured(mesh, layout, texture, view->camera);
        HeldRender entry;
        entry.name = view->name;
        entry.id = view->id;
        entry.width = rendered.width;
        entry.height = rendered.height;
        const arcmesh::LinearImage& truth = view->pyramid.levels.front().image;
        double squared = 0.0;
        double absolute = 0.0;
        for (std::size_t pixel = 0; pixel < rendered.coverage.size(); ++pixel) {
            if (rendered.coverage[pixel] == 0) {
                continue;
            }
            ++entry.covered;
            const bool isHole = rendered.rgb[pixel * 3 + 0] == 1.0f &&
                                rendered.rgb[pixel * 3 + 1] == 0.0f &&
                                rendered.rgb[pixel * 3 + 2] == 1.0f;
            if (isHole) {
                ++entry.holes;
            }
            const float* truthPixel = truth.pixel(
                static_cast<std::uint32_t>(pixel % rendered.width),
                static_cast<std::uint32_t>(pixel / rendered.width));
            if (truthPixel[0] == 0.0f && truthPixel[1] == 0.0f && truthPixel[2] == 0.0f) {
                ++entry.coveredOnBlack;
            }
            const double diff = encodedLuminance(&rendered.rgb[pixel * 3]) -
                                encodedLuminance(truthPixel);
            squared += diff * diff;
            absolute += std::fabs(diff);
        }
        if (entry.covered > 0) {
            const double mse = squared / static_cast<double>(entry.covered);
            entry.psnr = mse > 0.0 ? -10.0 * std::log10(mse) : 999.0;
            entry.mae = absolute / static_cast<double>(entry.covered);
        }
        heldRenders.push_back(entry);
    }
    secEval = secondsSince(t0);

    t0 = Clock::now();
    double largestFraction = 0.0;
    const std::vector<ComponentPaint> paints =
        perComponentPaint(mesh, layout, texture, census, largestFraction);
    secPaint = secondsSince(t0);

    // Texture flag census (valid / gutter / both / neither).
    std::size_t texValid = 0, texGutter = 0, texBoth = 0, texNeither = 0;
    for (std::size_t i = 0; i < texture.texelCount(); ++i) {
        const bool valid = texture.valid[i] != 0;
        const bool gutterFlag = texture.gutter[i] != 0;
        if (valid && gutterFlag) {
            ++texBoth;
        } else if (valid) {
            ++texValid;
        } else if (gutterFlag) {
            ++texGutter;
        } else {
            ++texNeither;
        }
    }

    // ACTUAL application export, preserve policy (production TU).
    t0 = Clock::now();
    arcmesh::app::surface::GlbRequest glbRequest;
    glbRequest.output = glbPath;
    glbRequest.metricScale = false;
    glbRequest.exportPolicy = "preserve";
    for (const PreparedView* view : bakePtrs) {
        glbRequest.textureSourceIds.push_back(view->id);
    }
    const arcmesh::app::surface::ExportResult exported =
        arcmesh::app::surface::exportGlbChecked(mesh, layout, texture, glbRequest);
    const std::string rawHashAfter = hex64(meshHash(mesh));
    secExport = secondsSince(t0);
    if (!exported.ok) {
        throw std::runtime_error("exportGlbChecked refused preserve: " + exported.refusal);
    }

    t0 = Clock::now();
    const arcmesh::GlbValidation validation = arcmesh::validateGlb(glbPath);
    const arcmesh::GlbGeometry geo = arcmesh::readGlbGeometry(glbPath);
    std::size_t posUvMismatch = 0, triMismatch = 0;
    if (geo.positions.size() == layout.vertices.size() &&
        geo.uvs.size() == layout.vertices.size() &&
        geo.indices.size() == 3 * layout.triangles.size() &&
        exported.orientation.mesh.triangles.size() == mesh.triangles.size()) {
        std::map<PosUvKey, long long> expectedPosUv, actualPosUv;
        for (const auto& av : layout.vertices) {
            const auto& src = mesh.vertices[av.sourceVertex];
            ++expectedPosUv[PosUvKey{floatBits(static_cast<float>(src.position.x)),
                                     floatBits(static_cast<float>(src.position.y)),
                                     floatBits(static_cast<float>(src.position.z)),
                                     floatBits(av.uv.u), floatBits(av.uv.v)}];
        }
        for (std::size_t i = 0; i < geo.positions.size(); ++i) {
            ++actualPosUv[PosUvKey{floatBits(static_cast<float>(geo.positions[i].x)),
                                   floatBits(static_cast<float>(geo.positions[i].y)),
                                   floatBits(static_cast<float>(geo.positions[i].z)),
                                   floatBits(geo.uvs[i].u), floatBits(geo.uvs[i].v)}];
        }
        for (const auto& [key, count] : expectedPosUv) {
            const auto it = actualPosUv.find(key);
            const long long actual = it == actualPosUv.end() ? 0 : it->second;
            if (actual != count) {
                posUvMismatch += static_cast<std::size_t>(std::llabs(actual - count));
            }
        }
        for (const auto& [key, count] : actualPosUv) {
            if (expectedPosUv.find(key) == expectedPosUv.end()) {
                posUvMismatch += static_cast<std::size_t>(count);
            }
        }
        std::map<PosTriKey, long long> expectedTri, actualTri;
        const arcmesh::Mesh& oriented = exported.orientation.mesh;
        for (const auto& tri : oriented.triangles) {
            PosTriKey key{};
            for (std::size_t corner = 0; corner < 3; ++corner) {
                const auto& p = oriented.vertices[tri[corner]].position;
                key[corner * 3 + 0] = floatBits(static_cast<float>(p.x));
                key[corner * 3 + 1] = floatBits(static_cast<float>(p.y));
                key[corner * 3 + 2] = floatBits(static_cast<float>(p.z));
            }
            ++expectedTri[key];
        }
        for (std::size_t i = 0; i + 2 < geo.indices.size(); i += 3) {
            PosTriKey key{};
            for (std::size_t corner = 0; corner < 3; ++corner) {
                const auto& p = geo.positions[geo.indices[i + corner]];
                key[corner * 3 + 0] = floatBits(static_cast<float>(p.x));
                key[corner * 3 + 1] = floatBits(static_cast<float>(p.y));
                key[corner * 3 + 2] = floatBits(static_cast<float>(p.z));
            }
            ++actualTri[key];
        }
        for (const auto& [key, count] : expectedTri) {
            const auto it = actualTri.find(key);
            const long long actual = it == actualTri.end() ? 0 : it->second;
            if (actual != count) {
                triMismatch += static_cast<std::size_t>(std::llabs(actual - count));
            }
        }
        for (const auto& [key, count] : actualTri) {
            if (expectedTri.find(key) == expectedTri.end()) {
                triMismatch += static_cast<std::size_t>(count);
            }
        }
    }
    secRound = secondsSince(t0);

    std::ostringstream j;
    j << "{\"schema\":\"w72-run-v1\",\"mode\":\"run\""
      << ",\"inputs\":{\"ply\":" << jsonString(plyPath)
      << ",\"model\":" << jsonString(modelDir)
      << ",\"images\":" << jsonString(imagesDir)
      << ",\"scale\":" << jsonNumber(scale)
      << ",\"atlas_cap\":" << atlasCap
      << ",\"gutter\":" << gutter << "}"
      << ",\"mesh\":" << meshJson(mesh, read, audit)
      << ",\"bounds\":" << boundsJson(mesh)
      << ",\"vertex_components\":{\"count\":" << census.faceCounts.size()
      << ",\"largest_fraction\":" << jsonNumber(census.largestFraction) << "}"
      << ",\"views\":[";
    {
        bool first = true;
        for (const PreparedView& view : views) {
            if (!first) {
                j << ",";
            }
            first = false;
            const arcmesh::Vec3 centre =
                view.camera.worldToCamera.applyInverse({0.0, 0.0, 0.0});
            j << "{\"id\":" << view.id
              << ",\"name\":" << jsonString(view.name)
              << ",\"role\":" << jsonString(view.heldOut ? "held_out" : "bake")
              << ",\"sha256\":" << jsonString(view.sha256)
              << ",\"scale\":" << jsonNumber(view.scale)
              << ",\"width\":" << view.camera.width
              << ",\"height\":" << view.camera.height
              << ",\"fx\":" << jsonNumber(view.camera.intrinsics.fx)
              << ",\"fy\":" << jsonNumber(view.camera.intrinsics.fy)
              << ",\"cx\":" << jsonNumber(view.camera.intrinsics.cx)
              << ",\"cy\":" << jsonNumber(view.camera.intrinsics.cy)
              << ",\"model\":" << static_cast<std::uint32_t>(view.camera.intrinsics.model)
              << ",\"k1\":" << jsonNumber(view.camera.intrinsics.k1)
              << ",\"k2\":" << jsonNumber(view.camera.intrinsics.k2)
              << ",\"centre\":[" << jsonNumber(centre.x) << "," << jsonNumber(centre.y)
              << "," << jsonNumber(centre.z) << "],\"pyramid_bytes\":" << view.pyramidBytes << "}";
        }
    }
    j << "],\"density\":{\"derived_texels_per_unit\":" << jsonNumber(derived)
      << ",\"wanted_texels_per_unit\":" << jsonNumber(wanted)
      << ",\"samples\":" << densitySamples
      << ",\"atlas_texels_per_unit\":" << jsonNumber(layout.texelsPerUnit) << "}"
      << ",\"atlas\":{\"width\":" << layout.width
      << ",\"height\":" << layout.height
      << ",\"requested_width\":" << layout.requestedAtlasSize
      << ",\"charts\":" << layout.charts.size()
      << ",\"duplicate_vertices\":" << layout.duplicateVertices
      << ",\"coverage\":" << jsonNumber(layout.coverage)
      << ",\"max_distortion\":" << jsonNumber(layout.maxDistortion)
      << ",\"mean_distortion\":" << jsonNumber(layout.meanDistortion)
      << ",\"flipped_triangles\":" << layout.flippedTriangles
      << ",\"texels_per_unit\":" << jsonNumber(layout.texelsPerUnit)
      << ",\"valid\":" << (atlasValid ? "true" : "false")
      << ",\"charting\":{\"grown\":" << layout.charting.grown
      << ",\"merged\":" << layout.charting.merged
      << ",\"grouped\":" << layout.charting.grouped
      << ",\"sub_texel_triangles\":" << layout.charting.subTexelTriangles
      << ",\"degenerate_triangles\":" << layout.charting.degenerateTriangles
      << ",\"cone_degrees\":" << jsonNumber(layout.charting.coneDegrees)
      << ",\"text\":" << jsonString(arcmesh::describeCharting(layout)) << "}}"
      << ",\"bake\":{\"texels\":" << bakeStats.texels
      << ",\"valid_texels\":" << bakeStats.validTexels
      << ",\"gutter_texels\":" << bakeStats.gutterTexels
      << ",\"no_view_texels\":" << bakeStats.noViewTexels
      << ",\"rejected_frustum\":" << bakeStats.rejectedFrustum
      << ",\"rejected_behind_camera\":" << bakeStats.rejectedBehindCamera
      << ",\"rejected_backface\":" << bakeStats.rejectedBackface
      << ",\"rejected_occluded\":" << bakeStats.rejectedOccluded
      << ",\"rejected_disagreement\":" << bakeStats.rejectedDisagreement
      << ",\"mean_sample_count\":" << jsonNumber(bakeStats.meanSampleCount)
      << ",\"mean_texel_footprint\":" << jsonNumber(bakeStats.meanTexelFootprint)
      << ",\"seam_colour_error\":" << jsonNumber(bakeStats.seamColourError)
      << ",\"seam_colour_error_before\":" << jsonNumber(bakeStats.seamColourErrorBefore)
      << ",\"seam_pairs\":" << bakeStats.seamPairs
      << ",\"seconds\":" << jsonNumber(bakeStats.seconds) << "}"
      << ",\"texture_counts\":{\"valid_only\":" << texValid
      << ",\"gutter_only\":" << texGutter
      << ",\"both\":" << texBoth
      << ",\"neither\":" << texNeither
      << ",\"texels\":" << texture.texelCount() << "}"
      << ",\"metrics\":{\"coverage\":" << jsonNumber(metrics.coverage)
      << ",\"triangle_coverage_fraction\":" << jsonNumber(metrics.coverageFractionOfTexelsInsideTriangles)
      << ",\"rect_fill_fraction\":" << jsonNumber(metrics.rectFillFraction)
      << ",\"observed_texels\":" << metrics.observedTexels
      << ",\"triangle_texels\":" << metrics.triangleTexels
      << ",\"rectangle_texels\":" << metrics.rectangleTexels
      << ",\"mean_sample_count\":" << jsonNumber(metrics.meanSampleCount)
      << ",\"mean_texel_footprint\":" << jsonNumber(metrics.meanTexelFootprint)
      << ",\"chart_distortion_max\":" << jsonNumber(metrics.chartDistortionMax)
      << ",\"chart_distortion_mean\":" << jsonNumber(metrics.chartDistortionMean)
      << ",\"distortion_excluded_triangles\":" << metrics.distortionExcludedTriangles
      << ",\"seam_samples\":" << metrics.seamSamples
      << ",\"seam_error_mean\":" << jsonNumber(metrics.seamErrorMean)
      << ",\"seam_error_p95\":" << jsonNumber(metrics.seamErrorP95)
      << ",\"seam_error_max\":" << jsonNumber(metrics.seamErrorMax)
      << ",\"leaked_texels\":" << metrics.leakedTexels
      << ",\"leaked_texels_from_occlusion\":" << metrics.leakedTexelsFromOcclusion
      << ",\"leakage_fraction\":" << jsonNumber(metrics.leakageFraction)
      << ",\"sharpness_ratio\":" << jsonNumber(metrics.sharpnessRatio)
      << ",\"sharpness_pairs\":" << metrics.sharpnessPairs
      << ",\"seconds\":" << jsonNumber(metrics.seconds) << "}"
      << ",\"held_out\":{\"count\":" << heldViews.size()
      << ",\"pixels\":" << metrics.heldOutPixels
      << ",\"psnr\":" << jsonNumber(metrics.heldOutPsnr)
      << ",\"ssim\":" << jsonNumber(metrics.heldOutSsim)
      << ",\"mae\":" << jsonNumber(metrics.heldOutMeanAbsError) << "}"
      << ",\"held_out_per_view\":[";
    {
        bool first = true;
        for (const HeldRender& entry : heldRenders) {
            if (!first) {
                j << ",";
            }
            first = false;
            j << "{\"name\":" << jsonString(entry.name)
              << ",\"id\":" << entry.id
              << ",\"width\":" << entry.width
              << ",\"height\":" << entry.height
              << ",\"covered_pixels\":" << entry.covered
              << ",\"hole_pixels\":" << entry.holes
              << ",\"covered_on_black_pixels\":" << entry.coveredOnBlack
              << ",\"psnr\":" << jsonNumber(entry.psnr)
              << ",\"mae\":" << jsonNumber(entry.mae) << "}";
        }
    }
    j << "],\"per_view\":[";
    {
        bool first = true;
        for (const auto& entry : perView) {
            if (!first) {
                j << ",";
            }
            first = false;
            j << "{\"id\":" << entry.viewId
              << ",\"tested\":" << entry.tested
              << ",\"accepted\":" << entry.accepted
              << ",\"rejected_frustum\":" << entry.rejectedFrustum
              << ",\"rejected_backface\":" << entry.rejectedBackface
              << ",\"rejected_occluded_by_depth\":" << entry.rejectedOccludedByDepth
              << ",\"rejected_occluded_by_mesh\":" << entry.rejectedOccludedByMesh
              << ",\"chosen_by_bake\":" << entry.chosenByBake
              << ",\"chosen_but_hidden\":" << entry.chosenButHidden << "}";
        }
    }
    j << "],\"visibility_stride\":" << visibilityStride
      << ",\"components_paint\":[";
    {
        bool first = true;
        for (const ComponentPaint& paint : paints) {
            if (!first) {
                j << ",";
            }
            first = false;
            const double frac = paint.coveredTexels == 0
                ? 0.0
                : static_cast<double>(paint.unpaintedTexels) /
                      static_cast<double>(paint.coveredTexels);
            j << "{\"faces\":" << paint.faces
              << ",\"vertices\":" << paint.vertices
              << ",\"covered_texels\":" << paint.coveredTexels
              << ",\"valid_texels\":" << paint.validTexels
              << ",\"gutter_texels\":" << paint.gutterTexels
              << ",\"unpainted_texels\":" << paint.unpaintedTexels
              << ",\"unpainted_fraction\":" << jsonNumber(frac) << "}";
        }
    }
    j << "],\"largest_component_fraction\":" << jsonNumber(largestFraction)
      << ",\"export\":{\"ok\":true,\"policy\":\"preserve\""
      << ",\"report\":{\"bytes\":" << exported.report.bytes
      << ",\"vertices\":" << exported.report.vertices
      << ",\"triangles\":" << exported.report.triangles
      << ",\"texture_width\":" << exported.report.textureWidth
      << ",\"texture_height\":" << exported.report.textureHeight
      << ",\"png_bytes\":" << exported.report.pngBytes
      << ",\"indices_uint16\":" << (exported.report.indicesUint16 ? "true" : "false")
      << ",\"inferred_faces\":" << exported.report.inferredFaces
      << ",\"warnings\":[";
    for (std::size_t i = 0; i < exported.report.warnings.size(); ++i) {
        if (i != 0) {
            j << ",";
        }
        j << jsonString(exported.report.warnings[i]);
    }
    j << "]},\"orientation\":{\"flipped_faces\":" << exported.orientation.flippedFaces
      << ",\"misoriented_before\":" << exported.orientation.misorientedEdgesBefore
      << ",\"misoriented_after\":" << exported.orientation.misorientedEdgesAfter
      << ",\"nonmanifold_edges\":" << exported.orientation.nonManifoldEdges
      << ",\"components\":" << exported.orientation.components << "}"
      << ",\"raw_mesh_hash_before\":" << jsonString(rawHashBefore)
      << ",\"raw_mesh_hash_after\":" << jsonString(rawHashAfter) << "}"
      << ",\"validation\":{\"ok\":" << (validation.ok ? "true" : "false")
      << ",\"errors\":[";
    for (std::size_t i = 0; i < validation.errors.size(); ++i) {
        if (i != 0) {
            j << ",";
        }
        j << jsonString(validation.errors[i]);
    }
    j << "],\"vertices\":" << validation.vertices
      << ",\"triangles\":" << validation.triangles
      << ",\"texture_width\":" << validation.textureWidth
      << ",\"texture_height\":" << validation.textureHeight
      << ",\"uv_out_of_range\":" << validation.uvOutOfRange
      << ",\"nonfinite_values\":" << validation.nonFiniteValues
      << ",\"max_normal_error\":" << jsonNumber(validation.maxNormalError)
      << ",\"has_fill_primitive\":" << (validation.hasFillPrimitive ? "true" : "false")
      << ",\"fill_triangles\":" << validation.fillTriangles << "}"
      << ",\"round_trip\":{\"pos_uv_mismatch\":" << posUvMismatch
      << ",\"tri_mismatch\":" << triMismatch
      << ",\"glb_vertices\":" << geo.positions.size()
      << ",\"glb_indices\":" << geo.indices.size()
      << ",\"png_bytes\":" << geo.png.size() << "}"
      << ",\"seconds\":{\"read\":" << jsonNumber(secRead)
      << ",\"views\":" << jsonNumber(secViews)
      << ",\"atlas\":" << jsonNumber(secAtlas)
      << ",\"bake\":" << jsonNumber(secBake)
      << ",\"eval\":" << jsonNumber(secEval)
      << ",\"paint_components\":" << jsonNumber(secPaint)
      << ",\"export\":" << jsonNumber(secExport)
      << ",\"round_trip\":" << jsonNumber(secRound)
      << ",\"total\":" << jsonNumber(secondsSince(totalStart)) << "}}\n";
    writeJson(args.need("out"), j.str());
    std::cout << "w72 run ok glb=" << glbPath << "\n";
    return 0;
}

} // namespace

int main(int count, char* args[])
{
    try {
        const Args parsed = parseArgs(count, args);
        return parsed.mode == "denominators" ? runDenominators(parsed) : runMain(parsed);
    } catch (const std::exception& error) {
        std::cerr << "w72_probe: " << error.what() << '\n';
        return 3;
    }
}
