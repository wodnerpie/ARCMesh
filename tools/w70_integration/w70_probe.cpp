// W70 probe (evaluation only, new file). FOUR modes:
//
//   w70_probe genfield <spec> --gen-out <path>
//       Writes a fresh AMTS v1 field (CREATE_NEW) using the production
//       analytic sampler (arcmesh::sampleField) over the UNION (min) of two
//       sphere SDFs: a main sphere plus a separated smaller sphere, sampled
//       in observed-band mode (|f| <= 5 voxels), weight x2 so the frozen
//       minWeight 1.1 applies. Specs are disjoint from every W65/W66/W67/W68
//       spec:
//         w70d1  dev:        main (-0.30,0.28,0.20) r0.59,
//                            small (0.62,-0.40,-0.32) r0.20, gap ~0.47
//         w70p1  prospective: main (0.30,-0.26,-0.22) r0.555,
//                            small (-0.60,0.44,0.28) r0.19, gap ~0.50
//   w70_probe texture <ply> <glb-out> <json-out>
//       Downstream production seam on a PUBLISHED PLY (the step the W65-68
//       probes did not take through the application layer): arcmesh::readPly,
//       auditMesh, then production buildAtlasCompact + validateAtlas,
//       bakeTexture from explicit SYNTHETIC TEST CAMERAS only (12 bake views,
//       camera 13 held out), evaluateTexture, and then the ACTUAL
//       application export arcmesh::app::surface::exportGlbChecked
//       (src/app/surface_export.cpp, the CPU-only production module
//       linked into this target -- see CMakeLists.txt) with policy
//       "preserve". No part of that function's
//       body is copied or reimplemented here. The written GLB is read back
//       through production validateGlb/readGlbGeometry and checked exactly:
//       the (position, UV) multiset must equal the layout's, and every GLB
//       triangle's ordered position triple must equal the corresponding
//       oriented-mesh triangle's (the orientation comes back inside the
//       ExportResult; nothing is recomputed). Source images are rendered
//       from the mesh itself through the CPU rasteriser and coloured by an
//       ORIGINAL world-space RGB pattern (patternRGB below, id
//       w70-smooth-sin-checker-v1). No photograph, COLMAP model, reference
//       image, calibration or reconstruction is involved.
//   w70_probe controls <out-dir> <json-out>
//       Targeted synthetic controls for the chartTriangles winding remap
//       inside the actual exportGlbChecked: an OPEN planar sheet (boundary
//       edges by construction) whose raw mesh carries deliberately flipped
//       faces (every 4th starting at 1). The sheet is charted with the
//       production atlas, given a deterministic UV-space texture, and
//       exported through the actual exportGlbChecked("preserve"). Also
//       attempts invalid export policies ("bogus-policy", "") which must
//       be refused cleanly (std::invalid_argument, no file written). Dumps
//       the raw mesh and atlas layout as JSON so the independent Python
//       oracle (tools/w70_controls_check.py) can verify position->UV
//       correspondence, winding repair, boundary preservation and texture
//       on flipped faces without sharing code with the exporter. The raw
//       mesh hash is recorded before and after every export call.
//   w70_probe validate <glb> <json-out>
//       Read-only native acceptance of an existing GLB: production
//       validateGlb + readGlbGeometry counts. Writes only the JSON record.
#include "surface_export.h"

#include "geometry/analytic_field.h"
#include "geometry/atlas.h"
#include "geometry/bake.h"
#include "geometry/camera.h"
#include "geometry/fusion.h"
#include "geometry/glb.h"
#include "geometry/marching_cubes.h"
#include "geometry/mesh_audit.h"
#include "geometry/mesh_orient.h"
#include "geometry/metrics.h"
#include "geometry/ply.h"
#include "geometry/raster.h"
#include "geometry/texture.h"
#include "image/encode.h"
#include "image/linear_image.h"
#include "image/pyramid.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <locale>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

namespace {

#if defined(W70_IS_CANDIDATE) && W70_IS_CANDIDATE
constexpr const char* kVariant = "candidate";
#else
constexpr const char* kVariant = "baseline";
#endif

constexpr const char* kPatternId = "w70-smooth-sin-checker-v1";
// Fixed pipeline constants (predeclared; see Docs/07_validation/w70_*).
constexpr std::uint32_t kRigViews = 13; // 12 bake + 1 held out (id 13)
constexpr std::uint32_t kViewSize = 512;
constexpr std::uint32_t kAtlasSize = 1024;
constexpr std::uint32_t kGutter = 4;
constexpr double kPi = 3.14159265358979323846;

// Original synthetic RGB pattern, linear light, a pure function of the
// world point (the W68 rig class with disjoint W70 constants). The
// independent strict parser in tools/w70_glb_strict.py replicates these
// constants exactly.
std::array<double, 3> patternRGB(const arcmesh::Vec3& p)
{
    const double x = p.x, y = p.y, z = p.z;
    double r = 0.50 + 0.30 * std::sin(2.0 * kPi * (2.3 * x - 0.6 * y - 1.1 * z) + 1.1) *
                          std::cos(2.0 * kPi * (1.1 * x - 1.4 * y + 1.5 * z));
    double g = 0.52 + 0.30 * std::sin(2.0 * kPi * (-1.7 * x + 1.3 * y + 0.6 * z) + 0.7) *
                          std::cos(2.0 * kPi * (2.1 * x + 0.4 * y - 0.5 * z));
    double b = 0.48 + 0.30 * std::sin(2.0 * kPi * (0.8 * x - 1.8 * y - 1.0 * z) + 2.6) *
                          std::cos(2.0 * kPi * (-1.2 * x - 0.9 * y + 1.3 * z));
    // Per-channel checker terms (amplitude 0.12), 7 cells per unit: the
    // same amplitude/scale regime the frozen W67/W68 qualifications used
    // (sharpness gate 0.80), with disjoint W70 frequencies/phases/bases
    // and a rotated axis pairing.
    const auto parity = [](double a, double bcoord) {
        const long long s = static_cast<long long>(std::floor(a)) +
                            static_cast<long long>(std::floor(bcoord));
        return ((s % 2) + 2) % 2 == 0 ? 0.12 : -0.12;
    };
    r += parity(x * 7.0, z * 7.0);
    g += parity(y * 7.0, x * 7.0);
    b += parity(z * 7.0, y * 7.0);
    const auto clamp01 = [](double v) { return std::min(0.97, std::max(0.03, v)); };
    return {clamp01(r), clamp01(g), clamp01(b)};
}

// Deterministic UV-space texture for the controls sheet (linear light).
// The independent oracle in tools/w70_controls_check.py replicates this
// exact function of the UV centroid.
std::array<double, 3> controlPatternUV(double u, double v)
{
    return {0.12 + 0.76 * u, 0.10 + 0.72 * v, 0.85 - 0.55 * u * v};
}

struct SynthSpec {
    arcmesh::Vec3 windowCentre;
    int n;
    double voxel;
    arcmesh::Vec3 mainCentre;
    double mainRadius;
    arcmesh::Vec3 smallCentre;
    double smallRadius;
};

bool synthSpec(const std::string& name, SynthSpec& out)
{
    if (name == "w70d1") {
        out = {{-0.04, 0.06, 0.01}, 164, 0.0165, {-0.30, 0.28, 0.20}, 0.59, {0.62, -0.40, -0.32}, 0.20};
        return true;
    }
    if (name == "w70p1") {
        out = {{0.04, -0.03, 0.05}, 162, 0.0158, {0.30, -0.26, -0.22}, 0.555, {-0.60, 0.44, 0.28}, 0.19};
        return true;
    }
    return false;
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

// Hash of a mesh's stored positions (as float32, the GLB precision) and
// triangle indices: proves the raw mesh artifact passed to the actual
// export is byte-identical before and after the call.
std::string meshHash(const arcmesh::Mesh& mesh)
{
    std::vector<std::uint8_t> bytes;
    bytes.reserve(mesh.vertices.size() * 12 + mesh.triangles.size() * 12);
    for (const auto& v : mesh.vertices) {
        appendPod<float>(bytes, static_cast<float>(v.position.x));
        appendPod<float>(bytes, static_cast<float>(v.position.y));
        appendPod<float>(bytes, static_cast<float>(v.position.z));
    }
    for (const auto& t : mesh.triangles) {
        for (const std::uint32_t corner : t) {
            appendPod<std::uint32_t>(bytes, corner);
        }
    }
    return hex64(fnv1a(bytes.data(), bytes.size()));
}

arcmesh::FusionResult synthField(const SynthSpec& spec)
{
    arcmesh::SampleOptions so;
    so.voxelSize = spec.voxel;
    so.mode = arcmesh::SamplingMode::observed;
    const arcmesh::FieldFunction mainF = arcmesh::sphereField(spec.mainCentre, spec.mainRadius);
    const arcmesh::FieldFunction smallF = arcmesh::sphereField(spec.smallCentre, spec.smallRadius);
    arcmesh::FieldFunction fn = [mainF, smallF](double x, double y, double z) {
        return std::min(mainF(x, y, z), smallF(x, y, z));
    };
    const double band = 5.0 * spec.voxel;
    arcmesh::MaskFunction known = [fn, band](double x, double y, double z) {
        return std::fabs(fn(x, y, z)) <= band;
    };
    arcmesh::FusionResult field = arcmesh::sampleField(
        fn, arcmesh::centeredWindow(spec.windowCentre, static_cast<std::uint32_t>(spec.n), spec.voxel),
        so, known);
    for (auto& block : field.blocks)
        for (auto& voxel : block.voxels)
            if (voxel.weight > 0.0f) voxel.weight *= 2.0f; // frozen minWeight 1.1 applies
    return field;
}

int runGenfield(const std::string& name, const std::string& outPath)
{
    SynthSpec spec{};
    if (!synthSpec(name, spec)) {
        std::cerr << "genfield: unknown spec '" << name << "'\n";
        return 2;
    }
    arcmesh::FusionResult field = synthField(spec);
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
    appendPod<std::uint64_t>(bytes, fnv1a(bytes.data() + payloadBegin, bytes.size() - payloadBegin));
    HANDLE h = ::CreateFileW(std::wstring(outPath.begin(), outPath.end()).c_str(), GENERIC_WRITE, 0,
                             nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        std::cerr << "genfield: cannot create-new " << outPath << " gle=" << ::GetLastError() << "\n";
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
    std::cout << "GENFIELDW70 name=" << name << " size=" << bytes.size()
              << " blocks=" << field.blocks.size() << " voxel=" << field.voxelSize << "\n";
    return 0;
}

// ---- JSON writing -----------------------------------------------------------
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
        return "0"; // unreachable for gated quantities; structural checks fail first
    }
    std::ostringstream text;
    text.imbue(std::locale::classic());
    text << std::setprecision(9) << value;
    return text.str();
}

// Float32-exact decimal for the independent Python oracle: 9 significant
// digits round-trip a float32 when parsed and re-packed as float32.
std::string jsonFloat32(float value)
{
    std::ostringstream text;
    text.imbue(std::locale::classic());
    text << std::setprecision(9) << value;
    return text.str();
}

// ---- texture seam -----------------------------------------------------------
struct PreparedView {
    arcmesh::Camera camera;
    arcmesh::Pyramid pyramid;
    std::vector<arcmesh::SweepPixel> depthMap;
};

// One explicit synthetic test view of the frozen mesh, coloured by
// patternRGB at the world point each covered pixel observes. The depth map
// is the mesh rendered from this camera, exactly what View::finalise
// stores for the bake's occlusion test.
void makePatternView(const arcmesh::Mesh& mesh, const arcmesh::Camera& camera, bool heldOut,
                     PreparedView& outView, arcmesh::LinearImage& outImage)
{
    const arcmesh::RenderedView depthRender = arcmesh::renderUntextured(mesh, camera);
    outImage.width = camera.width;
    outImage.height = camera.height;
    outImage.rgba.assign(outImage.pixelCount() * 4, 0.0f);
    if (!heldOut) {
        for (std::size_t pixel = 0; pixel < outImage.pixelCount(); ++pixel) {
            outImage.rgba[pixel * 4 + 3] = 1.0f;
        }
    }
    outView.camera = camera;
    outView.depthMap.assign(depthRender.depth.size(), {});
    for (std::uint32_t y = 0; y < camera.height; ++y) {
        for (std::uint32_t x = 0; x < camera.width; ++x) {
            const std::size_t index = static_cast<std::size_t>(y) * camera.width + x;
            outView.depthMap[index].valid = depthRender.coverage[index] != 0;
            outView.depthMap[index].depth = depthRender.depth[index];
            outView.depthMap[index].inverseDepth =
                depthRender.depth[index] > 0.0 ? 1.0 / depthRender.depth[index] : 0.0;
            if (depthRender.coverage[index] == 0) {
                continue;
            }
            const arcmesh::UnprojectedPoint point = arcmesh::unproject(
                camera, static_cast<double>(x) + 0.5, static_cast<double>(y) + 0.5,
                depthRender.depth[index]);
            if (!point.valid) {
                continue;
            }
            const std::array<double, 3> rgb = patternRGB(point.world);
            float* pixel = outImage.rgba.data() + index * 4;
            pixel[0] = static_cast<float>(rgb[0]);
            pixel[1] = static_cast<float>(rgb[1]);
            pixel[2] = static_cast<float>(rgb[2]);
            pixel[3] = 1.0f;
        }
    }
    if (!heldOut) {
        outView.pyramid = arcmesh::buildPyramid(outImage, 32);
    }
}

// Median focal/depth over the views' depth maps: the derived texel density
// of surface_stage.cpp derivedTexelsPerUnit, mirrored on the depth maps
// this probe rendered (same stride, same median interpolation).
double derivedTexelsPerUnit(const std::vector<PreparedView>& views, std::size_t& sampleCount)
{
    std::vector<double> densities;
    for (const PreparedView& view : views) {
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

double secondsSince(const std::chrono::steady_clock::time_point& start)
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

// Exact float32 bit keys for multiset comparisons (no epsilon anywhere).
std::uint32_t floatBits(float value)
{
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

using PosUvKey = std::array<std::uint32_t, 5>;   // px py pz u v (bits)
using PosTriKey = std::array<std::uint32_t, 9>;  // 3 ordered positions (bits)

PosUvKey posUvKey(const arcmesh::Mesh& mesh, const arcmesh::AtlasVertex& av)
{
    const auto& src = mesh.vertices[av.sourceVertex];
    return {floatBits(static_cast<float>(src.position.x)),
            floatBits(static_cast<float>(src.position.y)),
            floatBits(static_cast<float>(src.position.z)),
            floatBits(av.uv.u), floatBits(av.uv.v)};
}

template <class F>
PosTriKey posTriKey(const arcmesh::Mesh& mesh, const std::array<std::uint32_t, 3>& tri, F at)
{
    PosTriKey key{};
    for (std::size_t corner = 0; corner < 3; ++corner) {
        const auto& p = mesh.vertices[at(tri[corner])].position;
        key[corner * 3 + 0] = floatBits(static_cast<float>(p.x));
        key[corner * 3 + 1] = floatBits(static_cast<float>(p.y));
        key[corner * 3 + 2] = floatBits(static_cast<float>(p.z));
    }
    return key;
}

int runTexture(const std::string& plyPath, const std::string& glbPath, const std::string& jsonPath)
{
    using Clock = std::chrono::steady_clock;
    double secRead = 0, secViews = 0, secAtlas = 0, secBake = 0, secEval = 0, secExport = 0, secRound = 0;
    const auto totalStart = Clock::now();

    auto t0 = Clock::now();
    const arcmesh::PlyReadResult read = arcmesh::readPly(plyPath);
    const arcmesh::Mesh& mesh = read.mesh;
    const arcmesh::MeshAudit audit = arcmesh::auditMesh(mesh);
    const std::string rawHashBefore = meshHash(mesh);
    secRead = secondsSince(t0);

    // Explicit synthetic test cameras only (production rig): 12 bake views
    // plus camera 13, which is held out of the bake.
    t0 = Clock::now();
    arcmesh::SyntheticRigOptions rig;
    rig.viewCount = kRigViews;
    rig.width = kViewSize;
    rig.height = kViewSize;
    const std::vector<arcmesh::Camera> cameras = arcmesh::syntheticCameras(mesh, rig);
    if (cameras.size() != kRigViews) {
        throw std::runtime_error("synthetic rig did not produce the expected camera count");
    }
    std::vector<PreparedView> bakeViews;
    bakeViews.reserve(kRigViews - 1);
    for (std::size_t i = 0; i + 1 < cameras.size(); ++i) {
        PreparedView view;
        arcmesh::LinearImage image;
        makePatternView(mesh, cameras[i], false, view, image);
        bakeViews.push_back(std::move(view));
    }
    PreparedView heldView;
    arcmesh::LinearImage heldImage;
    makePatternView(mesh, cameras.back(), true, heldView, heldImage);
    secViews = secondsSince(t0);

    std::size_t densitySamples = 0;
    const double derived = derivedTexelsPerUnit(bakeViews, densitySamples);
    const double wanted = std::min(100000.0, std::max(1.0, derived));

    t0 = Clock::now();
    arcmesh::AtlasOptions atlasOptions;
    atlasOptions.targetAtlasSize = kAtlasSize;
    atlasOptions.gutter = kGutter;
    atlasOptions.texelsPerUnit = wanted;
    const arcmesh::AtlasLayout layout = arcmesh::buildAtlasCompact(mesh, atlasOptions);
    std::string atlasError;
    const bool atlasValid = arcmesh::validateAtlas(layout, &atlasError);
    secAtlas = secondsSince(t0);

    std::vector<arcmesh::BakeSourceView> sources;
    sources.reserve(bakeViews.size());
    for (const PreparedView& view : bakeViews) {
        arcmesh::BakeSourceView source;
        source.camera = view.camera;
        source.pyramid = &view.pyramid;
        source.depthMap = view.depthMap.empty() ? nullptr : view.depthMap.data();
        source.exposureScale = 1.0;
        sources.push_back(source);
    }

    t0 = Clock::now();
    arcmesh::BakeOptions bakeOptions;
    bakeOptions.gutterDilation = kGutter;
    arcmesh::BakeStats bakeStats;
    const arcmesh::Texture texture =
        arcmesh::bakeTexture(mesh, layout, sources.data(), sources.size(), bakeOptions, &bakeStats);
    secBake = secondsSince(t0);

    t0 = Clock::now();
    arcmesh::HeldOutView heldOut;
    heldOut.camera = cameras.back();
    heldOut.image = &heldImage;
    const arcmesh::TextureMetrics metrics = arcmesh::evaluateTexture(
        mesh, layout, texture, sources.data(), sources.size(), &heldOut, 1);
    const arcmesh::RenderedView rendered =
        arcmesh::renderTextured(mesh, layout, texture, cameras.back());
    std::size_t renderCovered = 0, renderHoles = 0;
    for (std::size_t pixel = 0; pixel < rendered.coverage.size(); ++pixel) {
        if (rendered.coverage[pixel] == 0) {
            continue;
        }
        ++renderCovered;
        const bool isHole = rendered.rgb[pixel * 3 + 0] == 1.0f &&
                            rendered.rgb[pixel * 3 + 1] == 0.0f &&
                            rendered.rgb[pixel * 3 + 2] == 1.0f;
        if (isHole) {
            ++renderHoles;
        }
    }
    secEval = secondsSince(t0);

    // ACTUAL application export: arcmesh::app::surface::exportGlbChecked
    // from the production CPU-only module src/app/surface_export.cpp,
    // linked into this target (w70_surface_export). Preserve policy: oriented copy inside
    // the call, chartTriangles winding remap inside the call, writeGlb
    // inside the call. This probe neither copies nor reimplements any of
    // it; it only supplies the request and inspects the returned result.
    t0 = Clock::now();
    arcmesh::app::surface::GlbRequest glbRequest;
    glbRequest.output = glbPath;
    glbRequest.metricScale = false;
    glbRequest.exportPolicy = "preserve";
    for (std::size_t i = 0; i + 1 < cameras.size(); ++i) {
        glbRequest.textureSourceIds.push_back(cameras[i].id);
    }
    const arcmesh::app::surface::ExportResult exportResult =
        arcmesh::app::surface::exportGlbChecked(mesh, layout, texture, glbRequest);
    const arcmesh::GlbReport& glbReport = exportResult.report;
    const arcmesh::OrientationResult& oriented = exportResult.orientation;
    const std::string rawHashAfter = meshHash(mesh);
    secExport = secondsSince(t0);

    // Native round trip: production validator + reader, exact multiset
    // comparison against the layout and the ExportResult's oriented mesh.
    t0 = Clock::now();
    const arcmesh::GlbValidation validation = arcmesh::validateGlb(glbPath);
    const arcmesh::GlbGeometry geo = arcmesh::readGlbGeometry(glbPath);
    std::size_t posUvMismatch = 0, triMismatch = 0;
    if (geo.positions.size() == layout.vertices.size() &&
        geo.uvs.size() == layout.vertices.size() &&
        geo.indices.size() == 3 * layout.triangles.size() &&
        oriented.mesh.triangles.size() == mesh.triangles.size()) {
        std::map<PosUvKey, long long> expectedPosUv, actualPosUv;
        for (const auto& av : layout.vertices) {
            ++expectedPosUv[posUvKey(mesh, av)];
        }
        for (std::size_t i = 0; i < geo.positions.size(); ++i) {
            ++actualPosUv[PosUvKey{floatBits(geo.positions[i].x), floatBits(geo.positions[i].y),
                                   floatBits(geo.positions[i].z), floatBits(geo.uvs[i].u),
                                   floatBits(geo.uvs[i].v)}];
        }
        PosUvKey last{};
        bool haveLast = false;
        const auto scanMap = [&](const std::map<PosUvKey, long long>& a,
                                 const std::map<PosUvKey, long long>& b) {
            std::size_t mismatches = 0;
            for (const auto& entry : a) {
                const auto it = b.find(entry.first);
                const long long other = it == b.end() ? 0 : it->second;
                if (other != entry.second) {
                    mismatches += static_cast<std::size_t>(std::llabs(entry.second - other));
                    if (!haveLast) { last = entry.first; haveLast = true; }
                }
            }
            return mismatches;
        };
        posUvMismatch = scanMap(expectedPosUv, actualPosUv);
        if (posUvMismatch == 0) {
            posUvMismatch = scanMap(actualPosUv, expectedPosUv);
        }
        (void)last;
        // Ordered position triples: GLB triangles must be exactly the
        // ExportResult oriented mesh's triangles, as position sequences.
        std::map<PosTriKey, long long> expectedTri, actualTri;
        for (const auto& tri : oriented.mesh.triangles) {
            ++expectedTri[posTriKey(oriented.mesh, tri,
                                     [](std::uint32_t c) { return c; })];
        }
        for (std::size_t t = 0; t + 2 < geo.indices.size(); t += 3) {
            PosTriKey key{};
            for (std::size_t corner = 0; corner < 3; ++corner) {
                const auto& p = geo.positions[geo.indices[t + corner]];
                key[corner * 3 + 0] = floatBits(p.x);
                key[corner * 3 + 1] = floatBits(p.y);
                key[corner * 3 + 2] = floatBits(p.z);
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
                    mismatches += static_cast<std::size_t>(std::llabs(entry.second - other));
                }
            }
            return mismatches;
        };
        triMismatch = scanTri(expectedTri, actualTri);
        if (triMismatch == 0) {
            triMismatch = scanTri(actualTri, expectedTri);
        }
    } else {
        posUvMismatch = 1 + layout.vertices.size();
        triMismatch = 1 + layout.triangles.size();
    }
    std::uint32_t pngW = 0, pngH = 0;
    std::size_t pngNonblack = 0;
    if (!geo.png.empty()) {
        const arcmesh::LinearImage decoded = arcmesh::decodePngBytes(geo.png);
        pngW = decoded.width;
        pngH = decoded.height;
        for (std::size_t pixel = 0; pixel < decoded.pixelCount(); ++pixel) {
            const float* px = decoded.pixel(static_cast<std::uint32_t>(pixel % decoded.width),
                                            static_cast<std::uint32_t>(pixel / decoded.width));
            if (px[0] > 0.0f || px[1] > 0.0f || px[2] > 0.0f) {
                ++pngNonblack;
            }
        }
    }
    secRound = secondsSince(t0);
    const double secTotal = secondsSince(totalStart);

    std::size_t texValid = 0, texGutter = 0, texHole = 0;
    for (std::size_t i = 0; i < texture.texelCount(); ++i) {
        if (texture.valid[i] != 0) {
            ++texValid;
        } else if (texture.gutter[i] != 0) {
            ++texGutter;
        } else {
            ++texHole;
        }
    }

    std::size_t flippedMaskCount = 0;
    for (const std::uint8_t flag : oriented.flippedFaceMask) {
        if (flag != 0) {
            ++flippedMaskCount;
        }
    }
    const bool rawUnmodified = rawHashBefore == rawHashAfter;
    const bool structuralOk = atlasValid && exportResult.ok && exportResult.refusal.empty() &&
                              exportResult.policy == "preserve" && validation.ok &&
                              posUvMismatch == 0 && triMismatch == 0 && rawUnmodified &&
                              geo.positions.size() == layout.vertices.size() &&
                              geo.indices.size() == 3 * layout.triangles.size() &&
                              pngW == texture.width && pngH == texture.height &&
                              validation.nonFiniteValues == 0 && validation.uvOutOfRange == 0 &&
                              !validation.hasFillPrimitive && glbReport.inferredFaces == 0;

    std::ostringstream j;
    j << "{\"schema\":\"w70-texture-v1\",\"variant\":\"" << kVariant << "\","
      << "\"sizeofMeshStats\":" << sizeof(arcmesh::MeshStats) << ","
      << "\"sizeofMarchingCubesOptions\":" << sizeof(arcmesh::MarchingCubesOptions) << ","
      << "\"patternId\":\"" << kPatternId << "\","
      << "\"plyPath\":\"" << jsonEscape(plyPath) << "\","
      << "\"glbPath\":\"" << jsonEscape(glbPath) << "\","
      << "\"actualExportFunction\":\"arcmesh::app::surface::exportGlbChecked\","
      << "\"rawMesh\":{\"hashBefore\":\"" << rawHashBefore << "\",\"hashAfter\":\"" << rawHashAfter
      << "\",\"unmodified\":" << (rawUnmodified ? "true" : "false") << "},"
      << "\"mesh\":{\"vertices\":" << mesh.vertices.size()
      << ",\"triangles\":" << mesh.triangles.size()
      << ",\"readerBoundaryEdges\":" << read.boundaryEdges
      << ",\"readerMisorientedEdges\":" << read.misorientedEdges
      << ",\"readerNonManifoldEdges\":" << read.nonManifoldEdges
      << ",\"audit\":{\"boundaryEdges\":" << audit.boundaryEdges
      << ",\"misorientedEdges\":" << audit.misorientedEdges
      << ",\"nonManifoldEdges\":" << audit.nonManifoldEdges
      << ",\"components\":" << audit.components
      << ",\"largestComponentFaces\":" << audit.largestComponentFaces
      << ",\"largestComponentFaceFraction\":" << jsonNumber(audit.largestComponentFaceFraction)
      << ",\"componentsLe8Faces\":" << audit.componentsLe8Faces
      << ",\"eulerCharacteristic\":" << audit.eulerCharacteristic
      << ",\"signedVolume\":" << jsonNumber(audit.signedVolume) << "}},"
      << "\"cameras\":{\"bakeIds\":[";
    for (std::size_t i = 0; i + 1 < cameras.size(); ++i) {
        j << (i == 0 ? "" : ",") << cameras[i].id;
    }
    j << "],\"heldOutId\":" << cameras.back().id << ",\"viewCount\":" << cameras.size()
      << ",\"width\":" << cameras.front().width << ",\"height\":" << cameras.front().height << "},"
      << "\"atlas\":{\"valid\":" << (atlasValid ? "true" : "false")
      << ",\"error\":\"" << jsonEscape(atlasError) << "\""
      << ",\"width\":" << layout.width << ",\"height\":" << layout.height
      << ",\"requestedAtlasSize\":" << layout.requestedAtlasSize
      << ",\"charts\":" << layout.charts.size()
      << ",\"vertices\":" << layout.vertices.size()
      << ",\"triangles\":" << layout.triangles.size()
      << ",\"duplicateVertices\":" << layout.duplicateVertices
      << ",\"gutter\":" << layout.gutter
      << ",\"coverage\":" << jsonNumber(layout.coverage)
      << ",\"texelsPerUnit\":" << jsonNumber(layout.texelsPerUnit)
      << ",\"derivedTexelsPerUnit\":" << jsonNumber(derived)
      << ",\"densitySamples\":" << densitySamples
      << ",\"maxDistortion\":" << jsonNumber(layout.maxDistortion)
      << ",\"meanDistortion\":" << jsonNumber(layout.meanDistortion)
      << ",\"flippedTriangles\":" << layout.flippedTriangles
      << ",\"charting\":{\"seamEdges\":" << layout.charting.seamEdges
      << ",\"seamVertices\":" << layout.charting.seamVertices
      << ",\"subTexelTriangles\":" << layout.charting.subTexelTriangles
      << ",\"degenerateTriangles\":" << layout.charting.degenerateTriangles
      << ",\"nonManifoldEdges\":" << layout.charting.nonManifoldEdges << "}},"
      << "\"bake\":{\"texels\":" << bakeStats.texels
      << ",\"validTexels\":" << bakeStats.validTexels
      << ",\"gutterTexels\":" << bakeStats.gutterTexels
      << ",\"noViewTexels\":" << bakeStats.noViewTexels
      << ",\"rejectedFrustum\":" << bakeStats.rejectedFrustum
      << ",\"rejectedBackface\":" << bakeStats.rejectedBackface
      << ",\"rejectedOccluded\":" << bakeStats.rejectedOccluded
      << ",\"rejectedDisagreement\":" << bakeStats.rejectedDisagreement
      << ",\"textureValidCount\":" << texValid
      << ",\"textureGutterCount\":" << texGutter
      << ",\"textureHoleCount\":" << texHole
      << ",\"meanSampleCount\":" << jsonNumber(bakeStats.meanSampleCount)
      << ",\"meanTexelFootprint\":" << jsonNumber(bakeStats.meanTexelFootprint)
      << ",\"seamColourError\":" << jsonNumber(bakeStats.seamColourError)
      << ",\"seamColourErrorBefore\":" << jsonNumber(bakeStats.seamColourErrorBefore) << "},"
      << "\"metrics\":{\"coverage\":" << jsonNumber(metrics.coverage)
      << ",\"coverageFractionOfTexelsInsideTriangles\":"
      << jsonNumber(metrics.coverageFractionOfTexelsInsideTriangles)
      << ",\"rectFillFraction\":" << jsonNumber(metrics.rectFillFraction)
      << ",\"observedTexels\":" << metrics.observedTexels
      << ",\"triangleTexels\":" << metrics.triangleTexels
      << ",\"rectangleTexels\":" << metrics.rectangleTexels
      << ",\"meanSampleCount\":" << jsonNumber(metrics.meanSampleCount)
      << ",\"meanTexelFootprint\":" << jsonNumber(metrics.meanTexelFootprint)
      << ",\"chartDistortionMax\":" << jsonNumber(metrics.chartDistortionMax)
      << ",\"chartDistortionMean\":" << jsonNumber(metrics.chartDistortionMean)
      << ",\"chartDistortionExcludedTriangles\":" << metrics.distortionExcludedTriangles
      << ",\"seamSamples\":" << metrics.seamSamples
      << ",\"seamErrorMean\":" << jsonNumber(metrics.seamErrorMean)
      << ",\"seamErrorP95\":" << jsonNumber(metrics.seamErrorP95)
      << ",\"seamErrorMax\":" << jsonNumber(metrics.seamErrorMax)
      << ",\"leakedTexels\":" << metrics.leakedTexels
      << ",\"leakedTexelsFromOcclusion\":" << metrics.leakedTexelsFromOcclusion
      << ",\"leakageFraction\":" << jsonNumber(metrics.leakageFraction)
      << ",\"sharpnessRatio\":" << jsonNumber(metrics.sharpnessRatio)
      << ",\"sharpnessPairs\":" << metrics.sharpnessPairs << "},"
      << "\"heldOut\":{\"view\":" << cameras.back().id
      << ",\"pixels\":" << metrics.heldOutPixels
      << ",\"psnr\":" << jsonNumber(metrics.heldOutPsnr)
      << ",\"ssim\":" << jsonNumber(metrics.heldOutSsim)
      << ",\"meanAbsError\":" << jsonNumber(metrics.heldOutMeanAbsError)
      << ",\"space\":\"sRGB-encoded luminance\"},"
      << "\"renderCheck\":{\"view\":" << cameras.back().id
      << ",\"coveredPixels\":" << renderCovered << ",\"holePixels\":" << renderHoles << "},"
      << "\"export\":{\"ok\":" << (exportResult.ok ? "true" : "false")
      << ",\"refusal\":\"" << jsonEscape(exportResult.refusal) << "\""
      << ",\"policy\":\"" << jsonEscape(exportResult.policy) << "\""
      << ",\"orientation\":{\"flippedFaces\":" << oriented.flippedFaces
      << ",\"flippedMaskCount\":" << flippedMaskCount
      << ",\"misorientedEdgesBefore\":" << oriented.misorientedEdgesBefore
      << ",\"misorientedEdgesAfter\":" << oriented.misorientedEdgesAfter
      << ",\"nonManifoldEdges\":" << oriented.nonManifoldEdges
      << ",\"components\":" << oriented.components << "}"
      << ",\"fill\":{\"ok\":" << (exportResult.fill.ok ? "true" : "false")
      << ",\"inferredFaces\":" << exportResult.fill.inferredFaces
      << ",\"refusal\":\"" << jsonEscape(exportResult.fill.refusal) << "\"}},"
      << "\"glb\":{\"bytes\":" << glbReport.bytes
      << ",\"vertices\":" << glbReport.vertices
      << ",\"triangles\":" << glbReport.triangles
      << ",\"textureWidth\":" << glbReport.textureWidth
      << ",\"textureHeight\":" << glbReport.textureHeight
      << ",\"pngBytes\":" << glbReport.pngBytes
      << ",\"indicesUint16\":" << (glbReport.indicesUint16 ? "true" : "false")
      << ",\"inferredFaces\":" << glbReport.inferredFaces << ",\"warnings\":[";
    for (std::size_t i = 0; i < glbReport.warnings.size(); ++i) {
        j << (i == 0 ? "" : ",") << "\"" << jsonEscape(glbReport.warnings[i]) << "\"";
    }
    j << "]},"
      << "\"validation\":{\"ok\":" << (validation.ok ? "true" : "false")
      << ",\"vertices\":" << validation.vertices
      << ",\"triangles\":" << validation.triangles
      << ",\"textureWidth\":" << validation.textureWidth
      << ",\"textureHeight\":" << validation.textureHeight
      << ",\"nonFiniteValues\":" << validation.nonFiniteValues
      << ",\"uvOutOfRange\":" << validation.uvOutOfRange
      << ",\"maxNormalError\":" << jsonNumber(validation.maxNormalError)
      << ",\"hasFillPrimitive\":" << (validation.hasFillPrimitive ? "true" : "false")
      << ",\"errors\":[";
    for (std::size_t i = 0; i < validation.errors.size(); ++i) {
        j << (i == 0 ? "" : ",") << "\"" << jsonEscape(validation.errors[i]) << "\"";
    }
    j << "]},"
      << "\"roundtrip\":{\"positionUvMultisetMismatches\":" << posUvMismatch
      << ",\"triangleVsOrientedMismatches\":" << triMismatch
      << ",\"positions\":" << geo.positions.size()
      << ",\"normals\":" << geo.normals.size()
      << ",\"uvs\":" << geo.uvs.size()
      << ",\"indices\":" << geo.indices.size()
      << ",\"pngBytes\":" << geo.png.size()
      << ",\"pngWidth\":" << pngW << ",\"pngHeight\":" << pngH
      << ",\"pngNonblackTexels\":" << pngNonblack
      << ",\"pngTexels\":" << static_cast<std::size_t>(pngW) * pngH << "},"
      << "\"structuralOk\":" << (structuralOk ? "true" : "false") << ","
      << "\"seconds\":{\"readPly\":" << jsonNumber(secRead)
      << ",\"views\":" << jsonNumber(secViews)
      << ",\"atlas\":" << jsonNumber(secAtlas)
      << ",\"bake\":" << jsonNumber(secBake)
      << ",\"evaluate\":" << jsonNumber(secEval)
      << ",\"exportGlbChecked\":" << jsonNumber(secExport)
      << ",\"roundtrip\":" << jsonNumber(secRound)
      << ",\"total\":" << jsonNumber(secTotal) << "}}\n";

    std::ofstream out(jsonPath, std::ios::binary | std::ios::trunc);
    if (!out) {
        std::cerr << "texture: cannot write json " << jsonPath << "\n";
        return 3;
    }
    out << j.str();
    out.close();
    if (!out) {
        std::cerr << "texture: short write on json " << jsonPath << "\n";
        return 3;
    }
    std::cout << "TEXTUREW70 variant=" << kVariant
              << " mesh=" << mesh.vertices.size() << "x" << mesh.triangles.size()
              << " atlas=" << layout.width << "x" << layout.height << " charts=" << layout.charts.size()
              << " dup=" << layout.duplicateVertices
              << " glbBytes=" << glbReport.bytes << " glbVerts=" << glbReport.vertices
              << " exportOk=" << (exportResult.ok ? 1 : 0)
              << " structuralOk=" << (structuralOk ? 1 : 0) << "\n";
    return structuralOk ? 0 : 1;
}

// ---- controls seam ----------------------------------------------------------

// The synthetic open sheet: a 7x6 vertex grid on the plane
// z = 0.12x - 0.07y (normal (-0.12, 0.07, 1) normalised), triangulated
// consistently, then every face with index % 4 == 1 has its winding
// deliberately flipped in the RAW mesh (stored normals stay the plane
// normal). Boundary edges are therefore present by construction, and the
// orientation pass inside the actual export must repair exactly the
// flipped minority (component sign chosen by agreement with the stored
// normals, as mesh_orient.cpp documents).
arcmesh::Mesh makeControlSheet(std::vector<std::uint32_t>& flippedRawFaces)
{
    constexpr std::uint32_t kNx = 7;
    constexpr std::uint32_t kNy = 6;
    arcmesh::Mesh mesh;
    const double invLen = 1.0 / std::sqrt(0.12 * 0.12 + 0.07 * 0.07 + 1.0);
    const arcmesh::Vec3 normal{-0.12 * invLen, 0.07 * invLen, 1.0 * invLen};
    for (std::uint32_t iy = 0; iy < kNy; ++iy) {
        for (std::uint32_t ix = 0; ix < kNx; ++ix) {
            const double x = -1.02 + 0.34 * static_cast<double>(ix);
            const double y = -0.725 + 0.29 * static_cast<double>(iy);
            arcmesh::MeshVertex vertex;
            vertex.position = {x, y, 0.12 * x - 0.07 * y};
            vertex.normal = normal;
            vertex.confidence = 1.0f;
            mesh.vertices.push_back(vertex);
        }
    }
    const auto at = [](std::uint32_t ix, std::uint32_t iy) { return iy * kNx + ix; };
    for (std::uint32_t iy = 0; iy + 1 < kNy; ++iy) {
        for (std::uint32_t ix = 0; ix + 1 < kNx; ++ix) {
            const std::uint32_t a = at(ix, iy), b = at(ix + 1, iy);
            const std::uint32_t c = at(ix + 1, iy + 1), d = at(ix, iy + 1);
            mesh.triangles.push_back({a, b, c});
            mesh.triangles.push_back({a, c, d});
        }
    }
    for (std::size_t face = 0; face < mesh.triangles.size(); ++face) {
        if (face % 4 == 1) {
            std::swap(mesh.triangles[face][1], mesh.triangles[face][2]);
            flippedRawFaces.push_back(static_cast<std::uint32_t>(face));
        }
    }
    return mesh;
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

int runControls(const std::string& outDirText, const std::string& jsonPath)
{
    const std::filesystem::path outDir(outDirText);
    std::error_code ec;
    std::filesystem::create_directories(outDir, ec);
    if (ec) {
        std::cerr << "controls: cannot create out dir " << outDirText << "\n";
        return 3;
    }
    std::vector<std::uint32_t> flippedRawFaces;
    const arcmesh::Mesh mesh = makeControlSheet(flippedRawFaces);
    const std::string rawHashBefore = meshHash(mesh);
    const arcmesh::MeshAudit audit = arcmesh::auditMesh(mesh);

    arcmesh::AtlasOptions atlasOptions;
    atlasOptions.targetAtlasSize = 512;
    atlasOptions.gutter = kGutter;
    atlasOptions.texelsPerUnit = 180.0;
    const arcmesh::AtlasLayout layout = arcmesh::buildAtlasCompact(mesh, atlasOptions);
    std::string atlasError;
    const bool atlasValid = arcmesh::validateAtlas(layout, &atlasError);

    // Deterministic UV-space texture: every texel observed, colour a pure
    // function of texel-centre UV (controlPatternUV above).
    arcmesh::Texture texture;
    texture.resize(layout.width, layout.height);
    for (std::uint32_t y = 0; y < layout.height; ++y) {
        for (std::uint32_t x = 0; x < layout.width; ++x) {
            const double u = (static_cast<double>(x) + 0.5) / static_cast<double>(layout.width);
            const double v = (static_cast<double>(y) + 0.5) / static_cast<double>(layout.height);
            const std::array<double, 3> rgb = controlPatternUV(u, v);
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

    const std::filesystem::path glbPath = outDir / "controls.glb";
    arcmesh::app::surface::GlbRequest request;
    request.output = glbPath;
    request.metricScale = false;
    request.exportPolicy = "preserve";
    request.textureSourceIds = {9001};
    const arcmesh::app::surface::ExportResult exportResult =
        arcmesh::app::surface::exportGlbChecked(mesh, layout, texture, request);
    const std::string rawHashAfterExport = meshHash(mesh);

    const arcmesh::GlbValidation validation =
        exportResult.ok ? arcmesh::validateGlb(glbPath) : arcmesh::GlbValidation{};

    // Invalid-policy refusal attempts through the same actual function.
    struct Refusal {
        std::string policy;
        bool threwInvalidArgument = false;
        std::string exceptionType;
        std::string message;
        bool fileCreated = false;
    };
    std::vector<Refusal> refusals;
    for (const std::string& policy :
         {std::string("bogus-policy"), std::string("")}) {
        std::filesystem::path badPath =
            outDir / (policy.empty() ? "controls_empty.glb" : "controls_invalid.glb");
        std::error_code removeEc;
        if (std::filesystem::exists(badPath)) {
            std::filesystem::remove(badPath, removeEc); // fresh-dir guard; evaluated dirs are new
        }
        arcmesh::app::surface::GlbRequest bad;
        bad.output = badPath;
        bad.metricScale = false;
        bad.exportPolicy = policy;
        bad.textureSourceIds = {9001};
        Refusal refusal;
        refusal.policy = policy;
        try {
            (void)arcmesh::app::surface::exportGlbChecked(mesh, layout, texture, bad);
            refusal.exceptionType = "none";
        } catch (const std::invalid_argument& error) {
            refusal.threwInvalidArgument = true;
            refusal.exceptionType = "std::invalid_argument";
            refusal.message = error.what();
        } catch (const std::exception& error) {
            refusal.exceptionType = "std::exception";
            refusal.message = error.what();
        }
        refusal.fileCreated = std::filesystem::exists(badPath);
        refusals.push_back(refusal);
    }
    const std::string rawHashAfterRefusals = meshHash(mesh);

    // Dumps for the independent oracle (float32-exact decimals).
    std::ostringstream rawJson;
    rawJson << "{\"positions\":[";
    for (std::size_t i = 0; i < mesh.vertices.size(); ++i) {
        const auto& p = mesh.vertices[i].position;
        rawJson << (i == 0 ? "" : ",") << "[" << jsonFloat32(static_cast<float>(p.x)) << ","
                << jsonFloat32(static_cast<float>(p.y)) << "," << jsonFloat32(static_cast<float>(p.z))
                << "]";
    }
    rawJson << "],\"normals\":[";
    for (std::size_t i = 0; i < mesh.vertices.size(); ++i) {
        const auto& n = mesh.vertices[i].normal;
        rawJson << (i == 0 ? "" : ",") << "[" << jsonFloat32(static_cast<float>(n.x)) << ","
                << jsonFloat32(static_cast<float>(n.y)) << "," << jsonFloat32(static_cast<float>(n.z))
                << "]";
    }
    rawJson << "],\"triangles\":[";
    for (std::size_t i = 0; i < mesh.triangles.size(); ++i) {
        rawJson << (i == 0 ? "" : ",") << "[" << mesh.triangles[i][0] << "," << mesh.triangles[i][1]
                << "," << mesh.triangles[i][2] << "]";
    }
    rawJson << "]}\n";
    const bool rawDumpOk = writeTextFile(outDir / "controls_raw.json", rawJson.str());

    std::ostringstream layoutJson;
    layoutJson << "{\"width\":" << layout.width << ",\"height\":" << layout.height
               << ",\"vertices\":[";
    for (std::size_t i = 0; i < layout.vertices.size(); ++i) {
        const auto& av = layout.vertices[i];
        layoutJson << (i == 0 ? "" : ",") << "[" << av.sourceVertex << "," << jsonFloat32(av.uv.u)
                   << "," << jsonFloat32(av.uv.v) << "]";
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
    const bool layoutDumpOk = writeTextFile(outDir / "controls_layout.json", layoutJson.str());

    std::size_t flippedMaskCount = 0;
    for (const std::uint8_t flag : exportResult.orientation.flippedFaceMask) {
        if (flag != 0) {
            ++flippedMaskCount;
        }
    }
    const bool rawUnmodified =
        rawHashBefore == rawHashAfterExport && rawHashBefore == rawHashAfterRefusals;
    bool refusalsClean = refusals.size() == 2;
    for (const Refusal& refusal : refusals) {
        refusalsClean = refusalsClean && refusal.threwInvalidArgument && !refusal.fileCreated &&
                        refusal.message.find("export policy must be preserve or watertight") !=
                            std::string::npos;
    }
    const bool structuralOk = atlasValid && atlasError.empty() && exportResult.ok &&
                              exportResult.policy == "preserve" && validation.ok &&
                              validation.errors.empty() && !validation.hasFillPrimitive &&
                              exportResult.report.inferredFaces == 0 && rawUnmodified &&
                              rawDumpOk && layoutDumpOk && refusalsClean &&
                              flippedRawFaces.size() >= 10 &&
                              exportResult.orientation.flippedFaces == flippedRawFaces.size() &&
                              flippedMaskCount == flippedRawFaces.size() &&
                              exportResult.orientation.misorientedEdgesAfter == 0 &&
                              audit.boundaryEdges > 0 && audit.misorientedEdges > 0;

    std::ostringstream j;
    j << "{\"schema\":\"w70-controls-v1\",\"variant\":\"" << kVariant << "\","
      << "\"actualExportFunction\":\"arcmesh::app::surface::exportGlbChecked\","
      << "\"glbPath\":\"" << jsonEscape(glbPath.string()) << "\","
      << "\"rawDir\":\"" << jsonEscape(outDirText) << "\","
      << "\"rawMesh\":{\"vertices\":" << mesh.vertices.size()
      << ",\"triangles\":" << mesh.triangles.size()
      << ",\"hashBefore\":\"" << rawHashBefore << "\",\"hashAfterExport\":\"" << rawHashAfterExport
      << "\",\"hashAfterRefusals\":\"" << rawHashAfterRefusals
      << "\",\"unmodified\":" << (rawUnmodified ? "true" : "false")
      << ",\"flippedRawFaceIndices\":[";
    for (std::size_t i = 0; i < flippedRawFaces.size(); ++i) {
        j << (i == 0 ? "" : ",") << flippedRawFaces[i];
    }
    j << "],\"flippedRawFaceCount\":" << flippedRawFaces.size()
      << ",\"audit\":{\"boundaryEdges\":" << audit.boundaryEdges
      << ",\"misorientedEdges\":" << audit.misorientedEdges
      << ",\"nonManifoldEdges\":" << audit.nonManifoldEdges
      << ",\"components\":" << audit.components
      << ",\"eulerCharacteristic\":" << audit.eulerCharacteristic << "}},"
      << "\"atlas\":{\"valid\":" << (atlasValid ? "true" : "false")
      << ",\"error\":\"" << jsonEscape(atlasError) << "\""
      << ",\"width\":" << layout.width << ",\"height\":" << layout.height
      << ",\"charts\":" << layout.charts.size()
      << ",\"vertices\":" << layout.vertices.size()
      << ",\"triangles\":" << layout.triangles.size()
      << ",\"duplicateVertices\":" << layout.duplicateVertices
      << ",\"flippedTriangles\":" << layout.flippedTriangles
      << ",\"maxDistortion\":" << jsonNumber(layout.maxDistortion) << "},"
      << "\"export\":{\"ok\":" << (exportResult.ok ? "true" : "false")
      << ",\"refusal\":\"" << jsonEscape(exportResult.refusal) << "\""
      << ",\"policy\":\"" << jsonEscape(exportResult.policy) << "\""
      << ",\"orientation\":{\"flippedFaces\":" << exportResult.orientation.flippedFaces
      << ",\"flippedMaskCount\":" << flippedMaskCount
      << ",\"misorientedEdgesBefore\":" << exportResult.orientation.misorientedEdgesBefore
      << ",\"misorientedEdgesAfter\":" << exportResult.orientation.misorientedEdgesAfter
      << ",\"nonManifoldEdges\":" << exportResult.orientation.nonManifoldEdges
      << ",\"components\":" << exportResult.orientation.components
      << ",\"flippedFaceMask\":[";
    for (std::size_t i = 0; i < exportResult.orientation.flippedFaceMask.size(); ++i) {
        j << (i == 0 ? "" : ",") << static_cast<unsigned>(exportResult.orientation.flippedFaceMask[i]);
    }
    j << "]},\"report\":{\"bytes\":" << exportResult.report.bytes
      << ",\"vertices\":" << exportResult.report.vertices
      << ",\"triangles\":" << exportResult.report.triangles
      << ",\"textureWidth\":" << exportResult.report.textureWidth
      << ",\"textureHeight\":" << exportResult.report.textureHeight
      << ",\"inferredFaces\":" << exportResult.report.inferredFaces << "}},"
      << "\"validation\":{\"ok\":" << (validation.ok ? "true" : "false")
      << ",\"vertices\":" << validation.vertices << ",\"triangles\":" << validation.triangles
      << ",\"hasFillPrimitive\":" << (validation.hasFillPrimitive ? "true" : "false")
      << ",\"errors\":[";
    for (std::size_t i = 0; i < validation.errors.size(); ++i) {
        j << (i == 0 ? "" : ",") << "\"" << jsonEscape(validation.errors[i]) << "\"";
    }
    j << "]},\"invalidPolicyAttempts\":[";
    for (std::size_t i = 0; i < refusals.size(); ++i) {
        const Refusal& refusal = refusals[i];
        j << (i == 0 ? "" : ",") << "{\"policy\":\"" << jsonEscape(refusal.policy)
          << "\",\"threwInvalidArgument\":" << (refusal.threwInvalidArgument ? "true" : "false")
          << ",\"exceptionType\":\"" << jsonEscape(refusal.exceptionType)
          << "\",\"message\":\"" << jsonEscape(refusal.message)
          << "\",\"fileCreated\":" << (refusal.fileCreated ? "true" : "false") << "}";
    }
    j << "],\"structuralOk\":" << (structuralOk ? "true" : "false") << "}\n";

    if (!writeTextFile(jsonPath, j.str())) {
        std::cerr << "controls: cannot write json " << jsonPath << "\n";
        return 3;
    }
    std::cout << "CONTROLSW70 tris=" << mesh.triangles.size()
              << " flippedRaw=" << flippedRawFaces.size()
              << " flippedByExport=" << exportResult.orientation.flippedFaces
              << " boundary=" << audit.boundaryEdges
              << " structuralOk=" << (structuralOk ? 1 : 0) << "\n";
    return structuralOk ? 0 : 1;
}

// Read-only native acceptance check: production validateGlb plus the
// readGlbGeometry round trip on an existing GLB. Writes only the JSON record.
int runValidate(const std::string& glbPath, const std::string& jsonPath)
{
    arcmesh::GlbValidation validation;
    std::size_t positions = 0, normals = 0, uvs = 0, indices = 0, pngBytes = 0;
    std::string readError;
    try {
        validation = arcmesh::validateGlb(glbPath);
        const arcmesh::GlbGeometry geo = arcmesh::readGlbGeometry(glbPath);
        positions = geo.positions.size();
        normals = geo.normals.size();
        uvs = geo.uvs.size();
        indices = geo.indices.size();
        pngBytes = geo.png.size();
    } catch (const std::exception& error) {
        readError = error.what();
    }
    const bool ok = validation.ok && readError.empty() && positions > 0 && indices > 0;
    std::ostringstream j;
    j << "{\"schema\":\"w70-validate-v1\",\"glbPath\":\"" << jsonEscape(glbPath) << "\","
      << "\"ok\":" << (ok ? "true" : "false") << ",\"readError\":\"" << jsonEscape(readError)
      << "\","
      << "\"validation\":{\"ok\":" << (validation.ok ? "true" : "false")
      << ",\"vertices\":" << validation.vertices << ",\"triangles\":" << validation.triangles
      << ",\"textureWidth\":" << validation.textureWidth
      << ",\"textureHeight\":" << validation.textureHeight
      << ",\"nonFiniteValues\":" << validation.nonFiniteValues
      << ",\"uvOutOfRange\":" << validation.uvOutOfRange
      << ",\"maxNormalError\":" << jsonNumber(validation.maxNormalError)
      << ",\"hasFillPrimitive\":" << (validation.hasFillPrimitive ? "true" : "false")
      << ",\"errors\":[";
    for (std::size_t i = 0; i < validation.errors.size(); ++i) {
        j << (i == 0 ? "" : ",") << "\"" << jsonEscape(validation.errors[i]) << "\"";
    }
    j << "]},"
      << "\"roundtrip\":{\"positions\":" << positions << ",\"normals\":" << normals
      << ",\"uvs\":" << uvs << ",\"indices\":" << indices << ",\"pngBytes\":" << pngBytes << "}}\n";
    std::ofstream out(jsonPath, std::ios::binary | std::ios::trunc);
    if (!out) {
        std::cerr << "validate: cannot write json " << jsonPath << "\n";
        return 3;
    }
    out << j.str();
    out.close();
    if (!out) {
        std::cerr << "validate: short write on json " << jsonPath << "\n";
        return 3;
    }
    std::cout << "VALIDATEW70 ok=" << (ok ? 1 : 0) << " verts=" << validation.vertices
              << " tris=" << validation.triangles << "\n";
    return ok ? 0 : 1;
}

} // namespace

int main(int argc, char** argv)
{
    if (argc >= 2 && std::string(argv[1]) == "genfield") {
        if (argc != 5 || std::string(argv[3]) != "--gen-out") {
            std::cerr << "usage: w70_probe genfield <spec> --gen-out <path>\n";
            return 2;
        }
        try {
            return runGenfield(argv[2], argv[4]);
        } catch (const std::exception& e) {
            std::cerr << "genfield threw: " << e.what() << "\n";
            return 3;
        }
    }
    if (argc >= 2 && std::string(argv[1]) == "texture") {
        if (argc != 5) {
            std::cerr << "usage: w70_probe texture <ply> <glb-out> <json-out>\n";
            return 2;
        }
        try {
            return runTexture(argv[2], argv[3], argv[4]);
        } catch (const std::exception& e) {
            std::cerr << "texture threw: " << e.what() << "\n";
            return 3;
        }
    }
    if (argc >= 2 && std::string(argv[1]) == "controls") {
        if (argc != 4) {
            std::cerr << "usage: w70_probe controls <out-dir> <json-out>\n";
            return 2;
        }
        try {
            return runControls(argv[2], argv[3]);
        } catch (const std::exception& e) {
            std::cerr << "controls threw: " << e.what() << "\n";
            return 3;
        }
    }
    if (argc >= 2 && std::string(argv[1]) == "validate") {
        if (argc != 4) {
            std::cerr << "usage: w70_probe validate <glb> <json-out>\n";
            return 2;
        }
        try {
            return runValidate(argv[2], argv[3]);
        } catch (const std::exception& error) {
            std::cerr << "validate threw: " << error.what() << "\n";
            return 3;
        }
    }
    std::cerr << "usage: w70_probe <genfield|texture|controls|validate> ...\n";
    return 2;
}
