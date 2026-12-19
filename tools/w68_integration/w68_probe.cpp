// W68 probe (evaluation only, new file). Three modes:
//   w68_probe genfield <spec> --gen-out <path>
//       Writes a fresh AMTS v1 field (CREATE_NEW) using the production
//       analytic sampler (arcmesh::sampleField) over the UNION (min) of two
//       sphere SDFs: a main sphere plus a separated smaller sphere, sampled
//       in observed-band mode (|f| <= 5 voxels), weight x2 so the frozen
//       minWeight 1.1 applies. Specs are disjoint from every W65/W66/W67 spec:
//         w68d1  dev:        main (0.34,0.30,-0.22) r0.62,
//                            small (-0.66,-0.38,0.30) r0.215, gap ~0.48
//         w68p1  prospective: main (-0.32,-0.28,0.22) r0.565,
//                            small (0.62,0.40,-0.28) r0.195, gap ~0.50
//   w68_probe texture <ply> <glb-out> <json-out>
//       Downstream production seam on a PUBLISHED PLY (the step W65/W66
//       probes did not take): arcmesh::readPly, auditMesh, then the same
//       order as src/app/texture.cpp:
//         buildAtlasCompact + validateAtlas (production atlas),
//         bakeTexture from explicit SYNTHETIC TEST CAMERAS only
//           (arcmesh::syntheticCameras rig; 12 bake views, camera 13
//           held out of the bake and used only for evaluation),
//         evaluateTexture (coverage, leakage, seams, sharpness and
//           held-out PSNR/SSIM/MAE on sRGB luminance),
//         orientMeshConsistent + layout winding swap (the preserve-policy
//           export logic of surface_stage.cpp exportGlbChecked, mirrored
//           because linking surface_stage.cpp would pull its GPU sweep
//           translation unit into this CPU-only target), writeGlb.
//       Source images are rendered from the mesh itself through the CPU
//       rasteriser and coloured by an ORIGINAL world-space RGB pattern
//       (patternRGB below, id w68-smooth-sin-checker-v1): a smooth
//       per-channel sinusoid product plus a small per-channel checker
//       term. No photograph, COLMAP model, reference image, calibration
//       or reconstruction is involved, and nothing here is a product or
//       reconstruction claim. After writing, the GLB is read back through
//       the production validateGlb/readGlbGeometry round trip and every
//       position/UV/index is compared exactly (normals to float32).
//       The texture probe writes a JSON record and exits 0 iff the structural
//       pipeline (atlas valid, GLB validates, round trip exact) passes;
//       quantitative thresholds are gated by the evaluator from the JSON.
//   w68_probe validate <glb> <json-out>
//       Read-only native acceptance of an existing GLB: production
//       validateGlb + readGlbGeometry counts (used on the frozen W67
//       candidate GLB). Writes only the JSON record.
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
#include <fstream>
#include <iomanip>
#include <iostream>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

namespace {

#if defined(W68_IS_CANDIDATE) && W68_IS_CANDIDATE
constexpr const char* kVariant = "candidate";
#else
constexpr const char* kVariant = "baseline";
#endif

constexpr const char* kPatternId = "w68-smooth-sin-checker-v1";
// Fixed pipeline constants (predeclared; see Docs/07_validation/w68_*).
constexpr std::uint32_t kRigViews = 13; // 12 bake + 1 held out (id 13)
constexpr std::uint32_t kViewSize = 512;
constexpr std::uint32_t kAtlasSize = 1024;
constexpr std::uint32_t kGutter = 4;
constexpr double kPi = 3.14159265358979323846;

// Original synthetic RGB pattern, linear light, a pure function of the
// world point (the same class of rig as syntheticAlbedo, but RGB and not
// the production checkerboard). The independent strict parser in
// tools/w68_glb_strict.py replicates these constants exactly.
std::array<double, 3> patternRGB(const arcmesh::Vec3& p)
{
    const double x = p.x, y = p.y, z = p.z;
    double r = 0.51 + 0.30 * std::sin(2.0 * kPi * (1.7 * x - 0.9 * y + 1.6 * z) + 1.1) *
                          std::cos(2.0 * kPi * (-0.6 * x + 1.4 * y + 0.5 * z));
    double g = 0.49 + 0.30 * std::sin(2.0 * kPi * (0.8 * x + 1.9 * y - 1.5 * z) + 2.6) *
                          std::cos(2.0 * kPi * (1.8 * x + 0.4 * y - 0.9 * z));
    double b = 0.53 + 0.30 * std::sin(2.0 * kPi * (-1.2 * x + 0.7 * y + 1.8 * z) + 0.2) *
                          std::cos(2.0 * kPi * (0.5 * x - 1.7 * y + 1.3 * z));
    // Per-channel checker terms (amplitude 0.12), 7 cells per unit: the
    // same amplitude/scale regime the frozen W67 v3 qualification used
    // (sharpness gate 0.80), with disjoint W68 frequencies/phases/bases.
    const auto parity = [](double a, double bcoord) {
        const long long s = static_cast<long long>(std::floor(a)) +
                            static_cast<long long>(std::floor(bcoord));
        return ((s % 2) + 2) % 2 == 0 ? 0.12 : -0.12;
    };
    r += parity(x * 7.0, y * 7.0);
    g += parity(y * 7.0, z * 7.0);
    b += parity(z * 7.0, x * 7.0);
    const auto clamp01 = [](double v) { return std::min(0.97, std::max(0.03, v)); };
    return {clamp01(r), clamp01(g), clamp01(b)};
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
    if (name == "w68d1") {
        out = {{0.04, 0.16, -0.16}, 160, 0.016, {0.34, 0.30, -0.22}, 0.62, {-0.66, -0.38, 0.30}, 0.215};
        return true;
    }
    if (name == "w68p1") {
        out = {{-0.03, -0.12, 0.15}, 164, 0.0155, {-0.32, -0.28, 0.22}, 0.565, {0.62, 0.40, -0.28}, 0.195};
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
    std::cout << "GENFIELDW68 name=" << name << " size=" << bytes.size()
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

// ---- texture seam -----------------------------------------------------------
struct PreparedView {
    arcmesh::Camera camera;
    arcmesh::Pyramid pyramid;
    std::vector<arcmesh::SweepPixel> depthMap;
};

// One explicit synthetic test view of the frozen mesh, coloured by
// patternRGB at the world point each covered pixel observes (the same
// construction as syntheticViewImage, with the W68 RGB pattern). The
// depth map is the mesh rendered from this camera, exactly what
// View::finalise stores for the bake's occlusion test. For bake views the
// pyramid base carries alpha 1 everywhere (mirroring finalise); for the
// held-out truth image alpha is the coverage mask the evaluator reads.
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

int runTexture(const std::string& plyPath, const std::string& glbPath, const std::string& jsonPath)
{
    using Clock = std::chrono::steady_clock;
    double secRead = 0, secViews = 0, secAtlas = 0, secBake = 0, secEval = 0, secExport = 0, secRound = 0;
    const auto totalStart = Clock::now();

    auto t0 = Clock::now();
    const arcmesh::PlyReadResult read = arcmesh::readPly(plyPath);
    const arcmesh::Mesh& mesh = read.mesh;
    const arcmesh::MeshAudit audit = arcmesh::auditMesh(mesh);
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

    // Preserve-policy export (surface_stage.cpp exportGlbChecked): orient a
    // copy, swap the layout slots whose source face flipped, then writeGlb.
    t0 = Clock::now();
    const arcmesh::OrientationResult oriented = arcmesh::orientMeshConsistent(mesh);
    arcmesh::AtlasLayout orientedLayout = layout;
    for (std::size_t slot = 0; slot < orientedLayout.triangles.size() &&
                                slot < orientedLayout.chartTriangles.size(); ++slot) {
        const std::uint32_t source = orientedLayout.chartTriangles[slot];
        if (source < oriented.flippedFaceMask.size() && oriented.flippedFaceMask[source] != 0) {
            std::swap(orientedLayout.triangles[slot][1], orientedLayout.triangles[slot][2]);
        }
    }
    arcmesh::GlbExportOptions glbOptions;
    glbOptions.generator = "ARCMesh";
    glbOptions.metricScale = false;
    glbOptions.sRGBTexture = true;
    for (std::size_t i = 0; i + 1 < cameras.size(); ++i) {
        glbOptions.textureSourceIds.push_back(std::to_string(cameras[i].id));
    }
    arcmesh::GlbReport glbReport;
    arcmesh::writeGlb(glbPath, oriented.mesh, orientedLayout, texture, glbOptions, &glbReport);
    secExport = secondsSince(t0);

    // Native round trip: production validator + reader, exact comparison.
    t0 = Clock::now();
    const arcmesh::GlbValidation validation = arcmesh::validateGlb(glbPath);
    const arcmesh::GlbGeometry geo = arcmesh::readGlbGeometry(glbPath);
    std::size_t posMismatch = 0, uvMismatch = 0, idxMismatch = 0, normalMismatch = 0;
    double worstNormal = 0.0;
    if (geo.positions.size() == orientedLayout.vertices.size()) {
        for (std::size_t i = 0; i < orientedLayout.vertices.size(); ++i) {
            const arcmesh::AtlasVertex& av = orientedLayout.vertices[i];
            const arcmesh::MeshVertex& src = oriented.mesh.vertices[av.sourceVertex];
            const auto ep = std::array<float, 3>{static_cast<float>(src.position.x),
                                                 static_cast<float>(src.position.y),
                                                 static_cast<float>(src.position.z)};
            if (geo.positions[i].x != ep[0] || geo.positions[i].y != ep[1] ||
                geo.positions[i].z != ep[2]) {
                ++posMismatch;
            }
            const double len = arcmesh::norm(src.normal);
            const auto en = std::array<float, 3>{static_cast<float>(src.normal.x / len),
                                                 static_cast<float>(src.normal.y / len),
                                                 static_cast<float>(src.normal.z / len)};
            const double dmax = std::max({std::fabs(geo.normals[i].x - en[0]),
                                          std::fabs(geo.normals[i].y - en[1]),
                                          std::fabs(geo.normals[i].z - en[2])});
            worstNormal = std::max(worstNormal, dmax);
            if (dmax > 1e-6) {
                ++normalMismatch;
            }
            if (geo.uvs[i].u != av.uv.u || geo.uvs[i].v != av.uv.v) {
                ++uvMismatch;
            }
        }
    } else {
        posMismatch = 1 + orientedLayout.vertices.size();
    }
    std::size_t flatIndices = 0;
    for (const auto& tri : orientedLayout.triangles) {
        flatIndices += 3;
        (void)tri;
    }
    if (geo.indices.size() == flatIndices) {
        std::size_t at = 0;
        for (const auto& tri : orientedLayout.triangles) {
            for (std::size_t corner = 0; corner < 3; ++corner, ++at) {
                if (geo.indices[at] != tri[corner]) {
                    ++idxMismatch;
                }
            }
        }
    } else {
        idxMismatch = 1 + flatIndices;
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

    const bool structuralOk = atlasValid && validation.ok && posMismatch == 0 && uvMismatch == 0 &&
                              idxMismatch == 0 && normalMismatch == 0 &&
                              geo.positions.size() == orientedLayout.vertices.size() &&
                              geo.indices.size() == flatIndices && pngW == texture.width &&
                              pngH == texture.height && validation.nonFiniteValues == 0 &&
                              validation.uvOutOfRange == 0;

    std::ostringstream j;
    j << "{\"schema\":\"w68-texture-v1\",\"variant\":\"" << kVariant << "\","
      << "\"sizeofMeshStats\":" << sizeof(arcmesh::MeshStats) << ","
      << "\"sizeofMarchingCubesOptions\":" << sizeof(arcmesh::MarchingCubesOptions) << ","
      << "\"patternId\":\"" << kPatternId << "\","
      << "\"plyPath\":\"" << jsonEscape(plyPath) << "\","
      << "\"glbPath\":\"" << jsonEscape(glbPath) << "\","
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
      << "\"orientation\":{\"flippedFaces\":" << oriented.flippedFaces
      << ",\"misorientedEdgesBefore\":" << oriented.misorientedEdgesBefore
      << ",\"misorientedEdgesAfter\":" << oriented.misorientedEdgesAfter
      << ",\"nonManifoldEdges\":" << oriented.nonManifoldEdges
      << ",\"components\":" << oriented.components << "},"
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
      << "\"roundtrip\":{\"positionMismatches\":" << posMismatch
      << ",\"normalMismatches\":" << normalMismatch
      << ",\"worstNormalDelta\":" << jsonNumber(worstNormal)
      << ",\"uvMismatches\":" << uvMismatch
      << ",\"indexMismatches\":" << idxMismatch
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
      << ",\"exportGlb\":" << jsonNumber(secExport)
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
    std::cout << "TEXTUREW68 variant=" << kVariant
              << " mesh=" << mesh.vertices.size() << "x" << mesh.triangles.size()
              << " atlas=" << layout.width << "x" << layout.height << " charts=" << layout.charts.size()
              << " dup=" << layout.duplicateVertices
              << " glbBytes=" << glbReport.bytes << " glbVerts=" << glbReport.vertices
              << " structuralOk=" << (structuralOk ? 1 : 0) << "\n";
    return structuralOk ? 0 : 1;
}

// Read-only native acceptance check: production validateGlb plus the
// readGlbGeometry round trip on an existing GLB (used for the frozen
// W67 candidate without rerunning W67). Writes only the JSON record.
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
    j << "{\"schema\":\"w68-validate-v1\",\"glbPath\":\"" << jsonEscape(glbPath) << "\","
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
    std::cout << "VALIDATEW68 ok=" << (ok ? 1 : 0) << " verts=" << validation.vertices
              << " tris=" << validation.triangles << "\n";
    return ok ? 0 : 1;
}

} // namespace

int main(int argc, char** argv)
{
    if (argc >= 2 && std::string(argv[1]) == "genfield") {
        if (argc != 5 || std::string(argv[3]) != "--gen-out") {
            std::cerr << "usage: w68_probe genfield <spec> --gen-out <path>\n";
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
            std::cerr << "usage: w68_probe texture <ply> <glb-out> <json-out>\n";
            return 2;
        }
        try {
            return runTexture(argv[2], argv[3], argv[4]);
        } catch (const std::exception& e) {
            std::cerr << "texture threw: " << e.what() << "\n";
            return 3;
        }
    }
    if (argc >= 2 && std::string(argv[1]) == "validate") {
        if (argc != 4) {
            std::cerr << "usage: w68_probe validate <glb> <json-out>\n";
            return 2;
        }
        try {
            return runValidate(argv[2], argv[3]);
        } catch (const std::exception& e) {
            std::cerr << "validate threw: " << e.what() << "\n";
            return 3;
        }
    }
    std::cerr << "usage: w68_probe <genfield|texture|validate> ...\n";
    return 2;
}
