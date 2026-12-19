// W63 isolated probe (evaluation only). One source, one extractor build
// (the W61 low-memory overlay marching_cubes.cpp, whose header defines
// W61_LOW_MEMORY_EXTRACTOR telemetry). Field load has two modes sharing
// that extractor: --load buffered (W59 full-buffer replica reader) and
// --load stream (W62 streaming loader, w62_stream_load.hpp), so direct
// pre-orientation parity isolates the load change only. The orient mode
// extracts with the candidate extractor, optionally scrambles triangle
// winding deterministically, then orients with either the frozen
// baseline (w56::orientInMemory, W54 solver) or the compact variant
// (w63::orientInMemory63), so orient parity and process peaks isolate
// the orientation stage only.
//
// Modes:
//   w63_probe field <field.tsdf> <legacy|guarded|candidate|candidate0>
//             <minWeight> [out.ply]
//   w63_probe synth <spec> <mode> <minWeight> [out.ply] [--block-size N]
//   w63_probe genfield <spec> --gen-out <path>
//             (AMTS v1, CREATE_NEW; W63 dev specs w63d*, prospective w63p*)
//   w63_probe orient <field.tsdf> <baseline|compact> <scramble0|1>
//             <minWeight> [out.ply] --expect-sha256 HEX
// Exit 0 success, 3 extraction/orient threw or refused, 2 usage.
#include "geometry/analytic_field.h"
#include "geometry/marching_cubes.h"
#include "geometry/mesh_audit.h"
#include "geometry/ply.h"

#include "w62_stream_load.hpp"
#include "w63_orient.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#define NOMINMAX
#include <windows.h>
#include <psapi.h>

namespace {

std::pair<std::size_t, std::size_t> memoryUsage()
{
    PROCESS_MEMORY_COUNTERS_EX counters{};
    counters.cb = sizeof(counters);
    if (!GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&counters),
                              sizeof(counters))) {
        return {0, 0};
    }
    return {static_cast<std::size_t>(counters.PeakPagefileUsage),
            static_cast<std::size_t>(counters.PeakWorkingSetSize)};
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
T getPod(const std::vector<std::uint8_t>& bytes, std::size_t& at)
{
    T value{};
    std::memcpy(&value, bytes.data() + at, sizeof(T));
    at += sizeof(T);
    return value;
}

arcmesh::FusionResult readFieldReplica(const std::filesystem::path& path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read field");
    std::vector<std::uint8_t> bytes{std::istreambuf_iterator<char>(in),
                                    std::istreambuf_iterator<char>()};
    if (bytes.size() < 20 || std::memcmp(bytes.data(), "AMTS", 4) != 0)
        throw std::runtime_error("bad field magic");
    const std::uint32_t version = *reinterpret_cast<const std::uint32_t*>(bytes.data() + 4);
    if (version != 1) throw std::runtime_error("bad field version");
    std::uint64_t checksum = 0;
    std::memcpy(&checksum, bytes.data() + bytes.size() - 8, 8);
    const std::size_t headerAt = 8;
    const std::size_t payloadBegin = headerAt + 8 + 4 + 8 + 8;
    if (payloadBegin + 8 > bytes.size()) throw std::runtime_error("short field");
    if (fnv1a(bytes.data() + payloadBegin, bytes.size() - payloadBegin - 8) != checksum)
        throw std::runtime_error("field checksum mismatch");
    std::size_t at = headerAt;
    arcmesh::FusionResult field;
    field.voxelSize = getPod<double>(bytes, at);
    field.blockSize = getPod<std::uint32_t>(bytes, at);
    field.truncation = getPod<double>(bytes, at);
    const std::uint64_t blockCount = getPod<std::uint64_t>(bytes, at);
    const std::size_t voxelsPerBlock =
        static_cast<std::size_t>(field.blockSize) * field.blockSize * field.blockSize;
    const std::size_t blockBytes = 24 + voxelsPerBlock * 12;
    if (bytes.size() - payloadBegin - 8 != blockCount * blockBytes)
        throw std::runtime_error("field payload size mismatch");
    field.blocks.resize(static_cast<std::size_t>(blockCount));
    for (auto& block : field.blocks) {
        block.key.x = getPod<std::int64_t>(bytes, at);
        block.key.y = getPod<std::int64_t>(bytes, at);
        block.key.z = getPod<std::int64_t>(bytes, at);
        block.voxels.resize(voxelsPerBlock);
        for (auto& voxel : block.voxels) {
            voxel.tsdf = getPod<float>(bytes, at);
            voxel.weight = getPod<float>(bytes, at);
            voxel.freeCount = getPod<std::uint32_t>(bytes, at);
        }
    }
    return field;
}

// ---- Synthetic specs ---------------------------------------------------------
// Dev specs (d*): used only in pre-freeze diagnostics.
// Prospective specs (p*): generated ONLY by the frozen prospective suite.
// Spec tuples are frozen in the W61 preregistration before that run; this
// table is hash-frozen with it. Centres/radii/voxels/windows are disjoint
// from every W59 u/e, W60 d/v and W61 d field.
struct SynthSpec {
    arcmesh::Vec3 centre;
    double radius;
    double voxel;
    int n;
    int kind = 0; // 0 sphere, 1 perturbed sphere, 2 adjacent fixture, 3 sparse-band sphere
};

bool synthSpec(const std::string& name, SynthSpec& out)
{
    // W63 dev series (disjoint from every prior field and from w63p*).
    if (name == "w63d1") { out = {{-0.31, 0.19, 0.07}, 0.57, 0.046, 56, 0}; return true; }
    if (name == "w63d2") { out = {{0.27, -0.15, -0.23}, 0.64, 0.032, 80, 0}; return true; }
    if (name == "w63ddense") { out = {{-0.17, 0.23, -0.11}, 0.62, 0.0125, 168, 0}; return true; }
    if (name == "w63dsparse") { out = {{0.15, -0.19, 0.21}, 0.65, 0.0105, 184, 3}; return true; }
    if (name == "w63dpert") { out = {{0.03, -0.05, 0.09}, 0.58, 0.021, 112, 1}; return true; }
    if (name == "w63dadj") { out = {{0, 0, 0}, 0, 0, 0, 2}; return true; }
    // W63 prospective series (generated ONLY by the frozen prospective run).
    if (name == "w63p1") { out = {{0.19, -0.27, 0.15}, 0.58, 0.044, 60, 0}; return true; }
    if (name == "w63p2") { out = {{-0.29, 0.21, -0.31}, 0.66, 0.030, 84, 0}; return true; }
    if (name == "w63pdense") { out = {{0.13, 0.17, -0.19}, 0.63, 0.013, 164, 0}; return true; }
    if (name == "w63psparse") { out = {{-0.17, -0.23, 0.29}, 0.64, 0.010, 188, 3}; return true; }
    if (name == "w63ppert") { out = {{-0.05, 0.07, -0.09}, 0.60, 0.020, 116, 1}; return true; }
    if (name == "w63padj") { out = {{0, 0, 0}, 0, 0, 0, 2}; return true; }
    return false;
}

std::int64_t floorDiv(std::int64_t a, std::int64_t b)
{
    std::int64_t q = a / b;
    if ((a % b != 0) && ((a < 0) != (b < 0))) --q;
    return q;
}

// Adjacent-infeasible fixture voxel values (same construction as the W53
// tests: two cells sharing the x=1 face, each one length-9 DP-infeasible
// loop). Weight 2.0 so the frozen minWeight 1.1 applies.
arcmesh::FusionResult adjacentField()
{
    struct V { std::int64_t x, y, z; double v; };
    const std::vector<V> voxels = {
        {0, 0, 0, 1.4777194847734136},  {0, 0, 1, -1.1085268928267542},
        {0, 1, 0, -1.238831655217267},  {0, 1, 1, -1.3881434650124307},
        {1, 0, 0, -0.6731226289419825}, {1, 0, 1, 1.3837750688784998},
        {1, 1, 0, 0.6498807813298736},  {1, 1, 1, -1.4434618250757174},
        {2, 0, 0, 0.836152279707909},   {2, 0, 1, -0.9792525998701621},
        {2, 1, 0, -0.06415935254932915},{2, 1, 1, -0.542148126319999},
    };
    arcmesh::FusionResult field;
    field.voxelSize = 1.0;
    field.blockSize = 4;
    field.truncation = 3.0;
    std::map<std::array<std::int64_t, 3>, arcmesh::FusionBlock> blocks;
    for (const auto& vx : voxels) {
        const std::array<std::int64_t, 3> key{floorDiv(vx.x, 4), floorDiv(vx.y, 4), floorDiv(vx.z, 4)};
        auto [it, inserted] = blocks.try_emplace(key);
        if (inserted) {
            it->second.key = {key[0], key[1], key[2]};
            it->second.voxels.assign(64, arcmesh::FusionVoxel{});
        }
        const std::size_t index = static_cast<std::size_t>((vx.z - key[2] * 4) * 16 + (vx.y - key[1] * 4) * 4 + (vx.x - key[0] * 4));
        it->second.voxels[index].tsdf = static_cast<float>(vx.v);
        it->second.voxels[index].weight = 2.0f;
    }
    for (auto& [key, block] : blocks) field.blocks.push_back(std::move(block));
    return field;
}

arcmesh::FusionResult synthField(const SynthSpec& spec, std::uint32_t blockSize)
{
    if (spec.kind == 2) return adjacentField();
    arcmesh::SampleOptions so;
    so.voxelSize = spec.voxel;
    if (blockSize != 0) so.blockSize = blockSize;
    arcmesh::FieldFunction fn;
    if (spec.kind == 1) {
        // Perturbed sphere: smooth but strongly ambiguous faces, intended to
        // produce sign-incoherent loops (winding-sensitive control).
        const arcmesh::Vec3 c = spec.centre;
        const double r = spec.radius;
        fn = [c, r](double x, double y, double z) {
            const double dx = x - c.x, dy = y - c.y, dz = z - c.z;
            const double d = std::sqrt(dx * dx + dy * dy + dz * dz) - r;
            return d + 0.035 * std::sin(31.0 * x + 1.7) * std::sin(29.0 * y - 0.6) *
                           std::sin(27.0 * z + 2.3);
        };
    } else {
        fn = arcmesh::sphereField(spec.centre, spec.radius);
    }
    arcmesh::MaskFunction known;
    if (spec.kind == 3) {
        // Sparse observed band (fusion-like allocation): only voxels within
        // 5 voxel edges of the sphere carry evidence, so field footprint is
        // proportional to surface area, not window volume. Kind 3 is used
        // only with the plain sphere (kind 0 fn), never the perturbed fn.
        so.mode = arcmesh::SamplingMode::observed;
        const arcmesh::Vec3 c = spec.centre;
        const double r = spec.radius;
        const double band = 5.0 * spec.voxel;
        known = [c, r, band](double x, double y, double z) {
            const double dx = x - c.x, dy = y - c.y, dz = z - c.z;
            return std::fabs(std::sqrt(dx * dx + dy * dy + dz * dz) - r) <= band;
        };
    }
    arcmesh::FusionResult field = arcmesh::sampleField(
        fn, arcmesh::centeredWindow(spec.centre, static_cast<std::uint32_t>(spec.n), spec.voxel), so,
        known);
    for (auto& block : field.blocks)
        for (auto& voxel : block.voxels)
            if (voxel.weight > 0.0f) voxel.weight *= 2.0f; // frozen minWeight 1.1 applies
    return field;
}

template <class T>
void appendPod(std::vector<std::uint8_t>& bytes, const T& value)
{
    const auto* raw = reinterpret_cast<const std::uint8_t*>(&value);
    bytes.insert(bytes.end(), raw, raw + sizeof(T));
}

int runGenfield(const std::string& name, const std::filesystem::path& outPath)
{
    SynthSpec spec{};
    if (!synthSpec(name, spec)) {
        std::cerr << "genfield: unknown spec '" << name << "'\n";
        return 2;
    }
    arcmesh::FusionResult field = synthField(spec, 0);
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
    // CREATE_NEW: refuse an existing path (no overwrite, no delete).
    HANDLE h = ::CreateFileW(outPath.wstring().c_str(), GENERIC_WRITE, 0, nullptr,
                             CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        std::cerr << "genfield: cannot create-new " << outPath.string()
                  << " gle=" << ::GetLastError() << "\n";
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
    std::cout << "GENFIELDW63 name=" << name << " size=" << bytes.size()
              << " blocks=" << field.blocks.size() << " voxel=" << field.voxelSize << "\n";
    return 0;
}

// Orient mode: stream-load (SHA-verified), candidate extraction, optional
// deterministic scramble, then baseline or compact orientation. Diag lines
// ORIENTDIAG / ORIENTPATCH are printed identically by both arms (doubles
// %.17g) so the evaluator can compare them textually; peak lines differ.
int runOrient(int argc, char** argv)
{
    // probe orient <field> <baseline|compact> <scramble0|1> <minWeight> [out.ply] --expect-sha256 HEX
    if (argc < 6) {
        std::cerr << "usage: probe orient <field> <baseline|compact> <scramble0|1> "
                     "<minWeight> [out.ply] --expect-sha256 HEX\n";
        return 2;
    }
    const std::string variant = argv[3];
    const std::string scrambleTok = argv[4];
    if (variant != "baseline" && variant != "compact") return 2;
    if (scrambleTok != "scramble0" && scrambleTok != "scramble1") return 2;
    const bool scramble = scrambleTok == "scramble1";
    const float minWeight = std::stof(argv[5]);
    std::string outPly;
    bool hasOut = false;
    std::string expectSha;
    for (int i = 6; i < argc; ++i) {
        const std::string tok = argv[i];
        if (tok == "--expect-sha256" && i + 1 < argc) expectSha = argv[++i];
        else if (!hasOut) { outPly = tok; hasOut = true; }
    }
    if (expectSha.empty()) {
        std::cerr << "probe orient requires --expect-sha256\n";
        return 2;
    }
    arcmesh::FusionResult field;
    w62stream::StreamStats st;
    try {
        w62stream::loadFieldFile(argv[2], expectSha, field, st);
    } catch (const std::exception& e) {
        std::cout << "ORIENTLOAD_THREW what=" << e.what() << "\n";
        return 3;
    }
    arcmesh::MarchingCubesOptions options;
    options.minWeight = minWeight;
    options.conflictLocalTriangulation = true;
    arcmesh::Mesh mesh;
    try {
        mesh = arcmesh::extractSurface(field, options);
    } catch (const std::exception& e) {
        std::cout << "ORIENTEXTRACT_THREW what=" << e.what() << "\n";
        return 3;
    }
    const std::size_t facesIn = mesh.triangles.size();
    std::size_t scrambled = 0;
    if (scramble) {
        for (std::size_t i = 0; i < mesh.triangles.size(); ++i) {
            if ((static_cast<std::uint32_t>(i) * 2654435761u) % 5u < 2u) {
                std::swap(mesh.triangles[i][1], mesh.triangles[i][2]);
                ++scrambled;
            }
        }
    }
    const auto memBefore = memoryUsage();
    w54::Diag diag;
    std::string code, message;
    bool ok = false;
    std::uint64_t compactDemand = 0;
    arcmesh::Mesh oriented;
    try {
        if (variant == "baseline") {
            w56::Result r = w56::orientInMemory(mesh, 1ull << 30);
            ok = r.ok; code = r.code; message = r.message; diag = r.diag;
            compactDemand = 0;
            if (ok) oriented = std::move(r.mesh);
        } else {
            w63::Result63 r = w63::orientInMemory63(mesh, 1ull << 30);
            ok = r.ok; code = r.code; message = r.message; diag = r.diag;
            compactDemand = r.compactDemandBytes;
            if (ok) oriented = std::move(r.mesh);
        }
    } catch (const std::exception& e) {
        std::cout << "ORIENT_THREW variant=" << variant << " what=" << e.what() << "\n";
        return 3;
    }
    const auto memAfter = memoryUsage();
    std::cout << std::setprecision(17)
              << "ORIENT variant=" << variant
              << " orientVariant=" << (variant == "compact" ? w63::kOrientVariant : "baseline-w56-w54")
              << " scramble=" << (scramble ? 1 : 0)
              << " scrambled=" << scrambled << " ok=" << (ok ? 1 : 0)
              << " code=" << code << " faces=" << facesIn
              << " vertices=" << mesh.vertices.size()
              << " compactDemandBytes=" << compactDemand << "\n"
              << "ORIENTMSG " << message << "\n"
              << "ORIENTDIAG patches=" << diag.patches
              << " patchList=" << diag.patchList.size()
              << " faces=" << diag.faces
              << " interiorEdges=" << diag.interiorEdges
              << " boundaryEdges=" << diag.boundaryEdges
              << " initiallyMisoriented=" << diag.initiallyMisoriented
              << " flippedFaces=" << diag.flippedFaces
              << " storedDisagreeFaces=" << diag.storedDisagreeFaces
              << " degenerateFaces=" << diag.degenerateFaces
              << " sharpFoldEdgesGt90=" << diag.sharpFoldEdgesGt90
              << " totalArea=" << diag.totalArea
              << " edgeEntries=" << diag.edgeEntries
              << " extraBytesEstimate=" << diag.extraBytesEstimate << "\n";
    for (std::size_t pi = 0; pi < diag.patchList.size(); ++pi) {
        const auto& pd = diag.patchList[pi];
        std::cout << "ORIENTPATCH idx=" << pi
                  << " faces=" << pd.faces
                  << " interiorEdges=" << pd.interiorEdges
                  << " boundaryEdges=" << pd.boundaryEdges
                  << " initiallyMisoriented=" << pd.initiallyMisoriented
                  << " flippedFaces=" << pd.flippedFaces
                  << " evidencePosFaces=" << pd.evidencePosFaces
                  << " evidenceNegFaces=" << pd.evidenceNegFaces
                  << " evidenceZeroFaces=" << pd.evidenceZeroFaces
                  << " unsupportedFaces=" << pd.unsupportedFaces
                  << " storedDisagreeFaces=" << pd.storedDisagreeFaces
                  << " degenerateFaces=" << pd.degenerateFaces
                  << " evidenceBefore=" << pd.evidenceBefore
                  << " evidenceAfter=" << pd.evidenceAfter
                  << " evidenceMargin=" << pd.evidenceMargin
                  << " area=" << pd.area << "\n";
    }
    std::cout << "ORIENTMEM peakPrivateBefore=" << memBefore.first
              << " peakPrivateAfter=" << memAfter.first
              << " peakWorkingSetAfter=" << memAfter.second << "\n";
    if (!ok) return 3;
    if (hasOut) {
        try {
            arcmesh::writePly(outPly, oriented);
        } catch (const std::exception& e) {
            std::cout << "ORIENTWRITE_THREW variant=" << variant << " what=" << e.what() << "\n";
            return 3;
        }
    }
    return 0;
}

} // namespace

int main(int argc, char** argv)
{
    if (argc >= 2 && std::string(argv[1]) == "orient") {
        return runOrient(argc, argv);
    }
    if (argc >= 2 && std::string(argv[1]) == "genfield") {
        if (argc != 5 || std::string(argv[3]) != "--gen-out") {
            std::cerr << "usage: probe genfield <spec> --gen-out <path>\n";
            return 2;
        }
        try {
            return runGenfield(argv[2], argv[4]);
        } catch (const std::exception& e) {
            std::cerr << "genfield threw: " << e.what() << "\n";
            return 3;
        }
    }
    arcmesh::FusionResult field;
    std::string mode;
    float minWeight = 1.1f;
    const char* outPly = nullptr;
    std::string fieldLabel;
    std::string loadVariant = "buffered";
    w62stream::StreamStats probeStats;
    if (argc >= 2 && std::string(argv[1]) == "field") {
        if (argc < 5) {
            std::cerr << "usage: probe field <field.tsdf> <mode> <minWeight> [out.ply] "
                         "[--load buffered|stream --expect-sha256 HEX]\n";
            return 2;
        }
        fieldLabel = argv[2];
        mode = argv[3];
        minWeight = std::stof(argv[4]);
        std::string expectSha;
        for (int i = 5; i < argc; ++i) {
            const std::string tok = argv[i];
            if (tok == "--load" && i + 1 < argc) loadVariant = argv[++i];
            else if (tok == "--expect-sha256" && i + 1 < argc) expectSha = argv[++i];
            else if (outPly == nullptr) outPly = argv[i];
        }
        if (loadVariant == "stream") {
            if (expectSha.empty()) {
                std::cerr << "probe field --load stream requires --expect-sha256\n";
                return 2;
            }
            try {
                w62stream::loadFieldFile(argv[2], expectSha, field, probeStats);
            } catch (const std::exception& e) {
                std::cout << "LOAD_THREW load=stream what=" << e.what() << "\n";
                return 3;
            }
        } else if (loadVariant == "buffered") {
            field = readFieldReplica(argv[2]);
        } else {
            std::cerr << "bad --load variant\n";
            return 2;
        }
    } else if (argc >= 2 && std::string(argv[1]) == "synth") {
        if (argc < 5) {
            std::cerr << "usage: probe synth <spec> <mode> <minWeight> [out.ply] [--block-size N]\n";
            return 2;
        }
        fieldLabel = argv[2];
        mode = argv[3];
        minWeight = std::stof(argv[4]);
        std::uint32_t blockSize = 0;
        for (int i = 5; i < argc; ++i) {
            const std::string tok = argv[i];
            if (tok == "--block-size" && i + 1 < argc) {
                blockSize = static_cast<std::uint32_t>(std::stoul(argv[++i]));
            } else if (outPly == nullptr) {
                outPly = argv[i];
            }
        }
        SynthSpec spec{};
        if (!synthSpec(argv[2], spec)) {
            std::cerr << "unknown synth spec " << argv[2] << "\n";
            return 2;
        }
        if (spec.kind == 2 && blockSize != 0 && blockSize != 4) {
            std::cerr << "adjacent fixture is blockSize 4 by construction\n";
            return 2;
        }
        field = synthField(spec, blockSize);
    } else {
        std::cerr << "usage: probe <field|synth|genfield> ...\n";
        return 2;
    }
    if (mode != "legacy" && mode != "guarded" && mode != "strict" && mode != "candidate" &&
        mode != "candidate0") {
        std::cerr << "bad mode\n";
        return 2;
    }
    arcmesh::MarchingCubesOptions options;
    options.minWeight = minWeight;
    if (mode == "guarded") options.forbidSharedFaceDiagonals = true;
    if (mode == "strict") options.strictNoSharedFaceDiagonals = true;
    if (mode == "candidate") options.conflictLocalTriangulation = true;
    if (mode == "candidate0") {
        options.conflictLocalTriangulation = true;
        options.conflictSearchBudget = 0;
    }
    arcmesh::Mesh mesh;
    try {
        mesh = arcmesh::extractSurface(field, options);
    } catch (const std::exception& error) {
        std::cout << "EXTRACT_THREW mode=" << mode << " what=" << error.what() << "\n";
        return 3;
    }
    const arcmesh::MeshAudit audit = arcmesh::auditMesh(mesh);
    std::cout << std::setprecision(12)
              << "field=" << fieldLabel << " mode=" << mode << " minWeight=" << minWeight
              << " voxelSize=" << field.voxelSize << " blocks=" << field.blocks.size()
              << " blockSize=" << field.blockSize << "\n"
              << "vertices=" << audit.vertices << " triangles=" << audit.triangles
              << " edges=" << audit.edges << " boundary=" << audit.boundaryEdges
              << " nonmanifold=" << audit.nonManifoldEdges
              << " misoriented=" << audit.misorientedEdges
              << " repeated=" << audit.repeatedIndexTriangles
              << " euler=" << audit.eulerCharacteristic
              << " components=" << audit.components
              << " largestFaces=" << audit.largestComponentFaces
              << " largestFaceFraction=" << audit.largestComponentFaceFraction
              << " componentsLe8=" << audit.componentsLe8Faces
              << " signedVolume=" << audit.signedVolume << "\n"
              << "stats cellsVisited=" << mesh.stats.cellsVisited
              << " cellsExtracted=" << mesh.stats.cellsExtracted
              << " cellsUnsupported=" << mesh.stats.cellsUnsupported
              << " ambiguousFaces=" << mesh.stats.ambiguousFaces
              << " crossingLoops=" << mesh.stats.crossingLoops
              << " sharedFaceFallbacks=" << mesh.stats.sharedFaceFallbacks
              << " diagonalInfeasibleLoops=" << mesh.stats.diagonalInfeasibleLoops
              << " diagonalFanSplits=" << mesh.stats.diagonalFanSplits
              << " degenerateTriangles=" << mesh.stats.degenerateTriangles
              << " conflictLoops=" << mesh.stats.conflictLoops
              << " conflictResolvedLoops=" << mesh.stats.conflictResolvedLoops
              << " conflictClusters=" << mesh.stats.conflictClusters
              << " conflictMaxClusterLoops=" << mesh.stats.conflictMaxClusterLoops
              << " conflictSharedFaceDiagonals=" << mesh.stats.conflictSharedFaceDiagonals
              << " conflictWindingLoops=" << mesh.stats.conflictWindingLoops
              << " conflictChangedLoops=" << mesh.stats.conflictChangedLoops
              << " conflictChangedTriangles=" << mesh.stats.conflictChangedTriangles
              << " conflictSearchNodes=" << mesh.stats.conflictSearchNodes
              << " extractSeconds=" << mesh.stats.seconds << "\n";
    std::cout << "loadVariant=" << loadVariant
              << " streamShaPass1=" << probeStats.shaPass1Hex
              << " streamShaPass2=" << probeStats.shaPass2Hex
              << " streamFnvOk=" << (probeStats.fnvOk ? 1 : 0) << "\n";
#ifdef W61_LOW_MEMORY_EXTRACTOR
    std::cout << "w61 deferredLoops=" << mesh.stats.w61DeferredLoops
              << " streamedPerfectLoops=" << mesh.stats.w61StreamedPerfectLoops
              << " deferredVerts=" << mesh.stats.w61DeferredVerts
              << " placeholderTriangles=" << mesh.stats.w61PlaceholderTriangles
              << " neighbourRecomputations=" << mesh.stats.w61NeighbourRecomputations
              << " domainCandidates=" << mesh.stats.w61DomainCandidates
              << " extractorVariant=w61-lowmem\n";
#else
    std::cout << "extractorVariant=w53-baseline\n";
#endif
    const auto memory = memoryUsage();
    std::cout << "memory peakPrivateBytes=" << memory.first
              << " peakWorkingSetBytes=" << memory.second << "\n";
    if (outPly != nullptr) arcmesh::writePly(outPly, mesh);
    return 0;
}
