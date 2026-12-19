// W56 prospective generator/runner (evaluation only, frozen before the
// single prospective run; see D:/ARCMesh/W56-hardening-20261212/PREREGISTRATION.md).
//
// Modes:
//   w56_prospective gen <workDir>   writes strict JSON manifest (W56 tokens).
//   w56_prospective run <workDir>   rebuilds the same frozen fields:
//     p1-p7 smooth positives + p9 adjacent-conflict: per field
//       (a) direct candidate extraction          -> <name>_extracted.ply
//       (b) W56 adapter disabled                 -> <name>_disabled.ply (atomic)
//       (c) W56 adapter enabled                  -> <name>_combined.ply (atomic)
//       (d) staged comparator (float view+solver)-> <name>_staged.ply
//       (e) determinism rerun of (c)             -> <name>_combined_rerun.ply
//     p7 additionally: shuffled-then-sorted construction check (JSON).
//     p8 flip case: candidate extraction -> deterministic winding scramble
//       (must be repaired by orientInMemory with flips == scrambled count).
//     c1-c13 controls: each pre-places a sentinel at its combined-PLY path,
//       then must refuse with its frozen code leaving the sentinel byte-
//       identical and creating no temp file. Reports only; no PLY output.
// Exit 0 iff every arm produced its report (c1-c13 reports included).
#include "w56_adapter.hpp"

#include "geometry/analytic_field.h"
#include "geometry/mesh_audit.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <string>
#include <utility>
#include <vector>

#define NOMINMAX
#include <windows.h>
#include <psapi.h>

namespace {

std::size_t peakWorkingSetBytes()
{
    PROCESS_MEMORY_COUNTERS_EX counters{};
    counters.cb = sizeof(counters);
    if (!GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&counters),
                              sizeof(counters))) {
        return 0;
    }
    return static_cast<std::size_t>(counters.PeakWorkingSetSize);
}

std::int64_t floorDiv(std::int64_t value, std::int64_t divisor)
{
    std::int64_t q = value / divisor;
    if ((value % divisor != 0) && ((value < 0) != (divisor < 0))) --q;
    return q;
}

struct VoxelValue { std::int64_t x, y, z; double v; };

arcmesh::FusionResult buildField(const std::vector<VoxelValue>& voxels, int blockSize)
{
    arcmesh::FusionResult field;
    field.voxelSize = 1.0;
    field.blockSize = static_cast<std::uint32_t>(blockSize);
    field.truncation = 3.0;
    std::map<std::array<std::int64_t, 3>, arcmesh::FusionBlock> blocks;
    const std::int64_t b = blockSize;
    for (const auto& voxel : voxels) {
        const std::array<std::int64_t, 3> key{floorDiv(voxel.x, b), floorDiv(voxel.y, b), floorDiv(voxel.z, b)};
        auto [it, inserted] = blocks.try_emplace(key);
        if (inserted) {
            it->second.key = {key[0], key[1], key[2]};
            it->second.voxels.assign(static_cast<std::size_t>(b * b * b), arcmesh::FusionVoxel{});
        }
        const std::size_t index = static_cast<std::size_t>(
            (voxel.z - key[2] * b) * b * b + (voxel.y - key[1] * b) * b + (voxel.x - key[0] * b));
        it->second.voxels[index].tsdf = static_cast<float>(voxel.v);
        it->second.voxels[index].weight = 1.0f;
    }
    for (auto& [key, block] : blocks) field.blocks.push_back(std::move(block));
    return field;
}

std::vector<VoxelValue> transformVoxels(std::vector<VoxelValue> voxels,
                                        const std::array<int, 3>& perm,
                                        const std::array<bool, 3>& flip)
{
    std::int64_t maxAxis[3] = {0, 0, 0};
    for (const auto& v : voxels) {
        maxAxis[0] = std::max(maxAxis[0], v.x);
        maxAxis[1] = std::max(maxAxis[1], v.y);
        maxAxis[2] = std::max(maxAxis[2], v.z);
    }
    std::vector<VoxelValue> out;
    for (const auto& v : voxels) {
        const std::int64_t src[3] = {v.x, v.y, v.z};
        std::int64_t dst[3] = {0, 0, 0};
        for (int i = 0; i < 3; ++i)
            dst[perm[static_cast<std::size_t>(i)]] = flip[static_cast<std::size_t>(i)] ? maxAxis[i] - src[i] : src[i];
        out.push_back({dst[0], dst[1], dst[2], v.v});
    }
    return out;
}

std::vector<VoxelValue> adjacentInfeasibleVoxels()
{
    return {
        {0,0,0,1.4777194847734136},{0,0,1,-1.1085268928267542},
        {0,1,0,-1.238831655217267},{0,1,1,-1.3881434650124307},
        {1,0,0,-0.6731226289419825},{1,0,1,1.3837750688784998},
        {1,1,0,0.6498807813298736},{1,1,1,-1.4434618250757174},
        {2,0,0,0.836152279707909},{2,0,1,-0.9792525998701621},
        {2,1,0,-0.06415935254932915},{2,1,1,-0.542148126319999}};
}

arcmesh::FusionResult p9Field()
{
    // Fresh transform (perm (2,1,0), flips source axes 0 and 2) differs from
    // W53 p6 (2,0,1)/(T,F,T) and W55 q6 (1,2,0)/(F,T,F).
    return buildField(transformVoxels(adjacentInfeasibleVoxels(), {2, 1, 0}, {true, false, true}), 4);
}

arcmesh::FusionResult exactHitField()
{
    return buildField({{0,0,0,0.0},{1,0,0,1.0},{0,1,0,1.0},{0,0,1,1.0},
                       {1,1,0,1.0},{1,0,1,1.0},{0,1,1,1.0},{1,1,1,1.0}}, 4);
}

arcmesh::FusionResult p1Field()
{
    arcmesh::SampleOptions so;
    so.voxelSize = 0.051;
    return arcmesh::sampleField(arcmesh::sphereField({0.23, -0.11, 0.07}, 0.74),
                                arcmesh::centeredWindow({0.23, -0.11, 0.07}, 56, 0.051), so);
}

arcmesh::FusionResult q2Field()
{
    // Frozen W55 q2 parameters (regression control c11; diagnosed collapse).
    arcmesh::SampleOptions so;
    so.voxelSize = 0.048;
    return arcmesh::sampleField(arcmesh::torusField({-0.05, 0.08, 0.0}, 0.58, 0.23),
                                arcmesh::centeredWindow({-0.05, 0.08, 0.0}, 62, 0.048), so);
}

struct FixtureDef {
    const char* name;
    const char* expected;
    const char* kind; // scalar | flip | control
};

const std::vector<FixtureDef>& fixtures()
{
    static const std::vector<FixtureDef> table = {
        {"p1_sphere", w56::kOk, "scalar"},
        {"p2_torus_y", w56::kOk, "scalar"},
        {"p3_cavity", w56::kOk, "scalar"},
        {"p4_open_sheet", w56::kOk, "scalar"},
        {"p5_gap_sheet", w56::kOk, "scalar"},
        {"p6_small_piece", w56::kOk, "scalar"},
        {"p7_blockperm", w56::kOk, "scalar"},
        {"p8_flip_sphere", w56::kOk, "flip"},
        {"p9_adjacent_conflict", w56::kOk, "scalar"},
        {"c1_mobius_fail", w56::kFailOrientationNonorientable, "control"},
        {"c2_incidence_fail", w56::kFailOrientationIncidenceGt2, "control"},
        {"c3_zero_evidence_fail", w56::kFailOrientationZeroEvidence, "control"},
        {"c4_extract_budget_fail", w56::kFailExtraction, "control"},
        {"c5_orient_budget_fail", w56::kFailBudget, "control"},
        {"c6_unsorted_blocks", w56::kFailBlocksUnsorted, "control"},
        {"c7_duplicate_blocks", w56::kFailBlocksDuplicate, "control"},
        {"c8_zero_area_float_only", w56::kFailGeometryZeroArea, "control"},
        {"c9_zero_area_collinear", w56::kFailGeometryZeroArea, "control"},
        {"c10_exact_grid_hit", w56::kFailGeometryZeroArea, "control"},
        {"c11_q2_regression_torus", w56::kFailGeometryZeroArea, "control"},
        {"c12_nonfinite_geometry", w56::kFailGeometryNonfinite, "control"},
        {"c13_block_voxel_count", w56::kFailBlocksInvalid, "control"},
    };
    return table;
}

bool writeManifest(const std::filesystem::path& path)
{
    std::ofstream os(path, std::ios::binary);
    if (!os) return false;
    os << "{\n  \"version\": 1,\n  \"fixtures\": [";
    const auto& table = fixtures();
    for (std::size_t i = 0; i < table.size(); ++i) {
        os << (i == 0 ? "\n" : ",\n");
        os << "    {\"name\": \"" << table[i].name << "\", \"expected\": \"" << table[i].expected << "\"}";
    }
    os << "\n  ]\n}\n";
    os.close();
    return static_cast<bool>(os);
}

std::string jsonEscape(const std::string& s)
{
    std::string out;
    for (char ch : s) {
        if (ch == '"' || ch == '\\') { out += '\\'; out += ch; }
        else if (ch == '\n') out += "\\n";
        else out += ch;
    }
    return out;
}

std::string fmtNum(double v)
{
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return buf;
}

struct ExtraReport {
    long long scrambledCount = -1;
    long long misBeforeScrambled = -1;
    int restoredEqual = -1;
};

void writeReport(const std::filesystem::path& path, const std::string& name, const w56::Result& r,
                 const arcmesh::MeshAudit* auditBefore, const ExtraReport& extra = {})
{
    std::ofstream os(path);
    if (!os) return;
    os << "{\n";
    os << "  \"name\": \"" << name << "\",\n";
    os << "  \"ok\": " << (r.ok ? "true" : "false") << ",\n";
    os << "  \"code\": \"" << jsonEscape(r.code) << "\",\n";
    os << "  \"message\": \"" << jsonEscape(r.message) << "\",\n";
    os << "  \"oriented\": " << (r.oriented ? "true" : "false") << ",\n";
    os << "  \"faces\": " << (r.ok ? r.mesh.triangles.size() : 0) << ",\n";
    os << "  \"budgetEstimateUpperBound\": " << r.budgetEstimateUpperBound << ",\n";
    os << "  \"orientExtraBytesBudget\": " << r.orientExtraBytesBudget << ",\n";
    os << "  \"extraBytesEstimate\": " << r.diag.extraBytesEstimate << ",\n";
    os << "  \"patches\": " << r.diag.patchList.size() << ",\n";
    os << "  \"initiallyMisoriented\": " << r.diag.initiallyMisoriented << ",\n";
    os << "  \"flippedFaces\": " << r.diag.flippedFaces << ",\n";
    os << "  \"storedDisagreeFaces\": " << r.diag.storedDisagreeFaces << ",\n";
    os << "  \"degenerateFaces\": " << r.diag.degenerateFaces << ",\n";
    os << "  \"sharpFoldEdgesGt90\": " << r.diag.sharpFoldEdgesGt90 << ",\n";
    os << "  \"totalArea\": " << fmtNum(r.diag.totalArea) << ",\n";
    os << "  \"geometryCode\": \"" << jsonEscape(r.geometry.code) << "\",\n";
    os << "  \"geometryZeroAreaFaces\": " << r.geometry.zeroAreaFaces << ",\n";
    os << "  \"geometryDuplicateGroups\": " << r.geometry.duplicatePositionGroups << ",\n";
    os << "  \"geometryDuplicateExtra\": " << r.geometry.duplicateExtraVertices << ",\n";
    os << "  \"geometryMinNonzeroCrossNorm\": "
       << fmtNum(static_cast<double>(r.geometry.minNonzeroCrossNorm)) << ",\n";
    os << "  \"geometryFirstZeroFaces\": [";
    for (std::size_t i = 0; i < r.geometry.firstZeroFaces.size(); ++i)
        os << (i == 0 ? "" : ",") << r.geometry.firstZeroFaces[i];
    os << "],\n";
    if (auditBefore != nullptr) {
        os << "  \"misorientedBefore\": " << auditBefore->misorientedEdges << ",\n";
        os << "  \"boundaryBefore\": " << auditBefore->boundaryEdges << ",\n";
    }
    if (extra.scrambledCount >= 0) {
        os << "  \"scrambledCount\": " << extra.scrambledCount << ",\n";
        os << "  \"misBeforeScrambled\": " << extra.misBeforeScrambled << ",\n";
        os << "  \"restoredEqual\": " << (extra.restoredEqual == 1 ? "true" : "false") << ",\n";
    }
    os << "  \"peakWorkingSetBytes\": " << peakWorkingSetBytes() << "\n";
    os << "}\n";
}

arcmesh::Mesh stagedOrient(const arcmesh::Mesh& extracted, bool& solverOk)
{
    const w54::SolveResult solved = w54::solveOrientation(w56::toFloatMesh(extracted));
    solverOk = solved.ok;
    arcmesh::Mesh out = extracted;
    if (solved.ok) {
        for (std::size_t f = 0; f < out.triangles.size(); ++f)
            if (solved.flip[f]) std::swap(out.triangles[f][1], out.triangles[f][2]);
    }
    return out;
}

w56::Options enabledOptions(std::uint64_t orientBudget)
{
    w56::Options o;
    o.extract.conflictLocalTriangulation = true;
    o.orientEnabled = true;
    o.orientExtraBytesBudget = orientBudget;
    return o;
}
w56::Options disabledOptions()
{
    w56::Options o;
    o.extract.conflictLocalTriangulation = true;
    o.orientEnabled = false;
    return o;
}

constexpr std::uint64_t kProspectiveOrientBudget = 1ULL << 30;

bool writeDirect(const std::filesystem::path& path, const arcmesh::Mesh& mesh, std::string& err)
{
    try { arcmesh::writePly(path, mesh); return true; }
    catch (const std::exception& e) { err = e.what(); return false; }
}

bool runSuccessField(const std::string& name, const arcmesh::FusionResult& field,
                     const std::filesystem::path& outDir)
{
    const auto t0 = std::chrono::steady_clock::now();
    arcmesh::MarchingCubesOptions candidate;
    candidate.conflictLocalTriangulation = true;
    arcmesh::Mesh extracted = arcmesh::extractSurface(field, candidate);
    const arcmesh::MeshAudit auditBefore = arcmesh::auditMesh(extracted);

    const w56::Result disabled = w56::combine(field, disabledOptions());
    const auto t1 = std::chrono::steady_clock::now();
    const w56::Result combined = w56::combine(field, enabledOptions(kProspectiveOrientBudget));
    const auto t2 = std::chrono::steady_clock::now();
    const double combinedMs = std::chrono::duration<double, std::milli>(t2 - t1).count();

    bool stagedOk = false;
    const arcmesh::Mesh staged = stagedOrient(extracted, stagedOk);
    const bool stagedEqual = combined.ok && stagedOk &&
                             staged.triangles == combined.mesh.triangles &&
                             staged.vertices.size() == combined.mesh.vertices.size();
    const w56::Result rerun = w56::combine(field, enabledOptions(kProspectiveOrientBudget));
    arcmesh::MeshAudit auditAfter;
    if (combined.ok) auditAfter = arcmesh::auditMesh(combined.mesh);

    std::string err;
    const bool wExtracted = writeDirect(outDir / (name + "_extracted.ply"), extracted, err);
    const bool wDisabled = disabled.ok && w56::writeMeshAtomic(outDir / (name + "_disabled.ply"), disabled.mesh, err);
    const bool wCombined = combined.ok && w56::writeMeshAtomic(outDir / (name + "_combined.ply"), combined.mesh, err);
    const bool wStaged = stagedOk && writeDirect(outDir / (name + "_staged.ply"), staged, err);
    const bool wRerun = rerun.ok && w56::writeMeshAtomic(outDir / (name + "_combined_rerun.ply"), rerun.mesh, err);

    writeReport(outDir / (name + "_combined_report.json"), name, combined, &auditBefore);
    writeReport(outDir / (name + "_disabled_report.json"), name + "_disabled", disabled, &auditBefore);

    const auto t3 = std::chrono::steady_clock::now();
    const double wallMs = std::chrono::duration<double, std::milli>(t3 - t0).count();
    std::cout << "SUMMARY field=" << name
              << " code=" << combined.code
              << " disabledCode=" << disabled.code
              << " geometryCode=" << combined.geometry.code
              << " geomZeroArea=" << combined.geometry.zeroAreaFaces
              << " geomDupGroups=" << combined.geometry.duplicatePositionGroups
              << " wroteExtracted=" << (wExtracted ? 1 : 0)
              << " wroteDisabled=" << (wDisabled ? 1 : 0)
              << " wroteCombined=" << (wCombined ? 1 : 0)
              << " wroteStaged=" << (wStaged ? 1 : 0)
              << " wroteRerun=" << (wRerun ? 1 : 0)
              << " stagedEqual=" << (stagedEqual ? 1 : 0)
              << " V=" << extracted.vertices.size()
              << " F=" << extracted.triangles.size()
              << " boundaryBefore=" << auditBefore.boundaryEdges
              << " boundaryAfter=" << (combined.ok ? auditAfter.boundaryEdges : 0)
              << " misBefore=" << auditBefore.misorientedEdges
              << " misAfter=" << (combined.ok ? auditAfter.misorientedEdges : 0)
              << " nonmanBefore=" << auditBefore.nonManifoldEdges
              << " nonmanAfter=" << (combined.ok ? auditAfter.nonManifoldEdges : 0)
              << " repeatedAfter=" << (combined.ok ? auditAfter.repeatedIndexTriangles : 0)
              << " meshDegenerateStats=" << extracted.stats.degenerateTriangles
              << " conflictLoops=" << extracted.stats.conflictLoops
              << " conflictResolved=" << extracted.stats.conflictResolvedLoops
              << " patches=" << combined.diag.patchList.size()
              << " flips=" << combined.diag.flippedFaces
              << " storedDisagree=" << combined.diag.storedDisagreeFaces
              << " degenerateFaces=" << combined.diag.degenerateFaces
              << " sharpFolds=" << combined.diag.sharpFoldEdgesGt90
              << " extraBytes=" << combined.diag.extraBytesEstimate
              << " upperBound=" << combined.budgetEstimateUpperBound
              << " peakWorkingSetBytes=" << peakWorkingSetBytes()
              << " combinedMs=" << combinedMs
              << " wallMs=" << wallMs << "\n";
    if (!err.empty()) std::cout << "  WRITE_ERROR field=" << name << " err=" << err << "\n";
    return wExtracted && wDisabled && wCombined && wStaged && wRerun && disabled.ok && combined.ok;
}

bool runFlipField(const std::string& name, const arcmesh::FusionResult& field,
                  const std::filesystem::path& outDir)
{
    const auto t0 = std::chrono::steady_clock::now();
    arcmesh::MarchingCubesOptions candidate;
    candidate.conflictLocalTriangulation = true;
    const arcmesh::Mesh extracted = arcmesh::extractSurface(field, candidate);
    arcmesh::Mesh scrambled = extracted;
    long long scrambledCount = 0;
    for (std::size_t i = 0; i < scrambled.triangles.size(); ++i) {
        if ((i * 2654435761u) % 7u < 3u) {
            std::swap(scrambled.triangles[i][1], scrambled.triangles[i][2]);
            ++scrambledCount;
        }
    }
    const arcmesh::MeshAudit auditScrambled = arcmesh::auditMesh(scrambled);
    const arcmesh::MeshAudit auditBefore = arcmesh::auditMesh(extracted);

    const w56::Result disabled = w56::combine(field, disabledOptions());
    const w56::Result combined = w56::orientInMemory(scrambled, kProspectiveOrientBudget);
    const w56::Result rerun = w56::orientInMemory(scrambled, kProspectiveOrientBudget);
    const bool restoredEqual = combined.ok && combined.mesh.triangles == extracted.triangles;

    std::string err;
    const bool wExtracted = writeDirect(outDir / (name + "_extracted.ply"), extracted, err);
    const bool wScrambled = writeDirect(outDir / (name + "_scrambled.ply"), scrambled, err);
    const bool wDisabled = disabled.ok && w56::writeMeshAtomic(outDir / (name + "_disabled.ply"), disabled.mesh, err);
    const bool wCombined = combined.ok && w56::writeMeshAtomic(outDir / (name + "_combined.ply"), combined.mesh, err);
    const bool wRerun = rerun.ok && w56::writeMeshAtomic(outDir / (name + "_combined_rerun.ply"), rerun.mesh, err);

    ExtraReport extra;
    extra.scrambledCount = scrambledCount;
    extra.misBeforeScrambled = static_cast<long long>(auditScrambled.misorientedEdges);
    extra.restoredEqual = restoredEqual ? 1 : 0;
    writeReport(outDir / (name + "_combined_report.json"), name, combined, &auditBefore, extra);
    writeReport(outDir / (name + "_disabled_report.json"), name + "_disabled", disabled, &auditBefore);

    const auto t1 = std::chrono::steady_clock::now();
    std::cout << "SUMMARY field=" << name
              << " code=" << combined.code
              << " disabledCode=" << disabled.code
              << " geometryCode=" << combined.geometry.code
              << " wroteExtracted=" << (wExtracted ? 1 : 0)
              << " wroteScrambled=" << (wScrambled ? 1 : 0)
              << " wroteDisabled=" << (wDisabled ? 1 : 0)
              << " wroteCombined=" << (wCombined ? 1 : 0)
              << " wroteRerun=" << (wRerun ? 1 : 0)
              << " V=" << extracted.vertices.size()
              << " F=" << extracted.triangles.size()
              << " scrambledCount=" << scrambledCount
              << " misBeforeScrambled=" << auditScrambled.misorientedEdges
              << " flips=" << combined.diag.flippedFaces
              << " restoredEqual=" << (restoredEqual ? 1 : 0)
              << " patches=" << combined.diag.patchList.size()
              << " extraBytes=" << combined.diag.extraBytesEstimate
              << " upperBound=" << combined.budgetEstimateUpperBound
              << " peakWorkingSetBytes=" << peakWorkingSetBytes()
              << " wallMs=" << std::chrono::duration<double, std::milli>(t1 - t0).count() << "\n";
    if (!err.empty()) std::cout << "  WRITE_ERROR field=" << name << " err=" << err << "\n";
    return wExtracted && wScrambled && wDisabled && wCombined && wRerun && disabled.ok && combined.ok && restoredEqual;
}

// Analytic control meshes (through orientInMemory, same adapter).
arcmesh::Mesh mobiusMesh()
{
    arcmesh::Mesh m;
    const int N = 20;
    const double PI = 3.14159265358979323846;
    for (int i = 0; i < N; ++i) {
        const double u = 2 * PI * i / N;
        const double cu = std::cos(u), su = std::sin(u), hu = u / 2;
        const double dx = std::cos(hu) * cu, dy = std::cos(hu) * su, dz = std::sin(hu);
        m.vertices.push_back({{cu - 0.3 * dx, su - 0.3 * dy, -0.3 * dz}, {dx, dy, dz}, 1.0f});
        m.vertices.push_back({{cu + 0.3 * dx, su + 0.3 * dy, 0.3 * dz}, {dx, dy, dz}, 1.0f});
    }
    auto A = [](int i) { return static_cast<std::uint32_t>(2 * i); };
    auto B = [](int i) { return static_cast<std::uint32_t>(2 * i + 1); };
    for (int i = 0; i < N - 1; ++i) {
        m.triangles.push_back({A(i), B(i), B(i + 1)});
        m.triangles.push_back({A(i), B(i + 1), A(i + 1)});
    }
    m.triangles.push_back({A(N - 1), B(N - 1), A(0)});
    m.triangles.push_back({A(N - 1), A(0), B(0)});
    return m;
}

arcmesh::Mesh incidenceMesh()
{
    arcmesh::Mesh m;
    const double p[5][3] = {{0,0,0},{1,0,0},{0,1,0},{0,0,1},{1,1,1}};
    for (auto& q : p) m.vertices.push_back({{q[0], q[1], q[2]}, {0, 0, 1}, 1.0f});
    m.triangles = {{0,1,2},{1,0,3},{0,1,4}};
    return m;
}

arcmesh::Mesh zeroEvidenceMesh()
{
    arcmesh::Mesh m;
    const float dirs[6][3] = {{1,0,0},{-1,0,0},{0,1,0},{0,-1,0},{0,0,1},{0,0,-1}};
    for (auto& d : dirs) m.vertices.push_back({{d[0], d[1], d[2]}, {0, 0, 0}, 1.0f});
    m.triangles = {{0,2,4},{2,1,4},{1,3,4},{3,0,4},{0,5,2},{2,5,1},{1,5,3},{3,5,0}};
    return m;
}

arcmesh::Mesh floatOnlyMesh()
{
    arcmesh::Mesh m;
    const double e = 1.0 + std::ldexp(1.0, -30);
    m.vertices = {{{1.0, 0, 0}, {0, 0, 1}, 1.0f}, {{e, 0, 0}, {0, 0, 1}, 1.0f},
                  {{2.0, 1.0, 0}, {0, 0, 1}, 1.0f}, {{1.0, 1.0, 1.0}, {0, 0, 1}, 1.0f}};
    m.triangles = {{0, 1, 2}, {0, 2, 3}, {1, 2, 3}};
    return m;
}

arcmesh::Mesh collinearMesh()
{
    arcmesh::Mesh m;
    m.vertices = {{{0, 0, 0}, {0, 0, 1}, 1.0f}, {{1, 0, 0}, {0, 0, 1}, 1.0f},
                  {{2, 0, 0}, {0, 0, 1}, 1.0f}, {{0, 1, 0}, {0, 0, 1}, 1.0f}};
    m.triangles = {{0, 1, 2}, {0, 1, 3}};
    return m;
}

arcmesh::Mesh nonfiniteMesh()
{
    arcmesh::Mesh m = mobiusMesh();
    m.vertices[0].position.x = std::numeric_limits<double>::quiet_NaN();
    return m;
}

const char* kSentinel = "W56-SENTINEL-DO-NOT-REPLACE\n";

bool runControl(const std::string& name, const std::function<w56::Result()>& factory,
                const std::filesystem::path& outDir)
{
    const std::filesystem::path dest = outDir / (name + "_combined.ply");
    {
        std::ofstream os(dest, std::ios::binary);
        os << kSentinel;
    }
    const w56::Result r = factory();
    writeReport(outDir / (name + "_report.json"), name, r, nullptr);
    std::string after;
    {
        std::ifstream is(dest, std::ios::binary);
        after.assign(std::istreambuf_iterator<char>(is), std::istreambuf_iterator<char>());
    }
    const bool sentinelOk = (after == kSentinel) && !std::filesystem::exists(dest.string() + ".w56tmp");
    std::cout << "CONTROL name=" << name << " code=" << r.code
              << " ok=" << (r.ok ? 1 : 0)
              << " meshFaces=" << r.mesh.triangles.size()
              << " sentinelOk=" << (sentinelOk ? 1 : 0)
              << " geometryCode=" << r.geometry.code
              << " message=" << r.message << "\n";
    return !r.ok && r.mesh.triangles.empty() && sentinelOk;
}

} // namespace

int main(int argc, char** argv)
{
    if (argc != 3) {
        std::cerr << "usage: w56_prospective <gen|run> <workDir>\n";
        return 2;
    }
    const std::string mode = argv[1];
    const std::filesystem::path outDir = argv[2];
    std::filesystem::create_directories(outDir);

    if (mode == "gen") {
        if (!writeManifest(outDir / "manifest.json")) {
            std::cerr << "cannot write manifest\n";
            return 2;
        }
        for (const auto& f : fixtures()) {
            std::cout << "FIXTURE name=" << f.name << " expected=" << f.expected << " kind=" << f.kind << "\n";
        }
        std::cout << "GEN DONE\n";
        return 0;
    }
    if (mode != "run") {
        std::cerr << "bad mode\n";
        return 2;
    }

    bool allReports = true;

    // p1: fresh sphere.
    allReports &= runSuccessField("p1_sphere", p1Field(), outDir);
    // p2: fresh Y-axis torus.
    {
        arcmesh::SampleOptions so;
        so.voxelSize = 0.044;
        const auto field = arcmesh::sampleField(arcmesh::torusField({0.09, 0.13, -0.06}, 0.52, 0.21),
                                                arcmesh::centeredWindow({0.09, 0.13, -0.06}, 60, 0.044), so);
        allReports &= runSuccessField("p2_torus_y", field, outDir);
    }
    // p3: cavity shell.
    {
        auto shell = [](double x, double y, double z) {
            const double dx = x + 0.08, dy = y - 0.04, dz = z - 0.11;
            const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
            return std::max(r - 0.84, 0.40 - r);
        };
        arcmesh::SampleOptions so;
        so.voxelSize = 0.047;
        const auto field = arcmesh::sampleField(shell, arcmesh::centeredWindow({-0.08, 0.04, 0.11}, 56, 0.047), so);
        allReports &= runSuccessField("p3_cavity", field, outDir);
    }
    // p4: open sheet (masked paraboloid).
    {
        auto sheet = [](double x, double y, double z) { return z - 0.3 * (x * x + y * y); };
        auto known = [](double x, double y, double) { return std::abs(x) <= 0.58 && std::abs(y) <= 0.58; };
        arcmesh::SampleOptions so;
        so.voxelSize = 0.047;
        const auto field = arcmesh::sampleField(sheet, arcmesh::centeredWindow({0, 0, 0}, 46, 0.047), so, known);
        allReports &= runSuccessField("p4_open_sheet", field, outDir);
    }
    // p5: sheet with rectangular support hole (gap with interior boundary).
    {
        auto sheet = [](double x, double y, double z) { return z - 0.3 * (x * x + y * y); };
        auto known = [](double x, double y, double) {
            return std::abs(x) <= 0.62 && std::abs(y) <= 0.62 && !(std::abs(x) < 0.18 && std::abs(y) < 0.14);
        };
        arcmesh::SampleOptions so;
        so.voxelSize = 0.05;
        const auto field = arcmesh::sampleField(sheet, arcmesh::centeredWindow({0, 0, 0}, 48, 0.05), so, known);
        allReports &= runSuccessField("p5_gap_sheet", field, outDir);
    }
    // p6: separated small piece.
    {
        auto two = [](double x, double y, double z) {
            const double d1 = std::sqrt((x - 0.5) * (x - 0.5) + (y - 0.12) * (y - 0.12) + (z + 0.2) * (z + 0.2)) - 0.55;
            const double d2 = std::sqrt((x + 0.62) * (x + 0.62) + (y + 0.3) * (y + 0.3) + (z - 0.25) * (z - 0.25)) - 0.12;
            return d1 < d2 ? d1 : d2;
        };
        arcmesh::SampleOptions so;
        so.voxelSize = 0.043;
        const auto field = arcmesh::sampleField(two, arcmesh::centeredWindow({0, 0, 0}, 64, 0.043), so);
        allReports &= runSuccessField("p6_small_piece", field, outDir);
    }
    // p7: positive block permutation (shuffle construction, canonical sort).
    {
        arcmesh::SampleOptions so;
        so.voxelSize = 0.05;
        so.blockSize = 5;
        const auto orig = arcmesh::sampleField(arcmesh::sphereField({-0.17, 0.09, 0.04}, 0.69),
                                               arcmesh::centeredWindow({-0.17, 0.09, 0.04}, 52, 0.05), so);
        auto shuffled = orig;
        std::reverse(shuffled.blocks.begin(), shuffled.blocks.end());
        if (shuffled.blocks.size() > 17)
            std::rotate(shuffled.blocks.begin(), shuffled.blocks.begin() + 17, shuffled.blocks.end());
        const bool wasUnsorted = !w56::validateBlocks(shuffled).ok;
        std::sort(shuffled.blocks.begin(), shuffled.blocks.end(),
                  [](const arcmesh::FusionBlock& a, const arcmesh::FusionBlock& b) { return a.key < b.key; });
        bool restoredKeys = shuffled.blocks.size() == orig.blocks.size();
        if (restoredKeys) {
            for (std::size_t i = 0; i < orig.blocks.size(); ++i)
                if (!(shuffled.blocks[i].key.x == orig.blocks[i].key.x &&
                      shuffled.blocks[i].key.y == orig.blocks[i].key.y &&
                      shuffled.blocks[i].key.z == orig.blocks[i].key.z)) restoredKeys = false;
        }
        const w56::Result origCombined = w56::combine(orig, enabledOptions(kProspectiveOrientBudget));
        const w56::Result sortedCombined = w56::combine(shuffled, enabledOptions(kProspectiveOrientBudget));
        bool combinedEqual = origCombined.ok && sortedCombined.ok &&
                             origCombined.mesh.triangles == sortedCombined.mesh.triangles &&
                             origCombined.mesh.vertices.size() == sortedCombined.mesh.vertices.size();
        if (combinedEqual) {
            for (std::size_t i = 0; i < origCombined.mesh.vertices.size(); ++i) {
                const auto& pa = origCombined.mesh.vertices[i].position;
                const auto& pb = sortedCombined.mesh.vertices[i].position;
                if (pa.x != pb.x || pa.y != pb.y || pa.z != pb.z) { combinedEqual = false; break; }
            }
        }
        {
            std::ofstream os(outDir / "p7_blockperm_check.json");
            os << "{\n  \"name\": \"p7_blockperm\",\n"
               << "  \"shuffled_was_unsorted\": " << (wasUnsorted ? "true" : "false") << ",\n"
               << "  \"restored_keys_equal\": " << (restoredKeys ? "true" : "false") << ",\n"
               << "  \"combined_equal_original\": " << (combinedEqual ? "true" : "false") << ",\n"
               << "  \"blocks\": " << orig.blocks.size() << "\n}\n";
        }
        std::cout << "BLOCKPERM shuffledWasUnsorted=" << (wasUnsorted ? 1 : 0)
                  << " restoredKeys=" << (restoredKeys ? 1 : 0)
                  << " combinedEqualOriginal=" << (combinedEqual ? 1 : 0)
                  << " blocks=" << orig.blocks.size() << "\n";
        allReports &= runSuccessField("p7_blockperm", shuffled, outDir);
    }
    // p8: flip case (scrambled winding of a fresh sphere extraction).
    {
        arcmesh::SampleOptions so;
        so.voxelSize = 0.052;
        const auto field = arcmesh::sampleField(arcmesh::sphereField({0.31, 0.18, -0.09}, 0.62),
                                                arcmesh::centeredWindow({0.31, 0.18, -0.09}, 50, 0.052), so);
        allReports &= runFlipField("p8_flip_sphere", field, outDir);
    }
    // p9: adjacent conflict pair under fresh transform.
    allReports &= runSuccessField("p9_adjacent_conflict", p9Field(), outDir);

    // Controls c1-c13 (sentinel pre-placed; must refuse precisely, no output).
    allReports &= runControl("c1_mobius_fail",
        [] { return w56::orientInMemory(mobiusMesh(), kProspectiveOrientBudget); }, outDir);
    allReports &= runControl("c2_incidence_fail",
        [] { return w56::orientInMemory(incidenceMesh(), kProspectiveOrientBudget); }, outDir);
    allReports &= runControl("c3_zero_evidence_fail",
        [] { return w56::orientInMemory(zeroEvidenceMesh(), kProspectiveOrientBudget); }, outDir);
    allReports &= runControl("c4_extract_budget_fail", [] {
        w56::Options o = enabledOptions(kProspectiveOrientBudget);
        o.extract.conflictSearchBudget = 0;
        return w56::combine(p9Field(), o);
    }, outDir);
    allReports &= runControl("c5_orient_budget_fail",
        [] { return w56::combine(p1Field(), enabledOptions(1)); }, outDir);
    allReports &= runControl("c6_unsorted_blocks", [] {
        auto f = p1Field();
        std::reverse(f.blocks.begin(), f.blocks.end());
        return w56::combine(f, enabledOptions(kProspectiveOrientBudget));
    }, outDir);
    allReports &= runControl("c7_duplicate_blocks", [] {
        auto f = p1Field();
        f.blocks.insert(f.blocks.begin() + 1, f.blocks[0]);
        return w56::combine(f, enabledOptions(kProspectiveOrientBudget));
    }, outDir);
    allReports &= runControl("c8_zero_area_float_only",
        [] { return w56::orientInMemory(floatOnlyMesh(), kProspectiveOrientBudget); }, outDir);
    allReports &= runControl("c9_zero_area_collinear",
        [] { return w56::orientInMemory(collinearMesh(), kProspectiveOrientBudget); }, outDir);
    allReports &= runControl("c10_exact_grid_hit",
        [] { return w56::combine(exactHitField(), enabledOptions(kProspectiveOrientBudget)); }, outDir);
    allReports &= runControl("c11_q2_regression_torus",
        [] { return w56::combine(q2Field(), enabledOptions(kProspectiveOrientBudget)); }, outDir);
    allReports &= runControl("c12_nonfinite_geometry",
        [] { return w56::orientInMemory(nonfiniteMesh(), kProspectiveOrientBudget); }, outDir);
    allReports &= runControl("c13_block_voxel_count", [] {
        auto f = p1Field();
        if (!f.blocks.empty()) f.blocks[0].voxels.pop_back();
        return w56::combine(f, enabledOptions(kProspectiveOrientBudget));
    }, outDir);

    std::cout << "RUN DONE allReports=" << (allReports ? 1 : 0)
              << " peakWorkingSetBytes=" << peakWorkingSetBytes() << "\n";
    return allReports ? 0 : 2;
}
