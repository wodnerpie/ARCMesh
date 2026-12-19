// W55 prospective generator/runner (evaluation only, frozen before the
// single prospective run; see D:/ARCMesh/W55-combined-20261212/PREREGISTRATION.md).
//
// Modes:
//   w55_prospective gen <workDir>
//       Writes <workDir>/manifest.json (strict JSON fixture contract,
//       canonical W55 tokens from w55_adapter.hpp) and prints FIXTURE lines.
//       No measurement happens in this mode; w55_evaluate.py preflights the
//       manifest against its frozen expectation BEFORE invoking `run`.
//   w55_prospective run <workDir>
//       Rebuilds the same frozen synthetic scalar fields deterministically,
//       then per success field runs, all in memory (no PLY between stages):
//         (a) direct W53-candidate extraction        -> <name>_extracted.ply
//         (b) W55 adapter, orientation disabled      -> <name>_disabled.ply
//         (c) W55 adapter, orientation enabled       -> <name>_combined.ply (atomic)
//         (d) independent staged comparator: candidate extraction ->
//             float32 view -> W54 solver -> flips   -> <name>_staged.ply
//         (e) determinism rerun of (c)               -> <name>_combined_rerun.ply
//       plus analytic failure controls through the same adapter entry
//       points (reports only; no output PLY is created for failures).
//       Prints one SUMMARY line per success field and one CONTROL line per
//       failure control. Exit 0 iff every arm produced its report.
#include "w55_adapter.hpp"

#include "geometry/analytic_field.h"
#include "geometry/mesh_audit.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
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

struct VoxelValue {
    std::int64_t x, y, z;
    double v;
};

arcmesh::FusionResult buildField(const std::vector<VoxelValue>& voxels, int blockSize)
{
    arcmesh::FusionResult field;
    field.voxelSize = 1.0;
    field.blockSize = static_cast<std::uint32_t>(blockSize);
    field.truncation = 3.0;
    std::map<std::array<std::int64_t, 3>, arcmesh::FusionBlock> blocks;
    const std::int64_t b = blockSize;
    for (const auto& voxel : voxels) {
        const std::array<std::int64_t, 3> key{floorDiv(voxel.x, b), floorDiv(voxel.y, b),
                                              floorDiv(voxel.z, b)};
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
        for (int i = 0; i < 3; ++i) {
            dst[perm[static_cast<std::size_t>(i)]] =
                flip[static_cast<std::size_t>(i)] ? maxAxis[i] - src[i] : src[i];
        }
        out.push_back({dst[0], dst[1], dst[2], v.v});
    }
    return out;
}

// Adjacent-infeasible voxel pair (same two-cell values as the W53 fixture;
// the prospective transform below is fresh: perm (1,2,0), flip source axis 1,
// different from the W53 p6 transform (2,0,1)/flips(0,2)).
std::vector<VoxelValue> adjacentInfeasibleVoxels()
{
    return {
        {0, 0, 0, 1.4777194847734136},  {0, 0, 1, -1.1085268928267542},
        {0, 1, 0, -1.238831655217267},  {0, 1, 1, -1.3881434650124307},
        {1, 0, 0, -0.6731226289419825}, {1, 0, 1, 1.3837750688784998},
        {1, 1, 0, 0.6498807813298736},  {1, 1, 1, -1.4434618250757174},
        {2, 0, 0, 0.836152279707909},   {2, 0, 1, -0.9792525998701621},
        {2, 1, 0, -0.06415935254932915},{2, 1, 1, -0.542148126319999},
    };
}

struct FixtureDef {
    const char* name;
    const char* expected; // canonical W55 token
    const char* kind;     // scalar | control
};

const std::vector<FixtureDef>& fixtures()
{
    static const std::vector<FixtureDef> table = {
        {"q1_sphere", w55::kOk, "scalar"},
        {"q2_torus", w55::kOk, "scalar"},
        {"q3_cavity", w55::kOk, "scalar"},
        {"q4_open_sheet", w55::kOk, "scalar"},
        {"q5_small_piece", w55::kOk, "scalar"},
        {"q6_adjacent_conflict", w55::kOk, "scalar"},
        {"q7_blockperm", w55::kOk, "scalar"},
        {"f1_mobius_fail", w55::kFailOrientationNonorientable, "control"},
        {"f2_incidence_fail", w55::kFailOrientationIncidenceGt2, "control"},
        {"f3_zero_evidence_fail", w55::kFailOrientationZeroEvidence, "control"},
        {"f4_extract_budget_fail", w55::kFailExtraction, "control"},
        {"f5_orient_budget_fail", w55::kFailBudget, "control"},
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

void writeReport(const std::filesystem::path& path, const std::string& name, const w55::Result& r,
                 const arcmesh::MeshAudit* auditBefore)
{
    std::ofstream os(path);
    if (!os) return;
    auto num = [](double v) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.17g", v);
        return std::string(buf);
    };
    os << "{\n";
    os << "  \"name\": \"" << name << "\",\n";
    os << "  \"ok\": " << (r.ok ? "true" : "false") << ",\n";
    os << "  \"code\": \"" << r.code << "\",\n";
    os << "  \"message\": \"" << r.message << "\",\n";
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
    os << "  \"totalArea\": " << num(r.diag.totalArea) << ",\n";
    if (auditBefore != nullptr) {
        os << "  \"misorientedBefore\": " << auditBefore->misorientedEdges << ",\n";
        os << "  \"boundaryBefore\": " << auditBefore->boundaryEdges << ",\n";
    }
    os << "  \"peakWorkingSetBytes\": " << peakWorkingSetBytes() << "\n";
    os << "}\n";
}

// Staged comparator (test harness only; the combined path never uses PLY):
// float32 view -> W54 solver -> flip bits applied to a copy of the mesh.
arcmesh::Mesh stagedOrient(const arcmesh::Mesh& extracted, bool& solverOk)
{
    const w54::InputMesh fm = w55::toFloatMesh(extracted);
    w54::SolveResult solved = w54::solveOrientation(fm);
    solverOk = solved.ok;
    arcmesh::Mesh out = extracted;
    if (solved.ok) {
        for (std::size_t f = 0; f < out.triangles.size(); ++f) {
            if (solved.flip[f]) std::swap(out.triangles[f][1], out.triangles[f][2]);
        }
    }
    return out;
}

w55::Options enabledOptions(std::uint64_t orientBudget)
{
    w55::Options o;
    o.extract.conflictLocalTriangulation = true;
    o.orientEnabled = true;
    o.orientExtraBytesBudget = orientBudget;
    return o;
}

constexpr std::uint64_t kProspectiveOrientBudget = 1ULL << 30; // 1 GiB logical bound

bool runSuccessField(const std::string& name, const arcmesh::FusionResult& field,
                     const std::filesystem::path& outDir)
{
    const auto t0 = std::chrono::steady_clock::now();
    arcmesh::MarchingCubesOptions candidate;
    candidate.conflictLocalTriangulation = true;
    arcmesh::Mesh extracted = arcmesh::extractSurface(field, candidate);
    const arcmesh::MeshAudit auditBefore = arcmesh::auditMesh(extracted);

    w55::Options disOpt;
    disOpt.extract = candidate;
    disOpt.orientEnabled = false;
    const w55::Result disabled = w55::combine(field, disOpt);

    const auto t1 = std::chrono::steady_clock::now();
    const w55::Result combined = w55::combine(field, enabledOptions(kProspectiveOrientBudget));
    const auto t2 = std::chrono::steady_clock::now();
    const double combinedMs = std::chrono::duration<double, std::milli>(t2 - t1).count();

    bool stagedOk = false;
    const arcmesh::Mesh staged = stagedOrient(extracted, stagedOk);
    const bool stagedEqual = combined.ok && stagedOk &&
                             staged.triangles == combined.mesh.triangles &&
                             staged.vertices.size() == combined.mesh.vertices.size();

    const w55::Result rerun = w55::combine(field, enabledOptions(kProspectiveOrientBudget));

    arcmesh::MeshAudit auditAfter;
    if (combined.ok) auditAfter = arcmesh::auditMesh(combined.mesh);

    std::string err;
    const bool wExtracted = [&] {
        try { arcmesh::writePly(outDir / (name + "_extracted.ply"), extracted); return true; }
        catch (const std::exception& e) { err = e.what(); return false; }
    }();
    const bool wDisabled = disabled.ok && w55::writeMeshAtomic(outDir / (name + "_disabled.ply"), disabled.mesh, err);
    const bool wCombined = combined.ok && w55::writeMeshAtomic(outDir / (name + "_combined.ply"), combined.mesh, err);
    const bool wStaged = stagedOk && w55::writeMeshAtomic(outDir / (name + "_staged.ply"), staged, err);
    const bool wRerun = rerun.ok && w55::writeMeshAtomic(outDir / (name + "_combined_rerun.ply"), rerun.mesh, err);

    writeReport(outDir / (name + "_combined_report.json"), name, combined, &auditBefore);
    writeReport(outDir / (name + "_disabled_report.json"), name + "_disabled", disabled, &auditBefore);

    const auto t3 = std::chrono::steady_clock::now();
    const double wallMs = std::chrono::duration<double, std::milli>(t3 - t0).count();
    std::cout << "SUMMARY field=" << name
              << " code=" << combined.code
              << " disabledCode=" << disabled.code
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

// Analytic failure-control meshes (through orientInMemory, same adapter).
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

bool runControl(const std::string& name, const w55::Result& r, const std::filesystem::path& outDir)
{
    writeReport(outDir / (name + "_report.json"), name, r, nullptr);
    std::cout << "CONTROL name=" << name << " code=" << r.code
              << " ok=" << (r.ok ? 1 : 0)
              << " meshFaces=" << r.mesh.triangles.size()
              << " message=" << r.message << "\n";
    // Caller-visible contract: reports are produced for every control;
    // output PLYs are created only by the evaluator-observed success arms.
    return r.code.find("W55_FAIL") == 0 && !r.ok && r.mesh.triangles.empty();
}

arcmesh::FusionResult q6Field()
{
    return buildField(transformVoxels(adjacentInfeasibleVoxels(), {1, 2, 0}, {false, true, false}), 4);
}

} // namespace

int main(int argc, char** argv)
{
    if (argc != 3) {
        std::cerr << "usage: w55_prospective <gen|run> <workDir>\n";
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

    // q1: fresh smooth sphere (offset centre, fresh resolution/radius).
    {
        arcmesh::SampleOptions so;
        so.voxelSize = 0.055;
        const auto field = arcmesh::sampleField(arcmesh::sphereField({0.1, -0.05, 0.02}, 0.82),
                                                arcmesh::centeredWindow({0.1, -0.05, 0.02}, 54, 0.055), so);
        allReports &= runSuccessField("q1_sphere", field, outDir);
    }
    // q2: fresh torus.
    {
        arcmesh::SampleOptions so;
        so.voxelSize = 0.048;
        const auto field = arcmesh::sampleField(arcmesh::torusField({-0.05, 0.08, 0.0}, 0.58, 0.23),
                                                arcmesh::centeredWindow({-0.05, 0.08, 0.0}, 62, 0.048), so);
        allReports &= runSuccessField("q2_torus", field, outDir);
    }
    // q3: cavity (spherical shell: outer + inner cavity surfaces).
    {
        auto shell = [](double x, double y, double z) {
            const double dx = x - 0.05, dy = y + 0.02, dz = z - 0.03;
            const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
            const double outer = r - 0.88;
            const double inner = 0.42 - r;
            return outer > inner ? outer : inner;
        };
        arcmesh::SampleOptions so;
        so.voxelSize = 0.045;
        const auto field = arcmesh::sampleField(shell, arcmesh::centeredWindow({0.05, -0.02, 0.03}, 58, 0.045), so);
        allReports &= runSuccessField("q3_cavity", field, outDir);
    }
    // q4: open sheet (paraboloid with support restricted to a square window).
    {
        auto sheet = [](double x, double y, double z) { return z - 0.3 * (x * x + y * y); };
        auto known = [](double x, double y, double) { return std::abs(x) <= 0.62 && std::abs(y) <= 0.62; };
        arcmesh::SampleOptions so;
        so.voxelSize = 0.05;
        const auto field = arcmesh::sampleField(sheet, arcmesh::centeredWindow({0, 0, 0}, 48, 0.05), so, known);
        allReports &= runSuccessField("q4_open_sheet", field, outDir);
    }
    // q5: separated small piece (large sphere + tiny distant sphere).
    {
        auto two = [](double x, double y, double z) {
            const double d1 = std::sqrt((x + 0.55) * (x + 0.55) + y * y + z * z) - 0.58;
            const double dx = x - 0.72, dy = y - 0.28, dz = z - 0.05;
            const double d2 = std::sqrt(dx * dx + dy * dy + dz * dz) - 0.13;
            return d1 < d2 ? d1 : d2;
        };
        arcmesh::SampleOptions so;
        so.voxelSize = 0.042;
        const auto field = arcmesh::sampleField(two, arcmesh::centeredWindow({0.05, 0.1, 0.0}, 66, 0.042), so);
        allReports &= runSuccessField("q5_small_piece", field, outDir);
    }
    // q6: adjacent conflict pair under a fresh orthogonal transform.
    allReports &= runSuccessField("q6_adjacent_conflict", q6Field(), outDir);
    // q7: q1 sphere resampled at blockSize 3 with reversed block order.
    {
        arcmesh::SampleOptions so;
        so.voxelSize = 0.055;
        so.blockSize = 3;
        auto field = arcmesh::sampleField(arcmesh::sphereField({0.1, -0.05, 0.02}, 0.82),
                                          arcmesh::centeredWindow({0.1, -0.05, 0.02}, 54, 0.055), so);
        std::reverse(field.blocks.begin(), field.blocks.end());
        allReports &= runSuccessField("q7_blockperm", field, outDir);
    }

    // Analytic failure controls (same adapter; reports only, no PLY output).
    allReports &= runControl("f1_mobius_fail", w55::orientInMemory(mobiusMesh(), kProspectiveOrientBudget), outDir);
    allReports &= runControl("f2_incidence_fail", w55::orientInMemory(incidenceMesh(), kProspectiveOrientBudget), outDir);
    allReports &= runControl("f3_zero_evidence_fail", w55::orientInMemory(zeroEvidenceMesh(), kProspectiveOrientBudget), outDir);
    {
        w55::Options o = enabledOptions(kProspectiveOrientBudget);
        o.extract.conflictSearchBudget = 0;
        allReports &= runControl("f4_extract_budget_fail", w55::combine(q6Field(), o), outDir);
    }
    {
        arcmesh::SampleOptions so;
        so.voxelSize = 0.055;
        const auto field = arcmesh::sampleField(arcmesh::sphereField({0.1, -0.05, 0.02}, 0.82),
                                                arcmesh::centeredWindow({0.1, -0.05, 0.02}, 54, 0.055), so);
        allReports &= runControl("f5_orient_budget_fail", w55::combine(field, enabledOptions(1)), outDir);
    }

    std::cout << "RUN DONE allReports=" << (allReports ? 1 : 0)
              << " peakWorkingSetBytes=" << peakWorkingSetBytes() << "\n";
    return allReports ? 0 : 2;
}
