// W57 bounded-runner dev tests (evaluation only, pre-freeze).
// Usage: w57_tests <workDirUnderBuild>  (all file writes stay under workDir)
// Exit 0 iff every check passes. Covers: SHA-256 known-answer vectors,
// Job Object create/assign/limit/raise mechanics, sampler peaks, forced
// extraction-stage and orientation-stage cap refusals (graceful, empty
// mesh), generous-cap parity vs unbounded and vs w56::combine, preserved
// W56 fail-closed codes (geometry gate, invalid config), atomic-write
// sentinel behaviour under the bounded writer, and determinism.
#include "w57_bounded.hpp"
#include "w57_sha256.hpp"

#include "geometry/analytic_field.h"
#include "geometry/mesh_audit.h"

#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

int failures = 0;
int checks = 0;
void check(bool ok, const std::string& label)
{
    ++checks;
    std::cout << (ok ? "PASS " : "FAIL ") << label << "\n";
    if (!ok) ++failures;
}
bool contains(const std::string& s, const std::string& needle) { return s.find(needle) != std::string::npos; }

arcmesh::FusionResult smallSphereField()
{
    arcmesh::SampleOptions so;
    so.voxelSize = 0.05;
    return arcmesh::sampleField(arcmesh::sphereField({0.11, -0.07, 0.03}, 0.62),
                                arcmesh::centeredWindow({0.11, -0.07, 0.03}, 48, 0.05), so);
}

arcmesh::FusionResult exactHitField()
{
    // One voxel exactly on the surface -> float-collapsed zero-area face.
    arcmesh::FusionResult field;
    field.voxelSize = 1.0;
    field.blockSize = 4;
    field.truncation = 3.0;
    arcmesh::FusionBlock block;
    block.key = {0, 0, 0};
    block.voxels.assign(64, arcmesh::FusionVoxel{});
    for (auto& v : block.voxels) { v.tsdf = 1.0f; v.weight = 1.0f; v.freeCount = 1; }
    block.voxels[0].tsdf = 0.0f;
    field.blocks.push_back(std::move(block));
    return field;
}

w56::Options enabledOpts()
{
    w56::Options o;
    o.extract.conflictLocalTriangulation = true;
    o.orientEnabled = true;
    o.orientExtraBytesBudget = 1ull << 30;
    return o;
}

} // namespace

int main(int argc, char** argv)
{
    if (argc < 2) { std::cerr << "usage: w57_tests <workDir>\n"; return 2; }
    const std::filesystem::path workDir = argv[1];
    std::filesystem::create_directories(workDir);

    // 0. SHA-256 known-answer vectors (FIPS 180-4 examples).
    {
        const std::string empty = w57::Sha256::hashBytesHex(
            reinterpret_cast<const std::uint8_t*>(""), 0);
        check(empty == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
              "0 SHA256(\"\") known-answer");
        const std::string abc = w57::Sha256::hashBytesHex(
            reinterpret_cast<const std::uint8_t*>("abc"), 3);
        check(abc == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
              "0 SHA256(\"abc\") known-answer");
        const char* longMsg = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
        const std::string lng = w57::Sha256::hashBytesHex(
            reinterpret_cast<const std::uint8_t*>(longMsg), std::strlen(longMsg));
        check(lng == "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
              "0 SHA256(56-byte vector, two-block padding) known-answer");
    }

    // 1. Job Object mechanics: init, generous limit, tiny limit refuses a
    //    large allocation, raise restores allocation.
    w57::JobCap job;
    std::string err;
    const bool jobOk = job.init(err);
    check(jobOk, "1 JobCap init (create + self-assign) succeeds: " + err);
    if (jobOk) {
        check(job.setLimit(w57::kGenerousLimitBytes, err),
              "1 generous 8GiB limit set succeeds: " + err);
        const std::uint64_t tiny = job.currentPrivateBytes() + (2ull << 20);
        check(job.setLimit(tiny, err), "1 tiny limit (current+2MiB) set succeeds: " + err);
        bool threw = false;
        try {
            std::vector<char> huge(512ull << 20, 0); // 512 MiB single alloc
            (void)huge.data();
            huge[0] = 1;
        } catch (...) {
            threw = true;
        }
        const bool raised = job.setLimit(w57::kGenerousLimitBytes, err);
        check(raised, "1 limit raised back to generous immediately after refusal: " + err);
        check(threw, "1 512MiB allocation under tiny job cap throws (caught)");
        bool allocOk = true;
        try {
            std::vector<char> okbuf(4ull << 20, 1);
            allocOk = okbuf.size() == (4ull << 20) && okbuf[0] == 1;
        } catch (...) { allocOk = false; }
        check(allocOk, "1 allocation succeeds again after limit raise");
        std::cout << "DIAG job limit now=" << job.limit()
                  << " private=" << job.currentPrivateBytes() << "\n";
    }

    // 2. Sampler records nonzero peaks under churn.
    {
        w57::MemorySampler sampler;
        sampler.start();
        sampler.setStage(w57::Stage::Extract);
        {
            std::vector<char> churn(16ull << 20, 7);
            volatile char sink = churn[churn.size() / 2];
            (void)sink;
        }
        sampler.setStage(w57::Stage::Orient);
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        sampler.stop();
        check(sampler.peakPrivate() > 0 && sampler.peakWorkingSet() > 0 && sampler.samples() > 0,
              "2 sampler peaks/samples nonzero (private=" + std::to_string(sampler.peakPrivate()) + ")");
        check(sampler.stagePeakPrivate(w57::Stage::Extract) > 0,
              "2 sampler per-stage peak recorded for extract");
    }

    const auto field = smallSphereField();

    // 3. Unbounded bounded-combine parity vs w56::combine (triangles equal),
    //    plus misoriented-before / flips telemetry sanity.
    {
        w57::Telemetry telem;
        telem.capPolicy = "none";
        w57::Hooks hooks;
        auto cappedNone = [](w57::Stage) { return false; };
        const w57::BoundedResult br = w57::combineBounded(field, enabledOpts(), nullptr, nullptr,
                                                          telem, hooks, cappedNone);
        const w56::Result ref = w56::combine(field, enabledOpts());
        check(br.ok && br.code == w57::kOk && ref.ok && br.mesh.triangles == ref.mesh.triangles &&
                  br.mesh.vertices.size() == ref.mesh.vertices.size(),
              "3 unbounded combineBounded == w56::combine (identical triangles)");
        const arcmesh::MeshAudit after = br.ok ? arcmesh::auditMesh(br.mesh) : arcmesh::MeshAudit{};
        check(br.ok && br.misorientedBefore == br.diag.initiallyMisoriented &&
                  after.misorientedEdges == 0 && after.nonManifoldEdges == 0,
              "3 telemetry: misBefore(audit)==initiallyMisoriented(solver), after clean");
        std::cout << "DIAG small sphere V=" << br.mesh.vertices.size() << " F=" << br.mesh.triangles.size()
                  << " misBefore=" << br.misorientedBefore << " flips=" << br.diag.flippedFaces << "\n";
    }

    // 4. Forced extraction-stage cap: limit = privateAtExtractStart + 4MiB
    //    must refuse gracefully during extract with the cap code and an
    //    empty mesh. Determinism of the refusal is not required; safety is.
    if (jobOk) {
        w57::Telemetry telem;
        telem.capPolicy = "extract";
        w57::Hooks hooks;
        std::string hookErr;
        hooks.beforeStage = [&](w57::Stage s) {
            if (s == w57::Stage::Extract) {
                w57::shrinkHeapToLive();
                const std::uint64_t lim = w57::snapshotMemory().privateBytes + (4ull << 20);
                if (!job.setLimit(lim, hookErr)) std::cout << "DIAG hookErr " << hookErr << "\n";
            } else if (s == w57::Stage::Orient) {
                job.setLimit(w57::kGenerousLimitBytes, hookErr);
            }
        };
        auto cappedFn = [](w57::Stage s) {
            return s == w57::Stage::Extract || s == w57::Stage::Validate;
        };
        const w57::BoundedResult br = w57::combineBounded(field, enabledOpts(), &job, nullptr,
                                                          telem, hooks, cappedFn);
        job.setLimit(w57::kGenerousLimitBytes, err);
        check(!br.ok && br.memoryFailure && br.failedStage == "extract" &&
                  br.code == w57::kFailCapExtract && br.mesh.triangles.empty() && hookErr.empty(),
              "4 forced extract cap (+4MiB) refuses CAP_EXTRACT, empty mesh, graceful");
        std::cout << "DIAG extract-cap code=" << br.code << " stage=" << br.failedStage
                  << " msg=" << br.message << "\n";
    }

    // 5. Forced orientation-stage cap: extraction unbounded, limit =
    //    privateAtOrientStart + 2MiB must refuse during orient.
    if (jobOk) {
        w57::Telemetry telem;
        telem.capPolicy = "orient";
        w57::Hooks hooks;
        std::string hookErr;
        hooks.beforeStage = [&](w57::Stage s) {
            if (s == w57::Stage::Orient) {
                w57::shrinkHeapToLive();
                const std::uint64_t lim = w57::snapshotMemory().privateBytes + (256ull << 10);
                if (!job.setLimit(lim, hookErr)) std::cout << "DIAG hookErr " << hookErr << "\n";
            }
        };
        auto cappedFn = [](w57::Stage s) {
            return s == w57::Stage::Orient || s == w57::Stage::Serialize;
        };
        const w57::BoundedResult br = w57::combineBounded(field, enabledOpts(), &job, nullptr,
                                                          telem, hooks, cappedFn);
        job.setLimit(w57::kGenerousLimitBytes, err);
        check(!br.ok && br.memoryFailure && br.failedStage == "orient" &&
                  br.code == w57::kFailCapOrient && br.mesh.triangles.empty() && hookErr.empty(),
              "5 forced orient cap (+256KiB) refuses CAP_ORIENT, empty mesh, graceful");
        std::cout << "DIAG orient-cap code=" << br.code << " stage=" << br.failedStage
                  << " msg=" << br.message << "\n";
    }

    // 6. Generous whole-cap parity: limit 8GiB, output == unbounded.
    if (jobOk) {
        w57::Telemetry telem;
        telem.capPolicy = "whole";
        w57::Hooks hooks;
        auto cappedAll = [](w57::Stage) { return true; };
        const w57::BoundedResult br = w57::combineBounded(field, enabledOpts(), &job, nullptr,
                                                          telem, hooks, cappedAll);
        const w56::Result ref = w56::combine(field, enabledOpts());
        check(br.ok && ref.ok && br.mesh.triangles == ref.mesh.triangles &&
                  br.mesh.vertices.size() == ref.mesh.vertices.size(),
              "6 generous-cap combineBounded == unbounded (triangles identical)");
    }

    // 7. Preserved W56 fail-closed codes under the bounded composition.
    {
        w57::Telemetry telem;
        w57::Hooks hooks;
        auto cappedNone = [](w57::Stage) { return false; };
        const w57::BoundedResult hit = w57::combineBounded(exactHitField(), enabledOpts(), nullptr,
                                                           nullptr, telem, hooks, cappedNone);
        check(!hit.ok && hit.code == w56::kFailGeometryZeroArea && hit.mesh.triangles.empty(),
              "7 exact-hit field still refused with W56 GEOMETRY_ZERO_AREA");
        w56::Options bad = enabledOpts();
        bad.extract.conflictLocalTriangulation = false;
        const w57::BoundedResult inv = w57::combineBounded(field, bad, nullptr, nullptr,
                                                           telem, hooks, cappedNone);
        check(!inv.ok && inv.code == w56::kFailInvalidConfig,
              "7 orient+legacy still refused with W56 INVALID_CONFIG");
        w56::Options tiny = enabledOpts();
        tiny.orientExtraBytesBudget = 1;
        const w57::BoundedResult bud = w57::combineBounded(field, tiny, nullptr, nullptr,
                                                           telem, hooks, cappedNone);
        check(!bud.ok && bud.code == w56::kFailBudget,
              "7 tiny orient preflight budget still refused with W56 BUDGET_BEFORE_ALLOC");
    }

    // 8. Bounded atomic write: degenerate refused pre-creation (sentinel
    //    intact, no temp); good mesh replaces sentinel.
    {
        const auto dest = workDir / "atomic_sentinel.ply";
        {
            std::ofstream os(dest, std::ios::binary);
            os << "SENTINEL-BYTES";
        }
        const arcmesh::Mesh hitMesh = [] {
            arcmesh::Mesh m = exactHitField().blocks.empty() ? arcmesh::Mesh{} : arcmesh::Mesh{};
            return m;
        }();
        (void)hitMesh;
        // Degenerate mesh: three coincident-position vertices, one face.
        arcmesh::Mesh deg;
        deg.vertices = {{{0, 0, 0}, {0, 0, 1}, 1.0f}, {{0, 0, 0}, {0, 0, 1}, 1.0f},
                        {{1, 0, 0}, {0, 0, 1}, 1.0f}};
        deg.triangles = {{0, 1, 2}};
        const w57::WriteResult wr = w57::writeMeshAtomicBounded(dest, deg, nullptr, false);
        std::string after;
        {
            std::ifstream is(dest, std::ios::binary);
            after.assign(std::istreambuf_iterator<char>(is), std::istreambuf_iterator<char>());
        }
        const std::filesystem::path temp(dest.string() + ".w57tmp");
        check(!wr.ok && wr.code == w56::kFailGeometryZeroArea && after == "SENTINEL-BYTES" &&
                  !std::filesystem::exists(temp),
              "8 degenerate bounded write refused pre-creation, sentinel intact, no temp");
        const w56::Result good = w56::combine(field, enabledOpts());
        const w57::WriteResult wr2 = good.ok ? w57::writeMeshAtomicBounded(dest, good.mesh, nullptr, false)
                                             : w57::WriteResult{};
        bool replacedOk = false;
        if (wr2.ok) {
            const auto read = arcmesh::readPly(dest);
            replacedOk = arcmesh::auditMesh(read.mesh).misorientedEdges == 0 &&
                         read.mesh.triangles.size() == good.mesh.triangles.size() &&
                         !std::filesystem::exists(temp);
        }
        check(replacedOk, "8 good bounded write replaces sentinel atomically, no temp left");
    }

    // 9. Determinism: two unbounded bounded-combines identical.
    {
        w57::Telemetry t1, t2;
        w57::Hooks hooks;
        auto cappedNone = [](w57::Stage) { return false; };
        const auto a = w57::combineBounded(field, enabledOpts(), nullptr, nullptr, t1, hooks, cappedNone);
        const auto b = w57::combineBounded(field, enabledOpts(), nullptr, nullptr, t2, hooks, cappedNone);
        check(a.ok && b.ok && a.mesh.triangles == b.mesh.triangles &&
                  a.mesh.vertices.size() == b.mesh.vertices.size(),
              "9 determinism: repeated bounded combines identical");
    }

    std::cout << "checks=" << checks << " failures=" << failures << "\n";
    std::cout << (failures == 0 ? "ALL PASS\n" : "FAILURES\n");
    return failures == 0 ? 0 : 1;
}
