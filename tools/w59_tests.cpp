// W59 bounded-runner tests (evaluation only, pre-freeze).
// Usage: w59_tests <workDirUnderBuild>  (all file writes stay under workDir)
// Exit 0 iff every check passes.
//
// Corrected forced-failure design (the W57 tests asserted a relative
// delta MUST refuse; success inside a Job commit budget is correct
// behaviour, especially from a warmed heap, so that assertion was the
// bug): forced refusals here use deltas below the rigorous stage
// lower bounds computed by w59::extractLowerBoundBytes /
// orientLowerBoundBytes, exercised cold (fresh field, minimal prior
// allocation in this process segment) and warm (after an unbounded
// combine has populated free heap segments). The original W57
// +4MiB / +256KiB cases are preserved as reported observations: either
// clean success within budget (mesh == unbounded) or a clean
// stage refusal is accepted; a hardware fault or any other code fails
// (a hardware fault would also crash this process without a shield,
// which is itself a distinct non-zero outcome).
//
// Between independent scenarios the test harness raises the in-process
// Job limit back to generous; no scenario raises a cap mid-run. The
// main thread stack is precommitted before any cap (w59::precommitStack).
#include "w59_bounded.hpp"
#include "w59_sha256.hpp"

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

arcmesh::FusionResult smallSphereField()
{
    arcmesh::SampleOptions so;
    so.voxelSize = 0.05;
    return arcmesh::sampleField(arcmesh::sphereField({0.11, -0.07, 0.03}, 0.62),
                                arcmesh::centeredWindow({0.11, -0.07, 0.03}, 48, 0.05), so);
}

arcmesh::FusionResult exactHitField()
{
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

// Test-local fault injection behind the header SEH capture. Separate
// noinline function holding only a pointer (MSVC C2712-safe).
struct FaultProbe { int status = 0; w59::SehCapture cap; };
__declspec(noinline) void faultBody(FaultProbe* a)
{
    (void)a;
    volatile char* p = nullptr;
    *p = 1;
}
__declspec(noinline) void faultRun(FaultProbe* a)
{
    __try { faultBody(a); }
    __except (w59::sehCaptureFilter(GetExceptionInformation(), &a->cap)) { a->status = 4; }
}

} // namespace

int main(int argc, char** argv)
{
    if (argc < 2) { std::cerr << "usage: w59_tests <workDir>\n"; return 2; }
    const std::filesystem::path workDir = argv[1];
    std::filesystem::create_directories(workDir);
    w59::precommitStack();

    // 0. SHA-256 known-answer vectors.
    {
        const std::string empty = w59::Sha256::hashBytesHex(
            reinterpret_cast<const std::uint8_t*>(""), 0);
        check(empty == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
              "0 SHA256(\"\") known-answer");
        const std::string abc = w59::Sha256::hashBytesHex(
            reinterpret_cast<const std::uint8_t*>("abc"), 3);
        check(abc == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
              "0 SHA256(\"abc\") known-answer");
    }

    // 1. Job mechanics.
    w59::JobCap job;
    std::string err;
    const bool jobOk = job.init(err);
    check(jobOk, "1 JobCap init (create + self-assign) succeeds: " + err);
    if (jobOk) {
        check(job.setLimit(w59::kGenerousLimitBytes, err), "1 generous 8GiB limit set succeeds: " + err);
        const std::uint64_t tiny = job.currentPrivateBytes() + (2ull << 20);
        check(job.setLimit(tiny, err), "1 tiny limit (current+2MiB) set succeeds: " + err);
        bool threw = false;
        try {
            std::vector<char> huge(512ull << 20, 0);
            (void)huge.data();
            huge[0] = 1;
        } catch (const std::bad_alloc&) { threw = true; } catch (...) {}
        const bool raised = job.setLimit(w59::kGenerousLimitBytes, err);
        check(raised, "1 limit raised back (harness, between scenarios): " + err);
        check(threw, "1 512MiB single allocation under tiny job cap throws bad_alloc (caught)");
    }

    const auto field = smallSphereField();
    const w56::Options opts = enabledOpts();
    const std::uint64_t lbExtract = w59::extractLowerBoundBytes(field, opts.extract);
    std::cout << "DIAG extractLowerBound(smallSphere)=" << lbExtract << "\n";

    // 2. Unbounded parity + telemetry.
    arcmesh::Mesh unboundedMesh;
    {
        w59::Telemetry telem;
        w59::Hooks hooks;
        w59::StageControl ctrl;
        const w59::BoundedResult br = w59::combineBounded(field, opts, nullptr, nullptr, telem, hooks, &ctrl);
        const w56::Result ref = w56::combine(field, opts);
        check(br.ok && br.code == w59::kOk && ref.ok && br.mesh.triangles == ref.mesh.triangles &&
                  br.mesh.vertices.size() == ref.mesh.vertices.size(),
              "2 unbounded combineBounded == w56::combine");
        unboundedMesh = br.mesh;
        std::cout << "DIAG small sphere V=" << br.mesh.vertices.size() << " F=" << br.mesh.triangles.size()
                  << " misBefore=" << br.misorientedBefore << " flips=" << br.diag.flippedFaces << "\n";
    }
    const std::uint64_t lbOrient = w59::orientLowerBoundBytes(
        unboundedMesh.vertices.size(), unboundedMesh.triangles.size());
    const std::uint64_t lbSerialize = w59::serializeLowerBoundBytes(
        unboundedMesh.vertices.size(), unboundedMesh.triangles.size());
    std::cout << "DIAG orientLowerBound=" << lbOrient << " serializeLowerBound=" << lbSerialize << "\n";

    // 3. OBSERVATION (original W57 case): forced extract +4MiB in this
    //    warmed in-process sequence. Outcome is reported, not asserted:
    //    clean success (mesh == unbounded) OR clean CAP_EXTRACT.
    if (jobOk) {
        w59::Telemetry telem;
        w59::Hooks hooks;
        w59::StageControl ctrl;
        hooks.beforeStage = [&](w59::Stage s) {
            const std::size_t i = static_cast<std::size_t>(s);
            if (s == w59::Stage::Extract) {
                const std::uint64_t lim = telem.privateAtStageStart[i] + (4ull << 20);
                ctrl.active[i] = true; ctrl.limit[i] = lim;
                ctrl.active[static_cast<std::size_t>(w59::Stage::Validate)] = true;
                ctrl.limit[static_cast<std::size_t>(w59::Stage::Validate)] = lim;
                job.setLimit(lim, err);
            } else if (s == w59::Stage::Orient) {
                job.setLimit(w59::kGenerousLimitBytes, err);
            }
        };
        const w59::BoundedResult br = w59::combineBounded(field, opts, &job, nullptr, telem, hooks, &ctrl);
        job.setLimit(w59::kGenerousLimitBytes, err);
        const bool okOutcome = (br.ok && br.mesh.triangles == unboundedMesh.triangles);
        const bool capOutcome = (!br.ok && br.code == w59::kFailCapExtract && !br.hardwareFault &&
                                 br.mesh.triangles.empty());
        std::cout << "DIAG OBSERVATION extract+4MiB (warmed in-process): ok=" << br.ok
                  << " code=" << br.code << " kind=" << br.refusalKind
                  << " acceptedAs=" << (okOutcome ? "success-within-budget" : (capOutcome ? "cap-refusal" : "UNACCEPTABLE")) << "\n";
        check(okOutcome || capOutcome, "3 OBSERVATION extract +4MiB: clean success-within-budget or clean CAP_EXTRACT, never hardware/other");
    }

    // 4. OBSERVATION (original W57 case): forced orient +256KiB.
    if (jobOk) {
        w59::Telemetry telem;
        w59::Hooks hooks;
        w59::StageControl ctrl;
        hooks.beforeStage = [&](w59::Stage s) {
            const std::size_t i = static_cast<std::size_t>(s);
            if (s == w59::Stage::Orient) {
                const std::uint64_t lim = telem.privateAtStageStart[i] + (256ull << 10);
                ctrl.active[i] = true; ctrl.limit[i] = lim;
                ctrl.active[static_cast<std::size_t>(w59::Stage::Serialize)] = true;
                ctrl.limit[static_cast<std::size_t>(w59::Stage::Serialize)] = lim;
                job.setLimit(lim, err);
            }
        };
        const w59::BoundedResult br = w59::combineBounded(field, opts, &job, nullptr, telem, hooks, &ctrl);
        job.setLimit(w59::kGenerousLimitBytes, err);
        const bool okOutcome = (br.ok && br.mesh.triangles == unboundedMesh.triangles);
        const bool capOutcome = (!br.ok && br.code == w59::kFailCapOrient && !br.hardwareFault &&
                                 br.mesh.triangles.empty());
        std::cout << "DIAG OBSERVATION orient+256KiB (warmed in-process): ok=" << br.ok
                  << " code=" << br.code << " kind=" << br.refusalKind
                  << " acceptedAs=" << (okOutcome ? "success-within-budget" : (capOutcome ? "cap-refusal" : "UNACCEPTABLE")) << "\n";
        check(okOutcome || capOutcome, "4 OBSERVATION orient +256KiB: clean success-within-budget or clean CAP_ORIENT, never hardware/other");
    }

    // 5. REGRESSION (guaranteed demand, warm-proof): extract delta =
    //    lowerBound/4 must preflight-refuse even after warm combines.
    if (jobOk && lbExtract > 0) {
        const std::uint64_t delta = lbExtract / 4;
        w59::Telemetry telem;
        w59::Hooks hooks;
        w59::StageControl ctrl;
        hooks.beforeStage = [&](w59::Stage s) {
            const std::size_t i = static_cast<std::size_t>(s);
            if (s == w59::Stage::Extract) {
                const std::uint64_t lim = telem.privateAtStageStart[i] + delta;
                ctrl.active[i] = true; ctrl.limit[i] = lim;
                ctrl.active[static_cast<std::size_t>(w59::Stage::Validate)] = true;
                ctrl.limit[static_cast<std::size_t>(w59::Stage::Validate)] = lim;
                job.setLimit(lim, err);
            } else if (s == w59::Stage::Orient) {
                job.setLimit(w59::kGenerousLimitBytes, err);
            }
        };
        const w59::BoundedResult br = w59::combineBounded(field, opts, &job, nullptr, telem, hooks, &ctrl);
        job.setLimit(w59::kGenerousLimitBytes, err);
        check(!br.ok && br.code == w59::kFailCapExtract && std::string(br.refusalKind) == "preflight" &&
                  br.mesh.triangles.empty() && !br.hardwareFault,
              "5 guaranteed-demand extract refusal (delta=LB/4) after warm combines: CAP_EXTRACT preflight, clean");
        std::cout << "DIAG guaranteed extract delta=" << delta << " LB=" << lbExtract
                  << " limitInStage=" << telem.limitInStage[static_cast<std::size_t>(w59::Stage::Extract)] << "\n";
    }

    // 6. REGRESSION (stack/SEH seam): direct extractSurface and
    //    orientInMemory under a tiny cap must throw clean bad_alloc
    //    (precommitted stack), never fault. No SEH shield here: a fault
    //    crashes the test process with a distinctive non-zero exit.
    if (jobOk) {
        bool detExtract = false;
        job.setLimit(job.currentPrivateBytes() + (32ull << 10), err);
        try { (void)arcmesh::extractSurface(field, opts.extract); }
        catch (const std::bad_alloc&) { detExtract = true; } catch (...) {}
        job.setLimit(w59::kGenerousLimitBytes, err);
        check(detExtract, "6 direct extractSurface under tiny cap throws clean bad_alloc (precommitted stack)");

        bool detOrient = false;
        job.setLimit(job.currentPrivateBytes() + (32ull << 10), err);
        try { (void)w56::orientInMemory(unboundedMesh, 1ull << 30); }
        catch (const std::bad_alloc&) { detOrient = true; } catch (...) {}
        job.setLimit(w59::kGenerousLimitBytes, err);
        check(detOrient, "6 direct orientInMemory under tiny cap throws clean bad_alloc (no 0xC00000FD)");
    }

    // 7. REGRESSION (no blanket masking): classifier units + injected fault.
    {
        check(std::string(w59::classifyShieldCode(w59::ShieldSeh, true, w59::Stage::Orient)) == w59::kFailHardwareFault &&
                  std::string(w59::classifyShieldCode(w59::ShieldSeh, false, w59::Stage::Orient)) == w59::kFailHardwareFault,
              "7 classifier: SEH maps to HARDWARE_FAULT regardless of cap (never CAP_*)");
        check(std::string(w59::classifyShieldCode(w59::ShieldBadAlloc, true, w59::Stage::Orient)) == w59::kFailCapOrient &&
                  std::string(w59::classifyShieldCode(w59::ShieldBadAlloc, false, w59::Stage::Orient)) == w59::kFailBadAlloc,
              "7 classifier: bad_alloc maps to CAP_ORIENT only when capped");
        FaultProbe fp;
        faultRun(&fp);
        check(fp.status == 4 && fp.cap.code == 0xC0000005UL && fp.cap.faultAddr == 0 &&
                  std::string(w59::classifyShieldCode(fp.status, true, w59::Stage::Orient)) == w59::kFailHardwareFault,
              "7 injected null-deref captured as SEH 0xC0000005 faultAddr=0 and classified HARDWARE");
    }

    // 8. REGRESSION (guaranteed orient demand): delta = LB_orient/4
    //    preflight-refuses at orient AFTER actual extraction+validate.
    if (jobOk && lbOrient > 0) {
        const std::uint64_t delta = lbOrient / 4;
        w59::Telemetry telem;
        w59::Hooks hooks;
        w59::StageControl ctrl;
        hooks.beforeStage = [&](w59::Stage s) {
            const std::size_t i = static_cast<std::size_t>(s);
            if (s == w59::Stage::Orient) {
                const std::uint64_t lim = telem.privateAtStageStart[i] + delta;
                ctrl.active[i] = true; ctrl.limit[i] = lim;
                ctrl.active[static_cast<std::size_t>(w59::Stage::Serialize)] = true;
                ctrl.limit[static_cast<std::size_t>(w59::Stage::Serialize)] = lim;
                job.setLimit(lim, err);
            }
        };
        const w59::BoundedResult br = w59::combineBounded(field, opts, &job, nullptr, telem, hooks, &ctrl);
        job.setLimit(w59::kGenerousLimitBytes, err);
        check(!br.ok && br.code == w59::kFailCapOrient && std::string(br.refusalKind) == "preflight" &&
                  br.extractedVertices > 0 && br.mesh.triangles.empty() && !br.hardwareFault,
              "8 guaranteed-demand orient refusal (delta=LB/4) after actual extraction: CAP_ORIENT preflight, clean");
    }

    // 9. Generous whole-cap parity (control active on every stage).
    if (jobOk) {
        w59::Telemetry telem;
        w59::Hooks hooks;
        w59::StageControl ctrl;
        for (int i = 0; i < 5; ++i) {
            ctrl.active[static_cast<std::size_t>(i)] = true;
            ctrl.limit[static_cast<std::size_t>(i)] = w59::kGenerousLimitBytes;
        }
        const w59::BoundedResult br = w59::combineBounded(field, opts, &job, nullptr, telem, hooks, &ctrl);
        check(br.ok && br.mesh.triangles == unboundedMesh.triangles, "9 generous-cap combine == unbounded");
    }

    // 10. Preserved W56 codes (control inactive: preflight never masks them).
    {
        w59::Telemetry telem;
        w59::Hooks hooks;
        w59::StageControl ctrl;
        const w59::BoundedResult hit = w59::combineBounded(exactHitField(), opts, nullptr, nullptr, telem, hooks, &ctrl);
        check(!hit.ok && hit.code == w56::kFailGeometryZeroArea && hit.mesh.triangles.empty(),
              "10 exact-hit field still refused with W56 GEOMETRY_ZERO_AREA");
        w56::Options bad = opts;
        bad.extract.conflictLocalTriangulation = false;
        const w59::BoundedResult inv = w59::combineBounded(field, bad, nullptr, nullptr, telem, hooks, &ctrl);
        check(!inv.ok && inv.code == w56::kFailInvalidConfig, "10 orient+legacy still refused with W56 INVALID_CONFIG");
        w56::Options tiny = opts;
        tiny.orientExtraBytesBudget = 1;
        const w59::BoundedResult bud = w59::combineBounded(field, tiny, nullptr, nullptr, telem, hooks, &ctrl);
        check(!bud.ok && bud.code == w56::kFailBudget, "10 tiny orient preflight budget still refused with W56 BUDGET");
    }

    // 11. Serialize preflight arithmetic.
    {
        const std::uint64_t base = 10ull << 20;
        const bool refuses = w59::preflightRefuses(base, base + lbSerialize / 4, lbSerialize, w59::kReserveBytes);
        const bool passes = !w59::preflightRefuses(base, base + lbSerialize + w59::kReserveBytes + (1ull << 20),
                                                   lbSerialize, w59::kReserveBytes);
        check(refuses && passes, "11 serialize preflight: refuses below LB+reserve, passes above it");
    }

    // 12. Bounded atomic write sentinel behaviour (.w59tmp).
    {
        const auto dest = workDir / "atomic_sentinel.ply";
        { std::ofstream os(dest, std::ios::binary); os << "SENTINEL-BYTES"; }
        arcmesh::Mesh deg;
        deg.vertices = {{{0, 0, 0}, {0, 0, 1}, 1.0f}, {{0, 0, 0}, {0, 0, 1}, 1.0f}, {{1, 0, 0}, {0, 0, 1}, 1.0f}};
        deg.triangles = {{0, 1, 2}};
        const w59::WriteResult wr = w59::writeMeshAtomicBounded(dest, deg, nullptr, false);
        std::string after;
        { std::ifstream is(dest, std::ios::binary); after.assign(std::istreambuf_iterator<char>(is), std::istreambuf_iterator<char>()); }
        const std::filesystem::path temp(dest.string() + ".w59tmp");
        check(!wr.ok && wr.code == w56::kFailGeometryZeroArea && after == "SENTINEL-BYTES" && !std::filesystem::exists(temp),
              "12 degenerate bounded write refused pre-creation, sentinel intact, no temp");
        const w59::WriteResult wr2 = w59::writeMeshAtomicBounded(dest, unboundedMesh, nullptr, false);
        bool replacedOk = false;
        if (wr2.ok) {
            const auto read = arcmesh::readPly(dest);
            replacedOk = arcmesh::auditMesh(read.mesh).misorientedEdges == 0 &&
                         read.mesh.triangles.size() == unboundedMesh.triangles.size() &&
                         !std::filesystem::exists(temp);
        }
        check(replacedOk, "12 good bounded write replaces sentinel atomically, no temp left");
    }

    // 13. Sampler sanity under churn (after caps raised by harness).
    {
        w59::MemorySampler sampler;
        sampler.start();
        sampler.setStage(w59::Stage::Extract);
        {
            std::vector<char> churn(16ull << 20, 7);
            volatile char sink = churn[churn.size() / 2];
            (void)sink;
        }
        sampler.stop();
        check(sampler.peakPrivate() > 0 && sampler.samples() > 0, "13 sampler records peaks/samples");
    }

    // 14. Determinism.
    {
        w59::Telemetry t1, t2;
        w59::Hooks hooks;
        w59::StageControl ctrl;
        const auto a = w59::combineBounded(field, opts, nullptr, nullptr, t1, hooks, &ctrl);
        const auto b = w59::combineBounded(field, opts, nullptr, nullptr, t2, hooks, &ctrl);
        check(a.ok && b.ok && a.mesh.triangles == b.mesh.triangles, "14 determinism: repeated unbounded combines identical");
    }

    // 15. W59 job-query helpers on the in-process Job (test seam): the
    //     accounting + PID-list queries the launcher uses for its
    //     affirmative-zero proof. PID list is grown from a 1-entry buffer;
    //     an invalid handle is a recorded failure, never a silent zero.
    if (jobOk) {
        const w59::JobAccounting acc = w59::queryJobAccounting(job.handle());
        check(acc.ok && acc.active >= 1 && acc.total >= 1,
              "15 queryJobAccounting on live job: ok with self counted");
        const w59::JobPidList pl = w59::queryJobProcessIdList(job.handle(), 1);
        bool containsSelf = false;
        for (unsigned long pid : pl.pids)
            if (pid == ::GetCurrentProcessId()) containsSelf = true;
        check(pl.ok && containsSelf,
              "15 queryJobProcessIdList (initial cap 1, grows): ok and lists self PID");
        unsigned long gle = 0;
        check(w59::processInJob(::GetCurrentProcess(), job.handle(), gle),
              "15 processInJob(self, own job) is true");
        HANDLE otherJob = ::CreateJobObjectW(nullptr, nullptr);
        bool inOther = otherJob != nullptr && w59::processInJob(::GetCurrentProcess(), otherJob, gle);
        check(otherJob != nullptr && !inOther,
              "15 processInJob(self, foreign empty job) is false (creator is not a member)");
        w59::JobCap adopter;
        std::string aerr;
        const bool adoptedBogus = adopter.adoptInherited(INVALID_HANDLE_VALUE, aerr);
        const bool adoptedForeign = otherJob != nullptr && adopter.adoptInherited(otherJob, aerr);
        check(!adoptedBogus && !adoptedForeign && !adopter.active(),
              "15 adoptInherited refuses invalid handle and a job this process is not a member of");
        if (otherJob != nullptr) ::CloseHandle(otherJob);
    }
    {
        const w59::JobAccounting badAcc = w59::queryJobAccounting(INVALID_HANDLE_VALUE);
        const w59::JobPidList badList = w59::queryJobProcessIdList(INVALID_HANDLE_VALUE);
        check(!badAcc.ok && badAcc.gle == ERROR_INVALID_HANDLE && !badList.ok &&
                  badList.gle == ERROR_INVALID_HANDLE,
              "15 invalid-handle queries fail explicitly (never a zero pass)");
    }

    // 16. W59 publication decision truth table: only the all-good input
    //     publishes; every single failure (including injected query
    //     failure and telemetry failure) blocks it.
    {
        w59::PublicationInputs good;
        good.workerExitZero = true;
        good.timedOut = false;
        good.cleanExitVerified = true;
        good.finalZeroVerified = true;
        good.finalQueryOk = true;
        good.queryFailureInjected = false;
        good.countersOk = true;
        bool allBlocked = w59::decidePublication(good);
        w59::PublicationInputs v;
        v = good; v.workerExitZero = false;        allBlocked = allBlocked && !w59::decidePublication(v);
        v = good; v.timedOut = true;               allBlocked = allBlocked && !w59::decidePublication(v);
        v = good; v.cleanExitVerified = false;     allBlocked = allBlocked && !w59::decidePublication(v);
        v = good; v.finalZeroVerified = false;     allBlocked = allBlocked && !w59::decidePublication(v);
        v = good; v.finalQueryOk = false;          allBlocked = allBlocked && !w59::decidePublication(v);
        v = good; v.queryFailureInjected = true;   allBlocked = allBlocked && !w59::decidePublication(v);
        v = good; v.countersOk = false;            allBlocked = allBlocked && !w59::decidePublication(v);
        check(allBlocked, "16 decidePublication: all-good publishes, each single failure blocks");
    }

    // 17. Owned-termination guard: only a Job-listed PID that is neither
    //     idle/System nor the launcher may ever be terminated (the
    //     launcher additionally re-verifies IsProcessInJob at the kill).
    {
        const unsigned long self = ::GetCurrentProcessId();
        check(!w59::pidSafeForOwnedTermination(0, self) &&
                  !w59::pidSafeForOwnedTermination(4, self) &&
                  !w59::pidSafeForOwnedTermination(self, self) &&
                  w59::pidSafeForOwnedTermination(self + 1, self),
              "17 pidSafeForOwnedTermination excludes 0/System/launcher only");
    }

    std::cout << "checks=" << checks << " failures=" << failures << "\n";
    std::cout << (failures == 0 ? "ALL PASS\n" : "FAILURES\n");
    return failures == 0 ? 0 : 1;
}
