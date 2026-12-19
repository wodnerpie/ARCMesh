// W57 bounded runner (evaluation only, isolated native C++20).
//
// Modes:
//   w57_runner worker --name <label>
//       (--field <tsdf> --expect-field-sha256 <hex> | --synthetic <s1|s2|s3|s4>)
//       --min-weight <f> --orient <0|1> --out <dest.ply> --report <json>
//       --cap-stage <none|whole|extract|orient> --cap-bytes <N> --delta-bytes <N>
//     Runs load -> extract -> validate -> orient -> serialize inside a
//     self-assigned Job Object (see w57_bounded.hpp) and writes a JSON
//     report. Exit 0 on success, 10 on graceful refusal (any W56/W57
//     fail code in the report), 2 on usage errors. The destination is
//     only ever written by the atomic move on success; refusals leave a
//     pre-existing destination byte-identical.
//   w57_runner launch <same worker args except the leading "worker">
//     Parent launcher: spawns the worker, waits (180 s timeout), then
//     reads the child's PROCESS_MEMORY_COUNTERS_EX peaks from the
//     process handle and the exit code, verifying the child was reaped
//     (no leaked job member). Writes --launch-report <json>. Exit code
//     passes through the worker's (0/10), 9 on timeout, 3 if telemetry
//     capture failed.
//
// Input-hash discipline: in --field mode the worker reads the file
// bytes ONCE, verifies SHA-256 against --expect-field-sha256 BEFORE
// parsing/use, and decodes the already-read bytes (replica AMTS v1
// reader, checksum-verified, after W52/W53). A mismatch refuses with
// W57_FAIL_INPUT_HASH and the field is never extracted from.
#include "w57_bounded.hpp"
#include "w57_sha256.hpp"

#include "geometry/analytic_field.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace {

std::string jsonEscape(const std::string& s)
{
    std::string out;
    out.reserve(s.size() + 8);
    for (char ch : s) {
        switch (ch) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out += ch; break;
        }
    }
    return out;
}

std::string fmtNum(double v)
{
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return buf;
}

struct Args {
    std::map<std::string, std::string> kv;
    bool has(const char* k) const { return kv.find(k) != kv.end(); }
    std::string get(const char* k, const std::string& dflt = "") const
    {
        const auto it = kv.find(k);
        return it == kv.end() ? dflt : it->second;
    }
    std::uint64_t getU64(const char* k, std::uint64_t dflt = 0) const
    {
        const auto it = kv.find(k);
        if (it == kv.end()) return dflt;
        try { return std::stoull(it->second); } catch (...) { return dflt; }
    }
};

Args parseArgs(int argc, char** argv, int start)
{
    Args a;
    for (int i = start; i + 1 < argc; i += 2) {
        if (argv[i][0] == '-' && argv[i][1] == '-') a.kv[argv[i] + 2] = argv[i + 1];
    }
    return a;
}

// ---- Replica AMTS v1 field reader (after W52/W53; bytes pre-read) ----------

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

arcmesh::FusionResult decodeField(const std::vector<std::uint8_t>& bytes)
{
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

// ---- Fresh synthetic scalable sphere fields (prospective scale series) -----
// Distinct centre/radius/voxel choices from W56 p1.

arcmesh::FusionResult syntheticField(const std::string& name)
{
    struct Spec { double voxel; int n; };
    const arcmesh::Vec3 c{-0.31, 0.17, 0.12};
    Spec spec{};
    if (name == "s1") spec = {0.060, 44};
    else if (name == "s2") spec = {0.045, 60};
    else if (name == "s3") spec = {0.033, 80};
    else if (name == "s4") spec = {0.024, 110};
    else throw std::runtime_error("unknown synthetic field: " + name);
    arcmesh::SampleOptions so;
    so.voxelSize = spec.voxel;
    arcmesh::FusionResult field = arcmesh::sampleField(arcmesh::sphereField(c, 0.66),
                                                       arcmesh::centeredWindow(c, spec.n, spec.voxel), so);
    // Analytic sampler writes weight 1.0; scale to 2.0 so the frozen
    // extraction minWeight 1.1 (the W29 integration value) applies
    // uniformly to synthetic and retained fields. Field geometry,
    // signs and support masks are untouched.
    for (auto& block : field.blocks)
        for (auto& voxel : block.voxels)
            if (voxel.weight > 0.0f) voxel.weight *= 2.0f;
    return field;
}

// ---- Worker -----------------------------------------------------------------

// ---- SEH-shielded invocation of the bounded composition --------------------
// Exhausting a job cap can fault INSIDE STL allocation paths on this
// toolchain (observed: intermittent 0xC0000005 during orientation-stage
// allocation failure, process death, no report). The shield converts any
// hardware fault (and any C++ exception escaping combineBounded, e.g.
// from result-copying under the cap) into a status the worker maps to a
// stage refusal, so the process always reaches finish() and writes its
// telemetry report. The shield functions hold pointers only, satisfying
// MSVC C2712 (__try scope holds no unwindable C++ objects).

struct ShieldedCombine {
    const arcmesh::FusionResult* field = nullptr;
    const w56::Options* options = nullptr;
    w57::JobCap* job = nullptr;
    w57::MemorySampler* sampler = nullptr;
    w57::Telemetry* telem = nullptr;
    const w57::Hooks* hooks = nullptr;
    const std::function<bool(w57::Stage)>* capped = nullptr;
    w57::BoundedResult* out = nullptr;
    int status = 0; // 0 ok, 1 bad_alloc, 2 exception, 3 unknown, 4 SEH
    unsigned long seh = 0;
    unsigned long long faultAddr = 0;
    unsigned long long faultInfo0 = 0;
    unsigned long long rspAtFault = 0;
    unsigned long long faultRip = 0;
    char what[192] = {};
};

// W58-DIAG stack toucher (precommit experiment)
volatile char* g_w58_sink = nullptr;
__declspec(noinline) int touchStackDiag(int frames)
{
    char buf[4096];
    std::memset(buf, 1, sizeof(buf));
    g_w58_sink = buf;
    volatile char s = buf[2048];
    if (frames <= 1) return s;
    return touchStackDiag(frames - 1) + s + buf[0];
}

__declspec(noinline) void combineShieldedBody(ShieldedCombine* a)
{
    try {
        *a->out = w57::combineBounded(*a->field, *a->options, a->job, a->sampler, *a->telem,
                                      *a->hooks, *a->capped);
        a->status = 0;
    } catch (const std::bad_alloc& e) {
        a->status = 1;
        w57::storeExceptionWhat(a->what, sizeof(a->what), e.what());
    } catch (const std::exception& e) {
        a->status = 2;
        w57::storeExceptionWhat(a->what, sizeof(a->what), e.what());
    } catch (...) {
        a->status = 3;
        w57::storeExceptionWhat(a->what, sizeof(a->what), "unknown exception");
    }
}

__declspec(noinline) long combineFilterDiag(const EXCEPTION_POINTERS* ep, ShieldedCombine* a)
{
    a->status = 4;
    if (ep && ep->ExceptionRecord) {
        a->seh = ep->ExceptionRecord->ExceptionCode;
        a->faultInfo0 = ep->ExceptionRecord->NumberParameters > 0 ? ep->ExceptionRecord->ExceptionInformation[0] : 0;
        a->faultAddr = ep->ExceptionRecord->NumberParameters > 1 ? ep->ExceptionRecord->ExceptionInformation[1] : 0;
    }
    if (ep && ep->ContextRecord) {
#ifdef _M_X64
        a->rspAtFault = ep->ContextRecord->Rsp;
        a->faultRip = ep->ContextRecord->Rip;
#endif
    }
    return EXCEPTION_EXECUTE_HANDLER;
}
__declspec(noinline) void combineShielded(ShieldedCombine* a)
{
    __try {
        combineShieldedBody(a);
    } __except (combineFilterDiag(GetExceptionInformation(), a)) {
        a->status = 4;
    }
}

struct ShieldedWrite {
    const std::filesystem::path* dest = nullptr;
    const arcmesh::Mesh* mesh = nullptr;
    w57::MemorySampler* sampler = nullptr;
    bool capped = false;
    w57::WriteResult* out = nullptr;
    int status = 0;
    unsigned long seh = 0;
    char what[192] = {};
};

__declspec(noinline) void writeShieldedBody(ShieldedWrite* a)
{
    try {
        *a->out = w57::writeMeshAtomicBounded(*a->dest, *a->mesh, a->sampler, a->capped);
        a->status = 0;
    } catch (const std::bad_alloc& e) {
        a->status = 1;
        w57::storeExceptionWhat(a->what, sizeof(a->what), e.what());
    } catch (const std::exception& e) {
        a->status = 2;
        w57::storeExceptionWhat(a->what, sizeof(a->what), e.what());
    } catch (...) {
        a->status = 3;
        w57::storeExceptionWhat(a->what, sizeof(a->what), "unknown exception");
    }
}

__declspec(noinline) void writeShielded(ShieldedWrite* a)
{
    __try {
        writeShieldedBody(a);
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        a->status = 4;
        a->seh = static_cast<unsigned long>(::GetExceptionCode());
    }
}

struct WorkerOutcome {
    bool ok = false;
    std::string code;
    std::string message;
    std::string failedStage;
    bool memoryFailure = false;
    w57::BoundedResult bounded;
    w57::WriteResult write;
    bool writeAttempted = false;
    w57::Telemetry telem;
    std::uint64_t privateAfterLoad = 0;
    std::uint64_t privateAfterExtract = 0;   // extract-stage end snapshot
    std::uint64_t privateAtOrientStart = 0;  // cap baseline for orient policy
    std::string fieldSha256; // empty for synthetic
    std::string inputKind;
    std::size_t fieldBlocks = 0;
    double fieldVoxelSize = 0.0;
    long long misorientedAfter = -1;
    long long boundaryAfter = -1;
    long long nonManifoldAfter = -1;
    double wallSeconds = 0.0;
    double stageSeconds[static_cast<std::size_t>(w57::Stage::Count)] = {};
    bool jobError = false;
    std::string jobErrorMessage;
    bool capRaisedForReport = false;
    char pendingWhat[192] = {}; // formatted into message after limit raise
    // W58-DIAG fault capture
    unsigned long long faultAddr = 0, faultInfo0 = 0, rspAtFault = 0, faultRip = 0;
    unsigned long long stackAllocBase = 0, stackBase = 0; std::uint64_t stackRegion = 0;
    unsigned long long localAddr = 0;
    int w58PrecommitFrames = 0;
    bool w58SamplerOn = true;
};

int runWorker(const Args& args)
{
    const auto wall0 = std::chrono::steady_clock::now();
    WorkerOutcome out;
    const std::string name = args.get("name", "unnamed");
    const std::string capStage = args.get("cap-stage", "none");
    const std::uint64_t capBytes = args.getU64("cap-bytes", 0);
    const std::uint64_t deltaBytes = args.getU64("delta-bytes", 0);
    const bool orientEnabled = args.get("orient", "1") != "0";
    const float minWeight = static_cast<float>(std::atof(args.get("min-weight", "1.1").c_str()));
    const std::filesystem::path dest = args.get("out");
    const std::filesystem::path reportPath = args.get("report");

    out.telem.capPolicy = capStage;
    out.telem.capBytes = (capStage == "whole") ? capBytes : deltaBytes;
    out.telem.capActive = capStage != "none";
    out.inputKind = args.has("field") ? "tsdf" : "synthetic";

    w57::JobCap job;
    w57::MemorySampler sampler;
    out.w58SamplerOn = args.get("w58-sampler", "1") != "0";
    out.w58PrecommitFrames = static_cast<int>(args.getU64("w58-precommit", 0));
    out.localAddr = reinterpret_cast<unsigned long long>(&out);
    if (out.w58SamplerOn) sampler.start();
    sampler.setStage(w57::Stage::Load);
    out.telem.privateAtStageStart[static_cast<std::size_t>(w57::Stage::Load)] =
        w57::snapshotMemory().privateBytes;

    auto finish = [&](bool ok) -> int {
        // Raise any cap FIRST (all diagnostic formatting and report IO
        // happen uncapped), then stop sampling and snapshot.
        if (job.active() && capStage != "none") {
            std::string err;
            if (job.setLimit(w57::kGenerousLimitBytes, err)) out.capRaisedForReport = true;
        }
        if (out.message.empty() && out.bounded.exceptionWhat[0] != '\0') {
            out.message = std::string(out.bounded.code) + " during stage " + out.bounded.failedStage +
                          ": " + out.bounded.exceptionWhat;
        }
        if (out.message.empty() && out.write.exceptionWhat[0] != '\0') {
            out.message = std::string(out.write.code) + " during stage serialize: " +
                          out.write.exceptionWhat;
        }
        if (out.message.empty() && out.pendingWhat[0] != '\0') {
            out.message = std::string(out.code) + " during stage " + out.failedStage + ": " +
                          out.pendingWhat;
        }
        sampler.stop();
        w57::fillSamplerTelemetry(out.telem, &sampler);
        const auto snap = w57::snapshotMemory();
        out.wallSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();
        std::ofstream os(reportPath);
        if (os) {
            auto u64 = [&](const char* k, std::uint64_t v) { os << "\"" << k << "\": " << v << ",\n"; };
            auto s64 = [&](const char* k, long long v) { os << "\"" << k << "\": " << v << ",\n"; };
            os << "{\n";
            os << "  \"name\": \"" << jsonEscape(name) << "\",\n";
            os << "  \"ok\": " << (ok ? "true" : "false") << ",\n";
            os << "  \"code\": \"" << jsonEscape(out.code) << "\",\n";
            os << "  \"message\": \"" << jsonEscape(out.message) << "\",\n";
            os << "  \"failedStage\": \"" << jsonEscape(out.failedStage) << "\",\n";
            os << "  \"memoryFailure\": " << (out.memoryFailure ? "true" : "false") << ",\n";
            os << "  \"sehCode\": " << out.bounded.sehCode << ",\n";
            os << "  \"w58FaultAddr\": " << out.faultAddr << ",\n";
            os << "  \"w58FaultInfo0\": " << out.faultInfo0 << ",\n";
            os << "  \"w58RspAtFault\": " << out.rspAtFault << ",\n";
            os << "  \"w58FaultRip\": " << out.faultRip << ",\n";
            os << "  \"w58StackAllocBase\": " << out.stackAllocBase << ",\n";
            os << "  \"w58StackBase\": " << out.stackBase << ",\n";
            os << "  \"w58StackRegion\": " << out.stackRegion << ",\n";
            os << "  \"w58LocalAddr\": " << out.localAddr << ",\n";
            os << "  \"w58SamplerOn\": " << (out.w58SamplerOn ? "true" : "false") << ",\n";
            os << "  \"w58PrecommitFrames\": " << out.w58PrecommitFrames << ",\n";
            os << "  \"writeSehCode\": " << out.write.sehCode << ",\n";
            os << "  \"inputKind\": \"" << jsonEscape(out.inputKind) << "\",\n";
            os << "  \"fieldSha256\": \"" << jsonEscape(out.fieldSha256) << "\",\n";
            os << "  \"fieldBlocks\": " << out.fieldBlocks << ",\n";
            os << "  \"fieldVoxelSize\": " << fmtNum(out.fieldVoxelSize) << ",\n";
            os << "  \"minWeight\": " << fmtNum(minWeight) << ",\n";
            os << "  \"orientEnabled\": " << (orientEnabled ? "true" : "false") << ",\n";
            os << "  \"capPolicy\": \"" << jsonEscape(capStage) << "\",\n";
            u64("capBytesOrDelta", out.telem.capBytes);
            u64("capBytesAbsolute", capStage == "whole" ? capBytes : 0);
            u64("deltaBytes", deltaBytes);
            os << "  \"jobActive\": " << (job.active() ? "true" : "false") << ",\n";
            os << "  \"jobError\": " << (out.jobError ? "true" : "false") << ",\n";
            os << "  \"jobErrorMessage\": \"" << jsonEscape(out.jobErrorMessage) << "\",\n";
            os << "  \"capRaisedForReport\": " << (out.capRaisedForReport ? "true" : "false") << ",\n";
            u64("privateAfterLoad", out.privateAfterLoad);
            u64("privateAfterExtract", out.privateAfterExtract);
            u64("privateAtOrientStart", out.privateAtOrientStart);
            u64("peakPrivateSampler", out.telem.peakPrivateSampler);
            u64("peakWorkingSetSampler", out.telem.peakWorkingSetSampler);
            u64("peakPrivateProcess", snap.peakPrivateBytes);
            u64("peakWorkingSetProcess", snap.peakWorkingSetBytes);
            u64("samplerSamples", out.telem.samples);
            os << "  \"stageLimits\": [";
            for (std::size_t i = 0; i < static_cast<std::size_t>(w57::Stage::Count); ++i) {
                if (i) os << ",";
                const std::uint64_t v = out.telem.limitInStage[i];
                if (v == w57::kNoLimit) os << "null"; else os << v;
            }
            os << "],\n";
            os << "  \"stagePeakPrivate\": [";
            for (std::size_t i = 0; i < static_cast<std::size_t>(w57::Stage::Count); ++i) {
                if (i) os << ",";
                os << out.telem.stagePeakPrivate[i];
            }
            os << "],\n";
            os << "  \"stagePeakWorkingSet\": [";
            for (std::size_t i = 0; i < static_cast<std::size_t>(w57::Stage::Count); ++i) {
                if (i) os << ",";
                os << out.telem.stagePeakWorkingSet[i];
            }
            os << "],\n";
            os << "  \"stageSeconds\": [";
            for (std::size_t i = 0; i < static_cast<std::size_t>(w57::Stage::Count); ++i) {
                if (i) os << ",";
                os << fmtNum(out.stageSeconds[static_cast<std::size_t>(i)]);
            }
            os << "],\n";
            // Headroom under the whole-policy absolute cap (if any).
            long long headroom = -1;
            if (capStage == "whole" && capBytes > 0) {
                const std::uint64_t peak = std::max(out.telem.peakPrivateSampler, snap.peakPrivateBytes);
                headroom = static_cast<long long>(capBytes) - static_cast<long long>(peak);
            }
            s64("headroomWholeBytes", headroom);
            os << "  \"vertices\": " << out.bounded.mesh.vertices.size() << ",\n";
            os << "  \"faces\": " << out.bounded.mesh.triangles.size() << ",\n";
            os << "  \"extractedVertices\": " << out.bounded.extractedVertices << ",\n";
            os << "  \"extractedFaces\": " << out.bounded.extractedFaces << ",\n";
            s64("misorientedBefore", out.bounded.misorientedBefore);
            s64("boundaryBefore", out.bounded.boundaryBefore);
            s64("nonManifoldBefore", out.bounded.nonManifoldBefore);
            s64("misorientedAfter", out.misorientedAfter);
            s64("boundaryAfter", out.boundaryAfter);
            s64("nonManifoldAfter", out.nonManifoldAfter);
            s64("initiallyMisoriented", out.bounded.diag.initiallyMisoriented);
            s64("flippedFaces", out.bounded.diag.flippedFaces);
            s64("storedDisagreeFaces", out.bounded.diag.storedDisagreeFaces);
            s64("degenerateFacesDiag", out.bounded.diag.degenerateFaces);
            s64("sharpFoldEdgesGt90", out.bounded.diag.sharpFoldEdgesGt90);
            s64("patches", static_cast<long long>(out.bounded.diag.patchList.size()));
            s64("extraBytesEstimate", out.bounded.diag.extraBytesEstimate);
            u64("budgetEstimateUpperBound", out.bounded.budgetEstimateUpperBound);
            os << "  \"geometryCode\": \"" << jsonEscape(out.bounded.geometry.code) << "\",\n";
            os << "  \"geometryZeroAreaFaces\": " << out.bounded.geometry.zeroAreaFaces << ",\n";
            os << "  \"writeAttempted\": " << (out.writeAttempted ? "true" : "false") << ",\n";
            os << "  \"writeCode\": \"" << jsonEscape(out.write.code) << "\",\n";
            os << "  \"writeTempCreated\": " << (out.write.tempCreated ? "true" : "false") << ",\n";
            os << "  \"writeTempPath\": \"" << jsonEscape(out.write.tempPath.string()) << "\",\n";
            if (out.bounded.extractStatsValid) {
                const auto& st = out.bounded.extractStats;
                os << "  \"extractStats\": {\"cellsVisited\": " << st.cellsVisited
                   << ", \"cellsExtracted\": " << st.cellsExtracted
                   << ", \"conflictLoops\": " << st.conflictLoops
                   << ", \"conflictResolvedLoops\": " << st.conflictResolvedLoops
                   << ", \"conflictClusters\": " << st.conflictClusters
                   << ", \"conflictChangedTriangles\": " << st.conflictChangedTriangles
                   << ", \"sharedFaceFallbacks\": " << st.sharedFaceFallbacks
                   << ", \"degenerateTriangles\": " << st.degenerateTriangles
                   << ", \"seconds\": " << fmtNum(st.seconds) << "},\n";
            }
            os << "  \"wallSeconds\": " << fmtNum(out.wallSeconds) << "\n";
            os << "}\n";
        }
        std::cout << "WORKER name=" << name << " ok=" << (ok ? 1 : 0) << " code=" << out.code
                  << " failedStage=" << out.failedStage
                  << " peakPrivate=" << out.telem.peakPrivateSampler
                  << " peakWS=" << out.telem.peakWorkingSetSampler << "\n";
        return ok ? 0 : 10;
    };

    // Job setup (before load for whole; before the capped stage otherwise).
    const bool needsJob = capStage != "none";
    if (needsJob) {
        std::string err;
        if (!job.init(err)) {
            out.code = w57::kFailJobUnavailable;
            out.message = err;
            out.failedStage = "load";
            out.jobError = true;
            out.jobErrorMessage = err;
            return finish(false);
        }
        if (capStage == "whole") {
            if (!job.setLimit(capBytes, err)) {
                out.code = w57::kFailJobUnavailable;
                out.message = err;
                out.failedStage = "load";
                out.jobError = true;
                out.jobErrorMessage = err;
                return finish(false);
            }
        }
    }

    // ---- Load stage -----------------------------------------------------------
    arcmesh::FusionResult field;
    const auto load0 = std::chrono::steady_clock::now();
    try {
        if (args.has("field")) {
            std::ifstream in(args.get("field"), std::ios::binary);
            if (!in) throw std::runtime_error("cannot open field file");
            std::vector<std::uint8_t> bytes{std::istreambuf_iterator<char>(in),
                                            std::istreambuf_iterator<char>()};
            in.close();
            out.fieldSha256 = w57::Sha256::hashBytesHex(bytes.data(), bytes.size());
            const std::string expected = args.get("expect-field-sha256");
            // Hash verified BEFORE any decode/extraction use of the field.
            if (expected.empty() || out.fieldSha256 != expected) {
                out.code = w57::kFailInputHash;
                out.message = "field SHA-256 mismatch (expected " + expected + ", got " +
                              out.fieldSha256 + "); refusing before decode";
                out.failedStage = "load";
                return finish(false);
            }
            field = decodeField(bytes);
        } else if (args.has("synthetic")) {
            field = syntheticField(args.get("synthetic"));
        } else {
            out.code = w57::kFailPhaseException;
            out.message = "neither --field nor --synthetic given";
            out.failedStage = "load";
            return finish(false);
        }
    } catch (const std::exception& e) {
        if (w57::isAllocationFailure(e)) {
            out.memoryFailure = true;
            out.failedStage = "load";
            out.code = capStage == "whole" ? w57::kFailCapLoad : w57::kFailBadAlloc;
            w57::storeExceptionWhat(out.pendingWhat, sizeof(out.pendingWhat), e.what());
        } else {
            out.code = w57::kFailPhaseException;
            out.message = std::string("load failed: ") + e.what();
            out.failedStage = "load";
        }
        return finish(false);
    }
    out.stageSeconds[static_cast<std::size_t>(w57::Stage::Load)] =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - load0).count();
    out.fieldBlocks = field.blocks.size();
    out.fieldVoxelSize = field.voxelSize;
    w57::shrinkHeapToLive();
    out.privateAfterLoad = w57::snapshotMemory().privateBytes;
    out.telem.privateAtStageEnd[static_cast<std::size_t>(w57::Stage::Load)] = out.privateAfterLoad;
    out.telem.limitInStage[static_cast<std::size_t>(w57::Stage::Load)] =
        job.active() ? job.limit() : w57::kNoLimit;
    // Free the raw byte buffer's heap retention is automatic (bytes died
    // above); committed pages may remain in the heap -- recorded honestly
    // via privateAfterLoad.

    // ---- Bounded combine (extract/validate/orient under hooks) ---------------
    w56::Options options;
    options.extract.conflictLocalTriangulation = true;
    options.extract.minWeight = minWeight;
    options.orientEnabled = orientEnabled;
    options.orientExtraBytesBudget = 1ull << 30;

    std::string hookError;
    w57::Hooks hooks;
    std::function<bool(w57::Stage)> cappedInStage = [&](w57::Stage s) {
        if (capStage == "whole") return true;
        if (capStage == "extract") return s == w57::Stage::Extract || s == w57::Stage::Validate;
        if (capStage == "orient") return s == w57::Stage::Orient || s == w57::Stage::Serialize;
        return false;
    };

    // Cap baseline for the orient policy is the live private usage at
    // orient-stage entry (post extraction + post first validation).
    // Validate-stage allocations between extract-end and orient entry
    // are therefore included in the baseline -- conservative for the
    // forced-failure direction, and recorded as privateAtOrientStart.
    hooks.beforeStage = [&](w57::Stage s) {
        std::string err;
        if (capStage == "extract") {
            if (s == w57::Stage::Extract) {
                if (!job.setLimit(out.privateAfterLoad + deltaBytes, err)) hookError = err;
            } else if (s == w57::Stage::Orient) {
                if (!job.setLimit(w57::kGenerousLimitBytes, err)) hookError = err;
            }
        } else if (capStage == "orient") {
            if (s == w57::Stage::Orient) {
                w57::shrinkHeapToLive();
                out.privateAtOrientStart = w57::snapshotMemory().privateBytes;
                if (!job.setLimit(out.privateAtOrientStart + deltaBytes, err)) hookError = err;
            }
        }
    };

    w57::BoundedResult bounded;
    {
        ShieldedCombine shield;
        shield.field = &field;
        shield.options = &options;
        shield.job = needsJob ? &job : nullptr;
        shield.sampler = &sampler;
        shield.telem = &out.telem;
        shield.hooks = &hooks;
        shield.capped = &cappedInStage;
        shield.out = &bounded;
        if (out.w58PrecommitFrames > 0) { volatile int rr = touchStackDiag(out.w58PrecommitFrames); (void)rr; }
        combineShielded(&shield);
        out.faultAddr = shield.faultAddr; out.faultInfo0 = shield.faultInfo0;
        out.rspAtFault = shield.rspAtFault; out.faultRip = shield.faultRip;
        {
            MEMORY_BASIC_INFORMATION mbi{};
            const void* probeAddr = shield.rspAtFault ? reinterpret_cast<const void*>(static_cast<std::uintptr_t>(shield.rspAtFault)) : reinterpret_cast<const void*>(&out);
            if (::VirtualQuery(probeAddr, &mbi, sizeof(mbi))) {
                out.stackAllocBase = reinterpret_cast<unsigned long long>(mbi.AllocationBase);
                out.stackBase = reinterpret_cast<unsigned long long>(mbi.BaseAddress);
                out.stackRegion = mbi.RegionSize;
            }
        }
        if (shield.status != 0) {
            // C++ exception escaped combineBounded, or an SEH fault was
            // contained: synthesize the stage refusal from fixed buffers
            // only (no allocation while the cap may be exhausted).
            bounded = w57::BoundedResult{};
            bounded.ok = false;
            const w57::Stage cur = sampler.currentStage();
            bounded.failedStage = w57::stageName(cur);
            if (shield.status == 1 || shield.status == 4) {
                bounded.memoryFailure = true;
                bounded.code = cappedInStage(cur) ? w57::capCodeFor(cur) : w57::kFailBadAlloc;
            } else {
                bounded.code = w57::kFailPhaseException;
            }
            if (shield.status == 4) {
                bounded.sehCode = shield.seh;
                char buf[128];
                std::snprintf(buf, sizeof(buf), "hardware exception 0x%08lX contained at stage %s",
                              shield.seh, w57::stageName(cur));
                w57::storeExceptionWhat(bounded.exceptionWhat, sizeof(bounded.exceptionWhat), buf);
            } else {
                w57::storeExceptionWhat(bounded.exceptionWhat, sizeof(bounded.exceptionWhat),
                                        shield.what);
            }
            bounded.mesh = arcmesh::Mesh{};
        }
    }
    for (std::size_t i = 0; i < static_cast<std::size_t>(w57::Stage::Count); ++i)
        out.stageSeconds[i] = out.telem.stageSeconds[i];
    out.bounded = std::move(bounded);
    out.privateAfterExtract =
        out.telem.privateAtStageEnd[static_cast<std::size_t>(w57::Stage::Extract)];
    if (!hookError.empty()) {
        out.jobError = true;
        out.jobErrorMessage = hookError;
    }
    sampler.setStage(w57::Stage::Serialize);
    if (!out.bounded.ok) {
        out.code = out.bounded.code;
        out.message = out.bounded.message;
        out.failedStage = out.bounded.failedStage;
        out.memoryFailure = out.bounded.memoryFailure;
        return finish(false);
    }

    // Final audit (descriptive) before serialization.
    try {
        const arcmesh::MeshAudit after = arcmesh::auditMesh(out.bounded.mesh);
        out.misorientedAfter = static_cast<long long>(after.misorientedEdges);
        out.boundaryAfter = static_cast<long long>(after.boundaryEdges);
        out.nonManifoldAfter = static_cast<long long>(after.nonManifoldEdges);
    } catch (...) {
        // Descriptive only.
    }

    // ---- Serialize stage -------------------------------------------------------
    out.writeAttempted = true;
    const bool cappedSerialize = cappedInStage(w57::Stage::Serialize);
    w57::WriteResult wr;
    {
        ShieldedWrite shield;
        shield.dest = &dest;
        shield.mesh = &out.bounded.mesh;
        shield.sampler = &sampler;
        shield.capped = cappedSerialize;
        shield.out = &wr;
        writeShielded(&shield);
        if (shield.status != 0) {
            wr = w57::WriteResult{};
            wr.ok = false;
            if (shield.status == 1 || shield.status == 4) {
                wr.memoryFailure = true;
                wr.code = cappedSerialize ? w57::capCodeFor(w57::Stage::Serialize) : w57::kFailBadAlloc;
            } else {
                wr.code = w57::kFailPhaseException;
            }
            if (shield.status == 4) {
                wr.sehCode = shield.seh;
                char buf[128];
                std::snprintf(buf, sizeof(buf), "hardware exception 0x%08lX contained at stage serialize",
                              shield.seh);
                w57::storeExceptionWhat(wr.exceptionWhat, sizeof(wr.exceptionWhat), buf);
            } else {
                w57::storeExceptionWhat(wr.exceptionWhat, sizeof(wr.exceptionWhat), shield.what);
            }
            wr.tempCreated = std::filesystem::exists(dest.string() + ".w57tmp");
            wr.tempPath = dest.string() + ".w57tmp";
        }
    }
    out.write = wr;
    if (!wr.ok) {
        out.code = wr.code;
        out.message = wr.message;
        out.failedStage = "serialize";
        out.memoryFailure = wr.memoryFailure;
        return finish(false);
    }
    out.code = out.bounded.code; // W57_OK / W57_OK_DISABLED
    out.message = out.bounded.message;
    return finish(true);
}

// ---- Launcher -----------------------------------------------------------------

std::string quoteArg(const std::string& a)
{
    if (a.find_first_of(" \t\"") == std::string::npos) return a;
    std::string out = "\"";
    for (char ch : a) {
        if (ch == '"') out += "\\\"";
        else out += ch;
    }
    out += "\"";
    return out;
}

int runLaunch(int argc, char** argv)
{
    // argv: w57_runner launch --name ... (worker args) --launch-report <json> [--timeout-seconds N]
    Args args = parseArgs(argc, argv, 2);
    const std::filesystem::path launchReport = args.get("launch-report");
    const std::string timeoutStr = args.get("timeout-seconds", "180");
    DWORD timeoutMs = 180000;
    try { timeoutMs = static_cast<DWORD>(std::stoull(timeoutStr) * 1000ull); } catch (...) {}

    // Rebuild the worker command line from the original argv (verbatim
    // tokens after "launch", excluding --launch-report/--timeout-seconds).
    std::string cmd = quoteArg(argv[0]) + " worker";
    for (int i = 2; i < argc; ++i) {
        const std::string tok = argv[i];
        if (tok == "--launch-report" || tok == "--timeout-seconds") { ++i; continue; }
        cmd += " " + quoteArg(tok);
    }

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    const auto t0 = std::chrono::steady_clock::now();
    std::wstring cmdW(cmd.begin(), cmd.end()); // paths/flags are ASCII in this evaluation
    BOOL created = ::CreateProcessW(nullptr, cmdW.data(), nullptr, nullptr, FALSE,
                                    CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
    if (!created) {
        std::ofstream os(launchReport);
        os << "{\n  \"launched\": false,\n  \"gle\": " << ::GetLastError() << "\n}\n";
        std::cerr << "CreateProcessW failed gle=" << ::GetLastError() << "\n";
        return 3;
    }

    const DWORD waitResult = ::WaitForSingleObject(pi.hProcess, timeoutMs);
    bool timedOut = false;
    if (waitResult == WAIT_TIMEOUT) {
        timedOut = true;
        ::TerminateProcess(pi.hProcess, 9);
        ::WaitForSingleObject(pi.hProcess, 10000);
    }
    DWORD exitCode = 0;
    ::GetExitCodeProcess(pi.hProcess, &exitCode);

    // Parent-side peaks from the (exited) child's counters.
    PROCESS_MEMORY_COUNTERS_EX counters{};
    counters.cb = sizeof(counters);
    const BOOL countersOk = ::GetProcessMemoryInfo(
        pi.hProcess, reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&counters), sizeof(counters));
    const std::uint64_t parentPeakPrivate = countersOk ? static_cast<std::uint64_t>(counters.PeakPagefileUsage) : 0;
    const std::uint64_t parentPeakWs = countersOk ? static_cast<std::uint64_t>(counters.PeakWorkingSetSize) : 0;
    const std::uint64_t parentPrivate = countersOk ? static_cast<std::uint64_t>(counters.PrivateUsage) : 0;

    // No leaked member: the child has been waited on and its handle is
    // about to be closed; confirm the PID no longer resolves to a
    // running process.
    const bool pidGone = [&]() {
        HANDLE h = ::OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pi.dwProcessId);
        if (h == nullptr) return ::GetLastError() == ERROR_INVALID_PARAMETER;
        DWORD ec = 0;
        const BOOL got = ::GetExitCodeProcess(h, &ec);
        ::CloseHandle(h);
        return got && ec != STILL_ACTIVE;
    }();

    ::CloseHandle(pi.hThread);
    ::CloseHandle(pi.hProcess);

    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    {
        std::ofstream os(launchReport);
        os << "{\n";
        os << "  \"launched\": true,\n";
        os << "  \"timedOut\": " << (timedOut ? "true" : "false") << ",\n";
        os << "  \"workerExitCode\": " << exitCode << ",\n";
        os << "  \"workerPid\": " << pi.dwProcessId << ",\n";
        os << "  \"childReaped\": true,\n";
        os << "  \"pidGoneAfterWait\": " << (pidGone ? "true" : "false") << ",\n";
        os << "  \"parentCountersOk\": " << (countersOk ? "true" : "false") << ",\n";
        os << "  \"parentPeakPrivateBytes\": " << parentPeakPrivate << ",\n";
        os << "  \"parentPeakWorkingSetBytes\": " << parentPeakWs << ",\n";
        os << "  \"parentPrivateBytesAtExit\": " << parentPrivate << ",\n";
        os << "  \"wallSeconds\": " << fmtNum(wall) << ",\n";
        os << "  \"command\": \"" << jsonEscape(cmd) << "\"\n";
        os << "}\n";
    }
    std::cout << "LAUNCH exitCode=" << exitCode << " timedOut=" << (timedOut ? 1 : 0)
              << " parentPeakPrivate=" << parentPeakPrivate
              << " parentPeakWS=" << parentPeakWs << " pidGone=" << (pidGone ? 1 : 0) << "\n";
    if (timedOut) return 9;
    if (!countersOk) return 3;
    return static_cast<int>(exitCode);
}

} // namespace

int main(int argc, char** argv)
{
    if (argc < 2) {
        std::cerr << "usage: w57_runner <worker|launch> ...\n";
        return 2;
    }
    const std::string mode = argv[1];
    try {
        if (mode == "worker") {
            const Args args = parseArgs(argc, argv, 2);
            return runWorker(args);
        }
        if (mode == "launch") return runLaunch(argc, argv);
    } catch (const std::bad_alloc&) {
        std::cerr << "FATAL bad_alloc escaped worker/launch\n";
        return 10;
    } catch (const std::exception& e) {
        std::cerr << "FATAL exception escaped: " << e.what() << "\n";
        return 3;
    }
    std::cerr << "unknown mode: " << mode << "\n";
    return 2;
}
