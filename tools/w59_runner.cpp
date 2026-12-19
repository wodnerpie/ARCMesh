// W59 bounded runner (evaluation only, isolated native C++20, successor
// to W58: see w59_bounded.hpp for the conhost/zero-member diagnosis).
//
// Modes:
//   w59_runner worker --name <label>
//       (--field <tsdf> --expect-field-sha256 <hex> | --synthetic <u1|u2|u3|e1|e2|e3>)
//       --min-weight <f> --orient <0|1> --out <dest.ply> --report <json>
//       --cap-stage <none|whole|extract|orient|serialize> --cap-bytes <N> --delta-bytes <N>
//       [--parent-job 1 --parent-job-handle <H>] [--stage-out <staging.ply>]
//       [--warmup-bytes N] [--warmup-combine 0|1] [--fault-inject 1]
//       [--spawn-outlive-child-ms N] [--worker-sleep-ms N]   (controls only)
//     Runs load -> extract -> validate -> orient -> serialize and writes
//     a JSON report. Main-thread stack is precommitted before any Job
//     limit (see w59_bounded.hpp). EVERY capped policy is launcher-owned:
//     the launcher creates the Job, assigns the suspended worker, sets the
//     initial limit (whole: capBytes; stage: generous until the worker
//     adjusts it at stage boundaries on the inherited handle), and passes
//     that handle to the worker. A capped worker invoked without
//     --parent-job refuses with W59_FAIL_JOB_UNAVAILABLE (no hidden
//     self-owned Job, no direct-worker cap escape). No path raises a cap
//     to write output or the report: stage preflight (rigorous demand
//     lower bound + 2MiB reserve vs stage limit) refuses first.
//     Exit 0 success, 10 graceful refusal/failure, 11 hardware fault
//     (distinct, never a refusal), 2 usage. With --stage-out the worker
//     writes only the staging file; the final destination is published
//     solely by the launcher after the zero-member proof (below), so a
//     cleanup/query failure can never publish over a sentinel.
//   w59_runner launch <same worker args except the leading "worker">
//       [--timeout-seconds <float>] [--inject-query-failure 1]  (launch-only)
//     Parent launcher: creates workers DETACHED_PROCESS (no console, hence
//     no conhost.exe helper joining the Job; std handles are passed
//     explicitly), suspended + assigned to the launcher-owned Job with the
//     limit set before resume, polls accounting + PID list while waiting,
//     waits (timeout), reads PROCESS_MEMORY_COUNTERS_EX peaks, then --
//     while its Job handle is still open -- requires affirmative zero:
//     accounting ActiveProcesses==0 AND PID list empty, in consecutive
//     samples, after a bounded grace drain. Members that persist past the
//     grace (deliberate outliving child, timeout leftovers) are terminated
//     only if they are PIDs from this Job's own list, re-verified with
//     IsProcessInJob, never the launcher; termination marks the exit
//     unclean and blocks publication. Timeout/query failure never passes.
//     Writes --launch-report <json> and, only on a clean verified success,
//     moves the staging PLY to --out. Exit passes through the worker's
//     (0/10/11), 9 on timeout, 3 on launch/job setup, unclean exit, failed
//     zero proof, or (worker-success) telemetry/publication failure.
//   w59_runner sleeper <ms>
//     Harmless control child: sleeps, exits 0. Used by --spawn-outlive-
//     child-ms (spawned detached by the worker, inheriting Job membership).
//
// Input-hash discipline: in --field mode the worker reads the file
// bytes ONCE, verifies SHA-256 against --expect-field-sha256 BEFORE
// parsing/use, and decodes the already-read bytes (replica AMTS v1
// reader, checksum-verified, after W52/W53). A mismatch refuses with
// W59_FAIL_INPUT_HASH and the field is never extracted from.
#include "w59_bounded.hpp"
#include "w59_sha256.hpp"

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

// ---- Fresh synthetic sphere fields -------------------------------------------
// Prospective u1-u3 are disjoint (centre/radius/voxel/window) from every
// W57/W58 prospective, dev and diagnostic field. Dev e1-e3 are disjoint
// from u1-u3 and from all prior fields, used only by the evaluator's
// pre-freeze dev mode. No prior field name is accepted.

struct SynthSpec { arcmesh::Vec3 centre; double radius; double voxel; int n; };

SynthSpec syntheticSpec(const std::string& name)
{
    if (name == "u1") return SynthSpec{{0.19, 0.31, -0.27}, 0.60, 0.050, 56};
    if (name == "u2") return SynthSpec{{-0.33, -0.13, 0.41}, 0.70, 0.040, 70};
    if (name == "u3") return SynthSpec{{0.07, -0.23, -0.37}, 0.66, 0.032, 92};
    if (name == "e1") return SynthSpec{{-0.41, 0.21, 0.07}, 0.57, 0.048, 58};
    if (name == "e2") return SynthSpec{{0.29, -0.37, 0.23}, 0.68, 0.042, 68};
    if (name == "e3") return SynthSpec{{-0.17, 0.43, -0.09}, 0.63, 0.034, 84};
    throw std::runtime_error("unknown synthetic field: " + name);
}

arcmesh::FusionResult syntheticField(const std::string& name)
{
    struct Spec { double voxel; int n; };
    const SynthSpec ss = syntheticSpec(name);
    const arcmesh::Vec3 c = ss.centre;
    Spec spec{ss.voxel, ss.n};
    arcmesh::SampleOptions so;
    so.voxelSize = spec.voxel;
    arcmesh::FusionResult field = arcmesh::sampleField(arcmesh::sphereField(c, ss.radius),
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

// Warmup generator (heap-warming arm only; never a measured field here).
arcmesh::FusionResult warmupField()
{
    arcmesh::SampleOptions so; so.voxelSize = 0.05;
    return arcmesh::sampleField(arcmesh::sphereField({0.02, 0.02, 0.02}, 0.60),
                                arcmesh::centeredWindow({0.02, 0.02, 0.02}, 48, 0.05), so);
}

// Lower bound on load-stage simultaneous demand (allocation-free).
// --field: raw bytes vector (fileSize) live during decode + decoded field
// (blockCount * (block container + voxels)). Header peeked from 36 bytes.
// --synthetic: blocks intersecting the sampling window, each holding
// blockSize^3 voxels (signed-distance mode stores every window voxel).
std::uint64_t loadLowerBoundBytes(const Args& args)
{
    const std::uint64_t satMax = std::numeric_limits<std::uint64_t>::max();
    if (args.has("field")) {
        std::error_code ec;
        const std::uint64_t fileSize = std::filesystem::file_size(args.get("field"), ec);
        if (ec) return 0;
        std::uint64_t lb = fileSize;
        std::ifstream in(args.get("field"), std::ios::binary);
        std::uint8_t hdr[36] = {};
        if (in && in.read(reinterpret_cast<char*>(hdr), sizeof(hdr)) &&
            std::memcmp(hdr, "AMTS", 4) == 0) {
            std::uint32_t blockSize = 0;
            std::memcpy(&blockSize, hdr + 16, 4);
            std::uint64_t blockCount = 0;
            std::memcpy(&blockCount, hdr + 28, 8);
            std::uint64_t vox = 0, perBlock = 0, decoded = 0;
            w59::mulSatU64(blockSize, blockSize, vox);
            vox = vox > satMax / blockSize && blockSize != 0 ? satMax : vox * blockSize;
            perBlock = w59::addSatU64(sizeof(arcmesh::FusionBlock), 0);
            std::uint64_t voxBytes = 0;
            w59::mulSatU64(vox, sizeof(arcmesh::FusionVoxel), voxBytes);
            perBlock = w59::addSatU64(perBlock, voxBytes);
            w59::mulSatU64(blockCount, perBlock, decoded);
            lb = w59::addSatU64(fileSize, decoded);
        }
        return lb;
    }
    if (args.has("synthetic")) {
        try {
            const SynthSpec ss = syntheticSpec(args.get("synthetic"));
            const arcmesh::FieldWindow win = arcmesh::centeredWindow(ss.centre, ss.n, ss.voxel);
            constexpr std::int64_t kBlock = 8; // SampleOptions default blockSize
            std::uint64_t blocks = 1;
            for (int a = 0; a < 3; ++a) {
                const std::int64_t lo = win.origin[a] >= 0 ? win.origin[a] / kBlock : -((-win.origin[a] + kBlock - 1) / kBlock);
                const std::int64_t hiCoord = win.origin[a] + static_cast<std::int64_t>(win.count[a]) - 1;
                const std::int64_t hi = hiCoord >= 0 ? hiCoord / kBlock : -((-hiCoord + kBlock - 1) / kBlock);
                const std::uint64_t span = static_cast<std::uint64_t>(hi - lo + 1);
                std::uint64_t nb = 0;
                if (!w59::mulSatU64(blocks, span, nb)) return satMax;
                blocks = nb;
            }
            std::uint64_t perBlock = w59::addSatU64(
                sizeof(arcmesh::FusionBlock),
                static_cast<std::uint64_t>(kBlock * kBlock * kBlock) * sizeof(arcmesh::FusionVoxel));
            std::uint64_t total = 0;
            w59::mulSatU64(blocks, perBlock, total);
            return total;
        } catch (...) {
            return 0;
        }
    }
    return 0;
}

// ---- Worker -----------------------------------------------------------------

// ---- SEH-contained invocation (classification only, never masking) ----------
// The shield exists so a hardware fault can still be *reported* as the
// distinct W59_FAIL_HARDWARE_FAULT with fault coordinates and exit 11;
// it never converts a fault into a cap refusal (the W57 mapping that
// hid 0xC00000FD). C++ bad_alloc escaping the composition maps by
// cappedInStage; every other outcome follows w59::classifyShieldCode.
// Stack precommit + stage preflight make faults on real paths
// exceptional (a gate failure if one occurs prospectively). Shield
// functions hold pointers only (MSVC C2712).

struct ShieldedCombine {
    const arcmesh::FusionResult* field = nullptr;
    const w56::Options* options = nullptr;
    w59::JobCap* job = nullptr;
    w59::MemorySampler* sampler = nullptr;
    w59::Telemetry* telem = nullptr;
    const w59::Hooks* hooks = nullptr;
    w59::StageControl* control = nullptr;
    w59::BoundedResult* out = nullptr;
    int status = 0; // 0 ok, 1 bad_alloc, 2 exception, 3 unknown, 4 SEH
    unsigned long seh = 0;
    w59::SehCapture cap;
    char what[192] = {};
};

__declspec(noinline) void combineShieldedBody(ShieldedCombine* a)
{
    try {
        *a->out = w59::combineBounded(*a->field, *a->options, a->job, a->sampler, *a->telem,
                                      *a->hooks, a->control);
        a->status = 0;
    } catch (const std::bad_alloc& e) {
        a->status = 1;
        w59::storeExceptionWhat(a->what, sizeof(a->what), e.what());
    } catch (const std::exception& e) {
        a->status = 2;
        w59::storeExceptionWhat(a->what, sizeof(a->what), e.what());
    } catch (...) {
        a->status = 3;
        w59::storeExceptionWhat(a->what, sizeof(a->what), "unknown exception");
    }
}

__declspec(noinline) void combineShielded(ShieldedCombine* a)
{
    __try {
        combineShieldedBody(a);
    } __except (w59::sehCaptureFilter(GetExceptionInformation(), &a->cap)) {
        a->status = 4;
        a->seh = a->cap.code;
    }
}

// Deliberate fault injection (evaluation regression for the hardware
// classification seam; --fault-inject 1 only).
struct ShieldedFault {
    int status = 0;
    w59::SehCapture cap;
};
__declspec(noinline) void faultShieldedBody(ShieldedFault* a)
{
    (void)a;
    volatile char* p = nullptr;
    *p = 1;
}
__declspec(noinline) void faultShielded(ShieldedFault* a)
{
    __try {
        faultShieldedBody(a);
    } __except (w59::sehCaptureFilter(GetExceptionInformation(), &a->cap)) {
        a->status = 4;
    }
}

struct ShieldedWrite {
    const std::filesystem::path* dest = nullptr;
    const arcmesh::Mesh* mesh = nullptr;
    w59::MemorySampler* sampler = nullptr;
    bool capped = false;
    w59::WriteResult* out = nullptr;
    int status = 0;
    unsigned long seh = 0;
    w59::SehCapture cap;
    char what[192] = {};
};

__declspec(noinline) void writeShieldedBody(ShieldedWrite* a)
{
    try {
        *a->out = w59::writeMeshAtomicBounded(*a->dest, *a->mesh, a->sampler, a->capped);
        a->status = 0;
    } catch (const std::bad_alloc& e) {
        a->status = 1;
        w59::storeExceptionWhat(a->what, sizeof(a->what), e.what());
    } catch (const std::exception& e) {
        a->status = 2;
        w59::storeExceptionWhat(a->what, sizeof(a->what), e.what());
    } catch (...) {
        a->status = 3;
        w59::storeExceptionWhat(a->what, sizeof(a->what), "unknown exception");
    }
}

__declspec(noinline) void writeShielded(ShieldedWrite* a)
{
    __try {
        writeShieldedBody(a);
    } __except (w59::sehCaptureFilter(GetExceptionInformation(), &a->cap)) {
        a->status = 4;
        a->seh = a->cap.code;
    }
}

struct WorkerOutcome {
    bool ok = false;
    std::string code;
    std::string message;
    std::string failedStage;
    bool memoryFailure = false;
    w59::BoundedResult bounded;
    w59::WriteResult write;
    bool writeAttempted = false;
    w59::Telemetry telem;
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
    double stageSeconds[static_cast<std::size_t>(w59::Stage::Count)] = {};
    bool jobError = false;
    std::string jobErrorMessage;
    bool capRaisedForReport = false; // W59: never raised for report/write
    bool stageTransitionRaised = false;
    bool hardwareFault = false;
    char pendingWhat[192] = {}; // formatted into message in finish()
    std::string jobOwner = "none"; // launcher|none (capped direct worker refuses)
    bool parentJob = false;
    bool jobHandleAdopted = false;
    std::string stageOutPath;
    unsigned long spawnedOutlivePid = 0;
    std::uint64_t spawnOutliveMs = 0;
    std::uint64_t workerSleepMs = 0;
    bool warmupDone = false;
    std::uint64_t warmupBytes = 0;
    bool warmupCombine = false;
    bool faultInject = false;
    std::uint64_t loadLowerBound = 0;
    std::uint64_t peakAtLoadEnd = 0;
    std::uint64_t privateAtSerializeStart = 0;
    unsigned long long faultAddr = 0, faultInfo0 = 0, rspAtFault = 0, faultRip = 0;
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
    // With --stage-out the worker writes ONLY the staging file; the
    // launcher publishes it to dest after its zero-member proof.
    const std::filesystem::path stageOut = args.get("stage-out");
    const std::filesystem::path writeDest = stageOut.empty() ? dest : stageOut;

    w59::precommitStack(); // before any Job limit exists (W57 stack-overflow fix)
    out.telem.capPolicy = capStage;
    out.telem.capBytes = (capStage == "whole") ? capBytes : deltaBytes;
    out.telem.capActive = capStage != "none";
    out.inputKind = args.has("field") ? "tsdf" : "synthetic";
    out.parentJob = args.get("parent-job", "0") == "1";
    out.stageOutPath = stageOut.string();
    out.spawnOutliveMs = args.getU64("spawn-outlive-child-ms", 0);
    out.workerSleepMs = args.getU64("worker-sleep-ms", 0);
    out.warmupBytes = args.getU64("warmup-bytes", 0);
    out.warmupCombine = args.get("warmup-combine", "0") == "1";
    out.faultInject = args.get("fault-inject", "0") == "1";
    const bool needsJobEarly = capStage != "none";
    out.jobOwner = out.parentJob ? "launcher" : "none";

    w59::StageControl control;
    if (capStage == "whole") {
        for (int i = 0; i < 5; ++i) {
            control.active[static_cast<std::size_t>(i)] = true;
            control.limit[static_cast<std::size_t>(i)] = capBytes;
        }
    }

    w59::JobCap job;
    w59::MemorySampler sampler;
    sampler.start();
    sampler.setStage(w59::Stage::Load);
    out.telem.privateAtStageStart[static_cast<std::size_t>(w59::Stage::Load)] =
        w59::snapshotMemory().privateBytes;

    auto finish = [&](bool ok) -> int {
        // W59: the cap is NEVER raised here. Stage preflight leaves
        // kReserveBytes untouched for the formatting below, and the hard
        // cap (launcher-owned on every capped path) stays
        // in effect through report write and exit.
        out.capRaisedForReport = false;
        if (out.code.empty() && out.bounded.codeFixedSet) out.code = out.bounded.codeFixed;
        if (out.message.empty() && out.bounded.exceptionWhat[0] != '\0') {
            out.message = std::string(w59::effectiveCode(out.bounded)) + " during stage " + out.bounded.failedStage +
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
        w59::fillSamplerTelemetry(out.telem, &sampler);
        const auto snap = w59::snapshotMemory();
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
            os << "  \"jobActive\": " << ((job.active() || out.parentJob) ? "true" : "false") << ",\n";
            os << "  \"jobOwner\": \"" << jsonEscape(out.jobOwner) << "\",\n";
            os << "  \"parentJob\": " << (out.parentJob ? "true" : "false") << ",\n";
            os << "  \"jobHandleAdopted\": " << (out.jobHandleAdopted ? "true" : "false") << ",\n";
            os << "  \"stageOutPath\": \"" << jsonEscape(out.stageOutPath) << "\",\n";
            os << "  \"spawnedOutlivePid\": " << out.spawnedOutlivePid << ",\n";
            u64("spawnOutliveMs", out.spawnOutliveMs);
            u64("workerSleepMs", out.workerSleepMs);
            os << "  \"hardwareFault\": " << (out.hardwareFault ? "true" : "false") << ",\n";
            os << "  \"refusalKind\": \"" << jsonEscape(std::string(out.bounded.refusalKind)) << "\",\n";
            os << "  \"writeRefusalKind\": \"" << jsonEscape(std::string(out.write.refusalKind)) << "\",\n";
            os << "  \"faultInject\": " << (out.faultInject ? "true" : "false") << ",\n";
            u64("faultAddr", out.faultAddr);
            u64("faultInfo0", out.faultInfo0);
            u64("rspAtFault", out.rspAtFault);
            u64("faultRip", out.faultRip);
            os << "  \"warmupDone\": " << (out.warmupDone ? "true" : "false") << ",\n";
            u64("warmupBytes", out.warmupBytes);
            os << "  \"warmupCombine\": " << (out.warmupCombine ? "true" : "false") << ",\n";
            u64("loadLowerBoundBytes", out.loadLowerBound);
            u64("peakAtLoadEnd", out.peakAtLoadEnd);
            u64("privateAtSerializeStart", out.privateAtSerializeStart);
            os << "  \"jobError\": " << (out.jobError ? "true" : "false") << ",\n";
            os << "  \"jobErrorMessage\": \"" << jsonEscape(out.jobErrorMessage) << "\",\n";
            os << "  \"capRaisedForReport\": " << (out.capRaisedForReport ? "true" : "false") << ",\n";
            os << "  \"stageTransitionRaised\": " << (out.stageTransitionRaised ? "true" : "false") << ",\n";
            u64("privateAfterLoad", out.privateAfterLoad);
            u64("privateAfterExtract", out.privateAfterExtract);
            u64("privateAtOrientStart", out.privateAtOrientStart);
            u64("peakPrivateSampler", out.telem.peakPrivateSampler);
            u64("peakWorkingSetSampler", out.telem.peakWorkingSetSampler);
            u64("peakPrivateProcess", snap.peakPrivateBytes);
            u64("peakWorkingSetProcess", snap.peakWorkingSetBytes);
            u64("samplerSamples", out.telem.samples);
            os << "  \"stageLimits\": [";
            for (std::size_t i = 0; i < static_cast<std::size_t>(w59::Stage::Count); ++i) {
                if (i) os << ",";
                const std::uint64_t v = out.telem.limitInStage[i];
                if (v == w59::kNoLimit) os << "null"; else os << v;
            }
            os << "],\n";
            os << "  \"stagePeakPrivate\": [";
            for (std::size_t i = 0; i < static_cast<std::size_t>(w59::Stage::Count); ++i) {
                if (i) os << ",";
                os << out.telem.stagePeakPrivate[i];
            }
            os << "],\n";
            os << "  \"stagePeakWorkingSet\": [";
            for (std::size_t i = 0; i < static_cast<std::size_t>(w59::Stage::Count); ++i) {
                if (i) os << ",";
                os << out.telem.stagePeakWorkingSet[i];
            }
            os << "],\n";
            os << "  \"stageLowerBounds\": [";
            for (std::size_t i = 0; i < static_cast<std::size_t>(w59::Stage::Count); ++i) {
                if (i) os << ",";
                os << out.telem.lowerBoundInStage[i];
            }
            os << "],\n";
            os << "  \"stageBaselinesPrivate\": [";
            for (std::size_t i = 0; i < static_cast<std::size_t>(w59::Stage::Count); ++i) {
                if (i) os << ",";
                os << out.telem.privateAtStageStart[i];
            }
            os << "],\n";
            os << "  \"stagePeakProcessAtStart\": [";
            for (std::size_t i = 0; i < static_cast<std::size_t>(w59::Stage::Count); ++i) {
                if (i) os << ",";
                os << out.telem.peakAtStageStart[i];
            }
            os << "],\n";
            os << "  \"stagePeakProcessAtEnd\": [";
            for (std::size_t i = 0; i < static_cast<std::size_t>(w59::Stage::Count); ++i) {
                if (i) os << ",";
                os << out.telem.peakAtStageEnd[i];
            }
            os << "],\n";
            u64("reserveBytes", w59::kReserveBytes);
            os << "  \"stageSeconds\": [";
            for (std::size_t i = 0; i < static_cast<std::size_t>(w59::Stage::Count); ++i) {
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
        if (out.hardwareFault) return 11;
        return ok ? 0 : 10;
    };

    // Job setup (W59: every capped path is launcher-owned). The launcher
    // created the Job, assigned this suspended worker, set the initial
    // limit before resume, and inherited a duplicate handle to us. A
    // capped worker without --parent-job/--parent-job-handle refuses
    // here: there is no self-owned fallback and no cap escape.
    const bool needsJob = capStage != "none";
    if (needsJob && !out.parentJob) {
        const std::string err =
            "capped worker requires launcher-owned Job (--parent-job 1 --parent-job-handle <H> via launch mode)";
        out.code = w59::kFailJobUnavailable;
        out.message = err;
        out.failedStage = "load";
        out.jobError = true;
        out.jobErrorMessage = err;
        return finish(false);
    }
    if (out.parentJob) {
        const std::uint64_t handleValue = args.getU64("parent-job-handle", 0);
        std::string err;
        if (handleValue == 0 ||
            !job.adoptInherited(reinterpret_cast<HANDLE>(static_cast<UINT_PTR>(handleValue)), err)) {
            if (err.empty()) err = "adoptInherited failed (no handle value)";
            out.code = w59::kFailJobUnavailable;
            out.message = err;
            out.failedStage = "load";
            out.jobError = true;
            out.jobErrorMessage = err;
            return finish(false);
        }
        out.jobHandleAdopted = true;
        out.jobOwner = "launcher";
    }

    // Control only: spawn a harmless detached sleeper that inherits this
    // Job's membership and deliberately outlives the worker. Its PID is
    // recorded; the launcher must detect, not publish, and terminate only
    // that owned PID. Handles to it are closed here at once.
    if (out.spawnOutliveMs > 0) {
        wchar_t exeBuf[1024] = {};
        const DWORD n = ::GetModuleFileNameW(nullptr, exeBuf, 1024);
        std::wstring cmdW;
        if (n > 0 && n < 1024) {
            cmdW = std::wstring(exeBuf, n) + L" sleeper " + std::to_wstring(out.spawnOutliveMs);
        }
        STARTUPINFOW si{};
        si.cb = sizeof(si);
        PROCESS_INFORMATION pi{};
        const BOOL created = cmdW.empty() ? FALSE
            : ::CreateProcessW(nullptr, cmdW.data(), nullptr, nullptr, FALSE,
                              DETACHED_PROCESS, nullptr, nullptr, &si, &pi);
        if (!created) {
            const std::string err = "spawn-outlive child CreateProcessW gle=" +
                                    std::to_string(::GetLastError());
            out.code = w59::kFailJobUnavailable;
            out.message = err;
            out.failedStage = "load";
            out.jobError = true;
            out.jobErrorMessage = err;
            return finish(false);
        }
        out.spawnedOutlivePid = pi.dwProcessId;
        ::CloseHandle(pi.hThread);
        ::CloseHandle(pi.hProcess);
    }

    // Control only: deliberate long-running worker for the launcher
    // timeout arm (killed as an owned member; never a success).
    if (out.workerSleepMs > 0) {
        const std::uint64_t deadline = out.workerSleepMs;
        std::uint64_t slept = 0;
        while (slept < deadline) {
            const DWORD chunk = deadline - slept > 50 ? 50 : static_cast<DWORD>(deadline - slept);
            ::Sleep(chunk);
            slept += chunk;
        }
    }

    // Optional heap warmup (before load). Stage/none policies: uncapped.
    // Whole+launcher: under the launcher cap (evaluator uses generous
    // caps for warm-whole arms).
    if (out.warmupBytes > 0 || out.warmupCombine) {
        try {
            if (out.warmupBytes > 0) {
                std::vector<char> warm(static_cast<std::size_t>(out.warmupBytes), 7);
                volatile char sink = warm[warm.size() / 2];
                (void)sink;
            }
            if (out.warmupCombine) {
                w56::Options wo;
                wo.extract.conflictLocalTriangulation = true;
                wo.extract.minWeight = minWeight;
                wo.orientEnabled = true;
                wo.orientExtraBytesBudget = 1ull << 30;
                const auto wf = warmupField();
                const w56::Result wr = w56::combine(wf, wo);
                (void)wr;
            }
            out.warmupDone = true;
        } catch (...) {
            out.warmupDone = false;
        }
    }

    // Load-stage preflight (whole policy only): refuse before reading /
    // generating the field if its simultaneous demand lower bound plus
    // reserve cannot fit under the absolute cap.
    out.telem.privateAtStageStart[static_cast<std::size_t>(w59::Stage::Load)] =
        w59::snapshotMemory().privateBytes;
    out.telem.peakAtStageStart[static_cast<std::size_t>(w59::Stage::Load)] =
        w59::snapshotMemory().peakPrivateBytes;
    out.telem.limitInStage[static_cast<std::size_t>(w59::Stage::Load)] =
        control.active[static_cast<std::size_t>(w59::Stage::Load)]
            ? control.limit[static_cast<std::size_t>(w59::Stage::Load)]
            : w59::kNoLimit;
    if (control.active[static_cast<std::size_t>(w59::Stage::Load)]) {
        out.loadLowerBound = loadLowerBoundBytes(args);
        out.telem.lowerBoundInStage[static_cast<std::size_t>(w59::Stage::Load)] = out.loadLowerBound;
        const std::uint64_t base = out.telem.privateAtStageStart[static_cast<std::size_t>(w59::Stage::Load)];
        if (w59::preflightRefuses(base, control.limit[static_cast<std::size_t>(w59::Stage::Load)],
                                  out.loadLowerBound, control.reserveBytes)) {
            out.code = w59::kFailCapLoad;
            out.memoryFailure = true;
            std::snprintf(out.bounded.refusalKind, sizeof(out.bounded.refusalKind), "preflight");
            out.failedStage = "load";
            char buf[192];
            std::snprintf(buf, sizeof(buf),
                          "preflight refusal at stage load: baseline=%llu lowerBound=%llu reserve=%llu limit=%llu",
                          static_cast<unsigned long long>(base),
                          static_cast<unsigned long long>(out.loadLowerBound),
                          static_cast<unsigned long long>(control.reserveBytes),
                          static_cast<unsigned long long>(control.limit[static_cast<std::size_t>(w59::Stage::Load)]));
            w59::storeExceptionWhat(out.pendingWhat, sizeof(out.pendingWhat), buf);
            return finish(false);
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
            out.fieldSha256 = w59::Sha256::hashBytesHex(bytes.data(), bytes.size());
            const std::string expected = args.get("expect-field-sha256");
            // Hash verified BEFORE any decode/extraction use of the field.
            if (expected.empty() || out.fieldSha256 != expected) {
                out.code = w59::kFailInputHash;
                out.message = "field SHA-256 mismatch (expected " + expected + ", got " +
                              out.fieldSha256 + "); refusing before decode";
                out.failedStage = "load";
                return finish(false);
            }
            field = decodeField(bytes);
        } else if (args.has("synthetic")) {
            field = syntheticField(args.get("synthetic"));
        } else {
            out.code = w59::kFailPhaseException;
            out.message = "neither --field nor --synthetic given";
            out.failedStage = "load";
            return finish(false);
        }
    } catch (const std::exception& e) {
        if (w59::isAllocationFailure(e)) {
            out.memoryFailure = true;
            std::snprintf(out.bounded.refusalKind, sizeof(out.bounded.refusalKind), "allocation");
            out.failedStage = "load";
            out.code = control.active[static_cast<std::size_t>(w59::Stage::Load)] ? w59::kFailCapLoad : w59::kFailBadAlloc;
            w59::storeExceptionWhat(out.pendingWhat, sizeof(out.pendingWhat), e.what());
        } else {
            out.code = w59::kFailPhaseException;
            out.message = std::string("load failed: ") + e.what();
            out.failedStage = "load";
        }
        return finish(false);
    }
    out.stageSeconds[static_cast<std::size_t>(w59::Stage::Load)] =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - load0).count();
    out.fieldBlocks = field.blocks.size();
    out.fieldVoxelSize = field.voxelSize;
    {
        const w59::MemSnapshot snapEnd = w59::snapshotMemory();
        out.privateAfterLoad = snapEnd.privateBytes;
        out.peakAtLoadEnd = snapEnd.peakPrivateBytes;
        out.telem.privateAtStageEnd[static_cast<std::size_t>(w59::Stage::Load)] = out.privateAfterLoad;
        out.telem.peakAtStageEnd[static_cast<std::size_t>(w59::Stage::Load)] = out.peakAtLoadEnd;
    }
    // No _heapmin: the baseline is current committed private (including
    // reusable free-heap segments), recorded honestly in privateAfterLoad.

    // ---- Bounded combine (extract/validate/orient under hooks) ---------------
    w56::Options options;
    options.extract.conflictLocalTriangulation = true;
    options.extract.minWeight = minWeight;
    options.orientEnabled = orientEnabled;
    options.orientExtraBytesBudget = 1ull << 30;

    std::string hookError;
    w59::Hooks hooks;
    auto cappedInStage = [&](w59::Stage s) {
        return control.active[static_cast<std::size_t>(s)];
    };
    // Stage-boundary hooks set this stage's control limit (absolute) from
    // the stage-entry baseline snapshot taken by combineBounded, and --
    // on the adopted launcher Job -- the OS Job limit. Transitions to the
    // generous limit happen only after a capped stage has completed
    // (extract policy at orient entry; serialize policy at orient entry).
    hooks.beforeStage = [&](w59::Stage s) {
        std::string err;
        const std::size_t i = static_cast<std::size_t>(s);
        if (capStage == "extract") {
            if (s == w59::Stage::Extract) {
                const std::uint64_t lim = out.telem.privateAtStageStart[i] + deltaBytes;
                control.active[i] = true;
                control.limit[i] = lim;
                control.active[static_cast<std::size_t>(w59::Stage::Validate)] = true;
                control.limit[static_cast<std::size_t>(w59::Stage::Validate)] = lim;
                if (job.active() && !job.setLimit(lim, err)) hookError = err;
            } else if (s == w59::Stage::Orient) {
                control.active[i] = true;
                control.limit[i] = w59::kGenerousLimitBytes;
                control.active[static_cast<std::size_t>(w59::Stage::Serialize)] = true;
                control.limit[static_cast<std::size_t>(w59::Stage::Serialize)] = w59::kGenerousLimitBytes;
                if (job.active() && job.setLimit(w59::kGenerousLimitBytes, err)) out.stageTransitionRaised = true;
                else if (job.active()) hookError = err;
            }
        } else if (capStage == "orient") {
            if (s == w59::Stage::Orient) {
                out.privateAtOrientStart = out.telem.privateAtStageStart[i];
                const std::uint64_t lim = out.privateAtOrientStart + deltaBytes;
                control.active[i] = true;
                control.limit[i] = lim;
                control.active[static_cast<std::size_t>(w59::Stage::Serialize)] = true;
                control.limit[static_cast<std::size_t>(w59::Stage::Serialize)] = lim;
                if (job.active() && !job.setLimit(lim, err)) hookError = err;
            }
        } else if (capStage == "serialize") {
            if (s == w59::Stage::Orient) {
                control.active[i] = true;
                control.limit[i] = w59::kGenerousLimitBytes;
                if (job.active() && job.setLimit(w59::kGenerousLimitBytes, err)) out.stageTransitionRaised = true;
                else if (job.active()) hookError = err;
            }
        }
        // whole: control pre-set for every stage; the launcher already
        // applied the OS limit before resume. none: inactive.
    };

    w59::BoundedResult bounded;
    {
        ShieldedCombine shield;
        shield.field = &field;
        shield.options = &options;
        shield.job = needsJob ? &job : nullptr;
        shield.sampler = &sampler;
        shield.telem = &out.telem;
        shield.hooks = &hooks;
        shield.control = &control;
        shield.out = &bounded;
        if (out.faultInject) {
            sampler.setStage(w59::Stage::Orient);
            ShieldedFault fs;
            faultShielded(&fs);
            shield.status = fs.status;
            shield.seh = fs.cap.code;
            shield.cap = fs.cap;
            w59::storeExceptionWhat(shield.what, sizeof(shield.what), "fault-inject");
        } else {
            combineShielded(&shield);
        }
        out.faultAddr = shield.cap.faultAddr;
        out.faultInfo0 = shield.cap.faultInfo0;
        out.rspAtFault = shield.cap.rspAtFault;
        out.faultRip = shield.cap.faultRip;
        if (shield.status != 0) {
            const w59::Stage cur = sampler.currentStage();
            bounded = w59::BoundedResult{};
            bounded.ok = false;
            bounded.failedStage = w59::stageName(cur);
            const char* cls = w59::classifyShieldCode(shield.status, cappedInStage(cur), cur);
            if (shield.status == w59::ShieldSeh) {
                bounded.hardwareFault = true;
                bounded.memoryFailure = false;
                std::snprintf(bounded.refusalKind, sizeof(bounded.refusalKind), "hardware");
                std::snprintf(bounded.codeFixed, sizeof(bounded.codeFixed), "%s", cls);
                bounded.codeFixedSet = true;
                bounded.sehCode = shield.seh;
                char buf[256];
                std::snprintf(buf, sizeof(buf),
                              "hardware fault 0x%08lX at stage %s faultAddr=0x%llx rsp=0x%llx rip=0x%llx (contained for reporting; distinct failure, not a refusal)",
                              shield.seh, w59::stageName(cur),
                              static_cast<unsigned long long>(shield.cap.faultAddr),
                              static_cast<unsigned long long>(shield.cap.rspAtFault),
                              static_cast<unsigned long long>(shield.cap.faultRip));
                w59::storeExceptionWhat(bounded.exceptionWhat, sizeof(bounded.exceptionWhat), buf);
            } else if (shield.status == w59::ShieldBadAlloc) {
                bounded.memoryFailure = true;
                std::snprintf(bounded.refusalKind, sizeof(bounded.refusalKind), "allocation");
                bounded.code = cls;
                w59::storeExceptionWhat(bounded.exceptionWhat, sizeof(bounded.exceptionWhat), shield.what);
            } else {
                bounded.code = cls;
                std::snprintf(bounded.refusalKind, sizeof(bounded.refusalKind), "phase");
                w59::storeExceptionWhat(bounded.exceptionWhat, sizeof(bounded.exceptionWhat), shield.what);
            }
            bounded.mesh = arcmesh::Mesh{};
        }
    }
    for (std::size_t i = 0; i < static_cast<std::size_t>(w59::Stage::Count); ++i)
        out.stageSeconds[i] = out.telem.stageSeconds[i];
    out.bounded = std::move(bounded);
    out.privateAfterExtract =
        out.telem.privateAtStageEnd[static_cast<std::size_t>(w59::Stage::Extract)];
    if (!hookError.empty()) {
        out.jobError = true;
        out.jobErrorMessage = hookError;
    }
    // Fill stage limits the combine never entered (e.g. serialize after
    // an orient refusal) from the control state in effect at exit.
    for (std::size_t i = 0; i < static_cast<std::size_t>(w59::Stage::Count); ++i) {
        if (out.telem.limitInStage[i] == w59::kNoLimit && control.active[i]) {
            out.telem.limitInStage[i] = control.limit[i];
        }
    }
    sampler.setStage(w59::Stage::Serialize);
    if (!out.bounded.ok) {
        out.code = w59::effectiveCode(out.bounded);
        out.message = out.bounded.message;
        out.failedStage = out.bounded.failedStage;
        out.memoryFailure = out.bounded.memoryFailure;
        out.hardwareFault = out.bounded.hardwareFault;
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
    {
        const w59::MemSnapshot snapS = w59::snapshotMemory();
        out.privateAtSerializeStart = snapS.privateBytes;
        const std::size_t si = static_cast<std::size_t>(w59::Stage::Serialize);
        out.telem.privateAtStageStart[si] = snapS.privateBytes;
        out.telem.peakAtStageStart[si] = snapS.peakPrivateBytes;
        if (capStage == "serialize") {
            const std::uint64_t lim = snapS.privateBytes + deltaBytes;
            control.active[si] = true;
            control.limit[si] = lim;
            std::string err;
            if (job.active() && !job.setLimit(lim, err)) {
                out.jobError = true;
                out.jobErrorMessage = err;
            }
        }
        out.telem.limitInStage[si] = control.active[si] ? control.limit[si] : w59::kNoLimit;
        const std::uint64_t lbSer = w59::serializeLowerBoundBytes(
            out.bounded.mesh.vertices.size(), out.bounded.mesh.triangles.size());
        out.telem.lowerBoundInStage[si] = lbSer;
        if (control.active[si] &&
            w59::preflightRefuses(snapS.privateBytes, control.limit[si], lbSer, control.reserveBytes)) {
            out.writeAttempted = false;
            out.code = w59::kFailCapSerialize;
            out.memoryFailure = true;
            std::snprintf(out.write.refusalKind, sizeof(out.write.refusalKind), "preflight");
            out.failedStage = "serialize";
            char buf[192];
            std::snprintf(buf, sizeof(buf),
                          "preflight refusal at stage serialize: baseline=%llu lowerBound=%llu reserve=%llu limit=%llu",
                          static_cast<unsigned long long>(snapS.privateBytes),
                          static_cast<unsigned long long>(lbSer),
                          static_cast<unsigned long long>(control.reserveBytes),
                          static_cast<unsigned long long>(control.limit[si]));
            w59::storeExceptionWhat(out.pendingWhat, sizeof(out.pendingWhat), buf);
            return finish(false);
        }
    }
    out.writeAttempted = true;
    const bool cappedSerialize = control.active[static_cast<std::size_t>(w59::Stage::Serialize)];
    w59::WriteResult wr;
    {
        ShieldedWrite shield;
        shield.dest = &writeDest; // staging path under launch; final only via launcher
        shield.mesh = &out.bounded.mesh;
        shield.sampler = &sampler;
        shield.capped = cappedSerialize;
        shield.out = &wr;
        writeShielded(&shield);
        if (shield.status != 0) {
            out.faultAddr = shield.cap.faultAddr;
            out.faultInfo0 = shield.cap.faultInfo0;
            out.rspAtFault = shield.cap.rspAtFault;
            out.faultRip = shield.cap.faultRip;
            wr = w59::WriteResult{};
            wr.ok = false;
            const char* cls = w59::classifyShieldCode(shield.status, cappedSerialize, w59::Stage::Serialize);
            if (shield.status == w59::ShieldSeh) {
                wr.hardwareFault = true;
                wr.sehCode = shield.seh;
                wr.code = cls;
                std::snprintf(wr.refusalKind, sizeof(wr.refusalKind), "hardware");
                char buf[256];
                std::snprintf(buf, sizeof(buf),
                              "hardware fault 0x%08lX at stage serialize faultAddr=0x%llx rsp=0x%llx rip=0x%llx (contained for reporting; distinct failure, not a refusal)",
                              shield.seh,
                              static_cast<unsigned long long>(shield.cap.faultAddr),
                              static_cast<unsigned long long>(shield.cap.rspAtFault),
                              static_cast<unsigned long long>(shield.cap.faultRip));
                w59::storeExceptionWhat(wr.exceptionWhat, sizeof(wr.exceptionWhat), buf);
            } else if (shield.status == w59::ShieldBadAlloc) {
                wr.memoryFailure = true;
                wr.code = cls;
                std::snprintf(wr.refusalKind, sizeof(wr.refusalKind), "allocation");
                w59::storeExceptionWhat(wr.exceptionWhat, sizeof(wr.exceptionWhat), shield.what);
            } else {
                wr.code = cls;
                w59::storeExceptionWhat(wr.exceptionWhat, sizeof(wr.exceptionWhat), shield.what);
            }
            wr.tempCreated = std::filesystem::exists(writeDest.string() + ".w59tmp");
            wr.tempPath = writeDest.string() + ".w59tmp";
        }
    }
    out.write = wr;
    if (!wr.ok) {
        out.code = wr.code;
        out.message = wr.message;
        out.failedStage = "serialize";
        out.memoryFailure = wr.memoryFailure;
        out.hardwareFault = wr.hardwareFault;
        return finish(false);
    }
    {
        const w59::MemSnapshot snapE = w59::snapshotMemory();
        const std::size_t si = static_cast<std::size_t>(w59::Stage::Serialize);
        out.telem.privateAtStageEnd[si] = snapE.privateBytes;
        out.telem.peakAtStageEnd[si] = snapE.peakPrivateBytes;
    }
    out.code = out.bounded.code; // W59_OK / W59_OK_DISABLED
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

// ---- Launcher helpers --------------------------------------------------------

bool dupInheritable(HANDLE src, HANDLE& out)
{
    out = nullptr;
    return ::DuplicateHandle(::GetCurrentProcess(), src, ::GetCurrentProcess(), &out,
                             0, TRUE, DUPLICATE_SAME_ACCESS) != FALSE;
}

std::string pidListJson(const std::vector<unsigned long>& pids)
{
    std::string s = "[";
    for (std::size_t i = 0; i < pids.size(); ++i) {
        if (i) s += ",";
        s += std::to_string(pids[i]);
    }
    s += "]";
    return s;
}

struct JobSnap {
    bool accOk = false;
    bool listOk = false;
    unsigned long accGle = 0;
    unsigned long listGle = 0;
    unsigned long active = 0;
    unsigned long total = 0;
    unsigned long assigned = 0;
    std::vector<unsigned long> pids;
    bool affirmativeZero() const
    {
        return accOk && listOk && active == 0 && assigned == 0 && pids.empty();
    }
};

struct DrainOutcome {
    bool finalZero = false;
    bool zeroBeforeTermination = false;
    bool queryOkFinal = false;
    bool timedOut = false;
    unsigned long elapsedMs = 0;
    JobSnap finalSnap;
    std::vector<unsigned long> outlivedPids;
    std::vector<unsigned long> terminatedPids;
};

int runLaunch(int argc, char** argv)
{
    // argv: w59_runner launch --name ... (worker args) --launch-report <json>
    //       [--timeout-seconds <float>] [--inject-query-failure 1]
    Args args = parseArgs(argc, argv, 2);
    const std::filesystem::path launchReport = args.get("launch-report");
    double timeoutSeconds = 180.0;
    {
        const double v = std::atof(args.get("timeout-seconds", "180").c_str());
        if (v > 0.0) timeoutSeconds = v;
    }
    const DWORD timeoutMs = static_cast<DWORD>(timeoutSeconds * 1000.0);
    const bool injectQueryFailure = args.get("inject-query-failure", "0") == "1";
    const unsigned long launcherPid = ::GetCurrentProcessId();
    const std::filesystem::path finalOut = args.get("out");
    std::filesystem::path stageOut = args.get("stage-out");
    if (stageOut.empty() && !finalOut.empty())
        stageOut = std::filesystem::path(finalOut.string() + ".w59stage");

    const std::string capStage = args.get("cap-stage", "none");
    const std::uint64_t capBytes = args.getU64("cap-bytes", 0);
    const bool parentOwnedJob = capStage != "none";
    const std::uint64_t initialLimit =
        capStage == "whole" ? capBytes : w59::kGenerousLimitBytes;
    const DWORD kGraceMs = 2000;
    const DWORD kDrainMaxMs = 7000;

    HANDLE hJob = nullptr;
    HANDLE hJobInh = nullptr;
    std::string jobSetupError;
    if (parentOwnedJob) {
        hJob = ::CreateJobObjectW(nullptr, nullptr);
        if (hJob == nullptr) {
            jobSetupError = "CreateJobObjectW gle=" + std::to_string(::GetLastError());
        } else if (!dupInheritable(hJob, hJobInh)) {
            jobSetupError = "DuplicateHandle(job,inheritable) gle=" +
                            std::to_string(::GetLastError());
        } else if (capStage == "whole" && capBytes == 0) {
            jobSetupError = "whole policy requires cap-bytes > 0";
        }
    }

    auto writeMinimalReport = [&](int workerExit, unsigned long workerPid,
                                  const std::string& extraFields) {
        std::ofstream os(launchReport);
        os << "{\n  \"launched\": true,\n  \"jobSetupFailed\": true,\n";
        os << "  \"jobError\": \"" << jsonEscape(jobSetupError) << "\",\n";
        os << "  \"workerExitCode\": " << workerExit << ",\n";
        os << "  \"workerPid\": " << workerPid << ",\n";
        os << extraFields;
        os << "  \"published\": false,\n  \"timedOut\": false\n}\n";
    };

    // Snapshot + drain lambdas (used only while hJob is open).
    auto takeSnap = [&]() -> JobSnap {
        JobSnap s;
        const w59::JobAccounting acc = w59::queryJobAccounting(hJob);
        s.accOk = acc.ok;
        s.accGle = acc.gle;
        s.active = acc.active;
        s.total = acc.total;
        const w59::JobPidList pl = w59::queryJobProcessIdList(hJob);
        s.listOk = pl.ok;
        s.listGle = pl.gle;
        s.assigned = pl.assigned;
        s.pids = pl.pids;
        return s;
    };

    std::vector<unsigned long> terminatedOwned;
    auto terminateOwned = [&](unsigned long pid) -> bool {
        if (!w59::pidSafeForOwnedTermination(pid, launcherPid)) return false;
        if (std::find(terminatedOwned.begin(), terminatedOwned.end(), pid) != terminatedOwned.end())
            return true;
        HANDLE h = ::OpenProcess(PROCESS_TERMINATE | PROCESS_QUERY_LIMITED_INFORMATION,
                                 FALSE, pid);
        if (h == nullptr) return false;
        unsigned long gle = 0;
        const bool member = w59::processInJob(h, hJob, gle);
        BOOL ok = FALSE;
        if (member) ok = ::TerminateProcess(h, 9);
        ::CloseHandle(h);
        if (ok) terminatedOwned.push_back(pid);
        return ok != FALSE;
    };

    auto drainToZero = [&](DWORD graceMs, DWORD maxMs) -> DrainOutcome {
        DrainOutcome d;
        const DWORD t0 = ::GetTickCount64();
        int streak = 0;
        bool terminationStarted = false;
        for (;;) {
            const DWORD elapsed = ::GetTickCount64() - t0;
            JobSnap s = takeSnap();
            d.finalSnap = s;
            d.elapsedMs = elapsed;
            if (s.affirmativeZero()) {
                if (++streak >= 3) {
                    d.finalZero = true;
                    d.queryOkFinal = true;
                    d.zeroBeforeTermination = !terminationStarted && d.terminatedPids.empty();
                    return d;
                }
            } else {
                streak = 0;
                if (elapsed >= graceMs && !s.pids.empty()) {
                    if (d.outlivedPids.empty()) d.outlivedPids = s.pids;
                    for (unsigned long pid : s.pids) {
                        terminationStarted = true;
                        if (terminateOwned(pid)) {
                            if (std::find(d.terminatedPids.begin(), d.terminatedPids.end(), pid) ==
                                d.terminatedPids.end())
                                d.terminatedPids.push_back(pid);
                        }
                    }
                }
            }
            if (elapsed >= maxMs) break;
            ::Sleep(10);
        }
        d.timedOut = true;
        d.finalZero = false;
        d.queryOkFinal = d.finalSnap.accOk && d.finalSnap.listOk;
        d.zeroBeforeTermination = false;
        return d;
    };

    // Rebuild the worker command line from the original argv (verbatim
    // tokens after "launch", excluding launch-only flags and any user
    // parent-job flags; the launcher adds its own parent-job pair and a
    // staging path if the caller did not supply one).
    std::string cmd = quoteArg(argv[0]) + " worker";
    bool sawStageOut = false;
    for (int i = 2; i < argc; ++i) {
        const std::string tok = argv[i];
        if (tok == "--launch-report" || tok == "--timeout-seconds" ||
            tok == "--inject-query-failure" || tok == "--parent-job" ||
            tok == "--parent-job-handle") {
            ++i;
            continue;
        }
        if (tok == "--stage-out") sawStageOut = true;
        cmd += " " + quoteArg(tok);
    }
    if (parentOwnedJob && hJobInh != nullptr) {
        cmd += " --parent-job 1 --parent-job-handle " +
               std::to_string(static_cast<unsigned long long>(
                   reinterpret_cast<UINT_PTR>(hJobInh)));
    }
    if (!sawStageOut && !stageOut.empty()) {
        cmd += " --stage-out " + quoteArg(stageOut.string());
    }

    // Inheritable std handles for the detached worker (explicit pipes/files;
    // a detached process has no console, so no conhost helper is created).
    HANDLE stdChosen[3] = {nullptr, nullptr, nullptr};
    std::vector<HANDLE> handlesToCloseAfterCreate;
    const DWORD stdIds[3] = {STD_INPUT_HANDLE, STD_OUTPUT_HANDLE, STD_ERROR_HANDLE};
    for (int i = 0; i < 3; ++i) {
        HANDLE raw = ::GetStdHandle(stdIds[i]);
        if (raw != nullptr && raw != INVALID_HANDLE_VALUE) {
            HANDLE dup = nullptr;
            if (dupInheritable(raw, dup)) {
                stdChosen[i] = dup;
                handlesToCloseAfterCreate.push_back(dup);
                continue;
            }
            stdChosen[i] = raw; // non-inheritable fallback: output may be lost, files unaffected
        } else {
            SECURITY_ATTRIBUTES sa{};
            sa.nLength = sizeof(sa);
            sa.bInheritHandle = TRUE;
            HANDLE nul = ::CreateFileW(L"NUL", GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ,
                                       &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (nul != nullptr && nul != INVALID_HANDLE_VALUE) {
                stdChosen[i] = nul;
                handlesToCloseAfterCreate.push_back(nul);
            }
        }
    }

    STARTUPINFOEXW siex{};
    siex.StartupInfo.cb = sizeof(siex);
    siex.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    siex.StartupInfo.hStdInput = stdChosen[0];
    siex.StartupInfo.hStdOutput = stdChosen[1];
    siex.StartupInfo.hStdError = stdChosen[2];
    std::vector<HANDLE> inheritList;
    if (hJobInh != nullptr) inheritList.push_back(hJobInh);
    for (int i = 0; i < 3; ++i)
        if (stdChosen[i] != nullptr) inheritList.push_back(stdChosen[i]);

    std::vector<char> attrBuf;
    LPPROC_THREAD_ATTRIBUTE_LIST attrList = nullptr;
    DWORD createFlags = DETACHED_PROCESS | CREATE_SUSPENDED;
    if (!inheritList.empty()) {
        SIZE_T attrSize = 0;
        ::InitializeProcThreadAttributeList(nullptr, 1, 0, &attrSize);
        attrBuf.assign(attrSize, 0);
        attrList = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attrBuf.data());
        if (!::InitializeProcThreadAttributeList(attrList, 1, 0, &attrSize) ||
            !::UpdateProcThreadAttribute(attrList, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                                         inheritList.data(),
                                         inheritList.size() * sizeof(HANDLE), nullptr, nullptr)) {
            if (jobSetupError.empty())
                jobSetupError = "proc-thread-attribute setup gle=" +
                                std::to_string(::GetLastError());
            attrList = nullptr;
        } else {
            createFlags |= EXTENDED_STARTUPINFO_PRESENT;
        }
    }

    PROCESS_INFORMATION pi{};
    const auto t0 = std::chrono::steady_clock::now();
    std::wstring cmdW(cmd.begin(), cmd.end()); // paths/flags are ASCII in this evaluation
    BOOL created = FALSE;
    if (jobSetupError.empty()) {
        ::SetLastError(0);
        created = ::CreateProcessW(nullptr, cmdW.data(), nullptr, nullptr,
                                   inheritList.empty() ? FALSE : TRUE, createFlags,
                                   nullptr, nullptr,
                                   reinterpret_cast<STARTUPINFOW*>(&siex), &pi);
        if (!created && jobSetupError.empty())
            jobSetupError = "CreateProcessW gle=" + std::to_string(::GetLastError());
    }
    if (attrList != nullptr) ::DeleteProcThreadAttributeList(attrList);
    for (HANDLE h : handlesToCloseAfterCreate) ::CloseHandle(h);
    if (hJobInh != nullptr) { ::CloseHandle(hJobInh); hJobInh = nullptr; }

    if (!created) {
        writeMinimalReport(0, 0,
                           "  \"jobZeroVerifiedFinal\": false,\n"
                           "  \"jobCleanExitVerified\": false,\n");
        std::cerr << "LAUNCH setup failed: " << jobSetupError << "\n";
        if (hJob) ::CloseHandle(hJob);
        return 3;
    }

    std::uint64_t jobActiveMaxDuring = 0;
    std::vector<unsigned long> observedDuringPids;
    auto observeSnap = [&](const JobSnap& s) {
        if (s.accOk && s.active > jobActiveMaxDuring) jobActiveMaxDuring = s.active;
        for (unsigned long pid : s.pids) {
            if (std::find(observedDuringPids.begin(), observedDuringPids.end(), pid) ==
                observedDuringPids.end())
                observedDuringPids.push_back(pid);
        }
    };

    if (parentOwnedJob) {
        if (!::AssignProcessToJobObject(hJob, pi.hProcess)) {
            jobSetupError = "AssignProcessToJobObject gle=" + std::to_string(::GetLastError());
        } else {
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION info{};
            info.BasicLimitInformation.LimitFlags =
                JOB_OBJECT_LIMIT_JOB_MEMORY | JOB_OBJECT_LIMIT_PROCESS_MEMORY;
            info.ProcessMemoryLimit = static_cast<SIZE_T>(initialLimit);
            info.JobMemoryLimit = static_cast<SIZE_T>(initialLimit);
            if (!::SetInformationJobObject(hJob, JobObjectExtendedLimitInformation,
                                           &info, sizeof(info))) {
                jobSetupError = "SetInformationJobObject gle=" +
                                std::to_string(::GetLastError());
            } else {
                observeSnap(takeSnap()); // pre-resume: exactly the worker
            }
        }
    }

    bool setupFailed = !jobSetupError.empty();
    if (setupFailed) {
        ::TerminateProcess(pi.hProcess, 9);
        ::WaitForSingleObject(pi.hProcess, 10000);
    } else {
        ::ResumeThread(pi.hThread);
    }

    bool timedOut = false;
    {
        // Real elapsed (tick count), not nominal poll increments: a 5 ms
        // wait rounds to the ~15.6 ms timer quantum on Windows.
        const DWORD waitStartTick = ::GetTickCount64();
        for (;;) {
            const DWORD wr = ::WaitForSingleObject(pi.hProcess, 5);
            if (wr == WAIT_OBJECT_0) break;
            if (wr == WAIT_TIMEOUT) {
                const DWORD waitedMs = ::GetTickCount64() - waitStartTick;
                if (parentOwnedJob && hJob) observeSnap(takeSnap());
                if (waitedMs >= timeoutMs) {
                    timedOut = true;
                    ::TerminateProcess(pi.hProcess, 9);
                    terminatedOwned.push_back(pi.dwProcessId);
                    ::WaitForSingleObject(pi.hProcess, 10000);
                    break;
                }
                continue;
            }
            break; // WAIT_FAILED: fall through to exit-code capture
        }
    }
    DWORD exitCode = 0;
    ::GetExitCodeProcess(pi.hProcess, &exitCode);

    PROCESS_MEMORY_COUNTERS_EX counters{};
    counters.cb = sizeof(counters);
    const BOOL countersOk = ::GetProcessMemoryInfo(
        pi.hProcess, reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&counters), sizeof(counters));
    const std::uint64_t parentPeakPrivate =
        countersOk ? static_cast<std::uint64_t>(counters.PeakPagefileUsage) : 0;
    const std::uint64_t parentPeakWs =
        countersOk ? static_cast<std::uint64_t>(counters.PeakWorkingSetSize) : 0;
    const std::uint64_t parentPrivate =
        countersOk ? static_cast<std::uint64_t>(counters.PrivateUsage) : 0;

    const bool pidGone = [&]() {
        HANDLE h = ::OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pi.dwProcessId);
        if (h == nullptr) return ::GetLastError() == ERROR_INVALID_PARAMETER;
        DWORD ec = 0;
        const BOOL got = ::GetExitCodeProcess(h, &ec);
        ::CloseHandle(h);
        return got && ec != STILL_ACTIVE;
    }();
    const unsigned long workerPid = pi.dwProcessId;
    ::CloseHandle(pi.hThread);
    ::CloseHandle(pi.hProcess);

    // ---- Affirmative zero proof + publication decision (hJob still open) ----
    JobSnap initialSnap, finalSnap, realFinalSnap;
    DrainOutcome drain;
    bool haveDrain = false;
    bool jobZeroVerifiedFinal = false;
    bool jobFinalRealZero = false;
    bool jobQueryOkFinal = false;
    bool jobFinalRealQueryOk = false;
    bool jobCleanExitVerified = false;
    bool jobDrainTimedOut = false;
    unsigned long jobDrainMs = 0;
    unsigned long injectedGle = 0;
    std::vector<unsigned long> outlivedPids;

    if (parentOwnedJob && hJob != nullptr) {
        initialSnap = takeSnap();
        observeSnap(initialSnap);
        if (injectQueryFailure) {
            // Deliberate query-failure control at the exact decision point:
            // query an invalid handle. This can never pass; publication is
            // blocked. A real drain afterwards only records cleanup truth.
            const w59::JobAccounting badAcc =
                w59::queryJobAccounting(INVALID_HANDLE_VALUE);
            const w59::JobPidList badList =
                w59::queryJobProcessIdList(INVALID_HANDLE_VALUE);
            injectedGle = badAcc.ok ? badList.gle : badAcc.gle;
            drain = drainToZero(200, kDrainMaxMs);
            haveDrain = true;
            realFinalSnap = drain.finalSnap;
            jobFinalRealZero = drain.finalZero;
            jobFinalRealQueryOk = drain.queryOkFinal;
            jobDrainTimedOut = drain.timedOut;
            jobDrainMs = drain.elapsedMs;
            outlivedPids = drain.outlivedPids;
            finalSnap = realFinalSnap;
            jobZeroVerifiedFinal = false;
            jobQueryOkFinal = false;
            jobCleanExitVerified = false;
        } else {
            drain = drainToZero(kGraceMs, kDrainMaxMs);
            haveDrain = true;
            realFinalSnap = drain.finalSnap;
            finalSnap = drain.finalSnap;
            jobFinalRealZero = drain.finalZero;
            jobFinalRealQueryOk = drain.queryOkFinal;
            jobZeroVerifiedFinal = drain.finalZero;
            jobQueryOkFinal = drain.queryOkFinal;
            jobDrainTimedOut = drain.timedOut;
            jobDrainMs = drain.elapsedMs;
            outlivedPids = drain.outlivedPids;
            jobCleanExitVerified = !timedOut && !setupFailed &&
                                   drain.zeroBeforeTermination &&
                                   drain.terminatedPids.empty();
            observeSnap(finalSnap);
        }
    }

    const bool stagingExistsAtDecision =
        !stageOut.empty() && std::filesystem::exists(stageOut);
    w59::PublicationInputs pub;
    pub.workerExitZero = exitCode == 0;
    pub.timedOut = timedOut;
    pub.cleanExitVerified = jobCleanExitVerified;
    pub.finalZeroVerified = jobZeroVerifiedFinal;
    pub.finalQueryOk = jobQueryOkFinal;
    pub.queryFailureInjected = injectQueryFailure;
    pub.countersOk = countersOk != FALSE;
    bool wantPublish = false;
    if (!parentOwnedJob) {
        // Uncapped path: no Job to verify; publish only on clean worker
        // success after exit (uniform staging discipline).
        wantPublish = pub.workerExitZero && !pub.timedOut && pub.countersOk && !setupFailed;
        jobCleanExitVerified = !pub.timedOut && !setupFailed;
    } else {
        wantPublish = w59::decidePublication(pub) && !setupFailed;
    }
    wantPublish = wantPublish && stagingExistsAtDecision;

    bool published = false;
    std::string publishError;
    bool stagingRemoved = false;
    if (wantPublish) {
        if (::MoveFileExW(stageOut.wstring().c_str(), finalOut.wstring().c_str(),
                          MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            published = true;
        } else {
            publishError = "MoveFileExW(stage->final) gle=" +
                           std::to_string(::GetLastError());
        }
    }
    if (!published && !stageOut.empty() && std::filesystem::exists(stageOut)) {
        // Remove only our own staging file (created by this launch).
        ::DeleteFileW(stageOut.wstring().c_str());
        stagingRemoved = !std::filesystem::exists(stageOut);
        if (!stagingRemoved && publishError.empty())
            publishError = "staging removal failed gle=" + std::to_string(::GetLastError());
    }
    {
        const std::filesystem::path stageTmp(stageOut.string() + ".w59tmp");
        if (!stageOut.empty() && std::filesystem::exists(stageTmp))
            ::DeleteFileW(stageTmp.wstring().c_str());
    }
    if (hJob) { ::CloseHandle(hJob); hJob = nullptr; }

    int launchExit = static_cast<int>(exitCode);
    if (timedOut) launchExit = 9;
    else if (setupFailed) launchExit = 3;
    else if (exitCode == 0 && !published) launchExit = 3;
    else if (parentOwnedJob && (!jobZeroVerifiedFinal || !jobCleanExitVerified)) launchExit = 3;

    const double wall =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    {
        std::ofstream os(launchReport);
        os << "{\n";
        os << "  \"launched\": true,\n";
        os << "  \"jobSetupFailed\": " << (setupFailed ? "true" : "false") << ",\n";
        if (setupFailed) os << "  \"jobError\": \"" << jsonEscape(jobSetupError) << "\",\n";
        os << "  \"timedOut\": " << (timedOut ? "true" : "false") << ",\n";
        os << "  \"workerExitCode\": " << exitCode << ",\n";
        os << "  \"launchExitCode\": " << launchExit << ",\n";
        os << "  \"workerPid\": " << workerPid << ",\n";
        os << "  \"childReaped\": true,\n";
        os << "  \"pidGoneAfterWait\": " << (pidGone ? "true" : "false") << ",\n";
        os << "  \"jobOwner\": \"" << (parentOwnedJob ? "launcher" : "none") << "\",\n";
        os << "  \"jobVerificationApplicable\": " << (parentOwnedJob ? "true" : "false") << ",\n";
        os << "  \"jobHandleOpenAtFinalQuery\": " << (parentOwnedJob ? "true" : "false") << ",\n";
        os << "  \"jobActiveProcessesMaxDuring\": " << jobActiveMaxDuring << ",\n";
        os << "  \"jobActiveProcessesAfterWait\": " << finalSnap.active << ",\n";
        os << "  \"jobTotalProcesses\": " << finalSnap.total << ",\n";
        os << "  \"jobActiveInitial\": " << initialSnap.active << ",\n";
        os << "  \"jobPidsInitial\": " << pidListJson(initialSnap.pids) << ",\n";
        os << "  \"jobActiveFinal\": " << finalSnap.active << ",\n";
        os << "  \"jobTotalFinal\": " << finalSnap.total << ",\n";
        os << "  \"jobAssignedFinal\": " << finalSnap.assigned << ",\n";
        os << "  \"jobPidsFinal\": " << pidListJson(finalSnap.pids) << ",\n";
        os << "  \"jobObservedDuringPids\": " << pidListJson(observedDuringPids) << ",\n";
        os << "  \"jobZeroVerifiedFinal\": " << (jobZeroVerifiedFinal ? "true" : "false") << ",\n";
        os << "  \"jobFinalRealZeroAfterCleanup\": " << (jobFinalRealZero ? "true" : "false") << ",\n";
        os << "  \"jobCleanExitVerified\": " << (jobCleanExitVerified ? "true" : "false") << ",\n";
        os << "  \"jobQueryOkFinal\": " << (jobQueryOkFinal ? "true" : "false") << ",\n";
        os << "  \"jobFinalRealQueryOk\": " << (jobFinalRealQueryOk ? "true" : "false") << ",\n";
        os << "  \"jobDrainTimedOut\": " << (jobDrainTimedOut ? "true" : "false") << ",\n";
        os << "  \"jobDrainMs\": " << jobDrainMs << ",\n";
        os << "  \"jobGraceMs\": " << (injectQueryFailure ? 200 : kGraceMs) << ",\n";
        os << "  \"jobQueryFailureInjected\": " << (injectQueryFailure ? "true" : "false") << ",\n";
        os << "  \"injectedQueryGle\": " << injectedGle << ",\n";
        os << "  \"outlivedPids\": " << pidListJson(outlivedPids) << ",\n";
        os << "  \"terminatedOwnedPids\": " << pidListJson(terminatedOwned) << ",\n";
        os << "  \"initialAccOk\": " << (initialSnap.accOk ? "true" : "false") << ",\n";
        os << "  \"initialListOk\": " << (initialSnap.listOk ? "true" : "false") << ",\n";
        os << "  \"finalAccOk\": " << (finalSnap.accOk ? "true" : "false") << ",\n";
        os << "  \"finalListOk\": " << (finalSnap.listOk ? "true" : "false") << ",\n";
        os << "  \"stagingPath\": \"" << jsonEscape(stageOut.string()) << "\",\n";
        os << "  \"stagingExistsAtDecision\": " << (stagingExistsAtDecision ? "true" : "false") << ",\n";
        os << "  \"stagingRemovedAfterDecision\": " << (stagingRemoved ? "true" : "false") << ",\n";
        os << "  \"published\": " << (published ? "true" : "false") << ",\n";
        os << "  \"publishError\": \"" << jsonEscape(publishError) << "\",\n";
        os << "  \"finalOutPath\": \"" << jsonEscape(finalOut.string()) << "\",\n";
        os << "  \"parentCountersOk\": " << (countersOk ? "true" : "false") << ",\n";
        os << "  \"parentPeakPrivateBytes\": " << parentPeakPrivate << ",\n";
        os << "  \"parentPeakWorkingSetBytes\": " << parentPeakWs << ",\n";
        os << "  \"parentPrivateBytesAtExit\": " << parentPrivate << ",\n";
        os << "  \"wallSeconds\": " << fmtNum(wall) << ",\n";
        os << "  \"command\": \"" << jsonEscape(cmd) << "\"\n";
        os << "}\n";
    }
    (void)haveDrain;
    std::cout << "LAUNCH exitCode=" << exitCode << " launchExit=" << launchExit
              << " timedOut=" << (timedOut ? 1 : 0)
              << " published=" << (published ? 1 : 0)
              << " jobZeroFinal=" << (jobZeroVerifiedFinal ? 1 : 0)
              << " jobClean=" << (jobCleanExitVerified ? 1 : 0)
              << " parentPeakPrivate=" << parentPeakPrivate
              << " parentPeakWS=" << parentPeakWs << " pidGone=" << (pidGone ? 1 : 0) << "\n";
    return launchExit;
}

} // namespace

int main(int argc, char** argv)
{
    if (argc < 2) {
        std::cerr << "usage: w59_runner <worker|launch|sleeper> ...\n";
        return 2;
    }
    const std::string mode = argv[1];
    try {
        if (mode == "worker") {
            const Args args = parseArgs(argc, argv, 2);
            return runWorker(args);
        }
        if (mode == "launch") return runLaunch(argc, argv);
        if (mode == "sleeper") {
            const unsigned long ms = argc > 2 ? std::strtoul(argv[2], nullptr, 10) : 0;
            ::Sleep(ms);
            return 0;
        }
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
